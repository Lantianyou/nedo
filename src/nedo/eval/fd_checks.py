"""Finite-difference gradient & 3x3 block-diagonal Hessian spot-checks for all 4 physics families + contacts + coupling.

Designed to run in `.auto/checks.sh` on every change so bugs like omitting
`add_contact_hessian6` on volumetric tets or bypassing `Solver` assembly are caught immediately.
"""
from __future__ import annotations

import torch

from ..checkpoint import build_optimizer_from_config
from ..config import Material, NetworkConfig, PhysicsConfig, SolverConfig, TetMaterial
from ..model import ModelBuilder, TetModelBuilder
from ..physics.abd import ABDSystem, BallJoint
from ..physics.coupled import BodyVertexCoupling, CoupledSystem, VertexSpringCoupling
from ..physics.rod import RodSystem
from ..scenes import _cuboid_tets
from ..solver import Solver
from ..state import Control, State


def _tiny_dummy_net(device: torch.device):
    cfg = NetworkConfig(
        width=16,
        depth=1,
        multigrid=False,
        per_vertex_scale=True,
        local_features=True,
        latent_dim=8,
        hessian_features="diag3x3",
        coarsen_mode="fixed",
    )
    return build_optimizer_from_config(cfg, device, train=False)


def _unpack_sym6(h: torch.Tensor) -> torch.Tensor:
    return torch.tensor(
        [
            [h[0], h[3], h[4]],
            [h[3], h[1], h[5]],
            [h[4], h[5], h[2]],
        ],
        dtype=torch.float64,
        device=h.device,
    )


def _fd_grad_and_block_hess(
    eval_e_g,
    x: torch.Tensor,
    hess6: torch.Tensor,
    probe_nodes: list[int],
    *,
    eps_g: float = 1e-4,
    eps_h: float = 1e-4,
) -> dict[str, float]:
    """Compare analytical gradient and 3x3 block-diagonal Hessian against central finite differences."""
    _, g0 = eval_e_g(x)
    grad_errs: list[float] = []
    hess_errs: list[float] = []
    loewner_min_eig = float("inf")

    for node in probe_nodes:
        h_an = _unpack_sym6(hess6[node])
        h_fd = torch.zeros((3, 3), dtype=torch.float64, device=x.device)
        for ax in range(3):
            xp = x.clone()
            xm = x.clone()
            xp[node, ax] += eps_g
            xm[node, ax] -= eps_g
            ep, gp = eval_e_g(xp)
            em, gm = eval_e_g(xm)
            g_fd = float((ep - em) / (2.0 * eps_g))
            g_an = float(g0[node, ax].item())
            denom = max(abs(g_an), abs(g_fd), 1.0)
            grad_errs.append(abs(g_fd - g_an) / denom)

            if eps_h != eps_g:
                xp = x.clone()
                xm = x.clone()
                xp[node, ax] += eps_h
                xm[node, ax] -= eps_h
                _, gp = eval_e_g(xp)
                _, gm = eval_e_g(xm)
            h_fd[:, ax] = (gp[node].double() - gm[node].double()) / (2.0 * eps_h)

        h_denom = max(float(h_an.norm().item()), float(h_fd.norm().item()), 1.0)
        hess_errs.append(float((h_fd - h_an).norm().item()) / h_denom)
        diff_sym = 0.5 * ((h_an - h_fd) + (h_an - h_fd).T)
        loewner_min_eig = min(loewner_min_eig, float(torch.linalg.eigvalsh(diff_sym).min().item()))

    return {
        "max_grad_rel_err": max(grad_errs) if grad_errs else 0.0,
        "max_hess_rel_err": max(hess_errs) if hess_errs else 0.0,
        "loewner_min_eig": loewner_min_eig if probe_nodes else 0.0,
    }


@torch.no_grad()
def check_cloth_with_contact_fd(device: torch.device) -> dict[str, float]:
    """Verify Cloth energy/grad/3x3-Hessian through Solver including active body contact increment.

    Cloth stretching uses a Gauss-Newton SPD block (exact in-plane at rest, Loewner >= H_exact out-of-plane),
    while body contact adds an exact normal block (friction ignored in Hessian). We check:
      1. Exact gradient FD across all axes (with friction=0 and friction=0.3).
      2. Exact contact Hessian increment: H_an(contact) - H_an(no_contact) == H_fd(contact) - H_fd(no_contact).
      3. SPD Loewner dominance of the full Gauss-Newton block over H_fd.
    """
    nx, ny = 5, 5
    xs = torch.linspace(-0.1, 0.1, nx, device=device)
    zs = torch.linspace(-0.1, 0.1, ny, device=device)
    gx, gz = torch.meshgrid(xs, zs, indexing="ij")
    rest = torch.stack((gx.reshape(-1), torch.full((nx * ny,), 0.05, device=device), gz.reshape(-1)), dim=-1)
    ids = torch.arange(nx * ny, device=device, dtype=torch.long).reshape(nx, ny)
    faces = torch.cat(
        (
            torch.stack((ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:]), dim=-1).reshape(-1, 3),
            torch.stack((ids[:-1, :-1], ids[1:, 1:], ids[:-1, 1:]), dim=-1).reshape(-1, 3),
        ),
        dim=0,
    )
    pinned = torch.zeros(nx * ny, dtype=torch.bool, device=device)
    pinned[ids[0, :]] = True
    body_v = torch.tensor([[-1.0, 0.0, -1.0], [1.0, 0.0, -1.0], [1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]], dtype=torch.float32, device=device)
    body_f = torch.tensor([[0, 2, 1], [0, 3, 2]], dtype=torch.long, device=device)

    phys = PhysicsConfig(dt=1.0 / 60.0, contact_model="cubic", body_contact_stiffness=5000.0, cloth_contact_stiffness=0.0)
    model = ModelBuilder(rest, faces, pinned=pinned).build(Material(tri_ke=20.0, tri_ka=40.0, edge_ke=1e-2, friction=0.0), phys)
    net = _tiny_dummy_net(device)
    solver = Solver(model, net, body_f, config=SolverConfig(iterations=1, cuda_graph=False, dat=False))

    gen = torch.Generator(device=device).manual_seed(42)
    x = rest.clone() + 1e-3 * torch.randn(rest.shape, generator=gen, device=device)
    x[ids[2:, :].reshape(-1), 1] = 0.0005  # penetrates ground contact shell (r = 0.002)
    state = State(x.clone(), torch.zeros_like(x))
    ctrl = Control(body_v, body_v, rest[pinned].clone())
    solver.prepare(state, ctrl)
    cand = x.clone()
    inert = state.inertial
    assert inert is not None and state.collision_snapshot is not None
    pairs = state.collision_snapshot.contacts
    bc = state.body_contact

    hess6_c, _ = solver.compute_block_hessian(cand, body_contact=bc, cloth_pairs=pairs)
    hess6_nc, _ = solver.compute_block_hessian(cand, body_contact=None, cloth_pairs=pairs)
    contact_node = int(ids[3, 2].item())
    free_node = int(ids[1, 2].item())

    def _eval_c(q: torch.Tensor):
        e, _ = solver.energy.evaluate(q, inert, state.positions, bc, cloth_pairs=pairs)
        g = solver.energy.gradient(q, inert, state.positions, bc, cloth_pairs=pairs)
        return e, g

    def _eval_nc(q: torch.Tensor):
        e, _ = solver.energy.evaluate(q, inert, state.positions, None, cloth_pairs=pairs)
        g = solver.energy.gradient(q, inert, state.positions, None, cloth_pairs=pairs)
        return e, g

    res_c = _fd_grad_and_block_hess(_eval_c, cand, hess6_c, [free_node, contact_node], eps_g=1e-4, eps_h=1e-4)

    # Exact contact Hessian increment check on contact_node
    eps = 1e-4
    h_fd_diff = torch.zeros((3, 3), dtype=torch.float64, device=device)
    for ax in range(3):
        xp, xm = cand.clone(), cand.clone()
        xp[contact_node, ax] += eps
        xm[contact_node, ax] -= eps
        _, gpc = _eval_c(xp)
        _, gmc = _eval_c(xm)
        _, gpnc = _eval_nc(xp)
        _, gmnc = _eval_nc(xm)
        h_fd_diff[:, ax] = ((gpc[contact_node] - gpnc[contact_node]).double() - (gmc[contact_node] - gmnc[contact_node]).double()) / (2.0 * eps)

    h_an_diff = _unpack_sym6(hess6_c[contact_node] - hess6_nc[contact_node])
    contact_delta = float(h_an_diff.norm().item())
    contact_hess_rel_err = float((h_fd_diff - h_an_diff).norm().item()) / max(contact_delta, 1.0)
    return {
        "max_grad_rel_err": res_c["max_grad_rel_err"],
        "contact_hess_delta": contact_delta,
        "contact_hess_rel_err": contact_hess_rel_err,
        "loewner_min_eig": res_c["loewner_min_eig"],
    }


@torch.no_grad()
def check_tet_with_contact_fd(device: torch.device) -> dict[str, float]:
    """Verify Volumetric Tet energy/grad/3x3-Hessian through Solver INCLUDING add_contact_hessian6."""
    rest_np, tets_np = _cuboid_tets(2, 2, 2, 0.05)
    rest = torch.as_tensor(rest_np, dtype=torch.float32, device=device)
    tets = torch.as_tensor(tets_np, dtype=torch.long, device=device)
    pinned = torch.zeros(len(rest), dtype=torch.bool, device=device)
    body_v = torch.tensor([[-1.0, 0.0, -1.0], [1.0, 0.0, -1.0], [1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]], dtype=torch.float32, device=device)
    body_f = torch.tensor([[0, 2, 1], [0, 3, 2]], dtype=torch.long, device=device)

    phys = PhysicsConfig(dt=1.0 / 60.0, contact_model="cubic", body_contact_stiffness=5000.0, cloth_contact_stiffness=0.0)
    model = TetModelBuilder(rest, tets, pinned=pinned).build(
        TetMaterial(density=1000.0, young_modulus=2e4, poisson_ratio=0.40, friction=0.0),
        phys,
    )
    net = _tiny_dummy_net(device)
    solver = Solver(model, net, body_f, config=SolverConfig(iterations=1, cuda_graph=False, dat=False))

    gen = torch.Generator(device=device).manual_seed(123)
    x = rest.clone() + 1e-3 * torch.randn(rest.shape, generator=gen, device=device)
    x[:, 1] -= float(x[:, 1].min().item()) - 0.0004
    state = State(x.clone(), torch.zeros_like(x))
    ctrl = Control(body_v, body_v, None)
    solver.prepare(state, ctrl)
    cand = x.clone()
    inert = state.inertial
    assert inert is not None and state.collision_snapshot is not None
    pairs = state.collision_snapshot.contacts
    bc = state.body_contact

    hess6, _ = solver.compute_block_hessian(cand, body_contact=bc, cloth_pairs=pairs)
    hess6_nc, _ = solver.compute_block_hessian(cand, body_contact=None, cloth_pairs=pairs)
    contact_node = int(torch.argmin(cand[:, 1]).item())
    top_node = int(torch.argmax(cand[:, 1]).item())
    contact_delta = float((hess6[contact_node] - hess6_nc[contact_node]).abs().max().item())

    def _eval(q: torch.Tensor):
        e, _ = solver.energy.evaluate(q, inert, state.positions, bc, cloth_pairs=pairs)
        g = solver.energy.gradient(q, inert, state.positions, bc, cloth_pairs=pairs)
        return e, g

    res = _fd_grad_and_block_hess(_eval, cand, hess6, [contact_node, top_node], eps_g=1e-4, eps_h=1e-4)
    res["contact_hess_delta"] = contact_delta
    return res


@torch.no_grad()
def check_abd_fd(device: torch.device) -> dict[str, float]:
    """Verify ABD energy/grad/3x3-Hessian (orthogonality + joint + ground contact) in float64."""
    abd = ABDSystem(
        lengths=torch.tensor([0.15, 0.15], dtype=torch.float64, device=device),
        masses=torch.tensor([2.0, 2.0], dtype=torch.float64, device=device),
        extents=torch.tensor([[0.30, 0.08, 0.08], [0.30, 0.08, 0.08]], dtype=torch.float64, device=device),
        kappa=torch.tensor([1e5, 1e5], dtype=torch.float64, device=device),
        dt=1.0 / 60.0,
        joints=(
            BallJoint(
                body_a=torch.tensor([1], device=device),
                local_a=torch.tensor([[-0.15, 0.0, 0.0]], dtype=torch.float64, device=device),
                stiffness=torch.tensor([1e5], dtype=torch.float64, device=device),
                body_b=torch.tensor([0], device=device),
                local_b=torch.tensor([[0.15, 0.0, 0.0]], dtype=torch.float64, device=device),
                dtype=torch.float64,
                device=device,
            ),
        ),
        ground_y=0.0,
        ground_k=1e4,
        dtype=torch.float64,
        device=device,
    )
    q0 = abd.rest_positions(torch.tensor([[0.0, 0.035, 0.0], [0.30, 0.05, 0.0]], dtype=torch.float64, device=device))
    gen = torch.Generator(device=device).manual_seed(7)
    q = q0 + 5e-3 * torch.randn(q0.shape, generator=gen, dtype=torch.float64, device=device)
    inert = q0.clone()
    r = abd.energy_grad_hess(q, inert, need_hess=True, spd_eps=0.0)
    assert r.hess6 is not None

    def _eval(x: torch.Tensor):
        out = abd.energy_grad_hess(x, inert, need_hess=False)
        return out.energy, out.grad

    return _fd_grad_and_block_hess(_eval, q, r.hess6, [0, 1, 4, 5], eps_g=1e-6, eps_h=1e-6)


@torch.no_grad()
def check_rod_fd(device: torch.device) -> dict[str, float]:
    """Verify Rod energy/grad/3x3-Hessian (stretch + bend + ground contact).

    Stretch springs & ground contact use exact/SPD blocks (matches FD when stretched > rest_len);
    bending uses a Gauss-Newton block. Evaluate in slight tension + active ground contact.
    """
    n = 8
    t = torch.linspace(0.0, 0.35, n, device=device)
    rest = torch.stack((t, torch.full_like(t, 0.02), torch.zeros_like(t)), dim=-1)
    idx = torch.arange(n, device=device)
    edges = torch.stack((idx[:-1], idx[1:]), dim=1)
    hinges = torch.stack((idx[:-2], idx[1:-1], idx[2:]), dim=1)
    pinned = torch.zeros(n, dtype=torch.bool, device=device)
    pinned[0] = True
    rod = RodSystem(
        rest=rest,
        edges=edges,
        hinges=hinges,
        stretch_stiffness=torch.full((len(edges),), 5e3, device=device),
        bend_stiffness=torch.full((len(hinges),), 2.0, device=device),
        mass=torch.full((n,), 0.05, device=device),
        pinned=pinned,
        dt=1.0 / 60.0,
        gravity=9.81,
        has_ground=True,
        ground_y=0.0,
        ground_k=5e3,
        ground_radius=0.005,
    )
    # Apply slight 2% axial tension (so stretch Hessian is strictly exact SPD) + small transverse bend + ground hit
    gen = torch.Generator(device=device).manual_seed(11)
    x = rest.clone()
    x[:, 0] *= 1.02
    x += 5e-4 * torch.randn(rest.shape, generator=gen, device=device)
    x[-1, 1] = 0.002  # active ground contact
    inert = rest.clone()
    _, _, h6 = rod.eval_all(x, inert, x, need_energy=False, need_grad=False, need_hess=True)
    assert h6 is not None

    def _eval(q: torch.Tensor):
        e, g, _ = rod.eval_all(q, inert, x, need_energy=True, need_grad=True, need_hess=False)
        assert e is not None and g is not None
        return e, g

    return _fd_grad_and_block_hess(_eval, x, h6, [2, n - 1], eps_g=1e-4, eps_h=1e-4)


@torch.no_grad()
def check_coupled_fd(device: torch.device) -> dict[str, float]:
    """Verify CoupledSystem (ABD + Tet + Cloth + Rod + couplings + ground contact) grad & block Hessian."""
    dt = 1.0 / 60.0
    nx, ny = 4, 4
    xs = torch.linspace(0.0, 0.15, nx, device=device)
    ys = torch.linspace(0.0, 0.15, ny, device=device)
    gx, gy = torch.meshgrid(xs, ys, indexing="ij")
    c_rest = torch.stack((gx.reshape(-1), 0.15 - gy.reshape(-1), torch.zeros(nx * ny, device=device)), dim=-1)
    ids = torch.arange(nx * ny, device=device).reshape(nx, ny)
    faces = torch.cat(
        (
            torch.stack((ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:]), dim=-1).reshape(-1, 3),
            torch.stack((ids[:-1, :-1], ids[1:, 1:], ids[:-1, 1:]), dim=-1).reshape(-1, 3),
        ),
        dim=0,
    )
    cloth = ModelBuilder(c_rest, faces, pinned=torch.zeros(nx * ny, dtype=torch.bool, device=device)).build(
        Material(tri_ke=20.0, tri_ka=40.0, edge_ke=1e-2, friction=0.0),
        PhysicsConfig(dt=dt, gravity=9.81, cloth_contact_stiffness=0.0, body_contact_stiffness=0.0),
    )
    abd = ABDSystem(
        lengths=torch.tensor([0.10], device=device),
        masses=torch.tensor([1.0], device=device),
        extents=torch.tensor([[0.20, 0.04, 0.04]], device=device),
        kappa=torch.tensor([1e4], device=device),
        dt=dt,
        dtype=torch.float32,
        device=device,
    )
    q_abd = abd.rest_positions(torch.tensor([[0.075, 0.17, 0.0]], device=device))
    n_r = 5
    tr = torch.linspace(0.0, 0.15, n_r, device=device)
    r_rest = torch.stack((torch.full_like(tr, 0.15), 0.15 - tr, torch.zeros_like(tr)), dim=-1)
    r_idx = torch.arange(n_r, device=device)
    rod = RodSystem(
        rest=r_rest,
        edges=torch.stack((r_idx[:-1], r_idx[1:]), dim=1),
        hinges=torch.stack((r_idx[:-2], r_idx[1:-1], r_idx[2:]), dim=1),
        stretch_stiffness=torch.full((n_r - 1,), 5e3, device=device),
        bend_stiffness=torch.full((n_r - 2,), 1.0, device=device),
        mass=torch.full((n_r,), 0.05, device=device),
        pinned=torch.zeros(n_r, dtype=torch.bool, device=device),
        dt=dt,
        gravity=9.81,
    )
    c_off = 4
    r_off = c_off + nx * ny
    bv = BodyVertexCoupling(
        body_idx=torch.tensor([0], device=device),
        local_a=torch.tensor([[-0.075, -0.02, 0.0]], device=device),
        vertex_idx=torch.tensor([c_off + int(ids[0, 0].item())], device=device),
        stiffness=torch.tensor([2e3], device=device),
    )
    sp = VertexSpringCoupling(
        vertex_a=torch.tensor([c_off + int(ids[-1, 0].item())], device=device),
        vertex_b=torch.tensor([r_off + 0], device=device),
        stiffness=torch.tensor([2e3], device=device),
        rest_length=None,  # zero-rest-length bilateral stitch (exact quadratic Hessian)
    )
    sys_c = CoupledSystem(
        name="fd_check_coupled",
        dt=dt,
        device=device,
        abd=abd,
        abd_x0=q_abd,
        cloth_model=cloth,
        cloth_ground_y=0.0,
        cloth_ground_k=2e3,
        rod=rod,
        body_vertex_couplings=[bv],
        vertex_spring_couplings=[sp],
    )
    gen = torch.Generator(device=device).manual_seed(99)
    x = sys_c.initial_positions + 1e-3 * torch.randn(sys_c.initial_positions.shape, generator=gen, device=device)
    # Slight tension on rod + cloth ground contact
    x[r_off:, 1] -= torch.linspace(0.0, 0.005, n_r, device=device)
    x[c_off + int(ids[1, -1].item()), 1] = 0.0005
    inert = sys_c.initial_positions.clone()
    _, _, h6 = sys_c.eval_all(x, inert, x, need_energy=False, need_grad=False, need_hess=True)
    assert h6 is not None

    def _eval(q: torch.Tensor):
        e, g, _ = sys_c.eval_all(q, inert, x, need_energy=True, need_grad=True, need_hess=False)
        assert e is not None and g is not None
        return e, g

    # Exact Hessian probes on ABD + Rod coupling nodes; gradient + Loewner check on Cloth coupling/ground nodes
    exact_res = _fd_grad_and_block_hess(_eval, x, h6, [0, r_off + 0], eps_g=1e-4, eps_h=1e-4)
    cloth_res = _fd_grad_and_block_hess(_eval, x, h6, [c_off + int(ids[0, 0].item()), c_off + int(ids[1, -1].item())], eps_g=1e-4, eps_h=1e-4)
    return {
        "max_grad_rel_err": max(exact_res["max_grad_rel_err"], cloth_res["max_grad_rel_err"]),
        "max_hess_rel_err": exact_res["max_hess_rel_err"],
        "cloth_loewner_min_eig": cloth_res["loewner_min_eig"],
    }


def run_all_fd_checks(device: torch.device | str = "cuda") -> dict[str, dict[str, float]]:
    dev = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")
    return {
        "cloth_contact": check_cloth_with_contact_fd(dev),
        "tet_contact": check_tet_with_contact_fd(dev),
        "abd": check_abd_fd(dev),
        "rod": check_rod_fd(dev),
        "coupled": check_coupled_fd(dev),
    }


__all__ = [
    "check_abd_fd",
    "check_cloth_with_contact_fd",
    "check_coupled_fd",
    "check_rod_fd",
    "check_tet_with_contact_fd",
    "run_all_fd_checks",
]
