"""Float64 finite-difference, PSD eigenvalue, O(3) equivariance, and GPU kernel tests
for exact C^2 tangential Coulomb friction 3x3 SPD Hessian blocks (PROB-003).
"""
from __future__ import annotations

import math
import types

import pytest
import torch

from nedo.config import Material, PhysicsConfig, SolverConfig
from nedo.energy.cloth_hessian import (
    add_contact_hessian6,
    cloth_block_hessian6,
    cloth_block_hessian6_packed,
    friction_hessian_sym6,
    min_eigenvalue,
    sym6_to_matrix,
)
from nedo.energy.physical import Energy
from nedo.model import ModelBuilder
from nedo.state import BodyContact, ContactPairs, ContactPlanes, ContactSnapshot, State


def _friction_energy_f64(
    relative: torch.Tensor,
    normal: torch.Tensor,
    friction_load: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    """Exact float64 C^2 IPC friction potential matching ``nedo.energy.contact.friction_work``."""
    n = normal / normal.norm(dim=-1, keepdim=True).clamp_min(1e-30)
    tangent = relative - (relative * n).sum(dim=-1, keepdim=True) * n
    dist2 = (tangent * tangent).sum(dim=-1)
    pos = dist2 > 1e-28
    dist = torch.where(pos, torch.sqrt(torch.where(pos, dist2, torch.ones_like(dist2))), torch.zeros_like(dist2))
    val_stick = friction_load * (dist2 / epsilon) * (1.0 - dist / (3.0 * epsilon))
    val_slip = friction_load * (dist - epsilon / 3.0)
    return torch.where(dist < epsilon, val_stick, val_slip)


def _friction_grad_f64(
    relative: torch.Tensor,
    normal: torch.Tensor,
    friction_load: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    """Analytical first-order gradient of ``_friction_energy_f64`` matching ``contact.friction_work``."""
    n = normal / normal.norm(dim=-1, keepdim=True).clamp_min(1e-30)
    tangent = relative - (relative * n).sum(dim=-1, keepdim=True) * n
    dist = tangent.norm(dim=-1)
    ratio = (dist / epsilon).clamp_max(1.0)
    deriv = torch.where(dist < epsilon, friction_load * ratio * (2.0 - ratio), friction_load)
    pos = dist > 0.0
    t_dir = torch.where(pos.unsqueeze(-1), tangent / dist.clamp_min(1e-30).unsqueeze(-1), torch.zeros_like(tangent))
    grad = deriv.unsqueeze(-1) * t_dir
    return grad - (grad * n).sum(dim=-1, keepdim=True) * n


def _fd_friction_hessian_f64(
    relative: torch.Tensor,
    normal: torch.Tensor,
    friction_load: torch.Tensor,
    epsilon: float,
    h: float,
) -> torch.Tensor:
    """Central finite-difference 3x3 Hessian of ``_friction_grad_f64`` in float64."""
    hess = torch.zeros((*relative.shape[:-1], 3, 3), dtype=torch.float64, device=relative.device)
    for axis in range(3):
        delta = torch.zeros_like(relative)
        delta[..., axis] = h
        gp = _friction_grad_f64(relative + delta, normal, friction_load, epsilon)
        gm = _friction_grad_f64(relative - delta, normal, friction_load, epsilon)
        hess[..., :, axis] = (gp - gm) / (2.0 * h)
    return 0.5 * (hess + hess.transpose(-1, -2))


def _make_oblique_normals() -> torch.Tensor:
    raw = torch.tensor(
        [
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],          # triggers |n_x| >= 0.9 branch in stick basis
            [-0.95, 0.25, -0.19],     # triggers |n_x| >= 0.9 oblique branch
            [0.35, -0.72, 0.60],
            [-0.21, 0.44, -0.87],
        ],
        dtype=torch.float64,
    )
    return raw / raw.norm(dim=-1, keepdim=True)


def test_friction_hessian_f64_finite_difference_all_regimes() -> None:
    """Verify exact Float64 FD match (< 1e-6 rel error) across stick, transition, and slip."""
    eps = 2.5e-4
    normals = _make_oblique_normals()
    # Ratios spanning exact stick (0), near-stick, transition (0 < u < 1), and slip (u > 1)
    ratios = [0.0, 1e-4, 0.15, 0.5, 0.85, 0.99, 1.01, 2.5, 12.0, 80.0]

    for idx in range(len(normals)):
        n = normals[idx]
        # Construct deterministic unit tangent orthogonal to n
        ref = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64) if abs(float(n[0])) >= 0.9 else torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
        t0 = torch.linalg.cross(n, ref)
        t0 = t0 / t0.norm()
        b0 = torch.linalg.cross(n, t0)
        t_unit = math.cos(0.7 * idx + 0.3) * t0 + math.sin(0.7 * idx + 0.3) * b0

        rels = []
        loads = []
        for r_i, u in enumerate(ratios):
            # Include a non-zero normal component to verify exact tangential projection (I - n n^T)
            normal_comp = (0.37 * (r_i - 4.0) * eps) * n
            rels.append(normal_comp + (u * eps) * t_unit)
            loads.append(1.5 + 3.0 * (r_i % 4))

        rel_t = torch.stack(rels, dim=0)
        n_t = n.unsqueeze(0).expand_as(rel_t)
        load_t = torch.tensor(loads, dtype=torch.float64)

        h_ana = sym6_to_matrix(friction_hessian_sym6(rel_t, n_t, load_t, eps))
        # Step h = 1e-7 * eps stays inside smooth regions (away from the d=eps boundary)
        h_fd = _fd_friction_hessian_f64(rel_t, n_t, load_t, eps, h=1e-7 * eps)

        for r_i, u in enumerate(ratios):
            diff = float((h_ana[r_i] - h_fd[r_i]).norm())
            denom = max(float(h_fd[r_i].norm()), 1e-30)
            rel_err = diff / denom
            assert rel_err < 1e-6, f"normal#{idx} u={u}: rel_err={rel_err:.3e}"


def test_friction_hessian_f64_eigenvalues_spd_and_continuity() -> None:
    """Verify exact closed-form eigenvalues, strict PSD (>= 0), and C^2 continuity at d = eps."""
    eps = 1.6666667e-4
    normals = _make_oblique_normals()
    load = torch.full((len(normals),), 4.2, dtype=torch.float64)

    # 1. Exact stick (d = 0): eigenvalues must be [0, 2L/eps, 2L/eps]
    rel_zero = 0.01 * normals  # pure normal motion -> zero tangential slip
    h_stick = sym6_to_matrix(friction_hessian_sym6(rel_zero, normals, load, eps))
    evals_stick = torch.linalg.eigvalsh(h_stick)
    k_stick = 2.0 * 4.2 / eps
    assert float(evals_stick[:, 0].abs().max()) < 1e-10 * k_stick
    torch.testing.assert_close(evals_stick[:, 1], torch.full((len(normals),), k_stick, dtype=torch.float64), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(evals_stick[:, 2], torch.full((len(normals),), k_stick, dtype=torch.float64), rtol=1e-12, atol=1e-12)

    # 2. Transition (u = 0.4): eigenvalues must be [0, 2L/eps*(1-u), L/eps*(2-u)]
    u = 0.4
    ref = torch.where(normals[:, 0:1].abs() >= 0.9, torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float64), torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64))
    t_dir = torch.linalg.cross(normals, ref, dim=-1)
    t_dir = t_dir / t_dir.norm(dim=-1, keepdim=True)
    h_trans = sym6_to_matrix(friction_hessian_sym6((u * eps) * t_dir, normals, load, eps))
    evals_trans = torch.linalg.eigvalsh(h_trans)
    assert float(evals_trans[:, 0].min()) >= -1e-10 * k_stick
    torch.testing.assert_close(
        evals_trans[:, 1], torch.full((len(normals),), (2.0 * 4.2 / eps) * (1.0 - u), dtype=torch.float64), rtol=1e-12, atol=1e-12
    )
    torch.testing.assert_close(
        evals_trans[:, 2], torch.full((len(normals),), (4.2 / eps) * (2.0 - u), dtype=torch.float64), rtol=1e-12, atol=1e-12
    )

    # 3. Slip (u = 5.0): eigenvalues must be [0, 0, L / (5 eps)]
    u_slip = 5.0
    h_slip = sym6_to_matrix(friction_hessian_sym6((u_slip * eps) * t_dir, normals, load, eps))
    evals_slip = torch.linalg.eigvalsh(h_slip)
    k_slip = 4.2 / (u_slip * eps)
    assert float(evals_slip[:, 0].min()) >= -1e-12 * k_slip
    assert float(evals_slip[:, 1].abs().max()) <= 1e-12 * k_slip
    torch.testing.assert_close(evals_slip[:, 2], torch.full((len(normals),), k_slip, dtype=torch.float64), rtol=1e-12, atol=1e-12)

    # 4. Continuity across transition -> slip boundary (u = 1 - 1e-7 vs u = 1 + 1e-7)
    h_minus = sym6_to_matrix(friction_hessian_sym6(((1.0 - 1e-7) * eps) * t_dir, normals, load, eps))
    h_plus = sym6_to_matrix(friction_hessian_sym6(((1.0 + 1e-7) * eps) * t_dir, normals, load, eps))
    rel_jump = float((h_minus - h_plus).norm() / h_plus.norm())
    assert rel_jump < 1e-6, f"Discontinuity at d=eps boundary: rel_jump={rel_jump:.3e}"

    # 5. Inactive / zero load -> identically zero
    h_zero = friction_hessian_sym6((0.3 * eps) * t_dir, normals, torch.zeros_like(load), eps)
    assert float(h_zero.abs().max()) == 0.0


def test_friction_hessian_o3_equivariance() -> None:
    """Verify exact O(3) equivariance H(R r, R n) = R H(r, n) R^T for rotations and reflections."""
    gen = torch.Generator().manual_seed(42)
    eps = 3.0e-4
    n = torch.randn((16, 3), generator=gen, dtype=torch.float64)
    n = n / n.norm(dim=-1, keepdim=True)
    r = torch.randn((16, 3), generator=gen, dtype=torch.float64) * eps
    r[:4] = 0.0  # pure stick
    r[4:10] *= 0.4  # transition
    r[10:] *= 4.0  # slip
    loads = torch.rand((16,), generator=gen, dtype=torch.float64) * 5.0 + 0.5

    h_orig = sym6_to_matrix(friction_hessian_sym6(r, n, loads, eps))
    for det_sign in (1.0, -1.0):
        q, _ = torch.linalg.qr(torch.randn((3, 3), generator=gen, dtype=torch.float64))
        if torch.linalg.det(q) * det_sign < 0:
            q[:, 0] *= -1.0
        h_rot = sym6_to_matrix(friction_hessian_sym6(r @ q.T, n @ q.T, loads, eps))
        h_exp = q @ h_orig @ q.T
        rel_err = float((h_rot - h_exp).norm() / h_exp.norm())
        assert rel_err < 1e-12, f"O(3) equivariance failed (det={det_sign}): rel_err={rel_err:.3e}"


def _grid_mesh(n: int, h: float, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    xs = torch.arange(n, device=device, dtype=torch.float32) * h
    gx, gy = torch.meshgrid(xs, xs, indexing="ij")
    rest = torch.stack((gx, gy, torch.zeros_like(gx)), dim=-1).reshape(-1, 3)
    idx = torch.arange(n * n, device=device).reshape(n, n)
    a, b = idx[:-1, :-1].reshape(-1), idx[:-1, 1:].reshape(-1)
    c, d = idx[1:, :-1].reshape(-1), idx[1:, 1:].reshape(-1)
    faces = torch.cat((torch.stack((a, c, d), dim=1), torch.stack((a, d, b), dim=1)), dim=0)
    return rest, faces


@pytest.mark.cuda
def test_gpu_cloth_hessian_body_and_cloth_friction_matches_analytic_and_spd() -> None:
    """Verify Warp body-contact and cloth-pair friction Hessians match float64 reference & stay SPD."""
    device = torch.device("cuda:0")
    rest, faces = _grid_mesh(5, 0.02, device)
    dt = 1.0 / 60.0
    radius = 0.002
    stiffness = 1500.0
    mu_fric = 0.45
    fric_eps_vel = 0.01
    eps_f = fric_eps_vel * dt

    material = Material(density=0.25, tri_ke=35.0, tri_ka=70.0, edge_ke=0.005, friction=mu_fric)
    for contact_model in ("cubic", "ipc"):
        physics = PhysicsConfig(
            dt=dt,
            body_contact_radius=radius,
            body_contact_stiffness=stiffness,
            cloth_contact_radius=radius,
            cloth_contact_stiffness=stiffness,
            friction_eps=fric_eps_vel,
            contact_model=contact_model,
            barrier_eps=1e-3,
        )
        model = ModelBuilder(rest, faces).build(material, physics)
        energy = Energy(model, SolverConfig(dat=False, cuda_graph=False))

        nv = len(rest)
        x = rest.clone()
        # Craft distinct relative tangential displacements covering stick, transition, and slip
        current = x.clone()
        current[0:8, 0] -= 0.0               # pure stick
        current[8:16, 0] -= 0.45 * eps_f     # transition
        current[16:, 0] -= 4.0 * eps_f       # slip
        current[16:, 1] -= 1.5 * eps_f

        normals = torch.zeros_like(x)
        normals[:, 2] = 1.0
        normals[1::3] = torch.nn.functional.normalize(
            torch.tensor([0.3, -0.4, 0.86], device=device, dtype=torch.float32), dim=0
        )
        gaps = torch.full((nv,), 0.0012, device=device)
        gaps[::5] = 0.003  # inactive contacts
        points = x - normals * gaps[:, None]
        body_disp = torch.zeros_like(points)
        body_disp[3:6, 1] = 0.3 * eps_f  # moving body displacement
        planes = ContactPlanes(points[:, None, :], body_disp[:, None, :], normals[:, None, :])

        # Compare explicit current vs implicit current cached by Energy.gradient (locked bench_v2 path)
        _ = energy.gradient(x, x, current, planes, cloth_pairs=None)
        h_explicit, _ = cloth_block_hessian6(model, x, body_contact=planes, current=current, spd_floor=0.0)
        h_no_fric, _ = cloth_block_hessian6(
            model, x, body_contact=planes, current=current, body_friction=0.0, spd_floor=0.0
        )
        h_base, _ = cloth_block_hessian6(model, x, spd_floor=0.0)
        h_add_implicit = h_base.clone()
        add_contact_hessian6(model, x, h_add_implicit, body_contact=planes)
        h_add_explicit = h_base.clone()
        add_contact_hessian6(model, x, h_add_explicit, body_contact=planes, current=current)

        torch.testing.assert_close(h_add_implicit, h_add_explicit, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(h_explicit, h_add_explicit, rtol=1e-5, atol=1e-4)

        # Calling without current on a fresh x (no matching Energy call) must not fabricate stick stiffness
        x_fresh = x.clone()
        h_no_ref, _ = cloth_block_hessian6(model, x_fresh, body_contact=planes, spd_floor=0.0)
        torch.testing.assert_close(h_no_ref, h_no_fric, rtol=1e-5, atol=1e-4)

        # Analytic friction contribution from float64 reference
        d_f64 = gaps.double()
        if contact_model == "ipc":
            pen = (radius - d_f64).clamp_min(0.0)
            load = torch.where(
                d_f64 < radius,
                (stiffness / 3.0) * (2.0 * pen * (-torch.log((d_f64 / radius).clamp_min(1e-12))) + pen * pen / d_f64.clamp_min(1e-12)),
                torch.zeros_like(d_f64),
            )
        else:
            pen = (radius - d_f64).clamp_min(0.0)
            load = stiffness * (pen / radius) * pen

        rel = (x - current - body_disp).double()
        expected_fric = sym6_to_matrix(friction_hessian_sym6(rel, normals.double(), mu_fric * load, eps_f))
        actual_fric = sym6_to_matrix(h_explicit).double() - sym6_to_matrix(h_no_fric).double()

        rel_err = float((actual_fric - expected_fric).norm() / expected_fric.norm().clamp_min(1e-12))
        assert rel_err < 1e-4, f"{contact_model} body friction block rel_err={rel_err:.3e}"
        assert float(min_eigenvalue(h_explicit).min()) > 0.0
        assert float(min_eigenvalue(h_add_implicit).min()) > 0.0

    # Cloth VT pair friction check
    centroid = torch.tensor([1.0 / 30.0, 1.0 / 30.0, 0.001], device=device)
    rest_vt = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.1, 0.0, 0.0],
            [0.0, 0.1, 0.0],
            centroid.tolist(),
            (centroid + torch.tensor([0.01, 0.0, 0.02], device=device)).tolist(),
            (centroid + torch.tensor([0.0, 0.01, 0.02], device=device)).tolist(),
        ],
        device=device,
    )
    faces_vt = torch.tensor([[0, 1, 2], [3, 4, 5]], device=device)
    empty = torch.empty(0, dtype=torch.int32, device=device)
    pairs_vt = ContactPairs(
        torch.tensor([3], dtype=torch.int32, device=device),
        torch.tensor([0], dtype=torch.int32, device=device),
        empty,
        empty,
    )
    physics_vt = PhysicsConfig(
        dt=dt,
        body_contact_radius=radius,
        body_contact_stiffness=stiffness,
        cloth_contact_radius=radius,
        cloth_contact_stiffness=stiffness,
        friction_eps=fric_eps_vel,
        contact_model="ipc",
        barrier_eps=1e-3,
    )
    model_vt = ModelBuilder(rest_vt, faces_vt).build(material, physics_vt)
    cur_vt = rest_vt.clone()
    cur_vt[3, 0] -= 0.5 * eps_f  # transition slip along x

    h_vt_fric, _ = cloth_block_hessian6(
        model_vt, rest_vt, cloth_pairs=pairs_vt, current=cur_vt, cloth_friction=mu_fric, spd_floor=0.0
    )
    h_vt_nofric, _ = cloth_block_hessian6(
        model_vt, rest_vt, cloth_pairs=pairs_vt, current=cur_vt, cloth_friction=0.0, spd_floor=0.0
    )
    # Default cloth_friction is 0.0 (opt-in) to avoid diagonal co-motion locking on pinched multi-layer cloth.
    h_vt_default, _ = cloth_block_hessian6(model_vt, rest_vt, cloth_pairs=pairs_vt, current=cur_vt, spd_floor=0.0)
    torch.testing.assert_close(h_vt_default, h_vt_nofric, rtol=1e-6, atol=1e-6)
    actual_vt_fric = sym6_to_matrix(h_vt_fric).double() - sym6_to_matrix(h_vt_nofric).double()
    d0 = 0.001
    pen0 = radius - d0
    load0 = (stiffness / 3.0) * (2.0 * pen0 * (-math.log(d0 / radius)) + pen0 * pen0 / d0)
    expected_pair_fric = sym6_to_matrix(
        friction_hessian_sym6(
            torch.tensor([[0.5 * eps_f, 0.0, 0.0]], dtype=torch.float64, device=device),
            torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64, device=device),
            torch.tensor([mu_fric * load0], dtype=torch.float64, device=device),
            eps_f,
        )
    )[0]
    for v_id, w in ((3, 1.0), (0, -1.0 / 3.0), (1, -1.0 / 3.0), (2, -1.0 / 3.0)):
        exp_v = (w * w) * expected_pair_fric
        err_v = float((actual_vt_fric[v_id] - exp_v).norm() / exp_v.norm())
        assert err_v < 1e-4, f"VT vertex {v_id} friction block rel_err={err_v:.3e}"
    assert float(min_eigenvalue(h_vt_fric).min()) > 0.0


@pytest.mark.cuda
def test_gpu_packed_cloth_hessian_with_friction_matches_single() -> None:
    """Verify ``cloth_block_hessian6_packed`` matches per-episode blocks with active friction."""
    device = torch.device("cuda:0")
    dt = 1.0 / 60.0
    material = Material(density=0.25, tri_ke=35.0, tri_ka=70.0, edge_ke=0.005, friction=0.45)
    physics = PhysicsConfig(
        dt=dt,
        body_contact_radius=0.002,
        body_contact_stiffness=1500.0,
        cloth_contact_radius=0.002,
        cloth_contact_stiffness=1500.0,
        friction_eps=0.01,
        contact_model="ipc",
        barrier_eps=1e-3,
    )
    empty_pairs = ContactPairs(*(torch.empty(0, dtype=torch.int32, device=device) for _ in range(4)))
    episodes = []
    xs = []
    for n in (4, 5):
        rest, faces = _grid_mesh(n, 0.02, device)
        model = ModelBuilder(rest, faces).build(material, physics)
        solver = types.SimpleNamespace(model=model)
        x = rest.clone()
        pos_prev = rest.clone()
        pos_prev[:, 0] -= 0.5 * physics.friction_eps * dt
        normals = torch.zeros_like(x)
        normals[:, 2] = 1.0
        gaps = torch.full((len(x),), 0.0012, device=device)
        pts = x - normals * gaps[:, None]
        disp = torch.zeros_like(pts)
        bc = BodyContact.single(
            pts, disp, torch.zeros(len(x), dtype=torch.int64, device=device),
            torch.full((len(x), 3), 1.0 / 3.0, device=device), normals, gaps.abs(),
        )
        state = State(
            positions=pos_prev,
            velocity=torch.zeros_like(x),
            inertial=x,
            candidate=x,
            collision_snapshot=ContactSnapshot(x, empty_pairs),
            body_contact=bc,
        )
        episodes.append(types.SimpleNamespace(solver=solver, state=state, cloth_contact=False))
        xs.append(x)

    packed_h6, _ = cloth_block_hessian6_packed(episodes, torch.cat(xs, dim=0), spd_floor=0.0)
    offset = 0
    for ep, x in zip(episodes, xs):
        single_h6, _ = cloth_block_hessian6(
            ep.solver.model, x, body_contact=ep.state.body_contact, current=ep.state.positions, spd_floor=0.0
        )
        torch.testing.assert_close(packed_h6[offset:offset + len(x)], single_h6, rtol=1e-5, atol=1e-4)
        offset += len(x)


@pytest.mark.cuda
def test_cloth_ipc_problem_eval_f64_hess6_includes_contact_friction() -> None:
    """Regression test: ClothIPCProblem.eval_f64(..., need_hess_diag=True) must pass ``current``
    into ``add_contact_hessian6`` so body-contact tangential friction curvature is populated
    even when eval_f32 skips energy/grad (keeping cloth_friction opt-in per docstring)."""
    from nedo.bench_v2.scenes_batch1 import build_scene

    device = torch.device("cuda:0")
    prob = build_scene("manip_cloth_pinch_lift", device=device)
    x_c = prob.initial_positions.clone()
    b_c = prob.initial_body()
    # Compress layers within d_hat=2mm of plates (y=0, y=11mm) so body-contact IPC & friction are active.
    x_c[prob.layer_slices[0], 1] = 0.0010
    x_c[prob.layer_slices[1], 1] = 0.0022
    x_c[prob.layer_slices[2], 1] = 0.0100
    ctrl = prob.control_at(0)
    ctx = prob.prepare_step(x_c.clone(), None if b_c is None else b_c.clone(), ctrl)
    x_test = x_c.clone()
    x_test[:, 0] += 5e-5    # tangential slip inside stick/transition friction zone
    _, _, h6 = prob.eval_f64(x_test, x_c, x_c, ctx, need_grad=True, need_hess_diag=True)
    assert h6 is not None
    h33 = sym6_to_matrix(h6.double())
    eigvals = torch.linalg.eigvalsh(h33)
    assert float(eigvals.min().item()) > 0.0
    # Verify body-contact friction is present (never silently zeroed by current=None)
    # and matches explicit current=x_c with default opt-in cloth_friction=0.0.
    pairs = ctx.collision_snapshot.contacts if ctx.collision_snapshot is not None else prob._empty_pairs
    h6_nofric, _ = cloth_block_hessian6(prob.model, x_test.float(), geometric=False)
    add_contact_hessian6(
        prob.model, x_test.float(), h6_nofric,
        body_contact=ctx.body_contact, cloth_pairs=pairs,
        current=None, body_friction=0.0, cloth_friction=0.0,
    )
    h6_expected, _ = cloth_block_hessian6(prob.model, x_test.float(), geometric=False)
    add_contact_hessian6(
        prob.model, x_test.float(), h6_expected,
        body_contact=ctx.body_contact, cloth_pairs=pairs,
        current=x_c.float(),
    )
    body_diff = float((h6.float() - h6_nofric).norm().item())
    assert body_diff > 1e3, f"Expected active body friction Hessian, got body_diff={body_diff:.3e}"
    torch.testing.assert_close(h6.float(), h6_expected, rtol=1e-5, atol=1e-4)
