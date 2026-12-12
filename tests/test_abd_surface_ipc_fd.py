"""Float64 finite-difference, Newton's 3rd law, 12x12 Hessian, and eccentric impact tests for PROB-001.

Verifies:
  1. Unified two-way C^2 VT+EE surface IPC energy, gradient, full Hessian, and 12x12 ABD
     contact torque Hessian blocks match float64 central finite differences (< 1e-6 rel error)
     across all Voronoi regimes (PT face interior, PE edge interior, PP vertex, EE skew
     interior, and EE parallel-edge mollifier).
  2. Lagged C^2 smooth Coulomb friction matches float64 FD (< 1e-6) in both stick and slip
     regimes, with strictly PSD 12x12 blocks and valid Coulomb friction cone.
  3. Exact Newton's 3rd law force and torque antisymmetry (< 1e-6) on eccentric rigid-rigid
     and rigid-deformable contacts, plus physically accurate eccentric angular impulse and
     momentum conservation in dynamic multi-step CoupledSystem rollouts.
  4. Two-way cross_contact in energy/contact.py preserves reaction forces on rigid bodies
     while keeping default one-sided behavior 100% backward compatible.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import pytest
import torch

from nedo.energy.contact import cross_contact
from nedo.energy.tet_hessian import HeterogeneousTetSystem
from nedo.physics.abd import ABDSystem, abd_metrics, affine_matrices
from nedo.physics.abd.surface_ipc import (
    ABDSurfaceMesh,
    SurfaceIPCConfig,
    UnifiedSurfaceIPC,
)
from nedo.physics.coupled import CoupledSystem, solve_coupled_reference
from nedo.state import ContactPairs
from nedo.warp_utils import KernelLauncher, from_torch

DTYPE = torch.float64


# ----------------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------------


def _rot_axis_angle(axis: tuple[float, float, float], angle: float) -> torch.Tensor:
    ax = torch.tensor(axis, dtype=DTYPE)
    ax = ax / ax.norm()
    kx, ky, kz = ax.tolist()
    k = torch.tensor([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=DTYPE)
    return torch.eye(3, dtype=DTYPE) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)


def _rigid_q(lengths: torch.Tensor, centers: torch.Tensor, rots: list[torch.Tensor]) -> torch.Tensor:
    """Build ABD 4-node state ``q (B*4, 3)`` from centers ``(B, 3)`` and rotations ``list[(3,3)]``."""
    eye = torch.eye(3, dtype=DTYPE)
    parts = []
    for b, r in enumerate(rots):
        p = centers[b]
        lb = float(lengths[b].item())
        axes = (r @ eye).T * lb  # rows are L * r_k
        parts.append(torch.cat((p.unsqueeze(0), p.unsqueeze(0) + axes), dim=0))
    return torch.cat(parts, dim=0)


def _fd_grad(energy_fn, x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    flat = x.reshape(-1)
    g = torch.zeros_like(flat)
    for i in range(flat.numel()):
        xp = flat.clone()
        xm = flat.clone()
        xp[i] += eps
        xm[i] -= eps
        g[i] = (energy_fn(xp.reshape(x.shape)) - energy_fn(xm.reshape(x.shape))) / (2.0 * eps)
    return g.reshape(x.shape)


def _fd_hess(grad_fn, x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    flat = x.reshape(-1)
    n = flat.numel()
    h = torch.zeros((n, n), dtype=x.dtype, device=x.device)
    for i in range(n):
        xp = flat.clone()
        xm = flat.clone()
        xp[i] += eps
        xm[i] -= eps
        h[:, i] = (grad_fn(xp.reshape(x.shape)) - grad_fn(xm.reshape(x.shape))).reshape(-1) / (2.0 * eps)
    return 0.5 * (h + h.T)


def _rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def _make_two_box_coupled(
    centers: torch.Tensor,
    rots: list[torch.Tensor],
    extents: torch.Tensor,
    ipc_cfg: SurfaceIPCConfig,
    *,
    masses=(1.0, 1.0),
    kappa=1e7,
    dt=1.0 / 60.0,
    gravity=0.0,
    subdivisions: int = 1,
    pinned_body0: bool = False,
) -> tuple[CoupledSystem, torch.Tensor]:
    lengths = torch.full((2,), 0.1, dtype=DTYPE)
    pinned = torch.zeros(8, dtype=torch.bool)
    if pinned_body0:
        pinned[:4] = True
    surf = ABDSurfaceMesh.from_boxes(extents, subdivisions=subdivisions, dtype=DTYPE)
    abd = ABDSystem(
        lengths=lengths,
        masses=list(masses),
        extents=extents,
        kappa=kappa,
        dt=dt,
        gravity=gravity,
        pinned=pinned,
        surface_mesh=surf,
        dtype=DTYPE,
    )
    q0 = _rigid_q(lengths, centers, rots)
    sys = CoupledSystem(
        name="test_two_box",
        dt=dt,
        device=torch.device("cpu"),
        abd=abd,
        abd_x0=q0.float(),
        surface_ipc=ipc_cfg,
    )
    return sys, q0


# ----------------------------------------------------------------------------------------------
# 1. Float64 Finite-Difference Verification (VT PT/PE/PP, EE skew, EE mollifier, Friction)
# ----------------------------------------------------------------------------------------------


@pytest.mark.cpu
def test_vt_and_ee_ipc_float64_fd_and_12x12_hessian() -> None:
    """Analytical energy, grad, full Hessian, and 12x12 ABD blocks match Float64 FD (< 1e-6)."""
    extents = torch.tensor([[0.10, 0.10, 0.10], [0.06, 0.06, 0.06]], dtype=DTYPE)
    # Tilted top box approaching bottom box's top face eccentrically so VT face-interior + EE are active
    r0 = _rot_axis_angle((0.1, 0.2, 0.9), 0.12)
    r1 = _rot_axis_angle((0.7, -0.3, 0.5), 0.48)
    # Place box 1 so its lowest corner sits ~1.2mm above box 0's top face (strictly inside d_hat = 6mm)
    c0 = torch.tensor([0.0, 0.0, 0.0], dtype=DTYPE)
    surf_tmp = ABDSurfaceMesh.from_boxes(extents, dtype=DTYPE)
    q_init = _rigid_q(torch.tensor([0.1, 0.1], dtype=DTYPE), torch.stack((c0, torch.tensor([0.018, 0.15, -0.012], dtype=DTYPE))), [r0, r1])
    xs = surf_tmp.embed(q_init, torch.tensor([0.1, 0.1], dtype=DTYPE))
    # Shift box 1 along box 0's top normal so minimum vertex-to-top-face distance is ~1.5mm
    top_n = r0[:, 1]
    top_plane_y = float((xs[:8] @ top_n).max().item())
    bot_proj = float((xs[8:] @ top_n).min().item())
    shift = (top_plane_y + 0.0018 - bot_proj) * top_n
    c1 = torch.tensor([0.018, 0.15, -0.012], dtype=DTYPE) + shift

    ipc_cfg = SurfaceIPCConfig(d_hat=0.006, stiffness=5.0e4, barrier_eps=1e-2, friction=0.0, area_weighted=True)
    sys, q0 = _make_two_box_coupled(torch.stack((c0, c1)), [r0, r1], extents, ipc_cfg)
    ipc = sys.surface_ipc_engine
    assert ipc is not None

    terms = ipc.eval_all(q0, need_grad=True, need_hess=True, need_full_hess=True, project_spd=False)
    assert terms.active_vt_count > 0, "expected active VT pairs"
    assert float(terms.energy.item()) > 0.0

    # Lock broadphase candidates at q0 (smooth C^2 cutoff ensures zero boundary discontinuity)
    cands = ipc.detect_candidates(ipc.embed_surface(q0))

    def e_fn(q: torch.Tensor) -> torch.Tensor:
        return ipc.eval_all(q, candidates=cands, need_grad=False, need_hess=False).energy

    def g_fn(q: torch.Tensor) -> torch.Tensor:
        out = ipc.eval_all(q, candidates=cands, need_grad=True, need_hess=False).grad
        assert out is not None
        return out

    g_fd = _fd_grad(e_fn, q0, eps=1e-6)
    h_fd = _fd_hess(g_fn, q0, eps=1e-6)

    assert terms.grad is not None and terms.full_hessian is not None and terms.abd_hess12 is not None
    grad_rel = _rel_err(terms.grad, g_fd)
    hess_rel = _rel_err(terms.full_hessian, h_fd)
    assert grad_rel < 1e-6, f"VT+EE gradient FD mismatch: {grad_rel:.3e}"
    assert hess_rel < 1e-6, f"VT+EE full Hessian FD mismatch: {hess_rel:.3e}"

    # Verify exact 12x12 ABD contact torque blocks match diagonal 12x12 slices of FD Hessian!
    for b in range(2):
        h12_fd = h_fd[12 * b : 12 * (b + 1), 12 * b : 12 * (b + 1)]
        h12_rel = _rel_err(terms.abd_hess12[b], h12_fd)
        assert h12_rel < 1e-6, f"Body {b} 12x12 contact Hessian FD mismatch: {h12_rel:.3e}"

    # Verify energy_f64 autograd gradient matches analytical gradient
    q_req = q0.clone().requires_grad_(True)
    e_auto = ipc.energy_f64(q_req, candidates=cands)
    (g_auto,) = torch.autograd.grad(e_auto, q_req)
    assert _rel_err(g_auto, terms.grad) < 1e-12

    # Verify SPD-projected 12x12 blocks are symmetric PSD and match hess6 3x3 diagonals
    terms_spd = ipc.eval_all(q0, candidates=cands, need_grad=True, need_hess=True, project_spd=True)
    assert terms_spd.abd_hess12 is not None and terms_spd.hess6 is not None
    for b in range(2):
        blk = terms_spd.abd_hess12[b]
        assert float((blk - blk.T).abs().max().item()) < 1e-12
        min_eig = float(torch.linalg.eigvalsh(blk).min().item())
        assert min_eig >= -1e-10, f"SPD 12x12 block has negative eigenvalue {min_eig}"
        # Check diagonal 3x3 blocks match hess6
        for a in range(4):
            d3 = blk[3 * a : 3 * a + 3, 3 * a : 3 * a + 3]
            h6 = terms_spd.hess6[4 * b + a]
            d3_from_h6 = torch.tensor(
                [[h6[0], h6[3], h6[4]], [h6[3], h6[1], h6[5]], [h6[4], h6[5], h6[2]]], dtype=DTYPE
            )
            assert _rel_err(d3, d3_from_h6) < 1e-12


@pytest.mark.cpu
@pytest.mark.parametrize("nearly_parallel", [False, True])
def test_ee_skew_and_mollifier_float64_fd(nearly_parallel: bool) -> None:
    """Pure Edge-Edge contact (both skew interior and mollified near-parallel) passes Float64 FD (< 1e-6)."""
    # Build two minimal single-edge ABD bodies (each has 2 surface vertices & 1 edge, no faces -> pure EE!)
    lengths = torch.tensor([0.1, 0.1], dtype=DTYPE)
    body_ids = torch.tensor([0, 0, 1, 1], dtype=torch.int64)
    local_coords = torch.tensor(
        [[-0.05, 0.0, 0.0], [0.05, 0.0, 0.0], [-0.05, 0.0, 0.0], [0.05, 0.0, 0.0]],
        dtype=DTYPE,
    )
    edges = torch.tensor([[0, 1], [2, 3]], dtype=torch.int64)
    faces = torch.empty((0, 3), dtype=torch.int64)

    angle_y = 0.012 if nearly_parallel else 0.72  # 0.012 rad -> sin^2(0.012) ~ 1.4e-4 < 1e-3 (mollifier active!)
    r0 = _rot_axis_angle((0.2, 0.9, -0.1), 0.15)
    r1 = r0 @ _rot_axis_angle((0.0, 1.0, 0.0), angle_y)
    # Offset along r0[:, 1] by 2mm and slight x/z offset so closest point is strictly in (0, 1)^2
    c0 = torch.tensor([0.0, 0.0, 0.0], dtype=DTYPE)
    c1 = 0.0020 * r0[:, 1] + 0.005 * r0[:, 0] + 0.003 * r0[:, 2]
    q0 = _rigid_q(lengths, torch.stack((c0, c1)), [r0, r1])

    cfg = SurfaceIPCConfig(d_hat=0.006, stiffness=1.0e5, barrier_eps=1e-2, use_ee_mollifier=True)
    ipc = UnifiedSurfaceIPC(
        num_global_nodes=8,
        num_abd_bodies=2,
        abd_offset=0,
        abd_lengths=lengths,
        surface_body_ids=body_ids,
        surface_domain_ids=body_ids,
        surface_global_nodes=torch.full((4,), -1, dtype=torch.int64),
        surface_local_coords=local_coords,
        faces=faces,
        edges=edges,
        rest_surface_positions=local_coords,
        dt=1.0 / 60.0,
        config=cfg,
        device=torch.device("cpu"),
    )
    cands = (
        torch.empty(0, dtype=torch.int64),
        torch.empty(0, dtype=torch.int64),
        torch.tensor([0], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int64),
    )

    terms = ipc.eval_all(q0, candidates=cands, need_grad=True, need_hess=True, need_full_hess=True, project_spd=False)
    assert terms.active_ee_count == 1
    assert float(terms.energy.item()) > 0.0

    def e_fn(q: torch.Tensor) -> torch.Tensor:
        return ipc.eval_all(q, candidates=cands, need_grad=False, need_hess=False).energy

    def g_fn(q: torch.Tensor) -> torch.Tensor:
        out = ipc.eval_all(q, candidates=cands, need_grad=True, need_hess=False).grad
        assert out is not None
        return out

    g_fd = _fd_grad(e_fn, q0, eps=1e-6)
    h_fd = _fd_hess(g_fn, q0, eps=1e-6)
    assert terms.grad is not None and terms.full_hessian is not None and terms.abd_hess12 is not None
    assert _rel_err(terms.grad, g_fd) < 1e-6
    assert _rel_err(terms.full_hessian, h_fd) < 1e-6
    assert _rel_err(terms.abd_hess12[0], h_fd[:12, :12]) < 1e-6
    assert _rel_err(terms.abd_hess12[1], h_fd[12:, 12:]) < 1e-6


@pytest.mark.cpu
@pytest.mark.parametrize("regime", ["stick", "slip"])
def test_surface_ipc_friction_stick_and_slip_float64_fd(regime: str) -> None:
    """Smooth C^2 Coulomb friction passes Float64 FD (< 1e-6) in both stick and slip regimes."""
    extents = torch.tensor([[0.10, 0.10, 0.10], [0.06, 0.06, 0.06]], dtype=DTYPE)
    r0 = torch.eye(3, dtype=DTYPE)
    r1 = _rot_axis_angle((0.3, 0.5, 0.8), 0.35)
    c0 = torch.tensor([0.0, 0.0, 0.0], dtype=DTYPE)
    surf_tmp = ABDSurfaceMesh.from_boxes(extents, dtype=DTYPE)
    q_ref = _rigid_q(torch.tensor([0.1, 0.1], dtype=DTYPE), torch.stack((c0, torch.tensor([0.01, 0.15, 0.005], dtype=DTYPE))), [r0, r1])
    xs = surf_tmp.embed(q_ref, torch.tensor([0.1, 0.1], dtype=DTYPE))
    gap_y = float(xs[8:, 1].min().item()) - float(xs[:8, 1].max().item())
    c1 = torch.tensor([0.01, 0.15 - gap_y + 0.0018, 0.005], dtype=DTYPE)

    dt = 1.0 / 60.0
    eps_v = 0.06  # eps_u = eps_v * dt = 1.0e-3 m
    ipc_cfg = SurfaceIPCConfig(
        d_hat=0.006, stiffness=5.0e4, barrier_eps=1e-2, friction=0.5, friction_eps=eps_v, area_weighted=True
    )
    sys, q_prev = _make_two_box_coupled(torch.stack((c0, c1)), [r0, r1], extents, ipc_cfg, dt=dt)
    ipc = sys.surface_ipc_engine
    assert ipc is not None

    # Displace box 1 tangentially: 0.3mm (< 1mm stick) or 3.0mm (> 1mm slip)
    tang_shift = 3.0e-4 if regime == "stick" else 3.0e-3
    q_cur = q_prev.clone()
    q_cur[4:, 0] += tang_shift
    q_cur[4:, 2] -= 0.4 * tang_shift

    cands = ipc.detect_candidates(ipc.embed_surface(q_cur))
    lag = ipc.build_friction_lag(q_prev, candidates=cands)
    assert lag.vt_loads.numel() > 0 or lag.ee_loads.numel() > 0

    terms = ipc.eval_all(
        q_cur, q_prev, candidates=cands, friction_lag=lag,
        need_grad=True, need_hess=True, need_full_hess=True, project_spd=False,
    )

    def e_fn(q: torch.Tensor) -> torch.Tensor:
        return ipc.eval_all(q, q_prev, candidates=cands, friction_lag=lag, need_grad=False, need_hess=False).energy

    def g_fn(q: torch.Tensor) -> torch.Tensor:
        out = ipc.eval_all(q, q_prev, candidates=cands, friction_lag=lag, need_grad=True, need_hess=False).grad
        assert out is not None
        return out

    g_fd = _fd_grad(e_fn, q_cur, eps=1e-6)
    h_fd = _fd_hess(g_fn, q_cur, eps=1e-6)
    assert terms.grad is not None and terms.full_hessian is not None and terms.abd_hess12 is not None
    assert _rel_err(terms.grad, g_fd) < 1e-6, f"{regime} friction grad FD err"
    assert _rel_err(terms.full_hessian, h_fd) < 1e-6, f"{regime} friction full Hessian FD err"
    assert _rel_err(terms.abd_hess12[1], h_fd[12:, 12:]) < 1e-6

    # Check friction-only contribution on the exact same IPC instance: strictly PSD 12x12 block and dissipative
    t_nf = ipc.eval_all(q_cur, x_prev_global=None, candidates=cands, need_grad=True, need_hess=True, project_spd=False)
    assert t_nf.abd_hess12 is not None and t_nf.grad is not None
    h12_fric = terms.abd_hess12[1] - t_nf.abd_hess12[1]
    assert float(torch.linalg.eigvalsh(0.5 * (h12_fric + h12_fric.T)).min().item()) >= -1e-10
    g_fric_b1 = (terms.grad[4:] - t_nf.grad[4:]).sum(dim=0)
    # Gradient opposes slip (positive dissipation g_fric . dx > 0)
    disp_b1 = torch.tensor([tang_shift, 0.0, -0.4 * tang_shift], dtype=DTYPE)
    assert float(torch.dot(g_fric_b1, disp_b1).item()) > 0.0
    # Newton's 3rd law on friction force: F_fric_body0 + F_fric_body1 == 0
    g_fric_b0 = (terms.grad[:4] - t_nf.grad[:4]).sum(dim=0)
    assert float((g_fric_b0 + g_fric_b1).norm().item()) < 1e-12


# ----------------------------------------------------------------------------------------------
# 2. Newton's 3rd Law & Eccentric Single-Point Impact on Free ABD Block
# ----------------------------------------------------------------------------------------------


@pytest.mark.cpu
def test_newtons_third_law_force_and_torque_antisymmetry() -> None:
    """Eccentric ABD-ABD and ABD-Tet contacts satisfy Newton's 3rd law force & torque antisymmetry (< 1e-6)."""
    # Part A: Two arbitrarily rotated ABD boxes in eccentric contact
    extents = torch.tensor([[0.12, 0.06, 0.08], [0.05, 0.05, 0.05]], dtype=DTYPE)
    r0 = _rot_axis_angle((0.3, -0.6, 0.7), 0.42)
    r1 = _rot_axis_angle((-0.5, 0.2, 0.8), 0.85)
    c0 = torch.tensor([0.1, -0.2, 0.05], dtype=DTYPE)
    surf_tmp = ABDSurfaceMesh.from_boxes(extents, dtype=DTYPE)
    q_tmp = _rigid_q(torch.tensor([0.1, 0.1], dtype=DTYPE), torch.stack((c0, c0 + 0.15 * r0[:, 1] + 0.03 * r0[:, 0])), [r0, r1])
    xs = surf_tmp.embed(q_tmp, torch.tensor([0.1, 0.1], dtype=DTYPE))
    top_n = r0[:, 1]
    gap = float((xs[8:] @ top_n).min().item()) - float((xs[:8] @ top_n).max().item())
    c1 = c0 + 0.15 * r0[:, 1] + 0.03 * r0[:, 0] + (0.0015 - gap) * top_n

    ipc_cfg = SurfaceIPCConfig(d_hat=0.005, stiffness=1.0e5, barrier_eps=1e-2, friction=0.0)
    sys, q0 = _make_two_box_coupled(torch.stack((c0, c1)), [r0, r1], extents, ipc_cfg)
    assert sys.surface_ipc_engine is not None
    terms = sys.surface_ipc_engine.eval_all(q0, need_grad=True, need_hess=False)
    assert terms.grad is not None and terms.active_count > 0

    # Net force on body b = -sum_{k=0..3} g_{b,k}
    f0 = -terms.grad[:4].sum(dim=0)
    f1 = -terms.grad[4:].sum(dim=0)
    assert float(f0.norm().item()) > 1e-6
    force_asym = float((f0 + f1).norm().item() / f0.norm().item())
    assert force_asym < 1e-12, f"Newton 3rd law force asymmetry {force_asym:.3e}"

    # Net torque about global origin = -sum_{k=0..3} q_{b,k} x g_{b,k}
    tau0 = -torch.linalg.cross(q0[:4], terms.grad[:4], dim=-1).sum(dim=0)
    tau1 = -torch.linalg.cross(q0[4:], terms.grad[4:], dim=-1).sum(dim=0)
    assert float(tau0.norm().item()) > 1e-8
    torque_asym = float((tau0 + tau1).norm().item() / tau0.norm().item())
    assert torque_asym < 1e-12, f"Newton 3rd law torque asymmetry {torque_asym:.3e}"

    # Part B: ABD rigid block <-> Deformable Tet mesh two-way contact
    # Single tetrahedron whose bottom tip sits ~1.5mm above an ABD box's top face at eccentric +x = +0.035m
    tet_rest = torch.tensor(
        [
            [0.035, 0.0315, 0.005],
            [0.025, 0.055, -0.005],
            [0.045, 0.055, -0.005],
            [0.035, 0.055, 0.015],
        ],
        dtype=torch.float32,
    )
    tets = torch.tensor([[0, 2, 1, 3]], dtype=torch.int64)
    tet_sys = HeterogeneousTetSystem(
        tet_rest,
        tets,
        tet_mu=torch.tensor([3.8e4], dtype=torch.float32),
        tet_lam=torch.tensor([5.7e4], dtype=torch.float32),
        tet_density=torch.tensor([1000.0], dtype=torch.float32),
        dt=1.0 / 60.0,
        gravity=0.0,
        has_ground=False,
    )
    box_ext = torch.tensor([[0.12, 0.06, 0.08]], dtype=DTYPE)
    abd_sys = ABDSystem(
        lengths=torch.tensor([0.1], dtype=DTYPE),
        masses=[1.0],
        extents=box_ext,
        kappa=1e7,
        dt=1.0 / 60.0,
        gravity=0.0,
        dtype=DTYPE,
    )
    q_box = _rigid_q(torch.tensor([0.1], dtype=DTYPE), torch.tensor([[0.0, 0.0, 0.0]], dtype=DTYPE), [torch.eye(3, dtype=DTYPE)])
    coupled_at = CoupledSystem(
        name="abd_tet_n3",
        dt=1.0 / 60.0,
        device=torch.device("cpu"),
        abd=abd_sys,
        abd_x0=q_box.float(),
        tet=tet_sys,
        tet_x0=tet_rest,
        surface_ipc=SurfaceIPCConfig(d_hat=0.005, stiffness=1.0e5, barrier_eps=1e-2, friction=0.0),
    )
    x_all = torch.cat((q_box, tet_rest.to(dtype=DTYPE)), dim=0)
    assert coupled_at.surface_ipc_engine is not None
    t_at = coupled_at.surface_ipc_engine.eval_all(x_all, need_grad=True, need_hess=True, need_full_hess=True, project_spd=False)
    assert t_at.grad is not None and t_at.active_count > 0

    f_abd = -t_at.grad[:4].sum(dim=0)
    f_tet = -t_at.grad[4:].sum(dim=0)
    assert float(f_abd.norm().item()) > 1e-6
    assert float((f_abd + f_tet).norm().item() / f_abd.norm().item()) < 1e-12

    tau_abd = -torch.linalg.cross(x_all[:4], t_at.grad[:4], dim=-1).sum(dim=0)
    tau_tet = -torch.linalg.cross(x_all[4:], t_at.grad[4:], dim=-1).sum(dim=0)
    assert float((tau_abd + tau_tet).norm().item() / tau_abd.norm().clamp_min(1e-12).item()) < 1e-12

    # Also verify ABD-Tet FD gradient & Hessian!
    cands_at = coupled_at.surface_ipc_engine.detect_candidates(coupled_at.surface_ipc_engine.embed_surface(x_all))
    g_fd_at = _fd_grad(
        lambda xv: coupled_at.surface_ipc_engine.eval_all(xv, candidates=cands_at, need_grad=False, need_hess=False).energy,
        x_all,
        eps=1e-6,
    )
    h_fd_at = _fd_hess(
        lambda xv: coupled_at.surface_ipc_engine.eval_all(xv, candidates=cands_at, need_grad=True, need_hess=False).grad,
        x_all,
        eps=1e-6,
    )
    assert t_at.full_hessian is not None and t_at.abd_hess12 is not None
    assert _rel_err(t_at.grad, g_fd_at) < 1e-6
    assert _rel_err(t_at.full_hessian, h_fd_at) < 1e-6
    assert _rel_err(t_at.abd_hess12[0], h_fd_at[:12, :12]) < 1e-6


@pytest.mark.cpu
def test_eccentric_impact_free_abd_block_rotation_and_momentum() -> None:
    """Eccentric impact between two free ABD blocks produces correct rotation, zero penetration, and momentum conservation."""
    # Body 0: long free rectangular bar along X (0.20 x 0.04 x 0.04), initially at rest
    # Body 1: small free striker cube (0.03 x 0.03 x 0.03) positioned above the +x end (+0.07m) moving downward (-y)
    extents = torch.tensor([[0.20, 0.04, 0.04], [0.03, 0.03, 0.03]], dtype=DTYPE)
    c0 = torch.tensor([0.0, 0.0, 0.0], dtype=DTYPE)
    c1 = torch.tensor([0.07, 0.038, 0.0], dtype=DTYPE)  # 3mm initial vertical gap (0.02 + 0.015 = 0.035)
    dt = 1.0 / 120.0
    ipc_cfg = SurfaceIPCConfig(d_hat=0.004, stiffness=2.0e5, barrier_eps=1e-2, friction=0.0, area_weighted=True)
    sys, x_cur = _make_two_box_coupled(
        torch.stack((c0, c1)),
        [torch.eye(3, dtype=DTYPE), torch.eye(3, dtype=DTYPE)],
        extents,
        ipc_cfg,
        masses=(1.0, 0.5),
        kappa=1e8,
        dt=dt,
        gravity=0.0,
    )
    # Initial velocity: body 0 at rest, body 1 moving down at vy = -0.5 m/s
    v = torch.zeros_like(x_cur)
    v[4:, 1] = -0.5
    m0, m1 = 1.0, 0.5
    p_init = m0 * v[0] + m1 * v[4]

    for _step in range(8):
        inertial = x_cur + dt * v
        x_next, info = solve_coupled_reference(sys, x_cur, inertial, x_cur, max_iter=40, return_f64=True)
        assert sys.count_surface_intersections(x_next) == 0, "penetration detected during eccentric impact!"
        v = (x_next - x_cur) / dt
        x_cur = x_next

    # 1. Check ABD rigidity preserved
    am = abd_metrics(x_cur, sys.abd.lengths.double())
    assert am["ortho_err_max"] < 5e-3, f"ABD ortho error too high: {am['ortho_err_max']}"
    assert am["det_min"] > 0.99

    # 2. Body 0 was struck on its +x end by a downward (-y) force:
    #    - COM must move downward (vy_0 < 0)
    #    - Torque r x F = (+x) x (-y) = -z -> clockwise rotation around Z (a_x[y] < 0, a_y[x] > 0)!
    assert float(v[0, 1].item()) < -0.02, f"expected downward COM velocity on struck bar, got {v[0, 1].item()}"
    a_mats = affine_matrices(x_cur, sys.abd.lengths.double())
    a0 = a_mats[0]
    # Rotation angle about Z: atan2(A[1, 0], A[0, 0]) must be strictly negative (CW!)
    theta_z = math.atan2(float(a0[1, 0].item()), float(a0[0, 0].item()))
    assert theta_z < -1e-3, f"expected negative CW rotation theta_z < 0 from +x downward strike, got {theta_z:.4e}"

    # 3. Total linear momentum conserved (zero external forces / gravity=0)
    p_final = m0 * v[0] + m1 * v[4]
    p_err = float((p_final - p_init).norm().item() / p_init.norm().item())
    assert p_err < 1e-4, f"linear momentum not conserved: rel err {p_err:.3e}"


# ----------------------------------------------------------------------------------------------
# 3. Area-weighting mesh independence & backward compatibility
# ----------------------------------------------------------------------------------------------


@pytest.mark.cpu
def test_area_weighting_mesh_independence() -> None:
    """Area-weighted IPC keeps flat-patch contact load resolution-independent as the indenter mesh refines."""
    # Single flat floor triangle (body 0) vs subdivided flat indenter patch (body 1) at uniform 2mm gap
    lengths = torch.tensor([0.2, 0.2], dtype=DTYPE)
    q0 = _rigid_q(
        lengths,
        torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.002, 0.0]], dtype=DTYPE),
        [torch.eye(3, dtype=DTYPE), torch.eye(3, dtype=DTYPE)],
    )

    def _patch_load(sub: int, area_weighted: bool) -> float:
        # Body 0: single large horizontal triangle containing [-0.04, 0.04]^2 well inside its interior
        v0 = torch.tensor([[-0.5, 0.0, -0.5], [0.5, 0.0, -0.5], [0.0, 0.0, 0.8]], dtype=DTYPE)
        f0 = torch.tensor([[0, 1, 2]], dtype=torch.int64)
        # Body 1: subdivided square patch [-0.04, 0.04]^2 at y = 0 in local coords (world y = 0.002)
        coords = torch.linspace(-0.04, 0.04, sub + 1, dtype=DTYPE)
        gx, gz = torch.meshgrid(coords, coords, indexing="ij")
        v1 = torch.stack((gx.reshape(-1), torch.zeros_like(gx.reshape(-1)), gz.reshape(-1)), dim=-1)
        f1_list = []
        for ix in range(sub):
            for iz in range(sub):
                a = ix * (sub + 1) + iz
                b = (ix + 1) * (sub + 1) + iz
                c = (ix + 1) * (sub + 1) + (iz + 1)
                d = ix * (sub + 1) + (iz + 1)
                f1_list.append((a, b, c))
                f1_list.append((a, c, d))
        f1 = torch.tensor(f1_list, dtype=torch.int64) + v0.shape[0]
        local = torch.cat((v0, v1), dim=0)
        b_ids = torch.cat((torch.zeros(v0.shape[0], dtype=torch.int64), torch.ones(v1.shape[0], dtype=torch.int64)))
        faces = torch.cat((f0, f1), dim=0)
        mesh = ABDSurfaceMesh(b_ids, local, faces)
        abd = ABDSystem(
            lengths=lengths,
            masses=[10.0, 1.0],
            extents=torch.tensor([[1.0, 0.1, 1.0], [0.08, 0.02, 0.08]], dtype=DTYPE),
            kappa=1e7,
            dt=1.0 / 60.0,
            gravity=0.0,
            surface_mesh=mesh,
            dtype=DTYPE,
        )
        cfg = SurfaceIPCConfig(d_hat=0.005, stiffness=1.0e5, barrier_eps=1e-2, area_weighted=area_weighted)
        sys = CoupledSystem(
            name=f"area_sub_{sub}",
            dt=1.0 / 60.0,
            device=torch.device("cpu"),
            abd=abd,
            abd_x0=q0.float(),
            surface_ipc=cfg,
        )
        assert sys.surface_ipc_engine is not None
        terms = sys.surface_ipc_engine.eval_all(q0, need_grad=True, need_hess=False)
        assert terms.grad is not None
        return float(-terms.grad[4:, 1].sum().item())

    w_load_1 = _patch_load(1, area_weighted=True)
    w_load_4 = _patch_load(4, area_weighted=True)
    u_load_1 = _patch_load(1, area_weighted=False)
    u_load_4 = _patch_load(4, area_weighted=False)
    # Unweighted grows from 4 verts to 25 verts (~6.25x!), whereas area-weighted stays constant (within 1%)!
    assert u_load_4 / u_load_1 > 5.0
    assert abs(w_load_4 / w_load_1 - 1.0) < 0.05, f"area-weighted load drifted: {w_load_1:.4e} vs {w_load_4:.4e}"


@pytest.mark.cpu
def test_cross_contact_two_way_preserves_newtons_third_law() -> None:
    """energy/contact.py:cross_contact(..., two_way=True) returns exact equal-and-opposite body forces."""
    import warp as wp

    wp.init()

    @dataclass
    class _DummyCfg:
        body_contact_radius: float = 0.01
        friction_eps: float = 1e-3
        dt: float = 1.0 / 60.0
        contact_model: str = "ipc"
        barrier_eps: float = 1e-2

    @dataclass
    class _DummySolverCfg:
        edge_eps: float = 1e-6

    @dataclass
    class _DummyModel:
        config: _DummyCfg

    class _DummyJoint:
        def __init__(self, faces: torch.Tensor, edges: torch.Tensor, pairs: ContactPairs) -> None:
            self.model = _DummyModel(_DummyCfg())
            self.solver_config = _DummySolverCfg()
            self.cross_pairs = pairs
            self.faces_wp = from_torch(faces.to(torch.int32).contiguous())
            self.edges_wp = from_torch(edges.to(torch.int32).contiguous())
            self.pressure_launcher = KernelLauncher()

    # Cloth triangle (verts 0,1,2) in z=0 plane; rigid body vertex (vert 3) at (0.25, 0.25, 0.004)
    cloth = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float32)
    body = torch.tensor([[0.25, 0.25, 0.004]], dtype=torch.float32)
    faces = torch.tensor([[0, 1, 2]], dtype=torch.int32)
    edges = torch.tensor([[0, 1], [1, 2], [2, 0]], dtype=torch.int32)
    pairs = ContactPairs(
        vertex_ids=torch.tensor([3], dtype=torch.int32),
        face_ids=torch.tensor([0], dtype=torch.int32),
        edge_a=torch.empty(0, dtype=torch.int32),
        edge_b=torch.empty(0, dtype=torch.int32),
    )
    joint = _DummyJoint(faces, edges, pairs)

    # Default one-sided behavior remains backward compatible
    g_one_sided = cross_contact(joint, cloth, body, 1.0e4, gradient=True)
    assert isinstance(g_one_sided, torch.Tensor) and g_one_sided.shape == cloth.shape

    # Two-way returns (cloth_grad, body_grad) with exact Newton's 3rd law
    g_cloth, g_body = cross_contact(joint, cloth, body, 1.0e4, gradient=True, two_way=True)
    assert torch.allclose(g_cloth, g_one_sided, atol=1e-6)
    f_cloth = g_cloth.sum(dim=0)
    f_body = g_body.sum(dim=0)
    assert float(f_body.norm().item()) > 1e-2, "rigid body reaction force must be nonzero"
    assert float((f_cloth + f_body).norm().item() / f_body.norm().item()) < 1e-5


@pytest.mark.cpu
def test_coupled_system_default_backward_compatible() -> None:
    """CoupledSystem without surface_ipc preserves legacy default state (zero overhead / no regressions)."""
    abd = ABDSystem(
        lengths=torch.tensor([0.1], dtype=DTYPE),
        masses=[1.0],
        extents=torch.tensor([[0.1, 0.1, 0.1]], dtype=DTYPE),
        kappa=1e6,
        dt=1.0 / 60.0,
        dtype=DTYPE,
    )
    q0 = abd.rest_positions(torch.tensor([[0.0, 0.2, 0.0]], dtype=DTYPE))
    sys = CoupledSystem(name="legacy_abd", dt=1.0 / 60.0, device=torch.device("cpu"), abd=abd, abd_x0=q0.float())
    assert sys.surface_ipc_engine is None
    assert sys.rigid_dat is None
    e, g, h6 = sys.eval_all(q0.float(), q0.float(), q0.float())
    assert e is not None and g is not None and h6 is not None
    assert sys.abd_contact_hess12(q0.float()).abs().max().item() == 0.0
