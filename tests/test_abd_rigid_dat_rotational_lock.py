"""Narrow-slot rotation and anti-rotational-lock tests for RigidConsistentDAT (PROB-001).

Verifies:
  1. Narrow-slot rotation + sliding probe:
     - Naive scalar rigid truncation (``t_body = min(t_v)``, ``enable_reprojection=False``)
       exhibits severe rotational locking (Zeno deadlock).
     - Anti-rotational-lock ``RigidConsistentDAT`` (``enable_reprojection=True``) achieves:
         * 0 penetrations & 0 tunneling across every frame and intermediate step;
         * 0 surface tearing (exact affine consistency);
         * ABD orthogonality error ``< 5e-3`` and ``det > 0.99``;
         * No rotational deadlock (``disp_ratio in [0.70, 1.30]``).
  2. Coupled ABD + deformable Tet narrow-gap DAT maintains zero intersections and rigidity.
  3. Hard-wedged impossible-rotation test: strictly blocks impossible rotation (0 penetration)
     while still permitting feasible tangential sliding along the slot.
"""
from __future__ import annotations

import math

import pytest
import torch

from nedo.collision.dat import RigidConsistentDAT, count_surface_edge_triangle_intersections
from nedo.energy.tet_hessian import HeterogeneousTetSystem
from nedo.physics.abd import ABDSystem, abd_metrics, affine_matrices
from nedo.physics.abd.surface_ipc import ABDSurfaceMesh, SurfaceIPCConfig
from nedo.physics.coupled import CoupledSystem

DTYPE = torch.float64


def _rot_z(theta: float) -> torch.Tensor:
    c, s = math.cos(theta), math.sin(theta)
    return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=DTYPE)


def _rigid_q(lengths: torch.Tensor, centers: torch.Tensor, rots: list[torch.Tensor]) -> torch.Tensor:
    eye = torch.eye(3, dtype=DTYPE)
    parts = []
    for b, r in enumerate(rots):
        p = centers[b]
        lb = float(lengths[b].item())
        axes = (r @ eye).T * lb
        parts.append(torch.cat((p.unsqueeze(0), p.unsqueeze(0) + axes), dim=0))
    return torch.cat(parts, dim=0)


def _extract_theta_z(q_body: torch.Tensor, length: float) -> float:
    a = affine_matrices(q_body, torch.tensor([length], dtype=q_body.dtype, device=q_body.device))[0]
    return math.atan2(float(a[1, 0].item()), float(a[0, 0].item()))


def _build_narrow_slot_system(
    *,
    peg_ext: tuple[float, float, float] = (0.10, 0.020, 0.020),
    slot_half_gap: float = 0.0155,
    peg_init_center: tuple[float, float, float] = (0.0, 0.0048, 0.0),
    peg_init_angle: float = 0.0,
) -> tuple[CoupledSystem, torch.Tensor]:
    """Build a 3-body ABD narrow-slot scene: body 0 = top wall (pinned), body 1 = bottom wall (pinned), body 2 = free peg.

    Wall inner faces sit at ``y = +slot_half_gap`` and ``y = -slot_half_gap``.
    """
    wall_thick = 0.020
    wall_len_x = 0.40
    wall_len_z = 0.12
    extents = torch.tensor(
        [
            [wall_len_x, wall_thick, wall_len_z],  # body 0: top wall
            [wall_len_x, wall_thick, wall_len_z],  # body 1: bottom wall
            list(peg_ext),                         # body 2: free peg inside slot
        ],
        dtype=DTYPE,
    )
    lengths = torch.tensor([0.1, 0.1, 0.1], dtype=DTYPE)
    centers = torch.tensor(
        [
            [0.0, slot_half_gap + 0.5 * wall_thick, 0.0],
            [0.0, -(slot_half_gap + 0.5 * wall_thick), 0.0],
            list(peg_init_center),
        ],
        dtype=DTYPE,
    )
    pinned = torch.zeros(12, dtype=torch.bool)
    pinned[:8] = True  # pin both walls

    surf = ABDSurfaceMesh.from_boxes(extents, dtype=DTYPE)
    abd = ABDSystem(
        lengths=lengths,
        masses=[10.0, 10.0, 1.0],
        extents=extents,
        kappa=1e7,
        dt=1.0 / 60.0,
        gravity=0.0,
        pinned=pinned,
        surface_mesh=surf,
        dtype=DTYPE,
    )
    q0 = _rigid_q(lengths, centers, [torch.eye(3, dtype=DTYPE), torch.eye(3, dtype=DTYPE), _rot_z(peg_init_angle)])
    sys = CoupledSystem(
        name="narrow_slot_probe",
        dt=1.0 / 60.0,
        device=torch.device("cpu"),
        abd=abd,
        abd_x0=q0.float(),
        surface_ipc=SurfaceIPCConfig(d_hat=0.001, stiffness=1.0e4),
        enable_rigid_dat=True,
        dat_query_radius=0.03,
        dat_gamma=0.85,
        dat_max_reproject_passes=3,
    )
    return sys, q0


@pytest.mark.cpu
def test_narrow_slot_rotation_avoids_zeno_deadlock() -> None:
    """Narrow-slot rotation probe: 0 penetration, 0 tunneling, ortho_err < 5e-3, disp_ratio in [0.70, 1.30]."""
    # Peg of length 0.10m, thickness 0.020m inside slot of half-gap 0.0155m (total height 0.031m).
    # Initial peg sits near the top wall (y = +0.0052m -> top gap = 0.3mm!), leaving ~10.7mm below it!
    # We command a combined slide (+x = 0.04m) and CCW rotation (+0.10 rad = 5.73 deg) over 12 steps.
    # Geometrically, max feasible CCW angle in a 0.031m slot is:
    #   0.10 * sin(theta) + 0.020 * cos(theta) <= 0.031  =>  theta_max ~= 0.111 rad (6.36 deg) > 0.10 rad!
    # However, because the peg starts 0.3mm from the top wall, naive scalar truncation `t_body = min(t_v)`
    # hits the top wall on step 1 at t ~ 0.05 and stalls (rotational deadlock!), whereas our 6-DOF
    # contact-pivot re-projection shifts the COM slightly downward while rotating + sliding smoothly!
    slot_half_gap = 0.0155
    sys, q0 = _build_narrow_slot_system(
        peg_ext=(0.10, 0.020, 0.020),
        slot_half_gap=slot_half_gap,
        peg_init_center=(0.0, 0.0052, 0.0),
        peg_init_angle=0.0,
    )
    assert sys.surface_ipc_engine is not None and sys.rigid_dat is not None
    assert sys.count_surface_intersections(q0) == 0

    naive_dat = RigidConsistentDAT(
        sys.surface_ipc_engine,
        abd_extents=sys.abd.extents,
        pinned=sys.pinned,
        query_radius=0.03,
        gamma=0.85,
        enable_reprojection=False,
    )
    smart_dat = sys.rigid_dat

    n_steps = 12
    dx_per_step = 0.04 / n_steps
    dtheta_per_step = 0.095 / n_steps  # Total target: dx = 40mm, theta = 0.095 rad (~5.44 deg < 6.36 deg feasible)

    def _propose(q_cur: torch.Tensor) -> torch.Tensor:
        q_prop = q_cur.clone()
        q_peg = q_cur[8:12]
        r_step = _rot_z(dtheta_per_step)
        q_new = q_peg.clone()
        q_new[0, 0] = q_peg[0, 0] + dx_per_step
        q_new[1:] = q_new[0:1] + (q_peg[1:] - q_peg[0:1]) @ r_step.T
        q_prop[8:12] = q_new
        return q_prop

    # Run naive scalar DAT vs anti-rotational-lock DAT
    q_naive = q0.clone()
    q_smart = q0.clone()
    max_ortho_smart = 0.0
    min_det_smart = 1.0
    total_reproj_passes = 0

    for _ in range(n_steps):
        res_naive = naive_dat.project(_propose(q_naive), q_naive)
        q_naive = res_naive.positions

        q_prev_smart = q_smart.clone()
        res_smart = smart_dat.project(_propose(q_smart), q_smart)
        q_smart = res_smart.positions
        total_reproj_passes += res_smart.reproject_passes

        # 1. Exact 0 penetrations at every frame AND midpoint (anti-tunneling check)
        assert sys.count_surface_intersections(q_smart) == 0, "penetration detected!"
        assert sys.count_surface_intersections(0.5 * (q_prev_smart + q_smart)) == 0, "tunneling detected!"

        # 2. Check all peg surface vertices strictly inside the slot walls (y in (-slot_half_gap, +slot_half_gap))
        xs_peg = sys.surface_ipc_engine.embed_surface(q_smart)[16:24]
        assert float(xs_peg[:, 1].max().item()) < slot_half_gap, "peg penetrated top wall!"
        assert float(xs_peg[:, 1].min().item()) > -slot_half_gap, "peg penetrated bottom wall!"

        # 3. ABD orthogonality preserved (< 5e-3) and det > 0.99
        am = abd_metrics(q_smart, sys.abd.lengths.double())
        max_ortho_smart = max(max_ortho_smart, am["ortho_err_max"])
        min_det_smart = min(min_det_smart, am["det_min"])

    assert max_ortho_smart < 5e-3, f"ABD ortho error exceeded 5e-3: {max_ortho_smart:.4e}"
    assert min_det_smart > 0.99, f"ABD det_min dropped below 0.99: {min_det_smart:.4f}"
    assert total_reproj_passes > 0, "expected anti-lock re-projection to activate in narrow slot"

    target_dx = 0.04
    target_theta = 0.095
    naive_dx = float((q_naive[8, 0] - q0[8, 0]).item())
    naive_theta = _extract_theta_z(q_naive[8:12], 0.1)
    smart_dx = float((q_smart[8, 0] - q0[8, 0]).item())
    smart_theta = _extract_theta_z(q_smart[8:12], 0.1)

    # Naive scalar DAT suffers severe Zeno rotational deadlock
    assert naive_dx / target_dx < 0.35, f"expected naive DAT to lock, got disp_ratio={naive_dx / target_dx:.3f}"
    assert naive_theta / target_theta < 0.35, f"expected naive DAT rotation to lock, got {naive_theta / target_theta:.3f}"

    # Anti-rotational-lock DAT achieves disp_ratio and angle_ratio in [0.70, 1.30]!
    disp_ratio = smart_dx / target_dx
    angle_ratio = smart_theta / target_theta
    assert 0.70 <= disp_ratio <= 1.30, f"disp_ratio out of [0.70, 1.30]: {disp_ratio:.3f}"
    assert 0.70 <= angle_ratio <= 1.30, f"angle_ratio out of [0.70, 1.30]: {angle_ratio:.3f}"


@pytest.mark.cpu
def test_hard_wedged_slot_blocks_impossible_rotation_but_allows_slide() -> None:
    """When rotation is geometrically impossible in a tight slot, DAT allows sliding with 0 penetration."""
    # Peg thickness 0.020m, length 0.10m inside ultra-tight slot of half-gap 0.0108m (0.8mm clearance on each side).
    # Rotating by 0.15 rad is geometrically impossible (would need height 0.035m > 0.0216m),
    # while sliding along +x by 0.05m is 100% feasible!
    slot_half_gap = 0.0108
    sys, q0 = _build_narrow_slot_system(
        peg_ext=(0.10, 0.020, 0.020),
        slot_half_gap=slot_half_gap,
        peg_init_center=(0.0, 0.0, 0.0),
        peg_init_angle=0.0,
    )
    assert sys.rigid_dat is not None and sys.surface_ipc_engine is not None

    q_cur = q0.clone()
    n_steps = 10
    dx_step = 0.05 / n_steps
    dtheta_step = 0.04  # Aggressive impossible rotation command every step!

    for _ in range(n_steps):
        q_prop = q_cur.clone()
        q_peg = q_cur[8:12]
        r_step = _rot_z(dtheta_step)
        q_new = q_peg.clone()
        q_new[0, 0] = q_peg[0, 0] + dx_step
        q_new[1:] = q_new[0:1] + (q_peg[1:] - q_peg[0:1]) @ r_step.T
        q_prop[8:12] = q_new

        res = sys.project_dat(q_prop, q_cur)
        q_cur = res.positions
        assert sys.count_surface_intersections(q_cur) == 0
        xs_peg = sys.surface_ipc_engine.embed_surface(q_cur)[16:24]
        assert float(xs_peg[:, 1].max().item()) < slot_half_gap
        assert float(xs_peg[:, 1].min().item()) > -slot_half_gap
        am = abd_metrics(q_cur, sys.abd.lengths.double())
        assert am["ortho_err_max"] < 5e-3
        assert am["det_min"] > 0.99

    # Rotation stays physically bounded by slot geometry, while tangential slide succeeds!
    slid_x = float((q_cur[8, 0] - q0[8, 0]).item())
    assert slid_x / 0.05 >= 0.70, f"feasible slide was locked when rotation was wedged: ratio={slid_x / 0.05:.3f}"


@pytest.mark.cpu
def test_coupled_abd_tet_rigid_dat_zero_penetration_and_zero_tearing() -> None:
    """RigidConsistentDAT handles mixed ABD rigid bodies + deformable Tet mesh without penetration or tearing."""
    # Fixed ABD box at y in [-0.05, 0.0], plus a free ABD block at y in [0.002, 0.042] and a deformable Tet beside it
    extents = torch.tensor([[0.20, 0.05, 0.20], [0.05, 0.04, 0.05]], dtype=DTYPE)
    lengths = torch.tensor([0.1, 0.1], dtype=DTYPE)
    centers = torch.tensor([[0.0, -0.025, 0.0], [0.0, 0.022, 0.0]], dtype=DTYPE)
    pinned = torch.zeros(8, dtype=torch.bool)
    pinned[:4] = True
    abd = ABDSystem(
        lengths=lengths,
        masses=[10.0, 1.0],
        extents=extents,
        kappa=1e7,
        dt=1.0 / 60.0,
        gravity=0.0,
        pinned=pinned,
        dtype=DTYPE,
    )
    q0 = _rigid_q(lengths, centers, [torch.eye(3, dtype=DTYPE), torch.eye(3, dtype=DTYPE)])

    tet_rest = torch.tensor(
        [
            [0.032, 0.005, 0.0],
            [0.062, 0.005, -0.015],
            [0.062, 0.005, 0.015],
            [0.047, 0.035, 0.0],
        ],
        dtype=torch.float32,
    )
    tets = torch.tensor([[0, 2, 1, 3]], dtype=torch.int64)
    tet = HeterogeneousTetSystem(
        tet_rest,
        tets,
        tet_mu=torch.tensor([3.8e4], dtype=torch.float32),
        tet_lam=torch.tensor([5.7e4], dtype=torch.float32),
        tet_density=torch.tensor([1000.0], dtype=torch.float32),
        dt=1.0 / 60.0,
        gravity=0.0,
        has_ground=False,
    )
    sys = CoupledSystem(
        name="abd_tet_dat",
        dt=1.0 / 60.0,
        device=torch.device("cpu"),
        abd=abd,
        abd_x0=q0.float(),
        tet=tet,
        tet_x0=tet_rest,
        surface_ipc=SurfaceIPCConfig(d_hat=0.002, stiffness=1.0e4),
        enable_rigid_dat=True,
    )
    x_cur = torch.cat((q0, tet_rest.to(dtype=DTYPE)), dim=0)
    assert sys.count_surface_intersections(x_cur) == 0

    # Propose aggressive move pushing ABD block 1 down through the floor (-y) AND sideways into the Tet (+x)
    x_prop = x_cur.clone()
    x_prop[4:8, 1] -= 0.020
    x_prop[4:8, 0] += 0.025
    x_prop[8:, 0] -= 0.020

    res = sys.project_dat(x_prop, x_cur)
    x_safe = res.positions
    assert sys.count_surface_intersections(x_safe) == 0
    assert sys.surface_ipc_engine is not None
    # Verify exact affine consistency (zero tearing) & orthogonality
    am = abd_metrics(x_safe[:8], lengths)
    assert am["ortho_err_max"] < 5e-3
    assert am["det_min"] > 0.99
    # Verify deformable tet remained above floor and non-intersecting
    xs_all = sys.surface_ipc_engine.embed_surface(x_safe)
    assert count_surface_edge_triangle_intersections(
        xs_all,
        sys.surface_ipc_engine.faces,
        sys.surface_ipc_engine.edges,
        sys.surface_ipc_engine.surface_body_ids,
        sys.surface_ipc_engine.surface_domain_ids,
    ) == 0
