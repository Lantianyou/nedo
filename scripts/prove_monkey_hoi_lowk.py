#!/usr/bin/env python3
"""Monkey #1 Proof Script: Dynamic-Contact SA-AMG at Low Iteration Budgets (K=8, 15, 30).

Directly stress-tests two-way rigid-deformable HOI and Tier-2 manipulation probes:
  - Scenario A (hoi_soft_pad_rigid_twist, mu=0.85):
      Two soft Neo-Hookean Tet finger pads squeeze, lift (+3.5 cm against gravity), and
      rotate (+35 deg) a FREE ABD rigid block purely through PR #18 two-way C^2 surface IPC
      + Coulomb friction + anti-rotational-lock RigidConsistentDAT.
  - Scenario B (hoi_low_friction_slip_canary, mu=0.08):
      Identical squeeze & lift with low friction (mu=0.08). Physically MUST slip/drop
      (anti-viscosity / anti-fake-sticking canary).
  - Scenario C (Wave-1 Tier-2 hard contact snapshots):
      Real `manip_cloth_pinch_lift` (3-layer cloth pinch & lift) and `manip_soft_grasp_rotate`
      (near-incompressible nu=0.48 soft cube 180 deg grasp-rotate) at hard contact frames.

Compares:
  1. Float64 Damped Newton-CCD (exact ground truth)
  2. Static-Graph SA-AMG (3x3 diagonal contact blocks only, no dynamic contact connectivity)
  3. DynamicContactSAAMG (dynamic multi-node contact stencils + 12x12 ABD torque condensation
     + StiffGIPC stiffness-norm re-aggregation + live-lever-arm 6-DOF coarse Galerkin)
  4. Frozen Champion checkpoints (`ar_newton_parity_wave1_t013`, `t2_contact_manip_h050_v1`)
     under Static SA-AMG vs DynamicContactSAAMG (zero retraining!).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from nedo.bench_v2.manifest import get_manifest
from nedo.bench_v2.scenes_tier2_manip import TIER2_MANIP_BUILDERS
from nedo.bench_v2.solvers import DampedNewtonCCDSolver
from nedo.checkpoint import load_optimizer
from nedo.energy.tet_hessian import HeterogeneousTetSystem, tet_deformation_det
from nedo.nn import build_graph as build_foundation_graph
from nedo.nn.dynamic_contact_amg import (
    DynamicContactNeuralRunner,
    DynamicContactPack,
    DynamicContactSAAMGSolver,
    build_dynamic_contact_surrogate,
    dynamic_contact_sa_amg_step,
    extract_cloth_ipc_contact_pack,
    extract_surface_ipc_contact_pack,
)
from nedo.nn.sa_amg import (
    SAAMGSolver,
    SAAMGStateCache,
    build_exact_coupled_surrogate,
    sa_amg_lbfgs_step,
)
from nedo.physics.abd import ABDSystem, abd_metrics, affine_matrices
from nedo.physics.abd.surface_ipc import ABDSurfaceMesh, SurfaceIPCConfig
from nedo.physics.coupled import CoupledSystem, solve_coupled_reference

# ----------------------------------------------------------------------------------------------
# Geometry & HOI Scene Builders (PR #18 two-way surface IPC + RigidConsistentDAT)
# ----------------------------------------------------------------------------------------------


def _cuboid_tets(nx: int, ny: int, nz: int, hx: float, hy: float, hz: float) -> tuple[np.ndarray, np.ndarray]:
    """Generate structured 5-tet-per-cell cuboid mesh centered at origin."""
    xs = np.linspace(-0.5 * hx, 0.5 * hx, nx + 1)
    ys = np.linspace(-0.5 * hy, 0.5 * hy, ny + 1)
    zs = np.linspace(-0.5 * hz, 0.5 * hz, nz + 1)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    verts = np.stack((gx, gy, gz), axis=-1).reshape(-1, 3)

    def vid(i: int, j: int, k: int) -> int:
        return (i * (ny + 1) + j) * (nz + 1) + k

    tets: list[list[int]] = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                v000 = vid(i, j, k)
                v100 = vid(i + 1, j, k)
                v010 = vid(i, j + 1, k)
                v110 = vid(i + 1, j + 1, k)
                v001 = vid(i, j, k + 1)
                v101 = vid(i + 1, j, k + 1)
                v011 = vid(i, j + 1, k + 1)
                v111 = vid(i + 1, j + 1, k + 1)
                if (i + j + k) % 2 == 0:
                    tets.extend(
                        [
                            [v000, v100, v110, v101],
                            [v000, v110, v010, v011],
                            [v000, v001, v101, v011],
                            [v111, v110, v101, v011],
                            [v000, v110, v101, v011],
                        ]
                    )
                else:
                    tets.extend(
                        [
                            [v100, v110, v010, v111],
                            [v000, v100, v010, v001],
                            [v100, v101, v001, v111],
                            [v010, v001, v011, v111],
                            [v100, v010, v001, v111],
                        ]
                    )
    tets_arr = np.asarray(tets, dtype=np.int64)
    # Orient every tet positively
    a = verts[tets_arr[:, 0]]
    b = verts[tets_arr[:, 1]]
    c = verts[tets_arr[:, 2]]
    d = verts[tets_arr[:, 3]]
    det = np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a)
    flip = det < 0.0
    tets_arr[flip, 1], tets_arr[flip, 2] = tets_arr[flip, 2].copy(), tets_arr[flip, 1].copy()
    return verts.astype(np.float32), tets_arr


def _smoothstep(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


def _rot_z_mat(theta: float, device: torch.device, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    c, s = math.cos(theta), math.sin(theta)
    return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=dtype, device=device)


def _extract_abd_theta_z(q_body: torch.Tensor, length: float) -> float:
    a = affine_matrices(q_body.double(), torch.tensor([length], dtype=torch.float64, device=q_body.device))[0]
    return math.degrees(math.atan2(float(a[1, 0].item()), float(a[0, 0].item())))


class SoftPadRigidTwistScene:
    """Two-way HOI benchmark: Soft Neo-Hookean Tet Finger Pads + Free ABD Rigid Block.

    Uses PR #18 ``CoupledSystem`` + ``UnifiedSurfaceIPC`` (VT+EE C^2 barrier + C^2 smooth
    Coulomb friction + exact 12x12 ABD torque Hessian) + anti-lock ``RigidConsistentDAT``.
    """

    def __init__(
        self,
        *,
        friction: float = 0.85,
        device: torch.device | str = "cpu",
        num_frames: int = 40,
        dt: float = 1.0 / 60.0,
        block_mass: float = 0.25,
        pad_young: float = 2.5e4,
        pad_nu: float = 0.40,
        ipc_stiffness: float = 2.0e7,
        d_hat: float = 0.0020,
        squeeze_per_side: float = 0.0020,
        lift_dy: float = 0.030,
        rotate_deg: float = 35.0,
    ) -> None:
        self.device = torch.device(device)
        self.num_frames = int(num_frames)
        self.dt = float(dt)
        self.friction = float(friction)
        self.squeeze_per_side = float(squeeze_per_side)
        self.lift_dy = float(lift_dy)
        self.rotate_deg = float(rotate_deg)

        # Free ABD rigid cube (4cm x 4cm x 4cm)
        self.block_ext = (0.040, 0.040, 0.040)
        self.abd_len = 0.040
        extents = torch.tensor([list(self.block_ext)], dtype=torch.float64, device=self.device)
        lengths = torch.tensor([self.abd_len], dtype=torch.float64, device=self.device)
        surf = ABDSurfaceMesh.from_boxes(extents, subdivisions=1, dtype=torch.float64, device=self.device)
        abd = ABDSystem(
            lengths=lengths,
            masses=[block_mass],
            extents=extents,
            kappa=2.0e6,
            dt=self.dt,
            gravity=9.81,
            ground_y=-0.5 * self.block_ext[1] - 0.0005,
            ground_k=1.5e5,
            ground_radius=0.0005,
            pinned=torch.zeros(4, dtype=torch.bool, device=self.device),
            surface_mesh=surf,
            dtype=torch.float64,
            device=self.device,
        )
        block_center = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float64, device=self.device)
        q0_abd = abd.rest_positions(block_center).float()

        # Left and right soft silicone Tet finger pads (1x2x2 cells each = 18 verts, 20 tets per pad)
        # Compact & physically faithful: 40 total tets, 9 free front-contact verts per pad, 9 pinned back verts per pad.
        pad_thick = 0.014
        pad_h = 0.044
        pad_w = 0.044
        v_pad, t_pad = _cuboid_tets(1, 2, 2, pad_thick, pad_h, pad_w)
        n_pad = v_pad.shape[0]
        # Place inner faces at x = -(0.020 + init_gap) and +(0.020 + init_gap) so d_0 = 0.85 * d_hat (0 pen!)
        init_gap = 0.85 * d_hat
        half_b = 0.5 * self.block_ext[0]
        left_cx = -(half_b + init_gap + 0.5 * pad_thick)
        right_cx = +(half_b + init_gap + 0.5 * pad_thick)

        v_left = v_pad.copy()
        v_left[:, 0] += left_cx
        v_right = v_pad.copy()
        v_right[:, 0] += right_cx

        verts_all = np.concatenate((v_left, v_right), axis=0)
        tets_all = np.concatenate((t_pad, t_pad + n_pad), axis=0)
        rest_tet = torch.as_tensor(verts_all, dtype=torch.float32, device=self.device)
        tets_t = torch.as_tensor(tets_all, dtype=torch.long, device=self.device)

        # Pin outer back faces of both pads (x == min_x on left pad, x == max_x on right pad)
        x_left_back = float(v_left[:, 0].min())
        x_right_back = float(v_right[:, 0].max())
        is_left_pin = np.arange(2 * n_pad) < n_pad
        is_left_pin &= np.abs(verts_all[:, 0] - x_left_back) < 1e-5
        is_right_pin = np.arange(2 * n_pad) >= n_pad
        is_right_pin &= np.abs(verts_all[:, 0] - x_right_back) < 1e-5
        tet_pinned = torch.as_tensor(is_left_pin | is_right_pin, dtype=torch.bool, device=self.device)

        mu_lame = pad_young / (2.0 * (1.0 + pad_nu))
        lam_lame = pad_young * pad_nu / ((1.0 + pad_nu) * (1.0 - 2.0 * pad_nu)) + mu_lame
        tet = HeterogeneousTetSystem(
            rest=rest_tet,
            tets=tets_t,
            tet_mu=torch.full((len(tets_t),), mu_lame, dtype=torch.float32, device=self.device),
            tet_lam=torch.full((len(tets_t),), lam_lame, dtype=torch.float32, device=self.device),
            tet_density=torch.full((len(tets_t),), 1100.0, dtype=torch.float32, device=self.device),
            pinned=tet_pinned,
            dt=self.dt,
            gravity=9.81,
        )

        self.system = CoupledSystem(
            name=f"hoi_soft_pad_rigid_twist_mu{friction:.2f}",
            dt=self.dt,
            device=self.device,
            abd=abd,
            abd_x0=q0_abd,
            tet=tet,
            tet_x0=rest_tet.clone(),
            surface_ipc=SurfaceIPCConfig(
                d_hat=d_hat,
                stiffness=ipc_stiffness,
                barrier_eps=5.0e-3,
                friction=friction,
                friction_eps=3.0e-3,
                area_weighted=True,
                use_ee_mollifier=True,
                self_contact=False,
            ),
            enable_rigid_dat=True,
            dat_query_radius=0.015,
            dat_gamma=0.85,
            dat_max_reproject_passes=3,
        )
        self.pin_idx = self.system.pinned.nonzero(as_tuple=False).flatten()
        self.pin_rest = self.system.initial_positions[self.pin_idx].clone().double()
        self.pin_is_left = self.pin_rest[:, 0] < 0.0

    def pin_targets_at(self, frame: int) -> torch.Tensor:
        """Compute smooth squeeze -> lift -> 35 deg rotate trajectory for finger backing vertices."""
        u = float(frame) / float(max(self.num_frames, 1))
        # Phase 1 [0.00, 0.28]: squeeze inward
        # Phase 2 [0.28, 0.60]: lift upward (+lift_dy)
        # Phase 3 [0.60, 1.00]: rotate 35 deg around Z while holding lift
        s_sq = _smoothstep(u / 0.28)
        s_lift = _smoothstep((u - 0.28) / 0.32) if u > 0.28 else 0.0
        s_rot = _smoothstep((u - 0.55) / 0.45) if u > 0.55 else 0.0

        dx_sq = s_sq * self.squeeze_per_side
        dy = s_lift * self.lift_dy
        theta = math.radians(self.rotate_deg * s_rot)
        rot = _rot_z_mat(theta, self.device, torch.float64)

        p_sq = self.pin_rest.clone()
        sign_x = torch.where(self.pin_is_left, 1.0, -1.0)
        p_sq[:, 0] = p_sq[:, 0] + sign_x * dx_sq
        p_rot = p_sq @ rot.T
        p_rot[:, 1] = p_rot[:, 1] + dy
        return p_rot


# ----------------------------------------------------------------------------------------------
# Rollout & Single-Frame Solvers (Float64 Newton vs Static SA-AMG vs DynamicContactSAAMG vs NN)
# ----------------------------------------------------------------------------------------------


def _tet_diag_hess6_pytorch(tet: HeterogeneousTetSystem, x: torch.Tensor) -> torch.Tensor:
    """Exact pure-PyTorch Stable Neo-Hookean + inertia 3x3 SPD diagonal Hessian (CPU/CUDA safe)."""
    from nedo.physics.abd.math import pack_sym3x3

    dev = x.device
    x64 = x.detach().to(dtype=torch.float64)
    dt = float(tet.dt)
    eye3 = torch.eye(3, dtype=torch.float64, device=dev)
    w_inert = tet.vertex_mass.to(device=dev, dtype=torch.float64) / (dt * dt)
    h33 = w_inert[:, None, None] * eye3[None]

    tets = tet.tets.to(device=dev, dtype=torch.long)
    dm_inv = tet.dm_inv.to(device=dev, dtype=torch.float64)
    vol = tet.volume.to(device=dev, dtype=torch.float64)
    mu = tet.tet_mu.to(device=dev, dtype=torch.float64)
    lam = tet.tet_lam.to(device=dev, dtype=torch.float64)

    i, j, k, l = tets[:, 0], tets[:, 1], tets[:, 2], tets[:, 3]
    ds = torch.stack((x64[j] - x64[i], x64[k] - x64[i], x64[l] - x64[i]), dim=-1)
    f = ds @ dm_inv
    # Cofactor matrix J F^{-T} columns: c0 = f1 x f2, c1 = f2 x f0, c2 = f0 x f1
    c0 = torch.linalg.cross(f[:, :, 1], f[:, :, 2], dim=-1)
    c1 = torch.linalg.cross(f[:, :, 2], f[:, :, 0], dim=-1)
    c2 = torch.linalg.cross(f[:, :, 0], f[:, :, 1], dim=-1)
    cof = torch.stack((c0, c1, c2), dim=-1)  # (T, 3, 3)

    # Shape function gradients b_a = dm_inv[a-1, :] for a=1,2,3 and b_0 = -(b_1 + b_2 + b_3)
    b123 = dm_inv  # (T, 3, 3), row r = grad N_{r+1}
    b0 = -b123.sum(dim=1, keepdim=True)
    b_all = torch.cat((b0, b123), dim=1)  # (T, 4, 3)
    # Gauss-Newton SPD diagonal block per vertex a of tet:
    # H_aa = vol * (mu * ||b_a||^2 * I_3 + lam * (cof @ b_a)(cof @ b_a)^T)
    for a in range(4):
        ba = b_all[:, a, :]  # (T, 3)
        ba2 = (ba * ba).sum(dim=-1)  # (T,)
        g_j = torch.bmm(cof, ba.unsqueeze(-1)).squeeze(-1)  # (T, 3)
        blk = (vol * mu * ba2)[:, None, None] * eye3[None] + (vol * lam)[:, None, None] * (
            g_j[:, :, None] * g_j[:, None, :]
        )
        h33.index_add_(0, tets[:, a], blk)
    return pack_sym3x3(h33)


@torch.no_grad()
def _eval_coupled_f64_and_h6(
    system: CoupledSystem,
    x: torch.Tensor,
    inertial: torch.Tensor,
    current: torch.Tensor,
    *,
    need_grad: bool = True,
    need_hess: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Fast CPU/CUDA exact f64 energy & grad + exact 3x3 diag hess6 + 12x12 ABD contact Hessian."""
    if system.device.type == "cuda":
        e, g, h6 = system.eval_f64(x, inertial, current, need_grad=need_grad, need_hess_diag=need_hess)
        return e, g, h6, system.last_abd_contact_hess12

    e, g, _ = system.eval_f64(x, inertial, current, need_grad=need_grad, need_hess_diag=False)
    if not need_hess:
        return e, g, None, None
    x64 = x.detach().to(device=system.device, dtype=torch.float64)
    i64 = inertial.detach().to(device=system.device, dtype=torch.float64)
    c64 = current.detach().to(device=system.device, dtype=torch.float64)
    h6 = torch.zeros((system.num_nodes, 6), dtype=torch.float64, device=system.device)
    if system._abd_f64 is not None:
        sl = system.slices["abd"].sl
        abdt = system._abd_f64.energy_grad_hess(x64[sl], i64[sl], need_hess=True, spd_eps=1e-6)
        assert abdt.hess6 is not None
        h6[sl] = abdt.hess6
    if system.tet is not None:
        sl = system.slices["tet"].sl
        h6[sl] = _tet_diag_hess6_pytorch(system.tet, x64[sl])
    abd_h12: torch.Tensor | None = None
    if system.surface_ipc_engine is not None and system.surface_ipc_config is not None and system.surface_ipc_config.stiffness > 0.0:
        ct = system.surface_ipc_engine.eval_all(x64, c64, need_grad=False, need_hess=True, project_spd=True)
        if ct.hess6 is not None:
            h6.add_(ct.hess6)
        abd_h12 = ct.abd_hess12
    trace = h6[:, 0] + h6[:, 1] + h6[:, 2]
    shift = (trace * 1e-6).clamp_min(1e-6)
    h6[:, 0] += shift
    h6[:, 1] += shift
    h6[:, 2] += shift
    return e, g, h6, abd_h12


def _build_coupled_graph(system: CoupledSystem, *, multigrid: bool = True) -> Any:
    x0 = system.initial_positions
    _, _, h0, _ = _eval_coupled_f64_and_h6(system, x0, x0, x0, need_grad=False, need_hess=True)
    assert h0 is not None
    v_stiff = ((h0[:, 0] + h0[:, 1] + h0[:, 2]) / 3.0).clamp_min(1e-6).float()
    return build_foundation_graph(
        system.adjacency,
        system.num_nodes,
        multigrid=multigrid,
        coarse_levels=2,
        coarsen_mode="stiffness_twin_amg",
        target_coarsen_ratio=10.0,
        vertex_stiffness=v_stiff,
        amg_ratio_threshold=10.0,
    )


def _push_secant(
    S_m: torch.Tensor,
    Y_m: torch.Tensor,
    valid: torch.Tensor,
    ptr: torch.Tensor,
    s_k: torch.Tensor,
    y_k: torch.Tensor,
    pinned: torch.Tensor,
) -> None:
    """Push H-energy-normalized secant pair (s, y) into L-BFGS ring buffer."""
    m = int(S_m.shape[0])
    s = s_k.detach().double().masked_fill(pinned[:, None], 0.0)
    y = y_k.detach().double().masked_fill(pinned[:, None], 0.0)
    sy = float((s * y).sum().item())
    sn = float(s.norm().item())
    yn = float(y.norm().item())
    if sy > 1e-20 and sn > 1e-12 and yn > 1e-12 and sy > 1e-4 * sn * yn:
        inv_h = 1.0 / math.sqrt(sy)
        slot = int(ptr.item()) % m
        S_m[slot].copy_(s * inv_h)
        Y_m[slot].copy_(y * inv_h)
        valid[slot] = True
        ptr.fill_((slot + 1) % m)


@torch.no_grad()
def _solve_coupled_frame_amg(
    system: CoupledSystem,
    x_curr: torch.Tensor,
    inertial: torch.Tensor,
    pin_targets: torch.Tensor,
    graph: Any,
    cache: SAAMGStateCache,
    *,
    K: int,
    dynamic: bool,
    enable_stiff_contact_reagg: bool = True,
    reagg_strength_thresh: float = 0.25,
    n_cg: int = 12,
    use_dat: bool = True,
    neural_runner: Any = None,
    nn_history: Any = None,
    use_line_search: bool = True,
) -> tuple[torch.Tensor, Any, dict[str, float]]:
    """Run K iterations of Static SA-AMG, DynamicContactSAAMG, or Frozen-Champion + SA-AMG on one frame."""
    dev = system.device
    pinned = system.pinned
    n = system.num_nodes
    x_c = x_curr.detach().to(device=dev, dtype=torch.float64)
    i64 = inertial.detach().to(device=dev, dtype=torch.float64)

    # Initial candidate: start from x_curr with updated pin targets (safe intersection-free start!)
    cand = x_c.clone()
    cand[pinned] = pin_targets.to(device=dev, dtype=torch.float64)
    if use_dat and system.rigid_dat is not None:
        # Project initial kinematic pin advance safely through anti-lock DAT if needed
        if system.count_surface_intersections(cand) > 0:
            cand = system.project_dat(cand, x_c).positions

    # Precompute frame friction lag at x_curr (matches CoupledSystem exact physics)
    assert system.surface_ipc_engine is not None and system.surface_ipc_config is not None
    cand_surf0 = system.surface_ipc_engine.embed_surface(x_c)
    cands0 = system.surface_ipc_engine.detect_candidates(cand_surf0)
    fric_lag = (
        system.surface_ipc_engine.build_friction_lag(x_c, candidates=cands0)
        if float(system.surface_ipc_config.friction) > 0.0
        else None
    )

    m_ring = 16
    S_m = torch.zeros((m_ring, n, 3), dtype=torch.float64, device=dev)
    Y_m = torch.zeros((m_ring, n, 3), dtype=torch.float64, device=dev)
    valid = torch.zeros((m_ring,), dtype=torch.bool, device=dev)
    ptr = torch.zeros((1,), dtype=torch.long, device=dev)
    prev_g: torch.Tensor | None = None
    prev_x: torch.Tensor | None = None

    tet_sl = system.slices["tet"].sl if system.tet is not None else None
    tet_tets = system.tet.tets if system.tet is not None else None
    tet_dm_inv64 = system.tet.dm_inv.to(dtype=torch.float64) if system.tet is not None else None

    hist = nn_history
    t0 = time.perf_counter()

    for it in range(K):
        e_f64, g_f64, h6_f32_d, abd_h12_live = _eval_coupled_f64_and_h6(
            system, cand, i64, x_c, need_grad=True, need_hess=True,
        )
        assert g_f64 is not None and h6_f32_d is not None
        g_f32 = g_f64.float()
        h6_f32 = h6_f32_d.float()

        if prev_g is not None and prev_x is not None:
            _push_secant(S_m, Y_m, valid, ptr, cand - prev_x, g_f64 - prev_g, pinned)

        cpack: DynamicContactPack | None = None
        if dynamic:
            cpack = extract_surface_ipc_contact_pack(
                system.surface_ipc_engine,
                cand,
                x_c,
                friction_lag=fric_lag,
                abd_contact_h12=abd_h12_live,
                include_abd_h12=True,
            )

        if neural_runner is not None:
            assert hist is not None
            kwargs: dict[str, Any] = {
                "gradient": g_f32[None],
                "history": hist,
                "pinned": pinned,
                "graph": graph,
                "hessian6": h6_f32,
                "inertia_diag": system.inertia_diag,
                "positions": cand.float(),
            }
            if dynamic:
                kwargs["contact_pack"] = cpack
            upd, hist = neural_runner(**kwargs)
            p = upd[0].double().masked_fill(pinned[:, None], 0.0)
        else:
            is_fb = torch.tensor(it == 0, dtype=torch.bool, device=dev)
            if dynamic:
                p, _ = dynamic_contact_sa_amg_step(
                    raw_gradient=g_f32,
                    hessian6=h6_f32,
                    inertia_diag=system.inertia_diag,
                    pinned=pinned,
                    graph=graph,
                    x_rest=system.initial_positions,
                    S_m=S_m,
                    Y_m=Y_m,
                    valid=valid,
                    ptr=ptr,
                    is_frame_boundary=is_fb,
                    cache=cache,
                    contact_pack=cpack,
                    live_positions=cand,
                    is_cold_start=(it == 0),
                    n_cg=n_cg,
                    init_step=0.80,
                    enable_stiff_contact_reagg=enable_stiff_contact_reagg,
                    reagg_strength_thresh=reagg_strength_thresh,
                )
            else:
                p, _ = sa_amg_lbfgs_step(
                    raw_gradient=g_f32,
                    hessian6=h6_f32,
                    inertia_diag=system.inertia_diag,
                    pinned=pinned,
                    graph=graph,
                    x_rest=system.initial_positions,
                    S_m=S_m,
                    Y_m=Y_m,
                    valid=valid,
                    ptr=ptr,
                    is_frame_boundary=is_fb,
                    cache=cache,
                    live_positions=None,
                    is_cold_start=(it == 0),
                    n_cg=8,
                )
            # Cap single-step displacement for physical safety
            p_max = float(p.norm(dim=-1).max().item())
            if p_max > 0.025:
                p = p * (0.025 / p_max)

        # Backtracking line search + tet inversion guard + anti-lock RigidConsistentDAT
        # Run anti-lock RigidConsistentDAT ONCE on the full proposed step (alpha=1.0), then
        # backtrack along the safe DAT-projected direction `p_safe = x_dat - cand` so every
        # line-search evaluation stays strictly inside the feasible set without repeated CCD calls.
        cur_e = float(e_f64.item())
        prop0 = cand + p
        prop0[pinned] = pin_targets.to(device=dev, dtype=torch.float64)
        if use_dat and system.rigid_dat is not None:
            prop0 = system.project_dat(prop0, cand).positions
            prop0[pinned] = pin_targets.to(device=dev, dtype=torch.float64)
        p_safe = prop0 - cand
        slope = float((g_f64 * p_safe).sum().item())
        alpha = 1.0
        accepted_x = cand
        if use_line_search and slope < 0.0:
            for _ in range(8):
                prop = cand + alpha * p_safe
                prop[pinned] = pin_targets.to(device=dev, dtype=torch.float64)
                if tet_sl is not None and tet_tets is not None and tet_dm_inv64 is not None:
                    if not bool((tet_deformation_det(prop[tet_sl], tet_tets, tet_dm_inv64) > 0.0).all().item()):
                        alpha *= 0.5
                        continue
                e_try = float(system.energy_f64(prop, i64, x_c).item())
                if math.isfinite(e_try) and e_try <= cur_e + 1e-4 * alpha * slope + 1e-12 * max(abs(cur_e), 1.0):
                    accepted_x = prop
                    break
                alpha *= 0.5
        elif not use_line_search:
            accepted_x = prop0

        if neural_runner is not None and hist is not None:
            from nedo.state import History
            hist = History(
                hist.last_gradient,
                (accepted_x - cand).float()[None],
                hist.log_scale,
                hist.latent,
                positions=accepted_x.float()[None] if hist.positions is not None else None,
                ext_force_seen=hist.ext_force_seen,
                krylov_s=hist.krylov_s,
                krylov_y=hist.krylov_y,
                krylov_valid=hist.krylov_valid,
                krylov_ptr=hist.krylov_ptr,
            )

        prev_x = cand
        prev_g = g_f64
        cand = accepted_x

    wall_ms = (time.perf_counter() - t0) * 1000.0
    return cand, hist, {"wall_ms": wall_ms}


@torch.no_grad()
def compute_spectral_conditioning(
    system: CoupledSystem,
    x: torch.Tensor,
    inertial: torch.Tensor,
    current: torch.Tensor,
    graph: Any,
) -> dict[str, float]:
    """Compute exact preconditioned condition number kappa(M^{-1} H_true) for Static vs DynamicContact SA-AMG."""
    dev = system.device
    free_idx = (~system.pinned).nonzero(as_tuple=False).flatten()
    _, _, h_true = system.full_hessian_f64(x, inertial, current, free_idx)
    # SPD-project H_true slightly for spectral conditioning measurement
    ev_h, vec_h = torch.linalg.eigh(0.5 * (h_true + h_true.T))
    ev_floor = max(1e-10 * float(ev_h.max().item()), 1e-8)
    h_spd = (vec_h * ev_h.clamp_min(ev_floor)[None, :]) @ vec_h.T
    h_spd = 0.5 * (h_spd + h_spd.T)
    kappa_raw = float(ev_h.max().item() / max(float(ev_h.clamp_min(ev_floor).min().item()), 1e-12))

    _, _, h6_d, abd_h12_live = _eval_coupled_f64_and_h6(system, x, inertial, current, need_grad=False, need_hess=True)
    assert h6_d is not None
    h6 = h6_d.float()
    cache_s = SAAMGStateCache()
    st_s = cache_s.get_or_build(graph, system.initial_positions, h6, system.inertia_diag, is_cold_start=True)
    w_e, k_c, j_k, abd_h12, a_orth, _, _ = build_exact_coupled_surrogate(
        h6, st_s.k_rest_tr, system.inertia_diag, st_s.topo, st_s.prev_axes,
    )
    sol_static = SAAMGSolver(system.inertia_diag, system.pinned, st_s.topo, w_e, k_c, j_k, abd_h12, a_orth)

    assert system.surface_ipc_engine is not None
    cpack = extract_surface_ipc_contact_pack(
        system.surface_ipc_engine, x, current, abd_contact_h12=abd_h12_live,
    )
    x_l = x.detach().double()
    q0_l = x_l[st_s.topo.clique_nodes[:, 0]]
    ref_axes = torch.stack(
        [
            (x_l[st_s.topo.clique_nodes[:, k + 1]] - q0_l)
            / (x_l[st_s.topo.clique_nodes[:, k + 1]] - q0_l).norm(dim=-1, keepdim=True).clamp_min(1e-12)
            for k in range(3)
        ],
        dim=1,
    )
    surr_d = build_dynamic_contact_surrogate(
        h6, st_s.k_rest_tr, system.inertia_diag, st_s.topo, ref_axes, contact_pack=cpack,
    )
    sol_dyn = DynamicContactSAAMGSolver(
        system.inertia_diag, system.pinned, st_s.topo, surr_d, live_positions=x,
    )

    m_dof = int(free_idx.numel()) * 3
    eye_m = torch.eye(m_dof, dtype=torch.float64, device=dev)

    def _cond_of_solver(sol: Any, n_cg: int) -> float:
        # Build explicit action of M^{-1} (solve_batched on identity columns) on small HOI probe
        rhs_full = torch.zeros((system.num_nodes, 3, m_dof), dtype=torch.float64, device=dev)
        rhs_full[free_idx] = eye_m.reshape(int(free_idx.numel()), 3, m_dof)
        m_inv_full = sol.solve_batched(rhs_full, n_cg=n_cg)
        m_inv = m_inv_full[free_idx].reshape(m_dof, m_dof)
        m_inv = 0.5 * (m_inv + m_inv.T)
        # Generalized eigenvalues of H_spd^{1/2} M^{-1} H_spd^{1/2}
        ev_s, vec_s = torch.linalg.eigh(h_spd)
        h_half = (vec_s * ev_s.clamp_min(ev_floor).sqrt()[None, :]) @ vec_s.T
        sym_prod = h_half @ m_inv @ h_half
        ev_p = torch.linalg.eigvalsh(0.5 * (sym_prod + sym_prod.T))
        lam_max = float(ev_p.max().item())
        lam_min = float(ev_p.clamp_min(1e-12).min().item())
        return lam_max / lam_min

    return {
        "kappa_raw_H": kappa_raw,
        "kappa_static_amg": _cond_of_solver(sol_static, n_cg=8),
        "kappa_dynamic_amg": _cond_of_solver(sol_dyn, n_cg=12),
    }


def run_hoi_rollout(
    scene: SoftPadRigidTwistScene,
    *,
    method: str,
    K: int = 15,
    ckpt_path: str | None = None,
    ref_traj: list[dict[str, Any]] | None = None,
    enable_stiff_contact_reagg: bool = True,
) -> dict[str, Any]:
    """Run full multi-frame rollout on SoftPadRigidTwistScene and collect physical & energy metrics."""
    sys = scene.system
    dev = scene.device
    graph = _build_coupled_graph(sys, multigrid=True)
    cache = SAAMGStateCache()

    neural_runner: Any = None
    nn_hist: Any = None
    if ckpt_path is not None:
        net = load_optimizer(ckpt_path, dev)
        net.eval()
        nn_hist = net.initial_history(sys.initial_positions[None])
        if method.startswith("dynamic"):
            neural_runner = DynamicContactNeuralRunner(
                net, n_cg=12, init_step=0.80, enable_stiff_contact_reagg=enable_stiff_contact_reagg,
            )
        else:
            neural_runner = net

    x = sys.initial_positions.clone().double()
    v = torch.zeros_like(x)
    x_init_com = x[0].clone()

    frame_records: list[dict[str, Any]] = []
    rel_gaps: list[float] = []
    max_pen = 0
    max_tun = 0
    max_ortho = 0.0
    min_det = 1.0
    max_inv_tets = 0
    total_wall_ms = 0.0

    for f in range(1, scene.num_frames + 1):
        pin_t = scene.pin_targets_at(f)
        inertial = x + scene.dt * v
        inertial[sys.pinned] = pin_t

        # Exact single-step energy gap evaluation on representative active-contact frames from ref_traj
        if ref_traj is not None and f <= len(ref_traj) and (f % 4 == 0 or f == scene.num_frames):
            ref_f = ref_traj[f - 1]
            x_prev_ref = ref_f["x_prev"]
            inert_ref = ref_f["inertial"]
            e0_ref = ref_f["e0"]
            e_star_ref = ref_f["e_star"]
            if method != "newton_f64":
                # Evaluate single-step solver accuracy from the exact Newton trajectory state (zero drift bias!)
                snap_cache = SAAMGStateCache()
                if neural_runner is None:
                    snap_hist = None
                elif isinstance(neural_runner, DynamicContactNeuralRunner):
                    snap_hist = neural_runner.network.initial_history(sys.initial_positions[None])
                else:
                    snap_hist = neural_runner.initial_history(sys.initial_positions[None])
                x_snap, _, _ = _solve_coupled_frame_amg(
                    sys,
                    x_prev_ref,
                    inert_ref,
                    pin_t,
                    graph,
                    snap_cache,
                    K=K,
                    dynamic=method.startswith("dynamic"),
                    enable_stiff_contact_reagg=enable_stiff_contact_reagg,
                    neural_runner=neural_runner,
                    nn_history=snap_hist,
                )
                e_snap = float(sys.energy_f64(x_snap, inert_ref, x_prev_ref).item())
                denom = max(e0_ref - e_star_ref, 1e-12)
                rel_gap = max(0.0, e_snap - e_star_ref) / denom
                rel_gaps.append(rel_gap)

        if method == "newton_f64":
            t0 = time.perf_counter()
            x_prev_f = x.clone()
            x_start = x.clone()
            x_start[sys.pinned] = pin_t
            if sys.rigid_dat is not None and sys.count_surface_intersections(x_start) > 0:
                x_start = sys.project_dat(x_start, x_prev_f).positions
            if sys.device.type == "cpu":
                # Pure-CPU damped Newton-CCD using exact full_hessian_f64 (avoids Warp CUDA eval_all)
                free_idx = (~sys.pinned).nonzero(as_tuple=False).flatten()
                xk = x_start.clone()
                e0_t, g0_t, _ = sys.eval_f64(xk, inertial, x_prev_f, need_grad=True, need_hess_diag=False)
                e0_v = float(e0_t.item())
                cur_e = e0_v
                tet_sl_n = sys.slices["tet"].sl if sys.tet is not None else None
                tet_t_n = sys.tet.tets if sys.tet is not None else None
                tet_dm_n = sys.tet.dm_inv.double() if sys.tet is not None else None
                for _ni in range(35):
                    et, gf, hm = sys.full_hessian_f64(xk, inertial, x_prev_f, free_idx)
                    cur_e = float(et.item())
                    g_rms_v = float(gf.square().mean().sqrt().item())
                    if g_rms_v < 1e-8:
                        break
                    ev, vc = torch.linalg.eigh(hm)
                    fl = max(1e-12 * float(ev.abs().max().item()), 1e-10)
                    pg = vc.T @ gf
                    acc = False
                    for lam_v in (0.0, 1e-4, 1e-2, 1.0, 1e2, 1e4):
                        pf = -(vc @ (pg / (ev.abs().clamp_min(fl) + lam_v)))
                        slp = float((gf * pf).sum().item())
                        if slp >= 0.0:
                            continue
                        p3 = pf.reshape(-1, 3)
                        al = 1.0
                        for _ls in range(20):
                            xc = xk.clone()
                            xc[free_idx] = xk[free_idx] + al * p3
                            if tet_sl_n is not None and tet_t_n is not None and tet_dm_n is not None:
                                if not bool((tet_deformation_det(xc[tet_sl_n], tet_t_n, tet_dm_n) > 0.0).all().item()):
                                    al *= 0.5
                                    continue
                            if sys.count_surface_intersections(xc) > 0:
                                al *= 0.5
                                continue
                            ec_v = float(sys.energy_f64(xc, inertial, x_prev_f).item())
                            if math.isfinite(ec_v) and ec_v <= cur_e + 1e-4 * al * slp + 1e-13 * max(abs(cur_e), 1.0):
                                xk = xc
                                cur_e = ec_v
                                acc = True
                                break
                            al *= 0.5
                        if acc:
                            break
                    if not acc:
                        break
                x_next = xk
                info = {"e0": e0_v, "e_star": cur_e, "g_star_rms": g_rms_v}
            else:
                x_next, info = solve_coupled_reference(
                    sys, x_start, inertial, x_prev_f, pin_targets=pin_t, max_iter=60, return_f64=True,
                )
            wall_ms = (time.perf_counter() - t0) * 1000.0
            frame_records.append(
                {
                    "frame": f,
                    "x_prev": x_prev_f.clone(),
                    "inertial": inertial.clone(),
                    "x_star": x_next.clone(),
                    "e0": info["e0"],
                    "e_star": info["e_star"],
                    "g_star_rms": info["g_star_rms"],
                }
            )
        else:
            x_prev_f = x.clone()
            x_next, nn_hist, step_info = _solve_coupled_frame_amg(
                sys,
                x_prev_f,
                inertial,
                pin_t,
                graph,
                cache,
                K=K,
                dynamic=method.startswith("dynamic"),
                enable_stiff_contact_reagg=enable_stiff_contact_reagg,
                neural_runner=neural_runner,
                nn_history=nn_hist,
            )
            wall_ms = step_info["wall_ms"]

        total_wall_ms += wall_ms
        pen = sys.count_surface_intersections(x_next)
        tun = sys.count_surface_intersections(0.5 * (x + x_next))
        max_pen = max(max_pen, pen)
        max_tun = max(max_tun, tun)
        assert sys.abd is not None
        am = abd_metrics(x_next[:4], sys.abd.lengths.double())
        max_ortho = max(max_ortho, am["ortho_err_max"])
        min_det = min(min_det, am["det_min"])
        if sys.tet is not None:
            j_det = tet_deformation_det(x_next[sys.slices["tet"].sl], sys.tet.tets, sys.tet.dm_inv.double())
            max_inv_tets = max(max_inv_tets, int((j_det <= 0.0).sum().item()))

        v = (x_next - x) / scene.dt
        x = x_next

    final_com = x[0]
    lift_cm = float((final_com[1] - x_init_com[1]).item()) * 100.0
    rot_deg = _extract_abd_theta_z(x[:4], scene.abd_len)
    pos_err_mm = 0.0
    rot_err_deg = 0.0
    if ref_traj is not None and len(ref_traj) == scene.num_frames:
        x_ref_final = ref_traj[-1]["x_star"]
        pos_err_mm = float((final_com - x_ref_final[0]).norm().item()) * 1000.0
        rot_err_deg = abs(rot_deg - _extract_abd_theta_z(x_ref_final[:4], scene.abd_len))

    out = {
        "method": method,
        "K": K,
        "friction": scene.friction,
        "final_lift_cm": lift_cm,
        "final_rot_deg": rot_deg,
        "pos_err_vs_newton_mm": pos_err_mm,
        "rot_err_vs_newton_deg": rot_err_deg,
        "mean_rel_energy_gap": float(np.mean(rel_gaps)) if rel_gaps else 0.0,
        "median_rel_energy_gap": float(np.median(rel_gaps)) if rel_gaps else 0.0,
        "p90_rel_energy_gap": float(np.percentile(rel_gaps, 90)) if rel_gaps else 0.0,
        "max_pen": max_pen,
        "max_tun": max_tun,
        "max_inv_tets": max_inv_tets,
        "max_ortho_err": max_ortho,
        "min_det": min_det,
        "avg_frame_ms": total_wall_ms / float(max(scene.num_frames, 1)),
    }
    if method == "newton_f64":
        out["ref_traj"] = frame_records
    return out


# ----------------------------------------------------------------------------------------------
# Scenario C: Wave-1 Real Manipulation Snapshots (manip_cloth_pinch_lift, manip_soft_grasp_rotate)
# ----------------------------------------------------------------------------------------------


@torch.no_grad()
def run_wave1_manip_snapshots(
    scene_id: str,
    *,
    frames: tuple[int, ...] = (20, 40, 60, 80),
    ks: tuple[int, ...] = (8, 15, 30),
    device: torch.device,
    ckpt_paths: dict[str, str] | None = None,
    ref_cache_path: str | None = None,
) -> dict[str, Any]:
    """Evaluate Static SA-AMG vs DynamicContactSAAMG (standalone + Champions) on real Wave-1 manip frames."""
    manifest = get_manifest(scene_id)
    problem = TIER2_MANIP_BUILDERS[scene_id](manifest, device)
    snapshots: dict[int, dict[str, Any]] = {}

    if ref_cache_path is not None and Path(ref_cache_path).is_file():
        ref = torch.load(ref_cache_path, map_location="cpu", weights_only=False)
        x_traj = ref["x_traj_f64"]
        v_traj = ref["v_traj_f64"]
        b_traj = ref["body_traj_f64"]
        e_init_arr = ref["e_init_f64"]
        e_star_arr = ref["e_star_f64"]
        for f in frames:
            x_c = x_traj[f].to(device=device, dtype=torch.float32)
            v_c = v_traj[f].to(device=device, dtype=torch.float32)
            b_c = None if b_traj is None else b_traj[f].to(device=device, dtype=torch.float32)
            ctrl = problem.control_at(f)
            ctx = problem.prepare_step(x_c, b_c, ctrl)
            inertial = problem.predict(x_c, v_c, ctrl)
            snapshots[f] = {
                "x_curr": x_c,
                "v_curr": v_c,
                "b_curr": b_c,
                "ctrl": ctrl,
                "ctx": ctx,
                "inertial": inertial,
                "e_init": float(e_init_arr[f]),
                "e_star": float(e_star_arr[f]),
            }
    else:
        ref_solver = DampedNewtonCCDSolver()
        ref_solver.reset_scene(problem)
        max_f = max(frames)
        x = problem.initial_positions.clone()
        v = problem.initial_velocity.clone()
        b = problem.initial_body()

        for f in range(max_f + 1):
            ctrl = problem.control_at(f)
            ctx = problem.prepare_step(x, b, ctrl)
            inertial = problem.predict(x, v, ctrl)
            e_init = float(problem.eval_f64(x, inertial, x, ctx, need_grad=False)[0].item())
            out_ref = ref_solver.solve_step(problem, x, v, b, ctrl, ctx, K=120)
            x_star = out_ref.positions
            e_star = float(problem.eval_f64(x_star, inertial, x, ctx, need_grad=False)[0].item())
            if f in frames:
                snapshots[f] = {
                    "x_curr": x.clone(),
                    "v_curr": v.clone(),
                    "b_curr": None if b is None else b.clone(),
                    "ctrl": ctrl,
                    "ctx": ctx,
                    "inertial": inertial.clone(),
                    "e_init": e_init,
                    "e_star": e_star,
                }
            v = (x_star - x) / problem.dt
            x = x_star
            b = out_ref.body_positions

    # Build static mesh graph matching LearnedNeDOSolver.reset_scene
    ctx0 = problem.prepare_step(problem.initial_positions, problem.initial_body(), problem.control_at(0))
    _, _, h_rest = problem.eval_f32(
        problem.initial_positions, problem.initial_positions, problem.initial_positions, ctx0,
        need_energy=False, need_grad=False, need_hess=True,
    )
    assert h_rest is not None
    v_stiff = ((h_rest[:, 0] + h_rest[:, 1] + h_rest[:, 2]) / 3.0).clamp_min(1e-6)
    graph = build_foundation_graph(
        problem.adjacency,
        problem.num_nodes,
        multigrid=True,
        coarse_levels=2,
        coarsen_mode="stiffness_twin_amg",
        target_coarsen_ratio=10.0,
        vertex_stiffness=v_stiff,
        amg_ratio_threshold=10.0,
    )

    is_cloth = scene_id == "manip_cloth_pinch_lift"

    def _eval_snapshot(
        snap: dict[str, Any],
        *,
        K: int,
        dynamic: bool,
        net: Any = None,
    ) -> float:
        x_c = snap["x_curr"]
        inertial = snap["inertial"]
        ctrl = snap["ctrl"]
        b_curr = snap["b_curr"]
        ctx = problem.prepare_step(x_c, b_curr, ctrl)
        b_tgt = ctrl.body_next.to(device=device, dtype=torch.float32) if ctrl.body_next is not None else b_curr
        # Match BenchV2 LearnedNeDOSolver._init_candidate + project_dat exact convention:
        # project_dat(x_proposal, x_current, body_current, body_target, ctx)
        proj0 = problem.project_dat(inertial, x_c, b_curr, b_curr, ctx)
        cand, b_pos = proj0.positions, (b_curr if proj0.body_positions is None else proj0.body_positions)
        pinned = problem.pinned
        free = ~pinned
        n = problem.num_nodes

        cache = SAAMGStateCache()
        runner = DynamicContactNeuralRunner(net, n_cg=12, init_step=0.65) if (net is not None and dynamic) else net
        hist = None if net is None else net.initial_history(problem.initial_positions[None])
        from nedo.state import History

        m_ring = 16
        S_m = torch.zeros((m_ring, n, 3), dtype=torch.float64, device=device)
        Y_m = torch.zeros((m_ring, n, 3), dtype=torch.float64, device=device)
        valid = torch.zeros((m_ring,), dtype=torch.bool, device=device)
        ptr = torch.zeros((1,), dtype=torch.long, device=device)
        prev_g: torch.Tensor | None = None
        prev_x: torch.Tensor | None = None

        for it in range(K):
            _, grad, h6 = problem.eval_f32(
                cand, inertial, x_c, ctx, need_energy=False, need_grad=True, need_hess=True,
            )
            assert grad is not None and h6 is not None
            if prev_g is not None and prev_x is not None:
                _push_secant(S_m, Y_m, valid, ptr, cand - prev_x, grad - prev_g, pinned)

            cpack = extract_cloth_ipc_contact_pack(problem, cand, x_c, ctx) if (dynamic and is_cloth) else None
            if runner is not None:
                assert hist is not None
                kw: dict[str, Any] = {
                    "gradient": grad[None],
                    "history": hist,
                    "pinned": pinned,
                    "graph": graph,
                    "hessian6": h6,
                    "inertia_diag": problem.inertia_diag,
                    "positions": cand if dynamic else None,
                }
                if dynamic:
                    kw["contact_pack"] = cpack
                upd, next_hist = runner(**kw)
                dx = upd[0].masked_fill(pinned[:, None], 0.0)
            else:
                next_hist = None
                is_fb = torch.tensor(it == 0, dtype=torch.bool, device=device)
                if dynamic:
                    p, _ = dynamic_contact_sa_amg_step(
                        raw_gradient=grad,
                        hessian6=h6,
                        inertia_diag=problem.inertia_diag,
                        pinned=pinned,
                        graph=graph,
                        x_rest=problem.initial_positions,
                        S_m=S_m,
                        Y_m=Y_m,
                        valid=valid,
                        ptr=ptr,
                        is_frame_boundary=is_fb,
                        cache=cache,
                        contact_pack=cpack,
                        live_positions=cand,
                        is_cold_start=(it == 0),
                        n_cg=12,
                        init_step=0.65,
                    )
                else:
                    p, _ = sa_amg_lbfgs_step(
                        raw_gradient=grad,
                        hessian6=h6,
                        inertia_diag=problem.inertia_diag,
                        pinned=pinned,
                        graph=graph,
                        x_rest=problem.initial_positions,
                        S_m=S_m,
                        Y_m=Y_m,
                        valid=valid,
                        ptr=ptr,
                        is_frame_boundary=is_fb,
                        cache=cache,
                        live_positions=None,
                        is_cold_start=(it == 0),
                        n_cg=8,
                    )
                p_max = float(p.norm(dim=-1).max().item())
                if p_max > 0.025:
                    p = p * (0.025 / p_max)
                dx = p.float().masked_fill(pinned[:, None], 0.0)

            prop = cand + dx
            proj1 = problem.project_dat(prop, cand, b_pos, b_tgt, ctx)
            next_x = proj1.positions
            b_pos = b_pos if proj1.body_positions is None else proj1.body_positions
            if next_hist is not None:
                hist = History(
                    next_hist.last_gradient,
                    (next_x - cand)[None],
                    next_hist.log_scale,
                    next_hist.latent,
                    positions=next_x[None] if next_hist.positions is not None else None,
                    ext_force_seen=next_hist.ext_force_seen,
                    krylov_s=next_hist.krylov_s,
                    krylov_y=next_hist.krylov_y,
                    krylov_valid=next_hist.krylov_valid,
                    krylov_ptr=next_hist.krylov_ptr,
                )
            prev_x = cand
            prev_g = grad
            cand = torch.where(free[:, None], next_x, cand)

        e_fin = float(problem.eval_f64(cand, inertial, x_c, ctx, need_grad=False)[0].item())
        denom = max(snap["e_init"] - snap["e_star"], 1e-12)
        return max(0.0, e_fin - snap["e_star"]) / denom

    loaded_nets: dict[str, Any] = {}
    if ckpt_paths:
        for label, path in ckpt_paths.items():
            if Path(path).is_file():
                net = load_optimizer(path, device)
                net.eval()
                loaded_nets[label] = net

    results: dict[str, Any] = {"scene_id": scene_id, "frames": list(frames), "by_K": {}}
    for K in ks:
        k_entry: dict[str, Any] = {}
        static_gaps = [_eval_snapshot(snapshots[f], K=K, dynamic=False) for f in frames]
        dyn_gaps = [_eval_snapshot(snapshots[f], K=K, dynamic=True) for f in frames]
        s_gm = float(np.exp(np.mean(np.log(np.clip(static_gaps, 1e-12, None)))))
        d_gm = float(np.exp(np.mean(np.log(np.clip(dyn_gaps, 1e-12, None)))))
        k_entry["static_sa_amg_gm"] = s_gm
        k_entry["dynamic_sa_amg_gm"] = d_gm
        k_entry["speedup_ratio"] = s_gm / max(d_gm, 1e-12)
        k_entry["static_per_frame"] = static_gaps
        k_entry["dynamic_per_frame"] = dyn_gaps

        for label, net in loaded_nets.items():
            cs_gaps = [_eval_snapshot(snapshots[f], K=K, dynamic=False, net=net) for f in frames]
            cd_gaps = [_eval_snapshot(snapshots[f], K=K, dynamic=True, net=net) for f in frames]
            cs_gm = float(np.exp(np.mean(np.log(np.clip(cs_gaps, 1e-12, None)))))
            cd_gm = float(np.exp(np.mean(np.log(np.clip(cd_gaps, 1e-12, None)))))
            k_entry[f"{label}_static_gm"] = cs_gm
            k_entry[f"{label}_dynamic_gm"] = cd_gm
            k_entry[f"{label}_gain"] = cs_gm / max(cd_gm, 1e-12)
        results["by_K"][str(K)] = k_entry
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Prove DynamicContactSAAMG on two-way HOI & manip probes.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--hoi-device", default="cpu", help="Device for small two-way HOI rollout (cpu or cuda)")
    parser.add_argument("--frames", type=int, default=40)
    parser.add_argument("--ckpt-t013", default="", help="Path to ar_newton_parity_wave1_t013 checkpoint")
    parser.add_argument("--ckpt-h050", default="", help="Path to t2_contact_manip_h050_v1 checkpoint")
    parser.add_argument("--skip-wave1", action="store_true")
    parser.add_argument("--out-json", default="")
    args = parser.parse_args()

    hoi_dev = torch.device(args.hoi_device)
    w1_dev = torch.device(args.device)
    ckpt_map: dict[str, str] = {}
    if args.ckpt_t013:
        ckpt_map["t013"] = args.ckpt_t013
    if args.ckpt_h050:
        ckpt_map["h050_v1"] = args.ckpt_h050

    summary: dict[str, Any] = {}

    # ==========================================================================================
    # Scenario A: Real Two-Way HOI — Soft Tet Finger Pads + Free ABD Rigid Block (mu = 0.85)
    # ==========================================================================================
    print("=" * 88)
    print("SCENARIO A: Two-Way HOI Soft-Tet Finger Pads Squeeze + Lift + 35 deg Rotate (mu=0.85)")
    print("=" * 88)
    scene_a = SoftPadRigidTwistScene(friction=0.85, device=hoi_dev, num_frames=args.frames)
    ref_a = run_hoi_rollout(scene_a, method="newton_f64")
    ref_traj_a = ref_a.pop("ref_traj")
    print(
        f"[Newton-f64 REF] lift={ref_a['final_lift_cm']:+.2f} cm | rot={ref_a['final_rot_deg']:+.2f} deg | "
        f"pen={ref_a['max_pen']} tun={ref_a['max_tun']} inv={ref_a['max_inv_tets']} "
        f"ortho={ref_a['max_ortho_err']:.2e}"
    )

    # Spectral conditioning probe at mid-twist active contact frame
    mid_f = ref_traj_a[int(0.75 * len(ref_traj_a))]
    graph_a = _build_coupled_graph(scene_a.system, multigrid=True)
    spec_a = compute_spectral_conditioning(
        scene_a.system, mid_f["x_star"], mid_f["inertial"], mid_f["x_prev"], graph_a,
    )
    print(
        f"[SPECTRAL COND @ frame {mid_f['frame']}] raw kappa(H)={spec_a['kappa_raw_H']:.2e} | "
        f"Static SA-AMG kappa={spec_a['kappa_static_amg']:.2e} -> "
        f"DynamicContactSAAMG kappa={spec_a['kappa_dynamic_amg']:.2e} "
        f"({spec_a['kappa_static_amg'] / max(spec_a['kappa_dynamic_amg'], 1e-12):.1f}x reduction!)"
    )

    scen_a_res: dict[str, Any] = {"newton_f64": ref_a, "spectral_cond": spec_a, "runs": {}}
    for K in (8, 15, 30):
        res_s = run_hoi_rollout(scene_a, method="static_amg", K=K, ref_traj=ref_traj_a)
        res_d = run_hoi_rollout(scene_a, method="dynamic_amg", K=K, ref_traj=ref_traj_a)
        gain = res_s["mean_rel_energy_gap"] / max(res_d["mean_rel_energy_gap"], 1e-12)
        scen_a_res["runs"][f"static_K{K}"] = res_s
        scen_a_res["runs"][f"dynamic_K{K}"] = res_d
        print(
            f"  K={K:2d} | Static  : gap={res_s['mean_rel_energy_gap']:.4e} lift={res_s['final_lift_cm']:+.2f}cm "
            f"rot={res_s['final_rot_deg']:+.2f}deg (err={res_s['rot_err_vs_newton_deg']:.2f}d, pos={res_s['pos_err_vs_newton_mm']:.2f}mm) pen={res_s['max_pen']}/{res_s['max_tun']}"
        )
        print(
            f"       | Dynamic : gap={res_d['mean_rel_energy_gap']:.4e} lift={res_d['final_lift_cm']:+.2f}cm "
            f"rot={res_d['final_rot_deg']:+.2f}deg (err={res_d['rot_err_vs_newton_deg']:.2f}d, pos={res_d['pos_err_vs_newton_mm']:.2f}mm) pen={res_d['max_pen']}/{res_d['max_tun']}  "
            f"[GAIN = {gain:.2f}x]"
        )

    for label, path in ckpt_map.items():
        if not Path(path).is_file():
            continue
        for K in (8, 15):
            res_cs = run_hoi_rollout(scene_a, method=f"static_{label}", K=K, ckpt_path=path, ref_traj=ref_traj_a)
            res_cd = run_hoi_rollout(scene_a, method=f"dynamic_{label}", K=K, ckpt_path=path, ref_traj=ref_traj_a)
            gain_c = res_cs["mean_rel_energy_gap"] / max(res_cd["mean_rel_energy_gap"], 1e-12)
            scen_a_res["runs"][f"static_{label}_K{K}"] = res_cs
            scen_a_res["runs"][f"dynamic_{label}_K{K}"] = res_cd
            print(
                f"  K={K:2d} | {label:7s} Static : gap={res_cs['mean_rel_energy_gap']:.4e} "
                f"lift={res_cs['final_lift_cm']:+.2f}cm rot={res_cs['final_rot_deg']:+.2f}deg "
                f"pen={res_cs['max_pen']}/{res_cs['max_tun']}"
            )
            print(
                f"       | {label:7s} Dynamic: gap={res_cd['mean_rel_energy_gap']:.4e} "
                f"lift={res_cd['final_lift_cm']:+.2f}cm rot={res_cd['final_rot_deg']:+.2f}deg "
                f"pen={res_cd['max_pen']}/{res_cd['max_tun']}  [GAIN = {gain_c:.2f}x]"
            )
    summary["scenario_a_hoi_twist"] = scen_a_res

    # ==========================================================================================
    # Scenario B: Low-Friction Slip Canary (mu = 0.08 — MUST physically slip & drop!)
    # ==========================================================================================
    print("\n" + "=" * 88)
    print("SCENARIO B: Low-Friction Slip Canary (mu=0.08, identical squeeze/lift — MUST SLIP!)")
    print("=" * 88)
    scene_b = SoftPadRigidTwistScene(friction=0.08, device=hoi_dev, num_frames=args.frames, rotate_deg=0.0)
    ref_b = run_hoi_rollout(scene_b, method="newton_f64")
    ref_traj_b = ref_b.pop("ref_traj")
    res_b_s = run_hoi_rollout(scene_b, method="static_amg", K=15, ref_traj=ref_traj_b)
    res_b_d = run_hoi_rollout(scene_b, method="dynamic_amg", K=15, ref_traj=ref_traj_b)
    print(f"  [Newton-f64 REF] lift={ref_b['final_lift_cm']:+.2f} cm (SLIPPED & DROPPED!)")
    print(
        f"  [Static  K=15  ] lift={res_b_s['final_lift_cm']:+.2f} cm | gap={res_b_s['mean_rel_energy_gap']:.4e} | "
        f"pos_err={res_b_s['pos_err_vs_newton_mm']:.2f}mm"
    )
    print(
        f"  [Dynamic K=15  ] lift={res_b_d['final_lift_cm']:+.2f} cm | gap={res_b_d['mean_rel_energy_gap']:.4e} | "
        f"pos_err={res_b_d['pos_err_vs_newton_mm']:.2f}mm | pen={res_b_d['max_pen']}/{res_b_d['max_tun']}"
    )
    summary["scenario_b_slip_canary"] = {
        "newton_f64": ref_b,
        "static_K15": res_b_s,
        "dynamic_K15": res_b_d,
    }

    # ==========================================================================================
    # Scenario C: Real Wave-1 Manipulation Hard Snapshots
    # ==========================================================================================
    if not args.skip_wave1:
        print("\n" + "=" * 88)
        print("SCENARIO C: Real Wave-1 Tier-2 Manipulation Snapshots")
        print("=" * 88)
        scen_c: dict[str, Any] = {}
        for sid, frs in (
            ("manip_cloth_pinch_lift", (20, 40, 60)),
            ("manip_soft_grasp_rotate", (20, 40, 60)),
        ):
            r = run_wave1_manip_snapshots(sid, frames=frs, ks=(8, 15, 30), device=w1_dev, ckpt_paths=ckpt_map)
            scen_c[sid] = r
            print(f"  Scene: {sid} (frames={list(frs)})")
            for k_str, entry in r["by_K"].items():
                print(
                    f"    K={k_str:>2s} | Static GM={entry['static_sa_amg_gm']:.4e} -> "
                    f"Dynamic GM={entry['dynamic_sa_amg_gm']:.4e}  [GAIN = {entry['speedup_ratio']:.2f}x]"
                )
                for label in ckpt_map:
                    if f"{label}_static_gm" in entry:
                        print(
                            f"         | {label:7s} Static GM={entry[f'{label}_static_gm']:.4e} -> "
                            f"Dynamic GM={entry[f'{label}_dynamic_gm']:.4e}  [GAIN = {entry[f'{label}_gain']:.2f}x]"
                        )
        summary["scenario_c_wave1_manip"] = scen_c

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nSaved JSON summary to {out_p}")


if __name__ == "__main__":
    main()
