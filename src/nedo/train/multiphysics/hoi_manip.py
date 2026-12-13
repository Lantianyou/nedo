"""Procedural HOI dynamic rigid-deformable contact, joint-limit, and implicit PD servo training adapter.

Generates genuinely randomized, SO(3)-equivariant, zero-leakage procedural Hand-Object Interaction
(HOI) episodes built on NeDO's unified :class:`CoupledSystem`, two-way area-weighted :math:`C^2`
VT+EE :class:`UnifiedSurfaceIPC` + smooth Coulomb friction, anti-rotational-lock
:class:`RigidConsistentDAT`, ABD bilateral joints (``RevoluteJoint``, ``PrismaticJoint``,
``FixedJoint``), unilateral :math:`C^2` :class:`JointLimit`, and implicit Huber
:class:`JointPDServo`, paired with anisotropic 3x3 Hessian loss preconditioning and balanced
local + terminal telescoping BPTT unroll:

  1. ``compliant_prismatic_grasp_slip`` — 3-4 link articulated gripper with unilateral limits &
     Huber PD servos grasping/lifting a free eccentric ABD rigid block across bimodal wide friction
     :math:`\\mu \\in [0.05, 0.80]` (both force-closure stick and low-friction physical slip).
  2. ``soft_pad_gripper_manip`` — articulated ABD fingers bonded to randomized Neo-Hookean Tet soft
     pads manipulating a free dynamic ABD object under two-way Tet-ABD surface IPC + shear/twist.
  3. ``articulated_chain_limit_impact`` — randomized 2-4 link serial ABD manipulator mixing
     Revolute, Prismatic, and Fixed joints with :math:`C^2` limits & Huber PD servos striking an
     eccentric free ABD block or Neo-Hookean Tet deformable payload.
  4. ``compliant_channel_insert`` — 2-3 link compliant articulated arm (Prismatic push + Revolute
     compliant wrist + optional Fixed flange) driving a rigid peg into a randomized angled channel.
  5. ``multi_finger_articulated_manip`` — procedural 2-3 finger articulated hand (2-3 phalanges per
     finger -> 4-9 DOF ``RevoluteJoint`` + ``JointLimit`` + ``JointPDServo``, optional soft Tet
     fingertip pads) performing coordinated multi-finger grasp and in-hand reorientation on a free
     dynamic ABD object across wide bimodal friction :math:`\\mu \\in [0.05, 0.80]`.
  6. ``soft_finger_cloth_pinch_release`` — two opposing soft Neo-Hookean Tet fingertips mounted on
     articulated ABD carriers pinching, lifting/folding, and releasing a procedural 2-layer ``Cloth``
     stack under unified two-way Tet-Cloth + Cloth-Cloth self-contact surface IPC.

Zero Data Leakage Contract:
  * Strictly independent of ``nedo.eval``, ``nedo.bench_v2``, and ``nedo.bench_hoi`` (never imports
    or references any evaluation/guard scene).
  * Uses a domain-separated SHA-256/BLAKE2b seed stream (``HOI_TRAIN_SEED_DOMAIN``), continuous
    randomized dimensions/aspect ratios, odd/distinct Tet pad topologies, uniform random ``SO(3)``
    rotations, and continuous wide friction :math:`\\mu \\in [0.05, 0.80]`.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import numpy as np
import torch

from nedo.config import Material, PhysicsConfig
from nedo.data.cloth.curriculum import build_cloth_model
from nedo.data.cloth.geometry import ClothGeometry, _grid_faces
from nedo.energy.tet_hessian import HeterogeneousTetSystem, tet_deformation_det
from nedo.model import Model
from nedo.nn import MeshGraph
from nedo.nn import OptimizerNetwork as LearnedOptimizer
from nedo.nn import build_graph as build_foundation_graph
from nedo.nn import join_multigrid_graphs as join_graphs
from nedo.nn.dynamic_contact_amg import (
    DynamicContactPack,
    dynamic_contact_amg_train_step,
    extract_abd_joint_contact_pack,
    extract_surface_ipc_contact_pack,
    merge_contact_packs,
)
from nedo.nn.network import segment_reduce
from nedo.nn.sa_amg import SAAMGStateCache
from nedo.physics.abd import (
    ABDSystem,
    FixedJoint,
    JointLimit,
    JointPDServo,
    PrismaticJoint,
    RevoluteJoint,
    abd_metrics,
    outer_sym6,
)
from nedo.physics.coupled import (
    ABDSurfaceMesh,
    BodyVertexCoupling,
    CoupledSystem,
    SurfaceIPCConfig,
    _cloth_energy_f64,
)
from nedo.scenes import _cuboid_tets
from nedo.state import History
from nedo.train.energy_batch import _TotalEnergyNormalized

from ._sampling import derive_domain_seed as _derive_domain_seed
from ._sampling import log_uniform as _log_uniform
from ._sampling import random_so3_np as _random_so3_np
from ._sampling import safe_masked_mean as _safe_masked_mean
from ._sampling import sanitize_episode_grad as _sanitize_episode_grad
from ._sampling import step_finite_mask as _step_finite_mask
from .family import FamilyStats
from .krylov_cotrain import KrylovRingBatch, precond_grad_for_mode
from .optim import _unroll_weights
from .optim import net_step_packed as _net_step_packed
from .optim import select_episode_indices as _select_episodes
from .optim import sync_ddp_k_steps as _sync_ddp_k_steps

HOI_TRAIN_SEED_DOMAIN = "nedo_hoi_manip_procedural_train_v1"
HOI_MU_RANGE: tuple[float, float] = (0.05, 0.80)
HOI_REGIMES: tuple[str, ...] = (
    "compliant_prismatic_grasp_slip",
    "soft_pad_gripper_manip",
    "articulated_chain_limit_impact",
    "compliant_channel_insert",
    "multi_finger_articulated_manip",
    "soft_finger_cloth_pinch_release",
)
HOI_REGIME_PROBS: tuple[float, ...] = (0.14, 0.14, 0.12, 0.08, 0.24, 0.28)
HOI_DT_CHOICES: tuple[float, ...] = (1.0 / 60.0, 1.0 / 60.0, 1.0 / 45.0, 1.0 / 30.0)
HOI_VALID_LOSS_MODES: tuple[str, ...] = (
    "global",
    "precond_h025",
    "precond_h050",
    "precond_3x3_h025",
    "precond_3x3_h050",
)

# Compact Tet cell layouts strictly disjoint from OOD/guard sets ({(8,3,3),(6,3,3),(6,4,4),(4,3,4)})
_HOI_PAD_TET_CELLS: tuple[tuple[int, int, int], ...] = (
    (1, 2, 2),
    (2, 1, 2),
    (2, 2, 1),
    (1, 2, 3),
    (1, 3, 2),
)
_HOI_BLOCK_TET_CELLS: tuple[tuple[int, int, int], ...] = (
    (2, 2, 2),
    (2, 1, 2),
    (2, 2, 1),
    (3, 1, 2),
)
# Procedural double-layer cloth lattices (compact to medium-res) strictly disjoint from exam/guard lattices
# (e.g. (21,5), (12,12), (10,10), (16,16), and square benchmark meshes)
_HOI_CLOTH_LATTICES: tuple[tuple[int, int], ...] = (
    (5, 5),
    (6, 5),
    (5, 6),
    (6, 6),
    (7, 5),
    (5, 7),
    (8, 7),
    (7, 8),
    (9, 7),
    (7, 9),
    (11, 7),
)


def _derive_sample_seed(base_seed: int, index: int) -> int:
    """Domain-separated 64-bit seed disjoint from evaluation/guard seed spaces."""
    return _derive_domain_seed(HOI_TRAIN_SEED_DOMAIN, base_seed, index)


def _sample_bimodal_friction(rng: np.random.Generator) -> tuple[float, str]:
    """Sample wide friction mu in [0.05, 0.80] covering both low-mu slip and high-mu grasp."""
    u = float(rng.random())
    if u < 0.35:
        # Low-friction slip regime (prevents sticky-cheat overfitting; avoids exact guard 0.08)
        mu = float(rng.uniform(HOI_MU_RANGE[0], 0.16))
        if abs(mu - 0.08) < 1e-3:
            mu = min(0.155, mu + 0.004)
        return mu, "low_slip"
    if u < 0.55:
        mu = float(rng.uniform(0.16, 0.36))
        if abs(mu - 0.25) < 1e-3:
            mu = min(0.355, mu + 0.004)
        return mu, "mid_transition"
    mu = float(rng.uniform(0.36, HOI_MU_RANGE[1]))
    for guard_mu in (0.50, 0.55, 0.60):
        if abs(mu - guard_mu) < 1e-3:
            mu = min(HOI_MU_RANGE[1], mu + 0.004)
    return mu, "high_grasp"


def _abd_nodes_from_poses(
    centers: np.ndarray,
    rotations: np.ndarray,
    lengths: np.ndarray,
    device: torch.device,
) -> torch.Tensor:
    """Build ``(4*B, 3)`` ABD rest nodes from body centers ``(B, 3)``, rotations ``(B, 3, 3)``, lengths ``(B,)``."""
    b_cnt = centers.shape[0]
    eye3 = np.eye(3, dtype=np.float64)
    out = np.zeros((b_cnt, 4, 3), dtype=np.float64)
    for b in range(b_cnt):
        out[b, 0] = centers[b]
        # q_{b, k} = c_b + L_b * R_b[:, k-1]  (k = 1, 2, 3)
        out[b, 1:] = centers[b][None, :] + float(lengths[b]) * (eye3 @ rotations[b].T)
    return torch.as_tensor(out.reshape(b_cnt * 4, 3), dtype=torch.float32, device=device).contiguous()


def _build_cuboid_tet_np(
    cells: tuple[int, int, int],
    extents: tuple[float, float, float],
    center: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build centered cuboid tet mesh ``(verts, tets, grid_ids)`` with positive tet volumes."""
    nx, ny, nz = cells
    rest_unit, tets_np = _cuboid_tets(nx, ny, nz, 1.0)
    # _cuboid_tets produces coords in [0, nx] x [0, ny] x [0, nz]
    scale = np.array([extents[0] / nx, extents[1] / ny, extents[2] / nz], dtype=np.float64)
    verts = rest_unit.astype(np.float64) * scale[None, :]
    verts -= 0.5 * np.array(extents, dtype=np.float64)[None, :]
    verts += center.astype(np.float64)[None, :]
    grid_ids = np.arange((nx + 1) * (ny + 1) * (nz + 1), dtype=np.int64).reshape(nx + 1, ny + 1, nz + 1)
    return verts, tets_np.astype(np.int64), grid_ids


def _rot_z(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


@torch.no_grad()
def _project_hoi_dat(system: CoupledSystem, proposed: torch.Tensor, current: torch.Tensor) -> torch.Tensor:
    """Run RigidConsistentDAT on-device via GPU Warp BVH (exact float64 math, zero CPU round-trip on Pass-1)."""
    if system.rigid_dat is None:
        return proposed.detach()
    if proposed.device.type == "cuda" and system.rigid_dat.use_warp:
        x_p1, status = system.rigid_dat.project_pass1_async(proposed, current)
        need_full = bool(((status[0] | status[1] | status[2] | status[3] | status[5]) != 0).item())
        if not need_full:
            return x_p1.detach()
        return system.rigid_dat.project(proposed, current, need_min_def=False).positions.detach()
    return system.project_dat(proposed, current).positions.detach()


@torch.no_grad()
def _project_hoi_dat_batch(
    group: list[_HOIEpisode],
    sizes: list[int],
    prop_det: torch.Tensor,
    cand_det: torch.Tensor,
    lengths: torch.Tensor,
    pinned: torch.Tensor,
    ep_pos_cat: torch.Tensor,
) -> torch.Tensor:
    """Batched GPU RigidConsistentDAT projection with a single host check per unroll step."""
    if prop_det.device.type != "cuda":
        proj_slices: list[torch.Tensor] = []
        off = 0
        for ep, sz in zip(group, sizes):
            p_sl = prop_det[off : off + sz]
            c_sl = cand_det[off : off + sz]
            off += sz
            sys = ep.sample.system
            if sys.rigid_dat is not None and bool(torch.isfinite(p_sl).all()):
                x_p = _project_hoi_dat(sys, p_sl, c_sl)
            else:
                x_p = p_sl
            proj_slices.append(x_p)
        proj_det = torch.cat(proj_slices, dim=0)
        return torch.where(pinned[:, None], ep_pos_cat, proj_det)

    ep_finite = (
        segment_reduce(
            torch.isfinite(prop_det).all(dim=-1).float(),
            "min",
            lengths=lengths,
            unsafe=True,
        )
        > 0.5
    )
    proj_slices = []
    status_list: list[torch.Tensor] = []
    slice_bounds: list[tuple[int, int]] = []
    zero_status = torch.zeros(6, dtype=torch.int32, device=prop_det.device)
    off = 0
    for ep, sz in zip(group, sizes):
        p_sl = prop_det[off : off + sz]
        c_sl = cand_det[off : off + sz]
        slice_bounds.append((off, off + sz))
        off += sz
        sys = ep.sample.system
        if sys.rigid_dat is not None and sys.rigid_dat.use_warp:
            x_p1, st = sys.rigid_dat.project_pass1_async(p_sl, c_sl)
            proj_slices.append(x_p1)
            status_list.append(st)
        elif sys.rigid_dat is not None:
            proj_slices.append(sys.rigid_dat.project(p_sl, c_sl, need_min_def=False).positions.detach())
            status_list.append(zero_status)
        else:
            proj_slices.append(p_sl)
            status_list.append(zero_status)

    # Single batched host sync across all B episodes to check finite / overflow / rare 6-DOF QP reprojection.
    st_mat = torch.stack(status_list, dim=0)  # (B, 6)
    need_full_t = (st_mat[:, 0] | st_mat[:, 1] | st_mat[:, 2] | st_mat[:, 3] | st_mat[:, 5]) != 0
    flags_cpu = torch.stack((ep_finite.to(torch.int32), need_full_t.to(torch.int32)), dim=1).cpu().tolist()

    for idx_e, (is_fin, need_full) in enumerate(flags_cpu):
        a, b = slice_bounds[idx_e]
        if not is_fin:
            proj_slices[idx_e] = prop_det[a:b]
        elif need_full:
            sys = group[idx_e].sample.system
            assert sys.rigid_dat is not None
            proj_slices[idx_e] = sys.rigid_dat.project(
                prop_det[a:b], cand_det[a:b], need_min_def=False
            ).positions.detach()

    proj_det = torch.cat(proj_slices, dim=0)
    return torch.where(pinned[:, None], ep_pos_cat, proj_det)


@torch.no_grad()
def _tet_eval_cpu_torch(
    tet: HeterogeneousTetSystem,
    x: torch.Tensor,
    inertial: torch.Tensor,
    *,
    need_energy: bool,
    need_grad: bool,
    need_hess: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Pure-PyTorch CPU mirror of :meth:`HeterogeneousTetSystem.eval_all` (Warp launcher is CUDA-only)."""
    dev = x.device
    n = x.shape[0]
    w_inert = tet.vertex_mass.to(device=dev, dtype=torch.float32) / (tet.dt * tet.dt)
    mass = tet.vertex_mass.to(device=dev, dtype=torch.float32)
    diff = x - inertial

    total_e = x.new_zeros(()) if need_energy else None
    grad = x.new_zeros((n, 3)) if need_grad else None
    hess6 = x.new_zeros((n, 6)) if need_hess else None

    if total_e is not None:
        total_e = total_e + 0.5 * (w_inert[:, None] * diff.square()).sum() + (mass * float(tet.gravity) * x[:, 1]).sum()
    if grad is not None:
        grad.add_(w_inert[:, None] * diff)
        grad[:, 1].add_(mass * float(tet.gravity))
    if hess6 is not None:
        hess6[:, 0].add_(w_inert)
        hess6[:, 1].add_(w_inert)
        hess6[:, 2].add_(w_inert)

    tets = tet.tets.to(device=dev, dtype=torch.int64)
    dm = tet.dm_inv.to(device=dev, dtype=torch.float32)
    vol = tet.volume.to(device=dev, dtype=torch.float32)
    mu = tet.tet_mu.to(device=dev, dtype=torch.float32)
    lam = tet.tet_lam.to(device=dev, dtype=torch.float32)
    i, j, k, l = tets[:, 0], tets[:, 1], tets[:, 2], tets[:, 3]
    ds = torch.stack((x[j] - x[i], x[k] - x[i], x[l] - x[i]), dim=-1)  # (T, 3, 3)
    f = torch.bmm(ds, dm)
    f0, f1, f2 = f[:, :, 0], f[:, :, 1], f[:, :, 2]
    c0 = torch.linalg.cross(f1, f2, dim=-1)
    c1 = torch.linalg.cross(f2, f0, dim=-1)
    c2 = torch.linalg.cross(f0, f1, dim=-1)
    det_f = (f0 * c0).sum(dim=-1)
    alpha = 1.0 + mu / lam

    if total_e is not None:
        stretch = det_f - alpha
        inv_c = (f * f).sum(dim=(-2, -1))
        total_e = total_e + (vol * (0.5 * mu * (inv_c - 3.0) + 0.5 * lam * stretch.square() - 0.5 * mu * mu / lam)).sum()

    if grad is not None:
        cof = torch.stack((c0, c1, c2), dim=-1)
        pressure = (lam * (det_f - alpha)).reshape(-1, 1, 1)
        stress = mu.reshape(-1, 1, 1) * f + pressure * cof
        h_f = vol.reshape(-1, 1, 1) * torch.bmm(stress, dm.transpose(-1, -2))
        gj, gk, gl = h_f[:, :, 0], h_f[:, :, 1], h_f[:, :, 2]
        gi = -(gj + gk + gl)
        grad.index_add_(0, i, gi)
        grad.index_add_(0, j, gj)
        grad.index_add_(0, k, gk)
        grad.index_add_(0, l, gl)

    if hess6 is not None:
        cof = torch.stack((c0, c1, c2), dim=-1)
        w1, w2, w3 = dm[:, 0, :], dm[:, 1, :], dm[:, 2, :]
        w0 = -(w1 + w2 + w3)
        for idx_v, w_v in ((i, w0), (j, w1), (k, w2), (l, w3)):
            n_v = torch.bmm(cof, w_v.unsqueeze(-1)).squeeze(-1)
            h_v = outer_sym6(n_v, vol * lam, vol * mu * (w_v * w_v).sum(dim=-1))
            hess6.index_add_(0, idx_v, h_v)

    return total_e, grad, hess6


@torch.no_grad()
def _cloth_eval_cpu_torch(
    cloth_model: Model,
    x: torch.Tensor,
    inertial: torch.Tensor,
    ground_y: float | None,
    ground_k: float,
    *,
    need_energy: bool,
    need_grad: bool,
    need_hess: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Pure-PyTorch CPU mirror of Warp cloth energy, gradient, and SPD 3x3 block Hessian."""
    dev = x.device
    n = x.shape[0]
    total_e: torch.Tensor | None = None
    grad: torch.Tensor | None = None
    hess6: torch.Tensor | None = None

    if need_energy or need_grad:
        with torch.enable_grad():
            x64 = x.detach().to(device=dev, dtype=torch.float64).requires_grad_(need_grad)
            inert64 = inertial.detach().to(device=dev, dtype=torch.float64)
            e64 = _cloth_energy_f64(cloth_model, x64, inert64, ground_y, ground_k)
            if need_energy:
                total_e = e64.detach().to(dtype=torch.float32)
            if need_grad:
                (g64,) = torch.autograd.grad(e64, x64)
                grad = g64.detach().to(dtype=torch.float32)

    if need_hess:
        hess6 = x.new_zeros((n, 6))
        dt = float(cloth_model.config.dt)
        w_inert = cloth_model.vertex_mass.to(device=dev, dtype=torch.float32) / (dt * dt)
        hess6[:, 0].add_(w_inert)
        hess6[:, 1].add_(w_inert)
        hess6[:, 2].add_(w_inert)

        faces = cloth_model.faces.to(device=dev, dtype=torch.int64)
        if faces.numel() > 0:
            dm = cloth_model.dm_inverse.to(device=dev, dtype=torch.float32)
            area = cloth_model.face_area.to(device=dev, dtype=torch.float32)
            mu = float(cloth_model.material.tri_ke)
            bulk = float(cloth_model.material.tri_ka + cloth_model.material.tri_ke)
            i0, i1, i2 = faces[:, 0], faces[:, 1], faces[:, 2]
            a = x[i1] - x[i0]
            b = x[i2] - x[i0]
            f0 = a * dm[:, 0, 0:1] + b * dm[:, 1, 0:1]
            f1 = a * dm[:, 0, 1:2] + b * dm[:, 1, 1:2]
            c = torch.linalg.cross(f0, f1, dim=-1)
            ratio = torch.sqrt((c * c).sum(dim=-1).clamp_min(1e-20)).clamp_min(1e-6)
            u0 = torch.linalg.cross(f1, c, dim=-1)
            u1 = torch.linalg.cross(c, f0, dim=-1)
            w1 = dm[:, 0, :]
            w2 = dm[:, 1, :]
            w0 = -(w1 + w2)
            for idx_v, w_v in ((i0, w0), (i1, w1), (i2, w2)):
                jn = w_v[:, 0:1] * u0 + w_v[:, 1:2] * u1
                n_v = jn / ratio[:, None]
                h_v = outer_sym6(n_v, area * bulk, area * mu * (w_v * w_v).sum(dim=-1))
                hess6.index_add_(0, idx_v, h_v)

        hinges = cloth_model.bending_indices.to(device=dev, dtype=torch.int64)
        if hinges.numel() > 0:
            weight = cloth_model.bending_weight.to(device=dev, dtype=torch.float32)
            h0_i, h1_i, h2_i, h3_i = hinges[:, 0], hinges[:, 1], hinges[:, 2], hinges[:, 3]
            p0, p1, p2, p3 = x[h0_i], x[h1_i], x[h2_i], x[h3_i]
            a, b, c, d = p2 - p0, p3 - p0, p3 - p1, p2 - p1
            first = torch.linalg.cross(a, b, dim=-1)
            second = torch.linalg.cross(c, d, dim=-1)
            edge = p3 - p2
            al = first.norm(dim=-1)
            bl = second.norm(dim=-1)
            el = edge.norm(dim=-1)
            valid = (al >= 1e-6) & (bl >= 1e-6) & (el >= 1e-6)
            al_s = al.clamp_min(1e-6)
            bl_s = bl.clamp_min(1e-6)
            el_s = el.clamp_min(1e-6)
            n1 = first / al_s[:, None]
            n2 = second / bl_s[:, None]
            tang = edge / el_s[:, None]
            cr = torch.linalg.cross(n1, n2, dim=-1)
            cos_t = (n1 * n2).sum(dim=-1)
            sin_t = (tang * cr).sum(dim=-1)
            inv = 1.0 / (cos_t * cos_t + sin_t * sin_t).clamp_min(1e-12)
            dc = -sin_t * inv
            ds = cos_t * inv

            def _norm_deriv(unit: torch.Tensor, length: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
                proj = vec - (vec * unit).sum(dim=-1, keepdim=True) * unit
                return proj / length[:, None]

            g1 = _norm_deriv(n1, al_s, dc[:, None] * n2 + ds[:, None] * torch.linalg.cross(n2, tang, dim=-1))
            g2 = _norm_deriv(n2, bl_s, dc[:, None] * n1 + ds[:, None] * torch.linalg.cross(tang, n1, dim=-1))
            ge = _norm_deriv(tang, el_s, ds[:, None] * cr)
            ga = torch.linalg.cross(b, g1, dim=-1)
            gb = torch.linalg.cross(g1, a, dim=-1)
            gc = torch.linalg.cross(d, g2, dim=-1)
            gd = torch.linalg.cross(g2, c, dim=-1)
            w_eff = torch.where(valid, weight, torch.zeros_like(weight))
            zeros_iso = torch.zeros_like(w_eff)
            for idx_v, hv in (
                (h0_i, -ga - gb),
                (h1_i, -gc - gd),
                (h2_i, ga + gd - ge),
                (h3_i, gb + gc + ge),
            ):
                hess6.index_add_(0, idx_v, outer_sym6(hv, w_eff, zeros_iso))

        if ground_y is not None and ground_k > 0.0:
            gap = x[:, 1] - float(ground_y)
            pen = (0.002 - gap).clamp_min(0.0)
            hess6[:, 1].add_(2.0 * float(ground_k) * pen)

    return total_e, grad, hess6


@torch.no_grad()
def eval_hoi_system(
    system: CoupledSystem,
    x: torch.Tensor,
    inertial: torch.Tensor,
    current: torch.Tensor,
    *,
    need_energy: bool = True,
    need_grad: bool = True,
    need_hess: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Evaluate a HOI ``CoupledSystem`` on CUDA (canonical Warp/Triton) or CPU (pure PyTorch Tet/Cloth fallback)."""
    if system.device.type == "cuda" or (system.tet is None and system.cloth_model is None):
        return system.eval_all(
            x, inertial, current,
            need_energy=need_energy, need_grad=need_grad, need_hess=need_hess,
        )
    x = x.detach().to(device=system.device, dtype=torch.float32)
    inertial = inertial.detach().to(device=system.device, dtype=torch.float32)
    current = current.detach().to(device=system.device, dtype=torch.float32)

    total_e = x.new_zeros(()) if need_energy else None
    grad = x.new_zeros((system.num_nodes, 3)) if need_grad else None
    hess6 = x.new_zeros((system.num_nodes, 6)) if need_hess else None

    if system.abd is not None:
        sl = system.slices["abd"].sl
        res = system.abd.energy_grad_hess(
            x[sl].double(), inertial[sl].double(), need_grad=need_grad, need_hess=need_hess, spd_eps=1e-6
        )
        if total_e is not None:
            total_e = total_e + res.energy.to(torch.float32)
        if grad is not None:
            grad[sl] = res.grad.to(torch.float32)
        if hess6 is not None and res.hess6 is not None:
            hess6[sl] = res.hess6.to(torch.float32)

    if system.tet is not None:
        sl_t = system.slices["tet"].sl
        e_t, g_t, h_t = _tet_eval_cpu_torch(
            system.tet, x[sl_t], inertial[sl_t],
            need_energy=need_energy, need_grad=need_grad, need_hess=need_hess,
        )
        if total_e is not None and e_t is not None:
            total_e = total_e + e_t
        if grad is not None and g_t is not None:
            grad[sl_t] = g_t
        if hess6 is not None and h_t is not None:
            hess6[sl_t] = h_t

    if system.cloth_model is not None:
        sl_c = system.slices["cloth"].sl
        e_c, g_c, h_c = _cloth_eval_cpu_torch(
            system.cloth_model,
            x[sl_c],
            inertial[sl_c],
            system.cloth_ground_y,
            system.cloth_ground_k,
            need_energy=need_energy,
            need_grad=need_grad,
            need_hess=need_hess,
        )
        if total_e is not None and e_c is not None:
            total_e = total_e + e_c
        if grad is not None and g_c is not None:
            grad[sl_c] = g_c
        if hess6 is not None and h_c is not None:
            hess6[sl_c] = h_c

    for b_nodes, w_a, v_idx, stiff in system._bv_prepared:
        q_sel = x[b_nodes]
        p_a = (w_a.unsqueeze(-1) * q_sel).sum(dim=1)
        diff = p_a - x[v_idx]
        if total_e is not None:
            total_e = total_e + 0.5 * (stiff * diff.square().sum(dim=-1)).sum()
        if grad is not None:
            f = stiff.unsqueeze(-1) * diff
            g_body = (w_a.unsqueeze(-1) * f.unsqueeze(1)).reshape(-1, 3)
            grad.index_add_(0, b_nodes.reshape(-1), g_body)
            grad.index_add_(0, v_idx, -f)
    if hess6 is not None and system._bv_hess_idx is not None and system._bv_hess_diag is not None:
        hess6[system._bv_hess_idx, :3] = hess6[system._bv_hess_idx, :3] + system._bv_hess_diag

    if (
        system.surface_ipc_engine is not None
        and system.surface_ipc_config is not None
        and system.surface_ipc_config.stiffness > 0.0
    ):
        ct = system.surface_ipc_engine.eval_all(
            x, current, need_grad=need_grad, need_hess=need_hess, project_spd=True,
        )
        if total_e is not None:
            total_e = total_e + ct.energy.to(torch.float32)
        if grad is not None and ct.grad is not None:
            grad.add_(ct.grad.to(torch.float32))
        if hess6 is not None and ct.hess6 is not None:
            hess6.add_(ct.hess6.to(torch.float32))
        system.last_abd_contact_hess12 = None if ct.abd_hess12 is None else ct.abd_hess12.to(torch.float32)
        system.last_contact_edges = ct.active_edges

    if hess6 is not None:
        trace = hess6[:, 0] + hess6[:, 1] + hess6[:, 2]
        shift = (trace * 1e-6).clamp_min(1e-6)
        hess6[:, 0] += shift
        hess6[:, 1] += shift
        hess6[:, 2] += shift

    return total_e, grad, hess6


@dataclass(frozen=True)
class HOISampleMeta:
    """Structured metadata for auditing distribution coverage and zero guard-set leakage."""

    seed_domain: str
    derived_seed: int
    regime: str
    num_links: int
    num_abd_bodies: int
    has_tet: bool
    joint_types: tuple[str, ...]
    num_limits: int
    num_servos: int
    mu: float
    mu_band: str
    d_hat: float
    ipc_stiffness: float
    dt: float
    gravity: float
    kp_values: tuple[float, ...]
    kd_values: tuple[float, ...]
    tau_max_values: tuple[float, ...]
    tet_youngs_modulus: float | None
    tet_poisson_ratio: float | None
    tet_cells: tuple[int, int, int] | None
    body_extents: tuple[tuple[float, float, float], ...]
    rot_so3: np.ndarray
    has_cloth: bool = False
    cloth_layers: int = 0
    cloth_lattice: tuple[int, int] | None = None
    num_fingers: int = 0


@dataclass
class HOISample:
    """Single procedural HOI coupled system with live servo target schedule and metadata."""

    system: CoupledSystem
    servos_f32: tuple[JointPDServo, ...]
    servos_f64: tuple[JointPDServo, ...]
    limits_f32: tuple[JointLimit, ...]
    target_schedule: Callable[[float], list[tuple[float, float]]]
    meta: HOISampleMeta
    dat_query_radius: float

    def update_targets(self, t: float) -> None:
        """Advance all live PD servo targets (both float32 and float64 mirrors) to time ``t``."""
        targets = self.target_schedule(float(t))
        for srv, (tgt, tvel) in zip(self.servos_f32, targets):
            srv.set_target(tgt, target_vel=tvel)
        for srv64, (tgt, tvel) in zip(self.servos_f64, targets):
            srv64.set_target(tgt, target_vel=tvel)

    def step_servo_prev(self, x_unified: torch.Tensor) -> None:
        """Record current joint coordinates as ``prev_coord`` for implicit velocity damping."""
        if self.system.abd is None or "abd" not in self.system.slices:
            return
        abd_sl = self.system.slices["abd"].sl
        q_abd = x_unified[abd_sl]
        lengths_f32 = self.system.abd.lengths
        for srv in self.servos_f32:
            srv.step_prev(q_abd, lengths_f32)
        if self.system._abd_f64 is not None:
            q_abd64 = q_abd.detach().double()
            lengths_f64 = self.system._abd_f64.lengths
            for srv64 in self.servos_f64:
                srv64.step_prev(q_abd64, lengths_f64)


class HOICurriculumSampler:
    """Deterministic, zero-leakage procedural HOI curriculum generator.

    Produces randomized ``CoupledSystem`` instances with unified two-way :math:`C^2` surface IPC,
    smooth Coulomb friction :math:`\\mu \\in [0.05, 0.80]`, rigid-consistent anti-lock DAT,
    articulated 2-4 link ABD mechanisms (``RevoluteJoint`` / ``PrismaticJoint`` / ``FixedJoint``),
    unilateral :math:`C^2` ``JointLimit``, implicit Huber ``JointPDServo``, and randomized
    Neo-Hookean Tet deformable pads/payloads, all transformed by uniform random ``SO(3)`` rotations.
    """

    def __init__(
        self,
        *,
        seed: int = 0,
        device: torch.device | str = "cpu",
        dat_gamma: float = 0.85,
        enable_rigid_dat: bool = True,
        regimes: tuple[str, ...] = HOI_REGIMES,
        regime_probs: tuple[float, ...] | None = None,
    ) -> None:
        if not regimes or any(r not in HOI_REGIMES for r in regimes):
            raise ValueError(f"Invalid regimes {regimes!r}; expected subset of {HOI_REGIMES}")
        self.seed = int(seed)
        self.device = torch.device(device)
        self.dat_gamma = float(dat_gamma)
        self.enable_rigid_dat = bool(enable_rigid_dat)
        self.regimes = tuple(regimes)
        if regime_probs is None:
            if self.regimes == HOI_REGIMES:
                self.regime_probs = HOI_REGIME_PROBS
            else:
                p = 1.0 / len(self.regimes)
                self.regime_probs = tuple(p for _ in self.regimes)
        else:
            if len(regime_probs) != len(self.regimes):
                raise ValueError("regime_probs length must match regimes length")
            s = sum(regime_probs)
            self.regime_probs = tuple(float(v) / s for v in regime_probs)

    def sample(
        self,
        index: int,
        *,
        regime_override: str | None = None,
        rotation_override: np.ndarray | None = None,
        gravity_override: float | None = None,
        mu_override: float | None = None,
    ) -> HOISample:
        """Build procedural HOI sample ``index`` (pure function of ``(seed, index)`` and overrides)."""
        derived = _derive_sample_seed(self.seed, index)
        rng = np.random.default_rng(derived)

        if regime_override is not None:
            if regime_override not in HOI_REGIMES:
                raise ValueError(f"Unknown HOI regime {regime_override!r}")
            regime = regime_override
        else:
            # Cycle across all regimes for small deterministic sweeps when index < len(regimes),
            # then sample according to regime_probs.
            if index < len(self.regimes):
                regime = self.regimes[index]
            else:
                regime = str(rng.choice(self.regimes, p=self.regime_probs))

        q_rot = _random_so3_np(rng) if rotation_override is None else np.asarray(rotation_override, dtype=np.float64)
        dt = float(HOI_DT_CHOICES[int(rng.integers(0, len(HOI_DT_CHOICES)))])
        d_hat = float(rng.uniform(0.0014, 0.0024))
        ipc_k = _log_uniform(rng, 2.0e3, 3.0e4)
        if mu_override is None:
            mu, mu_band = _sample_bimodal_friction(rng)
        else:
            mu = float(mu_override)
            mu_band = "low_slip" if mu < 0.16 else ("mid_transition" if mu < 0.36 else "high_grasp")
        gravity = float(rng.uniform(2.0, 9.81)) if gravity_override is None else float(gravity_override)

        if regime == "compliant_prismatic_grasp_slip":
            return self._build_prismatic_grasp_slip(rng, derived, q_rot, dt, d_hat, ipc_k, mu, mu_band, gravity)
        if regime == "soft_pad_gripper_manip":
            return self._build_soft_pad_gripper(rng, derived, q_rot, dt, d_hat, ipc_k, mu, mu_band, gravity)
        if regime == "articulated_chain_limit_impact":
            return self._build_articulated_chain_impact(rng, derived, q_rot, dt, d_hat, ipc_k, mu, mu_band, gravity)
        if regime == "compliant_channel_insert":
            return self._build_compliant_channel_insert(rng, derived, q_rot, dt, d_hat, ipc_k, mu, mu_band, gravity)
        if regime == "multi_finger_articulated_manip":
            return self._build_multi_finger_articulated_manip(rng, derived, q_rot, dt, d_hat, ipc_k, mu, mu_band, gravity)
        return self._build_soft_finger_cloth_pinch_release(rng, derived, q_rot, dt, d_hat, ipc_k, mu, mu_band, gravity)

    # ------------------------------------------------------------------
    # Regime 1: Articulated 3-4 link gripper + free eccentric rigid block
    # ------------------------------------------------------------------
    def _build_prismatic_grasp_slip(
        self,
        rng: np.random.Generator,
        derived_seed: int,
        q_rot: np.ndarray,
        dt: float,
        d_hat: float,
        ipc_k: float,
        mu: float,
        mu_band: str,
        gravity: float,
    ) -> HOISample:
        dev = self.device
        clr = float(rng.uniform(2.6, 4.2)) * d_hat
        use_wrist_link = bool(rng.random() < 0.5)
        use_revolute_jaws = bool(rng.random() < 0.30)

        # Free eccentric ABD block (Body 3)
        ebx = float(rng.uniform(0.028, 0.056))
        eby = float(rng.uniform(0.030, 0.060))
        ebz = float(rng.uniform(0.026, 0.052))
        ecc_y = float(rng.uniform(-0.20, 0.20)) * eby
        ecc_z = float(rng.uniform(-0.16, 0.16)) * ebz

        # Opposing jaws (Bodies 1, 2)
        ejx = float(rng.uniform(0.013, 0.022))
        ejy = float(rng.uniform(0.026, 0.046))
        ejz = float(rng.uniform(0.018, 0.034))
        x_jaw = 0.5 * ebx + clr + 0.5 * ejx

        # Palm carrier (Body 0) strictly above block and jaws
        epy = float(rng.uniform(0.014, 0.022))
        epx = 2.0 * (x_jaw + 0.5 * ejx) + 0.008
        epz = max(ejz, ebz) * float(rng.uniform(0.85, 1.15))
        y_palm_bot = max(0.5 * eby, abs(ecc_y) + 0.5 * ejy) + clr
        y_palm = y_palm_bot + 0.5 * epy

        centers_loc = [
            np.array([0.0, y_palm, 0.0]),         # 0: palm carrier
            np.array([-x_jaw, ecc_y, ecc_z]),     # 1: left jaw
            np.array([+x_jaw, -ecc_y, -ecc_z]),   # 2: right jaw
            np.array([0.0, 0.0, 0.0]),            # 3: free rigid block
        ]
        extents_list = [
            (epx, epy, epz),
            (ejx, ejy, ejz),
            (ejx, ejy, ejz),
            (ebx, eby, ebz),
        ]
        masses_list = [
            _log_uniform(rng, 0.25, 1.2),
            _log_uniform(rng, 0.08, 0.35),
            _log_uniform(rng, 0.08, 0.35),
            _log_uniform(rng, 0.06, 0.45),
        ]
        if use_wrist_link:
            # Body 4: pinned wrist flange strictly above palm
            ewx = float(rng.uniform(0.024, 0.044))
            ewy = float(rng.uniform(0.014, 0.022))
            ewz = float(rng.uniform(0.022, 0.036))
            y_wrist = y_palm + 0.5 * epy + clr + 0.5 * ewy
            centers_loc.append(np.array([0.0, y_wrist, 0.0]))
            extents_list.append((ewx, ewy, ewz))
            masses_list.append(1.0)
            num_links = 4
        else:
            num_links = 3

        n_bodies = len(centers_loc)
        centers_arr = np.asarray(centers_loc, dtype=np.float64)
        extents_arr = np.asarray(extents_list, dtype=np.float64)
        lengths_arr = np.maximum(0.5 * extents_arr.max(axis=1), 0.015)

        centers_w = centers_arr @ q_rot.T
        rots_w = np.broadcast_to(q_rot[None, :, :], (n_bodies, 3, 3)).copy()
        q0 = _abd_nodes_from_poses(centers_w, rots_w, lengths_arr, dev)

        pinned = torch.zeros(n_bodies * 4, dtype=torch.bool, device=dev)
        if use_wrist_link:
            pinned[16:20] = True  # pin wrist flange (Body 4)

        k_joint = _log_uniform(rng, 2.0e4, 2.0e5)
        k_lim = _log_uniform(rng, 1.5e4, 1.0e5)
        joints: list = []
        joint_types: list[str] = []
        kp_vals: list[float] = []
        kd_vals: list[float] = []
        tau_vals: list[float] = []

        # Lift prismatic joint for palm (Body 0 -> Body 4 or world)
        lift_lo = -float(rng.uniform(0.008, 0.020))
        lift_hi = float(rng.uniform(0.045, 0.095))
        if use_wrist_link:
            j_lift = PrismaticJoint(
                body_a=[0],
                local_a=[[0.0, 0.5 * epy + 0.5 * clr, 0.0]],
                axis_a=[[0.0, 1.0, 0.0]],
                stiffness=k_joint,
                stiffness_rot=k_joint,
                body_b=[4],
                local_b=[[0.0, -(0.5 * extents_list[4][1] + 0.5 * clr), 0.0]],
                axis_b=[[0.0, 1.0, 0.0]],
                dtype=torch.float32,
                device=dev,
            )
        else:
            w_anchor = (centers_loc[0] @ q_rot.T).astype(np.float32)
            w_axis = (np.array([0.0, 1.0, 0.0]) @ q_rot.T).astype(np.float32)
            w_ref = (np.array([1.0, 0.0, 0.0]) @ q_rot.T).astype(np.float32)
            j_lift = PrismaticJoint(
                body_a=[0],
                local_a=[[0.0, 0.0, 0.0]],
                axis_a=[[0.0, 1.0, 0.0]],
                ref_a=[[1.0, 0.0, 0.0]],
                stiffness=k_joint,
                stiffness_rot=k_joint,
                world_b=w_anchor[None, :],
                world_axis_b=w_axis[None, :],
                world_ref_b=w_ref[None, :],
                dtype=torch.float32,
                device=dev,
            )
        lim_lift = JointLimit.for_prismatic(j_lift, lower=lift_lo, upper=lift_hi, stiffness=k_lim, barrier="cubic")
        kp_lift = _log_uniform(rng, 1.5e2, 2.5e3)
        kd_lift = _log_uniform(rng, 2.0, 35.0)
        tau_lift = _log_uniform(rng, 6.0, 35.0)
        srv_lift = JointPDServo.for_prismatic(
            j_lift, target=0.0, kp=kp_lift, kd=kd_lift, prev_stroke=0.0, dt=dt, tau_max=tau_lift,
        )
        joints.extend([j_lift, lim_lift, srv_lift])
        joint_types.append("PrismaticJoint")
        kp_vals.append(kp_lift)
        kd_vals.append(kd_lift)
        tau_vals.append(tau_lift)

        # Two jaws (Body 1 & Body 2) attached to Palm (Body 0)
        close_stroke_target = clr + float(rng.uniform(0.002, 0.008))
        close_angle_target = float(rng.uniform(0.14, 0.34))
        for j_idx, sign in ((1, +1.0), (2, -1.0)):
            ey_j = ecc_y if j_idx == 1 else -ecc_y
            ez_j = ecc_z if j_idx == 1 else -ecc_z
            if use_revolute_jaws:
                pivot_x = -sign * x_jaw
                pivot_y = y_palm - 0.5 * epy - 0.5 * clr
                j_jaw = RevoluteJoint(
                    body_a=[j_idx],
                    local_a=[[0.0, pivot_y - ey_j, -ez_j]],
                    axis_a=[[0.0, 0.0, 1.0]],
                    stiffness=k_joint,
                    stiffness_axis=k_joint,
                    body_b=[0],
                    local_b=[[pivot_x, -(0.5 * epy + 0.5 * clr), 0.0]],
                    axis_b=[[0.0, 0.0, 1.0]],
                    dtype=torch.float32,
                    device=dev,
                )
                lo_a = -float(rng.uniform(0.25, 0.55))
                hi_a = float(rng.uniform(0.25, 0.55))
                lim_j = JointLimit.for_revolute(j_jaw, lower=lo_a, upper=hi_a, stiffness=k_lim, barrier="cubic")
                kp_j = _log_uniform(rng, 8.0, 90.0)
                kd_j = _log_uniform(rng, 0.2, 4.0)
                tau_j = _log_uniform(rng, 0.6, 5.0)
                srv_j = JointPDServo.for_revolute(
                    j_jaw, target=0.0, kp=kp_j, kd=kd_j, prev_angle=0.0, dt=dt, tau_max=tau_j,
                )
                joint_types.append("RevoluteJoint")
            else:
                j_jaw = PrismaticJoint(
                    body_a=[j_idx],
                    local_a=[[0.0, 0.0, 0.0]],
                    axis_a=[[sign, 0.0, 0.0]],
                    stiffness=k_joint,
                    stiffness_rot=k_joint,
                    body_b=[0],
                    local_b=[[-sign * x_jaw, ey_j - y_palm, ez_j]],
                    axis_b=[[sign, 0.0, 0.0]],
                    dtype=torch.float32,
                    device=dev,
                )
                lo_s = -float(rng.uniform(0.010, 0.025))
                hi_s = float(rng.uniform(0.015, 0.045))
                lim_j = JointLimit.for_prismatic(j_jaw, lower=lo_s, upper=hi_s, stiffness=k_lim, barrier="cubic")
                kp_j = _log_uniform(rng, 1.2e2, 2.0e3)
                kd_j = _log_uniform(rng, 1.5, 25.0)
                tau_j = _log_uniform(rng, 2.0, 18.0)
                srv_j = JointPDServo.for_prismatic(
                    j_jaw, target=0.0, kp=kp_j, kd=kd_j, prev_stroke=0.0, dt=dt, tau_max=tau_j,
                )
                joint_types.append("PrismaticJoint")
            joints.extend([j_jaw, lim_j, srv_j])
            kp_vals.append(kp_j)
            kd_vals.append(kd_j)
            tau_vals.append(tau_j)

        kappa = torch.full((n_bodies,), _log_uniform(rng, 5.0e5, 8.0e6), dtype=torch.float32, device=dev)
        abd = ABDSystem(
            lengths=torch.as_tensor(lengths_arr, dtype=torch.float32, device=dev),
            masses=torch.as_tensor(masses_list, dtype=torch.float32, device=dev),
            extents=torch.as_tensor(extents_arr, dtype=torch.float32, device=dev),
            kappa=kappa,
            dt=dt,
            gravity=gravity,
            joints=joints,
            pinned=pinned,
            dtype=torch.float32,
            device=dev,
        )
        surf_ipc = SurfaceIPCConfig(
            d_hat=d_hat,
            stiffness=ipc_k,
            barrier_eps=1e-2,
            friction=mu,
            friction_eps=1e-3,
            area_weighted=True,
            use_ee_mollifier=True,
            self_contact=False,
        )
        dat_q_rad = max(0.006, 3.5 * d_hat)
        system = CoupledSystem(
            name=f"train_hoi_grasp_{derived_seed % 10_000_000}",
            dt=dt,
            device=dev,
            abd=abd,
            abd_x0=q0,
            surface_ipc=surf_ipc,
            abd_surface=ABDSurfaceMesh.from_boxes(abd.extents, subdivisions=1, dtype=torch.float64, device=dev),
            enable_rigid_dat=self.enable_rigid_dat,
            dat_query_radius=dat_q_rad,
            dat_gamma=self.dat_gamma,
            combination="hoi_abd_grasp",
        )
        self._assert_zero_init_penetration(system, "compliant_prismatic_grasp_slip")

        t_close = float(rng.uniform(0.18, 0.35))
        t_lift = float(rng.uniform(0.45, 0.85))
        lift_goal = float(rng.uniform(0.025, 0.065))

        def target_schedule(t: float) -> list[tuple[float, float]]:
            s_c = min(1.0, max(0.0, t / max(t_close, 1e-4)))
            s_c = s_c * s_c * (3.0 - 2.0 * s_c)
            s_l = min(1.0, max(0.0, (t - 0.65 * t_close) / max(t_lift, 1e-4)))
            s_l = s_l * s_l * (3.0 - 2.0 * s_l)
            lift_t = s_l * lift_goal
            if use_revolute_jaws:
                # Left jaw closes with +angle around z, right jaw closes with -angle around z
                j1_t = +s_c * close_angle_target
                j2_t = -s_c * close_angle_target
            else:
                j1_t = s_c * close_stroke_target
                j2_t = s_c * close_stroke_target
            return [(lift_t, 0.0), (j1_t, 0.0), (j2_t, 0.0)]

        return self._finalize_sample(
            system=system,
            target_schedule=target_schedule,
            derived_seed=derived_seed,
            regime="compliant_prismatic_grasp_slip",
            num_links=num_links,
            joint_types=tuple(joint_types),
            mu=mu,
            mu_band=mu_band,
            d_hat=d_hat,
            ipc_k=ipc_k,
            dt=dt,
            gravity=gravity,
            kp_vals=tuple(kp_vals),
            kd_vals=tuple(kd_vals),
            tau_vals=tuple(tau_vals),
            tet_e=None,
            tet_nu=None,
            tet_cells=None,
            body_extents=tuple(extents_list),
            q_rot=q_rot,
            dat_query_radius=dat_q_rad,
        )

    # ------------------------------------------------------------------
    # Regime 2: Soft Neo-Hookean Tet pads on ABD fingers + free ABD object
    # ------------------------------------------------------------------
    def _build_soft_pad_gripper(
        self,
        rng: np.random.Generator,
        derived_seed: int,
        q_rot: np.ndarray,
        dt: float,
        d_hat: float,
        ipc_k: float,
        mu: float,
        mu_band: str,
        gravity: float,
    ) -> HOISample:
        dev = self.device
        clr = float(rng.uniform(2.6, 4.0)) * d_hat
        mount_gap = float(rng.uniform(2.0, 2.8)) * d_hat

        # Free dynamic ABD rigid object (Body 3)
        ebx = float(rng.uniform(0.026, 0.050))
        eby = float(rng.uniform(0.028, 0.054))
        ebz = float(rng.uniform(0.024, 0.048))
        ecc_y = float(rng.uniform(-0.15, 0.15)) * eby
        ecc_z = float(rng.uniform(-0.15, 0.15)) * ebz

        # Randomized Neo-Hookean Tet pads (left & right)
        pad_cells = _HOI_PAD_TET_CELLS[int(rng.integers(0, len(_HOI_PAD_TET_CELLS)))]
        pad_tx = float(rng.uniform(0.010, 0.018))
        pad_hy = float(rng.uniform(0.024, 0.042))
        pad_dz = float(rng.uniform(0.020, 0.036))

        pad_cx = 0.5 * ebx + clr + 0.5 * pad_tx
        c_pad_l = np.array([-pad_cx, ecc_y, ecc_z], dtype=np.float64)
        c_pad_r = np.array([+pad_cx, -ecc_y, -ecc_z], dtype=np.float64)

        v_l, t_l, ids_l = _build_cuboid_tet_np(pad_cells, (pad_tx, pad_hy, pad_dz), c_pad_l)
        v_r, t_r, ids_r = _build_cuboid_tet_np(pad_cells, (pad_tx, pad_hy, pad_dz), c_pad_r)
        nv_pad = v_l.shape[0]
        v_tet_loc = np.concatenate((v_l, v_r), axis=0)
        t_tet_np = np.concatenate((t_l, t_r + nv_pad), axis=0)
        v_tet_w = torch.as_tensor(v_tet_loc @ q_rot.T, dtype=torch.float32, device=dev).contiguous()
        t_tet = torch.as_tensor(t_tet_np, dtype=torch.int64, device=dev).contiguous()

        youngs = _log_uniform(rng, 2.5e3, 8.0e4)
        poisson = float(rng.uniform(0.30, 0.485))
        mu_base = youngs / (2.0 * (1.0 + poisson))
        lam_base = youngs * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson)) + mu_base
        hetero = _log_uniform(rng, 1.0, 4.0)
        exps = rng.uniform(-0.5, 0.5, size=t_tet.shape[0])
        scales = torch.as_tensor(hetero ** exps, dtype=torch.float32, device=dev)
        tet_mu = (mu_base * scales).contiguous()
        tet_lam = (lam_base * scales).contiguous()
        tet_density = torch.full(
            (t_tet.shape[0],), _log_uniform(rng, 400.0, 1400.0), dtype=torch.float32, device=dev,
        )
        tet_sys = HeterogeneousTetSystem(
            rest=v_tet_w,
            tets=t_tet,
            tet_mu=tet_mu,
            tet_lam=tet_lam,
            tet_density=tet_density,
            pinned=torch.zeros(v_tet_w.shape[0], dtype=torch.bool, device=dev),
            dt=dt,
            gravity=gravity,
            has_ground=False,
        )

        # ABD finger backing plates (Bodies 1, 2) separated by mount_gap from Tet back faces
        efx = float(rng.uniform(0.012, 0.020))
        efy = pad_hy * float(rng.uniform(0.95, 1.12))
        efz = pad_dz * float(rng.uniform(0.95, 1.12))
        x_finger = pad_cx + 0.5 * pad_tx + mount_gap + 0.5 * efx

        # Palm carrier (Body 0, pinned) strictly above block, pads, and fingers
        epy = float(rng.uniform(0.014, 0.022))
        epx = 2.0 * (x_finger + 0.5 * efx) + 0.006
        epz = max(efz, ebz) * float(rng.uniform(0.90, 1.15))
        y_palm_bot = max(0.5 * eby, abs(ecc_y) + 0.5 * max(efy, pad_hy)) + clr
        y_palm = y_palm_bot + 0.5 * epy

        centers_loc = np.array(
            [
                [0.0, y_palm, 0.0],            # 0: palm (pinned)
                [-x_finger, ecc_y, ecc_z],     # 1: left finger backing
                [+x_finger, -ecc_y, -ecc_z],   # 2: right finger backing
                [0.0, 0.0, 0.0],               # 3: free ABD object
            ],
            dtype=np.float64,
        )
        extents_list = [
            (epx, epy, epz),
            (efx, efy, efz),
            (efx, efy, efz),
            (ebx, eby, ebz),
        ]
        extents_arr = np.asarray(extents_list, dtype=np.float64)
        lengths_arr = np.maximum(0.5 * extents_arr.max(axis=1), 0.015)
        masses_arr = np.array(
            [
                1.0,
                _log_uniform(rng, 0.08, 0.30),
                _log_uniform(rng, 0.08, 0.30),
                _log_uniform(rng, 0.05, 0.35),
            ],
            dtype=np.float64,
        )

        centers_w = centers_loc @ q_rot.T
        rots_w = np.broadcast_to(q_rot[None, :, :], (4, 3, 3)).copy()
        q0 = _abd_nodes_from_poses(centers_w, rots_w, lengths_arr, dev)

        pinned = torch.zeros(16, dtype=torch.bool, device=dev)
        pinned[:4] = True  # pin palm (Body 0)

        k_joint = _log_uniform(rng, 2.0e4, 1.5e5)
        k_lim = _log_uniform(rng, 1.5e4, 8.0e4)
        joints: list = []
        joint_types: list[str] = []
        kp_vals: list[float] = []
        kd_vals: list[float] = []
        tau_vals: list[float] = []

        # Finger 1 & Finger 2 prismatic squeeze joints with C^2 limits and Huber PD servos
        squeeze_goal = clr + float(rng.uniform(0.002, 0.007))
        for j_idx, sign in ((1, +1.0), (2, -1.0)):
            ey_j = ecc_y if j_idx == 1 else -ecc_y
            ez_j = ecc_z if j_idx == 1 else -ecc_z
            j_f = PrismaticJoint(
                body_a=[j_idx],
                local_a=[[0.0, 0.0, 0.0]],
                axis_a=[[sign, 0.0, 0.0]],
                stiffness=k_joint,
                stiffness_rot=k_joint,
                body_b=[0],
                local_b=[[-sign * x_finger, ey_j - y_palm, ez_j]],
                axis_b=[[sign, 0.0, 0.0]],
                dtype=torch.float32,
                device=dev,
            )
            lim_f = JointLimit.for_prismatic(
                j_f,
                lower=-float(rng.uniform(0.010, 0.022)),
                upper=float(rng.uniform(0.014, 0.038)),
                stiffness=k_lim,
                barrier="cubic",
            )
            kp_f = _log_uniform(rng, 1.5e2, 2.0e3)
            kd_f = _log_uniform(rng, 1.5, 22.0)
            tau_f = _log_uniform(rng, 2.5, 16.0)
            srv_f = JointPDServo.for_prismatic(
                j_f, target=0.0, kp=kp_f, kd=kd_f, prev_stroke=0.0, dt=dt, tau_max=tau_f,
            )
            joints.extend([j_f, lim_f, srv_f])
            joint_types.append("PrismaticJoint")
            kp_vals.append(kp_f)
            kd_vals.append(kd_f)
            tau_vals.append(tau_f)

        kappa = torch.full((4,), _log_uniform(rng, 5.0e5, 6.0e6), dtype=torch.float32, device=dev)
        abd = ABDSystem(
            lengths=torch.as_tensor(lengths_arr, dtype=torch.float32, device=dev),
            masses=torch.as_tensor(masses_arr, dtype=torch.float32, device=dev),
            extents=torch.as_tensor(extents_arr, dtype=torch.float32, device=dev),
            kappa=kappa,
            dt=dt,
            gravity=gravity,
            joints=joints,
            pinned=pinned,
            dtype=torch.float32,
            device=dev,
        )

        # Bond back-face Tet vertices of each pad to its carrier ABD finger at exact rest offset
        abd_node_count = 16  # Tet global indices start right after ABD nodes
        back_l_local_idx = ids_l[0, :, :].reshape(-1)        # ix == 0 (outer -x face of left pad)
        back_r_local_idx = ids_r[-1, :, :].reshape(-1)       # ix == nx (outer +x face of right pad)

        local_a_l = v_l[back_l_local_idx] - centers_loc[1][None, :]
        local_a_r = v_r[back_r_local_idx] - centers_loc[2][None, :]
        bv_body = torch.cat(
            (
                torch.full((len(back_l_local_idx),), 1, dtype=torch.int64, device=dev),
                torch.full((len(back_r_local_idx),), 2, dtype=torch.int64, device=dev),
            ),
            dim=0,
        )
        bv_local = torch.as_tensor(np.concatenate((local_a_l, local_a_r), axis=0), dtype=torch.float32, device=dev)
        bv_vidx = torch.cat(
            (
                torch.as_tensor(back_l_local_idx, dtype=torch.int64, device=dev) + abd_node_count,
                torch.as_tensor(back_r_local_idx + nv_pad, dtype=torch.int64, device=dev) + abd_node_count,
            ),
            dim=0,
        )
        k_bond = _log_uniform(rng, 1.5e4, 1.2e5)
        bv_coupling = BodyVertexCoupling(
            body_idx=bv_body,
            local_a=bv_local,
            vertex_idx=bv_vidx,
            stiffness=torch.full((bv_body.shape[0],), k_bond, dtype=torch.float32, device=dev),
        )

        surf_ipc = SurfaceIPCConfig(
            d_hat=d_hat,
            stiffness=ipc_k,
            barrier_eps=1e-2,
            friction=mu,
            friction_eps=1e-3,
            area_weighted=True,
            use_ee_mollifier=True,
            self_contact=False,
        )
        dat_q_rad = max(0.006, 3.5 * d_hat)
        system = CoupledSystem(
            name=f"train_hoi_softpad_{derived_seed % 10_000_000}",
            dt=dt,
            device=dev,
            abd=abd,
            abd_x0=q0,
            tet=tet_sys,
            body_vertex_couplings=[bv_coupling],
            surface_ipc=surf_ipc,
            abd_surface=ABDSurfaceMesh.from_boxes(abd.extents, subdivisions=1, dtype=torch.float64, device=dev),
            enable_rigid_dat=self.enable_rigid_dat,
            dat_query_radius=dat_q_rad,
            dat_gamma=self.dat_gamma,
            combination="hoi_soft_pad_abd",
        )
        self._assert_zero_init_penetration(system, "soft_pad_gripper_manip")

        t_squeeze = float(rng.uniform(0.20, 0.42))
        asym_bias = float(rng.uniform(-0.002, 0.002))

        def target_schedule(t: float) -> list[tuple[float, float]]:
            s = min(1.0, max(0.0, t / max(t_squeeze, 1e-4)))
            s = s * s * (3.0 - 2.0 * s)
            return [(s * squeeze_goal + s * asym_bias, 0.0), (s * squeeze_goal - s * asym_bias, 0.0)]

        return self._finalize_sample(
            system=system,
            target_schedule=target_schedule,
            derived_seed=derived_seed,
            regime="soft_pad_gripper_manip",
            num_links=3,
            joint_types=tuple(joint_types),
            mu=mu,
            mu_band=mu_band,
            d_hat=d_hat,
            ipc_k=ipc_k,
            dt=dt,
            gravity=gravity,
            kp_vals=tuple(kp_vals),
            kd_vals=tuple(kd_vals),
            tau_vals=tuple(tau_vals),
            tet_e=youngs,
            tet_nu=poisson,
            tet_cells=pad_cells,
            body_extents=tuple(extents_list),
            q_rot=q_rot,
            dat_query_radius=dat_q_rad,
        )

    # ------------------------------------------------------------------
    # Regime 3: Random 2-4 link articulated chain + rigid or soft target
    # ------------------------------------------------------------------
    def _build_articulated_chain_impact(
        self,
        rng: np.random.Generator,
        derived_seed: int,
        q_rot: np.ndarray,
        dt: float,
        d_hat: float,
        ipc_k: float,
        mu: float,
        mu_band: str,
        gravity: float,
    ) -> HOISample:
        dev = self.device
        num_links = int(rng.integers(2, 5))  # strictly 2, 3, or 4 links
        joint_gap = float(rng.uniform(2.8, 4.4)) * d_hat
        use_soft_target = bool(rng.random() < 0.45)

        centers_loc: list[np.ndarray] = []
        extents_list: list[tuple[float, float, float]] = []
        masses_list: list[float] = []

        x_cursor = 0.0
        for _b in range(num_links):
            lb = float(rng.uniform(0.042, 0.082))
            wb = float(rng.uniform(0.015, 0.026))
            db = float(rng.uniform(0.015, 0.026))
            cx = x_cursor + 0.5 * lb
            centers_loc.append(np.array([cx, 0.0, 0.0], dtype=np.float64))
            extents_list.append((lb, wb, db))
            masses_list.append(_log_uniform(rng, 0.08, 0.40))
            x_cursor += lb + joint_gap

        # Decide joint types for links 0..num_links-1:
        # Ensure at least one Revolute and mix Prismatic / Fixed across the chain.
        raw_jtypes: list[str] = []
        for b in range(num_links):
            if b == 0:
                raw_jtypes.append("revolute" if rng.random() < 0.70 else "prismatic")
            elif b == num_links - 1 and num_links >= 3 and rng.random() < 0.45:
                raw_jtypes.append("fixed")
            else:
                raw_jtypes.append(str(rng.choice(["revolute", "prismatic", "fixed"], p=[0.55, 0.30, 0.15])))
        if "revolute" not in raw_jtypes:
            raw_jtypes[0] = "revolute"

        # Place eccentric payload cleanly below the distal link (strictly separated along -y by >= clr)
        clr = float(rng.uniform(2.8, 4.4)) * d_hat
        distal_cx = float(centers_loc[num_links - 1][0])
        max_link_hy = max(0.5 * e[1] for e in extents_list)
        ecc_x = float(rng.uniform(-0.22, 0.22)) * extents_list[num_links - 1][0]
        ecc_z = float(rng.uniform(-0.25, 0.25)) * extents_list[num_links - 1][2]

        tet_sys: HeterogeneousTetSystem | None = None
        tet_e: float | None = None
        tet_nu: float | None = None
        tet_cells: tuple[int, int, int] | None = None

        if use_soft_target:
            tet_cells = _HOI_BLOCK_TET_CELLS[int(rng.integers(0, len(_HOI_BLOCK_TET_CELLS)))]
            tbx = float(rng.uniform(0.036, 0.062))
            tby = float(rng.uniform(0.028, 0.048))
            tbz = float(rng.uniform(0.030, 0.054))
            c_tet = np.array([distal_cx + ecc_x, -(max_link_hy + clr + 0.5 * tby), ecc_z], dtype=np.float64)
            v_t, t_t, ids_t = _build_cuboid_tet_np(tet_cells, (tbx, tby, tbz), c_tet)
            v_tet_w = torch.as_tensor(v_t @ q_rot.T, dtype=torch.float32, device=dev).contiguous()
            t_tet = torch.as_tensor(t_t, dtype=torch.int64, device=dev).contiguous()
            tet_e = _log_uniform(rng, 2.0e3, 6.0e4)
            tet_nu = float(rng.uniform(0.28, 0.48))
            mu_b = tet_e / (2.0 * (1.0 + tet_nu))
            lam_b = tet_e * tet_nu / ((1.0 + tet_nu) * (1.0 - 2.0 * tet_nu)) + mu_b
            tet_pinned = torch.zeros(v_tet_w.shape[0], dtype=torch.bool, device=dev)
            tet_pinned[torch.as_tensor(ids_t[:, 0, :].reshape(-1), dtype=torch.int64, device=dev)] = True
            tet_sys = HeterogeneousTetSystem(
                rest=v_tet_w,
                tets=t_tet,
                tet_mu=torch.full((t_tet.shape[0],), mu_b, dtype=torch.float32, device=dev),
                tet_lam=torch.full((t_tet.shape[0],), lam_b, dtype=torch.float32, device=dev),
                tet_density=torch.full(
                    (t_tet.shape[0],), _log_uniform(rng, 300.0, 1200.0), dtype=torch.float32, device=dev,
                ),
                pinned=tet_pinned,
                dt=dt,
                gravity=gravity,
                has_ground=False,
            )
        else:
            rbx = float(rng.uniform(0.032, 0.060))
            rby = float(rng.uniform(0.026, 0.050))
            rbz = float(rng.uniform(0.028, 0.052))
            c_obj = np.array([distal_cx + ecc_x, -(max_link_hy + clr + 0.5 * rby), ecc_z], dtype=np.float64)
            centers_loc.append(c_obj)
            extents_list.append((rbx, rby, rbz))
            masses_list.append(_log_uniform(rng, 0.08, 0.45))

        n_bodies = len(centers_loc)
        centers_arr = np.asarray(centers_loc, dtype=np.float64)
        extents_arr = np.asarray(extents_list, dtype=np.float64)
        lengths_arr = np.maximum(0.5 * extents_arr.max(axis=1), 0.015)

        centers_w = centers_arr @ q_rot.T
        rots_w = np.broadcast_to(q_rot[None, :, :], (n_bodies, 3, 3)).copy()
        q0 = _abd_nodes_from_poses(centers_w, rots_w, lengths_arr, dev)
        pinned = torch.zeros(n_bodies * 4, dtype=torch.bool, device=dev)

        k_joint = _log_uniform(rng, 2.0e4, 1.8e5)
        k_lim = _log_uniform(rng, 1.5e4, 1.0e5)
        joints: list = []
        joint_types: list[str] = []
        kp_vals: list[float] = []
        kd_vals: list[float] = []
        tau_vals: list[float] = []
        servo_goals: list[float] = []

        for b, jt in enumerate(raw_jtypes):
            lb_a = extents_list[b][0]
            local_a_anc = [-(0.5 * lb_a + 0.5 * joint_gap), 0.0, 0.0]
            if b == 0:
                world_anc_loc = centers_loc[0] + np.array(local_a_anc, dtype=np.float64)
                world_anc_w = (world_anc_loc @ q_rot.T).astype(np.float32)
                if jt == "revolute":
                    w_ax = (np.array([0.0, 0.0, 1.0]) @ q_rot.T).astype(np.float32)
                    w_ref = (np.array([1.0, 0.0, 0.0]) @ q_rot.T).astype(np.float32)
                    j_obj = RevoluteJoint(
                        body_a=[0],
                        local_a=[local_a_anc],
                        axis_a=[[0.0, 0.0, 1.0]],
                        ref_a=[[1.0, 0.0, 0.0]],
                        stiffness=k_joint,
                        stiffness_axis=k_joint,
                        world_b=world_anc_w[None, :],
                        world_axis_b=w_ax[None, :],
                        world_ref_b=w_ref[None, :],
                        dtype=torch.float32,
                        device=dev,
                    )
                    lo_a = -float(rng.uniform(0.30, 0.80))
                    hi_a = float(rng.uniform(0.25, 0.65))
                    lim_obj = JointLimit.for_revolute(j_obj, lower=lo_a, upper=hi_a, stiffness=k_lim, barrier="cubic")
                    kp_v = _log_uniform(rng, 12.0, 140.0)
                    kd_v = _log_uniform(rng, 0.3, 6.0)
                    tau_v = _log_uniform(rng, 0.8, 8.0)
                    srv_obj = JointPDServo.for_revolute(
                        j_obj, target=0.0, kp=kp_v, kd=kd_v, prev_angle=0.0, dt=dt, tau_max=tau_v,
                    )
                    joints.extend([j_obj, lim_obj, srv_obj])
                    joint_types.append("RevoluteJoint")
                    kp_vals.append(kp_v)
                    kd_vals.append(kd_v)
                    tau_vals.append(tau_v)
                    # Sweep downward (-z angle) toward payload, occasionally pushing past lo_a to engage limit!
                    servo_goals.append(lo_a * float(rng.uniform(0.75, 1.25)))
                else:
                    # Prismatic along world-rotated Y (vertical drive into target)
                    w_ax = (np.array([0.0, 1.0, 0.0]) @ q_rot.T).astype(np.float32)
                    w_ref = (np.array([1.0, 0.0, 0.0]) @ q_rot.T).astype(np.float32)
                    j_obj = PrismaticJoint(
                        body_a=[0],
                        local_a=[local_a_anc],
                        axis_a=[[0.0, 1.0, 0.0]],
                        ref_a=[[1.0, 0.0, 0.0]],
                        stiffness=k_joint,
                        stiffness_rot=k_joint,
                        world_b=world_anc_w[None, :],
                        world_axis_b=w_ax[None, :],
                        world_ref_b=w_ref[None, :],
                        dtype=torch.float32,
                        device=dev,
                    )
                    lo_s = -float(rng.uniform(0.020, 0.055))
                    hi_s = float(rng.uniform(0.015, 0.045))
                    lim_obj = JointLimit.for_prismatic(j_obj, lower=lo_s, upper=hi_s, stiffness=k_lim, barrier="cubic")
                    kp_v = _log_uniform(rng, 1.5e2, 2.0e3)
                    kd_v = _log_uniform(rng, 1.5, 25.0)
                    tau_v = _log_uniform(rng, 3.0, 20.0)
                    srv_obj = JointPDServo.for_prismatic(
                        j_obj, target=0.0, kp=kp_v, kd=kd_v, prev_stroke=0.0, dt=dt, tau_max=tau_v,
                    )
                    joints.extend([j_obj, lim_obj, srv_obj])
                    joint_types.append("PrismaticJoint")
                    kp_vals.append(kp_v)
                    kd_vals.append(kd_v)
                    tau_vals.append(tau_v)
                    servo_goals.append(lo_s * float(rng.uniform(0.70, 1.20)))
            else:
                lb_prev = extents_list[b - 1][0]
                local_b_anc = [+(0.5 * lb_prev + 0.5 * joint_gap), 0.0, 0.0]
                if jt == "fixed":
                    j_fix = FixedJoint(
                        body_a=[b],
                        local_a=[local_a_anc],
                        stiffness=k_joint,
                        stiffness_rot=k_joint,
                        body_b=[b - 1],
                        local_b=[local_b_anc],
                        dtype=torch.float32,
                        device=dev,
                    )
                    joints.append(j_fix)
                    joint_types.append("FixedJoint")
                elif jt == "revolute":
                    j_rev = RevoluteJoint(
                        body_a=[b],
                        local_a=[local_a_anc],
                        axis_a=[[0.0, 0.0, 1.0]],
                        stiffness=k_joint,
                        stiffness_axis=k_joint,
                        body_b=[b - 1],
                        local_b=[local_b_anc],
                        axis_b=[[0.0, 0.0, 1.0]],
                        dtype=torch.float32,
                        device=dev,
                    )
                    lo_a = -float(rng.uniform(0.25, 0.75))
                    hi_a = float(rng.uniform(0.25, 0.75))
                    lim_obj = JointLimit.for_revolute(j_rev, lower=lo_a, upper=hi_a, stiffness=k_lim, barrier="cubic")
                    kp_v = _log_uniform(rng, 8.0, 110.0)
                    kd_v = _log_uniform(rng, 0.2, 5.0)
                    tau_v = _log_uniform(rng, 0.6, 6.0)
                    srv_obj = JointPDServo.for_revolute(
                        j_rev, target=0.0, kp=kp_v, kd=kd_v, prev_angle=0.0, dt=dt, tau_max=tau_v,
                    )
                    joints.extend([j_rev, lim_obj, srv_obj])
                    joint_types.append("RevoluteJoint")
                    kp_vals.append(kp_v)
                    kd_vals.append(kd_v)
                    tau_vals.append(tau_v)
                    servo_goals.append(lo_a * float(rng.uniform(0.60, 1.25)))
                else:
                    # Prismatic along transverse y-axis so adjacent link boxes never collide along x
                    j_pri = PrismaticJoint(
                        body_a=[b],
                        local_a=[local_a_anc],
                        axis_a=[[0.0, 1.0, 0.0]],
                        stiffness=k_joint,
                        stiffness_rot=k_joint,
                        body_b=[b - 1],
                        local_b=[local_b_anc],
                        axis_b=[[0.0, 1.0, 0.0]],
                        dtype=torch.float32,
                        device=dev,
                    )
                    lo_s = -float(rng.uniform(0.014, 0.036))
                    hi_s = float(rng.uniform(0.014, 0.036))
                    lim_obj = JointLimit.for_prismatic(j_pri, lower=lo_s, upper=hi_s, stiffness=k_lim, barrier="cubic")
                    kp_v = _log_uniform(rng, 1.0e2, 1.6e3)
                    kd_v = _log_uniform(rng, 1.0, 20.0)
                    tau_v = _log_uniform(rng, 2.0, 14.0)
                    srv_obj = JointPDServo.for_prismatic(
                        j_pri, target=0.0, kp=kp_v, kd=kd_v, prev_stroke=0.0, dt=dt, tau_max=tau_v,
                    )
                    joints.extend([j_pri, lim_obj, srv_obj])
                    joint_types.append("PrismaticJoint")
                    kp_vals.append(kp_v)
                    kd_vals.append(kd_v)
                    tau_vals.append(tau_v)
                    servo_goals.append(lo_s * float(rng.uniform(0.65, 1.20)))

        kappa = torch.full((n_bodies,), _log_uniform(rng, 5.0e5, 8.0e6), dtype=torch.float32, device=dev)
        abd = ABDSystem(
            lengths=torch.as_tensor(lengths_arr, dtype=torch.float32, device=dev),
            masses=torch.as_tensor(masses_list, dtype=torch.float32, device=dev),
            extents=torch.as_tensor(extents_arr, dtype=torch.float32, device=dev),
            kappa=kappa,
            dt=dt,
            gravity=gravity,
            joints=joints,
            pinned=pinned,
            dtype=torch.float32,
            device=dev,
        )
        surf_ipc = SurfaceIPCConfig(
            d_hat=d_hat,
            stiffness=ipc_k,
            barrier_eps=1e-2,
            friction=mu,
            friction_eps=1e-3,
            area_weighted=True,
            use_ee_mollifier=True,
            self_contact=False,
        )
        dat_q_rad = max(0.006, 3.5 * d_hat)
        system = CoupledSystem(
            name=f"train_hoi_chain_{derived_seed % 10_000_000}",
            dt=dt,
            device=dev,
            abd=abd,
            abd_x0=q0,
            tet=tet_sys,
            surface_ipc=surf_ipc,
            abd_surface=ABDSurfaceMesh.from_boxes(abd.extents, subdivisions=1, dtype=torch.float64, device=dev),
            enable_rigid_dat=self.enable_rigid_dat,
            dat_query_radius=dat_q_rad,
            dat_gamma=self.dat_gamma,
            combination="hoi_chain_soft" if use_soft_target else "hoi_chain_rigid",
        )
        self._assert_zero_init_penetration(system, "articulated_chain_limit_impact")

        t_sweep = float(rng.uniform(0.25, 0.55))

        def target_schedule(t: float) -> list[tuple[float, float]]:
            s = min(1.0, max(0.0, t / max(t_sweep, 1e-4)))
            s = s * s * (3.0 - 2.0 * s)
            return [(s * g, 0.0) for g in servo_goals]

        return self._finalize_sample(
            system=system,
            target_schedule=target_schedule,
            derived_seed=derived_seed,
            regime="articulated_chain_limit_impact",
            num_links=num_links,
            joint_types=tuple(joint_types),
            mu=mu,
            mu_band=mu_band,
            d_hat=d_hat,
            ipc_k=ipc_k,
            dt=dt,
            gravity=gravity,
            kp_vals=tuple(kp_vals),
            kd_vals=tuple(kd_vals),
            tau_vals=tuple(tau_vals),
            tet_e=tet_e,
            tet_nu=tet_nu,
            tet_cells=tet_cells,
            body_extents=tuple(extents_list),
            q_rot=q_rot,
            dat_query_radius=dat_q_rad,
        )

    # ------------------------------------------------------------------
    # Regime 4: Compliant articulated arm driving peg into angled channel
    # ------------------------------------------------------------------
    def _build_compliant_channel_insert(
        self,
        rng: np.random.Generator,
        derived_seed: int,
        q_rot: np.ndarray,
        dt: float,
        d_hat: float,
        ipc_k: float,
        mu: float,
        mu_band: str,
        gravity: float,
    ) -> HOISample:
        dev = self.device
        clr = float(rng.uniform(2.8, 4.4)) * d_hat
        use_fixed_flange = bool(rng.random() < 0.5)

        # Peg geometry (Body 3)
        epx = float(rng.uniform(0.048, 0.082))
        epy = float(rng.uniform(0.016, 0.028))
        epz = float(rng.uniform(0.018, 0.032))

        # Converging angled guide walls (Bodies 0 & 1, pinned) starting at x >= 0.0
        wall_lx = float(rng.uniform(0.065, 0.110))
        wall_ty = float(rng.uniform(0.014, 0.022))
        wall_dz = epz * float(rng.uniform(1.3, 1.8))
        # Randomized chamfer/tilt angle distinct from L2 #3's fixed 3.0 deg
        chamfer_deg = float(rng.uniform(4.2, 11.5))
        th_c = math.radians(chamfer_deg)
        slot_margin = float(rng.uniform(2.2, 4.5)) * d_hat
        throat_half = 0.5 * epy + slot_margin
        # Guarantee lowest point of top wall is strictly >= +throat_half and leftmost point >= 0.0
        wall_cx = 0.5 * wall_lx * math.cos(th_c) + 0.5 * wall_ty * math.sin(th_c)
        wall_cy = throat_half + 0.5 * wall_lx * math.sin(th_c) + 0.5 * wall_ty * math.cos(th_c)

        r_top_loc = _rot_z(-th_c)
        r_bot_loc = _rot_z(+th_c)

        # Peg starts strictly in x <= -clr with small randomized tilt (never exact +-3.0 deg)
        peg_tilt_deg = float(rng.uniform(3.8, 8.5)) * float(rng.choice([-1.0, 1.0]))
        peg_tilt_rad = math.radians(peg_tilt_deg)
        r_peg_loc = _rot_z(peg_tilt_rad)
        peg_half_x_proj = 0.5 * epx * abs(math.cos(peg_tilt_rad)) + 0.5 * epy * abs(math.sin(peg_tilt_rad))
        peg_y_off = float(rng.uniform(-0.35, 0.35)) * slot_margin
        c_peg = np.array([-(clr + peg_half_x_proj), peg_y_off, 0.0], dtype=np.float64)

        # Carrier link (Body 2) strictly behind peg along -x
        ecx = float(rng.uniform(0.024, 0.042))
        ecy = float(rng.uniform(0.020, 0.032))
        ecz = float(rng.uniform(0.020, 0.034))
        c_carrier = np.array([c_peg[0] - peg_half_x_proj - clr - 0.5 * ecx, peg_y_off, 0.0], dtype=np.float64)

        centers_loc = [
            np.array([wall_cx, +wall_cy, 0.0]),  # 0: top guide wall (pinned)
            np.array([wall_cx, -wall_cy, 0.0]),  # 1: bottom guide wall (pinned)
            c_carrier,                            # 2: prismatic push carrier
            c_peg,                                # 3: compliant wrist + peg
        ]
        rots_loc = [r_top_loc, r_bot_loc, np.eye(3, dtype=np.float64), r_peg_loc]
        extents_list = [
            (wall_lx, wall_ty, wall_dz),
            (wall_lx, wall_ty, wall_dz),
            (ecx, ecy, ecz),
            (epx, epy, epz),
        ]
        masses_list = [1.0, 1.0, _log_uniform(rng, 0.15, 0.60), _log_uniform(rng, 0.08, 0.35)]
        num_links = 2

        if use_fixed_flange:
            # Body 4: counter-flange rigidly attached behind carrier via FixedJoint (3-link arm)
            efx = float(rng.uniform(0.018, 0.030))
            efy = float(rng.uniform(0.024, 0.038))
            efz = float(rng.uniform(0.022, 0.036))
            c_flange = np.array([c_carrier[0] - 0.5 * ecx - clr - 0.5 * efx, peg_y_off, 0.0], dtype=np.float64)
            centers_loc.append(c_flange)
            rots_loc.append(np.eye(3, dtype=np.float64))
            extents_list.append((efx, efy, efz))
            masses_list.append(_log_uniform(rng, 0.10, 0.40))
            num_links = 3

        n_bodies = len(centers_loc)
        centers_arr = np.asarray(centers_loc, dtype=np.float64)
        extents_arr = np.asarray(extents_list, dtype=np.float64)
        lengths_arr = np.maximum(0.5 * extents_arr.max(axis=1), 0.015)

        centers_w = centers_arr @ q_rot.T
        rots_w = np.stack([q_rot @ rl for rl in rots_loc], axis=0)
        q0 = _abd_nodes_from_poses(centers_w, rots_w, lengths_arr, dev)

        pinned = torch.zeros(n_bodies * 4, dtype=torch.bool, device=dev)
        pinned[0:8] = True  # pin top & bottom guide walls

        k_joint = _log_uniform(rng, 2.5e4, 2.0e5)
        k_lim = _log_uniform(rng, 1.5e4, 1.0e5)
        joints: list = []
        joint_types: list[str] = []
        kp_vals: list[float] = []
        kd_vals: list[float] = []
        tau_vals: list[float] = []

        # Prismatic push joint for carrier (Body 2 -> world along +x)
        w_anc_2 = (c_carrier @ q_rot.T).astype(np.float32)
        w_ax_x = (np.array([1.0, 0.0, 0.0]) @ q_rot.T).astype(np.float32)
        w_ref_y = (np.array([0.0, 1.0, 0.0]) @ q_rot.T).astype(np.float32)
        j_push = PrismaticJoint(
            body_a=[2],
            local_a=[[0.0, 0.0, 0.0]],
            axis_a=[[1.0, 0.0, 0.0]],
            ref_a=[[0.0, 1.0, 0.0]],
            stiffness=k_joint,
            stiffness_rot=k_joint,
            world_b=w_anc_2[None, :],
            world_axis_b=w_ax_x[None, :],
            world_ref_b=w_ref_y[None, :],
            dtype=torch.float32,
            device=dev,
        )
        push_hi = float(rng.uniform(0.055, 0.095))
        lim_push = JointLimit.for_prismatic(j_push, lower=-0.02, upper=push_hi, stiffness=k_lim, barrier="cubic")
        kp_push = _log_uniform(rng, 1.5e2, 1.8e3)
        kd_push = _log_uniform(rng, 1.5, 22.0)
        tau_push = _log_uniform(rng, 3.0, 22.0)
        srv_push = JointPDServo.for_prismatic(
            j_push, target=0.0, kp=kp_push, kd=kd_push, prev_stroke=0.0, dt=dt, tau_max=tau_push,
        )
        joints.extend([j_push, lim_push, srv_push])
        joint_types.append("PrismaticJoint")
        kp_vals.append(kp_push)
        kd_vals.append(kd_push)
        tau_vals.append(tau_push)

        # Compliant Revolute wrist connecting peg (Body 3) to carrier (Body 2)
        pivot_loc = np.array([c_carrier[0] + 0.5 * ecx + 0.5 * clr, peg_y_off, 0.0], dtype=np.float64)
        local_a_peg = ((pivot_loc - c_peg) @ r_peg_loc).astype(np.float64)
        local_b_car = (pivot_loc - c_carrier).astype(np.float64)
        j_wrist = RevoluteJoint(
            body_a=[3],
            local_a=[local_a_peg.tolist()],
            axis_a=[[0.0, 0.0, 1.0]],
            ref_a=[[1.0, 0.0, 0.0]],
            stiffness=k_joint,
            stiffness_axis=k_joint,
            body_b=[2],
            local_b=[local_b_car.tolist()],
            axis_b=[[0.0, 0.0, 1.0]],
            ref_b=[[1.0, 0.0, 0.0]],
            dtype=torch.float32,
            device=dev,
        )
        w_lim = float(rng.uniform(0.28, 0.60))
        lim_wrist = JointLimit.for_revolute(j_wrist, lower=-w_lim, upper=+w_lim, stiffness=k_lim, barrier="cubic")
        kp_wrist = _log_uniform(rng, 4.0, 45.0)
        kd_wrist = _log_uniform(rng, 0.1, 2.5)
        tau_wrist = _log_uniform(rng, 0.4, 3.5)
        srv_wrist = JointPDServo.for_revolute(
            j_wrist, target=peg_tilt_rad, kp=kp_wrist, kd=kd_wrist, prev_angle=peg_tilt_rad, dt=dt, tau_max=tau_wrist,
        )
        joints.extend([j_wrist, lim_wrist, srv_wrist])
        joint_types.append("RevoluteJoint")
        kp_vals.append(kp_wrist)
        kd_vals.append(kd_wrist)
        tau_vals.append(tau_wrist)

        if use_fixed_flange:
            j_flange = FixedJoint(
                body_a=[4],
                local_a=[[0.5 * extents_list[4][0] + 0.5 * clr, 0.0, 0.0]],
                stiffness=k_joint,
                stiffness_rot=k_joint,
                body_b=[2],
                local_b=[[-(0.5 * ecx + 0.5 * clr), 0.0, 0.0]],
                dtype=torch.float32,
                device=dev,
            )
            joints.append(j_flange)
            joint_types.append("FixedJoint")

        kappa = torch.full((n_bodies,), _log_uniform(rng, 5.0e5, 8.0e6), dtype=torch.float32, device=dev)
        abd = ABDSystem(
            lengths=torch.as_tensor(lengths_arr, dtype=torch.float32, device=dev),
            masses=torch.as_tensor(masses_list, dtype=torch.float32, device=dev),
            extents=torch.as_tensor(extents_arr, dtype=torch.float32, device=dev),
            kappa=kappa,
            dt=dt,
            gravity=gravity,
            joints=joints,
            pinned=pinned,
            dtype=torch.float32,
            device=dev,
        )
        surf_ipc = SurfaceIPCConfig(
            d_hat=d_hat,
            stiffness=ipc_k,
            barrier_eps=1e-2,
            friction=mu,
            friction_eps=1e-3,
            area_weighted=True,
            use_ee_mollifier=True,
            self_contact=False,
        )
        dat_q_rad = max(0.006, 3.5 * d_hat)
        system = CoupledSystem(
            name=f"train_hoi_insert_{derived_seed % 10_000_000}",
            dt=dt,
            device=dev,
            abd=abd,
            abd_x0=q0,
            surface_ipc=surf_ipc,
            abd_surface=ABDSurfaceMesh.from_boxes(abd.extents, subdivisions=1, dtype=torch.float64, device=dev),
            enable_rigid_dat=self.enable_rigid_dat,
            dat_query_radius=dat_q_rad,
            dat_gamma=self.dat_gamma,
            combination="hoi_channel_insert",
        )
        self._assert_zero_init_penetration(system, "compliant_channel_insert")

        push_goal = min(push_hi * 0.92, wall_lx * 0.72 + clr)
        t_insert = float(rng.uniform(0.30, 0.65))

        def target_schedule(t: float) -> list[tuple[float, float]]:
            s = min(1.0, max(0.0, t / max(t_insert, 1e-4)))
            s = s * s * (3.0 - 2.0 * s)
            # Push forward while wrist target stays gently compliant near initial tilt -> wall alignment torque!
            return [(s * push_goal, 0.0), ((1.0 - 0.5 * s) * peg_tilt_rad, 0.0)]

        return self._finalize_sample(
            system=system,
            target_schedule=target_schedule,
            derived_seed=derived_seed,
            regime="compliant_channel_insert",
            num_links=num_links,
            joint_types=tuple(joint_types),
            mu=mu,
            mu_band=mu_band,
            d_hat=d_hat,
            ipc_k=ipc_k,
            dt=dt,
            gravity=gravity,
            kp_vals=tuple(kp_vals),
            kd_vals=tuple(kd_vals),
            tau_vals=tuple(tau_vals),
            tet_e=None,
            tet_nu=None,
            tet_cells=None,
            body_extents=tuple(extents_list),
            q_rot=q_rot,
            dat_query_radius=dat_q_rad,
        )

    # ------------------------------------------------------------------
    # Regime 5: Multi-finger articulated hand (2-3 fingers, 4-9 DOF) + free ABD object
    # ------------------------------------------------------------------
    def _build_multi_finger_articulated_manip(
        self,
        rng: np.random.Generator,
        derived_seed: int,
        q_rot: np.ndarray,
        dt: float,
        d_hat: float,
        ipc_k: float,
        mu: float,
        mu_band: str,
        gravity: float,
    ) -> HOISample:
        dev = self.device
        clr = float(rng.uniform(2.6, 3.8)) * d_hat
        mount_gap = float(rng.uniform(2.0, 2.8)) * d_hat

        n_fingers = 2 if float(rng.random()) < 0.35 else 3
        links_per_finger = 2 if float(rng.random()) < 0.35 else 3
        use_soft_pads = bool(float(rng.random()) < 0.55)

        # Free dynamic ABD object centered above the palm
        ebx = float(rng.uniform(0.024, 0.044))
        eby = float(rng.uniform(0.024, 0.046))
        ebz = float(rng.uniform(0.024, 0.044))
        ecc_x = float(rng.uniform(-0.10, 0.10)) * ebx
        ecc_z = float(rng.uniform(-0.10, 0.10)) * ebz
        r_obj = 0.5 * math.hypot(ebx, ebz) + math.hypot(ecc_x, ecc_z)

        # Phalanx dimensions (local x = radial thickness, y = phalanx length, z = tangential width)
        ph_t = float(rng.uniform(0.009, 0.015))
        ph_len = float(rng.uniform(0.022, 0.036))
        ph_w = float(rng.uniform(0.011, 0.018))
        pad_t = float(rng.uniform(0.008, 0.012)) if use_soft_pads else 0.0
        pad_len = ph_len * float(rng.uniform(0.70, 0.88))
        pad_w = ph_w * float(rng.uniform(0.85, 1.02))

        # Palm carrier (Body 0, pinned) strictly below knuckles and object
        epy = float(rng.uniform(0.012, 0.019))
        r_base = r_obj + (pad_t + mount_gap if use_soft_pads else 0.0) + clr + 0.5 * ph_t + float(rng.uniform(0.008, 0.015))
        palm_span = 2.0 * (r_base + 0.65 * ph_t)
        y_palm = 0.0
        y_knuckle = 0.5 * epy + clr
        y_obj = 0.5 * epy + clr + 0.5 * eby + float(rng.uniform(0.005, 0.012))

        centers_loc: list[np.ndarray] = [np.array([0.0, y_palm, 0.0], dtype=np.float64)]
        rots_loc: list[np.ndarray] = [np.eye(3, dtype=np.float64)]
        extents_list: list[tuple[float, float, float]] = [(palm_span, epy, palm_span)]
        masses_list: list[float] = [1.0]

        k_joint = _log_uniform(rng, 2.0e4, 1.6e5)
        k_lim = _log_uniform(rng, 1.5e4, 9.0e4)
        joints: list = []
        joint_types: list[str] = []
        kp_vals: list[float] = []
        kd_vals: list[float] = []
        tau_vals: list[float] = []
        curl_goals: list[float] = []
        reorient_deltas: list[float] = []

        # Collect optional distal soft Tet pads
        pad_cells: tuple[int, int, int] | None = None
        tet_v_parts: list[np.ndarray] = []
        tet_t_parts: list[np.ndarray] = []
        bv_body_parts: list[int] = []
        bv_local_parts: list[np.ndarray] = []
        bv_vidx_local_parts: list[np.ndarray] = []
        tet_v_offset = 0
        if use_soft_pads:
            pad_cells = _HOI_PAD_TET_CELLS[int(rng.integers(0, len(_HOI_PAD_TET_CELLS)))]

        gap_j = clr + 0.25 * ph_t
        e_u = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        az_base = float(rng.uniform(0.0, 2.0 * math.pi))

        for f_idx in range(n_fingers):
            theta_f = az_base + (2.0 * math.pi * f_idx) / n_fingers + float(rng.uniform(-0.18, 0.18))
            e_r = np.array([math.cos(theta_f), 0.0, math.sin(theta_f)], dtype=np.float64)
            e_t = np.array([-math.sin(theta_f), 0.0, math.cos(theta_f)], dtype=np.float64)
            # Proper right-handed basis: det([e_r, e_u, e_t]) = +1; +rot_z curls inward (-e_r)
            r_base_f = np.column_stack((e_r, e_u, e_t))
            # Start splayed outward (negative angle) so fingers strictly clear the central object
            phi_prev = 0.0
            phi_cur = -float(rng.uniform(0.16, 0.28))
            pivot = r_base * e_r + y_knuckle * e_u
            parent_body = 0

            # Asymmetric finger gait targets for in-hand reorientation
            finger_phase = float(rng.uniform(-0.18, 0.22))
            for l_idx in range(links_per_finger):
                if l_idx > 0:
                    dphi = float(rng.uniform(-0.08, 0.06))
                    phi_cur = min(-0.06, phi_prev + dphi)
                r_link = r_base_f @ _rot_z(phi_cur)
                axis_l = r_link[:, 1]
                len_l = ph_len * (1.0 - 0.10 * l_idx)
                c_link = pivot + (0.5 * gap_j + 0.5 * len_l) * axis_l

                b_idx = len(centers_loc)
                centers_loc.append(c_link)
                rots_loc.append(r_link)
                extents_list.append((ph_t, len_l, ph_w))
                masses_list.append(_log_uniform(rng, 0.025, 0.10))

                local_a = np.array([0.0, -(0.5 * len_l + 0.5 * gap_j), 0.0], dtype=np.float64)
                if l_idx == 0:
                    local_b = pivot - centers_loc[0]
                    axis_b_vec = e_t
                    ref_b_vec = axis_l
                else:
                    r_parent = rots_loc[parent_body]
                    local_b = (pivot - centers_loc[parent_body]) @ r_parent
                    axis_b_vec = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                    # Express link's +y axis in parent's local frame so rest angle == 0.0
                    ref_b_vec = axis_l @ r_parent

                j_rev = RevoluteJoint(
                    body_a=[b_idx],
                    local_a=[local_a.tolist()],
                    axis_a=[[0.0, 0.0, 1.0]],
                    ref_a=[[0.0, 1.0, 0.0]],
                    stiffness=k_joint,
                    stiffness_axis=k_joint,
                    body_b=[parent_body],
                    local_b=[local_b.tolist()],
                    axis_b=[axis_b_vec.tolist()],
                    ref_b=[ref_b_vec.tolist()],
                    dtype=torch.float32,
                    device=dev,
                )
                lo_a = -float(rng.uniform(0.22, 0.36))
                hi_a = float(rng.uniform(0.70, 1.15))
                lim_r = JointLimit.for_revolute(j_rev, lower=lo_a, upper=hi_a, stiffness=k_lim, barrier="cubic")
                kp_r = _log_uniform(rng, 6.0, 65.0)
                kd_r = _log_uniform(rng, 0.15, 2.8)
                tau_r = _log_uniform(rng, 0.5, 4.2)
                srv_r = JointPDServo.for_revolute(
                    j_rev, target=0.0, kp=kp_r, kd=kd_r, prev_angle=0.0, dt=dt, tau_max=tau_r,
                )
                joints.extend([j_rev, lim_r, srv_r])
                joint_types.append("RevoluteJoint")
                kp_vals.append(kp_r)
                kd_vals.append(kd_r)
                tau_vals.append(tau_r)
                curl_goals.append(float(rng.uniform(0.20, 0.48)) * (1.0 - 0.12 * l_idx))
                reorient_deltas.append(finger_phase * (0.6 if l_idx == 0 else 1.0))

                if use_soft_pads and l_idx == links_per_finger - 1:
                    assert pad_cells is not None
                    # Place soft Tet pad on inward (-local_x) face of distal phalanx
                    pad_off_local = np.array([-(0.5 * ph_t + mount_gap + 0.5 * pad_t), 0.0, 0.0], dtype=np.float64)
                    v_p_loc, t_p_loc, ids_p = _build_cuboid_tet_np(
                        pad_cells, (pad_t, min(pad_len, len_l * 0.90), pad_w), pad_off_local,
                    )
                    v_p_hand = c_link[None, :] + v_p_loc @ r_link.T
                    tet_v_parts.append(v_p_hand)
                    tet_t_parts.append(t_p_loc + tet_v_offset)
                    # Bond outer (+local_x) face of Tet pad (ix == nx) to distal phalanx body b_idx
                    back_idx = ids_p[-1, :, :].reshape(-1)
                    bv_body_parts.extend([b_idx] * len(back_idx))
                    bv_local_parts.append(v_p_loc[back_idx])
                    bv_vidx_local_parts.append(back_idx + tet_v_offset)
                    tet_v_offset += v_p_loc.shape[0]

                pivot = c_link + (0.5 * len_l + 0.5 * gap_j) * axis_l
                parent_body = b_idx
                phi_prev = phi_cur

        # Free dynamic ABD rigid object (last ABD body)
        centers_loc.append(np.array([ecc_x, y_obj, ecc_z], dtype=np.float64))
        rots_loc.append(np.eye(3, dtype=np.float64))
        extents_list.append((ebx, eby, ebz))
        masses_list.append(_log_uniform(rng, 0.04, 0.25))

        n_bodies = len(centers_loc)
        num_links = n_fingers * links_per_finger
        centers_arr = np.asarray(centers_loc, dtype=np.float64)
        extents_arr = np.asarray(extents_list, dtype=np.float64)
        lengths_arr = np.maximum(0.5 * extents_arr.max(axis=1), 0.015)

        centers_w = centers_arr @ q_rot.T
        rots_w = np.stack([q_rot @ rl for rl in rots_loc], axis=0)
        q0 = _abd_nodes_from_poses(centers_w, rots_w, lengths_arr, dev)

        pinned = torch.zeros(n_bodies * 4, dtype=torch.bool, device=dev)
        pinned[:4] = True  # pin palm carrier (Body 0)

        kappa = torch.full((n_bodies,), _log_uniform(rng, 5.0e5, 6.0e6), dtype=torch.float32, device=dev)
        abd = ABDSystem(
            lengths=torch.as_tensor(lengths_arr, dtype=torch.float32, device=dev),
            masses=torch.as_tensor(masses_list, dtype=torch.float32, device=dev),
            extents=torch.as_tensor(extents_arr, dtype=torch.float32, device=dev),
            kappa=kappa,
            dt=dt,
            gravity=gravity,
            joints=joints,
            pinned=pinned,
            dtype=torch.float32,
            device=dev,
        )

        tet_sys: HeterogeneousTetSystem | None = None
        bv_couplings: list[BodyVertexCoupling] = []
        tet_e: float | None = None
        tet_nu: float | None = None
        if use_soft_pads and tet_v_parts:
            v_tet_hand = np.concatenate(tet_v_parts, axis=0)
            t_tet_np = np.concatenate(tet_t_parts, axis=0)
            v_tet_w = torch.as_tensor(v_tet_hand @ q_rot.T, dtype=torch.float32, device=dev).contiguous()
            t_tet = torch.as_tensor(t_tet_np, dtype=torch.int64, device=dev).contiguous()
            tet_e = _log_uniform(rng, 3.0e3, 7.0e4)
            tet_nu = float(rng.uniform(0.30, 0.48))
            mu_b = tet_e / (2.0 * (1.0 + tet_nu))
            lam_b = tet_e * tet_nu / ((1.0 + tet_nu) * (1.0 - 2.0 * tet_nu)) + mu_b
            hetero = _log_uniform(rng, 1.0, 3.5)
            scales = torch.as_tensor(hetero ** rng.uniform(-0.5, 0.5, size=t_tet.shape[0]), dtype=torch.float32, device=dev)
            tet_sys = HeterogeneousTetSystem(
                rest=v_tet_w,
                tets=t_tet,
                tet_mu=(mu_b * scales).contiguous(),
                tet_lam=(lam_b * scales).contiguous(),
                tet_density=torch.full((t_tet.shape[0],), _log_uniform(rng, 450.0, 1300.0), dtype=torch.float32, device=dev),
                pinned=torch.zeros(v_tet_w.shape[0], dtype=torch.bool, device=dev),
                dt=dt,
                gravity=gravity,
                has_ground=False,
            )
            abd_node_count = n_bodies * 4
            k_bond = _log_uniform(rng, 1.5e4, 1.0e5)
            bv_body_t = torch.as_tensor(bv_body_parts, dtype=torch.int64, device=dev)
            bv_local_t = torch.as_tensor(np.concatenate(bv_local_parts, axis=0), dtype=torch.float32, device=dev)
            bv_vidx_t = torch.as_tensor(np.concatenate(bv_vidx_local_parts, axis=0), dtype=torch.int64, device=dev) + abd_node_count
            bv_couplings.append(
                BodyVertexCoupling(
                    body_idx=bv_body_t,
                    local_a=bv_local_t,
                    vertex_idx=bv_vidx_t,
                    stiffness=torch.full((bv_body_t.shape[0],), k_bond, dtype=torch.float32, device=dev),
                )
            )

        surf_ipc = SurfaceIPCConfig(
            d_hat=d_hat,
            stiffness=ipc_k,
            barrier_eps=1e-2,
            friction=mu,
            friction_eps=1e-3,
            area_weighted=True,
            use_ee_mollifier=True,
            self_contact=False,
        )
        dat_q_rad = max(0.006, 3.5 * d_hat)
        system = CoupledSystem(
            name=f"train_hoi_multifinger_{derived_seed % 10_000_000}",
            dt=dt,
            device=dev,
            abd=abd,
            abd_x0=q0,
            tet=tet_sys,
            body_vertex_couplings=bv_couplings or None,
            surface_ipc=surf_ipc,
            abd_surface=ABDSurfaceMesh.from_boxes(abd.extents, subdivisions=1, dtype=torch.float64, device=dev),
            enable_rigid_dat=self.enable_rigid_dat,
            dat_query_radius=dat_q_rad,
            dat_gamma=self.dat_gamma,
            combination="hoi_multifinger_soft" if use_soft_pads else "hoi_multifinger_abd",
        )
        self._assert_zero_init_penetration(system, "multi_finger_articulated_manip")

        t_grasp = float(rng.uniform(0.16, 0.30))
        t_reorient = float(rng.uniform(0.32, 0.65))
        curl_goals_t = tuple(curl_goals)
        reorient_deltas_t = tuple(reorient_deltas)

        def target_schedule(t: float) -> list[tuple[float, float]]:
            s_g = min(1.0, max(0.0, t / max(t_grasp, 1e-4)))
            s_g = s_g * s_g * (3.0 - 2.0 * s_g)
            s_r = min(1.0, max(0.0, (t - 0.75 * t_grasp) / max(t_reorient, 1e-4)))
            s_r = s_r * s_r * (3.0 - 2.0 * s_r)
            return [(s_g * cg + s_r * rd, 0.0) for cg, rd in zip(curl_goals_t, reorient_deltas_t)]

        return self._finalize_sample(
            system=system,
            target_schedule=target_schedule,
            derived_seed=derived_seed,
            regime="multi_finger_articulated_manip",
            num_links=num_links,
            joint_types=tuple(joint_types),
            mu=mu,
            mu_band=mu_band,
            d_hat=d_hat,
            ipc_k=ipc_k,
            dt=dt,
            gravity=gravity,
            kp_vals=tuple(kp_vals),
            kd_vals=tuple(kd_vals),
            tau_vals=tuple(tau_vals),
            tet_e=tet_e,
            tet_nu=tet_nu,
            tet_cells=pad_cells,
            body_extents=tuple(extents_list),
            q_rot=q_rot,
            dat_query_radius=dat_q_rad,
            num_fingers=n_fingers,
        )

    # ------------------------------------------------------------------
    # Regime 6: Soft Tet fingertips + double-layer Cloth pinch, fold & release
    # ------------------------------------------------------------------
    def _build_soft_finger_cloth_pinch_release(
        self,
        rng: np.random.Generator,
        derived_seed: int,
        q_rot: np.ndarray,
        dt: float,
        d_hat: float,
        ipc_k: float,
        mu: float,
        mu_band: str,
        gravity: float,
    ) -> HOISample:
        dev = self.device
        clr = float(rng.uniform(2.6, 3.8)) * d_hat
        mount_gap = float(rng.uniform(2.0, 2.8)) * d_hat
        layer_gap = float(rng.uniform(2.6, 3.8)) * d_hat

        # Double-layer procedural cloth stack in local xz-plane (y = 0 and y = layer_gap)
        nx, nz = _HOI_CLOTH_LATTICES[int(rng.integers(0, len(_HOI_CLOTH_LATTICES)))]
        lx = float(rng.uniform(0.060, 0.105))
        lz = float(rng.uniform(0.050, 0.090))
        xs = np.linspace(-0.5 * lx, 0.5 * lx, nx, dtype=np.float64)
        zs = np.linspace(-0.5 * lz, 0.5 * lz, nz, dtype=np.float64)
        xx, zz = np.meshgrid(xs, zs, indexing="ij")
        v_bot_loc = np.stack((xx.ravel(), np.zeros(xx.size, dtype=np.float64), zz.ravel()), axis=-1)
        v_top_loc = v_bot_loc.copy()
        v_top_loc[:, 1] = layer_gap
        f_sheet = _grid_faces(nx - 1, nz - 1)
        nv_sheet = v_bot_loc.shape[0]
        v_cloth_loc = np.concatenate((v_bot_loc, v_top_loc), axis=0)
        f_cloth = np.concatenate((f_sheet, f_sheet + nv_sheet), axis=0)

        # Pin -x edge of bottom layer (and with 50% prob also top layer: anchored fold vs free peel)
        pin_cloth = np.zeros(2 * nv_sheet, dtype=bool)
        sheet_ids = np.arange(nv_sheet, dtype=np.int64).reshape(nx, nz)
        pin_cloth[sheet_ids[0, :]] = True
        if float(rng.random()) < 0.50:
            pin_cloth[nv_sheet + sheet_ids[0, :]] = True

        v_cloth_w = v_cloth_loc @ q_rot.T
        geom = ClothGeometry(
            rest=v_cloth_w,
            faces=f_cloth,
            initial=v_cloth_w,
            pin_mask=pin_cloth,
            kind="double_layer_sheet",
            metadata={"layers": 2, "nx": nx, "nz": nz},
        )
        tri_ke = _log_uniform(rng, 80.0, 500.0)
        tri_ka = tri_ke * float(rng.uniform(0.8, 1.4))
        edge_ke = _log_uniform(rng, 5.0e-5, 2.0e-3)
        cloth_mat = Material(
            density=_log_uniform(rng, 0.12, 0.45),
            tri_ke=tri_ke,
            tri_ka=tri_ka,
            edge_ke=edge_ke,
            friction=0.0,
        )
        cloth_phys = PhysicsConfig(
            dt=dt,
            gravity=gravity,
            body_contact_stiffness=0.0,
            cloth_contact_stiffness=0.0,
        )
        cloth_model = build_cloth_model(
            geom,
            material=cloth_mat,
            config=cloth_phys,
            pinned=pin_cloth,
            device=dev,
            dtype=torch.float32,
        )

        # Two opposing soft Neo-Hookean Tet fingertip pads strictly below & above the +x cloth edge
        pad_cells = _HOI_PAD_TET_CELLS[int(rng.integers(0, len(_HOI_PAD_TET_CELLS)))]
        pad_lx = float(rng.uniform(0.018, 0.028))
        pad_ty = float(rng.uniform(0.010, 0.016))
        pad_lz = float(rng.uniform(0.018, 0.028))
        x_pinch = 0.5 * lx - 0.5 * pad_lx - float(rng.uniform(0.002, 0.008))
        z_pinch = float(rng.uniform(-0.16, 0.16)) * lz

        c_pad_bot = np.array([x_pinch, -(clr + 0.5 * pad_ty), z_pinch], dtype=np.float64)
        c_pad_top = np.array([x_pinch, layer_gap + clr + 0.5 * pad_ty, z_pinch], dtype=np.float64)
        v_pb, t_pb, ids_pb = _build_cuboid_tet_np(pad_cells, (pad_lx, pad_ty, pad_lz), c_pad_bot)
        v_pt, t_pt, ids_pt = _build_cuboid_tet_np(pad_cells, (pad_lx, pad_ty, pad_lz), c_pad_top)
        nv_pad = v_pb.shape[0]
        v_tet_loc = np.concatenate((v_pb, v_pt), axis=0)
        t_tet_np = np.concatenate((t_pb, t_pt + nv_pad), axis=0)
        v_tet_w = torch.as_tensor(v_tet_loc @ q_rot.T, dtype=torch.float32, device=dev).contiguous()
        t_tet = torch.as_tensor(t_tet_np, dtype=torch.int64, device=dev).contiguous()

        youngs = _log_uniform(rng, 3.0e3, 7.0e4)
        poisson = float(rng.uniform(0.30, 0.48))
        mu_base = youngs / (2.0 * (1.0 + poisson))
        lam_base = youngs * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson)) + mu_base
        hetero = _log_uniform(rng, 1.0, 3.5)
        scales = torch.as_tensor(hetero ** rng.uniform(-0.5, 0.5, size=t_tet.shape[0]), dtype=torch.float32, device=dev)
        tet_sys = HeterogeneousTetSystem(
            rest=v_tet_w,
            tets=t_tet,
            tet_mu=(mu_base * scales).contiguous(),
            tet_lam=(lam_base * scales).contiguous(),
            tet_density=torch.full((t_tet.shape[0],), _log_uniform(rng, 450.0, 1300.0), dtype=torch.float32, device=dev),
            pinned=torch.zeros(v_tet_w.shape[0], dtype=torch.bool, device=dev),
            dt=dt,
            gravity=gravity,
            has_ground=False,
        )

        # ABD finger carriers + wrist stage (65% articulated 2-link RevoluteJoint fingers, 35% prismatic jaws)
        use_articulated = bool(rng.random() < 0.65)
        efx = pad_lx * float(rng.uniform(0.95, 1.12))
        efy = float(rng.uniform(0.010, 0.016))
        efz = pad_lz * float(rng.uniform(0.95, 1.12))
        y_f_bot = -(clr + pad_ty + mount_gap + 0.5 * efy)
        y_f_top = layer_gap + clr + pad_ty + mount_gap + 0.5 * efy

        ewx = float(rng.uniform(0.014, 0.022))
        ewy = (y_f_top - y_f_bot) + efy
        ewz = max(efz, pad_lz) * float(rng.uniform(0.95, 1.15))

        if use_articulated:
            j_gap = max(2.2 * d_hat, float(rng.uniform(0.004, 0.007)))
            epx = float(rng.uniform(0.018, 0.030))
            epy = efy * float(rng.uniform(0.88, 1.08))
            epz = efz * float(rng.uniform(0.88, 1.08))
            x_prox = x_pinch + 0.5 * efx + j_gap + 0.5 * epx
            x_wrist = max(0.5 * lx + clr, x_prox + 0.5 * epx + j_gap) + 0.5 * ewx
            centers_loc = np.array(
                [
                    [x_wrist, 0.5 * layer_gap, z_pinch],  # 0: wrist lift/fold stage
                    [x_prox, y_f_bot, z_pinch],           # 1: bottom proximal phalanx
                    [x_pinch, y_f_bot, z_pinch],          # 2: bottom distal phalanx (pad backing)
                    [x_prox, y_f_top, z_pinch],           # 3: top proximal phalanx
                    [x_pinch, y_f_top, z_pinch],          # 4: top distal phalanx (pad backing)
                ],
                dtype=np.float64,
            )
            extents_list = [(ewx, ewy, ewz), (epx, epy, epz), (efx, efy, efz), (epx, epy, epz), (efx, efy, efz)]
            m_prox = _log_uniform(rng, 0.05, 0.18)
            m_dist = _log_uniform(rng, 0.04, 0.16)
            masses_arr = np.array(
                [_log_uniform(rng, 0.20, 0.80), m_prox, m_dist, m_prox, m_dist],
                dtype=np.float64,
            )
            bot_dist_body, top_dist_body = 2, 4
        else:
            x_wrist = max(0.5 * lx, x_pinch + 0.5 * max(efx, pad_lx)) + clr + 0.5 * ewx
            centers_loc = np.array(
                [
                    [x_wrist, 0.5 * layer_gap, z_pinch],  # 0: wrist lift/fold stage
                    [x_pinch, y_f_bot, z_pinch],          # 1: bottom finger backing
                    [x_pinch, y_f_top, z_pinch],          # 2: top finger backing
                ],
                dtype=np.float64,
            )
            extents_list = [(ewx, ewy, ewz), (efx, efy, efz), (efx, efy, efz)]
            masses_arr = np.array(
                [_log_uniform(rng, 0.20, 0.80), _log_uniform(rng, 0.06, 0.25), _log_uniform(rng, 0.06, 0.25)],
                dtype=np.float64,
            )
            bot_dist_body, top_dist_body = 1, 2

        n_abd_bodies = len(extents_list)
        extents_arr = np.asarray(extents_list, dtype=np.float64)
        lengths_arr = np.maximum(0.5 * extents_arr.max(axis=1), 0.015)

        centers_w = centers_loc @ q_rot.T
        rots_w = np.broadcast_to(q_rot[None, :, :], (n_abd_bodies, 3, 3)).copy()
        q0 = _abd_nodes_from_poses(centers_w, rots_w, lengths_arr, dev)
        pinned = torch.zeros(4 * n_abd_bodies, dtype=torch.bool, device=dev)

        k_joint = _log_uniform(rng, 2.0e4, 1.5e5)
        k_lim = _log_uniform(rng, 1.5e4, 8.0e4)
        joints: list = []
        joint_types: list[str] = []
        kp_vals: list[float] = []
        kd_vals: list[float] = []
        tau_vals: list[float] = []

        # Wrist lift-and-fold PrismaticJoint (Body 0 -> world along tilted fold axis)
        fold_tilt = float(rng.uniform(0.08, 0.45))
        u_fold_loc = np.array([-math.sin(fold_tilt), math.cos(fold_tilt), 0.0], dtype=np.float64)
        u_ref_loc = np.array([math.cos(fold_tilt), math.sin(fold_tilt), 0.0], dtype=np.float64)
        w_anc_0 = (centers_loc[0] @ q_rot.T).astype(np.float32)
        w_ax_0 = (u_fold_loc @ q_rot.T).astype(np.float32)
        w_ref_0 = (u_ref_loc @ q_rot.T).astype(np.float32)
        j_lift = PrismaticJoint(
            body_a=[0],
            local_a=[[0.0, 0.0, 0.0]],
            axis_a=[u_fold_loc.tolist()],
            ref_a=[u_ref_loc.tolist()],
            stiffness=k_joint,
            stiffness_rot=k_joint,
            world_b=w_anc_0[None, :],
            world_axis_b=w_ax_0[None, :],
            world_ref_b=w_ref_0[None, :],
            dtype=torch.float32,
            device=dev,
        )
        fold_hi = float(rng.uniform(0.040, 0.085))
        lim_lift = JointLimit.for_prismatic(j_lift, lower=-0.015, upper=fold_hi, stiffness=k_lim, barrier="cubic")
        kp_l = _log_uniform(rng, 1.5e2, 2.0e3)
        kd_l = _log_uniform(rng, 2.0, 28.0)
        tau_l = _log_uniform(rng, 4.0, 25.0)
        srv_lift = JointPDServo.for_prismatic(j_lift, target=0.0, kp=kp_l, kd=kd_l, prev_stroke=0.0, dt=dt, tau_max=tau_l)
        joints.extend([j_lift, lim_lift, srv_lift])
        joint_types.append("PrismaticJoint")
        kp_vals.append(kp_l)
        kd_vals.append(kd_l)
        tau_vals.append(tau_l)

        if use_articulated:
            # Two articulated 2-link RevoluteJoint opposing fingers (MCP + DIP per finger):
            # Bottom finger axis=(0,0,-1) & top finger axis=(0,0,+1) so theta_mcp > 0 closes symmetrically onto cloth.
            mcp_x = 0.5 * (x_prox + 0.5 * epx + x_wrist - 0.5 * ewx)
            dip_x = 0.5 * (x_pinch + 0.5 * efx + x_prox - 0.5 * epx)
            for prox_b, dist_b, y_f, az in ((1, 2, y_f_bot, -1.0), (3, 4, y_f_top, +1.0)):
                hinge_mcp = np.array([mcp_x, y_f, z_pinch], dtype=np.float64)
                hinge_dip = np.array([dip_x, y_f, z_pinch], dtype=np.float64)
                ax_z = [0.0, 0.0, az]
                j_mcp = RevoluteJoint(
                    body_a=[prox_b],
                    local_a=[(hinge_mcp - centers_loc[prox_b]).tolist()],
                    axis_a=[ax_z],
                    stiffness=k_joint,
                    stiffness_axis=0.75 * k_joint,
                    body_b=[0],
                    local_b=[(hinge_mcp - centers_loc[0]).tolist()],
                    axis_b=[ax_z],
                    dtype=torch.float32,
                    device=dev,
                )
                lim_mcp = JointLimit.for_revolute(
                    j_mcp,
                    lower=-float(rng.uniform(0.35, 0.55)),
                    upper=float(rng.uniform(0.28, 0.52)),
                    stiffness=k_lim,
                    barrier="cubic",
                )
                kp_m = _log_uniform(rng, 20.0, 140.0)
                kd_m = _log_uniform(rng, 0.4, 3.5)
                tau_m = _log_uniform(rng, 1.2, 7.0)
                srv_mcp = JointPDServo.for_revolute(j_mcp, target=0.0, kp=kp_m, kd=kd_m, prev_angle=0.0, dt=dt, tau_max=tau_m)
                joints.extend([j_mcp, lim_mcp, srv_mcp])
                joint_types.append("RevoluteJoint")
                kp_vals.append(kp_m)
                kd_vals.append(kd_m)
                tau_vals.append(tau_m)

                j_dip = RevoluteJoint(
                    body_a=[dist_b],
                    local_a=[(hinge_dip - centers_loc[dist_b]).tolist()],
                    axis_a=[ax_z],
                    stiffness=k_joint,
                    stiffness_axis=0.75 * k_joint,
                    body_b=[prox_b],
                    local_b=[(hinge_dip - centers_loc[prox_b]).tolist()],
                    axis_b=[ax_z],
                    dtype=torch.float32,
                    device=dev,
                )
                lim_dip = JointLimit.for_revolute(
                    j_dip,
                    lower=-float(rng.uniform(0.35, 0.55)),
                    upper=float(rng.uniform(0.25, 0.45)),
                    stiffness=k_lim,
                    barrier="cubic",
                )
                kp_d = _log_uniform(rng, 16.0, 110.0)
                kd_d = _log_uniform(rng, 0.3, 2.8)
                tau_d = _log_uniform(rng, 0.9, 5.5)
                srv_dip = JointPDServo.for_revolute(j_dip, target=0.0, kp=kp_d, kd=kd_d, prev_angle=0.0, dt=dt, tau_max=tau_d)
                joints.extend([j_dip, lim_dip, srv_dip])
                joint_types.append("RevoluteJoint")
                kp_vals.append(kp_d)
                kd_vals.append(kd_d)
                tau_vals.append(tau_d)
        else:
            # Opposing prismatic pinch fingers (Body 1 moves +y, Body 2 moves -y relative to Body 0)
            for j_idx, sign in ((1, +1.0), (2, -1.0)):
                rel_b = centers_loc[j_idx] - centers_loc[0]
                j_f = PrismaticJoint(
                    body_a=[j_idx],
                    local_a=[[0.0, 0.0, 0.0]],
                    axis_a=[[0.0, sign, 0.0]],
                    stiffness=k_joint,
                    stiffness_rot=k_joint,
                    body_b=[0],
                    local_b=[rel_b.tolist()],
                    axis_b=[[0.0, sign, 0.0]],
                    dtype=torch.float32,
                    device=dev,
                )
                lim_f = JointLimit.for_prismatic(
                    j_f,
                    lower=-float(rng.uniform(0.010, 0.020)),
                    upper=float(rng.uniform(0.014, 0.032)),
                    stiffness=k_lim,
                    barrier="cubic",
                )
                kp_f = _log_uniform(rng, 1.2e2, 1.6e3)
                kd_f = _log_uniform(rng, 1.5, 20.0)
                tau_f = _log_uniform(rng, 2.0, 14.0)
                srv_f = JointPDServo.for_prismatic(j_f, target=0.0, kp=kp_f, kd=kd_f, prev_stroke=0.0, dt=dt, tau_max=tau_f)
                joints.extend([j_f, lim_f, srv_f])
                joint_types.append("PrismaticJoint")
                kp_vals.append(kp_f)
                kd_vals.append(kd_f)
                tau_vals.append(tau_f)

        kappa = torch.full((n_abd_bodies,), _log_uniform(rng, 5.0e5, 6.0e6), dtype=torch.float32, device=dev)
        abd = ABDSystem(
            lengths=torch.as_tensor(lengths_arr, dtype=torch.float32, device=dev),
            masses=torch.as_tensor(masses_arr, dtype=torch.float32, device=dev),
            extents=torch.as_tensor(extents_arr, dtype=torch.float32, device=dev),
            kappa=kappa,
            dt=dt,
            gravity=gravity,
            joints=joints,
            pinned=pinned,
            dtype=torch.float32,
            device=dev,
        )

        # Bond outer y-faces of bottom & top Tet pads to distal ABD finger carriers
        abd_node_count = 4 * n_abd_bodies
        back_b_idx = ids_pb[:, 0, :].reshape(-1)   # iy == 0 (bottom face of bottom pad)
        back_t_idx = ids_pt[:, -1, :].reshape(-1)  # iy == ny (top face of top pad)
        local_a_b = v_pb[back_b_idx] - centers_loc[bot_dist_body][None, :]
        local_a_t = v_pt[back_t_idx] - centers_loc[top_dist_body][None, :]
        bv_body = torch.cat(
            (
                torch.full((len(back_b_idx),), bot_dist_body, dtype=torch.int64, device=dev),
                torch.full((len(back_t_idx),), top_dist_body, dtype=torch.int64, device=dev),
            ),
            dim=0,
        )
        bv_local = torch.as_tensor(np.concatenate((local_a_b, local_a_t), axis=0), dtype=torch.float32, device=dev)
        bv_vidx = torch.cat(
            (
                torch.as_tensor(back_b_idx, dtype=torch.int64, device=dev) + abd_node_count,
                torch.as_tensor(back_t_idx + nv_pad, dtype=torch.int64, device=dev) + abd_node_count,
            ),
            dim=0,
        )
        k_bond = _log_uniform(rng, 1.5e4, 1.0e5)
        bv_coupling = BodyVertexCoupling(
            body_idx=bv_body,
            local_a=bv_local,
            vertex_idx=bv_vidx,
            stiffness=torch.full((bv_body.shape[0],), k_bond, dtype=torch.float32, device=dev),
        )

        surf_ipc = SurfaceIPCConfig(
            d_hat=d_hat,
            stiffness=ipc_k,
            barrier_eps=1e-2,
            friction=mu,
            friction_eps=1e-3,
            area_weighted=True,
            use_ee_mollifier=True,
            self_contact=True,
        )
        dat_q_rad = max(0.006, 3.5 * d_hat)
        system = CoupledSystem(
            name=f"train_hoi_cloth_pinch_{derived_seed % 10_000_000}",
            dt=dt,
            device=dev,
            abd=abd,
            abd_x0=q0,
            tet=tet_sys,
            cloth_model=cloth_model,
            body_vertex_couplings=[bv_coupling],
            surface_ipc=surf_ipc,
            abd_surface=ABDSurfaceMesh.from_boxes(abd.extents, subdivisions=1, dtype=torch.float64, device=dev),
            enable_rigid_dat=self.enable_rigid_dat,
            dat_query_radius=dat_q_rad,
            dat_gamma=self.dat_gamma,
            combination="hoi_soft_finger_cloth_art" if use_articulated else "hoi_soft_finger_cloth",
        )
        self._assert_zero_init_penetration(system, "soft_finger_cloth_pinch_release")

        # 3-phase pinch -> lift/fold -> release & retract schedule
        fold_goal = float(rng.uniform(0.022, min(0.055, fold_hi * 0.90)))
        t_pinch = float(rng.uniform(0.10, 0.20))
        t_fold = float(rng.uniform(0.18, 0.34))
        t_release = float(rng.uniform(0.12, 0.22))

        if use_articulated:
            mcp_close = float(rng.uniform(0.16, 0.30))
            mcp_open = -float(rng.uniform(0.22, 0.42))
            dip_ratio = -float(rng.uniform(0.60, 0.85))
            dip_open = -float(rng.uniform(0.06, 0.16))

            def target_schedule(t: float) -> list[tuple[float, float]]:
                s_p = min(1.0, max(0.0, t / max(t_pinch, 1e-4)))
                s_p = s_p * s_p * (3.0 - 2.0 * s_p)
                s_f = min(1.0, max(0.0, (t - 0.80 * t_pinch) / max(t_fold, 1e-4)))
                s_f = s_f * s_f * (3.0 - 2.0 * s_f)
                s_rel = min(1.0, max(0.0, (t - 0.80 * t_pinch - t_fold) / max(t_release, 1e-4)))
                s_rel = s_rel * s_rel * (3.0 - 2.0 * s_rel)
                th_mcp = (1.0 - s_rel) * (s_p * mcp_close) + s_rel * mcp_open
                th_dip = (1.0 - s_rel) * (s_p * mcp_close * dip_ratio) + s_rel * dip_open
                return [
                    (s_f * fold_goal, 0.0),
                    (th_mcp, 0.0),
                    (th_dip, 0.0),
                    (th_mcp, 0.0),
                    (th_dip, 0.0),
                ]
        else:
            pinch_goal = clr + 0.5 * layer_gap + float(rng.uniform(0.001, 0.004))
            retract_goal = -float(rng.uniform(0.003, 0.007))

            def target_schedule(t: float) -> list[tuple[float, float]]:
                s_p = min(1.0, max(0.0, t / max(t_pinch, 1e-4)))
                s_p = s_p * s_p * (3.0 - 2.0 * s_p)
                s_f = min(1.0, max(0.0, (t - 0.80 * t_pinch) / max(t_fold, 1e-4)))
                s_f = s_f * s_f * (3.0 - 2.0 * s_f)
                s_rel = min(1.0, max(0.0, (t - 0.80 * t_pinch - t_fold) / max(t_release, 1e-4)))
                s_rel = s_rel * s_rel * (3.0 - 2.0 * s_rel)
                finger_stroke = (1.0 - s_rel) * (s_p * pinch_goal) + s_rel * retract_goal
                return [(s_f * fold_goal, 0.0), (finger_stroke, 0.0), (finger_stroke, 0.0)]

        return self._finalize_sample(
            system=system,
            target_schedule=target_schedule,
            derived_seed=derived_seed,
            regime="soft_finger_cloth_pinch_release",
            num_links=n_abd_bodies,
            joint_types=tuple(joint_types),
            mu=mu,
            mu_band=mu_band,
            d_hat=d_hat,
            ipc_k=ipc_k,
            dt=dt,
            gravity=gravity,
            kp_vals=tuple(kp_vals),
            kd_vals=tuple(kd_vals),
            tau_vals=tuple(tau_vals),
            tet_e=youngs,
            tet_nu=poisson,
            tet_cells=pad_cells,
            body_extents=tuple(extents_list),
            q_rot=q_rot,
            dat_query_radius=dat_q_rad,
            cloth_layers=2,
            cloth_lattice=(nx, nz),
            num_fingers=2,
        )

    @staticmethod
    def _assert_zero_init_penetration(system: CoupledSystem, regime: str) -> None:
        n_inter = system.count_surface_intersections(system.initial_positions)
        if n_inter != 0:
            raise RuntimeError(f"HOI procedural sample ({regime}) initialized with {n_inter} surface intersections")

    @staticmethod
    def _finalize_sample(
        *,
        system: CoupledSystem,
        target_schedule: Callable[[float], list[tuple[float, float]]],
        derived_seed: int,
        regime: str,
        num_links: int,
        joint_types: tuple[str, ...],
        mu: float,
        mu_band: str,
        d_hat: float,
        ipc_k: float,
        dt: float,
        gravity: float,
        kp_vals: tuple[float, ...],
        kd_vals: tuple[float, ...],
        tau_vals: tuple[float, ...],
        tet_e: float | None,
        tet_nu: float | None,
        tet_cells: tuple[int, int, int] | None,
        body_extents: tuple[tuple[float, float, float], ...],
        q_rot: np.ndarray,
        dat_query_radius: float,
        cloth_layers: int = 0,
        cloth_lattice: tuple[int, int] | None = None,
        num_fingers: int = 0,
    ) -> HOISample:
        assert system.abd is not None
        servos_f32 = tuple(j for j in system.abd.joints if isinstance(j, JointPDServo))
        servos_f64 = (
            tuple(j for j in system._abd_f64.joints if isinstance(j, JointPDServo))
            if system._abd_f64 is not None
            else ()
        )
        limits_f32 = tuple(j for j in system.abd.joints if isinstance(j, JointLimit))
        meta = HOISampleMeta(
            seed_domain=HOI_TRAIN_SEED_DOMAIN,
            derived_seed=derived_seed,
            regime=regime,
            num_links=num_links,
            num_abd_bodies=system.abd.num_bodies,
            has_tet=system.tet is not None,
            joint_types=joint_types,
            num_limits=len(limits_f32),
            num_servos=len(servos_f32),
            mu=mu,
            mu_band=mu_band,
            d_hat=d_hat,
            ipc_stiffness=ipc_k,
            dt=dt,
            gravity=gravity,
            kp_values=kp_vals,
            kd_values=kd_vals,
            tau_max_values=tau_vals,
            tet_youngs_modulus=tet_e,
            tet_poisson_ratio=tet_nu,
            tet_cells=tet_cells,
            body_extents=body_extents,
            rot_so3=q_rot.copy(),
            has_cloth=system.cloth_model is not None,
            cloth_layers=int(cloth_layers),
            cloth_lattice=cloth_lattice,
            num_fingers=int(num_fingers),
        )
        return HOISample(
            system=system,
            servos_f32=servos_f32,
            servos_f64=servos_f64,
            limits_f32=limits_f32,
            target_schedule=target_schedule,
            meta=meta,
            dat_query_radius=dat_query_radius,
        )


@dataclass
class _HOIEpisode:
    sample: HOISample
    graph: MeshGraph
    positions: torch.Tensor
    velocity: torch.Tensor
    candidate: torch.Tensor
    inertial: torch.Tensor
    history: History
    frame: int
    iteration: int
    budget: int
    horizon: int
    amg_cache: SAAMGStateCache | None = None
    cached_start_eval: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None
    cached_joint_pack: DynamicContactPack | None = None


class HOIManipFamilyAdapter:
    """Procedural HOI dynamic rigid-deformable contact + joint-limit/PD servo training adapter.

    Integrates seamlessly into the multi-physics generalist trainer with:
      * Unified two-way :math:`C^2` surface IPC + wide-range Coulomb friction :math:`\\mu \\in [0.05, 0.80]`;
      * Anti-rotational-lock rigid-consistent DAT with tangent-projected STE and waste penalty;
      * Anisotropic 3x3 energy-metric Hessian loss preconditioning (``precond_grad_sym3x3``);
      * Balanced local + terminal telescoping BPTT unroll and optional Galerkin Neural Krylov co-training.
    """

    name = "hoi_manip"

    def __init__(
        self,
        network: LearnedOptimizer,
        device: torch.device,
        *,
        pool_size: int,
        batch_size: int,
        unroll_steps: int,
        grad_norm_mode: str,
        grad_asinh_scale: float,
        seed: int,
        loss_mode: str = "precond_3x3_h025",
        dat_unproj_weight: float = 0.15,
        dat_waste_weight: float = 0.08,
        dat_gamma: float = 0.85,
        use_rigid_dat: bool = True,
        krylov_cotrain: bool = False,
        use_dynamic_contact_amg: bool = False,
        bptt_unroll: bool = True,
        iteration_budgets: tuple[int, ...] = (10, 15, 25),
        max_verts: int = 0,
        sync_k_steps: bool = True,
        joint_pack_refresh: int = 2,
    ) -> None:
        if pool_size < 1 or batch_size < 1 or unroll_steps < 1:
            raise ValueError("pool_size, batch_size, and unroll_steps must be positive")
        if loss_mode not in HOI_VALID_LOSS_MODES:
            raise ValueError(f"Unknown hoi_manip loss_mode: {loss_mode!r}")
        if grad_norm_mode not in ("l2", "asinh"):
            raise ValueError(f"Unknown grad_norm_mode: {grad_norm_mode!r}")

        self.network = network
        self.device = torch.device(device)
        self.batch_size = min(int(batch_size), int(pool_size))
        self.max_verts = int(max_verts)
        self.unroll_steps = int(unroll_steps)
        self.sync_k_steps = bool(sync_k_steps)
        self.joint_pack_refresh = max(1, int(joint_pack_refresh))
        self.grad_norm_mode = grad_norm_mode
        self.grad_asinh_scale = float(grad_asinh_scale)
        self.loss_mode = loss_mode
        self.dat_unproj_weight = float(dat_unproj_weight)
        self.dat_waste_weight = float(dat_waste_weight)
        self.dat_gamma = float(dat_gamma)
        self.use_rigid_dat = bool(use_rigid_dat)
        self.krylov_cotrain = bool(krylov_cotrain)
        self.use_dynamic_contact_amg = bool(use_dynamic_contact_amg)
        self.bptt_unroll = bool(bptt_unroll)
        self.iteration_budgets = tuple(int(b) for b in iteration_budgets)

        self.rng = np.random.default_rng(seed)
        self.sampler = HOICurriculumSampler(
            seed=seed,
            device=self.device,
            dat_gamma=self.dat_gamma,
            enable_rigid_dat=self.use_rigid_dat,
        )
        self._sample_counter = 0
        self.resets = 0
        self.episodes = [self._make_episode(0) for _ in range(pool_size)]

    @torch.no_grad()
    def _make_episode(self, step: int) -> _HOIEpisode:
        idx = self._sample_counter
        self._sample_counter += 1
        sample = self.sampler.sample(idx)
        sys = sample.system

        pos = sys.initial_positions.clone()
        vel = sys.initial_velocity.clone()
        sample.step_servo_prev(pos)
        sample.update_targets(sys.dt)

        inert = pos + sys.dt * vel
        if bool(sys.pinned.any()):
            inert[sys.pinned] = pos[sys.pinned]
        cand = inert.clone()
        if self.use_rigid_dat and sys.rigid_dat is not None:
            cand = _project_hoi_dat(sys, cand, pos)
            if bool(sys.pinned.any()):
                cand[sys.pinned] = pos[sys.pinned]

        _, _, h0 = eval_hoi_system(sys, pos, inert, pos, need_energy=False, need_grad=False, need_hess=True)
        assert h0 is not None
        if not bool(torch.isfinite(h0).all()) or not bool((h0[:, :3] > 0.0).all()):
            raise RuntimeError(f"Non-finite or non-SPD initial HOI Hessian in {sys.name}")

        v_stiff = h0[:, :3].sum(dim=-1).clamp_min(1e-6)
        graph = build_foundation_graph(
            sys.adjacency,
            sys.num_nodes,
            multigrid=bool(self.network.multigrid),
            coarse_levels=cast(int, self.network.coarse_levels),
            coarsen_mode=str(getattr(self.network, "coarsen_mode", "stiffness_amg")),
            target_coarsen_ratio=cast(float, self.network.target_coarsen_ratio),
            vertex_stiffness=v_stiff,
            amg_ratio_threshold=cast(float, self.network.amg_ratio_threshold),
        )
        hist = self.network.initial_history(pos[None])
        horizons = (2, 4, 8, 16, 24)
        cnt = min(1 + step // 1500, len(horizons))
        horizon = horizons[int(self.rng.integers(0, cnt))]
        budget = self.iteration_budgets[int(self.rng.integers(0, len(self.iteration_budgets)))]
        return _HOIEpisode(
            sample=sample,
            graph=graph,
            positions=pos,
            velocity=vel,
            candidate=cand,
            inertial=inert,
            history=hist,
            frame=0,
            iteration=0,
            budget=budget,
            horizon=horizon,
            amg_cache=SAAMGStateCache() if self.use_dynamic_contact_amg else None,
        )

    def _reset(self, slot: int, step: int) -> None:
        self.episodes[slot] = self._make_episode(step)
        self.resets += 1

    def _eval_group(
        self,
        group: list[_HOIEpisode],
        sizes: list[int],
        x_cat: torch.Tensor,
        *,
        need_hess: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        e_list: list[torch.Tensor] = []
        g_list: list[torch.Tensor] = []
        h_list: list[torch.Tensor] = []
        off = 0
        for ep, sz in zip(group, sizes):
            x_sl = x_cat[off : off + sz]
            off += sz
            e_i, g_i, h_i = eval_hoi_system(
                ep.sample.system,
                x_sl, ep.inertial, ep.positions,
                need_energy=True, need_grad=True, need_hess=need_hess,
            )
            assert e_i is not None and g_i is not None
            e_list.append(e_i.reshape(()))
            g_list.append(g_i)
            if need_hess:
                assert h_i is not None
                h_list.append(h_i)
        energies = torch.stack(e_list, dim=0)
        grads = torch.cat(g_list, dim=0)
        hess6 = torch.cat(h_list, dim=0) if need_hess else None
        return energies, grads, hess6

    def forward_loss(self, step: int) -> tuple[torch.Tensor | None, FamilyStats]:
        net = self.network
        selected = _select_episodes(
            self.rng,
            [ep.sample.system.num_nodes for ep in self.episodes],
            self.batch_size,
            self.max_verts,
        )
        group = [self.episodes[i] for i in selected]
        sizes = [ep.sample.system.num_nodes for ep in group]
        lengths = torch.tensor(sizes, dtype=torch.int64, device=self.device)
        node_ids = torch.repeat_interleave(
            torch.arange(len(sizes), device=self.device, dtype=torch.int64),
            lengths,
            output_size=sum(sizes),
        )

        cand = torch.cat([ep.candidate for ep in group], dim=0).detach()
        ep_pos_cat = torch.cat([ep.positions for ep in group], dim=0).detach()
        pinned = torch.cat([ep.sample.system.pinned for ep in group], dim=0)
        pin_mask = pinned[:, None]
        inertia_diag = torch.cat([ep.sample.system.inertia_diag for ep in group], dim=0).detach()
        graph = join_graphs([ep.graph for ep in group])

        last_grad = torch.cat([ep.history.last_gradient[0] for ep in group]).detach()
        last_upd = torch.cat([ep.history.last_update[0] for ep in group]).detach()
        log_scale = torch.cat([ep.history.log_scale for ep in group]).detach()
        has_latent = getattr(net, "latent_dim", 0) > 0
        latent = (
            torch.cat([val[0] for ep in group if (val := ep.history.latent) is not None]).detach()
            if has_latent
            else None
        )

        need_hess = getattr(net, "hessian_features", "none") != "none"
        krylov_dim = int(getattr(net, "krylov_dim", 0))
        krylov_pre_res = bool(getattr(net, "krylov_pre_residual", False))
        krylov_res_enc = bool(getattr(net, "krylov_res_encoder", False))
        use_krylov = self.krylov_cotrain and krylov_dim > 0
        need_loss_hess = self.loss_mode != "global"
        need_any_hess = need_hess or need_loss_hess or use_krylov or self.use_dynamic_contact_amg

        # When use_dynamic_contact_amg=True, keep a per-episode secant ring buffer for L-BFGS parity
        use_ring_buf = use_krylov or (self.use_dynamic_contact_amg and krylov_dim > 0)
        krylov_ring = (
            KrylovRingBatch(
                sizes,
                krylov_dim,
                self.device,
                histories=[ep.history for ep in group],
                has_hist_flags=[ep.iteration > 0 for ep in group],
            )
            if use_ring_buf
            else None
        )

        k_steps = min(self.unroll_steps, min(max(1, ep.budget - ep.iteration) for ep in group))
        k_steps = _sync_ddp_k_steps(k_steps, self.device, self.sync_k_steps)
        weights = _unroll_weights(k_steps, "linear")
        dat_max_ls = min(math.log(max(0.5 * self.dat_gamma * ep.sample.dat_query_radius, 1e-4)) for ep in group)

        def _precond(g_in: torch.Tensor, h6_in: torch.Tensor | None) -> torch.Tensor:
            return precond_grad_for_mode(g_in, h6_in, self.loss_mode, pinned=pinned)

        with torch.no_grad():
            # Reuse cached k=0 evaluation for continuing episodes whose candidate did not reset/advance frame.
            e_list_0: list[torch.Tensor] = []
            g_list_0: list[torch.Tensor] = []
            h_list_0: list[torch.Tensor] = []
            off_0 = 0
            for ep, sz in zip(group, sizes):
                x_sl = cand[off_0 : off_0 + sz]
                off_0 += sz
                ce = ep.cached_start_eval
                if ce is not None and (not need_any_hess or ce[2] is not None):
                    e_i, g_i, h_i = ce
                    ep.cached_start_eval = None
                else:
                    e_i, g_i, h_i = eval_hoi_system(
                        ep.sample.system,
                        x_sl, ep.inertial, ep.positions,
                        need_energy=True, need_grad=True, need_hess=need_any_hess,
                    )
                assert e_i is not None and g_i is not None
                e_list_0.append(e_i.reshape(()))
                g_list_0.append(g_i)
                if need_any_hess:
                    assert h_i is not None
                    h_list_0.append(h_i)
            e_start = torch.stack(e_list_0, dim=0)
            grad = torch.cat(g_list_0, dim=0)
            hess6 = torch.cat(h_list_0, dim=0) if need_any_hess else None

        e_prev = e_start
        monotone_hits_t = torch.zeros((), dtype=torch.int64, device=self.device)
        monotone_total = 0
        clip_frac_sum_t = torch.zeros((), dtype=torch.float32, device=self.device)
        clip_frac_cnt = 0
        total_loss: torch.Tensor | None = None
        after = e_start
        proposal_grad = grad
        raw_grad = last_grad
        actual_step = last_upd
        next_log_scale = log_scale
        next_latent = latent
        episode_ok = torch.ones(len(selected), dtype=torch.bool, device=self.device)
        free_cnt_f = (~pinned).sum().clamp_min(1).float()

        for k in range(k_steps):
            true_raw_grad = grad.masked_fill(pin_mask, 0.0)
            grad_for_net = grad
            krylov_g_rem_packed: torch.Tensor | None = None
            k_state = None
            if krylov_ring is not None:
                grad_for_net, krylov_g_rem_packed, k_state = krylov_ring.prepare_step(
                    k,
                    true_raw_grad,
                    last_grad,
                    last_upd,
                    hess6,
                    pin_mask,
                    node_ids,
                    krylov_pre_res=krylov_pre_res,
                    krylov_res_enc=krylov_res_enc,
                )
            updates, next_log_scale, next_latent, _raw_net_grad = _net_step_packed(
                net,
                grad_for_net,
                last_grad,
                last_upd,
                log_scale,
                latent,
                pinned,
                lengths,
                node_ids,
                graph,
                hess6 if need_hess else None,
                inertia_diag if need_hess else None,
                grad_scale=cand.new_tensor(weights[k] / max(1, len(selected))),
                positions=cand.detach(),
                krylov_g_rem=krylov_g_rem_packed,
            )
            raw_grad = true_raw_grad if krylov_ring is not None else _raw_net_grad
            if self.use_rigid_dat:
                next_log_scale = next_log_scale.clamp_max(dat_max_ls)
            updates_free = updates.masked_fill(pin_mask, 0.0)
            if self.use_dynamic_contact_amg and hess6 is not None:
                nn_res_scale = float(getattr(net, "sa_amg_nn_residual", 0.5))
                if nn_res_scale <= 0.0:
                    nn_res_scale = 0.5
                amg_slices: list[torch.Tensor] = []
                off_amg = 0
                for ep_idx, (ep, sz) in enumerate(zip(group, sizes)):
                    sl_e = slice(off_amg, off_amg + sz)
                    off_amg += sz
                    sys_e = ep.sample.system
                    c_sl = cand.detach()[sl_e]
                    g_sl = true_raw_grad[sl_e]
                    h_sl = hess6[sl_e]
                    m_sl = inertia_diag[sl_e]
                    p_sl = pinned[sl_e]
                    u_sl = updates_free[sl_e]
                    if ep.amg_cache is None:
                        ep.amg_cache = SAAMGStateCache()
                    cpack_e: DynamicContactPack | None = None
                    if sys_e.surface_ipc_engine is not None and sys_e.surface_ipc_config is not None and sys_e.surface_ipc_config.stiffness > 0.0:
                        cpack_e = extract_surface_ipc_contact_pack(
                            sys_e.surface_ipc_engine,
                            c_sl,
                            ep.positions,
                            abd_contact_h12=sys_e.last_abd_contact_hess12,
                            include_abd_h12=True,
                        )
                    if sys_e.abd is not None and getattr(sys_e.abd, "joints", ()):
                        refresh_j = (
                            ep.cached_joint_pack is None
                            or k == 0
                            or (ep.iteration + k == 0)
                            or (k % self.joint_pack_refresh == 0)
                        )
                        if refresh_j:
                            abd_sl = sys_e.slices["abd"].sl
                            ep.cached_joint_pack = extract_abd_joint_contact_pack(
                                sys_e.abd,
                                c_sl[abd_sl],
                                node_offset=int(abd_sl.start or 0),
                            )
                        cpack_e = merge_contact_packs(cpack_e, ep.cached_joint_pack)
                    if krylov_ring is not None:
                        s_e, y_e, v_e, ptr_e = krylov_ring.extract_episode_state(ep_idx, sz)
                    else:
                        m_e = max(krylov_dim, 4)
                        s_e = torch.zeros((m_e, sz, 3), dtype=torch.float64, device=self.device)
                        y_e = torch.zeros((m_e, sz, 3), dtype=torch.float64, device=self.device)
                        v_e = torch.zeros((m_e,), dtype=torch.bool, device=self.device)
                        ptr_e = torch.zeros((1,), dtype=torch.long, device=self.device)
                    is_fb_e = torch.tensor(ep.iteration + k == 0, dtype=torch.bool, device=self.device)
                    u_comb_e = dynamic_contact_amg_train_step(
                        u_nn=u_sl,
                        raw_gradient=g_sl,
                        hessian6=h_sl,
                        inertia_diag=m_sl,
                        pinned=p_sl,
                        graph=ep.graph,
                        x_rest=sys_e.initial_positions,
                        S_m=s_e,
                        Y_m=y_e,
                        valid=v_e,
                        ptr=ptr_e,
                        is_frame_boundary=is_fb_e,
                        cache=ep.amg_cache,
                        contact_pack=cpack_e,
                        live_positions=c_sl,
                        nn_residual_scale=nn_res_scale,
                        is_cold_start=(ep.iteration + k == 0),
                    )
                    amg_slices.append(u_comb_e)
                updates_free = torch.cat(amg_slices, dim=0).masked_fill(pin_mask, 0.0)
            elif use_krylov and krylov_ring is not None and k_state is not None:
                updates_free = krylov_ring.combine_step(
                    updates_free,
                    true_raw_grad,
                    hess6,
                    lengths,
                    pin_mask,
                    k_state,
                    contact_trust_cap=True,
                    flip_uphill=False,
                )

            cand_det_k = cand.detach()
            proposed = cand + updates_free
            local_proposed = (cand_det_k + updates_free) if self.bptt_unroll else proposed

            wall_dir: torch.Tensor | None = None
            waste_grad: torch.Tensor | None = None
            u_after: torch.Tensor | None = None
            u_grad: torch.Tensor | None = None

            prop_det: torch.Tensor | None = None
            dnorm_max_ep: list[bool] | None = None
            if self.use_rigid_dat:
                with torch.no_grad():
                    prop_det = proposed.detach()
                    proj_det = _project_hoi_dat_batch(
                        group, sizes, prop_det, cand_det_k, lengths, pinned, ep_pos_cat,
                    )
                    diff = prop_det - proj_det
                    dnorm = diff.norm(dim=-1, keepdim=True)
                    trunc_mask = (dnorm.squeeze(-1) > 1e-7) & (~pinned)
                    clip_frac_sum_t = clip_frac_sum_t + trunc_mask.sum().float() / free_cnt_f
                    clip_frac_cnt += 1
                    wall_dir = torch.where(dnorm > 1e-9, diff / dnorm.clamp_min(1e-9), torch.zeros_like(diff))
                    if self.dat_waste_weight > 0.0:
                        prop_step = (prop_det - cand_det_k).masked_fill(pin_mask, 0.0)
                        ep_prop_norm = segment_reduce(
                            prop_step.square().sum(dim=-1), "sum", lengths=lengths, unsafe=True,
                        ).sqrt().clamp_min(1e-6)
                        waste_grad = (self.dat_waste_weight * diff / ep_prop_norm[node_ids, None]).masked_fill(
                            pin_mask, 0.0
                        )
                    if self.dat_unproj_weight > 0.0:
                        dnorm_max_ep = (
                            segment_reduce(dnorm.squeeze(-1), "max", lengths=lengths, unsafe=True) > 1e-7
                        ).cpu().tolist()
                proposal = proposed + (proj_det - proposed.detach())
                local_proposal = (local_proposed + (proj_det - local_proposed.detach())) if self.bptt_unroll else proposal
            else:
                proposal = proposed
                local_proposal = local_proposed

            with torch.no_grad():
                # Keep next_hess6 on the last unroll step too so continuing episodes reuse it at next step's k=0.
                need_next_h = need_any_hess
                after, proposal_grad, next_hess6 = self._eval_group(
                    group, sizes, proposal.detach(), need_hess=need_next_h,
                )
                # Exact unclipped-episode reuse: only call eval_hoi_system on prop_det for episodes that actually clipped!
                if self.use_rigid_dat and self.dat_unproj_weight > 0.0 and prop_det is not None and dnorm_max_ep is not None:
                    if not any(dnorm_max_ep):
                        u_after = after
                        u_grad = proposal_grad
                    else:
                        eu_list: list[torch.Tensor] = []
                        gu_list: list[torch.Tensor] = []
                        off_u = 0
                        for i_u, (ep, sz) in enumerate(zip(group, sizes)):
                            sl_u = slice(off_u, off_u + sz)
                            off_u += sz
                            if not dnorm_max_ep[i_u]:
                                eu_list.append(after[i_u].reshape(()))
                                gu_list.append(proposal_grad[sl_u])
                            else:
                                sys_u = ep.sample.system
                                saved_h12 = sys_u.last_abd_contact_hess12
                                saved_ce = sys_u.last_contact_edges
                                eu_i, gu_i, _ = eval_hoi_system(
                                    sys_u, prop_det[sl_u], ep.inertial, ep.positions,
                                    need_energy=True, need_grad=True, need_hess=False,
                                )
                                sys_u.last_abd_contact_hess12 = saved_h12
                                sys_u.last_contact_edges = saved_ce
                                assert eu_i is not None and gu_i is not None
                                eu_list.append(eu_i.reshape(()))
                                gu_list.append(gu_i)
                        u_after = torch.stack(eu_list, dim=0)
                        u_grad = torch.cat(gu_list, dim=0)
                step_ok = _step_finite_mask(proposal, proposal_grad, after, lengths, next_log_scale=next_log_scale)
                monotone_hits_t = monotone_hits_t + (after <= e_prev + 1e-5 * e_prev.abs()).sum()
                monotone_total += len(selected)
                e_prev = torch.where(step_ok, after, e_prev)

            loss_hess6 = next_hess6 if next_hess6 is not None else hess6
            clean_prop_grad = _precond(_sanitize_episode_grad(proposal_grad, step_ok, node_ids), loss_hess6)
            clean_waste = _sanitize_episode_grad(waste_grad, step_ok, node_ids) if waste_grad is not None else None
            after_clean = torch.where(step_ok, after, torch.zeros_like(after))
            u_clean = (
                _precond(_sanitize_episode_grad(u_grad, step_ok, node_ids), loss_hess6)
                if (self.dat_unproj_weight > 0.0 and u_after is not None and u_grad is not None)
                else None
            )
            u_after_clean = (
                torch.where(step_ok, u_after, torch.zeros_like(u_after))
                if (u_clean is not None and u_after is not None)
                else None
            )

            valid_nodes = step_ok[node_ids, None] & torch.isfinite(proposal)
            local_proposal_safe = torch.where(valid_nodes, local_proposal, cand_det_k)
            e_local = _TotalEnergyNormalized.apply(
                local_proposal_safe,
                after_clean,
                clean_prop_grad,
                node_ids,
                lengths,
                tuple(sizes),
                self.grad_norm_mode,
                self.grad_asinh_scale,
                clean_waste,
                wall_dir,
                pinned,
            )
            if u_clean is not None and u_after_clean is not None:
                local_proposed_safe = torch.where(valid_nodes, local_proposed, cand_det_k)
                u_local = _TotalEnergyNormalized.apply(
                    local_proposed_safe,
                    u_after_clean,
                    u_clean,
                    node_ids,
                    lengths,
                    tuple(sizes),
                    self.grad_norm_mode,
                    self.grad_asinh_scale,
                    None,
                    None,
                    pinned,
                )
                local_loss_ep = (1.0 - self.dat_unproj_weight) * e_local + self.dat_unproj_weight * u_local
            else:
                local_loss_ep = e_local
            local_mean = _safe_masked_mean(local_loss_ep, episode_ok & step_ok)

            if self.bptt_unroll and k == k_steps - 1:
                term_proposal_safe = torch.where(valid_nodes, proposal, cand_det_k)
                e_term = _TotalEnergyNormalized.apply(
                    term_proposal_safe,
                    after_clean,
                    clean_prop_grad,
                    node_ids,
                    lengths,
                    tuple(sizes),
                    self.grad_norm_mode,
                    self.grad_asinh_scale,
                    clean_waste,
                    wall_dir,
                    pinned,
                )
                if u_clean is not None and u_after_clean is not None:
                    term_proposed_safe = torch.where(valid_nodes, proposed, cand_det_k)
                    u_term = _TotalEnergyNormalized.apply(
                        term_proposed_safe,
                        u_after_clean,
                        u_clean,
                        node_ids,
                        lengths,
                        tuple(sizes),
                        self.grad_norm_mode,
                        self.grad_asinh_scale,
                        None,
                        None,
                        pinned,
                    )
                    term_loss_ep = (1.0 - self.dat_unproj_weight) * e_term + self.dat_unproj_weight * u_term
                else:
                    term_loss_ep = e_term
                w_loss = 0.5 * weights[k] * local_mean + 0.5 * _safe_masked_mean(term_loss_ep, episode_ok & step_ok)
            else:
                w_loss = (0.5 if self.bptt_unroll else 1.0) * weights[k] * local_mean
            total_loss = w_loss if total_loss is None else (total_loss + w_loss)

            episode_ok = episode_ok & step_ok
            ok_nodes = episode_ok[node_ids, None]
            actual_step = torch.where(
                ok_nodes & torch.isfinite(proposal.detach() - cand_det_k),
                proposal.detach() - cand_det_k,
                torch.zeros_like(cand_det_k),
            )
            if self.bptt_unroll:
                cand = torch.where(ok_nodes & torch.isfinite(proposal.detach()), proposal, cand_det_k)
            else:
                cand = torch.where(ok_nodes & torch.isfinite(proposal), proposal.detach(), cand_det_k)
            grad = _sanitize_episode_grad(proposal_grad.detach(), episode_ok, node_ids)
            if next_hess6 is not None:
                hess6 = (
                    torch.where(ok_nodes & torch.isfinite(next_hess6), next_hess6, hess6)
                    if hess6 is not None
                    else next_hess6
                )
            last_grad = _sanitize_episode_grad(raw_grad.detach(), episode_ok, node_ids)
            last_upd = actual_step
            log_scale = torch.where(episode_ok[:, None, None], next_log_scale, log_scale.detach())
            latent = (
                torch.where(ok_nodes & torch.isfinite(next_latent), next_latent, torch.zeros_like(next_latent))
                if next_latent is not None
                else None
            )

        with torch.no_grad():
            rho = ((e_start - after) / (e_start.abs() + 1e-6)).clamp(-5.0, 1.0)
            cand_det = cand.detach()
            row_ok_list = (
                episode_ok
                & segment_reduce(
                    (torch.isfinite(cand_det) & (cand_det.abs() <= 50.0)).all(-1).float(),
                    "min",
                    lengths=lengths,
                    unsafe=True,
                ).bool()
            ).cpu().tolist()
            rho_mean_t = torch.where(episode_ok, rho, torch.zeros_like(rho)).sum() / episode_ok.float().sum().clamp_min(1.0)
            loss_t = total_loss.detach() if total_loss is not None else rho_mean_t.new_zeros(())
            scalars = torch.stack((
                rho_mean_t.float(),
                monotone_hits_t.float(),
                clip_frac_sum_t.float(),
                episode_ok.float().mean(),
                loss_t.float(),
                episode_ok.any().float(),
            )).cpu().tolist()

            offset = 0
            for idx_i, (slot, ep, sz) in enumerate(zip(selected, group, sizes)):
                sl = slice(offset, offset + sz)
                offset += sz
                c_i = cand_det[sl]
                if not row_ok_list[idx_i]:
                    self._reset(slot, step)
                    continue
                ep.candidate = c_i
                lat_i = next_latent[sl][None].detach() if next_latent is not None else None
                ks_i = ky_i = kv_i = kp_i = None
                if krylov_ring is not None:
                    ks_i, ky_i, kv_i, kp_i = krylov_ring.extract_episode_state(idx_i, sz)
                ep.history = History(
                    raw_grad[sl][None].detach(),
                    actual_step[sl][None].detach(),
                    next_log_scale[idx_i : idx_i + 1].detach(),
                    lat_i,
                    positions=c_i[None].detach(),
                    krylov_s=ks_i,
                    krylov_y=ky_i,
                    krylov_valid=kv_i,
                    krylov_ptr=kp_i,
                )
                ep.iteration += k_steps
                if ep.iteration < ep.budget:
                    ep.cached_start_eval = (
                        after[idx_i].detach(),
                        proposal_grad[sl].detach(),
                        (hess6[sl].detach() if (need_any_hess and hess6 is not None) else None),
                    )
                if ep.iteration >= ep.budget:
                    ep.cached_start_eval = None
                    ep.cached_joint_pack = None
                    sys = ep.sample.system
                    healthy = True
                    if sys.abd is not None:
                        am = abd_metrics(c_i[sys.slices["abd"].sl], sys.abd.lengths, sys.abd.joints)
                        if am["ortho_err_max"] > 0.25 or am["det_min"] < 0.5:
                            healthy = False
                    if healthy and sys.tet is not None:
                        det_t = tet_deformation_det(c_i[sys.slices["tet"].sl], sys.tet.tets, sys.tet.dm_inv)
                        if not bool((det_t > 0.0).all().item()):
                            healthy = False
                    if healthy and sys.count_surface_intersections(c_i) > 0:
                        healthy = False
                    if not healthy:
                        self._reset(slot, step)
                        continue

                    ep.velocity = (c_i - ep.positions) / sys.dt
                    ep.positions = c_i.clone()
                    ep.frame += 1
                    ep.iteration = 0
                    if (
                        ep.history.krylov_valid is not None
                        and ep.history.krylov_ptr is not None
                        and ep.history.krylov_s is not None
                        and ep.history.krylov_y is not None
                    ):
                        ep.history.krylov_valid.zero_()
                        ep.history.krylov_ptr.zero_()
                        ep.history.krylov_s.zero_()
                        ep.history.krylov_y.zero_()
                    if ep.frame >= ep.horizon:
                        self._reset(slot, step)
                        continue
                    ep.sample.step_servo_prev(ep.positions)
                    ep.sample.update_targets((ep.frame + 1) * sys.dt)
                    ep.inertial = ep.positions + sys.dt * ep.velocity
                    if bool(sys.pinned.any()):
                        ep.inertial[sys.pinned] = ep.positions[sys.pinned]
                    cand_n = ep.inertial.clone()
                    if self.use_rigid_dat and sys.rigid_dat is not None:
                        cand_n = _project_hoi_dat(sys, cand_n, ep.positions)
                        if bool(sys.pinned.any()):
                            cand_n[sys.pinned] = ep.positions[sys.pinned]
                    ep.candidate = cand_n

        stats = FamilyStats(
            rho_K=float(scalars[0]),
            monotone_rate=int(scalars[1]) / max(1, monotone_total),
            resets=self.resets,
            valid_frac=float(scalars[3]),
            loss=float(scalars[4]) if total_loss is not None else 0.0,
            clip_frac=(float(scalars[2]) / clip_frac_cnt) if clip_frac_cnt > 0 else 0.0,
            dat_refreshes=0.0,
            body_pen_verts=0.0,
        )
        if scalars[5] <= 0.5:
            return None, stats
        return total_loss, stats


__all__ = [
    "HOI_DT_CHOICES",
    "HOI_MU_RANGE",
    "HOI_REGIMES",
    "HOI_REGIME_PROBS",
    "HOI_TRAIN_SEED_DOMAIN",
    "HOI_VALID_LOSS_MODES",
    "HOICurriculumSampler",
    "HOIManipFamilyAdapter",
    "HOISample",
    "HOISampleMeta",
    "eval_hoi_system",
]
