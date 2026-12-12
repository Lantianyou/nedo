"""Procedural bilateral IPC contact, Coulomb stick-slip, and cloth manipulation training adapter.

Generates genuinely randomized, SO(3)-equivariant procedural cloth manipulation episodes using
NeDO's canonical Warp IPC + smooth Coulomb friction energy, exact 3x3 block-diagonal Hessians,
continuous OBB/self-contact DAT projection, differentiable Galerkin Neural Krylov co-training,
and anisotropic 3x3 Hessian loss preconditioning:

  1. ``bilateral_stick_slip``  — sheet clamped between oscillating opposing plates under tangential pull
  2. ``multilayer_pinch_lift`` — 2-3 stacked cloth layers with self-contact pinched & lifted off overhang
  3. ``narrow_slot_insert``    — stiff sheet pushed at tilt into a narrow bilateral guide channel
  4. ``bilateral_shear_slide`` — cloth clamped under a laterally shearing moving plate (nonzero body motion)
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import numpy as np
import torch
import warp as wp

from nedo.collision import DAT, Detector
from nedo.config import Material, PhysicsConfig, SolverConfig
from nedo.energy import Energy
from nedo.energy.cloth_hessian import cloth_block_hessian6
from nedo.model import Model, ModelBuilder
from nedo.nn import MeshGraph
from nedo.nn import OptimizerNetwork as LearnedOptimizer
from nedo.nn import build_graph as build_foundation_graph
from nedo.nn import join_multigrid_graphs as join_graphs
from nedo.nn.network import segment_reduce
from nedo.state import ContactPairs, ContactPlanes, ContactSnapshot, History
from nedo.train.energy_batch import (
    _TOTAL_ENERGY_BINS,
    _TRAJECTORY_BUFFER,
    _patch_f32_2d,
    _patch_vec3_1d,
    _physical_total_energy_batch,
    _TotalEnergyNormalized,
)
from nedo.warp_utils import from_torch, warp_stream

from .family import FamilyStats
from .krylov_cotrain import KrylovRingBatch, precond_grad_scalar, precond_grad_sym3x3
from .optim import _unroll_weights
from .optim import net_step_packed as _net_step_packed
from .optim import select_episode_indices as _select_episodes
from .optim import sync_ddp_k_steps as _sync_ddp_k_steps


def _safe_masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    valid = mask & torch.isfinite(values)
    zero = torch.zeros_like(values)
    denom = valid.to(values.dtype).sum().clamp_min(1.0)
    return torch.where(valid, values, zero).sum() / denom


def _sanitize_episode_grad(grad: torch.Tensor, ep_ok: torch.Tensor, node_ids: torch.Tensor) -> torch.Tensor:
    node_ok = ep_ok[node_ids, None] & torch.isfinite(grad)
    return torch.where(node_ok, grad, torch.zeros_like(grad))


def _random_so3_np(rng: np.random.Generator) -> np.ndarray:
    """Sample a uniform random proper 3D rotation matrix Q in SO(3)."""
    a = rng.standard_normal((3, 3))
    q, r = np.linalg.qr(a)
    d = np.sign(np.diag(r))
    d[d == 0.0] = 1.0
    q = q * d[None, :]
    if np.linalg.det(q) < 0.0:
        q[:, 0] *= -1.0
    return q.astype(np.float32)


def _make_cloth_layers_np(
    nx: int,
    ny: int,
    length_x: float,
    width_z: float,
    y_levels: list[float],
    tilt_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    xs = np.linspace(-0.5 * length_x, 0.5 * length_x, nx, dtype=np.float64)
    zs = np.linspace(-0.5 * width_z, 0.5 * width_z, ny, dtype=np.float64)
    gx, gz = np.meshgrid(xs, zs, indexing="ij")
    th = math.radians(tilt_deg)
    ct, st = math.cos(th), math.sin(th)
    verts_list: list[np.ndarray] = []
    faces_list: list[list[int]] = []
    v_off = 0
    for y0 in y_levels:
        lx_flat = gx.reshape(-1)
        lz_flat = gz.reshape(-1)
        if abs(tilt_deg) > 1e-6:
            vx = ct * lx_flat
            vy = y0 + st * lx_flat
        else:
            vx = lx_flat
            vy = np.full_like(lx_flat, y0)
        verts_list.append(np.stack((vx, vy, lz_flat), axis=-1))
        for i in range(nx - 1):
            for j in range(ny - 1):
                a = v_off + i * ny + j
                b = v_off + (i + 1) * ny + j
                c = v_off + i * ny + (j + 1)
                d = v_off + (i + 1) * ny + (j + 1)
                faces_list.append([a, c, b])
                faces_list.append([b, c, d])
        v_off += nx * ny
    return (
        np.concatenate(verts_list, axis=0).astype(np.float32),
        np.asarray(faces_list, dtype=np.int64),
    )


@torch.no_grad()
def obb_contact_planes(
    x: torch.Tensor,
    c_cur: torch.Tensor,
    r_cur: torch.Tensor,
    c_prv: torch.Tensor,
    r_prv: torch.Tensor,
    half_extents: torch.Tensor,
) -> tuple[ContactPlanes, torch.Tensor]:
    """Compute exact multi-OBB closest points, outward normals, moving-wall displacement, and signed distance.

    Args:
        x: ``(N, 3)`` vertex positions.
        c_cur, c_prv: ``(C, 3)`` box centers at current and previous frames.
        r_cur, r_prv: ``(C, 3, 3)`` box orientation matrices (columns are local box axes).
        half_extents: ``(C, 3)`` box half-extents.
    Returns:
        ``(ContactPlanes, signed_dist (N, C) float64)``.
    """
    x64 = x.detach().double()
    cc = c_cur.detach().double()
    rc = r_cur.detach().double()
    cp = c_prv.detach().double()
    rp = r_prv.detach().double()
    he = half_extents.detach().double()

    d_w = x64[:, None, :] - cc[None, :, :]  # (N, C, 3)
    p_loc = torch.einsum("ncd,cdk->nck", d_w, rc)
    q_clamped = torch.maximum(torch.minimum(p_loc, he[None]), -he[None])
    diff_loc = p_loc - q_clamped
    dist_out = diff_loc.norm(dim=-1)  # (N, C)
    outside = dist_out > 1e-12

    n_out = torch.where(
        outside[..., None],
        diff_loc / dist_out.clamp_min(1e-12)[..., None],
        torch.zeros_like(diff_loc),
    )

    # Interior fallback: project onto nearest box face
    margin = he[None] - p_loc.abs()  # (N, C, 3)
    axis = margin.argmin(dim=-1)  # (N, C)
    one_hot = torch.nn.functional.one_hot(axis, num_classes=3).to(p_loc.dtype)
    sign_p = torch.where(p_loc >= 0.0, torch.ones_like(p_loc), -torch.ones_like(p_loc))
    n_in = one_hot * sign_p
    sd_in = -margin.min(dim=-1).values
    q_in = p_loc + (margin * one_hot) * sign_p

    sd = torch.where(outside, dist_out, sd_in)
    n_loc = torch.where(outside[..., None], n_out, n_in)
    q_loc = torch.where(outside[..., None], q_clamped, q_in)

    p_w = cc[None] + torch.einsum("nck,cdk->ncd", q_loc, rc)
    p_prv_w = cp[None] + torch.einsum("nck,cdk->ncd", q_loc, rp)
    n_w = torch.einsum("nck,cdk->ncd", n_loc, rc)
    disp = p_w - p_prv_w

    planes = ContactPlanes(
        collision_points=p_w.to(torch.float32).contiguous(),
        collision_displacement=disp.to(torch.float32).contiguous(),
        collision_normals=n_w.to(torch.float32).contiguous(),
    )
    return planes, sd


@torch.no_grad()
def project_obb_dat(
    x_proposed: torch.Tensor,
    x_current: torch.Tensor,
    c_cur: torch.Tensor,
    r_cur: torch.Tensor,
    half_extents: torch.Tensor,
    *,
    dat_gamma: float = 0.85,
    bisect_iters: int = 12,
) -> torch.Tensor:
    """Continuous per-vertex CCD/DAT truncation keeping ``sd >= (1 - gamma) * sd0`` against all OBBs."""
    x0 = x_current.detach().double()
    x1 = x_proposed.detach().double()
    _, sd0 = obb_contact_planes(x0, c_cur, r_cur, c_cur, r_cur, half_extents)
    safe_floor = ((1.0 - float(dat_gamma)) * sd0.clamp_min(1e-6)).clamp_min(5e-6)

    _, sd_end = obb_contact_planes(x1, c_cur, r_cur, c_cur, r_cur, half_extents)
    _, sd_mid = obb_contact_planes(0.5 * (x0 + x1), c_cur, r_cur, c_cur, r_cur, half_extents)
    viol = (sd_end < safe_floor).any(dim=1) | (sd_mid < 0.5 * safe_floor).any(dim=1)
    if not bool(viol.any()):
        return x_proposed.detach()

    dx = x1 - x0
    lo = torch.where(viol, torch.zeros_like(sd0[:, 0]), torch.ones_like(sd0[:, 0]))
    hi = torch.ones_like(lo)
    for _ in range(bisect_iters):
        mid = 0.5 * (lo + hi)
        xm = x0 + mid[:, None] * dx
        _, sdm = obb_contact_planes(xm, c_cur, r_cur, c_cur, r_cur, half_extents)
        _, sdh = obb_contact_planes(0.5 * (x0 + xm), c_cur, r_cur, c_cur, r_cur, half_extents)
        ok = (sdm >= safe_floor).all(dim=1) & (sdh >= 0.5 * safe_floor).all(dim=1)
        lo = torch.where(ok, mid, lo)
        hi = torch.where(ok, hi, mid)
    return (x0 + lo[:, None] * dx).to(x_proposed.dtype)


class _PackedManipEnergy:
    """Single-launch batched Warp IPC+friction energy/gradient evaluator with per-episode contact stiffness."""

    def __init__(self, episodes: list[_ContactManipEpisode]) -> None:
        self.episodes = episodes
        self.sizes = [len(ep.model.rest) for ep in episodes]
        self.ctypes = []
        self.counts = []
        self._keepalive = []
        for ep in episodes:
            pairs = ep.collision_snapshot.contacts if ep.cloth_contact else ep.empty_pairs
            cloth_k = ep.cloth_k if ep.cloth_contact else 0.0
            traj = ep.energy.build_trajectory(ep.body_contact, pairs, ep.body_k, cloth_k)
            inert_t = ep.inertial.contiguous()
            cur_t = ep.positions.contiguous()
            traj.inertial = from_torch(inert_t, dtype=wp.vec3)
            traj.current = from_torch(cur_t, dtype=wp.vec3)
            ct = traj.__ctype__()
            pair_count = len(traj.vertices) + len(traj.first_edges)
            count = max(ep.energy.bins, pair_count) if cloth_k > 0.0 else ep.energy.bins
            ct.body_k = ep.body_k
            ct.cloth_k = cloth_k
            ct.count = count
            self.ctypes.append(ct)
            self.counts.append(count)
            self._keepalive.append((traj, pairs, ep.body_contact, inert_t, cur_t))
        self.max_count = max(self.counts)

    @torch.no_grad()
    def total_and_gradient(self, candidate: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n_eps = len(self.sizes)
        values = candidate.new_zeros((n_eps, _TOTAL_ENERGY_BINS))
        grad = torch.zeros_like(candidate)
        cand_ptr = candidate.data_ptr()
        grad_ptr = grad.data_ptr()
        val_ptr = values.data_ptr()
        val_row_bytes = _TOTAL_ENERGY_BINS * 4
        offset = 0
        for row, (ct, size) in enumerate(zip(self.ctypes, self.sizes)):
            byte_off = offset * 12
            _patch_vec3_1d(ct.x, cand_ptr + byte_off, size)
            _patch_f32_2d(ct.values, val_ptr + row * val_row_bytes, 1, _TOTAL_ENERGY_BINS)
            _patch_vec3_1d(ct.summed_gradient, grad_ptr + byte_off, size)
            offset += size
        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            dev_arr = _TRAJECTORY_BUFFER.upload(candidate.device, self.ctypes)
            wp.launch(_physical_total_energy_batch, (n_eps, self.max_count), inputs=[dev_arr])
        return values.sum(-1), grad


@dataclass
class _ContactManipEpisode:
    regime: str
    model: Model
    energy: Energy
    detector: Detector | None
    dat: DAT | None
    empty_pairs: ContactPairs
    graph: MeshGraph
    half_extents: torch.Tensor
    box_pose_at: Callable[[float], tuple[torch.Tensor, torch.Tensor]]
    pins_at: Callable[[float], torch.Tensor | None]
    cloth_contact: bool
    body_k: float
    cloth_k: float
    dat_gamma: float
    query_radius: float
    positions: torch.Tensor
    velocity: torch.Tensor
    candidate: torch.Tensor
    inertial: torch.Tensor
    pin_targets: torch.Tensor | None
    box_c_prev: torch.Tensor
    box_r_prev: torch.Tensor
    box_c_curr: torch.Tensor
    box_r_curr: torch.Tensor
    body_contact: ContactPlanes
    collision_snapshot: ContactSnapshot
    history: History
    frame: int
    iteration: int
    budget: int
    horizon: int


class ContactManipFamilyAdapter:
    """Procedural bilateral IPC contact, Coulomb stick-slip, and multi-layer manipulation trainer."""

    name = "contact_manip"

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
        dat_unproj_weight: float = 0.20,
        dat_waste_weight: float = 0.15,
        dat_gamma: float = 0.85,
        krylov_cotrain: bool = True,
        bptt_unroll: bool = True,
        mag_weight: bool = False,
        overshoot_weight: float = 0.0,
        cold_reset_prob: float = 0.0,
        regime_probs: tuple[float, float, float, float] | None = None,
        iteration_budgets: tuple[int, ...] = (10, 15, 25),
        max_verts: int = 0,
        sync_k_steps: bool = True,
    ) -> None:
        self.network = network
        self.device = device
        self.batch_size = min(batch_size, pool_size)
        self.max_verts = int(max_verts)
        self.unroll_steps = int(unroll_steps)
        self.sync_k_steps = bool(sync_k_steps)
        self.grad_norm_mode = grad_norm_mode
        self.grad_asinh_scale = float(grad_asinh_scale)
        valid_loss_modes = ("global", "precond_h025", "precond_h050", "precond_3x3_h025", "precond_3x3_h050")
        if loss_mode not in valid_loss_modes:
            raise ValueError(f"Unknown contact_manip loss_mode: {loss_mode!r}")
        self.loss_mode = loss_mode
        self.dat_unproj_weight = float(dat_unproj_weight)
        self.dat_waste_weight = float(dat_waste_weight)
        self.dat_gamma = float(dat_gamma)
        self.krylov_cotrain = bool(krylov_cotrain)
        self.bptt_unroll = bool(bptt_unroll)
        self.mag_weight = bool(mag_weight)
        self.overshoot_weight = float(overshoot_weight)
        self.cold_reset_prob = float(cold_reset_prob)
        self.iteration_budgets = tuple(iteration_budgets)
        self.rng = np.random.default_rng(seed)
        self.resets = 0
        self.empty_pairs = ContactPairs(*(torch.empty(0, dtype=torch.int32, device=device) for _ in range(4)))
        self._regimes = (
            "bilateral_stick_slip",
            "multilayer_pinch_lift",
            "narrow_slot_insert",
            "bilateral_shear_slide",
        )
        if regime_probs is None:
            self._regime_probs = (0.35, 0.30, 0.20, 0.15)
        else:
            p_arr = np.asarray(regime_probs, dtype=np.float64)
            if p_arr.shape != (4,) or float(p_arr.sum()) <= 0.0 or bool((p_arr < 0.0).any()):
                raise ValueError(f"Invalid contact_manip regime_probs: {regime_probs!r}")
            p_arr = p_arr / p_arr.sum()
            self._regime_probs = tuple(float(v) for v in p_arr)
        self.episodes = [self._make_episode(0) for _ in range(pool_size)]

    @torch.no_grad()
    def _build_regime_spec(self, regime: str):
        rng = self.rng
        dev = self.device
        q_rot_np = _random_so3_np(rng)
        q_rot = torch.as_tensor(q_rot_np, dtype=torch.float32, device=dev)

        dt = float(rng.choice([1.0 / 60.0, 1.0 / 60.0, 1.0 / 90.0, 1.0 / 45.0]))
        d_hat = float(rng.uniform(0.0016, 0.0024))
        body_k = float(np.exp(rng.uniform(math.log(900.0), math.log(3500.0))))
        cloth_k = float(np.exp(rng.uniform(math.log(1200.0), math.log(4000.0))))
        query_radius = max(0.012, 6.0 * d_hat)

        if regime == "bilateral_stick_slip":
            nx = int(rng.integers(5, 10))
            ny = int(rng.integers(5, 10))
            lx = float(rng.uniform(0.09, 0.22))
            lz = float(rng.uniform(0.09, 0.22))
            gap_high = float(rng.uniform(2.3, 3.2)) * d_hat
            gap_low = float(rng.uniform(1.18, 1.65)) * d_hat
            plate_thick = 0.02
            pull_speed = float(rng.uniform(0.06, 0.26)) * float(rng.choice([-1.0, 1.0]))
            cycles = float(rng.uniform(1.0, 2.5))
            t_total = 48.0 * dt

            v_np, f_np = _make_cloth_layers_np(nx, ny, lx, lz, [0.5 * gap_high])
            rest_loc = torch.as_tensor(v_np, dtype=torch.float32, device=dev)
            faces = torch.as_tensor(f_np, dtype=torch.long, device=dev)
            ids = torch.arange(nx * ny, dtype=torch.long, device=dev).reshape(nx, ny)
            pinned = torch.zeros(nx * ny, dtype=torch.bool, device=dev)
            pinned[ids[-1, :]] = True
            pin_rest_loc = rest_loc[pinned].clone()

            he = torch.tensor(
                [[0.6 * lx + 0.15, 0.5 * plate_thick, 0.7 * lz + 0.06],
                 [0.6 * lx + 0.15, 0.5 * plate_thick, 0.7 * lz + 0.06]],
                dtype=torch.float32, device=dev,
            )
            eye_boxes = torch.eye(3, dtype=torch.float32, device=dev).unsqueeze(0).expand(2, 3, 3).clone()
            rot_boxes = torch.matmul(q_rot.unsqueeze(0), eye_boxes)

            def _gap(t: float) -> float:
                u = min(1.0, max(0.0, t / max(t_total, 1e-6)))
                osc = 0.5 * (1.0 - math.cos(2.0 * math.pi * cycles * u))
                return (1.0 - osc) * gap_high + osc * gap_low

            def box_pose_at(t: float) -> tuple[torch.Tensor, torch.Tensor]:
                g = _gap(t)
                c_loc = torch.tensor(
                    [[0.0, -0.5 * plate_thick, 0.0], [0.0, g + 0.5 * plate_thick, 0.0]],
                    dtype=torch.float32, device=dev,
                )
                return c_loc @ q_rot.T, rot_boxes

            def pins_at(t: float) -> torch.Tensor | None:
                p = pin_rest_loc.clone()
                p[:, 0] += pull_speed * t
                p[:, 1] = 0.5 * _gap(t)
                return p @ q_rot.T

            mat = Material(
                density=float(rng.uniform(0.18, 0.50)),
                tri_ke=float(rng.uniform(20.0, 120.0)),
                tri_ka=float(rng.uniform(40.0, 240.0)),
                edge_ke=float(np.exp(rng.uniform(math.log(5e-4), math.log(1.5e-2)))),
                friction=float(rng.uniform(0.25, 0.90)),
            )
            gravity = float(rng.uniform(0.0, 9.81))
            cloth_contact = False

        elif regime == "multilayer_pinch_lift":
            nx = int(rng.integers(5, 8))
            ny = int(rng.integers(5, 8))
            layers = int(rng.choice([2, 3, 3]))
            side = float(rng.uniform(0.14, 0.24))
            pre_pinched = bool(rng.random() < 0.65)
            if pre_pinched:
                layer_gap = float(rng.uniform(0.88, 1.15)) * d_hat
                plate_clr = float(rng.uniform(0.85, 1.20)) * d_hat
            else:
                layer_gap = float(rng.uniform(1.25, 1.60)) * d_hat
                plate_clr = float(rng.uniform(1.10, 1.45)) * d_hat
            y_levels = [plate_clr + k * layer_gap for k in range(layers)]
            v_np, f_np = _make_cloth_layers_np(nx, ny, side, side, y_levels)
            rest_loc = torch.as_tensor(v_np, dtype=torch.float32, device=dev)
            faces = torch.as_tensor(f_np, dtype=torch.long, device=dev)
            pinned = torch.zeros(len(rest_loc), dtype=torch.bool, device=dev)

            table_he = torch.tensor([0.55 * side, 0.015, 0.70 * side], dtype=torch.float32, device=dev)
            finger_he = torch.tensor([0.20 * side, 0.008, 0.38 * side], dtype=torch.float32, device=dev)
            he = torch.stack((table_he, finger_he, finger_he), dim=0)
            eye_boxes = torch.eye(3, dtype=torch.float32, device=dev).unsqueeze(0).expand(3, 3, 3).clone()
            rot_boxes = torch.matmul(q_rot.unsqueeze(0), eye_boxes)

            overhang_x = 0.34 * side
            y_mid = 0.5 * (y_levels[0] + y_levels[-1])
            if pre_pinched:
                finger_clr0 = float(rng.uniform(0.62, 0.90)) * d_hat
                y_bot0 = y_levels[0] - finger_clr0 - finger_he[1].item()
                y_top0 = y_levels[-1] + finger_clr0 + finger_he[1].item()
                pinch_half = 0.5 * (y_levels[-1] - y_levels[0]) + 0.58 * d_hat + finger_he[1].item()
                pinch_frac = 0.15
            else:
                y_bot0 = y_levels[0] - 1.25 * d_hat - finger_he[1].item()
                y_top0 = y_levels[-1] + 1.25 * d_hat + finger_he[1].item()
                pinch_half = 0.5 * ((layers - 1) * layer_gap + 1.25 * d_hat) + finger_he[1].item()
                pinch_frac = 0.25
            lift_dy = float(rng.uniform(0.04, 0.09))
            lift_dx = float(rng.uniform(0.02, 0.06))
            t_total = 48.0 * dt

            def box_pose_at(t: float) -> tuple[torch.Tensor, torch.Tensor]:
                u = min(1.0, max(0.0, t / max(t_total, 1e-6)))
                s_pinch = min(1.0, u / pinch_frac)
                s_pinch = s_pinch * s_pinch * (3.0 - 2.0 * s_pinch)
                s_lift = max(0.0, (u - pinch_frac) / (1.0 - pinch_frac))
                s_lift = s_lift * s_lift * (3.0 - 2.0 * s_lift)
                yb = (1.0 - s_pinch) * y_bot0 + s_pinch * (y_mid - pinch_half) + s_lift * lift_dy
                yt = (1.0 - s_pinch) * y_top0 + s_pinch * (y_mid + pinch_half) + s_lift * lift_dy
                fx = overhang_x + s_lift * lift_dx
                c_loc = torch.tensor(
                    [[-0.35 * side, -table_he[1].item(), 0.0],
                     [fx, yb, 0.0],
                     [fx, yt, 0.0]],
                    dtype=torch.float32, device=dev,
                )
                return c_loc @ q_rot.T, rot_boxes

            def pins_at(t: float) -> torch.Tensor | None:
                del t
                return None

            mat = Material(
                density=float(rng.uniform(0.16, 0.38)),
                tri_ke=float(rng.uniform(25.0, 90.0)),
                tri_ka=float(rng.uniform(50.0, 180.0)),
                edge_ke=float(np.exp(rng.uniform(math.log(1e-3), math.log(1.5e-2)))),
                friction=float(rng.uniform(0.25, 0.75)),
            )
            gravity = float(rng.uniform(1.0, 6.0))
            cloth_contact = True
            query_radius = max(0.009, 4.5 * d_hat)

        elif regime == "narrow_slot_insert":
            nx = int(rng.integers(8, 14))
            ny = int(rng.integers(5, 8))
            lx = float(rng.uniform(0.16, 0.26))
            lz = float(rng.uniform(0.08, 0.14))
            pre_inserted = bool(rng.random() < 0.65)
            slot_half = float(rng.uniform(0.85, 1.25)) * d_hat
            wall_thick = 0.025
            throat_len = 1.2 * lx
            funnel_len = 0.08

            if pre_inserted:
                # Start sheet already partially inside the parallel narrow throat with gentle
                # bending wave so bilateral throat IPC + axial friction + bending fire at iter 0!
                v_np, f_np = _make_cloth_layers_np(nx, ny, lx, lz, [0.0], tilt_deg=0.0)
                insert_frac = float(rng.uniform(0.30, 0.75))
                v_np[:, 0] += (insert_frac - 0.5) * lx
                wave_amp = float(rng.uniform(0.25, 0.38)) * slot_half
                phase = float(rng.uniform(0.0, math.pi))
                u_x = (v_np[:, 0] - v_np[:, 0].min()) / max(lx, 1e-6)
                v_np[:, 1] = wave_amp * np.sin(math.pi * u_x + phase)
            else:
                tilt_deg = float(rng.uniform(1.5, 6.0)) * float(rng.choice([-1.0, 1.0]))
                v_np, f_np = _make_cloth_layers_np(nx, ny, lx, lz, [0.0], tilt_deg=tilt_deg)
                # Leading edge enters chamfer right next to throat entry (x = -0.004)
                v_np[:, 0] -= (0.5 * lx + 0.004)

            rest_loc = torch.as_tensor(v_np, dtype=torch.float32, device=dev)
            faces = torch.as_tensor(f_np, dtype=torch.long, device=dev)
            ids = torch.arange(nx * ny, dtype=torch.long, device=dev).reshape(nx, ny)
            pinned = torch.zeros(nx * ny, dtype=torch.bool, device=dev)
            pinned[ids[0, :]] = True
            pin_rest_loc = rest_loc[pinned].clone()

            # 4-OBB watertight-style converging chamfer funnel + parallel narrow throat
            chamfer_deg = float(rng.uniform(10.0, 18.0))
            th_c = math.radians(chamfer_deg)
            c_c, s_c = math.cos(th_c), math.sin(th_c)
            r_eye = torch.eye(3, dtype=torch.float32, device=dev)
            r_fbot = torch.tensor([[c_c, -s_c, 0.0], [s_c, c_c, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32, device=dev)
            r_ftop = torch.tensor([[c_c, s_c, 0.0], [-s_c, c_c, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32, device=dev)

            hz_wall = 0.65 * lz + 0.04
            he = torch.tensor(
                [[0.5 * throat_len, 0.5 * wall_thick, hz_wall],
                 [0.5 * throat_len, 0.5 * wall_thick, hz_wall],
                 [0.5 * funnel_len, 0.5 * wall_thick, hz_wall],
                 [0.5 * funnel_len, 0.5 * wall_thick, hz_wall]],
                dtype=torch.float32, device=dev,
            )
            # Parallel throat occupies x in [0, throat_len], y outside [-slot_half, +slot_half]
            # Chamfer blocks occupy x < 0, sloping outward away from y = 0 as x becomes more negative
            fx_c = -0.5 * funnel_len * c_c - 0.5 * wall_thick * s_c
            fy_c = slot_half + 0.5 * funnel_len * s_c + 0.5 * wall_thick * c_c + 0.002
            c_static = torch.tensor(
                [[0.5 * throat_len, -(slot_half + 0.5 * wall_thick), 0.0],
                 [0.5 * throat_len, +(slot_half + 0.5 * wall_thick), 0.0],
                 [fx_c, -fy_c, 0.0],
                 [fx_c, +fy_c, 0.0]],
                dtype=torch.float32, device=dev,
            )
            c_world = c_static @ q_rot.T
            r_world = torch.matmul(q_rot.unsqueeze(0), torch.stack((r_eye, r_eye, r_fbot, r_ftop), dim=0))
            push_speed = float(rng.uniform(0.10, 0.28))

            def box_pose_at(t: float) -> tuple[torch.Tensor, torch.Tensor]:
                del t
                return c_world, r_world

            def pins_at(t: float) -> torch.Tensor | None:
                p = pin_rest_loc.clone()
                p[:, 0] += push_speed * t
                return p @ q_rot.T

            mat = Material(
                density=float(rng.uniform(0.20, 0.45)),
                tri_ke=float(rng.uniform(40.0, 140.0)),
                tri_ka=float(rng.uniform(80.0, 280.0)),
                edge_ke=float(np.exp(rng.uniform(math.log(4e-3), math.log(3e-2)))),
                friction=float(rng.uniform(0.12, 0.55)),
            )
            gravity = 0.0
            cloth_contact = False

        else:  # bilateral_shear_slide
            nx = int(rng.integers(5, 9))
            ny = int(rng.integers(5, 9))
            layers = int(rng.integers(1, 3))
            lx = float(rng.uniform(0.10, 0.22))
            lz = float(rng.uniform(0.10, 0.22))
            layer_gap = float(rng.uniform(1.30, 1.65)) * d_hat
            gap_base = (layers - 1) * layer_gap + float(rng.uniform(1.25, 1.75)) * d_hat
            y_levels = [0.5 * (gap_base - (layers - 1) * layer_gap) + k * layer_gap for k in range(layers)]
            v_np, f_np = _make_cloth_layers_np(nx, ny, lx, lz, y_levels)
            rest_loc = torch.as_tensor(v_np, dtype=torch.float32, device=dev)
            faces = torch.as_tensor(f_np, dtype=torch.long, device=dev)
            ids = torch.arange(nx * ny, dtype=torch.long, device=dev).reshape(nx, ny)
            pinned = torch.zeros(len(rest_loc), dtype=torch.bool, device=dev)
            pinned[ids[0, :]] = True
            pin_rest_loc = rest_loc[pinned].clone()

            plate_thick = 0.02
            he = torch.tensor(
                [[0.65 * lx + 0.12, 0.5 * plate_thick, 0.65 * lz + 0.06],
                 [0.65 * lx + 0.12, 0.5 * plate_thick, 0.65 * lz + 0.06]],
                dtype=torch.float32, device=dev,
            )
            eye_boxes = torch.eye(3, dtype=torch.float32, device=dev).unsqueeze(0).expand(2, 3, 3).clone()
            rot_boxes = torch.matmul(q_rot.unsqueeze(0), eye_boxes)
            shear_vx = float(rng.uniform(0.08, 0.25)) * float(rng.choice([-1.0, 1.0]))
            shear_vz = float(rng.uniform(-0.10, 0.10))

            def box_pose_at(t: float) -> tuple[torch.Tensor, torch.Tensor]:
                c_loc = torch.tensor(
                    [[0.0, -0.5 * plate_thick, 0.0],
                     [shear_vx * t, gap_base + 0.5 * plate_thick, shear_vz * t]],
                    dtype=torch.float32, device=dev,
                )
                return c_loc @ q_rot.T, rot_boxes

            def pins_at(t: float) -> torch.Tensor | None:
                del t
                return pin_rest_loc @ q_rot.T

            mat = Material(
                density=float(rng.uniform(0.18, 0.45)),
                tri_ke=float(rng.uniform(25.0, 120.0)),
                tri_ka=float(rng.uniform(50.0, 240.0)),
                edge_ke=float(np.exp(rng.uniform(math.log(1e-3), math.log(2e-2)))),
                friction=float(rng.uniform(0.30, 0.95)),
            )
            gravity = float(rng.uniform(0.0, 9.81))
            cloth_contact = layers >= 2

        rest = (rest_loc @ q_rot.T).contiguous()
        phys = PhysicsConfig(
            dt=dt,
            gravity=gravity,
            body_contact_radius=d_hat,
            body_contact_stiffness=body_k,
            cloth_contact_radius=d_hat,
            cloth_contact_stiffness=cloth_k if cloth_contact else 0.0,
            contact_model="ipc",
            barrier_eps=1e-3,
        )
        sol_cfg = SolverConfig(
            cuda_graph=False,
            dat=True,
            query_radius=query_radius,
            dat_gamma=self.dat_gamma,
        )
        model = ModelBuilder(rest, faces, pinned=pinned).build(mat, phys, filter_rings=sol_cfg.filter_rings)
        return (
            model, sol_cfg, he, box_pose_at, pins_at,
            cloth_contact, body_k, cloth_k, query_radius,
        )

    @torch.no_grad()
    def _make_episode(self, step: int) -> _ContactManipEpisode:
        regime = str(self.rng.choice(self._regimes, p=self._regime_probs))
        (
            model, sol_cfg, he, box_pose_at, pins_at,
            cloth_contact, body_k, cloth_k, query_radius,
        ) = self._build_regime_spec(regime)
        energy = Energy(model, sol_cfg)
        detector = Detector(model, sol_cfg) if cloth_contact else None
        dat = DAT(model, query_radius=query_radius, gamma=self.dat_gamma) if cloth_contact else None

        pos = model.rest.clone()
        vel = torch.zeros_like(pos)
        c0, r0 = box_pose_at(0.0)
        c1, r1 = box_pose_at(float(model.config.dt))
        c1, r1 = self._safe_advance_boxes(pos, c0, r0, c1, r1, he)
        planes, _ = obb_contact_planes(pos, c1, r1, c0, r0, he)
        pairs = detector.detect(pos.float(), query_radius, capture=False) if detector is not None else self.empty_pairs
        snap = ContactSnapshot(pos.clone(), pairs)

        pin_targets = pins_at(float(model.config.dt))
        inert = pos + float(model.config.dt) * vel
        if pin_targets is not None and bool(model.pinned.any()):
            inert[model.pinned] = pin_targets
        elif bool(model.pinned.any()):
            inert[model.pinned] = pos[model.pinned]
        cand = project_obb_dat(inert, pos, c1, r1, he, dat_gamma=self.dat_gamma)
        if dat is not None:
            pr = dat.project(snap, cand, pos)
            cand = project_obb_dat(pr.positions.detach(), pos, c1, r1, he, dat_gamma=self.dat_gamma)
        if pin_targets is not None and bool(model.pinned.any()):
            cand[model.pinned] = pin_targets

        h0, _ = cloth_block_hessian6(
            model, pos, body_contact=planes,
            cloth_pairs=pairs if cloth_contact else None,
            body_stiffness=body_k, cloth_stiffness=cloth_k if cloth_contact else 0.0,
        )
        v_stiff = (h0[:, 0] + h0[:, 1] + h0[:, 2]).clamp_min(1e-6)
        loops = torch.arange(len(pos), device=self.device, dtype=torch.int64).expand(2, -1)
        g_edges = model.edges.to(torch.int64)
        adj = torch.cat((g_edges.T, g_edges.T.flip(0), loops), dim=1)
        graph = build_foundation_graph(
            adj, len(pos),
            multigrid=bool(self.network.multigrid),
            coarse_levels=cast(int, self.network.coarse_levels),
            coarsen_mode=str(getattr(self.network, "coarsen_mode", "stiffness_amg")),
            target_coarsen_ratio=cast(float, self.network.target_coarsen_ratio),
            vertex_stiffness=v_stiff,
            amg_ratio_threshold=cast(float, self.network.amg_ratio_threshold),
        )
        hist = self.network.initial_history(pos[None])
        horizons = (4, 8, 16, 32, 48)
        cnt = min(1 + step // 1500, len(horizons))
        horizon = horizons[int(self.rng.integers(0, cnt))]
        budget = self.iteration_budgets[int(self.rng.integers(0, len(self.iteration_budgets)))]
        return _ContactManipEpisode(
            regime=regime,
            model=model,
            energy=energy,
            detector=detector,
            dat=dat,
            empty_pairs=self.empty_pairs,
            graph=graph,
            half_extents=he,
            box_pose_at=box_pose_at,
            pins_at=pins_at,
            cloth_contact=cloth_contact,
            body_k=body_k,
            cloth_k=cloth_k,
            dat_gamma=self.dat_gamma,
            query_radius=query_radius,
            positions=pos,
            velocity=vel,
            candidate=cand,
            inertial=inert,
            pin_targets=pin_targets,
            box_c_prev=c0,
            box_r_prev=r0,
            box_c_curr=c1,
            box_r_curr=r1,
            body_contact=planes,
            collision_snapshot=snap,
            history=hist,
            frame=0,
            iteration=0,
            budget=budget,
            horizon=horizon,
        )

    @torch.no_grad()
    def _safe_advance_boxes(
        self,
        x_cur: torch.Tensor,
        c0: torch.Tensor,
        r0: torch.Tensor,
        c1: torch.Tensor,
        r1: torch.Tensor,
        he: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Bisect box pose advance if target box pose would penetrate ``x_cur``."""
        _, sd0 = obb_contact_planes(x_cur, c0, r0, c0, r0, he)
        safe_floor = ((1.0 - self.dat_gamma) * sd0.clamp_min(1e-6)).clamp_min(1e-5)
        _, sd1 = obb_contact_planes(x_cur, c1, r1, c0, r0, he)
        if bool((sd1 >= safe_floor).all()):
            return c1, r1
        lo, hi = 0.0, 1.0
        for _ in range(10):
            mid = 0.5 * (lo + hi)
            cm = c0 + mid * (c1 - c0)
            rm = r0 + mid * (r1 - r0)
            _, sdm = obb_contact_planes(x_cur, cm, rm, c0, r0, he)
            if bool((sdm >= safe_floor).all()):
                lo = mid
            else:
                hi = mid
        return c0 + lo * (c1 - c0), r0 + lo * (r1 - r0)

    def _reset(self, slot: int, step: int) -> None:
        self.episodes[slot] = self._make_episode(step)
        self.resets += 1

    def forward_loss(self, step: int) -> tuple[torch.Tensor | None, FamilyStats]:
        net = self.network
        selected = _select_episodes(
            self.rng,
            [len(e.positions) for e in self.episodes],
            self.batch_size,
            self.max_verts,
        )
        group = [self.episodes[i] for i in selected]
        sizes = [len(e.positions) for e in group]
        lengths = torch.tensor(sizes, dtype=torch.int64, device=self.device)
        node_ids = torch.repeat_interleave(
            torch.arange(len(sizes), device=self.device, dtype=torch.int64),
            lengths,
            output_size=sum(sizes),
        )

        cand = torch.cat([e.candidate for e in group], dim=0).detach()
        pinned = torch.cat([e.model.pinned for e in group], dim=0)
        pin_mask = pinned[:, None]
        graph = join_graphs([e.graph for e in group])

        pin_idx_parts: list[torch.Tensor] = []
        pin_tgt_parts: list[torch.Tensor] = []
        off_p = 0
        for ep, sz in zip(group, sizes):
            if ep.pin_targets is not None and bool(ep.model.pinned.any()):
                pin_idx_parts.append(ep.model.pinned.nonzero(as_tuple=False).flatten() + off_p)
                pin_tgt_parts.append(ep.pin_targets)
            off_p += sz
        pins = torch.cat(pin_idx_parts) if pin_idx_parts else None
        targets = torch.cat(pin_tgt_parts) if pin_tgt_parts else None

        last_grad = torch.cat([e.history.last_gradient[0] for e in group]).detach()
        last_upd = torch.cat([e.history.last_update[0] for e in group]).detach()
        log_scale = torch.cat([e.history.log_scale for e in group]).detach()
        has_latent = getattr(net, "latent_dim", 0) > 0
        latent = (
            torch.cat([val[0] for e in group if (val := e.history.latent) is not None]).detach()
            if has_latent
            else None
        )
        need_hess = getattr(net, "hessian_features", "none") != "none"
        krylov_dim = int(getattr(net, "krylov_dim", 0))
        krylov_pre_res = bool(getattr(net, "krylov_pre_residual", False))
        krylov_res_enc = bool(getattr(net, "krylov_res_encoder", False))
        use_krylov = self.krylov_cotrain and krylov_dim > 0
        need_loss_hess = self.loss_mode != "global"
        need_any_hess = need_hess or need_loss_hess or use_krylov

        krylov_ring = (
            KrylovRingBatch(
                sizes, krylov_dim, self.device,
                histories=[e.history for e in group],
                has_hist_flags=[e.iteration > 0 for e in group],
            )
            if use_krylov
            else None
        )

        k_steps = min(self.unroll_steps, min(max(1, e.budget - e.iteration) for e in group))
        k_steps = _sync_ddp_k_steps(k_steps, self.device, self.sync_k_steps)
        weights = _unroll_weights(k_steps, "linear")
        dat_max_ls = min(math.log(0.5 * ep.dat_gamma * ep.query_radius) for ep in group)

        def _eval_hess(x_cat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            h_list, i_list = [], []
            off_h = 0
            for ep, sz in zip(group, sizes):
                h_ep, i_ep = cloth_block_hessian6(
                    ep.model,
                    x_cat[off_h:off_h + sz],
                    body_contact=ep.body_contact,
                    cloth_pairs=ep.collision_snapshot.contacts if ep.cloth_contact else None,
                    body_stiffness=ep.body_k,
                    cloth_stiffness=ep.cloth_k if ep.cloth_contact else 0.0,
                    current=ep.positions,
                )
                h_list.append(h_ep)
                i_list.append(i_ep)
                off_h += sz
            return torch.cat(h_list, dim=0), torch.cat(i_list, dim=0)

        def _precond(g_in: torch.Tensor, h6_in: torch.Tensor | None) -> torch.Tensor:
            if self.loss_mode == "global" or h6_in is None:
                return g_in
            if self.loss_mode == "precond_h025":
                return precond_grad_scalar(g_in, h6_in, 0.25, pinned=pinned)
            if self.loss_mode == "precond_h050":
                return precond_grad_scalar(g_in, h6_in, 0.50, pinned=pinned)
            if self.loss_mode == "precond_3x3_h025":
                return precond_grad_sym3x3(g_in, h6_in, 0.25, pinned=pinned)
            return precond_grad_sym3x3(g_in, h6_in, 0.50, pinned=pinned)

        packed_energy = _PackedManipEnergy(group)
        with torch.no_grad():
            e_start, grad = packed_energy.total_and_gradient(cand)
            hess6: torch.Tensor | None = None
            inertia_diag: torch.Tensor | None = None
            if need_any_hess:
                hess6, inertia_diag = _eval_hess(cand)
            g0_pre = _precond(grad.masked_fill(pin_mask, 0.0), hess6)
            g0_ep_norm = segment_reduce(
                g0_pre.float().square().sum(dim=-1), "sum", lengths=lengths, unsafe=True,
            ).sqrt().clamp_min(1e-8)

        e_prev = e_start
        monotone_hits_t = torch.zeros((), dtype=torch.int64, device=self.device)
        monotone_total = 0
        clip_frac_sum_t = torch.zeros((), dtype=torch.float32, device=self.device)
        clip_frac_cnt = 0
        dat_refresh_cnt = 0
        total_loss = None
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
                    k, true_raw_grad, last_grad, last_upd, hess6, pin_mask, node_ids,
                    krylov_pre_res=krylov_pre_res, krylov_res_enc=krylov_res_enc,
                )
            updates, next_log_scale, next_latent, _raw_net_grad = _net_step_packed(
                net, grad_for_net, last_grad, last_upd, log_scale, latent,
                pinned, lengths, node_ids, graph,
                hess6 if need_hess else None,
                inertia_diag if need_hess else None,
                grad_scale=cand.new_tensor(weights[k] / max(1, len(selected))),
                positions=cand.detach(),
                krylov_g_rem=krylov_g_rem_packed,
            )
            raw_grad = true_raw_grad if krylov_ring is not None else _raw_net_grad
            next_log_scale = next_log_scale.clamp_max(dat_max_ls)
            updates_free = updates.masked_fill(pin_mask, 0.0)
            if krylov_ring is not None and k_state is not None:
                updates_free = krylov_ring.combine_step(
                    updates_free, true_raw_grad, hess6, lengths, pin_mask, k_state,
                    contact_trust_cap=True, flip_uphill=False,
                )
            cand_det_k = cand.detach()
            if pins is not None and targets is not None:
                pin_base = cand.clone()
                pin_base[pins] = targets
                proposed = pin_base + updates_free
                if self.bptt_unroll:
                    pin_base_det = cand_det_k.clone()
                    pin_base_det[pins] = targets
                    local_proposed = pin_base_det + updates_free
                else:
                    local_proposed = proposed
            else:
                proposed = cand + updates_free
                local_proposed = (cand_det_k + updates_free) if self.bptt_unroll else proposed

            with torch.no_grad():
                prop_det = proposed.detach()
                proj_slices: list[torch.Tensor] = []
                any_refreshed = False
                off = 0
                for ep, sz in zip(group, sizes):
                    p_sl = prop_det[off:off + sz]
                    c_sl = cand_det_k[off:off + sz]
                    off += sz
                    x_p = project_obb_dat(p_sl, c_sl, ep.box_c_curr, ep.box_r_curr, ep.half_extents, dat_gamma=ep.dat_gamma)
                    if ep.dat is not None:
                        pr = ep.dat.project(ep.collision_snapshot, x_p, c_sl)
                        x_p = project_obb_dat(
                            pr.positions.detach(), c_sl, ep.box_c_curr, ep.box_r_curr, ep.half_extents, dat_gamma=ep.dat_gamma,
                        )
                        if bool(pr.needs_refresh[:1].item()) and ep.detector is not None:
                            new_pairs = ep.detector.detect(x_p.float(), ep.query_radius, capture=False)
                            ep.collision_snapshot = ContactSnapshot(x_p.detach().clone(), new_pairs)
                            dat_refresh_cnt += 1
                            any_refreshed = True
                    if ep.pin_targets is not None and bool(ep.model.pinned.any()):
                        x_p = x_p.clone()
                        x_p[ep.model.pinned] = ep.pin_targets
                    # Refresh OBB contact planes at projected positions for accurate normal/friction evaluation
                    ep.body_contact, _ = obb_contact_planes(
                        x_p, ep.box_c_curr, ep.box_r_curr, ep.box_c_prev, ep.box_r_prev, ep.half_extents,
                    )
                    proj_slices.append(x_p)
                proj_det = torch.cat(proj_slices, dim=0)
                diff = prop_det - proj_det
                dnorm = diff.norm(dim=-1, keepdim=True)
                trunc_mask = (dnorm.squeeze(-1) > 1e-7) & (~pinned)
                clip_frac_sum_t = clip_frac_sum_t + trunc_mask.sum().float() / free_cnt_f
                clip_frac_cnt += 1
                wall_dir = torch.where(dnorm > 1e-9, diff / dnorm.clamp_min(1e-9), torch.zeros_like(diff))
                waste_grad = None
                if self.dat_waste_weight > 0.0:
                    prop_step = (prop_det - cand_det_k).masked_fill(pin_mask, 0.0)
                    ep_prop_norm = segment_reduce(
                        prop_step.square().sum(dim=-1), "sum", lengths=lengths, unsafe=True,
                    ).sqrt().clamp_min(1e-6)
                    waste_grad = (self.dat_waste_weight * diff / ep_prop_norm[node_ids, None]).masked_fill(pin_mask, 0.0)
                # Rebuild packed trajectories because OBB contact planes (and possibly self-contact pairs) refreshed
                packed_energy = _PackedManipEnergy(group)
                u_after = u_grad = None
                if self.dat_unproj_weight > 0.0:
                    u_after, u_grad = packed_energy.total_and_gradient(prop_det)
                if any_refreshed:
                    pass

            proposal = proposed + (proj_det - proposed.detach())
            local_proposal = (local_proposed + (proj_det - local_proposed.detach())) if self.bptt_unroll else proposal

            with torch.no_grad():
                after, proposal_grad = packed_energy.total_and_gradient(proposal.detach())
                prop_ok = segment_reduce(
                    torch.isfinite(proposal.detach()).all(-1).float(), "min", lengths=lengths, unsafe=True,
                ).bool()
                grad_ok = segment_reduce(
                    torch.isfinite(proposal_grad).all(-1).float(), "min", lengths=lengths, unsafe=True,
                ).bool()
                step_ok = (
                    torch.isfinite(after) & prop_ok & grad_ok
                    & torch.isfinite(next_log_scale).reshape(len(selected), -1).all(dim=-1)
                )
                monotone_hits_t = monotone_hits_t + (after <= e_prev + 1e-5 * e_prev.abs()).sum()
                monotone_total += len(selected)
                g_before_free = true_raw_grad.detach().float()
                g_after_free = proposal_grad.detach().float().masked_fill(pin_mask, 0.0)
                dx_free = (proposal.detach() - cand_det_k).float().masked_fill(pin_mask, 0.0)
                g_before_sq = segment_reduce(
                    g_before_free.square().sum(dim=-1), "sum", lengths=lengths, unsafe=True,
                )
                g_after_sq = segment_reduce(
                    g_after_free.square().sum(dim=-1), "sum", lengths=lengths, unsafe=True,
                )
                gp_s = segment_reduce(
                    (g_before_free * dx_free).sum(dim=-1), "sum", lengths=lengths, unsafe=True,
                )
                gc_s = segment_reduce(
                    (g_after_free * dx_free).sum(dim=-1), "sum", lengths=lengths, unsafe=True,
                )
                # Scale-invariant valley-crossing overshoot ratio: 0 whenever gc_s <= 0 (no valley crossing),
                # >0 when step crosses the valley floor ((gp_s < 0) & (gc_s > 0)) across all 12 orders of energy.
                valley_ov = torch.where(
                    (gp_s < -1e-12) & (gc_s > 0.0),
                    (gc_s / (-gp_s).clamp_min(1e-12)).clamp(0.0, 1e4),
                    torch.zeros_like(gp_s),
                )
                ov_rel = ((after - e_prev).clamp_min(0.0) / (e_prev.abs() + 1e-6)).clamp(0.0, 1e4)
                g_jump_rel = ((g_after_sq / g_before_sq.clamp_min(1e-12)) - 4.0).clamp(0.0, 1e4)
                e_prev = torch.where(step_ok, after, e_prev)
                next_hess6: torch.Tensor | None = None
                next_inertia_diag: torch.Tensor | None = None
                if need_any_hess and (need_loss_hess or k + 1 < k_steps):
                    next_hess6, next_inertia_diag = _eval_hess(proposal.detach())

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

            e_local = _TotalEnergyNormalized.apply(
                local_proposal, after_clean, clean_prop_grad,
                node_ids, lengths, tuple(sizes),
                self.grad_norm_mode, self.grad_asinh_scale, clean_waste, wall_dir, pinned,
            )
            if u_clean is not None and u_after_clean is not None:
                u_local = _TotalEnergyNormalized.apply(
                    local_proposed, u_after_clean, u_clean,
                    node_ids, lengths, tuple(sizes),
                    self.grad_norm_mode, self.grad_asinh_scale, None, None, pinned,
                )
                local_loss_ep = (1.0 - self.dat_unproj_weight) * e_local + self.dat_unproj_weight * u_local
            else:
                local_loss_ep = e_local
            ep_mag_w: torch.Tensor | None = None
            if self.mag_weight or self.overshoot_weight > 0.0:
                with torch.no_grad():
                    w_ep = torch.ones_like(local_loss_ep)
                    if self.mag_weight:
                        gk_ep_norm = segment_reduce(
                            clean_prop_grad.float().square().sum(dim=-1), "sum", lengths=lengths, unsafe=True,
                        ).sqrt()
                        w_ep = w_ep * torch.log1p((gk_ep_norm / g0_ep_norm).clamp(0.0, 1e4)).clamp(0.25, 6.0).to(w_ep.dtype)
                    if self.overshoot_weight > 0.0:
                        w_ov = (
                            1.0
                            + self.overshoot_weight * torch.log1p(ov_rel + valley_ov)
                            + 0.5 * self.overshoot_weight * torch.log1p(g_jump_rel)
                        ).clamp(1.0, 10.0).to(w_ep.dtype)
                        w_ep = w_ep * w_ov
                    ep_mag_w = w_ep
                local_mean = _safe_masked_mean(local_loss_ep * ep_mag_w, episode_ok & step_ok)
            else:
                local_mean = _safe_masked_mean(local_loss_ep, episode_ok & step_ok)
            if self.bptt_unroll and k == k_steps - 1:
                e_term = _TotalEnergyNormalized.apply(
                    proposal, after_clean, clean_prop_grad,
                    node_ids, lengths, tuple(sizes),
                    self.grad_norm_mode, self.grad_asinh_scale, clean_waste, wall_dir, pinned,
                )
                if u_clean is not None and u_after_clean is not None:
                    u_term = _TotalEnergyNormalized.apply(
                        proposed, u_after_clean, u_clean,
                        node_ids, lengths, tuple(sizes),
                        self.grad_norm_mode, self.grad_asinh_scale, None, None, pinned,
                    )
                    term_loss_ep = (1.0 - self.dat_unproj_weight) * e_term + self.dat_unproj_weight * u_term
                else:
                    term_loss_ep = e_term
                term_weighted = term_loss_ep * ep_mag_w if ep_mag_w is not None else term_loss_ep
                w_loss = 0.5 * weights[k] * local_mean + 0.5 * _safe_masked_mean(term_weighted, episode_ok & step_ok)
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
                hess6 = torch.where(ok_nodes & torch.isfinite(next_hess6), next_hess6, hess6) if hess6 is not None else next_hess6
            if next_inertia_diag is not None:
                inertia_diag = next_inertia_diag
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
                    "min", lengths=lengths, unsafe=True,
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
                    next_log_scale[idx_i:idx_i + 1].detach(),
                    lat_i,
                    positions=c_i[None].detach(),
                    krylov_s=ks_i,
                    krylov_y=ky_i,
                    krylov_valid=kv_i,
                    krylov_ptr=kp_i,
                )
                ep.iteration += k_steps
                if ep.iteration >= ep.budget:
                    dt = float(ep.model.config.dt)
                    ratios = ep.model.edge_ratios(c_i)
                    if float((ratios > 4.0).float().mean().item()) > 0.05:
                        self._reset(slot, step)
                        continue
                    ep.velocity = (c_i - ep.positions) / dt
                    ep.positions = c_i.clone()
                    ep.frame += 1
                    ep.iteration = 0
                    if ep.frame >= ep.horizon:
                        self._reset(slot, step)
                        continue
                    t_nxt = (ep.frame + 1) * dt
                    c_prev, r_prev = ep.box_c_curr.clone(), ep.box_r_curr.clone()
                    c_tgt, r_tgt = ep.box_pose_at(t_nxt)
                    c_nxt, r_nxt = self._safe_advance_boxes(ep.positions, c_prev, r_prev, c_tgt, r_tgt, ep.half_extents)
                    ep.box_c_prev, ep.box_r_prev = c_prev, r_prev
                    ep.box_c_curr, ep.box_r_curr = c_nxt, r_nxt
                    ep.body_contact, _ = obb_contact_planes(
                        ep.positions, c_nxt, r_nxt, c_prev, r_prev, ep.half_extents,
                    )
                    if ep.detector is not None:
                        pairs_n = ep.detector.detect(ep.positions.float(), ep.query_radius, capture=False)
                        ep.collision_snapshot = ContactSnapshot(ep.positions.clone(), pairs_n)
                    ep.pin_targets = ep.pins_at(t_nxt)
                    ep.inertial = ep.positions + dt * ep.velocity
                    if ep.pin_targets is not None and bool(ep.model.pinned.any()):
                        ep.inertial[ep.model.pinned] = ep.pin_targets
                    elif bool(ep.model.pinned.any()):
                        ep.inertial[ep.model.pinned] = ep.positions[ep.model.pinned]
                    cand_n = project_obb_dat(
                        ep.inertial, ep.positions, c_nxt, r_nxt, ep.half_extents, dat_gamma=ep.dat_gamma,
                    )
                    if ep.dat is not None:
                        pr_n = ep.dat.project(ep.collision_snapshot, cand_n, ep.positions)
                        cand_n = project_obb_dat(
                            pr_n.positions.detach(), ep.positions, c_nxt, r_nxt, ep.half_extents, dat_gamma=ep.dat_gamma,
                        )
                    if ep.pin_targets is not None and bool(ep.model.pinned.any()):
                        cand_n[ep.model.pinned] = ep.pin_targets
                    ep.candidate = cand_n
                    if self.cold_reset_prob > 0.0 and float(self.rng.random()) < self.cold_reset_prob:
                        ep.history = self.network.initial_history(ep.positions[None])

        stats = FamilyStats(
            rho_K=float(scalars[0]),
            monotone_rate=int(scalars[1]) / max(1, monotone_total),
            resets=self.resets,
            valid_frac=float(scalars[3]),
            loss=float(scalars[4]) if total_loss is not None else 0.0,
            clip_frac=(float(scalars[2]) / clip_frac_cnt) if clip_frac_cnt > 0 else 0.0,
            dat_refreshes=float(dat_refresh_cnt),
            body_pen_verts=0.0,
        )
        if scalars[5] <= 0.5:
            return None, stats
        return total_loss, stats
