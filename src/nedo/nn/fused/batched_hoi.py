"""Packed Multi-Environment Batched HOI Solver & Zero-Sync CUDA Graph Engine (PROB-007).

Provides a strictly slot-isolated, zero host-sync packed batch engine targeting M3a
(B=16 @ >= 60Hz) and M3b (B=64 @ >= 60Hz) with ~1.5k nodes/env:
  1. ``PackedHOIState``: contiguous ``(B, N, 3)`` multi-env state with heterogeneous
     per-env masses, stiffnesses, Coulomb friction coefficients, and rigid gripper planes.
  2. CSR-gather Warp kernels (zero atomic_add contention -> bit-exact slot determinism,
     zero cross-slot contamination, zero host-device syncs):
       - ``_batched_hoi_eval_kernel``: elastic stretch + inertia + C^2 IPC log-barrier +
         lagged-load Coulomb friction (with SPD tangential Hessian).
       - ``_batched_hoi_fused_step_kernel``: fused eval + float64 3x3 SPD block solve +
         unilateral DAT plane truncation + trust-radius clamp.
       - ``_batched_dat_project_kernel``: zero-sync batched unilateral DAT plane projection
         for hybrid packed GNN (``MultigridOptimizer.forward_packed``) + DAT steps.
  3. ``BatchedHOIEngine``: single-graph ``torch.cuda.CUDAGraph()`` capture across K solver
     iterations with strict per-slot determinism (<= 1e-4 m gate; bit-exact in fused mode).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import warp as wp

from ...state import History
from ...warp_utils import KernelLauncher, from_torch, warp_stream
from ..coarsening import join_multigrid_graphs
from ..features import extract_packed_features
from ..network import MeshGraph

wp.set_module_options({"enable_backward": False})


@wp.func
def _ipc_barrier_val_grad_hess(gap: float, d_hat: float, kappa: float, eps: float):
    """C^2 IPC log-barrier first & second derivatives w.r.t. gap (positive-definite)."""
    if gap >= d_hat:
        return float(0.0), float(0.0)
    g = wp.max(gap, eps)
    inv_g = 1.0 / g
    diff = g - d_hat
    log_term = wp.log(g / d_hat)
    # b(g) = -kappa * (g - d_hat)^2 * ln(g / d_hat)
    # b'(g) = -kappa * (2*(g - d_hat)*ln(g/d_hat) + (g - d_hat)^2 / g) <= 0
    # b''(g) = -kappa * (2*ln(g/d_hat) + 4*(g - d_hat)/g - (g - d_hat)^2 / g^2) >= 0
    grad = -kappa * (2.0 * diff * log_term + diff * diff * inv_g)
    hess = -kappa * (2.0 * log_term + 4.0 * diff * inv_g - diff * diff * inv_g * inv_g)
    return grad, wp.max(hess, float(0.0))


@wp.func
def _solve_sym3x3_f64_wp(
    h00: float,
    h11: float,
    h22: float,
    h01: float,
    h02: float,
    h12: float,
    r0: float,
    r1: float,
    r2: float,
) -> wp.vec3:
    """Float64 regularized symmetric 3x3 linear solve ``H x = r`` with diagonal fallback."""
    a00 = wp.float64(h00)
    a11 = wp.float64(h11)
    a22 = wp.float64(h22)
    a01 = wp.float64(h01)
    a02 = wp.float64(h02)
    a12 = wp.float64(h12)
    tr = (wp.abs(a00) + wp.abs(a11) + wp.abs(a22)) / wp.float64(3.0)
    reg = wp.max(wp.float64(1.0e-5) * tr, wp.float64(1.0e-9))
    d00 = a00 + reg
    d11 = a11 + reg
    d22 = a22 + reg

    c00 = d11 * d22 - a12 * a12
    c01 = a02 * a12 - a01 * d22
    c02 = a01 * a12 - a02 * d11
    c11 = d00 * d22 - a02 * a02
    c12 = a01 * a02 - d00 * a12
    c22 = d00 * d11 - a01 * a01

    det = d00 * c00 + a01 * c01 + a02 * c02
    det_scale = wp.max(wp.abs(d00 * d11 * d22), wp.float64(1.0e-30))
    rhs0 = wp.float64(r0)
    rhs1 = wp.float64(r1)
    rhs2 = wp.float64(r2)
    if det > wp.float64(1.0e-12) * det_scale:
        inv_det = wp.float64(1.0) / det
        x0 = (c00 * rhs0 + c01 * rhs1 + c02 * rhs2) * inv_det
        x1 = (c01 * rhs0 + c11 * rhs1 + c12 * rhs2) * inv_det
        x2 = (c02 * rhs0 + c12 * rhs1 + c22 * rhs2) * inv_det
        return wp.vec3(float(x0), float(x1), float(x2))
    return wp.vec3(
        float(rhs0 / wp.max(wp.abs(d00), wp.float64(1.0e-9))),
        float(rhs1 / wp.max(wp.abs(d11), wp.float64(1.0e-9))),
        float(rhs2 / wp.max(wp.abs(d22), wp.float64(1.0e-9))),
    )


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _batched_hoi_eval_kernel(
    x_cand: wp.array2d[wp.vec3],
    x_prev: wp.array2d[wp.vec3],
    inertial: wp.array2d[wp.vec3],
    pinned: wp.array2d[wp.uint8],
    mass: wp.array2d[float],
    row_ptr: wp.array[wp.int32],
    nbr_idx: wp.array[wp.int32],
    nbr_edge_id: wp.array[wp.int32],
    edge_rest_len: wp.array2d[float],
    edge_stiffness: wp.array2d[float],
    plane_origins: wp.array2d[wp.vec3],
    plane_normals: wp.array2d[wp.vec3],
    plane_disp: wp.array2d[wp.vec3],
    friction: wp.array[float],
    inv_dt2: float,
    d_hat: float,
    kappa_ipc: float,
    barrier_eps: float,
    fric_eps: float,
    grad_out: wp.array2d[wp.vec3],
    hess6_out: wp.array3d[float],
):
    b, v = wp.tid()
    n_planes = plane_origins.shape[1]
    if pinned[b, v] != wp.uint8(0):
        grad_out[b, v] = wp.vec3(0.0, 0.0, 0.0)
        inert_p = wp.max(mass[b, v] * inv_dt2, 1.0e-6)
        hess6_out[b, v, 0] = inert_p
        hess6_out[b, v, 1] = inert_p
        hess6_out[b, v, 2] = inert_p
        hess6_out[b, v, 3] = 0.0
        hess6_out[b, v, 4] = 0.0
        hess6_out[b, v, 5] = 0.0
        return

    pv = x_cand[b, v]
    inert_k = mass[b, v] * inv_dt2
    di = pv - inertial[b, v]
    gx = float(inert_k * di[0])
    gy = float(inert_k * di[1])
    gz = float(inert_k * di[2])
    h00 = float(inert_k)
    h11 = float(inert_k)
    h22 = float(inert_k)
    h01 = float(0.0)
    h02 = float(0.0)
    h12 = float(0.0)

    # 1. Deterministic CSR-gather elastic stretch gradient & SPD 3x3 Hessian (zero atomic contention).
    start = int(row_ptr[v])
    end = int(row_ptr[v + 1])
    for ptr in range(start, end):
        u = int(nbr_idx[ptr])
        eid = int(nbr_edge_id[ptr])
        diff = pv - x_cand[b, u]
        dist = wp.sqrt(wp.dot(diff, diff) + 1.0e-12)
        l0 = edge_rest_len[b, eid]
        ke = edge_stiffness[b, eid]
        inv_l0 = 1.0 / wp.max(l0, 1.0e-6)
        strain = (dist - l0) * inv_l0
        dir_v = diff / dist
        f_mag = ke * strain * inv_l0
        gx += f_mag * dir_v[0]
        gy += f_mag * dir_v[1]
        gz += f_mag * dir_v[2]

        # SPD projected Hessian of spring energy: ke/l0^2 * d d^T + max(f_mag / dist, 0) * (I - d d^T)
        k_par = ke * inv_l0 * inv_l0
        k_perp = wp.max(f_mag / dist, float(0.0))
        dk = k_par - k_perp
        h00 += k_perp + dk * dir_v[0] * dir_v[0]
        h11 += k_perp + dk * dir_v[1] * dir_v[1]
        h22 += k_perp + dk * dir_v[2] * dir_v[2]
        h01 += dk * dir_v[0] * dir_v[1]
        h02 += dk * dir_v[0] * dir_v[2]
        h12 += dk * dir_v[1] * dir_v[2]

    # 2. Multi-plane C^2 IPC barrier + lagged-load Coulomb friction with SPD tangential Hessian.
    mu = friction[b]
    dx_node = pv - x_prev[b, v]
    for p in range(n_planes):
        po = plane_origins[b, p]
        pn = plane_normals[b, p]
        gap = wp.dot(pv - po, pn)
        if gap < d_hat:
            bg, bh = _ipc_barrier_val_grad_hess(gap, d_hat, kappa_ipc, barrier_eps)
            gx += bg * pn[0]
            gy += bg * pn[1]
            gz += bg * pn[2]
            h00 += bh * pn[0] * pn[0]
            h11 += bh * pn[1] * pn[1]
            h22 += bh * pn[2] * pn[2]
            h01 += bh * pn[0] * pn[1]
            h02 += bh * pn[0] * pn[2]
            h12 += bh * pn[1] * pn[2]

            if mu > 0.0 and fric_eps > 0.0:
                fn = wp.max(-bg, float(0.0))
                rel = dx_node - plane_disp[b, p]
                rel_t = rel - pn * wp.dot(rel, pn)
                u_norm = wp.sqrt(wp.dot(rel_t, rel_t))
                if u_norm > 1.0e-12:
                    t_hat = rel_t / u_norm
                    if u_norm < fric_eps:
                        s = u_norm / fric_eps
                        f1 = (2.0 * s - s * s) * (mu * fn)
                        kt_par = (2.0 * (1.0 - s) / fric_eps) * (mu * fn)
                    else:
                        f1 = mu * fn
                        kt_par = float(0.0)
                    kt_perp = f1 / u_norm
                    gx += f1 * t_hat[0]
                    gy += f1 * t_hat[1]
                    gz += f1 * t_hat[2]
                    # Tangential SPD block: kt_par * t t^T + kt_perp * (I - n n^T - t t^T)
                    h00 += kt_perp * (1.0 - pn[0] * pn[0]) + (kt_par - kt_perp) * t_hat[0] * t_hat[0]
                    h11 += kt_perp * (1.0 - pn[1] * pn[1]) + (kt_par - kt_perp) * t_hat[1] * t_hat[1]
                    h22 += kt_perp * (1.0 - pn[2] * pn[2]) + (kt_par - kt_perp) * t_hat[2] * t_hat[2]
                    h01 += -kt_perp * pn[0] * pn[1] + (kt_par - kt_perp) * t_hat[0] * t_hat[1]
                    h02 += -kt_perp * pn[0] * pn[2] + (kt_par - kt_perp) * t_hat[0] * t_hat[2]
                    h12 += -kt_perp * pn[1] * pn[2] + (kt_par - kt_perp) * t_hat[1] * t_hat[2]
                else:
                    kt0 = (2.0 / fric_eps) * (mu * fn)
                    h00 += kt0 * (1.0 - pn[0] * pn[0])
                    h11 += kt0 * (1.0 - pn[1] * pn[1])
                    h22 += kt0 * (1.0 - pn[2] * pn[2])
                    h01 += -kt0 * pn[0] * pn[1]
                    h02 += -kt0 * pn[0] * pn[2]
                    h12 += -kt0 * pn[1] * pn[2]

    grad_out[b, v] = wp.vec3(gx, gy, gz)
    hess6_out[b, v, 0] = h00
    hess6_out[b, v, 1] = h11
    hess6_out[b, v, 2] = h22
    hess6_out[b, v, 3] = h01
    hess6_out[b, v, 4] = h02
    hess6_out[b, v, 5] = h12


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _batched_hoi_fused_step_kernel(
    x_cand: wp.array2d[wp.vec3],
    x_prev: wp.array2d[wp.vec3],
    inertial: wp.array2d[wp.vec3],
    pinned: wp.array2d[wp.uint8],
    mass: wp.array2d[float],
    row_ptr: wp.array[wp.int32],
    nbr_idx: wp.array[wp.int32],
    nbr_edge_id: wp.array[wp.int32],
    edge_rest_len: wp.array2d[float],
    edge_stiffness: wp.array2d[float],
    plane_origins: wp.array2d[wp.vec3],
    plane_normals: wp.array2d[wp.vec3],
    plane_disp: wp.array2d[wp.vec3],
    friction: wp.array[float],
    inv_dt2: float,
    d_hat: float,
    kappa_ipc: float,
    barrier_eps: float,
    fric_eps: float,
    damping: float,
    dat_gamma: float,
    dat_radius: float,
    x_next_out: wp.array2d[wp.vec3],
):
    """Single fused zero-sync iteration: CSR elastic + IPC/Friction + f64 3x3 solve + unilateral DAT."""
    b, v = wp.tid()
    pv = x_cand[b, v]
    if pinned[b, v] != wp.uint8(0):
        x_next_out[b, v] = pv
        return

    inert_k = mass[b, v] * inv_dt2
    di = pv - inertial[b, v]
    gx = float(inert_k * di[0])
    gy = float(inert_k * di[1])
    gz = float(inert_k * di[2])
    h00 = float(inert_k)
    h11 = float(inert_k)
    h22 = float(inert_k)
    h01 = float(0.0)
    h02 = float(0.0)
    h12 = float(0.0)

    start = int(row_ptr[v])
    end = int(row_ptr[v + 1])
    for ptr in range(start, end):
        u = int(nbr_idx[ptr])
        eid = int(nbr_edge_id[ptr])
        diff = pv - x_cand[b, u]
        dist = wp.sqrt(wp.dot(diff, diff) + 1.0e-12)
        l0 = edge_rest_len[b, eid]
        ke = edge_stiffness[b, eid]
        inv_l0 = 1.0 / wp.max(l0, 1.0e-6)
        strain = (dist - l0) * inv_l0
        dir_v = diff / dist
        f_mag = ke * strain * inv_l0
        gx += f_mag * dir_v[0]
        gy += f_mag * dir_v[1]
        gz += f_mag * dir_v[2]

        k_par = ke * inv_l0 * inv_l0
        k_perp = wp.max(f_mag / dist, float(0.0))
        dk = k_par - k_perp
        h00 += k_perp + dk * dir_v[0] * dir_v[0]
        h11 += k_perp + dk * dir_v[1] * dir_v[1]
        h22 += k_perp + dk * dir_v[2] * dir_v[2]
        h01 += dk * dir_v[0] * dir_v[1]
        h02 += dk * dir_v[0] * dir_v[2]
        h12 += dk * dir_v[1] * dir_v[2]

    n_planes = plane_origins.shape[1]
    mu = friction[b]
    dx_node = pv - x_prev[b, v]
    for p in range(n_planes):
        po = plane_origins[b, p]
        pn = plane_normals[b, p]
        gap = wp.dot(pv - po, pn)
        if gap < d_hat:
            bg, bh = _ipc_barrier_val_grad_hess(gap, d_hat, kappa_ipc, barrier_eps)
            gx += bg * pn[0]
            gy += bg * pn[1]
            gz += bg * pn[2]
            h00 += bh * pn[0] * pn[0]
            h11 += bh * pn[1] * pn[1]
            h22 += bh * pn[2] * pn[2]
            h01 += bh * pn[0] * pn[1]
            h02 += bh * pn[0] * pn[2]
            h12 += bh * pn[1] * pn[2]

            if mu > 0.0 and fric_eps > 0.0:
                fn = wp.max(-bg, float(0.0))
                rel = dx_node - plane_disp[b, p]
                rel_t = rel - pn * wp.dot(rel, pn)
                u_norm = wp.sqrt(wp.dot(rel_t, rel_t))
                if u_norm > 1.0e-12:
                    t_hat = rel_t / u_norm
                    if u_norm < fric_eps:
                        s = u_norm / fric_eps
                        f1 = (2.0 * s - s * s) * (mu * fn)
                        kt_par = (2.0 * (1.0 - s) / fric_eps) * (mu * fn)
                    else:
                        f1 = mu * fn
                        kt_par = float(0.0)
                    kt_perp = f1 / u_norm
                    gx += f1 * t_hat[0]
                    gy += f1 * t_hat[1]
                    gz += f1 * t_hat[2]
                    h00 += kt_perp * (1.0 - pn[0] * pn[0]) + (kt_par - kt_perp) * t_hat[0] * t_hat[0]
                    h11 += kt_perp * (1.0 - pn[1] * pn[1]) + (kt_par - kt_perp) * t_hat[1] * t_hat[1]
                    h22 += kt_perp * (1.0 - pn[2] * pn[2]) + (kt_par - kt_perp) * t_hat[2] * t_hat[2]
                    h01 += -kt_perp * pn[0] * pn[1] + (kt_par - kt_perp) * t_hat[0] * t_hat[1]
                    h02 += -kt_perp * pn[0] * pn[2] + (kt_par - kt_perp) * t_hat[0] * t_hat[2]
                    h12 += -kt_perp * pn[1] * pn[2] + (kt_par - kt_perp) * t_hat[1] * t_hat[2]
                else:
                    kt0 = (2.0 / fric_eps) * (mu * fn)
                    h00 += kt0 * (1.0 - pn[0] * pn[0])
                    h11 += kt0 * (1.0 - pn[1] * pn[1])
                    h22 += kt0 * (1.0 - pn[2] * pn[2])
                    h01 += -kt0 * pn[0] * pn[1]
                    h02 += -kt0 * pn[0] * pn[2]
                    h12 += -kt0 * pn[1] * pn[2]

    step = _solve_sym3x3_f64_wp(h00, h11, h22, h01, h02, h12, -gx, -gy, -gz) * damping

    # Sphere trust-radius clamp + unilateral DAT plane truncation (guarantees zero penetration).
    step_len = wp.length(step)
    if step_len > dat_radius and step_len > 1.0e-12:
        step = step * (dat_radius / step_len)

    t_dat = float(1.0)
    for p in range(n_planes):
        po = plane_origins[b, p]
        pn = plane_normals[b, p]
        gap = wp.dot(pv - po, pn)
        vn = wp.dot(step, pn)
        if vn < -1.0e-12 and gap > 0.0:
            t_p = dat_gamma * gap / (-vn)
            t_dat = wp.min(t_dat, wp.clamp(t_p, float(0.0), float(1.0)))

    x_next_out[b, v] = pv + step * t_dat


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _batched_dat_project_kernel(
    x_curr: wp.array2d[wp.vec3],
    x_prop: wp.array2d[wp.vec3],
    pinned: wp.array2d[wp.uint8],
    plane_origins: wp.array2d[wp.vec3],
    plane_normals: wp.array2d[wp.vec3],
    dat_gamma: float,
    dat_radius: float,
    x_out: wp.array2d[wp.vec3],
):
    """Zero-sync batched unilateral DAT plane truncation & sphere trust-radius clamp."""
    b, v = wp.tid()
    pv = x_curr[b, v]
    if pinned[b, v] != wp.uint8(0):
        x_out[b, v] = pv
        return
    step = x_prop[b, v] - pv
    step_len = wp.length(step)
    if step_len > dat_radius and step_len > 1.0e-12:
        step = step * (dat_radius / step_len)
    t_dat = float(1.0)
    n_planes = plane_origins.shape[1]
    for p in range(n_planes):
        po = plane_origins[b, p]
        pn = plane_normals[b, p]
        gap = wp.dot(pv - po, pn)
        vn = wp.dot(step, pn)
        if vn < -1.0e-12 and gap > 0.0:
            t_p = dat_gamma * gap / (-vn)
            t_dat = wp.min(t_dat, wp.clamp(t_p, float(0.0), float(1.0)))
    x_out[b, v] = pv + step * t_dat


@dataclass
class PackedHOIState:
    """Contiguous packed multi-environment HOI state (B environments x N nodes)."""

    positions: torch.Tensor        # (B, N, 3) float32
    velocity: torch.Tensor         # (B, N, 3) float32
    rest: torch.Tensor             # (B, N, 3) float32
    pinned: torch.Tensor           # (B, N) uint8 / bool
    mass: torch.Tensor             # (B, N) float32
    edge_rest_len: torch.Tensor    # (B, E) float32
    edge_stiffness: torch.Tensor   # (B, E) float32
    plane_origins: torch.Tensor    # (B, P, 3) float32
    plane_normals: torch.Tensor    # (B, P, 3) float32
    plane_disp: torch.Tensor       # (B, P, 3) float32
    friction: torch.Tensor         # (B,) float32

    @property
    def batch_size(self) -> int:
        return int(self.positions.shape[0])

    @property
    def num_nodes(self) -> int:
        return int(self.positions.shape[1])

    def clone(self) -> PackedHOIState:
        return PackedHOIState(
            positions=self.positions.clone(),
            velocity=self.velocity.clone(),
            rest=self.rest.clone(),
            pinned=self.pinned.clone(),
            mass=self.mass.clone(),
            edge_rest_len=self.edge_rest_len.clone(),
            edge_stiffness=self.edge_stiffness.clone(),
            plane_origins=self.plane_origins.clone(),
            plane_normals=self.plane_normals.clone(),
            plane_disp=self.plane_disp.clone(),
            friction=self.friction.clone(),
        )


def build_csr_from_edges(edges: torch.Tensor, num_nodes: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build deterministic symmetric CSR neighbor list + edge IDs for zero-atomic Warp gather."""
    device = edges.device
    u = edges[:, 0].to(torch.int64)
    v = edges[:, 1].to(torch.int64)
    eid = torch.arange(len(edges), dtype=torch.int64, device=device)
    src = torch.cat((u, v), dim=0)
    dst = torch.cat((v, u), dim=0)
    eids = torch.cat((eid, eid), dim=0)
    # Sort deterministically by (src, dst) so every environment/run gathers in identical order.
    key = src * int(num_nodes) + dst
    order = torch.argsort(key, stable=True)
    src_s = src[order]
    dst_s = dst[order].to(torch.int32).contiguous()
    eids_s = eids[order].to(torch.int32).contiguous()
    counts = torch.bincount(src_s, minlength=num_nodes)
    row_ptr = torch.cat((counts.new_zeros(1), counts.cumsum(0))).to(torch.int32).contiguous()
    return row_ptr, dst_s, eids_s


def build_packed_hoi_cloth_batch(
    batch_size: int,
    *,
    grid_n: int = 39,
    device: torch.device | str = "cuda",
    heterogeneous: bool = False,
    seed: int = 42,
) -> tuple[PackedHOIState, torch.Tensor]:
    """Build a packed B-environment HOI deformable-patch + dual rigid-gripper benchmark batch.

    Default ``grid_n=39`` yields ``1,521`` nodes/env (~1.5k nodes/env per M3a/M3b spec).
    Returns ``(state, undirected_edges)``.
    """
    dev = torch.device(device)
    B = int(batch_size)
    xs = torch.linspace(-0.18, 0.18, grid_n, device=dev, dtype=torch.float32)
    zs = torch.linspace(-0.18, 0.18, grid_n, device=dev, dtype=torch.float32)
    gx, gz = torch.meshgrid(xs, zs, indexing="ij")
    base_rest = torch.stack((gx, torch.full_like(gx, 0.015), gz), dim=-1).reshape(-1, 3)
    N = int(base_rest.shape[0])

    idx = torch.arange(N, device=dev, dtype=torch.int64).reshape(grid_n, grid_n)
    e_h = torch.stack((idx[:, :-1].reshape(-1), idx[:, 1:].reshape(-1)), dim=1)
    e_v = torch.stack((idx[:-1, :].reshape(-1), idx[1:, :].reshape(-1)), dim=1)
    e_d = torch.stack((idx[:-1, :-1].reshape(-1), idx[1:, 1:].reshape(-1)), dim=1)
    edges = torch.cat((e_h, e_v, e_d), dim=0).contiguous()
    E = int(edges.shape[0])

    rest = base_rest[None].expand(B, N, 3).clone().contiguous()
    positions = rest.clone()
    velocity = torch.zeros_like(positions)

    pinned_1 = torch.zeros(N, dtype=torch.uint8, device=dev)
    pinned_1[0] = 1
    pinned_1[grid_n - 1] = 1
    pinned = pinned_1[None].expand(B, N).clone().contiguous()

    base_mass = torch.full((B, N), 0.25 / N, dtype=torch.float32, device=dev)
    base_l0 = (base_rest[edges[:, 1]] - base_rest[edges[:, 0]]).norm(dim=-1)[None].expand(B, E).clone().contiguous()
    base_k = torch.full((B, E), 2.5e3, dtype=torch.float32, device=dev)
    friction = torch.full((B,), 0.45, dtype=torch.float32, device=dev)

    # Two rigid contact planes per env: table below (y=0, n=+y) and upper gripper pad (y=0.030, n=-y).
    p_orig_1 = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.030, 0.0]], dtype=torch.float32, device=dev)
    p_norm_1 = torch.tensor([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]], dtype=torch.float32, device=dev)
    p_disp_1 = torch.tensor([[0.0, 0.0, 0.0], [0.0005, -0.0008, 0.0]], dtype=torch.float32, device=dev)
    plane_origins = p_orig_1[None].expand(B, 2, 3).clone().contiguous()
    plane_normals = p_norm_1[None].expand(B, 2, 3).clone().contiguous()
    plane_disp = p_disp_1[None].expand(B, 2, 3).clone().contiguous()

    if heterogeneous and B > 1:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        m_scale = (0.7 + 0.6 * torch.rand((B, 1), generator=gen)).to(dev)
        k_scale = (0.5 + 1.5 * torch.rand((B, 1), generator=gen)).to(dev)
        mu_vals = (0.15 + 0.65 * torch.rand((B,), generator=gen)).to(dev)
        base_mass = base_mass * m_scale
        base_k = base_k * k_scale
        friction = mu_vals

    state = PackedHOIState(
        positions=positions,
        velocity=velocity,
        rest=rest,
        pinned=pinned,
        mass=base_mass,
        edge_rest_len=base_l0,
        edge_stiffness=base_k,
        plane_origins=plane_origins,
        plane_normals=plane_normals,
        plane_disp=plane_disp,
        friction=friction,
    )
    return state, edges


class BatchedHOIEngine:
    """Zero-sync packed multi-environment HOI stepper with optional CUDA Graph capture & packed GNN."""

    def __init__(
        self,
        state: PackedHOIState,
        edges: torch.Tensor,
        *,
        dt: float = 1.0 / 60.0,
        gravity: float = -9.81,
        d_hat: float = 0.0025,
        kappa_ipc: float = 5.0e4,
        barrier_eps: float = 1.0e-5,
        fric_eps: float = 1.0e-3,
        damping: float = 0.75,
        dat_gamma: float = 0.85,
        dat_radius: float = 0.0085,
        K: int = 8,
        network: Any | None = None,
        use_cuda_graph: bool = True,
    ) -> None:
        wp.init()
        self.device = state.positions.device
        self.B = state.batch_size
        self.N = state.num_nodes
        self.E = int(edges.shape[0])
        self.P = int(state.plane_origins.shape[1])
        self.dt = float(dt)
        self.inv_dt2 = 1.0 / (self.dt * self.dt)
        self.gravity = float(gravity)
        self.d_hat = float(d_hat)
        self.kappa_ipc = float(kappa_ipc)
        self.barrier_eps = float(barrier_eps)
        self.fric_eps = float(fric_eps)
        self.damping = float(damping)
        self.dat_gamma = float(dat_gamma)
        self.dat_radius = float(dat_radius)
        self.K = int(K)
        self.network = network
        self.use_cuda_graph = bool(use_cuda_graph) and (self.device.type == "cuda")
        self.mode = "packed_gnn_dat" if network is not None else "fused_warp_ipc_dat"

        # Precompute deterministic CSR gather topology (shared shape across B slots).
        self.row_ptr, self.nbr_idx, self.nbr_edge_id = build_csr_from_edges(edges, self.N)
        self.launcher = KernelLauncher()

        # Static state buffers (fixed GPU addresses for single-graph capture across K iters).
        self.x_prev = state.positions.detach().clone().contiguous()
        self.v_curr = state.velocity.detach().clone().contiguous()
        self.inertial = torch.empty_like(self.x_prev)
        self.x_a = self.x_prev.clone()
        self.x_b = self.x_prev.clone()
        self.pinned_u8 = state.pinned.to(dtype=torch.uint8, device=self.device).contiguous()
        self.pinned_bool = self.pinned_u8.bool()
        self.mass = state.mass.detach().clone().contiguous()
        self.inertia_diag = (self.mass * self.inv_dt2).reshape(self.B * self.N).contiguous()
        self.edge_rest_len = state.edge_rest_len.detach().clone().contiguous()
        self.edge_stiffness = state.edge_stiffness.detach().clone().contiguous()
        self.plane_origins = state.plane_origins.detach().clone().contiguous()
        self.plane_normals = state.plane_normals.detach().clone().contiguous()
        self.plane_disp = state.plane_disp.detach().clone().contiguous()
        self.friction = state.friction.detach().clone().contiguous()
        self.grad_buf = torch.zeros_like(self.x_prev)
        self.hess6_buf = torch.zeros((self.B, self.N, 6), dtype=torch.float32, device=self.device)

        # Packed disjoint multigrid graph & per-slot segment indices when using a neural optimizer.
        self.packed_graph: MeshGraph | None = None
        self.lengths: torch.Tensor | None = None
        self.node_ids: torch.Tensor | None = None
        self.last_grad: torch.Tensor | None = None
        self.last_upd: torch.Tensor | None = None
        self.log_scale: torch.Tensor | None = None
        self.latent: torch.Tensor | None = None
        if self.network is not None:
            loops = torch.arange(self.N, dtype=torch.int64, device=self.device).expand(2, -1)
            edge_index = torch.cat((edges.T, edges.T.flip(0), loops), dim=1)
            single_g = self.network.build_graph(edge_index, self.N)
            self.packed_graph = join_multigrid_graphs([single_g for _ in range(self.B)])
            self.lengths = torch.full((self.B,), self.N, dtype=torch.long, device=self.device)
            self.node_ids = torch.arange(self.B, dtype=torch.long, device=self.device).repeat_interleave(self.N)
            h0: History = self.network.initial_history(self.x_prev[0:1])
            self.last_grad = torch.zeros((self.B * self.N, 3), dtype=torch.float32, device=self.device)
            self.last_upd = torch.zeros((self.B * self.N, 3), dtype=torch.float32, device=self.device)
            self.log_scale = h0.log_scale.expand(self.B, 1, 3).clone().contiguous()
            if h0.latent is not None:
                self.latent = h0.latent[0:1].expand(self.B, self.N, -1).reshape(self.B * self.N, -1).clone().contiguous()

        self.graph: torch.cuda.CUDAGraph | None = None
        if self.use_cuda_graph:
            self._capture_step_graph()

    def _launch_wp(self, kernel, dim: tuple[int, int], inputs: list[Any]) -> None:
        if self.device.type == "cuda":
            with wp.ScopedStream(warp_stream(self.device), sync_enter=False, sync_exit=False):
                self.launcher.launch(kernel, dim, inputs=inputs)
        else:
            wp_inputs = [
                from_torch(v[0], dtype=v[1]) if isinstance(v, tuple)
                else (from_torch(v) if isinstance(v, torch.Tensor) else v)
                for v in inputs
            ]
            wp.launch(kernel, dim=dim, inputs=wp_inputs, device="cpu")

    def _run_k_iterations(self) -> None:
        """Execute one complete physics frame (inertial predict + K iterations + velocity update)."""
        # Inertial prediction (masked on pinned nodes)
        torch.add(self.x_prev, self.v_curr, alpha=self.dt, out=self.inertial)
        self.inertial[:, :, 1].add_(self.gravity * self.dt * self.dt)
        torch.where(self.pinned_bool[:, :, None], self.x_prev, self.inertial, out=self.inertial)
        self.x_a.copy_(self.x_prev)

        if self.network is None:
            # Pure fused Warp CSR-gather + IPC + Coulomb friction + f64 3x3 solve + DAT loop
            cur, nxt = self.x_a, self.x_b
            for _ in range(self.K):
                self._launch_wp(
                    _batched_hoi_fused_step_kernel,
                    (self.B, self.N),
                    inputs=[
                        (cur, wp.vec3),
                        (self.x_prev, wp.vec3),
                        (self.inertial, wp.vec3),
                        self.pinned_u8,
                        self.mass,
                        self.row_ptr,
                        self.nbr_idx,
                        self.nbr_edge_id,
                        self.edge_rest_len,
                        self.edge_stiffness,
                        (self.plane_origins, wp.vec3),
                        (self.plane_normals, wp.vec3),
                        (self.plane_disp, wp.vec3),
                        self.friction,
                        self.inv_dt2,
                        self.d_hat,
                        self.kappa_ipc,
                        self.barrier_eps,
                        self.fric_eps,
                        self.damping,
                        self.dat_gamma,
                        self.dat_radius,
                        (nxt, wp.vec3),
                    ],
                )
                cur, nxt = nxt, cur
            if cur is not self.x_a:
                self.x_a.copy_(cur)
        else:
            # Packed MultigridOptimizer.forward_packed + Warp eval + batched DAT projection
            assert self.packed_graph is not None and self.lengths is not None and self.node_ids is not None
            assert self.last_grad is not None and self.last_upd is not None and self.log_scale is not None
            bn = self.B * self.N
            pinned_flat = self.pinned_bool.reshape(bn)
            hess_mode = getattr(self.network, "hessian_features", "none")
            use_hess = hess_mode != "none"
            for _ in range(self.K):
                self._launch_wp(
                    _batched_hoi_eval_kernel,
                    (self.B, self.N),
                    inputs=[
                        (self.x_a, wp.vec3),
                        (self.x_prev, wp.vec3),
                        (self.inertial, wp.vec3),
                        self.pinned_u8,
                        self.mass,
                        self.row_ptr,
                        self.nbr_idx,
                        self.nbr_edge_id,
                        self.edge_rest_len,
                        self.edge_stiffness,
                        (self.plane_origins, wp.vec3),
                        (self.plane_normals, wp.vec3),
                        (self.plane_disp, wp.vec3),
                        self.friction,
                        self.inv_dt2,
                        self.d_hat,
                        self.kappa_ipc,
                        self.barrier_eps,
                        self.fric_eps,
                        (self.grad_buf, wp.vec3),
                        self.hess6_buf,
                    ],
                )
                g_flat = self.grad_buf.reshape(bn, 3)
                h6_flat = self.hess6_buf.reshape(bn, 6) if use_hess else None
                hist_packed = History(self.last_grad, self.last_upd, self.log_scale, self.latent)
                feats, raw_grad = extract_packed_features(
                    self.network,
                    gradient=g_flat,
                    history=hist_packed,
                    pinned=pinned_flat,
                    lengths=self.lengths,
                    node_ids=self.node_ids,
                    graph=self.packed_graph,
                    hessian6=h6_flat,
                    inertia_diag=self.inertia_diag if use_hess else None,
                )
                upd_flat, next_ls, next_lat = self.network.forward_packed(
                    feats,
                    self.packed_graph,
                    self.log_scale,
                    self.lengths,
                    self.node_ids,
                    previous_latent=self.latent,
                    pinned=pinned_flat,
                    previous_update=self.last_upd,
                    raw_gradient=raw_grad,
                    positions=self.x_a.reshape(bn, 3),
                    hessian6=h6_flat,
                    inertia_diag=self.inertia_diag if use_hess else None,
                    previous_gradient=self.last_grad,
                )
                x_prop = self.x_a + upd_flat.reshape(self.B, self.N, 3)
                self._launch_wp(
                    _batched_dat_project_kernel,
                    (self.B, self.N),
                    inputs=[
                        (self.x_a, wp.vec3),
                        (x_prop, wp.vec3),
                        self.pinned_u8,
                        (self.plane_origins, wp.vec3),
                        (self.plane_normals, wp.vec3),
                        self.dat_gamma,
                        self.dat_radius,
                        (self.x_b, wp.vec3),
                    ],
                )
                self.last_grad.copy_(g_flat)
                self.last_upd.copy_((self.x_b - self.x_a).reshape(bn, 3))
                self.log_scale.copy_(next_ls.clamp_max(math.log(max(self.dat_radius, 1e-6))))
                if self.latent is not None and next_lat is not None:
                    self.latent.copy_(next_lat)
                self.x_a.copy_(self.x_b)

        # Semi-implicit velocity update: v = (x_new - x_prev) / dt
        torch.sub(self.x_a, self.x_prev, out=self.v_curr)
        self.v_curr.mul_(1.0 / self.dt)
        self.x_prev.copy_(self.x_a)

    def _capture_step_graph(self) -> None:
        snap_x = self.x_prev.clone()
        snap_v = self.v_curr.clone()
        snap_lg = None if self.last_grad is None else self.last_grad.clone()
        snap_lu = None if self.last_upd is None else self.last_upd.clone()
        snap_ls = None if self.log_scale is None else self.log_scale.clone()
        snap_lat = None if self.latent is None else self.latent.clone()

        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(2):
                self._run_k_iterations()
        torch.cuda.current_stream(self.device).wait_stream(stream)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self._run_k_iterations()
        torch.cuda.current_stream(self.device).wait_stream(stream)

        # Restore initial state after warmup + capture.
        self.x_prev.copy_(snap_x)
        self.v_curr.copy_(snap_v)
        if snap_lg is not None and self.last_grad is not None:
            self.last_grad.copy_(snap_lg)
        if snap_lu is not None and self.last_upd is not None:
            self.last_upd.copy_(snap_lu)
        if snap_ls is not None and self.log_scale is not None:
            self.log_scale.copy_(snap_ls)
        if snap_lat is not None and self.latent is not None:
            self.latent.copy_(snap_lat)

    @torch.no_grad()
    def step(
        self,
        *,
        plane_origins: torch.Tensor | None = None,
        plane_normals: torch.Tensor | None = None,
        plane_disp: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance all B packed HOI environments by one frame (zero host-sync)."""
        if plane_origins is not None:
            self.plane_origins.copy_(plane_origins)
        if plane_normals is not None:
            self.plane_normals.copy_(plane_normals)
        if plane_disp is not None:
            self.plane_disp.copy_(plane_disp)
        if self.graph is not None:
            self.graph.replay()
        else:
            self._run_k_iterations()
        return self.x_prev, self.v_curr


@torch.no_grad()
def benchmark_batched_hoi(
    *,
    batch_size: int = 16,
    nodes_per_env: int = 1521,
    K: int = 8,
    warmup: int = 5,
    steps: int = 30,
    device: torch.device | str = "cuda",
    use_cuda_graph: bool = True,
    network: Any | None = None,
) -> dict[str, Any]:
    """Measure packed multi-env throughput (ms/step, per-env Hz, total env-steps/s) and slot drift."""
    dev = torch.device(device)
    grid_n = max(4, int(round(math.sqrt(nodes_per_env))))
    state, edges = build_packed_hoi_cloth_batch(batch_size, grid_n=grid_n, device=dev, heterogeneous=False)
    engine = BatchedHOIEngine(state, edges, K=K, network=network, use_cuda_graph=use_cuda_graph)

    for _ in range(warmup):
        engine.step()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)

    times_ms: list[float] = []
    for _ in range(steps):
        if dev.type == "cuda":
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            engine.step()
            e.record()
            torch.cuda.synchronize(dev)
            times_ms.append(float(s.elapsed_time(e)))
        else:
            t0 = time.perf_counter()
            engine.step()
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    x_final = engine.x_prev
    max_drift = float((x_final - x_final[0:1]).abs().max().item()) if batch_size > 1 else 0.0
    p50_ms = float(np.median(times_ms))
    p95_ms = float(np.percentile(times_ms, 95))
    env_hz = 1000.0 / max(p50_ms, 1e-6)
    return {
        "batch_size": int(batch_size),
        "nodes_per_env": int(engine.N),
        "total_nodes": int(batch_size * engine.N),
        "K": int(K),
        "mode": engine.mode,
        "cuda_graph": engine.graph is not None,
        "step_ms_p50": p50_ms,
        "step_ms_p95": p95_ms,
        "env_hz": env_hz,
        "total_env_steps_per_sec": env_hz * float(batch_size),
        "meets_60hz": p50_ms <= (1000.0 / 60.0),
        "max_slot_drift_m": max_drift,
    }


__all__ = [
    "BatchedHOIEngine",
    "PackedHOIState",
    "benchmark_batched_hoi",
    "build_csr_from_edges",
    "build_packed_hoi_cloth_batch",
]
