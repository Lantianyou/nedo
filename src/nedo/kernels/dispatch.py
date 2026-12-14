"""Typed Python facades for fused Warp/Triton NPCO kernels with clean CPU/CUDA dispatch."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ..numerics.metric import LocalMetric64


def has_fused_vnext_kernels(device: torch.device | None = None) -> bool:
    """Return True when CUDA fused Warp/Triton NPCO kernels are usable on `device`."""
    if not torch.cuda.is_available():
        return False
    if device is not None and device.type != "cuda":
        return False
    return True


has_fused_npco_kernels = has_fused_vnext_kernels


@dataclass
class LocalMetricWorkspace:
    """Pre-allocated static GPU buffers for zero-allocation CUDA-graph-safe `LocalMetric64`."""

    m_spd: torch.Tensor
    m_inv_sqrt: torch.Tensor
    m_sqrt: torch.Tensor
    m_inv: torch.Tensor
    h_trace: torch.Tensor
    evals: torch.Tensor
    aniso: torch.Tensor
    dummy_inertia: torch.Tensor
    dummy_pinned_u8: torch.Tensor

    @classmethod
    def alloc(cls, n_nodes: int, device: torch.device) -> LocalMetricWorkspace:
        return cls(
            m_spd=torch.empty((n_nodes, 3, 3), dtype=torch.float64, device=device),
            m_inv_sqrt=torch.empty((n_nodes, 3, 3), dtype=torch.float64, device=device),
            m_sqrt=torch.empty((n_nodes, 3, 3), dtype=torch.float64, device=device),
            m_inv=torch.empty((n_nodes, 3, 3), dtype=torch.float64, device=device),
            h_trace=torch.empty((n_nodes,), dtype=torch.float64, device=device),
            evals=torch.empty((n_nodes, 3), dtype=torch.float64, device=device),
            aniso=torch.empty((n_nodes,), dtype=torch.float64, device=device),
            dummy_inertia=torch.zeros((1,), dtype=torch.float32, device=device),
            dummy_pinned_u8=torch.zeros((1,), dtype=torch.uint8, device=device),
        )

    def as_metric(self) -> LocalMetric64:
        from ..numerics.metric import LocalMetric64

        return LocalMetric64(
            m_spd=self.m_spd,
            m_inv_sqrt=self.m_inv_sqrt,
            m_sqrt=self.m_sqrt,
            m_inv=self.m_inv,
            h_trace=self.h_trace,
            evals=self.evals,
            aniso=self.aniso,
        )


@torch.no_grad()
def build_local_metric_f64_fused(
    hessian6: torch.Tensor,
    inertia_diag: torch.Tensor | None = None,
    *,
    pinned: torch.Tensor | None = None,
    reg_rel: float = 1e-6,
    eps: float = 1e-12,
    workspace: LocalMetricWorkspace | None = None,
) -> LocalMetric64:
    """Single-launch zero-cuSOLVER FP64 `LocalMetric64` via fused Warp 3x3 cyclic Jacobi."""
    from .npco_kernels import launch_wp, vnext_local_metric_f64_kernel

    h6 = hessian6.detach().float().contiguous()
    dev = h6.device
    n = int(h6.shape[0])
    ws = workspace if workspace is not None else LocalMetricWorkspace.alloc(n, dev)

    has_inertia = 1 if inertia_diag is not None else 0
    m_in = inertia_diag.detach().float().contiguous() if inertia_diag is not None else ws.dummy_inertia
    has_pinned = 1 if pinned is not None else 0
    p_u8 = pinned.detach().to(dtype=torch.uint8).contiguous() if pinned is not None else ws.dummy_pinned_u8

    launch_wp(
        vnext_local_metric_f64_kernel,
        n,
        [
            h6,
            m_in,
            p_u8,
            int(has_inertia),
            int(has_pinned),
            float(reg_rel),
            float(eps),
            ws.m_spd,
            ws.m_inv_sqrt,
            ws.m_sqrt,
            ws.m_inv,
            ws.h_trace,
            ws.evals,
            ws.aniso,
        ],
        dev,
    )
    return ws.as_metric()


@dataclass
class Secant4DFusedWorkspace:
    """Pre-allocated static GPU buffers for block-reduced 4D Secant Micro-Subspace (0 cuSOLVER, 0 host sync)."""

    block_size: int
    num_blocks: int
    partials: torch.Tensor    # (num_blocks, 14) float64
    coeffs4: torch.Tensor     # (4,) float64
    p_out: torch.Tensor       # (N, 3) float64

    @classmethod
    def alloc(cls, n_nodes: int, device: torch.device, *, block_size: int = 512) -> Secant4DFusedWorkspace:
        num_blocks = max(1, (n_nodes + block_size - 1) // block_size)
        return cls(
            block_size=int(block_size),
            num_blocks=int(num_blocks),
            partials=torch.empty((num_blocks, 14), dtype=torch.float64, device=device),
            coeffs4=torch.empty((4,), dtype=torch.float64, device=device),
            p_out=torch.empty((n_nodes, 3), dtype=torch.float64, device=device),
        )


@torch.no_grad()
def solve_subspace_4d_fused(
    basis_cat: torch.Tensor,
    bv_cat: torch.Tensor,
    g_f64: torch.Tensor,
    pinned_u8: torch.Tensor,
    *,
    w_d: float = 0.0,
    w_c: float = 0.0,
    reg_eps: float = 1e-6,
    workspace: Secant4DFusedWorkspace | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-HVP, zero-cuSOLVER, zero-sync 4D Scale-Anchored Secant combine via Triton + Warp.

    Args:
        basis_cat: `(N, 3, 4)` float64 `[z_fine, z_coarse, p_vcycle, s_prev]`.
        bv_cat: `(N, 3, 4)` float64 `B_k @ basis_cat`.
        g_f64: `(N, 3)` float64 gradient.
        pinned_u8: `(N,)` uint8 mask (`1` if pinned else `0`).

    Returns:
        `(p_f64 [N, 3], coeffs4 [4])` on GPU with zero host-device synchronizations.
    """
    from .npco_kernels import (
        launch_secant_4d_reduce_triton,
        launch_wp,
        vnext_secant_4d_anchored_solve_kernel,
        vnext_secant_4d_combine_kernel,
    )

    v64 = basis_cat.detach().double().contiguous()
    bv64 = bv_cat.detach().double().contiguous()
    g64 = g_f64.detach().double().contiguous()
    pin_u8 = pinned_u8.detach().to(dtype=torch.uint8).contiguous()
    n = int(v64.shape[0])
    dev = v64.device

    ws = workspace if workspace is not None else Secant4DFusedWorkspace.alloc(n, dev)
    launch_secant_4d_reduce_triton(v64, bv64, g64, pin_u8, ws.partials, n, ws.num_blocks, ws.block_size)
    launch_wp(
        vnext_secant_4d_anchored_solve_kernel,
        1,
        [ws.partials, int(ws.num_blocks), float(w_d), float(w_c), float(reg_eps), ws.coeffs4],
        dev,
    )
    launch_wp(
        vnext_secant_4d_combine_kernel,
        n,
        [v64, ws.coeffs4, pin_u8, ws.p_out],
        dev,
    )
    return ws.p_out, ws.coeffs4


@torch.no_grad()
def extract_winning_body_normals_fused(
    x_base_f64: torch.Tensor,
    dx_f64: torch.Tensor,
    collision_points_f32: torch.Tensor,
    collision_normals_f32: torch.Tensor,
    clipped_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-launch Warp extraction of per-vertex `(best_t, best_n)` over active `body_contact` planes."""
    from .npco_kernels import launch_wp, vnext_winning_body_plane_kernel

    x0 = x_base_f64.detach().double().contiguous()
    dx = dx_f64.detach().double().contiguous()
    pts = collision_points_f32.detach().float().contiguous()
    nrms = collision_normals_f32.detach().float().contiguous()
    clip_u8 = clipped_mask.detach().to(dtype=torch.uint8).contiguous()

    n = int(x0.shape[0])
    n_planes = int(pts.shape[1])
    dev = x0.device
    best_t = torch.empty((n,), dtype=torch.float64, device=dev)
    best_n = torch.empty((n, 3), dtype=torch.float64, device=dev)
    launch_wp(
        vnext_winning_body_plane_kernel,
        n,
        [x0, dx, pts, nrms, clip_u8, int(n_planes), best_t, best_n],
        dev,
    )
    return best_t, best_n


@dataclass
class EscalationPredicateState:
    """GPU-resident scalar state for zero-sync CUDA 12.6 conditional Tier-1 escalation."""

    e_before: torch.Tensor         # (1,) float64
    e_after: torch.Tensor          # (1,) float64
    t0_rejected: torch.Tensor      # (1,) uint8
    g_hinv_g: torch.Tensor         # (1,) float64
    pg_vc_sq: torch.Tensor         # (1,) float64
    alpha_used: torch.Tensor       # (1,) float64
    stall_count: torch.Tensor      # (1,) int32
    escalations_used: torch.Tensor # (1,) int32
    de_ref: torch.Tensor           # (1,) float64
    g_met_0: torch.Tensor          # (1,) float64
    esc_flag: torch.Tensor         # (1,) bool (native CUDA 12.6 begin_capture_to_if_node dtype)

    @classmethod
    def alloc(cls, device: torch.device) -> EscalationPredicateState:
        return cls(
            e_before=torch.zeros((1,), dtype=torch.float64, device=device),
            e_after=torch.zeros((1,), dtype=torch.float64, device=device),
            t0_rejected=torch.zeros((1,), dtype=torch.uint8, device=device),
            g_hinv_g=torch.zeros((1,), dtype=torch.float64, device=device),
            pg_vc_sq=torch.zeros((1,), dtype=torch.float64, device=device),
            alpha_used=torch.ones((1,), dtype=torch.float64, device=device),
            stall_count=torch.zeros((1,), dtype=torch.int32, device=device),
            escalations_used=torch.zeros((1,), dtype=torch.int32, device=device),
            de_ref=torch.zeros((1,), dtype=torch.float64, device=device),
            g_met_0=torch.zeros((1,), dtype=torch.float64, device=device),
            esc_flag=torch.zeros((1,), dtype=torch.bool, device=device),
        )

    @torch.no_grad()
    def reset_frame(self) -> None:
        self.alpha_used.fill_(1.0)
        self.stall_count.zero_()
        self.escalations_used.zero_()
        self.de_ref.zero_()
        self.g_met_0.zero_()
        self.esc_flag.zero_()


@torch.no_grad()
def update_escalation_predicate_gpu(
    state: EscalationPredicateState,
    *,
    max_escalations: int = 3,
    stall_patience: int = 2,
    stall_prog_tol: float = 1e-3,
    stall_grad_rel_floor: float = 1e-6,
    stall_grad_abs_floor: float = 1e-12,
    tier1_ls_shrink_thresh: float = 0.25,
    extreme_cond: bool | int = False,
    alpha_used: float | None = None,
) -> torch.Tensor:
    """Zero-sync GPU escalation predicate writing `state.esc_flag` (`(1,)` bool)."""
    from .npco_kernels import launch_wp, vnext_escalation_predicate_kernel

    if alpha_used is not None:
        state.alpha_used.fill_(float(alpha_used))

    launch_wp(
        vnext_escalation_predicate_kernel,
        1,
        [
            state.e_before,
            state.e_after,
            state.t0_rejected,
            state.g_hinv_g,
            state.pg_vc_sq,
            state.alpha_used,
            state.stall_count,
            state.escalations_used,
            state.de_ref,
            state.g_met_0,
            int(max_escalations),
            int(stall_patience),
            float(stall_prog_tol),
            float(stall_grad_rel_floor),
            float(stall_grad_abs_floor),
            float(tier1_ls_shrink_thresh),
            int(bool(extreme_cond)),
            state.esc_flag.view(torch.uint8),
        ],
        state.esc_flag.device,
    )
    return state.esc_flag


__all__ = [
    "EscalationPredicateState",
    "LocalMetricWorkspace",
    "Secant4DFusedWorkspace",
    "build_local_metric_f64_fused",
    "extract_winning_body_normals_fused",
    "has_fused_npco_kernels",
    "has_fused_vnext_kernels",
    "solve_subspace_4d_fused",
    "update_escalation_predicate_gpu",
]
