"""CUDA 12.6+ Conditional-Graph Zero-Sync Tier-0/Tier-1 Dispatcher, Portable C=3 Fallback, & CapturedCoreGraph.

Key architectural rules (verified empirically in Wave-2 W2-C):
  1. CUDA 12.6+ ``begin_capture_to_if_node(esc_flag)`` requires:
     - ``esc_flag`` to be a CUDA ``torch.bool`` tensor of shape ``()`` or ``(1,)``.
     - ZERO cuSOLVER calls (``torch.linalg.cholesky_ex`` / ``torch.cholesky_solve``) inside the
       conditional IF body — all cuSOLVER factorizations stay in ``tier0_fn`` outside the IF node,
       while ``tier1_fn`` reuses the factored operator via pure Warp/Triton kernels.
  2. When CUDA conditional graphs are unavailable (older driver/toolkit, CPU, or capture error),
     ``TieredGraphDispatcher`` seamlessly falls back to portable segmented static CUDA graphs
     checking the 1-byte ``esc_flag`` every ``chunk_c=3`` iterations (or eager execution on CPU).
  3. ``CapturedCoreGraph`` captures the static-shape Tier-0 neural core
     (local metric + GNN proposal + learned SPD V-cycle + ``B_0 @ V`` + 4D fused secant subspace)
     and returns a cloned ``next_latent`` from ``run()`` so subsequent graph replays can never
     overwrite a stored optimizer latent in-place after a rejected step.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import torch

GraphDispatchMode = Literal["auto", "cond_if", "chunk_c3", "eager"]


def supports_cuda_conditional_graph(device: torch.device | None = None) -> bool:
    """Return True when PyTorch + CUDA driver support native ``begin_capture_to_if_node``."""
    if not torch.cuda.is_available():
        return False
    if device is not None and device.type != "cuda":
        return False
    if not (
        hasattr(torch.cuda.CUDAGraph, "begin_capture_to_if_node")
        and hasattr(torch.cuda.CUDAGraph, "end_capture_to_conditional_node")
    ):
        return False
    ver = torch.version.cuda
    if ver is not None:
        parts = ver.split(".")
        try:
            major = int(parts[0])
            minor = int(parts[1]) if len(parts) > 1 else 0
            if (major, minor) < (12, 4):
                return False
        except ValueError:
            pass
    return True


@dataclass(frozen=True)
class CaptureReport:
    requested_mode: GraphDispatchMode
    active_mode: Literal["cond_if", "chunk_c3", "eager"]
    has_cond_if_graph: bool
    has_static_graphs: bool
    fallback_reason: str | None = None


class TieredGraphDispatcher:
    """Zero-sync Tier-0 / Tier-1 CUDA graph executor with automatic ``cond_if -> chunk_c3 -> eager`` fallback."""

    def __init__(
        self,
        *,
        device: torch.device,
        esc_flag: torch.Tensor,
        tier0_fn: Callable[[], None],
        tier1_fn: Callable[[], None],
        mode: GraphDispatchMode = "auto",
        chunk_c: int = 3,
    ) -> None:
        if esc_flag.dtype != torch.bool or esc_flag.numel() != 1:
            raise ValueError(
                f"esc_flag must be a single-element torch.bool tensor, got dtype={esc_flag.dtype}, shape={tuple(esc_flag.shape)}"
            )
        self.device = torch.device(device)
        self.esc_flag = esc_flag
        self.tier0_fn = tier0_fn
        self.tier1_fn = tier1_fn
        self.requested_mode: GraphDispatchMode = mode
        self.chunk_c = max(1, int(chunk_c))

        self.active_mode: Literal["cond_if", "chunk_c3", "eager"] = "eager"
        self.g_cond_if: torch.cuda.CUDAGraph | None = None
        self.g_tier0: torch.cuda.CUDAGraph | None = None
        self.g_tier1: torch.cuda.CUDAGraph | None = None
        self.last_report: CaptureReport | None = None

    def capture(
        self,
        *,
        warmup_steps: int = 2,
        reset_before_capture: Callable[[], None] | None = None,
    ) -> CaptureReport:
        """Warm up kernels and capture the selected CUDA graph topology (or stay eager on CPU)."""
        if self.device.type != "cuda" or not torch.cuda.is_available() or self.requested_mode == "eager":
            self.active_mode = "eager"
            self.g_cond_if = None
            self.g_tier0 = None
            self.g_tier1 = None
            rep = CaptureReport(
                requested_mode=self.requested_mode,
                active_mode="eager",
                has_cond_if_graph=False,
                has_static_graphs=False,
                fallback_reason=None if self.requested_mode == "eager" else "non-CUDA device",
            )
            self.last_report = rep
            return rep

        dev = self.device
        stream = torch.cuda.Stream(device=dev)

        # Warmup outside capture on side stream (triggers Warp/Triton JIT + cuBLAS handles)
        if reset_before_capture is not None:
            reset_before_capture()
        stream.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(stream):
            for _ in range(max(1, int(warmup_steps))):
                self.tier0_fn()
                self.tier1_fn()
        torch.cuda.current_stream(dev).wait_stream(stream)

        # 1. Capture native CUDA 12.6+ Conditional-IF Graph when requested or in "auto"
        fallback_reason: str | None = None
        want_cond = self.requested_mode in ("auto", "cond_if")
        if want_cond and supports_cuda_conditional_graph(dev):
            try:
                if reset_before_capture is not None:
                    reset_before_capture()
                g_if = torch.cuda.CUDAGraph()
                stream.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.graph(g_if, stream=stream):
                    self.tier0_fn()
                    g_if.begin_capture_to_if_node(self.esc_flag)
                    self.tier1_fn()
                    g_if.end_capture_to_conditional_node()
                torch.cuda.current_stream(dev).wait_stream(stream)
                self.g_cond_if = g_if
            except Exception as exc:
                self.g_cond_if = None
                fallback_reason = f"cond_if capture failed: {exc}"
                if self.requested_mode == "cond_if":
                    raise
        elif want_cond:
            fallback_reason = "CUDA conditional graphs not supported on this runtime"
            if self.requested_mode == "cond_if":
                raise RuntimeError(fallback_reason)

        # 2. Capture portable static G_tier0 + G_tier1 (needed for chunk_c3 or as fallback)
        need_static = (self.requested_mode == "chunk_c3") or (self.g_cond_if is None)
        if need_static:
            if reset_before_capture is not None:
                reset_before_capture()
            g_t0 = torch.cuda.CUDAGraph()
            stream.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.graph(g_t0, stream=stream):
                self.tier0_fn()
            torch.cuda.current_stream(dev).wait_stream(stream)

            if reset_before_capture is not None:
                reset_before_capture()
            g_t1 = torch.cuda.CUDAGraph()
            stream.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.graph(g_t1, stream=stream):
                self.tier1_fn()
            torch.cuda.current_stream(dev).wait_stream(stream)
            self.g_tier0 = g_t0
            self.g_tier1 = g_t1

        if self.g_cond_if is not None and self.requested_mode in ("auto", "cond_if"):
            self.active_mode = "cond_if"
        elif self.g_tier0 is not None and self.g_tier1 is not None:
            self.active_mode = "chunk_c3"
        else:
            self.active_mode = "eager"

        rep = CaptureReport(
            requested_mode=self.requested_mode,
            active_mode=self.active_mode,
            has_cond_if_graph=self.g_cond_if is not None,
            has_static_graphs=(self.g_tier0 is not None and self.g_tier1 is not None),
            fallback_reason=fallback_reason,
        )
        self.last_report = rep
        return rep

    def run_loop(
        self,
        k_iters: int,
        *,
        post_iter_hook: Callable[[int], None] | None = None,
    ) -> int:
        """Execute `k_iters` outer iterations using the active dispatch mode.

        Returns the number of host-side Tier-1 dispatches triggered (`0` in zero-sync `cond_if` mode,
        where Tier-1 runs natively inside the GPU conditional IF node).
        """
        k = int(k_iters)
        if self.active_mode == "cond_if":
            assert self.g_cond_if is not None
            for it in range(k):
                self.g_cond_if.replay()
                if post_iter_hook is not None:
                    post_iter_hook(it)
            return 0

        if self.active_mode == "chunk_c3":
            assert self.g_tier0 is not None and self.g_tier1 is not None
            host_t1_calls = 0
            it = 0
            while it < k:
                step_c = min(self.chunk_c, k - it)
                for _ in range(step_c):
                    self.g_tier0.replay()
                    if post_iter_hook is not None:
                        post_iter_hook(it)
                    it += 1
                # Portable 1-byte host flag check once per C=3 chunk
                if bool(self.esc_flag.item()):
                    self.g_tier1.replay()
                    host_t1_calls += 1
            return host_t1_calls

        # Eager fallback (CPU or debug)
        host_t1_calls = 0
        for it in range(k):
            self.tier0_fn()
            if bool(self.esc_flag.item()):
                self.tier1_fn()
                host_t1_calls += 1
            if post_iter_hook is not None:
                post_iter_hook(it)
        return host_t1_calls


@dataclass
class _GraphOptStateView:
    """Duck-typed OptimizerState view backed by static CUDA graph input buffers."""

    latent: torch.Tensor
    last_grad: torch.Tensor
    last_step: torch.Tensor
    has_prev_grad: bool = False
    legacy_log_scale: torch.Tensor | None = None


class CapturedCoreGraph:
    """Static-shape CUDA Graph capturing metric + GNN + learned V-cycle + ``B_0 @ V`` + 4D fused subspace.

    Decoupled from ``nedo.network`` and ``nedo.solver`` via duck typing and ``clip_fn`` so
    ``UnifiedSolver`` can reuse a single captured graph per AMG bundle cleanly.
    """

    def __init__(
        self,
        model: Any,
        cfg: Any,
        amg_bundle: Any,
        mesh_graph: Any,
        pinned: torch.Tensor,
        vertex_degree: torch.Tensor,
        k_rest_tr: torch.Tensor,
        w_d: float,
        w_c: float,
        clip_fn: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None,
        device: torch.device,
        *,
        free_idx: torch.Tensor | None = None,
        warmup_steps: int = 2,
    ) -> None:
        from ..numerics.metric import build_local_metric_f64
        from ..numerics.vcycle import apply_learned_spd_vcycle
        from .dispatch import (
            LocalMetricWorkspace,
            Secant4DFusedWorkspace,
            build_local_metric_f64_fused,
            solve_subspace_4d_fused,
        )

        dev = torch.device(device)
        if dev.type != "cuda":
            raise ValueError(f"CapturedCoreGraph requires a CUDA device, got {dev}")

        self.device = dev
        pin_b = pinned.to(device=dev, dtype=torch.bool).contiguous()
        pin_u8 = pin_b.to(dtype=torch.uint8).contiguous()
        pin_m = pin_b[:, None]
        free_idx_t = (
            free_idx.to(device=dev)
            if free_idx is not None
            else torch.nonzero(~pin_b, as_tuple=False).squeeze(-1)
        )
        deg = vertex_degree.to(device=dev)
        k_rest = k_rest_tr.to(device=dev)

        n_nodes = int(pin_b.shape[0])
        latent_dim = int(model.latent_dim)
        self.n_nodes = n_nodes
        self.w_d = float(w_d)
        self.w_c = float(w_c)

        self.g_buf = torch.zeros((n_nodes, 3), dtype=torch.float64, device=dev)
        self.h6_buf = torch.zeros((n_nodes, 6), dtype=torch.float32, device=dev)
        self.h6_buf[:, :3] = 1.0
        self.inert_buf = torch.ones((n_nodes,), dtype=torch.float32, device=dev)
        self.last_grad_buf = torch.zeros((n_nodes, 3), dtype=torch.float64, device=dev)
        self.last_step_buf = torch.zeros((n_nodes, 3), dtype=torch.float64, device=dev)
        self.latent_buf = torch.zeros((n_nodes, latent_dim), dtype=torch.float32, device=dev)

        self.metric_ws = LocalMetricWorkspace.alloc(n_nodes, dev)
        self.sec4_ws = Secant4DFusedWorkspace.alloc(n_nodes, dev)
        opt_view = _GraphOptStateView(
            latent=self.latent_buf,
            last_grad=self.last_grad_buf,
            last_step=self.last_step_buf,
            has_prev_grad=False,
        )

        use_fused = bool(getattr(cfg, "use_fused_kernels", True))
        use_lvc = bool(getattr(model, "use_learned_vcycle", False))
        clip_mult = float(cfg.proposal_vcycle_clip)
        reg_eps = float(cfg.subspace_reg_eps)
        w_d_eff = self.w_d
        w_c_eff = self.w_c

        def _body() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            if use_fused:
                metric = build_local_metric_f64_fused(
                    self.h6_buf,
                    self.inert_buf,
                    pinned=pin_b,
                    reg_rel=cfg.metric_reg_rel,
                    eps=cfg.metric_eps,
                    workspace=self.metric_ws,
                )
            else:
                metric = build_local_metric_f64(
                    self.h6_buf,
                    self.inert_buf,
                    pinned=pin_b,
                    reg_rel=cfg.metric_reg_rel,
                    eps=cfg.metric_eps,
                    use_fused=False,
                )
            prop = model.forward(
                self.g_buf,
                metric,
                self.inert_buf,
                k_rest,
                mesh_graph,
                pin_b,
                deg,
                opt_view,
                amg_bundle,
                free_idx=free_idx_t,
            )
            omega_v = prop.omega_v if use_lvc else None
            s_c = prop.s_c if use_lvc else None
            p_vc = apply_learned_spd_vcycle(amg_bundle, -self.g_buf, omega_v=omega_v, s_c=s_c)
            if clip_fn is not None:
                z_f, z_c = clip_fn(prop.z_fine, prop.z_coarse, p_vc, pin_b, clip_mult=clip_mult)
            else:
                z_f, z_c = prop.z_fine, prop.z_coarse
            v_det = torch.stack(
                (
                    z_f,
                    z_c,
                    p_vc.masked_fill(pin_m, 0.0),
                    self.last_step_buf.masked_fill(pin_m, 0.0),
                ),
                dim=-1,
            ).contiguous()
            b0v = amg_bundle.solver.spmv_batched(v_det)
            p_b0, _ = solve_subspace_4d_fused(
                v_det,
                b0v,
                self.g_buf,
                pin_u8,
                w_d=w_d_eff,
                w_c=w_c_eff,
                reg_eps=reg_eps,
                workspace=self.sec4_ws,
            )
            return p_b0, p_vc, v_det, b0v, prop.next_latent

        # Warmup on a dedicated non-default stream before capture
        stream = torch.cuda.Stream(device=dev)
        stream.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(stream), torch.no_grad():
            for _ in range(max(1, int(warmup_steps))):
                _body()
        torch.cuda.current_stream(dev).wait_stream(stream)

        self.graph = torch.cuda.CUDAGraph()
        stream.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.graph(self.graph, stream=stream), torch.no_grad():
            out_p_b0, out_p_vc, out_v_det, out_b0v, out_next_lat = _body()
        torch.cuda.current_stream(dev).wait_stream(stream)

        self.out_p_b0 = out_p_b0
        self.out_p_vc = out_p_vc
        self.out_v_det = out_v_det
        self.out_b0v = out_b0v
        self.out_next_lat = out_next_lat

    @torch.no_grad()
    def run(
        self,
        g_f64: torch.Tensor,
        h6_f32: torch.Tensor,
        inert_f32: torch.Tensor,
        last_grad: torch.Tensor,
        last_step: torch.Tensor,
        latent: torch.Tensor,
        *,
        clone_outputs: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Replay the captured Tier-0 graph.

        Always returns a cloned ``next_latent`` so subsequent replays cannot overwrite a stored
        ``opt.latent`` buffer in-place (e.g. after a rejected line-search step). Pass
        ``clone_outputs=True`` to clone all five outputs as well.
        """
        self.g_buf.copy_(g_f64)
        self.h6_buf.copy_(h6_f32)
        self.inert_buf.copy_(inert_f32)
        self.last_grad_buf.copy_(last_grad)
        self.last_step_buf.copy_(last_step)
        self.latent_buf.copy_(latent)
        self.graph.replay()
        next_lat = self.out_next_lat.clone()
        if clone_outputs:
            return (
                self.out_p_b0.clone(),
                self.out_p_vc.clone(),
                self.out_v_det.clone(),
                self.out_b0v.clone(),
                next_lat,
            )
        return self.out_p_b0, self.out_p_vc, self.out_v_det, self.out_b0v, next_lat


__all__ = [
    "CaptureReport",
    "CapturedCoreGraph",
    "GraphDispatchMode",
    "TieredGraphDispatcher",
    "supports_cuda_conditional_graph",
]
