"""CUDA 12.6+ Conditional-Graph Zero-Sync Tier-0/Tier-1 Dispatcher & Portable C=3 Fallback.

Key architectural rules (verified empirically in Wave-2 W2-C):
  1. CUDA 12.6+ ``begin_capture_to_if_node(esc_flag)`` requires:
     - ``esc_flag`` to be a CUDA ``torch.bool`` tensor of shape ``()`` or ``(1,)``.
     - ZERO cuSOLVER calls (``torch.linalg.cholesky_ex`` / ``torch.cholesky_solve``) inside the
       conditional IF body — all cuSOLVER factorizations stay in ``tier0_fn`` outside the IF node,
       while ``tier1_fn`` reuses the factored operator via pure Warp/Triton kernels.
  2. When CUDA conditional graphs are unavailable (older driver/toolkit, CPU, or capture error),
     ``TieredGraphDispatcher`` seamlessly falls back to portable segmented static CUDA graphs
     checking the 1-byte ``esc_flag`` every ``chunk_c=3`` iterations (or eager execution on CPU).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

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
