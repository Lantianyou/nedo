#!/usr/bin/env python3
"""Standalone single-GPU CUDA Graph replay smoke benchmark for fixed-topology native 1208.

Captures and benchmarks the full pure learned 1208 optimizer iteration on real procedural
cloth (``proc_cloth``) and heterogeneous tetrahedral (``tet``) meshes built via
``research.mslopt.unified_eval.build_eval_cases(no_ls=True, prefer_direct=True)`` and
``build_solver(variant="1208")``.

Pure learned iteration contract (no energy, no step caps, no Hessian):
  - Master positions ``x`` live in FP64.
  - Analytical physics gradient comes from ``oracle.evaluate_direct_step(..., need_energy=False)``
    with pinned vertices masked to exact zero.
  - Model forward pass runs ``MultiScaleOptimizer`` (1208 backbone, ``levels=1, fusion="always"``)
    in FP32 using ``(grad, last_grad, last_step, log_scale, pinned, fine_graph, 0)``.
  - Displacement ``dx`` is cast to FP64, masked to zero on pinned vertices, applied via
    ``x_new = torch.where(pin_m, x, x + dx_f64)``, and the actual displacement
    ``actual_dx = (x_new - x).masked_fill(pin_m, 0.0)`` plus recurrent ``next_log_scale``
    are committed for the next iteration.
  - First-iteration ``log_scale`` is initialized to ``math.log(initial_scale)`` where
    ``--initial-scale`` overrides the checkpoint's ``model.initial_scale`` (default ``1e-4``).

Benchmarks & parity checks per case:
  1. ``unified_eager``: canonical ``UnifiedSolver.solve_frame`` with ``no_ls=True, prefer_direct=True``.
  2. ``pure_eager_no_phys_graph``: pure loop with ``CoupledSystem.use_non_ipc_cuda_graph=False`` (zero graphs).
  3. ``pure_eager_default``: pure loop with default ``CoupledSystem.use_non_ipc_cuda_graph=True``.
  4. ``graph_step_k``: single-iteration ``torch.cuda.CUDAGraph`` (physics Warp kernels + GNN + FP64 state
     update) replayed ``K`` times per frame.
  5. ``graph_unrolled_k``: full ``K``-iteration unrolled ``torch.cuda.CUDAGraph`` replayed once per frame.

Also measures warmup and capture overhead, repeated fixed-input replay timings (both host wallclock
and CUDA-event GPU-only replay time), numerical parity vs eager (alongside the eager-vs-eager Warp
FP32 atomicAdd nondeterminism baseline), and controlled CUDA Graph break probes.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import gc
import json
import math
import statistics
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# Ensure this checkout's src/ and repo root precede any shared-venv editable install.
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "src"
for _p in (str(_REPO_ROOT), str(_SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch
from research.mslopt.unified_eval import (
    EvalCase,
    SolverSpec,
    build_eval_cases,
    build_solver,
    parse_families,
)

from nedo.numerics.coarsening import MeshGraph
from nedo.solver.config import SolverBudget
from nedo.solver.state import OptimizerState, PhysicsState

DEFAULT_INPUTS_DIR = Path("/home/lantianyou/.local/share/nedo/reviews/mslopt-pilot-9lMLUdSA")
DEFAULT_OUT_DIR = Path("/home/lantianyou/.local/share/nedo/reviews/mslopt2-graph")


@dataclass(frozen=True)
class CaptureStats:
    """Warmup and CUDA Graph capture timings and status."""

    succeeded: bool
    warmup_ms: float
    capture_ms: float
    warmup_steps: int
    unrolled_steps: int
    error: str | None = None


@dataclass(frozen=True)
class RepeatTimingStats:
    """Summary statistics over repeated fixed-input frame runs."""

    repeats: int
    wall_median_ms: float
    wall_mean_ms: float
    wall_min_ms: float
    wall_p95_ms: float
    wall_max_ms: float
    gpu_replay_median_ms: float
    gpu_replay_mean_ms: float
    gpu_replay_min_ms: float
    gpu_total_median_ms: float
    wall_per_iter_us: float
    gpu_replay_per_iter_us: float
    wall_samples_ms: list[float]
    gpu_replay_samples_ms: list[float]


@dataclass(frozen=True)
class StateSnapshot:
    """Cloned final frame tensors for numerical parity verification."""

    x: torch.Tensor
    last_grad: torch.Tensor
    last_step: torch.Tensor
    log_scale: torch.Tensor


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _finite_or_none(value: float | None) -> float | None:
    if value is None:
        return None
    val = float(value)
    return val if math.isfinite(val) else None


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    idx = (pct / 100.0) * (len(s) - 1)
    lo = int(math.floor(idx))
    hi = min(len(s) - 1, lo + 1)
    frac = idx - lo
    return float(s[lo] * (1.0 - frac) + s[hi] * frac)


def _summarize_timings(
    wall_ms_list: list[float],
    gpu_replay_ms_list: list[float],
    gpu_total_ms_list: list[float],
    k_steps: int,
) -> RepeatTimingStats:
    w_med = float(statistics.median(wall_ms_list))
    g_med = float(statistics.median(gpu_replay_ms_list))
    gt_med = float(statistics.median(gpu_total_ms_list))
    return RepeatTimingStats(
        repeats=len(wall_ms_list),
        wall_median_ms=w_med,
        wall_mean_ms=float(statistics.mean(wall_ms_list)),
        wall_min_ms=float(min(wall_ms_list)),
        wall_p95_ms=_percentile(wall_ms_list, 95.0),
        wall_max_ms=float(max(wall_ms_list)),
        gpu_replay_median_ms=g_med,
        gpu_replay_mean_ms=float(statistics.mean(gpu_replay_ms_list)),
        gpu_replay_min_ms=float(min(gpu_replay_ms_list)),
        gpu_total_median_ms=gt_med,
        wall_per_iter_us=(w_med * 1000.0) / max(1, int(k_steps)),
        gpu_replay_per_iter_us=(g_med * 1000.0) / max(1, int(k_steps)),
        wall_samples_ms=[float(v) for v in wall_ms_list],
        gpu_replay_samples_ms=[float(v) for v in gpu_replay_ms_list],
    )


def compare_snapshots(a: StateSnapshot, b: StateSnapshot, pinned: torch.Tensor) -> dict[str, Any]:
    """Compute max absolute and relative differences between two frame end states."""
    pin_b = pinned.to(device=a.x.device, dtype=torch.bool)
    free = ~pin_b
    dx = (a.x - b.x).abs()
    d_lg = (a.last_grad - b.last_grad).abs()
    d_ls = (a.last_step - b.last_step).abs()
    d_log = (a.log_scale.double() - b.log_scale.double()).abs()

    a_finite = bool(
        torch.isfinite(a.x).all()
        and torch.isfinite(a.last_grad).all()
        and torch.isfinite(a.last_step).all()
        and torch.isfinite(a.log_scale).all()
    )
    b_finite = bool(
        torch.isfinite(b.x).all()
        and torch.isfinite(b.last_grad).all()
        and torch.isfinite(b.last_step).all()
        and torch.isfinite(b.log_scale).all()
    )

    x_ref_max = float(b.x.abs().max().item()) if b.x.numel() > 0 else 0.0
    max_abs_x = float(dx.max().item()) if dx.numel() > 0 else 0.0
    max_abs_x_free = float(dx[free].max().item()) if bool(free.any()) else 0.0
    max_abs_x_pinned = float(dx[pin_b].max().item()) if bool(pin_b.any()) else 0.0

    return {
        "a_finite": a_finite,
        "b_finite": b_finite,
        "max_abs_x": _finite_or_none(max_abs_x),
        "max_rel_x": _finite_or_none(max_abs_x / max(x_ref_max, 1e-12)),
        "max_abs_x_free": _finite_or_none(max_abs_x_free),
        "max_abs_x_pinned": _finite_or_none(max_abs_x_pinned),
        "max_abs_last_grad": _finite_or_none(float(d_lg.max().item()) if d_lg.numel() > 0 else 0.0),
        "max_abs_last_step": _finite_or_none(float(d_ls.max().item()) if d_ls.numel() > 0 else 0.0),
        "max_abs_log_scale": _finite_or_none(float(d_log.max().item()) if d_log.numel() > 0 else 0.0),
    }


def compute_post_solve_diagnostics(
    oracle: Any,
    phys0: PhysicsState,
    x_final: torch.Tensor,
) -> dict[str, Any]:
    """Compute honest unlagged initial/final energy, free residual, and pin drift outside timing."""
    pinned = oracle.pinned.to(device=x_final.device, dtype=torch.bool)
    free = ~pinned
    x_init = phys0.x.detach().double()
    xf = x_final.detach().double()
    x_finite = bool(torch.isfinite(xf).all().item())
    pin_drift = float((xf[pinned] - x_init[pinned]).abs().max().item()) if bool(pinned.any()) else 0.0

    ev0 = oracle.evaluate(phys0, x_init, x_lag=x_init)
    e0 = float(ev0.energy)
    g0_norm = float(ev0.grad_f64.detach().double()[free].norm().item()) if bool(free.any()) else 0.0

    if not x_finite:
        return {
            "x_finite": False,
            "max_abs_x": None,
            "pin_drift": _finite_or_none(pin_drift),
            "e_init": _finite_or_none(e0),
            "e_final": None,
            "g_init_norm": _finite_or_none(g0_norm),
            "g_final_norm": None,
            "rel_grad": None,
        }

    evf = oracle.evaluate(phys0, xf, x_lag=xf)
    ef = float(evf.energy)
    gf = evf.grad_f64.detach().double()[free]
    gf_finite = bool(torch.isfinite(gf).all().item())
    gf_norm = float(gf.norm().item()) if (gf_finite and gf.numel() > 0) else float("nan")
    rel_grad = (gf_norm / g0_norm) if (math.isfinite(gf_norm) and g0_norm > 0.0) else None
    return {
        "x_finite": True,
        "max_abs_x": _finite_or_none(float(xf.abs().max().item()) if xf.numel() > 0 else 0.0),
        "pin_drift": _finite_or_none(pin_drift),
        "e_init": _finite_or_none(e0),
        "e_final": _finite_or_none(ef),
        "g_init_norm": _finite_or_none(g0_norm),
        "g_final_norm": _finite_or_none(gf_norm),
        "rel_grad": _finite_or_none(rel_grad),
    }


class PureDirect1208GraphRunner:
    """Fixed-topology single-GPU CUDA Graph executor for pure learned 1208 iterations.

    Maintains static CUDA state buffers updated in-place on every iteration so both
    1-step replay (``K`` replays per frame) and full ``K``-step unrolled replay (1 replay
    per frame) execute with zero host synchronizations and zero Python dispatch inside
    the captured graph.
    """

    def __init__(
        self,
        oracle: Any,
        model: torch.nn.Module,
        *,
        initial_scale: float,
    ) -> None:
        if initial_scale <= 0.0:
            raise ValueError(f"initial_scale must be positive, got {initial_scale}")
        self.oracle = oracle
        self.model = model
        self.device = torch.device(oracle.device)
        self.initial_scale = float(initial_scale)
        self.init_log_scale_val = math.log(self.initial_scale)

        self.pinned = oracle.pinned.to(device=self.device, dtype=torch.bool).contiguous()
        self.pin_m = self.pinned[:, None]
        mesh = getattr(oracle, "direct_graph", None)
        if mesh is None:
            mesh = oracle.mesh_graph
        self.fine_graph = MeshGraph(mesh.neighbors.contiguous(), mesh.row_ptr.contiguous())

        n_nodes = int(oracle.num_nodes)
        self.x_buf = torch.zeros((n_nodes, 3), dtype=torch.float64, device=self.device)
        self.x_prev_buf = torch.zeros((n_nodes, 3), dtype=torch.float64, device=self.device)
        self.v_prev_buf = torch.zeros((n_nodes, 3), dtype=torch.float64, device=self.device)
        self.inertial_buf = torch.zeros((n_nodes, 3), dtype=torch.float64, device=self.device)
        self.last_grad_buf = torch.zeros((n_nodes, 3), dtype=torch.float64, device=self.device)
        self.last_step_buf = torch.zeros((n_nodes, 3), dtype=torch.float64, device=self.device)
        self.log_scale_buf = torch.full((1, 3), self.init_log_scale_val, dtype=torch.float32, device=self.device)

        self.phys_buf = PhysicsState(
            x=self.x_buf,
            x_prev=self.x_prev_buf,
            v_prev=self.v_prev_buf,
            inertial=self.inertial_buf,
            x_lag=self.x_buf,
            body_pos=None,
            body_target=None,
            pin_targets=None,
            ctx=None,
            cached_eval=None,
            cached_energy=None,
        )

        self.step_graph: torch.cuda.CUDAGraph | None = None
        self.unrolled_graph: torch.cuda.CUDAGraph | None = None
        self.unrolled_k: int = 0
        self._capture_stream: torch.cuda.Stream | None = None

    def reset_buffers(self, phys0: PhysicsState) -> None:
        """Copy frame initial state into static buffers and reset recurrent optimizer memory."""
        self.x_buf.copy_(phys0.x.detach().to(device=self.device, dtype=torch.float64))
        self.x_prev_buf.copy_(phys0.x_prev.detach().to(device=self.device, dtype=torch.float64))
        self.v_prev_buf.copy_(phys0.v_prev.detach().to(device=self.device, dtype=torch.float64))
        self.inertial_buf.copy_(phys0.inertial.detach().to(device=self.device, dtype=torch.float64))
        self.last_grad_buf.zero_()
        self.last_step_buf.zero_()
        self.log_scale_buf.fill_(self.init_log_scale_val)

    def snapshot(self) -> StateSnapshot:
        """Return a detached clone of the current static state buffers."""
        return StateSnapshot(
            x=self.x_buf.detach().clone(),
            last_grad=self.last_grad_buf.detach().clone(),
            last_step=self.last_step_buf.detach().clone(),
            log_scale=self.log_scale_buf.detach().clone(),
        )

    @torch.no_grad()
    def _pure_step_inplace(self) -> None:
        """One pure learned 1208 iteration updating static buffers in-place (zero host syncs)."""
        ev = self.oracle.evaluate_direct_step(self.phys_buf, self.x_buf, x_lag=None, need_energy=False)
        g_f64 = ev.grad_f64.masked_fill(self.pin_m, 0.0)
        dx_f32, next_log_scale = self.model(
            g_f64.float(),
            self.last_grad_buf.float(),
            self.last_step_buf.float(),
            self.log_scale_buf,
            self.pinned,
            self.fine_graph,
            0,
        )
        dx_f64 = dx_f32.double().masked_fill(self.pin_m, 0.0)
        x_new = torch.where(self.pin_m, self.x_buf, self.x_buf + dx_f64)
        actual_dx = (x_new - self.x_buf).masked_fill(self.pin_m, 0.0)
        self.x_buf.copy_(x_new)
        self.last_grad_buf.copy_(g_f64)
        self.last_step_buf.copy_(actual_dx)
        self.log_scale_buf.copy_(next_log_scale)

    @torch.no_grad()
    def run_pure_eager_once(
        self,
        phys0: PhysicsState,
        k_steps: int,
        *,
        use_nested_physics_graph: bool = True,
    ) -> tuple[StateSnapshot, float, float, float]:
        """Run ``k_steps`` pure eager iterations and return ``(snapshot, wall_ms, gpu_loop_ms, gpu_total_ms)``."""
        sys_obj = self.oracle.system
        prev_flag = getattr(sys_obj, "use_non_ipc_cuda_graph", None)
        if prev_flag is not None:
            sys_obj.use_non_ipc_cuda_graph = bool(use_nested_physics_graph)
        try:
            _sync(self.device)
            use_cuda_events = self.device.type == "cuda"
            if use_cuda_events:
                ev_t0 = torch.cuda.Event(enable_timing=True)
                ev_l0 = torch.cuda.Event(enable_timing=True)
                ev_l1 = torch.cuda.Event(enable_timing=True)
                ev_t0.record()
            t0 = time.perf_counter()
            self.reset_buffers(phys0)
            if use_cuda_events:
                ev_l0.record()
            for _ in range(int(k_steps)):
                self._pure_step_inplace()
            if use_cuda_events:
                ev_l1.record()
            _sync(self.device)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            if use_cuda_events:
                gpu_loop_ms = float(ev_l0.elapsed_time(ev_l1))
                gpu_total_ms = float(ev_t0.elapsed_time(ev_l1))
            else:
                gpu_loop_ms = wall_ms
                gpu_total_ms = wall_ms
            return self.snapshot(), wall_ms, gpu_loop_ms, gpu_total_ms
        finally:
            if prev_flag is not None:
                sys_obj.use_non_ipc_cuda_graph = prev_flag

    def _ensure_stream(self) -> torch.cuda.Stream:
        if self._capture_stream is None:
            self._capture_stream = torch.cuda.Stream(device=self.device)
        return self._capture_stream

    @torch.no_grad()
    def capture_step_graph(
        self,
        phys0: PhysicsState,
        *,
        warmup_steps: int = 3,
        disable_nested_graph_on_warmup: bool = True,
    ) -> CaptureStats:
        """Warm up kernels on a side stream and capture a single-iteration ``torch.cuda.CUDAGraph``."""
        if self.device.type != "cuda":
            return CaptureStats(
                succeeded=False,
                warmup_ms=0.0,
                capture_ms=0.0,
                warmup_steps=0,
                unrolled_steps=1,
                error="CUDA device required for CUDAGraph capture",
            )

        stream = self._ensure_stream()
        sys_obj = self.oracle.system
        prev_flag = getattr(sys_obj, "use_non_ipc_cuda_graph", None)

        # Warmup outside capture on capture_stream so Warp JIT, KernelLauncher descriptors,
        # and PyTorch cuBLAS handles are all initialized on this stream before capture.
        _sync(self.device)
        t_w0 = time.perf_counter()
        try:
            if disable_nested_graph_on_warmup and prev_flag is not None:
                sys_obj.use_non_ipc_cuda_graph = False
            self.reset_buffers(phys0)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                for _ in range(max(1, int(warmup_steps))):
                    self._pure_step_inplace()
            torch.cuda.current_stream(self.device).wait_stream(stream)
            _sync(self.device)
        finally:
            if prev_flag is not None:
                sys_obj.use_non_ipc_cuda_graph = prev_flag
        warmup_ms = (time.perf_counter() - t_w0) * 1000.0

        # Capture 1-step graph
        self.reset_buffers(phys0)
        _sync(self.device)
        t_c0 = time.perf_counter()
        g = torch.cuda.CUDAGraph()
        try:
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.graph(g, stream=stream):
                self._pure_step_inplace()
            torch.cuda.current_stream(self.device).wait_stream(stream)
            _sync(self.device)
            capture_ms = (time.perf_counter() - t_c0) * 1000.0
            self.step_graph = g
            return CaptureStats(
                succeeded=True,
                warmup_ms=warmup_ms,
                capture_ms=capture_ms,
                warmup_steps=max(1, int(warmup_steps)),
                unrolled_steps=1,
            )
        except Exception as exc:
            try:
                _sync(self.device)
            except Exception:
                pass
            capture_ms = (time.perf_counter() - t_c0) * 1000.0
            self.step_graph = None
            return CaptureStats(
                succeeded=False,
                warmup_ms=warmup_ms,
                capture_ms=capture_ms,
                warmup_steps=max(1, int(warmup_steps)),
                unrolled_steps=1,
                error=f"{type(exc).__name__}: {exc}",
            )

    @torch.no_grad()
    def capture_unrolled_graph(
        self,
        phys0: PhysicsState,
        k_steps: int,
        *,
        warmup_steps: int = 2,
        disable_nested_graph_on_warmup: bool = True,
    ) -> CaptureStats:
        """Warm up and capture all ``k_steps`` iterations in a single ``torch.cuda.CUDAGraph``."""
        k = int(k_steps)
        if self.device.type != "cuda":
            return CaptureStats(
                succeeded=False,
                warmup_ms=0.0,
                capture_ms=0.0,
                warmup_steps=0,
                unrolled_steps=k,
                error="CUDA device required for CUDAGraph capture",
            )

        stream = self._ensure_stream()
        sys_obj = self.oracle.system
        prev_flag = getattr(sys_obj, "use_non_ipc_cuda_graph", None)

        _sync(self.device)
        t_w0 = time.perf_counter()
        try:
            if disable_nested_graph_on_warmup and prev_flag is not None:
                sys_obj.use_non_ipc_cuda_graph = False
            self.reset_buffers(phys0)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                for _ in range(max(1, int(warmup_steps))):
                    self._pure_step_inplace()
            torch.cuda.current_stream(self.device).wait_stream(stream)
            _sync(self.device)
        finally:
            if prev_flag is not None:
                sys_obj.use_non_ipc_cuda_graph = prev_flag
        warmup_ms = (time.perf_counter() - t_w0) * 1000.0

        self.reset_buffers(phys0)
        _sync(self.device)
        t_c0 = time.perf_counter()
        g = torch.cuda.CUDAGraph()
        try:
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.graph(g, stream=stream):
                for _ in range(k):
                    self._pure_step_inplace()
            torch.cuda.current_stream(self.device).wait_stream(stream)
            _sync(self.device)
            capture_ms = (time.perf_counter() - t_c0) * 1000.0
            self.unrolled_graph = g
            self.unrolled_k = k
            return CaptureStats(
                succeeded=True,
                warmup_ms=warmup_ms,
                capture_ms=capture_ms,
                warmup_steps=max(1, int(warmup_steps)),
                unrolled_steps=k,
            )
        except Exception as exc:
            try:
                _sync(self.device)
            except Exception:
                pass
            capture_ms = (time.perf_counter() - t_c0) * 1000.0
            self.unrolled_graph = None
            self.unrolled_k = 0
            return CaptureStats(
                succeeded=False,
                warmup_ms=warmup_ms,
                capture_ms=capture_ms,
                warmup_steps=max(1, int(warmup_steps)),
                unrolled_steps=k,
                error=f"{type(exc).__name__}: {exc}",
            )

    @torch.no_grad()
    def run_step_graph_frame(self, phys0: PhysicsState, k_steps: int) -> tuple[StateSnapshot, float, float, float]:
        """Reset static buffers to ``phys0`` and replay the 1-step graph ``k_steps`` times."""
        if self.step_graph is None:
            raise RuntimeError("step_graph has not been captured")
        _sync(self.device)
        ev_t0 = torch.cuda.Event(enable_timing=True)
        ev_r0 = torch.cuda.Event(enable_timing=True)
        ev_r1 = torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        ev_t0.record()
        self.reset_buffers(phys0)
        ev_r0.record()
        for _ in range(int(k_steps)):
            self.step_graph.replay()
        ev_r1.record()
        _sync(self.device)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        gpu_replay_ms = float(ev_r0.elapsed_time(ev_r1))
        gpu_total_ms = float(ev_t0.elapsed_time(ev_r1))
        return self.snapshot(), wall_ms, gpu_replay_ms, gpu_total_ms

    @torch.no_grad()
    def run_unrolled_graph_frame(self, phys0: PhysicsState) -> tuple[StateSnapshot, float, float, float]:
        """Reset static buffers to ``phys0`` and replay the full ``K``-step graph once."""
        if self.unrolled_graph is None:
            raise RuntimeError("unrolled_graph has not been captured")
        _sync(self.device)
        ev_t0 = torch.cuda.Event(enable_timing=True)
        ev_r0 = torch.cuda.Event(enable_timing=True)
        ev_r1 = torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        ev_t0.record()
        self.reset_buffers(phys0)
        ev_r0.record()
        self.unrolled_graph.replay()
        ev_r1.record()
        _sync(self.device)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        gpu_replay_ms = float(ev_r0.elapsed_time(ev_r1))
        gpu_total_ms = float(ev_t0.elapsed_time(ev_r1))
        return self.snapshot(), wall_ms, gpu_replay_ms, gpu_total_ms


@torch.no_grad()
def run_unified_solver_frame(
    solver_spec: SolverSpec,
    case: EvalCase,
    *,
    k_steps: int,
    initial_scale: float,
    device: torch.device,
) -> tuple[StateSnapshot, float, float, dict[str, Any]]:
    """Run canonical ``UnifiedSolver.solve_frame`` with ``no_ls=True`` and custom ``initial_scale``."""
    solver = solver_spec.solver
    model = solver.direct_model
    assert model is not None
    oracle = case.oracle
    prev_scale = float(model.initial_scale)
    model.initial_scale = float(initial_scale)
    try:
        solver.invalidate_caches()
        oracle.reset_frame_caches()
        phys = oracle.make_physics_state(case.initial_positions, case.initial_velocity)
        opt = OptimizerState.zeros(oracle.num_nodes, solver.cfg.latent_dim, device)
        opt.on_new_frame(keep_latent=False)

        _sync(device)
        use_cuda = device.type == "cuda"
        if use_cuda:
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
        t0 = time.perf_counter()
        res = solver.solve_frame(oracle, phys, opt, SolverBudget(K=int(k_steps)))
        if use_cuda:
            ev1.record()
        _sync(device)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        gpu_ms = float(ev0.elapsed_time(ev1)) if use_cuda else wall_ms

        log_s = (
            res.opt.log_scale.detach().clone()
            if res.opt.log_scale is not None
            else torch.full((1, 3), math.log(initial_scale), dtype=torch.float32, device=device)
        )
        snap = StateSnapshot(
            x=res.phys.x.detach().double().clone(),
            last_grad=res.opt.last_grad.detach().double().clone(),
            last_step=res.opt.last_step.detach().double().clone(),
            log_scale=log_s,
        )
        tel = {
            "iters_run": int(res.telemetry.iters_run),
            "exploded": bool(res.telemetry.exploded),
            "grad_evals": int(res.telemetry.grad_evals),
            "direct_fast_evals": int(res.telemetry.direct_fast_evals),
            "energy_evals": int(res.telemetry.energy_evals),
            "global_cap_applied": int(res.telemetry.global_cap_applied),
            "line_search_calls": int(res.telemetry.line_search_calls),
            "amg_builds": int(res.telemetry.amg_builds),
            "wall_ms_telemetry": float(res.telemetry.wall_ms),
            "physics_dat_ms": float(res.telemetry.physics_dat_ms),
            "gnn_ms": float(res.telemetry.gnn_ms),
        }
        return snap, wall_ms, gpu_ms, tel
    finally:
        model.initial_scale = prev_scale


@torch.no_grad()
def probe_graph_breaks(
    case: EvalCase,
    solver_spec: SolverSpec,
    *,
    initial_scale: float,
    device: torch.device,
) -> dict[str, Any]:
    """Empirically probe known CUDA Graph capture-break mechanisms on a real case."""
    if device.type != "cuda":
        return {"skipped": "non-CUDA device"}

    oracle = case.oracle
    solver = solver_spec.solver
    model = solver.direct_model
    assert model is not None
    phys0 = oracle.make_physics_state(case.initial_positions, case.initial_velocity)
    probes: dict[str, Any] = {}

    # Probe 1: Capturing UnifiedSolver.iterate directly (expected to fail due to host syncs).
    stream1 = torch.cuda.Stream(device=device)
    prev_scale = float(model.initial_scale)
    model.initial_scale = float(initial_scale)
    try:
        phys_p1 = oracle.make_physics_state(case.initial_positions, case.initial_velocity)
        opt_p1 = OptimizerState.zeros(oracle.num_nodes, solver.cfg.latent_dim, device)
        opt_p1.on_new_frame(keep_latent=False)
        # Warmup 1 eager step first so JIT isn't the failure cause.
        solver.iterate(oracle, phys_p1, opt_p1, iter_idx=0, max_escalations=0, record_trace=False)
        _sync(device)
        g1 = torch.cuda.CUDAGraph()
        stream1.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.graph(g1, stream=stream1):
            solver.iterate(oracle, phys_p1, opt_p1, iter_idx=1, max_escalations=0, record_trace=False)
        torch.cuda.current_stream(device).wait_stream(stream1)
        _sync(device)
        probes["unified_solver_iterate_direct_capture"] = {
            "captured": True,
            "error": None,
            "note": "Unexpectedly succeeded without host-sync capture error",
        }
    except Exception as exc:
        try:
            _sync(device)
        except Exception:
            pass
        probes["unified_solver_iterate_direct_capture"] = {
            "captured": False,
            "error": f"{type(exc).__name__}: {exc}",
            "cause": (
                "UnifiedSolver.iterate performs per-iteration GPU->CPU synchronizations "
                "(torch.isfinite(g).all(), g.norm().item(), torch.isfinite(dx).all(), "
                "bool(pinned.any()), clip_frac.item(), x.abs().max().item()) and reallocates state tensors."
            ),
        }
    finally:
        model.initial_scale = prev_scale

    # Probe 2: Capturing oracle.evaluate_direct_step(..., need_energy=True) (expected to fail on .item()).
    stream2 = torch.cuda.Stream(device=device)
    try:
        x_p2 = phys0.x.clone()
        phys_p2 = oracle.make_physics_state(case.initial_positions, case.initial_velocity)
        # Warmup energy path outside capture
        oracle.evaluate_direct_step(phys_p2, x_p2, x_lag=None, need_energy=True)
        _sync(device)
        g2 = torch.cuda.CUDAGraph()
        stream2.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.graph(g2, stream=stream2):
            oracle.evaluate_direct_step(phys_p2, x_p2, x_lag=None, need_energy=True)
        torch.cuda.current_stream(device).wait_stream(stream2)
        _sync(device)
        probes["evaluate_direct_step_need_energy_true"] = {
            "captured": True,
            "error": None,
        }
    except Exception as exc:
        try:
            _sync(device)
        except Exception:
            pass
        probes["evaluate_direct_step_need_energy_true"] = {
            "captured": False,
            "error": f"{type(exc).__name__}: {exc}",
            "cause": (
                "CoupledSystemOracle.evaluate_direct_step(..., need_energy=True) calls "
                "float(energy.item()) to return a Python float, forcing a D2H sync forbidden in CUDA stream capture."
            ),
        }

    # Probe 3: Capturing pure step with use_non_ipc_cuda_graph=True left ON during warmup on a fresh stream
    # (tests whether CoupledSystem's nested graph skips KernelLauncher warmup on the outer capture stream).
    runner_p3 = PureDirect1208GraphRunner(oracle, model, initial_scale=initial_scale)
    cap_p3 = runner_p3.capture_step_graph(
        phys0, warmup_steps=2, disable_nested_graph_on_warmup=False
    )
    probes["pure_step_capture_without_disabling_nested_phys_graph_on_warmup"] = {
        "captured": cap_p3.succeeded,
        "error": cap_p3.error,
        "warmup_ms": cap_p3.warmup_ms,
        "capture_ms": cap_p3.capture_ms,
        "note": (
            "CoupledSystem.eval_all skips its internal non-IPC CUDA graph when "
            "torch.cuda.is_current_stream_capturing() is True, falling back to _eval_non_ipc_body. "
            "If Warp kernels were not yet compiled/loaded before capture, leaving use_non_ipc_cuda_graph=True "
            "during warmup warms up only CoupledSystem's internal side stream, not the outer capture stream's "
            "KernelLauncher command cache."
        ),
    }

    # Document architectural/static notes for broader mslopt variants.
    probes["architectural_notes"] = {
        "1208_levels1_always": (
            "Pure 1208 (levels=1, fusion='always') has zero host syncs and zero iteration-dependent "
            "branches in MultiScaleOptimizer.forward; both 1-step and K-step unrolled graphs capture cleanly."
        ),
        "multiscale_levels_gt_1_note": (
            "MultiScaleOptimizer with levels>=2 builds TopologyHierarchy via MIS-1 coarsening using "
            "bool(unassigned.any())/nonzero()/torch.unique(), so hierarchy must be pre-warmed outside capture. "
            "fusion='early*' variants branch on `iteration < 5`, requiring either two captured step graphs "
            "(early/late) or a single unrolled K-step graph."
        ),
        "warp_atomic_add_nondeterminism": (
            "Warp cloth elasticity_gradient and tet _tet_eval_het_kernel accumulate vertex gradients with "
            "FP32 wp.atomic_add, introducing ~1e-7..1e-6 run-to-run floating-point reduction differences "
            "even between consecutive eager runs (and between eager and captured graph replays)."
        ),
    }
    return probes


def benchmark_case(
    case: EvalCase,
    solver_spec: SolverSpec,
    *,
    k_steps: int,
    repeats: int,
    warmup_steps: int,
    initial_scale: float,
    device: torch.device,
) -> dict[str, Any]:
    """Run all eager and CUDA Graph benchmarks plus numerical parity checks on one case."""
    oracle = case.oracle
    model = solver_spec.solver.direct_model
    assert model is not None
    phys0 = oracle.make_physics_state(case.initial_positions, case.initial_velocity)
    runner = PureDirect1208GraphRunner(oracle, model, initial_scale=initial_scale)

    # 1. Warmup + benchmark UnifiedSolver.solve_frame (canonical eager baseline)
    _snap_u_warm, _, _, _ = run_unified_solver_frame(
        solver_spec, case, k_steps=k_steps, initial_scale=initial_scale, device=device
    )
    u_wall: list[float] = []
    u_gpu: list[float] = []
    u_snap_first: StateSnapshot | None = None
    u_tel_last: dict[str, Any] = {}
    for r in range(repeats):
        snap_u, w_ms, g_ms, tel_u = run_unified_solver_frame(
            solver_spec, case, k_steps=k_steps, initial_scale=initial_scale, device=device
        )
        u_wall.append(w_ms)
        u_gpu.append(g_ms)
        u_tel_last = tel_u
        if r == 0:
            u_snap_first = snap_u
    assert u_snap_first is not None
    unified_timing = _summarize_timings(u_wall, u_gpu, u_gpu, k_steps)

    # 2. Pure eager WITHOUT CoupledSystem nested physics graph (true zero-graph eager)
    runner.run_pure_eager_once(phys0, k_steps, use_nested_physics_graph=False)
    pe_npg_wall: list[float] = []
    pe_npg_gpu_loop: list[float] = []
    pe_npg_gpu_tot: list[float] = []
    pe_npg_snap0: StateSnapshot | None = None
    pe_npg_snap1: StateSnapshot | None = None
    for r in range(repeats):
        snap_e, w_ms, gl_ms, gt_ms = runner.run_pure_eager_once(
            phys0, k_steps, use_nested_physics_graph=False
        )
        pe_npg_wall.append(w_ms)
        pe_npg_gpu_loop.append(gl_ms)
        pe_npg_gpu_tot.append(gt_ms)
        if r == 0:
            pe_npg_snap0 = snap_e
        elif r == 1:
            pe_npg_snap1 = snap_e
    assert pe_npg_snap0 is not None
    if pe_npg_snap1 is None:
        pe_npg_snap1, _, _, _ = runner.run_pure_eager_once(phys0, k_steps, use_nested_physics_graph=False)
    pure_eager_no_phys_graph_timing = _summarize_timings(
        pe_npg_wall, pe_npg_gpu_loop, pe_npg_gpu_tot, k_steps
    )

    # 3. Pure eager WITH default CoupledSystem nested physics graph (use_non_ipc_cuda_graph=True)
    runner.run_pure_eager_once(phys0, k_steps, use_nested_physics_graph=True)
    pe_def_wall: list[float] = []
    pe_def_gpu_loop: list[float] = []
    pe_def_gpu_tot: list[float] = []
    pe_def_snap0: StateSnapshot | None = None
    for r in range(repeats):
        snap_ed, w_ms, gl_ms, gt_ms = runner.run_pure_eager_once(
            phys0, k_steps, use_nested_physics_graph=True
        )
        pe_def_wall.append(w_ms)
        pe_def_gpu_loop.append(gl_ms)
        pe_def_gpu_tot.append(gt_ms)
        if r == 0:
            pe_def_snap0 = snap_ed
    assert pe_def_snap0 is not None
    pure_eager_default_timing = _summarize_timings(
        pe_def_wall, pe_def_gpu_loop, pe_def_gpu_tot, k_steps
    )

    # 4. Single-step CUDAGraph capture + K-replay fixed-input benchmark
    step_cap = runner.capture_step_graph(
        phys0, warmup_steps=warmup_steps, disable_nested_graph_on_warmup=True
    )
    step_timing: RepeatTimingStats | None = None
    step_snap0: StateSnapshot | None = None
    step_snap_last: StateSnapshot | None = None
    if step_cap.succeeded:
        # 1 throwaway replay before timed repeats
        runner.run_step_graph_frame(phys0, k_steps)
        s_wall: list[float] = []
        s_gpu_rep: list[float] = []
        s_gpu_tot: list[float] = []
        for r in range(repeats):
            snap_s, w_ms, gr_ms, gt_ms = runner.run_step_graph_frame(phys0, k_steps)
            s_wall.append(w_ms)
            s_gpu_rep.append(gr_ms)
            s_gpu_tot.append(gt_ms)
            if r == 0:
                step_snap0 = snap_s
            step_snap_last = snap_s
        step_timing = _summarize_timings(s_wall, s_gpu_rep, s_gpu_tot, k_steps)

    # 5. Full K-step unrolled CUDAGraph capture + 1-replay fixed-input benchmark
    unrolled_cap = runner.capture_unrolled_graph(
        phys0, k_steps, warmup_steps=max(1, warmup_steps), disable_nested_graph_on_warmup=True
    )
    unrolled_timing: RepeatTimingStats | None = None
    unrolled_snap0: StateSnapshot | None = None
    unrolled_snap_last: StateSnapshot | None = None
    if unrolled_cap.succeeded:
        runner.run_unrolled_graph_frame(phys0)
        k_wall: list[float] = []
        k_gpu_rep: list[float] = []
        k_gpu_tot: list[float] = []
        for r in range(repeats):
            snap_k, w_ms, gr_ms, gt_ms = runner.run_unrolled_graph_frame(phys0)
            k_wall.append(w_ms)
            k_gpu_rep.append(gr_ms)
            k_gpu_tot.append(gt_ms)
            if r == 0:
                unrolled_snap0 = snap_k
            unrolled_snap_last = snap_k
        unrolled_timing = _summarize_timings(k_wall, k_gpu_rep, k_gpu_tot, k_steps)

    # Parity comparisons
    pinned = oracle.pinned
    diffs: dict[str, Any] = {
        "eager_repeat_nondeterminism": compare_snapshots(pe_npg_snap0, pe_npg_snap1, pinned),
        "pure_eager_default_vs_no_phys_graph": compare_snapshots(pe_def_snap0, pe_npg_snap0, pinned),
        "pure_eager_vs_unified_eager": compare_snapshots(pe_npg_snap0, u_snap_first, pinned),
    }
    if step_snap0 is not None:
        diffs["step_graph_vs_pure_eager"] = compare_snapshots(step_snap0, pe_npg_snap0, pinned)
        diffs["step_graph_vs_unified_eager"] = compare_snapshots(step_snap0, u_snap_first, pinned)
        if step_snap_last is not None:
            diffs["step_graph_repeat_determinism"] = compare_snapshots(step_snap0, step_snap_last, pinned)
    if unrolled_snap0 is not None:
        diffs["unrolled_graph_vs_pure_eager"] = compare_snapshots(unrolled_snap0, pe_npg_snap0, pinned)
        diffs["unrolled_graph_vs_unified_eager"] = compare_snapshots(unrolled_snap0, u_snap_first, pinned)
        if step_snap0 is not None:
            diffs["unrolled_vs_step_graph"] = compare_snapshots(unrolled_snap0, step_snap0, pinned)
        if unrolled_snap_last is not None:
            diffs["unrolled_graph_repeat_determinism"] = compare_snapshots(
                unrolled_snap0, unrolled_snap_last, pinned
            )

    # Speedups & break-even overhead
    speedups: dict[str, Any] = {}
    if step_timing is not None:
        save_vs_pure_npg = pure_eager_no_phys_graph_timing.wall_median_ms - step_timing.wall_median_ms
        save_vs_unified = unified_timing.wall_median_ms - step_timing.wall_median_ms
        step_overhead_ms = step_cap.warmup_ms + step_cap.capture_ms
        speedups["step_graph_vs_unified_wall"] = (
            unified_timing.wall_median_ms / max(step_timing.wall_median_ms, 1e-9)
        )
        speedups["step_graph_vs_pure_eager_no_phys_graph_wall"] = (
            pure_eager_no_phys_graph_timing.wall_median_ms / max(step_timing.wall_median_ms, 1e-9)
        )
        speedups["step_graph_vs_pure_eager_default_wall"] = (
            pure_eager_default_timing.wall_median_ms / max(step_timing.wall_median_ms, 1e-9)
        )
        speedups["step_graph_breakeven_frames_vs_unified"] = (
            (step_overhead_ms / save_vs_unified) if save_vs_unified > 0 else None
        )
        speedups["step_graph_breakeven_frames_vs_pure_eager_no_phys_graph"] = (
            (step_overhead_ms / save_vs_pure_npg) if save_vs_pure_npg > 0 else None
        )

    if unrolled_timing is not None:
        save_u_pure_npg = pure_eager_no_phys_graph_timing.wall_median_ms - unrolled_timing.wall_median_ms
        save_u_unified = unified_timing.wall_median_ms - unrolled_timing.wall_median_ms
        unrolled_overhead_ms = unrolled_cap.warmup_ms + unrolled_cap.capture_ms
        speedups["unrolled_graph_vs_unified_wall"] = (
            unified_timing.wall_median_ms / max(unrolled_timing.wall_median_ms, 1e-9)
        )
        speedups["unrolled_graph_vs_pure_eager_no_phys_graph_wall"] = (
            pure_eager_no_phys_graph_timing.wall_median_ms / max(unrolled_timing.wall_median_ms, 1e-9)
        )
        speedups["unrolled_graph_vs_pure_eager_default_wall"] = (
            pure_eager_default_timing.wall_median_ms / max(unrolled_timing.wall_median_ms, 1e-9)
        )
        if step_timing is not None:
            speedups["unrolled_vs_step_graph_wall"] = (
                step_timing.wall_median_ms / max(unrolled_timing.wall_median_ms, 1e-9)
            )
            speedups["unrolled_vs_step_graph_gpu_replay"] = (
                step_timing.gpu_replay_median_ms / max(unrolled_timing.gpu_replay_median_ms, 1e-9)
            )
        speedups["unrolled_breakeven_frames_vs_unified"] = (
            (unrolled_overhead_ms / save_u_unified) if save_u_unified > 0 else None
        )
        speedups["unrolled_breakeven_frames_vs_pure_eager_no_phys_graph"] = (
            (unrolled_overhead_ms / save_u_pure_npg) if save_u_pure_npg > 0 else None
        )

    # Post-solve sanity diagnostics (computed outside timed loops)
    post_diag = {
        "pure_eager": compute_post_solve_diagnostics(oracle, phys0, pe_npg_snap0.x),
        "step_graph": (
            compute_post_solve_diagnostics(oracle, phys0, step_snap0.x)
            if step_snap0 is not None
            else None
        ),
        "unrolled_graph": (
            compute_post_solve_diagnostics(oracle, phys0, unrolled_snap0.x)
            if unrolled_snap0 is not None
            else None
        ),
    }

    # Release captured graphs promptly before moving to next topology
    runner.step_graph = None
    runner.unrolled_graph = None
    del runner
    gc.collect()

    return {
        "case": {
            "family": case.family,
            "sample_idx": case.sample_idx,
            "name": case.name,
            "metadata": dict(case.metadata),
        },
        "k_steps": int(k_steps),
        "initial_scale": float(initial_scale),
        "unified_telemetry": u_tel_last,
        "timings": {
            "unified_eager": asdict(unified_timing),
            "pure_eager_no_phys_graph": asdict(pure_eager_no_phys_graph_timing),
            "pure_eager_default": asdict(pure_eager_default_timing),
            "graph_step_k": asdict(step_timing) if step_timing is not None else None,
            "graph_unrolled_k": asdict(unrolled_timing) if unrolled_timing is not None else None,
        },
        "capture": {
            "step_graph": asdict(step_cap),
            "unrolled_graph": asdict(unrolled_cap),
        },
        "speedups": speedups,
        "diffs": diffs,
        "post_solve": post_diag,
    }


def _aggregate_family(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def _med(vals: list[float | None]) -> float | None:
        clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
        return float(statistics.median(clean)) if clean else None

    def _max(vals: list[float | None]) -> float | None:
        clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
        return float(max(clean)) if clean else None

    return {
        "num_cases": len(rows),
        "step_capture_ok": sum(1 for r in rows if r["capture"]["step_graph"]["succeeded"]),
        "unrolled_capture_ok": sum(1 for r in rows if r["capture"]["unrolled_graph"]["succeeded"]),
        "median_unified_wall_ms": _med([r["timings"]["unified_eager"]["wall_median_ms"] for r in rows]),
        "median_pure_eager_no_phys_graph_wall_ms": _med(
            [r["timings"]["pure_eager_no_phys_graph"]["wall_median_ms"] for r in rows]
        ),
        "median_pure_eager_default_wall_ms": _med(
            [r["timings"]["pure_eager_default"]["wall_median_ms"] for r in rows]
        ),
        "median_step_graph_wall_ms": _med(
            [r["timings"]["graph_step_k"]["wall_median_ms"] if r["timings"]["graph_step_k"] else None for r in rows]
        ),
        "median_step_graph_gpu_replay_ms": _med(
            [
                r["timings"]["graph_step_k"]["gpu_replay_median_ms"]
                if r["timings"]["graph_step_k"]
                else None
                for r in rows
            ]
        ),
        "median_unrolled_graph_wall_ms": _med(
            [
                r["timings"]["graph_unrolled_k"]["wall_median_ms"]
                if r["timings"]["graph_unrolled_k"]
                else None
                for r in rows
            ]
        ),
        "median_unrolled_graph_gpu_replay_ms": _med(
            [
                r["timings"]["graph_unrolled_k"]["gpu_replay_median_ms"]
                if r["timings"]["graph_unrolled_k"]
                else None
                for r in rows
            ]
        ),
        "median_step_warmup_ms": _med([r["capture"]["step_graph"]["warmup_ms"] for r in rows]),
        "median_step_capture_ms": _med([r["capture"]["step_graph"]["capture_ms"] for r in rows]),
        "median_unrolled_warmup_ms": _med([r["capture"]["unrolled_graph"]["warmup_ms"] for r in rows]),
        "median_unrolled_capture_ms": _med([r["capture"]["unrolled_graph"]["capture_ms"] for r in rows]),
        "median_speedup_step_vs_unified": _med(
            [r["speedups"].get("step_graph_vs_unified_wall") for r in rows]
        ),
        "median_speedup_unrolled_vs_unified": _med(
            [r["speedups"].get("unrolled_graph_vs_unified_wall") for r in rows]
        ),
        "median_speedup_unrolled_vs_pure_no_phys_graph": _med(
            [r["speedups"].get("unrolled_graph_vs_pure_eager_no_phys_graph_wall") for r in rows]
        ),
        "median_speedup_unrolled_vs_pure_default": _med(
            [r["speedups"].get("unrolled_graph_vs_pure_eager_default_wall") for r in rows]
        ),
        "max_abs_x_eager_nondet": _max(
            [r["diffs"]["eager_repeat_nondeterminism"]["max_abs_x"] for r in rows]
        ),
        "max_abs_x_step_vs_pure_eager": _max(
            [
                r["diffs"]["step_graph_vs_pure_eager"]["max_abs_x"]
                if "step_graph_vs_pure_eager" in r["diffs"]
                else None
                for r in rows
            ]
        ),
        "max_abs_x_unrolled_vs_pure_eager": _max(
            [
                r["diffs"]["unrolled_graph_vs_pure_eager"]["max_abs_x"]
                if "unrolled_graph_vs_pure_eager" in r["diffs"]
                else None
                for r in rows
            ]
        ),
        "max_abs_log_scale_unrolled_vs_pure_eager": _max(
            [
                r["diffs"]["unrolled_graph_vs_pure_eager"]["max_abs_log_scale"]
                if "unrolled_graph_vs_pure_eager" in r["diffs"]
                else None
                for r in rows
            ]
        ),
        "max_abs_x_unrolled_repeat_det": _max(
            [
                r["diffs"]["unrolled_graph_repeat_determinism"]["max_abs_x"]
                if "unrolled_graph_repeat_determinism" in r["diffs"]
                else None
                for r in rows
            ]
        ),
        "max_pin_drift_unrolled": _max(
            [
                r["post_solve"]["unrolled_graph"]["pin_drift"]
                if r["post_solve"]["unrolled_graph"] is not None
                else None
                for r in rows
            ]
        ),
    }


def _fmt(val: float | None, spec: str = ".2f") -> str:
    if val is None or not math.isfinite(val):
        return "n/a"
    return format(val, spec)


def render_markdown_summary(payload: dict[str, Any]) -> str:
    """Render a concise Markdown summary report of timings, overhead, parity, and graph breaks."""
    meta = payload["meta"]
    agg = payload["aggregate"]
    lines: list[str] = [
        "# Native 1208 CUDA Graph Replay Smoke Benchmark",
        "",
        f"- **Device**: `{meta['device_name']}` | PyTorch `{meta['torch_version']}` | CUDA `{meta['cuda_version']}` | Warp `{meta['warp_version']}`",
        f"- **Model**: `1208` (`2026-12-08.pt`, params={meta['num_params']}, `initial_scale={meta['initial_scale']:g}`)",
        f"- **Config**: `K={meta['k_steps']}`, `count={meta['count']}` per family, `seed={meta['seed']}`, `repeats={meta['repeats']}`, `warmup_steps={meta['warmup_steps']}`",
        "",
        "## Family Medians (Full Frame, K=30)",
        "",
        "| Family | Cases | Unified Eager (ms) | Pure Eager no-phys-graph (ms) | Pure Eager default (ms) | 1-Step Graph xK wall (ms) | K-Step Unrolled wall (ms) | K-Step GPU replay (ms) | Speedup vs Unified | Speedup vs Pure (no-pg) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for fam, s in agg.items():
        lines.append(
            f"| {fam} | {s['num_cases']} | {_fmt(s['median_unified_wall_ms'])} | "
            f"{_fmt(s['median_pure_eager_no_phys_graph_wall_ms'])} | "
            f"{_fmt(s['median_pure_eager_default_wall_ms'])} | "
            f"{_fmt(s['median_step_graph_wall_ms'])} | "
            f"{_fmt(s['median_unrolled_graph_wall_ms'])} | "
            f"{_fmt(s['median_unrolled_graph_gpu_replay_ms'])} | "
            f"{_fmt(s['median_speedup_unrolled_vs_unified'])}x | "
            f"{_fmt(s['median_speedup_unrolled_vs_pure_no_phys_graph'])}x |"
        )

    lines.extend(
        [
            "",
            "## Capture Overhead & Numerical Parity (vs Pure Eager)",
            "",
            "| Family | 1-Step Warmup / Capture (ms) | K-Step Warmup / Capture (ms) | Eager-vs-Eager max dx | 1-Step vs Eager max dx | Unrolled vs Eager max dx | Unrolled vs Eager max dlog | Unrolled Repeat max dx | Max Pin Drift |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for fam, s in agg.items():
        lines.append(
            f"| {fam} | {_fmt(s['median_step_warmup_ms'])} / {_fmt(s['median_step_capture_ms'])} | "
            f"{_fmt(s['median_unrolled_warmup_ms'])} / {_fmt(s['median_unrolled_capture_ms'])} | "
            f"{_fmt(s['max_abs_x_eager_nondet'], '.2e')} | "
            f"{_fmt(s['max_abs_x_step_vs_pure_eager'], '.2e')} | "
            f"{_fmt(s['max_abs_x_unrolled_vs_pure_eager'], '.2e')} | "
            f"{_fmt(s['max_abs_log_scale_unrolled_vs_pure_eager'], '.2e')} | "
            f"{_fmt(s['max_abs_x_unrolled_repeat_det'], '.2e')} | "
            f"{_fmt(s['max_pin_drift_unrolled'], '.2e')} |"
        )

    lines.extend(
        [
            "",
            "## Per-Case Details",
            "",
            "| Case | N | Unified (ms) | Pure no-pg (ms) | Pure def (ms) | 1-Step xK (ms) | Unrolled (ms) | Unrolled GPU (ms) | Cap (1s / K) ms | Max dx (Unrolled vs Eager) | Unified Iters |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in payload["cases"]:
        c = r["case"]
        t = r["timings"]
        cap = r["capture"]
        d_u = r["diffs"].get("unrolled_graph_vs_pure_eager", {})
        lines.append(
            f"| {c['name']} | {c['metadata'].get('num_nodes', '?')} | "
            f"{_fmt(t['unified_eager']['wall_median_ms'])} | "
            f"{_fmt(t['pure_eager_no_phys_graph']['wall_median_ms'])} | "
            f"{_fmt(t['pure_eager_default']['wall_median_ms'])} | "
            f"{_fmt(t['graph_step_k']['wall_median_ms'] if t['graph_step_k'] else None)} | "
            f"{_fmt(t['graph_unrolled_k']['wall_median_ms'] if t['graph_unrolled_k'] else None)} | "
            f"{_fmt(t['graph_unrolled_k']['gpu_replay_median_ms'] if t['graph_unrolled_k'] else None)} | "
            f"{_fmt(cap['step_graph']['capture_ms'])} / {_fmt(cap['unrolled_graph']['capture_ms'])} | "
            f"{_fmt(d_u.get('max_abs_x'), '.2e')} | "
            f"{r['unified_telemetry']['iters_run']} |"
        )

    if payload.get("graph_break_probes"):
        lines.extend(["", "## Graph Break Probes", ""])
        for pname, pval in payload["graph_break_probes"].items():
            if isinstance(pval, dict) and "captured" in pval:
                status = "CAPTURED" if pval["captured"] else "BLOCKED"
                err = pval.get("error")
                lines.append(f"- **`{pname}`**: `{status}`" + (f" — `{err}`" if err else ""))
                if pval.get("cause"):
                    lines.append(f"  - Cause: {pval['cause']}")
                if pval.get("note"):
                    lines.append(f"  - Note: {pval['note']}")
    lines.append("")
    return "\n".join(lines)


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    fieldnames = [
        "family",
        "name",
        "num_nodes",
        "num_pins",
        "k_steps",
        "initial_scale",
        "unified_iters_run",
        "unified_exploded",
        "unified_wall_ms",
        "pure_eager_no_phys_graph_wall_ms",
        "pure_eager_default_wall_ms",
        "step_graph_wall_ms",
        "step_graph_gpu_replay_ms",
        "unrolled_graph_wall_ms",
        "unrolled_graph_gpu_replay_ms",
        "step_warmup_ms",
        "step_capture_ms",
        "unrolled_warmup_ms",
        "unrolled_capture_ms",
        "speedup_unrolled_vs_unified",
        "speedup_unrolled_vs_pure_no_pg",
        "eager_nondet_max_abs_x",
        "step_vs_eager_max_abs_x",
        "unrolled_vs_eager_max_abs_x",
        "unrolled_vs_eager_max_abs_log_scale",
        "unrolled_repeat_det_max_abs_x",
        "unrolled_pin_drift",
        "unrolled_rel_grad",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            c = r["case"]
            t = r["timings"]
            cap = r["capture"]
            d = r["diffs"]
            ps = r["post_solve"]["unrolled_graph"] or {}
            writer.writerow(
                {
                    "family": c["family"],
                    "name": c["name"],
                    "num_nodes": c["metadata"].get("num_nodes"),
                    "num_pins": c["metadata"].get("num_pins"),
                    "k_steps": r["k_steps"],
                    "initial_scale": r["initial_scale"],
                    "unified_iters_run": r["unified_telemetry"]["iters_run"],
                    "unified_exploded": r["unified_telemetry"]["exploded"],
                    "unified_wall_ms": t["unified_eager"]["wall_median_ms"],
                    "pure_eager_no_phys_graph_wall_ms": t["pure_eager_no_phys_graph"]["wall_median_ms"],
                    "pure_eager_default_wall_ms": t["pure_eager_default"]["wall_median_ms"],
                    "step_graph_wall_ms": t["graph_step_k"]["wall_median_ms"] if t["graph_step_k"] else None,
                    "step_graph_gpu_replay_ms": (
                        t["graph_step_k"]["gpu_replay_median_ms"] if t["graph_step_k"] else None
                    ),
                    "unrolled_graph_wall_ms": (
                        t["graph_unrolled_k"]["wall_median_ms"] if t["graph_unrolled_k"] else None
                    ),
                    "unrolled_graph_gpu_replay_ms": (
                        t["graph_unrolled_k"]["gpu_replay_median_ms"] if t["graph_unrolled_k"] else None
                    ),
                    "step_warmup_ms": cap["step_graph"]["warmup_ms"],
                    "step_capture_ms": cap["step_graph"]["capture_ms"],
                    "unrolled_warmup_ms": cap["unrolled_graph"]["warmup_ms"],
                    "unrolled_capture_ms": cap["unrolled_graph"]["capture_ms"],
                    "speedup_unrolled_vs_unified": r["speedups"].get("unrolled_graph_vs_unified_wall"),
                    "speedup_unrolled_vs_pure_no_pg": r["speedups"].get(
                        "unrolled_graph_vs_pure_eager_no_phys_graph_wall"
                    ),
                    "eager_nondet_max_abs_x": d["eager_repeat_nondeterminism"]["max_abs_x"],
                    "step_vs_eager_max_abs_x": d.get("step_graph_vs_pure_eager", {}).get("max_abs_x"),
                    "unrolled_vs_eager_max_abs_x": d.get("unrolled_graph_vs_pure_eager", {}).get("max_abs_x"),
                    "unrolled_vs_eager_max_abs_log_scale": d.get("unrolled_graph_vs_pure_eager", {}).get(
                        "max_abs_log_scale"
                    ),
                    "unrolled_repeat_det_max_abs_x": d.get("unrolled_graph_repeat_determinism", {}).get(
                        "max_abs_x"
                    ),
                    "unrolled_pin_drift": ps.get("pin_drift"),
                    "unrolled_rel_grad": ps.get("rel_grad"),
                }
            )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Single-GPU CUDA Graph replay smoke benchmark for fixed-topology native 1208."
    )
    p.add_argument("--device", default="cuda", help="Target torch device (default: cuda)")
    p.add_argument(
        "--inputs",
        type=Path,
        default=DEFAULT_INPUTS_DIR,
        help="Pilot inputs directory containing reference/2026-12-08.pt",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for raw JSON/CSV/Markdown results",
    )
    p.add_argument("--families", default="proc_cloth,tet", help="Comma-separated families (proc_cloth,tet)")
    p.add_argument("--count", type=int, default=4, help="Number of cases per family (default: 4)")
    p.add_argument("--seed", type=int, default=2280151, help="Procedural curriculum seed")
    p.add_argument("--k", type=int, default=30, help="Iterations per frame (default: 30)")
    p.add_argument("--repeats", type=int, default=15, help="Repeated fixed-input frame runs per mode")
    p.add_argument("--warmup-steps", type=int, default=3, help="Warmup steps on capture stream before capture")
    p.add_argument(
        "--initial-scale",
        type=float,
        default=None,
        help="Override first-iteration initial scale for log_scale=log(initial_scale) (e.g. 1e-6); default uses checkpoint value",
    )
    p.add_argument(
        "--tag",
        default="",
        help="Optional filename prefix/suffix tag (writes results_<tag>.json etc. if set)",
    )
    p.add_argument("--no-probes", action="store_true", help="Skip controlled graph-break failure probes")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")

    import warp as wp

    families = parse_families(args.families)
    solver_spec = build_solver(variant="1208", device=device, inputs_dir=args.inputs)
    model = solver_spec.solver.direct_model
    assert model is not None
    eff_initial_scale = float(args.initial_scale) if args.initial_scale is not None else float(model.initial_scale)
    if eff_initial_scale <= 0.0:
        raise ValueError(f"--initial-scale must be positive, got {eff_initial_scale}")

    cases = build_eval_cases(
        device,
        count=int(args.count),
        seed=int(args.seed),
        families=families,
        no_ls=True,
        prefer_direct=True,
    )

    t_all0 = time.perf_counter()
    case_results: list[dict[str, Any]] = []
    for case in cases:
        res = benchmark_case(
            case,
            solver_spec,
            k_steps=int(args.k),
            repeats=int(args.repeats),
            warmup_steps=int(args.warmup_steps),
            initial_scale=eff_initial_scale,
            device=device,
        )
        case_results.append(res)
        t = res["timings"]
        du = res["diffs"].get("unrolled_graph_vs_pure_eager", {})
        print(
            f"[{case.family}:{case.name} N={case.metadata.get('num_nodes')}] "
            f"unified={t['unified_eager']['wall_median_ms']:.2f}ms "
            f"pure_nopg={t['pure_eager_no_phys_graph']['wall_median_ms']:.2f}ms "
            f"pure_def={t['pure_eager_default']['wall_median_ms']:.2f}ms "
            f"step_xK={t['graph_step_k']['wall_median_ms']:.2f}ms "
            f"unrolled={t['graph_unrolled_k']['wall_median_ms']:.2f}ms "
            f"(gpu={t['graph_unrolled_k']['gpu_replay_median_ms']:.2f}ms) "
            f"max_dx={_fmt(du.get('max_abs_x'), '.2e')} "
            f"cap(1s/K)={res['capture']['step_graph']['capture_ms']:.1f}/"
            f"{res['capture']['unrolled_graph']['capture_ms']:.1f}ms",
            flush=True,
        )

    probes: dict[str, Any] = {}
    if not args.no_probes and cases:
        probes = probe_graph_breaks(
            cases[0], solver_spec, initial_scale=eff_initial_scale, device=device
        )

    aggregate: dict[str, Any] = {}
    for fam in families:
        fam_rows = [r for r in case_results if r["case"]["family"] == fam]
        if fam_rows:
            aggregate[fam] = _aggregate_family(fam_rows)
    if len(families) > 1:
        aggregate["all"] = _aggregate_family(case_results)

    payload = _sanitize_json(
        {
            "meta": {
                "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(),
                "device": str(device),
                "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                "torch_version": str(torch.__version__),
                "cuda_version": str(torch.version.cuda),
                "warp_version": str(wp.__version__),
                "inputs_dir": str(args.inputs),
                "checkpoint_path": solver_spec.checkpoint_path,
                "checkpoint_sha256": solver_spec.checkpoint_sha256,
                "num_params": solver_spec.num_params,
                "model_config": solver_spec.model_config,
                "families": list(families),
                "count": int(args.count),
                "seed": int(args.seed),
                "k_steps": int(args.k),
                "repeats": int(args.repeats),
                "warmup_steps": int(args.warmup_steps),
                "initial_scale": eff_initial_scale,
                "total_wall_s": time.perf_counter() - t_all0,
            },
            "aggregate": aggregate,
            "cases": case_results,
            "graph_break_probes": probes,
        }
    )

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""
    json_path = out_dir / f"results{suffix}.json"
    csv_path = out_dir / f"cases{suffix}.csv"
    md_path = out_dir / f"summary{suffix}.md"

    json_path.write_text(json.dumps(payload, indent=2) + "\n")
    write_csv(case_results, csv_path)
    md_path.write_text(render_markdown_summary(payload))

    print(f"\nWrote raw results to {json_path}, {csv_path}, {md_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
