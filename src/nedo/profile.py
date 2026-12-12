"""Zero-overhead-when-disabled NVTX and PyTorch Profiler instrumentation for NeDO."""
from __future__ import annotations

import os
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import torch

ENABLED: bool = False
USE_TORCH_RECORD: bool = False


def configure(mode: str | None = None) -> None:
    """Configure profiling mode from ``mode`` or the ``NEDO_PROFILE`` environment variable.

    Supported modes:
    - ``""`` / ``"0"`` / ``"off"`` / ``"false"``: disabled (zero overhead on hot paths).
    - ``"1"`` / ``"nvtx"`` / ``"true"``: NVTX markers only (optimal for Nsight Systems ``nsys``).
    - ``"torch"`` / ``"all"``: NVTX + ``torch.profiler.record_function`` outside CUDA-graph capture.
    """
    global ENABLED, USE_TORCH_RECORD
    raw = os.environ.get("NEDO_PROFILE", "") if mode is None else mode
    norm = raw.strip().lower()
    if norm in ("", "0", "off", "false"):
        ENABLED = False
        USE_TORCH_RECORD = False
    elif norm in ("1", "nvtx", "true"):
        ENABLED = True
        USE_TORCH_RECORD = False
    elif norm in ("torch", "all"):
        ENABLED = True
        USE_TORCH_RECORD = True
    else:
        raise ValueError(f"Unknown NEDO_PROFILE mode {raw!r}; expected off, nvtx, torch, or all")


def _current_mode() -> str:
    if not ENABLED:
        return "off"
    return "torch" if USE_TORCH_RECORD else "nvtx"


def push(name: str) -> None:
    """Push a capture-safe NVTX range when profiling is enabled and CUDA is available."""
    if not ENABLED:
        return
    if torch.cuda.is_available():
        torch.cuda.nvtx.range_push(name)


def pop() -> None:
    """Pop a capture-safe NVTX range when profiling is enabled and CUDA is available."""
    if not ENABLED:
        return
    if torch.cuda.is_available():
        torch.cuda.nvtx.range_pop()


@contextmanager
def nvtx_range(name: str) -> Generator[None]:
    """Scoped profiling range: NVTX always (on CUDA) + ``record_function`` outside graph capture."""
    if not ENABLED:
        yield
        return
    use_nvtx = torch.cuda.is_available()
    capturing = use_nvtx and torch.cuda.is_current_stream_capturing()
    use_record = USE_TORCH_RECORD and not capturing
    if use_nvtx:
        torch.cuda.nvtx.range_push(name)
    try:
        if use_record:
            with torch.profiler.record_function(name):
                yield
        else:
            yield
    finally:
        if use_nvtx:
            torch.cuda.nvtx.range_pop()


class TraceHandle:
    """Lightweight handle yielded by ``trace_context`` exposing ``step()``."""

    __slots__ = ("_prof",)

    def __init__(self, prof: torch.profiler.profile | None = None) -> None:
        self._prof = prof

    def step(self) -> None:
        if self._prof is not None:
            self._prof.step()


_NOOP_HANDLE = TraceHandle(None)


@contextmanager
def trace_context(
    out_dir: str | Path | None,
    *,
    wait: int = 2,
    warmup: int = 2,
    active: int = 4,
    repeat: int = 1,
    rank: int = 0,
    profile_all_ranks: bool = False,
    record_shapes: bool = False,
    profile_memory: bool = False,
) -> Generator[TraceHandle]:
    """Manage a scheduled ``torch.profiler.profile`` session exporting Chrome trace + summary."""
    if out_dir is None or (rank != 0 and not profile_all_ranks):
        yield _NOOP_HANDLE
        return

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    has_cuda = torch.cuda.is_available()
    activities = [torch.profiler.ProfilerActivity.CPU]
    if has_cuda:
        activities.append(torch.profiler.ProfilerActivity.CUDA)

    def _on_trace_ready(prof: torch.profiler.profile) -> None:
        prof.export_chrome_trace(str(out_path / f"trace_rank{rank}.json.gz"))
        averages = prof.key_averages()
        sections: list[str] = []
        if has_cuda:
            sections.append("=== Top 30 by CUDA time ===")
            sections.append(averages.table(sort_by="cuda_time_total", row_limit=30))
        sections.append("=== Top 30 by CPU time ===")
        sections.append(averages.table(sort_by="cpu_time_total", row_limit=30))
        (out_path / f"summary_rank{rank}.txt").write_text("\n".join(sections) + "\n")

    prev_mode = _current_mode()
    configure("torch")
    try:
        sched = torch.profiler.schedule(wait=wait, warmup=warmup, active=active, repeat=repeat)
        with torch.profiler.profile(
            activities=activities,
            schedule=sched,
            on_trace_ready=_on_trace_ready,
            record_shapes=record_shapes,
            profile_memory=profile_memory,
        ) as prof:
            yield TraceHandle(prof)
    finally:
        configure(prev_mode)


configure()

__all__ = [
    "ENABLED",
    "USE_TORCH_RECORD",
    "TraceHandle",
    "configure",
    "nvtx_range",
    "pop",
    "push",
    "trace_context",
]
