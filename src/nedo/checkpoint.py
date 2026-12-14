"""Minimal locked-exam compatibility boundary for ``nedo.bench_v2.solvers``.

``src/nedo/bench_v2/solvers.py`` is SHA256-locked and imports ``load_optimizer`` at
module load time. Canonical NPCO v2 checkpoint serialization lives in
``nedo.network.checkpoint`` (``save_npco_v2_checkpoint`` / ``load_npco_v2_checkpoint``)
and benchmark evaluation runs through ``nedo.benchmark.NPCOv2BenchSolver``.
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any


def load_optimizer(
    path: str | Path,
    device: Any = "cuda",
    *,
    eval_mode: bool = True,
    solver_overrides: Mapping[str, Any] | None = None,
) -> Any:
    """Retired legacy checkpoint loader kept strictly for locked ``bench_v2`` import compatibility."""
    del path, device, eval_mode, solver_overrides
    raise NotImplementedError(
        "Legacy NeDO checkpoints and LearnedNeDOSolver have been removed. "
        "Load NPCO v2 checkpoints via `nedo.network.load_npco_v2_checkpoint` "
        "and evaluate via `nedo.benchmark.NPCOv2BenchSolver`."
    )


__all__ = ["load_optimizer"]
