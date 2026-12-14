"""Minimal locked-exam compatibility boundary for ``nedo.bench_v2.solvers``.

``src/nedo/bench_v2/solvers.py`` is SHA256-locked and imports ``build_graph`` and
``fused_backend`` at module load time. Canonical graph coarsening lives in
``nedo.numerics.coarsening`` and GPU kernels live in ``nedo.kernels``.
"""
from __future__ import annotations

from typing import Any

from ..numerics.coarsening import build_graph


def fused_backend(network: Any, graph: Any = None) -> None:
    """Retired legacy FusedMultigridOptimizer selector kept strictly for locked ``bench_v2`` import compatibility."""
    del network, graph
    return None


__all__ = ["build_graph", "fused_backend"]
