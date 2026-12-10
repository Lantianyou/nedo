"""Fused Triton inference backends for flat and multigrid neural optimizers."""
from __future__ import annotations

from .flat import FusedOptimizer
from .multigrid import FusedMultigridOptimizer


def fused_backend(network, graph=None):
    """Select the fastest supported fused Triton backend for ``network`` and ``graph``."""
    if FusedOptimizer.supports(network, graph):
        return FusedOptimizer
    if FusedMultigridOptimizer.supports(network, graph):
        return FusedMultigridOptimizer
    return None


__all__ = ["FusedOptimizer", "FusedMultigridOptimizer", "fused_backend"]
