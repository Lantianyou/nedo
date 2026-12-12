"""Fused Triton inference backend for multigrid neural optimizers."""
from __future__ import annotations

from .v2 import FusedMultigridV2Engine as FusedMultigridOptimizer


def fused_backend(network, graph=None):
    """Select the fused Triton backend for ``network`` and ``graph``, if supported."""
    if FusedMultigridOptimizer.supports(network, graph):
        return FusedMultigridOptimizer
    return None


__all__ = ["FusedMultigridOptimizer", "fused_backend"]
