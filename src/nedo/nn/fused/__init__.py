"""Fused Triton inference backend for multigrid neural optimizers."""
from __future__ import annotations

import logging
import os

from .v2 import FusedMultigridV2Engine as FusedMultigridOptimizer
from .v2 import unsupported_reasons_v2

_log = logging.getLogger(__name__)
_WARNED: set[tuple[str, ...]] = set()
STRICT_ENV = "NEDO_STRICT_FUSED"


def fused_unsupported_reasons(network, graph=None) -> list[str]:
    """Why ``network`` (on ``graph``) cannot use the fused engine; empty when it can."""
    return unsupported_reasons_v2(network, graph)


def fused_backend(network, graph=None):
    """Select the fused Triton backend for ``network`` and ``graph``, if supported.

    A multigrid network that falls back to the eager path is reported once per distinct reason set (logging
    ``WARNING`` on ``nedo.nn.fused``).  Set ``NEDO_STRICT_FUSED=1`` to turn the fallback into an error, e.g. in
    benchmarks where an eager fallback would silently change the measured latency.
    """
    reasons = unsupported_reasons_v2(network, graph)
    if not reasons:
        return FusedMultigridOptimizer
    if getattr(network, "multigrid", False):
        if os.environ.get(STRICT_ENV) == "1":
            raise RuntimeError(f"fused engine unsupported ({STRICT_ENV}=1): {'; '.join(reasons)}")
        key = tuple(reasons)
        if key not in _WARNED:
            _WARNED.add(key)
            _log.warning("fused engine unavailable, using eager PyTorch path: %s", "; ".join(reasons))
    return None


__all__ = ["FusedMultigridOptimizer", "fused_backend", "fused_unsupported_reasons"]
