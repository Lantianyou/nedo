"""Declarative metadata for neural-optimizer switches ("knobs").

Every field of :class:`nedo.config.NetworkConfig` is declared once, with a :class:`Knob` attached through
``typing.Annotated``.  The metadata drives validation, checkpoint migration, backend capability reports and the
flag-hygiene tests, so a new switch cannot be added without stating what it is, what it depends on and which
execution paths implement it.

Kinds
-----
``arch``
    Owns parameters or changes tensor shapes.  Fixed by the checkpoint; never overridable at load time.
``behavior``
    Owns no parameters but the network was trained with it (output parametrisation, coarse iterations).
    Changing it on a trained checkpoint is an off-distribution experiment, so it is not overridable either.
``graph``
    Coarse-graph construction (preprocessing, no parameters).  Trained-with, not overridable.
``solver``
    Inference-time algorithm wrapped around the network (Krylov / SA-AMG).  No parameters.  May be overridden at
    load time (``load_optimizer(..., solver_overrides=...)``).  Training applies these outside
    ``forward_packed`` through the per-family co-training paths.

Stability
---------
``stable``        part of a released architecture preset.
``experimental``  only reachable through explicit overrides; the number of experimental knobs is capped by a test.
``frozen``        kept only so that legacy checkpoints load; any non-default value is rejected.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

KnobKind = Literal["arch", "behavior", "graph", "solver"]
KnobStability = Literal["stable", "experimental", "frozen"]
PackedSupport = Literal["native", "external", "n/a"]


@dataclass(frozen=True, slots=True)
class Requirement:
    """``knob`` (when active) requires ``field`` to be active.  ``hard=False`` only warns (the knob is inert)."""

    field: str
    hard: bool = True


@dataclass(frozen=True, slots=True)
class Knob:
    kind: KnobKind
    doc: str
    requires: tuple[Requirement, ...] = ()
    multigrid_only: bool = True
    fused: bool = True
    """Implemented by the fused Triton/CUDA-Graph inference engine (``FusedMultigridV2Engine``)."""
    packed: PackedSupport = "native"
    """How the training forward (``MultigridOptimizer.forward_packed``) handles the knob."""
    stability: KnobStability = "stable"


def is_active(value: Any) -> bool:
    """A knob is *active* when its value enables something: non-zero, non-empty, not ``"none"``."""
    if value is None or value is False:
        return False
    if isinstance(value, str):
        return value not in ("", "none", "fixed")
    if isinstance(value, (int, float)):
        return value != 0
    return bool(value)


def knob_of(field_info: Any) -> Knob | None:
    for meta in getattr(field_info, "metadata", ()) or ():
        if isinstance(meta, Knob):
            return meta
    return None


def pydantic_fields(config_cls: type) -> dict[str, Any]:
    """Return the runtime ``__pydantic_fields__`` mapping of a pydantic dataclass."""
    fields = getattr(config_cls, "__pydantic_fields__", None)
    if fields is None:
        raise TypeError(f"{config_cls!r} is not a pydantic dataclass")
    return fields


def knobs(config_cls: type) -> dict[str, Knob]:
    """Return ``{field_name: Knob}`` for a pydantic dataclass whose fields carry ``Knob`` metadata."""
    out: dict[str, Knob] = {}
    for name, info in pydantic_fields(config_cls).items():
        knob = knob_of(info)
        if knob is None:
            raise TypeError(f"{config_cls.__name__}.{name} has no Knob metadata")
        out[name] = knob
    return out


__all__ = [
    "Knob",
    "KnobKind",
    "KnobStability",
    "PackedSupport",
    "Requirement",
    "is_active",
    "knob_of",
    "knobs",
    "pydantic_fields",
]
