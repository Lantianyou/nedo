"""Family adapter interface and typed per-step training statistics."""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, fields
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    import torch

__all__ = [
    "FamilyAdapter",
    "FamilyStats",
    "as_family_stats",
]

StatValue = float | int | bool | str


@dataclass
class FamilyStats(Mapping[str, Any]):
    """Scalar statistics returned by ``FamilyAdapter.forward_loss`` for one training step.

    The named fields are the keys the generalist trainer and :class:`~.health.FamilySignal`
    consume. Optional fields left at ``None`` are *absent*: they are skipped by
    :meth:`to_log_dict` and by the read-only mapping view, which keeps legacy
    ``stats["valid_frac"]`` / ``"clip_frac" in stats`` access patterns working unchanged.
    Family-specific diagnostics go into ``extra``.
    """

    rho_K: float
    monotone_rate: float
    resets: int
    loss: float
    valid_frac: float | None = None
    # Contact / DAT families (cloth, contact_manip, hoi_manip).
    clip_frac: float | None = None
    dat_refreshes: float | None = None
    body_pen_verts: float | None = None
    disp_err_mm: float | None = None
    # SA-AMG residual co-training accounting (proc_cloth, coupled).
    residual_calls: int | None = None
    residual_eligible: int | None = None
    residual_active: int | None = None
    residual_bypassed: int | None = None
    zero_residual_jacobian: bool | None = None
    # Set by the trainer when the backward pass is skipped for a provably zero Jacobian.
    backward_bypassed: int | None = None
    extra: dict[str, StatValue] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> FamilyStats:
        """Adapt a legacy ``dict`` of stats: known keys fill fields, everything else lands in ``extra``."""
        known = _FIELD_NAMES & data.keys()
        kwargs = {k: data[k] for k in known}
        for req, default in (("rho_K", 0.0), ("monotone_rate", 0.0), ("resets", 0), ("loss", 0.0)):
            kwargs.setdefault(req, default)
        extra = {k: v for k, v in data.items() if k not in _FIELD_NAMES}
        return cls(**kwargs, extra=extra)

    def to_log_dict(self) -> dict[str, StatValue]:
        out: dict[str, StatValue] = {}
        for name in _FIELD_ORDER:
            val = getattr(self, name)
            if val is not None:
                out[name] = val
        out.update(self.extra)
        return out

    def with_residual_activity(self, report: Mapping[str, int]) -> FamilyStats:
        for key in ("residual_calls", "residual_eligible", "residual_active", "residual_bypassed"):
            setattr(self, key, int(report[key]))
        return self

    # -- Mapping view (legacy dict-style access) ---------------------------------------------
    def __getitem__(self, key: str) -> Any:
        if key in _FIELD_NAMES:
            val = getattr(self, key)
            if val is not None:
                return val
        elif key in self.extra:
            return self.extra[key]
        raise KeyError(key)

    def __setitem__(self, key: str, value: Any) -> None:
        if key in _FIELD_NAMES:
            setattr(self, key, value)
        else:
            self.extra[key] = value

    def __iter__(self) -> Iterator[str]:
        return iter(self.to_log_dict())

    def __len__(self) -> int:
        return len(self.to_log_dict())


_FIELD_ORDER: tuple[str, ...] = tuple(f.name for f in fields(FamilyStats) if f.name != "extra")
_FIELD_NAMES: frozenset[str] = frozenset(_FIELD_ORDER)


def as_family_stats(stats: FamilyStats | Mapping[str, Any]) -> FamilyStats:
    """Single adaptation point for adapters that still return a plain ``dict``."""
    return stats if isinstance(stats, FamilyStats) else FamilyStats.from_mapping(stats)


@runtime_checkable
class FamilyAdapter(Protocol):
    """A physics family's episode pool and differentiable unrolled-loss producer."""

    name: str

    def forward_loss(self, step: int) -> tuple[torch.Tensor | None, FamilyStats]:
        """Advance one batch of episodes; return ``(loss or None if no episode is valid, stats)``."""
        ...
