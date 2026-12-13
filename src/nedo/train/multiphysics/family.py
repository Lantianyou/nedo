"""Family adapter interface, typed per-step statistics, and the physics-family registry.

Every physics family the generalist trains on is described by one :class:`FamilySpec` in the
registry: its name, its default batch/pool/weight, and a factory that builds the
:class:`FamilyAdapter` from a :class:`FamilyBuildContext`. The registration order is the
canonical family order: it defines ``ALL_FAMILIES`` and therefore each family's RNG seed
offset (``seed + 97 * index``), so new families must be appended, never inserted.

Factories import their adapter classes lazily so that importing the config layer (``config.py``,
cluster scripts, sweeps) never pulls in Warp/Triton.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    import torch

    from .config import GeneralistConfig

__all__ = [
    "FamilyAdapter",
    "FamilyBuildContext",
    "FamilySpec",
    "FamilyStats",
    "as_family_stats",
    "build_family_adapter",
    "family_spec",
    "family_specs",
    "register_family",
    "registered_families",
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


@dataclass(frozen=True)
class FamilyBuildContext:
    """Everything a family factory needs; per-family resolved values are computed by the trainer."""

    network: Any
    device: torch.device
    cfg: GeneralistConfig
    pool_size: int
    batch_size: int
    grad_norm_mode: str
    seed: int
    data_root: Path
    iteration_budgets: tuple[int, ...]

    def common_kwargs(self) -> dict[str, Any]:
        """Constructor kwargs shared by every family adapter."""
        cfg = self.cfg
        return {
            "pool_size": self.pool_size,
            "batch_size": self.batch_size,
            "unroll_steps": cfg.unroll_steps,
            "grad_norm_mode": self.grad_norm_mode,
            "grad_asinh_scale": cfg.grad_asinh_scale,
            "seed": self.seed,
            "iteration_budgets": self.iteration_budgets,
            "max_verts": cfg.max_verts_per_family,
            "sync_k_steps": cfg.sync_k_steps and (cfg.family_schedule != "ddp_shard"),
        }


AdapterFactory = Callable[[FamilyBuildContext], FamilyAdapter]


@dataclass(frozen=True)
class FamilySpec:
    name: str
    factory: AdapterFactory
    default_batch: int
    default_pool: int
    default_weight: float = 1.0


_REGISTRY: dict[str, FamilySpec] = {}


def register_family(
    name: str,
    adapter_factory: AdapterFactory,
    *,
    default_batch: int,
    default_pool: int,
    default_weight: float = 1.0,
    replace: bool = False,
) -> FamilySpec:
    """Register (or with ``replace=True`` override) a physics family. Appends to the canonical order."""
    if name in _REGISTRY and not replace:
        raise ValueError(f"family {name!r} is already registered")
    spec = FamilySpec(name, adapter_factory, int(default_batch), int(default_pool), float(default_weight))
    _REGISTRY[name] = spec
    return spec


def family_spec(name: str) -> FamilySpec:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise ValueError(f"Unknown family {name!r}, expected one of {registered_families()}") from None


def family_specs() -> tuple[FamilySpec, ...]:
    return tuple(_REGISTRY.values())


def registered_families() -> tuple[str, ...]:
    return tuple(_REGISTRY)


def build_family_adapter(name: str, ctx: FamilyBuildContext) -> FamilyAdapter:
    return family_spec(name).factory(ctx)


# ---------------------------------------------------------------------------
# Built-in families (registration order == historical ALL_FAMILIES order)
# ---------------------------------------------------------------------------


def _build_cloth(ctx: FamilyBuildContext) -> FamilyAdapter:
    from .adapters import ClothFamilyAdapter

    return ClothFamilyAdapter(
        ctx.network, ctx.device, **ctx.common_kwargs(), data_root=ctx.data_root, **ctx.cfg.cloth.adapter_kwargs(),
    )


def _build_proc_cloth(ctx: FamilyBuildContext) -> FamilyAdapter:
    from .adapters import ProcClothFamilyAdapter

    cfg = ctx.cfg
    return ProcClothFamilyAdapter(
        ctx.network, ctx.device, **ctx.common_kwargs(), **cfg.proc_cloth.adapter_kwargs(),
        sa_amg_cotrain=cfg.sa_amg_cotrain, sa_amg_nn_residual=cfg.to_network_config().sa_amg_nn_residual,
    )


def _build_tet(ctx: FamilyBuildContext) -> FamilyAdapter:
    from .adapters import TetFamilyAdapter

    return TetFamilyAdapter(ctx.network, ctx.device, **ctx.common_kwargs(), **ctx.cfg.tet.adapter_kwargs())


def _build_rod(ctx: FamilyBuildContext) -> FamilyAdapter:
    from .adapters import RodFamilyAdapter

    return RodFamilyAdapter(ctx.network, ctx.device, **ctx.common_kwargs())


def _build_abd(ctx: FamilyBuildContext) -> FamilyAdapter:
    from .adapters import ABDFamilyAdapter

    return ABDFamilyAdapter(ctx.network, ctx.device, **ctx.common_kwargs())


def _build_coupled(ctx: FamilyBuildContext) -> FamilyAdapter:
    # NOTE: the generalist has never forwarded sa_amg_cotrain/sa_amg_nn_residual to the coupled
    # adapter (they stay at the adapter defaults); kept as-is to preserve behaviour.
    from .coupled import CoupledFamilyAdapter

    return CoupledFamilyAdapter(ctx.network, ctx.device, **ctx.common_kwargs(), **ctx.cfg.coupled.adapter_kwargs())


def _build_contact_manip(ctx: FamilyBuildContext) -> FamilyAdapter:
    from .contact_manip import ContactManipFamilyAdapter

    return ContactManipFamilyAdapter(
        ctx.network, ctx.device, **ctx.common_kwargs(), **ctx.cfg.contact_manip.adapter_kwargs(),
    )


def _build_hoi_manip(ctx: FamilyBuildContext) -> FamilyAdapter:
    from .hoi_manip import HOIManipFamilyAdapter

    return HOIManipFamilyAdapter(
        ctx.network,
        ctx.device,
        **ctx.common_kwargs(),
        joint_pack_refresh=ctx.cfg.hoi_joint_pack_refresh,
        **ctx.cfg.hoi_manip.adapter_kwargs(),
    )


register_family("cloth", _build_cloth, default_batch=4, default_pool=16)
register_family("proc_cloth", _build_proc_cloth, default_batch=4, default_pool=16)
register_family("tet", _build_tet, default_batch=4, default_pool=24)
register_family("rod", _build_rod, default_batch=2, default_pool=16)
register_family("abd", _build_abd, default_batch=2, default_pool=16)
register_family("coupled", _build_coupled, default_batch=2, default_pool=10)
register_family("contact_manip", _build_contact_manip, default_batch=8, default_pool=32)
register_family("hoi_manip", _build_hoi_manip, default_batch=4, default_pool=16)
