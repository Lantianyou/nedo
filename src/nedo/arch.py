"""Named, frozen architecture presets and legacy network-config migration.

Rules (enforced by ``tests/test_arch_presets.py``):

* A preset is immutable once merged.  Its canonical config is pinned by a golden hash; to change an architecture,
  add a new preset name.  Old checkpoints and YAML files therefore keep their meaning forever.
* New switches start as ``experimental`` knobs (see :mod:`nedo.knobs`), reachable only through explicit overrides.
  When an experiment is promoted, it becomes part of a new preset and the knob turns ``stable``.

Evidence for the preset set (December 2026): every one of the 36 recorded cluster training runs used exactly the
``frontier_v3`` network (only the continuous ``sa_amg_nn_residual`` varied), and all shipped checkpoints use
``upstream_flat``, ``multigrid_v1`` or ``foundation_v2``.
"""
from __future__ import annotations

import hashlib
import json
import warnings
from collections.abc import Mapping
from typing import Any

from .config import NetworkConfig
from .knobs import knobs, pydantic_fields

_FOUNDATION_V2: dict[str, Any] = {
    "multigrid": True,
    "width": 128,
    "depth": 1,
    "coarse_depth": 4,
    "coarse_levels": 2,
    "latent_dim": 16,
    "hessian_features": "diag3x3",
    "coarsen_mode": "stiffness_amg",
    "offset_min": -9.0,
    "offset_max": 2.0,
    "coarse_skip": True,
}

ARCH_PRESETS: dict[str, dict[str, Any]] = {
    # Upstream NeDO flat GNN (checkpoints/2026-12-05.pt, 2026-12-08.pt, 2026-12-09-dat-ipc.pt).
    "upstream_flat": {},
    # First multigrid network (checkpoints/2026-12-09-multigrid.pt).
    "multigrid_v1": {"multigrid": True},
    # Foundation V2 as shipped (checkpoints/2026-12-10-foundation-v2-w128*.pt; the w192 file is this + width=192).
    "foundation_v2": {**_FOUNDATION_V2, "max_log_scale": None},
    # Frontier network used by every recorded unified/autoresearch run (PROB-00x, track2, hoi_manip).
    "frontier_v3": {
        **_FOUNDATION_V2,
        "coarse_depth": 6,
        "coarsen_mode": "stiffness_twin_amg",
        "interface_features": True,
        "spectral_film": True,
        "secant_momentum": True,
        "hessian_frame": True,
        "stiff_msg": True,
        "rodrigues_coarse": True,
        "conserve_momentum": True,
        "geom_features": True,
        "zero_dir_bias": True,
        "krylov_dim": 28,
        "krylov_pre_residual": True,
        "krylov_res_encoder": True,
        "sa_amg_nn_residual": 0.55,
    },
}


def preset_names() -> tuple[str, ...]:
    return tuple(ARCH_PRESETS)


def network_from_preset(name: str, **overrides: Any) -> NetworkConfig:
    """Build a validated ``NetworkConfig`` from a named preset plus explicit overrides."""
    try:
        base = ARCH_PRESETS[name]
    except KeyError:
        raise ValueError(f"Unknown architecture preset {name!r}; expected one of {preset_names()}") from None
    return NetworkConfig(**{**base, **overrides})


def preset_hash(name: str) -> str:
    """Stable hash of a preset's canonical config (pinned by tests; presets are immutable)."""
    from .knobs import is_active

    table = knobs(NetworkConfig)
    canon = {
        k: v
        for k, v in network_from_preset(name).canonical().items()
        if table[k].stability != "experimental" or is_active(v)
    }
    return hashlib.sha256(json.dumps(canon, sort_keys=True).encode()).hexdigest()[:16]


def match_preset(cfg: NetworkConfig) -> str | None:
    """Return the preset whose canonical config equals ``cfg`` (ignoring solver knobs), else ``None``."""
    kinds = knobs(NetworkConfig)
    want = {k: v for k, v in cfg.canonical().items() if kinds[k].kind != "solver"}
    for name in ARCH_PRESETS:
        have = {k: v for k, v in network_from_preset(name).canonical().items() if kinds[k].kind != "solver"}
        if have == want:
            return name
    return None


# --------------------------------------------------------------------------------------------------------------------
# Solver overrides
# --------------------------------------------------------------------------------------------------------------------

def with_solver_overrides(cfg: NetworkConfig, **overrides: Any) -> NetworkConfig:
    """Override inference-time ``solver`` knobs of a trained config, cascading dependent solver knobs.

    Disabling a solver knob resets the solver knobs that require it (e.g. ``krylov_dim=0`` also turns off
    ``krylov_pre_residual``, ``sa_amg_precond`` and ``sa_amg_nn_residual``).  Non-solver knobs are rejected because
    they are fixed by training.
    """
    kinds = knobs(NetworkConfig)
    bad = sorted(k for k in overrides if k not in kinds or kinds[k].kind != "solver")
    if bad:
        raise ValueError(f"Only solver knobs can be overridden on a trained network, got {bad}")
    values = cfg.canonical()
    values.update(overrides)
    defaults = {n: f.default for n, f in pydantic_fields(NetworkConfig).items()}
    changed = True
    while changed:  # cascade until fixed point
        changed = False
        for name, knob in kinds.items():
            if knob.kind != "solver" or name in overrides or values[name] == defaults[name]:
                continue
            for req in knob.requires:
                if req.hard and not _active_in(values, req.field):
                    off = False if name == "sa_amg_precond" else defaults[name]
                    if values[name] != off:
                        values[name] = off
                        changed = True
                    break
    return NetworkConfig(**values)


def _active_in(values: Mapping[str, Any], name: str) -> bool:
    from .knobs import is_active

    value = values[name]
    if name == "sa_amg_precond" and value is None:
        return bool(values["krylov_dim"])
    return is_active(value)


# --------------------------------------------------------------------------------------------------------------------
# Legacy migration
# --------------------------------------------------------------------------------------------------------------------

#: Defaults in effect for checkpoints written before schema 4 (frozen copy: never edit).  Schema <= 3 checkpoints
#: stored a *partial* network dict (``inference_weights`` dropped default-valued keys), so missing keys must be read
#: with the defaults of their era, not with whatever ``NetworkConfig`` defaults are today.
LEGACY_V3_DEFAULTS: dict[str, Any] = {
    "width": 96, "depth": 1, "initial_scale": 1e-4, "multigrid": False, "coarse_depth": 2, "coarse_levels": 2,
    "post_smooth": True, "per_vertex_scale": True, "local_features": True, "latent_dim": 16, "max_log_scale": 0.0,
    "hessian_features": "none", "coarsen_mode": "fixed", "target_coarsen_ratio": 10.0, "amg_ratio_threshold": 10.0,
    "offset_min": -5.0, "offset_max": 1.0, "coarse_skip": False, "interface_features": False, "spectral_film": False,
    "secant_momentum": False, "hessian_frame": False, "stiff_msg": False, "rodrigues_coarse": False,
    "conserve_momentum": False, "geom_features": False, "zero_dir_bias": False, "krylov_dim": 0,
    "krylov_pre_residual": False, "krylov_res_encoder": False, "sa_amg_precond": None, "sa_amg_nn_residual": 0.0,
}

#: Keys that legacy checkpoints may carry but that no longer exist (name -> reason).  Empty today.
REMOVED_KEYS: dict[str, str] = {}

NETWORK_SCHEMA_VERSION = 4


def migrate_network_config(raw: Mapping[str, Any], schema_version: int | None) -> NetworkConfig:
    """Migrate a checkpoint's ``config['network']`` dict to a validated ``NetworkConfig``.

    * schema >= 4: the dict is complete and canonical; unknown keys are an error.
    * schema <= 3 (or missing): missing keys take :data:`LEGACY_V3_DEFAULTS`; for flat (non-multigrid) networks,
      multigrid-only keys are ignored as the flat network never read them.  Combinations that were silently inert
      before (e.g. Krylov sub-options with ``krylov_dim=0``) are normalised to their inert default with a warning.
    """
    data = dict(raw)
    for key in list(data):
        if key in REMOVED_KEYS:
            warnings.warn(f"checkpoint network key {key!r} dropped: {REMOVED_KEYS[key]}", stacklevel=2)
            data.pop(key)
    unknown = sorted(set(data) - set(LEGACY_V3_DEFAULTS) - set(pydantic_fields(NetworkConfig)))
    if unknown:
        raise ValueError(f"Unknown network config key(s) {unknown} (schema_version={schema_version})")
    version = 0 if schema_version is None else int(schema_version)
    if version >= NETWORK_SCHEMA_VERSION:
        table = knobs(NetworkConfig)
        required = {n for n, k in table.items() if k.stability != "experimental"}
        missing = sorted(required - set(data))
        if missing:
            raise ValueError(f"schema {version} network config is missing {missing}")
        return NetworkConfig(**data)
    merged = {**LEGACY_V3_DEFAULTS, **data}
    if not merged["multigrid"]:
        kinds = knobs(NetworkConfig)
        for key in data:
            _validate_field(key, data[key])  # corrupt values are still an error, even if unused
        merged = {k: (v if not kinds[k].multigrid_only else LEGACY_V3_DEFAULTS[k]) for k, v in merged.items()}
    for inert in _legacy_inert_keys(merged):
        warnings.warn(f"legacy checkpoint: {inert}={merged[inert]!r} had no effect; normalised", stacklevel=2)
        merged[inert] = LEGACY_V3_DEFAULTS[inert]
    return NetworkConfig(**merged)


def _validate_field(name: str, value: Any) -> None:
    from typing import Annotated

    from pydantic import TypeAdapter

    info = pydantic_fields(NetworkConfig)[name]
    annotation = Annotated[(info.annotation, *info.metadata)] if info.metadata else info.annotation
    TypeAdapter(annotation).validate_python(value)


def _legacy_inert_keys(values: Mapping[str, Any]) -> list[str]:
    out: list[str] = []
    if not values["krylov_dim"]:
        out += [k for k in ("krylov_pre_residual", "sa_amg_nn_residual") if values[k] != LEGACY_V3_DEFAULTS[k]]
        if values["sa_amg_precond"]:
            out.append("sa_amg_precond")
    if not values["sa_amg_precond"] and values["sa_amg_precond"] is not None and values["sa_amg_nn_residual"]:
        out.append("sa_amg_nn_residual")
    return out


__all__ = [
    "ARCH_PRESETS",
    "LEGACY_V3_DEFAULTS",
    "NETWORK_SCHEMA_VERSION",
    "REMOVED_KEYS",
    "match_preset",
    "migrate_network_config",
    "network_from_preset",
    "preset_hash",
    "preset_names",
    "with_solver_overrides",
]
