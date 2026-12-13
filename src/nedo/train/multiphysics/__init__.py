"""Multi-physics specialist and generalist training modules."""
from __future__ import annotations

from .adapters import (
    ABDFamilyAdapter,
    ClothFamilyAdapter,
    CoupledFamilyAdapter,
    ProcClothFamilyAdapter,
    RodFamilyAdapter,
    TetFamilyAdapter,
)
from .config import (
    ALL_FAMILIES,
    GeneralistConfig,
    dump_generalist_yaml,
    load_generalist_yaml,
    parse_generalist_config,
)
from .family import (
    FamilyAdapter,
    FamilyBuildContext,
    FamilySpec,
    FamilyStats,
    as_family_stats,
    build_family_adapter,
    register_family,
    registered_families,
)
from .optim import (
    ModelEMA,
    build_optimizers,
    cosine_lr,
    net_step_packed,
    parameter_groups,
    select_episode_indices,
)

__all__ = [
    "ABDFamilyAdapter",
    "ALL_FAMILIES",
    "ClothFamilyAdapter",
    "CoupledFamilyAdapter",
    "FamilyAdapter",
    "FamilyBuildContext",
    "FamilySpec",
    "FamilyStats",
    "GeneralistConfig",
    "ModelEMA",
    "ProcClothFamilyAdapter",
    "RodFamilyAdapter",
    "TetFamilyAdapter",
    "as_family_stats",
    "build_family_adapter",
    "build_optimizers",
    "cosine_lr",
    "dump_generalist_yaml",
    "load_generalist_yaml",
    "net_step_packed",
    "parameter_groups",
    "parse_generalist_config",
    "register_family",
    "registered_families",
    "select_episode_indices",
]
