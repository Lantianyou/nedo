"""Procedural 3D tetrahedral meshes, heterogeneous material fields, and curriculum sampler."""
from __future__ import annotations

from .curriculum import (
    ProceduralTetSample,
    TetCurriculumSampler,
    build_crucible_tet_benchmarks,
    generate_tet_sample,
)
from .geometry import (
    DEFAULT_DT_CHOICES,
    GEOMETRY_KINDS,
    LOADING_REGIMES,
    MATERIAL_PATTERNS,
    MeshGeometry,
    cuboid_beam,
    deformed_ellipsoid_or_sphere,
    hollow_shell_box,
    irregular_sliver_mesh,
    l_bracket,
    lame_parameters,
    orient_tets,
    tet_volumes,
    validate_mesh,
)
from .materials import LoadingState, MaterialField, apply_loading_regime, material_field

__all__ = [
    "DEFAULT_DT_CHOICES", "GEOMETRY_KINDS", "LOADING_REGIMES", "MATERIAL_PATTERNS",
    "LoadingState", "MaterialField", "MeshGeometry", "ProceduralTetSample", "TetCurriculumSampler",
    "apply_loading_regime", "build_crucible_tet_benchmarks", "cuboid_beam",
    "deformed_ellipsoid_or_sphere", "generate_tet_sample", "hollow_shell_box", "irregular_sliver_mesh",
    "l_bracket", "lame_parameters", "material_field", "orient_tets", "tet_volumes", "validate_mesh",
]
