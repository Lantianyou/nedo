"""Procedural cloth meshes, stitched panels, material sweeps, and loading regimes."""
from __future__ import annotations

from .curriculum import (
    ClothCurriculumSampler,
    ClothModelBuilder,
    ProceduralClothSample,
    build_cloth_model,
    generate_cloth_sample,
)
from .geometry import (
    BENDING_RANGE,
    DEFAULT_DT_CHOICES,
    DENSITY_RANGE,
    GAP_RANGE,
    GEOMETRY_KINDS,
    LOADING_REGIMES,
    STITCH_STIFFNESS_RANGE,
    TRI_KA_RANGE,
    TRI_KE_RANGE,
    VERT_RANGE,
    ClothGeometry,
    boundary_mask,
    cylindrical_sleeve_or_skirt,
    face_areas,
    folded_pleat_sheet,
    multi_layer_stack,
    rectangular_sheet,
    stitched_panels,
    validate_cloth_mesh,
)
from .loading import ClothLoadingState, apply_loading_regime
from .stitches import (
    stitch_edges_to_nedo,
    stitch_energy,
    stitch_energy_grad_hess6,
    stitch_gradient,
    stitch_hess6,
)

__all__ = [
    "BENDING_RANGE", "ClothCurriculumSampler", "ClothGeometry", "ClothLoadingState", "ClothModelBuilder",
    "DEFAULT_DT_CHOICES", "DENSITY_RANGE", "GAP_RANGE", "GEOMETRY_KINDS", "LOADING_REGIMES",
    "ProceduralClothSample", "STITCH_STIFFNESS_RANGE", "TRI_KA_RANGE", "TRI_KE_RANGE", "VERT_RANGE",
    "apply_loading_regime", "boundary_mask", "build_cloth_model", "cylindrical_sleeve_or_skirt",
    "face_areas", "folded_pleat_sheet", "generate_cloth_sample", "multi_layer_stack",
    "rectangular_sheet", "stitch_edges_to_nedo", "stitch_energy", "stitch_energy_grad_hess6",
    "stitch_gradient", "stitch_hess6", "stitched_panels", "validate_cloth_mesh",
]
