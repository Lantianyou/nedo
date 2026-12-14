"""Canonical small-matrix, geometry, metric, coarsening, and dynamic-contact SA-AMG numerics shared across NeDO.

Torch kernels and numerical solvers live in :mod:`nedo.numerics.sym3`, :mod:`nedo.numerics.barrier`,
:mod:`nedo.numerics.geometry`, :mod:`nedo.numerics.metric`, :mod:`nedo.numerics.coarsening`,
:mod:`nedo.numerics.sa_amg`, :mod:`nedo.numerics.dynamic_contact_amg`, and :mod:`nedo.numerics.vcycle`.
Warp ``@wp.func`` versions live in :mod:`nedo.numerics.warp_sym3` and :mod:`nedo.numerics.warp_barrier`
(import those explicitly so this package stays importable without initialising Warp).
"""

from .barrier import ipc_barrier_derivatives
from .coarsening import COARSEN_PASSES, MeshGraph, MultigridMeshGraph, build_graph
from .dynamic_contact_amg import (
    DynamicContactPack,
    DynamicContactSAAMGSolver,
    build_dynamic_contact_surrogate,
    empty_contact_pack,
    extract_abd_joint_contact_pack,
    extract_cloth_ipc_contact_pack,
    extract_joint_body_cloth_contact_pack,
    extract_problem_contact_pack,
    extract_surface_ipc_contact_pack,
    merge_contact_packs,
)
from .geometry import segment_closest_params_f64, triangle_closest_bary_f64
from .metric import (
    LocalMetric64,
    apply_3x3_f64,
    build_local_metric_f64,
    free_rms_f64,
    precond_grad_for_mode,
    precond_grad_scalar,
    precond_grad_sym3x3,
    solve_sym3x3_blocks,
    unpack_sym3x3_f64,
)
from .sa_amg import (
    ExactCliqueTopology,
    SAAMGSceneState,
    SAAMGSolver,
    SAAMGStateCache,
    apply_rod_biharmonic_surrogate,
    build_exact_coupled_surrogate,
)
from .sym3 import (
    eigh3x3_jacobi,
    eigh_sym_jacobi,
    pack_sym3x3,
    solve_sym3x3,
    solve_sym3x3_fallback,
    unpack_sym3x3,
)
from .vcycle import (
    HonestAMGBundle,
    apply_learned_spd_vcycle,
    block_smooth_differentiable,
    build_honest_amg_bundle,
    populate_iterative_2level_fields,
    solve_pcg_batched,
    solve_tier1_pcg,
)

__all__ = [
    "COARSEN_PASSES",
    "DynamicContactPack",
    "DynamicContactSAAMGSolver",
    "ExactCliqueTopology",
    "HonestAMGBundle",
    "LocalMetric64",
    "MeshGraph",
    "MultigridMeshGraph",
    "SAAMGSceneState",
    "SAAMGSolver",
    "SAAMGStateCache",
    "apply_3x3_f64",
    "apply_learned_spd_vcycle",
    "apply_rod_biharmonic_surrogate",
    "block_smooth_differentiable",
    "build_dynamic_contact_surrogate",
    "build_exact_coupled_surrogate",
    "build_graph",
    "build_honest_amg_bundle",
    "build_local_metric_f64",
    "eigh3x3_jacobi",
    "eigh_sym_jacobi",
    "empty_contact_pack",
    "extract_abd_joint_contact_pack",
    "extract_cloth_ipc_contact_pack",
    "extract_joint_body_cloth_contact_pack",
    "extract_problem_contact_pack",
    "extract_surface_ipc_contact_pack",
    "free_rms_f64",
    "ipc_barrier_derivatives",
    "merge_contact_packs",
    "pack_sym3x3",
    "populate_iterative_2level_fields",
    "precond_grad_for_mode",
    "precond_grad_scalar",
    "precond_grad_sym3x3",
    "segment_closest_params_f64",
    "solve_pcg_batched",
    "solve_sym3x3",
    "solve_sym3x3_blocks",
    "solve_sym3x3_fallback",
    "solve_tier1_pcg",
    "triangle_closest_bary_f64",
    "unpack_sym3x3",
    "unpack_sym3x3_f64",
]
