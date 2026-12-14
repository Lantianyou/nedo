"""Canonical small-matrix, geometry, metric, coarsening, and dynamic-contact SA-AMG numerics shared across NeDO.

Torch kernels and numerical solvers live in :mod:`nedo.numerics.sym3`, :mod:`nedo.numerics.barrier`,
:mod:`nedo.numerics.geometry`, :mod:`nedo.numerics.metric`, :mod:`nedo.numerics.coarsening`,
:mod:`nedo.numerics.sa_amg`, :mod:`nedo.numerics.dynamic_contact_amg`, and :mod:`nedo.numerics.vcycle`.
Warp ``@wp.func`` versions live in :mod:`nedo.numerics.warp_sym3` and :mod:`nedo.numerics.warp_barrier`
(import those explicitly so this package stays importable without initialising Warp).

Exports are resolved lazily via PEP 562 ``__getattr__`` so importing a leaf module such as
:mod:`nedo.numerics.coarsening` never pulls unrelated AMG/kernel submodules into the locked exam closure.
"""
from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ipc_barrier_derivatives": (".barrier", "ipc_barrier_derivatives"),
    "COARSEN_PASSES": (".coarsening", "COARSEN_PASSES"),
    "MeshGraph": (".coarsening", "MeshGraph"),
    "MultigridMeshGraph": (".coarsening", "MultigridMeshGraph"),
    "build_graph": (".coarsening", "build_graph"),
    "DynamicContactPack": (".dynamic_contact_amg", "DynamicContactPack"),
    "DynamicContactSAAMGSolver": (".dynamic_contact_amg", "DynamicContactSAAMGSolver"),
    "build_dynamic_contact_surrogate": (".dynamic_contact_amg", "build_dynamic_contact_surrogate"),
    "empty_contact_pack": (".dynamic_contact_amg", "empty_contact_pack"),
    "extract_abd_joint_contact_pack": (".dynamic_contact_amg", "extract_abd_joint_contact_pack"),
    "extract_cloth_ipc_contact_pack": (".dynamic_contact_amg", "extract_cloth_ipc_contact_pack"),
    "extract_joint_body_cloth_contact_pack": (".dynamic_contact_amg", "extract_joint_body_cloth_contact_pack"),
    "extract_problem_contact_pack": (".dynamic_contact_amg", "extract_problem_contact_pack"),
    "extract_surface_ipc_contact_pack": (".dynamic_contact_amg", "extract_surface_ipc_contact_pack"),
    "merge_contact_packs": (".dynamic_contact_amg", "merge_contact_packs"),
    "segment_closest_params_f64": (".geometry", "segment_closest_params_f64"),
    "triangle_closest_bary_f64": (".geometry", "triangle_closest_bary_f64"),
    "LocalMetric64": (".metric", "LocalMetric64"),
    "apply_3x3_f64": (".metric", "apply_3x3_f64"),
    "build_local_metric_f64": (".metric", "build_local_metric_f64"),
    "free_rms_f64": (".metric", "free_rms_f64"),
    "precond_grad_for_mode": (".metric", "precond_grad_for_mode"),
    "precond_grad_scalar": (".metric", "precond_grad_scalar"),
    "precond_grad_sym3x3": (".metric", "precond_grad_sym3x3"),
    "solve_sym3x3_blocks": (".metric", "solve_sym3x3_blocks"),
    "unpack_sym3x3_f64": (".metric", "unpack_sym3x3_f64"),
    "ExactCliqueTopology": (".sa_amg", "ExactCliqueTopology"),
    "SAAMGSceneState": (".sa_amg", "SAAMGSceneState"),
    "SAAMGSolver": (".sa_amg", "SAAMGSolver"),
    "SAAMGStateCache": (".sa_amg", "SAAMGStateCache"),
    "apply_rod_biharmonic_surrogate": (".sa_amg", "apply_rod_biharmonic_surrogate"),
    "build_exact_coupled_surrogate": (".sa_amg", "build_exact_coupled_surrogate"),
    "eigh3x3_jacobi": (".sym3", "eigh3x3_jacobi"),
    "eigh_sym_jacobi": (".sym3", "eigh_sym_jacobi"),
    "pack_sym3x3": (".sym3", "pack_sym3x3"),
    "solve_sym3x3": (".sym3", "solve_sym3x3"),
    "solve_sym3x3_fallback": (".sym3", "solve_sym3x3_fallback"),
    "unpack_sym3x3": (".sym3", "unpack_sym3x3"),
    "HonestAMGBundle": (".vcycle", "HonestAMGBundle"),
    "apply_learned_spd_vcycle": (".vcycle", "apply_learned_spd_vcycle"),
    "block_smooth_differentiable": (".vcycle", "block_smooth_differentiable"),
    "build_honest_amg_bundle": (".vcycle", "build_honest_amg_bundle"),
    "populate_iterative_2level_fields": (".vcycle", "populate_iterative_2level_fields"),
    "solve_pcg_batched": (".vcycle", "solve_pcg_batched"),
    "solve_tier1_pcg": (".vcycle", "solve_tier1_pcg"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is not None:
        mod_name, attr_name = target
        mod = importlib.import_module(mod_name, __name__)
        return getattr(mod, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = sorted(_LAZY_EXPORTS)
