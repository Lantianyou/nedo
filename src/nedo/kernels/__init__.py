"""Canonical GPU Warp/Triton kernels, dispatch facades, and CUDA graph executors for NeDO.

Submodules are loaded lazily via :func:`__getattr__` so importing :mod:`nedo.kernels.surface_ipc`
(used by :mod:`nedo.physics.abd.surface_ipc`) never initializes Triton/unrelated Warp modules or
pulls :mod:`nedo.numerics` into the locked exam import closure.
"""
from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # cuda_graph
    "CaptureReport": (".cuda_graph", "CaptureReport"),
    "CapturedCoreGraph": (".cuda_graph", "CapturedCoreGraph"),
    "GraphDispatchMode": (".cuda_graph", "GraphDispatchMode"),
    "TieredGraphDispatcher": (".cuda_graph", "TieredGraphDispatcher"),
    "supports_cuda_conditional_graph": (".cuda_graph", "supports_cuda_conditional_graph"),
    # dispatch
    "EscalationPredicateState": (".dispatch", "EscalationPredicateState"),
    "LocalMetricWorkspace": (".dispatch", "LocalMetricWorkspace"),
    "Secant4DFusedWorkspace": (".dispatch", "Secant4DFusedWorkspace"),
    "build_local_metric_f64_fused": (".dispatch", "build_local_metric_f64_fused"),
    "extract_winning_body_normals_fused": (".dispatch", "extract_winning_body_normals_fused"),
    "has_fused_npco_kernels": (".dispatch", "has_fused_npco_kernels"),
    "has_fused_vnext_kernels": (".dispatch", "has_fused_vnext_kernels"),
    "solve_subspace_4d_fused": (".dispatch", "solve_subspace_4d_fused"),
    "update_escalation_predicate_gpu": (".dispatch", "update_escalation_predicate_gpu"),
    # npco_kernels
    "ensure_warp_init": (".npco_kernels", "ensure_warp_init"),
    "launch_secant_4d_reduce_triton": (".npco_kernels", "launch_secant_4d_reduce_triton"),
    "launch_wp": (".npco_kernels", "launch_wp"),
    "solve_tier1_pcg_zero_cusolver": (".npco_kernels", "solve_tier1_pcg_zero_cusolver"),
    "vnext_escalation_predicate_kernel": (".npco_kernels", "vnext_escalation_predicate_kernel"),
    "vnext_local_metric_f64_kernel": (".npco_kernels", "vnext_local_metric_f64_kernel"),
    "vnext_secant_4d_anchored_solve_kernel": (".npco_kernels", "vnext_secant_4d_anchored_solve_kernel"),
    "vnext_secant_4d_combine_kernel": (".npco_kernels", "vnext_secant_4d_combine_kernel"),
    "vnext_secant_4d_reduce_triton": (".npco_kernels", "vnext_secant_4d_reduce_triton"),
    "vnext_winning_body_plane_kernel": (".npco_kernels", "vnext_winning_body_plane_kernel"),
    # dynamic_contact
    "HOIFusedPhysicsEngine": (".dynamic_contact", "HOIFusedPhysicsEngine"),
    "dc_build_sheared_abd_h12_warp": (".dynamic_contact", "dc_build_sheared_abd_h12_warp"),
    "dc_cholesky_batch_warp": (".dynamic_contact", "dc_cholesky_batch_warp"),
    "dc_eigh3x3_warp": (".dynamic_contact", "dc_eigh3x3_warp"),
    "dc_spd_project_12x12_warp": (".dynamic_contact", "dc_spd_project_12x12_warp"),
    "dc_spd_project_dense_fast": (".dynamic_contact", "dc_spd_project_dense_fast"),
    "dc_spd_project_dense_warp": (".dynamic_contact", "dc_spd_project_dense_warp"),
    "spd_project_9x9_batched_wp": (".dynamic_contact", "spd_project_9x9_batched_wp"),
    # exact_hvp
    "ExactHVPDynamicContacts": (".exact_hvp", "ExactHVPDynamicContacts"),
    "ExactHVPStaticData": (".exact_hvp", "ExactHVPStaticData"),
    "apply_warp_exact_hvp_batched": (".exact_hvp", "apply_warp_exact_hvp_batched"),
    "build_exact_hvp_static": (".exact_hvp", "build_exact_hvp_static"),
    "pack_cloth_dynamic_contacts": (".exact_hvp", "pack_cloth_dynamic_contacts"),
    # surface_ipc
    "SurfaceIPCWarpWorkspace": (".surface_ipc", "SurfaceIPCWarpWorkspace"),
}

__all__ = sorted(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    spec = _LAZY_EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = spec
    mod = importlib.import_module(mod_name, __name__)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
