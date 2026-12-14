"""Canonical configuration dataclasses for the unified NeDO NPCO v2 solver."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

LSMode = Literal["continuous_quad_cubic", "discrete_armijo", "first_accept_quad_backtrack"]
DATNormalMode = Literal["winning_plane", "clip_waste", "avg_contact"]
DATJacMode = Literal["scaled_tangent", "tangent", "exact_oblique", "iso_ste"]
SubspaceMode = Literal["anchored_4d", "num_2d"]
GraphDispatchMode = Literal["auto", "cond_if", "chunk_c3", "eager"]
HistorySubspaceMode = Literal["conservative", "safeguarded"]


@dataclass(frozen=True)
class StepPolicy:
    """Per-oracle stepping and safety-gate policy honored identically in training and evaluation."""

    step_scale: float = 1.0
    per_vertex_cap: float | None = None
    global_cap_override: float | None = None
    disable_global_cap: bool = False
    use_line_search: bool = True
    ls_mode_override: LSMode | None = None
    enable_tier1: bool = True
    energy_tol_rel: float = 1e-12


@dataclass(frozen=True)
class NPCOv2Config:
    """Unified NPCO v2 configuration guaranteeing identical train and eval forward behavior."""

    # Network architecture
    width: int = 64
    latent_dim: int = 16
    use_learned_vcycle: bool = True
    subspace_mode: SubspaceMode = "anchored_4d"
    # Explicit structural invariants (defaults preserve exact parity with bundled checkpoints)
    decouple_direction_scale: bool = False
    keep_latent_across_frames: bool = False

    # 0-HVP Surrogate-Anchored Secant Micro-Subspace (single unified trust weights: train == eval)
    secant_mem: int = 6
    w_d: float = 0.35
    w_c: float = 0.15
    subspace_reg_eps: float = 1e-6
    # Degree-1 homogeneous per-vertex soft norm bound anchored to p_vcycle (train == eval).
    # Prevents global-RMS gradient scaling (s_g) from emitting outlier spikes on low-stiffness
    # vertices under extreme stiffness contrast (inverted tets, stitched multi-layer garments).
    proposal_vcycle_clip: float = 3.0
    # Contact/stitch/attachment residual separation ratio in SA-AMG surrogate (`k_cap = mult * k_rest_tr`).
    amg_contact_mult: float = 50.0

    # Configurable AMG caching & optional CUDA-graph capture (defaults give exact per-iter behavior)
    amg_refresh_interval: int = 1
    amg_frame_refresh: int = 1
    use_core_cuda_graph: bool = False

    # Safety Gate: DAT + Continuous 1D Line Search + Fixed-Lag Friction
    ls_mode: LSMode = "continuous_quad_cubic"
    fixed_lag_friction: bool = True
    dat_normal_mode: DATNormalMode = "winning_plane"
    dat_jac_mode: DATJacMode = "scaled_tangent"
    armijo_c1: float = 1e-4
    alpha_min: float = 1e-4
    max_ls_evals: int = 8
    step_cap_smooth: float = 0.12
    step_cap_contact: float = 0.04

    # On-Demand Tier-1 Escalator (reuses already-built 6-DOF AMG solver; 0 extra AMG builds)
    tier1_n_cg: int = 3
    max_escalations: int = 3
    stall_patience: int = 2
    stall_prog_tol: float = 1e-3
    # Residual-floor guard: never trigger stall escalation on already-converged (e.g. 0.00e+0) frames
    stall_grad_rel_floor: float = 1e-6
    stall_grad_abs_floor: float = 1e-12
    tier1_init_step: float = 0.65
    # Spectral & curvature-mismatch guards (pure local invariants, zero scene IDs)
    extreme_cond_thresh: float = 1e7
    tier1_ls_shrink_thresh: float = 0.25

    # Unified W=1 Decoupled Backward (avoids W=4 IPC barrier Hessian blow-up)
    bptt_window: int = 1
    lam_prop: float = 0.35
    lam_feas: float = 0.15
    precond_alpha: float = 0.5
    metric_reg_rel: float = 1e-6
    metric_eps: float = 1e-12

    # Fused Warp/Triton kernels & CUDA 12.6 conditional-graph dispatch
    use_fused_kernels: bool = True
    graph_dispatch_mode: GraphDispatchMode = "auto"

    # Opt-in exact batched Warp FP64 subspace HVP & causal cross-frame history subspace (PI-4)
    use_exact_subspace_hvp: bool = False
    use_history_subspace: bool = False
    history_subspace_window: int = 8
    history_subspace_max_rank: int = 4
    history_subspace_mode: HistorySubspaceMode = "safeguarded"


@dataclass(frozen=True)
class SolverBudget:
    """Per-frame iteration and escalation budget."""

    K: int = 15
    max_escalations: int | None = None
    wall_budget_ms: float | None = None
    target_eps: float | None = None
    e_init_ref: float | None = None
    e_star_ref: float | None = None


__all__ = [
    "DATJacMode",
    "DATNormalMode",
    "GraphDispatchMode",
    "HistorySubspaceMode",
    "LSMode",
    "NPCOv2Config",
    "SolverBudget",
    "StepPolicy",
    "SubspaceMode",
]
