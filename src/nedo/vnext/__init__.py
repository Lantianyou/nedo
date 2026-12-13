"""NeDO vNext (NPCO v2): Unified Train-Inference Learned Optimizer Architecture."""
from __future__ import annotations

from .config import DATJacMode, DATNormalMode, LSMode, NPCOv2Config, SolverBudget, SubspaceMode
from .metric import LocalMetric64, apply_3x3_f64, build_local_metric_f64, free_rms_f64, unpack_sym3x3_f64
from .network import LegacyV6NetworkAdapter, ModelEMA, NPCOv2Net, NPCOv2Proposal, ProposalNetwork, count_parameters
from .oracle import BenchProblemOracle, PhysicsOracle, extract_winning_dat_normals
from .safety import (
    LineSearchOutcome,
    LineSearchTrial,
    LossBreakdown,
    apply_dat_boundary,
    compute_npco_w1_loss,
    normalized_energy_loss,
    pick_dat_normals,
    pre_dat_waste_loss,
    run_line_search_1d,
)
from .solver import FrameSolveResult, NPCOv2BenchSolver, UnifiedSolver
from .state import FrameTelemetry, OptimizerState, OracleEval, PhysicsState, ProjectionResult, StepTrace
from .subspace import (
    SubspaceSolveOutput,
    SurrogateAnchoredSecantOp,
    solve_subspace_2d_num,
    solve_subspace_4d_anchored,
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
    "BenchProblemOracle",
    "DATJacMode",
    "DATNormalMode",
    "FrameSolveResult",
    "FrameTelemetry",
    "HonestAMGBundle",
    "LSMode",
    "LegacyV6NetworkAdapter",
    "LineSearchOutcome",
    "LineSearchTrial",
    "LocalMetric64",
    "LossBreakdown",
    "ModelEMA",
    "NPCOv2BenchSolver",
    "NPCOv2Config",
    "NPCOv2Net",
    "NPCOv2Proposal",
    "OptimizerState",
    "OracleEval",
    "PhysicsOracle",
    "PhysicsState",
    "ProjectionResult",
    "ProposalNetwork",
    "SolverBudget",
    "StepTrace",
    "SubspaceMode",
    "SubspaceSolveOutput",
    "SurrogateAnchoredSecantOp",
    "UnifiedSolver",
    "apply_3x3_f64",
    "apply_dat_boundary",
    "apply_learned_spd_vcycle",
    "block_smooth_differentiable",
    "build_honest_amg_bundle",
    "build_local_metric_f64",
    "compute_npco_w1_loss",
    "count_parameters",
    "extract_winning_dat_normals",
    "free_rms_f64",
    "normalized_energy_loss",
    "pick_dat_normals",
    "populate_iterative_2level_fields",
    "pre_dat_waste_loss",
    "run_line_search_1d",
    "solve_pcg_batched",
    "solve_subspace_2d_num",
    "solve_subspace_4d_anchored",
    "solve_tier1_pcg",
    "unpack_sym3x3_f64",
]
