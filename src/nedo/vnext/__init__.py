"""NeDO vNext (NPCO v2): Unified Train-Inference Learned Optimizer Architecture."""
from __future__ import annotations

from .checkpoint import NPCO_V2_SCHEMA_VERSION, load_npco_v2_checkpoint, save_npco_v2_checkpoint
from .config import DATJacMode, DATNormalMode, GraphDispatchMode, LSMode, NPCOv2Config, SolverBudget, SubspaceMode
from .cuda_graph import CaptureReport, TieredGraphDispatcher, supports_cuda_conditional_graph
from .inference_adapter import NPCOv2OptimizerAdapter
from .kernels import (
    EscalationPredicateState,
    LocalMetricWorkspace,
    Secant4DFusedWorkspace,
    build_local_metric_f64_fused,
    extract_winning_body_normals_fused,
    has_fused_vnext_kernels,
    solve_subspace_4d_fused,
    update_escalation_predicate_gpu,
)
from .metric import LocalMetric64, apply_3x3_f64, build_local_metric_f64, free_rms_f64, unpack_sym3x3_f64
from .network import LegacyV6NetworkAdapter, ModelEMA, NPCOv2Net, NPCOv2Proposal, ProposalNetwork, count_parameters
from .oracle import BenchProblemOracle, CoupledSystemOracle, PhysicsOracle, extract_winning_dat_normals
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
from .trainer import EpisodePool, NPCOv2TrainConfig, NPCOv2Trainer, TrainingEpisode, TrainStepMetrics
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
    "CaptureReport",
    "CoupledSystemOracle",
    "DATJacMode",
    "DATNormalMode",
    "EpisodePool",
    "EscalationPredicateState",
    "FrameSolveResult",
    "FrameTelemetry",
    "GraphDispatchMode",
    "HonestAMGBundle",
    "LSMode",
    "LegacyV6NetworkAdapter",
    "LineSearchOutcome",
    "LineSearchTrial",
    "LocalMetric64",
    "LocalMetricWorkspace",
    "LossBreakdown",
    "ModelEMA",
    "NPCO_V2_SCHEMA_VERSION",
    "NPCOv2BenchSolver",
    "NPCOv2Config",
    "NPCOv2Net",
    "NPCOv2OptimizerAdapter",
    "NPCOv2Proposal",
    "NPCOv2TrainConfig",
    "NPCOv2Trainer",
    "OptimizerState",
    "OracleEval",
    "PhysicsOracle",
    "PhysicsState",
    "ProjectionResult",
    "ProposalNetwork",
    "Secant4DFusedWorkspace",
    "SolverBudget",
    "StepTrace",
    "SubspaceMode",
    "SubspaceSolveOutput",
    "SurrogateAnchoredSecantOp",
    "TieredGraphDispatcher",
    "TrainStepMetrics",
    "TrainingEpisode",
    "UnifiedSolver",
    "apply_3x3_f64",
    "apply_dat_boundary",
    "apply_learned_spd_vcycle",
    "block_smooth_differentiable",
    "build_honest_amg_bundle",
    "build_local_metric_f64",
    "build_local_metric_f64_fused",
    "compute_npco_w1_loss",
    "count_parameters",
    "extract_winning_body_normals_fused",
    "extract_winning_dat_normals",
    "free_rms_f64",
    "has_fused_vnext_kernels",
    "load_npco_v2_checkpoint",
    "normalized_energy_loss",
    "pick_dat_normals",
    "populate_iterative_2level_fields",
    "pre_dat_waste_loss",
    "run_line_search_1d",
    "save_npco_v2_checkpoint",
    "solve_pcg_batched",
    "solve_subspace_2d_num",
    "solve_subspace_4d_anchored",
    "solve_subspace_4d_fused",
    "solve_tier1_pcg",
    "supports_cuda_conditional_graph",
    "unpack_sym3x3_f64",
    "update_escalation_predicate_gpu",
]
