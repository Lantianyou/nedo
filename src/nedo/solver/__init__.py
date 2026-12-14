"""Canonical unified NeDO solver package (single train/eval/inference loop)."""
from __future__ import annotations

from .config import (
    DATJacMode,
    DATNormalMode,
    GraphDispatchMode,
    HistorySubspaceMode,
    LSMode,
    NPCOv2Config,
    SolverBudget,
    StepPolicy,
    SubspaceMode,
)
from .history_subspace import HistorySubspaceResult, try_history_subspace_step
from .oracle import (
    CoupledSystemOracle,
    FoundationSolverOracle,
    PhysicsOracle,
    SceneOracle,
    adaptive_max_coarse,
    extract_winning_dat_normals,
)
from .safety import (
    LineSearchOutcome,
    LineSearchResult,
    LineSearchTrial,
    LossBreakdown,
    apply_dat_boundary,
    compute_npco_w1_loss,
    normalized_energy_loss,
    pick_dat_normals,
    pre_dat_waste_loss,
    run_line_search_1d,
)
from .state import (
    FrameTelemetry,
    OptimizerState,
    OracleEval,
    PhysicsState,
    ProjectionResult,
    StepTrace,
)
from .subspace import (
    SubspaceSolveOutput,
    SurrogateAnchoredSecantOp,
    solve_subspace_2d_num,
    solve_subspace_4d_anchored,
)
from .unified import DATTrackerProtocol, FrameSolveResult, UnifiedSolver

__all__ = [
    "CoupledSystemOracle",
    "DATJacMode",
    "DATNormalMode",
    "DATTrackerProtocol",
    "FoundationSolverOracle",
    "FrameSolveResult",
    "FrameTelemetry",
    "GraphDispatchMode",
    "HistorySubspaceMode",
    "HistorySubspaceResult",
    "LSMode",
    "LineSearchOutcome",
    "LineSearchResult",
    "LineSearchTrial",
    "LossBreakdown",
    "NPCOv2Config",
    "OptimizerState",
    "OracleEval",
    "PhysicsOracle",
    "PhysicsState",
    "ProjectionResult",
    "SceneOracle",
    "SolverBudget",
    "StepPolicy",
    "StepTrace",
    "SubspaceMode",
    "SubspaceSolveOutput",
    "SurrogateAnchoredSecantOp",
    "UnifiedSolver",
    "adaptive_max_coarse",
    "apply_dat_boundary",
    "compute_npco_w1_loss",
    "extract_winning_dat_normals",
    "normalized_energy_loss",
    "pick_dat_normals",
    "pre_dat_waste_loss",
    "run_line_search_1d",
    "solve_subspace_2d_num",
    "solve_subspace_4d_anchored",
    "try_history_subspace_step",
]
