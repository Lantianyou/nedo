"""NeDO: Neural Deformable Optimizer — unified physics-preconditioned learned dynamics solver."""
from __future__ import annotations

import importlib
from typing import Any

from .config import Config, Material, PhysicsConfig, SolverConfig, TetMaterial
from .model import Model, ModelBuilder, TetModelBuilder
from .state import BodyContact, ContactPairs, ContactPlanes, Control, History, State

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "NPCOv2Net": (".network", "NPCOv2Net"),
    "ModelEMA": (".network", "ModelEMA"),
    "save_npco_v2_checkpoint": (".network", "save_npco_v2_checkpoint"),
    "load_npco_v2_checkpoint": (".network", "load_npco_v2_checkpoint"),
    "NPCOv2Config": (".solver", "NPCOv2Config"),
    "SolverBudget": (".solver", "SolverBudget"),
    "StepPolicy": (".solver", "StepPolicy"),
    "PhysicsState": (".solver", "PhysicsState"),
    "OptimizerState": (".solver", "OptimizerState"),
    "SceneOracle": (".solver", "SceneOracle"),
    "UnifiedSolver": (".solver", "UnifiedSolver"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is not None:
        mod_name, attr_name = target
        mod = importlib.import_module(mod_name, __name__)
        return getattr(mod, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BodyContact",
    "Config",
    "ContactPairs",
    "ContactPlanes",
    "Control",
    "History",
    "Material",
    "Model",
    "ModelBuilder",
    "ModelEMA",
    "NPCOv2Config",
    "NPCOv2Net",
    "OptimizerState",
    "PhysicsConfig",
    "PhysicsState",
    "SceneOracle",
    "SolverBudget",
    "SolverConfig",
    "State",
    "StepPolicy",
    "TetMaterial",
    "TetModelBuilder",
    "UnifiedSolver",
    "load_npco_v2_checkpoint",
    "save_npco_v2_checkpoint",
]
