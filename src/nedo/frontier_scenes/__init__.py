"""Independent Frontier Wave-3 & Tier-4 60Hz Real-Time Scale Benchmark Package (`nedo.frontier_scenes`).

Strictly isolated from the SHA256-locked ``src/nedo/bench_v2/`` and ``src/nedo/eval/`` suites.
Provides:
  - Tier-4 Real-Time 60Hz Wall-Clock Scale Suite (76k cloth, 30k 4-way multiphysics, 10k cable bundle)
  - Frontier Wave-3 New Physics / Robotic Manipulation Suite (6 OOD physics scenes)
  - Shadow benchmark runner & Markdown/JSON scorecard generator (Original NeDO vs NeDO V2 vs PCG vs Newton)
"""
from __future__ import annotations

from .manifest import (
    ALL_FRONTIER_MANIFESTS,
    ALL_FRONTIER_SCENE_IDS,
    FRAME_BUDGET_60HZ_MS,
    FRONTIER_SUITES,
    FRONTIER_VERSION,
    TIER4_SCENE_IDS,
    TIER4_SCENE_MANIFESTS,
    WAVE3_SCENE_IDS,
    WAVE3_SCENE_MANIFESTS,
    FrontierSceneManifest,
    export_frontier_manifests,
    get_frontier_manifest,
    list_frontier_manifests,
    load_frontier_manifest,
)
from .runner import (
    Tier4SolverMetrics,
    Wave3SceneScore,
    build_dry_run_plan,
    build_frontier_scene,
    build_solvers,
    evaluate_tier4_scene,
    render_frontier_markdown,
    run_frontier_benchmark,
)
from .tier4_scale import TIER4_BUILDERS, build_tier4_scene
from .wave3_frontier import (
    WAVE3_BUILDERS,
    FrontierCylinderClothIPCProblem,
    build_wave3_scene,
)

__all__ = [
    "ALL_FRONTIER_MANIFESTS",
    "ALL_FRONTIER_SCENE_IDS",
    "FRAME_BUDGET_60HZ_MS",
    "FRONTIER_SUITES",
    "FRONTIER_VERSION",
    "TIER4_BUILDERS",
    "TIER4_SCENE_IDS",
    "TIER4_SCENE_MANIFESTS",
    "WAVE3_BUILDERS",
    "WAVE3_SCENE_IDS",
    "WAVE3_SCENE_MANIFESTS",
    "FrontierCylinderClothIPCProblem",
    "FrontierSceneManifest",
    "Tier4SolverMetrics",
    "Wave3SceneScore",
    "build_dry_run_plan",
    "build_frontier_scene",
    "build_solvers",
    "build_tier4_scene",
    "build_wave3_scene",
    "evaluate_tier4_scene",
    "export_frontier_manifests",
    "get_frontier_manifest",
    "list_frontier_manifests",
    "load_frontier_manifest",
    "render_frontier_markdown",
    "run_frontier_benchmark",
]
