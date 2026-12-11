"""NeDO V2 Orthogonal Solver Benchmark Suite (`bench_v2`).

Designed from first principles around the 7 orthogonal numerical/geometric stress axes
of incremental potential minimization under non-penetration constraints:
  1. conditioning       - stiffness / mass ratios, near-incompressibility
  2. spectral_radius    - graph diameter vs GNN depth, membrane/shear locking
  3. nonlinearity       - large SE(3) rotation, buckling bifurcation, impulse inertia
  4. contact_codim      - unilateral VT, bilateral shell pinch, codim-2 EE crossing
  5. dat_stress         - narrow-slot tangential slide vs normal wall clipping, rigid jam
  6. friction_viscosity - stick-slip transitions, artificial tangential damping
  7. temporal_regime    - large dt (1/60s) weak inertia regularization

Strictly isolated from the SHA256-locked `src/nedo/eval/` (`eval_v2`) harness.
"""
from .manifest import (
    ALL_SCENE_MANIFESTS,
    BATCH1_SCENE_IDS,
    BENCH_VERSION,
    ENERGY_CONTRACTS,
    HOLDOUT_SCENE_MANIFESTS,
    STRESS_AXES,
    TIER1_GROUPS,
    UNIFIED_CORE_SCENE_IDS,
    SceneManifest,
    export_manifests,
    get_manifest,
    list_manifests,
    load_manifest,
)

__all__ = [
    "ALL_SCENE_MANIFESTS",
    "BATCH1_SCENE_IDS",
    "BENCH_VERSION",
    "ENERGY_CONTRACTS",
    "HOLDOUT_SCENE_MANIFESTS",
    "STRESS_AXES",
    "TIER1_GROUPS",
    "UNIFIED_CORE_SCENE_IDS",
    "SceneManifest",
    "export_manifests",
    "get_manifest",
    "list_manifests",
    "load_manifest",
]
