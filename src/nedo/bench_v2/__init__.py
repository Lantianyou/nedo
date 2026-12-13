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
from .scenes_tier1_extra import (
    EXTENDED_STRESS_MANIFESTS,
    EXTENDED_STRESS_SCENE_IDS,
    TIER1_EXTRA_SCENE_IDS,
)
from .scenes_tier2_manip import TIER2_MANIP_WAVE1_SCENE_IDS
from .scenes_tier2_wave2 import TIER2_MANIP_WAVE2_SCENE_IDS
from .scenes_tier3_holdout import TIER3_HOLDOUT_SCENE_IDS
from .scorecard import (
    EXTENDED_GROUPS,
    EXTENDED_WAVE1_SCENE_IDS,
    EXTENDED_WAVE2_SCENE_IDS,
    HOLDOUT_SEALED_SCENE_IDS,
    ORIGINAL_NEDO_DEFAULT_CKPT,
    ORIGINAL_NEDO_NAME,
    PROMOTION_THRESHOLDS,
    SCORECARD_GROUPS,
    PromotionVerdict,
    RatchetScorecard,
    SceneScoreRow,
    build_ratchet_scorecard,
    render_scorecard_markdown,
)

__all__ = [
    "ALL_SCENE_MANIFESTS",
    "BATCH1_SCENE_IDS",
    "BENCH_VERSION",
    "ENERGY_CONTRACTS",
    "EXTENDED_GROUPS",
    "EXTENDED_STRESS_MANIFESTS",
    "EXTENDED_STRESS_SCENE_IDS",
    "EXTENDED_WAVE1_SCENE_IDS",
    "EXTENDED_WAVE2_SCENE_IDS",
    "HOLDOUT_SCENE_MANIFESTS",
    "HOLDOUT_SEALED_SCENE_IDS",
    "ORIGINAL_NEDO_DEFAULT_CKPT",
    "ORIGINAL_NEDO_NAME",
    "PROMOTION_THRESHOLDS",
    "SCORECARD_GROUPS",
    "STRESS_AXES",
    "TIER1_EXTRA_SCENE_IDS",
    "TIER1_GROUPS",
    "TIER2_MANIP_WAVE1_SCENE_IDS",
    "TIER2_MANIP_WAVE2_SCENE_IDS",
    "TIER3_HOLDOUT_SCENE_IDS",
    "UNIFIED_CORE_SCENE_IDS",
    "PromotionVerdict",
    "RatchetScorecard",
    "SceneManifest",
    "SceneScoreRow",
    "build_ratchet_scorecard",
    "export_manifests",
    "get_manifest",
    "list_manifests",
    "load_manifest",
    "render_scorecard_markdown",
]
