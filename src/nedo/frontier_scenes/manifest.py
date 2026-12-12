"""Deterministic scene manifests for Frontier Wave-3 and Tier-4 60Hz Real-Time Scale suites.

Strictly isolated from the SHA256-locked ``src/nedo/bench_v2/`` and ``src/nedo/eval/`` modules.
``FrontierSceneManifest`` subclasses ``nedo.bench_v2.manifest.SceneManifest`` (read-only import)
so every frontier scene is 100% protocol-compatible with ``BenchProblem``, ``eval_protocol_a``,
``eval_protocol_b``, and ``load_or_build_reference`` while extending tier support to Tier-4.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from ..bench_v2.manifest import ENERGY_CONTRACTS, STRESS_AXES, SceneManifest

FRONTIER_VERSION = "frontier_v1.0"
FRAME_BUDGET_60HZ_MS = 1000.0 / 60.0

FRONTIER_SUITES: tuple[str, ...] = ("tier4", "wave3")

TIER4_SCENE_IDS: tuple[str, ...] = (
    "tier4_cloth_76k_60hz",
    "tier4_coupled_30k_multiphysics",
    "tier4_cable_bundle_10k",
)

WAVE3_SCENE_IDS: tuple[str, ...] = (
    "frontier_cable_knot_tighten",
    "frontier_garment_arm_dress",
    "frontier_multibody_stack_collapse",
    "frontier_cloth_wrap_cylinder",
    "frontier_recovery_perturbed_init",
    "frontier_hetero_extreme_mass_1e6",
)

ALL_FRONTIER_SCENE_IDS: tuple[str, ...] = (*TIER4_SCENE_IDS, *WAVE3_SCENE_IDS)


@dataclass(frozen=True)
class FrontierSceneManifest(SceneManifest):
    """Protocol-compatible deterministic manifest for Frontier Wave-3 (tier=3) and Tier-4 (tier=4)."""

    suite: str = "wave3"
    target_frame_budget_ms: float | None = None
    expected_vertices_full: int | None = None

    def __post_init__(self) -> None:
        if self.tier not in (0, 1, 2, 3, 4):
            raise ValueError(f"Invalid frontier tier {self.tier!r} for {self.scene_id}")
        if self.suite not in FRONTIER_SUITES:
            raise ValueError(f"Unknown frontier suite {self.suite!r} for {self.scene_id}")
        if self.energy_contract not in ENERGY_CONTRACTS:
            raise ValueError(f"Unknown energy_contract {self.energy_contract!r} for {self.scene_id}")
        for axis in self.stress_axes:
            if axis not in STRESS_AXES:
                raise ValueError(f"Unknown stress_axis {axis!r} for {self.scene_id}")
        if self.energy_contract in ("ipc", "ipc_cloth", "ipc_rod_ee") and not self.dat_enabled:
            raise ValueError(
                f"IPC energy_contract {self.energy_contract!r} requires dat_enabled=True ({self.scene_id})"
            )
        if self.dt <= 0.0 or self.num_frames < 1:
            raise ValueError(f"Invalid dt/num_frames for {self.scene_id}")
        if self.target_frame_budget_ms is not None and self.target_frame_budget_ms <= 0.0:
            raise ValueError(f"target_frame_budget_ms must be positive for {self.scene_id}")

    def canonical_dict(self, *, include_ref_sha: bool = True) -> dict[str, Any]:
        d = asdict(self)
        d["stress_axes"] = list(self.stress_axes)
        d["snapshot_frames"] = list(self.snapshot_frames)
        if not include_ref_sha:
            d.pop("ref_sha256", None)
        return d

    def spec_sha256(self) -> str:
        """Deterministic SHA256 fingerprint of the frontier scene physics/kinematics specification."""
        payload = json.dumps(
            {"frontier_version": FRONTIER_VERSION, **self.canonical_dict(include_ref_sha=False)},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def with_ref_sha256(self, ref_sha256: str) -> FrontierSceneManifest:
        return replace(self, ref_sha256=ref_sha256)

    def with_overrides(
        self,
        *,
        mesh_params: dict[str, Any] | None = None,
        material_params: dict[str, Any] | None = None,
        num_frames: int | None = None,
        snapshot_frames: tuple[int, ...] | None = None,
    ) -> FrontierSceneManifest:
        return replace(
            self,
            mesh_params=dict(self.mesh_params) if mesh_params is None else dict(mesh_params),
            material_params=dict(self.material_params) if material_params is None else dict(material_params),
            num_frames=self.num_frames if num_frames is None else int(num_frames),
            snapshot_frames=self.snapshot_frames if snapshot_frames is None else tuple(int(f) for f in snapshot_frames),
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FrontierSceneManifest:
        d = dict(data)
        d["stress_axes"] = tuple(d["stress_axes"])
        d["snapshot_frames"] = tuple(int(f) for f in d["snapshot_frames"])
        return cls(**d)


# ---------------------------------------------------------------------------
# Tier-4 Real-Time 60Hz Wall-Clock Scale Suite (3 scenes)
# ---------------------------------------------------------------------------

TIER4_SCENE_MANIFESTS: tuple[FrontierSceneManifest, ...] = (
    FrontierSceneManifest(
        scene_id="tier4_cloth_76k_60hz",
        tier=4,
        suite="tier4",
        group="tier4_scale",
        stress_axes=("spectral_radius", "conditioning", "nonlinearity"),
        seed=4001,
        dt=1.0 / 60.0,
        num_frames=12,
        energy_contract="coupled_smooth",
        dat_enabled=False,
        mesh_params={
            # 2 layers * (195 * 195) = 76,050 vertices (~228k DOFs) at scale=1.0
            "layers": 2,
            "nx": 195,
            "ny": 195,
            "length_x": 1.40,
            "width_z": 1.40,
            "layer_gap": 0.012,
            "stitch_stride": 16,
            "scale": 1.0,
        },
        material_params={
            "gravity": 9.81,
            "density": 0.24,
            "tri_ke": 450.0,
            "tri_ka": 900.0,
            "edge_ke": 2.5e-3,
            "stitch_k": 8e3,
            "wind_vy": -0.35,
            "pin_sway_amp": 0.035,
        },
        kinematic_fn="tier4_multilayer_76k_canopy_sway",
        snapshot_frames=(0, 3, 6, 9),
        implemented=True,
        target_frame_budget_ms=FRAME_BUDGET_60HZ_MS,
        expected_vertices_full=76_050,
    ),
    FrontierSceneManifest(
        scene_id="tier4_coupled_30k_multiphysics",
        tier=4,
        suite="tier4",
        group="tier4_scale",
        stress_axes=("spectral_radius", "conditioning", "nonlinearity"),
        seed=4002,
        dt=1.0 / 60.0,
        num_frames=12,
        energy_contract="coupled_smooth",
        dat_enabled=False,
        mesh_params={
            # 4 ABD (16) + 20^3-cell Tet (21^3=9,261) + 140^2 Cloth (19,600) + 12*100 Rod (1,200) = 30,077 verts
            "n_abd": 4,
            "abd_extents": [0.10, 0.06, 0.10],
            "tet_cells": [20, 20, 20],
            "tet_cell_size": 0.012,
            "cloth_nx": 140,
            "cloth_ny": 140,
            "cloth_side": 1.10,
            "rod_strands": 12,
            "rod_verts_per_strand": 100,
            "rod_length": 0.55,
            "scale": 1.0,
        },
        material_params={
            "gravity": 9.81,
            "abd_density": 1200.0,
            "abd_ortho_k": 2e6,
            "band_young": [5e3, 5e6, 5e4, 1e7],
            "tet_nu": 0.44,
            "tet_density": 850.0,
            "tri_ke": 350.0,
            "tri_ka": 700.0,
            "edge_ke": 2e-3,
            "cloth_density": 0.25,
            "k_stretch": 1.5e5,
            "k_bend": 0.05,
            "mass_per_len": 0.18,
            "joint_k": 4e4,
            "init_swing_vx": 0.65,
        },
        kinematic_fn="tier4_coupled_30k_4way_rigging",
        snapshot_frames=(0, 3, 6, 9),
        implemented=True,
        target_frame_budget_ms=FRAME_BUDGET_60HZ_MS,
        expected_vertices_full=30_077,
    ),
    FrontierSceneManifest(
        scene_id="tier4_cable_bundle_10k",
        tier=4,
        suite="tier4",
        group="tier4_scale",
        stress_axes=("spectral_radius", "conditioning", "nonlinearity"),
        seed=4003,
        dt=1.0 / 60.0,
        num_frames=12,
        energy_contract="coupled_smooth",
        dat_enabled=False,
        mesh_params={
            # 64 helical strands * 157 verts = 10,048 vertices at scale=1.0
            "n_strands": 64,
            "verts_per_strand": 157,
            "length": 0.90,
            "bundle_radius": 0.045,
            "helical_turns": 1.5,
            "bind_stride": 8,
            "scale": 1.0,
        },
        material_params={
            "gravity": 9.81,
            "k_stretch": 2.5e5,
            "k_bend": 0.08,
            "mass_per_len": 0.12,
            "bind_k": 2.5e4,
            "end_twist_rad": 0.65,
            "end_pull_m": 0.025,
        },
        kinematic_fn="tier4_braided_cable_bundle_twist_pull",
        snapshot_frames=(0, 3, 6, 9),
        implemented=True,
        target_frame_budget_ms=FRAME_BUDGET_60HZ_MS,
        expected_vertices_full=10_048,
    ),
)

# ---------------------------------------------------------------------------
# Frontier Wave-3 New Physics / Robotics Manipulation Suite (6 scenes)
# ---------------------------------------------------------------------------

WAVE3_SCENE_MANIFESTS: tuple[FrontierSceneManifest, ...] = (
    FrontierSceneManifest(
        scene_id="frontier_cable_knot_tighten",
        tier=3,
        suite="wave3",
        group="frontier_contact",
        stress_axes=("contact_codim", "friction_viscosity", "nonlinearity", "dat_stress"),
        seed=3101,
        dt=1.0 / 60.0,
        num_frames=36,
        energy_contract="ipc_rod_ee",
        dat_enabled=True,
        mesh_params={
            "n_verts_per_strand": 25,
            "loop_radius": 0.036,
            "tail_length": 0.09,
            "interlock_sep": 0.0085,
        },
        material_params={
            "gravity": 0.0,
            "k_stretch": 2e4,
            "k_bend": 5e-2,
            "mass_per_len": 0.20,
            "d_hat": 0.003,
            "contact_k": 2e4,
            "barrier_eps": 1e-3,
            "friction": 0.35,
            "friction_eps": 0.01,
            "query_radius": 0.025,
            "dat_gamma": 0.85,
            "pull_dist": 0.042,
        },
        kinematic_fn="dual_loop_clasp_knot_cinch",
        snapshot_frames=(0, 6, 12, 18, 24, 30),
        implemented=True,
        expected_vertices_full=50,
    ),
    FrontierSceneManifest(
        scene_id="frontier_garment_arm_dress",
        tier=3,
        suite="wave3",
        group="frontier_manip",
        stress_axes=("contact_codim", "dat_stress", "friction_viscosity", "nonlinearity"),
        seed=3102,
        dt=1.0 / 60.0,
        num_frames=36,
        energy_contract="ipc",
        dat_enabled=True,
        mesh_params={
            "n_theta": 14,
            "n_axial": 9,
            "sleeve_radius": 0.044,
            "sleeve_length": 0.14,
            "arm_radius": 0.032,
            "arm_length": 0.30,
            "arm_n_theta": 16,
            "arm_n_axial": 10,
        },
        material_params={
            "gravity": 2.0,
            "density": 0.26,
            "tri_ke": 90.0,
            "tri_ka": 180.0,
            "edge_ke": 8e-3,
            "friction": 0.25,
            "d_hat": 0.0022,
            "contact_k": 1200.0,
            "barrier_eps": 1e-3,
            "query_radius": 0.022,
            "dat_gamma": 0.85,
            "pull_x": 0.11,
            "arm_lift_y": 0.012,
        },
        kinematic_fn="cylindrical_sleeve_dress_moving_arm",
        snapshot_frames=(0, 6, 12, 18, 24, 30),
        implemented=True,
        expected_vertices_full=126,
    ),
    FrontierSceneManifest(
        scene_id="frontier_multibody_stack_collapse",
        tier=3,
        suite="wave3",
        group="frontier_coupled",
        stress_axes=("nonlinearity", "conditioning", "spectral_radius"),
        seed=3103,
        dt=1.0 / 60.0,
        num_frames=30,
        energy_contract="coupled_smooth",
        dat_enabled=False,
        mesh_params={
            "n_abd": 3,
            "abd_extents": [0.12, 0.055, 0.12],
            "abd_eccentric_x": [0.0, 0.018, -0.015],
            "tet_cells": [4, 2, 4],
            "tet_cell_size": 0.028,
            "n_tet_blocks": 2,
            "cloth_nx": 9,
            "cloth_ny": 9,
            "cloth_side": 0.28,
        },
        material_params={
            "gravity": 9.81,
            "abd_density": 1400.0,
            "abd_ortho_k": 2e6,
            "tet_young_blocks": [8e3, 2e5],
            "tet_nu": 0.43,
            "tet_density": 800.0,
            "tri_ke": 120.0,
            "tri_ka": 240.0,
            "edge_ke": 5e-3,
            "cloth_density": 0.30,
            "ground_y": 0.0,
            "ground_k": 8e4,
            "joint_k": 1.5e4,
            "top_push_vx": 0.45,
        },
        kinematic_fn="mixed_abd_tet_cloth_stack_topple",
        snapshot_frames=(0, 5, 10, 15, 20, 25),
        implemented=True,
        expected_vertices_full=243,
    ),
    FrontierSceneManifest(
        scene_id="frontier_cloth_wrap_cylinder",
        tier=3,
        suite="wave3",
        group="frontier_manip",
        stress_axes=("contact_codim", "spectral_radius", "friction_viscosity", "dat_stress"),
        seed=3104,
        dt=1.0 / 60.0,
        num_frames=36,
        energy_contract="ipc",
        dat_enabled=True,
        mesh_params={
            "nx": 16,
            "ny": 5,
            "length": 0.22,
            "width": 0.08,
            "drum_radius": 0.038,
            "drum_half_z": 0.075,
            "drum_n_theta": 20,
            "drum_n_axial": 4,
        },
        material_params={
            "gravity": 4.0,
            "density": 0.25,
            "tri_ke": 500.0,
            "tri_ka": 1000.0,
            "edge_ke": 1.0e-2,
            "friction": 0.35,
            "d_hat": 0.0022,
            "contact_k": 1500.0,
            "barrier_eps": 1e-3,
            "query_radius": 0.022,
            "dat_gamma": 0.85,
            "drum_total_rad": 2.6,
        },
        kinematic_fn="membrane_sheet_wrap_rotating_drum",
        snapshot_frames=(0, 6, 12, 18, 24, 30),
        implemented=True,
        expected_vertices_full=80,
    ),
    FrontierSceneManifest(
        scene_id="frontier_recovery_perturbed_init",
        tier=3,
        suite="wave3",
        group="frontier_temporal",
        stress_axes=("temporal_regime", "nonlinearity", "conditioning"),
        seed=3105,
        dt=1.0 / 20.0,  # Large timestep: 9x weaker inertia regularization M/dt^2 than 60Hz
        num_frames=20,
        energy_contract="coupled_smooth",
        dat_enabled=False,
        mesh_params={
            "abd_extents": [0.11, 0.07, 0.07],
            "tet_cells": [4, 2, 2],
            "tet_cell_size": 0.035,
            "cloth_nx": 7,
            "cloth_ny": 5,
            "cloth_lx": 0.20,
            "cloth_wz": 0.14,
            "rod_verts": 13,
            "rod_length": 0.34,
        },
        material_params={
            "gravity": 9.81,
            "abd_density": 900.0,
            "abd_ortho_k": 1e6,
            "band_young": [1.5e4, 1.5e6, 5e4],
            "tet_nu": 0.44,
            "tet_density": 750.0,
            "tri_ke": 300.0,
            "tri_ka": 600.0,
            "edge_ke": 2e-3,
            "cloth_density": 0.25,
            "k_stretch": 1.2e5,
            "k_bend": 0.04,
            "mass_per_len": 0.18,
            "joint_k": 5e4,
            "impulse_speed": 2.8,
            "geom_perturb_amp": 0.008,
            "twist_perturb_rad": 0.22,
        },
        kinematic_fn="large_dt_20hz_impulse_perturbed_recovery",
        snapshot_frames=(0, 3, 6, 10, 14, 18),
        implemented=True,
        expected_vertices_full=97,
    ),
    FrontierSceneManifest(
        scene_id="frontier_hetero_extreme_mass_1e6",
        tier=3,
        suite="wave3",
        group="frontier_conditioning",
        stress_axes=("conditioning", "spectral_radius", "nonlinearity"),
        seed=3106,
        dt=1.0 / 60.0,
        num_frames=25,
        energy_contract="coupled_smooth",
        dat_enabled=False,
        mesh_params={
            "abd_extents": [0.14, 0.10, 0.10],
            "tet_cells": [6, 2, 2],
            "tet_cell_size": 0.035,
            "cloth_nx": 7,
            "cloth_ny": 5,
            "cloth_lx": 0.22,
            "cloth_wz": 0.14,
            "rod_verts": 13,
            "rod_length": 0.36,
        },
        material_params={
            "gravity": 9.81,
            # Heavy ABD anvil (~280 kg) vs ultra-light silk cloth vertex (~1e-5 kg) => > 1e6:1 mass ratio
            "abd_density": 2.0e5,
            "abd_ortho_k": 1.0e7,
            # 1e6:1 Young's modulus contrast across tet bands
            "band_young": [1e3, 1e9, 1e4, 1e8, 1e3, 1e9],
            "band_density": [20.0, 2.0e4, 50.0, 1.0e4, 20.0, 2.0e4],
            "tet_nu": 0.45,
            "tri_ke": 800.0,
            "tri_ka": 1600.0,
            "edge_ke": 2e-4,
            "cloth_density": 1.0e-3,
            "k_stretch": 5e5,
            "k_bend": 0.05,
            "mass_per_len": 0.01,
            "joint_k": 5e5,
            "init_swing_vx": 0.9,
        },
        kinematic_fn="extreme_1e6_mass_and_stiffness_4way_coupled",
        snapshot_frames=(0, 4, 8, 12, 16, 20),
        implemented=True,
        expected_vertices_full=115,
    ),
)

ALL_FRONTIER_MANIFESTS: tuple[FrontierSceneManifest, ...] = (
    *TIER4_SCENE_MANIFESTS,
    *WAVE3_SCENE_MANIFESTS,
)

_MANIFEST_MAP: dict[str, FrontierSceneManifest] = {m.scene_id: m for m in ALL_FRONTIER_MANIFESTS}


def get_frontier_manifest(scene_id: str) -> FrontierSceneManifest:
    if scene_id not in _MANIFEST_MAP:
        raise KeyError(f"Unknown frontier scene_id {scene_id!r}. Valid IDs: {sorted(_MANIFEST_MAP)}")
    return _MANIFEST_MAP[scene_id]


def list_frontier_manifests(
    *,
    suite: str = "all",
    implemented_only: bool = True,
) -> list[FrontierSceneManifest]:
    if suite == "all":
        pool = ALL_FRONTIER_MANIFESTS
    elif suite == "tier4":
        pool = TIER4_SCENE_MANIFESTS
    elif suite == "wave3":
        pool = WAVE3_SCENE_MANIFESTS
    else:
        raise ValueError(f"Unknown suite {suite!r}; expected 'tier4', 'wave3', or 'all'")
    return [m for m in pool if (not implemented_only or m.implemented)]


def export_frontier_manifests(out_dir: Path, *, suite: str = "all") -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for m in list_frontier_manifests(suite=suite, implemented_only=False):
        p = out_dir / f"{m.scene_id}.json"
        p.write_text(m.to_json(), encoding="utf-8")
        written.append(p)
    return written


def load_frontier_manifest(path: Path) -> FrontierSceneManifest:
    return FrontierSceneManifest.from_dict(json.loads(path.read_text(encoding="utf-8")))
