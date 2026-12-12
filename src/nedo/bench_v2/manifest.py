"""Deterministic scene manifests and 24+Holdout orthogonal taxonomy for NeDO V2 bench."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

BENCH_VERSION = "bench_v2.0"

# 7 orthogonal stress axes from first principles
STRESS_AXES: tuple[str, ...] = (
    "conditioning",        # 1. Spectral condition number: E_max/E_min, m_max/m_min, nu -> 0.49
    "spectral_radius",     # 2. Global coupling diameter / stretch-to-bend membrane locking
    "nonlinearity",        # 3. Large SE(3) rotation, buckling bifurcation, abrupt inertia
    "contact_codim",       # 4. Unilateral VT, bilateral thin-shell pinch, codim-2 EE, active-set flips
    "dat_stress",          # 5. Narrow-slot tangential slide vs normal wall clipping, over-compression
    "friction_viscosity",  # 6. Stick-slip fidelity under varying normal load, artificial viscosity
    "temporal_regime",     # 7. Large dt (e.g. 1/60s) with weak M/dt^2 inertia regularization
)

ENERGY_CONTRACTS: tuple[str, ...] = (
    "coupled_smooth",  # Unified CoupledSystem (ABD/Tet/Cloth/Rod), smooth IP, dat=False
    "ipc",             # Cloth/Tet with C^2 IPC log-barrier on both body & self-contact, dat=True
    "ipc_cloth",       # Cloth with C^2 IPC log-barrier on cloth self-contact, cubic body, dat=True
    "ipc_rod_ee",      # Codim-2 RodSystem + C^2 IPC log-barrier EE contact + DAT EE truncation
    "cubic",           # Legacy cubic penalty contact contract (never mixed with IPC refs)
)

TIER1_GROUPS: tuple[str, ...] = (
    "spec_lock",
    "nonlin_lowfreq",
    "contact_filter",
    "friction_time",
)

BATCH1_SCENE_IDS: tuple[str, ...] = (
    # Tier 0: 4 Mathematical Invariant & Canary Probes (hard gate, excluded from aggregate score)
    "canary_se3_free",
    "canary_equilibrium",
    "canary_mild_contact",
    "canary_impossible_jam",
    # Tier 1 Batch 1: 4 highest-leverage single-factor probes
    "spec_hetero_beam",
    "cnt_bilateral_pinch",
    "cnt_narrow_slide",
    "cnt_rod_cross",
)

UNIFIED_CORE_SCENE_IDS: tuple[str, ...] = (
    # Tier 0: 4 Mathematical Invariant Canaries (hard gate, excluded from aggregate score)
    "canary_se3_free",
    "canary_equilibrium",
    "canary_mild_contact",
    "canary_impossible_jam",
    # Tier 1: spec_lock (Tet 1e6 jump, Cloth membrane lock, Tet nu=0.485 volumetric lock)
    "spec_hetero_beam",
    "spec_membrane_lock",
    "spec_incomp_squash",
    # Tier 1: nonlin_lowfreq (Rod long whip + 4-way ABD+Tet+Cloth+Rod large swing)
    "nonlin_long_whip",
    "nonlin_coupled_4way",
    # Tier 1: contact_filter (3-layer IPC pinch, DAT narrow slide, Codim-2 Rod EE IPC)
    "cnt_bilateral_pinch",
    "cnt_narrow_slide",
    "cnt_rod_cross",
    # Tier 1: friction_time (Large dt=1/30s 4-way stiff coupled shock)
    "time_large_dt_coupled",
)


@dataclass(frozen=True)
class SceneManifest:
    """Bit-exact deterministic specification for one NeDO V2 benchmark scene."""

    scene_id: str
    tier: int                           # 0=canary, 1=atomic, 2=coupled manip, 3=sealed holdout
    group: str                          # canary | spec_lock | nonlin_lowfreq | contact_filter | friction_time | manip | holdout
    stress_axes: tuple[str, ...]
    seed: int
    dt: float
    num_frames: int
    energy_contract: str
    dat_enabled: bool
    mesh_params: dict[str, Any]
    material_params: dict[str, Any]
    kinematic_fn: str
    snapshot_frames: tuple[int, ...]    # 5-8 frozen keyframes for Protocol A
    ref_sha256: str = ""                # Bound SHA256 of certified float64 ref bundle
    infeasible_jam: bool = False        # True only for canary_impossible_jam
    implemented: bool = False           # True when procedural generator + certifier are live

    def __post_init__(self) -> None:
        if self.tier not in (0, 1, 2, 3):
            raise ValueError(f"Invalid tier {self.tier!r} for {self.scene_id}")
        if self.energy_contract not in ENERGY_CONTRACTS:
            raise ValueError(f"Unknown energy_contract {self.energy_contract!r} for {self.scene_id}")
        for axis in self.stress_axes:
            if axis not in STRESS_AXES:
                raise ValueError(f"Unknown stress_axis {axis!r} for {self.scene_id}")
        if self.energy_contract in ("ipc", "ipc_cloth", "ipc_rod_ee") and not self.dat_enabled:
            raise ValueError(f"IPC energy_contract {self.energy_contract!r} requires dat_enabled=True ({self.scene_id})")
        if self.dt <= 0.0 or self.num_frames < 1:
            raise ValueError(f"Invalid dt/num_frames for {self.scene_id}")

    def canonical_dict(self, *, include_ref_sha: bool = True) -> dict[str, Any]:
        d = asdict(self)
        d["stress_axes"] = list(self.stress_axes)
        d["snapshot_frames"] = list(self.snapshot_frames)
        if not include_ref_sha:
            d.pop("ref_sha256", None)
        return d

    def spec_sha256(self) -> str:
        """Deterministic SHA256 fingerprint of the scene physics/kinematics specification."""
        payload = json.dumps(
            {"bench_version": BENCH_VERSION, **self.canonical_dict(include_ref_sha=False)},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def with_ref_sha256(self, ref_sha256: str) -> SceneManifest:
        return replace(self, ref_sha256=ref_sha256)

    def to_json(self) -> str:
        return json.dumps(self.canonical_dict(include_ref_sha=True), indent=2, sort_keys=True) + "\n"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SceneManifest:
        d = dict(data)
        d["stress_axes"] = tuple(d["stress_axes"])
        d["snapshot_frames"] = tuple(int(f) for f in d["snapshot_frames"])
        return cls(**d)


# ---------------------------------------------------------------------------
# Complete 24-Scene Core Pyramid (Tier 0 + Tier 1 + Tier 2)
# Batch 1 (8 scenes) has implemented=True; remaining 16 are registered in the
# canonical taxonomy so aggregation, manifests, and funnel tooling share one schema.
# ---------------------------------------------------------------------------

CORE_SCENE_MANIFESTS: tuple[SceneManifest, ...] = (
    # ======================== Tier 0: Canaries (4) ========================
    SceneManifest(
        scene_id="canary_se3_free",
        tier=0,
        group="canary",
        stress_axes=("nonlinearity",),
        seed=1001,
        dt=1.0 / 60.0,
        num_frames=20,
        energy_contract="coupled_smooth",
        dat_enabled=False,
        mesh_params={
            "abd_extents": [0.12, 0.08, 0.08],
            "tet_cells": [2, 2, 2],
            "tet_cell_size": 0.04,
            "rot_seed": 202601,
        },
        material_params={
            "gravity": 0.0,
            "abd_density": 800.0,
            "abd_ortho_k": 5e5,
            "tet_young": 2e4,
            "tet_nu": 0.40,
            "tet_density": 600.0,
            "joint_k": 2e4,
            "lin_vel": [0.35, -0.20, 0.25],
            "ang_vel": [1.5, -1.0, 2.0],
        },
        kinematic_fn="free_flight_se3",
        snapshot_frames=(0, 4, 8, 12, 16),
        implemented=True,
    ),
    SceneManifest(
        scene_id="canary_equilibrium",
        tier=0,
        group="canary",
        stress_axes=("conditioning",),
        seed=1002,
        dt=1.0 / 60.0,
        num_frames=10,
        energy_contract="coupled_smooth",
        dat_enabled=False,
        mesh_params={
            "tet_cells": [6, 2, 2],
            "tet_cell_size": 0.04,
            "bands": 3,
        },
        material_params={
            "gravity": 9.81,
            "band_young": [1e4, 1e6, 1e5],
            "tet_nu": 0.42,
            "tet_density": 800.0,
        },
        kinematic_fn="static_pinned_equilibrium",
        snapshot_frames=(0, 2, 4, 6, 8),
        implemented=True,
    ),
    SceneManifest(
        scene_id="canary_mild_contact",
        tier=0,
        group="canary",
        stress_axes=("contact_codim",),
        seed=1003,
        dt=1.0 / 60.0,
        num_frames=25,
        energy_contract="ipc",
        dat_enabled=True,
        mesh_params={
            "nx": 6,
            "ny": 6,
            "side": 0.16,
            "drop_height": 0.014,
            "ground_side": 0.40,
            "ground_thickness": 0.04,
        },
        material_params={
            "gravity": 9.81,
            "density": 0.25,
            "tri_ke": 25.0,
            "tri_ka": 50.0,
            "edge_ke": 5e-3,
            "friction": 0.15,
            "d_hat": 0.002,
            "contact_k": 1000.0,
            "barrier_eps": 1e-3,
            "query_radius": 0.02,
            "dat_gamma": 0.85,
        },
        kinematic_fn="static_ground_drop",
        snapshot_frames=(0, 5, 10, 15, 20),
        implemented=True,
    ),
    SceneManifest(
        scene_id="canary_impossible_jam",
        tier=0,
        group="canary",
        stress_axes=("dat_stress", "contact_codim"),
        seed=1004,
        dt=1.0 / 60.0,
        num_frames=15,
        energy_contract="ipc",
        dat_enabled=True,
        mesh_params={
            "nx": 5,
            "ny": 5,
            "side": 0.12,
            "plate_side": 0.24,
            "plate_thickness": 0.02,
            "init_half_gap": 0.006,
            "target_half_gap": 0.0002,  # Total gap 0.0004 = 0.2 * d_hat (mathematically infeasible for IPC)
        },
        material_params={
            "gravity": 0.0,
            "density": 0.25,
            "tri_ke": 25.0,
            "tri_ka": 50.0,
            "edge_ke": 5e-3,
            "friction": 0.10,
            "d_hat": 0.002,
            "contact_k": 2000.0,
            "barrier_eps": 1e-3,
            "query_radius": 0.02,
            "dat_gamma": 0.85,
        },
        kinematic_fn="rigid_dual_plate_infeasible_close",
        snapshot_frames=(0, 3, 6, 9, 12),
        infeasible_jam=True,
        implemented=True,
    ),
    # ======================== Tier 1: Spec & Locking (3) ========================
    SceneManifest(
        scene_id="spec_hetero_beam",
        tier=1,
        group="spec_lock",
        stress_axes=("conditioning", "spectral_radius"),
        seed=1101,
        dt=1.0 / 60.0,
        num_frames=25,
        energy_contract="coupled_smooth",
        dat_enabled=False,
        mesh_params={
            "tet_cells": [12, 2, 2],
            "tet_cell_size": 0.04,
            "bands": 6,
        },
        material_params={
            "gravity": 9.81,
            # Stiffness ratio E_max / E_min = 1e6 across alternating bands
            "band_young": [1e3, 1e9, 1e4, 1e8, 1e5, 1e7],
            "tet_nu": 0.42,
            "tet_density": 1000.0,
            "tip_vel_y": -0.30,
        },
        kinematic_fn="cantilever_pinned_left",
        snapshot_frames=(0, 4, 8, 12, 16, 20, 24),
        implemented=True,
    ),
    SceneManifest(
        scene_id="spec_membrane_lock",
        tier=1,
        group="spec_lock",
        stress_axes=("spectral_radius", "conditioning"),
        seed=1102,
        dt=1.0 / 60.0,
        num_frames=30,
        energy_contract="coupled_smooth",
        dat_enabled=False,
        mesh_params={"nx": 13, "ny": 13, "side": 0.40},
        material_params={"gravity": 9.81, "tri_ke": 5e3, "tri_ka": 1e4, "edge_ke": 1e-5, "density": 0.2},
        kinematic_fn="corner_pinned_drape",
        snapshot_frames=(0, 5, 10, 15, 20, 26),
        implemented=True,
    ),
    SceneManifest(
        scene_id="spec_incomp_squash",
        tier=1,
        group="spec_lock",
        stress_axes=("conditioning",),
        seed=1103,
        dt=1.0 / 60.0,
        num_frames=25,
        energy_contract="coupled_smooth",
        dat_enabled=False,
        mesh_params={"tet_cells": [4, 4, 4], "tet_cell_size": 0.04},
        material_params={"gravity": 0.0, "tet_young": 1e5, "tet_nu": 0.485, "tet_density": 1000.0, "compress_frac": 0.25},
        kinematic_fn="prescribed_top_compression",
        snapshot_frames=(0, 4, 8, 12, 16, 22),
        implemented=True,
    ),
    # ======================== Tier 1: Nonlinearity & Low-Freq (3) ========================
    SceneManifest(
        scene_id="nonlin_buckling_strip",
        tier=1,
        group="nonlin_lowfreq",
        stress_axes=("nonlinearity", "spectral_radius"),
        seed=1201,
        dt=1.0 / 60.0,
        num_frames=40,
        energy_contract="coupled_smooth",
        dat_enabled=False,
        mesh_params={"nx": 21, "ny": 5, "length": 0.30, "width": 0.06},
        material_params={
            "gravity": 0.0,
            "tri_ke": 100.0,
            "tri_ka": 200.0,
            "edge_ke": 2e-3,
            "density": 0.2,
            "compress_frac": 0.25,
            "imperfection_y": 0.0015,
        },
        kinematic_fn="axial_end_compression_buckle",
        snapshot_frames=(0, 8, 14, 20, 26, 34),
        implemented=True,
    ),
    SceneManifest(
        scene_id="nonlin_rod_twist",
        tier=1,
        group="nonlin_lowfreq",
        stress_axes=("nonlinearity", "spectral_radius"),
        seed=1202,
        dt=1.0 / 60.0,
        num_frames=40,
        energy_contract="ipc_rod_ee",
        dat_enabled=True,
        mesh_params={"n_verts": 42, "n_verts_per_strand": 21, "length": 0.40, "init_half_sep_z": 0.010},
        material_params={
            "gravity": 0.0,
            "k_stretch": 1e4,
            "k_bend": 0.1,
            "mass_per_len": 0.20,
            "turns": 1.0,
            "axial_shorten": 0.02,
            "d_hat": 0.002,
            "contact_k": 3e4,
            "barrier_eps": 1e-3,
            "friction": 0.0,
            "friction_eps": 0.01,
            "query_radius": 0.025,
            "dat_gamma": 0.85,
        },
        kinematic_fn="counter_twist_ends",
        snapshot_frames=(0, 8, 16, 24, 32, 38),
        implemented=True,
    ),
    SceneManifest(
        scene_id="nonlin_long_whip",
        tier=1,
        group="nonlin_lowfreq",
        stress_axes=("spectral_radius", "nonlinearity"),
        seed=1203,
        dt=1.0 / 60.0,
        num_frames=30,
        energy_contract="coupled_smooth",
        dat_enabled=False,
        mesh_params={"n_verts": 49, "length": 1.0},
        material_params={"gravity": 9.81, "k_stretch": 5e5, "k_bend": 0.2, "mass_per_len": 0.15, "whip_amp": 0.25},
        kinematic_fn="whip_jerk_stop",
        snapshot_frames=(0, 5, 10, 15, 20, 26),
        implemented=True,
    ),
    SceneManifest(
        scene_id="nonlin_coupled_4way",
        tier=1,
        group="nonlin_lowfreq",
        stress_axes=("nonlinearity", "spectral_radius", "conditioning"),
        seed=1204,
        dt=1.0 / 60.0,
        num_frames=30,
        energy_contract="coupled_smooth",
        dat_enabled=False,
        mesh_params={
            "abd_extents": [0.12, 0.08, 0.08],
            "tet_cells": [3, 2, 2],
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
            "abd_density": 900.0,
            "abd_ortho_k": 5e5,
            "tet_young": 1.5e4,
            "tet_nu": 0.42,
            "tet_density": 700.0,
            "tri_ke": 80.0,
            "tri_ka": 160.0,
            "edge_ke": 2e-3,
            "cloth_density": 0.25,
            "k_stretch": 2e5,
            "k_bend": 0.05,
            "mass_per_len": 0.20,
            "joint_k": 1e5,
            "init_swing_vx": 1.4,
        },
        kinematic_fn="four_way_pendulum_swing",
        snapshot_frames=(0, 5, 10, 15, 20, 26),
        implemented=True,
    ),
    # ======================== Tier 1: Contact & DAT Filter (4) ========================
    SceneManifest(
        scene_id="cnt_bilateral_pinch",
        tier=1,
        group="contact_filter",
        stress_axes=("contact_codim", "dat_stress"),
        seed=1301,
        dt=1.0 / 60.0,
        num_frames=30,
        energy_contract="ipc",
        dat_enabled=True,
        mesh_params={
            "nx": 7,
            "ny": 7,
            "side": 0.14,
            "layers": 3,
            "init_layer_gap": 0.006,       # 3 * d_hat initial inter-layer gap (init_pen == 0)
            "plate_side": 0.26,
            "plate_thickness": 0.02,
            "init_plate_clearance": 0.006, # 3 * d_hat outside outer layers
            "min_total_gap": 0.009,        # 4.5 * d_hat feasible pinch for 3 layers (4 gaps ~ 1.125 d_hat)
        },
        material_params={
            "gravity": 0.0,
            "density": 0.25,
            "tri_ke": 30.0,
            "tri_ka": 60.0,
            "edge_ke": 4e-3,
            "friction": 0.25,
            "d_hat": 0.002,
            "contact_k": 1500.0,
            "barrier_eps": 1e-3,
            "query_radius": 0.02,
            "dat_gamma": 0.85,
        },
        kinematic_fn="bilateral_plate_pinch_hold_release",
        snapshot_frames=(0, 5, 10, 14, 18, 23, 28),
        implemented=True,
    ),
    SceneManifest(
        scene_id="cnt_narrow_slide",
        tier=1,
        group="contact_filter",
        stress_axes=("dat_stress", "contact_codim"),
        seed=1302,
        dt=1.0 / 60.0,
        num_frames=30,
        energy_contract="ipc",
        dat_enabled=True,
        mesh_params={
            "nx": 9,
            "ny": 5,
            "length": 0.20,
            "width": 0.10,
            "slot_half_gap": 0.0018,       # Total slot gap 0.0036 = 1.8 * d_hat (strictly feasible, inside IPC zone)
            "plate_length": 0.60,
            "plate_width": 0.22,
            "plate_thickness": 0.02,
            "init_ripple_amp": 0.00035,    # Mild vertical ripple to trigger normal-vs-tangent coupling
        },
        material_params={
            "gravity": 0.0,
            "density": 0.25,
            "tri_ke": 40.0,
            "tri_ka": 80.0,
            "edge_ke": 5e-3,
            "friction": 0.15,
            "d_hat": 0.002,
            "contact_k": 1500.0,
            "barrier_eps": 1e-3,
            "query_radius": 0.02,
            "dat_gamma": 0.85,
            "pull_speed": 0.45,            # 7.5 mm/frame tangential pull (~4.2x half-gap per frame)
        },
        kinematic_fn="narrow_slot_tangential_pull",
        snapshot_frames=(0, 4, 8, 12, 16, 22, 28),
        implemented=True,
    ),
    SceneManifest(
        scene_id="cnt_rod_cross",
        tier=1,
        group="contact_filter",
        stress_axes=("contact_codim", "nonlinearity"),
        seed=1303,
        dt=1.0 / 60.0,
        num_frames=30,
        energy_contract="ipc_rod_ee",
        dat_enabled=True,
        mesh_params={
            "n_verts_per_rod": 21,
            "length": 0.40,
            "init_half_sep_y": 0.006,      # Initial y separation 0.012 = 6 * d_hat (init_pen == 0)
            "pre_tension_ratio": 0.992,    # Rest length slightly shorter than span -> taut cables
        },
        material_params={
            "gravity": 0.0,
            "k_stretch": 5e3,
            "k_bend": 0.05,
            "mass_per_len": 0.25,
            "d_hat": 0.002,
            "contact_k": 5e4,
            "barrier_eps": 1e-3,
            "friction": 0.0,               # Pure codim-2 EE contact & active-set probe (friction isolated in fric_stick_slip)
            "friction_eps": 0.01,
            "query_radius": 0.025,
            "dat_gamma": 0.85,
            "cross_close_y": 0.014,        # Endpoints pass past y=0 -> forced EE collision, deflection & wrap
            "lateral_sweep": 0.08,         # High-speed lateral sweep forcing rapid EE active-set flips
        },
        kinematic_fn="orthogonal_taut_rod_cross_sweep",
        snapshot_frames=(0, 5, 10, 14, 18, 23, 28),
        implemented=True,
    ),
    SceneManifest(
        scene_id="cnt_layer_pile",
        tier=1,
        group="contact_filter",
        stress_axes=("contact_codim", "friction_viscosity"),
        seed=1304,
        dt=1.0 / 60.0,
        num_frames=50,
        energy_contract="ipc",
        dat_enabled=True,
        mesh_params={
            "nx": 5,
            "ny": 5,
            "layers": 6,
            "side": 0.16,
            "init_layer_gap": 0.0030,
            "plate_side": 0.34,
            "plate_thickness": 0.02,
            "init_plate_clearance": 0.0025,
            "min_total_gap": 0.0148,
        },
        material_params={
            "gravity": 2.0,
            "density": 0.25,
            "tri_ke": 30.0,
            "tri_ka": 60.0,
            "edge_ke": 4e-3,
            "d_hat": 0.002,
            "contact_k": 1500.0,
            "barrier_eps": 1e-3,
            "friction": 0.30,
            "query_radius": 0.009,
            "dat_gamma": 0.85,
            "shear_dx": 0.05,
        },
        kinematic_fn="six_layer_drop_and_shear",
        snapshot_frames=(0, 10, 20, 30, 40, 48),
        implemented=True,
    ),
    # ======================== Tier 1: Friction & Temporal (2) ========================
    SceneManifest(
        scene_id="fric_stick_slip",
        tier=1,
        group="friction_time",
        stress_axes=("friction_viscosity",),
        seed=1401,
        dt=1.0 / 60.0,
        num_frames=60,
        energy_contract="ipc",
        dat_enabled=True,
        mesh_params={
            "nx": 7,
            "ny": 7,
            "side": 0.12,
            "plate_length": 0.50,
            "plate_width": 0.24,
            "plate_thickness": 0.02,
            "gap_high": 0.0052,
            "gap_low": 0.0026,
        },
        material_params={
            "gravity": 9.81,
            "density": 0.25,
            "tri_ke": 35.0,
            "tri_ka": 70.0,
            "edge_ke": 5e-3,
            "d_hat": 0.002,
            "contact_k": 1500.0,
            "barrier_eps": 1e-3,
            "friction": 0.45,
            "query_radius": 0.02,
            "dat_gamma": 0.85,
            "pull_speed": 0.14,
        },
        kinematic_fn="oscillating_normal_stick_slip",
        snapshot_frames=(0, 10, 20, 30, 40, 50),
        implemented=True,
    ),
    SceneManifest(
        scene_id="time_large_dt_coupled",
        tier=1,
        group="friction_time",
        stress_axes=("temporal_regime", "conditioning", "nonlinearity"),
        seed=1403,
        dt=1.0 / 30.0,
        num_frames=25,
        energy_contract="coupled_smooth",
        dat_enabled=False,
        mesh_params={
            "abd_extents": [0.12, 0.08, 0.08],
            "tet_cells": [3, 2, 2],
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
            "abd_density": 1200.0,
            "abd_ortho_k": 2e6,
            "tet_young": 3e4,
            "tet_nu": 0.43,
            "tet_density": 800.0,
            "tri_ke": 120.0,
            "tri_ka": 240.0,
            "edge_ke": 2e-3,
            "cloth_density": 0.25,
            "k_stretch": 5e5,
            "k_bend": 0.05,
            "mass_per_len": 0.20,
            "joint_k": 5e5,
            "init_swing_vx": 1.8,
        },
        kinematic_fn="four_way_large_dt_swing",
        snapshot_frames=(0, 4, 8, 12, 16, 22),
        implemented=True,
    ),
    # ======================== Tier 2: Coupled Manipulation (8) ========================
    SceneManifest(
        scene_id="manip_sheet_insert",
        tier=2,
        group="manip",
        stress_axes=("dat_stress", "nonlinearity", "contact_codim"),
        seed=2001,
        dt=1.0 / 60.0,
        num_frames=120,
        energy_contract="ipc",
        dat_enabled=True,
        mesh_params={
            "nx": 13,
            "ny": 7,
            "length": 0.22,
            "width": 0.10,
            "x_entry": -0.04,
            "x_throat": 0.04,
            "x_exit": 0.30,
            "funnel_half_gap": 0.022,
            "slot_half_gap": 0.0024,
            "block_outer_y": 0.045,
            "block_half_z": 0.11,
            "entry_tilt_deg": 4.5,
        },
        material_params={
            "gravity": 0.0,
            "density": 0.28,
            "tri_ke": 60.0,
            "tri_ka": 120.0,
            "edge_ke": 1.2e-2,
            "d_hat": 0.002,
            "contact_k": 2000.0,
            "barrier_eps": 1e-3,
            "friction": 0.20,
            "query_radius": 0.02,
            "dat_gamma": 0.85,
            "push_distance": 0.22,
        },
        kinematic_fn="angled_chamfer_slot_insert",
        snapshot_frames=(0, 20, 40, 60, 80, 100),
        implemented=True,
    ),
    SceneManifest(
        scene_id="manip_cloth_pinch_lift",
        tier=2,
        group="manip",
        stress_axes=("contact_codim", "friction_viscosity", "dat_stress"),
        seed=2002,
        dt=1.0 / 60.0,
        num_frames=120,
        energy_contract="ipc",
        dat_enabled=True,
        mesh_params={
            "nx": 7,
            "ny": 7,
            "layers": 3,
            "side": 0.22,
            "init_layer_gap": 0.0030,
            "init_plate_clearance": 0.0025,
            "pinch_gap": 0.0082,
        },
        material_params={
            "gravity": 2.0,
            "density": 0.22,
            "tri_ke": 35.0,
            "tri_ka": 70.0,
            "edge_ke": 5e-3,
            "d_hat": 0.002,
            "contact_k": 2000.0,
            "barrier_eps": 1e-3,
            "friction": 0.30,
            "query_radius": 0.009,
            "dat_gamma": 0.85,
            "lift_dy": 0.075,
            "lift_dx": 0.045,
        },
        kinematic_fn="dual_finger_pinch_lift",
        snapshot_frames=(0, 20, 40, 60, 80, 100),
        implemented=True,
    ),
    SceneManifest(
        scene_id="manip_cable_peg_wrap",
        tier=2,
        group="manip",
        stress_axes=("contact_codim", "spectral_radius", "friction_viscosity"),
        seed=2003,
        dt=1.0 / 60.0,
        num_frames=120,
        energy_contract="ipc_rod_ee",
        dat_enabled=True,
        mesh_params={
            "n_verts": 45,
            "length": 0.60,
            "num_pegs": 3,
            "peg_radius": 0.015,
            "peg_centers_xz": [[-0.08, -0.024], [0.02, 0.024], [0.12, -0.024]],
            "init_z": 0.052,
        },
        material_params={
            "gravity": 0.0,
            "k_stretch": 5e4,
            "k_bend": 0.1,
            "mass_per_len": 0.20,
            "d_hat": 0.002,
            "contact_k": 4e4,
            "barrier_eps": 1e-3,
            "friction": 0.35,
            "friction_eps": 0.01,
            "query_radius": 0.025,
            "dat_gamma": 0.85,
        },
        kinematic_fn="three_peg_cable_wrap",
        snapshot_frames=(0, 20, 40, 60, 80, 100),
        implemented=True,
    ),
    SceneManifest(
        scene_id="manip_soft_grasp_rotate",
        tier=2,
        group="manip",
        stress_axes=("nonlinearity", "conditioning", "friction_viscosity"),
        seed=2004,
        dt=1.0 / 60.0,
        num_frames=120,
        energy_contract="ipc",
        dat_enabled=True,
        mesh_params={"tet_cells": [4, 4, 4], "tet_cell_size": 0.03},
        material_params={
            "gravity": 9.81,
            "tet_young": 8e3,
            "tet_nu": 0.48,
            "tet_density": 500.0,
            "d_hat": 0.002,
            "contact_k": 2e4,
            "barrier_eps": 1e-3,
            "friction": 0.50,
            "friction_eps": 0.01,
            "dat_gamma": 0.85,
            "squeeze_frac": 0.10,
            "rotate_deg": 180.0,
        },
        kinematic_fn="grasp_and_rotate_180",
        snapshot_frames=(0, 20, 40, 60, 80, 100),
        implemented=True,
    ),
    SceneManifest(
        scene_id="manip_cloth_fold_drag",
        tier=2,
        group="manip",
        stress_axes=("contact_codim", "spectral_radius", "friction_viscosity"),
        seed=2005,
        dt=1.0 / 60.0,
        num_frames=150,
        energy_contract="ipc",
        dat_enabled=True,
        mesh_params={"nx": 21, "ny": 21, "side": 0.35},
        material_params={"d_hat": 0.002, "contact_k": 1500.0, "friction": 0.30},
        kinematic_fn="table_cloth_fold_drag",
        snapshot_frames=(0, 25, 50, 75, 100, 125),
        implemented=False,
    ),
    SceneManifest(
        scene_id="manip_thin_scoop",
        tier=2,
        group="manip",
        stress_axes=("dat_stress", "nonlinearity", "contact_codim"),
        seed=2006,
        dt=1.0 / 60.0,
        num_frames=120,
        energy_contract="ipc",
        dat_enabled=True,
        mesh_params={"nx": 15, "ny": 11, "length": 0.24, "width": 0.16},
        material_params={"d_hat": 0.002, "contact_k": 2000.0, "friction": 0.25},
        kinematic_fn="beveled_blade_table_scoop",
        snapshot_frames=(0, 20, 40, 60, 80, 100),
        implemented=False,
    ),
    SceneManifest(
        scene_id="manip_adversarial_poke",
        tier=2,
        group="manip",
        stress_axes=("nonlinearity", "dat_stress", "temporal_regime"),
        seed=2007,
        dt=1.0 / 60.0,
        num_frames=120,
        energy_contract="ipc",
        dat_enabled=True,
        mesh_params={"nx": 15, "ny": 15, "side": 0.26},
        material_params={"d_hat": 0.002, "contact_k": 2500.0, "friction": 0.20},
        kinematic_fn="rl_jitter_probe_poke",
        snapshot_frames=(0, 20, 40, 60, 80, 100),
        implemented=False,
    ),
    SceneManifest(
        scene_id="manip_overconstrain_jam",
        tier=2,
        group="manip",
        stress_axes=("dat_stress", "contact_codim", "conditioning"),
        seed=2008,
        dt=1.0 / 60.0,
        num_frames=120,
        energy_contract="ipc",
        dat_enabled=True,
        mesh_params={"nx": 11, "ny": 11, "layers": 4, "side": 0.18},
        material_params={"d_hat": 0.002, "contact_k": 2500.0, "friction": 0.35},
        kinematic_fn="gripper_near_limit_overpress_release",
        snapshot_frames=(0, 20, 40, 60, 80, 100),
        implemented=False,
    ),
)

# ======================== Tier 3: Physically Isolated Holdout (6) ========================
# Structural extrapolations: 2-4x vertex count, 10x stiffness, unseen seeds, 90-deg global rot, 300+ frames.
HOLDOUT_SCENE_MANIFESTS: tuple[SceneManifest, ...] = (
    SceneManifest(
        scene_id="holdout_hetero_beam_extrap",
        tier=3,
        group="holdout",
        stress_axes=("conditioning", "spectral_radius"),
        seed=9101,
        dt=1.0 / 60.0,
        num_frames=300,
        energy_contract="coupled_smooth",
        dat_enabled=False,
        mesh_params={"tet_cells": [24, 3, 3], "tet_cell_size": 0.03, "bands": 8, "global_rot_deg": 90.0},
        material_params={"gravity": 9.81, "band_young": [1e3, 1e10, 1e4, 1e9, 1e5, 1e8, 1e3, 1e10], "tet_nu": 0.44},
        kinematic_fn="cantilever_pinned_left_rot90",
        snapshot_frames=(0, 30, 60, 120, 180, 240, 290),
        implemented=False,
    ),
    SceneManifest(
        scene_id="holdout_bilateral_pinch_5layer",
        tier=3,
        group="holdout",
        stress_axes=("contact_codim", "dat_stress"),
        seed=9102,
        dt=1.0 / 60.0,
        num_frames=300,
        energy_contract="ipc",
        dat_enabled=True,
        mesh_params={"nx": 13, "ny": 13, "layers": 5, "side": 0.20, "global_rot_deg": 90.0},
        material_params={"d_hat": 0.002, "contact_k": 1.5e4, "friction": 0.30},
        kinematic_fn="bilateral_plate_pinch_rot90",
        snapshot_frames=(0, 30, 60, 120, 180, 240, 290),
        implemented=False,
    ),
    SceneManifest(
        scene_id="holdout_narrow_slide_long",
        tier=3,
        group="holdout",
        stress_axes=("dat_stress", "contact_codim"),
        seed=9103,
        dt=1.0 / 60.0,
        num_frames=300,
        energy_contract="ipc",
        dat_enabled=True,
        mesh_params={"nx": 19, "ny": 9, "length": 0.35, "slot_half_gap": 0.0016, "global_rot_deg": 90.0},
        material_params={"d_hat": 0.002, "contact_k": 1.5e4, "pull_speed": 0.70},
        kinematic_fn="narrow_slot_tangential_pull_rot90",
        snapshot_frames=(0, 30, 60, 120, 180, 240, 290),
        implemented=False,
    ),
    SceneManifest(
        scene_id="holdout_rod_cross_dense",
        tier=3,
        group="holdout",
        stress_axes=("contact_codim", "nonlinearity"),
        seed=9104,
        dt=1.0 / 60.0,
        num_frames=300,
        energy_contract="ipc_rod_ee",
        dat_enabled=True,
        mesh_params={"n_verts_per_rod": 45, "length": 0.50, "global_rot_deg": 90.0},
        material_params={"k_stretch": 5e5, "k_bend": 0.2, "d_hat": 0.002, "contact_k": 2.5e4},
        kinematic_fn="orthogonal_taut_rod_cross_sweep_rot90",
        snapshot_frames=(0, 30, 60, 120, 180, 240, 290),
        implemented=False,
    ),
    SceneManifest(
        scene_id="holdout_sheet_insert_hires",
        tier=3,
        group="holdout",
        stress_axes=("dat_stress", "nonlinearity", "contact_codim"),
        seed=9105,
        dt=1.0 / 60.0,
        num_frames=300,
        energy_contract="ipc",
        dat_enabled=True,
        mesh_params={"nx": 25, "ny": 13, "length": 0.28, "width": 0.14, "global_rot_deg": 90.0},
        material_params={"d_hat": 0.002, "contact_k": 2e4, "friction": 0.25},
        kinematic_fn="angled_chamfer_slot_insert_rot90",
        snapshot_frames=(0, 30, 60, 120, 180, 240, 290),
        implemented=False,
    ),
    SceneManifest(
        scene_id="holdout_adversarial_poke_hires",
        tier=3,
        group="holdout",
        stress_axes=("nonlinearity", "dat_stress", "temporal_regime"),
        seed=9106,
        dt=1.0 / 60.0,
        num_frames=300,
        energy_contract="ipc",
        dat_enabled=True,
        mesh_params={"nx": 25, "ny": 25, "side": 0.32, "global_rot_deg": 90.0},
        material_params={"d_hat": 0.002, "contact_k": 2.5e4, "friction": 0.25},
        kinematic_fn="rl_jitter_probe_poke_rot90",
        snapshot_frames=(0, 30, 60, 120, 180, 240, 290),
        implemented=False,
    ),
)

ALL_SCENE_MANIFESTS: dict[str, SceneManifest] = {
    m.scene_id: m for m in (*CORE_SCENE_MANIFESTS, *HOLDOUT_SCENE_MANIFESTS)
}


def get_manifest(scene_id: str, *, allow_holdout: bool = False) -> SceneManifest:
    if scene_id in ALL_SCENE_MANIFESTS:
        m = ALL_SCENE_MANIFESTS[scene_id]
        if m.tier == 3 and not allow_holdout:
            raise PermissionError(
                f"Scene {scene_id!r} belongs to Tier 3 Holdout; pass allow_holdout=True (never enabled in autoresearch)."
            )
        return m
    from .scenes_tier1_extra import EXTENDED_STRESS_MANIFEST_MAP

    if scene_id in EXTENDED_STRESS_MANIFEST_MAP:
        return EXTENDED_STRESS_MANIFEST_MAP[scene_id]
    raise KeyError(f"Unknown bench_v2 scene_id: {scene_id!r}")


def list_manifests(
    *,
    tiers: tuple[int, ...] | None = None,
    implemented_only: bool = True,
    allow_holdout: bool = False,
) -> list[SceneManifest]:
    out: list[SceneManifest] = []
    for m in ALL_SCENE_MANIFESTS.values():
        if m.tier == 3 and not allow_holdout:
            continue
        if tiers is not None and m.tier not in tiers:
            continue
        if implemented_only and not m.implemented:
            continue
        out.append(m)
    return out


def export_manifests(out_dir: Path, *, include_holdout: bool = False, holdout_dir: Path | None = None) -> list[Path]:
    """Write deterministic JSON manifest files; Tier 3 Holdout is kept physically separate."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for m in CORE_SCENE_MANIFESTS:
        p = out_dir / f"{m.scene_id}.json"
        p.write_text(m.to_json(), encoding="utf-8")
        written.append(p)
    if include_holdout:
        h_dir = holdout_dir if holdout_dir is not None else (out_dir.parent / "holdout_manifests_sealed")
        h_dir.mkdir(parents=True, exist_ok=True)
        for m in HOLDOUT_SCENE_MANIFESTS:
            p = h_dir / f"{m.scene_id}.json"
            p.write_text(m.to_json(), encoding="utf-8")
            written.append(p)
    return written


def load_manifest(path: Path) -> SceneManifest:
    data = json.loads(path.read_text(encoding="utf-8"))
    return SceneManifest.from_dict(data)
