"""Extended Tier-1 atomic probes and Extreme Stress/Scale probes for NeDO V2 bench (`bench_v2`).

Implements:
  - 4 remaining Tier-1 atomic probes from `manifest.py`:
      1. `nonlin_buckling_strip` — axial end-compression Euler buckling bifurcation (coupled_smooth)
      2. `nonlin_rod_twist`      — dual-strand codim-2 counter-twist braid with EE IPC + DAT
      3. `cnt_layer_pile`        — 6-layer cloth stack press & lateral Coulomb shear (IPC + DAT)
      4. `fric_stick_slip`       — oscillating normal-load Coulomb stick-slip cycle (IPC + DAT)
  - 2 extreme Stress & Scale probes (`EXTENDED_STRESS_MANIFESTS`):
      5. `extreme_stiff_1e8_coupled` — 4-way ABD+Tet+Cloth+Rod with 1e8:1 Young's jump & nu=0.499
      6. `scale_hires_cloth_tet_10k` — 10,600-vertex coupled Cloth+Tet resolution & speedup probe
"""
from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import torch

from ..config import Material, PhysicsConfig, SolverConfig
from ..energy.tet_hessian import HeterogeneousTetSystem
from ..model import ModelBuilder
from ..physics.abd import ABDSystem
from ..physics.coupled import BodyVertexCoupling, CoupledSystem, VertexSpringCoupling
from ..physics.rod import RodSystem
from ..scenes import _cuboid_tets
from .manifest import SceneManifest
from .problem import BenchProblem, ClothIPCProblem, CoupledSmoothProblem, RodEEIPCProblem
from .scenes_batch1 import _make_cloth_layers_np, _make_watertight_box_np, _smoothstep

TIER1_EXTRA_SCENE_IDS: tuple[str, ...] = (
    "nonlin_buckling_strip",
    "nonlin_rod_twist",
    "cnt_layer_pile",
    "fric_stick_slip",
)

EXTENDED_STRESS_SCENE_IDS: tuple[str, ...] = (
    "extreme_stiff_1e8_coupled",
    "scale_hires_cloth_tet_10k",
)

EXTENDED_STRESS_MANIFESTS: tuple[SceneManifest, ...] = (
    SceneManifest(
        scene_id="extreme_stiff_1e8_coupled",
        tier=2,
        group="stress_scale",
        stress_axes=("conditioning", "spectral_radius", "nonlinearity"),
        seed=2501,
        dt=1.0 / 60.0,
        num_frames=25,
        energy_contract="coupled_smooth",
        dat_enabled=False,
        mesh_params={
            "abd_extents": [0.12, 0.08, 0.08],
            "tet_cells": [6, 2, 2],
            "tet_cell_size": 0.035,
            "bands": 6,
            "cloth_nx": 7,
            "cloth_ny": 5,
            "cloth_lx": 0.22,
            "cloth_wz": 0.14,
            "rod_verts": 13,
            "rod_length": 0.36,
        },
        material_params={
            "gravity": 9.81,
            "abd_density": 1000.0,
            "abd_ortho_k": 5e6,
            # 1e8:1 Young's modulus contrast + near-incompressible nu=0.499 (lam/mu ~ 500)
            "band_young": [1e2, 1e10, 1e3, 1e9, 1e4, 1e10],
            "tet_nu": 0.499,
            "tet_density": 900.0,
            "tri_ke": 2e3,
            "tri_ka": 4e3,
            "edge_ke": 1e-4,
            "cloth_density": 0.25,
            "k_stretch": 1e6,
            "k_bend": 0.05,
            "mass_per_len": 0.20,
            "joint_k": 5e5,
            "init_swing_vx": 1.2,
        },
        kinematic_fn="extreme_1e8_nu0499_4way_swing",
        snapshot_frames=(0, 4, 8, 12, 16, 22),
        implemented=True,
    ),
    SceneManifest(
        scene_id="scale_hires_cloth_tet_10k",
        tier=2,
        group="stress_scale",
        stress_axes=("spectral_radius", "conditioning"),
        seed=2502,
        dt=1.0 / 60.0,
        num_frames=15,
        energy_contract="coupled_smooth",
        dat_enabled=False,
        mesh_params={
            # 85*85 = 7,225 cloth + 15*15*15 = 3,375 tet => 10,600 total vertices
            "cloth_nx": 85,
            "cloth_ny": 85,
            "cloth_side": 0.60,
            "tet_cells": [14, 14, 14],
            "tet_cell_size": 0.015,
            "bands": 3,
        },
        material_params={
            "gravity": 9.81,
            "tri_ke": 200.0,
            "tri_ka": 400.0,
            "edge_ke": 2e-3,
            "cloth_density": 0.25,
            "band_young": [2e4, 2e5, 5e4],
            "tet_nu": 0.43,
            "tet_density": 700.0,
            "joint_k": 2e4,
        },
        kinematic_fn="hires_10k_cloth_tet_drape",
        snapshot_frames=(0, 3, 6, 9, 12),
        implemented=True,
    ),
)

EXTENDED_STRESS_MANIFEST_MAP: dict[str, SceneManifest] = {
    m.scene_id: m for m in EXTENDED_STRESS_MANIFESTS
}


# ---------------------------------------------------------------------------
# 1. nonlin_buckling_strip (Tier 1: Euler Buckling Bifurcation)
# ---------------------------------------------------------------------------


def _build_nonlin_buckling_strip(manifest: SceneManifest, device: torch.device) -> CoupledSmoothProblem:
    mp = manifest.mesh_params
    mat = manifest.material_params
    nx, ny = int(mp["nx"]), int(mp["ny"])
    lx, wz = float(mp["length"]), float(mp["width"])

    v_np, f_np, _ = _make_cloth_layers_np(nx, ny, length_x=lx, width_z=wz, y_levels=[0.0])
    rest = torch.as_tensor(v_np, dtype=torch.float32, device=device)
    faces = torch.as_tensor(f_np, dtype=torch.long, device=device)

    # Pin both clamped short ends (i == 0 and i == nx - 1)
    ids = torch.arange(nx * ny, dtype=torch.long, device=device).reshape(nx, ny)
    left_ids = ids[0, :]
    right_ids = ids[-1, :]
    pinned = torch.zeros(nx * ny, dtype=torch.bool, device=device)
    pinned[left_ids] = True
    pinned[right_ids] = True

    phys = PhysicsConfig(
        dt=manifest.dt,
        gravity=float(mat.get("gravity", 0.0)),
        body_contact_stiffness=0.0,
        cloth_contact_stiffness=0.0,
    )
    material = Material(
        density=float(mat["density"]),
        tri_ke=float(mat["tri_ke"]),
        tri_ka=float(mat["tri_ka"]),
        edge_ke=float(mat["edge_ke"]),
        friction=0.0,
    )
    cloth_model = ModelBuilder(rest, faces, pinned=pinned).build(material, phys)

    # Deterministic small transverse imperfection breaks pitchfork bifurcation symmetry cleanly
    x0 = rest.clone()
    imp = float(mat.get("imperfection_y", 0.0015))
    u_x = (x0[:, 0] + 0.5 * lx) / max(lx, 1e-8)
    x0[:, 1] += imp * torch.sin(math.pi * u_x.clamp(0.0, 1.0))
    x0[pinned] = rest[pinned]

    pin_rest = rest[pinned].clone()
    left_in_pin = (rest[pinned, 0] < 0.0)
    right_in_pin = ~left_in_pin
    half_comp = 0.5 * float(mat.get("compress_frac", 0.25)) * lx
    t_total = manifest.num_frames * manifest.dt

    def pins_fn(t: float) -> torch.Tensor:
        s = _smoothstep(t / max(t_total, 1e-6))
        out = pin_rest.clone()
        out[left_in_pin, 0] = pin_rest[left_in_pin, 0] + s * half_comp
        out[right_in_pin, 0] = pin_rest[right_in_pin, 0] - s * half_comp
        return out

    sys_c = CoupledSystem(
        name=manifest.scene_id,
        dt=manifest.dt,
        device=device,
        cloth_model=cloth_model,
        cloth_x0=x0,
        cloth_v0=torch.zeros_like(x0),
        stiffness_span=float(mat["tri_ke"]) / max(float(mat["edge_ke"]), 1e-12),
        mass_ratio=1.0,
        combination="cloth",
    )
    return CoupledSmoothProblem(manifest=manifest, system=sys_c, pins_fn=pins_fn)


# ---------------------------------------------------------------------------
# 2. nonlin_rod_twist (Tier 1: Dual-Strand Counter-Twist Codim-2 EE IPC)
# ---------------------------------------------------------------------------


def _build_nonlin_rod_twist(manifest: SceneManifest, device: torch.device) -> RodEEIPCProblem:
    mp = manifest.mesh_params
    mat = manifest.material_params
    n_per = int(mp.get("n_verts_per_strand", max(11, int(mp.get("n_verts", 42)) // 2)))
    length = float(mp["length"])
    half_sep = float(mp.get("init_half_sep_z", 0.008))

    xs = np.linspace(-0.5 * length, 0.5 * length, n_per, dtype=np.float64)
    strand_a = np.stack((xs, np.zeros(n_per), np.full(n_per, +half_sep)), axis=-1)
    strand_b = np.stack((xs, np.zeros(n_per), np.full(n_per, -half_sep)), axis=-1)
    rest_np = np.concatenate((strand_a, strand_b), axis=0)
    rest = torch.as_tensor(rest_np, dtype=torch.float32, device=device)

    idx_a = torch.arange(n_per, dtype=torch.long, device=device)
    idx_b = idx_a + n_per
    edges_a = torch.stack((idx_a[:-1], idx_a[1:]), dim=1)
    edges_b = torch.stack((idx_b[:-1], idx_b[1:]), dim=1)
    edges = torch.cat((edges_a, edges_b), dim=0)

    hinges_a = torch.stack((idx_a[:-2], idx_a[1:-1], idx_a[2:]), dim=1)
    hinges_b = torch.stack((idx_b[:-2], idx_b[1:-1], idx_b[2:]), dim=1)
    hinges = torch.cat((hinges_a, hinges_b), dim=0)

    seg_len = (rest[edges[:, 1]] - rest[edges[:, 0]]).norm(dim=-1)
    mass = torch.zeros(2 * n_per, dtype=torch.float32, device=device)
    mpl = float(mat.get("mass_per_len", 0.20))
    mass.index_add_(0, edges[:, 0], 0.5 * mpl * seg_len)
    mass.index_add_(0, edges[:, 1], 0.5 * mpl * seg_len)

    # Pin both ends of each strand so the rigid end-plates can counter-twist them into a braid
    pinned = torch.zeros(2 * n_per, dtype=torch.bool, device=device)
    pin_ids = [0, n_per - 1, n_per, 2 * n_per - 1]
    pinned[pin_ids] = True

    rod = RodSystem(
        rest=rest,
        edges=edges,
        hinges=hinges,
        stretch_stiffness=torch.full((len(edges),), float(mat["k_stretch"]), dtype=torch.float32, device=device),
        bend_stiffness=torch.full((len(hinges),), float(mat["k_bend"]), dtype=torch.float32, device=device),
        mass=mass,
        pinned=pinned,
        dt=manifest.dt,
        gravity=float(mat.get("gravity", 0.0)),
    )

    pin_rest = rest[pinned].clone()  # order: [a_left, a_right, b_left, b_right]
    t_total = manifest.num_frames * manifest.dt
    total_turns = float(mat["turns"])
    axial_pull = float(mat.get("axial_shorten", 0.025))

    def pins_at(t: float) -> torch.Tensor:
        u = _smoothstep(t / max(t_total, 1e-6))
        # Left end twists +theta, right end twists -theta => relative twist = 2*theta = 2*pi*total_turns
        theta = math.pi * total_turns * u
        c, s = math.cos(theta), math.sin(theta)
        out = pin_rest.clone()
        # Rotate (y, z) around X-axis for left end (+theta) and right end (-theta)
        for idx_p, sign_end, sign_z in ((0, -1.0, +1.0), (1, +1.0, +1.0), (2, -1.0, -1.0), (3, +1.0, -1.0)):
            ang_s = s if sign_end < 0.0 else -s
            r_z = sign_z * half_sep
            # Base (y=0, z=r_z) rotated by +/-theta around X: y' = -sin*z, z' = cos*z
            out[idx_p, 0] = pin_rest[idx_p, 0] - sign_end * 0.5 * axial_pull * u
            out[idx_p, 1] = -ang_s * r_z
            out[idx_p, 2] = c * r_z
        return out

    sol_cfg = SolverConfig(
        cuda_graph=False,
        dat=True,
        query_radius=float(mat.get("query_radius", 0.025)),
        dat_gamma=float(mat.get("dat_gamma", 0.85)),
        filter_rings=2,
    )
    return RodEEIPCProblem(
        manifest=manifest,
        rod=rod,
        rod_a_edges=edges_a,
        rod_b_edges=edges_b,
        pins_at=pins_at,
        d_hat=float(mat.get("d_hat", 0.002)),
        contact_k=float(mat.get("contact_k", 3e4)),
        barrier_eps=float(mat.get("barrier_eps", 1e-3)),
        friction=float(mat.get("friction", 0.10)),
        friction_eps=float(mat.get("friction_eps", 0.01)),
        solver_config=sol_cfg,
        initial_positions=rest,
    )


# ---------------------------------------------------------------------------
# 3. cnt_layer_pile (Tier 1: 6-Layer Cloth Drop, Press & Lateral Shear)
# ---------------------------------------------------------------------------


def _build_cnt_layer_pile(manifest: SceneManifest, device: torch.device) -> ClothIPCProblem:
    mp = manifest.mesh_params
    mat = manifest.material_params
    nx, ny = int(mp["nx"]), int(mp["ny"])
    layers = int(mp["layers"])
    side = float(mp["side"])
    lgap = float(mp.get("init_layer_gap", 0.005))
    plate_side = float(mp.get("plate_side", 0.34))
    plate_thick = float(mp.get("plate_thickness", 0.02))
    init_clr = float(mp.get("init_plate_clearance", 0.005))
    min_total_gap = float(mp.get("min_total_gap", 0.018))
    shear_dx = float(mat.get("shear_dx", 0.05))

    # Bottom plate top surface fixed at y = 0.0; 6 layers stacked above y = 0
    y_levels = [init_clr + k * lgap for k in range(layers)]
    y_top_init = y_levels[-1] + init_clr

    v_np, f_np, slices = _make_cloth_layers_np(
        nx, ny, length_x=side, width_z=side, y_levels=y_levels
    )
    # Deterministic sub-cell stagger breaks degenerate vertex-on-vertex / parallel-edge contact kinks
    for k, sl in enumerate(slices):
        v_np[sl, 0] += ((k % 3) - 1) * 0.0037
        v_np[sl, 2] += (((k // 3) % 2) - 0.5) * 0.0041
    rest = torch.as_tensor(v_np, dtype=torch.float32, device=device)
    faces = torch.as_tensor(f_np, dtype=torch.long, device=device)

    d_hat = float(mat["d_hat"])
    cloth_mat = Material(
        density=float(mat.get("density", 0.25)),
        tri_ke=float(mat.get("tri_ke", 30.0)),
        tri_ka=float(mat.get("tri_ka", 60.0)),
        edge_ke=float(mat.get("edge_ke", 4e-3)),
        friction=float(mat["friction"]),
    )
    phys = PhysicsConfig(
        dt=manifest.dt,
        gravity=float(mat.get("gravity", 9.81)),
        body_contact_radius=d_hat,
        body_contact_stiffness=float(mat["contact_k"]),
        cloth_contact_radius=d_hat,
        cloth_contact_stiffness=float(mat["contact_k"]),
        contact_model=manifest.energy_contract,
        barrier_eps=float(mat.get("barrier_eps", 1e-3)),
    )
    sol_cfg = SolverConfig(
        cuda_graph=False,
        dat=True,
        query_radius=float(mat.get("query_radius", 0.02)),
        dat_gamma=float(mat.get("dat_gamma", 0.85)),
    )
    model = ModelBuilder(rest, faces).build(cloth_mat, phys, filter_rings=sol_cfg.filter_rings)

    p_verts_np, p_faces_np = _make_watertight_box_np(
        (plate_side, plate_thick, plate_side), center=(0.0, 0.0, 0.0), subdiv_xz=4
    )
    n_pv = len(p_verts_np)
    base_plate = torch.as_tensor(p_verts_np, dtype=torch.float32, device=device)
    body_faces = torch.as_tensor(
        np.concatenate((p_faces_np, p_faces_np + n_pv), axis=0), dtype=torch.long, device=device
    )
    t_total = manifest.num_frames * manifest.dt

    def body_at(t: float) -> torch.Tensor:
        u = t / max(t_total, 1e-6)
        # Phase 1 [0, 0.45]: press down to min_total_gap; Phase 2 [0.45, 1.0]: hold gap & shear +x
        s_press = _smoothstep(u / 0.45)
        y_top_bot = (1.0 - s_press) * y_top_init + s_press * min_total_gap
        s_shear = _smoothstep((u - 0.45) / 0.55) if u > 0.45 else 0.0
        bot = base_plate.clone()
        bot[:, 1] -= 0.5 * plate_thick
        top = base_plate.clone()
        top[:, 1] += y_top_bot + 0.5 * plate_thick
        top[:, 0] += s_shear * shear_dx
        return torch.cat((bot, top), dim=0)

    def rigid_boxes_fn(b: torch.Tensor) -> list[tuple[np.ndarray, np.ndarray]]:
        bn = b.detach().cpu().numpy().astype(np.float64)
        b0, b1 = bn[:n_pv], bn[n_pv:]
        return [(b0.min(axis=0), b0.max(axis=0)), (b1.min(axis=0), b1.max(axis=0))]

    def slabs_fn(b: torch.Tensor) -> list[tuple[int, float, float]]:
        y_bot_top = float(b[:n_pv, 1].max().item())
        y_top_bot = float(b[n_pv:, 1].min().item())
        return [(1, y_bot_top, +1.0), (1, y_top_bot, -1.0)]

    return ClothIPCProblem(
        manifest=manifest,
        model=model,
        solver_config=sol_cfg,
        body_faces=body_faces,
        body_at=body_at,
        rigid_boxes_fn=rigid_boxes_fn,
        slabs_fn=slabs_fn,
        layer_slices=slices,
        rigid_component_slices=[slice(0, n_pv), slice(n_pv, 2 * n_pv)],
        moving_body=True,
    )


# ---------------------------------------------------------------------------
# 4. fric_stick_slip (Tier 1: Oscillating Normal Load Coulomb Stick-Slip)
# ---------------------------------------------------------------------------


def _build_fric_stick_slip(manifest: SceneManifest, device: torch.device) -> ClothIPCProblem:
    mp = manifest.mesh_params
    mat = manifest.material_params
    nx, ny = int(mp["nx"]), int(mp["ny"])
    side = float(mp["side"])
    plate_lx = float(mp.get("plate_length", 0.50))
    plate_lz = float(mp.get("plate_width", 0.24))
    plate_thick = float(mp.get("plate_thickness", 0.02))
    gap_high = float(mp.get("gap_high", 0.0052))   # Loose: 2.6 * d_hat -> SLIP regime
    gap_low = float(mp.get("gap_low", 0.0026))     # Tight: 1.3 * d_hat -> STICK regime (both plates active!)
    pull_speed = float(mat.get("pull_speed", 0.14))

    v_np, f_np, slices = _make_cloth_layers_np(
        nx, ny, length_x=side, width_z=side, y_levels=[0.5 * gap_high]
    )
    rest = torch.as_tensor(v_np, dtype=torch.float32, device=device)
    faces = torch.as_tensor(f_np, dtype=torch.long, device=device)

    ids = torch.arange(nx * ny, dtype=torch.long, device=device).reshape(nx, ny)
    pinned = torch.zeros(nx * ny, dtype=torch.bool, device=device)
    pinned[ids[-1, :]] = True

    d_hat = float(mat["d_hat"])
    cloth_mat = Material(
        density=float(mat.get("density", 0.25)),
        tri_ke=float(mat.get("tri_ke", 35.0)),
        tri_ka=float(mat.get("tri_ka", 70.0)),
        edge_ke=float(mat.get("edge_ke", 5e-3)),
        friction=float(mat["friction"]),
    )
    phys = PhysicsConfig(
        dt=manifest.dt,
        gravity=float(mat.get("gravity", 9.81)),
        body_contact_radius=d_hat,
        body_contact_stiffness=float(mat["contact_k"]),
        cloth_contact_radius=d_hat,
        cloth_contact_stiffness=float(mat["contact_k"]),
        contact_model=manifest.energy_contract,
        barrier_eps=float(mat.get("barrier_eps", 1e-3)),
    )
    sol_cfg = SolverConfig(
        cuda_graph=False,
        dat=True,
        query_radius=float(mat.get("query_radius", 0.02)),
        dat_gamma=float(mat.get("dat_gamma", 0.85)),
    )
    model = ModelBuilder(rest, faces, pinned=pinned).build(cloth_mat, phys, filter_rings=sol_cfg.filter_rings)

    p_verts_np, p_faces_np = _make_watertight_box_np(
        (plate_lx, plate_thick, plate_lz), center=(0.0, 0.0, 0.0), subdiv_xz=4
    )
    n_pv = len(p_verts_np)
    base_plate = torch.as_tensor(p_verts_np, dtype=torch.float32, device=device)
    body_faces = torch.as_tensor(
        np.concatenate((p_faces_np, p_faces_np + n_pv), axis=0), dtype=torch.long, device=device
    )

    pin_rest = rest[pinned].clone()
    t_total = manifest.num_frames * manifest.dt

    def _gap_at(t: float) -> float:
        # 2 full smooth stick-slip cycles over [0, T]: starts loose, clamps tight, lifts, clamps, lifts
        u = t / max(t_total, 1e-6)
        osc = 0.5 * (1.0 - math.cos(4.0 * math.pi * u))  # 0 at u=0, 1 at u=0.25, 0 at u=0.5, 1 at u=0.75, 0 at u=1
        return (1.0 - osc) * gap_high + osc * gap_low

    def body_at(t: float) -> torch.Tensor:
        g = _gap_at(t)
        bot = base_plate.clone()
        bot[:, 1] -= 0.5 * plate_thick
        top = base_plate.clone()
        top[:, 1] += g + 0.5 * plate_thick
        return torch.cat((bot, top), dim=0)

    def pins_at(t: float) -> torch.Tensor:
        out = pin_rest.clone()
        out[:, 0] += pull_speed * t
        out[:, 1] = 0.5 * _gap_at(t)
        return out

    def rigid_boxes_fn(b: torch.Tensor) -> list[tuple[np.ndarray, np.ndarray]]:
        bn = b.detach().cpu().numpy().astype(np.float64)
        b0, b1 = bn[:n_pv], bn[n_pv:]
        return [(b0.min(axis=0), b0.max(axis=0)), (b1.min(axis=0), b1.max(axis=0))]

    def slabs_fn(b: torch.Tensor) -> list[tuple[int, float, float]]:
        y_bot_top = float(b[:n_pv, 1].max().item())
        y_top_bot = float(b[n_pv:, 1].min().item())
        return [(1, y_bot_top, +1.0), (1, y_top_bot, -1.0)]

    return ClothIPCProblem(
        manifest=manifest,
        model=model,
        solver_config=sol_cfg,
        body_faces=body_faces,
        body_at=body_at,
        pins_at=pins_at,
        rigid_boxes_fn=rigid_boxes_fn,
        slabs_fn=slabs_fn,
        layer_slices=slices,
        rigid_component_slices=[slice(0, n_pv), slice(n_pv, 2 * n_pv)],
        moving_body=True,
    )


# ---------------------------------------------------------------------------
# 5. extreme_stiff_1e8_coupled (Stress Probe: 1e8:1 Young's Jump + nu=0.499)
# ---------------------------------------------------------------------------


def _build_extreme_stiff_1e8_coupled(manifest: SceneManifest, device: torch.device) -> CoupledSmoothProblem:
    mp = manifest.mesh_params
    mat = manifest.material_params

    # 1. Rigid ABD link suspended at y = -rod_length
    rod_len = float(mp["rod_length"])
    ext = np.asarray(mp["abd_extents"], dtype=np.float64)
    abd_mass = float(mat["abd_density"]) * float(np.prod(ext))
    abd_len = float(np.mean(ext))
    abd = ABDSystem(
        lengths=torch.tensor([abd_len], dtype=torch.float32, device=device),
        masses=torch.tensor([abd_mass], dtype=torch.float32, device=device),
        extents=torch.as_tensor(ext[None, :], dtype=torch.float32, device=device),
        kappa=torch.tensor([float(mat["abd_ortho_k"])], dtype=torch.float32, device=device),
        dt=manifest.dt,
        gravity=float(mat["gravity"]),
        dtype=torch.float32,
        device=device,
    )
    abd_center = torch.tensor([[0.0, -rod_len - 0.5 * ext[1], 0.0]], dtype=torch.float32, device=device)
    abd_x0 = abd.rest_positions(abd_center)

    # 2. Extreme 1e8:1 heterogeneous near-incompressible (nu=0.499) Tet beam attached below ABD
    nx_t, ny_t, nz_t = mp["tet_cells"]
    cell = float(mp["tet_cell_size"])
    tet_np, tets_np = _cuboid_tets(nx_t, ny_t, nz_t, cell)
    tet_np[:, 0] -= 0.5 * nx_t * cell
    tet_np[:, 1] += -rod_len - ext[1] - ny_t * cell - 0.004
    tet_np[:, 2] -= 0.5 * nz_t * cell
    tet_rest = torch.as_tensor(tet_np, dtype=torch.float32, device=device)
    tets = torch.as_tensor(tets_np, dtype=torch.long, device=device)

    band_young = np.asarray(mat["band_young"], dtype=np.float64)
    cx = tet_np[tets_np].mean(axis=1)[:, 0]
    x_min = float(tet_np[:, 0].min())
    span_x = max(float(tet_np[:, 0].max() - x_min), 1e-8)
    band_idx = np.clip(np.floor(((cx - x_min) / span_x) * len(band_young)).astype(np.int64), 0, len(band_young) - 1)
    young_per_tet = band_young[band_idx]
    nu = float(mat["tet_nu"])
    mu = torch.as_tensor(young_per_tet / (2.0 * (1.0 + nu)), dtype=torch.float32, device=device)
    lam = torch.as_tensor(young_per_tet * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)), dtype=torch.float32, device=device) + mu
    tet = HeterogeneousTetSystem(
        rest=tet_rest,
        tets=tets,
        tet_mu=mu,
        tet_lam=lam,
        tet_density=torch.full((len(tets),), float(mat["tet_density"]), dtype=torch.float32, device=device),
        pinned=torch.zeros(len(tet_rest), dtype=torch.bool, device=device),
        dt=manifest.dt,
        gravity=float(mat["gravity"]),
    )

    # 3. Membrane-locked Cloth banner attached to +x face of ABD
    cnx, cny = int(mp["cloth_nx"]), int(mp["cloth_ny"])
    clx, cwz = float(mp["cloth_lx"]), float(mp["cloth_wz"])
    cv_np, cf_np, _ = _make_cloth_layers_np(cnx, cny, length_x=clx, width_z=cwz, y_levels=[0.0])
    cv_np[:, 0] += 0.5 * ext[0] + 0.5 * clx + 0.004
    cv_np[:, 1] += -rod_len - 0.5 * ext[1]
    c_rest = torch.as_tensor(cv_np, dtype=torch.float32, device=device)
    c_faces = torch.as_tensor(cf_np, dtype=torch.long, device=device)
    phys = PhysicsConfig(dt=manifest.dt, gravity=float(mat["gravity"]), body_contact_stiffness=0.0, cloth_contact_stiffness=0.0)
    cmaterial = Material(
        density=float(mat["cloth_density"]),
        tri_ke=float(mat["tri_ke"]),
        tri_ka=float(mat["tri_ka"]),
        edge_ke=float(mat["edge_ke"]),
        friction=0.0,
    )
    cloth_model = ModelBuilder(c_rest, c_faces).build(cmaterial, phys)

    # 4. Stiff 1D suspension Rod from origin
    n_rod = int(mp["rod_verts"])
    ys = np.linspace(0.0, -rod_len, n_rod, dtype=np.float64)
    rod_np = np.stack((np.zeros_like(ys), ys, np.zeros_like(ys)), axis=-1)
    rod_rest = torch.as_tensor(rod_np, dtype=torch.float32, device=device)
    r_idx = torch.arange(n_rod, dtype=torch.long, device=device)
    r_edges = torch.stack((r_idx[:-1], r_idx[1:]), dim=1)
    r_hinges = torch.stack((r_idx[:-2], r_idx[1:-1], r_idx[2:]), dim=1)
    r_seglen = (rod_rest[r_edges[:, 1]] - rod_rest[r_edges[:, 0]]).norm(dim=-1)
    r_mass = torch.zeros(n_rod, dtype=torch.float32, device=device)
    mpl = float(mat["mass_per_len"])
    r_mass.index_add_(0, r_edges[:, 0], 0.5 * mpl * r_seglen)
    r_mass.index_add_(0, r_edges[:, 1], 0.5 * mpl * r_seglen)
    r_pinned = torch.zeros(n_rod, dtype=torch.bool, device=device)
    r_pinned[0] = True
    rod = RodSystem(
        rest=rod_rest,
        edges=r_edges,
        hinges=r_hinges,
        stretch_stiffness=torch.full((len(r_edges),), float(mat["k_stretch"]), dtype=torch.float32, device=device),
        bend_stiffness=torch.full((len(r_hinges),), float(mat["k_bend"]), dtype=torch.float32, device=device),
        mass=r_mass,
        pinned=r_pinned,
        dt=manifest.dt,
        gravity=float(mat["gravity"]),
    )

    vx_tip = float(mat["init_swing_vx"])
    scale_v = vx_tip / max(rod_len, 1e-6)
    abd_v0 = torch.zeros_like(abd_x0)
    abd_v0[:, 0] = (-abd_x0[:, 1]) * scale_v
    tet_v0 = torch.zeros_like(tet_rest)
    tet_v0[:, 0] = (-tet_rest[:, 1]) * scale_v
    cloth_v0 = torch.zeros_like(cloth_model.rest)
    cloth_v0[:, 0] = (-cloth_model.rest[:, 1]) * scale_v
    rod_v0 = torch.zeros_like(rod_rest)
    rod_v0[:, 0] = (-rod_rest[:, 1]) * scale_v
    rod_v0[r_pinned] = 0.0

    off_tet = 4
    off_cloth = off_tet + len(tet_rest)
    off_rod = off_cloth + len(cloth_model.rest)

    center_np = abd_center[0].cpu().numpy()
    tet_top_ids = torch.as_tensor(tet_np[:, 1] >= tet_np[:, 1].max() - 1e-6, device=device).nonzero().flatten()
    cloth_left_ids = torch.as_tensor(cv_np[:, 0] <= cv_np[:, 0].min() + 1e-6, device=device).nonzero().flatten()
    rod_tip_id = torch.tensor([n_rod - 1], dtype=torch.long, device=device)

    v_ids = torch.cat((off_tet + tet_top_ids, off_cloth + cloth_left_ids, off_rod + rod_tip_id), dim=0)
    world_pts = torch.cat((tet_rest[tet_top_ids], cloth_model.rest[cloth_left_ids], rod_rest[rod_tip_id]), dim=0)
    local_anchors = world_pts - torch.as_tensor(center_np, dtype=torch.float32, device=device)[None, :]
    jk = float(mat["joint_k"])
    bv_coupling = BodyVertexCoupling(
        body_idx=torch.zeros(len(v_ids), dtype=torch.long, device=device),
        local_a=local_anchors,
        vertex_idx=v_ids,
        stiffness=torch.full((len(v_ids),), jk, dtype=torch.float32, device=device),
    )

    tet_side_id = int(torch.as_tensor(tet_np[:, 0]).argmax().item())
    cloth_corner_id = int(cny - 1)
    vs_coupling = VertexSpringCoupling(
        vertex_a=torch.tensor([off_tet + tet_side_id], dtype=torch.long, device=device),
        vertex_b=torch.tensor([off_cloth + cloth_corner_id], dtype=torch.long, device=device),
        stiffness=torch.tensor([0.05 * jk], dtype=torch.float32, device=device),
    )

    sys_c = CoupledSystem(
        name=manifest.scene_id,
        dt=manifest.dt,
        device=device,
        abd=abd,
        abd_x0=abd_x0,
        abd_v0=abd_v0,
        tet=tet,
        tet_x0=tet_rest,
        tet_v0=tet_v0,
        cloth_model=cloth_model,
        cloth_x0=cloth_model.rest.clone(),
        cloth_v0=cloth_v0,
        rod=rod,
        rod_x0=rod_rest,
        rod_v0=rod_v0,
        body_vertex_couplings=[bv_coupling],
        vertex_spring_couplings=[vs_coupling],
        stiffness_span=float(band_young.max() / band_young.min()),
        mass_ratio=max(abd_mass / float(cloth_model.vertex_mass.mean().item()), 1.0),
        combination="4way_1e8",
    )
    return CoupledSmoothProblem(manifest=manifest, system=sys_c)


# ---------------------------------------------------------------------------
# 6. scale_hires_cloth_tet_10k (Scale Probe: 10,600-Vertex Coupled Cloth+Tet)
# ---------------------------------------------------------------------------


def _build_scale_hires_cloth_tet_10k(manifest: SceneManifest, device: torch.device) -> CoupledSmoothProblem:
    mp = manifest.mesh_params
    mat = manifest.material_params

    # 1. Hi-res 14x14x14 volumetric Tet payload (15^3 = 3,375 verts, 13,720 tets)
    nx_t, ny_t, nz_t = mp["tet_cells"]
    cell = float(mp["tet_cell_size"])
    tet_np, tets_np = _cuboid_tets(nx_t, ny_t, nz_t, cell)
    tet_np[:, 0] -= 0.5 * nx_t * cell
    tet_np[:, 1] -= ny_t * cell + 0.008  # hangs just underneath cloth sheet center
    tet_np[:, 2] -= 0.5 * nz_t * cell
    tet_rest = torch.as_tensor(tet_np, dtype=torch.float32, device=device)
    tets = torch.as_tensor(tets_np, dtype=torch.long, device=device)

    band_young = np.asarray(mat["band_young"], dtype=np.float64)
    cx = tet_np[tets_np].mean(axis=1)[:, 0]
    x_min = float(tet_np[:, 0].min())
    span_x = max(float(tet_np[:, 0].max() - x_min), 1e-8)
    band_idx = np.clip(np.floor(((cx - x_min) / span_x) * len(band_young)).astype(np.int64), 0, len(band_young) - 1)
    young_per_tet = band_young[band_idx]
    nu = float(mat["tet_nu"])
    mu = torch.as_tensor(young_per_tet / (2.0 * (1.0 + nu)), dtype=torch.float32, device=device)
    lam = torch.as_tensor(young_per_tet * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)), dtype=torch.float32, device=device) + mu
    tet = HeterogeneousTetSystem(
        rest=tet_rest,
        tets=tets,
        tet_mu=mu,
        tet_lam=lam,
        tet_density=torch.full((len(tets),), float(mat["tet_density"]), dtype=torch.float32, device=device),
        pinned=torch.zeros(len(tet_rest), dtype=torch.bool, device=device),
        dt=manifest.dt,
        gravity=float(mat["gravity"]),
    )

    # 2. Hi-res 85x85 Cloth sheet (7,225 verts, 14,112 tris) pinned along 2 corners at z = -side/2
    cnx, cny = int(mp["cloth_nx"]), int(mp["cloth_ny"])
    side = float(mp["cloth_side"])
    cv_np, cf_np, _ = _make_cloth_layers_np(cnx, cny, length_x=side, width_z=side, y_levels=[0.0])
    c_rest = torch.as_tensor(cv_np, dtype=torch.float32, device=device)
    c_faces = torch.as_tensor(cf_np, dtype=torch.long, device=device)

    c_pinned = torch.zeros(len(cv_np), dtype=torch.bool, device=device)
    c_ids = torch.arange(cnx * cny, dtype=torch.long, device=device).reshape(cnx, cny)
    # Pin 4 small corner patches (3x3 nodes each) so the 10k hammock supports the heavy tet payload cleanly
    c_pinned[c_ids[:3, :3].reshape(-1)] = True
    c_pinned[c_ids[-3:, :3].reshape(-1)] = True
    c_pinned[c_ids[:3, -3:].reshape(-1)] = True
    c_pinned[c_ids[-3:, -3:].reshape(-1)] = True

    phys = PhysicsConfig(dt=manifest.dt, gravity=float(mat["gravity"]), body_contact_stiffness=0.0, cloth_contact_stiffness=0.0)
    cmaterial = Material(
        density=float(mat["cloth_density"]),
        tri_ke=float(mat["tri_ke"]),
        tri_ka=float(mat["tri_ka"]),
        edge_ke=float(mat["edge_ke"]),
        friction=0.0,
    )
    cloth_model = ModelBuilder(c_rest, c_faces, pinned=c_pinned).build(cmaterial, phys)

    # Tether a 5x5 grid on the top face of the tet block to matching nearest cloth vertices
    # Global offsets in CoupledSystem: [tet, cloth]
    off_cloth = len(tet_rest)
    tet_top_mask = tet_np[:, 1] >= tet_np[:, 1].max() - 1e-6
    tet_top_idx = np.nonzero(tet_top_mask)[0]
    # Subsample 25 evenly spaced top-face tet vertices
    stride = max(1, len(tet_top_idx) // 25)
    chosen_tet = tet_top_idx[::stride][:25]
    tet_pts_xz = tet_np[chosen_tet][:, [0, 2]]
    cloth_pts_xz = cv_np[:, [0, 2]]
    d2 = ((tet_pts_xz[:, None, :] - cloth_pts_xz[None, :, :]) ** 2).sum(axis=-1)
    chosen_cloth = np.argmin(d2, axis=1)

    rest_lens = np.linalg.norm(tet_np[chosen_tet] - cv_np[chosen_cloth], axis=-1)
    vs_coupling = VertexSpringCoupling(
        vertex_a=torch.as_tensor(chosen_tet, dtype=torch.long, device=device),
        vertex_b=torch.as_tensor(off_cloth + chosen_cloth, dtype=torch.long, device=device),
        stiffness=torch.full((len(chosen_tet),), float(mat["joint_k"]), dtype=torch.float32, device=device),
        rest_length=torch.as_tensor(rest_lens, dtype=torch.float32, device=device),
    )

    sys_c = CoupledSystem(
        name=manifest.scene_id,
        dt=manifest.dt,
        device=device,
        tet=tet,
        tet_x0=tet_rest,
        tet_v0=torch.zeros_like(tet_rest),
        cloth_model=cloth_model,
        cloth_x0=cloth_model.rest.clone(),
        cloth_v0=torch.zeros_like(cloth_model.rest),
        vertex_spring_couplings=[vs_coupling],
        stiffness_span=float(band_young.max()) / max(float(mat["edge_ke"]), 1e-3),
        mass_ratio=max(float(tet.vertex_mass.mean().item()) / max(float(cloth_model.vertex_mass.mean().item()), 1e-8), 1.0),
        combination="cloth+tet_10k",
    )
    return CoupledSmoothProblem(manifest=manifest, system=sys_c)


TIER1_EXTRA_BUILDERS: dict[str, Callable[[SceneManifest, torch.device], BenchProblem]] = {
    "nonlin_buckling_strip": _build_nonlin_buckling_strip,
    "nonlin_rod_twist": _build_nonlin_rod_twist,
    "cnt_layer_pile": _build_cnt_layer_pile,
    "fric_stick_slip": _build_fric_stick_slip,
    "extreme_stiff_1e8_coupled": _build_extreme_stiff_1e8_coupled,
    "scale_hires_cloth_tet_10k": _build_scale_hires_cloth_tet_10k,
}


def build_tier1_extra_scene(manifest: SceneManifest, device: torch.device) -> BenchProblem:
    fn = TIER1_EXTRA_BUILDERS[manifest.scene_id]
    return fn(manifest, device)
