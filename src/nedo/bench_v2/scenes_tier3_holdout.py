"""Tier-3 Physically Isolated Sealed Holdout scenes (6 x 300f) for NeDO V2 (`bench_v2`).

Implements all 6 structural-extrapolation holdout scenes registered in `manifest.py`:
  1. `holdout_hetero_beam_extrap`    — 24x3x3 heterogeneous tet beam (1e7:1 jump, nu=0.44, 90deg rot, 300f)
  2. `holdout_bilateral_pinch_5layer`— 5-layer 13x13 cloth stack multi-cycle pinch & shear (90deg rot, 300f, IPC+DAT)
  3. `holdout_narrow_slide_long`     — 19x9 cloth 3.5m high-speed narrow-slot pull (90deg rot, 300f, IPC+DAT)
  4. `holdout_rod_cross_dense`       — 2x45-vert stiff (5e5) codim-2 rod crossing & sweep (90deg rot, 300f, IPC+DAT)
  5. `holdout_sheet_insert_hires`    — 25x13 sheet chamfered slot insert & retract (90deg rot, 300f, IPC+DAT)
  6. `holdout_adversarial_poke_hires`— 25x25 clamped membrane multi-cycle RL-jitter poke (90deg rot, 300f, IPC+DAT)

Strictly gated behind `allow_holdout=True` in `get_manifest` / `build_scene` / `unified.py`.
NEVER read or evaluated by default autoresearch loops.
"""
from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import torch

from ..config import Material, PhysicsConfig, SolverConfig
from ..energy.tet_hessian import HeterogeneousTetSystem
from ..model import ModelBuilder
from ..physics.coupled import CoupledSystem
from ..physics.rod import RodSystem
from ..scenes import _cuboid_tets
from .manifest import HOLDOUT_SCENE_MANIFESTS, SceneManifest
from .penetration import PenetrationReport
from .problem import BenchProblem, ClothIPCProblem, CoupledSmoothProblem, RodEEIPCProblem
from .scenes_batch1 import _make_cloth_layers_np, _make_watertight_box_np, _smoothstep
from .scenes_tier2_manip import ChamferSlotClothIPCProblem, _make_extruded_chamfer_block_np
from .scenes_tier2_wave2 import _rot_y_matrix, build_adversarial_poke_problem

TIER3_HOLDOUT_SCENE_IDS: tuple[str, ...] = tuple(m.scene_id for m in HOLDOUT_SCENE_MANIFESTS)


def _make_watertight_box_subdiv_np(
    extents: tuple[float, float, float],
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    *,
    subdiv_x: int = 4,
    subdiv_z: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Closed outward-oriented watertight box with independent X/Z subdivisions for long slots."""
    sx, sy, sz = (float(extents[0]), float(extents[1]), float(extents[2]))
    cx, cy, cz = (float(center[0]), float(center[1]), float(center[2]))
    nx = max(1, int(subdiv_x))
    nz = max(1, int(subdiv_z))
    xs = np.linspace(-0.5 * sx, 0.5 * sx, nx + 1) + cx
    zs = np.linspace(-0.5 * sz, 0.5 * sz, nz + 1) + cz
    y_bot = cy - 0.5 * sy
    y_top = cy + 0.5 * sy

    gx, gz = np.meshgrid(xs, zs, indexing="ij")
    top_v = np.stack((gx, np.full_like(gx, y_top), gz), axis=-1).reshape(-1, 3)
    bot_v = np.stack((gx, np.full_like(gx, y_bot), gz), axis=-1).reshape(-1, 3)
    verts = np.concatenate((top_v, bot_v), axis=0)

    n_grid = (nx + 1) * (nz + 1)
    top_id = np.arange(n_grid, dtype=np.int64).reshape(nx + 1, nz + 1)
    bot_id = top_id + n_grid

    faces: list[tuple[int, int, int]] = []
    for i in range(nx):
        for j in range(nz):
            a, b, c, d = top_id[i, j], top_id[i, j + 1], top_id[i + 1, j + 1], top_id[i + 1, j]
            faces.append((int(a), int(b), int(c)))
            faces.append((int(a), int(c), int(d)))
            a2, b2, c2, d2 = bot_id[i, j], bot_id[i, j + 1], bot_id[i + 1, j + 1], bot_id[i + 1, j]
            faces.append((int(a2), int(c2), int(b2)))
            faces.append((int(a2), int(d2), int(c2)))
    for j in range(nz):
        t0, t1 = int(top_id[0, j]), int(top_id[0, j + 1])
        b0, b1 = int(bot_id[0, j]), int(bot_id[0, j + 1])
        faces.append((t0, b0, b1))
        faces.append((t0, b1, t1))
        t0, t1 = int(top_id[nx, j]), int(top_id[nx, j + 1])
        b0, b1 = int(bot_id[nx, j]), int(bot_id[nx, j + 1])
        faces.append((t0, t1, b1))
        faces.append((t0, b1, b0))
    for i in range(nx):
        t0, t1 = int(top_id[i, 0]), int(top_id[i + 1, 0])
        b0, b1 = int(bot_id[i, 0]), int(bot_id[i + 1, 0])
        faces.append((t0, t1, b1))
        faces.append((t0, b1, b0))
        t0, t1 = int(top_id[i, nz]), int(top_id[i + 1, nz])
        b0, b1 = int(bot_id[i, nz]), int(bot_id[i + 1, nz])
        faces.append((t0, b0, b1))
        faces.append((t0, b1, t1))

    return verts.astype(np.float64), np.asarray(faces, dtype=np.int64)


# ---------------------------------------------------------------------------
# 1. holdout_hetero_beam_extrap (24x3x3 Tet Beam, 1e7:1 Jump, 90deg Rot, 300f)
# ---------------------------------------------------------------------------


def _build_holdout_hetero_beam_extrap(manifest: SceneManifest, device: torch.device) -> CoupledSmoothProblem:
    mp = manifest.mesh_params
    mat = manifest.material_params
    nx, ny, nz = mp["tet_cells"]
    cell = float(mp["tet_cell_size"])
    rot_y = _rot_y_matrix(float(mp.get("global_rot_deg", 90.0)))

    rest_local, tets_np = _cuboid_tets(nx, ny, nz, cell)
    pinned_np = rest_local[:, 0] <= 1e-6

    band_young = np.asarray(mat["band_young"], dtype=np.float64)
    cx = rest_local[tets_np].mean(axis=1)[:, 0]
    band_idx = np.clip(
        np.floor((cx / max(nx * cell, 1e-8)) * len(band_young)).astype(np.int64),
        0,
        len(band_young) - 1,
    )
    young_per_tet = band_young[band_idx]
    nu = float(mat["tet_nu"])
    mu = torch.as_tensor(young_per_tet / (2.0 * (1.0 + nu)), dtype=torch.float32, device=device)
    lam = torch.as_tensor(young_per_tet * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)), dtype=torch.float32, device=device) + mu

    rest_world = rest_local @ rot_y.T
    rest = torch.as_tensor(rest_world, dtype=torch.float32, device=device)
    tets = torch.as_tensor(tets_np, dtype=torch.long, device=device)
    pinned = torch.as_tensor(pinned_np, dtype=torch.bool, device=device)

    tet = HeterogeneousTetSystem(
        rest=rest,
        tets=tets,
        tet_mu=mu,
        tet_lam=lam,
        tet_density=torch.full((len(tets),), float(mat.get("tet_density", 1000.0)), dtype=torch.float32, device=device),
        pinned=pinned,
        dt=manifest.dt,
        gravity=float(mat["gravity"]),
    )

    x_frac = torch.as_tensor(np.clip(rest_local[:, 0] / max(nx * cell, 1e-8), 0.0, 1.0), dtype=torch.float32, device=device)
    v0 = torch.zeros_like(rest)
    v0[:, 1] = float(mat.get("tip_vel_y", -0.35)) * x_frac
    v0[pinned] = 0.0

    sys_c = CoupledSystem(
        name=manifest.scene_id,
        dt=manifest.dt,
        device=device,
        tet=tet,
        tet_x0=rest.clone(),
        tet_v0=v0,
        stiffness_span=float(band_young.max() / band_young.min()),
        mass_ratio=1.0,
        combination="tet",
    )
    return CoupledSmoothProblem(manifest=manifest, system=sys_c)


# ---------------------------------------------------------------------------
# 2. holdout_bilateral_pinch_5layer (5-Layer 13x13 Pinch & Shear, 90deg, 300f)
# ---------------------------------------------------------------------------


def _build_holdout_bilateral_pinch_5layer(manifest: SceneManifest, device: torch.device) -> ClothIPCProblem:
    mp = manifest.mesh_params
    mat = manifest.material_params
    nx, ny = int(mp["nx"]), int(mp["ny"])
    layers = int(mp["layers"])
    side = float(mp["side"])
    rot_y = _rot_y_matrix(float(mp.get("global_rot_deg", 90.0)))

    lgap = float(mp.get("init_layer_gap", 0.0032))
    init_clr = float(mp.get("init_plate_clearance", 0.0028))
    plate_side = float(mp.get("plate_side", 0.34))
    plate_thick = float(mp.get("plate_thickness", 0.02))
    # 6 interfaces across 5 layers -> 11.95 mm = 5.975 * d_hat (< 6*d_hat guarantees all 6 interfaces engage)
    min_total_gap = float(mp.get("min_total_gap", 0.01195))
    shear_amp = float(mat.get("shear_dx", 0.032))

    y_levels = [(k - 0.5 * (layers - 1)) * lgap for k in range(layers)]
    hg0 = 0.5 * (layers - 1) * lgap + init_clr
    hg_min = 0.5 * min_total_gap

    v_np, f_np, slices = _make_cloth_layers_np(nx, ny, length_x=side, width_z=side, y_levels=y_levels)
    for k, sl in enumerate(slices):
        v_np[sl, 0] += ((k % 3) - 1) * 0.0031
        v_np[sl, 2] += (((k // 2) % 2) - 0.5) * 0.0037
    v_np = v_np @ rot_y.T
    rest = torch.as_tensor(v_np, dtype=torch.float32, device=device)
    faces = torch.as_tensor(f_np, dtype=torch.long, device=device)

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
        gravity=float(mat.get("gravity", 0.0)),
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
        query_radius=float(mat.get("query_radius", 0.007)),
        dat_gamma=float(mat.get("dat_gamma", 0.85)),
    )
    model = ModelBuilder(rest, faces).build(cloth_mat, phys, filter_rings=sol_cfg.filter_rings)

    p_v, p_f = _make_watertight_box_np((plate_side, plate_thick, plate_side), center=(0.0, 0.0, 0.0), subdiv_xz=4)
    p_v = p_v @ rot_y.T
    n_pv = len(p_v)
    base_plate = torch.as_tensor(p_v, dtype=torch.float32, device=device)
    body_faces = torch.as_tensor(
        np.concatenate((p_f, p_f + n_pv), axis=0), dtype=torch.long, device=device
    )

    shear_dir = torch.as_tensor(rot_y @ np.array([1.0, 0.0, 0.0], dtype=np.float64), dtype=torch.float32, device=device)
    t_total = manifest.num_frames * manifest.dt

    def body_at(t: float) -> torch.Tensor:
        u = max(0.0, min(1.0, t / max(t_total, 1e-6)))
        # 2 full pinch-hold-shear-release cycles over 300 frames
        u_cyc = (2.0 * u) % 1.0 if u < 1.0 else 1.0
        if u_cyc <= 0.35:
            s = _smoothstep(u_cyc / 0.35)
            hg = (1.0 - s) * hg0 + s * hg_min
            sh = 0.0
        elif u_cyc <= 0.72:
            s = _smoothstep((u_cyc - 0.35) / 0.37)
            hg = hg_min
            sh = s * shear_amp
        else:
            s = _smoothstep((u_cyc - 0.72) / 0.28)
            hg = (1.0 - s) * hg_min + s * (hg_min + 0.55 * (hg0 - hg_min))
            sh = (1.0 - s) * shear_amp

        bot = base_plate.clone()
        bot[:, 1] -= hg + 0.5 * plate_thick
        top = base_plate.clone()
        top[:, 1] += hg + 0.5 * plate_thick
        top = top + sh * shear_dir[None, :]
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
# 3. holdout_narrow_slide_long (19x9 Long High-Speed Narrow Slide, 90deg, 300f)
# ---------------------------------------------------------------------------


def _build_holdout_narrow_slide_long(manifest: SceneManifest, device: torch.device) -> ClothIPCProblem:
    mp = manifest.mesh_params
    mat = manifest.material_params
    nx, ny = int(mp["nx"]), int(mp["ny"])
    lx = float(mp["length"])
    wz = float(mp.get("width", 0.16))
    hg = float(mp["slot_half_gap"])
    rot_y = _rot_y_matrix(float(mp.get("global_rot_deg", 90.0)))
    ripple_amp = float(mp.get("init_ripple_amp", 0.00030))
    pull_speed = float(mat["pull_speed"])

    v_local, f_np, slices = _make_cloth_layers_np(
        nx, ny, length_x=lx, width_z=wz, y_levels=[0.0], ripple_amp=ripple_amp
    )
    v_world = v_local @ rot_y.T
    rest = torch.as_tensor(v_world, dtype=torch.float32, device=device)
    faces = torch.as_tensor(f_np, dtype=torch.long, device=device)

    ids = torch.arange(nx * ny, dtype=torch.long, device=device).reshape(nx, ny)
    pinned = torch.zeros(nx * ny, dtype=torch.bool, device=device)
    pinned[ids[-1, :]] = True

    d_hat = float(mat["d_hat"])
    cloth_mat = Material(
        density=float(mat.get("density", 0.25)),
        tri_ke=float(mat.get("tri_ke", 50.0)),
        tri_ka=float(mat.get("tri_ka", 100.0)),
        edge_ke=float(mat.get("edge_ke", 5e-3)),
        friction=float(mat.get("friction", 0.18)),
    )
    phys = PhysicsConfig(
        dt=manifest.dt,
        gravity=float(mat.get("gravity", 0.0)),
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
        query_radius=float(mat.get("query_radius", 0.015)),
        dat_gamma=float(mat.get("dat_gamma", 0.85)),
    )
    model = ModelBuilder(rest, faces, pinned=pinned).build(cloth_mat, phys, filter_rings=sol_cfg.filter_rings)

    # Long static slot runway along rotated +x (world -z under R_y(90deg)) covering all 3.5 m of pull travel
    t_total = manifest.num_frames * manifest.dt
    travel = pull_speed * t_total
    plate_lx = travel + lx + 0.70
    plate_lz = wz + 0.18
    plate_thick = 0.02
    x_center_local = 0.5 * travel
    p_v, p_f = _make_watertight_box_subdiv_np(
        (plate_lx, plate_thick, plate_lz),
        center=(x_center_local, 0.0, 0.0),
        subdiv_x=24,
        subdiv_z=3,
    )
    p_v = p_v @ rot_y.T
    n_pv = len(p_v)
    base_plate = torch.as_tensor(p_v, dtype=torch.float32, device=device)
    bot = base_plate.clone()
    bot[:, 1] -= hg + 0.5 * plate_thick
    top = base_plate.clone()
    top[:, 1] += hg + 0.5 * plate_thick
    static_body = torch.cat((bot, top), dim=0)
    body_faces = torch.as_tensor(
        np.concatenate((p_f, p_f + n_pv), axis=0), dtype=torch.long, device=device
    )

    pin_rest = rest[pinned].clone()
    pin_rest[:, 1] = 0.0
    pull_dir = torch.as_tensor(rot_y @ np.array([1.0, 0.0, 0.0], dtype=np.float64), dtype=torch.float32, device=device)

    def body_at(_t: float) -> torch.Tensor:
        return static_body.clone()

    def pins_at(t: float) -> torch.Tensor:
        return pin_rest + (pull_speed * t) * pull_dir[None, :]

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
        moving_body=False,
    )


# ---------------------------------------------------------------------------
# 4. holdout_rod_cross_dense (2x45 Stiff Codim-2 Rod Cross, 90deg, 300f)
# ---------------------------------------------------------------------------


def _build_holdout_rod_cross_dense(manifest: SceneManifest, device: torch.device) -> RodEEIPCProblem:
    mp = manifest.mesh_params
    mat = manifest.material_params
    n_per = int(mp["n_verts_per_rod"])
    length = float(mp["length"])
    half_y = float(mp.get("init_half_sep_y", 0.006))
    pre_tension = float(mp.get("pre_tension_ratio", 0.999))
    rot_y = _rot_y_matrix(float(mp.get("global_rot_deg", 90.0)))

    s = np.linspace(-0.5 * length, 0.5 * length, n_per)
    rod_a = np.stack((s, np.full(n_per, +half_y), np.zeros(n_per)), axis=-1)
    rod_b = np.stack((np.zeros(n_per), np.full(n_per, -half_y), s), axis=-1)
    rest_local = np.concatenate((rod_a, rod_b), axis=0)
    rest_world = rest_local @ rot_y.T
    rest = torch.as_tensor(rest_world, dtype=torch.float32, device=device)

    rest_unstretched_local = rest_local.copy()
    rest_unstretched_local[:n_per, 0] *= pre_tension
    rest_unstretched_local[n_per:, 2] *= pre_tension
    rest_unstretched = torch.as_tensor(rest_unstretched_local @ rot_y.T, dtype=torch.float32, device=device)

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
    mpl = float(mat.get("mass_per_len", 0.25))
    mass.index_add_(0, edges[:, 0], 0.5 * mpl * seg_len)
    mass.index_add_(0, edges[:, 1], 0.5 * mpl * seg_len)

    pinned = torch.zeros(2 * n_per, dtype=torch.bool, device=device)
    pin_ids = [0, n_per - 1, n_per, 2 * n_per - 1]
    pinned[pin_ids] = True

    rod = RodSystem(
        rest=rest_unstretched,
        edges=edges,
        hinges=hinges,
        stretch_stiffness=torch.full((len(edges),), float(mat["k_stretch"]), dtype=torch.float32, device=device),
        bend_stiffness=torch.full((len(hinges),), float(mat["k_bend"]), dtype=torch.float32, device=device),
        mass=mass,
        pinned=pinned,
        dt=manifest.dt,
        gravity=float(mat.get("gravity", 0.0)),
    )

    pin_rest_local = torch.as_tensor(rest_local[pin_ids], dtype=torch.float32, device=device)
    rot_y_t = torch.as_tensor(rot_y, dtype=torch.float32, device=device)
    t_total = manifest.num_frames * manifest.dt
    close_y = float(mat.get("cross_close_y", 0.013))
    sweep_amp = float(mat.get("lateral_sweep", 0.095))

    def pins_at(t: float) -> torch.Tensor:
        u = max(0.0, min(1.0, t / max(t_total, 1e-6)))
        # Phase 1 [0, 0.20]: bring taut rods into crossing wrap; [0.20, 1.0]: 2-cycle oscillatory lateral sweep
        s_close = _smoothstep(u / 0.22)
        s_sweep = _smoothstep(u / 0.15) * math.sin(3.0 * math.pi * u)
        p = pin_rest_local.clone()
        p[0:2, 1] = pin_rest_local[0:2, 1] - s_close * close_y
        p[0:2, 2] = pin_rest_local[0:2, 2] + s_sweep * sweep_amp
        p[2:4, 1] = pin_rest_local[2:4, 1] + s_close * close_y
        p[2:4, 0] = pin_rest_local[2:4, 0] - s_sweep * sweep_amp
        return p @ rot_y_t.T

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
        d_hat=float(mat["d_hat"]),
        contact_k=float(mat["contact_k"]),
        barrier_eps=float(mat.get("barrier_eps", 1e-3)),
        friction=float(mat.get("friction", 0.0)),
        friction_eps=float(mat.get("friction_eps", 0.01)),
        solver_config=sol_cfg,
        initial_positions=rest,
    )


# ---------------------------------------------------------------------------
# 5. holdout_sheet_insert_hires (25x13 Chamfer Slot Insert, 90deg Rot, 300f)
# ---------------------------------------------------------------------------


class RotatedChamferSlotClothIPCProblem(ChamferSlotClothIPCProblem):
    """ChamferSlotClothIPCProblem supporting arbitrary global Y-rotation for Tier-3 holdout."""

    def __init__(self, *, global_rot_deg: float = 0.0, **kwargs) -> None:
        self._rot_inv = _rot_y_matrix(-global_rot_deg)
        self._rot_inv_t = torch.as_tensor(self._rot_inv, dtype=torch.float32)
        super().__init__(**kwargs)

    def _to_local(self, x: torch.Tensor) -> torch.Tensor:
        r_inv = self._rot_inv_t.to(device=x.device, dtype=x.dtype)
        return x @ r_inv.T

    def audit_penetrations(
        self,
        x_prev: torch.Tensor,
        x_curr: torch.Tensor,
        body_prev: torch.Tensor | None = None,
        body_curr: torch.Tensor | None = None,
    ) -> PenetrationReport:
        return super().audit_penetrations(self._to_local(x_prev), self._to_local(x_curr), body_prev, body_curr)

    def macroscopic_metrics(
        self,
        x_traj: torch.Tensor,
        body_traj: torch.Tensor | None,
        x_ref_traj: torch.Tensor | None,
    ) -> dict[str, float]:
        r_inv = self._rot_inv_t.to(device=x_traj.device, dtype=x_traj.dtype)
        x_loc = x_traj @ r_inv.T
        xref_loc = None if x_ref_traj is None else (x_ref_traj @ r_inv.T)
        return super().macroscopic_metrics(x_loc, body_traj, xref_loc)


def _build_holdout_sheet_insert_hires(
    manifest: SceneManifest, device: torch.device
) -> RotatedChamferSlotClothIPCProblem:
    mp = manifest.mesh_params
    mat = manifest.material_params
    nx, ny = int(mp["nx"]), int(mp["ny"])
    lx, wz = float(mp["length"]), float(mp["width"])
    rot_deg = float(mp.get("global_rot_deg", 90.0))
    rot_y = _rot_y_matrix(rot_deg)

    x_entry = float(mp.get("x_entry", -0.04))
    x_throat = float(mp.get("x_throat", 0.05))
    x_exit = float(mp.get("x_exit", 0.42))
    funnel_hg = float(mp.get("funnel_half_gap", 0.024))
    slot_hg = float(mp.get("slot_half_gap", 0.0024))
    block_outer_y = float(mp.get("block_outer_y", 0.050))
    z_half = float(mp.get("block_half_z", 0.14))
    tilt_deg = float(mp.get("entry_tilt_deg", 4.0))
    push_dist = float(mat.get("push_distance", 0.30))
    retract_dist = float(mat.get("retract_distance", 0.06))

    v_np, f_np, slices = _make_cloth_layers_np(nx, ny, length_x=lx, width_z=wz, y_levels=[0.0])
    x_shift = (x_entry + 0.01) - float(v_np[:, 0].max())
    v_np[:, 0] += x_shift
    x_tail = float(v_np[:, 0].min())
    tan_a = math.tan(math.radians(tilt_deg))
    v_np[:, 1] += (v_np[:, 0] - x_tail) * tan_a - 0.004

    v_world = v_np @ rot_y.T
    rest = torch.as_tensor(v_world, dtype=torch.float32, device=device)
    faces = torch.as_tensor(f_np, dtype=torch.long, device=device)

    ids = torch.arange(nx * ny, dtype=torch.long, device=device).reshape(nx, ny)
    pinned = torch.zeros(nx * ny, dtype=torch.bool, device=device)
    pinned[ids[0, :]] = True
    pinned[ids[1, :]] = True

    d_hat = float(mat["d_hat"])
    cloth_mat = Material(
        density=float(mat.get("density", 0.28)),
        tri_ke=float(mat.get("tri_ke", 65.0)),
        tri_ka=float(mat.get("tri_ka", 130.0)),
        edge_ke=float(mat.get("edge_ke", 1.2e-2)),
        friction=float(mat["friction"]),
    )
    phys = PhysicsConfig(
        dt=manifest.dt,
        gravity=float(mat.get("gravity", 0.0)),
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
        query_radius=float(mat.get("query_radius", 0.018)),
        dat_gamma=float(mat.get("dat_gamma", 0.85)),
    )
    model = ModelBuilder(rest, faces, pinned=pinned).build(cloth_mat, phys, filter_rings=sol_cfg.filter_rings)

    lower_poly = [
        (x_entry, -block_outer_y),
        (x_exit, -block_outer_y),
        (x_exit, -slot_hg),
        (x_throat, -slot_hg),
        (x_entry, -funnel_hg),
    ]
    upper_poly = [
        (x_entry, funnel_hg),
        (x_throat, slot_hg),
        (x_exit, slot_hg),
        (x_exit, block_outer_y),
        (x_entry, block_outer_y),
    ]
    lo_v, lo_f = _make_extruded_chamfer_block_np(lower_poly, -z_half, z_half, subdiv_edge=5, subdiv_z=4)
    hi_v, hi_f = _make_extruded_chamfer_block_np(upper_poly, -z_half, z_half, subdiv_edge=5, subdiv_z=4)
    n_lo = len(lo_v)
    body_local = np.concatenate((lo_v, hi_v), axis=0)
    body_verts = torch.as_tensor(body_local @ rot_y.T, dtype=torch.float32, device=device)
    body_faces = torch.as_tensor(np.concatenate((lo_f, hi_f + n_lo), axis=0), dtype=torch.long, device=device)

    pin_rest_local = torch.as_tensor(v_np[pinned.cpu().numpy()], dtype=torch.float32, device=device)
    rot_y_t = torch.as_tensor(rot_y, dtype=torch.float32, device=device)
    t_total = manifest.num_frames * manifest.dt

    def body_at(_t: float) -> torch.Tensor:
        return body_verts.clone()

    def pins_at(t: float) -> torch.Tensor:
        u = max(0.0, min(1.0, t / max(t_total, 1e-6)))
        out = pin_rest_local.clone()
        if u <= 0.72:
            s = _smoothstep(u / 0.72)
            out[:, 0] = pin_rest_local[:, 0] + s * push_dist
            out[:, 1] = (1.0 - s) * pin_rest_local[:, 1]
        elif u <= 0.82:
            out[:, 0] = pin_rest_local[:, 0] + push_dist
            out[:, 1] = 0.0
        else:
            s = _smoothstep((u - 0.82) / 0.18)
            out[:, 0] = pin_rest_local[:, 0] + push_dist - s * retract_dist
            out[:, 1] = 0.0
        return out @ rot_y_t.T

    return RotatedChamferSlotClothIPCProblem(
        global_rot_deg=rot_deg,
        x_entry=x_entry,
        x_throat=x_throat,
        x_exit=x_exit,
        z_half=z_half,
        funnel_hg=funnel_hg,
        slot_hg=slot_hg,
        block_outer_y=block_outer_y,
        manifest=manifest,
        model=model,
        solver_config=sol_cfg,
        body_faces=body_faces,
        body_at=body_at,
        pins_at=pins_at,
        layer_slices=slices,
        moving_body=False,
    )


# ---------------------------------------------------------------------------
# 6. holdout_adversarial_poke_hires (25x25 Membrane RL-Jitter Poke, 90deg, 300f)
# ---------------------------------------------------------------------------


def _build_holdout_adversarial_poke_hires(manifest: SceneManifest, device: torch.device) -> BenchProblem:
    rot_deg = float(manifest.mesh_params.get("global_rot_deg", 90.0))
    return build_adversarial_poke_problem(manifest, device, global_rot_deg=rot_deg)


TIER3_HOLDOUT_BUILDERS: dict[str, Callable[[SceneManifest, torch.device], BenchProblem]] = {
    "holdout_hetero_beam_extrap": _build_holdout_hetero_beam_extrap,
    "holdout_bilateral_pinch_5layer": _build_holdout_bilateral_pinch_5layer,
    "holdout_narrow_slide_long": _build_holdout_narrow_slide_long,
    "holdout_rod_cross_dense": _build_holdout_rod_cross_dense,
    "holdout_sheet_insert_hires": _build_holdout_sheet_insert_hires,
    "holdout_adversarial_poke_hires": _build_holdout_adversarial_poke_hires,
}


def build_tier3_holdout_scene(
    manifest: SceneManifest,
    device: torch.device,
    *,
    allow_holdout: bool = False,
) -> BenchProblem:
    if not allow_holdout:
        raise PermissionError(
            f"Scene {manifest.scene_id!r} belongs to Tier 3 Sealed Holdout; "
            "pass allow_holdout=True (never enabled in autoresearch)."
        )
    fn = TIER3_HOLDOUT_BUILDERS[manifest.scene_id]
    return fn(manifest, device)
