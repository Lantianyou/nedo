"""Tier-4 Real-Time 60Hz Wall-Clock Large-Scale Benchmark Suite (`tier4_scale.py`).

Constructs scalable large-scale scenes targeting 60Hz (`16.67 ms` / frame) real-time throughput
and AMG coarsening / GPU peak memory scalability:
  1. `tier4_cloth_76k_60hz`          — ~76k-vertex 2-layer stitched high-density cloth canopy
  2. `tier4_coupled_30k_multiphysics` — ~30k-vertex 4-way ABD + heterogeneous Tet + Cloth + Rod rigging
  3. `tier4_cable_bundle_10k`        — ~10k-vertex dense 64-strand braided high-stretch cable bundle

Every builder accepts a `scale` factor in `(0, 1]` (default `1.0` = full target vertex count) so
fast CPU/GPU smoke tests can run downscaled meshes while GPU benchmarks run full Tier-4 scale.
"""
from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import torch

from ..bench_v2.problem import BenchProblem, CoupledSmoothProblem
from ..bench_v2.scenes_batch1 import _make_cloth_layers_np, _smoothstep
from ..config import Material, PhysicsConfig
from ..energy.tet_hessian import HeterogeneousTetSystem
from ..model import ModelBuilder
from ..physics.abd import ABDSystem
from ..physics.coupled import BodyVertexCoupling, CoupledSystem, VertexSpringCoupling
from ..physics.rod import RodSystem
from ..scenes import _cuboid_tets
from .manifest import TIER4_SCENE_IDS, FrontierSceneManifest, get_frontier_manifest


def _validate_scale(scale: float) -> float:
    s = float(scale)
    if not math.isfinite(s) or s <= 0.0:
        raise ValueError(f"scale must be finite and > 0, got {scale!r}")
    return s


def _scaled_grid_dim(base_n: int, scale: float, *, min_n: int = 5) -> int:
    if abs(scale - 1.0) <= 1e-9:
        return int(base_n)
    return max(min_n, int(round(base_n * math.sqrt(scale))))


def _scaled_cube_cells(base_cells: list[int], scale: float, *, min_c: int = 2) -> list[int]:
    if abs(scale - 1.0) <= 1e-9:
        return [int(c) for c in base_cells]
    factor = scale ** (1.0 / 3.0)
    return [max(min_c, int(round(c * factor))) for c in base_cells]


# ---------------------------------------------------------------------------
# 1. tier4_cloth_76k_60hz (~76,050 vertices at scale=1.0)
# ---------------------------------------------------------------------------


def _build_tier4_cloth_76k_60hz(
    manifest: FrontierSceneManifest,
    device: torch.device,
    *,
    scale: float = 1.0,
) -> CoupledSmoothProblem:
    s = _validate_scale(scale)
    mp = dict(manifest.mesh_params)
    mat = manifest.material_params

    layers = int(mp.get("layers", 2))
    nx = _scaled_grid_dim(int(mp["nx"]), s, min_n=6)
    ny = _scaled_grid_dim(int(mp["ny"]), s, min_n=6)
    lx = float(mp["length_x"])
    wz = float(mp["width_z"])
    layer_gap = float(mp.get("layer_gap", 0.012))
    stitch_stride = max(2, _scaled_grid_dim(int(mp.get("stitch_stride", 16)), s, min_n=2))

    mp["nx"] = nx
    mp["ny"] = ny
    mp["stitch_stride"] = stitch_stride
    mp["scale"] = s
    scaled_manifest = manifest.with_overrides(mesh_params=mp)

    y_levels = [k * layer_gap for k in range(layers)]
    v_np, f_np, layer_slices = _make_cloth_layers_np(
        nx, ny, length_x=lx, width_z=wz, y_levels=y_levels, ripple_amp=0.002
    )
    rest = torch.as_tensor(v_np, dtype=torch.float32, device=device)
    faces = torch.as_tensor(f_np, dtype=torch.long, device=device)

    n_per = nx * ny
    pinned = torch.zeros(len(rest), dtype=torch.bool, device=device)
    # Pin 4 small corner tabs on every layer so the high-density canopy hangs and sways cleanly
    patch = max(1, min(3, nx // 4))
    for k in range(layers):
        base = k * n_per
        grid = torch.arange(base, base + n_per, dtype=torch.long, device=device).reshape(nx, ny)
        pinned[grid[:patch, :patch].reshape(-1)] = True
        pinned[grid[-patch:, :patch].reshape(-1)] = True
        pinned[grid[:patch, -patch:].reshape(-1)] = True
        pinned[grid[-patch:, -patch:].reshape(-1)] = True

    phys = PhysicsConfig(
        dt=scaled_manifest.dt,
        gravity=float(mat["gravity"]),
        body_contact_stiffness=0.0,
        cloth_contact_stiffness=0.0,
    )
    cmaterial = Material(
        density=float(mat["density"]),
        tri_ke=float(mat["tri_ke"]),
        tri_ka=float(mat["tri_ka"]),
        edge_ke=float(mat["edge_ke"]),
        friction=0.0,
    )
    cloth_model = ModelBuilder(rest, faces, pinned=pinned).build(cmaterial, phys)

    # Inter-layer quilting stitch springs connecting corresponding nodes across adjacent layers
    vs_couplings: list[VertexSpringCoupling] = []
    if layers >= 2:
        gi = np.arange(0, nx, stitch_stride, dtype=np.int64)
        gj = np.arange(0, ny, stitch_stride, dtype=np.int64)
        ii, jj = np.meshgrid(gi, gj, indexing="ij")
        local_ids = (ii * ny + jj).reshape(-1)
        va_list: list[np.ndarray] = []
        vb_list: list[np.ndarray] = []
        for k in range(layers - 1):
            va_list.append(k * n_per + local_ids)
            vb_list.append((k + 1) * n_per + local_ids)
        va = torch.as_tensor(np.concatenate(va_list), dtype=torch.long, device=device)
        vb = torch.as_tensor(np.concatenate(vb_list), dtype=torch.long, device=device)
        rl = (rest[va] - rest[vb]).norm(dim=-1)
        vs_couplings.append(
            VertexSpringCoupling(
                vertex_a=va,
                vertex_b=vb,
                stiffness=torch.full((len(va),), float(mat.get("stitch_k", 8e3)), dtype=torch.float32, device=device),
                rest_length=rl,
            )
        )
    del layer_slices

    # Gentle initial vertical velocity impulse + lateral corner sway to drive rich global modes
    v0 = torch.zeros_like(rest)
    wind_vy = float(mat.get("wind_vy", -0.35))
    ux = (rest[:, 0] / max(0.5 * lx, 1e-6)).clamp(-1.0, 1.0)
    uz = (rest[:, 2] / max(0.5 * wz, 1e-6)).clamp(-1.0, 1.0)
    v0[:, 1] = wind_vy * torch.cos(0.5 * math.pi * ux) * torch.cos(0.5 * math.pi * uz)
    v0[pinned] = 0.0

    pin_rest = rest[pinned].clone()
    sway_amp = float(mat.get("pin_sway_amp", 0.035))
    t_total = scaled_manifest.num_frames * scaled_manifest.dt

    def pins_fn(t: float) -> torch.Tensor:
        phase = _smoothstep(t / max(t_total, 1e-6))
        out = pin_rest.clone()
        out[:, 0] = pin_rest[:, 0] + sway_amp * math.sin(math.pi * phase)
        return out

    sys_c = CoupledSystem(
        name=scaled_manifest.scene_id,
        dt=scaled_manifest.dt,
        device=device,
        cloth_model=cloth_model,
        cloth_x0=rest.clone(),
        cloth_v0=v0,
        vertex_spring_couplings=vs_couplings,
        stiffness_span=float(mat["tri_ke"]) / max(float(mat["edge_ke"]), 1e-12),
        mass_ratio=1.0,
        combination="cloth_76k_multilayer",
    )
    return CoupledSmoothProblem(manifest=scaled_manifest, system=sys_c, pins_fn=pins_fn)


# ---------------------------------------------------------------------------
# 2. tier4_coupled_30k_multiphysics (~30,077 vertices at scale=1.0)
# ---------------------------------------------------------------------------


def _build_tier4_coupled_30k_multiphysics(
    manifest: FrontierSceneManifest,
    device: torch.device,
    *,
    scale: float = 1.0,
) -> CoupledSmoothProblem:
    s = _validate_scale(scale)
    mp = dict(manifest.mesh_params)
    mat = manifest.material_params

    n_abd = int(mp.get("n_abd", 4))
    ext = np.asarray(mp["abd_extents"], dtype=np.float64)
    tet_cells = _scaled_cube_cells(list(mp["tet_cells"]), s, min_c=2)
    base_tet_c = int(mp["tet_cells"][0])
    # Keep physical volume roughly constant across scales for consistent conditioning
    tet_cell_size = float(mp["tet_cell_size"]) * (float(base_tet_c) / float(tet_cells[0]))
    cnx = _scaled_grid_dim(int(mp["cloth_nx"]), s, min_n=6)
    cny = _scaled_grid_dim(int(mp["cloth_ny"]), s, min_n=6)
    cloth_side = float(mp["cloth_side"])
    rod_strands = max(4, int(round(int(mp["rod_strands"]) * math.sqrt(s)))) if abs(s - 1.0) > 1e-9 else int(mp["rod_strands"])
    rod_vps = max(6, int(round(int(mp["rod_verts_per_strand"]) * math.sqrt(s)))) if abs(s - 1.0) > 1e-9 else int(mp["rod_verts_per_strand"])
    rod_len = float(mp["rod_length"])

    mp["tet_cells"] = tet_cells
    mp["tet_cell_size"] = tet_cell_size
    mp["cloth_nx"] = cnx
    mp["cloth_ny"] = cny
    mp["rod_strands"] = rod_strands
    mp["rod_verts_per_strand"] = rod_vps
    mp["scale"] = s
    scaled_manifest = manifest.with_overrides(mesh_params=mp)

    # 1. 4 ABD rigid corner spreader blocks arranged at the 4 corners of the canopy
    abd_mass = float(mat["abd_density"]) * float(np.prod(ext))
    abd_len = float(np.mean(ext))
    abd = ABDSystem(
        lengths=torch.full((n_abd,), abd_len, dtype=torch.float32, device=device),
        masses=torch.full((n_abd,), abd_mass, dtype=torch.float32, device=device),
        extents=torch.as_tensor(np.tile(ext[None, :], (n_abd, 1)), dtype=torch.float32, device=device),
        kappa=torch.full((n_abd,), float(mat["abd_ortho_k"]), dtype=torch.float32, device=device),
        dt=scaled_manifest.dt,
        gravity=float(mat["gravity"]),
        dtype=torch.float32,
        device=device,
    )
    half_c = 0.5 * cloth_side
    corner_xy = np.array(
        [
            [-half_c, -rod_len, -half_c],
            [+half_c, -rod_len, -half_c],
            [-half_c, -rod_len, +half_c],
            [+half_c, -rod_len, +half_c],
        ],
        dtype=np.float64,
    )
    centers = corner_xy[:n_abd]
    abd_x0 = abd.rest_positions(torch.as_tensor(centers, dtype=torch.float32, device=device))

    # 2. Heterogeneous multi-band volumetric Tet payload suspended beneath canopy center
    nx_t, ny_t, nz_t = tet_cells
    tet_np, tets_np = _cuboid_tets(nx_t, ny_t, nz_t, tet_cell_size)
    tet_np[:, 0] -= 0.5 * nx_t * tet_cell_size
    tet_np[:, 1] += -rod_len - ny_t * tet_cell_size - 0.015
    tet_np[:, 2] -= 0.5 * nz_t * tet_cell_size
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
        dt=scaled_manifest.dt,
        gravity=float(mat["gravity"]),
    )

    # 3. High-resolution Cloth canopy suspended at y = -rod_len
    cv_np, cf_np, _ = _make_cloth_layers_np(cnx, cny, length_x=cloth_side, width_z=cloth_side, y_levels=[-rod_len])
    c_rest = torch.as_tensor(cv_np, dtype=torch.float32, device=device)
    c_faces = torch.as_tensor(cf_np, dtype=torch.long, device=device)
    phys = PhysicsConfig(
        dt=scaled_manifest.dt,
        gravity=float(mat["gravity"]),
        body_contact_stiffness=0.0,
        cloth_contact_stiffness=0.0,
    )
    cmaterial = Material(
        density=float(mat["cloth_density"]),
        tri_ke=float(mat["tri_ke"]),
        tri_ka=float(mat["tri_ka"]),
        edge_ke=float(mat["edge_ke"]),
        friction=0.0,
    )
    cloth_model = ModelBuilder(c_rest, c_faces).build(cmaterial, phys)

    # 4. Multi-strand Rod suspension rigging from ceiling (y = 0) to canopy perimeter & ABD anchors
    rod_verts_list: list[np.ndarray] = []
    rod_edges_list: list[np.ndarray] = []
    rod_hinges_list: list[np.ndarray] = []
    rod_pinned_list: list[np.ndarray] = []
    rod_bottom_ids: list[int] = []

    angles = np.linspace(0.0, 2.0 * math.pi, rod_strands, endpoint=False)
    for k, ang in enumerate(angles):
        if k < n_abd:
            rx, rz = float(centers[k, 0]), float(centers[k, 2])
        else:
            rx = float(0.45 * cloth_side * math.cos(ang))
            rz = float(0.45 * cloth_side * math.sin(ang))
        ys = np.linspace(0.0, -rod_len, rod_vps, dtype=np.float64)
        pts = np.stack((np.full(rod_vps, rx), ys, np.full(rod_vps, rz)), axis=-1)
        base = k * rod_vps
        idx = np.arange(base, base + rod_vps, dtype=np.int64)
        rod_verts_list.append(pts)
        rod_edges_list.append(np.stack((idx[:-1], idx[1:]), axis=1))
        rod_hinges_list.append(np.stack((idx[:-2], idx[1:-1], idx[2:]), axis=1))
        pin_k = np.zeros(rod_vps, dtype=bool)
        pin_k[0] = True  # Top ceiling anchor
        rod_pinned_list.append(pin_k)
        rod_bottom_ids.append(base + rod_vps - 1)

    rod_np = np.concatenate(rod_verts_list, axis=0)
    rod_rest = torch.as_tensor(rod_np, dtype=torch.float32, device=device)
    r_edges = torch.as_tensor(np.concatenate(rod_edges_list, axis=0), dtype=torch.long, device=device)
    r_hinges = torch.as_tensor(np.concatenate(rod_hinges_list, axis=0), dtype=torch.long, device=device)
    r_pinned = torch.as_tensor(np.concatenate(rod_pinned_list, axis=0), dtype=torch.bool, device=device)
    r_seglen = (rod_rest[r_edges[:, 1]] - rod_rest[r_edges[:, 0]]).norm(dim=-1)
    r_mass = torch.zeros(len(rod_rest), dtype=torch.float32, device=device)
    mpl = float(mat["mass_per_len"])
    r_mass.index_add_(0, r_edges[:, 0], 0.5 * mpl * r_seglen)
    r_mass.index_add_(0, r_edges[:, 1], 0.5 * mpl * r_seglen)

    rod = RodSystem(
        rest=rod_rest,
        edges=r_edges,
        hinges=r_hinges,
        stretch_stiffness=torch.full((len(r_edges),), float(mat["k_stretch"]), dtype=torch.float32, device=device),
        bend_stiffness=torch.full((len(r_hinges),), float(mat["k_bend"]), dtype=torch.float32, device=device),
        mass=r_mass,
        pinned=r_pinned,
        dt=scaled_manifest.dt,
        gravity=float(mat["gravity"]),
    )

    # Initial pendulum swing velocity proportional to distance below ceiling
    vx_tip = float(mat.get("init_swing_vx", 0.65))
    v_scale = vx_tip / max(rod_len, 1e-6)
    abd_v0 = torch.zeros_like(abd_x0)
    abd_v0[:, 0] = (-abd_x0[:, 1]) * v_scale
    tet_v0 = torch.zeros_like(tet_rest)
    tet_v0[:, 0] = (-tet_rest[:, 1]) * v_scale
    cloth_v0 = torch.zeros_like(c_rest)
    cloth_v0[:, 0] = (-c_rest[:, 1]) * v_scale
    rod_v0 = torch.zeros_like(rod_rest)
    rod_v0[:, 0] = (-rod_rest[:, 1]) * v_scale
    rod_v0[r_pinned] = 0.0

    # Global offsets in CoupledSystem: [abd, tet, cloth, rod]
    off_tet = abd.num_nodes
    off_cloth = off_tet + len(tet_rest)
    off_rod = off_cloth + len(c_rest)

    # Couple ABD corner bodies to the 4 cloth corners and the first 4 rigging rod tips
    c_grid = np.arange(cnx * cny, dtype=np.int64).reshape(cnx, cny)
    cloth_corners = [int(c_grid[0, 0]), int(c_grid[-1, 0]), int(c_grid[0, -1]), int(c_grid[-1, -1])]
    bv_body_ids: list[int] = []
    bv_local_pts: list[np.ndarray] = []
    bv_vert_ids: list[int] = []
    for k in range(n_abd):
        # Cloth corner -> ABD k
        c_vid = cloth_corners[k]
        bv_body_ids.append(k)
        bv_local_pts.append(cv_np[c_vid] - centers[k])
        bv_vert_ids.append(off_cloth + c_vid)
        # Rod tip k -> ABD k
        r_vid = rod_bottom_ids[k]
        bv_body_ids.append(k)
        bv_local_pts.append(rod_np[r_vid] - centers[k])
        bv_vert_ids.append(off_rod + r_vid)

    jk = float(mat["joint_k"])
    bv_coupling = BodyVertexCoupling(
        body_idx=torch.as_tensor(bv_body_ids, dtype=torch.long, device=device),
        local_a=torch.as_tensor(np.asarray(bv_local_pts, dtype=np.float64), dtype=torch.float32, device=device),
        vertex_idx=torch.as_tensor(bv_vert_ids, dtype=torch.long, device=device),
        stiffness=torch.full((len(bv_vert_ids),), jk, dtype=torch.float32, device=device),
    )

    # Couple remaining rod tips to nearest cloth nodes + top face of Tet block to nearest cloth nodes
    va_all: list[int] = []
    vb_all: list[int] = []
    rl_all: list[float] = []
    cloth_xz = cv_np[:, [0, 2]]
    used_cloth: set[int] = set(cloth_corners[:n_abd])

    for k in range(n_abd, rod_strands):
        r_vid = rod_bottom_ids[k]
        pt_xz = rod_np[r_vid, [0, 2]]
        d2 = ((cloth_xz - pt_xz[None, :]) ** 2).sum(axis=-1)
        order = np.argsort(d2)
        c_vid = int(next(i for i in order if int(i) not in used_cloth))
        used_cloth.add(c_vid)
        va_all.append(off_rod + r_vid)
        vb_all.append(off_cloth + c_vid)
        rl_all.append(float(np.linalg.norm(rod_np[r_vid] - cv_np[c_vid])))

    tet_top_idx = np.nonzero(tet_np[:, 1] >= tet_np[:, 1].max() - 1e-6)[0]
    n_tethers = min(len(tet_top_idx), 16)
    stride_t = max(1, len(tet_top_idx) // n_tethers)
    for t_vid in tet_top_idx[::stride_t][:n_tethers]:
        pt_xz = tet_np[t_vid, [0, 2]]
        d2 = ((cloth_xz - pt_xz[None, :]) ** 2).sum(axis=-1)
        order = np.argsort(d2)
        c_vid = int(next(i for i in order if int(i) not in used_cloth))
        used_cloth.add(c_vid)
        va_all.append(off_tet + int(t_vid))
        vb_all.append(off_cloth + c_vid)
        rl_all.append(float(np.linalg.norm(tet_np[t_vid] - cv_np[c_vid])))

    vs_coupling = VertexSpringCoupling(
        vertex_a=torch.as_tensor(va_all, dtype=torch.long, device=device),
        vertex_b=torch.as_tensor(vb_all, dtype=torch.long, device=device),
        stiffness=torch.full((len(va_all),), jk, dtype=torch.float32, device=device),
        rest_length=torch.as_tensor(rl_all, dtype=torch.float32, device=device),
    )

    sys_c = CoupledSystem(
        name=scaled_manifest.scene_id,
        dt=scaled_manifest.dt,
        device=device,
        abd=abd,
        abd_x0=abd_x0,
        abd_v0=abd_v0,
        tet=tet,
        tet_x0=tet_rest,
        tet_v0=tet_v0,
        cloth_model=cloth_model,
        cloth_x0=c_rest.clone(),
        cloth_v0=cloth_v0,
        rod=rod,
        rod_x0=rod_rest,
        rod_v0=rod_v0,
        body_vertex_couplings=[bv_coupling],
        vertex_spring_couplings=[vs_coupling],
        stiffness_span=float(band_young.max()) / max(float(mat["edge_ke"]), 1e-3),
        mass_ratio=max(abd_mass / max(float(cloth_model.vertex_mass.mean().item()), 1e-8), 1.0),
        combination="4way_30k_tier4",
    )
    return CoupledSmoothProblem(manifest=scaled_manifest, system=sys_c)


# ---------------------------------------------------------------------------
# 3. tier4_cable_bundle_10k (~10,048 vertices at scale=1.0; runs on CPU & CUDA)
# ---------------------------------------------------------------------------


def _build_tier4_cable_bundle_10k(
    manifest: FrontierSceneManifest,
    device: torch.device,
    *,
    scale: float = 1.0,
) -> CoupledSmoothProblem:
    s = _validate_scale(scale)
    mp = dict(manifest.mesh_params)
    mat = manifest.material_params

    n_strands = max(4, int(round(int(mp["n_strands"]) * math.sqrt(s)))) if abs(s - 1.0) > 1e-9 else int(mp["n_strands"])
    vps = max(8, int(round(int(mp["verts_per_strand"]) * math.sqrt(s)))) if abs(s - 1.0) > 1e-9 else int(mp["verts_per_strand"])
    length = float(mp["length"])
    bundle_r = float(mp["bundle_radius"])
    turns = float(mp.get("helical_turns", 1.5))
    bind_stride = max(2, int(round(int(mp.get("bind_stride", 8)) * math.sqrt(s)))) if abs(s - 1.0) > 1e-9 else int(mp.get("bind_stride", 8))

    mp["n_strands"] = n_strands
    mp["verts_per_strand"] = vps
    mp["bind_stride"] = bind_stride
    mp["scale"] = s
    scaled_manifest = manifest.with_overrides(mesh_params=mp)

    # Concentric sunflower-spiral placement of helical cable strands
    golden = math.pi * (3.0 - math.sqrt(5.0))
    u = np.linspace(0.0, 1.0, vps, dtype=np.float64)
    xs = (u - 0.5) * length

    verts_list: list[np.ndarray] = []
    edges_list: list[np.ndarray] = []
    hinges_list: list[np.ndarray] = []
    pinned_list: list[np.ndarray] = []

    for k in range(n_strands):
        rad = bundle_r * math.sqrt((k + 0.5) / float(n_strands))
        phi0 = k * golden
        sign = 1.0 if (k % 2 == 0) else -1.0
        theta = phi0 + sign * 2.0 * math.pi * turns * u
        ys = rad * np.cos(theta)
        zs = rad * np.sin(theta)
        pts = np.stack((xs, ys, zs), axis=-1)
        base = k * vps
        idx = np.arange(base, base + vps, dtype=np.int64)
        verts_list.append(pts)
        edges_list.append(np.stack((idx[:-1], idx[1:]), axis=1))
        hinges_list.append(np.stack((idx[:-2], idx[1:-1], idx[2:]), axis=1))
        pin_k = np.zeros(vps, dtype=bool)
        pin_k[0] = True
        pin_k[-1] = True
        pinned_list.append(pin_k)

    rest_np = np.concatenate(verts_list, axis=0)
    rest = torch.as_tensor(rest_np, dtype=torch.float32, device=device)
    edges = torch.as_tensor(np.concatenate(edges_list, axis=0), dtype=torch.long, device=device)
    hinges = torch.as_tensor(np.concatenate(hinges_list, axis=0), dtype=torch.long, device=device)
    pinned = torch.as_tensor(np.concatenate(pinned_list, axis=0), dtype=torch.bool, device=device)

    seg_len = (rest[edges[:, 1]] - rest[edges[:, 0]]).norm(dim=-1)
    mass = torch.zeros(len(rest), dtype=torch.float32, device=device)
    mpl = float(mat.get("mass_per_len", 0.12))
    mass.index_add_(0, edges[:, 0], 0.5 * mpl * seg_len)
    mass.index_add_(0, edges[:, 1], 0.5 * mpl * seg_len)

    rod = RodSystem(
        rest=rest,
        edges=edges,
        hinges=hinges,
        stretch_stiffness=torch.full((len(edges),), float(mat["k_stretch"]), dtype=torch.float32, device=device),
        bend_stiffness=torch.full((len(hinges),), float(mat["k_bend"]), dtype=torch.float32, device=device),
        mass=mass,
        pinned=pinned,
        dt=scaled_manifest.dt,
        gravity=float(mat["gravity"]),
    )

    # Periodic braided ring binding springs tying adjacent strands together across the bundle
    va_list: list[int] = []
    vb_list: list[int] = []
    for station in range(bind_stride, vps - 1, bind_stride):
        for k in range(n_strands):
            k_next = (k + 1) % n_strands
            va_list.append(k * vps + station)
            vb_list.append(k_next * vps + station)
    vs_couplings: list[VertexSpringCoupling] = []
    if va_list:
        va = torch.as_tensor(va_list, dtype=torch.long, device=device)
        vb = torch.as_tensor(vb_list, dtype=torch.long, device=device)
        rl = (rest[va] - rest[vb]).norm(dim=-1)
        vs_couplings.append(
            VertexSpringCoupling(
                vertex_a=va,
                vertex_b=vb,
                stiffness=torch.full((len(va),), float(mat.get("bind_k", 2.5e4)), dtype=torch.float32, device=device),
                rest_length=rl,
            )
        )

    # Prescribed counter-twist + axial pull at the two clamped bundle ends
    pin_rest = rest[pinned].clone()
    right_mask = pin_rest[:, 0] > 0.0
    left_mask = ~right_mask
    twist_rad = float(mat.get("end_twist_rad", 0.65))
    pull_m = float(mat.get("end_pull_m", 0.025))
    t_total = scaled_manifest.num_frames * scaled_manifest.dt

    def pins_fn(t: float) -> torch.Tensor:
        p = _smoothstep(t / max(t_total, 1e-6))
        ang = 0.5 * twist_rad * p
        c, sn = math.cos(ang), math.sin(ang)
        out = pin_rest.clone()
        # Rotate right end by +ang and pull +x; rotate left end by -ang and pull -x
        ry, rz = pin_rest[right_mask, 1], pin_rest[right_mask, 2]
        out[right_mask, 0] = pin_rest[right_mask, 0] + 0.5 * pull_m * p
        out[right_mask, 1] = c * ry - sn * rz
        out[right_mask, 2] = sn * ry + c * rz

        ly, lz = pin_rest[left_mask, 1], pin_rest[left_mask, 2]
        out[left_mask, 0] = pin_rest[left_mask, 0] - 0.5 * pull_m * p
        out[left_mask, 1] = c * ly + sn * lz
        out[left_mask, 2] = -sn * ly + c * lz
        return out

    sys_c = CoupledSystem(
        name=scaled_manifest.scene_id,
        dt=scaled_manifest.dt,
        device=device,
        rod=rod,
        rod_x0=rest.clone(),
        rod_v0=torch.zeros_like(rest),
        vertex_spring_couplings=vs_couplings,
        stiffness_span=float(mat["k_stretch"]) / max(float(mat["k_bend"]), 1e-6),
        mass_ratio=1.0,
        combination="rod_bundle_10k",
    )
    return CoupledSmoothProblem(manifest=scaled_manifest, system=sys_c, pins_fn=pins_fn)


TIER4_BUILDERS: dict[str, Callable[..., BenchProblem]] = {
    "tier4_cloth_76k_60hz": _build_tier4_cloth_76k_60hz,
    "tier4_coupled_30k_multiphysics": _build_tier4_coupled_30k_multiphysics,
    "tier4_cable_bundle_10k": _build_tier4_cable_bundle_10k,
}


def build_tier4_scene(
    scene_id: str,
    *,
    device: torch.device | str = "cuda",
    scale: float = 1.0,
) -> BenchProblem:
    """Build a Tier-4 large-scale benchmark scene at the requested vertex scale factor."""
    if scene_id not in TIER4_BUILDERS:
        raise KeyError(f"Unknown Tier-4 scene {scene_id!r}. Valid IDs: {TIER4_SCENE_IDS}")
    manifest = get_frontier_manifest(scene_id)
    return TIER4_BUILDERS[scene_id](manifest, torch.device(device), scale=scale)
