"""Bit-exact procedural builders for the 8 Batch-1 scenes of NeDO V2 bench.

Batch 1 covers:
  Tier 0 (4 Canaries):
    - canary_se3_free
    - canary_equilibrium
    - canary_mild_contact
    - canary_impossible_jam
  Tier 1 (4 Critical Atomic Probes):
    - spec_hetero_beam
    - cnt_bilateral_pinch
    - cnt_narrow_slide
    - cnt_rod_cross
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from ..config import Material, PhysicsConfig, SolverConfig
from ..energy.tet_hessian import HeterogeneousTetSystem
from ..model import ModelBuilder
from ..physics.abd import ABDSystem
from ..physics.coupled import BodyVertexCoupling, CoupledSystem, VertexSpringCoupling, solve_coupled_reference
from ..physics.rod import RodSystem
from ..scenes import _cuboid_tets
from .manifest import BATCH1_SCENE_IDS, UNIFIED_CORE_SCENE_IDS, SceneManifest, get_manifest
from .problem import BenchProblem, ClothIPCProblem, CoupledSmoothProblem, RodEEIPCProblem

# ---------------------------------------------------------------------------
# Deterministic Geometry Primitives (zero RNG / trimesh nondeterminism)
# ---------------------------------------------------------------------------


def _make_watertight_box_np(
    extents: tuple[float, float, float],
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    subdiv_xz: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a closed, outward-oriented watertight box mesh with subdivided top/bottom faces.

    Watertightness is required by `BodyContactQuery` (`wp.mesh_query_point_sign_parity`),
    and subdividing large plate faces keeps triangle extents reasonable for spatial hashing.
    """
    sx, sy, sz = (float(extents[0]), float(extents[1]), float(extents[2]))
    cx, cy, cz = (float(center[0]), float(center[1]), float(center[2]))
    nx = max(1, int(subdiv_xz))
    nz = max(1, int(subdiv_xz))
    xs = np.linspace(-0.5 * sx, 0.5 * sx, nx + 1) + cx
    zs = np.linspace(-0.5 * sz, 0.5 * sz, nz + 1) + cz
    y_bot = cy - 0.5 * sy
    y_top = cy + 0.5 * sy

    # Top grid (y = y_top) and bottom grid (y = y_bot)
    gx, gz = np.meshgrid(xs, zs, indexing="ij")
    top_v = np.stack((gx, np.full_like(gx, y_top), gz), axis=-1).reshape(-1, 3)
    bot_v = np.stack((gx, np.full_like(gx, y_bot), gz), axis=-1).reshape(-1, 3)
    verts = np.concatenate((top_v, bot_v), axis=0)

    n_grid = (nx + 1) * (nz + 1)
    top_id = np.arange(n_grid, dtype=np.int64).reshape(nx + 1, nz + 1)
    bot_id = top_id + n_grid

    faces: list[tuple[int, int, int]] = []
    # Top face (+y normal): (i, j) -> (i, j+1) -> (i+1, j+1) -> (i+1, j)
    for i in range(nx):
        for j in range(nz):
            a, b, c, d = top_id[i, j], top_id[i, j + 1], top_id[i + 1, j + 1], top_id[i + 1, j]
            faces.append((int(a), int(b), int(c)))
            faces.append((int(a), int(c), int(d)))
            # Bottom face (-y normal)
            a2, b2, c2, d2 = bot_id[i, j], bot_id[i, j + 1], bot_id[i + 1, j + 1], bot_id[i + 1, j]
            faces.append((int(a2), int(c2), int(b2)))
            faces.append((int(a2), int(d2), int(c2)))

    # 4 side walls with outward normals
    # -x wall (i=0, normal -x)
    for j in range(nz):
        t0, t1 = int(top_id[0, j]), int(top_id[0, j + 1])
        b0, b1 = int(bot_id[0, j]), int(bot_id[0, j + 1])
        faces.append((t0, b0, b1))
        faces.append((t0, b1, t1))
    # +x wall (i=nx, normal +x)
    for j in range(nz):
        t0, t1 = int(top_id[nx, j]), int(top_id[nx, j + 1])
        b0, b1 = int(bot_id[nx, j]), int(bot_id[nx, j + 1])
        faces.append((t0, t1, b1))
        faces.append((t0, b1, b0))
    # -z wall (j=0, normal -z)
    for i in range(nx):
        t0, t1 = int(top_id[i, 0]), int(top_id[i + 1, 0])
        b0, b1 = int(bot_id[i, 0]), int(bot_id[i + 1, 0])
        faces.append((t0, t1, b1))
        faces.append((t0, b1, b0))
    # +z wall (j=nz, normal +z)
    for i in range(nx):
        t0, t1 = int(top_id[i, nz]), int(top_id[i + 1, nz])
        b0, b1 = int(bot_id[i, nz]), int(bot_id[i + 1, nz])
        faces.append((t0, b0, b1))
        faces.append((t0, b1, t1))

    return verts.astype(np.float64), np.asarray(faces, dtype=np.int64)


def _make_cloth_layers_np(
    nx: int,
    ny: int,
    *,
    length_x: float,
    width_z: float,
    y_levels: list[float],
    ripple_amp: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, list[slice]]:
    """Create one or more horizontal cloth sheets in the XZ plane centered at (0, y_k, 0)."""
    xs = np.linspace(-0.5 * length_x, 0.5 * length_x, nx)
    zs = np.linspace(-0.5 * width_z, 0.5 * width_z, ny)
    gx, gz = np.meshgrid(xs, zs, indexing="ij")
    ids = np.arange(nx * ny, dtype=np.int64).reshape(nx, ny)
    f1 = np.stack((ids[:-1, :-1], ids[:-1, 1:], ids[1:, 1:]), axis=-1).reshape(-1, 3)
    f2 = np.stack((ids[:-1, :-1], ids[1:, 1:], ids[1:, :-1]), axis=-1).reshape(-1, 3)
    base_faces = np.concatenate((f1, f2), axis=0)

    all_v = []
    all_f = []
    slices: list[slice] = []
    offset = 0
    for k, y0 in enumerate(y_levels):
        # Slight alternating planar stagger for multi-layer contact stability
        dx = 0.0013 * (k % 2)
        dz = 0.0011 * (k % 2)
        y_grid = np.full_like(gx, y0)
        if ripple_amp != 0.0:
            y_grid = y_grid + ripple_amp * np.sin(2.0 * math.pi * (gx / length_x)) * np.cos(math.pi * (gz / width_z))
        v = np.stack((gx + dx, y_grid, gz + dz), axis=-1).reshape(-1, 3)
        all_v.append(v)
        all_f.append(base_faces + offset)
        slices.append(slice(offset, offset + nx * ny))
        offset += nx * ny
    return np.concatenate(all_v, axis=0), np.concatenate(all_f, axis=0), slices


def random_so3(seed: int) -> np.ndarray:
    """Deterministic uniform SO(3) rotation matrix from an integer seed."""
    rng = np.random.default_rng(seed)
    q = rng.standard_normal(4)
    q = q / np.linalg.norm(q)
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _smoothstep(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


# ---------------------------------------------------------------------------
# Tier 0 Canaries (4)
# ---------------------------------------------------------------------------


def _build_canary_se3_free(
    manifest: SceneManifest,
    device: torch.device,
    *,
    rot_matrix: np.ndarray | None = None,
) -> CoupledSmoothProblem:
    mp = manifest.mesh_params
    mat = manifest.material_params
    R = np.eye(3, dtype=np.float64) if rot_matrix is None else np.asarray(rot_matrix, dtype=np.float64)
    R_t = torch.as_tensor(R, dtype=torch.float32, device=device)

    ext = np.asarray(mp["abd_extents"], dtype=np.float64)
    vol = float(np.prod(ext))
    mass = float(mat["abd_density"]) * vol
    abd_len = float(np.mean(ext))
    abd = ABDSystem(
        lengths=torch.tensor([abd_len], dtype=torch.float32, device=device),
        masses=torch.tensor([mass], dtype=torch.float32, device=device),
        extents=torch.as_tensor(ext[None, :], dtype=torch.float32, device=device),
        kappa=torch.tensor([float(mat["abd_ortho_k"])], dtype=torch.float32, device=device),
        dt=manifest.dt,
        gravity=0.0,
        dtype=torch.float32,
        device=device,
    )
    abd_center = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32, device=device)
    abd_x0_base = abd.rest_positions(abd_center)  # (4, 3)

    nx, ny, nz = mp["tet_cells"]
    cell = float(mp["tet_cell_size"])
    rest_np, tets_np = _cuboid_tets(nx, ny, nz, cell)
    # Place tet right next to +x face of ABD box
    rest_np[:, 0] += 0.5 * ext[0] + 0.005
    rest_np[:, 1] -= 0.5 * ny * cell
    rest_np[:, 2] -= 0.5 * nz * cell

    # Apply global SO(3) rotation R to both ABD and Tet rest/initial poses
    abd_x0 = (abd_x0_base @ R_t.T).contiguous()
    tet_rest_rot = torch.as_tensor(rest_np @ R.T, dtype=torch.float32, device=device)
    tets = torch.as_tensor(tets_np, dtype=torch.long, device=device)
    young = float(mat["tet_young"])
    nu = float(mat["tet_nu"])
    mu = young / (2.0 * (1.0 + nu))
    lam = young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)) + mu
    tet = HeterogeneousTetSystem(
        rest=tet_rest_rot,
        tets=tets,
        tet_mu=torch.full((len(tets),), mu, dtype=torch.float32, device=device),
        tet_lam=torch.full((len(tets),), lam, dtype=torch.float32, device=device),
        tet_density=torch.full((len(tets),), float(mat["tet_density"]), dtype=torch.float32, device=device),
        pinned=torch.zeros(len(tet_rest_rot), dtype=torch.bool, device=device),
        dt=manifest.dt,
        gravity=0.0,
    )

    # Rotate linear and angular velocity by R so initial motion is strictly SE(3)-equivariant
    v_lin = torch.as_tensor(R @ np.asarray(mat["lin_vel"], dtype=np.float64), dtype=torch.float32, device=device)
    omega = torch.as_tensor(R @ np.asarray(mat["ang_vel"], dtype=np.float64), dtype=torch.float32, device=device)

    all_x0 = torch.cat((abd_x0, tet_rest_rot), dim=0)
    com = all_x0.mean(dim=0, keepdim=True)
    abd_v0 = v_lin[None, :] + torch.linalg.cross(omega[None, :].expand(len(abd_x0), 3), abd_x0 - com, dim=-1)
    tet_v0 = v_lin[None, :] + torch.linalg.cross(omega[None, :].expand(len(tet_rest_rot), 3), tet_rest_rot - com, dim=-1)

    # Couple 4 left-face tet nodes to the +x face of the ABD body
    left_mask = torch.as_tensor(rest_np[:, 0] <= rest_np[:, 0].min() + 1e-6, device=device)
    left_local_ids = left_mask.nonzero().flatten()
    # Local anchor in ABD body frame (body-local coords are invariant under global R!)
    local_anchors = torch.as_tensor(rest_np[left_local_ids.cpu().numpy()], dtype=torch.float32, device=device)
    coupling = BodyVertexCoupling(
        body_idx=torch.zeros(len(left_local_ids), dtype=torch.long, device=device),
        local_a=local_anchors,
        vertex_idx=4 + left_local_ids,
        stiffness=torch.full((len(left_local_ids),), float(mat["joint_k"]), dtype=torch.float32, device=device),
    )

    sys_c = CoupledSystem(
        name=manifest.scene_id,
        dt=manifest.dt,
        device=device,
        abd=abd,
        abd_x0=abd_x0,
        abd_v0=abd_v0,
        tet=tet,
        tet_x0=tet_rest_rot,
        tet_v0=tet_v0,
        body_vertex_couplings=[coupling],
        stiffness_span=float(mat["abd_ortho_k"]) / max(young, 1.0),
        mass_ratio=max(mass / float(tet.vertex_mass.mean().item()), 1.0),
        combination="abd+tet",
    )
    return CoupledSmoothProblem(
        manifest=manifest,
        system=sys_c,
        rot_builder=lambda R_new: _build_canary_se3_free(manifest, device, rot_matrix=R_new),
    )


def _build_canary_equilibrium(manifest: SceneManifest, device: torch.device) -> CoupledSmoothProblem:
    mp = manifest.mesh_params
    mat = manifest.material_params
    nx, ny, nz = mp["tet_cells"]
    cell = float(mp["tet_cell_size"])
    rest_np, tets_np = _cuboid_tets(nx, ny, nz, cell)
    rest = torch.as_tensor(rest_np, dtype=torch.float32, device=device)
    tets = torch.as_tensor(tets_np, dtype=torch.long, device=device)
    pinned = rest[:, 0] <= 1e-6

    band_young = np.asarray(mat["band_young"], dtype=np.float64)
    cx = rest_np[tets_np].mean(axis=1)[:, 0]
    band_idx = np.clip(np.floor((cx / max(nx * cell, 1e-8)) * len(band_young)).astype(np.int64), 0, len(band_young) - 1)
    young_per_tet = band_young[band_idx]
    nu = float(mat["tet_nu"])
    mu = torch.as_tensor(young_per_tet / (2.0 * (1.0 + nu)), dtype=torch.float32, device=device)
    lam = torch.as_tensor(young_per_tet * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)), dtype=torch.float32, device=device) + mu

    # Step 1: Build static gravity problem (large dt so inertia vanishes -> true static equilibrium x*)
    tet_static = HeterogeneousTetSystem(
        rest=rest, tets=tets, tet_mu=mu, tet_lam=lam,
        tet_density=torch.full((len(tets),), float(mat["tet_density"]), dtype=torch.float32, device=device),
        pinned=pinned, dt=1e3, gravity=float(mat["gravity"]),
    )
    sys_static = CoupledSystem(name="eq_init", dt=1e3, device=device, tet=tet_static)
    x_star, _ = solve_coupled_reference(
        sys_static,
        sys_static.initial_positions.double(),
        sys_static.initial_positions.double(),
        sys_static.initial_positions.double(),
        pin_targets=sys_static.initial_positions[pinned].double(),
        max_iter=80,
        return_f64=True,
    )
    x_star_f32 = x_star.to(device=device, dtype=torch.float32)

    # Step 2: Feed exact converged static equilibrium x_0 = x*, v_0 = 0 at dt=1/60s!
    tet_dyn = HeterogeneousTetSystem(
        rest=rest, tets=tets, tet_mu=mu, tet_lam=lam,
        tet_density=torch.full((len(tets),), float(mat["tet_density"]), dtype=torch.float32, device=device),
        pinned=pinned, dt=manifest.dt, gravity=float(mat["gravity"]),
    )
    sys_c = CoupledSystem(
        name=manifest.scene_id,
        dt=manifest.dt,
        device=device,
        tet=tet_dyn,
        tet_x0=x_star_f32,
        tet_v0=torch.zeros_like(x_star_f32),
        stiffness_span=float(band_young.max() / band_young.min()),
        mass_ratio=1.0,
        combination="tet",
    )
    return CoupledSmoothProblem(manifest=manifest, system=sys_c)


def _build_canary_mild_contact(manifest: SceneManifest, device: torch.device) -> ClothIPCProblem:
    mp = manifest.mesh_params
    mat = manifest.material_params
    v_np, f_np, slices = _make_cloth_layers_np(
        int(mp["nx"]), int(mp["ny"]),
        length_x=float(mp["side"]), width_z=float(mp["side"]),
        y_levels=[float(mp["drop_height"])],
    )
    rest = torch.as_tensor(v_np, dtype=torch.float32, device=device)
    faces = torch.as_tensor(f_np, dtype=torch.long, device=device)
    cloth_mat = Material(
        density=float(mat["density"]),
        tri_ke=float(mat["tri_ke"]),
        tri_ka=float(mat["tri_ka"]),
        edge_ke=float(mat["edge_ke"]),
        friction=float(mat["friction"]),
    )
    d_hat = float(mat["d_hat"])
    phys = PhysicsConfig(
        dt=manifest.dt,
        gravity=float(mat["gravity"]),
        body_contact_radius=d_hat,
        body_contact_stiffness=float(mat["contact_k"]),
        cloth_contact_radius=d_hat,
        cloth_contact_stiffness=float(mat["contact_k"]),
        contact_model=manifest.energy_contract,
        barrier_eps=float(mat["barrier_eps"]),
    )
    sol_cfg = SolverConfig(
        cuda_graph=False,
        dat=True,
        query_radius=float(mat["query_radius"]),
        dat_gamma=float(mat["dat_gamma"]),
    )
    model = ModelBuilder(rest, faces).build(cloth_mat, phys, filter_rings=sol_cfg.filter_rings)

    gs = float(mp["ground_side"])
    gt = float(mp["ground_thickness"])
    g_verts_np, g_faces_np = _make_watertight_box_np((gs, gt, gs), center=(0.0, -0.5 * gt, 0.0), subdiv_xz=4)
    g_verts = torch.as_tensor(g_verts_np, dtype=torch.float32, device=device)
    g_faces = torch.as_tensor(g_faces_np, dtype=torch.long, device=device)

    def body_at(_t: float) -> torch.Tensor:
        return g_verts.clone()

    def rigid_boxes_fn(b: torch.Tensor) -> list[tuple[np.ndarray, np.ndarray]]:
        bn = b.detach().cpu().numpy().astype(np.float64)
        return [(bn.min(axis=0), bn.max(axis=0))]

    def slabs_fn(b: torch.Tensor) -> list[tuple[int, float, float]]:
        y_top = float(b[:, 1].max().item())
        return [(1, y_top, +1.0)]

    return ClothIPCProblem(
        manifest=manifest,
        model=model,
        solver_config=sol_cfg,
        body_faces=g_faces,
        body_at=body_at,
        rigid_boxes_fn=rigid_boxes_fn,
        slabs_fn=slabs_fn,
        layer_slices=slices,
        moving_body=False,
    )


def _build_dual_plate_problem(
    manifest: SceneManifest,
    device: torch.device,
    *,
    y_levels: list[float],
    nx: int,
    ny: int,
    length_x: float,
    width_z: float,
    plate_lx: float,
    plate_lz: float,
    plate_thick: float,
    plate_half_gap_fn: Any,
    ripple_amp: float = 0.0,
    pinned_mask: torch.Tensor | None = None,
    pins_at: Any = None,
    moving_body: bool = True,
) -> ClothIPCProblem:
    """Shared deterministic constructor for dual-plate cloth scenes (jam, bilateral pinch, narrow slide)."""
    mat = manifest.material_params
    v_np, f_np, slices = _make_cloth_layers_np(
        nx, ny, length_x=length_x, width_z=width_z, y_levels=y_levels, ripple_amp=ripple_amp
    )
    rest = torch.as_tensor(v_np, dtype=torch.float32, device=device)
    faces = torch.as_tensor(f_np, dtype=torch.long, device=device)
    d_hat = float(mat["d_hat"])
    cloth_mat = Material(
        density=float(mat["density"]),
        tri_ke=float(mat["tri_ke"]),
        tri_ka=float(mat["tri_ka"]),
        edge_ke=float(mat["edge_ke"]),
        friction=float(mat["friction"]),
    )
    phys = PhysicsConfig(
        dt=manifest.dt,
        gravity=float(mat["gravity"]),
        body_contact_radius=d_hat,
        body_contact_stiffness=float(mat["contact_k"]),
        cloth_contact_radius=d_hat,
        cloth_contact_stiffness=float(mat["contact_k"]),
        contact_model=manifest.energy_contract,
        barrier_eps=float(mat["barrier_eps"]),
    )
    sol_cfg = SolverConfig(
        cuda_graph=False,
        dat=True,
        query_radius=float(mat["query_radius"]),
        dat_gamma=float(mat["dat_gamma"]),
    )
    model = ModelBuilder(rest, faces, pinned=pinned_mask).build(cloth_mat, phys, filter_rings=sol_cfg.filter_rings)

    # Bottom plate (component 0) and top plate (component 1), both watertight boxes
    p_verts_np, p_faces_np = _make_watertight_box_np((plate_lx, plate_thick, plate_lz), center=(0.0, 0.0, 0.0), subdiv_xz=4)
    n_pv = len(p_verts_np)
    base_plate = torch.as_tensor(p_verts_np, dtype=torch.float32, device=device)
    body_faces = torch.as_tensor(
        np.concatenate((p_faces_np, p_faces_np + n_pv), axis=0), dtype=torch.long, device=device
    )

    def body_at(t: float) -> torch.Tensor:
        hg = float(plate_half_gap_fn(t))
        bot = base_plate.clone()
        bot[:, 1] -= hg + 0.5 * plate_thick
        top = base_plate.clone()
        top[:, 1] += hg + 0.5 * plate_thick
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
        pins_at=pins_at,
        rigid_boxes_fn=rigid_boxes_fn,
        slabs_fn=slabs_fn,
        layer_slices=slices,
        rigid_component_slices=[slice(0, n_pv), slice(n_pv, 2 * n_pv)],
        moving_body=moving_body,
    )


def _build_canary_impossible_jam(manifest: SceneManifest, device: torch.device) -> ClothIPCProblem:
    mp = manifest.mesh_params
    hg0 = float(mp["init_half_gap"])
    hg_tgt = float(mp["target_half_gap"])  # Infeasible overlap past y=0
    t_total = manifest.num_frames * manifest.dt

    def half_gap(t: float) -> float:
        u = _smoothstep(t / max(0.50 * t_total, 1e-6))
        return (1.0 - u) * hg0 + u * hg_tgt

    return _build_dual_plate_problem(
        manifest,
        device,
        y_levels=[0.0],
        nx=int(mp["nx"]),
        ny=int(mp["ny"]),
        length_x=float(mp["side"]),
        width_z=float(mp["side"]),
        plate_lx=float(mp["plate_side"]),
        plate_lz=float(mp["plate_side"]),
        plate_thick=float(mp["plate_thickness"]),
        plate_half_gap_fn=half_gap,
        moving_body=True,
    )


# ---------------------------------------------------------------------------
# Tier 1 Batch 1 (4 Critical Atomic Probes)
# ---------------------------------------------------------------------------


def _build_spec_hetero_beam(manifest: SceneManifest, device: torch.device) -> CoupledSmoothProblem:
    mp = manifest.mesh_params
    mat = manifest.material_params
    nx, ny, nz = mp["tet_cells"]
    cell = float(mp["tet_cell_size"])
    rest_np, tets_np = _cuboid_tets(nx, ny, nz, cell)
    rest = torch.as_tensor(rest_np, dtype=torch.float32, device=device)
    tets = torch.as_tensor(tets_np, dtype=torch.long, device=device)
    pinned = rest[:, 0] <= 1e-6

    band_young = np.asarray(mat["band_young"], dtype=np.float64)
    cx = rest_np[tets_np].mean(axis=1)[:, 0]
    band_idx = np.clip(np.floor((cx / max(nx * cell, 1e-8)) * len(band_young)).astype(np.int64), 0, len(band_young) - 1)
    young_per_tet = band_young[band_idx]
    nu = float(mat["tet_nu"])
    mu = torch.as_tensor(young_per_tet / (2.0 * (1.0 + nu)), dtype=torch.float32, device=device)
    lam = torch.as_tensor(young_per_tet * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)), dtype=torch.float32, device=device) + mu

    tet = HeterogeneousTetSystem(
        rest=rest,
        tets=tets,
        tet_mu=mu,
        tet_lam=lam,
        tet_density=torch.full((len(tets),), float(mat["tet_density"]), dtype=torch.float32, device=device),
        pinned=pinned,
        dt=manifest.dt,
        gravity=float(mat["gravity"]),
    )
    # Initial linear ramp downward velocity along beam length (0 at clamp, tip_vel_y at free end)
    x_frac = (rest[:, 0] / max(nx * cell, 1e-8)).clamp(0.0, 1.0)
    v0 = torch.zeros_like(rest)
    v0[:, 1] = float(mat["tip_vel_y"]) * x_frac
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


def _build_cnt_bilateral_pinch(manifest: SceneManifest, device: torch.device) -> ClothIPCProblem:
    mp = manifest.mesh_params
    layers = int(mp["layers"])
    lgap = float(mp["init_layer_gap"])
    y_levels = [(k - 0.5 * (layers - 1)) * lgap for k in range(layers)]
    hg0 = 0.5 * (layers - 1) * lgap + float(mp["init_plate_clearance"])
    hg_min = 0.5 * float(mp["min_total_gap"])
    t_total = manifest.num_frames * manifest.dt

    def half_gap(t: float) -> float:
        # Close smoothly during [0, 0.55 T], hold during [0.55 T, 0.80 T], partially release [0.80 T, T]
        u = t / max(t_total, 1e-6)
        if u <= 0.55:
            s = _smoothstep(u / 0.55)
            return (1.0 - s) * hg0 + s * hg_min
        if u <= 0.80:
            return hg_min
        s = _smoothstep((u - 0.80) / 0.20)
        return (1.0 - s) * hg_min + s * (hg_min + 0.35 * (hg0 - hg_min))

    return _build_dual_plate_problem(
        manifest,
        device,
        y_levels=y_levels,
        nx=int(mp["nx"]),
        ny=int(mp["ny"]),
        length_x=float(mp["side"]),
        width_z=float(mp["side"]),
        plate_lx=float(mp["plate_side"]),
        plate_lz=float(mp["plate_side"]),
        plate_thick=float(mp["plate_thickness"]),
        plate_half_gap_fn=half_gap,
        moving_body=True,
    )


def _build_cnt_narrow_slide(manifest: SceneManifest, device: torch.device) -> ClothIPCProblem:
    mp = manifest.mesh_params
    mat = manifest.material_params
    nx, ny = int(mp["nx"]), int(mp["ny"])
    lx, wz = float(mp["length"]), float(mp["width"])
    hg = float(mp["slot_half_gap"])
    pull_speed = float(mat["pull_speed"])

    # Pin leading edge (i == nx - 1) to pull tangentially along +x inside the fixed narrow slot
    ids = torch.arange(nx * ny, device=device, dtype=torch.long).reshape(nx, ny)
    pin_mask = torch.zeros(nx * ny, dtype=torch.bool, device=device)
    pin_mask[ids[-1, :]] = True

    # Precompute initial pinned coords matching _make_cloth_layers_np
    v_np, _, _ = _make_cloth_layers_np(
        nx, ny, length_x=lx, width_z=wz, y_levels=[0.0], ripple_amp=float(mp["init_ripple_amp"])
    )
    pin_rest = torch.as_tensor(v_np, dtype=torch.float32, device=device)[pin_mask].clone()
    # Keep pinned leading edge strictly at slot midplane y=0 while pulling along +x
    pin_rest[:, 1] = 0.0

    def pins_at(t: float) -> torch.Tensor:
        out = pin_rest.clone()
        out[:, 0] += pull_speed * t
        return out

    return _build_dual_plate_problem(
        manifest,
        device,
        y_levels=[0.0],
        nx=nx,
        ny=ny,
        length_x=lx,
        width_z=wz,
        plate_lx=float(mp["plate_length"]),
        plate_lz=float(mp["plate_width"]),
        plate_thick=float(mp["plate_thickness"]),
        plate_half_gap_fn=lambda _t: hg,
        ripple_amp=float(mp["init_ripple_amp"]),
        pinned_mask=pin_mask,
        pins_at=pins_at,
        moving_body=False,
    )


def _build_cnt_rod_cross(manifest: SceneManifest, device: torch.device) -> RodEEIPCProblem:
    mp = manifest.mesh_params
    mat = manifest.material_params
    n_per = int(mp["n_verts_per_rod"])
    length = float(mp["length"])
    half_y = float(mp["init_half_sep_y"])
    pre_tension = float(mp["pre_tension_ratio"])

    s = np.linspace(-0.5 * length, 0.5 * length, n_per)
    # Rod A along X at y = +half_y, z = 0
    rod_a = np.stack((s, np.full(n_per, +half_y), np.zeros(n_per)), axis=-1)
    # Rod B along Z at y = -half_y, x = 0
    rod_b = np.stack((np.zeros(n_per), np.full(n_per, -half_y), s), axis=-1)
    rest_np = np.concatenate((rod_a, rod_b), axis=0)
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
    mpl = float(mat["mass_per_len"])
    mass.index_add_(0, edges[:, 0], 0.5 * mpl * seg_len)
    mass.index_add_(0, edges[:, 1], 0.5 * mpl * seg_len)

    pinned = torch.zeros(2 * n_per, dtype=torch.bool, device=device)
    pin_ids = [0, n_per - 1, n_per, 2 * n_per - 1]
    pinned[pin_ids] = True

    # Shrunk rest pose gives exact initial pre-tension when initialized at taut `rest`
    rest_unstretched = rest.clone()
    rest_unstretched[:n_per, 0] *= pre_tension
    rest_unstretched[n_per:, 2] *= pre_tension
    rod = RodSystem(
        rest=rest_unstretched,
        edges=edges,
        hinges=hinges,
        stretch_stiffness=torch.full((len(edges),), float(mat["k_stretch"]), dtype=torch.float32, device=device),
        bend_stiffness=torch.full((len(hinges),), float(mat["k_bend"]), dtype=torch.float32, device=device),
        mass=mass,
        pinned=pinned,
        dt=manifest.dt,
        gravity=float(mat["gravity"]),
    )

    pin_rest = rest[pinned].clone()
    t_total = manifest.num_frames * manifest.dt
    close_y = float(mat["cross_close_y"])
    sweep = float(mat["lateral_sweep"])

    def pins_at(t: float) -> torch.Tensor:
        u = _smoothstep(t / max(t_total, 1e-6))
        p = pin_rest.clone()
        # Rod A endpoints (indices 0, 1 in pin_rest) drive down in -y and sweep along +z
        p[0:2, 1] = pin_rest[0:2, 1] - u * close_y
        p[0:2, 2] = pin_rest[0:2, 2] + u * sweep
        # Rod B endpoints (indices 2, 3 in pin_rest) drive up in +y and sweep along -x
        p[2:4, 1] = pin_rest[2:4, 1] + u * close_y
        p[2:4, 0] = pin_rest[2:4, 0] - u * sweep
        return p

    sol_cfg = SolverConfig(
        cuda_graph=False,
        dat=True,
        query_radius=float(mat["query_radius"]),
        dat_gamma=float(mat["dat_gamma"]),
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
        barrier_eps=float(mat["barrier_eps"]),
        friction=float(mat["friction"]),
        friction_eps=float(mat["friction_eps"]),
        solver_config=sol_cfg,
        initial_positions=rest,
    )


def _build_spec_membrane_lock(manifest: SceneManifest, device: torch.device) -> CoupledSmoothProblem:
    mp = manifest.mesh_params
    mat = manifest.material_params
    nx, ny = int(mp["nx"]), int(mp["ny"])
    side = float(mp["side"])
    v_np, f_np, _ = _make_cloth_layers_np(nx, ny, length_x=side, width_z=side, y_levels=[0.0])
    # Pin two adjacent corners (0,0) and (nx-1, 0) so the cloth drapes under gravity with extreme membrane stretch/bend ratio
    pinned = torch.zeros(len(v_np), dtype=torch.bool, device=device)
    pinned[0] = True
    pinned[(nx - 1) * ny] = True

    rest = torch.as_tensor(v_np, dtype=torch.float32, device=device)
    faces = torch.as_tensor(f_np, dtype=torch.long, device=device)
    phys = PhysicsConfig(dt=manifest.dt, gravity=float(mat["gravity"]), body_contact_stiffness=0.0, cloth_contact_stiffness=0.0)
    material = Material(
        density=float(mat["density"]),
        tri_ke=float(mat["tri_ke"]),
        tri_ka=float(mat["tri_ka"]),
        edge_ke=float(mat["edge_ke"]),
        friction=0.0,
    )
    cloth_model = ModelBuilder(rest, faces, pinned=pinned).build(material, phys)
    sys_c = CoupledSystem(
        name=manifest.scene_id,
        dt=manifest.dt,
        device=device,
        cloth_model=cloth_model,
        cloth_x0=cloth_model.rest.clone(),
        cloth_v0=torch.zeros_like(cloth_model.rest),
        stiffness_span=float(mat["tri_ke"]) / max(float(mat["edge_ke"]), 1e-12),
        mass_ratio=1.0,
        combination="cloth",
    )
    return CoupledSmoothProblem(manifest=manifest, system=sys_c)


def _build_spec_incomp_squash(manifest: SceneManifest, device: torch.device) -> CoupledSmoothProblem:
    mp = manifest.mesh_params
    mat = manifest.material_params
    nx, ny, nz = mp["tet_cells"]
    cell = float(mp["tet_cell_size"])
    rest_np, tets_np = _cuboid_tets(nx, ny, nz, cell)
    rest = torch.as_tensor(rest_np, dtype=torch.float32, device=device)
    tets = torch.as_tensor(tets_np, dtype=torch.long, device=device)
    h_total = ny * cell
    bot_mask = rest[:, 1] <= 1e-6
    top_mask = rest[:, 1] >= h_total - 1e-6
    pinned = bot_mask | top_mask

    young = float(mat["tet_young"])
    nu = float(mat["tet_nu"])
    mu = young / (2.0 * (1.0 + nu))
    lam = young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)) + mu
    tet = HeterogeneousTetSystem(
        rest=rest,
        tets=tets,
        tet_mu=torch.full((len(tets),), mu, dtype=torch.float32, device=device),
        tet_lam=torch.full((len(tets),), lam, dtype=torch.float32, device=device),
        tet_density=torch.full((len(tets),), float(mat["tet_density"]), dtype=torch.float32, device=device),
        pinned=pinned,
        dt=manifest.dt,
        gravity=float(mat["gravity"]),
    )
    pin_rest = rest[pinned].clone()
    top_in_pinned = top_mask[pinned]
    max_disp = float(mat["compress_frac"]) * h_total
    t_total = manifest.num_frames * manifest.dt

    def pins_fn(t: float) -> torch.Tensor:
        u = _smoothstep(t / max(t_total, 1e-6))
        out = pin_rest.clone()
        out[top_in_pinned, 1] = pin_rest[top_in_pinned, 1] - u * max_disp
        return out

    sys_c = CoupledSystem(
        name=manifest.scene_id,
        dt=manifest.dt,
        device=device,
        tet=tet,
        tet_x0=rest.clone(),
        tet_v0=torch.zeros_like(rest),
        stiffness_span=float(lam / max(mu, 1e-8)),
        mass_ratio=1.0,
        combination="tet",
    )
    return CoupledSmoothProblem(manifest=manifest, system=sys_c, pins_fn=pins_fn)


def _build_nonlin_long_whip(manifest: SceneManifest, device: torch.device) -> CoupledSmoothProblem:
    mp = manifest.mesh_params
    mat = manifest.material_params
    n_verts = int(mp["n_verts"])
    length = float(mp["length"])
    xs = np.linspace(0.0, length, n_verts, dtype=np.float64)
    rest_np = np.stack((xs, np.zeros_like(xs), np.zeros_like(xs)), axis=-1)
    rest = torch.as_tensor(rest_np, dtype=torch.float32, device=device)

    idx = torch.arange(n_verts, dtype=torch.long, device=device)
    edges = torch.stack((idx[:-1], idx[1:]), dim=1)
    hinges = torch.stack((idx[:-2], idx[1:-1], idx[2:]), dim=1)
    seg_len = (rest[edges[:, 1]] - rest[edges[:, 0]]).norm(dim=-1)
    mass = torch.zeros(n_verts, dtype=torch.float32, device=device)
    mpl = float(mat["mass_per_len"])
    mass.index_add_(0, edges[:, 0], 0.5 * mpl * seg_len)
    mass.index_add_(0, edges[:, 1], 0.5 * mpl * seg_len)
    pinned = torch.zeros(n_verts, dtype=torch.bool, device=device)
    pinned[0] = True

    rod = RodSystem(
        rest=rest,
        edges=edges,
        hinges=hinges,
        stretch_stiffness=torch.full((len(edges),), float(mat["k_stretch"]), dtype=torch.float32, device=device),
        bend_stiffness=torch.full((len(hinges),), float(mat["k_bend"]), dtype=torch.float32, device=device),
        mass=mass,
        pinned=pinned,
        dt=manifest.dt,
        gravity=float(mat["gravity"]),
    )
    pin_rest = rest[pinned].clone()
    amp = float(mat["whip_amp"])
    t_jerk = 0.45 * manifest.num_frames * manifest.dt

    def pins_fn(t: float) -> torch.Tensor:
        out = pin_rest.clone()
        if t <= t_jerk:
            u = t / max(t_jerk, 1e-6)
            out[0, 1] = pin_rest[0, 1] + amp * math.sin(math.pi * u)
            out[0, 0] = pin_rest[0, 0] - 0.5 * amp * _smoothstep(u)
        else:
            out[0, 0] = pin_rest[0, 0] - 0.5 * amp
        return out

    sys_c = CoupledSystem(
        name=manifest.scene_id,
        dt=manifest.dt,
        device=device,
        rod=rod,
        rod_x0=rest.clone(),
        rod_v0=torch.zeros_like(rest),
        stiffness_span=float(mat["k_stretch"]) / max(float(mat["k_bend"]), 1e-6),
        mass_ratio=1.0,
        combination="rod",
    )
    return CoupledSmoothProblem(manifest=manifest, system=sys_c, pins_fn=pins_fn)


def _build_coupled_4way_swing(manifest: SceneManifest, device: torch.device) -> CoupledSmoothProblem:
    """4-way ABD + Tet + Cloth + Rod coupled pendulum swing (shared by nonlin_coupled_4way & time_large_dt_coupled)."""
    mp = manifest.mesh_params
    mat = manifest.material_params

    # 1. ABD rigid link suspended at y = -rod_length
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
    abd_x0 = abd.rest_positions(abd_center)  # (4, 3), slice [0:4]

    # 2. Volumetric Tet payload attached under -y face of ABD body
    nx_t, ny_t, nz_t = mp["tet_cells"]
    cell = float(mp["tet_cell_size"])
    tet_np, tets_np = _cuboid_tets(nx_t, ny_t, nz_t, cell)
    tet_np[:, 0] -= 0.5 * nx_t * cell
    tet_np[:, 1] += -rod_len - ext[1] - ny_t * cell - 0.004
    tet_np[:, 2] -= 0.5 * nz_t * cell
    tet_rest = torch.as_tensor(tet_np, dtype=torch.float32, device=device)
    tets = torch.as_tensor(tets_np, dtype=torch.long, device=device)
    young = float(mat["tet_young"])
    nu = float(mat["tet_nu"])
    mu = young / (2.0 * (1.0 + nu))
    lam = young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)) + mu
    tet = HeterogeneousTetSystem(
        rest=tet_rest,
        tets=tets,
        tet_mu=torch.full((len(tets),), mu, dtype=torch.float32, device=device),
        tet_lam=torch.full((len(tets),), lam, dtype=torch.float32, device=device),
        tet_density=torch.full((len(tets),), float(mat["tet_density"]), dtype=torch.float32, device=device),
        pinned=torch.zeros(len(tet_rest), dtype=torch.bool, device=device),
        dt=manifest.dt,
        gravity=float(mat["gravity"]),
    )

    # 3. Trailing Cloth banner attached to +x face of ABD body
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

    # 4. Suspension 1D Rod from origin (0, 0, 0) [pinned] down to top of ABD body (0, -rod_len, 0)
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

    # Initial swing velocity proportional to distance below pivot (y=0)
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

    # Global offsets in CoupledSystem: [abd, tet, cloth, rod]
    off_tet = 4
    off_cloth = off_tet + len(tet_rest)
    off_rod = off_cloth + len(cloth_model.rest)

    # Couplings to ABD body (local coords = world - abd_center)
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

    # Also add a weak cross-domain cloth-to-tet tether so all 4 subdomains form a cyclic coupled graph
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
        stiffness_span=float(mat["abd_ortho_k"]) / max(float(mat["edge_ke"]), 1e-3),
        mass_ratio=max(abd_mass / float(cloth_model.vertex_mass.mean().item()), 1.0),
        combination="4way",
    )
    return CoupledSmoothProblem(manifest=manifest, system=sys_c)


# ---------------------------------------------------------------------------
# Public Scene Factory
# ---------------------------------------------------------------------------


_BUILDERS = {
    "canary_se3_free": _build_canary_se3_free,
    "canary_equilibrium": _build_canary_equilibrium,
    "canary_mild_contact": _build_canary_mild_contact,
    "canary_impossible_jam": _build_canary_impossible_jam,
    "spec_hetero_beam": _build_spec_hetero_beam,
    "spec_membrane_lock": _build_spec_membrane_lock,
    "spec_incomp_squash": _build_spec_incomp_squash,
    "nonlin_long_whip": _build_nonlin_long_whip,
    "nonlin_coupled_4way": _build_coupled_4way_swing,
    "cnt_bilateral_pinch": _build_cnt_bilateral_pinch,
    "cnt_narrow_slide": _build_cnt_narrow_slide,
    "cnt_rod_cross": _build_cnt_rod_cross,
    "time_large_dt_coupled": _build_coupled_4way_swing,
}


def build_scene(
    scene_id: str,
    device: torch.device | str = "cuda",
    *,
    allow_holdout: bool = False,
) -> BenchProblem:
    manifest = get_manifest(scene_id, allow_holdout=allow_holdout)
    dev = torch.device(device)
    if scene_id in _BUILDERS:
        return _BUILDERS[scene_id](manifest, dev)
    from .scenes_tier1_extra import TIER1_EXTRA_BUILDERS, build_tier1_extra_scene
    from .scenes_tier2_manip import TIER2_MANIP_BUILDERS, build_tier2_manip_scene
    from .scenes_tier2_wave2 import TIER2_MANIP_WAVE2_BUILDERS, build_tier2_wave2_scene
    from .scenes_tier3_holdout import TIER3_HOLDOUT_BUILDERS, build_tier3_holdout_scene

    if scene_id in TIER1_EXTRA_BUILDERS:
        return build_tier1_extra_scene(manifest, dev)
    if scene_id in TIER2_MANIP_BUILDERS:
        return build_tier2_manip_scene(manifest, dev)
    if scene_id in TIER2_MANIP_WAVE2_BUILDERS:
        return build_tier2_wave2_scene(manifest, dev)
    if scene_id in TIER3_HOLDOUT_BUILDERS:
        return build_tier3_holdout_scene(manifest, dev, allow_holdout=allow_holdout)
    raise NotImplementedError(
        f"Scene {scene_id!r} is registered in the taxonomy (tier={manifest.tier}) "
        f"but its procedural builder is not yet implemented ({list(UNIFIED_CORE_SCENE_IDS)})."
    )


def build_batch1_scenes(device: torch.device | str = "cuda") -> dict[str, BenchProblem]:
    return {sid: build_scene(sid, device) for sid in BATCH1_SCENE_IDS}
