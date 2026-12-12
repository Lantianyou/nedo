"""Tier-2 Flagship Coupled Manipulation scenes and specialized IPC BenchProblems for NeDO V2 (`bench_v2`).

Implements 4 flagship 120-frame manipulation scenes:
  1. `manip_sheet_insert`       — flexible sheet pushed into an angled watertight chamfered narrow slot (ClothIPC)
  2. `manip_cloth_pinch_lift`   — 3-layer cloth stack pinched off a table overhang & lifted against gravity (ClothIPC)
  3. `manip_cable_peg_wrap`     — 45-vert high-stretch cable S-wrapped around 3 rigid cylindrical pegs (RodPegIPC)
  4. `manip_soft_grasp_rotate`  — near-incompressible (nu=0.48) soft tet cube grasped & rotated 180 deg (TetIPC)
"""
from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import torch

from ..collision.dat import DAT
from ..collision.hash import Detector
from ..collision.topology import contact_filter_keys
from ..config import Material, PhysicsConfig, SolverConfig
from ..energy.tet_hessian import HeterogeneousTetSystem, tet_deformation_det
from ..model import ModelBuilder
from ..physics.coupled import _rod_energy_f64, _tet_energy_f64
from ..physics.rod import RodSystem
from ..scenes import _cuboid_tets
from ..state import ContactPairs, ContactSnapshot
from .manifest import SceneManifest
from .penetration import PenetrationReport
from .problem import (
    BenchProblem,
    ClothIPCProblem,
    FrameControl,
    ProjectionOutcome,
    StepContext,
    _Codim2EdgeMesh,
    _ee_contact_eval_f32,
    _friction_work_f64,
    _ipc_potential_f64,
    _segment_closest_params_f64,
)
from .scenes_batch1 import _make_cloth_layers_np, _make_watertight_box_np, _smoothstep

TIER2_MANIP_WAVE1_SCENE_IDS: tuple[str, ...] = (
    "manip_sheet_insert",
    "manip_cloth_pinch_lift",
    "manip_cable_peg_wrap",
    "manip_soft_grasp_rotate",
)


# ---------------------------------------------------------------------------
# 1. manip_sheet_insert (Watertight Chamfer Funnel + Narrow Slot ClothIPC)
# ---------------------------------------------------------------------------


def _make_extruded_chamfer_block_np(
    poly_xy: list[tuple[float, float]],
    z_min: float,
    z_max: float,
    *,
    subdiv_edge: int = 4,
    subdiv_z: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a closed, outward-oriented watertight extruded prism from a CCW 2D polygon in XY."""
    # Subdivide boundary edges so spatial-hash triangle extents stay compact
    ring: list[tuple[float, float]] = []
    n_orig = len(poly_xy)
    for i in range(n_orig):
        p0 = np.asarray(poly_xy[i], dtype=np.float64)
        p1 = np.asarray(poly_xy[(i + 1) % n_orig], dtype=np.float64)
        for k in range(subdiv_edge):
            u = k / float(subdiv_edge)
            pt = (1.0 - u) * p0 + u * p1
            ring.append((float(pt[0]), float(pt[1])))
    m = len(ring)
    ring_xy = np.asarray(ring, dtype=np.float64)
    center_xy = ring_xy.mean(axis=0)

    zs = np.linspace(z_min, z_max, subdiv_z + 1, dtype=np.float64)
    verts_list: list[np.ndarray] = []
    for z in zs:
        layer = np.column_stack((ring_xy, np.full(m, z, dtype=np.float64)))
        verts_list.append(layer)
    # Two cap centers for exact fan triangulation (convex polygon)
    c_back = np.array([[center_xy[0], center_xy[1], z_min]], dtype=np.float64)
    c_front = np.array([[center_xy[0], center_xy[1], z_max]], dtype=np.float64)
    verts = np.concatenate((*verts_list, c_back, c_front), axis=0)
    idx_c_back = (subdiv_z + 1) * m
    idx_c_front = idx_c_back + 1

    faces: list[tuple[int, int, int]] = []
    # Side quads: for CCW ring in XY, outward normal along +z cross (p_{i+1} - p_i)
    for kz in range(subdiv_z):
        base0 = kz * m
        base1 = (kz + 1) * m
        for i in range(m):
            j = (i + 1) % m
            a, b = base0 + i, base0 + j
            c, d = base1 + j, base1 + i
            faces.append((a, b, c))
            faces.append((a, c, d))
    # Back cap (z = z_min, outward normal -z): CW in XY
    for i in range(m):
        j = (i + 1) % m
        faces.append((idx_c_back, j, i))
    # Front cap (z = z_max, outward normal +z): CCW in XY
    front_base = subdiv_z * m
    for i in range(m):
        j = (i + 1) % m
        faces.append((idx_c_front, front_base + i, front_base + j))

    v_arr = verts.astype(np.float64)
    f_arr = np.asarray(faces, dtype=np.int64)
    # Verify positive signed volume (outward normals)
    v0, v1, v2 = v_arr[f_arr[:, 0]], v_arr[f_arr[:, 1]], v_arr[f_arr[:, 2]]
    vol = float(np.einsum("ij,ij->i", v0, np.cross(v1, v2)).sum() / 6.0)
    if vol < 0.0:
        f_arr = f_arr[:, [0, 2, 1]]
    return v_arr, f_arr


class ChamferSlotClothIPCProblem(ClothIPCProblem):
    """ClothIPCProblem with exact analytical chamfered funnel + channel penetration audit."""

    def __init__(
        self,
        *,
        x_entry: float,
        x_throat: float,
        x_exit: float,
        z_half: float,
        funnel_hg: float,
        slot_hg: float,
        block_outer_y: float,
        **kwargs,
    ) -> None:
        self._x_entry = float(x_entry)
        self._x_throat = float(x_throat)
        self._x_exit = float(x_exit)
        self._z_half = float(z_half)
        self._funnel_hg = float(funnel_hg)
        self._slot_hg = float(slot_hg)
        self._block_outer_y = float(block_outer_y)
        super().__init__(**kwargs)

    def _channel_half_gap(self, x_val: np.ndarray) -> np.ndarray:
        t = np.clip((x_val - self._x_entry) / max(self._x_throat - self._x_entry, 1e-8), 0.0, 1.0)
        return (1.0 - t) * self._funnel_hg + t * self._slot_hg

    def audit_penetrations(
        self,
        x_prev: torch.Tensor,
        x_curr: torch.Tensor,
        body_prev: torch.Tensor | None = None,
        body_curr: torch.Tensor | None = None,
    ) -> PenetrationReport:
        del body_prev, body_curr
        p0 = x_prev.detach().cpu().numpy().astype(np.float64)
        p1 = x_curr.detach().cpu().numpy().astype(np.float64)

        in_xz = (
            (p1[:, 0] >= self._x_entry - 1e-7)
            & (p1[:, 0] <= self._x_exit + 1e-7)
            & (np.abs(p1[:, 2]) <= self._z_half + 1e-7)
        )
        pen = 0
        min_clear = float("inf")
        if bool(in_xz.any()):
            hg = self._channel_half_gap(p1[in_xz, 0])
            ay = np.abs(p1[in_xz, 1])
            inside_solid = (ay > hg + 1e-7) & (ay < self._block_outer_y - 1e-7)
            pen = int(inside_solid.sum())
            # Clearance to nearest funnel/channel wall (negative if inside solid)
            wall_clear = hg - ay
            min_clear = float(wall_clear.min())

        # Continuous tunneling check: vertices inside channel region crossing beyond wall
        in_xz0 = (p0[:, 0] >= self._x_entry) & (p0[:, 0] <= self._x_exit) & (np.abs(p0[:, 2]) <= self._z_half)
        both_in = in_xz0 & in_xz
        tunnel = 0
        if bool(both_in.any()):
            hg0 = self._channel_half_gap(p0[both_in, 0])
            hg1 = self._channel_half_gap(p1[both_in, 0])
            ok0 = np.abs(p0[both_in, 1]) <= hg0 + 1e-7
            bad1 = np.abs(p1[both_in, 1]) > hg1 + 1e-7
            tunnel = int((ok0 & bad1).sum())

        return PenetrationReport(
            body_penetrations=pen,
            self_intersections=0,
            tunneling_events=tunnel,
            min_clearance_m=min_clear,
        )

    def macroscopic_metrics(
        self,
        x_traj: torch.Tensor,
        body_traj: torch.Tensor | None,
        x_ref_traj: torch.Tensor | None,
    ) -> dict[str, float]:
        del body_traj
        lead_x0 = float(x_traj[0, :, 0].max().item())
        lead_x1 = float(x_traj[-1, :, 0].max().item())
        depth = max(0.0, lead_x1 - self._x_throat)
        out = {"insert_lead_dx_m": lead_x1 - lead_x0, "throat_insert_depth_m": depth}
        if x_ref_traj is not None:
            ref_dx = float(x_ref_traj[-1, :, 0].max().item() - x_ref_traj[0, :, 0].max().item())
            out["insert_ratio"] = (lead_x1 - lead_x0) / max(abs(ref_dx), 1e-6)
        return out


def _build_manip_sheet_insert(manifest: SceneManifest, device: torch.device) -> ChamferSlotClothIPCProblem:
    mp = manifest.mesh_params
    mat = manifest.material_params
    nx, ny = int(mp["nx"]), int(mp["ny"])
    lx, wz = float(mp["length"]), float(mp["width"])
    x_entry = float(mp.get("x_entry", -0.04))
    x_throat = float(mp.get("x_throat", 0.04))
    x_exit = float(mp.get("x_exit", 0.30))
    funnel_hg = float(mp.get("funnel_half_gap", 0.022))
    slot_hg = float(mp.get("slot_half_gap", 0.0024))
    block_outer_y = float(mp.get("block_outer_y", 0.045))
    z_half = float(mp.get("block_half_z", 0.11))
    tilt_deg = float(mp.get("entry_tilt_deg", 4.5))
    push_dist = float(mat.get("push_distance", 0.22))

    # Build sheet initially in x in [-0.25, -0.03] with slight upward tilt so tip contacts upper chamfer
    v_np, f_np, slices = _make_cloth_layers_np(nx, ny, length_x=lx, width_z=wz, y_levels=[0.0])
    # Shift x so leading edge starts just inside wide funnel mouth (x_lead = x_entry + 0.01)
    x_shift = (x_entry + 0.01) - float(v_np[:, 0].max())
    v_np[:, 0] += x_shift
    # Apply gentle entry tilt around trailing edge (keep y strictly within +/-0.015 < funnel_hg=0.022)
    x_tail = float(v_np[:, 0].min())
    tan_a = math.tan(math.radians(tilt_deg))
    v_np[:, 1] += (v_np[:, 0] - x_tail) * tan_a - 0.004

    rest = torch.as_tensor(v_np, dtype=torch.float32, device=device)
    faces = torch.as_tensor(f_np, dtype=torch.long, device=device)

    ids = torch.arange(nx * ny, dtype=torch.long, device=device).reshape(nx, ny)
    pinned = torch.zeros(nx * ny, dtype=torch.bool, device=device)
    # Pin trailing two columns (clamped gripper pushing sheet into funnel)
    pinned[ids[0, :]] = True
    pinned[ids[1, :]] = True

    d_hat = float(mat["d_hat"])
    cloth_mat = Material(
        density=float(mat.get("density", 0.28)),
        tri_ke=float(mat.get("tri_ke", 60.0)),
        tri_ka=float(mat.get("tri_ka", 120.0)),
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
        query_radius=float(mat.get("query_radius", 0.02)),
        dat_gamma=float(mat.get("dat_gamma", 0.85)),
    )
    model = ModelBuilder(rest, faces, pinned=pinned).build(cloth_mat, phys, filter_rings=sol_cfg.filter_rings)

    # Watertight lower and upper chamfered funnel blocks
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
    lo_v, lo_f = _make_extruded_chamfer_block_np(lower_poly, -z_half, z_half, subdiv_edge=4, subdiv_z=3)
    hi_v, hi_f = _make_extruded_chamfer_block_np(upper_poly, -z_half, z_half, subdiv_edge=4, subdiv_z=3)
    n_lo = len(lo_v)
    body_verts = torch.as_tensor(np.concatenate((lo_v, hi_v), axis=0), dtype=torch.float32, device=device)
    body_faces = torch.as_tensor(np.concatenate((lo_f, hi_f + n_lo), axis=0), dtype=torch.long, device=device)

    pin_rest = rest[pinned].clone()
    t_total = manifest.num_frames * manifest.dt

    def body_at(_t: float) -> torch.Tensor:
        return body_verts.clone()

    def pins_at(t: float) -> torch.Tensor:
        u = _smoothstep(t / max(t_total, 1e-6))
        out = pin_rest.clone()
        # Smoothly drive trailing edge along +x and align its y toward slot midplane y=0
        out[:, 0] = pin_rest[:, 0] + u * push_dist
        out[:, 1] = (1.0 - u) * pin_rest[:, 1]
        return out

    return ChamferSlotClothIPCProblem(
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
# 2. manip_cloth_pinch_lift (Table Overhang + Dual Finger Pinch & Lift 3-Layer)
# ---------------------------------------------------------------------------


def _build_manip_cloth_pinch_lift(manifest: SceneManifest, device: torch.device) -> ClothIPCProblem:
    mp = manifest.mesh_params
    mat = manifest.material_params
    nx, ny = int(mp["nx"]), int(mp["ny"])
    layers = int(mp["layers"])
    side = float(mp["side"])
    lgap = float(mp.get("init_layer_gap", 0.005))
    init_clr = float(mp.get("init_plate_clearance", 0.005))
    pinch_gap = float(mp.get("pinch_gap", 0.009))   # 4.5 * d_hat feasible pinch for 3 layers
    lift_dy = float(mat.get("lift_dy", 0.075))
    lift_dx = float(mat.get("lift_dx", 0.045))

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
        density=float(mat.get("density", 0.22)),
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
    model = ModelBuilder(rest, faces).build(cloth_mat, phys, filter_rings=sol_cfg.filter_rings)

    # 3 disjoint watertight rigid boxes:
    #   0. Static table under left side x in [-0.24, -0.01], y in [-0.02, 0.0]
    #   1. Moving bottom gripper finger under right overhang x in [+0.01, +0.13], y in [-0.02, 0.0]
    #   2. Moving top gripper finger above right overhang x in [+0.01, +0.13], y in [y_top_init, y_top_init+0.02]
    thick = 0.02
    t_v, t_f = _make_watertight_box_np((0.23, thick, 0.32), center=(-0.125, -0.5 * thick, 0.0), subdiv_xz=4)
    f_v, f_f = _make_watertight_box_np((0.12, thick, 0.24), center=(0.07, 0.0, 0.0), subdiv_xz=3)
    n_tv = len(t_v)
    n_fv = len(f_v)
    table_base = torch.as_tensor(t_v, dtype=torch.float32, device=device)
    finger_base = torch.as_tensor(f_v, dtype=torch.float32, device=device)

    body_faces = torch.as_tensor(
        np.concatenate((t_f, f_f + n_tv, f_f + n_tv + n_fv), axis=0),
        dtype=torch.long,
        device=device,
    )
    comp_slices = [
        slice(0, n_tv),
        slice(n_tv, n_tv + n_fv),
        slice(n_tv + n_fv, n_tv + 2 * n_fv),
    ]
    t_total = manifest.num_frames * manifest.dt

    def body_at(t: float) -> torch.Tensor:
        u = t / max(t_total, 1e-6)
        # Phase 1 [0, 0.30]: pinch top finger down; Phase 2 [0.30, 0.78]: lift & translate; Phase 3 [0.78, 1.0]: hold
        s_pinch = _smoothstep(u / 0.30)
        cur_gap = (1.0 - s_pinch) * y_top_init + s_pinch * pinch_gap
        s_lift = _smoothstep((u - 0.30) / 0.48) if u > 0.30 else 0.0
        dx = s_lift * lift_dx
        dy = s_lift * lift_dy

        bot_f = finger_base.clone()
        bot_f[:, 0] += dx
        bot_f[:, 1] += dy - 0.5 * thick
        top_f = finger_base.clone()
        top_f[:, 0] += dx
        top_f[:, 1] += dy + cur_gap + 0.5 * thick
        return torch.cat((table_base, bot_f, top_f), dim=0)

    def rigid_boxes_fn(b: torch.Tensor) -> list[tuple[np.ndarray, np.ndarray]]:
        bn = b.detach().cpu().numpy().astype(np.float64)
        out = []
        for sl in comp_slices:
            part = bn[sl]
            out.append((part.min(axis=0), part.max(axis=0)))
        return out

    return ClothIPCProblem(
        manifest=manifest,
        model=model,
        solver_config=sol_cfg,
        body_faces=body_faces,
        body_at=body_at,
        rigid_boxes_fn=rigid_boxes_fn,
        slabs_fn=None,
        layer_slices=slices,
        rigid_component_slices=comp_slices,
        moving_body=True,
    )


# ---------------------------------------------------------------------------
# 3. manip_cable_peg_wrap (Codim-2 Rod + Analytical Vertical Pegs IPC + CCD)
# ---------------------------------------------------------------------------


def _seg_peg_closest_f64(
    a: torch.Tensor,
    b: torch.Tensor,
    peg_centers_xz: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized closest-point parameter s in [0,1], radial vector (E, P, 3), and dist (E, P) in XZ."""
    # a, b: (E, 3); peg_centers_xz: (P, 2)
    a_xz = a[:, [0, 2]].unsqueeze(1)  # (E, 1, 2)
    b_xz = b[:, [0, 2]].unsqueeze(1)  # (E, 1, 2)
    c_xz = peg_centers_xz.unsqueeze(0)  # (1, P, 2)
    u = b_xz - a_xz
    u2 = (u * u).sum(dim=-1).clamp_min(1e-24)
    s = (((c_xz - a_xz) * u).sum(dim=-1) / u2).clamp(0.0, 1.0)  # (E, P)
    p_xz = a_xz + s.unsqueeze(-1) * u
    sep_xz = p_xz - c_xz  # (E, P, 2)
    dist = torch.sqrt((sep_xz * sep_xz).sum(dim=-1).clamp_min(1e-24))
    sep3 = torch.zeros((*sep_xz.shape[:-1], 3), dtype=a.dtype, device=a.device)
    sep3[..., 0] = sep_xz[..., 0]
    sep3[..., 2] = sep_xz[..., 1]
    return s, sep3, dist


class RodPegIPCProblem(BenchProblem):
    """Codim-2 rod wrapping around analytical vertical rigid cylindrical pegs with exact IPC + CCD/DAT."""

    def __init__(
        self,
        *,
        manifest: SceneManifest,
        rod: RodSystem,
        peg_centers_xz: torch.Tensor,  # (P, 2) float32
        peg_radii: torch.Tensor,       # (P,) float32
        pins_at: Callable[[float], torch.Tensor],
        d_hat: float,
        contact_k: float,
        barrier_eps: float,
        friction: float,
        friction_eps: float,
        solver_config: SolverConfig,
        initial_positions: torch.Tensor | None = None,
    ) -> None:
        device = rod.rest.device
        x0 = rod.rest.clone() if initial_positions is None else initial_positions.to(device=device, dtype=torch.float32)
        loops = torch.arange(len(x0), device=device, dtype=torch.int64).expand(2, -1)
        e_i64 = rod.edges.to(torch.int64)
        adj = torch.cat((e_i64.T, e_i64.T.flip(0), loops), dim=1)
        inertia_diag = (rod.vertex_mass / (rod.dt * rod.dt)).to(torch.float32)

        super().__init__(
            manifest=manifest,
            device=device,
            initial_positions=x0,
            initial_velocity=torch.zeros_like(x0),
            pinned=rod.pinned,
            inertia_diag=inertia_diag,
            adjacency=adj,
            d_hat=d_hat,
        )
        self.rod = rod
        self.peg_centers_xz = peg_centers_xz.to(device=device, dtype=torch.float32)
        self.peg_radii = peg_radii.to(device=device, dtype=torch.float32)
        self._pins_at = pins_at
        self.contact_k = float(contact_k)
        self.barrier_eps = float(barrier_eps)
        self.friction = float(friction)
        self.friction_eps = float(friction_eps)
        self.solver_config = solver_config

        empty_faces = torch.empty((0, 3), dtype=torch.long, device=device)
        vt_filter, ee_filter = contact_filter_keys(empty_faces, e_i64, len(rod.rest), solver_config.filter_rings)
        self._edge_mesh = _Codim2EdgeMesh(
            rest=rod.rest,
            faces=empty_faces,
            edges=e_i64,
            vertex_triangle_filter=vt_filter,
            edge_edge_filter=ee_filter,
            config=None,
        )
        self.detector = Detector(self._edge_mesh, solver_config)
        self.dat = DAT(self._edge_mesh, query_radius=solver_config.query_radius, gamma=solver_config.dat_gamma)
        self._empty_pairs = ContactPairs(
            *(torch.empty(0, dtype=torch.int32, device=device) for _ in range(4))
        )

        rep0 = self.audit_penetrations(self.initial_positions, self.initial_positions)
        if rep0.total_violations > 0 or rep0.min_clearance_m <= 1e-6:
            raise AssertionError(f"Scene {manifest.scene_id} failed hard init_penetrations==0 invariant: {rep0}")

    def control_at(self, frame: int) -> FrameControl:
        t_nxt = (frame + 1) * self.dt
        return FrameControl(pin_targets=self._pins_at(t_nxt).to(device=self.device, dtype=torch.float32))

    @torch.no_grad()
    def prepare_step(self, x: torch.Tensor, body_pos: torch.Tensor | None, ctrl: FrameControl) -> StepContext:
        del body_pos, ctrl
        pairs = self.detector.detect(x.float(), self.solver_config.query_radius, capture=False)
        ctx = StepContext(collision_snapshot=ContactSnapshot(x.float().clone(), pairs))
        ctx.contact_normals = self._peg_contact_normals(x.float())
        return ctx

    def _peg_contact_normals(self, x: torch.Tensor) -> torch.Tensor:
        x64 = x.double()
        edges = self.rod.edges.long()
        s, sep3, dist = _seg_peg_closest_f64(x64[edges[:, 0]], x64[edges[:, 1]], self.peg_centers_xz.double())
        gap = dist - self.peg_radii.double().unsqueeze(0)
        _, load = _ipc_potential_f64(gap, self.d_hat, self.contact_k, self.barrier_eps)
        nrm = sep3 / dist.clamp_min(1e-12).unsqueeze(-1)
        n_acc = torch.zeros((self.num_nodes, 3), dtype=torch.float64, device=self.device)
        w0 = ((1.0 - s) * load).unsqueeze(-1) * nrm  # (E, P, 3)
        w1 = (s * load).unsqueeze(-1) * nrm
        n_acc.index_add_(0, edges[:, 0], w0.sum(dim=1))
        n_acc.index_add_(0, edges[:, 1], w1.sum(dim=1))
        nn = n_acc.norm(dim=-1, keepdim=True)
        return torch.where(nn > 1e-12, n_acc / nn.clamp_min(1e-12), torch.zeros_like(n_acc)).to(x.dtype)

    def _eval_energy_f64_differentiable(
        self,
        x64: torch.Tensor,
        i64: torch.Tensor,
        c64: torch.Tensor,
        ctx: StepContext,
        *,
        x_lag: torch.Tensor | None = None,
    ) -> torch.Tensor:
        e = _rod_energy_f64(self.rod, x64, i64)
        edges = self.rod.edges.long()
        peg_c = self.peg_centers_xz.double()
        peg_r = self.peg_radii.double().unsqueeze(0)
        x_ref = x64.detach() if x_lag is None else x_lag.detach()

        # 1. Analytical segment-vs-vertical-peg IPC barrier + lagged Coulomb friction
        s, sep3, dist = _seg_peg_closest_f64(x64[edges[:, 0]], x64[edges[:, 1]], peg_c)
        gap = dist - peg_r
        peg_val, _ = _ipc_potential_f64(gap, self.d_hat, self.contact_k, self.barrier_eps)
        e = e + peg_val.sum()

        eps_f = self.friction_eps * self.dt
        if self.friction > 0.0 and eps_f > 0.0:
            with torch.no_grad():
                s_l, sep3_l, dist_l = _seg_peg_closest_f64(x_ref[edges[:, 0]], x_ref[edges[:, 1]], peg_c)
                gap_l = dist_l - peg_r
                _, load_l = _ipc_potential_f64(gap_l, self.d_hat, self.contact_k, self.barrier_eps)
                nrm_l = sep3_l / dist_l.clamp_min(1e-12).unsqueeze(-1)
            slip = (
                (1.0 - s_l).unsqueeze(-1) * (x64[edges[:, 0]] - c64[edges[:, 0]]).unsqueeze(1)
                + s_l.unsqueeze(-1) * (x64[edges[:, 1]] - c64[edges[:, 1]]).unsqueeze(1)
            )
            e = e + _friction_work_f64(slip, nrm_l, self.friction * load_l, eps_f).sum()

        # 2. Cable self-contact EE IPC
        pairs = ctx.collision_snapshot.contacts if ctx.collision_snapshot is not None else self._empty_pairs
        if pairs.edge_a.numel() > 0 and self.contact_k > 0.0:
            ea, eb = pairs.edge_a.long(), pairs.edge_b.long()
            a0_id, a1_id = edges[ea, 0], edges[ea, 1]
            b0_id, b1_id = edges[eb, 0], edges[eb, 1]
            a0, a1 = x64[a0_id], x64[a1_id]
            b0, b1 = x64[b0_id], x64[b1_id]
            se, te = _segment_closest_params_f64(a0, a1, b0, b1)
            sep = (a0 + se[:, None] * (a1 - a0)) - (b0 + te[:, None] * (b1 - b0))
            dist_e = torch.sqrt((sep * sep).sum(dim=-1).clamp_min(1e-24))
            ee_val, ee_load = _ipc_potential_f64(dist_e, self.d_hat, self.contact_k, self.barrier_eps)
            e = e + ee_val.sum()
            if self.friction > 0.0 and eps_f > 0.0:
                nrm_e = (sep / dist_e.clamp_min(1e-12)[:, None]).detach()
                slip_e = (
                    (1.0 - se)[:, None] * (x64[a0_id] - c64[a0_id])
                    + se[:, None] * (x64[a1_id] - c64[a1_id])
                    - (1.0 - te)[:, None] * (x64[b0_id] - c64[b0_id])
                    - te[:, None] * (x64[b1_id] - c64[b1_id])
                )
                e = e + _friction_work_f64(slip_e, nrm_e, self.friction * ee_load.detach(), eps_f).sum()
        return e

    @torch.no_grad()
    def eval_f32(
        self,
        x: torch.Tensor,
        inertial: torch.Tensor,
        current: torch.Tensor,
        ctx: StepContext,
        *,
        need_energy: bool = True,
        need_grad: bool = True,
        need_hess: bool = True,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        x32 = x.detach().to(device=self.device, dtype=torch.float32)
        i32 = inertial.detach().to(device=self.device, dtype=torch.float32)
        c32 = current.detach().to(device=self.device, dtype=torch.float32)

        e_r, g_r, h_r = self.rod.eval_all(x32, i32, need_energy=need_energy, need_grad=need_grad, need_hess=need_hess)
        pairs = ctx.collision_snapshot.contacts if ctx.collision_snapshot is not None else self._empty_pairs
        e_ee, g_ee, h_ee, _, _ = _ee_contact_eval_f32(
            x32, c32, self.rod.edges, pairs.edge_a, pairs.edge_b,
            radius=self.d_hat, stiffness=self.contact_k, barrier_eps=self.barrier_eps,
            friction=self.friction, friction_eps=self.friction_eps, dt=self.dt,
            need_energy=need_energy, need_grad=need_grad, need_hess=need_hess,
        )
        if e_r is not None and e_ee is not None:
            e_r = e_r + e_ee
        if g_r is not None and g_ee is not None:
            g_r = g_r + g_ee
        if h_r is not None and h_ee is not None:
            h_r = h_r + h_ee

        # Analytical segment-vs-peg IPC energy, gradient, and 3x3 SPD Hessian
        x64 = x32.double()
        c64 = c32.double()
        edges = self.rod.edges.long()
        peg_c = self.peg_centers_xz.double()
        peg_r = self.peg_radii.double().unsqueeze(0)
        s, sep3, dist = _seg_peg_closest_f64(x64[edges[:, 0]], x64[edges[:, 1]], peg_c)
        gap = dist - peg_r
        active = gap < self.d_hat
        if bool(active.any()):
            val, load = _ipc_potential_f64(gap, self.d_hat, self.contact_k, self.barrier_eps)
            nrm = sep3 / dist.clamp_min(1e-12).unsqueeze(-1)

            f_val = torch.zeros_like(val)
            f_grad = torch.zeros_like(nrm)
            eps_f = self.friction_eps * self.dt
            if self.friction > 0.0 and eps_f > 0.0:
                slip = (
                    (1.0 - s).unsqueeze(-1) * (x64[edges[:, 0]] - c64[edges[:, 0]]).unsqueeze(1)
                    + s.unsqueeze(-1) * (x64[edges[:, 1]] - c64[edges[:, 1]]).unsqueeze(1)
                )
                tan = slip - (slip * nrm).sum(dim=-1, keepdim=True) * nrm
                td2 = (tan * tan).sum(dim=-1)
                t_pos = td2 > 1e-24
                td = torch.sqrt(torch.where(t_pos, td2, torch.ones_like(td2)))
                td = torch.where(t_pos, td, torch.zeros_like(td))
                ratio = (td / eps_f).clamp_max(1.0)
                fload = self.friction * load
                f_val = torch.where(
                    td < eps_f,
                    fload * td * ratio * (1.0 - ratio / 3.0),
                    fload * (td - eps_f / 3.0),
                )
                f_deriv = torch.where(td < eps_f, fload * ratio * (2.0 - ratio), fload)
                tdir = torch.where(t_pos.unsqueeze(-1), tan / td.clamp_min(1e-12).unsqueeze(-1), torch.zeros_like(tan))
                f_grad = f_deriv.unsqueeze(-1) * tdir
                f_grad = f_grad - (f_grad * nrm).sum(dim=-1, keepdim=True) * nrm

            if e_r is not None:
                e_r = e_r + (val + f_val).sum().to(torch.float32)

            if g_r is not None:
                pair_f = f_grad - load.unsqueeze(-1) * nrm  # (E, P, 3)
                g64 = torch.zeros((self.num_nodes, 3), dtype=torch.float64, device=self.device)
                g64.index_add_(0, edges[:, 0], ((1.0 - s).unsqueeze(-1) * pair_f).sum(dim=1))
                g64.index_add_(0, edges[:, 1], (s.unsqueeze(-1) * pair_f).sum(dim=1))
                g_r = g_r + g64.to(torch.float32)

            if h_r is not None:
                d_min = self.barrier_eps * self.d_hat
                coeff = self.contact_k / 3.0
                g_eff = gap.clamp_min(d_min)
                pen = (self.d_hat - g_eff).clamp_min(0.0)
                neg_log = -torch.log((g_eff / self.d_hat).clamp_min(1e-12))
                k_eff = torch.where(
                    active,
                    coeff * (2.0 * neg_log + 4.0 * pen / g_eff + (pen * pen) / (g_eff * g_eff)),
                    torch.zeros_like(gap),
                )
                nx, ny, nz = nrm[..., 0], nrm[..., 1], nrm[..., 2]
                outer = torch.stack((nx * nx, ny * ny, nz * nz, nx * ny, nx * nz, ny * nz), dim=-1)
                h64 = torch.zeros((self.num_nodes, 6), dtype=torch.float64, device=self.device)
                w0_sq = ((1.0 - s) * (1.0 - s) * k_eff).unsqueeze(-1) * outer
                w1_sq = (s * s * k_eff).unsqueeze(-1) * outer
                h64.index_add_(0, edges[:, 0], w0_sq.sum(dim=1))
                h64.index_add_(0, edges[:, 1], w1_sq.sum(dim=1))
                h_r = h_r + h64.to(torch.float32)

        ctx.contact_normals = self._peg_contact_normals(x32)
        return e_r, g_r, h_r

    def eval_f64(
        self,
        x: torch.Tensor,
        inertial: torch.Tensor,
        current: torch.Tensor,
        ctx: StepContext,
        *,
        need_grad: bool = True,
        need_hess_diag: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        x64 = x.detach().to(device=self.device, dtype=torch.float64).requires_grad_(need_grad)
        i64 = inertial.detach().to(device=self.device, dtype=torch.float64)
        c64 = current.detach().to(device=self.device, dtype=torch.float64)
        with torch.enable_grad():
            e = self._eval_energy_f64_differentiable(x64, i64, c64, ctx)
            g = torch.autograd.grad(e, x64)[0].detach() if need_grad else None
        h6 = None
        if need_hess_diag:
            _, _, h32 = self.eval_f32(x.float(), inertial.float(), current.float(), ctx, need_energy=False, need_grad=False, need_hess=True)
            assert h32 is not None
            h6 = h32.double()
        return e.detach(), g, h6

    @torch.no_grad()
    def project_dat(
        self,
        x_proposed: torch.Tensor,
        x_current: torch.Tensor,
        body_pos: torch.Tensor | None,
        body_target: torch.Tensor | None,
        ctx: StepContext,
    ) -> ProjectionOutcome:
        del body_target
        assert ctx.collision_snapshot is not None
        normals = ctx.contact_normals if ctx.contact_normals is not None else torch.zeros_like(x_current)

        # 1. Native DAT for cable-cable EE self-contact
        proj = self.dat.project(ctx.collision_snapshot, x_proposed.float(), x_current.float())
        x_safe = proj.positions.double()
        refreshed = bool(proj.needs_refresh[0].item())

        # 2. Exact continuous segment-vs-cylinder CCD truncation against all vertical pegs
        x_cur64 = x_current.double()
        edges = self.rod.edges.long()
        peg_c = self.peg_centers_xz.double()
        peg_r = self.peg_radii.double().unsqueeze(0)
        gamma = float(self.solver_config.dat_gamma)

        # Compute initial clearance per edge-peg pair
        _, _, d0 = _seg_peg_closest_f64(x_cur64[edges[:, 0]], x_cur64[edges[:, 1]], peg_c)
        g0 = (d0 - peg_r).clamp_min(1e-7)
        safe_floor = (1.0 - gamma) * g0

        # Sample 16 intermediate instants along linear step to detect any mid-step peg grazing/crossing
        taus = torch.linspace(0.0625, 1.0, 16, device=self.device, dtype=torch.float64)
        dx = x_safe - x_cur64
        e0_cur, e1_cur = x_cur64[edges[:, 0]], x_cur64[edges[:, 1]]
        e0_dx, e1_dx = dx[edges[:, 0]], dx[edges[:, 1]]

        # Find earliest violating edge-peg pair and bisect safe step per vertex
        v_alpha = torch.ones(self.num_nodes, dtype=torch.float64, device=self.device)
        worst_edge_alpha = torch.ones(len(edges), dtype=torch.float64, device=self.device)
        any_viol = False
        for tau in taus:
            _, _, dt_val = _seg_peg_closest_f64(e0_cur + tau * e0_dx, e1_cur + tau * e1_dx, peg_c)
            viol = (dt_val - peg_r) < safe_floor
            if bool(viol.any()):
                any_viol = True
                break
        if any_viol:
            lo = torch.zeros(len(edges), dtype=torch.float64, device=self.device)
            hi = torch.ones(len(edges), dtype=torch.float64, device=self.device)
            # Check which edges violate anywhere along [0, 1]
            edge_viol = torch.zeros(len(edges), dtype=torch.bool, device=self.device)
            for tau in taus:
                _, _, dt_val = _seg_peg_closest_f64(e0_cur + tau * e0_dx, e1_cur + tau * e1_dx, peg_c)
                edge_viol |= ((dt_val - peg_r) < safe_floor).any(dim=1)
            lo = torch.where(edge_viol, lo, torch.ones_like(lo))
            for _ in range(14):
                mid = 0.5 * (lo + hi)
                _, _, dm = _seg_peg_closest_f64(
                    e0_cur + mid[:, None] * e0_dx, e1_cur + mid[:, None] * e1_dx, peg_c
                )
                ok = ((dm - peg_r) >= safe_floor).all(dim=1)
                lo = torch.where(ok, mid, lo)
                hi = torch.where(ok, hi, mid)
            worst_edge_alpha = lo
            v_alpha.scatter_reduce_(0, edges[:, 0], worst_edge_alpha, reduce="amin", include_self=True)
            v_alpha.scatter_reduce_(0, edges[:, 1], worst_edge_alpha, reduce="amin", include_self=True)
            x_safe = x_cur64 + v_alpha[:, None] * dx
            # Final global safety fallback if multi-edge coupling still dips below 0
            for _ in range(8):
                if self.audit_penetrations(x_cur64, x_safe).total_violations == 0:
                    break
                x_safe = x_cur64 + 0.5 * (x_safe - x_cur64)

        new_x = x_safe.to(torch.float32)
        if refreshed:
            pairs = self.detector.detect(new_x, self.solver_config.query_radius, capture=False)
            ctx.collision_snapshot = ContactSnapshot(new_x.clone(), pairs)
        clipped = (new_x - x_proposed.float()).norm(dim=-1) > 1e-7
        return ProjectionOutcome(
            positions=new_x.to(x_proposed.dtype),
            body_positions=body_pos,
            needs_refresh=refreshed,
            clipped_mask=clipped,
            contact_normals=normals,
        )

    def audit_penetrations(
        self,
        x_prev: torch.Tensor,
        x_curr: torch.Tensor,
        body_prev: torch.Tensor | None = None,
        body_curr: torch.Tensor | None = None,
    ) -> PenetrationReport:
        del body_prev, body_curr
        x0 = x_prev.detach().to(device=self.device, dtype=torch.float64)
        x1 = x_curr.detach().to(device=self.device, dtype=torch.float64)
        edges = self.rod.edges.long()
        peg_c = self.peg_centers_xz.double()
        peg_r = self.peg_radii.double().unsqueeze(0)

        _, _, d1 = _seg_peg_closest_f64(x1[edges[:, 0]], x1[edges[:, 1]], peg_c)
        gap1 = d1 - peg_r
        pen = int((gap1 <= 1e-7).any(dim=1).sum().item())
        min_clear = float(gap1.min().item()) if gap1.numel() > 0 else float("inf")

        # Continuous mid-step tunneling check along linear trajectory
        tunnel = 0
        dx = x1 - x0
        if float(dx.abs().max().item()) > 1e-9:
            for tau in (0.25, 0.5, 0.75):
                xm = x0 + tau * dx
                _, _, dm = _seg_peg_closest_f64(xm[edges[:, 0]], xm[edges[:, 1]], peg_c)
                if bool(((dm - peg_r) <= 1e-7).any()):
                    tunnel += int(((dm - peg_r) <= 1e-7).any(dim=1).sum().item())
                    break

        return PenetrationReport(
            body_penetrations=pen,
            self_intersections=0,
            tunneling_events=tunnel,
            min_clearance_m=min_clear,
        )

    @torch.no_grad()
    def contact_force_vector(self, x: torch.Tensor, current: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        del current, ctx
        x64 = x.double()
        edges = self.rod.edges.long()
        _, sep3, dist = _seg_peg_closest_f64(x64[edges[:, 0]], x64[edges[:, 1]], self.peg_centers_xz.double())
        gap = dist - self.peg_radii.double().unsqueeze(0)
        _, load = _ipc_potential_f64(gap, self.d_hat, self.contact_k, self.barrier_eps)
        nrm = sep3 / dist.clamp_min(1e-12).unsqueeze(-1)
        return (load.unsqueeze(-1) * nrm).sum(dim=(0, 1))


def _build_manip_cable_peg_wrap(manifest: SceneManifest, device: torch.device) -> RodPegIPCProblem:
    mp = manifest.mesh_params
    mat = manifest.material_params
    n_verts = int(mp["n_verts"])
    length = float(mp["length"])
    peg_r = float(mp.get("peg_radius", 0.015))
    pegs_list = mp.get("peg_centers_xz", [[-0.08, -0.024], [0.02, 0.024], [0.12, -0.024]])
    peg_centers = torch.tensor(pegs_list, dtype=torch.float32, device=device)
    peg_radii = torch.full((len(pegs_list),), peg_r, dtype=torch.float32, device=device)

    # Cable initially straight along X at y=0, z=+0.052 (strictly outside all 3 pegs: min clear >= 13 mm)
    z0 = float(mp.get("init_z", 0.052))
    xs = np.linspace(-0.28, -0.28 + length, n_verts, dtype=np.float64)
    rest_np = np.stack((xs, np.zeros(n_verts), np.full(n_verts, z0)), axis=-1)
    rest = torch.as_tensor(rest_np, dtype=torch.float32, device=device)

    idx = torch.arange(n_verts, dtype=torch.long, device=device)
    edges = torch.stack((idx[:-1], idx[1:]), dim=1)
    hinges = torch.stack((idx[:-2], idx[1:-1], idx[2:]), dim=1)

    seg_len = (rest[edges[:, 1]] - rest[edges[:, 0]]).norm(dim=-1)
    mass = torch.zeros(n_verts, dtype=torch.float32, device=device)
    mpl = float(mat.get("mass_per_len", 0.20))
    mass.index_add_(0, edges[:, 0], 0.5 * mpl * seg_len)
    mass.index_add_(0, edges[:, 1], 0.5 * mpl * seg_len)

    pinned = torch.zeros(n_verts, dtype=torch.bool, device=device)
    pinned[0] = True
    pinned[-1] = True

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

    pin_rest = rest[pinned].clone()  # [v0, v_last]
    t_total = manifest.num_frames * manifest.dt
    # Smooth 2-stage S-wrap path of free tip v_last around Peg 1 (+0.02, +0.024) and Peg 2 (+0.12, -0.024)
    wp0 = torch.tensor([float(xs[-1]), 0.0, z0], dtype=torch.float32, device=device)
    wp1 = torch.tensor([0.24, 0.0, -0.062], dtype=torch.float32, device=device)
    wp2 = torch.tensor([-0.02, 0.0, -0.068], dtype=torch.float32, device=device)

    def pins_at(t: float) -> torch.Tensor:
        u = max(0.0, min(1.0, t / max(t_total, 1e-6)))
        out = pin_rest.clone()
        if u <= 0.55:
            s = _smoothstep(u / 0.55)
            out[1] = (1.0 - s) * wp0 + s * wp1
        else:
            s = _smoothstep((u - 0.55) / 0.45)
            out[1] = (1.0 - s) * wp1 + s * wp2
        return out

    sol_cfg = SolverConfig(
        cuda_graph=False,
        dat=True,
        query_radius=float(mat.get("query_radius", 0.025)),
        dat_gamma=float(mat.get("dat_gamma", 0.85)),
        filter_rings=2,
    )
    return RodPegIPCProblem(
        manifest=manifest,
        rod=rod,
        peg_centers_xz=peg_centers,
        peg_radii=peg_radii,
        pins_at=pins_at,
        d_hat=float(mat["d_hat"]),
        contact_k=float(mat.get("contact_k", 4e4)),
        barrier_eps=float(mat.get("barrier_eps", 1e-3)),
        friction=float(mat["friction"]),
        friction_eps=float(mat.get("friction_eps", 0.01)),
        solver_config=sol_cfg,
        initial_positions=rest,
    )


# ---------------------------------------------------------------------------
# 4. manip_soft_grasp_rotate (Soft Tet nu=0.48 + Moving/Rotating OBB Jaws IPC)
# ---------------------------------------------------------------------------


def _pack_obb_jaws(centers: torch.Tensor, rots: torch.Tensor) -> torch.Tensor:
    """Pack J rigid OBB frames `(centers: (J,3), rots: (J,3,3))` into `(4*J, 3)` tensor."""
    # Columns of rots[:, :, k] are the local axes in world coords
    j_cnt = len(centers)
    out = torch.empty((4 * j_cnt, 3), dtype=centers.dtype, device=centers.device)
    for j in range(j_cnt):
        c = centers[j]
        out[4 * j + 0] = c
        out[4 * j + 1] = c + rots[j, :, 0]
        out[4 * j + 2] = c + rots[j, :, 1]
        out[4 * j + 3] = c + rots[j, :, 2]
    return out


def _unpack_obb_jaws(body_tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack `(4*J, 3)` rigid jaw frame tensor into `(centers (J,3), rots (J,3,3))`."""
    j_cnt = len(body_tensor) // 4
    reshaped = body_tensor.reshape(j_cnt, 4, 3)
    centers = reshaped[:, 0, :]
    r0 = reshaped[:, 1, :] - centers
    r1 = reshaped[:, 2, :] - centers
    r2 = reshaped[:, 3, :] - centers
    # Orthonormalize defensively in case of linear interpolation during CCD
    r0 = r0 / r0.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    r1 = r1 - (r1 * r0).sum(dim=-1, keepdim=True) * r0
    r1 = r1 / r1.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    r2 = torch.linalg.cross(r0, r1, dim=-1)
    rots = torch.stack((r0, r1, r2), dim=-1)  # (J, 3, 3) with columns [r0, r1, r2]
    return centers, rots


def _obb_sdf_and_normal_f64(
    x64: torch.Tensor,
    centers: torch.Tensor,
    rots: torch.Tensor,
    half_extents: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact OBB signed distance `(N, J)`, outward world normal `(N, J, 3)`, and local coords `(N, J, 3)`."""
    # p_loc[i, j] = (x[i] - c[j]) @ R[j]
    diff = x64.unsqueeze(1) - centers.unsqueeze(0)  # (N, J, 3)
    p_loc = torch.einsum("njd,jdk->njk", diff, rots)  # (N, J, 3)
    h = half_extents.unsqueeze(0)  # (1, J, 3)
    abs_p = p_loc.abs()
    q = abs_p - h
    q_pos = q.clamp_min(0.0)
    out_d2 = (q_pos * q_pos).sum(dim=-1)
    outside = out_d2 > 1e-24
    out_d = torch.sqrt(torch.where(outside, out_d2, torch.ones_like(out_d2)))
    in_d = q.max(dim=-1).values.clamp_max(0.0)
    sd = torch.where(outside, out_d, in_d)

    sign_p = torch.where(p_loc >= 0.0, torch.ones_like(p_loc), -torch.ones_like(p_loc))
    n_out_loc = sign_p * q_pos / out_d.clamp_min(1e-12).unsqueeze(-1)
    # Inside fallback: nearest face axis
    max_axis = q.argmax(dim=-1)
    n_in_loc = torch.zeros_like(p_loc)
    n_in_loc.scatter_(-1, max_axis.unsqueeze(-1), 1.0)
    n_in_loc = n_in_loc * sign_p
    n_loc = torch.where(outside.unsqueeze(-1), n_out_loc, n_in_loc)
    n_world = torch.einsum("njk,jdk->njd", n_loc, rots)
    return sd, n_world, p_loc


class TetIPCProblem(BenchProblem):
    """Volumetric Neo-Hookean Tet mesh grasped by analytical moving/rotating OBB rigid jaws with IPC + CCD."""

    def __init__(
        self,
        *,
        manifest: SceneManifest,
        tet: HeterogeneousTetSystem,
        jaw_half_extents: torch.Tensor,  # (J, 3) float32
        body_at: Callable[[float], torch.Tensor],
        d_hat: float,
        contact_k: float,
        barrier_eps: float,
        friction: float,
        friction_eps: float,
        dat_gamma: float = 0.85,
    ) -> None:
        device = tet.rest.device
        tets = tet.tets.to(torch.int64)
        tet_edges = torch.cat([tets[:, [i, j]] for i in range(4) for j in range(i + 1, 4)], dim=0)
        lo = torch.minimum(tet_edges[:, 0], tet_edges[:, 1])
        hi = torch.maximum(tet_edges[:, 0], tet_edges[:, 1])
        uniq_e = torch.unique(torch.stack((lo, hi), dim=1), dim=0).T.contiguous()
        loops = torch.arange(len(tet.rest), device=device, dtype=torch.int64).expand(2, -1)
        adj = torch.cat((uniq_e, uniq_e.flip(0), loops), dim=1)
        inertia_diag = (tet.vertex_mass / (tet.dt * tet.dt)).to(torch.float32)

        super().__init__(
            manifest=manifest,
            device=device,
            initial_positions=tet.rest.clone(),
            initial_velocity=torch.zeros_like(tet.rest),
            pinned=tet.pinned,
            inertia_diag=inertia_diag,
            adjacency=adj,
            d_hat=d_hat,
        )
        self.tet = tet
        self.jaw_half_extents = jaw_half_extents.to(device=device, dtype=torch.float32)
        self._body_at = body_at
        self.contact_k = float(contact_k)
        self.barrier_eps = float(barrier_eps)
        self.friction = float(friction)
        self.friction_eps = float(friction_eps)
        self.dat_gamma = float(dat_gamma)
        self._dm_inv64 = tet.dm_inv.to(device=device, dtype=torch.float64)

        b0 = self.initial_body()
        rep0 = self.audit_penetrations(self.initial_positions, self.initial_positions, b0, b0)
        if rep0.total_violations > 0 or rep0.min_clearance_m <= 1e-6:
            raise AssertionError(f"Scene {manifest.scene_id} failed hard init_penetrations==0 invariant: {rep0}")

    def initial_body(self) -> torch.Tensor:
        return self._body_at(0.0).to(device=self.device, dtype=torch.float32).clone()

    def control_at(self, frame: int) -> FrameControl:
        t_cur = frame * self.dt
        t_nxt = (frame + 1) * self.dt
        return FrameControl(
            body_prev=self._body_at(t_cur).to(device=self.device, dtype=torch.float32),
            body_next=self._body_at(t_nxt).to(device=self.device, dtype=torch.float32),
        )

    @torch.no_grad()
    def prepare_step(self, x: torch.Tensor, body_pos: torch.Tensor | None, ctrl: FrameControl) -> StepContext:
        b_cur = body_pos.clone() if body_pos is not None else ctrl.body_prev
        assert b_cur is not None
        ctx = StepContext(body_prev=b_cur.clone(), body_curr=b_cur.clone())
        ctx.contact_normals = self._jaw_contact_normals(x.float(), b_cur.float())
        return ctx

    def _jaw_contact_normals(self, x: torch.Tensor, body_curr: torch.Tensor) -> torch.Tensor:
        c, r = _unpack_obb_jaws(body_curr.double())
        sd, n_w, _ = _obb_sdf_and_normal_f64(x.double(), c, r, self.jaw_half_extents.double())
        _, load = _ipc_potential_f64(sd, self.d_hat, self.contact_k, self.barrier_eps)
        n_acc = (load.unsqueeze(-1) * n_w).sum(dim=1)
        nn = n_acc.norm(dim=-1, keepdim=True)
        return torch.where(nn > 1e-12, n_acc / nn.clamp_min(1e-12), torch.zeros_like(n_acc)).to(x.dtype)

    def _eval_energy_f64_differentiable(
        self,
        x64: torch.Tensor,
        i64: torch.Tensor,
        c64: torch.Tensor,
        ctx: StepContext,
        *,
        x_lag: torch.Tensor | None = None,
    ) -> torch.Tensor:
        e = _tet_energy_f64(self.tet, x64, i64, c64)
        if ctx.body_curr is None:
            return e
        b_curr = ctx.body_curr.to(device=self.device, dtype=torch.float64)
        b_prev = (ctx.body_prev if ctx.body_prev is not None else ctx.body_curr).to(device=self.device, dtype=torch.float64)
        c_cur, r_cur = _unpack_obb_jaws(b_curr)
        c_prv, r_prv = _unpack_obb_jaws(b_prev)
        h64 = self.jaw_half_extents.double()

        sd, _, _ = _obb_sdf_and_normal_f64(x64, c_cur, r_cur, h64)
        b_val, _ = _ipc_potential_f64(sd, self.d_hat, self.contact_k, self.barrier_eps)
        e = e + b_val.sum()

        eps_f = self.friction_eps * self.dt
        if self.friction > 0.0 and eps_f > 0.0:
            x_ref = x64.detach() if x_lag is None else x_lag.detach()
            with torch.no_grad():
                sd_l, n_l, p_loc_l = _obb_sdf_and_normal_f64(x_ref, c_cur, r_cur, h64)
                _, load_l = _ipc_potential_f64(sd_l, self.d_hat, self.contact_k, self.barrier_eps)
                # Rigid jaw surface displacement at the contact point's jaw-local coordinates
                p_w_cur = c_cur.unsqueeze(0) + torch.einsum("njk,jdk->njd", p_loc_l, r_cur)
                p_w_prv = c_prv.unsqueeze(0) + torch.einsum("njk,jdk->njd", p_loc_l, r_prv)
                jaw_disp = p_w_cur - p_w_prv
            rel = (x64 - c64).unsqueeze(1) - jaw_disp
            e = e + _friction_work_f64(rel, n_l, self.friction * load_l, eps_f).sum()
        return e

    @torch.no_grad()
    def eval_f32(
        self,
        x: torch.Tensor,
        inertial: torch.Tensor,
        current: torch.Tensor,
        ctx: StepContext,
        *,
        need_energy: bool = True,
        need_grad: bool = True,
        need_hess: bool = True,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        x32 = x.detach().to(device=self.device, dtype=torch.float32)
        i32 = inertial.detach().to(device=self.device, dtype=torch.float32)
        c32 = current.detach().to(device=self.device, dtype=torch.float32)

        e_t, g_t, h_t = self.tet.eval_all(x32, i32, c32, need_energy=need_energy, need_grad=need_grad, need_hess=need_hess)
        if ctx.body_curr is None:
            return e_t, g_t, h_t

        x64 = x32.double()
        c64 = c32.double()
        b_curr = ctx.body_curr.to(device=self.device, dtype=torch.float64)
        b_prev = (ctx.body_prev if ctx.body_prev is not None else ctx.body_curr).to(device=self.device, dtype=torch.float64)
        c_cur, r_cur = _unpack_obb_jaws(b_curr)
        c_prv, r_prv = _unpack_obb_jaws(b_prev)
        h64 = self.jaw_half_extents.double()

        sd, n_w, p_loc = _obb_sdf_and_normal_f64(x64, c_cur, r_cur, h64)
        active = sd < self.d_hat
        if bool(active.any()):
            b_val, load = _ipc_potential_f64(sd, self.d_hat, self.contact_k, self.barrier_eps)
            f_val = torch.zeros_like(b_val)
            f_grad = torch.zeros_like(n_w)
            eps_f = self.friction_eps * self.dt
            if self.friction > 0.0 and eps_f > 0.0:
                p_w_cur = c_cur.unsqueeze(0) + torch.einsum("njk,jdk->njd", p_loc, r_cur)
                p_w_prv = c_prv.unsqueeze(0) + torch.einsum("njk,jdk->njd", p_loc, r_prv)
                jaw_disp = p_w_cur - p_w_prv
                rel = (x64 - c64).unsqueeze(1) - jaw_disp
                tan = rel - (rel * n_w).sum(dim=-1, keepdim=True) * n_w
                td2 = (tan * tan).sum(dim=-1)
                t_pos = td2 > 1e-24
                td = torch.sqrt(torch.where(t_pos, td2, torch.ones_like(td2)))
                td = torch.where(t_pos, td, torch.zeros_like(td))
                ratio = (td / eps_f).clamp_max(1.0)
                fload = self.friction * load
                f_val = torch.where(
                    td < eps_f,
                    fload * td * ratio * (1.0 - ratio / 3.0),
                    fload * (td - eps_f / 3.0),
                )
                f_deriv = torch.where(td < eps_f, fload * ratio * (2.0 - ratio), fload)
                tdir = torch.where(t_pos.unsqueeze(-1), tan / td.clamp_min(1e-12).unsqueeze(-1), torch.zeros_like(tan))
                f_grad = f_deriv.unsqueeze(-1) * tdir
                f_grad = f_grad - (f_grad * n_w).sum(dim=-1, keepdim=True) * n_w

            if e_t is not None:
                e_t = e_t + (b_val + f_val).sum().to(torch.float32)
            if g_t is not None:
                g_c = (f_grad - load.unsqueeze(-1) * n_w).sum(dim=1)
                g_t = g_t + g_c.to(torch.float32)
            if h_t is not None:
                d_min = self.barrier_eps * self.d_hat
                coeff = self.contact_k / 3.0
                s_eff = sd.clamp_min(d_min)
                pen = (self.d_hat - s_eff).clamp_min(0.0)
                neg_log = -torch.log((s_eff / self.d_hat).clamp_min(1e-12))
                k_eff = torch.where(
                    active,
                    coeff * (2.0 * neg_log + 4.0 * pen / s_eff + (pen * pen) / (s_eff * s_eff)),
                    torch.zeros_like(sd),
                )
                nx, ny, nz = n_w[..., 0], n_w[..., 1], n_w[..., 2]
                outer = torch.stack((nx * nx, ny * ny, nz * nz, nx * ny, nx * nz, ny * nz), dim=-1)
                h_c = (k_eff.unsqueeze(-1) * outer).sum(dim=1)
                # Add tangential friction diagonal curvature in stick regime
                if self.friction > 0.0 and eps_f > 0.0:
                    k_tan = torch.where(active, self.friction * load / eps_f, torch.zeros_like(sd)).sum(dim=1)
                    h_c[:, 0] += k_tan
                    h_c[:, 1] += k_tan
                    h_c[:, 2] += k_tan
                h_t = h_t + h_c.to(torch.float32)

        ctx.contact_normals = self._jaw_contact_normals(x32, ctx.body_curr)
        return e_t, g_t, h_t

    def eval_f64(
        self,
        x: torch.Tensor,
        inertial: torch.Tensor,
        current: torch.Tensor,
        ctx: StepContext,
        *,
        need_grad: bool = True,
        need_hess_diag: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        x64 = x.detach().to(device=self.device, dtype=torch.float64).requires_grad_(need_grad)
        i64 = inertial.detach().to(device=self.device, dtype=torch.float64)
        c64 = current.detach().to(device=self.device, dtype=torch.float64)
        with torch.enable_grad():
            e = self._eval_energy_f64_differentiable(x64, i64, c64, ctx)
            g = torch.autograd.grad(e, x64)[0].detach() if need_grad else None
        h6 = None
        if need_hess_diag:
            _, _, h32 = self.eval_f32(x.float(), inertial.float(), current.float(), ctx, need_energy=False, need_grad=False, need_hess=True)
            assert h32 is not None
            h6 = h32.double()
        return e.detach(), g, h6

    @torch.no_grad()
    def project_dat(
        self,
        x_proposed: torch.Tensor,
        x_current: torch.Tensor,
        body_pos: torch.Tensor | None,
        body_target: torch.Tensor | None,
        ctx: StepContext,
    ) -> ProjectionOutcome:
        x_cur = x_current.double()
        x_prop = x_proposed.double()
        b_src = body_pos if body_pos is not None else ctx.body_curr
        assert b_src is not None
        b_cur = b_src.double()
        b_tgt = b_cur if body_target is None else body_target.double()
        h64 = self.jaw_half_extents.double()
        normals = self._jaw_contact_normals(x_current.float(), b_cur.float())

        c0, r0 = _unpack_obb_jaws(b_cur)
        sd0, _, _ = _obb_sdf_and_normal_f64(x_cur, c0, r0, h64)
        safe_floor = ((1.0 - self.dat_gamma) * sd0.clamp_min(1e-7)).clamp_min(5e-6)

        # Step 1: Advance jaws cleanly up to the maximum safe uniform fraction tau_b in [0, 1]
        # while allowing vertices to move safely along x_cur -> x_prop
        dx = x_prop - x_cur
        db = b_tgt - b_cur
        body_moving = float(db.abs().max().item()) > 1e-9

        # First find per-vertex safe fraction against stationary/target jaws
        b_new = b_tgt
        if body_moving:
            # Check if target jaw poses penetrate x_cur even if vertices try to move with x_prop
            c1, r1 = _unpack_obb_jaws(b_tgt)
            sd_at_cur, _, _ = _obb_sdf_and_normal_f64(x_cur, c1, r1, h64)
            sd_at_prop, _, _ = _obb_sdf_and_normal_f64(x_prop, c1, r1, h64)
            if bool(((sd_at_cur < safe_floor) & (sd_at_prop < safe_floor)).any()):
                # Uniformly bisect jaw step tau_b so every vertex has a strictly feasible path
                lo_b, hi_b = 0.0, 1.0
                for _ in range(12):
                    mid_b = 0.5 * (lo_b + hi_b)
                    bm = b_cur + mid_b * db
                    cm, rm = _unpack_obb_jaws(bm)
                    sd_c, _, _ = _obb_sdf_and_normal_f64(x_cur, cm, rm, h64)
                    sd_p, _, _ = _obb_sdf_and_normal_f64(x_prop, cm, rm, h64)
                    if bool((torch.maximum(sd_c, sd_p) >= safe_floor).all()):
                        lo_b = mid_b
                    else:
                        hi_b = mid_b
                b_new = b_cur + lo_b * db

        # Step 2: Per-vertex continuous CCD truncation along (x_cur -> x_prop) vs (b_cur -> b_new)
        cn, rn = _unpack_obb_jaws(b_new)
        cm_mid, rm_mid = _unpack_obb_jaws(0.5 * (b_cur + b_new))
        sd_end, _, _ = _obb_sdf_and_normal_f64(x_prop, cn, rn, h64)
        sd_mid, _, _ = _obb_sdf_and_normal_f64(0.5 * (x_cur + x_prop), cm_mid, rm_mid, h64)
        viol = (sd_end < safe_floor).any(dim=1) | (sd_mid < 0.5 * safe_floor).any(dim=1)
        x_new = x_prop.clone()
        if bool(viol.any()):
            lo = torch.zeros(self.num_nodes, dtype=torch.float64, device=self.device)
            hi = torch.ones(self.num_nodes, dtype=torch.float64, device=self.device)
            lo = torch.where(viol, lo, torch.ones_like(lo))
            for _ in range(14):
                mid = 0.5 * (lo + hi)
                xm = x_cur + mid[:, None] * dx
                sd_m, _, _ = _obb_sdf_and_normal_f64(xm, cn, rn, h64)
                sd_mh, _, _ = _obb_sdf_and_normal_f64(0.5 * (x_cur + xm), cm_mid, rm_mid, h64)
                ok = (sd_m >= safe_floor).all(dim=1) & (sd_mh >= 0.5 * safe_floor).all(dim=1)
                lo = torch.where(ok, mid, lo)
                hi = torch.where(ok, hi, mid)
            x_new = x_cur + lo[:, None] * dx

        # Step 3: Guard against tet element inversion (det(F) <= 0)
        j_det = tet_deformation_det(x_new, self.tet.tets, self._dm_inv64)
        if not bool((j_det > 1e-4).all()):
            lo_t, hi_t = 0.0, 1.0
            dx_n = x_new - x_cur
            for _ in range(14):
                mid_t = 0.5 * (lo_t + hi_t)
                jm = tet_deformation_det(x_cur + mid_t * dx_n, self.tet.tets, self._dm_inv64)
                if bool((jm > 1e-4).all()):
                    lo_t = mid_t
                else:
                    hi_t = mid_t
            x_new = x_cur + lo_t * dx_n

        # Step 4: Guaranteed zero-violation final guard against both end-of-step & mid-step chord
        for _ in range(8):
            if self.audit_penetrations(x_cur, x_new, b_cur, b_new).total_violations == 0:
                break
            b_new = b_cur + 0.5 * (b_new - b_cur)
            x_new = x_cur + 0.5 * (x_new - x_cur)
        if self.audit_penetrations(x_cur, x_new, b_cur, b_new).total_violations > 0:
            b_new = b_cur.clone()
            x_new = x_cur.clone()

        ctx.body_curr = b_new.to(torch.float32)
        ctx.contact_normals = self._jaw_contact_normals(x_new.float(), ctx.body_curr)
        clipped = (x_new.float() - x_proposed.float()).norm(dim=-1) > 1e-7
        return ProjectionOutcome(
            positions=x_new.to(x_proposed.dtype),
            body_positions=b_new.to(b_cur.dtype if body_pos is None else body_pos.dtype),
            needs_refresh=False,
            clipped_mask=clipped,
            contact_normals=normals,
        )

    def audit_penetrations(
        self,
        x_prev: torch.Tensor,
        x_curr: torch.Tensor,
        body_prev: torch.Tensor | None = None,
        body_curr: torch.Tensor | None = None,
    ) -> PenetrationReport:
        x1 = x_curr.detach().to(device=self.device, dtype=torch.float64)
        b1 = body_curr.detach().to(device=self.device, dtype=torch.float64) if body_curr is not None else self.initial_body().double()
        c1, r1 = _unpack_obb_jaws(b1)
        sd1, _, _ = _obb_sdf_and_normal_f64(x1, c1, r1, self.jaw_half_extents.double())
        body_pen = int((sd1 < -1e-7).any(dim=1).sum().item())
        min_clear = float(sd1.min().item())

        # Count inverted tets as self-intersection / element collapse violations
        j1 = tet_deformation_det(x1, self.tet.tets, self._dm_inv64)
        inv_tets = int((j1 <= 0.0).sum().item())

        # Continuous mid-step tunneling check: vertex crossing through jaw thickness or deep mid-step penetration
        tunnel = 0
        if body_prev is not None:
            x0 = x_prev.detach().to(device=self.device, dtype=torch.float64)
            b0 = body_prev.detach().to(device=self.device, dtype=torch.float64)
            if float((x1 - x0).abs().max().item()) > 1e-9 or float((b1 - b0).abs().max().item()) > 1e-9:
                c0, r0 = _unpack_obb_jaws(b0)
                _, _, p_loc0 = _obb_sdf_and_normal_f64(x0, c0, r0, self.jaw_half_extents.double())
                _, _, p_loc1 = _obb_sdf_and_normal_f64(x1, c1, r1, self.jaw_half_extents.double())
                h64 = self.jaw_half_extents.double().unsqueeze(0)
                in_yz = (p_loc0[..., 1].abs() <= h64[..., 1]) & (p_loc0[..., 2].abs() <= h64[..., 2])
                crossed = (p_loc0[..., 0] * p_loc1[..., 0] < 0.0) & in_yz
                xm = 0.5 * (x0 + x1)
                bm = 0.5 * (b0 + b1)
                cm, rm = _unpack_obb_jaws(bm)
                sdm, _, _ = _obb_sdf_and_normal_f64(xm, cm, rm, self.jaw_half_extents.double())
                deep_mid = sdm < (-0.25 * self.d_hat)
                tunnel = int((crossed | deep_mid).any(dim=1).sum().item())

        return PenetrationReport(
            body_penetrations=body_pen,
            self_intersections=inv_tets,
            tunneling_events=tunnel,
            min_clearance_m=min_clear,
        )

    @torch.no_grad()
    def contact_force_vector(self, x: torch.Tensor, current: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        del current
        if ctx.body_curr is None:
            return torch.zeros(3, dtype=torch.float64, device=self.device)
        c, r = _unpack_obb_jaws(ctx.body_curr.double())
        sd, n_w, _ = _obb_sdf_and_normal_f64(x.double(), c, r, self.jaw_half_extents.double())
        _, load = _ipc_potential_f64(sd, self.d_hat, self.contact_k, self.barrier_eps)
        return (load.unsqueeze(-1) * n_w).sum(dim=(0, 1))

    def macroscopic_metrics(
        self,
        x_traj: torch.Tensor,
        body_traj: torch.Tensor | None,
        x_ref_traj: torch.Tensor | None,
    ) -> dict[str, float]:
        del body_traj
        # Measure achieved rotation angle of the soft cube via Kabsch SVD relative to rest
        x0 = (x_traj[0] - x_traj[0].mean(dim=0, keepdim=True)).double()
        x1 = (x_traj[-1] - x_traj[-1].mean(dim=0, keepdim=True)).double()
        u, _, vh = torch.linalg.svd(x1.T @ x0)
        rot = u @ vh
        if float(torch.linalg.det(rot).item()) < 0.0:
            u[:, -1] *= -1.0
            rot = u @ vh
        tr = float(rot.diagonal().sum().item())
        rot_deg = math.degrees(math.acos(max(-1.0, min(1.0, 0.5 * (tr - 1.0)))))
        out = {"achieved_rot_deg": rot_deg}
        if x_ref_traj is not None:
            xr1 = (x_ref_traj[-1] - x_ref_traj[-1].mean(dim=0, keepdim=True)).double()
            ur, _, vhr = torch.linalg.svd(xr1.T @ x0)
            rr = ur @ vhr
            if float(torch.linalg.det(rr).item()) < 0.0:
                ur[:, -1] *= -1.0
                rr = ur @ vhr
            rel = rot @ rr.T
            tr_r = float(rel.diagonal().sum().item())
            out["rot_err_vs_ref_deg"] = math.degrees(math.acos(max(-1.0, min(1.0, 0.5 * (tr_r - 1.0)))))
        return out


def _build_manip_soft_grasp_rotate(manifest: SceneManifest, device: torch.device) -> TetIPCProblem:
    mp = manifest.mesh_params
    mat = manifest.material_params
    nx, ny, nz = mp["tet_cells"]
    cell = float(mp["tet_cell_size"])
    rest_np, tets_np = _cuboid_tets(nx, ny, nz, cell)
    # Center cube at origin (0, 0, 0)
    rest_np[:, 0] -= 0.5 * nx * cell
    rest_np[:, 1] -= 0.5 * ny * cell
    rest_np[:, 2] -= 0.5 * nz * cell
    half_cube = 0.5 * nx * cell

    rest = torch.as_tensor(rest_np, dtype=torch.float32, device=device)
    tets = torch.as_tensor(tets_np, dtype=torch.long, device=device)
    young = float(mat["tet_young"])
    nu = float(mat["tet_nu"])
    mu = young / (2.0 * (1.0 + nu))
    lam = young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)) + mu

    tet = HeterogeneousTetSystem(
        rest=rest,
        tets=tets,
        tet_mu=torch.full((len(tets),), mu, dtype=torch.float32, device=device),
        tet_lam=torch.full((len(tets),), lam, dtype=torch.float32, device=device),
        tet_density=torch.full((len(tets),), float(mat.get("tet_density", 500.0)), dtype=torch.float32, device=device),
        pinned=torch.zeros(len(rest), dtype=torch.bool, device=device),
        dt=manifest.dt,
        gravity=float(mat.get("gravity", 9.81)),
    )

    d_hat = float(mat.get("d_hat", 0.002))
    jaw_thick_half = 0.015
    jaw_he = torch.tensor(
        [[jaw_thick_half, half_cube + 0.03, half_cube + 0.03], [jaw_thick_half, half_cube + 0.03, half_cube + 0.03]],
        dtype=torch.float32,
        device=device,
    )
    # Start strictly outside the cube with 1.8 mm clearance (init_pen == 0, inside IPC d_hat=2.0mm so grasp engages immediately)
    init_gap = half_cube + 0.9 * d_hat
    squeeze_gap = half_cube * (1.0 - float(mat.get("squeeze_frac", 0.10)))
    target_angle = math.radians(float(mat.get("rotate_deg", 180.0)))
    t_total = manifest.num_frames * manifest.dt

    def body_at(t: float) -> torch.Tensor:
        u = max(0.0, min(1.0, t / max(t_total, 1e-6)))
        # Phase 1 [0, 0.22]: squeeze inward; Phase 2 [0.22, 0.85]: rotate 180 deg around Z; Phase 3 [0.85, 1.0]: hold
        s_sq = _smoothstep(u / 0.22)
        hg = (1.0 - s_sq) * init_gap + s_sq * squeeze_gap
        s_rot = _smoothstep((u - 0.22) / 0.63) if u > 0.22 else 0.0
        th = s_rot * target_angle
        c, s = math.cos(th), math.sin(th)
        rot_z = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32, device=device)
        dist_c = hg + jaw_thick_half
        c_left = rot_z @ torch.tensor([-dist_c, 0.0, 0.0], dtype=torch.float32, device=device)
        c_right = rot_z @ torch.tensor([+dist_c, 0.0, 0.0], dtype=torch.float32, device=device)
        centers = torch.stack((c_left, c_right), dim=0)
        rots = torch.stack((rot_z, rot_z), dim=0)
        return _pack_obb_jaws(centers, rots)

    return TetIPCProblem(
        manifest=manifest,
        tet=tet,
        jaw_half_extents=jaw_he,
        body_at=body_at,
        d_hat=d_hat,
        contact_k=float(mat.get("contact_k", 2e4)),
        barrier_eps=float(mat.get("barrier_eps", 1e-3)),
        friction=float(mat["friction"]),
        friction_eps=float(mat.get("friction_eps", 0.01)),
        dat_gamma=float(mat.get("dat_gamma", 0.85)),
    )


TIER2_MANIP_BUILDERS: dict[str, Callable[[SceneManifest, torch.device], BenchProblem]] = {
    "manip_sheet_insert": _build_manip_sheet_insert,
    "manip_cloth_pinch_lift": _build_manip_cloth_pinch_lift,
    "manip_cable_peg_wrap": _build_manip_cable_peg_wrap,
    "manip_soft_grasp_rotate": _build_manip_soft_grasp_rotate,
}


def build_tier2_manip_scene(manifest: SceneManifest, device: torch.device) -> BenchProblem:
    fn = TIER2_MANIP_BUILDERS[manifest.scene_id]
    return fn(manifest, device)
