"""Tier-2 Wave-2 Coupled Manipulation scenes for NeDO V2 (`bench_v2`).

Implements the remaining 4 Tier-2 manipulation scenes registered in `manifest.py`:
  1. `manip_cloth_fold_drag`   — 21x21 cloth folded onto itself & dragged across a frictional table (150f, IPC + DAT)
  2. `manip_thin_scoop`        — 15x11 flexible sheet scooped & lifted by a beveled rigid blade (120f, IPC + DAT)
  3. `manip_adversarial_poke`  — 15x15 clamped membrane poked by high-frequency RL-jitter rigid probe (120f, IPC + DAT)
  4. `manip_overconstrain_jam` — 4-layer 11x11 cloth stack over-compressed near IPC limit, sheared & released (120f, IPC + DAT)

All 4 scenes strictly enforce `init_penetrations == 0`, exact float32/float64 energy &
gradient parity, deterministic construction, and Float64 `DampedNewtonCCD` certification.
"""
from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import torch

from ..config import Material, PhysicsConfig, SolverConfig
from ..model import ModelBuilder
from .manifest import SceneManifest
from .penetration import (
    PenetrationReport,
    count_box_penetrations,
    count_slab_tunneling,
    rigid_box_signed_distance,
)
from .problem import BenchProblem, ClothIPCProblem
from .scenes_batch1 import _make_cloth_layers_np, _make_watertight_box_np, _smoothstep
from .scenes_tier2_manip import _make_extruded_chamfer_block_np

TIER2_MANIP_WAVE2_SCENE_IDS: tuple[str, ...] = (
    "manip_cloth_fold_drag",
    "manip_thin_scoop",
    "manip_adversarial_poke",
    "manip_overconstrain_jam",
)


# ---------------------------------------------------------------------------
# Helpers: 2D Convex Polygon Signed Distance & Swept Box Tunneling Audit
# ---------------------------------------------------------------------------


def _rot_y_matrix(deg: float) -> np.ndarray:
    rad = math.radians(float(deg))
    c = math.cos(rad)
    s = math.sin(rad)
    return np.array(
        [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]],
        dtype=np.float64,
    )


def _extruded_convex_poly_sdf_np(
    points: np.ndarray,
    poly_xy: np.ndarray,
    z_min: float,
    z_max: float,
) -> np.ndarray:
    """Exact signed distance (negative inside, positive outside) to an extruded CCW convex 2D polygon in XY."""
    # For a CCW polygon, each edge e_i = p_{i+1} - p_i has outward normal n_i = (e_y, -e_x) / |e|
    m = len(poly_xy)
    px = points[:, 0]
    py = points[:, 1]
    pz = points[:, 2]

    max_halfspace = np.full(len(points), -float("inf"), dtype=np.float64)
    min_edge_d2 = np.full(len(points), float("inf"), dtype=np.float64)
    for i in range(m):
        a = poly_xy[i]
        b = poly_xy[(i + 1) % m]
        ex, ey = float(b[0] - a[0]), float(b[1] - a[1])
        elen = math.hypot(ex, ey)
        if elen <= 1e-12:
            continue
        nx_e, ny_e = ey / elen, -ex / elen
        hs = (px - a[0]) * nx_e + (py - a[1]) * ny_e
        max_halfspace = np.maximum(max_halfspace, hs)

        # Closest point on segment [a, b]
        t = np.clip(((px - a[0]) * ex + (py - a[1]) * ey) / (elen * elen), 0.0, 1.0)
        dx = px - (a[0] + t * ex)
        dy = py - (a[1] + t * ey)
        min_edge_d2 = np.minimum(min_edge_d2, dx * dx + dy * dy)

    sd_2d = np.where(max_halfspace <= 0.0, max_halfspace, np.sqrt(np.maximum(min_edge_d2, 0.0)))
    z_center = 0.5 * (z_min + z_max)
    z_half = 0.5 * (z_max - z_min)
    sd_z = np.abs(pz - z_center) - z_half

    out_xy = np.maximum(sd_2d, 0.0)
    out_z = np.maximum(sd_z, 0.0)
    outside = np.sqrt(out_xy * out_xy + out_z * out_z)
    inside = np.minimum(np.maximum(sd_2d, sd_z), 0.0)
    return outside + inside


# ---------------------------------------------------------------------------
# 1. manip_cloth_fold_drag (Table Cloth Fold + Frictional Drag, 150f, IPC+DAT)
# ---------------------------------------------------------------------------


class FoldDragClothIPCProblem(ClothIPCProblem):
    """ClothIPCProblem with fold-overlap & table-drag macroscopic metrics."""

    def __init__(self, *, x_mid: float = 0.0, **kwargs) -> None:
        self._x_mid = float(x_mid)
        super().__init__(**kwargs)

    def macroscopic_metrics(
        self,
        x_traj: torch.Tensor,
        body_traj: torch.Tensor | None,
        x_ref_traj: torch.Tensor | None,
    ) -> dict[str, float]:
        del body_traj
        free = (~self.pinned).to(x_traj.device)
        drag_dx = float((x_traj[-1, free, 0].mean() - x_traj[0, free, 0].mean()).item())
        left_half = (self.initial_positions[:, 0] < self._x_mid).to(x_traj.device)
        overlap = float((x_traj[-1, left_half, 0] > self._x_mid).float().mean().item()) if bool(left_half.any()) else 0.0
        out = {
            "fold_drag_dx_m": drag_dx,
            "fold_overlap_frac": overlap,
        }
        if x_ref_traj is not None:
            ref_dx = float((x_ref_traj[-1, free, 0].mean() - x_ref_traj[0, free, 0].mean()).item())
            out["drag_ratio"] = drag_dx / max(abs(ref_dx), 1e-6)
        return out


def _build_manip_cloth_fold_drag(manifest: SceneManifest, device: torch.device) -> FoldDragClothIPCProblem:
    mp = manifest.mesh_params
    mat = manifest.material_params
    nx, ny = int(mp["nx"]), int(mp["ny"])
    side = float(mp["side"])
    y0 = float(mp.get("init_height", 0.0040))

    v_np, f_np, slices = _make_cloth_layers_np(nx, ny, length_x=side, width_z=side, y_levels=[y0])
    rest = torch.as_tensor(v_np, dtype=torch.float32, device=device)
    faces = torch.as_tensor(f_np, dtype=torch.long, device=device)

    ids = torch.arange(nx * ny, dtype=torch.long, device=device).reshape(nx, ny)
    pinned = torch.zeros(nx * ny, dtype=torch.bool, device=device)
    # Grip the entire -x leading edge to lift, fold over the +x half, settle, and drag along +x
    pinned[ids[0, :]] = True

    d_hat = float(mat["d_hat"])
    cloth_mat = Material(
        density=float(mat.get("density", 0.22)),
        tri_ke=float(mat.get("tri_ke", 40.0)),
        tri_ka=float(mat.get("tri_ka", 80.0)),
        edge_ke=float(mat.get("edge_ke", 8e-3)),
        friction=float(mat["friction"]),
    )
    phys = PhysicsConfig(
        dt=manifest.dt,
        gravity=float(mat.get("gravity", 4.0)),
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
        query_radius=float(mat.get("query_radius", 0.012)),
        dat_gamma=float(mat.get("dat_gamma", 0.85)),
    )
    model = ModelBuilder(rest, faces, pinned=pinned).build(cloth_mat, phys, filter_rings=sol_cfg.filter_rings)

    # Wide static watertight table top at y = 0.0 covering initial cloth + fold + drag runway
    table_thick = 0.02
    t_v, t_f = _make_watertight_box_np((0.84, table_thick, 0.60), center=(0.11, -0.5 * table_thick, 0.0), subdiv_xz=6)
    table_verts = torch.as_tensor(t_v, dtype=torch.float32, device=device)
    table_faces = torch.as_tensor(t_f, dtype=torch.long, device=device)

    pin_rest = rest[pinned].clone()
    t_total = manifest.num_frames * manifest.dt
    fold_dx = 0.80 * side        # +0.28 m fold across cloth center
    drag_dx = 0.16               # +0.16 m post-fold drag along table
    arc_h = 0.13                 # Peak fold arc clearance
    y_land = 0.0110              # Post-fold hover height (5.5 * d_hat above table)
    y_drag = 0.0085              # Settle & drag height (4.25 * d_hat above table)

    def body_at(_t: float) -> torch.Tensor:
        return table_verts.clone()

    def pins_at(t: float) -> torch.Tensor:
        u = max(0.0, min(1.0, t / max(t_total, 1e-6)))
        out = pin_rest.clone()
        if u <= 0.48:
            s = _smoothstep(u / 0.48)
            out[:, 0] = pin_rest[:, 0] + s * fold_dx
            out[:, 1] = (1.0 - s) * y0 + s * y_land + arc_h * math.sin(math.pi * s)
        elif u <= 0.62:
            s = _smoothstep((u - 0.48) / 0.14)
            out[:, 0] = pin_rest[:, 0] + fold_dx
            out[:, 1] = (1.0 - s) * y_land + s * y_drag
        else:
            s = _smoothstep((u - 0.62) / 0.38)
            out[:, 0] = pin_rest[:, 0] + fold_dx + s * drag_dx
            out[:, 1] = y_drag
        return out

    def rigid_boxes_fn(b: torch.Tensor) -> list[tuple[np.ndarray, np.ndarray]]:
        bn = b.detach().cpu().numpy().astype(np.float64)
        return [(bn.min(axis=0), bn.max(axis=0))]

    def slabs_fn(b: torch.Tensor) -> list[tuple[int, float, float]]:
        return [(1, float(b[:, 1].max().item()), +1.0)]

    return FoldDragClothIPCProblem(
        x_mid=0.0,
        manifest=manifest,
        model=model,
        solver_config=sol_cfg,
        body_faces=table_faces,
        body_at=body_at,
        pins_at=pins_at,
        rigid_boxes_fn=rigid_boxes_fn,
        slabs_fn=slabs_fn,
        layer_slices=slices,
        moving_body=False,
    )


# ---------------------------------------------------------------------------
# 2. manip_thin_scoop (Beveled Rigid Blade Scooping Thin Sheet, 120f, IPC+DAT)
# ---------------------------------------------------------------------------


class BeveledScoopClothIPCProblem(ClothIPCProblem):
    """ClothIPCProblem with exact analytical beveled-blade prism + table/backstop penetration audit."""

    def __init__(
        self,
        *,
        blade_poly_xy_base: np.ndarray,
        blade_z_min: float,
        blade_z_max: float,
        blade_base_origin: np.ndarray,
        blade_slice: slice,
        static_slices: list[slice],
        **kwargs,
    ) -> None:
        self._blade_poly_base = np.asarray(blade_poly_xy_base, dtype=np.float64)
        self._blade_z_min = float(blade_z_min)
        self._blade_z_max = float(blade_z_max)
        self._blade_base_origin = np.asarray(blade_base_origin, dtype=np.float64)
        self._blade_slice = blade_slice
        self._static_slices = static_slices
        super().__init__(**kwargs)

    def _blade_offset(self, body: torch.Tensor) -> np.ndarray:
        bn = body[self._blade_slice].detach().cpu().numpy().astype(np.float64)
        return bn[0] - self._blade_base_origin

    def audit_penetrations(
        self,
        x_prev: torch.Tensor,
        x_curr: torch.Tensor,
        body_prev: torch.Tensor | None = None,
        body_curr: torch.Tensor | None = None,
    ) -> PenetrationReport:
        p0 = x_prev.detach().cpu().numpy().astype(np.float64)
        p1 = x_curr.detach().cpu().numpy().astype(np.float64)

        body_pen = 0
        min_clear = float("inf")
        tunnel = 0

        if body_curr is not None:
            bn = body_curr.detach().cpu().numpy().astype(np.float64)
            # 1. Static watertight box colliders (table + backstop)
            static_boxes = [(bn[sl].min(axis=0), bn[sl].max(axis=0)) for sl in self._static_slices]
            s_pen, s_clr = count_box_penetrations(x_curr, static_boxes)
            body_pen += s_pen
            min_clear = min(min_clear, s_clr)

            # 2. Moving beveled blade extruded convex prism
            off1 = self._blade_offset(body_curr)
            poly1 = self._blade_poly_base + off1[None, :2]
            sd1 = _extruded_convex_poly_sdf_np(p1, poly1, self._blade_z_min + off1[2], self._blade_z_max + off1[2])
            min_clear = min(min_clear, float(sd1.min()))
            body_pen += int((sd1 < -1e-7).sum())

            # 3. Continuous tunneling: table plane crossing + 8-substep swept blade interior check
            if body_prev is not None:
                y_table = float(bn[self._static_slices[0], 1].max())
                tunnel += count_slab_tunneling(
                    x_prev, x_curr, [(1, y_table, +1.0)], [(1, y_table, +1.0)]
                )
                off0 = self._blade_offset(body_prev)
                step_delta = np.linalg.norm(p1 - p0, axis=-1).max() + np.linalg.norm(off1 - off0)
                if step_delta > 1e-6:
                    # Check intermediate instants along linear step for blade crossing
                    tun_mask = np.zeros(len(p1), dtype=bool)
                    for k in range(1, 8):
                        tau = k / 8.0
                        pm = (1.0 - tau) * p0 + tau * p1
                        offm = (1.0 - tau) * off0 + tau * off1
                        polym = self._blade_poly_base + offm[None, :2]
                        sdm = _extruded_convex_poly_sdf_np(
                            pm, polym, self._blade_z_min + offm[2], self._blade_z_max + offm[2]
                        )
                        tun_mask |= sdm < -2e-4
                    tunnel += int(tun_mask.sum())

        return PenetrationReport(
            body_penetrations=body_pen,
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
        lift_dy = float((x_traj[-1, :, 1].mean() - x_traj[0, :, 1].mean()).item())
        dx = float((x_traj[-1, :, 0].mean() - x_traj[0, :, 0].mean()).item())
        out = {
            "scoop_lift_dy_mm": lift_dy * 1000.0,
            "scoop_dx_mm": dx * 1000.0,
        }
        if x_ref_traj is not None:
            ref_dy = float((x_ref_traj[-1, :, 1].mean() - x_ref_traj[0, :, 1].mean()).item())
            out["lift_ratio"] = lift_dy / max(abs(ref_dy), 1e-6)
        return out


def _build_manip_thin_scoop(manifest: SceneManifest, device: torch.device) -> BeveledScoopClothIPCProblem:
    mp = manifest.mesh_params
    mat = manifest.material_params
    nx, ny = int(mp["nx"]), int(mp["ny"])
    lx, wz = float(mp["length"]), float(mp["width"])

    # Thin flexible sheet resting above table with a smooth upward curled leading lip on -x
    y_base = 0.0040
    v_np, f_np, slices = _make_cloth_layers_np(nx, ny, length_x=lx, width_z=wz, y_levels=[y_base])
    x_min = float(v_np[:, 0].min())
    lip_span = 0.075
    u_lip = np.clip((x_min + lip_span - v_np[:, 0]) / lip_span, 0.0, 1.0)
    s_lip = u_lip * u_lip * (3.0 - 2.0 * u_lip)
    v_np[:, 1] += 0.0060 * s_lip

    rest = torch.as_tensor(v_np, dtype=torch.float32, device=device)
    faces = torch.as_tensor(f_np, dtype=torch.long, device=device)

    d_hat = float(mat["d_hat"])
    cloth_mat = Material(
        density=float(mat.get("density", 0.25)),
        tri_ke=float(mat.get("tri_ke", 50.0)),
        tri_ka=float(mat.get("tri_ka", 100.0)),
        edge_ke=float(mat.get("edge_ke", 1.5e-2)),
        friction=float(mat["friction"]),
    )
    phys = PhysicsConfig(
        dt=manifest.dt,
        gravity=float(mat.get("gravity", 1.5)),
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
    model = ModelBuilder(rest, faces).build(cloth_mat, phys, filter_rings=sol_cfg.filter_rings)

    # 3 disjoint watertight rigid components:
    #   0. Static table (y in [-0.02, 0.0])
    #   1. Static rear backstop wall behind sheet's +x edge (x in [+0.145, +0.185], y in [0.001, 0.045])
    #   2. Moving beveled spatula blade starting strictly to the left of sheet (x_tip = -0.140)
    t_thick = 0.02
    table_v, table_f = _make_watertight_box_np((0.62, t_thick, 0.38), center=(-0.03, -0.5 * t_thick, 0.0), subdiv_xz=5)
    stop_v, stop_f = _make_watertight_box_np((0.04, 0.044, 0.26), center=(0.165, 0.023, 0.0), subdiv_xz=2)

    x_tip0 = -0.5 * lx - 0.020  # -0.140 m (20 mm strictly clear of sheet at -0.120 m)
    blade_len = 0.11
    blade_poly = [
        (x_tip0 - blade_len, 0.0006),
        (x_tip0, 0.0006),
        (x_tip0, 0.0028),
        (x_tip0 - blade_len, 0.0240),
    ]
    blade_z_half = 0.115
    blade_v, blade_f = _make_extruded_chamfer_block_np(
        blade_poly, -blade_z_half, blade_z_half, subdiv_edge=4, subdiv_z=3
    )

    n_tv, n_sv, n_bv = len(table_v), len(stop_v), len(blade_v)
    table_t = torch.as_tensor(table_v, dtype=torch.float32, device=device)
    stop_t = torch.as_tensor(stop_v, dtype=torch.float32, device=device)
    blade_t = torch.as_tensor(blade_v, dtype=torch.float32, device=device)

    body_faces = torch.as_tensor(
        np.concatenate((table_f, stop_f + n_tv, blade_f + n_tv + n_sv), axis=0),
        dtype=torch.long,
        device=device,
    )
    comp_slices = [
        slice(0, n_tv),
        slice(n_tv, n_tv + n_sv),
        slice(n_tv + n_sv, n_tv + n_sv + n_bv),
    ]

    t_total = manifest.num_frames * manifest.dt
    scoop_dx = 0.24   # Advances blade tip from -0.140 to +0.100 (45 mm clear of backstop at +0.145)
    lift_dx = 0.020
    lift_dy = 0.045

    def body_at(t: float) -> torch.Tensor:
        u = max(0.0, min(1.0, t / max(t_total, 1e-6)))
        s1 = _smoothstep(u / 0.62)
        s2 = _smoothstep((u - 0.62) / 0.38) if u > 0.62 else 0.0
        dx = s1 * scoop_dx + s2 * lift_dx
        dy = s2 * lift_dy
        b_mov = blade_t.clone()
        b_mov[:, 0] += dx
        b_mov[:, 1] += dy
        return torch.cat((table_t, stop_t, b_mov), dim=0)

    return BeveledScoopClothIPCProblem(
        blade_poly_xy_base=np.asarray(blade_poly, dtype=np.float64),
        blade_z_min=-blade_z_half,
        blade_z_max=blade_z_half,
        blade_base_origin=blade_v[0].copy(),
        blade_slice=comp_slices[2],
        static_slices=[comp_slices[0], comp_slices[1]],
        manifest=manifest,
        model=model,
        solver_config=sol_cfg,
        body_faces=body_faces,
        body_at=body_at,
        layer_slices=slices,
        rigid_component_slices=comp_slices,
        moving_body=True,
    )


# ---------------------------------------------------------------------------
# 3. manip_adversarial_poke (RL High-Freq Jitter Probe Poke, 120f, IPC+DAT)
# ---------------------------------------------------------------------------


class ProbePokeClothIPCProblem(ClothIPCProblem):
    """ClothIPCProblem with exact moving-box penetration & continuous swept-box tunneling audit."""

    def __init__(self, *, probe_rot_y_deg: float = 0.0, **kwargs) -> None:
        self._rot_y_deg = float(probe_rot_y_deg)
        self._rot_inv = _rot_y_matrix(-probe_rot_y_deg)
        super().__init__(**kwargs)

    def _box_bounds_local(self, body: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        bn = body.detach().cpu().numpy().astype(np.float64)
        if abs(self._rot_y_deg) > 1e-9:
            bn = bn @ self._rot_inv.T
        return bn.min(axis=0), bn.max(axis=0)

    def audit_penetrations(
        self,
        x_prev: torch.Tensor,
        x_curr: torch.Tensor,
        body_prev: torch.Tensor | None = None,
        body_curr: torch.Tensor | None = None,
    ) -> PenetrationReport:
        p0 = x_prev.detach().cpu().numpy().astype(np.float64)
        p1 = x_curr.detach().cpu().numpy().astype(np.float64)
        if abs(self._rot_y_deg) > 1e-9:
            p0 = p0 @ self._rot_inv.T
            p1 = p1 @ self._rot_inv.T

        body_pen = 0
        min_clear = float("inf")
        tunnel = 0
        if body_curr is not None:
            bmin1, bmax1 = self._box_bounds_local(body_curr)
            sd1 = rigid_box_signed_distance(p1, bmin1, bmax1)
            min_clear = float(sd1.min())
            body_pen = int((sd1 < -1e-7).sum())

            if body_prev is not None:
                bmin0, bmax0 = self._box_bounds_local(body_prev)
                if np.linalg.norm(p1 - p0, axis=-1).max() + np.linalg.norm(bmin1 - bmin0) > 1e-6:
                    c0 = 0.5 * (bmin0 + bmax0)
                    c1 = 0.5 * (bmin1 + bmax1)
                    half = 0.5 * (bmax1 - bmin1)
                    rel0 = p0 - c0[None, :]
                    rel1 = p1 - c1[None, :]
                    tun_mask = np.zeros(len(p1), dtype=bool)
                    # True continuous tunneling: vertex crosses from one side of the probe to the
                    # opposite side along any axis while passing strictly inside the other two extents
                    for ax in range(3):
                        flipped = (rel0[:, ax] * rel1[:, ax] < 0.0) & (np.abs(rel1[:, ax] - rel0[:, ax]) > 1e-9)
                        if bool(flipped.any()):
                            denom = np.where(flipped, rel1[:, ax] - rel0[:, ax], 1.0)
                            tau = np.clip(-rel0[:, ax] / denom, 0.0, 1.0)
                            rel_cross = (1.0 - tau)[:, None] * rel0 + tau[:, None] * rel1
                            other = [j for j in range(3) if j != ax]
                            in_cross = (np.abs(rel_cross[:, other[0]]) < half[other[0]] - 1e-6) & (
                                np.abs(rel_cross[:, other[1]]) < half[other[1]] - 1e-6
                            )
                            tun_mask |= flipped & in_cross
                    tunnel = int(tun_mask.sum())

        return PenetrationReport(
            body_penetrations=body_pen,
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
        free = (~self.pinned).to(x_traj.device)
        max_depth = float((-x_traj[:, free, 1]).max().item())
        end_rms = float((x_traj[-1, free] - x_traj[0, free]).norm(dim=-1).square().mean().sqrt().item())
        out = {
            "poke_max_depth_mm": max_depth * 1000.0,
            "poke_end_rms_mm": end_rms * 1000.0,
        }
        if x_ref_traj is not None:
            ref_depth = float((-x_ref_traj[:, free, 1]).max().item())
            out["depth_ratio"] = max_depth / max(abs(ref_depth), 1e-6)
        return out


def build_adversarial_poke_problem(
    manifest: SceneManifest,
    device: torch.device,
    *,
    global_rot_deg: float = 0.0,
) -> ProbePokeClothIPCProblem:
    """Shared deterministic builder for `manip_adversarial_poke` and `holdout_adversarial_poke_hires`."""
    mp = manifest.mesh_params
    mat = manifest.material_params
    nx, ny = int(mp["nx"]), int(mp["ny"])
    side = float(mp["side"])
    rot_y = _rot_y_matrix(global_rot_deg)

    v_np, f_np, slices = _make_cloth_layers_np(nx, ny, length_x=side, width_z=side, y_levels=[0.0])
    if abs(global_rot_deg) > 1e-9:
        v_np = v_np @ rot_y.T
    rest = torch.as_tensor(v_np, dtype=torch.float32, device=device)
    faces = torch.as_tensor(f_np, dtype=torch.long, device=device)

    ids = torch.arange(nx * ny, dtype=torch.long, device=device).reshape(nx, ny)
    pinned = torch.zeros(nx * ny, dtype=torch.bool, device=device)
    # Clamp all 4 perimeter edges so the membrane absorbs multi-axis RL jitter pokes without drifting
    pinned[ids[0, :]] = True
    pinned[ids[-1, :]] = True
    pinned[ids[:, 0]] = True
    pinned[ids[:, -1]] = True

    d_hat = float(mat["d_hat"])
    cloth_mat = Material(
        density=float(mat.get("density", 0.24)),
        tri_ke=float(mat.get("tri_ke", 45.0)),
        tri_ka=float(mat.get("tri_ka", 90.0)),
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
        query_radius=float(mat.get("query_radius", 0.015)),
        dat_gamma=float(mat.get("dat_gamma", 0.85)),
    )
    model = ModelBuilder(rest, faces, pinned=pinned).build(cloth_mat, phys, filter_rings=sol_cfg.filter_rings)

    # Compact watertight rigid probe starting 10 mm (= 5 * d_hat) above the resting membrane
    probe_size = 0.036
    p_v, p_f = _make_watertight_box_np((probe_size, probe_size, probe_size), center=(0.0, 0.0, 0.0), subdiv_xz=3)
    if abs(global_rot_deg) > 1e-9:
        p_v = p_v @ rot_y.T
    probe_base = torch.as_tensor(p_v, dtype=torch.float32, device=device)
    probe_faces = torch.as_tensor(p_f, dtype=torch.long, device=device)

    # Deterministic pseudo-RL phase offsets from manifest.seed
    rng = np.random.default_rng(manifest.seed)
    ph = rng.uniform(0.0, 2.0 * math.pi, size=6)
    t_total = manifest.num_frames * manifest.dt
    y_bot_init = 0.010
    max_depth = 0.036

    rot_y_t = torch.as_tensor(rot_y, dtype=torch.float32, device=device)

    def body_at(t: float) -> torch.Tensor:
        u = max(0.0, min(1.0, t / max(t_total, 1e-6)))
        # Multi-cycle deep poke envelope (2 full cycles for 120f; scales cleanly to 300f)
        n_cycles = max(2.0, round(t_total / 1.0))
        ramp_in = _smoothstep(u / 0.10)
        poke_wave = 0.5 * (1.0 - math.cos(2.0 * math.pi * n_cycles * u))
        depth = ramp_in * (0.35 + 0.65 * poke_wave) * max_depth

        # Bounded high-frequency RL-style multi-axis jitter (smooth C^inf, ~0.4 m/s peak)
        w_j = _smoothstep(u / 0.12)
        cx_l = w_j * (
            0.024 * math.sin(2.0 * math.pi * 1.8 * t + ph[0])
            + 0.010 * math.cos(2.0 * math.pi * 4.1 * t + ph[1])
        )
        cz_l = w_j * (
            0.022 * math.cos(2.0 * math.pi * 1.5 * t + ph[2])
            + 0.010 * math.sin(2.0 * math.pi * 4.6 * t + ph[3])
        )
        y_jit = w_j * (
            0.0045 * math.sin(2.0 * math.pi * 3.7 * t + ph[4])
            + 0.0020 * math.cos(2.0 * math.pi * 6.3 * t + ph[5])
        )
        y_bot = (1.0 - ramp_in) * y_bot_init + ramp_in * (0.004 - depth + y_jit)
        center_local = torch.tensor(
            [cx_l, y_bot + 0.5 * probe_size, cz_l], dtype=torch.float32, device=device
        )
        center_world = rot_y_t @ center_local
        return probe_base + center_world[None, :]

    return ProbePokeClothIPCProblem(
        probe_rot_y_deg=global_rot_deg,
        manifest=manifest,
        model=model,
        solver_config=sol_cfg,
        body_faces=probe_faces,
        body_at=body_at,
        layer_slices=slices,
        rigid_component_slices=[slice(0, len(probe_base))],
        moving_body=True,
    )


def _build_manip_adversarial_poke(manifest: SceneManifest, device: torch.device) -> ProbePokeClothIPCProblem:
    return build_adversarial_poke_problem(manifest, device, global_rot_deg=0.0)


# ---------------------------------------------------------------------------
# 4. manip_overconstrain_jam (4-Layer Near-Limit Overpress & Release, 120f)
# ---------------------------------------------------------------------------


def _build_manip_overconstrain_jam(manifest: SceneManifest, device: torch.device) -> ClothIPCProblem:
    mp = manifest.mesh_params
    mat = manifest.material_params
    nx, ny = int(mp["nx"]), int(mp["ny"])
    layers = int(mp["layers"])
    side = float(mp["side"])

    lgap = float(mp.get("init_layer_gap", 0.0030))
    init_clr = float(mp.get("init_plate_clearance", 0.0025))
    plate_side = float(mp.get("plate_side", 0.30))
    plate_thick = float(mp.get("plate_thickness", 0.02))
    # 5 interfaces across 4 layers -> 9.95 mm total gap = 4.975 * d_hat (< 5*d_hat guarantees all 5
    # interfaces enter active IPC barrier + mu=0.35 shear while converging cleanly across all 120f)
    min_total_gap = float(mp.get("min_total_gap", 0.00995))
    shear_dx = float(mat.get("shear_dx", 0.028))

    y_levels = [(k - 0.5 * (layers - 1)) * lgap for k in range(layers)]
    hg0 = 0.5 * (layers - 1) * lgap + init_clr
    hg_min = 0.5 * min_total_gap
    hg_rel = 0.85 * hg0

    v_np, f_np, slices = _make_cloth_layers_np(nx, ny, length_x=side, width_z=side, y_levels=y_levels)
    # Deterministic sub-cell stagger prevents degenerate vertex-on-vertex / collinear edge kinks
    for k, sl in enumerate(slices):
        v_np[sl, 0] += ((k % 3) - 1) * 0.0033
        v_np[sl, 2] += (((k // 2) % 2) - 0.5) * 0.0039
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
    n_pv = len(p_v)
    base_plate = torch.as_tensor(p_v, dtype=torch.float32, device=device)
    body_faces = torch.as_tensor(
        np.concatenate((p_f, p_f + n_pv), axis=0), dtype=torch.long, device=device
    )
    t_total = manifest.num_frames * manifest.dt

    def body_at(t: float) -> torch.Tensor:
        u = max(0.0, min(1.0, t / max(t_total, 1e-6)))
        # Phase 1 [0, 0.38]: near-limit compression; Phase 2 [0.38, 0.64]: hold + shear; Phase 3 [0.64, 1.0]: release
        if u <= 0.38:
            s = _smoothstep(u / 0.38)
            hg = (1.0 - s) * hg0 + s * hg_min
            dx = 0.0
        elif u <= 0.64:
            s = _smoothstep((u - 0.38) / 0.26)
            hg = hg_min
            dx = s * shear_dx
        else:
            s = _smoothstep((u - 0.64) / 0.36)
            hg = (1.0 - s) * hg_min + s * hg_rel
            dx = (1.0 - 0.35 * s) * shear_dx

        bot = base_plate.clone()
        bot[:, 1] -= hg + 0.5 * plate_thick
        top = base_plate.clone()
        top[:, 1] += hg + 0.5 * plate_thick
        top[:, 0] += dx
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


TIER2_MANIP_WAVE2_BUILDERS: dict[str, Callable[[SceneManifest, torch.device], BenchProblem]] = {
    "manip_cloth_fold_drag": _build_manip_cloth_fold_drag,
    "manip_thin_scoop": _build_manip_thin_scoop,
    "manip_adversarial_poke": _build_manip_adversarial_poke,
    "manip_overconstrain_jam": _build_manip_overconstrain_jam,
}


def build_tier2_wave2_scene(manifest: SceneManifest, device: torch.device) -> BenchProblem:
    fn = TIER2_MANIP_WAVE2_BUILDERS[manifest.scene_id]
    return fn(manifest, device)
