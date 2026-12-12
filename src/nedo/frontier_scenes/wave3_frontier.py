"""Frontier Wave-3 New Physics & Robotics Manipulation Scene Suite (`wave3_frontier.py`).

Read-only reuse of ``nedo.bench_v2.problem`` (``BenchProblem``, ``ClothIPCProblem``,
``RodEEIPCProblem``, ``CoupledSmoothProblem``) without modifying any locked file.

Implements 6 frontier OOD physics / robotic manipulation scenes beyond the 31-scene ``bench_v2`` catalog:
  1. `frontier_cable_knot_tighten`      — dual-loop interlocked elastic rope clasp knot drawn tight (RodEEIPC)
  2. `frontier_garment_arm_dress`       — closed cylindrical cloth sleeve sliding over moving rigid arm (ClothIPC)
  3. `frontier_multibody_stack_collapse`— 3 ABD + 2 heterogeneous Tet + Cloth base stack topple & impact (CoupledSmooth)
  4. `frontier_cloth_wrap_cylinder`     — membrane-locked sheet wrapping around a rotating rigid drum (ClothIPC)
  5. `frontier_recovery_perturbed_init` — large-dt (1/20s) + high-speed impulse + perturbed-strain recovery (CoupledSmooth)
  6. `frontier_hetero_extreme_mass_1e6` — 10^6:1 mass ratio x 10^6:1 stiffness ratio 4-way ill-conditioned system (CoupledSmooth)
"""
from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from ..bench_v2.penetration import PenetrationReport
from ..bench_v2.problem import (
    BenchProblem,
    ClothIPCProblem,
    CoupledSmoothProblem,
    RodEEIPCProblem,
    StepContext,
    _friction_work_f64,
    _ipc_potential_f64,
    _segment_closest_params_f64,
)
from ..bench_v2.scenes_batch1 import _make_cloth_layers_np, _smoothstep
from ..config import Material, PhysicsConfig, SolverConfig
from ..energy.tet_hessian import HeterogeneousTetSystem
from ..model import ModelBuilder
from ..physics.abd import ABDSystem
from ..physics.coupled import BodyVertexCoupling, CoupledSystem, VertexSpringCoupling, _rod_energy_f64
from ..physics.rod import RodSystem
from ..scenes import _cuboid_tets
from .manifest import WAVE3_SCENE_IDS, FrontierSceneManifest, get_frontier_manifest

# ---------------------------------------------------------------------------
# Deterministic Geometry Primitives for Wave-3 Scenes
# ---------------------------------------------------------------------------


def _make_watertight_cylinder_np(
    radius: float,
    length: float,
    *,
    axis: int = 0,
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    n_theta: int = 18,
    n_axial: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a closed, outward-oriented watertight cylinder mesh along axis `0=x`, `1=y`, or `2=z`."""
    r = float(radius)
    half_l = 0.5 * float(length)
    cx, cy, cz = (float(center[0]), float(center[1]), float(center[2]))
    thetas = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False, dtype=np.float64)
    ax_vals = np.linspace(-half_l, +half_l, n_axial + 1, dtype=np.float64)

    rings: list[np.ndarray] = []
    for a_val in ax_vals:
        u = r * np.cos(thetas)
        v = r * np.sin(thetas)
        a_col = np.full(n_theta, a_val, dtype=np.float64)
        if axis == 0:
            ring = np.column_stack((a_col + cx, u + cy, v + cz))
        elif axis == 1:
            ring = np.column_stack((u + cx, a_col + cy, v + cz))
        else:
            ring = np.column_stack((u + cx, v + cy, a_col + cz))
        rings.append(ring)

    # Cap center vertices
    if axis == 0:
        cap_lo = np.array([[cx - half_l, cy, cz]], dtype=np.float64)
        cap_hi = np.array([[cx + half_l, cy, cz]], dtype=np.float64)
    elif axis == 1:
        cap_lo = np.array([[cx, cy - half_l, cz]], dtype=np.float64)
        cap_hi = np.array([[cx, cy + half_l, cz]], dtype=np.float64)
    else:
        cap_lo = np.array([[cx, cy, cz - half_l]], dtype=np.float64)
        cap_hi = np.array([[cx, cy, cz + half_l]], dtype=np.float64)

    verts = np.concatenate((*rings, cap_lo, cap_hi), axis=0)
    idx_lo = (n_axial + 1) * n_theta
    idx_hi = idx_lo + 1

    faces: list[tuple[int, int, int]] = []
    for ka in range(n_axial):
        b0 = ka * n_theta
        b1 = (ka + 1) * n_theta
        for j in range(n_theta):
            jn = (j + 1) % n_theta
            faces.append((b0 + j, b1 + j, b1 + jn))
            faces.append((b0 + j, b1 + jn, b0 + jn))

    # End caps: match opposite directed rim edges of the side wall for a strictly oriented 2-manifold
    # Side wall uses (b0+jn -> b0+j) on ka=0 rim and (b1+j -> b1+jn) on ka=n_axial-1 rim.
    for j in range(n_theta):
        jn = (j + 1) % n_theta
        faces.append((idx_lo, j, jn))
        hi_base = n_axial * n_theta
        faces.append((idx_hi, hi_base + jn, hi_base + j))

    v_arr = verts.astype(np.float64)
    f_arr = np.asarray(faces, dtype=np.int64)
    # Enforce positive signed volume (outward normals required by BodyContactQuery sign parity)
    v0, v1, v2 = v_arr[f_arr[:, 0]], v_arr[f_arr[:, 1]], v_arr[f_arr[:, 2]]
    vol = float(np.einsum("ij,ij->i", v0, np.cross(v1, v2)).sum() / 6.0)
    if vol < 0.0:
        f_arr = f_arr[:, [0, 2, 1]]
    return v_arr, f_arr


def _make_cloth_sleeve_tube_np(
    radius: float,
    x_min: float,
    x_max: float,
    *,
    n_theta: int = 14,
    n_axial: int = 9,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a closed cylindrical garment sleeve mesh along the x-axis."""
    thetas = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False, dtype=np.float64)
    xs = np.linspace(x_min, x_max, n_axial, dtype=np.float64)
    verts_list: list[np.ndarray] = []
    for xv in xs:
        ring = np.column_stack(
            (np.full(n_theta, xv, dtype=np.float64), radius * np.cos(thetas), radius * np.sin(thetas))
        )
        verts_list.append(ring)
    verts = np.concatenate(verts_list, axis=0)

    faces: list[tuple[int, int, int]] = []
    for i in range(n_axial - 1):
        b0 = i * n_theta
        b1 = (i + 1) * n_theta
        for j in range(n_theta):
            jn = (j + 1) % n_theta
            faces.append((b0 + j, b1 + j, b1 + jn))
            faces.append((b0 + j, b1 + jn, b0 + jn))
    return verts.astype(np.float64), np.asarray(faces, dtype=np.int64)


class FrontierCylinderClothIPCProblem(ClothIPCProblem):
    """ClothIPCProblem subclass with exact analytical cylinder penetration & continuous tunneling audit."""

    def __init__(
        self,
        *,
        cyl_axis: int,
        cyl_radius: float,
        cyl_inscribed_radius: float,
        cyl_half_length: float,
        **kwargs: Any,
    ) -> None:
        self._cyl_axis = int(cyl_axis)
        self._cyl_radius = float(cyl_radius)
        self._cyl_inscribed_radius = float(cyl_inscribed_radius)
        self._cyl_half_length = float(cyl_half_length)
        super().__init__(**kwargs)

    def _cylinder_center_np(self, body_pos: torch.Tensor) -> np.ndarray:
        # Cap center vertices are stored as the final two vertices of _make_watertight_cylinder_np
        pts = body_pos.detach().cpu().numpy().astype(np.float64)
        return 0.5 * (pts[-2] + pts[-1])

    def _radial_clearance_np(self, pts: np.ndarray, center: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rel = pts - center[None, :]
        ax = self._cyl_axis
        other = [i for i in range(3) if i != ax]
        in_len = np.abs(rel[:, ax]) <= (self._cyl_half_length + 1e-6)
        rad = np.sqrt(rel[:, other[0]] ** 2 + rel[:, other[1]] ** 2)
        clear = rad - self._cyl_inscribed_radius
        return clear, in_len

    def audit_penetrations(
        self,
        x_prev: torch.Tensor,
        x_curr: torch.Tensor,
        body_prev: torch.Tensor | None = None,
        body_curr: torch.Tensor | None = None,
    ) -> PenetrationReport:
        if body_curr is None:
            return super().audit_penetrations(x_prev, x_curr, body_prev, body_curr)

        p0 = x_prev.detach().cpu().numpy().astype(np.float64)
        p1 = x_curr.detach().cpu().numpy().astype(np.float64)
        c1 = self._cylinder_center_np(body_curr)
        c0 = c1 if body_prev is None else self._cylinder_center_np(body_prev)

        clear1, in1 = self._radial_clearance_np(p1, c1)
        pen = int((in1 & (clear1 < -1e-6)).sum())
        min_clear = float(clear1[in1].min()) if bool(in1.any()) else float("inf")

        # Continuous midpoint/substep tunneling check along linear trajectory
        tunnel = 0
        if body_prev is not None:
            clear0, in0 = self._radial_clearance_np(p0, c0)
            crossed = np.zeros(len(p1), dtype=bool)
            for tau in (0.25, 0.5, 0.75, 1.0):
                pt = (1.0 - tau) * p0 + tau * p1
                ct = (1.0 - tau) * c0 + tau * c1
                cl_t, in_t = self._radial_clearance_np(pt, ct)
                crossed |= in_t & (cl_t < -1e-5)
            tunnel = int((in0 & (clear0 >= -1e-6) & crossed).sum())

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
        out: dict[str, float] = {}
        sid = self.manifest.scene_id
        free = ~self.pinned
        if sid == "frontier_garment_arm_dress":
            dx_mean = float((x_traj[-1, free, 0].mean() - x_traj[0, free, 0].mean()).item())
            out["sleeve_slide_x_m"] = dx_mean
            if x_ref_traj is not None:
                ref_dx = float((x_ref_traj[-1, free, 0].mean() - x_ref_traj[0, free, 0].mean()).item())
                out["sleeve_slide_ratio"] = dx_mean / max(abs(ref_dx), 1e-6)
        elif sid == "frontier_cloth_wrap_cylinder":
            # Measure angular sweep around cylinder z-axis of the free sheet nodes
            p_end = x_traj[-1, free].detach().cpu().numpy().astype(np.float64)
            ang = np.arctan2(p_end[:, 1], p_end[:, 0])
            out["wrap_angle_span_deg"] = float(np.degrees(np.ptp(ang)))
            if body_traj is not None:
                c_end = self._cylinder_center_np(body_traj[-1])
                cl, _ = self._radial_clearance_np(p_end, c_end)
                out["wrap_contact_frac"] = float(np.mean(cl < 3.0 * self.d_hat))
        return out


# ---------------------------------------------------------------------------
# 1. frontier_cable_knot_tighten (Codim-2 EE IPC Clasp Knot)
# ---------------------------------------------------------------------------


class FrontierKnotRodEEIPCProblem(RodEEIPCProblem):
    """RodEEIPCProblem with lagged-load differentiable f64 energy so reference certification converges tightly under high friction."""

    def _eval_energy_f64_differentiable(
        self,
        x64: torch.Tensor,
        i64: torch.Tensor,
        c64: torch.Tensor,
        ctx: StepContext,
        *,
        x_lag: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_ref_load = x64.detach() if x_lag is None else x_lag.detach()
        energy = _rod_energy_f64(self.rod, x64, i64)
        pairs = ctx.collision_snapshot.contacts if ctx.collision_snapshot is not None else None
        if pairs is not None and pairs.edge_a.numel() > 0 and self.contact_k > 0.0:
            edges = self.rod.edges.long()
            ea, eb = pairs.edge_a.long(), pairs.edge_b.long()
            a0_id, a1_id = edges[ea, 0], edges[ea, 1]
            b0_id, b1_id = edges[eb, 0], edges[eb, 1]
            a0, a1 = x64[a0_id], x64[a1_id]
            b0, b1 = x64[b0_id], x64[b1_id]
            s, t = _segment_closest_params_f64(a0, a1, b0, b1)
            sep = (a0 + s[:, None] * (a1 - a0)) - (b0 + t[:, None] * (b1 - b0))
            dist = torch.sqrt((sep * sep).sum(dim=-1).clamp_min(1e-24))
            ee_val, _ = _ipc_potential_f64(dist, self.d_hat, self.contact_k, self.barrier_eps)
            energy = energy + ee_val.sum()
            eps_f = self.friction_eps * self.dt
            if self.friction > 0.0 and eps_f > 0.0:
                with torch.no_grad():
                    s_l, t_l = _segment_closest_params_f64(
                        x_ref_load[a0_id], x_ref_load[a1_id], x_ref_load[b0_id], x_ref_load[b1_id]
                    )
                    sep_l = (x_ref_load[a0_id] + s_l[:, None] * (x_ref_load[a1_id] - x_ref_load[a0_id])) - (
                        x_ref_load[b0_id] + t_l[:, None] * (x_ref_load[b1_id] - x_ref_load[b0_id])
                    )
                    dist_l = torch.sqrt((sep_l * sep_l).sum(dim=-1).clamp_min(1e-24))
                    normal = sep_l / dist_l.clamp_min(1e-12)[:, None]
                    _, ee_load_lag = _ipc_potential_f64(dist_l, self.d_hat, self.contact_k, self.barrier_eps)
                slip = (
                    (1.0 - s_l)[:, None] * (x64[a0_id] - c64[a0_id])
                    + s_l[:, None] * (x64[a1_id] - c64[a1_id])
                    - (1.0 - t_l)[:, None] * (x64[b0_id] - c64[b0_id])
                    - t_l[:, None] * (x64[b1_id] - c64[b1_id])
                )
                energy = energy + _friction_work_f64(slip, normal, self.friction * ee_load_lag, eps_f).sum()
        return energy


def _build_frontier_cable_knot_tighten(
    manifest: FrontierSceneManifest,
    device: torch.device,
) -> FrontierKnotRodEEIPCProblem:
    mp = manifest.mesh_params
    mat = manifest.material_params
    n_per = int(mp["n_verts_per_strand"])
    radius = float(mp["loop_radius"])
    tail_len = float(mp["tail_length"])
    sep = float(mp["interlock_sep"])

    # Parameterize a U-shaped open loop in local (u, v) coordinates:
    # top straight tail -> semicircular turn of radius `radius` -> bottom straight tail.
    n_tail = max(3, n_per // 4)
    n_arc = n_per - 2 * n_tail
    if n_arc < 5:
        n_arc = 5
        n_tail = max(2, (n_per - n_arc) // 2)
        n_per = n_arc + 2 * n_tail

    def _u_loop_2d() -> np.ndarray:
        top_u = np.linspace(-tail_len, 0.0, n_tail, endpoint=False, dtype=np.float64)
        top_v = np.full_like(top_u, +radius)
        arc_th = np.linspace(0.5 * math.pi, -0.5 * math.pi, n_arc, dtype=np.float64)
        arc_u = radius * np.cos(arc_th)
        arc_v = radius * np.sin(arc_th)
        bot_u = np.linspace(0.0, -tail_len, n_tail + 1, dtype=np.float64)[1:]
        bot_v = np.full_like(bot_u, -radius)
        u_all = np.concatenate((top_u, arc_u, bot_u))
        v_all = np.concatenate((top_v, arc_v, bot_v))
        return np.column_stack((u_all, v_all))

    uv = _u_loop_2d()
    # Strand A in XY plane (z=0), apex at x = +R, opening toward -x
    strand_a = np.column_stack((uv[:, 0], uv[:, 1], np.zeros(len(uv), dtype=np.float64)))

    # Strand B in XZ plane (y=0), mirrored opening toward +x, apex at x = +R - sep
    # Interlocked topologically with Strand A while preserving >= sep (~8.5 mm > 2.4*d_hat) clearance!
    x_center_b = 2.0 * radius - sep
    strand_b = np.column_stack((x_center_b - uv[:, 0], np.zeros(len(uv), dtype=np.float64), uv[:, 1]))

    rest_np = np.concatenate((strand_a, strand_b), axis=0)
    rest = torch.as_tensor(rest_np, dtype=torch.float32, device=device)
    n_a = len(strand_a)

    idx_a = torch.arange(n_a, dtype=torch.long, device=device)
    idx_b = idx_a + n_a
    edges_a = torch.stack((idx_a[:-1], idx_a[1:]), dim=1)
    edges_b = torch.stack((idx_b[:-1], idx_b[1:]), dim=1)
    edges = torch.cat((edges_a, edges_b), dim=0)

    hinges_a = torch.stack((idx_a[:-2], idx_a[1:-1], idx_a[2:]), dim=1)
    hinges_b = torch.stack((idx_b[:-2], idx_b[1:-1], idx_b[2:]), dim=1)
    hinges = torch.cat((hinges_a, hinges_b), dim=0)

    seg_len = (rest[edges[:, 1]] - rest[edges[:, 0]]).norm(dim=-1)
    mass = torch.zeros(2 * n_a, dtype=torch.float32, device=device)
    mpl = float(mat.get("mass_per_len", 0.16))
    mass.index_add_(0, edges[:, 0], 0.5 * mpl * seg_len)
    mass.index_add_(0, edges[:, 1], 0.5 * mpl * seg_len)

    # Pin both tail ends of each interlocked strand
    pinned = torch.zeros(2 * n_a, dtype=torch.bool, device=device)
    pin_ids = [0, n_a - 1, n_a, 2 * n_a - 1]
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

    pin_rest = rest[pinned].clone()
    pull_dist = float(mat["pull_dist"])
    t_total = manifest.num_frames * manifest.dt

    def pins_at(t: float) -> torch.Tensor:
        s = _smoothstep(t / max(t_total, 1e-6))
        out = pin_rest.clone()
        # Pull Strand A tails toward -x (slightly converging in y) and Strand B tails toward +x
        out[0, 0] = pin_rest[0, 0] - 0.5 * pull_dist * s
        out[1, 0] = pin_rest[1, 0] - 0.5 * pull_dist * s
        out[0, 1] = pin_rest[0, 1] * (1.0 - 0.35 * s)
        out[1, 1] = pin_rest[1, 1] * (1.0 - 0.35 * s)

        out[2, 0] = pin_rest[2, 0] + 0.5 * pull_dist * s
        out[3, 0] = pin_rest[3, 0] + 0.5 * pull_dist * s
        out[2, 2] = pin_rest[2, 2] * (1.0 - 0.35 * s)
        out[3, 2] = pin_rest[3, 2] * (1.0 - 0.35 * s)
        return out

    sol_cfg = SolverConfig(
        cuda_graph=False,
        dat=True,
        query_radius=float(mat.get("query_radius", 0.025)),
        dat_gamma=float(mat.get("dat_gamma", 0.85)),
    )
    return FrontierKnotRodEEIPCProblem(
        manifest=manifest,
        rod=rod,
        rod_a_edges=edges_a,
        rod_b_edges=edges_b,
        pins_at=pins_at,
        d_hat=float(mat["d_hat"]),
        contact_k=float(mat["contact_k"]),
        barrier_eps=float(mat.get("barrier_eps", 1e-3)),
        friction=float(mat["friction"]),
        friction_eps=float(mat.get("friction_eps", 1e-3)),
        solver_config=sol_cfg,
    )


# ---------------------------------------------------------------------------
# 2. frontier_garment_arm_dress (Cylindrical Sleeve Sliding on Moving Rigid Arm)
# ---------------------------------------------------------------------------


def _build_frontier_garment_arm_dress(
    manifest: FrontierSceneManifest,
    device: torch.device,
) -> FrontierCylinderClothIPCProblem:
    mp = manifest.mesh_params
    mat = manifest.material_params
    n_theta = int(mp["n_theta"])
    n_axial = int(mp["n_axial"])
    r_sleeve = float(mp["sleeve_radius"])
    l_sleeve = float(mp["sleeve_length"])
    r_arm = float(mp["arm_radius"])
    l_arm = float(mp["arm_length"])
    arm_nt = int(mp.get("arm_n_theta", 16))
    arm_na = int(mp.get("arm_n_axial", 10))

    # Build cylindrical cloth sleeve centered around x in [-0.11, -0.11 + l_sleeve]
    x_sleeve_lo = -0.11
    x_sleeve_hi = x_sleeve_lo + l_sleeve
    v_np, f_np = _make_cloth_sleeve_tube_np(r_sleeve, x_sleeve_lo, x_sleeve_hi, n_theta=n_theta, n_axial=n_axial)
    rest = torch.as_tensor(v_np, dtype=torch.float32, device=device)
    faces = torch.as_tensor(f_np, dtype=torch.long, device=device)

    # Pin the leading cuff ring (i == n_axial - 1) to pull the garment sleeve along +x
    pinned = torch.zeros(len(rest), dtype=torch.bool, device=device)
    cuff_start = (n_axial - 1) * n_theta
    pinned[cuff_start : cuff_start + n_theta] = True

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
        contact_model="ipc",
        barrier_eps=float(mat.get("barrier_eps", 1e-3)),
    )
    sol_cfg = SolverConfig(
        cuda_graph=False,
        dat=True,
        query_radius=float(mat.get("query_radius", 0.022)),
        dat_gamma=float(mat.get("dat_gamma", 0.85)),
    )
    model = ModelBuilder(rest, faces, pinned=pinned).build(cloth_mat, phys, filter_rings=sol_cfg.filter_rings)

    # Watertight rigid arm centered at (0.04, 0, 0) spanning [-0.11, +0.19]
    arm_v_np, arm_f_np = _make_watertight_cylinder_np(
        r_arm, l_arm, axis=0, center=(0.04, 0.0, 0.0), n_theta=arm_nt, n_axial=arm_na
    )
    arm_v0 = torch.as_tensor(arm_v_np, dtype=torch.float32, device=device)
    arm_faces = torch.as_tensor(arm_f_np, dtype=torch.long, device=device)

    pin_rest = rest[pinned].clone()
    pull_x = float(mat["pull_x"])
    arm_lift_y = float(mat["arm_lift_y"])
    t_total = manifest.num_frames * manifest.dt

    def body_at(t: float) -> torch.Tensor:
        s = _smoothstep(t / max(t_total, 1e-6))
        out = arm_v0.clone()
        out[:, 1] = arm_v0[:, 1] + arm_lift_y * s
        return out

    def pins_at(t: float) -> torch.Tensor:
        s = _smoothstep(t / max(t_total, 1e-6))
        out = pin_rest.clone()
        out[:, 0] = pin_rest[:, 0] + pull_x * s
        out[:, 1] = pin_rest[:, 1] + arm_lift_y * s
        return out

    inscribed_r = r_arm * math.cos(math.pi / float(arm_nt))
    return FrontierCylinderClothIPCProblem(
        cyl_axis=0,
        cyl_radius=r_arm,
        cyl_inscribed_radius=inscribed_r,
        cyl_half_length=0.5 * l_arm,
        manifest=manifest,
        model=model,
        solver_config=sol_cfg,
        body_faces=arm_faces,
        body_at=body_at,
        pins_at=pins_at,
        rigid_component_slices=[slice(0, len(arm_v0))],
        moving_body=True,
    )


# ---------------------------------------------------------------------------
# 3. frontier_multibody_stack_collapse (Mixed ABD + Tet + Cloth Topple & Impact)
# ---------------------------------------------------------------------------


def _build_frontier_multibody_stack_collapse(
    manifest: FrontierSceneManifest,
    device: torch.device,
) -> CoupledSmoothProblem:
    mp = manifest.mesh_params
    mat = manifest.material_params
    n_abd = int(mp["n_abd"])
    ext = np.asarray(mp["abd_extents"], dtype=np.float64)
    ecc_x = [float(v) for v in mp["abd_eccentric_x"]]
    nx_t, ny_t, nz_t = [int(c) for c in mp["tet_cells"]]
    t_cell = float(mp["tet_cell_size"])
    n_tet_blocks = int(mp["n_tet_blocks"])
    ground_y = float(mat["ground_y"])
    ground_k = float(mat["ground_k"])

    # Stack vertical layout: Cloth pad (y=0.004) -> ABD0 -> Tet0 -> ABD1 -> Tet1 -> ABD2
    tet_h = ny_t * t_cell
    gap = 0.003
    y_cursor = ground_y + 0.008

    abd_centers_list: list[np.ndarray] = []
    tet_verts_parts: list[np.ndarray] = []
    tet_idx_parts: list[np.ndarray] = []
    tet_young_parts: list[np.ndarray] = []
    tet_block_slices: list[tuple[int, int]] = []
    tet_young_blocks = [float(v) for v in mat["tet_young_blocks"]]

    v_off = 0
    for k in range(n_abd):
        ex = ecc_x[k] if k < len(ecc_x) else 0.0
        cy = y_cursor + 0.5 * ext[1]
        abd_centers_list.append(np.array([ex, cy, 0.0], dtype=np.float64))
        y_cursor += ext[1] + gap

        if k < n_tet_blocks:
            tv, ti = _cuboid_tets(nx_t, ny_t, nz_t, t_cell)
            tv[:, 0] += ex - 0.5 * nx_t * t_cell
            tv[:, 1] += y_cursor
            tv[:, 2] -= 0.5 * nz_t * t_cell
            tet_verts_parts.append(tv)
            tet_idx_parts.append(ti + v_off)
            tet_young_parts.append(np.full(len(ti), tet_young_blocks[k % len(tet_young_blocks)], dtype=np.float64))
            tet_block_slices.append((v_off, v_off + len(tv)))
            v_off += len(tv)
            y_cursor += tet_h + gap

    # 1. ABD rigid bodies with ground contact
    abd_mass = float(mat["abd_density"]) * float(np.prod(ext))
    abd_len = float(np.mean(ext))
    abd = ABDSystem(
        lengths=torch.full((n_abd,), abd_len, dtype=torch.float32, device=device),
        masses=torch.full((n_abd,), abd_mass, dtype=torch.float32, device=device),
        extents=torch.as_tensor(np.tile(ext[None, :], (n_abd, 1)), dtype=torch.float32, device=device),
        kappa=torch.full((n_abd,), float(mat["abd_ortho_k"]), dtype=torch.float32, device=device),
        dt=manifest.dt,
        gravity=float(mat["gravity"]),
        ground_y=ground_y,
        ground_k=ground_k,
        ground_radius=0.002,
        dtype=torch.float32,
        device=device,
    )
    abd_centers = np.asarray(abd_centers_list, dtype=np.float64)
    abd_x0 = abd.rest_positions(torch.as_tensor(abd_centers, dtype=torch.float32, device=device))

    # 2. Multi-block heterogeneous Tet cushions with ground contact
    tet_np = np.concatenate(tet_verts_parts, axis=0)
    tets_np = np.concatenate(tet_idx_parts, axis=0)
    young_np = np.concatenate(tet_young_parts, axis=0)
    nu = float(mat["tet_nu"])
    tet_rest = torch.as_tensor(tet_np, dtype=torch.float32, device=device)
    tets = torch.as_tensor(tets_np, dtype=torch.long, device=device)
    mu = torch.as_tensor(young_np / (2.0 * (1.0 + nu)), dtype=torch.float32, device=device)
    lam = torch.as_tensor(young_np * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)), dtype=torch.float32, device=device) + mu
    tet = HeterogeneousTetSystem(
        rest=tet_rest,
        tets=tets,
        tet_mu=mu,
        tet_lam=lam,
        tet_density=torch.full((len(tets),), float(mat["tet_density"]), dtype=torch.float32, device=device),
        pinned=torch.zeros(len(tet_rest), dtype=torch.bool, device=device),
        dt=manifest.dt,
        gravity=float(mat["gravity"]),
        ground_y=ground_y,
        ground_k=ground_k,
        ground_radius=0.002,
    )

    # 3. Ground cushion Cloth pad under the stack
    cnx, cny = int(mp["cloth_nx"]), int(mp["cloth_ny"])
    c_side = float(mp["cloth_side"])
    cv_np, cf_np, _ = _make_cloth_layers_np(cnx, cny, length_x=c_side, width_z=c_side, y_levels=[ground_y + 0.004])
    c_rest = torch.as_tensor(cv_np, dtype=torch.float32, device=device)
    c_faces = torch.as_tensor(cf_np, dtype=torch.long, device=device)
    c_pinned = torch.zeros(len(c_rest), dtype=torch.bool, device=device)
    c_grid = torch.arange(cnx * cny, dtype=torch.long, device=device).reshape(cnx, cny)
    # Pin only the 4 extreme corners of the cloth mat so its interior compresses & ripples under collapse
    c_pinned[c_grid[0, 0]] = True
    c_pinned[c_grid[-1, 0]] = True
    c_pinned[c_grid[0, -1]] = True
    c_pinned[c_grid[-1, -1]] = True

    phys = PhysicsConfig(
        dt=manifest.dt,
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
    cloth_model = ModelBuilder(c_rest, c_faces, pinned=c_pinned).build(cmaterial, phys)

    # Initial lateral topple impulse increasing with height
    top_vx = float(mat.get("top_push_vx", 0.45))
    max_y = max(float(abd_centers[:, 1].max()), 1e-4)
    abd_v0 = torch.zeros_like(abd_x0)
    abd_v0[:, 0] = top_vx * (abd_x0[:, 1] / max_y)
    tet_v0 = torch.zeros_like(tet_rest)
    tet_v0[:, 0] = top_vx * (tet_rest[:, 1] / max_y)
    cloth_v0 = torch.zeros_like(c_rest)

    # Couple each Tet block bottom face to ABD[k] and top face to ABD[k+1], plus ABD[0] to Cloth mat
    off_tet = abd.num_nodes
    off_cloth = off_tet + len(tet_rest)
    bv_bodies: list[int] = []
    bv_locals: list[np.ndarray] = []
    bv_verts: list[int] = []

    for k, (s0, s1) in enumerate(tet_block_slices):
        blk = tet_np[s0:s1]
        y_lo, y_hi = float(blk[:, 1].min()), float(blk[:, 1].max())
        bot_local = np.nonzero(blk[:, 1] <= y_lo + 1e-6)[0][::3]
        top_local = np.nonzero(blk[:, 1] >= y_hi - 1e-6)[0][::3]
        for loc in bot_local:
            vid = s0 + int(loc)
            bv_bodies.append(k)
            bv_locals.append(tet_np[vid] - abd_centers[k])
            bv_verts.append(off_tet + vid)
        if k + 1 < n_abd:
            for loc in top_local:
                vid = s0 + int(loc)
                bv_bodies.append(k + 1)
                bv_locals.append(tet_np[vid] - abd_centers[k + 1])
                bv_verts.append(off_tet + vid)

    # Tether bottom ABD0 to 4 central cloth mat vertices
    c_mid_i = [cnx // 3, (2 * cnx) // 3]
    c_mid_j = [cny // 3, (2 * cny) // 3]
    for ci in c_mid_i:
        for cj in c_mid_j:
            cvid = int(ci * cny + cj)
            bv_bodies.append(0)
            bv_locals.append(cv_np[cvid] - abd_centers[0])
            bv_verts.append(off_cloth + cvid)

    jk = float(mat["joint_k"])
    bv_coupling = BodyVertexCoupling(
        body_idx=torch.as_tensor(bv_bodies, dtype=torch.long, device=device),
        local_a=torch.as_tensor(np.asarray(bv_locals, dtype=np.float64), dtype=torch.float32, device=device),
        vertex_idx=torch.as_tensor(bv_verts, dtype=torch.long, device=device),
        stiffness=torch.full((len(bv_verts),), jk, dtype=torch.float32, device=device),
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
        cloth_x0=c_rest.clone(),
        cloth_v0=cloth_v0,
        cloth_ground_y=ground_y,
        cloth_ground_k=ground_k,
        body_vertex_couplings=[bv_coupling],
        stiffness_span=float(max(tet_young_blocks)) / max(float(mat["edge_ke"]), 1e-3),
        mass_ratio=max(abd_mass / max(float(cloth_model.vertex_mass.mean().item()), 1e-8), 1.0),
        combination="abd3+tet2+cloth_stack",
    )
    return CoupledSmoothProblem(manifest=manifest, system=sys_c)


# ---------------------------------------------------------------------------
# 4. frontier_cloth_wrap_cylinder (Membrane-Locked Sheet on Rotating Drum)
# ---------------------------------------------------------------------------


def _build_frontier_cloth_wrap_cylinder(
    manifest: FrontierSceneManifest,
    device: torch.device,
) -> FrontierCylinderClothIPCProblem:
    mp = manifest.mesh_params
    mat = manifest.material_params
    nx, ny = int(mp["nx"]), int(mp["ny"])
    length = float(mp["length"])
    width = float(mp["width"])
    r_drum = float(mp["drum_radius"])
    drum_hz = float(mp["drum_half_z"])
    drum_nt = int(mp.get("drum_n_theta", 20))
    drum_na = int(mp.get("drum_n_axial", 4))
    d_hat = float(mat["d_hat"])

    # Horizontal cloth ribbon starting right above top dead center (x=0, y = R_drum + 2.5*d_hat)
    y_sheet = r_drum + 2.5 * d_hat
    v_np, f_np, _ = _make_cloth_layers_np(nx, ny, length_x=length, width_z=width, y_levels=[y_sheet])
    # Shift x so leading edge (i == 0) starts at x = 0.0 and tail extends to +length
    v_np[:, 0] -= float(v_np[:, 0].min())

    rest = torch.as_tensor(v_np, dtype=torch.float32, device=device)
    faces = torch.as_tensor(f_np, dtype=torch.long, device=device)

    ids = torch.arange(nx * ny, dtype=torch.long, device=device).reshape(nx, ny)
    pinned = torch.zeros(nx * ny, dtype=torch.bool, device=device)
    pinned[ids[0, :]] = True  # Leading edge clamped to rotating drum rim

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
        contact_model="ipc",
        barrier_eps=float(mat.get("barrier_eps", 1e-3)),
    )
    sol_cfg = SolverConfig(
        cuda_graph=False,
        dat=True,
        query_radius=float(mat.get("query_radius", 0.022)),
        dat_gamma=float(mat.get("dat_gamma", 0.85)),
    )
    model = ModelBuilder(rest, faces, pinned=pinned).build(cloth_mat, phys, filter_rings=sol_cfg.filter_rings)

    drum_v_np, drum_f_np = _make_watertight_cylinder_np(
        r_drum, 2.0 * drum_hz, axis=2, center=(0.0, 0.0, 0.0), n_theta=drum_nt, n_axial=drum_na
    )
    drum_v0 = torch.as_tensor(drum_v_np, dtype=torch.float32, device=device)
    drum_faces = torch.as_tensor(drum_f_np, dtype=torch.long, device=device)

    pin_rest = rest[pinned].clone()
    total_rad = float(mat["drum_total_rad"])
    t_total = manifest.num_frames * manifest.dt

    def _rot_z(pts: torch.Tensor, angle: float) -> torch.Tensor:
        c = math.cos(angle)
        s = math.sin(angle)
        out = pts.clone()
        out[:, 0] = c * pts[:, 0] - s * pts[:, 1]
        out[:, 1] = s * pts[:, 0] + c * pts[:, 1]
        return out

    def body_at(t: float) -> torch.Tensor:
        ang = total_rad * _smoothstep(t / max(t_total, 1e-6))
        return _rot_z(drum_v0, ang)

    def pins_at(t: float) -> torch.Tensor:
        ang = total_rad * _smoothstep(t / max(t_total, 1e-6))
        return _rot_z(pin_rest, ang)

    inscribed_r = r_drum * math.cos(math.pi / float(drum_nt))
    return FrontierCylinderClothIPCProblem(
        cyl_axis=2,
        cyl_radius=r_drum,
        cyl_inscribed_radius=inscribed_r,
        cyl_half_length=drum_hz,
        manifest=manifest,
        model=model,
        solver_config=sol_cfg,
        body_faces=drum_faces,
        body_at=body_at,
        pins_at=pins_at,
        rigid_component_slices=[slice(0, len(drum_v0))],
        moving_body=True,
    )


# ---------------------------------------------------------------------------
# 5. frontier_recovery_perturbed_init (Large dt=1/20s + Impulse + Perturbed Strain)
# ---------------------------------------------------------------------------


def _build_4way_coupled_base(
    manifest: FrontierSceneManifest,
    device: torch.device,
    *,
    band_density: list[float] | None = None,
    perturb_amp: float = 0.0,
    twist_rad: float = 0.0,
    impulse_speed: float = 0.9,
    combination: str = "4way_frontier",
) -> CoupledSmoothProblem:
    mp = manifest.mesh_params
    mat = manifest.material_params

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

    # Heterogeneous Tet beam suspended beneath ABD
    nx_t, ny_t, nz_t = [int(c) for c in mp["tet_cells"]]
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
    if band_density is not None:
        bd = np.asarray(band_density, dtype=np.float64)
        bd_idx = np.clip(np.floor(((cx - x_min) / span_x) * len(bd)).astype(np.int64), 0, len(bd) - 1)
        dens_per_tet = torch.as_tensor(bd[bd_idx], dtype=torch.float32, device=device)
    else:
        dens_per_tet = torch.full((len(tets),), float(mat["tet_density"]), dtype=torch.float32, device=device)

    nu = float(mat["tet_nu"])
    mu = torch.as_tensor(young_per_tet / (2.0 * (1.0 + nu)), dtype=torch.float32, device=device)
    lam = torch.as_tensor(young_per_tet * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)), dtype=torch.float32, device=device) + mu
    tet = HeterogeneousTetSystem(
        rest=tet_rest,
        tets=tets,
        tet_mu=mu,
        tet_lam=lam,
        tet_density=dens_per_tet,
        pinned=torch.zeros(len(tet_rest), dtype=torch.bool, device=device),
        dt=manifest.dt,
        gravity=float(mat["gravity"]),
    )

    # Cloth banner attached to +x face of ABD
    cnx, cny = int(mp["cloth_nx"]), int(mp["cloth_ny"])
    clx, cwz = float(mp["cloth_lx"]), float(mp["cloth_wz"])
    cv_np, cf_np, _ = _make_cloth_layers_np(cnx, cny, length_x=clx, width_z=cwz, y_levels=[0.0])
    cv_np[:, 0] += 0.5 * ext[0] + 0.5 * clx + 0.004
    cv_np[:, 1] += -rod_len - 0.5 * ext[1]
    c_rest = torch.as_tensor(cv_np, dtype=torch.float32, device=device)
    c_faces = torch.as_tensor(cf_np, dtype=torch.long, device=device)
    phys = PhysicsConfig(
        dt=manifest.dt,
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

    # Suspension Rod from ceiling origin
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

    # Optional non-zero geometric strain + rotation perturbation (for recovery test)
    tet_x0 = tet_rest.clone()
    cloth_x0 = c_rest.clone()
    rod_x0 = rod_rest.clone()
    if perturb_amp > 0.0 or abs(twist_rad) > 0.0:
        if abs(twist_rad) > 0.0:
            c_th, s_th = math.cos(twist_rad), math.sin(twist_rad)
            rot = torch.tensor(
                [[c_th, -s_th, 0.0], [s_th, c_th, 0.0], [0.0, 0.0, 1.0]],
                dtype=torch.float32,
                device=device,
            )
            p_c = abd_x0[0:1]
            abd_x0 = p_c + (abd_x0 - p_c) @ rot.T
        if perturb_amp > 0.0:
            # Deterministic smooth non-inverting strain wave
            tet_x0[:, 0] = tet_x0[:, 0] + perturb_amp * torch.sin(8.0 * tet_x0[:, 1])
            tet_x0[:, 2] = tet_x0[:, 2] + 0.5 * perturb_amp * torch.cos(10.0 * tet_x0[:, 0])
            cloth_x0[:, 1] = cloth_x0[:, 1] + perturb_amp * torch.sin(12.0 * cloth_x0[:, 0])
            cloth_x0[:, 2] = cloth_x0[:, 2] + 0.5 * perturb_amp * torch.sin(10.0 * cloth_x0[:, 0])
            u_r = torch.linspace(0.0, 1.0, n_rod, device=device)
            rod_x0[:, 0] = rod_x0[:, 0] + perturb_amp * torch.sin(math.pi * u_r)
            rod_x0[r_pinned] = rod_rest[r_pinned]

    scale_v = float(impulse_speed) / max(rod_len, 1e-6)
    abd_v0 = torch.zeros_like(abd_x0)
    abd_v0[:, 0] = (-abd_x0[:, 1]) * scale_v
    abd_v0[:, 2] = 0.25 * (-abd_x0[:, 1]) * scale_v
    tet_v0 = torch.zeros_like(tet_x0)
    tet_v0[:, 0] = (-tet_x0[:, 1]) * scale_v
    cloth_v0 = torch.zeros_like(cloth_x0)
    cloth_v0[:, 0] = (-cloth_x0[:, 1]) * scale_v
    rod_v0 = torch.zeros_like(rod_x0)
    rod_v0[:, 0] = (-rod_x0[:, 1]) * scale_v
    rod_v0[r_pinned] = 0.0

    off_tet = 4
    off_cloth = off_tet + len(tet_rest)
    off_rod = off_cloth + len(c_rest)

    center_np = abd_center[0].cpu().numpy()
    tet_top_ids = torch.as_tensor(tet_np[:, 1] >= tet_np[:, 1].max() - 1e-6, device=device).nonzero().flatten()
    cloth_left_ids = torch.as_tensor(cv_np[:, 0] <= cv_np[:, 0].min() + 1e-6, device=device).nonzero().flatten()
    rod_tip_id = torch.tensor([n_rod - 1], dtype=torch.long, device=device)

    v_ids = torch.cat((off_tet + tet_top_ids, off_cloth + cloth_left_ids, off_rod + rod_tip_id), dim=0)
    world_pts = torch.cat((tet_rest[tet_top_ids], c_rest[cloth_left_ids], rod_rest[rod_tip_id]), dim=0)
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

    m_min = max(float(cloth_model.vertex_mass.min().item()), 1e-12)
    sys_c = CoupledSystem(
        name=manifest.scene_id,
        dt=manifest.dt,
        device=device,
        abd=abd,
        abd_x0=abd_x0,
        abd_v0=abd_v0,
        tet=tet,
        tet_x0=tet_x0,
        tet_v0=tet_v0,
        cloth_model=cloth_model,
        cloth_x0=cloth_x0,
        cloth_v0=cloth_v0,
        rod=rod,
        rod_x0=rod_x0,
        rod_v0=rod_v0,
        body_vertex_couplings=[bv_coupling],
        vertex_spring_couplings=[vs_coupling],
        stiffness_span=float(band_young.max() / band_young.min()),
        mass_ratio=max(abd_mass / m_min, 1.0),
        combination=combination,
    )
    return CoupledSmoothProblem(manifest=manifest, system=sys_c)


def _build_frontier_recovery_perturbed_init(
    manifest: FrontierSceneManifest,
    device: torch.device,
) -> CoupledSmoothProblem:
    mat = manifest.material_params
    return _build_4way_coupled_base(
        manifest,
        device,
        perturb_amp=float(mat.get("geom_perturb_amp", 0.008)),
        twist_rad=float(mat.get("twist_perturb_rad", 0.22)),
        impulse_speed=float(mat.get("impulse_speed", 2.8)),
        combination="4way_dt20_perturbed_recovery",
    )


# ---------------------------------------------------------------------------
# 6. frontier_hetero_extreme_mass_1e6 (1e6:1 Mass x 1e6:1 Stiffness Compound Ill-Conditioning)
# ---------------------------------------------------------------------------


def _build_frontier_hetero_extreme_mass_1e6(
    manifest: FrontierSceneManifest,
    device: torch.device,
) -> CoupledSmoothProblem:
    mat = manifest.material_params
    return _build_4way_coupled_base(
        manifest,
        device,
        band_density=[float(v) for v in mat["band_density"]],
        impulse_speed=float(mat.get("init_swing_vx", 0.9)),
        combination="4way_mass1e6_stiff1e6",
    )


WAVE3_BUILDERS: dict[str, Callable[[FrontierSceneManifest, torch.device], BenchProblem]] = {
    "frontier_cable_knot_tighten": _build_frontier_cable_knot_tighten,
    "frontier_garment_arm_dress": _build_frontier_garment_arm_dress,
    "frontier_multibody_stack_collapse": _build_frontier_multibody_stack_collapse,
    "frontier_cloth_wrap_cylinder": _build_frontier_cloth_wrap_cylinder,
    "frontier_recovery_perturbed_init": _build_frontier_recovery_perturbed_init,
    "frontier_hetero_extreme_mass_1e6": _build_frontier_hetero_extreme_mass_1e6,
}


def build_wave3_scene(
    scene_id: str,
    *,
    device: torch.device | str = "cuda",
) -> BenchProblem:
    """Build one of the 6 Frontier Wave-3 new physics / robotic manipulation scenes."""
    if scene_id not in WAVE3_BUILDERS:
        raise KeyError(f"Unknown Wave-3 scene {scene_id!r}. Valid IDs: {WAVE3_SCENE_IDS}")
    manifest = get_frontier_manifest(scene_id)
    return WAVE3_BUILDERS[scene_id](manifest, torch.device(device))
