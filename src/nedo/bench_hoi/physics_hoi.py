"""First-principles unified rigid-deformable HOI physics for `src/nedo/bench_hoi/`.

Implements the core mathematical building blocks specified in `docs/NEDO_HOI_SPEC.md`:
  1. Voronoi area-weighted surface sampling on ABD boxes.
  2. Exact differentiable two-way C^2 IPC normal barrier + lagged Coulomb stick-slip
     friction between dynamic ABD bodies, deformable Neo-Hookean Tet pads, and static
     environment geometry (table planes & chamfered OBB walls).
  3. Exact tangential friction SPD 3x3 Hessian blocks (`PROB-003` formulation) scattered
     via exact ABD barycentric adjoint weights.
  4. ABD Prismatic/Wrist joints with unilateral C^2 barrier limits and smooth Huber
     force/torque-saturated compliant PD servos (`PROB-004`).
  5. Anti-locking rigid-consistent DAT projection (`PROB-001`) with normal-projected
     tangential/rotational fallback to prevent narrow-slot Zeno lockup.
  6. Unified `HOIBenchProblem(BenchProblem)` compatible with all existing NeDO solvers
     (`DampedNewtonCCDSolver`, `BlockJacobiPCGSolver`, `LearnedNeDOSolver`).
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import torch

from ..bench_v2.penetration import PenetrationReport
from ..bench_v2.problem import (
    BenchProblem,
    FrameControl,
    ProjectionOutcome,
    StepContext,
    _friction_work_f64,
    _ipc_potential_f64,
)

HOI_STRESS_AXES: tuple[str, ...] = (
    "conditioning",
    "spectral_radius",
    "nonlinearity",
    "contact_codim",
    "dat_stress",
    "friction_viscosity",
    "temporal_regime",
    "two_way_rigid_deform",
    "articulated_compliance",
    "grasp_force_closure",
)


@dataclass(frozen=True)
class HOISceneManifest:
    """Bit-exact deterministic specification for a NeDO-HOI scene (duck-compatible with SceneManifest)."""

    scene_id: str
    tier: int
    group: str
    title: str
    stress_axes: tuple[str, ...]
    families: tuple[str, ...]
    seed: int
    dt: float
    num_frames: int
    energy_contract: str
    dat_enabled: bool
    material_params: dict[str, Any]
    snapshot_frames: tuple[int, ...]
    implemented: bool = True

    def __post_init__(self) -> None:
        for axis in self.stress_axes:
            if axis not in HOI_STRESS_AXES:
                raise ValueError(f"Unknown HOI stress axis {axis!r} for {self.scene_id}")
        if self.dt <= 0.0 or self.num_frames < 1:
            raise ValueError(f"Invalid dt/num_frames for {self.scene_id}")
from ..energy.tet_hessian import HeterogeneousTetSystem, _snh_energy_grad_f64, tet_deformation_det
from ..physics.abd import ABDSystem, BallJoint, RevoluteJoint, abd_graph_edges, affine_matrices
from ..physics.abd.math import (
    body_nodes,
    node_weights,
    outer_sym6,
    pack_sym3x3,
    spd_project_sym3x3,
    unpack_sym3x3,
)
from ..physics.coupled import _tet_energy_f64

# ---------------------------------------------------------------------------
# 1. Surface Sampling with Exact Voronoi Area Weights (ADR-002)
# ---------------------------------------------------------------------------


def box_surface_samples_with_area(
    extents: tuple[float, float, float] | torch.Tensor,
    *,
    subdiv: int = 2,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate deduplicated box surface sample points `(M, 3)` and normalized Voronoi area weights `(M,)`.

    Each of the 6 box faces is subdivided into `subdiv x subdiv` quads; each quad distributes
    1/4 of its exact physical surface area to its 4 corners. Returned `area_weights` are
    normalized so `area_weights.mean() == 1.0`, eliminating corner/edge density bias while
    preserving physical stiffness scaling.
    """
    if isinstance(extents, torch.Tensor):
        lx, ly, lz = (float(extents[0].item()), float(extents[1].item()), float(extents[2].item()))
    else:
        lx, ly, lz = float(extents[0]), float(extents[1]), float(extents[2])
    hx, hy, hz = 0.5 * lx, 0.5 * ly, 0.5 * lz
    n = max(1, int(subdiv))

    # Quantized grid key -> [x, y, z, area]
    pts: dict[tuple[int, int, int], list[float]] = {}
    grid = np.linspace(-1.0, 1.0, n + 1)

    def _add_face(axis: int, sign: int, u_span: float, v_span: float) -> None:
        cell_area = (u_span / n) * (v_span / n)
        for iu in range(n):
            for iv in range(n):
                for du in (0, 1):
                    for dv in (0, 1):
                        gu = grid[iu + du]
                        gv = grid[iv + dv]
                        if axis == 0:
                            key = (sign * n, int(round(gu * n)), int(round(gv * n)))
                            xyz = (sign * hx, gu * hy, gv * hz)
                        elif axis == 1:
                            key = (int(round(gu * n)), sign * n, int(round(gv * n)))
                            xyz = (gu * hx, sign * hy, gv * hz)
                        else:
                            key = (int(round(gu * n)), int(round(gv * n)), sign * n)
                            xyz = (gu * hx, gv * hy, sign * hz)
                        if key not in pts:
                            pts[key] = [xyz[0], xyz[1], xyz[2], 0.0]
                        pts[key][3] += 0.25 * cell_area

    _add_face(0, -1, ly, lz)
    _add_face(0, +1, ly, lz)
    _add_face(1, -1, lx, lz)
    _add_face(1, +1, lx, lz)
    _add_face(2, -1, lx, ly)
    _add_face(2, +1, lx, ly)

    rows = [pts[k] for k in sorted(pts.keys())]
    arr = np.asarray(rows, dtype=np.float64)
    coords = torch.as_tensor(arr[:, :3], dtype=dtype, device=device)
    areas = torch.as_tensor(arr[:, 3], dtype=dtype, device=device)
    weights = areas / areas.mean().clamp_min(1e-18)
    return coords, weights


# ---------------------------------------------------------------------------
# 2. Differentiable OBB Signed Distance & Exact Tangential Friction SPD Hessian
# ---------------------------------------------------------------------------


def obb_signed_distance_f64(
    points: torch.Tensor,
    center: torch.Tensor,
    affine_a: torch.Tensor,
    half_extents: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact differentiable signed distance from world `points (M, 3)` to an ABD OBB.

    Returns:
      - `sd (M,)`: smooth exterior Euclidean distance (>0) / interior signed distance (<0)
      - `n_world (M, 3)`: outward unit normal in world coordinates
      - `p_loc (M, 3)`: query points in OBB local frame (`A^{-1}(p - c)`)
      - `p_cp_loc (M, 3)`: closest surface point in OBB local frame
    """
    diff = points - center.unsqueeze(0)  # (M, 3)
    # Solve A @ p_loc^T = diff^T -> p_loc = (A^{-1} diff^T)^T (exact for all invertible A)
    p_loc = torch.linalg.solve(affine_a, diff.transpose(0, 1)).transpose(0, 1)
    h = half_extents.unsqueeze(0)
    abs_p = p_loc.abs()
    q_vec = abs_p - h
    q_pos = q_vec.clamp_min(0.0)
    out_d2 = (q_pos * q_pos).sum(dim=-1)
    outside = out_d2 > 1e-22
    # Smooth C^2 regularization eps=1e-10 preserves exact gradients near faces/edges
    eps_reg = 1e-10
    d_ext = torch.sqrt(out_d2 + eps_reg * eps_reg) - eps_reg
    d_int = q_vec.max(dim=-1).values.clamp_max(0.0)
    sd = torch.where(outside, d_ext, d_int)

    p_cp_loc = p_loc.clamp(-h, h)

    sign_p = torch.where(p_loc >= 0.0, torch.ones_like(p_loc), -torch.ones_like(p_loc))
    n_out_loc = sign_p * q_pos / torch.sqrt(out_d2.clamp_min(1e-24)).unsqueeze(-1)
    max_axis = q_vec.argmax(dim=-1)
    n_in_loc = torch.zeros_like(p_loc)
    n_in_loc.scatter_(-1, max_axis.unsqueeze(-1), 1.0)
    n_in_loc = n_in_loc * sign_p
    n_loc = torch.where(outside.unsqueeze(-1), n_out_loc, n_in_loc)

    # Normal transforms covariantly as A^{-T} n_loc
    n_cov = torch.linalg.solve(affine_a.transpose(0, 1), n_loc.transpose(0, 1)).transpose(0, 1)
    n_world = n_cov / n_cov.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return sd, n_world, p_loc, p_cp_loc


def ipc_normal_stiffness_f64(
    distance: torch.Tensor, radius: float, stiffness: float, barrier_eps: float
) -> torch.Tensor:
    """Exact second derivative d^2 V_ipc / d d^2 >= 0 for active contacts (`distance < radius`)."""
    if stiffness <= 0.0 or radius <= 0.0:
        return torch.zeros_like(distance)
    d_min = barrier_eps * radius
    coeff = stiffness / 3.0
    active = distance < radius
    d_eff = distance.clamp_min(d_min)
    pen = (radius - d_eff).clamp_min(0.0)
    neg_log = -torch.log((d_eff / radius).clamp_min(1e-12))
    k_eff = coeff * (2.0 * neg_log + 4.0 * pen / d_eff + (pen * pen) / (d_eff * d_eff))
    return torch.where(active, k_eff, torch.zeros_like(distance))


def friction_tangent_hessian6_spd_f64(
    normal: torch.Tensor,
    slip: torch.Tensor,
    fload: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    """Exact SPD-projected 3x3 tangential friction Hessian block (packed as `(M, 6)`).

    Matches the C^2 smoothed Coulomb friction potential `_friction_work_f64`:
      - In stick (`td < eps`):
          * along slip direction t_hat: k_par = (2 * fload / eps) * max(1 - td / eps, 0)
          * orthogonal in tangent plane: k_orth = (fload / eps) * (2 - td / eps)
          * at td == 0: isotropic tangent stiffness (2 * fload / eps) * (I - n n^T)
      - In slip (`td >= eps`):
          * along slip direction t_hat: k_par = 0
          * orthogonal in tangent plane: k_orth = fload / td
    Strictly PSD/SPD in the tangent plane `P_t = I - n n^T`, with zero normal leakage.
    """
    if epsilon <= 0.0:
        return normal.new_zeros((normal.shape[0], 6))
    tan = slip - (slip * normal).sum(dim=-1, keepdim=True) * normal
    td2 = (tan * tan).sum(dim=-1)
    t_pos = td2 > 1e-24
    td = torch.sqrt(torch.where(t_pos, td2, torch.ones_like(td2)))
    td_eff = torch.where(t_pos, td, torch.zeros_like(td))
    t_hat = torch.where(t_pos.unsqueeze(-1), tan / td.clamp_min(1e-12).unsqueeze(-1), torch.zeros_like(tan))

    in_stick = td_eff < epsilon
    ratio = (td_eff / epsilon).clamp(0.0, 1.0)
    k_orth = torch.where(in_stick, (fload / epsilon) * (2.0 - ratio), fload / td.clamp_min(epsilon))
    k_par = torch.where(in_stick, (2.0 * fload / epsilon) * (1.0 - ratio).clamp_min(0.0), torch.zeros_like(fload))
    # When td == 0, t_hat = 0 so `k_orth * (I - n n^T)` gives exact `(2*fload/eps)*(I - n n^T)`.
    # When td > 0, `k_orth * (I - n n^T) + (k_par - k_orth) * (t_hat t_hat^T)` gives exact SPD eigenvalues.
    h_iso_tan = outer_sym6(normal, -k_orth, k_orth)
    delta_k = torch.where(t_pos, k_par - k_orth, torch.zeros_like(k_par))
    h_aniso = outer_sym6(t_hat, delta_k, 0.0)
    return h_iso_tan + h_aniso


# ---------------------------------------------------------------------------
# 3. Compliant Huber PD Servos & Unilateral C^2 Joint Limits (PROB-004)
# ---------------------------------------------------------------------------


def _huber_scalar_f64(err: torch.Tensor, kp: float, f_max: float) -> torch.Tensor:
    """Smooth C^inf convex compliant potential with force saturating at `+- f_max`."""
    if kp <= 0.0 or f_max <= 0.0:
        return err.new_zeros(())
    delta = f_max / kp
    return f_max * delta * (torch.sqrt(1.0 + (err / delta).square()) - 1.0)


def _huber_vec_f64(err_vec: torch.Tensor, kp: float, f_max: float) -> torch.Tensor:
    """Smooth C^inf convex 3D compliant potential with force norm saturating at `f_max`."""
    if kp <= 0.0 or f_max <= 0.0:
        return err_vec.new_zeros(())
    delta = f_max / kp
    return f_max * delta * (torch.sqrt(1.0 + (err_vec * err_vec).sum(dim=-1) / (delta * delta)) - 1.0)


@dataclass
class PrismaticLimitServo:
    """World-rail Prismatic joint on an ABD body with C^2 unilateral limits & Huber PD servo."""

    body_id: int
    local_anchor: tuple[float, float, float]
    world_origin: tuple[float, float, float]
    axis: tuple[float, float, float]
    ref_rot: tuple[tuple[float, float, float], ...]
    k_trans: float
    k_rot: float
    s_min: float
    s_max: float
    limit_margin: float
    k_limit: float
    kp: float
    kd: float
    f_max: float
    target_idx: int

    def _basis(self, ref: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        u = torch.tensor(self.axis, dtype=ref.dtype, device=ref.device)
        u = u / u.norm().clamp_min(1e-12)
        helper = torch.tensor([0.0, 1.0, 0.0], dtype=ref.dtype, device=ref.device)
        if abs(float((u * helper).sum().item())) > 0.9:
            helper = torch.tensor([1.0, 0.0, 0.0], dtype=ref.dtype, device=ref.device)
        v1 = torch.linalg.cross(u, helper)
        v1 = v1 / v1.norm().clamp_min(1e-12)
        v2 = torch.linalg.cross(u, v1)
        p0 = torch.tensor(self.world_origin, dtype=ref.dtype, device=ref.device)
        r_ref = torch.tensor(self.ref_rot, dtype=ref.dtype, device=ref.device)
        return u, v1, v2, p0, r_ref

    def anchor_and_stroke(self, q: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        nodes = body_nodes(q)
        loc = torch.tensor([self.local_anchor], dtype=q.dtype, device=q.device)
        w = node_weights(loc, lengths[self.body_id : self.body_id + 1])[0]  # (4,)
        x_a = (w[:, None] * nodes[self.body_id]).sum(dim=0)
        u, v1, v2, p0, _ = self._basis(q)
        d = x_a - p0
        s = (d * u).sum()
        trans = torch.stack(((d * v1).sum(), (d * v2).sum()))
        return s, trans, x_a

    def energy_f64(
        self,
        q64: torch.Tensor,
        c64: torch.Tensor,
        lengths64: torch.Tensor,
        targets: torch.Tensor,
        dt: float,
    ) -> torch.Tensor:
        s, trans, _ = self.anchor_and_stroke(q64, lengths64)
        s_prev, _, _ = self.anchor_and_stroke(c64.detach(), lengths64)
        _, _, _, _, r_ref = self._basis(q64)
        a_mat = affine_matrices(q64, lengths64, _validate=False)[self.body_id]

        e_trans = 0.5 * self.k_trans * (trans * trans).sum()
        e_rot = 0.5 * self.k_rot * (a_mat - r_ref).square().sum()

        # Unilateral C^2 log-barrier limits on s in [s_min, s_max]
        e_lim_lo, _ = _ipc_potential_f64((s - self.s_min).unsqueeze(0), self.limit_margin, self.k_limit, 1e-2)
        e_lim_hi, _ = _ipc_potential_f64((self.s_max - s).unsqueeze(0), self.limit_margin, self.k_limit, 1e-2)

        s_tgt = targets[self.target_idx]
        e_pd = _huber_scalar_f64(s - s_tgt, self.kp, self.f_max)
        e_damp = (0.5 * self.kd / dt) * (s - s_prev).square()
        return e_trans + e_rot + e_lim_lo.sum() + e_lim_hi.sum() + e_pd + e_damp

    def diagnostics(self, q64: torch.Tensor, lengths64: torch.Tensor, targets: torch.Tensor) -> dict[str, float]:
        s, trans, _ = self.anchor_and_stroke(q64, lengths64)
        s_val = float(s.item())
        drift_mm = float(trans.norm().item()) * 1000.0
        lim_viol_mm = max(0.0, self.s_min - s_val, s_val - self.s_max) * 1000.0
        err = s_val - float(targets[self.target_idx].item())
        delta = self.f_max / max(self.kp, 1e-12)
        force = -self.kp * err / math.sqrt(1.0 + (err / delta) ** 2)
        return {
            "stroke_m": s_val,
            "trans_drift_mm": drift_mm,
            "limit_viol_mm": lim_viol_mm,
            "servo_force_n": force,
        }


@dataclass
class CompliantWristServo:
    """6-DOF compliant PD impedance wrist on an ABD body with force/torque saturation & tilt limit."""

    body_id: int
    kp_pos: float
    kd_pos: float
    f_max: float
    kp_rot: float
    kd_rot: float
    tau_max: float
    target_slice: int  # reads 12 floats from targets[target_slice : target_slice + 12]: [cx,cy,cz, R(9)]
    tilt_limit_deg: float | None = None
    tilt_local_axis: tuple[float, float, float] = (0.0, 1.0, 0.0)
    tilt_world_axis: tuple[float, float, float] = (0.0, 1.0, 0.0)
    tilt_margin_deg: float = 3.0
    k_tilt_limit: float = 500.0

    def energy_f64(
        self,
        q64: torch.Tensor,
        c64: torch.Tensor,
        lengths64: torch.Tensor,
        targets: torch.Tensor,
        dt: float,
    ) -> torch.Tensor:
        nodes = body_nodes(q64)
        nodes_prev = body_nodes(c64.detach())
        c_cur = nodes[self.body_id, 0]
        c_prv = nodes_prev[self.body_id, 0]
        a_cur = affine_matrices(q64, lengths64, _validate=False)[self.body_id]
        a_prv = affine_matrices(c64.detach(), lengths64, _validate=False)[self.body_id]

        t_vec = targets[self.target_slice : self.target_slice + 12]
        c_tgt = t_vec[:3]
        r_tgt = t_vec[3:12].reshape(3, 3)

        e_pos = _huber_vec_f64(c_cur - c_tgt, self.kp_pos, self.f_max)
        e_pos_d = (0.5 * self.kd_pos / dt) * (c_cur - c_prv).square().sum()

        # Smooth Huber rotational impedance: ||A - R_tgt||_F^2 ~= 2 * theta^2
        rho2 = (a_cur - r_tgt).square().sum()
        if self.kp_rot > 0.0 and self.tau_max > 0.0:
            delta_r = math.sqrt(2.0) * self.tau_max / self.kp_rot
            e_rot = self.tau_max * (delta_r / math.sqrt(2.0)) * (torch.sqrt(1.0 + rho2 / (delta_r * delta_r)) - 1.0)
        else:
            e_rot = q64.new_zeros(())
        e_rot_d = (0.25 * self.kd_rot / dt) * (a_cur - a_prv).square().sum()

        e_lim = q64.new_zeros(())
        if self.tilt_limit_deg is not None and self.k_tilt_limit > 0.0:
            u_loc = torch.tensor(self.tilt_local_axis, dtype=q64.dtype, device=q64.device)
            u_wref = torch.tensor(self.tilt_world_axis, dtype=q64.dtype, device=q64.device)
            u_cur = a_cur @ u_loc
            u_cur = u_cur / u_cur.norm().clamp_min(1e-12)
            cos_th = (u_cur * u_wref).sum()
            cos_lim = math.cos(math.radians(self.tilt_limit_deg))
            margin_cos = max(1e-3, math.cos(math.radians(max(0.0, self.tilt_limit_deg - self.tilt_margin_deg))) - cos_lim)
            e_l, _ = _ipc_potential_f64((cos_th - cos_lim).unsqueeze(0), margin_cos, self.k_tilt_limit, 1e-2)
            e_lim = e_l.sum()

        return e_pos + e_pos_d + e_rot + e_rot_d + e_lim

    def diagnostics(self, q64: torch.Tensor, lengths64: torch.Tensor) -> dict[str, float]:
        a_cur = affine_matrices(q64, lengths64, _validate=False)[self.body_id]
        u_loc = torch.tensor(self.tilt_local_axis, dtype=q64.dtype, device=q64.device)
        u_wref = torch.tensor(self.tilt_world_axis, dtype=q64.dtype, device=q64.device)
        u_cur = a_cur @ u_loc
        u_cur = u_cur / u_cur.norm().clamp_min(1e-12)
        cos_th = float((u_cur * u_wref).sum().clamp(-1.0, 1.0).item())
        tilt_deg = math.degrees(math.acos(cos_th))
        viol_deg = 0.0 if self.tilt_limit_deg is None else max(0.0, tilt_deg - self.tilt_limit_deg)
        return {"tilt_deg": tilt_deg, "limit_viol_deg": viol_deg}


# ---------------------------------------------------------------------------
# 4. Contact Specifications & Unified HOIBenchProblem
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BodyPairContact:
    body_a: int
    body_b: int
    friction: float


@dataclass(frozen=True)
class TetBodyContact:
    tet_vids: tuple[int, ...]
    tet_weights: tuple[float, ...]
    body_id: int
    friction: float


@dataclass(frozen=True)
class StaticOBBWall:
    center: tuple[float, float, float]
    rot: tuple[tuple[float, ...], ...]
    half_extents: tuple[float, float, float]
    friction: float


@dataclass
class HOIContactTelemetry:
    """Per-frame HOI physical telemetry (forces, friction cone, balance, clearances)."""

    min_clearance_m: float
    penetrations: int
    max_friction_cone_ratio: float
    min_friction_dissipation: float
    net_contact_force_obj: np.ndarray
    net_contact_torque_obj: np.ndarray
    dalembert_force_res: float
    dalembert_torque_res: float
    abd_ortho_err_max: float
    abd_det_min: float
    joint_drift_max_mm: float
    joint_limit_viol_max_deg: float
    joint_limit_viol_max_mm: float
    inverted_tets: int


class HOIBenchProblem(BenchProblem):
    """Unified rigid-deformable HOI problem obeying the exact `BenchProblem` contract.

    State vector layout: `x = [q_abd (4*B, 3); x_tet (N_tet, 3)]`.
    All contacts (ABD<->ABD, Tet<->ABD, ABD/Tet<->Table, ABD/Tet<->StaticOBB) are formulated
    as a single differentiable scalar energy in float64 so Newton's Third Law (equal and
    opposite forces AND torques) holds algebraically to machine precision.
    """

    def __init__(
        self,
        *,
        manifest: HOISceneManifest,
        abd: ABDSystem,
        tet: HeterogeneousTetSystem | None = None,
        body_samples_local: list[torch.Tensor],
        body_samples_weights: list[torch.Tensor],
        body_pair_contacts: tuple[BodyPairContact, ...] = (),
        tet_body_contacts: tuple[TetBodyContact, ...] = (),
        static_walls: tuple[StaticOBBWall, ...] = (),
        table_y: float | None = 0.0,
        table_friction: float = 0.35,
        table_body_ids: tuple[int, ...] = (),
        prismatic_servos: tuple[PrismaticLimitServo, ...] = (),
        wrist_servos: tuple[CompliantWristServo, ...] = (),
        servo_target_fn: Callable[[float], torch.Tensor],
        initial_q_abd: torch.Tensor,
        initial_v_abd: torch.Tensor | None = None,
        pinned_abd: torch.Tensor | None = None,
        object_body_id: int = 0,
        object_char_size_m: float = 0.06,
        d_hat: float = 0.004,
        contact_k: float = 2.0e4,
        barrier_eps: float = 0.05,
        friction_eps: float = 0.003,
        dat_gamma: float = 0.85,
        extra_metadata: dict[str, Any] | None = None,
    ) -> None:
        device = initial_q_abd.device
        self.abd = abd.to(torch.float64, device=device)
        self.tet = tet
        self.n_abd = int(abd.num_nodes)
        self.n_tet = int(len(tet.rest)) if tet is not None else 0
        self.n_bodies = int(abd.num_bodies)
        self.object_body_id = int(object_body_id)
        self.object_char_size_m = float(object_char_size_m)
        self.extra_metadata = dict(extra_metadata or {})

        q0 = initial_q_abd.to(device=device, dtype=torch.float32)
        v0_abd = torch.zeros_like(q0) if initial_v_abd is None else initial_v_abd.to(device=device, dtype=torch.float32)
        pin_abd = (
            self.abd.pinned.to(device=device, dtype=torch.bool)
            if pinned_abd is None
            else pinned_abd.to(device=device, dtype=torch.bool)
        )

        if tet is not None:
            x0 = torch.cat((q0, tet.rest.to(device=device, dtype=torch.float32)), dim=0)
            v0 = torch.cat((v0_abd, torch.zeros_like(tet.rest, device=device, dtype=torch.float32)), dim=0)
            pinned = torch.cat((pin_abd, tet.pinned.to(device=device, dtype=torch.bool)), dim=0)
        else:
            x0 = q0
            v0 = v0_abd
            pinned = pin_abd

        # Inertia diagonal for SA-AMG / LearnedNeDOSolver feature normalization
        abd_m_diag = torch.diagonal(self.abd.mass_matrix, dim1=-2, dim2=-1).reshape(-1).to(torch.float32)
        abd_inert = abd_m_diag / (float(manifest.dt) ** 2)
        if tet is not None:
            tet_inert = (tet.vertex_mass / (float(manifest.dt) ** 2)).to(device=device, dtype=torch.float32)
            inertia_diag = torch.cat((abd_inert, tet_inert), dim=0)
        else:
            inertia_diag = abd_inert

        # Build unified structural coupling graph: ABD K4 + bilateral joints + Tet edges + ABD-Tet bindings.
        # Dynamic unilateral contacts (body_pair_contacts, tet_body_contacts) are strictly excluded from static
        # adjacency (matching CoupledSystem) so SA-AMG clique detection preserves every ABD 4-clique cleanly
        # without fabricating fake BallJoints; live contact coupling is supplied via DynamicContactPack.
        edge_parts: list[torch.Tensor] = [abd_graph_edges(self.n_bodies, self.abd.joints, device=device)]
        if tet is not None:
            tets = tet.tets.to(device=device, dtype=torch.int64)
            tet_e = torch.cat([tets[:, [i, j]] for i in range(4) for j in range(i + 1, 4)], dim=0) + self.n_abd
            edge_parts.append(torch.stack((torch.minimum(tet_e[:, 0], tet_e[:, 1]), torch.maximum(tet_e[:, 0], tet_e[:, 1])), dim=0))
            # ABD <-> Tet binding edges from BallJoint(mode="vertex")
            for jnt in self.abd.joints:
                if isinstance(jnt, BallJoint) and jnt.mode_b == "vertex" and jnt.vertex_b is not None:
                    ba = jnt.body_a.to(device=device)
                    vb = jnt.vertex_b.to(device=device) + self.n_abd
                    for k_node in range(4):
                        na = ba * 4 + k_node
                        edge_parts.append(torch.stack((torch.minimum(na, vb), torch.maximum(na, vb)), dim=0))

        undir = torch.cat(edge_parts, dim=1)
        undir = torch.unique(undir.T, dim=0).T
        loops = torch.arange(len(x0), device=device, dtype=torch.int64).expand(2, -1)
        adjacency = torch.cat((undir, undir.flip(0), loops), dim=1).contiguous()

        super().__init__(
            manifest=cast(Any, manifest),
            device=device,
            initial_positions=x0,
            initial_velocity=v0,
            pinned=pinned,
            inertia_diag=inertia_diag,
            adjacency=adjacency,
            d_hat=d_hat,
        )

        self.body_samples_local = [s.to(device=device, dtype=torch.float64) for s in body_samples_local]
        self.body_samples_weights = [w.to(device=device, dtype=torch.float64) for w in body_samples_weights]
        self.body_half_extents = (0.5 * self.abd.extents).to(device=device, dtype=torch.float64)
        self.body_pair_contacts = body_pair_contacts
        self.tet_body_contacts = tet_body_contacts
        self.static_walls = static_walls
        self.table_y = table_y
        self.table_friction = float(table_friction)
        self.table_body_ids = table_body_ids if table_body_ids else tuple(range(self.n_bodies))
        self.prismatic_servos = prismatic_servos
        self.wrist_servos = wrist_servos
        self._servo_target_fn = servo_target_fn
        self.contact_k = float(contact_k)
        self.barrier_eps = float(barrier_eps)
        self.friction_eps = float(friction_eps)
        self.dat_gamma = float(dat_gamma)
        self._static_wall_tensors = [
            (
                torch.tensor(w.center, dtype=torch.float64, device=device),
                torch.tensor(w.rot, dtype=torch.float64, device=device),
                torch.tensor(w.half_extents, dtype=torch.float64, device=device),
                float(w.friction),
            )
            for w in static_walls
        ]
        self._tet_contact_tensors = [
            (
                torch.tensor(tc.tet_vids, dtype=torch.long, device=device),
                torch.tensor(tc.tet_weights, dtype=torch.float64, device=device),
                int(tc.body_id),
                float(tc.friction),
            )
            for tc in tet_body_contacts
        ]
        self._fused_engine: Any = None

        # Enforce hard init_penetrations == 0 invariant at scene construction
        rep0 = self.audit_penetrations(self.initial_positions, self.initial_positions, None, None)
        if rep0.total_violations > 0 or rep0.min_clearance_m <= 1e-6:
            raise AssertionError(
                f"HOI Scene {manifest.scene_id} failed hard init_penetrations==0 invariant: {rep0}"
            )

    # -- Frame control & context --------------------------------------------------------------

    def initial_body(self) -> torch.Tensor | None:
        return None

    def control_at(self, frame: int) -> FrameControl:
        t_cur = frame * self.dt
        t_nxt = (frame + 1) * self.dt
        return FrameControl(
            body_prev=self._servo_target_fn(t_cur).to(device=self.device, dtype=torch.float32),
            body_next=self._servo_target_fn(t_nxt).to(device=self.device, dtype=torch.float32),
        )

    @torch.no_grad()
    def prepare_step(self, x: torch.Tensor, body_pos: torch.Tensor | None, ctrl: FrameControl) -> StepContext:
        del body_pos
        ctx = StepContext(
            body_prev=ctrl.body_prev.clone() if ctrl.body_prev is not None else self._servo_target_fn(0.0).to(self.device),
            body_curr=ctrl.body_next.clone() if ctrl.body_next is not None else self._servo_target_fn(self.dt).to(self.device),
        )
        ctx.contact_normals = self._estimate_contact_normals(x.double()).to(x.dtype)
        return ctx

    # -- Differentiable float64 scalar energy (exact Newton's 3rd Law & jacrev-safe) ----------

    def _body_sample_world_f64(self, q64: torch.Tensor, bid: int) -> torch.Tensor:
        nodes = body_nodes(q64)
        loc = self.body_samples_local[bid]
        w = node_weights(loc, self.abd.lengths[bid : bid + 1].expand(len(loc)))
        return (w.unsqueeze(-1) * nodes[bid].unsqueeze(0)).sum(dim=1)

    def _abd_base_energy_f64(
        self, q64: torch.Tensor, i_abd: torch.Tensor, x_tet64: torch.Tensor | None
    ) -> torch.Tensor:
        nodes = body_nodes(q64)
        lens = self.abd.lengths
        a_mat = affine_matrices(q64, lens, _validate=False)
        eye = torch.eye(3, dtype=torch.float64, device=q64.device)
        s_mat = a_mat.transpose(1, 2) @ a_mat - eye
        e_ortho = 0.5 * (self.abd.kappa * self.abd.volumes * s_mat.square().sum(dim=(-2, -1))).sum()

        d = nodes - body_nodes(i_abd)
        md = torch.einsum("bij,bjc->bic", self.abd.mass_matrix, d)
        e_inert = (0.5 / (self.dt * self.dt)) * (d * md).sum()

        g_val = float(self.abd.gravity) if isinstance(self.abd.gravity, (int, float)) else 9.81
        e_grav = (self.abd.masses * g_val * nodes[:, 0, 1]).sum()

        e_jnt = q64.new_zeros(())
        for jnt in self.abd.joints:
            if isinstance(jnt, BallJoint):
                xa, xb = jnt.anchor_positions(q64, lens, x_vertices=x_tet64)
                e_jnt = e_jnt + 0.5 * (jnt.stiffness * (xa - xb).square().sum(dim=-1)).sum()
            elif isinstance(jnt, RevoluteJoint):
                xa, xb = jnt.ball.anchor_positions(q64, lens)
                ya, yb = jnt.axis_positions(q64, lens)
                e_jnt = (
                    e_jnt
                    + 0.5 * (jnt.stiffness * (xa - xb).square().sum(dim=-1)).sum()
                    + 0.5 * (jnt.stiffness_axis * (ya - yb).square().sum(dim=-1)).sum()
                )
        return e_ortho + e_inert + e_grav + e_jnt

    def _contact_energy_f64(
        self,
        x64: torch.Tensor,
        c64: torch.Tensor,
        *,
        x_lag: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q64 = x64[: self.n_abd]
        cq64 = c64[: self.n_abd]
        x_ref = x64.detach() if x_lag is None else x_lag.detach()
        q_ref = x_ref[: self.n_abd]

        nodes = body_nodes(q64)
        nodes_prev = body_nodes(cq64)
        nodes_ref = body_nodes(q_ref)
        a_cur = affine_matrices(q64, self.abd.lengths, _validate=False)
        a_prev = affine_matrices(cq64, self.abd.lengths, _validate=False)
        a_ref = affine_matrices(q_ref, self.abd.lengths, _validate=False)

        eps_f = self.friction_eps * self.dt
        e_c = x64.new_zeros(())

        # A. Two-way dynamic ABD <-> ABD surface IPC + friction (symmetric half-weighted both ways)
        for cp in self.body_pair_contacts:
            for src_b, dst_b in ((cp.body_a, cp.body_b), (cp.body_b, cp.body_a)):
                p_src = self._body_sample_world_f64(q64, src_b)
                w_area = 0.5 * self.body_samples_weights[src_b]
                c_dst = nodes[dst_b, 0]
                sd, _, _, _ = obb_signed_distance_f64(p_src, c_dst, a_cur[dst_b], self.body_half_extents[dst_b])
                b_val, _ = _ipc_potential_f64(sd, self.d_hat, self.contact_k, self.barrier_eps)
                e_c = e_c + (w_area * b_val).sum()

                if cp.friction > 0.0 and eps_f > 0.0:
                    with torch.no_grad():
                        p_src_ref = self._body_sample_world_f64(q_ref, src_b)
                        sd_l, n_l, _, p_cp_loc = obb_signed_distance_f64(
                            p_src_ref, nodes_ref[dst_b, 0], a_ref[dst_b], self.body_half_extents[dst_b]
                        )
                        _, load_l = _ipc_potential_f64(sd_l, self.d_hat, self.contact_k, self.barrier_eps)
                        fload_l = cp.friction * w_area * load_l
                    p_src_prev = self._body_sample_world_f64(cq64, src_b)
                    # Material point on dst body moves differentiably with BOTH c_dst(q) and A_dst(q)
                    p_dst_cur = c_dst.unsqueeze(0) + p_cp_loc @ a_cur[dst_b].transpose(0, 1)
                    p_dst_prev = nodes_prev[dst_b, 0].unsqueeze(0) + p_cp_loc @ a_prev[dst_b].transpose(0, 1)
                    rel = (p_src - p_src_prev) - (p_dst_cur - p_dst_prev)
                    e_c = e_c + _friction_work_f64(rel, n_l, fload_l, eps_f).sum()

        # B. Two-way Tet <-> Dynamic ABD IPC + friction
        if self.tet is not None and self._tet_contact_tensors:
            xt64 = x64[self.n_abd :]
            ct64 = c64[self.n_abd :]
            xt_ref = x_ref[self.n_abd :]
            for vids, w_area, dst_b, mu in self._tet_contact_tensors:
                p_tet = xt64[vids]
                c_dst = nodes[dst_b, 0]
                sd, _, _, _ = obb_signed_distance_f64(p_tet, c_dst, a_cur[dst_b], self.body_half_extents[dst_b])
                b_val, _ = _ipc_potential_f64(sd, self.d_hat, self.contact_k, self.barrier_eps)
                e_c = e_c + (w_area * b_val).sum()

                if mu > 0.0 and eps_f > 0.0:
                    with torch.no_grad():
                        sd_l, n_l, _, p_cp_loc = obb_signed_distance_f64(
                            xt_ref[vids], nodes_ref[dst_b, 0], a_ref[dst_b], self.body_half_extents[dst_b]
                        )
                        _, load_l = _ipc_potential_f64(sd_l, self.d_hat, self.contact_k, self.barrier_eps)
                        fload_l = mu * w_area * load_l
                    p_dst_cur = c_dst.unsqueeze(0) + p_cp_loc @ a_cur[dst_b].transpose(0, 1)
                    p_dst_prev = nodes_prev[dst_b, 0].unsqueeze(0) + p_cp_loc @ a_prev[dst_b].transpose(0, 1)
                    rel = (p_tet - ct64[vids]) - (p_dst_cur - p_dst_prev)
                    e_c = e_c + _friction_work_f64(rel, n_l, fload_l, eps_f).sum()

        # C. Static table plane IPC + friction
        if self.table_y is not None:
            n_up = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64, device=x64.device)
            for bid in self.table_body_ids:
                p_src = self._body_sample_world_f64(q64, bid)
                w_area = self.body_samples_weights[bid]
                sd = p_src[:, 1] - self.table_y
                b_val, _ = _ipc_potential_f64(sd, self.d_hat, self.contact_k, self.barrier_eps)
                e_c = e_c + (w_area * b_val).sum()
                if self.table_friction > 0.0 and eps_f > 0.0:
                    with torch.no_grad():
                        p_ref = self._body_sample_world_f64(q_ref, bid)
                        _, load_l = _ipc_potential_f64(p_ref[:, 1] - self.table_y, self.d_hat, self.contact_k, self.barrier_eps)
                        fload_l = self.table_friction * w_area * load_l
                    rel = p_src - self._body_sample_world_f64(cq64, bid)
                    e_c = e_c + _friction_work_f64(rel, n_up.expand_as(rel), fload_l, eps_f).sum()

        # D. Static OBB environment walls (e.g. chamfered hole/slot walls)
        for c_w, r_w, h_w, mu_w in self._static_wall_tensors:
            for bid in range(self.n_bodies):
                p_src = self._body_sample_world_f64(q64, bid)
                w_area = self.body_samples_weights[bid]
                sd, _, _, _ = obb_signed_distance_f64(p_src, c_w, r_w, h_w)
                b_val, _ = _ipc_potential_f64(sd, self.d_hat, self.contact_k, self.barrier_eps)
                e_c = e_c + (w_area * b_val).sum()
                if mu_w > 0.0 and eps_f > 0.0:
                    with torch.no_grad():
                        p_ref = self._body_sample_world_f64(q_ref, bid)
                        sd_l, n_l, _, _ = obb_signed_distance_f64(p_ref, c_w, r_w, h_w)
                        _, load_l = _ipc_potential_f64(sd_l, self.d_hat, self.contact_k, self.barrier_eps)
                        fload_l = mu_w * w_area * load_l
                    rel = p_src - self._body_sample_world_f64(cq64, bid)
                    e_c = e_c + _friction_work_f64(rel, n_l, fload_l, eps_f).sum()

        return e_c

    def _eval_energy_f64_differentiable(
        self,
        x64: torch.Tensor,
        i64: torch.Tensor,
        c64: torch.Tensor,
        ctx: StepContext,
        *,
        x_lag: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q64 = x64[: self.n_abd]
        iq64 = i64[: self.n_abd]
        cq64 = c64[: self.n_abd]
        xt64 = x64[self.n_abd :] if self.tet is not None else None

        e = self._abd_base_energy_f64(q64, iq64, xt64)
        if self.tet is not None and xt64 is not None:
            e = e + _tet_energy_f64(self.tet, xt64, i64[self.n_abd :], c64[self.n_abd :])

        targets = (
            ctx.body_curr.to(device=x64.device, dtype=torch.float64)
            if ctx.body_curr is not None
            else self._servo_target_fn(self.dt).to(device=x64.device, dtype=torch.float64)
        )
        for ps in self.prismatic_servos:
            e = e + ps.energy_f64(q64, cq64, self.abd.lengths, targets, self.dt)
        for ws in self.wrist_servos:
            e = e + ws.energy_f64(q64, cq64, self.abd.lengths, targets, self.dt)

        e = e + self._contact_energy_f64(x64, c64, x_lag=x_lag)
        return e

    # -- Analytic SPD 3x3 Diagonal Block Hessian (incl. exact tangential friction SPD) --------

    def _assemble_contact_hess6_f64(self, x64: torch.Tensor, c64: torch.Tensor) -> torch.Tensor:
        """Assemble exact SPD 3x3 diagonal blocks from normal IPC + tangential Coulomb friction."""
        h6 = torch.zeros((self.num_nodes, 6), dtype=torch.float64, device=x64.device)
        q64 = x64[: self.n_abd]
        cq64 = c64[: self.n_abd]
        nodes = body_nodes(q64)
        nodes_prev = body_nodes(cq64)
        a_cur = affine_matrices(q64, self.abd.lengths, _validate=False)
        a_prev = affine_matrices(cq64, self.abd.lengths, _validate=False)
        eps_f = self.friction_eps * self.dt

        def _scatter_abd(bid: int, loc_pts: torch.Tensor, h_pts: torch.Tensor) -> None:
            w = node_weights(loc_pts, self.abd.lengths[bid : bid + 1].expand(len(loc_pts)))
            for k in range(4):
                h6[4 * bid + k].add_((w[:, k].square().unsqueeze(-1) * h_pts).sum(dim=0))

        # A. ABD <-> ABD
        for cp in self.body_pair_contacts:
            for src_b, dst_b in ((cp.body_a, cp.body_b), (cp.body_b, cp.body_a)):
                p_src = self._body_sample_world_f64(q64, src_b)
                w_area = 0.5 * self.body_samples_weights[src_b]
                sd, n_w, p_loc, p_cp_loc = obb_signed_distance_f64(
                    p_src, nodes[dst_b, 0], a_cur[dst_b], self.body_half_extents[dst_b]
                )
                active = sd < self.d_hat
                if not bool(active.any()):
                    continue
                _, load = _ipc_potential_f64(sd, self.d_hat, self.contact_k, self.barrier_eps)
                k_n = w_area * ipc_normal_stiffness_f64(sd, self.d_hat, self.contact_k, self.barrier_eps)
                h_pts = outer_sym6(n_w, k_n, 0.0)
                if cp.friction > 0.0 and eps_f > 0.0:
                    p_src_prev = self._body_sample_world_f64(cq64, src_b)
                    p_dst_cur = nodes[dst_b, 0].unsqueeze(0) + p_cp_loc @ a_cur[dst_b].transpose(0, 1)
                    p_dst_prev = nodes_prev[dst_b, 0].unsqueeze(0) + p_cp_loc @ a_prev[dst_b].transpose(0, 1)
                    rel = (p_src - p_src_prev) - (p_dst_cur - p_dst_prev)
                    h_pts = h_pts + friction_tangent_hessian6_spd_f64(n_w, rel, cp.friction * w_area * load, eps_f)
                _scatter_abd(src_b, self.body_samples_local[src_b], h_pts)
                _scatter_abd(dst_b, p_loc, h_pts)

        # B. Tet <-> ABD
        if self.tet is not None and self._tet_contact_tensors:
            xt64 = x64[self.n_abd :]
            ct64 = c64[self.n_abd :]
            for vids, w_area, dst_b, mu in self._tet_contact_tensors:
                p_tet = xt64[vids]
                sd, n_w, p_loc, p_cp_loc = obb_signed_distance_f64(
                    p_tet, nodes[dst_b, 0], a_cur[dst_b], self.body_half_extents[dst_b]
                )
                active = sd < self.d_hat
                if not bool(active.any()):
                    continue
                _, load = _ipc_potential_f64(sd, self.d_hat, self.contact_k, self.barrier_eps)
                k_n = w_area * ipc_normal_stiffness_f64(sd, self.d_hat, self.contact_k, self.barrier_eps)
                h_pts = outer_sym6(n_w, k_n, 0.0)
                if mu > 0.0 and eps_f > 0.0:
                    p_dst_cur = nodes[dst_b, 0].unsqueeze(0) + p_cp_loc @ a_cur[dst_b].transpose(0, 1)
                    p_dst_prev = nodes_prev[dst_b, 0].unsqueeze(0) + p_cp_loc @ a_prev[dst_b].transpose(0, 1)
                    rel = (p_tet - ct64[vids]) - (p_dst_cur - p_dst_prev)
                    h_pts = h_pts + friction_tangent_hessian6_spd_f64(n_w, rel, mu * w_area * load, eps_f)
                h6.index_add_(0, vids + self.n_abd, h_pts)
                _scatter_abd(dst_b, p_loc, h_pts)

        # C. Table plane
        if self.table_y is not None:
            n_up = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64, device=x64.device)
            for bid in self.table_body_ids:
                p_src = self._body_sample_world_f64(q64, bid)
                w_area = self.body_samples_weights[bid]
                sd = p_src[:, 1] - self.table_y
                if not bool((sd < self.d_hat).any()):
                    continue
                _, load = _ipc_potential_f64(sd, self.d_hat, self.contact_k, self.barrier_eps)
                k_n = w_area * ipc_normal_stiffness_f64(sd, self.d_hat, self.contact_k, self.barrier_eps)
                n_exp = n_up.expand_as(p_src)
                h_pts = outer_sym6(n_exp, k_n, 0.0)
                if self.table_friction > 0.0 and eps_f > 0.0:
                    rel = p_src - self._body_sample_world_f64(cq64, bid)
                    h_pts = h_pts + friction_tangent_hessian6_spd_f64(n_exp, rel, self.table_friction * w_area * load, eps_f)
                _scatter_abd(bid, self.body_samples_local[bid], h_pts)

        # D. Static walls
        for c_w, r_w, h_w, mu_w in self._static_wall_tensors:
            for bid in range(self.n_bodies):
                p_src = self._body_sample_world_f64(q64, bid)
                w_area = self.body_samples_weights[bid]
                sd, n_w, _, _ = obb_signed_distance_f64(p_src, c_w, r_w, h_w)
                if not bool((sd < self.d_hat).any()):
                    continue
                _, load = _ipc_potential_f64(sd, self.d_hat, self.contact_k, self.barrier_eps)
                k_n = w_area * ipc_normal_stiffness_f64(sd, self.d_hat, self.contact_k, self.barrier_eps)
                h_pts = outer_sym6(n_w, k_n, 0.0)
                if mu_w > 0.0 and eps_f > 0.0:
                    rel = p_src - self._body_sample_world_f64(cq64, bid)
                    h_pts = h_pts + friction_tangent_hessian6_spd_f64(n_w, rel, mu_w * w_area * load, eps_f)
                _scatter_abd(bid, self.body_samples_local[bid], h_pts)

        return h6

    def _assemble_full_hess6_f64(
        self, x64: torch.Tensor, i64: torch.Tensor, c64: torch.Tensor, ctx: StepContext
    ) -> torch.Tensor:
        q64 = x64[: self.n_abd]
        xt64 = x64[self.n_abd :] if self.tet is not None else None
        abd_terms = self.abd.energy_grad_hess(q64, i64[: self.n_abd], x_vertices=xt64, need_hess=True, spd_eps=1e-6)
        assert abd_terms.hess6 is not None
        h6 = torch.zeros((self.num_nodes, 6), dtype=torch.float64, device=x64.device)
        h6[: self.n_abd] = abd_terms.hess6

        # Add Tet block diagonal Hessian + vertex-side BallJoint stiffness
        if self.tet is not None and xt64 is not None:
            if x64.device.type == "cuda":
                _, _, h_tet32 = self.tet.eval_all(
                    xt64.float(), i64[self.n_abd :].float(), c64[self.n_abd :].float(),
                    need_energy=False, need_grad=False, need_hess=True,
                )
                assert h_tet32 is not None
                h6[self.n_abd :] = h_tet32.double()
            else:
                _, _, h_tet64, _ = _snh_energy_grad_f64(
                    xt64, i64[self.n_abd :], c64[self.n_abd :],
                    self.tet.tets, self.tet.dm_inv.double(), self.tet.volume.double(),
                    self.tet.tet_mu.double(), self.tet.tet_lam.double(),
                    self.tet.vertex_mass.double(), self.tet.dt, self.tet.gravity,
                    False, 0.0, 0.0, 0.0,
                )
                h6[self.n_abd :] = h_tet64
            for jnt in self.abd.joints:
                if isinstance(jnt, BallJoint) and jnt.mode_b == "vertex" and jnt.vertex_b is not None:
                    k_j = jnt.stiffness.to(device=x64.device, dtype=torch.float64)
                    v_ids = jnt.vertex_b.to(device=x64.device) + self.n_abd
                    h_add = torch.zeros((len(v_ids), 6), dtype=torch.float64, device=x64.device)
                    h_add[:, 0] = k_j
                    h_add[:, 1] = k_j
                    h_add[:, 2] = k_j
                    h6.index_add_(0, v_ids, h_add)

        # Add servo exact 12x12 diagonal stiffness contributions
        targets = (
            ctx.body_curr.to(device=x64.device, dtype=torch.float64)
            if ctx.body_curr is not None
            else self._servo_target_fn(self.dt).to(device=x64.device, dtype=torch.float64)
        )
        servo_h12 = self._assemble_servo_h12_f64(q64, targets)
        if servo_h12 is not None:
            h12_43 = servo_h12.reshape(self.n_bodies, 4, 3, 4, 3)
            for s in range(4):
                diag_s = h12_43[:, s, :, s, :]  # (B, 3, 3)
                idx_s = torch.arange(self.n_bodies, device=x64.device, dtype=torch.long) * 4 + s
                h6.index_add_(0, idx_s, pack_sym3x3(diag_s))

        h6.add_(self._assemble_contact_hess6_f64(x64, c64))
        return spd_project_sym3x3(h6, 1e-6)

    def _assemble_servo_h12_f64(
        self, q64: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor | None:
        """Assemble exact O(3)-equivariant (B, 12, 12) SPD Hessians for all Prismatic & Wrist servos."""
        if (not self.prismatic_servos) and (not self.wrist_servos):
            return None
        dev = q64.device
        eye3 = torch.eye(3, dtype=torch.float64, device=dev)
        h12 = torch.zeros((self.n_bodies, 12, 12), dtype=torch.float64, device=dev)
        nodes = body_nodes(q64)
        a_all = affine_matrices(q64, self.abd.lengths, _validate=False)

        for ps in self.prismatic_servos:
            s, _, _ = ps.anchor_and_stroke(q64, self.abd.lengths)
            k_eff_s = ps.kp / ((1.0 + ((s - targets[ps.target_idx]) * ps.kp / max(ps.f_max, 1e-9)).square()) ** 1.5)
            k_lim_lo = ipc_normal_stiffness_f64((s - ps.s_min).unsqueeze(0), ps.limit_margin, ps.k_limit, 1e-2).squeeze()
            k_lim_hi = ipc_normal_stiffness_f64((ps.s_max - s).unsqueeze(0), ps.limit_margin, ps.k_limit, 1e-2).squeeze()
            k_s = k_eff_s + ps.kd / self.dt + k_lim_lo + k_lim_hi
            u, v1, v2, _, _ = ps._basis(q64)
            h_anc = (
                k_s * (u[:, None] * u[None, :])
                + ps.k_trans * (v1[:, None] * v1[None, :] + v2[:, None] * v2[None, :])
            )
            loc = torch.tensor([ps.local_anchor], dtype=torch.float64, device=dev)
            w = node_weights(loc, self.abd.lengths[ps.body_id : ps.body_id + 1])[0]  # (4,)
            ww = w[:, None] * w[None, :]  # (4, 4)
            h12[ps.body_id] = h12[ps.body_id] + (ww[:, None, :, None] * h_anc[None, :, None, :]).reshape(12, 12)
            # Exact rotational lock: 0.5 * k_rot / L^2 * sum_{k=1..3} ||q_k - q_0 - L r_k||^2
            inv_l2 = 1.0 / self.abd.lengths[ps.body_id].square().clamp_min(1e-12)
            kr_d = ps.k_rot * inv_l2
            h12[ps.body_id, 0:3, 0:3] = h12[ps.body_id, 0:3, 0:3] + (3.0 * kr_d) * eye3
            for k in range(1, 4):
                sl_k = slice(3 * k, 3 * k + 3)
                h12[ps.body_id, sl_k, sl_k] = h12[ps.body_id, sl_k, sl_k] + kr_d * eye3
                h12[ps.body_id, 0:3, sl_k] = h12[ps.body_id, 0:3, sl_k] - kr_d * eye3
                h12[ps.body_id, sl_k, 0:3] = h12[ps.body_id, sl_k, 0:3] - kr_d * eye3

        for ws in self.wrist_servos:
            bid = ws.body_id
            c_cur = nodes[bid, 0]
            a_cur = a_all[bid]
            t_vec = targets[ws.target_slice : ws.target_slice + 12]
            c_tgt = t_vec[:3]
            r_tgt = t_vec[3:12].reshape(3, 3)

            # Exact 3x3 Huber position + damping Hessian on COM node q[bid, 0]
            h_pos = (ws.kd_pos / self.dt) * eye3
            if ws.kp_pos > 0.0 and ws.f_max > 0.0:
                err_p = c_cur - c_tgt
                delta_p = ws.f_max / ws.kp_pos
                s_p = torch.sqrt(1.0 + (err_p * err_p).sum() / (delta_p * delta_p))
                h_pos = h_pos + (ws.kp_pos / s_p) * (
                    eye3 - (err_p[:, None] * err_p[None, :]) / (delta_p * delta_p * s_p * s_p)
                )
            h12[bid, 0:3, 0:3] = h12[bid, 0:3, 0:3] + h_pos

            # Exact 12x12 Huber rotational impedance + damping Hessian (zero translation leakage!)
            inv_l2 = 1.0 / self.abd.lengths[bid].square().clamp_min(1e-12)
            k_r_d = (0.5 * ws.kd_rot / self.dt) * inv_l2
            k_r_p = q64.new_zeros(())
            e_rot_mat = a_cur - r_tgt
            s_r = q64.new_ones(())
            delta_r = 1.0
            if ws.kp_rot > 0.0 and ws.tau_max > 0.0:
                delta_r = math.sqrt(2.0) * ws.tau_max / ws.kp_rot
                rho2 = (e_rot_mat * e_rot_mat).sum()
                s_r = torch.sqrt(1.0 + rho2 / (delta_r * delta_r))
                k_r_p = (0.5 * ws.kp_rot / s_r) * inv_l2
            k_r_tot = k_r_p + k_r_d
            h12[bid, 0:3, 0:3] = h12[bid, 0:3, 0:3] + (3.0 * k_r_tot) * eye3
            for k in range(1, 4):
                sl_k = slice(3 * k, 3 * k + 3)
                h12[bid, sl_k, sl_k] = h12[bid, sl_k, sl_k] + k_r_tot * eye3
                h12[bid, 0:3, sl_k] = h12[bid, 0:3, sl_k] - k_r_tot * eye3
                h12[bid, sl_k, 0:3] = h12[bid, sl_k, 0:3] - k_r_tot * eye3
            if ws.kp_rot > 0.0 and ws.tau_max > 0.0:
                # Exact rank-1 Huber tangent softening term: -(0.5*kp_rot / (delta_r^2 * s_r^3 * L^2)) * v_e v_e^T
                e0, e1, e2 = e_rot_mat[:, 0], e_rot_mat[:, 1], e_rot_mat[:, 2]
                v_e = torch.cat((-(e0 + e1 + e2), e0, e1, e2), dim=0)  # (12,)
                coeff_soft = (0.5 * ws.kp_rot / (delta_r * delta_r * s_r * s_r * s_r)) * inv_l2
                h12[bid] = h12[bid] - coeff_soft * (v_e[:, None] * v_e[None, :])

            # Exact Gauss-Newton 12x12 Hessian for unilateral tilt-limit C^2 barrier (zero translation leakage!)
            if ws.tilt_limit_deg is not None and ws.k_tilt_limit > 0.0:
                u_loc = torch.tensor(ws.tilt_local_axis, dtype=torch.float64, device=dev)
                u_wref = torch.tensor(ws.tilt_world_axis, dtype=torch.float64, device=dev)
                au = a_cur @ u_loc
                au_norm = au.norm().clamp_min(1e-12)
                u_cur = au / au_norm
                cos_th = (u_cur * u_wref).sum()
                cos_lim = math.cos(math.radians(ws.tilt_limit_deg))
                margin_cos = max(
                    1e-3,
                    math.cos(math.radians(max(0.0, ws.tilt_limit_deg - ws.tilt_margin_deg))) - cos_lim,
                )
                k_lim = ipc_normal_stiffness_f64((cos_th - cos_lim).unsqueeze(0), margin_cos, ws.k_tilt_limit, 1e-2).squeeze()
                g_u = (u_wref - cos_th * u_cur) / au_norm
                w_123 = u_loc / self.abd.lengths[bid].clamp_min(1e-12)
                w_tilt = torch.cat((-w_123.sum().unsqueeze(0), w_123), dim=0)  # (4,), sum == 0
                ww_t = w_tilt[:, None] * w_tilt[None, :]
                gg_t = g_u[:, None] * g_u[None, :]
                h12[bid] = h12[bid] + k_lim * (ww_t[:, None, :, None] * gg_t[None, :, None, :]).reshape(12, 12)

        return 0.5 * (h12 + h12.transpose(-1, -2))

    @torch.no_grad()
    def extract_dynamic_contact_pack(
        self,
        x: torch.Tensor,
        current: torch.Tensor,
        ctx: StepContext,
        *,
        max_stencils: int | None = None,
    ) -> Any:
        """Extract exact 8-slot dynamic contact stencils + 12x12 ABD contact/servo Hessians for DynamicContactSAAMG.

        Produces:
          - Multi-node 8-slot stencils ``(w_s w_s^T) (x) K_s`` with ``sum_k w_{s,k} == 0`` for all
            active two-way ABD<->ABD and Tet<->ABD IPC normal + Coulomb friction contacts.
          - Exact ``(B, 12, 12)`` ABD Hessian blocks combining intra-body contact torque Hessians,
            table-plane & static-wall contact torque Hessians, and Prismatic/Wrist servo Hessians
            (with zero translational leakage and exact diagonal de-duplication against ``eval_f32``).
        Strictly O(3)-equivariant, zero family IDs, zero absolute world coordinates.
        """
        from ..nn.dynamic_contact_amg import DynamicContactPack
        from ..nn.dynamic_contact_amg import _psd_safeguard3x3 as _spd_safeguard3x3

        x64 = x.detach().to(device=self.device, dtype=torch.float64)
        c64 = current.detach().to(device=self.device, dtype=torch.float64)
        dev = x64.device
        q64 = x64[: self.n_abd]
        cq64 = c64[: self.n_abd]
        nodes = body_nodes(q64)
        nodes_prev = body_nodes(cq64)
        a_cur = affine_matrices(q64, self.abd.lengths, _validate=False)
        a_prev = affine_matrices(cq64, self.abd.lengths, _validate=False)
        eps_f = self.friction_eps * self.dt

        st_nodes_parts: list[torch.Tensor] = []
        st_weights_parts: list[torch.Tensor] = []
        st_k33_parts: list[torch.Tensor] = []

        abd_h12 = torch.zeros((self.n_bodies, 12, 12), dtype=torch.float64, device=dev)
        four = torch.arange(4, device=dev, dtype=torch.long)

        def _add_abd_12x12(bid: int, w_pts: torch.Tensor, k33_pts: torch.Tensor) -> None:
            # w_pts: (M, 4), k33_pts: (M, 3, 3) -> sum_m (w_m w_m^T) (x) K_m
            ww = w_pts[:, :, None] * w_pts[:, None, :]  # (M, 4, 4)
            h_blk = torch.einsum("mij,mab->iajb", ww, k33_pts).reshape(12, 12)
            abd_h12[bid] = abd_h12[bid] + h_blk

        # A. Two-way dynamic ABD <-> ABD stencils + exact intra-body 12x12 torque blocks
        for cp in self.body_pair_contacts:
            for src_b, dst_b in ((cp.body_a, cp.body_b), (cp.body_b, cp.body_a)):
                p_src = self._body_sample_world_f64(q64, src_b)
                w_area = 0.5 * self.body_samples_weights[src_b]
                sd, n_w, p_loc, p_cp_loc = obb_signed_distance_f64(
                    p_src, nodes[dst_b, 0], a_cur[dst_b], self.body_half_extents[dst_b]
                )
                active = sd < self.d_hat
                if not bool(active.any()):
                    continue
                sd_a = sd[active]
                n_a = n_w[active]
                w_a = w_area[active]
                _, load_a = _ipc_potential_f64(sd_a, self.d_hat, self.contact_k, self.barrier_eps)
                k_n = w_a * ipc_normal_stiffness_f64(sd_a, self.d_hat, self.contact_k, self.barrier_eps)
                h_pts = outer_sym6(n_a, k_n, 0.0)
                if cp.friction > 0.0 and eps_f > 0.0:
                    p_src_prev = self._body_sample_world_f64(cq64, src_b)[active]
                    p_cp_a = p_cp_loc[active]
                    p_dst_cur = nodes[dst_b, 0].unsqueeze(0) + p_cp_a @ a_cur[dst_b].transpose(0, 1)
                    p_dst_prev = nodes_prev[dst_b, 0].unsqueeze(0) + p_cp_a @ a_prev[dst_b].transpose(0, 1)
                    rel = (p_src[active] - p_src_prev) - (p_dst_cur - p_dst_prev)
                    h_pts = h_pts + friction_tangent_hessian6_spd_f64(n_a, rel, cp.friction * w_a * load_a, eps_f)
                k33_a = _spd_safeguard3x3(unpack_sym3x3(h_pts))
                m_act = int(k33_a.shape[0])
                w_src = node_weights(
                    self.body_samples_local[src_b][active],
                    self.abd.lengths[src_b : src_b + 1].expand(m_act),
                )
                w_dst = node_weights(
                    p_loc[active],
                    self.abd.lengths[dst_b : dst_b + 1].expand(m_act),
                )
                n_src = (4 * src_b + four).unsqueeze(0).expand(m_act, 4)
                n_dst = (4 * dst_b + four).unsqueeze(0).expand(m_act, 4)
                st_nodes_parts.append(torch.cat((n_src, n_dst), dim=1))
                st_weights_parts.append(torch.cat((w_src, -w_dst), dim=1))
                st_k33_parts.append(k33_a)
                _add_abd_12x12(src_b, w_src, k33_a)
                _add_abd_12x12(dst_b, w_dst, k33_a)

        # B. Two-way dynamic Tet <-> ABD stencils + exact intra-body 12x12 torque blocks
        if self.tet is not None and self._tet_contact_tensors:
            xt64 = x64[self.n_abd :]
            ct64 = c64[self.n_abd :]
            for vids, w_area, dst_b, mu in self._tet_contact_tensors:
                p_tet = xt64[vids]
                sd, n_w, p_loc, p_cp_loc = obb_signed_distance_f64(
                    p_tet, nodes[dst_b, 0], a_cur[dst_b], self.body_half_extents[dst_b]
                )
                active = sd < self.d_hat
                if not bool(active.any()):
                    continue
                sd_a = sd[active]
                n_a = n_w[active]
                w_a = w_area[active]
                vids_a = vids[active]
                _, load_a = _ipc_potential_f64(sd_a, self.d_hat, self.contact_k, self.barrier_eps)
                k_n = w_a * ipc_normal_stiffness_f64(sd_a, self.d_hat, self.contact_k, self.barrier_eps)
                h_pts = outer_sym6(n_a, k_n, 0.0)
                if mu > 0.0 and eps_f > 0.0:
                    p_cp_a = p_cp_loc[active]
                    p_dst_cur = nodes[dst_b, 0].unsqueeze(0) + p_cp_a @ a_cur[dst_b].transpose(0, 1)
                    p_dst_prev = nodes_prev[dst_b, 0].unsqueeze(0) + p_cp_a @ a_prev[dst_b].transpose(0, 1)
                    rel = (p_tet[active] - ct64[vids_a]) - (p_dst_cur - p_dst_prev)
                    h_pts = h_pts + friction_tangent_hessian6_spd_f64(n_a, rel, mu * w_a * load_a, eps_f)
                k33_a = _spd_safeguard3x3(unpack_sym3x3(h_pts))
                m_act = int(k33_a.shape[0])
                w_dst = node_weights(
                    p_loc[active],
                    self.abd.lengths[dst_b : dst_b + 1].expand(m_act),
                )
                n_tet4 = torch.zeros((m_act, 4), dtype=torch.long, device=dev)
                w_tet4 = torch.zeros((m_act, 4), dtype=torch.float64, device=dev)
                n_tet4[:, 0] = vids_a + self.n_abd
                w_tet4[:, 0] = 1.0
                n_dst = (4 * dst_b + four).unsqueeze(0).expand(m_act, 4)
                st_nodes_parts.append(torch.cat((n_tet4, n_dst), dim=1))
                st_weights_parts.append(torch.cat((w_tet4, -w_dst), dim=1))
                st_k33_parts.append(k33_a)
                _add_abd_12x12(dst_b, w_dst, k33_a)

        # C. Static table plane -> exact 12x12 ABD contact torque blocks
        if self.table_y is not None:
            n_up = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64, device=dev)
            for bid in self.table_body_ids:
                p_src = self._body_sample_world_f64(q64, bid)
                w_area = self.body_samples_weights[bid]
                sd = p_src[:, 1] - self.table_y
                active = sd < self.d_hat
                if not bool(active.any()):
                    continue
                sd_a = sd[active]
                w_a = w_area[active]
                _, load_a = _ipc_potential_f64(sd_a, self.d_hat, self.contact_k, self.barrier_eps)
                k_n = w_a * ipc_normal_stiffness_f64(sd_a, self.d_hat, self.contact_k, self.barrier_eps)
                n_exp = n_up.unsqueeze(0).expand(int(sd_a.shape[0]), 3)
                h_pts = outer_sym6(n_exp, k_n, 0.0)
                if self.table_friction > 0.0 and eps_f > 0.0:
                    rel = p_src[active] - self._body_sample_world_f64(cq64, bid)[active]
                    h_pts = h_pts + friction_tangent_hessian6_spd_f64(
                        n_exp, rel, self.table_friction * w_a * load_a, eps_f
                    )
                k33_a = _spd_safeguard3x3(unpack_sym3x3(h_pts))
                w_src = node_weights(
                    self.body_samples_local[bid][active],
                    self.abd.lengths[bid : bid + 1].expand(int(k33_a.shape[0])),
                )
                _add_abd_12x12(bid, w_src, k33_a)

        # D. Static OBB environment walls -> exact 12x12 ABD contact torque blocks
        for c_w, r_w, h_w, mu_w in self._static_wall_tensors:
            for bid in range(self.n_bodies):
                p_src = self._body_sample_world_f64(q64, bid)
                w_area = self.body_samples_weights[bid]
                sd, n_w, _, _ = obb_signed_distance_f64(p_src, c_w, r_w, h_w)
                active = sd < self.d_hat
                if not bool(active.any()):
                    continue
                sd_a = sd[active]
                n_a = n_w[active]
                w_a = w_area[active]
                _, load_a = _ipc_potential_f64(sd_a, self.d_hat, self.contact_k, self.barrier_eps)
                k_n = w_a * ipc_normal_stiffness_f64(sd_a, self.d_hat, self.contact_k, self.barrier_eps)
                h_pts = outer_sym6(n_a, k_n, 0.0)
                if mu_w > 0.0 and eps_f > 0.0:
                    rel = p_src[active] - self._body_sample_world_f64(cq64, bid)[active]
                    h_pts = h_pts + friction_tangent_hessian6_spd_f64(n_a, rel, mu_w * w_a * load_a, eps_f)
                k33_a = _spd_safeguard3x3(unpack_sym3x3(h_pts))
                w_src = node_weights(
                    self.body_samples_local[bid][active],
                    self.abd.lengths[bid : bid + 1].expand(int(k33_a.shape[0])),
                )
                _add_abd_12x12(bid, w_src, k33_a)

        # E. Exact 12x12 ABD Prismatic & CompliantWrist servo Hessians (zero translational leakage!)
        targets = (
            ctx.body_curr.to(device=dev, dtype=torch.float64)
            if ctx.body_curr is not None
            else self._servo_target_fn(self.dt).to(device=dev, dtype=torch.float64)
        )
        servo_h12 = self._assemble_servo_h12_f64(q64, targets)
        if servo_h12 is not None:
            abd_h12 = abd_h12 + servo_h12

        if st_nodes_parts:
            st_nodes = torch.cat(st_nodes_parts, dim=0)
            st_weights = torch.cat(st_weights_parts, dim=0)
            st_k33 = torch.cat(st_k33_parts, dim=0)
            st_valid = torch.ones((st_nodes.shape[0],), dtype=torch.bool, device=dev)
        else:
            st_nodes = torch.zeros((0, 8), dtype=torch.long, device=dev)
            st_weights = torch.zeros((0, 8), dtype=torch.float64, device=dev)
            st_k33 = torch.zeros((0, 3, 3), dtype=torch.float64, device=dev)
            st_valid = torch.zeros((0,), dtype=torch.bool, device=dev)

        if max_stencils is not None:
            cap = int(max_stencils)
            cur = int(st_nodes.shape[0])
            if cur > cap:
                scores = (st_k33 * st_k33).sum(dim=(-1, -2))
                _, top_idx = torch.topk(scores, k=cap, largest=True, sorted=False)
                st_nodes, st_weights, st_k33, st_valid = (
                    st_nodes[top_idx], st_weights[top_idx], st_k33[top_idx], st_valid[top_idx]
                )
            elif cur < cap:
                pad = cap - cur
                st_nodes = torch.cat((st_nodes, torch.zeros((pad, 8), dtype=torch.long, device=dev)), dim=0)
                st_weights = torch.cat((st_weights, torch.zeros((pad, 8), dtype=torch.float64, device=dev)), dim=0)
                st_k33 = torch.cat((st_k33, torch.zeros((pad, 3, 3), dtype=torch.float64, device=dev)), dim=0)
                st_valid = torch.cat((st_valid, torch.zeros((pad,), dtype=torch.bool, device=dev)), dim=0)

        abd_nidx = (
            torch.arange(self.n_bodies, device=dev, dtype=torch.long)[:, None] * 4 + four[None, :]
            if self.n_bodies > 0
            else None
        )
        return DynamicContactPack(
            stencil_nodes=st_nodes,
            stencil_weights=st_weights,
            stencil_k33=st_k33,
            stencil_valid=st_valid,
            abd_contact_h12=0.5 * (abd_h12 + abd_h12.transpose(-1, -2)) if self.n_bodies > 0 else None,
            abd_node_indices=abd_nidx,
            max_blocks_per_stencil=4,
        )

    def get_fused_engine(self, *, max_ls_steps: int = 6) -> Any | None:
        """Lazily build and cache the zero-sync CUDA-graph-safe fused float64 Warp physics engine."""
        if self.device.type != "cuda":
            return None
        if self.prismatic_servos:
            return None
        if any(not isinstance(jnt, BallJoint) for jnt in self.abd.joints):
            return None
        if self._fused_engine is None or int(self._fused_engine.max_ls_steps) != int(max_ls_steps):
            from ..nn.fused.dynamic_contact_kernels import HOIFusedPhysicsEngine

            self._fused_engine = HOIFusedPhysicsEngine(self, max_ls_steps=max_ls_steps)
        return self._fused_engine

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
        x64 = x.detach().to(device=self.device, dtype=torch.float64).requires_grad_(need_grad)
        i64 = inertial.detach().to(device=self.device, dtype=torch.float64)
        c64 = current.detach().to(device=self.device, dtype=torch.float64)
        e_out: torch.Tensor | None = None
        g_out: torch.Tensor | None = None
        if need_energy or need_grad:
            with torch.enable_grad():
                e64 = self._eval_energy_f64_differentiable(x64, i64, c64, ctx)
                if need_grad:
                    g64 = torch.autograd.grad(e64, x64)[0].detach()
                    g_out = g64.to(torch.float32)
                if need_energy:
                    e_out = e64.detach().to(torch.float32)
        h_out: torch.Tensor | None = None
        if need_hess:
            with torch.no_grad():
                h_out = self._assemble_full_hess6_f64(x64.detach(), i64, c64, ctx).to(torch.float32)
        return e_out, g_out, h_out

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
        h6 = self._assemble_full_hess6_f64(x64.detach(), i64, c64, ctx) if need_hess_diag else None
        return e.detach(), g, h6

    @torch.no_grad()
    def eval_lagged_energy_f64(
        self,
        x: torch.Tensor,
        inertial: torch.Tensor,
        current: torch.Tensor,
        ctx: StepContext,
        x_lag: torch.Tensor,
    ) -> float:
        """Evaluate the exact fixed-lag variational energy ``E(x; x_lag)`` for consistent Armijo line search."""
        x64 = x.detach().to(device=self.device, dtype=torch.float64)
        i64 = inertial.detach().to(device=self.device, dtype=torch.float64)
        c64 = current.detach().to(device=self.device, dtype=torch.float64)
        xl64 = x_lag.detach().to(device=self.device, dtype=torch.float64)
        e64 = self._eval_energy_f64_differentiable(x64, i64, c64, ctx, x_lag=xl64)
        return float(e64.item())

    # -- Clearance, Penetration Audit, & Anti-Locking Rigid-Consistent DAT (PROB-001) ---------

    def _all_signed_distances_f64(self, x64: torch.Tensor) -> torch.Tensor:
        """Collect all active contact signed distances into a single 1D float64 tensor (zero inner syncs)."""
        q64 = x64[: self.n_abd]
        nodes = body_nodes(q64)
        a_cur = affine_matrices(q64, self.abd.lengths, _validate=False)
        sds: list[torch.Tensor] = []

        for cp in self.body_pair_contacts:
            for src_b, dst_b in ((cp.body_a, cp.body_b), (cp.body_b, cp.body_a)):
                p_src = self._body_sample_world_f64(q64, src_b)
                sd, _, _, _ = obb_signed_distance_f64(p_src, nodes[dst_b, 0], a_cur[dst_b], self.body_half_extents[dst_b])
                sds.append(sd)

        if self.tet is not None and self._tet_contact_tensors:
            xt64 = x64[self.n_abd :]
            for vids, _, dst_b, _ in self._tet_contact_tensors:
                sd, _, _, _ = obb_signed_distance_f64(xt64[vids], nodes[dst_b, 0], a_cur[dst_b], self.body_half_extents[dst_b])
                sds.append(sd)

        if self.table_y is not None:
            for bid in self.table_body_ids:
                p_src = self._body_sample_world_f64(q64, bid)
                sds.append(p_src[:, 1] - self.table_y)

        for c_w, r_w, h_w, _ in self._static_wall_tensors:
            for bid in range(self.n_bodies):
                p_src = self._body_sample_world_f64(q64, bid)
                sd, _, _, _ = obb_signed_distance_f64(p_src, c_w, r_w, h_w)
                sds.append(sd)

        return torch.cat(sds, dim=0) if sds else x64.new_full((1,), float("inf"))

    def _min_signed_distances_f64(self, x64: torch.Tensor) -> tuple[float, int, torch.Tensor]:
        """Compute global min signed distance (m) and penetration count with minimal host sync."""
        all_sd = self._all_signed_distances_f64(x64)
        min_d = float(all_sd.min().item())
        n_pen = int((all_sd <= 0.0).sum().item())
        return min_d, n_pen, x64.new_full((self.n_bodies,), min_d)

    def _estimate_contact_normals(self, x64: torch.Tensor) -> torch.Tensor:
        normals = torch.zeros((self.num_nodes, 3), dtype=torch.float64, device=x64.device)
        q64 = x64[: self.n_abd]
        nodes = body_nodes(q64)
        a_cur = affine_matrices(q64, self.abd.lengths, _validate=False)

        def _acc_body(bid: int, n_sum: torch.Tensor) -> None:
            normals[4 * bid : 4 * bid + 4].add_(n_sum.unsqueeze(0))

        for cp in self.body_pair_contacts:
            for src_b, dst_b in ((cp.body_a, cp.body_b), (cp.body_b, cp.body_a)):
                p_src = self._body_sample_world_f64(q64, src_b)
                sd, n_w, _, _ = obb_signed_distance_f64(p_src, nodes[dst_b, 0], a_cur[dst_b], self.body_half_extents[dst_b])
                _, load = _ipc_potential_f64(sd, self.d_hat, self.contact_k, self.barrier_eps)
                n_acc = (load.unsqueeze(-1) * n_w).sum(dim=0)
                _acc_body(src_b, n_acc)
                _acc_body(dst_b, -n_acc)

        if self.tet is not None and self._tet_contact_tensors:
            xt64 = x64[self.n_abd :]
            for vids, _, dst_b, _ in self._tet_contact_tensors:
                sd, n_w, _, _ = obb_signed_distance_f64(xt64[vids], nodes[dst_b, 0], a_cur[dst_b], self.body_half_extents[dst_b])
                _, load = _ipc_potential_f64(sd, self.d_hat, self.contact_k, self.barrier_eps)
                nw = load.unsqueeze(-1) * n_w
                normals.index_add_(0, vids + self.n_abd, nw)
                _acc_body(dst_b, -nw.sum(dim=0))

        if self.table_y is not None:
            n_up = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64, device=x64.device)
            for bid in self.table_body_ids:
                p_src = self._body_sample_world_f64(q64, bid)
                _, load = _ipc_potential_f64(p_src[:, 1] - self.table_y, self.d_hat, self.contact_k, self.barrier_eps)
                _acc_body(bid, load.sum() * n_up)

        for c_w, r_w, h_w, _ in self._static_wall_tensors:
            for bid in range(self.n_bodies):
                p_src = self._body_sample_world_f64(q64, bid)
                sd, n_w, _, _ = obb_signed_distance_f64(p_src, c_w, r_w, h_w)
                _, load = _ipc_potential_f64(sd, self.d_hat, self.contact_k, self.barrier_eps)
                _acc_body(bid, (load.unsqueeze(-1) * n_w).sum(dim=0))

        nn = normals.norm(dim=-1, keepdim=True)
        return torch.where(nn > 1e-12, normals / nn.clamp_min(1e-12), torch.zeros_like(normals))

    def _is_safe_state_f64(self, x_try: torch.Tensor, safe_floor: float) -> bool:
        min_d, n_pen, _ = self._min_signed_distances_f64(x_try)
        if n_pen > 0 or min_d < safe_floor:
            return False
        if self.tet is not None:
            det = tet_deformation_det(x_try[self.n_abd :].float(), self.tet.tets, self.tet.dm_inv)
            if bool((det <= 1e-4).any()):
                return False
        return True

    @torch.no_grad()
    def project_dat(
        self,
        x_proposed: torch.Tensor,
        x_current: torch.Tensor,
        body_pos: torch.Tensor | None,
        body_target: torch.Tensor | None,
        ctx: StepContext,
    ) -> ProjectionOutcome:
        del body_pos, body_target, ctx
        x_cur = x_current.double()
        x_prop = x_proposed.double()
        normals = self._estimate_contact_normals(x_cur)
        min_d0, _, _ = self._min_signed_distances_f64(x_cur)
        safe_floor = max((1.0 - self.dat_gamma) * max(min_d0, 1e-7), 5e-6)

        # Fast path: accept full step if safe at endpoints & midpoint (no tunneling)
        x_mid = 0.5 * (x_cur + x_prop)
        if self._is_safe_state_f64(x_prop, safe_floor) and self._is_safe_state_f64(x_mid, 0.5 * safe_floor):
            return ProjectionOutcome(
                positions=x_prop.to(x_current.dtype),
                body_positions=None,
                needs_refresh=False,
                clipped_mask=torch.zeros(self.num_nodes, dtype=torch.bool, device=self.device),
                contact_normals=normals.to(x_current.dtype),
            )

        # Binary search largest safe step alpha along proposed step (rigid-consistent on ABD!)
        dx = x_prop - x_cur
        lo, hi = 0.0, 1.0
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            x_try = x_cur + mid * dx
            if self._is_safe_state_f64(x_try, safe_floor) and self._is_safe_state_f64(0.5 * (x_cur + x_try), 0.5 * safe_floor):
                lo = mid
            else:
                hi = mid

        x_out = x_cur + lo * dx

        # Anti-locking fallback (PROB-001): if scalar alpha < 0.25, project out approaching normal
        # translation on each ABD body so tangential sliding & pivoting do not Zeno-lock!
        if lo < 0.25:
            dx_slide = dx.clone()
            for bid in range(self.n_bodies):
                n_b = normals[4 * bid]
                if float(n_b.norm().item()) > 0.5:
                    sl = slice(4 * bid, 4 * bid + 4)
                    # Remove only approaching normal component of COM translation, keep tangential & rotation
                    dc = dx_slide[4 * bid]
                    vn = float((dc * n_b).sum().item())
                    if vn < 0.0:
                        dx_slide[sl] = dx_slide[sl] - (vn * n_b).unsqueeze(0)
            s_lo, s_hi = 0.0, 1.0
            for _ in range(10):
                mid = 0.5 * (s_lo + s_hi)
                x_try = x_cur + mid * dx_slide
                if self._is_safe_state_f64(x_try, safe_floor):
                    s_lo = mid
                else:
                    s_hi = mid
            if s_lo > lo + 0.05:
                x_out = x_cur + s_lo * dx_slide

        clipped = (x_out - x_prop).norm(dim=-1) > 1e-7
        return ProjectionOutcome(
            positions=x_out.to(x_current.dtype),
            body_positions=None,
            needs_refresh=bool(clipped.any()),
            clipped_mask=clipped,
            contact_normals=normals.to(x_current.dtype),
        )

    @torch.no_grad()
    def audit_penetrations(
        self,
        x_prev: torch.Tensor,
        x_curr: torch.Tensor,
        body_prev: torch.Tensor | None = None,
        body_curr: torch.Tensor | None = None,
    ) -> PenetrationReport:
        del body_prev, body_curr
        x0 = x_prev.double()
        x1 = x_curr.double()
        min_d1, pen1, _ = self._min_signed_distances_f64(x1)
        # Midpoint + quarter-point sweep for tunneling detection
        tun = 0
        for s in (0.25, 0.5, 0.75):
            _, p_mid, _ = self._min_signed_distances_f64((1.0 - s) * x0 + s * x1)
            if p_mid > 0:
                tun += p_mid
        inv_tets = 0
        if self.tet is not None:
            det = tet_deformation_det(x1[self.n_abd :].float(), self.tet.tets, self.tet.dm_inv)
            inv_tets = int((det <= 0.0).sum().item())
        return PenetrationReport(
            body_penetrations=pen1 + inv_tets,
            self_intersections=0,
            tunneling_events=tun,
            min_clearance_m=min_d1,
        )

    @torch.no_grad()
    def contact_force_vector(self, x: torch.Tensor, current: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        del ctx
        x64 = x.detach().to(device=self.device, dtype=torch.float64).requires_grad_(True)
        c64 = current.detach().to(device=self.device, dtype=torch.float64)
        with torch.enable_grad():
            e_c = self._contact_energy_f64(x64, c64)
            g_c = torch.autograd.grad(e_c, x64)[0].detach()
        # Net contact force on the target object body = -sum_{k=0..3} dE_c / dq_{obj,k}
        sl = slice(4 * self.object_body_id, 4 * self.object_body_id + 4)
        return (-g_c[sl].sum(dim=0)).to(torch.float64)

    # -- Full HOI Physical Telemetry for Stage-1 Hard Gates (docs/NEDO_HOI_SPEC.md §4.4) ------

    @torch.no_grad()
    def compute_hoi_telemetry(
        self,
        x_next: torch.Tensor,
        x_curr: torch.Tensor,
        v_curr: torch.Tensor,
        ctx: StepContext,
    ) -> HOIContactTelemetry:
        x64 = x_next.detach().to(device=self.device, dtype=torch.float64)
        c64 = x_curr.detach().to(device=self.device, dtype=torch.float64)
        v64 = v_curr.detach().to(device=self.device, dtype=torch.float64)
        q64 = x64[: self.n_abd]
        cq64 = c64[: self.n_abd]

        min_d, n_pen, _ = self._min_signed_distances_f64(x64)
        nodes = body_nodes(q64)
        nodes_prev = body_nodes(cq64)
        a_cur = affine_matrices(q64, self.abd.lengths, _validate=False)
        a_prev = affine_matrices(cq64, self.abd.lengths, _validate=False)
        eye = torch.eye(3, dtype=torch.float64, device=x64.device)
        ortho_err = (a_cur.transpose(1, 2) @ a_cur - eye).reshape(self.n_bodies, -1).norm(dim=1)
        dets = torch.linalg.det(a_cur)

        # Friction cone & dissipation audit over all active contacts
        max_cone_ratio = 0.0
        min_dissip = 0.0
        eps_f = self.friction_eps * self.dt

        def _audit_contact(sd: torch.Tensor, n_w: torch.Tensor, rel: torch.Tensor, w_area: torch.Tensor, mu: float) -> None:
            nonlocal max_cone_ratio, min_dissip
            if mu <= 0.0 or eps_f <= 0.0:
                return
            active = sd < self.d_hat
            if not bool(active.any()):
                return
            _, load = _ipc_potential_f64(sd[active], self.d_hat, self.contact_k, self.barrier_eps)
            fn = w_area[active] * load
            mask_fn = fn > 1e-9
            if not bool(mask_fn.any()):
                return
            fn = fn[mask_fn]
            n_a = n_w[active][mask_fn]
            r_a = rel[active][mask_fn]
            tan = r_a - (r_a * n_a).sum(dim=-1, keepdim=True) * n_a
            td = tan.norm(dim=-1)
            ratio = (td / eps_f).clamp_max(1.0)
            ft_mag = mu * fn * torch.where(td < eps_f, ratio * (2.0 - ratio), torch.ones_like(ratio))
            cone_r = float((ft_mag / (mu * fn).clamp_min(1e-12)).max().item())
            max_cone_ratio = max(max_cone_ratio, cone_r)
            # Dissipation = (-f_fric) . (-rel_tan) = f_deriv * td >= 0
            dissip = float((ft_mag * td).min().item())
            min_dissip = min(min_dissip, dissip)

        for cp in self.body_pair_contacts:
            for src_b, dst_b in ((cp.body_a, cp.body_b), (cp.body_b, cp.body_a)):
                p_src = self._body_sample_world_f64(q64, src_b)
                p_src_p = self._body_sample_world_f64(cq64, src_b)
                sd, n_w, _, p_cp_loc = obb_signed_distance_f64(
                    p_src, nodes[dst_b, 0], a_cur[dst_b], self.body_half_extents[dst_b]
                )
                p_dst_c = nodes[dst_b, 0].unsqueeze(0) + p_cp_loc @ a_cur[dst_b].transpose(0, 1)
                p_dst_p = nodes_prev[dst_b, 0].unsqueeze(0) + p_cp_loc @ a_prev[dst_b].transpose(0, 1)
                _audit_contact(sd, n_w, (p_src - p_src_p) - (p_dst_c - p_dst_p), 0.5 * self.body_samples_weights[src_b], cp.friction)

        if self.tet is not None and self._tet_contact_tensors:
            xt64 = x64[self.n_abd :]
            ct64 = c64[self.n_abd :]
            for vids, w_area, dst_b, mu in self._tet_contact_tensors:
                sd, n_w, _, p_cp_loc = obb_signed_distance_f64(
                    xt64[vids], nodes[dst_b, 0], a_cur[dst_b], self.body_half_extents[dst_b]
                )
                p_dst_c = nodes[dst_b, 0].unsqueeze(0) + p_cp_loc @ a_cur[dst_b].transpose(0, 1)
                p_dst_p = nodes_prev[dst_b, 0].unsqueeze(0) + p_cp_loc @ a_prev[dst_b].transpose(0, 1)
                _audit_contact(sd, n_w, (xt64[vids] - ct64[vids]) - (p_dst_c - p_dst_p), w_area, mu)

        if self.table_y is not None:
            n_up = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64, device=x64.device)
            for bid in self.table_body_ids:
                p_src = self._body_sample_world_f64(q64, bid)
                p_src_p = self._body_sample_world_f64(cq64, bid)
                _audit_contact(p_src[:, 1] - self.table_y, n_up.expand_as(p_src), p_src - p_src_p, self.body_samples_weights[bid], self.table_friction)

        # d'Alembert dynamic force & torque balance on the object body (from exact total incremental gradient)
        i64 = c64 + self.dt * v64
        x_req = x64.clone().requires_grad_(True)
        with torch.enable_grad():
            e_tot = self._eval_energy_f64_differentiable(x_req, i64, c64, ctx)
            g_tot = torch.autograd.grad(e_tot, x_req)[0].detach()
            e_con = self._contact_energy_f64(x_req, c64)
            g_con = torch.autograd.grad(e_con, x_req)[0].detach()

        ob = self.object_body_id
        sl_ob = slice(4 * ob, 4 * ob + 4)
        # Net residual force = sum_k dE_total / dq_{ob,k} = m*a - m*g - F_contact - F_servo
        f_res_vec = g_tot[sl_ob].sum(dim=0)
        m_ob = float(self.abd.masses[ob].item())
        g_mag = float(self.abd.gravity) if isinstance(self.abd.gravity, (int, float)) else 9.81
        a_com = (nodes[ob, 0] - body_nodes(i64[: self.n_abd])[ob, 0]) / (self.dt * self.dt)
        f_scale = m_ob * g_mag + float((m_ob * a_com).norm().item()) + 1e-6
        dalembert_f = float(f_res_vec.norm().item()) / f_scale

        # Net residual torque about COM: sum_{k=1..3} (q_k - q_0) x g_k
        r_arms = nodes[ob, 1:] - nodes[ob, 0:1]
        tau_res_vec = torch.linalg.cross(r_arms, g_tot[4 * ob + 1 : 4 * ob + 4], dim=-1).sum(dim=0)
        tau_scale = f_scale * max(self.object_char_size_m, 1e-2) + 1e-6
        dalembert_tau = float(tau_res_vec.norm().item()) / tau_scale

        f_con_obj = (-g_con[sl_ob].sum(dim=0)).cpu().numpy()
        tau_con_obj = (-torch.linalg.cross(r_arms, g_con[4 * ob + 1 : 4 * ob + 4], dim=-1).sum(dim=0)).cpu().numpy()

        # Joint drifts & limit violations
        targets = (
            ctx.body_curr.to(device=x64.device, dtype=torch.float64)
            if ctx.body_curr is not None
            else self._servo_target_fn(self.dt).to(device=x64.device, dtype=torch.float64)
        )
        drift_max_mm = 0.0
        for jnt in self.abd.joints:
            d_j = jnt.drift(q64, self.abd.lengths, x_vertices=x64[self.n_abd :] if self.tet is not None else None)
            if d_j is not None and d_j.numel() > 0:
                drift_max_mm = max(drift_max_mm, float(d_j.max().item()) * 1000.0)
        lim_mm = 0.0
        for ps in self.prismatic_servos:
            diag = ps.diagnostics(q64, self.abd.lengths, targets)
            drift_max_mm = max(drift_max_mm, diag["trans_drift_mm"])
            lim_mm = max(lim_mm, diag["limit_viol_mm"])
        lim_deg = 0.0
        for ws in self.wrist_servos:
            diag = ws.diagnostics(q64, self.abd.lengths)
            lim_deg = max(lim_deg, diag["limit_viol_deg"])

        inv_tets = 0
        if self.tet is not None:
            det_t = tet_deformation_det(x64[self.n_abd :].float(), self.tet.tets, self.tet.dm_inv)
            inv_tets = int((det_t <= 0.0).sum().item())

        return HOIContactTelemetry(
            min_clearance_m=min_d,
            penetrations=n_pen,
            max_friction_cone_ratio=max_cone_ratio,
            min_friction_dissipation=min_dissip,
            net_contact_force_obj=f_con_obj,
            net_contact_torque_obj=tau_con_obj,
            dalembert_force_res=dalembert_f,
            dalembert_torque_res=dalembert_tau,
            abd_ortho_err_max=float(ortho_err.max().item()),
            abd_det_min=float(dets.min().item()),
            joint_drift_max_mm=drift_max_mm,
            joint_limit_viol_max_deg=lim_deg,
            joint_limit_viol_max_mm=lim_mm,
            inverted_tets=inv_tets,
        )

    def object_pose_6d(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(center (3,), rotation (3, 3) in SO(3))` of the primary object ABD body."""
        q64 = x[: self.n_abd].double()
        c = body_nodes(q64)[self.object_body_id, 0]
        a = affine_matrices(q64, self.abd.lengths, _validate=False)[self.object_body_id]
        u, _, vh = torch.linalg.svd(a)
        r = u @ vh
        if float(torch.linalg.det(r).item()) < 0.0:
            u[:, -1] = -u[:, -1]
            r = u @ vh
        return c, r

    def macroscopic_metrics(
        self,
        x_traj: torch.Tensor,
        body_traj: torch.Tensor | None = None,
        x_ref_traj: torch.Tensor | None = None,
    ) -> dict[str, float]:
        del body_traj
        c0, r0 = self.object_pose_6d(x_traj[0])
        cf, rf = self.object_pose_6d(x_traj[-1])
        com_ys = [float(self.object_pose_6d(x_traj[t])[0][1].item()) for t in range(len(x_traj))]
        out: dict[str, float] = {
            "obj_lift_mm": (float(cf[1].item()) - float(c0[1].item())) * 1000.0,
            "obj_peak_lift_mm": (max(com_ys) - float(c0[1].item())) * 1000.0,
            "obj_horiz_disp_mm": float((cf[[0, 2]] - c0[[0, 2]]).norm().item()) * 1000.0,
            "obj_net_rot_deg": _so3_angle_deg(rf, r0),
        }
        if x_ref_traj is not None:
            t_cmp = min(len(x_traj), len(x_ref_traj))
            pos_errs = []
            rot_errs = []
            for t in range(t_cmp):
                ct, rt = self.object_pose_6d(x_traj[t])
                cr, rr = self.object_pose_6d(x_ref_traj[t])
                pos_errs.append(float((ct - cr).norm().item()) * 1000.0)
                rot_errs.append(_so3_angle_deg(rt, rr))
            out["obj_pos_err_max_mm"] = max(pos_errs)
            out["obj_pos_err_rms_mm"] = float(np.sqrt(np.mean(np.square(pos_errs))))
            out["obj_rot_err_max_deg"] = max(rot_errs)
            out["rot_err_vs_ref_deg"] = max(rot_errs)
        return out


def _so3_angle_deg(r_a: torch.Tensor, r_b: torch.Tensor) -> float:
    rel = r_a @ r_b.transpose(-1, -2)
    tr = float(rel.diagonal().sum().item())
    cos_th = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
    return math.degrees(math.acos(cos_th))
