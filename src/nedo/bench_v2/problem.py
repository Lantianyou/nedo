"""Unified Single-Assembly BenchProblem interface for NeDO V2 bench.

Wraps NeDO's canonical physics modules (CoupledSystem, Cloth/Energy/DAT/BodyDAT,
and codim-2 RodSystem + EE IPC/DAT) behind one uniform API so learned networks,
classical baselines (PCG, Damped Newton-CCD), and the float64 reference certifier
all operate on the EXACT SAME energy contract.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch

from ..collision.body import BodyContactQuery
from ..collision.dat import DAT
from ..collision.hash import Detector
from ..collision.joint import BodyDAT, JointBodyConfig
from ..collision.topology import contact_filter_keys
from ..config import SolverConfig
from ..energy.cloth_hessian import add_contact_hessian6, cloth_block_hessian6
from ..energy.contact import CONTACT_MODEL_IDS
from ..energy.physical import Energy
from ..model import Model
from ..physics.coupled import CoupledSystem, _cloth_energy_f64, _rod_energy_f64
from ..physics.rod import RodSystem
from ..state import BodyContact, ContactPairs, ContactPlanes, ContactSnapshot
from .manifest import SceneManifest
from .penetration import (
    PenetrationReport,
    count_box_penetrations,
    count_layer_order_inversions,
    count_rod_cross_tunneling,
    count_slab_tunneling,
)


@dataclass
class FrameControl:
    body_prev: torch.Tensor | None = None
    body_next: torch.Tensor | None = None
    pin_targets: torch.Tensor | None = None


@dataclass
class StepContext:
    """Per-step collision & body-plane state shared across iterations within one frame."""

    body_prev: torch.Tensor | None = None
    body_curr: torch.Tensor | None = None
    body_contact: ContactPlanes | BodyContact | None = None
    collision_snapshot: ContactSnapshot | None = None
    cross_pairs: ContactPairs | None = None
    body_dat: BodyDAT | None = None
    prev_faces: torch.Tensor | None = None
    contact_normals: torch.Tensor | None = None  # (N, 3) float32 unit normals for DAT waste split


@dataclass(frozen=True)
class ProjectionOutcome:
    positions: torch.Tensor
    body_positions: torch.Tensor | None
    needs_refresh: bool
    clipped_mask: torch.Tensor           # (N,) bool
    contact_normals: torch.Tensor        # (N, 3) float32 unit normals at clipped/contact vertices


# ---------------------------------------------------------------------------
# Exact float64 IPC contact + friction helpers (matching src/nedo/energy/contact.py)
# ---------------------------------------------------------------------------


def _ipc_potential_f64(distance: torch.Tensor, radius: float, stiffness: float, barrier_eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact float64 port of `src/nedo/energy/contact.py:ipc_contact_potential`."""
    if stiffness <= 0.0 or radius <= 0.0:
        z = torch.zeros_like(distance)
        return z, z
    d_min = barrier_eps * radius
    coeff = stiffness / 3.0
    active = distance < radius
    in_log = active & (distance >= d_min)
    in_ext = active & (distance < d_min)

    d_safe = torch.where(in_log, distance, torch.full_like(distance, max(d_min, 1e-12)))
    pen = radius - d_safe
    neg_log = -torch.log(d_safe / radius)
    val_log = coeff * pen * pen * neg_log
    load_log = coeff * (2.0 * pen * neg_log + (pen * pen) / d_safe)

    pen_m = radius - d_min
    neg_log_m = -math.log(barrier_eps)
    v0 = coeff * pen_m * pen_m * neg_log_m
    l0 = coeff * (2.0 * pen_m * neg_log_m + (pen_m * pen_m) / d_min)
    k0 = coeff * (2.0 * neg_log_m + 4.0 * pen_m / d_min + (pen_m * pen_m) / (d_min * d_min))
    delta = d_min - distance
    val_ext = v0 + l0 * delta + 0.5 * k0 * delta * delta
    load_ext = l0 + k0 * delta

    val = torch.where(in_log, val_log, torch.where(in_ext, val_ext, torch.zeros_like(distance)))
    load = torch.where(in_log, load_log, torch.where(in_ext, load_ext, torch.zeros_like(distance)))
    return val, load


def _cubic_potential_f64(distance: torch.Tensor, radius: float, stiffness: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact float64 port of `src/nedo/energy/contact.py:contact_potential`."""
    if stiffness <= 0.0 or radius <= 0.0:
        z = torch.zeros_like(distance)
        return z, z
    pen = (radius - distance).clamp_min(0.0)
    load = stiffness * (pen / radius) * pen
    val = load * pen / 3.0
    return val, load


def _friction_work_f64(
    relative: torch.Tensor,
    normal: torch.Tensor,
    load: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    """Exact float64 port of `src/nedo/energy/contact.py:friction_work` (energy only; autograd differentiates)."""
    if epsilon <= 0.0:
        return torch.zeros_like(load)
    tangent = relative - (relative * normal).sum(dim=-1, keepdim=True) * normal
    dist2 = (tangent * tangent).sum(dim=-1)
    pos = dist2 > 1e-24
    dist = torch.sqrt(torch.where(pos, dist2, torch.ones_like(dist2)))
    dist = torch.where(pos, dist, torch.zeros_like(dist))
    val_slip = load * (dist - epsilon / 3.0)
    # Express quadratic term directly via `dist2` so the exact C^2 stick Hessian (2*load/eps) survives at dist2 == 0
    val_stick = load * (dist2 / epsilon) * (1.0 - dist / (3.0 * epsilon))
    return torch.where(dist < epsilon, val_stick, val_slip)


def _triangle_closest_bary_f64(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Exact float64 barycentric coordinates `(M, 3)` of closest point on triangle `(a, b, c)` to `p`."""
    # Detach barycentric selection (matching Warp kernel's frozen closest-point weights) or compute exact:
    ab = b - a
    ac = c - a
    normal = torch.linalg.cross(ab, ac, dim=-1)
    area_sq = (normal * normal).sum(dim=-1)
    safe_area = area_sq.clamp_min(1e-24)
    v = (torch.linalg.cross(p - a, ac, dim=-1) * normal).sum(dim=-1) / safe_area
    w = (torch.linalg.cross(ab, p - a, dim=-1) * normal).sum(dim=-1) / safe_area
    u = 1.0 - v - w
    interior = (area_sq > 0.0) & (u >= 0.0) & (v >= 0.0) & (w >= 0.0)

    bary = torch.stack((u, v, w), dim=-1)
    verts = torch.stack((a, b, c), dim=1)  # (M, 3, 3)
    best_d2 = ((p - a) ** 2).sum(dim=-1)
    best_bary = torch.zeros_like(bary)
    best_bary[:, 0] = 1.0
    for i in range(3):
        j = (i + 1) % 3
        vi = verts[:, i]
        vj = verts[:, j]
        edge = vj - vi
        l2 = (edge * edge).sum(dim=-1)
        t = ((p - vi) * edge).sum(dim=-1) / l2.clamp_min(1e-24)
        t = torch.where(l2 > 0.0, t.clamp(0.0, 1.0), torch.zeros_like(t))
        pt = vi + t[:, None] * edge
        d2 = ((p - pt) ** 2).sum(dim=-1)
        better = d2 < best_d2
        best_d2 = torch.where(better, d2, best_d2)
        cand = torch.zeros_like(bary)
        cand[:, i] = 1.0 - t
        cand[:, j] = t
        best_bary = torch.where(better[:, None], cand, best_bary)
    return torch.where(interior[:, None], bary, best_bary)


def _segment_closest_params_f64(
    a0: torch.Tensor,
    a1: torch.Tensor,
    b0: torch.Tensor,
    b1: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized float64 exact closest-point parameters `(s, t)` on segments `[a0, a1]` and `[b0, b1]`.

    Evaluates all 4 boundary segment-endpoint projections plus the interior skew-line solution
    so parallel, coplanar, and staggered edge pairs remain strictly continuous with zero `1/D` jump.
    """
    u = a1 - a0
    v = b1 - b0
    w = a0 - b0
    a = (u * u).sum(dim=-1)
    b = (u * v).sum(dim=-1)
    c = (v * v).sum(dim=-1)
    d = (u * w).sum(dim=-1)
    e = (v * w).sum(dim=-1)
    D = a * c - b * b

    safe_a = a.clamp_min(1e-24)
    safe_c = c.clamp_min(1e-24)
    zero = torch.zeros_like(a)
    one = torch.ones_like(a)

    def _dist2(s_c: torch.Tensor, t_c: torch.Tensor) -> torch.Tensor:
        diff = w + s_c[:, None] * u - t_c[:, None] * v
        return (diff * diff).sum(dim=-1)

    # 4 boundary faces of [0, 1]^2 (exact for all parallel / staggered / endpoint cases)
    t1 = torch.where(c > 0.0, (e / safe_c).clamp(0.0, 1.0), zero)
    s_best, t_best = zero, t1
    d2_best = _dist2(s_best, t_best)

    t2 = torch.where(c > 0.0, ((e + b) / safe_c).clamp(0.0, 1.0), zero)
    d2_2 = _dist2(one, t2)
    m2 = d2_2 < d2_best
    s_best = torch.where(m2, one, s_best)
    t_best = torch.where(m2, t2, t_best)
    d2_best = torch.where(m2, d2_2, d2_best)

    s3 = torch.where(a > 0.0, (-d / safe_a).clamp(0.0, 1.0), zero)
    d2_3 = _dist2(s3, zero)
    m3 = d2_3 < d2_best
    s_best = torch.where(m3, s3, s_best)
    t_best = torch.where(m3, zero, t_best)
    d2_best = torch.where(m3, d2_3, d2_best)

    s4 = torch.where(a > 0.0, ((b - d) / safe_a).clamp(0.0, 1.0), zero)
    d2_4 = _dist2(s4, one)
    m4 = d2_4 < d2_best
    s_best = torch.where(m4, s4, s_best)
    t_best = torch.where(m4, one, t_best)
    d2_best = torch.where(m4, d2_4, d2_best)

    # Interior skew-line minimum (strictly inside (0, 1)^2 and non-parallel)
    non_par = D > 1e-18 * (a * c).clamp_min(1e-24)
    safe_D = torch.where(non_par, D, one)
    s0 = (b * e - c * d) / safe_D
    t0 = (a * e - b * d) / safe_D
    valid0 = non_par & (s0 > 0.0) & (s0 < 1.0) & (t0 > 0.0) & (t0 < 1.0)
    s0_safe = torch.where(valid0, s0, s_best)
    t0_safe = torch.where(valid0, t0, t_best)
    d2_0 = _dist2(s0_safe, t0_safe)
    m0 = valid0 & (d2_0 < d2_best)
    sc = torch.where(m0, s0_safe, s_best)
    tc = torch.where(m0, t0_safe, t_best)
    return sc, tc


def _ee_contact_eval_f32(
    x: torch.Tensor,
    current: torch.Tensor,
    edges: torch.Tensor,
    edge_a: torch.Tensor,
    edge_b: torch.Tensor,
    *,
    radius: float,
    stiffness: float,
    barrier_eps: float,
    friction: float,
    friction_eps: float,
    dt: float,
    need_energy: bool,
    need_grad: bool,
    need_hess: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """Vectorized exact C^2 IPC EE contact energy, gradient, 3x3 SPD Hessian, net force, and vertex normals."""
    nv = len(x)
    device = x.device
    e_out = x.new_zeros(()) if need_energy else None
    g_out = x.new_zeros((nv, 3)) if need_grad else None
    h_out = x.new_zeros((nv, 6)) if need_hess else None
    net_force = torch.zeros(3, dtype=torch.float64, device=device)
    v_normals = x.new_zeros((nv, 3))

    if edge_a.numel() == 0 or stiffness <= 0.0:
        return e_out, g_out, h_out, net_force, v_normals

    ea_i = edge_a.long()
    eb_i = edge_b.long()
    a0_id, a1_id = edges[ea_i, 0], edges[ea_i, 1]
    b0_id, b1_id = edges[eb_i, 0], edges[eb_i, 1]

    x64 = x.double()
    c64 = current.double()
    a0, a1 = x64[a0_id], x64[a1_id]
    b0, b1 = x64[b0_id], x64[b1_id]
    s, t = _segment_closest_params_f64(a0, a1, b0, b1)
    pa = a0 + s[:, None] * (a1 - a0)
    pb = b0 + t[:, None] * (b1 - b0)
    sep = pa - pb
    dist2 = (sep * sep).sum(dim=-1)
    dist = torch.sqrt(dist2.clamp_min(1e-24))
    active = dist < radius
    if not bool(active.any()):
        return e_out, g_out, h_out, net_force, v_normals

    a0_id, a1_id = a0_id[active], a1_id[active]
    b0_id, b1_id = b0_id[active], b1_id[active]
    s, t = s[active], t[active]
    sep, dist = sep[active], dist[active]
    normal = sep / dist.clamp_min(1e-12)[:, None]

    val, load = _ipc_potential_f64(dist, radius, stiffness, barrier_eps)
    # Normal stiffness k_eff = d^2 V / d d^2
    d_min = barrier_eps * radius
    coeff = stiffness / 3.0
    d_eff = dist.clamp_min(d_min)
    pen = radius - d_eff
    neg_log = -torch.log(d_eff / radius)
    k_eff = coeff * (2.0 * neg_log + 4.0 * pen / d_eff + (pen * pen) / (d_eff * d_eff))

    weights = torch.stack((1.0 - s, s, t - 1.0, -t), dim=-1)  # (M, 4)
    ids = torch.stack((a0_id, a1_id, b0_id, b1_id), dim=-1)    # (M, 4)

    # Friction term (matching src/nedo/energy/contact.py:friction_work)
    f_val = torch.zeros_like(val)
    f_grad = torch.zeros_like(normal)
    eps_f = friction_eps * dt
    if friction > 0.0 and eps_f > 0.0:
        slip = (
            weights[:, 0:1] * (x64[a0_id] - c64[a0_id])
            + weights[:, 1:2] * (x64[a1_id] - c64[a1_id])
            + weights[:, 2:3] * (x64[b0_id] - c64[b0_id])
            + weights[:, 3:4] * (x64[b1_id] - c64[b1_id])
        )
        tan = slip - (slip * normal).sum(dim=-1, keepdim=True) * normal
        tdist = torch.sqrt((tan * tan).sum(dim=-1).clamp_min(1e-24))
        t_pos = (tan * tan).sum(dim=-1) > 1e-24
        ratio = (tdist / eps_f).clamp_max(1.0)
        fload = friction * load
        f_val = torch.where(
            tdist < eps_f,
            fload * tdist * ratio * (1.0 - ratio / 3.0),
            fload * (tdist - eps_f / 3.0),
        )
        f_deriv = torch.where(tdist < eps_f, fload * ratio * (2.0 - ratio), fload)
        tdir = torch.where(t_pos[:, None], tan / tdist[:, None], torch.zeros_like(tan))
        f_grad = f_deriv[:, None] * tdir
        f_grad = f_grad - (f_grad * normal).sum(dim=-1, keepdim=True) * normal

    pair_force = f_grad - load[:, None] * normal  # (M, 3), applied with weights[c]
    # Net normal contact force magnitude vector on rod A (for jitter telemetry)
    net_force = (load[:, None] * normal).sum(dim=0)

    if e_out is not None:
        e_out = (val + f_val).sum().to(x.dtype)

    if g_out is not None:
        g64 = torch.zeros((nv, 3), dtype=torch.float64, device=device)
        for c_idx in range(4):
            g64.index_add_(0, ids[:, c_idx], weights[:, c_idx : c_idx + 1] * pair_force)
        g_out = g64.to(x.dtype)

    if h_out is not None:
        h64 = torch.zeros((nv, 6), dtype=torch.float64, device=device)
        nx, ny, nz = normal[:, 0], normal[:, 1], normal[:, 2]
        outer = torch.stack((nx * nx, ny * ny, nz * nz, nx * ny, nx * nz, ny * nz), dim=-1)
        for c_idx in range(4):
            w2 = (weights[:, c_idx] * weights[:, c_idx]) * k_eff
            h64.index_add_(0, ids[:, c_idx], w2[:, None] * outer)
        h_out = h64.to(x.dtype)

    # Accumulate weighted contact normals per vertex for DAT waste decomposition
    n_acc = torch.zeros((nv, 3), dtype=torch.float64, device=device)
    for c_idx in range(4):
        sign = 1.0 if c_idx < 2 else -1.0
        n_acc.index_add_(0, ids[:, c_idx], (sign * load)[:, None] * normal)
    n_norm = n_acc.norm(dim=-1, keepdim=True)
    v_normals = torch.where(n_norm > 1e-12, n_acc / n_norm.clamp_min(1e-12), torch.zeros_like(n_acc)).to(x.dtype)
    return e_out, g_out, h_out, net_force, v_normals


# ---------------------------------------------------------------------------
# Base BenchProblem
# ---------------------------------------------------------------------------


class BenchProblem:
    """Unified problem wrapper for NeDO V2 benchmark scenes."""

    def __init__(
        self,
        *,
        manifest: SceneManifest,
        device: torch.device,
        initial_positions: torch.Tensor,
        initial_velocity: torch.Tensor,
        pinned: torch.Tensor,
        inertia_diag: torch.Tensor,
        adjacency: torch.Tensor,
        d_hat: float = 0.0,
    ) -> None:
        self.manifest = manifest
        self.device = torch.device(device)
        self.initial_positions = initial_positions.to(device=self.device, dtype=torch.float32).contiguous()
        self.initial_velocity = initial_velocity.to(device=self.device, dtype=torch.float32).contiguous()
        self.pinned = pinned.to(device=self.device, dtype=torch.bool).contiguous()
        self.inertia_diag = inertia_diag.to(device=self.device, dtype=torch.float32).contiguous()
        self.adjacency = adjacency.to(device=self.device, dtype=torch.int64).contiguous()
        self.num_nodes = int(len(self.initial_positions))
        self.dt = float(manifest.dt)
        self.dat_enabled = bool(manifest.dat_enabled)
        self.energy_contract = str(manifest.energy_contract)
        self.d_hat = float(d_hat)

    def initial_body(self) -> torch.Tensor | None:
        return None

    def control_at(self, frame: int) -> FrameControl:
        del frame
        return FrameControl()

    def predict(self, x: torch.Tensor, v: torch.Tensor, ctrl: FrameControl) -> torch.Tensor:
        inertial = x + self.dt * v
        if ctrl.pin_targets is not None and bool(self.pinned.any()):
            inertial = inertial.clone()
            inertial[self.pinned] = ctrl.pin_targets.to(device=inertial.device, dtype=inertial.dtype)
        return inertial

    def prepare_step(self, x: torch.Tensor, body_pos: torch.Tensor | None, ctrl: FrameControl) -> StepContext:
        del x, body_pos, ctrl
        return StepContext()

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
        raise NotImplementedError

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
        raise NotImplementedError

    def project_dat(
        self,
        x_proposed: torch.Tensor,
        x_current: torch.Tensor,
        body_pos: torch.Tensor | None,
        body_target: torch.Tensor | None,
        ctx: StepContext,
    ) -> ProjectionOutcome:
        del x_current, body_target, ctx
        return ProjectionOutcome(
            positions=x_proposed,
            body_positions=body_pos,
            needs_refresh=False,
            clipped_mask=torch.zeros(self.num_nodes, dtype=torch.bool, device=x_proposed.device),
            contact_normals=torch.zeros_like(x_proposed),
        )

    def audit_penetrations(
        self,
        x_prev: torch.Tensor,
        x_curr: torch.Tensor,
        body_prev: torch.Tensor | None = None,
        body_curr: torch.Tensor | None = None,
    ) -> PenetrationReport:
        del x_prev, x_curr, body_prev, body_curr
        return PenetrationReport(0, 0, 0, float("inf"))

    def contact_force_vector(self, x: torch.Tensor, current: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        del x, current, ctx
        return torch.zeros(3, dtype=torch.float64, device=self.device)

    def macroscopic_metrics(
        self,
        x_traj: torch.Tensor,
        body_traj: torch.Tensor | None,
        x_ref_traj: torch.Tensor | None,
    ) -> dict[str, float]:
        del x_traj, body_traj, x_ref_traj
        return {}


# ---------------------------------------------------------------------------
# 1. CoupledSmoothProblem (wraps CoupledSystem)
# ---------------------------------------------------------------------------


class CoupledSmoothProblem(BenchProblem):
    """Smooth multi-physics problem backed by `nedo.physics.coupled.CoupledSystem`."""

    def __init__(
        self,
        *,
        manifest: SceneManifest,
        system: CoupledSystem,
        pins_fn: Callable[[float], torch.Tensor | None] | None = None,
        rot_builder: Callable[[np.ndarray], CoupledSmoothProblem] | None = None,
    ) -> None:
        super().__init__(
            manifest=manifest,
            device=system.device,
            initial_positions=system.initial_positions,
            initial_velocity=system.initial_velocity,
            pinned=system.pinned,
            inertia_diag=system.inertia_diag,
            adjacency=system.adjacency,
            d_hat=0.0,
        )
        self.system = system
        self._pins_fn = pins_fn
        self._rot_builder = rot_builder

    def control_at(self, frame: int) -> FrameControl:
        if self._pins_fn is not None:
            t_next = (frame + 1) * self.dt
            return FrameControl(pin_targets=self._pins_fn(t_next))
        if bool(self.pinned.any()):
            return FrameControl(pin_targets=self.initial_positions[self.pinned].clone())
        return FrameControl()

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
        del ctx
        return self.system.eval_all(
            x, inertial, current, need_energy=need_energy, need_grad=need_grad, need_hess=need_hess
        )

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
        del ctx
        return self.system.eval_f64(
            x, inertial, current, need_grad=need_grad, need_hess_diag=need_hess_diag
        )

    def rotated_copy(self, rot_matrix: np.ndarray) -> CoupledSmoothProblem:
        if self._rot_builder is None:
            raise RuntimeError(f"Scene {self.manifest.scene_id} does not support SE(3) rotation copy")
        return self._rot_builder(rot_matrix)

    def macroscopic_metrics(
        self,
        x_traj: torch.Tensor,
        body_traj: torch.Tensor | None,
        x_ref_traj: torch.Tensor | None,
    ) -> dict[str, float]:
        del body_traj
        out: dict[str, float] = {}
        if self.manifest.scene_id == "canary_equilibrium":
            drift = (x_traj - x_traj[0:1]).norm(dim=-1)
            out["eq_drift_max_mm"] = float(drift.max().item()) * 1000.0
            out["eq_drift_end_mm"] = float(drift[-1].max().item()) * 1000.0
        elif self.manifest.scene_id == "spec_hetero_beam":
            # Tip vertical deflection (nodes at max x)
            x0 = x_traj[0]
            tip_mask = x0[:, 0] >= x0[:, 0].max() - 1e-4
            tip_dy = float((x_traj[-1, tip_mask, 1] - x0[tip_mask, 1]).mean().item()) * 1000.0
            out["tip_deflection_mm"] = tip_dy
            if x_ref_traj is not None:
                ref_dy = float((x_ref_traj[-1, tip_mask, 1] - x_ref_traj[0, tip_mask, 1]).mean().item()) * 1000.0
                out["tip_deflection_ref_mm"] = ref_dy
                out["tip_deflection_err_mm"] = abs(tip_dy - ref_dy)
        return out


# ---------------------------------------------------------------------------
# 2. ClothIPCProblem (wraps Model + Energy + DAT / BodyDAT + exact f64 IPC)
# ---------------------------------------------------------------------------


class ClothIPCProblem(BenchProblem):
    """Cloth + rigid collider IPC problem with exact DAT/BodyDAT and float64 parity."""

    def __init__(
        self,
        *,
        manifest: SceneManifest,
        model: Model,
        solver_config: SolverConfig,
        body_faces: torch.Tensor | None = None,
        body_at: Callable[[float], torch.Tensor] | None = None,
        pins_at: Callable[[float], torch.Tensor] | None = None,
        rigid_boxes_fn: Callable[[torch.Tensor], list[tuple[np.ndarray, np.ndarray]]] | None = None,
        slabs_fn: Callable[[torch.Tensor], list[tuple[int, float, float]]] | None = None,
        layer_slices: list[slice] | None = None,
        rigid_component_slices: list[slice] | None = None,
        moving_body: bool = False,
        initial_positions: torch.Tensor | None = None,
        initial_velocity: torch.Tensor | None = None,
    ) -> None:
        device = model.rest.device
        x0 = model.rest.clone() if initial_positions is None else initial_positions.to(device=device, dtype=torch.float32)
        v0 = torch.zeros_like(x0) if initial_velocity is None else initial_velocity.to(device=device, dtype=torch.float32)
        loops = torch.arange(len(x0), device=device, dtype=torch.int64).expand(2, -1)
        g_edges = model.edges.to(torch.int64)
        adj = torch.cat((g_edges.T, g_edges.T.flip(0), loops), dim=1)
        inertia_diag = (model.vertex_mass / (float(model.config.dt) ** 2)).to(torch.float32)

        super().__init__(
            manifest=manifest,
            device=device,
            initial_positions=x0,
            initial_velocity=v0,
            pinned=model.pinned,
            inertia_diag=inertia_diag,
            adjacency=adj,
            d_hat=float(model.config.cloth_contact_radius),
        )
        self.model = model
        self.solver_config = solver_config
        self.energy = Energy(model, solver_config)
        self.body_faces = body_faces.to(device=device, dtype=torch.long) if body_faces is not None else None
        self._body_at = body_at
        self._pins_at = pins_at
        self._rigid_boxes_fn = rigid_boxes_fn
        self._slabs_fn = slabs_fn
        self.layer_slices = layer_slices or []
        self.rigid_component_slices = rigid_component_slices or []
        self.moving_body = bool(moving_body)

        self.body_query = (
            BodyContactQuery(self.body_faces)
            if (self.body_faces is not None and len(self.body_faces) > 0)
            else None
        )
        self.detector = Detector(model, solver_config)
        self.dat = DAT(model, query_radius=solver_config.query_radius, gamma=solver_config.dat_gamma)
        self.body_max_dist = max(0.015, 4.0 * max(model.config.body_contact_radius, model.config.cloth_contact_radius))
        self._joint_cfg = JointBodyConfig(refresh_interval=1, self_contact=False, pair_contact_stiffness=0.0)
        self._empty_pairs = ContactPairs(
            *(torch.empty(0, dtype=torch.int32, device=device) for _ in range(4))
        )

        # Hard invariant check on construction: init_penetrations MUST be 0!
        b0 = self.initial_body()
        rep0 = self.audit_penetrations(self.initial_positions, self.initial_positions, b0, b0)
        if rep0.total_violations > 0:
            raise AssertionError(
                f"Scene {manifest.scene_id} failed hard init_penetrations==0 invariant: {rep0}"
            )

    def initial_body(self) -> torch.Tensor | None:
        if self._body_at is None:
            return None
        return self._body_at(0.0).to(device=self.device, dtype=torch.float32).clone()

    def control_at(self, frame: int) -> FrameControl:
        t_cur = frame * self.dt
        t_nxt = (frame + 1) * self.dt
        b_prev = self._body_at(t_cur).to(device=self.device, dtype=torch.float32) if self._body_at is not None else None
        b_next = self._body_at(t_nxt).to(device=self.device, dtype=torch.float32) if self._body_at is not None else None
        pins = self._pins_at(t_nxt).to(device=self.device, dtype=torch.float32) if self._pins_at is not None else None
        if pins is None and bool(self.pinned.any()):
            pins = self.initial_positions[self.pinned].clone()
        return FrameControl(body_prev=b_prev, body_next=b_next, pin_targets=pins)

    def _query_body_contact(
        self,
        x: torch.Tensor,
        body_curr: torch.Tensor,
        body_prev: torch.Tensor,
        ctx: StepContext,
        *,
        refit: bool = True,
    ) -> ContactPlanes | BodyContact | None:
        if self.body_query is None:
            return None
        if ctx.body_contact is None:
            ctx.body_contact = self.body_query.allocate_planes(self.num_nodes, self.device)
            n_comp = len(self.body_query.components)
            shape = (self.num_nodes,) if n_comp == 1 else (self.num_nodes, n_comp)
            ctx.prev_faces = torch.full(shape, -1, dtype=torch.int32, device=self.device)
        self.body_query.query_into(
            x.float(),
            body_curr.float(),
            body_prev.float(),
            ctx.body_contact,
            max_dist=self.body_max_dist,
            cull_radius=self.body_max_dist,
            prev_faces=ctx.prev_faces,
            refit=refit,
        )
        return ctx.body_contact

    @torch.no_grad()
    def prepare_step(self, x: torch.Tensor, body_pos: torch.Tensor | None, ctrl: FrameControl) -> StepContext:
        ctx = StepContext()
        b_prev = body_pos.clone() if body_pos is not None else ctrl.body_prev
        if self.body_faces is not None and b_prev is not None:
            # Always use JointBody/BodyDAT when rigid colliders are present so cloth-body
            # truncation is strictly intersection-free (both static walls and moving plates).
            b_init = b_prev.clone()
            bdat = BodyDAT(self.model, b_init, self.body_faces, self.solver_config, self._joint_cfg)
            bdat.detect(bdat.pack(x.float(), b_init))
            ctx.body_dat = bdat
            ctx.body_prev = b_prev.clone()
            ctx.body_curr = b_init
            ctx.collision_snapshot = bdat.cloth_snapshot
            ctx.cross_pairs = bdat.cross_pairs
            ctx.body_contact = self._query_body_contact(x, b_init, b_prev, ctx, refit=True)
        else:
            pairs = self.detector.detect(x.float(), self.solver_config.query_radius, capture=False)
            ctx.collision_snapshot = ContactSnapshot(x.float().clone(), pairs)
        ctx.contact_normals = self._compute_contact_normals(x, ctx)
        return ctx

    def _compute_contact_normals(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        """Compute per-vertex unit contact normal from active body planes & self-contact pairs."""
        n_acc = torch.zeros((self.num_nodes, 3), dtype=torch.float32, device=self.device)
        if ctx.body_contact is not None:
            pts = ctx.body_contact.collision_points  # (N, C, 3)
            nrm = ctx.body_contact.collision_normals  # (N, C, 3)
            gap = ((x[:, None, :] - pts) * nrm).sum(dim=-1)  # (N, C)
            w = (2.0 * self.model.config.body_contact_radius - gap).clamp_min(0.0)
            n_acc = n_acc + (w[:, :, None] * nrm).sum(dim=1)
        norm = n_acc.norm(dim=-1, keepdim=True)
        return torch.where(norm > 1e-8, n_acc / norm.clamp_min(1e-8), torch.zeros_like(n_acc))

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
        pairs = ctx.collision_snapshot.contacts if ctx.collision_snapshot is not None else self._empty_pairs

        e_out = None
        if need_energy:
            e_out, _ = self.energy.evaluate(x32, i32, c32, ctx.body_contact, cloth_pairs=pairs)

        g_out = None
        if need_grad:
            g_out = self.energy.gradient(x32, i32, c32, ctx.body_contact, cloth_pairs=pairs)

        h_out = None
        if need_hess:
            h6, _ = cloth_block_hessian6(self.model, x32, geometric=False)
            add_contact_hessian6(
                self.model,
                x32,
                h6,
                body_contact=ctx.body_contact,
                cloth_pairs=pairs,
                current=c32,
            )
            h_out = h6

        return e_out, g_out, h_out

    def _eval_energy_f64_differentiable(
        self,
        x64: torch.Tensor,
        i64: torch.Tensor,
        c64: torch.Tensor,
        ctx: StepContext,
        *,
        x_lag: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact float64 differentiable cloth + body IPC + cloth VT/EE IPC + lagged-load friction energy."""
        cfg = self.model.config
        mat = self.model.material
        contact_mode = CONTACT_MODEL_IDS[cfg.contact_model]
        eps_f = float(cfg.friction_eps) * float(cfg.dt)
        x_ref_load = x64.detach() if x_lag is None else x_lag.detach()

        # Base inertia + gravity + triangle stretch + dihedral bend
        energy = _cloth_energy_f64(self.model, x64, i64, ground_y=None, ground_k=0.0)

        # Body contact planes (matching kernels.py:_body_contact_terms)
        if ctx.body_contact is not None and float(cfg.body_contact_stiffness) > 0.0:
            pts = ctx.body_contact.collision_points.to(device=self.device, dtype=torch.float64)
            disp = ctx.body_contact.collision_displacement.to(device=self.device, dtype=torch.float64)
            nrm = ctx.body_contact.collision_normals.to(device=self.device, dtype=torch.float64)
            gap = ((x64[:, None, :] - pts) * nrm).sum(dim=-1)  # (N, C)
            if contact_mode == 1:
                b_val, _ = _ipc_potential_f64(gap, float(cfg.body_contact_radius), float(cfg.body_contact_stiffness), float(cfg.barrier_eps))
            else:
                b_val, _ = _cubic_potential_f64(gap, float(cfg.body_contact_radius), float(cfg.body_contact_stiffness))
            energy = energy + b_val.sum()
            if float(mat.friction) > 0.0 and eps_f > 0.0:
                with torch.no_grad():
                    gap_lag = ((x_ref_load[:, None, :] - pts) * nrm).sum(dim=-1)
                    if contact_mode == 1:
                        _, b_load_lag = _ipc_potential_f64(gap_lag, float(cfg.body_contact_radius), float(cfg.body_contact_stiffness), float(cfg.barrier_eps))
                    else:
                        _, b_load_lag = _cubic_potential_f64(gap_lag, float(cfg.body_contact_radius), float(cfg.body_contact_stiffness))
                rel = (x64 - c64)[:, None, :] - disp
                f_val = _friction_work_f64(rel, nrm, float(mat.friction) * b_load_lag, eps_f)
                energy = energy + f_val.sum()

        # Cloth self-contact VT & EE pairs (matching kernels.py:_resolve_cloth_pair)
        pairs = ctx.collision_snapshot.contacts if ctx.collision_snapshot is not None else None
        cloth_k = float(cfg.cloth_contact_stiffness)
        cloth_r = float(cfg.cloth_contact_radius)
        cloth_mu = float(mat.friction if mat.cloth_friction is None else mat.cloth_friction)
        if pairs is not None and cloth_k > 0.0:
            # VT pairs (exact active-set pre-filter: pairs with dist >= cloth_r have identically 0 E, g, H)
            if pairs.vertex_ids.numel() > 0:
                v_ids = pairs.vertex_ids.long()
                f_ids = pairs.face_ids.long()
                faces = self.model.faces.long()
                i0, i1, i2 = faces[f_ids, 0], faces[f_ids, 1], faces[f_ids, 2]
                with torch.no_grad():
                    x_det = x64.detach()
                    p_d = x_det[v_ids]
                    a_d, b_d, c_d = x_det[i0], x_det[i1], x_det[i2]
                    bary_all = _triangle_closest_bary_f64(a_d, b_d, c_d, p_d)
                    closest_d = bary_all[:, 0:1] * a_d + bary_all[:, 1:2] * b_d + bary_all[:, 2:3] * c_d
                    sep_d = p_d - closest_d
                    keep_vt = (sep_d * sep_d).sum(dim=-1) < (cloth_r * cloth_r)
                    if cloth_mu > 0.0 and eps_f > 0.0 and x_lag is not None:
                        p_l = x_ref_load[v_ids]
                        a_l, b_l, c_l = x_ref_load[i0], x_ref_load[i1], x_ref_load[i2]
                        bary_l_all = _triangle_closest_bary_f64(a_l, b_l, c_l, p_l)
                        sep_l_all = p_l - (
                            bary_l_all[:, 0:1] * a_l + bary_l_all[:, 1:2] * b_l + bary_l_all[:, 2:3] * c_l
                        )
                        keep_vt = keep_vt | ((sep_l_all * sep_l_all).sum(dim=-1) < (cloth_r * cloth_r))
                if bool(keep_vt.any()):
                    v_ids = v_ids[keep_vt]
                    i0, i1, i2 = i0[keep_vt], i1[keep_vt], i2[keep_vt]
                    p = x64[v_ids]
                    a, b, c = x64[i0], x64[i1], x64[i2]
                    # Differentiable barycentric projection gives exact tangential zero-stiffness Hessian n*n^T
                    bary = _triangle_closest_bary_f64(a, b, c, p)
                    closest = bary[:, 0:1] * a + bary[:, 1:2] * b + bary[:, 2:3] * c
                    sep = p - closest
                    dist = torch.sqrt((sep * sep).sum(dim=-1).clamp_min(1e-24))
                    if contact_mode in (1, 2):
                        vt_val, _ = _ipc_potential_f64(dist, cloth_r, cloth_k, float(cfg.barrier_eps))
                    else:
                        vt_val, _ = _cubic_potential_f64(dist, cloth_r, cloth_k)
                    energy = energy + vt_val.sum()
                    if cloth_mu > 0.0 and eps_f > 0.0:
                        with torch.no_grad():
                            bary_l = _triangle_closest_bary_f64(
                                x_ref_load[i0], x_ref_load[i1], x_ref_load[i2], x_ref_load[v_ids]
                            )
                            sep_l = x_ref_load[v_ids] - (
                                bary_l[:, 0:1] * x_ref_load[i0]
                                + bary_l[:, 1:2] * x_ref_load[i1]
                                + bary_l[:, 2:3] * x_ref_load[i2]
                            )
                            dist_l = torch.sqrt((sep_l * sep_l).sum(dim=-1).clamp_min(1e-24))
                            normal = sep_l / dist_l.clamp_min(1e-12)[:, None]
                            if contact_mode in (1, 2):
                                _, vt_load_lag = _ipc_potential_f64(dist_l, cloth_r, cloth_k, float(cfg.barrier_eps))
                            else:
                                _, vt_load_lag = _cubic_potential_f64(dist_l, cloth_r, cloth_k)
                        slip = (
                            (x64[v_ids] - c64[v_ids])
                            - bary_l[:, 0:1] * (x64[i0] - c64[i0])
                            - bary_l[:, 1:2] * (x64[i1] - c64[i1])
                            - bary_l[:, 2:3] * (x64[i2] - c64[i2])
                        )
                        energy = energy + _friction_work_f64(slip, normal, cloth_mu * vt_load_lag, eps_f).sum()

            # EE pairs (exact active-set pre-filter: pairs with dist >= cloth_r have identically 0 E, g, H)
            if pairs.edge_a.numel() > 0:
                edges = self.model.edges.long()
                ea, eb = pairs.edge_a.long(), pairs.edge_b.long()
                a0_id, a1_id = edges[ea, 0], edges[ea, 1]
                b0_id, b1_id = edges[eb, 0], edges[eb, 1]
                with torch.no_grad():
                    x_det = x64.detach()
                    s_d, t_d = _segment_closest_params_f64(x_det[a0_id], x_det[a1_id], x_det[b0_id], x_det[b1_id])
                    sep_d = (x_det[a0_id] + s_d[:, None] * (x_det[a1_id] - x_det[a0_id])) - (
                        x_det[b0_id] + t_d[:, None] * (x_det[b1_id] - x_det[b0_id])
                    )
                    keep_ee = (sep_d * sep_d).sum(dim=-1) < (cloth_r * cloth_r)
                    if cloth_mu > 0.0 and eps_f > 0.0 and x_lag is not None:
                        s_l_all, t_l_all = _segment_closest_params_f64(
                            x_ref_load[a0_id], x_ref_load[a1_id], x_ref_load[b0_id], x_ref_load[b1_id]
                        )
                        sep_l_all = (x_ref_load[a0_id] + s_l_all[:, None] * (x_ref_load[a1_id] - x_ref_load[a0_id])) - (
                            x_ref_load[b0_id] + t_l_all[:, None] * (x_ref_load[b1_id] - x_ref_load[b0_id])
                        )
                        keep_ee = keep_ee | ((sep_l_all * sep_l_all).sum(dim=-1) < (cloth_r * cloth_r))
                if bool(keep_ee.any()):
                    a0_id, a1_id = a0_id[keep_ee], a1_id[keep_ee]
                    b0_id, b1_id = b0_id[keep_ee], b1_id[keep_ee]
                    a0, a1 = x64[a0_id], x64[a1_id]
                    b0, b1 = x64[b0_id], x64[b1_id]
                    s, t = _segment_closest_params_f64(a0, a1, b0, b1)
                    sep = (a0 + s[:, None] * (a1 - a0)) - (b0 + t[:, None] * (b1 - b0))
                    dist = torch.sqrt((sep * sep).sum(dim=-1).clamp_min(1e-24))
                    if contact_mode in (1, 2):
                        ee_val, _ = _ipc_potential_f64(dist, cloth_r, cloth_k, float(cfg.barrier_eps))
                    else:
                        ee_val, _ = _cubic_potential_f64(dist, cloth_r, cloth_k)
                    energy = energy + ee_val.sum()
                    if cloth_mu > 0.0 and eps_f > 0.0:
                        with torch.no_grad():
                            s_l, t_l = _segment_closest_params_f64(x_ref_load[a0_id], x_ref_load[a1_id], x_ref_load[b0_id], x_ref_load[b1_id])
                            sep_l = (x_ref_load[a0_id] + s_l[:, None] * (x_ref_load[a1_id] - x_ref_load[a0_id])) - (
                                x_ref_load[b0_id] + t_l[:, None] * (x_ref_load[b1_id] - x_ref_load[b0_id])
                            )
                            dist_l = torch.sqrt((sep_l * sep_l).sum(dim=-1).clamp_min(1e-24))
                            normal = sep_l / dist_l.clamp_min(1e-12)[:, None]
                            if contact_mode in (1, 2):
                                _, ee_load_lag = _ipc_potential_f64(dist_l, cloth_r, cloth_k, float(cfg.barrier_eps))
                            else:
                                _, ee_load_lag = _cubic_potential_f64(dist_l, cloth_r, cloth_k)
                        slip = (
                            (1.0 - s_l)[:, None] * (x64[a0_id] - c64[a0_id])
                            + s_l[:, None] * (x64[a1_id] - c64[a1_id])
                            - (1.0 - t_l)[:, None] * (x64[b0_id] - c64[b0_id])
                            - t_l[:, None] * (x64[b1_id] - c64[b1_id])
                        )
                        energy = energy + _friction_work_f64(slip, normal, cloth_mu * ee_load_lag, eps_f).sum()
        return energy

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
        normals = self._compute_contact_normals(x_current.float(), ctx)
        if ctx.body_dat is not None and body_pos is not None:
            b_cur_f = body_pos.float()
            b_tgt_f = b_cur_f if body_target is None else body_target.float()
            # Rigid-body bilateral IPC feasibility yield guard:
            # If opposing rigid plates command a total gap < 0.7 * d_hat around cloth, clamp
            # the rigid plate proposal deterministically to the feasibility floor (never NaN or tunnel).
            if self.moving_body and self._slabs_fn is not None and len(self.rigid_component_slices) == 2:
                slabs_cur = self._slabs_fn(b_cur_f)
                slabs_tgt = self._slabs_fn(b_tgt_f)
                min_feasible_gap = 0.75 * self.d_hat
                if len(slabs_cur) == 2 and len(slabs_tgt) == 2:
                    gap_cur = slabs_cur[1][1] - slabs_cur[0][1]
                    gap_tgt = slabs_tgt[1][1] - slabs_tgt[0][1]
                    if gap_tgt < min_feasible_gap and gap_cur > gap_tgt + 1e-9:
                        frac = max(0.0, min(1.0, (gap_cur - min_feasible_gap) / (gap_cur - gap_tgt)))
                        b_tgt_f = b_cur_f + frac * (b_tgt_f - b_cur_f)
                    elif gap_tgt < min_feasible_gap and gap_cur <= min_feasible_gap + 1e-7:
                        b_tgt_f = b_cur_f

            prev_det = ctx.body_dat.detections
            new_x, raw_body = ctx.body_dat.project(
                x_current.float(), b_cur_f, x_proposed.float(), b_tgt_f
            )
            # Enforce uniform rigid-body truncation per rigid component so plates never warp/bend
            new_body = raw_body
            if self.moving_body and self.rigid_component_slices:
                new_body = b_cur_f.clone()
                for sl in self.rigid_component_slices:
                    db_tgt = b_tgt_f[sl] - b_cur_f[sl]
                    tgt_norm = db_tgt.norm(dim=-1)
                    moving = tgt_norm > 1e-9
                    if bool(moving.any()):
                        db_act = raw_body[sl] - b_cur_f[sl]
                        tau = float((db_act[moving].norm(dim=-1) / tgt_norm[moving]).min().item())
                        tau = max(0.0, min(1.0, tau))
                        new_body[sl] = b_cur_f[sl] + tau * db_tgt
                    else:
                        new_body[sl] = b_cur_f[sl]
                # Final safety check: if rigid-uniform body still penetrates new_x, yield back to b_cur_f
                if self.audit_penetrations(x_current, new_x, b_cur_f, new_body).total_violations > 0:
                    new_body = b_cur_f.clone()

            refreshed = ctx.body_dat.detections > prev_det
            ctx.collision_snapshot = ctx.body_dat.cloth_snapshot
            ctx.cross_pairs = ctx.body_dat.cross_pairs
            ctx.body_curr = new_body
            if ctx.body_prev is not None:
                ctx.body_contact = self._query_body_contact(
                    new_x, new_body, ctx.body_prev, ctx, refit=ctx.body_dat.last_body_moved or self.moving_body
                )
            clipped = (new_x - x_proposed.float()).norm(dim=-1) > 1e-7
            return ProjectionOutcome(
                positions=new_x.to(x_proposed.dtype),
                body_positions=new_body.to(body_pos.dtype),
                needs_refresh=refreshed,
                clipped_mask=clipped,
                contact_normals=normals,
            )

        assert ctx.collision_snapshot is not None
        proj = self.dat.project(ctx.collision_snapshot, x_proposed.float(), x_current.float())
        new_x = proj.positions
        refreshed = bool(proj.needs_refresh[0].item())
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
        body_pen = 0
        min_clear = float("inf")
        tunnel = 0
        if self._rigid_boxes_fn is not None and body_curr is not None:
            boxes = self._rigid_boxes_fn(body_curr)
            body_pen, min_clear = count_box_penetrations(x_curr, boxes)
        if self._slabs_fn is not None and body_prev is not None and body_curr is not None:
            tunnel += count_slab_tunneling(x_prev, x_curr, self._slabs_fn(body_prev), self._slabs_fn(body_curr))
        self_inv = 0
        if len(self.layer_slices) >= 2:
            inv, layer_gap = count_layer_order_inversions(x_curr, self.layer_slices, axis=1)
            self_inv += inv
            min_clear = min(min_clear, layer_gap)
        return PenetrationReport(
            body_penetrations=body_pen,
            self_intersections=self_inv,
            tunneling_events=tunnel,
            min_clearance_m=min_clear,
        )

    @torch.no_grad()
    def contact_force_vector(self, x: torch.Tensor, current: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        del current
        if ctx.body_contact is None:
            return torch.zeros(3, dtype=torch.float64, device=self.device)
        cfg = self.model.config
        x64 = x.double()
        pts = ctx.body_contact.collision_points.double()
        nrm = ctx.body_contact.collision_normals.double()
        gap = ((x64[:, None, :] - pts) * nrm).sum(dim=-1)
        _, load = _ipc_potential_f64(gap, float(cfg.body_contact_radius), float(cfg.body_contact_stiffness), float(cfg.barrier_eps))
        return (load[:, :, None] * nrm).sum(dim=(0, 1))

    def macroscopic_metrics(
        self,
        x_traj: torch.Tensor,
        body_traj: torch.Tensor | None,
        x_ref_traj: torch.Tensor | None,
    ) -> dict[str, float]:
        out: dict[str, float] = {}
        sid = self.manifest.scene_id
        if sid == "cnt_narrow_slide":
            # Tangential slide progress of the free (non-pinned) strip vertices along +x
            free = ~self.pinned
            slide_m = float((x_traj[-1, free, 0].mean() - x_traj[0, free, 0].mean()).item())
            out["slide_distance_m"] = slide_m
            if x_ref_traj is not None:
                ref_slide = float((x_ref_traj[-1, free, 0].mean() - x_ref_traj[0, free, 0].mean()).item())
                out["slide_distance_ref_m"] = ref_slide
                out["slide_ratio"] = slide_m / max(abs(ref_slide), 1e-6)
        elif sid == "cnt_bilateral_pinch" and body_traj is not None and self._slabs_fn is not None:
            # Minimum total gap between top and bottom plates during pinch
            gaps = []
            for f in range(len(body_traj)):
                slabs = self._slabs_fn(body_traj[f])
                if len(slabs) >= 2:
                    # slabs: [(1, y_bot_top, +1.0), (1, y_top_bot, -1.0)]
                    gaps.append(slabs[1][1] - slabs[0][1])
            if gaps:
                out["pinch_min_gap_mm"] = float(min(gaps)) * 1000.0
        elif sid == "canary_impossible_jam" and body_traj is not None:
            # Compare achieved final plate positions vs prescribed infeasible target
            ctrl_end = self.control_at(len(body_traj) - 2)
            if ctrl_end.body_next is not None:
                dev_mm = float((body_traj[-1] - ctrl_end.body_next).norm(dim=-1).max().item()) * 1000.0
                out["jam_plate_yield_mm"] = dev_mm
                out["jam_yield_detected"] = 1.0 if dev_mm > 0.5 else 0.0
        return out


# ---------------------------------------------------------------------------
# 3. RodEEIPCProblem (wraps RodSystem + codim-2 EE IPC + native Warp DAT)
# ---------------------------------------------------------------------------


@dataclass
class _Codim2EdgeMesh:
    """Minimal mesh adapter satisfying NeDO's native `Detector` and `DAT` for pure codim-2 edges."""

    rest: torch.Tensor
    faces: torch.Tensor
    edges: torch.Tensor
    vertex_triangle_filter: torch.Tensor
    edge_edge_filter: torch.Tensor
    config: object


class RodEEIPCProblem(BenchProblem):
    """Codim-2 crossing cable/rod problem with exact EE IPC log-barrier and native DAT EE truncation."""

    def __init__(
        self,
        *,
        manifest: SceneManifest,
        rod: RodSystem,
        rod_a_edges: torch.Tensor,
        rod_b_edges: torch.Tensor,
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
        self.rod_a_edges = rod_a_edges.to(device=device, dtype=torch.long)
        self.rod_b_edges = rod_b_edges.to(device=device, dtype=torch.long)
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

        # Hard init_penetrations == 0 check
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
        _, _, _, _, v_nrm = _ee_contact_eval_f32(
            x.float(), x.float(), self.rod.edges, pairs.edge_a, pairs.edge_b,
            radius=self.d_hat, stiffness=self.contact_k, barrier_eps=self.barrier_eps,
            friction=0.0, friction_eps=self.friction_eps, dt=self.dt,
            need_energy=False, need_grad=False, need_hess=False,
        )
        ctx.contact_normals = v_nrm
        return ctx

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
        e_c, g_c, h_c, _, v_nrm = _ee_contact_eval_f32(
            x32, c32, self.rod.edges, pairs.edge_a, pairs.edge_b,
            radius=self.d_hat, stiffness=self.contact_k, barrier_eps=self.barrier_eps,
            friction=self.friction, friction_eps=self.friction_eps, dt=self.dt,
            need_energy=need_energy, need_grad=need_grad, need_hess=need_hess,
        )
        ctx.contact_normals = v_nrm
        if e_r is not None and e_c is not None:
            e_r = e_r + e_c
        if g_r is not None and g_c is not None:
            g_r = g_r + g_c
        if h_r is not None and h_c is not None:
            h_r = h_r + h_c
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
        pairs = ctx.collision_snapshot.contacts if ctx.collision_snapshot is not None else self._empty_pairs

        with torch.enable_grad():
            energy = _rod_energy_f64(self.rod, x64, i64)
            if pairs.edge_a.numel() > 0 and self.contact_k > 0.0:
                edges = self.rod.edges.long()
                ea, eb = pairs.edge_a.long(), pairs.edge_b.long()
                a0_id, a1_id = edges[ea, 0], edges[ea, 1]
                b0_id, b1_id = edges[eb, 0], edges[eb, 1]
                a0, a1 = x64[a0_id], x64[a1_id]
                b0, b1 = x64[b0_id], x64[b1_id]
                s, t = _segment_closest_params_f64(a0, a1, b0, b1)
                sep = (a0 + s[:, None] * (a1 - a0)) - (b0 + t[:, None] * (b1 - b0))
                dist = torch.sqrt((sep * sep).sum(dim=-1).clamp_min(1e-24))
                ee_val, ee_load = _ipc_potential_f64(dist, self.d_hat, self.contact_k, self.barrier_eps)
                energy = energy + ee_val.sum()
                eps_f = self.friction_eps * self.dt
                if self.friction > 0.0 and eps_f > 0.0:
                    normal = (sep / dist.clamp_min(1e-12)[:, None]).detach()
                    slip = (
                        (1.0 - s)[:, None] * (x64[a0_id] - c64[a0_id])
                        + s[:, None] * (x64[a1_id] - c64[a1_id])
                        - (1.0 - t)[:, None] * (x64[b0_id] - c64[b0_id])
                        - t[:, None] * (x64[b1_id] - c64[b1_id])
                    )
                    energy = energy + _friction_work_f64(slip, normal, self.friction * ee_load.detach(), eps_f).sum()
            grad = torch.autograd.grad(energy, x64)[0].detach() if need_grad else None

        h6 = None
        if need_hess_diag:
            _, _, h32 = self.eval_f32(x.float(), inertial.float(), current.float(), ctx, need_energy=False, need_grad=False, need_hess=True)
            assert h32 is not None
            h6 = h32.double()
        return energy.detach(), grad, h6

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
        proj = self.dat.project(ctx.collision_snapshot, x_proposed.float(), x_current.float())
        new_x = proj.positions
        refreshed = bool(proj.needs_refresh[0].item())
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
        tunnel, min_dist = count_rod_cross_tunneling(x_prev, x_curr, self.rod_a_edges, self.rod_b_edges)
        return PenetrationReport(
            body_penetrations=0,
            self_intersections=0,
            tunneling_events=tunnel,
            min_clearance_m=min_dist,
        )

    @torch.no_grad()
    def contact_force_vector(self, x: torch.Tensor, current: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        pairs = ctx.collision_snapshot.contacts if ctx.collision_snapshot is not None else self._empty_pairs
        _, _, _, net_f, _ = _ee_contact_eval_f32(
            x.float(), current.float(), self.rod.edges, pairs.edge_a, pairs.edge_b,
            radius=self.d_hat, stiffness=self.contact_k, barrier_eps=self.barrier_eps,
            friction=self.friction, friction_eps=self.friction_eps, dt=self.dt,
            need_energy=False, need_grad=False, need_hess=False,
        )
        return net_f

    def macroscopic_metrics(
        self,
        x_traj: torch.Tensor,
        body_traj: torch.Tensor | None,
        x_ref_traj: torch.Tensor | None,
    ) -> dict[str, float]:
        del body_traj
        # Track vertical separation at rod midpoints to verify the two cables press and wrap without tunneling
        n_per = len(self.initial_positions) // 2
        mid_a = n_per // 2
        mid_b = n_per + n_per // 2
        sep_y = (x_traj[:, mid_a, 1] - x_traj[:, mid_b, 1]).detach().cpu().numpy()
        out = {
            "mid_sep_y_min_mm": float(sep_y.min()) * 1000.0,
            "mid_sep_y_end_mm": float(sep_y[-1]) * 1000.0,
        }
        if x_ref_traj is not None:
            ref_end = float((x_ref_traj[-1, mid_a, 1] - x_ref_traj[-1, mid_b, 1]).item()) * 1000.0
            out["mid_sep_y_ref_end_mm"] = ref_end
        return out
