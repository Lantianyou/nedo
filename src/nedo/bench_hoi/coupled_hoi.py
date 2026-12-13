"""Unified 4-family CoupledSystem adapter for NeDO-HOI User-Story benchmarks (`CoupledHOIBenchProblem`).

Wraps ``nedo.physics.coupled.CoupledSystem`` (ABD + Tet + Cloth + Rod, ``RevoluteJoint``,
unilateral C^2 ``JointLimit``, Huber ``JointPDServo``, ``UnifiedSurfaceIPC``, and
``RigidConsistentDAT``) into a strict ``BenchProblem`` subclass compatible with:
  * Float64 reference solvers (``solve_coupled_reference`` and ``DampedNewtonCCDSolver``),
  * ``DynamicContactLearnedNeDOSolver`` (live ``extract_surface_ipc_contact_pack`` + SA-AMG),
  * Classical baselines (``BlockJacobiPCGSolver``),
  * CPU unit tests (pure-PyTorch CPU mirror for Warp-only Tet/Cloth kernels).
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import torch

from ..bench_v2.penetration import PenetrationReport
from ..bench_v2.problem import (
    BenchProblem,
    FrameControl,
    ProjectionOutcome,
    StepContext,
)
from ..energy.tet_hessian import HeterogeneousTetSystem, tet_deformation_det
from ..nn.dynamic_contact_amg import DynamicContactPack, extract_surface_ipc_contact_pack
from ..physics.abd import JointLimit, JointPDServo, RevoluteJoint, abd_metrics
from ..physics.abd.math import affine_matrices, outer_sym6
from ..physics.abd.surface_ipc import _classify_vt
from ..physics.coupled import (
    CoupledSystem,
    _cloth_energy_f64,
    solve_coupled_reference,
)
from .physics_hoi import HOISceneManifest


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _polar_rotation_f64(a_mat: torch.Tensor) -> torch.Tensor:
    """Nearest proper rotation ``R in SO(3)`` to a ``(3, 3)`` float64 matrix via SVD."""
    u, _, vh = torch.linalg.svd(a_mat)
    r = u @ vh
    if float(torch.linalg.det(r).item()) < 0.0:
        u = u.clone()
        u[:, -1] = -u[:, -1]
        r = u @ vh
    return r


def _rotation_angle_deg(r_a: torch.Tensor, r_b: torch.Tensor) -> float:
    """Geodesic angle (degrees) between two ``(3, 3)`` rotation matrices."""
    rel = r_a @ r_b.T
    tr = float(torch.trace(rel).item())
    c = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
    return math.degrees(math.acos(c))


def _yaw_deg_about_y(r_curr: torch.Tensor, r_init: torch.Tensor) -> float:
    """Signed yaw angle (degrees) about world +Y from ``r_init`` to ``r_curr``."""
    rel = r_curr @ r_init.T
    # For pure Y-rotation R_y(psi) = [[cos, 0, sin], [0, 1, 0], [-sin, 0, cos]]
    return math.degrees(math.atan2(float(rel[0, 2].item()) - float(rel[2, 0].item()), float(rel[0, 0].item()) + float(rel[2, 2].item())))


@torch.no_grad()
def _tet_eval_cpu_torch(
    tet: HeterogeneousTetSystem,
    x: torch.Tensor,
    inertial: torch.Tensor,
    current: torch.Tensor,
    *,
    need_energy: bool = True,
    need_grad: bool = True,
    need_hess: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Pure-PyTorch CPU mirror of ``HeterogeneousTetSystem.eval_all`` (Warp launcher is CUDA-only)."""
    dev = x.device
    n = x.shape[0]
    dt = float(tet.dt)
    mass = tet.vertex_mass.to(device=dev, dtype=torch.float32)
    w_inert = mass / (dt * dt)
    diff = x - inertial

    total_e = x.new_zeros(()) if need_energy else None
    grad = x.new_zeros((n, 3)) if need_grad else None
    hess6 = x.new_zeros((n, 6)) if need_hess else None

    if total_e is not None:
        total_e = total_e + 0.5 * (w_inert[:, None] * diff.square()).sum() + (mass * float(tet.gravity) * x[:, 1]).sum()
    if grad is not None:
        grad.add_(w_inert[:, None] * diff)
        grad[:, 1].add_(mass * float(tet.gravity))
    if hess6 is not None:
        hess6[:, 0].add_(w_inert)
        hess6[:, 1].add_(w_inert)
        hess6[:, 2].add_(w_inert)

    if tet.has_ground and float(tet.ground_k) > 0.0:
        gk = float(tet.ground_k)
        pen = (float(tet.ground_radius) - (x[:, 1] - float(tet.ground_y))).clamp_min(0.0)
        load = gk * pen * pen
        if total_e is not None:
            total_e = total_e + (load * pen / 3.0).sum()
        if grad is not None:
            grad[:, 1].sub_(load)
        if hess6 is not None:
            hess6[:, 1].add_(2.0 * gk * pen)
        if float(tet.friction) > 0.0:
            rel_x = x[:, 0] - current[:, 0]
            rel_z = x[:, 2] - current[:, 2]
            norm2 = rel_x * rel_x + rel_z * rel_z
            eps = float(tet.friction_eps) * dt
            f_lim = float(tet.friction) * load
            in_stick = (eps > 0.0) & (norm2 < eps * eps)
            in_slip = (~in_stick) & (norm2 > 1e-18)
            norm = torch.sqrt(torch.where(in_slip, norm2, torch.ones_like(norm2)))
            if total_e is not None:
                e_f = torch.zeros_like(norm2)
                if eps > 0.0:
                    e_f = torch.where(in_stick, f_lim * (0.5 * norm2 / eps), e_f)
                e_f = torch.where(in_slip, f_lim * (norm - 0.5 * eps), e_f)
                total_e = total_e + e_f.sum()
            if grad is not None:
                scale = torch.zeros_like(norm2)
                if eps > 0.0:
                    scale = torch.where(in_stick, f_lim / eps, scale)
                scale = torch.where(in_slip, f_lim / norm.clamp_min(1e-12), scale)
                grad[:, 0].add_(scale * rel_x)
                grad[:, 2].add_(scale * rel_z)
            if hess6 is not None:
                h_f = torch.zeros_like(norm2)
                if eps > 0.0:
                    h_f = torch.where(in_stick, f_lim / eps, h_f)
                h_f = torch.where(in_slip, f_lim / norm.clamp_min(1e-12), h_f)
                hess6[:, 0].add_(h_f)
                hess6[:, 2].add_(h_f)

    tets = tet.tets.to(device=dev, dtype=torch.int64)
    dm = tet.dm_inv.to(device=dev, dtype=torch.float32)
    vol = tet.volume.to(device=dev, dtype=torch.float32)
    mu = tet.tet_mu.to(device=dev, dtype=torch.float32)
    lam = tet.tet_lam.to(device=dev, dtype=torch.float32)
    i, j, k, l = tets[:, 0], tets[:, 1], tets[:, 2], tets[:, 3]
    ds = torch.stack((x[j] - x[i], x[k] - x[i], x[l] - x[i]), dim=-1)
    f = torch.bmm(ds, dm)
    f0, f1, f2 = f[:, :, 0], f[:, :, 1], f[:, :, 2]
    c0 = torch.linalg.cross(f1, f2, dim=-1)
    c1 = torch.linalg.cross(f2, f0, dim=-1)
    c2 = torch.linalg.cross(f0, f1, dim=-1)
    det_f = (f0 * c0).sum(dim=-1)
    alpha = 1.0 + mu / lam

    if total_e is not None:
        stretch = det_f - alpha
        inv_c = (f * f).sum(dim=(-2, -1))
        total_e = total_e + (
            vol * (0.5 * mu * (inv_c - 3.0) + 0.5 * lam * stretch.square() - 0.5 * mu * mu / lam)
        ).sum()

    if grad is not None:
        cof = torch.stack((c0, c1, c2), dim=-1)
        pressure = (lam * (det_f - alpha)).reshape(-1, 1, 1)
        stress = mu.reshape(-1, 1, 1) * f + pressure * cof
        h_f = vol.reshape(-1, 1, 1) * torch.bmm(stress, dm.transpose(-1, -2))
        gj, gk, gl = h_f[:, :, 0], h_f[:, :, 1], h_f[:, :, 2]
        gi = -(gj + gk + gl)
        grad.index_add_(0, i, gi)
        grad.index_add_(0, j, gj)
        grad.index_add_(0, k, gk)
        grad.index_add_(0, l, gl)

    if hess6 is not None:
        cof = torch.stack((c0, c1, c2), dim=-1)
        w1, w2, w3 = dm[:, 0, :], dm[:, 1, :], dm[:, 2, :]
        w0 = -(w1 + w2 + w3)
        for idx_v, w_v in ((i, w0), (j, w1), (k, w2), (l, w3)):
            n_v = torch.bmm(cof, w_v.unsqueeze(-1)).squeeze(-1)
            h_v = outer_sym6(n_v, vol * lam, vol * mu * (w_v * w_v).sum(dim=-1))
            hess6.index_add_(0, idx_v, h_v)

    return total_e, grad, hess6


def _cloth_eval_cpu_torch(
    system: CoupledSystem,
    xc: torch.Tensor,
    ic: torch.Tensor,
    *,
    need_energy: bool = True,
    need_grad: bool = True,
    need_hess: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Pure-PyTorch CPU mirror of cloth energy/gradient/SPD block-diag Hessian."""
    assert system.cloth_model is not None
    model = system.cloth_model
    dev = xc.device
    n = xc.shape[0]
    xc64 = xc.detach().to(dtype=torch.float64)
    ic64 = ic.detach().to(dtype=torch.float64)

    e_out: torch.Tensor | None = None
    g_out: torch.Tensor | None = None
    if need_grad:
        x_req = xc64.clone().requires_grad_(True)
        with torch.enable_grad():
            e64 = _cloth_energy_f64(model, x_req, ic64, system.cloth_ground_y, system.cloth_ground_k)
            (g64,) = torch.autograd.grad(e64, x_req, create_graph=False)
        if need_energy:
            e_out = e64.detach().to(dtype=torch.float32)
        g_out = g64.detach().to(dtype=torch.float32)
    elif need_energy:
        with torch.no_grad():
            e_out = _cloth_energy_f64(model, xc64, ic64, system.cloth_ground_y, system.cloth_ground_k).to(
                dtype=torch.float32
            )

    h_out: torch.Tensor | None = None
    if need_hess:
        with torch.no_grad():
            h = torch.zeros((n, 6), dtype=torch.float32, device=dev)
            dt = float(model.config.dt)
            w_inert = (model.vertex_mass.to(device=dev, dtype=torch.float32) / (dt * dt))
            h[:, 0].add_(w_inert)
            h[:, 1].add_(w_inert)
            h[:, 2].add_(w_inert)

            faces = model.faces.to(device=dev, dtype=torch.int64)
            if faces.numel() > 0:
                dm = model.dm_inverse.to(device=dev, dtype=torch.float32)
                area = model.face_area.to(device=dev, dtype=torch.float32)
                mu = float(model.material.tri_ke)
                ka = float(model.material.tri_ka)
                k_mem = mu + ka
                # Isotropic SPD upper bound for triangle stretching nodal block diag:
                # area * (mu + ka) * ||dm_row||^2 * I_3
                w1 = dm[:, 0, :]  # (F, 2)
                w2 = dm[:, 1, :]  # (F, 2)
                w0 = -(w1 + w2)
                for col, wv in ((0, w0), (1, w1), (2, w2)):
                    coeff = area * k_mem * (wv * wv).sum(dim=-1)
                    h[:, 0].index_add_(0, faces[:, col], coeff)
                    h[:, 1].index_add_(0, faces[:, col], coeff)
                    h[:, 2].index_add_(0, faces[:, col], coeff)

            hinges = model.bending_indices.to(device=dev, dtype=torch.int64)
            if hinges.numel() > 0:
                bw = model.bending_weight.to(device=dev, dtype=torch.float32)
                edge_l2 = (xc[hinges[:, 3]] - xc[hinges[:, 2]]).square().sum(dim=-1).clamp_min(1e-6)
                k_b = bw / edge_l2
                for col in range(4):
                    h[:, 0].index_add_(0, hinges[:, col], k_b)
                    h[:, 1].index_add_(0, hinges[:, col], k_b)
                    h[:, 2].index_add_(0, hinges[:, col], k_b)

            if system.cloth_ground_y is not None and system.cloth_ground_k > 0.0:
                gap = xc[:, 1] - float(system.cloth_ground_y)
                pen = (0.002 - gap).clamp_min(0.0)
                h[:, 1].add_(2.0 * float(system.cloth_ground_k) * pen)
            h_out = h
    return e_out, g_out, h_out


@dataclass
class StageTimingStats:
    """Cumulative per-stage wall-clock timing breakdown (milliseconds) for profiling."""

    eval_ipc_ms: float = 0.0
    eval_non_ipc_ms: float = 0.0
    contact_pack_ms: float = 0.0
    dat_ms: float = 0.0
    amg_ms: float = 0.0
    gnn_ms: float = 0.0
    line_search_ms: float = 0.0
    calls: dict[str, int] = field(default_factory=dict)

    def add(self, key: str, ms: float) -> None:
        if hasattr(self, key):
            setattr(self, key, float(getattr(self, key)) + float(ms))
        self.calls[key] = self.calls.get(key, 0) + 1

    def to_dict(self) -> dict[str, float]:
        return {
            "eval_ipc_ms": float(self.eval_ipc_ms),
            "eval_non_ipc_ms": float(self.eval_non_ipc_ms),
            "contact_pack_ms": float(self.contact_pack_ms),
            "dat_ms": float(self.dat_ms),
            "amg_ms": float(self.amg_ms),
            "gnn_ms": float(self.gnn_ms),
            "line_search_ms": float(self.line_search_ms),
        }


class CoupledHOIBenchProblem(BenchProblem):
    """Unified 4-family HOI benchmark problem backed by ``CoupledSystem``.

    Combines ABD articulated hands (``RevoluteJoint`` + unilateral C^2 ``JointLimit`` +
    Huber ``JointPDServo``), soft Neo-Hookean Tet fingertip pads (``BodyVertexCoupling``),
    multi-layer ``Cloth``, optional ``Rod``, unified C^2 VT+EE ``UnifiedSurfaceIPC`` +
    Coulomb friction, and anti-locking ``RigidConsistentDAT``.
    """

    manifest: HOISceneManifest  # type: ignore[assignment]

    def __init__(
        self,
        *,
        manifest: HOISceneManifest,
        system: CoupledSystem,
        servo_target_fn: Callable[[float], Sequence[tuple[float, float]] | torch.Tensor] | None = None,
        pins_fn: Callable[[float], torch.Tensor | None] | None = None,
        object_body_id: int | None = None,
        cloth_layer_sizes: tuple[int, ...] = (),
        cloth_tracked_vertex_ids: tuple[int, ...] = (),
        finger_pad_tet_slices: tuple[tuple[int, int], ...] = (),
        body_roles: tuple[str, ...] = (),
        validate_init_penetration: bool = True,
    ) -> None:
        d_hat = (
            float(system.surface_ipc_config.d_hat)
            if system.surface_ipc_config is not None
            else 0.0
        )
        super().__init__(
            manifest=cast(Any, manifest),
            device=system.device,
            initial_positions=system.initial_positions,
            initial_velocity=system.initial_velocity,
            pinned=system.pinned,
            inertia_diag=system.inertia_diag,
            adjacency=system.adjacency,
            d_hat=d_hat,
        )
        self.manifest = manifest
        self.system = system
        self._servo_target_fn = servo_target_fn
        self._pins_fn = pins_fn
        self.object_body_id = object_body_id
        self.cloth_layer_sizes = tuple(int(s) for s in cloth_layer_sizes)
        self.cloth_tracked_vertex_ids = tuple(int(i) for i in cloth_tracked_vertex_ids)
        self.finger_pad_tet_slices = tuple((int(a), int(b)) for a, b in finger_pad_tet_slices)
        self.body_roles = tuple(body_roles)

        # Discover synchronized f32 and f64 servos, limits, and revolute joints
        self.servos_f32: tuple[JointPDServo, ...] = (
            tuple(j for j in system.abd.joints if isinstance(j, JointPDServo))
            if system.abd is not None
            else ()
        )
        self.servos_f64: tuple[JointPDServo, ...] = (
            tuple(j for j in system._abd_f64.joints if isinstance(j, JointPDServo))
            if system._abd_f64 is not None
            else ()
        )
        self.limits_f32: tuple[JointLimit, ...] = (
            tuple(j for j in system.abd.joints if isinstance(j, JointLimit))
            if system.abd is not None
            else ()
        )
        self.limits_f64: tuple[JointLimit, ...] = (
            tuple(j for j in system._abd_f64.joints if isinstance(j, JointLimit))
            if system._abd_f64 is not None
            else ()
        )
        self.revolute_joints_f32: tuple[RevoluteJoint, ...] = (
            tuple(j for j in system.abd.joints if isinstance(j, RevoluteJoint))
            if system.abd is not None
            else ()
        )

        # Initial object pose cache (for 6D pose delta telemetry)
        self._obj_init_pos64: torch.Tensor | None = None
        self._obj_init_rot64: torch.Tensor | None = None
        if self.object_body_id is not None and system.abd is not None:
            sl_a = system.slices["abd"].sl
            q0_a = self.initial_positions[sl_a].double()
            a0 = affine_matrices(q0_a, system.abd.lengths.double())[self.object_body_id]
            self._obj_init_pos64 = q0_a[4 * self.object_body_id].clone()
            self._obj_init_rot64 = _polar_rotation_f64(a0).clone()

        # Optional per-stage timing collector (disabled by default for zero overhead)
        self._stage_profiler: StageTimingStats | None = None
        self._sync_profile: bool = False

        # Hard build-time zero-initial-penetration & valid-tet assertion
        if validate_init_penetration:
            self.assert_zero_initial_penetration()

    def assert_zero_initial_penetration(self) -> None:
        """Strictly verify zero initial surface intersections and positive initial tet volumes."""
        if self.system.surface_ipc_engine is not None:
            inter = self.system.count_surface_intersections(self.initial_positions)
            if inter != 0:
                raise ValueError(
                    f"[{self.manifest.scene_id}] Initial configuration violates zero-penetration invariant: "
                    f"{inter} surface edge-triangle intersections at t=0."
                )
        if self.system.tet is not None:
            sl_t = self.system.slices["tet"].sl
            det = tet_deformation_det(
                self.initial_positions[sl_t].double(),
                self.system.tet.tets,
                self.system.tet.dm_inv.double(),
            )
            min_det = float(det.min().item())
            if min_det <= 0.0:
                raise ValueError(
                    f"[{self.manifest.scene_id}] Initial tet mesh has inverted/degenerate element: "
                    f"min det(F)={min_det:.3e}"
                )

    def enable_stage_profiling(self, stats: StageTimingStats | None, *, sync_cuda: bool = True) -> None:
        """Attach or detach a ``StageTimingStats`` collector for per-module latency profiling."""
        self._stage_profiler = stats
        self._sync_profile = bool(sync_cuda)

    def _encode_servo_targets(self, raw: Sequence[tuple[float, float]] | torch.Tensor) -> torch.Tensor:
        if isinstance(raw, torch.Tensor):
            t = raw.to(device=self.device, dtype=torch.float32)
            if t.ndim == 1:
                return torch.stack((t, torch.zeros_like(t)), dim=-1)
            return t.reshape(-1, 2)
        rows = [(float(p[0]), float(p[1])) for p in raw]
        return torch.tensor(rows, dtype=torch.float32, device=self.device)

    def reset_servos(self, x0: torch.Tensor | None = None) -> None:
        """Reset all f32 and f64 ``JointPDServo`` states back to ``x0`` (or initial positions)."""
        if self.system.abd is None or not self.servos_f32:
            return
        q_ref = self.initial_positions if x0 is None else x0.to(device=self.device)
        sl_a = self.system.slices["abd"].sl
        q_abd32 = q_ref[sl_a].float()
        q_abd64 = q_ref[sl_a].double()
        for srv in self.servos_f32:
            c = srv.step_prev(q_abd32, self.system.abd.lengths)
            srv.set_target(c, target_vel=torch.zeros_like(c))
        if self.system._abd_f64 is not None:
            for srv64 in self.servos_f64:
                c64 = srv64.step_prev(q_abd64, self.system._abd_f64.lengths)
                srv64.set_target(c64, target_vel=torch.zeros_like(c64))

    def control_at(self, frame: int) -> FrameControl:
        t_next = (int(frame) + 1) * self.dt
        pin_t: torch.Tensor | None = None
        if self._pins_fn is not None:
            p = self._pins_fn(t_next)
            if p is not None:
                pin_t = p.to(device=self.device, dtype=torch.float32)
        elif bool(self.pinned.any()):
            pin_t = self.initial_positions[self.pinned].clone()

        servo_t: torch.Tensor | None = None
        if self._servo_target_fn is not None:
            servo_t = self._encode_servo_targets(self._servo_target_fn(t_next))

        return FrameControl(pin_targets=pin_t, body_next=servo_t)

    @torch.no_grad()
    def prepare_step(
        self,
        x: torch.Tensor,
        body_pos: torch.Tensor | None,
        ctrl: FrameControl,
    ) -> StepContext:
        del body_pos
        if self.system.abd is not None and self.servos_f32:
            sl_a = self.system.slices["abd"].sl
            q_abd32 = x.detach().to(device=self.device, dtype=torch.float32)[sl_a]
            q_abd64 = q_abd32.double()
            for srv in self.servos_f32:
                srv.step_prev(q_abd32, self.system.abd.lengths)
            if self.system._abd_f64 is not None:
                for srv64 in self.servos_f64:
                    srv64.step_prev(q_abd64, self.system._abd_f64.lengths)

            if ctrl.body_next is not None:
                targets = ctrl.body_next.to(device=self.device, dtype=torch.float32).reshape(-1, 2)
                idx = 0
                for srv, srv64 in zip(self.servos_f32, self.servos_f64, strict=True):
                    m = len(srv)
                    tgt = targets[idx : idx + m, 0]
                    tvel = targets[idx : idx + m, 1]
                    srv.set_target(tgt, target_vel=tvel)
                    srv64.set_target(tgt.double(), target_vel=tvel.double())
                    idx += m
        return StepContext(body_curr=ctrl.body_next)

    @torch.no_grad()
    def _eval_f32_split(
        self,
        x: torch.Tensor,
        inertial: torch.Tensor,
        current: torch.Tensor,
        *,
        need_energy: bool = True,
        need_grad: bool = True,
        need_hess: bool = True,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Evaluate CoupledSystem with CPU-safe Tet/Cloth fallbacks and optional IPC/non-IPC timing."""
        sys = self.system
        prof = self._stage_profiler
        use_cpu_fallback = (sys.device.type != "cuda") and (
            sys.tet is not None or sys.cloth_model is not None
        )

        # Fast path on CUDA when not profiling stages individually
        if not use_cpu_fallback and prof is None:
            return sys.eval_all(
                x, inertial, current,
                need_energy=need_energy, need_grad=need_grad, need_hess=need_hess,
            )

        x = x.detach().to(device=sys.device, dtype=torch.float32)
        inertial = inertial.detach().to(device=sys.device, dtype=torch.float32)
        current = current.detach().to(device=sys.device, dtype=torch.float32)

        if prof is not None and self._sync_profile:
            _sync(sys.device)
        t_non_ipc0 = time.perf_counter()

        total_e = x.new_zeros(()) if need_energy else None
        grad = x.new_zeros((sys.num_nodes, 3)) if need_grad else None
        hess6 = x.new_zeros((sys.num_nodes, 6)) if need_hess else None

        if sys.abd is not None:
            sl = sys.slices["abd"].sl
            res = sys.abd.energy_grad_hess(
                x[sl], inertial[sl], need_grad=need_grad, need_hess=need_hess, spd_eps=1e-6
            )
            if total_e is not None:
                total_e = total_e + res.energy.to(torch.float32)
            if grad is not None:
                grad[sl] = res.grad.to(torch.float32)
            if hess6 is not None and res.hess6 is not None:
                hess6[sl] = res.hess6.to(torch.float32)

        if sys.tet is not None:
            sl = sys.slices["tet"].sl
            if sys.device.type == "cuda":
                e_t, g_t, h_t = sys.tet.eval_all(
                    x[sl], inertial[sl], current[sl],
                    need_energy=need_energy, need_grad=need_grad, need_hess=need_hess,
                )
            else:
                e_t, g_t, h_t = _tet_eval_cpu_torch(
                    sys.tet, x[sl], inertial[sl], current[sl],
                    need_energy=need_energy, need_grad=need_grad, need_hess=need_hess,
                )
            if total_e is not None and e_t is not None:
                total_e = total_e + e_t
            if grad is not None and g_t is not None:
                grad[sl] = g_t
            if hess6 is not None and h_t is not None:
                hess6[sl] = h_t

        if sys.cloth_model is not None:
            sl = sys.slices["cloth"].sl
            xc, ic, cc = x[sl], inertial[sl], current[sl]
            if sys.device.type == "cuda" and sys.cloth_energy is not None:
                if need_energy:
                    e_c, _ = sys.cloth_energy.evaluate(
                        xc, ic, cc, None, cloth_pairs=sys._empty_pairs, cloth_stiffness=0.0, body_stiffness=0.0,
                    )
                    assert total_e is not None
                    total_e = total_e + e_c
                if need_grad:
                    g_c = sys.cloth_energy.gradient(
                        xc, ic, cc, None, cloth_pairs=sys._empty_pairs, cloth_stiffness=0.0, body_stiffness=0.0,
                    )
                    assert grad is not None
                    grad[sl] = g_c
                if need_hess:
                    from ..energy.cloth_hessian import cloth_block_hessian6

                    h_c, _ = cloth_block_hessian6(
                        sys.cloth_model, xc, cloth_pairs=None, body_stiffness=0.0, cloth_stiffness=0.0,
                    )
                    assert hess6 is not None
                    hess6[sl] = h_c
                if sys.cloth_ground_y is not None and sys.cloth_ground_k > 0.0:
                    gap = xc[:, 1] - float(sys.cloth_ground_y)
                    pen = (0.002 - gap).clamp_min(0.0)
                    load = sys.cloth_ground_k * pen * pen
                    if total_e is not None:
                        total_e = total_e + (load * pen / 3.0).sum()
                    if grad is not None:
                        grad[sl, 1] = grad[sl, 1] - load
                    if hess6 is not None:
                        hess6[sl, 1] = hess6[sl, 1] + 2.0 * sys.cloth_ground_k * pen
            else:
                e_c, g_c, h_c = _cloth_eval_cpu_torch(
                    sys, xc, ic, need_energy=need_energy, need_grad=need_grad, need_hess=need_hess
                )
                if total_e is not None and e_c is not None:
                    total_e = total_e + e_c
                if grad is not None and g_c is not None:
                    grad[sl] = g_c
                if hess6 is not None and h_c is not None:
                    hess6[sl] = h_c

        if sys.rod is not None:
            sl = sys.slices["rod"].sl
            e_r, g_r, h_r = sys.rod.eval_all(
                x[sl], inertial[sl], current[sl],
                need_energy=need_energy, need_grad=need_grad, need_hess=need_hess,
            )
            if total_e is not None and e_r is not None:
                total_e = total_e + e_r
            if grad is not None and g_r is not None:
                grad[sl] = g_r
            if hess6 is not None and h_r is not None:
                hess6[sl] = h_r

        # Cross-domain Body -> Vertex couplings
        for (b_nodes, w_a, v_idx, stiff), (b_uniq, v_uniq) in zip(sys._bv_prepared, sys._bv_uniq):
            q_sel = x[b_nodes]
            p_a = (w_a.unsqueeze(-1) * q_sel).sum(dim=1)
            diff = p_a - x[v_idx]
            if total_e is not None:
                total_e = total_e + 0.5 * (stiff * diff.square().sum(dim=-1)).sum()
            if grad is not None:
                f = stiff.unsqueeze(-1) * diff
                g_body = (w_a.unsqueeze(-1) * f.unsqueeze(1)).reshape(-1, 3)
                flat_b = b_nodes.reshape(-1)
                if b_uniq:
                    grad[flat_b] = grad[flat_b] + g_body
                else:
                    grad.index_add_(0, flat_b, g_body)
                if v_uniq:
                    grad[v_idx] = grad[v_idx] - f
                else:
                    grad.index_add_(0, v_idx, -f)
        if hess6 is not None and sys._bv_hess_idx is not None and sys._bv_hess_diag is not None:
            hess6[sys._bv_hess_idx, :3] = hess6[sys._bv_hess_idx, :3] + sys._bv_hess_diag

        # Cross-domain Vertex <-> Vertex springs
        for sp, _a_uniq, _b_uniq, _ab_disjoint, _e_buf in sys._vs_prepared:
            diff = x[sp.vertex_a] - x[sp.vertex_b]
            k = sp.stiffness
            if sp.rest_length is None:
                if total_e is not None:
                    total_e = total_e + 0.5 * (k * diff.square().sum(dim=-1)).sum()
                if grad is not None:
                    f = k.unsqueeze(-1) * diff
                    grad.index_add_(0, sp.vertex_a, f)
                    grad.index_add_(0, sp.vertex_b, -f)
                if hess6 is not None:
                    k3 = k.unsqueeze(-1).expand(-1, 3)
                    hess6[:, :3].index_add_(0, sp.vertex_a, k3)
                    hess6[:, :3].index_add_(0, sp.vertex_b, k3)
            else:
                dist = diff.norm(dim=-1).clamp_min(1e-8)
                stretch = dist - sp.rest_length
                n_hat = diff / dist.unsqueeze(-1)
                if total_e is not None:
                    total_e = total_e + 0.5 * (k * stretch.square()).sum()
                if grad is not None:
                    f = (k * stretch).unsqueeze(-1) * n_hat
                    grad.index_add_(0, sp.vertex_a, f)
                    grad.index_add_(0, sp.vertex_b, -f)
                if hess6 is not None:
                    geo = (k * (stretch / dist).clamp_min(0.0)).unsqueeze(-1)
                    k_n = (k - geo.squeeze(-1)).clamp_min(0.0)
                    h_sp = torch.stack(
                        (
                            geo.squeeze(-1) + k_n * n_hat[:, 0] * n_hat[:, 0],
                            geo.squeeze(-1) + k_n * n_hat[:, 1] * n_hat[:, 1],
                            geo.squeeze(-1) + k_n * n_hat[:, 2] * n_hat[:, 2],
                            k_n * n_hat[:, 0] * n_hat[:, 1],
                            k_n * n_hat[:, 0] * n_hat[:, 2],
                            k_n * n_hat[:, 1] * n_hat[:, 2],
                        ),
                        dim=-1,
                    )
                    hess6.index_add_(0, sp.vertex_a, h_sp)
                    hess6.index_add_(0, sp.vertex_b, h_sp)

        if prof is not None:
            if self._sync_profile:
                _sync(sys.device)
            t_non_ipc1 = time.perf_counter()
            if need_grad or need_hess:
                prof.add("eval_non_ipc_ms", (t_non_ipc1 - t_non_ipc0) * 1000.0)

        # Surface IPC + friction
        if (
            sys.surface_ipc_engine is not None
            and sys.surface_ipc_config is not None
            and sys.surface_ipc_config.stiffness > 0.0
        ):
            t_ipc0 = time.perf_counter()
            ct = sys.surface_ipc_engine.eval_all(
                x, current, need_grad=need_grad, need_hess=need_hess, need_edges=False, project_spd=True,
            )
            if total_e is not None:
                total_e = total_e + ct.energy.to(torch.float32)
            if grad is not None and ct.grad is not None:
                grad.add_(ct.grad.to(torch.float32))
            if hess6 is not None and ct.hess6 is not None:
                hess6.add_(ct.hess6.to(torch.float32))
            sys.last_abd_contact_hess12 = None if ct.abd_hess12 is None else ct.abd_hess12.to(torch.float32)
            sys.last_contact_edges = ct.active_edges
            if prof is not None:
                if self._sync_profile:
                    _sync(sys.device)
                t_ipc1 = time.perf_counter()
                if need_grad or need_hess:
                    prof.add("eval_ipc_ms", (t_ipc1 - t_ipc0) * 1000.0)
                else:
                    prof.add("line_search_ms", (t_ipc1 - t_non_ipc0) * 1000.0)
        elif prof is not None and not (need_grad or need_hess):
            if self._sync_profile:
                _sync(sys.device)
            prof.add("line_search_ms", (time.perf_counter() - t_non_ipc0) * 1000.0)

        if hess6 is not None:
            trace = hess6[:, 0] + hess6[:, 1] + hess6[:, 2]
            shift = (trace * 1e-6).clamp_min(1e-6)
            hess6[:, 0] += shift
            hess6[:, 1] += shift
            hess6[:, 2] += shift

        return total_e, grad, hess6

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
        return self._eval_f32_split(
            x, inertial, current,
            need_energy=need_energy, need_grad=need_grad, need_hess=need_hess,
        )

    def _eval_energy_f64_differentiable(
        self,
        x64: torch.Tensor,
        i64: torch.Tensor,
        c64: torch.Tensor,
        ctx: StepContext,
        *,
        x_lag: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Differentiable float64 energy hook used by ``DampedNewtonCCDSolver`` and reference solves."""
        del ctx, x_lag
        return self.system.energy_f64(x64, i64, c64)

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
        e64, g64, _ = self.system.eval_f64(
            x, inertial, current, need_grad=need_grad, need_hess_diag=False
        )
        h64: torch.Tensor | None = None
        if need_hess_diag:
            _, _, h32 = self.eval_f32(
                x.detach().float(), inertial.detach().float(), current.detach().float(), ctx,
                need_energy=False, need_grad=False, need_hess=True,
            )
            assert h32 is not None
            h64 = h32.to(dtype=torch.float64)
        return e64, g64, h64

    @torch.no_grad()
    def extract_dynamic_contact_pack(
        self,
        x_cand: torch.Tensor,
        x_prev: torch.Tensor,
        ctx: StepContext,
    ) -> DynamicContactPack | None:
        """Extract live dynamic contact stencils + 12x12 ABD contact blocks for SA-AMG."""
        del ctx
        ipc = self.system.surface_ipc_engine
        if ipc is None:
            return None
        prof = self._stage_profiler
        if prof is not None and self._sync_profile:
            _sync(self.device)
        t0 = time.perf_counter()
        pack = extract_surface_ipc_contact_pack(
            ipc,
            x_cand,
            x_prev,
            abd_contact_h12=self.system.last_abd_contact_hess12,
            include_abd_h12=True,
        )
        if prof is not None:
            if self._sync_profile:
                _sync(self.device)
            prof.add("contact_pack_ms", (time.perf_counter() - t0) * 1000.0)
        return pack

    @torch.no_grad()
    def project_dat(
        self,
        x_proposed: torch.Tensor,
        x_current: torch.Tensor,
        body_pos: torch.Tensor | None,
        body_target: torch.Tensor | None,
        ctx: StepContext,
    ) -> ProjectionOutcome:
        del body_target, ctx
        if self.system.rigid_dat is None:
            return ProjectionOutcome(
                positions=x_proposed,
                body_positions=body_pos,
                needs_refresh=False,
                clipped_mask=torch.zeros(self.num_nodes, dtype=torch.bool, device=x_proposed.device),
                contact_normals=torch.zeros_like(x_proposed),
            )
        prof = self._stage_profiler
        if prof is not None and self._sync_profile:
            _sync(self.device)
        t0 = time.perf_counter()
        res = self.system.project_dat(x_proposed, x_current)
        if prof is not None:
            if self._sync_profile:
                _sync(self.device)
            prof.add("dat_ms", (time.perf_counter() - t0) * 1000.0)
        delta = res.positions - x_proposed
        clipped = delta.norm(dim=-1) > 1e-7
        n_norm = delta.norm(dim=-1, keepdim=True)
        normals = torch.where(n_norm > 1e-12, delta / n_norm.clamp_min(1e-12), torch.zeros_like(delta))
        return ProjectionOutcome(
            positions=res.positions,
            body_positions=body_pos,
            needs_refresh=False,
            clipped_mask=clipped,
            contact_normals=normals,
        )

    @torch.no_grad()
    def min_surface_distance_m(self, x: torch.Tensor) -> float:
        """Minimum cross-body/cross-domain VT distance (metres) on the unified surface mesh."""
        ipc = self.system.surface_ipc_engine
        if ipc is None or ipc.num_surface_verts == 0 or ipc.faces.numel() == 0:
            return float("inf")
        x_s = ipc.embed_surface(x.detach().to(device=self.device, dtype=torch.float64))
        vt_v, vt_f, _, _ = ipc.detect_candidates(x_s, search_radius=max(0.015, 4.0 * float(ipc.config.d_hat)))
        if vt_v.numel() == 0:
            return float("inf")
        faces = ipc.faces.to(device=self.device)
        sv = torch.stack((vt_v, faces[vt_f, 0], faces[vt_f, 1], faces[vt_f, 2]), dim=-1)
        xs = x_s[sv]
        _, _, _, d2 = _classify_vt(xs[:, 0], xs[:, 1], xs[:, 2], xs[:, 3])
        return float(torch.sqrt(d2.clamp_min(0.0)).min().item())

    @torch.no_grad()
    def audit_penetrations(
        self,
        x_prev: torch.Tensor,
        x_curr: torch.Tensor,
        body_prev: torch.Tensor | None = None,
        body_curr: torch.Tensor | None = None,
    ) -> PenetrationReport:
        del body_prev, body_curr
        if self.system.surface_ipc_engine is None:
            return PenetrationReport(0, 0, 0, float("inf"))
        pen_end = self.system.count_surface_intersections(x_curr)
        x_mid = 0.5 * (x_prev.detach() + x_curr.detach())
        pen_mid = self.system.count_surface_intersections(x_mid)
        tun = max(0, pen_mid - pen_end) if pen_end == 0 else pen_mid
        min_d = self.min_surface_distance_m(x_curr)
        return PenetrationReport(
            body_penetrations=0,
            self_intersections=int(pen_end),
            tunneling_events=int(tun),
            min_clearance_m=min_d,
        )

    @torch.no_grad()
    def solve_reference_step(
        self,
        x_curr: torch.Tensor,
        v_curr: torch.Tensor,
        ctrl: FrameControl,
        ctx: StepContext,
        *,
        max_iter: int = 50,
        dense_dof_limit: int = 900,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Solve one frame to high precision in float64 via ``solve_coupled_reference``."""
        del ctx
        x_c = x_curr.detach().to(device=self.device, dtype=torch.float32)
        v_c = v_curr.detach().to(device=self.device, dtype=torch.float32)
        inertial = self.predict(x_c, v_c, ctrl)
        x0 = inertial.clone()
        if self.system.rigid_dat is not None:
            x0 = self.system.project_dat(x0, x_c).positions
            if ctrl.pin_targets is not None and bool(self.pinned.any()):
                x_pin = x0.clone()
                x_pin[self.pinned] = ctrl.pin_targets.to(device=self.device, dtype=torch.float32)
                if self.system.count_surface_intersections(x_pin) == 0:
                    x0 = x_pin
        t0 = time.perf_counter()
        if self.device.type == "cuda":
            _sync(self.device)
        need_cpu_patch = (self.device.type != "cuda") and (
            self.system.tet is not None or self.system.cloth_model is not None
        )
        orig_eval_all = self.system.eval_all if need_cpu_patch else None
        if need_cpu_patch:
            cast(Any, self.system).eval_all = self._eval_f32_split
        try:
            x_sol, info = solve_coupled_reference(
                self.system,
                x0,
                inertial,
                x_c,
                pin_targets=ctrl.pin_targets,
                max_iter=max_iter,
                dense_dof_limit=dense_dof_limit,
                return_f64=False,
            )
        finally:
            if need_cpu_patch and orig_eval_all is not None:
                cast(Any, self.system).eval_all = orig_eval_all
        if self.device.type == "cuda":
            _sync(self.device)
        info["wall_ms"] = (time.perf_counter() - t0) * 1000.0
        return x_sol, info

    @torch.no_grad()
    def frame_telemetry(
        self,
        x_prev: torch.Tensor,
        x_curr: torch.Tensor,
        *,
        step_wall_ms: float = 0.0,
        stage_ms: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Compute comprehensive per-frame physics & user-story telemetry."""
        x_c = x_curr.detach().to(device=self.device, dtype=torch.float32)
        x_p = x_prev.detach().to(device=self.device, dtype=torch.float32)
        rep = self.audit_penetrations(x_p, x_c)
        cm = self.system.coupling_metrics(x_c)

        out: dict[str, Any] = {
            "penetrations": int(rep.self_intersections + rep.body_penetrations),
            "tunneling": int(rep.tunneling_events),
            "min_surface_dist_mm": float(rep.min_clearance_m * 1000.0) if math.isfinite(rep.min_clearance_m) else -1.0,
            "ortho_err_rms": float(cm["ortho_err_rms"]),
            "joint_drift_max_mm": float(cm["joint_drift_max_mm"]),
            "interface_drift_max_mm": float(cm["interface_drift_max_mm"]),
            "inv_tet_frac": float(cm["inv_tet_frac"]),
            "step_wall_ms": float(step_wall_ms),
        }

        if self.system.abd is not None:
            sl_a = self.system.slices["abd"].sl
            q_a = x_c[sl_a]
            am = abd_metrics(q_a, self.system.abd.lengths, self.system.abd.joints)
            out["ortho_err_max"] = float(am["ortho_err_max"])

            max_ov_rad = 0.0
            for lim in self.limits_f32:
                ov = lim.overshoot(q_a, self.system.abd.lengths)
                if ov.numel() > 0:
                    max_ov_rad = max(max_ov_rad, float(ov.max().item()))
            out["joint_limit_overshoot_rad"] = max_ov_rad
            out["joint_limit_overshoot_deg"] = math.degrees(max_ov_rad)

            rev_angles: list[float] = []
            for rj in self.revolute_joints_f32:
                ang = rj.angle(q_a, self.system.abd.lengths)
                rev_angles.extend(math.degrees(float(a.item())) for a in ang.reshape(-1))
            out["revolute_angles_deg"] = rev_angles

            if self.object_body_id is not None and self._obj_init_pos64 is not None and self._obj_init_rot64 is not None:
                q_a64 = q_a.double()
                pos64 = q_a64[4 * self.object_body_id]
                a64 = affine_matrices(q_a64, self.system.abd.lengths.double())[self.object_body_id]
                r64 = _polar_rotation_f64(a64)
                out["obj_pos_m"] = [float(pos64[0].item()), float(pos64[1].item()), float(pos64[2].item())]
                out["obj_lift_mm"] = float((pos64[1] - self._obj_init_pos64[1]).item()) * 1000.0
                out["obj_rot_deg"] = _rotation_angle_deg(r64, self._obj_init_rot64)
                out["obj_yaw_deg"] = _yaw_deg_about_y(r64, self._obj_init_rot64)

        if self.system.cloth_model is not None:
            sl_c = self.system.slices["cloth"].sl
            xc = x_c[sl_c]
            if self.cloth_tracked_vertex_ids:
                idx = torch.tensor(self.cloth_tracked_vertex_ids, dtype=torch.int64, device=self.device)
                pts = xc[idx]
                out["cloth_tracked_x_mm"] = float(pts[:, 0].mean().item()) * 1000.0
                out["cloth_tracked_y_mm"] = float(pts[:, 1].mean().item()) * 1000.0
                out["cloth_tracked_z_mm"] = float(pts[:, 2].mean().item()) * 1000.0
            if len(self.cloth_layer_sizes) >= 2:
                n0 = self.cloth_layer_sizes[0]
                n1 = self.cloth_layer_sizes[1]
                layer0 = xc[:n0]
                layer1 = xc[n0 : n0 + n1]
                out["cloth_layer0_com_y_mm"] = float(layer0[:, 1].mean().item()) * 1000.0
                out["cloth_layer1_com_y_mm"] = float(layer1[:, 1].mean().item()) * 1000.0
                out["cloth_layer1_min_y_mm"] = float(layer1[:, 1].min().item()) * 1000.0
                if self.system.tet is not None:
                    sl_t = self.system.slices["tet"].sl
                    xt = x_c[sl_t]
                    # Min Euclidean distance between top cloth vertices and soft tet fingerpads
                    d_mat = torch.cdist(layer1, xt)
                    out["cloth_pad_min_dist_mm"] = float(d_mat.min().item()) * 1000.0

        if stage_ms is not None:
            out["stage_ms"] = dict(stage_ms)
        return out


@torch.no_grad()
def profile_dynamic_contact_step(
    problem: CoupledHOIBenchProblem,
    solver: Any,
    x_curr: torch.Tensor,
    v_curr: torch.Tensor,
    ctrl: FrameControl,
    ctx: StepContext,
    *,
    K: int,
) -> tuple[Any, dict[str, float]]:
    """Run one ``DynamicContactLearnedNeDOSolver.solve_step`` with exact stage-by-stage GPU timing.

    Breaks down:
      * ``eval_ipc_ms`` (UnifiedSurfaceIPC eval_all)
      * ``eval_non_ipc_ms`` (ABD + Tet + Cloth + Couplings)
      * ``contact_pack_ms`` (extract_surface_ipc_contact_pack)
      * ``dat_ms`` (RigidConsistentDAT.project)
      * ``amg_ms`` (DynamicContactSAAMG preconditioner inside runner)
      * ``gnn_ms`` (MultigridOptimizer forward + Krylov inside runner)
      * ``line_search_ms`` (Armijo backtracking energy evals)
    """
    from ..nn import dynamic_contact_amg as _dc_amg

    stats = StageTimingStats()
    problem.enable_stage_profiling(stats, sync_cuda=(problem.device.type == "cuda"))

    runner = getattr(solver, "runner", None)
    orig_amg_fn = _dc_amg.dynamic_contact_sa_amg_step

    def _timed_amg_step(*args: Any, **kwargs: Any) -> Any:
        is_cap = problem.device.type == "cuda" and torch.cuda.is_current_stream_capturing()
        if problem.device.type == "cuda" and (not is_cap):
            _sync(problem.device)
        ta0 = time.perf_counter()
        res = orig_amg_fn(*args, **kwargs)
        if problem.device.type == "cuda" and (not is_cap):
            _sync(problem.device)
        stats.add("amg_ms", (time.perf_counter() - ta0) * 1000.0)
        return res

    class _TimedRunnerProxy:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            amg_before = stats.amg_ms
            if problem.device.type == "cuda":
                _sync(problem.device)
            tr0 = time.perf_counter()
            res = self._inner(*args, **kwargs)
            if problem.device.type == "cuda":
                _sync(problem.device)
            total_r = (time.perf_counter() - tr0) * 1000.0
            amg_delta = stats.amg_ms - amg_before
            stats.add("gnn_ms", max(0.0, total_r - amg_delta))
            return res

        def __getattr__(self, item: str) -> Any:
            return getattr(self._inner, item)

    cast(Any, _dc_amg).dynamic_contact_sa_amg_step = _timed_amg_step
    if runner is not None:
        solver.runner = _TimedRunnerProxy(runner)

    try:
        outcome = solver.solve_step(problem, x_curr, v_curr, None, ctrl, ctx, K=K)
    finally:
        problem.enable_stage_profiling(None)
        cast(Any, _dc_amg).dynamic_contact_sa_amg_step = orig_amg_fn
        if runner is not None:
            solver.runner = runner

    return outcome, stats.to_dict()


__all__ = [
    "CoupledHOIBenchProblem",
    "StageTimingStats",
    "profile_dynamic_contact_step",
]
