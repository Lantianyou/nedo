"""Offline certified classical reference solver & trajectory cache for eval-v2.

Hard rules enforced by construction:
1. NEVER uses any learned model (even at high K) as a reference fallback.
2. Every cached reference trajectory carries a `RefCertificate` recording the
   classical solver name, dt, contact mode, iteration count, and actual terminal
   residual across every frame `0..T-1`.
3. Any scene where the classical solver fails to converge is marked
   `status="INVALID_EXAM"` and rejected as a physical accuracy benchmark.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..energy.tet_hessian import tet_deformation_det
from ..physics.abd import abd_metrics, embed_positions
from ..physics.coupled import CoupledSystem, solve_coupled_reference

EVAL_REF_VERSION = "v2.1"

# Strict full-frame float64 certification thresholds (ALL must hold via AND):
# - mono_rate == 1.0: every frame strictly float64 energy-monotone
# - rel_precond_grad: p95 <= 1e-3 and max <= 5e-3 (99.9% / 99.5% stiffness-scaled residual reduction)
# - true coupled Newton step ||H^{-1} g||_max: p95 <= 1e-4 m (0.1 mm) and max <= 5e-4 m (0.5 mm)
# - min_det_F > 0.0: strictly zero tetrahedral inversions across all rollout frames
CERT_REL_PRE_P95_MAX = 1e-3
CERT_REL_PRE_MAX = 5e-3
CERT_TRUE_DX_P95_M_MAX = 1e-4
CERT_TRUE_DX_MAX_M_MAX = 5e-4
CERT_EQ_PRE_G_FLOOR = 1e-6


@dataclass(frozen=True)
class RefCertificate:
    scene: str
    combination: str
    solver_name: str
    dt: float
    contact_model: str
    dat: bool
    n_frames: int
    max_iter_per_frame: int
    restarts: int
    converged: bool
    status: str  # "CERTIFIED" | "INVALID_EXAM"
    final_grad_rms_max: float
    final_grad_rms_p95: float
    final_precond_grad_rms_max: float
    final_precond_grad_rms_p95: float
    rel_precond_grad_p95: float
    final_newton_dx_p95_m: float
    energy_monotone_rate: float
    min_det_F_min: float | None
    max_penetration_mm: float
    abd_ortho_rms_max: float | None
    scene_sha256: str
    eval_ref_version: str = EVAL_REF_VERSION
    rel_precond_grad_max: float = 0.0
    final_newton_dx_max_m: float = 0.0
    diag_newton_dx_p95_m: float = 0.0


def _scene_fingerprint(sys_c: CoupledSystem, n_frames: int) -> str:
    """Deterministic scene hash immune to 1-ULP GPU atomicAdd rounding in vertex_mass / inertia_diag."""
    h = hashlib.sha256()
    h.update(f"ref={EVAL_REF_VERSION}|".encode())
    h.update(sys_c.name.encode("utf-8"))
    h.update(f"|dt={sys_c.dt:.12g}|n={sys_c.num_nodes}|T={n_frames}".encode())
    pos_q = np.round(sys_c.initial_positions.detach().cpu().numpy().astype(np.float64) * 1e5).astype(np.int64)
    vel_q = np.round(sys_c.initial_velocity.detach().cpu().numpy().astype(np.float64) * 1e5).astype(np.int64)
    inert_np = sys_c.inertia_diag.detach().cpu().numpy().astype(np.float64)
    inert_q = ",".join(f"{float(v):.5e}" for v in inert_np)
    h.update(pos_q.tobytes())
    h.update(vel_q.tobytes())
    h.update(sys_c.pinned.detach().cpu().numpy().astype(np.bool_).tobytes())
    h.update(inert_q.encode("ascii"))
    return h.hexdigest()[:16]


@torch.no_grad()
def compute_coupled_momenta(sys_c: CoupledSystem, x: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Compute total linear momentum P (3,), angular momentum L around CoM (3,), and total mass M."""
    pos_parts: list[torch.Tensor] = []
    vel_parts: list[torch.Tensor] = []
    mass_parts: list[torch.Tensor] = []

    if sys_c.abd is not None:
        sl = sys_c.slices["abd"].sl
        q = x[sl].reshape(sys_c.abd.num_bodies, 4, 3)
        qv = v[sl].reshape(sys_c.abd.num_bodies, 4, 3)
        # Body CoM position & velocity are node 0 of each 4-node affine body
        p_b = q[:, 0, :]
        v_b = qv[:, 0, :]
        m_b = sys_c.abd.masses.to(device=x.device, dtype=x.dtype)
        pos_parts.append(p_b)
        vel_parts.append(v_b)
        mass_parts.append(m_b)

    if sys_c.tet is not None:
        sl = sys_c.slices["tet"].sl
        pos_parts.append(x[sl])
        vel_parts.append(v[sl])
        mass_parts.append(sys_c.tet.vertex_mass.to(device=x.device, dtype=x.dtype))

    if sys_c.cloth_model is not None:
        sl = sys_c.slices["cloth"].sl
        pos_parts.append(x[sl])
        vel_parts.append(v[sl])
        mass_parts.append(sys_c.cloth_model.vertex_mass.to(device=x.device, dtype=x.dtype))

    if sys_c.rod is not None:
        sl = sys_c.slices["rod"].sl
        pos_parts.append(x[sl])
        vel_parts.append(v[sl])
        mass_parts.append(sys_c.rod.vertex_mass.to(device=x.device, dtype=x.dtype))

    all_p = torch.cat(pos_parts, dim=0)
    all_v = torch.cat(vel_parts, dim=0)
    all_m = torch.cat(mass_parts, dim=0)
    m_tot = float(all_m.sum().item())
    if m_tot <= 1e-12:
        z = torch.zeros(3, device=x.device, dtype=torch.float64)
        return z, z, 0.0

    m64 = all_m.double().unsqueeze(-1)
    p64 = all_p.double()
    v64 = all_v.double()
    lin_p = (m64 * v64).sum(dim=0)
    com = (m64 * p64).sum(dim=0) / m_tot
    ang_l = torch.linalg.cross(p64 - com.unsqueeze(0), m64 * v64, dim=-1).sum(dim=0)

    # Add ABD internal rigid spin angular momentum (sum over 3 body axes weighted by affine inertia)
    if sys_c.abd is not None:
        sl = sys_c.slices["abd"].sl
        q = x[sl].reshape(sys_c.abd.num_bodies, 4, 3).double()
        qv = v[sl].reshape(sys_c.abd.num_bodies, 4, 3).double()
        lengths = sys_c.abd.lengths.to(device=x.device, dtype=torch.float64)
        ext = sys_c.abd.extents.to(device=x.device, dtype=torch.float64)
        m_b = sys_c.abd.masses.to(device=x.device, dtype=torch.float64)
        # Basis vectors a1, a2, a3 and their velocities da1, da2, da3 (normalized by length)
        a_cols = (q[:, 1:4, :] - q[:, 0:1, :]) / lengths.view(-1, 1, 1).clamp_min(1e-8)
        da_cols = (qv[:, 1:4, :] - qv[:, 0:1, :]) / lengths.view(-1, 1, 1).clamp_min(1e-8)
        # Second moment along local axes for box of extents (Lx, Ly, Lz): m * L_k^2 / 12
        j_axis = m_b.unsqueeze(-1) * (ext ** 2) / 12.0  # (B, 3)
        for k in range(3):
            ang_l = ang_l + (j_axis[:, k].unsqueeze(-1) * torch.linalg.cross(a_cols[:, k, :], da_cols[:, k, :], dim=-1)).sum(dim=0)

    return lin_p, ang_l, m_tot


@torch.no_grad()
def compute_coupled_contact_diagnostics(sys_c: CoupledSystem, x: torch.Tensor) -> dict[str, Any]:
    """Compute max penetration depth (mm), penetrating node fraction, and net contact force vector."""
    max_pen_m = 0.0
    pen_nodes = 0
    total_contact_nodes = 0
    net_force = torch.zeros(3, dtype=torch.float64, device=x.device)

    if sys_c.abd is not None and sys_c.abd.ground_k > 0.0 and sys_c.abd.contact_body_ids.numel() > 0:
        q_abd = x[sys_c.slices["abd"].sl]
        pts = embed_positions(q_abd, sys_c.abd.contact_body_ids, sys_c.abd.contact_local, sys_c.abd.lengths)
        gap = (pts[:, 1] - float(sys_c.abd.ground_y)) - float(sys_c.abd.ground_radius)
        pen = (-gap).clamp_min(0.0)
        total_contact_nodes += len(pen)
        pen_nodes += int((pen > 0.0).sum().item())
        if len(pen):
            max_pen_m = max(max_pen_m, float(pen.max().item()))
            net_force[1] += float((float(sys_c.abd.ground_k) * pen).double().sum().item())

    if sys_c.tet is not None and sys_c.tet.has_ground and sys_c.tet.ground_k > 0.0:
        xt = x[sys_c.slices["tet"].sl]
        gap = (xt[:, 1] - float(sys_c.tet.ground_y)) - float(sys_c.tet.ground_radius)
        pen = (-gap).clamp_min(0.0)
        total_contact_nodes += len(pen)
        pen_nodes += int((pen > 0.0).sum().item())
        if len(pen):
            max_pen_m = max(max_pen_m, float(pen.max().item()))
            net_force[1] += float((float(sys_c.tet.ground_k) * pen).double().sum().item())

    if sys_c.cloth_model is not None and sys_c.cloth_ground_y is not None and sys_c.cloth_ground_k > 0.0:
        xc = x[sys_c.slices["cloth"].sl]
        gap = (xc[:, 1] - float(sys_c.cloth_ground_y)) - 0.002
        pen = (-gap).clamp_min(0.0)
        total_contact_nodes += len(pen)
        pen_nodes += int((pen > 0.0).sum().item())
        if len(pen):
            max_pen_m = max(max_pen_m, float(pen.max().item()))
            net_force[1] += float((float(sys_c.cloth_ground_k) * pen).double().sum().item())

    if sys_c.rod is not None and sys_c.rod.has_ground and sys_c.rod.ground_k > 0.0:
        xr = x[sys_c.slices["rod"].sl]
        gap = (xr[:, 1] - float(sys_c.rod.ground_y)) - float(sys_c.rod.ground_radius)
        pen = (-gap).clamp_min(0.0)
        total_contact_nodes += len(pen)
        pen_nodes += int((pen > 0.0).sum().item())
        if len(pen):
            max_pen_m = max(max_pen_m, float(pen.max().item()))
            net_force[1] += float((float(sys_c.rod.ground_k) * pen).double().sum().item())

    return {
        "max_penetration_mm": max_pen_m * 1000.0,
        "pen_node_frac": pen_nodes / max(1, total_contact_nodes),
        "net_contact_force": net_force,
    }


def _solve_coupled_certified_step(
    sys_c: CoupledSystem,
    candidate: torch.Tensor,
    inertial: torch.Tensor,
    current: torch.Tensor,
    *,
    pin_targets: torch.Tensor | None,
    max_iter: int = 60,
    max_restarts: int = 3,
    rel_pre_tol: float = 1e-7,
    true_dx_tol: float = 1e-8,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Multi-restart exact float64 Newton / Newton-PCG classical reference solver (never learned!)."""
    x_cur = candidate.detach().to(device=sys_c.device, dtype=torch.float64).clone()
    i64 = inertial.detach().to(device=sys_c.device, dtype=torch.float64)
    c64 = current.detach().to(device=sys_c.device, dtype=torch.float64)
    pin_t64 = None if pin_targets is None else pin_targets.detach().to(device=sys_c.device, dtype=torch.float64)

    e0_t, g0_t, h0_t = sys_c.eval_f64(x_cur, i64, c64, need_grad=True, need_hess_diag=True)
    assert g0_t is not None and h0_t is not None
    free = ~sys_c.pinned
    e0 = float(e0_t.item())
    g0_rms = float(g0_t[free].square().mean().sqrt().item()) if bool(free.any()) else 0.0
    hd0 = ((h0_t[free, 0] + h0_t[free, 1] + h0_t[free, 2]) / 3.0).clamp_min(1e-12).unsqueeze(-1)
    pre_g0 = float((g0_t[free] * hd0.rsqrt()).square().mean().sqrt().item()) if bool(free.any()) else 0.0

    best_x = x_cur
    best_e = e0
    best_g = g0_rms
    best_pre_g = pre_g0
    best_dx = float("inf")
    restarts_used = 0

    for restart in range(max_restarts):
        restarts_used = restart + 1
        x_sol, info = solve_coupled_reference(
            sys_c, x_cur, i64, c64, pin_targets=pin_t64, max_iter=max_iter, return_f64=True,
        )
        e_s = float(info["e_star"])
        g_s = float(info["g_star_rms"])
        pg_s = float(info.get("pre_g_star", pre_g0))
        dx_s = float(info.get("true_newton_dx_max_m", float("inf")))
        if math.isfinite(e_s) and e_s <= best_e + 1e-11 * max(abs(best_e), 1.0):
            best_x = x_sol
            best_e = e_s
            best_g = g_s
            best_pre_g = pg_s
            best_dx = dx_s
            x_cur = x_sol.detach().clone()
        rel_pg = best_pre_g / max(pre_g0, 1e-12)
        if (rel_pg <= rel_pre_tol and best_dx <= true_dx_tol) or best_g <= 1e-9:
            break

    return best_x, {
        "e0": e0,
        "e_star": best_e,
        "g0_rms": g0_rms,
        "g_star_rms": best_g,
        "pre_g0": pre_g0,
        "pre_g_star": best_pre_g,
        "rel_pre_g": best_pre_g / max(pre_g0, 1e-12),
        "true_newton_dx_max_m": best_dx,
        "restarts": float(restarts_used),
    }


@torch.no_grad()
def certify_coupled_trajectory(
    sys_c: CoupledSystem,
    payload: dict[str, Any],
    *,
    solver_name: str | None = None,
    max_iter: int = 60,
    max_restarts: int = 3,
    scene_sha256: str | None = None,
) -> RefCertificate:
    """Strictly certify ALL frames of a coupled reference trajectory in float64.

    Re-evaluates every rollout frame ``f = 0..T-1`` in float64 using the exact coupled
    incremental potential and full coupled Hessian Newton step ``||H^{-1} g||_max`` (never
    certifying on diagonal ``|g / H_diag|`` alone). Rejects any stalled float32 L-BFGS
    trajectory such as the frozen eval-v2 ``coupled_abd_tet_2link_dt60`` cache.
    """
    x_raw = payload.get("x_traj_f64", payload["x_traj"])
    x_all = x_raw.detach().to(device=sys_c.device, dtype=torch.float64)
    n_frames = int(x_all.shape[0]) - 1
    free = ~sys_c.pinned
    pin_targets = sys_c.initial_positions[sys_c.pinned].to(device=sys_c.device, dtype=torch.float64) if bool(sys_c.pinned.any()) else None

    g_star_list: list[float] = []
    pre_g_list: list[float] = []
    rel_pre_g_list: list[float] = []
    true_dx_list: list[float] = []
    diag_dx_list: list[float] = []
    monotone_hits = 0
    min_det_f: float | None = None
    max_pen_mm = 0.0
    max_ortho: float | None = None
    all_finite = bool(torch.isfinite(x_all).all())

    v_raw = payload.get("v_traj_f64", payload.get("v_traj"))
    v_all = v_raw.detach().to(device=sys_c.device, dtype=torch.float64) if v_raw is not None else None
    velocity = (
        v_all[0].clone()
        if v_all is not None and len(v_all) > 0
        else sys_c.initial_velocity.to(device=sys_c.device, dtype=torch.float64).clone()
    )

    for f in range(n_frames):
        x_prev = x_all[f]
        x_star = x_all[f + 1]
        if not (bool(torch.isfinite(x_prev).all()) and bool(torch.isfinite(x_star).all())):
            all_finite = False
            break
        if f > 0:
            velocity = (x_all[f] - x_all[f - 1]) / sys_c.dt
        inertial = x_prev + sys_c.dt * velocity
        if pin_targets is not None:
            inertial[sys_c.pinned] = pin_targets

        e0_t, g0_t, h0_t = sys_c.eval_f64(inertial, inertial, x_prev, need_grad=True, need_hess_diag=True)
        assert g0_t is not None and h0_t is not None
        e0 = float(e0_t.item())
        hd0 = ((h0_t[free, 0] + h0_t[free, 1] + h0_t[free, 2]) / 3.0).clamp_min(1e-12).unsqueeze(-1)
        pre_g0 = float((g0_t[free] * hd0.rsqrt()).square().mean().sqrt().item()) if bool(free.any()) else 0.0

        diag = sys_c.true_newton_dx_f64(x_star, inertial, x_prev)
        e_star = diag["energy_f64"]
        g_star = diag["g_rms"]
        pre_gs = diag["pre_g_rms"]
        true_dx = diag["true_dx_max_m"]
        diag_dx = diag["diag_dx_max_m"]
        if not all(math.isfinite(val) for val in (e0, e_star, g_star, pre_gs, true_dx)):
            all_finite = False
            break

        if pre_g0 <= CERT_EQ_PRE_G_FLOOR:
            rel_pg = 0.0 if pre_gs <= CERT_EQ_PRE_G_FLOOR else pre_gs / CERT_EQ_PRE_G_FLOOR
        else:
            rel_pg = pre_gs / pre_g0

        g_star_list.append(g_star)
        pre_g_list.append(pre_gs)
        rel_pre_g_list.append(rel_pg)
        true_dx_list.append(true_dx)
        diag_dx_list.append(diag_dx)
        if e_star <= e0 + 1e-9 * max(abs(e0), 1.0):
            monotone_hits += 1

        cdiag = compute_coupled_contact_diagnostics(sys_c, x_star.float())
        max_pen_mm = max(max_pen_mm, float(cdiag["max_penetration_mm"]))
        if sys_c.tet is not None:
            j = tet_deformation_det(
                x_star[sys_c.slices["tet"].sl],
                sys_c.tet.tets,
                sys_c.tet.dm_inv.to(dtype=torch.float64),
            )
            j_min = float(j.min().item())
            min_det_f = j_min if min_det_f is None else min(min_det_f, j_min)
        if sys_c.abd is not None:
            am = abd_metrics(x_star[sys_c.slices["abd"].sl].float(), sys_c.abd.lengths, sys_c.abd.joints)
            o_val = float(am["ortho_err_rms"])
            max_ortho = o_val if max_ortho is None else max(max_ortho, o_val)

    g_star_arr = np.asarray(g_star_list, dtype=np.float64) if g_star_list else np.asarray([1e9])
    pre_g_arr = np.asarray(pre_g_list, dtype=np.float64) if pre_g_list else np.asarray([1e9])
    rel_pre_arr = np.asarray(rel_pre_g_list, dtype=np.float64) if rel_pre_g_list else np.asarray([1.0])
    true_dx_arr = np.asarray(true_dx_list, dtype=np.float64) if true_dx_list else np.asarray([1e9])
    diag_dx_arr = np.asarray(diag_dx_list, dtype=np.float64) if diag_dx_list else np.asarray([1e9])
    mono_rate = monotone_hits / max(1, n_frames)

    pre_g_p95 = float(np.percentile(pre_g_arr, 95))
    rel_pre_p95 = float(np.percentile(rel_pre_arr, 95))
    rel_pre_max = float(rel_pre_arr.max())
    true_dx_p95 = float(np.percentile(true_dx_arr, 95))
    true_dx_max = float(true_dx_arr.max())
    diag_dx_p95 = float(np.percentile(diag_dx_arr, 95))

    converged = bool(
        all_finite
        and n_frames > 0
        and len(true_dx_list) == n_frames
        and mono_rate >= 1.0 - 1e-9
        and rel_pre_p95 <= CERT_REL_PRE_P95_MAX
        and rel_pre_max <= CERT_REL_PRE_MAX
        and true_dx_p95 <= CERT_TRUE_DX_P95_M_MAX
        and true_dx_max <= CERT_TRUE_DX_MAX_M_MAX
        and (min_det_f is None or min_det_f > 0.0)
    )
    old_cert = payload.get("certificate", {})
    return RefCertificate(
        scene=sys_c.name,
        combination=sys_c.combination,
        solver_name=solver_name or str(old_cert.get("solver_name", "unknown")),
        dt=float(sys_c.dt),
        contact_model="quadratic_ground" if (sys_c.cloth_ground_k > 0 or (sys_c.abd is not None and sys_c.abd.ground_k > 0) or (sys_c.tet is not None and sys_c.tet.has_ground) or (sys_c.rod is not None and sys_c.rod.has_ground)) else "none",
        dat=False,
        n_frames=n_frames,
        max_iter_per_frame=max_iter,
        restarts=max_restarts,
        converged=converged,
        status="CERTIFIED" if converged else "INVALID_EXAM",
        final_grad_rms_max=float(g_star_arr.max()),
        final_grad_rms_p95=float(np.percentile(g_star_arr, 95)),
        final_precond_grad_rms_max=float(pre_g_arr.max()),
        final_precond_grad_rms_p95=pre_g_p95,
        rel_precond_grad_p95=rel_pre_p95,
        final_newton_dx_p95_m=true_dx_p95,
        energy_monotone_rate=float(mono_rate),
        min_det_F_min=min_det_f,
        max_penetration_mm=float(max_pen_mm),
        abd_ortho_rms_max=max_ortho,
        scene_sha256=scene_sha256 or _scene_fingerprint(sys_c, n_frames),
        eval_ref_version=EVAL_REF_VERSION,
        rel_precond_grad_max=rel_pre_max,
        final_newton_dx_max_m=true_dx_max,
        diag_newton_dx_p95_m=diag_dx_p95,
    )


def build_or_load_coupled_ref(
    sys_c: CoupledSystem,
    n_frames: int,
    cache_dir: Path,
    *,
    max_iter: int = 60,
    max_restarts: int = 3,
    force_recompute: bool = False,
) -> dict[str, Any]:
    """Compute or load a certified offline float64 classical reference trajectory for a CoupledSystem."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    fp = _scene_fingerprint(sys_c, n_frames)
    cache_file = cache_dir / f"{sys_c.name}_T{n_frames}_{fp}.pt"

    if cache_file.exists() and not force_recompute:
        payload = torch.load(cache_file, map_location="cpu", weights_only=False)
        cert_d = payload.get("certificate", {})
        if cert_d.get("scene_sha256") == fp and cert_d.get("eval_ref_version") == EVAL_REF_VERSION:
            return payload

    positions = sys_c.initial_positions.detach().to(device=sys_c.device, dtype=torch.float64).clone()
    velocity = sys_c.initial_velocity.detach().to(device=sys_c.device, dtype=torch.float64).clone()
    pin_targets = positions[sys_c.pinned].clone() if bool(sys_c.pinned.any()) else None

    x_traj_f64: list[torch.Tensor] = [positions.detach().cpu()]
    v_traj_f64: list[torch.Tensor] = [velocity.detach().cpu()]
    p0, l0, m_tot = compute_coupled_momenta(sys_c, positions.float(), velocity.float())
    lin_moms: list[torch.Tensor] = [p0.cpu()]
    ang_moms: list[torch.Tensor] = [l0.cpu()]

    e_inits: list[float] = []
    e_stars: list[float] = []
    g0_list: list[float] = []
    g_star_list: list[float] = []
    contact_impulses: list[torch.Tensor] = []

    for _f in range(n_frames):
        inertial = positions + sys_c.dt * velocity
        if pin_targets is not None:
            inertial[sys_c.pinned] = pin_targets
        candidate = inertial.clone()

        x_star, info = _solve_coupled_certified_step(
            sys_c, candidate, inertial, positions,
            pin_targets=pin_targets, max_iter=max_iter, max_restarts=max_restarts,
        )
        if not bool(torch.isfinite(x_star).all()) or not math.isfinite(info["e_star"]):
            break

        e_inits.append(info["e0"])
        e_stars.append(info["e_star"])
        g0_list.append(info["g0_rms"])
        g_star_list.append(info["g_star_rms"])

        velocity = (x_star - positions) / sys_c.dt
        positions = x_star.detach().clone()
        x_traj_f64.append(positions.cpu())
        v_traj_f64.append(velocity.cpu())

        pf, lf, _ = compute_coupled_momenta(sys_c, positions.float(), velocity.float())
        lin_moms.append(pf.cpu())
        ang_moms.append(lf.cpu())

        cdiag = compute_coupled_contact_diagnostics(sys_c, positions.float())
        contact_impulses.append((cdiag["net_contact_force"] * sys_c.dt).cpu())

    x_stack_f64 = torch.stack(x_traj_f64, dim=0)
    v_stack_f64 = torch.stack(v_traj_f64, dim=0)
    payload: dict[str, Any] = {
        "total_mass": float(m_tot),
        "x_traj": x_stack_f64.float(),                      # (T+1, N, 3) float32 for eval/vis compat
        "v_traj": v_stack_f64.float(),                      # (T+1, N, 3)
        "x_traj_f64": x_stack_f64,                          # (T+1, N, 3) exact float64 for certification
        "v_traj_f64": v_stack_f64,
        "lin_mom_traj": torch.stack(lin_moms, dim=0),       # (T+1, 3)
        "ang_mom_traj": torch.stack(ang_moms, dim=0),       # (T+1, 3)
        "contact_impulse_traj": torch.stack(contact_impulses, dim=0) if contact_impulses else torch.zeros((0, 3), dtype=torch.float64),
        "e_init": e_inits,
        "e_star": e_stars,
        "g0_rms": g0_list,
        "g_star_rms": g_star_list,
    }
    cert = certify_coupled_trajectory(
        sys_c,
        payload,
        solver_name=f"solve_coupled_reference(float64_Newton_PCG,max_iter={max_iter},restarts={max_restarts})",
        max_iter=max_iter,
        max_restarts=max_restarts,
        scene_sha256=fp,
    )
    payload["certificate"] = asdict(cert)

    tmp = cache_file.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(cache_file)

    cert_json = cache_dir / f"{sys_c.name}_T{n_frames}_{fp}.cert.json"
    cert_json.write_text(json.dumps(payload["certificate"], indent=2) + "\n", encoding="utf-8")
    return payload


__all__ = [
    "EVAL_REF_VERSION",
    "RefCertificate",
    "build_or_load_coupled_ref",
    "certify_coupled_trajectory",
    "compute_coupled_contact_diagnostics",
    "compute_coupled_momenta",
]
