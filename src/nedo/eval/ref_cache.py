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


def _scene_fingerprint(sys_c: CoupledSystem, n_frames: int) -> str:
    h = hashlib.sha256()
    h.update(sys_c.name.encode("utf-8"))
    h.update(f"|dt={sys_c.dt:.12g}|n={sys_c.num_nodes}|T={n_frames}".encode())
    h.update(sys_c.initial_positions.detach().cpu().numpy().tobytes())
    h.update(sys_c.initial_velocity.detach().cpu().numpy().tobytes())
    h.update(sys_c.pinned.detach().cpu().numpy().tobytes())
    h.update(sys_c.inertia_diag.detach().cpu().numpy().tobytes())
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
    max_iter: int = 250,
    max_restarts: int = 3,
    rel_grad_tol: float = 1e-3,
    abs_grad_tol: float = 1e-4,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Multi-restart preconditioned L-BFGS classical reference solver (never learned!)."""
    x_cur = candidate.detach().clone()
    best_x = x_cur
    e0_t, g0_t, _ = sys_c.eval_all(x_cur, inertial, current, need_energy=True, need_grad=True, need_hess=False)
    assert e0_t is not None and g0_t is not None
    free = ~sys_c.pinned
    e0 = float(e0_t.item())
    g0_rms = float(g0_t[free].square().mean().sqrt().item()) if bool(free.any()) else 0.0
    best_e = e0
    best_g = g0_rms
    restarts_used = 0

    for restart in range(max_restarts):
        restarts_used = restart + 1
        x_sol, info = solve_coupled_reference(
            sys_c, x_cur, inertial, current, pin_targets=pin_targets, max_iter=max_iter,
        )
        e_s = float(info["e_star"])
        g_s = float(info["g_star_rms"])
        if math.isfinite(e_s) and e_s <= best_e + 1e-9:
            best_x = x_sol
            best_e = e_s
            best_g = g_s
            x_cur = x_sol.detach().clone()
        rel_g = best_g / max(g0_rms, 1e-12)
        if best_g <= abs_grad_tol or rel_g <= rel_grad_tol:
            break

    return best_x, {
        "e0": e0,
        "e_star": best_e,
        "g0_rms": g0_rms,
        "g_star_rms": best_g,
        "rel_grad": best_g / max(g0_rms, 1e-12),
        "restarts": float(restarts_used),
    }


def build_or_load_coupled_ref(
    sys_c: CoupledSystem,
    n_frames: int,
    cache_dir: Path,
    *,
    max_iter: int = 250,
    max_restarts: int = 3,
    force_recompute: bool = False,
) -> dict[str, Any]:
    """Compute or load a certified offline classical reference trajectory for a CoupledSystem."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    fp = _scene_fingerprint(sys_c, n_frames)
    cache_file = cache_dir / f"{sys_c.name}_T{n_frames}_{fp}.pt"

    if cache_file.exists() and not force_recompute:
        payload = torch.load(cache_file, map_location="cpu", weights_only=False)
        if payload.get("certificate", {}).get("scene_sha256") == fp:
            return payload

    positions = sys_c.initial_positions.clone()
    velocity = sys_c.initial_velocity.clone()
    pin_targets = sys_c.initial_positions[sys_c.pinned].clone() if bool(sys_c.pinned.any()) else None

    x_traj: list[torch.Tensor] = [positions.detach().cpu()]
    v_traj: list[torch.Tensor] = [velocity.detach().cpu()]
    p0, l0, m_tot = compute_coupled_momenta(sys_c, positions, velocity)
    lin_moms: list[torch.Tensor] = [p0.cpu()]
    ang_moms: list[torch.Tensor] = [l0.cpu()]

    e_inits: list[float] = []
    e_stars: list[float] = []
    g0_list: list[float] = []
    g_star_list: list[float] = []
    pre_g_list: list[float] = []
    rel_pre_g_list: list[float] = []
    newton_dx_list: list[float] = []
    contact_impulses: list[torch.Tensor] = []
    monotone_hits = 0
    min_det_f: float | None = None
    max_pen_mm = 0.0
    max_ortho: float | None = None
    all_finite = True
    free = ~sys_c.pinned

    for _f in range(n_frames):
        inertial = positions + sys_c.dt * velocity
        if pin_targets is not None:
            inertial[sys_c.pinned] = pin_targets
        candidate = inertial.clone()

        _, g0_t, h0_t = sys_c.eval_all(candidate, inertial, positions, need_energy=False, need_grad=True, need_hess=True)
        assert g0_t is not None and h0_t is not None
        hd0 = ((h0_t[free, 0] + h0_t[free, 1] + h0_t[free, 2]) / 3.0).clamp_min(1e-6).unsqueeze(-1)
        pre_g0 = float((g0_t[free] * hd0.rsqrt()).square().mean().sqrt().item()) if bool(free.any()) else 0.0

        x_star, info = _solve_coupled_certified_step(
            sys_c, candidate, inertial, positions,
            pin_targets=pin_targets, max_iter=max_iter, max_restarts=max_restarts,
        )
        if not bool(torch.isfinite(x_star).all()) or not math.isfinite(info["e_star"]):
            all_finite = False
            break

        _, gs_t, hs_t = sys_c.eval_all(x_star, inertial, positions, need_energy=False, need_grad=True, need_hess=True)
        assert gs_t is not None and hs_t is not None
        hds = ((hs_t[free, 0] + hs_t[free, 1] + hs_t[free, 2]) / 3.0).clamp_min(1e-6).unsqueeze(-1)
        pre_gs = float((gs_t[free] * hds.rsqrt()).square().mean().sqrt().item()) if bool(free.any()) else 0.0
        newton_dx = float((gs_t[free] / hds).norm(dim=-1).max().item()) if bool(free.any()) else 0.0

        e_inits.append(info["e0"])
        e_stars.append(info["e_star"])
        g0_list.append(info["g0_rms"])
        g_star_list.append(info["g_star_rms"])
        pre_g_list.append(pre_gs)
        rel_pre_g_list.append(pre_gs / max(pre_g0, 1e-12))
        newton_dx_list.append(newton_dx)
        if info["e_star"] <= info["e0"] + 1e-6 * max(abs(info["e0"]), 1.0):
            monotone_hits += 1

        velocity = (x_star - positions) / sys_c.dt
        positions = x_star.detach().clone()
        x_traj.append(positions.cpu())
        v_traj.append(velocity.cpu())

        pf, lf, _ = compute_coupled_momenta(sys_c, positions, velocity)
        lin_moms.append(pf.cpu())
        ang_moms.append(lf.cpu())

        cdiag = compute_coupled_contact_diagnostics(sys_c, positions)
        max_pen_mm = max(max_pen_mm, float(cdiag["max_penetration_mm"]))
        contact_impulses.append((cdiag["net_contact_force"] * sys_c.dt).cpu())

        if sys_c.tet is not None:
            j = tet_deformation_det(positions[sys_c.slices["tet"].sl], sys_c.tet.tets, sys_c.tet.dm_inv)
            j_min = float(j.min().item())
            min_det_f = j_min if min_det_f is None else min(min_det_f, j_min)
        if sys_c.abd is not None:
            am = abd_metrics(positions[sys_c.slices["abd"].sl], sys_c.abd.lengths, sys_c.abd.joints)
            o_val = float(am["ortho_err_rms"])
            max_ortho = o_val if max_ortho is None else max(max_ortho, o_val)

    g_star_arr = np.asarray(g_star_list, dtype=np.float64) if g_star_list else np.asarray([1e9])
    pre_g_arr = np.asarray(pre_g_list, dtype=np.float64) if pre_g_list else np.asarray([1e9])
    rel_pre_arr = np.asarray(rel_pre_g_list, dtype=np.float64) if rel_pre_g_list else np.asarray([1.0])
    dx_arr = np.asarray(newton_dx_list, dtype=np.float64) if newton_dx_list else np.asarray([1e9])
    mono_rate = monotone_hits / max(1, n_frames)

    # Strict convergence certificate using stiffness-invariant energy-norm residual ||H^{-1/2} g*||_rms
    # and terminal Newton step ||H^{-1} g*||_max (immune to float32 ULP amplification on 1e7 ABD stiffness).
    pre_g_p95 = float(np.percentile(pre_g_arr, 95))
    rel_pre_p95 = float(np.percentile(rel_pre_arr, 95))
    dx_p95 = float(np.percentile(dx_arr, 95))
    converged = bool(
        all_finite
        and len(e_stars) == n_frames
        and mono_rate >= 0.95
        and (pre_g_p95 <= 5e-3 or rel_pre_p95 <= 2e-2)
        and dx_p95 <= 2e-3
        and (min_det_f is None or min_det_f > -1e-3)
    )
    cert = RefCertificate(
        scene=sys_c.name,
        combination=sys_c.combination,
        solver_name=f"solve_coupled_reference(precond_LBFGS,max_iter={max_iter},restarts={max_restarts})",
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
        final_newton_dx_p95_m=dx_p95,
        energy_monotone_rate=float(mono_rate),
        min_det_F_min=min_det_f,
        max_penetration_mm=float(max_pen_mm),
        abd_ortho_rms_max=max_ortho,
        scene_sha256=fp,
    )

    payload = {
        "certificate": asdict(cert),
        "total_mass": float(m_tot),
        "x_traj": torch.stack(x_traj, dim=0),               # (T+1, N, 3)
        "v_traj": torch.stack(v_traj, dim=0),               # (T+1, N, 3)
        "lin_mom_traj": torch.stack(lin_moms, dim=0),       # (T+1, 3)
        "ang_mom_traj": torch.stack(ang_moms, dim=0),       # (T+1, 3)
        "contact_impulse_traj": torch.stack(contact_impulses, dim=0) if contact_impulses else torch.zeros((0, 3), dtype=torch.float64),
        "e_init": e_inits,
        "e_star": e_stars,
        "g0_rms": g0_list,
        "g_star_rms": g_star_list,
    }
    tmp = cache_file.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(cache_file)

    # Also write/update human-readable certificate JSON
    cert_json = cache_dir / f"{sys_c.name}_T{n_frames}_{fp}.cert.json"
    cert_json.write_text(json.dumps(payload["certificate"], indent=2) + "\n", encoding="utf-8")
    return payload


__all__ = [
    "RefCertificate",
    "build_or_load_coupled_ref",
    "compute_coupled_contact_diagnostics",
    "compute_coupled_momenta",
]
