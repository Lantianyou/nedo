#!/usr/bin/env python3
"""Read-only V4 Multi-Axis Diagnostic Script (Dev scenes + Synthetic Zero-G Micro-Probe).

Strictly isolated from Sealed Holdout (never imports holdout_coupled.py).
Measures K = 15 / 30 / 60 scaling, terminal ||dx||_inf, per-iter contraction factor rho,
monotone energy decrease rate, energy-increase rate, log_scale saturation, and DAT
truncations / contact refreshes via Solver (never calling low-level Hessian kernels directly).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from nedo.checkpoint import load_optimizer
from nedo.config import Material, PhysicsConfig, SolverConfig
from nedo.energy.tet_hessian import HeterogeneousTetSystem, tet_deformation_det
from nedo.eval.coupled_benchmarks import build_coupled_crucibles
from nedo.eval.eval_v2 import EPS_E_SAFE, _abd_rotations, _rotation_angle_deg
from nedo.eval.ref_cache import (
    build_or_load_coupled_ref,
    compute_coupled_contact_diagnostics,
    compute_coupled_momenta,
)
from nedo.eval.tet_benchmarks import build_tet_crucibles
from nedo.model import ModelBuilder
from nedo.nn import build_graph as build_foundation_graph
from nedo.nn import fused_backend
from nedo.physics.abd import ABDSystem, abd_metrics
from nedo.physics.coupled import BodyVertexCoupling, CoupledSystem, solve_coupled_reference
from nedo.scenes import _cuboid_tets
from nedo.solver import Solver
from nedo.state import Control, State

DEFAULT_DEV_SCENES = (
    "coupled_4way_extreme_stiff_dt30",
    "coupled_rod_cloth_parachute_dt60",
    "coupled_abd_tet_core_skin_dt30",
    "coupled_abd_cloth_pendulum_dt60",
    "coupled_abd_cloth_mass1000x_dt60",
    "coupled_abd_tet_2link_dt60",
    "coupled_abd_tet_drop_impact_dt60",
    "coupled_4way_ground_drop_dt60",
)

DEFAULT_TET_SCENES = (
    "tet_stiff_10000x_dt60",
    "tet_cantilever_nu495_dt30",
    "tet_flat_recovery_nu45_dt60",
    "tet_mass_1000x_dt60",
)


def _build_synthetic_zerog_probe(device: torch.device) -> CoupledSystem:
    """Independent synthetic zero-gravity free rigid+soft composite micro-probe (no Holdout)."""
    extents = torch.tensor([[0.24, 0.16, 0.16]], dtype=torch.float32, device=device)
    lengths = torch.tensor([0.24], dtype=torch.float32, device=device)
    masses = torch.tensor([1500.0 * 0.24 * 0.16 * 0.16], dtype=torch.float32, device=device)
    abd = ABDSystem(
        lengths=lengths,
        masses=masses,
        extents=extents,
        kappa=torch.tensor([5e6], dtype=torch.float32, device=device),
        dt=1.0 / 60.0,
        gravity=0.0,
        dtype=torch.float32,
        device=device,
    )
    abd_x0 = abd.rest_positions(torch.zeros((1, 3), dtype=torch.float32, device=device)).to(
        device=device, dtype=torch.float32,
    )
    # Linear velocity (+0.6, +0.25, -0.15) m/s + mild angular spin around z
    lin_v = torch.tensor([0.6, 0.25, -0.15], dtype=torch.float32, device=device)
    omega = torch.tensor([0.0, 0.0, 2.5], dtype=torch.float32, device=device)
    abd_v0 = torch.zeros_like(abd_x0)
    for k in range(4):
        r_vec = abd_x0[k] - abd_x0[0]
        abd_v0[k] = lin_v + torch.linalg.cross(omega, r_vec)

    rest_np, tets_np = _cuboid_tets(3, 3, 3, 0.05)
    rest_np = rest_np + np.array([0.12, -0.075, -0.075], dtype=np.float64)
    rest_t = torch.as_tensor(rest_np, dtype=torch.float32, device=device)
    tets_t = torch.as_tensor(tets_np, dtype=torch.long, device=device)
    young, nu = 4e4, 0.45
    mu = young / (2.0 * (1.0 + nu))
    lam = young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)) + mu
    tet = HeterogeneousTetSystem(
        rest=rest_t,
        tets=tets_t,
        tet_mu=torch.full((len(tets_t),), mu, dtype=torch.float32, device=device),
        tet_lam=torch.full((len(tets_t),), lam, dtype=torch.float32, device=device),
        tet_density=torch.full((len(tets_t),), 800.0, dtype=torch.float32, device=device),
        pinned=torch.zeros(len(rest_t), dtype=torch.bool, device=device),
        dt=1.0 / 60.0,
        gravity=0.0,
        has_ground=False,
    )
    tet_v0 = lin_v.unsqueeze(0).expand_as(rest_t) + torch.linalg.cross(
        omega.unsqueeze(0).expand_as(rest_t), rest_t - abd_x0[0:1], dim=-1
    )
    # Couple left face of tet to ABD body 0
    face_mask = rest_t[:, 0] < (rest_t[:, 0].min() + 1e-4)
    face_idx = face_mask.nonzero().flatten()
    local_a = rest_t[face_idx] - abd_x0[0:1]
    bv = BodyVertexCoupling(
        body_idx=torch.zeros(len(face_idx), dtype=torch.long, device=device),
        local_a=local_a,
        vertex_idx=face_idx + abd.num_nodes,
        stiffness=torch.full((len(face_idx),), 2e5, dtype=torch.float32, device=device),
    )
    return CoupledSystem(
        name="synth_zerog_abd_tet_spin_dt60",
        dt=1.0 / 60.0,
        device=device,
        abd=abd,
        abd_x0=abd_x0,
        abd_v0=abd_v0,
        tet=tet,
        tet_x0=rest_t.clone(),
        tet_v0=tet_v0,
        body_vertex_couplings=[bv],
        stiffness_span=5e6 / 4e4,
        mass_ratio=1.875,
        combination="synth_zerog",
    )


@torch.no_grad()
def _build_synth_ref(sys_c: CoupledSystem, n_frames: int) -> dict[str, Any]:
    pos = sys_c.initial_positions.clone()
    vel = sys_c.initial_velocity.clone()
    x_traj = [pos.cpu()]
    p_traj = []
    l_traj = []
    p0, l0, m_tot = compute_coupled_momenta(sys_c, pos, vel)
    p_traj.append(p0.cpu())
    l_traj.append(l0.cpu())
    for _ in range(n_frames):
        inertial = pos + sys_c.dt * vel
        x_star, _ = solve_coupled_reference(sys_c, inertial, inertial, pos, max_iter=200)
        vel = (x_star - pos) / sys_c.dt
        pos = x_star
        x_traj.append(pos.cpu())
        pt, lt, _ = compute_coupled_momenta(sys_c, pos, vel)
        p_traj.append(pt.cpu())
        l_traj.append(lt.cpu())
    return {
        "x_traj": torch.stack(x_traj, dim=0),
        "lin_mom_traj": torch.stack(p_traj, dim=0),
        "ang_mom_traj": torch.stack(l_traj, dim=0),
        "total_mass": float(m_tot),
    }


@torch.no_grad()
def diagnose_coupled_scene(
    network: Any,
    sys_c: CoupledSystem,
    ref_payload: dict[str, Any],
    device: torch.device,
    *,
    K: int,
    n_frames: int,
    use_fused: bool = True,
) -> dict[str, Any]:
    use_hess = getattr(network, "hessian_features", "none") != "none"
    _, _, h_rest = sys_c.eval_all(
        sys_c.initial_positions, sys_c.initial_positions, sys_c.initial_positions,
        need_energy=False, need_grad=False, need_hess=True,
    )
    assert h_rest is not None
    v_stiff = ((h_rest[:, 0] + h_rest[:, 1] + h_rest[:, 2]) / 3.0).clamp_min(1e-6)
    graph = build_foundation_graph(
        sys_c.adjacency,
        sys_c.num_nodes,
        multigrid=getattr(network, "multigrid", False),
        coarse_levels=getattr(network, "coarse_levels", 2),
        coarsen_mode=getattr(network, "coarsen_mode", "fixed"),
        target_coarsen_ratio=getattr(network, "target_coarsen_ratio", 10.0),
        vertex_stiffness=v_stiff,
        amg_ratio_threshold=getattr(network, "amg_ratio_threshold", 10.0),
    )
    runner: Any = network
    if use_fused and device.type == "cuda":
        cls = fused_backend(network, graph)
        if cls is not None:
            runner = cls(network, graph, sys_c.num_nodes)
    history = network.initial_history(sys_c.initial_positions[None])

    x_ref_all = ref_payload["x_traj"][: n_frames + 1].to(device=device, dtype=torch.float32)
    lin_ref_all = ref_payload["lin_mom_traj"][: n_frames + 1].to(device=device, dtype=torch.float64)
    ang_ref_all = ref_payload["ang_mom_traj"][: n_frames + 1].to(device=device, dtype=torch.float64)
    m_tot = float(ref_payload["total_mass"])
    p_ref_span = (lin_ref_all - lin_ref_all[0:1]).abs().max(dim=0).values
    free_lin_axes = p_ref_span < max(5e-3 * m_tot, 1e-4)

    positions = sys_c.initial_positions.clone()
    velocity = sys_c.initial_velocity.clone()
    x0 = sys_c.initial_positions.clone()
    free = ~sys_c.pinned
    pin_targets = sys_c.initial_positions[sys_c.pinned].clone() if bool(sys_c.pinned.any()) else None

    if sys_c.abd is not None:
        key_slice = sys_c.slices["abd"].sl
        r0_abd = _abd_rotations(x0[key_slice], sys_c.abd.lengths)
    else:
        key_slice = slice(0, sys_c.num_nodes)
        r0_abd = None

    rel_e_safe_list: list[float] = []
    grad_res_norm_list: list[float] = []
    dx_inf_list: list[float] = []
    rho_iter_list: list[float] = []
    rho_e_list: list[float] = []
    mono_hits = 0
    mono_total = 0
    inc_energy_frames = 0
    log_scale_max_seen = -1e9
    log_scale_sat_steps = 0
    total_steps = 0

    disp_ratios: list[float] = []
    disp_ratios_key: list[float] = []
    rot_errs_deg: list[float] = []
    com_errs_mm: list[float] = []
    lin_mom_free_drift_max = 0.0
    ang_mom_drift_max = 0.0
    max_pen_mm = 0.0
    inv_tet_frac_peak = 0.0
    abd_ortho_peak = 0.0
    pos_sq_errs: list[float] = []
    ref_sq_disps: list[float] = []

    span_xyz = float((x0.max(dim=0).values - x0.min(dim=0).values).norm().item())
    l_char = max(span_xyz, 0.1)
    l_ref_span = (ang_ref_all - ang_ref_all[0:1]).abs().max(dim=0).values
    is_ang_conserved = bool((l_ref_span.norm() < max(5e-3 * m_tot, 1e-4)).item())

    exploded = False
    for f in range(n_frames):
        inertial = positions + sys_c.dt * velocity
        if pin_targets is not None:
            inertial[sys_c.pinned] = pin_targets
        candidate = inertial.clone()

        e0_t, grad, h6 = sys_c.eval_all(candidate, inertial, positions, need_energy=True, need_grad=True, need_hess=use_hess)
        assert e0_t is not None and grad is not None
        e0 = float(e0_t.item())
        g0_rms = float(grad[free].square().mean().sqrt().item()) if bool(free.any()) else 0.0
        e_prev = e0
        last_dx_inf = 0.0

        for it in range(K):
            kwargs: dict[str, Any] = {
                "gradient": grad[None],
                "history": history,
                "pinned": sys_c.pinned,
                "graph": graph,
            }
            if use_hess:
                kwargs["hessian6"] = h6
                kwargs["inertia_diag"] = sys_c.inertia_diag
            upd, history = runner(**kwargs)
            dx = upd[0].masked_fill(sys_c.pinned[:, None], 0.0)
            candidate = candidate + dx
            if pin_targets is not None:
                candidate[sys_c.pinned] = pin_targets
            if (not bool(torch.isfinite(candidate).all())) or float(candidate.abs().max().item()) > 1e3:
                exploded = True
                break
            e_cur_t, grad, h6 = sys_c.eval_all(
                candidate, inertial, positions, need_energy=True, need_grad=True, need_hess=use_hess and (it + 1 < K),
            )
            assert e_cur_t is not None and grad is not None
            e_cur = float(e_cur_t.item())
            if e_cur <= e_prev + 1e-5 * abs(e_prev):
                mono_hits += 1
            mono_total += 1
            e_prev = e_cur
            last_dx_inf = float(dx.abs().max().item())
            ls_max = float(history.log_scale.max().item())
            if ls_max > log_scale_max_seen:
                log_scale_max_seen = ls_max
            if ls_max >= -1e-4:
                log_scale_sat_steps += 1
            total_steps += 1

        if exploded:
            break

        e_end = e_prev
        if e_end > e0 + 1e-5 * abs(e0):
            inc_energy_frames += 1
        g_end_rms = float(grad[free].square().mean().sqrt().item()) if bool(free.any()) else 0.0
        grad_res_norm = g_end_rms / max(g0_rms, 1e-8)
        grad_res_norm_list.append(grad_res_norm)
        dx_inf_list.append(last_dx_inf)
        if g0_rms > 1e-10 and g_end_rms > 0.0:
            rho_iter_list.append(float((g_end_rms / g0_rms) ** (1.0 / max(K, 1))))
        rho_e_list.append(float((e0 - e_end) / max(abs(e0), 1e-6)))

        # Compare single-step E* from this state (matching eval_v2)
        x_star_step, _ = solve_coupled_reference(sys_c, inertial, inertial, positions, max_iter=150)
        e_star_t, _, _ = sys_c.eval_all(x_star_step, inertial, positions, need_energy=True, need_grad=False, need_hess=False)
        assert e_star_t is not None
        e_star = float(e_star_t.item())
        denom = max(abs(e0 - e_star), EPS_E_SAFE * (abs(e0) + 1.0))
        rel_e_safe_list.append(float((e_end - e_star) / denom))

        velocity = (candidate - positions) / sys_c.dt
        positions = candidate

        x_ref = x_ref_all[f + 1]
        disp_m = float((positions[free] - x0[free]).norm(dim=-1).mean().item())
        disp_r = float((x_ref[free] - x0[free]).norm(dim=-1).mean().item())
        if disp_r > 1e-3:
            disp_ratios.append(disp_m / disp_r)
        disp_mk = float((positions[key_slice] - x0[key_slice]).norm(dim=-1).mean().item())
        disp_rk = float((x_ref[key_slice] - x0[key_slice]).norm(dim=-1).mean().item())
        if disp_rk > 1e-3:
            disp_ratios_key.append(disp_mk / disp_rk)

        pos_sq_errs.append(float((positions[free] - x_ref[free]).square().mean().item()))
        ref_sq_disps.append(float((x_ref[free] - x0[free]).square().mean().item()))

        if sys_c.abd is not None and r0_abd is not None:
            r_m = _abd_rotations(positions[key_slice], sys_c.abd.lengths)
            r_r = _abd_rotations(x_ref[key_slice], sys_c.abd.lengths)
            rot_errs_deg.append(float(_rotation_angle_deg(r_m, r_r).max().item()))
            am = abd_metrics(positions[key_slice], sys_c.abd.lengths, sys_c.abd.joints)
            abd_ortho_peak = max(abd_ortho_peak, float(am["ortho_err_max"]))

        p_cur, l_cur, _ = compute_coupled_momenta(sys_c, positions, velocity)
        if bool(free_lin_axes.any()):
            free_drift = float(((p_cur - lin_ref_all[f + 1]).abs()[free_lin_axes]).max().item() / max(m_tot, 1e-8))
            lin_mom_free_drift_max = max(lin_mom_free_drift_max, free_drift)
        if is_ang_conserved:
            ang_d = float((l_cur - ang_ref_all[f + 1]).norm().item() / max(m_tot * l_char, 1e-8))
            ang_mom_drift_max = max(ang_mom_drift_max, ang_d)

        # CoM error
        com_m = positions[free].mean(dim=0)
        com_r = x_ref[free].mean(dim=0)
        com_errs_mm.append(float((com_m - com_r).norm().item() * 1000.0))

        # Contact penetration & tet legality
        cd = compute_coupled_contact_diagnostics(sys_c, positions)
        max_pen_mm = max(max_pen_mm, float(cd["max_penetration_mm"]))
        if sys_c.tet is not None:
            sl_t = sys_c.slices["tet"].sl
            det_f = tet_deformation_det(positions[sl_t], sys_c.tet.tets, sys_c.tet.dm_inv)
            inv_tet_frac_peak = max(inv_tet_frac_peak, float((det_f <= 0.0).float().mean().item()))

    pos_nrmse = math.sqrt(sum(pos_sq_errs) / max(sum(ref_sq_disps), 1e-8)) if pos_sq_errs else 0.0
    return {
        "scene": sys_c.name,
        "K": K,
        "exploded": exploded,
        "relE_safe_mean": float(np.mean(rel_e_safe_list)) if rel_e_safe_list else float("nan"),
        "relE_safe_max": float(np.max(rel_e_safe_list)) if rel_e_safe_list else float("nan"),
        "grad_res_norm_med": float(np.median(grad_res_norm_list)) if grad_res_norm_list else float("nan"),
        "grad_res_norm_max": float(np.max(grad_res_norm_list)) if grad_res_norm_list else float("nan"),
        "disp_ratio": float(disp_ratios[-1]) if disp_ratios else 1.0,
        "disp_ratio_key": float(disp_ratios_key[-1]) if disp_ratios_key else 1.0,
        "rot_err_max_deg": float(max(rot_errs_deg)) if rot_errs_deg else 0.0,
        "com_err_max_mm": float(max(com_errs_mm)) if com_errs_mm else 0.0,
        "pos_nrmse": float(pos_nrmse),
        "lin_mom_free_drift_max": float(lin_mom_free_drift_max),
        "ang_mom_drift_max": float(ang_mom_drift_max),
        "max_penetration_mm": float(max_pen_mm),
        "inv_tet_frac_peak": float(inv_tet_frac_peak),
        "abd_ortho_peak": float(abd_ortho_peak),
        "dx_inf_med": float(np.median(dx_inf_list)) if dx_inf_list else float("nan"),
        "dx_inf_max": float(np.max(dx_inf_list)) if dx_inf_list else float("nan"),
        "rho_iter_med": float(np.median(rho_iter_list)) if rho_iter_list else float("nan"),
        "rho_E_med": float(np.median(rho_e_list)) if rho_e_list else float("nan"),
        "monotone_rate": float(mono_hits / max(mono_total, 1)),
        "inc_energy_frac": float(inc_energy_frames / max(len(rel_e_safe_list), 1)),
        "log_scale_max": float(log_scale_max_seen),
        "log_scale_sat_frac": float(log_scale_sat_steps / max(total_steps, 1)),
    }


@torch.no_grad()
def diagnose_tet_scene(
    network: Any,
    spec: Any,
    truth: dict[str, Any],
    device: torch.device,
    *,
    K: int,
) -> dict[str, Any]:
    sys = HeterogeneousTetSystem(
        spec.rest, spec.tets,
        tet_mu=spec.tet_mu, tet_lam=spec.tet_lam, tet_density=spec.tet_density,
        pinned=spec.pinned, dt=spec.dt, gravity=spec.gravity,
        has_ground=spec.has_ground, ground_y=spec.ground_y,
    )
    _, _, h_rest = sys.eval_all(spec.rest, spec.rest, spec.rest, need_energy=False, need_grad=False, need_hess=True)
    v_stiff = ((h_rest[:, 0] + h_rest[:, 1] + h_rest[:, 2]) / 3.0).clamp_min(1e-6)
    inertia_diag = sys.vertex_mass / (spec.dt * spec.dt)
    pairs = torch.cat([spec.tets[:, [i, j]] for i in range(4) for j in range(i + 1, 4)], dim=0)
    edges = pairs.sort(dim=1).values.unique(dim=0)
    loops = torch.arange(len(spec.rest), device=device).expand(2, -1)
    adj = torch.cat((edges.T, edges.T.flip(0), loops), dim=1)
    graph = build_foundation_graph(
        adj, len(spec.rest),
        multigrid=getattr(network, "multigrid", False),
        coarse_levels=getattr(network, "coarse_levels", 2),
        coarsen_mode=getattr(network, "coarsen_mode", "fixed"),
        target_coarsen_ratio=getattr(network, "target_coarsen_ratio", 10.0),
        vertex_stiffness=v_stiff,
        amg_ratio_threshold=getattr(network, "amg_ratio_threshold", 10.0),
    )
    use_hess = getattr(network, "hessian_features", "none") != "none"
    pin_targets = spec.rest[spec.pinned].clone() if bool(spec.pinned.any()) else None
    free = ~spec.pinned
    pos = spec.initial_positions.clone()
    vel = torch.zeros_like(pos)
    history = network.initial_history(pos[None])

    dx_inf_list = []
    rho_iter_list = []
    mono_hits = 0
    mono_tot = 0
    ls_max = -1e9
    ls_sat = 0
    tot_steps = 0
    inv_peak = 0.0
    truth_frames = truth[spec.name]["frames"]
    rel_gaps = []

    for f in range(spec.frames):
        inertial = pos + spec.dt * vel
        if pin_targets is not None:
            inertial[spec.pinned] = pin_targets
        cand = inertial.clone()
        e0_t, grad, h6 = sys.eval_all(cand, inertial, pos, need_energy=True, need_grad=True, need_hess=use_hess)
        e0 = float(e0_t.item())
        g0_rms = float(grad[free].square().mean().sqrt().item()) if bool(free.any()) else 0.0
        e_prev = e0
        last_dx = 0.0
        for it in range(K):
            kwargs: dict[str, Any] = {"gradient": grad[None], "history": history, "pinned": spec.pinned, "graph": graph}
            if use_hess:
                kwargs["hessian6"] = h6
                kwargs["inertia_diag"] = inertia_diag
            upd, history = network(**kwargs)
            dx = upd[0].masked_fill(spec.pinned[:, None], 0.0)
            cand = cand + dx
            if pin_targets is not None:
                cand[spec.pinned] = pin_targets
            e_t, grad, h6 = sys.eval_all(cand, inertial, pos, need_energy=True, need_grad=True, need_hess=use_hess and (it + 1 < K))
            e_cur = float(e_t.item())
            if e_cur <= e_prev + 1e-5 * abs(e_prev):
                mono_hits += 1
            mono_tot += 1
            e_prev = e_cur
            last_dx = float(dx.abs().max().item())
            v_ls = float(history.log_scale.max().item())
            ls_max = max(ls_max, v_ls)
            if v_ls >= -1e-4:
                ls_sat += 1
            tot_steps += 1
        g_end_rms = float(grad[free].square().mean().sqrt().item()) if bool(free.any()) else 0.0
        dx_inf_list.append(last_dx)
        if g0_rms > 1e-10 and g_end_rms > 0.0:
            rho_iter_list.append(float((g_end_rms / g0_rms) ** (1.0 / max(K, 1))))
        e_star = float(truth_frames[f]["e_star"])
        e0_ref = float(truth_frames[f]["e0"])
        rel_gaps.append((e_prev - e_star) / max(abs(e0_ref - e_star), 1e-6))
        vel = (cand - pos) / spec.dt
        pos = cand
        det_f = tet_deformation_det(pos, spec.tets, sys.dm_inv)
        inv_peak = max(inv_peak, float((det_f <= 0.0).float().mean().item()))

    return {
        "scene": spec.name,
        "K": K,
        "relE_mean": float(np.mean(rel_gaps)),
        "inv_tet_frac_peak": float(inv_peak),
        "dx_inf_med": float(np.median(dx_inf_list)),
        "rho_iter_med": float(np.median(rho_iter_list)) if rho_iter_list else float("nan"),
        "monotone_rate": float(mono_hits / max(mono_tot, 1)),
        "log_scale_max": float(ls_max),
        "log_scale_sat_frac": float(ls_sat / max(tot_steps, 1)),
    }


@torch.no_grad()
def diagnose_dat_cloth(network: Any, device: torch.device, *, K: int, n_frames: int = 15) -> dict[str, Any]:
    """DAT truncation & contact refresh probe via canonical Solver (uses Solver.compute_block_hessian)."""
    nx, ny = 24, 24
    xs = torch.linspace(-0.3, 0.3, nx, device=device)
    zs = torch.linspace(-0.3, 0.3, ny, device=device)
    gx, gz = torch.meshgrid(xs, zs, indexing="ij")
    rest = torch.stack((gx.reshape(-1), torch.full((nx * ny,), 0.02, device=device), gz.reshape(-1)), dim=-1)
    ids = torch.arange(nx * ny, device=device).reshape(nx, ny)
    f1 = torch.stack((ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:]), dim=-1).reshape(-1, 3)
    f2 = torch.stack((ids[:-1, :-1], ids[1:, 1:], ids[:-1, 1:]), dim=-1).reshape(-1, 3)
    faces = torch.cat((f1, f2), dim=0)
    pins = torch.zeros(nx * ny, dtype=torch.bool, device=device)
    pins[ids[0, 0]] = True
    pins[ids[-1, 0]] = True
    mat = Material(density=0.2, tri_ke=20.0, tri_ka=40.0, edge_ke=1e-3, friction=0.3)
    phys = PhysicsConfig(dt=1.0 / 60.0, gravity=9.81, contact_model="ipc_cloth", cloth_contact_stiffness=10000.0)
    model = ModelBuilder(rest, faces, pinned=pins).build(mat, phys)
    scfg = SolverConfig(iterations=K, dat=True, dat_gamma=0.5, cuda_graph=False)
    solver = Solver(model, network, body_faces=torch.empty((0, 3), dtype=torch.int64, device=device), config=scfg)
    # Explicit canonical Hessian check via Solver.compute_block_hessian
    h6_check, _ = solver.compute_block_hessian(model.rest)
    assert torch.isfinite(h6_check).all()
    solver.reset_diagnostics()
    state = State(model.rest.clone(), torch.zeros_like(model.rest))
    empty_body = torch.empty((0, 3), dtype=torch.float32, device=device)
    pin_targets = model.rest[pins].clone()
    control = Control(body_current=empty_body, body_next=empty_body, pin_targets=pin_targets)
    for _ in range(n_frames):
        solver.step(state, control, compute_energy=False)
    return {
        "scene": "dat_cloth_24x24_ipc_dt60",
        "K": K,
        "frames": n_frames,
        "dat_steps": int(solver.dat_steps),
        "dat_truncations": int(solver.dat_truncations),
        "dat_trunc_rate": float(solver.dat_truncations / max(solver.dat_steps, 1)),
        "contact_refreshes": int(solver.contact_refreshes),
        "refresh_per_frame": float(solver.contact_refreshes / max(n_frames, 1)),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="NeDO V4 Read-Only Multi-Axis Diagnostic (Dev + Synthetic Zero-G)")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--name", type=str, default="candidate")
    p.add_argument("--ks", type=str, default="15,30,60")
    p.add_argument("--scenes", type=str, default=",".join(DEFAULT_DEV_SCENES))
    p.add_argument("--tet-scenes", type=str, default=",".join(DEFAULT_TET_SCENES))
    p.add_argument("--ref-cache", type=str, default="/data/shared/runs/v3_auto/eval_v2_ref_cache")
    p.add_argument("--tet-truth", type=str, default="/data/shared/runs/v3_auto/eval_v2_ref_cache/newton_truth_tet.pt")
    p.add_argument("--out", type=str, default="")
    p.add_argument("--no-fused", action="store_true")
    p.add_argument("--skip-tet", action="store_true")
    p.add_argument("--skip-dat", action="store_true")
    p.add_argument("--skip-zerog", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ks = [int(x.strip()) for x in args.ks.split(",") if x.strip()]
    want_scenes = {s.strip() for s in args.scenes.split(",") if s.strip()}
    want_tet = {s.strip() for s in args.tet_scenes.split(",") if s.strip()}

    network = load_optimizer(args.ckpt, device)
    network.eval()
    ref_cache = Path(args.ref_cache)
    t0 = time.perf_counter()

    all_dev = build_coupled_crucibles(device)
    selected_dev = [s for s in all_dev if s.name in want_scenes]

    results: dict[str, Any] = {
        "model": args.name,
        "ckpt": args.ckpt,
        "ks": ks,
        "coupled_dev": [],
        "synth_zerog": [],
        "tet_single": [],
        "dat_probe": [],
    }

    print(f"=== V4 Multi-Axis Diagnostic: {args.name} (Ks={ks}) ===", flush=True)
    print(f"{'Scene':34s} | {'K':>2s} | {'relE_m':>8s} | {'dispK':>6s} | {'rotDeg':>6s} | {'penMM':>6s} | {'invT':>5s} | {'||dx||inf':>9s} | {'rho_it':>6s} | {'mono':>5s} | {'incE':>5s} | {'lsSat':>5s}", flush=True)
    print("-" * 126, flush=True)

    for spec in selected_dev:
        ref_payload = build_or_load_coupled_ref(spec.system, spec.frames, ref_cache)
        n_frames = int(ref_payload["certificate"]["n_frames"])
        for K in ks:
            row = diagnose_coupled_scene(
                network, spec.system, ref_payload, device,
                K=K, n_frames=n_frames, use_fused=not args.no_fused,
            )
            results["coupled_dev"].append(row)
            print(
                f"{row['scene']:34s} | {K:2d} | {row['relE_safe_mean']:+8.4f} | {row['disp_ratio_key']:6.3f} | "
                f"{row['rot_err_max_deg']:6.1f} | {row['max_penetration_mm']:6.2f} | {row['inv_tet_frac_peak']:5.3f} | "
                f"{row['dx_inf_med']:9.2e} | {row['rho_iter_med']:6.3f} | {row['monotone_rate']:5.2f} | "
                f"{row['inc_energy_frac']:5.2f} | {row['log_scale_sat_frac']:5.2f}",
                flush=True,
            )

    if not args.skip_zerog:
        zg_sys = _build_synthetic_zerog_probe(device)
        zg_ref = _build_synth_ref(zg_sys, n_frames=20)
        for K in ks:
            row = diagnose_coupled_scene(
                network, zg_sys, zg_ref, device,
                K=K, n_frames=20, use_fused=not args.no_fused,
            )
            results["synth_zerog"].append(row)
            print(
                f"{row['scene']:34s} | {K:2d} | {row['relE_safe_mean']:+8.4f} | {row['disp_ratio_key']:6.3f} | "
                f"{row['rot_err_max_deg']:6.1f} | dP={row['lin_mom_free_drift_max']:.3f} dL={row['ang_mom_drift_max']:.3f} | "
                f"{row['dx_inf_med']:9.2e} | {row['rho_iter_med']:6.3f} | {row['monotone_rate']:5.2f} | "
                f"{row['inc_energy_frac']:5.2f} | {row['log_scale_sat_frac']:5.2f}",
                flush=True,
            )

    if not args.skip_tet and Path(args.tet_truth).exists():
        truth = torch.load(args.tet_truth, map_location="cpu", weights_only=False)
        tet_specs = [s for s in build_tet_crucibles(device) if s.name in want_tet]
        print("\n--- Single-Family Tet Worst Cases ---", flush=True)
        for spec in tet_specs:
            for K in ks:
                row = diagnose_tet_scene(network, spec, truth, device, K=K)
                results["tet_single"].append(row)
                print(
                    f"{row['scene']:34s} | {K:2d} | relE={row['relE_mean']:+8.5f} | inv={row['inv_tet_frac_peak']:.3f} | "
                    f"dx_inf={row['dx_inf_med']:.2e} | rho_it={row['rho_iter_med']:.3f} | mono={row['monotone_rate']:.2f} | "
                    f"ls_max={row['log_scale_max']:+.2f} sat={row['log_scale_sat_frac']:.2f}",
                    flush=True,
                )

    if not args.skip_dat:
        print("\n--- DAT Contact Probe (via Solver) ---", flush=True)
        for K in ks:
            row = diagnose_dat_cloth(network, device, K=K, n_frames=15)
            results["dat_probe"].append(row)
            print(
                f"{row['scene']:34s} | {K:2d} | trunc={row['dat_truncations']}/{row['dat_steps']} "
                f"({row['dat_trunc_rate']:.3f}) | refresh/frame={row['refresh_per_frame']:.2f}",
                flush=True,
            )

    results["wall_seconds"] = time.perf_counter() - t0
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2) + "\n")
        print(f"[saved] {out_p} ({results['wall_seconds']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
