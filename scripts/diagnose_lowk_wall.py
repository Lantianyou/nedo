"""First-principles spectral & solver-state diagnosis of NeDO's low-K wall.

Diagnoses why `nonlin_lowfreq` (e.g., `nonlin_buckling_strip`, `nonlin_rod_twist`) and
`manip` (`manip_cloth_pinch_lift`, `manip_sheet_insert`) plateau above 2x Newton at K=15..30,
and tests the causal mechanism behind the `fric_stick_slip <-> manip_cloth_pinch_lift`
tangential friction Hessian seesaw.

Usage (on cluster node with /data/shared):
    CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/diagnose_lowk_wall.py \
        --ckpts t013=/data/shared/runs/unified/ar_newton_parity_wave1_t013/weights_ema_latest.pt \
                h050=/data/shared/runs/unified/t2_contact_manip_h050_v1/weights_ema_latest.pt \
        --scenes nonlin_buckling_strip manip_cloth_pinch_lift manip_sheet_insert fric_stick_slip \
        --ks 15 30 --out /tmp/lowk_wall_diag.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from nedo.bench_v2.gates import GM_FLOOR, _geomean, evaluate_two_stage_gates
from nedo.bench_v2.problem import BenchProblem, ClothIPCProblem, StepContext, _cubic_potential_f64, _ipc_potential_f64
from nedo.bench_v2.protocols import eval_protocol_a, eval_protocol_b
from nedo.bench_v2.reference import (
    _eval_energy_and_grad_f64_with_graph,
    compute_dense_hessian_f64,
    load_or_build_reference,
)
from nedo.bench_v2.runner import _set_deterministic
from nedo.bench_v2.scenes_batch1 import build_scene
from nedo.bench_v2.solvers import LearnedNeDOSolver, _init_candidate
from nedo.bench_v2.unified import (
    DEFAULT_BASELINES_CACHE,
    DEFAULT_EXTENDED_BASELINES_CACHE,
    DEFAULT_EXTENDED_REF_CACHE,
    DEFAULT_REF_CACHE,
    PROFILES,
)
from nedo.checkpoint import load_optimizer
from nedo.energy.contact import CONTACT_MODEL_IDS
from nedo.nn import build_graph as build_foundation_graph
from nedo.nn.nonlinear_krylov_proto import NonlinearKrylovBenchSolver, NonlinearKrylovConfig
from nedo.nn.sa_amg import build_exact_coupled_surrogate
from nedo.physics.abd.math import solve_sym3x3_blocks
from nedo.state import History


def _parse_kv(items: list[str]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for item in items:
        if "=" in item:
            k, v = item.split("=", 1)
            out[k.strip()] = Path(v.strip())
        else:
            p = Path(item.strip())
            out[p.parent.name or p.stem] = p
    return out


def _dense_hessian_spectrum(
    problem: BenchProblem,
    x_eval: torch.Tensor,
    inertial: torch.Tensor,
    x_curr: torch.Tensor,
    ctx: StepContext,
    max_dof: int = 3600,
) -> dict[str, Any] | None:
    """Compute exact dense float64 Hessian eigendecomposition on free DOFs."""
    free_idx = (~problem.pinned).nonzero().flatten()
    m_dof = int(free_idx.numel()) * 3
    if m_dof == 0 or m_dof > max_dof:
        return {"skipped": True, "m_dof": m_dof}
    x_req = x_eval.detach().double().requires_grad_(True)
    with torch.enable_grad():
        _, g_graph = _eval_energy_and_grad_f64_with_graph(
            problem, x_req, inertial.double(), x_curr.double(), ctx
        )
        h_mat = compute_dense_hessian_f64(problem, x_req, g_graph, free_idx)
    h_sym = 0.5 * (h_mat + h_mat.T)
    evals, evecs = torch.linalg.eigh(h_sym)
    return {
        "skipped": False,
        "m_dof": m_dof,
        "free_idx": free_idx,
        "evals": evals.detach(),
        "evecs": evecs.detach(),
        "h_sym": h_sym.detach(),
    }


def _spectral_band_decomposition(
    spec: dict[str, Any] | None,
    e_vec: torch.Tensor,
    g_vec: torch.Tensor,
) -> dict[str, Any]:
    """Project displacement error e = x - x* and residual g onto exact eigenvectors of H."""
    if spec is None or spec.get("skipped", True):
        return {"skipped": True}
    free_idx = spec["free_idx"]
    evals: torch.Tensor = spec["evals"]
    evecs: torch.Tensor = spec["evecs"]
    e_f = e_vec[free_idx].double().reshape(-1)
    g_f = g_vec[free_idx].double().reshape(-1)

    c_e = evecs.T @ e_f
    c_g = evecs.T @ g_f
    e_sq = c_e.square()
    g_sq = c_g.square()
    e_energy = e_sq * evals.abs()

    tot_e = float(e_sq.sum().item()) + 1e-30
    tot_g = float(g_sq.sum().item()) + 1e-30
    tot_en = float(e_energy.sum().item()) + 1e-30

    ev_max = float(evals.max().item())
    ev_min = float(evals.min().item())
    pos_mask = evals > 0.0
    n_neg = int((evals <= 0.0).sum().item())
    n_pos = int(pos_mask.sum().item())
    pos_evals = evals[pos_mask]
    q05 = float(torch.quantile(pos_evals, 0.05).item()) if n_pos > 0 else 0.0
    q50 = float(torch.quantile(pos_evals, 0.50).item()) if n_pos > 0 else 0.0
    q99 = float(torch.quantile(pos_evals, 0.99).item()) if n_pos > 0 else 0.0

    bands = {
        "neg_le_0": evals <= 0.0,
        "ultra_low_1e-4": (evals > 0.0) & (evals <= 1e-4 * max(ev_max, 1e-12)),
        "low_5pct": (evals > 0.0) & (evals <= q05),
        "mid_5_50pct": (evals > q05) & (evals <= q50),
        "high_50_99pct": (evals > q50) & (evals <= q99),
        "top_1pct_stiff": evals > q99,
    }
    out_bands: dict[str, dict[str, float]] = {}
    for bname, bmask in bands.items():
        out_bands[bname] = {
            "count": int(bmask.sum().item()),
            "e_l2_frac": float(e_sq[bmask].sum().item() / tot_e),
            "e_H_energy_frac": float(e_energy[bmask].sum().item() / tot_en),
            "g_l2_frac": float(g_sq[bmask].sum().item() / tot_g),
        }

    # Positive-definite condition number
    pos_min = float(pos_evals.min().item()) if n_pos > 0 else 0.0
    return {
        "skipped": False,
        "m_dof": int(evals.numel()),
        "n_neg_evals": n_neg,
        "ev_min": ev_min,
        "ev_pos_min": pos_min,
        "ev_max": ev_max,
        "kappa_pos": ev_max / max(pos_min, 1e-30) if n_pos > 0 else float("inf"),
        "e_norm": math.sqrt(tot_e),
        "g_norm": math.sqrt(tot_g),
        "bands": out_bands,
    }


def _compute_friction_tangent_hessian6(
    problem: ClothIPCProblem,
    x: torch.Tensor,
    x_curr: torch.Tensor,
    ctx: StepContext,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute exact SPD tangential friction 3x3 diagonal blocks (body + cloth) and stick/slip telemetry.

    Used strictly for diagnostic causal attribution of PROB-003 (never modifies cloth_hessian.py).
    """
    dev = x.device
    n = problem.num_nodes
    cfg = problem.model.config
    mat = problem.model.material
    contact_mode = CONTACT_MODEL_IDS[cfg.contact_model]
    eps_f = float(cfg.friction_eps) * float(cfg.dt)
    h_fric = torch.zeros((n, 6), dtype=torch.float32, device=dev)
    stats: dict[str, float] = {
        "n_body_active": 0,
        "n_body_stick": 0,
        "n_body_slip": 0,
        "k_fric_body_max": 0.0,
        "k_fric_body_med": 0.0,
        "n_cloth_active": 0,
        "n_cloth_stick": 0,
        "k_fric_cloth_max": 0.0,
    }
    if eps_f <= 0.0:
        return h_fric, stats

    x64 = x.detach().double()
    c64 = x_curr.detach().double()

    def _add_proj_block(v_ids: torch.Tensor, nrm: torch.Tensor, scale: torch.Tensor) -> None:
        # scale * (I - n n^T) packed as (xx, yy, zz, xy, xz, yz)
        nx, ny, nz = nrm[:, 0], nrm[:, 1], nrm[:, 2]
        blk = torch.stack(
            (
                scale * (1.0 - nx * nx),
                scale * (1.0 - ny * ny),
                scale * (1.0 - nz * nz),
                scale * (-nx * ny),
                scale * (-nx * nz),
                scale * (-ny * nz),
            ),
            dim=-1,
        ).float()
        h_fric.index_add_(0, v_ids.long(), blk)

    # 1. Body contact friction
    mu_b = float(mat.friction)
    if ctx.body_contact is not None and float(cfg.body_contact_stiffness) > 0.0 and mu_b > 0.0:
        pts = ctx.body_contact.collision_points.double()
        disp = ctx.body_contact.collision_displacement.double()
        nrm = ctx.body_contact.collision_normals.double()
        n_len = nrm.norm(dim=-1)
        valid_n = n_len > 1e-6
        gap = ((x64[:, None, :] - pts) * nrm).sum(dim=-1)
        if contact_mode == 1:
            _, load = _ipc_potential_f64(gap, float(cfg.body_contact_radius), float(cfg.body_contact_stiffness), float(cfg.barrier_eps))
        else:
            _, load = _cubic_potential_f64(gap, float(cfg.body_contact_radius), float(cfg.body_contact_stiffness))
        act = valid_n & (load > 0.0)
        if bool(act.any()):
            rel = (x64 - c64)[:, None, :] - disp
            tang = rel - (rel * nrm).sum(dim=-1, keepdim=True) * nrm
            dist = tang.norm(dim=-1)
            f_load = mu_b * load
            # Secant / exact C^2 stick stiffness: 2*load/eps*(1 - dist/(2*eps)) for stick, load/dist for slip
            stick = act & (dist < eps_f)
            slip = act & (dist >= eps_f)
            k_t = torch.where(
                stick,
                (2.0 * f_load / eps_f) * (1.0 - dist / (2.0 * eps_f)).clamp_min(0.25),
                f_load / dist.clamp_min(eps_f),
            )
            k_t = torch.where(act, k_t, torch.zeros_like(k_t))
            v_idx, c_idx = act.nonzero(as_tuple=True)
            _add_proj_block(v_idx, nrm[v_idx, c_idx], k_t[v_idx, c_idx])
            k_vals = k_t[act]
            stats["n_body_active"] = int(act.sum().item())
            stats["n_body_stick"] = int(stick.sum().item())
            stats["n_body_slip"] = int(slip.sum().item())
            stats["k_fric_body_max"] = float(k_vals.max().item())
            stats["k_fric_body_med"] = float(k_vals.median().item())

    # 2. Cloth self-contact VT friction
    pairs = ctx.collision_snapshot.contacts if ctx.collision_snapshot is not None else None
    cloth_k = float(cfg.cloth_contact_stiffness)
    cloth_r = float(cfg.cloth_contact_radius)
    cloth_mu = float(mat.friction if mat.cloth_friction is None else mat.cloth_friction)
    if pairs is not None and cloth_k > 0.0 and cloth_mu > 0.0 and pairs.vertex_ids.numel() > 0:
        from nedo.bench_v2.problem import _triangle_closest_bary_f64

        v_ids = pairs.vertex_ids.long()
        f_ids = pairs.face_ids.long()
        faces = problem.model.faces.long()
        i0, i1, i2 = faces[f_ids, 0], faces[f_ids, 1], faces[f_ids, 2]
        bary = _triangle_closest_bary_f64(x64[i0], x64[i1], x64[i2], x64[v_ids])
        sep = x64[v_ids] - (bary[:, 0:1] * x64[i0] + bary[:, 1:2] * x64[i1] + bary[:, 2:3] * x64[i2])
        dist = sep.norm(dim=-1)
        act = (dist > 1e-12) & (dist < cloth_r)
        if bool(act.any()):
            nrm = sep[act] / dist[act, None]
            if contact_mode in (1, 2):
                _, load = _ipc_potential_f64(dist[act], cloth_r, cloth_k, float(cfg.barrier_eps))
            else:
                _, load = _cubic_potential_f64(dist[act], cloth_r, cloth_k)
            b_a = bary[act]
            slip_vec = (
                (x64[v_ids[act]] - c64[v_ids[act]])
                - b_a[:, 0:1] * (x64[i0[act]] - c64[i0[act]])
                - b_a[:, 1:2] * (x64[i1[act]] - c64[i1[act]])
                - b_a[:, 2:3] * (x64[i2[act]] - c64[i2[act]])
            )
            tang = slip_vec - (slip_vec * nrm).sum(dim=-1, keepdim=True) * nrm
            t_dist = tang.norm(dim=-1)
            f_load = cloth_mu * load
            stick = t_dist < eps_f
            k_t = torch.where(
                stick,
                (2.0 * f_load / eps_f) * (1.0 - t_dist / (2.0 * eps_f)).clamp_min(0.25),
                f_load / t_dist.clamp_min(eps_f),
            )
            _add_proj_block(v_ids[act], nrm, k_t)
            _add_proj_block(i0[act], nrm, k_t * b_a[:, 0].square())
            _add_proj_block(i1[act], nrm, k_t * b_a[:, 1].square())
            _add_proj_block(i2[act], nrm, k_t * b_a[:, 2].square())
            stats["n_cloth_active"] = int(act.sum().item())
            stats["n_cloth_stick"] = int(stick.sum().item())
            stats["k_fric_cloth_max"] = float(k_t.max().item())

    return h_fric, stats


def _normal_tangent_split(
    vec: torch.Tensor,
    normals: torch.Tensor | None,
    free: torch.Tensor,
) -> dict[str, float]:
    if normals is None:
        return {}
    nrm = normals[free].double()
    v = vec[free].double()
    n_len = nrm.norm(dim=-1)
    has_n = n_len > 1e-6
    tot_sq = float((v * v).sum().item()) + 1e-30
    if not bool(has_n.any()):
        return {"contact_v_frac": 0.0, "normal_frac": 0.0, "tangent_frac": 0.0, "free_noncontact_frac": 1.0}
    n_hat = torch.where(has_n[:, None], nrm / n_len.clamp_min(1e-8)[:, None], torch.zeros_like(nrm))
    v_c = v[has_n]
    nh_c = n_hat[has_n]
    v_n = (v_c * nh_c).sum(dim=-1, keepdim=True) * nh_c
    v_t = v_c - v_n
    v_nc = v[~has_n]
    return {
        "contact_v_frac": float(has_n.float().mean().item()),
        "normal_frac": float((v_n * v_n).sum().item() / tot_sq),
        "tangent_frac": float((v_t * v_t).sum().item() / tot_sq),
        "free_noncontact_frac": float((v_nc * v_nc).sum().item() / tot_sq),
    }


@torch.no_grad()
def diagnose_snapshot(
    net: Any,
    problem: BenchProblem,
    ref: dict[str, Any],
    frame_idx: int,
    *,
    K: int = 30,
    add_fric_hess_scale: float = 0.0,
    compute_spectrum: bool = True,
) -> dict[str, Any]:
    """Run an instrumented K-iteration trajectory on one frozen Protocol-A snapshot."""
    device = problem.device
    pinned = problem.pinned
    free = ~pinned

    x_ref_all = ref["x_traj_f64"].to(device=device)
    v_ref_all = ref["v_traj_f64"].to(device=device)
    b_ref_all = ref.get("body_traj_f64")
    if b_ref_all is not None:
        b_ref_all = b_ref_all.to(device=device)

    x_cur = x_ref_all[frame_idx].float().clone()
    x_star = x_ref_all[frame_idx + 1].double().clone()
    v_cur = v_ref_all[frame_idx].float().clone()
    b_cur = b_ref_all[frame_idx].float().clone() if b_ref_all is not None else None
    ctrl = problem.control_at(frame_idx)
    inertial = problem.predict(x_cur, v_cur, ctrl)
    b_tgt = ctrl.body_next.to(device=device, dtype=torch.float32) if ctrl.body_next is not None else b_cur
    ctx = problem.prepare_step(x_cur, b_cur, ctrl)

    e_init_ref = float(ref["e_init_f64"][frame_idx].item())
    e_star_ref = float(ref["e_star_f64"][frame_idx].item())
    x0_eval = inertial.clone()
    if ctrl.pin_targets is not None and bool(pinned.any()):
        x0_eval[pinned] = ctrl.pin_targets
    e0_t, _, _ = problem.eval_f64(x0_eval, inertial, x_cur, ctx, need_grad=False, need_hess_diag=False)
    denom = max(max(e_init_ref, float(e0_t.item())) - e_star_ref, 1e-6)

    # Build fresh graph & history exactly like LearnedNeDOSolver.reset_scene
    ctx0 = problem.prepare_step(problem.initial_positions, problem.initial_body(), problem.control_at(0))
    _, _, h_rest = problem.eval_f32(
        problem.initial_positions, problem.initial_positions, problem.initial_positions, ctx0,
        need_energy=False, need_grad=False, need_hess=True,
    )
    assert h_rest is not None
    v_stiff = ((h_rest[:, 0] + h_rest[:, 1] + h_rest[:, 2]) / 3.0).clamp_min(1e-6)
    graph = build_foundation_graph(
        problem.adjacency,
        problem.num_nodes,
        multigrid=getattr(net, "multigrid", False),
        coarse_levels=getattr(net, "coarse_levels", 2),
        coarsen_mode=getattr(net, "coarsen_mode", "fixed"),
        target_coarsen_ratio=getattr(net, "target_coarsen_ratio", 10.0),
        vertex_stiffness=v_stiff,
        amg_ratio_threshold=getattr(net, "amg_ratio_threshold", 10.0),
    )
    if hasattr(net, "_sa_amg_cache"):
        net._sa_amg_cache._cache.clear()
    history = net.initial_history(problem.initial_positions[None])
    max_log_scale = None
    if problem.dat_enabled:
        q_r = float(problem.manifest.material_params.get("query_radius", 0.02))
        gam = float(problem.manifest.material_params.get("dat_gamma", 0.85))
        max_log_scale = math.log(0.5 * gam * q_r)

    cand, b_pos = _init_candidate(problem, x_cur, inertial, b_cur, ctrl, ctx, tracker=None)

    # Compute H(x*) eigenspectrum once
    spec_star = _dense_hessian_spectrum(problem, x_star, inertial, x_cur, ctx) if compute_spectrum else None

    iter_logs: list[dict[str, Any]] = []
    spectral_checkpoints: dict[str, Any] = {}

    for it in range(K):
        e_f64_t, g_f64_t, h_f64_t = problem.eval_f64(cand, inertial, x_cur, ctx, need_grad=True, need_hess_diag=True)
        assert g_f64_t is not None and h_f64_t is not None
        e_f64 = float(e_f64_t.item())
        gap_k = max(0.0, (e_f64 - e_star_ref) / denom)

        _, grad, h6 = problem.eval_f32(cand, inertial, x_cur, ctx, need_energy=False, need_grad=True, need_hess=True)
        assert grad is not None and h6 is not None

        fric_stats: dict[str, float] = {}
        if isinstance(problem, ClothIPCProblem):
            h_fric, fric_stats = _compute_friction_tangent_hessian6(problem, cand, x_cur, ctx)
            if add_fric_hess_scale > 0.0:
                h6 = h6 + float(add_fric_hess_scale) * h_fric

        if it in (0, 15, K - 1) and compute_spectrum:
            e_err = cand.double() - x_star
            sp_star = _spectral_band_decomposition(spec_star, e_err, g_f64_t)
            sp_live = _dense_hessian_spectrum(problem, cand, inertial, x_cur, ctx) if it in (0, K - 1) else None
            live_summary = None
            if sp_live is not None and not sp_live.get("skipped", True):
                ev_l = sp_live["evals"]
                live_summary = {
                    "n_neg_evals": int((ev_l <= 0.0).sum().item()),
                    "ev_min": float(ev_l.min().item()),
                    "ev_max": float(ev_l.max().item()),
                }
            spectral_checkpoints[f"it_{it}"] = {
                "gap": gap_k,
                "proj_on_H_star": sp_star,
                "H_live_summary": live_summary,
                "nt_split_grad": _normal_tangent_split(g_f64_t, ctx.contact_normals, free),
                "nt_split_err": _normal_tangent_split(e_err, ctx.contact_normals, free),
                "fric_stats": fric_stats,
            }

        # Probe internal Krylov & SA-AMG state BEFORE net.forward mutates cache
        g_raw = grad.masked_fill(pinned[:, None], 0.0)[None]
        kstate = net._krylov_prepare_single_with_flag(g_raw, pinned, history, positions=None, hessian6=h6)
        (
            ks_s, ks_y, ks_valid, ks_ptr,
            S_v, Y_v, H_inv, u_sub, g_rem, d_inv_sqrt,
            is_fb, g_exact_rem, use_galerkin,
        ) = kstate
        G_sy = S_v @ Y_v.T
        g_sy_asym = float(((G_sy - G_sy.T).norm() / G_sy.norm().clamp_min(1e-18)).item())
        n_valid = int(ks_valid.sum().item())
        p_trust = solve_sym3x3_blocks(h6.detach().float(), g_raw[0].detach().float(), eps=1e-9, reg_rel=1e-4)
        p_trust_max = float(p_trust.masked_fill(pinned[:, None], 0.0).norm(dim=-1).amax().item())

        # Check contact_active & SA-AMG branch
        sa_state = net._sa_amg_cache.get_or_build(
            graph, None if history.positions is None else history.positions[0], h6, problem.inertia_diag,
            max_coarse=16, is_cold_start=(it == 0),
        )
        _, _, _, _, _, _, raw_contact_active = build_exact_coupled_surrogate(
            h6, sa_state.k_rest_tr, problem.inertia_diag, sa_state.topo, sa_state.prev_axes,
        )
        # Compute posterior backtrack signal (identical to multigrid.py)
        g_bt = g_raw[0].double()
        s_prev_bt = history.last_update[0].double().masked_fill(pinned[:, None], 0.0)
        g_prev_bt = history.last_gradient[0].double().masked_fill(pinned[:, None], 0.0)
        s_n2_bt = float((s_prev_bt * s_prev_bt).sum().item())
        gp_s_bt = float((g_prev_bt * s_prev_bt).sum().item())
        gc_s_bt = float((g_bt * s_prev_bt).sum().item())
        did_bt_amg = (s_n2_bt > 1e-20) and (0.5 * (gp_s_bt + gc_s_bt) > 0.0) and (gc_s_bt > 0.0) and (not bool(is_fb.item()))
        did_ov = (s_n2_bt > 1e-20) and (gc_s_bt > 0.0) and (not bool(is_fb.item()))

        # Execute exact eager MultigridOptimizer forward
        upd, next_hist = net(
            gradient=grad[None],
            history=history,
            pinned=pinned,
            graph=graph,
            hessian6=h6,
            inertia_diag=problem.inertia_diag,
        )
        dx = upd[0].masked_fill(pinned[:, None], 0.0)
        cd_after = int(sa_state.contact_cooldown.item())
        latched_contact = cd_after > 0
        ext_unpinned = bool((~pinned.any()) and (history.ext_force_seen is not None and history.ext_force_seen.any()))
        eff_contact = latched_contact or ext_unpinned

        # 1D line-search oracle along proposed direction dx (without mutating state)
        best_alpha = 1.0
        best_e = e_f64
        e_alpha1 = e_f64
        for alpha_try in (0.0, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0):
            x_try = cand + alpha_try * dx
            if ctrl.pin_targets is not None and bool(pinned.any()):
                x_try[pinned] = cand[pinned]
            if problem.dat_enabled:
                p_try = problem.project_dat(x_try, cand, b_pos, b_tgt, ctx)
                x_try = p_try.positions
            et_t, _, _ = problem.eval_f64(x_try, inertial, x_cur, ctx, need_grad=False, need_hess_diag=False)
            et = float(et_t.item())
            if abs(alpha_try - 1.0) < 1e-9:
                e_alpha1 = et
            if math.isfinite(et) and et < best_e:
                best_e = et
                best_alpha = alpha_try

        # Alignment with true error -(x - x*)
        e_err_f = (cand.double() - x_star)[free].reshape(-1)
        dx_f = dx.double()[free].reshape(-1)
        g_f = g_f64_t.double()[free].reshape(-1)
        cos_err = float((dx_f @ (-e_err_f)) / (dx_f.norm().clamp_min(1e-24) * e_err_f.norm().clamp_min(1e-24)))
        cos_g = float((dx_f @ (-g_f)) / (dx_f.norm().clamp_min(1e-24) * g_f.norm().clamp_min(1e-24)))
        g_dot_dx = float((g_f @ dx_f).item())

        x_prop = cand + dx
        if ctrl.pin_targets is not None and bool(pinned.any()):
            x_prop[pinned] = cand[pinned]

        clip_frac = 0.0
        waste_n_ratio = 0.0
        waste_t_ratio = 0.0
        dat_refresh = False
        if problem.dat_enabled:
            proj = problem.project_dat(x_prop, cand, b_pos, b_tgt, ctx)
            x_new = proj.positions
            b_pos = proj.body_positions
            clip_frac = float(proj.clipped_mask[free].float().mean().item())
            waste = (x_prop - x_new)[free].double()
            nrm = proj.contact_normals[free].double()
            n_len = nrm.norm(dim=-1, keepdim=True)
            n_hat = torch.where(n_len > 1e-8, nrm / n_len.clamp_min(1e-8), torch.zeros_like(nrm))
            w_n = (waste * n_hat).sum(dim=-1, keepdim=True) * n_hat
            w_t = waste - w_n
            dx_norm = float(dx_f.norm().item()) + 1e-18
            waste_n_ratio = float(w_n.norm().item() / dx_norm)
            waste_t_ratio = float(w_t.norm().item() / dx_norm)
            dat_refresh = bool(proj.needs_refresh)
            log_scale = next_hist.log_scale if max_log_scale is None else next_hist.log_scale.clamp_max(max_log_scale)
            history = History(
                next_hist.last_gradient,
                (x_new - cand)[None],
                log_scale,
                next_hist.latent,
                positions=x_new[None] if next_hist.positions is not None else None,
                ext_force_seen=next_hist.ext_force_seen,
                krylov_s=next_hist.krylov_s,
                krylov_y=next_hist.krylov_y,
                krylov_valid=next_hist.krylov_valid,
                krylov_ptr=next_hist.krylov_ptr,
            )
        else:
            x_new = x_prop
            history = next_hist

        cand = x_new
        iter_logs.append({
            "it": it,
            "gap": gap_k,
            "e_next_alpha1_gap": max(0.0, (e_alpha1 - e_star_ref) / denom),
            "e_best_alpha_gap": max(0.0, (best_e - e_star_ref) / denom),
            "best_alpha": best_alpha,
            "dx_max": float(dx.norm(dim=-1).amax().item()),
            "p_trust_max": p_trust_max,
            "g_dot_dx": g_dot_dx,
            "cos_neg_err": cos_err,
            "cos_neg_g": cos_g,
            "raw_contact": bool(raw_contact_active.item()),
            "eff_contact": eff_contact,
            "is_fb": bool(is_fb.item()),
            "n_valid_secants": n_valid,
            "g_sy_asym": g_sy_asym,
            "use_galerkin": bool(use_galerkin.item()),
            "did_bt_amg": did_bt_amg,
            "did_ov": did_ov,
            "clip_frac": clip_frac,
            "waste_n": waste_n_ratio,
            "waste_t": waste_t_ratio,
            "dat_refresh": dat_refresh,
            "log_scale": float(history.log_scale.mean().item()),
        })

    # Final evaluation at K
    e_fin_t, g_fin_t, _ = problem.eval_f64(cand, inertial, x_cur, ctx, need_grad=True, need_hess_diag=False)
    assert g_fin_t is not None
    final_gap = max(0.0, (float(e_fin_t.item()) - e_star_ref) / denom)
    if compute_spectrum:
        e_err = cand.double() - x_star
        spectral_checkpoints[f"it_{K}_final"] = {
            "gap": final_gap,
            "proj_on_H_star": _spectral_band_decomposition(spec_star, e_err, g_fin_t),
            "nt_split_grad": _normal_tangent_split(g_fin_t, ctx.contact_normals, free),
            "nt_split_err": _normal_tangent_split(e_err, ctx.contact_normals, free),
        }

    # Aggregate trajectory diagnostics
    n_resets = sum(1 for row in iter_logs[1:] if row["is_fb"])
    n_bt = sum(1 for row in iter_logs if row["did_bt_amg"])
    n_uphill = sum(1 for row in iter_logs if row["g_dot_dx"] >= 0.0)
    n_energy_inc = sum(1 for row in iter_logs if row["e_next_alpha1_gap"] > row["gap"] * 1.001 + 1e-12)
    n_contact_branch = sum(1 for row in iter_logs if row["eff_contact"])
    mean_best_alpha = float(np.mean([r["best_alpha"] for r in iter_logs]))
    gap_k15 = iter_logs[15]["gap"] if len(iter_logs) > 15 else final_gap

    return {
        "frame": frame_idx,
        "K": K,
        "add_fric_hess_scale": add_fric_hess_scale,
        "gap_k0": iter_logs[0]["gap"],
        "gap_k15": gap_k15,
        "gap_k_final": final_gap,
        "mid_frame_resets": n_resets,
        "backtrack_iters": n_bt,
        "uphill_iters": n_uphill,
        "energy_increase_iters": n_energy_inc,
        "contact_branch_iters": n_contact_branch,
        "mean_best_alpha": mean_best_alpha,
        "mean_clip_frac": float(np.mean([r["clip_frac"] for r in iter_logs])),
        "mean_waste_n": float(np.mean([r["waste_n"] for r in iter_logs])),
        "mean_waste_t": float(np.mean([r["waste_t"] for r in iter_logs])),
        "spectral": spectral_checkpoints,
        "iters": iter_logs,
    }


def _print_summary(scene_id: str, ckpt_name: str, diag: dict[str, Any]) -> None:
    print(
        f"\n=== [{ckpt_name}] {scene_id} (frame={diag['frame']}, fric_H={diag['add_fric_hess_scale']:.1f}) ===",
        flush=True,
    )
    print(
        f"  gap: K0={diag['gap_k0']:.3e} -> K15={diag['gap_k15']:.3e} -> K{diag['K']}={diag['gap_k_final']:.3e} | "
        f"resets={diag['mid_frame_resets']} bt={diag['backtrack_iters']} uphill={diag['uphill_iters']} "
        f"E_inc={diag['energy_increase_iters']} contact_branch={diag['contact_branch_iters']}/{diag['K']} "
        f"mean_alpha*={diag['mean_best_alpha']:.2f} clip={diag['mean_clip_frac']:.3f} "
        f"wN={diag['mean_waste_n']:.2f} wT={diag['mean_waste_t']:.2f}",
        flush=True,
    )
    for tag in ("it_0", "it_15", f"it_{diag['K']}_final"):
        sp = diag["spectral"].get(tag)
        if not sp:
            continue
        p = sp.get("proj_on_H_star", {})
        if not p.get("skipped", True):
            b = p["bands"]
            print(
                f"  [{tag:11s}] gap={sp['gap']:.3e} |H*|={p['m_dof']} n_neg={p['n_neg_evals']} "
                f"kappa={p['kappa_pos']:.2e} | "
                f"E-err bands: neg={b['neg_le_0']['e_H_energy_frac']*100:4.1f}% "
                f"uLow={b['ultra_low_1e-4']['e_H_energy_frac']*100:4.1f}% "
                f"low5={b['low_5pct']['e_H_energy_frac']*100:4.1f}% "
                f"mid={b['mid_5_50pct']['e_H_energy_frac']*100:4.1f}% "
                f"hi={b['high_50_99pct']['e_H_energy_frac']*100:4.1f}% "
                f"top1={b['top_1pct_stiff']['e_H_energy_frac']*100:4.1f}%",
                flush=True,
            )
            print(
                f"                L2-err:      neg={b['neg_le_0']['e_l2_frac']*100:4.1f}% "
                f"uLow={b['ultra_low_1e-4']['e_l2_frac']*100:4.1f}% "
                f"low5={b['low_5pct']['e_l2_frac']*100:4.1f}% "
                f"mid={b['mid_5_50pct']['e_l2_frac']*100:4.1f}% "
                f"hi={b['high_50_99pct']['e_l2_frac']*100:4.1f}% "
                f"top1={b['top_1pct_stiff']['e_l2_frac']*100:4.1f}%",
                flush=True,
            )
            if sp.get("H_live_summary"):
                hl = sp["H_live_summary"]
                print(
                    f"                H_live:      n_neg={hl['n_neg_evals']} "
                    f"ev_min={hl['ev_min']:.2e} ev_max={hl['ev_max']:.2e}",
                    flush=True,
                )
        nt_g = sp.get("nt_split_grad", {})
        nt_e = sp.get("nt_split_err", {})
        if nt_g:
            print(
                f"                N/T split:   g(N={nt_g['normal_frac']*100:4.1f}%, T={nt_g['tangent_frac']*100:4.1f}%, "
                f"free={nt_g['free_noncontact_frac']*100:4.1f}%) | "
                f"e(N={nt_e['normal_frac']*100:4.1f}%, T={nt_e['tangent_frac']*100:4.1f}%, "
                f"free={nt_e['free_noncontact_frac']*100:4.1f}%)",
                flush=True,
            )
        fs = sp.get("fric_stats", {})
        if fs and (fs.get("n_body_active", 0) > 0 or fs.get("n_cloth_active", 0) > 0):
            print(
                f"                Friction:    body(act={fs['n_body_active']}, stick={fs['n_body_stick']}, "
                f"slip={fs['n_body_slip']}, k_max={fs['k_fric_body_max']:.2e}, k_med={fs['k_fric_body_med']:.2e}) | "
                f"cloth(act={fs['n_cloth_active']}, stick={fs['n_cloth_stick']}, k_max={fs['k_fric_cloth_max']:.2e})",
                flush=True,
            )

    # Print sample iterations to inspect step dynamics
    sample_its = [0, 1, 2, 3, 5, 10, 14, 15, 20, 29]
    print("  Iter trace (it | gap -> a1_gap | best_a -> best_gap | dx_max | p_tr | cosE | val | asym | fb/bt/ov/c | clip):", flush=True)
    for row in diag["iters"]:
        if row["it"] in sample_its or row["it"] == diag["K"] - 1:
            flags = (
                ("R" if row["is_fb"] else ".")
                + ("B" if row["did_bt_amg"] else ".")
                + ("O" if row["did_ov"] else ".")
                + ("C" if row["eff_contact"] else ".")
            )
            print(
                f"    {row['it']:2d} | {row['gap']:.2e} -> {row['e_next_alpha1_gap']:.2e} | "
                f"a*={row['best_alpha']:3.1f}->{row['e_best_alpha_gap']:.2e} | "
                f"{row['dx_max']:.2e} | {row['p_trust_max']:.2e} | {row['cos_neg_err']:+.2f} | "
                f"{row['n_valid_secants']:2d} | {row['g_sy_asym']:.2f} | {flags} | {row['clip_frac']:.2f}",
                flush=True,
            )


def _arena_configs() -> dict[str, NonlinearKrylovConfig]:
    return {
        "pncg_quad2": NonlinearKrylovConfig(
            method="pncg", line_search="quad2", nn_blend=0.25, cold_start_nn_only=True,
            shell_edge_transverse_beta=0.015, contact_handoff=True, bounded_fric_beta=0.0,
        ),
        "plbfgs_quad2": NonlinearKrylovConfig(
            method="plbfgs", line_search="quad2", krylov_dim=20, lbfgs_window=20,
            nn_blend=0.25, cold_start_nn_only=True, shell_edge_transverse_beta=0.015,
            contact_handoff=True, bounded_fric_beta=0.0,
        ),
        "anderson_quad2": NonlinearKrylovConfig(
            method="anderson", line_search="quad2", krylov_dim=12, lbfgs_window=6,
            nn_blend=0.25, cold_start_nn_only=True, shell_edge_transverse_beta=0.015,
            contact_handoff=True, bounded_fric_beta=0.0,
        ),
        "maxwell_galerkin_ls": NonlinearKrylovConfig(
            method="galerkin_hybrid", line_search="orth_quad2", krylov_dim=20, lbfgs_window=20,
            nn_blend=0.25, cold_start_nn_only=True, skip_slot0_abd=True,
            shell_edge_transverse_beta=0.015, peel_planar_contact=False,
            contact_handoff=True, contact_ls_expand=True, bounded_fric_beta=0.0,
        ),
        "maxwell_galerkin_ls_fric2": NonlinearKrylovConfig(
            method="galerkin_hybrid", line_search="orth_quad2", krylov_dim=20, lbfgs_window=20,
            nn_blend=0.25, cold_start_nn_only=True, skip_slot0_abd=True,
            shell_edge_transverse_beta=0.015, peel_planar_contact=False,
            contact_handoff=True, contact_ls_expand=True,
            bounded_fric_beta=2.0, fric_body_only=True, fric_refresh_interval=2,
        ),
        "maxwell_galerkin_secant": NonlinearKrylovConfig(
            method="galerkin_hybrid", line_search="secant", krylov_dim=30, lbfgs_window=20,
            gamma_min=0.15, gamma_max=1.5, init_step=0.50,
            nn_blend=0.25, cold_start_nn_only=True, skip_slot0_abd=True,
            use_corotational_surrogate=False, shell_edge_transverse_beta=0.02, peel_planar_contact=False,
            contact_handoff=True, contact_ls_expand=False, bounded_fric_beta=0.0,
        ),
        "corot_unified_k20": NonlinearKrylovConfig(
            method="galerkin_hybrid", line_search="secant", krylov_dim=20, lbfgs_window=20,
            lbfgs_window_planar=8, gamma_min=0.15, gamma_max=1.5, init_step=0.50,
            nn_blend=0.25, cold_start_nn_only=True, skip_slot0_abd=True,
            use_corotational_surrogate=True, allow_planar_galerkin=False, use_live_positions=False,
            shell_edge_transverse_beta=0.02, peel_planar_contact=False,
            contact_handoff=True, contact_ls_expand=False, bounded_fric_beta=0.0,
        ),
        "corot_hybrid_k20": NonlinearKrylovConfig(
            method="galerkin_hybrid", line_search="secant", krylov_dim=20, lbfgs_window=20,
            lbfgs_window_planar=8, gamma_min=0.15, gamma_max=1.5, init_step=0.50,
            nn_blend=0.25, cold_start_nn_only=True, skip_slot0_abd=True,
            use_corotational_surrogate=True, allow_planar_galerkin=False, use_live_positions=True,
            shell_edge_transverse_beta=0.02, peel_planar_contact=False,
            contact_handoff=True, contact_ls_expand=False, bounded_fric_beta=0.0,
        ),
        "corot_hybrid_k20_fric1": NonlinearKrylovConfig(
            method="galerkin_hybrid", line_search="secant", krylov_dim=20, lbfgs_window=20,
            gamma_min=0.15, gamma_max=1.5, init_step=0.50,
            nn_blend=0.25, cold_start_nn_only=True, skip_slot0_abd=True,
            use_corotational_surrogate=True, allow_planar_galerkin=False,
            shell_edge_transverse_beta=0.02, peel_planar_contact=False,
            contact_handoff=True, contact_ls_expand=False,
            bounded_fric_beta=1.0, fric_body_only=True, fric_refresh_interval=2,
        ),
        "corot_gal_k20_handoff": NonlinearKrylovConfig(
            method="galerkin_hybrid", line_search="secant", krylov_dim=20, lbfgs_window=20,
            gamma_min=0.15, gamma_max=1.5, init_step=0.50,
            nn_blend=0.25, cold_start_nn_only=True, skip_slot0_abd=True,
            use_corotational_surrogate=True, allow_planar_galerkin=True,
            shell_edge_transverse_beta=0.02, peel_planar_contact=False,
            contact_handoff=True, contact_ls_expand=False, bounded_fric_beta=0.0,
        ),
        "corot_gal_k30_handoff": NonlinearKrylovConfig(
            method="galerkin_hybrid", line_search="secant", krylov_dim=30, lbfgs_window=20,
            gamma_min=0.15, gamma_max=1.5, init_step=0.50,
            nn_blend=0.25, cold_start_nn_only=True, skip_slot0_abd=True,
            use_corotational_surrogate=True, shell_edge_transverse_beta=0.02, peel_planar_contact=False,
            contact_handoff=True, contact_ls_expand=False, bounded_fric_beta=0.0,
        ),
        "corot_gal_k20_pure": NonlinearKrylovConfig(
            method="galerkin_hybrid", line_search="secant", krylov_dim=20, lbfgs_window=20,
            gamma_min=0.15, gamma_max=1.5, init_step=0.50,
            nn_blend=0.25, cold_start_nn_only=True, skip_slot0_abd=True,
            use_corotational_surrogate=True, shell_edge_transverse_beta=0.02, peel_planar_contact=False,
            contact_handoff=False, contact_ls_expand=False, bounded_fric_beta=0.0,
        ),
        "corot_gal_k30_pure": NonlinearKrylovConfig(
            method="galerkin_hybrid", line_search="secant", krylov_dim=30, lbfgs_window=20,
            gamma_min=0.15, gamma_max=1.5, init_step=0.50,
            nn_blend=0.25, cold_start_nn_only=True, skip_slot0_abd=True,
            use_corotational_surrogate=True, shell_edge_transverse_beta=0.02, peel_planar_contact=False,
            contact_handoff=False, contact_ls_expand=False, bounded_fric_beta=0.0,
        ),
    }


def run_arena(
    ckpts: dict[str, Path],
    profile: str,
    ks: list[int],
    variant_names: list[str],
    *,
    scenes_override: list[str] | None = None,
    run_protocol_b: bool = False,
    device: torch.device,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Run apples-to-apples arena on frozen checkpoints against certified Newton baselines."""
    _set_deterministic(0)
    scene_ids = list(scenes_override) if scenes_override else list(PROFILES[profile]["scenes"])
    is_ext = bool(PROFILES[profile].get("extended", False))

    # Load pre-cached RTX 4090 classical Newton/PCG baselines
    newton_gaps: dict[str, dict[str, float]] = {str(k): {} for k in ks}
    for bpath in (DEFAULT_BASELINES_CACHE, DEFAULT_EXTENDED_BASELINES_CACHE):
        if bpath.is_file():
            bdata = json.loads(bpath.read_text())
            for k in ks:
                kk = str(k)
                nw = bdata.get("by_k", {}).get(kk, {}).get("protocol_a", {}).get("baseline_damped_newton_ccd", {})
                for sid, row in nw.items():
                    newton_gaps[kk][sid] = float(row["rel_energy_gap_median"])

    all_cfgs = _arena_configs()
    problems: dict[str, tuple[BenchProblem, dict[str, Any]]] = {}
    for sid in scene_ids:
        prob = build_scene(sid, device=device)
        cache = DEFAULT_EXTENDED_REF_CACHE if sid in PROFILES["extended"]["scenes"] else DEFAULT_REF_CACHE
        ref = load_or_build_reference(prob, cache)
        problems[sid] = (prob, ref)

    arena_results: dict[str, Any] = {
        "profile": profile,
        "scene_ids": scene_ids,
        "ks": ks,
        "run_protocol_b": run_protocol_b,
        "newton_gaps": newton_gaps,
        "runs": {},
    }

    for ckpt_name, ckpt_path in ckpts.items():
        net = load_optimizer(str(ckpt_path), device)
        net.eval()

        solvers: list[tuple[str, Any]] = []
        if "baseline" in variant_names:
            solvers.append((f"{ckpt_name}:baseline", LearnedNeDOSolver(net, device, name=f"{ckpt_name}:baseline", use_fused=True)))
        if "baseline_eager" in variant_names:
            solvers.append((f"{ckpt_name}:baseline_eager", LearnedNeDOSolver(net, device, name=f"{ckpt_name}:baseline_eager", use_fused=False)))
        for vname in variant_names:
            if vname in ("baseline", "baseline_eager"):
                continue
            if vname not in all_cfgs:
                raise ValueError(f"Unknown arena variant {vname!r}; available: {sorted(all_cfgs)}")
            solvers.append((
                f"{ckpt_name}:{vname}",
                NonlinearKrylovBenchSolver(net, device, cfg=all_cfgs[vname], name=f"{ckpt_name}:{vname}"),
            ))

        for sname, solver in solvers:
            arena_results["runs"][sname] = {}
            for k in ks:
                kk = str(k)
                pa_map = {}
                pb_map = {}
                for sid in scene_ids:
                    prob, ref = problems[sid]
                    ra = eval_protocol_a(prob, solver, ref, K=k)
                    pa_map[sid] = ra
                    if run_protocol_b:
                        rb = eval_protocol_b(prob, solver, ref, K=k)
                        pb_map[sid] = rb

                # Compute per-group GM & Newton-parity ratio
                groups: dict[str, list[float]] = {}
                nw_groups: dict[str, list[float]] = {}
                for sid, ra in pa_map.items():
                    if ra.tier == 0:
                        continue
                    groups.setdefault(ra.group, []).append(ra.rel_energy_gap_median)
                    if sid in newton_gaps[kk]:
                        nw_groups.setdefault(ra.group, []).append(newton_gaps[kk][sid])

                gm_mod = {g: _geomean(vals, floor=GM_FLOOR) for g, vals in groups.items()}
                gm_nw = {g: _geomean(vals, floor=GM_FLOOR) for g, vals in nw_groups.items()}
                parity = {
                    g: (gm_mod[g] / gm_nw[g] if g in gm_nw and gm_nw[g] > 0 else float("nan"))
                    for g in gm_mod
                }
                gate = evaluate_two_stage_gates(sname, pa_map, pb_map) if run_protocol_b else None
                wall_mean = float(np.mean([ra.step_wall_ms_mean for ra in pa_map.values()]))

                # Print concise leaderboard row
                g_order = ["spec_lock", "nonlin_lowfreq", "contact_filter", "friction_time", "manip", "stress_scale"]
                g_str = " | ".join(f"{g[:6]}={parity[g]:.2f}x" for g in g_order if g in parity)
                pass_str = ""
                if gate is not None:
                    n_viol = len(gate.violations)
                    v_txt = ", ".join(f"{v.scene_id}:{v.rule}={v.value}" for v in gate.violations)
                    pass_str = f" | PASS={gate.stage1_pass} (viols={n_viol}{': ' + v_txt if v_txt else ''})"
                print(f"[K={k:2d}] {sname:34s} | {g_str} | wall={wall_mean:5.1f}ms{pass_str}", flush=True)

                per_scene = {}
                for sid, ra in pa_map.items():
                    nw_g = newton_gaps[kk].get(sid)
                    rat = (max(ra.rel_energy_gap_median, GM_FLOOR) / max(nw_g, GM_FLOOR)) if nw_g is not None else None
                    row_d: dict[str, Any] = {
                        "group": ra.group,
                        "gap": ra.rel_energy_gap_median,
                        "newton_gap": nw_g,
                        "vs_newton": rat,
                        "wall_ms": ra.step_wall_ms_mean,
                        "pen": ra.penetrations_total,
                        "tun": ra.tunneling_total,
                        "exploded": ra.exploded,
                    }
                    if sid in pb_map:
                        rb = pb_map[sid]
                        row_d.update({
                            "pb_pen": rb.total_penetrations,
                            "pb_tun": rb.total_tunneling,
                            "disp_ratio": rb.disp_ratio,
                            "rot_err_deg": rb.body_rot_err_max_deg,
                            "se3_equiv_mm": rb.se3_equiv_rms_mm,
                            "lin_mom": rb.lin_mom_drift_ms,
                            "ang_mom": rb.ang_mom_drift_rel,
                            "macroscopic": rb.macroscopic,
                        })
                    per_scene[sid] = row_d
                    if not is_ext or sid in (
                        "nonlin_buckling_strip", "nonlin_rod_twist",
                        "manip_cloth_pinch_lift", "manip_sheet_insert",
                        "manip_cable_peg_wrap", "manip_soft_grasp_rotate",
                        "fric_stick_slip", "cnt_layer_pile",
                        "extreme_stiff_1e8_coupled", "scale_hires_cloth_tet_10k",
                    ):
                        r_txt = f"{rat:6.2f}x" if rat is not None else "   n/a"
                        pb_txt = f" disp={row_d['disp_ratio']:.2f} pen={row_d['pb_pen']}" if "disp_ratio" in row_d else ""
                        print(f"    {sid:26s}: gap={ra.rel_energy_gap_median:.2e} ({r_txt} Nw) {ra.step_wall_ms_mean:5.1f}ms{pb_txt}", flush=True)

                arena_results["runs"][sname][kk] = {
                    "group_gm": gm_mod,
                    "group_newton_gm": gm_nw,
                    "group_vs_newton": parity,
                    "wall_ms_mean": wall_mean,
                    "stage1_pass": None if gate is None else gate.stage1_pass,
                    "violations": [] if gate is None else [
                        {"scene": v.scene_id, "rule": v.rule, "val": v.value, "limit": v.limit}
                        for v in gate.violations
                    ],
                    "per_scene": per_scene,
                }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(arena_results, indent=2) + "\n")
        print(f"\nSaved arena JSON to {out_path}", flush=True)
    return arena_results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["diagnose", "arena"], default="diagnose")
    parser.add_argument(
        "--ckpts",
        nargs="+",
        default=[
            "t013=/data/shared/runs/unified/ar_newton_parity_wave1_t013/weights_ema_latest.pt",
            "h050=/data/shared/runs/unified/t2_contact_manip_h050_v1/weights_ema_latest.pt",
        ],
    )
    parser.add_argument(
        "--scenes",
        nargs="+",
        default=["nonlin_buckling_strip", "manip_cloth_pinch_lift", "manip_sheet_insert", "fric_stick_slip"],
    )
    parser.add_argument("--profile", default="extended", choices=sorted(PROFILES.keys()))
    parser.add_argument("--arena-scenes", nargs="+", default=None)
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["baseline", "galerkin_vc_quad2", "galerkin_vc_quad2_fric2", "galerkin_vc_secant", "plbfgs_quad2", "pncg_quad2", "anderson_quad2"],
    )
    parser.add_argument("--ks", nargs="+", type=int, default=[15, 30])
    parser.add_argument("--protocol-b", action="store_true", default=False)
    parser.add_argument("--k", type=int, default=30)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--prob003-ablation", action="store_true", default=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    _set_deterministic(0)
    device = torch.device(args.device)
    ckpts = _parse_kv(args.ckpts)

    if args.mode == "arena":
        run_arena(
            ckpts,
            args.profile,
            args.ks,
            args.variants,
            scenes_override=args.arena_scenes,
            run_protocol_b=args.protocol_b,
            device=device,
            out_path=args.out,
        )
        return

    results: dict[str, Any] = {}

    for ckpt_name, ckpt_path in ckpts.items():
        net = load_optimizer(str(ckpt_path), device)
        net.eval()
        results[ckpt_name] = {}
        for sid in args.scenes:
            prob = build_scene(sid, device=device)
            extended = sid in PROFILES["extended"]["scenes"]
            cache = DEFAULT_EXTENDED_REF_CACHE if extended else DEFAULT_REF_CACHE
            ref = load_or_build_reference(prob, cache)
            snaps = [int(f) for f in ref.get("snapshot_frames", prob.manifest.snapshot_frames)]
            # Pick representative middle/late snapshot where nonlinear buckling / pinch-lift / insert is active
            snap_idx = snaps[len(snaps) // 2]
            if sid == "manip_cloth_pinch_lift" and len(snaps) >= 4:
                snap_idx = snaps[3]  # lift phase under pinch
            elif sid == "nonlin_buckling_strip" and len(snaps) >= 4:
                snap_idx = snaps[3]  # post-buckling bifurcation
            elif sid == "manip_sheet_insert" and len(snaps) >= 4:
                snap_idx = snaps[3]  # active slot insertion

            diag = diagnose_snapshot(net, prob, ref, snap_idx, K=args.k, add_fric_hess_scale=0.0, compute_spectrum=True)
            _print_summary(sid, ckpt_name, diag)
            entry: dict[str, Any] = {"baseline": diag}

            # Causal PROB-003 ablation on ClothIPC friction scenes
            if args.prob003_ablation and isinstance(prob, ClothIPCProblem) and float(prob.model.material.friction) > 0.0:
                diag_fric = diagnose_snapshot(
                    net, prob, ref, snap_idx, K=args.k, add_fric_hess_scale=1.0, compute_spectrum=False
                )
                _print_summary(sid, f"{ckpt_name}+fricH", diag_fric)
                entry["prob003_fric_hess"] = diag_fric

            results[ckpt_name][sid] = entry

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2) + "\n")
        print(f"\nSaved full diagnostic JSON to {args.out}", flush=True)


if __name__ == "__main__":
    main()
