"""Dual-Protocol Evaluation Engine for NeDO V2 bench:
  - Protocol A: Single-step / short-window optimization on frozen float64 keyframes
  - Protocol B: Full closed-loop rollout with invariants, jitter, SE(3) equivariance, and DAT diagnostics
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import torch

from ..eval.ref_cache import compute_coupled_momenta
from ..physics.abd import affine_matrices
from .problem import BenchProblem, CoupledSmoothProblem
from .scenes_batch1 import random_so3
from .solvers import BenchSolver, DATDiagnostics

EPS_ENERGY_DENOM = 1e-6


@dataclass
class ProtocolAResult:
    scene_id: str
    tier: int
    group: str
    solver_name: str
    energy_contract: str
    dat_enabled: bool
    K: int
    wall_budget_ms: float | None
    n_snapshots: int
    exploded: bool
    rel_energy_gap_mean: float
    rel_energy_gap_median: float
    rel_energy_gap_worst: float
    precond_grad_res_mean: float
    precond_grad_res_worst: float
    precond_grad_ratio_mean: float
    step_wall_ms_mean: float
    time_to_eps_ms_median: float | None
    eps_reached_frac: float
    penetrations_total: int
    tunneling_total: int
    dat_diag: dict[str, float | int] | None = None
    per_snapshot: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ProtocolBResult:
    scene_id: str
    tier: int
    group: str
    solver_name: str
    energy_contract: str
    dat_enabled: bool
    K: int
    wall_budget_ms: float | None
    num_frames: int
    exploded: bool
    nan_frames: int
    init_penetrations: int
    total_penetrations: int
    total_tunneling: int
    min_clearance_mm: float
    disp_ratio: float
    pos_nrmse: float
    body_pos_err_max_mm: float
    body_pos_err_rms_mm: float
    body_rot_err_max_deg: float
    energy_jitter_d2: float
    contact_force_jitter_d2: float
    step_wall_ms_mean: float
    lin_mom_drift_ms: float | None = None
    ang_mom_drift_rel: float | None = None
    se3_equiv_rms_mm: float | None = None
    macroscopic: dict[str, float] = field(default_factory=dict)
    dat_diag: dict[str, float | int] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _aggregate_dat(diags: list[DATDiagnostics]) -> dict[str, float | int] | None:
    if not diags:
        return None
    n = len(diags)
    return {
        "clip_frac": float(sum(d.clip_frac for d in diags) / n),
        "waste_norm_ratio_normal": float(sum(d.waste_norm_ratio_normal for d in diags) / n),
        "waste_norm_ratio_tangent": float(sum(d.waste_norm_ratio_tangent for d in diags) / n),
        "delta_e_post_mean": float(sum(d.delta_e_post_mean for d in diags) / n),
        "dat_refreshes": int(sum(d.dat_refreshes for d in diags)),
    }


def _precond_grad_norm(g: torch.Tensor, h6: torch.Tensor, free: torch.Tensor) -> float:
    if not bool(free.any()):
        return 0.0
    gf = g[free].double()
    hd = ((h6[free, 0] + h6[free, 1] + h6[free, 2]) / 3.0).double().clamp_min(1e-12).unsqueeze(-1)
    return float((gf * hd.rsqrt()).square().mean().sqrt().item())


def _second_diff_jitter(series: list[float]) -> float:
    if len(series) < 3:
        return 0.0
    arr = np.asarray(series, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        return float("inf")
    d2 = arr[2:] - 2.0 * arr[1:-1] + arr[:-2]
    denom = float(np.sqrt(np.mean(arr * arr))) + 1e-8
    return float(np.sqrt(np.mean(d2 * d2))) / denom


def _second_diff_vec_jitter(vecs: list[np.ndarray]) -> float:
    if len(vecs) < 3:
        return 0.0
    arr = np.stack(vecs, axis=0).astype(np.float64)
    if not np.all(np.isfinite(arr)):
        return float("inf")
    d2 = arr[2:] - 2.0 * arr[1:-1] + arr[:-2]
    denom = float(np.sqrt(np.mean(np.sum(arr * arr, axis=-1)))) + 1e-8
    return float(np.sqrt(np.mean(np.sum(d2 * d2, axis=-1)))) / denom


def _abd_max_rot_err_deg(problem: CoupledSmoothProblem, x_traj: torch.Tensor, x_ref: torch.Tensor) -> float:
    if problem.system.abd is None:
        return 0.0
    sl = problem.system.slices["abd"].sl
    lens = problem.system.abd.lengths.to(device=x_traj.device, dtype=torch.float64)
    max_deg = 0.0
    T = min(len(x_traj), len(x_ref))
    for t in range(T):
        a = affine_matrices(x_traj[t, sl].double(), lens)
        ar = affine_matrices(x_ref[t, sl].double(), lens)
        # Polar projection to closest SO(3) via SVD
        u, _, vh = torch.linalg.svd(a)
        r = u @ vh
        ur, _, vhr = torch.linalg.svd(ar)
        rr = ur @ vhr
        rel = r @ rr.transpose(-1, -2)
        tr = rel.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        cos_th = ((tr - 1.0) * 0.5).clamp(-1.0, 1.0)
        deg = float(torch.rad2deg(torch.acos(cos_th)).max().item())
        max_deg = max(max_deg, deg)
    return max_deg


@torch.no_grad()
def eval_protocol_a(
    problem: BenchProblem,
    solver: BenchSolver,
    ref_payload: dict[str, Any],
    *,
    K: int = 15,
    wall_budget_ms: float | None = None,
    target_eps: float = 1e-2,
) -> ProtocolAResult:
    """Protocol A: Single-step optimization on frozen float64 keyframes (zero historical drift)."""
    device = problem.device
    free = ~problem.pinned
    x_ref_all = ref_payload["x_traj_f64"].to(device=device)
    v_ref_all = ref_payload["v_traj_f64"].to(device=device)
    b_ref_all = ref_payload.get("body_traj_f64")
    if b_ref_all is not None:
        b_ref_all = b_ref_all.to(device=device)
    e_init_all = ref_payload["e_init_f64"]
    e_star_all = ref_payload["e_star_f64"]
    snaps = [int(f) for f in ref_payload.get("snapshot_frames", problem.manifest.snapshot_frames) if int(f) < len(e_star_all)]
    if not snaps:
        snaps = [0]

    gaps: list[float] = []
    pre_grads: list[float] = []
    pre_ratios: list[float] = []
    wall_ms_list: list[float] = []
    t_eps_list: list[float] = []
    dat_list: list[DATDiagnostics] = []
    per_snap: list[dict[str, Any]] = []
    exploded_any = False
    pen_total = 0
    tun_total = 0

    for f_idx in snaps:
        x_cur = x_ref_all[f_idx].float().clone()
        v_cur = v_ref_all[f_idx].float().clone()
        b_cur = b_ref_all[f_idx].float().clone() if b_ref_all is not None else None
        ctrl = problem.control_at(f_idx)
        inertial = problem.predict(x_cur, v_cur, ctrl)
        ctx = problem.prepare_step(x_cur, b_cur, ctrl)

        # Evaluate initial preconditioned gradient & float64 energy at frozen frame start
        x0_eval = inertial.clone()
        if ctrl.pin_targets is not None and bool(problem.pinned.any()):
            x0_eval[problem.pinned] = ctrl.pin_targets
        e0_t, g0_t, h0_t = problem.eval_f64(x0_eval, inertial, x_cur, ctx, need_grad=True, need_hess_diag=True)
        assert g0_t is not None and h0_t is not None
        pre_g0 = _precond_grad_norm(g0_t, h0_t, free)

        e_init_ref = float(e_init_all[f_idx].item())
        e_star_ref = float(e_star_all[f_idx].item())

        solver.reset_scene(problem)
        outcome = solver.solve_step(
            problem, x_cur, v_cur, b_cur, ctrl, ctx,
            K=K, wall_budget_ms=wall_budget_ms,
            target_eps=target_eps, e_init_ref=e_init_ref, e_star_ref=e_star_ref,
        )
        wall_ms_list.append(outcome.wall_ms)
        if outcome.time_to_eps_ms is not None:
            t_eps_list.append(outcome.time_to_eps_ms)
        if outcome.dat_diag is not None:
            dat_list.append(outcome.dat_diag)

        if outcome.exploded or not bool(torch.isfinite(outcome.positions).all()):
            exploded_any = True
            gaps.append(float("inf"))
            pre_grads.append(float("inf"))
            pre_ratios.append(float("inf"))
            per_snap.append({"frame": f_idx, "exploded": True})
            continue

        rep = problem.audit_penetrations(x_cur, outcome.positions, b_cur, outcome.body_positions)
        pen_total += rep.body_penetrations + rep.self_intersections
        tun_total += rep.tunneling_events

        e_k_t, g_k_t, h_k_t = problem.eval_f64(outcome.positions, inertial, x_cur, ctx, need_grad=True, need_hess_diag=True)
        assert g_k_t is not None and h_k_t is not None
        e_k = float(e_k_t.item())
        e0_eff = max(e_init_ref, float(e0_t.item()))
        denom = max(e0_eff - e_star_ref, EPS_ENERGY_DENOM)
        # Non-negative floored gap (numerical float64 precision floor 1e-12)
        gap = max(0.0, (e_k - e_star_ref) / denom)
        pre_gk = _precond_grad_norm(g_k_t, h_k_t, free)
        pre_rat = pre_gk / max(pre_g0, 1e-8)

        gaps.append(gap)
        pre_grads.append(pre_gk)
        pre_ratios.append(pre_rat)
        per_snap.append({
            "frame": f_idx,
            "rel_energy_gap": gap,
            "precond_grad_res": pre_gk,
            "precond_grad_ratio": pre_rat,
            "wall_ms": outcome.wall_ms,
            "time_to_eps_ms": outcome.time_to_eps_ms,
            "iters_run": outcome.iters_run,
            "penetrations": rep.body_penetrations + rep.self_intersections,
            "tunneling": rep.tunneling_events,
            "dat_diag": None if outcome.dat_diag is None else outcome.dat_diag.to_dict(),
        })

    finite_gaps = [g for g in gaps if math.isfinite(g)]
    finite_pg = [g for g in pre_grads if math.isfinite(g)]
    finite_pr = [g for g in pre_ratios if math.isfinite(g)]

    return ProtocolAResult(
        scene_id=problem.manifest.scene_id,
        tier=problem.manifest.tier,
        group=problem.manifest.group,
        solver_name=solver.name,
        energy_contract=problem.energy_contract,
        dat_enabled=problem.dat_enabled,
        K=K,
        wall_budget_ms=wall_budget_ms,
        n_snapshots=len(snaps),
        exploded=exploded_any,
        rel_energy_gap_mean=float(np.mean(finite_gaps)) if (finite_gaps and not exploded_any) else float("inf"),
        rel_energy_gap_median=float(np.median(finite_gaps)) if (finite_gaps and not exploded_any) else float("inf"),
        rel_energy_gap_worst=float(max(gaps)) if gaps else float("inf"),
        precond_grad_res_mean=float(np.mean(finite_pg)) if (finite_pg and not exploded_any) else float("inf"),
        precond_grad_res_worst=float(max(pre_grads)) if pre_grads else float("inf"),
        precond_grad_ratio_mean=float(np.mean(finite_pr)) if (finite_pr and not exploded_any) else float("inf"),
        step_wall_ms_mean=float(np.mean(wall_ms_list)) if wall_ms_list else 0.0,
        time_to_eps_ms_median=float(np.median(t_eps_list)) if t_eps_list else None,
        eps_reached_frac=float(len(t_eps_list) / max(1, len(snaps))),
        penetrations_total=pen_total,
        tunneling_total=tun_total,
        dat_diag=_aggregate_dat(dat_list),
        per_snapshot=per_snap,
    )


@torch.no_grad()
def _run_closed_loop_trajectory(
    problem: BenchProblem,
    solver: BenchSolver,
    *,
    num_frames: int,
    K: int,
    wall_budget_ms: float | None = None,
) -> dict[str, Any]:
    """Execute one closed-loop rollout, returning trajectories and per-frame diagnostics."""
    device = problem.device
    x = problem.initial_positions.float().clone()
    v = problem.initial_velocity.float().clone()
    b = problem.initial_body()
    b_cur = b.float().clone() if b is not None else None

    init_rep = problem.audit_penetrations(x, x, b_cur, b_cur)
    solver.reset_scene(problem)

    x_traj = [x.clone()]
    v_traj = [v.clone()]
    b_traj = [b_cur.clone()] if b_cur is not None else None
    energies: list[float] = []
    contact_forces: list[np.ndarray] = []
    wall_ms_list: list[float] = []
    dat_list: list[DATDiagnostics] = []
    body_err_max_mm = 0.0
    body_err_sq_sum = 0.0
    body_err_count = 0

    total_pen = 0
    total_tunnel = 0
    min_clear_m = init_rep.min_clearance_m
    nan_frames = 0
    exploded = False

    for frame in range(num_frames):
        ctrl = problem.control_at(frame)
        inertial = problem.predict(x, v, ctrl)
        ctx = problem.prepare_step(x, b_cur, ctrl)

        outcome = solver.solve_step(
            problem, x, v, b_cur, ctrl, ctx, K=K, wall_budget_ms=wall_budget_ms
        )
        wall_ms_list.append(outcome.wall_ms)
        if outcome.dat_diag is not None:
            dat_list.append(outcome.dat_diag)

        if outcome.exploded or not bool(torch.isfinite(outcome.positions).all()):
            nan_frames += 1
            exploded = True
            break

        x_next = outcome.positions.float()
        b_next = outcome.body_positions.float() if outcome.body_positions is not None else b_cur

        rep = problem.audit_penetrations(x, x_next, b_cur, b_next)
        total_pen += rep.body_penetrations + rep.self_intersections
        total_tunnel += rep.tunneling_events
        min_clear_m = min(min_clear_m, rep.min_clearance_m)

        # Prescribed rigid collider tracking error (mm)
        if b_next is not None and ctrl.body_next is not None:
            diff_m = (b_next - ctrl.body_next.to(device=device, dtype=torch.float32)).norm(dim=-1)
            body_err_max_mm = max(body_err_max_mm, float(diff_m.max().item()) * 1000.0)
            body_err_sq_sum += float((diff_m * diff_m).sum().item())
            body_err_count += len(diff_m)

        # Energy & contact force telemetry for high-frequency jitter
        e_t, _, _ = problem.eval_f32(x_next, inertial, x, ctx, need_energy=True, need_grad=False, need_hess=False)
        if e_t is not None and math.isfinite(float(e_t.item())):
            energies.append(float(e_t.item()))
        cf = problem.contact_force_vector(x_next, x, ctx)
        contact_forces.append(cf.detach().cpu().numpy())

        v_next = (x_next - x) / problem.dt
        x = x_next
        v = v_next
        b_cur = b_next

        x_traj.append(x.clone())
        v_traj.append(v.clone())
        if b_traj is not None and b_cur is not None:
            b_traj.append(b_cur.clone())

    return {
        "x_traj": torch.stack(x_traj, dim=0),
        "v_traj": torch.stack(v_traj, dim=0),
        "b_traj": torch.stack(b_traj, dim=0) if b_traj is not None else None,
        "init_penetrations": init_rep.total_violations,
        "total_penetrations": total_pen,
        "total_tunneling": total_tunnel,
        "min_clearance_mm": (min_clear_m * 1000.0) if math.isfinite(min_clear_m) else float("inf"),
        "nan_frames": nan_frames,
        "exploded": exploded,
        "body_pos_err_max_mm": body_err_max_mm,
        "body_pos_err_rms_mm": math.sqrt(body_err_sq_sum / max(1, body_err_count)) * 1000.0,
        "energies": energies,
        "contact_forces": contact_forces,
        "wall_ms_list": wall_ms_list,
        "dat_list": dat_list,
    }


@torch.no_grad()
def eval_protocol_b(
    problem: BenchProblem,
    solver: BenchSolver,
    ref_payload: dict[str, Any] | None = None,
    *,
    num_frames: int | None = None,
    K: int = 15,
    wall_budget_ms: float | None = None,
) -> ProtocolBResult:
    """Protocol B: Full closed-loop rollout with invariants, jitter, SE(3) equivariance, and envelopes."""
    T = int(problem.manifest.num_frames if num_frames is None else num_frames)
    run = _run_closed_loop_trajectory(problem, solver, num_frames=T, K=K, wall_budget_ms=wall_budget_ms)
    x_traj: torch.Tensor = run["x_traj"]
    v_traj: torch.Tensor = run["v_traj"]
    b_traj: torch.Tensor | None = run["b_traj"]

    x_ref_t: torch.Tensor | None = None
    disp_ratio = 1.0
    pos_nrmse = 0.0
    body_rot_err_deg = 0.0

    if ref_payload is not None and not run["exploded"]:
        x_ref_all = ref_payload["x_traj_f64"].to(device=problem.device, dtype=torch.float32)
        T_cmp = min(len(x_traj), len(x_ref_all))
        x_ref_t = x_ref_all[:T_cmp]
        x_cmp = x_traj[:T_cmp]
        free = ~problem.pinned
        if bool(free.any()) and T_cmp >= 2:
            d_sol = (x_cmp[1:, free] - x_cmp[:-1, free]).norm(dim=-1).sum()
            d_ref = (x_ref_t[1:, free] - x_ref_t[:-1, free]).norm(dim=-1).sum()
            if float(d_ref.item()) > 1e-6:
                disp_ratio = float(d_sol.item() / d_ref.item())
            elif float(d_sol.item()) <= 1e-4:
                disp_ratio = 1.0  # Static equilibrium scene: both near-zero
            else:
                disp_ratio = float("inf")
            err_rms = float((x_cmp[:, free] - x_ref_t[:, free]).square().mean().sqrt().item())
            scale = max(float((x_ref_t[-1, free] - x_ref_t[0, free]).norm(dim=-1).mean().item()), 0.02)
            pos_nrmse = err_rms / scale
        if isinstance(problem, CoupledSmoothProblem):
            body_rot_err_deg = _abd_max_rot_err_deg(problem, x_cmp, x_ref_t)

    # Special Tier 0 invariants for `canary_se3_free`: momentum conservation + SO(3) equivariance
    lin_mom_drift: float | None = None
    ang_mom_drift: float | None = None
    se3_equiv_rms_mm: float | None = None
    if problem.manifest.scene_id == "canary_se3_free" and isinstance(problem, CoupledSmoothProblem) and not run["exploded"]:
        p0, l0, m_tot = compute_coupled_momenta(problem.system, x_traj[0], v_traj[0])
        p_end, l_end, _ = compute_coupled_momenta(problem.system, x_traj[-1], v_traj[-1])
        lin_mom_drift = float((p_end - p0).norm().item()) / max(m_tot, 1e-8)
        ang_mom_drift = float((l_end - l0).norm().item()) / max(float(l0.norm().item()), 1e-3)

        # Run rotated copy R * x0 and verify R^{-1} x_rot == x_orig
        rot_seed = int(problem.manifest.mesh_params.get("rot_seed", 202601))
        R_np = random_so3(rot_seed)
        R_t = torch.as_tensor(R_np, dtype=torch.float32, device=problem.device)
        prob_rot = problem.rotated_copy(R_np)
        run_rot = _run_closed_loop_trajectory(prob_rot, solver, num_frames=T, K=K, wall_budget_ms=wall_budget_ms)
        if run_rot["exploded"]:
            se3_equiv_rms_mm = float("inf")
        else:
            x_unrot = run_rot["x_traj"][-1] @ R_t  # R^T x_rot
            se3_equiv_rms_mm = float((x_unrot - x_traj[-1]).square().mean().sqrt().item()) * 1000.0

    macro = problem.macroscopic_metrics(x_traj, b_traj, x_ref_t)

    return ProtocolBResult(
        scene_id=problem.manifest.scene_id,
        tier=problem.manifest.tier,
        group=problem.manifest.group,
        solver_name=solver.name,
        energy_contract=problem.energy_contract,
        dat_enabled=problem.dat_enabled,
        K=K,
        wall_budget_ms=wall_budget_ms,
        num_frames=T,
        exploded=run["exploded"],
        nan_frames=run["nan_frames"],
        init_penetrations=run["init_penetrations"],
        total_penetrations=run["total_penetrations"],
        total_tunneling=run["total_tunneling"],
        min_clearance_mm=run["min_clearance_mm"],
        disp_ratio=disp_ratio,
        pos_nrmse=pos_nrmse,
        body_pos_err_max_mm=run["body_pos_err_max_mm"],
        body_pos_err_rms_mm=run["body_pos_err_rms_mm"],
        body_rot_err_max_deg=body_rot_err_deg,
        energy_jitter_d2=_second_diff_jitter(run["energies"]),
        contact_force_jitter_d2=_second_diff_vec_jitter(run["contact_forces"]),
        step_wall_ms_mean=float(np.mean(run["wall_ms_list"])) if run["wall_ms_list"] else 0.0,
        lin_mom_drift_ms=lin_mom_drift,
        ang_mom_drift_rel=ang_mom_drift,
        se3_equiv_rms_mm=se3_equiv_rms_mm,
        macroscopic=macro,
        dat_diag=_aggregate_dat(run["dat_list"]),
    )
