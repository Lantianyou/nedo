"""Executable Problem-Set Quantitative Diagnostic Probes (`PROB-001` .. `PROB-007`).

Turns the structured problem cards in `research/problems/PROB-*.yaml` into runnable,
reproducible quantitative experiments WITHOUT modifying any locked files in
`src/nedo/eval/` or `src/nedo/bench_v2/`.
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import torch

from ..bench_v2.manifest import get_manifest
from ..bench_v2.problem import BenchProblem, FrameControl, StepContext, _ipc_potential_f64
from ..bench_v2.reference import solve_frame_f64_newton_ccd
from ..bench_v2.scenes_tier1_extra import build_tier1_extra_scene
from ..bench_v2.solvers import BlockJacobiPCGSolver
from ..benchmark.adapter import NPCOv2BenchSolver
from .gates import evaluate_tiered_pareto_gate
from .physics_hoi import (
    PrismaticLimitServo,
    friction_tangent_hessian6_spd_f64,
)
from .scenes_hoi import build_hoi_grasp_lift, build_hoi_peg_in_hole_compliant

# ---------------------------------------------------------------------------
# PROB-001 Probe: Newton's 3rd Law, FD Gradient Check, & Anti-Locking Rigid DAT
# ---------------------------------------------------------------------------


def probe_prob001_twoway_ipc_and_dat(device: torch.device | str = "cuda") -> dict[str, Any]:
    """Verify two-way ABD IPC Newton's 3rd law, float64 FD gradient accuracy, and anti-locking DAT."""
    dev = torch.device(device)
    prob = build_hoi_grasp_lift(device=dev, num_frames=24)

    # Construct an active eccentric contact state where both jaws press on the free block
    x = prob.initial_positions.double().clone()
    # Move jaws inward by 2.8mm so active IPC gap is ~1.7mm < d_hat=3.0mm, plus slight y-offset for eccentric torque!
    x[4:8, 0] += 0.0028
    x[4:8, 1] += 0.0030
    x[8:12, 0] -= 0.0028
    x[8:12, 1] -= 0.0030
    c_prev = x.clone()
    c_prev[0:4, 1] -= 0.0008  # induce tangential slip so friction is active too!

    # 1. Pure contact energy Newton's 3rd law check (disable table for isolated body-body contact)
    saved_table_y = prob.table_y
    prob.table_y = None
    x_req = x.clone().requires_grad_(True)
    with torch.enable_grad():
        e_c = prob._contact_energy_f64(x_req, c_prev)
        g_c = torch.autograd.grad(e_c, x_req)[0].detach()
    prob.table_y = saved_table_y

    # Total linear force sum across all 3 interacting bodies MUST be 0 (Newton's 3rd Law)
    f_per_body = [-g_c[4 * b : 4 * b + 4].sum(dim=0) for b in range(3)]
    net_force_sum = float(torch.stack(f_per_body, dim=0).sum(dim=0).norm().item())
    force_scale = max(float(f_per_body[0].norm().item()), float(f_per_body[1].norm().item()), 1e-12)

    # Total angular torque sum about world origin across all 3 bodies: sum_i (q_i x (-g_i)) == 0
    tau_total = torch.linalg.cross(x, -g_c, dim=-1).sum(dim=0)
    tau_scale = max(float(torch.linalg.cross(x[0:4], -g_c[0:4], dim=-1).sum(dim=0).norm().item()), 1e-12)
    net_torque_rel = float(tau_total.norm().item()) / tau_scale

    # 2. Central finite-difference check on full HOI variational energy E(x; x_lag=x) vs autograd gradient
    ctrl = prob.control_at(10)
    ctx = prob.prepare_step(x.float(), None, ctrl)
    i64 = x.clone()
    x_lag = x.detach().clone()
    x_req_full = x.clone().requires_grad_(True)
    with torch.enable_grad():
        e_full = prob._eval_energy_f64_differentiable(x_req_full, i64, c_prev, ctx, x_lag=x_lag)
        g_ana = torch.autograd.grad(e_full, x_req_full)[0].detach()
    eps_fd = 1e-7
    g_fd = torch.zeros_like(g_ana)
    for idx in range(len(x)):
        for axis in range(3):
            xp = x.clone()
            xm = x.clone()
            xp[idx, axis] += eps_fd
            xm[idx, axis] -= eps_fd
            ep = prob._eval_energy_f64_differentiable(xp, i64, c_prev, ctx, x_lag=x_lag)
            em = prob._eval_energy_f64_differentiable(xm, i64, c_prev, ctx, x_lag=x_lag)
            g_fd[idx, axis] = (ep - em) / (2.0 * eps_fd)
    fd_rel_err = float((g_ana - g_fd).norm().item() / max(float(g_fd.norm().item()), 1e-12))

    # 3. Anti-locking Rigid DAT probe on narrow-slot chamfered peg
    peg = build_hoi_peg_in_hole_compliant(device=dev, num_frames=24)
    # Build upright peg strictly inside the narrow slot, 0.5mm from the right vertical wall
    # (peg half_w=15mm, slot_half=19mm -> wall at x=+19mm, peg right face at x=+18.5mm -> COM x=+3.5mm)
    eye3 = torch.eye(3, dtype=torch.float64, device=dev)
    L_peg = float(peg.abd.lengths[0].item())
    c_peg = torch.tensor([0.0035, 0.050, 0.0], dtype=torch.float64, device=dev)
    x_peg = torch.cat((c_peg.unsqueeze(0), c_peg.unsqueeze(0) + L_peg * eye3), dim=0)
    x_prop = x_peg.clone()
    x_prop[:, 0] += 0.0030  # aggressively violates right wall (+3.0mm into wall, 6x the 0.5mm gap!)
    x_prop[:, 1] -= 0.0050  # legitimate downward tangential slide (-5.0mm)
    ctrl_p = peg.control_at(10)
    ctx_p = peg.prepare_step(x_peg.float(), None, ctrl_p)

    # Pure scalar binary search progress (for comparison)
    dx = x_prop - x_peg
    lo, hi = 0.0, 1.0
    min_d0, _, _ = peg._min_signed_distances_f64(x_peg)
    safe_floor = max((1.0 - peg.dat_gamma) * max(min_d0, 1e-7), 5e-6)
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        if peg._is_safe_state_f64(x_peg + mid * dx, safe_floor):
            lo = mid
        else:
            hi = mid
    scalar_slide_mm = abs(float((lo * dx[0, 1]).item())) * 1000.0

    # Our anti-locking rigid-consistent DAT
    proj = peg.project_dat(x_prop.float(), x_peg.float(), None, None, ctx_p)
    antilock_slide_mm = abs(float((proj.positions[0, 1].double() - x_peg[0, 1]).item())) * 1000.0
    rep_after = peg.audit_penetrations(x_peg.float(), proj.positions, None, None)

    return {
        "problem_id": "PROB-001",
        "bucket": "physics_model",
        "newton_3rd_law_force_abs": net_force_sum,
        "newton_3rd_law_force_rel": net_force_sum / force_scale,
        "newton_3rd_law_torque_rel": net_torque_rel,
        "fd_grad_rel_err": fd_rel_err,
        "dat_scalar_slide_mm": scalar_slide_mm,
        "dat_antilock_slide_mm": antilock_slide_mm,
        "dat_antilock_gain_x": antilock_slide_mm / max(scalar_slide_mm, 1e-6),
        "dat_post_penetrations": rep_after.total_violations,
        "pass": (
            (net_force_sum / force_scale) < 1e-10
            and fd_rel_err < 1e-6
            and antilock_slide_mm > 2.0 * scalar_slide_mm
            and rep_after.total_violations == 0
        ),
    }


# ---------------------------------------------------------------------------
# PROB-003 Probe: Live A/B Test of Missing Tangential Friction SPD 3x3 Hessian
# on REAL locked `bench_v2` `fric_stick_slip` (read-only wrapper, zero edits to bench_v2!)
# ---------------------------------------------------------------------------


class _FrictionHessianABWrapper:
    """Read-only diagnostic proxy around `ClothIPCProblem` to test `PROB-003` hypothesis A/B."""

    def __init__(self, inner: BenchProblem, *, add_friction_hess: bool) -> None:
        self._inner = inner
        self.add_friction_hess = bool(add_friction_hess)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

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
        e, g, h6 = self._inner.eval_f32(
            x, inertial, current, ctx, need_energy=need_energy, need_grad=need_grad, need_hess=need_hess
        )
        if (not self.add_friction_hess) or (not need_hess) or h6 is None or ctx.body_contact is None:
            return e, g, h6

        # Add exact tangential friction SPD 3x3 Hessian block for active body-plane contacts
        bc = ctx.body_contact
        inner_any: Any = self._inner
        model = inner_any.model
        cfg = model.config
        mat = model.material
        fric = float(mat.friction)
        eps_f = float(cfg.friction_eps) * float(cfg.dt)
        if fric <= 0.0 or eps_f <= 0.0:
            return e, g, h6

        x64 = x.detach().double()
        c64 = current.detach().double()
        pts = bc.collision_points.to(device=x.device, dtype=torch.float64)       # (N, C, 3)
        nrm = bc.collision_normals.to(device=x.device, dtype=torch.float64)      # (N, C, 3)
        disp = bc.collision_displacement.to(device=x.device, dtype=torch.float64)  # (N, C, 3)
        radius = float(cfg.body_contact_radius)
        stiff = float(cfg.body_contact_stiffness)
        beps = float(cfg.barrier_eps)

        gap = ((x64[:, None, :] - pts) * nrm).sum(dim=-1)  # (N, C)
        valid = (nrm * nrm).sum(dim=-1) > 1e-12
        active = valid & (gap < radius)
        if not bool(active.any()):
            return e, g, h6

        _, load = _ipc_potential_f64(gap, radius, stiff, beps)
        rel = (x64 - c64)[:, None, :] - disp  # (N, C, 3)
        n_v, n_c = gap.shape
        h_flat = friction_tangent_hessian6_spd_f64(
            nrm.reshape(-1, 3),
            rel.reshape(-1, 3),
            (fric * torch.where(active, load, torch.zeros_like(load))).reshape(-1),
            eps_f,
        )
        h_fric = h_flat.reshape(n_v, n_c, 6).sum(dim=1).to(h6.dtype)
        return e, g, h6 + h_fric


def probe_prob003_friction_hessian_ab(
    device: torch.device | str = "cuda",
    *,
    K_values: tuple[int, ...] = (8, 15, 30),
    ckpt_path: str = "checkpoints/npco_v2.pt",
) -> dict[str, Any]:
    """Run controlled A/B experiment on real `fric_stick_slip` proving PROB-003 root cause."""
    dev = torch.device(device)
    prob = build_tier1_extra_scene(get_manifest("fric_stick_slip"), dev)

    # Roll forward 14 frames with exact Float64 Newton-CCD to reach a high-load STICK frame
    x = prob.initial_positions.double().clone()
    v = prob.initial_velocity.double().clone()
    b = prob.initial_body()
    b_cur = b.double().clone() if b is not None else None

    target_frame = 12
    e_init_ref = 0.0
    e_star_ref = 0.0
    snap_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, FrameControl, StepContext] | None = None

    for f in range(target_frame + 1):
        ctrl = prob.control_at(f)
        inertial = prob.predict(x.float(), v.float(), ctrl).double()
        ctx = prob.prepare_step(x.float(), None if b_cur is None else b_cur.float(), ctrl)
        x_next, b_next, info = solve_frame_f64_newton_ccd(
            prob, inertial, inertial, x, b_cur, ctrl, ctx, max_newton_iters=25, cg_max_iters=40, grad_inf_tol=1e-7
        )
        if f == target_frame:
            e_init_ref = float(info["e_init"])
            e_star_ref = float(info["e_star"])
            snap_state = (x.float().clone(), v.float().clone(), None if b_cur is None else b_cur.float().clone(), ctrl, ctx)
            break
        v = (x_next - x) / prob.dt
        x = x_next
        b_cur = b_next

    assert snap_state is not None
    x_s, v_s, b_s, ctrl_s, ctx_s = snap_state
    inertial_s = prob.predict(x_s, v_s, ctrl_s)
    denom = max(e_init_ref - e_star_ref, 1e-6)

    solvers_cfg: list[tuple[str, Any]] = [
        ("block_jacobi_pcg", BlockJacobiPCGSolver(name="pcg", damping=0.5, line_search=True)),
    ]
    if Path(ckpt_path).exists():
        solvers_cfg.append(
            (
                "npco_v2",
                NPCOv2BenchSolver.from_checkpoint(
                    ckpt_path,
                    device=dev,
                    name="npco_v2",
                    cfg_overrides={"use_fused_kernels": dev.type == "cuda"},
                ),
            )
        )

    ab_results: dict[str, Any] = {}
    for s_label, solver in solvers_cfg:
        ab_results[s_label] = {}
        for K in K_values:
            gaps_ab: dict[str, float] = {}
            for mode, add_fh in (("without_fric_hess_current", False), ("with_spd_fric_hess_fix", True)):
                wrapped: Any = _FrictionHessianABWrapper(prob, add_friction_hess=add_fh)
                ctx_fresh = prob.prepare_step(x_s, b_s, ctrl_s)
                solver.reset_scene(wrapped)
                out = solver.solve_step(wrapped, x_s, v_s, b_s, ctrl_s, ctx_fresh, K=K)
                if out.exploded or not bool(torch.isfinite(out.positions).all()):
                    gap = float("inf")
                else:
                    e_k_t, _, _ = prob.eval_f64(out.positions, inertial_s, x_s, ctx_fresh, need_grad=False, need_hess_diag=False)
                    gap = max(0.0, (float(e_k_t.item()) - e_star_ref) / denom)
                gaps_ab[mode] = gap
            g_old = gaps_ab["without_fric_hess_current"]
            g_new = gaps_ab["with_spd_fric_hess_fix"]
            gaps_ab["improvement_factor_x"] = (g_old / max(g_new, 1e-9)) if (math.isfinite(g_old) and math.isfinite(g_new)) else float("nan")
            ab_results[s_label][f"K={K}"] = gaps_ab

    return {
        "problem_id": "PROB-003",
        "bucket": "solver_numerics",
        "scene_id": "fric_stick_slip",
        "snapshot_frame": target_frame,
        "e_init_ref": e_init_ref,
        "e_star_ref": e_star_ref,
        "ab_results": ab_results,
    }


# ---------------------------------------------------------------------------
# PROB-004 Probe: Unilateral C^2 Joint Limit & Huber PD Force Saturation
# ---------------------------------------------------------------------------


def probe_prob004_joint_limits_and_pd(device: torch.device | str = "cuda") -> dict[str, Any]:
    """Verify Huber PD smooth force saturation <= f_max and unilateral C^2 joint limit barrier."""
    dev = torch.device(device)
    f_max = 10.0
    kp = 1000.0
    ps = PrismaticLimitServo(
        body_id=0,
        local_anchor=(0.0, 0.0, 0.0),
        world_origin=(0.0, 0.0, 0.0),
        axis=(1.0, 0.0, 0.0),
        ref_rot=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        k_trans=1e5,
        k_rot=1e3,
        s_min=-0.05,
        s_max=+0.05,
        limit_margin=0.005,
        k_limit=5e4,
        kp=kp,
        kd=0.0,
        f_max=f_max,
        target_idx=0,
    )
    lens = torch.tensor([0.1], dtype=torch.float64, device=dev)
    eye = torch.eye(3, dtype=torch.float64, device=dev)

    # Sweep target error from 0 to 0.20m (20x saturation scale delta=0.01m)
    max_observed_force = 0.0
    for err in (0.0, 0.005, 0.01, 0.05, 0.20):
        q = torch.cat((torch.zeros((1, 3), dtype=torch.float64, device=dev), 0.1 * eye), dim=0).requires_grad_(True)
        tgt = torch.tensor([err], dtype=torch.float64, device=dev)
        with torch.enable_grad():
            e = ps.energy_f64(q, q.detach(), lens, tgt, dt=1.0 / 60.0)
            g = torch.autograd.grad(e, q)[0].detach()
        fx = abs(float(g[:, 0].sum().item()))
        max_observed_force = max(max_observed_force, fx)

    # Test unilateral barrier near s_max = 0.05 (at s = 0.049, force must push strongly negative!)
    q_lim = torch.cat((torch.tensor([[0.049, 0.0, 0.0]], dtype=torch.float64, device=dev), torch.tensor([[0.049, 0.0, 0.0]], dtype=torch.float64, device=dev) + 0.1 * eye), dim=0).requires_grad_(True)
    tgt_far = torch.tensor([0.08], dtype=torch.float64, device=dev)  # commanding past limit
    with torch.enable_grad():
        e_l = ps.energy_f64(q_lim, q_lim.detach(), lens, tgt_far, dt=1.0 / 60.0)
        g_l = torch.autograd.grad(e_l, q_lim)[0].detach()
    net_force_at_limit = float((-g_l[:, 0].sum()).item())  # must be < 0 (barrier overpowers saturated PD!)

    return {
        "problem_id": "PROB-004",
        "bucket": "physics_model",
        "pd_f_max_spec": f_max,
        "pd_max_observed_force": max_observed_force,
        "pd_saturation_ratio": max_observed_force / f_max,
        "net_restoring_force_at_limit_n": net_force_at_limit,
        "barrier_overpowers_saturated_pd": net_force_at_limit < 0.0,
        "pass": (max_observed_force <= f_max * 1.0001) and (net_force_at_limit < 0.0),
    }


# ---------------------------------------------------------------------------
# PROB-005 Probe: Tiered Pareto Anti-Seesaw Gate Replay on Real Wave-1 Data
# ---------------------------------------------------------------------------


def probe_prob005_tiered_pareto_replay() -> dict[str, Any]:
    """Replay real Wave-1 Anchor vs Champion `t007` + green-jitter breakthrough through Tiered Pareto Gate."""
    anchor_k30 = {
        "contact_filter": 1.01,
        "nonlin_lowfreq": 5.91,
        "friction_time": 73.57,
        "manip": 14.40,
    }
    t007_k30 = {
        "contact_filter": 1.01,
        "nonlin_lowfreq": 5.97,
        "friction_time": 10.81,
        "manip": 20.84,  # +44.7% unmet regression!
    }
    green_jitter_breakthrough = {
        "contact_filter": 1.08,  # +6.9% inside green <= 1.5x -> MUST BE ALLOWED!
        "nonlin_lowfreq": 5.80,
        "friction_time": 1.50,   # huge breakthrough!
        "manip": 14.10,
    }

    dec_t007 = evaluate_tiered_pareto_gate(t007_k30, anchor_k30, stage1_pass=True)
    dec_good = evaluate_tiered_pareto_gate(green_jitter_breakthrough, anchor_k30, stage1_pass=True)

    return {
        "problem_id": "PROB-005",
        "bucket": "nn_training",
        "t007_replay": dec_t007.to_dict(),
        "green_jitter_breakthrough_replay": dec_good.to_dict(),
        "pass": (dec_t007.decision == "SCOUT") and (dec_good.decision == "CHAMPION"),
    }


# ---------------------------------------------------------------------------
# PROB-007 Probe: Phase-by-Phase 16.6ms Wall-Clock Profiling Breakdown
# ---------------------------------------------------------------------------


def probe_prob007_phase_profile(
    device: torch.device | str = "cuda",
    *,
    K: int = 15,
    n_iters_avg: int = 10,
) -> dict[str, Any]:
    """Measure phase-by-phase millisecond budget vs 16.67ms (60Hz) target on L2-MVP #1 & #2."""
    from .scenes_hoi import build_hoi_soft_pad_rigid_twist

    dev = torch.device(device)
    breakdown: dict[str, Any] = {}
    for sid, prob in (
        ("hoi_rigid_block_grasp_lift", build_hoi_grasp_lift(device=dev, num_frames=24)),
        ("hoi_soft_pad_rigid_twist", build_hoi_soft_pad_rigid_twist(device=dev, num_frames=24)),
    ):
        x = prob.initial_positions.clone()
        v = prob.initial_velocity.clone()
        ctrl = prob.control_at(10)
        inert = prob.predict(x, v, ctrl)
        ctx = prob.prepare_step(x, None, ctrl)

        # Warmup
        prob.eval_f32(x, inert, x, ctx, need_energy=True, need_grad=True, need_hess=False)
        prob.eval_f32(x, inert, x, ctx, need_energy=False, need_grad=False, need_hess=True)
        prob.project_dat(inert, x, None, None, ctx)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

        t0 = time.perf_counter()
        for _ in range(n_iters_avg):
            prob.eval_f32(x, inert, x, ctx, need_energy=True, need_grad=True, need_hess=False)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        eg_ms = (time.perf_counter() - t0) * 1000.0 / n_iters_avg

        t0 = time.perf_counter()
        for _ in range(n_iters_avg):
            prob.eval_f32(x, inert, x, ctx, need_energy=False, need_grad=False, need_hess=True)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        hess_ms = (time.perf_counter() - t0) * 1000.0 / n_iters_avg

        t0 = time.perf_counter()
        for _ in range(n_iters_avg):
            prob.project_dat(inert, x, None, None, ctx)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        dat_ms = (time.perf_counter() - t0) * 1000.0 / n_iters_avg

        est_k_ms = K * (eg_ms + hess_ms + dat_ms)
        breakdown[sid] = {
            "n_nodes": prob.num_nodes,
            "per_iter_eval_eg_ms": round(eg_ms, 3),
            "per_iter_eval_hess_ms": round(hess_ms, 3),
            "per_iter_dat_project_ms": round(dat_ms, 3),
            "per_iter_total_ms": round(eg_ms + hess_ms + dat_ms, 3),
            "est_K15_frame_ms": round(est_k_ms, 2),
            "est_K15_hz": round(1000.0 / max(est_k_ms, 1e-6), 2),
            "budget_16p67ms_ratio": round(est_k_ms / 16.667, 2),
        }

    return {
        "problem_id": "PROB-007",
        "bucket": "fused_perf",
        "K": K,
        "scenes": breakdown,
    }


def run_all_problem_probes(device: torch.device | str = "cuda") -> dict[str, Any]:
    """Execute the full quantitative Problem-Set diagnostic probe suite."""
    return {
        "PROB-001": probe_prob001_twoway_ipc_and_dat(device=device),
        "PROB-003": probe_prob003_friction_hessian_ab(device=device),
        "PROB-004": probe_prob004_joint_limits_and_pd(device=device),
        "PROB-005": probe_prob005_tiered_pareto_replay(),
        "PROB-007": probe_prob007_phase_profile(device=device),
    }
