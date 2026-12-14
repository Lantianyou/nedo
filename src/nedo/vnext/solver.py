"""Unified NPCO v2 Solver (Single Train/Inference Forward Loop) & BenchSolver Adapter.

Guarantees:
  - Identical forward physics & solver path in training (`record_trace=True`) and inference (`record_trace=False`).
  - Zero training overhead when `record_trace=False` (pure `@torch.no_grad()` execution, no StepTrace allocation).
  - Exact residual-floor stall guard so already-converged (`0.00e+0`) frames never trigger spurious Tier-1 escalations.
  - Strictly non-polluting `OptimizerState.commit_step` on rejected steps.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import torch

from ..bench_v2.problem import BenchProblem, FrameControl, StepContext
from ..bench_v2.solvers import StepOutcome, _DATTracker, _sync
from .config import NPCOv2Config, SolverBudget
from .metric import build_local_metric_f64
from .network import ProposalNetwork, clip_proposals_to_vcycle
from .oracle import BenchProblemOracle, PhysicsOracle, adaptive_max_coarse
from .safety import (
    apply_dat_boundary,
    compute_npco_w1_loss,
    pick_dat_normals,
    run_line_search_1d,
)
from .state import FrameTelemetry, OptimizerState, PhysicsState, StepTrace
from .subspace import SurrogateAnchoredSecantOp, solve_subspace_2d_num, solve_subspace_4d_anchored
from .vcycle import apply_learned_spd_vcycle, build_honest_amg_bundle, solve_tier1_pcg


@dataclass
class FrameSolveResult:
    """Result returned by `UnifiedSolver.solve_frame`."""

    phys: PhysicsState
    opt: OptimizerState
    telemetry: FrameTelemetry
    traces: list[StepTrace] | None = None


class UnifiedSolver:
    """Single train-inference NPCO v2 solver operating on any `PhysicsOracle`."""

    def __init__(
        self,
        model: ProposalNetwork | None,
        cfg: NPCOv2Config | None = None,
    ) -> None:
        self.model = model
        self.cfg = cfg if cfg is not None else NPCOv2Config()

    @staticmethod
    def _cap_step(dx: torch.Tensor, max_norm: float) -> torch.Tensor:
        """Differentiable infinity-norm step cap preventing catastrophic overshoot."""
        peak = dx.detach().norm(dim=-1).amax()
        peak_val = float(peak.item())
        if peak_val > max_norm and peak_val > 1e-18:
            return dx * (max_norm / peak)
        return dx

    def iterate(
        self,
        oracle: PhysicsOracle,
        phys: PhysicsState,
        opt: OptimizerState,
        *,
        iter_idx: int,
        max_escalations: int,
        record_trace: bool = False,
        prev_trace: StepTrace | None = None,
        telemetry: FrameTelemetry | None = None,
        tracker: _DATTracker | None = None,
    ) -> tuple[bool, StepTrace | None]:
        """Execute one unified NPCO v2 iteration (Tier-0 + optional on-demand Tier-1).

        Returns `(should_stop, optional_step_trace)`.
        When `record_trace=False`, runs under `torch.no_grad()` with zero autograd graph or trace overhead.
        """
        cfg = self.cfg
        pinned = oracle.pinned
        pin_m = pinned[:, None]
        free = ~pinned
        n_free = max(1, int(free.sum().item()))

        # Truncated BPTT boundary (W=1 by default per Wave-2 W2-B)
        if record_trace and iter_idx > 0 and (iter_idx % max(1, cfg.bptt_window) == 0):
            opt.detach_graph()

        # 0. Decoupled kinematic body advance before cloth evaluation & line search (moving_body scenes)
        body_moved = oracle.advance_moving_bodies(phys)

        # Anchor fixed-lag friction at current iteration state
        phys.x_lag = phys.x.detach().clone()

        # 1. Physics evaluation at current state (reuse cached_eval if valid)
        t_p0 = time.perf_counter()
        if phys.cached_eval is not None:
            ev = phys.cached_eval
            phys.cached_eval = None
        else:
            ev = oracle.evaluate(phys, phys.x, x_lag=phys.x_lag)
            if telemetry is not None:
                telemetry.energy_evals += 1
                telemetry.grad_evals += 1
        if telemetry is not None:
            telemetry.physics_dat_ms += (time.perf_counter() - t_p0) * 1000.0

        # Reuse current evaluation as post-step gradient for previous recorded trace if state unchanged
        if record_trace and prev_trace is not None and not body_moved:
            if (
                prev_trace.accepted
                and (not prev_trace.escalated)
                and prev_trace.grad_after_f64 is None
                and prev_trace.x_acc_diff is not None
                and prev_trace.x_acc_diff.requires_grad
            ):
                prev_trace.energy_after = ev.energy
                prev_trace.grad_after_f64 = ev.grad_f64
                prev_trace.hess6_after_f32 = ev.hess6_f32

        e_before = ev.energy
        g_f64 = ev.grad_f64.detach().double().masked_fill(pin_m, 0.0)
        h6_f32 = ev.hess6_f32.detach().float()
        cpack = ev.contact_pack

        if (not math.isfinite(e_before)) or (not bool(torch.isfinite(g_f64).all())):
            if telemetry is not None:
                telemetry.exploded = True
            return True, None

        # Update secant pair from previous accepted step -> current gradient
        if opt.has_prev_grad and float(opt.last_step.norm().item()) > 1e-14:
            y_prev = g_f64 - opt.last_grad
            SurrogateAnchoredSecantOp.append_pair(
                opt.secant_s, opt.secant_y, opt.last_step, y_prev, pinned, max_mem=cfg.secant_mem,
            )

        g_norm = float(g_f64.norm().item())
        if g_norm < cfg.stall_grad_abs_floor:
            return True, None

        # 2. Exact FP64 local metric M_loc^{-1/2} (frozen in backward per V5)
        metric = build_local_metric_f64(
            h6_f32,
            oracle.inertia_diag,
            pinned=pinned,
            reg_rel=cfg.metric_reg_rel,
            eps=cfg.metric_eps,
            use_fused=cfg.use_fused_kernels,
        )
        g_hinv_g = float((g_f64 * torch.bmm(metric.m_inv, g_f64.unsqueeze(-1)).squeeze(-1)).sum().item())
        g_met = math.sqrt(max(g_hinv_g, 0.0))
        if opt.g_met_0 is None:
            opt.g_met_0 = max(g_met, 1e-12)

        # Pure local spectral-contrast invariant: when stiffness jumps > 1e7:1 (e.g. 1e8:1 nu=0.499),
        # global Euclidean dot products (BFGS secant & 4D global-energy Ritz) are 99.99999% dominated
        # by stiff modes and inject noise onto soft bands -> guard with local V-cycle + Tier-1 PCG.
        extreme_cond = False
        if bool(free.any()):
            h_tr_f = metric.h_trace[free].clamp_min(1e-12)
            stiff_ratio = float((h_tr_f.amax() / h_tr_f.amin().clamp_min(1e-12)).item())
            extreme_cond = stiff_ratio > float(cfg.extreme_cond_thresh)

        # 3. Build honest 2-level 6-DOF AMG bundle (reused by Tier-0 V-cycle, Secant B_0, and Tier-1!)
        t_v0 = time.perf_counter()
        sa_state = oracle.sa_cache.get_or_build(
            oracle.mesh_graph,
            oracle.rest_positions,
            h6_f32,
            oracle.inertia_diag,
            max_coarse=adaptive_max_coarse(oracle.num_nodes),
            is_cold_start=False,
        )
        sa_state.step_in_frame.fill_(iter_idx)
        amg_bundle = build_honest_amg_bundle(
            h6_f32,
            oracle.inertia_diag,
            pinned,
            sa_state,
            phys.x,
            cpack,
            contact_mult=cfg.amg_contact_mult,
        )
        if telemetry is not None:
            telemetry.amg_builds += 1
            telemetry.vcycle_tier1_ms += (time.perf_counter() - t_v0) * 1000.0

        # 4. Tier-0 neural proposal + single 6-DOF V-cycle + 0-HVP 4D Secant Micro-Subspace
        grad_ctx = torch.enable_grad() if record_trace else torch.no_grad()
        with grad_ctx:
            z_fine: torch.Tensor | None = None
            z_coarse: torch.Tensor | None = None
            omega_v: torch.Tensor | None = None
            s_c: torch.Tensor | None = None
            next_latent = opt.latent

            use_neural = self.model is not None and cfg.subspace_mode == "anchored_4d"
            if use_neural:
                assert self.model is not None
                t_g0 = time.perf_counter()
                proposal = self.model.forward(
                    g_f64,
                    metric,
                    oracle.inertia_diag,
                    sa_state.k_rest_tr,
                    oracle.mesh_graph,
                    pinned,
                    oracle.vertex_degree,
                    opt,
                    amg_bundle,
                    live_positions=phys.x,
                    hessian6=h6_f32,
                )
                z_fine = proposal.z_fine
                z_coarse = proposal.z_coarse
                next_latent = proposal.next_latent
                if self.model.use_learned_vcycle:
                    omega_v = proposal.omega_v
                    s_c = proposal.s_c
                if telemetry is not None:
                    telemetry.gnn_ms += (time.perf_counter() - t_g0) * 1000.0

            t_v1 = time.perf_counter()
            p_vcycle = apply_learned_spd_vcycle(amg_bundle, -g_f64, omega_v=omega_v, s_c=s_c)
            if telemetry is not None:
                telemetry.vcycles += 1
                telemetry.vcycle_tier1_ms += (time.perf_counter() - t_v1) * 1000.0

            t_s0 = time.perf_counter()
            secant_op = SurrogateAnchoredSecantOp(max_mem=cfg.secant_mem)
            if extreme_cond:
                secant_op.prepare_iter([], [], solver=amg_bundle.solver)
            else:
                secant_op.prepare_iter(opt.secant_s, opt.secant_y, solver=amg_bundle.solver)
            if (not use_neural) or (extreme_cond and not record_trace):
                sub_out = solve_subspace_2d_num(
                    p_vcycle, opt.last_step, g_f64, pinned, secant_op, reg_eps=cfg.subspace_reg_eps,
                )
            else:
                assert z_fine is not None and z_coarse is not None
                z_fine, z_coarse = clip_proposals_to_vcycle(
                    z_fine, z_coarse, p_vcycle, pinned, clip_mult=cfg.proposal_vcycle_clip,
                )
                w_d_eff = cfg.w_d_train if record_trace else cfg.w_d_eval
                w_c_eff = cfg.w_c_train if record_trace else cfg.w_c_eval
                sub_out = solve_subspace_4d_anchored(
                    z_fine,
                    z_coarse,
                    p_vcycle,
                    opt.last_step,
                    g_f64,
                    pinned,
                    secant_op,
                    w_d=w_d_eff,
                    w_c=w_c_eff,
                    reg_eps=cfg.subspace_reg_eps,
                    compute_critics=record_trace,
                    use_fused=cfg.use_fused_kernels,
                )
            if telemetry is not None:
                telemetry.secant_ms += (time.perf_counter() - t_s0) * 1000.0

            cap_val = oracle.step_cap_contact if (amg_bundle.contact_active or oracle.dat_enabled) else cfg.step_cap_smooth
            dx_tier0 = self._cap_step(sub_out.p_f64, cap_val).masked_fill(pin_m, 0.0)

        # 5. Tier-0 Safety Gate: DAT + Continuous 1D Quad/Cubic Line Search on Fixed-Lag Energy
        t_ls0 = time.perf_counter()
        ls_out = run_line_search_1d(
            oracle,
            phys,
            phys.x,
            dx_tier0.detach(),
            e_before,
            g_f64,
            ls_mode=cfg.ls_mode,
            fixed_lag_friction=cfg.fixed_lag_friction,
            armijo_c1=cfg.armijo_c1,
            alpha_min=cfg.alpha_min,
            max_evals=cfg.max_ls_evals,
        )
        if telemetry is not None:
            telemetry.energy_evals += ls_out.num_evals
            telemetry.physics_dat_ms += (time.perf_counter() - t_ls0) * 1000.0

        t0_rejected = ls_out.accepted is None
        if ls_out.accepted is not None:
            acc_tr = ls_out.accepted
            x_new_det = acc_tr.proj.x_dat_f64
            b_new = acc_tr.proj.body_positions
            e_after = acc_tr.e_val
            alpha_used = acc_tr.alpha
            proj_used = acc_tr.proj
            if telemetry is not None:
                telemetry.tier0_accepts += 1
                if alpha_used >= 0.99:
                    telemetry.tier0_first_try_accepts += 1
        else:
            x_new_det = phys.x.detach().clone()
            b_new = phys.body_pos
            e_after = e_before
            alpha_used = 0.0
            proj_used = ls_out.trial_alpha1.proj
            if telemetry is not None:
                telemetry.tier0_rejects += 1

        if telemetry is not None:
            clip_frac = float(proj_used.clipped_mask[free].float().sum().item()) / n_free
            prev_n = telemetry.iters_run
            telemetry.dat_clip_frac_mean = (telemetry.dat_clip_frac_mean * prev_n + clip_frac) / float(prev_n + 1)
            if proj_used.needs_refresh:
                telemetry.dat_refreshes += 1

        # 6. Stall check with strict residual-floor guard (never perturb converged 0.00e+0 frames!)
        de_t0 = max(0.0, e_before - e_after)
        if de_t0 > opt.de_ref:
            opt.de_ref = de_t0
        pg_vc = math.sqrt(max(0.0, float((-g_f64 * p_vcycle.detach()).sum().item())))
        rel_floor = cfg.stall_grad_rel_floor * max(1.0, math.sqrt(abs(e_before)))
        unconverged = (
            (pg_vc > rel_floor)
            and (g_met > cfg.stall_grad_rel_floor * opt.g_met_0)
            and (g_hinv_g > cfg.stall_grad_abs_floor * max(abs(e_before), 1.0))
        )
        is_stalled_step = (
            (not t0_rejected)
            and unconverged
            and (
                ((opt.de_ref > 1e-12) and (de_t0 < cfg.stall_prog_tol * opt.de_ref))
                or (alpha_used < float(cfg.tier1_ls_shrink_thresh))
                or extreme_cond
            )
        )
        opt.stall_count = (opt.stall_count + 1) if is_stalled_step else 0

        # 7. On-Demand Tier-1 Escalator (0 extra AMG builds; reuses amg_bundle with PCG)
        need_t1_rej = t0_rejected and unconverged
        need_t1_severe = (
            (not t0_rejected)
            and unconverged
            and (
                (alpha_used < 0.5 * float(cfg.tier1_ls_shrink_thresh))
                or extreme_cond
            )
        )
        need_t1_stall = ((opt.stall_count >= cfg.stall_patience) or need_t1_severe) and unconverged
        escalated = False

        if (need_t1_rej or need_t1_stall) and (opt.escalations_used < max_escalations):
            escalated = True
            opt.escalations_used += 1
            opt.stall_count = 0
            if telemetry is not None:
                telemetry.tier1_escalations += 1
                if need_t1_rej:
                    telemetry.armijo_rej_escalations += 1
                else:
                    telemetry.stall_escalations += 1

            t_e0 = time.perf_counter()
            p_t1, n_pcg_i, n_pcg_c = solve_tier1_pcg(
                amg_bundle,
                g_f64,
                opt.secant_s,
                opt.secant_y,
                n_cg=cfg.tier1_n_cg,
                init_step=cfg.tier1_init_step,
            )
            p_t1 = self._cap_step(p_t1, cap_val).masked_fill(pin_m, 0.0)
            if telemetry is not None:
                telemetry.pcg_iters += n_pcg_i
                telemetry.pcg_col_iters += n_pcg_c
                telemetry.vcycles += n_pcg_i + 1
                telemetry.vcycle_tier1_ms += (time.perf_counter() - t_e0) * 1000.0

            t_els0 = time.perf_counter()
            if oracle.dat_enabled and not t0_rejected:
                # Tier-0 accepted a step (updating DAT snapshot to x_new_det), but Tier-1 searches from phys.x.
                oracle.sync_feasible_state(phys, phys.x, phys.body_pos)
            ls_t1 = run_line_search_1d(
                oracle,
                phys,
                phys.x,
                p_t1,
                e_before,
                g_f64,
                ls_mode=cfg.ls_mode,
                fixed_lag_friction=cfg.fixed_lag_friction,
                armijo_c1=cfg.armijo_c1,
                alpha_min=cfg.alpha_min,
                max_evals=cfg.max_ls_evals,
            )
            if telemetry is not None:
                telemetry.energy_evals += ls_t1.num_evals
                telemetry.physics_dat_ms += (time.perf_counter() - t_els0) * 1000.0

            if ls_t1.accepted is not None and math.isfinite(ls_t1.accepted.e_val) and ls_t1.accepted.e_val < e_after:
                x_new_det = ls_t1.accepted.proj.x_dat_f64
                b_new = ls_t1.accepted.proj.body_positions
                e_after = ls_t1.accepted.e_val
                proj_used = ls_t1.accepted.proj
                de_t1 = max(0.0, e_before - e_after)
                if de_t1 > opt.de_ref:
                    opt.de_ref = de_t1
            elif oracle.dat_enabled and not t0_rejected:
                # Keeping Tier-0's accepted x_new_det -> ensure DAT snapshot matches x_new_det.
                oracle.sync_feasible_state(phys, x_new_det, b_new)

        # 8. Optional Differentiable StepTrace (ONLY when record_trace=True; 0 cost in inference)
        trace: StepTrace | None = None
        if record_trace:
            nrm_use = pick_dat_normals(proj_used, cfg.dat_normal_mode)
            allow_fb_nrm = cfg.dat_normal_mode != "avg_contact"
            x_base_det = phys.x.detach()

            x_acc_diff: torch.Tensor | None = None
            x_prop_diff: torch.Tensor | None = None
            q_rej_norm: torch.Tensor | None = None

            if (not t0_rejected) and (not escalated) and alpha_used > 0.0:
                x_prop_diff = x_base_det + float(alpha_used) * dx_tier0
                if bool(pinned.any()):
                    x_prop_diff = torch.where(pin_m, x_base_det, x_prop_diff)
                if oracle.dat_enabled and bool(proj_used.clipped_mask[free].any()):
                    x_acc_diff = apply_dat_boundary(
                        x_prop_diff,
                        x_new_det,
                        x_base_det,
                        proj_used.clipped_mask,
                        nrm_use,
                        cfg.dat_jac_mode,
                        allow_waste_fallback=allow_fb_nrm,
                    )
                else:
                    x_acc_diff = x_prop_diff + (x_new_det - x_prop_diff.detach())
            else:
                x_prop_diff = x_base_det + dx_tier0
                if t0_rejected and dx_tier0.requires_grad:
                    with torch.no_grad():
                        bp_t0 = secant_op.apply_batched(dx_tier0.detach().unsqueeze(-1)).squeeze(-1)
                        ref_s = max(1e-12, g_hinv_g)
                    q_rej_norm = (((dx_tier0 * g_f64).sum() + 0.5 * (dx_tier0 * bp_t0).sum()) / ref_s).clamp(-5.0, 10.0)

            trace = StepTrace(
                iter_idx=iter_idx,
                accepted=(not t0_rejected),
                escalated=escalated,
                alpha=alpha_used,
                e_before=e_before,
                e_after=e_after,
                g_hinv_g=g_hinv_g,
                x_acc_diff=x_acc_diff,
                x_prop_diff=x_prop_diff,
                x_dat_det=x_new_det if (not t0_rejected) else ls_out.trial_alpha1.proj.x_dat_f64,
                clipped_mask=proj_used.clipped_mask,
                win_normals_f64=nrm_use,
                q_nn_norm=sub_out.q_nn_norm,
                q_vc_norm=sub_out.q_vc_norm,
                q_rej_norm=q_rej_norm,
                m_loc_f64=metric.m_spd,
            )

        # 9. Record DAT cooperation diagnostics if requested
        if tracker is not None and oracle.dat_enabled:
            nrm_diag = pick_dat_normals(proj_used, cfg.dat_normal_mode)
            x_prop_diag = (phys.x + (alpha_used if alpha_used > 0.0 else 1.0) * dx_tier0.detach()).float()
            tracker.record(
                phys.x.float(),
                x_prop_diag,
                x_new_det.float(),
                proj_used.clipped_mask,
                nrm_diag.float(),
                proj_used.needs_refresh,
                e_before,
                e_after,
            )

        # 10. Commit state (strictly non-polluting on rejected steps!)
        actual_step = (x_new_det - phys.x).detach().double().masked_fill(pin_m, 0.0)
        step_accepted = (not t0_rejected) or (escalated and e_after < e_before)
        opt.commit_step(
            accepted=step_accepted,
            actual_step_f64=actual_step,
            grad_before_f64=g_f64,
            next_latent=next_latent,
            pinned=pinned,
            keep_latent_grad=(record_trace and cfg.bptt_window > 1),
        )
        phys.x = x_new_det.detach()
        phys.body_pos = b_new
        if telemetry is not None:
            telemetry.iters_run = iter_idx + 1

        if (not bool(torch.isfinite(phys.x).all())) or float(phys.x.abs().max().item()) > 1e3:
            if telemetry is not None:
                telemetry.exploded = True
            return True, trace

        return False, trace

    def solve_frame(
        self,
        oracle: PhysicsOracle,
        phys: PhysicsState,
        opt: OptimizerState,
        budget: SolverBudget | None = None,
        *,
        record_trace: bool = False,
        tracker: _DATTracker | None = None,
    ) -> FrameSolveResult:
        """Run one complete K-iteration frame solve (identical loop for training & evaluation)."""
        b = budget if budget is not None else SolverBudget()
        max_esc = self.cfg.max_escalations if b.max_escalations is None else int(b.max_escalations)
        dev = oracle.device

        oracle.reset_frame_caches()
        opt.on_new_frame(keep_latent=False)

        telemetry = FrameTelemetry()
        traces: list[StepTrace] | None = [] if record_trace else None

        if not record_trace:
            _sync(dev)
        t_frame0 = time.perf_counter()

        for it in range(int(b.K)):
            prev_tr = traces[-1] if (traces is not None and len(traces) > 0) else None
            should_stop, tr = self.iterate(
                oracle,
                phys,
                opt,
                iter_idx=it,
                max_escalations=max_esc,
                record_trace=record_trace,
                prev_trace=prev_tr,
                telemetry=telemetry,
                tracker=tracker,
            )
            if traces is not None and tr is not None:
                traces.append(tr)

            if b.target_eps is not None and b.e_init_ref is not None and b.e_star_ref is not None and telemetry.time_to_eps_ms is None:
                denom = max(b.e_init_ref - b.e_star_ref, 1e-6)
                e_now = oracle.evaluate_lagged_energy(phys, phys.x, x_lag=phys.x)
                if math.isfinite(e_now) and (e_now - b.e_star_ref) / denom <= b.target_eps:
                    _sync(dev)
                    telemetry.time_to_eps_ms = (time.perf_counter() - t_frame0) * 1000.0

            if should_stop:
                break
            if b.wall_budget_ms is not None and (time.perf_counter() - t_frame0) * 1000.0 >= b.wall_budget_ms:
                break

        # Populate any remaining post-step gradients (e.g. final trace or after moving-body shift)
        if traces is not None and len(traces) > 0 and not telemetry.exploded:
            ev_final: Any = None
            for idx, tr in enumerate(traces):
                if (
                    tr.accepted
                    and (not tr.escalated)
                    and tr.grad_after_f64 is None
                    and tr.x_acc_diff is not None
                    and tr.x_acc_diff.requires_grad
                ):
                    if idx == len(traces) - 1:
                        if ev_final is None:
                            ev_final = oracle.evaluate(phys, phys.x, x_lag=phys.x)
                        ev_post = ev_final
                    else:
                        assert tr.x_dat_det is not None
                        ev_post = oracle.evaluate(phys, tr.x_dat_det, x_lag=tr.x_dat_det)
                    tr.energy_after = ev_post.energy
                    tr.grad_after_f64 = ev_post.grad_f64
                    tr.hess6_after_f32 = ev_post.hess6_f32

        if not record_trace:
            _sync(dev)
        telemetry.wall_ms = (time.perf_counter() - t_frame0) * 1000.0
        return FrameSolveResult(phys=phys, opt=opt, telemetry=telemetry, traces=traces)

    def compute_frame_loss(self, result: FrameSolveResult, pinned: torch.Tensor):
        """Compute decoupled `W=1` NPCO v2 training loss from a recorded `FrameSolveResult`."""
        return compute_npco_w1_loss(result.traces or [], pinned, self.cfg)


class NPCOv2BenchSolver:
    """`BenchSolver`-compatible adapter wrapping `UnifiedSolver` + `BenchProblemOracle`."""

    def __init__(
        self,
        model: ProposalNetwork | None,
        cfg: NPCOv2Config | None = None,
        *,
        name: str = "npco_v2",
    ) -> None:
        self.cfg = cfg if cfg is not None else NPCOv2Config()
        self.solver = UnifiedSolver(model=model, cfg=self.cfg)
        self.name = name
        self.is_learned = model is not None
        self._oracle_cache: dict[str, BenchProblemOracle] = {}
        self._active_oracle: BenchProblemOracle | None = None
        self._opt_state: OptimizerState | None = None
        self.last_telemetry: FrameTelemetry | None = None

    def reset_scene(self, problem: BenchProblem) -> None:
        sid = problem.manifest.scene_id
        oracle = self._oracle_cache.get(sid)
        if oracle is None or oracle.problem is not problem:
            oracle = BenchProblemOracle(problem)
            self._oracle_cache[sid] = oracle
        self._active_oracle = oracle
        latent_dim = self.solver.model.latent_dim if self.solver.model is not None else self.cfg.latent_dim
        self._opt_state = OptimizerState.zeros(problem.num_nodes, latent_dim, problem.device)

    @torch.no_grad()
    def solve_step(
        self,
        problem: BenchProblem,
        x_curr: torch.Tensor,
        v_curr: torch.Tensor,
        body_curr: torch.Tensor | None,
        ctrl: FrameControl,
        ctx: StepContext,
        *,
        K: int = 15,
        wall_budget_ms: float | None = None,
        target_eps: float | None = None,
        e_init_ref: float | None = None,
        e_star_ref: float | None = None,
    ) -> StepOutcome:
        if self._active_oracle is None or self._active_oracle.problem is not problem:
            self.reset_scene(problem)
        assert self._active_oracle is not None and self._opt_state is not None

        tracker = _DATTracker(~problem.pinned) if problem.dat_enabled else None
        phys = self._active_oracle.make_physics_state(x_curr, v_curr, body_curr, ctrl, ctx, tracker=tracker)
        budget = SolverBudget(
            K=int(K),
            wall_budget_ms=wall_budget_ms,
            target_eps=target_eps,
            e_init_ref=e_init_ref,
            e_star_ref=e_star_ref,
        )
        res = self.solver.solve_frame(
            self._active_oracle,
            phys,
            self._opt_state,
            budget,
            record_trace=False,
            tracker=tracker,
        )
        self.last_telemetry = res.telemetry
        return StepOutcome(
            positions=res.phys.x.float(),
            body_positions=res.phys.body_pos,
            exploded=res.telemetry.exploded,
            iters_run=res.telemetry.iters_run,
            wall_ms=res.telemetry.wall_ms,
            time_to_eps_ms=res.telemetry.time_to_eps_ms,
            dat_diag=None if tracker is None else tracker.finalize(),
        )
