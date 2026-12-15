"""Canonical Unified NPCO v2 Solver (Single Train/Inference Forward Loop).

Guarantees:
  - Identical forward physics & solver path in training (``record_trace=True``) and inference
    (``record_trace=False``): unified ``cfg.w_d`` / ``cfg.w_c``, identical ``extreme_cond`` subspace
    routing, identical descent/finiteness safeguards, and oracle-declared ``StepPolicy``.
  - Zero duplicate BFGS secant injection via ``opt.pending_secant`` guard.
  - Configurable AMG bundle caching (``amg_refresh_interval``, ``amg_frame_refresh``), cached
    ``B_0 @ S`` products, optional ``CapturedCoreGraph`` replay, and ``phys.cached_energy`` reuse
    with automatic invalidation on ``body_moved``, DAT ``needs_refresh``, or oracle invalidation.
  - Zero imports from benchmark, training, or legacy ``nedo.vnext`` / ``nedo.nn`` packages.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import torch

from ..kernels.cuda_graph import CapturedCoreGraph
from ..kernels.dispatch import Secant4DFusedWorkspace
from ..network import ProposalNetwork, clip_proposals_to_vcycle
from ..numerics.coarsening import MeshGraph
from ..numerics.metric import build_local_metric_f64
from ..numerics.vcycle import (
    HonestAMGBundle,
    apply_learned_spd_vcycle,
    build_honest_amg_bundle,
    solve_tier1_pcg,
)
from .config import NPCOv2Config, SolverBudget, StepPolicy
from .history_subspace import try_history_subspace_step
from .oracle import CoupledSystemOracle, PhysicsOracle, adaptive_max_coarse
from .safety import (
    LossBreakdown,
    apply_dat_boundary,
    compute_npco_w1_loss,
    pick_dat_normals,
    run_line_search_1d,
)
from .state import FrameTelemetry, OptimizerState, OracleEval, PhysicsState, StepTrace
from .subspace import (
    SubspaceSolveOutput,
    SurrogateAnchoredSecantOp,
    solve_subspace_2d_num,
    solve_subspace_4d_anchored,
)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@runtime_checkable
class DATTrackerProtocol(Protocol):
    """Minimal diagnostic tracker protocol for optional DAT cooperation logging."""

    def record(
        self,
        x_base: torch.Tensor,
        x_prop: torch.Tensor,
        x_dat: torch.Tensor,
        clipped_mask: torch.Tensor,
        normals: torch.Tensor,
        needs_refresh: bool,
        e_before: float,
        e_after: float,
    ) -> None: ...


@dataclass
class FrameSolveResult:
    """Result returned by ``UnifiedSolver.solve_frame``."""

    phys: PhysicsState
    opt: OptimizerState
    telemetry: FrameTelemetry
    traces: list[StepTrace] | None = None


class DirectUpdate(Protocol):
    """An optimizer given only fine adjacency, gradients and its own displacement history."""

    initial_scale: float

    def __call__(
        self,
        grad: torch.Tensor,
        last_grad: torch.Tensor,
        last_step: torch.Tensor,
        log_scale: torch.Tensor,
        pinned: torch.Tensor,
        graph: MeshGraph,
        iteration: int,
        /,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...


@dataclass
class _HybridProposal:
    subspace: SubspaceSolveOutput
    next_latent: torch.Tensor
    amg: HonestAMGBundle
    vcycle: torch.Tensor
    secant: SurrogateAnchoredSecantOp
    metric: torch.Tensor
    g_hinv_g: float
    g_met: float
    extreme_cond: bool


class UnifiedSolver:
    """A common physics and acceptance loop for hybrid or direct learned updates.

    With ``direct_model``, only the fine graph, gradients, last accepted displacement
    and log scale enter the model. StepPolicy still controls caps, line search and
    projection. No multigrid, subspace, or Tier-1 direction is computed.
    """

    def __init__(
        self,
        model: ProposalNetwork | None,
        cfg: NPCOv2Config | None = None,
        *,
        direct_model: DirectUpdate | None = None,
        reuse_direct_energy: bool = False,
    ) -> None:
        if direct_model is not None and model is not None:
            raise ValueError("Choose either a direct update or a hybrid proposal network")
        self.direct_model = direct_model
        self.reuse_direct_energy = reuse_direct_energy
        self._fine_graph: MeshGraph | None = None
        self.model = model
        self.cfg = cfg if cfg is not None else NPCOv2Config()
        self._cached_oracle_id: int | None = None
        self._cached_n_nodes: int = 0
        self._cached_bundle: HonestAMGBundle | None = None
        self._cached_sa_state: Any | None = None
        self._secant_b0s: list[torch.Tensor] = []
        self._core_graph: CapturedCoreGraph | None = None
        self._core_graph_model_ver: tuple[int, ...] | None = None
        self._core_graph_failed: bool = False
        self._sec4_ws: Secant4DFusedWorkspace | None = None
        self._free_idx_cache: tuple[int, torch.Tensor, int] | None = None
        self._frame_counts: dict[int, int] = {}

    def invalidate_caches(self) -> None:
        """Drop cached AMG bundle, cached ``B_0 @ S`` products, and captured CUDA core graph."""
        self._cached_bundle = None
        self._cached_sa_state = None
        self._core_graph = None
        self._core_graph_model_ver = None
        self._secant_b0s.clear()

    def _model_param_version(self) -> tuple[int, ...] | None:
        if isinstance(self.model, torch.nn.Module):
            return tuple(p._version for p in self.model.parameters())
        return None

    def _free_meta(self, pinned: torch.Tensor) -> tuple[torch.Tensor, int]:
        pid = id(pinned)
        if (
            self._free_idx_cache is not None
            and self._free_idx_cache[0] == pid
            and self._free_idx_cache[1].device == pinned.device
        ):
            return self._free_idx_cache[1], self._free_idx_cache[2]
        free_idx = torch.nonzero(~pinned, as_tuple=False).squeeze(-1)
        n_free = max(1, int(free_idx.numel()))
        self._free_idx_cache = (pid, free_idx, n_free)
        return free_idx, n_free

    @staticmethod
    def _cap_step(dx: torch.Tensor, max_norm: float) -> torch.Tensor:
        """Differentiable infinity-norm step cap preventing catastrophic overshoot (no host sync)."""
        peak = dx.detach().norm(dim=-1).amax()
        scale = torch.where(
            (peak > max_norm) & (peak > 1e-18),
            max_norm / peak.clamp_min(1e-18),
            peak.new_ones(()),
        )
        return dx * scale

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
        tracker: DATTrackerProtocol | None = None,
        _within_frame: bool = False,
    ) -> tuple[bool, StepTrace | None]:
        """Execute one unified NPCO v2 iteration (Tier-0 + optional on-demand Tier-1).

        Returns ``(should_stop, optional_step_trace)``.
        When ``record_trace=False``, runs under ``torch.no_grad()`` with zero autograd graph or trace overhead.
        """
        cfg = self.cfg
        dev = oracle.device
        pinned = oracle.pinned
        pin_m = pinned[:, None]
        free = ~pinned
        free_idx, n_free = self._free_meta(pinned)

        policy: StepPolicy = getattr(oracle, "step_policy", None) or StepPolicy()
        allow_tier1 = self.direct_model is None and policy.enable_tier1 and max_escalations > 0

        # Invalidate solver-side caches on oracle/topology change
        oid = id(oracle)
        if self._cached_oracle_id != oid or self._cached_n_nodes != oracle.num_nodes:
            self.invalidate_caches()
            self._cached_oracle_id = oid
            self._cached_n_nodes = oracle.num_nodes
            self._core_graph_failed = False
            self._sec4_ws = (
                Secant4DFusedWorkspace.alloc(oracle.num_nodes, dev)
                if (self.direct_model is None and cfg.use_fused_kernels and dev.type == "cuda")
                else None
            )

        # Truncated BPTT boundary (W=1 by default)
        if record_trace and iter_idx > 0 and (iter_idx % max(1, cfg.bptt_window) == 0):
            opt.detach_graph()

        # 0. Decoupled kinematic body advance before cloth evaluation & line search (moving_body scenes)
        body_moved = oracle.advance_moving_bodies(phys)
        if body_moved:
            self.invalidate_caches()
            phys.cached_eval = None
            phys.cached_energy = None

        # Decide whether AMG bundle will be rebuilt on this iteration
        oracle_dirty = bool(getattr(oracle, "amg_dirty", False))
        if oracle_dirty:
            self.invalidate_caches()

        frame_idx = self._frame_counts.get(oid, 0)
        amg_interval = max(1, int(cfg.amg_refresh_interval))
        frame_period = max(1, int(cfg.amg_frame_refresh)) if oracle.num_nodes >= 512 else 1
        need_amg = self.direct_model is None and (
            self._cached_bundle is None
            or self._cached_sa_state is None
            or body_moved
            or oracle_dirty
            or (iter_idx == 0 and (frame_idx % frame_period == 0))
            or (iter_idx > 0 and (iter_idx % amg_interval == 0))
        )

        # Anchor fixed-lag friction at current iteration state
        phys.x_lag = phys.x.detach().clone()

        # 1. Physics evaluation at current state (reuse cached_eval or cached_energy if valid)
        t_p0 = time.perf_counter()
        if phys.cached_eval is not None:
            ev = phys.cached_eval
            phys.cached_eval = None
            phys.cached_energy = None
        else:
            need_energy_eval = bool(record_trace or policy.use_line_search or allow_tier1)
            had_cached_energy = phys.cached_energy is not None
            used_direct_fast = False
            eval_direct = (
                getattr(oracle, "evaluate_direct_step", None)
                if (self.direct_model is not None and not record_trace)
                else None
            )
            if callable(eval_direct):
                # On plain CoupledSystemOracle, step-start and accepted trial energies
                # call the same lag-independent function of (x, inertial, x_prev).
                # Only solve_frame owns these states between consecutive iterations.
                reuse = (
                    self.reuse_direct_energy and _within_frame and need_energy_eval
                    and phys.cached_energy is not None and not body_moved and not oracle_dirty
                    and type(oracle) is CoupledSystemOracle and oracle._can_use_direct_fast_eval()
                    and callable(getattr(oracle.system, "energy_f64", None))
                )
                ev = eval_direct(
                    phys,
                    phys.x,
                    x_lag=phys.x_lag,
                    need_energy=need_energy_eval and not reuse,
                )
                if reuse:
                    assert phys.cached_energy is not None
                    ev.energy = phys.cached_energy
                    phys.cached_energy = None
                    if telemetry is not None:
                        telemetry.direct_energy_reuses += 1
                used_direct_fast = bool(getattr(ev, "direct_fast_path", False))
            else:
                eval_step = getattr(oracle, "evaluate_step", None)
                if callable(eval_step):
                    ev = eval_step(
                        phys,
                        phys.x,
                        x_lag=phys.x_lag,
                        need_energy=need_energy_eval,
                        need_contact_pack=need_amg,
                    )
                else:
                    ev = oracle.evaluate(phys, phys.x, x_lag=phys.x_lag)
            consumed_cached_energy = had_cached_energy and (phys.cached_energy is None)
            phys.cached_energy = None
            if telemetry is not None:
                telemetry.grad_evals += 1
                if used_direct_fast:
                    telemetry.direct_fast_evals += 1
                else:
                    telemetry.full_evals += 1
                if need_energy_eval and not consumed_cached_energy:
                    telemetry.energy_evals += 1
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

        if (not math.isfinite(e_before)) or (not bool(torch.isfinite(g_f64).all())):
            if telemetry is not None:
                telemetry.exploded = True
            return True, None

        # Update secant pair ONLY once per accepted step (pending_secant eliminates duplicate pairs after rejects!)
        if opt.pending_secant and self.direct_model is None:
            opt.pending_secant = False
            if opt.has_prev_grad and (not body_moved) and float(opt.last_step.norm().item()) > 1e-14:
                prev_len = len(opt.secant_s)
                y_prev = g_f64 - opt.last_grad
                appended = SurrogateAnchoredSecantOp.append_pair(
                    opt.secant_s,
                    opt.secant_y,
                    opt.last_step,
                    y_prev,
                    pinned,
                    max_mem=cfg.secant_mem,
                )
                if appended and (not need_amg) and self._cached_bundle is not None:
                    if len(self._secant_b0s) == prev_len:
                        b0s = self._cached_bundle.solver.spmv_batched(opt.secant_s[-1].unsqueeze(-1)).squeeze(-1)
                        self._secant_b0s.append(b0s)
                        while len(self._secant_b0s) > len(opt.secant_s):
                            self._secant_b0s.pop(0)
                    else:
                        self._secant_b0s.clear()

        g_norm = float(g_f64.norm().item())
        body_pending = (
            phys.body_pos is not None
            and phys.body_target is not None
            and float((phys.body_target.detach() - phys.body_pos.detach()).abs().max().item()) > 1e-9
        )
        if g_norm < cfg.stall_grad_abs_floor:
            if not body_pending:
                return True, None
            # Equilibrium cloth with an unreached moving-body boundary: still execute feasible
            # projection so JointBody / moving-body targets advance safely before checking convergence.
            t_bp0 = time.perf_counter()
            x_prop_zero = phys.x.detach()
            proj_bp = oracle.project_feasible(phys, phys.x, x_prop_zero, advance_body=True)
            if telemetry is not None:
                telemetry.physics_dat_ms += (time.perf_counter() - t_bp0) * 1000.0
                clip_frac = float(proj_bp.clipped_mask[free].float().sum().item()) / n_free
                prev_n = telemetry.iters_run
                telemetry.dat_clip_frac_mean = (telemetry.dat_clip_frac_mean * prev_n + clip_frac) / float(prev_n + 1)
                if proj_bp.needs_refresh:
                    telemetry.dat_refreshes += 1
                telemetry.tier0_accepts += 1
                telemetry.tier0_first_try_accepts += 1
                telemetry.iters_run = iter_idx + 1
            x_new_bp = proj_bp.x_dat_f64.detach()
            b_new_bp = proj_bp.body_positions
            actual_step_bp = (x_new_bp - phys.x).detach().double().masked_fill(pin_m, 0.0)
            if tracker is not None and oracle.dat_enabled:
                nrm_bp = pick_dat_normals(proj_bp, cfg.dat_normal_mode)
                tracker.record(
                    phys.x.float(),
                    x_prop_zero.float(),
                    x_new_bp.float(),
                    proj_bp.clipped_mask,
                    nrm_bp.float(),
                    proj_bp.needs_refresh,
                    e_before,
                    e_before,
                )
            opt.commit_step(
                accepted=True,
                actual_step_f64=actual_step_bp,
                grad_before_f64=g_f64,
                next_latent=opt.latent,
                pinned=pinned,
                keep_latent_grad=(record_trace and cfg.bptt_window > 1),
            )
            if self.direct_model is not None:
                opt.pending_secant = False
            phys.x = x_new_bp
            phys.body_pos = b_new_bp
            phys.cached_energy = None
            if proj_bp.needs_refresh or (
                b_new_bp is not None
                and phys.body_target is not None
                and float((b_new_bp.detach() - phys.body_target.detach()).abs().max().item()) > 1e-9
            ):
                self._cached_bundle = None
                self._core_graph = None
                self._secant_b0s.clear()
            if (not bool(torch.isfinite(phys.x).all())) or float(phys.x.abs().max().item()) > 1e3:
                if telemetry is not None:
                    telemetry.exploded = True
                return True, None
            return False, None

        hybrid = None
        next_scale = None
        if self.direct_model is None:
            amg_bundle = self._get_or_build_amg_bundle(
                oracle, phys, ev, iter_idx=iter_idx, need_amg=need_amg, telemetry=telemetry
            )
            if (
                cfg.use_history_subspace
                and (not record_trace)
                and iter_idx == 0
                and policy.use_line_search
                and (not body_pending)
                and (not (oracle.dat_enabled and oracle.moving_body))
                and len(opt.frame_dx_history) > 0
            ):
                cap_val_hist: float | None = None
                if not policy.disable_global_cap:
                    if policy.global_cap_override is not None:
                        cap_val_hist = float(policy.global_cap_override)
                    else:
                        cap_val_hist = (
                            oracle.step_cap_contact
                            if (amg_bundle.contact_active or oracle.dat_enabled)
                            else cfg.step_cap_smooth
                        )
                t_h0 = time.perf_counter()
                hist_res = try_history_subspace_step(
                    oracle,
                    phys,
                    amg_bundle,
                    opt.frame_dx_history,
                    e_before,
                    g_f64,
                    mode=cfg.history_subspace_mode,
                    max_rank=cfg.history_subspace_max_rank,
                    use_exact_hvp=cfg.use_exact_subspace_hvp,
                    armijo_c1=cfg.armijo_c1,
                    cap_val=cap_val_hist,
                    per_vertex_cap=policy.per_vertex_cap,
                )
                if telemetry is not None:
                    telemetry.secant_ms += (time.perf_counter() - t_h0) * 1000.0
                    telemetry.history_subspace_attempts += 1
                    telemetry.energy_evals += hist_res.energy_evals
                    telemetry.exact_hvps += hist_res.exact_hvps
                if hist_res.accepted:
                    x_hist = hist_res.x_new_f64.detach()
                    b_hist = hist_res.body_pos
                    actual_hist = (x_hist - phys.x).detach().double().masked_fill(pin_m, 0.0)
                    if telemetry is not None:
                        telemetry.history_subspace_accepts += 1
                        telemetry.tier0_accepts += 1
                        telemetry.tier0_first_try_accepts += 1
                        telemetry.iters_run = iter_idx + 1
                        if hist_res.proj is not None:
                            clip_frac_h = float(hist_res.proj.clipped_mask[free].float().sum().item()) / n_free
                            telemetry.dat_clip_frac_mean = clip_frac_h
                            if hist_res.proj.needs_refresh:
                                telemetry.dat_refreshes += 1
                    if tracker is not None and oracle.dat_enabled and hist_res.proj is not None:
                        nrm_h = pick_dat_normals(hist_res.proj, cfg.dat_normal_mode)
                        tracker.record(
                            phys.x.float(),
                            x_hist.float(),
                            x_hist.float(),
                            hist_res.proj.clipped_mask,
                            nrm_h.float(),
                            hist_res.proj.needs_refresh,
                            e_before,
                            hist_res.e_after,
                        )
                    if hist_res.proj is not None and hist_res.proj.needs_refresh:
                        self.invalidate_caches()
                    opt.commit_step(
                        accepted=True,
                        actual_step_f64=actual_hist,
                        grad_before_f64=g_f64,
                        next_latent=opt.latent,
                        pinned=pinned,
                        keep_latent_grad=False,
                    )
                    phys.x = x_hist
                    phys.body_pos = b_hist
                    phys.cached_energy = (
                        hist_res.e_after
                        if (
                            math.isfinite(hist_res.e_after)
                            and (hist_res.proj is None or not hist_res.proj.needs_refresh)
                        )
                        else None
                    )
                    if (not bool(torch.isfinite(phys.x).all())) or float(phys.x.abs().max().item()) > 1e3:
                        if telemetry is not None:
                            telemetry.exploded = True
                        return True, None
                    return False, None

            hybrid = self._hybrid_proposal(
                oracle, phys, opt, ev, g_f64, free_idx, amg_bundle,
                iter_idx=iter_idx, record_trace=record_trace, allow_tier1=allow_tier1, telemetry=telemetry,
            )
            dx_raw = hybrid.subspace.p_f64
            next_latent = hybrid.next_latent
            contact_active = hybrid.amg.contact_active
        else:
            # Never pass the stiffness-aware hierarchy or a classical direction to a direct model.
            mesh = getattr(oracle, "direct_graph", None)
            if mesh is None:
                mesh = oracle.mesh_graph
            fine = self._fine_graph
            if fine is None or fine.neighbors is not mesh.neighbors or fine.row_ptr is not mesh.row_ptr:
                fine = self._fine_graph = MeshGraph(mesh.neighbors, mesh.row_ptr)
            scale = opt.log_scale
            if scale is None:
                scale = opt.latent.new_full((1, 3), math.log(self.direct_model.initial_scale))
            t_g0 = time.perf_counter()
            with torch.set_grad_enabled(record_trace):
                dx, next_scale = self.direct_model(
                    g_f64.float(), opt.last_grad.float(), opt.last_step.float(), scale, pinned, fine, iter_idx,
                )
                dx_raw = dx.double()
            if telemetry is not None:
                telemetry.gnn_ms += (time.perf_counter() - t_g0) * 1000.0
            if dx.shape != g_f64.shape or next_scale.shape != scale.shape:
                raise ValueError("Direct optimizer returned an invalid displacement or log scale shape")
            if not bool(torch.isfinite(dx).all() & torch.isfinite(next_scale).all()):
                if telemetry is not None:
                    telemetry.exploded = True
                return True, None
            next_latent = opt.latent
            contact_active = ev.contact_pack is not None

        with torch.set_grad_enabled(record_trace):
            # Apply oracle-declared StepPolicy scaling and caps identically in train & eval
            if policy.step_scale != 1.0:
                dx_raw = dx_raw * float(policy.step_scale)
            if policy.per_vertex_cap is not None and policy.per_vertex_cap > 0.0:
                dn = dx_raw.detach().norm(dim=-1, keepdim=True).clamp_min(1e-18)
                v_scale = (float(policy.per_vertex_cap) / dn).clamp_max(1.0)
                dx_raw = dx_raw * v_scale
            cap_val: float | None = None
            if not policy.disable_global_cap:
                if policy.global_cap_override is not None:
                    cap_val = float(policy.global_cap_override)
                else:
                    cap_val = (
                        oracle.step_cap_contact
                        if (contact_active or oracle.dat_enabled)
                        else cfg.step_cap_smooth
                    )
                dx_raw = self._cap_step(dx_raw, cap_val)
                if telemetry is not None:
                    telemetry.global_cap_applied += 1
            dx_tier0 = dx_raw.masked_fill(pin_m, 0.0)

        # 4. Tier-0 Safety Gate: 1D Line Search OR Direct Feasible Projection (JointBody damped stepping)
        ls_mode_eff = policy.ls_mode_override if policy.ls_mode_override is not None else cfg.ls_mode
        t_ls0 = time.perf_counter()
        ls_out = None
        if policy.use_line_search:
            if telemetry is not None:
                telemetry.line_search_calls += 1
            ls_out = run_line_search_1d(
                oracle,
                phys,
                phys.x,
                dx_tier0.detach(),
                e_before,
                g_f64,
                ls_mode=ls_mode_eff,
                fixed_lag_friction=cfg.fixed_lag_friction,
                armijo_c1=cfg.armijo_c1,
                alpha_min=cfg.alpha_min,
                max_evals=cfg.max_ls_evals,
                energy_tol_rel=policy.energy_tol_rel,
            )
            if telemetry is not None:
                telemetry.energy_evals += ls_out.num_evals
                telemetry.physics_dat_ms += (time.perf_counter() - t_ls0) * 1000.0
            e_before_ls = ls_out.e_before_eff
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
                e_after = e_before_ls
                alpha_used = 0.0
                proj_used = ls_out.trial_alpha1.proj
                if telemetry is not None:
                    telemetry.tier0_rejects += 1
        else:
            x_prop_det = phys.x + dx_tier0.detach()
            if bool(pinned.any()):
                x_prop_det = torch.where(pin_m, phys.x, x_prop_det)
            proj_used = oracle.project_feasible(phys, phys.x, x_prop_det, advance_body=True)
            if telemetry is not None:
                telemetry.physics_dat_ms += (time.perf_counter() - t_ls0) * 1000.0
            x_new_det = proj_used.x_dat_f64
            b_new = proj_used.body_positions
            e_before_ls = e_before
            t0_rejected = False
            alpha_used = 1.0
            if record_trace or allow_tier1:
                e_after = oracle.evaluate_lagged_energy(phys, x_new_det, x_lag=phys.x_lag)
                if telemetry is not None:
                    telemetry.energy_evals += 1
            else:
                e_after = e_before
            if telemetry is not None:
                telemetry.tier0_accepts += 1
                telemetry.tier0_first_try_accepts += 1

        if telemetry is not None:
            clip_frac = float(proj_used.clipped_mask[free].float().sum().item()) / n_free
            prev_n = telemetry.iters_run
            telemetry.dat_clip_frac_mean = (telemetry.dat_clip_frac_mean * prev_n + clip_frac) / float(prev_n + 1)
            if proj_used.needs_refresh:
                telemetry.dat_refreshes += 1

        # 5. Stall check & On-Demand Tier-1 Escalator (0 extra AMG builds; reuses amg_bundle with PCG)
        escalated = False
        if allow_tier1:
            assert hybrid is not None
            p_vcycle, amg_bundle = hybrid.vcycle, hybrid.amg
            g_hinv_g, g_met, extreme_cond = hybrid.g_hinv_g, hybrid.g_met, hybrid.extreme_cond
            de_t0 = max(0.0, e_before_ls - e_after)
            if de_t0 > opt.de_ref:
                opt.de_ref = de_t0
            pg_vc = math.sqrt(max(0.0, float((-g_f64 * p_vcycle.detach()).sum().item())))
            rel_floor = cfg.stall_grad_rel_floor * max(1.0, math.sqrt(abs(e_before_ls)))
            g_met_0 = opt.g_met_0 if opt.g_met_0 is not None else max(g_met, 1e-12)
            unconverged = (
                (pg_vc > rel_floor)
                and (g_met > cfg.stall_grad_rel_floor * g_met_0)
                and (g_hinv_g > cfg.stall_grad_abs_floor * max(abs(e_before_ls), 1.0))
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
                if policy.per_vertex_cap is not None and policy.per_vertex_cap > 0.0:
                    dn1 = p_t1.detach().norm(dim=-1, keepdim=True).clamp_min(1e-18)
                    p_t1 = p_t1 * (float(policy.per_vertex_cap) / dn1).clamp_max(1.0)
                if cap_val is not None:
                    p_t1 = self._cap_step(p_t1, cap_val)
                    if telemetry is not None:
                        telemetry.global_cap_applied += 1
                p_t1 = p_t1.masked_fill(pin_m, 0.0)
                if telemetry is not None:
                    telemetry.pcg_iters += n_pcg_i
                    telemetry.pcg_col_iters += n_pcg_c
                    telemetry.vcycles += n_pcg_i + 1
                    telemetry.vcycle_tier1_ms += (time.perf_counter() - t_e0) * 1000.0

                t_els0 = time.perf_counter()
                if oracle.dat_enabled and not t0_rejected:
                    # Tier-0 accepted a step (potentially updating DAT snapshot), but Tier-1 searches from phys.x.
                    oracle.sync_feasible_state(phys, phys.x, phys.body_pos)
                if telemetry is not None:
                    telemetry.line_search_calls += 1
                ls_t1 = run_line_search_1d(
                    oracle,
                    phys,
                    phys.x,
                    p_t1,
                    e_before,
                    g_f64,
                    ls_mode=ls_mode_eff,
                    fixed_lag_friction=cfg.fixed_lag_friction,
                    armijo_c1=cfg.armijo_c1,
                    alpha_min=cfg.alpha_min,
                    max_evals=cfg.max_ls_evals,
                    energy_tol_rel=policy.energy_tol_rel,
                )
                if telemetry is not None:
                    telemetry.energy_evals += ls_t1.num_evals
                    telemetry.physics_dat_ms += (time.perf_counter() - t_els0) * 1000.0

                if ls_t1.accepted is not None and math.isfinite(ls_t1.accepted.e_val) and ls_t1.accepted.e_val < e_after:
                    x_new_det = ls_t1.accepted.proj.x_dat_f64
                    b_new = ls_t1.accepted.proj.body_positions
                    e_after = ls_t1.accepted.e_val
                    alpha_used = ls_t1.accepted.alpha
                    proj_used = ls_t1.accepted.proj
                    de_t1 = max(0.0, ls_t1.e_before_eff - e_after)
                    if de_t1 > opt.de_ref:
                        opt.de_ref = de_t1
                elif oracle.dat_enabled and not t0_rejected:
                    # Keeping Tier-0's accepted x_new_det -> ensure DAT snapshot matches x_new_det.
                    oracle.sync_feasible_state(phys, x_new_det, b_new)

        # 6. Optional Differentiable StepTrace (ONLY when record_trace=True; 0 cost in inference)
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
                    if hybrid is None:
                        # A rejected direct proposal can still learn a descent direction.
                        ref = (dx_tier0.detach().norm() * g_norm).clamp_min(1e-12)
                        q_rej_norm = (dx_tier0 * g_f64).sum() / ref
                    else:
                        with torch.no_grad():
                            bp_t0 = hybrid.secant.apply_batched(dx_tier0.detach().unsqueeze(-1)).squeeze(-1)
                            ref_s = max(1e-12, hybrid.g_hinv_g)
                        q_rej_norm = (((dx_tier0 * g_f64).sum() + 0.5 * (dx_tier0 * bp_t0).sum()) / ref_s).clamp(-5.0, 10.0)

            x_dat_trace = (
                x_new_det
                if (not t0_rejected) or ls_out is None
                else ls_out.trial_alpha1.proj.x_dat_f64
            )
            trace = StepTrace(
                iter_idx=iter_idx,
                accepted=(not t0_rejected),
                escalated=escalated,
                alpha=alpha_used,
                e_before=e_before_ls,
                e_after=e_after,
                g_hinv_g=hybrid.g_hinv_g if hybrid is not None else 0.0,
                x_acc_diff=x_acc_diff,
                x_prop_diff=x_prop_diff,
                x_dat_det=x_dat_trace,
                clipped_mask=proj_used.clipped_mask,
                win_normals_f64=nrm_use,
                q_nn_norm=hybrid.subspace.q_nn_norm if hybrid is not None else None,
                q_vc_norm=hybrid.subspace.q_vc_norm if hybrid is not None else None,
                q_rej_norm=q_rej_norm,
                m_loc_f64=hybrid.metric if hybrid is not None else None,
            )

        # 7. Record DAT cooperation diagnostics if requested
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
                e_before_ls,
                e_after,
            )

        # 8. Invalidate cached AMG / CUDA graph on DAT refresh
        if proj_used.needs_refresh:
            self.invalidate_caches()

        # 9. Commit state (strictly non-polluting on rejected steps; always clones latent!)
        actual_step = (x_new_det - phys.x).detach().double().masked_fill(pin_m, 0.0)
        step_accepted = (not t0_rejected) or (escalated and e_after < e_before_ls)
        opt.commit_step(
            accepted=step_accepted,
            actual_step_f64=actual_step,
            grad_before_f64=g_f64,
            next_latent=next_latent,
            pinned=pinned,
            keep_latent_grad=(record_trace and cfg.bptt_window > 1),
        )
        if next_scale is not None:
            opt.pending_secant = False
            if step_accepted:
                opt.log_scale = next_scale.detach().clone()
        phys.x = x_new_det.detach()
        phys.body_pos = b_new
        if (
            step_accepted
            and policy.use_line_search
            and math.isfinite(e_after)
            and ((not proj_used.needs_refresh) or alpha_used >= 1.0 - 1e-9)
        ):
            phys.cached_energy = e_after
        else:
            phys.cached_energy = None

        if telemetry is not None:
            telemetry.iters_run = iter_idx + 1

        if (not bool(torch.isfinite(phys.x).all())) or float(phys.x.abs().max().item()) > 1e3:
            if telemetry is not None:
                telemetry.exploded = True
            return True, trace

        return False, trace

    def _get_or_build_amg_bundle(
        self,
        oracle: PhysicsOracle,
        phys: PhysicsState,
        ev: OracleEval,
        *,
        iter_idx: int,
        need_amg: bool,
        telemetry: FrameTelemetry | None,
    ) -> HonestAMGBundle:
        cfg, pinned = self.cfg, oracle.pinned
        h6_f32 = ev.hess6_f32.detach().float()
        cpack = ev.contact_pack
        t_v0 = time.perf_counter()
        if need_amg:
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
            self._cached_sa_state = sa_state
            self._cached_bundle = amg_bundle
            self._core_graph = None
            self._secant_b0s.clear()
            clr_fn = getattr(oracle, "clear_amg_dirty", None)
            if callable(clr_fn):
                clr_fn()
            if telemetry is not None:
                telemetry.amg_builds += 1
                telemetry.vcycle_tier1_ms += (time.perf_counter() - t_v0) * 1000.0
        else:
            assert self._cached_bundle is not None and self._cached_sa_state is not None
            amg_bundle = self._cached_bundle
            self._cached_sa_state.step_in_frame.fill_(iter_idx)
        return amg_bundle

    def _hybrid_proposal(
        self,
        oracle: PhysicsOracle,
        phys: PhysicsState,
        opt: OptimizerState,
        ev: OracleEval,
        g_f64: torch.Tensor,
        free_idx: torch.Tensor,
        amg_bundle: HonestAMGBundle,
        *,
        iter_idx: int,
        record_trace: bool,
        allow_tier1: bool,
        telemetry: FrameTelemetry | None,
    ) -> _HybridProposal:
        """Compute the original NPCO proposal before common caps, projection and acceptance."""
        cfg, dev, pinned = self.cfg, oracle.device, oracle.pinned
        pin_m = pinned[:, None]
        sa_state = self._cached_sa_state
        assert sa_state is not None
        amg_interval = max(1, int(cfg.amg_refresh_interval))
        h6_f32 = ev.hess6_f32.detach().float()

        # 3. Tier-0 local metric + neural proposal + single 6-DOF V-cycle + 0-HVP Secant Micro-Subspace
        use_neural = self.model is not None and cfg.subspace_mode == "anchored_4d"
        want_core_graph = (
            cfg.use_core_cuda_graph
            and (not cfg.use_exact_subspace_hvp)
            and (not record_trace)
            and cfg.use_fused_kernels
            and (dev.type == "cuda")
            and (amg_interval > 1)
            and use_neural
            and (self.model is not None)
            and (not self._core_graph_failed)
        )

        used_graph = False
        p_b0_graph: torch.Tensor | None = None
        v_det_graph: torch.Tensor | None = None
        b0v_graph: torch.Tensor | None = None

        if want_core_graph:
            assert self.model is not None
            if self._core_graph is not None and iter_idx == 0:
                cur_ver = self._model_param_version()
                if cur_ver != self._core_graph_model_ver:
                    self._core_graph = None
                    self._core_graph_model_ver = None
            if self._core_graph is None:
                try:
                    self._core_graph = CapturedCoreGraph(
                        model=self.model,
                        cfg=cfg,
                        amg_bundle=amg_bundle,
                        mesh_graph=oracle.mesh_graph,
                        pinned=pinned,
                        vertex_degree=oracle.vertex_degree,
                        k_rest_tr=sa_state.k_rest_tr,
                        w_d=float(cfg.w_d),
                        w_c=float(cfg.w_c),
                        clip_fn=clip_proposals_to_vcycle,
                        device=dev,
                        free_idx=free_idx,
                    )
                    self._core_graph_model_ver = self._model_param_version()
                except RuntimeError:
                    self._core_graph = None
                    self._core_graph_model_ver = None
                    self._core_graph_failed = True
            if self._core_graph is not None:
                t_g0 = time.perf_counter()
                p_b0_graph, p_vcycle, v_det_graph, b0v_graph, next_latent = self._core_graph.run(
                    g_f64,
                    h6_f32,
                    oracle.inertia_diag,
                    opt.last_grad,
                    opt.last_step,
                    opt.latent,
                )
                metric = self._core_graph.metric_ws.as_metric()
                used_graph = True
                if telemetry is not None:
                    telemetry.gnn_ms += (time.perf_counter() - t_g0) * 1000.0
                    telemetry.vcycles += 1

        grad_ctx = torch.enable_grad() if record_trace else torch.no_grad()
        with grad_ctx:
            if not used_graph:
                # Exact FP64 local metric M_loc^{-1/2} (frozen in backward)
                metric = build_local_metric_f64(
                    h6_f32,
                    oracle.inertia_diag,
                    pinned=pinned,
                    reg_rel=cfg.metric_reg_rel,
                    eps=cfg.metric_eps,
                    use_fused=cfg.use_fused_kernels,
                )

                z_fine: torch.Tensor | None = None
                z_coarse: torch.Tensor | None = None
                omega_v: torch.Tensor | None = None
                s_c: torch.Tensor | None = None
                next_latent = opt.latent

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
                        free_idx=free_idx,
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

            # Compute local metric norm & spectral-contrast guard (pure local invariants, train == eval)
            if record_trace or allow_tier1:
                g_hinv_g = float((g_f64 * torch.bmm(metric.m_inv, g_f64.unsqueeze(-1)).squeeze(-1)).sum().item())
                g_met = math.sqrt(max(g_hinv_g, 0.0))
                if opt.g_met_0 is None:
                    opt.g_met_0 = max(g_met, 1e-12)
            else:
                g_hinv_g = 0.0
                g_met = 0.0

            extreme_cond = False
            if int(free_idx.numel()) > 0:
                h_tr_f = metric.h_trace.index_select(0, free_idx).clamp_min(1e-12)
                stiff_ratio = float((h_tr_f.amax() / h_tr_f.amin().clamp_min(1e-12)).item())
                extreme_cond = stiff_ratio > float(cfg.extreme_cond_thresh)

            # 0-HVP Subspace solve: ALWAYS identical routing in train & eval!
            # Under extreme_cond, noisy BFGS pairs are disabled (prepare_iter([], [])) while
            # clip_proposals_to_vcycle + unified (w_d, w_c) keep neural proposals bounded.
            t_s0 = time.perf_counter()
            secant_op = SurrogateAnchoredSecantOp(max_mem=cfg.secant_mem)
            if used_graph:
                assert p_b0_graph is not None and v_det_graph is not None and b0v_graph is not None
                if extreme_cond or len(opt.secant_s) == 0:
                    secant_op.prepare_iter([], [], solver=amg_bundle.solver)
                    sub_out = SubspaceSolveOutput(
                        p_f64=p_b0_graph,
                        coeffs=[],
                        q_nn_norm=None,
                        q_vc_norm=None,
                    )
                else:
                    b0s_use = self._secant_b0s if len(self._secant_b0s) == len(opt.secant_s) else None
                    secant_op.prepare_iter(
                        opt.secant_s,
                        opt.secant_y,
                        solver=amg_bundle.solver,
                        b0s_list=b0s_use,
                    )
                    sub_out = solve_subspace_4d_anchored(
                        v_det_graph[:, :, 0],
                        v_det_graph[:, :, 1],
                        p_vcycle,
                        opt.last_step,
                        g_f64,
                        pinned,
                        secant_op,
                        w_d=cfg.w_d,
                        w_c=cfg.w_c,
                        reg_eps=cfg.subspace_reg_eps,
                        compute_critics=False,
                        use_fused=cfg.use_fused_kernels,
                        return_coeffs_cpu=False,
                        precomputed_b0v=b0v_graph,
                        workspace=self._sec4_ws,
                    )
            else:
                if extreme_cond:
                    secant_op.prepare_iter([], [], solver=amg_bundle.solver)
                else:
                    b0s_use = self._secant_b0s if len(self._secant_b0s) == len(opt.secant_s) else None
                    secant_op.prepare_iter(
                        opt.secant_s,
                        opt.secant_y,
                        solver=amg_bundle.solver,
                        b0s_list=b0s_use,
                    )
                if not use_neural:
                    hv_exact_2d: torch.Tensor | None = None
                    if cfg.use_exact_subspace_hvp:
                        hvp_fn_2d = getattr(oracle, "apply_exact_hvp_batched", None)
                        if callable(hvp_fn_2d):
                            v_2d = torch.stack(
                                [
                                    p_vcycle.detach().double().masked_fill(pin_m, 0.0),
                                    opt.last_step.detach().double().masked_fill(pin_m, 0.0),
                                ],
                                dim=-1,
                            )
                            hv_cand_2d = hvp_fn_2d(phys, v_2d)
                            if isinstance(hv_cand_2d, torch.Tensor) and hv_cand_2d.shape == v_2d.shape:
                                hv_exact_2d = hv_cand_2d
                                if telemetry is not None:
                                    telemetry.exact_hvps += 2
                    sub_out = solve_subspace_2d_num(
                        p_vcycle,
                        opt.last_step,
                        g_f64,
                        pinned,
                        secant_op,
                        reg_eps=cfg.subspace_reg_eps,
                        precomputed_hv=hv_exact_2d,
                    )
                else:
                    assert z_fine is not None and z_coarse is not None
                    z_fine, z_coarse = clip_proposals_to_vcycle(
                        z_fine, z_coarse, p_vcycle, pinned, clip_mult=cfg.proposal_vcycle_clip,
                    )
                    hv_exact_4d: torch.Tensor | None = None
                    if cfg.use_exact_subspace_hvp:
                        hvp_fn_4d = getattr(oracle, "apply_exact_hvp_batched", None)
                        if callable(hvp_fn_4d):
                            v_4d = torch.stack(
                                [
                                    z_fine.detach().double().masked_fill(pin_m, 0.0),
                                    z_coarse.detach().double().masked_fill(pin_m, 0.0),
                                    p_vcycle.detach().double().masked_fill(pin_m, 0.0),
                                    opt.last_step.detach().double().masked_fill(pin_m, 0.0),
                                ],
                                dim=-1,
                            )
                            hv_cand_4d = hvp_fn_4d(phys, v_4d)
                            if isinstance(hv_cand_4d, torch.Tensor) and hv_cand_4d.shape == v_4d.shape:
                                hv_exact_4d = hv_cand_4d
                                if telemetry is not None:
                                    telemetry.exact_hvps += 4
                    sub_out = solve_subspace_4d_anchored(
                        z_fine,
                        z_coarse,
                        p_vcycle,
                        opt.last_step,
                        g_f64,
                        pinned,
                        secant_op,
                        w_d=cfg.w_d,
                        w_c=cfg.w_c,
                        reg_eps=cfg.subspace_reg_eps,
                        compute_critics=record_trace,
                        use_fused=cfg.use_fused_kernels,
                        return_coeffs_cpu=record_trace,
                        precomputed_hv=hv_exact_4d,
                        workspace=self._sec4_ws if not record_trace else None,
                    )
            if telemetry is not None:
                telemetry.secant_ms += (time.perf_counter() - t_s0) * 1000.0

        return _HybridProposal(
            sub_out, next_latent, amg_bundle, p_vcycle, secant_op, metric.m_spd,
            g_hinv_g, g_met, extreme_cond,
        )

    def solve_frame(
        self,
        oracle: PhysicsOracle,
        phys: PhysicsState,
        opt: OptimizerState,
        budget: SolverBudget | None = None,
        *,
        record_trace: bool = False,
        tracker: DATTrackerProtocol | None = None,
    ) -> FrameSolveResult:
        """Run one complete K-iteration frame solve (identical loop for training & evaluation)."""
        b = budget if budget is not None else SolverBudget()
        max_esc = self.cfg.max_escalations if b.max_escalations is None else int(b.max_escalations)
        dev = oracle.device
        oid = id(oracle)

        oracle.reset_frame_caches()
        opt.on_new_frame(keep_latent=self.cfg.keep_latent_across_frames)
        self._secant_b0s.clear()
        phys.cached_energy = None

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
                _within_frame=it > 0,
                telemetry=telemetry,
                tracker=tracker,
            )
            if traces is not None and tr is not None:
                traces.append(tr)

            if (
                b.target_eps is not None
                and b.e_init_ref is not None
                and b.e_star_ref is not None
                and telemetry.time_to_eps_ms is None
            ):
                denom = max(b.e_init_ref - b.e_star_ref, 1e-6)
                # Always evaluate unlagged energy at (phys.x, x_lag=phys.x); phys.cached_energy came
                # from the lagged line-search objective anchored at the previous iterate.
                e_now = oracle.evaluate_lagged_energy(phys, phys.x, x_lag=phys.x)
                if math.isfinite(e_now) and (e_now - b.e_star_ref) / denom <= b.target_eps:
                    _sync(dev)
                    telemetry.time_to_eps_ms = (time.perf_counter() - t_frame0) * 1000.0

            if should_stop:
                break
            if b.wall_budget_ms is not None and (time.perf_counter() - t_frame0) * 1000.0 >= b.wall_budget_ms:
                break

        self._frame_counts[oid] = self._frame_counts.get(oid, 0) + 1

        if self.cfg.use_history_subspace and (not record_trace) and (not telemetry.exploded):
            opt.record_frame_delta(
                phys.x - phys.x_prev,
                oracle.pinned,
                max_window=self.cfg.history_subspace_window,
            )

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

    def compute_frame_loss(self, result: FrameSolveResult, pinned: torch.Tensor) -> LossBreakdown:
        """Compute decoupled ``W=1`` NPCO v2 training loss from a recorded ``FrameSolveResult``."""
        return compute_npco_w1_loss(result.traces or [], pinned, self.cfg)


__all__ = [
    "DATTrackerProtocol",
    "FrameSolveResult",
    "UnifiedSolver",
]
