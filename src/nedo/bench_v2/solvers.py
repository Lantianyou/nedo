"""Unified solver adapters, classical baselines (Block-Jacobi PCG & Damped Newton-CCD),
and DAT filter cooperation diagnostics for NeDO V2 bench.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import torch

from ..checkpoint import load_optimizer
from ..nn import build_graph as build_foundation_graph
from ..nn import fused_backend
from ..physics.abd.math import solve_sym3x3_blocks
from ..state import History
from .problem import BenchProblem, FrameControl, StepContext
from .reference import _eval_energy_and_grad_f64_with_graph, _solve_spd_dense_step, compute_dense_hessian_f64


@dataclass
class DATDiagnostics:
    """Four DAT filter cooperation metrics (reported alongside energy, never mixed into energy score)."""

    clip_frac: float = 0.0
    waste_norm_ratio_normal: float = 0.0
    waste_norm_ratio_tangent: float = 0.0
    delta_e_post_mean: float = 0.0
    dat_refreshes: int = 0

    def to_dict(self) -> dict[str, float | int]:
        return {
            "clip_frac": float(self.clip_frac),
            "waste_norm_ratio_normal": float(self.waste_norm_ratio_normal),
            "waste_norm_ratio_tangent": float(self.waste_norm_ratio_tangent),
            "delta_e_post_mean": float(self.delta_e_post_mean),
            "dat_refreshes": int(self.dat_refreshes),
        }


@dataclass
class StepOutcome:
    positions: torch.Tensor
    body_positions: torch.Tensor | None
    exploded: bool
    iters_run: int
    wall_ms: float
    time_to_eps_ms: float | None
    dat_diag: DATDiagnostics | None


class BenchSolver(Protocol):
    name: str
    is_learned: bool

    def reset_scene(self, problem: BenchProblem) -> None: ...

    def solve_step(
        self,
        problem: BenchProblem,
        x_curr: torch.Tensor,
        v_curr: torch.Tensor,
        body_curr: torch.Tensor | None,
        ctrl: FrameControl,
        ctx: StepContext,
        *,
        K: int,
        wall_budget_ms: float | None = None,
        target_eps: float | None = None,
        e_init_ref: float | None = None,
        e_star_ref: float | None = None,
    ) -> StepOutcome: ...


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class _DATTracker:
    """Accumulates the 4 DAT cooperation metrics across iterations of one frame."""

    def __init__(self, free_mask: torch.Tensor) -> None:
        self.free = free_mask
        self.n_free = max(1, int(free_mask.sum().item()))
        self.clip_fracs: list[float] = []
        self.waste_n_sq = 0.0
        self.waste_t_sq = 0.0
        self.prop_sq = 0.0
        self.delta_e_posts: list[float] = []
        self.refreshes = 0

    def record(
        self,
        x_before: torch.Tensor,
        x_proposed: torch.Tensor,
        x_projected: torch.Tensor,
        clipped_mask: torch.Tensor,
        contact_normals: torch.Tensor,
        needs_refresh: bool,
        e_before: float,
        e_after: float,
    ) -> None:
        f = self.free
        self.clip_fracs.append(float(clipped_mask[f].float().sum().item()) / self.n_free)
        dx_prop = (x_proposed - x_before)[f].double()
        waste = (x_proposed - x_projected)[f].double()
        nrm = contact_normals[f].double()
        # Normalize non-zero contact normals
        n_len = nrm.norm(dim=-1, keepdim=True)
        has_n = n_len > 1e-8
        n_hat = torch.where(has_n, nrm / n_len.clamp_min(1e-8), torch.zeros_like(nrm))

        w_dot_n = (waste * n_hat).sum(dim=-1, keepdim=True)
        w_normal = w_dot_n * n_hat
        w_tangent = waste - w_normal

        self.waste_n_sq += float((w_normal * w_normal).sum().item())
        self.waste_t_sq += float((w_tangent * w_tangent).sum().item())
        self.prop_sq += float((dx_prop * dx_prop).sum().item())
        if math.isfinite(e_before) and math.isfinite(e_after):
            self.delta_e_posts.append(e_before - e_after)
        if needs_refresh:
            self.refreshes += 1

    def finalize(self) -> DATDiagnostics:
        denom = math.sqrt(self.prop_sq) + 1e-12
        return DATDiagnostics(
            clip_frac=float(sum(self.clip_fracs) / max(1, len(self.clip_fracs))),
            waste_norm_ratio_normal=math.sqrt(self.waste_n_sq) / denom,
            waste_norm_ratio_tangent=math.sqrt(self.waste_t_sq) / denom,
            delta_e_post_mean=float(sum(self.delta_e_posts) / max(1, len(self.delta_e_posts))),
            dat_refreshes=self.refreshes,
        )


def _check_eps_reached(
    problem: BenchProblem,
    x: torch.Tensor,
    inertial: torch.Tensor,
    current: torch.Tensor,
    ctx: StepContext,
    *,
    target_eps: float | None,
    e_init_ref: float | None,
    e_star_ref: float | None,
) -> bool:
    if target_eps is None or e_init_ref is None or e_star_ref is None:
        return False
    e_t, _, _ = problem.eval_f32(x, inertial, current, ctx, need_energy=True, need_grad=False, need_hess=False)
    if e_t is None or not math.isfinite(float(e_t.item())):
        return False
    denom = max(e_init_ref - e_star_ref, 1e-6)
    gap = (float(e_t.item()) - e_star_ref) / denom
    return gap <= target_eps


def _init_candidate(
    problem: BenchProblem,
    x_curr: torch.Tensor,
    inertial: torch.Tensor,
    body_curr: torch.Tensor | None,
    ctrl: FrameControl,
    ctx: StepContext,
    tracker: _DATTracker | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Initialize candidate safely: direct inertial on smooth problems, DAT-projected on IPC."""
    x_prop = inertial.float().clone()
    if ctrl.pin_targets is not None and bool(problem.pinned.any()):
        x_prop[problem.pinned] = ctrl.pin_targets.to(device=x_prop.device, dtype=torch.float32)
    if not problem.dat_enabled:
        return x_prop, body_curr

    x_safe = x_curr.float().clone()
    b_safe = body_curr.float().clone() if body_curr is not None else None
    # Project initial inertial guess safely from x_curr (leaving moving body to advance inside iterations)
    proj = problem.project_dat(x_prop, x_safe, b_safe, b_safe, ctx)
    x_out = proj.positions
    if ctrl.pin_targets is not None and bool(problem.pinned.any()):
        x_pin = x_out.clone()
        x_pin[problem.pinned] = ctrl.pin_targets.to(device=x_out.device, dtype=torch.float32)
        if problem.audit_penetrations(x_safe, x_pin, b_safe, proj.body_positions).total_violations == 0:
            x_out = x_pin
    if tracker is not None and proj.needs_refresh:
        tracker.refreshes += 1
    return x_out, (b_safe if proj.body_positions is None else proj.body_positions)


# ---------------------------------------------------------------------------
# 1. Classical Baseline A: Block-Jacobi Preconditioned Conjugate Gradient
# ---------------------------------------------------------------------------


class BlockJacobiPCGSolver:
    """Classical 3x3 Block-Jacobi Nonlinear PCG baseline on the exact same GPU & energy assembly."""

    def __init__(self, *, name: str = "baseline_block_jacobi_pcg", damping: float = 0.5, line_search: bool = True) -> None:
        self.name = name
        self.is_learned = False
        self.damping = float(damping)
        self.line_search = bool(line_search)

    def reset_scene(self, problem: BenchProblem) -> None:
        del problem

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
        K: int,
        wall_budget_ms: float | None = None,
        target_eps: float | None = None,
        e_init_ref: float | None = None,
        e_star_ref: float | None = None,
    ) -> StepOutcome:
        device = problem.device
        pinned = problem.pinned
        free = ~pinned
        x_c = x_curr.to(device=device, dtype=torch.float32)
        v_c = v_curr.to(device=device, dtype=torch.float32)
        inertial = problem.predict(x_c, v_c, ctrl)
        b_tgt = ctrl.body_next.to(device=device, dtype=torch.float32) if ctrl.body_next is not None else body_curr
        tracker = _DATTracker(free) if problem.dat_enabled else None

        _sync(device)
        t0 = time.perf_counter()

        cand, b_pos = _init_candidate(problem, x_c, inertial, body_curr, ctrl, ctx, tracker)
        p_dir: torch.Tensor | None = None
        gz_prev = 0.0
        time_to_eps: float | None = None
        exploded = False
        iters_run = 0

        max_iters = K if wall_budget_ms is None else max(K, 500)
        for it in range(max_iters):
            e_before_t, grad, h6 = problem.eval_f32(
                cand, inertial, x_c, ctx, need_energy=(self.line_search or problem.dat_enabled), need_grad=True, need_hess=True
            )
            assert grad is not None and h6 is not None
            g = grad.masked_fill(pinned[:, None], 0.0)
            if not bool(torch.isfinite(g).all()):
                exploded = True
                break
            e_before = float(e_before_t.item()) if e_before_t is not None else 0.0

            # 3x3 SPD Block-Jacobi preconditioned direction z = H_3x3^{-1} g
            z = solve_sym3x3_blocks(h6.float(), g.float(), eps=1e-9, reg_rel=1e-4).masked_fill(pinned[:, None], 0.0)
            gz = float((g * z).sum().item())
            if gz <= 1e-24:
                iters_run = it + 1
                break

            if p_dir is None or it % 8 == 0 or gz_prev <= 1e-24:
                p_dir = -z
            else:
                # Polak-Ribiere / Fletcher-Reeves clamped beta
                beta = max(0.0, min(gz / max(gz_prev, 1e-24), 4.0))
                p_dir = -z + beta * p_dir
                if float((g * p_dir).sum().item()) >= 0.0:
                    p_dir = -z
            gz_prev = gz

            # Armijo backtracking (with DAT projection if enabled)
            step = self.damping if not self.line_search else 1.0
            accepted = False
            x_new = cand
            b_new = b_pos
            if self.line_search:
                g_dot_p = float((g * p_dir).sum().item())
                for _ls in range(8):
                    x_prop = cand + step * p_dir
                    if ctrl.pin_targets is not None and bool(pinned.any()):
                        x_prop[pinned] = cand[pinned]
                    if problem.dat_enabled:
                        proj = problem.project_dat(x_prop, cand, b_pos, b_tgt, ctx)
                        x_try = proj.positions
                        b_try = proj.body_positions
                    else:
                        x_try = x_prop
                        b_try = b_pos
                    e_try_t, _, _ = problem.eval_f32(x_try, inertial, x_c, ctx, need_energy=True, need_grad=False, need_hess=False)
                    e_try = float(e_try_t.item()) if e_try_t is not None else float("inf")
                    if math.isfinite(e_try) and (e_try <= e_before + 1e-4 * step * g_dot_p or _ls == 7):
                        x_new = x_try
                        b_new = b_try
                        if tracker is not None and problem.dat_enabled:
                            tracker.record(cand, x_prop, x_try, proj.clipped_mask, proj.contact_normals, proj.needs_refresh, e_before, e_try)
                        accepted = True
                        break
                    step *= 0.5
                    p_dir = -z  # Fall back to steepest preconditioned descent if CG direction rejected
            if not accepted:
                x_prop = cand + step * p_dir
                if ctrl.pin_targets is not None and bool(pinned.any()):
                    x_prop[pinned] = cand[pinned]
                if problem.dat_enabled:
                    proj = problem.project_dat(x_prop, cand, b_pos, b_tgt, ctx)
                    x_new = proj.positions
                    b_new = proj.body_positions
                    e_after_t, _, _ = problem.eval_f32(x_new, inertial, x_c, ctx, need_energy=True, need_grad=False, need_hess=False)
                    e_after = float(e_after_t.item()) if e_after_t is not None else e_before
                    if tracker is not None:
                        tracker.record(cand, x_prop, x_new, proj.clipped_mask, proj.contact_normals, proj.needs_refresh, e_before, e_after)
                else:
                    x_new = x_prop

            cand = x_new
            b_pos = b_new
            iters_run = it + 1
            if (not bool(torch.isfinite(cand).all())) or float(cand.abs().max().item()) > 1e3:
                exploded = True
                break

            if time_to_eps is None and target_eps is not None:
                if _check_eps_reached(problem, cand, inertial, x_c, ctx, target_eps=target_eps, e_init_ref=e_init_ref, e_star_ref=e_star_ref):
                    _sync(device)
                    time_to_eps = (time.perf_counter() - t0) * 1000.0

            if wall_budget_ms is not None:
                _sync(device)
                if (time.perf_counter() - t0) * 1000.0 >= wall_budget_ms:
                    break

        _sync(device)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return StepOutcome(
            positions=cand,
            body_positions=b_pos,
            exploded=exploded,
            iters_run=iters_run,
            wall_ms=wall_ms,
            time_to_eps_ms=time_to_eps,
            dat_diag=None if tracker is None else tracker.finalize(),
        )


# ---------------------------------------------------------------------------
# 2. Classical Baseline B: Damped Newton-CCD (CG inner solve + CCD/DAT line search)
# ---------------------------------------------------------------------------


class DampedNewtonCCDSolver:
    """Classical Damped Newton with exact dense SPD solve (m<=600) or Newton-CG + CCD/DAT line search."""

    def __init__(self, *, name: str = "baseline_damped_newton_ccd", cg_iters: int = 24, dense_dof_limit: int = 360) -> None:
        self.name = name
        self.is_learned = False
        self.cg_iters = int(cg_iters)
        self.dense_dof_limit = int(dense_dof_limit)

    def reset_scene(self, problem: BenchProblem) -> None:
        del problem

    def solve_step(
        self,
        problem: BenchProblem,
        x_curr: torch.Tensor,
        v_curr: torch.Tensor,
        body_curr: torch.Tensor | None,
        ctrl: FrameControl,
        ctx: StepContext,
        *,
        K: int,
        wall_budget_ms: float | None = None,
        target_eps: float | None = None,
        e_init_ref: float | None = None,
        e_star_ref: float | None = None,
    ) -> StepOutcome:
        device = problem.device
        pinned = problem.pinned
        free = ~pinned
        x_c = x_curr.to(device=device, dtype=torch.float32)
        v_c = v_curr.to(device=device, dtype=torch.float32)
        inertial = problem.predict(x_c, v_c, ctrl)
        i64 = inertial.double()
        c64 = x_c.double()
        b_tgt = ctrl.body_next.to(device=device, dtype=torch.float32) if ctrl.body_next is not None else body_curr
        tracker = _DATTracker(free) if problem.dat_enabled else None

        _sync(device)
        t0 = time.perf_counter()

        cand, b_pos = _init_candidate(problem, x_c, inertial, body_curr, ctrl, ctx, tracker)
        x = cand.double()
        lam = 1e-4
        time_to_eps: float | None = None
        exploded = False
        iters_run = 0
        max_iters = K if wall_budget_ms is None else max(K, 200)

        free_idx = free.nonzero().flatten()
        m_dof = int(free_idx.numel()) * 3
        use_dense = m_dof > 0 and m_dof <= self.dense_dof_limit

        for it in range(max_iters):
            x_req = x.detach().requires_grad_(True)
            with torch.enable_grad():
                e_t, g_graph = _eval_energy_and_grad_f64_with_graph(problem, x_req, i64, c64, ctx)
            e_before = float(e_t.item())
            g = g_graph.detach().masked_fill(pinned[:, None], 0.0)
            if not bool(torch.isfinite(g).all()):
                exploded = True
                break
            if float(g.abs().max().item()) <= 1e-9:
                iters_run = it + 1
                break

            if use_dense:
                h_mat = compute_dense_hessian_f64(problem, x_req, g_graph, free_idx)
                d_flat = _solve_spd_dense_step(h_mat, g[free_idx].reshape(-1), lam)
                d = torch.zeros_like(x)
                d[free_idx] = d_flat.reshape(-1, 3)
            else:
                with torch.no_grad():
                    _, _, h6_32 = problem.eval_f32(x.float(), inertial, x_c, ctx, need_energy=False, need_grad=False, need_hess=True)
                    assert h6_32 is not None
                    h6 = h6_32.double()
                    d_scale = ((h6[:, 0] + h6[:, 1] + h6[:, 2]) / 3.0).clamp_min(1e-8)
                    h6_reg = h6.clone()
                    h6_reg[:, 0] += lam * d_scale
                    h6_reg[:, 1] += lam * d_scale
                    h6_reg[:, 2] += lam * d_scale

                # Inner Newton-CG
                r = -g
                z = solve_sym3x3_blocks(h6_reg, r, eps=1e-12, reg_rel=1e-8).masked_fill(pinned[:, None], 0.0)
                p = z.clone()
                rz = float((r * z).sum().item())
                d = torch.zeros_like(x)
                for cg_it in range(self.cg_iters):
                    if rz <= 1e-28:
                        break
                    with torch.enable_grad():
                        hv = torch.autograd.grad(g_graph, x_req, grad_outputs=p, retain_graph=True)[0].detach()
                    hv = hv.masked_fill(pinned[:, None], 0.0) + (lam * d_scale)[:, None] * p
                    pHp = float((p * hv).sum().item())
                    if pHp <= 1e-18 * float((p * p).sum().item()):
                        if cg_it == 0:
                            d = z.clone()
                        break
                    alpha_cg = rz / pHp
                    d = d + alpha_cg * p
                    r = r - alpha_cg * hv
                    if float(r.norm().item()) <= 1e-3 * float(g.norm().item()):
                        break
                    z = solve_sym3x3_blocks(h6_reg, r, eps=1e-12, reg_rel=1e-8).masked_fill(pinned[:, None], 0.0)
                    rz_new = float((r * z).sum().item())
                    p = z + (rz_new / max(rz, 1e-28)) * p
                    rz = rz_new

            g_dot_d = float((g * d).sum().item())
            if g_dot_d >= 0.0 or not bool(torch.isfinite(d).all()):
                with torch.no_grad():
                    _, _, h6_fb = problem.eval_f32(x.float(), inertial, x_c, ctx, need_energy=False, need_grad=False, need_hess=True)
                    assert h6_fb is not None
                    d = -solve_sym3x3_blocks(h6_fb.double(), g, eps=1e-12, reg_rel=1e-8).masked_fill(pinned[:, None], 0.0)
                g_dot_d = float((g * d).sum().item())

            with torch.no_grad():
                alpha = 1.0
                accepted = False
                for _ls in range(10):
                    x_prop = (x + alpha * d).float()
                    if ctrl.pin_targets is not None and bool(pinned.any()):
                        x_prop[pinned] = x[pinned].float()
                    if problem.dat_enabled:
                        proj = problem.project_dat(x_prop, x.float(), b_pos, b_tgt, ctx)
                        x_try = proj.positions.double()
                        b_try = proj.body_positions
                    else:
                        x_try = x_prop.double()
                        b_try = b_pos
                    e_try_t, _, _ = problem.eval_f64(x_try, i64, c64, ctx, need_grad=False, need_hess_diag=False)
                    e_try = float(e_try_t.item())
                    if math.isfinite(e_try) and (e_try <= e_before + 1e-4 * alpha * g_dot_d or _ls == 9):
                        if tracker is not None and problem.dat_enabled:
                            tracker.record(x.float(), x_prop, x_try.float(), proj.clipped_mask, proj.contact_normals, proj.needs_refresh, e_before, e_try)
                        x = x_try
                        b_pos = b_try
                        lam = max(1e-7, lam * 0.5)
                        accepted = True
                        break
                    alpha *= 0.5
                if not accepted:
                    lam = min(1e3, lam * 10.0)

            iters_run = it + 1
            if (not bool(torch.isfinite(x).all())) or float(x.abs().max().item()) > 1e3:
                exploded = True
                break

            if time_to_eps is None and target_eps is not None:
                if _check_eps_reached(problem, x.float(), inertial, x_c, ctx, target_eps=target_eps, e_init_ref=e_init_ref, e_star_ref=e_star_ref):
                    _sync(device)
                    time_to_eps = (time.perf_counter() - t0) * 1000.0

            if wall_budget_ms is not None:
                _sync(device)
                if (time.perf_counter() - t0) * 1000.0 >= wall_budget_ms:
                    break

        _sync(device)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return StepOutcome(
            positions=x.float(),
            body_positions=b_pos,
            exploded=exploded,
            iters_run=iters_run,
            wall_ms=wall_ms,
            time_to_eps_ms=time_to_eps,
            dat_diag=None if tracker is None else tracker.finalize(),
        )


# ---------------------------------------------------------------------------
# 3. Learned NeDO Optimizer Adapter
# ---------------------------------------------------------------------------


class LearnedNeDOSolver:
    """Adapter executing any NeDO OptimizerNetwork / MultigridOptimizer on BenchProblem."""

    def __init__(
        self,
        network: Any,
        device: torch.device,
        *,
        name: str = "learned_nedo",
        use_fused: bool = True,
    ) -> None:
        self.name = name
        self.is_learned = True
        self.network = network
        self.device = torch.device(device)
        self.use_fused = bool(use_fused)
        self.use_hess = getattr(network, "hessian_features", "none") != "none"
        self.graph: Any = None
        self.runner: Any = network
        self.history: History | None = None
        self._max_log_scale: float | None = None

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str | Path,
        device: torch.device | str = "cuda",
        *,
        name: str | None = None,
        use_fused: bool = True,
    ) -> LearnedNeDOSolver:
        dev = torch.device(device)
        net = load_optimizer(str(ckpt_path), dev)
        net.eval()
        label = name if name is not None else Path(ckpt_path).stem
        return cls(net, dev, name=label, use_fused=use_fused)

    @torch.no_grad()
    def reset_scene(self, problem: BenchProblem) -> None:
        ctx0 = problem.prepare_step(problem.initial_positions, problem.initial_body(), problem.control_at(0))
        _, _, h_rest = problem.eval_f32(
            problem.initial_positions, problem.initial_positions, problem.initial_positions, ctx0,
            need_energy=False, need_grad=False, need_hess=True,
        )
        assert h_rest is not None
        v_stiff = ((h_rest[:, 0] + h_rest[:, 1] + h_rest[:, 2]) / 3.0).clamp_min(1e-6)
        self.graph = build_foundation_graph(
            problem.adjacency,
            problem.num_nodes,
            multigrid=getattr(self.network, "multigrid", False),
            coarse_levels=getattr(self.network, "coarse_levels", 2),
            coarsen_mode=getattr(self.network, "coarsen_mode", "fixed"),
            target_coarsen_ratio=getattr(self.network, "target_coarsen_ratio", 10.0),
            vertex_stiffness=v_stiff,
            amg_ratio_threshold=getattr(self.network, "amg_ratio_threshold", 10.0),
        )
        self.runner = self.network
        if self.use_fused and self.device.type == "cuda":
            cls = fused_backend(self.network, self.graph)
            if cls is not None:
                self.runner = cls(self.network, self.graph, problem.num_nodes)
        self.history = self.network.initial_history(problem.initial_positions[None])
        if problem.dat_enabled:
            q_r = float(problem.manifest.material_params.get("query_radius", 0.02))
            gam = float(problem.manifest.material_params.get("dat_gamma", 0.85))
            self._max_log_scale = math.log(0.5 * gam * q_r)
        else:
            self._max_log_scale = None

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
        K: int,
        wall_budget_ms: float | None = None,
        target_eps: float | None = None,
        e_init_ref: float | None = None,
        e_star_ref: float | None = None,
    ) -> StepOutcome:
        assert self.history is not None and self.graph is not None
        device = problem.device
        pinned = problem.pinned
        free = ~pinned
        x_c = x_curr.to(device=device, dtype=torch.float32)
        v_c = v_curr.to(device=device, dtype=torch.float32)
        inertial = problem.predict(x_c, v_c, ctrl)
        b_tgt = ctrl.body_next.to(device=device, dtype=torch.float32) if ctrl.body_next is not None else body_curr
        tracker = _DATTracker(free) if problem.dat_enabled else None

        _sync(device)
        t0 = time.perf_counter()

        cand, b_pos = _init_candidate(problem, x_c, inertial, body_curr, ctrl, ctx, tracker)
        time_to_eps: float | None = None
        exploded = False
        iters_run = 0
        max_iters = K if wall_budget_ms is None else max(K, 500)

        for it in range(max_iters):
            e_before_t, grad, h6 = problem.eval_f32(
                cand, inertial, x_c, ctx, need_energy=problem.dat_enabled, need_grad=True, need_hess=self.use_hess
            )
            assert grad is not None
            e_before = float(e_before_t.item()) if e_before_t is not None else 0.0

            kwargs: dict[str, Any] = {
                "gradient": grad[None],
                "history": self.history,
                "pinned": pinned,
                "graph": self.graph,
            }
            if self.use_hess:
                kwargs["hessian6"] = h6
                kwargs["inertia_diag"] = problem.inertia_diag
            upd, next_hist = self.runner(**kwargs)
            dx = upd[0].masked_fill(pinned[:, None], 0.0)
            x_prop = cand + dx
            if ctrl.pin_targets is not None and bool(pinned.any()):
                x_prop[pinned] = cand[pinned]

            if problem.dat_enabled:
                proj = problem.project_dat(x_prop, cand, b_pos, b_tgt, ctx)
                x_new = proj.positions
                b_pos = proj.body_positions
                e_after_t, _, _ = problem.eval_f32(x_new, inertial, x_c, ctx, need_energy=True, need_grad=False, need_hess=False)
                e_after = float(e_after_t.item()) if e_after_t is not None else e_before
                if tracker is not None:
                    tracker.record(cand, x_prop, x_new, proj.clipped_mask, proj.contact_normals, proj.needs_refresh, e_before, e_after)
                log_scale = next_hist.log_scale if self._max_log_scale is None else next_hist.log_scale.clamp_max(self._max_log_scale)
                self.history = History(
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
                self.history = next_hist

            cand = x_new
            iters_run = it + 1
            if (not bool(torch.isfinite(cand).all())) or float(cand.abs().max().item()) > 1e3:
                exploded = True
                break

            if time_to_eps is None and target_eps is not None:
                if _check_eps_reached(problem, cand, inertial, x_c, ctx, target_eps=target_eps, e_init_ref=e_init_ref, e_star_ref=e_star_ref):
                    _sync(device)
                    time_to_eps = (time.perf_counter() - t0) * 1000.0

            if wall_budget_ms is not None:
                _sync(device)
                if (time.perf_counter() - t0) * 1000.0 >= wall_budget_ms:
                    break

        _sync(device)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return StepOutcome(
            positions=cand,
            body_positions=b_pos,
            exploded=exploded,
            iters_run=iters_run,
            wall_ms=wall_ms,
            time_to_eps_ms=time_to_eps,
            dat_diag=None if tracker is None else tracker.finalize(),
        )
