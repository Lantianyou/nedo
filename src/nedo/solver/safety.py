"""Safety Gate (1D Line Search + Winning-Plane Tangent DAT) & Decoupled W=1 Training Loss.

Key properties:
  1. Monotone 1D line search supporting ``continuous_quad_cubic``, ``discrete_armijo``, and
     ``first_accept_quad_backtrack`` on strictly fixed-lag energy ``E(x; x_lag)`` with configurable
     ``energy_tol_rel`` (exact FP64 ``1e-12`` by default, FP32-ULP-safe ``1e-6`` for FP32 oracles).
  2. Re-evaluates ``e_before_eff`` under the refreshed contact snapshot whenever ``proj1.needs_refresh``
     fires, and always calls ``oracle.sync_feasible_state`` on accept/reject when a trial triggered a
     contact refresh or backtracked under DAT.
  3. Winning-plane scaled tangent DAT backward Jacobian ``t_i (I - n_win n_win^T)`` (exact even under
     bilateral opposing-normal contact cancellation).
  4. Decoupled dimensionless ``W=1`` training loss ``L_acc + lam_prop * L_prop + lam_feas * L_feas``
     strictly normalized by ``g^T M_loc^{-1} g`` (ZERO imports from ``nedo.train``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch

from ..numerics.metric import precond_grad_sym3x3
from .config import DATJacMode, DATNormalMode, LSMode, NPCOv2Config
from .oracle import PhysicsOracle
from .state import PhysicsState, ProjectionResult, StepTrace


@dataclass
class LineSearchTrial:
    alpha: float
    x_prop_f64: torch.Tensor
    proj: ProjectionResult
    e_val: float
    slope_eff: float
    ctx_snap: dict[str, Any]


@dataclass
class LineSearchResult:
    accepted: LineSearchTrial | None
    trial_alpha1: LineSearchTrial
    num_evals: int
    e_before_eff: float = 0.0


LineSearchOutcome = LineSearchResult


def _cubic_minimizer(e0: float, s0: float, a0: float, e_a0: float, a1: float, e_a1: float) -> float | None:
    """Exact 1D cubic minimizer through ``(0, e0, s0)``, ``(a0, e_a0)``, ``(a1, e_a1)`` in Citardauq form."""
    if not (math.isfinite(e_a0) and math.isfinite(e_a1) and s0 < 0.0):
        return None
    if abs(a1 - a0) < 1e-12 or a0 <= 1e-12 or a1 <= 1e-12:
        return None
    r0 = e_a0 - e0 - s0 * a0
    r1 = e_a1 - e0 - s0 * a1
    det = (a0 * a0) * (a1 * a1) * (a1 - a0)
    if abs(det) < 1e-30:
        return None
    A = ((a0 * a0) * r1 - (a1 * a1) * r0) / det
    B = ((a1 ** 3) * r0 - (a0 ** 3) * r1) / det
    disc = B * B - 3.0 * A * s0
    if not math.isfinite(disc) or disc < 0.0:
        return None
    sq = math.sqrt(disc)
    if B >= 0.0:
        denom = B + sq
        if denom <= 1e-24:
            return None
        ac = -s0 / denom
    else:
        if abs(A) <= 1e-24:
            return None
        ac = (-B + sq) / (3.0 * A)
    if not math.isfinite(ac) or ac <= 0.0:
        return None
    return float(ac)


@torch.no_grad()
def _eval_safe_segment_alpha(
    oracle: PhysicsOracle,
    phys: PhysicsState,
    x_base_f64: torch.Tensor,
    p_safe_f64: torch.Tensor,
    proj_full: ProjectionResult,
    g_det_f64: torch.Tensor,
    ctx_snap_after_dat: dict[str, Any],
    alpha: float,
    *,
    x_lag: torch.Tensor | None,
) -> LineSearchTrial:
    """Evaluate fixed-lag energy along the DAT-certified penetration-free segment ``x_base + alpha * p_safe``."""
    a = float(alpha)
    x_try = proj_full.x_dat_f64 if a >= 1.0 else (x_base_f64 + a * p_safe_f64)
    if bool(oracle.pinned.any()):
        x_try = torch.where(oracle.pinned[:, None], x_base_f64, x_try)
    e_val = oracle.evaluate_lagged_energy(phys, x_try, x_lag=x_lag)
    dx_eff = (x_try - x_base_f64).masked_fill(oracle.pinned[:, None], 0.0)
    slope_eff = float((g_det_f64 * dx_eff).sum().item())
    proj_a = (
        proj_full
        if a >= 1.0
        else ProjectionResult(
            x_dat_f64=x_try,
            body_positions=proj_full.body_positions,
            needs_refresh=proj_full.needs_refresh,
            clipped_mask=proj_full.clipped_mask,
            avg_normals_f64=proj_full.avg_normals_f64,
            win_normals_f64=proj_full.win_normals_f64,
            clip_normals_f64=proj_full.clip_normals_f64,
        )
    )
    return LineSearchTrial(
        alpha=a,
        x_prop_f64=x_base_f64 + a * p_safe_f64,
        proj=proj_a,
        e_val=e_val,
        slope_eff=slope_eff,
        ctx_snap=ctx_snap_after_dat,
    )


@torch.no_grad()
def run_line_search_1d(
    oracle: PhysicsOracle,
    phys: PhysicsState,
    x_base_f64: torch.Tensor,
    u_det_f64: torch.Tensor,
    e_before: float,
    g_det_f64: torch.Tensor,
    *,
    ls_mode: LSMode = "continuous_quad_cubic",
    fixed_lag_friction: bool = True,
    armijo_c1: float = 1e-4,
    alpha_min: float = 1e-4,
    max_evals: int = 8,
    energy_tol_rel: float = 1e-12,
) -> LineSearchResult:
    """Project once through DAT and run monotone fixed-lag 1D line search along the certified safe segment."""
    x_lag = x_base_f64.detach() if fixed_lag_friction else None
    g_norm = float(g_det_f64.norm().item())

    # Project ONCE at alpha=1.0 -> every convex combination x_base + alpha * (x_dat - x_base) for alpha in [0, 1]
    # is strictly collision-free without thrashing BodyDAT internal snapshots across trial alphas!
    x_prop1 = x_base_f64 + u_det_f64
    if bool(oracle.pinned.any()):
        x_prop1 = torch.where(oracle.pinned[:, None], x_base_f64, x_prop1)
    proj1 = oracle.project_feasible(phys, x_base_f64, x_prop1, advance_body=False)
    p_safe = (proj1.x_dat_f64 - x_base_f64).masked_fill(oracle.pinned[:, None], 0.0)
    ctx_snap_dat = oracle.snapshot_context(phys)

    e_before_eff = float(e_before)
    n_evals = 0
    if proj1.needs_refresh:
        # Contact snapshot changed during DAT refresh: re-evaluate baseline energy under new contacts.
        e_ref = oracle.evaluate_lagged_energy(phys, x_base_f64, x_lag=x_lag)
        n_evals += 1
        if math.isfinite(e_ref):
            e_before_eff = e_ref

    tol_e = float(energy_tol_rel) * max(abs(e_before_eff), 1.0)

    tr1 = _eval_safe_segment_alpha(
        oracle, phys, x_base_f64, p_safe, proj1, g_det_f64, ctx_snap_dat, 1.0, x_lag=x_lag
    )
    n_evals += 1
    s0 = tr1.slope_eff

    def _passes_armijo(tr: LineSearchTrial) -> bool:
        rhs = e_before_eff + armijo_c1 * min(tr.slope_eff, 0.0) + tol_e
        if not (math.isfinite(tr.e_val) and tr.e_val <= rhs):
            return False
        if energy_tol_rel <= 1e-11:
            return (tr.e_val < e_before_eff - 1e-15) or (g_norm < 1e-10)
        return True

    def _finalize(accepted: LineSearchTrial | None) -> LineSearchResult:
        if accepted is None:
            if oracle.dat_enabled or proj1.needs_refresh:
                oracle.sync_feasible_state(phys, x_base_f64, phys.body_pos)
        elif proj1.needs_refresh or (oracle.dat_enabled and accepted.alpha < 1.0 - 1e-9):
            oracle.sync_feasible_state(phys, accepted.proj.x_dat_f64, accepted.proj.body_positions)
        return LineSearchResult(
            accepted=accepted,
            trial_alpha1=tr1,
            num_evals=n_evals,
            e_before_eff=e_before_eff,
        )

    if ls_mode == "first_accept_quad_backtrack":
        if math.isfinite(tr1.e_val) and tr1.e_val <= e_before_eff + tol_e:
            return _finalize(tr1)
        tried_alphas: list[float] = []
        if s0 < -1e-15 and math.isfinite(tr1.e_val) and n_evals < max_evals:
            denom = 2.0 * (tr1.e_val - e_before_eff - s0)
            if denom > 1e-15:
                a_q = max(max(alpha_min, 0.05), min(0.95, -s0 / denom))
                tr_q = _eval_safe_segment_alpha(
                    oracle, phys, x_base_f64, p_safe, proj1, g_det_f64, ctx_snap_dat, a_q, x_lag=x_lag
                )
                n_evals += 1
                tried_alphas.append(a_q)
                if math.isfinite(tr_q.e_val) and tr_q.e_val <= e_before_eff + tol_e:
                    return _finalize(tr_q)
        alpha = 0.5
        while n_evals < max_evals and alpha >= alpha_min:
            if not any(abs(alpha - ta) < 1e-6 for ta in tried_alphas):
                tr = _eval_safe_segment_alpha(
                    oracle, phys, x_base_f64, p_safe, proj1, g_det_f64, ctx_snap_dat, alpha, x_lag=x_lag
                )
                n_evals += 1
                if math.isfinite(tr.e_val) and tr.e_val <= e_before_eff + tol_e:
                    return _finalize(tr)
            alpha *= 0.5
        return _finalize(None)

    if ls_mode == "discrete_armijo":
        if _passes_armijo(tr1):
            return _finalize(tr1)
        alpha = 0.5
        while n_evals < max_evals and alpha >= alpha_min:
            tr = _eval_safe_segment_alpha(
                oracle, phys, x_base_f64, p_safe, proj1, g_det_f64, ctx_snap_dat, alpha, x_lag=x_lag
            )
            n_evals += 1
            if _passes_armijo(tr):
                return _finalize(tr)
            alpha *= 0.5
        return _finalize(None)

    if s0 >= 0.0:
        if _passes_armijo(tr1):
            return _finalize(tr1)
        return _finalize(None)

    best_acc: LineSearchTrial | None = tr1 if _passes_armijo(tr1) else None

    if math.isfinite(tr1.e_val):
        denom_q = 2.0 * (tr1.e_val - e_before_eff - s0)
        alpha_q = max(alpha_min, min(1.0, -s0 / denom_q)) if denom_q > 1e-18 else 1.0
    else:
        alpha_q = 0.5

    # Fast path: smooth interior minimizer >= 1.0 and alpha=1 already satisfies Armijo -> 0 overhead!
    if alpha_q >= 0.999 and best_acc is not None:
        return _finalize(tr1)

    tr_q = _eval_safe_segment_alpha(
        oracle, phys, x_base_f64, p_safe, proj1, g_det_f64, ctx_snap_dat, alpha_q, x_lag=x_lag
    )
    n_evals += 1
    if _passes_armijo(tr_q) and (best_acc is None or tr_q.e_val < best_acc.e_val):
        best_acc = tr_q

    a_prev, e_prev = 1.0, tr1.e_val
    a_curr, e_curr = alpha_q, tr_q.e_val

    if math.isfinite(e_prev) and math.isfinite(e_curr) and alpha_q < 0.999 and n_evals < max_evals:
        ac = _cubic_minimizer(e_before_eff, s0, a_prev, e_prev, a_curr, e_curr)
        if ac is not None:
            ac = max(alpha_min, min(1.0, ac))
            if abs(ac - a_curr) > 1e-3 * max(a_curr, alpha_min) and abs(ac - 1.0) > 1e-3:
                tr_c = _eval_safe_segment_alpha(
                    oracle, phys, x_base_f64, p_safe, proj1, g_det_f64, ctx_snap_dat, ac, x_lag=x_lag
                )
                n_evals += 1
                if _passes_armijo(tr_c) and (best_acc is None or tr_c.e_val < best_acc.e_val):
                    best_acc = tr_c
                a_prev, e_prev = a_curr, e_curr
                a_curr, e_curr = ac, tr_c.e_val

    if best_acc is not None:
        return _finalize(best_acc)

    # Safeguarded continuous backtracking loop for steep contact barriers
    while n_evals < max_evals and a_curr > alpha_min * 1.01:
        a_next: float | None = None
        if math.isfinite(e_prev) and math.isfinite(e_curr):
            a_next = _cubic_minimizer(e_before_eff, s0, a_prev, e_prev, a_curr, e_curr)
        if a_next is None and math.isfinite(e_curr):
            d_q = 2.0 * (e_curr - e_before_eff - s0 * a_curr)
            if d_q > 1e-18:
                a_next = -(s0 * a_curr * a_curr) / d_q
        if a_next is None or not math.isfinite(a_next):
            a_next = 0.5 * a_curr
        a_lo = max(alpha_min, 0.1 * a_curr)
        a_hi = max(a_lo, 0.75 * a_curr)
        a_next = max(a_lo, min(a_hi, a_next))

        tr_n = _eval_safe_segment_alpha(
            oracle, phys, x_base_f64, p_safe, proj1, g_det_f64, ctx_snap_dat, a_next, x_lag=x_lag
        )
        n_evals += 1
        if _passes_armijo(tr_n):
            best_acc = tr_n
            if math.isfinite(e_curr) and n_evals < max_evals:
                ac_pol = _cubic_minimizer(e_before_eff, s0, a_curr, e_curr, a_next, tr_n.e_val)
                if ac_pol is not None and alpha_min <= ac_pol <= 1.0 and abs(ac_pol - a_next) > 1e-3 * a_next:
                    tr_p = _eval_safe_segment_alpha(
                        oracle, phys, x_base_f64, p_safe, proj1, g_det_f64, ctx_snap_dat, ac_pol, x_lag=x_lag
                    )
                    n_evals += 1
                    if _passes_armijo(tr_p) and tr_p.e_val < best_acc.e_val:
                        best_acc = tr_p
            return _finalize(best_acc)
        a_prev, e_prev = a_curr, e_curr
        a_curr, e_curr = a_next, tr_n.e_val

    return _finalize(None)


def pick_dat_normals(proj: ProjectionResult, mode: DATNormalMode) -> torch.Tensor:
    if mode == "winning_plane":
        return proj.win_normals_f64
    if mode == "clip_waste":
        return proj.clip_normals_f64
    if mode == "avg_contact":
        return proj.avg_normals_f64
    raise ValueError(f"Unknown DATNormalMode: {mode!r}")


class _DATBoundaryFn(torch.autograd.Function):
    """Unified forward DAT output ``x_dat`` with winning-plane tangent Jacobian ``t_i (I - n_win n_win^T)``."""

    @staticmethod
    def forward(
        ctx: Any,
        x_prop: torch.Tensor,
        x_dat_val: torch.Tensor,
        x_base_val: torch.Tensor,
        clipped_mask: torch.Tensor,
        normals: torch.Tensor,
        mode: str,
        allow_waste_fallback: bool,
    ) -> torch.Tensor:
        ctx.mode = mode
        ctx.allow_waste_fallback = bool(allow_waste_fallback)
        ctx.save_for_backward(
            x_prop.detach(),
            x_dat_val.detach(),
            x_base_val.detach(),
            clipped_mask.detach(),
            normals.detach(),
        )
        return x_dat_val.clone()

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor):
        grad_out = grad_outputs[0]
        x_prop, x_dat, x_base, clipped, normals = ctx.saved_tensors
        mode: str = ctx.mode

        if mode == "iso_ste" or not bool(clipped.any()):
            return grad_out, None, None, None, None, None, None

        n_len = normals.norm(dim=-1, keepdim=True)
        if ctx.allow_waste_fallback:
            waste = x_prop - x_dat
            w_len = waste.norm(dim=-1, keepdim=True)
            n_hat = torch.where(
                n_len > 1e-8,
                normals / n_len.clamp_min(1e-8),
                torch.where(w_len > 1e-12, waste / w_len.clamp_min(1e-12), torch.zeros_like(normals)),
            )
        else:
            n_hat = torch.where(n_len > 1e-8, normals / n_len.clamp_min(1e-8), torch.zeros_like(normals))
        has_n = (n_hat.norm(dim=-1, keepdim=True) > 0.5) & clipped[:, None]

        if mode == "tangent":
            g_dot_n = (grad_out * n_hat).sum(dim=-1, keepdim=True)
            g_tan = grad_out - g_dot_n * n_hat
            grad_in = torch.where(has_n, g_tan, grad_out)
            return grad_in, None, None, None, None, None, None

        dx_prop = x_prop - x_base
        dx_dat = x_dat - x_base
        prop_norm = dx_prop.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        t_frac = (dx_dat.norm(dim=-1, keepdim=True) / prop_norm).clamp(0.0, 1.0)

        if mode == "scaled_tangent":
            g_dot_n = (grad_out * n_hat).sum(dim=-1, keepdim=True)
            g_tan = t_frac * (grad_out - g_dot_n * n_hat)
            grad_in = torch.where(has_n, g_tan, grad_out)
            return grad_in, None, None, None, None, None, None

        if mode == "exact_oblique":
            dx_dot_n = (dx_prop * n_hat).sum(dim=-1, keepdim=True)
            valid_ob = has_n & (dx_dot_n.abs() > 1e-12)
            g_dot_dx = (grad_out * dx_prop).sum(dim=-1, keepdim=True)
            safe_den = torch.where(valid_ob, dx_dot_n, torch.ones_like(dx_dot_n))
            g_ob = t_frac * (grad_out - (g_dot_dx / safe_den) * n_hat)
            g_dot_n = (grad_out * n_hat).sum(dim=-1, keepdim=True)
            g_tan = t_frac * (grad_out - g_dot_n * n_hat)
            grad_in = torch.where(valid_ob, g_ob, torch.where(has_n, g_tan, grad_out))
            return grad_in, None, None, None, None, None, None

        raise ValueError(f"Unknown DATJacMode: {mode!r}")


def apply_dat_boundary(
    x_prop: torch.Tensor,
    x_dat_val: torch.Tensor,
    x_base_val: torch.Tensor,
    clipped_mask: torch.Tensor,
    normals: torch.Tensor,
    mode: DATJacMode = "scaled_tangent",
    *,
    allow_waste_fallback: bool = True,
) -> torch.Tensor:
    out = _DATBoundaryFn.apply(
        x_prop, x_dat_val, x_base_val, clipped_mask, normals, mode, allow_waste_fallback
    )
    assert isinstance(out, torch.Tensor)
    return out


def pre_dat_waste_loss(
    x_prop: torch.Tensor,
    x_dat_val: torch.Tensor,
    clipped_mask: torch.Tensor,
    normals: torch.Tensor,
    m_loc_f64: torch.Tensor,
    pinned: torch.Tensor,
    *,
    g_hinv_g: float,
    normal_only: bool = True,
) -> torch.Tensor:
    """Dimensionless pre-DAT clipping waste penalty normalized by ``g^T M_loc^{-1} g``."""
    free = ~pinned
    mask = clipped_mask & free
    if not bool(mask.any()):
        return x_prop.sum() * 0.0
    waste = x_prop.to(dtype=torch.float64) - x_dat_val.detach().to(dtype=torch.float64)
    if normal_only:
        n_len = normals.norm(dim=-1, keepdim=True)
        w_len = waste.detach().norm(dim=-1, keepdim=True)
        n_hat = torch.where(
            n_len > 1e-8,
            normals / n_len.clamp_min(1e-8),
            torch.where(w_len > 1e-12, waste.detach() / w_len.clamp_min(1e-12), torch.zeros_like(normals)),
        ).detach()
        w_vec = (waste * n_hat).sum(dim=-1, keepdim=True) * n_hat
    else:
        w_vec = waste
    w_vec = w_vec.masked_fill(~mask[:, None], 0.0)
    mw = torch.bmm(m_loc_f64.detach(), w_vec.unsqueeze(-1)).squeeze(-1)
    raw = 0.5 * (w_vec * mw).sum()
    denom = max(float(g_hinv_g), 1e-12)
    return (raw / denom).clamp(0.0, 4.0)


class _NormalizedEnergyLossFn(torch.autograd.Function):
    """Scale-invariant unit-normalized anisotropic 3x3 preconditioned physics gradient critic."""

    @staticmethod
    def forward(
        ctx: Any,
        x_acc: torch.Tensor,
        energy_val: torch.Tensor,
        precond_g: torch.Tensor,
        pinned: torch.Tensor,
    ) -> torch.Tensor:
        ctx.save_for_backward(precond_g, pinned)
        return energy_val

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor):
        grad_out = grad_outputs[0]
        precond_g, pinned = ctx.saved_tensors
        g = precond_g.to(dtype=torch.float64).masked_fill(pinned[:, None], 0.0)
        g = torch.where(torch.isfinite(g), g, torch.zeros_like(g))
        nrm = g.square().sum().sqrt()
        unit_g = g / nrm if float(nrm.item()) > 1e-24 else torch.zeros_like(g)
        return grad_out * unit_g, None, None, None


def normalized_energy_loss(
    x_acc: torch.Tensor,
    energy_val: float,
    grad_acc: torch.Tensor,
    hess6_acc: torch.Tensor,
    pinned: torch.Tensor,
    *,
    precond_alpha: float = 0.5,
) -> torch.Tensor:
    """Attach unit-normalized anisotropic ``M_loc^{-alpha}`` physics gradient to ``x_acc``."""
    pg = precond_grad_sym3x3(grad_acc.detach().float(), hess6_acc.detach().float(), precond_alpha, pinned=pinned)
    e_t = x_acc.new_tensor(float(energy_val) if math.isfinite(energy_val) else 0.0)
    out = _NormalizedEnergyLossFn.apply(x_acc, e_t, pg, pinned)
    assert isinstance(out, torch.Tensor)
    return out


@dataclass
class LossBreakdown:
    total: torch.Tensor | None
    loss_acc: float
    loss_prop: float
    loss_feas: float


def compute_npco_w1_loss(
    traces: list[StepTrace],
    pinned: torch.Tensor,
    cfg: NPCOv2Config,
) -> LossBreakdown:
    """Compute decoupled dimensionless ``W=1`` NPCO v2 loss (``L_acc + lam_prop * L_prop + lam_feas * L_feas``).

    Strictly enforces:
      - Zero STE through Tier-1 escalated steps (``escalated=True`` skips ``L_acc`` and supervises via ``L_prop``).
      - Dimensionless normalization by ``g^T M_loc^{-1} g`` (zero near-equilibrium ``1e12`` spikes).
      - No cross-family ``L_esc`` escalation loss (prevents HOI -> thin-shell penetration interference).
    """
    if not traces:
        return LossBreakdown(total=None, loss_acc=0.0, loss_prop=0.0, loss_feas=0.0)

    k = len(traces)
    raw_w = [1.0 + 0.1 * i for i in range(k)]
    w_sum = sum(raw_w)
    step_w = [w / w_sum for w in raw_w]

    total: torch.Tensor | None = None
    acc_val = 0.0
    prop_val = 0.0
    feas_val = 0.0

    for wk, tr in zip(step_w, traces):
        # 1. L_acc: ONLY on accepted, non-escalated Tier-0 steps with valid post-step gradient
        if (
            tr.accepted
            and (not tr.escalated)
            and tr.x_acc_diff is not None
            and tr.x_acc_diff.requires_grad
            and tr.grad_after_f64 is not None
            and tr.hess6_after_f32 is not None
            and tr.energy_after is not None
            and math.isfinite(tr.energy_after)
            and bool(torch.isfinite(tr.grad_after_f64).all())
        ):
            l_acc = normalized_energy_loss(
                tr.x_acc_diff,
                tr.energy_after,
                tr.grad_after_f64,
                tr.hess6_after_f32,
                pinned,
                precond_alpha=cfg.precond_alpha,
            )
            total = (wk * l_acc) if total is None else (total + wk * l_acc)
            acc_val += float(l_acc.detach().item()) * wk

        # 2. L_prop: pre-safeguard quadratic critics (solo neural anchor, learned V-cycle, rejected Tier-0)
        prop_terms: list[torch.Tensor] = []
        if tr.q_nn_norm is not None and tr.q_nn_norm.requires_grad and bool(torch.isfinite(tr.q_nn_norm)):
            prop_terms.append(tr.q_nn_norm)
        if tr.q_vc_norm is not None and tr.q_vc_norm.requires_grad and bool(torch.isfinite(tr.q_vc_norm)):
            prop_terms.append(0.5 * tr.q_vc_norm)
        if tr.q_rej_norm is not None and tr.q_rej_norm.requires_grad and bool(torch.isfinite(tr.q_rej_norm)):
            prop_terms.append(tr.q_rej_norm)
        if prop_terms:
            l_prop = sum(prop_terms[1:], prop_terms[0]) / float(len(prop_terms))
            total = (wk * cfg.lam_prop * l_prop) if total is None else (total + wk * cfg.lam_prop * l_prop)
            prop_val += float(l_prop.detach().item()) * wk

        # 3. L_feas: dimensionless pre-DAT normal clipping waste penalty
        if (
            cfg.lam_feas > 0.0
            and tr.x_prop_diff is not None
            and tr.x_prop_diff.requires_grad
            and tr.x_dat_det is not None
            and tr.clipped_mask is not None
            and tr.win_normals_f64 is not None
            and tr.m_loc_f64 is not None
            and bool(tr.clipped_mask[~pinned].any())
        ):
            l_feas = pre_dat_waste_loss(
                tr.x_prop_diff,
                tr.x_dat_det,
                tr.clipped_mask,
                tr.win_normals_f64,
                tr.m_loc_f64,
                pinned,
                g_hinv_g=tr.g_hinv_g,
                normal_only=True,
            )
            total = (wk * cfg.lam_feas * l_feas) if total is None else (total + wk * cfg.lam_feas * l_feas)
            feas_val += float(l_feas.detach().item()) * wk

    return LossBreakdown(total=total, loss_acc=acc_val, loss_prop=prop_val, loss_feas=feas_val)


__all__ = [
    "LineSearchOutcome",
    "LineSearchResult",
    "LineSearchTrial",
    "LossBreakdown",
    "apply_dat_boundary",
    "compute_npco_w1_loss",
    "normalized_energy_loss",
    "pick_dat_normals",
    "pre_dat_waste_loss",
    "run_line_search_1d",
]
