"""Strictly causal cross-frame historical subspace warm-start (`C7`) for ``UnifiedSolver``.

Constructs a low-dimensional orthonormal basis ``U_hist`` (rank ``r <= max_rank``) from past
committed frame displacement increments ``dx_t = x_t - x_{t-1}`` and solves a safeguarded
``r x r`` subspace Newton/Ritz step at ``iter_idx == 0``, reusing ``UnifiedSolver``'s exact
``(e_before, g_f64, amg_bundle)``, ``oracle.project_feasible``, and ``oracle.sync_feasible_state``.

Curvature inside ``span(U_hist)`` uses batched Warp FP64 Exact HVP when available on the oracle
and transparently falls back to ``amg_bundle.solver.spmv_batched`` otherwise.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import torch

from ..numerics.vcycle import HonestAMGBundle
from .oracle import PhysicsOracle
from .state import PhysicsState, ProjectionResult

HistorySubspaceMode = Literal["conservative", "safeguarded"]


@dataclass
class HistorySubspaceResult:
    """Outcome of a ``k = 0`` causal historical subspace warm-start attempt."""

    accepted: bool
    x_new_f64: torch.Tensor
    body_pos: torch.Tensor | None
    e_after: float
    proj: ProjectionResult | None
    rank_used: int = 0
    used_exact_hvp: bool = False
    energy_evals: int = 0
    exact_hvps: int = 0


def _build_orthonormal_history_basis(
    history: list[torch.Tensor],
    pinned: torch.Tensor,
    *,
    max_rank: int,
    contact_active: bool,
    kinematic_cos_reset: float = 0.0,
    kinematic_norm_jump_hi: float = 5.0,
    kinematic_norm_jump_lo: float = 0.1,
) -> tuple[torch.Tensor | None, float]:
    """Build orthonormal basis ``U (N, 3, r)`` float64 via kinematic reset guard + SVD pruning.

    Returns ``(U_n3r, latest_norm)`` where ``U_n3r`` is ``None`` if no valid basis exists.
    """
    if not history or max_rank <= 0:
        return None, 0.0

    pin_m = pinned[:, None]
    cols_raw: list[torch.Tensor] = []
    norms: list[float] = []
    for dx in history:
        d64 = dx.detach().double().masked_fill(pin_m, 0.0)
        nrm = float(d64.norm().item())
        if math.isfinite(nrm) and nrm > 1e-12:
            cols_raw.append(d64)
            norms.append(nrm)

    if not cols_raw:
        return None, 0.0

    latest_norm = norms[-1]

    # Kinematic discontinuity reset guard: shrink window to most recent increment on reversal/jump
    if len(cols_raw) >= 2:
        d_last = cols_raw[-1]
        d_prev = cols_raw[-2]
        n_last = norms[-1]
        n_prev = norms[-2]
        cos_val = float((d_last * d_prev).sum().item()) / max(n_last * n_prev, 1e-24)
        ratio = n_last / max(n_prev, 1e-24)
        if cos_val < kinematic_cos_reset or ratio > kinematic_norm_jump_hi or ratio < kinematic_norm_jump_lo:
            cols_raw = [d_last]
            norms = [n_last]

    # Unit-normalize columns newest-first so SVD treats each recent frame equally
    unit_cols = [c / n for c, n in zip(reversed(cols_raw), reversed(norms), strict=True)]
    mat = torch.stack([c.reshape(-1) for c in unit_cols], dim=-1)  # (3N, m)

    try:
        u_svd, s_svd, _ = torch.linalg.svd(mat, full_matrices=False)
    except RuntimeError:
        return None, latest_norm

    if s_svd.numel() == 0 or float(s_svd[0].item()) <= 1e-12:
        return None, latest_norm

    rtol = 1e-2 if contact_active else 5e-3
    keep = int((s_svd >= rtol * s_svd[0]).sum().item())
    r_eff = max(1, min(keep, int(max_rank), int(u_svd.shape[1])))
    u_sel = u_svd[:, :r_eff].reshape(pinned.shape[0], 3, r_eff).contiguous()
    if bool(pinned.any()):
        u_sel = u_sel.masked_fill(pin_m[:, :, None], 0.0)
    return u_sel, latest_norm


@torch.no_grad()
def try_history_subspace_step(
    oracle: PhysicsOracle,
    phys: PhysicsState,
    amg_bundle: HonestAMGBundle,
    history: list[torch.Tensor],
    e_before: float,
    g_f64: torch.Tensor,
    *,
    mode: HistorySubspaceMode = "safeguarded",
    max_rank: int = 4,
    use_exact_hvp: bool = True,
    armijo_c1: float = 1e-4,
    cap_val: float | None = None,
    per_vertex_cap: float | None = None,
    max_dat_clip_frac: float = 0.25,
    min_trust_rho: float = 0.05,
) -> HistorySubspaceResult:
    """Attempt a strictly safeguarded ``k = 0`` causal history-subspace step.

    Never mutates ``phys`` directly; callers commit the returned state if ``accepted`` is True.
    On rejection, oracle contact/DAT context is cleanly restored to ``(phys.x, phys.body_pos)``.
    """
    pinned = oracle.pinned
    pin_m = pinned[:, None]
    free = ~pinned
    n_free = max(1, int(free.sum().item()))
    contact_active = bool(amg_bundle.contact_active or oracle.dat_enabled)

    def _reject(
        *,
        rank_used: int = 0,
        used_exact: bool = False,
        e_evals: int = 0,
        hvps: int = 0,
    ) -> HistorySubspaceResult:
        return HistorySubspaceResult(
            accepted=False,
            x_new_f64=phys.x,
            body_pos=phys.body_pos,
            e_after=e_before,
            proj=None,
            rank_used=rank_used,
            used_exact_hvp=used_exact,
            energy_evals=e_evals,
            exact_hvps=hvps,
        )

    u_n3r, latest_norm = _build_orthonormal_history_basis(
        history,
        pinned,
        max_rank=max_rank,
        contact_active=contact_active,
    )
    if u_n3r is None:
        return _reject()

    r_eff = int(u_n3r.shape[-1])

    # Evaluate curvature H @ U (prefer exact batched Warp FP64 HVP if enabled & covered)
    hu_n3r: torch.Tensor | None = None
    used_exact = False
    hvps_used = 0
    if use_exact_hvp:
        hvp_fn: Any = getattr(oracle, "apply_exact_hvp_batched", None)
        if callable(hvp_fn):
            hu_candidate = hvp_fn(phys, u_n3r)
            if isinstance(hu_candidate, torch.Tensor) and hu_candidate.shape == u_n3r.shape:
                hu_n3r = hu_candidate
                used_exact = True
                hvps_used = r_eff
    if hu_n3r is None:
        hu_n3r = amg_bundle.solver.spmv_batched(u_n3r)

    u_flat = u_n3r.reshape(-1, r_eff)
    hu_flat = hu_n3r.reshape(-1, r_eff)
    gram = u_flat.T @ hu_flat
    gram = 0.5 * (gram + gram.T)
    rhs = -(u_flat.T @ g_f64.reshape(-1))

    if not (bool(torch.isfinite(gram).all()) and bool(torch.isfinite(rhs).all())):
        return _reject(rank_used=r_eff, used_exact=used_exact, hvps=hvps_used)

    try:
        evals, evecs = torch.linalg.eigh(gram)
    except RuntimeError:
        return _reject(rank_used=r_eff, used_exact=used_exact, hvps=hvps_used)

    max_ev = max(float(evals.abs().max().item()), 1e-12)
    if mode == "safeguarded":
        lm_rel = 5e-3 if contact_active else 1e-4
        lam = max(lm_rel * max_ev, 1e-12)
        evals_reg = evals.clamp_min(1e-6 * max_ev) + lam
        alphas: tuple[float, ...] = (1.0, 0.5, 0.25)
    else:
        evals_reg = evals.clamp_min(max(1e-6 * max_ev, 1e-12))
        alphas = (1.0,)

    coeffs = evecs @ ((evecs.T @ rhs) / evals_reg)
    if not bool(torch.isfinite(coeffs).all()):
        return _reject(rank_used=r_eff, used_exact=used_exact, hvps=hvps_used)

    dx = (u_flat @ coeffs).reshape_as(phys.x).masked_fill(pin_m, 0.0)
    slope0 = float((dx * g_f64).sum().item())
    if (not math.isfinite(slope0)) or slope0 >= 0.0:
        return _reject(rank_used=r_eff, used_exact=used_exact, hvps=hvps_used)

    # Trust-region radius relative to recent frame increment (safeguarded mode)
    if mode == "safeguarded":
        tr_rad = max(1e-3, 2.5 * latest_norm)
        dx_norm = float(dx.norm().item())
        if dx_norm > tr_rad and dx_norm > 1e-18:
            dx = dx * (tr_rad / dx_norm)

    # Respect oracle StepPolicy caps identically to Tier-0
    if per_vertex_cap is not None and per_vertex_cap > 0.0:
        dn = dx.norm(dim=-1, keepdim=True).clamp_min(1e-18)
        dx = dx * (float(per_vertex_cap) / dn).clamp_max(1.0)
    if cap_val is not None and cap_val > 0.0:
        peak = float(dx.norm(dim=-1).amax().item())
        if peak > cap_val and peak > 1e-18:
            dx = dx * (cap_val / peak)
    dx = dx.masked_fill(pin_m, 0.0)

    # Compute quadratic predicted reduction at alpha=1.0 for trust ratio
    hdx_quad = float((coeffs * (gram @ coeffs)).sum().item())
    x_base = phys.x.detach()
    snap = oracle.snapshot_context(phys)
    e_evals = 0

    for alpha in alphas:
        if alpha < 1.0:
            oracle.restore_context(phys, snap)
        step_a = float(alpha) * dx
        x_prop = x_base + step_a
        if bool(pinned.any()):
            x_prop = torch.where(pin_m, x_base, x_prop)

        proj = oracle.project_feasible(phys, x_base, x_prop, advance_body=False)
        x_dat = proj.x_dat_f64.detach()
        if not bool(torch.isfinite(x_dat).all()):
            continue

        clip_frac = float(proj.clipped_mask[free].float().sum().item()) / float(n_free)
        e_trial = oracle.evaluate_lagged_energy(phys, x_dat, x_lag=phys.x_lag)
        e_evals += 1
        if not math.isfinite(e_trial):
            continue

        actual_drop = e_before - e_trial
        actual_dx = (x_dat - x_base).masked_fill(pin_m, 0.0)
        dir_slope = float((actual_dx * g_f64).sum().item())
        req_drop = max(0.0, -armijo_c1 * dir_slope)
        if actual_drop <= req_drop:
            continue

        # Reject heavily DAT-clipped proposals unless they deliver a substantial energy drop
        if clip_frac > max_dat_clip_frac and actual_drop < 0.1 * max(abs(e_before), 1.0):
            continue

        pred_drop = max(1e-18, -float(alpha) * slope0 - 0.5 * (float(alpha) ** 2) * max(hdx_quad, 0.0))
        rho = actual_drop / pred_drop
        if mode == "safeguarded" and rho < min_trust_rho and actual_drop < 1e-4 * max(abs(e_before), 1.0):
            continue

        if oracle.dat_enabled:
            oracle.sync_feasible_state(phys, x_dat, proj.body_positions)

        return HistorySubspaceResult(
            accepted=True,
            x_new_f64=x_dat,
            body_pos=proj.body_positions,
            e_after=e_trial,
            proj=proj,
            rank_used=r_eff,
            used_exact_hvp=used_exact,
            energy_evals=e_evals,
            exact_hvps=hvps_used,
        )

    # All trials rejected -> cleanly restore oracle snapshot and sync DAT state
    oracle.restore_context(phys, snap)
    if oracle.dat_enabled:
        oracle.sync_feasible_state(phys, x_base, phys.body_pos)
    return _reject(rank_used=r_eff, used_exact=used_exact, e_evals=e_evals, hvps=hvps_used)


__all__ = [
    "HistorySubspaceMode",
    "HistorySubspaceResult",
    "try_history_subspace_step",
]
