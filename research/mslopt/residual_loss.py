"""Stand-alone optional W=1 residual-descent objective via central FD HVP probes.

Computes a bounded, detached-target surrogate for minimizing the post-step free
residual norm ``||g_free(x_next)||_2`` using exactly two extra matrix-free
physical gradient evaluations ``pool.compute_grads(x_next +/- eps * u)``, where
``u = g_next_free / ||g_next_free||_2``.

Because conservative physical energies have symmetric Hessians ``H = d g / d x``,
``nabla_x ||g_free(x)||_2 = (H u)_free``, approximated by central finite
differences ``((g(x_next + eps * u) - g(x_next - eps * u)) / (2 * eps))_free``.
No solver, preconditioner, or inference change is introduced.
"""
from __future__ import annotations

from typing import Any

import torch

POS_BLOWUP_LIMIT: float = 50.0
DEFAULT_FD_EPS: float = 1e-4
_MIN_NORM: float = 1e-12
_MAX_ABS_LOSS: float = 1e6


def _safe_norm_and_unit(
    values: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Overflow/underflow-safe per-batch L2 norm ``[B]`` and unit vector ``[B, N, 3]``."""
    peak = values.abs().amax(dim=(1, 2))
    safe_peak = torch.where(peak > 0.0, peak, torch.ones_like(peak))
    scaled = values / safe_peak.view(-1, 1, 1)
    scaled_norm = scaled.square().sum(dim=(1, 2)).sqrt()
    norm = scaled_norm * peak
    nonzero = scaled_norm > 0.0
    safe_sn = torch.where(nonzero, scaled_norm, torch.ones_like(scaled_norm))
    unit = torch.where(
        nonzero.view(-1, 1, 1),
        scaled / safe_sn.view(-1, 1, 1),
        torch.zeros_like(values),
    )
    return norm, unit


def compute_residual_loss(
    *,
    pool: Any,
    dx_free: torch.Tensor,
    next_log_scale: torch.Tensor,
    g_next: torch.Tensor,
    x_next: torch.Tensor,
    free_f: torch.Tensor,
    fd_eps: float = DEFAULT_FD_EPS,
    pos_blowup_limit: float = POS_BLOWUP_LIMIT,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """W=1 self-supervised residual-descent surrogate via two detached gradient probes.

    Matches :func:`research.mslopt.batched.compute_w1_projected_grad_loss` in return
    contract ``(loss_or_none, valid_mask)`` while replacing the energy-descent target
    ``g_next_free`` with the unit central-FD residual-norm gradient
    ``hv_unit = normalize((g(x_next + eps * u) - g(x_next - eps * u))_free)``.

    Differentiates ``<stop_grad(hv_unit), dx_free> / D_b`` w.r.t. ``dx_free`` only
    over valid batch slots, where ``D_b = stop_grad(max(sqrt(3*N_free) * mean(exp(ls)), ||dx_free||_2))``.
    Because ``D_b`` is detached and ``dx_free = exp(next_log_scale) * direction``,
    both ``direction_head`` and ``scale_head`` (including through ``_NormalizeBackward``)
    receive exact, scale-invariant residual-descent gradients while the per-sample
    surrogate remains bounded in ``[-1, 1]``.

    Args:
        pool: Physics pool providing matrix-free ``pool.compute_grads(x) -> Tensor``.
        dx_free: Predicted free-vertex displacement ``[B, N, 3]`` (requires grad).
        next_log_scale: Predicted per-axis log step scale ``[B, 1, 3]``.
        g_next: Physical gradient ``[B, N, 3]`` evaluated at projected ``x_next``.
        x_next: Projected next vertex positions ``[B, N, 3]``.
        free_f: Free-vertex mask broadcastable to ``[B, N, 3]`` (typically ``[B, N, 1]``).
        fd_eps: Relative max-coordinate perturbation factor for central FD probes.
        pos_blowup_limit: Position infinity-norm guard matching ``batched.py``.

    Returns:
        ``(loss, valid_mask)`` where ``loss`` is a scalar tensor (or ``None`` if no
        slot is valid) and ``valid_mask`` is a ``[B]`` boolean tensor.
    """
    if fd_eps <= 0.0 or not torch.isfinite(torch.tensor(fd_eps, dtype=torch.float64)):
        raise ValueError(f"fd_eps must be positive and finite, got {fd_eps!r}")
    if pos_blowup_limit <= 0.0:
        raise ValueError(f"pos_blowup_limit must be positive, got {pos_blowup_limit!r}")
    if dx_free.ndim != 3 or dx_free.shape[-1] != 3:
        raise ValueError(f"dx_free must have shape [B, N, 3], got {tuple(dx_free.shape)}")

    work_dtype = torch.promote_types(dx_free.dtype, torch.float32)

    with torch.no_grad():
        free_mask = free_f.detach()
        if free_mask.ndim == 2:
            free_mask = free_mask.unsqueeze(-1)
        free_mask = free_mask.to(device=dx_free.device, dtype=work_dtype)
        free_expanded = free_mask.expand_as(g_next)
        finite_mask = torch.isfinite(free_mask).all(dim=(1, 2))
        free_bool = (free_expanded > 0.0) & torch.isfinite(free_expanded)
        n_free_dofs_raw = torch.where(
            free_bool, free_expanded, torch.zeros_like(free_expanded)
        ).sum(dim=(1, 2))
        has_free = finite_mask & (n_free_dofs_raw > 0.0)

        g_det = g_next.detach().to(dtype=work_dtype)
        x_det = x_next.detach().to(dtype=work_dtype)
        dx_det = dx_free.detach().to(dtype=work_dtype)
        ls_det = next_log_scale.detach().to(dtype=work_dtype)

        # Mask via torch.where so NaNs on pinned vertices cannot poison free DOFs.
        g_free = torch.where(free_bool, g_det * free_expanded, torch.zeros_like(g_det))
        dx_det_free = torch.where(free_bool, dx_det * free_expanded, torch.zeros_like(dx_det))

        finite_g = torch.isfinite(g_free).all(dim=(1, 2))
        finite_dx = torch.isfinite(dx_det).all(dim=(1, 2))
        finite_ls = torch.isfinite(ls_det).all(dim=(1, 2))
        scale_exp = ls_det.exp()
        scale_mag = scale_exp.mean(dim=(1, 2))
        finite_scale = torch.isfinite(scale_exp).all(dim=(1, 2)) & torch.isfinite(scale_mag)
        finite_x = torch.isfinite(x_det).all(dim=(1, 2)) & (
            x_det.abs().amax(dim=(1, 2)) < pos_blowup_limit
        )

        g_free_safe = torch.where(finite_g.view(-1, 1, 1), g_free, torch.zeros_like(g_free))
        g_norm, u_unit = _safe_norm_and_unit(g_free_safe)

        pre_valid = (
            has_free
            & finite_g
            & finite_dx
            & finite_ls
            & finite_scale
            & finite_x
            & torch.isfinite(g_norm)
            & (g_norm > _MIN_NORM)
        )
        if not bool(pre_valid.any()):
            return None, pre_valid

        # Keep finite invalid slots intact to avoid collapsing meshes; zero non-finite slots.
        x_safe = torch.where(finite_x.view(-1, 1, 1), x_det, torch.zeros_like(x_det))
        u_safe = torch.where(pre_valid.view(-1, 1, 1), u_unit, torch.zeros_like(u_unit))

        # Scale perturbation per slot so max coordinate move is fd_eps * max(||x_free||_inf, 1).
        x_free_inf = torch.where(free_bool, x_safe.abs(), torch.zeros_like(x_safe)).amax(dim=(1, 2))
        x_scale = x_free_inf.clamp_min(1.0)
        u_inf = u_safe.abs().amax(dim=(1, 2)).clamp_min(_MIN_NORM)
        eps = torch.where(
            pre_valid, (float(fd_eps) * x_scale) / u_inf, torch.zeros_like(x_scale)
        )
        delta = eps.view(-1, 1, 1) * u_safe

        probe_dtype = x_next.dtype
        x_plus = (x_safe + delta).to(dtype=probe_dtype)
        x_minus = (x_safe - delta).to(dtype=probe_dtype)

        # Exactly two extra detached matrix-free physical gradient probes.
        g_plus = pool.compute_grads(x_plus).detach().to(dtype=work_dtype)
        g_minus = pool.compute_grads(x_minus).detach().to(dtype=work_dtype)

        g_plus_free = torch.where(free_bool, g_plus * free_expanded, torch.zeros_like(g_plus))
        g_minus_free = torch.where(free_bool, g_minus * free_expanded, torch.zeros_like(g_minus))
        dg_free = g_plus_free - g_minus_free

        finite_probes = (
            torch.isfinite(g_plus_free).all(dim=(1, 2))
            & torch.isfinite(g_minus_free).all(dim=(1, 2))
            & torch.isfinite(dg_free).all(dim=(1, 2))
        )
        probe_ok = pre_valid & finite_probes
        dg_safe = torch.where(probe_ok.view(-1, 1, 1), dg_free, torch.zeros_like(dg_free))
        dg_norm, hv_unit = _safe_norm_and_unit(dg_safe)

        two_eps = (2.0 * eps).clamp_min(_MIN_NORM)
        hv_norm = dg_norm / two_eps
        hv_valid = (
            probe_ok
            & torch.isfinite(dg_norm)
            & torch.isfinite(hv_norm)
            & (dg_norm > _MIN_NORM * g_norm)
            & (hv_norm > _MIN_NORM)
        )

        n_free_dofs = n_free_dofs_raw.clamp_min(1.0)
        dx_safe = torch.where(hv_valid.view(-1, 1, 1), dx_det_free, torch.zeros_like(dx_det_free))
        dx_norm, _ = _safe_norm_and_unit(dx_safe)
        ref_mag = n_free_dofs.sqrt() * scale_mag.clamp_min(_MIN_NORM)
        denom = torch.maximum(ref_mag, dx_norm).clamp_min(_MIN_NORM)

        dot_check = (hv_unit * dx_safe).sum(dim=(1, 2))
        per_sample_check = dot_check / denom
        valid = (
            hv_valid
            & torch.isfinite(denom)
            & torch.isfinite(per_sample_check)
            & (per_sample_check.abs() < _MAX_ABS_LOSS)
        )
        if not bool(valid.any()):
            return None, valid

    # Attach autograd only to valid slots so invalid/NaN slots receive exact zero grad.
    dx_valid = dx_free[valid].to(dtype=work_dtype)
    dot = (hv_unit[valid] * dx_valid).sum(dim=(1, 2))
    per_sample = dot / denom[valid]
    return per_sample.mean(), valid


__all__ = [
    "DEFAULT_FD_EPS",
    "POS_BLOWUP_LIMIT",
    "compute_residual_loss",
]
