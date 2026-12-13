"""Exact FP64 O(N) SPD Local Metric Operator M_loc^{-1/2} (frozen in backward per Wave-1 V5)."""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class LocalMetric64:
    """Per-vertex SPD 3x3 local metric factors in FP64 (always detached / frozen in backward)."""

    m_spd: torch.Tensor       # (N, 3, 3) float64
    m_inv_sqrt: torch.Tensor  # (N, 3, 3) float64
    m_sqrt: torch.Tensor      # (N, 3, 3) float64
    m_inv: torch.Tensor       # (N, 3, 3) float64
    h_trace: torch.Tensor     # (N,) float64
    evals: torch.Tensor       # (N, 3) float64 ascending
    aniso: torch.Tensor       # (N,) float64


def unpack_sym3x3_f64(hessian6: torch.Tensor) -> torch.Tensor:
    """Unpack compact symmetric 3x3 blocks (N, 6) -> (N, 3, 3) float64."""
    h = hessian6.detach().to(dtype=torch.float64)
    n = int(h.shape[0])
    h33 = torch.empty((n, 3, 3), dtype=torch.float64, device=h.device)
    h33[:, 0, 0] = h[:, 0]
    h33[:, 1, 1] = h[:, 1]
    h33[:, 2, 2] = h[:, 2]
    h33[:, 0, 1] = h[:, 3]
    h33[:, 1, 0] = h[:, 3]
    h33[:, 0, 2] = h[:, 4]
    h33[:, 2, 0] = h[:, 4]
    h33[:, 1, 2] = h[:, 5]
    h33[:, 2, 1] = h[:, 5]
    return torch.nan_to_num(h33, nan=1.0, posinf=1e12, neginf=-1e12)


@torch.no_grad()
def build_local_metric_f64(
    hessian6: torch.Tensor,
    inertia_diag: torch.Tensor | None = None,
    *,
    pinned: torch.Tensor | None = None,
    reg_rel: float = 1e-6,
    eps: float = 1e-12,
    use_fused: bool = True,
) -> LocalMetric64:
    """Build exact FP64 SPD M_loc, M_loc^{-1/2}, M_loc^{1/2}, M_loc^{-1} (frozen in backward).

    Uses single-launch zero-cuSOLVER fused Warp FP64 Jacobi on CUDA when ``use_fused=True``.
    """
    if use_fused and hessian6.device.type == "cuda":
        from .kernels import build_local_metric_f64_fused

        return build_local_metric_f64_fused(
            hessian6,
            inertia_diag,
            pinned=pinned,
            reg_rel=reg_rel,
            eps=eps,
        )

    h33 = unpack_sym3x3_f64(hessian6)
    if pinned is not None and bool(pinned.any()):
        eye3 = torch.eye(3, dtype=torch.float64, device=h33.device)
        h33 = torch.where(pinned[:, None, None], eye3[None], h33)

    h_sym = 0.5 * (h33 + h33.transpose(-1, -2))
    h_tr = ((h_sym[:, 0, 0].abs() + h_sym[:, 1, 1].abs() + h_sym[:, 2, 2].abs()) / 3.0).clamp_min(eps)
    evals_raw, evecs = torch.linalg.eigh(h_sym)

    floor = (reg_rel * h_tr).clamp_min(eps)
    if inertia_diag is not None:
        m_d = inertia_diag.detach().to(device=h33.device, dtype=torch.float64).clamp_min(0.0)
        floor = torch.maximum(floor, 0.25 * m_d)
    evals = torch.maximum(evals_raw, floor[:, None])

    inv_sqrt_ev = evals.rsqrt()
    sqrt_ev = evals.sqrt()
    inv_ev = 1.0 / evals

    qt = evecs.transpose(-1, -2)
    m_spd = torch.bmm(evecs * evals[:, None, :], qt)
    m_inv_sqrt = torch.bmm(evecs * inv_sqrt_ev[:, None, :], qt)
    m_sqrt = torch.bmm(evecs * sqrt_ev[:, None, :], qt)
    m_inv = torch.bmm(evecs * inv_ev[:, None, :], qt)

    m_spd = 0.5 * (m_spd + m_spd.transpose(-1, -2))
    m_inv_sqrt = 0.5 * (m_inv_sqrt + m_inv_sqrt.transpose(-1, -2))
    m_sqrt = 0.5 * (m_sqrt + m_sqrt.transpose(-1, -2))
    m_inv = 0.5 * (m_inv + m_inv.transpose(-1, -2))

    tr_mean = (evals.sum(dim=-1) / 3.0).clamp_min(eps)
    aniso = ((evals / tr_mean[:, None]).square().mean(dim=-1) - 1.0).clamp_min(0.0)

    return LocalMetric64(
        m_spd=m_spd,
        m_inv_sqrt=m_inv_sqrt,
        m_sqrt=m_sqrt,
        m_inv=m_inv,
        h_trace=tr_mean,
        evals=evals,
        aniso=aniso,
    )


def apply_3x3_f64(mat33: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Differentiable FP64 batched 3x3 matvec: `(N, 3, 3) @ (N, 3) -> (N, 3)` float64."""
    return torch.bmm(mat33, vec.to(dtype=torch.float64).unsqueeze(-1)).squeeze(-1)


def free_rms_f64(vec: torch.Tensor, pinned: torch.Tensor, floor: float = 1e-18) -> torch.Tensor:
    """Overflow/underflow-safe RMS over free DOFs in FP64."""
    free_m = (~pinned)[:, None]
    v = vec.to(dtype=torch.float64).masked_fill(~free_m, 0.0)
    peak = v.abs().amax().clamp_min(0.0)
    scaled = v / torch.where(peak > 0.0, peak, torch.ones_like(peak))
    denom = ((~pinned).to(dtype=torch.float64).sum() * 3.0).clamp_min(1.0)
    rms = peak * (scaled.square().sum() / denom).clamp_min(0.0).sqrt()
    return rms.clamp_min(floor)
