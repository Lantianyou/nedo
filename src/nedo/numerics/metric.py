"""Exact FP64 O(N) SPD Local Metric Operator M_loc^{-1/2} and 3x3 Gradient Preconditioning."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .sym3 import solve_sym3x3 as solve_sym3x3_blocks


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
    """Unpack compact symmetric 3x3 blocks ``(N, 6) -> (N, 3, 3)`` float64.

    Sanitizes non-finite diagonal entries ``(h00, h11, h22)`` to ``1.0`` and non-finite
    off-diagonal entries ``(h01, h02, h12)`` to ``0.0`` (yielding clean ``I_3``, matching the
    fused Warp local-metric kernel) while clamping finite entries to ``[-1e12, 1e12]``.
    """
    h = hessian6.detach().to(dtype=torch.float64)
    n = int(h.shape[0])
    diag_raw = h[:, :3]
    off_raw = h[:, 3:6]
    diag = torch.where(torch.isfinite(diag_raw), diag_raw.clamp(-1e12, 1e12), torch.ones_like(diag_raw))
    off = torch.where(torch.isfinite(off_raw), off_raw.clamp(-1e12, 1e12), torch.zeros_like(off_raw))
    h33 = torch.empty((n, 3, 3), dtype=torch.float64, device=h.device)
    h33[:, 0, 0] = diag[:, 0]
    h33[:, 1, 1] = diag[:, 1]
    h33[:, 2, 2] = diag[:, 2]
    h33[:, 0, 1] = off[:, 0]
    h33[:, 1, 0] = off[:, 0]
    h33[:, 0, 2] = off[:, 1]
    h33[:, 2, 0] = off[:, 1]
    h33[:, 1, 2] = off[:, 2]
    h33[:, 2, 1] = off[:, 2]
    return h33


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
        from ..kernels.dispatch import build_local_metric_f64_fused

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
    """Differentiable FP64 batched 3x3 matvec: ``(N, 3, 3) @ (N, 3) -> (N, 3)`` float64."""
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


def _eigh3x3_jacobi_batched(mat: torch.Tensor, sweeps: int = 5) -> tuple[torch.Tensor, torch.Tensor]:
    """cuSOLVER-free batched symmetric 3x3 eigendecomposition via cyclic Jacobi.

    Handles arbitrarily large vertex batches (N > 65535 where cuSOLVER batched syev can fail)
    and never raises CUDA linear-algebra exceptions on degenerate blocks.
    """
    a = 0.5 * (mat + mat.transpose(-1, -2)).clone()
    n = a.shape[0]
    v = torch.eye(3, dtype=a.dtype, device=a.device).unsqueeze(0).expand(n, 3, 3).clone()
    for _ in range(sweeps):
        for p, q in ((0, 1), (0, 2), (1, 2)):
            apq = a[:, p, q]
            app = a[:, p, p]
            aqq = a[:, q, q]
            rot = apq.abs() > 1e-30 * (app.abs() + aqq.abs() + 1e-30)
            tau = (aqq - app) / (2.0 * torch.where(rot, apq, torch.ones_like(apq)))
            sign_t = torch.where(tau >= 0.0, 1.0, -1.0)
            t = torch.where(rot, sign_t / (tau.abs() + torch.sqrt(1.0 + tau * tau)), torch.zeros_like(tau))
            c = torch.rsqrt(1.0 + t * t)
            s = t * c

            r = 3 - p - q
            arp = a[:, r, p].clone()
            arq = a[:, r, q].clone()
            new_app = c * c * app - 2.0 * s * c * apq + s * s * aqq
            new_aqq = s * s * app + 2.0 * s * c * apq + c * c * aqq
            new_arp = c * arp - s * arq
            new_arq = s * arp + c * arq
            a[:, p, p] = new_app
            a[:, q, q] = new_aqq
            a[:, p, q] = 0.0
            a[:, q, p] = 0.0
            a[:, r, p] = new_arp
            a[:, p, r] = new_arp
            a[:, r, q] = new_arq
            a[:, q, r] = new_arq

            vp = v[:, :, p].clone()
            vq = v[:, :, q].clone()
            v[:, :, p] = c[:, None] * vp - s[:, None] * vq
            v[:, :, q] = s[:, None] * vp + c[:, None] * vq
    evals = torch.diagonal(a, dim1=-2, dim2=-1)
    return evals, v


@torch.no_grad()
def precond_grad_sym3x3(
    grad: torch.Tensor,
    hess6: torch.Tensor,
    alpha: float,
    *,
    pinned: torch.Tensor | None = None,
    eig_floor: float = 1e-6,
) -> torch.Tensor:
    """Apply detached O(3)-equivariant anisotropic 3x3 block-diagonal preconditioner ``H_i^{-alpha} g_i``.

    Unlike scalar trace preconditioning ``(tr(H_i)/3)^{-alpha}``, which crushes tangential friction
    and bending gradients by 100x-1000x whenever an IPC normal barrier spike (``lambda_n ~ 1e6``)
    engages on a contact vertex, anisotropic 3x3 eigenspace preconditioning damps only the stiff
    contact-normal eigenvalue while preserving tangential stick-slip supervision in the exact
    local energy metric ``||H_i^{-1/2} g_i||_2^2 = g_i^T H_i^{-1} g_i``.
    """
    if alpha <= 0.0:
        return grad.masked_fill(pinned[:, None], 0.0) if pinned is not None else grad
    g_d = grad.detach().double()
    if pinned is not None:
        g_d = g_d.masked_fill(pinned[:, None], 0.0)
    h6 = hess6.detach().double()
    h6_ok = torch.isfinite(h6).all(dim=-1)
    n = h6.shape[0]
    h_mat = torch.zeros((n, 3, 3), dtype=torch.float64, device=h6.device)
    h_mat[:, 0, 0] = torch.where(h6_ok, h6[:, 0], torch.ones_like(h6[:, 0]))
    h_mat[:, 1, 1] = torch.where(h6_ok, h6[:, 1], torch.ones_like(h6[:, 1]))
    h_mat[:, 2, 2] = torch.where(h6_ok, h6[:, 2], torch.ones_like(h6[:, 2]))
    h_mat[:, 0, 1] = torch.where(h6_ok, h6[:, 3], torch.zeros_like(h6[:, 3]))
    h_mat[:, 1, 0] = h_mat[:, 0, 1]
    h_mat[:, 0, 2] = torch.where(h6_ok, h6[:, 4], torch.zeros_like(h6[:, 4]))
    h_mat[:, 2, 0] = h_mat[:, 0, 2]
    h_mat[:, 1, 2] = torch.where(h6_ok, h6[:, 5], torch.zeros_like(h6[:, 5]))
    h_mat[:, 2, 1] = h_mat[:, 1, 2]

    evals, evecs = _eigh3x3_jacobi_batched(h_mat, sweeps=5)
    ev_safe = evals.clamp_min(float(eig_floor))
    scale = ev_safe.pow(-float(alpha))
    g_eig = torch.bmm(evecs.transpose(1, 2), g_d.unsqueeze(-1)).squeeze(-1)
    out = torch.bmm(evecs, (g_eig * scale).unsqueeze(-1)).squeeze(-1)
    out = torch.where(torch.isfinite(out) & h6_ok[:, None], out, g_d)
    if pinned is not None:
        out = out.masked_fill(pinned[:, None], 0.0)
    return out.to(grad.dtype)


@torch.no_grad()
def precond_grad_scalar(
    grad: torch.Tensor,
    hess6: torch.Tensor,
    alpha: float,
    *,
    pinned: torch.Tensor | None = None,
    diag_floor: float = 1e-6,
) -> torch.Tensor:
    """Apply detached isotropic scalar diagonal Hessian preconditioner ``(tr(H_i)/3)^{-alpha} g_i``."""
    if alpha <= 0.0:
        return grad.masked_fill(pinned[:, None], 0.0) if pinned is not None else grad
    h_diag = ((hess6[:, 0].abs() + hess6[:, 1].abs() + hess6[:, 2].abs()) / 3.0).clamp_min(float(diag_floor))
    scale = (h_diag + float(diag_floor)).pow(-float(alpha))
    out = grad.detach() * scale[:, None]
    out = torch.where(torch.isfinite(out), out, grad.detach())
    if pinned is not None:
        out = out.masked_fill(pinned[:, None], 0.0)
    return out.to(grad.dtype)


@torch.no_grad()
def precond_grad_for_mode(
    grad: torch.Tensor,
    hess6: torch.Tensor | None,
    loss_mode: str,
    *,
    pinned: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dispatch gradient preconditioning for ``global`` / scalar / 3x3 ``loss_mode`` values."""
    if loss_mode == "global" or hess6 is None:
        return grad
    if loss_mode == "precond_h025":
        return precond_grad_scalar(grad, hess6, 0.25, pinned=pinned)
    if loss_mode == "precond_h050":
        return precond_grad_scalar(grad, hess6, 0.50, pinned=pinned)
    if loss_mode == "precond_3x3_h025":
        return precond_grad_sym3x3(grad, hess6, 0.25, pinned=pinned)
    return precond_grad_sym3x3(grad, hess6, 0.50, pinned=pinned)


__all__ = [
    "LocalMetric64",
    "_eigh3x3_jacobi_batched",
    "apply_3x3_f64",
    "build_local_metric_f64",
    "free_rms_f64",
    "precond_grad_for_mode",
    "precond_grad_scalar",
    "precond_grad_sym3x3",
    "solve_sym3x3_blocks",
    "unpack_sym3x3_f64",
]
