"""Batched symmetric 3x3 (and small symmetric) linear algebra in torch.

Packing convention everywhere: ``(..., 6)`` as ``(xx, yy, zz, xy, xz, yz)``.

Each routine is a verbatim copy of a frozen implementation inside the exam import closure; the
parity suite (``tests/test_numerics_parity.py``) asserts bitwise equality against it:

=========================  ==============================================================
canonical                  frozen original(s)
=========================  ==============================================================
``solve_sym3x3``           ``physics.abd.math.solve_sym3x3_blocks``,
                           ``energy.tet_hessian.solve_sym3x3``
``solve_sym3x3_fallback``  ``nn.multigrid._solve_sym3x3_f64`` (torch) and
                           ``nn.fused.batched_hoi`` / :mod:`nedo.numerics.warp_sym3` (Warp)
``eigh3x3_jacobi``         ``nn.sa_amg._eigh3x3_jacobi``
``eigh_sym_jacobi``        ``nn.sa_amg._eigh_sym_jacobi``
=========================  ==============================================================
"""

from __future__ import annotations

import torch


def pack_sym3x3(m: torch.Tensor) -> torch.Tensor:
    """Pack symmetric ``(..., 3, 3)`` matrices into ``(..., 6)`` as ``(xx, yy, zz, xy, xz, yz)``."""
    return torch.stack(
        (m[..., 0, 0], m[..., 1, 1], m[..., 2, 2], m[..., 0, 1], m[..., 0, 2], m[..., 1, 2]),
        dim=-1,
    )


def unpack_sym3x3(h6: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`pack_sym3x3`."""
    xx, yy, zz, xy, xz, yz = h6.unbind(-1)
    row0 = torch.stack((xx, xy, xz), dim=-1)
    row1 = torch.stack((xy, yy, yz), dim=-1)
    row2 = torch.stack((xz, yz, zz), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


def solve_sym3x3(h6: torch.Tensor, rhs: torch.Tensor, eps: float = 1e-12, reg_rel: float = 1e-6) -> torch.Tensor:
    """Closed-form batched solve of SPD 3x3 blocks ``H @ x = rhs`` (scale-normalised cofactors).

    Each block is divided by its mean diagonal before forming cofactors/determinant so stiff blocks
    (H ~ 1e13..1e30) never overflow float32. The effective system is
    ``(H + (reg_rel * scale + eps) I) x = rhs`` with ``scale = max(mean(diag H), eps)``; pass
    ``reg_rel=0.0`` for an (almost) exact solve. Intended for SPD input: the determinant is clamped to
    ``>= 1e-18`` (normalised units), so indefinite blocks silently return garbage rather than raising.
    """
    a0, b0, c0 = h6[..., 0], h6[..., 1], h6[..., 2]
    d0, e0, f0 = h6[..., 3], h6[..., 4], h6[..., 5]  # xy, xz, yz

    scale = ((a0 + b0 + c0) / 3.0).clamp_min(eps)
    inv_scale = 1.0 / scale
    reg = reg_rel + eps * inv_scale
    a = a0 * inv_scale + reg
    b = b0 * inv_scale + reg
    c = c0 * inv_scale + reg
    d = d0 * inv_scale
    e = e0 * inv_scale
    f = f0 * inv_scale

    c00 = b * c - f * f
    c01 = e * f - d * c
    c02 = d * f - b * e
    c11 = a * c - e * e
    c12 = d * e - a * f
    c22 = a * b - d * d

    det = (a * c00 + d * c01 + e * c02).clamp_min(1e-18)
    inv_det_scale = inv_scale / det

    rx, ry, rz = rhs[..., 0], rhs[..., 1], rhs[..., 2]
    return torch.stack(
        (
            (c00 * rx + c01 * ry + c02 * rz) * inv_det_scale,
            (c01 * rx + c11 * ry + c12 * rz) * inv_det_scale,
            (c02 * rx + c12 * ry + c22 * rz) * inv_det_scale,
        ),
        dim=-1,
    )


def solve_sym3x3_fallback(h6: torch.Tensor, rhs: torch.Tensor, eps: float = 1e-9, reg_rel: float = 1e-4) -> torch.Tensor:
    """Regularised symmetric 3x3 solve with a diagonal fallback for near-singular/indefinite blocks.

    Solves ``(H + reg I) x = rhs`` with ``reg = max(reg_rel * mean(|diag H|), eps)`` via unnormalised
    cofactors; when ``det <= 1e-12 * |prod(diag)|`` it falls back to ``x_i = rhs_i / max(|H_ii + reg|, eps)``.
    Zero host syncs (CUDA-graph safe). Same arithmetic as :func:`nedo.numerics.warp_sym3.solve_sym3x3_f64_wp`.
    """
    h00 = h6[..., 0]
    h11 = h6[..., 1]
    h22 = h6[..., 2]
    h01 = h6[..., 3]
    h02 = h6[..., 4]
    h12 = h6[..., 5]
    tr = (h00.abs() + h11.abs() + h22.abs()) / 3.0
    reg = (reg_rel * tr).clamp_min(eps)
    a00 = h00 + reg
    a11 = h11 + reg
    a22 = h22 + reg
    c00 = a11 * a22 - h12 * h12
    c01 = h02 * h12 - h01 * a22
    c02 = h01 * h12 - h02 * a11
    c11 = a00 * a22 - h02 * h02
    c12 = h01 * h02 - a00 * h12
    c22 = a00 * a11 - h01 * h01
    det = a00 * c00 + h01 * c01 + h02 * c02
    det_scale = (a00 * a11 * a22).abs().clamp_min(1e-30)
    safe = det > 1e-12 * det_scale
    inv_det = torch.where(safe, 1.0 / torch.where(safe, det, torch.ones_like(det)), torch.zeros_like(det))
    r0, r1, r2 = rhs[..., 0], rhs[..., 1], rhs[..., 2]
    x0 = (c00 * r0 + c01 * r1 + c02 * r2) * inv_det
    x1 = (c01 * r0 + c11 * r1 + c12 * r2) * inv_det
    x2 = (c02 * r0 + c12 * r1 + c22 * r2) * inv_det
    fb0 = r0 / a00.abs().clamp_min(eps)
    fb1 = r1 / a11.abs().clamp_min(eps)
    fb2 = r2 / a22.abs().clamp_min(eps)
    return torch.stack(
        (
            torch.where(safe, x0, fb0),
            torch.where(safe, x1, fb1),
            torch.where(safe, x2, fb2),
        ),
        dim=-1,
    )


def eigh3x3_jacobi(mat: torch.Tensor, sweeps: int = 6) -> tuple[torch.Tensor, torch.Tensor]:
    """CUDA-graph-safe batched symmetric 3x3 eigendecomposition via cyclic Jacobi (ascending evals).

    Input ``mat`` has shape ``(..., 3, 3)`` (symmetrised internally). Returns
    ``(evals (..., 3), evecs (..., 3, 3))`` with unit eigenvector columns, like ``torch.linalg.eigh``.
    """
    orig_shape = mat.shape[:-2]
    a = 0.5 * (mat + mat.transpose(-1, -2)).reshape(-1, 3, 3).clone()
    n = a.shape[0]
    v = torch.eye(3, dtype=a.dtype, device=a.device).unsqueeze(0).expand(n, 3, 3).clone()
    pairs = ((0, 1), (0, 2), (1, 2))
    for _ in range(sweeps):
        for p, q in pairs:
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
    order = torch.argsort(evals, dim=-1)
    evals = torch.gather(evals, -1, order)
    evecs = torch.gather(v, -1, order[:, None, :].expand(-1, 3, -1))
    return evals.reshape(*orig_shape, 3), evecs.reshape(*orig_shape, 3, 3)


def eigh_sym_jacobi(mat: torch.Tensor, sweeps: int = 6) -> tuple[torch.Tensor, torch.Tensor]:
    """CUDA-graph-safe batched cyclic Jacobi eigensolver for small symmetric ``(B, D, D)`` matrices.

    Eigenvalues are returned in Jacobi order (**not** sorted), matching ``nn.sa_amg._eigh_sym_jacobi``.
    """
    a = 0.5 * (mat + mat.transpose(-1, -2))
    b, d, _ = a.shape
    v = torch.eye(d, dtype=a.dtype, device=a.device).unsqueeze(0).expand(b, d, d).clone()
    for _ in range(sweeps):
        for p in range(d - 1):
            for q in range(p + 1, d):
                apq = a[:, p, q].clone()
                app = a[:, p, p].clone()
                aqq = a[:, q, q].clone()
                need = apq.abs() > 1e-15 * (app.abs() + aqq.abs()).clamp_min(1e-30)
                tau = (aqq - app) / (2.0 * torch.where(need, apq, torch.ones_like(apq)))
                t = torch.where(
                    tau >= 0.0,
                    1.0 / (tau + torch.sqrt(1.0 + tau * tau)),
                    -1.0 / (-tau + torch.sqrt(1.0 + tau * tau)),
                )
                t = torch.where(need, t, torch.zeros_like(t))
                c = torch.rsqrt(1.0 + t * t)
                s = t * c
                rp = a[:, :, p].clone()
                rq = a[:, :, q].clone()
                new_rp = c[:, None] * rp - s[:, None] * rq
                new_rq = s[:, None] * rp + c[:, None] * rq
                a[:, :, p] = new_rp
                a[:, :, q] = new_rq
                a[:, p, :] = new_rp
                a[:, q, :] = new_rq
                a[:, p, p] = c * c * app - 2.0 * s * c * apq + s * s * aqq
                a[:, q, q] = s * s * app + 2.0 * s * c * apq + c * c * aqq
                a[:, p, q] = 0.0
                a[:, q, p] = 0.0
                vp = v[:, :, p].clone()
                vq = v[:, :, q].clone()
                v[:, :, p] = c[:, None] * vp - s[:, None] * vq
                v[:, :, q] = s[:, None] * vp + c[:, None] * vq
    evals = torch.diagonal(a, dim1=-2, dim2=-1)
    return evals, v
