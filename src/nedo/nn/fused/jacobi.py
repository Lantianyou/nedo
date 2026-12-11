"""Single-block Triton cyclic Jacobi eigensolver for small symmetric float64 matrices (CUDA-Graph safe)."""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _jacobi_eigh_triton_kernel(
        A_ptr,
        B_ptr,
        VT_ptr,
        evals_ptr,
        evecs_ptr,
        p_ptr,
        q_ptr,
        M_REAL: tl.constexpr,
        M_EVEN: tl.constexpr,
        HALF: tl.constexpr,
        M_PAD: tl.constexpr,
        HALF_PAD: tl.constexpr,
        N_ROUNDS: tl.constexpr,
        MAX_SWEEPS: tl.constexpr,
    ):
        offs_m = tl.arange(0, M_PAD)
        offs_n = tl.arange(0, M_PAD)
        mask_real = (offs_m[:, None] < M_REAL) & (offs_n[None, :] < M_REAL)
        mask_even = (offs_m[:, None] < M_EVEN) & (offs_n[None, :] < M_EVEN)

        a_vals = tl.load(A_ptr + offs_m[:, None] * M_REAL + offs_n[None, :], mask=mask_real, other=0.0)
        tl.store(B_ptr + offs_m[:, None] * M_EVEN + offs_n[None, :], a_vals, mask=mask_even)
        eye_vals = tl.where(offs_m[:, None] == offs_n[None, :], 1.0, 0.0).to(tl.float64)
        tl.store(VT_ptr + offs_m[:, None] * M_EVEN + offs_n[None, :], eye_vals, mask=mask_even)
        tl.debug_barrier()

        is_off = (offs_m[:, None] != offs_n[None, :]) & mask_real
        max_diag = tl.max(tl.abs(tl.where(offs_m[:, None] == offs_n[None, :], a_vals, 0.0)))
        tol = 1e-12 * tl.maximum(max_diag, 1.0)
        init_off = tl.max(tl.abs(tl.where(is_off, a_vals, 0.0)))

        offs_h = tl.arange(0, HALF_PAD)
        mask_h = offs_h < HALF
        mask_hm = mask_h[:, None] & (offs_n[None, :] < M_EVEN)
        mask_mh = (offs_m[:, None] < M_EVEN) & mask_h[None, :]

        if init_off > 1e-30:
            done = 0
            for _sw in range(MAX_SWEEPS):
                if done == 0:
                    sweep_max_off = tl.full((), 0.0, tl.float64)
                    for r in range(N_ROUNDS):
                        p = tl.load(p_ptr + r * HALF + offs_h, mask=mask_h, other=0)
                        q = tl.load(q_ptr + r * HALF + offs_h, mask=mask_h, other=0)
                        apq = tl.load(B_ptr + p * M_EVEN + q, mask=mask_h, other=0.0)
                        round_max = tl.max(tl.abs(apq))
                        sweep_max_off = tl.maximum(sweep_max_off, round_max)
                        if round_max > 1e-30:
                            app = tl.load(B_ptr + p * M_EVEN + p, mask=mask_h, other=0.0)
                            aqq = tl.load(B_ptr + q * M_EVEN + q, mask=mask_h, other=0.0)
                            active = mask_h & (tl.abs(apq) > 1e-30)
                            safe_apq = tl.where(active, apq, 1.0)
                            tau = (aqq - app) / (2.0 * safe_apq)
                            sign_tau = tl.where(tau >= 0.0, 1.0, -1.0)
                            t = tl.where(active, sign_tau / (tl.abs(tau) + tl.sqrt(1.0 + tau * tau)), 0.0)
                            c = tl.rsqrt(1.0 + t * t)
                            s = t * c

                            # Left multiply: B <- G^T B on disjoint row pairs (p, q).
                            bp = tl.load(B_ptr + p[:, None] * M_EVEN + offs_n[None, :], mask=mask_hm, other=0.0)
                            bq = tl.load(B_ptr + q[:, None] * M_EVEN + offs_n[None, :], mask=mask_hm, other=0.0)
                            tl.store(B_ptr + p[:, None] * M_EVEN + offs_n[None, :], c[:, None] * bp - s[:, None] * bq, mask=mask_hm)
                            tl.store(B_ptr + q[:, None] * M_EVEN + offs_n[None, :], s[:, None] * bp + c[:, None] * bq, mask=mask_hm)
                            tl.debug_barrier()

                            # Right multiply: B <- B G on disjoint column pairs (p, q).
                            bcp = tl.load(B_ptr + offs_m[:, None] * M_EVEN + p[None, :], mask=mask_mh, other=0.0)
                            bcq = tl.load(B_ptr + offs_m[:, None] * M_EVEN + q[None, :], mask=mask_mh, other=0.0)
                            tl.store(B_ptr + offs_m[:, None] * M_EVEN + p[None, :], c[None, :] * bcp - s[None, :] * bcq, mask=mask_mh)
                            tl.store(B_ptr + offs_m[:, None] * M_EVEN + q[None, :], s[None, :] * bcp + c[None, :] * bcq, mask=mask_mh)

                            # Accumulate transposed eigenvectors VT <- G^T VT (coalesced row updates).
                            vp = tl.load(VT_ptr + p[:, None] * M_EVEN + offs_n[None, :], mask=mask_hm, other=0.0)
                            vq = tl.load(VT_ptr + q[:, None] * M_EVEN + offs_n[None, :], mask=mask_hm, other=0.0)
                            tl.store(VT_ptr + p[:, None] * M_EVEN + offs_n[None, :], c[:, None] * vp - s[:, None] * vq, mask=mask_hm)
                            tl.store(VT_ptr + q[:, None] * M_EVEN + offs_n[None, :], s[:, None] * vp + c[:, None] * vq, mask=mask_hm)
                            tl.debug_barrier()
                    if sweep_max_off <= tol:
                        done = 1

        mask_r = offs_m < M_REAL
        diag = tl.load(B_ptr + offs_m * M_EVEN + offs_m, mask=mask_r, other=0.0)
        tl.store(evals_ptr + offs_m, diag, mask=mask_r)
        # Transpose VT -> evecs so columns of evecs are eigenvectors matching evals.
        vt_vals = tl.load(VT_ptr + offs_m[:, None] * M_EVEN + offs_n[None, :], mask=mask_real, other=0.0)
        tl.store(evecs_ptr + offs_n[None, :] * M_REAL + offs_m[:, None], vt_vals, mask=mask_real)


def jacobi_eigh_triton(
    A: torch.Tensor,
    p_rounds: torch.Tensor,
    q_rounds: torch.Tensor,
    *,
    sweeps: int = 8,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Fused single-block Triton cyclic Jacobi eigensolver for small symmetric float64 CUDA matrices.

    Returns ``None`` if Triton is unavailable or the matrix falls outside the supported range
    (non-CUDA, non-float64, or ``m > 64``), allowing callers to fall back to PyTorch.
    """
    if not _HAS_TRITON or not A.is_cuda or A.dtype != torch.float64:
        return None
    m = int(A.shape[0])
    if m < 2 or m > 64:
        return None
    M_even = m + (m % 2)
    half = M_even // 2
    n_rounds = M_even - 1
    M_pad = triton.next_power_of_2(M_even)
    half_pad = triton.next_power_of_2(half)
    if M_even <= 8:
        num_warps = 1
    elif M_even <= 16:
        num_warps = 2
    elif M_even <= 32:
        num_warps = 4
    else:
        num_warps = 8

    A_c = A.contiguous()
    p_c = p_rounds.contiguous()
    q_c = q_rounds.contiguous()
    B = A_c.new_empty((M_even, M_even))
    VT = A_c.new_empty((M_even, M_even))
    evals = A_c.new_empty((m,))
    evecs = A_c.new_empty((m, m))

    _jacobi_eigh_triton_kernel[(1,)](
        A_c,
        B,
        VT,
        evals,
        evecs,
        p_c,
        q_c,
        M_REAL=m,
        M_EVEN=M_even,
        HALF=half,
        M_PAD=M_pad,
        HALF_PAD=half_pad,
        N_ROUNDS=n_rounds,
        MAX_SWEEPS=int(sweeps),
        num_warps=num_warps,
    )
    return evals, evecs
