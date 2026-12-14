"""Fused Warp & Triton GPU DSL kernels for NPCO (Neural Physics-Preconditioned Constrained Optimizer).

All kernels here are strictly zero-cuSOLVER and zero-host-sync so they execute natively inside
both static CUDA graphs and CUDA 12.6+ Conditional Graph IF child nodes:
  1. ``vnext_local_metric_f64_kernel``: Single-launch FP64 3x3 cyclic Jacobi producing
     ``(m_spd, m_inv_sqrt, m_sqrt, m_inv, h_trace, evals_asc, aniso)``.
  2. ``vnext_secant_4d_reduce_triton`` + ``vnext_secant_4d_anchored_solve_kernel`` +
     ``vnext_secant_4d_combine_kernel``: Block-reduced Triton + Warp 4D Scale-Anchored Secant
     micro-subspace (zero global FP64 atomic contention, zero cuSOLVER, exact 4x4 cyclic Jacobi
     eigenvalue shift for bitwise-consistent eager/fused parity).
  3. ``vnext_winning_body_plane_kernel``: Single-launch Warp winning separating-plane normal
     extraction over active ``body_contact`` planes ``(N, C, 3)``.
  4. ``vnext_escalation_predicate_kernel``: Zero-sync GPU Tier-1 escalation predicate with
     residual-floor stall guard, line-search shrink threshold, and extreme-conditioning trigger
     for CUDA 12.6 ``begin_capture_to_if_node``.
"""
from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl
import warp as wp

from ..warp_utils import device_from_torch, from_torch, warp_stream

_WP_INITED = False


def ensure_warp_init() -> None:
    global _WP_INITED
    if not _WP_INITED:
        wp.init()
        _WP_INITED = True


def launch_wp(kernel: Any, dim: int | tuple[int, ...], inputs: list[Any], device: torch.device) -> None:
    ensure_warp_init()
    dev = (
        torch.device("cuda", torch.cuda.current_device())
        if (device.type == "cuda" and device.index is None)
        else device
    )
    wp_inputs = [
        from_torch(x)
        if isinstance(x, torch.Tensor)
        else (wp.float64(x) if isinstance(x, float) else x)
        for x in inputs
    ]
    wp.launch(
        kernel,
        dim=dim,
        inputs=wp_inputs,
        device=device_from_torch(dev),
        stream=warp_stream(dev),
    )


# ---------------------------------------------------------------------------
# 1. Single-Launch FP64 Local Metric M_loc^{-1/2}, M_loc^{1/2}, M_loc^{-1}
# ---------------------------------------------------------------------------


@wp.kernel
def vnext_local_metric_f64_kernel(
    hess6: wp.array2d(dtype=wp.float32),
    inertia_diag: wp.array(dtype=wp.float32),
    pinned_u8: wp.array(dtype=wp.uint8),
    has_inertia: int,
    has_pinned: int,
    reg_rel: wp.float64,
    eps: wp.float64,
    m_spd: wp.array3d(dtype=wp.float64),
    m_inv_sqrt: wp.array3d(dtype=wp.float64),
    m_sqrt: wp.array3d(dtype=wp.float64),
    m_inv: wp.array3d(dtype=wp.float64),
    h_trace: wp.array(dtype=wp.float64),
    evals_out: wp.array2d(dtype=wp.float64),
    aniso_out: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    is_pin = int(0)
    if has_pinned != int(0):
        if pinned_u8[i] != wp.uint8(0):
            is_pin = int(1)

    a00 = wp.float64(1.0)
    a11 = wp.float64(1.0)
    a22 = wp.float64(1.0)
    a01 = wp.float64(0.0)
    a02 = wp.float64(0.0)
    a12 = wp.float64(0.0)

    if is_pin == int(0):
        a00 = wp.float64(hess6[i, 0])
        a11 = wp.float64(hess6[i, 1])
        a22 = wp.float64(hess6[i, 2])
        a01 = wp.float64(hess6[i, 3])
        a02 = wp.float64(hess6[i, 4])
        a12 = wp.float64(hess6[i, 5])
        # Sanitize NaN/Inf to match torch.nan_to_num(..., nan=1.0, posinf=1e12, neginf=-1e12)
        if wp.isnan(a00):
            a00 = wp.float64(1.0)
        if wp.isnan(a11):
            a11 = wp.float64(1.0)
        if wp.isnan(a22):
            a22 = wp.float64(1.0)
        if wp.isnan(a01):
            a01 = wp.float64(0.0)
        if wp.isnan(a02):
            a02 = wp.float64(0.0)
        if wp.isnan(a12):
            a12 = wp.float64(0.0)
        a00 = wp.clamp(a00, wp.float64(-1e12), wp.float64(1e12))
        a11 = wp.clamp(a11, wp.float64(-1e12), wp.float64(1e12))
        a22 = wp.clamp(a22, wp.float64(-1e12), wp.float64(1e12))
        a01 = wp.clamp(a01, wp.float64(-1e12), wp.float64(1e12))
        a02 = wp.clamp(a02, wp.float64(-1e12), wp.float64(1e12))
        a12 = wp.clamp(a12, wp.float64(-1e12), wp.float64(1e12))

    h_tr = (wp.abs(a00) + wp.abs(a11) + wp.abs(a22)) / wp.float64(3.0)
    if h_tr < eps:
        h_tr = eps

    floor = reg_rel * h_tr
    if floor < eps:
        floor = eps
    if has_inertia != int(0):
        m_d = wp.float64(inertia_diag[i])
        if m_d < wp.float64(0.0):
            m_d = wp.float64(0.0)
        if wp.float64(0.25) * m_d > floor:
            floor = wp.float64(0.25) * m_d

    # Exact FP64 3x3 symmetric cyclic Jacobi (8 sweeps -> <1e-15 accuracy)
    v00 = wp.float64(1.0)
    v01 = wp.float64(0.0)
    v02 = wp.float64(0.0)
    v10 = wp.float64(0.0)
    v11 = wp.float64(1.0)
    v12 = wp.float64(0.0)
    v20 = wp.float64(0.0)
    v21 = wp.float64(0.0)
    v22 = wp.float64(1.0)

    b00 = a00
    b11 = a11
    b22 = a22
    b01 = a01
    b02 = a02
    b12 = a12

    tol = wp.float64(1e-15) * h_tr
    for _ in range(8):
        if wp.abs(b01) > tol:
            tau = (b11 - b00) / (wp.float64(2.0) * b01)
            t = wp.float64(1.0) / (wp.abs(tau) + wp.sqrt(wp.float64(1.0) + tau * tau))
            if tau < wp.float64(0.0):
                t = -t
            c = wp.float64(1.0) / wp.sqrt(wp.float64(1.0) + t * t)
            s = t * c
            nb00 = c * c * b00 - wp.float64(2.0) * s * c * b01 + s * s * b11
            nb11 = s * s * b00 + wp.float64(2.0) * s * c * b01 + c * c * b11
            nb02 = c * b02 - s * b12
            nb12 = s * b02 + c * b12
            b00 = nb00
            b11 = nb11
            b01 = wp.float64(0.0)
            b02 = nb02
            b12 = nb12
            nv00 = c * v00 - s * v01
            nv01 = s * v00 + c * v01
            nv10 = c * v10 - s * v11
            nv11 = s * v10 + c * v11
            nv20 = c * v20 - s * v21
            nv21 = s * v20 + c * v21
            v00 = nv00
            v01 = nv01
            v10 = nv10
            v11 = nv11
            v20 = nv20
            v21 = nv21

        if wp.abs(b02) > tol:
            tau = (b22 - b00) / (wp.float64(2.0) * b02)
            t = wp.float64(1.0) / (wp.abs(tau) + wp.sqrt(wp.float64(1.0) + tau * tau))
            if tau < wp.float64(0.0):
                t = -t
            c = wp.float64(1.0) / wp.sqrt(wp.float64(1.0) + t * t)
            s = t * c
            nb00 = c * c * b00 - wp.float64(2.0) * s * c * b02 + s * s * b22
            nb22 = s * s * b00 + wp.float64(2.0) * s * c * b02 + c * c * b22
            nb01 = c * b01 - s * b12
            nb12 = s * b01 + c * b12
            b00 = nb00
            b22 = nb22
            b02 = wp.float64(0.0)
            b01 = nb01
            b12 = nb12
            nv00 = c * v00 - s * v02
            nv02 = s * v00 + c * v02
            nv10 = c * v10 - s * v12
            nv12 = s * v10 + c * v12
            nv20 = c * v20 - s * v22
            nv22 = s * v20 + c * v22
            v00 = nv00
            v02 = nv02
            v10 = nv10
            v12 = nv12
            v20 = nv20
            v22 = nv22

        if wp.abs(b12) > tol:
            tau = (b22 - b11) / (wp.float64(2.0) * b12)
            t = wp.float64(1.0) / (wp.abs(tau) + wp.sqrt(wp.float64(1.0) + tau * tau))
            if tau < wp.float64(0.0):
                t = -t
            c = wp.float64(1.0) / wp.sqrt(wp.float64(1.0) + t * t)
            s = t * c
            nb11 = c * c * b11 - wp.float64(2.0) * s * c * b12 + s * s * b22
            nb22 = s * s * b11 + wp.float64(2.0) * s * c * b12 + c * c * b22
            nb01 = c * b01 - s * b02
            nb02 = s * b01 + c * b02
            b11 = nb11
            b22 = nb22
            b12 = wp.float64(0.0)
            b01 = nb01
            b02 = nb02
            nv01 = c * v01 - s * v02
            nv02 = s * v01 + c * v02
            nv11 = c * v11 - s * v12
            nv12 = s * v11 + c * v12
            nv21 = c * v21 - s * v22
            nv22 = s * v21 + c * v22
            v01 = nv01
            v02 = nv02
            v11 = nv11
            v12 = nv12
            v21 = nv21
            v22 = nv22

    l0 = b00 if b00 > floor else floor
    l1 = b11 if b11 > floor else floor
    l2 = b22 if b22 > floor else floor

    sq0 = wp.sqrt(l0)
    sq1 = wp.sqrt(l1)
    sq2 = wp.sqrt(l2)

    is0 = wp.float64(1.0) / sq0
    is1 = wp.float64(1.0) / sq1
    is2 = wp.float64(1.0) / sq2

    inv0 = wp.float64(1.0) / l0
    inv1 = wp.float64(1.0) / l1
    inv2 = wp.float64(1.0) / l2

    # M_spd = V diag(l) V^T
    mp00 = v00 * v00 * l0 + v01 * v01 * l1 + v02 * v02 * l2
    mp11 = v10 * v10 * l0 + v11 * v11 * l1 + v12 * v12 * l2
    mp22 = v20 * v20 * l0 + v21 * v21 * l1 + v22 * v22 * l2
    mp01 = v00 * v10 * l0 + v01 * v11 * l1 + v02 * v12 * l2
    mp02 = v00 * v20 * l0 + v01 * v21 * l1 + v02 * v22 * l2
    mp12 = v10 * v20 * l0 + v11 * v21 * l1 + v12 * v22 * l2

    m_spd[i, 0, 0] = mp00
    m_spd[i, 1, 1] = mp11
    m_spd[i, 2, 2] = mp22
    m_spd[i, 0, 1] = mp01
    m_spd[i, 1, 0] = mp01
    m_spd[i, 0, 2] = mp02
    m_spd[i, 2, 0] = mp02
    m_spd[i, 1, 2] = mp12
    m_spd[i, 2, 1] = mp12

    # M_loc^{-1/2} = V diag(is) V^T
    ms00 = v00 * v00 * is0 + v01 * v01 * is1 + v02 * v02 * is2
    ms11 = v10 * v10 * is0 + v11 * v11 * is1 + v12 * v12 * is2
    ms22 = v20 * v20 * is0 + v21 * v21 * is1 + v22 * v22 * is2
    ms01 = v00 * v10 * is0 + v01 * v11 * is1 + v02 * v12 * is2
    ms02 = v00 * v20 * is0 + v01 * v21 * is1 + v02 * v22 * is2
    ms12 = v10 * v20 * is0 + v11 * v21 * is1 + v12 * v22 * is2

    m_inv_sqrt[i, 0, 0] = ms00
    m_inv_sqrt[i, 1, 1] = ms11
    m_inv_sqrt[i, 2, 2] = ms22
    m_inv_sqrt[i, 0, 1] = ms01
    m_inv_sqrt[i, 1, 0] = ms01
    m_inv_sqrt[i, 0, 2] = ms02
    m_inv_sqrt[i, 2, 0] = ms02
    m_inv_sqrt[i, 1, 2] = ms12
    m_inv_sqrt[i, 2, 1] = ms12

    # M_loc^{1/2} = V diag(sq) V^T
    mq00 = v00 * v00 * sq0 + v01 * v01 * sq1 + v02 * v02 * sq2
    mq11 = v10 * v10 * sq0 + v11 * v11 * sq1 + v12 * v12 * sq2
    mq22 = v20 * v20 * sq0 + v21 * v21 * sq1 + v22 * v22 * sq2
    mq01 = v00 * v10 * sq0 + v01 * v11 * sq1 + v02 * v12 * sq2
    mq02 = v00 * v20 * sq0 + v01 * v21 * sq1 + v02 * v22 * sq2
    mq12 = v10 * v20 * sq0 + v11 * v21 * sq1 + v12 * v22 * sq2

    m_sqrt[i, 0, 0] = mq00
    m_sqrt[i, 1, 1] = mq11
    m_sqrt[i, 2, 2] = mq22
    m_sqrt[i, 0, 1] = mq01
    m_sqrt[i, 1, 0] = mq01
    m_sqrt[i, 0, 2] = mq02
    m_sqrt[i, 2, 0] = mq02
    m_sqrt[i, 1, 2] = mq12
    m_sqrt[i, 2, 1] = mq12

    # M_loc^{-1} = V diag(inv) V^T
    mi00 = v00 * v00 * inv0 + v01 * v01 * inv1 + v02 * v02 * inv2
    mi11 = v10 * v10 * inv0 + v11 * v11 * inv1 + v12 * v12 * inv2
    mi22 = v20 * v20 * inv0 + v21 * v21 * inv1 + v22 * v22 * inv2
    mi01 = v00 * v10 * inv0 + v01 * v11 * inv1 + v02 * v12 * inv2
    mi02 = v00 * v20 * inv0 + v01 * v21 * inv1 + v02 * v22 * inv2
    mi12 = v10 * v20 * inv0 + v11 * v21 * inv1 + v12 * v22 * inv2

    m_inv[i, 0, 0] = mi00
    m_inv[i, 1, 1] = mi11
    m_inv[i, 2, 2] = mi22
    m_inv[i, 0, 1] = mi01
    m_inv[i, 1, 0] = mi01
    m_inv[i, 0, 2] = mi02
    m_inv[i, 2, 0] = mi02
    m_inv[i, 1, 2] = mi12
    m_inv[i, 2, 1] = mi12

    # Sort eigenvalues ascending (e0 <= e1 <= e2) to match torch.linalg.eigh
    e0 = l0
    e1 = l1
    e2 = l2
    if e0 > e1:
        tmp = e0
        e0 = e1
        e1 = tmp
    if e1 > e2:
        tmp = e1
        e1 = e2
        e2 = tmp
    if e0 > e1:
        tmp = e0
        e0 = e1
        e1 = tmp

    evals_out[i, 0] = e0
    evals_out[i, 1] = e1
    evals_out[i, 2] = e2

    tr_mean = (e0 + e1 + e2) / wp.float64(3.0)
    if tr_mean < eps:
        tr_mean = eps
    h_trace[i] = tr_mean
    r0 = e0 / tr_mean
    r1 = e1 / tr_mean
    r2 = e2 / tr_mean
    aniso = (r0 * r0 + r1 * r1 + r2 * r2) / wp.float64(3.0) - wp.float64(1.0)
    if aniso < wp.float64(0.0):
        aniso = wp.float64(0.0)
    aniso_out[i] = aniso


# ---------------------------------------------------------------------------
# 2. Block-Reduced Triton + Zero-cuSOLVER Warp 4D Scale-Anchored Secant
# ---------------------------------------------------------------------------


@triton.jit
def vnext_secant_4d_reduce_triton(
    V_ptr,        # (N, 3, 4) float64 contiguous: basis columns [z_fine, z_coarse, p_vcycle, s_prev]
    BV_ptr,       # (N, 3, 4) float64 contiguous: B_k @ V
    G_ptr,        # (N, 3)    float64 contiguous: gradient g
    PIN_ptr,      # (N,)      uint8 contiguous: 1 if pinned else 0
    PART_ptr,     # (num_blocks, 14) float64: [10 upper-tri Gram, 4 b = V^T g]
    N,
    BLOCK: tl.constexpr,
):
    """Block-reduced FP64 Gram (10 sym entries) + RHS (4 entries) with ZERO global atomics."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    pin = tl.load(PIN_ptr + offs, mask=mask, other=1)
    valid = mask & (pin == 0)
    vf = valid.to(tl.float64)

    # Accumulate across the 3 xyz coordinates in registers
    a00 = tl.zeros((BLOCK,), dtype=tl.float64)
    a01 = tl.zeros((BLOCK,), dtype=tl.float64)
    a02 = tl.zeros((BLOCK,), dtype=tl.float64)
    a03 = tl.zeros((BLOCK,), dtype=tl.float64)
    a11 = tl.zeros((BLOCK,), dtype=tl.float64)
    a12 = tl.zeros((BLOCK,), dtype=tl.float64)
    a13 = tl.zeros((BLOCK,), dtype=tl.float64)
    a22 = tl.zeros((BLOCK,), dtype=tl.float64)
    a23 = tl.zeros((BLOCK,), dtype=tl.float64)
    a33 = tl.zeros((BLOCK,), dtype=tl.float64)
    b0 = tl.zeros((BLOCK,), dtype=tl.float64)
    b1 = tl.zeros((BLOCK,), dtype=tl.float64)
    b2 = tl.zeros((BLOCK,), dtype=tl.float64)
    b3 = tl.zeros((BLOCK,), dtype=tl.float64)

    for c in tl.static_range(0, 3):
        base_v = offs * 12 + c * 4
        v0 = tl.load(V_ptr + base_v + 0, mask=valid, other=0.0) * vf
        v1 = tl.load(V_ptr + base_v + 1, mask=valid, other=0.0) * vf
        v2 = tl.load(V_ptr + base_v + 2, mask=valid, other=0.0) * vf
        v3 = tl.load(V_ptr + base_v + 3, mask=valid, other=0.0) * vf

        bv0 = tl.load(BV_ptr + base_v + 0, mask=valid, other=0.0) * vf
        bv1 = tl.load(BV_ptr + base_v + 1, mask=valid, other=0.0) * vf
        bv2 = tl.load(BV_ptr + base_v + 2, mask=valid, other=0.0) * vf
        bv3 = tl.load(BV_ptr + base_v + 3, mask=valid, other=0.0) * vf

        gc = tl.load(G_ptr + offs * 3 + c, mask=valid, other=0.0) * vf

        a00 += v0 * bv0
        a01 += 0.5 * (v0 * bv1 + v1 * bv0)
        a02 += 0.5 * (v0 * bv2 + v2 * bv0)
        a03 += 0.5 * (v0 * bv3 + v3 * bv0)
        a11 += v1 * bv1
        a12 += 0.5 * (v1 * bv2 + v2 * bv1)
        a13 += 0.5 * (v1 * bv3 + v3 * bv1)
        a22 += v2 * bv2
        a23 += 0.5 * (v2 * bv3 + v3 * bv2)
        a33 += v3 * bv3

        b0 += v0 * gc
        b1 += v1 * gc
        b2 += v2 * gc
        b3 += v3 * gc

    p_base = pid * 14
    tl.store(PART_ptr + p_base + 0, tl.sum(a00, axis=0))
    tl.store(PART_ptr + p_base + 1, tl.sum(a01, axis=0))
    tl.store(PART_ptr + p_base + 2, tl.sum(a02, axis=0))
    tl.store(PART_ptr + p_base + 3, tl.sum(a03, axis=0))
    tl.store(PART_ptr + p_base + 4, tl.sum(a11, axis=0))
    tl.store(PART_ptr + p_base + 5, tl.sum(a12, axis=0))
    tl.store(PART_ptr + p_base + 6, tl.sum(a13, axis=0))
    tl.store(PART_ptr + p_base + 7, tl.sum(a22, axis=0))
    tl.store(PART_ptr + p_base + 8, tl.sum(a23, axis=0))
    tl.store(PART_ptr + p_base + 9, tl.sum(a33, axis=0))
    tl.store(PART_ptr + p_base + 10, tl.sum(b0, axis=0))
    tl.store(PART_ptr + p_base + 11, tl.sum(b1, axis=0))
    tl.store(PART_ptr + p_base + 12, tl.sum(b2, axis=0))
    tl.store(PART_ptr + p_base + 13, tl.sum(b3, axis=0))


def launch_secant_4d_reduce_triton(
    v64: torch.Tensor,
    bv64: torch.Tensor,
    g64: torch.Tensor,
    pin_u8: torch.Tensor,
    partials: torch.Tensor,
    n: int,
    num_blocks: int,
    block_size: int,
) -> None:
    vnext_secant_4d_reduce_triton[(num_blocks,)](
        v64,
        bv64,
        g64,
        pin_u8,
        partials,
        n,
        BLOCK=block_size,
        num_warps=4,
    )


@wp.kernel
def vnext_secant_4d_anchored_solve_kernel(
    partials: wp.array2d(dtype=wp.float64),
    num_blocks: int,
    w_d: wp.float64,
    w_c: wp.float64,
    reg_eps: wp.float64,
    coeffs4: wp.array(dtype=wp.float64),
):
    """Single-thread FP64 reduction + exact 4x4 Jacobi SPD shift + single Cholesky solve.

    Matches eager ``solve_subspace_4d_anchored`` mathematically (0 cuSOLVER, 0 host sync).
    """
    a00 = wp.float64(0.0)
    a01 = wp.float64(0.0)
    a02 = wp.float64(0.0)
    a03 = wp.float64(0.0)
    a11 = wp.float64(0.0)
    a12 = wp.float64(0.0)
    a13 = wp.float64(0.0)
    a22 = wp.float64(0.0)
    a23 = wp.float64(0.0)
    a33 = wp.float64(0.0)
    b0 = wp.float64(0.0)
    b1 = wp.float64(0.0)
    b2 = wp.float64(0.0)
    b3 = wp.float64(0.0)

    for k in range(num_blocks):
        a00 = a00 + partials[k, 0]
        a01 = a01 + partials[k, 1]
        a02 = a02 + partials[k, 2]
        a03 = a03 + partials[k, 3]
        a11 = a11 + partials[k, 4]
        a12 = a12 + partials[k, 5]
        a13 = a13 + partials[k, 6]
        a22 = a22 + partials[k, 7]
        a23 = a23 + partials[k, 8]
        a33 = a33 + partials[k, 9]
        b0 = b0 + partials[k, 10]
        b1 = b1 + partials[k, 11]
        b2 = b2 + partials[k, 12]
        b3 = b3 + partials[k, 13]

    # Default fallback matches eager p_vcycle safeguard [0, 0, 1, 0]
    c0 = wp.float64(0.0)
    c1 = wp.float64(0.0)
    c2 = wp.float64(1.0)
    c3 = wp.float64(0.0)

    all_finite = (
        wp.isfinite(a00)
        and wp.isfinite(a01)
        and wp.isfinite(a02)
        and wp.isfinite(a03)
        and wp.isfinite(a11)
        and wp.isfinite(a12)
        and wp.isfinite(a13)
        and wp.isfinite(a22)
        and wp.isfinite(a23)
        and wp.isfinite(a33)
        and wp.isfinite(b0)
        and wp.isfinite(b1)
        and wp.isfinite(b2)
        and wp.isfinite(b3)
    )
    if not all_finite:
        coeffs4[0] = c0
        coeffs4[1] = c1
        coeffs4[2] = c2
        coeffs4[3] = c3
        return

    tr = wp.float64(0.0)
    if a00 > wp.float64(0.0):
        tr = tr + a00
    if a11 > wp.float64(0.0):
        tr = tr + a11
    if a22 > wp.float64(0.0):
        tr = tr + a22
    if a33 > wp.float64(0.0):
        tr = tr + a33
    if tr < wp.float64(1e-12):
        tr = wp.float64(1e-12)
    lam_floor = reg_eps * tr

    # Exact 4x4 symmetric minimum eigenvalue via 8 cyclic Jacobi sweeps over all 6 pairs
    j00 = a00
    j11 = a11
    j22 = a22
    j33 = a33
    j01 = a01
    j02 = a02
    j03 = a03
    j12 = a12
    j13 = a13
    j23 = a23

    a_scale = (
        wp.abs(a00)
        + wp.abs(a11)
        + wp.abs(a22)
        + wp.abs(a33)
        + wp.abs(a01)
        + wp.abs(a02)
        + wp.abs(a03)
        + wp.abs(a12)
        + wp.abs(a13)
        + wp.abs(a23)
    )
    j_tol = wp.float64(1e-15) * (a_scale if a_scale > wp.float64(1e-30) else wp.float64(1e-30))

    for _ in range(8):
        # Pair (0, 1)
        if wp.abs(j01) > j_tol:
            tau = (j11 - j00) / (wp.float64(2.0) * j01)
            t = wp.float64(1.0) / (wp.abs(tau) + wp.sqrt(wp.float64(1.0) + tau * tau))
            if tau < wp.float64(0.0):
                t = -t
            c = wp.float64(1.0) / wp.sqrt(wp.float64(1.0) + t * t)
            s = t * c
            nj00 = c * c * j00 - wp.float64(2.0) * s * c * j01 + s * s * j11
            nj11 = s * s * j00 + wp.float64(2.0) * s * c * j01 + c * c * j11
            nj02 = c * j02 - s * j12
            nj12 = s * j02 + c * j12
            nj03 = c * j03 - s * j13
            nj13 = s * j03 + c * j13
            j00 = nj00
            j11 = nj11
            j01 = wp.float64(0.0)
            j02 = nj02
            j12 = nj12
            j03 = nj03
            j13 = nj13

        # Pair (0, 2)
        if wp.abs(j02) > j_tol:
            tau = (j22 - j00) / (wp.float64(2.0) * j02)
            t = wp.float64(1.0) / (wp.abs(tau) + wp.sqrt(wp.float64(1.0) + tau * tau))
            if tau < wp.float64(0.0):
                t = -t
            c = wp.float64(1.0) / wp.sqrt(wp.float64(1.0) + t * t)
            s = t * c
            nj00 = c * c * j00 - wp.float64(2.0) * s * c * j02 + s * s * j22
            nj22 = s * s * j00 + wp.float64(2.0) * s * c * j02 + c * c * j22
            nj01 = c * j01 - s * j12
            nj12 = s * j01 + c * j12
            nj03 = c * j03 - s * j23
            nj23 = s * j03 + c * j23
            j00 = nj00
            j22 = nj22
            j02 = wp.float64(0.0)
            j01 = nj01
            j12 = nj12
            j03 = nj03
            j23 = nj23

        # Pair (0, 3)
        if wp.abs(j03) > j_tol:
            tau = (j33 - j00) / (wp.float64(2.0) * j03)
            t = wp.float64(1.0) / (wp.abs(tau) + wp.sqrt(wp.float64(1.0) + tau * tau))
            if tau < wp.float64(0.0):
                t = -t
            c = wp.float64(1.0) / wp.sqrt(wp.float64(1.0) + t * t)
            s = t * c
            nj00 = c * c * j00 - wp.float64(2.0) * s * c * j03 + s * s * j33
            nj33 = s * s * j00 + wp.float64(2.0) * s * c * j03 + c * c * j33
            nj01 = c * j01 - s * j13
            nj13 = s * j01 + c * j13
            nj02 = c * j02 - s * j23
            nj23 = s * j02 + c * j23
            j00 = nj00
            j33 = nj33
            j03 = wp.float64(0.0)
            j01 = nj01
            j13 = nj13
            j02 = nj02
            j23 = nj23

        # Pair (1, 2)
        if wp.abs(j12) > j_tol:
            tau = (j22 - j11) / (wp.float64(2.0) * j12)
            t = wp.float64(1.0) / (wp.abs(tau) + wp.sqrt(wp.float64(1.0) + tau * tau))
            if tau < wp.float64(0.0):
                t = -t
            c = wp.float64(1.0) / wp.sqrt(wp.float64(1.0) + t * t)
            s = t * c
            nj11 = c * c * j11 - wp.float64(2.0) * s * c * j12 + s * s * j22
            nj22 = s * s * j11 + wp.float64(2.0) * s * c * j12 + c * c * j22
            nj01 = c * j01 - s * j02
            nj02 = s * j01 + c * j02
            nj13 = c * j13 - s * j23
            nj23 = s * j13 + c * j23
            j11 = nj11
            j22 = nj22
            j12 = wp.float64(0.0)
            j01 = nj01
            j02 = nj02
            j13 = nj13
            j23 = nj23

        # Pair (1, 3)
        if wp.abs(j13) > j_tol:
            tau = (j33 - j11) / (wp.float64(2.0) * j13)
            t = wp.float64(1.0) / (wp.abs(tau) + wp.sqrt(wp.float64(1.0) + tau * tau))
            if tau < wp.float64(0.0):
                t = -t
            c = wp.float64(1.0) / wp.sqrt(wp.float64(1.0) + t * t)
            s = t * c
            nj11 = c * c * j11 - wp.float64(2.0) * s * c * j13 + s * s * j33
            nj33 = s * s * j11 + wp.float64(2.0) * s * c * j13 + c * c * j33
            nj01 = c * j01 - s * j03
            nj03 = s * j01 + c * j03
            nj12 = c * j12 - s * j23
            nj23 = s * j12 + c * j23
            j11 = nj11
            j33 = nj33
            j13 = wp.float64(0.0)
            j01 = nj01
            j03 = nj03
            j12 = nj12
            j23 = nj23

        # Pair (2, 3)
        if wp.abs(j23) > j_tol:
            tau = (j33 - j22) / (wp.float64(2.0) * j23)
            t = wp.float64(1.0) / (wp.abs(tau) + wp.sqrt(wp.float64(1.0) + tau * tau))
            if tau < wp.float64(0.0):
                t = -t
            c = wp.float64(1.0) / wp.sqrt(wp.float64(1.0) + t * t)
            s = t * c
            nj22 = c * c * j22 - wp.float64(2.0) * s * c * j23 + s * s * j33
            nj33 = s * s * j22 + wp.float64(2.0) * s * c * j23 + c * c * j33
            nj02 = c * j02 - s * j03
            nj03 = s * j02 + c * j03
            nj12 = c * j12 - s * j13
            nj13 = s * j12 + c * j13
            j22 = nj22
            j33 = nj33
            j23 = wp.float64(0.0)
            j02 = nj02
            j03 = nj03
            j12 = nj12
            j13 = nj13

    min_ev = wp.min(wp.min(j00, j11), wp.min(j22, j33))
    shift = lam_floor + (wp.float64(1.1) * (-min_ev) if min_ev < wp.float64(0.0) else wp.float64(0.0))

    # A_spd = A + shift * I (matching eager solve_subspace_4d_anchored)
    s00 = a00 + shift
    s11 = a11 + shift
    s22 = a22 + shift
    s33 = a33 + shift

    d0 = s00 if s00 > lam_floor else lam_floor
    d1 = s11 if s11 > lam_floor else lam_floor
    d2 = s22 if s22 > lam_floor else lam_floor
    d3 = s33 if s33 > lam_floor else lam_floor

    # A_reg = A_spd + diag(r_vec)
    g00 = s00 + w_d * d0
    g11 = s11 + w_d * d1
    g22 = s22 + w_c * d2
    g33 = s33 + w_c * d3
    g01 = a01
    g02 = a02
    g03 = a03
    g12 = a12
    g13 = a13
    g23 = a23

    # rhs = -(b + A_spd @ e_anchor), e_anchor = [1, 1, 0, 0]
    r0 = -(b0 + s00 + a01)
    r1 = -(b1 + a01 + s11)
    r2 = -(b2 + a02 + a12)
    r3 = -(b3 + a03 + a13)

    # Single exact 4x4 Cholesky solve of A_reg delta = rhs; fallback to p_vcycle [0, 0, 1, 0] on failure/uphill
    good = int(1)
    l00 = wp.float64(1.0)
    if wp.isfinite(g00) and g00 > wp.float64(1e-30):
        l00 = wp.sqrt(g00)
    else:
        good = int(0)
    l10 = g01 / l00
    l20 = g02 / l00
    l30 = g03 / l00

    dd1 = g11 - l10 * l10
    l11 = wp.float64(1.0)
    if wp.isfinite(dd1) and dd1 > wp.float64(1e-30):
        l11 = wp.sqrt(dd1)
    else:
        good = int(0)
    l21 = (g12 - l20 * l10) / l11
    l31 = (g13 - l30 * l10) / l11

    dd2 = g22 - l20 * l20 - l21 * l21
    l22 = wp.float64(1.0)
    if wp.isfinite(dd2) and dd2 > wp.float64(1e-30):
        l22 = wp.sqrt(dd2)
    else:
        good = int(0)
    l32 = (g23 - l30 * l20 - l31 * l21) / l22

    dd3 = g33 - l30 * l30 - l31 * l31 - l32 * l32
    l33 = wp.float64(1.0)
    if wp.isfinite(dd3) and dd3 > wp.float64(1e-30):
        l33 = wp.sqrt(dd3)
    else:
        good = int(0)

    if good == int(1):
        z0 = r0 / l00
        z1 = (r1 - l10 * z0) / l11
        z2 = (r2 - l20 * z0 - l21 * z1) / l22
        z3 = (r3 - l30 * z0 - l31 * z1 - l32 * z2) / l33

        x3 = z3 / l33
        x2 = (z2 - l32 * x3) / l22
        x1 = (z1 - l21 * x2 - l31 * x3) / l11
        x0 = (z0 - l10 * x1 - l20 * x2 - l30 * x3) / l00

        tc0 = wp.float64(1.0) + x0
        tc1 = wp.float64(1.0) + x1
        tc2 = x2
        tc3 = x3

        # Descent check: p^T g = sum c_j b_j < 0
        slope = tc0 * b0 + tc1 * b1 + tc2 * b2 + tc3 * b3
        if (
            wp.isfinite(tc0)
            and wp.isfinite(tc1)
            and wp.isfinite(tc2)
            and wp.isfinite(tc3)
            and wp.isfinite(slope)
            and slope < wp.float64(0.0)
        ):
            c0 = tc0
            c1 = tc1
            c2 = tc2
            c3 = tc3

    coeffs4[0] = c0
    coeffs4[1] = c1
    coeffs4[2] = c2
    coeffs4[3] = c3


@wp.kernel
def vnext_secant_4d_combine_kernel(
    V: wp.array3d(dtype=wp.float64),         # (N, 3, 4)
    coeffs4: wp.array(dtype=wp.float64),     # (4,)
    pinned_u8: wp.array(dtype=wp.uint8),     # (N,)
    p_out: wp.array2d(dtype=wp.float64),     # (N, 3)
):
    i = wp.tid()
    if pinned_u8[i] != wp.uint8(0):
        p_out[i, 0] = wp.float64(0.0)
        p_out[i, 1] = wp.float64(0.0)
        p_out[i, 2] = wp.float64(0.0)
        return
    c0 = coeffs4[0]
    c1 = coeffs4[1]
    c2 = coeffs4[2]
    c3 = coeffs4[3]
    p_out[i, 0] = c0 * V[i, 0, 0] + c1 * V[i, 0, 1] + c2 * V[i, 0, 2] + c3 * V[i, 0, 3]
    p_out[i, 1] = c0 * V[i, 1, 0] + c1 * V[i, 1, 1] + c2 * V[i, 1, 2] + c3 * V[i, 1, 3]
    p_out[i, 2] = c0 * V[i, 2, 0] + c1 * V[i, 2, 1] + c2 * V[i, 2, 2] + c3 * V[i, 2, 3]


# ---------------------------------------------------------------------------
# 3. Single-Launch Warp Winning DAT Body Separating-Plane Normal Kernel
# ---------------------------------------------------------------------------


@wp.kernel
def vnext_winning_body_plane_kernel(
    x_base: wp.array2d(dtype=wp.float64),      # (N, 3)
    dx: wp.array2d(dtype=wp.float64),          # (N, 3)
    pts: wp.array3d(dtype=wp.float32),         # (N, C, 3)
    nrms: wp.array3d(dtype=wp.float32),        # (N, C, 3)
    clipped_u8: wp.array(dtype=wp.uint8),      # (N,)
    n_planes: int,
    best_t: wp.array(dtype=wp.float64),        # (N,)
    best_n: wp.array2d(dtype=wp.float64),      # (N, 3)
):
    """Per-vertex minimum truncation fraction t_i and winning separating-plane normal n_win."""
    i = wp.tid()
    bt = wp.float64(1e9)
    bnx = wp.float64(0.0)
    bny = wp.float64(0.0)
    bnz = wp.float64(0.0)

    if clipped_u8[i] != wp.uint8(0):
        x0 = x_base[i, 0]
        y0 = x_base[i, 1]
        z0 = x_base[i, 2]
        dx0 = dx[i, 0]
        dy0 = dx[i, 1]
        dz0 = dx[i, 2]

        for c in range(n_planes):
            nx = wp.float64(nrms[i, c, 0])
            ny = wp.float64(nrms[i, c, 1])
            nz = wp.float64(nrms[i, c, 2])
            nlen2 = nx * nx + ny * ny + nz * nz
            if nlen2 > wp.float64(0.25):
                px = wp.float64(pts[i, c, 0])
                py = wp.float64(pts[i, c, 1])
                pz = wp.float64(pts[i, c, 2])
                gap = (x0 - px) * nx + (y0 - py) * ny + (z0 - pz) * nz
                vn = dx0 * nx + dy0 * ny + dz0 * nz
                if vn < wp.float64(-1e-12) and gap > wp.float64(-1e-6):
                    g_pos = gap if gap > wp.float64(0.0) else wp.float64(0.0)
                    t_c = g_pos / (-vn)
                    if t_c < bt:
                        bt = t_c
                        bnx = nx
                        bny = ny
                        bnz = nz

    best_t[i] = bt
    best_n[i, 0] = bnx
    best_n[i, 1] = bny
    best_n[i, 2] = bnz


# ---------------------------------------------------------------------------
# 4. Zero-Sync GPU Tier-1 Escalation Predicate (Drives CUDA 12.6 IF Node)
# ---------------------------------------------------------------------------


@wp.kernel
def vnext_escalation_predicate_kernel(
    e_before: wp.array(dtype=wp.float64),          # (1,)
    e_after: wp.array(dtype=wp.float64),           # (1,)
    t0_rejected: wp.array(dtype=wp.uint8),         # (1,)
    g_hinv_g: wp.array(dtype=wp.float64),          # (1,)
    pg_vc_sq: wp.array(dtype=wp.float64),          # (1,)
    alpha_used: wp.array(dtype=wp.float64),        # (1,)
    stall_count: wp.array(dtype=wp.int32),         # (1,) in-out
    escalations_used: wp.array(dtype=wp.int32),    # (1,) in-out
    de_ref: wp.array(dtype=wp.float64),            # (1,) in-out
    g_met_0: wp.array(dtype=wp.float64),           # (1,) in-out
    max_escalations: int,
    stall_patience: int,
    stall_prog_tol: wp.float64,
    stall_grad_rel_floor: wp.float64,
    stall_grad_abs_floor: wp.float64,
    tier1_ls_shrink_thresh: wp.float64,
    extreme_cond: int,
    esc_flag: wp.array(dtype=wp.uint8),            # (1,) out: 1 triggers Tier-1 IF node
):
    """Single-thread zero-sync GPU predicate matching UnifiedSolver stall + severe-escalation logic."""
    eb = e_before[0]
    ea = e_after[0]
    rej = int(t0_rejected[0])
    ghg = g_hinv_g[0]
    pg2 = pg_vc_sq[0]
    alpha = alpha_used[0]

    g_met = wp.sqrt(ghg) if ghg > wp.float64(0.0) else wp.float64(0.0)
    gm0 = g_met_0[0]
    if gm0 <= wp.float64(0.0):
        gm0 = g_met if g_met > wp.float64(1e-12) else wp.float64(1e-12)
        g_met_0[0] = gm0

    de_t0 = eb - ea
    if de_t0 < wp.float64(0.0):
        de_t0 = wp.float64(0.0)
    dr = de_ref[0]
    if de_t0 > dr:
        dr = de_t0
        de_ref[0] = dr

    abs_eb = wp.abs(eb)
    e_scale = abs_eb if abs_eb > wp.float64(1.0) else wp.float64(1.0)
    rt_scale = wp.sqrt(abs_eb)
    if rt_scale < wp.float64(1.0):
        rt_scale = wp.float64(1.0)

    pg_vc = wp.sqrt(pg2) if pg2 > wp.float64(0.0) else wp.float64(0.0)
    unconverged = int(0)
    if (
        pg_vc > stall_grad_rel_floor * rt_scale
        and g_met > stall_grad_rel_floor * gm0
        and ghg > stall_grad_abs_floor * e_scale
    ):
        unconverged = int(1)

    low_prog = int(0)
    if dr > wp.float64(1e-12) and de_t0 < stall_prog_tol * dr:
        low_prog = int(1)
    ls_shrink = int(0)
    if tier1_ls_shrink_thresh > wp.float64(0.0) and alpha < tier1_ls_shrink_thresh:
        ls_shrink = int(1)
    ls_severe = int(0)
    if tier1_ls_shrink_thresh > wp.float64(0.0) and alpha < wp.float64(0.5) * tier1_ls_shrink_thresh:
        ls_severe = int(1)

    sc = stall_count[0]
    if (
        rej == int(0)
        and unconverged == int(1)
        and (low_prog != int(0) or ls_shrink != int(0) or extreme_cond != int(0))
    ):
        sc = sc + int(1)
    else:
        sc = int(0)

    need_severe = int(0)
    if rej == int(0) and unconverged == int(1) and (ls_severe != int(0) or extreme_cond != int(0)):
        need_severe = int(1)

    eu = escalations_used[0]
    trigger = int(0)
    if unconverged == int(1) and eu < max_escalations:
        if rej != int(0) or sc >= stall_patience or need_severe != int(0):
            trigger = int(1)
            eu = eu + int(1)
            sc = int(0)

    stall_count[0] = sc
    escalations_used[0] = eu
    esc_flag[0] = wp.uint8(trigger)


# ---------------------------------------------------------------------------
# 5. Zero-cuSOLVER Tier-1 PCG Helper (Safe Inside CUDA 12.6 Conditional IF)
# ---------------------------------------------------------------------------


def solve_tier1_pcg_zero_cusolver(
    solver: Any,
    rhs_n3: torch.Tensor,
    *,
    n_cg: int = 3,
) -> torch.Tensor:
    """Zero-cuSOLVER 2-level 6-DOF PCG safe inside CUDA 12.6+ Conditional Graph IF bodies."""
    dev = solver.dev
    n = int(solver.n)
    rhs = rhs_n3.double().masked_fill(~solver.free_m, 0.0)
    if solver._l_dense_f32 is not None:
        from .dynamic_contact import dc_coarse_cholesky_solve_kernel

        m_dim = 3 * n
        b = rhs.reshape(m_dim, 1)
        s = solver._dense_inv_sqrt_dof[:, None]
        l64 = solver._l_dense_f32.double().contiguous()
        rhs_eq = (b * s).contiguous()
        y0_eq = torch.empty((m_dim, 1), dtype=torch.float64, device=dev)
        launch_wp(dc_coarse_cholesky_solve_kernel, 1, [rhs_eq, l64, m_dim, y0_eq], dev)
        x0 = y0_eq * s
        res = b - torch.mm(solver._h_dense_f64, x0)
        res_eq = (res * s).contiguous()
        dy_eq = torch.empty((m_dim, 1), dtype=torch.float64, device=dev)
        launch_wp(dc_coarse_cholesky_solve_kernel, 1, [res_eq, l64, m_dim, dy_eq], dev)
        return (x0 + dy_eq * s).reshape(n, 3).masked_fill(~solver.free_m, 0.0)
    if solver._l_dense is not None:
        from .dynamic_contact import dc_coarse_cholesky_solve_kernel

        m_dim = 3 * n
        b = rhs.reshape(m_dim, 1).contiguous()
        l64 = solver._l_dense.double().contiguous()
        x_flat = torch.empty((m_dim, 1), dtype=torch.float64, device=dev)
        launch_wp(dc_coarse_cholesky_solve_kernel, 1, [b, l64, m_dim, x_flat], dev)
        return x_flat.reshape(n, 3).masked_fill(~solver.free_m, 0.0)
    if dev.type == "cuda":
        return solver._solve_batched_warp(rhs.unsqueeze(-1), n_cg=int(n_cg)).squeeze(-1)
    return solver.solve_batched(rhs.unsqueeze(-1), n_cg=int(n_cg)).squeeze(-1)


__all__ = [
    "ensure_warp_init",
    "launch_secant_4d_reduce_triton",
    "launch_wp",
    "solve_tier1_pcg_zero_cusolver",
    "vnext_escalation_predicate_kernel",
    "vnext_local_metric_f64_kernel",
    "vnext_secant_4d_anchored_solve_kernel",
    "vnext_secant_4d_combine_kernel",
    "vnext_secant_4d_reduce_triton",
    "vnext_winning_body_plane_kernel",
]
