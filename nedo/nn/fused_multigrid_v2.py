"""Fused FP16 Triton inference engine with CUDA-Graph replay for the Foundation V2 ``LearnedOptimizer``.

Covers every Foundation V2 network option of the Multigrid ``LearnedOptimizer`` (``nedo.nn.network``):

* ``hessian_features`` in ``("none", "scalar", "diag3x3")`` -- the 9 physics-preconditioning channels of
  ``network._hessian_precond_channels`` are reproduced with the same FP32 operation order: the Newton step uses the
  same scale-normalised closed-form solve as ``tet_hessian.solve_sym3x3``, the global RMS uses the same
  peak-scaled reduction (overflow/underflow safe), the 1-hop local RMS the same ``clamp_min`` floors, and the
  log-trace / inertia-ratio / anisotropy channels the same ``clamp_min`` / ``log`` / ``soft_clip`` bounds.
* ``step_anchor="none"`` (``newton_scale`` / ``newton_hybrid`` are rejected by :meth:`FusedMultigridOptimizerV2.supports`).
* ``coarse_skip`` -- the piecewise-constant AMG rigid-body head ``tanh(coarse_update_head(coarse_out_norm(.)))`` is
  folded into the last coarse smoothing step and its prolongation (``graph.prolongate``) into the update kernel.
* arbitrary ``offset_min`` / ``offset_max`` (bounded per-vertex log-scale offset).
* ``width`` in (64, 96, 128, 192), ``depth=1``, any ``coarse_depth >= 1``, any ``coarse_levels`` (the engine only
  consumes ``graph.coarse``), ``post_smooth`` True or False, ``latent_dim=16``, ``per_vertex_scale=True``,
  ``local_features=True``.

Pipeline per solver iteration (batch size 1, static shapes, 100% CUDA-Graph capturable)::

    1. v2_reduce_a          mask pinned gradient, Newton step, per-vertex stats, per-part peaks
    2. v2_reduce_b          global peaks -> peak-scaled partial sums of squares
    3. v2_encode            global RMS + 21 local + 9 Hessian + 16 latent features -> input_encoder -> norm1
    4. v2_graph_block       fine pre-smooth blocks[0] (4x MLP) + restrict_norm
    5. v2_gather_proj_norm  restrict + restrict_proj + coarse_block.norm1
    6. v2_graph_block x D   weight-tied coarse MeanGraphBlock (2x MLP); last step also runs the coarse-skip head
    7. v2_gather_proj_norm  smoothed prolongation + prolong_proj + residual (+ post_block.norm1)
    8. v2_post_heads        post_block + output_norm + mean pool + direction/offset + gated latent
    9. v2_finish            global scale_head + bounded per-vertex offset + fused coarse-skip prolongation

Widths are handled with generic column pieces (multiples of 64, plus a 32-wide tail for 96), so one set of kernels
serves 64/96/128/192 and both the FP16 (tensor-core) and FP32 (IEEE ``tl.dot``) modes.  With ``legacy=True`` the
classic width=96 FP16 configuration routes stages 4-7 through the proven ``fused_graph_block`` /
``fused_gather_proj_norm`` kernels of ``nedo.nn.fused_multigrid`` instead (identical math, ~10% slower on GB10).
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import torch
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as libdevice

from ..state import History
from .fused import MIN_LOG_SCALE, POOL_SCALE, TINY, _pack_bias, _pack_weight
from .fused_multigrid import _build_soa_table, fused_gather_proj_norm, fused_graph_block

__all__ = ["FusedMultigridOptimizerV2"]

WIDTHS = (64, 96, 128, 192)
LATENT_DIM = 16
HESSIAN_MODES = {"none": 0, "scalar": 1, "diag3x3": 2}
INV_SQRT2 = tl.constexpr(0.7071067811865476)
HESS_EPS = tl.constexpr(1e-12)
COARSE_BLOCK = (32, 4)


# --------------------------------------------------------------------------------------------------
# Element-wise helpers.  CUDA libdevice is what torch itself uses for float32 on GPU (tanh / exp / erf / sqrt),
# so the FP32 mode tracks ``LearnedOptimizer.forward`` to ~1e-6.
# --------------------------------------------------------------------------------------------------
@triton.jit
def _soft_clip(x):
    return 10.0 * libdevice.tanh(x / 10.0)


@triton.jit
def _sigmoid(x):
    return 1.0 / (1.0 + libdevice.exp(-x))


@triton.jit
def _silu(x):
    return x * _sigmoid(x)


@triton.jit
def _gelu(x):
    return 0.5 * x * (1.0 + libdevice.erf(x * INV_SQRT2))


# --------------------------------------------------------------------------------------------------
# Generic-width tile helpers.  A "tile set" is a tuple of (BM, <=64) tensors covering all W columns in consecutive
# pieces (multiples of 64, with a power-of-two tail such as 32 for W=96).  ``min(64, N - p)`` style expressions are
# written inline on purpose: constexpr locals assigned inside ``tl.static_range`` bodies are not re-assignable.
# --------------------------------------------------------------------------------------------------
@triton.jit
def _bias_tiles(B, n0, N: tl.constexpr, BM: tl.constexpr):
    """Zero FP32 accumulators plus a bias row, one (BM, <=64) tile per output piece of N columns from n0."""
    accs = ()
    for p in tl.static_range(0, N, 64):
        accs = accs + (tl.zeros((BM, min(64, N - p)), tl.float32) + tl.load(B + n0 + p + tl.arange(0, min(64, N - p)))[None, :],)
    return accs


@triton.jit
def _dot(xs, Wmat, accs, OUT: tl.constexpr, K: tl.constexpr, n0, N: tl.constexpr, PREC: tl.constexpr):
    """accs += xs @ Wmat[:, n0:n0+N].  ``xs`` covers the K rows in <=64-wide pieces, ``accs`` the N output columns the
    same way; ``Wmat`` is row-major with stride OUT."""
    outs = ()
    for p in tl.static_range(0, N, 64):
        acc = accs[p // 64]
        for q in tl.static_range(0, K, 64):
            acc = tl.dot(
                xs[q // 64],
                tl.load(Wmat + (q + tl.arange(0, min(64, K - q)))[:, None] * OUT
                        + (n0 + p + tl.arange(0, min(64, N - p)))[None, :]),
                acc, out_dtype=tl.float32, input_precision=PREC,
            )
        outs = outs + (acc,)
    return outs


@triton.jit
def _linear(xs, Wmat, B, OUT: tl.constexpr, K: tl.constexpr, n0, N: tl.constexpr, BM: tl.constexpr,
            PREC: tl.constexpr):
    return _dot(xs, Wmat, _bias_tiles(B, n0, N, BM), OUT, K, n0, N, PREC)


@triton.jit
def _normalize(xs, W: tl.constexpr, EPS: tl.constexpr):
    """LayerNorm over the W columns of a tile set (no affine); returns normalized FP32 tiles."""
    sums = [tl.sum(x, 1) for x in xs]
    s = 0.0
    for i in tl.static_range(0, len(sums)):
        s = s + sums[i]
    mean = s / W
    cen = [x - mean[:, None] for x in xs]
    sqs = [tl.sum(x * x, 1) for x in cen]
    sq = 0.0
    for i in tl.static_range(0, len(sqs)):
        sq = sq + sqs[i]
    scale = 1.0 / libdevice.sqrt(sq / W + EPS)
    return [c * scale[:, None] for c in cen]


@triton.jit
def _scale_shift(xs, GAMMA, BETA, W: tl.constexpr):
    outs = ()
    for p in tl.static_range(0, W, 64):
        c = p + tl.arange(0, min(64, W - p))
        outs = outs + (xs[p // 64] * tl.load(GAMMA + c)[None, :] + tl.load(BETA + c)[None, :],)
    return outs


@triton.jit
def _load(base, rows, W: tl.constexpr, mask, other):
    xs = ()
    for p in tl.static_range(0, W, 64):
        xs = xs + (tl.load(base + rows[:, None] * W + (p + tl.arange(0, min(64, W - p)))[None, :], mask[:, None], other),)
    return xs


@triton.jit
def _store(base, rows, xs, W: tl.constexpr):
    for p in tl.static_range(0, W, 64):
        tl.store(base + rows[:, None] * W + (p + tl.arange(0, min(64, W - p)))[None, :],
                 xs[p // 64].to(base.dtype.element_ty))


@triton.jit
def _mean_gather(V_IN, NEIGHBORS, BLOCK_DEGREE, INV_DEGREE, pid, rows, W: tl.constexpr, PADDED: tl.constexpr,
                 SENTINEL: tl.constexpr, UNROLL: tl.constexpr):
    """Row-mean gather over the SoA neighbor table (== ``MeshGraph.neighbor_mean`` / ``MeshGraph.restrict``).

    Neighbor indices are loaded UNROLL slots at a time, *before* the row data, which breaks the
    index -> row dependent-load chain that otherwise makes high-degree restrict / prolong gathers latency bound.
    The FP32 accumulation stays in slot order, so the result equals a plain serial loop.
    ``PADDED`` is the table's row stride, ``SENTINEL`` the all-zero row of ``V_IN`` used past a row's degree.
    """
    sums = ()
    for p in tl.static_range(0, W, 64):
        sums = sums + (tl.zeros((rows.shape[0], min(64, W - p)), tl.float32),)
    deg_limit = tl.load(BLOCK_DEGREE + pid)
    for base in range(0, deg_limit, UNROLL):
        idx = ()
        for i in tl.static_range(0, UNROLL):
            active = (rows * 0 + base + i) < deg_limit
            idx = idx + (tl.load(NEIGHBORS + (base + i) * PADDED + rows, mask=active, other=SENTINEL),)
        for i in tl.static_range(0, UNROLL):
            src = idx[i]
            new = ()
            for p in tl.static_range(0, W, 64):
                new = new + (sums[p // 64] + tl.load(V_IN + src[:, None] * W + (p + tl.arange(0, min(64, W - p)))[None, :]).to(tl.float32),)
            sums = new
    inverse = tl.load(INV_DEGREE + rows)[:, None]
    return [s * inverse for s in sums]


@triton.jit
def _accum_feat(accs, feat, Wmat, k: tl.constexpr, W: tl.constexpr):
    """accs += feat[:, None] * Wmat[k, :]: exact FP32 path for the scalar input features of the encoder."""
    outs = ()
    for p in tl.static_range(0, W, 64):
        w = tl.load(Wmat + k * W + p + tl.arange(0, min(64, W - p)))
        outs = outs + (accs[p // 64] + feat[:, None] * w[None, :],)
    return outs


@triton.jit
def _residual_block(V_IN, NEIGHBORS, BLOCK_DEGREE, INV_DEGREE, H_IN, P, BP, W3, B3, W4, B4, pid, rows,
                    W: tl.constexpr, PADDED: tl.constexpr, SENTINEL: tl.constexpr, UNROLL: tl.constexpr,
                    EPS: tl.constexpr, MLP_CHUNKS: tl.constexpr, MLP_OUT: tl.constexpr, PREC: tl.constexpr):
    """``MeanGraphBlock`` forward: h + proj(mean(norm1(h))) + mlp(norm2(.)); returns the FP32 hidden tiles."""
    m = _mean_gather(V_IN, NEIGHBORS, BLOCK_DEGREE, INV_DEGREE, pid, rows, W, PADDED, SENTINEL, UNROLL)
    dtype = W3.dtype.element_ty
    x = [v.to(dtype) for v in m]
    accs = ()
    for p in tl.static_range(0, W, 64):
        c = p + tl.arange(0, min(64, W - p))
        accs = accs + (tl.load(H_IN + rows[:, None] * W + c[None, :]).to(tl.float32) + tl.load(BP + c)[None, :],)
    accs = _dot(x, P, accs, W, W, 0, W, PREC)
    xn = _normalize(accs, W, EPS)
    xd = [v.to(dtype) for v in xn]
    for chunk in range(MLP_CHUNKS):
        t = _gelu(_linear(xd, W3, B3, MLP_OUT, W, chunk * 64, 64, rows.shape[0], PREC)[0]).to(dtype)
        accs = _dot((t,), W4 + chunk * 64 * W, accs, W, 64, 0, W, PREC)
    outs = ()
    for p in tl.static_range(0, W, 64):
        outs = outs + (accs[p // 64] + tl.load(B4 + p + tl.arange(0, min(64, W - p)))[None, :],)
    return outs


# --------------------------------------------------------------------------------------------------
# Stages 1-3: statistics, feature assembly, input encoder.
# --------------------------------------------------------------------------------------------------
@triton.jit
def v2_reduce_a(G, PIN, HESS, RAW, PN, VSTAT, LOGH, STAT, POOL, LS, LS_IN, N,
                W: tl.constexpr, ROWS: tl.constexpr, PARTS: tl.constexpr, HMODE: tl.constexpr):
    """Mask pinned gradients, store the raw gradient / Newton step / per-vertex stats, and per-part peaks.
    Also zeroes the feature pool and stashes the previous log_scale (the caller may pass the engine's own output
    History back in, in which case LS aliases the log_scale that v2_finish writes)."""
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    valid = rows < N
    free = valid & (tl.load(PIN + rows, valid, 1) == 0)
    gx = tl.where(free, tl.load(G + rows * 3 + 0, valid, 0.0), 0.0)
    gy = tl.where(free, tl.load(G + rows * 3 + 1, valid, 0.0), 0.0)
    gz = tl.where(free, tl.load(G + rows * 3 + 2, valid, 0.0), 0.0)
    tl.store(RAW + rows * 3 + 0, gx, valid)
    tl.store(RAW + rows * 3 + 1, gy, valid)
    tl.store(RAW + rows * 3 + 2, gz, valid)
    g_sq = (gx * gx + gy * gy + gz * gz) / 3.0

    if HMODE == 0:
        px = 0.0 * gx
        py = 0.0 * gy
        pz = 0.0 * gz
        log_h = 0.0 * gx
    else:
        a = tl.load(HESS + rows * 6 + 0, valid, 0.0)
        b = tl.load(HESS + rows * 6 + 1, valid, 0.0)
        c = tl.load(HESS + rows * 6 + 2, valid, 0.0)
        d = tl.load(HESS + rows * 6 + 3, valid, 0.0)
        e = tl.load(HESS + rows * 6 + 4, valid, 0.0)
        f = tl.load(HESS + rows * 6 + 5, valid, 0.0)
        h_trace = tl.maximum((a + b + c) / 3.0, HESS_EPS)
        log_h = libdevice.log(h_trace)
        if HMODE == 2:
            # Mirror of tet_hessian.solve_sym3x3: normalise the block by its mean diagonal so cofactors and det stay
            # O(1) in float32 (H ~ 1e13..1e30 never overflows), then cofactors / det.
            inv_scale = 1.0 / h_trace
            reg = 1e-6 + HESS_EPS * inv_scale
            an = a * inv_scale + reg
            bn = b * inv_scale + reg
            cn = c * inv_scale + reg
            dn = d * inv_scale
            en = e * inv_scale
            fn = f * inv_scale
            c00 = bn * cn - fn * fn
            c01 = en * fn - dn * cn
            c02 = dn * fn - bn * en
            c11 = an * cn - en * en
            c12 = dn * en - an * fn
            c22 = an * bn - dn * dn
            inv_det_scale = inv_scale / tl.maximum(an * c00 + dn * c01 + en * c02, 1e-18)
            px = (c00 * gx + c01 * gy + c02 * gz) * inv_det_scale
            py = (c01 * gx + c11 * gy + c12 * gz) * inv_det_scale
            pz = (c02 * gx + c12 * gy + c22 * gz) * inv_det_scale
        else:
            px = gx / h_trace
            py = gy / h_trace
            pz = gz / h_trace

    p_sq = (px * px + py * py + pz * pz) / 3.0
    p_norm = libdevice.sqrt(px * px + py * py + pz * pz)
    tl.store(PN + rows * 3 + 0, px, valid)
    tl.store(PN + rows * 3 + 1, py, valid)
    tl.store(PN + rows * 3 + 2, pz, valid)
    tl.store(VSTAT + rows * 4 + 0, g_sq, valid)
    tl.store(VSTAT + rows * 4 + 1, p_sq, valid)
    tl.store(VSTAT + rows * 4 + 2, p_norm, valid)
    tl.store(LOGH + rows, log_h, valid)

    row_peak = tl.maximum(tl.maximum(tl.abs(gx), tl.abs(gy)), tl.abs(gz))
    p_row_peak = tl.maximum(tl.maximum(tl.abs(px), tl.abs(py)), tl.abs(pz))
    free_f = free.to(tl.float32)
    tl.store(STAT + pid, tl.max(row_peak, 0))
    tl.store(STAT + PARTS + pid, tl.max(p_row_peak, 0))
    tl.store(STAT + 2 * PARTS + pid, tl.sum(free_f, 0))
    tl.store(STAT + 3 * PARTS + pid, tl.sum(log_h * free_f, 0))
    if pid == 0:
        k = tl.arange(0, 256)
        tl.store(POOL + k, tl.zeros((256,), tl.int64), k < W)
        col = tl.arange(0, 4)
        tl.store(LS_IN + col, tl.load(LS + col, col < 3, 0.0), col < 3)


@triton.jit
def v2_reduce_b(RAW, PN, STAT, SUMS, N, NPARTS,
                ROWS: tl.constexpr, PARTS: tl.constexpr, HMODE: tl.constexpr):
    """Reduce the per-part peaks to global peaks, then accumulate peak-scaled partial sums of squares (the same
    peak-scaled formula as ``network.free_rms`` / ``_hessian_precond_channels``)."""
    part = tl.arange(0, PARTS)
    pm = part < NPARTS
    peak_g = tl.max(tl.load(STAT + part, pm, 0.0), 0)
    peak_p = tl.max(tl.load(STAT + PARTS + part, pm, 0.0), 0)
    free = tl.sum(tl.load(STAT + 2 * PARTS + part, pm, 0.0), 0)
    log_h_sum = tl.sum(tl.load(STAT + 3 * PARTS + part, pm, 0.0), 0)
    pid = tl.program_id(0)
    if pid == 0:
        tl.store(SUMS + 0, peak_p)
        tl.store(SUMS + 1, log_h_sum / tl.maximum(free, 1.0))
    div_g = tl.where(peak_g > 0.0, peak_g, 1.0)
    div_p = tl.where(peak_p > 0.0, peak_p, 1.0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    valid = rows < N
    sx = tl.load(RAW + rows * 3 + 0, valid, 0.0) / div_g
    sy = tl.load(RAW + rows * 3 + 1, valid, 0.0) / div_g
    sz = tl.load(RAW + rows * 3 + 2, valid, 0.0) / div_g
    tl.store(SUMS + 3 + pid, tl.sum(sx * sx + sy * sy + sz * sz, 0))
    if HMODE != 0:
        qx = tl.load(PN + rows * 3 + 0, valid, 0.0) / div_p
        qy = tl.load(PN + rows * 3 + 1, valid, 0.0) / div_p
        qz = tl.load(PN + rows * 3 + 2, valid, 0.0) / div_p
        tl.store(SUMS + 3 + PARTS + pid, tl.sum(qx * qx + qy * qy + qz * qz, 0))


@triton.jit
def v2_encode(
    RAW, PN, VSTAT, LOGH, HESS, INERT, LG, LU, LS, LAT, PIN, STAT, SUMS,
    NEIGHBORS, BLOCK_DEGREE, INV_DEGREE,
    W1_SCALAR, W1_LAT, B1, W2, B2, GAMMA, BETA, H_OUT, V_OUT, INV_G_RMS,
    N, NPARTS,
    W: tl.constexpr, HMODE: tl.constexpr, HAS_INERT: tl.constexpr, PADDED: tl.constexpr,
    BM: tl.constexpr, EPS: tl.constexpr, PARTS: tl.constexpr, PREC: tl.constexpr,
):
    """Global RMS statistics + 21 local + 9 Hessian + 16 latent features (network._assemble_features) followed by
    ``input_encoder`` (Linear -> SiLU -> Linear) and ``blocks[0].norm1``."""
    part = tl.arange(0, PARTS)
    pm = part < NPARTS
    peak_g = tl.max(tl.load(STAT + part, pm, 0.0), 0)
    free = tl.sum(tl.load(STAT + 2 * PARTS + part, pm, 0.0), 0)
    ssq_g = tl.sum(tl.load(SUMS + 3 + part, pm, 0.0), 0)
    count = tl.maximum(free * 3.0, 1.0)
    # network.free_rms: peak * sqrt(clamp_min(sum((g / peak)^2) / (3 * free)), tiny)), clamped to tiny.
    rms = tl.maximum(peak_g * libdevice.sqrt(tl.maximum(ssq_g / count, TINY)), TINY)
    floor = tl.maximum(rms * 1e-6, TINY)
    if HMODE != 0:
        peak_p = tl.load(SUMS + 0)
        log_h_mean = tl.load(SUMS + 1)
        ssq_p = tl.sum(tl.load(SUMS + 3 + PARTS + part, pm, 0.0), 0)
        p_rms = tl.maximum(peak_p * libdevice.sqrt(tl.maximum(ssq_p / count, TINY)), TINY)
        p_floor = tl.maximum(p_rms * 1e-6, TINY)
    pid = tl.program_id(0)
    if pid == 0:
        tl.store(INV_G_RMS + 0, 1.0 / rms)

    rows = pid * BM + tl.arange(0, BM)
    valid = rows < N
    pinned = tl.load(PIN + rows, valid, 1) != 0
    free_v = valid & (~pinned)
    gx = tl.load(RAW + rows * 3 + 0, valid, 0.0)
    gy = tl.load(RAW + rows * 3 + 1, valid, 0.0)
    gz = tl.load(RAW + rows * 3 + 2, valid, 0.0)
    pgx = tl.where(free_v, tl.load(LG + rows * 3 + 0, valid, 0.0), 0.0)
    pgy = tl.where(free_v, tl.load(LG + rows * 3 + 1, valid, 0.0), 0.0)
    pgz = tl.where(free_v, tl.load(LG + rows * 3 + 2, valid, 0.0), 0.0)
    ux = tl.where(free_v, tl.load(LU + rows * 3 + 0, valid, 0.0), 0.0)
    uy = tl.where(free_v, tl.load(LU + rows * 3 + 1, valid, 0.0), 0.0)
    uz = tl.where(free_v, tl.load(LU + rows * 3 + 2, valid, 0.0), 0.0)
    s0 = tl.maximum(libdevice.exp(tl.load(LS + 0)), TINY)
    s1 = tl.maximum(libdevice.exp(tl.load(LS + 1)), TINY)
    s2 = tl.maximum(libdevice.exp(tl.load(LS + 2)), TINY)
    u_floor = tl.maximum(((s0 + s1 + s2) / 3.0) * 1e-6, TINY)

    # 1-hop means of (g_sq, p_sq, p_norm): one vectorised (BM, 4) load per neighbour slot, same slot order as
    # torch's embedding_bag, so the FP32 sums are identical.
    nbr = tl.zeros((BM, 4), tl.float32)
    deg_limit = tl.load(BLOCK_DEGREE + pid)
    for slot in range(deg_limit):
        src = tl.load(NEIGHBORS + slot * PADDED + rows)
        nbr += tl.load(VSTAT + src[:, None] * 4 + tl.arange(0, 4)[None, :])
    nbr *= tl.load(INV_DEGREE + rows)[:, None]
    lane = tl.arange(0, 4)[None, :]
    nbr_g = tl.sum(tl.where(lane == 0, nbr, 0.0), 1)
    local_rms = tl.maximum(libdevice.sqrt(tl.maximum(nbr_g, 0.0)), floor)
    if HMODE != 0:
        nbr_p = tl.sum(tl.where(lane == 1, nbr, 0.0), 1)
        p_local_rms = tl.maximum(libdevice.sqrt(tl.maximum(nbr_p, 0.0)), p_floor)

    g_norm = libdevice.sqrt(gx * gx + gy * gy + gz * gz)
    pg_norm = libdevice.sqrt(pgx * pgx + pgy * pgy + pgz * pgz)
    u_norm = libdevice.sqrt(ux * ux + uy * uy + uz * uz)
    dgx = gx - pgx
    dgy = gy - pgy
    dgz = gz - pgz
    dg_norm = libdevice.sqrt(dgx * dgx + dgy * dgy + dgz * dgz)

    dtype = W2.dtype.element_ty
    lcol = tl.arange(0, 16)
    lat = tl.load(LAT + rows[:, None] * 16 + lcol[None, :], valid[:, None], 0.0)
    lat = tl.where(free_v[:, None], lat, 0.0).to(dtype)
    accs = _dot((lat,), W1_LAT, _bias_tiles(B1, 0, W, BM), W, 16, 0, W, PREC)

    # Channels 0..20 (network._local_diagnostic_channels + the 9 base channels).
    accs = _accum_feat(accs, _soft_clip(gx / rms), W1_SCALAR, 0, W)
    accs = _accum_feat(accs, _soft_clip(gy / rms), W1_SCALAR, 1, W)
    accs = _accum_feat(accs, _soft_clip(gz / rms), W1_SCALAR, 2, W)
    accs = _accum_feat(accs, _soft_clip(pgx / rms), W1_SCALAR, 3, W)
    accs = _accum_feat(accs, _soft_clip(pgy / rms), W1_SCALAR, 4, W)
    accs = _accum_feat(accs, _soft_clip(pgz / rms), W1_SCALAR, 5, W)
    accs = _accum_feat(accs, _soft_clip(ux / s0), W1_SCALAR, 6, W)
    accs = _accum_feat(accs, _soft_clip(uy / s1), W1_SCALAR, 7, W)
    accs = _accum_feat(accs, _soft_clip(uz / s2), W1_SCALAR, 8, W)
    accs = _accum_feat(accs, _soft_clip(gx / local_rms), W1_SCALAR, 9, W)
    accs = _accum_feat(accs, _soft_clip(gy / local_rms), W1_SCALAR, 10, W)
    accs = _accum_feat(accs, _soft_clip(gz / local_rms), W1_SCALAR, 11, W)
    accs = _accum_feat(accs, _soft_clip(pgx / local_rms), W1_SCALAR, 12, W)
    accs = _accum_feat(accs, _soft_clip(pgy / local_rms), W1_SCALAR, 13, W)
    accs = _accum_feat(accs, _soft_clip(pgz / local_rms), W1_SCALAR, 14, W)
    f15 = tl.where(pinned, 0.0, _soft_clip(libdevice.log(local_rms / rms)))
    f16 = (gx * pgx + gy * pgy + gz * pgz) / (g_norm * pg_norm + floor * floor)
    f17 = (gx * ux + gy * uy + gz * uz) / (g_norm * u_norm + floor * u_floor)
    f18 = tl.where(pinned, 0.0, _soft_clip(libdevice.log((dg_norm + floor) / (g_norm + floor))))
    f19 = tl.where(pinned, 0.0, _soft_clip(libdevice.log((g_norm + floor) / (pg_norm + floor))))
    f20 = pinned.to(tl.float32)
    accs = _accum_feat(accs, f15, W1_SCALAR, 15, W)
    accs = _accum_feat(accs, f16, W1_SCALAR, 16, W)
    accs = _accum_feat(accs, f17, W1_SCALAR, 17, W)
    accs = _accum_feat(accs, f18, W1_SCALAR, 18, W)
    accs = _accum_feat(accs, f19, W1_SCALAR, 19, W)
    accs = _accum_feat(accs, f20, W1_SCALAR, 20, W)

    if HMODE != 0:
        # Channels 21..29 (network._hessian_precond_channels): f_p_global, f_p_local, f_log_h, f_inert, f_aniso.
        px = tl.load(PN + rows * 3 + 0, valid, 0.0)
        py = tl.load(PN + rows * 3 + 1, valid, 0.0)
        pz = tl.load(PN + rows * 3 + 2, valid, 0.0)
        log_h = tl.load(LOGH + rows, valid, 0.0)
        xx = tl.load(HESS + rows * 6 + 0, valid, 0.0)
        yy = tl.load(HESS + rows * 6 + 1, valid, 0.0)
        zz = tl.load(HESS + rows * 6 + 2, valid, 0.0)
        xy = tl.load(HESS + rows * 6 + 3, valid, 0.0)
        xz = tl.load(HESS + rows * 6 + 4, valid, 0.0)
        yz = tl.load(HESS + rows * 6 + 5, valid, 0.0)
        h_trace = tl.maximum((xx + yy + zz) / 3.0, HESS_EPS)
        if HAS_INERT:
            inertia = tl.load(INERT + rows, valid, 0.0)
            inert_ratio = tl.maximum(tl.maximum(inertia, HESS_EPS) / h_trace, HESS_EPS)
            f_inert = tl.where(pinned, 0.0, _soft_clip(libdevice.log(inert_ratio)))
        else:
            f_inert = 0.0 * gx
        frob2 = xx * xx + yy * yy + zz * zz + 2.0 * (xy * xy + xz * xz + yz * yz)
        aniso = tl.maximum(frob2 / tl.maximum(3.0 * h_trace * h_trace, 1e-24) - 1.0, 0.0)
        f_aniso = tl.where(pinned, 0.0, _soft_clip(libdevice.log(aniso + 1e-4)))
        f_log_h = tl.where(pinned, 0.0, _soft_clip(log_h - log_h_mean))
        accs = _accum_feat(accs, _soft_clip(px / p_rms), W1_SCALAR, 21, W)
        accs = _accum_feat(accs, _soft_clip(py / p_rms), W1_SCALAR, 22, W)
        accs = _accum_feat(accs, _soft_clip(pz / p_rms), W1_SCALAR, 23, W)
        accs = _accum_feat(accs, _soft_clip(px / p_local_rms), W1_SCALAR, 24, W)
        accs = _accum_feat(accs, _soft_clip(py / p_local_rms), W1_SCALAR, 25, W)
        accs = _accum_feat(accs, _soft_clip(pz / p_local_rms), W1_SCALAR, 26, W)
        accs = _accum_feat(accs, f_log_h, W1_SCALAR, 27, W)
        accs = _accum_feat(accs, f_inert, W1_SCALAR, 28, W)
        accs = _accum_feat(accs, f_aniso, W1_SCALAR, 29, W)

    x = [_silu(v).to(dtype) for v in accs]
    h = _linear(x, W2, B2, W, W, 0, W, BM, PREC)
    _store(H_OUT, rows, h, W)
    _store(V_OUT, rows, _scale_shift(_normalize(h, W, EPS), GAMMA, BETA, W), W)


# --------------------------------------------------------------------------------------------------
# Stages 4 / 6: graph block (+ optional coarse-skip head on the last coarse step).
# --------------------------------------------------------------------------------------------------
@triton.jit
def v2_graph_block(
    V_IN, NEIGHBORS, BLOCK_DEGREE, INV_DEGREE, H_IN, P, BP, W3, B3, W4, B4,
    GAMMA_OUT, BETA_OUT, H_OUT, V_OUT, SKIP_W, SKIP_B, SKIP_OUT, N,
    W: tl.constexpr, PADDED: tl.constexpr, SENTINEL: tl.constexpr, UNROLL: tl.constexpr, BM: tl.constexpr,
    EPS: tl.constexpr, MLP_CHUNKS: tl.constexpr, MLP_OUT: tl.constexpr, HAS_SKIP: tl.constexpr, PREC: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    ha = _residual_block(V_IN, NEIGHBORS, BLOCK_DEGREE, INV_DEGREE, H_IN, P, BP, W3, B3, W4, B4, pid, rows,
                         W, PADDED, SENTINEL, UNROLL, EPS, MLP_CHUNKS, MLP_OUT, PREC)
    _store(H_OUT, rows, ha, W)
    xn = _normalize(ha, W, EPS)
    _store(V_OUT, rows, _scale_shift(xn, GAMMA_OUT, BETA_OUT, W), W)
    if HAS_SKIP:
        # coarse_skip: coarse_dir = tanh(coarse_update_head(coarse_out_norm(coarse))).
        col = tl.arange(0, 16)
        out = _linear([v.to(SKIP_W.dtype.element_ty) for v in xn], SKIP_W, SKIP_B, 16, W, 0, 16, BM, PREC)[0]
        tl.store(SKIP_OUT + rows[:, None] * 3 + col[None, :], libdevice.tanh(out),
                 mask=(rows < N)[:, None] & (col < 3)[None, :])


@triton.jit
def v2_skip_head(V_IN, SKIP_W, SKIP_B, SKIP_OUT, N,
                 W: tl.constexpr, PADDED: tl.constexpr, BM: tl.constexpr, PREC: tl.constexpr):
    """Standalone coarse-skip head (only used together with the legacy width=96 coarse block kernel)."""
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    dtype = SKIP_W.dtype.element_ty
    xn = _load(V_IN, rows, W, rows < N, 0.0)
    col = tl.arange(0, 16)
    out = _linear([v.to(dtype) for v in xn], SKIP_W, SKIP_B, 16, W, 0, 16, BM, PREC)[0]
    tl.store(SKIP_OUT + rows[:, None] * 3 + col[None, :], libdevice.tanh(out),
             mask=(rows < N)[:, None] & (col < 3)[None, :])


# --------------------------------------------------------------------------------------------------
# Stages 5 / 7: restrict / prolong gather + projection + residual + LayerNorm.
# --------------------------------------------------------------------------------------------------
@triton.jit
def v2_gather_proj_norm(
    V_SRC, NEIGHBORS, BLOCK_DEGREE, INV_DEGREE, H_RES, W_PROJ, B_PROJ, GAMMA_OUT, BETA_OUT, H_OUT, V_OUT, N,
    W: tl.constexpr, PADDED: tl.constexpr, SENTINEL: tl.constexpr, UNROLL: tl.constexpr, BM: tl.constexpr,
    EPS: tl.constexpr, HAS_RESIDUAL: tl.constexpr, PREC: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    m = _mean_gather(V_SRC, NEIGHBORS, BLOCK_DEGREE, INV_DEGREE, pid, rows, W, PADDED, SENTINEL, UNROLL)
    dtype = W_PROJ.dtype.element_ty
    h = _linear([v.to(dtype) for v in m], W_PROJ, B_PROJ, W, W, 0, W, BM, PREC)
    if HAS_RESIDUAL:
        res = _load(H_RES, rows, W, rows < N, 0.0)
        summed = ()
        for i in tl.static_range(0, len(h)):
            summed = summed + (h[i] + res[i],)
        h = summed
    _store(H_OUT, rows, h, W)
    _store(V_OUT, rows, _scale_shift(_normalize(h, W, EPS), GAMMA_OUT, BETA_OUT, W), W)


# --------------------------------------------------------------------------------------------------
# Stage 8: post block + output_norm + mean pool + direction / offset heads + gated latent head.
# --------------------------------------------------------------------------------------------------
@triton.jit
def v2_post_heads(
    V_IN, NEIGHBORS, BLOCK_DEGREE, INV_DEGREE, H_IN, P, BP, W3, B3, W4, B4,
    D1, BD1, D2, BD2, LAT_W, LAT_B, LAT_IN, PIN, POOL, HEAD_OUT, LAT_OUT, N,
    W: tl.constexpr, PADDED: tl.constexpr, SENTINEL: tl.constexpr, UNROLL: tl.constexpr, BM: tl.constexpr,
    EPS: tl.constexpr, MLP_CHUNKS: tl.constexpr, MLP_OUT: tl.constexpr, HAS_BLOCK: tl.constexpr,
    OFFSET_MID: tl.constexpr, OFFSET_HALF: tl.constexpr, PREC: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    if HAS_BLOCK:
        ha = _residual_block(V_IN, NEIGHBORS, BLOCK_DEGREE, INV_DEGREE, H_IN, P, BP, W3, B3, W4, B4, pid, rows,
                             W, PADDED, SENTINEL, UNROLL, EPS, MLP_CHUNKS, MLP_OUT, PREC)
    else:
        ha = _load(H_IN, rows, W, rows < N, 0.0)
    xn = _normalize(ha, W, EPS)
    dtype = D1.dtype.element_ty
    # Mean over vertices of the normalized hidden state, as exact fixed-point int64 partial sums (order independent).
    keep = (rows < N)[:, None]
    for p in tl.static_range(0, W, 64):
        c = p + tl.arange(0, min(64, W - p))
        tl.atomic_add(POOL + c, (tl.sum(tl.where(keep, xn[p // 64], 0.0), 0) * POOL_SCALE).to(tl.int64))
    xd = [v.to(dtype) for v in xn]
    # direction_head: Linear -> SiLU -> Linear(W -> 6): tanh(direction) and the bounded per-vertex offset.
    u = [_silu(v).to(dtype) for v in _linear(xd, D1, BD1, W, W, 0, W, BM, PREC)]
    out = _linear(u, D2, BD2, 16, W, 0, 16, BM, PREC)[0]
    dcol = tl.arange(0, 16)
    head_val = tl.where(
        dcol[None, :] < 3, libdevice.tanh(out),
        OFFSET_MID + OFFSET_HALF * libdevice.tanh(out / OFFSET_HALF),
    )
    tl.store(HEAD_OUT + rows[:, None] * 8 + dcol[None, :], head_val, mask=(dcol < 6)[None, :])
    # latent_head: Linear(W -> 32) -> gated leaky update of the latent state (zero on pinned vertices).
    gate = _sigmoid(_linear(xd, LAT_W, LAT_B, 32, W, 0, 16, BM, PREC)[0] - 1.0)
    cand = libdevice.tanh(_linear(xd, LAT_W, LAT_B, 32, W, 16, 16, BM, PREC)[0])
    prev = tl.load(LAT_IN + rows[:, None] * 16 + dcol[None, :], keep, 0.0)
    pinned = tl.load(PIN + rows, rows < N, 1) != 0
    next_lat = tl.where(pinned[:, None], 0.0, (1.0 - gate) * prev + gate * cand)
    tl.store(LAT_OUT + rows[:, None] * 16 + dcol[None, :], next_lat, mask=keep)


# --------------------------------------------------------------------------------------------------
# Stage 9: global scale head + bounded per-vertex offset + fused coarse-skip prolongation.
# --------------------------------------------------------------------------------------------------
@triton.jit
def v2_finish(
    POOL, HEAD_OUT, LS_IN, RAW, LG_OUT, CDIR, F2C, S1, BS1, S2, BS2, UPDATE, LS_NEW, N, MAX_LOG_SCALE,
    W: tl.constexpr, HAS_SKIP: tl.constexpr, ROWS: tl.constexpr,
):
    col = tl.arange(0, 4)
    # scale_controller(hidden.mean(dim=1)) = 2 tanh(scale_head(mean) / 2) - 1, scale_head = Linear -> SiLU -> Linear(3).
    pooled = ()
    for q in tl.static_range(0, W, 64):
        pooled = pooled + (tl.load(POOL + q + tl.arange(0, min(64, W - q))).to(tl.float32) * (1.0 / POOL_SCALE) / N,)
    ys = ()
    for p in tl.static_range(0, W, 64):
        acc = tl.load(BS1 + p + tl.arange(0, min(64, W - p)))
        for q in tl.static_range(0, W, 64):
            w = tl.load(S1 + (q + tl.arange(0, min(64, W - q)))[:, None] * W + (p + tl.arange(0, min(64, W - p)))[None, :])
            acc = acc + tl.sum(pooled[q // 64][:, None] * w, 0)
        ys = ys + (_silu(acc),)
    z = tl.load(BS2 + col)
    for q in tl.static_range(0, W, 64):
        z = z + tl.sum(ys[q // 64][:, None] * tl.load(S2 + (q + tl.arange(0, min(64, W - q)))[:, None] * 4 + col[None, :]), 0)
    global_ls = tl.minimum(
        tl.maximum(tl.load(LS_IN + col, col < 3, 0.0) + (2.0 * libdevice.tanh(z * 0.5) - 1.0), MIN_LOG_SCALE),
        MAX_LOG_SCALE,
    )
    pid = tl.program_id(0)
    if pid == 0:
        tl.store(LS_NEW + col, global_ls, col < 3)
    rows = pid * ROWS + tl.arange(0, ROWS)
    rmask = (rows < N)[:, None] & (col < 3)[None, :]
    direction = tl.load(HEAD_OUT + rows[:, None] * 8 + col[None, :], rmask, 0.0)
    # HEAD_OUT[3:6] already holds the bounded offset mid + half * tanh(raw / half) (see v2_post_heads).
    local_off = tl.load(HEAD_OUT + rows[:, None] * 8 + (col + 3)[None, :], rmask, 0.0)
    eff = tl.minimum(tl.maximum(global_ls[None, :] + local_off, MIN_LOG_SCALE), MAX_LOG_SCALE)
    upd = libdevice.exp(eff) * direction
    if HAS_SKIP:
        # graph.prolongate(coarse_dir): piecewise-constant inside each aggregate, scaled by the global log_scale.
        c = tl.load(CDIR + tl.load(F2C + rows, rows < N, 0)[:, None] * 3 + col[None, :], rmask, 0.0)
        upd = upd + libdevice.exp(global_ls)[None, :] * c
    tl.store(UPDATE + rows[:, None] * 3 + col[None, :], upd, rmask)
    # History.last_gradient = this step's masked gradient.  RAW is scratch that stage 1 overwrites at the start of
    # the next step, so the public buffer is written here, after every reader of the previous value is done.
    tl.store(LG_OUT + rows[:, None] * 3 + col[None, :],
             tl.load(RAW + rows[:, None] * 3 + col[None, :], rmask, 0.0), rmask)


# --------------------------------------------------------------------------------------------------
# Host side: weight packing, neighbour tables, launch orchestration, CUDA-Graph replay.
# --------------------------------------------------------------------------------------------------
def _pack_norm(norm, device):
    return norm.weight.detach().float().to(device).clone(), norm.bias.detach().float().to(device).clone()


def _pack_block(block_mod, device, dtype):
    """``MeanGraphBlock`` weights: ``mlp[0]`` absorbs ``norm2`` (weight/bias folding, see ``fused._pack_block``)."""
    mlp = block_mod.mlp
    return {
        "p": _pack_weight(block_mod.projection, device, out_dtype=dtype),
        "bp": _pack_bias(block_mod.projection, device),
        "w3": _pack_weight(mlp[0], device, scale=block_mod.norm2.weight, out_dtype=dtype),
        "b3": _pack_bias(mlp[0], device, norm=block_mod.norm2),
        "w4": _pack_weight(mlp[2], device, out_dtype=dtype),
        "b4": _pack_bias(mlp[2], device),
    }


def _default_block(rows: int, width: int, dtype: torch.dtype) -> tuple[int, int]:
    """(BM, num_warps) for the fine-level graph blocks / gathers / heads, tuned on GB10 with CUDA-Graph replay.

    Large meshes are weight-traffic bound and favour BM=64 (half the weight loads per row); small meshes are latency
    bound.  Width 192 and the FP32 mode need a smaller tile or more warps to fit in shared memory / registers.
    """
    if dtype == torch.float32:
        return (32, 4) if (width > 128 or rows < 1500) else (64, 4)
    return (64, 4) if rows >= 1500 else (32, 4)


def _encode_block(rows: int, width: int) -> tuple[int, int]:
    """(BM, num_warps) for the feature-assembly + input-encoder kernel (many FP32 feature registers: 4 warps avoid
    spills for width >= 128)."""
    return (64, 4) if rows >= 2000 else (32, 4)


def _soa_table(members, row_ptr, rows, block, padded, sentinel):
    """``fused._build_soa_table`` re-padded to exactly ``padded`` columns (the stride every kernel indexes with)."""
    nbr, block_degree, inv_degree, table_padded = _build_soa_table(members, row_ptr, rows, block, sentinel=sentinel)
    if table_padded != padded:
        full = torch.full((nbr.shape[0], padded), sentinel, dtype=nbr.dtype, device=nbr.device)
        full[:, :table_padded] = nbr
        nbr = full
    return nbr, block_degree, inv_degree


def _column_chunks(out_features: int) -> int:
    chunks, rem = divmod(out_features, 64)
    if rem:
        raise ValueError(f"MLP hidden size must be a multiple of 64, got {out_features}")
    return chunks


class FusedMultigridOptimizerV2:
    """Fused FP16 (or FP32) Triton inference engine with static buffers and CUDA-Graph replay for Foundation V2
    Multigrid ``LearnedOptimizer`` networks.

    The step interface is that of :class:`nedo.nn.fused_multigrid.FusedMultigridOptimizer`, plus the physics inputs::

        fused = FusedMultigridOptimizerV2.from_model(model, graph, device)
        update, next_history = fused(gradient=g, history=history, pinned=pinned, graph=graph,
                                     hessian6=hess6, inertia_diag=inertia_diag)

    Every intermediate lives in pre-allocated static buffers, so a call performs no allocation and is 100%
    CUDA-Graph capturable.  The returned ``update`` / ``History`` tensors are those static buffers, rewritten in
    place on every step; feeding them straight back in as the next step's ``history`` is supported (alias-safe).
    For zero-overhead replay use :meth:`load` + :meth:`capture` + :meth:`replay`.

    Tuning knobs (``block``, ``coarse_block``, ``encode_block`` = ``(BM, num_warps)`` per kernel class, ``stages``,
    ``gather_unroll``) default to values measured on GB10; ``legacy=True`` selects the width=96 V1 kernels.
    """

    WIDTHS = WIDTHS
    LATENT_DIM = LATENT_DIM

    @staticmethod
    def supports(network, graph=None) -> bool:
        """True when ``network`` (and, if given, ``graph``) matches the supported Foundation V2 architecture."""
        width = getattr(network, "width", 0)
        coarse_block = getattr(network, "coarse_block", None)
        post_block = getattr(network, "post_block", None)
        blocks = getattr(network, "blocks", None)
        post_smooth = bool(getattr(network, "post_smooth", True))
        coarse_skip = bool(getattr(network, "coarse_skip", False))
        hessian_features = getattr(network, "hessian_features", "none")
        latent_head = getattr(network, "latent_head", None)
        coarse_head = getattr(network, "coarse_update_head", None)
        try:
            block0 = blocks[0]
            mlp_modules = [block0.mlp, coarse_block.mlp] + ([post_block.mlp] if post_block is not None else [])
            norms = [block0.norm1, block0.norm2, network.restrict_norm, coarse_block.norm1, coarse_block.norm2,
                     network.coarse_out_norm, network.output_norm]
            if post_block is not None:
                norms += [post_block.norm1, post_block.norm2]
            silu_ok = all(isinstance(m, torch.nn.SiLU) for m in (
                network.input_encoder[1], network.direction_head[1], network.scale_head[1]))
            gelu_ok = all(isinstance(m.mlp[1], torch.nn.GELU) and getattr(m.mlp[1], "approximate", "none") == "none"
                          for m in [block0, coarse_block] + ([post_block] if post_block is not None else []))
            ok = (
                width in WIDTHS
                and getattr(network, "depth", 0) == 1
                and blocks is not None
                and len(blocks) == 1
                and block0.projection.in_features == width
                and block0.projection.out_features == width
                and block0.mlp[0].in_features == width
                and block0.mlp[0].out_features == 4 * width
                and block0.mlp[2].in_features == 4 * width
                and block0.mlp[2].out_features == width
                and getattr(network, "multigrid", False)
                and coarse_block is not None
                and int(getattr(network, "coarse_depth", 0)) >= 1
                and coarse_block.projection.in_features == width
                and coarse_block.mlp[0].out_features == 2 * width
                and coarse_block.mlp[2].in_features == 2 * width
                and (not post_smooth or (post_block is not None and post_block.projection.in_features == width
                                         and post_block.mlp[0].out_features == 2 * width
                                         and post_block.mlp[2].in_features == 2 * width))
                and (post_smooth or post_block is None)
                and getattr(network, "per_vertex_scale", False)
                and getattr(network, "local_features", False)
                and int(getattr(network, "latent_dim", 0)) == LATENT_DIM
                and latent_head is not None
                and latent_head.in_features == width
                and latent_head.out_features == 2 * LATENT_DIM
                and hessian_features in HESSIAN_MODES
                and getattr(network, "step_anchor", "none") == "none"
                and network.input_encoder[0].in_features == 21 + (9 if hessian_features != "none" else 0) + LATENT_DIM
                and network.input_encoder[0].out_features == width
                and network.input_encoder[2].in_features == width
                and network.input_encoder[2].out_features == width
                and network.direction_head[0].in_features == width
                and network.direction_head[-1].out_features == 6
                and network.scale_head[-1].out_features == 3
                and ((coarse_head is not None and coarse_head.in_features == width and coarse_head.out_features == 3)
                     if coarse_skip else coarse_head is None)
                and network.restrict_proj.in_features == width
                and network.restrict_proj.out_features == width
                and network.prolong_proj.in_features == width
                and network.prolong_proj.out_features == width
                and len({float(norm.eps) for norm in norms}) == 1
                and silu_ok
                and gelu_ok
            )
        except (AttributeError, TypeError, IndexError):
            return False
        if not ok:
            return False
        if graph is not None:
            if (getattr(graph, "coarse", None) is None
                    or getattr(graph, "fine_to_coarse", None) is None
                    or getattr(graph, "restrict_members", None) is None
                    or getattr(graph, "restrict_row_ptr", None) is None):
                return False
            if len(graph.row_ptr) - 1 < 1 or len(graph.coarse.row_ptr) - 1 < 1:
                return False
            if int(graph.fine_to_coarse.max()) >= len(graph.coarse.row_ptr) - 1:
                return False
        return True

    def __init__(self, network, graph, vertices=None, *, device=None, dtype=torch.float16, block=None,
                 coarse_block=None, encode_block=None, stages=1, gather_unroll=8, legacy=False):
        """``vertices`` follows the ``FusedMultigridOptimizer(network, graph, vertices)`` contract (it must match
        ``graph``); the target ``device`` may be given in that position instead of, or in addition to, ``device=``."""
        if vertices is not None:
            if isinstance(vertices, (int, torch.SymInt)):
                if int(vertices) != len(graph.row_ptr) - 1:
                    rows = len(graph.row_ptr) - 1
                    raise ValueError(f"vertices={int(vertices)} does not match the graph ({rows} rows)")
            elif device is None:
                device = vertices
        device = torch.device(device) if device is not None else graph.row_ptr.device
        if not self.supports(network, graph):
            raise ValueError("FusedMultigridOptimizerV2 does not support this network/graph configuration")
        if dtype not in (torch.float16, torch.float32):
            raise ValueError(f"dtype must be torch.float16 or torch.float32, got {dtype}")
        if device.type != "cuda":
            raise ValueError("FusedMultigridOptimizerV2 requires a CUDA device")
        self.network = network
        self.graph = graph
        self.device = device
        self.dtype = dtype
        self.width = int(network.width)
        self.vertices = len(graph.row_ptr) - 1
        self.coarse_vertices = len(graph.coarse.row_ptr) - 1
        self.coarse_depth = int(network.coarse_depth)
        self.coarse_skip = bool(network.coarse_skip)
        self.post_smooth = bool(network.post_smooth)
        self.hmode = HESSIAN_MODES[network.hessian_features]
        self.eps = float(network.blocks[0].norm1.eps)
        self.max_log_scale = 1.0e30 if network.max_log_scale is None else float(network.max_log_scale)
        mid = 0.5 * (float(network.offset_min) + float(network.offset_max))
        half = 0.5 * (float(network.offset_max) - float(network.offset_min))
        if not (half > 0.0) or math.isnan(mid):
            raise ValueError("offset_max must be greater than offset_min")
        self.offset = (mid, half)
        # FP16 runs on tensor cores; the FP32 mode must force IEEE FFMA dots (tf32 would only reach ~2e-4).
        self.precision = "ieee" if dtype == torch.float32 else "tf32"
        # `legacy` (width=96 + FP16 only) routes stages 4-7 through the V1 kernels: identical math, slower on GB10.
        self._legacy = bool(legacy) and self.width == 96 and dtype == torch.float16
        self.stages = int(stages)
        self.unroll = int(gather_unroll)

        n, nc, w = self.vertices, self.coarse_vertices, self.width
        if block is None:
            block = _default_block(n, w, dtype)
        if coarse_block is None:
            coarse_block = COARSE_BLOCK
        if encode_block is None:
            encode_block = _encode_block(n, w)
        self.f_block, self.f_warps = int(block[0]), int(block[1])
        self.c_block, self.c_warps = int(coarse_block[0]), int(coarse_block[1])
        self.e_block, self.e_warps = int(encode_block[0]), int(encode_block[1])

        # Coalesced SoA neighbour tables.  Every table a kernel indexes with stride `f_padded` has exactly that many
        # columns (`c_padded` for the coarse level); the sentinel is the all-zero row of the gathered buffer.
        f_padded = triton.cdiv(n, max(self.f_block, self.e_block)) * max(self.f_block, self.e_block)
        c_padded = triton.cdiv(nc, self.c_block) * self.c_block
        self.f_nbr, self.f_bdeg, self.f_invdeg = _soa_table(
            graph.neighbors, graph.row_ptr, n, self.f_block, f_padded, f_padded)
        self.c_nbr, self.c_bdeg, self.c_invdeg = _soa_table(
            graph.coarse.neighbors, graph.coarse.row_ptr, nc, self.c_block, c_padded, c_padded)
        # Restriction gathers fine rows (sentinel = fine zero row) into coarse rows (stride = coarse padding).
        self.r_nbr, self.r_bdeg, self.r_invdeg = _soa_table(
            graph.restrict_members, graph.restrict_row_ptr, nc, self.c_block, c_padded, f_padded)
        if self.e_block == self.f_block:
            self.e_nbr, self.e_bdeg, self.e_invdeg = self.f_nbr, self.f_bdeg, self.f_invdeg
        else:
            self.e_nbr, self.e_bdeg, self.e_invdeg = _soa_table(
                graph.neighbors, graph.row_ptr, n, self.e_block, f_padded, f_padded)
        # Smoothed prolongation: fine neighbours pre-mapped through fine_to_coarse (one gather from the coarse level).
        valid_f = self.f_nbr < n
        p_nbr = torch.full_like(self.f_nbr, c_padded)
        p_nbr[valid_f] = graph.fine_to_coarse[self.f_nbr[valid_f].long()].to(torch.int32)
        self.p_nbr = p_nbr
        self.f2c = graph.fine_to_coarse.to(torch.int32).contiguous()
        self.f_padded, self.c_padded = f_padded, c_padded
        self.f_grid = (triton.cdiv(n, self.f_block),)
        self.c_grid = (triton.cdiv(nc, self.c_block),)
        self.e_grid = (triton.cdiv(n, self.e_block),)

        # --- weights -----------------------------------------------------------------------------------
        enc0 = network.input_encoder[0]
        self.n_scalar = enc0.in_features - LATENT_DIM
        w1_full = enc0.weight.detach().double().T
        self.w1_scalar = w1_full[:self.n_scalar].float().contiguous().to(device)
        self.w1_lat = w1_full[self.n_scalar:].to(dtype).contiguous().to(device)
        self.b1 = _pack_bias(enc0, device)
        self.w2 = _pack_weight(network.input_encoder[2], device, out_dtype=dtype)
        self.b2 = _pack_bias(network.input_encoder[2], device)
        self.b0_gamma, self.b0_beta = _pack_norm(network.blocks[0].norm1, device)
        self.block0 = _pack_block(network.blocks[0], device, dtype)

        self.r_gamma, self.r_beta = _pack_norm(network.restrict_norm, device)
        self.r_w = _pack_weight(network.restrict_proj, device, out_dtype=dtype)
        self.r_b = _pack_bias(network.restrict_proj, device)
        self.c0_gamma, self.c0_beta = _pack_norm(network.coarse_block.norm1, device)
        self.coarse_block = _pack_block(network.coarse_block, device, dtype)
        self.cout_gamma, self.cout_beta = _pack_norm(network.coarse_out_norm, device)
        self.p_w = _pack_weight(network.prolong_proj, device, out_dtype=dtype)
        self.p_b = _pack_bias(network.prolong_proj, device)
        if network.post_block is not None:
            self.post_gamma, self.post_beta = _pack_norm(network.post_block.norm1, device)
            self.post_block = _pack_block(network.post_block, device, dtype)
        else:
            # No post-smoother: output_norm is applied in v2_post_heads, so the prolongation V_OUT is unused.
            self.post_gamma, self.post_beta = torch.ones(w, device=device), torch.zeros(w, device=device)
            self.post_block = None
        if self.coarse_skip:
            self.skip_w = _pack_weight(network.coarse_update_head, device, columns=16, out_dtype=dtype)
            self.skip_b = _pack_bias(network.coarse_update_head, device, size=16)
        else:
            self.skip_w = torch.zeros(16, dtype=dtype, device=device)
            self.skip_b = torch.zeros(16, device=device)

        # output_norm is folded into the three heads that read it (direction_head[0], scale_head[0], latent_head).
        out_norm = network.output_norm
        self.d1 = _pack_weight(network.direction_head[0], device, scale=out_norm.weight, out_dtype=dtype)
        self.bd1 = _pack_bias(network.direction_head[0], device, norm=out_norm)
        self.d2 = _pack_weight(network.direction_head[2], device, columns=16, out_dtype=dtype)
        self.bd2 = _pack_bias(network.direction_head[2], device, size=16)
        self.lat_w = _pack_weight(network.latent_head, device, columns=32, scale=out_norm.weight, out_dtype=dtype)
        self.lat_b = _pack_bias(network.latent_head, device, size=32, norm=out_norm)
        self.s1 = _pack_weight(network.scale_head[0], device, columns=w, rows=w, scale=out_norm.weight,
                               out_dtype=torch.float32)
        self.bs1 = _pack_bias(network.scale_head[0], device, size=w, norm=out_norm)
        self.s2 = _pack_weight(network.scale_head[2], device, columns=4, rows=w, out_dtype=torch.float32)
        self.bs2 = _pack_bias(network.scale_head[2], device, size=4)

        # --- static buffers -----------------------------------------------------------------------------
        self.stat_rows = max(64, triton.next_power_of_2(triton.cdiv(n, 256)))
        self.parts = triton.cdiv(n, self.stat_rows)
        self.parts_p2 = triton.next_power_of_2(self.parts)
        self.stat = torch.zeros(4 * self.parts_p2, device=device)
        self.sums = torch.zeros(3 + 2 * self.parts_p2, device=device)
        self.pool = torch.zeros(w, dtype=torch.int64, device=device)
        self.inv_g_rms = torch.zeros(1, device=device)
        self.ls_in = torch.zeros(4, device=device)

        # Outputs (also returned through History): fixed tensors, rewritten in place on every step.
        self.last_gradient = torch.zeros(1, n, 3, device=device)
        self.update = torch.zeros(1, n, 3, device=device)
        self.log_scale = torch.zeros(1, 1, 3, device=device)
        self.latent = torch.zeros(1, n, LATENT_DIM, device=device)
        # Scratch.
        self.raw = torch.zeros(1, n, 3, device=device)
        self.pn = torch.zeros(n, 3, device=device)
        self.vstat = torch.zeros(f_padded + 1, 4, device=device)
        self.logh = torch.zeros(n, device=device)
        self.head_out = torch.zeros(f_padded, 8, device=device)
        self.cdir = torch.zeros(nc, 3, device=device)
        self.h_f0 = torch.zeros(f_padded, w, dtype=dtype, device=device)
        self.h_f1 = torch.zeros(f_padded, w, dtype=dtype, device=device)
        self.v_f0 = torch.zeros(f_padded + 1, w, dtype=dtype, device=device)
        self.v_f1 = torch.zeros(f_padded + 1, w, dtype=dtype, device=device)
        self.h_c0 = torch.zeros(c_padded, w, dtype=dtype, device=device)
        self.h_c1 = torch.zeros(c_padded, w, dtype=dtype, device=device)
        self.v_c0 = torch.zeros(c_padded + 1, w, dtype=dtype, device=device)
        self.v_c1 = torch.zeros(c_padded + 1, w, dtype=dtype, device=device)
        # Placeholder pointers for kernel arguments that a constexpr flag switches off.
        self._dummy = torch.zeros(16, device=device)
        self._dummy_h = torch.zeros(16, dtype=dtype, device=device)
        self.io = None
        self.cuda_graph = None
        self._feedback = False

    @classmethod
    def from_model(cls, model, graph, device=None, **kwargs) -> "FusedMultigridOptimizerV2":
        """Pack ``model`` (a Foundation V2 ``LearnedOptimizer``, on any device) for ``graph`` onto ``device``.
        Equivalent to ``cls(model, graph, device)``; the V1 form ``cls(model, graph, vertices)`` is accepted too."""
        return cls(model, graph, device, **kwargs)

    # ------------------------------------------------------------------ step interface -----------
    def __call__(self, *, gradient, history, pinned, graph=None, hessian6=None, inertia_diag=None, inv_g_rms=None):
        """One fused optimizer step.

        Same keyword interface as ``FusedMultigridOptimizer`` plus the physics inputs ``hessian6`` (``(V, 6)`` or
        ``(1, V, 6)``) and ``inertia_diag`` (``(V,)`` or ``(1, V)``).  ``inv_g_rms`` may name a 1-element FP32 device
        tensor that receives ``1 / gradient_rms`` (defaults to the engine's own buffer, :attr:`inv_g_rms`).
        Returns ``(update, History)`` backed by the engine's static output buffers.
        """
        if tuple(gradient.shape) != (1, self.vertices, 3):
            raise ValueError(
                f"fused inference requires gradient of shape (1, {self.vertices}, 3), got {tuple(gradient.shape)}")
        if history.latent is None or tuple(history.latent.shape) != (1, self.vertices, LATENT_DIM):
            raise ValueError(f"FusedMultigridOptimizerV2 requires history.latent of shape "
                             f"(1, {self.vertices}, {LATENT_DIM})")
        hess6, inertia = self._physics_inputs(hessian6, inertia_diag)
        inv = self.inv_g_rms if inv_g_rms is None else inv_g_rms
        self._forward(
            gradient, history.last_gradient, history.last_update, history.log_scale, history.latent,
            pinned.view(torch.uint8), hess6, inertia, inv,
        )
        return self.update, History(self.last_gradient, self.update, self.log_scale, self.latent)

    def step(self, gradient, history, pinned, *, hessian6=None, inertia_diag=None, inv_g_rms=None, graph=None):
        """Positional alias of :meth:`__call__` (zero allocation: outputs are the engine's static buffers)."""
        return self(
            gradient=gradient, history=history, pinned=pinned, graph=graph,
            hessian6=hessian6, inertia_diag=inertia_diag, inv_g_rms=inv_g_rms,
        )

    @property
    def history(self) -> History:
        """``History`` view of the static output buffers (valid after a call / :meth:`replay`)."""
        return History(self.last_gradient, self.update, self.log_scale, self.latent)

    def _physics_inputs(self, hessian6, inertia_diag):
        if self.hmode == HESSIAN_MODES["none"]:
            return self._dummy, None
        if hessian6 is None:
            raise ValueError(f"hessian_features={self.network.hessian_features!r} requires hessian6")
        hess6 = hessian6[0] if hessian6.ndim == 3 else hessian6
        if tuple(hess6.shape) != (self.vertices, 6):
            raise ValueError(f"hessian6 must have shape ({self.vertices}, 6), got {tuple(hess6.shape)}")
        if not hess6.is_contiguous():
            hess6 = hess6.contiguous()
        inertia = None
        if inertia_diag is not None:
            inertia = inertia_diag[0] if inertia_diag.ndim == 2 else inertia_diag
            if tuple(inertia.shape) != (self.vertices,):
                raise ValueError(f"inertia_diag must have shape ({self.vertices},), got {tuple(inertia.shape)}")
            if not inertia.is_contiguous():
                inertia = inertia.contiguous()
        return hess6, inertia

    # ------------------------------------------------------------------ static-buffer replay ------
    def init_static(self, *, initial_scale: float | None = None, history: History | None = None,
                    pinned: torch.Tensor | None = None) -> SimpleNamespace:
        """Allocate (once) and optionally initialise the static input buffers used by :meth:`load` /
        :meth:`capture` / :meth:`replay`: ``gradient``, ``last_gradient``, ``last_update``, ``log_scale``,
        ``latent``, ``pinned`` (uint8), ``hessian6``, ``inertia_diag``."""
        n, device = self.vertices, self.device
        if self.io is None:
            if initial_scale is None:
                initial_scale = float(self.network.initial_scale)
            self.io = SimpleNamespace(
                gradient=torch.zeros(1, n, 3, device=device),
                last_gradient=torch.zeros(1, n, 3, device=device),
                last_update=torch.zeros(1, n, 3, device=device),
                log_scale=torch.full((1, 1, 3), math.log(initial_scale), device=device),
                latent=torch.zeros(1, n, LATENT_DIM, device=device),
                pinned=torch.zeros(n, dtype=torch.uint8, device=device),
                hessian6=torch.zeros(n, 6, device=device),
                inertia_diag=torch.zeros(n, device=device),
            )
        if history is not None:
            self.init_static(pinned=pinned)
            self.io.last_gradient.copy_(history.last_gradient)
            self.io.last_update.copy_(history.last_update)
            self.io.log_scale.copy_(history.log_scale.reshape(1, 1, 3))
            self.io.latent.copy_(history.latent)
        elif pinned is not None:
            self.io.pinned.copy_(pinned.view(torch.uint8))
        return self.io

    @torch.no_grad()
    def load(self, gradient=None, history=None, pinned=None, *, hessian6=None, inertia_diag=None):
        """Copy step inputs into the static buffers (async device-to-device copies; graph-capturable)."""
        io = self.init_static(pinned=pinned)
        if gradient is not None:
            io.gradient.copy_(gradient)
        if history is not None:
            self.init_static(history=history)
        if hessian6 is not None:
            io.hessian6.copy_(hessian6[0] if hessian6.ndim == 3 else hessian6)
        if inertia_diag is not None:
            io.inertia_diag.copy_(inertia_diag[0] if inertia_diag.ndim == 2 else inertia_diag)
        return self

    def capture(self, *, warmup: int = 2, feedback: bool = False) -> "FusedMultigridOptimizerV2":
        """Warm up (JIT compile), then capture one fused step over the static input buffers into a CUDA graph.

        With ``feedback=True`` the graph also copies the new ``last_gradient`` / ``log_scale`` / ``latent`` /
        ``update`` back into the static history inputs, turning :meth:`replay` into a self-contained recurrent
        step: write ``io.gradient`` (and the physics inputs), replay, read :attr:`update`.  Leave it off when the
        caller replaces the applied update (constraints / projection) between steps.
        """
        io = self.init_static()
        self._feedback = bool(feedback)
        torch.cuda.synchronize()
        # The warm-up / capture runs must not consume the caller's state: restore the input buffers afterwards.
        names = ("gradient", "last_gradient", "last_update", "log_scale", "latent", "pinned", "hessian6",
                 "inertia_diag")
        snapshot = {name: getattr(io, name).clone() for name in names}
        for _ in range(warmup):
            self._run_static()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.device(self.device), torch.cuda.graph(graph):
            self._run_static()
        for name in names:
            getattr(io, name).copy_(snapshot[name])
        self.cuda_graph = graph
        return self

    def replay(self) -> History:
        """Replay the captured step (no host work, no allocation).  Inputs are whatever is in the static buffers;
        outputs land in :attr:`update`, :attr:`last_gradient`, :attr:`log_scale`, :attr:`latent`."""
        if self.cuda_graph is None:
            raise RuntimeError("call capture() before replay()")
        self.cuda_graph.replay()
        return self.history

    def _run_static(self):
        io = self.io
        hess6, inertia = self._physics_inputs(io.hessian6, io.inertia_diag)
        self._forward(io.gradient, io.last_gradient, io.last_update, io.log_scale, io.latent,
                      io.pinned, hess6, inertia, self.inv_g_rms)
        if getattr(self, "_feedback", False):
            io.last_gradient.copy_(self.last_gradient)
            io.last_update.copy_(self.update)
            io.log_scale.copy_(self.log_scale)
            io.latent.copy_(self.latent)

    # ------------------------------------------------------------------ fused pipeline -------------
    def _forward(self, G, LG, LU, LS, LAT, PIN, HESS, INERT, INV):
        n, nc, w = self.vertices, self.coarse_vertices, self.width
        hmode = self.hmode
        has_inert = hmode != 0 and INERT is not None
        hess = HESS if hmode != 0 else self._dummy
        inert = INERT if has_inert else self._dummy
        parts, partsp = self.parts, self.parts_p2
        eps, prec, unroll = self.eps, self.precision, self.unroll

        # 1. Masked gradient + Newton step + per-vertex stats + per-part peaks (zeroes POOL, stashes log_scale).
        #    No FMA contraction: the 3x3 solve is evaluated op-by-op exactly like torch's solve_sym3x3.
        v2_reduce_a[(parts,)](
            G, PIN, hess, self.raw, self.pn, self.vstat, self.logh, self.stat, self.pool, LS, self.ls_in, n,
            W=w, ROWS=self.stat_rows, PARTS=partsp, HMODE=hmode, num_warps=4, enable_fp_fusion=False,
        )
        # 2. Global peaks -> peak-scaled partial sums of squares.
        v2_reduce_b[(parts,)](
            self.raw, self.pn, self.stat, self.sums, n, parts,
            ROWS=self.stat_rows, PARTS=partsp, HMODE=hmode, num_warps=4,
        )
        # 3. Global RMS + 21 local + 9 Hessian + 16 latent features -> input_encoder -> blocks[0].norm1.
        v2_encode[self.e_grid](
            self.raw, self.pn, self.vstat, self.logh, hess, inert, LG, LU, LS, LAT, PIN, self.stat, self.sums,
            self.e_nbr, self.e_bdeg, self.e_invdeg,
            self.w1_scalar, self.w1_lat, self.b1, self.w2, self.b2, self.b0_gamma, self.b0_beta,
            self.h_f0, self.v_f0, INV, n, parts,
            W=w, HMODE=hmode, HAS_INERT=has_inert, PADDED=self.f_padded, BM=self.e_block, EPS=eps,
            PARTS=partsp, PREC=prec, num_warps=self.e_warps, num_stages=1,
        )
        # 4. Fine pre-smooth block0 (4x MLP) + restrict_norm.
        self._block(
            self.v_f0, self.f_nbr, self.f_bdeg, self.f_invdeg, self.h_f0, self.block0,
            self.r_gamma, self.r_beta, self.h_f1, self.v_f1, n, self.f_padded, self.f_block, self.f_warps, 4 * w,
        )
        # 5. Restrict + restrict_proj + coarse_block.norm1.
        self._gather(
            self.v_f1, self.r_nbr, self.r_bdeg, self.r_invdeg, None, self.r_w, self.r_b,
            self.c0_gamma, self.c0_beta, self.h_c0, self.v_c0, nc, self.c_padded, self.c_block, self.c_warps,
            self.f_padded,
        )
        # 6. Weight-tied coarse block (2x MLP), ping-pong; the last step folds the coarse-skip head.
        h_in, v_in, h_out, v_out = self.h_c0, self.v_c0, self.h_c1, self.v_c1
        for step_idx in range(self.coarse_depth):
            is_last = step_idx == self.coarse_depth - 1
            with_skip = is_last and self.coarse_skip
            self._block(
                v_in, self.c_nbr, self.c_bdeg, self.c_invdeg, h_in, self.coarse_block,
                self.cout_gamma if is_last else self.c0_gamma,
                self.cout_beta if is_last else self.c0_beta,
                h_out, v_out, nc, self.c_padded, self.c_block, self.c_warps, 2 * w,
                skip=(self.skip_w, self.skip_b, self.cdir) if (with_skip and not self._legacy) else None,
            )
            h_in, v_in, h_out, v_out = h_out, v_out, h_in, v_in
        if self.coarse_skip and self._legacy:
            v2_skip_head[self.c_grid](
                v_in, self.skip_w, self.skip_b, self.cdir, nc,
                W=w, PADDED=self.c_padded, BM=self.c_block, PREC=prec, num_warps=self.c_warps, num_stages=self.stages,
            )
        # 7. Smoothed prolongation + prolong_proj + residual (+ post_block.norm1).
        self._gather(
            v_in, self.p_nbr, self.f_bdeg, self.f_invdeg, self.h_f1, self.p_w, self.p_b,
            self.post_gamma, self.post_beta, self.h_f0, self.v_f0, n, self.f_padded, self.f_block, self.f_warps,
            self.c_padded,
        )
        # 8. Post block + output_norm + mean pool + direction/offset + gated latent.
        mid, half = self.offset
        if self.post_block is not None:
            pb = self.post_block
            block_args = (
                self.v_f0, self.f_nbr, self.f_bdeg, self.f_invdeg, self.h_f0,
                pb["p"], pb["bp"], pb["w3"], pb["b3"], pb["w4"], pb["b4"],
            )
            has_block, mlp_chunks, mlp_out = True, _column_chunks(2 * w), 2 * w
        else:
            block_args = (
                self._dummy_h, self.f_nbr, self.f_bdeg, self.f_invdeg, self.h_f0,
                self._dummy_h, self._dummy, self._dummy_h, self._dummy, self._dummy_h, self._dummy,
            )
            has_block, mlp_chunks, mlp_out = False, 1, 64
        v2_post_heads[self.f_grid](
            *block_args,
            self.d1, self.bd1, self.d2, self.bd2, self.lat_w, self.lat_b, LAT, PIN,
            self.pool, self.head_out, self.latent, n,
            W=w, PADDED=self.f_padded, SENTINEL=self.f_padded, UNROLL=unroll, BM=self.f_block, EPS=eps,
            MLP_CHUNKS=mlp_chunks, MLP_OUT=mlp_out, HAS_BLOCK=has_block,
            OFFSET_MID=mid, OFFSET_HALF=half, PREC=prec, num_warps=self.f_warps, num_stages=self.stages,
        )
        # 9. Global scale head + bounded per-vertex offset + fused coarse-skip prolongation.
        v2_finish[(triton.cdiv(n, 512),)](
            self.pool, self.head_out, self.ls_in, self.raw, self.last_gradient, self.cdir, self.f2c,
            self.s1, self.bs1, self.s2, self.bs2, self.update, self.log_scale, n, self.max_log_scale,
            W=w, HAS_SKIP=self.coarse_skip, ROWS=512, num_warps=4,
        )

    def _block(self, v_in, nbr, bdeg, invdeg, h_in, blk, gamma, beta, h_out, v_out, n, padded, bm, warps,
               mlp_out, skip=None):
        """One ``MeanGraphBlock`` + LayerNorm over a graph level (``skip`` = coarse-skip head arguments, if any)."""
        grid = (triton.cdiv(n, bm),)
        chunks = _column_chunks(mlp_out)
        if self._legacy and skip is None:
            fused_graph_block[grid](
                v_in, nbr, bdeg, invdeg, h_in, blk["p"], blk["bp"], blk["w3"], blk["b3"], blk["w4"], blk["b4"],
                gamma, beta, h_out, v_out, padded, bm, self.eps, chunks, mlp_out,
                num_warps=warps, num_stages=self.stages,
            )
        else:
            skip_w, skip_b, skip_out = skip if skip is not None else (self._dummy_h, self._dummy, self._dummy)
            v2_graph_block[grid](
                v_in, nbr, bdeg, invdeg, h_in, blk["p"], blk["bp"], blk["w3"], blk["b3"], blk["w4"], blk["b4"],
                gamma, beta, h_out, v_out, skip_w, skip_b, skip_out, n,
                W=self.width, PADDED=padded, SENTINEL=padded, UNROLL=self.unroll, BM=bm, EPS=self.eps,
                MLP_CHUNKS=chunks, MLP_OUT=mlp_out, HAS_SKIP=skip is not None, PREC=self.precision,
                num_warps=warps, num_stages=self.stages,
            )

    def _gather(self, v_src, nbr, bdeg, invdeg, h_res, w_proj, b_proj, gamma, beta, h_out, v_out, n, padded, bm,
                warps, sentinel):
        """Row-mean gather + Linear (+ residual) + LayerNorm (restrict or smoothed prolongation)."""
        grid = (triton.cdiv(n, bm),)
        h_res_arg = self.h_f1 if h_res is None else h_res
        if self._legacy:
            fused_gather_proj_norm[grid](
                v_src, nbr, bdeg, invdeg, h_res_arg, w_proj, b_proj, gamma, beta,
                h_out, v_out, padded, bm, self.eps, h_res is not None,
                num_warps=warps, num_stages=self.stages,
            )
        else:
            v2_gather_proj_norm[grid](
                v_src, nbr, bdeg, invdeg, h_res_arg, w_proj, b_proj, gamma, beta,
                h_out, v_out, n,
                W=self.width, PADDED=padded, SENTINEL=sentinel, UNROLL=self.unroll, BM=bm, EPS=self.eps,
                HAS_RESIDUAL=h_res is not None, PREC=self.precision,
                num_warps=warps, num_stages=self.stages,
            )
