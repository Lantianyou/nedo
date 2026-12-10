"""Fused FP16 Triton inference pipeline for MultigridOptimizer(width=96, depth=1).

Pipeline per solver iteration (batch size 1, 100% CUDA-Graph capturable):
1. fused_reduce_sq:     mask pinned gradients, compute global RMS stats + safe per-vertex RMS, zero POOL.
2. fused_local_encode:  1-hop local RMS + 21 local features + 16 latent -> input_encoder + block0.norm1.
3. fused_graph_block:   fine pre-smooth block0 (4x MLP) + restrict_norm.
4. fused_gather_proj:   restrict to coarse + restrict_proj + coarse_block.norm1.
5. fused_graph_block xD: weight-tied coarse MeanGraphBlock (2x MLP, D steps on tiny coarse graph) + coarse_out_norm.
6. fused_gather_proj:   smoothed prolongation (1-hop gather of coarse_out) + prolong_proj + residual + post.norm1.
7. fused_post_heads:    post_block (2x MLP) + output_norm + POOL + merged direction/offset head + gated latent_head.
8. fused_finish_offset: global scale_head + bounded per-vertex offset -> final FP32 update.
"""
import torch
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as libdevice

from ..state import History
from .fused import (
    MIN_LOG_SCALE,
    POOL_SCALE,
    TINY,
    WIDTH,
    _gelu,
    _linear,
    _normalize,
    _pack_bias,
    _pack_weight,
    _silu,
    _weights,
)
from .multigrid import LATENT_DIM, MultigridOptimizer

_REL_CLAMP = tl.constexpr(1e18)


def _build_soa_table(members: torch.Tensor, row_ptr: torch.Tensor, n_rows: int, block: int, sentinel: int):
    """Build coalesced SoA neighbor table (degree, padded) + per-block max degree to skip padded slots."""
    device = row_ptr.device
    padded = triton.cdiv(n_rows, block) * block
    counts = row_ptr[1:] - row_ptr[:-1]
    degree = max(int(counts.max()), 1) if n_rows > 0 else 1
    table = torch.full((degree, padded), sentinel, dtype=torch.int32, device=device)
    if len(members) > 0:
        rows = torch.repeat_interleave(torch.arange(n_rows, device=device), counts)
        slots = torch.arange(len(rows), device=device) - row_ptr[rows]
        table[slots, rows] = members.to(torch.int32)
    padded_counts = torch.zeros(padded, dtype=torch.int32, device=device)
    padded_counts[:n_rows] = counts.to(torch.int32)
    block_degree = padded_counts.view(-1, block).amax(dim=1).clamp_min(1).contiguous()
    inv_degree = torch.ones(padded, device=device)
    inv_degree[:n_rows] = 1.0 / counts.clamp_min(1)
    return table, block_degree, inv_degree, padded


@triton.jit
def _soft_clip(x):
    return 10.0 * libdevice.tanh(x * 0.1)


@triton.jit
def _safe_norm3(ax, ay, az):
    peak = tl.maximum(tl.abs(ax), tl.maximum(tl.abs(ay), tl.abs(az)))
    inv = 1.0 / tl.where(peak > 0.0, peak, 1.0)
    sx = ax * inv
    sy = ay * inv
    sz = az * inv
    return peak * tl.sqrt(sx * sx + sy * sy + sz * sz)


@triton.jit
def _safe_cos3(ax, ay, az, bx, by, bz, an, bn):
    a_scale = tl.maximum(an, 1.0)
    b_scale = tl.maximum(bn, 1.0)
    inv_a = 1.0 / a_scale
    inv_b = 1.0 / b_scale
    dot = (ax * inv_a) * (bx * inv_b) + (ay * inv_a) * (by * inv_b) + (az * inv_a) * (bz * inv_b)
    reg = tl.maximum(1e-12 * inv_a * inv_b, TINY)
    return dot / ((an * inv_a) * (bn * inv_b) + reg)


@triton.jit
def _accum_feat(acc_a, acc_b, feat, W1, k: tl.constexpr, ca, cb):
    wa = tl.load(W1 + k * 96 + ca).to(tl.float32)
    wb = tl.load(W1 + k * 96 + cb).to(tl.float32)
    return acc_a + feat[:, None] * wa[None, :], acc_b + feat[:, None] * wb[None, :]


@triton.jit
def _graph_block(
    V_IN, NEIGHBORS, BLOCK_DEGREE, INV_DEGREE, H_IN,
    P, BP, W3, B3, W4, B4,
    pid, rows, ca, cb,
    PADDED: tl.constexpr, BM: tl.constexpr, EPS: tl.constexpr,
    MLP_CHUNKS: tl.constexpr, MLP_OUT: tl.constexpr,
):
    dtype = W3.dtype.element_ty
    ma = tl.zeros((BM, 64), tl.float32)
    mb = tl.zeros((BM, 32), tl.float32)
    deg_limit = tl.load(BLOCK_DEGREE + pid)
    for slot in range(deg_limit):
        src = tl.load(NEIGHBORS + slot * PADDED + rows)
        ma += tl.load(V_IN + src[:, None] * 96 + ca[None, :]).to(tl.float32)
        mb += tl.load(V_IN + src[:, None] * 96 + cb[None, :]).to(tl.float32)
    inverse = tl.load(INV_DEGREE + rows)[:, None]
    pa = (ma * inverse).to(dtype)
    pb = (mb * inverse).to(dtype)

    ra = tl.load(H_IN + rows[:, None] * 96 + ca[None, :]).to(tl.float32) + _linear(pa, pb, P, BP, 0, 96, 64)
    rb = tl.load(H_IN + rows[:, None] * 96 + cb[None, :]).to(tl.float32) + _linear(pa, pb, P, BP, 64, 96, 32)
    xa, xb = _normalize(ra, rb, EPS)
    xa = xa.to(dtype)
    xb = xb.to(dtype)

    ha = tl.zeros((BM, 64), tl.float32)
    hb = tl.zeros((BM, 32), tl.float32)
    for chunk in range(MLP_CHUNKS):
        t = _gelu(_linear(xa, xb, W3, B3, chunk * 64, MLP_OUT, 64)).to(dtype)
        ha = tl.dot(t, _weights(W4, chunk * 64, 0, 96, 64, 64), ha, out_dtype=tl.float32)
        hb = tl.dot(t, _weights(W4, chunk * 64, 64, 96, 64, 32), hb, out_dtype=tl.float32)
    ha += tl.load(B4 + ca)[None, :] + ra
    hb += tl.load(B4 + cb)[None, :] + rb
    return ha, hb


@triton.jit
def fused_reduce_sq(G, PIN, RAW, G_RMS, STAT, POOL, N, PARTS: tl.constexpr, ROWS: tl.constexpr):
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

    # Overflow/underflow-safe per-vertex RMS = sqrt((gx^2 + gy^2 + gz^2) / 3).
    row_max = tl.maximum(tl.abs(gx), tl.maximum(tl.abs(gy), tl.abs(gz)))
    inv_row = 1.0 / tl.where(row_max > 0.0, row_max, 1.0)
    rx = gx * inv_row
    ry = gy * inv_row
    rz = gz * inv_row
    tl.store(G_RMS + rows, row_max * tl.sqrt((rx * rx + ry * ry + rz * rz) * (1.0 / 3.0)), valid)

    peak = tl.max(row_max, 0)
    inv_peak = 1.0 / tl.where(peak > 0.0, peak, 1.0)
    sx = gx * inv_peak
    sy = gy * inv_peak
    sz = gz * inv_peak
    tl.store(STAT + pid, peak)
    tl.store(STAT + PARTS + pid, tl.sum(sx * sx + sy * sy + sz * sz, 0))
    tl.store(STAT + 2 * PARTS + pid, tl.sum(free.to(tl.float32), 0))
    if pid == 0:
        tl.store(POOL + tl.arange(0, 128), tl.zeros((128,), tl.int64))


@triton.jit
def fused_local_encode(
    RAW, G_RMS, LG, LU, LS, LAT, PIN, STAT, NEIGHBORS, BLOCK_DEGREE, INV_DEGREE,
    W1_SCALAR, W1_LAT, B1, W2, B2, GAMMA, BETA, H0, V0,
    N, NPARTS, PARTS: tl.constexpr, PADDED: tl.constexpr, BM: tl.constexpr, EPS: tl.constexpr,
):
    part = tl.arange(0, PARTS)
    peaks = tl.load(STAT + part, part < NPARTS, 0.0)
    squares = tl.load(STAT + PARTS + part, part < NPARTS, 0.0)
    free = tl.load(STAT + 2 * PARTS + part, part < NPARTS, 0.0)
    peak = tl.max(peaks, 0)
    ratio = peaks / tl.where(peak > 0.0, peak, 1.0)
    mean_square = tl.sum(squares * ratio * ratio, 0) / tl.maximum(3.0 * tl.sum(free, 0), 1.0)
    rms = tl.maximum(peak * tl.sqrt(tl.maximum(mean_square, TINY)), TINY)
    inv_rms = 1.0 / rms

    pid = tl.program_id(0)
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

    s0 = tl.maximum(tl.exp(tl.load(LS + 0)), TINY)
    s1 = tl.maximum(tl.exp(tl.load(LS + 1)), TINY)
    s2 = tl.maximum(tl.exp(tl.load(LS + 2)), TINY)
    u_mean = tl.maximum((s0 + s1 + s2) * (1.0 / 3.0), TINY)
    inv_u_mean = 1.0 / u_mean

    # Globally normalized vectors so all local diagnostics are immune to FP32 overflow/underflow.
    # Clamp ratios so a sudden drop from non-zero gradient to exact 0 cannot overflow to inf -> NaN.
    gx_r = gx * inv_rms
    gy_r = gy * inv_rms
    gz_r = gz * inv_rms
    pgx_r = tl.clamp(pgx * inv_rms, -_REL_CLAMP, _REL_CLAMP)
    pgy_r = tl.clamp(pgy * inv_rms, -_REL_CLAMP, _REL_CLAMP)
    pgz_r = tl.clamp(pgz * inv_rms, -_REL_CLAMP, _REL_CLAMP)
    ux_r = tl.clamp(ux * inv_u_mean, -_REL_CLAMP, _REL_CLAMP)
    uy_r = tl.clamp(uy * inv_u_mean, -_REL_CLAMP, _REL_CLAMP)
    uz_r = tl.clamp(uz * inv_u_mean, -_REL_CLAMP, _REL_CLAMP)

    # 1-hop local RMS relative to global rms
    nbr_sq = tl.zeros((BM,), tl.float32)
    deg_limit = tl.load(BLOCK_DEGREE + pid)
    for slot in range(deg_limit):
        src = tl.load(NEIGHBORS + slot * PADDED + rows)
        gr = tl.load(G_RMS + src) * inv_rms
        nbr_sq += gr * gr
    nbr_sq *= tl.load(INV_DEGREE + rows)
    local_rms_rel = tl.maximum(tl.sqrt(tl.maximum(nbr_sq, 0.0)), 1e-6)
    inv_lrms_rel = 1.0 / local_rms_rel

    g_norm = _safe_norm3(gx_r, gy_r, gz_r)
    pg_norm = _safe_norm3(pgx_r, pgy_r, pgz_r)
    u_norm = _safe_norm3(ux_r, uy_r, uz_r)
    dg_norm = _safe_norm3(gx_r - pgx_r, gy_r - pgy_r, gz_r - pgz_r)

    ca = tl.arange(0, 64)
    cb = 64 + tl.arange(0, 32)
    dtype = W2.dtype.element_ty

    # Latent channels (16) via tensor-core dot
    lcol = tl.arange(0, 16)
    lat = tl.load(LAT + rows[:, None] * 16 + lcol[None, :], valid[:, None], 0.0)
    lat = tl.where(free_v[:, None], lat, 0.0).to(dtype)
    acc_a = tl.dot(lat, _weights(W1_LAT, 0, 0, 96, 16, 64), out_dtype=tl.float32) + tl.load(B1 + ca)[None, :]
    acc_b = tl.dot(lat, _weights(W1_LAT, 0, 64, 96, 16, 32), out_dtype=tl.float32) + tl.load(B1 + cb)[None, :]

    # Accumulate 21 scalar features (9 base + 12 local diagnostics)
    acc_a, acc_b = _accum_feat(acc_a, acc_b, _soft_clip(gx_r), W1_SCALAR, 0, ca, cb)
    acc_a, acc_b = _accum_feat(acc_a, acc_b, _soft_clip(gy_r), W1_SCALAR, 1, ca, cb)
    acc_a, acc_b = _accum_feat(acc_a, acc_b, _soft_clip(gz_r), W1_SCALAR, 2, ca, cb)
    acc_a, acc_b = _accum_feat(acc_a, acc_b, _soft_clip(pgx_r), W1_SCALAR, 3, ca, cb)
    acc_a, acc_b = _accum_feat(acc_a, acc_b, _soft_clip(pgy_r), W1_SCALAR, 4, ca, cb)
    acc_a, acc_b = _accum_feat(acc_a, acc_b, _soft_clip(pgz_r), W1_SCALAR, 5, ca, cb)
    acc_a, acc_b = _accum_feat(acc_a, acc_b, _soft_clip(tl.clamp(ux / s0, -_REL_CLAMP, _REL_CLAMP)), W1_SCALAR, 6, ca, cb)
    acc_a, acc_b = _accum_feat(acc_a, acc_b, _soft_clip(tl.clamp(uy / s1, -_REL_CLAMP, _REL_CLAMP)), W1_SCALAR, 7, ca, cb)
    acc_a, acc_b = _accum_feat(acc_a, acc_b, _soft_clip(tl.clamp(uz / s2, -_REL_CLAMP, _REL_CLAMP)), W1_SCALAR, 8, ca, cb)
    acc_a, acc_b = _accum_feat(acc_a, acc_b, _soft_clip(gx_r * inv_lrms_rel), W1_SCALAR, 9, ca, cb)
    acc_a, acc_b = _accum_feat(acc_a, acc_b, _soft_clip(gy_r * inv_lrms_rel), W1_SCALAR, 10, ca, cb)
    acc_a, acc_b = _accum_feat(acc_a, acc_b, _soft_clip(gz_r * inv_lrms_rel), W1_SCALAR, 11, ca, cb)
    acc_a, acc_b = _accum_feat(
        acc_a, acc_b, _soft_clip(tl.clamp(pgx_r * inv_lrms_rel, -1e4, 1e4)), W1_SCALAR, 12, ca, cb,
    )
    acc_a, acc_b = _accum_feat(
        acc_a, acc_b, _soft_clip(tl.clamp(pgy_r * inv_lrms_rel, -1e4, 1e4)), W1_SCALAR, 13, ca, cb,
    )
    acc_a, acc_b = _accum_feat(
        acc_a, acc_b, _soft_clip(tl.clamp(pgz_r * inv_lrms_rel, -1e4, 1e4)), W1_SCALAR, 14, ca, cb,
    )
    f15 = tl.where(pinned, 0.0, _soft_clip(libdevice.log(local_rms_rel)))
    acc_a, acc_b = _accum_feat(acc_a, acc_b, f15, W1_SCALAR, 15, ca, cb)
    f16 = _safe_cos3(gx_r, gy_r, gz_r, pgx_r, pgy_r, pgz_r, g_norm, pg_norm)
    acc_a, acc_b = _accum_feat(acc_a, acc_b, f16, W1_SCALAR, 16, ca, cb)
    f17 = _safe_cos3(gx_r, gy_r, gz_r, ux_r, uy_r, uz_r, g_norm, u_norm)
    acc_a, acc_b = _accum_feat(acc_a, acc_b, f17, W1_SCALAR, 17, ca, cb)
    f18 = tl.where(pinned, 0.0, _soft_clip(libdevice.log(dg_norm + 1e-6) - libdevice.log(g_norm + 1e-6)))
    acc_a, acc_b = _accum_feat(acc_a, acc_b, f18, W1_SCALAR, 18, ca, cb)
    f19 = tl.where(pinned, 0.0, _soft_clip(libdevice.log(g_norm + 1e-6) - libdevice.log(pg_norm + 1e-6)))
    acc_a, acc_b = _accum_feat(acc_a, acc_b, f19, W1_SCALAR, 19, ca, cb)
    f20 = tl.where(pinned, 1.0, 0.0)
    acc_a, acc_b = _accum_feat(acc_a, acc_b, f20, W1_SCALAR, 20, ca, cb)

    xa = _silu(acc_a).to(dtype)
    xb = _silu(acc_b).to(dtype)
    ha = _linear(xa, xb, W2, B2, 0, 96, 64)
    hb = _linear(xa, xb, W2, B2, 64, 96, 32)
    tl.store(H0 + rows[:, None] * 96 + ca[None, :], ha.to(H0.dtype.element_ty))
    tl.store(H0 + rows[:, None] * 96 + cb[None, :], hb.to(H0.dtype.element_ty))

    ha, hb = _normalize(ha, hb, EPS)
    ha = ha * tl.load(GAMMA + ca)[None, :] + tl.load(BETA + ca)[None, :]
    hb = hb * tl.load(GAMMA + cb)[None, :] + tl.load(BETA + cb)[None, :]
    tl.store(V0 + rows[:, None] * 96 + ca[None, :], ha.to(V0.dtype.element_ty))
    tl.store(V0 + rows[:, None] * 96 + cb[None, :], hb.to(V0.dtype.element_ty))


@triton.jit
def fused_graph_block(
    V_IN, NEIGHBORS, BLOCK_DEGREE, INV_DEGREE, H_IN,
    P, BP, W3, B3, W4, B4, GAMMA_OUT, BETA_OUT, H_OUT, V_OUT,
    PADDED: tl.constexpr, BM: tl.constexpr, EPS: tl.constexpr,
    MLP_CHUNKS: tl.constexpr, MLP_OUT: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    ca = tl.arange(0, 64)
    cb = 64 + tl.arange(0, 32)
    ha, hb = _graph_block(
        V_IN, NEIGHBORS, BLOCK_DEGREE, INV_DEGREE, H_IN,
        P, BP, W3, B3, W4, B4,
        pid, rows, ca, cb, PADDED, BM, EPS, MLP_CHUNKS, MLP_OUT,
    )
    tl.store(H_OUT + rows[:, None] * 96 + ca[None, :], ha.to(H_OUT.dtype.element_ty))
    tl.store(H_OUT + rows[:, None] * 96 + cb[None, :], hb.to(H_OUT.dtype.element_ty))

    ha, hb = _normalize(ha, hb, EPS)
    ha = ha * tl.load(GAMMA_OUT + ca)[None, :] + tl.load(BETA_OUT + ca)[None, :]
    hb = hb * tl.load(GAMMA_OUT + cb)[None, :] + tl.load(BETA_OUT + cb)[None, :]
    tl.store(V_OUT + rows[:, None] * 96 + ca[None, :], ha.to(V_OUT.dtype.element_ty))
    tl.store(V_OUT + rows[:, None] * 96 + cb[None, :], hb.to(V_OUT.dtype.element_ty))


@triton.jit
def fused_gather_proj_norm(
    V_SRC, NEIGHBORS, BLOCK_DEGREE, INV_DEGREE, H_RES,
    W_PROJ, B_PROJ, GAMMA_OUT, BETA_OUT, H_OUT, V_OUT,
    PADDED: tl.constexpr, BM: tl.constexpr, EPS: tl.constexpr, HAS_RESIDUAL: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    ca = tl.arange(0, 64)
    cb = 64 + tl.arange(0, 32)
    dtype = W_PROJ.dtype.element_ty

    ma = tl.zeros((BM, 64), tl.float32)
    mb = tl.zeros((BM, 32), tl.float32)
    deg_limit = tl.load(BLOCK_DEGREE + pid)
    for slot in range(deg_limit):
        src = tl.load(NEIGHBORS + slot * PADDED + rows)
        ma += tl.load(V_SRC + src[:, None] * 96 + ca[None, :]).to(tl.float32)
        mb += tl.load(V_SRC + src[:, None] * 96 + cb[None, :]).to(tl.float32)
    inverse = tl.load(INV_DEGREE + rows)[:, None]
    pa = (ma * inverse).to(dtype)
    pb = (mb * inverse).to(dtype)

    ha = _linear(pa, pb, W_PROJ, B_PROJ, 0, 96, 64)
    hb = _linear(pa, pb, W_PROJ, B_PROJ, 64, 96, 32)
    if HAS_RESIDUAL:
        ha += tl.load(H_RES + rows[:, None] * 96 + ca[None, :]).to(tl.float32)
        hb += tl.load(H_RES + rows[:, None] * 96 + cb[None, :]).to(tl.float32)

    tl.store(H_OUT + rows[:, None] * 96 + ca[None, :], ha.to(H_OUT.dtype.element_ty))
    tl.store(H_OUT + rows[:, None] * 96 + cb[None, :], hb.to(H_OUT.dtype.element_ty))

    ha, hb = _normalize(ha, hb, EPS)
    ha = ha * tl.load(GAMMA_OUT + ca)[None, :] + tl.load(BETA_OUT + ca)[None, :]
    hb = hb * tl.load(GAMMA_OUT + cb)[None, :] + tl.load(BETA_OUT + cb)[None, :]
    tl.store(V_OUT + rows[:, None] * 96 + ca[None, :], ha.to(V_OUT.dtype.element_ty))
    tl.store(V_OUT + rows[:, None] * 96 + cb[None, :], hb.to(V_OUT.dtype.element_ty))


@triton.jit
def fused_post_heads(
    V_IN, NEIGHBORS, BLOCK_DEGREE, INV_DEGREE, H_IN,
    P, BP, W3, B3, W4, B4,
    D1, BD1, D2, BD2,
    LAT_W, LAT_B, LAT_IN, PIN,
    POOL, HEAD_OUT, LAT_OUT,
    N, PADDED: tl.constexpr, BM: tl.constexpr, EPS: tl.constexpr,
    MLP_CHUNKS: tl.constexpr, MLP_OUT: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    ca = tl.arange(0, 64)
    cb = 64 + tl.arange(0, 32)
    dtype = W3.dtype.element_ty

    ha, hb = _graph_block(
        V_IN, NEIGHBORS, BLOCK_DEGREE, INV_DEGREE, H_IN,
        P, BP, W3, B3, W4, B4,
        pid, rows, ca, cb, PADDED, BM, EPS, MLP_CHUNKS, MLP_OUT,
    )
    ha, hb = _normalize(ha, hb, EPS)
    keep = (rows < N)[:, None]
    tl.atomic_add(POOL + ca, (tl.sum(tl.where(keep, ha, 0.0), 0) * POOL_SCALE).to(tl.int64))
    tl.atomic_add(POOL + cb, (tl.sum(tl.where(keep, hb, 0.0), 0) * POOL_SCALE).to(tl.int64))

    xa = ha.to(dtype)
    xb = hb.to(dtype)
    dcol = tl.arange(0, 16)

    # Merged direction (cols 0..2) + bounded local offset (cols 3..5) head
    ua = _silu(_linear(xa, xb, D1, BD1, 0, 96, 64)).to(dtype)
    ub = _silu(_linear(xa, xb, D1, BD1, 64, 96, 32)).to(dtype)
    raw_head = _linear(ua, ub, D2, BD2, 0, 16, 16)
    head_val = tl.where(
        dcol[None, :] < 3,
        libdevice.tanh(raw_head),
        -2.0 + 3.0 * libdevice.tanh(raw_head * (1.0 / 3.0)),
    )
    tl.store(HEAD_OUT + rows[:, None] * 8 + dcol[None, :], head_val, mask=(dcol < 6)[None, :])

    # Gated latent head (16-dim)
    gate_logit = _linear(xa, xb, LAT_W, LAT_B, 0, 32, 16)
    cand_logit = _linear(xa, xb, LAT_W, LAT_B, 16, 32, 16)
    gate = tl.sigmoid(gate_logit - 1.0)
    cand = libdevice.tanh(cand_logit)
    prev_lat = tl.load(LAT_IN + rows[:, None] * 16 + dcol[None, :], keep, 0.0)
    pinned = tl.load(PIN + rows, rows < N, 1) != 0
    next_lat = tl.where(pinned[:, None], 0.0, (1.0 - gate) * prev_lat + gate * cand)
    tl.store(LAT_OUT + rows[:, None] * 16 + dcol[None, :], next_lat, mask=keep)


@triton.jit
def fused_finish_offset(
    POOL, HEAD_OUT, LS, S1, BS1, S2, BS2, UPDATE, LS_NEW,
    N, MAX_LOG_SCALE, ROWS: tl.constexpr,
):
    k = tl.arange(0, 128)
    pooled = tl.load(POOL + k).to(tl.float32) * (1.0 / POOL_SCALE) / N
    y = _silu(tl.sum(pooled[:, None] * tl.load(S1 + k[:, None] * 128 + k[None, :]), 0) + tl.load(BS1 + k))
    col = tl.arange(0, 4)
    z = tl.sum(y[:, None] * tl.load(S2 + k[:, None] * 4 + col[None, :]), 0) + tl.load(BS2 + col)
    global_ls = tl.minimum(
        tl.maximum(tl.load(LS + col, col < 3, 0.0) + (2.0 * libdevice.tanh(z * 0.5) - 1.0), MIN_LOG_SCALE),
        MAX_LOG_SCALE,
    )
    pid = tl.program_id(0)
    if pid == 0:
        tl.store(LS_NEW + col, global_ls, col < 3)
    rows = pid * ROWS + tl.arange(0, ROWS)
    mask = (rows < N)[:, None] & (col < 3)[None, :]
    direction = tl.load(HEAD_OUT + rows[:, None] * 8 + col[None, :], mask, 0.0)
    local_off = tl.load(HEAD_OUT + rows[:, None] * 8 + (col + 3)[None, :], mask, 0.0)
    eff_ls = tl.minimum(tl.maximum(global_ls[None, :] + local_off, MIN_LOG_SCALE), MAX_LOG_SCALE)
    tl.store(UPDATE + rows[:, None] * 3 + col[None, :], tl.exp(eff_ls) * direction, mask)


def _pack_norm(norm, device):
    return norm.weight.detach().float().to(device).clone(), norm.bias.detach().float().to(device).clone()


def _pack_block(block_mod, device):
    mlp = block_mod.mlp
    return {
        "p": _pack_weight(block_mod.projection, device),
        "bp": _pack_bias(block_mod.projection, device),
        "w3": _pack_weight(mlp[0], device, scale=block_mod.norm2.weight),
        "b3": _pack_bias(mlp[0], device, norm=block_mod.norm2),
        "w4": _pack_weight(mlp[2], device),
        "b4": _pack_bias(mlp[2], device),
    }


class FusedMultigridOptimizer:
    """Fused FP16 Triton inference kernel for MultigridOptimizer."""

    @staticmethod
    def supports(network, graph=None) -> bool:
        return (
            isinstance(network, MultigridOptimizer)
            and network.width == WIDTH
            and network.depth == 1
            and getattr(network, "post_smooth", True)
            and getattr(network, "per_vertex_scale", True)
            and getattr(network, "local_features", True)
            and int(getattr(network, "latent_dim", LATENT_DIM)) == LATENT_DIM
            and getattr(network, "hessian_features", "none") == "none"
            and getattr(network, "step_anchor", "none") == "none"
            and not getattr(network, "coarse_skip", False)
            and float(getattr(network, "offset_min", -5.0)) == -5.0
            and float(getattr(network, "offset_max", 1.0)) == 1.0
            and (graph is None or getattr(graph, "coarse", None) is not None)
        )

    def __init__(self, network, graph, vertices: int):
        device = graph.row_ptr.device
        if not self.supports(network, graph):
            raise ValueError("FusedMultigridOptimizer does not support this network/graph configuration")

        self.vertices = vertices
        self.coarse_vertices = len(graph.coarse.row_ptr) - 1
        self.coarse_depth = network.coarse_depth
        self.f_block, self.f_warps = (32, 2) if vertices < 12000 else (64, 4)
        self.c_block, self.c_warps = (32, 2) if self.coarse_vertices < 4096 else (64, 4)
        self.eps = network.blocks[0].norm1.eps
        self.max_log_scale = 1.0e30 if network.max_log_scale is None else float(network.max_log_scale)

        # Build coalesced SoA neighbor tables (fine, coarse, restriction, smoothed prolongation).
        f_padded = triton.cdiv(vertices, self.f_block) * self.f_block
        c_padded = triton.cdiv(self.coarse_vertices, self.c_block) * self.c_block
        self.f_nbr, self.f_bdeg, self.f_invdeg, self.f_padded = _build_soa_table(
            graph.neighbors, graph.row_ptr, vertices, self.f_block, sentinel=f_padded,
        )
        self.c_nbr, self.c_bdeg, self.c_invdeg, self.c_padded = _build_soa_table(
            graph.coarse.neighbors, graph.coarse.row_ptr, self.coarse_vertices, self.c_block, sentinel=c_padded,
        )
        self.r_nbr, self.r_bdeg, self.r_invdeg, _ = _build_soa_table(
            graph.restrict_members, graph.restrict_row_ptr, self.coarse_vertices, self.c_block, sentinel=f_padded,
        )
        # Pre-map fine neighbors through fine_to_coarse so smoothed prolongation is a single gather.
        valid_f = self.f_nbr < vertices
        p_nbr = torch.full_like(self.f_nbr, c_padded)
        p_nbr[valid_f] = graph.fine_to_coarse[self.f_nbr[valid_f].long()].to(torch.int32)
        self.p_nbr = p_nbr

        # Pack encoder weights: split Linear(37 -> 96) into scalar (21, 96) FP32 + latent (16, 96) FP16.
        enc0 = network.input_encoder[0]
        w1_full = enc0.weight.detach().double().T  # (37, 96)
        self.w1_scalar = w1_full[:21].float().contiguous().to(device)
        self.w1_lat = w1_full[21:37].to(torch.float16).contiguous().to(device)
        self.b1 = _pack_bias(enc0, device)
        self.w2 = _pack_weight(network.input_encoder[2], device)
        self.b2 = _pack_bias(network.input_encoder[2], device)
        self.b0_gamma, self.b0_beta = _pack_norm(network.blocks[0].norm1, device)

        # Fine pre-smooth block0 -> feeds restrict_norm
        self.block0 = _pack_block(network.blocks[0], device)
        self.r_gamma, self.r_beta = _pack_norm(network.restrict_norm, device)

        # Restrict projection -> feeds coarse_block.norm1
        self.r_w = _pack_weight(network.restrict_proj, device)
        self.r_b = _pack_bias(network.restrict_proj, device)
        self.c0_gamma, self.c0_beta = _pack_norm(network.coarse_block.norm1, device)

        # Weight-tied coarse block -> feeds coarse_block.norm1 (inner steps) / coarse_out_norm (last step)
        self.coarse_block = _pack_block(network.coarse_block, device)
        self.cout_gamma, self.cout_beta = _pack_norm(network.coarse_out_norm, device)

        # Prolongation projection -> feeds post_block.norm1
        self.p_w = _pack_weight(network.prolong_proj, device)
        self.p_b = _pack_bias(network.prolong_proj, device)
        self.post_gamma, self.post_beta = _pack_norm(network.post_block.norm1, device)

        # Post block + heads (output_norm folded into D1, S1, LAT_W)
        self.post_block = _pack_block(network.post_block, device)
        out_norm = network.output_norm
        self.d1 = _pack_weight(network.direction_head[0], device, scale=out_norm.weight)
        self.bd1 = _pack_bias(network.direction_head[0], device, norm=out_norm)
        self.d2 = _pack_weight(network.direction_head[2], device, columns=16)
        self.bd2 = _pack_bias(network.direction_head[2], device, size=16)

        self.lat_w = _pack_weight(network.latent_head, device, columns=32, scale=out_norm.weight)
        self.lat_b = _pack_bias(network.latent_head, device, size=32, norm=out_norm)

        self.s1 = _pack_weight(network.scale_head[0], device, columns=128, rows=128,
                               scale=out_norm.weight, out_dtype=torch.float32)
        self.bs1 = _pack_bias(network.scale_head[0], device, size=128, norm=out_norm)
        self.s2 = _pack_weight(network.scale_head[2], device, columns=4, rows=128, out_dtype=torch.float32)
        self.bs2 = _pack_bias(network.scale_head[2], device, size=4)

        # Scratch buffers (static shapes -> 100% CUDA-Graph capturable)
        self.stat_rows = max(64, triton.next_power_of_2(triton.cdiv(vertices, 256)))
        self.parts = triton.cdiv(vertices, self.stat_rows)
        self.parts_padded = triton.next_power_of_2(self.parts)
        self.stat = torch.zeros(3 * self.parts_padded, device=device)
        self.g_rms = torch.zeros(f_padded + 1, device=device)
        self.pool = torch.zeros(128, dtype=torch.int64, device=device)

        self.h_f0 = torch.zeros(f_padded, WIDTH, dtype=torch.float16, device=device)
        self.h_f1 = torch.zeros(f_padded, WIDTH, dtype=torch.float16, device=device)
        self.v_f0 = torch.zeros(f_padded + 1, WIDTH, dtype=torch.float16, device=device)
        self.v_f1 = torch.zeros(f_padded + 1, WIDTH, dtype=torch.float16, device=device)

        self.h_c0 = torch.zeros(c_padded, WIDTH, dtype=torch.float16, device=device)
        self.h_c1 = torch.zeros(c_padded, WIDTH, dtype=torch.float16, device=device)
        self.v_c0 = torch.zeros(c_padded + 1, WIDTH, dtype=torch.float16, device=device)
        self.v_c1 = torch.zeros(c_padded + 1, WIDTH, dtype=torch.float16, device=device)

        self.head_out = torch.zeros(f_padded, 8, device=device)

    def __call__(self, *, gradient, history, pinned, graph):
        if gradient.shape[0] != 1:
            raise ValueError(f"fused inference requires batch size 1, got {gradient.shape[0]}")
        if history.latent is None:
            raise ValueError("FusedMultigridOptimizer requires history.latent to be initialized")
        n = self.vertices
        nc = self.coarse_vertices
        raw = torch.empty_like(gradient)
        update = torch.empty_like(gradient)
        log_scale = torch.empty_like(history.log_scale)
        latent_new = torch.empty_like(history.latent)
        pinned_u8 = pinned.view(torch.uint8)
        f_grid = (triton.cdiv(n, self.f_block),)
        c_grid = (triton.cdiv(nc, self.c_block),)

        # 1. Global RMS + safe per-vertex RMS + zero POOL
        fused_reduce_sq[(self.parts,)](
            gradient, pinned_u8, raw, self.g_rms, self.stat, self.pool, n,
            self.parts_padded, self.stat_rows, num_warps=4,
        )

        # 2. Local features + latent + input_encoder + block0.norm1 -> (h_f0, v_f0)
        fused_local_encode[f_grid](
            raw, self.g_rms, history.last_gradient, history.last_update, history.log_scale, history.latent,
            pinned_u8, self.stat, self.f_nbr, self.f_bdeg, self.f_invdeg,
            self.w1_scalar, self.w1_lat, self.b1, self.w2, self.b2, self.b0_gamma, self.b0_beta,
            self.h_f0, self.v_f0, n, self.parts, self.parts_padded, self.f_padded, self.f_block, self.eps,
            num_warps=self.f_warps, num_stages=1,
        )

        # 3. Fine pre-smooth block0 (4x MLP) + restrict_norm -> (h_f1, v_f1)
        b0 = self.block0
        fused_graph_block[f_grid](
            self.v_f0, self.f_nbr, self.f_bdeg, self.f_invdeg, self.h_f0,
            b0["p"], b0["bp"], b0["w3"], b0["b3"], b0["w4"], b0["b4"], self.r_gamma, self.r_beta,
            self.h_f1, self.v_f1, self.f_padded, self.f_block, self.eps, 6, 384,
            num_warps=self.f_warps, num_stages=1,
        )

        # 4. Restrict + restrict_proj + coarse_block.norm1 -> (h_c0, v_c0)
        fused_gather_proj_norm[c_grid](
            self.v_f1, self.r_nbr, self.r_bdeg, self.r_invdeg, self.h_c0,
            self.r_w, self.r_b, self.c0_gamma, self.c0_beta, self.h_c0, self.v_c0,
            self.c_padded, self.c_block, self.eps, False,
            num_warps=self.c_warps, num_stages=1,
        )

        # 5. Weight-tied coarse MeanGraphBlock (2x MLP, ping-pong between (h_c0, v_c0) and (h_c1, v_c1))
        cb = self.coarse_block
        h_in, v_in, h_out, v_out = self.h_c0, self.v_c0, self.h_c1, self.v_c1
        for step_idx in range(self.coarse_depth):
            is_last = step_idx == self.coarse_depth - 1
            g_out = self.cout_gamma if is_last else self.c0_gamma
            b_out = self.cout_beta if is_last else self.c0_beta
            fused_graph_block[c_grid](
                v_in, self.c_nbr, self.c_bdeg, self.c_invdeg, h_in,
                cb["p"], cb["bp"], cb["w3"], cb["b3"], cb["w4"], cb["b4"], g_out, b_out,
                h_out, v_out, self.c_padded, self.c_block, self.eps, 3, 192,
                num_warps=self.c_warps, num_stages=1,
            )
            h_in, v_in, h_out, v_out = h_out, v_out, h_in, v_in
        # After loop, v_in holds coarse_out_norm(coarse_final).

        # 6. Smoothed prolongation + prolong_proj + residual h_f1 + post.norm1 -> (h_f0, v_f0)
        fused_gather_proj_norm[f_grid](
            v_in, self.p_nbr, self.f_bdeg, self.f_invdeg, self.h_f1,
            self.p_w, self.p_b, self.post_gamma, self.post_beta, self.h_f0, self.v_f0,
            self.f_padded, self.f_block, self.eps, True,
            num_warps=self.f_warps, num_stages=1,
        )

        # 7. Fine post_block (2x MLP) + output_norm + POOL + merged direction/offset + latent_new
        pb = self.post_block
        fused_post_heads[f_grid](
            self.v_f0, self.f_nbr, self.f_bdeg, self.f_invdeg, self.h_f0,
            pb["p"], pb["bp"], pb["w3"], pb["b3"], pb["w4"], pb["b4"],
            self.d1, self.bd1, self.d2, self.bd2,
            self.lat_w, self.lat_b, history.latent, pinned_u8,
            self.pool, self.head_out, latent_new,
            n, self.f_padded, self.f_block, self.eps, 3, 192,
            num_warps=self.f_warps, num_stages=1,
        )

        # 8. Global scale_head + bounded per-vertex offset -> update
        fused_finish_offset[(triton.cdiv(n, 512),)](
            self.pool, self.head_out, history.log_scale,
            self.s1, self.bs1, self.s2, self.bs2, update, log_scale,
            n, self.max_log_scale, 512, num_warps=4,
        )
        return update, History(raw, update, log_scale, latent_new)
