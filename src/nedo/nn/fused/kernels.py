"""Triton JIT kernels for the fused Multigrid neural optimizer pipeline.

9-stage per-iteration pipeline (batch size 1, static shapes, CUDA-Graph capturable):
    1. mg_reduce_a          mask pinned gradient, Newton step, per-vertex stats, per-part peaks
    2. mg_reduce_b          global peaks -> peak-scaled partial sums of squares
    3. mg_encode            global RMS + 21 local + optional 9 Hessian + 16 latent -> input_encoder -> norm1
    4. mg_graph_block       fine pre-smooth blocks[0] (4x MLP) + restrict_norm
    5. mg_gather_proj_norm  restrict + restrict_proj + coarse_block.norm1
    6. mg_graph_block x D   weight-tied coarse MeanGraphBlock (2x MLP); last step folds coarse-skip head
    7. mg_gather_proj_norm  smoothed prolongation + prolong_proj + residual (+ post_block.norm1)
    8. mg_post_heads        post_block + output_norm + mean pool + direction/offset + gated latent
    9. mg_finish            global scale_head + bounded per-vertex offset + fused coarse-skip prolongation

Optional hardware-friendly extensions (constexpr-specialised; the default path is unchanged):
    * interface_features: 3 cross-interface stiffness-jump channels.  Their neighborhood statistics ride in the two
      unused ``VSTAT`` lanes (2 = log_h, 3 = log Newton step) that the ``mg_encode`` gather already loads, so they cost
      no extra global-memory traffic: a signed log-stiffness Laplacian, the closed-neighborhood log-stiffness range
      (register max / min in the same gather loop), and the signed log Newton-step contrast.
    * spectral_film: ``mg_encode`` stashes the per-vertex regime descriptors (``COND``), ``mg_post_heads`` runs the tiny
      conditioning MLP and applies ``(1 + gamma) * output_norm(h) + beta`` before pooling and the heads.
"""
from __future__ import annotations

import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as libdevice

from .common import INV_SQRT2, MIN_LOG_SCALE, POOL_SCALE, TINY

HESS_EPS = tl.constexpr(1e-12)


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


@triton.jit
def _safe_vec_norm(x, y, z):
    peak = tl.maximum(tl.maximum(tl.abs(x), tl.abs(y)), tl.abs(z))
    div = tl.where(peak > 0.0, peak, 1.0)
    sx, sy, sz = x / div, y / div, z / div
    return peak * libdevice.sqrt(sx * sx + sy * sy + sz * sz)


@triton.jit
def _safe_cosine(ax, ay, az, bx, by, bz, an, bn):
    a_scale = tl.maximum(an, 1.0)
    b_scale = tl.maximum(bn, 1.0)
    reg = tl.maximum(1e-12 / (a_scale * b_scale), TINY)
    dot = (ax / a_scale) * (bx / b_scale) + (ay / a_scale) * (by / b_scale) + (az / a_scale) * (bz / b_scale)
    return dot / ((an / a_scale) * (bn / b_scale) + reg)


@triton.jit
def _bias_tiles(B, n0, N: tl.constexpr, BM: tl.constexpr):
    accs = ()
    for p in tl.static_range(0, N, 64):
        accs = accs + (
            tl.zeros((BM, min(64, N - p)), tl.float32) + tl.load(B + n0 + p + tl.arange(0, min(64, N - p)))[None, :],
        )
    return accs


@triton.jit
def _dot(xs, Wmat, accs, OUT: tl.constexpr, K: tl.constexpr, n0, N: tl.constexpr, PREC: tl.constexpr):
    outs = ()
    for p in tl.static_range(0, N, 64):
        acc = accs[p // 64]
        for q in tl.static_range(0, K, 64):
            acc = tl.dot(
                xs[q // 64],
                tl.load(
                    Wmat
                    + (q + tl.arange(0, min(64, K - q)))[:, None] * OUT
                    + (n0 + p + tl.arange(0, min(64, N - p)))[None, :]
                ),
                acc,
                out_dtype=tl.float32,
                input_precision=PREC,
            )
        outs = outs + (acc,)
    return outs


@triton.jit
def _linear(
    xs, Wmat, B, OUT: tl.constexpr, K: tl.constexpr, n0, N: tl.constexpr, BM: tl.constexpr, PREC: tl.constexpr,
):
    return _dot(xs, Wmat, _bias_tiles(B, n0, N, BM), OUT, K, n0, N, PREC)


@triton.jit
def _dot_rows(xs, Wmat, accs, OUT: tl.constexpr, row0, K: tl.constexpr, n0, N: tl.constexpr, PREC: tl.constexpr):
    """``accs[p] += xs[0] @ Wmat[row0 : row0 + K, n0 + p : ...]`` for every 64-wide output tile (one K chunk)."""
    outs = ()
    for p in tl.static_range(0, N, 64):
        acc = tl.dot(
            xs[0],
            tl.load(
                Wmat + (row0 + tl.arange(0, K))[:, None] * OUT
                + (n0 + p + tl.arange(0, min(64, N - p)))[None, :]
            ),
            accs[p // 64],
            out_dtype=tl.float32,
            input_precision=PREC,
        )
        outs = outs + (acc,)
    return outs


@triton.jit
def _dot_split(x, W_HI, W_LO, accs, OUT: tl.constexpr, row0, K: tl.constexpr, n0, N: tl.constexpr, PASSES: tl.constexpr):
    """EXPERIMENT: fp16 hi/lo split dot (x_hi @ W_hi + x_hi @ W_lo + x_lo @ W_hi)."""
    x_hi = x.to(tl.float16)
    accs = _dot_rows((x_hi,), W_HI, accs, OUT, row0, K, n0, N, "tf32")
    if PASSES > 1:
        x_lo = (x - x_hi.to(tl.float32)).to(tl.float16)
        accs = _dot_rows((x_hi,), W_LO, accs, OUT, row0, K, n0, N, "tf32")
        accs = _dot_rows((x_lo,), W_HI, accs, OUT, row0, K, n0, N, "tf32")
    return accs


@triton.jit
def _normalize(xs, W: tl.constexpr, EPS: tl.constexpr):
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
        xs = xs + (
            tl.load(base + rows[:, None] * W + (p + tl.arange(0, min(64, W - p)))[None, :], mask[:, None], other),
        )
    return xs


@triton.jit
def _store(base, rows, xs, W: tl.constexpr):
    for p in tl.static_range(0, W, 64):
        tl.store(
            base + rows[:, None] * W + (p + tl.arange(0, min(64, W - p)))[None, :],
            xs[p // 64].to(base.dtype.element_ty),
        )


@triton.jit
def _mean_gather(
    V_IN, NEIGHBORS, BLOCK_DEGREE, INV_DEGREE, pid, rows, W: tl.constexpr, PADDED: tl.constexpr,
    SENTINEL: tl.constexpr, UNROLL: tl.constexpr,
):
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
                new = new + (
                    sums[p // 64]
                    + tl.load(V_IN + src[:, None] * W + (p + tl.arange(0, min(64, W - p)))[None, :]).to(tl.float32),
                )
            sums = new
    inverse = tl.load(INV_DEGREE + rows)[:, None]
    return [s * inverse for s in sums]


@triton.jit
def _accum_feat(accs, feat, Wmat, k: tl.constexpr, W: tl.constexpr):
    outs = ()
    for p in tl.static_range(0, W, 64):
        w = tl.load(Wmat + k * W + p + tl.arange(0, min(64, W - p)))
        outs = outs + (accs[p // 64] + feat[:, None] * w[None, :],)
    return outs


@triton.jit
def _residual_block(
    V_IN, NEIGHBORS, BLOCK_DEGREE, INV_DEGREE, H_IN, P, BP, W3, B3, W4, B4, pid, rows,
    W: tl.constexpr, PADDED: tl.constexpr, SENTINEL: tl.constexpr, UNROLL: tl.constexpr,
    EPS: tl.constexpr, MLP_CHUNKS: tl.constexpr, MLP_OUT: tl.constexpr, PREC: tl.constexpr,
):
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


@triton.jit
def mg_reduce_a(
    G, PIN, HESS, RAW, PN, VSTAT, LOGH, STAT, POOL, LS, LS_IN, N,
    W: tl.constexpr, ROWS: tl.constexpr, PARTS: tl.constexpr, HMODE: tl.constexpr, HAS_IFACE: tl.constexpr,
):
    """Mask pinned gradients, compute per-vertex Newton step/stats and per-part peaks, reset pool."""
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
            px = tl.where(free, (c00 * gx + c01 * gy + c02 * gz) * inv_det_scale, 0.0)
            py = tl.where(free, (c01 * gx + c11 * gy + c12 * gz) * inv_det_scale, 0.0)
            pz = tl.where(free, (c02 * gx + c12 * gy + c22 * gz) * inv_det_scale, 0.0)
        else:
            px = tl.where(free, gx / h_trace, 0.0)
            py = tl.where(free, gy / h_trace, 0.0)
            pz = tl.where(free, gz / h_trace, 0.0)

    tl.store(PN + rows * 3 + 0, px, valid)
    tl.store(PN + rows * 3 + 1, py, valid)
    tl.store(PN + rows * 3 + 2, pz, valid)
    tl.store(LOGH + rows, log_h, valid)
    if HAS_IFACE:
        # log_h rides in VSTAT lane 2: mg_encode's neighbor gather already loads all 4 lanes of every neighbor.
        tl.store(VSTAT + rows * 4 + 2, log_h, valid)

    row_peak = tl.maximum(tl.maximum(tl.abs(gx), tl.abs(gy)), tl.abs(gz))
    p_row_peak = tl.maximum(tl.maximum(tl.abs(px), tl.abs(py)), tl.abs(pz))
    free_f = free.to(tl.float32)
    log_h_free = tl.where(free, log_h, 0.0)
    tl.store(STAT + pid, tl.max(row_peak, 0))
    tl.store(STAT + PARTS + pid, tl.max(p_row_peak, 0))
    tl.store(STAT + 2 * PARTS + pid, tl.sum(free_f, 0))
    tl.store(STAT + 3 * PARTS + pid, tl.sum(log_h_free, 0))
    if pid == 0:
        k = tl.arange(0, 256)
        tl.store(POOL + k, tl.zeros((256,), tl.int64), k < W)
        col = tl.arange(0, 4)
        tl.store(LS_IN + col, tl.load(LS + col, col < 3, 0.0), col < 3)


@triton.jit
def mg_reduce_b(
    RAW, PN, VSTAT, PIN, STAT, SUMS, N, NPARTS,
    ROWS: tl.constexpr, PARTS: tl.constexpr, HMODE: tl.constexpr, HAS_IFACE: tl.constexpr,
):
    """Reduce per-part peaks to global peaks and accumulate peak-scaled partial sums of squares."""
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
    g_sq_peak = (sx * sx + sy * sy + sz * sz) / 3.0
    tl.store(VSTAT + rows * 4 + 0, g_sq_peak, valid)
    tl.store(SUMS + 3 + pid, tl.sum(sx * sx + sy * sy + sz * sz, 0))
    if HMODE != 0:
        qx = tl.load(PN + rows * 3 + 0, valid, 0.0) / div_p
        qy = tl.load(PN + rows * 3 + 1, valid, 0.0) / div_p
        qz = tl.load(PN + rows * 3 + 2, valid, 0.0) / div_p
        p_sq_peak = (qx * qx + qy * qy + qz * qz) / 3.0
        tl.store(VSTAT + rows * 4 + 1, p_sq_peak, valid)
        tl.store(SUMS + 3 + PARTS + pid, tl.sum(qx * qx + qy * qy + qz * qz, 0))
        if HAS_IFACE:
            # VSTAT lane 3 = log(|H^-1 g| / peak + 1e-6) on free vertices (scale invariant), neutral 0 when pinned.
            free = valid & (tl.load(PIN + rows, valid, 1) == 0)
            log_step = libdevice.log(libdevice.sqrt(qx * qx + qy * qy + qz * qz) + 1e-6)
            tl.store(VSTAT + rows * 4 + 3, tl.where(free, log_step, 0.0), valid)


@triton.jit
def mg_encode(
    RAW, PN, VSTAT, LOGH, HESS, INERT, LG, LU, LS, LAT, PIN, STAT, SUMS,
    NEIGHBORS, BLOCK_DEGREE, INV_DEGREE,
    W1_SCALAR, W1_LAT, B1, W2, B2, GAMMA, BETA, H_OUT, V_OUT, INV_G_RMS, COND,
    N, NPARTS,
    W: tl.constexpr, HMODE: tl.constexpr, HAS_INERT: tl.constexpr, PADDED: tl.constexpr,
    BM: tl.constexpr, EPS: tl.constexpr, PARTS: tl.constexpr, PREC: tl.constexpr,
    HAS_IFACE: tl.constexpr, COND_DIM: tl.constexpr,
):
    """Assemble local + optional Hessian (+ interface) + latent features, run input_encoder and blocks[0].norm1.

    With ``COND_DIM > 0`` it also stores the per-vertex FiLM conditioning descriptors ``COND[: n, :COND_DIM]``.
    """
    part = tl.arange(0, PARTS)
    pm = part < NPARTS
    peak_g = tl.max(tl.load(STAT + part, pm, 0.0), 0)
    free = tl.sum(tl.load(STAT + 2 * PARTS + part, pm, 0.0), 0)
    ssq_g = tl.sum(tl.load(SUMS + 3 + part, pm, 0.0), 0)
    count = tl.maximum(free * 3.0, 1.0)
    rms = tl.maximum(peak_g * libdevice.sqrt(tl.maximum(ssq_g / count, TINY)), TINY)
    scale_g = tl.where(peak_g > 0.0, peak_g / rms, 0.0)
    if HMODE != 0:
        peak_p = tl.load(SUMS + 0)
        log_h_mean = tl.load(SUMS + 1)
        ssq_p = tl.sum(tl.load(SUMS + 3 + PARTS + part, pm, 0.0), 0)
        p_rms = tl.maximum(peak_p * libdevice.sqrt(tl.maximum(ssq_p / count, TINY)), TINY)
        scale_p = tl.where(peak_p > 0.0, peak_p / p_rms, 0.0)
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
    u_mean = tl.maximum((s0 + s1 + s2) / 3.0, TINY)

    lane = tl.arange(0, 4)[None, :]
    nbr = tl.zeros((BM, 4), tl.float32)
    if HAS_IFACE:
        # Lane-wise extrema over the neighbors (pure ALU on the vector the gather already loaded; lane 2 = log_h is
        # the one used).  Padded slots point at a zero row and are excluded so they cannot act as a fake 0.
        nbr_hi = tl.full((BM, 4), -1.0e30, tl.float32)
        nbr_lo = tl.full((BM, 4), 1.0e30, tl.float32)
    deg_limit = tl.load(BLOCK_DEGREE + pid)
    for slot in range(deg_limit):
        src = tl.load(NEIGHBORS + slot * PADDED + rows)
        vec = tl.load(VSTAT + src[:, None] * 4 + tl.arange(0, 4)[None, :])
        nbr += vec
        if HAS_IFACE:
            real = (src != PADDED)[:, None]
            nbr_hi = tl.maximum(nbr_hi, tl.where(real, vec, -1.0e30))
            nbr_lo = tl.minimum(nbr_lo, tl.where(real, vec, 1.0e30))
    nbr *= tl.load(INV_DEGREE + rows)[:, None]
    nbr_g = tl.sum(tl.where(lane == 0, nbr, 0.0), 1)
    local_rms_rel = tl.maximum(libdevice.sqrt(tl.maximum(nbr_g, 0.0)) * scale_g, 1e-6)
    if HMODE != 0:
        nbr_p = tl.sum(tl.where(lane == 1, nbr, 0.0), 1)
        p_local_rms_rel = tl.maximum(libdevice.sqrt(tl.maximum(nbr_p, 0.0)) * scale_p, 1e-6)
        if HAS_IFACE:
            # Lanes 2 / 3 are already summed above: neighbor means of log_h and of the log Newton step.
            nbr_log_h = tl.sum(tl.where(lane == 2, nbr, 0.0), 1)
            nbr_log_step = tl.sum(tl.where(lane == 3, nbr, 0.0), 1)
            h_max = tl.sum(tl.where(lane == 2, nbr_hi, 0.0), 1)
            h_min = tl.sum(tl.where(lane == 2, nbr_lo, 0.0), 1)

    g_rx, g_ry, g_rz = gx / rms, gy / rms, gz / rms
    pg_rx = tl.minimum(tl.maximum(pgx / rms, -1e18), 1e18)
    pg_ry = tl.minimum(tl.maximum(pgy / rms, -1e18), 1e18)
    pg_rz = tl.minimum(tl.maximum(pgz / rms, -1e18), 1e18)
    u_rx = tl.minimum(tl.maximum(ux / u_mean, -1e18), 1e18)
    u_ry = tl.minimum(tl.maximum(uy / u_mean, -1e18), 1e18)
    u_rz = tl.minimum(tl.maximum(uz / u_mean, -1e18), 1e18)
    us_x = tl.minimum(tl.maximum(ux / s0, -1e18), 1e18)
    us_y = tl.minimum(tl.maximum(uy / s1, -1e18), 1e18)
    us_z = tl.minimum(tl.maximum(uz / s2, -1e18), 1e18)

    g_norm = _safe_vec_norm(g_rx, g_ry, g_rz)
    pg_norm = _safe_vec_norm(pg_rx, pg_ry, pg_rz)
    u_norm = _safe_vec_norm(u_rx, u_ry, u_rz)
    dg_norm = _safe_vec_norm(g_rx - pg_rx, g_ry - pg_ry, g_rz - pg_rz)

    dtype = W2.dtype.element_ty
    lcol = tl.arange(0, 16)
    lat = tl.load(LAT + rows[:, None] * 16 + lcol[None, :], valid[:, None], 0.0)
    lat = tl.where(free_v[:, None], lat, 0.0).to(dtype)
    accs = _dot((lat,), W1_LAT, _bias_tiles(B1, 0, W, BM), W, 16, 0, W, PREC)

    accs = _accum_feat(accs, _soft_clip(g_rx), W1_SCALAR, 0, W)
    accs = _accum_feat(accs, _soft_clip(g_ry), W1_SCALAR, 1, W)
    accs = _accum_feat(accs, _soft_clip(g_rz), W1_SCALAR, 2, W)
    accs = _accum_feat(accs, _soft_clip(pg_rx), W1_SCALAR, 3, W)
    accs = _accum_feat(accs, _soft_clip(pg_ry), W1_SCALAR, 4, W)
    accs = _accum_feat(accs, _soft_clip(pg_rz), W1_SCALAR, 5, W)
    accs = _accum_feat(accs, _soft_clip(us_x), W1_SCALAR, 6, W)
    accs = _accum_feat(accs, _soft_clip(us_y), W1_SCALAR, 7, W)
    accs = _accum_feat(accs, _soft_clip(us_z), W1_SCALAR, 8, W)
    accs = _accum_feat(accs, _soft_clip(g_rx / local_rms_rel), W1_SCALAR, 9, W)
    accs = _accum_feat(accs, _soft_clip(g_ry / local_rms_rel), W1_SCALAR, 10, W)
    accs = _accum_feat(accs, _soft_clip(g_rz / local_rms_rel), W1_SCALAR, 11, W)
    accs = _accum_feat(accs, _soft_clip(tl.minimum(tl.maximum(pg_rx / local_rms_rel, -1e4), 1e4)), W1_SCALAR, 12, W)
    accs = _accum_feat(accs, _soft_clip(tl.minimum(tl.maximum(pg_ry / local_rms_rel, -1e4), 1e4)), W1_SCALAR, 13, W)
    accs = _accum_feat(accs, _soft_clip(tl.minimum(tl.maximum(pg_rz / local_rms_rel, -1e4), 1e4)), W1_SCALAR, 14, W)
    f15 = tl.where(pinned, 0.0, _soft_clip(libdevice.log(local_rms_rel)))
    f16 = _safe_cosine(g_rx, g_ry, g_rz, pg_rx, pg_ry, pg_rz, g_norm, pg_norm)
    f17 = _safe_cosine(g_rx, g_ry, g_rz, u_rx, u_ry, u_rz, g_norm, u_norm)
    f18 = tl.where(pinned, 0.0, _soft_clip(libdevice.log(dg_norm + 1e-6) - libdevice.log(g_norm + 1e-6)))
    f19 = tl.where(pinned, 0.0, _soft_clip(libdevice.log(g_norm + 1e-6) - libdevice.log(pg_norm + 1e-6)))
    f20 = pinned.to(tl.float32)
    accs = _accum_feat(accs, f15, W1_SCALAR, 15, W)
    accs = _accum_feat(accs, f16, W1_SCALAR, 16, W)
    accs = _accum_feat(accs, f17, W1_SCALAR, 17, W)
    accs = _accum_feat(accs, f18, W1_SCALAR, 18, W)
    accs = _accum_feat(accs, f19, W1_SCALAR, 19, W)
    accs = _accum_feat(accs, f20, W1_SCALAR, 20, W)

    if HMODE != 0:
        p_rx = tl.load(PN + rows * 3 + 0, valid, 0.0) / p_rms
        p_ry = tl.load(PN + rows * 3 + 1, valid, 0.0) / p_rms
        p_rz = tl.load(PN + rows * 3 + 2, valid, 0.0) / p_rms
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
        inv_h = 1.0 / h_trace
        xx_n, yy_n, zz_n = xx * inv_h, yy * inv_h, zz * inv_h
        xy_n, xz_n, yz_n = xy * inv_h, xz * inv_h, yz * inv_h
        frob2_n = xx_n * xx_n + yy_n * yy_n + zz_n * zz_n + 2.0 * (xy_n * xy_n + xz_n * xz_n + yz_n * yz_n)
        aniso = tl.maximum(frob2_n / 3.0 - 1.0, 0.0)
        f_aniso = tl.where(pinned, 0.0, _soft_clip(libdevice.log(aniso + 1e-4)))
        f_log_h = tl.where(pinned, 0.0, _soft_clip(log_h - log_h_mean))
        accs = _accum_feat(accs, _soft_clip(p_rx), W1_SCALAR, 21, W)
        accs = _accum_feat(accs, _soft_clip(p_ry), W1_SCALAR, 22, W)
        accs = _accum_feat(accs, _soft_clip(p_rz), W1_SCALAR, 23, W)
        accs = _accum_feat(accs, _soft_clip(p_rx / p_local_rms_rel), W1_SCALAR, 24, W)
        accs = _accum_feat(accs, _soft_clip(p_ry / p_local_rms_rel), W1_SCALAR, 25, W)
        accs = _accum_feat(accs, _soft_clip(p_rz / p_local_rms_rel), W1_SCALAR, 26, W)
        accs = _accum_feat(accs, f_log_h, W1_SCALAR, 27, W)
        accs = _accum_feat(accs, f_inert, W1_SCALAR, 28, W)
        accs = _accum_feat(accs, f_aniso, W1_SCALAR, 29, W)
        if HAS_IFACE:
            # Closed neighborhood (self included explicitly, so the definition does not rely on self-loops).
            jump = tl.maximum(tl.maximum(h_max, log_h) - tl.minimum(h_min, log_h), 0.0)
            log_step = tl.load(VSTAT + rows * 4 + 3, valid, 0.0)
            f30 = tl.where(pinned, 0.0, _soft_clip(log_h - nbr_log_h))
            f31 = tl.where(pinned, 0.0, _soft_clip(jump))
            f32 = tl.where(pinned, 0.0, _soft_clip(log_step - nbr_log_step))
            accs = _accum_feat(accs, f30, W1_SCALAR, 30, W)
            accs = _accum_feat(accs, f31, W1_SCALAR, 31, W)
            accs = _accum_feat(accs, f32, W1_SCALAR, 32, W)
        if COND_DIM > 0:
            # Spectral FiLM conditioning: (f_log_h, f_inert, f_aniso[, f30, f31, f32]) for mg_post_heads.
            tl.store(COND + rows * COND_DIM + 0, f_log_h, valid)
            tl.store(COND + rows * COND_DIM + 1, f_inert, valid)
            tl.store(COND + rows * COND_DIM + 2, f_aniso, valid)
            if COND_DIM > 3:
                tl.store(COND + rows * COND_DIM + 3, f30, valid)
                tl.store(COND + rows * COND_DIM + 4, f31, valid)
                tl.store(COND + rows * COND_DIM + 5, f32, valid)

    x = [_silu(v).to(dtype) for v in accs]
    h = _linear(x, W2, B2, W, W, 0, W, BM, PREC)
    _store(H_OUT, rows, h, W)
    _store(V_OUT, rows, _scale_shift(_normalize(h, W, EPS), GAMMA, BETA, W), W)


@triton.jit
def mg_graph_block(
    V_IN, NEIGHBORS, BLOCK_DEGREE, INV_DEGREE, H_IN, P, BP, W3, B3, W4, B4,
    GAMMA_OUT, BETA_OUT, H_OUT, V_OUT, SKIP_W, SKIP_B, SKIP_OUT, N,
    W: tl.constexpr, PADDED: tl.constexpr, SENTINEL: tl.constexpr, UNROLL: tl.constexpr, BM: tl.constexpr,
    EPS: tl.constexpr, MLP_CHUNKS: tl.constexpr, MLP_OUT: tl.constexpr, HAS_SKIP: tl.constexpr, PREC: tl.constexpr,
):
    """MeanGraphBlock + LayerNorm, optionally folding the coarse-skip head on the last coarse step."""
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    ha = _residual_block(
        V_IN, NEIGHBORS, BLOCK_DEGREE, INV_DEGREE, H_IN, P, BP, W3, B3, W4, B4, pid, rows,
        W, PADDED, SENTINEL, UNROLL, EPS, MLP_CHUNKS, MLP_OUT, PREC,
    )
    _store(H_OUT, rows, ha, W)
    xn = _normalize(ha, W, EPS)
    vn = _scale_shift(xn, GAMMA_OUT, BETA_OUT, W)
    _store(V_OUT, rows, vn, W)
    if HAS_SKIP:
        col = tl.arange(0, 16)
        out = _linear([v.to(SKIP_W.dtype.element_ty) for v in vn], SKIP_W, SKIP_B, 16, W, 0, 16, BM, PREC)[0]
        tl.store(
            SKIP_OUT + rows[:, None] * 3 + col[None, :],
            libdevice.tanh(out),
            mask=(rows < N)[:, None] & (col < 3)[None, :],
        )


@triton.jit
def mg_gather_proj_norm(
    V_SRC, NEIGHBORS, BLOCK_DEGREE, INV_DEGREE, H_RES, W_PROJ, B_PROJ, GAMMA_OUT, BETA_OUT, H_OUT, V_OUT, N,
    W: tl.constexpr, PADDED: tl.constexpr, SENTINEL: tl.constexpr, UNROLL: tl.constexpr, BM: tl.constexpr,
    EPS: tl.constexpr, HAS_RESIDUAL: tl.constexpr, PREC: tl.constexpr,
):
    """Row-mean gather + linear projection (+ residual) + LayerNorm (restrict or smoothed prolongation)."""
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


@triton.jit
def mg_post_heads(
    V_IN, NEIGHBORS, BLOCK_DEGREE, INV_DEGREE, H_IN, P, BP, W3, B3, W4, B4,
    D1, BD1, D2, BD2, LAT_W, LAT_B, LAT_IN, PIN, POOL, HEAD_OUT, LAT_OUT, N,
    COND, WNORM, BNORM, F1_W, F1_B, F2_W, F2_B, F1_W2, F2_W2,
    W: tl.constexpr, PADDED: tl.constexpr, SENTINEL: tl.constexpr, UNROLL: tl.constexpr, BM: tl.constexpr,
    EPS: tl.constexpr, MLP_CHUNKS: tl.constexpr, MLP_OUT: tl.constexpr, HAS_BLOCK: tl.constexpr,
    OFFSET_MID: tl.constexpr, OFFSET_HALF: tl.constexpr, PREC: tl.constexpr,
    HAS_FILM: tl.constexpr, COND_DIM: tl.constexpr, FILM_PREC: tl.constexpr, FILM_MODE: tl.constexpr,
):
    """Post-smoother + output_norm (+ optional spectral FiLM) + deterministic mean pool + direction/offset + latent.

    Without ``HAS_FILM`` the ``output_norm`` affine is pre-folded into the heads.  With ``HAS_FILM`` the affine is
    applied explicitly and the heads read unfolded weights: ``(1 + gamma) * (xn * w + b) + beta``.  The FiLM MLP
    itself runs on fp32 operands with ``FILM_PREC`` dot precision for every engine dtype.
    """
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    if HAS_BLOCK:
        ha = _residual_block(
            V_IN, NEIGHBORS, BLOCK_DEGREE, INV_DEGREE, H_IN, P, BP, W3, B3, W4, B4, pid, rows,
            W, PADDED, SENTINEL, UNROLL, EPS, MLP_CHUNKS, MLP_OUT, PREC,
        )
    else:
        ha = [v.to(tl.float32) for v in _load(H_IN, rows, W, rows < N, 0.0)]
    xn = _normalize(ha, W, EPS)
    dtype = D1.dtype.element_ty
    keep = (rows < N)[:, None]
    if HAS_FILM:
        # Spectral FiLM.  gamma / beta tiles are consumed as soon as they are produced: the modulation of each
        # 64-wide hidden tile is fused with the mean pool and one K chunk of the direction / latent heads, so the
        # width-wide gamma, beta and modulated tensors never coexist (mg_post_heads is register-bound at W=128).
        ccol = tl.arange(0, 16)
        cond = tl.load(COND + rows[:, None] * COND_DIM + ccol[None, :], keep & (ccol < COND_DIM)[None, :], 0.0)
        if FILM_MODE == 0:
            h1 = _silu(_linear([cond], F1_W, F1_B, 32, 16, 0, 32, BM, FILM_PREC)[0])
        else:
            h1 = _silu(_dot_split(cond, F1_W, F1_W2, _bias_tiles(F1_B, 0, 32, BM), 32, 0, 16, 0, 32, FILM_MODE)[0])
        accs_u = _bias_tiles(BD1, 0, W, BM)
        accs_g = _bias_tiles(LAT_B, 0, 16, BM)
        accs_c = _bias_tiles(LAT_B, 16, 16, BM)
        for q in tl.static_range(0, W, 64):
            c = q + tl.arange(0, min(64, W - q))
            if FILM_MODE == 0:
                gamma = _linear([h1], F2_W, F2_B, 2 * W, 32, q, min(64, W - q), BM, FILM_PREC)[0]
                beta = _linear([h1], F2_W, F2_B, 2 * W, 32, W + q, min(64, W - q), BM, FILM_PREC)[0]
            else:
                gamma = _dot_split(h1, F2_W, F2_W2, _bias_tiles(F2_B, q, min(64, W - q), BM), 2 * W, 0, 32, q, min(64, W - q), FILM_MODE)[0]
                beta = _dot_split(h1, F2_W, F2_W2, _bias_tiles(F2_B, W + q, min(64, W - q), BM), 2 * W, 0, 32, W + q, min(64, W - q), FILM_MODE)[0]
            base = xn[q // 64] * tl.load(WNORM + c)[None, :] + tl.load(BNORM + c)[None, :]
            modulated = base * (1.0 + gamma) + beta
            tl.atomic_add(POOL + c, (tl.sum(tl.where(keep, modulated, 0.0), 0) * POOL_SCALE).to(tl.int64))
            xd = (modulated.to(dtype),)
            accs_u = _dot_rows(xd, D1, accs_u, W, q, min(64, W - q), 0, W, PREC)
            accs_g = _dot_rows(xd, LAT_W, accs_g, 32, q, min(64, W - q), 0, 16, PREC)
            accs_c = _dot_rows(xd, LAT_W, accs_c, 32, q, min(64, W - q), 16, 16, PREC)
        u = [_silu(v).to(dtype) for v in accs_u]
        gate_logit = accs_g[0]
        cand_logit = accs_c[0]
    else:
        for p in tl.static_range(0, W, 64):
            c = p + tl.arange(0, min(64, W - p))
            tl.atomic_add(POOL + c, (tl.sum(tl.where(keep, xn[p // 64], 0.0), 0) * POOL_SCALE).to(tl.int64))
        xd = [v.to(dtype) for v in xn]
        u = [_silu(v).to(dtype) for v in _linear(xd, D1, BD1, W, W, 0, W, BM, PREC)]
        gate_logit = _linear(xd, LAT_W, LAT_B, 32, W, 0, 16, BM, PREC)[0]
        cand_logit = _linear(xd, LAT_W, LAT_B, 32, W, 16, 16, BM, PREC)[0]
    out = _linear(u, D2, BD2, 16, W, 0, 16, BM, PREC)[0]
    dcol = tl.arange(0, 16)
    head_val = tl.where(
        dcol[None, :] < 3,
        libdevice.tanh(out),
        OFFSET_MID + OFFSET_HALF * libdevice.tanh(out / OFFSET_HALF),
    )
    tl.store(HEAD_OUT + rows[:, None] * 8 + dcol[None, :], head_val, mask=(dcol < 6)[None, :])
    gate = _sigmoid(gate_logit - 1.0)
    cand = libdevice.tanh(cand_logit)
    prev = tl.load(LAT_IN + rows[:, None] * 16 + dcol[None, :], keep, 0.0)
    pinned = tl.load(PIN + rows, rows < N, 1) != 0
    next_lat = tl.where(pinned[:, None], 0.0, (1.0 - gate) * prev + gate * cand)
    tl.store(LAT_OUT + rows[:, None] * 16 + dcol[None, :], next_lat, mask=keep)


@triton.jit
def mg_finish(
    POOL, HEAD_OUT, LS_IN, RAW, LG_OUT, CDIR, F2C, S1, BS1, S2, BS2, UPDATE, LS_NEW, N, MAX_LOG_SCALE,
    W: tl.constexpr, HAS_SKIP: tl.constexpr, ROWS: tl.constexpr,
):
    """Global scale head + bounded per-vertex offset + fused coarse-skip prolongation."""
    col = tl.arange(0, 4)
    pooled = ()
    for q in tl.static_range(0, W, 64):
        pooled = pooled + (tl.load(POOL + q + tl.arange(0, min(64, W - q))).to(tl.float32) * (1.0 / POOL_SCALE) / N,)
    ys = ()
    for p in tl.static_range(0, W, 64):
        acc = tl.load(BS1 + p + tl.arange(0, min(64, W - p)))
        for q in tl.static_range(0, W, 64):
            w = tl.load(
                S1 + (q + tl.arange(0, min(64, W - q)))[:, None] * W + (p + tl.arange(0, min(64, W - p)))[None, :],
            )
            acc = acc + tl.sum(pooled[q // 64][:, None] * w, 0)
        ys = ys + (_silu(acc),)
    z = tl.load(BS2 + col)
    for q in tl.static_range(0, W, 64):
        z = z + tl.sum(
            ys[q // 64][:, None] * tl.load(S2 + (q + tl.arange(0, min(64, W - q)))[:, None] * 4 + col[None, :]),
            0,
        )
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
    local_off = tl.load(HEAD_OUT + rows[:, None] * 8 + (col + 3)[None, :], rmask, 0.0)
    eff = tl.minimum(tl.maximum(global_ls[None, :] + local_off, MIN_LOG_SCALE), MAX_LOG_SCALE)
    upd = libdevice.exp(eff) * direction
    if HAS_SKIP:
        c = tl.load(CDIR + tl.load(F2C + rows, rows < N, 0)[:, None] * 3 + col[None, :], rmask, 0.0)
        upd = upd + libdevice.exp(global_ls)[None, :] * c
    tl.store(UPDATE + rows[:, None] * 3 + col[None, :], upd, rmask)
    tl.store(
        LG_OUT + rows[:, None] * 3 + col[None, :],
        tl.load(RAW + rows[:, None] * 3 + col[None, :], rmask, 0.0),
        rmask,
    )
