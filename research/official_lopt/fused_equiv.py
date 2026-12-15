"""Hand-tuned 4-stage FP16/FP32 Fused Triton inference pipeline for EquivOptV4.

Targets ``EquivOptV4(depth=1, width=32, n_vecs=6, two_hop=False, local_scale_mode="damped")``
(12,635 params — 9x smaller than Official NeDO's 113,574-param FusedOptimizer).

Pipeline per solver iteration (batch size 1, 100% CUDA-Graph compatible):
1. ``fused_equiv_reduce``: mask pinned vertices, write ``raw_g``, compute overflow-safe
   partial statistics for ``g_rms`` and the 4 global feedback invariants, reset pools.
2. ``fused_equiv_encode``: finalize ``g_rms`` & global feedback, build 15 exact O(3)
   invariants + 4 equivariant vectors, run ``scalar_in (15->32->32)``, ``s_norm``,
   global mean pool, and fused ``vec_in`` / ``vec_nbr`` into cache-line-aligned
   64-ch FP16 neighbor buffer + 32-ch FP16 self-vector buffer.
3. ``fused_equiv_update``: coalesced SoA 1-hop neighbor gather (64 FP16 ch/nbr vs
   Official's 96 ch/nbr), ``vec_self`` + vector Laplacian invariants, scalar projections
   + ``32->64->32`` SiLU MLP (18x fewer FLOPs than Official's ``96->384->96``), vector
   gating + radial soft-clip, ``out_norm`` + global pool, ``coeff_head`` + ``grad_skip``,
   ``local_scale_head``, and per-block ``d_rms`` statistics.
4. ``fused_equiv_finish``: finalize ``d_rms``, run ``scale_head (36->32->1)`` ->
   ``log_scale``, radial soft-clip ``raw_dir / d_rms``, multiply by
   ``exp(log_scale) * exp(local_ls)``, write ``update`` and ``log_scale``.
"""
from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as libdevice

TINY = tl.constexpr(1.1754943508222875e-38)
POOL_SCALE = tl.constexpr(4294967296.0)  # 2**32 fixed-point for deterministic atomic_add
MIN_LOG_SCALE = tl.constexpr(-20.0)


@triton.jit
def _silu(x):
    return x * tl.sigmoid(x)


@triton.jit
def _soft_clip(x, limit: tl.constexpr):
    return limit * libdevice.tanh(x * (1.0 / limit))


@triton.jit
def _layernorm32(x, EPS: tl.constexpr):
    mean = tl.sum(x, 1) * (1.0 / 32.0)
    xc = x - mean[:, None]
    var = tl.sum(xc * xc, 1) * (1.0 / 32.0)
    inv = 1.0 / tl.sqrt(var + EPS)
    return xc * inv[:, None]


@triton.jit
def _safe_norm3(vx, vy, vz):
    sc = tl.maximum(tl.maximum(tl.abs(vx), tl.abs(vy)), tl.maximum(tl.abs(vz), 1.0))
    sx = vx / sc
    sy = vy / sc
    sz = vz / sc
    return sc * tl.sqrt(sx * sx + sy * sy + sz * sz + 1e-24)


@triton.jit
def _history_denominator(vx, vy, vz, scale):
    peak = tl.maximum(tl.maximum(tl.abs(vx), tl.abs(vy)), tl.maximum(tl.abs(vz), 1.0))
    x, y, z = vx / peak, vy / peak, vz / peak
    return tl.maximum(scale, (peak * 1e-30) * tl.sqrt(x * x + y * y + z * z + 1e-24))


@triton.jit
def _radial_clip3(vx, vy, vz, limit: tl.constexpr):
    nrm = _safe_norm3(vx, vy, vz)
    fac = (limit * libdevice.tanh(nrm * (1.0 / limit))) / nrm
    return vx * fac, vy * fac, vz * fac


@triton.jit
def _load_w(W, K: tl.constexpr, N: tl.constexpr):
    k = tl.arange(0, K)
    n = tl.arange(0, N)
    return tl.load(W + k[:, None] * N + n[None, :])


@triton.jit
def fused_equiv_reduce(
    G, LG, LU, PIN, RAW, STAT, POOLS, N,
    PARTS: tl.constexpr, ROWS: tl.constexpr,
):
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

    lgx = tl.where(free, tl.load(LG + rows * 3 + 0, valid, 0.0), 0.0)
    lgy = tl.where(free, tl.load(LG + rows * 3 + 1, valid, 0.0), 0.0)
    lgz = tl.where(free, tl.load(LG + rows * 3 + 2, valid, 0.0), 0.0)

    lux = tl.where(free, tl.load(LU + rows * 3 + 0, valid, 0.0), 0.0)
    luy = tl.where(free, tl.load(LU + rows * 3 + 1, valid, 0.0), 0.0)
    luz = tl.where(free, tl.load(LU + rows * 3 + 2, valid, 0.0), 0.0)

    # Only the direction is used. Half-scale before subtracting opposite FP32 extremes.
    dgx = 0.5 * gx - 0.5 * lgx
    dgy = 0.5 * gy - 0.5 * lgy
    dgz = 0.5 * gz - 0.5 * lgz

    g_p = tl.max(tl.maximum(tl.abs(gx), tl.maximum(tl.abs(gy), tl.abs(gz))), 0)
    lg_p = tl.max(tl.maximum(tl.abs(lgx), tl.maximum(tl.abs(lgy), tl.abs(lgz))), 0)
    lu_p = tl.max(tl.maximum(tl.abs(lux), tl.maximum(tl.abs(luy), tl.abs(luz))), 0)
    dg_p = tl.max(tl.maximum(tl.abs(dgx), tl.maximum(tl.abs(dgy), tl.abs(dgz))), 0)

    gs_d = tl.where(g_p > 0.0, g_p, 1.0)
    lgs_d = tl.where(lg_p > 0.0, lg_p, 1.0)
    lus_d = tl.where(lu_p > 0.0, lu_p, 1.0)
    dgs_d = tl.where(dg_p > 0.0, dg_p, 1.0)

    gsx, gsy, gsz = gx / gs_d, gy / gs_d, gz / gs_d
    lgsx, lgsy, lgsz = lgx / lgs_d, lgy / lgs_d, lgz / lgs_d
    lusx, lusy, lusz = lux / lus_d, luy / lus_d, luz / lus_d
    dgsx, dgsy, dgsz = dgx / dgs_d, dgy / dgs_d, dgz / dgs_d

    g_sq = tl.sum(gsx * gsx + gsy * gsy + gsz * gsz, 0)
    lg_sq = tl.sum(lgsx * lgsx + lgsy * lgsy + lgsz * lgsz, 0)
    lu_sq = tl.sum(lusx * lusx + lusy * lusy + lusz * lusz, 0)
    dg_sq = tl.sum(dgsx * dgsx + dgsy * dgsy + dgsz * dgsz, 0)

    dot_glg = tl.sum(gsx * lgsx + gsy * lgsy + gsz * lgsz, 0)
    dot_dglu = tl.sum(dgsx * lusx + dgsy * lusy + dgsz * lusz, 0)
    free_cnt = tl.sum(free.to(tl.float32), 0)

    tl.store(STAT + 0 * PARTS + pid, g_p)
    tl.store(STAT + 1 * PARTS + pid, g_sq)
    tl.store(STAT + 2 * PARTS + pid, free_cnt)
    tl.store(STAT + 3 * PARTS + pid, lg_p)
    tl.store(STAT + 4 * PARTS + pid, lg_sq)
    tl.store(STAT + 5 * PARTS + pid, lu_p)
    tl.store(STAT + 6 * PARTS + pid, lu_sq)
    tl.store(STAT + 7 * PARTS + pid, dot_glg)
    tl.store(STAT + 8 * PARTS + pid, dg_p)
    tl.store(STAT + 9 * PARTS + pid, dg_sq)
    tl.store(STAT + 10 * PARTS + pid, dot_dglu)

    if pid == 0:
        tl.store(POOLS + tl.arange(0, 64), tl.zeros((64,), tl.int64))


@triton.jit
def fused_equiv_encode(
    RAW, LG, LU, LS, PIN, STAT, FB,
    W_IN1, B_IN1, W_IN2, B_IN2, S_GAMMA, S_BETA,
    W_VIN, W_VNBR,
    S0, PACKED, V0, POOLS,
    N, NPARTS,
    PARTS: tl.constexpr, BM: tl.constexpr, EPS: tl.constexpr,
):
    pid = tl.program_id(0)
    part = tl.arange(0, PARTS)
    pmask = part < NPARTS

    g_peaks = tl.load(STAT + 0 * PARTS + part, pmask, 0.0)
    g_sqs = tl.load(STAT + 1 * PARTS + part, pmask, 0.0)
    frees = tl.load(STAT + 2 * PARTS + part, pmask, 0.0)
    g_peak = tl.max(g_peaks, 0)
    rg = g_peaks / tl.where(g_peak > 0.0, g_peak, 1.0)
    g_sum_sq = tl.sum(g_sqs * rg * rg, 0)
    ms = g_sum_sq / tl.maximum(3.0 * tl.sum(frees, 0), 1.0)
    g_rms = tl.maximum(g_peak * tl.sqrt(tl.maximum(ms, TINY)), TINY)

    if pid == 0:
        lg_peaks = tl.load(STAT + 3 * PARTS + part, pmask, 0.0)
        lg_sqs = tl.load(STAT + 4 * PARTS + part, pmask, 0.0)
        lu_peaks = tl.load(STAT + 5 * PARTS + part, pmask, 0.0)
        lu_sqs = tl.load(STAT + 6 * PARTS + part, pmask, 0.0)
        dot_glgs = tl.load(STAT + 7 * PARTS + part, pmask, 0.0)
        dg_peaks = tl.load(STAT + 8 * PARTS + part, pmask, 0.0)
        dg_sqs = tl.load(STAT + 9 * PARTS + part, pmask, 0.0)
        dot_dglus = tl.load(STAT + 10 * PARTS + part, pmask, 0.0)

        lg_peak = tl.max(lg_peaks, 0)
        lu_peak = tl.max(lu_peaks, 0)
        dg_peak = tl.max(dg_peaks, 0)

        gp_c = tl.maximum(g_peak, 1e-30)
        lgp_c = tl.maximum(lg_peak, 1e-30)
        lup_c = tl.maximum(lu_peak, 1e-30)
        dgp_c = tl.maximum(dg_peak, 1e-30)

        rg_f = g_peaks / gp_c
        rlg_f = lg_peaks / lgp_c
        rlu_f = lu_peaks / lup_c
        rdg_f = dg_peaks / dgp_c

        g_ns = tl.sqrt(tl.sum(g_sqs * rg_f * rg_f, 0) + 1e-24)
        lg_ns = tl.sqrt(tl.sum(lg_sqs * rlg_f * rlg_f, 0) + 1e-24)
        lu_ns = tl.sqrt(tl.sum(lu_sqs * rlu_f * rlu_f, 0) + 1e-24)
        dg_ns = tl.sqrt(tl.sum(dg_sqs * rdg_f * rdg_f, 0) + 1e-24)

        has_hist = tl.where((lu_ns > 1e-12 / lup_c) & (lg_ns > 1e-30 / lgp_c), 1.0, 0.0)
        log_ratio = has_hist * _soft_clip(
            (tl.log(gp_c) + tl.log(g_ns)) - (tl.log(lgp_c) + tl.log(lg_ns)), 6.0
        )
        cos_glg = has_hist * (tl.sum(dot_glgs * rg_f * rlg_f, 0) / (g_ns * lg_ns))
        cos_dglu = has_hist * (tl.sum(dot_dglus * rdg_f * rlu_f, 0) / (dg_ns * lu_ns))

        tl.store(FB + 0, has_hist)
        tl.store(FB + 1, log_ratio)
        tl.store(FB + 2, cos_glg)
        tl.store(FB + 3, cos_dglu)

    ls0 = tl.maximum(tl.exp(tl.load(LS + 0)), TINY)
    ls1 = tl.maximum(tl.exp(tl.load(LS + 1)), TINY)
    ls2 = tl.maximum(tl.exp(tl.load(LS + 2)), TINY)
    u_iso = (ls0 + ls1 + ls2) * (1.0 / 3.0)

    rows = pid * BM + tl.arange(0, BM)
    valid = rows < N
    free = valid & (tl.load(PIN + rows, valid, 1) == 0)

    gx = tl.load(RAW + rows * 3 + 0, valid, 0.0)
    gy = tl.load(RAW + rows * 3 + 1, valid, 0.0)
    gz = tl.load(RAW + rows * 3 + 2, valid, 0.0)
    lgx = tl.where(free, tl.load(LG + rows * 3 + 0, valid, 0.0), 0.0)
    lgy = tl.where(free, tl.load(LG + rows * 3 + 1, valid, 0.0), 0.0)
    lgz = tl.where(free, tl.load(LG + rows * 3 + 2, valid, 0.0), 0.0)
    lux = tl.where(free, tl.load(LU + rows * 3 + 0, valid, 0.0), 0.0)
    luy = tl.where(free, tl.load(LU + rows * 3 + 1, valid, 0.0), 0.0)
    luz = tl.where(free, tl.load(LU + rows * 3 + 2, valid, 0.0), 0.0)

    inv_g = 1.0 / g_rms
    inv_lg = 1.0 / _history_denominator(lgx, lgy, lgz, g_rms)
    inv_u = 1.0 / _history_denominator(lux, luy, luz, u_iso)
    gnx, gny, gnz = gx * inv_g, gy * inv_g, gz * inv_g
    lgnx, lgny, lgnz = lgx * inv_lg, lgy * inv_lg, lgz * inv_lg
    lunx, luny, lunz = lux * inv_u, luy * inv_u, luz * inv_u
    dgnx, dgny, dgnz = gnx - lgnx, gny - lgny, gnz - lgnz

    v0x, v0y, v0z = _radial_clip3(gnx, gny, gnz, 10.0)
    v1x, v1y, v1z = _radial_clip3(lgnx, lgny, lgnz, 10.0)
    v2x, v2y, v2z = _radial_clip3(lunx, luny, lunz, 10.0)
    v3x, v3y, v3z = _radial_clip3(dgnx, dgny, dgnz, 10.0)

    n0 = tl.maximum(_safe_norm3(gnx, gny, gnz), 1e-12)
    n1 = tl.maximum(_safe_norm3(lgnx, lgny, lgnz), 1e-12)
    n2 = tl.maximum(_safe_norm3(lunx, luny, lunz), 1e-12)
    n3 = tl.maximum(_safe_norm3(dgnx, dgny, dgnz), 1e-12)

    u0x, u0y, u0z = gnx / n0, gny / n0, gnz / n0
    u1x, u1y, u1z = lgnx / n1, lgny / n1, lgnz / n1
    u2x, u2y, u2z = lunx / n2, luny / n2, lunz / n2
    u3x, u3y, u3z = dgnx / n3, dgny / n3, dgnz / n3

    m0 = tl.sqrt(v0x * v0x + v0y * v0y + v0z * v0z + 1e-12)
    m1 = tl.sqrt(v1x * v1x + v1y * v1y + v1z * v1z + 1e-12)
    m2 = tl.sqrt(v2x * v2x + v2y * v2y + v2z * v2z + 1e-12)
    m3 = tl.sqrt(v3x * v3x + v3y * v3y + v3z * v3z + 1e-12)

    ln0, ln1, ln2, ln3 = tl.log(n0), tl.log(n1), tl.log(n2), tl.log(n3)
    l0 = _soft_clip(ln0, 6.0)
    l1 = _soft_clip(ln1, 6.0)
    l2 = _soft_clip(ln2, 6.0)
    l3 = _soft_clip(ln3, 6.0)
    l_sec = _soft_clip(ln3 - tl.log(n2 + 1e-4), 6.0)

    c01 = u0x * u1x + u0y * u1y + u0z * u1z
    c02 = u0x * u2x + u0y * u2y + u0z * u2z
    c03 = u0x * u3x + u0y * u3y + u0z * u3z
    c12 = u1x * u2x + u1y * u2y + u1z * u2z
    c13 = u1x * u3x + u1y * u3y + u1z * u3z
    c23 = u2x * u3x + u2y * u3y + u2z * u3z

    # Pack 15 scalars into (BM, 16) FP16 register tile
    c16 = tl.arange(0, 16)[None, :]
    f = tl.zeros((BM, 16), tl.float32)
    f = tl.where(c16 == 0, l0[:, None], f)
    f = tl.where(c16 == 1, l1[:, None], f)
    f = tl.where(c16 == 2, l2[:, None], f)
    f = tl.where(c16 == 3, l3[:, None], f)
    f = tl.where(c16 == 4, l_sec[:, None], f)
    f = tl.where(c16 == 5, m0[:, None], f)
    f = tl.where(c16 == 6, m1[:, None], f)
    f = tl.where(c16 == 7, m2[:, None], f)
    f = tl.where(c16 == 8, m3[:, None], f)
    f = tl.where(c16 == 9, c01[:, None], f)
    f = tl.where(c16 == 10, c02[:, None], f)
    f = tl.where(c16 == 11, c03[:, None], f)
    f = tl.where(c16 == 12, c12[:, None], f)
    f = tl.where(c16 == 13, c13[:, None], f)
    f = tl.where(c16 == 14, c23[:, None], f)

    dtype = W_IN1.dtype.element_ty
    c32 = tl.arange(0, 32)
    h1 = _silu(tl.dot(f.to(dtype), _load_w(W_IN1, 16, 32), out_dtype=tl.float32) + tl.load(B_IN1 + c32)[None, :])
    s0 = tl.dot(h1.to(dtype), _load_w(W_IN2, 32, 32), out_dtype=tl.float32) + tl.load(B_IN2 + c32)[None, :]
    tl.store(S0 + rows[:, None] * 32 + c32[None, :], s0.to(S0.dtype.element_ty))

    ns = _layernorm32(s0, EPS) * tl.load(S_GAMMA + c32)[None, :] + tl.load(S_BETA + c32)[None, :]
    tl.atomic_add(POOLS + c32, (tl.sum(tl.where(valid[:, None], ns, 0.0), 0) * POOL_SCALE).to(tl.int64))
    tl.store(PACKED + rows[:, None] * 64 + c32[None, :], ns.to(PACKED.dtype.element_ty))

    # Vector bank: vec_in (4->6, padded to 8) and fused vec_nbr(vec_in) (4->6, padded to 8)
    c8 = tl.arange(0, 8)
    wi0 = tl.load(W_VIN + 0 * 8 + c8)[None, :]
    wi1 = tl.load(W_VIN + 1 * 8 + c8)[None, :]
    wi2 = tl.load(W_VIN + 2 * 8 + c8)[None, :]
    wi3 = tl.load(W_VIN + 3 * 8 + c8)[None, :]

    vin_x = v0x[:, None] * wi0 + v1x[:, None] * wi1 + v2x[:, None] * wi2 + v3x[:, None] * wi3
    vin_y = v0y[:, None] * wi0 + v1y[:, None] * wi1 + v2y[:, None] * wi2 + v3y[:, None] * wi3
    vin_z = v0z[:, None] * wi0 + v1z[:, None] * wi1 + v2z[:, None] * wi2 + v3z[:, None] * wi3

    tl.store(V0 + rows[:, None] * 32 + (0 + c8)[None, :], vin_x.to(V0.dtype.element_ty))
    tl.store(V0 + rows[:, None] * 32 + (8 + c8)[None, :], vin_y.to(V0.dtype.element_ty))
    tl.store(V0 + rows[:, None] * 32 + (16 + c8)[None, :], vin_z.to(V0.dtype.element_ty))
    tl.store(V0 + rows * 32 + 24, v0x.to(V0.dtype.element_ty))
    tl.store(V0 + rows * 32 + 25, v0y.to(V0.dtype.element_ty))
    tl.store(V0 + rows * 32 + 26, v0z.to(V0.dtype.element_ty))

    wn0 = tl.load(W_VNBR + 0 * 8 + c8)[None, :]
    wn1 = tl.load(W_VNBR + 1 * 8 + c8)[None, :]
    wn2 = tl.load(W_VNBR + 2 * 8 + c8)[None, :]
    wn3 = tl.load(W_VNBR + 3 * 8 + c8)[None, :]

    vn_x = v0x[:, None] * wn0 + v1x[:, None] * wn1 + v2x[:, None] * wn2 + v3x[:, None] * wn3
    vn_y = v0y[:, None] * wn0 + v1y[:, None] * wn1 + v2y[:, None] * wn2 + v3y[:, None] * wn3
    vn_z = v0z[:, None] * wn0 + v1z[:, None] * wn1 + v2z[:, None] * wn2 + v3z[:, None] * wn3

    tl.store(PACKED + rows[:, None] * 64 + (32 + c8)[None, :], vn_x.to(PACKED.dtype.element_ty))
    tl.store(PACKED + rows[:, None] * 64 + (40 + c8)[None, :], vn_y.to(PACKED.dtype.element_ty))
    tl.store(PACKED + rows[:, None] * 64 + (48 + c8)[None, :], vn_z.to(PACKED.dtype.element_ty))


@triton.jit
def fused_equiv_update(
    PACKED, NEIGHBORS, BLOCK_DEGREE, INV_DEGREE, S0, V0, PIN, POOLS,
    W_VSELF, W_NBR, W_GLOB, B_COMB, W_INVA, W_INVB,
    W_MLP1, B_MLP1, W_MLP2, B_MLP2,
    W_GATEA, B_GATEA, W_GATEB, B_GATEB,
    OUT_GAMMA, OUT_BETA,
    W_C1, B_C1, W_C2, B_C2,
    W_L1, B_L1, W_L2, B_L2,
    GRAD_SKIP,
    RAW_DIR, DSTAT,
    N, PADDED: tl.constexpr, DBLOCKS: tl.constexpr,
    BM: tl.constexpr, EPS: tl.constexpr, LOCAL_CAP: tl.constexpr,
    NVECS: tl.constexpr, POST_RMS: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    valid = rows < N
    free = valid & (tl.load(PIN + rows, valid, 1) == 0)
    c32 = tl.arange(0, 32)
    c8 = tl.arange(0, 8)
    dtype = W_NBR.dtype.element_ty

    # Global context sg @ W_glob + b_comb computed ONCE per block!
    sg = tl.load(POOLS + c32).to(tl.float32) * (1.0 / POOL_SCALE) / N
    glob_term = tl.sum(sg[:, None] * tl.load(W_GLOB + c32[:, None] * 32 + c32[None, :]), 0) + tl.load(B_COMB + c32)

    # Coalesced 1-hop neighbor mean over 64-ch FP16 cache line [ns(32), v_nbr(24), pad(8)]
    ms = tl.zeros((BM, 32), tl.float32)
    vh1_x = tl.zeros((BM, 8), tl.float32)
    vh1_y = tl.zeros((BM, 8), tl.float32)
    vh1_z = tl.zeros((BM, 8), tl.float32)
    deg_limit = tl.load(BLOCK_DEGREE + pid)
    for slot in range(deg_limit):
        src = tl.load(NEIGHBORS + slot * PADDED + rows)
        base = PACKED + src[:, None] * 64
        ms += tl.load(base + c32[None, :]).to(tl.float32)
        vh1_x += tl.load(base + (32 + c8)[None, :]).to(tl.float32)
        vh1_y += tl.load(base + (40 + c8)[None, :]).to(tl.float32)
        vh1_z += tl.load(base + (48 + c8)[None, :]).to(tl.float32)

    inv_deg = tl.load(INV_DEGREE + rows)[:, None]
    ms *= inv_deg
    vh1_x *= inv_deg
    vh1_y *= inv_deg
    vh1_z *= inv_deg

    # Load v0 (6 vecs padded to 8) and v_ref
    v0_x = tl.load(V0 + rows[:, None] * 32 + (0 + c8)[None, :]).to(tl.float32)
    v0_y = tl.load(V0 + rows[:, None] * 32 + (8 + c8)[None, :]).to(tl.float32)
    v0_z = tl.load(V0 + rows[:, None] * 32 + (16 + c8)[None, :]).to(tl.float32)
    vr_x = tl.load(V0 + rows * 32 + 24).to(tl.float32)
    vr_y = tl.load(V0 + rows * 32 + 25).to(tl.float32)
    vr_z = tl.load(V0 + rows * 32 + 26).to(tl.float32)

    # Compute v_s = vec_self(v0) in registers (NVECS-term unrolled linear)
    vs_x = tl.zeros((BM, 8), tl.float32)
    vs_y = tl.zeros((BM, 8), tl.float32)
    vs_z = tl.zeros((BM, 8), tl.float32)
    for j in tl.static_range(NVECS):
        wj = tl.load(W_VSELF + j * 8 + c8)[None, :]
        mj = c8[None, :] == j
        vs_x += tl.sum(tl.where(mj, v0_x, 0.0), 1)[:, None] * wj
        vs_y += tl.sum(tl.where(mj, v0_y, 0.0), 1)[:, None] * wj
        vs_z += tl.sum(tl.where(mj, v0_z, 0.0), 1)[:, None] * wj

    vd_x = vs_x - vh1_x
    vd_y = vs_y - vh1_y
    vd_z = vs_z - vh1_z

    # Exact O(3)-invariant vector features (4 x 6 -> 2 interleaved (BM, 16) tiles)
    ns_v = tl.sqrt(vs_x * vs_x + vs_y * vs_y + vs_z * vs_z + 1e-12)
    n1_v = tl.sqrt(vh1_x * vh1_x + vh1_y * vh1_y + vh1_z * vh1_z + 1e-12)
    inv0 = _soft_clip(ns_v, 6.0)
    inv1 = _soft_clip(n1_v, 6.0)
    inv2 = (vs_x * vh1_x + vs_y * vh1_y + vs_z * vh1_z) / (ns_v * n1_v)
    inv3 = _soft_clip((vs_x * vr_x[:, None] + vs_y * vr_y[:, None] + vs_z * vr_z[:, None]) / ns_v, 6.0)

    inv_a = tl.reshape(tl.join(inv0, inv1), (BM, 16)).to(dtype)
    inv_b = tl.reshape(tl.join(inv2, inv3), (BM, 16)).to(dtype)

    s = tl.load(S0 + rows[:, None] * 32 + c32[None, :]).to(tl.float32) + glob_term[None, :]
    s += tl.dot(ms.to(dtype), _load_w(W_NBR, 32, 32), out_dtype=tl.float32)
    s += tl.dot(inv_a, _load_w(W_INVA, 16, 32), out_dtype=tl.float32)
    s += tl.dot(inv_b, _load_w(W_INVB, 16, 32), out_dtype=tl.float32)

    # Scalar MLP (32 -> 64 -> 32 SiLU, LayerNorm folded into W_MLP1/B_MLP1)
    sn_m = _layernorm32(s, EPS).to(dtype)
    c64 = tl.arange(0, 64)
    hm = _silu(tl.dot(sn_m, _load_w(W_MLP1, 32, 64), out_dtype=tl.float32) + tl.load(B_MLP1 + c64)[None, :]).to(dtype)
    s += tl.dot(hm, _load_w(W_MLP2, 64, 32), out_dtype=tl.float32) + tl.load(B_MLP2 + c32)[None, :]

    # Vector gating (LayerNorm folded into W_GATEA/B)
    sn_g = _layernorm32(s, EPS).to(dtype)
    c16 = tl.arange(0, 16)
    ga = 2.0 * libdevice.tanh(0.5 * (tl.dot(sn_g, _load_w(W_GATEA, 32, 16), out_dtype=tl.float32) + tl.load(B_GATEA + c16)[None, :]))
    gb = 2.0 * libdevice.tanh(0.5 * (tl.dot(sn_g, _load_w(W_GATEB, 32, 16), out_dtype=tl.float32) + tl.load(B_GATEB + c16)[None, :]))
    g_s, g_1 = tl.split(tl.reshape(ga, (BM, 8, 2)))
    g_d, _ = tl.split(tl.reshape(gb, (BM, 8, 2)))

    vn_x = v0_x + g_s * vs_x + g_1 * vh1_x + g_d * vd_x
    vn_y = v0_y + g_s * vs_y + g_1 * vh1_y + g_d * vd_y
    vn_z = v0_z + g_s * vs_z + g_1 * vh1_z + g_d * vd_z
    vn_x, vn_y, vn_z = _radial_clip3(vn_x, vn_y, vn_z, 12.0)

    # out_norm(s) -> global mean pool into POOLS[32..63]
    ns_out = _layernorm32(s, EPS) * tl.load(OUT_GAMMA + c32)[None, :] + tl.load(OUT_BETA + c32)[None, :]
    tl.atomic_add(POOLS + 32 + c32, (tl.sum(tl.where(valid[:, None], ns_out, 0.0), 0) * POOL_SCALE).to(tl.int64))
    ns_out_h = ns_out.to(dtype)

    # coeff_head (32 -> 32 -> NVECS) -> raw_dir
    ch = _silu(tl.dot(ns_out_h, _load_w(W_C1, 32, 32), out_dtype=tl.float32) + tl.load(B_C1 + c32)[None, :]).to(dtype)
    c_raw = tl.dot(ch, _load_w(W_C2, 32, 16), out_dtype=tl.float32) + tl.load(B_C2 + c16)[None, :]
    coeffs, _ = tl.split(tl.reshape(c_raw, (BM, 8, 2)))
    coeffs = tl.where((c8 < NVECS)[None, :], coeffs, 0.0)

    gskip = tl.load(GRAD_SKIP)
    rdx = tl.where(free, tl.sum(coeffs * vn_x, 1) + gskip * vr_x, 0.0)
    rdy = tl.where(free, tl.sum(coeffs * vn_y, 1) + gskip * vr_y, 0.0)
    rdz = tl.where(free, tl.sum(coeffs * vn_z, 1) + gskip * vr_z, 0.0)

    # local_scale_head (32 -> 16 -> 1, damped <= 0)
    lh = _silu(tl.dot(ns_out_h, _load_w(W_L1, 32, 16), out_dtype=tl.float32) + tl.load(B_L1 + c16)[None, :])
    raw_ls = tl.sum(lh * tl.load(W_L2 + c16)[None, :], 1) + tl.load(B_L2)
    local_exp = tl.exp(-LOCAL_CAP * tl.sigmoid(raw_ls))

    if POST_RMS:
        rdx = rdx * local_exp
        rdy = rdy * local_exp
        rdz = rdz * local_exp
        store_lexp = tl.full((BM,), 1.0, tl.float32)
    else:
        store_lexp = local_exp

    tl.store(RAW_DIR + rows * 4 + 0, rdx, valid)
    tl.store(RAW_DIR + rows * 4 + 1, rdy, valid)
    tl.store(RAW_DIR + rows * 4 + 2, rdz, valid)
    tl.store(RAW_DIR + rows * 4 + 3, store_lexp, valid)

    # Partial free-vertex RMS stats for raw_dir
    d_p = tl.max(tl.maximum(tl.abs(rdx), tl.maximum(tl.abs(rdy), tl.abs(rdz))), 0)
    ds_d = tl.where(d_p > 0.0, d_p, 1.0)
    dsx, dsy, dsz = rdx / ds_d, rdy / ds_d, rdz / ds_d
    d_sq = tl.sum(dsx * dsx + dsy * dsy + dsz * dsz, 0)
    d_free = tl.sum(free.to(tl.float32), 0)
    tl.store(DSTAT + 0 * DBLOCKS + pid, d_p)
    tl.store(DSTAT + 1 * DBLOCKS + pid, d_sq)
    tl.store(DSTAT + 2 * DBLOCKS + pid, d_free)


@triton.jit
def fused_equiv_finish(
    POOLS, FB, RAW_DIR, DSTAT, LS,
    W_S1, B_S1, W_S2, B_S2,
    UPDATE, LS_NEW,
    N, NDBLOCKS,
    DBLOCKS: tl.constexpr, ROWS: tl.constexpr, DIR_CAP: tl.constexpr,
):
    # Reduce d_rms
    b = tl.arange(0, DBLOCKS)
    bmask = b < NDBLOCKS
    d_peaks = tl.load(DSTAT + 0 * DBLOCKS + b, bmask, 0.0)
    d_sqs = tl.load(DSTAT + 1 * DBLOCKS + b, bmask, 0.0)
    d_frees = tl.load(DSTAT + 2 * DBLOCKS + b, bmask, 0.0)
    d_peak = tl.max(d_peaks, 0)
    rd = d_peaks / tl.where(d_peak > 0.0, d_peak, 1.0)
    d_ms = tl.sum(d_sqs * rd * rd, 0) / tl.maximum(3.0 * tl.sum(d_frees, 0), 1.0)
    d_rms = tl.maximum(d_peak * tl.sqrt(tl.maximum(d_ms, TINY)), 1e-6)

    # scale_head([pooled_out(32), fb(4)]) -> scalar delta -> log_scale
    k64 = tl.arange(0, 64)
    k32 = tl.arange(0, 32)
    p_val = tl.load(POOLS + 32 + k64, k64 < 32, 0).to(tl.float32) * (1.0 / POOL_SCALE) / N
    fb_val = tl.load(FB + (k64 - 32), (k64 >= 32) & (k64 < 36), 0.0)
    inp = tl.where(k64 < 32, p_val, fb_val)
    h = _silu(tl.sum(inp[:, None] * tl.load(W_S1 + k64[:, None] * 32 + k32[None, :]), 0) + tl.load(B_S1 + k32))
    z = tl.sum(h * tl.load(W_S2 + k32), 0) + tl.load(B_S2)
    delta = 2.0 * libdevice.tanh(0.5 * z) - 1.0

    col = tl.arange(0, 4)
    log_scale = tl.maximum(tl.load(LS + col, col < 3, 0.0) + delta, MIN_LOG_SCALE)
    pid = tl.program_id(0)
    if pid == 0:
        tl.store(LS_NEW + col, log_scale, col < 3)

    # Broadcast log_scale.exp() (isotropic across 3 axes, preserving per-axis LS if distinct)
    sc0 = tl.exp(tl.maximum(tl.load(LS + 0) + delta, MIN_LOG_SCALE))
    sc1 = tl.exp(tl.maximum(tl.load(LS + 1) + delta, MIN_LOG_SCALE))
    sc2 = tl.exp(tl.maximum(tl.load(LS + 2) + delta, MIN_LOG_SCALE))

    rows = pid * ROWS + tl.arange(0, ROWS)
    valid = rows < N
    inv_d = 1.0 / d_rms
    ux = tl.load(RAW_DIR + rows * 4 + 0, valid, 0.0) * inv_d
    uy = tl.load(RAW_DIR + rows * 4 + 1, valid, 0.0) * inv_d
    uz = tl.load(RAW_DIR + rows * 4 + 2, valid, 0.0) * inv_d
    lexp = tl.load(RAW_DIR + rows * 4 + 3, valid, 0.0)

    dx, dy, dz = _radial_clip3(ux, uy, uz, DIR_CAP)
    tl.store(UPDATE + rows * 3 + 0, (sc0 * lexp) * dx, valid)
    tl.store(UPDATE + rows * 3 + 1, (sc1 * lexp) * dy, valid)
    tl.store(UPDATE + rows * 3 + 2, (sc2 * lexp) * dz, valid)


def _pack_w(
    linear: torch.nn.Linear,
    device: torch.device,
    *,
    rows: int | None = None,
    cols: int | None = None,
    scale: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    w = linear.weight.detach().double().T
    if scale is not None:
        w = scale.detach().double()[:, None] * w
    out = torch.zeros(rows or w.shape[0], cols or w.shape[1], dtype=torch.float64, device=device)
    out[: w.shape[0], : w.shape[1]] = w
    return out.to(out_dtype).contiguous()


def _pack_b(
    linear: torch.nn.Linear,
    device: torch.device,
    *,
    size: int | None = None,
    norm: torch.nn.LayerNorm | None = None,
) -> torch.Tensor:
    b = linear.bias.detach().double()
    if norm is not None:
        b = b + norm.bias.detach().double() @ linear.weight.detach().double().T
    out = torch.zeros(size or len(b), dtype=torch.float64, device=device)
    out[: len(b)] = b
    return out.float().contiguous()


class FusedEquivV4:
    """Fused 4-stage Triton inference engine for EquivOptV4(d=1, w=32, nv=6, 1-hop, damped)."""

    @staticmethod
    def supports(network: Any) -> bool:
        from research.official_lopt.models import EquivOptV4

        return (
            type(network) is EquivOptV4
            and network.depth == 1
            and network.width == 32
            and network.n_vecs in (6, 8)
            and (not network.two_hop)
            and network.local_scale_mode == "damped"
        )

    def __init__(self, network: Any, graph: Any, vertices: int) -> None:
        if not self.supports(network):
            raise ValueError("FusedEquivV4 requires EquivOptV4(depth=1, width=32, n_vecs in (6,8), two_hop=False, damped)")
        device = graph.row_ptr.device
        self.vertices = int(vertices)
        self.n_vecs = int(network.n_vecs)
        self.post_rms = bool(getattr(network, "post_rms", False))
        block, warps = (32, 2) if vertices < 12000 else (64, 4)
        self.block = block
        self.warps = warps
        padded = triton.cdiv(vertices, block) * block
        self.padded = padded

        blk = network.blocks[0]
        self.eps = float(blk.s_norm.eps)
        self.local_cap = float(network.local_scale_cap)
        self.dir_cap = float(network.dir_cap)
        nv = self.n_vecs

        # Stage 2 weights
        self.w_in1 = _pack_w(network.scalar_in[0], device, rows=16, cols=32)
        self.b_in1 = _pack_b(network.scalar_in[0], device, size=32)
        self.w_in2 = _pack_w(network.scalar_in[2], device, rows=32, cols=32)
        self.b_in2 = _pack_b(network.scalar_in[2], device, size=32)
        self.s_gamma = blk.s_norm.weight.detach().float().to(device).contiguous()
        self.s_beta = blk.s_norm.bias.detach().float().to(device).contiguous()

        # Vector projections (4->nv padded to 4x8; pre-fused vec_nbr(vec_in) 4x8; vec_self nvx8)
        w_vin_d = network.vec_in.weight.detach().double().T  # (4, nv)
        w_vnbr_d = blk.vec_nbr.weight.detach().double().T  # (nv, nv)
        w_vself_d = blk.vec_self.weight.detach().double().T  # (nv, nv)

        w_vin = torch.zeros(4, 8, dtype=torch.float64, device=device)
        w_vin[:, :nv] = w_vin_d
        self.w_vin = w_vin.float().contiguous()

        w_vnbr = torch.zeros(4, 8, dtype=torch.float64, device=device)
        w_vnbr[:, :nv] = w_vin_d @ w_vnbr_d
        self.w_vnbr = w_vnbr.float().contiguous()

        w_vself = torch.zeros(nv, 8, dtype=torch.float64, device=device)
        w_vself[:, :nv] = w_vself_d
        self.w_vself = w_vself.float().contiguous()

        # Stage 3 weights
        self.w_nbr = _pack_w(blk.s_nbr_proj, device, rows=32, cols=32)
        self.w_glob = _pack_w(blk.s_glob_proj, device, rows=32, cols=32, out_dtype=torch.float32)
        self.b_comb = (
            blk.s_nbr_proj.bias.detach().double()
            + blk.s_glob_proj.bias.detach().double()
            + blk.s_inv_proj.bias.detach().double()
        ).to(device=device, dtype=torch.float32).contiguous()

        # Interleave s_inv_proj (4*nv, 32) into w_inva (16, 32) and w_invb (16, 32)
        w_inv_d = blk.s_inv_proj.weight.detach().double().T  # (4*nv, 32)
        w_inva = torch.zeros(16, 32, dtype=torch.float64, device=device)
        w_invb = torch.zeros(16, 32, dtype=torch.float64, device=device)
        for k in range(nv):
            w_inva[2 * k] = w_inv_d[k]
            w_inva[2 * k + 1] = w_inv_d[nv + k]
            w_invb[2 * k] = w_inv_d[2 * nv + k]
            w_invb[2 * k + 1] = w_inv_d[3 * nv + k]
        self.w_inva = w_inva.to(torch.float16).contiguous()
        self.w_invb = w_invb.to(torch.float16).contiguous()

        # Scalar MLP (fold LayerNorm into first Linear)
        mlp_ln = blk.s_mlp[0]
        self.w_mlp1 = _pack_w(blk.s_mlp[1], device, rows=32, cols=64, scale=mlp_ln.weight)
        self.b_mlp1 = _pack_b(blk.s_mlp[1], device, size=64, norm=mlp_ln)
        self.w_mlp2 = _pack_w(blk.s_mlp[3], device, rows=64, cols=32)
        self.b_mlp2 = _pack_b(blk.s_mlp[3], device, size=32)

        # Vector gate (fold LayerNorm; interleave (g_s, g_1) in gate_a and (g_d, 0) in gate_b)
        g_ln = blk.vec_gate[0]
        g_lin = blk.vec_gate[1]
        wg_full = g_ln.weight.detach().double()[:, None] * g_lin.weight.detach().double().T  # (32, 3*nv)
        bg_full = g_lin.bias.detach().double() + g_ln.bias.detach().double() @ g_lin.weight.detach().double().T  # (3*nv,)
        w_ga = torch.zeros(32, 16, dtype=torch.float64, device=device)
        b_ga = torch.zeros(16, dtype=torch.float64, device=device)
        w_gb = torch.zeros(32, 16, dtype=torch.float64, device=device)
        b_gb = torch.zeros(16, dtype=torch.float64, device=device)
        for k in range(nv):
            w_ga[:, 2 * k] = wg_full[:, k]
            w_ga[:, 2 * k + 1] = wg_full[:, nv + k]
            b_ga[2 * k] = bg_full[k]
            b_ga[2 * k + 1] = bg_full[nv + k]
            w_gb[:, 2 * k] = wg_full[:, 2 * nv + k]
            b_gb[2 * k] = bg_full[2 * nv + k]
        self.w_gatea = w_ga.to(torch.float16).contiguous()
        self.b_gatea = b_ga.float().contiguous()
        self.w_gateb = w_gb.to(torch.float16).contiguous()
        self.b_gateb = b_gb.float().contiguous()

        # out_norm
        self.out_gamma = network.out_norm.weight.detach().float().to(device).contiguous()
        self.out_beta = network.out_norm.bias.detach().float().to(device).contiguous()

        # coeff_head (32 -> 32 -> nv placed at even columns of 16)
        self.w_c1 = _pack_w(network.coeff_head[0], device, rows=32, cols=32)
        self.b_c1 = _pack_b(network.coeff_head[0], device, size=32)
        wc2_d = network.coeff_head[2].weight.detach().double().T  # (32, nv)
        bc2_d = network.coeff_head[2].bias.detach().double()  # (nv,)
        w_c2 = torch.zeros(32, 16, dtype=torch.float64, device=device)
        b_c2 = torch.zeros(16, dtype=torch.float64, device=device)
        for k in range(nv):
            w_c2[:, 2 * k] = wc2_d[:, k]
            b_c2[2 * k] = bc2_d[k]
        self.w_c2 = w_c2.to(torch.float16).contiguous()
        self.b_c2 = b_c2.float().contiguous()

        # local_scale_head (32 -> 16 -> 1)
        self.w_l1 = _pack_w(network.local_scale_head[0], device, rows=32, cols=16)
        self.b_l1 = _pack_b(network.local_scale_head[0], device, size=16)
        self.w_l2 = network.local_scale_head[2].weight.detach().float().view(16).to(device).contiguous()
        self.b_l2 = network.local_scale_head[2].bias.detach().float().view(1).to(device).contiguous()
        self.grad_skip = network.grad_skip.detach().float().view(1).to(device).contiguous()

        # scale_head ((32+4)=36 -> 32 -> 1), FP32
        self.w_s1 = _pack_w(network.scale_head[0], device, rows=64, cols=32, out_dtype=torch.float32)
        self.b_s1 = _pack_b(network.scale_head[0], device, size=32)
        self.w_s2 = network.scale_head[2].weight.detach().float().view(32).to(device).contiguous()
        self.b_s2 = network.scale_head[2].bias.detach().float().view(1).to(device).contiguous()

        # Coalesced SoA neighbor table (degree, padded) + per-block max degree
        counts = graph.row_ptr[1:] - graph.row_ptr[:-1]
        degree = max(int(counts.max()), 1)
        self.neighbors = torch.full((degree, padded), padded, dtype=torch.int32, device=device)
        rows = torch.repeat_interleave(torch.arange(vertices, device=device), counts)
        slots = torch.arange(len(rows), device=device) - graph.row_ptr[rows]
        self.neighbors[slots, rows] = graph.neighbors.to(torch.int32)
        padded_counts = torch.zeros(padded, dtype=torch.int32, device=device)
        padded_counts[:vertices] = counts.to(torch.int32)
        self.block_degree = padded_counts.view(-1, block).amax(dim=1).clamp_min(1).contiguous()
        self.inverse_degree = torch.ones(padded, device=device)
        self.inverse_degree[:vertices] = 1.0 / counts.clamp_min(1)

        # Workspace buffers (all fixed-address -> 100% CUDA Graph safe!)
        self.stat_rows = max(64, triton.next_power_of_2(triton.cdiv(vertices, 256)))
        self.parts = triton.cdiv(vertices, self.stat_rows)
        self.parts_padded = triton.next_power_of_2(self.parts)
        self.stat = torch.zeros(11 * self.parts_padded, device=device)
        self.fb = torch.zeros(4, device=device)
        self.pools = torch.zeros(64, dtype=torch.int64, device=device)
        self.s0 = torch.zeros(padded, 32, dtype=torch.float16, device=device)
        self.packed = torch.zeros(padded + 1, 64, dtype=torch.float16, device=device)
        self.v0 = torch.zeros(padded, 32, dtype=torch.float16, device=device)
        self.raw_dir = torch.zeros(padded, 4, dtype=torch.float32, device=device)
        self.n_dblocks = triton.cdiv(vertices, block)
        self.dblocks_padded = triton.next_power_of_2(self.n_dblocks)
        self.dstat = torch.zeros(3 * self.dblocks_padded, device=device)

    def __call__(self, *, gradient: torch.Tensor, history: Any, pinned: torch.Tensor, graph: Any):
        from nedo.state import History

        if gradient.shape[0] != 1:
            raise ValueError(f"FusedEquivV4 requires batch size 1, got {gradient.shape[0]}")
        n = self.vertices
        raw = torch.empty_like(gradient)
        update = torch.empty_like(gradient)
        log_scale = torch.empty_like(history.log_scale)
        pinned_u8 = pinned.view(torch.uint8)

        fused_equiv_reduce[(self.parts,)](
            gradient, history.last_gradient, history.last_update, pinned_u8,
            raw, self.stat, self.pools, n,
            self.parts_padded, self.stat_rows,
            num_warps=4,
        )
        fused_equiv_encode[(self.n_dblocks,)](
            raw, history.last_gradient, history.last_update, history.log_scale, pinned_u8,
            self.stat, self.fb,
            self.w_in1, self.b_in1, self.w_in2, self.b_in2, self.s_gamma, self.s_beta,
            self.w_vin, self.w_vnbr,
            self.s0, self.packed, self.v0, self.pools,
            n, self.parts,
            self.parts_padded, self.block, self.eps,
            num_warps=self.warps, num_stages=1,
        )
        fused_equiv_update[(self.n_dblocks,)](
            self.packed, self.neighbors, self.block_degree, self.inverse_degree,
            self.s0, self.v0, pinned_u8, self.pools,
            self.w_vself, self.w_nbr, self.w_glob, self.b_comb, self.w_inva, self.w_invb,
            self.w_mlp1, self.b_mlp1, self.w_mlp2, self.b_mlp2,
            self.w_gatea, self.b_gatea, self.w_gateb, self.b_gateb,
            self.out_gamma, self.out_beta,
            self.w_c1, self.b_c1, self.w_c2, self.b_c2,
            self.w_l1, self.b_l1, self.w_l2, self.b_l2,
            self.grad_skip,
            self.raw_dir, self.dstat,
            n, self.padded, self.dblocks_padded,
            self.block, self.eps, self.local_cap,
            self.n_vecs, self.post_rms,
            num_warps=self.warps, num_stages=1,
        )
        fused_equiv_finish[(triton.cdiv(n, 512),)](
            self.pools, self.fb, self.raw_dir, self.dstat, history.log_scale,
            self.w_s1, self.b_s1, self.w_s2, self.b_s2,
            update, log_scale,
            n, self.n_dblocks,
            self.dblocks_padded, 512, self.dir_cap,
            num_warps=4,
        )
        return update, History(raw, update, log_scale)
