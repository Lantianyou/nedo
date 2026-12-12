"""Fused Triton JIT kernels for full NeDO V2 Multigrid neural optimizer inference.

Extends the 9-stage fused multigrid pipeline to support all NeDO V2 physics & architecture features
with zero host synchronizations and full CUDA-Graph capturability:
    * Corotational 3x3 symmetric float64 Jacobi eigensolver + Kabsch SO(3) 3x3 SVD (zero cuSOLVER)
    * Fused Krylov-m ring-buffer statistics, in-place single-slot update, zero-copy Gram trimming,
      H-orthogonal combination, trust-region/secant backtrack, and linear momentum conservation
    * Stiffness-weighted message passing (``stiff_msg``) fused in a single neighbor-gather pass
    * Secant momentum (6 input channels + ``momentum_head``), deviatoric ``hessian_frame`` (6 ch),
      ``geom_features`` (lever-arm encoder + post-prolongation injection), ``rodrigues_coarse``
      (torque restriction + SO(3) exponential map rigid coarse displacement), ``krylov_res_encoder``
      (residual encoder + torque injection), ``zero_dir_bias``, ``coarse_local_scale``,
      ``jacobi_smoother``, and ``monotone_guard``.
"""
from __future__ import annotations

import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as libdevice

from .common import MIN_LOG_SCALE, POOL_SCALE, TINY
from .kernels import (
    HESS_EPS,
    _accum_feat,
    _bias_tiles,
    _dot,
    _dot_rows,
    _dot_split,
    _gelu,
    _linear,
    _load,
    _normalize,
    _safe_cosine,
    _safe_vec_norm,
    _scale_shift,
    _sigmoid,
    _silu,
    _soft_clip,
    _store,
)

SQRT2 = tl.constexpr(1.4142135623730951)
LOG_025 = tl.constexpr(-1.3862943611198906)
LN2 = tl.constexpr(0.6931471805599453)


# ---------------------------------------------------------------------------
# 1. Corotational & Live Lever Arm Kernels (100% CUDA-Graph safe, float64)
# ---------------------------------------------------------------------------


@triton.jit
def _jacobi_rot3(a_pp, a_qq, a_pq, a_pr, a_qr, v0p, v1p, v2p, v0q, v1q, v2q):
    """One 3x3 symmetric Jacobi Givens rotation in float64 registers."""
    active = tl.abs(a_pq) > 1e-30
    safe_pq = tl.where(active, a_pq, 1.0)
    tau = (a_qq - a_pp) / (2.0 * safe_pq)
    sign_t = tl.where(tau >= 0.0, 1.0, -1.0)
    t = tl.where(active, sign_t / (tl.abs(tau) + tl.sqrt(1.0 + tau * tau)), 0.0)
    c = tl.rsqrt(1.0 + t * t)
    s = t * c

    n_pp = c * c * a_pp - 2.0 * s * c * a_pq + s * s * a_qq
    n_qq = s * s * a_pp + 2.0 * s * c * a_pq + c * c * a_qq
    n_pq = tl.where(active, 0.0, a_pq)
    n_pr = c * a_pr - s * a_qr
    n_qr = s * a_pr + c * a_qr

    nv0p = c * v0p - s * v0q
    nv1p = c * v1p - s * v1q
    nv2p = c * v2p - s * v2q
    nv0q = s * v0p + c * v0q
    nv1q = s * v1p + c * v1q
    nv2q = s * v2p + c * v2q
    return n_pp, n_qq, n_pq, n_pr, n_qr, nv0p, nv1p, nv2p, nv0q, nv1q, nv2q


@triton.jit
def _eigh3x3_f64(a00, a11, a22, a01, a02, a12):
    """Exact 3x3 symmetric eigendecomposition in float64 registers (ascending eigenvalues).

    Returns ``(e0, e1, e2, v00, v10, v20, v01, v11, v21, v02, v12, v22)`` where column ``k``
    is ``(v0k, v1k, v2k)`` corresponding to ``ek`` with ``e0 <= e1 <= e2``.
    """
    z = a00 * 0.0
    o = z + 1.0
    v00, v10, v20 = o, z, z
    v01, v11, v21 = z, o, z
    v02, v12, v22 = z, z, o

    # 6 sweeps x 3 pairs = 18 scalar Givens rotations in registers (< 1e-15 accuracy).
    for _ in tl.static_range(0, 6):
        a00, a11, a01, a02, a12, v00, v10, v20, v01, v11, v21 = _jacobi_rot3(
            a00, a11, a01, a02, a12, v00, v10, v20, v01, v11, v21,
        )
        a00, a22, a02, a01, a12, v00, v10, v20, v02, v12, v22 = _jacobi_rot3(
            a00, a22, a02, a01, a12, v00, v10, v20, v02, v12, v22,
        )
        a11, a22, a12, a01, a02, v01, v11, v21, v02, v12, v22 = _jacobi_rot3(
            a11, a22, a12, a01, a02, v01, v11, v21, v02, v12, v22,
        )

    # Sort ascending: (0,1), (1,2), (0,1).
    sw = a00 > a11
    t = tl.where(sw, a00, a11)
    a00 = tl.where(sw, a11, a00)
    a11 = t
    tv0 = tl.where(sw, v00, v01)
    tv1 = tl.where(sw, v10, v11)
    tv2 = tl.where(sw, v20, v21)
    v00 = tl.where(sw, v01, v00)
    v10 = tl.where(sw, v11, v10)
    v20 = tl.where(sw, v21, v20)
    v01, v11, v21 = tv0, tv1, tv2

    sw = a11 > a22
    t = tl.where(sw, a11, a22)
    a11 = tl.where(sw, a22, a11)
    a22 = t
    tv0 = tl.where(sw, v01, v02)
    tv1 = tl.where(sw, v11, v12)
    tv2 = tl.where(sw, v21, v22)
    v01 = tl.where(sw, v02, v01)
    v11 = tl.where(sw, v12, v11)
    v21 = tl.where(sw, v22, v21)
    v02, v12, v22 = tv0, tv1, tv2

    sw = a00 > a11
    t = tl.where(sw, a00, a11)
    a00 = tl.where(sw, a11, a00)
    a11 = t
    tv0 = tl.where(sw, v00, v01)
    tv1 = tl.where(sw, v10, v11)
    tv2 = tl.where(sw, v20, v21)
    v00 = tl.where(sw, v01, v00)
    v10 = tl.where(sw, v11, v10)
    v20 = tl.where(sw, v21, v20)
    v01, v11, v21 = tv0, tv1, tv2

    return a00, a11, a22, v00, v10, v20, v01, v11, v21, v02, v12, v22


@triton.jit
def v2_live_lever_c_kernel(
    POS, R_NBR, R_BDEG, R_INVDEG, C_MEAN, SIGMA_C, NC,
    C_PADDED, F_PADDED, BM: tl.constexpr,
):
    """Compute coarse centroids ``c_mean`` and RMS radii ``sigma_c`` in one fused restriction pass."""
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    valid = rows < NC
    deg_limit = tl.load(R_BDEG + pid)
    inv_deg = tl.load(R_INVDEG + rows, valid, 0.0)

    sx = tl.zeros((BM,), tl.float32)
    sy = tl.zeros((BM,), tl.float32)
    sz = tl.zeros((BM,), tl.float32)
    for slot in range(deg_limit):
        src = tl.load(R_NBR + slot * C_PADDED + rows)
        real = (src != F_PADDED) & valid
        sx += tl.load(POS + src * 3 + 0, real, 0.0)
        sy += tl.load(POS + src * 3 + 1, real, 0.0)
        sz += tl.load(POS + src * 3 + 2, real, 0.0)
    mx = sx * inv_deg
    my = sy * inv_deg
    mz = sz * inv_deg
    tl.store(C_MEAN + rows * 3 + 0, mx, valid)
    tl.store(C_MEAN + rows * 3 + 1, my, valid)
    tl.store(C_MEAN + rows * 3 + 2, mz, valid)

    sq = tl.zeros((BM,), tl.float32)
    for slot in range(deg_limit):
        src = tl.load(R_NBR + slot * C_PADDED + rows)
        real = (src != F_PADDED) & valid
        dx = tl.load(POS + src * 3 + 0, real, 0.0) - mx
        dy = tl.load(POS + src * 3 + 1, real, 0.0) - my
        dz = tl.load(POS + src * 3 + 2, real, 0.0) - mz
        sq += tl.where(real, dx * dx + dy * dy + dz * dz, 0.0)
    sig = libdevice.sqrt(tl.maximum(sq * inv_deg, 0.0))
    tl.store(SIGMA_C + rows, sig, valid)


@triton.jit
def v2_live_lever_f_kernel(
    POS, C_MEAN, SIGMA_C, F2C, R_PHYS, R_HAT, LOG_SIG_V, N, ROWS: tl.constexpr,
):
    """Compute per-vertex live lever arms ``r_phys``, ``r_hat``, and ``log(clamp(sigma_c, 1e-3))``."""
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    valid = rows < N
    cid = tl.load(F2C + rows, valid, 0)
    px = tl.load(POS + rows * 3 + 0, valid, 0.0) - tl.load(C_MEAN + cid * 3 + 0, valid, 0.0)
    py = tl.load(POS + rows * 3 + 1, valid, 0.0) - tl.load(C_MEAN + cid * 3 + 1, valid, 0.0)
    pz = tl.load(POS + rows * 3 + 2, valid, 0.0) - tl.load(C_MEAN + cid * 3 + 2, valid, 0.0)
    sig = tl.load(SIGMA_C + cid, valid, 0.0)
    inv_sig = tl.where(sig > 1e-6, 1.0 / tl.maximum(sig, 1e-6), 0.0)
    tl.store(R_PHYS + rows * 3 + 0, px, valid)
    tl.store(R_PHYS + rows * 3 + 1, py, valid)
    tl.store(R_PHYS + rows * 3 + 2, pz, valid)
    tl.store(R_HAT + rows * 3 + 0, px * inv_sig, valid)
    tl.store(R_HAT + rows * 3 + 1, py * inv_sig, valid)
    tl.store(R_HAT + rows * 3 + 2, pz * inv_sig, valid)
    tl.store(LOG_SIG_V + rows, libdevice.log(tl.maximum(sig, 1e-3)), valid)


@triton.jit
def v2_corot_evec_kernel(
    HESS, HAS_EVEC_FLAG, EVEC_INIT_IN, EVEC_PREV_IN, EVEC_VALID_IN,
    EVEC_INIT_OUT, EVEC_PREV_OUT, EVEC_VALID_OUT, OUTER10, N,
    ROWS: tl.constexpr,
):
    """Per-vertex float64 3x3 top eigenvector + sign tracking + weighted outer product (zero cuSOLVER)."""
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    valid = rows < N
    has_evec = tl.load(HAS_EVEC_FLAG) != 0

    h00 = tl.load(HESS + rows * 6 + 0, valid, 0.0).to(tl.float64)
    h11 = tl.load(HESS + rows * 6 + 1, valid, 0.0).to(tl.float64)
    h22 = tl.load(HESS + rows * 6 + 2, valid, 0.0).to(tl.float64)
    h01 = tl.load(HESS + rows * 6 + 3, valid, 0.0).to(tl.float64)
    h02 = tl.load(HESS + rows * 6 + 4, valid, 0.0).to(tl.float64)
    h12 = tl.load(HESS + rows * 6 + 5, valid, 0.0).to(tl.float64)
    # Match torch.nan_to_num(nan=0, posinf=0, neginf=0)
    h00 = tl.where((h00 == h00) & (tl.abs(h00) < 1e38), h00, 0.0)
    h11 = tl.where((h11 == h11) & (tl.abs(h11) < 1e38), h11, 0.0)
    h22 = tl.where((h22 == h22) & (tl.abs(h22) < 1e38), h22, 0.0)
    h01 = tl.where((h01 == h01) & (tl.abs(h01) < 1e38), h01, 0.0)
    h02 = tl.where((h02 == h02) & (tl.abs(h02) < 1e38), h02, 0.0)
    h12 = tl.where((h12 == h12) & (tl.abs(h12) < 1e38), h12, 0.0)

    _, e1, e2, _, _, _, _, _, _, vx_d, vy_d, vz_d = _eigh3x3_f64(h00, h11, h22, h01, h02, h12)
    gap = (e2 - e1) / tl.maximum(tl.abs(e2), 1e-12)
    valid_cur = gap > 1e-4
    vx = vx_d.to(tl.float32)
    vy = vy_d.to(tl.float32)
    vz = vz_d.to(tl.float32)

    if not has_evec:
        tl.store(EVEC_INIT_OUT + rows * 3 + 0, vx, valid)
        tl.store(EVEC_INIT_OUT + rows * 3 + 1, vy, valid)
        tl.store(EVEC_INIT_OUT + rows * 3 + 2, vz, valid)
        tl.store(EVEC_PREV_OUT + rows * 3 + 0, vx, valid)
        tl.store(EVEC_PREV_OUT + rows * 3 + 1, vy, valid)
        tl.store(EVEC_PREV_OUT + rows * 3 + 2, vz, valid)
        tl.store(EVEC_VALID_OUT + rows, valid_cur.to(tl.uint8), valid)
    else:
        ix = tl.load(EVEC_INIT_IN + rows * 3 + 0, valid, 0.0)
        iy = tl.load(EVEC_INIT_IN + rows * 3 + 1, valid, 0.0)
        iz = tl.load(EVEC_INIT_IN + rows * 3 + 2, valid, 0.0)
        px = tl.load(EVEC_PREV_IN + rows * 3 + 0, valid, 0.0)
        py = tl.load(EVEC_PREV_IN + rows * 3 + 1, valid, 0.0)
        pz = tl.load(EVEC_PREV_IN + rows * 3 + 2, valid, 0.0)
        ev_valid = tl.load(EVEC_VALID_IN + rows, valid, 0) != 0

        dot = vx * px + vy * py + vz * pz
        sgn = tl.where(dot >= 0.0, 1.0, -1.0)
        vsx, vsy, vsz = vx * sgn, vy * sgn, vz * sgn
        nx = tl.where(valid_cur, vsx, px)
        ny = tl.where(valid_cur, vsy, py)
        nz = tl.where(valid_cur, vsz, pz)

        tl.store(EVEC_INIT_OUT + rows * 3 + 0, ix, valid)
        tl.store(EVEC_INIT_OUT + rows * 3 + 1, iy, valid)
        tl.store(EVEC_INIT_OUT + rows * 3 + 2, iz, valid)
        tl.store(EVEC_PREV_OUT + rows * 3 + 0, nx, valid)
        tl.store(EVEC_PREV_OUT + rows * 3 + 1, ny, valid)
        tl.store(EVEC_PREV_OUT + rows * 3 + 2, nz, valid)
        tl.store(EVEC_VALID_OUT + rows, ev_valid.to(tl.uint8), valid)

        w = tl.where(valid_cur & ev_valid, 1.0, 0.0)
        tl.store(OUTER10 + rows * 10 + 0, vsx * ix * w, valid)
        tl.store(OUTER10 + rows * 10 + 1, vsx * iy * w, valid)
        tl.store(OUTER10 + rows * 10 + 2, vsx * iz * w, valid)
        tl.store(OUTER10 + rows * 10 + 3, vsy * ix * w, valid)
        tl.store(OUTER10 + rows * 10 + 4, vsy * iy * w, valid)
        tl.store(OUTER10 + rows * 10 + 5, vsy * iz * w, valid)
        tl.store(OUTER10 + rows * 10 + 6, vsz * ix * w, valid)
        tl.store(OUTER10 + rows * 10 + 7, vsz * iy * w, valid)
        tl.store(OUTER10 + rows * 10 + 8, vsz * iz * w, valid)
        tl.store(OUTER10 + rows * 10 + 9, w, valid)


@triton.jit
def v2_corot_kabsch_kernel(
    OUTER10, HAS_EVEC_FLAG, R_NBR, R_BDEG, R_INVDEG, R_C, NC,
    C_PADDED, F_PADDED, BM: tl.constexpr,
):
    """Per-coarse-aggregate restriction + exact float64 3x3 Kabsch SO(3) rotation (zero cuSOLVER)."""
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    valid = rows < NC
    has_evec = tl.load(HAS_EVEC_FLAG) != 0

    if not has_evec:
        z = tl.zeros((BM,), tl.float32)
        o = z + 1.0
        tl.store(R_C + rows * 9 + 0, o, valid)
        tl.store(R_C + rows * 9 + 1, z, valid)
        tl.store(R_C + rows * 9 + 2, z, valid)
        tl.store(R_C + rows * 9 + 3, z, valid)
        tl.store(R_C + rows * 9 + 4, o, valid)
        tl.store(R_C + rows * 9 + 5, z, valid)
        tl.store(R_C + rows * 9 + 6, z, valid)
        tl.store(R_C + rows * 9 + 7, z, valid)
        tl.store(R_C + rows * 9 + 8, o, valid)
        return

    deg_limit = tl.load(R_BDEG + pid)
    inv_deg = tl.load(R_INVDEG + rows, valid, 0.0).to(tl.float64)
    m00 = tl.zeros((BM,), tl.float64)
    m01 = tl.zeros((BM,), tl.float64)
    m02 = tl.zeros((BM,), tl.float64)
    m10 = tl.zeros((BM,), tl.float64)
    m11 = tl.zeros((BM,), tl.float64)
    m12 = tl.zeros((BM,), tl.float64)
    m20 = tl.zeros((BM,), tl.float64)
    m21 = tl.zeros((BM,), tl.float64)
    m22 = tl.zeros((BM,), tl.float64)
    vcnt = tl.zeros((BM,), tl.float64)
    for slot in range(deg_limit):
        src = tl.load(R_NBR + slot * C_PADDED + rows)
        real = (src != F_PADDED) & valid
        m00 += tl.load(OUTER10 + src * 10 + 0, real, 0.0).to(tl.float64)
        m01 += tl.load(OUTER10 + src * 10 + 1, real, 0.0).to(tl.float64)
        m02 += tl.load(OUTER10 + src * 10 + 2, real, 0.0).to(tl.float64)
        m10 += tl.load(OUTER10 + src * 10 + 3, real, 0.0).to(tl.float64)
        m11 += tl.load(OUTER10 + src * 10 + 4, real, 0.0).to(tl.float64)
        m12 += tl.load(OUTER10 + src * 10 + 5, real, 0.0).to(tl.float64)
        m20 += tl.load(OUTER10 + src * 10 + 6, real, 0.0).to(tl.float64)
        m21 += tl.load(OUTER10 + src * 10 + 7, real, 0.0).to(tl.float64)
        m22 += tl.load(OUTER10 + src * 10 + 8, real, 0.0).to(tl.float64)
        vcnt += tl.load(OUTER10 + src * 10 + 9, real, 0.0).to(tl.float64)

    # Match restrict() mean scaling so s_vals[:, 1] matches coarsening.py's exact threshold (1e-5).
    m00 *= inv_deg
    m01 *= inv_deg
    m02 *= inv_deg
    m10 *= inv_deg
    m11 *= inv_deg
    m12 *= inv_deg
    m20 *= inv_deg
    m21 *= inv_deg
    m22 *= inv_deg

    # Symmetric C = M^T M in float64.
    c00 = m00 * m00 + m10 * m10 + m20 * m20
    c11 = m01 * m01 + m11 * m11 + m21 * m21
    c22 = m02 * m02 + m12 * m12 + m22 * m22
    c01 = m00 * m01 + m10 * m11 + m20 * m21
    c02 = m00 * m02 + m10 * m12 + m20 * m22
    c12 = m01 * m02 + m11 * m12 + m21 * m22

    # Ascending eigenvalues of C: lam0 <= lam1 <= lam2 -> s_vals = [sqrt(lam2), sqrt(lam1), sqrt(lam0)].
    _, lam1, _, v02, v12, v22, v01, v11, v21, v00, v10, v20 = _eigh3x3_f64(c00, c11, c22, c01, c02, c12)
    s1 = tl.sqrt(tl.maximum(lam1, 0.0))

    # Enforce det(V) = +1 where V = [v0, v1, v2] (descending singular value order).
    det_v = (
        v00 * (v11 * v22 - v21 * v12)
        - v01 * (v10 * v22 - v20 * v12)
        + v02 * (v10 * v21 - v20 * v11)
    )
    flip_v = tl.where(det_v < 0.0, -1.0, 1.0)
    v02 *= flip_v
    v12 *= flip_v
    v22 *= flip_v

    # B[:, 0] = M @ v0, B[:, 1] = M @ v1
    b00 = m00 * v00 + m01 * v10 + m02 * v20
    b10 = m10 * v00 + m11 * v10 + m12 * v20
    b20 = m20 * v00 + m21 * v10 + m22 * v20

    b01 = m00 * v01 + m01 * v11 + m02 * v21
    b11 = m10 * v01 + m11 * v11 + m12 * v21
    b21 = m20 * v01 + m21 * v11 + m22 * v21

    n0 = tl.sqrt(tl.maximum(b00 * b00 + b10 * b10 + b20 * b20, 1e-30))
    u00, u10, u20 = b00 / n0, b10 / n0, b20 / n0

    # Gram-Schmidt orthogonalize b1 against u0 for exact orthonormality even near degenerate s0 ~= s1.
    proj = u00 * b01 + u10 * b11 + u20 * b21
    b01 = b01 - proj * u00
    b11 = b11 - proj * u10
    b21 = b21 - proj * u20
    n1 = tl.sqrt(tl.maximum(b01 * b01 + b11 * b11 + b21 * b21, 1e-30))
    u01, u11, u21 = b01 / n1, b11 / n1, b21 / n1

    # u2 = u0 x u1 guarantees det(U) = +1 and det(U V^T) = +1 (exact Kabsch SO(3) projection).
    u02 = u10 * u21 - u20 * u11
    u12 = u20 * u01 - u00 * u21
    u22 = u00 * u11 - u10 * u01

    # R = U @ V^T
    r00 = u00 * v00 + u01 * v01 + u02 * v02
    r01 = u00 * v10 + u01 * v11 + u02 * v12
    r02 = u00 * v20 + u01 * v21 + u02 * v22
    r10 = u10 * v00 + u11 * v01 + u12 * v02
    r11 = u10 * v10 + u11 * v11 + u12 * v12
    r12 = u10 * v20 + u11 * v21 + u12 * v22
    r20 = u20 * v00 + u21 * v01 + u22 * v02
    r21 = u20 * v10 + u21 * v11 + u22 * v12
    r22 = u20 * v20 + u21 * v21 + u22 * v22

    good = (vcnt >= 1.5) & (s1.to(tl.float32) > 1e-5)
    tl.store(R_C + rows * 9 + 0, tl.where(good, r00, 1.0).to(tl.float32), valid)
    tl.store(R_C + rows * 9 + 1, tl.where(good, r01, 0.0).to(tl.float32), valid)
    tl.store(R_C + rows * 9 + 2, tl.where(good, r02, 0.0).to(tl.float32), valid)
    tl.store(R_C + rows * 9 + 3, tl.where(good, r10, 0.0).to(tl.float32), valid)
    tl.store(R_C + rows * 9 + 4, tl.where(good, r11, 1.0).to(tl.float32), valid)
    tl.store(R_C + rows * 9 + 5, tl.where(good, r12, 0.0).to(tl.float32), valid)
    tl.store(R_C + rows * 9 + 6, tl.where(good, r20, 0.0).to(tl.float32), valid)
    tl.store(R_C + rows * 9 + 7, tl.where(good, r21, 0.0).to(tl.float32), valid)
    tl.store(R_C + rows * 9 + 8, tl.where(good, r22, 1.0).to(tl.float32), valid)


@triton.jit
def v2_apply_corot_lever_kernel(
    POS, C_MEAN, SIGMA_C, R_C, F2C, R_PHYS, R_HAT, LOG_SIG_V, N, ROWS: tl.constexpr,
):
    """Apply per-aggregate SO(3) rotation ``R_c`` to rest lever arm ``r0`` -> ``(r_phys, r_hat, log_sig_v)``."""
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    valid = rows < N
    cid = tl.load(F2C + rows, valid, 0)
    r0x = tl.load(POS + rows * 3 + 0, valid, 0.0) - tl.load(C_MEAN + cid * 3 + 0, valid, 0.0)
    r0y = tl.load(POS + rows * 3 + 1, valid, 0.0) - tl.load(C_MEAN + cid * 3 + 1, valid, 0.0)
    r0z = tl.load(POS + rows * 3 + 2, valid, 0.0) - tl.load(C_MEAN + cid * 3 + 2, valid, 0.0)
    r00 = tl.load(R_C + cid * 9 + 0, valid, 1.0)
    r01 = tl.load(R_C + cid * 9 + 1, valid, 0.0)
    r02 = tl.load(R_C + cid * 9 + 2, valid, 0.0)
    r10 = tl.load(R_C + cid * 9 + 3, valid, 0.0)
    r11 = tl.load(R_C + cid * 9 + 4, valid, 1.0)
    r12 = tl.load(R_C + cid * 9 + 5, valid, 0.0)
    r20 = tl.load(R_C + cid * 9 + 6, valid, 0.0)
    r21 = tl.load(R_C + cid * 9 + 7, valid, 0.0)
    r22 = tl.load(R_C + cid * 9 + 8, valid, 1.0)

    px = r00 * r0x + r01 * r0y + r02 * r0z
    py = r10 * r0x + r11 * r0y + r12 * r0z
    pz = r20 * r0x + r21 * r0y + r22 * r0z
    sig = tl.load(SIGMA_C + cid, valid, 0.0)
    inv_sig = tl.where(sig > 1e-6, 1.0 / tl.maximum(sig, 1e-6), 0.0)
    tl.store(R_PHYS + rows * 3 + 0, px, valid)
    tl.store(R_PHYS + rows * 3 + 1, py, valid)
    tl.store(R_PHYS + rows * 3 + 2, pz, valid)
    tl.store(R_HAT + rows * 3 + 0, px * inv_sig, valid)
    tl.store(R_HAT + rows * 3 + 1, py * inv_sig, valid)
    tl.store(R_HAT + rows * 3 + 2, pz * inv_sig, valid)
    tl.store(LOG_SIG_V + rows, libdevice.log(tl.maximum(sig, 1e-3)), valid)


# ---------------------------------------------------------------------------
# 2. Fused Krylov-m Prepare / Combine / Trust-Backtrack / Momentum Kernels
# ---------------------------------------------------------------------------


@triton.jit
def v2_krylov_stats_kernel(
    G, LG, LU, PIN, HESS, POS, HPOS, S_M, Y_M, VALID, PTR,
    G64, S64, Y64, D_SQRT, D_INV_SQRT, KSTAT, N,
    M: tl.constexpr, ROWS: tl.constexpr, PARTS: tl.constexpr,
    HAS_HESS: tl.constexpr, HAS_POS: tl.constexpr,
):
    """Single-pass float64 Krylov statistics + recent-3-slot symmetry inner products (zero host syncs).

    ``KSTAT`` layout: ``(13, PARTS)`` float64:
        0: sn_d_sq, 1: yn_d_sq, 2: sy, 3: u_prev_max, 4: g_sq, 5: gp_sq, 6: pos_diff_max,
        7..9: a3[0..2] = S3 @ y_k, 10..12: b3[0..2] = Y3 @ s_prev
    """
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    valid = rows < N
    free = valid & (tl.load(PIN + rows, valid, 1) == 0)

    gx = tl.where(free, tl.load(G + rows * 3 + 0, valid, 0.0).to(tl.float64), 0.0)
    gy = tl.where(free, tl.load(G + rows * 3 + 1, valid, 0.0).to(tl.float64), 0.0)
    gz = tl.where(free, tl.load(G + rows * 3 + 2, valid, 0.0).to(tl.float64), 0.0)
    gpx = tl.where(free, tl.load(LG + rows * 3 + 0, valid, 0.0).to(tl.float64), 0.0)
    gpy = tl.where(free, tl.load(LG + rows * 3 + 1, valid, 0.0).to(tl.float64), 0.0)
    gpz = tl.where(free, tl.load(LG + rows * 3 + 2, valid, 0.0).to(tl.float64), 0.0)
    sx = tl.where(free, tl.load(LU + rows * 3 + 0, valid, 0.0).to(tl.float64), 0.0)
    sy = tl.where(free, tl.load(LU + rows * 3 + 1, valid, 0.0).to(tl.float64), 0.0)
    sz = tl.where(free, tl.load(LU + rows * 3 + 2, valid, 0.0).to(tl.float64), 0.0)

    yx, yy, yz = gx - gpx, gy - gpy, gz - gpz
    tl.store(G64 + rows * 3 + 0, gx, valid)
    tl.store(G64 + rows * 3 + 1, gy, valid)
    tl.store(G64 + rows * 3 + 2, gz, valid)
    tl.store(S64 + rows * 3 + 0, sx, valid)
    tl.store(S64 + rows * 3 + 1, sy, valid)
    tl.store(S64 + rows * 3 + 2, sz, valid)
    tl.store(Y64 + rows * 3 + 0, yx, valid)
    tl.store(Y64 + rows * 3 + 1, yy, valid)
    tl.store(Y64 + rows * 3 + 2, yz, valid)

    if HAS_HESS:
        h0 = tl.abs(tl.load(HESS + rows * 6 + 0, valid, 0.0).to(tl.float64))
        h1 = tl.abs(tl.load(HESS + rows * 6 + 1, valid, 0.0).to(tl.float64))
        h2 = tl.abs(tl.load(HESS + rows * 6 + 2, valid, 0.0).to(tl.float64))
        d_i = tl.maximum((h0 + h1 + h2) / 3.0, 1e-6)
        ds = tl.sqrt(d_i)
        ids = 1.0 / ds
    else:
        ds = tl.full((ROWS,), 1.0, tl.float64)
        ids = tl.full((ROWS,), 1.0, tl.float64)
    tl.store(D_SQRT + rows, ds, valid)
    tl.store(D_INV_SQRT + rows, ids, valid)

    sn_sq = (ds * ds) * (sx * sx + sy * sy + sz * sz)
    yn_sq = (ids * ids) * (yx * yx + yy * yy + yz * yz)
    s_dot_y = sx * yx + sy * yy + sz * yz
    u_max = tl.maximum(tl.maximum(tl.abs(sx), tl.abs(sy)), tl.abs(sz))
    g_sq = gx * gx + gy * gy + gz * gz
    gp_sq = gpx * gpx + gpy * gpy + gpz * gpz

    tl.store(KSTAT + 0 * PARTS + pid, tl.sum(sn_sq, 0))
    tl.store(KSTAT + 1 * PARTS + pid, tl.sum(yn_sq, 0))
    tl.store(KSTAT + 2 * PARTS + pid, tl.sum(s_dot_y, 0))
    tl.store(KSTAT + 3 * PARTS + pid, tl.max(u_max, 0))
    tl.store(KSTAT + 4 * PARTS + pid, tl.sum(g_sq, 0))
    tl.store(KSTAT + 5 * PARTS + pid, tl.sum(gp_sq, 0))

    if HAS_POS:
        dx = tl.load(POS + rows * 3 + 0, valid, 0.0).to(tl.float64) - (
            tl.load(HPOS + rows * 3 + 0, valid, 0.0).to(tl.float64) + sx
        )
        dy = tl.load(POS + rows * 3 + 1, valid, 0.0).to(tl.float64) - (
            tl.load(HPOS + rows * 3 + 1, valid, 0.0).to(tl.float64) + sy
        )
        dz = tl.load(POS + rows * 3 + 2, valid, 0.0).to(tl.float64) - (
            tl.load(HPOS + rows * 3 + 2, valid, 0.0).to(tl.float64) + sz
        )
        pm = tl.where(valid, tl.maximum(tl.maximum(tl.abs(dx), tl.abs(dy)), tl.abs(dz)), 0.0)
        tl.store(KSTAT + 6 * PARTS + pid, tl.max(pm, 0))
    else:
        tl.store(KSTAT + 6 * PARTS + pid, 0.0)
        ptr_v = tl.load(PTR)
        stride_m = N * 3
        for k in tl.static_range(0, 3):
            idx = (ptr_v - (k + 1) + 4 * M) % M
            v_ok = (tl.load(VALID + idx) != 0).to(tl.float64)
            base = idx * stride_m + rows * 3
            s0 = tl.load(S_M + base + 0, valid, 0.0) * v_ok
            s1 = tl.load(S_M + base + 1, valid, 0.0) * v_ok
            s2 = tl.load(S_M + base + 2, valid, 0.0) * v_ok
            y0 = tl.load(Y_M + base + 0, valid, 0.0) * v_ok
            y1 = tl.load(Y_M + base + 1, valid, 0.0) * v_ok
            y2 = tl.load(Y_M + base + 2, valid, 0.0) * v_ok
            tl.store(KSTAT + (7 + k) * PARTS + pid, tl.sum(s0 * yx + s1 * yy + s2 * yz, 0))
            tl.store(KSTAT + (10 + k) * PARTS + pid, tl.sum(y0 * sx + y1 * sy + y2 * sz, 0))
    tl.store(KSTAT + 13 * PARTS + pid, tl.sum(gpx * sx + gpy * sy + gpz * sz, 0))
    tl.store(KSTAT + 14 * PARTS + pid, tl.sum(gx * sx + gy * sy + gz * sz, 0))


@triton.jit
def v2_krylov_decide_kernel(
    KSTAT, VALID, PTR, KSCALAR, G_RAW, SG_RAW, CONTACT_CD, CONTACT_CD_PREV, NPARTS,
    M: tl.constexpr, M_PAD: tl.constexpr, PARTS: tl.constexpr, HAS_POS: tl.constexpr,
    HAS_SA_AMG: tl.constexpr = False,
    HAS_CONTACT_CD: tl.constexpr = False,
):
    """Single-block reduction of Krylov frame-boundary / push decisions + ring metadata & Gram/SG zeroing.

    ``KSCALAR`` float64[8]:
        0: is_frame_boundary (0/1), 1: is_new_frame (0/1), 2: push_ok (0/1),
        3: inv_h, 4: old_ptr, 5: g_sq, 6: valid_sum_after, 7: has_valid_after
    """
    p = tl.arange(0, PARTS)
    pm = p < NPARTS
    sn_d = tl.sqrt(tl.maximum(tl.sum(tl.load(KSTAT + 0 * PARTS + p, pm, 0.0), 0), 0.0))
    yn_d = tl.sqrt(tl.maximum(tl.sum(tl.load(KSTAT + 1 * PARTS + p, pm, 0.0), 0), 0.0))
    sy = tl.sum(tl.load(KSTAT + 2 * PARTS + p, pm, 0.0), 0)
    u_prev_max = tl.max(tl.load(KSTAT + 3 * PARTS + p, pm, 0.0), 0)
    g_sq = tl.sum(tl.load(KSTAT + 4 * PARTS + p, pm, 0.0), 0)
    gp_sq = tl.sum(tl.load(KSTAT + 5 * PARTS + p, pm, 0.0), 0)

    slots = tl.arange(0, M_PAD)
    sm = slots < M
    v_u8 = tl.load(VALID + slots, sm, 0)
    v_b = (v_u8 != 0) & sm
    v_sum = tl.sum(v_b.to(tl.int32), 0)
    has_prev = v_sum > 0

    if HAS_POS:
        pos_diff_max = tl.max(tl.load(KSTAT + 6 * PARTS + p, pm, 0.0), 0)
        is_fb = (pos_diff_max > 1e-4) | (u_prev_max < 1e-14)
        is_nf = is_fb
    else:
        a0 = tl.sum(tl.load(KSTAT + 7 * PARTS + p, pm, 0.0), 0)
        a1 = tl.sum(tl.load(KSTAT + 8 * PARTS + p, pm, 0.0), 0)
        a2 = tl.sum(tl.load(KSTAT + 9 * PARTS + p, pm, 0.0), 0)
        b0 = tl.sum(tl.load(KSTAT + 10 * PARTS + p, pm, 0.0), 0)
        b1 = tl.sum(tl.load(KSTAT + 11 * PARTS + p, pm, 0.0), 0)
        b2 = tl.sum(tl.load(KSTAT + 12 * PARTS + p, pm, 0.0), 0)
        d0, d1, d2 = a0 - b0, a1 - b1, a2 - b2
        diff_n = tl.sqrt(d0 * d0 + d1 * d1 + d2 * d2)
        a_n = tl.sqrt(a0 * a0 + a1 * a1 + a2 * a2)
        b_n = tl.sqrt(b0 * b0 + b1 * b1 + b2 * b2)
        scale_h = tl.sqrt(sn_d * yn_d)
        s3_err = diff_n / tl.maximum(a_n + b_n + 0.5 * scale_h, 1e-18)
        ratio = yn_d / tl.maximum(sn_d, 1e-18)
        cos = sy / tl.maximum(sn_d * yn_d, 1e-18)
        g_jump = (sn_d > 1e-12) & (g_sq > 16.0 * tl.maximum(gp_sq, 1e-24))
        ratio_reset = (sn_d > 1e-12) & (ratio > 2.2)
        orth_reset = has_prev & (cos < 0.015) & ((s3_err > 0.65) | g_jump)
        sym_reset = (v_sum >= 2) & (s3_err > 0.80)
        if HAS_SA_AMG:
            gp_s_fb = tl.sum(tl.load(KSTAT + 13 * PARTS + p, pm, 0.0), 0)
            gc_s_fb = tl.sum(tl.load(KSTAT + 14 * PARTS + p, pm, 0.0), 0)
            same_frame_overshoot = (
                (gp_s_fb < 0.0)
                & (gc_s_fb > 0.0)
                & (0.5 * (gp_s_fb + gc_s_fb) > 0.0)
                & (g_sq < 64.0 * tl.maximum(gp_sq, 1e-24))
                & (ratio < 8.0)
            )
            is_fb = (u_prev_max < 1e-14) | ((ratio_reset | orth_reset | sym_reset) & (~same_frame_overshoot))
            is_nf = is_fb | g_jump
        else:
            is_fb = (u_prev_max < 1e-14) | ratio_reset | orth_reset | sym_reset
            is_nf = is_fb | g_jump

    ptr_v = tl.load(PTR)
    zero_i64 = tl.zeros((), tl.int64)
    ptr_after_reset = tl.where(is_nf, zero_i64, ptr_v)
    v_after_reset = tl.where(is_nf, False, v_b)

    push_ok = (~is_nf) & (sn_d > 1e-12) & (yn_d > 1e-12) & (sy > 1e-4 * sn_d * yn_d) & (sy > 1e-20)
    inv_h = tl.where(push_ok, 1.0 / tl.sqrt(tl.maximum(sy, 1e-24)), 0.0)
    write_mask = push_ok & (slots.to(tl.int64) == ptr_after_reset)
    v_new = (v_after_reset | write_mask) & sm
    ptr_new = tl.where(push_ok, (ptr_after_reset + 1) % M, ptr_after_reset)

    tl.store(VALID + slots, v_new.to(tl.uint8), sm)
    tl.store(PTR, ptr_new)
    v_sum_after = tl.sum(v_new.to(tl.int32), 0)

    # Zero SG_RAW unconditionally and zero affected G_RAW entries for incremental atomic Gram update.
    z1 = tl.zeros((M_PAD,), tl.float64)
    tl.store(SG_RAW + slots, z1, sm)
    if is_nf:
        m2 = sm[:, None] & sm[None, :]
        tl.store(G_RAW + slots[:, None] * M + slots[None, :], tl.zeros((M_PAD, M_PAD), tl.float64), m2)
    elif push_ok:
        tl.store(G_RAW + ptr_after_reset * M + slots, z1, sm)
        tl.store(G_RAW + slots * M + ptr_after_reset, z1, sm)

    tl.store(KSCALAR + 0, is_fb.to(tl.float64))
    tl.store(KSCALAR + 1, is_nf.to(tl.float64))
    tl.store(KSCALAR + 2, push_ok.to(tl.float64))
    tl.store(KSCALAR + 3, inv_h)
    tl.store(KSCALAR + 4, ptr_after_reset.to(tl.float64))
    tl.store(KSCALAR + 5, g_sq)
    tl.store(KSCALAR + 6, v_sum_after.to(tl.float64))
    tl.store(KSCALAR + 7, (v_sum_after > 0).to(tl.float64))
    if HAS_CONTACT_CD:
        is_cold = (~has_prev) & (u_prev_max < 1e-14)
        cd_cur = tl.load(CONTACT_CD)
        cd_eff = tl.where(is_cold, zero_i64, cd_cur)
        tl.store(CONTACT_CD, cd_eff)
        tl.store(CONTACT_CD_PREV, cd_eff)


@triton.jit
def v2_krylov_ring_gram_sg_kernel(
    S64, Y64, G64, S_M, Y_M, VALID, KSCALAR, G_RAW, SG_RAW,
    N3, M: tl.constexpr, ROWS: tl.constexpr,
):
    """Fused single-slot ring push + incremental Gram row/col update + ``SG_RAW = S_M @ g`` (zero cuBLAS!).

    Never zeroes 100+ MB of ``S_M``/``Y_M`` on frame reset (all readers mask by ``VALID``), and skips
    every invalid slot so early iterations read only the active secant vectors.
    """
    push_ok = tl.load(KSCALAR + 2) > 0.5
    has_valid = tl.load(KSCALAR + 7) > 0.5
    if (not push_ok) and (not has_valid):
        return

    pid = tl.program_id(0)
    idx = pid * ROWS + tl.arange(0, ROWS)
    valid = idx < N3
    gv = tl.load(G64 + idx, valid, 0.0)

    if push_ok:
        inv_h = tl.load(KSCALAR + 3)
        slot = tl.load(KSCALAR + 4).to(tl.int64)
        sv = tl.load(S64 + idx, valid, 0.0) * inv_h
        yv = tl.load(Y64 + idx, valid, 0.0) * inv_h
        tl.store(S_M + slot * N3 + idx, sv, valid)
        tl.store(Y_M + slot * N3 + idx, yv, valid)
        for j in range(M):
            if tl.load(VALID + j) != 0:
                if j == slot:
                    tl.atomic_add(G_RAW + slot * M + slot, tl.sum(sv * yv, 0))
                    tl.atomic_add(SG_RAW + slot, tl.sum(sv * gv, 0))
                else:
                    sj = tl.load(S_M + j * N3 + idx, valid, 0.0)
                    yj = tl.load(Y_M + j * N3 + idx, valid, 0.0)
                    tl.atomic_add(G_RAW + slot * M + j, tl.sum(sv * yj, 0))
                    tl.atomic_add(G_RAW + j * M + slot, tl.sum(sj * yv, 0))
                    tl.atomic_add(SG_RAW + j, tl.sum(sj * gv, 0))
    else:
        for j in range(M):
            if tl.load(VALID + j) != 0:
                sj = tl.load(S_M + j * N3 + idx, valid, 0.0)
                tl.atomic_add(SG_RAW + j, tl.sum(sj * gv, 0))


@triton.jit
def v2_krylov_gram_full_kernel(
    S_M, Y_M, VALID, G_RAW, N3, M: tl.constexpr, ROWS: tl.constexpr,
):
    """Graph-safe full Gram rebuild ``G_RAW[i, j] = S_M[i] . Y_M[j]`` for externally supplied Krylov state."""
    pid = tl.program_id(0)
    idx = pid * ROWS + tl.arange(0, ROWS)
    valid = idx < N3
    for i in range(M):
        if tl.load(VALID + i) != 0:
            si = tl.load(S_M + i * N3 + idx, valid, 0.0)
            for j in range(M):
                if tl.load(VALID + j) != 0:
                    yj = tl.load(Y_M + j * N3 + idx, valid, 0.0)
                    tl.atomic_add(G_RAW + i * M + j, tl.sum(si * yj, 0))


@triton.jit
def v2_krylov_gram_sg_kernel(
    S_M, Y_M, G64, G_RAW, SG_RAW, N3, M: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Workspace-free deterministic float64 ``G_RAW = S @ Y^T`` and ``SG_RAW = S @ g`` in one launch.

    Grid: ``(M, M + 1)``. Column ``j < M`` computes ``G_RAW[i, j]``; column ``j == M`` computes ``SG_RAW[i]``.
    Eliminates cuBLAS per-stream workspace allocations inside captured CUDA graphs.
    """
    i = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1).to(tl.int64)
    s_base = S_M + i * N3
    acc = tl.zeros((BLOCK_K,), tl.float64)
    offs = tl.arange(0, BLOCK_K)
    if j == M:
        for k0 in range(0, N3, BLOCK_K):
            k = k0 + offs
            m = k < N3
            acc += tl.load(s_base + k, m, 0.0) * tl.load(G64 + k, m, 0.0)
        tl.store(SG_RAW + i, tl.sum(acc, 0))
    else:
        y_base = Y_M + j * N3
        for k0 in range(0, N3, BLOCK_K):
            k = k0 + offs
            m = k < N3
            acc += tl.load(s_base + k, m, 0.0) * tl.load(y_base + k, m, 0.0)
        tl.store(G_RAW + i * M + j, tl.sum(acc, 0))


@triton.jit
def v2_krylov_mv_kernel(
    A_M, X, OUT, N3, M: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Workspace-free deterministic float64 ``OUT[i] = sum_k A_M[i, k] * X[k]``. Grid: ``(M,)``."""
    i = tl.program_id(0).to(tl.int64)
    a_base = A_M + i * N3
    acc = tl.zeros((BLOCK_K,), tl.float64)
    offs = tl.arange(0, BLOCK_K)
    for k0 in range(0, N3, BLOCK_K):
        k = k0 + offs
        m = k < N3
        acc += tl.load(a_base + k, m, 0.0) * tl.load(X + k, m, 0.0)
    tl.store(OUT + i, tl.sum(acc, 0))


@triton.jit
def v2_krylov_mtv_kernel(
    S_M, Y_M, C, U_OUT, Y_OUT, N3,
    M: tl.constexpr, ROWS: tl.constexpr, HAS_Y: tl.constexpr,
):
    """Workspace-free deterministic float64 ``U_OUT = S^T @ C`` (and optionally ``Y_OUT = Y^T @ C``)."""
    pid = tl.program_id(0).to(tl.int64)
    idx = pid * ROWS + tl.arange(0, ROWS)
    valid = idx < N3
    acc_u = tl.zeros((ROWS,), tl.float64)
    if HAS_Y:
        acc_y = tl.zeros((ROWS,), tl.float64)
    for slot in tl.static_range(0, M):
        c_val = tl.load(C + slot)
        acc_u += c_val * tl.load(S_M + slot * N3 + idx, valid, 0.0)
        if HAS_Y:
            acc_y += c_val * tl.load(Y_M + slot * N3 + idx, valid, 0.0)
    tl.store(U_OUT + idx, acc_u, valid)
    if HAS_Y:
        tl.store(Y_OUT + idx, acc_y, valid)


@triton.jit
def v2_krylov_trim_hsub_kernel(
    G_RAW, VALID, PTR, H_SUB, KMETA,
    M: tl.constexpr, M_PAD: tl.constexpr, WIN_W: tl.constexpr,
):
    """Apply valid mask, stale-secant window trim directly on G_RAW (zero second DGEMM!), and symmetrize H_SUB.

    ``KMETA`` float64[4]: ``[g_sy_asym, has_valid, sub_clean, sub_bad]`` (first two set here; last two after eigh).
    """
    offs_i = tl.arange(0, M_PAD)
    offs_j = tl.arange(0, M_PAD)
    mi = offs_i < M
    mj = offs_j < M
    m2 = mi[:, None] & mj[None, :]

    v_b = (tl.load(VALID + offs_i, mi, 0) != 0) & mi
    v_f = v_b.to(tl.float64)
    g_raw = tl.load(G_RAW + offs_i[:, None] * M + offs_j[None, :], m2, 0.0)
    g_raw_t = tl.load(G_RAW + offs_j[None, :] * M + offs_i[:, None], m2, 0.0)

    mask2 = v_f[:, None] * v_f[None, :]
    g_sy = g_raw * mask2
    g_sy_t = g_raw_t * mask2
    asym_sq = tl.sum((g_sy - g_sy_t) * (g_sy - g_sy_t))
    norm_sq = tl.sum(g_sy * g_sy)
    g_sy_asym = tl.sqrt(asym_sq) / tl.maximum(tl.sqrt(norm_sq), 1e-18)

    if WIN_W < M:
        ptr_v = tl.load(PTR)
        v_sum = tl.sum(v_b.to(tl.int32), 0)
        age = (ptr_v - offs_i.to(tl.int64) - 1 + 2 * M) % M + 1
        win_valid = v_b & (age <= WIN_W)
        do_trim = (g_sy_asym > 0.65) & (v_sum > WIN_W)
        v_b = tl.where(do_trim, win_valid, v_b) & mi
        tl.store(VALID + offs_i, v_b.to(tl.uint8), mi)
        v_f = v_b.to(tl.float64)
        mask2 = v_f[:, None] * v_f[None, :]
        g_sy = g_raw * mask2
        g_sy_t = g_raw_t * mask2
        asym_sq = tl.sum((g_sy - g_sy_t) * (g_sy - g_sy_t))
        norm_sq = tl.sum(g_sy * g_sy)
        g_sy_asym = tl.sqrt(asym_sq) / tl.maximum(tl.sqrt(norm_sq), 1e-18)

    h_sub = 0.5 * (g_sy + g_sy_t)
    tl.store(H_SUB + offs_i[:, None] * M + offs_j[None, :], h_sub, m2)
    has_valid = (tl.sum(v_b.to(tl.int32), 0) > 0).to(tl.float64)
    tl.store(KMETA + 0, g_sy_asym)
    tl.store(KMETA + 1, has_valid)


@triton.jit
def v2_krylov_hinv_cnewt_kernel(
    EVALS, EVECS, SG_RAW, VALID, KMETA, H_INV, C_NEWT, YZ_RAW,
    M: tl.constexpr, M_PAD: tl.constexpr,
):
    """Single-block Weyl-guarded spectral inversion ``H_inv``, ``c_newt = H_inv @ (S_v @ g)``, and zero ``YZ_RAW``."""
    offs = tl.arange(0, M_PAD)
    mi = offs < M
    m2 = mi[:, None] & mi[None, :]

    ev = tl.load(EVALS + offs, mi, 0.0)
    ev_max = tl.maximum(tl.max(tl.where(mi, ev, -1e300), 0), 1e-12)
    ev_min = tl.min(tl.where(mi, ev, 1e300), 0)
    ev_neg = tl.maximum(-ev_min, 0.0)
    ev_floor = tl.maximum(tl.maximum(1e-3 * ev_max, 1e-12), ev_neg)
    inv_ev = tl.where(mi & (ev > ev_floor), 1.0 / tl.maximum(ev, ev_floor), 0.0)

    evec = tl.load(EVECS + offs[:, None] * M + offs[None, :], m2, 0.0)
    # H_inv = (V * inv_ev[None, :]) @ V^T in float64.
    scaled_v = evec * inv_ev[None, :]
    h_inv = tl.dot(scaled_v, tl.trans(evec), input_precision="ieee")
    tl.store(H_INV + offs[:, None] * M + offs[None, :], h_inv, m2)

    v_f = (tl.load(VALID + offs, mi, 0) != 0).to(tl.float64)
    sg = tl.load(SG_RAW + offs, mi, 0.0) * v_f
    c_newt = tl.sum(h_inv * sg[None, :], 1) * v_f
    tl.store(C_NEWT + offs, c_newt, mi)
    tl.store(YZ_RAW + offs, tl.zeros((M_PAD,), tl.float64), mi)

    g_sy_asym = tl.load(KMETA + 0)
    sub_clean = (g_sy_asym <= 0.35) & (ev_neg <= 0.05 * ev_max)
    sub_bad = g_sy_asym > 0.65
    use_galerkin = (tl.sum(v_f, 0) >= 0.5) & (g_sy_asym < 0.25) & (ev_neg <= 0.05 * ev_max)
    tl.store(KMETA + 2, sub_clean.to(tl.float64))
    tl.store(KMETA + 3, sub_bad.to(tl.float64))
    tl.store(KMETA + 4, use_galerkin.to(tl.float64))


@triton.jit
def v2_krylov_mv_step_reduce_kernel(
    S_M, Y_M, C_NEWT, VALID, KMETA, G64, D_INV_SQRT, PIN,
    U_SUB_RAW, Y_STEP, KSTEP_STAT, N, N3,
    M: tl.constexpr, ROWS: tl.constexpr, PARTS: tl.constexpr,
):
    """Fused ``u_sub_raw = S_M^T @ c_newt``, ``y_step = Y_M^T @ c_newt``, and ``alpha_mr``/``u_sub_max`` reductions.

    Skips every invalid or zero-coefficient slot (zero cuBLAS, ~4-8x less HBM traffic on early K iters!).
    """
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    valid = rows < N
    free = valid & (tl.load(PIN + rows, valid, 1) == 0)
    ids = tl.load(D_INV_SQRT + rows, valid, 0.0)
    ids2 = ids * ids

    ux = tl.zeros((ROWS,), tl.float64)
    uy = tl.zeros((ROWS,), tl.float64)
    uz = tl.zeros((ROWS,), tl.float64)
    wx = tl.zeros((ROWS,), tl.float64)
    wy = tl.zeros((ROWS,), tl.float64)
    wz = tl.zeros((ROWS,), tl.float64)

    if tl.load(KMETA + 1) > 0.5:
        for j in range(M):
            if tl.load(VALID + j) != 0:
                cj = tl.load(C_NEWT + j)
                if cj != 0.0:
                    base = j * N3 + rows * 3
                    ux += cj * tl.load(S_M + base + 0, valid, 0.0)
                    uy += cj * tl.load(S_M + base + 1, valid, 0.0)
                    uz += cj * tl.load(S_M + base + 2, valid, 0.0)
                    wx += cj * tl.load(Y_M + base + 0, valid, 0.0)
                    wy += cj * tl.load(Y_M + base + 1, valid, 0.0)
                    wz += cj * tl.load(Y_M + base + 2, valid, 0.0)

    tl.store(U_SUB_RAW + rows * 3 + 0, ux, valid)
    tl.store(U_SUB_RAW + rows * 3 + 1, uy, valid)
    tl.store(U_SUB_RAW + rows * 3 + 2, uz, valid)
    tl.store(Y_STEP + rows * 3 + 0, wx, valid)
    tl.store(Y_STEP + rows * 3 + 1, wy, valid)
    tl.store(Y_STEP + rows * 3 + 2, wz, valid)

    gx = tl.load(G64 + rows * 3 + 0, valid, 0.0)
    gy = tl.load(G64 + rows * 3 + 1, valid, 0.0)
    gz = tl.load(G64 + rows * 3 + 2, valid, 0.0)
    wfx = tl.where(free, wx, 0.0)
    wfy = tl.where(free, wy, 0.0)
    wfz = tl.where(free, wz, 0.0)

    gw_d = ids2 * (gx * wfx + gy * wfy + gz * wfz)
    ww_d = ids2 * (wfx * wfx + wfy * wfy + wfz * wfz)
    um = tl.where(valid, tl.maximum(tl.maximum(tl.abs(ux), tl.abs(uy)), tl.abs(uz)), 0.0)
    gsq_d = ids2 * (gx * gx + gy * gy + gz * gz)

    tl.store(KSTEP_STAT + 0 * PARTS + pid, tl.sum(gw_d, 0))
    tl.store(KSTEP_STAT + 1 * PARTS + pid, tl.sum(ww_d, 0))
    tl.store(KSTEP_STAT + 2 * PARTS + pid, tl.max(um, 0))
    tl.store(KSTEP_STAT + 3 * PARTS + pid, tl.sum(gsq_d, 0))


@triton.jit
def v2_krylov_step_scale_kernel(
    G64, U_SUB_RAW, Y_STEP, D_INV_SQRT, PIN, KSTEP_STAT, KMETA,
    U_SUB, G_REM, G_EXACT_REM, G_REM_ZEROED_F32, GREM_SQ_PARTS, N, NPARTS,
    ROWS: tl.constexpr, PARTS: tl.constexpr,
):
    """Apply Galerkin/min-res scaling to ``u_sub`` and compute ``g_rem`` + ``g_rem_sq_d``."""
    p = tl.arange(0, PARTS)
    pm = p < NPARTS
    gw_d = tl.sum(tl.load(KSTEP_STAT + 0 * PARTS + p, pm, 0.0), 0)
    ww_d = tl.sum(tl.load(KSTEP_STAT + 1 * PARTS + p, pm, 0.0), 0)
    u_sub_max = tl.max(tl.load(KSTEP_STAT + 2 * PARTS + p, pm, 0.0), 0)

    alpha_mr = tl.where(ww_d > 1e-24, tl.minimum(tl.maximum(gw_d / tl.maximum(ww_d, 1e-24), 0.0), 1.0), 1.0)
    scale_cap = tl.where(u_sub_max > 0.04, 0.04 / tl.maximum(u_sub_max, 1e-18), 1.0)
    sub_clean = tl.load(KMETA + 2) > 0.5
    sub_bad = tl.load(KMETA + 3) > 0.5
    has_valid = tl.load(KMETA + 1) > 0.5
    scale_mr = tl.minimum(scale_cap, alpha_mr)
    scale_u = tl.where(sub_bad, 0.0, tl.where(sub_clean, scale_cap, scale_mr))
    scale_grem = tl.where(sub_bad, 0.0, scale_mr)

    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    valid = rows < N
    free = valid & (tl.load(PIN + rows, valid, 1) == 0)
    ids = tl.load(D_INV_SQRT + rows, valid, 0.0)

    gx = tl.load(G64 + rows * 3 + 0, valid, 0.0)
    gy = tl.load(G64 + rows * 3 + 1, valid, 0.0)
    gz = tl.load(G64 + rows * 3 + 2, valid, 0.0)
    ux = -tl.load(U_SUB_RAW + rows * 3 + 0, valid, 0.0) * scale_u
    uy = -tl.load(U_SUB_RAW + rows * 3 + 1, valid, 0.0) * scale_u
    uz = -tl.load(U_SUB_RAW + rows * 3 + 2, valid, 0.0) * scale_u
    wx = tl.where(free, tl.load(Y_STEP + rows * 3 + 0, valid, 0.0), 0.0)
    wy = tl.where(free, tl.load(Y_STEP + rows * 3 + 1, valid, 0.0), 0.0)
    wz = tl.where(free, tl.load(Y_STEP + rows * 3 + 2, valid, 0.0), 0.0)

    rx = tl.where(free, gx - scale_grem * wx, 0.0)
    ry = tl.where(free, gy - scale_grem * wy, 0.0)
    rz = tl.where(free, gz - scale_grem * wz, 0.0)
    ex = tl.where(free, gx - scale_u * wx, 0.0)
    ey = tl.where(free, gy - scale_u * wy, 0.0)
    ez = tl.where(free, gz - scale_u * wz, 0.0)

    tl.store(U_SUB + rows * 3 + 0, ux, valid)
    tl.store(U_SUB + rows * 3 + 1, uy, valid)
    tl.store(U_SUB + rows * 3 + 2, uz, valid)
    tl.store(G_REM + rows * 3 + 0, rx, valid)
    tl.store(G_REM + rows * 3 + 1, ry, valid)
    tl.store(G_REM + rows * 3 + 2, rz, valid)
    tl.store(G_EXACT_REM + rows * 3 + 0, ex, valid)
    tl.store(G_EXACT_REM + rows * 3 + 1, ey, valid)
    tl.store(G_EXACT_REM + rows * 3 + 2, ez, valid)

    hv_f = has_valid.to(tl.float64)
    tl.store(G_REM_ZEROED_F32 + rows * 3 + 0, (rx * hv_f).to(tl.float32), valid)
    tl.store(G_REM_ZEROED_F32 + rows * 3 + 1, (ry * hv_f).to(tl.float32), valid)
    tl.store(G_REM_ZEROED_F32 + rows * 3 + 2, (rz * hv_f).to(tl.float32), valid)

    rsq_d = (ids * ids) * (rx * rx + ry * ry + rz * rz)
    tl.store(GREM_SQ_PARTS + pid, tl.sum(rsq_d, 0))


@triton.jit
def v2_krylov_prep_z_yz_kernel(
    U_NET, PIN, Y_M, VALID, KMETA, Z64, YZ_RAW, N, N3,
    M: tl.constexpr, ROWS: tl.constexpr,
):
    """Mask neural proposal ``u_net`` by ``pinned``, cast to float64, and accumulate ``YZ_RAW = Y_M @ z64``."""
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    valid = rows < N
    free = valid & (tl.load(PIN + rows, valid, 1) == 0)
    zx = tl.where(free, tl.load(U_NET + rows * 3 + 0, valid, 0.0).to(tl.float64), 0.0)
    zy = tl.where(free, tl.load(U_NET + rows * 3 + 1, valid, 0.0).to(tl.float64), 0.0)
    zz = tl.where(free, tl.load(U_NET + rows * 3 + 2, valid, 0.0).to(tl.float64), 0.0)
    tl.store(Z64 + rows * 3 + 0, zx, valid)
    tl.store(Z64 + rows * 3 + 1, zy, valid)
    tl.store(Z64 + rows * 3 + 2, zz, valid)

    if tl.load(KMETA + 1) > 0.5:
        for j in range(M):
            if tl.load(VALID + j) != 0:
                base = j * N3 + rows * 3
                dot = (
                    zx * tl.load(Y_M + base + 0, free, 0.0)
                    + zy * tl.load(Y_M + base + 1, free, 0.0)
                    + zz * tl.load(Y_M + base + 2, free, 0.0)
                )
                tl.atomic_add(YZ_RAW + j, tl.sum(dot, 0))


@triton.jit
def v2_krylov_cz_kernel(H_INV, YZ_RAW, VALID, C_Z, M: tl.constexpr, M_PAD: tl.constexpr):
    """Single-block ``c_z = (H_inv @ (yz_raw * v_mask)) * v_mask``."""
    offs = tl.arange(0, M_PAD)
    mi = offs < M
    m2 = mi[:, None] & mi[None, :]
    v_f = (tl.load(VALID + offs, mi, 0) != 0).to(tl.float64)
    yz = tl.load(YZ_RAW + offs, mi, 0.0) * v_f
    h_inv = tl.load(H_INV + offs[:, None] * M + offs[None, :], m2, 0.0)
    cz = tl.sum(h_inv * yz[None, :], 1) * v_f
    tl.store(C_Z + offs, cz, mi)


@triton.jit
def v2_krylov_zproj_combine_reduce_kernel(
    Z64, S_M, C_Z, VALID, KMETA, G_REM, D_SQRT, Z_PROJ, KCOMB_STAT, N, N3,
    M: tl.constexpr, ROWS: tl.constexpr, PARTS: tl.constexpr,
):
    """Fused ``z_proj = S_M^T @ c_z`` + per-part ``zn_d_sq``, ``zon_d_sq``, ``zg``, and ``zo_raw_max``."""
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    valid = rows < N
    ds = tl.load(D_SQRT + rows, valid, 0.0)
    ds2 = ds * ds

    px = tl.zeros((ROWS,), tl.float64)
    py = tl.zeros((ROWS,), tl.float64)
    pz = tl.zeros((ROWS,), tl.float64)
    if tl.load(KMETA + 1) > 0.5:
        for j in range(M):
            if tl.load(VALID + j) != 0:
                cj = tl.load(C_Z + j)
                if cj != 0.0:
                    base = j * N3 + rows * 3
                    px += cj * tl.load(S_M + base + 0, valid, 0.0)
                    py += cj * tl.load(S_M + base + 1, valid, 0.0)
                    pz += cj * tl.load(S_M + base + 2, valid, 0.0)

    tl.store(Z_PROJ + rows * 3 + 0, px, valid)
    tl.store(Z_PROJ + rows * 3 + 1, py, valid)
    tl.store(Z_PROJ + rows * 3 + 2, pz, valid)

    zx = tl.load(Z64 + rows * 3 + 0, valid, 0.0)
    zy = tl.load(Z64 + rows * 3 + 1, valid, 0.0)
    zz = tl.load(Z64 + rows * 3 + 2, valid, 0.0)
    ox = zx - px
    oy = zy - py
    oz = zz - pz
    rx = tl.load(G_REM + rows * 3 + 0, valid, 0.0)
    ry = tl.load(G_REM + rows * 3 + 1, valid, 0.0)
    rz = tl.load(G_REM + rows * 3 + 2, valid, 0.0)

    tl.store(KCOMB_STAT + 0 * PARTS + pid, tl.sum(ds2 * (zx * zx + zy * zy + zz * zz), 0))
    tl.store(KCOMB_STAT + 1 * PARTS + pid, tl.sum(ds2 * (ox * ox + oy * oy + oz * oz), 0))
    tl.store(KCOMB_STAT + 2 * PARTS + pid, tl.sum(ox * rx + oy * ry + oz * rz, 0))
    om = tl.where(valid, tl.maximum(tl.maximum(tl.abs(ox), tl.abs(oy)), tl.abs(oz)), 0.0)
    tl.store(KCOMB_STAT + 3 * PARTS + pid, tl.max(om, 0))


@triton.jit
def v2_krylov_combine_pmax_kernel(
    Z64, Z_PROJ, U_SUB, PIN, KCOMB_STAT, KSTEP_STAT, GREM_SQ_PARTS, KMETA,
    P_RAW, PMAX_PARTS, N, NPARTS, ROWS: tl.constexpr, PARTS: tl.constexpr,
):
    """Combine ``u_sub`` + guarded ``z_orth`` into ``P_RAW`` and compute per-part ``p_max``."""
    p = tl.arange(0, PARTS)
    pm = p < NPARTS
    zn_d = tl.maximum(tl.sqrt(tl.maximum(tl.sum(tl.load(KCOMB_STAT + 0 * PARTS + p, pm, 0.0), 0), 0.0)), 1e-18)
    zon_d = tl.sqrt(tl.maximum(tl.sum(tl.load(KCOMB_STAT + 1 * PARTS + p, pm, 0.0), 0), 0.0))
    zg = tl.sum(tl.load(KCOMB_STAT + 2 * PARTS + p, pm, 0.0), 0)
    zo_raw_max = tl.max(tl.load(KCOMB_STAT + 3 * PARTS + p, pm, 0.0), 0)
    g_sq_d = tl.sum(tl.load(KSTEP_STAT + 3 * PARTS + p, pm, 0.0), 0)
    g_rem_sq_d = tl.sum(tl.load(GREM_SQ_PARTS + p, pm, 0.0), 0)

    amp_cap = tl.where(zon_d > 1.5 * zn_d, (1.5 * zn_d) / tl.maximum(zon_d, 1e-18), 1.0)
    sgn = tl.where(zg > 0.0, -1.0, 1.0)
    zo_max = zo_raw_max * amp_cap
    scale_z = tl.where(zo_max > 0.04, 0.04 / tl.maximum(zo_max, 1e-18), 1.0)
    z_coeff = amp_cap * sgn * scale_z

    has_valid = tl.load(KMETA + 1) > 0.5
    pure_polish = has_valid & (g_rem_sq_d < 0.25 * g_sq_d)

    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    valid = rows < N
    free = valid & (tl.load(PIN + rows, valid, 1) == 0)

    zx = tl.load(Z64 + rows * 3 + 0, valid, 0.0)
    zy = tl.load(Z64 + rows * 3 + 1, valid, 0.0)
    zz = tl.load(Z64 + rows * 3 + 2, valid, 0.0)
    ox = (zx - tl.load(Z_PROJ + rows * 3 + 0, valid, 0.0)) * z_coeff
    oy = (zy - tl.load(Z_PROJ + rows * 3 + 1, valid, 0.0)) * z_coeff
    oz = (zz - tl.load(Z_PROJ + rows * 3 + 2, valid, 0.0)) * z_coeff
    ux = tl.load(U_SUB + rows * 3 + 0, valid, 0.0)
    uy = tl.load(U_SUB + rows * 3 + 1, valid, 0.0)
    uz = tl.load(U_SUB + rows * 3 + 2, valid, 0.0)

    px = tl.where(free, tl.where(has_valid, tl.where(pure_polish, ux, ux + ox), zx), 0.0)
    py = tl.where(free, tl.where(has_valid, tl.where(pure_polish, uy, uy + oy), zy), 0.0)
    pz = tl.where(free, tl.where(has_valid, tl.where(pure_polish, uz, uz + oz), zz), 0.0)

    tl.store(P_RAW + rows * 3 + 0, px, valid)
    tl.store(P_RAW + rows * 3 + 1, py, valid)
    tl.store(P_RAW + rows * 3 + 2, pz, valid)
    p_m = tl.where(valid, tl.maximum(tl.maximum(tl.abs(px), tl.abs(py)), tl.abs(pz)), 0.0)
    tl.store(PMAX_PARTS + pid, tl.max(p_m, 0))


@triton.jit
def v2_trust_mom_reduce_kernel(
    P_RAW, PMAX_PARTS, UPDATE_IN, RAW, LG, LU, PN, HESS, INERT, PIN, TM_STAT, N, NPARTS,
    ROWS: tl.constexpr, PARTS: tl.constexpr,
    HAS_KRYLOV: tl.constexpr, HAS_MONOTONE: tl.constexpr, HAS_CONSERVE: tl.constexpr, HAS_INERT: tl.constexpr,
    SOLVE_P_TRUST: tl.constexpr = False,
):
    """Apply final Krylov 0.08 cap (if enabled) and accumulate all trust/backtrack/momentum reductions.

    ``TM_STAT`` float32[23, PARTS]:
        0: s_n2, 1: gp_s, 2: gc_s, 3: gc_n2, 4: gp_n2, 5: p_max, 6: u_max, 7: gu, 8: any_pin,
        9: inert_sum, 10..12: dG[3], 13..15: dP_abs[3], 16..18: g_sum[3], 19..21: g_abs[3],
        (u_mom is computed in pass 2 or via a second small stat — wait: u_cand = u * scale_cap is known
         after u_max & p_max, and u_bt = (alpha_star - 1) * s_prev, so we ALSO accumulate
         s_mom[3] and u_raw_mom[3] here! Total 29 lanes -> ZERO extra pass!!)
        22..24: u_raw_mom[3] = sum(inert * u), 25..27: s_mom[3] = sum(inert * s_prev)
    """
    if HAS_KRYLOV:
        p = tl.arange(0, PARTS)
        pm = p < NPARTS
        p_max = tl.max(tl.load(PMAX_PARTS + p, pm, 0.0), 0)
        scale_p = tl.where(p_max > 0.08, 0.08 / tl.maximum(p_max, 1e-18), 1.0)
    else:
        scale_p = 1.0

    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    valid = rows < N
    is_pin = valid & (tl.load(PIN + rows, valid, 1) != 0)
    free = valid & (~is_pin)

    if HAS_KRYLOV:
        ux = tl.where(free, (tl.load(P_RAW + rows * 3 + 0, valid, 0.0) * scale_p).to(tl.float32), 0.0)
        uy = tl.where(free, (tl.load(P_RAW + rows * 3 + 1, valid, 0.0) * scale_p).to(tl.float32), 0.0)
        uz = tl.where(free, (tl.load(P_RAW + rows * 3 + 2, valid, 0.0) * scale_p).to(tl.float32), 0.0)
        # Store capped Krylov output back into UPDATE_IN so pass 2 reads a single float32 tensor.
        tl.store(UPDATE_IN + rows * 3 + 0, ux, valid)
        tl.store(UPDATE_IN + rows * 3 + 1, uy, valid)
        tl.store(UPDATE_IN + rows * 3 + 2, uz, valid)
    else:
        ux = tl.where(free, tl.load(UPDATE_IN + rows * 3 + 0, valid, 0.0), 0.0)
        uy = tl.where(free, tl.load(UPDATE_IN + rows * 3 + 1, valid, 0.0), 0.0)
        uz = tl.where(free, tl.load(UPDATE_IN + rows * 3 + 2, valid, 0.0), 0.0)

    gx = tl.where(free, tl.load(RAW + rows * 3 + 0, valid, 0.0), 0.0)
    gy = tl.where(free, tl.load(RAW + rows * 3 + 1, valid, 0.0), 0.0)
    gz = tl.where(free, tl.load(RAW + rows * 3 + 2, valid, 0.0), 0.0)
    gpx = tl.where(free, tl.load(LG + rows * 3 + 0, valid, 0.0), 0.0)
    gpy = tl.where(free, tl.load(LG + rows * 3 + 1, valid, 0.0), 0.0)
    gpz = tl.where(free, tl.load(LG + rows * 3 + 2, valid, 0.0), 0.0)
    sx = tl.where(free, tl.load(LU + rows * 3 + 0, valid, 0.0), 0.0)
    sy = tl.where(free, tl.load(LU + rows * 3 + 1, valid, 0.0), 0.0)
    sz = tl.where(free, tl.load(LU + rows * 3 + 2, valid, 0.0), 0.0)

    tl.store(TM_STAT + 0 * PARTS + pid, tl.sum(sx * sx + sy * sy + sz * sz, 0))
    tl.store(TM_STAT + 1 * PARTS + pid, tl.sum(gpx * sx + gpy * sy + gpz * sz, 0))
    tl.store(TM_STAT + 2 * PARTS + pid, tl.sum(gx * sx + gy * sy + gz * sz, 0))
    tl.store(TM_STAT + 3 * PARTS + pid, tl.sum(gx * gx + gy * gy + gz * gz, 0))
    tl.store(TM_STAT + 4 * PARTS + pid, tl.sum(gpx * gpx + gpy * gpy + gpz * gpz, 0))

    if HAS_KRYLOV:
        if SOLVE_P_TRUST:
            a0 = tl.load(HESS + rows * 6 + 0, free, 1.0)
            b0 = tl.load(HESS + rows * 6 + 1, free, 1.0)
            c0 = tl.load(HESS + rows * 6 + 2, free, 1.0)
            d0 = tl.load(HESS + rows * 6 + 3, free, 0.0)
            e0 = tl.load(HESS + rows * 6 + 4, free, 0.0)
            f0 = tl.load(HESS + rows * 6 + 5, free, 0.0)
            sc = tl.maximum((a0 + b0 + c0) / 3.0, 1e-9)
            inv_sc = 1.0 / sc
            reg = 1e-4 + 1e-9 * inv_sc
            a = a0 * inv_sc + reg
            b = b0 * inv_sc + reg
            c = c0 * inv_sc + reg
            d = d0 * inv_sc
            e = e0 * inv_sc
            f = f0 * inv_sc
            c00 = b * c - f * f
            c01 = e * f - d * c
            c02 = d * f - b * e
            c11 = a * c - e * e
            c12 = d * e - a * f
            c22 = a * b - d * d
            det = tl.maximum(a * c00 + d * c01 + e * c02, 1e-18)
            ids = inv_sc / det
            pnx = tl.where(free, (c00 * gx + c01 * gy + c02 * gz) * ids, 0.0)
            pny = tl.where(free, (c01 * gx + c11 * gy + c12 * gz) * ids, 0.0)
            pnz = tl.where(free, (c02 * gx + c12 * gy + c22 * gz) * ids, 0.0)
        else:
            pnx = tl.where(free, tl.load(PN + rows * 3 + 0, valid, 0.0), 0.0)
            pny = tl.where(free, tl.load(PN + rows * 3 + 1, valid, 0.0), 0.0)
            pnz = tl.where(free, tl.load(PN + rows * 3 + 2, valid, 0.0), 0.0)
        p_n = libdevice.sqrt(pnx * pnx + pny * pny + pnz * pnz)
        u_n = libdevice.sqrt(ux * ux + uy * uy + uz * uz)
        tl.store(TM_STAT + 5 * PARTS + pid, tl.max(p_n, 0))
        tl.store(TM_STAT + 6 * PARTS + pid, tl.max(u_n, 0))
    else:
        tl.store(TM_STAT + 5 * PARTS + pid, 0.0)
        tl.store(TM_STAT + 6 * PARTS + pid, 0.0)

    if HAS_MONOTONE:
        tl.store(TM_STAT + 7 * PARTS + pid, tl.sum(gx * ux + gy * uy + gz * uz, 0))
    else:
        tl.store(TM_STAT + 7 * PARTS + pid, 0.0)

    if HAS_CONSERVE and HAS_INERT:
        tl.store(TM_STAT + 8 * PARTS + pid, tl.sum(is_pin.to(tl.float32), 0))
        iw = tl.where(valid, tl.maximum(tl.load(INERT + rows, valid, 0.0), 1e-12), 0.0)
        tl.store(TM_STAT + 9 * PARTS + pid, tl.sum(iw, 0))
        tl.store(TM_STAT + 10 * PARTS + pid, tl.sum(gx - gpx, 0))
        tl.store(TM_STAT + 11 * PARTS + pid, tl.sum(gy - gpy, 0))
        tl.store(TM_STAT + 12 * PARTS + pid, tl.sum(gz - gpz, 0))
        tl.store(TM_STAT + 13 * PARTS + pid, tl.sum(iw * tl.abs(sx), 0))
        tl.store(TM_STAT + 14 * PARTS + pid, tl.sum(iw * tl.abs(sy), 0))
        tl.store(TM_STAT + 15 * PARTS + pid, tl.sum(iw * tl.abs(sz), 0))
        tl.store(TM_STAT + 16 * PARTS + pid, tl.sum(gx, 0))
        tl.store(TM_STAT + 17 * PARTS + pid, tl.sum(gy, 0))
        tl.store(TM_STAT + 18 * PARTS + pid, tl.sum(gz, 0))
        tl.store(TM_STAT + 19 * PARTS + pid, tl.sum(tl.abs(gx), 0))
        tl.store(TM_STAT + 20 * PARTS + pid, tl.sum(tl.abs(gy), 0))
        tl.store(TM_STAT + 21 * PARTS + pid, tl.sum(tl.abs(gz), 0))
        tl.store(TM_STAT + 22 * PARTS + pid, tl.sum(iw * ux, 0))
        tl.store(TM_STAT + 23 * PARTS + pid, tl.sum(iw * uy, 0))
        tl.store(TM_STAT + 24 * PARTS + pid, tl.sum(iw * uz, 0))
        tl.store(TM_STAT + 25 * PARTS + pid, tl.sum(iw * sx, 0))
        tl.store(TM_STAT + 26 * PARTS + pid, tl.sum(iw * sy, 0))
        tl.store(TM_STAT + 27 * PARTS + pid, tl.sum(iw * sz, 0))
        if HAS_MONOTONE:
            tl.store(TM_STAT + 28 * PARTS + pid, tl.sum(iw * gx, 0))
            tl.store(TM_STAT + 29 * PARTS + pid, tl.sum(iw * gy, 0))
            tl.store(TM_STAT + 30 * PARTS + pid, tl.sum(iw * gz, 0))


@triton.jit
def v2_trust_mom_apply_kernel(
    UPDATE, RAW, LU, PIN, LS_IN, LS_OUT, EXT_IN, EXT_OUT,
    TM_STAT, KSCALAR, KMETA, BLEND_META, N, NPARTS, MAX_LOG_SCALE,
    ROWS: tl.constexpr, PARTS: tl.constexpr,
    HAS_KRYLOV: tl.constexpr, HAS_MONOTONE: tl.constexpr, HAS_CONSERVE: tl.constexpr,
    HAS_INERT: tl.constexpr, HAS_HESS: tl.constexpr,
    HAS_CONTACT_GUARD: tl.constexpr = False,
):
    """Apply trust-region cap / secant backtrack + Newton's 3rd Law momentum conservation in ONE write."""
    p = tl.arange(0, PARTS)
    pm = p < NPARTS
    s_n2 = tl.sum(tl.load(TM_STAT + 0 * PARTS + p, pm, 0.0), 0)
    gp_s = tl.sum(tl.load(TM_STAT + 1 * PARTS + p, pm, 0.0), 0)
    gc_s = tl.sum(tl.load(TM_STAT + 2 * PARTS + p, pm, 0.0), 0)
    gc_n2 = tl.sum(tl.load(TM_STAT + 3 * PARTS + p, pm, 0.0), 0)
    gp_n2 = tl.sum(tl.load(TM_STAT + 4 * PARTS + p, pm, 0.0), 0)

    is_fb = (tl.load(KSCALAR + 0) > 0.5) if HAS_KRYLOV else False
    has_valid = (tl.load(KMETA + 1) > 0.5) if HAS_KRYLOV else False

    de_trap = 0.5 * (gp_s + gc_s)
    sy = gc_s - gp_s
    did_bt_raw = (s_n2 > 1e-20) & (de_trap > 0.0) & (gc_n2 > 1.5625 * gp_n2)
    did_bt = did_bt_raw & (~is_fb) if HAS_KRYLOV else (did_bt_raw if HAS_MONOTONE else False)
    alpha_star = tl.where(
        (gp_s < 0.0) & (sy > 1e-12),
        tl.minimum(tl.maximum(-gp_s / tl.maximum(sy, 1e-12), 0.0), 0.5),
        0.0,
    )
    bt_coeff = alpha_star - 1.0

    need_cap = False
    u_scale = 1.0
    cap_val = 0.08
    contact_active = False
    ov_kr = False
    if HAS_KRYLOV and HAS_HESS:
        p_max = tl.max(tl.load(TM_STAT + 5 * PARTS + p, pm, 0.0), 0)
        u_max = tl.max(tl.load(TM_STAT + 6 * PARTS + p, pm, 0.0), 0)
        c_trust = tl.where(has_valid, 128.0, 16.0)
        cap_val = tl.minimum(c_trust * p_max, 0.08)
        need_cap = (u_max > cap_val) & (u_max > 1e-18)
        u_scale = tl.where(need_cap, cap_val / tl.maximum(u_max, 1e-18), 1.0)
        if HAS_CONTACT_GUARD:
            ca_any = tl.load(BLEND_META + 5) > 0.5
            any_pin = tl.load(BLEND_META + 0) > 0.5
            if HAS_CONSERVE and HAS_INERT:
                ext_any = (tl.load(EXT_IN + 0) != 0) | (tl.load(EXT_IN + 1) != 0) | (tl.load(EXT_IN + 2) != 0)
            else:
                ext_any = False
            contact_active = ca_any | ((~any_pin) & ext_any)
            u_kr_max = tl.minimum(u_max, cap_val)
            ov_kr = contact_active & (~is_fb) & (s_n2 > 1e-20) & (gc_s > 0.0)
            c_contact = tl.where(ov_kr, tl.where(has_valid, 1.5, 0.5), tl.where(has_valid, 4.0, 1.0))
            cap_c = tl.minimum(c_contact * p_max, 0.08)
            need_cap_c = contact_active & (~did_bt) & (u_kr_max > cap_c) & (u_kr_max > 1e-18)
            kr_scale = tl.where(need_cap_c, cap_c / tl.maximum(u_kr_max, 1e-18), 1.0)
            u_scale = u_scale * kr_scale

    g_proj = 0.0
    if HAS_MONOTONE and (not HAS_KRYLOV):
        gu = tl.sum(tl.load(TM_STAT + 7 * PARTS + p, pm, 0.0), 0)
        uphill = (gu > 0.0) & (gc_n2 > 1e-24)
        g_proj = tl.where(uphill, gu / tl.maximum(gc_n2, 1e-24), 0.0)

    pid = tl.program_id(0)
    if pid == 0 and (HAS_KRYLOV or HAS_MONOTONE):
        col = tl.arange(0, 4)
        cm = col < 3
        ls_cur = tl.load(LS_OUT + col, cm, 0.0)
        ls_prev = tl.load(LS_IN + col, cm, 0.0)
        damped_ls = tl.minimum(tl.maximum(ls_prev - LN2, MIN_LOG_SCALE), MAX_LOG_SCALE)
        if HAS_KRYLOV and HAS_HESS:
            max_ls = libdevice.log(tl.maximum(cap_val, 1e-12))
            ls_capped = tl.minimum(tl.maximum(tl.minimum(ls_cur, max_ls), MIN_LOG_SCALE), MAX_LOG_SCALE)
            ls_cand = tl.where(need_cap, ls_capped, ls_cur)
        else:
            ls_cand = ls_cur
        ls_final = tl.where(did_bt, damped_ls, ls_cand)
        if HAS_CONTACT_GUARD and HAS_KRYLOV and HAS_HESS:
            damped_ls_c = tl.minimum(tl.maximum(ls_prev - 2.0 * LN2, MIN_LOG_SCALE), MAX_LOG_SCALE)
            ls_no_grow = tl.minimum(ls_final, ls_prev)
            ls_final = tl.where(
                contact_active & did_bt,
                damped_ls_c,
                tl.where(ov_kr, ls_no_grow, ls_final),
            )
        tl.store(LS_OUT + col, ls_final, cm)

    shift_x = 0.0
    shift_y = 0.0
    shift_z = 0.0
    if HAS_CONSERVE and HAS_INERT:
        no_pins = tl.sum(tl.load(TM_STAT + 8 * PARTS + p, pm, 0.0), 0) < 0.5
        inert_sum = tl.maximum(tl.sum(tl.load(TM_STAT + 9 * PARTS + p, pm, 0.0), 0), 1e-12)
        dGx = tl.abs(tl.sum(tl.load(TM_STAT + 10 * PARTS + p, pm, 0.0), 0))
        dGy = tl.abs(tl.sum(tl.load(TM_STAT + 11 * PARTS + p, pm, 0.0), 0))
        dGz = tl.abs(tl.sum(tl.load(TM_STAT + 12 * PARTS + p, pm, 0.0), 0))
        dPx = tl.sum(tl.load(TM_STAT + 13 * PARTS + p, pm, 0.0), 0)
        dPy = tl.sum(tl.load(TM_STAT + 14 * PARTS + p, pm, 0.0), 0)
        dPz = tl.sum(tl.load(TM_STAT + 15 * PARTS + p, pm, 0.0), 0)
        gsum_x = tl.sum(tl.load(TM_STAT + 16 * PARTS + p, pm, 0.0), 0)
        gsum_y = tl.sum(tl.load(TM_STAT + 17 * PARTS + p, pm, 0.0), 0)
        gsum_z = tl.sum(tl.load(TM_STAT + 18 * PARTS + p, pm, 0.0), 0)
        gabs_x = tl.sum(tl.load(TM_STAT + 19 * PARTS + p, pm, 0.0), 0)
        gabs_y = tl.sum(tl.load(TM_STAT + 20 * PARTS + p, pm, 0.0), 0)
        gabs_z = tl.sum(tl.load(TM_STAT + 21 * PARTS + p, pm, 0.0), 0)
        um_x = tl.sum(tl.load(TM_STAT + 22 * PARTS + p, pm, 0.0), 0)
        um_y = tl.sum(tl.load(TM_STAT + 23 * PARTS + p, pm, 0.0), 0)
        um_z = tl.sum(tl.load(TM_STAT + 24 * PARTS + p, pm, 0.0), 0)
        sm_x = tl.sum(tl.load(TM_STAT + 25 * PARTS + p, pm, 0.0), 0)
        sm_y = tl.sum(tl.load(TM_STAT + 26 * PARTS + p, pm, 0.0), 0)
        sm_z = tl.sum(tl.load(TM_STAT + 27 * PARTS + p, pm, 0.0), 0)
        if HAS_MONOTONE and (not HAS_KRYLOV):
            gm_x = tl.sum(tl.load(TM_STAT + 28 * PARTS + p, pm, 0.0), 0)
            gm_y = tl.sum(tl.load(TM_STAT + 29 * PARTS + p, pm, 0.0), 0)
            gm_z = tl.sum(tl.load(TM_STAT + 30 * PARTS + p, pm, 0.0), 0)
            um_x = um_x - g_proj * gm_x
            um_y = um_y - g_proj * gm_y
            um_z = um_z - g_proj * gm_z

        u_mom_x = tl.where(did_bt, bt_coeff * sm_x, u_scale * um_x)
        u_mom_y = tl.where(did_bt, bt_coeff * sm_y, u_scale * um_y)
        u_mom_z = tl.where(did_bt, bt_coeff * sm_z, u_scale * um_z)

        ext_nx = (dPx > 1e-6) & (dGx > 5.0 * dPx) & (~is_fb)
        ext_ny = (dPy > 1e-6) & (dGy > 5.0 * dPy) & (~is_fb)
        ext_nz = (dPz > 1e-6) & (dGz > 5.0 * dPz) & (~is_fb)
        ext_cnt = ext_nx.to(tl.int32) + ext_ny.to(tl.int32) + ext_nz.to(tl.int32)
        multi = ext_cnt >= 2

        prev_ex = tl.load(EXT_IN + 0) != 0
        prev_ey = tl.load(EXT_IN + 1) != 0
        prev_ez = tl.load(EXT_IN + 2) != 0
        next_ex = prev_ex | (ext_nx & multi)
        next_ey = prev_ey | (ext_ny & multi)
        next_ez = prev_ez | (ext_nz & multi)
        if pid == 0:
            tl.store(EXT_OUT + 0, next_ex.to(tl.uint8))
            tl.store(EXT_OUT + 1, next_ey.to(tl.uint8))
            tl.store(EXT_OUT + 2, next_ez.to(tl.uint8))

        nef_x = (~next_ex) & (dPx > 1e-6) & (dGx <= 1.05 * dPx) & (~is_fb)
        nef_y = (~next_ey) & (dPy > 1e-6) & (dGy <= 1.05 * dPy) & (~is_fb)
        nef_z = (~next_ez) & (dPz > 1e-6) & (dGz <= 1.05 * dPz) & (~is_fb)

        unf_x = no_pins & nef_x & (tl.abs(gsum_x) <= 0.10 * tl.maximum(gabs_x, 1e-6)) & (tl.abs(gsum_x / inert_sum) <= 0.02)
        unf_y = no_pins & nef_y & (tl.abs(gsum_y) <= 0.10 * tl.maximum(gabs_y, 1e-6)) & (tl.abs(gsum_y / inert_sum) <= 0.02)
        unf_z = no_pins & nef_z & (tl.abs(gsum_z) <= 0.10 * tl.maximum(gabs_z, 1e-6)) & (tl.abs(gsum_z / inert_sum) <= 0.02)

        shift_x = tl.where(unf_x, (u_mom_x + gsum_x) / inert_sum, 0.0)
        shift_y = tl.where(unf_y, (u_mom_y + gsum_y) / inert_sum, 0.0)
        shift_z = tl.where(unf_z, (u_mom_z + gsum_z) / inert_sum, 0.0)

    rows = pid * ROWS + tl.arange(0, ROWS)
    valid = rows < N
    free = valid & (tl.load(PIN + rows, valid, 1) == 0)
    ux = tl.load(UPDATE + rows * 3 + 0, valid, 0.0)
    uy = tl.load(UPDATE + rows * 3 + 1, valid, 0.0)
    uz = tl.load(UPDATE + rows * 3 + 2, valid, 0.0)
    if HAS_MONOTONE and (not HAS_KRYLOV):
        gx = tl.where(free, tl.load(RAW + rows * 3 + 0, valid, 0.0), 0.0)
        gy = tl.where(free, tl.load(RAW + rows * 3 + 1, valid, 0.0), 0.0)
        gz = tl.where(free, tl.load(RAW + rows * 3 + 2, valid, 0.0), 0.0)
        ux = ux - g_proj * gx
        uy = uy - g_proj * gy
        uz = uz - g_proj * gz
    sx = tl.where(free, tl.load(LU + rows * 3 + 0, valid, 0.0), 0.0)
    sy = tl.where(free, tl.load(LU + rows * 3 + 1, valid, 0.0), 0.0)
    sz = tl.where(free, tl.load(LU + rows * 3 + 2, valid, 0.0), 0.0)

    fx = tl.where(did_bt, bt_coeff * sx, u_scale * ux)
    fy = tl.where(did_bt, bt_coeff * sy, u_scale * uy)
    fz = tl.where(did_bt, bt_coeff * sz, u_scale * uz)
    if HAS_CONSERVE and HAS_INERT:
        fx = tl.where(free, fx - shift_x, 0.0)
        fy = tl.where(free, fy - shift_y, 0.0)
        fz = tl.where(free, fz - shift_z, 0.0)
    elif HAS_KRYLOV or HAS_MONOTONE:
        fx = tl.where(free, fx, 0.0)
        fy = tl.where(free, fy, 0.0)
        fz = tl.where(free, fz, 0.0)

    tl.store(UPDATE + rows * 3 + 0, fx, valid)
    tl.store(UPDATE + rows * 3 + 1, fy, valid)
    tl.store(UPDATE + rows * 3 + 2, fz, valid)


# ---------------------------------------------------------------------------
# 3. Fused NeDO V2 Multigrid Backbone Kernels
# ---------------------------------------------------------------------------


@triton.jit
def _solve_sym3x3_blocks_inline(a0, b0, c0, d0, e0, f0, rx, ry, rz, EPS: tl.constexpr, REG_REL: tl.constexpr):
    """Exact match to ``nedo.physics.abd.math.solve_sym3x3_blocks(h6, rhs, eps, reg_rel)``."""
    scale = tl.maximum((a0 + b0 + c0) / 3.0, EPS)
    inv_scale = 1.0 / scale
    reg = REG_REL + EPS * inv_scale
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
    det = tl.maximum(a * c00 + d * c01 + e * c02, 1e-18)
    inv_det_scale = inv_scale / det
    px = (c00 * rx + c01 * ry + c02 * rz) * inv_det_scale
    py = (c01 * rx + c11 * ry + c12 * rz) * inv_det_scale
    pz = (c02 * rx + c12 * ry + c22 * rz) * inv_det_scale
    return px, py, pz


@triton.jit
def mg_v2_reduce_a(
    G, LG, G_REM_ZEROED, KMETA, PIN, HESS, RAW, TRUE_RAW, PN, P_REM, VSTAT, LOGH, STAT, POOL, LS, LS_IN, N,
    W: tl.constexpr, ROWS: tl.constexpr, PARTS: tl.constexpr, HMODE: tl.constexpr,
    HAS_IFACE: tl.constexpr, HAS_SECANT: tl.constexpr, HAS_KRYLOV_RES: tl.constexpr,
    HAS_KRYLOV_PRE: tl.constexpr,
):
    """Mask gradients, solve Newton/Krylov-res 3x3 blocks, compute per-part peaks + secant/res stats.

    ``STAT`` layout: ``(7, PARTS)`` float32:
        0: peak_g, 1: peak_p, 2: free_cnt, 3: log_h_sum, 4: peak_y, 5: g_rem_sq_sum, 6: p_rem_sq_sum
    """
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    valid = rows < N
    free = valid & (tl.load(PIN + rows, valid, 1) == 0)

    tgx = tl.where(free, tl.load(G + rows * 3 + 0, valid, 0.0), 0.0)
    tgy = tl.where(free, tl.load(G + rows * 3 + 1, valid, 0.0), 0.0)
    tgz = tl.where(free, tl.load(G + rows * 3 + 2, valid, 0.0), 0.0)
    tl.store(TRUE_RAW + rows * 3 + 0, tgx, valid)
    tl.store(TRUE_RAW + rows * 3 + 1, tgy, valid)
    tl.store(TRUE_RAW + rows * 3 + 2, tgz, valid)

    if HAS_KRYLOV_PRE:
        has_v = tl.load(KMETA + 1) > 0.5
        rgx = tl.where(free, tl.load(G_REM_ZEROED + rows * 3 + 0, valid, 0.0), 0.0)
        rgy = tl.where(free, tl.load(G_REM_ZEROED + rows * 3 + 1, valid, 0.0), 0.0)
        rgz = tl.where(free, tl.load(G_REM_ZEROED + rows * 3 + 2, valid, 0.0), 0.0)
        gx = tl.where(has_v, rgx, tgx)
        gy = tl.where(has_v, rgy, tgy)
        gz = tl.where(has_v, rgz, tgz)
    else:
        gx, gy, gz = tgx, tgy, tgz

    tl.store(RAW + rows * 3 + 0, gx, valid)
    tl.store(RAW + rows * 3 + 1, gy, valid)
    tl.store(RAW + rows * 3 + 2, gz, valid)

    if HMODE == 0:
        px = 0.0 * gx
        py = 0.0 * gy
        pz = 0.0 * gz
        log_h = 0.0 * gx
        a = 0.0 * gx
        b = 0.0 * gx
        c = 0.0 * gx
        d = 0.0 * gx
        e = 0.0 * gx
        f = 0.0 * gx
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
            px, py, pz = _solve_sym3x3_blocks_inline(a, b, c, d, e, f, gx, gy, gz, 1e-12, 1e-6)
            px = tl.where(free, px, 0.0)
            py = tl.where(free, py, 0.0)
            pz = tl.where(free, pz, 0.0)
        else:
            px = tl.where(free, gx / h_trace, 0.0)
            py = tl.where(free, gy / h_trace, 0.0)
            pz = tl.where(free, gz / h_trace, 0.0)

    tl.store(PN + rows * 3 + 0, px, valid)
    tl.store(PN + rows * 3 + 1, py, valid)
    tl.store(PN + rows * 3 + 2, pz, valid)
    tl.store(LOGH + rows, log_h, valid)
    if HAS_IFACE:
        tl.store(VSTAT + rows * 4 + 2, log_h, valid)

    row_peak = tl.maximum(tl.maximum(tl.abs(gx), tl.abs(gy)), tl.abs(gz))
    p_row_peak = tl.maximum(tl.maximum(tl.abs(px), tl.abs(py)), tl.abs(pz))
    free_f = free.to(tl.float32)
    log_h_free = tl.where(free, log_h, 0.0)
    tl.store(STAT + 0 * PARTS + pid, tl.max(row_peak, 0))
    tl.store(STAT + 1 * PARTS + pid, tl.max(p_row_peak, 0))
    tl.store(STAT + 2 * PARTS + pid, tl.sum(free_f, 0))
    tl.store(STAT + 3 * PARTS + pid, tl.sum(log_h_free, 0))

    if HAS_SECANT:
        pgx = tl.where(free, tl.load(LG + rows * 3 + 0, valid, 0.0), 0.0)
        pgy = tl.where(free, tl.load(LG + rows * 3 + 1, valid, 0.0), 0.0)
        pgz = tl.where(free, tl.load(LG + rows * 3 + 2, valid, 0.0), 0.0)
        yx = tl.where(free, gx - pgx, 0.0)
        yy = tl.where(free, gy - pgy, 0.0)
        yz = tl.where(free, gz - pgz, 0.0)
        y_peak = tl.maximum(tl.maximum(tl.abs(yx), tl.abs(yy)), tl.abs(yz))
        tl.store(STAT + 4 * PARTS + pid, tl.max(y_peak, 0))
    else:
        tl.store(STAT + 4 * PARTS + pid, 0.0)

    if HAS_KRYLOV_RES:
        krx = tl.where(free, tl.load(G_REM_ZEROED + rows * 3 + 0, valid, 0.0), 0.0)
        kry = tl.where(free, tl.load(G_REM_ZEROED + rows * 3 + 1, valid, 0.0), 0.0)
        krz = tl.where(free, tl.load(G_REM_ZEROED + rows * 3 + 2, valid, 0.0), 0.0)
        if HMODE != 0:
            prx, pry, prz = _solve_sym3x3_blocks_inline(a, b, c, d, e, f, krx, kry, krz, 1e-9, 1e-4)
            prx = tl.where(free, prx, 0.0)
            pry = tl.where(free, pry, 0.0)
            prz = tl.where(free, prz, 0.0)
        else:
            prx, pry, prz = krx, kry, krz
        tl.store(P_REM + rows * 3 + 0, prx, valid)
        tl.store(P_REM + rows * 3 + 1, pry, valid)
        tl.store(P_REM + rows * 3 + 2, prz, valid)
        tl.store(STAT + 5 * PARTS + pid, tl.sum(krx * krx + kry * kry + krz * krz, 0))
        tl.store(STAT + 6 * PARTS + pid, tl.sum(prx * prx + pry * pry + prz * prz, 0))
    else:
        tl.store(STAT + 5 * PARTS + pid, 0.0)
        tl.store(STAT + 6 * PARTS + pid, 0.0)

    if pid == 0:
        k = tl.arange(0, 256)
        tl.store(POOL + k, tl.zeros((256,), tl.int64), k < W)
        col = tl.arange(0, 4)
        tl.store(LS_IN + col, tl.load(LS + col, col < 3, 0.0), col < 3)


@triton.jit
def mg_v2_reduce_b(
    RAW, TRUE_RAW, LG, PN, VSTAT, PIN, STAT, SUMS, N, NPARTS,
    ROWS: tl.constexpr, PARTS: tl.constexpr, HMODE: tl.constexpr,
    HAS_IFACE: tl.constexpr, HAS_SECANT: tl.constexpr,
):
    """Reduce per-part peaks -> global peaks and accumulate peak-scaled partial sums of squares.

    ``SUMS`` layout:
        0: peak_p, 1: log_h_mean, 2: peak_y,
        3 .. 3+PARTS-1: ssq_g,
        3+PARTS .. 3+2*PARTS-1: ssq_p,
        3+2*PARTS .. 3+3*PARTS-1: ssq_y,
        3+3*PARTS .. 3+4*PARTS-1: true_g_sq (for g_gate in mg_v2_finish)
    """
    part = tl.arange(0, PARTS)
    pm = part < NPARTS
    peak_g = tl.max(tl.load(STAT + 0 * PARTS + part, pm, 0.0), 0)
    peak_p = tl.max(tl.load(STAT + 1 * PARTS + part, pm, 0.0), 0)
    free_sum = tl.sum(tl.load(STAT + 2 * PARTS + part, pm, 0.0), 0)
    log_h_sum = tl.sum(tl.load(STAT + 3 * PARTS + part, pm, 0.0), 0)
    peak_y = tl.max(tl.load(STAT + 4 * PARTS + part, pm, 0.0), 0) if HAS_SECANT else 0.0

    pid = tl.program_id(0)
    if pid == 0:
        tl.store(SUMS + 0, peak_p)
        tl.store(SUMS + 1, log_h_sum / tl.maximum(free_sum, 1.0))
        tl.store(SUMS + 2, peak_y)

    div_g = tl.where(peak_g > 0.0, peak_g, 1.0)
    div_p = tl.where(peak_p > 0.0, peak_p, 1.0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    valid = rows < N
    free = valid & (tl.load(PIN + rows, valid, 1) == 0)

    gx = tl.load(RAW + rows * 3 + 0, valid, 0.0)
    gy = tl.load(RAW + rows * 3 + 1, valid, 0.0)
    gz = tl.load(RAW + rows * 3 + 2, valid, 0.0)
    sx, sy, sz = gx / div_g, gy / div_g, gz / div_g
    tl.store(VSTAT + rows * 4 + 0, (sx * sx + sy * sy + sz * sz) / 3.0, valid)
    tl.store(SUMS + 3 + pid, tl.sum(sx * sx + sy * sy + sz * sz, 0))

    tgx = tl.load(TRUE_RAW + rows * 3 + 0, valid, 0.0)
    tgy = tl.load(TRUE_RAW + rows * 3 + 1, valid, 0.0)
    tgz = tl.load(TRUE_RAW + rows * 3 + 2, valid, 0.0)
    tl.store(SUMS + 3 + 3 * PARTS + pid, tl.sum(tgx * tgx + tgy * tgy + tgz * tgz, 0))

    if HMODE != 0:
        qx = tl.load(PN + rows * 3 + 0, valid, 0.0) / div_p
        qy = tl.load(PN + rows * 3 + 1, valid, 0.0) / div_p
        qz = tl.load(PN + rows * 3 + 2, valid, 0.0) / div_p
        tl.store(VSTAT + rows * 4 + 1, (qx * qx + qy * qy + qz * qz) / 3.0, valid)
        tl.store(SUMS + 3 + PARTS + pid, tl.sum(qx * qx + qy * qy + qz * qz, 0))
        if HAS_IFACE:
            log_step = libdevice.log(libdevice.sqrt(qx * qx + qy * qy + qz * qz) + 1e-6)
            tl.store(VSTAT + rows * 4 + 3, tl.where(free, log_step, 0.0), valid)

    if HAS_SECANT:
        div_y = tl.where(peak_y > 0.0, peak_y, 1.0)
        pgx = tl.where(free, tl.load(LG + rows * 3 + 0, valid, 0.0), 0.0)
        pgy = tl.where(free, tl.load(LG + rows * 3 + 1, valid, 0.0), 0.0)
        pgz = tl.where(free, tl.load(LG + rows * 3 + 2, valid, 0.0), 0.0)
        yx = tl.where(free, gx - pgx, 0.0) / div_y
        yy = tl.where(free, gy - pgy, 0.0) / div_y
        yz = tl.where(free, gz - pgz, 0.0) / div_y
        tl.store(SUMS + 3 + 2 * PARTS + pid, tl.sum(yx * yx + yy * yy + yz * yz, 0))


@triton.jit
def mg_v2_encode(
    RAW, PN, VSTAT, LOGH, HESS, INERT, LG, LU, LS, LAT, PIN, STAT, SUMS,
    G_REM_ZEROED, P_REM, R_HAT, LOG_SIG_V,
    NEIGHBORS, BLOCK_DEGREE, INV_DEGREE,
    W1_SCALAR, W1_LAT, B1, W2, B2, W_KR_ENC, W_GEOM_ENC, B_GEOM_ENC,
    GAMMA, BETA, H_OUT, V_OUT, INV_G_RMS, COND, W_FINE, F_LOGH_OUT, F_TORQUE, KR6_OUT,
    N, NPARTS, PADDED,
    W: tl.constexpr, HMODE: tl.constexpr, HAS_INERT: tl.constexpr, BM: tl.constexpr, EPS: tl.constexpr,
    PARTS: tl.constexpr, PREC: tl.constexpr, HAS_IFACE: tl.constexpr, COND_DIM: tl.constexpr,
    HAS_SECANT: tl.constexpr, HAS_HFRAME: tl.constexpr, HAS_STIFF: tl.constexpr,
    HAS_RODRIGUES: tl.constexpr, HAS_GEOM: tl.constexpr, HAS_KRYLOV_RES: tl.constexpr,
):
    """Assemble ALL V2 node features -> input_encoder + krylov_res_enc + geom_enc -> blocks[0].norm1."""
    part = tl.arange(0, PARTS)
    pm = part < NPARTS
    peak_g = tl.max(tl.load(STAT + 0 * PARTS + part, pm, 0.0), 0)
    free_sum = tl.sum(tl.load(STAT + 2 * PARTS + part, pm, 0.0), 0)
    ssq_g = tl.sum(tl.load(SUMS + 3 + part, pm, 0.0), 0)
    count = tl.maximum(free_sum * 3.0, 1.0)
    rms = tl.maximum(peak_g * libdevice.sqrt(tl.maximum(ssq_g / count, TINY)), TINY)
    scale_g = tl.where(peak_g > 0.0, peak_g / rms, 0.0)
    if HMODE != 0:
        peak_p = tl.load(SUMS + 0)
        log_h_mean = tl.load(SUMS + 1)
        ssq_p = tl.sum(tl.load(SUMS + 3 + PARTS + part, pm, 0.0), 0)
        p_rms = tl.maximum(peak_p * libdevice.sqrt(tl.maximum(ssq_p / count, TINY)), TINY)
        scale_p = tl.where(peak_p > 0.0, peak_p / p_rms, 0.0)
    if HAS_SECANT:
        peak_y = tl.load(SUMS + 2)
        ssq_y = tl.sum(tl.load(SUMS + 3 + 2 * PARTS + part, pm, 0.0), 0)
        y_rms = tl.maximum(peak_y * libdevice.sqrt(tl.maximum(ssq_y / count, TINY)), TINY)
    if HAS_KRYLOV_RES:
        g_rem_ssq = tl.sum(tl.load(STAT + 5 * PARTS + part, pm, 0.0), 0)
        p_rem_ssq = tl.sum(tl.load(STAT + 6 * PARTS + part, pm, 0.0), 0)
        denom_all = tl.maximum(N * 3.0, 1.0)
        g_rem_rms = libdevice.sqrt(g_rem_ssq / denom_all + 1e-12)
        p_rem_rms = libdevice.sqrt(p_rem_ssq / denom_all + 1e-12)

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

    fg0, fg1, fg2 = _soft_clip(g_rx), _soft_clip(g_ry), _soft_clip(g_rz)
    accs = _accum_feat(accs, fg0, W1_SCALAR, 0, W)
    accs = _accum_feat(accs, fg1, W1_SCALAR, 1, W)
    accs = _accum_feat(accs, fg2, W1_SCALAR, 2, W)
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

    fp0, fp1, fp2 = 0.0 * gx, 0.0 * gx, 0.0 * gx
    xx, yy, zz, xy, xz, yz = 0.0 * gx, 0.0 * gx, 0.0 * gx, 0.0 * gx, 0.0 * gx, 0.0 * gx
    xx_n, yy_n, zz_n, xy_n, xz_n, yz_n = 0.0 * gx, 0.0 * gx, 0.0 * gx, 0.0 * gx, 0.0 * gx, 0.0 * gx

    # Static channel cursor (constexpr arithmetic so W1_SCALAR indices fold at compile time).
    OFF_H: tl.constexpr = 21
    OFF_I: tl.constexpr = OFF_H + (9 if HMODE != 0 else 0)
    OFF_S: tl.constexpr = OFF_I + (3 if HAS_IFACE else 0)
    OFF_HF: tl.constexpr = OFF_S + (6 if HAS_SECANT else 0)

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
        fp0, fp1, fp2 = _soft_clip(p_rx), _soft_clip(p_ry), _soft_clip(p_rz)
        accs = _accum_feat(accs, fp0, W1_SCALAR, OFF_H + 0, W)
        accs = _accum_feat(accs, fp1, W1_SCALAR, OFF_H + 1, W)
        accs = _accum_feat(accs, fp2, W1_SCALAR, OFF_H + 2, W)
        accs = _accum_feat(accs, _soft_clip(p_rx / p_local_rms_rel), W1_SCALAR, OFF_H + 3, W)
        accs = _accum_feat(accs, _soft_clip(p_ry / p_local_rms_rel), W1_SCALAR, OFF_H + 4, W)
        accs = _accum_feat(accs, _soft_clip(p_rz / p_local_rms_rel), W1_SCALAR, OFF_H + 5, W)
        accs = _accum_feat(accs, f_log_h, W1_SCALAR, OFF_H + 6, W)
        accs = _accum_feat(accs, f_inert, W1_SCALAR, OFF_H + 7, W)
        accs = _accum_feat(accs, f_aniso, W1_SCALAR, OFF_H + 8, W)
        if HAS_STIFF:
            w_f = libdevice.exp(0.5 * tl.minimum(tl.maximum(f_log_h, -10.0), 10.0))
            tl.store(W_FINE + rows, w_f, valid)
            tl.store(F_LOGH_OUT + rows, f_log_h, valid)
        if HAS_IFACE:
            jump = tl.maximum(tl.maximum(h_max, log_h) - tl.minimum(h_min, log_h), 0.0)
            log_step = tl.load(VSTAT + rows * 4 + 3, valid, 0.0)
            f30 = tl.where(pinned, 0.0, _soft_clip(log_h - nbr_log_h))
            f31 = tl.where(pinned, 0.0, _soft_clip(jump))
            f32 = tl.where(pinned, 0.0, _soft_clip(log_step - nbr_log_step))
            accs = _accum_feat(accs, f30, W1_SCALAR, OFF_I + 0, W)
            accs = _accum_feat(accs, f31, W1_SCALAR, OFF_I + 1, W)
            accs = _accum_feat(accs, f32, W1_SCALAR, OFF_I + 2, W)
        if COND_DIM > 0:
            tl.store(COND + rows * COND_DIM + 0, f_log_h, valid)
            tl.store(COND + rows * COND_DIM + 1, f_inert, valid)
            tl.store(COND + rows * COND_DIM + 2, f_aniso, valid)
            if COND_DIM > 3:
                tl.store(COND + rows * COND_DIM + 3, f30, valid)
                tl.store(COND + rows * COND_DIM + 4, f31, valid)
                tl.store(COND + rows * COND_DIM + 5, f32, valid)

    if HAS_SECANT:
        s_sq = ux * ux + uy * uy + uz * uz
        has_step = (s_sq > 1e-24) & free_v
        yx = tl.where(free_v, gx - pgx, 0.0)
        yy_s = tl.where(free_v, gy - pgy, 0.0)
        yz_s = tl.where(free_v, gz - pgz, 0.0)
        fy0 = _soft_clip(tl.minimum(tl.maximum(yx / y_rms, -1e18), 1e18))
        fy1 = _soft_clip(tl.minimum(tl.maximum(yy_s / y_rms, -1e18), 1e18))
        fy2 = _soft_clip(tl.minimum(tl.maximum(yz_s / y_rms, -1e18), 1e18))
        if HMODE != 0:
            hsx = xx * ux + xy * uy + xz * uz
            hsy = xy * ux + yy * uy + yz * uz
            hsz = xz * ux + yz * uy + zz * uz
        else:
            hsx, hsy, hsz = ux, uy, uz
        s_dot_y = ux * yx + uy * yy_s + uz * yz_s
        s_dot_hs = ux * hsx + uy * hsy + uz * hsz
        y_n = _safe_vec_norm(yx, yy_s, yz_s)
        hs_n = _safe_vec_norm(hsx, hsy, hsz)
        g_n = _safe_vec_norm(gx, gy, gz)
        s_n = libdevice.sqrt(tl.maximum(s_sq, 0.0))
        eps_quad = tl.maximum(s_n * hs_n * 1e-8, 1e-24)
        curv_ratio = libdevice.log((tl.abs(s_dot_y) + eps_quad) / (tl.abs(s_dot_hs) + eps_quad))
        eps_vec = tl.maximum(hs_n * 1e-6, 1e-18)
        ynorm_ratio = libdevice.log((y_n + eps_vec) / (hs_n + eps_vec))
        s_dot_g = ux * gx + uy * gy + uz * gz
        ov_den = tl.abs(s_dot_y) + tl.maximum(s_n * g_n * 1e-4, 1e-24)
        overshoot = s_dot_g / ov_den
        accs = _accum_feat(accs, tl.where(has_step, fy0, 0.0), W1_SCALAR, OFF_S + 0, W)
        accs = _accum_feat(accs, tl.where(has_step, fy1, 0.0), W1_SCALAR, OFF_S + 1, W)
        accs = _accum_feat(accs, tl.where(has_step, fy2, 0.0), W1_SCALAR, OFF_S + 2, W)
        accs = _accum_feat(accs, tl.where(has_step, _soft_clip(curv_ratio), 0.0), W1_SCALAR, OFF_S + 3, W)
        accs = _accum_feat(accs, tl.where(has_step, _soft_clip(ynorm_ratio), 0.0), W1_SCALAR, OFF_S + 4, W)
        accs = _accum_feat(accs, tl.where(has_step, _soft_clip(overshoot), 0.0), W1_SCALAR, OFF_S + 5, W)

    if HAS_HFRAME:
        d0 = xx_n - 1.0
        d1 = yy_n - 1.0
        d2 = zz_n - 1.0
        d3 = SQRT2 * xy_n
        d4 = SQRT2 * xz_n
        d5 = SQRT2 * yz_n
        frob = libdevice.sqrt(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3 + d4 * d4 + d5 * d5)
        inv_f = tl.where(pinned, 0.0, 1.0 / (frob + 1e-4))
        accs = _accum_feat(accs, d0 * inv_f, W1_SCALAR, OFF_HF + 0, W)
        accs = _accum_feat(accs, d1 * inv_f, W1_SCALAR, OFF_HF + 1, W)
        accs = _accum_feat(accs, d2 * inv_f, W1_SCALAR, OFF_HF + 2, W)
        accs = _accum_feat(accs, d3 * inv_f, W1_SCALAR, OFF_HF + 3, W)
        accs = _accum_feat(accs, d4 * inv_f, W1_SCALAR, OFF_HF + 4, W)
        accs = _accum_feat(accs, d5 * inv_f, W1_SCALAR, OFF_HF + 5, W)

    if HAS_RODRIGUES:
        tl.store(F_TORQUE + rows * 6 + 0, fg0, valid)
        tl.store(F_TORQUE + rows * 6 + 1, fg1, valid)
        tl.store(F_TORQUE + rows * 6 + 2, fg2, valid)
        tl.store(F_TORQUE + rows * 6 + 3, fp0, valid)
        tl.store(F_TORQUE + rows * 6 + 4, fp1, valid)
        tl.store(F_TORQUE + rows * 6 + 5, fp2, valid)

    x = [_silu(v).to(dtype) for v in accs]
    h = _linear(x, W2, B2, W, W, 0, W, BM, PREC)

    if HAS_KRYLOV_RES:
        krx = tl.where(free_v, tl.load(G_REM_ZEROED + rows * 3 + 0, valid, 0.0), 0.0) / g_rem_rms
        kry = tl.where(free_v, tl.load(G_REM_ZEROED + rows * 3 + 1, valid, 0.0), 0.0) / g_rem_rms
        krz = tl.where(free_v, tl.load(G_REM_ZEROED + rows * 3 + 2, valid, 0.0), 0.0) / g_rem_rms
        gn_kr = libdevice.sqrt(krx * krx + kry * kry + krz * krz)
        inv_gn = 1.0 / (1.0 + 0.1 * gn_kr)
        kr0, kr1, kr2 = krx * inv_gn, kry * inv_gn, krz * inv_gn

        prx = tl.where(free_v, tl.load(P_REM + rows * 3 + 0, valid, 0.0), 0.0) / p_rem_rms
        pry = tl.where(free_v, tl.load(P_REM + rows * 3 + 1, valid, 0.0), 0.0) / p_rem_rms
        prz = tl.where(free_v, tl.load(P_REM + rows * 3 + 2, valid, 0.0), 0.0) / p_rem_rms
        pn_kr = libdevice.sqrt(prx * prx + pry * pry + prz * prz)
        inv_pn = 1.0 / (1.0 + 0.1 * pn_kr)
        kr3, kr4, kr5 = prx * inv_pn, pry * inv_pn, prz * inv_pn

        tl.store(KR6_OUT + rows * 6 + 0, kr0, valid)
        tl.store(KR6_OUT + rows * 6 + 1, kr1, valid)
        tl.store(KR6_OUT + rows * 6 + 2, kr2, valid)
        tl.store(KR6_OUT + rows * 6 + 3, kr3, valid)
        tl.store(KR6_OUT + rows * 6 + 4, kr4, valid)
        tl.store(KR6_OUT + rows * 6 + 5, kr5, valid)

        h = _accum_feat(h, kr0, W_KR_ENC, 0, W)
        h = _accum_feat(h, kr1, W_KR_ENC, 1, W)
        h = _accum_feat(h, kr2, W_KR_ENC, 2, W)
        h = _accum_feat(h, kr3, W_KR_ENC, 3, W)
        h = _accum_feat(h, kr4, W_KR_ENC, 4, W)
        h = _accum_feat(h, kr5, W_KR_ENC, 5, W)

    if HAS_GEOM:
        rh0 = tl.load(R_HAT + rows * 3 + 0, valid, 0.0)
        rh1 = tl.load(R_HAT + rows * 3 + 1, valid, 0.0)
        rh2 = tl.load(R_HAT + rows * 3 + 2, valid, 0.0)
        lsig = tl.load(LOG_SIG_V + rows, valid, 0.0)
        h_b = ()
        for p in tl.static_range(0, W, 64):
            c_idx = p + tl.arange(0, min(64, W - p))
            h_b = h_b + (h[p // 64] + tl.load(B_GEOM_ENC + c_idx)[None, :],)
        h = _accum_feat(h_b, rh0, W_GEOM_ENC, 0, W)
        h = _accum_feat(h, rh1, W_GEOM_ENC, 1, W)
        h = _accum_feat(h, rh2, W_GEOM_ENC, 2, W)
        h = _accum_feat(h, lsig, W_GEOM_ENC, 3, W)

    _store(H_OUT, rows, h, W)
    _store(V_OUT, rows, _scale_shift(_normalize(h, W, EPS), GAMMA, BETA, W), W)


@triton.jit
def _mean_gather_rt(
    V_IN, NEIGHBORS, BLOCK_DEGREE, INV_DEGREE, pid, rows, W: tl.constexpr, PADDED,
    SENTINEL, UNROLL: tl.constexpr,
):
    """Runtime-stride variant of ``_mean_gather`` so all mesh sizes share one compiled Triton binary."""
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
def _mean_gather_stiff(
    V_IN, W_STIFF, NEIGHBORS, BLOCK_DEGREE, INV_DEGREE, pid, rows, W: tl.constexpr, PADDED,
    SENTINEL, UNROLL: tl.constexpr,
):
    """Single-pass unweighted + stiffness-weighted neighbor mean (zero extra V_IN loads)."""
    sums = ()
    wsums = ()
    for p in tl.static_range(0, W, 64):
        sums = sums + (tl.zeros((rows.shape[0], min(64, W - p)), tl.float32),)
        wsums = wsums + (tl.zeros((rows.shape[0], min(64, W - p)), tl.float32),)
    wden = tl.zeros((rows.shape[0],), tl.float32)
    deg_limit = tl.load(BLOCK_DEGREE + pid)
    for base in range(0, deg_limit, UNROLL):
        idx = ()
        ws = ()
        for i in tl.static_range(0, UNROLL):
            active = (rows * 0 + base + i) < deg_limit
            src = tl.load(NEIGHBORS + (base + i) * PADDED + rows, mask=active, other=SENTINEL)
            idx = idx + (src,)
            ws = ws + (tl.load(W_STIFF + src),)
        for i in tl.static_range(0, UNROLL):
            src = idx[i]
            wi = ws[i]
            wden += wi
            new_s = ()
            new_w = ()
            for p in tl.static_range(0, W, 64):
                v = tl.load(V_IN + src[:, None] * W + (p + tl.arange(0, min(64, W - p)))[None, :]).to(tl.float32)
                new_s = new_s + (sums[p // 64] + v,)
                new_w = new_w + (wsums[p // 64] + v * wi[:, None],)
            sums = new_s
            wsums = new_w
    inverse = tl.load(INV_DEGREE + rows)
    inv_wden = 1.0 / tl.maximum(wden * inverse, 1e-12)
    w_scale = inverse * inv_wden
    return [s * inverse[:, None] for s in sums], [ws * w_scale[:, None] for ws in wsums]


@triton.jit
def _residual_block_v2(
    V_IN, W_STIFF, NEIGHBORS, BLOCK_DEGREE, INV_DEGREE, H_IN, P, BP, PSTIFF, BSTIFF, W3, B3, W4, B4, pid, rows,
    W: tl.constexpr, PADDED, SENTINEL, UNROLL: tl.constexpr,
    EPS: tl.constexpr, MLP_CHUNKS: tl.constexpr, MLP_OUT: tl.constexpr, PREC: tl.constexpr,
    HAS_STIFF: tl.constexpr,
):
    dtype = W3.dtype.element_ty
    if HAS_STIFF:
        m, wm = _mean_gather_stiff(
            V_IN, W_STIFF, NEIGHBORS, BLOCK_DEGREE, INV_DEGREE, pid, rows, W, PADDED, SENTINEL, UNROLL,
        )
        x = [v.to(dtype) for v in m]
        wx = [v.to(dtype) for v in wm]
        accs = ()
        for p in tl.static_range(0, W, 64):
            c = p + tl.arange(0, min(64, W - p))
            accs = accs + (
                tl.load(H_IN + rows[:, None] * W + c[None, :]).to(tl.float32)
                + tl.load(BP + c)[None, :]
                + tl.load(BSTIFF + c)[None, :],
            )
        accs = _dot(x, P, accs, W, W, 0, W, PREC)
        accs = _dot(wx, PSTIFF, accs, W, W, 0, W, PREC)
    else:
        m = _mean_gather_rt(V_IN, NEIGHBORS, BLOCK_DEGREE, INV_DEGREE, pid, rows, W, PADDED, SENTINEL, UNROLL)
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
def mg_v2_graph_block(
    V_IN, W_STIFF, NEIGHBORS, BLOCK_DEGREE, INV_DEGREE, H_IN,
    P, BP, PSTIFF, BSTIFF, W3, B3, W4, B4,
    GAMMA_OUT, BETA_OUT, H_OUT, V_OUT,
    SKIP_W, SKIP_B, SKIP_OUT,
    ROT_W, ROT_B, SIGMA_C, LS_IN, OMEGA_C, TRIGID_C,
    N, PADDED, SENTINEL,
    W: tl.constexpr, UNROLL: tl.constexpr, BM: tl.constexpr,
    EPS: tl.constexpr, MLP_CHUNKS: tl.constexpr, MLP_OUT: tl.constexpr,
    HAS_STIFF: tl.constexpr, HAS_SKIP: tl.constexpr, HAS_RODRIGUES: tl.constexpr, PREC: tl.constexpr,
):
    """MeanGraphBlock (+ stiff_msg) + LayerNorm, folding coarse-skip and Rodrigues twist heads on last step."""
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    ha = _residual_block_v2(
        V_IN, W_STIFF, NEIGHBORS, BLOCK_DEGREE, INV_DEGREE, H_IN,
        P, BP, PSTIFF, BSTIFF, W3, B3, W4, B4, pid, rows,
        W, PADDED, SENTINEL, UNROLL, EPS, MLP_CHUNKS, MLP_OUT, PREC, HAS_STIFF,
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

    if HAS_RODRIGUES:
        col = tl.arange(0, 16)
        raw_tw = _linear([v.to(ROT_W.dtype.element_ty) for v in vn], ROT_W, ROT_B, 16, W, 0, 16, BM, PREC)[0]
        base_ls = (tl.load(LS_IN + 0) + tl.load(LS_IN + 1) + tl.load(LS_IN + 2)) / 3.0
        raw_s = tl.sum(tl.where(col[None, :] == 6, raw_tw, 0.0), 1)
        s_rigid = 2.0 + 6.0 * libdevice.tanh(raw_s / 6.0)
        step_rigid = libdevice.exp(tl.minimum(tl.maximum(base_ls + s_rigid, MIN_LOG_SCALE), LOG_025))
        sig_c = tl.load(SIGMA_C + rows, rows < N, 0.0)
        omega_scale = tl.minimum(step_rigid / tl.maximum(sig_c, 0.05), 0.25)

        omega_d = libdevice.tanh(raw_tw)
        tl.store(
            OMEGA_C + rows[:, None] * 3 + col[None, :],
            omega_scale[:, None] * omega_d,
            mask=(rows < N)[:, None] & (col < 3)[None, :],
        )
        t_col = col - 3
        tl.store(
            TRIGID_C + rows[:, None] * 3 + t_col[None, :],
            step_rigid[:, None] * omega_d,
            mask=(rows < N)[:, None] & (col >= 3)[None, :] & (col < 6)[None, :],
        )


@triton.jit
def mg_v2_restrict(
    V_SRC, R_NBR, R_BDEG, R_INVDEG, W_PROJ, B_PROJ, GAMMA_OUT, BETA_OUT, H_OUT, V_OUT,
    F_LOGH, W_COARSE, R_HAT, F_TORQUE, W_TORQUE, B_TORQUE, KR6, W_KR_TORQUE,
    NC, C_PADDED, F_PADDED,
    W: tl.constexpr, UNROLL: tl.constexpr,
    BM: tl.constexpr, EPS: tl.constexpr, PREC: tl.constexpr,
    HAS_STIFF: tl.constexpr, HAS_RODRIGUES: tl.constexpr, HAS_KRYLOV_RES: tl.constexpr,
):
    """Fused restriction + coarse stiffness weights + physical & Krylov-residual torque injection + norm1."""
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    valid = rows < NC
    m = _mean_gather_rt(V_SRC, R_NBR, R_BDEG, R_INVDEG, pid, rows, W, C_PADDED, F_PADDED, UNROLL)
    dtype = W_PROJ.dtype.element_ty
    h = _linear([v.to(dtype) for v in m], W_PROJ, B_PROJ, W, W, 0, W, BM, PREC)

    if HAS_STIFF or HAS_RODRIGUES or HAS_KRYLOV_RES:
        deg_limit = tl.load(R_BDEG + pid)
        inv_deg = tl.load(R_INVDEG + rows, valid, 0.0)
        flh_sum = tl.zeros((BM,), tl.float32)
        tgx = tl.zeros((BM,), tl.float32)
        tgy = tl.zeros((BM,), tl.float32)
        tgz = tl.zeros((BM,), tl.float32)
        tpx = tl.zeros((BM,), tl.float32)
        tpy = tl.zeros((BM,), tl.float32)
        tpz = tl.zeros((BM,), tl.float32)
        krgx = tl.zeros((BM,), tl.float32)
        krgy = tl.zeros((BM,), tl.float32)
        krgz = tl.zeros((BM,), tl.float32)
        krpx = tl.zeros((BM,), tl.float32)
        krpy = tl.zeros((BM,), tl.float32)
        krpz = tl.zeros((BM,), tl.float32)

        for slot in range(deg_limit):
            src = tl.load(R_NBR + slot * C_PADDED + rows)
            real = (src != F_PADDED) & valid
            if HAS_STIFF:
                flh_sum += tl.load(F_LOGH + src, real, 0.0)
            if HAS_RODRIGUES or HAS_KRYLOV_RES:
                rx = tl.load(R_HAT + src * 3 + 0, real, 0.0)
                ry = tl.load(R_HAT + src * 3 + 1, real, 0.0)
                rz = tl.load(R_HAT + src * 3 + 2, real, 0.0)
                if HAS_RODRIGUES:
                    gx = tl.load(F_TORQUE + src * 6 + 0, real, 0.0)
                    gy = tl.load(F_TORQUE + src * 6 + 1, real, 0.0)
                    gz = tl.load(F_TORQUE + src * 6 + 2, real, 0.0)
                    px = tl.load(F_TORQUE + src * 6 + 3, real, 0.0)
                    py = tl.load(F_TORQUE + src * 6 + 4, real, 0.0)
                    pz = tl.load(F_TORQUE + src * 6 + 5, real, 0.0)
                    tgx += ry * gz - rz * gy
                    tgy += rz * gx - rx * gz
                    tgz += rx * gy - ry * gx
                    tpx += ry * pz - rz * py
                    tpy += rz * px - rx * pz
                    tpz += rx * py - ry * px
                if HAS_KRYLOV_RES:
                    gx = tl.load(KR6 + src * 6 + 0, real, 0.0)
                    gy = tl.load(KR6 + src * 6 + 1, real, 0.0)
                    gz = tl.load(KR6 + src * 6 + 2, real, 0.0)
                    px = tl.load(KR6 + src * 6 + 3, real, 0.0)
                    py = tl.load(KR6 + src * 6 + 4, real, 0.0)
                    pz = tl.load(KR6 + src * 6 + 5, real, 0.0)
                    krgx += ry * gz - rz * gy
                    krgy += rz * gx - rx * gz
                    krgz += rx * gy - ry * gx
                    krpx += ry * pz - rz * py
                    krpy += rz * px - rx * pz
                    krpz += rx * py - ry * px

        if HAS_STIFF:
            w_c = libdevice.exp(0.5 * tl.minimum(tl.maximum(flh_sum * inv_deg, -10.0), 10.0))
            tl.store(W_COARSE + rows, w_c, valid)

        if HAS_RODRIGUES:
            h_b = ()
            for p in tl.static_range(0, W, 64):
                c_idx = p + tl.arange(0, min(64, W - p))
                h_b = h_b + (h[p // 64] + tl.load(B_TORQUE + c_idx)[None, :],)
            h = _accum_feat(h_b, tgx * inv_deg, W_TORQUE, 0, W)
            h = _accum_feat(h, tgy * inv_deg, W_TORQUE, 1, W)
            h = _accum_feat(h, tgz * inv_deg, W_TORQUE, 2, W)
            h = _accum_feat(h, tpx * inv_deg, W_TORQUE, 3, W)
            h = _accum_feat(h, tpy * inv_deg, W_TORQUE, 4, W)
            h = _accum_feat(h, tpz * inv_deg, W_TORQUE, 5, W)

        if HAS_KRYLOV_RES:
            h = _accum_feat(h, krgx * inv_deg, W_KR_TORQUE, 0, W)
            h = _accum_feat(h, krgy * inv_deg, W_KR_TORQUE, 1, W)
            h = _accum_feat(h, krgz * inv_deg, W_KR_TORQUE, 2, W)
            h = _accum_feat(h, krpx * inv_deg, W_KR_TORQUE, 3, W)
            h = _accum_feat(h, krpy * inv_deg, W_KR_TORQUE, 4, W)
            h = _accum_feat(h, krpz * inv_deg, W_KR_TORQUE, 5, W)

    _store(H_OUT, rows, h, W)
    _store(V_OUT, rows, _scale_shift(_normalize(h, W, EPS), GAMMA_OUT, BETA_OUT, W), W)


@triton.jit
def mg_v2_prolong(
    V_SRC, NEIGHBORS, BLOCK_DEGREE, INV_DEGREE, H_RES, W_PROJ, B_PROJ,
    R_HAT, LOG_SIG_V, W_GEOM_POST, B_GEOM_POST,
    GAMMA_OUT, BETA_OUT, H_OUT, V_OUT, N, PADDED, SENTINEL,
    W: tl.constexpr, UNROLL: tl.constexpr, BM: tl.constexpr,
    EPS: tl.constexpr, HAS_GEOM: tl.constexpr, PREC: tl.constexpr,
):
    """Smoothed prolongation + residual + optional ``geom_post_proj(geom_4)`` + post_block.norm1."""
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    valid = rows < N
    m = _mean_gather_rt(V_SRC, NEIGHBORS, BLOCK_DEGREE, INV_DEGREE, pid, rows, W, PADDED, SENTINEL, UNROLL)
    dtype = W_PROJ.dtype.element_ty
    h = _linear([v.to(dtype) for v in m], W_PROJ, B_PROJ, W, W, 0, W, BM, PREC)
    res = _load(H_RES, rows, W, valid, 0.0)
    summed = ()
    for i in tl.static_range(0, len(h)):
        summed = summed + (h[i] + res[i],)
    h = summed

    if HAS_GEOM:
        rh0 = tl.load(R_HAT + rows * 3 + 0, valid, 0.0)
        rh1 = tl.load(R_HAT + rows * 3 + 1, valid, 0.0)
        rh2 = tl.load(R_HAT + rows * 3 + 2, valid, 0.0)
        lsig = tl.load(LOG_SIG_V + rows, valid, 0.0)
        h_b = ()
        for p in tl.static_range(0, W, 64):
            c_idx = p + tl.arange(0, min(64, W - p))
            h_b = h_b + (h[p // 64] + tl.load(B_GEOM_POST + c_idx)[None, :],)
        h = _accum_feat(h_b, rh0, W_GEOM_POST, 0, W)
        h = _accum_feat(h, rh1, W_GEOM_POST, 1, W)
        h = _accum_feat(h, rh2, W_GEOM_POST, 2, W)
        h = _accum_feat(h, lsig, W_GEOM_POST, 3, W)

    _store(H_OUT, rows, h, W)
    _store(V_OUT, rows, _scale_shift(_normalize(h, W, EPS), GAMMA_OUT, BETA_OUT, W), W)


@triton.jit
def mg_v2_post_heads(
    V_IN, W_STIFF, NEIGHBORS, BLOCK_DEGREE, INV_DEGREE, H_IN,
    P, BP, PSTIFF, BSTIFF, W3, B3, W4, B4,
    D1, BD1, D2, BD2, LAT_W, LAT_B, MOM_W, MOM_B, JAC_W, JAC_B,
    LAT_IN, PIN, POOL, HEAD_OUT, LAT_OUT, N, PADDED, SENTINEL, OFFSET_MID, OFFSET_HALF,
    COND, WNORM, BNORM, F1_W, F1_B, F2_W, F2_B, F1_W2, F2_W2,
    W: tl.constexpr, UNROLL: tl.constexpr, BM: tl.constexpr,
    EPS: tl.constexpr, MLP_CHUNKS: tl.constexpr, MLP_OUT: tl.constexpr, HAS_BLOCK: tl.constexpr,
    HAS_STIFF: tl.constexpr, HAS_SECANT: tl.constexpr, HAS_JACOBI: tl.constexpr,
    PREC: tl.constexpr,
    HAS_FILM: tl.constexpr, COND_DIM: tl.constexpr, FILM_PREC: tl.constexpr, FILM_MODE: tl.constexpr,
):
    """Post-smoother (+ stiff_msg) + output_norm + SpectralFiLM + pool + direction/offset/momentum/jacobi/latent."""
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    if HAS_BLOCK:
        ha = _residual_block_v2(
            V_IN, W_STIFF, NEIGHBORS, BLOCK_DEGREE, INV_DEGREE, H_IN,
            P, BP, PSTIFF, BSTIFF, W3, B3, W4, B4, pid, rows,
            W, PADDED, SENTINEL, UNROLL, EPS, MLP_CHUNKS, MLP_OUT, PREC, HAS_STIFF,
        )
    else:
        ha = [v.to(tl.float32) for v in _load(H_IN, rows, W, rows < N, 0.0)]
    xn = _normalize(ha, W, EPS)
    dtype = D1.dtype.element_ty
    keep = (rows < N)[:, None]
    mom_acc = tl.full((BM,), tl.load(MOM_B) if HAS_SECANT else 0.0, tl.float32)
    jac_acc = tl.full((BM,), tl.load(JAC_B) if HAS_JACOBI else 0.0, tl.float32)

    if HAS_FILM:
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
            if HAS_SECANT:
                mom_acc += tl.sum(modulated * tl.load(MOM_W + c)[None, :], 1)
            if HAS_JACOBI:
                jac_acc += tl.sum(modulated * tl.load(JAC_W + c)[None, :], 1)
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
            tile = xn[p // 64]
            tl.atomic_add(POOL + c, (tl.sum(tl.where(keep, tile, 0.0), 0) * POOL_SCALE).to(tl.int64))
            if HAS_SECANT:
                mom_acc += tl.sum(tile * tl.load(MOM_W + c)[None, :], 1)
            if HAS_JACOBI:
                jac_acc += tl.sum(tile * tl.load(JAC_W + c)[None, :], 1)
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
    if HAS_SECANT:
        tl.store(HEAD_OUT + rows * 8 + 6, 0.95 * libdevice.tanh(mom_acc), rows < N)
    if HAS_JACOBI:
        tl.store(HEAD_OUT + rows * 8 + 7, 0.85 * _sigmoid(jac_acc), rows < N)

    gate = _sigmoid(gate_logit - 1.0)
    cand = libdevice.tanh(cand_logit)
    prev = tl.load(LAT_IN + rows[:, None] * 16 + dcol[None, :], keep, 0.0)
    pinned = tl.load(PIN + rows, rows < N, 1) != 0
    next_lat = tl.where(pinned[:, None], 0.0, (1.0 - gate) * prev + gate * cand)
    tl.store(LAT_OUT + rows[:, None] * 16 + dcol[None, :], next_lat, mask=keep)


@triton.jit
def mg_v2_finish(
    POOL, HEAD_OUT, LS_IN, TRUE_RAW, LG_OUT, LU, PIN, HESS, SUMS,
    CDIR, OMEGA_C, TRIGID_C, R_PHYS, F2C,
    S1, BS1, S2, BS2, UPDATE, LS_NEW, CONTACT_CD, N, NPARTS, MAX_LOG_SCALE,
    W: tl.constexpr, PARTS: tl.constexpr, ROWS: tl.constexpr,
    HAS_SKIP: tl.constexpr, COARSE_LOCAL_SCALE: tl.constexpr,
    HAS_RODRIGUES: tl.constexpr, HAS_SECANT: tl.constexpr, HAS_JACOBI: tl.constexpr,
    HAS_CONTACT_CD: tl.constexpr = False,
):
    """Global scale head + per-vertex offset + coarse skip + exact Rodrigues rigid_dx + Jacobi + secant momentum."""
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

    g_gate = 1.0
    if HAS_RODRIGUES or HAS_SECANT:
        part = tl.arange(0, PARTS)
        pm = part < NPARTS
        g_sq_sum = tl.sum(tl.load(SUMS + 3 + 3 * PARTS + part, pm, 0.0), 0)
        g_norm = libdevice.sqrt(tl.maximum(g_sq_sum, 0.0))
        g_gate = g_norm / (g_norm + 1e-12)

    gl0 = tl.sum(tl.where(col == 0, global_ls, 0.0), 0)
    gl1 = tl.sum(tl.where(col == 1, global_ls, 0.0), 0)
    gl2 = tl.sum(tl.where(col == 2, global_ls, 0.0), 0)
    exp_gl0, exp_gl1, exp_gl2 = libdevice.exp(gl0), libdevice.exp(gl1), libdevice.exp(gl2)

    rows = pid * ROWS + tl.arange(0, ROWS)
    valid = rows < N
    free = valid & (tl.load(PIN + rows, valid, 1) == 0)

    d0 = tl.load(HEAD_OUT + rows * 8 + 0, valid, 0.0)
    d1 = tl.load(HEAD_OUT + rows * 8 + 1, valid, 0.0)
    d2 = tl.load(HEAD_OUT + rows * 8 + 2, valid, 0.0)
    o0 = tl.load(HEAD_OUT + rows * 8 + 3, valid, 0.0)
    o1 = tl.load(HEAD_OUT + rows * 8 + 4, valid, 0.0)
    o2 = tl.load(HEAD_OUT + rows * 8 + 5, valid, 0.0)

    e0 = libdevice.exp(tl.minimum(tl.maximum(gl0 + o0, MIN_LOG_SCALE), MAX_LOG_SCALE))
    e1 = libdevice.exp(tl.minimum(tl.maximum(gl1 + o1, MIN_LOG_SCALE), MAX_LOG_SCALE))
    e2 = libdevice.exp(tl.minimum(tl.maximum(gl2 + o2, MIN_LOG_SCALE), MAX_LOG_SCALE))
    ux, uy, uz = e0 * d0, e1 * d1, e2 * d2

    if HAS_SKIP or HAS_RODRIGUES:
        cid = tl.load(F2C + rows, valid, 0)
    if HAS_SKIP:
        c0 = tl.load(CDIR + cid * 3 + 0, valid, 0.0)
        c1 = tl.load(CDIR + cid * 3 + 1, valid, 0.0)
        c2 = tl.load(CDIR + cid * 3 + 2, valid, 0.0)
        if COARSE_LOCAL_SCALE:
            ux += e0 * c0
            uy += e1 * c1
            uz += e2 * c2
        else:
            ux += exp_gl0 * c0
            uy += exp_gl1 * c1
            uz += exp_gl2 * c2

    if HAS_RODRIGUES:
        wx = tl.load(OMEGA_C + cid * 3 + 0, valid, 0.0)
        wy = tl.load(OMEGA_C + cid * 3 + 1, valid, 0.0)
        wz = tl.load(OMEGA_C + cid * 3 + 2, valid, 0.0)
        tx = tl.load(TRIGID_C + cid * 3 + 0, valid, 0.0)
        ty = tl.load(TRIGID_C + cid * 3 + 1, valid, 0.0)
        tz = tl.load(TRIGID_C + cid * 3 + 2, valid, 0.0)
        rx = tl.load(R_PHYS + rows * 3 + 0, valid, 0.0)
        ry = tl.load(R_PHYS + rows * 3 + 1, valid, 0.0)
        rz = tl.load(R_PHYS + rows * 3 + 2, valid, 0.0)

        th2 = wx * wx + wy * wy + wz * wz
        th = libdevice.sqrt(tl.maximum(th2, 1e-24))
        small = th2 < 1e-6
        a_r = tl.where(small, 1.0 - th2 / 6.0 + (th2 * th2) / 120.0, libdevice.sin(th) / th)
        b_r = tl.where(small, 0.5 - th2 / 24.0 + (th2 * th2) / 720.0, (1.0 - libdevice.cos(th)) / tl.maximum(th2, 1e-24))
        wxr_x = wy * rz - wz * ry
        wxr_y = wz * rx - wx * rz
        wxr_z = wx * ry - wy * rx
        wwxr_x = wy * wxr_z - wz * wxr_y
        wwxr_y = wz * wxr_x - wx * wxr_z
        wwxr_z = wx * wxr_y - wy * wxr_x
        rdx = tl.where(free, tx + a_r * wxr_x + b_r * wwxr_x, 0.0)
        rdy = tl.where(free, ty + a_r * wxr_y + b_r * wwxr_y, 0.0)
        rdz = tl.where(free, tz + a_r * wxr_z + b_r * wwxr_z, 0.0)
        rg = g_gate
        if HAS_CONTACT_CD:
            rg = tl.where(tl.load(CONTACT_CD) > 0, 0.0, rg)
        ux += rg * rdx
        uy += rg * rdy
        uz += rg * rdz

    tgx = tl.load(TRUE_RAW + rows * 3 + 0, valid, 0.0)
    tgy = tl.load(TRUE_RAW + rows * 3 + 1, valid, 0.0)
    tgz = tl.load(TRUE_RAW + rows * 3 + 2, valid, 0.0)

    if HAS_JACOBI:
        jw = tl.load(HEAD_OUT + rows * 8 + 7, valid, 0.0)
        a = tl.load(HESS + rows * 6 + 0, valid, 0.0)
        b = tl.load(HESS + rows * 6 + 1, valid, 0.0)
        c = tl.load(HESS + rows * 6 + 2, valid, 0.0)
        d = tl.load(HESS + rows * 6 + 3, valid, 0.0)
        e = tl.load(HESS + rows * 6 + 4, valid, 0.0)
        f = tl.load(HESS + rows * 6 + 5, valid, 0.0)
        pjx, pjy, pjz = _solve_sym3x3_blocks_inline(a, b, c, d, e, f, tgx, tgy, tgz, 1e-9, 1e-4)
        ux -= jw * tl.where(free, pjx, 0.0)
        uy -= jw * tl.where(free, pjy, 0.0)
        uz -= jw * tl.where(free, pjz, 0.0)

    if HAS_SECANT:
        beta = tl.load(HEAD_OUT + rows * 8 + 6, valid, 0.0) * g_gate
        if HAS_CONTACT_CD:
            beta = tl.where(tl.load(CONTACT_CD) > 0, 0.0, beta)
        sx = tl.where(free, tl.load(LU + rows * 3 + 0, valid, 0.0), 0.0)
        sy = tl.where(free, tl.load(LU + rows * 3 + 1, valid, 0.0), 0.0)
        sz = tl.where(free, tl.load(LU + rows * 3 + 2, valid, 0.0), 0.0)
        ux += beta * sx
        uy += beta * sy
        uz += beta * sz

    tl.store(UPDATE + rows * 3 + 0, ux, valid)
    tl.store(UPDATE + rows * 3 + 1, uy, valid)
    tl.store(UPDATE + rows * 3 + 2, uz, valid)
    tl.store(LG_OUT + rows * 3 + 0, tgx, valid)
    tl.store(LG_OUT + rows * 3 + 1, tgy, valid)
    tl.store(LG_OUT + rows * 3 + 2, tgz, valid)
