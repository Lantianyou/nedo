"""Fused Triton JIT kernels for strictly O(N + E) 2-level 6-DOF SA-AMG Preconditioned L-BFGS.

All kernels are pure float64 on-device operations with zero host synchronizations, zero dynamic
allocations, zero cuSOLVER calls inside PCG, and 100% CUDA-Graph capture safety.
"""
from __future__ import annotations

import triton
import triton.language as tl

from .common import MIN_LOG_SCALE
from .v2_kernels import _eigh3x3_f64

LN2 = tl.constexpr(0.6931471805599453)


@triton.jit
def sa_eigh3x3_sym_kernel(MAT33, EVALS, EVECS, M, ROWS: tl.constexpr):
    """Batched exact float64 3x3 symmetric eigendecomposition in registers (zero cuSOLVER, 1 kernel!)."""
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    valid = rows < M
    base = rows * 9
    a00 = tl.load(MAT33 + base + 0, valid, 0.0)
    a01 = 0.5 * (tl.load(MAT33 + base + 1, valid, 0.0) + tl.load(MAT33 + base + 3, valid, 0.0))
    a02 = 0.5 * (tl.load(MAT33 + base + 2, valid, 0.0) + tl.load(MAT33 + base + 6, valid, 0.0))
    a11 = tl.load(MAT33 + base + 4, valid, 0.0)
    a12 = 0.5 * (tl.load(MAT33 + base + 5, valid, 0.0) + tl.load(MAT33 + base + 7, valid, 0.0))
    a22 = tl.load(MAT33 + base + 8, valid, 0.0)

    e0, e1, e2, v00, v10, v20, v01, v11, v21, v02, v12, v22 = _eigh3x3_f64(a00, a11, a22, a01, a02, a12)

    tl.store(EVALS + rows * 3 + 0, e0, valid)
    tl.store(EVALS + rows * 3 + 1, e1, valid)
    tl.store(EVALS + rows * 3 + 2, e2, valid)
    tl.store(EVECS + base + 0, v00, valid)
    tl.store(EVECS + base + 1, v01, valid)
    tl.store(EVECS + base + 2, v02, valid)
    tl.store(EVECS + base + 3, v10, valid)
    tl.store(EVECS + base + 4, v11, valid)
    tl.store(EVECS + base + 5, v12, valid)
    tl.store(EVECS + base + 6, v20, valid)
    tl.store(EVECS + base + 7, v21, valid)
    tl.store(EVECS + base + 8, v22, valid)


@triton.jit
def sa_planar_normal_kernel(
    POS, SA_NBR, SA_EID, SA_BDEG, IN_CLIQUE, HAS_NORMAL_OUT, N_REST_OUT,
    N, F_PAD, E_SENT, BM: tl.constexpr,
):
    """Zero-allocation vertex-centric planar edge-span detection in float64 registers."""
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    valid = rows < N
    deg_limit = tl.load(SA_BDEG + pid)

    px = tl.load(POS + rows * 3 + 0, valid, 0.0).to(tl.float64)
    py = tl.load(POS + rows * 3 + 1, valid, 0.0).to(tl.float64)
    pz = tl.load(POS + rows * 3 + 2, valid, 0.0).to(tl.float64)

    c00 = tl.zeros((BM,), tl.float64)
    c11 = tl.zeros((BM,), tl.float64)
    c22 = tl.zeros((BM,), tl.float64)
    c01 = tl.zeros((BM,), tl.float64)
    c02 = tl.zeros((BM,), tl.float64)
    c12 = tl.zeros((BM,), tl.float64)

    for slot in range(deg_limit):
        nbr = tl.load(SA_NBR + slot * F_PAD + rows)
        eid = tl.load(SA_EID + slot * F_PAD + rows)
        real = valid & (eid != E_SENT)
        nx = tl.load(POS + nbr * 3 + 0, real, 0.0).to(tl.float64)
        ny = tl.load(POS + nbr * 3 + 1, real, 0.0).to(tl.float64)
        nz = tl.load(POS + nbr * 3 + 2, real, 0.0).to(tl.float64)
        dx = nx - px
        dy = ny - py
        dz = nz - pz
        inv_l = 1.0 / tl.maximum(tl.sqrt(dx * dx + dy * dy + dz * dz), 1e-12)
        ux = tl.where(real, dx * inv_l, 0.0)
        uy = tl.where(real, dy * inv_l, 0.0)
        uz = tl.where(real, dz * inv_l, 0.0)
        c00 += ux * ux
        c11 += uy * uy
        c22 += uz * uz
        c01 += ux * uy
        c02 += ux * uz
        c12 += uy * uz

    e0, e1, e2, v00, v10, v20, _v01, _v11, _v21, _v02, _v12, _v22 = _eigh3x3_f64(c00, c11, c22, c01, c02, c12)
    in_clq = tl.load(IN_CLIQUE + rows, valid, 0) != 0
    is_planar = valid & (~in_clq) & (e2 > 1e-6) & (e1 > 0.05 * e2) & (e0 < 1e-4 * e2)
    tl.store(HAS_NORMAL_OUT + rows, is_planar.to(tl.uint8), valid)
    tl.store(N_REST_OUT + rows * 3 + 0, tl.where(is_planar, v00, 0.0), valid)
    tl.store(N_REST_OUT + rows * 3 + 1, tl.where(is_planar, v10, 0.0), valid)
    tl.store(N_REST_OUT + rows * 3 + 2, tl.where(is_planar, v20, 0.0), valid)


# ---------------------------------------------------------------------------
# 1. Exact Float64 3x3 Symmetric Matrix Helpers (in registers)
# ---------------------------------------------------------------------------


@triton.jit
def _spd_safeguard_sym6(a00, a11, a22, a01, a02, a12):
    """Strictly O(3)-equivariant closed-form Descartes PSD safeguard for symmetric 3x3 blocks."""
    i1 = a00 + a11 + a22
    i2 = (a00 * a11 - a01 * a01) + (a00 * a22 - a02 * a02) + (a11 * a22 - a12 * a12)
    i3 = (
        a00 * (a11 * a22 - a12 * a12)
        - a01 * (a01 * a22 - a12 * a02)
        + a02 * (a01 * a12 - a11 * a02)
    )
    ok = (i1 >= 0.0) & (i2 >= 0.0) & (i3 >= 0.0)
    iso = tl.maximum(i1 / 3.0, 0.0)
    return (
        tl.where(ok, a00, iso),
        tl.where(ok, a11, iso),
        tl.where(ok, a22, iso),
        tl.where(ok, a01, 0.0),
        tl.where(ok, a02, 0.0),
        tl.where(ok, a12, 0.0),
    )


@triton.jit
def _inv_sym3x3(a00, a11, a22, a01, a02, a12):
    """Closed-form symmetric 3x3 matrix inverse matching ``_inv3x3_batch``."""
    c00 = a11 * a22 - a12 * a12
    c01 = a02 * a12 - a01 * a22
    c02 = a01 * a12 - a02 * a11
    c11 = a00 * a22 - a02 * a02
    c12 = a01 * a02 - a00 * a12
    c22 = a00 * a11 - a01 * a01
    det = a00 * c00 + a01 * c01 + a02 * c02
    inv_det = 1.0 / tl.maximum(det, 1e-30)
    return c00 * inv_det, c11 * inv_det, c22 * inv_det, c01 * inv_det, c02 * inv_det, c12 * inv_det


@triton.jit
def _mv_sym3x3(m00, m11, m22, m01, m02, m12, x0, x1, x2):
    return (
        m00 * x0 + m01 * x1 + m02 * x2,
        m01 * x0 + m11 * x1 + m12 * x2,
        m02 * x0 + m12 * x1 + m22 * x2,
    )


@triton.jit
def _add_block66_atomic(
    A_BLK, blk_idx, mask,
    w00, w11, w22, w01, w02, w12,
    ux, uy, uz, vx, vy, vz,
    sign,
):
    """Accumulate ``sign * B_u^T W B_v`` (6x6) into ``A_BLK[blk_idx, :, :]`` via float64 atomics.

    ``B_u = [I_3, -[r_u]_x]``, ``B_v = [I_3, -[r_v]_x]``:
      (0:3, 0:3) = W
      (0:3, 3:6) = -W [r_v]_x   (col 0: W@(0,vz,-vy), col 1: W@(-vz,0,vx), col 2: W@(vy,-vx,0))
      (3:6, 0:3) = [r_u]_x W = (-W [r_u]_x)^T
      (3:6, 3:6) = -[r_u]_x W [r_v]_x = ([r_u]_x)^T W (-[r_v]_x)
    """
    base = blk_idx * 36
    sw00, sw11, sw22 = sign * w00, sign * w11, sign * w22
    sw01, sw02, sw12 = sign * w01, sign * w02, sign * w12

    # Top-left 3x3 = sign * W
    tl.atomic_add(A_BLK + base + 0 * 6 + 0, sw00, mask=mask)
    tl.atomic_add(A_BLK + base + 0 * 6 + 1, sw01, mask=mask)
    tl.atomic_add(A_BLK + base + 0 * 6 + 2, sw02, mask=mask)
    tl.atomic_add(A_BLK + base + 1 * 6 + 0, sw01, mask=mask)
    tl.atomic_add(A_BLK + base + 1 * 6 + 1, sw11, mask=mask)
    tl.atomic_add(A_BLK + base + 1 * 6 + 2, sw12, mask=mask)
    tl.atomic_add(A_BLK + base + 2 * 6 + 0, sw02, mask=mask)
    tl.atomic_add(A_BLK + base + 2 * 6 + 1, sw12, mask=mask)
    tl.atomic_add(A_BLK + base + 2 * 6 + 2, sw22, mask=mask)

    # Top-right 3x3 = sign * (-W [r_v]_x): cols of -[r_v]_x are (0,-vz,vy), (vz,0,-vx), (-vy,vx,0)
    p0x, p0y, p0z = _mv_sym3x3(sw00, sw11, sw22, sw01, sw02, sw12, 0.0, -vz, vy)
    p1x, p1y, p1z = _mv_sym3x3(sw00, sw11, sw22, sw01, sw02, sw12, vz, 0.0, -vx)
    p2x, p2y, p2z = _mv_sym3x3(sw00, sw11, sw22, sw01, sw02, sw12, -vy, vx, 0.0)
    tl.atomic_add(A_BLK + base + 0 * 6 + 3, p0x, mask=mask)
    tl.atomic_add(A_BLK + base + 0 * 6 + 4, p1x, mask=mask)
    tl.atomic_add(A_BLK + base + 0 * 6 + 5, p2x, mask=mask)
    tl.atomic_add(A_BLK + base + 1 * 6 + 3, p0y, mask=mask)
    tl.atomic_add(A_BLK + base + 1 * 6 + 4, p1y, mask=mask)
    tl.atomic_add(A_BLK + base + 1 * 6 + 5, p2y, mask=mask)
    tl.atomic_add(A_BLK + base + 2 * 6 + 3, p0z, mask=mask)
    tl.atomic_add(A_BLK + base + 2 * 6 + 4, p1z, mask=mask)
    tl.atomic_add(A_BLK + base + 2 * 6 + 5, p2z, mask=mask)

    # Bottom-left 3x3 = sign * ([r_u]_x W) = (-sign * W [r_u]_x)^T
    q0x, q0y, q0z = _mv_sym3x3(sw00, sw11, sw22, sw01, sw02, sw12, 0.0, -uz, uy)
    q1x, q1y, q1z = _mv_sym3x3(sw00, sw11, sw22, sw01, sw02, sw12, uz, 0.0, -ux)
    q2x, q2y, q2z = _mv_sym3x3(sw00, sw11, sw22, sw01, sw02, sw12, -uy, ux, 0.0)
    tl.atomic_add(A_BLK + base + 3 * 6 + 0, q0x, mask=mask)
    tl.atomic_add(A_BLK + base + 3 * 6 + 1, q0y, mask=mask)
    tl.atomic_add(A_BLK + base + 3 * 6 + 2, q0z, mask=mask)
    tl.atomic_add(A_BLK + base + 4 * 6 + 0, q1x, mask=mask)
    tl.atomic_add(A_BLK + base + 4 * 6 + 1, q1y, mask=mask)
    tl.atomic_add(A_BLK + base + 4 * 6 + 2, q1z, mask=mask)
    tl.atomic_add(A_BLK + base + 5 * 6 + 0, q2x, mask=mask)
    tl.atomic_add(A_BLK + base + 5 * 6 + 1, q2y, mask=mask)
    tl.atomic_add(A_BLK + base + 5 * 6 + 2, q2z, mask=mask)

    # Bottom-right 3x3 = [r_u]_x @ [p0, p1, p2]
    # ([r_u]_x @ v) = (uy*vz - uz*vy, uz*vx - ux*vz, ux*vy - uy*vx)
    tl.atomic_add(A_BLK + base + 3 * 6 + 3, uy * p0z - uz * p0y, mask=mask)
    tl.atomic_add(A_BLK + base + 3 * 6 + 4, uy * p1z - uz * p1y, mask=mask)
    tl.atomic_add(A_BLK + base + 3 * 6 + 5, uy * p2z - uz * p2y, mask=mask)
    tl.atomic_add(A_BLK + base + 4 * 6 + 3, uz * p0x - ux * p0z, mask=mask)
    tl.atomic_add(A_BLK + base + 4 * 6 + 4, uz * p1x - ux * p1z, mask=mask)
    tl.atomic_add(A_BLK + base + 4 * 6 + 5, uz * p2x - ux * p2z, mask=mask)
    tl.atomic_add(A_BLK + base + 5 * 6 + 3, ux * p0y - uy * p0x, mask=mask)
    tl.atomic_add(A_BLK + base + 5 * 6 + 4, ux * p1y - uy * p1x, mask=mask)
    tl.atomic_add(A_BLK + base + 5 * 6 + 5, ux * p2y - uy * p2x, mask=mask)


# ---------------------------------------------------------------------------
# 2. Surrogate + Operator Setup Kernels
# ---------------------------------------------------------------------------


@triton.jit
def sa_surr_vert_kernel(
    HESS6, INERT, K_REST_TR, IN_CLIQUE, HAS_NORMAL, K33_ADJ6, PIN,
    K_CONTACT6, K_EL6, K_EL_C, K_INV6, K_TR_MAX_PARTS, H_TR_MAX_PARTS, H_TR_MIN_PARTS,
    IS_CONTACT_U8, CA_PARTS, PIN_PARTS, PLANAR_PARTS,
    N, CONTACT_MULT,
    ROWS: tl.constexpr, HAS_JOINTS: tl.constexpr, ANY_PLANAR: tl.constexpr, HAS_CLIQUES: tl.constexpr,
    PCG_F32: tl.constexpr = False,
):
    """Per-vertex SPD safeguard, contact capping, planar barrier detection, and ``k_inv6``."""
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    valid = rows < N

    m_d = tl.maximum(tl.load(INERT + rows, valid, 1.0).to(tl.float64), 1e-12)
    h00 = tl.load(HESS6 + rows * 6 + 0, valid, 0.0).to(tl.float64)
    h11 = tl.load(HESS6 + rows * 6 + 1, valid, 0.0).to(tl.float64)
    h22 = tl.load(HESS6 + rows * 6 + 2, valid, 0.0).to(tl.float64)
    h01 = tl.load(HESS6 + rows * 6 + 3, valid, 0.0).to(tl.float64)
    h02 = tl.load(HESS6 + rows * 6 + 4, valid, 0.0).to(tl.float64)
    h12 = tl.load(HESS6 + rows * 6 + 5, valid, 0.0).to(tl.float64)

    k00, k11, k22, k01, k02, k12 = _spd_safeguard_sym6(h00 - m_d, h11 - m_d, h22 - m_d, h01, h02, h12)
    k_tr = tl.maximum((k00 + k11 + k22) / 3.0, 0.0)

    if HAS_JOINTS:
        a00 = tl.load(K33_ADJ6 + rows * 6 + 0, valid, 0.0)
        a11 = tl.load(K33_ADJ6 + rows * 6 + 1, valid, 0.0)
        a22 = tl.load(K33_ADJ6 + rows * 6 + 2, valid, 0.0)
        a01 = tl.load(K33_ADJ6 + rows * 6 + 3, valid, 0.0)
        a02 = tl.load(K33_ADJ6 + rows * 6 + 4, valid, 0.0)
        a12 = tl.load(K33_ADJ6 + rows * 6 + 5, valid, 0.0)
    else:
        a00, a11, a22, a01, a02, a12 = k00, k11, k22, k01, k02, k12

    if HAS_CLIQUES:
        in_clq = valid & (tl.load(IN_CLIQUE + rows, valid, 0) != 0)
        non_clq_f = tl.where(in_clq, 0.0, 1.0)
    else:
        in_clq = valid & False
        non_clq_f = 1.0

    n00, n11, n22, n01, n02, n12 = _spd_safeguard_sym6(
        a00 * non_clq_f, a11 * non_clq_f, a22 * non_clq_f,
        a01 * non_clq_f, a02 * non_clq_f, a12 * non_clq_f,
    )
    k_el_tr = tl.maximum((n00 + n11 + n22) / 3.0, 0.0)
    k_rest = tl.load(K_REST_TR + rows, valid, 1.0)
    k_cap = CONTACT_MULT * k_rest

    is_contact = valid & (k_el_tr > k_cap)
    cap_ratio = tl.where(is_contact, k_cap / tl.maximum(k_el_tr, 1e-12), 1.0)
    e00, e11, e22 = n00 * cap_ratio, n11 * cap_ratio, n22 * cap_ratio
    e01, e02, e12 = n01 * cap_ratio, n02 * cap_ratio, n12 * cap_ratio
    k_el_c = k_el_tr * cap_ratio

    c00, c11, c22 = n00 - e00, n11 - e11, n22 - e22
    c01, c02, c12 = n01 - e01, n02 - e02, n12 - e12

    ca_hard = is_contact
    ca_planar = tl.zeros((ROWS,), tl.int1)
    if ANY_PLANAR:
        has_n = valid & (tl.load(HAS_NORMAL + rows, valid, 0) != 0)
        tr_k = tl.maximum(n00 + n11 + n22, 1e-12)
        frob2 = n00 * n00 + n11 * n11 + n22 * n22 + 2.0 * (n01 * n01 + n02 * n02 + n12 * n12)
        rank1_spike = (frob2 > 0.58 * tr_k * tr_k) & (tr_k > 15.0 * m_d)
        trace_spike = k_el_tr > 1.10 * k_rest
        ca_planar = has_n & (trace_spike | rank1_spike)

    if HAS_CLIQUES:
        clq_contact = in_clq & (k_tr > k_cap)
        cap_clq = tl.where(clq_contact, k_cap / tl.maximum(k_tr, 1e-12), 1.0)
        clq_fac = tl.where(in_clq, 1.0 - cap_clq, 0.0)
        c00 = c00 + k00 * clq_fac
        c11 = c11 + k11 * clq_fac
        c22 = c22 + k22 * clq_fac
        c01 = c01 + k01 * clq_fac
        c02 = c02 + k02 * clq_fac
        c12 = c12 + k12 * clq_fac
        ca_hard = ca_hard | clq_contact

    PTYPE: tl.constexpr = tl.float32 if PCG_F32 else tl.float64
    tl.store(K_CONTACT6 + rows * 6 + 0, c00.to(PTYPE), valid)
    tl.store(K_CONTACT6 + rows * 6 + 1, c11.to(PTYPE), valid)
    tl.store(K_CONTACT6 + rows * 6 + 2, c22.to(PTYPE), valid)
    tl.store(K_CONTACT6 + rows * 6 + 3, c01.to(PTYPE), valid)
    tl.store(K_CONTACT6 + rows * 6 + 4, c02.to(PTYPE), valid)
    tl.store(K_CONTACT6 + rows * 6 + 5, c12.to(PTYPE), valid)

    if ANY_PLANAR:
        tl.store(K_EL6 + rows * 6 + 0, e00, valid)
        tl.store(K_EL6 + rows * 6 + 1, e11, valid)
        tl.store(K_EL6 + rows * 6 + 2, e22, valid)
        tl.store(K_EL6 + rows * 6 + 3, e01, valid)
        tl.store(K_EL6 + rows * 6 + 4, e02, valid)
        tl.store(K_EL6 + rows * 6 + 5, e12, valid)
        tl.store(IS_CONTACT_U8 + rows, is_contact.to(tl.uint8), valid)
        tl.store(K_TR_MAX_PARTS + pid, tl.max(tl.where(valid, k_tr, 0.0), 0))
    else:
        reg = tl.maximum(1e-5 * k_el_c, 1e-12)
        i00, i11, i22, i01, i02, i12 = _inv_sym3x3(e00 + reg, e11 + reg, e22 + reg, e01, e02, e12)
        tl.store(K_EL_C + rows, k_el_c, valid)
        tl.store(K_INV6 + rows * 6 + 0, i00, valid)
        tl.store(K_INV6 + rows * 6 + 1, i11, valid)
        tl.store(K_INV6 + rows * 6 + 2, i22, valid)
        tl.store(K_INV6 + rows * 6 + 3, i01, valid)
        tl.store(K_INV6 + rows * 6 + 4, i02, valid)
        tl.store(K_INV6 + rows * 6 + 5, i12, valid)

    # Bit 0 = hard contact (50x rest cap / clique), Bit 1 = planar 1.10x barrier (gated on ~secant_f32_lim)
    ca_hard_any = (tl.sum(ca_hard.to(tl.int32), 0) > 0).to(tl.uint8)
    ca_planar_any = (tl.sum(ca_planar.to(tl.int32), 0) > 0).to(tl.uint8)
    tl.store(CA_PARTS + pid, ca_hard_any | (ca_planar_any << 1))
    is_pin = valid & (tl.load(PIN + rows, valid, 0) != 0)
    pin_any = (tl.sum(is_pin.to(tl.int32), 0) > 0).to(tl.uint8)
    tl.store(PIN_PARTS + pid, pin_any)
    free_v = valid & (~is_pin)
    h_tr_diag = tl.maximum((tl.abs(h00) + tl.abs(h11) + tl.abs(h22)) / 3.0, 1e-12)
    tl.store(H_TR_MAX_PARTS + pid, tl.max(tl.where(free_v, h_tr_diag, 0.0), 0))
    tl.store(H_TR_MIN_PARTS + pid, tl.min(tl.where(free_v, h_tr_diag, 1e30), 0))
    if ANY_PLANAR:
        has_n_any = (tl.sum((valid & (tl.load(HAS_NORMAL + rows, valid, 0) != 0)).to(tl.int32), 0) > 0).to(tl.uint8)
    else:
        has_n_any = tl.zeros((), tl.uint8)
    tl.store(PLANAR_PARTS + pid, has_n_any)


@triton.jit
def sa_surr_planar_delock_kernel(
    K_EL6, INERT, HAS_NORMAL, IS_JOINT_U8, IN_CLIQUE_U8, IS_CONTACT_U8, K_TR_MAX_PARTS, BLEND_META,
    K_EL_C, K_INV6, N_LIVE_OUT, V_SHELL_OUT, N, NPARTS, SHELL_ALPHA, SHELL_BETA, SHELL_MIN_RATIO, SHELL_L1_RATIO,
    PARTS: tl.constexpr, ROWS: tl.constexpr,
):
    """Thin-shell live normal extraction, shell mask, optional GN normal de-locking, and ``k_inv6``."""
    p = tl.arange(0, PARTS)
    pm = p < NPARTS
    k_scene_max = tl.max(tl.load(K_TR_MAX_PARTS + p, pm, 0.0), 0)

    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    valid = rows < N

    e00 = tl.load(K_EL6 + rows * 6 + 0, valid, 0.0)
    e11 = tl.load(K_EL6 + rows * 6 + 1, valid, 0.0)
    e22 = tl.load(K_EL6 + rows * 6 + 2, valid, 0.0)
    e01 = tl.load(K_EL6 + rows * 6 + 3, valid, 0.0)
    e02 = tl.load(K_EL6 + rows * 6 + 4, valid, 0.0)
    e12 = tl.load(K_EL6 + rows * 6 + 5, valid, 0.0)
    m_d = tl.maximum(tl.load(INERT + rows, valid, 1.0).to(tl.float64), 1e-12)

    l0_raw, l1_raw, _l2, v0x, v0y, v0z, _v1x, _v1y, _v1z, _v2x, _v2y, _v2z = _eigh3x3_f64(
        e00, e11, e22, e01, e02, e12,
    )
    l0 = tl.maximum(l0_raw, 0.0)
    l1 = tl.maximum(l1_raw, 0.0)
    has_n = valid & (tl.load(HAS_NORMAL + rows, valid, 0) != 0)
    is_jv = valid & (tl.load(IS_JOINT_U8 + rows, valid, 0) != 0)
    is_clq = valid & (tl.load(IN_CLIQUE_U8 + rows, valid, 0) != 0)
    is_ct = valid & (tl.load(IS_CONTACT_U8 + rows, valid, 0) != 0)
    v_shell = has_n & (~is_jv) & (~is_clq) & (~is_ct) & (l1 > 1.05 * l0) & (l1 > SHELL_L1_RATIO * m_d)
    tl.store(N_LIVE_OUT + rows * 3 + 0, v0x, valid)
    tl.store(N_LIVE_OUT + rows * 3 + 1, v0y, valid)
    tl.store(N_LIVE_OUT + rows * 3 + 2, v0z, valid)
    tl.store(V_SHELL_OUT + rows, v_shell.to(tl.uint8), valid)

    any_pin_d = tl.load(BLEND_META + 0) > 0.5
    eff_alpha = tl.where(any_pin_d, SHELL_ALPHA, tl.minimum(SHELL_ALPHA, 0.07))
    do_alpha = eff_alpha < 1.0
    sm = do_alpha & has_n & (~is_jv) & (~is_ct) & (l1 > 1.05 * l0) & (l0 > SHELL_MIN_RATIO * m_d)
    l0_floor = tl.minimum(l0, SHELL_BETA * k_scene_max)
    l0_new = tl.where(sm, tl.maximum(eff_alpha * l0, l0_floor), l0)
    dl = l0 - l0_new

    f00 = e00 - dl * v0x * v0x
    f11 = e11 - dl * v0y * v0y
    f22 = e22 - dl * v0z * v0z
    f01 = e01 - dl * v0x * v0y
    f02 = e02 - dl * v0x * v0z
    f12 = e12 - dl * v0y * v0z

    k_el_c = tl.maximum((f00 + f11 + f22) / 3.0, 0.0)
    reg = tl.where(sm, tl.maximum(1e-5 * l0_new, 1e-12), tl.maximum(1e-5 * k_el_c, 1e-12))
    i00, i11, i22, i01, i02, i12 = _inv_sym3x3(f00 + reg, f11 + reg, f22 + reg, f01, f02, f12)

    tl.store(K_EL_C + rows, k_el_c, valid)
    tl.store(K_INV6 + rows * 6 + 0, i00, valid)
    tl.store(K_INV6 + rows * 6 + 1, i11, valid)
    tl.store(K_INV6 + rows * 6 + 2, i22, valid)
    tl.store(K_INV6 + rows * 6 + 3, i01, valid)
    tl.store(K_INV6 + rows * 6 + 4, i02, valid)
    tl.store(K_INV6 + rows * 6 + 5, i12, valid)


@triton.jit
def sa_branch_decide_kernel(
    CA_PARTS, PIN_PARTS, PLANAR_PARTS, H_TR_MAX_PARTS, H_TR_MIN_PARTS,
    KSCALAR, KMETA, KSTEP_STAT, GREM_SQ_PARTS, VALID, EXT_IN,
    STEP_IN_FRAME, CONTACT_COOLDOWN, SURR_VALID, BLEND_META,
    FLAG_RUN_GNN, FLAG_RUN_KRYLOV, FLAG_RUN_SA, FLAG_REBUILD_SURR,
    NPARTS, SURR_INTERVAL,
    M: tl.constexpr, M_PAD: tl.constexpr, PARTS: tl.constexpr,
    HAS_CONSERVE: tl.constexpr, HAS_INERT: tl.constexpr, ALLOW_GNN_SKIP: tl.constexpr,
):
    """Single-block GPU branch coordinator for top-level CUDA-Graph conditional nodes (wp.capture_if).

    Updates ``STEP_IN_FRAME``, ``CONTACT_COOLDOWN``, and ``SURR_VALID`` exactly once per iteration
    and writes 4 int32[1] flags: ``FLAG_RUN_GNN``, ``FLAG_RUN_KRYLOV``, ``FLAG_RUN_SA``, ``FLAG_REBUILD_SURR``.
    """
    p = tl.arange(0, PARTS)
    pm = p < NPARTS

    is_fb = tl.load(KSCALAR + 0) > 0.5
    cur_step = tl.load(STEP_IN_FRAME)
    next_step = tl.where(is_fb, tl.zeros((), tl.int64), cur_step + 1)
    tl.store(STEP_IN_FRAME, next_step)

    h_tr_max = tl.max(tl.load(H_TR_MAX_PARTS + p, pm, 0.0), 0)
    h_tr_min = tl.maximum(tl.min(tl.load(H_TR_MIN_PARTS + p, pm, 1e30), 0), 1e-12)
    secant_f32_lim = (h_tr_max / h_tr_min) > 1e7

    ca_bits = tl.load(CA_PARTS + p, pm, 0).to(tl.int32)
    ca_now = (tl.sum(ca_bits & 1, 0) > 0) | ((tl.sum((ca_bits >> 1) & 1, 0) > 0) & (~secant_f32_lim))
    cd_prev = tl.load(CONTACT_COOLDOWN)
    cd_next = tl.where(ca_now, tl.full((), 60, tl.int64), tl.maximum(cd_prev - 1, 0))
    tl.store(CONTACT_COOLDOWN, cd_next)
    ca_eff = cd_next > 0

    any_pin = tl.sum(tl.load(PIN_PARTS + p, pm, 0).to(tl.int32), 0) > 0
    if HAS_CONSERVE and HAS_INERT:
        ext_any = (tl.load(EXT_IN + 0) != 0) | (tl.load(EXT_IN + 1) != 0) | (tl.load(EXT_IN + 2) != 0)
    else:
        ext_any = False
    contact_active = ca_eff | ((~any_pin) & ext_any)

    slots = tl.arange(0, M_PAD)
    sm = slots < M
    v_sum = tl.sum((tl.load(VALID + slots, sm, 0) != 0).to(tl.int32), 0)
    g_sy_asym = tl.load(KMETA + 0)
    g_sq_d = tl.sum(tl.load(KSTEP_STAT + 3 * PARTS + p, pm, 0.0), 0)
    g_rem_sq_d = tl.sum(tl.load(GREM_SQ_PARTS + p, pm, 0.0), 0)
    exact_polish = (
        (v_sum >= 2)
        & (g_sy_asym < 1e-2)
        & (g_rem_sq_d < 1e-4 * g_sq_d)
        & (g_sq_d > 1e-24)
        & (~secant_f32_lim)
    )
    use_krylov = contact_active | exact_polish

    run_sa = ~use_krylov
    run_gnn = use_krylov | (not ALLOW_GNN_SKIP)
    surr_ok = tl.load(SURR_VALID) != 0
    is_due = (next_step == 0) | ((next_step % SURR_INTERVAL) == 0)
    need_surr = run_sa & ((~surr_ok) | is_due | ca_now)
    next_surr_valid = tl.where(run_sa, tl.where(need_surr, 1, surr_ok.to(tl.int32)), 0)
    tl.store(SURR_VALID, next_surr_valid)

    any_planar_dyn = tl.sum(tl.load(PLANAR_PARTS + p, pm, 0).to(tl.int32), 0) > 0
    use_gal_eff = (tl.load(KMETA + 4) > 0.5) & (~any_planar_dyn) & (~secant_f32_lim)

    tl.store(BLEND_META + 0, any_pin.to(tl.float64))
    tl.store(BLEND_META + 5, ca_eff.to(tl.float64))
    tl.store(BLEND_META + 6, use_gal_eff.to(tl.float64))
    tl.store(BLEND_META + 7, secant_f32_lim.to(tl.float64))
    tl.store(BLEND_META + 8, any_planar_dyn.to(tl.float64))
    tl.store(FLAG_RUN_GNN, run_gnn.to(tl.int32))
    tl.store(FLAG_RUN_KRYLOV, use_krylov.to(tl.int32))
    tl.store(FLAG_RUN_SA, run_sa.to(tl.int32))
    tl.store(FLAG_REBUILD_SURR, need_surr.to(tl.int32))

@triton.jit
def sa_surr_edge_raw_kernel(
    U_E, V_E, K_INV6, W_RAW6, W_TR, E, ROWS: tl.constexpr,
):
    """Per-edge 3x3 harmonic mean ``w_raw = inv(k_inv[u] + k_inv[v])``."""
    pid = tl.program_id(0)
    e = pid * ROWS + tl.arange(0, ROWS)
    valid = e < E
    u = tl.load(U_E + e, valid, 0)
    v = tl.load(V_E + e, valid, 0)
    s00 = tl.load(K_INV6 + u * 6 + 0, valid, 1.0) + tl.load(K_INV6 + v * 6 + 0, valid, 1.0)
    s11 = tl.load(K_INV6 + u * 6 + 1, valid, 1.0) + tl.load(K_INV6 + v * 6 + 1, valid, 1.0)
    s22 = tl.load(K_INV6 + u * 6 + 2, valid, 1.0) + tl.load(K_INV6 + v * 6 + 2, valid, 1.0)
    s01 = tl.load(K_INV6 + u * 6 + 3, valid, 0.0) + tl.load(K_INV6 + v * 6 + 3, valid, 0.0)
    s02 = tl.load(K_INV6 + u * 6 + 4, valid, 0.0) + tl.load(K_INV6 + v * 6 + 4, valid, 0.0)
    s12 = tl.load(K_INV6 + u * 6 + 5, valid, 0.0) + tl.load(K_INV6 + v * 6 + 5, valid, 0.0)
    w00, w11, w22, w01, w02, w12 = _inv_sym3x3(s00, s11, s22, s01, s02, s12)
    w_tr = tl.maximum((w00 + w11 + w22) / 3.0, 0.0)
    tl.store(W_RAW6 + e * 6 + 0, w00, valid)
    tl.store(W_RAW6 + e * 6 + 1, w11, valid)
    tl.store(W_RAW6 + e * 6 + 2, w22, valid)
    tl.store(W_RAW6 + e * 6 + 3, w01, valid)
    tl.store(W_RAW6 + e * 6 + 4, w02, valid)
    tl.store(W_RAW6 + e * 6 + 5, w12, valid)
    tl.store(W_TR + e, w_tr, valid)


@triton.jit
def sa_surr_vert_deg_kernel(
    SA_EID, SA_BDEG, W_TR, K_EL_C, S_VERT, N, E_SENT, F_PAD, SCALE_GAMMA, BM: tl.constexpr,
):
    """Zero-atomic vertex-centric degree sum ``deg_w`` and harmonic scaling ``s_vert``."""
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    valid = rows < N
    deg_limit = tl.load(SA_BDEG + pid)
    deg_w = tl.zeros((BM,), tl.float64)
    for slot in range(deg_limit):
        eid = tl.load(SA_EID + slot * F_PAD + rows)
        real = valid & (eid != E_SENT)
        deg_w += tl.load(W_TR + eid, real, 0.0)
    k_el_c = tl.load(K_EL_C + rows, valid, 0.0)
    s_v = (SCALE_GAMMA * k_el_c) / tl.maximum(deg_w, 1e-12)
    tl.store(S_VERT + rows, s_v, valid)


@triton.jit
def sa_rlive_sum_kernel(
    POS, F2C, BLOCK_CMASK, CM_SUM, N, C_CNT, BM: tl.constexpr,
):
    """Accumulate per-cluster ``(count, sum_x, sum_y, sum_z)`` in float64 using ``BLOCK_CMASK``."""
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    valid = rows < N
    cid = tl.load(F2C + rows, valid, -1)
    px = tl.load(POS + rows * 3 + 0, valid, 0.0).to(tl.float64)
    py = tl.load(POS + rows * 3 + 1, valid, 0.0).to(tl.float64)
    pz = tl.load(POS + rows * 3 + 2, valid, 0.0).to(tl.float64)
    cmask = tl.load(BLOCK_CMASK + pid)
    for c in range(C_CNT):
        if ((cmask >> (c % 31)) & 1) != 0:
            mc = valid & (cid == c)
            cb = c * 4
            tl.atomic_add(CM_SUM + cb + 0, tl.sum(mc.to(tl.float64), 0))
            tl.atomic_add(CM_SUM + cb + 1, tl.sum(tl.where(mc, px, 0.0), 0))
            tl.atomic_add(CM_SUM + cb + 2, tl.sum(tl.where(mc, py, 0.0), 0))
            tl.atomic_add(CM_SUM + cb + 3, tl.sum(tl.where(mc, pz, 0.0), 0))


@triton.jit
def sa_rlive_sub_kernel(POS, F2C, CM_SUM, R_LIVE, N, ROWS: tl.constexpr):
    """Compute ``R_LIVE[i] = POS[i] - cm[F2C[i]]`` in float64."""
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    valid = rows < N
    cid = tl.load(F2C + rows, valid, 0)
    inv_cnt = 1.0 / tl.maximum(tl.load(CM_SUM + cid * 4 + 0, valid, 1.0), 1.0)
    mx = tl.load(CM_SUM + cid * 4 + 1, valid, 0.0) * inv_cnt
    my = tl.load(CM_SUM + cid * 4 + 2, valid, 0.0) * inv_cnt
    mz = tl.load(CM_SUM + cid * 4 + 3, valid, 0.0) * inv_cnt
    px = tl.load(POS + rows * 3 + 0, valid, 0.0).to(tl.float64)
    py = tl.load(POS + rows * 3 + 1, valid, 0.0).to(tl.float64)
    pz = tl.load(POS + rows * 3 + 2, valid, 0.0).to(tl.float64)
    tl.store(R_LIVE + rows * 3 + 0, px - mx, valid)
    tl.store(R_LIVE + rows * 3 + 1, py - my, valid)
    tl.store(R_LIVE + rows * 3 + 2, pz - mz, valid)


@triton.jit
def sa_surr_edge_scale_ac_kernel(
    U_E, V_E, W_RAW6, S_VERT, W_E6, R_LIVE, PIN, F2C, EDGE_SAME_CMASK, A_BLK,
    POS_REF, N_REST, N_LIVE, V_SHELL_U8, BLEND_META,
    E, C_CNT, BETA_N, BETA_T, ROWS: tl.constexpr, PCG_F32: tl.constexpr = False,
    EDGE_DELOCK: tl.constexpr = False,
):
    """Scale ``w_e = w_raw * min(s_u, s_v, 1)``, apply co-rotational edge-aligned shell de-locking, and accumulate ``A_BLK``.

    Edges are sorted by ``(cu != cv, cu)`` once at topology build time so intra-cluster blocks reduce
    the 6 unique symmetric rotation entries in-block (~256x fewer global double atomics).
    """
    pid = tl.program_id(0)
    e = pid * ROWS + tl.arange(0, ROWS)
    valid = e < E
    u = tl.load(U_E + e, valid, 0)
    v = tl.load(V_E + e, valid, 0)
    su = tl.load(S_VERT + u, valid, 1.0)
    sv = tl.load(S_VERT + v, valid, 1.0)
    sc = tl.minimum(tl.minimum(su, sv), 1.0)

    w00 = tl.load(W_RAW6 + e * 6 + 0, valid, 0.0) * sc
    w11 = tl.load(W_RAW6 + e * 6 + 1, valid, 0.0) * sc
    w22 = tl.load(W_RAW6 + e * 6 + 2, valid, 0.0) * sc
    w01 = tl.load(W_RAW6 + e * 6 + 3, valid, 0.0) * sc
    w02 = tl.load(W_RAW6 + e * 6 + 4, valid, 0.0) * sc
    w12 = tl.load(W_RAW6 + e * 6 + 5, valid, 0.0) * sc

    if EDGE_DELOCK:
        any_pin_ed = tl.load(BLEND_META + 0) > 0.5
        vs_u = tl.load(V_SHELL_U8 + u, valid, 0) != 0
        vs_v = tl.load(V_SHELL_U8 + v, valid, 0) != 0
        xu = tl.load(POS_REF + u * 3 + 0, valid, 0.0).to(tl.float64)
        yu = tl.load(POS_REF + u * 3 + 1, valid, 0.0).to(tl.float64)
        zu = tl.load(POS_REF + u * 3 + 2, valid, 0.0).to(tl.float64)
        xv = tl.load(POS_REF + v * 3 + 0, valid, 0.0).to(tl.float64)
        yv = tl.load(POS_REF + v * 3 + 1, valid, 0.0).to(tl.float64)
        zv = tl.load(POS_REF + v * 3 + 2, valid, 0.0).to(tl.float64)
        dx = xv - xu
        dy = yv - yu
        dz = zv - zu
        d_len = tl.sqrt(dx * dx + dy * dy + dz * dz)
        ok_e = valid & any_pin_ed & vs_u & vs_v & (d_len > 1e-12)
        inv_dl = 1.0 / tl.maximum(d_len, 1e-12)
        ehx, ehy, ehz = dx * inv_dl, dy * inv_dl, dz * inv_dl

        nux = tl.load(N_LIVE + u * 3 + 0, valid, 0.0)
        nuy = tl.load(N_LIVE + u * 3 + 1, valid, 0.0)
        nuz = tl.load(N_LIVE + u * 3 + 2, valid, 0.0)
        nvx = tl.load(N_LIVE + v * 3 + 0, valid, 0.0)
        nvy = tl.load(N_LIVE + v * 3 + 1, valid, 0.0)
        nvz = tl.load(N_LIVE + v * 3 + 2, valid, 0.0)
        nsg = tl.where((nux * nvx + nuy * nvy + nuz * nvz) < 0.0, -1.0, 1.0)
        nmx, nmy, nmz = nux + nsg * nvx, nuy + nsg * nvy, nuz + nsg * nvz
        inv_nm = 1.0 / tl.maximum(tl.sqrt(nmx * nmx + nmy * nmy + nmz * nmz), 1e-12)
        nmx, nmy, nmz = nmx * inv_nm, nmy * inv_nm, nmz * inv_nm

        rux = tl.load(N_REST + u * 3 + 0, valid, 0.0)
        ruy = tl.load(N_REST + u * 3 + 1, valid, 0.0)
        ruz = tl.load(N_REST + u * 3 + 2, valid, 0.0)
        rvx = tl.load(N_REST + v * 3 + 0, valid, 0.0)
        rvy = tl.load(N_REST + v * 3 + 1, valid, 0.0)
        rvz = tl.load(N_REST + v * 3 + 2, valid, 0.0)
        rsg = tl.where((rux * rvx + ruy * rvy + ruz * rvz) < 0.0, -1.0, 1.0)
        rmx, rmy, rmz = rux + rsg * rvx, ruy + rsg * rvy, ruz + rsg * rvz
        inv_rm = 1.0 / tl.maximum(tl.sqrt(rmx * rmx + rmy * rmy + rmz * rmz), 1e-12)
        rmx, rmy, rmz = rmx * inv_rm, rmy * inv_rm, rmz * inv_rm

        eh_dot_n = ehx * nmx + ehy * nmy + ehz * nmz
        is_live = tl.abs(eh_dot_n) < 0.03
        rdot = rmx * nmx + rmy * nmy + rmz * nmz
        bsg = tl.where(rdot < 0.0, -1.0, 1.0)
        bx, by, bz = bsg * nmx, bsg * nmy, bsg * nmz
        nd = tl.minimum(tl.abs(rdot), 1.0)
        kx = rmy * bz - rmz * by
        ky = rmz * bx - rmx * bz
        kz = rmx * by - rmy * bx
        kvx = ky * ehz - kz * ehy
        kvy = kz * ehx - kx * ehz
        kvz = kx * ehy - ky * ehx
        kkvx = ky * kvz - kz * kvy
        kkvy = kz * kvx - kx * kvz
        kkvz = kx * kvy - ky * kvx
        inv_1c = 1.0 / tl.maximum(1.0 + nd, 1e-6)
        erx = ehx + kvx + kkvx * inv_1c
        ery = ehy + kvy + kkvy * inv_1c
        erz = ehz + kvz + kkvz * inv_1c
        inv_er = 1.0 / tl.maximum(tl.sqrt(erx * erx + ery * ery + erz * erz), 1e-12)
        erx, ery, erz = erx * inv_er, ery * inv_er, erz * inv_er

        e1x = tl.where(is_live, ehx, erx)
        e1y = tl.where(is_live, ehy, ery)
        e1z = tl.where(is_live, ehz, erz)
        e1n = e1x * nmx + e1y * nmy + e1z * nmz
        e1x = e1x - e1n * nmx
        e1y = e1y - e1n * nmy
        e1z = e1z - e1n * nmz
        inv_e1 = 1.0 / tl.maximum(tl.sqrt(e1x * e1x + e1y * e1y + e1z * e1z), 1e-12)
        e1x, e1y, e1z = e1x * inv_e1, e1y * inv_e1, e1z * inv_e1

        e2x = nmy * e1z - nmz * e1y
        e2y = nmz * e1x - nmx * e1z
        e2z = nmx * e1y - nmy * e1x
        inv_e2 = 1.0 / tl.maximum(tl.sqrt(e2x * e2x + e2y * e2y + e2z * e2z), 1e-12)
        e2x, e2y, e2z = e2x * inv_e2, e2y * inv_e2, e2z * inv_e2

        q1x, q1y, q1z = _mv_sym3x3(w00, w11, w22, w01, w02, w12, e1x, e1y, e1z)
        q2x, q2y, q2z = _mv_sym3x3(w00, w11, w22, w01, w02, w12, e2x, e2y, e2z)
        qnx, qny, qnz = _mv_sym3x3(w00, w11, w22, w01, w02, w12, nmx, nmy, nmz)
        a1 = tl.maximum(e1x * q1x + e1y * q1y + e1z * q1z, 0.0)
        a2 = tl.maximum(e2x * q2x + e2y * q2y + e2z * q2z, 0.0)
        an = tl.maximum(nmx * qnx + nmy * qny + nmz * qnz, 0.0)

        trust = tl.where(is_live, 1.0, tl.minimum(tl.maximum((nd - 0.15) / 0.40, 0.0), 1.0))
        ebt = BETA_T * trust + 1.0 * (1.0 - trust)
        ebn = BETA_N * trust + 0.07 * (1.0 - trust)
        s2 = ebt * a2
        sn = ebn * an

        p00 = a1 * e1x * e1x + s2 * e2x * e2x + sn * nmx * nmx
        p11 = a1 * e1y * e1y + s2 * e2y * e2y + sn * nmy * nmy
        p22 = a1 * e1z * e1z + s2 * e2z * e2z + sn * nmz * nmz
        p01 = a1 * e1x * e1y + s2 * e2x * e2y + sn * nmx * nmy
        p02 = a1 * e1x * e1z + s2 * e2x * e2z + sn * nmx * nmz
        p12 = a1 * e1y * e1z + s2 * e2y * e2z + sn * nmy * nmz

        tr_old = tl.maximum(w00 + w11 + w22, 0.0)
        tr_new = tl.maximum(p00 + p11 + p22, 1e-12)
        r_sc = tl.minimum(tr_old / tr_new, 3.0)
        w00 = tl.where(ok_e, p00 * r_sc, w00)
        w11 = tl.where(ok_e, p11 * r_sc, w11)
        w22 = tl.where(ok_e, p22 * r_sc, w22)
        w01 = tl.where(ok_e, p01 * r_sc, w01)
        w02 = tl.where(ok_e, p02 * r_sc, w02)
        w12 = tl.where(ok_e, p12 * r_sc, w12)

    PTYPE: tl.constexpr = tl.float32 if PCG_F32 else tl.float64
    tl.store(W_E6 + e * 6 + 0, w00.to(PTYPE), valid)
    tl.store(W_E6 + e * 6 + 1, w11.to(PTYPE), valid)
    tl.store(W_E6 + e * 6 + 2, w22.to(PTYPE), valid)
    tl.store(W_E6 + e * 6 + 3, w01.to(PTYPE), valid)
    tl.store(W_E6 + e * 6 + 4, w02.to(PTYPE), valid)
    tl.store(W_E6 + e * 6 + 5, w12.to(PTYPE), valid)

    free_u = valid & (tl.load(PIN + u, valid, 1) == 0)
    free_v = valid & (tl.load(PIN + v, valid, 1) == 0)
    cu = tl.load(F2C + u, valid, 0)
    cv = tl.load(F2C + v, valid, 0)

    ux = tl.load(R_LIVE + u * 3 + 0, valid, 0.0)
    uy = tl.load(R_LIVE + u * 3 + 1, valid, 0.0)
    uz = tl.load(R_LIVE + u * 3 + 2, valid, 0.0)
    vx = tl.load(R_LIVE + v * 3 + 0, valid, 0.0)
    vy = tl.load(R_LIVE + v * 3 + 1, valid, 0.0)
    vz = tl.load(R_LIVE + v * 3 + 2, valid, 0.0)

    same_both = free_u & free_v & (cu == cv)
    ecmask = tl.load(EDGE_SAME_CMASK + pid)
    if ecmask != 0:
        # Intra-cluster free edges (~95% of edges): translation cancels identically; symmetric 3x3 RR block.
        dx, dy, dz = ux - vx, uy - vy, uz - vz
        p0x, p0y, p0z = _mv_sym3x3(w00, w11, w22, w01, w02, w12, 0.0, -dz, dy)
        p1x, p1y, p1z = _mv_sym3x3(w00, w11, w22, w01, w02, w12, dz, 0.0, -dx)
        p2x, p2y, p2z = _mv_sym3x3(w00, w11, w22, w01, w02, w12, -dy, dx, 0.0)
        m33 = dy * p0z - dz * p0y
        m34 = dy * p1z - dz * p1y
        m35 = dy * p2z - dz * p2y
        m44 = dz * p1x - dx * p1z
        m45 = dz * p2x - dx * p2z
        m55 = dx * p2y - dy * p2x
        for c in range(C_CNT):
            if ((ecmask >> (c % 31)) & 1) != 0:
                mc = same_both & (cu == c)
                s33 = tl.sum(tl.where(mc, m33, 0.0), 0)
                s34 = tl.sum(tl.where(mc, m34, 0.0), 0)
                s35 = tl.sum(tl.where(mc, m35, 0.0), 0)
                s44 = tl.sum(tl.where(mc, m44, 0.0), 0)
                s45 = tl.sum(tl.where(mc, m45, 0.0), 0)
                s55 = tl.sum(tl.where(mc, m55, 0.0), 0)
                b_c = (c * C_CNT + c) * 36
                tl.atomic_add(A_BLK + b_c + 21, s33)
                tl.atomic_add(A_BLK + b_c + 22, s34)
                tl.atomic_add(A_BLK + b_c + 23, s35)
                tl.atomic_add(A_BLK + b_c + 27, s34)
                tl.atomic_add(A_BLK + b_c + 28, s44)
                tl.atomic_add(A_BLK + b_c + 29, s45)
                tl.atomic_add(A_BLK + b_c + 33, s35)
                tl.atomic_add(A_BLK + b_c + 34, s45)
                tl.atomic_add(A_BLK + b_c + 35, s55)

    # General path for cross-cluster or boundary-pinned edges (~5% of edges; skipped entirely on pure-interior blocks)
    need_u = free_u & (~same_both)
    need_v = free_v & (~same_both)
    if tl.sum((need_u | need_v).to(tl.int32), 0) > 0:
        need_uv = free_u & free_v & (~same_both)
        _add_block66_atomic(A_BLK, cu * C_CNT + cu, need_u, w00, w11, w22, w01, w02, w12, ux, uy, uz, ux, uy, uz, 1.0)
        _add_block66_atomic(A_BLK, cv * C_CNT + cv, need_v, w00, w11, w22, w01, w02, w12, vx, vy, vz, vx, vy, vz, 1.0)
        _add_block66_atomic(A_BLK, cu * C_CNT + cv, need_uv, w00, w11, w22, w01, w02, w12, ux, uy, uz, vx, vy, vz, -1.0)
        _add_block66_atomic(A_BLK, cv * C_CNT + cu, need_uv, w00, w11, w22, w01, w02, w12, vx, vy, vz, ux, uy, uz, -1.0)


@triton.jit
def sa_surr_dv_inv_ac_diag_kernel(
    SA_EID, SA_BDEG, W_E6, INERT, K_CONTACT6, DV_EXTRA6, IN_CLIQUE, HAS_NORMAL, IS_JOINT_U8,
    R_LIVE, PIN, F2C, BLOCK_CMASK, D_V_INV6, D_SOFT, A_BLK, N, E_SENT, F_PAD, C_CNT,
    BM: tl.constexpr, HAS_EXTRA_DV: tl.constexpr, HAS_DSOFT: tl.constexpr, PCG_F32: tl.constexpr = False,
):
    """Assemble exact 3x3 vertex diagonal inverse ``D_v_inv6`` + block-reduced mass/contact ``A_c`` diag."""
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    valid = rows < N
    deg_limit = tl.load(SA_BDEG + pid)

    m_d = tl.maximum(tl.load(INERT + rows, valid, 1.0).to(tl.float64), 1e-12)
    c00 = tl.load(K_CONTACT6 + rows * 6 + 0, valid, 0.0).to(tl.float64)
    c11 = tl.load(K_CONTACT6 + rows * 6 + 1, valid, 0.0).to(tl.float64)
    c22 = tl.load(K_CONTACT6 + rows * 6 + 2, valid, 0.0).to(tl.float64)
    c01 = tl.load(K_CONTACT6 + rows * 6 + 3, valid, 0.0).to(tl.float64)
    c02 = tl.load(K_CONTACT6 + rows * 6 + 4, valid, 0.0).to(tl.float64)
    c12 = tl.load(K_CONTACT6 + rows * 6 + 5, valid, 0.0).to(tl.float64)

    mc00, mc11, mc22 = m_d + c00, m_d + c11, m_d + c22
    d00, d11, d22, d01, d02, d12 = mc00, mc11, mc22, c01, c02, c12

    for slot in range(deg_limit):
        eid = tl.load(SA_EID + slot * F_PAD + rows)
        real = valid & (eid != E_SENT)
        d00 += tl.load(W_E6 + eid * 6 + 0, real, 0.0).to(tl.float64)
        d11 += tl.load(W_E6 + eid * 6 + 1, real, 0.0).to(tl.float64)
        d22 += tl.load(W_E6 + eid * 6 + 2, real, 0.0).to(tl.float64)
        d01 += tl.load(W_E6 + eid * 6 + 3, real, 0.0).to(tl.float64)
        d02 += tl.load(W_E6 + eid * 6 + 4, real, 0.0).to(tl.float64)
        d12 += tl.load(W_E6 + eid * 6 + 5, real, 0.0).to(tl.float64)

    if HAS_EXTRA_DV:
        d00 += tl.load(DV_EXTRA6 + rows * 6 + 0, valid, 0.0)
        d11 += tl.load(DV_EXTRA6 + rows * 6 + 1, valid, 0.0)
        d22 += tl.load(DV_EXTRA6 + rows * 6 + 2, valid, 0.0)
        d01 += tl.load(DV_EXTRA6 + rows * 6 + 3, valid, 0.0)
        d02 += tl.load(DV_EXTRA6 + rows * 6 + 4, valid, 0.0)
        d12 += tl.load(DV_EXTRA6 + rows * 6 + 5, valid, 0.0)

    d_tr = tl.maximum((d00 + d11 + d22) / 3.0, 1e-12)
    reg = 1e-6 * d_tr
    i00, i11, i22, i01, i02, i12 = _inv_sym3x3(d00 + reg, d11 + reg, d22 + reg, d01, d02, d12)
    PTYPE: tl.constexpr = tl.float32 if PCG_F32 else tl.float64
    tl.store(D_V_INV6 + rows * 6 + 0, i00.to(PTYPE), valid)
    tl.store(D_V_INV6 + rows * 6 + 1, i11.to(PTYPE), valid)
    tl.store(D_V_INV6 + rows * 6 + 2, i22.to(PTYPE), valid)
    tl.store(D_V_INV6 + rows * 6 + 3, i01.to(PTYPE), valid)
    tl.store(D_V_INV6 + rows * 6 + 4, i02.to(PTYPE), valid)
    tl.store(D_V_INV6 + rows * 6 + 5, i12.to(PTYPE), valid)

    if HAS_DSOFT:
        e0_d, e1_d, _e2_d, _v0x, _v0y, _v0z, _v1x, _v1y, _v1z, _v2x, _v2y, _v2z = _eigh3x3_f64(
            d00, d11, d22, d01, d02, d12,
        )
        has_n_d = valid & (tl.load(HAS_NORMAL + rows, valid, 0) != 0)
        is_jv_d = valid & (tl.load(IS_JOINT_U8 + rows, valid, 0) != 0)
        in_clq_d = valid & (tl.load(IN_CLIQUE + rows, valid, 0) != 0)
        e0_c = tl.maximum(e0_d, m_d)
        soft_shell = has_n_d & (~is_jv_d) & (~in_clq_d) & (e1_d > 5.0 * e0_c)
        d_soft = tl.where(soft_shell, e0_c, 0.0)
        tl.store(D_SOFT + rows, d_soft, valid)

    # Diagonal mass + contact contribution to A_c: B_i^T (M_i I + K_contact_i) B_i (block-reduced via BLOCK_CMASK)
    free = valid & (tl.load(PIN + rows, valid, 1) == 0)
    cid = tl.load(F2C + rows, valid, -1)
    rx = tl.load(R_LIVE + rows * 3 + 0, free, 0.0)
    ry = tl.load(R_LIVE + rows * 3 + 1, free, 0.0)
    rz = tl.load(R_LIVE + rows * 3 + 2, free, 0.0)
    p0x, p0y, p0z = _mv_sym3x3(mc00, mc11, mc22, c01, c02, c12, 0.0, -rz, ry)
    p1x, p1y, p1z = _mv_sym3x3(mc00, mc11, mc22, c01, c02, c12, rz, 0.0, -rx)
    p2x, p2y, p2z = _mv_sym3x3(mc00, mc11, mc22, c01, c02, c12, -ry, rx, 0.0)
    r33 = ry * p0z - rz * p0y
    r34 = ry * p1z - rz * p1y
    r35 = ry * p2z - rz * p2y
    r44 = rz * p1x - rx * p1z
    r45 = rz * p2x - rx * p2z
    r55 = rx * p2y - ry * p2x

    cmask = tl.load(BLOCK_CMASK + pid)
    for c in range(C_CNT):
        if ((cmask >> (c % 31)) & 1) != 0:
            mc = free & (cid == c)
            s00 = tl.sum(tl.where(mc, mc00, 0.0), 0)
            s11 = tl.sum(tl.where(mc, mc11, 0.0), 0)
            s22 = tl.sum(tl.where(mc, mc22, 0.0), 0)
            s01 = tl.sum(tl.where(mc, c01, 0.0), 0)
            s02 = tl.sum(tl.where(mc, c02, 0.0), 0)
            s12 = tl.sum(tl.where(mc, c12, 0.0), 0)
            t03 = tl.sum(tl.where(mc, p0x, 0.0), 0)
            t04 = tl.sum(tl.where(mc, p1x, 0.0), 0)
            t05 = tl.sum(tl.where(mc, p2x, 0.0), 0)
            t13 = tl.sum(tl.where(mc, p0y, 0.0), 0)
            t14 = tl.sum(tl.where(mc, p1y, 0.0), 0)
            t15 = tl.sum(tl.where(mc, p2y, 0.0), 0)
            t23 = tl.sum(tl.where(mc, p0z, 0.0), 0)
            t24 = tl.sum(tl.where(mc, p1z, 0.0), 0)
            t25 = tl.sum(tl.where(mc, p2z, 0.0), 0)
            u33 = tl.sum(tl.where(mc, r33, 0.0), 0)
            u34 = tl.sum(tl.where(mc, r34, 0.0), 0)
            u35 = tl.sum(tl.where(mc, r35, 0.0), 0)
            u44 = tl.sum(tl.where(mc, r44, 0.0), 0)
            u45 = tl.sum(tl.where(mc, r45, 0.0), 0)
            u55 = tl.sum(tl.where(mc, r55, 0.0), 0)
            b_c = (c * C_CNT + c) * 36
            tl.atomic_add(A_BLK + b_c + 0, s00)
            tl.atomic_add(A_BLK + b_c + 1, s01)
            tl.atomic_add(A_BLK + b_c + 2, s02)
            tl.atomic_add(A_BLK + b_c + 3, t03)
            tl.atomic_add(A_BLK + b_c + 4, t04)
            tl.atomic_add(A_BLK + b_c + 5, t05)
            tl.atomic_add(A_BLK + b_c + 6, s01)
            tl.atomic_add(A_BLK + b_c + 7, s11)
            tl.atomic_add(A_BLK + b_c + 8, s12)
            tl.atomic_add(A_BLK + b_c + 9, t13)
            tl.atomic_add(A_BLK + b_c + 10, t14)
            tl.atomic_add(A_BLK + b_c + 11, t15)
            tl.atomic_add(A_BLK + b_c + 12, s02)
            tl.atomic_add(A_BLK + b_c + 13, s12)
            tl.atomic_add(A_BLK + b_c + 14, s22)
            tl.atomic_add(A_BLK + b_c + 15, t23)
            tl.atomic_add(A_BLK + b_c + 16, t24)
            tl.atomic_add(A_BLK + b_c + 17, t25)
            tl.atomic_add(A_BLK + b_c + 18, t03)
            tl.atomic_add(A_BLK + b_c + 19, t13)
            tl.atomic_add(A_BLK + b_c + 20, t23)
            tl.atomic_add(A_BLK + b_c + 21, u33)
            tl.atomic_add(A_BLK + b_c + 22, u34)
            tl.atomic_add(A_BLK + b_c + 23, u35)
            tl.atomic_add(A_BLK + b_c + 24, t04)
            tl.atomic_add(A_BLK + b_c + 25, t14)
            tl.atomic_add(A_BLK + b_c + 26, t24)
            tl.atomic_add(A_BLK + b_c + 27, u34)
            tl.atomic_add(A_BLK + b_c + 28, u44)
            tl.atomic_add(A_BLK + b_c + 29, u45)
            tl.atomic_add(A_BLK + b_c + 30, t05)
            tl.atomic_add(A_BLK + b_c + 31, t15)
            tl.atomic_add(A_BLK + b_c + 32, t25)
            tl.atomic_add(A_BLK + b_c + 33, u35)
            tl.atomic_add(A_BLK + b_c + 34, u45)
            tl.atomic_add(A_BLK + b_c + 35, u55)


@triton.jit
def sa_ac_sym_reg_kernel(A_BLK, AC_OUT, C_CNT, M: tl.constexpr, M_PAD: tl.constexpr):
    """Permute ``A_BLK (C*C, 6, 6)`` -> ``AC (6C, 6C)``, symmetrize, and add isotropic 3x3 block trace reg."""
    pid = tl.program_id(0)
    BM: tl.constexpr = 16
    rows = pid * BM + tl.arange(0, BM)
    rm = rows < M
    cols = tl.arange(0, M_PAD)
    cm = cols < M
    m2 = rm[:, None] & cm[None, :]

    ci = rows // 6
    ai = rows - ci * 6
    cj = cols // 6
    aj = cols - cj * 6

    v_ij = tl.load(A_BLK + (ci[:, None] * C_CNT + cj[None, :]) * 36 + ai[:, None] * 6 + aj[None, :], m2, 0.0)
    v_ji = tl.load(A_BLK + (cj[None, :] * C_CNT + ci[:, None]) * 36 + aj[None, :] * 6 + ai[:, None], m2, 0.0)
    sym = 0.5 * (v_ij + v_ji)

    # Isotropic 3x3-block trace regularization matching sa_amg.py lines 878-881
    blk_base = (rows // 3) * 3
    b0_c = blk_base // 6
    b0_a = blk_base - b0_c * 6
    d0 = tl.abs(tl.load(A_BLK + (b0_c * C_CNT + b0_c) * 36 + (b0_a + 0) * 6 + (b0_a + 0), rm, 0.0))
    d1 = tl.abs(tl.load(A_BLK + (b0_c * C_CNT + b0_c) * 36 + (b0_a + 1) * 6 + (b0_a + 1), rm, 0.0))
    d2 = tl.abs(tl.load(A_BLK + (b0_c * C_CNT + b0_c) * 36 + (b0_a + 2) * 6 + (b0_a + 2), rm, 0.0))
    blk_tr = tl.maximum((d0 + d1 + d2) / 3.0, 1e-12)
    reg = tl.maximum(1e-6 * blk_tr, 1e-8)

    is_diag = rows[:, None] == cols[None, :]
    out = tl.where(is_diag, sym + reg[:, None], sym)
    tl.store(AC_OUT + rows[:, None] * M + cols[None, :], out, m2)


# ---------------------------------------------------------------------------
# 3. Fused SpMV, V-Cycle, and PCG Kernels (layout: (K, F_PAD + 1, 3) float64)
# ---------------------------------------------------------------------------


@triton.jit
def sa_pre_smooth_kernel(
    R, D_V_INV6, PIN, X0, RC_BUF, N, STRIDE_K, OMEGA,
    M_C: tl.constexpr, M_C_PAD: tl.constexpr, K: tl.constexpr, ROWS: tl.constexpr,
    PCG_F32: tl.constexpr = False, RC_STRIPES: tl.constexpr = 1,
):
    """Compute ``X0 = OMEGA * D_v_inv @ R`` (masked on pinned vertices) and zero ``RC_BUF (RC_STRIPES, M_C, K)``."""
    PTYPE: tl.constexpr = tl.float32 if PCG_F32 else tl.float64
    zero = tl.full((), 0.0, PTYPE)
    omega = tl.full((), 1.0, PTYPE) * OMEGA
    pid = tl.program_id(0)
    if pid == 0:
        m_offs = tl.arange(0, M_C_PAD)
        mm = m_offs < M_C
        z64 = tl.zeros((M_C_PAD,), tl.float64)
        for s in tl.static_range(0, RC_STRIPES):
            sb = s * (M_C * K)
            for k in tl.static_range(0, K):
                tl.store(RC_BUF + sb + m_offs * K + k, z64, mm)
    rows = pid * ROWS + tl.arange(0, ROWS)
    valid = rows < N
    free = valid & (tl.load(PIN + rows, valid, 1) == 0)

    d00 = tl.load(D_V_INV6 + rows * 6 + 0, valid, 0.0)
    d11 = tl.load(D_V_INV6 + rows * 6 + 1, valid, 0.0)
    d22 = tl.load(D_V_INV6 + rows * 6 + 2, valid, 0.0)
    d01 = tl.load(D_V_INV6 + rows * 6 + 3, valid, 0.0)
    d02 = tl.load(D_V_INV6 + rows * 6 + 4, valid, 0.0)
    d12 = tl.load(D_V_INV6 + rows * 6 + 5, valid, 0.0)

    for k in tl.static_range(0, K):
        off = k * STRIDE_K + rows * 3
        rx = tl.load(R + off + 0, free, 0.0)
        ry = tl.load(R + off + 1, free, 0.0)
        rz = tl.load(R + off + 2, free, 0.0)
        ux, uy, uz = _mv_sym3x3(d00, d11, d22, d01, d02, d12, rx, ry, rz)
        tl.store(X0 + off + 0, tl.where(free, (omega * ux).to(PTYPE), zero), valid)
        tl.store(X0 + off + 1, tl.where(free, (omega * uy).to(PTYPE), zero), valid)
        tl.store(X0 + off + 2, tl.where(free, (omega * uz).to(PTYPE), zero), valid)


@triton.jit
def sa_smooth_cliques_kernel(
    R, X_BASE, X_OUT, CLIQUE_NODES, ABD_D12_INV, PIN,
    NUM_CLIQUES, STRIDE_K, OMEGA, K: tl.constexpr, ADD_TO_OUT: tl.constexpr,
):
    """Exact 12x12 ABD clique block smoother using pre-inverted ``ABD_D12_INV (B, 12, 12)``."""
    b = tl.program_id(0)
    if b >= NUM_CLIQUES:
        return
    offs = tl.arange(0, 16)
    m12 = offs < 12
    m2 = m12[:, None] & m12[None, :]
    node_slot = offs // 3
    axis = offs - node_slot * 3
    v_ids = tl.load(CLIQUE_NODES + b * 4 + node_slot, m12, 0)
    free = m12 & (tl.load(PIN + v_ids, m12, 1) == 0)
    d_inv = tl.load(ABD_D12_INV + b * 144 + offs[:, None] * 12 + offs[None, :], m2, 0.0)

    for k in tl.static_range(0, K):
        r_vec = tl.load(R + k * STRIDE_K + v_ids * 3 + axis, free, 0.0)
        x_vec = tl.sum(d_inv * r_vec[None, :], 1) * OMEGA
        if ADD_TO_OUT:
            prev = tl.load(X_BASE + k * STRIDE_K + v_ids * 3 + axis, free, 0.0)
            tl.store(X_OUT + k * STRIDE_K + v_ids * 3 + axis, tl.where(free, prev + x_vec, 0.0), m12)
        else:
            tl.store(X_OUT + k * STRIDE_K + v_ids * 3 + axis, tl.where(free, x_vec, 0.0), m12)


@triton.jit
def sa_spmv_base_kernel(
    X, SA_NBR, SA_EID, SA_BDEG, W_E6, INERT, K_CONTACT6, PIN, Y_OUT,
    N, F_PAD, E_SENT, STRIDE_K,
    BM: tl.constexpr, K: tl.constexpr,
):
    """Zero-atomic vertex-centric SpMV for mass + contact + all non-clique edges across ``K`` columns."""
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    valid = rows < N
    free = valid & (tl.load(PIN + rows, valid, 1) == 0)
    deg_limit = tl.load(SA_BDEG + pid)

    m_d = tl.maximum(tl.load(INERT + rows, valid, 1.0).to(tl.float64), 1e-12)
    c00 = tl.load(K_CONTACT6 + rows * 6 + 0, valid, 0.0) + m_d
    c11 = tl.load(K_CONTACT6 + rows * 6 + 1, valid, 0.0) + m_d
    c22 = tl.load(K_CONTACT6 + rows * 6 + 2, valid, 0.0) + m_d
    c01 = tl.load(K_CONTACT6 + rows * 6 + 3, valid, 0.0)
    c02 = tl.load(K_CONTACT6 + rows * 6 + 4, valid, 0.0)
    c12 = tl.load(K_CONTACT6 + rows * 6 + 5, valid, 0.0)

    # Load all K columns of x_i into registers once
    x0_0 = tl.load(X + 0 * STRIDE_K + rows * 3 + 0, free, 0.0)
    x0_1 = tl.load(X + 0 * STRIDE_K + rows * 3 + 1, free, 0.0)
    x0_2 = tl.load(X + 0 * STRIDE_K + rows * 3 + 2, free, 0.0)
    y0_0, y0_1, y0_2 = _mv_sym3x3(c00, c11, c22, c01, c02, c12, x0_0, x0_1, x0_2)

    x1_0 = tl.load(X + 1 * STRIDE_K + rows * 3 + 0, free, 0.0) if K > 1 else x0_0 * 0.0
    x1_1 = tl.load(X + 1 * STRIDE_K + rows * 3 + 1, free, 0.0) if K > 1 else x0_0 * 0.0
    x1_2 = tl.load(X + 1 * STRIDE_K + rows * 3 + 2, free, 0.0) if K > 1 else x0_0 * 0.0
    y1_0, y1_1, y1_2 = _mv_sym3x3(c00, c11, c22, c01, c02, c12, x1_0, x1_1, x1_2)

    x2_0 = tl.load(X + 2 * STRIDE_K + rows * 3 + 0, free, 0.0) if K > 2 else x0_0 * 0.0
    x2_1 = tl.load(X + 2 * STRIDE_K + rows * 3 + 1, free, 0.0) if K > 2 else x0_0 * 0.0
    x2_2 = tl.load(X + 2 * STRIDE_K + rows * 3 + 2, free, 0.0) if K > 2 else x0_0 * 0.0
    y2_0, y2_1, y2_2 = _mv_sym3x3(c00, c11, c22, c01, c02, c12, x2_0, x2_1, x2_2)

    x3_0 = tl.load(X + 3 * STRIDE_K + rows * 3 + 0, free, 0.0) if K > 3 else x0_0 * 0.0
    x3_1 = tl.load(X + 3 * STRIDE_K + rows * 3 + 1, free, 0.0) if K > 3 else x0_0 * 0.0
    x3_2 = tl.load(X + 3 * STRIDE_K + rows * 3 + 2, free, 0.0) if K > 3 else x0_0 * 0.0
    y3_0, y3_1, y3_2 = _mv_sym3x3(c00, c11, c22, c01, c02, c12, x3_0, x3_1, x3_2)

    # Read each edge weight W_e6 ONCE and apply across all K columns!
    for slot in range(deg_limit):
        nbr = tl.load(SA_NBR + slot * F_PAD + rows)
        eid = tl.load(SA_EID + slot * F_PAD + rows)
        real = free & (eid != E_SENT)
        w00 = tl.load(W_E6 + eid * 6 + 0, real, 0.0)
        w11 = tl.load(W_E6 + eid * 6 + 1, real, 0.0)
        w22 = tl.load(W_E6 + eid * 6 + 2, real, 0.0)
        w01 = tl.load(W_E6 + eid * 6 + 3, real, 0.0)
        w02 = tl.load(W_E6 + eid * 6 + 4, real, 0.0)
        w12 = tl.load(W_E6 + eid * 6 + 5, real, 0.0)

        d0, d1, d2 = (
            x0_0 - tl.load(X + 0 * STRIDE_K + nbr * 3 + 0, real, 0.0),
            x0_1 - tl.load(X + 0 * STRIDE_K + nbr * 3 + 1, real, 0.0),
            x0_2 - tl.load(X + 0 * STRIDE_K + nbr * 3 + 2, real, 0.0),
        )
        f0, f1, f2 = _mv_sym3x3(w00, w11, w22, w01, w02, w12, d0, d1, d2)
        y0_0 += f0
        y0_1 += f1
        y0_2 += f2

        if K > 1:
            d0, d1, d2 = (
                x1_0 - tl.load(X + 1 * STRIDE_K + nbr * 3 + 0, real, 0.0),
                x1_1 - tl.load(X + 1 * STRIDE_K + nbr * 3 + 1, real, 0.0),
                x1_2 - tl.load(X + 1 * STRIDE_K + nbr * 3 + 2, real, 0.0),
            )
            f0, f1, f2 = _mv_sym3x3(w00, w11, w22, w01, w02, w12, d0, d1, d2)
            y1_0 += f0
            y1_1 += f1
            y1_2 += f2

        if K > 2:
            d0, d1, d2 = (
                x2_0 - tl.load(X + 2 * STRIDE_K + nbr * 3 + 0, real, 0.0),
                x2_1 - tl.load(X + 2 * STRIDE_K + nbr * 3 + 1, real, 0.0),
                x2_2 - tl.load(X + 2 * STRIDE_K + nbr * 3 + 2, real, 0.0),
            )
            f0, f1, f2 = _mv_sym3x3(w00, w11, w22, w01, w02, w12, d0, d1, d2)
            y2_0 += f0
            y2_1 += f1
            y2_2 += f2

        if K > 3:
            d0, d1, d2 = (
                x3_0 - tl.load(X + 3 * STRIDE_K + nbr * 3 + 0, real, 0.0),
                x3_1 - tl.load(X + 3 * STRIDE_K + nbr * 3 + 1, real, 0.0),
                x3_2 - tl.load(X + 3 * STRIDE_K + nbr * 3 + 2, real, 0.0),
            )
            f0, f1, f2 = _mv_sym3x3(w00, w11, w22, w01, w02, w12, d0, d1, d2)
            y3_0 += f0
            y3_1 += f1
            y3_2 += f2

    tl.store(Y_OUT + 0 * STRIDE_K + rows * 3 + 0, tl.where(free, y0_0, 0.0), valid)
    tl.store(Y_OUT + 0 * STRIDE_K + rows * 3 + 1, tl.where(free, y0_1, 0.0), valid)
    tl.store(Y_OUT + 0 * STRIDE_K + rows * 3 + 2, tl.where(free, y0_2, 0.0), valid)
    if K > 1:
        tl.store(Y_OUT + 1 * STRIDE_K + rows * 3 + 0, tl.where(free, y1_0, 0.0), valid)
        tl.store(Y_OUT + 1 * STRIDE_K + rows * 3 + 1, tl.where(free, y1_1, 0.0), valid)
        tl.store(Y_OUT + 1 * STRIDE_K + rows * 3 + 2, tl.where(free, y1_2, 0.0), valid)
    if K > 2:
        tl.store(Y_OUT + 2 * STRIDE_K + rows * 3 + 0, tl.where(free, y2_0, 0.0), valid)
        tl.store(Y_OUT + 2 * STRIDE_K + rows * 3 + 1, tl.where(free, y2_1, 0.0), valid)
        tl.store(Y_OUT + 2 * STRIDE_K + rows * 3 + 2, tl.where(free, y2_2, 0.0), valid)
    if K > 3:
        tl.store(Y_OUT + 3 * STRIDE_K + rows * 3 + 0, tl.where(free, y3_0, 0.0), valid)
        tl.store(Y_OUT + 3 * STRIDE_K + rows * 3 + 1, tl.where(free, y3_1, 0.0), valid)
        tl.store(Y_OUT + 3 * STRIDE_K + rows * 3 + 2, tl.where(free, y3_2, 0.0), valid)


@triton.jit
def sa_spmv_joints_kernel(
    X, Y_OUT, JOINT_NODES5, JOINT_W5, JOINT_K, PIN,
    NUM_JOINTS, STRIDE_K, K: tl.constexpr,
):
    """Add exact 15x15 barycentric ball-joint contributions to ``Y_OUT`` (1 block per joint)."""
    j = tl.program_id(0)
    if j >= NUM_JOINTS:
        return
    s = tl.arange(0, 8)
    m5 = s < 5
    v_ids = tl.load(JOINT_NODES5 + j * 5 + s, m5, 0)
    w5 = tl.load(JOINT_W5 + j * 5 + s, m5, 0.0)
    free = m5 & (tl.load(PIN + v_ids, m5, 1) == 0)
    kj = tl.load(JOINT_K + j)

    for k in tl.static_range(0, K):
        base = k * STRIDE_K + v_ids * 3
        dx = tl.sum(w5 * tl.load(X + base + 0, free, 0.0), 0) * kj
        dy = tl.sum(w5 * tl.load(X + base + 1, free, 0.0), 0) * kj
        dz = tl.sum(w5 * tl.load(X + base + 2, free, 0.0), 0) * kj
        tl.atomic_add(Y_OUT + base + 0, w5 * dx, mask=free)
        tl.atomic_add(Y_OUT + base + 1, w5 * dy, mask=free)
        tl.atomic_add(Y_OUT + base + 2, w5 * dz, mask=free)


@triton.jit
def sa_spmv_cliques_kernel(
    X, Y_OUT, CLIQUE_NODES, ABD_H12, PIN,
    NUM_CLIQUES, STRIDE_K, K: tl.constexpr,
):
    """Add exact 12x12 ABD orthogonality contributions to ``Y_OUT`` (1 block per clique)."""
    b = tl.program_id(0)
    if b >= NUM_CLIQUES:
        return
    offs = tl.arange(0, 16)
    m12 = offs < 12
    m2 = m12[:, None] & m12[None, :]
    node_slot = offs // 3
    axis = offs - node_slot * 3
    v_ids = tl.load(CLIQUE_NODES + b * 4 + node_slot, m12, 0)
    free = m12 & (tl.load(PIN + v_ids, m12, 1) == 0)
    h12 = tl.load(ABD_H12 + b * 144 + offs[:, None] * 12 + offs[None, :], m2, 0.0)

    for k in tl.static_range(0, K):
        x_vec = tl.load(X + k * STRIDE_K + v_ids * 3 + axis, free, 0.0)
        y_vec = tl.sum(h12 * x_vec[None, :], 1)
        tl.atomic_add(Y_OUT + k * STRIDE_K + v_ids * 3 + axis, y_vec, mask=free)


@triton.jit
def sa_spmv_restrict_fused_kernel(
    R, X0, SA_NBR, SA_EID, SA_BDEG, W_E6, INERT, K_CONTACT6, PIN,
    R_LIVE, F2C, BLOCK_CMASK, RC_PARTS,
    N, F_PAD, E_SENT, STRIDE_K, C_CNT,
    BM: tl.constexpr, K: tl.constexpr, PCG_F32: tl.constexpr = False, RC_STRIPES: tl.constexpr = 1,
):
    """Ultra-fused ``res = R - H_surr @ X0`` + deterministic 6-DOF ``B_i^T res`` restriction (B=0, J=0)."""
    PTYPE: tl.constexpr = tl.float32 if PCG_F32 else tl.float64
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    valid = rows < N
    free = valid & (tl.load(PIN + rows, valid, 1) == 0)
    deg_limit = tl.load(SA_BDEG + pid)

    m_d = tl.maximum(tl.load(INERT + rows, valid, 1.0).to(PTYPE), tl.full((), 1e-12, PTYPE))
    c00 = tl.load(K_CONTACT6 + rows * 6 + 0, valid, 0.0) + m_d
    c11 = tl.load(K_CONTACT6 + rows * 6 + 1, valid, 0.0) + m_d
    c22 = tl.load(K_CONTACT6 + rows * 6 + 2, valid, 0.0) + m_d
    c01 = tl.load(K_CONTACT6 + rows * 6 + 3, valid, 0.0)
    c02 = tl.load(K_CONTACT6 + rows * 6 + 4, valid, 0.0)
    c12 = tl.load(K_CONTACT6 + rows * 6 + 5, valid, 0.0)

    x0_0 = tl.load(X0 + 0 * STRIDE_K + rows * 3 + 0, free, 0.0)
    x0_1 = tl.load(X0 + 0 * STRIDE_K + rows * 3 + 1, free, 0.0)
    x0_2 = tl.load(X0 + 0 * STRIDE_K + rows * 3 + 2, free, 0.0)
    y0_0, y0_1, y0_2 = _mv_sym3x3(c00, c11, c22, c01, c02, c12, x0_0, x0_1, x0_2)

    x1_0 = tl.load(X0 + 1 * STRIDE_K + rows * 3 + 0, free, 0.0) if K > 1 else x0_0 * 0.0
    x1_1 = tl.load(X0 + 1 * STRIDE_K + rows * 3 + 1, free, 0.0) if K > 1 else x0_0 * 0.0
    x1_2 = tl.load(X0 + 1 * STRIDE_K + rows * 3 + 2, free, 0.0) if K > 1 else x0_0 * 0.0
    y1_0, y1_1, y1_2 = _mv_sym3x3(c00, c11, c22, c01, c02, c12, x1_0, x1_1, x1_2)

    x2_0 = tl.load(X0 + 2 * STRIDE_K + rows * 3 + 0, free, 0.0) if K > 2 else x0_0 * 0.0
    x2_1 = tl.load(X0 + 2 * STRIDE_K + rows * 3 + 1, free, 0.0) if K > 2 else x0_0 * 0.0
    x2_2 = tl.load(X0 + 2 * STRIDE_K + rows * 3 + 2, free, 0.0) if K > 2 else x0_0 * 0.0
    y2_0, y2_1, y2_2 = _mv_sym3x3(c00, c11, c22, c01, c02, c12, x2_0, x2_1, x2_2)

    x3_0 = tl.load(X0 + 3 * STRIDE_K + rows * 3 + 0, free, 0.0) if K > 3 else x0_0 * 0.0
    x3_1 = tl.load(X0 + 3 * STRIDE_K + rows * 3 + 1, free, 0.0) if K > 3 else x0_0 * 0.0
    x3_2 = tl.load(X0 + 3 * STRIDE_K + rows * 3 + 2, free, 0.0) if K > 3 else x0_0 * 0.0
    y3_0, y3_1, y3_2 = _mv_sym3x3(c00, c11, c22, c01, c02, c12, x3_0, x3_1, x3_2)

    for slot in range(deg_limit):
        nbr = tl.load(SA_NBR + slot * F_PAD + rows)
        eid = tl.load(SA_EID + slot * F_PAD + rows)
        real = free & (eid != E_SENT)
        w00 = tl.load(W_E6 + eid * 6 + 0, real, 0.0)
        w11 = tl.load(W_E6 + eid * 6 + 1, real, 0.0)
        w22 = tl.load(W_E6 + eid * 6 + 2, real, 0.0)
        w01 = tl.load(W_E6 + eid * 6 + 3, real, 0.0)
        w02 = tl.load(W_E6 + eid * 6 + 4, real, 0.0)
        w12 = tl.load(W_E6 + eid * 6 + 5, real, 0.0)

        f0, f1, f2 = _mv_sym3x3(
            w00, w11, w22, w01, w02, w12,
            x0_0 - tl.load(X0 + 0 * STRIDE_K + nbr * 3 + 0, real, 0.0),
            x0_1 - tl.load(X0 + 0 * STRIDE_K + nbr * 3 + 1, real, 0.0),
            x0_2 - tl.load(X0 + 0 * STRIDE_K + nbr * 3 + 2, real, 0.0),
        )
        y0_0 += f0
        y0_1 += f1
        y0_2 += f2
        if K > 1:
            f0, f1, f2 = _mv_sym3x3(
                w00, w11, w22, w01, w02, w12,
                x1_0 - tl.load(X0 + 1 * STRIDE_K + nbr * 3 + 0, real, 0.0),
                x1_1 - tl.load(X0 + 1 * STRIDE_K + nbr * 3 + 1, real, 0.0),
                x1_2 - tl.load(X0 + 1 * STRIDE_K + nbr * 3 + 2, real, 0.0),
            )
            y1_0 += f0
            y1_1 += f1
            y1_2 += f2
        if K > 2:
            f0, f1, f2 = _mv_sym3x3(
                w00, w11, w22, w01, w02, w12,
                x2_0 - tl.load(X0 + 2 * STRIDE_K + nbr * 3 + 0, real, 0.0),
                x2_1 - tl.load(X0 + 2 * STRIDE_K + nbr * 3 + 1, real, 0.0),
                x2_2 - tl.load(X0 + 2 * STRIDE_K + nbr * 3 + 2, real, 0.0),
            )
            y2_0 += f0
            y2_1 += f1
            y2_2 += f2
        if K > 3:
            f0, f1, f2 = _mv_sym3x3(
                w00, w11, w22, w01, w02, w12,
                x3_0 - tl.load(X0 + 3 * STRIDE_K + nbr * 3 + 0, real, 0.0),
                x3_1 - tl.load(X0 + 3 * STRIDE_K + nbr * 3 + 1, real, 0.0),
                x3_2 - tl.load(X0 + 3 * STRIDE_K + nbr * 3 + 2, real, 0.0),
            )
            y3_0 += f0
            y3_1 += f1
            y3_2 += f2

    # res = R - y (masked by free, promoted to float64 for exact coarse restriction)
    r0_0 = tl.where(free, (tl.load(R + 0 * STRIDE_K + rows * 3 + 0, free, 0.0) - y0_0).to(tl.float64), 0.0)
    r0_1 = tl.where(free, (tl.load(R + 0 * STRIDE_K + rows * 3 + 1, free, 0.0) - y0_1).to(tl.float64), 0.0)
    r0_2 = tl.where(free, (tl.load(R + 0 * STRIDE_K + rows * 3 + 2, free, 0.0) - y0_2).to(tl.float64), 0.0)
    r1_0 = tl.where(free, (tl.load(R + 1 * STRIDE_K + rows * 3 + 0, free, 0.0) - y1_0).to(tl.float64), 0.0) if K > 1 else r0_0 * 0.0
    r1_1 = tl.where(free, (tl.load(R + 1 * STRIDE_K + rows * 3 + 1, free, 0.0) - y1_1).to(tl.float64), 0.0) if K > 1 else r0_0 * 0.0
    r1_2 = tl.where(free, (tl.load(R + 1 * STRIDE_K + rows * 3 + 2, free, 0.0) - y1_2).to(tl.float64), 0.0) if K > 1 else r0_0 * 0.0
    r2_0 = tl.where(free, (tl.load(R + 2 * STRIDE_K + rows * 3 + 0, free, 0.0) - y2_0).to(tl.float64), 0.0) if K > 2 else r0_0 * 0.0
    r2_1 = tl.where(free, (tl.load(R + 2 * STRIDE_K + rows * 3 + 1, free, 0.0) - y2_1).to(tl.float64), 0.0) if K > 2 else r0_0 * 0.0
    r2_2 = tl.where(free, (tl.load(R + 2 * STRIDE_K + rows * 3 + 2, free, 0.0) - y2_2).to(tl.float64), 0.0) if K > 2 else r0_0 * 0.0
    r3_0 = tl.where(free, (tl.load(R + 3 * STRIDE_K + rows * 3 + 0, free, 0.0) - y3_0).to(tl.float64), 0.0) if K > 3 else r0_0 * 0.0
    r3_1 = tl.where(free, (tl.load(R + 3 * STRIDE_K + rows * 3 + 1, free, 0.0) - y3_1).to(tl.float64), 0.0) if K > 3 else r0_0 * 0.0
    r3_2 = tl.where(free, (tl.load(R + 3 * STRIDE_K + rows * 3 + 2, free, 0.0) - y3_2).to(tl.float64), 0.0) if K > 3 else r0_0 * 0.0

    # Restrict B_i^T res = [res, r_live x res] directly into zeroed striped RC_BUF[stripe, c, 0..5, k].
    lx = tl.load(R_LIVE + rows * 3 + 0, free, 0.0)
    ly = tl.load(R_LIVE + rows * 3 + 1, free, 0.0)
    lz = tl.load(R_LIVE + rows * 3 + 2, free, 0.0)
    cid = tl.load(F2C + rows, valid, -1)
    cmask = tl.load(BLOCK_CMASK + pid)
    stripe_off = (pid & (RC_STRIPES - 1)) * (C_CNT * 6 * K) if RC_STRIPES > 1 else 0

    for c in range(C_CNT):
        if ((cmask >> (c % 31)) & 1) != 0:
            mc = free & (cid == c)
            cb = stripe_off + c * (6 * K)
            # col 0
            tl.atomic_add(RC_PARTS + cb + 0 * K + 0, tl.sum(tl.where(mc, r0_0, 0.0), 0))
            tl.atomic_add(RC_PARTS + cb + 1 * K + 0, tl.sum(tl.where(mc, r0_1, 0.0), 0))
            tl.atomic_add(RC_PARTS + cb + 2 * K + 0, tl.sum(tl.where(mc, r0_2, 0.0), 0))
            tl.atomic_add(RC_PARTS + cb + 3 * K + 0, tl.sum(tl.where(mc, ly * r0_2 - lz * r0_1, 0.0), 0))
            tl.atomic_add(RC_PARTS + cb + 4 * K + 0, tl.sum(tl.where(mc, lz * r0_0 - lx * r0_2, 0.0), 0))
            tl.atomic_add(RC_PARTS + cb + 5 * K + 0, tl.sum(tl.where(mc, lx * r0_1 - ly * r0_0, 0.0), 0))
            if K > 1:
                tl.atomic_add(RC_PARTS + cb + 0 * K + 1, tl.sum(tl.where(mc, r1_0, 0.0), 0))
                tl.atomic_add(RC_PARTS + cb + 1 * K + 1, tl.sum(tl.where(mc, r1_1, 0.0), 0))
                tl.atomic_add(RC_PARTS + cb + 2 * K + 1, tl.sum(tl.where(mc, r1_2, 0.0), 0))
                tl.atomic_add(RC_PARTS + cb + 3 * K + 1, tl.sum(tl.where(mc, ly * r1_2 - lz * r1_1, 0.0), 0))
                tl.atomic_add(RC_PARTS + cb + 4 * K + 1, tl.sum(tl.where(mc, lz * r1_0 - lx * r1_2, 0.0), 0))
                tl.atomic_add(RC_PARTS + cb + 5 * K + 1, tl.sum(tl.where(mc, lx * r1_1 - ly * r1_0, 0.0), 0))
            if K > 2:
                tl.atomic_add(RC_PARTS + cb + 0 * K + 2, tl.sum(tl.where(mc, r2_0, 0.0), 0))
                tl.atomic_add(RC_PARTS + cb + 1 * K + 2, tl.sum(tl.where(mc, r2_1, 0.0), 0))
                tl.atomic_add(RC_PARTS + cb + 2 * K + 2, tl.sum(tl.where(mc, r2_2, 0.0), 0))
                tl.atomic_add(RC_PARTS + cb + 3 * K + 2, tl.sum(tl.where(mc, ly * r2_2 - lz * r2_1, 0.0), 0))
                tl.atomic_add(RC_PARTS + cb + 4 * K + 2, tl.sum(tl.where(mc, lz * r2_0 - lx * r2_2, 0.0), 0))
                tl.atomic_add(RC_PARTS + cb + 5 * K + 2, tl.sum(tl.where(mc, lx * r2_1 - ly * r2_0, 0.0), 0))
            if K > 3:
                tl.atomic_add(RC_PARTS + cb + 0 * K + 3, tl.sum(tl.where(mc, r3_0, 0.0), 0))
                tl.atomic_add(RC_PARTS + cb + 1 * K + 3, tl.sum(tl.where(mc, r3_1, 0.0), 0))
                tl.atomic_add(RC_PARTS + cb + 2 * K + 3, tl.sum(tl.where(mc, r3_2, 0.0), 0))
                tl.atomic_add(RC_PARTS + cb + 3 * K + 3, tl.sum(tl.where(mc, ly * r3_2 - lz * r3_1, 0.0), 0))
                tl.atomic_add(RC_PARTS + cb + 4 * K + 3, tl.sum(tl.where(mc, lz * r3_0 - lx * r3_2, 0.0), 0))
                tl.atomic_add(RC_PARTS + cb + 5 * K + 3, tl.sum(tl.where(mc, lx * r3_1 - ly * r3_0, 0.0), 0))


@triton.jit
def sa_restrict_from_ax_kernel(
    R, AX, R_LIVE, PIN, F2C, BLOCK_CMASK, RC_BUF,
    N, STRIDE_K, C_CNT, BM: tl.constexpr, K: tl.constexpr, RC_STRIPES: tl.constexpr = 1,
):
    """Restrict ``res = R - AX`` via ``B_i^T res`` directly into zeroed striped ``RC_BUF`` (B > 0 or J > 0)."""
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    valid = rows < N
    free = valid & (tl.load(PIN + rows, valid, 1) == 0)
    lx = tl.load(R_LIVE + rows * 3 + 0, free, 0.0)
    ly = tl.load(R_LIVE + rows * 3 + 1, free, 0.0)
    lz = tl.load(R_LIVE + rows * 3 + 2, free, 0.0)
    cid = tl.load(F2C + rows, valid, -1)
    cmask = tl.load(BLOCK_CMASK + pid)
    stripe_off = (pid & (RC_STRIPES - 1)) * (C_CNT * 6 * K) if RC_STRIPES > 1 else 0

    for k in tl.static_range(0, K):
        off = k * STRIDE_K + rows * 3
        rx = tl.where(free, tl.load(R + off + 0, free, 0.0) - tl.load(AX + off + 0, free, 0.0), 0.0)
        ry = tl.where(free, tl.load(R + off + 1, free, 0.0) - tl.load(AX + off + 1, free, 0.0), 0.0)
        rz = tl.where(free, tl.load(R + off + 2, free, 0.0) - tl.load(AX + off + 2, free, 0.0), 0.0)
        tx = ly * rz - lz * ry
        ty = lz * rx - lx * rz
        tz = lx * ry - ly * rx
        for c in range(C_CNT):
            if ((cmask >> (c % 31)) & 1) != 0:
                mc = free & (cid == c)
                cb = stripe_off + c * (6 * K)
                tl.atomic_add(RC_BUF + cb + 0 * K + k, tl.sum(tl.where(mc, rx, 0.0), 0))
                tl.atomic_add(RC_BUF + cb + 1 * K + k, tl.sum(tl.where(mc, ry, 0.0), 0))
                tl.atomic_add(RC_BUF + cb + 2 * K + k, tl.sum(tl.where(mc, rz, 0.0), 0))
                tl.atomic_add(RC_BUF + cb + 3 * K + k, tl.sum(tl.where(mc, tx, 0.0), 0))
                tl.atomic_add(RC_BUF + cb + 4 * K + k, tl.sum(tl.where(mc, ty, 0.0), 0))
                tl.atomic_add(RC_BUF + cb + 5 * K + k, tl.sum(tl.where(mc, tz, 0.0), 0))


@triton.jit
def sa_coarse_solve_only_kernel(
    RC_BUF, AC_INV, EC_OUT,
    M: tl.constexpr, K: tl.constexpr, M_PAD: tl.constexpr, RC_STRIPES: tl.constexpr = 1,
):
    """Reduce striped L1-resident ``RC_BUF`` and solve ``EC = AC_INV @ RC`` (zero fine-part loop!)."""
    pid = tl.program_id(0)
    BM: tl.constexpr = 16
    rows = pid * BM + tl.arange(0, BM)
    rm = rows < M
    cols = tl.arange(0, M_PAD)
    cm = cols < M

    rc0 = tl.zeros((M_PAD,), tl.float64)
    rc1 = tl.zeros((M_PAD,), tl.float64)
    rc2 = tl.zeros((M_PAD,), tl.float64)
    rc3 = tl.zeros((M_PAD,), tl.float64)
    for s in tl.static_range(0, RC_STRIPES):
        sb = s * (M * K) + cols * K
        rc0 += tl.load(RC_BUF + sb + 0, cm, 0.0)
        if K > 1:
            rc1 += tl.load(RC_BUF + sb + 1, cm, 0.0)
        if K > 2:
            rc2 += tl.load(RC_BUF + sb + 2, cm, 0.0)
        if K > 3:
            rc3 += tl.load(RC_BUF + sb + 3, cm, 0.0)

    a = tl.load(AC_INV + rows[:, None] * M + cols[None, :], rm[:, None] & cm[None, :], 0.0)
    tl.store(EC_OUT + rows * K + 0, tl.sum(a * rc0[None, :], 1), rm)
    if K > 1:
        tl.store(EC_OUT + rows * K + 1, tl.sum(a * rc1[None, :], 1), rm)
    if K > 2:
        tl.store(EC_OUT + rows * K + 2, tl.sum(a * rc2[None, :], 1), rm)
    if K > 3:
        tl.store(EC_OUT + rows * K + 3, tl.sum(a * rc3[None, :], 1), rm)


@triton.jit
def sa_prolong_add_kernel(
    X0, EC, R_LIVE, PIN, F2C, X1,
    N, STRIDE_K, K: tl.constexpr, ROWS: tl.constexpr, PCG_F32: tl.constexpr = False,
):
    """Prolongate ``X1 = X0 + B_i @ EC[f2c]``."""
    PTYPE: tl.constexpr = tl.float32 if PCG_F32 else tl.float64
    zero = tl.full((), 0.0, PTYPE)
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    valid = rows < N
    free = valid & (tl.load(PIN + rows, valid, 1) == 0)
    cid = tl.load(F2C + rows, valid, 0)
    rx = tl.load(R_LIVE + rows * 3 + 0, free, 0.0)
    ry = tl.load(R_LIVE + rows * 3 + 1, free, 0.0)
    rz = tl.load(R_LIVE + rows * 3 + 2, free, 0.0)

    for k in tl.static_range(0, K):
        ec_b = cid * (6 * K) + k
        tx = tl.load(EC + ec_b + 0 * K, free, 0.0)
        ty = tl.load(EC + ec_b + 1 * K, free, 0.0)
        tz = tl.load(EC + ec_b + 2 * K, free, 0.0)
        wx = tl.load(EC + ec_b + 3 * K, free, 0.0)
        wy = tl.load(EC + ec_b + 4 * K, free, 0.0)
        wz = tl.load(EC + ec_b + 5 * K, free, 0.0)
        dx = tx + (wy * rz - wz * ry)
        dy = ty + (wz * rx - wx * rz)
        dz = tz + (wx * ry - wy * rx)
        off = k * STRIDE_K + rows * 3
        tl.store(X1 + off + 0, tl.where(free, (tl.load(X0 + off + 0, free, 0.0).to(tl.float64) + dx).to(PTYPE), zero), valid)
        tl.store(X1 + off + 1, tl.where(free, (tl.load(X0 + off + 1, free, 0.0).to(tl.float64) + dy).to(PTYPE), zero), valid)
        tl.store(X1 + off + 2, tl.where(free, (tl.load(X0 + off + 2, free, 0.0).to(tl.float64) + dz).to(PTYPE), zero), valid)


@triton.jit
def sa_spmv_postsmooth_rz_fused_kernel(
    R, X1, SA_NBR, SA_EID, SA_BDEG, W_E6, INERT, K_CONTACT6, D_V_INV6, PIN,
    Z_OUT, RZ_PARTS, N, F_PAD, E_SENT, STRIDE_K, OMEGA, PARTS,
    BM: tl.constexpr, K: tl.constexpr, PCG_F32: tl.constexpr = False,
):
    """Ultra-fused ``res2 = R - H_surr @ X1``, ``Z = X1 + OMEGA * D_v_inv @ res2``, and ``RZ_PARTS = sum(R * Z)`` (B=0, J=0)."""
    PTYPE: tl.constexpr = tl.float32 if PCG_F32 else tl.float64
    zero = tl.full((), 0.0, PTYPE)
    omega = tl.full((), 1.0, PTYPE) * OMEGA
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    valid = rows < N
    free = valid & (tl.load(PIN + rows, valid, 1) == 0)
    deg_limit = tl.load(SA_BDEG + pid)

    m_d = tl.maximum(tl.load(INERT + rows, valid, 1.0).to(PTYPE), tl.full((), 1e-12, PTYPE))
    c00 = tl.load(K_CONTACT6 + rows * 6 + 0, valid, 0.0) + m_d
    c11 = tl.load(K_CONTACT6 + rows * 6 + 1, valid, 0.0) + m_d
    c22 = tl.load(K_CONTACT6 + rows * 6 + 2, valid, 0.0) + m_d
    c01 = tl.load(K_CONTACT6 + rows * 6 + 3, valid, 0.0)
    c02 = tl.load(K_CONTACT6 + rows * 6 + 4, valid, 0.0)
    c12 = tl.load(K_CONTACT6 + rows * 6 + 5, valid, 0.0)

    x0_0 = tl.load(X1 + 0 * STRIDE_K + rows * 3 + 0, free, 0.0)
    x0_1 = tl.load(X1 + 0 * STRIDE_K + rows * 3 + 1, free, 0.0)
    x0_2 = tl.load(X1 + 0 * STRIDE_K + rows * 3 + 2, free, 0.0)
    y0_0, y0_1, y0_2 = _mv_sym3x3(c00, c11, c22, c01, c02, c12, x0_0, x0_1, x0_2)

    x1_0 = tl.load(X1 + 1 * STRIDE_K + rows * 3 + 0, free, 0.0) if K > 1 else x0_0 * 0.0
    x1_1 = tl.load(X1 + 1 * STRIDE_K + rows * 3 + 1, free, 0.0) if K > 1 else x0_0 * 0.0
    x1_2 = tl.load(X1 + 1 * STRIDE_K + rows * 3 + 2, free, 0.0) if K > 1 else x0_0 * 0.0
    y1_0, y1_1, y1_2 = _mv_sym3x3(c00, c11, c22, c01, c02, c12, x1_0, x1_1, x1_2)

    x2_0 = tl.load(X1 + 2 * STRIDE_K + rows * 3 + 0, free, 0.0) if K > 2 else x0_0 * 0.0
    x2_1 = tl.load(X1 + 2 * STRIDE_K + rows * 3 + 1, free, 0.0) if K > 2 else x0_0 * 0.0
    x2_2 = tl.load(X1 + 2 * STRIDE_K + rows * 3 + 2, free, 0.0) if K > 2 else x0_0 * 0.0
    y2_0, y2_1, y2_2 = _mv_sym3x3(c00, c11, c22, c01, c02, c12, x2_0, x2_1, x2_2)

    x3_0 = tl.load(X1 + 3 * STRIDE_K + rows * 3 + 0, free, 0.0) if K > 3 else x0_0 * 0.0
    x3_1 = tl.load(X1 + 3 * STRIDE_K + rows * 3 + 1, free, 0.0) if K > 3 else x0_0 * 0.0
    x3_2 = tl.load(X1 + 3 * STRIDE_K + rows * 3 + 2, free, 0.0) if K > 3 else x0_0 * 0.0
    y3_0, y3_1, y3_2 = _mv_sym3x3(c00, c11, c22, c01, c02, c12, x3_0, x3_1, x3_2)

    for slot in range(deg_limit):
        nbr = tl.load(SA_NBR + slot * F_PAD + rows)
        eid = tl.load(SA_EID + slot * F_PAD + rows)
        real = free & (eid != E_SENT)
        w00 = tl.load(W_E6 + eid * 6 + 0, real, 0.0)
        w11 = tl.load(W_E6 + eid * 6 + 1, real, 0.0)
        w22 = tl.load(W_E6 + eid * 6 + 2, real, 0.0)
        w01 = tl.load(W_E6 + eid * 6 + 3, real, 0.0)
        w02 = tl.load(W_E6 + eid * 6 + 4, real, 0.0)
        w12 = tl.load(W_E6 + eid * 6 + 5, real, 0.0)

        f0, f1, f2 = _mv_sym3x3(
            w00, w11, w22, w01, w02, w12,
            x0_0 - tl.load(X1 + 0 * STRIDE_K + nbr * 3 + 0, real, 0.0),
            x0_1 - tl.load(X1 + 0 * STRIDE_K + nbr * 3 + 1, real, 0.0),
            x0_2 - tl.load(X1 + 0 * STRIDE_K + nbr * 3 + 2, real, 0.0),
        )
        y0_0 += f0
        y0_1 += f1
        y0_2 += f2
        if K > 1:
            f0, f1, f2 = _mv_sym3x3(
                w00, w11, w22, w01, w02, w12,
                x1_0 - tl.load(X1 + 1 * STRIDE_K + nbr * 3 + 0, real, 0.0),
                x1_1 - tl.load(X1 + 1 * STRIDE_K + nbr * 3 + 1, real, 0.0),
                x1_2 - tl.load(X1 + 1 * STRIDE_K + nbr * 3 + 2, real, 0.0),
            )
            y1_0 += f0
            y1_1 += f1
            y1_2 += f2
        if K > 2:
            f0, f1, f2 = _mv_sym3x3(
                w00, w11, w22, w01, w02, w12,
                x2_0 - tl.load(X1 + 2 * STRIDE_K + nbr * 3 + 0, real, 0.0),
                x2_1 - tl.load(X1 + 2 * STRIDE_K + nbr * 3 + 1, real, 0.0),
                x2_2 - tl.load(X1 + 2 * STRIDE_K + nbr * 3 + 2, real, 0.0),
            )
            y2_0 += f0
            y2_1 += f1
            y2_2 += f2
        if K > 3:
            f0, f1, f2 = _mv_sym3x3(
                w00, w11, w22, w01, w02, w12,
                x3_0 - tl.load(X1 + 3 * STRIDE_K + nbr * 3 + 0, real, 0.0),
                x3_1 - tl.load(X1 + 3 * STRIDE_K + nbr * 3 + 1, real, 0.0),
                x3_2 - tl.load(X1 + 3 * STRIDE_K + nbr * 3 + 2, real, 0.0),
            )
            y3_0 += f0
            y3_1 += f1
            y3_2 += f2

    d00 = tl.load(D_V_INV6 + rows * 6 + 0, valid, 0.0)
    d11 = tl.load(D_V_INV6 + rows * 6 + 1, valid, 0.0)
    d22 = tl.load(D_V_INV6 + rows * 6 + 2, valid, 0.0)
    d01 = tl.load(D_V_INV6 + rows * 6 + 3, valid, 0.0)
    d02 = tl.load(D_V_INV6 + rows * 6 + 4, valid, 0.0)
    d12 = tl.load(D_V_INV6 + rows * 6 + 5, valid, 0.0)

    # col 0
    r0_0 = tl.load(R + 0 * STRIDE_K + rows * 3 + 0, free, 0.0)
    r0_1 = tl.load(R + 0 * STRIDE_K + rows * 3 + 1, free, 0.0)
    r0_2 = tl.load(R + 0 * STRIDE_K + rows * 3 + 2, free, 0.0)
    u0, u1, u2 = _mv_sym3x3(d00, d11, d22, d01, d02, d12, r0_0 - y0_0, r0_1 - y0_1, r0_2 - y0_2)
    z0 = tl.where(free, (x0_0 + omega * u0).to(PTYPE), zero)
    z1 = tl.where(free, (x0_1 + omega * u1).to(PTYPE), zero)
    z2 = tl.where(free, (x0_2 + omega * u2).to(PTYPE), zero)
    tl.store(Z_OUT + 0 * STRIDE_K + rows * 3 + 0, z0, valid)
    tl.store(Z_OUT + 0 * STRIDE_K + rows * 3 + 1, z1, valid)
    tl.store(Z_OUT + 0 * STRIDE_K + rows * 3 + 2, z2, valid)
    tl.store(RZ_PARTS + 0 * PARTS + pid, tl.sum(r0_0.to(tl.float64) * z0.to(tl.float64) + r0_1.to(tl.float64) * z1.to(tl.float64) + r0_2.to(tl.float64) * z2.to(tl.float64), 0))

    if K > 1:
        r1_0 = tl.load(R + 1 * STRIDE_K + rows * 3 + 0, free, 0.0)
        r1_1 = tl.load(R + 1 * STRIDE_K + rows * 3 + 1, free, 0.0)
        r1_2 = tl.load(R + 1 * STRIDE_K + rows * 3 + 2, free, 0.0)
        u0, u1, u2 = _mv_sym3x3(d00, d11, d22, d01, d02, d12, r1_0 - y1_0, r1_1 - y1_1, r1_2 - y1_2)
        z0 = tl.where(free, (x1_0 + omega * u0).to(PTYPE), zero)
        z1 = tl.where(free, (x1_1 + omega * u1).to(PTYPE), zero)
        z2 = tl.where(free, (x1_2 + omega * u2).to(PTYPE), zero)
        tl.store(Z_OUT + 1 * STRIDE_K + rows * 3 + 0, z0, valid)
        tl.store(Z_OUT + 1 * STRIDE_K + rows * 3 + 1, z1, valid)
        tl.store(Z_OUT + 1 * STRIDE_K + rows * 3 + 2, z2, valid)
        tl.store(RZ_PARTS + 1 * PARTS + pid, tl.sum(r1_0.to(tl.float64) * z0.to(tl.float64) + r1_1.to(tl.float64) * z1.to(tl.float64) + r1_2.to(tl.float64) * z2.to(tl.float64), 0))

    if K > 2:
        r2_0 = tl.load(R + 2 * STRIDE_K + rows * 3 + 0, free, 0.0)
        r2_1 = tl.load(R + 2 * STRIDE_K + rows * 3 + 1, free, 0.0)
        r2_2 = tl.load(R + 2 * STRIDE_K + rows * 3 + 2, free, 0.0)
        u0, u1, u2 = _mv_sym3x3(d00, d11, d22, d01, d02, d12, r2_0 - y2_0, r2_1 - y2_1, r2_2 - y2_2)
        z0 = tl.where(free, (x2_0 + omega * u0).to(PTYPE), zero)
        z1 = tl.where(free, (x2_1 + omega * u1).to(PTYPE), zero)
        z2 = tl.where(free, (x2_2 + omega * u2).to(PTYPE), zero)
        tl.store(Z_OUT + 2 * STRIDE_K + rows * 3 + 0, z0, valid)
        tl.store(Z_OUT + 2 * STRIDE_K + rows * 3 + 1, z1, valid)
        tl.store(Z_OUT + 2 * STRIDE_K + rows * 3 + 2, z2, valid)
        tl.store(RZ_PARTS + 2 * PARTS + pid, tl.sum(r2_0.to(tl.float64) * z0.to(tl.float64) + r2_1.to(tl.float64) * z1.to(tl.float64) + r2_2.to(tl.float64) * z2.to(tl.float64), 0))

    if K > 3:
        r3_0 = tl.load(R + 3 * STRIDE_K + rows * 3 + 0, free, 0.0)
        r3_1 = tl.load(R + 3 * STRIDE_K + rows * 3 + 1, free, 0.0)
        r3_2 = tl.load(R + 3 * STRIDE_K + rows * 3 + 2, free, 0.0)
        u0, u1, u2 = _mv_sym3x3(d00, d11, d22, d01, d02, d12, r3_0 - y3_0, r3_1 - y3_1, r3_2 - y3_2)
        z0 = tl.where(free, (x3_0 + omega * u0).to(PTYPE), zero)
        z1 = tl.where(free, (x3_1 + omega * u1).to(PTYPE), zero)
        z2 = tl.where(free, (x3_2 + omega * u2).to(PTYPE), zero)
        tl.store(Z_OUT + 3 * STRIDE_K + rows * 3 + 0, z0, valid)
        tl.store(Z_OUT + 3 * STRIDE_K + rows * 3 + 1, z1, valid)
        tl.store(Z_OUT + 3 * STRIDE_K + rows * 3 + 2, z2, valid)
        tl.store(RZ_PARTS + 3 * PARTS + pid, tl.sum(r3_0.to(tl.float64) * z0.to(tl.float64) + r3_1.to(tl.float64) * z1.to(tl.float64) + r3_2.to(tl.float64) * z2.to(tl.float64), 0))


@triton.jit
def sa_postsmooth_from_ax_kernel(
    R, X1, AX, D_V_INV6, PIN, RES2_OUT, Z_OUT,
    N, STRIDE_K, OMEGA, K: tl.constexpr, ROWS: tl.constexpr,
):
    """Compute ``RES2 = R - AX`` and ``Z = X1 + OMEGA * D_v_inv @ RES2`` (used when B > 0 or J > 0)."""
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    valid = rows < N
    free = valid & (tl.load(PIN + rows, valid, 1) == 0)

    d00 = tl.load(D_V_INV6 + rows * 6 + 0, valid, 0.0)
    d11 = tl.load(D_V_INV6 + rows * 6 + 1, valid, 0.0)
    d22 = tl.load(D_V_INV6 + rows * 6 + 2, valid, 0.0)
    d01 = tl.load(D_V_INV6 + rows * 6 + 3, valid, 0.0)
    d02 = tl.load(D_V_INV6 + rows * 6 + 4, valid, 0.0)
    d12 = tl.load(D_V_INV6 + rows * 6 + 5, valid, 0.0)

    for k in tl.static_range(0, K):
        off = k * STRIDE_K + rows * 3
        e0 = tl.where(free, tl.load(R + off + 0, free, 0.0) - tl.load(AX + off + 0, free, 0.0), 0.0)
        e1 = tl.where(free, tl.load(R + off + 1, free, 0.0) - tl.load(AX + off + 1, free, 0.0), 0.0)
        e2 = tl.where(free, tl.load(R + off + 2, free, 0.0) - tl.load(AX + off + 2, free, 0.0), 0.0)
        tl.store(RES2_OUT + off + 0, e0, valid)
        tl.store(RES2_OUT + off + 1, e1, valid)
        tl.store(RES2_OUT + off + 2, e2, valid)
        u0, u1, u2 = _mv_sym3x3(d00, d11, d22, d01, d02, d12, e0, e1, e2)
        tl.store(Z_OUT + off + 0, tl.where(free, tl.load(X1 + off + 0, free, 0.0) + OMEGA * u0, 0.0), valid)
        tl.store(Z_OUT + off + 1, tl.where(free, tl.load(X1 + off + 1, free, 0.0) + OMEGA * u1, 0.0), valid)
        tl.store(Z_OUT + off + 2, tl.where(free, tl.load(X1 + off + 2, free, 0.0) + OMEGA * u2, 0.0), valid)


@triton.jit
def sa_dot_parts_kernel(A, B, OUT_PARTS, N, STRIDE_K, PARTS, K: tl.constexpr, ROWS: tl.constexpr):
    """Deterministic per-block float64 dot product ``sum(A * B)`` across ``K`` columns into ``OUT_PARTS[k, pid]``."""
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    valid = rows < N
    for k in tl.static_range(0, K):
        off = k * STRIDE_K + rows * 3
        d = (
            tl.load(A + off + 0, valid, 0.0).to(tl.float64) * tl.load(B + off + 0, valid, 0.0).to(tl.float64)
            + tl.load(A + off + 1, valid, 0.0).to(tl.float64) * tl.load(B + off + 1, valid, 0.0).to(tl.float64)
            + tl.load(A + off + 2, valid, 0.0).to(tl.float64) * tl.load(B + off + 2, valid, 0.0).to(tl.float64)
        )
        tl.store(OUT_PARTS + k * PARTS + pid, tl.sum(d, 0))


@triton.jit
def sa_cg_init_p_kernel(Z, P, N, STRIDE_K, K: tl.constexpr, ROWS: tl.constexpr):
    """Copy ``P = Z`` (initial ``RZ_PARTS`` is already populated deterministically by the first V-cycle)."""
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    valid = rows < N
    for k in tl.static_range(0, K):
        off = k * STRIDE_K + rows * 3
        tl.store(P + off + 0, tl.load(Z + off + 0, valid, 0.0), valid)
        tl.store(P + off + 1, tl.load(Z + off + 1, valid, 0.0), valid)
        tl.store(P + off + 2, tl.load(Z + off + 2, valid, 0.0), valid)


@triton.jit
def sa_cg_spmv_pap_fused_kernel(
    P, SA_NBR, SA_EID, SA_BDEG, W_E6, INERT, K_CONTACT6, PIN,
    AP_OUT, PAP_PARTS, N, F_PAD, E_SENT, STRIDE_K, PARTS,
    BM: tl.constexpr, K: tl.constexpr, PCG_F32: tl.constexpr = False,
):
    """Fused ``AP = H_surr @ P`` + ``PAP_PARTS = sum(P * AP)`` (B=0, J=0)."""
    PTYPE: tl.constexpr = tl.float32 if PCG_F32 else tl.float64
    zero = tl.full((), 0.0, PTYPE)
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    valid = rows < N
    free = valid & (tl.load(PIN + rows, valid, 1) == 0)
    deg_limit = tl.load(SA_BDEG + pid)

    m_d = tl.maximum(tl.load(INERT + rows, valid, 1.0).to(PTYPE), tl.full((), 1e-12, PTYPE))
    c00 = tl.load(K_CONTACT6 + rows * 6 + 0, valid, 0.0) + m_d
    c11 = tl.load(K_CONTACT6 + rows * 6 + 1, valid, 0.0) + m_d
    c22 = tl.load(K_CONTACT6 + rows * 6 + 2, valid, 0.0) + m_d
    c01 = tl.load(K_CONTACT6 + rows * 6 + 3, valid, 0.0)
    c02 = tl.load(K_CONTACT6 + rows * 6 + 4, valid, 0.0)
    c12 = tl.load(K_CONTACT6 + rows * 6 + 5, valid, 0.0)

    x0_0 = tl.load(P + 0 * STRIDE_K + rows * 3 + 0, free, 0.0)
    x0_1 = tl.load(P + 0 * STRIDE_K + rows * 3 + 1, free, 0.0)
    x0_2 = tl.load(P + 0 * STRIDE_K + rows * 3 + 2, free, 0.0)
    y0_0, y0_1, y0_2 = _mv_sym3x3(c00, c11, c22, c01, c02, c12, x0_0, x0_1, x0_2)

    x1_0 = tl.load(P + 1 * STRIDE_K + rows * 3 + 0, free, 0.0) if K > 1 else x0_0 * 0.0
    x1_1 = tl.load(P + 1 * STRIDE_K + rows * 3 + 1, free, 0.0) if K > 1 else x0_0 * 0.0
    x1_2 = tl.load(P + 1 * STRIDE_K + rows * 3 + 2, free, 0.0) if K > 1 else x0_0 * 0.0
    y1_0, y1_1, y1_2 = _mv_sym3x3(c00, c11, c22, c01, c02, c12, x1_0, x1_1, x1_2)

    x2_0 = tl.load(P + 2 * STRIDE_K + rows * 3 + 0, free, 0.0) if K > 2 else x0_0 * 0.0
    x2_1 = tl.load(P + 2 * STRIDE_K + rows * 3 + 1, free, 0.0) if K > 2 else x0_0 * 0.0
    x2_2 = tl.load(P + 2 * STRIDE_K + rows * 3 + 2, free, 0.0) if K > 2 else x0_0 * 0.0
    y2_0, y2_1, y2_2 = _mv_sym3x3(c00, c11, c22, c01, c02, c12, x2_0, x2_1, x2_2)

    x3_0 = tl.load(P + 3 * STRIDE_K + rows * 3 + 0, free, 0.0) if K > 3 else x0_0 * 0.0
    x3_1 = tl.load(P + 3 * STRIDE_K + rows * 3 + 1, free, 0.0) if K > 3 else x0_0 * 0.0
    x3_2 = tl.load(P + 3 * STRIDE_K + rows * 3 + 2, free, 0.0) if K > 3 else x0_0 * 0.0
    y3_0, y3_1, y3_2 = _mv_sym3x3(c00, c11, c22, c01, c02, c12, x3_0, x3_1, x3_2)

    for slot in range(deg_limit):
        nbr = tl.load(SA_NBR + slot * F_PAD + rows)
        eid = tl.load(SA_EID + slot * F_PAD + rows)
        real = free & (eid != E_SENT)
        w00 = tl.load(W_E6 + eid * 6 + 0, real, 0.0)
        w11 = tl.load(W_E6 + eid * 6 + 1, real, 0.0)
        w22 = tl.load(W_E6 + eid * 6 + 2, real, 0.0)
        w01 = tl.load(W_E6 + eid * 6 + 3, real, 0.0)
        w02 = tl.load(W_E6 + eid * 6 + 4, real, 0.0)
        w12 = tl.load(W_E6 + eid * 6 + 5, real, 0.0)

        f0, f1, f2 = _mv_sym3x3(
            w00, w11, w22, w01, w02, w12,
            x0_0 - tl.load(P + 0 * STRIDE_K + nbr * 3 + 0, real, 0.0),
            x0_1 - tl.load(P + 0 * STRIDE_K + nbr * 3 + 1, real, 0.0),
            x0_2 - tl.load(P + 0 * STRIDE_K + nbr * 3 + 2, real, 0.0),
        )
        y0_0 += f0
        y0_1 += f1
        y0_2 += f2
        if K > 1:
            f0, f1, f2 = _mv_sym3x3(
                w00, w11, w22, w01, w02, w12,
                x1_0 - tl.load(P + 1 * STRIDE_K + nbr * 3 + 0, real, 0.0),
                x1_1 - tl.load(P + 1 * STRIDE_K + nbr * 3 + 1, real, 0.0),
                x1_2 - tl.load(P + 1 * STRIDE_K + nbr * 3 + 2, real, 0.0),
            )
            y1_0 += f0
            y1_1 += f1
            y1_2 += f2
        if K > 2:
            f0, f1, f2 = _mv_sym3x3(
                w00, w11, w22, w01, w02, w12,
                x2_0 - tl.load(P + 2 * STRIDE_K + nbr * 3 + 0, real, 0.0),
                x2_1 - tl.load(P + 2 * STRIDE_K + nbr * 3 + 1, real, 0.0),
                x2_2 - tl.load(P + 2 * STRIDE_K + nbr * 3 + 2, real, 0.0),
            )
            y2_0 += f0
            y2_1 += f1
            y2_2 += f2
        if K > 3:
            f0, f1, f2 = _mv_sym3x3(
                w00, w11, w22, w01, w02, w12,
                x3_0 - tl.load(P + 3 * STRIDE_K + nbr * 3 + 0, real, 0.0),
                x3_1 - tl.load(P + 3 * STRIDE_K + nbr * 3 + 1, real, 0.0),
                x3_2 - tl.load(P + 3 * STRIDE_K + nbr * 3 + 2, real, 0.0),
            )
            y3_0 += f0
            y3_1 += f1
            y3_2 += f2

    y0_0 = tl.where(free, y0_0, zero)
    y0_1 = tl.where(free, y0_1, zero)
    y0_2 = tl.where(free, y0_2, zero)
    tl.store(AP_OUT + 0 * STRIDE_K + rows * 3 + 0, y0_0, valid)
    tl.store(AP_OUT + 0 * STRIDE_K + rows * 3 + 1, y0_1, valid)
    tl.store(AP_OUT + 0 * STRIDE_K + rows * 3 + 2, y0_2, valid)
    tl.store(PAP_PARTS + 0 * PARTS + pid, tl.sum(x0_0.to(tl.float64) * y0_0.to(tl.float64) + x0_1.to(tl.float64) * y0_1.to(tl.float64) + x0_2.to(tl.float64) * y0_2.to(tl.float64), 0))

    if K > 1:
        y1_0 = tl.where(free, y1_0, zero)
        y1_1 = tl.where(free, y1_1, zero)
        y1_2 = tl.where(free, y1_2, zero)
        tl.store(AP_OUT + 1 * STRIDE_K + rows * 3 + 0, y1_0, valid)
        tl.store(AP_OUT + 1 * STRIDE_K + rows * 3 + 1, y1_1, valid)
        tl.store(AP_OUT + 1 * STRIDE_K + rows * 3 + 2, y1_2, valid)
        tl.store(PAP_PARTS + 1 * PARTS + pid, tl.sum(x1_0.to(tl.float64) * y1_0.to(tl.float64) + x1_1.to(tl.float64) * y1_1.to(tl.float64) + x1_2.to(tl.float64) * y1_2.to(tl.float64), 0))
    if K > 2:
        y2_0 = tl.where(free, y2_0, zero)
        y2_1 = tl.where(free, y2_1, zero)
        y2_2 = tl.where(free, y2_2, zero)
        tl.store(AP_OUT + 2 * STRIDE_K + rows * 3 + 0, y2_0, valid)
        tl.store(AP_OUT + 2 * STRIDE_K + rows * 3 + 1, y2_1, valid)
        tl.store(AP_OUT + 2 * STRIDE_K + rows * 3 + 2, y2_2, valid)
        tl.store(PAP_PARTS + 2 * PARTS + pid, tl.sum(x2_0.to(tl.float64) * y2_0.to(tl.float64) + x2_1.to(tl.float64) * y2_1.to(tl.float64) + x2_2.to(tl.float64) * y2_2.to(tl.float64), 0))
    if K > 3:
        y3_0 = tl.where(free, y3_0, zero)
        y3_1 = tl.where(free, y3_1, zero)
        y3_2 = tl.where(free, y3_2, zero)
        tl.store(AP_OUT + 3 * STRIDE_K + rows * 3 + 0, y3_0, valid)
        tl.store(AP_OUT + 3 * STRIDE_K + rows * 3 + 1, y3_1, valid)
        tl.store(AP_OUT + 3 * STRIDE_K + rows * 3 + 2, y3_2, valid)
        tl.store(PAP_PARTS + 3 * PARTS + pid, tl.sum(x3_0.to(tl.float64) * y3_0.to(tl.float64) + x3_1.to(tl.float64) * y3_1.to(tl.float64) + x3_2.to(tl.float64) * y3_2.to(tl.float64), 0))


@triton.jit
def sa_cg_update_xr_presmooth_kernel(
    X, R, P, AP, D_V_INV6, PIN, X0, RZ_PARTS, PAP_PARTS, ACTIVE_OUT, RC_BUF,
    N, STRIDE_K, OMEGA, SA_PARTS,
    M_C: tl.constexpr, M_C_PAD: tl.constexpr, K: tl.constexpr, ROWS: tl.constexpr, DO_PRESMOOTH: tl.constexpr,
    PCG_F32: tl.constexpr = False, RC_STRIPES: tl.constexpr = 1,
):
    """Fused CG ``x += alpha*p``, ``r -= alpha*ap``, optional next-V-cycle presmooth, and ``RC_BUF`` zeroing."""
    PTYPE: tl.constexpr = tl.float32 if PCG_F32 else tl.float64
    zero = tl.full((), 0.0, PTYPE)
    omega = tl.full((), 1.0, PTYPE) * OMEGA
    pid = tl.program_id(0)
    if DO_PRESMOOTH and (pid == 0):
        m_offs = tl.arange(0, M_C_PAD)
        mm = m_offs < M_C
        z64 = tl.zeros((M_C_PAD,), tl.float64)
        for s in tl.static_range(0, RC_STRIPES):
            sb = s * (M_C * K)
            for k in tl.static_range(0, K):
                tl.store(RC_BUF + sb + m_offs * K + k, z64, mm)
    rows = pid * ROWS + tl.arange(0, ROWS)
    valid = rows < N
    free = valid & (tl.load(PIN + rows, valid, 1) == 0)

    if DO_PRESMOOTH:
        d00 = tl.load(D_V_INV6 + rows * 6 + 0, valid, 0.0)
        d11 = tl.load(D_V_INV6 + rows * 6 + 1, valid, 0.0)
        d22 = tl.load(D_V_INV6 + rows * 6 + 2, valid, 0.0)
        d01 = tl.load(D_V_INV6 + rows * 6 + 3, valid, 0.0)
        d02 = tl.load(D_V_INV6 + rows * 6 + 4, valid, 0.0)
        d12 = tl.load(D_V_INV6 + rows * 6 + 5, valid, 0.0)
    else:
        z0 = tl.zeros((ROWS,), PTYPE)
        d00, d11, d22, d01, d02, d12 = z0, z0, z0, z0, z0, z0

    for k in tl.static_range(0, K):
        rz = tl.zeros((), tl.float64)
        pap = tl.zeros((), tl.float64)
        for p0 in range(0, SA_PARTS, 64):
            p = p0 + tl.arange(0, 64)
            pm = p < SA_PARTS
            rz += tl.sum(tl.load(RZ_PARTS + k * SA_PARTS + p, pm, 0.0), 0)
            pap += tl.sum(tl.load(PAP_PARTS + k * SA_PARTS + p, pm, 0.0), 0)
        active = (rz > 1e-28) & (pap > 1e-28)
        alpha = tl.where(active, rz / tl.maximum(pap, 1e-30), 0.0).to(PTYPE)
        if pid == 0:
            tl.store(ACTIVE_OUT + k, active.to(tl.uint8))

        off = k * STRIDE_K + rows * 3
        p0 = tl.load(P + off + 0, free, 0.0)
        p1 = tl.load(P + off + 1, free, 0.0)
        p2 = tl.load(P + off + 2, free, 0.0)
        ap0 = tl.load(AP + off + 0, free, 0.0)
        ap1 = tl.load(AP + off + 1, free, 0.0)
        ap2 = tl.load(AP + off + 2, free, 0.0)

        tl.store(X + off + 0, tl.where(free, tl.load(X + off + 0, free, 0.0) + alpha * p0, zero), valid)
        tl.store(X + off + 1, tl.where(free, tl.load(X + off + 1, free, 0.0) + alpha * p1, zero), valid)
        tl.store(X + off + 2, tl.where(free, tl.load(X + off + 2, free, 0.0) + alpha * p2, zero), valid)

        nr0 = tl.where(free, tl.load(R + off + 0, free, 0.0) - alpha * ap0, zero)
        nr1 = tl.where(free, tl.load(R + off + 1, free, 0.0) - alpha * ap1, zero)
        nr2 = tl.where(free, tl.load(R + off + 2, free, 0.0) - alpha * ap2, zero)
        tl.store(R + off + 0, nr0, valid)
        tl.store(R + off + 1, nr1, valid)
        tl.store(R + off + 2, nr2, valid)

        if DO_PRESMOOTH:
            u0, u1, u2 = _mv_sym3x3(d00, d11, d22, d01, d02, d12, nr0, nr1, nr2)
            tl.store(X0 + off + 0, tl.where(free, (omega * u0).to(PTYPE), zero), valid)
            tl.store(X0 + off + 1, tl.where(free, (omega * u1).to(PTYPE), zero), valid)
            tl.store(X0 + off + 2, tl.where(free, (omega * u2).to(PTYPE), zero), valid)


@triton.jit
def sa_cg_update_p_kernel(
    Z, P, RZ_CUR_PARTS, RZ_NEXT_PARTS, ACTIVE_IN,
    N, STRIDE_K, SA_PARTS, K: tl.constexpr, ROWS: tl.constexpr,
    PCG_F32: tl.constexpr = False,
):
    """Race-free deterministic CG ``beta = rz_next / rz_cur``, ``p = z + beta * p`` (ping-pong rz_cur/rz_next)."""
    PTYPE: tl.constexpr = tl.float32 if PCG_F32 else tl.float64
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    valid = rows < N

    for k in tl.static_range(0, K):
        rz_old = tl.zeros((), tl.float64)
        rz_new = tl.zeros((), tl.float64)
        for p0 in range(0, SA_PARTS, 64):
            p = p0 + tl.arange(0, 64)
            pm = p < SA_PARTS
            rz_old += tl.sum(tl.load(RZ_CUR_PARTS + k * SA_PARTS + p, pm, 0.0), 0)
            rz_new += tl.sum(tl.load(RZ_NEXT_PARTS + k * SA_PARTS + p, pm, 0.0), 0)
        active = (tl.load(ACTIVE_IN + k) != 0) & (rz_new > 1e-28)
        beta = tl.where(active, rz_new / tl.maximum(rz_old, 1e-30), 0.0).to(PTYPE)
        off = k * STRIDE_K + rows * 3
        tl.store(P + off + 0, tl.load(Z + off + 0, valid, 0.0) + beta * tl.load(P + off + 0, valid, 0.0), valid)
        tl.store(P + off + 1, tl.load(Z + off + 1, valid, 0.0) + beta * tl.load(P + off + 1, valid, 0.0), valid)
        tl.store(P + off + 2, tl.load(Z + off + 2, valid, 0.0) + beta * tl.load(P + off + 2, valid, 0.0), valid)


# ---------------------------------------------------------------------------
# 4. Exact O(W) Two-Loop L-BFGS + Handoff + Momentum Conservation Kernels
# ---------------------------------------------------------------------------


@triton.jit
def sa_lbfgs_bwd_scalars_kernel(
    G_RAW, SG_RAW, VALID, PTR, KSCALAR, STEP_IN_FRAME, BLEND_META,
    IDX_W, RHO_W, ALPHAS_W, SY_W, OK_W,
    M: tl.constexpr, W: tl.constexpr, BASE_W: tl.constexpr = 8, UPDATE_STEP: tl.constexpr = True,
):
    """Single-block exact Nocedal-Wright backward recurrence using Stage-0 ``G_RAW`` & ``SG_RAW``."""
    cur_step = tl.load(STEP_IN_FRAME)
    if UPDATE_STEP:
        is_fb = tl.load(KSCALAR + 0) > 0.5
        next_step = tl.where(is_fb, tl.zeros((), tl.int64), cur_step + 1)
        tl.store(STEP_IN_FRAME, next_step)
    else:
        next_step = cur_step

    secant_lim = tl.load(BLEND_META + 7) > 0.5
    ptr_v = tl.load(PTR)
    # Pass 1: chronological window indices & candidate mask (for exact G_RAW symmetry check)
    cand_cnt = tl.zeros((), tl.int32)
    for i in range(W):
        idx = (ptr_v - W + i + 4 * M) % M
        tl.store(IDX_W + i, idx)
        v_i = tl.load(VALID + idx) != 0
        skip0 = (idx == 0) & (next_step <= M)
        cand_i = v_i & (~skip0)
        tl.store(OK_W + i, cand_i.to(tl.uint8))
        cand_cnt += cand_i.to(tl.int32)
    tl.debug_barrier()

    # Exact symmetry ratio ||G_w - G_w^T||_F / ||G_w||_F over active candidate slots (only needed when secant_lim)
    ext_sym_ok = tl.zeros((), tl.int1)
    if secant_lim:
        diff_sq = tl.zeros((), tl.float64)
        norm_sq = tl.zeros((), tl.float64)
        for i in range(W):
            if tl.load(OK_W + i) != 0:
                idx_i = tl.load(IDX_W + i)
                for j in range(W):
                    if tl.load(OK_W + j) != 0:
                        idx_j = tl.load(IDX_W + j)
                        gij = tl.load(G_RAW + idx_i * M + idx_j)
                        gji = tl.load(G_RAW + idx_j * M + idx_i)
                        d = gij - gji
                        diff_sq += d * d
                        norm_sq += gij * gij
        asym_w = tl.sqrt(diff_sq) / tl.maximum(tl.sqrt(norm_sq), 1e-18)
        ext_sym_ok = (cand_cnt >= 4) & (asym_w < 0.03)

    # Pass 2: finalize sy_w, ok_w, rho_w
    for i in range(W):
        idx = tl.load(IDX_W + i)
        cand_i = tl.load(OK_W + i) != 0
        sy = tl.load(G_RAW + idx * M + idx)
        in_base = i >= (W - BASE_W)
        ok = cand_i & (sy > 1e-24) & tl.where(secant_lim, ext_sym_ok, in_base)
        rho = tl.where(ok, 1.0 / tl.maximum(sy, 1e-24), 0.0)
        tl.store(SY_W + i, sy)
        tl.store(OK_W + i, ok.to(tl.uint8))
        tl.store(RHO_W + i, rho)
    tl.debug_barrier()

    # Exact backward recurrence: a[i] = rho[i] * (sg[idx[i]] - sum_{j>i} a[j] * G[idx[i], idx[j]])
    for step in range(W):
        i = W - 1 - step
        idx_i = tl.load(IDX_W + i)
        rho_i = tl.load(RHO_W + i)
        dot = tl.load(SG_RAW + idx_i)
        for j in range(W):
            if j > i:
                idx_j = tl.load(IDX_W + j)
                a_j = tl.load(ALPHAS_W + j)
                dot -= a_j * tl.load(G_RAW + idx_i * M + idx_j)
        tl.store(ALPHAS_W + i, rho_i * dot)
        tl.debug_barrier()


@triton.jit
def sa_lbfgs_build_rhs_kernel(
    G64, G_EXACT_REM, Y_M, INERT, U_NN, PIN, IDX_W, ALPHAS_W, OK_W, BLEND_META,
    RHS_OUT, X_ZERO, N, N3, STRIDE_K,
    W: tl.constexpr, K: tl.constexpr, ROWS: tl.constexpr,
    PCG_F32: tl.constexpr = False, ALLOW_GALERKIN: tl.constexpr = True,
):
    """Build ``RHS = [rhs0, y_last, (f_nn)]`` (``rhs0 = g_exact_rem`` in Galerkin mode else ``q``) and zero ``X_ZERO``."""
    PTYPE: tl.constexpr = tl.float32 if PCG_F32 else tl.float64
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    valid = rows < N
    free = valid & (tl.load(PIN + rows, valid, 1) == 0)
    use_gal = (tl.load(BLEND_META + 6) > 0.5) if ALLOW_GALERKIN else False

    if use_gal:
        qx = tl.where(free, tl.load(G_EXACT_REM + rows * 3 + 0, valid, 0.0), 0.0)
        qy = tl.where(free, tl.load(G_EXACT_REM + rows * 3 + 1, valid, 0.0), 0.0)
        qz = tl.where(free, tl.load(G_EXACT_REM + rows * 3 + 2, valid, 0.0), 0.0)
    else:
        qx = tl.where(free, tl.load(G64 + rows * 3 + 0, valid, 0.0), 0.0)
        qy = tl.where(free, tl.load(G64 + rows * 3 + 1, valid, 0.0), 0.0)
        qz = tl.where(free, tl.load(G64 + rows * 3 + 2, valid, 0.0), 0.0)
        for i in range(W):
            if tl.load(OK_W + i) != 0:
                idx = tl.load(IDX_W + i)
                a_i = tl.load(ALPHAS_W + i)
                base = idx * N3 + rows * 3
                qx -= a_i * tl.load(Y_M + base + 0, free, 0.0)
                qy -= a_i * tl.load(Y_M + base + 1, free, 0.0)
                qz -= a_i * tl.load(Y_M + base + 2, free, 0.0)

    if tl.load(OK_W + (W - 1)) != 0:
        idx_last = tl.load(IDX_W + (W - 1))
        b_last = idx_last * N3 + rows * 3
        ylx = tl.where(free, tl.load(Y_M + b_last + 0, free, 0.0), 0.0)
        yly = tl.where(free, tl.load(Y_M + b_last + 1, free, 0.0), 0.0)
        ylz = tl.where(free, tl.load(Y_M + b_last + 2, free, 0.0), 0.0)
    else:
        ylx = tl.zeros((ROWS,), tl.float64)
        yly = tl.zeros((ROWS,), tl.float64)
        ylz = tl.zeros((ROWS,), tl.float64)

    tl.store(RHS_OUT + 0 * STRIDE_K + rows * 3 + 0, tl.where(free, qx, 0.0).to(PTYPE), valid)
    tl.store(RHS_OUT + 0 * STRIDE_K + rows * 3 + 1, tl.where(free, qy, 0.0).to(PTYPE), valid)
    tl.store(RHS_OUT + 0 * STRIDE_K + rows * 3 + 2, tl.where(free, qz, 0.0).to(PTYPE), valid)
    tl.store(RHS_OUT + 1 * STRIDE_K + rows * 3 + 0, ylx.to(PTYPE), valid)
    tl.store(RHS_OUT + 1 * STRIDE_K + rows * 3 + 1, yly.to(PTYPE), valid)
    tl.store(RHS_OUT + 1 * STRIDE_K + rows * 3 + 2, ylz.to(PTYPE), valid)

    if K > 2:
        d_s = tl.load(INERT + rows, valid, 1.0).to(tl.float64)
        ux = tl.load(U_NN + rows * 3 + 0, free, 0.0).to(tl.float64) * d_s
        uy = tl.load(U_NN + rows * 3 + 1, free, 0.0).to(tl.float64) * d_s
        uz = tl.load(U_NN + rows * 3 + 2, free, 0.0).to(tl.float64) * d_s
        tl.store(RHS_OUT + 2 * STRIDE_K + rows * 3 + 0, tl.where(free, ux, 0.0).to(PTYPE), valid)
        tl.store(RHS_OUT + 2 * STRIDE_K + rows * 3 + 1, tl.where(free, uy, 0.0).to(PTYPE), valid)
        tl.store(RHS_OUT + 2 * STRIDE_K + rows * 3 + 2, tl.where(free, uz, 0.0).to(PTYPE), valid)

    z = tl.zeros((ROWS,), PTYPE)
    for k in tl.static_range(0, K):
        off = k * STRIDE_K + rows * 3
        tl.store(X_ZERO + off + 0, z, valid)
        tl.store(X_ZERO + off + 1, z, valid)
        tl.store(X_ZERO + off + 2, z, valid)


@triton.jit
def sa_lbfgs_fwd_dots_kernel(
    SOL, Y_M, IDX_W, OK_W, YR_PARTS, YHY_PARTS,
    N, N3, STRIDE_K, PARTS, W: tl.constexpr, ROWS: tl.constexpr,
):
    """Per-part reductions for ``yr[i] = y_w[i] . r_0`` and ``yhy = y_last . hy_last`` (skips invalid slots)."""
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    valid = rows < N

    r0x = tl.load(SOL + 0 * STRIDE_K + rows * 3 + 0, valid, 0.0).to(tl.float64)
    r0y = tl.load(SOL + 0 * STRIDE_K + rows * 3 + 1, valid, 0.0).to(tl.float64)
    r0z = tl.load(SOL + 0 * STRIDE_K + rows * 3 + 2, valid, 0.0).to(tl.float64)
    hyx = tl.load(SOL + 1 * STRIDE_K + rows * 3 + 0, valid, 0.0).to(tl.float64)
    hyy = tl.load(SOL + 1 * STRIDE_K + rows * 3 + 1, valid, 0.0).to(tl.float64)
    hyz = tl.load(SOL + 1 * STRIDE_K + rows * 3 + 2, valid, 0.0).to(tl.float64)

    for i in range(W):
        if tl.load(OK_W + i) != 0:
            idx = tl.load(IDX_W + i)
            base = idx * N3 + rows * 3
            yx = tl.load(Y_M + base + 0, valid, 0.0)
            yy = tl.load(Y_M + base + 1, valid, 0.0)
            yz = tl.load(Y_M + base + 2, valid, 0.0)
            tl.store(YR_PARTS + i * PARTS + pid, tl.sum(yx * r0x + yy * r0y + yz * r0z, 0))
            if i == W - 1:
                tl.store(YHY_PARTS + pid, tl.sum(yx * hyx + yy * hyy + yz * hyz, 0))
        else:
            tl.store(YR_PARTS + i * PARTS + pid, 0.0)
            if i == W - 1:
                tl.store(YHY_PARTS + pid, 0.0)


@triton.jit
def sa_lbfgs_fwd_scalars_kernel(
    G_RAW, IDX_W, RHO_W, ALPHAS_W, SY_W, OK_W, YR_PARTS, YHY_PARTS, BLEND_META,
    CFWD_W, GAMMA_OUT, NPARTS, GAMMA_MIN, GAMMA_MAX, GAMMA_MAX_GAL, INIT_STEP,
    M: tl.constexpr, M_PAD: tl.constexpr, W: tl.constexpr, PARTS: tl.constexpr,
    ALLOW_GALERKIN: tl.constexpr = True,
):
    """Single-block exact Nocedal-Wright forward recurrence producing ``gamma`` and ``c_fwd``."""
    p = tl.arange(0, PARTS)
    pm = p < NPARTS
    yhy = tl.sum(tl.load(YHY_PARTS + p, pm, 0.0), 0)
    sy_last = tl.load(SY_W + (W - 1))
    has_last = tl.load(OK_W + (W - 1)) != 0
    bb2_ok = has_last & (yhy > 1e-24) & (sy_last > 1e-24)
    use_gal = (tl.load(BLEND_META + 6) > 0.5) if ALLOW_GALERKIN else False
    secant_lim = tl.load(BLEND_META + 7) > 0.5
    eff_init = tl.where(secant_lim, 0.20, INIT_STEP)
    fb_gamma = tl.where(use_gal, 0.50, eff_init)
    eff_gmax = tl.where(use_gal, GAMMA_MAX_GAL, GAMMA_MAX)
    gamma = tl.where(
        bb2_ok,
        tl.minimum(tl.maximum(sy_last / tl.maximum(yhy, 1e-24), GAMMA_MIN), eff_gmax),
        fb_gamma,
    )
    tl.store(GAMMA_OUT, gamma)

    for i in range(W):
        idx_i = tl.load(IDX_W + i)
        rho_i = tl.load(RHO_W + i)
        yr_i = tl.sum(tl.load(YR_PARTS + i * PARTS + p, pm, 0.0), 0)
        dot = gamma * yr_i
        for j in range(W):
            if j < i:
                idx_j = tl.load(IDX_W + j)
                cf_j = tl.load(CFWD_W + j)
                dot += cf_j * tl.load(G_RAW + idx_j * M + idx_i)
        b_i = rho_i * dot
        tl.store(CFWD_W + i, tl.load(ALPHAS_W + i) - b_i)
        tl.debug_barrier()


@triton.jit
def sa_gal_prep_yz_kernel(
    SOL, PIN, GAMMA_IN, Y_M, VALID, BLEND_META, Z64, GAL_YZ_PARTS, N, N3, STRIDE_K, NPARTS,
    M: tl.constexpr, ROWS: tl.constexpr,
):
    """Fused ``z_gal = -gamma * sol[:, :, 0]`` and deterministic per-block ``GAL_YZ_PARTS = Y_M @ z_gal``."""
    if tl.load(BLEND_META + 6) <= 0.5:
        return
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    valid = rows < N
    free = valid & (tl.load(PIN + rows, valid, 1) == 0)
    neg_g = -tl.load(GAMMA_IN)
    zx = tl.where(free, neg_g * tl.load(SOL + 0 * STRIDE_K + rows * 3 + 0, free, 0.0).to(tl.float64), 0.0)
    zy = tl.where(free, neg_g * tl.load(SOL + 0 * STRIDE_K + rows * 3 + 1, free, 0.0).to(tl.float64), 0.0)
    zz = tl.where(free, neg_g * tl.load(SOL + 0 * STRIDE_K + rows * 3 + 2, free, 0.0).to(tl.float64), 0.0)
    tl.store(Z64 + rows * 3 + 0, zx, valid)
    tl.store(Z64 + rows * 3 + 1, zy, valid)
    tl.store(Z64 + rows * 3 + 2, zz, valid)

    for j in range(M):
        if tl.load(VALID + j) != 0:
            base = j * N3 + rows * 3
            dot = (
                zx * tl.load(Y_M + base + 0, free, 0.0)
                + zy * tl.load(Y_M + base + 1, free, 0.0)
                + zz * tl.load(Y_M + base + 2, free, 0.0)
            )
            tl.store(GAL_YZ_PARTS + j * NPARTS + pid, tl.sum(dot, 0))


@triton.jit
def sa_gal_zproj_dots_kernel(
    Z64, S_M, C_Z, VALID, BLEND_META, G_EXACT_REM, PIN, Z_PROJ, GAL_STAT, N, N3,
    M: tl.constexpr, PARTS: tl.constexpr, ROWS: tl.constexpr,
):
    """Fused ``z_proj = S_M^T @ c_z`` + per-part float64 dots ``(z_n2, zo_n2, zo_g)`` for Galerkin SA-AMG."""
    if tl.load(BLEND_META + 6) <= 0.5:
        return
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    valid = rows < N
    free = valid & (tl.load(PIN + rows, valid, 1) == 0)

    px = tl.zeros((ROWS,), tl.float64)
    py = tl.zeros((ROWS,), tl.float64)
    pz = tl.zeros((ROWS,), tl.float64)
    for j in range(M):
        if tl.load(VALID + j) != 0:
            cj = tl.load(C_Z + j)
            if cj != 0.0:
                base = j * N3 + rows * 3
                px += cj * tl.load(S_M + base + 0, free, 0.0)
                py += cj * tl.load(S_M + base + 1, free, 0.0)
                pz += cj * tl.load(S_M + base + 2, free, 0.0)
    tl.store(Z_PROJ + rows * 3 + 0, px, valid)
    tl.store(Z_PROJ + rows * 3 + 1, py, valid)
    tl.store(Z_PROJ + rows * 3 + 2, pz, valid)

    zx = tl.load(Z64 + rows * 3 + 0, free, 0.0)
    zy = tl.load(Z64 + rows * 3 + 1, free, 0.0)
    zz = tl.load(Z64 + rows * 3 + 2, free, 0.0)
    ox = tl.where(free, zx - px, 0.0)
    oy = tl.where(free, zy - py, 0.0)
    oz = tl.where(free, zz - pz, 0.0)
    rx = tl.load(G_EXACT_REM + rows * 3 + 0, free, 0.0)
    ry = tl.load(G_EXACT_REM + rows * 3 + 1, free, 0.0)
    rz = tl.load(G_EXACT_REM + rows * 3 + 2, free, 0.0)
    tl.store(GAL_STAT + 0 * PARTS + pid, tl.sum(zx * zx + zy * zy + zz * zz, 0))
    tl.store(GAL_STAT + 1 * PARTS + pid, tl.sum(ox * ox + oy * oy + oz * oz, 0))
    tl.store(GAL_STAT + 2 * PARTS + pid, tl.sum(ox * rx + oy * ry + oz * rz, 0))


@triton.jit
def sa_lbfgs_assemble_stats_kernel(
    SOL, S_M, G64, U_SUB, Z64, Z_PROJ, GAL_STAT, BLEND_META, D_V_INV6, PIN, IDX_W, CFWD_W, OK_W, GAMMA_IN,
    P_AMG, AMG_STAT, N, N3, NPARTS, STRIDE_K, INIT_STEP,
    W: tl.constexpr, K: tl.constexpr, PARTS: tl.constexpr, ROWS: tl.constexpr,
    ALLOW_GALERKIN: tl.constexpr = True,
):
    """Assemble Galerkin ``u_sub + z_use`` or L-BFGS ``-(gamma * r_0 + sum_i c_fwd[i] * s_w[i])`` + guard stats.

    ``AMG_STAT`` float64[6, PARTS]:
      0: p . g, 1: max ||p||, 2: max ||-init_step * D_v^{-1} g||, 3: g . g, 4: gu_f, 5: max ||u_nn_filt||
    """
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    valid = rows < N
    free = valid & (tl.load(PIN + rows, valid, 1) == 0)
    use_gal = (tl.load(BLEND_META + 6) > 0.5) if ALLOW_GALERKIN else False

    if use_gal:
        p = tl.arange(0, PARTS)
        pm = p < NPARTS
        z_n2 = tl.sum(tl.load(GAL_STAT + 0 * PARTS + p, pm, 0.0), 0)
        zo_n2 = tl.sum(tl.load(GAL_STAT + 1 * PARTS + p, pm, 0.0), 0)
        zo_g = tl.sum(tl.load(GAL_STAT + 2 * PARTS + p, pm, 0.0), 0)
        zo_bad = (zo_g >= 0.0) | (zo_n2 > 9.0 * z_n2)
        zx = tl.load(Z64 + rows * 3 + 0, free, 0.0)
        zy = tl.load(Z64 + rows * 3 + 1, free, 0.0)
        zz = tl.load(Z64 + rows * 3 + 2, free, 0.0)
        zpx = tl.load(Z_PROJ + rows * 3 + 0, free, 0.0)
        zpy = tl.load(Z_PROJ + rows * 3 + 1, free, 0.0)
        zpz = tl.load(Z_PROJ + rows * 3 + 2, free, 0.0)
        ux = tl.load(U_SUB + rows * 3 + 0, free, 0.0)
        uy = tl.load(U_SUB + rows * 3 + 1, free, 0.0)
        uz = tl.load(U_SUB + rows * 3 + 2, free, 0.0)
        px = tl.where(free, ux + tl.where(zo_bad, zx, zx - zpx), 0.0)
        py = tl.where(free, uy + tl.where(zo_bad, zy, zy - zpy), 0.0)
        pz = tl.where(free, uz + tl.where(zo_bad, zz, zz - zpz), 0.0)
    else:
        gamma = tl.load(GAMMA_IN)
        rx = gamma * tl.load(SOL + 0 * STRIDE_K + rows * 3 + 0, free, 0.0).to(tl.float64)
        ry = gamma * tl.load(SOL + 0 * STRIDE_K + rows * 3 + 1, free, 0.0).to(tl.float64)
        rz = gamma * tl.load(SOL + 0 * STRIDE_K + rows * 3 + 2, free, 0.0).to(tl.float64)
        for i in range(W):
            if tl.load(OK_W + i) != 0:
                idx = tl.load(IDX_W + i)
                cf = tl.load(CFWD_W + i)
                base = idx * N3 + rows * 3
                rx += cf * tl.load(S_M + base + 0, free, 0.0)
                ry += cf * tl.load(S_M + base + 1, free, 0.0)
                rz += cf * tl.load(S_M + base + 2, free, 0.0)

        px = tl.where(free, -rx, 0.0)
        py = tl.where(free, -ry, 0.0)
        pz = tl.where(free, -rz, 0.0)
    tl.store(P_AMG + rows * 3 + 0, px, valid)
    tl.store(P_AMG + rows * 3 + 1, py, valid)
    tl.store(P_AMG + rows * 3 + 2, pz, valid)

    gx = tl.load(G64 + rows * 3 + 0, free, 0.0)
    gy = tl.load(G64 + rows * 3 + 1, free, 0.0)
    gz = tl.load(G64 + rows * 3 + 2, free, 0.0)
    d00 = tl.load(D_V_INV6 + rows * 6 + 0, free, 0.0).to(tl.float64)
    d11 = tl.load(D_V_INV6 + rows * 6 + 1, free, 0.0).to(tl.float64)
    d22 = tl.load(D_V_INV6 + rows * 6 + 2, free, 0.0).to(tl.float64)
    d01 = tl.load(D_V_INV6 + rows * 6 + 3, free, 0.0).to(tl.float64)
    d02 = tl.load(D_V_INV6 + rows * 6 + 4, free, 0.0).to(tl.float64)
    d12 = tl.load(D_V_INV6 + rows * 6 + 5, free, 0.0).to(tl.float64)
    dgx, dgy, dgz = _mv_sym3x3(d00, d11, d22, d01, d02, d12, gx, gy, gz)
    fbx = tl.where(free, -INIT_STEP * dgx, 0.0)
    fby = tl.where(free, -INIT_STEP * dgy, 0.0)
    fbz = tl.where(free, -INIT_STEP * dgz, 0.0)

    tl.store(AMG_STAT + 0 * PARTS + pid, tl.sum(px * gx + py * gy + pz * gz, 0))
    tl.store(AMG_STAT + 1 * PARTS + pid, tl.max(tl.sqrt(px * px + py * py + pz * pz), 0))
    tl.store(AMG_STAT + 2 * PARTS + pid, tl.max(tl.sqrt(fbx * fbx + fby * fby + fbz * fbz), 0))
    tl.store(AMG_STAT + 3 * PARTS + pid, tl.sum(gx * gx + gy * gy + gz * gz, 0))
    if K > 2:
        ux = tl.load(SOL + 2 * STRIDE_K + rows * 3 + 0, free, 0.0).to(tl.float64)
        uy = tl.load(SOL + 2 * STRIDE_K + rows * 3 + 1, free, 0.0).to(tl.float64)
        uz = tl.load(SOL + 2 * STRIDE_K + rows * 3 + 2, free, 0.0).to(tl.float64)
        tl.store(AMG_STAT + 4 * PARTS + pid, tl.sum(ux * gx + uy * gy + uz * gz, 0))
        tl.store(AMG_STAT + 5 * PARTS + pid, tl.max(tl.sqrt(ux * ux + uy * uy + uz * uz), 0))
    else:
        tl.store(AMG_STAT + 4 * PARTS + pid, 0.0)
        tl.store(AMG_STAT + 5 * PARTS + pid, 0.0)


@triton.jit
def sa_final_blend_reduce_kernel(
    P_AMG, SOL, G64, D_V_INV6, U_KRYLOV, RAW, LG, LU, INERT, PIN,
    AMG_STAT, CA_PARTS, KSCALAR, KMETA, KSTEP_STAT, GREM_SQ_PARTS, VALID, EXT_IN,
    LS_IN, LS_KRYLOV, LS_OUT, UPDATE_OUT, LAST_GRAD_OUT, BLEND_META, MOM_STAT, TM_STAT,
    N, NPARTS, STRIDE_K, INIT_STEP, NN_RES_SCALE, MAX_LOG_SCALE,
    M: tl.constexpr, M_PAD: tl.constexpr, K: tl.constexpr,
    PARTS: tl.constexpr, ROWS: tl.constexpr,
    HAS_CONSERVE: tl.constexpr, HAS_INERT: tl.constexpr,
    SKIP_GNN: tl.constexpr = False,
    HAS_HESS: tl.constexpr = True,
):
    """Apply SA-AMG descent guard, neural residual, cap, directional backtrack, and ``use_krylov`` blend.

    Also computes per-part momentum conservation sums on the final blended ``UPDATE_OUT`` so only one
    tiny momentum-shift pass is needed afterwards!
    """
    p = tl.arange(0, PARTS)
    pm = p < NPARTS

    if SKIP_GNN:
        contact_active = False
        use_krylov = False
    else:
        # Contact effective (with 2-frame hysteresis latch updated race-free in sa_bt_reduce_kernel -> BLEND_META[5])
        ca_any = tl.load(BLEND_META + 5) > 0.5
        if HAS_CONSERVE and HAS_INERT:
            ext_any = (tl.load(EXT_IN + 0) != 0) | (tl.load(EXT_IN + 1) != 0) | (tl.load(EXT_IN + 2) != 0)
        else:
            ext_any = False

        any_pin = tl.load(BLEND_META + 0) > 0.5
        contact_active = ca_any | ((~any_pin) & ext_any)

        # Exact polish check: valid.sum() >= 2 & g_sy_asym < 1e-2 & g_rem_sq_d < 1e-4 * g_sq_d & g_sq_d > 1e-24
        slots = tl.arange(0, M_PAD)
        sm = slots < M
        v_sum = tl.sum((tl.load(VALID + slots, sm, 0) != 0).to(tl.int32), 0)
        g_sy_asym = tl.load(KMETA + 0)
        g_sq_d = tl.sum(tl.load(KSTEP_STAT + 3 * PARTS + p, pm, 0.0), 0)
        g_rem_sq_d = tl.sum(tl.load(GREM_SQ_PARTS + p, pm, 0.0), 0)
        secant_lim = tl.load(BLEND_META + 7) > 0.5
        exact_polish = (
            (v_sum >= 2)
            & (g_sy_asym < 1e-2)
            & (g_rem_sq_d < 1e-4 * g_sq_d)
            & (g_sq_d > 1e-24)
            & (~secant_lim)
        )
        use_krylov = contact_active | exact_polish

    # SA-AMG descent guard + optional neural residual scale
    pg = tl.sum(tl.load(AMG_STAT + 0 * PARTS + p, pm, 0.0), 0)
    uphill = pg >= 0.0
    p_max_raw = tl.where(
        uphill,
        tl.max(tl.load(AMG_STAT + 2 * PARTS + p, pm, 0.0), 0),
        tl.max(tl.load(AMG_STAT + 1 * PARTS + p, pm, 0.0), 0),
    )
    if K > 2:
        g_n2 = tl.sum(tl.load(AMG_STAT + 3 * PARTS + p, pm, 0.0), 0)
        gu_f = tl.sum(tl.load(AMG_STAT + 4 * PARTS + p, pm, 0.0), 0)
        u_max = tl.max(tl.load(AMG_STAT + 5 * PARTS + p, pm, 0.0), 0)
        u_cap = tl.minimum(NN_RES_SCALE * p_max_raw, 0.04)
        u_sc = tl.where((u_max > u_cap) & (u_max > 1e-18), u_cap / tl.maximum(u_max, 1e-18), 1.0)
        u_mult = tl.where((gu_f < 0.0) & (g_n2 > 1e-24), u_sc, 0.0)
    else:
        u_mult = 0.0

    # SA-AMG directional backtrack (computed in float64 from BLEND_META[1..4]: s_n2, gp_s, gc_s)
    s_n2_bt = tl.load(BLEND_META + 1)
    gp_s_bt = tl.load(BLEND_META + 2)
    gc_s_bt = tl.load(BLEND_META + 3)
    sec_lim_bt = tl.load(BLEND_META + 7) > 0.5
    is_fb = tl.load(KSCALAR + 0) > 0.5
    de_trap_bt = 0.5 * (gp_s_bt + gc_s_bt)
    sy_bt = gc_s_bt - gp_s_bt
    did_bt_amg = (s_n2_bt > 1e-20) & (~is_fb) & tl.where(
        sec_lim_bt,
        (gp_s_bt < 0.0) & (gc_s_bt > -0.25 * gp_s_bt),
        (de_trap_bt > 0.0) & (gc_s_bt > 0.0),
    )
    alpha_hi = tl.where(sec_lim_bt, 0.80, 0.50)
    alpha_bt = tl.where(
        (gp_s_bt < 0.0) & (sy_bt > 1e-18),
        tl.minimum(tl.maximum(-gp_s_bt / tl.maximum(sy_bt, 1e-18), 0.05), alpha_hi),
        0.25,
    )
    bt_coeff_amg = alpha_bt - 1.0

    amg_cap = tl.where(contact_active | sec_lim_bt, 0.02, 0.08)
    # Note: when K > 2 and u_mult > 0, exact p_max is read from BLEND_META[4]; when K == 2, p_max_raw is exact!
    p_max_eff = tl.load(BLEND_META + 4) if K > 2 else p_max_raw
    p_scale = tl.where((p_max_eff > amg_cap) & (p_max_eff > 1e-18), amg_cap / tl.maximum(p_max_eff, 1e-18), 1.0)

    # Contact-gated scale-invariant Krylov trust cap (reuses TM_STAT[0..6] from v2_trust_mom_reduce_kernel;
    # zero effect on smooth non-contact scenes or retractions, and leaves LS_KRYLOV untouched).
    if HAS_HESS and (not SKIP_GNN):
        s_n2_kr = tl.sum(tl.load(TM_STAT + 0 * PARTS + p, pm, 0.0), 0)
        gp_s_kr = tl.sum(tl.load(TM_STAT + 1 * PARTS + p, pm, 0.0), 0)
        gc_s_kr = tl.sum(tl.load(TM_STAT + 2 * PARTS + p, pm, 0.0), 0)
        gc_n2_kr = tl.sum(tl.load(TM_STAT + 3 * PARTS + p, pm, 0.0), 0)
        gp_n2_kr = tl.sum(tl.load(TM_STAT + 4 * PARTS + p, pm, 0.0), 0)
        de_trap_kr = 0.5 * (gp_s_kr + gc_s_kr)
        did_bt_kr = (s_n2_kr > 1e-20) & (de_trap_kr > 0.0) & (gc_n2_kr > 1.5625 * gp_n2_kr) & (~is_fb)
        p_max_kr = tl.max(tl.load(TM_STAT + 5 * PARTS + p, pm, 0.0), 0)
        u_max_raw_kr = tl.max(tl.load(TM_STAT + 6 * PARTS + p, pm, 0.0), 0)
        has_valid_kr = tl.load(KMETA + 1) > 0.5
        c_trust_kr = tl.where(has_valid_kr, 128.0, 16.0)
        cap_val_kr = tl.minimum(c_trust_kr * p_max_kr, 0.08)
        u_kr_max = tl.minimum(u_max_raw_kr, cap_val_kr)
        ov_kr = contact_active & (~is_fb) & (s_n2_kr > 1e-20) & (gc_s_kr > 0.0)
        any_planar_kr = tl.load(BLEND_META + 8) > 0.5
        gal_spd_kr = (tl.load(KMETA + 5) > 0.5) & any_planar_kr
        c_nom_kr = tl.where(gal_spd_kr, 32.0, tl.where(has_valid_kr, 4.0, 1.0))
        c_contact = tl.where(ov_kr, tl.where(has_valid_kr, 1.5, 0.5), c_nom_kr)
        cap_c = tl.minimum(c_contact * p_max_kr, 0.08)
        need_cap_c = contact_active & (~did_bt_kr) & (u_kr_max > cap_c) & (u_kr_max > 1e-18)
        kr_scale = tl.where(need_cap_c, cap_c / tl.maximum(u_kr_max, 1e-18), 1.0)
    else:
        kr_scale = 1.0

    pid = tl.program_id(0)
    if pid == 0:
        col = tl.arange(0, 4)
        cm = col < 3
        ls_prev = tl.load(LS_IN + col, cm, 0.0)
        if SKIP_GNN:
            # Never one-way ratchet log_scale downward while GNN is skipped (would starve contact handoff!).
            ls_final = tl.minimum(tl.maximum(ls_prev, MIN_LOG_SCALE), MAX_LOG_SCALE)
        else:
            ls_kr = tl.load(LS_KRYLOV + col, cm, 0.0)
            damped_ls = tl.minimum(tl.maximum(ls_prev - LN2, MIN_LOG_SCALE), MAX_LOG_SCALE)
            ls_kr_eff = ls_kr
            if HAS_HESS:
                damped_ls_c = tl.minimum(tl.maximum(ls_prev - 2.0 * LN2, MIN_LOG_SCALE), MAX_LOG_SCALE)
                ls_kr_eff = tl.where(
                    contact_active & did_bt_kr,
                    damped_ls_c,
                    tl.where(ov_kr, tl.minimum(ls_kr, ls_prev), ls_kr),
                )
            ls_amg = tl.where(did_bt_amg, damped_ls, ls_kr)
            ls_final = tl.where(use_krylov, ls_kr_eff, ls_amg)
        tl.store(LS_OUT + col, ls_final, cm)

    rows = pid * ROWS + tl.arange(0, ROWS)
    valid = rows < N
    free = valid & (tl.load(PIN + rows, valid, 1) == 0)

    if uphill:
        gx = tl.load(G64 + rows * 3 + 0, free, 0.0)
        gy = tl.load(G64 + rows * 3 + 1, free, 0.0)
        gz = tl.load(G64 + rows * 3 + 2, free, 0.0)
        d00 = tl.load(D_V_INV6 + rows * 6 + 0, free, 0.0).to(tl.float64)
        d11 = tl.load(D_V_INV6 + rows * 6 + 1, free, 0.0).to(tl.float64)
        d22 = tl.load(D_V_INV6 + rows * 6 + 2, free, 0.0).to(tl.float64)
        d01 = tl.load(D_V_INV6 + rows * 6 + 3, free, 0.0).to(tl.float64)
        d02 = tl.load(D_V_INV6 + rows * 6 + 4, free, 0.0).to(tl.float64)
        d12 = tl.load(D_V_INV6 + rows * 6 + 5, free, 0.0).to(tl.float64)
        dgx, dgy, dgz = _mv_sym3x3(d00, d11, d22, d01, d02, d12, gx, gy, gz)
        px = -INIT_STEP * dgx
        py = -INIT_STEP * dgy
        pz = -INIT_STEP * dgz
    else:
        px = tl.load(P_AMG + rows * 3 + 0, free, 0.0)
        py = tl.load(P_AMG + rows * 3 + 1, free, 0.0)
        pz = tl.load(P_AMG + rows * 3 + 2, free, 0.0)

    if K > 2:
        px += u_mult * tl.load(SOL + 2 * STRIDE_K + rows * 3 + 0, free, 0.0).to(tl.float64)
        py += u_mult * tl.load(SOL + 2 * STRIDE_K + rows * 3 + 1, free, 0.0).to(tl.float64)
        pz += u_mult * tl.load(SOL + 2 * STRIDE_K + rows * 3 + 2, free, 0.0).to(tl.float64)

    sx = tl.load(LU + rows * 3 + 0, free, 0.0).to(tl.float64)
    sy_v = tl.load(LU + rows * 3 + 1, free, 0.0).to(tl.float64)
    sz = tl.load(LU + rows * 3 + 2, free, 0.0).to(tl.float64)

    amg_x = tl.where(did_bt_amg, bt_coeff_amg * sx, p_scale * px).to(tl.float32)
    amg_y = tl.where(did_bt_amg, bt_coeff_amg * sy_v, p_scale * py).to(tl.float32)
    amg_z = tl.where(did_bt_amg, bt_coeff_amg * sz, p_scale * pz).to(tl.float32)

    if SKIP_GNN:
        ux = tl.where(free, amg_x, 0.0)
        uy = tl.where(free, amg_y, 0.0)
        uz = tl.where(free, amg_z, 0.0)
        tl.store(LAST_GRAD_OUT + rows * 3 + 0, tl.load(RAW + rows * 3 + 0, valid, 0.0), valid)
        tl.store(LAST_GRAD_OUT + rows * 3 + 1, tl.load(RAW + rows * 3 + 1, valid, 0.0), valid)
        tl.store(LAST_GRAD_OUT + rows * 3 + 2, tl.load(RAW + rows * 3 + 2, valid, 0.0), valid)
    else:
        kr_x = tl.load(U_KRYLOV + rows * 3 + 0, free, 0.0) * kr_scale
        kr_y = tl.load(U_KRYLOV + rows * 3 + 1, free, 0.0) * kr_scale
        kr_z = tl.load(U_KRYLOV + rows * 3 + 2, free, 0.0) * kr_scale
        ux = tl.where(free, tl.where(use_krylov, kr_x, amg_x), 0.0)
        uy = tl.where(free, tl.where(use_krylov, kr_y, amg_y), 0.0)
        uz = tl.where(free, tl.where(use_krylov, kr_z, amg_z), 0.0)

    tl.store(UPDATE_OUT + rows * 3 + 0, ux, valid)
    tl.store(UPDATE_OUT + rows * 3 + 1, uy, valid)
    tl.store(UPDATE_OUT + rows * 3 + 2, uz, valid)

    if HAS_CONSERVE and HAS_INERT:
        iw = tl.where(valid, tl.maximum(tl.load(INERT + rows, valid, 0.0), 1e-12), 0.0)
        tl.store(MOM_STAT + 0 * PARTS + pid, tl.sum(iw * ux, 0))
        tl.store(MOM_STAT + 1 * PARTS + pid, tl.sum(iw * uy, 0))
        tl.store(MOM_STAT + 2 * PARTS + pid, tl.sum(iw * uz, 0))


@triton.jit
def sa_bt_parts_kernel(
    G64, D_V_INV6, LG, LU, PIN, P_AMG, SOL, AMG_STAT, BT_PARTS,
    RAW_F32, INERT, TM_STAT,
    N, NPARTS, STRIDE_K, INIT_STEP, NN_RES_SCALE,
    K: tl.constexpr, PARTS: tl.constexpr, ROWS: tl.constexpr,
    COMPUTE_TM_MOM: tl.constexpr = False,
):
    """Per-part float64 directional backtrack dots (s_n2, gp_s, gc_s) + optional post-nn p_max & TM_STAT."""
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    valid = rows < N
    is_pin = valid & (tl.load(PIN + rows, valid, 1) != 0)
    free = valid & (~is_pin)

    gx = tl.load(G64 + rows * 3 + 0, free, 0.0)
    gy = tl.load(G64 + rows * 3 + 1, free, 0.0)
    gz = tl.load(G64 + rows * 3 + 2, free, 0.0)
    gpx_f32 = tl.where(free, tl.load(LG + rows * 3 + 0, valid, 0.0), 0.0)
    gpy_f32 = tl.where(free, tl.load(LG + rows * 3 + 1, valid, 0.0), 0.0)
    gpz_f32 = tl.where(free, tl.load(LG + rows * 3 + 2, valid, 0.0), 0.0)
    sx_f32 = tl.where(free, tl.load(LU + rows * 3 + 0, valid, 0.0), 0.0)
    sy_f32 = tl.where(free, tl.load(LU + rows * 3 + 1, valid, 0.0), 0.0)
    sz_f32 = tl.where(free, tl.load(LU + rows * 3 + 2, valid, 0.0), 0.0)
    gpx = gpx_f32.to(tl.float64)
    gpy = gpy_f32.to(tl.float64)
    gpz = gpz_f32.to(tl.float64)
    sx = sx_f32.to(tl.float64)
    sy = sy_f32.to(tl.float64)
    sz = sz_f32.to(tl.float64)

    tl.store(BT_PARTS + 0 * PARTS + pid, tl.sum(is_pin.to(tl.float64), 0))
    tl.store(BT_PARTS + 1 * PARTS + pid, tl.sum(sx * sx + sy * sy + sz * sz, 0))
    tl.store(BT_PARTS + 2 * PARTS + pid, tl.sum(gpx * sx + gpy * sy + gpz * sz, 0))
    tl.store(BT_PARTS + 3 * PARTS + pid, tl.sum(gx * sx + gy * sy + gz * sz, 0))

    if COMPUTE_TM_MOM:
        gxf = tl.where(free, tl.load(RAW_F32 + rows * 3 + 0, valid, 0.0), 0.0)
        gyf = tl.where(free, tl.load(RAW_F32 + rows * 3 + 1, valid, 0.0), 0.0)
        gzf = tl.where(free, tl.load(RAW_F32 + rows * 3 + 2, valid, 0.0), 0.0)
        iw = tl.where(valid, tl.maximum(tl.load(INERT + rows, valid, 0.0), 1e-12), 0.0)
        tl.store(TM_STAT + 8 * PARTS + pid, tl.sum(is_pin.to(tl.float32), 0))
        tl.store(TM_STAT + 9 * PARTS + pid, tl.sum(iw, 0))
        tl.store(TM_STAT + 10 * PARTS + pid, tl.sum(gxf - gpx_f32, 0))
        tl.store(TM_STAT + 11 * PARTS + pid, tl.sum(gyf - gpy_f32, 0))
        tl.store(TM_STAT + 12 * PARTS + pid, tl.sum(gzf - gpz_f32, 0))
        tl.store(TM_STAT + 13 * PARTS + pid, tl.sum(iw * tl.abs(sx_f32), 0))
        tl.store(TM_STAT + 14 * PARTS + pid, tl.sum(iw * tl.abs(sy_f32), 0))
        tl.store(TM_STAT + 15 * PARTS + pid, tl.sum(iw * tl.abs(sz_f32), 0))
        tl.store(TM_STAT + 16 * PARTS + pid, tl.sum(gxf, 0))
        tl.store(TM_STAT + 17 * PARTS + pid, tl.sum(gyf, 0))
        tl.store(TM_STAT + 18 * PARTS + pid, tl.sum(gzf, 0))
        tl.store(TM_STAT + 19 * PARTS + pid, tl.sum(tl.abs(gxf), 0))
        tl.store(TM_STAT + 20 * PARTS + pid, tl.sum(tl.abs(gyf), 0))
        tl.store(TM_STAT + 21 * PARTS + pid, tl.sum(tl.abs(gzf), 0))

    if K > 2:
        p = tl.arange(0, PARTS)
        pm = p < NPARTS
        pg = tl.sum(tl.load(AMG_STAT + 0 * PARTS + p, pm, 0.0), 0)
        uphill = pg >= 0.0
        p_max_raw = tl.where(
            uphill,
            tl.max(tl.load(AMG_STAT + 2 * PARTS + p, pm, 0.0), 0),
            tl.max(tl.load(AMG_STAT + 1 * PARTS + p, pm, 0.0), 0),
        )
        g_n2 = tl.sum(tl.load(AMG_STAT + 3 * PARTS + p, pm, 0.0), 0)
        gu_f = tl.sum(tl.load(AMG_STAT + 4 * PARTS + p, pm, 0.0), 0)
        u_max = tl.max(tl.load(AMG_STAT + 5 * PARTS + p, pm, 0.0), 0)
        u_cap = tl.minimum(NN_RES_SCALE * p_max_raw, 0.04)
        u_sc = tl.where((u_max > u_cap) & (u_max > 1e-18), u_cap / tl.maximum(u_max, 1e-18), 1.0)
        u_mult = tl.where((gu_f < 0.0) & (g_n2 > 1e-24), u_sc, 0.0)
        if uphill:
            d00 = tl.load(D_V_INV6 + rows * 6 + 0, free, 0.0).to(tl.float64)
            d11 = tl.load(D_V_INV6 + rows * 6 + 1, free, 0.0).to(tl.float64)
            d22 = tl.load(D_V_INV6 + rows * 6 + 2, free, 0.0).to(tl.float64)
            d01 = tl.load(D_V_INV6 + rows * 6 + 3, free, 0.0).to(tl.float64)
            d02 = tl.load(D_V_INV6 + rows * 6 + 4, free, 0.0).to(tl.float64)
            d12 = tl.load(D_V_INV6 + rows * 6 + 5, free, 0.0).to(tl.float64)
            dgx, dgy, dgz = _mv_sym3x3(d00, d11, d22, d01, d02, d12, gx, gy, gz)
            px = -INIT_STEP * dgx
            py = -INIT_STEP * dgy
            pz = -INIT_STEP * dgz
        else:
            px = tl.load(P_AMG + rows * 3 + 0, free, 0.0)
            py = tl.load(P_AMG + rows * 3 + 1, free, 0.0)
            pz = tl.load(P_AMG + rows * 3 + 2, free, 0.0)
        px += u_mult * tl.load(SOL + 2 * STRIDE_K + rows * 3 + 0, free, 0.0).to(tl.float64)
        py += u_mult * tl.load(SOL + 2 * STRIDE_K + rows * 3 + 1, free, 0.0).to(tl.float64)
        pz += u_mult * tl.load(SOL + 2 * STRIDE_K + rows * 3 + 2, free, 0.0).to(tl.float64)
        tl.store(BT_PARTS + 4 * PARTS + pid, tl.max(tl.sqrt(px * px + py * py + pz * pz), 0))
    else:
        tl.store(BT_PARTS + 4 * PARTS + pid, 0.0)


@triton.jit
def sa_bt_reduce_kernel(
    BT_PARTS, CA_PARTS, KSCALAR, CONTACT_COOLDOWN, BLEND_META, NPARTS,
    PARTS: tl.constexpr, UPDATE_COOLDOWN: tl.constexpr = True,
):
    """Single-block reduction of ``BT_PARTS`` + optional race-free 60-iter contact hysteresis latch."""
    p = tl.arange(0, PARTS)
    pm = p < NPARTS
    tl.store(BLEND_META + 1, tl.sum(tl.load(BT_PARTS + 1 * PARTS + p, pm, 0.0), 0))
    tl.store(BLEND_META + 2, tl.sum(tl.load(BT_PARTS + 2 * PARTS + p, pm, 0.0), 0))
    tl.store(BLEND_META + 3, tl.sum(tl.load(BT_PARTS + 3 * PARTS + p, pm, 0.0), 0))
    tl.store(BLEND_META + 4, tl.max(tl.load(BT_PARTS + 4 * PARTS + p, pm, 0.0), 0))
    if UPDATE_COOLDOWN:
        any_pin = (tl.sum(tl.load(BT_PARTS + 0 * PARTS + p, pm, 0.0), 0) > 0.5).to(tl.float64)
        tl.store(BLEND_META + 0, any_pin)
        secant_lim_bt = tl.load(BLEND_META + 7) > 0.5
        ca_bits = tl.load(CA_PARTS + p, pm, 0).to(tl.int32)
        ca_now = (tl.sum(ca_bits & 1, 0) > 0) | ((tl.sum((ca_bits >> 1) & 1, 0) > 0) & (~secant_lim_bt))
        cd_prev = tl.load(CONTACT_COOLDOWN)
        cd_next = tl.where(ca_now, tl.full((), 60, tl.int64), tl.maximum(cd_prev - 1, 0))
        tl.store(CONTACT_COOLDOWN, cd_next)
        tl.store(BLEND_META + 5, (cd_next > 0).to(tl.float64))


@triton.jit
def sa_conserve_momentum_apply_kernel(
    UPDATE, PIN, TM_STAT, MOM_STAT, KSCALAR, EXT_IN, EXT_OUT,
    N, NPARTS, PARTS: tl.constexpr, ROWS: tl.constexpr,
):
    """Apply Newton's 3rd Law free-axis linear momentum conservation to the final blended ``UPDATE``."""
    p = tl.arange(0, PARTS)
    pm = p < NPARTS
    is_fb = tl.load(KSCALAR + 0) > 0.5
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

    um_x = tl.sum(tl.load(MOM_STAT + 0 * PARTS + p, pm, 0.0), 0)
    um_y = tl.sum(tl.load(MOM_STAT + 1 * PARTS + p, pm, 0.0), 0)
    um_z = tl.sum(tl.load(MOM_STAT + 2 * PARTS + p, pm, 0.0), 0)

    ext_nx = (dPx > 1e-6) & (dGx > 5.0 * dPx) & (~is_fb)
    ext_ny = (dPy > 1e-6) & (dGy > 5.0 * dPy) & (~is_fb)
    ext_nz = (dPz > 1e-6) & (dGz > 5.0 * dPz) & (~is_fb)
    multi = (ext_nx.to(tl.int32) + ext_ny.to(tl.int32) + ext_nz.to(tl.int32)) >= 2

    prev_ex = tl.load(EXT_IN + 0) != 0
    prev_ey = tl.load(EXT_IN + 1) != 0
    prev_ez = tl.load(EXT_IN + 2) != 0
    next_ex = prev_ex | (ext_nx & multi)
    next_ey = prev_ey | (ext_ny & multi)
    next_ez = prev_ez | (ext_nz & multi)

    pid = tl.program_id(0)
    if pid == 0:
        tl.store(EXT_OUT + 0, next_ex.to(tl.uint8))
        tl.store(EXT_OUT + 1, next_ey.to(tl.uint8))
        tl.store(EXT_OUT + 2, next_ez.to(tl.uint8))

    nef_x = (~next_ex) & (dPx > 1e-6) & (dGx <= 1.05 * dPx) & (~is_fb)
    nef_y = (~next_ey) & (dPy > 1e-6) & (dGy <= 1.05 * dPy) & (~is_fb)
    nef_z = (~next_ez) & (dPz > 1e-6) & (dGz <= 1.05 * dPz) & (~is_fb)

    unfx = no_pins & nef_x & (tl.abs(gsum_x) <= 0.10 * tl.maximum(gabs_x, 1e-6)) & (tl.abs(gsum_x / inert_sum) <= 0.02)
    unfy = no_pins & nef_y & (tl.abs(gsum_y) <= 0.10 * tl.maximum(gabs_y, 1e-6)) & (tl.abs(gsum_y / inert_sum) <= 0.02)
    unfz = no_pins & nef_z & (tl.abs(gsum_z) <= 0.10 * tl.maximum(gabs_z, 1e-6)) & (tl.abs(gsum_z / inert_sum) <= 0.02)

    shift_x = tl.where(unfx, (um_x + gsum_x) / inert_sum, 0.0)
    shift_y = tl.where(unfy, (um_y + gsum_y) / inert_sum, 0.0)
    shift_z = tl.where(unfz, (um_z + gsum_z) / inert_sum, 0.0)

    rows = pid * ROWS + tl.arange(0, ROWS)
    valid = rows < N
    free = valid & (tl.load(PIN + rows, valid, 1) == 0)
    tl.store(UPDATE + rows * 3 + 0, tl.where(free, tl.load(UPDATE + rows * 3 + 0, free, 0.0) - shift_x, 0.0), valid)
    tl.store(UPDATE + rows * 3 + 1, tl.where(free, tl.load(UPDATE + rows * 3 + 1, free, 0.0) - shift_y, 0.0), valid)
    tl.store(UPDATE + rows * 3 + 2, tl.where(free, tl.load(UPDATE + rows * 3 + 2, free, 0.0) - shift_z, 0.0), valid)
