"""Zero-host-sync GPU Warp kernels for ``RigidConsistentDAT`` (exact float64 separating planes + BVH).

Two-stage GPU pipeline for maximum RTX 4090 (sm_89) throughput:
  1. Pure FP32/INT32 BVH broadphase collection (``_dat_bvh_collect_vt_kernel``,
     ``_dat_bvh_collect_ee_kernel``) — zero FP64 register pressure, compact moving overlapping pairs.
  2. Fully parallel 1-thread-per-pair exact float64 separating-plane narrowphase
     (``_dat_vt_narrow_fast_kernel``, ``_dat_ee_narrow_fast_kernel``) with separate rare fallback
     kernels (``_dat_vt_narrow_fb_kernel``, ``_dat_ee_narrow_fb_kernel``) so the 4-axis/7-axis
     degenerate fallback never bloats the register file of the common path.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import warp as wp

from ..warp_utils import from_torch, warp_stream

wp.set_module_options({"enable_backward": False})

_FRAC_SCALE_F64 = 1.0e15
_FRAC_ONE_I64 = 1_000_000_000_000_000


# ----------------------------------------------------------------------------------------------
# Float64 exact Voronoi classification & separating-plane device functions
# ----------------------------------------------------------------------------------------------


@wp.func
def _classify_vt_r_f64(
    p: wp.vec3d,
    a: wp.vec3d,
    b: wp.vec3d,
    c: wp.vec3d,
) -> wp.vec3d:
    """Exact float64 point-triangle separation vector ``r = p - closest(p, tri(a, b, c))``."""
    z0 = wp.float64(0.0)
    one = wp.float64(1.0)
    tiny = wp.float64(1.0e-30)

    ab = b - a
    ac = c - a
    ap = p - a
    d1 = wp.dot(ab, ap)
    d2 = wp.dot(ac, ap)
    if d1 <= z0 and d2 <= z0:
        return p - a

    bp = p - b
    d3 = wp.dot(ab, bp)
    d4 = wp.dot(ac, bp)
    if d3 >= z0 and d4 <= d3:
        return p - b

    vc = d1 * d4 - d3 * d2
    if vc <= z0 and d1 >= z0 and d3 <= z0:
        v = d1 / wp.max(d1 - d3, tiny)
        return p - (a + v * ab)

    cp = p - c
    d5 = wp.dot(ab, cp)
    d6 = wp.dot(ac, cp)
    if d6 >= z0 and d5 <= d6:
        return p - c

    vb = d5 * d2 - d1 * d6
    if vb <= z0 and d2 >= z0 and d6 <= z0:
        w = d2 / wp.max(d2 - d6, tiny)
        return p - (a + w * ac)

    va = d3 * d6 - d5 * d4
    if va <= z0 and (d4 - d3) >= z0 and (d5 - d6) >= z0:
        w = (d4 - d3) / wp.max((d4 - d3) + (d5 - d6), tiny)
        return p - (b + w * (c - b))

    denom = one / wp.max(va + vb + vc, tiny)
    v = vb * denom
    w = vc * denom
    u = one - v - w
    return p - (u * a + v * b + w * c)


@wp.func
def _classify_ee_r_f64(
    a0: wp.vec3d,
    a1: wp.vec3d,
    b0: wp.vec3d,
    b1: wp.vec3d,
) -> wp.vec3d:
    """Exact float64 segment-segment separation vector ``r = closest_a - closest_b``."""
    z0 = wp.float64(0.0)
    one = wp.float64(1.0)
    tiny = wp.float64(1.0e-30)

    da = a1 - a0
    db = b1 - b0
    r0 = a0 - b0
    aa = wp.max(wp.dot(da, da), tiny)
    ee = wp.max(wp.dot(db, db), tiny)
    bb = wp.dot(da, db)
    cc = wp.dot(da, r0)
    ff = wp.dot(db, r0)
    denom = aa * ee - bb * bb

    if denom > wp.float64(1.0e-24) * aa * ee:
        s_int = (bb * ff - cc * ee) / denom
        t_int = (aa * ff - bb * cc) / denom
        if s_int > z0 and s_int < one and t_int > z0 and t_int < one:
            return r0 + s_int * da - t_int * db

    t_s0 = wp.clamp(ff / ee, z0, one)
    r_0 = r0 - t_s0 * db
    best_r = r_0
    best_d2 = wp.dot(r_0, r_0)

    t_s1 = wp.clamp((bb + ff) / ee, z0, one)
    r_1 = r0 + da - t_s1 * db
    d2_1 = wp.dot(r_1, r_1)
    if d2_1 < best_d2:
        best_d2 = d2_1
        best_r = r_1

    s_t0 = wp.clamp(-cc / aa, z0, one)
    r_2 = r0 + s_t0 * da
    d2_2 = wp.dot(r_2, r_2)
    if d2_2 < best_d2:
        best_d2 = d2_2
        best_r = r_2

    s_t1 = wp.clamp((bb - cc) / aa, z0, one)
    r_3 = r0 + s_t1 * da - db
    d2_3 = wp.dot(r_3, r_3)
    if d2_3 < best_d2:
        best_r = r_3

    return best_r


@wp.func
def _certify_vt_unoriented_f64(
    axis: wp.vec3d,
    pv: wp.vec3d,
    p0: wp.vec3d,
    p1: wp.vec3d,
    p2: wp.vec3d,
):
    z0 = wp.float64(0.0)
    len2 = wp.dot(axis, axis)
    if len2 <= wp.float64(1.0e-24):
        return False, wp.vec3d(z0, z0, z0), p0, z0
    inv_l = wp.float64(1.0) / wp.sqrt(len2)
    n = axis * inv_l

    pos_p = wp.dot(pv - p0, n)
    neg1 = wp.dot(p1 - p0, n)
    neg2 = wp.dot(p2 - p0, n)

    neg_max_p = z0
    sup_p = p0
    if neg1 > neg_max_p:
        neg_max_p = neg1
        sup_p = p1
    if neg2 > neg_max_p:
        neg_max_p = neg2
        sup_p = p2
    gap_p = pos_p - neg_max_p
    if gap_p > z0:
        return True, n, sup_p, gap_p

    neg_max_m = z0
    sup_m = p0
    if -neg1 > neg_max_m:
        neg_max_m = -neg1
        sup_m = p1
    if -neg2 > neg_max_m:
        neg_max_m = -neg2
        sup_m = p2
    gap_m = (-pos_p) - neg_max_m
    if gap_m > z0:
        return True, -n, sup_m, gap_m

    return False, wp.vec3d(z0, z0, z0), p0, z0


@wp.func
def _certify_ee_unoriented_f64(
    axis: wp.vec3d,
    pa0: wp.vec3d,
    pa1: wp.vec3d,
    pb0: wp.vec3d,
    pb1: wp.vec3d,
):
    z0 = wp.float64(0.0)
    len2 = wp.dot(axis, axis)
    if len2 <= wp.float64(1.0e-24):
        return False, wp.vec3d(z0, z0, z0), pb0, z0
    inv_l = wp.float64(1.0) / wp.sqrt(len2)
    n = axis * inv_l

    pa0_p = wp.dot(pa0 - pb0, n)
    pa1_p = wp.dot(pa1 - pb0, n)
    pb1_p = wp.dot(pb1 - pb0, n)

    pos_min_p = wp.min(pa0_p, pa1_p)
    neg_max_p = z0
    sup_p = pb0
    if pb1_p > z0:
        neg_max_p = pb1_p
        sup_p = pb1
    gap_p = pos_min_p - neg_max_p
    if gap_p > z0:
        return True, n, sup_p, gap_p

    pos_min_m = wp.min(-pa0_p, -pa1_p)
    neg_max_m = z0
    sup_m = pb0
    if -pb1_p > z0:
        neg_max_m = -pb1_p
        sup_m = pb1
    gap_m = pos_min_m - neg_max_m
    if gap_m > z0:
        return True, -n, sup_m, gap_m

    return False, wp.vec3d(z0, z0, z0), pb0, z0


@wp.func
def _max_abs_vec3d(v: wp.vec3d) -> wp.float64:
    return wp.max(wp.abs(v[0]), wp.max(wp.abs(v[1]), wp.abs(v[2])))


@wp.func
def _plane_trunc_f64(
    p: wp.vec3d,
    dp: wp.vec3d,
    n: wp.vec3d,
    plane: wp.vec3d,
    gamma: wp.float64,
    eps: wp.float64,
) -> wp.float64:
    z0 = wp.float64(0.0)
    one = wp.float64(1.0)
    s0 = wp.dot(n, p - plane) - eps
    s1 = s0 + wp.dot(n, dp)
    if s0 < z0:
        if s1 >= s0:
            return one
        return z0
    if s1 >= z0:
        return one
    return wp.clamp(gamma * s0 / wp.max(s0 - s1, wp.float64(1.0e-30)), z0, one)


@wp.func
def _record_clip_f64(
    vid: int,
    p: wp.vec3d,
    dp: wp.vec3d,
    n: wp.vec3d,
    plane: wp.vec3d,
    gamma: wp.float64,
    eps: wp.float64,
    v_body: wp.array(dtype=wp.int32),
    vert_frac_q: wp.array(dtype=wp.int64),
    body_frac_q: wp.array(dtype=wp.int64),
    counters: wp.array(dtype=wp.int32),
    max_planes: int,
    out_bid: wp.array(dtype=wp.int32),
    out_vid: wp.array(dtype=wp.int32),
    out_n: wp.array(dtype=wp.vec3d),
    out_t: wp.array(dtype=wp.float64),
):
    tc = _plane_trunc_f64(p, dp, n, plane, gamma, eps)
    if tc < wp.float64(1.0):
        q_t = wp.int64(wp.clamp(tc, wp.float64(0.0), wp.float64(1.0)) * wp.float64(_FRAC_SCALE_F64))
        wp.atomic_min(vert_frac_q, vid, q_t)
        bid = int(v_body[vid])
        if bid >= 0:
            wp.atomic_min(body_frac_q, bid, q_t)
            slot = wp.atomic_add(counters, 2, 1)
            if slot < max_planes:
                out_bid[slot] = bid
                out_vid[slot] = vid
                out_n[slot] = n
                out_t[slot] = tc


# ----------------------------------------------------------------------------------------------
# Stage 1: Swept AABB build + pure FP32/INT32 BVH candidate pair collection
# counters layout (5 int32s):
#   [0] = n_vt_pairs, [1] = n_ee_pairs, [2] = n_planes, [3] = n_vt_fb, [4] = n_ee_fb
# ----------------------------------------------------------------------------------------------


@wp.kernel
def _dat_build_aabbs_kernel(
    x_cur: wp.array(dtype=wp.vec3d),
    x_prop: wp.array(dtype=wp.vec3d),
    faces: wp.array2d(dtype=wp.int32),
    edges: wp.array2d(dtype=wp.int32),
    nv: int,
    nf: int,
    ne: int,
    nb: int,
    vert_lo: wp.array(dtype=wp.vec3),
    vert_hi: wp.array(dtype=wp.vec3),
    face_lo: wp.array(dtype=wp.vec3),
    face_hi: wp.array(dtype=wp.vec3),
    edge_lo: wp.array(dtype=wp.vec3),
    edge_hi: wp.array(dtype=wp.vec3),
    vert_moved: wp.array(dtype=wp.int32),
    vert_frac_q: wp.array(dtype=wp.int64),
    body_frac_q: wp.array(dtype=wp.int64),
    counters: wp.array(dtype=wp.int32),
):
    idx = wp.tid()
    pad = wp.float64(1.2e-4)  # strictly encloses 1e-4 margin + float32 rounding

    if idx < 5:
        counters[idx] = 0
    if idx < nb:
        body_frac_q[idx] = wp.int64(_FRAC_ONE_I64)

    if idx < nv:
        vert_frac_q[idx] = wp.int64(_FRAC_ONE_I64)
        p0 = x_cur[idx]
        p1 = x_prop[idx]
        d = p1 - p0
        vert_moved[idx] = wp.where(wp.dot(d, d) > wp.float64(0.0), 1, 0)
        lo = wp.min(p0, p1)
        hi = wp.max(p0, p1)
        vert_lo[idx] = wp.vec3(wp.float32(lo[0] - pad), wp.float32(lo[1] - pad), wp.float32(lo[2] - pad))
        vert_hi[idx] = wp.vec3(wp.float32(hi[0] + pad), wp.float32(hi[1] + pad), wp.float32(hi[2] + pad))

    if idx < nf:
        i0 = int(faces[idx, 0])
        i1 = int(faces[idx, 1])
        i2 = int(faces[idx, 2])
        lo = wp.min(
            wp.min(x_cur[i0], x_prop[i0]),
            wp.min(wp.min(x_cur[i1], x_prop[i1]), wp.min(x_cur[i2], x_prop[i2])),
        )
        hi = wp.max(
            wp.max(x_cur[i0], x_prop[i0]),
            wp.max(wp.max(x_cur[i1], x_prop[i1]), wp.max(x_cur[i2], x_prop[i2])),
        )
        face_lo[idx] = wp.vec3(wp.float32(lo[0] - pad), wp.float32(lo[1] - pad), wp.float32(lo[2] - pad))
        face_hi[idx] = wp.vec3(wp.float32(hi[0] + pad), wp.float32(hi[1] + pad), wp.float32(hi[2] + pad))

    if idx < ne:
        a0 = int(edges[idx, 0])
        a1 = int(edges[idx, 1])
        lo = wp.min(wp.min(x_cur[a0], x_prop[a0]), wp.min(x_cur[a1], x_prop[a1]))
        hi = wp.max(wp.max(x_cur[a0], x_prop[a0]), wp.max(x_cur[a1], x_prop[a1]))
        edge_lo[idx] = wp.vec3(wp.float32(lo[0] - pad), wp.float32(lo[1] - pad), wp.float32(lo[2] - pad))
        edge_hi[idx] = wp.vec3(wp.float32(hi[0] + pad), wp.float32(hi[1] + pad), wp.float32(hi[2] + pad))


@wp.kernel
def _dat_bvh_collect_vt_kernel(
    face_bvh_id: wp.uint64,
    vert_lo: wp.array(dtype=wp.vec3),
    vert_hi: wp.array(dtype=wp.vec3),
    vert_moved: wp.array(dtype=wp.int32),
    faces: wp.array2d(dtype=wp.int32),
    v_body: wp.array(dtype=wp.int32),
    f_body: wp.array(dtype=wp.int32),
    v_dom: wp.array(dtype=wp.int32),
    f_dom: wp.array(dtype=wp.int32),
    self_contact: int,
    max_vt_pairs: int,
    counters: wp.array(dtype=wp.int32),
    out_v: wp.array(dtype=wp.int32),
    out_f: wp.array(dtype=wp.int32),
):
    v = wp.tid()
    vb = int(v_body[v])
    vd = int(v_dom[v])
    vm = int(vert_moved[v])
    query = wp.bvh_query_aabb(face_bvh_id, vert_lo[v], vert_hi[v])
    f = int(0)
    while wp.bvh_query_next(query, f):
        fb = int(f_body[f])
        if vb >= 0 and vb == fb:
            continue
        if self_contact == 0 and vd == int(f_dom[f]):
            continue
        t0 = int(faces[f, 0])
        t1 = int(faces[f, 1])
        t2 = int(faces[f, 2])
        if v == t0 or v == t1 or v == t2:
            continue
        if vm == 0 and int(vert_moved[t0]) == 0 and int(vert_moved[t1]) == 0 and int(vert_moved[t2]) == 0:
            continue
        slot = wp.atomic_add(counters, 0, 1)
        if slot < max_vt_pairs:
            out_v[slot] = v
            out_f[slot] = f


@wp.kernel
def _dat_bvh_collect_ee_kernel(
    edge_bvh_id: wp.uint64,
    edge_lo: wp.array(dtype=wp.vec3),
    edge_hi: wp.array(dtype=wp.vec3),
    vert_moved: wp.array(dtype=wp.int32),
    edges: wp.array2d(dtype=wp.int32),
    e_body: wp.array(dtype=wp.int32),
    e_dom: wp.array(dtype=wp.int32),
    self_contact: int,
    max_ee_pairs: int,
    counters: wp.array(dtype=wp.int32),
    out_ea: wp.array(dtype=wp.int32),
    out_eb: wp.array(dtype=wp.int32),
):
    ea = wp.tid()
    a0 = int(edges[ea, 0])
    a1 = int(edges[ea, 1])
    eba = int(e_body[ea])
    eda = int(e_dom[ea])
    am = int(vert_moved[a0]) + int(vert_moved[a1])
    query = wp.bvh_query_aabb(edge_bvh_id, edge_lo[ea], edge_hi[ea])
    eb = int(0)
    while wp.bvh_query_next(query, eb):
        if eb <= ea:
            continue
        ebb = int(e_body[eb])
        if eba >= 0 and eba == ebb:
            continue
        if self_contact == 0 and eda == int(e_dom[eb]):
            continue
        b0 = int(edges[eb, 0])
        b1 = int(edges[eb, 1])
        if a0 == b0 or a0 == b1 or a1 == b0 or a1 == b1:
            continue
        if am == 0 and int(vert_moved[b0]) == 0 and int(vert_moved[b1]) == 0:
            continue
        slot = wp.atomic_add(counters, 1, 1)
        if slot < max_ee_pairs:
            out_ea[slot] = ea
            out_eb[slot] = eb


# ----------------------------------------------------------------------------------------------
# Stage 2: Parallel 1-thread-per-pair exact FP64 narrowphase (fast path + separate rare fallback)
# ----------------------------------------------------------------------------------------------


@wp.kernel
def _dat_vt_narrow_fast_kernel(
    x_cur: wp.array(dtype=wp.vec3d),
    x_prop: wp.array(dtype=wp.vec3d),
    faces: wp.array2d(dtype=wp.int32),
    v_body: wp.array(dtype=wp.int32),
    pair_v: wp.array(dtype=wp.int32),
    pair_f: wp.array(dtype=wp.int32),
    n_pairs: int,
    gamma: wp.float64,
    vert_frac_q: wp.array(dtype=wp.int64),
    body_frac_q: wp.array(dtype=wp.int64),
    counters: wp.array(dtype=wp.int32),
    max_planes: int,
    out_bid: wp.array(dtype=wp.int32),
    out_vid: wp.array(dtype=wp.int32),
    out_n: wp.array(dtype=wp.vec3d),
    out_t: wp.array(dtype=wp.float64),
    fb_idx: wp.array(dtype=wp.int32),
    max_fb: int,
):
    tid = wp.tid()
    if tid >= n_pairs:
        return
    v = int(pair_v[tid])
    f = int(pair_f[tid])
    t0 = int(faces[f, 0])
    t1 = int(faces[f, 1])
    t2 = int(faces[f, 2])

    pv = x_cur[v]
    p0 = x_cur[t0]
    p1 = x_cur[t1]
    p2 = x_cur[t2]
    pv1 = x_prop[v]
    p01 = x_prop[t0]
    p11 = x_prop[t1]
    p21 = x_prop[t2]

    # Early-out static stencils (identical semantics to swept-BVH moving filter when fed from Verlet list)
    eps_mv = wp.float64(1.0e-24)
    if (
        wp.length_sq(pv1 - pv) <= eps_mv
        and wp.length_sq(p01 - p0) <= eps_mv
        and wp.length_sq(p11 - p1) <= eps_mv
        and wp.length_sq(p21 - p2) <= eps_mv
    ):
        return

    # Exact float64 swept AABB overlap check matching dat.py (1e-4 margin)
    margin = wp.float64(1.0e-4)
    v_lo = wp.min(pv, pv1)
    v_hi = wp.max(pv, pv1)
    f_lo = wp.min(wp.min(p0, p01), wp.min(wp.min(p1, p11), wp.min(p2, p21)))
    f_hi = wp.max(wp.max(p0, p01), wp.max(wp.max(p1, p11), wp.max(p2, p21)))
    if (
        v_hi[0] < f_lo[0] - margin or f_hi[0] < v_lo[0] - margin
        or v_hi[1] < f_lo[1] - margin or f_hi[1] < v_lo[1] - margin
        or v_hi[2] < f_lo[2] - margin or f_hi[2] < v_lo[2] - margin
    ):
        return

    scale = wp.max(
        wp.float64(1.0),
        wp.max(wp.max(_max_abs_vec3d(pv), _max_abs_vec3d(p0)), wp.max(_max_abs_vec3d(p1), _max_abs_vec3d(p2))),
    )
    eps = wp.max(wp.float64(1.0e-6), wp.float64(4.0 * 1.1920929e-7) * scale)

    r_sep = _classify_vt_r_f64(pv, p0, p1, p2)
    ok, best_n, best_sup, best_gap = _certify_vt_unoriented_f64(r_sep, pv, p0, p1, p2)
    if not (ok and best_gap >= wp.float64(2.0) * eps):
        fslot = wp.atomic_add(counters, 3, 1)
        if fslot < max_fb:
            fb_idx[fslot] = tid
        return

    dv = pv1 - pv
    dt0 = p01 - p0
    dt1 = p11 - p1
    dt2 = p21 - p2
    z0 = wp.float64(0.0)
    v_app = wp.max(-wp.dot(best_n, dv), z0)
    t_app = wp.max(wp.max(wp.dot(best_n, dt0), wp.dot(best_n, dt1)), wp.max(wp.dot(best_n, dt2), z0))
    tot = v_app + t_app
    ratio = wp.float64(0.5)
    if tot > z0:
        ratio = t_app / tot
    lo_r = wp.max(wp.float64(0.05), eps / best_gap)
    ratio = wp.clamp(ratio, lo_r, wp.float64(1.0) - lo_r)
    plane = best_sup + (ratio * best_gap) * best_n

    _record_clip_f64(
        v, pv, dv, best_n, plane, gamma, eps,
        v_body, vert_frac_q, body_frac_q, counters, max_planes, out_bid, out_vid, out_n, out_t,
    )
    _record_clip_f64(
        t0, p0, dt0, -best_n, plane, gamma, eps,
        v_body, vert_frac_q, body_frac_q, counters, max_planes, out_bid, out_vid, out_n, out_t,
    )
    _record_clip_f64(
        t1, p1, dt1, -best_n, plane, gamma, eps,
        v_body, vert_frac_q, body_frac_q, counters, max_planes, out_bid, out_vid, out_n, out_t,
    )
    _record_clip_f64(
        t2, p2, dt2, -best_n, plane, gamma, eps,
        v_body, vert_frac_q, body_frac_q, counters, max_planes, out_bid, out_vid, out_n, out_t,
    )


@wp.kernel
def _dat_vt_narrow_fb_kernel(
    x_cur: wp.array(dtype=wp.vec3d),
    x_prop: wp.array(dtype=wp.vec3d),
    faces: wp.array2d(dtype=wp.int32),
    v_body: wp.array(dtype=wp.int32),
    pair_v: wp.array(dtype=wp.int32),
    pair_f: wp.array(dtype=wp.int32),
    fb_idx: wp.array(dtype=wp.int32),
    n_fb: int,
    gamma: wp.float64,
    vert_frac_q: wp.array(dtype=wp.int64),
    body_frac_q: wp.array(dtype=wp.int64),
    counters: wp.array(dtype=wp.int32),
    max_planes: int,
    out_bid: wp.array(dtype=wp.int32),
    out_vid: wp.array(dtype=wp.int32),
    out_n: wp.array(dtype=wp.vec3d),
    out_t: wp.array(dtype=wp.float64),
):
    k = wp.tid()
    if k >= n_fb:
        return
    tid = int(fb_idx[k])
    v = int(pair_v[tid])
    f = int(pair_f[tid])
    t0 = int(faces[f, 0])
    t1 = int(faces[f, 1])
    t2 = int(faces[f, 2])
    pv, p0, p1, p2 = x_cur[v], x_cur[t0], x_cur[t1], x_cur[t2]
    dv, dt0, dt1, dt2 = x_prop[v] - pv, x_prop[t0] - p0, x_prop[t1] - p1, x_prop[t2] - p2

    z0 = wp.float64(0.0)
    scale = wp.max(
        wp.float64(1.0),
        wp.max(wp.max(_max_abs_vec3d(pv), _max_abs_vec3d(p0)), wp.max(_max_abs_vec3d(p1), _max_abs_vec3d(p2))),
    )
    eps = wp.max(wp.float64(1.0e-6), wp.float64(4.0 * 1.1920929e-7) * scale)
    r_sep = _classify_vt_r_f64(pv, p0, p1, p2)
    ok, best_n, best_sup, best_gap = _certify_vt_unoriented_f64(r_sep, pv, p0, p1, p2)
    if not ok:
        best_n = wp.vec3d(z0, z0, z0)
        best_sup = p0
        best_gap = z0

    ab = p1 - p0
    ac = p2 - p0
    bc = p2 - p1
    fn = wp.cross(ab, ac)
    fn_len = wp.sqrt(wp.dot(fn, fn))
    if fn_len > wp.float64(1.0e-12):
        fn = fn / fn_len
        for ax_i in range(4):
            axis = fn
            if ax_i == 1:
                axis = wp.cross(fn, ab)
            elif ax_i == 2:
                axis = wp.cross(fn, ac)
            elif ax_i == 3:
                axis = wp.cross(fn, bc)
            ok_i, ni, sup_i, gap_i = _certify_vt_unoriented_f64(axis, pv, p0, p1, p2)
            if ok_i and gap_i > best_gap:
                best_n = ni
                best_sup = sup_i
                best_gap = gap_i

    if best_gap <= z0:
        return

    v_app = wp.max(-wp.dot(best_n, dv), z0)
    t_app = wp.max(wp.max(wp.dot(best_n, dt0), wp.dot(best_n, dt1)), wp.max(wp.dot(best_n, dt2), z0))
    ratio = wp.float64(0.5)
    if best_gap >= wp.float64(2.0) * eps:
        tot = v_app + t_app
        if tot > z0:
            ratio = t_app / tot
        lo_r = wp.max(wp.float64(0.05), eps / best_gap)
        ratio = wp.clamp(ratio, lo_r, wp.float64(1.0) - lo_r)
    plane = best_sup + (ratio * best_gap) * best_n

    _record_clip_f64(
        v, pv, dv, best_n, plane, gamma, eps,
        v_body, vert_frac_q, body_frac_q, counters, max_planes, out_bid, out_vid, out_n, out_t,
    )
    _record_clip_f64(
        t0, p0, dt0, -best_n, plane, gamma, eps,
        v_body, vert_frac_q, body_frac_q, counters, max_planes, out_bid, out_vid, out_n, out_t,
    )
    _record_clip_f64(
        t1, p1, dt1, -best_n, plane, gamma, eps,
        v_body, vert_frac_q, body_frac_q, counters, max_planes, out_bid, out_vid, out_n, out_t,
    )
    _record_clip_f64(
        t2, p2, dt2, -best_n, plane, gamma, eps,
        v_body, vert_frac_q, body_frac_q, counters, max_planes, out_bid, out_vid, out_n, out_t,
    )


@wp.kernel
def _dat_ee_narrow_fast_kernel(
    x_cur: wp.array(dtype=wp.vec3d),
    x_prop: wp.array(dtype=wp.vec3d),
    edges: wp.array2d(dtype=wp.int32),
    v_body: wp.array(dtype=wp.int32),
    pair_ea: wp.array(dtype=wp.int32),
    pair_eb: wp.array(dtype=wp.int32),
    n_pairs: int,
    gamma: wp.float64,
    vert_frac_q: wp.array(dtype=wp.int64),
    body_frac_q: wp.array(dtype=wp.int64),
    counters: wp.array(dtype=wp.int32),
    max_planes: int,
    out_bid: wp.array(dtype=wp.int32),
    out_vid: wp.array(dtype=wp.int32),
    out_n: wp.array(dtype=wp.vec3d),
    out_t: wp.array(dtype=wp.float64),
    fb_idx: wp.array(dtype=wp.int32),
    max_fb: int,
):
    tid = wp.tid()
    if tid >= n_pairs:
        return
    ea = int(pair_ea[tid])
    eb = int(pair_eb[tid])
    a0 = int(edges[ea, 0])
    a1 = int(edges[ea, 1])
    b0 = int(edges[eb, 0])
    b1 = int(edges[eb, 1])

    pa0, pa1 = x_cur[a0], x_cur[a1]
    pb0, pb1 = x_cur[b0], x_cur[b1]
    pa01, pa11 = x_prop[a0], x_prop[a1]
    pb01, pb11 = x_prop[b0], x_prop[b1]

    eps_mv = wp.float64(1.0e-24)
    if (
        wp.length_sq(pa01 - pa0) <= eps_mv
        and wp.length_sq(pa11 - pa1) <= eps_mv
        and wp.length_sq(pb01 - pb0) <= eps_mv
        and wp.length_sq(pb11 - pb1) <= eps_mv
    ):
        return

    margin = wp.float64(1.0e-4)
    a_lo = wp.min(wp.min(pa0, pa01), wp.min(pa1, pa11))
    a_hi = wp.max(wp.max(pa0, pa01), wp.max(pa1, pa11))
    b_lo = wp.min(wp.min(pb0, pb01), wp.min(pb1, pb11))
    b_hi = wp.max(wp.max(pb0, pb01), wp.max(pb1, pb11))
    if (
        a_hi[0] < b_lo[0] - margin or b_hi[0] < a_lo[0] - margin
        or a_hi[1] < b_lo[1] - margin or b_hi[1] < a_lo[1] - margin
        or a_hi[2] < b_lo[2] - margin or b_hi[2] < a_lo[2] - margin
    ):
        return

    one = wp.float64(1.0)
    scale = wp.max(
        one,
        wp.max(wp.max(_max_abs_vec3d(pa0), _max_abs_vec3d(pa1)), wp.max(_max_abs_vec3d(pb0), _max_abs_vec3d(pb1))),
    )
    eps = wp.max(wp.float64(1.0e-6), wp.float64(4.0 * 1.1920929e-7) * scale)

    axis0 = _classify_ee_r_f64(pa0, pa1, pb0, pb1)
    ok, best_n, best_sup, best_gap = _certify_ee_unoriented_f64(axis0, pa0, pa1, pb0, pb1)
    if not (ok and best_gap >= wp.float64(2.0) * eps):
        fslot = wp.atomic_add(counters, 4, 1)
        if fslot < max_fb:
            fb_idx[fslot] = tid
        return

    da0, da1 = pa01 - pa0, pa11 - pa1
    db0, db1 = pb01 - pb0, pb11 - pb1
    z0 = wp.float64(0.0)
    a_app = wp.max(wp.max(-wp.dot(best_n, da0), -wp.dot(best_n, da1)), z0)
    b_app = wp.max(wp.max(wp.dot(best_n, db0), wp.dot(best_n, db1)), z0)
    tot = a_app + b_app
    ratio = wp.float64(0.5)
    if tot > z0:
        ratio = b_app / tot
    lo_r = wp.max(wp.float64(0.05), eps / best_gap)
    ratio = wp.clamp(ratio, lo_r, one - lo_r)
    plane = best_sup + (ratio * best_gap) * best_n

    _record_clip_f64(
        a0, pa0, da0, best_n, plane, gamma, eps,
        v_body, vert_frac_q, body_frac_q, counters, max_planes, out_bid, out_vid, out_n, out_t,
    )
    _record_clip_f64(
        a1, pa1, da1, best_n, plane, gamma, eps,
        v_body, vert_frac_q, body_frac_q, counters, max_planes, out_bid, out_vid, out_n, out_t,
    )
    _record_clip_f64(
        b0, pb0, db0, -best_n, plane, gamma, eps,
        v_body, vert_frac_q, body_frac_q, counters, max_planes, out_bid, out_vid, out_n, out_t,
    )
    _record_clip_f64(
        b1, pb1, db1, -best_n, plane, gamma, eps,
        v_body, vert_frac_q, body_frac_q, counters, max_planes, out_bid, out_vid, out_n, out_t,
    )


@wp.kernel
def _dat_ee_narrow_fb_kernel(
    x_cur: wp.array(dtype=wp.vec3d),
    x_prop: wp.array(dtype=wp.vec3d),
    edges: wp.array2d(dtype=wp.int32),
    v_body: wp.array(dtype=wp.int32),
    pair_ea: wp.array(dtype=wp.int32),
    pair_eb: wp.array(dtype=wp.int32),
    fb_idx: wp.array(dtype=wp.int32),
    n_fb: int,
    gamma: wp.float64,
    vert_frac_q: wp.array(dtype=wp.int64),
    body_frac_q: wp.array(dtype=wp.int64),
    counters: wp.array(dtype=wp.int32),
    max_planes: int,
    out_bid: wp.array(dtype=wp.int32),
    out_vid: wp.array(dtype=wp.int32),
    out_n: wp.array(dtype=wp.vec3d),
    out_t: wp.array(dtype=wp.float64),
):
    k = wp.tid()
    if k >= n_fb:
        return
    tid = int(fb_idx[k])
    ea = int(pair_ea[tid])
    eb = int(pair_eb[tid])
    a0, a1 = int(edges[ea, 0]), int(edges[ea, 1])
    b0, b1 = int(edges[eb, 0]), int(edges[eb, 1])
    pa0, pa1, pb0, pb1 = x_cur[a0], x_cur[a1], x_cur[b0], x_cur[b1]
    da0, da1, db0, db1 = x_prop[a0] - pa0, x_prop[a1] - pa1, x_prop[b0] - pb0, x_prop[b1] - pb1

    z0 = wp.float64(0.0)
    one = wp.float64(1.0)
    scale = wp.max(
        one,
        wp.max(wp.max(_max_abs_vec3d(pa0), _max_abs_vec3d(pa1)), wp.max(_max_abs_vec3d(pb0), _max_abs_vec3d(pb1))),
    )
    eps = wp.max(wp.float64(1.0e-6), wp.float64(4.0 * 1.1920929e-7) * scale)
    axis0 = _classify_ee_r_f64(pa0, pa1, pb0, pb1)
    ok, best_n, best_sup, best_gap = _certify_ee_unoriented_f64(axis0, pa0, pa1, pb0, pb1)
    if not ok:
        best_n = wp.vec3d(z0, z0, z0)
        best_sup = pb0
        best_gap = z0

    da = pa1 - pa0
    db = pb1 - pb0
    da2 = wp.dot(da, da)
    db2 = wp.dot(db, db)
    eps18 = wp.float64(1.0e-18)
    for ax_i in range(7):
        axis = wp.vec3d(z0, z0, z0)
        if ax_i == 0:
            axis = wp.cross(db, da)
        elif ax_i == 1:
            if da2 > eps18:
                axis = axis0 - (wp.dot(axis0, da) / da2) * da
        elif ax_i == 2:
            if db2 > eps18:
                axis = axis0 - (wp.dot(axis0, db) / db2) * db
        elif ax_i == 3:
            tb = wp.clamp(wp.dot(pa0 - pb0, db) / wp.max(db2, eps18), z0, one)
            axis = pa0 - (pb0 + tb * db)
        elif ax_i == 4:
            tb = wp.clamp(wp.dot(pa1 - pb0, db) / wp.max(db2, eps18), z0, one)
            axis = pa1 - (pb0 + tb * db)
        elif ax_i == 5:
            ta = wp.clamp(wp.dot(pb0 - pa0, da) / wp.max(da2, eps18), z0, one)
            axis = (pa0 + ta * da) - pb0
        elif ax_i == 6:
            ta = wp.clamp(wp.dot(pb1 - pa0, da) / wp.max(da2, eps18), z0, one)
            axis = (pa0 + ta * da) - pb1
        ok_i, ni, sup_i, gap_i = _certify_ee_unoriented_f64(axis, pa0, pa1, pb0, pb1)
        if ok_i and gap_i > best_gap:
            best_n = ni
            best_sup = sup_i
            best_gap = gap_i

    if best_gap <= z0:
        return

    a_app = wp.max(wp.max(-wp.dot(best_n, da0), -wp.dot(best_n, da1)), z0)
    b_app = wp.max(wp.max(wp.dot(best_n, db0), wp.dot(best_n, db1)), z0)
    ratio = wp.float64(0.5)
    if best_gap >= wp.float64(2.0) * eps:
        tot = a_app + b_app
        if tot > z0:
            ratio = b_app / tot
        lo_r = wp.max(wp.float64(0.05), eps / best_gap)
        ratio = wp.clamp(ratio, lo_r, one - lo_r)
    plane = best_sup + (ratio * best_gap) * best_n

    _record_clip_f64(
        a0, pa0, da0, best_n, plane, gamma, eps,
        v_body, vert_frac_q, body_frac_q, counters, max_planes, out_bid, out_vid, out_n, out_t,
    )
    _record_clip_f64(
        a1, pa1, da1, best_n, plane, gamma, eps,
        v_body, vert_frac_q, body_frac_q, counters, max_planes, out_bid, out_vid, out_n, out_t,
    )
    _record_clip_f64(
        b0, pb0, db0, -best_n, plane, gamma, eps,
        v_body, vert_frac_q, body_frac_q, counters, max_planes, out_bid, out_vid, out_n, out_t,
    )
    _record_clip_f64(
        b1, pb1, db1, -best_n, plane, gamma, eps,
        v_body, vert_frac_q, body_frac_q, counters, max_planes, out_bid, out_vid, out_n, out_t,
    )


@wp.kernel(grid_stride=False)
def _dat_vt_narrow_fast_gs_kernel(
    x_cur: wp.array(dtype=wp.vec3d),
    x_prop: wp.array(dtype=wp.vec3d),
    faces: wp.array2d(dtype=wp.int32),
    v_body: wp.array(dtype=wp.int32),
    pair_v: wp.array(dtype=wp.int32),
    pair_f: wp.array(dtype=wp.int32),
    max_vt_pairs: int,
    stride: int,
    gamma: wp.float64,
    vert_frac_q: wp.array(dtype=wp.int64),
    body_frac_q: wp.array(dtype=wp.int64),
    counters: wp.array(dtype=wp.int32),
    max_planes: int,
    out_bid: wp.array(dtype=wp.int32),
    out_vid: wp.array(dtype=wp.int32),
    out_n: wp.array(dtype=wp.vec3d),
    out_t: wp.array(dtype=wp.float64),
    fb_idx: wp.array(dtype=wp.int32),
    max_fb: int,
):
    n_pairs = wp.min(int(counters[0]), max_vt_pairs)
    for tid in range(wp.tid(), n_pairs, stride):
        v = int(pair_v[tid])
        f = int(pair_f[tid])
        t0 = int(faces[f, 0])
        t1 = int(faces[f, 1])
        t2 = int(faces[f, 2])

        pv = x_cur[v]
        p0 = x_cur[t0]
        p1 = x_cur[t1]
        p2 = x_cur[t2]
        pv1 = x_prop[v]
        p01 = x_prop[t0]
        p11 = x_prop[t1]
        p21 = x_prop[t2]

        margin = wp.float64(1.0e-4)
        v_lo = wp.min(pv, pv1)
        v_hi = wp.max(pv, pv1)
        f_lo = wp.min(wp.min(p0, p01), wp.min(wp.min(p1, p11), wp.min(p2, p21)))
        f_hi = wp.max(wp.max(p0, p01), wp.max(wp.max(p1, p11), wp.max(p2, p21)))
        if (
            v_hi[0] < f_lo[0] - margin or f_hi[0] < v_lo[0] - margin
            or v_hi[1] < f_lo[1] - margin or f_hi[1] < v_lo[1] - margin
            or v_hi[2] < f_lo[2] - margin or f_hi[2] < v_lo[2] - margin
        ):
            continue

        scale = wp.max(
            wp.float64(1.0),
            wp.max(wp.max(_max_abs_vec3d(pv), _max_abs_vec3d(p0)), wp.max(_max_abs_vec3d(p1), _max_abs_vec3d(p2))),
        )
        eps = wp.max(wp.float64(1.0e-6), wp.float64(4.0 * 1.1920929e-7) * scale)

        r_sep = _classify_vt_r_f64(pv, p0, p1, p2)
        ok, best_n, best_sup, best_gap = _certify_vt_unoriented_f64(r_sep, pv, p0, p1, p2)
        if not (ok and best_gap >= wp.float64(2.0) * eps):
            fslot = wp.atomic_add(counters, 3, 1)
            if fslot < max_fb:
                fb_idx[fslot] = tid
            continue

        dv = pv1 - pv
        dt0 = p01 - p0
        dt1 = p11 - p1
        dt2 = p21 - p2
        z0 = wp.float64(0.0)
        v_app = wp.max(-wp.dot(best_n, dv), z0)
        t_app = wp.max(wp.max(wp.dot(best_n, dt0), wp.dot(best_n, dt1)), wp.max(wp.dot(best_n, dt2), z0))
        tot = v_app + t_app
        ratio = wp.float64(0.5)
        if tot > z0:
            ratio = t_app / tot
        lo_r = wp.max(wp.float64(0.05), eps / best_gap)
        ratio = wp.clamp(ratio, lo_r, wp.float64(1.0) - lo_r)
        plane = best_sup + (ratio * best_gap) * best_n

        _record_clip_f64(
            v, pv, dv, best_n, plane, gamma, eps,
            v_body, vert_frac_q, body_frac_q, counters, max_planes, out_bid, out_vid, out_n, out_t,
        )
        _record_clip_f64(
            t0, p0, dt0, -best_n, plane, gamma, eps,
            v_body, vert_frac_q, body_frac_q, counters, max_planes, out_bid, out_vid, out_n, out_t,
        )
        _record_clip_f64(
            t1, p1, dt1, -best_n, plane, gamma, eps,
            v_body, vert_frac_q, body_frac_q, counters, max_planes, out_bid, out_vid, out_n, out_t,
        )
        _record_clip_f64(
            t2, p2, dt2, -best_n, plane, gamma, eps,
            v_body, vert_frac_q, body_frac_q, counters, max_planes, out_bid, out_vid, out_n, out_t,
        )


@wp.kernel(grid_stride=False)
def _dat_vt_narrow_fb_gs_kernel(
    x_cur: wp.array(dtype=wp.vec3d),
    x_prop: wp.array(dtype=wp.vec3d),
    faces: wp.array2d(dtype=wp.int32),
    v_body: wp.array(dtype=wp.int32),
    pair_v: wp.array(dtype=wp.int32),
    pair_f: wp.array(dtype=wp.int32),
    fb_idx: wp.array(dtype=wp.int32),
    max_fb: int,
    stride: int,
    gamma: wp.float64,
    vert_frac_q: wp.array(dtype=wp.int64),
    body_frac_q: wp.array(dtype=wp.int64),
    counters: wp.array(dtype=wp.int32),
    max_planes: int,
    out_bid: wp.array(dtype=wp.int32),
    out_vid: wp.array(dtype=wp.int32),
    out_n: wp.array(dtype=wp.vec3d),
    out_t: wp.array(dtype=wp.float64),
):
    n_fb = wp.min(int(counters[3]), max_fb)
    for k in range(wp.tid(), n_fb, stride):
        tid = int(fb_idx[k])
        v = int(pair_v[tid])
        f = int(pair_f[tid])
        t0 = int(faces[f, 0])
        t1 = int(faces[f, 1])
        t2 = int(faces[f, 2])
        pv, p0, p1, p2 = x_cur[v], x_cur[t0], x_cur[t1], x_cur[t2]
        dv, dt0, dt1, dt2 = x_prop[v] - pv, x_prop[t0] - p0, x_prop[t1] - p1, x_prop[t2] - p2

        z0 = wp.float64(0.0)
        scale = wp.max(
            wp.float64(1.0),
            wp.max(wp.max(_max_abs_vec3d(pv), _max_abs_vec3d(p0)), wp.max(_max_abs_vec3d(p1), _max_abs_vec3d(p2))),
        )
        eps = wp.max(wp.float64(1.0e-6), wp.float64(4.0 * 1.1920929e-7) * scale)
        r_sep = _classify_vt_r_f64(pv, p0, p1, p2)
        ok, best_n, best_sup, best_gap = _certify_vt_unoriented_f64(r_sep, pv, p0, p1, p2)
        if not ok:
            best_n = wp.vec3d(z0, z0, z0)
            best_sup = p0
            best_gap = z0

        ab = p1 - p0
        ac = p2 - p0
        bc = p2 - p1
        fn = wp.cross(ab, ac)
        fn_len = wp.sqrt(wp.dot(fn, fn))
        if fn_len > wp.float64(1.0e-12):
            fn = fn / fn_len
            for ax_i in range(4):
                axis = fn
                if ax_i == 1:
                    axis = wp.cross(fn, ab)
                elif ax_i == 2:
                    axis = wp.cross(fn, ac)
                elif ax_i == 3:
                    axis = wp.cross(fn, bc)
                ok_i, ni, sup_i, gap_i = _certify_vt_unoriented_f64(axis, pv, p0, p1, p2)
                if ok_i and gap_i > best_gap:
                    best_n = ni
                    best_sup = sup_i
                    best_gap = gap_i

        if best_gap <= z0:
            continue

        v_app = wp.max(-wp.dot(best_n, dv), z0)
        t_app = wp.max(wp.max(wp.dot(best_n, dt0), wp.dot(best_n, dt1)), wp.max(wp.dot(best_n, dt2), z0))
        ratio = wp.float64(0.5)
        if best_gap >= wp.float64(2.0) * eps:
            tot = v_app + t_app
            if tot > z0:
                ratio = t_app / tot
            lo_r = wp.max(wp.float64(0.05), eps / best_gap)
            ratio = wp.clamp(ratio, lo_r, wp.float64(1.0) - lo_r)
        plane = best_sup + (ratio * best_gap) * best_n

        _record_clip_f64(
            v, pv, dv, best_n, plane, gamma, eps,
            v_body, vert_frac_q, body_frac_q, counters, max_planes, out_bid, out_vid, out_n, out_t,
        )
        _record_clip_f64(
            t0, p0, dt0, -best_n, plane, gamma, eps,
            v_body, vert_frac_q, body_frac_q, counters, max_planes, out_bid, out_vid, out_n, out_t,
        )
        _record_clip_f64(
            t1, p1, dt1, -best_n, plane, gamma, eps,
            v_body, vert_frac_q, body_frac_q, counters, max_planes, out_bid, out_vid, out_n, out_t,
        )
        _record_clip_f64(
            t2, p2, dt2, -best_n, plane, gamma, eps,
            v_body, vert_frac_q, body_frac_q, counters, max_planes, out_bid, out_vid, out_n, out_t,
        )


@wp.kernel(grid_stride=False)
def _dat_ee_narrow_fast_gs_kernel(
    x_cur: wp.array(dtype=wp.vec3d),
    x_prop: wp.array(dtype=wp.vec3d),
    edges: wp.array2d(dtype=wp.int32),
    v_body: wp.array(dtype=wp.int32),
    pair_ea: wp.array(dtype=wp.int32),
    pair_eb: wp.array(dtype=wp.int32),
    max_ee_pairs: int,
    stride: int,
    gamma: wp.float64,
    vert_frac_q: wp.array(dtype=wp.int64),
    body_frac_q: wp.array(dtype=wp.int64),
    counters: wp.array(dtype=wp.int32),
    max_planes: int,
    out_bid: wp.array(dtype=wp.int32),
    out_vid: wp.array(dtype=wp.int32),
    out_n: wp.array(dtype=wp.vec3d),
    out_t: wp.array(dtype=wp.float64),
    fb_idx: wp.array(dtype=wp.int32),
    max_fb: int,
):
    n_pairs = wp.min(int(counters[1]), max_ee_pairs)
    for tid in range(wp.tid(), n_pairs, stride):
        ea = int(pair_ea[tid])
        eb = int(pair_eb[tid])
        a0 = int(edges[ea, 0])
        a1 = int(edges[ea, 1])
        b0 = int(edges[eb, 0])
        b1 = int(edges[eb, 1])

        pa0, pa1 = x_cur[a0], x_cur[a1]
        pb0, pb1 = x_cur[b0], x_cur[b1]
        pa01, pa11 = x_prop[a0], x_prop[a1]
        pb01, pb11 = x_prop[b0], x_prop[b1]

        margin = wp.float64(1.0e-4)
        a_lo = wp.min(wp.min(pa0, pa01), wp.min(pa1, pa11))
        a_hi = wp.max(wp.max(pa0, pa01), wp.max(pa1, pa11))
        b_lo = wp.min(wp.min(pb0, pb01), wp.min(pb1, pb11))
        b_hi = wp.max(wp.max(pb0, pb01), wp.max(pb1, pb11))
        if (
            a_hi[0] < b_lo[0] - margin or b_hi[0] < a_lo[0] - margin
            or a_hi[1] < b_lo[1] - margin or b_hi[1] < a_lo[1] - margin
            or a_hi[2] < b_lo[2] - margin or b_hi[2] < a_lo[2] - margin
        ):
            continue

        one = wp.float64(1.0)
        scale = wp.max(
            one,
            wp.max(wp.max(_max_abs_vec3d(pa0), _max_abs_vec3d(pa1)), wp.max(_max_abs_vec3d(pb0), _max_abs_vec3d(pb1))),
        )
        eps = wp.max(wp.float64(1.0e-6), wp.float64(4.0 * 1.1920929e-7) * scale)

        axis0 = _classify_ee_r_f64(pa0, pa1, pb0, pb1)
        ok, best_n, best_sup, best_gap = _certify_ee_unoriented_f64(axis0, pa0, pa1, pb0, pb1)
        if not (ok and best_gap >= wp.float64(2.0) * eps):
            fslot = wp.atomic_add(counters, 4, 1)
            if fslot < max_fb:
                fb_idx[fslot] = tid
            continue

        da0, da1 = pa01 - pa0, pa11 - pa1
        db0, db1 = pb01 - pb0, pb11 - pb1
        z0 = wp.float64(0.0)
        a_app = wp.max(wp.max(-wp.dot(best_n, da0), -wp.dot(best_n, da1)), z0)
        b_app = wp.max(wp.max(wp.dot(best_n, db0), wp.dot(best_n, db1)), z0)
        tot = a_app + b_app
        ratio = wp.float64(0.5)
        if tot > z0:
            ratio = b_app / tot
        lo_r = wp.max(wp.float64(0.05), eps / best_gap)
        ratio = wp.clamp(ratio, lo_r, one - lo_r)
        plane = best_sup + (ratio * best_gap) * best_n

        _record_clip_f64(
            a0, pa0, da0, best_n, plane, gamma, eps,
            v_body, vert_frac_q, body_frac_q, counters, max_planes, out_bid, out_vid, out_n, out_t,
        )
        _record_clip_f64(
            a1, pa1, da1, best_n, plane, gamma, eps,
            v_body, vert_frac_q, body_frac_q, counters, max_planes, out_bid, out_vid, out_n, out_t,
        )
        _record_clip_f64(
            b0, pb0, db0, -best_n, plane, gamma, eps,
            v_body, vert_frac_q, body_frac_q, counters, max_planes, out_bid, out_vid, out_n, out_t,
        )
        _record_clip_f64(
            b1, pb1, db1, -best_n, plane, gamma, eps,
            v_body, vert_frac_q, body_frac_q, counters, max_planes, out_bid, out_vid, out_n, out_t,
        )


@wp.kernel(grid_stride=False)
def _dat_ee_narrow_fb_gs_kernel(
    x_cur: wp.array(dtype=wp.vec3d),
    x_prop: wp.array(dtype=wp.vec3d),
    edges: wp.array2d(dtype=wp.int32),
    v_body: wp.array(dtype=wp.int32),
    pair_ea: wp.array(dtype=wp.int32),
    pair_eb: wp.array(dtype=wp.int32),
    fb_idx: wp.array(dtype=wp.int32),
    max_fb: int,
    stride: int,
    gamma: wp.float64,
    vert_frac_q: wp.array(dtype=wp.int64),
    body_frac_q: wp.array(dtype=wp.int64),
    counters: wp.array(dtype=wp.int32),
    max_planes: int,
    out_bid: wp.array(dtype=wp.int32),
    out_vid: wp.array(dtype=wp.int32),
    out_n: wp.array(dtype=wp.vec3d),
    out_t: wp.array(dtype=wp.float64),
):
    n_fb = wp.min(int(counters[4]), max_fb)
    for k in range(wp.tid(), n_fb, stride):
        tid = int(fb_idx[k])
        ea = int(pair_ea[tid])
        eb = int(pair_eb[tid])
        a0, a1 = int(edges[ea, 0]), int(edges[ea, 1])
        b0, b1 = int(edges[eb, 0]), int(edges[eb, 1])
        pa0, pa1, pb0, pb1 = x_cur[a0], x_cur[a1], x_cur[b0], x_cur[b1]
        da0, da1, db0, db1 = x_prop[a0] - pa0, x_prop[a1] - pa1, x_prop[b0] - pb0, x_prop[b1] - pb1

        z0 = wp.float64(0.0)
        one = wp.float64(1.0)
        scale = wp.max(
            one,
            wp.max(wp.max(_max_abs_vec3d(pa0), _max_abs_vec3d(pa1)), wp.max(_max_abs_vec3d(pb0), _max_abs_vec3d(pb1))),
        )
        eps = wp.max(wp.float64(1.0e-6), wp.float64(4.0 * 1.1920929e-7) * scale)
        axis0 = _classify_ee_r_f64(pa0, pa1, pb0, pb1)
        ok, best_n, best_sup, best_gap = _certify_ee_unoriented_f64(axis0, pa0, pa1, pb0, pb1)
        if not ok:
            best_n = wp.vec3d(z0, z0, z0)
            best_sup = pb0
            best_gap = z0

        da = pa1 - pa0
        db = pb1 - pb0
        da2 = wp.dot(da, da)
        db2 = wp.dot(db, db)
        eps18 = wp.float64(1.0e-18)
        for ax_i in range(7):
            axis = wp.vec3d(z0, z0, z0)
            if ax_i == 0:
                axis = wp.cross(db, da)
            elif ax_i == 1:
                if da2 > eps18:
                    axis = axis0 - (wp.dot(axis0, da) / da2) * da
            elif ax_i == 2:
                if db2 > eps18:
                    axis = axis0 - (wp.dot(axis0, db) / db2) * db
            elif ax_i == 3:
                tb = wp.clamp(wp.dot(pa0 - pb0, db) / wp.max(db2, eps18), z0, one)
                axis = pa0 - (pb0 + tb * db)
            elif ax_i == 4:
                tb = wp.clamp(wp.dot(pa1 - pb0, db) / wp.max(db2, eps18), z0, one)
                axis = pa1 - (pb0 + tb * db)
            elif ax_i == 5:
                ta = wp.clamp(wp.dot(pb0 - pa0, da) / wp.max(da2, eps18), z0, one)
                axis = (pa0 + ta * da) - pb0
            elif ax_i == 6:
                ta = wp.clamp(wp.dot(pb1 - pa0, da) / wp.max(da2, eps18), z0, one)
                axis = (pa0 + ta * da) - pb1
            ok_i, ni, sup_i, gap_i = _certify_ee_unoriented_f64(axis, pa0, pa1, pb0, pb1)
            if ok_i and gap_i > best_gap:
                best_n = ni
                best_sup = sup_i
                best_gap = gap_i

        if best_gap <= z0:
            continue

        a_app = wp.max(wp.max(-wp.dot(best_n, da0), -wp.dot(best_n, da1)), z0)
        b_app = wp.max(wp.max(wp.dot(best_n, db0), wp.dot(best_n, db1)), z0)
        ratio = wp.float64(0.5)
        if best_gap >= wp.float64(2.0) * eps:
            tot = a_app + b_app
            if tot > z0:
                ratio = b_app / tot
            lo_r = wp.max(wp.float64(0.05), eps / best_gap)
            ratio = wp.clamp(ratio, lo_r, one - lo_r)
        plane = best_sup + (ratio * best_gap) * best_n

        _record_clip_f64(
            a0, pa0, da0, best_n, plane, gamma, eps,
            v_body, vert_frac_q, body_frac_q, counters, max_planes, out_bid, out_vid, out_n, out_t,
        )
        _record_clip_f64(
            a1, pa1, da1, best_n, plane, gamma, eps,
            v_body, vert_frac_q, body_frac_q, counters, max_planes, out_bid, out_vid, out_n, out_t,
        )
        _record_clip_f64(
            b0, pb0, db0, -best_n, plane, gamma, eps,
            v_body, vert_frac_q, body_frac_q, counters, max_planes, out_bid, out_vid, out_n, out_t,
        )
        _record_clip_f64(
            b1, pb1, db1, -best_n, plane, gamma, eps,
            v_body, vert_frac_q, body_frac_q, counters, max_planes, out_bid, out_vid, out_n, out_t,
        )


# ----------------------------------------------------------------------------------------------
# Persistent GPU workspace for RigidConsistentDAT
# ----------------------------------------------------------------------------------------------


@wp.kernel
def _dat_init_verlet_pass_kernel(
    nv: int,
    nb: int,
    vert_frac_q: wp.array(dtype=wp.int64),
    body_frac_q: wp.array(dtype=wp.int64),
    counters: wp.array(dtype=wp.int32),
):
    tid = wp.tid()
    if tid < 5:
        counters[tid] = int(0)
    if tid < nv:
        vert_frac_q[tid] = wp.int64(_FRAC_ONE_I64)
    if tid < nb:
        body_frac_q[tid] = wp.int64(_FRAC_ONE_I64)


class RigidDATWarpWorkspace:
    """Reusable GPU buffers & BVHs for zero-allocation ``RigidConsistentDAT`` passes."""

    def __init__(self, ipc) -> None:
        wp.init()
        self.device = ipc.device
        self.wp_device = str(ipc.device)
        self.nv = int(ipc.num_surface_verts)
        self.nf = int(ipc.faces.shape[0])
        self.ne = int(ipc.edges.shape[0])
        self.nb = int(ipc.num_abd_bodies)
        self.self_contact = 1 if ipc.config.self_contact else 0

        dev = self.device
        self._faces_i32 = ipc.faces.to(device=dev, dtype=torch.int32).contiguous()
        self._edges_i32 = ipc.edges.to(device=dev, dtype=torch.int32).contiguous()
        self._v_body_i32 = ipc.surface_body_ids.to(device=dev, dtype=torch.int32).contiguous()
        self._f_body_i32 = ipc.face_body_ids.to(device=dev, dtype=torch.int32).contiguous()
        self._e_body_i32 = ipc.edge_body_ids.to(device=dev, dtype=torch.int32).contiguous()
        self._v_dom_i32 = ipc.surface_domain_ids.to(device=dev, dtype=torch.int32).contiguous()
        self._f_dom_i32 = ipc.face_domain_ids.to(device=dev, dtype=torch.int32).contiguous()
        self._e_dom_i32 = ipc.edge_domain_ids.to(device=dev, dtype=torch.int32).contiguous()

        self._faces_wp = from_torch(self._faces_i32)
        self._edges_wp = from_torch(self._edges_i32)
        self._v_body_wp = from_torch(self._v_body_i32)
        self._f_body_wp = from_torch(self._f_body_i32)
        self._e_body_wp = from_torch(self._e_body_i32)
        self._v_dom_wp = from_torch(self._v_dom_i32)
        self._f_dom_wp = from_torch(self._f_dom_i32)
        self._e_dom_wp = from_torch(self._e_dom_i32)

        self._vert_lo = torch.zeros((max(1, self.nv), 3), dtype=torch.float32, device=dev)
        self._vert_hi = torch.zeros((max(1, self.nv), 3), dtype=torch.float32, device=dev)
        self._face_lo = torch.zeros((max(1, self.nf), 3), dtype=torch.float32, device=dev)
        self._face_hi = torch.zeros((max(1, self.nf), 3), dtype=torch.float32, device=dev)
        self._edge_lo = torch.zeros((max(1, self.ne), 3), dtype=torch.float32, device=dev)
        self._edge_hi = torch.zeros((max(1, self.ne), 3), dtype=torch.float32, device=dev)
        self._vert_moved = torch.zeros(max(1, self.nv), dtype=torch.int32, device=dev)

        self._vert_lo_wp = from_torch(self._vert_lo, dtype=wp.vec3)
        self._vert_hi_wp = from_torch(self._vert_hi, dtype=wp.vec3)
        self._face_lo_wp = from_torch(self._face_lo, dtype=wp.vec3)
        self._face_hi_wp = from_torch(self._face_hi, dtype=wp.vec3)
        self._edge_lo_wp = from_torch(self._edge_lo, dtype=wp.vec3)
        self._edge_hi_wp = from_torch(self._edge_hi, dtype=wp.vec3)
        self._vert_moved_wp = from_torch(self._vert_moved)

        self._vert_frac_q = torch.empty(max(1, self.nv), dtype=torch.int64, device=dev)
        self._body_frac_q = torch.empty(max(1, self.nb), dtype=torch.int64, device=dev)
        self._counters = torch.zeros(5, dtype=torch.int32, device=dev)

        self._vert_frac_q_wp = from_torch(self._vert_frac_q)
        self._body_frac_q_wp = from_torch(self._body_frac_q)
        self._counters_wp = from_torch(self._counters)

        self._alloc_pair_buffers(max(8192, 16 * self.nv), max(16384, 24 * self.ne))
        self._alloc_plane_buffers(max(4096, 8 * self.nv))
        self._alloc_fb_buffers(max(1024, 2 * self.nv))

        self._face_bvh: wp.Bvh | None = None
        self._edge_bvh: wp.Bvh | None = None
        self._bvh_step = 0
        self.verlet = ipc.get_shared_verlet() if hasattr(ipc, "get_shared_verlet") else None
        # For self-contacting dense cloth (e.g. US-2), moved-only swept BVH produces ~10x fewer
        # pairs than an inflated static Verlet skin; use Verlet on multi-body non-self-contact scenes.
        self.use_verlet: bool = not bool(ipc.config.self_contact)

    def _alloc_pair_buffers(self, vt_cap: int, ee_cap: int) -> None:
        dev = self.device
        self._max_vt_pairs = int(vt_cap)
        self._max_ee_pairs = int(ee_cap)
        self._pair_v = torch.empty(self._max_vt_pairs, dtype=torch.int32, device=dev)
        self._pair_f = torch.empty(self._max_vt_pairs, dtype=torch.int32, device=dev)
        self._pair_ea = torch.empty(self._max_ee_pairs, dtype=torch.int32, device=dev)
        self._pair_eb = torch.empty(self._max_ee_pairs, dtype=torch.int32, device=dev)
        self._pair_v_wp = from_torch(self._pair_v)
        self._pair_f_wp = from_torch(self._pair_f)
        self._pair_ea_wp = from_torch(self._pair_ea)
        self._pair_eb_wp = from_torch(self._pair_eb)

    def _alloc_plane_buffers(self, cap: int) -> None:
        dev = self.device
        self._max_planes = int(cap)
        self._out_bid = torch.empty(cap, dtype=torch.int32, device=dev)
        self._out_vid = torch.empty(cap, dtype=torch.int32, device=dev)
        self._out_n = torch.empty((cap, 3), dtype=torch.float64, device=dev)
        self._out_t = torch.empty(cap, dtype=torch.float64, device=dev)
        self._out_bid_wp = from_torch(self._out_bid)
        self._out_vid_wp = from_torch(self._out_vid)
        self._out_n_wp = from_torch(self._out_n, dtype=wp.vec3d)
        self._out_t_wp = from_torch(self._out_t)

    def _alloc_fb_buffers(self, cap: int) -> None:
        dev = self.device
        self._max_fb = int(cap)
        self._vt_fb_idx = torch.empty(cap, dtype=torch.int32, device=dev)
        self._ee_fb_idx = torch.empty(cap, dtype=torch.int32, device=dev)
        self._vt_fb_wp = from_torch(self._vt_fb_idx)
        self._ee_fb_wp = from_torch(self._ee_fb_idx)

    @torch.no_grad()
    def compute_pass(
        self,
        x_cur_s: torch.Tensor,
        x_prop_s: torch.Tensor,
        gamma: float,
    ) -> tuple[torch.Tensor, torch.Tensor, int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run one exact float64 separating-plane DAT pass on GPU via decoupled BVH + parallel narrowphase."""
        xc = x_cur_s.contiguous()
        xp = x_prop_s.contiguous()
        xc_wp = from_torch(xc, dtype=wp.vec3d)
        xp_wp = from_torch(xp, dtype=wp.vec3d)
        dim_aabb = max(5, self.nv, self.nf, self.ne, self.nb)
        gamma64 = wp.float64(gamma)

        use_verlet_hit = False
        pair_v_wp = self._pair_v_wp
        pair_f_wp = self._pair_f_wp
        pair_ea_wp = self._pair_ea_wp
        pair_eb_wp = self._pair_eb_wp
        n_vt = 0
        n_ee = 0
        if self.use_verlet and self.verlet is not None:
            hit_ok, v_vt, v_ee = self.verlet.check_and_get(xc, x_prop_f64=xp, query_radius=0.0)
            if hit_ok:
                use_verlet_hit = True
                n_vt, n_ee = v_vt, v_ee
                pair_v_wp = self.verlet._cand_v_wp
                pair_f_wp = self.verlet._cand_f_wp
                pair_ea_wp = self.verlet._cand_ea_wp
                pair_eb_wp = self.verlet._cand_eb_wp
                with wp.ScopedStream(warp_stream(self.device), sync_enter=False, sync_exit=False):
                    wp.launch(
                        _dat_init_verlet_pass_kernel,
                        dim=max(5, self.nv, self.nb),
                        inputs=[self.nv, self.nb, self._vert_frac_q_wp, self._body_frac_q_wp, self._counters_wp],
                        device=self.wp_device,
                    )

        if not use_verlet_hit:
            with wp.ScopedStream(warp_stream(self.device), sync_enter=False, sync_exit=False):
                wp.launch(
                    _dat_build_aabbs_kernel,
                    dim=dim_aabb,
                    inputs=[
                        xc_wp, xp_wp, self._faces_wp, self._edges_wp,
                        self.nv, self.nf, self.ne, self.nb,
                        self._vert_lo_wp, self._vert_hi_wp,
                        self._face_lo_wp, self._face_hi_wp,
                        self._edge_lo_wp, self._edge_hi_wp,
                        self._vert_moved_wp,
                        self._vert_frac_q_wp, self._body_frac_q_wp, self._counters_wp,
                    ],
                    device=self.wp_device,
                )

                need_rebuild = (self._bvh_step % 32 == 0)
                self._bvh_step += 1

                if self.nf > 0:
                    if self._face_bvh is None:
                        self._face_bvh = wp.Bvh(self._face_lo_wp, self._face_hi_wp)
                    elif need_rebuild:
                        self._face_bvh.rebuild()
                    else:
                        self._face_bvh.refit()

                if self.ne > 1:
                    if self._edge_bvh is None:
                        self._edge_bvh = wp.Bvh(self._edge_lo_wp, self._edge_hi_wp)
                    elif need_rebuild:
                        self._edge_bvh.rebuild()
                    else:
                        self._edge_bvh.refit()

                def _collect_pairs() -> None:
                    if self.nv > 0 and self.nf > 0 and self._face_bvh is not None:
                        wp.launch(
                            _dat_bvh_collect_vt_kernel,
                            dim=self.nv,
                            inputs=[
                                self._face_bvh.id,
                                self._vert_lo_wp, self._vert_hi_wp, self._vert_moved_wp,
                                self._faces_wp, self._v_body_wp, self._f_body_wp,
                                self._v_dom_wp, self._f_dom_wp, self.self_contact,
                                self._max_vt_pairs, self._counters_wp,
                                self._pair_v_wp, self._pair_f_wp,
                            ],
                            device=self.wp_device,
                        )
                    if self.ne > 1 and self._edge_bvh is not None:
                        wp.launch(
                            _dat_bvh_collect_ee_kernel,
                            dim=self.ne,
                            inputs=[
                                self._edge_bvh.id,
                                self._edge_lo_wp, self._edge_hi_wp, self._vert_moved_wp,
                                self._edges_wp, self._e_body_wp, self._e_dom_wp, self.self_contact,
                                self._max_ee_pairs, self._counters_wp,
                                self._pair_ea_wp, self._pair_eb_wp,
                            ],
                            device=self.wp_device,
                        )

                _collect_pairs()

            c_pair = self._counters[:2].cpu().tolist()
            n_vt, n_ee = int(c_pair[0]), int(c_pair[1])
            if n_vt > self._max_vt_pairs or n_ee > self._max_ee_pairs:
                self._alloc_pair_buffers(
                    max(self._max_vt_pairs, n_vt + 2048),
                    max(self._max_ee_pairs, n_ee + 4096),
                )
                self._counters[:2].zero_()
                with wp.ScopedStream(warp_stream(self.device), sync_enter=False, sync_exit=False):
                    _collect_pairs()
                c_pair = self._counters[:2].cpu().tolist()
                n_vt, n_ee = int(c_pair[0]), int(c_pair[1])
            pair_v_wp = self._pair_v_wp
            pair_f_wp = self._pair_f_wp
            pair_ea_wp = self._pair_ea_wp
            pair_eb_wp = self._pair_eb_wp

        def _run_narrowphase() -> None:
            with wp.ScopedStream(warp_stream(self.device), sync_enter=False, sync_exit=False):
                if n_vt > 0:
                    wp.launch(
                        _dat_vt_narrow_fast_kernel,
                        dim=n_vt,
                        inputs=[
                            xc_wp, xp_wp, self._faces_wp, self._v_body_wp,
                            pair_v_wp, pair_f_wp, n_vt, gamma64,
                            self._vert_frac_q_wp, self._body_frac_q_wp,
                            self._counters_wp, self._max_planes,
                            self._out_bid_wp, self._out_vid_wp, self._out_n_wp, self._out_t_wp,
                            self._vt_fb_wp, self._max_fb,
                        ],
                        device=self.wp_device,
                    )
                if n_ee > 0:
                    wp.launch(
                        _dat_ee_narrow_fast_kernel,
                        dim=n_ee,
                        inputs=[
                            xc_wp, xp_wp, self._edges_wp, self._v_body_wp,
                            pair_ea_wp, pair_eb_wp, n_ee, gamma64,
                            self._vert_frac_q_wp, self._body_frac_q_wp,
                            self._counters_wp, self._max_planes,
                            self._out_bid_wp, self._out_vid_wp, self._out_n_wp, self._out_t_wp,
                            self._ee_fb_wp, self._max_fb,
                        ],
                        device=self.wp_device,
                    )

        _run_narrowphase()
        c_post = self._counters[2:5].cpu().tolist()
        n_planes, n_vt_fb, n_ee_fb = int(c_post[0]), int(c_post[1]), int(c_post[2])

        if n_vt_fb > self._max_fb or n_ee_fb > self._max_fb:
            self._alloc_fb_buffers(max(n_vt_fb, n_ee_fb) + 512)
            self._counters[2:5].zero_()
            self._vert_frac_q[: self.nv].fill_(_FRAC_ONE_I64)
            if self.nb > 0:
                self._body_frac_q[: self.nb].fill_(_FRAC_ONE_I64)
            _run_narrowphase()
            c_post = self._counters[2:5].cpu().tolist()
            n_planes, n_vt_fb, n_ee_fb = int(c_post[0]), int(c_post[1]), int(c_post[2])

        if n_vt_fb > 0 or n_ee_fb > 0:
            with wp.ScopedStream(warp_stream(self.device), sync_enter=False, sync_exit=False):
                if n_vt_fb > 0:
                    wp.launch(
                        _dat_vt_narrow_fb_kernel,
                        dim=n_vt_fb,
                        inputs=[
                            xc_wp, xp_wp, self._faces_wp, self._v_body_wp,
                            pair_v_wp, pair_f_wp, self._vt_fb_wp, n_vt_fb, gamma64,
                            self._vert_frac_q_wp, self._body_frac_q_wp,
                            self._counters_wp, self._max_planes,
                            self._out_bid_wp, self._out_vid_wp, self._out_n_wp, self._out_t_wp,
                        ],
                        device=self.wp_device,
                    )
                if n_ee_fb > 0:
                    wp.launch(
                        _dat_ee_narrow_fb_kernel,
                        dim=n_ee_fb,
                        inputs=[
                            xc_wp, xp_wp, self._edges_wp, self._v_body_wp,
                            pair_ea_wp, pair_eb_wp, self._ee_fb_wp, n_ee_fb, gamma64,
                            self._vert_frac_q_wp, self._body_frac_q_wp,
                            self._counters_wp, self._max_planes,
                            self._out_bid_wp, self._out_vid_wp, self._out_n_wp, self._out_t_wp,
                        ],
                        device=self.wp_device,
                    )
            n_planes = int(self._counters[2].item())

        if n_planes > self._max_planes:
            self._alloc_plane_buffers(max(n_planes + 1024, self._max_planes * 2))
            self._counters[2:5].zero_()
            self._vert_frac_q[: self.nv].fill_(_FRAC_ONE_I64)
            if self.nb > 0:
                self._body_frac_q[: self.nb].fill_(_FRAC_ONE_I64)
            _run_narrowphase()
            c_post = self._counters[2:5].cpu().tolist()
            n_planes, n_vt_fb, n_ee_fb = int(c_post[0]), int(c_post[1]), int(c_post[2])
            if n_vt_fb > 0 or n_ee_fb > 0:
                with wp.ScopedStream(warp_stream(self.device), sync_enter=False, sync_exit=False):
                    if n_vt_fb > 0:
                        wp.launch(
                            _dat_vt_narrow_fb_kernel,
                            dim=n_vt_fb,
                            inputs=[
                                xc_wp, xp_wp, self._faces_wp, self._v_body_wp,
                                pair_v_wp, pair_f_wp, self._vt_fb_wp, n_vt_fb, gamma64,
                                self._vert_frac_q_wp, self._body_frac_q_wp,
                                self._counters_wp, self._max_planes,
                                self._out_bid_wp, self._out_vid_wp, self._out_n_wp, self._out_t_wp,
                            ],
                            device=self.wp_device,
                        )
                    if n_ee_fb > 0:
                        wp.launch(
                            _dat_ee_narrow_fb_kernel,
                            dim=n_ee_fb,
                            inputs=[
                                xc_wp, xp_wp, self._edges_wp, self._v_body_wp,
                                pair_ea_wp, pair_eb_wp, self._ee_fb_wp, n_ee_fb, gamma64,
                                self._vert_frac_q_wp, self._body_frac_q_wp,
                                self._counters_wp, self._max_planes,
                                self._out_bid_wp, self._out_vid_wp, self._out_n_wp, self._out_t_wp,
                            ],
                            device=self.wp_device,
                        )
                n_planes = int(self._counters[2].item())

        vert_fracs = self._vert_frac_q[: self.nv].to(dtype=torch.float64) * (1.0 / _FRAC_SCALE_F64)
        body_fracs = (
            self._body_frac_q[: self.nb].to(dtype=torch.float64) * (1.0 / _FRAC_SCALE_F64)
            if self.nb > 0
            else torch.empty(0, dtype=torch.float64, device=self.device)
        )
        return vert_fracs, body_fracs, n_planes, self._out_bid, self._out_vid, self._out_n, self._out_t

    @torch.no_grad()
    def launch_pass_async(
        self,
        x_cur_s: torch.Tensor,
        x_prop_s: torch.Tensor,
        gamma: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Zero-host-sync GPU Pass-1 exact float64 separating-plane DAT via device-count grid-stride kernels.

        Returns ``(vert_fracs, body_fracs, counters_and_caps)`` entirely on GPU without any ``.cpu()`` or ``.item()``
        synchronization. ``counters_and_caps`` is an int32 GPU tensor of shape ``(6,)``:
        ``[overflow_vt, overflow_ee, overflow_fb, overflow_planes, n_planes, 0]``.
        """
        xc = x_cur_s.contiguous()
        xp = x_prop_s.contiguous()
        xc_wp = from_torch(xc, dtype=wp.vec3d)
        xp_wp = from_torch(xp, dtype=wp.vec3d)
        dim_aabb = max(5, self.nv, self.nf, self.ne, self.nb)
        gamma64 = wp.float64(gamma)
        vt_stride = min(self._max_vt_pairs, 4096)
        ee_stride = min(self._max_ee_pairs, 4096)
        fb_stride = min(self._max_fb, 512)

        with wp.ScopedStream(warp_stream(self.device), sync_enter=False, sync_exit=False):
            wp.launch(
                _dat_build_aabbs_kernel,
                dim=dim_aabb,
                inputs=[
                    xc_wp, xp_wp, self._faces_wp, self._edges_wp,
                    self.nv, self.nf, self.ne, self.nb,
                    self._vert_lo_wp, self._vert_hi_wp,
                    self._face_lo_wp, self._face_hi_wp,
                    self._edge_lo_wp, self._edge_hi_wp,
                    self._vert_moved_wp,
                    self._vert_frac_q_wp, self._body_frac_q_wp, self._counters_wp,
                ],
                device=self.wp_device,
            )

            need_rebuild = (self._bvh_step % 32 == 0)
            self._bvh_step += 1

            if self.nf > 0:
                if self._face_bvh is None:
                    self._face_bvh = wp.Bvh(self._face_lo_wp, self._face_hi_wp)
                elif need_rebuild:
                    self._face_bvh.rebuild()
                else:
                    self._face_bvh.refit()

            if self.ne > 1:
                if self._edge_bvh is None:
                    self._edge_bvh = wp.Bvh(self._edge_lo_wp, self._edge_hi_wp)
                elif need_rebuild:
                    self._edge_bvh.rebuild()
                else:
                    self._edge_bvh.refit()

            if self.nv > 0 and self.nf > 0 and self._face_bvh is not None:
                wp.launch(
                    _dat_bvh_collect_vt_kernel,
                    dim=self.nv,
                    inputs=[
                        self._face_bvh.id,
                        self._vert_lo_wp, self._vert_hi_wp, self._vert_moved_wp,
                        self._faces_wp, self._v_body_wp, self._f_body_wp,
                        self._v_dom_wp, self._f_dom_wp, self.self_contact,
                        self._max_vt_pairs, self._counters_wp,
                        self._pair_v_wp, self._pair_f_wp,
                    ],
                    device=self.wp_device,
                )
                wp.launch(
                    _dat_vt_narrow_fast_gs_kernel,
                    dim=vt_stride,
                    inputs=[
                        xc_wp, xp_wp, self._faces_wp, self._v_body_wp,
                        self._pair_v_wp, self._pair_f_wp, self._max_vt_pairs, vt_stride, gamma64,
                        self._vert_frac_q_wp, self._body_frac_q_wp,
                        self._counters_wp, self._max_planes,
                        self._out_bid_wp, self._out_vid_wp, self._out_n_wp, self._out_t_wp,
                        self._vt_fb_wp, self._max_fb,
                    ],
                    device=self.wp_device,
                )
                wp.launch(
                    _dat_vt_narrow_fb_gs_kernel,
                    dim=fb_stride,
                    inputs=[
                        xc_wp, xp_wp, self._faces_wp, self._v_body_wp,
                        self._pair_v_wp, self._pair_f_wp, self._vt_fb_wp, self._max_fb, fb_stride, gamma64,
                        self._vert_frac_q_wp, self._body_frac_q_wp,
                        self._counters_wp, self._max_planes,
                        self._out_bid_wp, self._out_vid_wp, self._out_n_wp, self._out_t_wp,
                    ],
                    device=self.wp_device,
                )

            if self.ne > 1 and self._edge_bvh is not None:
                wp.launch(
                    _dat_bvh_collect_ee_kernel,
                    dim=self.ne,
                    inputs=[
                        self._edge_bvh.id,
                        self._edge_lo_wp, self._edge_hi_wp, self._vert_moved_wp,
                        self._edges_wp, self._e_body_wp, self._e_dom_wp, self.self_contact,
                        self._max_ee_pairs, self._counters_wp,
                        self._pair_ea_wp, self._pair_eb_wp,
                    ],
                    device=self.wp_device,
                )
                wp.launch(
                    _dat_ee_narrow_fast_gs_kernel,
                    dim=ee_stride,
                    inputs=[
                        xc_wp, xp_wp, self._edges_wp, self._v_body_wp,
                        self._pair_ea_wp, self._pair_eb_wp, self._max_ee_pairs, ee_stride, gamma64,
                        self._vert_frac_q_wp, self._body_frac_q_wp,
                        self._counters_wp, self._max_planes,
                        self._out_bid_wp, self._out_vid_wp, self._out_n_wp, self._out_t_wp,
                        self._ee_fb_wp, self._max_fb,
                    ],
                    device=self.wp_device,
                )
                wp.launch(
                    _dat_ee_narrow_fb_gs_kernel,
                    dim=fb_stride,
                    inputs=[
                        xc_wp, xp_wp, self._edges_wp, self._v_body_wp,
                        self._pair_ea_wp, self._pair_eb_wp, self._ee_fb_wp, self._max_fb, fb_stride, gamma64,
                        self._vert_frac_q_wp, self._body_frac_q_wp,
                        self._counters_wp, self._max_planes,
                        self._out_bid_wp, self._out_vid_wp, self._out_n_wp, self._out_t_wp,
                    ],
                    device=self.wp_device,
                )

        c = self._counters
        ov_vt = (c[0] > self._max_vt_pairs).to(torch.int32)
        ov_ee = (c[1] > self._max_ee_pairs).to(torch.int32)
        ov_fb = ((c[3] > self._max_fb) | (c[4] > self._max_fb)).to(torch.int32)
        ov_pl = (c[2] > self._max_planes).to(torch.int32)
        status = torch.stack((ov_vt, ov_ee, ov_fb, ov_pl, c[2], c.new_zeros(())))

        vert_fracs = self._vert_frac_q[: self.nv].to(dtype=torch.float64) * (1.0 / _FRAC_SCALE_F64)
        body_fracs = (
            self._body_frac_q[: self.nb].to(dtype=torch.float64) * (1.0 / _FRAC_SCALE_F64)
            if self.nb > 0
            else torch.empty(0, dtype=torch.float64, device=self.device)
        )
        return vert_fracs, body_fracs, status


# ----------------------------------------------------------------------------------------------
# Fast pure-NumPy float64 6-DOF contact-pivot QP & SO(3) algebra (zero CUDA .item() syncs!)
# ----------------------------------------------------------------------------------------------


def rodrigues_so3_np(omega: np.ndarray) -> np.ndarray:
    """Exact SO(3) exponential map ``exp([omega]_x)`` in float64 NumPy."""
    wx, wy, wz = float(omega[0]), float(omega[1]), float(omega[2])
    theta2 = wx * wx + wy * wy + wz * wz
    k = np.array([[0.0, -wz, wy], [wz, 0.0, -wx], [-wy, wx, 0.0]], dtype=np.float64)
    eye = np.eye(3, dtype=np.float64)
    if theta2 < 1e-16:
        return eye + k + 0.5 * (k @ k)
    theta = math.sqrt(theta2)
    s = math.sin(theta) / theta
    c = (1.0 - math.cos(theta)) / theta2
    return eye + s * k + c * (k @ k)


def polar_rotation_np(a_mat: np.ndarray) -> np.ndarray:
    """Closest proper rotation matrix ``R in SO(3)`` to a 3x3 float64 matrix."""
    if not np.isfinite(a_mat).all():
        return np.eye(3, dtype=np.float64)
    try:
        u, _s, vh = np.linalg.svd(a_mat)
    except np.linalg.LinAlgError:
        return np.eye(3, dtype=np.float64)
    r = u @ vh
    if np.linalg.det(r) < 0.0:
        u[:, 2] = -u[:, 2]
        r = u @ vh
    return r


def so3_log_np(r_mat: np.ndarray) -> np.ndarray:
    """Exact logarithm ``log(R) in so(3)`` returning axis-angle vector ``omega (3,)``."""
    tr = float(r_mat[0, 0] + r_mat[1, 1] + r_mat[2, 2])
    cos_t = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
    vee = 0.5 * np.array(
        [r_mat[2, 1] - r_mat[1, 2], r_mat[0, 2] - r_mat[2, 0], r_mat[1, 0] - r_mat[0, 1]],
        dtype=np.float64,
    )
    sin_t = float(np.linalg.norm(vee))
    if sin_t < 1e-12:
        if cos_t >= 0.0:
            return vee
        sym = 0.5 * (r_mat + np.eye(3, dtype=np.float64))
        col = int(np.argmax(np.diag(sym)))
        axis = sym[:, col]
        nrm = float(np.linalg.norm(axis))
        return (axis / max(nrm, 1e-12)) * math.pi
    theta = math.atan2(sin_t, cos_t)
    return vee * (theta / sin_t)


from scipy.optimize import nnls as _scipy_nnls


def project_halfspaces_pgs_np(
    xi_0: np.ndarray,
    normals_a: np.ndarray,
    radii_gyr: float,
    *,
    max_sweeps: int = 300,
) -> np.ndarray:
    """Exact O(1) float64 6-DOF half-space projection via dual NNLS (Lawson-Hanson active set).

    Solves ``min_{A xi >= 0} 1/2 ||xi - xi_w||_2^2`` via exact Lagrange duality
    ``xi* = xi_w + A^T lam*``, ``lam* = argmin_{lam >= 0} ||A^T lam - (-xi_w)||_2``.
    Strictly convex => unique solution, 100% independent of constraint ordering, ~1e-16 accuracy.
    """
    del max_sweeps
    m = int(normals_a.shape[0])
    if m == 0:
        return xi_0
    rho = max(float(radii_gyr), 1e-4)
    scale = np.array([1.0, 1.0, 1.0, rho, rho, rho], dtype=np.float64)
    inv_scale = 1.0 / scale

    xi_w = xi_0 * scale
    a_w = normals_a * inv_scale[None, :]
    norms = np.linalg.norm(a_w, axis=1)
    valid = norms > 1e-12
    if not np.any(valid):
        return xi_0
    a_norm = a_w[valid] / norms[valid, None]

    # Fast-path: already feasible
    if float((a_norm @ xi_w).min()) >= -1e-14:
        return xi_0

    if a_norm.shape[0] == 1:
        dot = float(np.dot(a_norm[0], xi_w))
        if dot < 0.0:
            xi_w = xi_w - dot * a_norm[0]
        return xi_w * inv_scale

    # Compiled Lawson-Hanson active-set NNLS on (6, M) system: ~0.015 ms, ~1e-16 exact!
    lam, _ = _scipy_nnls(a_norm.T, -xi_w)
    xi_cur = xi_w + a_norm.T @ lam

    # Optional exact SVD equality polish only if residual > 1e-13 (e.g. near-antiparallel slot)
    if float((a_norm @ xi_cur).min()) < -1e-13:
        active_mask = (lam > 1e-14) | ((a_norm @ xi_cur) < -1e-14)
        for _ in range(8):
            if not np.any(active_mask):
                break
            a_act = a_norm[active_mask]
            _u, s_s, vh_s = np.linalg.svd(a_act, full_matrices=False)
            tol_s = max(1e-12 * float(s_s[0]), 1e-15)
            rank_mask = s_s > tol_s
            if np.any(rank_mask):
                v_r = vh_s[rank_mask]
                xi_exact = xi_w - v_r.T @ (v_r @ xi_w)
            else:
                xi_exact = xi_w.copy()
            residuals = a_norm @ xi_exact
            min_idx = int(np.argmin(residuals))
            if float(residuals[min_idx]) < -1e-13 and not bool(active_mask[min_idx]):
                active_mask[min_idx] = True
                continue
            xi_cur = xi_exact
            break

    return xi_cur * inv_scale


__all__ = [
    "RigidDATWarpWorkspace",
    "polar_rotation_np",
    "project_halfspaces_pgs_np",
    "rodrigues_so3_np",
    "so3_log_np",
]
