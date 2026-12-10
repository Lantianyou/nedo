# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Adapted and modified from Newton (https://github.com/newton-physics/newton).

import warp as wp

from .body import triangle_closest_point

wp.set_module_options({"enable_backward": False})

_SMALL_LEN_EPS = wp.constant(1.0e-9)
SEPARATION_EPS = wp.constant(1.0e-6)
_FP32_EPS = wp.constant(1.1920929e-7)
ULP_FACTOR = wp.constant(4.0)


@wp.func
def separation_eps(scale: float):
    return wp.max(SEPARATION_EPS, ULP_FACTOR * _FP32_EPS * scale)


@wp.func
def _certify_separator(raw_n: wp.vec3, pos_verts: wp.mat33, pos_n: int, neg_verts: wp.mat33, neg_n: int):
    length = wp.length(raw_n)
    if length <= _SMALL_LEN_EPS:
        return False, wp.vec3(0.0), neg_verts[0], float(0.0)
    n = raw_n / length

    origin = neg_verts[0]
    pos_min = wp.dot(n, pos_verts[0] - origin)
    for i in range(1, pos_n):
        proj = wp.dot(n, pos_verts[i] - origin)
        if proj < pos_min:
            pos_min = proj

    neg_support = neg_verts[0]
    neg_max = float(0.0)
    for i in range(1, neg_n):
        v = neg_verts[i]
        proj = wp.dot(n, v - origin)
        if proj > neg_max:
            neg_max = proj
            neg_support = v

    gap = pos_min - neg_max
    return gap > 0.0, n, neg_support, gap


@wp.func
def _certify_unoriented(axis: wp.vec3, pos_verts: wp.mat33, pos_n: int, neg_verts: wp.mat33, neg_n: int):
    valid, n, support, gap = _certify_separator(axis, pos_verts, pos_n, neg_verts, neg_n)
    if valid:
        return valid, n, support, gap
    return _certify_separator(-axis, pos_verts, pos_n, neg_verts, neg_n)


@wp.func
def _feature_cross(u: wp.vec3, v: wp.vec3):
    u2 = wp.length_sq(u)
    v2 = wp.length_sq(v)
    if u2 <= _SMALL_LEN_EPS * _SMALL_LEN_EPS or v2 <= _SMALL_LEN_EPS * _SMALL_LEN_EPS:
        return wp.vec3(0.0)
    c = wp.cross(u, v)
    c2 = wp.length_sq(c)
    if c2 <= 1.0e-8 * u2 * v2:
        return wp.vec3(0.0)
    return c / wp.sqrt(c2)


@wp.func
def _closest_on_segment(p: wp.vec3, a: wp.vec3, b: wp.vec3):
    d = b - a
    d2 = wp.length_sq(d)
    if d2 <= _SMALL_LEN_EPS * _SMALL_LEN_EPS:
        return a
    if wp.length_sq(p - a) <= wp.length_sq(p - b):
        t = wp.clamp(wp.dot(p - a, d) / d2, 0.0, 1.0)
        return a + t * d
    t = wp.clamp(wp.dot(p - b, -d) / d2, 0.0, 1.0)
    return b - t * d


@wp.func
def vt_separator(v: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3, eps: float):
    pv = wp.mat33(0.0)
    pv[0] = v
    tri = wp.mat33(0.0)
    tri[0] = a
    tri[1] = b
    tri[2] = c

    closest, _ = triangle_closest_point(a, b, c, v)
    axis0 = v - closest
    valid, best_n, best_support, best_gap = _certify_unoriented(axis0, pv, 1, tri, 3)
    if valid and best_gap >= 2.0 * eps:
        return best_n, best_support, best_gap
    if not valid:
        best_n, best_support, best_gap = wp.vec3(0.0), a, float(0.0)

    face_n = _feature_cross(b - a, c - a)
    for i in range(4):
        axis = face_n
        if i == 1:
            axis = wp.cross(face_n, b - a)
        elif i == 2:
            axis = wp.cross(face_n, c - a)
        elif i == 3:
            axis = wp.cross(face_n, c - b)
        valid, n, support, gap = _certify_unoriented(axis, pv, 1, tri, 3)
        if valid and gap > best_gap:
            best_n, best_support, best_gap = n, support, gap
    return best_n, best_support, best_gap


@wp.func
def ee_separator(a0: wp.vec3, a1: wp.vec3, b0: wp.vec3, b1: wp.vec3, eps: float = SEPARATION_EPS):
    ea = wp.mat33(0.0)
    ea[0] = a0
    ea[1] = a1
    eb = wp.mat33(0.0)
    eb[0] = b0
    eb[1] = b1

    da, db = a1 - a0, b1 - b0
    st = wp.closest_point_edge_edge(a0, a1, b0, b1, _SMALL_LEN_EPS * _SMALL_LEN_EPS)
    axis0 = a0 + st[0] * da - b0 - st[1] * db

    best_valid, best_n, best_support, best_gap = _certify_unoriented(axis0, ea, 2, eb, 2)
    if best_valid and best_gap >= 2.0 * eps:
        return best_n, best_support, best_gap
    if not best_valid:
        best_gap = float(0.0)

    da2, db2 = wp.length_sq(da), wp.length_sq(db)
    cross_axis = _feature_cross(db, da)

    for i in range(1, 8):
        axis = cross_axis
        if i == 2:
            axis = a0 - _closest_on_segment(a0, b0, b1)
        elif i == 3:
            axis = a1 - _closest_on_segment(a1, b0, b1)
        elif i == 4:
            axis = _closest_on_segment(b0, a0, a1) - b0
        elif i == 5:
            axis = _closest_on_segment(b1, a0, a1) - b1
        elif i == 6:
            axis = wp.vec3(0.0)
            if da2 > _SMALL_LEN_EPS * _SMALL_LEN_EPS:
                axis = axis0 - wp.dot(axis0, da) / da2 * da
        elif i == 7:
            axis = wp.vec3(0.0)
            if db2 > _SMALL_LEN_EPS * _SMALL_LEN_EPS:
                axis = axis0 - wp.dot(axis0, db) / db2 * db

        valid, n, support, gap = _certify_unoriented(axis, ea, 2, eb, 2)
        if valid and gap > best_gap:
            best_n, best_support, best_gap = n, support, gap

    return best_n, best_support, best_gap


@wp.func
def division_plane(n: wp.vec3, neg_support: wp.vec3, gap: float,
                   pos_approach: float, neg_approach: float, eps: float = SEPARATION_EPS):
    ratio = float(0.5)
    if gap >= 2.0 * eps:
        total = pos_approach + neg_approach
        if total > 0.0:
            ratio = neg_approach / total
        lo = wp.max(0.05, eps / gap)
        ratio = wp.clamp(ratio, lo, 1.0 - lo)
    return neg_support + (ratio * gap) * n, ratio


@wp.func
def plane_truncation_t(v: wp.vec3, dv: wp.vec3, n: wp.vec3, d: wp.vec3,
                       gamma: float, min_dist: float = 0.0):
    s0 = wp.dot(n, v - d) - min_dist
    s1 = s0 + wp.dot(n, dv)
    if s0 < 0.0:
        if s1 >= s0:
            return 1.0
        return 0.0
    if s1 >= 0.0:
        return 1.0
    return wp.clamp(s0 / (s0 - s1) * gamma, 0.0, 1.0)


@wp.func
def _pair_eps(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3):
    first = wp.max(wp.max(wp.abs(a)), wp.max(wp.abs(b)))
    second = wp.max(wp.max(wp.abs(c)), wp.max(wp.abs(d)))
    return separation_eps(wp.max(1.0, wp.max(first, second)))


@wp.func
def vt_division_plane(v: wp.vec3, dv: wp.vec3, t0: wp.vec3, dt0: wp.vec3,
                      t1: wp.vec3, dt1: wp.vec3, t2: wp.vec3, dt2: wp.vec3):
    eps = _pair_eps(v, t0, t1, t2)
    n, support, gap = vt_separator(v, t0, t1, t2, eps)
    if gap <= 0.0:
        return False, wp.vec3(0.0), v, eps
    v_approach = wp.max(-wp.dot(n, dv), 0.0)
    t_approach = wp.max(wp.vec4(wp.dot(n, dt0), wp.dot(n, dt1), wp.dot(n, dt2), 0.0))
    plane, _ = division_plane(n, support, gap, v_approach, t_approach, eps)
    return True, n, plane, eps


@wp.func
def ee_division_plane(a0: wp.vec3, da0: wp.vec3, a1: wp.vec3, da1: wp.vec3,
                      b0: wp.vec3, db0: wp.vec3, b1: wp.vec3, db1: wp.vec3):
    eps = _pair_eps(a0, a1, b0, b1)
    n, support, gap = ee_separator(a0, a1, b0, b1, eps)
    if gap <= 0.0:
        return False, wp.vec3(0.0), a0, eps
    a_approach = wp.max(wp.vec3(-wp.dot(n, da0), -wp.dot(n, da1), 0.0))
    b_approach = wp.max(wp.vec3(wp.dot(n, db0), wp.dot(n, db1), 0.0))
    plane, _ = division_plane(n, support, gap, a_approach, b_approach, eps)
    return True, n, plane, eps
