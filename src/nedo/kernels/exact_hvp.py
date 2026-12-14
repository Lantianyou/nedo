"""Batched analytical FP64 Warp Exact Hessian-Vector Product (HVP) kernels.

Computes exact second-order directional derivatives ``H(x; x_lag) @ V`` for ``B`` batched
directions in a single Warp kernel launch per active physics term, reusing primal FP64
kinematics in registers.

Explicit term coverage (100% exact FP64 parity <= 1e-12 vs PyTorch autograd):
  - Vertex inertia ``(m / dt^2) * v``
  - Cloth triangle stretching (incl. geometric stiffness & C^1 ``det < 1e-20`` branch)
  - Cloth dihedral hinge bending (Gauss-Newton + exact geometric stiffness)
  - Body contact planes (IPC C^2 log-barrier + quadratic continuation, and cubic) + lagged friction
  - Cloth self-contact VT & EE (exact closest-point barycentric/segment regimes) + lagged friction
  - Volumetric Tetrahedron Stable Neo-Hookean elasticity
  - Cross-domain vertex springs (zero and nonzero rest length)

Explicitly uncovered (callers MUST return ``None`` and fall back to surrogate operators):
  - Articulated ABD rigid-body barrier/inertia/joints
  - HOI Prismatic/Wrist servos & OBB/table/wall IPC contact
  - Codim-2 discrete Rod stretch/bend & Rod EE IPC
  - Unified SurfaceIPC & Tet ground contact
  - Cloth StitchEnergy & JointBody cross-contact
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import warp as wp

from ..energy.contact import CONTACT_MODEL_IDS
from ..energy.physical import _stretching_coefficients

wp.set_module_options({"enable_backward": False})


# ==============================================================================
# Warp FP64 Helper Functions
# (AGENTS.md Warp rule: initialize ALL mutable scalars with wp.float64(0.0)/int(0))
# ==============================================================================


@wp.func
def _ipc_load_and_kn_f64(
    dist: wp.float64,
    radius: wp.float64,
    stiffness: wp.float64,
    barrier_eps: wp.float64,
    use_ipc: int,
):
    """Return (load = -dV/dd, k_n = d^2V/dd^2) in FP64."""
    if dist >= radius or stiffness <= wp.float64(0.0) or radius <= wp.float64(0.0):
        return wp.float64(0.0), wp.float64(0.0)
    if use_ipc != 0:
        d_min = barrier_eps * radius
        coeff = stiffness / wp.float64(3.0)
        if dist >= d_min:
            pen = radius - dist
            neg_log = -wp.log(dist / radius)
            load = coeff * (wp.float64(2.0) * pen * neg_log + (pen * pen) / dist)
            kn = coeff * (
                wp.float64(2.0) * neg_log
                + wp.float64(4.0) * pen / dist
                + (pen * pen) / (dist * dist)
            )
            return load, kn
        pen_m = radius - d_min
        neg_log_m = -wp.log(barrier_eps)
        l0 = coeff * (wp.float64(2.0) * pen_m * neg_log_m + (pen_m * pen_m) / d_min)
        k0 = coeff * (
            wp.float64(2.0) * neg_log_m
            + wp.float64(4.0) * pen_m / d_min
            + (pen_m * pen_m) / (d_min * d_min)
        )
        delta = d_min - dist
        return l0 + k0 * delta, k0
    pen = radius - dist
    load = stiffness * (pen / radius) * pen
    kn = wp.float64(2.0) * stiffness * pen / radius
    return load, kn


@wp.func
def _friction_hvp_f64(
    rel: wp.vec3d,
    nrm: wp.vec3d,
    fload: wp.float64,
    eps_f: wp.float64,
    dv: wp.vec3d,
) -> wp.vec3d:
    """Exact FP64 directional second derivative H_fric(rel) @ dv matching `_friction_work_f64`."""
    if fload <= wp.float64(0.0) or eps_f <= wp.float64(0.0):
        return wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
    # Note: `_friction_work_f64` uses `nrm` directly without re-normalizing
    tan = rel - wp.dot(rel, nrm) * nrm
    d2 = wp.dot(tan, tan)
    vt = dv - wp.dot(dv, nrm) * nrm
    if d2 <= wp.float64(1.0e-24):
        res = (wp.float64(2.0) * fload / eps_f) * vt
        return res - wp.dot(res, nrm) * nrm
    dist = wp.sqrt(d2)
    if dist < eps_f:
        s_ort = (fload / eps_f) * (wp.float64(2.0) - dist / eps_f)
        # s_rad - s_ort = -fload * dist / (eps_f^2); dividing by d2 gives -fload / (eps_f^2 * dist)
        c_tan = -(fload / (eps_f * eps_f * dist)) * wp.dot(tan, vt)
        res = s_ort * vt + c_tan * tan
        return res - wp.dot(res, nrm) * nrm
    # Slip regime: W(d) = fload * (d - eps/3) => H = P^T * (fload / d) * (I - e1 e1^T) * P
    s_ort = fload / dist
    e1_dot_vt = wp.dot(tan, vt) / d2
    res = s_ort * (vt - e1_dot_vt * tan)
    return res - wp.dot(res, nrm) * nrm


@wp.func
def _tri_closest_regime_f64(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, p: wp.vec3d):
    """Exact mirror of `_triangle_closest_bary_f64`.

    Returns (regime, u, v, w, edge_idx, t_edge) where:
      regime == 0: face interior (u, v, w)
      regime == 1: edge interior on edge edge_idx (0: a-b, 1: b-c, 2: c-a) with param t_edge in (0, 1)
      regime == 2: vertex corner (edge_idx in {0, 1, 2} indicates vertex a/b/c)
    """
    ab = b - a
    ac = c - a
    ntri = wp.cross(ab, ac)
    area2 = wp.dot(ntri, ntri)
    safe_area = wp.max(area2, wp.float64(1.0e-24))
    vv = wp.dot(wp.cross(p - a, ac), ntri) / safe_area
    ww = wp.dot(wp.cross(ab, p - a), ntri) / safe_area
    uu = wp.float64(1.0) - vv - ww
    if (
        area2 > wp.float64(0.0)
        and uu >= wp.float64(0.0)
        and vv >= wp.float64(0.0)
        and ww >= wp.float64(0.0)
    ):
        return int(0), uu, vv, ww, int(0), wp.float64(0.0)

    # Check 3 edges (starting with vertex 0 as initial best, matching _triangle_closest_bary_f64)
    best_d2 = wp.dot(p - a, p - a)
    best_u = wp.float64(1.0)
    best_v = wp.float64(0.0)
    best_w = wp.float64(0.0)
    best_reg = int(2)
    best_idx = int(0)
    best_t = wp.float64(0.0)

    # Edge 0: a -> b
    e0 = b - a
    l2_0 = wp.dot(e0, e0)
    t0 = wp.float64(0.0)
    if l2_0 > wp.float64(0.0):
        t0 = wp.clamp(wp.dot(p - a, e0) / wp.max(l2_0, wp.float64(1.0e-24)), wp.float64(0.0), wp.float64(1.0))
    pt0 = a + t0 * e0
    d2_0 = wp.dot(p - pt0, p - pt0)
    if d2_0 < best_d2:
        best_d2 = d2_0
        best_u = wp.float64(1.0) - t0
        best_v = t0
        best_w = wp.float64(0.0)
        best_t = t0
        if t0 > wp.float64(0.0) and t0 < wp.float64(1.0):
            best_reg = int(1)
            best_idx = int(0)
        elif t0 <= wp.float64(0.0):
            best_reg = int(2)
            best_idx = int(0)
        else:
            best_reg = int(2)
            best_idx = int(1)

    # Edge 1: b -> c
    e1 = c - b
    l2_1 = wp.dot(e1, e1)
    t1 = wp.float64(0.0)
    if l2_1 > wp.float64(0.0):
        t1 = wp.clamp(wp.dot(p - b, e1) / wp.max(l2_1, wp.float64(1.0e-24)), wp.float64(0.0), wp.float64(1.0))
    pt1 = b + t1 * e1
    d2_1 = wp.dot(p - pt1, p - pt1)
    if d2_1 < best_d2:
        best_d2 = d2_1
        best_u = wp.float64(0.0)
        best_v = wp.float64(1.0) - t1
        best_w = t1
        best_t = t1
        if t1 > wp.float64(0.0) and t1 < wp.float64(1.0):
            best_reg = int(1)
            best_idx = int(1)
        elif t1 <= wp.float64(0.0):
            best_reg = int(2)
            best_idx = int(1)
        else:
            best_reg = int(2)
            best_idx = int(2)

    # Edge 2: c -> a
    e2 = a - c
    l2_2 = wp.dot(e2, e2)
    t2 = wp.float64(0.0)
    if l2_2 > wp.float64(0.0):
        t2 = wp.clamp(wp.dot(p - c, e2) / wp.max(l2_2, wp.float64(1.0e-24)), wp.float64(0.0), wp.float64(1.0))
    pt2 = c + t2 * e2
    d2_2 = wp.dot(p - pt2, p - pt2)
    if d2_2 < best_d2:
        best_d2 = d2_2
        best_u = t2
        best_v = wp.float64(0.0)
        best_w = wp.float64(1.0) - t2
        best_t = t2
        if t2 > wp.float64(0.0) and t2 < wp.float64(1.0):
            best_reg = int(1)
            best_idx = int(2)
        elif t2 <= wp.float64(0.0):
            best_reg = int(2)
            best_idx = int(2)
        else:
            best_reg = int(2)
            best_idx = int(0)

    return best_reg, best_u, best_v, best_w, best_idx, best_t


@wp.func
def _seg_closest_regime_f64(a0: wp.vec3d, a1: wp.vec3d, b0: wp.vec3d, b1: wp.vec3d):
    """Exact mirror of `_segment_closest_params_f64`.

    Returns (regime, s, t) where:
      regime == 0: corner (both s, t in {0, 1} clamped -> ds = 0, dt = 0)
      regime == 1: s fixed in {0, 1}, t interior in (0, 1) (t = (e + s*b) / c)
      regime == 2: t fixed in {0, 1}, s interior in (0, 1) (s = (t*b - d) / a)
      regime == 3: interior skew-line (s, t) in (0, 1)^2
    """
    u = a1 - a0
    v = b1 - b0
    w = a0 - b0
    a = wp.dot(u, u)
    b = wp.dot(u, v)
    c = wp.dot(v, v)
    d = wp.dot(u, w)
    e = wp.dot(v, w)
    D = a * c - b * b

    safe_a = wp.max(a, wp.float64(1.0e-24))
    safe_c = wp.max(c, wp.float64(1.0e-24))

    # Face 1: s = 0, t = clamp(e / c, 0, 1)
    t1 = wp.float64(0.0)
    if c > wp.float64(0.0):
        t1 = wp.clamp(e / safe_c, wp.float64(0.0), wp.float64(1.0))
    s_best = wp.float64(0.0)
    t_best = t1
    diff1 = w - t1 * v
    d2_best = wp.dot(diff1, diff1)
    reg = int(1) if (c > wp.float64(0.0) and t1 > wp.float64(0.0) and t1 < wp.float64(1.0)) else int(0)

    # Face 2: s = 1, t = clamp((e + b) / c, 0, 1)
    t2 = wp.float64(0.0)
    if c > wp.float64(0.0):
        t2 = wp.clamp((e + b) / safe_c, wp.float64(0.0), wp.float64(1.0))
    diff2 = w + u - t2 * v
    d2_2 = wp.dot(diff2, diff2)
    if d2_2 < d2_best:
        d2_best = d2_2
        s_best = wp.float64(1.0)
        t_best = t2
        reg = int(1) if (c > wp.float64(0.0) and t2 > wp.float64(0.0) and t2 < wp.float64(1.0)) else int(0)

    # Face 3: t = 0, s = clamp(-d / a, 0, 1)
    s3 = wp.float64(0.0)
    if a > wp.float64(0.0):
        s3 = wp.clamp(-d / safe_a, wp.float64(0.0), wp.float64(1.0))
    diff3 = w + s3 * u
    d2_3 = wp.dot(diff3, diff3)
    if d2_3 < d2_best:
        d2_best = d2_3
        s_best = s3
        t_best = wp.float64(0.0)
        reg = int(2) if (a > wp.float64(0.0) and s3 > wp.float64(0.0) and s3 < wp.float64(1.0)) else int(0)

    # Face 4: t = 1, s = clamp((b - d) / a, 0, 1)
    s4 = wp.float64(0.0)
    if a > wp.float64(0.0):
        s4 = wp.clamp((b - d) / safe_a, wp.float64(0.0), wp.float64(1.0))
    diff4 = w + s4 * u - v
    d2_4 = wp.dot(diff4, diff4)
    if d2_4 < d2_best:
        d2_best = d2_4
        s_best = s4
        t_best = wp.float64(1.0)
        reg = int(2) if (a > wp.float64(0.0) and s4 > wp.float64(0.0) and s4 < wp.float64(1.0)) else int(0)

    # Interior skew-line
    if D > wp.float64(1.0e-18) * wp.max(a * c, wp.float64(1.0e-24)):
        s0 = (b * e - c * d) / D
        t0 = (a * e - b * d) / D
        if s0 > wp.float64(0.0) and s0 < wp.float64(1.0) and t0 > wp.float64(0.0) and t0 < wp.float64(1.0):
            diff0 = w + s0 * u - t0 * v
            d2_0 = wp.dot(diff0, diff0)
            if d2_0 < d2_best:
                s_best = s0
                t_best = t0
                reg = int(3)

    return reg, s_best, t_best


# ==============================================================================
# Kernel 1: Fused Vertex Inertia + Body Contact Planes IPC/Cubic + Body Friction
# Zero atomics! One launch computes all B directions simultaneously!
# ==============================================================================


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _hvp_vertex_inertia_body_kernel(
    x: wp.array(dtype=wp.vec3d),
    x_cur: wp.array(dtype=wp.vec3d),
    x_lag: wp.array(dtype=wp.vec3d),
    w_inert: wp.array(dtype=wp.float64),
    pinned: wp.array(dtype=wp.int32),
    has_body: int,
    num_planes: int,
    pts: wp.array2d(dtype=wp.vec3d),
    disp: wp.array2d(dtype=wp.vec3d),
    nrm: wp.array2d(dtype=wp.vec3d),
    body_r: wp.float64,
    body_k: wp.float64,
    barrier_eps: wp.float64,
    use_ipc: int,
    mu_fric: wp.float64,
    eps_f: wp.float64,
    V: wp.array2d(dtype=wp.vec3d),
    HV: wp.array2d(dtype=wp.vec3d),
    B: int,
):
    i = wp.tid()
    if pinned[i] != 0:
        for b in range(B):
            HV[b, i] = wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
        return

    wi = w_inert[i]
    for b in range(B):
        HV[b, i] = wi * V[b, i]

    if has_body == 0 or body_k <= wp.float64(0.0):
        return

    xi = x[i]
    xci = x_cur[i]
    xli = x_lag[i]
    do_fric = int(1) if (mu_fric > wp.float64(0.0) and eps_f > wp.float64(0.0)) else int(0)

    for c in range(num_planes):
        p = pts[i, c]
        n = nrm[i, c]
        gap = wp.dot(xi - p, n)
        load_b, kn = _ipc_load_and_kn_f64(gap, body_r, body_k, barrier_eps, use_ipc)
        if kn > wp.float64(0.0):
            for b in range(B):
                vb = V[b, i]
                HV[b, i] = HV[b, i] + (kn * wp.dot(n, vb)) * n

        if do_fric != 0:
            gap_lag = wp.dot(xli - p, n)
            load_lag, kn_lag = _ipc_load_and_kn_f64(gap_lag, body_r, body_k, barrier_eps, use_ipc)
            if load_lag > wp.float64(0.0):
                fload = mu_fric * load_lag
                rel = (xi - xci) - disp[i, c]
                for b in range(B):
                    HV[b, i] = HV[b, i] + _friction_hvp_f64(rel, n, fload, eps_f, V[b, i])


# ==============================================================================
# Kernel 2: Exact Cloth Triangle Stretching HVP (Full Exact + Geometric Stiffness)
# ==============================================================================


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _hvp_cloth_stretch_kernel(
    x: wp.array(dtype=wp.vec3d),
    faces: wp.array2d(dtype=wp.int32),
    dm_inv: wp.array(dtype=wp.mat22d),
    face_area: wp.array(dtype=wp.float64),
    mu: wp.float64,
    bulk: wp.float64,
    slope: wp.float64,
    offset: int,
    V: wp.array2d(dtype=wp.vec3d),
    HV: wp.array2d(dtype=wp.vec3d),
    B: int,
):
    t = wp.tid()
    i0 = faces[t, 0] + offset
    i1 = faces[t, 1] + offset
    i2 = faces[t, 2] + offset

    dm = dm_inv[t]
    dm00 = dm[0, 0]
    dm01 = dm[0, 1]
    dm10 = dm[1, 0]
    dm11 = dm[1, 1]
    area = face_area[t]

    a = x[i1] - x[i0]
    b_e = x[i2] - x[i0]
    f0 = dm00 * a + dm10 * b_e
    f1 = dm01 * a + dm11 * b_e
    cr = wp.cross(f0, f1)
    det = wp.dot(cr, cr)

    if det >= wp.float64(1.0e-20):
        J = wp.sqrt(det)
        inv_J = wp.float64(1.0) / J
        n_hat = cr * inv_J
        s_J = bulk * (J - wp.float64(1.0)) - mu
        c0 = wp.cross(f1, n_hat)
        c1 = wp.cross(n_hat, f0)

        for k in range(B):
            v0 = V[k, i0]
            v1 = V[k, i1]
            v2 = V[k, i2]
            da = v1 - v0
            db = v2 - v0
            df0 = dm00 * da + dm10 * db
            df1 = dm01 * da + dm11 * db
            dcr = wp.cross(df0, f1) + wp.cross(f0, df1)
            dJ = wp.dot(n_hat, dcr)
            dn_hat = (dcr - dJ * n_hat) * inv_J
            dc0 = wp.cross(df1, n_hat) + wp.cross(f1, dn_hat)
            dc1 = wp.cross(dn_hat, f0) + wp.cross(n_hat, df0)
            ds_J = bulk * dJ
            dP0 = mu * df0 + ds_J * c0 + s_J * dc0
            dP1 = mu * df1 + ds_J * c1 + s_J * dc1
            g1 = area * (dm00 * dP0 + dm01 * dP1)
            g2 = area * (dm10 * dP0 + dm11 * dP1)
            wp.atomic_add(HV, k, i0, -g1 - g2)
            wp.atomic_add(HV, k, i1, g1)
            wp.atomic_add(HV, k, i2, g2)
    else:
        two_slope = wp.float64(2.0) * slope
        for k in range(B):
            v0 = V[k, i0]
            v1 = V[k, i1]
            v2 = V[k, i2]
            da = v1 - v0
            db = v2 - v0
            df0 = dm00 * da + dm10 * db
            df1 = dm01 * da + dm11 * db
            dcr = wp.cross(df0, f1) + wp.cross(f0, df1)
            dP0 = mu * df0 + two_slope * (wp.cross(df1, cr) + wp.cross(f1, dcr))
            dP1 = mu * df1 + two_slope * (wp.cross(dcr, f0) + wp.cross(cr, df0))
            g1 = area * (dm00 * dP0 + dm01 * dP1)
            g2 = area * (dm10 * dP0 + dm11 * dP1)
            wp.atomic_add(HV, k, i0, -g1 - g2)
            wp.atomic_add(HV, k, i1, g1)
            wp.atomic_add(HV, k, i2, g2)


# ==============================================================================
# Kernel 3: Exact Cloth Dihedral Hinge Bending HVP (Full Gauss-Newton + Geometric)
# ==============================================================================


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _hvp_cloth_bend_kernel(
    x: wp.array(dtype=wp.vec3d),
    hinges: wp.array2d(dtype=wp.int32),
    weights: wp.array(dtype=wp.float64),
    offset: int,
    V: wp.array2d(dtype=wp.vec3d),
    HV: wp.array2d(dtype=wp.vec3d),
    B: int,
):
    h = wp.tid()
    w = weights[h]
    if w <= wp.float64(0.0):
        return
    i0 = hinges[h, 0] + offset
    i1 = hinges[h, 1] + offset
    i2 = hinges[h, 2] + offset
    i3 = hinges[h, 3] + offset

    x0 = x[i0]
    x1 = x[i1]
    x2 = x[i2]
    x3 = x[i3]
    a = x2 - x0
    b = x3 - x0
    c = x3 - x1
    d = x2 - x1
    edge = x3 - x2

    first = wp.cross(a, b)
    second = wp.cross(c, d)
    al2 = wp.dot(first, first)
    bl2 = wp.dot(second, second)
    el2 = wp.dot(edge, edge)
    if al2 < wp.float64(1.0e-12) or bl2 < wp.float64(1.0e-12) or el2 < wp.float64(1.0e-12):
        return

    al = wp.sqrt(al2)
    bl = wp.sqrt(bl2)
    el = wp.sqrt(el2)
    n1 = first / al
    n2 = second / bl
    t = edge / el

    cos_th = wp.dot(n1, n2)
    sin_th = wp.dot(t, wp.cross(n1, n2))
    theta = wp.atan2(sin_th, cos_th)

    bt = wp.dot(b, t)
    ct = wp.dot(c, t)
    at = wp.dot(a, t)
    dt_v = wp.dot(d, t)

    c0 = -el / al
    c1 = -el / bl
    c2a = bt / al
    c2b = ct / bl
    c3a = -at / al
    c3b = -dt_v / bl

    h0 = c0 * n1
    h1 = c1 * n2
    h2 = c2a * n1 + c2b * n2
    h3 = c3a * n1 + c3b * n2

    inv_al2 = wp.float64(1.0) / al2
    inv_bl2 = wp.float64(1.0) / bl2

    for k in range(B):
        v0 = V[k, i0]
        v1 = V[k, i1]
        v2 = V[k, i2]
        v3 = V[k, i3]

        dtheta = wp.dot(h0, v0) + wp.dot(h1, v1) + wp.dot(h2, v2) + wp.dot(h3, v3)

        da = v2 - v0
        db = v3 - v0
        dc = v3 - v1
        dd = v2 - v1
        de = v3 - v2

        dfirst = wp.cross(da, b) + wp.cross(a, db)
        dsecond = wp.cross(dc, d) + wp.cross(c, dd)
        dal = wp.dot(n1, dfirst)
        dbl = wp.dot(n2, dsecond)
        del_v = wp.dot(t, de)

        dn1 = (dfirst - dal * n1) / al
        dn2 = (dsecond - dbl * n2) / bl
        dt_vec = (de - del_v * t) / el

        dc0 = -(del_v * al - el * dal) * inv_al2
        dc1 = -(del_v * bl - el * dbl) * inv_bl2
        dc2a = ((wp.dot(db, t) + wp.dot(b, dt_vec)) * al - bt * dal) * inv_al2
        dc2b = ((wp.dot(dc, t) + wp.dot(c, dt_vec)) * bl - ct * dbl) * inv_bl2
        dc3a = -((wp.dot(da, t) + wp.dot(a, dt_vec)) * al - at * dal) * inv_al2
        dc3b = -((wp.dot(dd, t) + wp.dot(d, dt_vec)) * bl - dt_v * dbl) * inv_bl2

        dh0 = dc0 * n1 + c0 * dn1
        dh1 = dc1 * n2 + c1 * dn2
        dh2 = dc2a * n1 + c2a * dn1 + dc2b * n2 + c2b * dn2
        dh3 = dc3a * n1 + c3a * dn1 + dc3b * n2 + c3b * dn2

        wp.atomic_add(HV, k, i0, w * (dtheta * h0 + theta * dh0))
        wp.atomic_add(HV, k, i1, w * (dtheta * h1 + theta * dh1))
        wp.atomic_add(HV, k, i2, w * (dtheta * h2 + theta * dh2))
        wp.atomic_add(HV, k, i3, w * (dtheta * h3 + theta * dh3))


# ==============================================================================
# Kernel 4: Exact Cloth Self-Contact VT IPC/Cubic + Lagged-Load VT Friction HVP
# ==============================================================================


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _hvp_cloth_vt_kernel(
    x: wp.array(dtype=wp.vec3d),
    x_cur: wp.array(dtype=wp.vec3d),
    x_lag: wp.array(dtype=wp.vec3d),
    v_ids: wp.array(dtype=wp.int32),
    f_ids: wp.array(dtype=wp.int32),
    faces: wp.array2d(dtype=wp.int32),
    cloth_r: wp.float64,
    cloth_k: wp.float64,
    barrier_eps: wp.float64,
    use_ipc: int,
    cloth_mu: wp.float64,
    eps_f: wp.float64,
    V: wp.array2d(dtype=wp.vec3d),
    HV: wp.array2d(dtype=wp.vec3d),
    B: int,
):
    idx = wp.tid()
    vi = v_ids[idx]
    fi = f_ids[idx]
    i0 = faces[fi, 0]
    i1 = faces[fi, 1]
    i2 = faces[fi, 2]

    p = x[vi]
    a = x[i0]
    b = x[i1]
    c = x[i2]

    reg, u, v, w, eidx, t_e = _tri_closest_regime_f64(a, b, c, p)
    closest = u * a + v * b + w * c
    sep = p - closest
    dist2 = wp.dot(sep, sep)
    r2 = cloth_r * cloth_r

    if dist2 < r2:
        dist = wp.sqrt(wp.max(dist2, wp.float64(1.0e-24)))
        load, kn = _ipc_load_and_kn_f64(dist, cloth_r, cloth_k, barrier_eps, use_ipc)
        if dist < cloth_r and (load > wp.float64(0.0) or kn > wp.float64(0.0)):
            n_sep = sep / dist
            if reg == 0:
                ab = b - a
                ac = c - a
                ntri = wp.cross(ab, ac)
                area2 = wp.dot(ntri, ntri)
                inv_area2 = wp.float64(1.0) / wp.max(area2, wp.float64(1.0e-24))
                inv_a2_sq = inv_area2 * inv_area2
                cp_ac = wp.cross(p - a, ac)
                ab_cp = wp.cross(ab, p - a)
                num_v = wp.dot(cp_ac, ntri)
                num_w = wp.dot(ab_cp, ntri)

                for k in range(B):
                    vp = V[k, vi]
                    va = V[k, i0]
                    vb = V[k, i1]
                    vc = V[k, i2]
                    dab = vb - va
                    dac = vc - va
                    dntri = wp.cross(dab, ac) + wp.cross(ab, dac)
                    darea2 = wp.float64(2.0) * wp.dot(ntri, dntri)

                    dcp_ac = wp.cross(vp - va, ac) + wp.cross(p - a, dac)
                    dab_cp = wp.cross(dab, p - a) + wp.cross(ab, vp - va)
                    dv_b = ((wp.dot(dcp_ac, ntri) + wp.dot(cp_ac, dntri)) * area2 - num_v * darea2) * inv_a2_sq
                    dw_b = ((wp.dot(dab_cp, ntri) + wp.dot(ab_cp, dntri)) * area2 - num_w * darea2) * inv_a2_sq
                    du_b = -dv_b - dw_b

                    dsep = vp - (u * va + v * vb + w * vc + du_b * a + dv_b * b + dw_b * c)
                    ddist = wp.dot(n_sep, dsep)
                    dn_sep = (dsep - ddist * n_sep) / dist
                    dload = -kn * ddist

                    wp.atomic_add(HV, k, vi, -dload * n_sep - load * dn_sep)
                    wp.atomic_add(HV, k, i0, (du_b * load + u * dload) * n_sep + (u * load) * dn_sep)
                    wp.atomic_add(HV, k, i1, (dv_b * load + v * dload) * n_sep + (v * load) * dn_sep)
                    wp.atomic_add(HV, k, i2, (dw_b * load + w * dload) * n_sep + (w * load) * dn_sep)
            elif reg == 1:
                # Edge interior: select edge endpoints (ea, eb)
                ea = i0
                eb = i1
                xa = a
                xb = b
                if eidx == 1:
                    ea = i1
                    eb = i2
                    xa = b
                    xb = c
                elif eidx == 2:
                    ea = i2
                    eb = i0
                    xa = c
                    xb = a
                edge = xb - xa
                l2 = wp.dot(edge, edge)
                inv_l2_sq = wp.float64(1.0) / (l2 * l2)
                num_t = wp.dot(p - xa, edge)
                for k in range(B):
                    vp = V[k, vi]
                    va_e = V[k, ea]
                    vb_e = V[k, eb]
                    dedge = vb_e - va_e
                    dl2 = wp.float64(2.0) * wp.dot(edge, dedge)
                    dnum = wp.dot(vp - va_e, edge) + wp.dot(p - xa, dedge)
                    dt_e = (dnum * l2 - num_t * dl2) * inv_l2_sq
                    dsep = vp - ((wp.float64(1.0) - t_e) * va_e + t_e * vb_e + dt_e * edge)
                    ddist = wp.dot(n_sep, dsep)
                    dn_sep = (dsep - ddist * n_sep) / dist
                    dload = -kn * ddist
                    wp.atomic_add(HV, k, vi, -dload * n_sep - load * dn_sep)
                    wp.atomic_add(
                        HV, k, ea,
                        (-dt_e * load + (wp.float64(1.0) - t_e) * dload) * n_sep
                        + ((wp.float64(1.0) - t_e) * load) * dn_sep,
                    )
                    wp.atomic_add(HV, k, eb, (dt_e * load + t_e * dload) * n_sep + (t_e * load) * dn_sep)
            else:
                # Vertex corner: eidx in {0, 1, 2}
                ev = i0
                if eidx == 1:
                    ev = i1
                elif eidx == 2:
                    ev = i2
                for k in range(B):
                    vp = V[k, vi]
                    vv_c = V[k, ev]
                    dsep = vp - vv_c
                    ddist = wp.dot(n_sep, dsep)
                    dn_sep = (dsep - ddist * n_sep) / dist
                    dload = -kn * ddist
                    dg_p = -dload * n_sep - load * dn_sep
                    wp.atomic_add(HV, k, vi, dg_p)
                    wp.atomic_add(HV, k, ev, -dg_p)

    # VT Lagged-load friction
    if cloth_mu > wp.float64(0.0) and eps_f > wp.float64(0.0):
        pl = x_lag[vi]
        al = x_lag[i0]
        bl = x_lag[i1]
        cl = x_lag[i2]
        reg_l, ul, vl, wl, eidx_l, te_l = _tri_closest_regime_f64(al, bl, cl, pl)
        sep_l = pl - (ul * al + vl * bl + wl * cl)
        d2_l = wp.dot(sep_l, sep_l)
        if d2_l < r2:
            dist_l = wp.sqrt(wp.max(d2_l, wp.float64(1.0e-24)))
            load_l, kn_l = _ipc_load_and_kn_f64(dist_l, cloth_r, cloth_k, barrier_eps, use_ipc)
            if load_l > wp.float64(0.0):
                nrm_l = sep_l / wp.max(dist_l, wp.float64(1.0e-12))
                fload = cloth_mu * load_l
                slip = (
                    (p - x_cur[vi])
                    - ul * (a - x_cur[i0])
                    - vl * (b - x_cur[i1])
                    - wl * (c - x_cur[i2])
                )
                for k in range(B):
                    dslip = V[k, vi] - ul * V[k, i0] - vl * V[k, i1] - wl * V[k, i2]
                    df = _friction_hvp_f64(slip, nrm_l, fload, eps_f, dslip)
                    wp.atomic_add(HV, k, vi, df)
                    wp.atomic_add(HV, k, i0, -ul * df)
                    wp.atomic_add(HV, k, i1, -vl * df)
                    wp.atomic_add(HV, k, i2, -wl * df)


# ==============================================================================
# Kernel 5: Exact Cloth Self-Contact EE IPC/Cubic + Lagged-Load EE Friction HVP
# ==============================================================================


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _hvp_cloth_ee_kernel(
    x: wp.array(dtype=wp.vec3d),
    x_cur: wp.array(dtype=wp.vec3d),
    x_lag: wp.array(dtype=wp.vec3d),
    edge_a: wp.array(dtype=wp.int32),
    edge_b: wp.array(dtype=wp.int32),
    edges: wp.array2d(dtype=wp.int32),
    cloth_r: wp.float64,
    cloth_k: wp.float64,
    barrier_eps: wp.float64,
    use_ipc: int,
    cloth_mu: wp.float64,
    eps_f: wp.float64,
    V: wp.array2d(dtype=wp.vec3d),
    HV: wp.array2d(dtype=wp.vec3d),
    B: int,
):
    idx = wp.tid()
    ea = edge_a[idx]
    eb = edge_b[idx]
    ia0 = edges[ea, 0]
    ia1 = edges[ea, 1]
    ib0 = edges[eb, 0]
    ib1 = edges[eb, 1]

    a0 = x[ia0]
    a1 = x[ia1]
    b0 = x[ib0]
    b1 = x[ib1]

    reg, s, t = _seg_closest_regime_f64(a0, a1, b0, b1)
    u = a1 - a0
    v = b1 - b0
    w = a0 - b0
    sep = w + s * u - t * v
    dist2 = wp.dot(sep, sep)
    r2 = cloth_r * cloth_r

    if dist2 < r2:
        dist = wp.sqrt(wp.max(dist2, wp.float64(1.0e-24)))
        load, kn = _ipc_load_and_kn_f64(dist, cloth_r, cloth_k, barrier_eps, use_ipc)
        if dist < cloth_r and (load > wp.float64(0.0) or kn > wp.float64(0.0)):
            n_sep = sep / dist
            a_sc = wp.dot(u, u)
            b_sc = wp.dot(u, v)
            c_sc = wp.dot(v, v)
            d_sc = wp.dot(u, w)
            e_sc = wp.dot(v, w)
            D = a_sc * c_sc - b_sc * b_sc

            w0 = wp.float64(1.0) - s
            w1 = s
            w2 = -(wp.float64(1.0) - t)
            w3 = -t

            for k in range(B):
                va0 = V[k, ia0]
                va1 = V[k, ia1]
                vb0 = V[k, ib0]
                vb1 = V[k, ib1]
                du = va1 - va0
                dv = vb1 - vb0
                dw = va0 - vb0

                ds = wp.float64(0.0)
                dt = wp.float64(0.0)
                if reg == 1:
                    # s fixed in {0, 1}, t = (e + s*b) / c
                    dc = wp.float64(2.0) * wp.dot(v, dv)
                    de = wp.dot(dv, w) + wp.dot(v, dw)
                    db = wp.dot(du, v) + wp.dot(u, dv)
                    num = e_sc + s * b_sc
                    dnum = de + s * db
                    dt = (dnum * c_sc - num * dc) / (c_sc * c_sc)
                elif reg == 2:
                    # t fixed in {0, 1}, s = (t*b - d) / a
                    da = wp.float64(2.0) * wp.dot(u, du)
                    dd = wp.dot(du, w) + wp.dot(u, dw)
                    db = wp.dot(du, v) + wp.dot(u, dv)
                    num = t * b_sc - d_sc
                    dnum = t * db - dd
                    ds = (dnum * a_sc - num * da) / (a_sc * a_sc)
                elif reg == 3:
                    # Interior skew-line: s = (b*e - c*d)/D, t = (a*e - b*d)/D
                    da = wp.float64(2.0) * wp.dot(u, du)
                    db = wp.dot(du, v) + wp.dot(u, dv)
                    dc = wp.float64(2.0) * wp.dot(v, dv)
                    dd = wp.dot(du, w) + wp.dot(u, dw)
                    de = wp.dot(dv, w) + wp.dot(v, dw)
                    dD = da * c_sc + a_sc * dc - wp.float64(2.0) * b_sc * db
                    d_ns = db * e_sc + b_sc * de - dc * d_sc - c_sc * dd
                    d_nt = da * e_sc + a_sc * de - db * d_sc - b_sc * dd
                    inv_D2 = wp.float64(1.0) / (D * D)
                    ds = (d_ns * D - (b_sc * e_sc - c_sc * d_sc) * dD) * inv_D2
                    dt = (d_nt * D - (a_sc * e_sc - b_sc * d_sc) * dD) * inv_D2

                dsep = dw + s * du - t * dv + ds * u - dt * v
                ddist = wp.dot(n_sep, dsep)
                dn_sep = (dsep - ddist * n_sep) / dist
                dload = -kn * ddist

                wp.atomic_add(HV, k, ia0, -(-ds * load + w0 * dload) * n_sep - (w0 * load) * dn_sep)
                wp.atomic_add(HV, k, ia1, -(ds * load + w1 * dload) * n_sep - (w1 * load) * dn_sep)
                wp.atomic_add(HV, k, ib0, -(dt * load + w2 * dload) * n_sep - (w2 * load) * dn_sep)
                wp.atomic_add(HV, k, ib1, -(-dt * load + w3 * dload) * n_sep - (w3 * load) * dn_sep)

    # EE Lagged-load friction
    if cloth_mu > wp.float64(0.0) and eps_f > wp.float64(0.0):
        a0l = x_lag[ia0]
        a1l = x_lag[ia1]
        b0l = x_lag[ib0]
        b1l = x_lag[ib1]
        reg_l, sl, tl = _seg_closest_regime_f64(a0l, a1l, b0l, b1l)
        sep_l = (a0l + sl * (a1l - a0l)) - (b0l + tl * (b1l - b0l))
        d2_l = wp.dot(sep_l, sep_l)
        if d2_l < r2:
            dist_l = wp.sqrt(wp.max(d2_l, wp.float64(1.0e-24)))
            load_l, kn_l = _ipc_load_and_kn_f64(dist_l, cloth_r, cloth_k, barrier_eps, use_ipc)
            if load_l > wp.float64(0.0):
                nrm_l = sep_l / wp.max(dist_l, wp.float64(1.0e-12))
                fload = cloth_mu * load_l
                w0l = wp.float64(1.0) - sl
                w1l = sl
                w2l = -(wp.float64(1.0) - tl)
                w3l = -tl
                slip = (
                    w0l * (a0 - x_cur[ia0])
                    + w1l * (a1 - x_cur[ia1])
                    + w2l * (b0 - x_cur[ib0])
                    + w3l * (b1 - x_cur[ib1])
                )
                for k in range(B):
                    dslip = w0l * V[k, ia0] + w1l * V[k, ia1] + w2l * V[k, ib0] + w3l * V[k, ib1]
                    df = _friction_hvp_f64(slip, nrm_l, fload, eps_f, dslip)
                    wp.atomic_add(HV, k, ia0, w0l * df)
                    wp.atomic_add(HV, k, ia1, w1l * df)
                    wp.atomic_add(HV, k, ib0, w2l * df)
                    wp.atomic_add(HV, k, ib1, w3l * df)


# ==============================================================================
# Kernel 6: Exact Tetrahedron Stable Neo-Hookean HVP
# ==============================================================================


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _hvp_tet_snh_kernel(
    x: wp.array(dtype=wp.vec3d),
    tets: wp.array2d(dtype=wp.int32),
    dm_inv: wp.array(dtype=wp.mat33d),
    volume: wp.array(dtype=wp.float64),
    mu_arr: wp.array(dtype=wp.float64),
    lam_arr: wp.array(dtype=wp.float64),
    offset: int,
    V: wp.array2d(dtype=wp.vec3d),
    HV: wp.array2d(dtype=wp.vec3d),
    B: int,
):
    t = wp.tid()
    i0 = tets[t, 0] + offset
    i1 = tets[t, 1] + offset
    i2 = tets[t, 2] + offset
    i3 = tets[t, 3] + offset

    dm = dm_inv[t]
    vol = volume[t]
    mu = mu_arr[t]
    lam = lam_arr[t]

    ds = wp.matrix_from_cols(x[i1] - x[i0], x[i2] - x[i0], x[i3] - x[i0])
    F = ds * dm
    f0 = wp.vec3d(F[0, 0], F[1, 0], F[2, 0])
    f1 = wp.vec3d(F[0, 1], F[1, 1], F[2, 1])
    f2 = wp.vec3d(F[0, 2], F[1, 2], F[2, 2])
    c0 = wp.cross(f1, f2)
    c1 = wp.cross(f2, f0)
    c2 = wp.cross(f0, f1)
    det_f = wp.dot(f0, c0)
    alpha = wp.float64(1.0) + mu / lam
    press = lam * (det_f - alpha)
    dm_t = wp.transpose(dm)

    for k in range(B):
        v0 = V[k, i0]
        v1 = V[k, i1]
        v2 = V[k, i2]
        v3 = V[k, i3]
        dF = wp.matrix_from_cols(v1 - v0, v2 - v0, v3 - v0) * dm
        df0 = wp.vec3d(dF[0, 0], dF[1, 0], dF[2, 0])
        df1 = wp.vec3d(dF[0, 1], dF[1, 1], dF[2, 1])
        df2 = wp.vec3d(dF[0, 2], dF[1, 2], dF[2, 2])

        dc0 = wp.cross(df1, f2) + wp.cross(f1, df2)
        dc1 = wp.cross(df2, f0) + wp.cross(f2, df0)
        dc2 = wp.cross(df0, f1) + wp.cross(f0, df1)
        ddet = wp.dot(df0, c0) + wp.dot(df1, c1) + wp.dot(df2, c2)
        dpress = lam * ddet

        dP0 = mu * df0 + dpress * c0 + press * dc0
        dP1 = mu * df1 + dpress * c1 + press * dc1
        dP2 = mu * df2 + dpress * c2 + press * dc2

        Hmat = vol * wp.matrix_from_cols(dP0, dP1, dP2) * dm_t
        g1 = wp.vec3d(Hmat[0, 0], Hmat[1, 0], Hmat[2, 0])
        g2 = wp.vec3d(Hmat[0, 1], Hmat[1, 1], Hmat[2, 1])
        g3 = wp.vec3d(Hmat[0, 2], Hmat[1, 2], Hmat[2, 2])
        wp.atomic_add(HV, k, i0, -g1 - g2 - g3)
        wp.atomic_add(HV, k, i1, g1)
        wp.atomic_add(HV, k, i2, g2)
        wp.atomic_add(HV, k, i3, g3)


# ==============================================================================
# Kernel 7: Exact Cross-Domain Vertex Springs HVP
# ==============================================================================


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _hvp_vertex_springs_kernel(
    x: wp.array(dtype=wp.vec3d),
    va_arr: wp.array(dtype=wp.int32),
    vb_arr: wp.array(dtype=wp.int32),
    k_arr: wp.array(dtype=wp.float64),
    has_rl: int,
    rl_arr: wp.array(dtype=wp.float64),
    V: wp.array2d(dtype=wp.vec3d),
    HV: wp.array2d(dtype=wp.vec3d),
    B: int,
):
    s = wp.tid()
    ia = va_arr[s]
    ib = vb_arr[s]
    ks = k_arr[s]
    if has_rl == 0:
        for k in range(B):
            dg = ks * (V[k, ia] - V[k, ib])
            wp.atomic_add(HV, k, ia, dg)
            wp.atomic_add(HV, k, ib, -dg)
    else:
        diff = x[ia] - x[ib]
        d2 = wp.dot(diff, diff)
        if d2 <= wp.float64(1.0e-24):
            return
        dist = wp.sqrt(d2)
        n = diff / dist
        rl = rl_arr[s]
        c_ort = (dist - rl) / dist
        for k in range(B):
            dv = V[k, ia] - V[k, ib]
            dn = wp.dot(n, dv)
            dg = ks * (dn * n + c_ort * (dv - dn * n))
            wp.atomic_add(HV, k, ia, dg)
            wp.atomic_add(HV, k, ib, -dg)


# ==============================================================================
# Kernel 8: Pin-mask zeroing (fused clean pass after atomic adds)
# ==============================================================================


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _mask_pinned_kernel(
    pinned: wp.array(dtype=wp.int32),
    HV: wp.array2d(dtype=wp.vec3d),
    B: int,
):
    i = wp.tid()
    if pinned[i] != 0:
        z = wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
        for k in range(B):
            HV[k, i] = z


# ==============================================================================
# High-Level Python Wrapper with Static FP64 Topology Caching (Zero Per-Iter Alloc!)
# ==============================================================================




@dataclass
class ExactHVPStaticData:
    """Immutable per-mesh FP64/int32 static buffers cached on an oracle instance."""

    num_nodes: int
    device: torch.device
    pinned_bool: torch.Tensor
    has_pinned: bool
    pinned_i32: torch.Tensor
    w_inert_f64: torch.Tensor
    cloth_offset: int = 0
    cloth_faces_i32: torch.Tensor | None = None
    cloth_dm_f64: torch.Tensor | None = None
    cloth_area_f64: torch.Tensor | None = None
    cloth_mu: float = 0.0
    cloth_bulk: float = 0.0
    cloth_slope: float = 0.0
    cloth_hinges_i32: torch.Tensor | None = None
    cloth_bend_w_f64: torch.Tensor | None = None
    cloth_edges_i32: torch.Tensor | None = None
    tet_offset: int = 0
    tet_tets_i32: torch.Tensor | None = None
    tet_dm_f64: torch.Tensor | None = None
    tet_vol_f64: torch.Tensor | None = None
    tet_mu_f64: torch.Tensor | None = None
    tet_lam_f64: torch.Tensor | None = None
    springs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]] = field(
        default_factory=list
    )


@dataclass
class ExactHVPDynamicContacts:
    """Per-iteration dynamic contact & friction buffers in contiguous FP64/int32."""

    has_body: int = 0
    num_planes: int = 0
    body_pts: torch.Tensor | None = None
    body_disp: torch.Tensor | None = None
    body_nrm: torch.Tensor | None = None
    body_r: float = 0.0
    body_k: float = 0.0
    barrier_eps: float = 1e-3
    body_use_ipc: int = 0
    body_mu_fric: float = 0.0
    eps_f: float = 0.0
    vt_v_ids: torch.Tensor | None = None
    vt_f_ids: torch.Tensor | None = None
    ee_a: torch.Tensor | None = None
    ee_b: torch.Tensor | None = None
    cloth_r: float = 0.0
    cloth_k: float = 0.0
    cloth_use_ipc: int = 0
    cloth_mu: float = 0.0


def build_exact_hvp_static(
    *,
    num_nodes: int,
    pinned: torch.Tensor,
    device: torch.device,
    cloth_model: Any | None = None,
    cloth_offset: int = 0,
    tet_system: Any | None = None,
    tet_offset: int = 0,
    vertex_springs: list[Any] | None = None,
) -> ExactHVPStaticData:
    """Build static FP64/int32 Warp HVP buffers from core ``Model`` / ``TetSystem`` objects."""
    pin_b = pinned.detach().to(device=device, dtype=torch.bool).contiguous()
    pin_i32 = pin_b.to(dtype=torch.int32).contiguous()
    w_inert = torch.zeros(int(num_nodes), dtype=torch.float64, device=device)

    cloth_faces = cloth_dm = cloth_area = cloth_hinges = cloth_bend_w = cloth_edges = None
    cloth_mu = cloth_bulk = cloth_slope = 0.0
    if cloth_model is not None:
        dt = float(cloth_model.config.dt)
        mass = cloth_model.vertex_mass.detach().to(device=device, dtype=torch.float64)
        w_inert[cloth_offset : cloth_offset + len(mass)] = mass / (dt * dt)
        if cloth_model.faces.numel() > 0:
            cloth_faces = cloth_model.faces.detach().to(device=device, dtype=torch.int32).contiguous()
            cloth_dm = cloth_model.dm_inverse.detach().to(device=device, dtype=torch.float64).contiguous()
            cloth_area = cloth_model.face_area.detach().to(device=device, dtype=torch.float64).contiguous()
            cloth_mu = float(cloth_model.material.tri_ke)
            cloth_bulk, cloth_slope = _stretching_coefficients(cloth_model.material)
        if cloth_model.bending_indices.numel() > 0:
            cloth_hinges = cloth_model.bending_indices.detach().to(device=device, dtype=torch.int32).contiguous()
            cloth_bend_w = cloth_model.bending_weight.detach().to(device=device, dtype=torch.float64).contiguous()
        if hasattr(cloth_model, "edges") and cloth_model.edges.numel() > 0:
            cloth_edges = cloth_model.edges.detach().to(device=device, dtype=torch.int32).contiguous()

    tet_tets = tet_dm = tet_vol = tet_mu = tet_lam = None
    if tet_system is not None:
        dt_t = float(tet_system.dt)
        mass_t = tet_system.vertex_mass.detach().to(device=device, dtype=torch.float64)
        w_inert[tet_offset : tet_offset + len(mass_t)] = mass_t / (dt_t * dt_t)
        if tet_system.tets.numel() > 0:
            tet_tets = tet_system.tets.detach().to(device=device, dtype=torch.int32).contiguous()
            tet_dm = tet_system.dm_inv.detach().to(device=device, dtype=torch.float64).contiguous()
            tet_vol = tet_system.volume.detach().to(device=device, dtype=torch.float64).contiguous()
            tet_mu = tet_system.tet_mu.detach().to(device=device, dtype=torch.float64).contiguous()
            tet_lam = tet_system.tet_lam.detach().to(device=device, dtype=torch.float64).contiguous()

    springs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]] = []
    if vertex_springs:
        for sp in vertex_springs:
            va = sp.vertex_a.detach().to(device=device, dtype=torch.int32).contiguous()
            vb = sp.vertex_b.detach().to(device=device, dtype=torch.int32).contiguous()
            ks = sp.stiffness.detach().to(device=device, dtype=torch.float64).contiguous()
            rl = (
                sp.rest_length.detach().to(device=device, dtype=torch.float64).contiguous()
                if sp.rest_length is not None
                else None
            )
            springs.append((va, vb, ks, rl))

    return ExactHVPStaticData(
        num_nodes=int(num_nodes),
        device=device,
        pinned_bool=pin_b,
        has_pinned=bool(pin_b.any().item()),
        pinned_i32=pin_i32,
        w_inert_f64=w_inert.contiguous(),
        cloth_offset=int(cloth_offset),
        cloth_faces_i32=cloth_faces,
        cloth_dm_f64=cloth_dm,
        cloth_area_f64=cloth_area,
        cloth_mu=float(cloth_mu),
        cloth_bulk=float(cloth_bulk),
        cloth_slope=float(cloth_slope),
        cloth_hinges_i32=cloth_hinges,
        cloth_bend_w_f64=cloth_bend_w,
        cloth_edges_i32=cloth_edges,
        tet_offset=int(tet_offset),
        tet_tets_i32=tet_tets,
        tet_dm_f64=tet_dm,
        tet_vol_f64=tet_vol,
        tet_mu_f64=tet_mu,
        tet_lam_f64=tet_lam,
        springs=springs,
    )


def pack_cloth_dynamic_contacts(
    cloth_model: Any,
    body_contact: Any | None,
    cloth_pairs: Any | None,
    device: torch.device,
) -> ExactHVPDynamicContacts:
    """Pack per-step cloth body-plane and VT/EE self-contact buffers into FP64 contiguous tensors."""
    cfg = cloth_model.config
    mat = cloth_model.material
    contact_mode = CONTACT_MODEL_IDS[cfg.contact_model]
    barrier_eps = float(cfg.barrier_eps)
    eps_f = float(cfg.friction_eps) * float(cfg.dt)

    has_body = 0
    num_planes = 0
    body_pts = body_disp = body_nrm = None
    body_r = body_k = body_mu_fric = 0.0
    body_use_ipc = 0
    if body_contact is not None and float(cfg.body_contact_stiffness) > 0.0:
        has_body = 1
        body_pts = body_contact.collision_points.detach().to(device=device, dtype=torch.float64).contiguous()
        body_disp = body_contact.collision_displacement.detach().to(device=device, dtype=torch.float64).contiguous()
        body_nrm = body_contact.collision_normals.detach().to(device=device, dtype=torch.float64).contiguous()
        num_planes = int(body_pts.shape[1])
        body_r = float(cfg.body_contact_radius)
        body_k = float(cfg.body_contact_stiffness)
        body_use_ipc = 1 if contact_mode == 1 else 0
        body_mu_fric = float(mat.friction)

    vt_v_ids = vt_f_ids = ee_a = ee_b = None
    cloth_k = float(cfg.cloth_contact_stiffness)
    cloth_r = float(cfg.cloth_contact_radius)
    cloth_use_ipc = 1 if contact_mode in (1, 2) else 0
    cloth_mu = float(mat.friction if mat.cloth_friction is None else mat.cloth_friction)
    if cloth_pairs is not None and cloth_k > 0.0:
        if cloth_pairs.vertex_ids.numel() > 0:
            vt_v_ids = cloth_pairs.vertex_ids.detach().to(device=device, dtype=torch.int32).contiguous()
            vt_f_ids = cloth_pairs.face_ids.detach().to(device=device, dtype=torch.int32).contiguous()
        if cloth_pairs.edge_a.numel() > 0:
            ee_a = cloth_pairs.edge_a.detach().to(device=device, dtype=torch.int32).contiguous()
            ee_b = cloth_pairs.edge_b.detach().to(device=device, dtype=torch.int32).contiguous()

    return ExactHVPDynamicContacts(
        has_body=has_body,
        num_planes=num_planes,
        body_pts=body_pts,
        body_disp=body_disp,
        body_nrm=body_nrm,
        body_r=body_r,
        body_k=body_k,
        barrier_eps=barrier_eps,
        body_use_ipc=body_use_ipc,
        body_mu_fric=body_mu_fric,
        eps_f=eps_f,
        vt_v_ids=vt_v_ids,
        vt_f_ids=vt_f_ids,
        ee_a=ee_a,
        ee_b=ee_b,
        cloth_r=cloth_r,
        cloth_k=cloth_k,
        cloth_use_ipc=cloth_use_ipc,
        cloth_mu=cloth_mu,
    )


@torch.no_grad()
def apply_warp_exact_hvp_batched(
    static: ExactHVPStaticData,
    x_f64: torch.Tensor,
    x_prev_f64: torch.Tensor,
    V_f64: torch.Tensor,
    *,
    x_lag_f64: torch.Tensor | None = None,
    contacts: ExactHVPDynamicContacts | None = None,
    layout: str = "N3B",
) -> torch.Tensor:
    """Compute exact FP64 ``H(x; x_lag) @ V`` for ``B`` batched directions in Warp.

    Args:
        static: Cached per-mesh static buffers.
        x_f64: Current positions ``(N, 3)`` float64.
        x_prev_f64: Frame-start positions ``(N, 3)`` float64.
        V_f64: Input directions of shape ``(N, 3, B)`` when ``layout == "N3B"`` (matching
            ``UnifiedSolver``), or ``(B, N, 3)`` when ``layout == "BN3"``.
        x_lag_f64: Fixed-lag friction anchor ``(N, 3)`` float64 (defaults to ``x_f64``).
        contacts: Optional dynamic cloth/body contact buffers.
        layout: ``"N3B"`` or ``"BN3"``.

    Returns:
        Exact FP64 ``H @ V`` tensor in the same layout as ``V_f64``.
    """
    wp.init()
    dev = static.device
    n_nodes = static.num_nodes

    if layout == "N3B":
        if V_f64.ndim != 3 or V_f64.shape[0] != n_nodes or V_f64.shape[1] != 3:
            raise ValueError(f"Expected V_f64 shape ({n_nodes}, 3, B), got {tuple(V_f64.shape)}")
        V_bn3 = V_f64.detach().to(device=dev, dtype=torch.float64).permute(2, 0, 1).contiguous()
    elif layout == "BN3":
        if V_f64.ndim != 3 or V_f64.shape[1] != n_nodes or V_f64.shape[2] != 3:
            raise ValueError(f"Expected V_f64 shape (B, {n_nodes}, 3), got {tuple(V_f64.shape)}")
        V_bn3 = V_f64.detach().to(device=dev, dtype=torch.float64).contiguous()
    else:
        raise ValueError(f"Unsupported layout {layout!r}; expected 'N3B' or 'BN3'")

    batch_b = int(V_bn3.shape[0])
    if batch_b == 0:
        return torch.zeros_like(V_f64, dtype=torch.float64, device=dev)

    if static.has_pinned:
        V_bn3 = V_bn3.masked_fill(static.pinned_bool[None, :, None], 0.0).contiguous()

    x64 = x_f64.detach().to(device=dev, dtype=torch.float64).contiguous()
    c64 = x_prev_f64.detach().to(device=dev, dtype=torch.float64).contiguous()
    xl64 = x64 if x_lag_f64 is None else x_lag_f64.detach().to(device=dev, dtype=torch.float64).contiguous()
    hv_bn3 = torch.zeros_like(V_bn3)

    dev_norm = (
        torch.device(f"cuda:{torch.cuda.current_device()}")
        if (dev.type == "cuda" and dev.index is None)
        else dev
    )
    wp_device = wp.device_from_torch(dev_norm)
    wp_stream = wp.stream_from_torch(torch.cuda.current_stream(dev_norm)) if dev_norm.type == "cuda" else None

    wp_x = wp.from_torch(x64, dtype=wp.vec3d)
    wp_xc = wp.from_torch(c64, dtype=wp.vec3d)
    wp_xl = wp.from_torch(xl64, dtype=wp.vec3d)
    wp_v = wp.from_torch(V_bn3, dtype=wp.vec3d)
    wp_hv = wp.from_torch(hv_bn3, dtype=wp.vec3d)
    wp_pin = wp.from_torch(static.pinned_i32, dtype=wp.int32)

    cnt = contacts if contacts is not None else ExactHVPDynamicContacts()
    dummy_b = torch.empty((1, 1, 3), dtype=torch.float64, device=dev)
    body_pts = cnt.body_pts if cnt.body_pts is not None else dummy_b
    body_disp = cnt.body_disp if cnt.body_disp is not None else dummy_b
    body_nrm = cnt.body_nrm if cnt.body_nrm is not None else dummy_b

    # 1. Fused vertex inertia + body contact planes IPC/cubic + body friction
    wp.launch(
        _hvp_vertex_inertia_body_kernel,
        dim=n_nodes,
        inputs=[
            wp_x,
            wp_xc,
            wp_xl,
            wp.from_torch(static.w_inert_f64, dtype=wp.float64),
            wp_pin,
            int(cnt.has_body),
            int(cnt.num_planes),
            wp.from_torch(body_pts, dtype=wp.vec3d),
            wp.from_torch(body_disp, dtype=wp.vec3d),
            wp.from_torch(body_nrm, dtype=wp.vec3d),
            wp.float64(cnt.body_r),
            wp.float64(cnt.body_k),
            wp.float64(cnt.barrier_eps),
            int(cnt.body_use_ipc),
            wp.float64(cnt.body_mu_fric),
            wp.float64(cnt.eps_f),
            wp_v,
            wp_hv,
            batch_b,
        ],
        device=wp_device,
        stream=wp_stream,
    )

    # 2. Cloth triangle stretching
    if static.cloth_faces_i32 is not None and static.cloth_dm_f64 is not None and static.cloth_area_f64 is not None:
        wp.launch(
            _hvp_cloth_stretch_kernel,
            dim=int(static.cloth_faces_i32.shape[0]),
            inputs=[
                wp_x,
                wp.from_torch(static.cloth_faces_i32, dtype=wp.int32),
                wp.from_torch(static.cloth_dm_f64, dtype=wp.mat22d),
                wp.from_torch(static.cloth_area_f64, dtype=wp.float64),
                wp.float64(static.cloth_mu),
                wp.float64(static.cloth_bulk),
                wp.float64(static.cloth_slope),
                int(static.cloth_offset),
                wp_v,
                wp_hv,
                batch_b,
            ],
            device=wp_device,
            stream=wp_stream,
        )

    # 3. Cloth dihedral hinge bending
    if static.cloth_hinges_i32 is not None and static.cloth_bend_w_f64 is not None:
        wp.launch(
            _hvp_cloth_bend_kernel,
            dim=int(static.cloth_hinges_i32.shape[0]),
            inputs=[
                wp_x,
                wp.from_torch(static.cloth_hinges_i32, dtype=wp.int32),
                wp.from_torch(static.cloth_bend_w_f64, dtype=wp.float64),
                int(static.cloth_offset),
                wp_v,
                wp_hv,
                batch_b,
            ],
            device=wp_device,
            stream=wp_stream,
        )

    # 4. Cloth self-contact VT IPC/cubic + friction
    if cnt.vt_v_ids is not None and cnt.vt_f_ids is not None and static.cloth_faces_i32 is not None:
        wp.launch(
            _hvp_cloth_vt_kernel,
            dim=int(cnt.vt_v_ids.shape[0]),
            inputs=[
                wp_x,
                wp_xc,
                wp_xl,
                wp.from_torch(cnt.vt_v_ids, dtype=wp.int32),
                wp.from_torch(cnt.vt_f_ids, dtype=wp.int32),
                wp.from_torch(static.cloth_faces_i32, dtype=wp.int32),
                wp.float64(cnt.cloth_r),
                wp.float64(cnt.cloth_k),
                wp.float64(cnt.barrier_eps),
                int(cnt.cloth_use_ipc),
                wp.float64(cnt.cloth_mu),
                wp.float64(cnt.eps_f),
                wp_v,
                wp_hv,
                batch_b,
            ],
            device=wp_device,
            stream=wp_stream,
        )

    # 5. Cloth self-contact EE IPC/cubic + friction
    if cnt.ee_a is not None and cnt.ee_b is not None and static.cloth_edges_i32 is not None:
        wp.launch(
            _hvp_cloth_ee_kernel,
            dim=int(cnt.ee_a.shape[0]),
            inputs=[
                wp_x,
                wp_xc,
                wp_xl,
                wp.from_torch(cnt.ee_a, dtype=wp.int32),
                wp.from_torch(cnt.ee_b, dtype=wp.int32),
                wp.from_torch(static.cloth_edges_i32, dtype=wp.int32),
                wp.float64(cnt.cloth_r),
                wp.float64(cnt.cloth_k),
                wp.float64(cnt.barrier_eps),
                int(cnt.cloth_use_ipc),
                wp.float64(cnt.cloth_mu),
                wp.float64(cnt.eps_f),
                wp_v,
                wp_hv,
                batch_b,
            ],
            device=wp_device,
            stream=wp_stream,
        )

    # 6. Volumetric Tetrahedron Stable Neo-Hookean
    if (
        static.tet_tets_i32 is not None
        and static.tet_dm_f64 is not None
        and static.tet_vol_f64 is not None
        and static.tet_mu_f64 is not None
        and static.tet_lam_f64 is not None
    ):
        wp.launch(
            _hvp_tet_snh_kernel,
            dim=int(static.tet_tets_i32.shape[0]),
            inputs=[
                wp_x,
                wp.from_torch(static.tet_tets_i32, dtype=wp.int32),
                wp.from_torch(static.tet_dm_f64, dtype=wp.mat33d),
                wp.from_torch(static.tet_vol_f64, dtype=wp.float64),
                wp.from_torch(static.tet_mu_f64, dtype=wp.float64),
                wp.from_torch(static.tet_lam_f64, dtype=wp.float64),
                int(static.tet_offset),
                wp_v,
                wp_hv,
                batch_b,
            ],
            device=wp_device,
            stream=wp_stream,
        )

    # 7. Cross-domain vertex springs
    if static.springs:
        dummy_rl = torch.empty(1, dtype=torch.float64, device=dev)
        for va, vb, ks, rl in static.springs:
            wp.launch(
                _hvp_vertex_springs_kernel,
                dim=int(va.shape[0]),
                inputs=[
                    wp_x,
                    wp.from_torch(va, dtype=wp.int32),
                    wp.from_torch(vb, dtype=wp.int32),
                    wp.from_torch(ks, dtype=wp.float64),
                    int(1 if rl is not None else 0),
                    wp.from_torch(rl if rl is not None else dummy_rl, dtype=wp.float64),
                    wp_v,
                    wp_hv,
                    batch_b,
                ],
                device=wp_device,
                stream=wp_stream,
            )

    # 8. Zero pinned DOFs cleanly
    if static.has_pinned:
        wp.launch(
            _mask_pinned_kernel,
            dim=n_nodes,
            inputs=[wp_pin, wp_hv, batch_b],
            device=wp_device,
            stream=wp_stream,
        )

    if layout == "N3B":
        return hv_bn3.permute(1, 2, 0).contiguous()
    return hv_bn3


__all__ = [
    "ExactHVPDynamicContacts",
    "ExactHVPStaticData",
    "apply_warp_exact_hvp_batched",
    "build_exact_hvp_static",
    "pack_cloth_dynamic_contacts",
]
