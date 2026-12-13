"""Zero-host-sync GPU Warp kernels for ``UnifiedSurfaceIPC`` (VT+EE IPC + Coulomb friction + ContactPack).

Replaces:
  * Dense chunked ``O(V*F + E^2)`` PyTorch broadphase + ``.nonzero()`` syncs with ``wp.Bvh``;
  * PyTorch ``_vt_stencil_d2_derivatives`` / ``_ee_stencil_d2_derivatives`` / ``_ee_mollifier_derivatives``
    branching masks with fused exact float64 Schur-complement Warp kernels;
  * cuSOLVER ``torch.linalg.eigh`` (``_spd_project_batch``) with zero-cuSOLVER Cholesky-fast-path +
    cyclic-Jacobi 12x12 PSD projection;
  * 16-loop ``.any()``-syncing ``_scatter_stencils`` with a single fused GPU scatter kernel;
  * Redundant ``extract_surface_ipc_contact_pack`` recomputation by emitting exact collapsed 8-slot
    ``DynamicContactPack`` normal & friction stencils in the same GPU pass.
"""
from __future__ import annotations

import math

import torch
import warp as wp

from ...warp_utils import from_torch, warp_stream

wp.set_module_options({"enable_backward": False, "max_unroll": 0})


# ----------------------------------------------------------------------------------------------
# Float64 exact Voronoi classification, IPC barrier, and friction device helpers
# ----------------------------------------------------------------------------------------------


@wp.func
def _ipc_classify_vt_f64(p: wp.vec3d, a: wp.vec3d, b: wp.vec3d, c: wp.vec3d):
    """Exact float64 point-triangle Voronoi classification matching ``surface_ipc._classify_vt``.

    Returns ``(region, u, v, w, r, d2)``.
    """
    z0 = wp.float64(0.0)
    one = wp.float64(1.0)
    tiny = wp.float64(1.0e-30)

    ab = b - a
    ac = c - a
    ap = p - a
    d1 = wp.dot(ab, ap)
    d2_dot = wp.dot(ac, ap)
    if d1 <= z0 and d2_dot <= z0:
        r = p - a
        return 0, one, z0, z0, r, wp.dot(r, r)

    bp = p - b
    d3 = wp.dot(ab, bp)
    d4 = wp.dot(ac, bp)
    if d3 >= z0 and d4 <= d3:
        r = p - b
        return 1, z0, one, z0, r, wp.dot(r, r)

    vc = d1 * d4 - d3 * d2_dot
    if vc <= z0 and d1 >= z0 and d3 <= z0:
        t_ab = d1 / wp.max(d1 - d3, tiny)
        u = one - t_ab
        v = t_ab
        r = p - (u * a + v * b)
        return 3, u, v, z0, r, wp.dot(r, r)

    cp = p - c
    d5 = wp.dot(ab, cp)
    d6 = wp.dot(ac, cp)
    if d6 >= z0 and d5 <= d6:
        r = p - c
        return 2, z0, z0, one, r, wp.dot(r, r)

    vb = d5 * d2_dot - d1 * d6
    if vb <= z0 and d2_dot >= z0 and d6 <= z0:
        t_ac = d2_dot / wp.max(d2_dot - d6, tiny)
        u = one - t_ac
        w = t_ac
        r = p - (u * a + w * c)
        return 4, u, z0, w, r, wp.dot(r, r)

    va = d3 * d6 - d5 * d4
    if va <= z0 and (d4 - d3) >= z0 and (d5 - d6) >= z0:
        t_bc = (d4 - d3) / wp.max((d4 - d3) + (d5 - d6), tiny)
        v = one - t_bc
        w = t_bc
        r = p - (v * b + w * c)
        return 5, z0, v, w, r, wp.dot(r, r)

    denom = one / wp.max(va + vb + vc, tiny)
    v = vb * denom
    w = vc * denom
    u = one - v - w
    r = p - (u * a + v * b + w * c)
    return 6, u, v, w, r, wp.dot(r, r)


@wp.func
def _ipc_classify_ee_f64(a0: wp.vec3d, a1: wp.vec3d, b0: wp.vec3d, b1: wp.vec3d):
    """Exact float64 segment-segment Voronoi classification matching ``surface_ipc._classify_ee``.

    Returns ``(region, s, t, r, d2)``.
    """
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
            r = r0 + s_int * da - t_int * db
            return 8, s_int, t_int, r, wp.dot(r, r)

    t_s0 = wp.clamp(ff / ee, z0, one)
    r_0 = r0 - t_s0 * db
    best_s = z0
    best_t = t_s0
    best_r = r_0
    best_d2 = wp.dot(r_0, r_0)

    t_s1 = wp.clamp((bb + ff) / ee, z0, one)
    r_1 = r0 + da - t_s1 * db
    d2_1 = wp.dot(r_1, r_1)
    if d2_1 < best_d2:
        best_d2 = d2_1
        best_s = one
        best_t = t_s1
        best_r = r_1

    s_t0 = wp.clamp(-cc / aa, z0, one)
    r_2 = r0 + s_t0 * da
    d2_2 = wp.dot(r_2, r_2)
    if d2_2 < best_d2:
        best_d2 = d2_2
        best_s = s_t0
        best_t = z0
        best_r = r_2

    s_t1 = wp.clamp((bb - cc) / aa, z0, one)
    r_3 = r0 + s_t1 * da - db
    d2_3 = wp.dot(r_3, r_3)
    if d2_3 < best_d2:
        best_d2 = d2_3
        best_s = s_t1
        best_t = one
        best_r = r_3

    s_lo = best_s <= z0
    s_hi = best_s >= one
    t_lo = best_t <= z0
    t_hi = best_t >= one
    reg = int(8)
    if s_lo and t_lo:
        reg = 0
    elif s_lo and t_hi:
        reg = 1
    elif s_hi and t_lo:
        reg = 2
    elif s_hi and t_hi:
        reg = 3
    elif s_lo and (not t_lo) and (not t_hi):
        reg = 4
    elif s_hi and (not t_lo) and (not t_hi):
        reg = 5
    elif t_lo and (not s_lo) and (not s_hi):
        reg = 6
    elif t_hi and (not s_lo) and (not s_hi):
        reg = 7
    return reg, best_s, best_t, best_r, best_d2


@wp.func
def _ipc_barrier_f64(
    d: wp.float64,
    d_hat: wp.float64,
    stiff: wp.float64,
    d_min: wp.float64,
    v0: wp.float64,
    l0: wp.float64,
    k0: wp.float64,
):
    """Exact C^2 IPC log-barrier ``(phi, dphi, d2phi)`` with C^2 quadratic continuation below ``d_min``."""
    z0 = wp.float64(0.0)
    if d >= d_hat:
        return z0, z0, z0
    if d >= d_min:
        coeff = stiff / wp.float64(3.0)
        pen = d_hat - d
        neg_log = -wp.log(d / d_hat)
        inv_d = wp.float64(1.0) / d
        phi = coeff * pen * pen * neg_log
        dphi = -coeff * (wp.float64(2.0) * pen * neg_log + pen * pen * inv_d)
        pinv = pen * inv_d
        d2phi = coeff * (wp.float64(2.0) * neg_log + wp.float64(4.0) * pinv + pinv * pinv)
        return phi, dphi, d2phi
    delta = d_min - d
    phi = v0 + l0 * delta + wp.float64(0.5) * k0 * delta * delta
    dphi = -(l0 + k0 * delta)
    return phi, dphi, k0


@wp.func
def _ipc_barrier_val_only_f64(
    d: wp.float64,
    d_hat: wp.float64,
    stiff: wp.float64,
    d_min: wp.float64,
    v0: wp.float64,
    l0: wp.float64,
    k0: wp.float64,
) -> wp.float64:
    if d >= d_hat:
        return wp.float64(0.0)
    if d >= d_min:
        pen = d_hat - d
        return (stiff / wp.float64(3.0)) * pen * pen * (-wp.log(d / d_hat))
    delta = d_min - d
    return v0 + l0 * delta + wp.float64(0.5) * k0 * delta * delta


@wp.func
def _collapse_side_to_4_f64(
    n_k: int,
    sv0: int,
    sv1: int,
    sv2: int,
    w0: wp.float64,
    w1: wp.float64,
    w2: wp.float64,
    v_body: wp.array(dtype=wp.int32),
    v_gnodes: wp.array2d(dtype=wp.int32),
    v_weights: wp.array2d(dtype=wp.float64),
    out_nodes: wp.array2d(dtype=wp.int64),
    out_weights: wp.array2d(dtype=wp.float64),
    row: int,
    col_off: int,
):
    """Collapse ``n_k in {1, 2, 3}`` surface vertices on one contact side onto 4 global node slots."""
    z0 = wp.float64(0.0)
    if int(v_body[sv0]) >= 0:
        # ABD body: all vertices on this side belong to the same 4 ABD nodes
        for a in range(4):
            out_nodes[row, col_off + a] = wp.int64(v_gnodes[sv0, a])
            w_acc = w0 * v_weights[sv0, a]
            if n_k >= 2:
                w_acc = w_acc + w1 * v_weights[sv1, a]
            if n_k >= 3:
                w_acc = w_acc + w2 * v_weights[sv2, a]
            out_weights[row, col_off + a] = w_acc
    else:
        out_nodes[row, col_off + 0] = wp.int64(v_gnodes[sv0, 0])
        out_weights[row, col_off + 0] = w0
        if n_k >= 2:
            out_nodes[row, col_off + 1] = wp.int64(v_gnodes[sv1, 0])
            out_weights[row, col_off + 1] = w1
        else:
            out_nodes[row, col_off + 1] = wp.int64(0)
            out_weights[row, col_off + 1] = z0
        if n_k >= 3:
            out_nodes[row, col_off + 2] = wp.int64(v_gnodes[sv2, 0])
            out_weights[row, col_off + 2] = w2
        else:
            out_nodes[row, col_off + 2] = wp.int64(0)
            out_weights[row, col_off + 2] = z0
        out_nodes[row, col_off + 3] = wp.int64(0)
        out_weights[row, col_off + 3] = z0


# ----------------------------------------------------------------------------------------------
# Stage 1: BVH AABB build + pure FP32/INT32 candidate collection
# ----------------------------------------------------------------------------------------------


@wp.kernel
def _ipc_build_aabbs_kernel(
    x_surf: wp.array(dtype=wp.vec3d),
    faces: wp.array2d(dtype=wp.int32),
    edges: wp.array2d(dtype=wp.int32),
    nv: int,
    nf: int,
    ne: int,
    rad: wp.float64,
    vert_lo: wp.array(dtype=wp.vec3),
    vert_hi: wp.array(dtype=wp.vec3),
    face_lo: wp.array(dtype=wp.vec3),
    face_hi: wp.array(dtype=wp.vec3),
    edge_lo: wp.array(dtype=wp.vec3),
    edge_hi: wp.array(dtype=wp.vec3),
    counters: wp.array(dtype=wp.int32),
    energy_out: wp.array(dtype=wp.float64),
):
    idx = wp.tid()
    if idx < 4:
        counters[idx] = 0
    if idx == 0:
        energy_out[0] = wp.float64(0.0)

    eps_f32 = wp.float64(1.0e-5)
    pad = rad + eps_f32

    if idx < nv:
        p = x_surf[idx]
        vert_lo[idx] = wp.vec3(wp.float32(p[0] - eps_f32), wp.float32(p[1] - eps_f32), wp.float32(p[2] - eps_f32))
        vert_hi[idx] = wp.vec3(wp.float32(p[0] + eps_f32), wp.float32(p[1] + eps_f32), wp.float32(p[2] + eps_f32))

    if idx < nf:
        i0, i1, i2 = int(faces[idx, 0]), int(faces[idx, 1]), int(faces[idx, 2])
        p0, p1, p2 = x_surf[i0], x_surf[i1], x_surf[i2]
        lo = wp.min(p0, wp.min(p1, p2))
        hi = wp.max(p0, wp.max(p1, p2))
        face_lo[idx] = wp.vec3(wp.float32(lo[0] - pad), wp.float32(lo[1] - pad), wp.float32(lo[2] - pad))
        face_hi[idx] = wp.vec3(wp.float32(hi[0] + pad), wp.float32(hi[1] + pad), wp.float32(hi[2] + pad))

    if idx < ne:
        a0, a1 = int(edges[idx, 0]), int(edges[idx, 1])
        ep0, ep1 = x_surf[a0], x_surf[a1]
        elo = wp.min(ep0, ep1)
        ehi = wp.max(ep0, ep1)
        edge_lo[idx] = wp.vec3(wp.float32(elo[0] - pad), wp.float32(elo[1] - pad), wp.float32(elo[2] - pad))
        edge_hi[idx] = wp.vec3(wp.float32(ehi[0] + pad), wp.float32(ehi[1] + pad), wp.float32(ehi[2] + pad))


@wp.kernel
def _ipc_bvh_detect_vt_kernel(
    face_bvh_id: wp.uint64,
    vert_lo: wp.array(dtype=wp.vec3),
    vert_hi: wp.array(dtype=wp.vec3),
    faces: wp.array2d(dtype=wp.int32),
    v_body: wp.array(dtype=wp.int32),
    f_body: wp.array(dtype=wp.int32),
    v_dom: wp.array(dtype=wp.int32),
    f_dom: wp.array(dtype=wp.int32),
    self_contact: int,
    max_vt: int,
    counters: wp.array(dtype=wp.int32),
    out_v: wp.array(dtype=wp.int32),
    out_f: wp.array(dtype=wp.int32),
):
    v = wp.tid()
    vb = int(v_body[v])
    vd = int(v_dom[v])
    query = wp.bvh_query_aabb(face_bvh_id, vert_lo[v], vert_hi[v])
    f = int(0)
    while wp.bvh_query_next(query, f):
        fb = int(f_body[f])
        if vb >= 0 and vb == fb:
            continue
        if self_contact == 0 and vd == int(f_dom[f]):
            continue
        t0, t1, t2 = int(faces[f, 0]), int(faces[f, 1]), int(faces[f, 2])
        if v == t0 or v == t1 or v == t2:
            continue
        slot = wp.atomic_add(counters, 0, 1)
        if slot < max_vt:
            out_v[slot] = v
            out_f[slot] = f


@wp.kernel
def _ipc_bvh_detect_ee_kernel(
    edge_bvh_id: wp.uint64,
    x_surf: wp.array(dtype=wp.vec3d),
    edges: wp.array2d(dtype=wp.int32),
    e_body: wp.array(dtype=wp.int32),
    e_dom: wp.array(dtype=wp.int32),
    self_contact: int,
    max_ee: int,
    counters: wp.array(dtype=wp.int32),
    out_ea: wp.array(dtype=wp.int32),
    out_eb: wp.array(dtype=wp.int32),
):
    ea = wp.tid()
    a0, a1 = int(edges[ea, 0]), int(edges[ea, 1])
    eba = int(e_body[ea])
    eda = int(e_dom[ea])
    p0, p1 = x_surf[a0], x_surf[a1]
    lo = wp.min(p0, p1)
    hi = wp.max(p0, p1)
    eps_f32 = wp.float64(1.0e-5)
    q_lo = wp.vec3(wp.float32(lo[0] - eps_f32), wp.float32(lo[1] - eps_f32), wp.float32(lo[2] - eps_f32))
    q_hi = wp.vec3(wp.float32(hi[0] + eps_f32), wp.float32(hi[1] + eps_f32), wp.float32(hi[2] + eps_f32))
    query = wp.bvh_query_aabb(edge_bvh_id, q_lo, q_hi)
    eb = int(0)
    while wp.bvh_query_next(query, eb):
        if eb <= ea:
            continue
        ebb = int(e_body[eb])
        if eba >= 0 and eba == ebb:
            continue
        if self_contact == 0 and eda == int(e_dom[eb]):
            continue
        b0, b1 = int(edges[eb, 0]), int(edges[eb, 1])
        if a0 == b0 or a0 == b1 or a1 == b0 or a1 == b1:
            continue
        slot = wp.atomic_add(counters, 1, 1)
        if slot < max_ee:
            out_ea[slot] = ea
            out_eb[slot] = eb


# ----------------------------------------------------------------------------------------------
# Mode B: Parallel energy-only narrowphase kernels (for Armijo line search — zero grad/hess!)
# ----------------------------------------------------------------------------------------------


@wp.kernel
def _ipc_vt_energy_only_kernel(
    x_surf: wp.array(dtype=wp.vec3d),
    faces: wp.array2d(dtype=wp.int32),
    cand_v: wp.array(dtype=wp.int32),
    cand_f: wp.array(dtype=wp.int32),
    n_cand: int,
    v_areas: wp.array(dtype=wp.float64),
    f_areas: wp.array(dtype=wp.float64),
    area_weighted: int,
    d_hat: wp.float64,
    stiff: wp.float64,
    d_min: wp.float64,
    v0: wp.float64,
    l0: wp.float64,
    k0: wp.float64,
    energy_out: wp.array(dtype=wp.float64),
):
    tid = wp.tid()
    if tid >= n_cand:
        return
    v = int(cand_v[tid])
    f = int(cand_f[tid])
    t0, t1, t2 = int(faces[f, 0]), int(faces[f, 1]), int(faces[f, 2])
    _reg, _u, _v, _w, _r, d2 = _ipc_classify_vt_f64(x_surf[v], x_surf[t0], x_surf[t1], x_surf[t2])
    if d2 >= d_hat * d_hat:
        return
    d = wp.sqrt(wp.max(d2, wp.float64(1.0e-30)))
    if d >= d_hat:
        return
    phi = _ipc_barrier_val_only_f64(d, d_hat, stiff, d_min, v0, l0, k0)
    w_a = wp.float64(1.0)
    if area_weighted != 0:
        va = v_areas[v]
        w_a = wp.where(va > wp.float64(0.0), va, f_areas[f] / wp.float64(3.0))
    wp.atomic_add(energy_out, 0, w_a * phi)


@wp.kernel
def _ipc_ee_energy_only_kernel(
    x_surf: wp.array(dtype=wp.vec3d),
    edges: wp.array2d(dtype=wp.int32),
    cand_ea: wp.array(dtype=wp.int32),
    cand_eb: wp.array(dtype=wp.int32),
    n_cand: int,
    e_lens: wp.array(dtype=wp.float64),
    area_weighted: int,
    use_mollifier: int,
    d_hat: wp.float64,
    stiff: wp.float64,
    d_min: wp.float64,
    v0: wp.float64,
    l0: wp.float64,
    k0: wp.float64,
    energy_out: wp.array(dtype=wp.float64),
):
    tid = wp.tid()
    if tid >= n_cand:
        return
    ea = int(cand_ea[tid])
    eb = int(cand_eb[tid])
    a0, a1 = int(edges[ea, 0]), int(edges[ea, 1])
    b0, b1 = int(edges[eb, 0]), int(edges[eb, 1])
    pa0, pa1, pb0, pb1 = x_surf[a0], x_surf[a1], x_surf[b0], x_surf[b1]
    _reg, _s, _t, _r, d2 = _ipc_classify_ee_f64(pa0, pa1, pb0, pb1)
    if d2 >= d_hat * d_hat:
        return
    d = wp.sqrt(wp.max(d2, wp.float64(1.0e-30)))
    if d >= d_hat:
        return
    phi = _ipc_barrier_val_only_f64(d, d_hat, stiff, d_min, v0, l0, k0)
    ela = e_lens[ea]
    elb = e_lens[eb]
    w_a = wp.float64(1.0)
    if area_weighted != 0:
        w_a = wp.float64(0.5) * (ela + elb) * d_hat
    m_val = wp.float64(1.0)
    if use_mollifier != 0:
        ex = wp.float64(1.0e-3) * (ela * ela) * (elb * elb)
        if ex > wp.float64(0.0):
            cr = wp.cross(pa1 - pa0, pb1 - pb0)
            c = wp.dot(cr, cr)
            if c < ex:
                ratio = c / ex
                m_val = -ratio * ratio + wp.float64(2.0) * ratio
    wp.atomic_add(energy_out, 0, w_a * m_val * phi)


# ----------------------------------------------------------------------------------------------
# Mode C: Active filter + exact 12-grad / 12x12 Schur-complement Hessian + SPD proj + scatter
# ----------------------------------------------------------------------------------------------


@wp.kernel
def _ipc_vt_active_filter_kernel(
    x_surf: wp.array(dtype=wp.vec3d),
    faces: wp.array2d(dtype=wp.int32),
    cand_v: wp.array(dtype=wp.int32),
    cand_f: wp.array(dtype=wp.int32),
    n_cand: int,
    v_areas: wp.array(dtype=wp.float64),
    f_areas: wp.array(dtype=wp.float64),
    area_weighted: int,
    d_hat: wp.float64,
    max_act: int,
    counters: wp.array(dtype=wp.int32),
    out_sv: wp.array2d(dtype=wp.int32),
    out_reg: wp.array(dtype=wp.int32),
    out_bary: wp.array2d(dtype=wp.float64),
    out_r: wp.array(dtype=wp.vec3d),
    out_d: wp.array(dtype=wp.float64),
    out_w: wp.array(dtype=wp.float64),
):
    tid = wp.tid()
    if tid >= n_cand:
        return
    v = int(cand_v[tid])
    f = int(cand_f[tid])
    t0, t1, t2 = int(faces[f, 0]), int(faces[f, 1]), int(faces[f, 2])
    reg, u, vb, wb, r, d2 = _ipc_classify_vt_f64(x_surf[v], x_surf[t0], x_surf[t1], x_surf[t2])
    if d2 >= d_hat * d_hat:
        return
    d = wp.sqrt(wp.max(d2, wp.float64(1.0e-30)))
    if d >= d_hat:
        return
    slot = wp.atomic_add(counters, 2, 1)
    if slot < max_act:
        out_sv[slot, 0] = v
        out_sv[slot, 1] = t0
        out_sv[slot, 2] = t1
        out_sv[slot, 3] = t2
        out_reg[slot] = reg
        out_bary[slot, 0] = u
        out_bary[slot, 1] = vb
        out_bary[slot, 2] = wb
        out_r[slot] = r
        out_d[slot] = d
        w_a = wp.float64(1.0)
        if area_weighted != 0:
            va = v_areas[v]
            w_a = wp.where(va > wp.float64(0.0), va, f_areas[f] / wp.float64(3.0))
        out_w[slot] = w_a


@wp.kernel
def _ipc_ee_active_filter_kernel(
    x_surf: wp.array(dtype=wp.vec3d),
    edges: wp.array2d(dtype=wp.int32),
    cand_ea: wp.array(dtype=wp.int32),
    cand_eb: wp.array(dtype=wp.int32),
    n_cand: int,
    e_lens: wp.array(dtype=wp.float64),
    area_weighted: int,
    d_hat: wp.float64,
    max_act: int,
    counters: wp.array(dtype=wp.int32),
    out_sv: wp.array2d(dtype=wp.int32),
    out_reg: wp.array(dtype=wp.int32),
    out_st: wp.array2d(dtype=wp.float64),
    out_r: wp.array(dtype=wp.vec3d),
    out_d: wp.array(dtype=wp.float64),
    out_w: wp.array(dtype=wp.float64),
    out_ex: wp.array(dtype=wp.float64),
):
    tid = wp.tid()
    if tid >= n_cand:
        return
    ea = int(cand_ea[tid])
    eb = int(cand_eb[tid])
    a0, a1 = int(edges[ea, 0]), int(edges[ea, 1])
    b0, b1 = int(edges[eb, 0]), int(edges[eb, 1])
    reg, sp, tp, r, d2 = _ipc_classify_ee_f64(x_surf[a0], x_surf[a1], x_surf[b0], x_surf[b1])
    if d2 >= d_hat * d_hat:
        return
    d = wp.sqrt(wp.max(d2, wp.float64(1.0e-30)))
    if d >= d_hat:
        return
    slot = wp.atomic_add(counters, 3, 1)
    if slot < max_act:
        out_sv[slot, 0] = a0
        out_sv[slot, 1] = a1
        out_sv[slot, 2] = b0
        out_sv[slot, 3] = b1
        out_reg[slot] = reg
        out_st[slot, 0] = sp
        out_st[slot, 1] = tp
        out_r[slot] = r
        out_d[slot] = d
        ela = e_lens[ea]
        elb = e_lens[eb]
        w_a = wp.float64(1.0)
        if area_weighted != 0:
            w_a = wp.float64(0.5) * (ela + elb) * d_hat
        out_w[slot] = w_a
        out_ex[slot] = wp.float64(1.0e-3) * (ela * ela) * (elb * elb)


@wp.func
def _write_schur_grad_hess_12(
    m: int,
    r: wp.vec3d,
    w0: wp.float64,
    w1: wp.float64,
    w2: wp.float64,
    w3: wp.float64,
    n_param: int,
    v1_0: wp.float64,
    v1_1: wp.float64,
    v1_2: wp.float64,
    v1_3: wp.float64,
    d1: wp.vec3d,
    v2_0: wp.float64,
    v2_1: wp.float64,
    v2_2: wp.float64,
    v2_3: wp.float64,
    d2_vec: wp.vec3d,
    psi1: wp.float64,
    psi2: wp.float64,
    w_scale: wp.float64,
    want_h: int,
    grad_out: wp.array2d(dtype=wp.float64),
    hess_out: wp.array3d(dtype=wp.float64),
):
    """Write exact ``w_scale * (psi1 * grad_s)`` and ``w_scale * (psi2 * grad_s grad_s^T + psi1 * hess_s)``."""
    z0 = wp.float64(0.0)
    two = wp.float64(2.0)

    # Store w, v1, v2 in tiny vec4d registers
    wv = wp.vec4d(w0, w1, w2, w3)
    v1v = wp.vec4d(v1_0, v1_1, v1_2, v1_3)
    v2v = wp.vec4d(v2_0, v2_1, v2_2, v2_3)

    # grad_s[3*c + k] = 2 * w[c] * r[k]
    c_g = w_scale * psi1 * two
    for c in range(4):
        wc = wv[c]
        grad_out[m, 3 * c + 0] = c_g * wc * r[0]
        grad_out[m, 3 * c + 1] = c_g * wc * r[1]
        grad_out[m, 3 * c + 2] = c_g * wc * r[2]

    if want_h == 0:
        return

    # Precompute Schur metric factors
    inv_g11 = z0
    inv_det = z0
    g11 = z0
    g22 = z0
    g12 = z0
    if n_param == 1:
        g11 = wp.max(wp.dot(d1, d1), wp.float64(1.0e-30))
        inv_g11 = two / g11
    elif n_param == 2:
        g11 = wp.dot(d1, d1)
        g22 = wp.dot(d2_vec, d2_vec)
        g12 = wp.dot(d1, d2_vec)
        det = wp.max(g11 * g22 - g12 * g12, wp.float64(1.0e-30))
        inv_det = two / det

    c_p1 = w_scale * psi1
    c_p2 = w_scale * psi2 * wp.float64(4.0)  # factor 4 from (2 * w * r)^2

    for ci in range(4):
        wi = wv[ci]
        v1i = v1v[ci]
        v2i = v2v[ci]
        a1i = wi * d1 - v1i * r
        a2i = wi * d2_vec - v2i * r
        for cj in range(ci, 4):
            wj = wv[cj]
            v1j = v1v[cj]
            v2j = v2v[cj]
            a1j = wj * d1 - v1j * r
            a2j = wj * d2_vec - v2j * r
            ww_ij = wi * wj
            for ki in range(3):
                ri = r[ki]
                a1ik = a1i[ki]
                a2ik = a2i[ki]
                idx_i = 3 * ci + ki
                for kj in range(3):
                    idx_j = 3 * cj + kj
                    if idx_j < idx_i:
                        continue
                    rj = r[kj]
                    # hess_s = 2 * wi * wj * delta(ki, kj) - schur
                    hs = z0
                    if ki == kj:
                        hs = two * ww_ij
                    if n_param == 1:
                        hs = hs - inv_g11 * a1ik * a1j[kj]
                    elif n_param == 2:
                        a1jk = a1j[kj]
                        a2jk = a2j[kj]
                        hs = hs - inv_det * (
                            g22 * a1ik * a1jk
                            - g12 * (a1ik * a2jk + a2ik * a1jk)
                            + g11 * a2ik * a2jk
                        )
                    h_val = c_p2 * ww_ij * ri * rj + c_p1 * hs
                    hess_out[m, idx_i, idx_j] = h_val
                    hess_out[m, idx_j, idx_i] = h_val


@wp.kernel
def _ipc_vt_grad_hess_kernel(
    x_surf: wp.array(dtype=wp.vec3d),
    act_sv: wp.array2d(dtype=wp.int32),
    act_reg: wp.array(dtype=wp.int32),
    act_bary: wp.array2d(dtype=wp.float64),
    act_r: wp.array(dtype=wp.vec3d),
    act_d: wp.array(dtype=wp.float64),
    act_w: wp.array(dtype=wp.float64),
    n_act: int,
    d_hat: wp.float64,
    stiff: wp.float64,
    d_min: wp.float64,
    v0: wp.float64,
    l0: wp.float64,
    k0: wp.float64,
    want_h: int,
    want_cp: int,
    v_body: wp.array(dtype=wp.int32),
    v_gnodes: wp.array2d(dtype=wp.int32),
    v_weights: wp.array2d(dtype=wp.float64),
    energy_out: wp.array(dtype=wp.float64),
    g_st_out: wp.array2d(dtype=wp.float64),
    h_st_out: wp.array3d(dtype=wp.float64),
    cp_nodes: wp.array2d(dtype=wp.int64),
    cp_weights: wp.array2d(dtype=wp.float64),
    cp_k33: wp.array3d(dtype=wp.float64),
    cp_valid: wp.array(dtype=wp.int32),
):
    m = wp.tid()
    if m >= n_act:
        return
    z0 = wp.float64(0.0)
    one = wp.float64(1.0)

    sv0 = int(act_sv[m, 0])
    sv1 = int(act_sv[m, 1])
    sv2 = int(act_sv[m, 2])
    sv3 = int(act_sv[m, 3])
    reg = int(act_reg[m])
    u = act_bary[m, 0]
    vb = act_bary[m, 1]
    wb = act_bary[m, 2]
    r = act_r[m]
    d = act_d[m]
    w_a = act_w[m]

    phi, dphi, d2phi = _ipc_barrier_f64(d, d_hat, stiff, d_min, v0, l0, k0)
    wp.atomic_add(energy_out, 0, w_a * phi)

    psi1 = dphi / (wp.float64(2.0) * d)
    psi2 = (d2phi - dphi / d) / (wp.float64(4.0) * d * d)

    n_param = int(0)
    v1_0, v1_1, v1_2, v1_3 = z0, z0, z0, z0
    v2_0, v2_1, v2_2, v2_3 = z0, z0, z0, z0
    d1 = wp.vec3d(z0, z0, z0)
    d2_vec = wp.vec3d(z0, z0, z0)

    if reg == 3:
        n_param = 1
        v1_1 = one
        v1_2 = -one
        d1 = x_surf[sv2] - x_surf[sv1]
    elif reg == 4:
        n_param = 1
        v1_1 = one
        v1_3 = -one
        d1 = x_surf[sv3] - x_surf[sv1]
    elif reg == 5:
        n_param = 1
        v1_2 = one
        v1_3 = -one
        d1 = x_surf[sv3] - x_surf[sv2]
    elif reg == 6:
        n_param = 2
        v1_1 = one
        v1_2 = -one
        v2_1 = one
        v2_3 = -one
        d1 = x_surf[sv2] - x_surf[sv1]
        d2_vec = x_surf[sv3] - x_surf[sv1]

    _write_schur_grad_hess_12(
        m, r, one, -u, -vb, -wb,
        n_param, v1_0, v1_1, v1_2, v1_3, d1, v2_0, v2_1, v2_2, v2_3, d2_vec,
        psi1, psi2, w_a, want_h, g_st_out, h_st_out,
    )

    if want_cp != 0:
        if d > wp.float64(1.0e-12):
            cp_valid[m] = 1
            k_n = wp.max(w_a * d2phi, z0)
            n_hat = r / d
            for ki in range(3):
                for kj in range(3):
                    cp_k33[m, ki, kj] = k_n * n_hat[ki] * n_hat[kj]
            _collapse_side_to_4_f64(1, sv0, 0, 0, one, z0, z0, v_body, v_gnodes, v_weights, cp_nodes, cp_weights, m, 0)
            _collapse_side_to_4_f64(3, sv1, sv2, sv3, -u, -vb, -wb, v_body, v_gnodes, v_weights, cp_nodes, cp_weights, m, 4)
        else:
            cp_valid[m] = 0


@wp.kernel
def _ipc_ee_grad_hess_kernel(
    x_surf: wp.array(dtype=wp.vec3d),
    act_sv: wp.array2d(dtype=wp.int32),
    act_reg: wp.array(dtype=wp.int32),
    act_st: wp.array2d(dtype=wp.float64),
    act_r: wp.array(dtype=wp.vec3d),
    act_d: wp.array(dtype=wp.float64),
    act_w: wp.array(dtype=wp.float64),
    act_ex: wp.array(dtype=wp.float64),
    n_act: int,
    use_mollifier: int,
    d_hat: wp.float64,
    stiff: wp.float64,
    d_min: wp.float64,
    v0: wp.float64,
    l0: wp.float64,
    k0: wp.float64,
    want_h: int,
    want_cp: int,
    cp_offset: int,
    v_body: wp.array(dtype=wp.int32),
    v_gnodes: wp.array2d(dtype=wp.int32),
    v_weights: wp.array2d(dtype=wp.float64),
    energy_out: wp.array(dtype=wp.float64),
    g_st_out: wp.array2d(dtype=wp.float64),
    h_st_out: wp.array3d(dtype=wp.float64),
    cp_nodes: wp.array2d(dtype=wp.int64),
    cp_weights: wp.array2d(dtype=wp.float64),
    cp_k33: wp.array3d(dtype=wp.float64),
    cp_valid: wp.array(dtype=wp.int32),
):
    m = wp.tid()
    if m >= n_act:
        return
    z0 = wp.float64(0.0)
    one = wp.float64(1.0)
    two = wp.float64(2.0)

    sv0 = int(act_sv[m, 0])
    sv1 = int(act_sv[m, 1])
    sv2 = int(act_sv[m, 2])
    sv3 = int(act_sv[m, 3])
    reg = int(act_reg[m])
    sp = act_st[m, 0]
    tp = act_st[m, 1]
    r = act_r[m]
    d = act_d[m]
    w_a = act_w[m]
    ex = act_ex[m]

    phi, dphi, d2phi = _ipc_barrier_f64(d, d_hat, stiff, d_min, v0, l0, k0)
    psi1 = dphi / (two * d)
    psi2 = (d2phi - dphi / d) / (wp.float64(4.0) * d * d)

    pa0, pa1, pb0, pb1 = x_surf[sv0], x_surf[sv1], x_surf[sv2], x_surf[sv3]
    ea = pa1 - pa0
    eb = pb1 - pb0

    m_val = one
    moll_act = int(0)
    dm_dc = z0
    d2m_dc2 = z0
    if use_mollifier != 0 and ex > z0:
        cr = wp.cross(ea, eb)
        c_val = wp.dot(cr, cr)
        if c_val < ex:
            moll_act = 1
            ratio = c_val / ex
            m_val = -ratio * ratio + two * ratio
            dm_dc = (two / ex) * (one - ratio)
            d2m_dc2 = -two / (ex * ex)

    wp.atomic_add(energy_out, 0, w_a * m_val * phi)

    n_param = int(0)
    v1_0, v1_1, v1_2, v1_3 = z0, z0, z0, z0
    v2_0, v2_1, v2_2, v2_3 = z0, z0, z0, z0
    d1 = wp.vec3d(z0, z0, z0)
    d2_vec = wp.vec3d(z0, z0, z0)
    if reg == 4 or reg == 5:
        n_param = 1
        v1_2 = one
        v1_3 = -one
        d1 = eb
    elif reg == 6 or reg == 7:
        n_param = 1
        v1_0 = -one
        v1_1 = one
        d1 = pa0 - pa1
    elif reg == 8:
        n_param = 2
        v1_0 = -one
        v1_1 = one
        v2_2 = one
        v2_3 = -one
        d1 = pa0 - pa1
        d2_vec = eb

    # First write w_a * m_val * g_phi and w_a * m_val * h_phi
    _write_schur_grad_hess_12(
        m, r, one - sp, sp, -(one - tp), -tp,
        n_param, v1_0, v1_1, v1_2, v1_3, d1, v2_0, v2_1, v2_2, v2_3, d2_vec,
        psi1, psi2, w_a * m_val, want_h, g_st_out, h_st_out,
    )

    # If parallel-edge mollifier is active, add exact gradient & Hessian cross/mollifier terms!
    if moll_act != 0:
        aa = wp.dot(ea, ea)
        bb = wp.dot(eb, eb)
        dd = wp.dot(ea, eb)
        g_ea = two * (bb * ea - dd * eb)
        g_eb = two * (aa * eb - dd * ea)
        # g_m = dm_dc * (-g_ea, g_ea, -g_eb, g_eb)
        # g_phi[3*c+k] = (2 * psi1) * w_c * r[k]
        wv = wp.vec4d(one - sp, sp, -(one - tp), -tp)
        g_c_vec = wp.mat44d(z0)  # store 4 rows x 3 cols in first 3 columns
        for k in range(3):
            g_c_vec[0, k] = -g_ea[k]
            g_c_vec[1, k] = g_ea[k]
            g_c_vec[2, k] = -g_eb[k]
            g_c_vec[3, k] = g_eb[k]

        for c in range(4):
            for k in range(3):
                g_m_ck = dm_dc * g_c_vec[c, k]
                g_st_out[m, 3 * c + k] = g_st_out[m, 3 * c + k] + w_a * phi * g_m_ck

        if want_h != 0:
            # Add w_a * (g_m g_phi^T + g_phi g_m^T + phi * (d2m_dc2 * g_c g_c^T + dm_dc * H_c))
            # Signs for H_c pullback: (a0, a1) = (-1, +1), (b0, b1) = (-1, +1)
            sa = wp.vec4d(-one, one, -one, one)
            for ci in range(4):
                is_ai = ci < 2
                wi = wv[ci]
                si = sa[ci]
                for cj in range(ci, 4):
                    is_aj = cj < 2
                    wj = wv[cj]
                    sj = sa[cj]
                    ss = si * sj
                    for ki in range(3):
                        idx_i = 3 * ci + ki
                        gc_i = g_c_vec[ci, ki]
                        gm_i = dm_dc * gc_i
                        gphi_i = two * psi1 * wi * r[ki]
                        for kj in range(3):
                            idx_j = 3 * cj + kj
                            if idx_j < idx_i:
                                continue
                            gc_j = g_c_vec[cj, kj]
                            gm_j = dm_dc * gc_j
                            gphi_j = two * psi1 * wj * r[kj]
                            # H_c block (ci, ki; cj, kj)
                            hc = z0
                            if is_ai and is_aj:
                                hc = two * (wp.where(ki == kj, bb, z0) - eb[ki] * eb[kj])
                            elif (not is_ai) and (not is_aj):
                                hc = two * (wp.where(ki == kj, aa, z0) - ea[ki] * ea[kj])
                            elif is_ai and (not is_aj):
                                hc = two * (
                                    two * ea[ki] * eb[kj]
                                    - eb[ki] * ea[kj]
                                    - wp.where(ki == kj, dd, z0)
                                )
                            else:
                                # transpose of h_ab
                                hc = two * (
                                    two * ea[kj] * eb[ki]
                                    - eb[kj] * ea[ki]
                                    - wp.where(ki == kj, dd, z0)
                                )
                            hm_ij = d2m_dc2 * gc_i * gc_j + dm_dc * ss * hc
                            add_val = w_a * (gm_i * gphi_j + gphi_i * gm_j + phi * hm_ij)
                            h_st_out[m, idx_i, idx_j] = h_st_out[m, idx_i, idx_j] + add_val
                            if idx_i != idx_j:
                                h_st_out[m, idx_j, idx_i] = h_st_out[m, idx_j, idx_i] + add_val

    if want_cp != 0:
        row = cp_offset + m
        if d > wp.float64(1.0e-12):
            cp_valid[row] = 1
            k_n = wp.max(w_a * m_val * d2phi, z0)
            n_hat = r / d
            for ki in range(3):
                for kj in range(3):
                    cp_k33[row, ki, kj] = k_n * n_hat[ki] * n_hat[kj]
            _collapse_side_to_4_f64(2, sv0, sv1, 0, one - sp, sp, z0, v_body, v_gnodes, v_weights, cp_nodes, cp_weights, row, 0)
            _collapse_side_to_4_f64(2, sv2, sv3, 0, -(one - tp), -tp, z0, v_body, v_gnodes, v_weights, cp_nodes, cp_weights, row, 4)
        else:
            cp_valid[row] = 0


@wp.kernel
def _ipc_spd_project_12x12_kernel(
    mat_in: wp.array3d(dtype=wp.float64),
    n_mat: int,
    spd_eps: wp.float64,
    work_a: wp.array3d(dtype=wp.float64),  # (12, 12, M) coalesced SoA
    work_v: wp.array3d(dtype=wp.float64),  # (12, 12, M) coalesced SoA
    mat_out: wp.array3d(dtype=wp.float64),
):
    """Zero-cuSOLVER O(3)-equivariant 12x12 PSD/SPD projection (coalesced SoA Cholesky + cyclic Jacobi)."""
    b = wp.tid()
    if b >= n_mat:
        return
    z0 = wp.float64(0.0)
    one = wp.float64(1.0)
    max_abs = z0
    tr_abs = z0
    for i in range(12):
        for j in range(12):
            v = wp.float64(0.5) * (mat_in[b, i, j] + mat_in[b, j, i])
            work_a[i, j, b] = v
            av = wp.abs(v)
            if av > max_abs:
                max_abs = av
            if i == j:
                tr_abs = tr_abs + av

    zero_tol = wp.max(wp.float64(1.0e-22), wp.float64(1.0e-12) * tr_abs)
    if max_abs <= zero_tol and spd_eps <= z0:
        for i in range(12):
            for j in range(12):
                mat_out[b, i, j] = z0
        return

    if spd_eps <= z0:
        eps_psd = wp.max(wp.float64(1.0e-11) * (tr_abs / wp.float64(12.0)), wp.float64(1.0e-14))
        psd_ok = int(1)
        for i in range(12):
            if psd_ok == 0:
                break
            for j in range(i + 1):
                s = work_a[i, j, b]
                if i == j:
                    s = s + eps_psd
                for k in range(j):
                    s = s - work_v[i, k, b] * work_v[j, k, b]
                if i == j:
                    if s <= z0:
                        psd_ok = 0
                        break
                    work_v[i, i, b] = wp.sqrt(s)
                else:
                    work_v[i, j, b] = s / work_v[j, j, b]
        if psd_ok != 0:
            for i in range(12):
                for j in range(12):
                    mat_out[b, i, j] = work_a[i, j, b]
            return

    inv_sc = one / wp.max(max_abs, wp.float64(1.0e-30))
    for i in range(12):
        for j in range(12):
            work_a[i, j, b] = work_a[i, j, b] * inv_sc
            work_v[i, j, b] = wp.where(i == j, one, z0)

    for _sweep in range(16):
        max_off = z0
        for p in range(11):
            for q in range(p + 1, 12):
                apq = work_a[p, q, b]
                a_abs = wp.abs(apq)
                if a_abs > max_off:
                    max_off = a_abs
                if a_abs <= wp.float64(1.0e-13):
                    continue
                app = work_a[p, p, b]
                aqq = work_a[q, q, b]
                tau = (aqq - app) / (wp.float64(2.0) * apq)
                t = wp.where(
                    tau >= z0,
                    one / (tau + wp.sqrt(one + tau * tau)),
                    -one / (-tau + wp.sqrt(one + tau * tau)),
                )
                c = one / wp.sqrt(one + t * t)
                s = t * c
                work_a[p, p, b] = app - t * apq
                work_a[q, q, b] = aqq + t * apq
                work_a[p, q, b] = z0
                work_a[q, p, b] = z0
                for r in range(12):
                    if r != p and r != q:
                        arp = work_a[r, p, b]
                        arq = work_a[r, q, b]
                        np_v = c * arp - s * arq
                        nq_v = s * arp + c * arq
                        work_a[r, p, b] = np_v
                        work_a[p, r, b] = np_v
                        work_a[r, q, b] = nq_v
                        work_a[q, r, b] = nq_v
                    vrp = work_v[r, p, b]
                    vrq = work_v[r, q, b]
                    work_v[r, p, b] = c * vrp - s * vrq
                    work_v[r, q, b] = s * vrp + c * vrq
        if max_off <= wp.float64(1.0e-12):
            break

    for i in range(12):
        for j in range(i, 12):
            acc = z0
            for k in range(12):
                ev = wp.max(work_a[k, k, b] * max_abs, spd_eps)
                acc = acc + ev * work_v[i, k, b] * work_v[j, k, b]
            mat_out[b, i, j] = acc
            mat_out[b, j, i] = acc


@wp.kernel
def _ipc_spd_project_12x12_f32_kernel(
    mat_in: wp.array3d(dtype=wp.float64),
    n_mat: int,
    spd_eps: wp.float64,
    work_a32: wp.array3d(dtype=wp.float32),  # (12, 12, M) coalesced SoA
    work_v32: wp.array3d(dtype=wp.float32),  # (12, 12, M) coalesced SoA
    mat_out: wp.array3d(dtype=wp.float64),
):
    """Fast coalesced SoA FP32-normalized 12x12 cyclic Jacobi PSD projection."""
    b = wp.tid()
    if b >= n_mat:
        return
    z0 = wp.float64(0.0)
    max_abs = z0
    for i in range(12):
        for j in range(i, 12):
            v = wp.float64(0.5) * (mat_in[b, i, j] + mat_in[b, j, i])
            av = wp.abs(v)
            if av > max_abs:
                max_abs = av

    if max_abs <= wp.float64(1.0e-22) and spd_eps <= z0:
        for i in range(12):
            for j in range(12):
                mat_out[b, i, j] = z0
        return

    inv_sc = wp.float64(1.0) / wp.max(max_abs, wp.float64(1.0e-30))
    for i in range(12):
        for j in range(12):
            v = wp.float64(0.5) * (mat_in[b, i, j] + mat_in[b, j, i]) * inv_sc
            work_a32[i, j, b] = wp.float32(v)
            work_v32[i, j, b] = wp.where(i == j, float(1.0), float(0.0))

    for _sweep in range(10):
        max_off = float(0.0)
        for p in range(11):
            for q in range(p + 1, 12):
                apq = work_a32[p, q, b]
                a_abs = wp.abs(apq)
                if a_abs > max_off:
                    max_off = a_abs
                if a_abs <= 1.0e-6:
                    continue
                app = work_a32[p, p, b]
                aqq = work_a32[q, q, b]
                tau = (aqq - app) / (2.0 * apq)
                t = wp.where(
                    tau >= 0.0,
                    1.0 / (tau + wp.sqrt(1.0 + tau * tau)),
                    -1.0 / (-tau + wp.sqrt(1.0 + tau * tau)),
                )
                c = 1.0 / wp.sqrt(1.0 + t * t)
                s = t * c
                work_a32[p, p, b] = app - t * apq
                work_a32[q, q, b] = aqq + t * apq
                work_a32[p, q, b] = 0.0
                work_a32[q, p, b] = 0.0
                for r in range(12):
                    if r != p and r != q:
                        arp = work_a32[r, p, b]
                        arq = work_a32[r, q, b]
                        np_v = c * arp - s * arq
                        nq_v = s * arp + c * arq
                        work_a32[r, p, b] = np_v
                        work_a32[p, r, b] = np_v
                        work_a32[r, q, b] = nq_v
                        work_a32[q, r, b] = nq_v
                    vrp = work_v32[r, p, b]
                    vrq = work_v32[r, q, b]
                    work_v32[r, p, b] = c * vrp - s * vrq
                    work_v32[r, q, b] = s * vrp + c * vrq
        if max_off <= 1.0e-5:
            break

    eps_norm = float(spd_eps * inv_sc)
    for i in range(12):
        for j in range(i, 12):
            acc = float(0.0)
            for k in range(12):
                ev = wp.max(work_a32[k, k, b], eps_norm)
                acc = acc + ev * work_v32[i, k, b] * work_v32[j, k, b]
            val = wp.float64(acc) * max_abs
            mat_out[b, i, j] = val
            mat_out[b, j, i] = val


@wp.kernel
def _ipc_scatter_stencils_kernel(
    act_sv: wp.array2d(dtype=wp.int32),
    g_st: wp.array2d(dtype=wp.float64),
    h_st: wp.array3d(dtype=wp.float64),
    n_act: int,
    want_grad: int,
    want_hess: int,
    has_abd_h12: int,
    v_body: wp.array(dtype=wp.int32),
    v_gnodes: wp.array2d(dtype=wp.int32),
    v_weights: wp.array2d(dtype=wp.float64),
    grad_out: wp.array2d(dtype=wp.float64),
    hess6_out: wp.array2d(dtype=wp.float64),
    abd_hess12_out: wp.array3d(dtype=wp.float64),
    edge_out: wp.array2d(dtype=wp.int64),
    edge_offset: int,
):
    """Fused stencil pullback to global grad, hess6 (deformable), abd_hess12, and active contact edges."""
    m = wp.tid()
    if m >= n_act:
        return
    z0 = wp.float64(0.0)

    sv0 = int(act_sv[m, 0])
    sv1 = int(act_sv[m, 1])
    sv2 = int(act_sv[m, 2])
    sv3 = int(act_sv[m, 3])
    sv_arr = wp.vec4i(sv0, sv1, sv2, sv3)
    b_arr = wp.vec4i(int(v_body[sv0]), int(v_body[sv1]), int(v_body[sv2]), int(v_body[sv3]))

    # Active contact edges: (0,1), (0,2), (0,3), (1,2), (1,3) -> 5 slots per stencil
    e_base = edge_offset + 5 * m
    gn0 = int(v_gnodes[sv0, 0])
    gn1 = int(v_gnodes[sv1, 0])
    gn2 = int(v_gnodes[sv2, 0])
    gn3 = int(v_gnodes[sv3, 0])
    edge_out[e_base + 0, 0] = wp.int64(gn0)
    edge_out[e_base + 0, 1] = wp.int64(gn1)
    edge_out[e_base + 1, 0] = wp.int64(gn0)
    edge_out[e_base + 1, 1] = wp.int64(gn2)
    edge_out[e_base + 2, 0] = wp.int64(gn0)
    edge_out[e_base + 2, 1] = wp.int64(gn3)
    edge_out[e_base + 3, 0] = wp.int64(gn1)
    edge_out[e_base + 3, 1] = wp.int64(gn2)
    edge_out[e_base + 4, 0] = wp.int64(gn1)
    edge_out[e_base + 4, 1] = wp.int64(gn3)

    if want_grad != 0:
        for c in range(4):
            sv = sv_arr[c]
            gx = g_st[m, 3 * c + 0]
            gy = g_st[m, 3 * c + 1]
            gz = g_st[m, 3 * c + 2]
            if b_arr[c] >= 0:
                for a in range(4):
                    wa = v_weights[sv, a]
                    if wa != z0:
                        gn = int(v_gnodes[sv, a])
                        wp.atomic_add(grad_out, gn, 0, wa * gx)
                        wp.atomic_add(grad_out, gn, 1, wa * gy)
                        wp.atomic_add(grad_out, gn, 2, wa * gz)
            else:
                gn = int(v_gnodes[sv, 0])
                wp.atomic_add(grad_out, gn, 0, gx)
                wp.atomic_add(grad_out, gn, 1, gy)
                wp.atomic_add(grad_out, gn, 2, gz)

    if want_hess == 0:
        return

    # Scatter deformable 3x3 diagonal blocks into hess6_out
    for c in range(4):
        if b_arr[c] < 0:
            gn = int(v_gnodes[sv_arr[c], 0])
            i0 = 3 * c
            wp.atomic_add(hess6_out, gn, 0, h_st[m, i0 + 0, i0 + 0])
            wp.atomic_add(hess6_out, gn, 1, h_st[m, i0 + 1, i0 + 1])
            wp.atomic_add(hess6_out, gn, 2, h_st[m, i0 + 2, i0 + 2])
            wp.atomic_add(hess6_out, gn, 3, h_st[m, i0 + 0, i0 + 1])
            wp.atomic_add(hess6_out, gn, 4, h_st[m, i0 + 0, i0 + 2])
            wp.atomic_add(hess6_out, gn, 5, h_st[m, i0 + 1, i0 + 2])

    # Scatter full 12x12 ABD contact torque Hessian blocks (including intra-body cross-vertex terms!)
    if has_abd_h12 != 0:
        for c in range(4):
            bc = b_arr[c]
            if bc < 0:
                continue
            svc = sv_arr[c]
            for cp in range(4):
                if b_arr[cp] != bc:
                    continue
                svcp = sv_arr[cp]
                ic0 = 3 * c
                icp0 = 3 * cp
                for a in range(4):
                    wa = v_weights[svc, a]
                    if wa == z0:
                        continue
                    for ap in range(4):
                        wap = v_weights[svcp, ap]
                        ww = wa * wap
                        if ww == z0:
                            continue
                        r0 = 3 * a
                        c0 = 3 * ap
                        for ki in range(3):
                            for kj in range(3):
                                wp.atomic_add(
                                    abd_hess12_out, bc, r0 + ki, c0 + kj, ww * h_st[m, ic0 + ki, icp0 + kj]
                                )


# ----------------------------------------------------------------------------------------------
# Fused C^2 Smooth Coulomb Friction Kernel (Energy + Grad + Direct Scatter + ContactPack!)
# ----------------------------------------------------------------------------------------------


@wp.kernel
def _ipc_friction_eval_scatter_kernel(
    disp_surf: wp.array(dtype=wp.vec3d),
    sv_f: wp.array2d(dtype=wp.int64),
    w_f: wp.array2d(dtype=wp.float64),
    n_f: wp.array(dtype=wp.vec3d),
    load_f: wp.array(dtype=wp.float64),
    n_fric: int,
    is_vt: int,
    mu: wp.float64,
    eps_u: wp.float64,
    want_grad: int,
    want_hess: int,
    has_abd_h12: int,
    want_cp: int,
    cp_offset: int,
    edge_offset: int,
    v_body: wp.array(dtype=wp.int32),
    v_gnodes: wp.array2d(dtype=wp.int32),
    v_weights: wp.array2d(dtype=wp.float64),
    energy_out: wp.array(dtype=wp.float64),
    grad_out: wp.array2d(dtype=wp.float64),
    hess6_out: wp.array2d(dtype=wp.float64),
    abd_hess12_out: wp.array3d(dtype=wp.float64),
    edge_out: wp.array2d(dtype=wp.int64),
    cp_nodes: wp.array2d(dtype=wp.int64),
    cp_weights: wp.array2d(dtype=wp.float64),
    cp_k33: wp.array3d(dtype=wp.float64),
    cp_valid: wp.array(dtype=wp.int32),
):
    """Evaluate smooth C^2 Coulomb friction and scatter directly (zero 12x12 scratch allocation!)."""
    m = wp.tid()
    if m >= n_fric:
        return
    z0 = wp.float64(0.0)
    one = wp.float64(1.0)
    two = wp.float64(2.0)

    sv0 = int(sv_f[m, 0])
    sv1 = int(sv_f[m, 1])
    sv2 = int(sv_f[m, 2])
    sv3 = int(sv_f[m, 3])
    sv_arr = wp.vec4i(sv0, sv1, sv2, sv3)
    w0 = w_f[m, 0]
    w1 = w_f[m, 1]
    w2 = w_f[m, 2]
    w3 = w_f[m, 3]
    wv = wp.vec4d(w0, w1, w2, w3)

    du = w0 * disp_surf[sv0] + w1 * disp_surf[sv1] + w2 * disp_surf[sv2] + w3 * disp_surf[sv3]
    n_vec = n_f[m]
    u_t = du - wp.dot(du, n_vec) * n_vec
    f_lim = mu * load_f[m]
    eps = wp.max(eps_u, wp.float64(1.0e-12))

    xi2 = wp.dot(u_t, u_t)
    pos = xi2 > wp.float64(1.0e-30)
    xi = wp.where(pos, wp.sqrt(wp.max(xi2, wp.float64(1.0e-30))), z0)

    in_stick = xi < eps
    ratio = wp.min(xi / eps, one)

    e_val = wp.where(
        in_stick,
        f_lim * (xi2 / eps - (xi2 * xi) / (wp.float64(3.0) * eps * eps)),
        f_lim * (xi - eps / wp.float64(3.0)),
    )
    wp.atomic_add(energy_out, 0, e_val)

    if want_grad == 0 and want_hess == 0 and want_cp == 0:
        return

    b_arr = wp.vec4i(int(v_body[sv0]), int(v_body[sv1]), int(v_body[sv2]), int(v_body[sv3]))
    if want_grad != 0 or want_hess != 0:
        e_base = edge_offset + 5 * m
        gn0 = int(v_gnodes[sv0, 0])
        gn1 = int(v_gnodes[sv1, 0])
        gn2 = int(v_gnodes[sv2, 0])
        gn3 = int(v_gnodes[sv3, 0])
        edge_out[e_base + 0, 0] = wp.int64(gn0)
        edge_out[e_base + 0, 1] = wp.int64(gn1)
        edge_out[e_base + 1, 0] = wp.int64(gn0)
        edge_out[e_base + 1, 1] = wp.int64(gn2)
        edge_out[e_base + 2, 0] = wp.int64(gn0)
        edge_out[e_base + 2, 1] = wp.int64(gn3)
        edge_out[e_base + 3, 0] = wp.int64(gn1)
        edge_out[e_base + 3, 1] = wp.int64(gn2)
        edge_out[e_base + 4, 0] = wp.int64(gn1)
        edge_out[e_base + 4, 1] = wp.int64(gn3)

    f1_over_xi = wp.where(in_stick, f_lim * ((two - ratio) / eps), f_lim / wp.max(xi, wp.float64(1.0e-30)))
    g_u = f1_over_xi * u_t

    if want_grad != 0:
        for c in range(4):
            wc = wv[c]
            if wc == z0:
                continue
            sv = sv_arr[c]
            gx = wc * g_u[0]
            gy = wc * g_u[1]
            gz = wc * g_u[2]
            if b_arr[c] >= 0:
                for a in range(4):
                    wa = v_weights[sv, a]
                    if wa != z0:
                        gn = int(v_gnodes[sv, a])
                        wp.atomic_add(grad_out, gn, 0, wa * gx)
                        wp.atomic_add(grad_out, gn, 1, wa * gy)
                        wp.atomic_add(grad_out, gn, 2, wa * gz)
            else:
                gn = int(v_gnodes[sv, 0])
                wp.atomic_add(grad_out, gn, 0, gx)
                wp.atomic_add(grad_out, gn, 1, gy)
                wp.atomic_add(grad_out, gn, 2, gz)

    if want_hess == 0 and want_cp == 0:
        return

    # Exact 3x3 PSD tangential Hessian H_u
    f2 = wp.where(in_stick, f_lim * (two * (one - ratio) / eps), z0)
    t_hat = wp.where(pos, u_t / wp.max(xi, wp.float64(1.0e-30)), wp.vec3d(z0, z0, z0))
    hu = wp.mat33d(z0)
    for ki in range(3):
        for kj in range(3):
            tp_ij = wp.where(ki == kj, one, z0) - n_vec[ki] * n_vec[kj]
            if pos:
                to_ij = t_hat[ki] * t_hat[kj]
                hu[ki, kj] = f2 * to_ij + f1_over_xi * (tp_ij - to_ij)
            else:
                hu[ki, kj] = f1_over_xi * tp_ij

    if want_hess != 0:
        for c in range(4):
            wc = wv[c]
            if wc == z0:
                continue
            if b_arr[c] < 0:
                w2c = wc * wc
                gn = int(v_gnodes[sv_arr[c], 0])
                wp.atomic_add(hess6_out, gn, 0, w2c * hu[0, 0])
                wp.atomic_add(hess6_out, gn, 1, w2c * hu[1, 1])
                wp.atomic_add(hess6_out, gn, 2, w2c * hu[2, 2])
                wp.atomic_add(hess6_out, gn, 3, w2c * hu[0, 1])
                wp.atomic_add(hess6_out, gn, 4, w2c * hu[0, 2])
                wp.atomic_add(hess6_out, gn, 5, w2c * hu[1, 2])

        if has_abd_h12 != 0:
            for c in range(4):
                bc = b_arr[c]
                wc = wv[c]
                if bc < 0 or wc == z0:
                    continue
                svc = sv_arr[c]
                for cp in range(4):
                    wcp = wv[cp]
                    if b_arr[cp] != bc or wcp == z0:
                        continue
                    svcp = sv_arr[cp]
                    wc_cp = wc * wcp
                    for a in range(4):
                        wa = v_weights[svc, a]
                        if wa == z0:
                            continue
                        for ap in range(4):
                            wap = v_weights[svcp, ap]
                            scale = wc_cp * wa * wap
                            if scale == z0:
                                continue
                            r0 = 3 * a
                            c0 = 3 * ap
                            for ki in range(3):
                                for kj in range(3):
                                    wp.atomic_add(abd_hess12_out, bc, r0 + ki, c0 + kj, scale * hu[ki, kj])

    if want_cp != 0:
        row = cp_offset + m
        cp_valid[row] = 1
        for ki in range(3):
            for kj in range(3):
                cp_k33[row, ki, kj] = hu[ki, kj]
        if is_vt != 0:
            _collapse_side_to_4_f64(1, sv0, 0, 0, w0, z0, z0, v_body, v_gnodes, v_weights, cp_nodes, cp_weights, row, 0)
            _collapse_side_to_4_f64(3, sv1, sv2, sv3, w1, w2, w3, v_body, v_gnodes, v_weights, cp_nodes, cp_weights, row, 4)
        else:
            _collapse_side_to_4_f64(2, sv0, sv1, 0, w0, w1, z0, v_body, v_gnodes, v_weights, cp_nodes, cp_weights, row, 0)
            _collapse_side_to_4_f64(2, sv2, sv3, 0, w2, w3, z0, v_body, v_gnodes, v_weights, cp_nodes, cp_weights, row, 4)


# ----------------------------------------------------------------------------------------------
# Persistent GPU Workspace for UnifiedSurfaceIPC
# ----------------------------------------------------------------------------------------------


@wp.kernel
def _ipc_build_vt_friction_lag_kernel(
    act_sv: wp.array2d(dtype=wp.int32),
    act_bary: wp.array2d(dtype=wp.float64),
    act_r: wp.array(dtype=wp.vec3d),
    act_d: wp.array(dtype=wp.float64),
    act_w: wp.array(dtype=wp.float64),
    n_act: int,
    d_hat: wp.float64,
    stiff: wp.float64,
    d_min: wp.float64,
    v0: wp.float64,
    l0: wp.float64,
    k0: wp.float64,
    out_sv: wp.array2d(dtype=wp.int64),
    out_w: wp.array2d(dtype=wp.float64),
    out_n: wp.array(dtype=wp.vec3d),
    out_load: wp.array(dtype=wp.float64),
    out_cnt: wp.array(dtype=wp.int32),
):
    tid = wp.tid()
    if tid >= n_act:
        return
    d = act_d[tid]
    if d <= wp.float64(1.0e-12) or d >= d_hat:
        return
    _phi, dphi, _d2phi = _ipc_barrier_f64(d, d_hat, stiff, d_min, v0, l0, k0)
    load = wp.max(-act_w[tid] * dphi, wp.float64(0.0))
    slot = wp.atomic_add(out_cnt, 0, 1)
    out_sv[slot, 0] = wp.int64(act_sv[tid, 0])
    out_sv[slot, 1] = wp.int64(act_sv[tid, 1])
    out_sv[slot, 2] = wp.int64(act_sv[tid, 2])
    out_sv[slot, 3] = wp.int64(act_sv[tid, 3])
    out_w[slot, 0] = wp.float64(1.0)
    out_w[slot, 1] = -act_bary[tid, 0]
    out_w[slot, 2] = -act_bary[tid, 1]
    out_w[slot, 3] = -act_bary[tid, 2]
    out_n[slot] = act_r[tid] * (wp.float64(1.0) / d)
    out_load[slot] = load


@wp.kernel
def _ipc_build_ee_friction_lag_kernel(
    x_surf: wp.array(dtype=wp.vec3d),
    act_sv: wp.array2d(dtype=wp.int32),
    act_st: wp.array2d(dtype=wp.float64),
    act_r: wp.array(dtype=wp.vec3d),
    act_d: wp.array(dtype=wp.float64),
    act_w: wp.array(dtype=wp.float64),
    act_ex: wp.array(dtype=wp.float64),
    n_act: int,
    use_mollifier: int,
    d_hat: wp.float64,
    stiff: wp.float64,
    d_min: wp.float64,
    v0: wp.float64,
    l0: wp.float64,
    k0: wp.float64,
    out_sv: wp.array2d(dtype=wp.int64),
    out_w: wp.array2d(dtype=wp.float64),
    out_n: wp.array(dtype=wp.vec3d),
    out_load: wp.array(dtype=wp.float64),
    out_cnt: wp.array(dtype=wp.int32),
):
    tid = wp.tid()
    if tid >= n_act:
        return
    d = act_d[tid]
    if d <= wp.float64(1.0e-12) or d >= d_hat:
        return
    _phi, dphi, _d2phi = _ipc_barrier_f64(d, d_hat, stiff, d_min, v0, l0, k0)
    m_val = wp.float64(1.0)
    if use_mollifier != 0:
        a0 = x_surf[act_sv[tid, 0]]
        a1 = x_surf[act_sv[tid, 1]]
        b0 = x_surf[act_sv[tid, 2]]
        b1 = x_surf[act_sv[tid, 3]]
        cr = wp.cross(a1 - a0, b1 - b0)
        c2 = wp.dot(cr, cr)
        ex = act_ex[tid]
        if c2 < ex:
            ratio = wp.clamp(c2 / wp.max(ex, wp.float64(1.0e-30)), wp.float64(0.0), wp.float64(1.0))
            m_val = -ratio * ratio + wp.float64(2.0) * ratio
    load = wp.max(-act_w[tid] * m_val * dphi, wp.float64(0.0))
    slot = wp.atomic_add(out_cnt, 1, 1)
    out_sv[slot, 0] = wp.int64(act_sv[tid, 0])
    out_sv[slot, 1] = wp.int64(act_sv[tid, 1])
    out_sv[slot, 2] = wp.int64(act_sv[tid, 2])
    out_sv[slot, 3] = wp.int64(act_sv[tid, 3])
    s_p = act_st[tid, 0]
    t_p = act_st[tid, 1]
    one = wp.float64(1.0)
    out_w[slot, 0] = one - s_p
    out_w[slot, 1] = s_p
    out_w[slot, 2] = -(one - t_p)
    out_w[slot, 3] = -t_p
    out_n[slot] = act_r[tid] * (one / d)
    out_load[slot] = load


class SurfaceIPCWarpWorkspace:
    """Reusable GPU Warp buffers & BVHs for ``UnifiedSurfaceIPC`` (broadphase + eval + ContactPack)."""

    def __init__(self, ipc) -> None:
        wp.init()
        self.device = ipc.device
        self.wp_device = str(ipc.device)
        self.nv = int(ipc.num_surface_verts)
        self.nf = int(ipc.faces.shape[0])
        self.ne = int(ipc.edges.shape[0])
        self.nb = int(ipc.num_abd_bodies)
        self.n_global = int(ipc.num_global_nodes)
        self.self_contact = 1 if ipc.config.self_contact else 0
        self.area_weighted = 1 if ipc.config.area_weighted else 0
        self.use_mollifier = 1 if ipc.config.use_ee_mollifier else 0

        dev = self.device
        self._faces_i32 = ipc.faces.to(device=dev, dtype=torch.int32).contiguous()
        self._edges_i32 = ipc.edges.to(device=dev, dtype=torch.int32).contiguous()
        self._v_body_i32 = ipc.surface_body_ids.to(device=dev, dtype=torch.int32).contiguous()
        self._f_body_i32 = ipc.face_body_ids.to(device=dev, dtype=torch.int32).contiguous()
        self._e_body_i32 = ipc.edge_body_ids.to(device=dev, dtype=torch.int32).contiguous()
        self._v_dom_i32 = ipc.surface_domain_ids.to(device=dev, dtype=torch.int32).contiguous()
        self._f_dom_i32 = ipc.face_domain_ids.to(device=dev, dtype=torch.int32).contiguous()
        self._e_dom_i32 = ipc.edge_domain_ids.to(device=dev, dtype=torch.int32).contiguous()
        self._v_gnodes_i32 = ipc._vert_global_nodes.to(device=dev, dtype=torch.int32).contiguous()
        self._v_weights_f64 = ipc._vert_weights_f64.to(device=dev, dtype=torch.float64).contiguous()
        self._v_areas_f64 = ipc.vertex_areas_f64.to(device=dev, dtype=torch.float64).contiguous()
        self._f_areas_f64 = ipc.face_areas_f64.to(device=dev, dtype=torch.float64).contiguous()
        self._e_lens_f64 = ipc.edge_lengths_f64.to(device=dev, dtype=torch.float64).contiguous()

        self._faces_wp = from_torch(self._faces_i32)
        self._edges_wp = from_torch(self._edges_i32)
        self._v_body_wp = from_torch(self._v_body_i32)
        self._f_body_wp = from_torch(self._f_body_i32)
        self._e_body_wp = from_torch(self._e_body_i32)
        self._v_dom_wp = from_torch(self._v_dom_i32)
        self._f_dom_wp = from_torch(self._f_dom_i32)
        self._e_dom_wp = from_torch(self._e_dom_i32)
        self._v_gnodes_wp = from_torch(self._v_gnodes_i32)
        self._v_weights_wp = from_torch(self._v_weights_f64)
        self._v_areas_wp = from_torch(self._v_areas_f64)
        self._f_areas_wp = from_torch(self._f_areas_f64)
        self._e_lens_wp = from_torch(self._e_lens_f64)

        self._vert_lo = torch.zeros((max(1, self.nv), 3), dtype=torch.float32, device=dev)
        self._vert_hi = torch.zeros((max(1, self.nv), 3), dtype=torch.float32, device=dev)
        self._face_lo = torch.zeros((max(1, self.nf), 3), dtype=torch.float32, device=dev)
        self._face_hi = torch.zeros((max(1, self.nf), 3), dtype=torch.float32, device=dev)
        self._edge_lo = torch.zeros((max(1, self.ne), 3), dtype=torch.float32, device=dev)
        self._edge_hi = torch.zeros((max(1, self.ne), 3), dtype=torch.float32, device=dev)

        self._vert_lo_wp = from_torch(self._vert_lo, dtype=wp.vec3)
        self._vert_hi_wp = from_torch(self._vert_hi, dtype=wp.vec3)
        self._face_lo_wp = from_torch(self._face_lo, dtype=wp.vec3)
        self._face_hi_wp = from_torch(self._face_hi, dtype=wp.vec3)
        self._edge_lo_wp = from_torch(self._edge_lo, dtype=wp.vec3)
        self._edge_hi_wp = from_torch(self._edge_hi, dtype=wp.vec3)

        self._counters = torch.zeros(4, dtype=torch.int32, device=dev)
        self._energy_buf = torch.zeros(1, dtype=torch.float64, device=dev)
        self._counters_wp = from_torch(self._counters)
        self._energy_wp = from_torch(self._energy_buf)

        # Dummy 1-element buffers for optional outputs (pre-wrapped ONCE — zero per-call from_torch!)
        self._dummy_grad = torch.zeros((1, 3), dtype=torch.float64, device=dev)
        self._dummy_hess6 = torch.zeros((1, 6), dtype=torch.float64, device=dev)
        self._dummy_abd12 = torch.zeros((1, 12, 12), dtype=torch.float64, device=dev)
        self._dummy_edges = torch.zeros((1, 2), dtype=torch.int64, device=dev)
        self._dummy_cp_nodes = torch.zeros((1, 8), dtype=torch.int64, device=dev)
        self._dummy_cp_w = torch.zeros((1, 8), dtype=torch.float64, device=dev)
        self._dummy_cp_k33 = torch.zeros((1, 3, 3), dtype=torch.float64, device=dev)
        self._dummy_cp_valid = torch.zeros((1,), dtype=torch.int32, device=dev)
        self._dummy_grad_wp = from_torch(self._dummy_grad)
        self._dummy_hess6_wp = from_torch(self._dummy_hess6)
        self._dummy_abd12_wp = from_torch(self._dummy_abd12)
        self._dummy_edges_wp = from_torch(self._dummy_edges)
        self._dummy_cp_nodes_wp = from_torch(self._dummy_cp_nodes)
        self._dummy_cp_w_wp = from_torch(self._dummy_cp_w)
        self._dummy_cp_k33_wp = from_torch(self._dummy_cp_k33)
        self._dummy_cp_valid_wp = from_torch(self._dummy_cp_valid)

        # Reusable output buffers (zeroed in-place instead of re-allocating + re-wrapping every call)
        self._grad_buf = torch.zeros((max(1, self.n_global), 3), dtype=torch.float64, device=dev)
        self._hess6_buf = torch.zeros((max(1, self.n_global), 6), dtype=torch.float64, device=dev)
        self._abd12_buf = torch.zeros((max(1, self.nb), 12, 12), dtype=torch.float64, device=dev)
        self._grad_buf_wp = from_torch(self._grad_buf)
        self._hess6_buf_wp = from_torch(self._hess6_buf)
        self._abd12_buf_wp = from_torch(self._abd12_buf)

        # Cached Warp views for the active FrictionLagState (avoid 8x from_torch per call!)
        self._lag_wp_id: int = -1
        self._lag_wp_views: tuple | None = None

        self._alloc_cand_buffers(max(8192, 16 * self.nv), max(16384, 24 * self.ne))
        self._alloc_act_buffers(max(2048, 4 * self.nv), max(4096, 6 * self.ne))
        self._alloc_cp_buffers(max(4096, 8 * self.nv))
        self._alloc_edge_buffers(max(16384, 32 * self.nv))

        # Precompute constant IPC barrier continuation parameters
        d_hat = float(ipc.config.d_hat)
        stiff = float(ipc.config.stiffness)
        b_eps = float(ipc.config.barrier_eps)
        self._d_hat = d_hat
        self._stiff = stiff
        self._d_min = b_eps * d_hat
        coeff = stiff / 3.0
        pen_m = d_hat - self._d_min
        neg_log_m = -math.log(max(b_eps, 1e-30))
        self._v0 = coeff * pen_m * pen_m * neg_log_m
        self._l0 = coeff * (2.0 * pen_m * neg_log_m + (pen_m * pen_m) / max(self._d_min, 1e-30))
        self._k0 = coeff * (
            2.0 * neg_log_m + 4.0 * pen_m / max(self._d_min, 1e-30) + (pen_m / max(self._d_min, 1e-30)) ** 2
        )

        self._face_bvh: wp.Bvh | None = None
        self._edge_bvh: wp.Bvh | None = None
        self._bvh_step = 0
        self.verlet = ipc.get_shared_verlet() if hasattr(ipc, "get_shared_verlet") else None
        self.use_verlet: bool = True
        self._lag_cnt = torch.zeros(2, dtype=torch.int32, device=dev)
        self._lag_cnt_wp = from_torch(self._lag_cnt)

    def _alloc_cand_buffers(self, vt_cap: int, ee_cap: int) -> None:
        dev = self.device
        self._max_cand_vt = int(vt_cap)
        self._max_cand_ee = int(ee_cap)
        self._cand_v = torch.empty(self._max_cand_vt, dtype=torch.int32, device=dev)
        self._cand_f = torch.empty(self._max_cand_vt, dtype=torch.int32, device=dev)
        self._cand_ea = torch.empty(self._max_cand_ee, dtype=torch.int32, device=dev)
        self._cand_eb = torch.empty(self._max_cand_ee, dtype=torch.int32, device=dev)
        self._cand_v_wp = from_torch(self._cand_v)
        self._cand_f_wp = from_torch(self._cand_f)
        self._cand_ea_wp = from_torch(self._cand_ea)
        self._cand_eb_wp = from_torch(self._cand_eb)

    def _alloc_act_buffers(self, vt_cap: int, ee_cap: int) -> None:
        dev = self.device
        self._max_act_vt = int(vt_cap)
        self._max_act_ee = int(ee_cap)
        m_max = max(self._max_act_vt, self._max_act_ee)

        self._act_vt_sv = torch.empty((self._max_act_vt, 4), dtype=torch.int32, device=dev)
        self._act_vt_reg = torch.empty(self._max_act_vt, dtype=torch.int32, device=dev)
        self._act_vt_bary = torch.empty((self._max_act_vt, 3), dtype=torch.float64, device=dev)
        self._act_vt_r = torch.empty((self._max_act_vt, 3), dtype=torch.float64, device=dev)
        self._act_vt_d = torch.empty(self._max_act_vt, dtype=torch.float64, device=dev)
        self._act_vt_w = torch.empty(self._max_act_vt, dtype=torch.float64, device=dev)

        self._act_ee_sv = torch.empty((self._max_act_ee, 4), dtype=torch.int32, device=dev)
        self._act_ee_reg = torch.empty(self._max_act_ee, dtype=torch.int32, device=dev)
        self._act_ee_st = torch.empty((self._max_act_ee, 2), dtype=torch.float64, device=dev)
        self._act_ee_r = torch.empty((self._max_act_ee, 3), dtype=torch.float64, device=dev)
        self._act_ee_d = torch.empty(self._max_act_ee, dtype=torch.float64, device=dev)
        self._act_ee_w = torch.empty(self._max_act_ee, dtype=torch.float64, device=dev)
        self._act_ee_ex = torch.empty(self._max_act_ee, dtype=torch.float64, device=dev)

        # Shared 12-grad & 12x12 Hessian + SPD work buffers (reused for VT then EE!)
        self._g_st = torch.empty((m_max, 12), dtype=torch.float64, device=dev)
        self._h_st = torch.empty((m_max, 12, 12), dtype=torch.float64, device=dev)
        self._h_st_spd = torch.empty((m_max, 12, 12), dtype=torch.float64, device=dev)
        self._work_a = torch.empty((12, 12, m_max), dtype=torch.float64, device=dev)
        self._work_v = torch.empty((12, 12, m_max), dtype=torch.float64, device=dev)
        self._work_a32 = torch.empty((12, 12, m_max), dtype=torch.float32, device=dev)
        self._work_v32 = torch.empty((12, 12, m_max), dtype=torch.float32, device=dev)

        # Pre-wrapped Warp array views (eliminates ~40 from_torch calls per eval_full!)
        self._act_vt_sv_wp = from_torch(self._act_vt_sv)
        self._act_vt_reg_wp = from_torch(self._act_vt_reg)
        self._act_vt_bary_wp = from_torch(self._act_vt_bary)
        self._act_vt_r_wp = from_torch(self._act_vt_r, dtype=wp.vec3d)
        self._act_vt_d_wp = from_torch(self._act_vt_d)
        self._act_vt_w_wp = from_torch(self._act_vt_w)

        self._act_ee_sv_wp = from_torch(self._act_ee_sv)
        self._act_ee_reg_wp = from_torch(self._act_ee_reg)
        self._act_ee_st_wp = from_torch(self._act_ee_st)
        self._act_ee_r_wp = from_torch(self._act_ee_r, dtype=wp.vec3d)
        self._act_ee_d_wp = from_torch(self._act_ee_d)
        self._act_ee_w_wp = from_torch(self._act_ee_w)
        self._act_ee_ex_wp = from_torch(self._act_ee_ex)

        self._g_st_wp = from_torch(self._g_st)
        self._h_st_wp = from_torch(self._h_st)
        self._h_st_spd_wp = from_torch(self._h_st_spd)
        self._work_a_wp = from_torch(self._work_a)
        self._work_v_wp = from_torch(self._work_v)
        self._work_a32_wp = from_torch(self._work_a32)
        self._work_v32_wp = from_torch(self._work_v32)

    def _alloc_cp_buffers(self, cap: int) -> None:
        dev = self.device
        self._max_cp = int(cap)
        self._cp_nodes = torch.empty((cap, 8), dtype=torch.int64, device=dev)
        self._cp_weights = torch.empty((cap, 8), dtype=torch.float64, device=dev)
        self._cp_k33 = torch.empty((cap, 3, 3), dtype=torch.float64, device=dev)
        self._cp_valid = torch.empty(cap, dtype=torch.int32, device=dev)
        self._cp_nodes_wp = from_torch(self._cp_nodes)
        self._cp_weights_wp = from_torch(self._cp_weights)
        self._cp_k33_wp = from_torch(self._cp_k33)
        self._cp_valid_wp = from_torch(self._cp_valid)

    def _alloc_edge_buffers(self, cap: int) -> None:
        dev = self.device
        self._max_edges = int(cap)
        self._edge_buf = torch.empty((cap, 2), dtype=torch.int64, device=dev)
        self._edge_buf_wp = from_torch(self._edge_buf)

    def _get_lag_wp_views(self, lag_state):
        lid = id(lag_state)
        if self._lag_wp_id == lid and self._lag_wp_views is not None:
            return self._lag_wp_views
        dev = self.device
        views = []
        refs = []
        for is_vt, sv_f, w_f, n_f, load_f in (
            (1, lag_state.vt_stencil_verts, lag_state.vt_weights, lag_state.vt_normals, lag_state.vt_loads),
            (0, lag_state.ee_stencil_verts, lag_state.ee_weights, lag_state.ee_normals, lag_state.ee_loads),
        ):
            nf_cur = int(sv_f.shape[0])
            if nf_cur == 0:
                continue
            sv_c = sv_f.to(device=dev, dtype=torch.int64).contiguous()
            w_c = w_f.to(device=dev, dtype=torch.float64).contiguous()
            n_c = n_f.to(device=dev, dtype=torch.float64).contiguous()
            l_c = load_f.to(device=dev, dtype=torch.float64).contiguous()
            refs.append((sv_c, w_c, n_c, l_c))
            views.append((
                is_vt, nf_cur,
                from_torch(sv_c), from_torch(w_c), from_torch(n_c, dtype=wp.vec3d), from_torch(l_c),
            ))
        self._lag_wp_id = lid
        self._lag_wp_refs = (lag_state, refs)
        self._lag_wp_views = tuple(views)
        return self._lag_wp_views

    def _detect_bvh_raw(self, x_surf_f64: torch.Tensor, rad: float) -> tuple[int, int]:
        """Run BVH AABB build + FP32/INT32 broadphase; populates ``_cand_*`` and returns ``(n_vt, n_ee)``."""
        xs_wp = from_torch(x_surf_f64, dtype=wp.vec3d)
        dim_aabb = max(4, self.nv, self.nf, self.ne)
        rad64 = wp.float64(rad)

        with wp.ScopedStream(warp_stream(self.device), sync_enter=False, sync_exit=False):
            wp.launch(
                _ipc_build_aabbs_kernel,
                dim=dim_aabb,
                inputs=[
                    xs_wp, self._faces_wp, self._edges_wp,
                    self.nv, self.nf, self.ne, rad64,
                    self._vert_lo_wp, self._vert_hi_wp,
                    self._face_lo_wp, self._face_hi_wp,
                    self._edge_lo_wp, self._edge_hi_wp,
                    self._counters_wp, self._energy_wp,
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

            def _launch_collect() -> None:
                if self.nv > 0 and self.nf > 0 and self._face_bvh is not None:
                    wp.launch(
                        _ipc_bvh_detect_vt_kernel,
                        dim=self.nv,
                        inputs=[
                            self._face_bvh.id,
                            self._vert_lo_wp, self._vert_hi_wp,
                            self._faces_wp, self._v_body_wp, self._f_body_wp,
                            self._v_dom_wp, self._f_dom_wp, self.self_contact,
                            self._max_cand_vt, self._counters_wp,
                            self._cand_v_wp, self._cand_f_wp,
                        ],
                        device=self.wp_device,
                    )
                if self.ne > 1 and self._edge_bvh is not None:
                    wp.launch(
                        _ipc_bvh_detect_ee_kernel,
                        dim=self.ne,
                        inputs=[
                            self._edge_bvh.id, xs_wp,
                            self._edges_wp, self._e_body_wp, self._e_dom_wp, self.self_contact,
                            self._max_cand_ee, self._counters_wp,
                            self._cand_ea_wp, self._cand_eb_wp,
                        ],
                        device=self.wp_device,
                    )

            _launch_collect()

        c = self._counters[:2].cpu().tolist()
        n_vt, n_ee = int(c[0]), int(c[1])
        if n_vt > self._max_cand_vt or n_ee > self._max_cand_ee:
            self._alloc_cand_buffers(
                max(self._max_cand_vt, n_vt + 2048),
                max(self._max_cand_ee, n_ee + 4096),
            )
            self._counters[:2].zero_()
            with wp.ScopedStream(warp_stream(self.device), sync_enter=False, sync_exit=False):
                _launch_collect()
            c = self._counters[:2].cpu().tolist()
            n_vt, n_ee = int(c[0]), int(c[1])
        return n_vt, n_ee

    @torch.no_grad()
    def detect_candidates(
        self,
        x_surf: torch.Tensor,
        search_radius: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """GPU Warp BVH broadphase matching ``UnifiedSurfaceIPC.detect_candidates``."""
        x64 = x_surf.detach().to(device=self.device, dtype=torch.float64).contiguous()
        n_vt, n_ee = self._detect_bvh_raw(x64, float(search_radius))
        dev = x_surf.device
        vt_v = self._cand_v[:n_vt].to(device=dev, dtype=torch.int64) if n_vt > 0 else torch.empty(0, dtype=torch.int64, device=dev)
        vt_f = self._cand_f[:n_vt].to(device=dev, dtype=torch.int64) if n_vt > 0 else torch.empty(0, dtype=torch.int64, device=dev)
        ee_a = self._cand_ea[:n_ee].to(device=dev, dtype=torch.int64) if n_ee > 0 else torch.empty(0, dtype=torch.int64, device=dev)
        ee_b = self._cand_eb[:n_ee].to(device=dev, dtype=torch.int64) if n_ee > 0 else torch.empty(0, dtype=torch.int64, device=dev)
        return vt_v, vt_f, ee_a, ee_b

    @torch.no_grad()
    def eval_energy_only(
        self,
        x_surf_f64: torch.Tensor,
        disp_surf_f64: torch.Tensor | None,
        lag_state,
        mu: float,
        eps_u: float,
        candidates: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Ultra-fast GPU Warp energy-only evaluation for Armijo line search."""
        xs = x_surf_f64.contiguous()
        xs_wp = from_torch(xs, dtype=wp.vec3d)
        if candidates is None:
            if self.use_verlet and self.verlet is not None:
                _hit, n_vt, n_ee = self.verlet.check_and_get(xs, query_radius=self._d_hat)
                self._energy_buf.zero_()
                cand_v_wp = self.verlet._cand_v_wp
                cand_f_wp = self.verlet._cand_f_wp
                cand_ea_wp = self.verlet._cand_ea_wp
                cand_eb_wp = self.verlet._cand_eb_wp
            else:
                n_vt, n_ee = self._detect_bvh_raw(xs, self._d_hat)
                cand_v_wp, cand_f_wp = self._cand_v_wp, self._cand_f_wp
                cand_ea_wp, cand_eb_wp = self._cand_ea_wp, self._cand_eb_wp
        else:
            vt_v, vt_f, ee_a, ee_b = candidates
            n_vt, n_ee = int(vt_v.numel()), int(ee_a.numel())
            self._energy_buf.zero_()
            cand_v_wp = from_torch(vt_v.to(device=self.device, dtype=torch.int32).contiguous())
            cand_f_wp = from_torch(vt_f.to(device=self.device, dtype=torch.int32).contiguous())
            cand_ea_wp = from_torch(ee_a.to(device=self.device, dtype=torch.int32).contiguous())
            cand_eb_wp = from_torch(ee_b.to(device=self.device, dtype=torch.int32).contiguous())

        d_hat64 = wp.float64(self._d_hat)
        stiff64 = wp.float64(self._stiff)
        d_min64 = wp.float64(self._d_min)
        v0_64 = wp.float64(self._v0)
        l0_64 = wp.float64(self._l0)
        k0_64 = wp.float64(self._k0)

        with wp.ScopedStream(warp_stream(self.device), sync_enter=False, sync_exit=False):
            if n_vt > 0:
                wp.launch(
                    _ipc_vt_energy_only_kernel,
                    dim=n_vt,
                    inputs=[
                        xs_wp, self._faces_wp, cand_v_wp, cand_f_wp, n_vt,
                        self._v_areas_wp, self._f_areas_wp, self.area_weighted,
                        d_hat64, stiff64, d_min64, v0_64, l0_64, k0_64, self._energy_wp,
                    ],
                    device=self.wp_device,
                )
            if n_ee > 0:
                wp.launch(
                    _ipc_ee_energy_only_kernel,
                    dim=n_ee,
                    inputs=[
                        xs_wp, self._edges_wp, cand_ea_wp, cand_eb_wp, n_ee,
                        self._e_lens_wp, self.area_weighted, self.use_mollifier,
                        d_hat64, stiff64, d_min64, v0_64, l0_64, k0_64, self._energy_wp,
                    ],
                    device=self.wp_device,
                )
            if mu > 0.0 and disp_surf_f64 is not None and lag_state is not None:
                lag_views = self._get_lag_wp_views(lag_state)
                if lag_views:
                    disp_wp = from_torch(disp_surf_f64.contiguous(), dtype=wp.vec3d)
                    mu64 = wp.float64(mu)
                    eps64 = wp.float64(eps_u)
                    for is_vt, nf_cur, sv_wp, w_wp, n_wp, l_wp in lag_views:
                        wp.launch(
                            _ipc_friction_eval_scatter_kernel,
                            dim=nf_cur,
                            inputs=[
                                disp_wp, sv_wp, w_wp, n_wp, l_wp,
                                nf_cur, is_vt, mu64, eps64,
                                0, 0, 0, 0, 0, 0,
                                self._v_body_wp, self._v_gnodes_wp, self._v_weights_wp,
                                self._energy_wp,
                                self._dummy_grad_wp, self._dummy_hess6_wp,
                                self._dummy_abd12_wp, self._dummy_edges_wp,
                                self._dummy_cp_nodes_wp, self._dummy_cp_w_wp,
                                self._dummy_cp_k33_wp, self._dummy_cp_valid_wp,
                            ],
                            device=self.wp_device,
                        )
        return self._energy_buf[0].clone()

    @torch.no_grad()
    def build_friction_lag_warp(
        self,
        x_surf_f64: torch.Tensor,
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    ]:
        """Fast GPU Warp friction-lag builder reusing SharedVerletBroadphase (~0.1ms vs ~9ms eager PyTorch)."""
        dev = self.device
        xs = x_surf_f64.contiguous()
        xs_wp = from_torch(xs, dtype=wp.vec3d)
        if self.use_verlet and self.verlet is not None:
            _hit, n_cand_vt, n_cand_ee = self.verlet.check_and_get(xs, query_radius=self._d_hat)
            self._counters[2:4].zero_()
            cand_v_wp = self.verlet._cand_v_wp
            cand_f_wp = self.verlet._cand_f_wp
            cand_ea_wp = self.verlet._cand_ea_wp
            cand_eb_wp = self.verlet._cand_eb_wp
        else:
            n_cand_vt, n_cand_ee = self._detect_bvh_raw(xs, self._d_hat)
            cand_v_wp, cand_f_wp = self._cand_v_wp, self._cand_f_wp
            cand_ea_wp, cand_eb_wp = self._cand_ea_wp, self._cand_eb_wp

        d_hat64 = wp.float64(self._d_hat)
        stiff64 = wp.float64(self._stiff)
        d_min64 = wp.float64(self._d_min)
        v0_64 = wp.float64(self._v0)
        l0_64 = wp.float64(self._l0)
        k0_64 = wp.float64(self._k0)

        def _filter() -> None:
            with wp.ScopedStream(warp_stream(dev), sync_enter=False, sync_exit=False):
                if n_cand_vt > 0:
                    wp.launch(
                        _ipc_vt_active_filter_kernel,
                        dim=n_cand_vt,
                        inputs=[
                            xs_wp, self._faces_wp, cand_v_wp, cand_f_wp, n_cand_vt,
                            self._v_areas_wp, self._f_areas_wp, self.area_weighted,
                            d_hat64, self._max_act_vt, self._counters_wp,
                            self._act_vt_sv_wp, self._act_vt_reg_wp,
                            self._act_vt_bary_wp, self._act_vt_r_wp,
                            self._act_vt_d_wp, self._act_vt_w_wp,
                        ],
                        device=self.wp_device,
                    )
                if n_cand_ee > 0:
                    wp.launch(
                        _ipc_ee_active_filter_kernel,
                        dim=n_cand_ee,
                        inputs=[
                            xs_wp, self._edges_wp, cand_ea_wp, cand_eb_wp, n_cand_ee,
                            self._e_lens_wp, self.area_weighted,
                            d_hat64, self._max_act_ee, self._counters_wp,
                            self._act_ee_sv_wp, self._act_ee_reg_wp,
                            self._act_ee_st_wp, self._act_ee_r_wp,
                            self._act_ee_d_wp, self._act_ee_w_wp,
                            self._act_ee_ex_wp,
                        ],
                        device=self.wp_device,
                    )

        _filter()
        c_act = self._counters[2:4].cpu().tolist()
        n_act_vt, n_act_ee = int(c_act[0]), int(c_act[1])
        if n_act_vt > self._max_act_vt or n_act_ee > self._max_act_ee:
            self._alloc_act_buffers(max(self._max_act_vt, n_act_vt + 512), max(self._max_act_ee, n_act_ee + 512))
            self._counters[2:4].zero_()
            _filter()
            c_act = self._counters[2:4].cpu().tolist()
            n_act_vt, n_act_ee = int(c_act[0]), int(c_act[1])

        empty_i4 = torch.empty((0, 4), dtype=torch.int64, device=dev)
        empty_f4 = torch.empty((0, 4), dtype=torch.float64, device=dev)
        empty_f3 = torch.empty((0, 3), dtype=torch.float64, device=dev)
        empty_f1 = torch.empty((0,), dtype=torch.float64, device=dev)

        if n_act_vt == 0 and n_act_ee == 0:
            return empty_i4, empty_f4, empty_f3, empty_f1, empty_i4, empty_f4, empty_f3, empty_f1

        self._lag_cnt.zero_()
        vt_sv_buf = torch.empty((max(1, n_act_vt), 4), dtype=torch.int64, device=dev)
        vt_w_buf = torch.empty((max(1, n_act_vt), 4), dtype=torch.float64, device=dev)
        vt_n_buf = torch.empty((max(1, n_act_vt), 3), dtype=torch.float64, device=dev)
        vt_l_buf = torch.empty((max(1, n_act_vt),), dtype=torch.float64, device=dev)
        ee_sv_buf = torch.empty((max(1, n_act_ee), 4), dtype=torch.int64, device=dev)
        ee_w_buf = torch.empty((max(1, n_act_ee), 4), dtype=torch.float64, device=dev)
        ee_n_buf = torch.empty((max(1, n_act_ee), 3), dtype=torch.float64, device=dev)
        ee_l_buf = torch.empty((max(1, n_act_ee),), dtype=torch.float64, device=dev)

        with wp.ScopedStream(warp_stream(dev), sync_enter=False, sync_exit=False):
            if n_act_vt > 0:
                wp.launch(
                    _ipc_build_vt_friction_lag_kernel,
                    dim=n_act_vt,
                    inputs=[
                        self._act_vt_sv_wp, self._act_vt_bary_wp, self._act_vt_r_wp,
                        self._act_vt_d_wp, self._act_vt_w_wp, n_act_vt,
                        d_hat64, stiff64, d_min64, v0_64, l0_64, k0_64,
                        from_torch(vt_sv_buf), from_torch(vt_w_buf),
                        from_torch(vt_n_buf, dtype=wp.vec3d), from_torch(vt_l_buf),
                        self._lag_cnt_wp,
                    ],
                    device=self.wp_device,
                )
            if n_act_ee > 0:
                wp.launch(
                    _ipc_build_ee_friction_lag_kernel,
                    dim=n_act_ee,
                    inputs=[
                        xs_wp, self._act_ee_sv_wp, self._act_ee_st_wp, self._act_ee_r_wp,
                        self._act_ee_d_wp, self._act_ee_w_wp, self._act_ee_ex_wp,
                        n_act_ee, self.use_mollifier,
                        d_hat64, stiff64, d_min64, v0_64, l0_64, k0_64,
                        from_torch(ee_sv_buf), from_torch(ee_w_buf),
                        from_torch(ee_n_buf, dtype=wp.vec3d), from_torch(ee_l_buf),
                        self._lag_cnt_wp,
                    ],
                    device=self.wp_device,
                )

        lc = self._lag_cnt.cpu().tolist()
        nv_l, ne_l = int(lc[0]), int(lc[1])
        return (
            vt_sv_buf[:nv_l] if nv_l > 0 else empty_i4,
            vt_w_buf[:nv_l] if nv_l > 0 else empty_f4,
            vt_n_buf[:nv_l] if nv_l > 0 else empty_f3,
            vt_l_buf[:nv_l] if nv_l > 0 else empty_f1,
            ee_sv_buf[:ne_l] if ne_l > 0 else empty_i4,
            ee_w_buf[:ne_l] if ne_l > 0 else empty_f4,
            ee_n_buf[:ne_l] if ne_l > 0 else empty_f3,
            ee_l_buf[:ne_l] if ne_l > 0 else empty_f1,
        )

    @torch.no_grad()
    def eval_full(
        self,
        x_surf_f64: torch.Tensor,
        disp_surf_f64: torch.Tensor | None,
        lag_state,
        *,
        mu: float,
        eps_u: float,
        need_grad: bool,
        need_hess: bool,
        project_spd: bool,
        spd_eps: float,
        fast_f32_spd: bool = False,
        want_contact_pack: bool = True,
        want_active_edges: bool = True,
        candidates: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor,
        int,
        int,
        tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
    ]:
        """Fused GPU Warp evaluation returning (energy, grad, hess6, abd_hess12, edges, n_vt, n_ee, cp_tuple)."""
        dev = self.device
        xs = x_surf_f64.contiguous()
        xs_wp = from_torch(xs, dtype=wp.vec3d)

        if candidates is None:
            if self.use_verlet and self.verlet is not None:
                _hit, n_cand_vt, n_cand_ee = self.verlet.check_and_get(xs, query_radius=self._d_hat)
                self._counters[2:4].zero_()
                self._energy_buf.zero_()
                cand_v_wp = self.verlet._cand_v_wp
                cand_f_wp = self.verlet._cand_f_wp
                cand_ea_wp = self.verlet._cand_ea_wp
                cand_eb_wp = self.verlet._cand_eb_wp
            else:
                n_cand_vt, n_cand_ee = self._detect_bvh_raw(xs, self._d_hat)
                cand_v_wp, cand_f_wp = self._cand_v_wp, self._cand_f_wp
                cand_ea_wp, cand_eb_wp = self._cand_ea_wp, self._cand_eb_wp
        else:
            vt_v, vt_f, ee_a, ee_b = candidates
            n_cand_vt, n_cand_ee = int(vt_v.numel()), int(ee_a.numel())
            self._counters.zero_()
            self._energy_buf.zero_()
            cand_v_wp = from_torch(vt_v.to(device=dev, dtype=torch.int32).contiguous())
            cand_f_wp = from_torch(vt_f.to(device=dev, dtype=torch.int32).contiguous())
            cand_ea_wp = from_torch(ee_a.to(device=dev, dtype=torch.int32).contiguous())
            cand_eb_wp = from_torch(ee_b.to(device=dev, dtype=torch.int32).contiguous())

        d_hat64 = wp.float64(self._d_hat)
        stiff64 = wp.float64(self._stiff)
        d_min64 = wp.float64(self._d_min)
        v0_64 = wp.float64(self._v0)
        l0_64 = wp.float64(self._l0)
        k0_64 = wp.float64(self._k0)

        def _run_active_filter() -> None:
            with wp.ScopedStream(warp_stream(dev), sync_enter=False, sync_exit=False):
                if n_cand_vt > 0:
                    wp.launch(
                        _ipc_vt_active_filter_kernel,
                        dim=n_cand_vt,
                        inputs=[
                            xs_wp, self._faces_wp, cand_v_wp, cand_f_wp, n_cand_vt,
                            self._v_areas_wp, self._f_areas_wp, self.area_weighted,
                            d_hat64, self._max_act_vt, self._counters_wp,
                            self._act_vt_sv_wp, self._act_vt_reg_wp,
                            self._act_vt_bary_wp, self._act_vt_r_wp,
                            self._act_vt_d_wp, self._act_vt_w_wp,
                        ],
                        device=self.wp_device,
                    )
                if n_cand_ee > 0:
                    wp.launch(
                        _ipc_ee_active_filter_kernel,
                        dim=n_cand_ee,
                        inputs=[
                            xs_wp, self._edges_wp, cand_ea_wp, cand_eb_wp, n_cand_ee,
                            self._e_lens_wp, self.area_weighted,
                            d_hat64, self._max_act_ee, self._counters_wp,
                            self._act_ee_sv_wp, self._act_ee_reg_wp,
                            self._act_ee_st_wp, self._act_ee_r_wp,
                            self._act_ee_d_wp, self._act_ee_w_wp,
                            self._act_ee_ex_wp,
                        ],
                        device=self.wp_device,
                    )

        _run_active_filter()
        c_act = self._counters[2:4].cpu().tolist()
        n_act_vt, n_act_ee = int(c_act[0]), int(c_act[1])
        if n_act_vt > self._max_act_vt or n_act_ee > self._max_act_ee:
            self._alloc_act_buffers(
                max(self._max_act_vt, n_act_vt + 512),
                max(self._max_act_ee, n_act_ee + 512),
            )
            self._counters[2:4].zero_()
            _run_active_filter()
            c_act = self._counters[2:4].cpu().tolist()
            n_act_vt, n_act_ee = int(c_act[0]), int(c_act[1])

        n_fric_vt = int(lag_state.vt_stencil_verts.shape[0]) if (mu > 0.0 and lag_state is not None) else 0
        n_fric_ee = int(lag_state.ee_stencil_verts.shape[0]) if (mu > 0.0 and lag_state is not None) else 0
        total_stencils = n_act_vt + n_act_ee + n_fric_vt + n_fric_ee

        if total_stencils == 0:
            grad_out = torch.zeros((self.n_global, 3), dtype=torch.float64, device=dev) if need_grad else None
            hess6_out = torch.zeros((self.n_global, 6), dtype=torch.float64, device=dev) if need_hess else None
            abd_hess12_out = (
                torch.zeros((self.nb, 12, 12), dtype=torch.float64, device=dev)
                if (need_hess and self.nb > 0)
                else None
            )
            cp_empty = (
                (
                    torch.zeros((0, 8), dtype=torch.int64, device=dev),
                    torch.zeros((0, 8), dtype=torch.float64, device=dev),
                    torch.zeros((0, 3, 3), dtype=torch.float64, device=dev),
                )
                if (want_contact_pack and need_hess)
                else None
            )
            return (
                torch.zeros((), dtype=torch.float64, device=dev),
                grad_out,
                hess6_out,
                abd_hess12_out,
                torch.empty((2, 0), dtype=torch.int64, device=dev),
                0,
                0,
                cp_empty,
            )

        emit_cp = 1 if (want_contact_pack and need_hess) else 0
        if emit_cp != 0 and total_stencils > self._max_cp:
            self._alloc_cp_buffers(max(total_stencils + 1024, self._max_cp * 2))
        total_raw_edges = 5 * total_stencils
        if total_raw_edges > self._max_edges:
            self._alloc_edge_buffers(max(total_raw_edges + 4096, self._max_edges * 2))

        if need_grad:
            self._grad_buf[: self.n_global].zero_()
        if need_hess:
            self._hess6_buf[: self.n_global].zero_()
            if self.nb > 0:
                self._abd12_buf[: self.nb].zero_()

        grad_wp = self._grad_buf_wp if need_grad else self._dummy_grad_wp
        hess6_wp = self._hess6_buf_wp if need_hess else self._dummy_hess6_wp
        abd12_wp = self._abd12_buf_wp if (need_hess and self.nb > 0) else self._dummy_abd12_wp
        edge_wp = self._edge_buf_wp if total_raw_edges > 0 else self._dummy_edges_wp
        cp_nodes_wp = self._cp_nodes_wp if emit_cp != 0 else self._dummy_cp_nodes_wp
        cp_w_wp = self._cp_weights_wp if emit_cp != 0 else self._dummy_cp_w_wp
        cp_k33_wp = self._cp_k33_wp if emit_cp != 0 else self._dummy_cp_k33_wp
        cp_valid_wp = self._cp_valid_wp if emit_cp != 0 else self._dummy_cp_valid_wp

        want_g = 1 if need_grad else 0
        want_h = 1 if need_hess else 0
        has_abd = 1 if (need_hess and self.nb > 0) else 0
        spd_eps64 = wp.float64(spd_eps)

        with wp.ScopedStream(warp_stream(dev), sync_enter=False, sync_exit=False):
            # 1. Active VT stencils
            if n_act_vt > 0:
                wp.launch(
                    _ipc_vt_grad_hess_kernel,
                    dim=n_act_vt,
                    inputs=[
                        xs_wp,
                        self._act_vt_sv_wp, self._act_vt_reg_wp,
                        self._act_vt_bary_wp, self._act_vt_r_wp,
                        self._act_vt_d_wp, self._act_vt_w_wp,
                        n_act_vt, d_hat64, stiff64, d_min64, v0_64, l0_64, k0_64,
                        want_h, emit_cp,
                        self._v_body_wp, self._v_gnodes_wp, self._v_weights_wp,
                        self._energy_wp,
                        self._g_st_wp, self._h_st_wp,
                        cp_nodes_wp, cp_w_wp, cp_k33_wp, cp_valid_wp,
                    ],
                    device=self.wp_device,
                )
                h_use_wp = self._h_st_wp
                if need_hess and project_spd:
                    if fast_f32_spd:
                        from .persistent_pcg_mega import ipc_spd_project_12x12_tiled_kernel

                        wp.launch_tiled(
                            ipc_spd_project_12x12_tiled_kernel,
                            dim=[n_act_vt],
                            inputs=[
                                self._h_st_wp, n_act_vt, spd_eps64,
                                self._h_st_spd_wp,
                            ],
                            block_dim=64,
                            device=self.wp_device,
                        )
                    else:
                        wp.launch(
                            _ipc_spd_project_12x12_kernel,
                            dim=n_act_vt,
                            inputs=[
                                self._h_st_wp, n_act_vt, spd_eps64,
                                self._work_a_wp, self._work_v_wp,
                                self._h_st_spd_wp,
                            ],
                            device=self.wp_device,
                        )
                    h_use_wp = self._h_st_spd_wp
                if need_grad or need_hess:
                    wp.launch(
                        _ipc_scatter_stencils_kernel,
                        dim=n_act_vt,
                        inputs=[
                            self._act_vt_sv_wp, self._g_st_wp, h_use_wp,
                            n_act_vt, want_g, want_h, has_abd,
                            self._v_body_wp, self._v_gnodes_wp, self._v_weights_wp,
                            grad_wp, hess6_wp, abd12_wp, edge_wp, 0,
                        ],
                        device=self.wp_device,
                    )

            # 2. Active EE stencils
            if n_act_ee > 0:
                wp.launch(
                    _ipc_ee_grad_hess_kernel,
                    dim=n_act_ee,
                    inputs=[
                        xs_wp,
                        self._act_ee_sv_wp, self._act_ee_reg_wp,
                        self._act_ee_st_wp, self._act_ee_r_wp,
                        self._act_ee_d_wp, self._act_ee_w_wp,
                        self._act_ee_ex_wp,
                        n_act_ee, self.use_mollifier, d_hat64, stiff64, d_min64, v0_64, l0_64, k0_64,
                        want_h, emit_cp, n_act_vt,
                        self._v_body_wp, self._v_gnodes_wp, self._v_weights_wp,
                        self._energy_wp,
                        self._g_st_wp, self._h_st_wp,
                        cp_nodes_wp, cp_w_wp, cp_k33_wp, cp_valid_wp,
                    ],
                    device=self.wp_device,
                )
                h_use_wp = self._h_st_wp
                if need_hess and project_spd:
                    if fast_f32_spd:
                        from .persistent_pcg_mega import ipc_spd_project_12x12_tiled_kernel

                        wp.launch_tiled(
                            ipc_spd_project_12x12_tiled_kernel,
                            dim=[n_act_ee],
                            inputs=[
                                self._h_st_wp, n_act_ee, spd_eps64,
                                self._h_st_spd_wp,
                            ],
                            block_dim=64,
                            device=self.wp_device,
                        )
                    else:
                        wp.launch(
                            _ipc_spd_project_12x12_kernel,
                            dim=n_act_ee,
                            inputs=[
                                self._h_st_wp, n_act_ee, spd_eps64,
                                self._work_a_wp, self._work_v_wp,
                                self._h_st_spd_wp,
                            ],
                            device=self.wp_device,
                        )
                    h_use_wp = self._h_st_spd_wp
                if need_grad or need_hess:
                    wp.launch(
                        _ipc_scatter_stencils_kernel,
                        dim=n_act_ee,
                        inputs=[
                            self._act_ee_sv_wp, self._g_st_wp, h_use_wp,
                            n_act_ee, want_g, want_h, has_abd,
                            self._v_body_wp, self._v_gnodes_wp, self._v_weights_wp,
                            grad_wp, hess6_wp, abd12_wp, edge_wp, 5 * n_act_vt,
                        ],
                        device=self.wp_device,
                    )

            # 3. Fused smooth Coulomb friction (cached Warp views!)
            if mu > 0.0 and disp_surf_f64 is not None and lag_state is not None and (n_fric_vt + n_fric_ee) > 0:
                lag_views = self._get_lag_wp_views(lag_state)
                if lag_views:
                    disp_wp = from_torch(disp_surf_f64.contiguous(), dtype=wp.vec3d)
                    mu64 = wp.float64(mu)
                    eps64 = wp.float64(eps_u)
                    cp_off = n_act_vt + n_act_ee
                    e_off = 5 * (n_act_vt + n_act_ee)
                    for is_vt, nf_cur, sv_wp, w_wp, n_wp, l_wp in lag_views:
                        wp.launch(
                            _ipc_friction_eval_scatter_kernel,
                            dim=nf_cur,
                            inputs=[
                                disp_wp, sv_wp, w_wp, n_wp, l_wp,
                                nf_cur, is_vt, mu64, eps64,
                                want_g, want_h, has_abd, emit_cp, cp_off, e_off,
                                self._v_body_wp, self._v_gnodes_wp, self._v_weights_wp,
                                self._energy_wp, grad_wp, hess6_wp, abd12_wp, edge_wp,
                                cp_nodes_wp, cp_w_wp, cp_k33_wp, cp_valid_wp,
                            ],
                            device=self.wp_device,
                        )
                        cp_off += nf_cur
                        e_off += 5 * nf_cur

        grad_out = self._grad_buf[: self.n_global].clone() if need_grad else None
        hess6_out = self._hess6_buf[: self.n_global].clone() if need_hess else None
        abd_hess12_out = self._abd12_buf[: self.nb].clone() if (need_hess and self.nb > 0) else None

        # Deduplicate active contact edges on GPU only when requested (avoids 2 host syncs in hot loop!)
        if want_active_edges and total_raw_edges > 0 and (need_grad or need_hess):
            raw_e = self._edge_buf[:total_raw_edges]
            diff = raw_e[:, 0] != raw_e[:, 1]
            valid_e = raw_e[diff]
            if valid_e.shape[0] > 0:
                lo = torch.minimum(valid_e[:, 0], valid_e[:, 1])
                hi = torch.maximum(valid_e[:, 0], valid_e[:, 1])
                active_edges = torch.unique(torch.stack((lo, hi), dim=1), dim=0).T.contiguous()
            else:
                active_edges = torch.empty((2, 0), dtype=torch.int64, device=dev)
        else:
            active_edges = torch.empty((2, 0), dtype=torch.int64, device=dev)

        cp_tuple: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        if emit_cp != 0:
            # Zero-host-sync contact pack: mask invalid slots to zero weight/stiffness instead of boolean compaction!
            v_ok = (self._cp_valid[:total_stencils] != 0)
            cp_nodes = self._cp_nodes[:total_stencils].clone()
            cp_w = torch.where(v_ok[:, None], self._cp_weights[:total_stencils], torch.zeros_like(self._cp_weights[:total_stencils]))
            cp_k = torch.where(v_ok[:, None, None], self._cp_k33[:total_stencils], torch.zeros_like(self._cp_k33[:total_stencils]))
            cp_tuple = (cp_nodes, cp_w, cp_k)
        elif want_contact_pack and need_hess:
            cp_tuple = (
                torch.zeros((0, 8), dtype=torch.int64, device=dev),
                torch.zeros((0, 8), dtype=torch.float64, device=dev),
                torch.zeros((0, 3, 3), dtype=torch.float64, device=dev),
            )

        return (
            self._energy_buf[0].clone(),
            grad_out,
            hess6_out,
            abd_hess12_out,
            active_edges,
            n_act_vt,
            n_act_ee,
            cp_tuple,
        )


__all__ = ["SurfaceIPCWarpWorkspace"]
