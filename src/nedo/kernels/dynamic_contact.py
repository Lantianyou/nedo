"""Fused Float64 Warp Kernels for Real-Time 60Hz Dynamic-Contact SA-AMG & Two-Way HOI (PROB-007).

Zero host-device syncs, 100% CUDA-graph capture safe, strictly O(3)-equivariant, zero family IDs,
zero absolute world coordinates. Canonical Warp kernels for dynamic-contact SA-AMG and fused two-way HOI physics.

Contains:
  1. Fused ``DynamicContactSAAMG`` kernels:
       - ``dc_accumulate_stencil_diags_kernel``: single-launch PSD safeguard + node diag + ABD 12x12 condensation
       - ``dc_stiff_contact_reagg_kernel``: single-launch StiffGIPC stiffness-norm dynamic contact re-aggregation
       - ``dc_assemble_coarse_stencils_kernel``: single-launch 6-DOF coarse Galerkin stencil projection
       - ``dc_spd_project_12x12_kernel``: zero-cuSOLVER 12x12 cyclic Jacobi PSD projection
       - ``dc_cholesky_batch_kernel``: zero-cuSOLVER float64 Cholesky for 12x12 ABD & 6C x 6C coarse A_c
       - Fused SpMV, 3x3+12x12 block smoother, restrict, coarse triangular solve, prolong, and PCG kernels
  2. ``HOIFusedPhysicsEngine``:
       - Pre-packed static GPU buffers for ``HOIBenchProblem`` (ABD + Tet SNH + BallJoints + Servos +
         ABD-ABD / Tet-ABD / Table / StaticOBBWall IPC + lagged Coulomb friction)
       - Single-pass analytic float64 energy + gradient + SPD block Hessian6 + fixed-slot DynamicContactPack
         + cached lagged friction geometry (zero autograd, zero redundant OBB/contact recomputation)
       - Zero-host-sync GPU DAT projection (endpoint/midpoint fast path + rigid-consistent bisection +
         anti-locking normal-projected sliding fallback)
       - Parallel 7-alpha zero-host-sync fixed-lag Armijo line search reusing cached lagged friction state
"""
from __future__ import annotations

import math
from typing import Any

import torch
import warp as wp

from ..warp_utils import from_torch, warp_stream

wp.set_module_options({"enable_backward": False, "max_unroll": 0})

_HAS_WP_NATIVE = hasattr(wp, "func_native")
_WP_INIT_DONE = False


def _ensure_wp_init() -> None:
    global _WP_INIT_DONE
    if not _WP_INIT_DONE:
        wp.init()
        _WP_INIT_DONE = True


def _launch_wp(kernel: Any, dim: int | tuple[int, ...], inputs: list[Any], device: torch.device) -> None:
    _ensure_wp_init()
    wp_inputs = [from_torch(v) if isinstance(v, torch.Tensor) else v for v in inputs]
    if device.type == "cuda":
        with wp.ScopedStream(warp_stream(device), sync_enter=False, sync_exit=False):
            wp.launch(kernel, dim=dim, inputs=wp_inputs)
    else:
        wp.launch(kernel, dim=dim, inputs=wp_inputs, device="cpu")


# ==============================================================================================
# Shared Float64 Warp Math Helpers
# ==============================================================================================


@wp.func
def _wp_inv3x3_f64(
    a00: wp.float64,
    a01: wp.float64,
    a02: wp.float64,
    a10: wp.float64,
    a11: wp.float64,
    a12: wp.float64,
    a20: wp.float64,
    a21: wp.float64,
    a22: wp.float64,
) -> tuple[
    wp.float64,
    wp.float64,
    wp.float64,
    wp.float64,
    wp.float64,
    wp.float64,
    wp.float64,
    wp.float64,
    wp.float64,
]:
    c00 = a11 * a22 - a12 * a21
    c01 = a12 * a20 - a10 * a22
    c02 = a10 * a21 - a11 * a20
    c10 = a02 * a21 - a01 * a22
    c11 = a00 * a22 - a02 * a20
    c12 = a01 * a20 - a00 * a21
    c20 = a01 * a12 - a02 * a11
    c21 = a02 * a10 - a00 * a12
    c22 = a00 * a11 - a01 * a10
    det = a00 * c00 + a01 * c01 + a02 * c02
    inv_det = wp.float64(1.0) / wp.where(
        wp.abs(det) > wp.float64(1.0e-30),
        det,
        wp.where(det >= wp.float64(0.0), wp.float64(1.0e-30), wp.float64(-1.0e-30)),
    )
    # Adjugate is C^T
    return (
        c00 * inv_det,
        c10 * inv_det,
        c20 * inv_det,
        c01 * inv_det,
        c11 * inv_det,
        c21 * inv_det,
        c02 * inv_det,
        c12 * inv_det,
        c22 * inv_det,
    )


@wp.func
def _wp_psd_safeguard3x3_f64(
    k00: wp.float64,
    k01: wp.float64,
    k02: wp.float64,
    k10: wp.float64,
    k11: wp.float64,
    k12: wp.float64,
    k20: wp.float64,
    k21: wp.float64,
    k22: wp.float64,
) -> tuple[wp.float64, wp.float64, wp.float64, wp.float64, wp.float64, wp.float64]:
    """Scale-tolerant Descartes PSD safeguard returning sym6 (a00, a11, a22, a01, a02, a12)."""
    a00 = k00
    a11 = k11
    a22 = k22
    a01 = wp.float64(0.5) * (k01 + k10)
    a02 = wp.float64(0.5) * (k02 + k20)
    a12 = wp.float64(0.5) * (k12 + k21)
    i1 = a00 + a11 + a22
    i2 = (a00 * a11 - a01 * a01) + (a00 * a22 - a02 * a02) + (a11 * a22 - a12 * a12)
    i3 = (
        a00 * (a11 * a22 - a12 * a12)
        - a01 * (a01 * a22 - a12 * a02)
        + a02 * (a01 * a12 - a11 * a02)
    )
    s = wp.max(wp.abs(i1) / wp.float64(3.0), wp.float64(1.0e-12))
    tol = wp.float64(1.0e-9)
    if (i1 >= -tol * s) and (i2 >= -tol * s * s) and (i3 >= -tol * s * s * s):
        return a00, a11, a22, a01, a02, a12
    # Exact O(3)-equivariant 3x3 FP64 cyclic Jacobi PSD projection (preserves rank-1/2 normal/tangent structure!)
    z0 = wp.float64(0.0)
    one = wp.float64(1.0)
    m = wp.mat33d(a00, a01, a02, a01, a11, a12, a02, a12, a22)
    v = wp.mat33d(one, z0, z0, z0, one, z0, z0, z0, one)
    for _sw in range(10):
        for p in range(2):
            for q_idx in range(p + 1, 3):
                apq = m[p, q_idx]
                if wp.abs(apq) <= wp.float64(1.0e-30) * s:
                    continue
                app = m[p, p]
                aqq = m[q_idx, q_idx]
                tau = (aqq - app) / (wp.float64(2.0) * apq)
                t = wp.where(
                    tau >= z0,
                    one / (tau + wp.sqrt(one + tau * tau)),
                    -one / (-tau + wp.sqrt(one + tau * tau)),
                )
                c = one / wp.sqrt(one + t * t)
                sn = t * c
                m[p, p] = app - t * apq
                m[q_idx, q_idx] = aqq + t * apq
                m[p, q_idx] = z0
                m[q_idx, p] = z0
                for r in range(3):
                    if r != p and r != q_idx:
                        arp = m[r, p]
                        arq = m[r, q_idx]
                        nvp = c * arp - sn * arq
                        nvq = sn * arp + c * arq
                        m[r, p] = nvp
                        m[p, r] = nvp
                        m[r, q_idx] = nvq
                        m[q_idx, r] = nvq
                    vrp = v[r, p]
                    vrq = v[r, q_idx]
                    v[r, p] = c * vrp - sn * vrq
                    v[r, q_idx] = sn * vrp + c * vrq
    e0 = wp.max(m[0, 0], z0)
    e1 = wp.max(m[1, 1], z0)
    e2 = wp.max(m[2, 2], z0)
    p00 = e0 * v[0, 0] * v[0, 0] + e1 * v[0, 1] * v[0, 1] + e2 * v[0, 2] * v[0, 2]
    p11 = e0 * v[1, 0] * v[1, 0] + e1 * v[1, 1] * v[1, 1] + e2 * v[1, 2] * v[1, 2]
    p22 = e0 * v[2, 0] * v[2, 0] + e1 * v[2, 1] * v[2, 1] + e2 * v[2, 2] * v[2, 2]
    p01 = e0 * v[0, 0] * v[1, 0] + e1 * v[0, 1] * v[1, 1] + e2 * v[0, 2] * v[1, 2]
    p02 = e0 * v[0, 0] * v[2, 0] + e1 * v[0, 1] * v[2, 1] + e2 * v[0, 2] * v[2, 2]
    p12 = e0 * v[1, 0] * v[2, 0] + e1 * v[1, 1] * v[2, 1] + e2 * v[1, 2] * v[2, 2]
    return p00, p11, p22, p01, p02, p12


@wp.func
def _wp_ipc_val_load_k_f64(
    d: wp.float64, radius: wp.float64, stiffness: wp.float64, barrier_eps: wp.float64
) -> tuple[wp.float64, wp.float64, wp.float64]:
    """Exact C^2 IPC potential value, load (-dV/dd >= 0), and curvature (d^2V/dd^2 >= 0)."""
    if stiffness <= wp.float64(0.0) or radius <= wp.float64(0.0) or d >= radius:
        return wp.float64(0.0), wp.float64(0.0), wp.float64(0.0)
    d_min = barrier_eps * radius
    coeff = stiffness / wp.float64(3.0)
    if d >= d_min:
        d_s = wp.max(d, wp.float64(1.0e-12))
        pen = radius - d_s
        neg_log = -wp.log(d_s / radius)
        val = coeff * pen * pen * neg_log
        load = coeff * (wp.float64(2.0) * pen * neg_log + (pen * pen) / d_s)
        k_n = coeff * (
            wp.float64(2.0) * neg_log
            + wp.float64(4.0) * pen / d_s
            + (pen * pen) / (d_s * d_s)
        )
        return val, load, k_n
    pen_m = radius - d_min
    neg_log_m = -wp.log(barrier_eps)
    v0 = coeff * pen_m * pen_m * neg_log_m
    l0 = coeff * (wp.float64(2.0) * pen_m * neg_log_m + (pen_m * pen_m) / d_min)
    k0 = coeff * (
        wp.float64(2.0) * neg_log_m
        + wp.float64(4.0) * pen_m / d_min
        + (pen_m * pen_m) / (d_min * d_min)
    )
    delta = d_min - d
    val = v0 + l0 * delta + wp.float64(0.5) * k0 * delta * delta
    load = l0 + k0 * delta
    return val, load, k0


@wp.func
def _wp_friction_val_grad_h6_f64(
    rx: wp.float64,
    ry: wp.float64,
    rz: wp.float64,
    nx: wp.float64,
    ny: wp.float64,
    nz: wp.float64,
    fload: wp.float64,
    eps: wp.float64,
) -> tuple[
    wp.float64,
    wp.float64,
    wp.float64,
    wp.float64,
    wp.float64,
    wp.float64,
    wp.float64,
    wp.float64,
    wp.float64,
    wp.float64,
]:
    """Exact C^2 smoothed Coulomb friction: returns (val, gx, gy, gz, h00, h11, h22, h01, h02, h12)."""
    if eps <= wp.float64(0.0) or fload <= wp.float64(0.0):
        z = wp.float64(0.0)
        return z, z, z, z, z, z, z, z, z, z
    rn = rx * nx + ry * ny + rz * nz
    tx = rx - rn * nx
    ty = ry - rn * ny
    tz = rz - rn * nz
    td2 = tx * tx + ty * ty + tz * tz
    val = wp.float64(0.0)
    gx = wp.float64(0.0)
    gy = wp.float64(0.0)
    gz = wp.float64(0.0)
    k_orth = wp.float64(0.0)
    k_par = wp.float64(0.0)
    thx = wp.float64(0.0)
    thy = wp.float64(0.0)
    thz = wp.float64(0.0)
    t_pos = int(0)
    if td2 > wp.float64(1.0e-24):
        t_pos = int(1)
        td = wp.sqrt(td2)
        inv_td = wp.float64(1.0) / wp.max(td, wp.float64(1.0e-12))
        thx = tx * inv_td
        thy = ty * inv_td
        thz = tz * inv_td
        if td < eps:
            ratio = td / eps
            val = fload * (td2 / eps) * (wp.float64(1.0) - ratio / wp.float64(3.0))
            sg = fload * (wp.float64(2.0) / eps - td / (eps * eps))
            gx = sg * tx
            gy = sg * ty
            gz = sg * tz
            k_orth = (fload / eps) * (wp.float64(2.0) - ratio)
            k_par = (wp.float64(2.0) * fload / eps) * wp.max(wp.float64(1.0) - ratio, wp.float64(0.0))
        else:
            val = fload * (td - eps / wp.float64(3.0))
            sg = fload / td
            gx = sg * tx
            gy = sg * ty
            gz = sg * tz
            k_orth = fload / wp.max(td, eps)
            k_par = wp.float64(0.0)
    else:
        k_orth = (wp.float64(2.0) * fload) / eps
        k_par = k_orth

    dk = wp.where(t_pos != 0, k_par - k_orth, wp.float64(0.0))
    h00 = k_orth * (wp.float64(1.0) - nx * nx) + dk * thx * thx
    h11 = k_orth * (wp.float64(1.0) - ny * ny) + dk * thy * thy
    h22 = k_orth * (wp.float64(1.0) - nz * nz) + dk * thz * thz
    h01 = -k_orth * nx * ny + dk * thx * thy
    h02 = -k_orth * nx * nz + dk * thx * thz
    h12 = -k_orth * ny * nz + dk * thy * thz
    return val, gx, gy, gz, h00, h11, h22, h01, h02, h12


@wp.func
def _wp_friction_val_only_f64(
    rx: wp.float64,
    ry: wp.float64,
    rz: wp.float64,
    nx: wp.float64,
    ny: wp.float64,
    nz: wp.float64,
    fload: wp.float64,
    eps: wp.float64,
) -> wp.float64:
    if eps <= wp.float64(0.0) or fload <= wp.float64(0.0):
        return wp.float64(0.0)
    rn = rx * nx + ry * ny + rz * nz
    tx = rx - rn * nx
    ty = ry - rn * ny
    tz = rz - rn * nz
    td2 = tx * tx + ty * ty + tz * tz
    if td2 <= wp.float64(1.0e-24):
        return wp.float64(0.0)
    td = wp.sqrt(td2)
    if td < eps:
        return fload * (td2 / eps) * (wp.float64(1.0) - td / (wp.float64(3.0) * eps))
    return fload * (td - eps / wp.float64(3.0))


@wp.func
def _wp_obb_sd_full_f64(
    px: wp.float64,
    py: wp.float64,
    pz: wp.float64,
    cx: wp.float64,
    cy: wp.float64,
    cz: wp.float64,
    ai00: wp.float64,
    ai01: wp.float64,
    ai02: wp.float64,
    ai10: wp.float64,
    ai11: wp.float64,
    ai12: wp.float64,
    ai20: wp.float64,
    ai21: wp.float64,
    ai22: wp.float64,
    hx: wp.float64,
    hy: wp.float64,
    hz: wp.float64,
) -> tuple[
    wp.float64,  # sd
    wp.float64,
    wp.float64,
    wp.float64,  # n_world
    wp.float64,
    wp.float64,
    wp.float64,  # g_p = d(sd)/dp
    wp.float64,
    wp.float64,
    wp.float64,  # p_loc
    wp.float64,
    wp.float64,
    wp.float64,  # p_cp_loc
]:
    """Exact differentiable OBB signed distance, unit outward normal, and exact gradient d(sd)/dp."""
    dx = px - cx
    dy = py - cy
    dz = pz - cz
    plx = ai00 * dx + ai01 * dy + ai02 * dz
    ply = ai10 * dx + ai11 * dy + ai12 * dz
    plz = ai20 * dx + ai21 * dy + ai22 * dz

    qx = wp.abs(plx) - hx
    qy = wp.abs(ply) - hy
    qz = wp.abs(plz) - hz
    qpx = wp.max(qx, wp.float64(0.0))
    qpy = wp.max(qy, wp.float64(0.0))
    qpz = wp.max(qz, wp.float64(0.0))
    out_d2 = qpx * qpx + qpy * qpy + qpz * qpz

    spx = wp.where(plx >= wp.float64(0.0), wp.float64(1.0), wp.float64(-1.0))
    spy = wp.where(ply >= wp.float64(0.0), wp.float64(1.0), wp.float64(-1.0))
    spz = wp.where(plz >= wp.float64(0.0), wp.float64(1.0), wp.float64(-1.0))

    cpx = wp.clamp(plx, -hx, hx)
    cpy = wp.clamp(ply, -hy, hy)
    cpz = wp.clamp(plz, -hz, hz)

    sd = wp.float64(0.0)
    nlx = wp.float64(0.0)
    nly = wp.float64(0.0)
    nlz = wp.float64(0.0)
    glx = wp.float64(0.0)
    gly = wp.float64(0.0)
    glz = wp.float64(0.0)

    if out_d2 > wp.float64(1.0e-22):
        eps_reg = wp.float64(1.0e-10)
        r_reg = wp.sqrt(out_d2 + eps_reg * eps_reg)
        sd = r_reg - eps_reg
        inv_r_reg = wp.float64(1.0) / r_reg
        glx = spx * qpx * inv_r_reg
        gly = spy * qpy * inv_r_reg
        glz = spz * qpz * inv_r_reg
        inv_r_n = wp.float64(1.0) / wp.sqrt(wp.max(out_d2, wp.float64(1.0e-24)))
        nlx = spx * qpx * inv_r_n
        nly = spy * qpy * inv_r_n
        nlz = spz * qpz * inv_r_n
    else:
        # Interior (or on boundary): argmax matches PyTorch max/argmax tie-break (0, 1, 2)
        if qx >= qy and qx >= qz:
            sd = wp.min(qx, wp.float64(0.0))
            nlx = spx
            if qx <= wp.float64(0.0):
                glx = spx
        elif qy >= qz:
            sd = wp.min(qy, wp.float64(0.0))
            nly = spy
            if qy <= wp.float64(0.0):
                gly = spy
        else:
            sd = wp.min(qz, wp.float64(0.0))
            nlz = spz
            if qz <= wp.float64(0.0):
                glz = spz

    # A^{-T} @ g_loc and A^{-T} @ n_loc
    gpx = ai00 * glx + ai10 * gly + ai20 * glz
    gpy = ai01 * glx + ai11 * gly + ai21 * glz
    gpz = ai02 * glx + ai12 * gly + ai22 * glz

    ncx = ai00 * nlx + ai10 * nly + ai20 * nlz
    ncy = ai01 * nlx + ai11 * nly + ai21 * nlz
    ncz = ai02 * nlx + ai12 * nly + ai22 * nlz
    inv_nc = wp.float64(1.0) / wp.max(wp.sqrt(ncx * ncx + ncy * ncy + ncz * ncz), wp.float64(1.0e-12))
    return (
        sd,
        ncx * inv_nc,
        ncy * inv_nc,
        ncz * inv_nc,
        gpx,
        gpy,
        gpz,
        plx,
        ply,
        plz,
        cpx,
        cpy,
        cpz,
    )


@wp.func
def _wp_obb_sd_only_f64(
    px: wp.float64,
    py: wp.float64,
    pz: wp.float64,
    cx: wp.float64,
    cy: wp.float64,
    cz: wp.float64,
    ai00: wp.float64,
    ai01: wp.float64,
    ai02: wp.float64,
    ai10: wp.float64,
    ai11: wp.float64,
    ai12: wp.float64,
    ai20: wp.float64,
    ai21: wp.float64,
    ai22: wp.float64,
    hx: wp.float64,
    hy: wp.float64,
    hz: wp.float64,
) -> wp.float64:
    dx = px - cx
    dy = py - cy
    dz = pz - cz
    plx = ai00 * dx + ai01 * dy + ai02 * dz
    ply = ai10 * dx + ai11 * dy + ai12 * dz
    plz = ai20 * dx + ai21 * dy + ai22 * dz
    qx = wp.abs(plx) - hx
    qy = wp.abs(ply) - hy
    qz = wp.abs(plz) - hz
    qpx = wp.max(qx, wp.float64(0.0))
    qpy = wp.max(qy, wp.float64(0.0))
    qpz = wp.max(qz, wp.float64(0.0))
    out_d2 = qpx * qpx + qpy * qpy + qpz * qpz
    if out_d2 > wp.float64(1.0e-22):
        eps_reg = wp.float64(1.0e-10)
        return wp.sqrt(out_d2 + eps_reg * eps_reg) - eps_reg
    return wp.min(wp.max(qx, wp.max(qy, qz)), wp.float64(0.0))


# ==============================================================================================
# Part 1: Fused DynamicContactSAAMG Warp Kernels
# ==============================================================================================


@wp.kernel
def dc_accumulate_stencil_diags_kernel(
    st_nodes: wp.array2d[wp.int64],
    st_weights_in: wp.array2d[wp.float64],
    st_k33_in: wp.array3d[wp.float64],
    st_valid: wp.array[wp.uint8],
    has_valid: int,
    node_to_clq: wp.array[wp.int64],
    node_to_slot: wp.array[wp.int64],
    s_width: int,
    b_clq: int,
    dyn_diag: wp.array3d[wp.float64],
    abd_stencil_h12: wp.array3d[wp.float64],
    st_weights_out: wp.array2d[wp.float64],
    st_k33_out: wp.array3d[wp.float64],
):
    """Single-launch stencil PSD safeguard + dyn_diag + exact ABD 12x12 condensation."""
    m = wp.tid()
    vmask = wp.float64(1.0)
    if has_valid != 0 and st_valid[m] == wp.uint8(0):
        vmask = wp.float64(0.0)

    a00, a11, a22, a01, a02, a12 = _wp_psd_safeguard3x3_f64(
        st_k33_in[m, 0, 0],
        st_k33_in[m, 0, 1],
        st_k33_in[m, 0, 2],
        st_k33_in[m, 1, 0],
        st_k33_in[m, 1, 1],
        st_k33_in[m, 1, 2],
        st_k33_in[m, 2, 0],
        st_k33_in[m, 2, 1],
        st_k33_in[m, 2, 2],
    )
    a00 = a00 * vmask
    a11 = a11 * vmask
    a22 = a22 * vmask
    a01 = a01 * vmask
    a02 = a02 * vmask
    a12 = a12 * vmask

    st_k33_out[m, 0, 0] = a00
    st_k33_out[m, 1, 1] = a11
    st_k33_out[m, 2, 2] = a22
    st_k33_out[m, 0, 1] = a01
    st_k33_out[m, 1, 0] = a01
    st_k33_out[m, 0, 2] = a02
    st_k33_out[m, 2, 0] = a02
    st_k33_out[m, 1, 2] = a12
    st_k33_out[m, 2, 1] = a12

    for k in range(s_width):
        wk = st_weights_in[m, k] * vmask
        st_weights_out[m, k] = wk
        if wk != wp.float64(0.0):
            nk = int(st_nodes[m, k])
            w2 = wk * wk
            wp.atomic_add(dyn_diag, nk, 0, 0, w2 * a00)
            wp.atomic_add(dyn_diag, nk, 1, 1, w2 * a11)
            wp.atomic_add(dyn_diag, nk, 2, 2, w2 * a22)
            wp.atomic_add(dyn_diag, nk, 0, 1, w2 * a01)
            wp.atomic_add(dyn_diag, nk, 1, 0, w2 * a01)
            wp.atomic_add(dyn_diag, nk, 0, 2, w2 * a02)
            wp.atomic_add(dyn_diag, nk, 2, 0, w2 * a02)
            wp.atomic_add(dyn_diag, nk, 1, 2, w2 * a12)
            wp.atomic_add(dyn_diag, nk, 2, 1, w2 * a12)

    if b_clq > 0 and vmask != wp.float64(0.0):
        for k in range(s_width):
            wk = st_weights_in[m, k] * vmask
            if wk == wp.float64(0.0):
                continue
            nk = int(st_nodes[m, k])
            ck = int(node_to_clq[nk])
            if ck < 0:
                continue
            sk = int(node_to_slot[nk]) * 3
            for l_idx in range(s_width):
                wl = st_weights_in[m, l_idx] * vmask
                if wl == wp.float64(0.0):
                    continue
                nl = int(st_nodes[m, l_idx])
                if int(node_to_clq[nl]) != ck:
                    continue
                sl = int(node_to_slot[nl]) * 3
                wkl = wk * wl
                wp.atomic_add(abd_stencil_h12, ck, sk + 0, sl + 0, wkl * a00)
                wp.atomic_add(abd_stencil_h12, ck, sk + 0, sl + 1, wkl * a01)
                wp.atomic_add(abd_stencil_h12, ck, sk + 0, sl + 2, wkl * a02)
                wp.atomic_add(abd_stencil_h12, ck, sk + 1, sl + 0, wkl * a01)
                wp.atomic_add(abd_stencil_h12, ck, sk + 1, sl + 1, wkl * a11)
                wp.atomic_add(abd_stencil_h12, ck, sk + 1, sl + 2, wkl * a12)
                wp.atomic_add(abd_stencil_h12, ck, sk + 2, sl + 0, wkl * a02)
                wp.atomic_add(abd_stencil_h12, ck, sk + 2, sl + 1, wkl * a12)
                wp.atomic_add(abd_stencil_h12, ck, sk + 2, sl + 2, wkl * a22)


@wp.kernel
def dc_stiff_contact_reagg_kernel(
    st_nodes: wp.array2d[wp.int64],
    st_weights: wp.array2d[wp.float64],
    st_k33: wp.array3d[wp.float64],
    f2c_base: wp.array[wp.int64],
    frob_v: wp.array[wp.float64],
    c_stiff_avg: wp.array[wp.float64],
    s_width: int,
    score_nc: wp.array2d[wp.float64],
):
    """Single-launch StiffGIPC stiffness-norm dynamic contact re-aggregation scoring."""
    m = wp.tid()
    kf2 = wp.float64(0.0)
    for a in range(3):
        for b in range(3):
            v = st_k33[m, a, b]
            kf2 = kf2 + v * v
    if kf2 <= wp.float64(0.0):
        return
    k_frob = wp.sqrt(kf2)

    for k in range(s_width):
        wk = wp.abs(st_weights[m, k])
        if wk <= wp.float64(1.0e-12):
            continue
        nk = int(st_nodes[m, k])
        ck = int(f2c_base[nk])
        f_nk = frob_v[nk]
        cs_ck = c_stiff_avg[ck]
        for l_idx in range(s_width):
            if k == l_idx:
                continue
            wl = wp.abs(st_weights[m, l_idx])
            if wl <= wp.float64(1.0e-12):
                continue
            nl = int(st_nodes[m, l_idx])
            cl = int(f2c_base[nl])
            if ck == cl:
                continue
            cs_cl = c_stiff_avg[cl]
            stiffer = (cs_cl > wp.float64(1.05) * cs_ck) or (
                (cs_cl >= wp.float64(0.95) * cs_ck) and (cl < ck)
            )
            if not stiffer:
                continue
            denom = wp.max(wp.sqrt(f_nk * frob_v[nl]), wp.float64(1.0e-12))
            s_ij = (wk * wl * k_frob) / denom
            wp.atomic_add(score_nc, nk, cl, s_ij)


@wp.kernel
def dc_assemble_dv_stencils_kernel(
    st_nodes: wp.array2d[wp.int64],
    st_weights: wp.array2d[wp.float64],
    st_k33: wp.array3d[wp.float64],
    s_width: int,
    d_v: wp.array3d[wp.float64],
):
    """Single-launch sparse stencil diagonal scatter into d_v (skips zero weights & inactive stencils)."""
    m = wp.tid()
    k00 = st_k33[m, 0, 0]
    k01 = st_k33[m, 0, 1]
    k02 = st_k33[m, 0, 2]
    k10 = st_k33[m, 1, 0]
    k11 = st_k33[m, 1, 1]
    k12 = st_k33[m, 1, 2]
    k20 = st_k33[m, 2, 0]
    k21 = st_k33[m, 2, 1]
    k22 = st_k33[m, 2, 2]
    z0 = wp.float64(0.0)
    if k00 == z0 and k11 == z0 and k22 == z0 and k01 == z0 and k02 == z0 and k12 == z0:
        return
    for s in range(s_width):
        ws = st_weights[m, s]
        if ws == z0:
            continue
        w2 = ws * ws
        ns = int(st_nodes[m, s])
        wp.atomic_add(d_v, ns, 0, 0, w2 * k00)
        wp.atomic_add(d_v, ns, 0, 1, w2 * k01)
        wp.atomic_add(d_v, ns, 0, 2, w2 * k02)
        wp.atomic_add(d_v, ns, 1, 0, w2 * k10)
        wp.atomic_add(d_v, ns, 1, 1, w2 * k11)
        wp.atomic_add(d_v, ns, 1, 2, w2 * k12)
        wp.atomic_add(d_v, ns, 2, 0, w2 * k20)
        wp.atomic_add(d_v, ns, 2, 1, w2 * k21)
        wp.atomic_add(d_v, ns, 2, 2, w2 * k22)


@wp.kernel
def dc_assemble_dchain_stencils_kernel(
    st_nodes: wp.array2d[wp.int64],
    st_weights: wp.array2d[wp.float64],
    st_k33: wp.array3d[wp.float64],
    node_to_clq: wp.array[wp.int64],
    node_to_slot: wp.array[wp.int64],
    s_width: int,
    n_abd: int,
    d_chain_4b: wp.array3d[wp.float64],
):
    """Single-launch sparse ABD-chain stencil assembly (skips all non-ABD & zero-weight slots)."""
    m = wp.tid()
    k00 = st_k33[m, 0, 0]
    k01 = st_k33[m, 0, 1]
    k02 = st_k33[m, 0, 2]
    k10 = st_k33[m, 1, 0]
    k11 = st_k33[m, 1, 1]
    k12 = st_k33[m, 1, 2]
    k20 = st_k33[m, 2, 0]
    k21 = st_k33[m, 2, 1]
    k22 = st_k33[m, 2, 2]
    z0 = wp.float64(0.0)
    if k00 == z0 and k11 == z0 and k22 == z0 and k01 == z0 and k02 == z0 and k12 == z0:
        return
    for si in range(s_width):
        wi = st_weights[m, si]
        if wi == z0:
            continue
        ni = int(st_nodes[m, si])
        ci = int(node_to_clq[ni])
        if ci < 0:
            continue
        bi = ci * 4 + int(node_to_slot[ni])
        for sj in range(s_width):
            wj = st_weights[m, sj]
            if wj == z0:
                continue
            nj = int(st_nodes[m, sj])
            cj = int(node_to_clq[nj])
            if cj < 0:
                continue
            bj = cj * 4 + int(node_to_slot[nj])
            w2 = wi * wj
            idx = bi * n_abd + bj
            wp.atomic_add(d_chain_4b, idx, 0, 0, w2 * k00)
            wp.atomic_add(d_chain_4b, idx, 0, 1, w2 * k01)
            wp.atomic_add(d_chain_4b, idx, 0, 2, w2 * k02)
            wp.atomic_add(d_chain_4b, idx, 1, 0, w2 * k10)
            wp.atomic_add(d_chain_4b, idx, 1, 1, w2 * k11)
            wp.atomic_add(d_chain_4b, idx, 1, 2, w2 * k12)
            wp.atomic_add(d_chain_4b, idx, 2, 0, w2 * k20)
            wp.atomic_add(d_chain_4b, idx, 2, 1, w2 * k21)
            wp.atomic_add(d_chain_4b, idx, 2, 2, w2 * k22)


mat36d = wp.types.matrix(shape=(3, 6), dtype=wp.float64)


@wp.kernel
def dc_assemble_coarse_stencils_kernel(
    st_nodes: wp.array2d[wp.int64],
    st_weights: wp.array2d[wp.float64],
    st_k33: wp.array3d[wp.float64],
    b_i: wp.array3d[wp.float64],
    f2c: wp.array[wp.int64],
    s_width: int,
    c_cnt: int,
    a_blk: wp.array3d[wp.float64],
):
    """Single-launch cluster-collapsed 6-DOF coarse Galerkin stencil projection (~30x fewer atomics!)."""
    m = wp.tid()
    k00 = st_k33[m, 0, 0]
    k01 = st_k33[m, 0, 1]
    k02 = st_k33[m, 0, 2]
    k10 = st_k33[m, 1, 0]
    k11 = st_k33[m, 1, 1]
    k12 = st_k33[m, 1, 2]
    k20 = st_k33[m, 2, 0]
    k21 = st_k33[m, 2, 1]
    k22 = st_k33[m, 2, 2]
    z0 = wp.float64(0.0)
    if k00 == z0 and k11 == z0 and k22 == z0 and k01 == z0 and k02 == z0 and k12 == z0:
        return

    # Collapse up to 8 stencil slots onto distinct coarse clusters (typically only 1 or 2 clusters!)
    # Each cluster d has U_d in R^{3x6}; since each stencil has <= 8 slots and usually <= 2 clusters,
    # store up to 4 distinct clusters in registers (fall back to direct loop only if > 4 clusters).
    c0 = int(-1)
    c1 = int(-1)
    c2 = int(-1)
    c3 = int(-1)
    n_cl = int(0)
    overflow = int(0)
    for k in range(s_width):
        wk = st_weights[m, k]
        if wk == z0:
            continue
        ck = int(f2c[int(st_nodes[m, k])])
        if ck == c0 or ck == c1 or ck == c2 or ck == c3:
            continue
        if n_cl == 0:
            c0 = ck
            n_cl = 1
        elif n_cl == 1:
            c1 = ck
            n_cl = 2
        elif n_cl == 2:
            c2 = ck
            n_cl = 3
        elif n_cl == 3:
            c3 = ck
            n_cl = 4
        else:
            overflow = 1
            break

    if overflow != 0:
        for k in range(s_width):
            wk = st_weights[m, k]
            if wk == z0:
                continue
            nk = int(st_nodes[m, k])
            ck = int(f2c[nk])
            for l_idx in range(s_width):
                wl = st_weights[m, l_idx]
                if wl == z0:
                    continue
                nl = int(st_nodes[m, l_idx])
                cl = int(f2c[nl])
                wkl = wk * wl
                blk_idx = ck * c_cnt + cl
                for c_col in range(6):
                    b0 = b_i[nl, 0, c_col]
                    b1 = b_i[nl, 1, c_col]
                    b2 = b_i[nl, 2, c_col]
                    v0 = k00 * b0 + k01 * b1 + k02 * b2
                    v1 = k10 * b0 + k11 * b1 + k12 * b2
                    v2 = k20 * b0 + k21 * b1 + k22 * b2
                    for r_row in range(6):
                        g_val = wkl * (b_i[nk, 0, r_row] * v0 + b_i[nk, 1, r_row] * v1 + b_i[nk, 2, r_row] * v2)
                        if g_val != z0:
                            wp.atomic_add(a_blk, blk_idx, r_row, c_col, g_val)
        return

    # Fast collapsed cluster path (1..4 clusters -> 1..16 blocks instead of 64, ~30-100x fewer atomics!)
    for d1 in range(n_cl):
        cd1 = c0
        if d1 == 1:
            cd1 = c1
        elif d1 == 2:
            cd1 = c2
        elif d1 == 3:
            cd1 = c3
        # Compute U1 = sum_{k: f2c==cd1} w_k B_{n_k} (3x6)
        u1 = mat36d()
        for k in range(s_width):
            wk = st_weights[m, k]
            if wk == z0:
                continue
            nk = int(st_nodes[m, k])
            if int(f2c[nk]) != cd1:
                continue
            for col in range(6):
                u1[0, col] = u1[0, col] + wk * b_i[nk, 0, col]
                u1[1, col] = u1[1, col] + wk * b_i[nk, 1, col]
                u1[2, col] = u1[2, col] + wk * b_i[nk, 2, col]

        for d2 in range(d1, n_cl):
            cd2 = c0
            if d2 == 1:
                cd2 = c1
            elif d2 == 2:
                cd2 = c2
            elif d2 == 3:
                cd2 = c3
            if d2 == d1:
                blk_ii = cd1 * c_cnt + cd1
                for c_col in range(6):
                    b0 = u1[0, c_col]
                    b1 = u1[1, c_col]
                    b2 = u1[2, c_col]
                    v0 = k00 * b0 + k01 * b1 + k02 * b2
                    v1 = k10 * b0 + k11 * b1 + k12 * b2
                    v2 = k20 * b0 + k21 * b1 + k22 * b2
                    for r_row in range(c_col, 6):
                        g_val = u1[0, r_row] * v0 + u1[1, r_row] * v1 + u1[2, r_row] * v2
                        if g_val != z0:
                            wp.atomic_add(a_blk, blk_ii, r_row, c_col, g_val)
                            if r_row != c_col:
                                wp.atomic_add(a_blk, blk_ii, c_col, r_row, g_val)
            else:
                u2 = mat36d()
                for k in range(s_width):
                    wk = st_weights[m, k]
                    if wk == z0:
                        continue
                    nk = int(st_nodes[m, k])
                    if int(f2c[nk]) != cd2:
                        continue
                    for col in range(6):
                        u2[0, col] = u2[0, col] + wk * b_i[nk, 0, col]
                        u2[1, col] = u2[1, col] + wk * b_i[nk, 1, col]
                        u2[2, col] = u2[2, col] + wk * b_i[nk, 2, col]
                blk_12 = cd1 * c_cnt + cd2
                blk_21 = cd2 * c_cnt + cd1
                for c_col in range(6):
                    b0 = u2[0, c_col]
                    b1 = u2[1, c_col]
                    b2 = u2[2, c_col]
                    v0 = k00 * b0 + k01 * b1 + k02 * b2
                    v1 = k10 * b0 + k11 * b1 + k12 * b2
                    v2 = k20 * b0 + k21 * b1 + k22 * b2
                    for r_row in range(6):
                        g_val = u1[0, r_row] * v0 + u1[1, r_row] * v1 + u1[2, r_row] * v2
                        if g_val != z0:
                            wp.atomic_add(a_blk, blk_12, r_row, c_col, g_val)
                            wp.atomic_add(a_blk, blk_21, c_col, r_row, g_val)


@wp.kernel
def dc_eigh3x3_kernel(
    mat_in: wp.array3d[wp.float64],
    ev_out: wp.array2d[wp.float64],
    vec_out: wp.array3d[wp.float64],
):
    """Exact O(3)-equivariant 3x3 symmetric eigendecomposition (ascending eigenvalues, zero syncs)."""
    i = wp.tid()
    a00 = mat_in[i, 0, 0]
    a11 = mat_in[i, 1, 1]
    a22 = mat_in[i, 2, 2]
    a01 = wp.float64(0.5) * (mat_in[i, 0, 1] + mat_in[i, 1, 0])
    a02 = wp.float64(0.5) * (mat_in[i, 0, 2] + mat_in[i, 2, 0])
    a12 = wp.float64(0.5) * (mat_in[i, 1, 2] + mat_in[i, 2, 1])

    v00 = wp.float64(1.0)
    v01 = wp.float64(0.0)
    v02 = wp.float64(0.0)
    v10 = wp.float64(0.0)
    v11 = wp.float64(1.0)
    v12 = wp.float64(0.0)
    v20 = wp.float64(0.0)
    v21 = wp.float64(0.0)
    v22 = wp.float64(1.0)

    for _sw in range(6):
        if wp.abs(a01) > wp.float64(1.0e-30):
            tau = (a11 - a00) / (wp.float64(2.0) * a01)
            t = wp.where(
                tau >= wp.float64(0.0),
                wp.float64(1.0) / (tau + wp.sqrt(wp.float64(1.0) + tau * tau)),
                wp.float64(-1.0) / (-tau + wp.sqrt(wp.float64(1.0) + tau * tau)),
            )
            c = wp.float64(1.0) / wp.sqrt(wp.float64(1.0) + t * t)
            s = t * c
            a00 = a00 - t * a01
            a11 = a11 + t * a01
            a01 = wp.float64(0.0)
            na02 = c * a02 - s * a12
            na12 = s * a02 + c * a12
            a02 = na02
            a12 = na12
            nv00 = c * v00 - s * v01
            nv01 = s * v00 + c * v01
            v00 = nv00
            v01 = nv01
            nv10 = c * v10 - s * v11
            nv11 = s * v10 + c * v11
            v10 = nv10
            v11 = nv11
            nv20 = c * v20 - s * v21
            nv21 = s * v20 + c * v21
            v20 = nv20
            v21 = nv21
        if wp.abs(a02) > wp.float64(1.0e-30):
            tau = (a22 - a00) / (wp.float64(2.0) * a02)
            t = wp.where(
                tau >= wp.float64(0.0),
                wp.float64(1.0) / (tau + wp.sqrt(wp.float64(1.0) + tau * tau)),
                wp.float64(-1.0) / (-tau + wp.sqrt(wp.float64(1.0) + tau * tau)),
            )
            c = wp.float64(1.0) / wp.sqrt(wp.float64(1.0) + t * t)
            s = t * c
            a00 = a00 - t * a02
            a22 = a22 + t * a02
            a02 = wp.float64(0.0)
            na01 = c * a01 - s * a12
            na12 = s * a01 + c * a12
            a01 = na01
            a12 = na12
            nv00 = c * v00 - s * v02
            nv02 = s * v00 + c * v02
            v00 = nv00
            v02 = nv02
            nv10 = c * v10 - s * v12
            nv12 = s * v10 + c * v12
            v10 = nv10
            v12 = nv12
            nv20 = c * v20 - s * v22
            nv22 = s * v20 + c * v22
            v20 = nv20
            v22 = nv22
        if wp.abs(a12) > wp.float64(1.0e-30):
            tau = (a22 - a11) / (wp.float64(2.0) * a12)
            t = wp.where(
                tau >= wp.float64(0.0),
                wp.float64(1.0) / (tau + wp.sqrt(wp.float64(1.0) + tau * tau)),
                wp.float64(-1.0) / (-tau + wp.sqrt(wp.float64(1.0) + tau * tau)),
            )
            c = wp.float64(1.0) / wp.sqrt(wp.float64(1.0) + t * t)
            s = t * c
            a11 = a11 - t * a12
            a22 = a22 + t * a12
            a12 = wp.float64(0.0)
            na01 = c * a01 - s * a02
            na02 = s * a01 + c * a02
            a01 = na01
            a02 = na02
            nv01 = c * v01 - s * v02
            nv02 = s * v01 + c * v02
            v01 = nv01
            v02 = nv02
            nv11 = c * v11 - s * v12
            nv12 = s * v11 + c * v12
            v11 = nv11
            v12 = nv12
            nv21 = c * v21 - s * v22
            nv22 = s * v21 + c * v22
            v21 = nv21
            v22 = nv22

    # Sort eigenvalues ascending (0 <= 1 <= 2) with corresponding columns of V
    if a00 > a11:
        tmp = a00
        a00 = a11
        a11 = tmp
        t0 = v00
        v00 = v01
        v01 = t0
        t1 = v10
        v10 = v11
        v11 = t1
        t2 = v20
        v20 = v21
        v21 = t2
    if a11 > a22:
        tmp = a11
        a11 = a22
        a22 = tmp
        t0 = v01
        v01 = v02
        v02 = t0
        t1 = v11
        v11 = v12
        v12 = t1
        t2 = v21
        v21 = v22
        v22 = t2
    if a00 > a11:
        tmp = a00
        a00 = a11
        a11 = tmp
        t0 = v00
        v00 = v01
        v01 = t0
        t1 = v10
        v10 = v11
        v11 = t1
        t2 = v20
        v20 = v21
        v21 = t2

    ev_out[i, 0] = a00
    ev_out[i, 1] = a11
    ev_out[i, 2] = a22
    vec_out[i, 0, 0] = v00
    vec_out[i, 0, 1] = v01
    vec_out[i, 0, 2] = v02
    vec_out[i, 1, 0] = v10
    vec_out[i, 1, 1] = v11
    vec_out[i, 1, 2] = v12
    vec_out[i, 2, 0] = v20
    vec_out[i, 2, 1] = v21
    vec_out[i, 2, 2] = v22


@wp.func
def _wp_eigh3x3_sym_f64(
    m00: wp.float64,
    m11: wp.float64,
    m22: wp.float64,
    m01: wp.float64,
    m02: wp.float64,
    m12: wp.float64,
) -> tuple[
    wp.float64,
    wp.float64,
    wp.float64,
    wp.float64,
    wp.float64,
    wp.float64,
    wp.float64,
    wp.float64,
    wp.float64,
    wp.float64,
    wp.float64,
    wp.float64,
]:
    """Exact 6-sweep 3x3 symmetric float64 Jacobi eigendecomposition (ascending eigenvalues).

    Returns ``(e0, e1, e2, v00, v10, v20, v01, v11, v21, v02, v12, v22)`` where column ``k``
    is ``(v0k, v1k, v2k)``.
    """
    a00 = m00
    a11 = m11
    a22 = m22
    a01 = m01
    a02 = m02
    a12 = m12
    v00 = wp.float64(1.0)
    v01 = wp.float64(0.0)
    v02 = wp.float64(0.0)
    v10 = wp.float64(0.0)
    v11 = wp.float64(1.0)
    v12 = wp.float64(0.0)
    v20 = wp.float64(0.0)
    v21 = wp.float64(0.0)
    v22 = wp.float64(1.0)

    for _sw in range(6):
        if wp.abs(a01) > wp.float64(1.0e-30):
            tau = (a11 - a00) / (wp.float64(2.0) * a01)
            t = wp.where(
                tau >= wp.float64(0.0),
                wp.float64(1.0) / (tau + wp.sqrt(wp.float64(1.0) + tau * tau)),
                wp.float64(-1.0) / (-tau + wp.sqrt(wp.float64(1.0) + tau * tau)),
            )
            c = wp.float64(1.0) / wp.sqrt(wp.float64(1.0) + t * t)
            s = t * c
            a00 = a00 - t * a01
            a11 = a11 + t * a01
            a01 = wp.float64(0.0)
            na02 = c * a02 - s * a12
            na12 = s * a02 + c * a12
            a02 = na02
            a12 = na12
            nv00 = c * v00 - s * v01
            nv01 = s * v00 + c * v01
            v00 = nv00
            v01 = nv01
            nv10 = c * v10 - s * v11
            nv11 = s * v10 + c * v11
            v10 = nv10
            v11 = nv11
            nv20 = c * v20 - s * v21
            nv21 = s * v20 + c * v21
            v20 = nv20
            v21 = nv21
        if wp.abs(a02) > wp.float64(1.0e-30):
            tau = (a22 - a00) / (wp.float64(2.0) * a02)
            t = wp.where(
                tau >= wp.float64(0.0),
                wp.float64(1.0) / (tau + wp.sqrt(wp.float64(1.0) + tau * tau)),
                wp.float64(-1.0) / (-tau + wp.sqrt(wp.float64(1.0) + tau * tau)),
            )
            c = wp.float64(1.0) / wp.sqrt(wp.float64(1.0) + t * t)
            s = t * c
            a00 = a00 - t * a02
            a22 = a22 + t * a02
            a02 = wp.float64(0.0)
            na01 = c * a01 - s * a12
            na12 = s * a01 + c * a12
            a01 = na01
            a12 = na12
            nv00 = c * v00 - s * v02
            nv02 = s * v00 + c * v02
            v00 = nv00
            v02 = nv02
            nv10 = c * v10 - s * v12
            nv12 = s * v10 + c * v12
            v10 = nv10
            v12 = nv12
            nv20 = c * v20 - s * v22
            nv22 = s * v20 + c * v22
            v20 = nv20
            v22 = nv22
        if wp.abs(a12) > wp.float64(1.0e-30):
            tau = (a22 - a11) / (wp.float64(2.0) * a12)
            t = wp.where(
                tau >= wp.float64(0.0),
                wp.float64(1.0) / (tau + wp.sqrt(wp.float64(1.0) + tau * tau)),
                wp.float64(-1.0) / (-tau + wp.sqrt(wp.float64(1.0) + tau * tau)),
            )
            c = wp.float64(1.0) / wp.sqrt(wp.float64(1.0) + t * t)
            s = t * c
            a11 = a11 - t * a12
            a22 = a22 + t * a12
            a12 = wp.float64(0.0)
            na01 = c * a01 - s * a02
            na02 = s * a01 + c * a02
            a01 = na01
            a02 = na02
            nv01 = c * v01 - s * v02
            nv02 = s * v01 + c * v02
            v01 = nv01
            v02 = nv02
            nv11 = c * v11 - s * v12
            nv12 = s * v11 + c * v12
            v11 = nv11
            v12 = nv12
            nv21 = c * v21 - s * v22
            nv22 = s * v21 + c * v22
            v21 = nv21
            v22 = nv22

    if a00 > a11:
        tmp = a00
        a00 = a11
        a11 = tmp
        t0 = v00
        v00 = v01
        v01 = t0
        t1 = v10
        v10 = v11
        v11 = t1
        t2 = v20
        v20 = v21
        v21 = t2
    if a11 > a22:
        tmp = a11
        a11 = a22
        a22 = tmp
        t0 = v01
        v01 = v02
        v02 = t0
        t1 = v11
        v11 = v12
        v12 = t1
        t2 = v21
        v21 = v22
        v22 = t2
    if a00 > a11:
        tmp = a00
        a00 = a11
        a11 = tmp
        t0 = v00
        v00 = v01
        v01 = t0
        t1 = v10
        v10 = v11
        v11 = t1
        t2 = v20
        v20 = v21
        v21 = t2

    return a00, a11, a22, v00, v10, v20, v01, v11, v21, v02, v12, v22


@wp.func
def _dc_tred2_tql2_soa_f64(
    b: int,
    dim: int,
    work_z: wp.array3d[wp.float64],  # (D_max, D_max, B) symmetric input -> orthonormal eigenvectors
    work_d: wp.array2d[wp.float64],  # (D_max, B) eigenvalues output
    work_e: wp.array2d[wp.float64],  # (D_max, B) subdiagonal scratch
):
    """Exact FP64 EISPACK Householder tridiagonalization (tred2) + Wilkinson-shift QL (tql2)."""
    z0 = wp.float64(0.0)
    one = wp.float64(1.0)
    two = wp.float64(2.0)

    for ii in range(dim - 1):
        i = (dim - 1) - ii
        l = i - 1
        h = z0
        scale = z0
        if l > 0:
            for k in range(i):
                scale = scale + wp.abs(work_z[i, k, b])
            if scale == z0:
                work_e[i, b] = work_z[i, l, b]
            else:
                inv_s = one / scale
                for k in range(i):
                    val = work_z[i, k, b] * inv_s
                    work_z[i, k, b] = val
                    h = h + val * val
                f = work_z[i, l, b]
                g = wp.where(f >= z0, -wp.sqrt(h), wp.sqrt(h))
                work_e[i, b] = scale * g
                h = h - f * g
                work_z[i, l, b] = f - g
                f_acc = z0
                inv_h = one / h
                for j in range(i):
                    work_z[j, i, b] = work_z[i, j, b] * inv_h
                    g_acc = z0
                    for k in range(j + 1):
                        g_acc = g_acc + work_z[j, k, b] * work_z[i, k, b]
                    for k in range(j + 1, i):
                        g_acc = g_acc + work_z[k, j, b] * work_z[i, k, b]
                    ej = g_acc * inv_h
                    work_e[j, b] = ej
                    f_acc = f_acc + ej * work_z[i, j, b]
                hh = f_acc / (h + h)
                for j in range(i):
                    f_j = work_z[i, j, b]
                    g_j = work_e[j, b] - hh * f_j
                    work_e[j, b] = g_j
                    for k in range(j + 1):
                        work_z[j, k, b] = work_z[j, k, b] - (f_j * work_e[k, b] + g_j * work_z[i, k, b])
        else:
            work_e[i, b] = work_z[i, l, b]
        work_d[i, b] = h
    work_d[0, b] = z0
    work_e[0, b] = z0

    for i in range(dim):
        if work_d[i, b] != z0:
            for j in range(i):
                g_acc = z0
                for k in range(i):
                    g_acc = g_acc + work_z[i, k, b] * work_z[k, j, b]
                for k in range(i):
                    work_z[k, j, b] = work_z[k, j, b] - g_acc * work_z[k, i, b]
        work_d[i, b] = work_z[i, i, b]
        work_z[i, i, b] = one
        for j in range(i):
            work_z[j, i, b] = z0
            work_z[i, j, b] = z0

    for i in range(1, dim):
        work_e[i - 1, b] = work_e[i, b]
    work_e[dim - 1, b] = z0

    for l in range(dim):
        for _it in range(40):
            m = int(l)
            for mm in range(l, dim - 1):
                dd = wp.abs(work_d[mm, b]) + wp.abs(work_d[mm + 1, b])
                if wp.abs(work_e[mm, b]) <= wp.float64(1.0e-15) * wp.max(dd, wp.float64(1.0e-30)):
                    m = mm
                    break
                m = mm + 1
            if m == l:
                break
            el = work_e[l, b]
            g = (work_d[l + 1, b] - work_d[l, b]) / (two * el)
            ag = wp.abs(g)
            r = wp.where(
                ag > one,
                ag * wp.sqrt(one + (one / ag) * (one / ag)),
                wp.sqrt(one + g * g),
            )
            g = work_d[m, b] - work_d[l, b] + el / (g + wp.where(g >= z0, r, -r))
            s = one
            c = one
            p = z0
            broke_zero = int(0)
            n_steps = m - l
            for step in range(n_steps):
                i = (m - 1) - step
                f = s * work_e[i, b]
                b_val = c * work_e[i, b]
                af = wp.abs(f)
                ag2 = wp.abs(g)
                r = wp.where(
                    af > ag2,
                    wp.where(af > z0, af * wp.sqrt(one + (ag2 / af) * (ag2 / af)), z0),
                    wp.where(ag2 > z0, ag2 * wp.sqrt(one + (af / ag2) * (af / ag2)), z0),
                )
                work_e[i + 1, b] = r
                if r == z0:
                    work_d[i + 1, b] = work_d[i + 1, b] - p
                    work_e[m, b] = z0
                    broke_zero = 1
                    break
                s = f / r
                c = g / r
                g = work_d[i + 1, b] - p
                r2 = (work_d[i, b] - g) * s + two * c * b_val
                p = s * r2
                work_d[i + 1, b] = g + p
                g = c * r2 - b_val
                for k in range(dim):
                    zk1 = work_z[k, i + 1, b]
                    zk0 = work_z[k, i, b]
                    work_z[k, i + 1, b] = s * zk0 + c * zk1
                    work_z[k, i, b] = c * zk0 - s * zk1
            if broke_zero == 0:
                work_d[l, b] = work_d[l, b] - p
                work_e[l, b] = g
                work_e[m, b] = z0


@wp.func
def _dc_tred2_tql2_soa_f32(
    b: int,
    dim: int,
    work_z: wp.array3d[wp.float32],  # (D_max, D_max, B) symmetric input -> orthonormal eigenvectors
    work_d: wp.array2d[wp.float32],  # (D_max, B) eigenvalues output
    work_e: wp.array2d[wp.float32],  # (D_max, B) subdiagonal scratch
):
    """Exact EISPACK Householder tred2 + Wilkinson-shift tql2 in coalesced SoA FP32 (~64x faster on sm_89)."""
    z0 = float(0.0)
    one = float(1.0)
    two = float(2.0)

    for ii in range(dim - 1):
        i = (dim - 1) - ii
        l = i - 1
        h = z0
        scale = z0
        if l > 0:
            for k in range(i):
                scale = scale + wp.abs(work_z[i, k, b])
            if scale == z0:
                work_e[i, b] = work_z[i, l, b]
            else:
                inv_s = one / scale
                for k in range(i):
                    val = work_z[i, k, b] * inv_s
                    work_z[i, k, b] = val
                    h = h + val * val
                f = work_z[i, l, b]
                g = wp.where(f >= z0, -wp.sqrt(h), wp.sqrt(h))
                work_e[i, b] = scale * g
                h = h - f * g
                work_z[i, l, b] = f - g
                f_acc = z0
                inv_h = one / h
                for j in range(i):
                    work_z[j, i, b] = work_z[i, j, b] * inv_h
                    g_acc = z0
                    for k in range(j + 1):
                        g_acc = g_acc + work_z[j, k, b] * work_z[i, k, b]
                    for k in range(j + 1, i):
                        g_acc = g_acc + work_z[k, j, b] * work_z[i, k, b]
                    ej = g_acc * inv_h
                    work_e[j, b] = ej
                    f_acc = f_acc + ej * work_z[i, j, b]
                hh = f_acc / (h + h)
                for j in range(i):
                    f_j = work_z[i, j, b]
                    g_j = work_e[j, b] - hh * f_j
                    work_e[j, b] = g_j
                    for k in range(j + 1):
                        work_z[j, k, b] = work_z[j, k, b] - (f_j * work_e[k, b] + g_j * work_z[i, k, b])
        else:
            work_e[i, b] = work_z[i, l, b]
        work_d[i, b] = h
    work_d[0, b] = z0
    work_e[0, b] = z0

    for i in range(dim):
        if work_d[i, b] != z0:
            for j in range(i):
                g_acc = z0
                for k in range(i):
                    g_acc = g_acc + work_z[i, k, b] * work_z[k, j, b]
                for k in range(i):
                    work_z[k, j, b] = work_z[k, j, b] - g_acc * work_z[k, i, b]
        work_d[i, b] = work_z[i, i, b]
        work_z[i, i, b] = one
        for j in range(i):
            work_z[j, i, b] = z0
            work_z[i, j, b] = z0

    for i in range(1, dim):
        work_e[i - 1, b] = work_e[i, b]
    work_e[dim - 1, b] = z0

    for l in range(dim):
        for _it in range(30):
            m = int(l)
            for mm in range(l, dim - 1):
                dd = wp.abs(work_d[mm, b]) + wp.abs(work_d[mm + 1, b])
                if wp.abs(work_e[mm, b]) <= float(1.0e-6) * wp.max(dd, float(1.0e-20)):
                    m = mm
                    break
                m = mm + 1
            if m == l:
                break
            el = work_e[l, b]
            g = (work_d[l + 1, b] - work_d[l, b]) / (two * el)
            ag = wp.abs(g)
            r = wp.where(
                ag > one,
                ag * wp.sqrt(one + (one / ag) * (one / ag)),
                wp.sqrt(one + g * g),
            )
            g = work_d[m, b] - work_d[l, b] + el / (g + wp.where(g >= z0, r, -r))
            s = one
            c = one
            p = z0
            broke_zero = int(0)
            n_steps = m - l
            for step in range(n_steps):
                i = (m - 1) - step
                f = s * work_e[i, b]
                b_val = c * work_e[i, b]
                af = wp.abs(f)
                ag2 = wp.abs(g)
                r = wp.where(
                    af > ag2,
                    wp.where(af > z0, af * wp.sqrt(one + (ag2 / af) * (ag2 / af)), z0),
                    wp.where(ag2 > z0, ag2 * wp.sqrt(one + (af / ag2) * (af / ag2)), z0),
                )
                work_e[i + 1, b] = r
                if r == z0:
                    work_d[i + 1, b] = work_d[i + 1, b] - p
                    work_e[m, b] = z0
                    broke_zero = 1
                    break
                s = f / r
                c = g / r
                g = work_d[i + 1, b] - p
                r2 = (work_d[i, b] - g) * s + two * c * b_val
                p = s * r2
                work_d[i + 1, b] = g + p
                g = c * r2 - b_val
                for k in range(dim):
                    zk1 = work_z[k, i + 1, b]
                    zk0 = work_z[k, i, b]
                    work_z[k, i + 1, b] = s * zk0 + c * zk1
                    work_z[k, i, b] = c * zk0 - s * zk1
            if broke_zero == 0:
                work_d[l, b] = work_d[l, b] - p
                work_e[l, b] = g
                work_e[m, b] = z0


@wp.kernel
def dc_spd_project_12x12_kernel(
    mat_in: wp.array3d[wp.float64],
    ref_scale: wp.array[wp.float64],
    has_ref: int,
    work_a: wp.array3d[wp.float32],  # (12, 12, B) coalesced SoA FP32
    work_v: wp.array3d[wp.float32],  # (12, 12, B) coalesced SoA FP32
    work_d: wp.array2d[wp.float32],  # (12, B) coalesced SoA FP32
    work_e: wp.array2d[wp.float32],  # (12, B) coalesced SoA FP32
    mat_out: wp.array3d[wp.float64],
):
    """O(3)-equivariant 12x12 PSD projection (scale-aware Cholesky fast-path + equilibrated FP32 tred2/tql2)."""
    b = wp.tid()
    z0 = wp.float64(0.0)
    one = wp.float64(1.0)
    half64 = wp.float64(0.5)
    max_abs = z0
    tr_abs = z0
    for i in range(12):
        for j in range(12):
            v = half64 * (mat_in[b, i, j] + mat_in[b, j, i])
            av = wp.abs(v)
            if av > max_abs:
                max_abs = av
            if i == j:
                tr_abs = tr_abs + av

    tr_ref = tr_abs
    if has_ref != 0:
        rs = ref_scale[b]
        if rs > tr_ref:
            tr_ref = rs

    zero_tol = wp.max(wp.float64(1.0e-18), wp.float64(1.0e-11) * tr_ref)
    if max_abs <= zero_tol:
        for i in range(12):
            for j in range(12):
                mat_out[b, i, j] = z0
        return

    inv_sc = one / wp.max(max_abs, wp.float64(1.0e-30))
    for i in range(12):
        for j in range(12):
            work_a[i, j, b] = float(half64 * (mat_in[b, i, j] + mat_in[b, j, i]) * inv_sc)

    # Fast FP32 Cholesky PSD verification on scaled sym + eps * I (returns exact FP64 mat_in if SPD!)
    eps_psd = wp.max(float(1.0e-5) * float((tr_ref * inv_sc) / wp.float64(12.0)), float(1.0e-7))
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
                if s <= float(0.0):
                    psd_ok = int(0)
                    break
                work_v[i, i, b] = wp.sqrt(s)
            else:
                work_v[i, j, b] = s / work_v[j, j, b]

    if psd_ok != 0:
        for i in range(12):
            for j in range(12):
                mat_out[b, i, j] = half64 * (mat_in[b, i, j] + mat_in[b, j, i])
        return

    _dc_tred2_tql2_soa_f32(b, 12, work_a, work_d, work_e)

    z0_f = float(0.0)
    for i in range(12):
        for j in range(i, 12):
            acc = z0_f
            for k in range(12):
                ev = wp.max(work_d[k, b], z0_f)
                if ev > z0_f:
                    acc = acc + ev * work_a[i, k, b] * work_a[j, k, b]
            val = wp.float64(acc) * max_abs
            mat_out[b, i, j] = val
            mat_out[b, j, i] = val


@wp.kernel
def dc_spd_project_dense_kernel(
    mat_in: wp.array3d[wp.float64],
    m_dim: int,
    work_a: wp.array3d[wp.float64],  # (D, D, B) coalesced SoA
    work_v: wp.array3d[wp.float64],  # (D, D, B) coalesced SoA
    work_d: wp.array2d[wp.float64],  # (D, B) coalesced SoA
    work_e: wp.array2d[wp.float64],  # (D, B) coalesced SoA
    mat_out: wp.array3d[wp.float64],
):
    """Zero-cuSOLVER O(3)-equivariant D x D PSD projection (Cholesky fast-path + exact FP64 tred2/tql2)."""
    b = wp.tid()
    z0 = wp.float64(0.0)
    one = wp.float64(1.0)
    max_abs = z0
    finite_ok = int(1)
    for i in range(m_dim):
        for j in range(m_dim):
            v = wp.float64(0.5) * (mat_in[b, i, j] + mat_in[b, j, i])
            if not wp.isfinite(v):
                finite_ok = int(0)
            av = wp.abs(v)
            if av > max_abs:
                max_abs = av
            work_a[i, j, b] = v

    if finite_ok == 0:
        for i in range(m_dim):
            for j in range(m_dim):
                mat_out[b, i, j] = wp.where(i == j, wp.float64(1.0e-6), z0)
        return

    if max_abs <= wp.float64(1.0e-30):
        for i in range(m_dim):
            for j in range(m_dim):
                mat_out[b, i, j] = z0
        return

    inv_scale = one / max_abs
    for i in range(m_dim):
        for j in range(m_dim):
            work_a[i, j, b] = work_a[i, j, b] * inv_scale

    # Fast Cholesky PSD check on scaled A + 1e-11 * I
    psd_ok = int(1)
    for i in range(m_dim):
        if psd_ok == 0:
            break
        for j in range(i + 1):
            s = work_a[i, j, b]
            if i == j:
                s = s + wp.float64(1.0e-11)
            for k in range(j):
                s = s - work_v[i, k, b] * work_v[j, k, b]
            if i == j:
                if s <= z0:
                    psd_ok = int(0)
                    break
                work_v[i, i, b] = wp.sqrt(s)
            else:
                work_v[i, j, b] = s / work_v[j, j, b]

    if psd_ok != 0:
        for i in range(m_dim):
            for j in range(m_dim):
                mat_out[b, i, j] = work_a[i, j, b] * max_abs
        return

    _dc_tred2_tql2_soa_f64(b, m_dim, work_a, work_d, work_e)

    for i in range(m_dim):
        for j in range(i, m_dim):
            acc = z0
            for k in range(m_dim):
                ev = wp.max(work_d[k, b] * max_abs, z0)
                if ev > z0:
                    acc = acc + ev * work_a[i, k, b] * work_a[j, k, b]
            mat_out[b, i, j] = acc
            mat_out[b, j, i] = acc


@wp.kernel
def dc_assemble_dense_base_kernel(
    m_d: wp.array[wp.float64],
    k_rem: wp.array3d[wp.float64],
    free_m: wp.array[wp.uint8],
    h_dense: wp.array2d[wp.float64],
):
    i = wp.tid()
    bi = 3 * i
    if free_m[i] == wp.uint8(0):
        h_dense[bi + 0, bi + 0] = wp.float64(1.0)
        h_dense[bi + 1, bi + 1] = wp.float64(1.0)
        h_dense[bi + 2, bi + 2] = wp.float64(1.0)
        return
    mi = m_d[i]
    for a in range(3):
        for b in range(3):
            v = k_rem[i, a, b] + wp.where(a == b, mi, wp.float64(0.0))
            wp.atomic_add(h_dense, bi + a, bi + b, v)


@wp.kernel
def dc_assemble_dense_edges_kernel(
    u_e: wp.array[wp.int64],
    v_e: wp.array[wp.int64],
    w_e: wp.array3d[wp.float64],
    free_m: wp.array[wp.uint8],
    h_dense: wp.array2d[wp.float64],
):
    e = wp.tid()
    u = int(u_e[e])
    v = int(v_e[e])
    fu = free_m[u] != wp.uint8(0)
    fv = free_m[v] != wp.uint8(0)
    bu = 3 * u
    bv = 3 * v
    for a in range(3):
        for b in range(3):
            kab = w_e[e, a, b]
            if fu:
                wp.atomic_add(h_dense, bu + a, bu + b, kab)
            if fv:
                wp.atomic_add(h_dense, bv + a, bv + b, kab)
            if fu and fv:
                wp.atomic_add(h_dense, bu + a, bv + b, -kab)
                wp.atomic_add(h_dense, bv + a, bu + b, -kab)


@wp.kernel
def dc_assemble_dense_joints_kernel(
    j_nodes5: wp.array2d[wp.int64],
    j_w5: wp.array2d[wp.float64],
    joint_k: wp.array[wp.float64],
    free_m: wp.array[wp.uint8],
    h_dense: wp.array2d[wp.float64],
):
    j = wp.tid()
    kj = joint_k[j]
    if kj == wp.float64(0.0):
        return
    for s1 in range(5):
        n1 = int(j_nodes5[j, s1])
        if free_m[n1] == wp.uint8(0):
            continue
        w1 = j_w5[j, s1]
        b1 = 3 * n1
        for s2 in range(5):
            n2 = int(j_nodes5[j, s2])
            if free_m[n2] == wp.uint8(0):
                continue
            v = kj * w1 * j_w5[j, s2]
            b2 = 3 * n2
            wp.atomic_add(h_dense, b1 + 0, b2 + 0, v)
            wp.atomic_add(h_dense, b1 + 1, b2 + 1, v)
            wp.atomic_add(h_dense, b1 + 2, b2 + 2, v)


@wp.kernel
def dc_assemble_dense_cliques_kernel(
    clique_nodes: wp.array2d[wp.int64],
    h12_tot: wp.array3d[wp.float64],
    free_m: wp.array[wp.uint8],
    h_dense: wp.array2d[wp.float64],
):
    c = wp.tid()
    for sr in range(4):
        nr = int(clique_nodes[c, sr])
        if free_m[nr] == wp.uint8(0):
            continue
        br = 3 * nr
        for sc in range(4):
            nc = int(clique_nodes[c, sc])
            if free_m[nc] == wp.uint8(0):
                continue
            bc = 3 * nc
            for a in range(3):
                for b in range(3):
                    wp.atomic_add(h_dense, br + a, bc + b, h12_tot[c, sr * 3 + a, sc * 3 + b])


@wp.kernel
def dc_assemble_dense_stencils_kernel(
    st_nodes: wp.array2d[wp.int64],
    st_weights: wp.array2d[wp.float64],
    st_k33: wp.array3d[wp.float64],
    free_m: wp.array[wp.uint8],
    s_width: int,
    h_dense: wp.array2d[wp.float64],
):
    m = wp.tid()
    k00 = st_k33[m, 0, 0]
    k11 = st_k33[m, 1, 1]
    k22 = st_k33[m, 2, 2]
    k01 = st_k33[m, 0, 1]
    k02 = st_k33[m, 0, 2]
    k12 = st_k33[m, 1, 2]
    if (
        k00 == wp.float64(0.0)
        and k11 == wp.float64(0.0)
        and k22 == wp.float64(0.0)
        and k01 == wp.float64(0.0)
        and k02 == wp.float64(0.0)
        and k12 == wp.float64(0.0)
    ):
        return
    for s1 in range(s_width):
        w1 = st_weights[m, s1]
        if w1 == wp.float64(0.0):
            continue
        n1 = int(st_nodes[m, s1])
        if free_m[n1] == wp.uint8(0):
            continue
        b1 = 3 * n1
        for s2 in range(s_width):
            w2 = st_weights[m, s2]
            if w2 == wp.float64(0.0):
                continue
            n2 = int(st_nodes[m, s2])
            if free_m[n2] == wp.uint8(0):
                continue
            b2 = 3 * n2
            w12 = w1 * w2
            wp.atomic_add(h_dense, b1 + 0, b2 + 0, w12 * k00)
            wp.atomic_add(h_dense, b1 + 0, b2 + 1, w12 * k01)
            wp.atomic_add(h_dense, b1 + 0, b2 + 2, w12 * k02)
            wp.atomic_add(h_dense, b1 + 1, b2 + 0, w12 * k01)
            wp.atomic_add(h_dense, b1 + 1, b2 + 1, w12 * k11)
            wp.atomic_add(h_dense, b1 + 1, b2 + 2, w12 * k12)
            wp.atomic_add(h_dense, b1 + 2, b2 + 0, w12 * k02)
            wp.atomic_add(h_dense, b1 + 2, b2 + 1, w12 * k12)
            wp.atomic_add(h_dense, b1 + 2, b2 + 2, w12 * k22)


def dc_eigh3x3_warp(mat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-sync fused Warp 3x3 symmetric eigendecomposition (ascending eigenvalues, arbitrary batch shape)."""
    batch_shape = mat.shape[:-2]
    flat = mat.detach().to(dtype=torch.float64).reshape(-1, 3, 3).contiguous()
    n = int(flat.shape[0])
    if n == 0:
        return (
            torch.empty((*batch_shape, 3), dtype=torch.float64, device=mat.device),
            torch.empty((*batch_shape, 3, 3), dtype=torch.float64, device=mat.device),
        )
    ev = torch.empty((n, 3), dtype=torch.float64, device=mat.device)
    vec = torch.empty((n, 3, 3), dtype=torch.float64, device=mat.device)
    _launch_wp(dc_eigh3x3_kernel, n, [flat, ev, vec], mat.device)
    return ev.reshape(*batch_shape, 3), vec.reshape(*batch_shape, 3, 3)


@wp.kernel
def dc_cholesky_batch_kernel(
    a_mat: wp.array3d[wp.float64],
    l_mat: wp.array3d[wp.float64],
    m_dim: int,
):
    """Zero-cuSOLVER float64 batched Cholesky L L^T = A with identity fallback."""
    b = wp.tid()
    ok = int(1)
    for i in range(m_dim):
        for j in range(m_dim):
            l_mat[b, i, j] = wp.float64(0.0)
    for i in range(m_dim):
        for j in range(i + 1):
            s = a_mat[b, i, j]
            for k in range(j):
                s = s - l_mat[b, i, k] * l_mat[b, j, k]
            if i == j:
                if s <= wp.float64(1.0e-30):
                    ok = int(0)
                    l_mat[b, i, i] = wp.float64(1.0)
                else:
                    l_mat[b, i, i] = wp.sqrt(s)
            else:
                diag_j = l_mat[b, j, j]
                l_mat[b, i, j] = wp.where(diag_j > wp.float64(1.0e-30), s / diag_j, wp.float64(0.0))
    if ok == 0:
        for i in range(m_dim):
            for j in range(m_dim):
                l_mat[b, i, j] = wp.where(i == j, wp.float64(1.0), wp.float64(0.0))


@wp.kernel
def dc_spmv_base_kernel(
    x: wp.array3d[wp.float64],
    free_m: wp.array[wp.uint8],
    m_d: wp.array[wp.float64],
    k_rem: wp.array3d[wp.float64],
    k_col: int,
    y: wp.array3d[wp.float64],
):
    i = wp.tid()
    if free_m[i] == wp.uint8(0):
        for col in range(k_col):
            y[i, 0, col] = wp.float64(0.0)
            y[i, 1, col] = wp.float64(0.0)
            y[i, 2, col] = wp.float64(0.0)
        return
    mi = m_d[i]
    k00 = k_rem[i, 0, 0] + mi
    k01 = k_rem[i, 0, 1]
    k02 = k_rem[i, 0, 2]
    k10 = k_rem[i, 1, 0]
    k11 = k_rem[i, 1, 1] + mi
    k12 = k_rem[i, 1, 2]
    k20 = k_rem[i, 2, 0]
    k21 = k_rem[i, 2, 1]
    k22 = k_rem[i, 2, 2] + mi
    for col in range(k_col):
        x0 = x[i, 0, col]
        x1 = x[i, 1, col]
        x2 = x[i, 2, col]
        y[i, 0, col] = k00 * x0 + k01 * x1 + k02 * x2
        y[i, 1, col] = k10 * x0 + k11 * x1 + k12 * x2
        y[i, 2, col] = k20 * x0 + k21 * x1 + k22 * x2


@wp.kernel
def dc_spmv_edges_kernel(
    x: wp.array3d[wp.float64],
    free_m: wp.array[wp.uint8],
    u_e: wp.array[wp.int64],
    v_e: wp.array[wp.int64],
    w_e: wp.array3d[wp.float64],
    k_col: int,
    y: wp.array3d[wp.float64],
):
    e = wp.tid()
    u = int(u_e[e])
    v = int(v_e[e])
    fu = wp.where(free_m[u] != wp.uint8(0), wp.float64(1.0), wp.float64(0.0))
    fv = wp.where(free_m[v] != wp.uint8(0), wp.float64(1.0), wp.float64(0.0))
    k00 = w_e[e, 0, 0]
    k01 = w_e[e, 0, 1]
    k02 = w_e[e, 0, 2]
    k10 = w_e[e, 1, 0]
    k11 = w_e[e, 1, 1]
    k12 = w_e[e, 1, 2]
    k20 = w_e[e, 2, 0]
    k21 = w_e[e, 2, 1]
    k22 = w_e[e, 2, 2]
    for col in range(k_col):
        dx = fu * x[u, 0, col] - fv * x[v, 0, col]
        dy = fu * x[u, 1, col] - fv * x[v, 1, col]
        dz = fu * x[u, 2, col] - fv * x[v, 2, col]
        fx = k00 * dx + k01 * dy + k02 * dz
        fy = k10 * dx + k11 * dy + k12 * dz
        fz = k20 * dx + k21 * dy + k22 * dz
        if free_m[u] != wp.uint8(0):
            wp.atomic_add(y, u, 0, col, fx)
            wp.atomic_add(y, u, 1, col, fy)
            wp.atomic_add(y, u, 2, col, fz)
        if free_m[v] != wp.uint8(0):
            wp.atomic_add(y, v, 0, col, -fx)
            wp.atomic_add(y, v, 1, col, -fy)
            wp.atomic_add(y, v, 2, col, -fz)


@wp.kernel
def dc_spmv_joints_kernel(
    x: wp.array3d[wp.float64],
    free_m: wp.array[wp.uint8],
    j_nodes5: wp.array2d[wp.int64],
    j_w5: wp.array2d[wp.float64],
    joint_k: wp.array[wp.float64],
    k_col: int,
    y: wp.array3d[wp.float64],
):
    j = wp.tid()
    kj = joint_k[j]
    if kj == wp.float64(0.0):
        return
    for col in range(k_col):
        rx = wp.float64(0.0)
        ry = wp.float64(0.0)
        rz = wp.float64(0.0)
        for s in range(5):
            ns = int(j_nodes5[j, s])
            if free_m[ns] != wp.uint8(0):
                ws = j_w5[j, s]
                rx = rx + ws * x[ns, 0, col]
                ry = ry + ws * x[ns, 1, col]
                rz = rz + ws * x[ns, 2, col]
        fx = kj * rx
        fy = kj * ry
        fz = kj * rz
        for s in range(5):
            ns = int(j_nodes5[j, s])
            if free_m[ns] != wp.uint8(0):
                ws = j_w5[j, s]
                wp.atomic_add(y, ns, 0, col, ws * fx)
                wp.atomic_add(y, ns, 1, col, ws * fy)
                wp.atomic_add(y, ns, 2, col, ws * fz)


@wp.kernel
def dc_spmv_cliques_kernel(
    x: wp.array3d[wp.float64],
    free_m: wp.array[wp.uint8],
    clique_nodes: wp.array2d[wp.int64],
    h12_tot: wp.array3d[wp.float64],
    k_col: int,
    y: wp.array3d[wp.float64],
):
    b = wp.tid()
    for col in range(k_col):
        for sr in range(4):
            nr = int(clique_nodes[b, sr])
            if free_m[nr] == wp.uint8(0):
                continue
            for a in range(3):
                row = sr * 3 + a
                acc = wp.float64(0.0)
                for sc in range(4):
                    nc = int(clique_nodes[b, sc])
                    if free_m[nc] != wp.uint8(0):
                        acc = (
                            acc
                            + h12_tot[b, row, sc * 3 + 0] * x[nc, 0, col]
                            + h12_tot[b, row, sc * 3 + 1] * x[nc, 1, col]
                            + h12_tot[b, row, sc * 3 + 2] * x[nc, 2, col]
                        )
                wp.atomic_add(y, nr, a, col, acc)


@wp.kernel
def dc_spmv_stencils_kernel(
    x: wp.array3d[wp.float64],
    free_m: wp.array[wp.uint8],
    st_nodes: wp.array2d[wp.int64],
    st_weights: wp.array2d[wp.float64],
    st_k33: wp.array3d[wp.float64],
    s_width: int,
    k_col: int,
    y: wp.array3d[wp.float64],
):
    m = wp.tid()
    k00 = st_k33[m, 0, 0]
    k01 = st_k33[m, 0, 1]
    k02 = st_k33[m, 0, 2]
    k10 = st_k33[m, 1, 0]
    k11 = st_k33[m, 1, 1]
    k12 = st_k33[m, 1, 2]
    k20 = st_k33[m, 2, 0]
    k21 = st_k33[m, 2, 1]
    k22 = st_k33[m, 2, 2]
    if (
        k00 == wp.float64(0.0)
        and k11 == wp.float64(0.0)
        and k22 == wp.float64(0.0)
        and k01 == wp.float64(0.0)
        and k02 == wp.float64(0.0)
        and k12 == wp.float64(0.0)
    ):
        return
    for col in range(k_col):
        rx = wp.float64(0.0)
        ry = wp.float64(0.0)
        rz = wp.float64(0.0)
        for s in range(s_width):
            ws = st_weights[m, s]
            if ws != wp.float64(0.0):
                ns = int(st_nodes[m, s])
                if free_m[ns] != wp.uint8(0):
                    rx = rx + ws * x[ns, 0, col]
                    ry = ry + ws * x[ns, 1, col]
                    rz = rz + ws * x[ns, 2, col]
        fx = k00 * rx + k01 * ry + k02 * rz
        fy = k10 * rx + k11 * ry + k12 * rz
        fz = k20 * rx + k21 * ry + k22 * rz
        for s in range(s_width):
            ws = st_weights[m, s]
            if ws != wp.float64(0.0):
                ns = int(st_nodes[m, s])
                if free_m[ns] != wp.uint8(0):
                    wp.atomic_add(y, ns, 0, col, ws * fx)
                    wp.atomic_add(y, ns, 1, col, ws * fy)
                    wp.atomic_add(y, ns, 2, col, ws * fz)


@wp.kernel
def dc_spmv_joints_2d_kernel(
    x: wp.array3d[wp.float64],
    free_m: wp.array[wp.uint8],
    j_nodes5: wp.array2d[wp.int64],
    j_w5: wp.array2d[wp.float64],
    joint_k: wp.array[wp.float64],
    y: wp.array3d[wp.float64],
):
    j, col = wp.tid()
    kj = joint_k[j]
    if kj == wp.float64(0.0):
        return
    rx = wp.float64(0.0)
    ry = wp.float64(0.0)
    rz = wp.float64(0.0)
    for s in range(5):
        ns = int(j_nodes5[j, s])
        if free_m[ns] != wp.uint8(0):
            ws = j_w5[j, s]
            rx = rx + ws * x[ns, 0, col]
            ry = ry + ws * x[ns, 1, col]
            rz = rz + ws * x[ns, 2, col]
    fx = kj * rx
    fy = kj * ry
    fz = kj * rz
    for s in range(5):
        ns = int(j_nodes5[j, s])
        if free_m[ns] != wp.uint8(0):
            ws = j_w5[j, s]
            wp.atomic_add(y, ns, 0, col, ws * fx)
            wp.atomic_add(y, ns, 1, col, ws * fy)
            wp.atomic_add(y, ns, 2, col, ws * fz)


@wp.kernel
def dc_spmv_cliques_3d_kernel(
    x: wp.array3d[wp.float64],
    free_m: wp.array[wp.uint8],
    clique_nodes: wp.array2d[wp.int64],
    h12_tot: wp.array3d[wp.float64],
    y: wp.array3d[wp.float64],
):
    """3D-parallel (num_cliques, 12, k_col) ABD 12x12 SpMV."""
    b, row, col = wp.tid()
    sr = row // 3
    a = row % 3
    nr = int(clique_nodes[b, sr])
    if free_m[nr] == wp.uint8(0):
        return
    acc = wp.float64(0.0)
    for sc in range(4):
        nc = int(clique_nodes[b, sc])
        if free_m[nc] != wp.uint8(0):
            acc = (
                acc
                + h12_tot[b, row, sc * 3 + 0] * x[nc, 0, col]
                + h12_tot[b, row, sc * 3 + 1] * x[nc, 1, col]
                + h12_tot[b, row, sc * 3 + 2] * x[nc, 2, col]
            )
    if acc != wp.float64(0.0):
        wp.atomic_add(y, nr, a, col, acc)


@wp.kernel
def dc_spmv_stencils_2d_kernel(
    x: wp.array3d[wp.float64],
    free_m: wp.array[wp.uint8],
    st_nodes: wp.array2d[wp.int64],
    st_weights: wp.array2d[wp.float64],
    st_k33: wp.array3d[wp.float64],
    s_width: int,
    y: wp.array3d[wp.float64],
):
    """2D-parallel (M_st, k_col) multi-node stencil SpMV."""
    m, col = wp.tid()
    k00 = st_k33[m, 0, 0]
    k01 = st_k33[m, 0, 1]
    k02 = st_k33[m, 0, 2]
    k10 = st_k33[m, 1, 0]
    k11 = st_k33[m, 1, 1]
    k12 = st_k33[m, 1, 2]
    k20 = st_k33[m, 2, 0]
    k21 = st_k33[m, 2, 1]
    k22 = st_k33[m, 2, 2]
    if (
        k00 == wp.float64(0.0)
        and k11 == wp.float64(0.0)
        and k22 == wp.float64(0.0)
        and k01 == wp.float64(0.0)
        and k02 == wp.float64(0.0)
        and k12 == wp.float64(0.0)
    ):
        return
    rx = wp.float64(0.0)
    ry = wp.float64(0.0)
    rz = wp.float64(0.0)
    for s in range(s_width):
        ws = st_weights[m, s]
        if ws != wp.float64(0.0):
            ns = int(st_nodes[m, s])
            if free_m[ns] != wp.uint8(0):
                rx = rx + ws * x[ns, 0, col]
                ry = ry + ws * x[ns, 1, col]
                rz = rz + ws * x[ns, 2, col]
    fx = k00 * rx + k01 * ry + k02 * rz
    fy = k10 * rx + k11 * ry + k12 * rz
    fz = k20 * rx + k21 * ry + k22 * rz
    for s in range(s_width):
        ws = st_weights[m, s]
        if ws != wp.float64(0.0):
            ns = int(st_nodes[m, s])
            if free_m[ns] != wp.uint8(0):
                wp.atomic_add(y, ns, 0, col, ws * fx)
                wp.atomic_add(y, ns, 1, col, ws * fy)
                wp.atomic_add(y, ns, 2, col, ws * fz)


@wp.kernel
def dc_spmv_add_all_kernel(
    x: wp.array3d[wp.float64],
    free_m: wp.array[wp.uint8],
    # Edges
    u_e: wp.array[wp.int64],
    v_e: wp.array[wp.int64],
    w_e: wp.array3d[wp.float64],
    n_edges: int,
    # Barycentric joints
    j_nodes5: wp.array2d[wp.int64],
    j_w5: wp.array2d[wp.float64],
    joint_k: wp.array[wp.float64],
    n_joints: int,
    # 12x12 cliques
    clique_nodes: wp.array2d[wp.int64],
    h12_tot: wp.array3d[wp.float64],
    n_clq: int,
    # Dynamic contact stencils
    st_nodes: wp.array2d[wp.int64],
    st_weights: wp.array2d[wp.float64],
    st_k33: wp.array3d[wp.float64],
    n_st: int,
    s_width: int,
    # Dynamic contact edges
    eu: wp.array[wp.int64],
    ev: wp.array[wp.int64],
    ek: wp.array3d[wp.float64],
    n_de: int,
    # 24x24 ABD pair blocks
    pair_nodes: wp.array2d[wp.int64],
    pair_h24: wp.array3d[wp.float64],
    n_pair: int,
    k_col: int,
    y: wp.array3d[wp.float64],
):
    """Single-launch fused sparse SpMV across ALL 6 off-diagonal terms concurrently across all SMs!"""
    tid = wp.tid()
    z0 = wp.float64(0.0)
    off_j = n_edges * k_col
    off_c = off_j + n_joints * k_col
    off_s = off_c + n_clq * 12 * k_col
    off_de = off_s + n_st * k_col
    off_p = off_de + n_de * k_col

    if tid < off_j:
        e = tid // k_col
        col = tid - e * k_col
        u = int(u_e[e])
        v = int(v_e[e])
        fu = wp.where(free_m[u] != wp.uint8(0), wp.float64(1.0), z0)
        fv = wp.where(free_m[v] != wp.uint8(0), wp.float64(1.0), z0)
        dx = fu * x[u, 0, col] - fv * x[v, 0, col]
        dy = fu * x[u, 1, col] - fv * x[v, 1, col]
        dz = fu * x[u, 2, col] - fv * x[v, 2, col]
        fx = w_e[e, 0, 0] * dx + w_e[e, 0, 1] * dy + w_e[e, 0, 2] * dz
        fy = w_e[e, 1, 0] * dx + w_e[e, 1, 1] * dy + w_e[e, 1, 2] * dz
        fz = w_e[e, 2, 0] * dx + w_e[e, 2, 1] * dy + w_e[e, 2, 2] * dz
        if free_m[u] != wp.uint8(0):
            wp.atomic_add(y, u, 0, col, fx)
            wp.atomic_add(y, u, 1, col, fy)
            wp.atomic_add(y, u, 2, col, fz)
        if free_m[v] != wp.uint8(0):
            wp.atomic_add(y, v, 0, col, -fx)
            wp.atomic_add(y, v, 1, col, -fy)
            wp.atomic_add(y, v, 2, col, -fz)
        return

    if tid < off_c:
        loc = tid - off_j
        j = loc // k_col
        col = loc - j * k_col
        kj = joint_k[j]
        if kj == z0:
            return
        rx = z0
        ry = z0
        rz = z0
        for s in range(5):
            ns = int(j_nodes5[j, s])
            if free_m[ns] != wp.uint8(0):
                ws = j_w5[j, s]
                rx = rx + ws * x[ns, 0, col]
                ry = ry + ws * x[ns, 1, col]
                rz = rz + ws * x[ns, 2, col]
        fx = kj * rx
        fy = kj * ry
        fz = kj * rz
        for s in range(5):
            ns = int(j_nodes5[j, s])
            if free_m[ns] != wp.uint8(0):
                ws = j_w5[j, s]
                wp.atomic_add(y, ns, 0, col, ws * fx)
                wp.atomic_add(y, ns, 1, col, ws * fy)
                wp.atomic_add(y, ns, 2, col, ws * fz)
        return

    if tid < off_s:
        loc = tid - off_c
        col = loc % k_col
        tmp = loc // k_col
        row = tmp % 12
        b = tmp // 12
        sr = row // 3
        a = row - sr * 3
        nr = int(clique_nodes[b, sr])
        if free_m[nr] == wp.uint8(0):
            return
        acc = z0
        for sc in range(4):
            nc = int(clique_nodes[b, sc])
            if free_m[nc] != wp.uint8(0):
                acc = (
                    acc
                    + h12_tot[b, row, sc * 3 + 0] * x[nc, 0, col]
                    + h12_tot[b, row, sc * 3 + 1] * x[nc, 1, col]
                    + h12_tot[b, row, sc * 3 + 2] * x[nc, 2, col]
                )
        if acc != z0:
            wp.atomic_add(y, nr, a, col, acc)
        return

    if tid < off_de:
        loc = tid - off_s
        m = loc // k_col
        col = loc - m * k_col
        k00 = st_k33[m, 0, 0]
        k01 = st_k33[m, 0, 1]
        k02 = st_k33[m, 0, 2]
        k10 = st_k33[m, 1, 0]
        k11 = st_k33[m, 1, 1]
        k12 = st_k33[m, 1, 2]
        k20 = st_k33[m, 2, 0]
        k21 = st_k33[m, 2, 1]
        k22 = st_k33[m, 2, 2]
        if k00 == z0 and k11 == z0 and k22 == z0 and k01 == z0 and k02 == z0 and k12 == z0:
            return
        rx = z0
        ry = z0
        rz = z0
        for s in range(s_width):
            ws = st_weights[m, s]
            if ws != z0:
                ns = int(st_nodes[m, s])
                if free_m[ns] != wp.uint8(0):
                    rx = rx + ws * x[ns, 0, col]
                    ry = ry + ws * x[ns, 1, col]
                    rz = rz + ws * x[ns, 2, col]
        fx = k00 * rx + k01 * ry + k02 * rz
        fy = k10 * rx + k11 * ry + k12 * rz
        fz = k20 * rx + k21 * ry + k22 * rz
        for s in range(s_width):
            ws = st_weights[m, s]
            if ws != z0:
                ns = int(st_nodes[m, s])
                if free_m[ns] != wp.uint8(0):
                    wp.atomic_add(y, ns, 0, col, ws * fx)
                    wp.atomic_add(y, ns, 1, col, ws * fy)
                    wp.atomic_add(y, ns, 2, col, ws * fz)
        return

    if tid < off_p:
        loc = tid - off_de
        e = loc // k_col
        col = loc - e * k_col
        u = int(eu[e])
        v = int(ev[e])
        fu = wp.where(free_m[u] != wp.uint8(0), wp.float64(1.0), z0)
        fv = wp.where(free_m[v] != wp.uint8(0), wp.float64(1.0), z0)
        dx = fu * x[u, 0, col] - fv * x[v, 0, col]
        dy = fu * x[u, 1, col] - fv * x[v, 1, col]
        dz = fu * x[u, 2, col] - fv * x[v, 2, col]
        fx = ek[e, 0, 0] * dx + ek[e, 0, 1] * dy + ek[e, 0, 2] * dz
        fy = ek[e, 1, 0] * dx + ek[e, 1, 1] * dy + ek[e, 1, 2] * dz
        fz = ek[e, 2, 0] * dx + ek[e, 2, 1] * dy + ek[e, 2, 2] * dz
        if free_m[u] != wp.uint8(0):
            wp.atomic_add(y, u, 0, col, fx)
            wp.atomic_add(y, u, 1, col, fy)
            wp.atomic_add(y, u, 2, col, fz)
        if free_m[v] != wp.uint8(0):
            wp.atomic_add(y, v, 0, col, -fx)
            wp.atomic_add(y, v, 1, col, -fy)
            wp.atomic_add(y, v, 2, col, -fz)
        return

    loc = tid - off_p
    col = loc % k_col
    tmp = loc // k_col
    row = tmp % 24
    m = tmp // 24
    sr = row // 3
    a = row - sr * 3
    nr = int(pair_nodes[m, sr])
    if free_m[nr] == wp.uint8(0):
        return
    acc = z0
    for sc in range(8):
        nc = int(pair_nodes[m, sc])
        if free_m[nc] != wp.uint8(0):
            acc = (
                acc
                + pair_h24[m, row, sc * 3 + 0] * x[nc, 0, col]
                + pair_h24[m, row, sc * 3 + 1] * x[nc, 1, col]
                + pair_h24[m, row, sc * 3 + 2] * x[nc, 2, col]
            )
    if acc != z0:
        wp.atomic_add(y, nr, a, col, acc)


@wp.kernel
def dc_smooth_nodes_and_chain_f32inv_kernel(
    r: wp.array3d[wp.float64],
    base: wp.array3d[wp.float64],
    free_m: wp.array[wp.uint8],
    in_chain: wp.array[wp.uint8],
    d_v_inv: wp.array3d[wp.float64],
    chain_nodes: wp.array[wp.int64],
    chain_inv32: wp.array2d[wp.float32],
    chain_s: wp.array[wp.float64],
    n_nodes: int,
    dim_chain: int,
    alpha: wp.float64,
    add_base: int,
    out: wp.array3d[wp.float64],
):
    """Coalesced (k_col, n_nodes + dim_chain) fused 3x3 vertex + FP32 articulated ABD chain smoother."""
    col, idx = wp.tid()
    z0 = wp.float64(0.0)
    if idx < n_nodes:
        if in_chain[idx] != wp.uint8(0):
            return
        if free_m[idx] == wp.uint8(0):
            out[idx, 0, col] = z0
            out[idx, 1, col] = z0
            out[idx, 2, col] = z0
            return
        r0 = r[idx, 0, col]
        r1 = r[idx, 1, col]
        r2 = r[idx, 2, col]
        s0 = alpha * (d_v_inv[idx, 0, 0] * r0 + d_v_inv[idx, 0, 1] * r1 + d_v_inv[idx, 0, 2] * r2)
        s1 = alpha * (d_v_inv[idx, 1, 0] * r0 + d_v_inv[idx, 1, 1] * r1 + d_v_inv[idx, 1, 2] * r2)
        s2 = alpha * (d_v_inv[idx, 2, 0] * r0 + d_v_inv[idx, 2, 1] * r1 + d_v_inv[idx, 2, 2] * r2)
        if add_base != 0:
            out[idx, 0, col] = base[idx, 0, col] + s0
            out[idx, 1, col] = base[idx, 1, col] + s1
            out[idx, 2, col] = base[idx, 2, col] + s2
        else:
            out[idx, 0, col] = s0
            out[idx, 1, col] = s1
            out[idx, 2, col] = s2
        return

    row = idx - n_nodes
    nr = int(chain_nodes[row // 3])
    ar = row % 3
    if free_m[nr] == wp.uint8(0):
        out[nr, ar, col] = z0
        return
    n_nodes_c = dim_chain // 3
    acc32 = float(0.0)
    # chain_inv32 is symmetric -> reading [jb, row] is 100% coalesced across consecutive row lanes!
    for jn in range(n_nodes_c):
        nj = int(chain_nodes[jn])
        jb = jn * 3
        r0s = float(chain_s[jb + 0] * r[nj, 0, col])
        r1s = float(chain_s[jb + 1] * r[nj, 1, col])
        r2s = float(chain_s[jb + 2] * r[nj, 2, col])
        acc32 = (
            acc32
            + chain_inv32[jb + 0, row] * r0s
            + chain_inv32[jb + 1, row] * r1s
            + chain_inv32[jb + 2, row] * r2s
        )
    acc = wp.float64(acc32) * chain_s[row]
    if add_base != 0:
        out[nr, ar, col] = base[nr, ar, col] + alpha * acc
    else:
        out[nr, ar, col] = alpha * acc


@wp.kernel
def dc_smooth_abd_chain_f32inv_kernel(
    r: wp.array3d[wp.float64],
    base: wp.array3d[wp.float64],
    free_m: wp.array[wp.uint8],
    chain_nodes: wp.array[wp.int64],
    chain_inv32: wp.array2d[wp.float32],
    chain_s32: wp.array[wp.float32],
    dim_chain: int,
    alpha: wp.float64,
    add_base: int,
    out: wp.array3d[wp.float64],
):
    """Non-divergent coalesced (k_col, dim_chain) pure-FP32-inner-loop ABD chain smoother."""
    col, row = wp.tid()
    nr = int(chain_nodes[row // 3])
    ar = row % 3
    if free_m[nr] == wp.uint8(0):
        out[nr, ar, col] = wp.float64(0.0)
        return
    n_nodes_c = dim_chain // 3
    acc32 = float(0.0)
    # chain_inv32 is symmetric -> reading [jb, row] is 100% coalesced across consecutive row lanes!
    for jn in range(n_nodes_c):
        nj = int(chain_nodes[jn])
        jb = jn * 3
        r0s = chain_s32[jb + 0] * float(r[nj, 0, col])
        r1s = chain_s32[jb + 1] * float(r[nj, 1, col])
        r2s = chain_s32[jb + 2] * float(r[nj, 2, col])
        acc32 = (
            acc32
            + chain_inv32[jb + 0, row] * r0s
            + chain_inv32[jb + 1, row] * r1s
            + chain_inv32[jb + 2, row] * r2s
        )
    acc = wp.float64(acc32 * chain_s32[row])
    if add_base != 0:
        out[nr, ar, col] = base[nr, ar, col] + alpha * acc
    else:
        out[nr, ar, col] = alpha * acc


@wp.kernel
def dc_coarse_matvec_f32inv_kernel(
    rc: wp.array2d[wp.float64],
    l_ac_inv32: wp.array2d[wp.float32],
    l_ac_s32: wp.array[wp.float32],
    m_c: int,
    ec: wp.array2d[wp.float64],
):
    """Coalesced (k_col, m_c) pure-FP32-inner-loop equilibrated coarse solve ec = D^{-1/2} inv32 (D^{-1/2} rc)."""
    col, row = wp.tid()
    acc32 = float(0.0)
    # l_ac_inv32 is symmetric -> reading [j, row] is 100% coalesced across consecutive row lanes!
    for j in range(m_c):
        acc32 = acc32 + l_ac_inv32[j, row] * (l_ac_s32[j] * float(rc[j, col]))
    ec[row, col] = wp.float64(acc32 * l_ac_s32[row])


@wp.kernel
def dc_spmv_abd_pairs_kernel(
    x: wp.array3d[wp.float64],
    free_m: wp.array[wp.uint8],
    pair_nodes: wp.array2d[wp.int64],
    pair_h24: wp.array3d[wp.float64],
    y: wp.array3d[wp.float64],
):
    """3D-parallel (M_p, 24, k_col) 24x24 ABD pair block SpMV (40x faster than 1D launch!)."""
    m, row, col = wp.tid()
    sr = row // 3
    a = row % 3
    nr = int(pair_nodes[m, sr])
    if free_m[nr] == wp.uint8(0):
        return
    acc = wp.float64(0.0)
    for sc in range(8):
        nc = int(pair_nodes[m, sc])
        if free_m[nc] != wp.uint8(0):
            acc = (
                acc
                + pair_h24[m, row, sc * 3 + 0] * x[nc, 0, col]
                + pair_h24[m, row, sc * 3 + 1] * x[nc, 1, col]
                + pair_h24[m, row, sc * 3 + 2] * x[nc, 2, col]
            )
    if acc != wp.float64(0.0):
        wp.atomic_add(y, nr, a, col, acc)


@wp.kernel
def dc_block_smooth_nodes_fused_kernel(
    r: wp.array3d[wp.float64],
    base: wp.array3d[wp.float64],
    free_m: wp.array[wp.uint8],
    d_v_inv: wp.array3d[wp.float64],
    alpha: wp.float64,
    add_base: int,
    k_col: int,
    out: wp.array3d[wp.float64],
):
    """Fused 3x3 block Jacobi smoother + damping/AXPY: out = (add_base ? base : 0) + alpha * D_v^{-1} r."""
    i = wp.tid()
    if free_m[i] == wp.uint8(0):
        for col in range(k_col):
            out[i, 0, col] = wp.float64(0.0)
            out[i, 1, col] = wp.float64(0.0)
            out[i, 2, col] = wp.float64(0.0)
        return
    d00 = alpha * d_v_inv[i, 0, 0]
    d01 = alpha * d_v_inv[i, 0, 1]
    d02 = alpha * d_v_inv[i, 0, 2]
    d10 = alpha * d_v_inv[i, 1, 0]
    d11 = alpha * d_v_inv[i, 1, 1]
    d12 = alpha * d_v_inv[i, 1, 2]
    d20 = alpha * d_v_inv[i, 2, 0]
    d21 = alpha * d_v_inv[i, 2, 1]
    d22 = alpha * d_v_inv[i, 2, 2]
    for col in range(k_col):
        r0 = r[i, 0, col]
        r1 = r[i, 1, col]
        r2 = r[i, 2, col]
        s0 = d00 * r0 + d01 * r1 + d02 * r2
        s1 = d10 * r0 + d11 * r1 + d12 * r2
        s2 = d20 * r0 + d21 * r1 + d22 * r2
        if add_base != 0:
            out[i, 0, col] = base[i, 0, col] + s0
            out[i, 1, col] = base[i, 1, col] + s1
            out[i, 2, col] = base[i, 2, col] + s2
        else:
            out[i, 0, col] = s0
            out[i, 1, col] = s1
            out[i, 2, col] = s2


@wp.kernel
def dc_block_smooth_cliques_fused_kernel(
    r: wp.array3d[wp.float64],
    base: wp.array3d[wp.float64],
    free_m: wp.array[wp.uint8],
    clique_nodes: wp.array2d[wp.int64],
    abd_l12: wp.array3d[wp.float64],
    work_y: wp.array3d[wp.float64],
    alpha: wp.float64,
    add_base: int,
    k_col: int,
    out: wp.array3d[wp.float64],
):
    """Fused 12x12 Cholesky ABD block smoother + damping/AXPY."""
    b = wp.tid()
    for col in range(k_col):
        for i in range(12):
            ni = int(clique_nodes[b, i // 3])
            s = r[ni, i % 3, col]
            for j in range(i):
                s = s - abd_l12[b, i, j] * work_y[b, j, col]
            work_y[b, i, col] = s / abd_l12[b, i, i]
        for idx_rev in range(12):
            i = 11 - idx_rev
            s = work_y[b, i, col]
            for j in range(i + 1, 12):
                s = s - abd_l12[b, j, i] * work_y[b, j, col]
            val = s / abd_l12[b, i, i]
            work_y[b, i, col] = val
            ni = int(clique_nodes[b, i // 3])
            ai = i % 3
            if free_m[ni] != wp.uint8(0):
                if add_base != 0:
                    out[ni, ai, col] = base[ni, ai, col] + alpha * val
                else:
                    out[ni, ai, col] = alpha * val
            else:
                out[ni, ai, col] = wp.float64(0.0)


@wp.kernel
def dc_smooth_abd_chain_inv_fused_kernel(
    r: wp.array3d[wp.float64],
    base: wp.array3d[wp.float64],
    free_m: wp.array[wp.uint8],
    chain_nodes: wp.array[wp.int64],
    chain_inv: wp.array2d[wp.float64],
    dim_chain: int,
    alpha: wp.float64,
    add_base: int,
    out: wp.array3d[wp.float64],
):
    """2D-parallel (dim_chain, k_col) fused articulated ABD chain block smoother + damping/AXPY."""
    row, col = wp.tid()
    nr = int(chain_nodes[row // 3])
    ar = row % 3
    if free_m[nr] == wp.uint8(0):
        out[nr, ar, col] = wp.float64(0.0)
        return
    n_nodes_c = dim_chain // 3
    acc = wp.float64(0.0)
    for jn in range(n_nodes_c):
        nj = int(chain_nodes[jn])
        jb = jn * 3
        acc = (
            acc
            + chain_inv[row, jb + 0] * r[nj, 0, col]
            + chain_inv[row, jb + 1] * r[nj, 1, col]
            + chain_inv[row, jb + 2] * r[nj, 2, col]
        )
    if add_base != 0:
        out[nr, ar, col] = base[nr, ar, col] + alpha * acc
    else:
        out[nr, ar, col] = alpha * acc


@wp.kernel
def dc_axpy_sub_restrict_kernel(
    r_in: wp.array3d[wp.float64],
    ax_tmp: wp.array3d[wp.float64],
    b_i: wp.array3d[wp.float64],
    f2c: wp.array[wp.int64],
    k_col: int,
    rc: wp.array2d[wp.float64],
):
    """Fused residual + 6-DOF restriction: rc += P_0^T (r_in - ax_tmp) without materializing res."""
    i = wp.tid()
    c = int(f2c[i]) * 6
    for col in range(k_col):
        r0 = r_in[i, 0, col] - ax_tmp[i, 0, col]
        r1 = r_in[i, 1, col] - ax_tmp[i, 1, col]
        r2 = r_in[i, 2, col] - ax_tmp[i, 2, col]
        for d in range(6):
            v = b_i[i, 0, d] * r0 + b_i[i, 1, d] * r1 + b_i[i, 2, d] * r2
            if v != wp.float64(0.0):
                wp.atomic_add(rc, c + d, col, v)


@wp.kernel
def dc_coarse_matvec_kernel(
    rc: wp.array2d[wp.float64],
    l_ac_inv: wp.array2d[wp.float64],
    m_c: int,
    ec: wp.array2d[wp.float64],
):
    """2D-parallel (m_c, k_col) exact coarse solve ec = A_c^{-1} rc purely in Warp stream."""
    row, col = wp.tid()
    acc = wp.float64(0.0)
    for j in range(m_c):
        acc = acc + l_ac_inv[row, j] * rc[j, col]
    ec[row, col] = acc


@wp.kernel
def dc_zero_1d_kernel(arr: wp.array[wp.float64]):
    arr[wp.tid()] = wp.float64(0.0)


@wp.kernel
def dc_zero_2d_kernel(arr: wp.array2d[wp.float64], n_cols: int):
    i = wp.tid()
    for c in range(n_cols):
        arr[i, c] = wp.float64(0.0)


@wp.kernel
def dc_copy_3d_kernel(src: wp.array3d[wp.float64], dst: wp.array3d[wp.float64], k_col: int):
    i = wp.tid()
    for col in range(k_col):
        dst[i, 0, col] = src[i, 0, col]
        dst[i, 1, col] = src[i, 1, col]
        dst[i, 2, col] = src[i, 2, col]


@wp.kernel
def dc_block_smooth_nodes_kernel(
    r: wp.array3d[wp.float64],
    free_m: wp.array[wp.uint8],
    d_v_inv: wp.array3d[wp.float64],
    k_col: int,
    out: wp.array3d[wp.float64],
):
    i = wp.tid()
    if free_m[i] == wp.uint8(0):
        for col in range(k_col):
            out[i, 0, col] = wp.float64(0.0)
            out[i, 1, col] = wp.float64(0.0)
            out[i, 2, col] = wp.float64(0.0)
        return
    d00 = d_v_inv[i, 0, 0]
    d01 = d_v_inv[i, 0, 1]
    d02 = d_v_inv[i, 0, 2]
    d10 = d_v_inv[i, 1, 0]
    d11 = d_v_inv[i, 1, 1]
    d12 = d_v_inv[i, 1, 2]
    d20 = d_v_inv[i, 2, 0]
    d21 = d_v_inv[i, 2, 1]
    d22 = d_v_inv[i, 2, 2]
    for col in range(k_col):
        r0 = r[i, 0, col]
        r1 = r[i, 1, col]
        r2 = r[i, 2, col]
        out[i, 0, col] = d00 * r0 + d01 * r1 + d02 * r2
        out[i, 1, col] = d10 * r0 + d11 * r1 + d12 * r2
        out[i, 2, col] = d20 * r0 + d21 * r1 + d22 * r2


@wp.kernel
def dc_block_smooth_cliques_kernel(
    r: wp.array3d[wp.float64],
    free_m: wp.array[wp.uint8],
    clique_nodes: wp.array2d[wp.int64],
    abd_l12: wp.array3d[wp.float64],
    work_y: wp.array3d[wp.float64],
    k_col: int,
    out: wp.array3d[wp.float64],
):
    """Exact 12x12 Cholesky triangular solve for ABD cliques (zero cuSOLVER)."""
    b = wp.tid()
    for col in range(k_col):
        # Forward substitution L y = r
        for i in range(12):
            ni = int(clique_nodes[b, i // 3])
            s = r[ni, i % 3, col]
            for j in range(i):
                s = s - abd_l12[b, i, j] * work_y[b, j, col]
            work_y[b, i, col] = s / abd_l12[b, i, i]
        # Back substitution L^T x = y
        for idx_rev in range(12):
            i = 11 - idx_rev
            s = work_y[b, i, col]
            for j in range(i + 1, 12):
                s = s - abd_l12[b, j, i] * work_y[b, j, col]
            val = s / abd_l12[b, i, i]
            work_y[b, i, col] = val
            ni = int(clique_nodes[b, i // 3])
            if free_m[ni] != wp.uint8(0):
                out[ni, i % 3, col] = val
            else:
                out[ni, i % 3, col] = wp.float64(0.0)


@wp.kernel
def dc_restrict_kernel(
    res: wp.array3d[wp.float64],
    b_i: wp.array3d[wp.float64],
    f2c: wp.array[wp.int64],
    k_col: int,
    rc: wp.array2d[wp.float64],
):
    i = wp.tid()
    c = int(f2c[i]) * 6
    for col in range(k_col):
        r0 = res[i, 0, col]
        r1 = res[i, 1, col]
        r2 = res[i, 2, col]
        for d in range(6):
            v = b_i[i, 0, d] * r0 + b_i[i, 1, d] * r1 + b_i[i, 2, d] * r2
            if v != wp.float64(0.0):
                wp.atomic_add(rc, c + d, col, v)


@wp.kernel
def dc_coarse_cholesky_solve_kernel(
    rc: wp.array2d[wp.float64],
    l_ac: wp.array2d[wp.float64],
    m_dim: int,
    ec: wp.array2d[wp.float64],
):
    """Exact 6C x 6C Cholesky forward+back substitution (1 thread per RHS column, zero cuSOLVER)."""
    col = wp.tid()
    for i in range(m_dim):
        s = rc[i, col]
        for j in range(i):
            s = s - l_ac[i, j] * ec[j, col]
        ec[i, col] = s / l_ac[i, i]
    for idx_rev in range(m_dim):
        i = (m_dim - 1) - idx_rev
        s = ec[i, col]
        for j in range(i + 1, m_dim):
            s = s - l_ac[j, i] * ec[j, col]
        ec[i, col] = s / l_ac[i, i]


@wp.kernel
def dc_prolong_add_kernel(
    x0: wp.array3d[wp.float64],
    ec: wp.array2d[wp.float64],
    b_i: wp.array3d[wp.float64],
    f2c: wp.array[wp.int64],
    free_m: wp.array[wp.uint8],
    k_col: int,
    x1: wp.array3d[wp.float64],
):
    i = wp.tid()
    if free_m[i] == wp.uint8(0):
        for col in range(k_col):
            x1[i, 0, col] = wp.float64(0.0)
            x1[i, 1, col] = wp.float64(0.0)
            x1[i, 2, col] = wp.float64(0.0)
        return
    c = int(f2c[i]) * 6
    for col in range(k_col):
        for a in range(3):
            acc = x0[i, a, col]
            for d in range(6):
                acc = acc + b_i[i, a, d] * ec[c + d, col]
            x1[i, a, col] = acc


@wp.kernel
def dc_axpy_sub_kernel(
    a: wp.array3d[wp.float64],
    b: wp.array3d[wp.float64],
    scale_b: wp.float64,
    k_col: int,
    out: wp.array3d[wp.float64],
):
    """out = a + scale_b * b."""
    i = wp.tid()
    for col in range(k_col):
        out[i, 0, col] = a[i, 0, col] + scale_b * b[i, 0, col]
        out[i, 1, col] = a[i, 1, col] + scale_b * b[i, 1, col]
        out[i, 2, col] = a[i, 2, col] + scale_b * b[i, 2, col]


@wp.kernel
def dc_scale_kernel(
    a: wp.array3d[wp.float64],
    scale: wp.float64,
    k_col: int,
    out: wp.array3d[wp.float64],
):
    i = wp.tid()
    for col in range(k_col):
        out[i, 0, col] = scale * a[i, 0, col]
        out[i, 1, col] = scale * a[i, 1, col]
        out[i, 2, col] = scale * a[i, 2, col]


@wp.kernel
def dc_dot_cols_kernel(
    a: wp.array3d[wp.float64],
    b: wp.array3d[wp.float64],
    k_col: int,
    out_dot: wp.array[wp.float64],
):
    i = wp.tid()
    for col in range(k_col):
        v = (
            a[i, 0, col] * b[i, 0, col]
            + a[i, 1, col] * b[i, 1, col]
            + a[i, 2, col] * b[i, 2, col]
        )
        wp.atomic_add(out_dot, col, v)


@wp.kernel
def dc_cg_step_xr_kernel(
    x: wp.array3d[wp.float64],
    r: wp.array3d[wp.float64],
    p: wp.array3d[wp.float64],
    ap: wp.array3d[wp.float64],
    rz: wp.array[wp.float64],
    pap: wp.array[wp.float64],
    k_col: int,
):
    i = wp.tid()
    for col in range(k_col):
        rz_c = rz[col]
        pap_c = pap[col]
        alpha = wp.where(
            (rz_c > wp.float64(1.0e-28)) and (pap_c > wp.float64(1.0e-28)),
            rz_c / wp.max(pap_c, wp.float64(1.0e-30)),
            wp.float64(0.0),
        )
        x[i, 0, col] = x[i, 0, col] + alpha * p[i, 0, col]
        x[i, 1, col] = x[i, 1, col] + alpha * p[i, 1, col]
        x[i, 2, col] = x[i, 2, col] + alpha * p[i, 2, col]
        r[i, 0, col] = r[i, 0, col] - alpha * ap[i, 0, col]
        r[i, 1, col] = r[i, 1, col] - alpha * ap[i, 1, col]
        r[i, 2, col] = r[i, 2, col] - alpha * ap[i, 2, col]


@wp.kernel
def dc_cg_step_p_kernel(
    p: wp.array3d[wp.float64],
    z: wp.array3d[wp.float64],
    rz_old: wp.array[wp.float64],
    rz_new: wp.array[wp.float64],
    pap: wp.array[wp.float64],
    k_col: int,
):
    i = wp.tid()
    for col in range(k_col):
        rz_c = rz_old[col]
        rzn_c = rz_new[col]
        pap_c = pap[col]
        beta = wp.where(
            (rz_c > wp.float64(1.0e-28))
            and (pap_c > wp.float64(1.0e-28))
            and (rzn_c > wp.float64(1.0e-28)),
            rzn_c / wp.max(rz_c, wp.float64(1.0e-30)),
            wp.float64(0.0),
        )
        p[i, 0, col] = z[i, 0, col] + beta * p[i, 0, col]
        p[i, 1, col] = z[i, 1, col] + beta * p[i, 1, col]
        p[i, 2, col] = z[i, 2, col] + beta * p[i, 2, col]


def dc_spd_project_12x12_warp(
    mat: torch.Tensor, ref_mat: torch.Tensor | None = None
) -> torch.Tensor:
    """Zero-cuSOLVER O(3)-equivariant 12x12 PSD projection (Cholesky fast-path + equilibrated FP32 tred2/tql2)."""
    b = int(mat.shape[0])
    if b == 0:
        return mat
    work_a = torch.empty((12, 12, b), dtype=torch.float32, device=mat.device)
    work_v = torch.empty((12, 12, b), dtype=torch.float32, device=mat.device)
    work_d = torch.empty((12, b), dtype=torch.float32, device=mat.device)
    work_e = torch.empty((12, b), dtype=torch.float32, device=mat.device)
    out = torch.empty_like(mat)
    if ref_mat is not None:
        ref_scale = ref_mat.diagonal(dim1=-2, dim2=-1).abs().sum(dim=-1).contiguous()
        has_ref = 1
    else:
        ref_scale = torch.zeros((1,), dtype=torch.float64, device=mat.device)
        has_ref = 0
    _launch_wp(
        dc_spd_project_12x12_kernel,
        b,
        [mat.contiguous(), ref_scale, has_ref, work_a, work_v, work_d, work_e, out],
        mat.device,
    )
    return out


def dc_spd_project_dense_warp(mat: torch.Tensor) -> torch.Tensor:
    """Zero-cuSOLVER O(3)-equivariant (B, D, D) PSD projection (Cholesky + exact FP64 tred2/tql2)."""
    b = int(mat.shape[0])
    m_dim = int(mat.shape[-1])
    if b == 0 or m_dim == 0:
        return mat
    if _HAS_WP_NATIVE and mat.is_cuda and m_dim <= 24:
        return dc_spd_project_dense_fast(mat)
    mat_c = mat.detach().to(dtype=torch.float64).contiguous()
    work_a = torch.empty((m_dim, m_dim, b), dtype=torch.float64, device=mat_c.device)
    work_v = torch.empty((m_dim, m_dim, b), dtype=torch.float64, device=mat_c.device)
    work_d = torch.empty((m_dim, b), dtype=torch.float64, device=mat_c.device)
    work_e = torch.empty((m_dim, b), dtype=torch.float64, device=mat_c.device)
    out = torch.empty_like(mat_c)
    _launch_wp(dc_spd_project_dense_kernel, b, [mat_c, m_dim, work_a, work_v, work_d, work_e, out], mat_c.device)
    return out


def dc_cholesky_batch_warp(a_mat: torch.Tensor) -> torch.Tensor:
    """Zero-cuSOLVER float64 batched Cholesky L L^T = A with identity fallback."""
    b = int(a_mat.shape[0])
    m = int(a_mat.shape[1])
    l_mat = torch.empty_like(a_mat)
    if b > 0 and m > 0:
        _launch_wp(dc_cholesky_batch_kernel, b, [a_mat.contiguous(), l_mat, m], a_mat.device)
    return l_mat


@wp.kernel
def dc_build_sheared_abd_h12_kernel(
    k33_clq: wp.array3d[wp.float64],
    clique_nodes: wp.array2d[wp.int64],
    prev_axes: wp.array3d[wp.float64],
    m_d: wp.array[wp.float64],
    live_pos: wp.array2d[wp.float32],
    has_live_pos: int,
    step_in_frame: wp.array[wp.int64],
    h12_out: wp.array3d[wp.float64],
    a_orth_out: wp.array3d[wp.float64],
    a_signed_out: wp.array3d[wp.float64],
    prev_axes_out: wp.array3d[wp.float64],
):
    """Single-launch fused sheared 12x12 ABD frame + exact PSD Hessian builder (zero cuSOLVER, 100% O(3)-equivariant)."""
    b = wp.tid()
    n0 = int(clique_nodes[b, 0])
    n1 = int(clique_nodes[b, 1])
    n2 = int(clique_nodes[b, 2])
    n3 = int(clique_nodes[b, 3])

    # Reference axes (from live_pos when available, else prev_axes)
    ref00 = prev_axes[b, 0, 0]
    ref01 = prev_axes[b, 0, 1]
    ref02 = prev_axes[b, 0, 2]
    ref10 = prev_axes[b, 1, 0]
    ref11 = prev_axes[b, 1, 1]
    ref12 = prev_axes[b, 1, 2]
    ref20 = prev_axes[b, 2, 0]
    ref21 = prev_axes[b, 2, 1]
    ref22 = prev_axes[b, 2, 2]
    if has_live_pos != 0:
        q0x = wp.float64(live_pos[n0, 0])
        q0y = wp.float64(live_pos[n0, 1])
        q0z = wp.float64(live_pos[n0, 2])
        d0x = wp.float64(live_pos[n1, 0]) - q0x
        d0y = wp.float64(live_pos[n1, 1]) - q0y
        d0z = wp.float64(live_pos[n1, 2]) - q0z
        l0 = wp.max(wp.sqrt(d0x * d0x + d0y * d0y + d0z * d0z), wp.float64(1.0e-12))
        ref00 = d0x / l0
        ref01 = d0y / l0
        ref02 = d0z / l0
        d1x = wp.float64(live_pos[n2, 0]) - q0x
        d1y = wp.float64(live_pos[n2, 1]) - q0y
        d1z = wp.float64(live_pos[n2, 2]) - q0z
        l1 = wp.max(wp.sqrt(d1x * d1x + d1y * d1y + d1z * d1z), wp.float64(1.0e-12))
        ref10 = d1x / l1
        ref11 = d1y / l1
        ref12 = d1z / l1
        d2x = wp.float64(live_pos[n3, 0]) - q0x
        d2y = wp.float64(live_pos[n3, 1]) - q0y
        d2z = wp.float64(live_pos[n3, 2]) - q0z
        l2 = wp.max(wp.sqrt(d2x * d2x + d2y * d2y + d2z * d2z), wp.float64(1.0e-12))
        ref20 = d2x / l2
        ref21 = d2y / l2
        ref22 = d2z / l2

    # Sum of the 3 axis diagonal blocks: 0.25 * (H1 + H2 + H3)
    s00 = wp.float64(0.25) * (k33_clq[n1, 0, 0] + k33_clq[n2, 0, 0] + k33_clq[n3, 0, 0])
    s11 = wp.float64(0.25) * (k33_clq[n1, 1, 1] + k33_clq[n2, 1, 1] + k33_clq[n3, 1, 1])
    s22 = wp.float64(0.25) * (k33_clq[n1, 2, 2] + k33_clq[n2, 2, 2] + k33_clq[n3, 2, 2])
    s01 = wp.float64(0.125) * (
        k33_clq[n1, 0, 1] + k33_clq[n1, 1, 0]
        + k33_clq[n2, 0, 1] + k33_clq[n2, 1, 0]
        + k33_clq[n3, 0, 1] + k33_clq[n3, 1, 0]
    )
    s02 = wp.float64(0.125) * (
        k33_clq[n1, 0, 2] + k33_clq[n1, 2, 0]
        + k33_clq[n2, 0, 2] + k33_clq[n2, 2, 0]
        + k33_clq[n3, 0, 2] + k33_clq[n3, 2, 0]
    )
    s12 = wp.float64(0.125) * (
        k33_clq[n1, 1, 2] + k33_clq[n1, 2, 1]
        + k33_clq[n2, 1, 2] + k33_clq[n2, 2, 1]
        + k33_clq[n3, 1, 2] + k33_clq[n3, 2, 1]
    )

    e00, e01, e02, _, _, _, _, _, _, vx00, vx01, vx02 = _wp_eigh3x3_sym_f64(
        k33_clq[n1, 0, 0] - s00,
        k33_clq[n1, 1, 1] - s11,
        k33_clq[n1, 2, 2] - s22,
        wp.float64(0.5) * (k33_clq[n1, 0, 1] + k33_clq[n1, 1, 0]) - s01,
        wp.float64(0.5) * (k33_clq[n1, 0, 2] + k33_clq[n1, 2, 0]) - s02,
        wp.float64(0.5) * (k33_clq[n1, 1, 2] + k33_clq[n1, 2, 1]) - s12,
    )
    c_ak0 = wp.max(e02 - wp.float64(0.5) * (e00 + e01), wp.float64(0.0))

    e10, e11, e12, _, _, _, _, _, _, vx10, vx11, vx12 = _wp_eigh3x3_sym_f64(
        k33_clq[n2, 0, 0] - s00,
        k33_clq[n2, 1, 1] - s11,
        k33_clq[n2, 2, 2] - s22,
        wp.float64(0.5) * (k33_clq[n2, 0, 1] + k33_clq[n2, 1, 0]) - s01,
        wp.float64(0.5) * (k33_clq[n2, 0, 2] + k33_clq[n2, 2, 0]) - s02,
        wp.float64(0.5) * (k33_clq[n2, 1, 2] + k33_clq[n2, 2, 1]) - s12,
    )
    c_ak1 = wp.max(e12 - wp.float64(0.5) * (e10 + e11), wp.float64(0.0))

    e20, e21, e22, _, _, _, _, _, _, vx20, vx21, vx22 = _wp_eigh3x3_sym_f64(
        k33_clq[n3, 0, 0] - s00,
        k33_clq[n3, 1, 1] - s11,
        k33_clq[n3, 2, 2] - s22,
        wp.float64(0.5) * (k33_clq[n3, 0, 1] + k33_clq[n3, 1, 0]) - s01,
        wp.float64(0.5) * (k33_clq[n3, 0, 2] + k33_clq[n3, 2, 0]) - s02,
        wp.float64(0.5) * (k33_clq[n3, 1, 2] + k33_clq[n3, 2, 1]) - s12,
    )
    c_ak2 = wp.max(e22 - wp.float64(0.5) * (e20 + e21), wp.float64(0.0))

    # Align axes handedness + best SO(3) sign flip against ref_axes
    det_v = (
        vx00 * (vx11 * vx22 - vx12 * vx21)
        - vx01 * (vx10 * vx22 - vx12 * vx20)
        + vx02 * (vx10 * vx21 - vx11 * vx20)
    )
    det_p = (
        ref00 * (ref11 * ref22 - ref12 * ref21)
        - ref01 * (ref10 * ref22 - ref12 * ref20)
        + ref02 * (ref10 * ref21 - ref11 * ref20)
    )
    if det_v * det_p < wp.float64(0.0):
        vx20 = -vx20
        vx21 = -vx21
        vx22 = -vx22

    d0 = vx00 * ref00 + vx01 * ref01 + vx02 * ref02
    d1 = vx10 * ref10 + vx11 * ref11 + vx12 * ref12
    d2 = vx20 * ref20 + vx21 * ref21 + vx22 * ref22
    sc0 = d0 + d1 + d2
    sc1 = d0 - d1 - d2
    sc2 = -d0 + d1 - d2
    sc3 = -d0 - d1 + d2
    best = int(0)
    best_sc = sc0
    if sc1 > best_sc:
        best = int(1)
        best_sc = sc1
    if sc2 > best_sc:
        best = int(2)
        best_sc = sc2
    if sc3 > best_sc:
        best = int(3)
    sg0 = wp.where((best == 0) or (best == 1), wp.float64(1.0), wp.float64(-1.0))
    sg1 = wp.where((best == 0) or (best == 2), wp.float64(1.0), wp.float64(-1.0))
    sg2 = wp.where((best == 0) or (best == 3), wp.float64(1.0), wp.float64(-1.0))
    as00 = vx00 * sg0
    as01 = vx01 * sg0
    as02 = vx02 * sg0
    as10 = vx10 * sg1
    as11 = vx11 * sg1
    as12 = vx12 * sg1
    as20 = vx20 * sg2
    as21 = vx21 * sg2
    as22 = vx22 * sg2

    a_signed_out[b, 0, 0] = as00
    a_signed_out[b, 0, 1] = as01
    a_signed_out[b, 0, 2] = as02
    a_signed_out[b, 1, 0] = as10
    a_signed_out[b, 1, 1] = as11
    a_signed_out[b, 1, 2] = as12
    a_signed_out[b, 2, 0] = as20
    a_signed_out[b, 2, 1] = as21
    a_signed_out[b, 2, 2] = as22
    if has_live_pos == 0 and int(step_in_frame[0]) >= 1:
        prev_axes_out[b, 0, 0] = as00
        prev_axes_out[b, 0, 1] = as01
        prev_axes_out[b, 0, 2] = as02
        prev_axes_out[b, 1, 0] = as10
        prev_axes_out[b, 1, 1] = as11
        prev_axes_out[b, 1, 2] = as12
        prev_axes_out[b, 2, 0] = as20
        prev_axes_out[b, 2, 1] = as21
        prev_axes_out[b, 2, 2] = as22

    # 5-iter Newton-Schulz polar orthonormalization of a_signed -> a_orth
    rn0 = wp.max(wp.sqrt(as00 * as00 + as01 * as01 + as02 * as02), wp.float64(1.0e-12))
    rn1 = wp.max(wp.sqrt(as10 * as10 + as11 * as11 + as12 * as12), wp.float64(1.0e-12))
    rn2 = wp.max(wp.sqrt(as20 * as20 + as21 * as21 + as22 * as22), wp.float64(1.0e-12))
    x00 = as00 / rn0
    x01 = as01 / rn0
    x02 = as02 / rn0
    x10 = as10 / rn1
    x11 = as11 / rn1
    x12 = as12 / rn1
    x20 = as20 / rn2
    x21 = as21 / rn2
    x22 = as22 / rn2
    det_x = (
        x00 * (x11 * x22 - x12 * x21)
        - x01 * (x10 * x22 - x12 * x20)
        + x02 * (x10 * x21 - x11 * x20)
    )
    if wp.abs(det_x) < wp.float64(1.0e-6):
        x00 = wp.float64(1.0)
        x01 = wp.float64(0.0)
        x02 = wp.float64(0.0)
        x10 = wp.float64(0.0)
        x11 = wp.float64(1.0)
        x12 = wp.float64(0.0)
        x20 = wp.float64(0.0)
        x21 = wp.float64(0.0)
        x22 = wp.float64(1.0)
    for _ns in range(5):
        r00 = wp.float64(3.0) - (x00 * x00 + x10 * x10 + x20 * x20)
        r01 = -(x00 * x01 + x10 * x11 + x20 * x21)
        r02 = -(x00 * x02 + x10 * x12 + x20 * x22)
        r11 = wp.float64(3.0) - (x01 * x01 + x11 * x11 + x21 * x21)
        r12 = -(x01 * x02 + x11 * x12 + x21 * x22)
        r22 = wp.float64(3.0) - (x02 * x02 + x12 * x12 + x22 * x22)
        nx00 = wp.float64(0.5) * (x00 * r00 + x01 * r01 + x02 * r02)
        nx01 = wp.float64(0.5) * (x00 * r01 + x01 * r11 + x02 * r12)
        nx02 = wp.float64(0.5) * (x00 * r02 + x01 * r12 + x02 * r22)
        nx10 = wp.float64(0.5) * (x10 * r00 + x11 * r01 + x12 * r02)
        nx11 = wp.float64(0.5) * (x10 * r01 + x11 * r11 + x12 * r12)
        nx12 = wp.float64(0.5) * (x10 * r02 + x11 * r12 + x12 * r22)
        nx20 = wp.float64(0.5) * (x20 * r00 + x21 * r01 + x22 * r02)
        nx21 = wp.float64(0.5) * (x20 * r01 + x21 * r11 + x22 * r12)
        nx22 = wp.float64(0.5) * (x20 * r02 + x21 * r12 + x22 * r22)
        x00 = nx00
        x01 = nx01
        x02 = nx02
        x10 = nx10
        x11 = nx11
        x12 = nx12
        x20 = nx20
        x21 = nx21
        x22 = nx22
    a_orth_out[b, 0, 0] = x00
    a_orth_out[b, 0, 1] = x01
    a_orth_out[b, 0, 2] = x02
    a_orth_out[b, 1, 0] = x10
    a_orth_out[b, 1, 1] = x11
    a_orth_out[b, 1, 2] = x12
    a_orth_out[b, 2, 0] = x20
    a_orth_out[b, 2, 1] = x21
    a_orth_out[b, 2, 2] = x22

    # Exact 3-scalar median c2_l2 and scaled sheared axes a_rows
    c_max = wp.max(c_ak0, wp.max(c_ak1, c_ak2))
    c_min = wp.min(c_ak0, wp.min(c_ak1, c_ak2))
    c2_l2 = wp.max((c_ak0 + c_ak1 + c_ak2) - c_max - c_min, wp.float64(1.0e-12))
    akn0 = wp.sqrt(wp.clamp(c_ak0 / c2_l2, wp.float64(0.25), wp.float64(4.0)))
    akn1 = wp.sqrt(wp.clamp(c_ak1 / c2_l2, wp.float64(0.25), wp.float64(4.0)))
    akn2 = wp.sqrt(wp.clamp(c_ak2 / c2_l2, wp.float64(0.25), wp.float64(4.0)))
    ar00 = as00 * akn0
    ar01 = as01 * akn0
    ar02 = as02 * akn0
    ar10 = as10 * akn1
    ar11 = as11 * akn1
    ar12 = as12 * akn1
    ar20 = as20 * akn2
    ar21 = as21 * akn2
    ar22 = as22 * akn2

    # aat = A A^T (columns of A are rows of a_rows).
    # Theorem: H9_GN = c2_l2 * (al ak^T + delta_kl * A A^T) satisfies
    #   v^T H9_GN v = (c2_l2 / 2) ||A^T V + V^T A||_F^2 >= 0 unconditionally for all A!
    # Projecting the 3x3 O(3)-invariant shear matrix S_off to PSD via 3x3 register Jacobi gives
    #   H9 = H9_GN + c2_l2 * (S_off_psd (x) I_3) >= 0 (100% exact PSD, 100% O(3)-equivariant, zero 9x9 eigensolve!).
    aat00 = ar00 * ar00 + ar10 * ar10 + ar20 * ar20
    aat01 = ar00 * ar01 + ar10 * ar11 + ar20 * ar21
    aat02 = ar00 * ar02 + ar10 * ar12 + ar20 * ar22
    aat11 = ar01 * ar01 + ar11 * ar11 + ar21 * ar21
    aat12 = ar01 * ar02 + ar11 * ar12 + ar21 * ar22
    aat22 = ar02 * ar02 + ar12 * ar12 + ar22 * ar22

    so01 = ar00 * ar10 + ar01 * ar11 + ar02 * ar12
    so02 = ar00 * ar20 + ar01 * ar21 + ar02 * ar22
    so12 = ar10 * ar20 + ar11 * ar21 + ar12 * ar22
    sp00 = wp.float64(0.0)
    sp11 = wp.float64(0.0)
    sp22 = wp.float64(0.0)
    sp01 = wp.float64(0.0)
    sp02 = wp.float64(0.0)
    sp12 = wp.float64(0.0)
    if (wp.abs(so01) + wp.abs(so02) + wp.abs(so12)) > wp.float64(1.0e-12):
        se0, se1, se2, sv00, sv10, sv20, sv01, sv11, sv21, sv02, sv12, sv22 = _wp_eigh3x3_sym_f64(
            wp.float64(0.0), wp.float64(0.0), wp.float64(0.0), so01, so02, so12
        )
        pe0 = wp.max(se0, wp.float64(0.0))
        pe1 = wp.max(se1, wp.float64(0.0))
        pe2 = wp.max(se2, wp.float64(0.0))
        sp00 = pe0 * sv00 * sv00 + pe1 * sv01 * sv01 + pe2 * sv02 * sv02
        sp11 = pe0 * sv10 * sv10 + pe1 * sv11 * sv11 + pe2 * sv12 * sv12
        sp22 = pe0 * sv20 * sv20 + pe1 * sv21 * sv21 + pe2 * sv22 * sv22
        sp01 = pe0 * sv00 * sv10 + pe1 * sv01 * sv11 + pe2 * sv02 * sv12
        sp02 = pe0 * sv00 * sv20 + pe1 * sv01 * sv21 + pe2 * sv02 * sv22
        sp12 = pe0 * sv10 * sv20 + pe1 * sv11 * sv21 + pe2 * sv12 * sv22

    a_mat = wp.mat33d(ar00, ar01, ar02, ar10, ar11, ar12, ar20, ar21, ar22)
    s_psd = wp.mat33d(sp00, sp01, sp02, sp01, sp11, sp12, sp02, sp12, sp22)

    # Assemble exact PSD 9x9 axes block directly into h12_out[b, 3:12, 3:12]
    for k in range(3):
        ak0 = a_mat[k, 0]
        ak1 = a_mat[k, 1]
        ak2 = a_mat[k, 2]
        for l_idx in range(3):
            al0 = a_mat[l_idx, 0]
            al1 = a_mat[l_idx, 1]
            al2 = a_mat[l_idx, 2]
            so = s_psd[k, l_idx]
            is_diag = int(1) if k == l_idx else int(0)
            rk = 3 + 3 * k
            cl = 3 + 3 * l_idx
            h12_out[b, rk + 0, cl + 0] = c2_l2 * (al0 * ak0 + so + (aat00 if is_diag != 0 else wp.float64(0.0)))
            h12_out[b, rk + 0, cl + 1] = c2_l2 * (al0 * ak1 + (aat01 if is_diag != 0 else wp.float64(0.0)))
            h12_out[b, rk + 0, cl + 2] = c2_l2 * (al0 * ak2 + (aat02 if is_diag != 0 else wp.float64(0.0)))
            h12_out[b, rk + 1, cl + 0] = c2_l2 * (al1 * ak0 + (aat01 if is_diag != 0 else wp.float64(0.0)))
            h12_out[b, rk + 1, cl + 1] = c2_l2 * (al1 * ak1 + so + (aat11 if is_diag != 0 else wp.float64(0.0)))
            h12_out[b, rk + 1, cl + 2] = c2_l2 * (al1 * ak2 + (aat12 if is_diag != 0 else wp.float64(0.0)))
            h12_out[b, rk + 2, cl + 0] = c2_l2 * (al2 * ak0 + (aat02 if is_diag != 0 else wp.float64(0.0)))
            h12_out[b, rk + 2, cl + 1] = c2_l2 * (al2 * ak1 + (aat12 if is_diag != 0 else wp.float64(0.0)))
            h12_out[b, rk + 2, cl + 2] = c2_l2 * (al2 * ak2 + so + (aat22 if is_diag != 0 else wp.float64(0.0)))

    # Lift 9x9 -> 12x12 (q0 rows/cols)
    for i in range(3):
        for j in range(3):
            acc00 = wp.float64(0.0)
            for k in range(3):
                for l_idx in range(3):
                    acc00 = acc00 + h12_out[b, 3 + 3 * k + i, 3 + 3 * l_idx + j]
            h12_out[b, i, j] = acc00
        for l_idx in range(3):
            for j in range(3):
                acc0l = wp.float64(0.0)
                for k in range(3):
                    acc0l = acc0l - h12_out[b, 3 + 3 * k + i, 3 + 3 * l_idx + j]
                h12_out[b, i, 3 + 3 * l_idx + j] = acc0l
                h12_out[b, 3 + 3 * l_idx + j, i] = acc0l

    # Add exact consistent ABD mass off-diagonals M_0k = M_k0 = -m_d[q_k] * I_3
    m0 = m_d[n0]
    m1 = m_d[n1]
    m2 = m_d[n2]
    m3 = m_d[n3]
    if m0 > wp.float64(1.001) * (m1 + m2 + m3):
        for a in range(3):
            h12_out[b, a, 3 + a] = h12_out[b, a, 3 + a] - m1
            h12_out[b, 3 + a, a] = h12_out[b, 3 + a, a] - m1
            h12_out[b, a, 6 + a] = h12_out[b, a, 6 + a] - m2
            h12_out[b, 6 + a, a] = h12_out[b, 6 + a, a] - m2
            h12_out[b, a, 9 + a] = h12_out[b, a, 9 + a] - m3
            h12_out[b, 9 + a, a] = h12_out[b, 9 + a, a] - m3


@wp.kernel
def dc_surrogate_cap_kinv_kernel(
    k33_base: wp.array3d[wp.float64],
    k33_after_joints: wp.array3d[wp.float64],
    k_rest_tr: wp.array[wp.float64],
    dyn_diag: wp.array3d[wp.float64],
    in_clique_u8: wp.array[wp.uint8],
    contact_mult: wp.float64,
    k_el_c_out: wp.array[wp.float64],
    k_contact_rem_out: wp.array3d[wp.float64],
    k_inv_out: wp.array3d[wp.float64],
    contact_active_u8: wp.array[wp.uint8],
):
    """Fused post-joint cap + k_contact_rem + k_inv kernel for scenes with ball joints."""
    i = wp.tid()
    d00 = dyn_diag[i, 0, 0]
    d11 = dyn_diag[i, 1, 1]
    d22 = dyn_diag[i, 2, 2]
    dyn_tr = wp.max((d00 + d11 + d22) / wp.float64(3.0), wp.float64(0.0))
    kr = k_rest_tr[i]
    k_cap = contact_mult * kr
    if dyn_tr > wp.float64(1.0e-6) * wp.max(kr, wp.float64(1.0)):
        contact_active_u8[0] = wp.uint8(1)

    if in_clique_u8[i] == wp.uint8(0):
        k00, k11, k22, k01, k02, k12 = _wp_psd_safeguard3x3_f64(
            k33_after_joints[i, 0, 0], k33_after_joints[i, 0, 1], k33_after_joints[i, 0, 2],
            k33_after_joints[i, 1, 0], k33_after_joints[i, 1, 1], k33_after_joints[i, 1, 2],
            k33_after_joints[i, 2, 0], k33_after_joints[i, 2, 1], k33_after_joints[i, 2, 2],
        )
        k_el_tr = wp.max((k00 + k11 + k22) / wp.float64(3.0), wp.float64(0.0))
        is_ext = k_el_tr > k_cap
        if is_ext:
            contact_active_u8[0] = wp.uint8(1)
        cap_ratio = wp.where(is_ext, k_cap / wp.max(k_el_tr, wp.float64(1.0e-12)), wp.float64(1.0))
        rem_ratio = wp.float64(1.0) - cap_ratio
        k_el_c = k_el_tr * cap_ratio
        k_el_c_out[i] = k_el_c
        k_contact_rem_out[i, 0, 0] = k00 * rem_ratio
        k_contact_rem_out[i, 0, 1] = k01 * rem_ratio
        k_contact_rem_out[i, 0, 2] = k02 * rem_ratio
        k_contact_rem_out[i, 1, 0] = k01 * rem_ratio
        k_contact_rem_out[i, 1, 1] = k11 * rem_ratio
        k_contact_rem_out[i, 1, 2] = k12 * rem_ratio
        k_contact_rem_out[i, 2, 0] = k02 * rem_ratio
        k_contact_rem_out[i, 2, 1] = k12 * rem_ratio
        k_contact_rem_out[i, 2, 2] = k22 * rem_ratio
        reg_i = wp.max(wp.float64(1.0e-5) * k_el_c, wp.float64(1.0e-12))
        i00, i01, i02, i10, i11, i12, i20, i21, i22 = _wp_inv3x3_f64(
            k00 * cap_ratio + reg_i, k01 * cap_ratio, k02 * cap_ratio,
            k01 * cap_ratio, k11 * cap_ratio + reg_i, k12 * cap_ratio,
            k02 * cap_ratio, k12 * cap_ratio, k22 * cap_ratio + reg_i,
        )
        k_inv_out[i, 0, 0] = i00
        k_inv_out[i, 0, 1] = i01
        k_inv_out[i, 0, 2] = i02
        k_inv_out[i, 1, 0] = i10
        k_inv_out[i, 1, 1] = i11
        k_inv_out[i, 1, 2] = i12
        k_inv_out[i, 2, 0] = i20
        k_inv_out[i, 2, 1] = i21
        k_inv_out[i, 2, 2] = i22
    else:
        b00 = k33_base[i, 0, 0]
        b01 = k33_base[i, 0, 1]
        b02 = k33_base[i, 0, 2]
        b11 = k33_base[i, 1, 1]
        b12 = k33_base[i, 1, 2]
        b22 = k33_base[i, 2, 2]
        k_tr = wp.max((b00 + b11 + b22) / wp.float64(3.0), wp.float64(0.0))
        clq_c = k_tr > k_cap
        if clq_c:
            contact_active_u8[0] = wp.uint8(1)
        cap_clq = wp.where(clq_c, k_cap / wp.max(k_tr, wp.float64(1.0e-12)), wp.float64(1.0))
        rem_clq = wp.float64(1.0) - cap_clq
        k_el_c_out[i] = wp.float64(0.0)
        k_contact_rem_out[i, 0, 0] = b00 * rem_clq
        k_contact_rem_out[i, 0, 1] = b01 * rem_clq
        k_contact_rem_out[i, 0, 2] = b02 * rem_clq
        k_contact_rem_out[i, 1, 0] = b01 * rem_clq
        k_contact_rem_out[i, 1, 1] = b11 * rem_clq
        k_contact_rem_out[i, 1, 2] = b12 * rem_clq
        k_contact_rem_out[i, 2, 0] = b02 * rem_clq
        k_contact_rem_out[i, 2, 1] = b12 * rem_clq
        k_contact_rem_out[i, 2, 2] = b22 * rem_clq
        inv_reg = wp.float64(1.0e12)
        k_inv_out[i, 0, 0] = inv_reg
        k_inv_out[i, 0, 1] = wp.float64(0.0)
        k_inv_out[i, 0, 2] = wp.float64(0.0)
        k_inv_out[i, 1, 0] = wp.float64(0.0)
        k_inv_out[i, 1, 1] = inv_reg
        k_inv_out[i, 1, 2] = wp.float64(0.0)
        k_inv_out[i, 2, 0] = wp.float64(0.0)
        k_inv_out[i, 2, 1] = wp.float64(0.0)
        k_inv_out[i, 2, 2] = inv_reg


@wp.kernel
def dc_surrogate_verts_kernel(
    h6: wp.array2d[wp.float32],
    m_diag: wp.array[wp.float32],
    k_rest_tr: wp.array[wp.float64],
    dyn_diag: wp.array3d[wp.float64],
    in_clique_u8: wp.array[wp.uint8],
    contact_mult: wp.float64,
    m_d_out: wp.array[wp.float64],
    k33_out: wp.array3d[wp.float64],
    k_el_c_out: wp.array[wp.float64],
    k_contact_rem_out: wp.array3d[wp.float64],
    k_inv_out: wp.array3d[wp.float64],
    contact_active_u8: wp.array[wp.uint8],
):
    """Fused per-vertex surrogate preparation (unpack h6, subtract m_d and dyn_diag, cap, k_inv)."""
    i = wp.tid()
    md = wp.max(wp.float64(m_diag[i]), wp.float64(1.0e-12))
    m_d_out[i] = md

    h00 = wp.float64(h6[i, 0]) - md
    h11 = wp.float64(h6[i, 1]) - md
    h22 = wp.float64(h6[i, 2]) - md
    h01 = wp.float64(h6[i, 3])
    h02 = wp.float64(h6[i, 4])
    h12 = wp.float64(h6[i, 5])
    t00, t11, t22, t01, t02, t12 = _wp_psd_safeguard3x3_f64(
        h00, h01, h02, h01, h11, h12, h02, h12, h22
    )

    d00 = dyn_diag[i, 0, 0]
    d11 = dyn_diag[i, 1, 1]
    d22 = dyn_diag[i, 2, 2]
    d01 = wp.float64(0.5) * (dyn_diag[i, 0, 1] + dyn_diag[i, 1, 0])
    d02 = wp.float64(0.5) * (dyn_diag[i, 0, 2] + dyn_diag[i, 2, 0])
    d12 = wp.float64(0.5) * (dyn_diag[i, 1, 2] + dyn_diag[i, 2, 1])

    k00, k11, k22, k01, k02, k12 = _wp_psd_safeguard3x3_f64(
        t00 - d00, t01 - d01, t02 - d02,
        t01 - d01, t11 - d11, t12 - d12,
        t02 - d02, t12 - d12, t22 - d22,
    )
    k33_out[i, 0, 0] = k00
    k33_out[i, 0, 1] = k01
    k33_out[i, 0, 2] = k02
    k33_out[i, 1, 0] = k01
    k33_out[i, 1, 1] = k11
    k33_out[i, 1, 2] = k12
    k33_out[i, 2, 0] = k02
    k33_out[i, 2, 1] = k12
    k33_out[i, 2, 2] = k22

    k_tr = wp.max((k00 + k11 + k22) / wp.float64(3.0), wp.float64(0.0))
    dyn_tr = wp.max((d00 + d11 + d22) / wp.float64(3.0), wp.float64(0.0))
    kr = k_rest_tr[i]
    k_cap = contact_mult * kr

    if dyn_tr > wp.float64(1.0e-6) * wp.max(kr, wp.float64(1.0)):
        contact_active_u8[0] = wp.uint8(1)

    if in_clique_u8[i] == wp.uint8(0):
        is_ext = k_tr > k_cap
        if is_ext:
            contact_active_u8[0] = wp.uint8(1)
        cap_ratio = wp.where(is_ext, k_cap / wp.max(k_tr, wp.float64(1.0e-12)), wp.float64(1.0))
        rem_ratio = wp.float64(1.0) - cap_ratio
        k_el_c = k_tr * cap_ratio
        k_el_c_out[i] = k_el_c

        k_contact_rem_out[i, 0, 0] = k00 * rem_ratio
        k_contact_rem_out[i, 0, 1] = k01 * rem_ratio
        k_contact_rem_out[i, 0, 2] = k02 * rem_ratio
        k_contact_rem_out[i, 1, 0] = k01 * rem_ratio
        k_contact_rem_out[i, 1, 1] = k11 * rem_ratio
        k_contact_rem_out[i, 1, 2] = k12 * rem_ratio
        k_contact_rem_out[i, 2, 0] = k02 * rem_ratio
        k_contact_rem_out[i, 2, 1] = k12 * rem_ratio
        k_contact_rem_out[i, 2, 2] = k22 * rem_ratio

        reg_i = wp.max(wp.float64(1.0e-5) * k_el_c, wp.float64(1.0e-12))
        i00, i01, i02, i10, i11, i12, i20, i21, i22 = _wp_inv3x3_f64(
            k00 * cap_ratio + reg_i, k01 * cap_ratio, k02 * cap_ratio,
            k01 * cap_ratio, k11 * cap_ratio + reg_i, k12 * cap_ratio,
            k02 * cap_ratio, k12 * cap_ratio, k22 * cap_ratio + reg_i,
        )
        k_inv_out[i, 0, 0] = i00
        k_inv_out[i, 0, 1] = i01
        k_inv_out[i, 0, 2] = i02
        k_inv_out[i, 1, 0] = i10
        k_inv_out[i, 1, 1] = i11
        k_inv_out[i, 1, 2] = i12
        k_inv_out[i, 2, 0] = i20
        k_inv_out[i, 2, 1] = i21
        k_inv_out[i, 2, 2] = i22
    else:
        clq_c = k_tr > k_cap
        if clq_c:
            contact_active_u8[0] = wp.uint8(1)
        cap_clq = wp.where(clq_c, k_cap / wp.max(k_tr, wp.float64(1.0e-12)), wp.float64(1.0))
        rem_clq = wp.float64(1.0) - cap_clq
        k_el_c_out[i] = wp.float64(0.0)
        k_contact_rem_out[i, 0, 0] = k00 * rem_clq
        k_contact_rem_out[i, 0, 1] = k01 * rem_clq
        k_contact_rem_out[i, 0, 2] = k02 * rem_clq
        k_contact_rem_out[i, 1, 0] = k01 * rem_clq
        k_contact_rem_out[i, 1, 1] = k11 * rem_clq
        k_contact_rem_out[i, 1, 2] = k12 * rem_clq
        k_contact_rem_out[i, 2, 0] = k02 * rem_clq
        k_contact_rem_out[i, 2, 1] = k12 * rem_clq
        k_contact_rem_out[i, 2, 2] = k22 * rem_clq

        inv_reg = wp.float64(1.0e12)
        k_inv_out[i, 0, 0] = inv_reg
        k_inv_out[i, 0, 1] = wp.float64(0.0)
        k_inv_out[i, 0, 2] = wp.float64(0.0)
        k_inv_out[i, 1, 0] = wp.float64(0.0)
        k_inv_out[i, 1, 1] = inv_reg
        k_inv_out[i, 1, 2] = wp.float64(0.0)
        k_inv_out[i, 2, 0] = wp.float64(0.0)
        k_inv_out[i, 2, 1] = wp.float64(0.0)
        k_inv_out[i, 2, 2] = inv_reg


@wp.kernel
def dc_surrogate_planar_shell_kernel(
    k33_in: wp.array3d[wp.float64],
    k33_after_joints: wp.array3d[wp.float64],
    m_d: wp.array[wp.float64],
    k_rest_tr: wp.array[wp.float64],
    in_clique_u8: wp.array[wp.uint8],
    has_normal_u8: wp.array[wp.uint8],
    is_joint_u8: wp.array[wp.uint8],
    k_scene_max_arr: wp.array[wp.float64],
    contact_mult: wp.float64,
    shell_normal_alpha: wp.float64,
    shell_cond_beta: wp.float64,
    shell_min_ratio: wp.float64,
    k_el_c_out: wp.array[wp.float64],
    k_inv_out: wp.array3d[wp.float64],
    contact_active_u8: wp.array[wp.uint8],
):
    """Fused planar-shell barrier detection + O(3)-equivariant normal spectral softening + k_inv."""
    i = wp.tid()
    if in_clique_u8[i] != wp.uint8(0):
        return
    if has_normal_u8[i] == wp.uint8(0):
        return
    k00, k11, k22, k01, k02, k12 = _wp_psd_safeguard3x3_f64(
        k33_after_joints[i, 0, 0],
        k33_after_joints[i, 0, 1],
        k33_after_joints[i, 0, 2],
        k33_after_joints[i, 1, 0],
        k33_after_joints[i, 1, 1],
        k33_after_joints[i, 1, 2],
        k33_after_joints[i, 2, 0],
        k33_after_joints[i, 2, 1],
        k33_after_joints[i, 2, 2],
    )
    md = m_d[i]
    tr_k = wp.max(k00 + k11 + k22, wp.float64(1.0e-12))
    k_el_tr = wp.max((k00 + k11 + k22) / wp.float64(3.0), wp.float64(0.0))
    frob2_k = (
        k00 * k00
        + k11 * k11
        + k22 * k22
        + wp.float64(2.0) * (k01 * k01 + k02 * k02 + k12 * k12)
    )
    kr = k_rest_tr[i]
    if (frob2_k > wp.float64(0.58) * tr_k * tr_k and tr_k > wp.float64(15.0) * md) or (
        k_el_tr > wp.float64(1.10) * kr
    ):
        contact_active_u8[0] = wp.uint8(1)

    if shell_normal_alpha >= wp.float64(1.0) or is_joint_u8[i] != wp.uint8(0):
        return
    k_cap = contact_mult * kr
    if k_el_tr > k_cap:
        return

    e0, e1, _e2, v00, v01, v02, _v10, _v11, _v12, _v20, _v21, _v22 = _wp_eigh3x3_sym_f64(
        k00, k11, k22, k01, k02, k12
    )
    l0 = wp.max(e0, wp.float64(0.0))
    l1 = wp.max(e1, wp.float64(0.0))
    if not (l1 > wp.float64(1.05) * l0 and l0 > shell_min_ratio * md):
        return

    l0_floor = wp.min(l0, shell_cond_beta * k_scene_max_arr[0])
    l0_new = wp.max(shell_normal_alpha * l0, l0_floor)
    dl = l0 - l0_new
    ke00 = k00 - dl * v00 * v00
    ke11 = k11 - dl * v01 * v01
    ke22 = k22 - dl * v02 * v02
    ke01 = k01 - dl * v00 * v01
    ke02 = k02 - dl * v00 * v02
    ke12 = k12 - dl * v01 * v02
    k_el_c = wp.max((ke00 + ke11 + ke22) / wp.float64(3.0), wp.float64(0.0))
    k_el_c_out[i] = k_el_c
    reg_i = wp.max(wp.float64(1.0e-5) * l0_new, wp.float64(1.0e-12))
    i00, i01, i02, i10, i11, i12, i20, i21, i22 = _wp_inv3x3_f64(
        ke00 + reg_i, ke01, ke02,
        ke01, ke11 + reg_i, ke12,
        ke02, ke12, ke22 + reg_i,
    )
    k_inv_out[i, 0, 0] = i00
    k_inv_out[i, 0, 1] = i01
    k_inv_out[i, 0, 2] = i02
    k_inv_out[i, 1, 0] = i10
    k_inv_out[i, 1, 1] = i11
    k_inv_out[i, 1, 2] = i12
    k_inv_out[i, 2, 0] = i20
    k_inv_out[i, 2, 1] = i21
    k_inv_out[i, 2, 2] = i22


@wp.kernel
def dc_surrogate_edges_raw_kernel(
    u_e: wp.array[wp.int64],
    v_e: wp.array[wp.int64],
    k_inv: wp.array3d[wp.float64],
    w_raw_out: wp.array3d[wp.float64],
    deg_w: wp.array[wp.float64],
):
    e = wp.tid()
    u = int(u_e[e])
    v = int(v_e[e])
    i00, i01, i02, i10, i11, i12, i20, i21, i22 = _wp_inv3x3_f64(
        k_inv[u, 0, 0] + k_inv[v, 0, 0],
        k_inv[u, 0, 1] + k_inv[v, 0, 1],
        k_inv[u, 0, 2] + k_inv[v, 0, 2],
        k_inv[u, 1, 0] + k_inv[v, 1, 0],
        k_inv[u, 1, 1] + k_inv[v, 1, 1],
        k_inv[u, 1, 2] + k_inv[v, 1, 2],
        k_inv[u, 2, 0] + k_inv[v, 2, 0],
        k_inv[u, 2, 1] + k_inv[v, 2, 1],
        k_inv[u, 2, 2] + k_inv[v, 2, 2],
    )
    w_raw_out[e, 0, 0] = i00
    w_raw_out[e, 0, 1] = i01
    w_raw_out[e, 0, 2] = i02
    w_raw_out[e, 1, 0] = i10
    w_raw_out[e, 1, 1] = i11
    w_raw_out[e, 1, 2] = i12
    w_raw_out[e, 2, 0] = i20
    w_raw_out[e, 2, 1] = i21
    w_raw_out[e, 2, 2] = i22
    w_tr = wp.max((i00 + i11 + i22) / wp.float64(3.0), wp.float64(0.0))
    wp.atomic_add(deg_w, u, w_tr)
    wp.atomic_add(deg_w, v, w_tr)


@wp.kernel
def dc_surrogate_edges_scale_kernel(
    u_e: wp.array[wp.int64],
    v_e: wp.array[wp.int64],
    k_el_c: wp.array[wp.float64],
    deg_w: wp.array[wp.float64],
    scale_gamma: wp.float64,
    w_e: wp.array3d[wp.float64],
):
    e = wp.tid()
    u = int(u_e[e])
    v = int(v_e[e])
    s_u = (scale_gamma * k_el_c[u]) / wp.max(deg_w[u], wp.float64(1.0e-12))
    s_v = (scale_gamma * k_el_c[v]) / wp.max(deg_w[v], wp.float64(1.0e-12))
    sc = wp.min(wp.min(s_u, s_v), wp.float64(1.0))
    for a in range(3):
        for b in range(3):
            w_e[e, a, b] = w_e[e, a, b] * sc


@wp.kernel
def dc_symmetrize_dense_kernel(
    h_in: wp.array2d[wp.float64],
    h_out: wp.array2d[wp.float64],
):
    r, c = wp.tid()
    h_out[r, c] = wp.float64(0.5) * (h_in[r, c] + h_in[c, r])


@wp.kernel
def dc_equilibrate_dense_f32_kernel(
    h_sym: wp.array2d[wp.float64],
    inv_sqrt_blk: wp.array[wp.float64],
    h_eq32: wp.array2d[wp.float32],
):
    """O(3)-equivariant isotropic 3x3-block-trace equilibration to float32 for fast Cholesky + FP64 IR."""
    r, c = wp.tid()
    val = h_sym[r, c] * inv_sqrt_blk[r // 3] * inv_sqrt_blk[c // 3]
    if r == c:
        val = val + wp.float64(1.0e-6)
    h_eq32[r, c] = wp.float32(val)


@wp.kernel
def dc_dense_post_and_dv_kernel(
    h_sym: wp.array2d[wp.float64],
    m_d: wp.array[wp.float64],
    in_clique_u8: wp.array[wp.uint8],
    d_v_out: wp.array3d[wp.float64],
    d_v_inv_out: wp.array3d[wp.float64],
    nn_weight_out: wp.array[wp.float64],
):
    """Extract D_v, D_v_inv, and nn_filter_weight directly from dense H_surr_dyn + add isotropic 1e-8 reg."""
    i = wp.tid()
    r = 3 * i
    a00 = h_sym[r + 0, r + 0]
    a01 = h_sym[r + 0, r + 1]
    a02 = h_sym[r + 0, r + 2]
    a11 = h_sym[r + 1, r + 1]
    a12 = h_sym[r + 1, r + 2]
    a22 = h_sym[r + 2, r + 2]

    d_v_out[i, 0, 0] = a00
    d_v_out[i, 0, 1] = a01
    d_v_out[i, 0, 2] = a02
    d_v_out[i, 1, 0] = a01
    d_v_out[i, 1, 1] = a11
    d_v_out[i, 1, 2] = a12
    d_v_out[i, 2, 0] = a02
    d_v_out[i, 2, 1] = a12
    d_v_out[i, 2, 2] = a22

    d_tr = wp.max((a00 + a11 + a22) / wp.float64(3.0), wp.float64(1.0e-12))
    reg_inv = wp.float64(1.0e-6) * d_tr
    i00, i01, i02, i10, i11, i12, i20, i21, i22 = _wp_inv3x3_f64(
        a00 + reg_inv, a01, a02,
        a01, a11 + reg_inv, a12,
        a02, a12, a22 + reg_inv,
    )
    d_v_inv_out[i, 0, 0] = i00
    d_v_inv_out[i, 0, 1] = i01
    d_v_inv_out[i, 0, 2] = i02
    d_v_inv_out[i, 1, 0] = i10
    d_v_inv_out[i, 1, 1] = i11
    d_v_inv_out[i, 1, 2] = i12
    d_v_inv_out[i, 2, 0] = i20
    d_v_inv_out[i, 2, 1] = i21
    d_v_inv_out[i, 2, 2] = i22

    # Isotropic 3x3-block trace regularization (exact match to coarse A_c)
    blk_tr = wp.max((wp.abs(a00) + wp.abs(a11) + wp.abs(a22)) / wp.float64(3.0), wp.float64(1.0e-12))
    reg_d = wp.float64(1.0e-8) * blk_tr
    h_sym[r + 0, r + 0] = a00 + reg_d
    h_sym[r + 1, r + 1] = a11 + reg_d
    h_sym[r + 2, r + 2] = a22 + reg_d

    # O(3)-invariant nn_filter_weight (non-planar path; cliques use m_d, non-cliques use max(e0, m_d))
    md = m_d[i]
    if in_clique_u8[i] != wp.uint8(0):
        nn_weight_out[i] = md
    else:
        e0, _, _, _, _, _, _, _, _, _, _, _ = _wp_eigh3x3_sym_f64(a00, a11, a22, a01, a02, a12)
        nn_weight_out[i] = wp.max(e0, md)


def dc_build_sheared_abd_h12_warp(
    k33_clq: torch.Tensor,
    clique_nodes: torch.Tensor,
    prev_axes: torch.Tensor,
    m_d: torch.Tensor,
    live_pos: torch.Tensor | None = None,
    step_in_frame: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-launch Warp sheared 12x12 ABD frame + exact PSD Hessian builder (zero cuSOLVER)."""
    b = int(clique_nodes.shape[0])
    dev = k33_clq.device
    if b == 0:
        return (
            torch.empty((0, 12, 12), dtype=torch.float64, device=dev),
            torch.empty((0, 3, 3), dtype=torch.float64, device=dev),
            torch.empty((0, 3, 3), dtype=torch.float64, device=dev),
        )
    h12_out = torch.empty((b, 12, 12), dtype=torch.float64, device=dev)
    a_orth_out = torch.empty((b, 3, 3), dtype=torch.float64, device=dev)
    a_signed_out = torch.empty((b, 3, 3), dtype=torch.float64, device=dev)
    if live_pos is not None:
        lp32 = live_pos.detach().float().contiguous()
        has_lp = 1
    else:
        lp32 = torch.zeros((1, 3), dtype=torch.float32, device=dev)
        has_lp = 0
    sif = step_in_frame.reshape(1).contiguous() if step_in_frame is not None else torch.zeros((1,), dtype=torch.int64, device=dev)
    _launch_wp(
        dc_build_sheared_abd_h12_kernel,
        b,
        [
            k33_clq.contiguous(),
            clique_nodes.contiguous(),
            prev_axes.contiguous(),
            m_d.contiguous(),
            lp32,
            has_lp,
            sif,
            h12_out,
            a_orth_out,
            a_signed_out,
            prev_axes,
        ],
        dev,
    )
    return h12_out, a_orth_out, a_signed_out


# ==============================================================================================
# Part 2: Fused Float64 HOIBenchProblem Physics + DAT + Fixed-Lag Armijo Warp Kernels
# ==============================================================================================


@wp.func
def _wp_scatter_abd_grad_f64(
    grad: wp.array2d[wp.float64],
    bid: int,
    w0: wp.float64,
    w1: wp.float64,
    w2: wp.float64,
    w3: wp.float64,
    fx: wp.float64,
    fy: wp.float64,
    fz: wp.float64,
):
    base = 4 * bid
    wp.atomic_add(grad, base + 0, 0, w0 * fx)
    wp.atomic_add(grad, base + 0, 1, w0 * fy)
    wp.atomic_add(grad, base + 0, 2, w0 * fz)
    wp.atomic_add(grad, base + 1, 0, w1 * fx)
    wp.atomic_add(grad, base + 1, 1, w1 * fy)
    wp.atomic_add(grad, base + 1, 2, w1 * fz)
    wp.atomic_add(grad, base + 2, 0, w2 * fx)
    wp.atomic_add(grad, base + 2, 1, w2 * fy)
    wp.atomic_add(grad, base + 2, 2, w2 * fz)
    wp.atomic_add(grad, base + 3, 0, w3 * fx)
    wp.atomic_add(grad, base + 3, 1, w3 * fy)
    wp.atomic_add(grad, base + 3, 2, w3 * fz)


@wp.func
def _wp_scatter_abd_hess6_and_h12_f64(
    hess6: wp.array2d[wp.float64],
    abd_h12: wp.array3d[wp.float64],
    bid: int,
    w0: wp.float64,
    w1: wp.float64,
    w2: wp.float64,
    w3: wp.float64,
    h00: wp.float64,
    h11: wp.float64,
    h22: wp.float64,
    h01: wp.float64,
    h02: wp.float64,
    h12: wp.float64,
    k00: wp.float64,
    k11: wp.float64,
    k22: wp.float64,
    k01: wp.float64,
    k02: wp.float64,
    k12: wp.float64,
):
    base = 4 * bid
    # Diagonal 3x3 blocks into hess6 (matches _assemble_contact_hess6_f64 using h_pts)
    ws = wp.vec4d(w0, w1, w2, w3)
    for k in range(4):
        wk2 = ws[k] * ws[k]
        nk = base + k
        wp.atomic_add(hess6, nk, 0, wk2 * h00)
        wp.atomic_add(hess6, nk, 1, wk2 * h11)
        wp.atomic_add(hess6, nk, 2, wk2 * h22)
        wp.atomic_add(hess6, nk, 3, wk2 * h01)
        wp.atomic_add(hess6, nk, 4, wk2 * h02)
        wp.atomic_add(hess6, nk, 5, wk2 * h12)
        for l_idx in range(4):
            wkl = ws[k] * ws[l_idx]
            sk = 3 * k
            sl = 3 * l_idx
            wp.atomic_add(abd_h12, bid, sk + 0, sl + 0, wkl * k00)
            wp.atomic_add(abd_h12, bid, sk + 0, sl + 1, wkl * k01)
            wp.atomic_add(abd_h12, bid, sk + 0, sl + 2, wkl * k02)
            wp.atomic_add(abd_h12, bid, sk + 1, sl + 0, wkl * k01)
            wp.atomic_add(abd_h12, bid, sk + 1, sl + 1, wkl * k11)
            wp.atomic_add(abd_h12, bid, sk + 1, sl + 2, wkl * k12)
            wp.atomic_add(abd_h12, bid, sk + 2, sl + 0, wkl * k02)
            wp.atomic_add(abd_h12, bid, sk + 2, sl + 1, wkl * k12)
            wp.atomic_add(abd_h12, bid, sk + 2, sl + 2, wkl * k22)


@wp.kernel
def hoi_abd_base_kernel(
    x64: wp.array2d[wp.float64],
    i64: wp.array2d[wp.float64],
    c64: wp.array2d[wp.float64],
    lengths: wp.array[wp.float64],
    masses: wp.array[wp.float64],
    kappa_vol: wp.array[wp.float64],
    mass_mat: wp.array3d[wp.float64],
    inv_dt2: wp.float64,
    gravity: wp.float64,
    a_cur: wp.array3d[wp.float64],
    a_inv_cur: wp.array3d[wp.float64],
    a_prev: wp.array3d[wp.float64],
    energy_out: wp.array[wp.float64],
    grad_out: wp.array2d[wp.float64],
    hess6_out: wp.array2d[wp.float64],
):
    """Exact ABD affine matrices + inverse + ortho + inertia + gravity energy/grad/hess6."""
    b = wp.tid()
    base = 4 * b
    inv_l = wp.float64(1.0) / lengths[b]
    inv_l2 = inv_l * inv_l

    q0x = x64[base + 0, 0]
    q0y = x64[base + 0, 1]
    q0z = x64[base + 0, 2]
    a00 = (x64[base + 1, 0] - q0x) * inv_l
    a10 = (x64[base + 1, 1] - q0y) * inv_l
    a20 = (x64[base + 1, 2] - q0z) * inv_l
    a01 = (x64[base + 2, 0] - q0x) * inv_l
    a11 = (x64[base + 2, 1] - q0y) * inv_l
    a21 = (x64[base + 2, 2] - q0z) * inv_l
    a02 = (x64[base + 3, 0] - q0x) * inv_l
    a12 = (x64[base + 3, 1] - q0y) * inv_l
    a22 = (x64[base + 3, 2] - q0z) * inv_l

    a_cur[b, 0, 0] = a00
    a_cur[b, 0, 1] = a01
    a_cur[b, 0, 2] = a02
    a_cur[b, 1, 0] = a10
    a_cur[b, 1, 1] = a11
    a_cur[b, 1, 2] = a12
    a_cur[b, 2, 0] = a20
    a_cur[b, 2, 1] = a21
    a_cur[b, 2, 2] = a22

    ai00, ai01, ai02, ai10, ai11, ai12, ai20, ai21, ai22 = _wp_inv3x3_f64(
        a00, a01, a02, a10, a11, a12, a20, a21, a22
    )
    a_inv_cur[b, 0, 0] = ai00
    a_inv_cur[b, 0, 1] = ai01
    a_inv_cur[b, 0, 2] = ai02
    a_inv_cur[b, 1, 0] = ai10
    a_inv_cur[b, 1, 1] = ai11
    a_inv_cur[b, 1, 2] = ai12
    a_inv_cur[b, 2, 0] = ai20
    a_inv_cur[b, 2, 1] = ai21
    a_inv_cur[b, 2, 2] = ai22

    # Previous frame A_prev
    c0x = c64[base + 0, 0]
    c0y = c64[base + 0, 1]
    c0z = c64[base + 0, 2]
    a_prev[b, 0, 0] = (c64[base + 1, 0] - c0x) * inv_l
    a_prev[b, 1, 0] = (c64[base + 1, 1] - c0y) * inv_l
    a_prev[b, 2, 0] = (c64[base + 1, 2] - c0z) * inv_l
    a_prev[b, 0, 1] = (c64[base + 2, 0] - c0x) * inv_l
    a_prev[b, 1, 1] = (c64[base + 2, 1] - c0y) * inv_l
    a_prev[b, 2, 1] = (c64[base + 2, 2] - c0z) * inv_l
    a_prev[b, 0, 2] = (c64[base + 3, 0] - c0x) * inv_l
    a_prev[b, 1, 2] = (c64[base + 3, 1] - c0y) * inv_l
    a_prev[b, 2, 2] = (c64[base + 3, 2] - c0z) * inv_l

    # 1. Orthogonality: S = A^T A - I
    s00 = a00 * a00 + a10 * a10 + a20 * a20 - wp.float64(1.0)
    s11 = a01 * a01 + a11 * a11 + a21 * a21 - wp.float64(1.0)
    s22 = a02 * a02 + a12 * a12 + a22 * a22 - wp.float64(1.0)
    s01 = a00 * a01 + a10 * a11 + a20 * a21
    s02 = a00 * a02 + a10 * a12 + a20 * a22
    s12 = a01 * a02 + a11 * a12 + a21 * a22

    kv = kappa_vol[b]
    e_ortho = wp.float64(0.5) * kv * (
        s00 * s00 + s11 * s11 + s22 * s22 + wp.float64(2.0) * (s01 * s01 + s02 * s02 + s12 * s12)
    )

    two_kv_inv_l = wp.float64(2.0) * kv * inv_l
    # P = 2 kv A S -> g_k = P[:, k-1] / L
    g1x = two_kv_inv_l * (a00 * s00 + a01 * s01 + a02 * s02)
    g1y = two_kv_inv_l * (a10 * s00 + a11 * s01 + a12 * s02)
    g1z = two_kv_inv_l * (a20 * s00 + a21 * s01 + a22 * s02)
    g2x = two_kv_inv_l * (a00 * s01 + a01 * s11 + a02 * s12)
    g2y = two_kv_inv_l * (a10 * s01 + a11 * s11 + a12 * s12)
    g2z = two_kv_inv_l * (a20 * s01 + a21 * s11 + a22 * s12)
    g3x = two_kv_inv_l * (a00 * s02 + a01 * s12 + a02 * s22)
    g3y = two_kv_inv_l * (a10 * s02 + a11 * s12 + a12 * s22)
    g3z = two_kv_inv_l * (a20 * s02 + a21 * s12 + a22 * s22)
    g0x = -(g1x + g2x + g3x)
    g0y = -(g1y + g2y + g3y)
    g0z = -(g1z + g2z + g3z)

    # Ortho Hessian6 blocks
    aat00 = a00 * a00 + a01 * a01 + a02 * a02
    aat11 = a10 * a10 + a11 * a11 + a12 * a12
    aat22 = a20 * a20 + a21 * a21 + a22 * a22
    aat01 = a00 * a10 + a01 * a11 + a02 * a12
    aat02 = a00 * a20 + a01 * a21 + a02 * a22
    aat12 = a10 * a20 + a11 * a21 + a12 * a22

    sc = wp.float64(2.0) * kv * inv_l2
    s_sum = s00 + s11 + s22 + wp.float64(2.0) * (s01 + s02 + s12)
    ao0 = a00 + a01 + a02
    ao1 = a10 + a11 + a12
    ao2 = a20 + a21 + a22

    # Node 0 ortho + inertia diag
    h0_00 = sc * (s_sum + ao0 * ao0 + wp.float64(3.0) * aat00) + inv_dt2 * mass_mat[b, 0, 0]
    h0_11 = sc * (s_sum + ao1 * ao1 + wp.float64(3.0) * aat11) + inv_dt2 * mass_mat[b, 0, 0]
    h0_22 = sc * (s_sum + ao2 * ao2 + wp.float64(3.0) * aat22) + inv_dt2 * mass_mat[b, 0, 0]
    h0_01 = sc * (ao0 * ao1 + wp.float64(3.0) * aat01)
    h0_02 = sc * (ao0 * ao2 + wp.float64(3.0) * aat02)
    h0_12 = sc * (ao1 * ao2 + wp.float64(3.0) * aat12)
    wp.atomic_add(hess6_out, base + 0, 0, h0_00)
    wp.atomic_add(hess6_out, base + 0, 1, h0_11)
    wp.atomic_add(hess6_out, base + 0, 2, h0_22)
    wp.atomic_add(hess6_out, base + 0, 3, h0_01)
    wp.atomic_add(hess6_out, base + 0, 4, h0_02)
    wp.atomic_add(hess6_out, base + 0, 5, h0_12)

    # Nodes 1, 2, 3 ortho + inertia diag
    d_m1 = inv_dt2 * mass_mat[b, 1, 1]
    wp.atomic_add(hess6_out, base + 1, 0, sc * (s00 + a00 * a00 + aat00) + d_m1)
    wp.atomic_add(hess6_out, base + 1, 1, sc * (s00 + a10 * a10 + aat11) + d_m1)
    wp.atomic_add(hess6_out, base + 1, 2, sc * (s00 + a20 * a20 + aat22) + d_m1)
    wp.atomic_add(hess6_out, base + 1, 3, sc * (a00 * a10 + aat01))
    wp.atomic_add(hess6_out, base + 1, 4, sc * (a00 * a20 + aat02))
    wp.atomic_add(hess6_out, base + 1, 5, sc * (a10 * a20 + aat12))

    d_m2 = inv_dt2 * mass_mat[b, 2, 2]
    wp.atomic_add(hess6_out, base + 2, 0, sc * (s11 + a01 * a01 + aat00) + d_m2)
    wp.atomic_add(hess6_out, base + 2, 1, sc * (s11 + a11 * a11 + aat11) + d_m2)
    wp.atomic_add(hess6_out, base + 2, 2, sc * (s11 + a21 * a21 + aat22) + d_m2)
    wp.atomic_add(hess6_out, base + 2, 3, sc * (a01 * a11 + aat01))
    wp.atomic_add(hess6_out, base + 2, 4, sc * (a01 * a21 + aat02))
    wp.atomic_add(hess6_out, base + 2, 5, sc * (a11 * a21 + aat12))

    d_m3 = inv_dt2 * mass_mat[b, 3, 3]
    wp.atomic_add(hess6_out, base + 3, 0, sc * (s22 + a02 * a02 + aat00) + d_m3)
    wp.atomic_add(hess6_out, base + 3, 1, sc * (s22 + a12 * a12 + aat11) + d_m3)
    wp.atomic_add(hess6_out, base + 3, 2, sc * (s22 + a22 * a22 + aat22) + d_m3)
    wp.atomic_add(hess6_out, base + 3, 3, sc * (a02 * a12 + aat01))
    wp.atomic_add(hess6_out, base + 3, 4, sc * (a02 * a22 + aat02))
    wp.atomic_add(hess6_out, base + 3, 5, sc * (a12 * a22 + aat12))

    # 2. Inertia + Gravity
    e_inert = wp.float64(0.0)
    for k in range(4):
        mdx = wp.float64(0.0)
        mdy = wp.float64(0.0)
        mdz = wp.float64(0.0)
        for j in range(4):
            m_kj = mass_mat[b, k, j]
            mdx = mdx + m_kj * (x64[base + j, 0] - i64[base + j, 0])
            mdy = mdy + m_kj * (x64[base + j, 1] - i64[base + j, 1])
            mdz = mdz + m_kj * (x64[base + j, 2] - i64[base + j, 2])
        dkx = x64[base + k, 0] - i64[base + k, 0]
        dky = x64[base + k, 1] - i64[base + k, 1]
        dkz = x64[base + k, 2] - i64[base + k, 2]
        e_inert = e_inert + wp.float64(0.5) * inv_dt2 * (dkx * mdx + dky * mdy + dkz * mdz)
        wp.atomic_add(grad_out, base + k, 0, inv_dt2 * mdx)
        wp.atomic_add(grad_out, base + k, 1, inv_dt2 * mdy)
        wp.atomic_add(grad_out, base + k, 2, inv_dt2 * mdz)

    mg = masses[b] * gravity
    e_grav = mg * q0y
    wp.atomic_add(grad_out, base + 0, 0, g0x)
    wp.atomic_add(grad_out, base + 0, 1, g0y + mg)
    wp.atomic_add(grad_out, base + 0, 2, g0z)
    wp.atomic_add(grad_out, base + 1, 0, g1x)
    wp.atomic_add(grad_out, base + 1, 1, g1y)
    wp.atomic_add(grad_out, base + 1, 2, g1z)
    wp.atomic_add(grad_out, base + 2, 0, g2x)
    wp.atomic_add(grad_out, base + 2, 1, g2y)
    wp.atomic_add(grad_out, base + 2, 2, g2z)
    wp.atomic_add(grad_out, base + 3, 0, g3x)
    wp.atomic_add(grad_out, base + 3, 1, g3y)
    wp.atomic_add(grad_out, base + 3, 2, g3z)

    wp.atomic_add(energy_out, 0, e_ortho + e_inert + e_grav)


@wp.kernel
def hoi_wrist_servos_kernel(
    x64: wp.array2d[wp.float64],
    c64: wp.array2d[wp.float64],
    a_cur: wp.array3d[wp.float64],
    a_prev: wp.array3d[wp.float64],
    lengths: wp.array[wp.float64],
    targets: wp.array[wp.float64],
    dt: wp.float64,
    ws_bid: wp.array[wp.int32],
    ws_slice: wp.array[wp.int32],
    ws_kp_pos: wp.array[wp.float64],
    ws_kd_pos: wp.array[wp.float64],
    ws_f_max: wp.array[wp.float64],
    ws_kp_rot: wp.array[wp.float64],
    ws_kd_rot: wp.array[wp.float64],
    ws_tau_max: wp.array[wp.float64],
    ws_has_tilt: wp.array[wp.int32],
    ws_cos_lim: wp.array[wp.float64],
    ws_margin_cos: wp.array[wp.float64],
    ws_k_tilt: wp.array[wp.float64],
    ws_u_loc: wp.array2d[wp.float64],
    ws_u_wref: wp.array2d[wp.float64],
    energy_out: wp.array[wp.float64],
    grad_out: wp.array2d[wp.float64],
    hess6_out: wp.array2d[wp.float64],
    abd_h12_out: wp.array3d[wp.float64],
):
    """Exact analytic energy, grad, hess6 diag, and 12x12 ABD Hessian for CompliantWristServos."""
    idx = wp.tid()
    bid = int(ws_bid[idx])
    sl = int(ws_slice[idx])
    base = 4 * bid
    inv_l = wp.float64(1.0) / lengths[bid]
    inv_l2 = inv_l * inv_l

    # Position Huber + damping
    ex = x64[base, 0] - targets[sl + 0]
    ey = x64[base, 1] - targets[sl + 1]
    ez = x64[base, 2] - targets[sl + 2]
    dx_p = x64[base, 0] - c64[base, 0]
    dy_p = x64[base, 1] - c64[base, 1]
    dz_p = x64[base, 2] - c64[base, 2]

    kp_p = ws_kp_pos[idx]
    kd_p = ws_kd_pos[idx]
    f_max = ws_f_max[idx]

    e_pos = wp.float64(0.0)
    gx_p = (kd_p / dt) * dx_p
    gy_p = (kd_p / dt) * dy_p
    gz_p = (kd_p / dt) * dz_p
    hp00 = kd_p / dt
    hp11 = kd_p / dt
    hp22 = kd_p / dt
    hp01 = wp.float64(0.0)
    hp02 = wp.float64(0.0)
    hp12 = wp.float64(0.0)

    if kp_p > wp.float64(0.0) and f_max > wp.float64(0.0):
        delta_p = f_max / kp_p
        inv_d2 = wp.float64(1.0) / (delta_p * delta_p)
        s_p = wp.sqrt(wp.float64(1.0) + (ex * ex + ey * ey + ez * ez) * inv_d2)
        e_pos = f_max * delta_p * (s_p - wp.float64(1.0))
        kp_s = kp_p / s_p
        gx_p = gx_p + kp_s * ex
        gy_p = gy_p + kp_s * ey
        gz_p = gz_p + kp_s * ez
        c_soft = kp_s * inv_d2 / (s_p * s_p)
        hp00 = hp00 + kp_s - c_soft * ex * ex
        hp11 = hp11 + kp_s - c_soft * ey * ey
        hp22 = hp22 + kp_s - c_soft * ez * ez
        hp01 = hp01 - c_soft * ex * ey
        hp02 = hp02 - c_soft * ex * ez
        hp12 = hp12 - c_soft * ey * ez

    e_pos_d = wp.float64(0.5) * (kd_p / dt) * (dx_p * dx_p + dy_p * dy_p + dz_p * dz_p)
    wp.atomic_add(grad_out, base, 0, gx_p)
    wp.atomic_add(grad_out, base, 1, gy_p)
    wp.atomic_add(grad_out, base, 2, gz_p)
    wp.atomic_add(hess6_out, base, 0, hp00)
    wp.atomic_add(hess6_out, base, 1, hp11)
    wp.atomic_add(hess6_out, base, 2, hp22)
    wp.atomic_add(hess6_out, base, 3, hp01)
    wp.atomic_add(hess6_out, base, 4, hp02)
    wp.atomic_add(hess6_out, base, 5, hp12)
    wp.atomic_add(abd_h12_out, bid, 0, 0, hp00)
    wp.atomic_add(abd_h12_out, bid, 1, 1, hp11)
    wp.atomic_add(abd_h12_out, bid, 2, 2, hp22)
    wp.atomic_add(abd_h12_out, bid, 0, 1, hp01)
    wp.atomic_add(abd_h12_out, bid, 1, 0, hp01)
    wp.atomic_add(abd_h12_out, bid, 0, 2, hp02)
    wp.atomic_add(abd_h12_out, bid, 2, 0, hp02)
    wp.atomic_add(abd_h12_out, bid, 1, 2, hp12)
    wp.atomic_add(abd_h12_out, bid, 2, 1, hp12)

    # Rotation Huber + damping
    kp_r = ws_kp_rot[idx]
    kd_r = ws_kd_rot[idx]
    tau_max = ws_tau_max[idx]

    rho2 = wp.float64(0.0)
    dr2 = wp.float64(0.0)
    for r in range(3):
        for c in range(3):
            er = a_cur[bid, r, c] - targets[sl + 3 + r * 3 + c]
            da = a_cur[bid, r, c] - a_prev[bid, r, c]
            rho2 = rho2 + er * er
            dr2 = dr2 + da * da

    e_rot = wp.float64(0.0)
    k_rp = wp.float64(0.0)
    s_r = wp.float64(1.0)
    delta_r = wp.float64(1.0)
    if kp_r > wp.float64(0.0) and tau_max > wp.float64(0.0):
        sqrt2 = wp.sqrt(wp.float64(2.0))
        delta_r = sqrt2 * tau_max / kp_r
        s_r = wp.sqrt(wp.float64(1.0) + rho2 / (delta_r * delta_r))
        e_rot = tau_max * (delta_r / sqrt2) * (s_r - wp.float64(1.0))
        k_rp = (wp.float64(0.5) * kp_r / s_r) * inv_l2

    e_rot_d = wp.float64(0.25) * (kd_r / dt) * dr2
    k_rd = (wp.float64(0.5) * kd_r / dt) * inv_l2
    k_rtot = k_rp + k_rd

    # Rotational gradient via dE/dA
    g_r_scale_p = wp.where(
        kp_r > wp.float64(0.0) and tau_max > wp.float64(0.0),
        wp.float64(0.5) * kp_r / s_r,
        wp.float64(0.0),
    )
    g_r_scale_d = wp.float64(0.5) * kd_r / dt
    for c in range(3):
        for r in range(3):
            er = a_cur[bid, r, c] - targets[sl + 3 + r * 3 + c]
            da = a_cur[bid, r, c] - a_prev[bid, r, c]
            g_rc = (g_r_scale_p * er + g_r_scale_d * da) * inv_l
            wp.atomic_add(grad_out, base + c + 1, r, g_rc)
            wp.atomic_add(grad_out, base + 0, r, -g_rc)

    # Rotational 12x12 + hess6 diag
    for a in range(3):
        wp.atomic_add(abd_h12_out, bid, a, a, wp.float64(3.0) * k_rtot)
        wp.atomic_add(hess6_out, base, a, wp.float64(3.0) * k_rtot)
    for k in range(1, 4):
        for a in range(3):
            wp.atomic_add(abd_h12_out, bid, 3 * k + a, 3 * k + a, k_rtot)
            wp.atomic_add(abd_h12_out, bid, a, 3 * k + a, -k_rtot)
            wp.atomic_add(abd_h12_out, bid, 3 * k + a, a, -k_rtot)
            wp.atomic_add(hess6_out, base + k, a, k_rtot)

    # Exact rank-1 Huber tangent softening in abd_h12 + hess6 diag
    if kp_r > wp.float64(0.0) and tau_max > wp.float64(0.0):
        coeff_soft = (wp.float64(0.5) * kp_r / (delta_r * delta_r * s_r * s_r * s_r)) * inv_l2
        e00 = a_cur[bid, 0, 0] - targets[sl + 3]
        e10 = a_cur[bid, 1, 0] - targets[sl + 6]
        e20 = a_cur[bid, 2, 0] - targets[sl + 9]
        e01 = a_cur[bid, 0, 1] - targets[sl + 4]
        e11 = a_cur[bid, 1, 1] - targets[sl + 7]
        e21 = a_cur[bid, 2, 1] - targets[sl + 10]
        e02 = a_cur[bid, 0, 2] - targets[sl + 5]
        e12 = a_cur[bid, 1, 2] - targets[sl + 8]
        e22 = a_cur[bid, 2, 2] - targets[sl + 11]
        v0x = -(e00 + e01 + e02)
        v0y = -(e10 + e11 + e12)
        v0z = -(e20 + e21 + e22)
        # Store into 4 vec3ds
        v_arr0 = wp.vec3d(v0x, v0y, v0z)
        v_arr1 = wp.vec3d(e00, e10, e20)
        v_arr2 = wp.vec3d(e01, e11, e21)
        v_arr3 = wp.vec3d(e02, e12, e22)
        for s1 in range(4):
            vs1 = wp.where(
                s1 == 0,
                v_arr0,
                wp.where(s1 == 1, v_arr1, wp.where(s1 == 2, v_arr2, v_arr3)),
            )
            # Diagonal 3x3 into hess6
            wp.atomic_add(hess6_out, base + s1, 0, -coeff_soft * vs1[0] * vs1[0])
            wp.atomic_add(hess6_out, base + s1, 1, -coeff_soft * vs1[1] * vs1[1])
            wp.atomic_add(hess6_out, base + s1, 2, -coeff_soft * vs1[2] * vs1[2])
            wp.atomic_add(hess6_out, base + s1, 3, -coeff_soft * vs1[0] * vs1[1])
            wp.atomic_add(hess6_out, base + s1, 4, -coeff_soft * vs1[0] * vs1[2])
            wp.atomic_add(hess6_out, base + s1, 5, -coeff_soft * vs1[1] * vs1[2])
            for s2 in range(4):
                vs2 = wp.where(
                    s2 == 0,
                    v_arr0,
                    wp.where(s2 == 1, v_arr1, wp.where(s2 == 2, v_arr2, v_arr3)),
                )
                for a in range(3):
                    for c in range(3):
                        wp.atomic_add(abd_h12_out, bid, 3 * s1 + a, 3 * s2 + c, -coeff_soft * vs1[a] * vs2[c])

    # Tilt limit barrier
    e_lim = wp.float64(0.0)
    if ws_has_tilt[idx] != 0 and ws_k_tilt[idx] > wp.float64(0.0):
        ulx = ws_u_loc[idx, 0]
        uly = ws_u_loc[idx, 1]
        ulz = ws_u_loc[idx, 2]
        uwx = ws_u_wref[idx, 0]
        uwy = ws_u_wref[idx, 1]
        uwz = ws_u_wref[idx, 2]
        aux = a_cur[bid, 0, 0] * ulx + a_cur[bid, 0, 1] * uly + a_cur[bid, 0, 2] * ulz
        auy = a_cur[bid, 1, 0] * ulx + a_cur[bid, 1, 1] * uly + a_cur[bid, 1, 2] * ulz
        auz = a_cur[bid, 2, 0] * ulx + a_cur[bid, 2, 1] * uly + a_cur[bid, 2, 2] * ulz
        au_norm = wp.max(wp.sqrt(aux * aux + auy * auy + auz * auz), wp.float64(1.0e-12))
        ucx = aux / au_norm
        ucy = auy / au_norm
        ucz = auz / au_norm
        cos_th = ucx * uwx + ucy * uwy + ucz * uwz
        e_l, load_l, k_lim = _wp_ipc_val_load_k_f64(
            cos_th - ws_cos_lim[idx], ws_margin_cos[idx], ws_k_tilt[idx], wp.float64(1.0e-2)
        )
        e_lim = e_l
        if load_l > wp.float64(0.0) or k_lim > wp.float64(0.0):
            gux = (uwx - cos_th * ucx) / au_norm
            guy = (uwy - cos_th * ucy) / au_norm
            guz = (uwz - cos_th * ucz) / au_norm
            wt1 = ulx * inv_l
            wt2 = uly * inv_l
            wt3 = ulz * inv_l
            wt0 = -(wt1 + wt2 + wt3)
            _wp_scatter_abd_grad_f64(
                grad_out, bid, wt0, wt1, wt2, wt3, -load_l * gux, -load_l * guy, -load_l * guz
            )
            gg00 = k_lim * gux * gux
            gg11 = k_lim * guy * guy
            gg22 = k_lim * guz * guz
            gg01 = k_lim * gux * guy
            gg02 = k_lim * gux * guz
            gg12 = k_lim * guy * guz
            _wp_scatter_abd_hess6_and_h12_f64(
                hess6_out,
                abd_h12_out,
                bid,
                wt0,
                wt1,
                wt2,
                wt3,
                gg00,
                gg11,
                gg22,
                gg01,
                gg02,
                gg12,
                gg00,
                gg11,
                gg22,
                gg01,
                gg02,
                gg12,
            )

    wp.atomic_add(energy_out, 0, e_pos + e_pos_d + e_rot + e_rot_d + e_lim)


@wp.kernel
def hoi_ball_joints_kernel(
    x64: wp.array2d[wp.float64],
    n_abd: int,
    j_body_a: wp.array[wp.int32],
    j_w_a: wp.array2d[wp.float64],
    j_mode_b: wp.array[wp.int32],
    j_body_b: wp.array[wp.int32],
    j_w_b: wp.array2d[wp.float64],
    j_vert_b: wp.array[wp.int32],
    j_world_b: wp.array2d[wp.float64],
    j_stiff: wp.array[wp.float64],
    energy_out: wp.array[wp.float64],
    grad_out: wp.array2d[wp.float64],
    hess6_out: wp.array2d[wp.float64],
):
    j = wp.tid()
    ba = int(j_body_a[j])
    base_a = 4 * ba
    wa0 = j_w_a[j, 0]
    wa1 = j_w_a[j, 1]
    wa2 = j_w_a[j, 2]
    wa3 = j_w_a[j, 3]
    xax = wa0 * x64[base_a, 0] + wa1 * x64[base_a + 1, 0] + wa2 * x64[base_a + 2, 0] + wa3 * x64[base_a + 3, 0]
    xay = wa0 * x64[base_a, 1] + wa1 * x64[base_a + 1, 1] + wa2 * x64[base_a + 2, 1] + wa3 * x64[base_a + 3, 1]
    xaz = wa0 * x64[base_a, 2] + wa1 * x64[base_a + 1, 2] + wa2 * x64[base_a + 2, 2] + wa3 * x64[base_a + 3, 2]

    mode = int(j_mode_b[j])
    xbx = wp.float64(0.0)
    xby = wp.float64(0.0)
    xbz = wp.float64(0.0)
    if mode == 2:
        vb = n_abd + int(j_vert_b[j])
        xbx = x64[vb, 0]
        xby = x64[vb, 1]
        xbz = x64[vb, 2]
    elif mode == 1:
        bb = int(j_body_b[j])
        base_b = 4 * bb
        xbx = (
            j_w_b[j, 0] * x64[base_b, 0]
            + j_w_b[j, 1] * x64[base_b + 1, 0]
            + j_w_b[j, 2] * x64[base_b + 2, 0]
            + j_w_b[j, 3] * x64[base_b + 3, 0]
        )
        xby = (
            j_w_b[j, 0] * x64[base_b, 1]
            + j_w_b[j, 1] * x64[base_b + 1, 1]
            + j_w_b[j, 2] * x64[base_b + 2, 1]
            + j_w_b[j, 3] * x64[base_b + 3, 1]
        )
        xbz = (
            j_w_b[j, 0] * x64[base_b, 2]
            + j_w_b[j, 1] * x64[base_b + 1, 2]
            + j_w_b[j, 2] * x64[base_b + 2, 2]
            + j_w_b[j, 3] * x64[base_b + 3, 2]
        )
    else:
        xbx = j_world_b[j, 0]
        xby = j_world_b[j, 1]
        xbz = j_world_b[j, 2]

    kj = j_stiff[j]
    dx = xax - xbx
    dy = xay - xby
    dz = xaz - xbz
    wp.atomic_add(energy_out, 0, wp.float64(0.5) * kj * (dx * dx + dy * dy + dz * dz))
    fx = kj * dx
    fy = kj * dy
    fz = kj * dz
    _wp_scatter_abd_grad_f64(grad_out, ba, wa0, wa1, wa2, wa3, fx, fy, fz)

    # Diagonal hess6 on body_a
    wp.atomic_add(hess6_out, base_a + 0, 0, kj * wa0 * wa0)
    wp.atomic_add(hess6_out, base_a + 0, 1, kj * wa0 * wa0)
    wp.atomic_add(hess6_out, base_a + 0, 2, kj * wa0 * wa0)
    wp.atomic_add(hess6_out, base_a + 1, 0, kj * wa1 * wa1)
    wp.atomic_add(hess6_out, base_a + 1, 1, kj * wa1 * wa1)
    wp.atomic_add(hess6_out, base_a + 1, 2, kj * wa1 * wa1)
    wp.atomic_add(hess6_out, base_a + 2, 0, kj * wa2 * wa2)
    wp.atomic_add(hess6_out, base_a + 2, 1, kj * wa2 * wa2)
    wp.atomic_add(hess6_out, base_a + 2, 2, kj * wa2 * wa2)
    wp.atomic_add(hess6_out, base_a + 3, 0, kj * wa3 * wa3)
    wp.atomic_add(hess6_out, base_a + 3, 1, kj * wa3 * wa3)
    wp.atomic_add(hess6_out, base_a + 3, 2, kj * wa3 * wa3)

    if mode == 2:
        vb = n_abd + int(j_vert_b[j])
        wp.atomic_add(grad_out, vb, 0, -fx)
        wp.atomic_add(grad_out, vb, 1, -fy)
        wp.atomic_add(grad_out, vb, 2, -fz)
        wp.atomic_add(hess6_out, vb, 0, kj)
        wp.atomic_add(hess6_out, vb, 1, kj)
        wp.atomic_add(hess6_out, vb, 2, kj)
    elif mode == 1:
        bb = int(j_body_b[j])
        wb0 = j_w_b[j, 0]
        wb1 = j_w_b[j, 1]
        wb2 = j_w_b[j, 2]
        wb3 = j_w_b[j, 3]
        _wp_scatter_abd_grad_f64(grad_out, bb, wb0, wb1, wb2, wb3, -fx, -fy, -fz)
        base_b = 4 * bb
        wp.atomic_add(hess6_out, base_b + 0, 0, kj * wb0 * wb0)
        wp.atomic_add(hess6_out, base_b + 0, 1, kj * wb0 * wb0)
        wp.atomic_add(hess6_out, base_b + 0, 2, kj * wb0 * wb0)
        wp.atomic_add(hess6_out, base_b + 1, 0, kj * wb1 * wb1)
        wp.atomic_add(hess6_out, base_b + 1, 1, kj * wb1 * wb1)
        wp.atomic_add(hess6_out, base_b + 1, 2, kj * wb1 * wb1)
        wp.atomic_add(hess6_out, base_b + 2, 0, kj * wb2 * wb2)
        wp.atomic_add(hess6_out, base_b + 2, 1, kj * wb2 * wb2)
        wp.atomic_add(hess6_out, base_b + 2, 2, kj * wb2 * wb2)
        wp.atomic_add(hess6_out, base_b + 3, 0, kj * wb3 * wb3)
        wp.atomic_add(hess6_out, base_b + 3, 1, kj * wb3 * wb3)
        wp.atomic_add(hess6_out, base_b + 3, 2, kj * wb3 * wb3)


@wp.kernel
def hoi_tet_inertia_f64_kernel(
    x64: wp.array2d[wp.float64],
    i64: wp.array2d[wp.float64],
    n_abd: int,
    tet_mass: wp.array[wp.float64],
    inv_dt2: wp.float64,
    gravity: wp.float64,
    energy_out: wp.array[wp.float64],
    grad_out: wp.array2d[wp.float64],
    hess6_out: wp.array2d[wp.float64],
):
    v = wp.tid()
    gv = n_abd + v
    m = tet_mass[v]
    w_in = m * inv_dt2
    dx = x64[gv, 0] - i64[gv, 0]
    dy = x64[gv, 1] - i64[gv, 1]
    dz = x64[gv, 2] - i64[gv, 2]
    e = wp.float64(0.5) * w_in * (dx * dx + dy * dy + dz * dz) + m * gravity * x64[gv, 1]
    wp.atomic_add(energy_out, 0, e)
    wp.atomic_add(grad_out, gv, 0, w_in * dx)
    wp.atomic_add(grad_out, gv, 1, w_in * dy + m * gravity)
    wp.atomic_add(grad_out, gv, 2, w_in * dz)
    wp.atomic_add(hess6_out, gv, 0, w_in)
    wp.atomic_add(hess6_out, gv, 1, w_in)
    wp.atomic_add(hess6_out, gv, 2, w_in)


@wp.kernel
def hoi_tet_snh_f64_kernel(
    x64: wp.array2d[wp.float64],
    n_abd: int,
    tets: wp.array2d[wp.int32],
    dm_inv: wp.array3d[wp.float64],
    vol: wp.array[wp.float64],
    mu_arr: wp.array[wp.float64],
    lam_arr: wp.array[wp.float64],
    energy_out: wp.array[wp.float64],
    grad_out: wp.array2d[wp.float64],
    hess6_out: wp.array2d[wp.float64],
):
    """Exact float64 Stable Neo-Hookean tet energy, grad, and guaranteed-SPD 3x3 block Hessian6."""
    t = wp.tid()
    vi = n_abd + int(tets[t, 0])
    vj = n_abd + int(tets[t, 1])
    vk = n_abd + int(tets[t, 2])
    vl = n_abd + int(tets[t, 3])

    ds00 = x64[vj, 0] - x64[vi, 0]
    ds10 = x64[vj, 1] - x64[vi, 1]
    ds20 = x64[vj, 2] - x64[vi, 2]
    ds01 = x64[vk, 0] - x64[vi, 0]
    ds11 = x64[vk, 1] - x64[vi, 1]
    ds21 = x64[vk, 2] - x64[vi, 2]
    ds02 = x64[vl, 0] - x64[vi, 0]
    ds12 = x64[vl, 1] - x64[vi, 1]
    ds22 = x64[vl, 2] - x64[vi, 2]

    d00 = dm_inv[t, 0, 0]
    d01 = dm_inv[t, 0, 1]
    d02 = dm_inv[t, 0, 2]
    d10 = dm_inv[t, 1, 0]
    d11 = dm_inv[t, 1, 1]
    d12 = dm_inv[t, 1, 2]
    d20 = dm_inv[t, 2, 0]
    d21 = dm_inv[t, 2, 1]
    d22 = dm_inv[t, 2, 2]

    # F = Ds @ Dm_inv
    f00 = ds00 * d00 + ds01 * d10 + ds02 * d20
    f10 = ds10 * d00 + ds11 * d10 + ds12 * d20
    f20 = ds20 * d00 + ds21 * d10 + ds22 * d20
    f01 = ds00 * d01 + ds01 * d11 + ds02 * d21
    f11 = ds10 * d01 + ds11 * d11 + ds12 * d21
    f21 = ds20 * d01 + ds21 * d11 + ds22 * d21
    f02 = ds00 * d02 + ds01 * d12 + ds02 * d22
    f12 = ds10 * d02 + ds11 * d12 + ds12 * d22
    f22 = ds20 * d02 + ds21 * d12 + ds22 * d22

    # Cofactors c0 = f1 x f2, c1 = f2 x f0, c2 = f0 x f1
    c00 = f11 * f22 - f21 * f12
    c10 = f21 * f02 - f01 * f22
    c20 = f01 * f12 - f11 * f02
    c01 = f12 * f20 - f22 * f10
    c11 = f22 * f00 - f02 * f20
    c21 = f02 * f10 - f12 * f00
    c02 = f10 * f21 - f20 * f11
    c12 = f20 * f01 - f00 * f21
    c22 = f00 * f11 - f10 * f01

    det_f = f00 * c00 + f10 * c10 + f20 * c20
    mu = mu_arr[t]
    lam = lam_arr[t]
    vt = vol[t]
    alpha = wp.float64(1.0) + mu / lam
    stretch = det_f - alpha
    inv_c = (
        f00 * f00 + f10 * f10 + f20 * f20
        + f01 * f01 + f11 * f11 + f21 * f21
        + f02 * f02 + f12 * f12 + f22 * f22
    )
    e_t = vt * (
        wp.float64(0.5) * mu * (inv_c - wp.float64(3.0))
        + wp.float64(0.5) * lam * stretch * stretch
        - wp.float64(0.5) * mu * mu / lam
    )
    wp.atomic_add(energy_out, 0, e_t)

    pr = lam * stretch
    p00 = vt * (mu * f00 + pr * c00)
    p10 = vt * (mu * f10 + pr * c10)
    p20 = vt * (mu * f20 + pr * c20)
    p01 = vt * (mu * f01 + pr * c01)
    p11 = vt * (mu * f11 + pr * c11)
    p21 = vt * (mu * f21 + pr * c21)
    p02 = vt * (mu * f02 + pr * c02)
    p12 = vt * (mu * f12 + pr * c12)
    p22 = vt * (mu * f22 + pr * c22)

    # H = (vol * P) @ Dm_inv^T
    gj0 = p00 * d00 + p01 * d01 + p02 * d02
    gj1 = p10 * d00 + p11 * d01 + p12 * d02
    gj2 = p20 * d00 + p21 * d01 + p22 * d02
    gk0 = p00 * d10 + p01 * d11 + p02 * d12
    gk1 = p10 * d10 + p11 * d11 + p12 * d12
    gk2 = p20 * d10 + p21 * d11 + p22 * d12
    gl0 = p00 * d20 + p01 * d21 + p02 * d22
    gl1 = p10 * d20 + p11 * d21 + p12 * d22
    gl2 = p20 * d20 + p21 * d21 + p22 * d22
    gi0 = -(gj0 + gk0 + gl0)
    gi1 = -(gj1 + gk1 + gl1)
    gi2 = -(gj2 + gk2 + gl2)

    wp.atomic_add(grad_out, vi, 0, gi0)
    wp.atomic_add(grad_out, vi, 1, gi1)
    wp.atomic_add(grad_out, vi, 2, gi2)
    wp.atomic_add(grad_out, vj, 0, gj0)
    wp.atomic_add(grad_out, vj, 1, gj1)
    wp.atomic_add(grad_out, vj, 2, gj2)
    wp.atomic_add(grad_out, vk, 0, gk0)
    wp.atomic_add(grad_out, vk, 1, gk1)
    wp.atomic_add(grad_out, vk, 2, gk2)
    wp.atomic_add(grad_out, vl, 0, gl0)
    wp.atomic_add(grad_out, vl, 1, gl1)
    wp.atomic_add(grad_out, vl, 2, gl2)

    # Exact 3x3 block-diagonal Hessian (guaranteed SPD)
    w0x = -(d00 + d10 + d20)
    w0y = -(d01 + d11 + d21)
    w0z = -(d02 + d12 + d22)
    vmu = vt * mu
    vlam = vt * lam

    for slot in range(4):
        v_id = wp.where(slot == 0, vi, wp.where(slot == 1, vj, wp.where(slot == 2, vk, vl)))
        wx = wp.where(slot == 0, w0x, wp.where(slot == 1, d00, wp.where(slot == 2, d10, d20)))
        wy = wp.where(slot == 0, w0y, wp.where(slot == 1, d01, wp.where(slot == 2, d11, d21)))
        wz = wp.where(slot == 0, w0z, wp.where(slot == 1, d02, wp.where(slot == 2, d12, d22)))
        nax = c00 * wx + c01 * wy + c02 * wz
        nay = c10 * wx + c11 * wy + c12 * wz
        naz = c20 * wx + c21 * wy + c22 * wz
        d_add = vmu * (wx * wx + wy * wy + wz * wz)
        wp.atomic_add(hess6_out, v_id, 0, d_add + vlam * nax * nax)
        wp.atomic_add(hess6_out, v_id, 1, d_add + vlam * nay * nay)
        wp.atomic_add(hess6_out, v_id, 2, d_add + vlam * naz * naz)
        wp.atomic_add(hess6_out, v_id, 3, vlam * nax * nay)
        wp.atomic_add(hess6_out, v_id, 4, vlam * nax * naz)
        wp.atomic_add(hess6_out, v_id, 5, vlam * nay * naz)


@wp.kernel
def hoi_contacts_ab_kernel(
    x64: wp.array2d[wp.float64],
    c64: wp.array2d[wp.float64],
    a_cur: wp.array3d[wp.float64],
    a_inv_cur: wp.array3d[wp.float64],
    a_prev: wp.array3d[wp.float64],
    lengths: wp.array[wp.float64],
    half_ext: wp.array2d[wp.float64],
    ab_src_b: wp.array[wp.int32],
    ab_dst_b: wp.array[wp.int32],
    ab_w_src: wp.array2d[wp.float64],
    ab_area_w: wp.array[wp.float64],
    ab_mu: wp.array[wp.float64],
    d_hat: wp.float64,
    contact_k: wp.float64,
    barrier_eps: wp.float64,
    eps_f: wp.float64,
    energy_out: wp.array[wp.float64],
    grad_out: wp.array2d[wp.float64],
    hess6_out: wp.array2d[wp.float64],
    abd_h12_out: wp.array3d[wp.float64],
    st_nodes: wp.array2d[wp.int64],
    st_weights: wp.array2d[wp.float64],
    st_k33: wp.array3d[wp.float64],
    st_valid: wp.array[wp.uint8],
    lag_n: wp.array2d[wp.float64],
    lag_fload: wp.array[wp.float64],
    lag_p_cp: wp.array2d[wp.float64],
    lag_p_dst_prev: wp.array2d[wp.float64],
):
    """Exact two-way ABD<->ABD IPC + friction eval + fixed-slot stencil + lagged friction cache."""
    m = wp.tid()
    src_b = int(ab_src_b[m])
    dst_b = int(ab_dst_b[m])
    bs = 4 * src_b
    bd = 4 * dst_b
    ws0 = ab_w_src[m, 0]
    ws1 = ab_w_src[m, 1]
    ws2 = ab_w_src[m, 2]
    ws3 = ab_w_src[m, 3]
    px = ws0 * x64[bs, 0] + ws1 * x64[bs + 1, 0] + ws2 * x64[bs + 2, 0] + ws3 * x64[bs + 3, 0]
    py = ws0 * x64[bs, 1] + ws1 * x64[bs + 1, 1] + ws2 * x64[bs + 2, 1] + ws3 * x64[bs + 3, 1]
    pz = ws0 * x64[bs, 2] + ws1 * x64[bs + 1, 2] + ws2 * x64[bs + 2, 2] + ws3 * x64[bs + 3, 2]

    sd, nx, ny, nz, gpx, gpy, gpz, plx, ply, plz, cpx, cpy, cpz = _wp_obb_sd_full_f64(
        px,
        py,
        pz,
        x64[bd, 0],
        x64[bd, 1],
        x64[bd, 2],
        a_inv_cur[dst_b, 0, 0],
        a_inv_cur[dst_b, 0, 1],
        a_inv_cur[dst_b, 0, 2],
        a_inv_cur[dst_b, 1, 0],
        a_inv_cur[dst_b, 1, 1],
        a_inv_cur[dst_b, 1, 2],
        a_inv_cur[dst_b, 2, 0],
        a_inv_cur[dst_b, 2, 1],
        a_inv_cur[dst_b, 2, 2],
        half_ext[dst_b, 0],
        half_ext[dst_b, 1],
        half_ext[dst_b, 2],
    )

    if sd >= d_hat:
        st_valid[m] = wp.uint8(0)
        lag_fload[m] = wp.float64(0.0)
        return

    w_area = ab_area_w[m]
    mu = ab_mu[m]
    b_val, load, k_ipc = _wp_ipc_val_load_k_f64(sd, d_hat, contact_k, barrier_eps)
    e_tot = w_area * b_val
    wl = w_area * load
    # Exact analytic gradient of normal barrier: f_n = (-w_area * load) * g_p
    fnx = -wl * gpx
    fny = -wl * gpy
    fnz = -wl * gpz

    inv_ld = wp.float64(1.0) / lengths[dst_b]
    wd1 = plx * inv_ld
    wd2 = ply * inv_ld
    wd3 = plz * inv_ld
    wd0 = wp.float64(1.0) - (wd1 + wd2 + wd3)

    _wp_scatter_abd_grad_f64(grad_out, src_b, ws0, ws1, ws2, ws3, fnx, fny, fnz)
    _wp_scatter_abd_grad_f64(grad_out, dst_b, wd0, wd1, wd2, wd3, -fnx, -fny, -fnz)

    # Normal Hessian6: k_n * (n n^T)
    k_n = w_area * k_ipc
    h00 = k_n * nx * nx
    h11 = k_n * ny * ny
    h22 = k_n * nz * nz
    h01 = k_n * nx * ny
    h02 = k_n * nx * nz
    h12 = k_n * ny * nz

    # Friction (using current config as lag)
    fload = mu * wl
    lag_n[m, 0] = nx
    lag_n[m, 1] = ny
    lag_n[m, 2] = nz
    lag_fload[m] = fload
    lag_p_cp[m, 0] = cpx
    lag_p_cp[m, 1] = cpy
    lag_p_cp[m, 2] = cpz

    if fload > wp.float64(0.0) and eps_f > wp.float64(0.0):
        px_p = ws0 * c64[bs, 0] + ws1 * c64[bs + 1, 0] + ws2 * c64[bs + 2, 0] + ws3 * c64[bs + 3, 0]
        py_p = ws0 * c64[bs, 1] + ws1 * c64[bs + 1, 1] + ws2 * c64[bs + 2, 1] + ws3 * c64[bs + 3, 1]
        pz_p = ws0 * c64[bs, 2] + ws1 * c64[bs + 1, 2] + ws2 * c64[bs + 2, 2] + ws3 * c64[bs + 3, 2]
        pdcx = x64[bd, 0] + a_cur[dst_b, 0, 0] * cpx + a_cur[dst_b, 0, 1] * cpy + a_cur[dst_b, 0, 2] * cpz
        pdcy = x64[bd, 1] + a_cur[dst_b, 1, 0] * cpx + a_cur[dst_b, 1, 1] * cpy + a_cur[dst_b, 1, 2] * cpz
        pdcz = x64[bd, 2] + a_cur[dst_b, 2, 0] * cpx + a_cur[dst_b, 2, 1] * cpy + a_cur[dst_b, 2, 2] * cpz
        pdpx = c64[bd, 0] + a_prev[dst_b, 0, 0] * cpx + a_prev[dst_b, 0, 1] * cpy + a_prev[dst_b, 0, 2] * cpz
        pdpy = c64[bd, 1] + a_prev[dst_b, 1, 0] * cpx + a_prev[dst_b, 1, 1] * cpy + a_prev[dst_b, 1, 2] * cpz
        pdpz = c64[bd, 2] + a_prev[dst_b, 2, 0] * cpx + a_prev[dst_b, 2, 1] * cpy + a_prev[dst_b, 2, 2] * cpz
        lag_p_dst_prev[m, 0] = pdpx
        lag_p_dst_prev[m, 1] = pdpy
        lag_p_dst_prev[m, 2] = pdpz
        rx = (px - px_p) - (pdcx - pdpx)
        ry = (py - py_p) - (pdcy - pdpy)
        rz = (pz - pz_p) - (pdcz - pdpz)
        ef, ffx, ffy, ffz, fh00, fh11, fh22, fh01, fh02, fh12 = _wp_friction_val_grad_h6_f64(
            rx, ry, rz, nx, ny, nz, fload, eps_f
        )
        e_tot = e_tot + ef
        wcp1 = cpx * inv_ld
        wcp2 = cpy * inv_ld
        wcp3 = cpz * inv_ld
        wcp0 = wp.float64(1.0) - (wcp1 + wcp2 + wcp3)
        _wp_scatter_abd_grad_f64(grad_out, src_b, ws0, ws1, ws2, ws3, ffx, ffy, ffz)
        _wp_scatter_abd_grad_f64(grad_out, dst_b, wcp0, wcp1, wcp2, wcp3, -ffx, -ffy, -ffz)
        h00 = h00 + fh00
        h11 = h11 + fh11
        h22 = h22 + fh22
        h01 = h01 + fh01
        h02 = h02 + fh02
        h12 = h12 + fh12

    wp.atomic_add(energy_out, 0, e_tot)

    # PSD-safeguarded K33 for stencils & abd_h12
    k00, k11, k22, k01, k02, k12 = _wp_psd_safeguard3x3_f64(h00, h01, h02, h01, h11, h12, h02, h12, h22)
    _wp_scatter_abd_hess6_and_h12_f64(
        hess6_out, abd_h12_out, src_b, ws0, ws1, ws2, ws3, h00, h11, h22, h01, h02, h12, k00, k11, k22, k01, k02, k12
    )
    _wp_scatter_abd_hess6_and_h12_f64(
        hess6_out, abd_h12_out, dst_b, wd0, wd1, wd2, wd3, h00, h11, h22, h01, h02, h12, k00, k11, k22, k01, k02, k12
    )

    # Populate fixed-slot 8-node contact stencil
    st_nodes[m, 0] = wp.int64(bs + 0)
    st_nodes[m, 1] = wp.int64(bs + 1)
    st_nodes[m, 2] = wp.int64(bs + 2)
    st_nodes[m, 3] = wp.int64(bs + 3)
    st_nodes[m, 4] = wp.int64(bd + 0)
    st_nodes[m, 5] = wp.int64(bd + 1)
    st_nodes[m, 6] = wp.int64(bd + 2)
    st_nodes[m, 7] = wp.int64(bd + 3)
    st_weights[m, 0] = ws0
    st_weights[m, 1] = ws1
    st_weights[m, 2] = ws2
    st_weights[m, 3] = ws3
    st_weights[m, 4] = -wd0
    st_weights[m, 5] = -wd1
    st_weights[m, 6] = -wd2
    st_weights[m, 7] = -wd3
    st_k33[m, 0, 0] = k00
    st_k33[m, 1, 1] = k11
    st_k33[m, 2, 2] = k22
    st_k33[m, 0, 1] = k01
    st_k33[m, 1, 0] = k01
    st_k33[m, 0, 2] = k02
    st_k33[m, 2, 0] = k02
    st_k33[m, 1, 2] = k12
    st_k33[m, 2, 1] = k12
    st_valid[m] = wp.uint8(1)


@wp.kernel
def hoi_contacts_tb_kernel(
    x64: wp.array2d[wp.float64],
    c64: wp.array2d[wp.float64],
    a_cur: wp.array3d[wp.float64],
    a_inv_cur: wp.array3d[wp.float64],
    a_prev: wp.array3d[wp.float64],
    lengths: wp.array[wp.float64],
    half_ext: wp.array2d[wp.float64],
    n_abd: int,
    st_offset: int,
    tb_vid: wp.array[wp.int32],
    tb_dst_b: wp.array[wp.int32],
    tb_area_w: wp.array[wp.float64],
    tb_mu: wp.array[wp.float64],
    d_hat: wp.float64,
    contact_k: wp.float64,
    barrier_eps: wp.float64,
    eps_f: wp.float64,
    energy_out: wp.array[wp.float64],
    grad_out: wp.array2d[wp.float64],
    hess6_out: wp.array2d[wp.float64],
    abd_h12_out: wp.array3d[wp.float64],
    st_nodes: wp.array2d[wp.int64],
    st_weights: wp.array2d[wp.float64],
    st_k33: wp.array3d[wp.float64],
    st_valid: wp.array[wp.uint8],
    lag_n: wp.array2d[wp.float64],
    lag_fload: wp.array[wp.float64],
    lag_p_cp: wp.array2d[wp.float64],
    lag_p_dst_prev: wp.array2d[wp.float64],
):
    """Exact two-way Tet<->ABD IPC + friction eval + fixed-slot stencil + lagged friction cache."""
    m = wp.tid()
    gv = n_abd + int(tb_vid[m])
    dst_b = int(tb_dst_b[m])
    bd = 4 * dst_b
    st_m = st_offset + m

    px = x64[gv, 0]
    py = x64[gv, 1]
    pz = x64[gv, 2]

    sd, nx, ny, nz, gpx, gpy, gpz, plx, ply, plz, cpx, cpy, cpz = _wp_obb_sd_full_f64(
        px,
        py,
        pz,
        x64[bd, 0],
        x64[bd, 1],
        x64[bd, 2],
        a_inv_cur[dst_b, 0, 0],
        a_inv_cur[dst_b, 0, 1],
        a_inv_cur[dst_b, 0, 2],
        a_inv_cur[dst_b, 1, 0],
        a_inv_cur[dst_b, 1, 1],
        a_inv_cur[dst_b, 1, 2],
        a_inv_cur[dst_b, 2, 0],
        a_inv_cur[dst_b, 2, 1],
        a_inv_cur[dst_b, 2, 2],
        half_ext[dst_b, 0],
        half_ext[dst_b, 1],
        half_ext[dst_b, 2],
    )

    if sd >= d_hat:
        st_valid[st_m] = wp.uint8(0)
        lag_fload[m] = wp.float64(0.0)
        return

    w_area = tb_area_w[m]
    mu = tb_mu[m]
    b_val, load, k_ipc = _wp_ipc_val_load_k_f64(sd, d_hat, contact_k, barrier_eps)
    e_tot = w_area * b_val
    wl = w_area * load
    fnx = -wl * gpx
    fny = -wl * gpy
    fnz = -wl * gpz

    inv_ld = wp.float64(1.0) / lengths[dst_b]
    wd1 = plx * inv_ld
    wd2 = ply * inv_ld
    wd3 = plz * inv_ld
    wd0 = wp.float64(1.0) - (wd1 + wd2 + wd3)

    wp.atomic_add(grad_out, gv, 0, fnx)
    wp.atomic_add(grad_out, gv, 1, fny)
    wp.atomic_add(grad_out, gv, 2, fnz)
    _wp_scatter_abd_grad_f64(grad_out, dst_b, wd0, wd1, wd2, wd3, -fnx, -fny, -fnz)

    k_n = w_area * k_ipc
    h00 = k_n * nx * nx
    h11 = k_n * ny * ny
    h22 = k_n * nz * nz
    h01 = k_n * nx * ny
    h02 = k_n * nx * nz
    h12 = k_n * ny * nz

    fload = mu * wl
    lag_n[m, 0] = nx
    lag_n[m, 1] = ny
    lag_n[m, 2] = nz
    lag_fload[m] = fload
    lag_p_cp[m, 0] = cpx
    lag_p_cp[m, 1] = cpy
    lag_p_cp[m, 2] = cpz

    if fload > wp.float64(0.0) and eps_f > wp.float64(0.0):
        pdcx = x64[bd, 0] + a_cur[dst_b, 0, 0] * cpx + a_cur[dst_b, 0, 1] * cpy + a_cur[dst_b, 0, 2] * cpz
        pdcy = x64[bd, 1] + a_cur[dst_b, 1, 0] * cpx + a_cur[dst_b, 1, 1] * cpy + a_cur[dst_b, 1, 2] * cpz
        pdcz = x64[bd, 2] + a_cur[dst_b, 2, 0] * cpx + a_cur[dst_b, 2, 1] * cpy + a_cur[dst_b, 2, 2] * cpz
        pdpx = c64[bd, 0] + a_prev[dst_b, 0, 0] * cpx + a_prev[dst_b, 0, 1] * cpy + a_prev[dst_b, 0, 2] * cpz
        pdpy = c64[bd, 1] + a_prev[dst_b, 1, 0] * cpx + a_prev[dst_b, 1, 1] * cpy + a_prev[dst_b, 1, 2] * cpz
        pdpz = c64[bd, 2] + a_prev[dst_b, 2, 0] * cpx + a_prev[dst_b, 2, 1] * cpy + a_prev[dst_b, 2, 2] * cpz
        lag_p_dst_prev[m, 0] = pdpx
        lag_p_dst_prev[m, 1] = pdpy
        lag_p_dst_prev[m, 2] = pdpz
        rx = (px - c64[gv, 0]) - (pdcx - pdpx)
        ry = (py - c64[gv, 1]) - (pdcy - pdpy)
        rz = (pz - c64[gv, 2]) - (pdcz - pdpz)
        ef, ffx, ffy, ffz, fh00, fh11, fh22, fh01, fh02, fh12 = _wp_friction_val_grad_h6_f64(
            rx, ry, rz, nx, ny, nz, fload, eps_f
        )
        e_tot = e_tot + ef
        wcp1 = cpx * inv_ld
        wcp2 = cpy * inv_ld
        wcp3 = cpz * inv_ld
        wcp0 = wp.float64(1.0) - (wcp1 + wcp2 + wcp3)
        wp.atomic_add(grad_out, gv, 0, ffx)
        wp.atomic_add(grad_out, gv, 1, ffy)
        wp.atomic_add(grad_out, gv, 2, ffz)
        _wp_scatter_abd_grad_f64(grad_out, dst_b, wcp0, wcp1, wcp2, wcp3, -ffx, -ffy, -ffz)
        h00 = h00 + fh00
        h11 = h11 + fh11
        h22 = h22 + fh22
        h01 = h01 + fh01
        h02 = h02 + fh02
        h12 = h12 + fh12

    wp.atomic_add(energy_out, 0, e_tot)

    k00, k11, k22, k01, k02, k12 = _wp_psd_safeguard3x3_f64(h00, h01, h02, h01, h11, h12, h02, h12, h22)
    wp.atomic_add(hess6_out, gv, 0, h00)
    wp.atomic_add(hess6_out, gv, 1, h11)
    wp.atomic_add(hess6_out, gv, 2, h22)
    wp.atomic_add(hess6_out, gv, 3, h01)
    wp.atomic_add(hess6_out, gv, 4, h02)
    wp.atomic_add(hess6_out, gv, 5, h12)
    _wp_scatter_abd_hess6_and_h12_f64(
        hess6_out, abd_h12_out, dst_b, wd0, wd1, wd2, wd3, h00, h11, h22, h01, h02, h12, k00, k11, k22, k01, k02, k12
    )

    st_nodes[st_m, 0] = wp.int64(gv)
    st_nodes[st_m, 1] = wp.int64(0)
    st_nodes[st_m, 2] = wp.int64(0)
    st_nodes[st_m, 3] = wp.int64(0)
    st_nodes[st_m, 4] = wp.int64(bd + 0)
    st_nodes[st_m, 5] = wp.int64(bd + 1)
    st_nodes[st_m, 6] = wp.int64(bd + 2)
    st_nodes[st_m, 7] = wp.int64(bd + 3)
    st_weights[st_m, 0] = wp.float64(1.0)
    st_weights[st_m, 1] = wp.float64(0.0)
    st_weights[st_m, 2] = wp.float64(0.0)
    st_weights[st_m, 3] = wp.float64(0.0)
    st_weights[st_m, 4] = -wd0
    st_weights[st_m, 5] = -wd1
    st_weights[st_m, 6] = -wd2
    st_weights[st_m, 7] = -wd3
    st_k33[st_m, 0, 0] = k00
    st_k33[st_m, 1, 1] = k11
    st_k33[st_m, 2, 2] = k22
    st_k33[st_m, 0, 1] = k01
    st_k33[st_m, 1, 0] = k01
    st_k33[st_m, 0, 2] = k02
    st_k33[st_m, 2, 0] = k02
    st_k33[st_m, 1, 2] = k12
    st_k33[st_m, 2, 1] = k12
    st_valid[st_m] = wp.uint8(1)


@wp.kernel
def hoi_contacts_tbl_kernel(
    x64: wp.array2d[wp.float64],
    c64: wp.array2d[wp.float64],
    tbl_bid: wp.array[wp.int32],
    tbl_w_src: wp.array2d[wp.float64],
    tbl_area_w: wp.array[wp.float64],
    table_y: wp.float64,
    table_mu: wp.float64,
    d_hat: wp.float64,
    contact_k: wp.float64,
    barrier_eps: wp.float64,
    eps_f: wp.float64,
    energy_out: wp.array[wp.float64],
    grad_out: wp.array2d[wp.float64],
    hess6_out: wp.array2d[wp.float64],
    abd_h12_out: wp.array3d[wp.float64],
    lag_fload: wp.array[wp.float64],
):
    m = wp.tid()
    bid = int(tbl_bid[m])
    bs = 4 * bid
    ws0 = tbl_w_src[m, 0]
    ws1 = tbl_w_src[m, 1]
    ws2 = tbl_w_src[m, 2]
    ws3 = tbl_w_src[m, 3]
    py = ws0 * x64[bs, 1] + ws1 * x64[bs + 1, 1] + ws2 * x64[bs + 2, 1] + ws3 * x64[bs + 3, 1]
    sd = py - table_y
    if sd >= d_hat:
        lag_fload[m] = wp.float64(0.0)
        return

    w_area = tbl_area_w[m]
    b_val, load, k_ipc = _wp_ipc_val_load_k_f64(sd, d_hat, contact_k, barrier_eps)
    e_tot = w_area * b_val
    wl = w_area * load
    _wp_scatter_abd_grad_f64(grad_out, bid, ws0, ws1, ws2, ws3, wp.float64(0.0), -wl, wp.float64(0.0))

    h00 = wp.float64(0.0)
    h11 = w_area * k_ipc
    h22 = wp.float64(0.0)
    h01 = wp.float64(0.0)
    h02 = wp.float64(0.0)
    h12 = wp.float64(0.0)

    fload = table_mu * wl
    lag_fload[m] = fload
    if fload > wp.float64(0.0) and eps_f > wp.float64(0.0):
        px = ws0 * x64[bs, 0] + ws1 * x64[bs + 1, 0] + ws2 * x64[bs + 2, 0] + ws3 * x64[bs + 3, 0]
        pz = ws0 * x64[bs, 2] + ws1 * x64[bs + 1, 2] + ws2 * x64[bs + 2, 2] + ws3 * x64[bs + 3, 2]
        px_p = ws0 * c64[bs, 0] + ws1 * c64[bs + 1, 0] + ws2 * c64[bs + 2, 0] + ws3 * c64[bs + 3, 0]
        py_p = ws0 * c64[bs, 1] + ws1 * c64[bs + 1, 1] + ws2 * c64[bs + 2, 1] + ws3 * c64[bs + 3, 1]
        pz_p = ws0 * c64[bs, 2] + ws1 * c64[bs + 1, 2] + ws2 * c64[bs + 2, 2] + ws3 * c64[bs + 3, 2]
        ef, ffx, ffy, ffz, fh00, fh11, fh22, fh01, fh02, fh12 = _wp_friction_val_grad_h6_f64(
            px - px_p, py - py_p, pz - pz_p, wp.float64(0.0), wp.float64(1.0), wp.float64(0.0), fload, eps_f
        )
        e_tot = e_tot + ef
        _wp_scatter_abd_grad_f64(grad_out, bid, ws0, ws1, ws2, ws3, ffx, ffy, ffz)
        h00 = h00 + fh00
        h11 = h11 + fh11
        h22 = h22 + fh22
        h01 = h01 + fh01
        h02 = h02 + fh02
        h12 = h12 + fh12

    wp.atomic_add(energy_out, 0, e_tot)
    k00, k11, k22, k01, k02, k12 = _wp_psd_safeguard3x3_f64(h00, h01, h02, h01, h11, h12, h02, h12, h22)
    _wp_scatter_abd_hess6_and_h12_f64(
        hess6_out, abd_h12_out, bid, ws0, ws1, ws2, ws3, h00, h11, h22, h01, h02, h12, k00, k11, k22, k01, k02, k12
    )


@wp.kernel
def hoi_contacts_wall_kernel(
    x64: wp.array2d[wp.float64],
    c64: wp.array2d[wp.float64],
    wall_bid: wp.array[wp.int32],
    wall_w_src: wp.array2d[wp.float64],
    wall_area_w: wp.array[wp.float64],
    wall_mu: wp.array[wp.float64],
    wall_c: wp.array2d[wp.float64],
    wall_rinv: wp.array3d[wp.float64],
    wall_h: wp.array2d[wp.float64],
    d_hat: wp.float64,
    contact_k: wp.float64,
    barrier_eps: wp.float64,
    eps_f: wp.float64,
    energy_out: wp.array[wp.float64],
    grad_out: wp.array2d[wp.float64],
    hess6_out: wp.array2d[wp.float64],
    abd_h12_out: wp.array3d[wp.float64],
    lag_n: wp.array2d[wp.float64],
    lag_fload: wp.array[wp.float64],
):
    m = wp.tid()
    bid = int(wall_bid[m])
    bs = 4 * bid
    ws0 = wall_w_src[m, 0]
    ws1 = wall_w_src[m, 1]
    ws2 = wall_w_src[m, 2]
    ws3 = wall_w_src[m, 3]
    px = ws0 * x64[bs, 0] + ws1 * x64[bs + 1, 0] + ws2 * x64[bs + 2, 0] + ws3 * x64[bs + 3, 0]
    py = ws0 * x64[bs, 1] + ws1 * x64[bs + 1, 1] + ws2 * x64[bs + 2, 1] + ws3 * x64[bs + 3, 1]
    pz = ws0 * x64[bs, 2] + ws1 * x64[bs + 1, 2] + ws2 * x64[bs + 2, 2] + ws3 * x64[bs + 3, 2]

    sd, nx, ny, nz, gpx, gpy, gpz, _plx, _ply, _plz, _cpx, _cpy, _cpz = _wp_obb_sd_full_f64(
        px,
        py,
        pz,
        wall_c[m, 0],
        wall_c[m, 1],
        wall_c[m, 2],
        wall_rinv[m, 0, 0],
        wall_rinv[m, 0, 1],
        wall_rinv[m, 0, 2],
        wall_rinv[m, 1, 0],
        wall_rinv[m, 1, 1],
        wall_rinv[m, 1, 2],
        wall_rinv[m, 2, 0],
        wall_rinv[m, 2, 1],
        wall_rinv[m, 2, 2],
        wall_h[m, 0],
        wall_h[m, 1],
        wall_h[m, 2],
    )
    if sd >= d_hat:
        lag_fload[m] = wp.float64(0.0)
        return

    w_area = wall_area_w[m]
    mu = wall_mu[m]
    b_val, load, k_ipc = _wp_ipc_val_load_k_f64(sd, d_hat, contact_k, barrier_eps)
    e_tot = w_area * b_val
    wl = w_area * load
    _wp_scatter_abd_grad_f64(grad_out, bid, ws0, ws1, ws2, ws3, -wl * gpx, -wl * gpy, -wl * gpz)

    k_n = w_area * k_ipc
    h00 = k_n * nx * nx
    h11 = k_n * ny * ny
    h22 = k_n * nz * nz
    h01 = k_n * nx * ny
    h02 = k_n * nx * nz
    h12 = k_n * ny * nz

    fload = mu * wl
    lag_n[m, 0] = nx
    lag_n[m, 1] = ny
    lag_n[m, 2] = nz
    lag_fload[m] = fload
    if fload > wp.float64(0.0) and eps_f > wp.float64(0.0):
        px_p = ws0 * c64[bs, 0] + ws1 * c64[bs + 1, 0] + ws2 * c64[bs + 2, 0] + ws3 * c64[bs + 3, 0]
        py_p = ws0 * c64[bs, 1] + ws1 * c64[bs + 1, 1] + ws2 * c64[bs + 2, 1] + ws3 * c64[bs + 3, 1]
        pz_p = ws0 * c64[bs, 2] + ws1 * c64[bs + 1, 2] + ws2 * c64[bs + 2, 2] + ws3 * c64[bs + 3, 2]
        ef, ffx, ffy, ffz, fh00, fh11, fh22, fh01, fh02, fh12 = _wp_friction_val_grad_h6_f64(
            px - px_p, py - py_p, pz - pz_p, nx, ny, nz, fload, eps_f
        )
        e_tot = e_tot + ef
        _wp_scatter_abd_grad_f64(grad_out, bid, ws0, ws1, ws2, ws3, ffx, ffy, ffz)
        h00 = h00 + fh00
        h11 = h11 + fh11
        h22 = h22 + fh22
        h01 = h01 + fh01
        h02 = h02 + fh02
        h12 = h12 + fh12

    wp.atomic_add(energy_out, 0, e_tot)
    k00, k11, k22, k01, k02, k12 = _wp_psd_safeguard3x3_f64(h00, h01, h02, h01, h11, h12, h02, h12, h22)
    _wp_scatter_abd_hess6_and_h12_f64(
        hess6_out, abd_h12_out, bid, ws0, ws1, ws2, ws3, h00, h11, h22, h01, h02, h12, k00, k11, k22, k01, k02, k12
    )


@wp.kernel
def hoi_spd_proj_and_cast_kernel(
    grad64: wp.array2d[wp.float64],
    hess6_64: wp.array2d[wp.float64],
    spd_eps: wp.float64,
    grad32: wp.array2d[wp.float32],
    hess6_32: wp.array2d[wp.float32],
):
    """Exact 3x3 symmetric SPD projection (eigenvalue floor >= spd_eps) + f64->f32 cast."""
    i = wp.tid()
    grad32[i, 0] = wp.float32(grad64[i, 0])
    grad32[i, 1] = wp.float32(grad64[i, 1])
    grad32[i, 2] = wp.float32(grad64[i, 2])

    a00 = hess6_64[i, 0]
    a11 = hess6_64[i, 1]
    a22 = hess6_64[i, 2]
    a01 = hess6_64[i, 3]
    a02 = hess6_64[i, 4]
    a12 = hess6_64[i, 5]

    # Fast Sylvester check: if strictly SPD with margin >= spd_eps, skip eigendecomposition!
    d0 = a00 - spd_eps
    d1 = a11 - spd_eps
    d2 = a22 - spd_eps
    m2 = d0 * d1 - a01 * a01
    m3 = d0 * (d1 * d2 - a12 * a12) - a01 * (a01 * d2 - a12 * a02) + a02 * (a01 * a12 - d1 * a02)
    if d0 > wp.float64(0.0) and m2 > wp.float64(0.0) and m3 > wp.float64(0.0):
        hess6_32[i, 0] = wp.float32(a00)
        hess6_32[i, 1] = wp.float32(a11)
        hess6_32[i, 2] = wp.float32(a22)
        hess6_32[i, 3] = wp.float32(a01)
        hess6_32[i, 4] = wp.float32(a02)
        hess6_32[i, 5] = wp.float32(a12)
        return

    # 3x3 cyclic Jacobi in registers (6 sweeps = machine precision)
    v00 = wp.float64(1.0)
    v01 = wp.float64(0.0)
    v02 = wp.float64(0.0)
    v10 = wp.float64(0.0)
    v11 = wp.float64(1.0)
    v12 = wp.float64(0.0)
    v20 = wp.float64(0.0)
    v21 = wp.float64(0.0)
    v22 = wp.float64(1.0)

    for _sw in range(6):
        # (0, 1)
        if wp.abs(a01) > wp.float64(1.0e-30):
            tau = (a11 - a00) / (wp.float64(2.0) * a01)
            t = wp.where(
                tau >= wp.float64(0.0),
                wp.float64(1.0) / (tau + wp.sqrt(wp.float64(1.0) + tau * tau)),
                wp.float64(-1.0) / (-tau + wp.sqrt(wp.float64(1.0) + tau * tau)),
            )
            c = wp.float64(1.0) / wp.sqrt(wp.float64(1.0) + t * t)
            s = t * c
            a00 = a00 - t * a01
            a11 = a11 + t * a01
            a01 = wp.float64(0.0)
            na02 = c * a02 - s * a12
            na12 = s * a02 + c * a12
            a02 = na02
            a12 = na12
            nv00 = c * v00 - s * v01
            nv01 = s * v00 + c * v01
            v00 = nv00
            v01 = nv01
            nv10 = c * v10 - s * v11
            nv11 = s * v10 + c * v11
            v10 = nv10
            v11 = nv11
            nv20 = c * v20 - s * v21
            nv21 = s * v20 + c * v21
            v20 = nv20
            v21 = nv21
        # (0, 2)
        if wp.abs(a02) > wp.float64(1.0e-30):
            tau = (a22 - a00) / (wp.float64(2.0) * a02)
            t = wp.where(
                tau >= wp.float64(0.0),
                wp.float64(1.0) / (tau + wp.sqrt(wp.float64(1.0) + tau * tau)),
                wp.float64(-1.0) / (-tau + wp.sqrt(wp.float64(1.0) + tau * tau)),
            )
            c = wp.float64(1.0) / wp.sqrt(wp.float64(1.0) + t * t)
            s = t * c
            a00 = a00 - t * a02
            a22 = a22 + t * a02
            a02 = wp.float64(0.0)
            na01 = c * a01 - s * a12
            na12 = s * a01 + c * a12
            a01 = na01
            a12 = na12
            nv00 = c * v00 - s * v02
            nv02 = s * v00 + c * v02
            v00 = nv00
            v02 = nv02
            nv10 = c * v10 - s * v12
            nv12 = s * v10 + c * v12
            v10 = nv10
            v12 = nv12
            nv20 = c * v20 - s * v22
            nv22 = s * v20 + c * v22
            v20 = nv20
            v22 = nv22
        # (1, 2)
        if wp.abs(a12) > wp.float64(1.0e-30):
            tau = (a22 - a11) / (wp.float64(2.0) * a12)
            t = wp.where(
                tau >= wp.float64(0.0),
                wp.float64(1.0) / (tau + wp.sqrt(wp.float64(1.0) + tau * tau)),
                wp.float64(-1.0) / (-tau + wp.sqrt(wp.float64(1.0) + tau * tau)),
            )
            c = wp.float64(1.0) / wp.sqrt(wp.float64(1.0) + t * t)
            s = t * c
            a11 = a11 - t * a12
            a22 = a22 + t * a12
            a12 = wp.float64(0.0)
            na01 = c * a01 - s * a02
            na02 = s * a01 + c * a02
            a01 = na01
            a02 = na02
            nv01 = c * v01 - s * v02
            nv02 = s * v01 + c * v02
            v01 = nv01
            v02 = nv02
            nv11 = c * v11 - s * v12
            nv12 = s * v11 + c * v12
            v11 = nv11
            v12 = nv12
            nv21 = c * v21 - s * v22
            nv22 = s * v21 + c * v22
            v21 = nv21
            v22 = nv22

    e0 = wp.max(a00, spd_eps)
    e1 = wp.max(a11, spd_eps)
    e2 = wp.max(a22, spd_eps)
    o00 = e0 * v00 * v00 + e1 * v01 * v01 + e2 * v02 * v02
    o11 = e0 * v10 * v10 + e1 * v11 * v11 + e2 * v12 * v12
    o22 = e0 * v20 * v20 + e1 * v21 * v21 + e2 * v22 * v22
    o01 = e0 * v00 * v10 + e1 * v01 * v11 + e2 * v02 * v12
    o02 = e0 * v00 * v20 + e1 * v01 * v21 + e2 * v02 * v22
    o12 = e0 * v10 * v20 + e1 * v11 * v21 + e2 * v12 * v22
    hess6_64[i, 0] = o00
    hess6_64[i, 1] = o11
    hess6_64[i, 2] = o22
    hess6_64[i, 3] = o01
    hess6_64[i, 4] = o02
    hess6_64[i, 5] = o12
    hess6_32[i, 0] = wp.float32(o00)
    hess6_32[i, 1] = wp.float32(o11)
    hess6_32[i, 2] = wp.float32(o22)
    hess6_32[i, 3] = wp.float32(o01)
    hess6_32[i, 4] = wp.float32(o02)
    hess6_32[i, 5] = wp.float32(o12)


@wp.func
def _wp_hoi_min_sd_and_tet_safe_f64(
    x_buf: wp.array2d[wp.float64],
    n_bodies: int,
    n_abd: int,
    lengths: wp.array[wp.float64],
    half_ext: wp.array2d[wp.float64],
    a_inv_tmp: wp.array3d[wp.float64],
    m_ab: int,
    ab_src_b: wp.array[wp.int32],
    ab_dst_b: wp.array[wp.int32],
    ab_w_src: wp.array2d[wp.float64],
    m_tb: int,
    tb_vid: wp.array[wp.int32],
    tb_dst_b: wp.array[wp.int32],
    m_tbl: int,
    tbl_bid: wp.array[wp.int32],
    tbl_w_src: wp.array2d[wp.float64],
    table_y: wp.float64,
    m_wall: int,
    wall_bid: wp.array[wp.int32],
    wall_w_src: wp.array2d[wp.float64],
    wall_c: wp.array2d[wp.float64],
    wall_rinv: wp.array3d[wp.float64],
    wall_h: wp.array2d[wp.float64],
    n_tets: int,
    tets: wp.array2d[wp.int32],
    dm_inv: wp.array3d[wp.float64],
    check_tet: int,
) -> tuple[wp.float64, int]:
    """Compute (min_sd, tet_ok) on x_buf with zero allocations and zero host syncs."""
    for b in range(n_bodies):
        base = 4 * b
        inv_l = wp.float64(1.0) / lengths[b]
        q0x = x_buf[base, 0]
        q0y = x_buf[base, 1]
        q0z = x_buf[base, 2]
        ai00, ai01, ai02, ai10, ai11, ai12, ai20, ai21, ai22 = _wp_inv3x3_f64(
            (x_buf[base + 1, 0] - q0x) * inv_l,
            (x_buf[base + 2, 0] - q0x) * inv_l,
            (x_buf[base + 3, 0] - q0x) * inv_l,
            (x_buf[base + 1, 1] - q0y) * inv_l,
            (x_buf[base + 2, 1] - q0y) * inv_l,
            (x_buf[base + 3, 1] - q0y) * inv_l,
            (x_buf[base + 1, 2] - q0z) * inv_l,
            (x_buf[base + 2, 2] - q0z) * inv_l,
            (x_buf[base + 3, 2] - q0z) * inv_l,
        )
        a_inv_tmp[b, 0, 0] = ai00
        a_inv_tmp[b, 0, 1] = ai01
        a_inv_tmp[b, 0, 2] = ai02
        a_inv_tmp[b, 1, 0] = ai10
        a_inv_tmp[b, 1, 1] = ai11
        a_inv_tmp[b, 1, 2] = ai12
        a_inv_tmp[b, 2, 0] = ai20
        a_inv_tmp[b, 2, 1] = ai21
        a_inv_tmp[b, 2, 2] = ai22

    min_d = wp.float64(1.0e30)
    for m in range(m_ab):
        bs = 4 * int(ab_src_b[m])
        db = int(ab_dst_b[m])
        bd = 4 * db
        ws0 = ab_w_src[m, 0]
        ws1 = ab_w_src[m, 1]
        ws2 = ab_w_src[m, 2]
        ws3 = ab_w_src[m, 3]
        px = ws0 * x_buf[bs, 0] + ws1 * x_buf[bs + 1, 0] + ws2 * x_buf[bs + 2, 0] + ws3 * x_buf[bs + 3, 0]
        py = ws0 * x_buf[bs, 1] + ws1 * x_buf[bs + 1, 1] + ws2 * x_buf[bs + 2, 1] + ws3 * x_buf[bs + 3, 1]
        pz = ws0 * x_buf[bs, 2] + ws1 * x_buf[bs + 1, 2] + ws2 * x_buf[bs + 2, 2] + ws3 * x_buf[bs + 3, 2]
        sd = _wp_obb_sd_only_f64(
            px,
            py,
            pz,
            x_buf[bd, 0],
            x_buf[bd, 1],
            x_buf[bd, 2],
            a_inv_tmp[db, 0, 0],
            a_inv_tmp[db, 0, 1],
            a_inv_tmp[db, 0, 2],
            a_inv_tmp[db, 1, 0],
            a_inv_tmp[db, 1, 1],
            a_inv_tmp[db, 1, 2],
            a_inv_tmp[db, 2, 0],
            a_inv_tmp[db, 2, 1],
            a_inv_tmp[db, 2, 2],
            half_ext[db, 0],
            half_ext[db, 1],
            half_ext[db, 2],
        )
        if sd < min_d:
            min_d = sd

    for m in range(m_tb):
        gv = n_abd + int(tb_vid[m])
        db = int(tb_dst_b[m])
        bd = 4 * db
        sd = _wp_obb_sd_only_f64(
            x_buf[gv, 0],
            x_buf[gv, 1],
            x_buf[gv, 2],
            x_buf[bd, 0],
            x_buf[bd, 1],
            x_buf[bd, 2],
            a_inv_tmp[db, 0, 0],
            a_inv_tmp[db, 0, 1],
            a_inv_tmp[db, 0, 2],
            a_inv_tmp[db, 1, 0],
            a_inv_tmp[db, 1, 1],
            a_inv_tmp[db, 1, 2],
            a_inv_tmp[db, 2, 0],
            a_inv_tmp[db, 2, 1],
            a_inv_tmp[db, 2, 2],
            half_ext[db, 0],
            half_ext[db, 1],
            half_ext[db, 2],
        )
        if sd < min_d:
            min_d = sd

    for m in range(m_tbl):
        bs = 4 * int(tbl_bid[m])
        py = (
            tbl_w_src[m, 0] * x_buf[bs, 1]
            + tbl_w_src[m, 1] * x_buf[bs + 1, 1]
            + tbl_w_src[m, 2] * x_buf[bs + 2, 1]
            + tbl_w_src[m, 3] * x_buf[bs + 3, 1]
        )
        sd = py - table_y
        if sd < min_d:
            min_d = sd

    for m in range(m_wall):
        bs = 4 * int(wall_bid[m])
        ws0 = wall_w_src[m, 0]
        ws1 = wall_w_src[m, 1]
        ws2 = wall_w_src[m, 2]
        ws3 = wall_w_src[m, 3]
        px = ws0 * x_buf[bs, 0] + ws1 * x_buf[bs + 1, 0] + ws2 * x_buf[bs + 2, 0] + ws3 * x_buf[bs + 3, 0]
        py = ws0 * x_buf[bs, 1] + ws1 * x_buf[bs + 1, 1] + ws2 * x_buf[bs + 2, 1] + ws3 * x_buf[bs + 3, 1]
        pz = ws0 * x_buf[bs, 2] + ws1 * x_buf[bs + 1, 2] + ws2 * x_buf[bs + 2, 2] + ws3 * x_buf[bs + 3, 2]
        sd = _wp_obb_sd_only_f64(
            px,
            py,
            pz,
            wall_c[m, 0],
            wall_c[m, 1],
            wall_c[m, 2],
            wall_rinv[m, 0, 0],
            wall_rinv[m, 0, 1],
            wall_rinv[m, 0, 2],
            wall_rinv[m, 1, 0],
            wall_rinv[m, 1, 1],
            wall_rinv[m, 1, 2],
            wall_rinv[m, 2, 0],
            wall_rinv[m, 2, 1],
            wall_rinv[m, 2, 2],
            wall_h[m, 0],
            wall_h[m, 1],
            wall_h[m, 2],
        )
        if sd < min_d:
            min_d = sd

    tet_ok = int(1)
    if check_tet != 0 and n_tets > 0:
        for t in range(n_tets):
            vi = n_abd + int(tets[t, 0])
            vj = n_abd + int(tets[t, 1])
            vk = n_abd + int(tets[t, 2])
            vl = n_abd + int(tets[t, 3])
            ds00 = x_buf[vj, 0] - x_buf[vi, 0]
            ds10 = x_buf[vj, 1] - x_buf[vi, 1]
            ds20 = x_buf[vj, 2] - x_buf[vi, 2]
            ds01 = x_buf[vk, 0] - x_buf[vi, 0]
            ds11 = x_buf[vk, 1] - x_buf[vi, 1]
            ds21 = x_buf[vk, 2] - x_buf[vi, 2]
            ds02 = x_buf[vl, 0] - x_buf[vi, 0]
            ds12 = x_buf[vl, 1] - x_buf[vi, 1]
            ds22 = x_buf[vl, 2] - x_buf[vi, 2]
            f00 = ds00 * dm_inv[t, 0, 0] + ds01 * dm_inv[t, 1, 0] + ds02 * dm_inv[t, 2, 0]
            f10 = ds10 * dm_inv[t, 0, 0] + ds11 * dm_inv[t, 1, 0] + ds12 * dm_inv[t, 2, 0]
            f20 = ds20 * dm_inv[t, 0, 0] + ds21 * dm_inv[t, 1, 0] + ds22 * dm_inv[t, 2, 0]
            f01 = ds00 * dm_inv[t, 0, 1] + ds01 * dm_inv[t, 1, 1] + ds02 * dm_inv[t, 2, 1]
            f11 = ds10 * dm_inv[t, 0, 1] + ds11 * dm_inv[t, 1, 1] + ds12 * dm_inv[t, 2, 1]
            f21 = ds20 * dm_inv[t, 0, 1] + ds21 * dm_inv[t, 1, 1] + ds22 * dm_inv[t, 2, 1]
            f02 = ds00 * dm_inv[t, 0, 2] + ds01 * dm_inv[t, 1, 2] + ds02 * dm_inv[t, 2, 2]
            f12 = ds10 * dm_inv[t, 0, 2] + ds11 * dm_inv[t, 1, 2] + ds12 * dm_inv[t, 2, 2]
            f22 = ds20 * dm_inv[t, 0, 2] + ds21 * dm_inv[t, 1, 2] + ds22 * dm_inv[t, 2, 2]
            det_f = (
                f00 * (f11 * f22 - f21 * f12)
                + f10 * (f21 * f02 - f01 * f22)
                + f20 * (f01 * f12 - f11 * f02)
            )
            if det_f <= wp.float64(1.0e-4):
                tet_ok = int(0)
                break
    return min_d, tet_ok


@wp.kernel
def hoi_dat_fastpath_prep_x_kernel(
    x_cur32: wp.array2d[wp.float32],
    x_prop32: wp.array2d[wp.float32],
    x3_out: wp.array3d[wp.float64],
    dx_out: wp.array2d[wp.float64],
):
    slot, i = wp.tid()
    cx = wp.float64(x_cur32[i, 0])
    cy = wp.float64(x_cur32[i, 1])
    cz = wp.float64(x_cur32[i, 2])
    dx = wp.float64(x_prop32[i, 0]) - cx
    dy = wp.float64(x_prop32[i, 1]) - cy
    dz = wp.float64(x_prop32[i, 2]) - cz
    if slot == 0:
        x3_out[0, i, 0] = cx
        x3_out[0, i, 1] = cy
        x3_out[0, i, 2] = cz
        dx_out[i, 0] = dx
        dx_out[i, 1] = dy
        dx_out[i, 2] = dz
    elif slot == 1:
        x3_out[1, i, 0] = cx + dx
        x3_out[1, i, 1] = cy + dy
        x3_out[1, i, 2] = cz + dz
    else:
        x3_out[2, i, 0] = cx + wp.float64(0.5) * dx
        x3_out[2, i, 1] = cy + wp.float64(0.5) * dy
        x3_out[2, i, 2] = cz + wp.float64(0.5) * dz


@wp.kernel
def hoi_dat_fastpath_prep_ainv_kernel(
    x3_in: wp.array3d[wp.float64],
    lengths: wp.array[wp.float64],
    ainv3_out: wp.array4d[wp.float64],
):
    slot, b = wp.tid()
    base = 4 * b
    inv_l = wp.float64(1.0) / lengths[b]
    q0x = x3_in[slot, base, 0]
    q0y = x3_in[slot, base, 1]
    q0z = x3_in[slot, base, 2]
    ai00, ai01, ai02, ai10, ai11, ai12, ai20, ai21, ai22 = _wp_inv3x3_f64(
        (x3_in[slot, base + 1, 0] - q0x) * inv_l,
        (x3_in[slot, base + 2, 0] - q0x) * inv_l,
        (x3_in[slot, base + 3, 0] - q0x) * inv_l,
        (x3_in[slot, base + 1, 1] - q0y) * inv_l,
        (x3_in[slot, base + 2, 1] - q0y) * inv_l,
        (x3_in[slot, base + 3, 1] - q0y) * inv_l,
        (x3_in[slot, base + 1, 2] - q0z) * inv_l,
        (x3_in[slot, base + 2, 2] - q0z) * inv_l,
        (x3_in[slot, base + 3, 2] - q0z) * inv_l,
    )
    ainv3_out[slot, b, 0, 0] = ai00
    ainv3_out[slot, b, 0, 1] = ai01
    ainv3_out[slot, b, 0, 2] = ai02
    ainv3_out[slot, b, 1, 0] = ai10
    ainv3_out[slot, b, 1, 1] = ai11
    ainv3_out[slot, b, 1, 2] = ai12
    ainv3_out[slot, b, 2, 0] = ai20
    ainv3_out[slot, b, 2, 1] = ai21
    ainv3_out[slot, b, 2, 2] = ai22


@wp.kernel
def hoi_dat_fastpath_ab_kernel(
    x3_in: wp.array3d[wp.float64],
    ainv3_in: wp.array4d[wp.float64],
    half_ext: wp.array2d[wp.float64],
    ab_src_b: wp.array[wp.int32],
    ab_dst_b: wp.array[wp.int32],
    ab_w_src: wp.array2d[wp.float64],
    sd_offset: int,
    sd3_out: wp.array2d[wp.float64],
):
    slot, m = wp.tid()
    bs = 4 * int(ab_src_b[m])
    db = int(ab_dst_b[m])
    bd = 4 * db
    ws0 = ab_w_src[m, 0]
    ws1 = ab_w_src[m, 1]
    ws2 = ab_w_src[m, 2]
    ws3 = ab_w_src[m, 3]
    px = ws0 * x3_in[slot, bs, 0] + ws1 * x3_in[slot, bs + 1, 0] + ws2 * x3_in[slot, bs + 2, 0] + ws3 * x3_in[slot, bs + 3, 0]
    py = ws0 * x3_in[slot, bs, 1] + ws1 * x3_in[slot, bs + 1, 1] + ws2 * x3_in[slot, bs + 2, 1] + ws3 * x3_in[slot, bs + 3, 1]
    pz = ws0 * x3_in[slot, bs, 2] + ws1 * x3_in[slot, bs + 1, 2] + ws2 * x3_in[slot, bs + 2, 2] + ws3 * x3_in[slot, bs + 3, 2]
    sd3_out[slot, sd_offset + m] = _wp_obb_sd_only_f64(
        px, py, pz,
        x3_in[slot, bd, 0], x3_in[slot, bd, 1], x3_in[slot, bd, 2],
        ainv3_in[slot, db, 0, 0], ainv3_in[slot, db, 0, 1], ainv3_in[slot, db, 0, 2],
        ainv3_in[slot, db, 1, 0], ainv3_in[slot, db, 1, 1], ainv3_in[slot, db, 1, 2],
        ainv3_in[slot, db, 2, 0], ainv3_in[slot, db, 2, 1], ainv3_in[slot, db, 2, 2],
        half_ext[db, 0], half_ext[db, 1], half_ext[db, 2],
    )


@wp.kernel
def hoi_dat_fastpath_tb_kernel(
    x3_in: wp.array3d[wp.float64],
    ainv3_in: wp.array4d[wp.float64],
    half_ext: wp.array2d[wp.float64],
    n_abd: int,
    tb_vid: wp.array[wp.int32],
    tb_dst_b: wp.array[wp.int32],
    sd_offset: int,
    sd3_out: wp.array2d[wp.float64],
):
    slot, m = wp.tid()
    gv = n_abd + int(tb_vid[m])
    db = int(tb_dst_b[m])
    bd = 4 * db
    sd3_out[slot, sd_offset + m] = _wp_obb_sd_only_f64(
        x3_in[slot, gv, 0], x3_in[slot, gv, 1], x3_in[slot, gv, 2],
        x3_in[slot, bd, 0], x3_in[slot, bd, 1], x3_in[slot, bd, 2],
        ainv3_in[slot, db, 0, 0], ainv3_in[slot, db, 0, 1], ainv3_in[slot, db, 0, 2],
        ainv3_in[slot, db, 1, 0], ainv3_in[slot, db, 1, 1], ainv3_in[slot, db, 1, 2],
        ainv3_in[slot, db, 2, 0], ainv3_in[slot, db, 2, 1], ainv3_in[slot, db, 2, 2],
        half_ext[db, 0], half_ext[db, 1], half_ext[db, 2],
    )


@wp.kernel
def hoi_dat_fastpath_tbl_kernel(
    x3_in: wp.array3d[wp.float64],
    tbl_bid: wp.array[wp.int32],
    tbl_w_src: wp.array2d[wp.float64],
    table_y: wp.float64,
    sd_offset: int,
    sd3_out: wp.array2d[wp.float64],
):
    slot, m = wp.tid()
    bs = 4 * int(tbl_bid[m])
    py = (
        tbl_w_src[m, 0] * x3_in[slot, bs, 1]
        + tbl_w_src[m, 1] * x3_in[slot, bs + 1, 1]
        + tbl_w_src[m, 2] * x3_in[slot, bs + 2, 1]
        + tbl_w_src[m, 3] * x3_in[slot, bs + 3, 1]
    )
    sd3_out[slot, sd_offset + m] = py - table_y


@wp.kernel
def hoi_dat_fastpath_wall_kernel(
    x3_in: wp.array3d[wp.float64],
    wall_bid: wp.array[wp.int32],
    wall_w_src: wp.array2d[wp.float64],
    wall_c: wp.array2d[wp.float64],
    wall_rinv: wp.array3d[wp.float64],
    wall_h: wp.array2d[wp.float64],
    sd_offset: int,
    sd3_out: wp.array2d[wp.float64],
):
    slot, m = wp.tid()
    bs = 4 * int(wall_bid[m])
    ws0 = wall_w_src[m, 0]
    ws1 = wall_w_src[m, 1]
    ws2 = wall_w_src[m, 2]
    ws3 = wall_w_src[m, 3]
    px = ws0 * x3_in[slot, bs, 0] + ws1 * x3_in[slot, bs + 1, 0] + ws2 * x3_in[slot, bs + 2, 0] + ws3 * x3_in[slot, bs + 3, 0]
    py = ws0 * x3_in[slot, bs, 1] + ws1 * x3_in[slot, bs + 1, 1] + ws2 * x3_in[slot, bs + 2, 1] + ws3 * x3_in[slot, bs + 3, 1]
    pz = ws0 * x3_in[slot, bs, 2] + ws1 * x3_in[slot, bs + 1, 2] + ws2 * x3_in[slot, bs + 2, 2] + ws3 * x3_in[slot, bs + 3, 2]
    sd3_out[slot, sd_offset + m] = _wp_obb_sd_only_f64(
        px, py, pz,
        wall_c[m, 0], wall_c[m, 1], wall_c[m, 2],
        wall_rinv[m, 0, 0], wall_rinv[m, 0, 1], wall_rinv[m, 0, 2],
        wall_rinv[m, 1, 0], wall_rinv[m, 1, 1], wall_rinv[m, 1, 2],
        wall_rinv[m, 2, 0], wall_rinv[m, 2, 1], wall_rinv[m, 2, 2],
        wall_h[m, 0], wall_h[m, 1], wall_h[m, 2],
    )


@wp.kernel
def hoi_dat_fastpath_tet_kernel(
    x3_in: wp.array3d[wp.float64],
    n_abd: int,
    tets: wp.array2d[wp.int32],
    dm_inv: wp.array3d[wp.float64],
    tet_bad_u8: wp.array[wp.uint8],
):
    slot_m1, t = wp.tid()
    slot = slot_m1 + 1
    vi = n_abd + int(tets[t, 0])
    vj = n_abd + int(tets[t, 1])
    vk = n_abd + int(tets[t, 2])
    vl = n_abd + int(tets[t, 3])
    ds00 = x3_in[slot, vj, 0] - x3_in[slot, vi, 0]
    ds10 = x3_in[slot, vj, 1] - x3_in[slot, vi, 1]
    ds20 = x3_in[slot, vj, 2] - x3_in[slot, vi, 2]
    ds01 = x3_in[slot, vk, 0] - x3_in[slot, vi, 0]
    ds11 = x3_in[slot, vk, 1] - x3_in[slot, vi, 1]
    ds21 = x3_in[slot, vk, 2] - x3_in[slot, vi, 2]
    ds02 = x3_in[slot, vl, 0] - x3_in[slot, vi, 0]
    ds12 = x3_in[slot, vl, 1] - x3_in[slot, vi, 1]
    ds22 = x3_in[slot, vl, 2] - x3_in[slot, vi, 2]
    f00 = ds00 * dm_inv[t, 0, 0] + ds01 * dm_inv[t, 1, 0] + ds02 * dm_inv[t, 2, 0]
    f10 = ds10 * dm_inv[t, 0, 0] + ds11 * dm_inv[t, 1, 0] + ds12 * dm_inv[t, 2, 0]
    f20 = ds20 * dm_inv[t, 0, 0] + ds21 * dm_inv[t, 1, 0] + ds22 * dm_inv[t, 2, 0]
    f01 = ds00 * dm_inv[t, 0, 1] + ds01 * dm_inv[t, 1, 1] + ds02 * dm_inv[t, 2, 1]
    f11 = ds10 * dm_inv[t, 0, 1] + ds11 * dm_inv[t, 1, 1] + ds12 * dm_inv[t, 2, 1]
    f21 = ds20 * dm_inv[t, 0, 1] + ds21 * dm_inv[t, 1, 1] + ds22 * dm_inv[t, 2, 1]
    f02 = ds00 * dm_inv[t, 0, 2] + ds01 * dm_inv[t, 1, 2] + ds02 * dm_inv[t, 2, 2]
    f12 = ds10 * dm_inv[t, 0, 2] + ds11 * dm_inv[t, 1, 2] + ds12 * dm_inv[t, 2, 2]
    f22 = ds20 * dm_inv[t, 0, 2] + ds21 * dm_inv[t, 1, 2] + ds22 * dm_inv[t, 2, 2]
    det_f = (
        f00 * (f11 * f22 - f21 * f12)
        + f10 * (f21 * f02 - f01 * f22)
        + f20 * (f01 * f12 - f11 * f02)
    )
    if det_f <= wp.float64(1.0e-4):
        tet_bad_u8[slot] = wp.uint8(1)


@wp.kernel
def hoi_dat_bisect_kernel(
    x_cur32: wp.array2d[wp.float32],
    sd3_in: wp.array2d[wp.float64],
    tet_bad_u8: wp.array[wp.uint8],
    m_tot: int,
    n_nodes: int,
    n_bodies: int,
    n_abd: int,
    dat_gamma: wp.float64,
    lengths: wp.array[wp.float64],
    half_ext: wp.array2d[wp.float64],
    m_ab: int,
    ab_src_b: wp.array[wp.int32],
    ab_dst_b: wp.array[wp.int32],
    ab_w_src: wp.array2d[wp.float64],
    m_tb: int,
    tb_vid: wp.array[wp.int32],
    tb_dst_b: wp.array[wp.int32],
    m_tbl: int,
    tbl_bid: wp.array[wp.int32],
    tbl_w_src: wp.array2d[wp.float64],
    table_y: wp.float64,
    m_wall: int,
    wall_bid: wp.array[wp.int32],
    wall_w_src: wp.array2d[wp.float64],
    wall_c: wp.array2d[wp.float64],
    wall_rinv: wp.array3d[wp.float64],
    wall_h: wp.array2d[wp.float64],
    n_tets: int,
    tets: wp.array2d[wp.int32],
    dm_inv: wp.array3d[wp.float64],
    x_try_buf: wp.array2d[wp.float64],
    dx_buf: wp.array2d[wp.float64],
    a_inv_tmp: wp.array3d[wp.float64],
    dat_state_out: wp.array[wp.float64],
):
    """Phase 1 of zero-sync DAT: parallel fast-path check + 12-step bisection fallback."""
    min_d0 = wp.float64(1.0e30)
    min_d1 = wp.float64(1.0e30)
    min_d2 = wp.float64(1.0e30)
    for m in range(m_tot):
        s0 = sd3_in[0, m]
        s1 = sd3_in[1, m]
        s2 = sd3_in[2, m]
        if s0 < min_d0:
            min_d0 = s0
        if s1 < min_d1:
            min_d1 = s1
        if s2 < min_d2:
            min_d2 = s2

    safe_floor = wp.max((wp.float64(1.0) - dat_gamma) * wp.max(min_d0, wp.float64(1.0e-7)), wp.float64(5.0e-6))
    half_floor = wp.float64(0.5) * safe_floor

    if (
        tet_bad_u8[1] == wp.uint8(0)
        and tet_bad_u8[2] == wp.uint8(0)
        and min_d1 > wp.float64(0.0)
        and min_d1 >= safe_floor
        and min_d2 > wp.float64(0.0)
        and min_d2 >= half_floor
    ):
        dat_state_out[0] = wp.float64(1.0)
        dat_state_out[1] = safe_floor
        return

    lo = wp.float64(0.0)
    hi = wp.float64(1.0)
    for _step in range(12):
        alpha = wp.float64(0.5) * (lo + hi)
        ok_pair = int(1)
        for sub in range(2):
            a_eval = wp.where(sub == 0, alpha, wp.float64(0.5) * alpha)
            fl_eval = wp.where(sub == 0, safe_floor, half_floor)
            for i in range(n_nodes):
                x_try_buf[i, 0] = wp.float64(x_cur32[i, 0]) + a_eval * dx_buf[i, 0]
                x_try_buf[i, 1] = wp.float64(x_cur32[i, 1]) + a_eval * dx_buf[i, 1]
                x_try_buf[i, 2] = wp.float64(x_cur32[i, 2]) + a_eval * dx_buf[i, 2]
            d_val, t_ok = _wp_hoi_min_sd_and_tet_safe_f64(
                x_try_buf, n_bodies, n_abd, lengths, half_ext, a_inv_tmp,
                m_ab, ab_src_b, ab_dst_b, ab_w_src,
                m_tb, tb_vid, tb_dst_b,
                m_tbl, tbl_bid, tbl_w_src, table_y,
                m_wall, wall_bid, wall_w_src, wall_c, wall_rinv, wall_h,
                n_tets, tets, dm_inv, 1,
            )
            if t_ok == 0 or d_val <= wp.float64(0.0) or d_val < fl_eval:
                ok_pair = int(0)
                break
        if ok_pair != 0:
            lo = alpha
        else:
            hi = alpha

    dat_state_out[0] = lo
    dat_state_out[1] = safe_floor


@wp.kernel
def hoi_dat_finalize_kernel(
    x_cur32: wp.array2d[wp.float32],
    x_prop32: wp.array2d[wp.float32],
    pinned: wp.array[wp.uint8],
    grad64: wp.array2d[wp.float64],
    dat_state: wp.array[wp.float64],
    n_nodes: int,
    n_bodies: int,
    n_abd: int,
    d_hat: wp.float64,
    contact_k: wp.float64,
    barrier_eps: wp.float64,
    lengths: wp.array[wp.float64],
    half_ext: wp.array2d[wp.float64],
    m_ab: int,
    ab_src_b: wp.array[wp.int32],
    ab_dst_b: wp.array[wp.int32],
    ab_w_src: wp.array2d[wp.float64],
    m_tb: int,
    tb_vid: wp.array[wp.int32],
    tb_dst_b: wp.array[wp.int32],
    m_tbl: int,
    tbl_bid: wp.array[wp.int32],
    tbl_w_src: wp.array2d[wp.float64],
    table_y: wp.float64,
    m_wall: int,
    wall_bid: wp.array[wp.int32],
    wall_w_src: wp.array2d[wp.float64],
    wall_c: wp.array2d[wp.float64],
    wall_rinv: wp.array3d[wp.float64],
    wall_h: wp.array2d[wp.float64],
    n_tets: int,
    tets: wp.array2d[wp.int32],
    dm_inv: wp.array3d[wp.float64],
    x_try_buf: wp.array2d[wp.float64],
    dx_buf: wp.array2d[wp.float64],
    dx_slide_buf: wp.array2d[wp.float64],
    body_normals_buf: wp.array2d[wp.float64],
    a_inv_tmp: wp.array3d[wp.float64],
    x_dat32_out: wp.array2d[wp.float32],
    p_safe64_out: wp.array2d[wp.float64],
    slope64_out: wp.array[wp.float64],
    compute_slope: int,
):
    """Phase 2 of zero-sync DAT: anti-locking tangential slide fallback (if lo < 0.25) + output."""
    lo = dat_state[0]
    safe_floor = dat_state[1]
    use_slide = int(0)
    s_lo = wp.float64(0.0)

    if lo < wp.float64(0.25):
        for b in range(n_bodies):
            body_normals_buf[b, 0] = wp.float64(0.0)
            body_normals_buf[b, 1] = wp.float64(0.0)
            body_normals_buf[b, 2] = wp.float64(0.0)
        for i in range(n_nodes):
            x_try_buf[i, 0] = wp.float64(x_cur32[i, 0])
            x_try_buf[i, 1] = wp.float64(x_cur32[i, 1])
            x_try_buf[i, 2] = wp.float64(x_cur32[i, 2])
            dx_slide_buf[i, 0] = dx_buf[i, 0]
            dx_slide_buf[i, 1] = dx_buf[i, 1]
            dx_slide_buf[i, 2] = dx_buf[i, 2]
        for b in range(n_bodies):
            base = 4 * b
            inv_l = wp.float64(1.0) / lengths[b]
            q0x = x_try_buf[base, 0]
            q0y = x_try_buf[base, 1]
            q0z = x_try_buf[base, 2]
            ai00, ai01, ai02, ai10, ai11, ai12, ai20, ai21, ai22 = _wp_inv3x3_f64(
                (x_try_buf[base + 1, 0] - q0x) * inv_l,
                (x_try_buf[base + 2, 0] - q0x) * inv_l,
                (x_try_buf[base + 3, 0] - q0x) * inv_l,
                (x_try_buf[base + 1, 1] - q0y) * inv_l,
                (x_try_buf[base + 2, 1] - q0y) * inv_l,
                (x_try_buf[base + 3, 1] - q0y) * inv_l,
                (x_try_buf[base + 1, 2] - q0z) * inv_l,
                (x_try_buf[base + 2, 2] - q0z) * inv_l,
                (x_try_buf[base + 3, 2] - q0z) * inv_l,
            )
            a_inv_tmp[b, 0, 0] = ai00
            a_inv_tmp[b, 0, 1] = ai01
            a_inv_tmp[b, 0, 2] = ai02
            a_inv_tmp[b, 1, 0] = ai10
            a_inv_tmp[b, 1, 1] = ai11
            a_inv_tmp[b, 1, 2] = ai12
            a_inv_tmp[b, 2, 0] = ai20
            a_inv_tmp[b, 2, 1] = ai21
            a_inv_tmp[b, 2, 2] = ai22

        for m in range(m_ab):
            sb = int(ab_src_b[m])
            db = int(ab_dst_b[m])
            bs = 4 * sb
            bd = 4 * db
            ws0 = ab_w_src[m, 0]
            ws1 = ab_w_src[m, 1]
            ws2 = ab_w_src[m, 2]
            ws3 = ab_w_src[m, 3]
            px = ws0 * x_try_buf[bs, 0] + ws1 * x_try_buf[bs + 1, 0] + ws2 * x_try_buf[bs + 2, 0] + ws3 * x_try_buf[bs + 3, 0]
            py = ws0 * x_try_buf[bs, 1] + ws1 * x_try_buf[bs + 1, 1] + ws2 * x_try_buf[bs + 2, 1] + ws3 * x_try_buf[bs + 3, 1]
            pz = ws0 * x_try_buf[bs, 2] + ws1 * x_try_buf[bs + 1, 2] + ws2 * x_try_buf[bs + 2, 2] + ws3 * x_try_buf[bs + 3, 2]
            sd, nx, ny, nz, _g0, _g1, _g2, _p0, _p1, _p2, _c0, _c1, _c2 = _wp_obb_sd_full_f64(
                px, py, pz, x_try_buf[bd, 0], x_try_buf[bd, 1], x_try_buf[bd, 2],
                a_inv_tmp[db, 0, 0], a_inv_tmp[db, 0, 1], a_inv_tmp[db, 0, 2],
                a_inv_tmp[db, 1, 0], a_inv_tmp[db, 1, 1], a_inv_tmp[db, 1, 2],
                a_inv_tmp[db, 2, 0], a_inv_tmp[db, 2, 1], a_inv_tmp[db, 2, 2],
                half_ext[db, 0], half_ext[db, 1], half_ext[db, 2],
            )
            _bv, load, _kn = _wp_ipc_val_load_k_f64(sd, d_hat, contact_k, barrier_eps)
            if load > wp.float64(0.0):
                body_normals_buf[sb, 0] = body_normals_buf[sb, 0] + load * nx
                body_normals_buf[sb, 1] = body_normals_buf[sb, 1] + load * ny
                body_normals_buf[sb, 2] = body_normals_buf[sb, 2] + load * nz
                body_normals_buf[db, 0] = body_normals_buf[db, 0] - load * nx
                body_normals_buf[db, 1] = body_normals_buf[db, 1] - load * ny
                body_normals_buf[db, 2] = body_normals_buf[db, 2] - load * nz

        for m in range(m_tb):
            gv = n_abd + int(tb_vid[m])
            db = int(tb_dst_b[m])
            bd = 4 * db
            sd, nx, ny, nz, _g0, _g1, _g2, _p0, _p1, _p2, _c0, _c1, _c2 = _wp_obb_sd_full_f64(
                x_try_buf[gv, 0], x_try_buf[gv, 1], x_try_buf[gv, 2],
                x_try_buf[bd, 0], x_try_buf[bd, 1], x_try_buf[bd, 2],
                a_inv_tmp[db, 0, 0], a_inv_tmp[db, 0, 1], a_inv_tmp[db, 0, 2],
                a_inv_tmp[db, 1, 0], a_inv_tmp[db, 1, 1], a_inv_tmp[db, 1, 2],
                a_inv_tmp[db, 2, 0], a_inv_tmp[db, 2, 1], a_inv_tmp[db, 2, 2],
                half_ext[db, 0], half_ext[db, 1], half_ext[db, 2],
            )
            _bv, load, _kn = _wp_ipc_val_load_k_f64(sd, d_hat, contact_k, barrier_eps)
            if load > wp.float64(0.0):
                body_normals_buf[db, 0] = body_normals_buf[db, 0] - load * nx
                body_normals_buf[db, 1] = body_normals_buf[db, 1] - load * ny
                body_normals_buf[db, 2] = body_normals_buf[db, 2] - load * nz

        for m in range(m_tbl):
            sb = int(tbl_bid[m])
            bs = 4 * sb
            py = (
                tbl_w_src[m, 0] * x_try_buf[bs, 1]
                + tbl_w_src[m, 1] * x_try_buf[bs + 1, 1]
                + tbl_w_src[m, 2] * x_try_buf[bs + 2, 1]
                + tbl_w_src[m, 3] * x_try_buf[bs + 3, 1]
            )
            _bv, load, _kn = _wp_ipc_val_load_k_f64(py - table_y, d_hat, contact_k, barrier_eps)
            if load > wp.float64(0.0):
                body_normals_buf[sb, 1] = body_normals_buf[sb, 1] + load

        for m in range(m_wall):
            sb = int(wall_bid[m])
            bs = 4 * sb
            ws0 = wall_w_src[m, 0]
            ws1 = wall_w_src[m, 1]
            ws2 = wall_w_src[m, 2]
            ws3 = wall_w_src[m, 3]
            px = ws0 * x_try_buf[bs, 0] + ws1 * x_try_buf[bs + 1, 0] + ws2 * x_try_buf[bs + 2, 0] + ws3 * x_try_buf[bs + 3, 0]
            py = ws0 * x_try_buf[bs, 1] + ws1 * x_try_buf[bs + 1, 1] + ws2 * x_try_buf[bs + 2, 1] + ws3 * x_try_buf[bs + 3, 1]
            pz = ws0 * x_try_buf[bs, 2] + ws1 * x_try_buf[bs + 1, 2] + ws2 * x_try_buf[bs + 2, 2] + ws3 * x_try_buf[bs + 3, 2]
            sd, nx, ny, nz, _g0, _g1, _g2, _p0, _p1, _p2, _c0, _c1, _c2 = _wp_obb_sd_full_f64(
                px, py, pz, wall_c[m, 0], wall_c[m, 1], wall_c[m, 2],
                wall_rinv[m, 0, 0], wall_rinv[m, 0, 1], wall_rinv[m, 0, 2],
                wall_rinv[m, 1, 0], wall_rinv[m, 1, 1], wall_rinv[m, 1, 2],
                wall_rinv[m, 2, 0], wall_rinv[m, 2, 1], wall_rinv[m, 2, 2],
                wall_h[m, 0], wall_h[m, 1], wall_h[m, 2],
            )
            _bv, load, _kn = _wp_ipc_val_load_k_f64(sd, d_hat, contact_k, barrier_eps)
            if load > wp.float64(0.0):
                body_normals_buf[sb, 0] = body_normals_buf[sb, 0] + load * nx
                body_normals_buf[sb, 1] = body_normals_buf[sb, 1] + load * ny
                body_normals_buf[sb, 2] = body_normals_buf[sb, 2] + load * nz

        for b in range(n_bodies):
            nx = body_normals_buf[b, 0]
            ny = body_normals_buf[b, 1]
            nz = body_normals_buf[b, 2]
            nn = wp.sqrt(nx * nx + ny * ny + nz * nz)
            if nn > wp.float64(1.0e-12):
                nx = nx / nn
                ny = ny / nn
                nz = nz / nn
                base = 4 * b
                vn = dx_slide_buf[base, 0] * nx + dx_slide_buf[base, 1] * ny + dx_slide_buf[base, 2] * nz
                if vn < wp.float64(0.0):
                    for k in range(4):
                        dx_slide_buf[base + k, 0] = dx_slide_buf[base + k, 0] - vn * nx
                        dx_slide_buf[base + k, 1] = dx_slide_buf[base + k, 1] - vn * ny
                        dx_slide_buf[base + k, 2] = dx_slide_buf[base + k, 2] - vn * nz

        s_hi = wp.float64(1.0)
        for _sb in range(10):
            mid = wp.float64(0.5) * (s_lo + s_hi)
            for i in range(n_nodes):
                x_try_buf[i, 0] = wp.float64(x_cur32[i, 0]) + mid * dx_slide_buf[i, 0]
                x_try_buf[i, 1] = wp.float64(x_cur32[i, 1]) + mid * dx_slide_buf[i, 1]
                x_try_buf[i, 2] = wp.float64(x_cur32[i, 2]) + mid * dx_slide_buf[i, 2]
            d_s, t_s = _wp_hoi_min_sd_and_tet_safe_f64(
                x_try_buf, n_bodies, n_abd, lengths, half_ext, a_inv_tmp,
                m_ab, ab_src_b, ab_dst_b, ab_w_src,
                m_tb, tb_vid, tb_dst_b,
                m_tbl, tbl_bid, tbl_w_src, table_y,
                m_wall, wall_bid, wall_w_src, wall_c, wall_rinv, wall_h,
                n_tets, tets, dm_inv, 1,
            )
            if t_s != 0 and d_s > wp.float64(0.0) and d_s >= safe_floor:
                s_lo = mid
            else:
                s_hi = mid
        if s_lo > lo + wp.float64(0.05):
            use_slide = int(1)

    slope = wp.float64(0.0)
    for i in range(n_nodes):
        if use_slide != 0:
            x32_0 = wp.float32(wp.float64(x_cur32[i, 0]) + s_lo * dx_slide_buf[i, 0])
            x32_1 = wp.float32(wp.float64(x_cur32[i, 1]) + s_lo * dx_slide_buf[i, 1])
            x32_2 = wp.float32(wp.float64(x_cur32[i, 2]) + s_lo * dx_slide_buf[i, 2])
        elif lo >= wp.float64(1.0):
            x32_0 = x_prop32[i, 0]
            x32_1 = x_prop32[i, 1]
            x32_2 = x_prop32[i, 2]
        else:
            x32_0 = wp.float32(wp.float64(x_cur32[i, 0]) + lo * dx_buf[i, 0])
            x32_1 = wp.float32(wp.float64(x_cur32[i, 1]) + lo * dx_buf[i, 1])
            x32_2 = wp.float32(wp.float64(x_cur32[i, 2]) + lo * dx_buf[i, 2])
        x_dat32_out[i, 0] = x32_0
        x_dat32_out[i, 1] = x32_1
        x_dat32_out[i, 2] = x32_2
        if compute_slope != 0:
            if pinned[i] == wp.uint8(0):
                px = wp.float64(x32_0 - x_cur32[i, 0])
                py = wp.float64(x32_1 - x_cur32[i, 1])
                pz = wp.float64(x32_2 - x_cur32[i, 2])
            else:
                px = wp.float64(0.0)
                py = wp.float64(0.0)
                pz = wp.float64(0.0)
            p_safe64_out[i, 0] = px
            p_safe64_out[i, 1] = py
            p_safe64_out[i, 2] = pz
            slope = slope + grad64[i, 0] * px + grad64[i, 1] * py + grad64[i, 2] * pz
    if compute_slope != 0:
        slope64_out[0] = slope


@wp.kernel
def hoi_armijo_x_init_kernel(
    cand32: wp.array2d[wp.float32],
    p_safe64: wp.array2d[wp.float64],
    alphas: wp.array[wp.float64],
    x_trial_buf: wp.array3d[wp.float64],
):
    k_a, i = wp.tid()
    alpha = alphas[k_a]
    x_trial_buf[k_a, i, 0] = wp.float64(wp.float32(wp.float64(cand32[i, 0]) + alpha * p_safe64[i, 0]))
    x_trial_buf[k_a, i, 1] = wp.float64(wp.float32(wp.float64(cand32[i, 1]) + alpha * p_safe64[i, 1]))
    x_trial_buf[k_a, i, 2] = wp.float64(wp.float32(wp.float64(cand32[i, 2]) + alpha * p_safe64[i, 2]))


@wp.kernel
def hoi_armijo_abd_kernel(
    x_trial_buf: wp.array3d[wp.float64],
    i64: wp.array2d[wp.float64],
    lengths: wp.array[wp.float64],
    masses: wp.array[wp.float64],
    kappa_vol: wp.array[wp.float64],
    mass_mat: wp.array3d[wp.float64],
    inv_dt2: wp.float64,
    gravity: wp.float64,
    a_trial_buf: wp.array4d[wp.float64],
    ainv_trial_buf: wp.array4d[wp.float64],
    e_trials_out: wp.array[wp.float64],
):
    k_a, b = wp.tid()
    base = 4 * b
    inv_l = wp.float64(1.0) / lengths[b]
    q0x = x_trial_buf[k_a, base, 0]
    q0y = x_trial_buf[k_a, base, 1]
    q0z = x_trial_buf[k_a, base, 2]
    a00 = (x_trial_buf[k_a, base + 1, 0] - q0x) * inv_l
    a10 = (x_trial_buf[k_a, base + 1, 1] - q0y) * inv_l
    a20 = (x_trial_buf[k_a, base + 1, 2] - q0z) * inv_l
    a01 = (x_trial_buf[k_a, base + 2, 0] - q0x) * inv_l
    a11 = (x_trial_buf[k_a, base + 2, 1] - q0y) * inv_l
    a21 = (x_trial_buf[k_a, base + 2, 2] - q0z) * inv_l
    a02 = (x_trial_buf[k_a, base + 3, 0] - q0x) * inv_l
    a12 = (x_trial_buf[k_a, base + 3, 1] - q0y) * inv_l
    a22 = (x_trial_buf[k_a, base + 3, 2] - q0z) * inv_l
    a_trial_buf[k_a, b, 0, 0] = a00
    a_trial_buf[k_a, b, 0, 1] = a01
    a_trial_buf[k_a, b, 0, 2] = a02
    a_trial_buf[k_a, b, 1, 0] = a10
    a_trial_buf[k_a, b, 1, 1] = a11
    a_trial_buf[k_a, b, 1, 2] = a12
    a_trial_buf[k_a, b, 2, 0] = a20
    a_trial_buf[k_a, b, 2, 1] = a21
    a_trial_buf[k_a, b, 2, 2] = a22
    ai00, ai01, ai02, ai10, ai11, ai12, ai20, ai21, ai22 = _wp_inv3x3_f64(
        a00, a01, a02, a10, a11, a12, a20, a21, a22
    )
    ainv_trial_buf[k_a, b, 0, 0] = ai00
    ainv_trial_buf[k_a, b, 0, 1] = ai01
    ainv_trial_buf[k_a, b, 0, 2] = ai02
    ainv_trial_buf[k_a, b, 1, 0] = ai10
    ainv_trial_buf[k_a, b, 1, 1] = ai11
    ainv_trial_buf[k_a, b, 1, 2] = ai12
    ainv_trial_buf[k_a, b, 2, 0] = ai20
    ainv_trial_buf[k_a, b, 2, 1] = ai21
    ainv_trial_buf[k_a, b, 2, 2] = ai22

    s00 = a00 * a00 + a10 * a10 + a20 * a20 - wp.float64(1.0)
    s11 = a01 * a01 + a11 * a11 + a21 * a21 - wp.float64(1.0)
    s22 = a02 * a02 + a12 * a12 + a22 * a22 - wp.float64(1.0)
    s01 = a00 * a01 + a10 * a11 + a20 * a21
    s02 = a00 * a02 + a10 * a12 + a20 * a22
    s12 = a01 * a02 + a11 * a12 + a21 * a22
    e_b = wp.float64(0.5) * kappa_vol[b] * (
        s00 * s00 + s11 * s11 + s22 * s22 + wp.float64(2.0) * (s01 * s01 + s02 * s02 + s12 * s12)
    ) + masses[b] * gravity * q0y
    for k in range(4):
        mdx = wp.float64(0.0)
        mdy = wp.float64(0.0)
        mdz = wp.float64(0.0)
        for j in range(4):
            m_kj = mass_mat[b, k, j]
            mdx = mdx + m_kj * (x_trial_buf[k_a, base + j, 0] - i64[base + j, 0])
            mdy = mdy + m_kj * (x_trial_buf[k_a, base + j, 1] - i64[base + j, 1])
            mdz = mdz + m_kj * (x_trial_buf[k_a, base + j, 2] - i64[base + j, 2])
        dkx = x_trial_buf[k_a, base + k, 0] - i64[base + k, 0]
        dky = x_trial_buf[k_a, base + k, 1] - i64[base + k, 1]
        dkz = x_trial_buf[k_a, base + k, 2] - i64[base + k, 2]
        e_b = e_b + wp.float64(0.5) * inv_dt2 * (dkx * mdx + dky * mdy + dkz * mdz)
    wp.atomic_add(e_trials_out, k_a, e_b)


@wp.kernel
def hoi_armijo_joints_kernel(
    x_trial_buf: wp.array3d[wp.float64],
    n_abd: int,
    j_body_a: wp.array[wp.int32],
    j_w_a: wp.array2d[wp.float64],
    j_mode_b: wp.array[wp.int32],
    j_body_b: wp.array[wp.int32],
    j_w_b: wp.array2d[wp.float64],
    j_vert_b: wp.array[wp.int32],
    j_world_b: wp.array2d[wp.float64],
    j_stiff: wp.array[wp.float64],
    e_trials_out: wp.array[wp.float64],
):
    k_a, j = wp.tid()
    ba = 4 * int(j_body_a[j])
    xax = (
        j_w_a[j, 0] * x_trial_buf[k_a, ba, 0]
        + j_w_a[j, 1] * x_trial_buf[k_a, ba + 1, 0]
        + j_w_a[j, 2] * x_trial_buf[k_a, ba + 2, 0]
        + j_w_a[j, 3] * x_trial_buf[k_a, ba + 3, 0]
    )
    xay = (
        j_w_a[j, 0] * x_trial_buf[k_a, ba, 1]
        + j_w_a[j, 1] * x_trial_buf[k_a, ba + 1, 1]
        + j_w_a[j, 2] * x_trial_buf[k_a, ba + 2, 1]
        + j_w_a[j, 3] * x_trial_buf[k_a, ba + 3, 1]
    )
    xaz = (
        j_w_a[j, 0] * x_trial_buf[k_a, ba, 2]
        + j_w_a[j, 1] * x_trial_buf[k_a, ba + 1, 2]
        + j_w_a[j, 2] * x_trial_buf[k_a, ba + 2, 2]
        + j_w_a[j, 3] * x_trial_buf[k_a, ba + 3, 2]
    )
    mode = int(j_mode_b[j])
    xbx = wp.float64(0.0)
    xby = wp.float64(0.0)
    xbz = wp.float64(0.0)
    if mode == 2:
        vb = n_abd + int(j_vert_b[j])
        xbx = x_trial_buf[k_a, vb, 0]
        xby = x_trial_buf[k_a, vb, 1]
        xbz = x_trial_buf[k_a, vb, 2]
    elif mode == 1:
        bb = 4 * int(j_body_b[j])
        xbx = (
            j_w_b[j, 0] * x_trial_buf[k_a, bb, 0]
            + j_w_b[j, 1] * x_trial_buf[k_a, bb + 1, 0]
            + j_w_b[j, 2] * x_trial_buf[k_a, bb + 2, 0]
            + j_w_b[j, 3] * x_trial_buf[k_a, bb + 3, 0]
        )
        xby = (
            j_w_b[j, 0] * x_trial_buf[k_a, bb, 1]
            + j_w_b[j, 1] * x_trial_buf[k_a, bb + 1, 1]
            + j_w_b[j, 2] * x_trial_buf[k_a, bb + 2, 1]
            + j_w_b[j, 3] * x_trial_buf[k_a, bb + 3, 1]
        )
        xbz = (
            j_w_b[j, 0] * x_trial_buf[k_a, bb, 2]
            + j_w_b[j, 1] * x_trial_buf[k_a, bb + 1, 2]
            + j_w_b[j, 2] * x_trial_buf[k_a, bb + 2, 2]
            + j_w_b[j, 3] * x_trial_buf[k_a, bb + 3, 2]
        )
    else:
        xbx = j_world_b[j, 0]
        xby = j_world_b[j, 1]
        xbz = j_world_b[j, 2]
    dx = xax - xbx
    dy = xay - xby
    dz = xaz - xbz
    wp.atomic_add(e_trials_out, k_a, wp.float64(0.5) * j_stiff[j] * (dx * dx + dy * dy + dz * dz))


@wp.kernel
def hoi_armijo_tet_v_kernel(
    x_trial_buf: wp.array3d[wp.float64],
    i64: wp.array2d[wp.float64],
    n_abd: int,
    tet_mass: wp.array[wp.float64],
    inv_dt2: wp.float64,
    gravity: wp.float64,
    e_trials_out: wp.array[wp.float64],
):
    k_a, v = wp.tid()
    gv = n_abd + v
    m = tet_mass[v]
    dx = x_trial_buf[k_a, gv, 0] - i64[gv, 0]
    dy = x_trial_buf[k_a, gv, 1] - i64[gv, 1]
    dz = x_trial_buf[k_a, gv, 2] - i64[gv, 2]
    wp.atomic_add(
        e_trials_out,
        k_a,
        wp.float64(0.5) * m * inv_dt2 * (dx * dx + dy * dy + dz * dz) + m * gravity * x_trial_buf[k_a, gv, 1],
    )


@wp.kernel
def hoi_armijo_tet_snh_kernel(
    x_trial_buf: wp.array3d[wp.float64],
    n_abd: int,
    tets: wp.array2d[wp.int32],
    dm_inv: wp.array3d[wp.float64],
    tet_vol: wp.array[wp.float64],
    tet_mu: wp.array[wp.float64],
    tet_lam: wp.array[wp.float64],
    e_trials_out: wp.array[wp.float64],
):
    k_a, t = wp.tid()
    vi = n_abd + int(tets[t, 0])
    vj = n_abd + int(tets[t, 1])
    vk = n_abd + int(tets[t, 2])
    vl = n_abd + int(tets[t, 3])
    ds00 = x_trial_buf[k_a, vj, 0] - x_trial_buf[k_a, vi, 0]
    ds10 = x_trial_buf[k_a, vj, 1] - x_trial_buf[k_a, vi, 1]
    ds20 = x_trial_buf[k_a, vj, 2] - x_trial_buf[k_a, vi, 2]
    ds01 = x_trial_buf[k_a, vk, 0] - x_trial_buf[k_a, vi, 0]
    ds11 = x_trial_buf[k_a, vk, 1] - x_trial_buf[k_a, vi, 1]
    ds21 = x_trial_buf[k_a, vk, 2] - x_trial_buf[k_a, vi, 2]
    ds02 = x_trial_buf[k_a, vl, 0] - x_trial_buf[k_a, vi, 0]
    ds12 = x_trial_buf[k_a, vl, 1] - x_trial_buf[k_a, vi, 1]
    ds22 = x_trial_buf[k_a, vl, 2] - x_trial_buf[k_a, vi, 2]
    f00 = ds00 * dm_inv[t, 0, 0] + ds01 * dm_inv[t, 1, 0] + ds02 * dm_inv[t, 2, 0]
    f10 = ds10 * dm_inv[t, 0, 0] + ds11 * dm_inv[t, 1, 0] + ds12 * dm_inv[t, 2, 0]
    f20 = ds20 * dm_inv[t, 0, 0] + ds21 * dm_inv[t, 1, 0] + ds22 * dm_inv[t, 2, 0]
    f01 = ds00 * dm_inv[t, 0, 1] + ds01 * dm_inv[t, 1, 1] + ds02 * dm_inv[t, 2, 1]
    f11 = ds10 * dm_inv[t, 0, 1] + ds11 * dm_inv[t, 1, 1] + ds12 * dm_inv[t, 2, 1]
    f21 = ds20 * dm_inv[t, 0, 1] + ds21 * dm_inv[t, 1, 1] + ds22 * dm_inv[t, 2, 1]
    f02 = ds00 * dm_inv[t, 0, 2] + ds01 * dm_inv[t, 1, 2] + ds02 * dm_inv[t, 2, 2]
    f12 = ds10 * dm_inv[t, 0, 2] + ds11 * dm_inv[t, 1, 2] + ds12 * dm_inv[t, 2, 2]
    f22 = ds20 * dm_inv[t, 0, 2] + ds21 * dm_inv[t, 1, 2] + ds22 * dm_inv[t, 2, 2]
    det_f = (
        f00 * (f11 * f22 - f21 * f12)
        + f10 * (f21 * f02 - f01 * f22)
        + f20 * (f01 * f12 - f11 * f02)
    )
    mu = tet_mu[t]
    lam = tet_lam[t]
    stretch = det_f - (wp.float64(1.0) + mu / lam)
    inv_c = (
        f00 * f00 + f10 * f10 + f20 * f20
        + f01 * f01 + f11 * f11 + f21 * f21
        + f02 * f02 + f12 * f12 + f22 * f22
    )
    e_t = tet_vol[t] * (
        wp.float64(0.5) * mu * (inv_c - wp.float64(3.0))
        + wp.float64(0.5) * lam * stretch * stretch
        - wp.float64(0.5) * mu * mu / lam
    )
    wp.atomic_add(e_trials_out, k_a, e_t)


@wp.kernel
def hoi_armijo_ws_kernel(
    x_trial_buf: wp.array3d[wp.float64],
    a_trial_buf: wp.array4d[wp.float64],
    c64: wp.array2d[wp.float64],
    a_prev: wp.array3d[wp.float64],
    targets: wp.array[wp.float64],
    dt: wp.float64,
    ws_bid: wp.array[wp.int32],
    ws_slice: wp.array[wp.int32],
    ws_kp_pos: wp.array[wp.float64],
    ws_kd_pos: wp.array[wp.float64],
    ws_f_max: wp.array[wp.float64],
    ws_kp_rot: wp.array[wp.float64],
    ws_kd_rot: wp.array[wp.float64],
    ws_tau_max: wp.array[wp.float64],
    ws_has_tilt: wp.array[wp.int32],
    ws_cos_lim: wp.array[wp.float64],
    ws_margin_cos: wp.array[wp.float64],
    ws_k_tilt: wp.array[wp.float64],
    ws_u_loc: wp.array2d[wp.float64],
    ws_u_wref: wp.array2d[wp.float64],
    e_trials_out: wp.array[wp.float64],
):
    k_a, idx = wp.tid()
    bid = int(ws_bid[idx])
    sl = int(ws_slice[idx])
    base = 4 * bid
    ex = x_trial_buf[k_a, base, 0] - targets[sl + 0]
    ey = x_trial_buf[k_a, base, 1] - targets[sl + 1]
    ez = x_trial_buf[k_a, base, 2] - targets[sl + 2]
    dx_p = x_trial_buf[k_a, base, 0] - c64[base, 0]
    dy_p = x_trial_buf[k_a, base, 1] - c64[base, 1]
    dz_p = x_trial_buf[k_a, base, 2] - c64[base, 2]
    e_w = wp.float64(0.5) * (ws_kd_pos[idx] / dt) * (dx_p * dx_p + dy_p * dy_p + dz_p * dz_p)
    kp_p = ws_kp_pos[idx]
    f_max = ws_f_max[idx]
    if kp_p > wp.float64(0.0) and f_max > wp.float64(0.0):
        dp = f_max / kp_p
        e_w = e_w + f_max * dp * (wp.sqrt(wp.float64(1.0) + (ex * ex + ey * ey + ez * ez) / (dp * dp)) - wp.float64(1.0))
    rho2 = wp.float64(0.0)
    dr2 = wp.float64(0.0)
    for r in range(3):
        for c in range(3):
            er = a_trial_buf[k_a, bid, r, c] - targets[sl + 3 + r * 3 + c]
            da = a_trial_buf[k_a, bid, r, c] - a_prev[bid, r, c]
            rho2 = rho2 + er * er
            dr2 = dr2 + da * da
    kp_r = ws_kp_rot[idx]
    tau_max = ws_tau_max[idx]
    if kp_r > wp.float64(0.0) and tau_max > wp.float64(0.0):
        sqrt2 = wp.sqrt(wp.float64(2.0))
        dr = sqrt2 * tau_max / kp_r
        e_w = e_w + tau_max * (dr / sqrt2) * (wp.sqrt(wp.float64(1.0) + rho2 / (dr * dr)) - wp.float64(1.0))
    e_w = e_w + wp.float64(0.25) * (ws_kd_rot[idx] / dt) * dr2
    if ws_has_tilt[idx] != 0 and ws_k_tilt[idx] > wp.float64(0.0):
        ulx = ws_u_loc[idx, 0]
        uly = ws_u_loc[idx, 1]
        ulz = ws_u_loc[idx, 2]
        aux = a_trial_buf[k_a, bid, 0, 0] * ulx + a_trial_buf[k_a, bid, 0, 1] * uly + a_trial_buf[k_a, bid, 0, 2] * ulz
        auy = a_trial_buf[k_a, bid, 1, 0] * ulx + a_trial_buf[k_a, bid, 1, 1] * uly + a_trial_buf[k_a, bid, 1, 2] * ulz
        auz = a_trial_buf[k_a, bid, 2, 0] * ulx + a_trial_buf[k_a, bid, 2, 1] * uly + a_trial_buf[k_a, bid, 2, 2] * ulz
        au_n = wp.max(wp.sqrt(aux * aux + auy * auy + auz * auz), wp.float64(1.0e-12))
        cos_th = (aux * ws_u_wref[idx, 0] + auy * ws_u_wref[idx, 1] + auz * ws_u_wref[idx, 2]) / au_n
        el, _ll, _kl = _wp_ipc_val_load_k_f64(
            cos_th - ws_cos_lim[idx], ws_margin_cos[idx], ws_k_tilt[idx], wp.float64(1.0e-2)
        )
        e_w = e_w + el
    wp.atomic_add(e_trials_out, k_a, e_w)


@wp.kernel
def hoi_armijo_contacts_ab_kernel(
    x_trial_buf: wp.array3d[wp.float64],
    a_trial_buf: wp.array4d[wp.float64],
    ainv_trial_buf: wp.array4d[wp.float64],
    c64: wp.array2d[wp.float64],
    half_ext: wp.array2d[wp.float64],
    ab_src_b: wp.array[wp.int32],
    ab_dst_b: wp.array[wp.int32],
    ab_w_src: wp.array2d[wp.float64],
    ab_area_w: wp.array[wp.float64],
    lag_ab_n: wp.array2d[wp.float64],
    lag_ab_fload: wp.array[wp.float64],
    lag_ab_p_cp: wp.array2d[wp.float64],
    lag_ab_p_dst_prev: wp.array2d[wp.float64],
    d_hat: wp.float64,
    contact_k: wp.float64,
    barrier_eps: wp.float64,
    eps_f: wp.float64,
    e_trials_out: wp.array[wp.float64],
):
    k_a, m = wp.tid()
    bs = 4 * int(ab_src_b[m])
    db = int(ab_dst_b[m])
    bd = 4 * db
    ws0 = ab_w_src[m, 0]
    ws1 = ab_w_src[m, 1]
    ws2 = ab_w_src[m, 2]
    ws3 = ab_w_src[m, 3]
    px = ws0 * x_trial_buf[k_a, bs, 0] + ws1 * x_trial_buf[k_a, bs + 1, 0] + ws2 * x_trial_buf[k_a, bs + 2, 0] + ws3 * x_trial_buf[k_a, bs + 3, 0]
    py = ws0 * x_trial_buf[k_a, bs, 1] + ws1 * x_trial_buf[k_a, bs + 1, 1] + ws2 * x_trial_buf[k_a, bs + 2, 1] + ws3 * x_trial_buf[k_a, bs + 3, 1]
    pz = ws0 * x_trial_buf[k_a, bs, 2] + ws1 * x_trial_buf[k_a, bs + 1, 2] + ws2 * x_trial_buf[k_a, bs + 2, 2] + ws3 * x_trial_buf[k_a, bs + 3, 2]
    sd = _wp_obb_sd_only_f64(
        px, py, pz, x_trial_buf[k_a, bd, 0], x_trial_buf[k_a, bd, 1], x_trial_buf[k_a, bd, 2],
        ainv_trial_buf[k_a, db, 0, 0], ainv_trial_buf[k_a, db, 0, 1], ainv_trial_buf[k_a, db, 0, 2],
        ainv_trial_buf[k_a, db, 1, 0], ainv_trial_buf[k_a, db, 1, 1], ainv_trial_buf[k_a, db, 1, 2],
        ainv_trial_buf[k_a, db, 2, 0], ainv_trial_buf[k_a, db, 2, 1], ainv_trial_buf[k_a, db, 2, 2],
        half_ext[db, 0], half_ext[db, 1], half_ext[db, 2],
    )
    e_c = wp.float64(0.0)
    if sd < d_hat:
        bv, _ld, _kn = _wp_ipc_val_load_k_f64(sd, d_hat, contact_k, barrier_eps)
        e_c = e_c + ab_area_w[m] * bv
    fl = lag_ab_fload[m]
    if fl > wp.float64(0.0) and eps_f > wp.float64(0.0):
        px_p = ws0 * c64[bs, 0] + ws1 * c64[bs + 1, 0] + ws2 * c64[bs + 2, 0] + ws3 * c64[bs + 3, 0]
        py_p = ws0 * c64[bs, 1] + ws1 * c64[bs + 1, 1] + ws2 * c64[bs + 2, 1] + ws3 * c64[bs + 3, 1]
        pz_p = ws0 * c64[bs, 2] + ws1 * c64[bs + 1, 2] + ws2 * c64[bs + 2, 2] + ws3 * c64[bs + 3, 2]
        cpx = lag_ab_p_cp[m, 0]
        cpy = lag_ab_p_cp[m, 1]
        cpz = lag_ab_p_cp[m, 2]
        pdcx = x_trial_buf[k_a, bd, 0] + a_trial_buf[k_a, db, 0, 0] * cpx + a_trial_buf[k_a, db, 0, 1] * cpy + a_trial_buf[k_a, db, 0, 2] * cpz
        pdcy = x_trial_buf[k_a, bd, 1] + a_trial_buf[k_a, db, 1, 0] * cpx + a_trial_buf[k_a, db, 1, 1] * cpy + a_trial_buf[k_a, db, 1, 2] * cpz
        pdcz = x_trial_buf[k_a, bd, 2] + a_trial_buf[k_a, db, 2, 0] * cpx + a_trial_buf[k_a, db, 2, 1] * cpy + a_trial_buf[k_a, db, 2, 2] * cpz
        rx = (px - px_p) - (pdcx - lag_ab_p_dst_prev[m, 0])
        ry = (py - py_p) - (pdcy - lag_ab_p_dst_prev[m, 1])
        rz = (pz - pz_p) - (pdcz - lag_ab_p_dst_prev[m, 2])
        e_c = e_c + _wp_friction_val_only_f64(
            rx, ry, rz, lag_ab_n[m, 0], lag_ab_n[m, 1], lag_ab_n[m, 2], fl, eps_f
        )
    if e_c != wp.float64(0.0):
        wp.atomic_add(e_trials_out, k_a, e_c)


@wp.kernel
def hoi_armijo_contacts_tb_kernel(
    x_trial_buf: wp.array3d[wp.float64],
    a_trial_buf: wp.array4d[wp.float64],
    ainv_trial_buf: wp.array4d[wp.float64],
    c64: wp.array2d[wp.float64],
    half_ext: wp.array2d[wp.float64],
    n_abd: int,
    tb_vid: wp.array[wp.int32],
    tb_dst_b: wp.array[wp.int32],
    tb_area_w: wp.array[wp.float64],
    lag_tb_n: wp.array2d[wp.float64],
    lag_tb_fload: wp.array[wp.float64],
    lag_tb_p_cp: wp.array2d[wp.float64],
    lag_tb_p_dst_prev: wp.array2d[wp.float64],
    d_hat: wp.float64,
    contact_k: wp.float64,
    barrier_eps: wp.float64,
    eps_f: wp.float64,
    e_trials_out: wp.array[wp.float64],
):
    k_a, m = wp.tid()
    gv = n_abd + int(tb_vid[m])
    db = int(tb_dst_b[m])
    bd = 4 * db
    px = x_trial_buf[k_a, gv, 0]
    py = x_trial_buf[k_a, gv, 1]
    pz = x_trial_buf[k_a, gv, 2]
    sd = _wp_obb_sd_only_f64(
        px, py, pz, x_trial_buf[k_a, bd, 0], x_trial_buf[k_a, bd, 1], x_trial_buf[k_a, bd, 2],
        ainv_trial_buf[k_a, db, 0, 0], ainv_trial_buf[k_a, db, 0, 1], ainv_trial_buf[k_a, db, 0, 2],
        ainv_trial_buf[k_a, db, 1, 0], ainv_trial_buf[k_a, db, 1, 1], ainv_trial_buf[k_a, db, 1, 2],
        ainv_trial_buf[k_a, db, 2, 0], ainv_trial_buf[k_a, db, 2, 1], ainv_trial_buf[k_a, db, 2, 2],
        half_ext[db, 0], half_ext[db, 1], half_ext[db, 2],
    )
    e_c = wp.float64(0.0)
    if sd < d_hat:
        bv, _ld, _kn = _wp_ipc_val_load_k_f64(sd, d_hat, contact_k, barrier_eps)
        e_c = e_c + tb_area_w[m] * bv
    fl = lag_tb_fload[m]
    if fl > wp.float64(0.0) and eps_f > wp.float64(0.0):
        cpx = lag_tb_p_cp[m, 0]
        cpy = lag_tb_p_cp[m, 1]
        cpz = lag_tb_p_cp[m, 2]
        pdcx = x_trial_buf[k_a, bd, 0] + a_trial_buf[k_a, db, 0, 0] * cpx + a_trial_buf[k_a, db, 0, 1] * cpy + a_trial_buf[k_a, db, 0, 2] * cpz
        pdcy = x_trial_buf[k_a, bd, 1] + a_trial_buf[k_a, db, 1, 0] * cpx + a_trial_buf[k_a, db, 1, 1] * cpy + a_trial_buf[k_a, db, 1, 2] * cpz
        pdcz = x_trial_buf[k_a, bd, 2] + a_trial_buf[k_a, db, 2, 0] * cpx + a_trial_buf[k_a, db, 2, 1] * cpy + a_trial_buf[k_a, db, 2, 2] * cpz
        rx = (px - c64[gv, 0]) - (pdcx - lag_tb_p_dst_prev[m, 0])
        ry = (py - c64[gv, 1]) - (pdcy - lag_tb_p_dst_prev[m, 1])
        rz = (pz - c64[gv, 2]) - (pdcz - lag_tb_p_dst_prev[m, 2])
        e_c = e_c + _wp_friction_val_only_f64(
            rx, ry, rz, lag_tb_n[m, 0], lag_tb_n[m, 1], lag_tb_n[m, 2], fl, eps_f
        )
    if e_c != wp.float64(0.0):
        wp.atomic_add(e_trials_out, k_a, e_c)


@wp.kernel
def hoi_armijo_contacts_tbl_kernel(
    x_trial_buf: wp.array3d[wp.float64],
    c64: wp.array2d[wp.float64],
    tbl_bid: wp.array[wp.int32],
    tbl_w_src: wp.array2d[wp.float64],
    tbl_area_w: wp.array[wp.float64],
    lag_tbl_fload: wp.array[wp.float64],
    table_y: wp.float64,
    d_hat: wp.float64,
    contact_k: wp.float64,
    barrier_eps: wp.float64,
    eps_f: wp.float64,
    e_trials_out: wp.array[wp.float64],
):
    k_a, m = wp.tid()
    bs = 4 * int(tbl_bid[m])
    ws0 = tbl_w_src[m, 0]
    ws1 = tbl_w_src[m, 1]
    ws2 = tbl_w_src[m, 2]
    ws3 = tbl_w_src[m, 3]
    py = ws0 * x_trial_buf[k_a, bs, 1] + ws1 * x_trial_buf[k_a, bs + 1, 1] + ws2 * x_trial_buf[k_a, bs + 2, 1] + ws3 * x_trial_buf[k_a, bs + 3, 1]
    sd = py - table_y
    e_c = wp.float64(0.0)
    if sd < d_hat:
        bv, _ld, _kn = _wp_ipc_val_load_k_f64(sd, d_hat, contact_k, barrier_eps)
        e_c = e_c + tbl_area_w[m] * bv
    fl = lag_tbl_fload[m]
    if fl > wp.float64(0.0) and eps_f > wp.float64(0.0):
        px = ws0 * x_trial_buf[k_a, bs, 0] + ws1 * x_trial_buf[k_a, bs + 1, 0] + ws2 * x_trial_buf[k_a, bs + 2, 0] + ws3 * x_trial_buf[k_a, bs + 3, 0]
        pz = ws0 * x_trial_buf[k_a, bs, 2] + ws1 * x_trial_buf[k_a, bs + 1, 2] + ws2 * x_trial_buf[k_a, bs + 2, 2] + ws3 * x_trial_buf[k_a, bs + 3, 2]
        px_p = ws0 * c64[bs, 0] + ws1 * c64[bs + 1, 0] + ws2 * c64[bs + 2, 0] + ws3 * c64[bs + 3, 0]
        py_p = ws0 * c64[bs, 1] + ws1 * c64[bs + 1, 1] + ws2 * c64[bs + 2, 1] + ws3 * c64[bs + 3, 1]
        pz_p = ws0 * c64[bs, 2] + ws1 * c64[bs + 1, 2] + ws2 * c64[bs + 2, 2] + ws3 * c64[bs + 3, 2]
        e_c = e_c + _wp_friction_val_only_f64(
            px - px_p, py - py_p, pz - pz_p, wp.float64(0.0), wp.float64(1.0), wp.float64(0.0), fl, eps_f
        )
    if e_c != wp.float64(0.0):
        wp.atomic_add(e_trials_out, k_a, e_c)


@wp.kernel
def hoi_armijo_contacts_wall_kernel(
    x_trial_buf: wp.array3d[wp.float64],
    c64: wp.array2d[wp.float64],
    wall_bid: wp.array[wp.int32],
    wall_w_src: wp.array2d[wp.float64],
    wall_area_w: wp.array[wp.float64],
    wall_c: wp.array2d[wp.float64],
    wall_rinv: wp.array3d[wp.float64],
    wall_h: wp.array2d[wp.float64],
    lag_wall_n: wp.array2d[wp.float64],
    lag_wall_fload: wp.array[wp.float64],
    d_hat: wp.float64,
    contact_k: wp.float64,
    barrier_eps: wp.float64,
    eps_f: wp.float64,
    e_trials_out: wp.array[wp.float64],
):
    k_a, m = wp.tid()
    bs = 4 * int(wall_bid[m])
    ws0 = wall_w_src[m, 0]
    ws1 = wall_w_src[m, 1]
    ws2 = wall_w_src[m, 2]
    ws3 = wall_w_src[m, 3]
    px = ws0 * x_trial_buf[k_a, bs, 0] + ws1 * x_trial_buf[k_a, bs + 1, 0] + ws2 * x_trial_buf[k_a, bs + 2, 0] + ws3 * x_trial_buf[k_a, bs + 3, 0]
    py = ws0 * x_trial_buf[k_a, bs, 1] + ws1 * x_trial_buf[k_a, bs + 1, 1] + ws2 * x_trial_buf[k_a, bs + 2, 1] + ws3 * x_trial_buf[k_a, bs + 3, 1]
    pz = ws0 * x_trial_buf[k_a, bs, 2] + ws1 * x_trial_buf[k_a, bs + 1, 2] + ws2 * x_trial_buf[k_a, bs + 2, 2] + ws3 * x_trial_buf[k_a, bs + 3, 2]
    sd = _wp_obb_sd_only_f64(
        px, py, pz, wall_c[m, 0], wall_c[m, 1], wall_c[m, 2],
        wall_rinv[m, 0, 0], wall_rinv[m, 0, 1], wall_rinv[m, 0, 2],
        wall_rinv[m, 1, 0], wall_rinv[m, 1, 1], wall_rinv[m, 1, 2],
        wall_rinv[m, 2, 0], wall_rinv[m, 2, 1], wall_rinv[m, 2, 2],
        wall_h[m, 0], wall_h[m, 1], wall_h[m, 2],
    )
    e_c = wp.float64(0.0)
    if sd < d_hat:
        bv, _ld, _kn = _wp_ipc_val_load_k_f64(sd, d_hat, contact_k, barrier_eps)
        e_c = e_c + wall_area_w[m] * bv
    fl = lag_wall_fload[m]
    if fl > wp.float64(0.0) and eps_f > wp.float64(0.0):
        px_p = ws0 * c64[bs, 0] + ws1 * c64[bs + 1, 0] + ws2 * c64[bs + 2, 0] + ws3 * c64[bs + 3, 0]
        py_p = ws0 * c64[bs, 1] + ws1 * c64[bs + 1, 1] + ws2 * c64[bs + 2, 1] + ws3 * c64[bs + 3, 1]
        pz_p = ws0 * c64[bs, 2] + ws1 * c64[bs + 1, 2] + ws2 * c64[bs + 2, 2] + ws3 * c64[bs + 3, 2]
        e_c = e_c + _wp_friction_val_only_f64(
            px - px_p, py - py_p, pz - pz_p, lag_wall_n[m, 0], lag_wall_n[m, 1], lag_wall_n[m, 2], fl, eps_f
        )
    if e_c != wp.float64(0.0):
        wp.atomic_add(e_trials_out, k_a, e_c)


@wp.kernel
def hoi_armijo_select_update_kernel(
    cand32: wp.array2d[wp.float32],
    x_dat32: wp.array2d[wp.float32],
    p_safe64: wp.array2d[wp.float64],
    e_before_arr: wp.array[wp.float64],
    slope_arr: wp.array[wp.float64],
    e_trials: wp.array[wp.float64],
    alphas: wp.array[wp.float64],
    n_trials: int,
    n_nodes: int,
    use_ls: int,
    cand_next32: wp.array2d[wp.float32],
    last_upd32: wp.array3d[wp.float32],
):
    """Exact on-device Armijo selection matching eval_hoi.py lines 357-382 with ZERO host syncs."""
    e_before = e_before_arr[0]
    slope = slope_arr[0]
    e_after = e_trials[0]
    tol = wp.float64(1.0e-10) * wp.max(wp.abs(e_before), wp.float64(1.0))

    # choice: -1 => keep cand (reject); 0 => x_dat (alpha=1); k>=1 => cand + alpha[k]*p_safe
    choice = int(0)
    if use_ls != 0 and wp.isfinite(e_before):
        if slope < wp.float64(0.0) and ((not wp.isfinite(e_after)) or (e_after > e_before + wp.float64(1.0e-4) * slope + tol)):
            accepted = int(0)
            for k in range(1, n_trials):
                et = e_trials[k]
                if wp.isfinite(et) and et <= e_before + wp.float64(1.0e-4) * alphas[k] * slope + tol:
                    choice = k
                    accepted = int(1)
                    break
            if accepted == 0 and ((not wp.isfinite(e_after)) or (e_after > e_before)):
                choice = int(-1)

    for i in range(n_nodes):
        c0 = cand32[i, 0]
        c1 = cand32[i, 1]
        c2 = cand32[i, 2]
        n0 = c0
        n1 = c1
        n2 = c2
        if choice == 0:
            n0 = x_dat32[i, 0]
            n1 = x_dat32[i, 1]
            n2 = x_dat32[i, 2]
        elif choice > 0:
            a_sel = alphas[choice]
            n0 = wp.float32(wp.float64(c0) + a_sel * p_safe64[i, 0])
            n1 = wp.float32(wp.float64(c1) + a_sel * p_safe64[i, 1])
            n2 = wp.float32(wp.float64(c2) + a_sel * p_safe64[i, 2])
        cand_next32[i, 0] = n0
        cand_next32[i, 1] = n1
        cand_next32[i, 2] = n2
        last_upd32[0, i, 0] = n0 - c0
        last_upd32[0, i, 1] = n1 - c1
        last_upd32[0, i, 2] = n2 - c2


# ==============================================================================================
# HOIFusedPhysicsEngine: Static-Buffer Zero-Sync Engine for HOIBenchProblem
# ==============================================================================================


class HOIFusedPhysicsEngine:
    """Zero-host-sync, CUDA-graph-capturable fused float64 Warp engine for ``HOIBenchProblem``.

    Pre-packs all static scene geometry once and executes:
      1. ``eval_and_pack_into``: single-pass analytic energy + gradient + SPD block Hessian6 +
         fixed-slot ``DynamicContactPack`` + cached lagged friction state.
      2. ``project_dat_only``: zero-sync DAT projection (for initial candidate).
      3. ``project_dat_and_armijo``: zero-sync DAT projection + 7-alpha parallel fixed-lag Armijo
         energy evaluation + on-device candidate & history update.
    """

    def __init__(self, problem: Any, *, max_ls_steps: int = 6) -> None:
        from ..physics.abd import BallJoint
        from ..physics.abd.math import node_weights

        wp.init()
        self.problem = problem
        self.device = problem.device
        self.n_nodes = int(problem.num_nodes)
        self.n_bodies = int(problem.n_bodies)
        self.n_abd = int(problem.n_abd)
        self.n_tet = int(problem.n_tet)
        self.dt = float(problem.dt)
        self.inv_dt2 = 1.0 / (self.dt * self.dt)
        self.gravity = float(problem.abd.gravity) if isinstance(problem.abd.gravity, (int, float)) else 9.81
        self.d_hat = float(problem.d_hat)
        self.contact_k = float(problem.contact_k)
        self.barrier_eps = float(problem.barrier_eps)
        self.eps_f = float(problem.friction_eps) * self.dt
        self.dat_gamma = float(problem.dat_gamma)
        self.table_y = 0.0 if problem.table_y is None else float(problem.table_y)
        self.table_mu = float(problem.table_friction)
        self.max_ls_steps = int(max_ls_steps)
        self.n_trials = 1 + self.max_ls_steps

        dev = self.device
        self.lengths = problem.abd.lengths.detach().to(device=dev, dtype=torch.float64).contiguous()
        self.masses = problem.abd.masses.detach().to(device=dev, dtype=torch.float64).contiguous()
        self.kappa_vol = (problem.abd.kappa * problem.abd.volumes).detach().to(device=dev, dtype=torch.float64).contiguous()
        self.half_ext = problem.body_half_extents.detach().to(device=dev, dtype=torch.float64).contiguous()
        self.mass_mat = problem.abd.mass_matrix.detach().to(device=dev, dtype=torch.float64).contiguous()
        self.pinned_u8 = problem.pinned.detach().to(device=dev, dtype=torch.uint8).contiguous()

        # Precompute per-body sample node weights (M_b, 4) once
        body_w4: list[torch.Tensor] = []
        for b in range(self.n_bodies):
            loc = problem.body_samples_local[b].to(device=dev, dtype=torch.float64)
            w4 = node_weights(loc, self.lengths[b : b + 1].expand(len(loc)))
            body_w4.append(w4.contiguous())

        # Pack BallJoints
        j_ba: list[int] = []
        j_wa: list[torch.Tensor] = []
        j_mb: list[int] = []
        j_bb: list[int] = []
        j_wb: list[torch.Tensor] = []
        j_vb: list[int] = []
        j_wld: list[torch.Tensor] = []
        j_st: list[float] = []
        for jnt in problem.abd.joints:
            if not isinstance(jnt, BallJoint):
                raise NotImplementedError("HOIFusedPhysicsEngine currently supports BallJoint only")
            ba_t = jnt.body_a.to(device=dev, dtype=torch.long)
            la_t = jnt.local_a.to(device=dev, dtype=torch.float64)
            wa_t = node_weights(la_t, self.lengths[ba_t])
            st_t = jnt.stiffness.to(device=dev, dtype=torch.float64).expand(len(ba_t))
            for k in range(len(ba_t)):
                j_ba.append(int(ba_t[k].item()))
                j_wa.append(wa_t[k])
                j_st.append(float(st_t[k].item()))
                if jnt.mode_b == "vertex" and jnt.vertex_b is not None:
                    j_mb.append(2)
                    j_bb.append(0)
                    j_wb.append(torch.zeros(4, dtype=torch.float64, device=dev))
                    j_vb.append(int(jnt.vertex_b[k].item()))
                    j_wld.append(torch.zeros(3, dtype=torch.float64, device=dev))
                elif jnt.mode_b == "body" and jnt.body_b is not None and jnt.local_b is not None:
                    bb_id = int(jnt.body_b[k].item())
                    wb_k = node_weights(jnt.local_b[k : k + 1].to(device=dev, dtype=torch.float64), self.lengths[bb_id : bb_id + 1])[0]
                    j_mb.append(1)
                    j_bb.append(bb_id)
                    j_wb.append(wb_k)
                    j_vb.append(0)
                    j_wld.append(torch.zeros(3, dtype=torch.float64, device=dev))
                else:
                    j_mb.append(0)
                    j_bb.append(0)
                    j_wb.append(torch.zeros(4, dtype=torch.float64, device=dev))
                    j_vb.append(0)
                    assert jnt.world_b is not None
                    j_wld.append(jnt.world_b[k].to(device=dev, dtype=torch.float64))

        self.n_joints = len(j_ba)
        n_j_alloc = max(1, self.n_joints)
        self.j_body_a = torch.tensor(j_ba if j_ba else [0], dtype=torch.int32, device=dev)
        self.j_w_a = torch.stack(j_wa, dim=0).contiguous() if j_wa else torch.zeros((n_j_alloc, 4), dtype=torch.float64, device=dev)
        self.j_mode_b = torch.tensor(j_mb if j_mb else [0], dtype=torch.int32, device=dev)
        self.j_body_b = torch.tensor(j_bb if j_bb else [0], dtype=torch.int32, device=dev)
        self.j_w_b = torch.stack(j_wb, dim=0).contiguous() if j_wb else torch.zeros((n_j_alloc, 4), dtype=torch.float64, device=dev)
        self.j_vert_b = torch.tensor(j_vb if j_vb else [0], dtype=torch.int32, device=dev)
        self.j_world_b = torch.stack(j_wld, dim=0).contiguous() if j_wld else torch.zeros((n_j_alloc, 3), dtype=torch.float64, device=dev)
        self.j_stiff = torch.tensor(j_st if j_st else [0.0], dtype=torch.float64, device=dev)

        # Pack Tet mesh
        if problem.tet is not None:
            self.n_tets = int(len(problem.tet.tets))
            self.tet_mass = problem.tet.vertex_mass.detach().to(device=dev, dtype=torch.float64).contiguous()
            self.tets = problem.tet.tets.detach().to(device=dev, dtype=torch.int32).contiguous()
            self.dm_inv = problem.tet.dm_inv.detach().to(device=dev, dtype=torch.float64).contiguous()
            self.tet_vol = problem.tet.volume.detach().to(device=dev, dtype=torch.float64).contiguous()
            self.tet_mu = problem.tet.tet_mu.detach().to(device=dev, dtype=torch.float64).contiguous()
            self.tet_lam = problem.tet.tet_lam.detach().to(device=dev, dtype=torch.float64).contiguous()
        else:
            self.n_tets = 0
            self.tet_mass = torch.zeros(1, dtype=torch.float64, device=dev)
            self.tets = torch.zeros((1, 4), dtype=torch.int32, device=dev)
            self.dm_inv = torch.zeros((1, 3, 3), dtype=torch.float64, device=dev)
            self.tet_vol = torch.zeros(1, dtype=torch.float64, device=dev)
            self.tet_mu = torch.zeros(1, dtype=torch.float64, device=dev)
            self.tet_lam = torch.zeros(1, dtype=torch.float64, device=dev)

        # Pack Wrist Servos
        self.n_ws = len(problem.wrist_servos)
        n_ws_alloc = max(1, self.n_ws)
        if self.n_ws > 0:
            self.ws_bid = torch.tensor([w.body_id for w in problem.wrist_servos], dtype=torch.int32, device=dev)
            self.ws_slice = torch.tensor([w.target_slice for w in problem.wrist_servos], dtype=torch.int32, device=dev)
            self.ws_kp_pos = torch.tensor([w.kp_pos for w in problem.wrist_servos], dtype=torch.float64, device=dev)
            self.ws_kd_pos = torch.tensor([w.kd_pos for w in problem.wrist_servos], dtype=torch.float64, device=dev)
            self.ws_f_max = torch.tensor([w.f_max for w in problem.wrist_servos], dtype=torch.float64, device=dev)
            self.ws_kp_rot = torch.tensor([w.kp_rot for w in problem.wrist_servos], dtype=torch.float64, device=dev)
            self.ws_kd_rot = torch.tensor([w.kd_rot for w in problem.wrist_servos], dtype=torch.float64, device=dev)
            self.ws_tau_max = torch.tensor([w.tau_max for w in problem.wrist_servos], dtype=torch.float64, device=dev)
            self.ws_has_tilt = torch.tensor(
                [1 if (w.tilt_limit_deg is not None and w.k_tilt_limit > 0.0) else 0 for w in problem.wrist_servos],
                dtype=torch.int32,
                device=dev,
            )
            self.ws_cos_lim = torch.tensor(
                [math.cos(math.radians(w.tilt_limit_deg)) if w.tilt_limit_deg is not None else -1.0 for w in problem.wrist_servos],
                dtype=torch.float64,
                device=dev,
            )
            self.ws_margin_cos = torch.tensor(
                [
                    max(
                        1e-3,
                        math.cos(math.radians(max(0.0, w.tilt_limit_deg - w.tilt_margin_deg)))
                        - math.cos(math.radians(w.tilt_limit_deg)),
                    )
                    if w.tilt_limit_deg is not None
                    else 1.0
                    for w in problem.wrist_servos
                ],
                dtype=torch.float64,
                device=dev,
            )
            self.ws_k_tilt = torch.tensor([w.k_tilt_limit for w in problem.wrist_servos], dtype=torch.float64, device=dev)
            self.ws_u_loc = torch.tensor([w.tilt_local_axis for w in problem.wrist_servos], dtype=torch.float64, device=dev)
            self.ws_u_wref = torch.tensor([w.tilt_world_axis for w in problem.wrist_servos], dtype=torch.float64, device=dev)
        else:
            self.ws_bid = torch.zeros(n_ws_alloc, dtype=torch.int32, device=dev)
            self.ws_slice = torch.zeros(n_ws_alloc, dtype=torch.int32, device=dev)
            self.ws_kp_pos = torch.zeros(n_ws_alloc, dtype=torch.float64, device=dev)
            self.ws_kd_pos = torch.zeros(n_ws_alloc, dtype=torch.float64, device=dev)
            self.ws_f_max = torch.zeros(n_ws_alloc, dtype=torch.float64, device=dev)
            self.ws_kp_rot = torch.zeros(n_ws_alloc, dtype=torch.float64, device=dev)
            self.ws_kd_rot = torch.zeros(n_ws_alloc, dtype=torch.float64, device=dev)
            self.ws_tau_max = torch.zeros(n_ws_alloc, dtype=torch.float64, device=dev)
            self.ws_has_tilt = torch.zeros(n_ws_alloc, dtype=torch.int32, device=dev)
            self.ws_cos_lim = torch.zeros(n_ws_alloc, dtype=torch.float64, device=dev)
            self.ws_margin_cos = torch.ones(n_ws_alloc, dtype=torch.float64, device=dev)
            self.ws_k_tilt = torch.zeros(n_ws_alloc, dtype=torch.float64, device=dev)
            self.ws_u_loc = torch.zeros((n_ws_alloc, 3), dtype=torch.float64, device=dev)
            self.ws_u_wref = torch.zeros((n_ws_alloc, 3), dtype=torch.float64, device=dev)

        # Pack ABD <-> ABD directed contacts
        ab_sb, ab_db, ab_ws, ab_aw, ab_mu = [], [], [], [], []
        for cp in problem.body_pair_contacts:
            for sb, db in ((cp.body_a, cp.body_b), (cp.body_b, cp.body_a)):
                w4 = body_w4[sb]
                wa = 0.5 * problem.body_samples_weights[sb].to(device=dev, dtype=torch.float64)
                m = len(wa)
                ab_sb.append(torch.full((m,), sb, dtype=torch.int32, device=dev))
                ab_db.append(torch.full((m,), db, dtype=torch.int32, device=dev))
                ab_ws.append(w4)
                ab_aw.append(wa)
                ab_mu.append(torch.full((m,), float(cp.friction), dtype=torch.float64, device=dev))
        self.m_ab = sum(len(t) for t in ab_sb)
        if self.m_ab > 0:
            self.ab_src_b = torch.cat(ab_sb, dim=0).contiguous()
            self.ab_dst_b = torch.cat(ab_db, dim=0).contiguous()
            self.ab_w_src = torch.cat(ab_ws, dim=0).contiguous()
            self.ab_area_w = torch.cat(ab_aw, dim=0).contiguous()
            self.ab_mu = torch.cat(ab_mu, dim=0).contiguous()
        else:
            self.ab_src_b = torch.zeros(1, dtype=torch.int32, device=dev)
            self.ab_dst_b = torch.zeros(1, dtype=torch.int32, device=dev)
            self.ab_w_src = torch.zeros((1, 4), dtype=torch.float64, device=dev)
            self.ab_area_w = torch.zeros(1, dtype=torch.float64, device=dev)
            self.ab_mu = torch.zeros(1, dtype=torch.float64, device=dev)

        # Pack Tet <-> ABD contacts
        tb_v, tb_db, tb_aw, tb_mu = [], [], [], []
        for vids, w_area, dst_b, mu in problem._tet_contact_tensors:
            m = len(vids)
            tb_v.append(vids.to(device=dev, dtype=torch.int32))
            tb_db.append(torch.full((m,), int(dst_b), dtype=torch.int32, device=dev))
            tb_aw.append(w_area.to(device=dev, dtype=torch.float64))
            tb_mu.append(torch.full((m,), float(mu), dtype=torch.float64, device=dev))
        self.m_tb = sum(len(t) for t in tb_v)
        if self.m_tb > 0:
            self.tb_vid = torch.cat(tb_v, dim=0).contiguous()
            self.tb_dst_b = torch.cat(tb_db, dim=0).contiguous()
            self.tb_area_w = torch.cat(tb_aw, dim=0).contiguous()
            self.tb_mu = torch.cat(tb_mu, dim=0).contiguous()
        else:
            self.tb_vid = torch.zeros(1, dtype=torch.int32, device=dev)
            self.tb_dst_b = torch.zeros(1, dtype=torch.int32, device=dev)
            self.tb_area_w = torch.zeros(1, dtype=torch.float64, device=dev)
            self.tb_mu = torch.zeros(1, dtype=torch.float64, device=dev)

        # Pack Table contacts
        tbl_b, tbl_ws, tbl_aw = [], [], []
        if problem.table_y is not None:
            for bid in problem.table_body_ids:
                w4 = body_w4[bid]
                wa = problem.body_samples_weights[bid].to(device=dev, dtype=torch.float64)
                tbl_b.append(torch.full((len(wa),), int(bid), dtype=torch.int32, device=dev))
                tbl_ws.append(w4)
                tbl_aw.append(wa)
        self.m_tbl = sum(len(t) for t in tbl_b)
        if self.m_tbl > 0:
            self.tbl_bid = torch.cat(tbl_b, dim=0).contiguous()
            self.tbl_w_src = torch.cat(tbl_ws, dim=0).contiguous()
            self.tbl_area_w = torch.cat(tbl_aw, dim=0).contiguous()
        else:
            self.tbl_bid = torch.zeros(1, dtype=torch.int32, device=dev)
            self.tbl_w_src = torch.zeros((1, 4), dtype=torch.float64, device=dev)
            self.tbl_area_w = torch.zeros(1, dtype=torch.float64, device=dev)

        # Pack Static OBB Wall contacts
        wl_b, wl_ws, wl_aw, wl_mu, wl_c, wl_ri, wl_h = [], [], [], [], [], [], []
        for c_w, r_w, h_w, mu_w in problem._static_wall_tensors:
            r_inv = torch.linalg.inv(r_w.to(device=dev, dtype=torch.float64))
            for bid in range(self.n_bodies):
                w4 = body_w4[bid]
                wa = problem.body_samples_weights[bid].to(device=dev, dtype=torch.float64)
                m = len(wa)
                wl_b.append(torch.full((m,), bid, dtype=torch.int32, device=dev))
                wl_ws.append(w4)
                wl_aw.append(wa)
                wl_mu.append(torch.full((m,), float(mu_w), dtype=torch.float64, device=dev))
                wl_c.append(c_w.to(device=dev, dtype=torch.float64).unsqueeze(0).expand(m, 3))
                wl_ri.append(r_inv.unsqueeze(0).expand(m, 3, 3))
                wl_h.append(h_w.to(device=dev, dtype=torch.float64).unsqueeze(0).expand(m, 3))
        self.m_wall = sum(len(t) for t in wl_b)
        if self.m_wall > 0:
            self.wall_bid = torch.cat(wl_b, dim=0).contiguous()
            self.wall_w_src = torch.cat(wl_ws, dim=0).contiguous()
            self.wall_area_w = torch.cat(wl_aw, dim=0).contiguous()
            self.wall_mu = torch.cat(wl_mu, dim=0).contiguous()
            self.wall_c = torch.cat(wl_c, dim=0).contiguous()
            self.wall_rinv = torch.cat(wl_ri, dim=0).contiguous()
            self.wall_h = torch.cat(wl_h, dim=0).contiguous()
        else:
            self.wall_bid = torch.zeros(1, dtype=torch.int32, device=dev)
            self.wall_w_src = torch.zeros((1, 4), dtype=torch.float64, device=dev)
            self.wall_area_w = torch.zeros(1, dtype=torch.float64, device=dev)
            self.wall_mu = torch.zeros(1, dtype=torch.float64, device=dev)
            self.wall_c = torch.zeros((1, 3), dtype=torch.float64, device=dev)
            self.wall_rinv = torch.zeros((1, 3, 3), dtype=torch.float64, device=dev)
            self.wall_h = torch.zeros((1, 3), dtype=torch.float64, device=dev)

        # Static pre-allocated I/O, contact-pack, lag-cache, and scratch buffers (ZERO per-step allocs!)
        self.m_st = self.m_ab + self.m_tb
        m_st_alloc = max(1, self.m_st)
        b_alloc = max(1, self.n_bodies)
        self.a_cur = torch.zeros((b_alloc, 3, 3), dtype=torch.float64, device=dev)
        self.a_inv_cur = torch.zeros((b_alloc, 3, 3), dtype=torch.float64, device=dev)
        self.a_prev = torch.zeros((b_alloc, 3, 3), dtype=torch.float64, device=dev)

        self.x64_buf = torch.zeros((self.n_nodes, 3), dtype=torch.float64, device=dev)
        self.i64_buf = torch.zeros((self.n_nodes, 3), dtype=torch.float64, device=dev)
        self.c64_buf = torch.zeros((self.n_nodes, 3), dtype=torch.float64, device=dev)
        self.energy64 = torch.zeros((1,), dtype=torch.float64, device=dev)
        self.grad64 = torch.zeros((self.n_nodes, 3), dtype=torch.float64, device=dev)
        self.hess6_64 = torch.zeros((self.n_nodes, 6), dtype=torch.float64, device=dev)
        self.grad32 = torch.zeros((self.n_nodes, 3), dtype=torch.float32, device=dev)
        self.hess6_32 = torch.zeros((self.n_nodes, 6), dtype=torch.float32, device=dev)

        self.abd_h12 = torch.zeros((b_alloc, 12, 12), dtype=torch.float64, device=dev)
        four = torch.arange(4, device=dev, dtype=torch.long)
        self.abd_nidx = (
            torch.arange(self.n_bodies, device=dev, dtype=torch.long)[:, None] * 4 + four[None, :]
            if self.n_bodies > 0
            else None
        )
        self.st_nodes = torch.zeros((m_st_alloc, 8), dtype=torch.long, device=dev)
        self.st_weights = torch.zeros((m_st_alloc, 8), dtype=torch.float64, device=dev)
        self.st_k33 = torch.zeros((m_st_alloc, 3, 3), dtype=torch.float64, device=dev)
        self.st_valid_u8 = torch.zeros((m_st_alloc,), dtype=torch.uint8, device=dev)

        # Lagged friction cache buffers
        m_ab_a = max(1, self.m_ab)
        m_tb_a = max(1, self.m_tb)
        m_tbl_a = max(1, self.m_tbl)
        m_wl_a = max(1, self.m_wall)
        self.lag_ab_n = torch.zeros((m_ab_a, 3), dtype=torch.float64, device=dev)
        self.lag_ab_fload = torch.zeros((m_ab_a,), dtype=torch.float64, device=dev)
        self.lag_ab_p_cp = torch.zeros((m_ab_a, 3), dtype=torch.float64, device=dev)
        self.lag_ab_p_dst_prev = torch.zeros((m_ab_a, 3), dtype=torch.float64, device=dev)
        self.lag_tb_n = torch.zeros((m_tb_a, 3), dtype=torch.float64, device=dev)
        self.lag_tb_fload = torch.zeros((m_tb_a,), dtype=torch.float64, device=dev)
        self.lag_tb_p_cp = torch.zeros((m_tb_a, 3), dtype=torch.float64, device=dev)
        self.lag_tb_p_dst_prev = torch.zeros((m_tb_a, 3), dtype=torch.float64, device=dev)
        self.lag_tbl_fload = torch.zeros((m_tbl_a,), dtype=torch.float64, device=dev)
        self.lag_wall_n = torch.zeros((m_wl_a, 3), dtype=torch.float64, device=dev)
        self.lag_wall_fload = torch.zeros((m_wl_a,), dtype=torch.float64, device=dev)

        # DAT & Armijo scratch buffers
        self.dat_x_try = torch.zeros((self.n_nodes, 3), dtype=torch.float64, device=dev)
        self.dat_dx = torch.zeros((self.n_nodes, 3), dtype=torch.float64, device=dev)
        self.dat_dx_slide = torch.zeros((self.n_nodes, 3), dtype=torch.float64, device=dev)
        self.dat_body_normals = torch.zeros((b_alloc, 3), dtype=torch.float64, device=dev)
        self.dat_a_inv_tmp = torch.zeros((b_alloc, 3, 3), dtype=torch.float64, device=dev)
        self.dat_state = torch.zeros((2,), dtype=torch.float64, device=dev)
        self.dat_m_tot = self.m_ab + self.m_tb + self.m_tbl + self.m_wall
        self.dat_x3 = torch.zeros((3, self.n_nodes, 3), dtype=torch.float64, device=dev)
        self.dat_ainv3 = torch.zeros((3, b_alloc, 3, 3), dtype=torch.float64, device=dev)
        self.dat_sd3 = torch.full((3, max(self.dat_m_tot, 1)), 1.0e30, dtype=torch.float64, device=dev)
        self.dat_tet_bad_u8 = torch.zeros((3,), dtype=torch.uint8, device=dev)
        self.x_dat32 = torch.zeros((self.n_nodes, 3), dtype=torch.float32, device=dev)
        self.p_safe64 = torch.zeros((self.n_nodes, 3), dtype=torch.float64, device=dev)
        self.slope64 = torch.zeros((1,), dtype=torch.float64, device=dev)

        self.alphas = torch.tensor(
            [0.5**k for k in range(self.n_trials)], dtype=torch.float64, device=dev
        )
        self.x_trial_buf = torch.zeros((self.n_trials, self.n_nodes, 3), dtype=torch.float64, device=dev)
        self.a_trial_buf = torch.zeros((self.n_trials, b_alloc, 3, 3), dtype=torch.float64, device=dev)
        self.ainv_trial_buf = torch.zeros((self.n_trials, b_alloc, 3, 3), dtype=torch.float64, device=dev)
        self.e_trials = torch.zeros((self.n_trials,), dtype=torch.float64, device=dev)

    @property
    def supports_problem(self) -> bool:
        return len(self.problem.prismatic_servos) == 0

    def build_static_contact_pack(self) -> Any:
        from ..numerics.dynamic_contact_amg import DynamicContactPack

        if self.m_st > 0:
            st_n = self.st_nodes[: self.m_st]
            st_w = self.st_weights[: self.m_st]
            st_k = self.st_k33[: self.m_st]
            st_v = self.st_valid_u8[: self.m_st].view(torch.bool)
        else:
            st_n = None
            st_w = None
            st_k = None
            st_v = None
        return DynamicContactPack(
            stencil_nodes=st_n,
            stencil_weights=st_w,
            stencil_k33=st_k,
            stencil_valid=st_v,
            abd_contact_h12=self.abd_h12[: self.n_bodies] if self.n_bodies > 0 else None,
            abd_node_indices=self.abd_nidx,
            max_blocks_per_stencil=4,
        )

    def eval_and_pack(
        self,
        x32: torch.Tensor,
        i64: torch.Tensor,
        c64: torch.Tensor,
        targets64: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-pass zero-sync analytic float64 eval + fixed-slot DynamicContactPack + lag cache."""
        self.x64_buf.copy_(x32)
        self.energy64.zero_()
        self.grad64.zero_()
        self.hess6_64.zero_()
        self.abd_h12.zero_()

        if self.n_bodies > 0:
            _launch_wp(
                hoi_abd_base_kernel,
                self.n_bodies,
                [
                    self.x64_buf,
                    i64,
                    c64,
                    self.lengths,
                    self.masses,
                    self.kappa_vol,
                    self.mass_mat,
                    wp.float64(self.inv_dt2),
                    wp.float64(self.gravity),
                    self.a_cur,
                    self.a_inv_cur,
                    self.a_prev,
                    self.energy64,
                    self.grad64,
                    self.hess6_64,
                ],
                self.device,
            )
        if self.n_ws > 0:
            _launch_wp(
                hoi_wrist_servos_kernel,
                self.n_ws,
                [
                    self.x64_buf,
                    c64,
                    self.a_cur,
                    self.a_prev,
                    self.lengths,
                    targets64,
                    wp.float64(self.dt),
                    self.ws_bid,
                    self.ws_slice,
                    self.ws_kp_pos,
                    self.ws_kd_pos,
                    self.ws_f_max,
                    self.ws_kp_rot,
                    self.ws_kd_rot,
                    self.ws_tau_max,
                    self.ws_has_tilt,
                    self.ws_cos_lim,
                    self.ws_margin_cos,
                    self.ws_k_tilt,
                    self.ws_u_loc,
                    self.ws_u_wref,
                    self.energy64,
                    self.grad64,
                    self.hess6_64,
                    self.abd_h12,
                ],
                self.device,
            )
        if self.n_joints > 0:
            _launch_wp(
                hoi_ball_joints_kernel,
                self.n_joints,
                [
                    self.x64_buf,
                    self.n_abd,
                    self.j_body_a,
                    self.j_w_a,
                    self.j_mode_b,
                    self.j_body_b,
                    self.j_w_b,
                    self.j_vert_b,
                    self.j_world_b,
                    self.j_stiff,
                    self.energy64,
                    self.grad64,
                    self.hess6_64,
                ],
                self.device,
            )
        if self.n_tet > 0:
            _launch_wp(
                hoi_tet_inertia_f64_kernel,
                self.n_tet,
                [
                    self.x64_buf,
                    i64,
                    self.n_abd,
                    self.tet_mass,
                    wp.float64(self.inv_dt2),
                    wp.float64(self.gravity),
                    self.energy64,
                    self.grad64,
                    self.hess6_64,
                ],
                self.device,
            )
        if self.n_tets > 0:
            _launch_wp(
                hoi_tet_snh_f64_kernel,
                self.n_tets,
                [
                    self.x64_buf,
                    self.n_abd,
                    self.tets,
                    self.dm_inv,
                    self.tet_vol,
                    self.tet_mu,
                    self.tet_lam,
                    self.energy64,
                    self.grad64,
                    self.hess6_64,
                ],
                self.device,
            )
        if self.m_ab > 0:
            _launch_wp(
                hoi_contacts_ab_kernel,
                self.m_ab,
                [
                    self.x64_buf,
                    c64,
                    self.a_cur,
                    self.a_inv_cur,
                    self.a_prev,
                    self.lengths,
                    self.half_ext,
                    self.ab_src_b,
                    self.ab_dst_b,
                    self.ab_w_src,
                    self.ab_area_w,
                    self.ab_mu,
                    wp.float64(self.d_hat),
                    wp.float64(self.contact_k),
                    wp.float64(self.barrier_eps),
                    wp.float64(self.eps_f),
                    self.energy64,
                    self.grad64,
                    self.hess6_64,
                    self.abd_h12,
                    self.st_nodes,
                    self.st_weights,
                    self.st_k33,
                    self.st_valid_u8,
                    self.lag_ab_n,
                    self.lag_ab_fload,
                    self.lag_ab_p_cp,
                    self.lag_ab_p_dst_prev,
                ],
                self.device,
            )
        if self.m_tb > 0:
            _launch_wp(
                hoi_contacts_tb_kernel,
                self.m_tb,
                [
                    self.x64_buf,
                    c64,
                    self.a_cur,
                    self.a_inv_cur,
                    self.a_prev,
                    self.lengths,
                    self.half_ext,
                    self.n_abd,
                    self.m_ab,
                    self.tb_vid,
                    self.tb_dst_b,
                    self.tb_area_w,
                    self.tb_mu,
                    wp.float64(self.d_hat),
                    wp.float64(self.contact_k),
                    wp.float64(self.barrier_eps),
                    wp.float64(self.eps_f),
                    self.energy64,
                    self.grad64,
                    self.hess6_64,
                    self.abd_h12,
                    self.st_nodes,
                    self.st_weights,
                    self.st_k33,
                    self.st_valid_u8,
                    self.lag_tb_n,
                    self.lag_tb_fload,
                    self.lag_tb_p_cp,
                    self.lag_tb_p_dst_prev,
                ],
                self.device,
            )
        if self.m_tbl > 0:
            _launch_wp(
                hoi_contacts_tbl_kernel,
                self.m_tbl,
                [
                    self.x64_buf,
                    c64,
                    self.tbl_bid,
                    self.tbl_w_src,
                    self.tbl_area_w,
                    wp.float64(self.table_y),
                    wp.float64(self.table_mu),
                    wp.float64(self.d_hat),
                    wp.float64(self.contact_k),
                    wp.float64(self.barrier_eps),
                    wp.float64(self.eps_f),
                    self.energy64,
                    self.grad64,
                    self.hess6_64,
                    self.abd_h12,
                    self.lag_tbl_fload,
                ],
                self.device,
            )
        if self.m_wall > 0:
            _launch_wp(
                hoi_contacts_wall_kernel,
                self.m_wall,
                [
                    self.x64_buf,
                    c64,
                    self.wall_bid,
                    self.wall_w_src,
                    self.wall_area_w,
                    self.wall_mu,
                    self.wall_c,
                    self.wall_rinv,
                    self.wall_h,
                    wp.float64(self.d_hat),
                    wp.float64(self.contact_k),
                    wp.float64(self.barrier_eps),
                    wp.float64(self.eps_f),
                    self.energy64,
                    self.grad64,
                    self.hess6_64,
                    self.abd_h12,
                    self.lag_wall_n,
                    self.lag_wall_fload,
                ],
                self.device,
            )
        _launch_wp(
            hoi_spd_proj_and_cast_kernel,
            self.n_nodes,
            [self.grad64, self.hess6_64, wp.float64(1.0e-6), self.grad32, self.hess6_32],
            self.device,
        )
        return self.energy64, self.grad64, self.hess6_64, self.grad32, self.hess6_32

    def project_dat_into(
        self,
        x_cur32: torch.Tensor,
        x_prop32: torch.Tensor,
        x_dat_out: torch.Tensor,
        *,
        compute_slope: bool = False,
    ) -> None:
        self.dat_tet_bad_u8.zero_()
        _launch_wp(
            hoi_dat_fastpath_prep_x_kernel,
            (3, self.n_nodes),
            [x_cur32, x_prop32, self.dat_x3, self.dat_dx],
            self.device,
        )
        if self.n_bodies > 0:
            _launch_wp(
                hoi_dat_fastpath_prep_ainv_kernel,
                (3, self.n_bodies),
                [self.dat_x3, self.lengths, self.dat_ainv3],
                self.device,
            )
        off = 0
        if self.m_ab > 0:
            _launch_wp(
                hoi_dat_fastpath_ab_kernel,
                (3, self.m_ab),
                [self.dat_x3, self.dat_ainv3, self.half_ext, self.ab_src_b, self.ab_dst_b, self.ab_w_src, off, self.dat_sd3],
                self.device,
            )
            off += self.m_ab
        if self.m_tb > 0:
            _launch_wp(
                hoi_dat_fastpath_tb_kernel,
                (3, self.m_tb),
                [self.dat_x3, self.dat_ainv3, self.half_ext, self.n_abd, self.tb_vid, self.tb_dst_b, off, self.dat_sd3],
                self.device,
            )
            off += self.m_tb
        if self.m_tbl > 0:
            _launch_wp(
                hoi_dat_fastpath_tbl_kernel,
                (3, self.m_tbl),
                [self.dat_x3, self.tbl_bid, self.tbl_w_src, wp.float64(self.table_y), off, self.dat_sd3],
                self.device,
            )
            off += self.m_tbl
        if self.m_wall > 0:
            _launch_wp(
                hoi_dat_fastpath_wall_kernel,
                (3, self.m_wall),
                [self.dat_x3, self.wall_bid, self.wall_w_src, self.wall_c, self.wall_rinv, self.wall_h, off, self.dat_sd3],
                self.device,
            )
            off += self.m_wall
        if self.n_tets > 0:
            _launch_wp(
                hoi_dat_fastpath_tet_kernel,
                (2, self.n_tets),
                [self.dat_x3, self.n_abd, self.tets, self.dm_inv, self.dat_tet_bad_u8],
                self.device,
            )
        _launch_wp(
            hoi_dat_bisect_kernel,
            1,
            [
                x_cur32,
                self.dat_sd3,
                self.dat_tet_bad_u8,
                self.dat_m_tot,
                self.n_nodes,
                self.n_bodies,
                self.n_abd,
                wp.float64(self.dat_gamma),
                self.lengths,
                self.half_ext,
                self.m_ab,
                self.ab_src_b,
                self.ab_dst_b,
                self.ab_w_src,
                self.m_tb,
                self.tb_vid,
                self.tb_dst_b,
                self.m_tbl,
                self.tbl_bid,
                self.tbl_w_src,
                wp.float64(self.table_y),
                self.m_wall,
                self.wall_bid,
                self.wall_w_src,
                self.wall_c,
                self.wall_rinv,
                self.wall_h,
                self.n_tets,
                self.tets,
                self.dm_inv,
                self.dat_x_try,
                self.dat_dx,
                self.dat_a_inv_tmp,
                self.dat_state,
            ],
            self.device,
        )
        _launch_wp(
            hoi_dat_finalize_kernel,
            1,
            [
                x_cur32,
                x_prop32,
                self.pinned_u8,
                self.grad64,
                self.dat_state,
                self.n_nodes,
                self.n_bodies,
                self.n_abd,
                wp.float64(self.d_hat),
                wp.float64(self.contact_k),
                wp.float64(self.barrier_eps),
                self.lengths,
                self.half_ext,
                self.m_ab,
                self.ab_src_b,
                self.ab_dst_b,
                self.ab_w_src,
                self.m_tb,
                self.tb_vid,
                self.tb_dst_b,
                self.m_tbl,
                self.tbl_bid,
                self.tbl_w_src,
                wp.float64(self.table_y),
                self.m_wall,
                self.wall_bid,
                self.wall_w_src,
                self.wall_c,
                self.wall_rinv,
                self.wall_h,
                self.n_tets,
                self.tets,
                self.dm_inv,
                self.dat_x_try,
                self.dat_dx,
                self.dat_dx_slide,
                self.dat_body_normals,
                self.dat_a_inv_tmp,
                x_dat_out,
                self.p_safe64,
                self.slope64,
                1 if compute_slope else 0,
            ],
            self.device,
        )

    def _eval_trials_lagged_energy(
        self,
        n_trials: int,
        i64: torch.Tensor,
        c64: torch.Tensor,
        targets64: torch.Tensor,
    ) -> None:
        """Evaluate fixed-lag FP64 energies for `x_trial_buf[:n_trials]` using cached lag friction state."""
        self.e_trials[:n_trials].zero_()
        if self.n_bodies > 0:
            _launch_wp(
                hoi_armijo_abd_kernel,
                (n_trials, self.n_bodies),
                [
                    self.x_trial_buf,
                    i64,
                    self.lengths,
                    self.masses,
                    self.kappa_vol,
                    self.mass_mat,
                    wp.float64(self.inv_dt2),
                    wp.float64(self.gravity),
                    self.a_trial_buf,
                    self.ainv_trial_buf,
                    self.e_trials,
                ],
                self.device,
            )
        if self.n_joints > 0:
            _launch_wp(
                hoi_armijo_joints_kernel,
                (n_trials, self.n_joints),
                [
                    self.x_trial_buf,
                    self.n_abd,
                    self.j_body_a,
                    self.j_w_a,
                    self.j_mode_b,
                    self.j_body_b,
                    self.j_w_b,
                    self.j_vert_b,
                    self.j_world_b,
                    self.j_stiff,
                    self.e_trials,
                ],
                self.device,
            )
        if self.n_tet > 0:
            _launch_wp(
                hoi_armijo_tet_v_kernel,
                (n_trials, self.n_tet),
                [
                    self.x_trial_buf,
                    i64,
                    self.n_abd,
                    self.tet_mass,
                    wp.float64(self.inv_dt2),
                    wp.float64(self.gravity),
                    self.e_trials,
                ],
                self.device,
            )
        if self.n_tets > 0:
            _launch_wp(
                hoi_armijo_tet_snh_kernel,
                (n_trials, self.n_tets),
                [
                    self.x_trial_buf,
                    self.n_abd,
                    self.tets,
                    self.dm_inv,
                    self.tet_vol,
                    self.tet_mu,
                    self.tet_lam,
                    self.e_trials,
                ],
                self.device,
            )
        if self.n_ws > 0:
            _launch_wp(
                hoi_armijo_ws_kernel,
                (n_trials, self.n_ws),
                [
                    self.x_trial_buf,
                    self.a_trial_buf,
                    c64,
                    self.a_prev,
                    targets64,
                    wp.float64(self.dt),
                    self.ws_bid,
                    self.ws_slice,
                    self.ws_kp_pos,
                    self.ws_kd_pos,
                    self.ws_f_max,
                    self.ws_kp_rot,
                    self.ws_kd_rot,
                    self.ws_tau_max,
                    self.ws_has_tilt,
                    self.ws_cos_lim,
                    self.ws_margin_cos,
                    self.ws_k_tilt,
                    self.ws_u_loc,
                    self.ws_u_wref,
                    self.e_trials,
                ],
                self.device,
            )
        if self.m_ab > 0:
            _launch_wp(
                hoi_armijo_contacts_ab_kernel,
                (n_trials, self.m_ab),
                [
                    self.x_trial_buf,
                    self.a_trial_buf,
                    self.ainv_trial_buf,
                    c64,
                    self.half_ext,
                    self.ab_src_b,
                    self.ab_dst_b,
                    self.ab_w_src,
                    self.ab_area_w,
                    self.lag_ab_n,
                    self.lag_ab_fload,
                    self.lag_ab_p_cp,
                    self.lag_ab_p_dst_prev,
                    wp.float64(self.d_hat),
                    wp.float64(self.contact_k),
                    wp.float64(self.barrier_eps),
                    wp.float64(self.eps_f),
                    self.e_trials,
                ],
                self.device,
            )
        if self.m_tb > 0:
            _launch_wp(
                hoi_armijo_contacts_tb_kernel,
                (n_trials, self.m_tb),
                [
                    self.x_trial_buf,
                    self.a_trial_buf,
                    self.ainv_trial_buf,
                    c64,
                    self.half_ext,
                    self.n_abd,
                    self.tb_vid,
                    self.tb_dst_b,
                    self.tb_area_w,
                    self.lag_tb_n,
                    self.lag_tb_fload,
                    self.lag_tb_p_cp,
                    self.lag_tb_p_dst_prev,
                    wp.float64(self.d_hat),
                    wp.float64(self.contact_k),
                    wp.float64(self.barrier_eps),
                    wp.float64(self.eps_f),
                    self.e_trials,
                ],
                self.device,
            )
        if self.m_tbl > 0:
            _launch_wp(
                hoi_armijo_contacts_tbl_kernel,
                (n_trials, self.m_tbl),
                [
                    self.x_trial_buf,
                    c64,
                    self.tbl_bid,
                    self.tbl_w_src,
                    self.tbl_area_w,
                    self.lag_tbl_fload,
                    wp.float64(self.table_y),
                    wp.float64(self.d_hat),
                    wp.float64(self.contact_k),
                    wp.float64(self.barrier_eps),
                    wp.float64(self.eps_f),
                    self.e_trials,
                ],
                self.device,
            )
        if self.m_wall > 0:
            _launch_wp(
                hoi_armijo_contacts_wall_kernel,
                (n_trials, self.m_wall),
                [
                    self.x_trial_buf,
                    c64,
                    self.wall_bid,
                    self.wall_w_src,
                    self.wall_area_w,
                    self.wall_c,
                    self.wall_rinv,
                    self.wall_h,
                    self.lag_wall_n,
                    self.lag_wall_fload,
                    wp.float64(self.d_hat),
                    wp.float64(self.contact_k),
                    wp.float64(self.barrier_eps),
                    wp.float64(self.eps_f),
                    self.e_trials,
                ],
                self.device,
            )

    def eval_lagged_energy_single_f64(
        self,
        x64: torch.Tensor,
        i64: torch.Tensor,
        c64: torch.Tensor,
        targets64: torch.Tensor,
    ) -> float:
        """Evaluate exact FP64 fixed-lag energy for a single candidate using cached lag state (~0.2ms)."""
        self.x_trial_buf[0].copy_(x64)
        self._eval_trials_lagged_energy(1, i64, c64, targets64)
        return float(self.e_trials[0].item())

    def project_dat_and_armijo_into(
        self,
        cand32: torch.Tensor,
        x_prop32: torch.Tensor,
        i64: torch.Tensor,
        c64: torch.Tensor,
        targets64: torch.Tensor,
        cand_next32: torch.Tensor,
        last_upd32: torch.Tensor,
        *,
        use_line_search: bool = True,
    ) -> None:
        """Zero-host-sync DAT projection + parallel 2D 7-alpha fixed-lag Armijo + on-device update."""
        self.project_dat_into(cand32, x_prop32, self.x_dat32, compute_slope=True)
        _launch_wp(
            hoi_armijo_x_init_kernel,
            (self.n_trials, self.n_nodes),
            [cand32, self.p_safe64, self.alphas, self.x_trial_buf],
            self.device,
        )
        self._eval_trials_lagged_energy(self.n_trials, i64, c64, targets64)
        _launch_wp(
            hoi_armijo_select_update_kernel,
            1,
            [
                cand32,
                self.x_dat32,
                self.p_safe64,
                self.energy64,
                self.slope64,
                self.e_trials,
                self.alphas,
                self.n_trials,
                self.n_nodes,
                1 if use_line_search else 0,
                cand_next32,
                last_upd32,
            ],
            self.device,
        )


# ==============================================================================================
# Batched Native-CUDA Shared-Memory PSD Projections (D <= 24 & 9x9, Zero cuSOLVER)
# ==============================================================================================


_SPD_DENSE_TILED_BODY = """
#if defined(__CUDA_ARCH__)
    // Shared-memory parallel EXACT FP64 cyclic Jacobi PSD projection for any symmetric D x D (D <= 24).
    // Uses 9.2 KB shared memory (A[576], V[576]) with 128 threads rotating half=D/2 disjoint pairs in parallel,
    // plus an O(D^3/3) Cholesky PSD fast-path that returns immediately for already-PSD joint/servo blocks.
    __shared__ double A[576];
    __shared__ double V[576];
    __shared__ double s_ev[24];
    __shared__ double c_arr[12];
    __shared__ double s_arr[12];
    __shared__ double off_arr[12];
    __shared__ int p_arr[12];
    __shared__ int q_arr[12];
    __shared__ double s_scale;
    __shared__ double s_off_max;
    __shared__ int s_status;  // 0=jacobi, 1=zero, 2=nonfinite, 3=already_psd

    int b = blockIdx.x;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int m2 = m_dim * m_dim;
    const double* mat_b = mat_in.data + b * m2;
    double* out_b = mat_out.data + b * m2;

    if (tid == 0) {
        double max_abs = 0.0;
        int ok = 1;
        for (int i = 0; i < m_dim; ++i) {
            for (int j = i; j < m_dim; ++j) {
                double v = 0.5 * (mat_b[i * m_dim + j] + mat_b[j * m_dim + i]);
                if (!isfinite(v)) ok = 0;
                double av = fabs(v);
                if (av > max_abs) max_abs = av;
            }
        }
        if (ok == 0) {
            s_status = 2;
            s_scale = 1.0;
        } else if (max_abs <= 1.0e-30) {
            s_status = 1;
            s_scale = 1.0;
        } else {
            s_status = 0;
            s_scale = max_abs;
        }
    }
    __syncthreads();

    if (s_status == 2) {
        for (int idx = tid; idx < m2; idx += bdim) {
            int i = idx / m_dim;
            int j = idx - i * m_dim;
            out_b[idx] = (i == j) ? 1.0e-6 : 0.0;
        }
        return;
    }
    if (s_status == 1) {
        for (int idx = tid; idx < m2; idx += bdim) {
            out_b[idx] = 0.0;
        }
        return;
    }

    double inv_sc = 1.0 / s_scale;
    for (int idx = tid; idx < m2; idx += bdim) {
        int i = idx / m_dim;
        int j = idx - i * m_dim;
        double v = 0.5 * (mat_b[i * m_dim + j] + mat_b[j * m_dim + i]);
        A[idx] = v * inv_sc;
        V[idx] = (i == j) ? 1.0 : 0.0;
    }
    __syncthreads();

    // Fast Cholesky PSD check in shared memory (zero global reads!)
    if (tid == 0) {
        int psd_ok = 1;
        for (int i = 0; i < m_dim && psd_ok; ++i) {
            for (int j = 0; j <= i; ++j) {
                double s = A[i * m_dim + j];
                if (i == j) s += 1.0e-11;
                for (int k = 0; k < j; ++k) {
                    s -= V[i * m_dim + k] * V[j * m_dim + k];
                }
                if (i == j) {
                    if (s <= 0.0) { psd_ok = 0; break; }
                    V[i * m_dim + i] = sqrt(s);
                } else {
                    V[i * m_dim + j] = s / V[j * m_dim + j];
                }
            }
        }
        if (psd_ok) s_status = 3;
    }
    __syncthreads();

    if (s_status == 3) {
        double sc = s_scale;
        for (int idx = tid; idx < m2; idx += bdim) {
            out_b[idx] = A[idx] * sc;
        }
        return;
    }

    // Re-init V = I for parallel FP64 round-robin Jacobi
    for (int idx = tid; idx < m2; idx += bdim) {
        int i = idx / m_dim;
        int j = idx - i * m_dim;
        V[idx] = (i == j) ? 1.0 : 0.0;
    }
    __syncthreads();

    int m_even = m_dim + (m_dim & 1);
    int half = m_even / 2;
    int n_rounds = m_even - 1;
    int rot_work = half * m_dim;

    for (int sweep = 0; sweep < 14; ++sweep) {
        if (tid == 0) s_off_max = 0.0;
        __syncthreads();
        for (int r = 0; r < n_rounds; ++r) {
            if (tid < half) {
                int p, q;
                if (tid == 0) {
                    p = 0;
                    q = 1 + r;
                } else {
                    int a = 1 + ((r + tid) % n_rounds);
                    int b_i = 1 + ((r - tid + n_rounds) % n_rounds);
                    p = (a < b_i) ? a : b_i;
                    q = (a < b_i) ? b_i : a;
                }
                if (p < m_dim && q < m_dim) {
                    p_arr[tid] = p;
                    q_arr[tid] = q;
                    double apq = A[p * m_dim + q];
                    double aapq = fabs(apq);
                    off_arr[tid] = aapq;
                    if (aapq > 1.0e-15) {
                        double app = A[p * m_dim + p];
                        double aqq = A[q * m_dim + q];
                        double tau = (aqq - app) / (2.0 * apq);
                        double t = (tau >= 0.0)
                            ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                            : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                        double c = 1.0 / sqrt(1.0 + t * t);
                        c_arr[tid] = c;
                        s_arr[tid] = t * c;
                    } else {
                        c_arr[tid] = 1.0;
                        s_arr[tid] = 0.0;
                    }
                } else {
                    p_arr[tid] = -1;
                    q_arr[tid] = -1;
                    off_arr[tid] = 0.0;
                    c_arr[tid] = 1.0;
                    s_arr[tid] = 0.0;
                }
            }
            __syncthreads();
            if (tid == 0) {
                for (int k = 0; k < half; ++k) {
                    if (off_arr[k] > s_off_max) s_off_max = off_arr[k];
                }
            }
            for (int idx = tid; idx < rot_work; idx += bdim) {
                int k = idx / m_dim;
                int row = idx - k * m_dim;
                double s = s_arr[k];
                if (s != 0.0) {
                    double c = c_arr[k];
                    int p = p_arr[k];
                    int q = q_arr[k];
                    double arp = A[row * m_dim + p];
                    double arq = A[row * m_dim + q];
                    A[row * m_dim + p] = c * arp - s * arq;
                    A[row * m_dim + q] = s * arp + c * arq;
                    double vrp = V[row * m_dim + p];
                    double vrq = V[row * m_dim + q];
                    V[row * m_dim + p] = c * vrp - s * vrq;
                    V[row * m_dim + q] = s * vrp + c * vrq;
                }
            }
            __syncthreads();
            for (int idx = tid; idx < rot_work; idx += bdim) {
                int k = idx / m_dim;
                int col = idx - k * m_dim;
                double s = s_arr[k];
                if (s != 0.0) {
                    double c = c_arr[k];
                    int p = p_arr[k];
                    int q = q_arr[k];
                    double apr = A[p * m_dim + col];
                    double aqr = A[q * m_dim + col];
                    A[p * m_dim + col] = c * apr - s * aqr;
                    A[q * m_dim + col] = s * apr + c * aqr;
                }
            }
            __syncthreads();
        }
        if (s_off_max <= 1.0e-13) break;
    }

    if (tid < m_dim) {
        double ev = A[tid * m_dim + tid];
        s_ev[tid] = (ev > 0.0) ? ev : 0.0;
    }
    __syncthreads();

    double sc = s_scale;
    for (int idx = tid; idx < m2; idx += bdim) {
        int i = idx / m_dim;
        int j = idx - i * m_dim;
        double acc = 0.0;
        for (int k = 0; k < m_dim; ++k) {
            acc += V[i * m_dim + k] * s_ev[k] * V[j * m_dim + k];
        }
        out_b[idx] = acc * sc;
    }
#endif
"""


if _HAS_WP_NATIVE:

    @wp.func_native(_SPD_DENSE_TILED_BODY)
    def _spd_dense_tiled_device(
        mat_in: wp.array3d(dtype=wp.float64),
        m_dim: int,
        mat_out: wp.array3d(dtype=wp.float64),
    ):
        pass

    @wp.kernel
    def dc_spd_project_dense_tiled_kernel(
        mat_in: wp.array3d(dtype=wp.float64),
        m_dim: int,
        mat_out: wp.array3d(dtype=wp.float64),
    ):
        _spd_dense_tiled_device(mat_in, m_dim, mat_out)


def dc_spd_project_dense_fast(mat: torch.Tensor) -> torch.Tensor:
    """Shared-memory parallel exact FP64 cyclic Jacobi PSD projection for (B, D, D) with D <= 24 (CUDA-graph safe)."""
    b = int(mat.shape[0])
    m_dim = int(mat.shape[-1])
    if b == 0 or m_dim == 0:
        return mat
    _ensure_wp_init()
    dev = mat.device
    mat_c = mat.detach().to(dtype=torch.float64).contiguous()
    out = torch.empty_like(mat_c)
    with wp.ScopedStream(warp_stream(dev), sync_enter=False, sync_exit=False):
        wp.launch_tiled(
            dc_spd_project_dense_tiled_kernel,
            dim=[b],
            inputs=[from_torch(mat_c), m_dim, from_torch(out)],
            block_dim=128 if m_dim > 12 else 64,
            device=str(dev),
        )
    return out


_WP_SPD_PROJ_9X9_SRC = """
#if defined(__CUDA_ARCH__)
    // Batched warp-per-matrix 9x9 float64 symmetric Jacobi PSD projection (zero cuSOLVER/cuBLAS, CUDA-Graph safe).
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    if (bid >= B) return;
    int off = bid * 81;
    __shared__ double S[81];
    __shared__ double V[81];
    __shared__ double sc_c, sc_s;
    __shared__ int sc_skip;

    for (int idx = tid; idx < 81; idx += 32) {
        int r = idx / 9;
        int c = idx % 9;
        S[idx] = 0.5 * (A_ptr[off + r * 9 + c] + A_ptr[off + c * 9 + r]);
        V[idx] = (r == c) ? 1.0 : 0.0;
    }
    __syncthreads();

    for (int sw = 0; sw < 8; ++sw) {
        for (int p = 0; p < 8; ++p) {
            for (int q = p + 1; q < 9; ++q) {
                if (tid == 0) {
                    double app = S[p * 9 + p];
                    double aqq = S[q * 9 + q];
                    double apq = S[p * 9 + q];
                    double thresh = 1e-15 * sqrt(fabs(app * aqq) + 1e-30);
                    if (fabs(apq) <= thresh) {
                        sc_skip = 1;
                    } else {
                        sc_skip = 0;
                        double tau = (aqq - app) / (2.0 * apq);
                        double t = (tau >= 0.0)
                            ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                            : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                        double c = 1.0 / sqrt(1.0 + t * t);
                        sc_c = c;
                        sc_s = t * c;
                    }
                }
                __syncthreads();
                if (sc_skip) continue;
                double c = sc_c;
                double s = sc_s;
                if (tid < 9) {
                    int k = tid;
                    double skp = S[k * 9 + p];
                    double skq = S[k * 9 + q];
                    if (k != p && k != q) {
                        double np = c * skp - s * skq;
                        double nq = s * skp + c * skq;
                        S[k * 9 + p] = np;
                        S[p * 9 + k] = np;
                        S[k * 9 + q] = nq;
                        S[q * 9 + k] = nq;
                    }
                    double vkp = V[k * 9 + p];
                    double vkq = V[k * 9 + q];
                    V[k * 9 + p] = c * vkp - s * vkq;
                    V[k * 9 + q] = s * vkp + c * vkq;
                }
                __syncthreads();
                if (tid == 0) {
                    double app = S[p * 9 + p];
                    double aqq = S[q * 9 + q];
                    double apq = S[p * 9 + q];
                    double c2 = c * c;
                    double s2 = s * s;
                    double cs2 = 2.0 * c * s * apq;
                    S[p * 9 + p] = c2 * app - cs2 + s2 * aqq;
                    S[q * 9 + q] = s2 * app + cs2 + c2 * aqq;
                    S[p * 9 + q] = 0.0;
                    S[q * 9 + p] = 0.0;
                }
                __syncthreads();
            }
        }
    }

    for (int idx = tid; idx < 81; idx += 32) {
        int i = idx / 9;
        int j = idx % 9;
        if (j >= i) {
            double sum = 0.0;
            for (int k = 0; k < 9; ++k) {
                double ev = S[k * 9 + k];
                if (ev > 0.0) {
                    sum += ev * V[i * 9 + k] * V[j * 9 + k];
                }
            }
            out_ptr[off + i * 9 + j] = sum;
            out_ptr[off + j * 9 + i] = sum;
        }
    }
#endif
"""

if _HAS_WP_NATIVE:

    @wp.func_native(_WP_SPD_PROJ_9X9_SRC)
    def _wp_spd_proj_9x9_body(
        A_ptr: wp.array(dtype=wp.float64),
        out_ptr: wp.array(dtype=wp.float64),
        B: int,
    ):
        pass

    @wp.kernel(enable_backward=False)
    def _wp_spd_proj_9x9_kernel(
        A_ptr: wp.array(dtype=wp.float64),
        out_ptr: wp.array(dtype=wp.float64),
        B: int,
    ):
        _wp_spd_proj_9x9_body(A_ptr, out_ptr, B)


_WP_SPD9_READY: set[int] = set()


def spd_project_9x9_batched_wp(A: torch.Tensor) -> torch.Tensor | None:
    """Batched warp-per-matrix 9x9 float64 symmetric Jacobi PSD projection (zero cuSOLVER/cuBLAS)."""
    b = int(A.shape[0])
    if (not _HAS_WP_NATIVE) or (not A.is_cuda) or A.dtype != torch.float64 or b < 1 or tuple(A.shape[1:]) != (9, 9):
        return None
    dev_idx = int(A.device.index or 0)
    capturing = torch.cuda.is_current_stream_capturing()
    if capturing and (dev_idx not in _WP_SPD9_READY):
        return None
    if not capturing:
        _ensure_wp_init()
    out = torch.empty_like(A)
    ws = warp_stream(A.device)
    wp.launch(
        _wp_spd_proj_9x9_kernel,
        dim=b * 32,
        block_dim=32,
        inputs=[
            from_torch(A.contiguous().view(-1)),
            from_torch(out.view(-1)),
            b,
        ],
        stream=ws,
    )
    if not capturing:
        _WP_SPD9_READY.add(dev_idx)
    return out


__all__ = [
    "HOIFusedPhysicsEngine",
    "dc_accumulate_stencil_diags_kernel",
    "dc_assemble_coarse_stencils_kernel",
    "dc_assemble_dense_base_kernel",
    "dc_assemble_dense_cliques_kernel",
    "dc_assemble_dense_edges_kernel",
    "dc_assemble_dense_joints_kernel",
    "dc_assemble_dense_stencils_kernel",
    "dc_axpy_sub_kernel",
    "dc_axpy_sub_restrict_kernel",
    "dc_block_smooth_cliques_fused_kernel",
    "dc_block_smooth_cliques_kernel",
    "dc_block_smooth_nodes_fused_kernel",
    "dc_block_smooth_nodes_kernel",
    "dc_build_sheared_abd_h12_kernel",
    "dc_build_sheared_abd_h12_warp",
    "dc_cg_step_p_kernel",
    "dc_cg_step_xr_kernel",
    "dc_cholesky_batch_kernel",
    "dc_cholesky_batch_warp",
    "dc_coarse_cholesky_solve_kernel",
    "dc_coarse_matvec_f32inv_kernel",
    "dc_coarse_matvec_kernel",
    "dc_copy_3d_kernel",
    "dc_dense_post_and_dv_kernel",
    "dc_dot_cols_kernel",
    "dc_eigh3x3_kernel",
    "dc_eigh3x3_warp",
    "dc_equilibrate_dense_f32_kernel",
    "dc_prolong_add_kernel",
    "dc_restrict_kernel",
    "dc_scale_kernel",
    "dc_smooth_abd_chain_f32inv_kernel",
    "dc_smooth_abd_chain_inv_fused_kernel",
    "dc_smooth_nodes_and_chain_f32inv_kernel",
    "dc_spd_project_12x12_kernel",
    "dc_spd_project_12x12_warp",
    "dc_spd_project_dense_fast",
    "dc_spd_project_dense_kernel",
    "dc_spd_project_dense_tiled_kernel",
    "dc_spd_project_dense_warp",
    "dc_spmv_abd_pairs_kernel",
    "dc_spmv_add_all_kernel",
    "dc_spmv_base_kernel",
    "dc_spmv_cliques_3d_kernel",
    "dc_spmv_cliques_kernel",
    "dc_spmv_edges_kernel",
    "dc_spmv_joints_2d_kernel",
    "dc_spmv_joints_kernel",
    "dc_spmv_stencils_2d_kernel",
    "dc_spmv_stencils_kernel",
    "dc_stiff_contact_reagg_kernel",
    "dc_surrogate_cap_kinv_kernel",
    "dc_surrogate_edges_raw_kernel",
    "dc_surrogate_edges_scale_kernel",
    "dc_surrogate_planar_shell_kernel",
    "dc_surrogate_verts_kernel",
    "dc_symmetrize_dense_kernel",
    "dc_zero_1d_kernel",
    "dc_zero_2d_kernel",
    "spd_project_9x9_batched_wp",
]
