"""Batched Warp kernels for contact-free cloth energy, gradient, and 3x3 block-diagonal Hessian."""
from __future__ import annotations

import warp as wp

from .cloth_hessian import J_FLOOR, _atomic_add_sym6, _bending_theta_gradient, _outer_sym6
from .kernels import bending as wp_bending
from .kernels import stretching as wp_stretching

wp.set_module_options({"enable_backward": False})


@wp.kernel(module="unique", module_options={"enable_backward": False})
def packed_cloth_vertex_kernel(
    x: wp.array[wp.vec3],
    inertial: wp.array[wp.vec3],
    mass: wp.array[float],
    inv_dt2: wp.array[float],
    gravity: wp.array[float],
    ground_y: wp.array[float],
    ground_k: wp.array[float],
    do_energy: int,
    do_grad: int,
    do_hess: int,
    v_energy: wp.array[float],
    grad: wp.array[wp.vec3],
    hess6: wp.array2d[float],
):
    i = wp.tid()
    m = mass[i]
    w_inert = m * inv_dt2[i]
    xi = x[i]
    diff = xi - inertial[i]
    g_val = gravity[i]

    e = float(0.0)
    gx = w_inert * diff[0]
    gy = w_inert * diff[1] + m * g_val
    gz = w_inert * diff[2]
    hy_add = float(0.0)

    if do_energy != 0:
        e = 0.5 * w_inert * wp.dot(diff, diff) + m * g_val * xi[1]

    gk = ground_k[i]
    if gk > 0.0:
        gap = xi[1] - ground_y[i]
        pen = wp.max(0.002 - gap, 0.0)
        if pen > 0.0:
            load = gk * pen * pen
            if do_energy != 0:
                e += load * pen / 3.0
            gy -= load
            hy_add = 2.0 * gk * pen

    if do_energy != 0:
        v_energy[i] = e
    if do_grad != 0:
        grad[i] = wp.vec3(gx, gy, gz)
    if do_hess != 0:
        hess6[i, 0] = w_inert
        hess6[i, 1] = w_inert + hy_add
        hess6[i, 2] = w_inert
        hess6[i, 3] = 0.0
        hess6[i, 4] = 0.0
        hess6[i, 5] = 0.0


@wp.kernel(module="unique", module_options={"enable_backward": False})
def packed_cloth_stretch_kernel(
    x: wp.array[wp.vec3],
    faces: wp.array2d[wp.int32],
    dm: wp.array3d[float],
    area: wp.array[float],
    mu_arr: wp.array[float],
    bulk_arr: wp.array[float],
    slope_arr: wp.array[float],
    do_energy: int,
    do_grad: int,
    do_hess: int,
    f_energy: wp.array[float],
    grad: wp.array[wp.vec3],
    hess6: wp.array2d[float],
):
    f = wp.tid()
    i, j, k = faces[f, 0], faces[f, 1], faces[f, 2]
    a = x[j] - x[i]
    b = x[k] - x[i]
    dm00, dm10 = dm[f, 0, 0], dm[f, 1, 0]
    dm01, dm11 = dm[f, 0, 1], dm[f, 1, 1]
    ar = area[f]
    mu = mu_arr[f]
    bulk = bulk_arr[f]
    slope = slope_arr[f]

    if do_energy != 0 or do_grad != 0:
        val, g1, g2 = wp_stretching(
            a, b, dm00, dm10, dm01, dm11, ar, mu, bulk, slope,
            do_energy != 0, do_grad != 0,
        )
        if do_energy != 0:
            f_energy[f] = val
        if do_grad != 0:
            wp.atomic_add(grad, i, -g1 - g2)
            wp.atomic_add(grad, j, g1)
            wp.atomic_add(grad, k, g2)

    if do_hess != 0:
        f0 = a * dm00 + b * dm10
        f1 = a * dm01 + b * dm11
        cross = wp.cross(f0, f1)
        det = wp.dot(cross, cross)
        ratio = wp.sqrt(wp.max(det, 0.0))
        inv_r = 1.0 / wp.max(ratio, J_FLOOR)
        u0 = wp.cross(f1, cross)
        u1 = wp.cross(cross, f0)
        w1 = wp.vec2(dm00, dm01)
        w2 = wp.vec2(dm10, dm11)
        w0 = -w1 - w2

        n0 = (w0[0] * u0 + w0[1] * u1) * inv_r
        xx, yy, zz, xy, xz, yz = _outer_sym6(n0, ar * bulk, ar * mu * (w0[0] * w0[0] + w0[1] * w0[1]))
        _atomic_add_sym6(hess6, i, xx, yy, zz, xy, xz, yz)

        n1 = (w1[0] * u0 + w1[1] * u1) * inv_r
        xx, yy, zz, xy, xz, yz = _outer_sym6(n1, ar * bulk, ar * mu * (w1[0] * w1[0] + w1[1] * w1[1]))
        _atomic_add_sym6(hess6, j, xx, yy, zz, xy, xz, yz)

        n2 = (w2[0] * u0 + w2[1] * u1) * inv_r
        xx, yy, zz, xy, xz, yz = _outer_sym6(n2, ar * bulk, ar * mu * (w2[0] * w2[0] + w2[1] * w2[1]))
        _atomic_add_sym6(hess6, k, xx, yy, zz, xy, xz, yz)


@wp.kernel(module="unique", module_options={"enable_backward": False})
def packed_cloth_bend_kernel(
    x: wp.array[wp.vec3],
    hinges: wp.array2d[wp.int32],
    bending_weight: wp.array[float],
    do_energy: int,
    do_grad: int,
    do_hess: int,
    h_energy: wp.array[float],
    grad: wp.array[wp.vec3],
    hess6: wp.array2d[float],
):
    h = wp.tid()
    i, j, k, l = hinges[h, 0], hinges[h, 1], hinges[h, 2], hinges[h, 3]
    w = bending_weight[h]
    x0, x1, x2, x3 = x[i], x[j], x[k], x[l]

    if do_energy != 0 or do_grad != 0:
        val, gi, gj, gk, gl = wp_bending(x0, x1, x2, x3, w, do_energy != 0, do_grad != 0)
        if do_energy != 0:
            h_energy[h] = val
        if do_grad != 0:
            wp.atomic_add(grad, i, gi)
            wp.atomic_add(grad, j, gj)
            wp.atomic_add(grad, k, gk)
            wp.atomic_add(grad, l, gl)

    if do_hess != 0:
        valid, hi, hj, hk, hl = _bending_theta_gradient(x0, x1, x2, x3)
        if valid:
            xx, yy, zz, xy, xz, yz = _outer_sym6(hi, w, 0.0)
            _atomic_add_sym6(hess6, i, xx, yy, zz, xy, xz, yz)
            xx, yy, zz, xy, xz, yz = _outer_sym6(hj, w, 0.0)
            _atomic_add_sym6(hess6, j, xx, yy, zz, xy, xz, yz)
            xx, yy, zz, xy, xz, yz = _outer_sym6(hk, w, 0.0)
            _atomic_add_sym6(hess6, k, xx, yy, zz, xy, xz, yz)
            xx, yy, zz, xy, xz, yz = _outer_sym6(hl, w, 0.0)
            _atomic_add_sym6(hess6, l, xx, yy, zz, xy, xz, yz)
