"""Exact / SPD 3x3 vertex block-diagonal Hessians for NeDO's cloth incremental potential.

Every vertex ``i`` receives a symmetric 3x3 block packed into 6 floats ``(xx, yy, zz, xy, xz, yz)``,
the layout used by :mod:`nedo.energy.tet_hessian` and ``solve_sym3x3``.  ``hess6`` sums

1. **inertia**     ``(m_i / dt^2) * I``                                  (also returned as ``inertia_diag``)
2. **stretching**  ``sum_T area * (mu * ||w_a||^2 * I + bulk * n_a n_a^T)``
3. **bending**     ``sum_H weight * h_a h_a^T``  with ``h_a = dtheta / dx_a``  (Gauss-Newton)
4. **contact**     ``k_eff * (w_c n)(w_c n)^T + w_c^2 H_fric`` on the active vertices of body / cloth contacts

Exactness of the stretching block
---------------------------------
``kernels.stretching`` uses ``psi = 0.5 mu (I1 - 2 J) + 0.5 bulk (J - 1)^2`` with ``J = ||f0 x f1||`` and
shape gradients ``w_a`` (``w1 = dm_inv[0, :]``, ``w2 = dm_inv[1, :]``, ``w0 = -(w1 + w2)``).  The exact
vertex-diagonal Hessian of one triangle corner is::

    H_aa = area * [ mu ||w_a||^2 I  +  bulk n_a n_a^T  +  (bulk (J - 1) - mu) * D_a ],   D_a = d^2 J / dx_a^2

with ``n_a = dJ/dx_a``.  The first two terms are the Gauss-Newton (GN) block: a sum of PSD matrices, so it is
PSD by construction for every configuration and becomes strictly SPD once inertia is added.  The third term is
the geometric stiffness of the ``-mu J`` invariant; it is indefinite (a compressed membrane wrinkles), which is
why the default block drops it.  Unlike Stable Neo-Hookean tets (whose ``det`` term is affine in each single
vertex) this term does **not** vanish at rest: for ``F = I`` one has ``D_a = ||w_a||^2 n_hat n_hat^T`` (``n_hat`` the
triangle normal; ``0.5 mu (I1 - 2 J)`` has no out-of-plane curvature for a flat triangle), so::

    H_gn - H_exact = area * mu * ||w_a||^2 * n_hat n_hat^T >= 0      (Loewner order, at rest)

i.e. GN is exact in-plane at rest and adds only out-of-plane normal stiffness, which a flat membrane otherwise
gets from bending alone.
``geometric=True`` adds the exact term (regime ``J >= 1e-10``; the ``C^1`` linear extension below is left at
its GN block) and floors the eigenvalues of the final blocks so the result stays strictly SPD.

Bending is exact at rest: ``E = 0.5 weight theta^2`` gives ``H_aa = weight (h_a h_a^T + theta dh_a/dx_a)``.
Body contact is exact for fixed collision planes (the gap is affine in ``x``).  Cloth contact freezes the
barycentric weights of ``kernels._resolve_cloth_pair`` exactly like the gradient does (``dd/dx_c = w_c n``) and
uses ``k_eff = d(load)/d(pen)`` (``2 k pen / r`` for the cubic model, ``d^2 V / dd^2`` for the IPC barrier); the
exact block would additionally carry the coupling terms of the moving closest point (``d bary/dx``, ``dn/dx``, a
few percent).  Tangential Coulomb friction (``contact.friction_work``) contributes its exact globally PSD 3x3
tangential Hessian ``f_0''(d) t_hat t_hat^T + (f_0'(d) / d) b_hat b_hat^T`` with lagged normal load.
"""
from __future__ import annotations

import weakref

import torch
import warp as wp

from ..state import ContactPairs
from ..warp_utils import KernelLauncher, from_torch, warp_stream
from .contact import CONTACT_MODEL_IDS, cloth_contact_potential_mode, contact_potential_mode
from .kernels import _resolve_cloth_pair, normal_derivative

wp.set_module_options({"enable_backward": False})

# J is clamped at this value in the 1/J of n_a = dJ/dx_a (spec: "clamped safely at J >= 1e-4").
J_FLOOR = 1e-4
# Below det = 1e-20 (J = 1e-10) kernels.stretching switches to its C^1 linear extension; mirrored here.
_DET_FLOOR = 1e-20


# ---------------------------------------------------------------------------------------------
# Warp helpers
# ---------------------------------------------------------------------------------------------


@wp.func
def _outer_sym6(n: wp.vec3, s: float, diag_add: float):
    """Pack ``diag_add * I + s * (n n^T)`` into (xx, yy, zz, xy, xz, yz)."""
    return (
        diag_add + s * n[0] * n[0],
        diag_add + s * n[1] * n[1],
        diag_add + s * n[2] * n[2],
        s * n[0] * n[1],
        s * n[0] * n[2],
        s * n[1] * n[2],
    )


@wp.func
def _atomic_add_sym6(h: wp.array2d[float], v: int, xx: float, yy: float, zz: float, xy: float, xz: float, yz: float):
    wp.atomic_add(h, v, 0, xx)
    wp.atomic_add(h, v, 1, yy)
    wp.atomic_add(h, v, 2, zz)
    wp.atomic_add(h, v, 3, xy)
    wp.atomic_add(h, v, 4, xz)
    wp.atomic_add(h, v, 5, yz)


@wp.func
def _cubic_contact_stiffness(distance: float, radius: float, stiffness: float):
    """d(load)/d(pen) of contact.contact_potential with load = k pen^2 / radius."""
    penetration = radius - distance
    if penetration <= 0.0:
        return 0.0
    return 2.0 * stiffness * penetration / radius


@wp.func
def _ipc_contact_stiffness(distance: float, radius: float, stiffness: float, barrier_eps: float):
    """d^2 V / d d^2 of contact.ipc_contact_potential (log-barrier region and C^2 continuation)."""
    if distance >= radius or stiffness <= 0.0:
        return 0.0
    d_min = barrier_eps * radius
    coeff = stiffness / 3.0
    pen = radius - distance
    if distance >= d_min:
        neg_log = -wp.log(distance / radius)
        return coeff * (2.0 * neg_log + 4.0 * pen / distance + pen * pen / (distance * distance))
    pen_m = radius - d_min
    neg_log_m = -wp.log(barrier_eps)
    return coeff * (2.0 * neg_log_m + 4.0 * pen_m / d_min + pen_m * pen_m / (d_min * d_min))


@wp.func
def _contact_stiffness_mode(distance: float, radius: float, stiffness: float, mode: int, barrier_eps: float, cloth: bool):
    """Normal stiffness d(load)/d(penetration) for the contact model selected by ``CONTACT_MODEL_IDS``.

    Body contact uses the IPC barrier only for ``ipc`` (mode 1), cloth contact for ``ipc`` and ``ipc_cloth``
    (modes 1 and 2); everything else is the cubic potential, mirroring ``contact.py``.
    """
    use_ipc = mode == 1 or (cloth and mode == 2)
    if use_ipc:
        return _ipc_contact_stiffness(distance, radius, stiffness, barrier_eps)
    return _cubic_contact_stiffness(distance, radius, stiffness)


@wp.func
def _friction_hessian_sym6(relative: wp.vec3, normal: wp.vec3, friction_load: float, epsilon: float, majorizer: int):
    """Exact globally PSD 3x3 tangential Hessian (or isotropic MM quadratic majorizer when ``majorizer != 0``).

    For ``W(t) = f_0(||t||)`` with ``t = (I - n n^T) relative`` and frozen normal load ``L = friction_load``,
    the exact Hessian in orthonormal tangent frame ``{e1, e2}`` (with ``e1 = t / ||t||``, ``e2 = n x e1``) is:
      - stick (``d <= 1e-6 * eps``): ``(2 L / eps) * (I - n n^T)``
      - transition (``0 < d < eps``): ``f_0''(d) e1 e1^T + (f_0'(d) / d) e2 e2^T``
      - slip (``d >= eps``): ``(L / d) e2 e2^T`` (singular along ``e1 = t / ||t||``)
    When ``majorizer != 0``, returns the tightest globally valid isotropic MM quadratic majorizer
    ``s1 * (I - n n^T) >= nabla^2 W(t)`` with ``s1 = f_0'(d) / d`` (eliminating slip-direction overshoot).
    """
    if friction_load <= 0.0 or epsilon <= 0.0:
        return float(0.0), float(0.0), float(0.0), float(0.0), float(0.0), float(0.0)
    n_sq = wp.dot(normal, normal)
    if n_sq <= 0.0:
        return float(0.0), float(0.0), float(0.0), float(0.0), float(0.0), float(0.0)
    n = normal / wp.sqrt(n_sq)
    tangent = relative - wp.dot(relative, n) * n
    dist = wp.length(tangent)
    if majorizer != 0:
        s_mm = float(0.0)
        if dist <= 1.0e-6 * epsilon:
            s_mm = 2.0 * friction_load / epsilon
        elif dist < epsilon:
            s_mm = (friction_load / epsilon) * (2.0 - dist / epsilon)
        else:
            s_mm = friction_load / dist
        return (
            s_mm * (1.0 - n[0] * n[0]),
            s_mm * (1.0 - n[1] * n[1]),
            s_mm * (1.0 - n[2] * n[2]),
            -s_mm * n[0] * n[1],
            -s_mm * n[0] * n[2],
            -s_mm * n[1] * n[2],
        )
    s1 = float(0.0)
    s2 = float(0.0)
    e1 = wp.vec3(0.0)
    e2 = wp.vec3(0.0)
    if dist <= 1.0e-6 * epsilon:
        k_stick = 2.0 * friction_load / epsilon
        s1 = k_stick
        s2 = k_stick
        ref = wp.vec3(1.0, 0.0, 0.0)
        if wp.abs(n[0]) >= 0.9:
            ref = wp.vec3(0.0, 1.0, 0.0)
        u = wp.cross(n, ref)
        u_len = wp.length(u)
        if u_len > 0.0:
            e1 = u / u_len
            v = wp.cross(n, e1)
            v_len = wp.length(v)
            if v_len > 0.0:
                e2 = v / v_len
    else:
        if dist < epsilon:
            ratio = dist / epsilon
            s1 = (friction_load / epsilon) * (2.0 - ratio)
            s2 = (2.0 * friction_load / epsilon) * (1.0 - ratio)
        else:
            s1 = friction_load / dist
            s2 = float(0.0)
        t_dir = tangent / dist
        t_dir = t_dir - wp.dot(t_dir, n) * n
        t_len = wp.length(t_dir)
        if t_len > 0.0:
            e1 = t_dir / t_len
            b_dir = wp.cross(n, e1)
            b_len = wp.length(b_dir)
            if b_len > 0.0:
                e2 = b_dir / b_len
    xx = s2 * e1[0] * e1[0] + s1 * e2[0] * e2[0]
    yy = s2 * e1[1] * e1[1] + s1 * e2[1] * e2[1]
    zz = s2 * e1[2] * e1[2] + s1 * e2[2] * e2[2]
    xy = s2 * e1[0] * e1[1] + s1 * e2[0] * e2[1]
    xz = s2 * e1[0] * e1[2] + s1 * e2[0] * e2[2]
    yz = s2 * e1[1] * e1[2] + s1 * e2[1] * e2[2]
    return xx, yy, zz, xy, xz, yz


@wp.func
def _jn_direction(f0: wp.vec3, f1: wp.vec3, w: wp.vec2, v: wp.vec3):
    """Directional derivative of ``J n_a = w0 u0 + w1 u1`` (``u0 = f1 x c``, ``u1 = c x f0``, ``c = f0 x f1``)."""
    f0f1 = wp.dot(f0, f1)
    f0v = wp.dot(f0, v)
    f1v = wp.dot(f1, v)
    # d u0 / d f0 [v] = v |f1|^2 - f1 (f1 . v)
    du0_f0 = v * wp.dot(f1, f1) - f1 * f1v
    # d u0 / d f1 [v] = 2 f0 (f1 . v) - v (f0 . f1) - f1 (f0 . v)
    du0_f1 = 2.0 * f0 * f1v - v * f0f1 - f1 * f0v
    # d u1 / d f1 [v] = v |f0|^2 - f0 (f0 . v)
    du1_f1 = v * wp.dot(f0, f0) - f0 * f0v
    # d u1 / d f0 [v] = 2 f1 (f0 . v) - v (f0 . f1) - f0 (f1 . v)
    du1_f0 = 2.0 * f1 * f0v - v * f0f1 - f0 * f1v
    return w[0] * (w[0] * du0_f0 + w[1] * du0_f1) + w[1] * (w[0] * du1_f0 + w[1] * du1_f1)


@wp.func
def _second_j_matrix(f0: wp.vec3, f1: wp.vec3, w: wp.vec2):
    """``S_a = d(J n_a)/dx_a`` as a symmetric 3x3 matrix (columns are directional derivatives)."""
    c0 = _jn_direction(f0, f1, w, wp.vec3(1.0, 0.0, 0.0))
    c1 = _jn_direction(f0, f1, w, wp.vec3(0.0, 1.0, 0.0))
    c2 = _jn_direction(f0, f1, w, wp.vec3(0.0, 0.0, 1.0))
    m = wp.matrix_from_cols(c0, c1, c2)
    return 0.5 * (m + wp.transpose(m))


@wp.func
def _corner_block(
    v: int, f0: wp.vec3, f1: wp.vec3, ratio: float, determinant: float, w: wp.vec2,
    area: float, mu: float, bulk: float, geometric: int, hess6: wp.array2d[float],
):
    u0, u1 = wp.cross(f1, wp.cross(f0, f1)), wp.cross(wp.cross(f0, f1), f0)
    jn = w[0] * u0 + w[1] * u1
    weight = w[0] * w[0] + w[1] * w[1]
    if geometric != 0 and determinant >= _DET_FLOOR:
        # Use exact n_a = jn / ratio consistently for both GN and geometric stiffness when J >= 1e-10.
        true_n = jn / ratio
        xx, yy, zz, xy, xz, yz = _outer_sym6(true_n, area * bulk, area * mu * weight)
        # Exact geometric stiffness of psi(J): area * psi_J * D_a with D_a = (S_a - n_a n_a^T) / J.
        psi_j = bulk * (ratio - 1.0) - mu
        s = _second_j_matrix(f0, f1, w)
        scale = area * psi_j / ratio
        xx += scale * (s[0, 0] - true_n[0] * true_n[0])
        yy += scale * (s[1, 1] - true_n[1] * true_n[1])
        zz += scale * (s[2, 2] - true_n[2] * true_n[2])
        xy += scale * (s[0, 1] - true_n[0] * true_n[1])
        xz += scale * (s[0, 2] - true_n[0] * true_n[2])
        yz += scale * (s[1, 2] - true_n[1] * true_n[2])
    else:
        n = jn / wp.max(ratio, J_FLOOR)
        xx, yy, zz, xy, xz, yz = _outer_sym6(n, area * bulk, area * mu * weight)
    _atomic_add_sym6(hess6, v, xx, yy, zz, xy, xz, yz)


@wp.func
def _bending_theta_gradient(x0: wp.vec3, x1: wp.vec3, x2: wp.vec3, x3: wp.vec3):
    """``h_a = dtheta / dx_a`` for the 4 hinge vertices (same chain rule as ``kernels.bending``).

    ``kernels.bending`` returns ``weight * theta * h_a``; the Gauss-Newton block needs ``h_a`` itself.
    """
    a, b, c, d = x2 - x0, x3 - x0, x3 - x1, x2 - x1
    first, second, edge = wp.cross(a, b), wp.cross(c, d), x3 - x2
    al, bl, el = wp.length(first), wp.length(second), wp.length(edge)
    zero = wp.vec3(0.0)
    if al < 1.0e-6 or bl < 1.0e-6 or el < 1.0e-6:
        return False, zero, zero, zero, zero
    n1, n2, tangent = first / al, second / bl, edge / el
    cross = wp.cross(n1, n2)
    cosine, sine = wp.dot(n1, n2), wp.dot(tangent, cross)
    inv = 1.0 / (cosine * cosine + sine * sine)
    dc, ds = -sine * inv, cosine * inv
    g1 = normal_derivative(n1, al, dc * n2 + ds * wp.cross(n2, tangent))
    g2 = normal_derivative(n2, bl, dc * n1 + ds * wp.cross(tangent, n1))
    ge = normal_derivative(tangent, el, ds * cross)
    ga, gb, gc, gd = wp.cross(b, g1), wp.cross(g1, a), wp.cross(d, g2), wp.cross(g2, c)
    return True, -ga - gb, -gc - gd, ga + gd - ge, gb + gc + ge


# ---------------------------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------------------------


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _vertex_inertia_body_contact_kernel(
    x: wp.array[wp.vec3],
    current: wp.array[wp.vec3],
    mass: wp.array[float],
    dt: float,
    points: wp.array2d[wp.vec3],
    body_displacement: wp.array2d[wp.vec3],
    normals: wp.array2d[wp.vec3],
    body_radius: float,
    body_stiffness: float,
    body_friction: float,
    friction_eps: float,
    friction_majorizer: int,
    contact_mode: int,
    barrier_eps: float,
    hess6: wp.array2d[float],
    inertia_diag: wp.array[float],
):
    i = wp.tid()
    inertia = mass[i] / (dt * dt)
    xx = float(inertia)
    yy = float(inertia)
    zz = float(inertia)
    xy = float(0.0)
    xz = float(0.0)
    yz = float(0.0)
    for shape in range(normals.shape[1]):
        normal = normals[i, shape]
        if wp.dot(normal, normal) > 0.0:
            gap = wp.dot(x[i] - points[i, shape], normal)
            stiffness = _contact_stiffness_mode(gap, body_radius, body_stiffness, contact_mode, barrier_eps, False)
            if stiffness > 0.0:
                xx += stiffness * normal[0] * normal[0]
                yy += stiffness * normal[1] * normal[1]
                zz += stiffness * normal[2] * normal[2]
                xy += stiffness * normal[0] * normal[1]
                xz += stiffness * normal[0] * normal[2]
                yz += stiffness * normal[1] * normal[2]
                if body_friction > 0.0 and friction_eps > 0.0:
                    _, load = contact_potential_mode(gap, body_radius, body_stiffness, contact_mode, barrier_eps)
                    if load > 0.0:
                        rel = wp.vec3(0.0)
                        if current.shape[0] > 0:
                            rel = x[i] - current[i]
                        if body_displacement.shape[0] > 0:
                            rel = rel - body_displacement[i, shape]
                        fxx, fyy, fzz, fxy, fxz, fyz = _friction_hessian_sym6(
                            rel, normal, body_friction * load, friction_eps, friction_majorizer
                        )
                        xx += fxx
                        yy += fyy
                        zz += fzz
                        xy += fxy
                        xz += fxz
                        yz += fyz
    inertia_diag[i] = inertia
    hess6[i, 0] = xx
    hess6[i, 1] = yy
    hess6[i, 2] = zz
    hess6[i, 3] = xy
    hess6[i, 4] = xz
    hess6[i, 5] = yz


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _body_contact_add_blocks_kernel(
    x: wp.array[wp.vec3],
    current: wp.array[wp.vec3],
    points: wp.array2d[wp.vec3],
    body_displacement: wp.array2d[wp.vec3],
    normals: wp.array2d[wp.vec3],
    body_radius: float,
    body_stiffness: float,
    body_friction: float,
    friction_eps: float,
    friction_majorizer: int,
    contact_mode: int,
    barrier_eps: float,
    hess6: wp.array2d[float],
):
    i = wp.tid()
    for shape in range(normals.shape[1]):
        normal = normals[i, shape]
        if wp.dot(normal, normal) > 0.0:
            gap = wp.dot(x[i] - points[i, shape], normal)
            stiffness = _contact_stiffness_mode(gap, body_radius, body_stiffness, contact_mode, barrier_eps, False)
            if stiffness > 0.0:
                dxx = stiffness * normal[0] * normal[0]
                dyy = stiffness * normal[1] * normal[1]
                dzz = stiffness * normal[2] * normal[2]
                dxy = stiffness * normal[0] * normal[1]
                dxz = stiffness * normal[0] * normal[2]
                dyz = stiffness * normal[1] * normal[2]
                if body_friction > 0.0 and friction_eps > 0.0:
                    _, load = contact_potential_mode(gap, body_radius, body_stiffness, contact_mode, barrier_eps)
                    if load > 0.0:
                        rel = wp.vec3(0.0)
                        if current.shape[0] > 0:
                            rel = x[i] - current[i]
                        if body_displacement.shape[0] > 0:
                            rel = rel - body_displacement[i, shape]
                        fxx, fyy, fzz, fxy, fxz, fyz = _friction_hessian_sym6(
                            rel, normal, body_friction * load, friction_eps, friction_majorizer
                        )
                        dxx += fxx
                        dyy += fyy
                        dzz += fzz
                        dxy += fxy
                        dxz += fxz
                        dyz += fyz
                hess6[i, 0] += dxx
                hess6[i, 1] += dyy
                hess6[i, 2] += dzz
                hess6[i, 3] += dxy
                hess6[i, 4] += dxz
                hess6[i, 5] += dyz


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _stretch_bend_blocks_kernel(
    x: wp.array[wp.vec3],
    faces: wp.array2d[wp.int32],
    dm: wp.array3d[float],
    area: wp.array[float],
    hinges: wp.array2d[wp.int32],
    bending_weight: wp.array[float],
    mu: float,
    bulk: float,
    geometric: int,
    hess6: wp.array2d[float],
):
    idx = wp.tid()
    if idx < faces.shape[0]:
        i, j, k = faces[idx, 0], faces[idx, 1], faces[idx, 2]
        a, b = x[j] - x[i], x[k] - x[i]
        f0, f1 = a * dm[idx, 0, 0] + b * dm[idx, 1, 0], a * dm[idx, 0, 1] + b * dm[idx, 1, 1]
        cross = wp.cross(f0, f1)
        determinant = wp.dot(cross, cross)
        ratio = wp.sqrt(wp.max(determinant, 0.0))
        w1 = wp.vec2(dm[idx, 0, 0], dm[idx, 0, 1])
        w2 = wp.vec2(dm[idx, 1, 0], dm[idx, 1, 1])
        w0 = -(w1 + w2)
        _corner_block(i, f0, f1, ratio, determinant, w0, area[idx], mu, bulk, geometric, hess6)
        _corner_block(j, f0, f1, ratio, determinant, w1, area[idx], mu, bulk, geometric, hess6)
        _corner_block(k, f0, f1, ratio, determinant, w2, area[idx], mu, bulk, geometric, hess6)
    if idx < hinges.shape[0]:
        h0, h1, h2, h3 = hinges[idx, 0], hinges[idx, 1], hinges[idx, 2], hinges[idx, 3]
        ok, hi, hj, hk, hl = _bending_theta_gradient(x[h0], x[h1], x[h2], x[h3])
        if ok:
            weight = bending_weight[idx]
            xx, yy, zz, xy, xz, yz = _outer_sym6(hi, weight, 0.0)
            _atomic_add_sym6(hess6, h0, xx, yy, zz, xy, xz, yz)
            xx, yy, zz, xy, xz, yz = _outer_sym6(hj, weight, 0.0)
            _atomic_add_sym6(hess6, h1, xx, yy, zz, xy, xz, yz)
            xx, yy, zz, xy, xz, yz = _outer_sym6(hk, weight, 0.0)
            _atomic_add_sym6(hess6, h2, xx, yy, zz, xy, xz, yz)
            xx, yy, zz, xy, xz, yz = _outer_sym6(hl, weight, 0.0)
            _atomic_add_sym6(hess6, h3, xx, yy, zz, xy, xz, yz)


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _cloth_pair_contact_blocks_kernel(
    x: wp.array[wp.vec3],
    current: wp.array[wp.vec3],
    faces: wp.array2d[wp.int32],
    edges: wp.array2d[wp.int32],
    vertices: wp.array[wp.int32],
    face_ids: wp.array[wp.int32],
    first_edges: wp.array[wp.int32],
    second_edges: wp.array[wp.int32],
    radius: float,
    stiffness: float,
    cloth_friction: float,
    friction_eps: float,
    friction_majorizer: int,
    edge_epsilon: float,
    contact_mode: int,
    barrier_eps: float,
    pair_counts: wp.array[int],
    hess6: wp.array2d[float],
):
    pair = wp.tid()
    vertex_count = vertices.shape[0]
    valid = True
    if pair_counts.shape[0] > 0:
        if pair < vertex_count:
            valid = pair < int(pair_counts[0])
        else:
            valid = (pair - vertex_count) < int(pair_counts[1])
    if valid and pair < vertex_count:
        vertex = int(vertices[pair])
        valid = vertex >= 0 and vertex < x.shape[0]
    if valid:
        hit, separation, ids, weights = _resolve_cloth_pair(
            pair, vertex_count, x, faces, edges, vertices, face_ids, first_edges, second_edges, radius, edge_epsilon)
        if hit:
            distance = wp.length(separation)
            if wp.isfinite(distance) and distance > 0.0 and distance < radius:
                stiffness_eff = _contact_stiffness_mode(distance, radius, stiffness, contact_mode, barrier_eps, True)
                normal = separation / distance
                bxx, byy, bzz, bxy, bxz, byz = _outer_sym6(normal, stiffness_eff, 0.0)
                if cloth_friction > 0.0 and friction_eps > 0.0:
                    _, load = cloth_contact_potential_mode(distance, radius, stiffness, contact_mode, barrier_eps)
                    if load > 0.0:
                        rel = wp.vec3(0.0)
                        if current.shape[0] > 0:
                            for corner in range(4):
                                rel += weights[corner] * (x[ids[corner]] - current[ids[corner]])
                        fxx, fyy, fzz, fxy, fxz, fyz = _friction_hessian_sym6(
                            rel, normal, cloth_friction * load, friction_eps, friction_majorizer
                        )
                        bxx += fxx
                        byy += fyy
                        bzz += fzz
                        bxy += fxy
                        bxz += fxz
                        byz += fyz
                for corner in range(4):
                    cid = ids[corner]
                    if cid >= 0 and cid < hess6.shape[0]:
                        w2 = weights[corner] * weights[corner]
                        _atomic_add_sym6(hess6, cid, w2 * bxx, w2 * byy, w2 * bzz, w2 * bxy, w2 * bxz, w2 * byz)


# ---------------------------------------------------------------------------------------------
# Packing helpers
# ---------------------------------------------------------------------------------------------


def sym6_to_matrix(hess6: torch.Tensor) -> torch.Tensor:
    """Unpack ``(..., 6)`` blocks ``(xx, yy, zz, xy, xz, yz)`` into ``(..., 3, 3)`` symmetric matrices."""
    xx, yy, zz, xy, xz, yz = hess6.unbind(-1)
    row0 = torch.stack((xx, xy, xz), dim=-1)
    row1 = torch.stack((xy, yy, yz), dim=-1)
    row2 = torch.stack((xz, yz, zz), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


def matrix_to_sym6(matrix: torch.Tensor) -> torch.Tensor:
    """Pack ``(..., 3, 3)`` symmetric matrices into ``(..., 6)`` ``(xx, yy, zz, xy, xz, yz)``."""
    return torch.stack(
        (matrix[..., 0, 0], matrix[..., 1, 1], matrix[..., 2, 2], matrix[..., 0, 1], matrix[..., 0, 2], matrix[..., 1, 2]),
        dim=-1,
    )


def min_eigenvalue(hess6: torch.Tensor) -> torch.Tensor:
    """Smallest eigenvalue of every packed 3x3 block, ``(...)``."""
    return torch.linalg.eigvalsh(sym6_to_matrix(hess6)).min(dim=-1).values


def spd_floor_sym6(hess6: torch.Tensor, floor: float) -> torch.Tensor:
    """Clamp every block's eigenvalues to ``>= floor * max(|lambda|)`` (keeps strictly SPD when ``floor > 0``)."""
    matrix = sym6_to_matrix(hess6)
    evals, evecs = torch.linalg.eigh(matrix)
    scale = evals.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    evals = torch.maximum(evals, floor * scale)
    return matrix_to_sym6((evecs * evals.unsqueeze(-2)) @ evecs.transpose(-1, -2))


def friction_hessian_sym6(
    relative: torch.Tensor,
    normal: torch.Tensor,
    friction_load: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    """Exact globally PSD 3x3 tangential friction Hessian blocks ``(..., 6)`` matching ``contact.friction_work``.

    Works in both ``float32`` and ``float64`` across stick, transition, and slip regimes:
      - stick (``d <= tol * eps``): ``(2 L / eps) * (I - n n^T)``
      - transition (``0 < d < eps``): ``(2 L / eps) (1 - d/eps) t_hat t_hat^T + (L / eps) (2 - d/eps) b_hat b_hat^T``
      - slip (``d >= eps``): ``(L / d) b_hat b_hat^T``
    where ``t_hat = t / ||t||`` and ``b_hat = n x t_hat``.
    """
    dtype = relative.dtype
    device = relative.device
    out_shape = (*relative.shape[:-1], 6)
    if epsilon <= 0.0:
        return torch.zeros(out_shape, dtype=dtype, device=device)

    n_norm = normal.norm(dim=-1, keepdim=True)
    valid_n = n_norm.squeeze(-1) > 0.0
    n = torch.where(valid_n.unsqueeze(-1), normal / n_norm.clamp_min(1e-30), torch.zeros_like(normal))
    active = valid_n & (friction_load > 0.0)

    tangent = relative - (relative * n).sum(dim=-1, keepdim=True) * n
    dist = tangent.norm(dim=-1)
    tol = 1e-12 if dtype == torch.float64 else 1e-6
    is_stick = dist <= tol * epsilon
    is_trans = (~is_stick) & (dist < epsilon)

    # Orthonormal tangent frame {e1, e2} orthogonal to n in every regime
    ref_x = torch.zeros_like(n)
    ref_x[..., 0] = 1.0
    ref_y = torch.zeros_like(n)
    ref_y[..., 1] = 1.0
    ref = torch.where(n[..., 0:1].abs() >= 0.9, ref_y, ref_x)
    u_stick = torch.linalg.cross(n, ref, dim=-1)
    u_stick = u_stick / u_stick.norm(dim=-1, keepdim=True).clamp_min(1e-30)

    t_dir = tangent / dist.clamp_min(1e-30).unsqueeze(-1)
    t_dir = t_dir - (t_dir * n).sum(dim=-1, keepdim=True) * n
    t_dir = t_dir / t_dir.norm(dim=-1, keepdim=True).clamp_min(1e-30)

    e1 = torch.where(is_stick.unsqueeze(-1), u_stick, t_dir)
    e2 = torch.linalg.cross(n, e1, dim=-1)
    e2 = e2 / e2.norm(dim=-1, keepdim=True).clamp_min(1e-30)

    k_stick = (2.0 / epsilon) * friction_load
    ratio = (dist / epsilon).clamp(0.0, 1.0)
    s1_trans = (friction_load / epsilon) * (2.0 - ratio)
    s2_trans = (2.0 * friction_load / epsilon) * (1.0 - ratio)
    s1_slip = friction_load / dist.clamp_min(1e-30)
    zero = torch.zeros_like(friction_load)

    s1 = torch.where(is_stick, k_stick, torch.where(is_trans, s1_trans, s1_slip))
    s2 = torch.where(is_stick, k_stick, torch.where(is_trans, s2_trans, zero))
    s1 = torch.where(active, s1, zero)
    s2 = torch.where(active, s2, zero)

    xx = s2 * e1[..., 0] * e1[..., 0] + s1 * e2[..., 0] * e2[..., 0]
    yy = s2 * e1[..., 1] * e1[..., 1] + s1 * e2[..., 1] * e2[..., 1]
    zz = s2 * e1[..., 2] * e1[..., 2] + s1 * e2[..., 2] * e2[..., 2]
    xy = s2 * e1[..., 0] * e1[..., 1] + s1 * e2[..., 0] * e2[..., 1]
    xz = s2 * e1[..., 0] * e1[..., 2] + s1 * e2[..., 0] * e2[..., 2]
    yz = s2 * e1[..., 1] * e1[..., 2] + s1 * e2[..., 1] * e2[..., 2]
    return torch.stack((xx, yy, zz, xy, xz, yz), dim=-1)


# ---------------------------------------------------------------------------------------------
# Static per-model / per-group caches
# ---------------------------------------------------------------------------------------------


class _StaticTopology:
    """Warp views of the static cloth arrays (mass, faces, dm, area, hinges, weights, edges)."""

    def __init__(self, mass, faces, dm_inverse, face_area, hinges, bending_weight, edges):
        # Keep backing tensors alive for the static Warp array views.
        self.tensors = (
            mass.contiguous(),
            faces.to(torch.int32).contiguous(),
            dm_inverse.contiguous(),
            face_area.contiguous(),
            hinges.to(torch.int32).contiguous(),
            bending_weight.contiguous(),
            edges.to(torch.int32).contiguous(),
        )
        m, f, dm, a, h, bw, e = self.tensors
        self.vertex_count = len(m)
        self.face_count = len(f)
        self.hinge_count = len(h)
        self.edge_count = len(e)
        wp.init()
        self.mass = from_torch(m)
        self.faces = from_torch(f)
        self.dm = from_torch(dm)
        self.area = from_torch(a)
        self.hinges = from_torch(h)
        self.bending_weight = from_torch(bw)
        self.edges = from_torch(e)
        self.empty_planes = from_torch(m.new_empty((0, 0, 3)), dtype=wp.vec3)
        self.empty_vec3 = from_torch(m.new_empty((0, 3)), dtype=wp.vec3)
        self.empty_indices = from_torch(f.new_empty(0))
        self.empty_counts = from_torch(f.new_empty(0))


class _ModelCache:
    def __init__(self, model):
        self.topology = _StaticTopology(
            model.vertex_mass, model.faces, model.dm_inverse, model.face_area,
            model.bending_indices, model.bending_weight, model.edges,
        )
        self.launcher = KernelLauncher()
        self.last_x: torch.Tensor | None = None
        self.last_current: torch.Tensor | None = None


_MODEL_CACHES: dict[int, tuple[weakref.ref, _ModelCache]] = {}


def _model_cache(model) -> _ModelCache:
    entry = _MODEL_CACHES.get(id(model))
    if entry is not None and entry[0]() is model:
        return entry[1]
    if len(_MODEL_CACHES) > 64:
        for key, (ref, _) in list(_MODEL_CACHES.items()):
            if ref() is None:
                del _MODEL_CACHES[key]
    cache = _ModelCache(model)
    _MODEL_CACHES[id(model)] = (weakref.ref(model), cache)
    return cache


def record_friction_reference(model, x: torch.Tensor, current: torch.Tensor) -> None:
    """Record the latest ``(x, current)`` pair from ``Energy`` so callers that omit ``current`` get exact slip."""
    entry = _MODEL_CACHES.get(id(model))
    if entry is not None and entry[0]() is model:
        cache = entry[1]
    else:
        cache = _model_cache(model)
    cache.last_x = x
    cache.last_current = current


def _resolve_current(cache: _ModelCache, x: torch.Tensor, current: torch.Tensor | None) -> torch.Tensor | None:
    if current is not None:
        return current
    last_x = cache.last_x
    last_current = cache.last_current
    if (
        last_x is not None
        and last_current is not None
        and last_x.data_ptr() == x.data_ptr()
        and last_x.shape == x.shape
        and last_x.device == x.device
    ):
        return last_current
    return None


class PackedClothTopology(_StaticTopology):
    """Concatenated static topology of a fixed group of episodes (build once per training group).

    ``episodes`` need ``solver.model``; all of them must share ``dt``, ``tri_ke``/``tri_ka``, both contact radii,
    ``contact_model`` and ``barrier_eps`` (true for every model built from one ``Material``/``PhysicsConfig``).
    Per-episode contact stiffness is not part of the topology; use ``body_stiffness``/``cloth_stiffness``.
    """

    def __init__(self, episodes):
        models = [episode.solver.model for episode in episodes]
        first = models[0]
        for model in models[1:]:
            if not _same_physics(first, model):
                raise ValueError("packed episodes must share dt, tri_ke/tri_ka, contact radii, contact_model and barrier_eps")
        self.episodes = tuple(episodes)
        self.sizes = [len(model.rest) for model in models]
        offsets = [0]
        for size in self.sizes:
            offsets.append(offsets[-1] + size)
        self.offsets = offsets
        self.face_offsets = [0]
        self.edge_offsets = [0]
        for model in models:
            self.face_offsets.append(self.face_offsets[-1] + len(model.faces))
            self.edge_offsets.append(self.edge_offsets[-1] + len(model.edges))
        device = first.rest.device

        def shifted(parts, offset, dtype=torch.int64):
            return torch.cat([part.to(device=device, dtype=dtype) + off for part, off in zip(parts, offset)])

        super().__init__(
            torch.cat([model.vertex_mass.to(device) for model in models]),
            shifted([model.faces for model in models], offsets[:-1]),
            torch.cat([model.dm_inverse.to(device) for model in models]),
            torch.cat([model.face_area.to(device) for model in models]),
            shifted([model.bending_indices for model in models], offsets[:-1]),
            torch.cat([model.bending_weight.to(device) for model in models]),
            shifted([model.edges for model in models], offsets[:-1]),
        )
        self.launcher = KernelLauncher()

    def body_planes(self):
        """Pack the per-episode ``state.body_contact`` collision planes, zero-padded to the widest episode."""
        shapes = 0
        contacts = []
        for episode in self.episodes:
            contact = getattr(episode.state, "body_contact", None)
            contacts.append(None if contact is None else contact.collision_points)
            if contacts[-1] is not None and contacts[-1].shape[1] > shapes:
                shapes = contacts[-1].shape[1]
        total = self.vertex_count
        if shapes == 0:
            return None, None
        device = self.tensors[0].device
        points = torch.zeros((total, shapes, 3), device=device)
        normals = torch.zeros((total, shapes, 3), device=device)
        for episode, offset, size, planes in zip(self.episodes, self.offsets, self.sizes, contacts):
            contact = episode.state.body_contact
            if planes is None:
                continue
            points[offset:offset + size, :planes.shape[1]] = planes
            normals[offset:offset + size, :planes.shape[1]] = contact.collision_normals
        return points, normals

    def body_displacements(self):
        """Pack the per-episode ``state.body_contact.collision_displacement``, zero-padded to the widest episode."""
        shapes = 0
        disps = []
        for episode in self.episodes:
            contact = getattr(episode.state, "body_contact", None)
            disp = None if contact is None else getattr(contact, "collision_displacement", None)
            disps.append(disp)
            if disp is not None and disp.shape[1] > shapes:
                shapes = disp.shape[1]
        if shapes == 0:
            return None
        device = self.tensors[0].device
        out = torch.zeros((self.vertex_count, shapes, 3), device=device)
        for offset, size, disp in zip(self.offsets, self.sizes, disps):
            if disp is None:
                continue
            out[offset:offset + size, :disp.shape[1]] = disp
        return out

    def current_positions(self):
        """Pack per-episode ``state.positions`` if available on every episode."""
        device = self.tensors[0].device
        parts = []
        for episode in self.episodes:
            pos = getattr(episode.state, "positions", None)
            if pos is None:
                return None
            parts.append(pos.to(device=device, dtype=torch.float32))
        return torch.cat(parts, dim=0).contiguous() if parts else None

    def cloth_pairs(self):
        """Pack the per-episode collision pairs of episodes with ``cloth_contact`` enabled."""
        device = self.tensors[0].device
        parts = [[], [], [], []]
        for episode, offset, face_offset, edge_offset in zip(
            self.episodes, self.offsets, self.face_offsets, self.edge_offsets,
        ):
            if not getattr(episode, "cloth_contact", True):
                continue
            snapshot = getattr(episode.state, "collision_snapshot", None)
            if snapshot is None:
                continue
            pairs = snapshot.contacts
            parts[0].append(pairs.vertex_ids.to(device=device, dtype=torch.int32) + offset)
            parts[1].append(pairs.face_ids.to(device=device, dtype=torch.int32) + face_offset)
            parts[2].append(pairs.edge_a.to(device=device, dtype=torch.int32) + edge_offset)
            parts[3].append(pairs.edge_b.to(device=device, dtype=torch.int32) + edge_offset)
        empty = self.tensors[1].new_empty(0)
        return tuple(torch.cat(part).contiguous() if part else empty for part in parts)


def _same_physics(first, second) -> bool:
    a, b = first.config, second.config
    return (
        a.dt == b.dt
        and first.material.tri_ke == second.material.tri_ke
        and first.material.tri_ka == second.material.tri_ka
        and a.body_contact_radius == b.body_contact_radius
        and a.body_contact_stiffness == b.body_contact_stiffness
        and a.cloth_contact_radius == b.cloth_contact_radius
        and a.cloth_contact_stiffness == b.cloth_contact_stiffness
        and a.contact_model == b.contact_model
        and a.barrier_eps == b.barrier_eps
        and a.friction_eps == b.friction_eps
        and first.material.friction == second.material.friction
        and first.material.cloth_friction == second.material.cloth_friction
    )


def _stretching_coefficients(material):
    """Same split as ``physical._stretching_coefficients`` (bulk = tri_ka + tri_ke)."""
    return material.tri_ke, material.tri_ka + material.tri_ke


def _pair_arrays(pairs, topology):
    """Warp views of ``ContactPairs`` fields or of a ``(vertex_ids, face_ids, edge_a, edge_b)`` tensor tuple."""
    if pairs is None:
        return [topology.empty_indices] * 4
    device = topology.tensors[0].device
    if isinstance(pairs, ContactPairs):
        pairs = pairs.tensors()
    return [from_torch(tensor.to(device=device, dtype=torch.int32).contiguous()) for tensor in pairs]


# ---------------------------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------------------------


@torch.no_grad()
def _evaluate(
    launcher: KernelLauncher,
    topology: _StaticTopology,
    x: torch.Tensor,
    points: torch.Tensor | None,
    normals: torch.Tensor | None,
    pairs,
    *,
    dt: float,
    mu: float,
    bulk: float,
    body_radius: float,
    body_stiffness: float,
    cloth_radius: float,
    cloth_stiffness: float,
    contact_model: str,
    barrier_eps: float,
    edge_epsilon: float,
    geometric: bool,
    current: torch.Tensor | None = None,
    body_displacement: torch.Tensor | None = None,
    body_friction: float = 0.0,
    cloth_friction: float = 0.0,
    friction_eps: float = 0.0,
    friction_majorizer: bool = False,
    pair_counts: torch.Tensor | None = None,
    out: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if contact_model not in CONTACT_MODEL_IDS:
        raise ValueError(f"Unknown contact_model: {contact_model!r}")
    x = x.detach().to(torch.float32).contiguous()
    if len(x) != topology.vertex_count:
        raise ValueError(f"x has {len(x)} vertices but the topology has {topology.vertex_count}")
    count = topology.vertex_count
    if out is None:
        hess6 = x.new_empty((count, 6))
        inertia_diag = x.new_empty((count,))
    else:
        # Static buffers (CUDA Graph / lagged Hessian): write in place, never reallocate.
        hess6, inertia_diag = out
        if tuple(hess6.shape) != (count, 6) or tuple(inertia_diag.shape) != (count,):
            raise ValueError(
                f"out buffers must be ({count}, 6) and ({count},), got {tuple(hess6.shape)} and {tuple(inertia_diag.shape)}"
            )
    if points is None or len(points) == 0 or points.shape[1] == 0:
        pts_wp = topology.empty_planes
        disp_wp = topology.empty_planes
        nrms_wp = topology.empty_planes
    else:
        pts_wp = from_torch(points.to(torch.float32).contiguous(), dtype=wp.vec3)
        nrms_wp = from_torch(normals.to(torch.float32).contiguous(), dtype=wp.vec3)
        if body_displacement is not None and len(body_displacement) == len(points) and body_displacement.shape[1] == points.shape[1]:
            disp_wp = from_torch(body_displacement.to(torch.float32).contiguous(), dtype=wp.vec3)
        else:
            disp_wp = topology.empty_planes
    cur_wp = (
        topology.empty_vec3
        if current is None
        else from_torch(current.detach().to(torch.float32).contiguous(), dtype=wp.vec3)
    )
    vertex_ids, face_ids, edge_a, edge_b = _pair_arrays(pairs, topology)
    counts_wp = topology.empty_counts if pair_counts is None else from_torch(pair_counts)
    pair_count = len(vertex_ids) + len(edge_a)
    mode = CONTACT_MODEL_IDS[contact_model]
    fric_maj = 1 if friction_majorizer else 0
    device = str(x.device)

    with wp.ScopedStream(warp_stream(x.device), sync_enter=False, sync_exit=False):
        launcher.launch(
            _vertex_inertia_body_contact_kernel, count,
            inputs=[
                (x, wp.vec3), cur_wp, topology.mass, dt, pts_wp, disp_wp, nrms_wp,
                body_radius, body_stiffness, body_friction, friction_eps, fric_maj, mode, barrier_eps,
                hess6, inertia_diag,
            ], device=device,
        )
        elastic_count = max(topology.face_count, topology.hinge_count)
        if elastic_count:
            launcher.launch(
                _stretch_bend_blocks_kernel, elastic_count,
                inputs=[
                    (x, wp.vec3), topology.faces, topology.dm, topology.area, topology.hinges, topology.bending_weight,
                    mu, bulk, 1 if geometric else 0, hess6,
                ], device=device,
            )
        if pair_count and cloth_stiffness > 0.0:
            launcher.launch(
                _cloth_pair_contact_blocks_kernel, pair_count,
                inputs=[
                    (x, wp.vec3), cur_wp, topology.faces, topology.edges, vertex_ids, face_ids, edge_a, edge_b,
                    cloth_radius, cloth_stiffness, cloth_friction, friction_eps, fric_maj, edge_epsilon, mode, barrier_eps,
                    counts_wp, hess6,
                ], device=device,
            )
    return hess6, inertia_diag


@torch.no_grad()
def add_contact_hessian6(
    model,
    x: torch.Tensor,
    hess6: torch.Tensor,
    *,
    body_contact=None,
    cloth_pairs=None,
    pair_counts: torch.Tensor | None = None,
    body_stiffness: float | None = None,
    cloth_stiffness: float | None = None,
    contact_model: str | None = None,
    barrier_eps: float | None = None,
    edge_epsilon: float = 1e-5,
    current: torch.Tensor | None = None,
    body_friction: float | None = None,
    cloth_friction: float | None = None,
    friction_eps: float | None = None,
    friction_majorizer: bool = False,
) -> torch.Tensor:
    """Add body-plane and surface VT/EE normal + tangential friction 3x3 diagonal blocks into ``hess6`` in-place."""
    config = model.config
    material = model.material
    contact_model = config.contact_model if contact_model is None else contact_model
    if contact_model not in CONTACT_MODEL_IDS:
        raise ValueError(f"Unknown contact_model: {contact_model!r}")
    barrier_eps = config.barrier_eps if barrier_eps is None else float(barrier_eps)
    body_k = config.body_contact_stiffness if body_stiffness is None else float(body_stiffness)
    cloth_k = config.cloth_contact_stiffness if cloth_stiffness is None else float(cloth_stiffness)
    body_mu = float(material.friction) if body_friction is None else float(body_friction)
    # Cloth-cloth self-contact friction pairs have H_pair = (w w^T) (x) H_fric with rigid co-motion
    # nullspace 1 (sum_c w_c = 0). Adding only diagonal w_c^2 H_fric without off-diagonal coupling
    # creates a spurious world-space anchor that locks multi-layer pinched cloth co-motion; keep it
    # opt-in while enabling exact diagonal body-contact friction by default.
    cloth_mu = 0.0 if cloth_friction is None else float(cloth_friction)
    fric_smooth = (
        float(config.friction_eps) * float(config.dt)
        if friction_eps is None
        else float(friction_eps) * float(config.dt)
    )
    mode = CONTACT_MODEL_IDS[contact_model]
    has_body = body_contact is not None and body_k > 0.0 and len(body_contact.collision_points) > 0 and body_contact.collision_points.shape[1] > 0
    has_pairs = cloth_pairs is not None and cloth_k > 0.0
    if not has_body and not has_pairs:
        return hess6
    cache = _model_cache(model)
    resolved_current = _resolve_current(cache, x, current)
    if resolved_current is None:
        if (has_body and body_mu > 0.0) or (has_pairs and cloth_mu > 0.0):
            raise ValueError(
                "add_contact_hessian6 requires `current` (or a matching prior Energy evaluation) "
                "when contact friction is active; pass `current=...` or explicitly set "
                "`body_friction=0.0` / `cloth_friction=0.0`."
            )
        body_mu = 0.0
        cloth_mu = 0.0
    x = x.detach().to(torch.float32).contiguous()
    cur_wp = (
        cache.topology.empty_vec3
        if resolved_current is None
        else from_torch(resolved_current.detach().to(torch.float32).contiguous(), dtype=wp.vec3)
    )
    device = str(x.device)
    fric_maj = 1 if friction_majorizer else 0
    with wp.ScopedStream(warp_stream(x.device), sync_enter=False, sync_exit=False):
        if has_body:
            pts = from_torch(body_contact.collision_points.to(torch.float32).contiguous(), dtype=wp.vec3)
            nrms = from_torch(body_contact.collision_normals.to(torch.float32).contiguous(), dtype=wp.vec3)
            body_disp = getattr(body_contact, "collision_displacement", None)
            if body_disp is not None and len(body_disp) == len(body_contact.collision_points) and body_disp.shape[1] == body_contact.collision_points.shape[1]:
                disp_wp = from_torch(body_disp.to(torch.float32).contiguous(), dtype=wp.vec3)
            else:
                disp_wp = cache.topology.empty_planes
            cache.launcher.launch(
                _body_contact_add_blocks_kernel, len(x),
                inputs=[
                    (x, wp.vec3), cur_wp, pts, disp_wp, nrms,
                    config.body_contact_radius, body_k, body_mu, fric_smooth, fric_maj, mode, barrier_eps, hess6,
                ],
                device=device,
            )
        if has_pairs:
            vertex_ids, face_ids, edge_a, edge_b = _pair_arrays(cloth_pairs, cache.topology)
            counts_wp = cache.topology.empty_counts if pair_counts is None else from_torch(pair_counts)
            pair_count = len(vertex_ids) + len(edge_a)
            if pair_count:
                cache.launcher.launch(
                    _cloth_pair_contact_blocks_kernel, pair_count,
                    inputs=[
                        (x, wp.vec3), cur_wp, cache.topology.faces, cache.topology.edges,
                        vertex_ids, face_ids, edge_a, edge_b,
                        config.cloth_contact_radius, cloth_k, cloth_mu, fric_smooth, fric_maj, edge_epsilon,
                        mode, barrier_eps, counts_wp, hess6,
                    ], device=device,
                )
    return hess6


@torch.no_grad()
def add_cross_contact_block_hessian6(
    cloth_model,
    joint,
    combined: torch.Tensor,
    hess6: torch.Tensor,
    stiffness: float,
    *,
    previous: torch.Tensor | None = None,
    radius: float | None = None,
    friction: float = 0.0,
    friction_majorizer: bool = False,
) -> torch.Tensor:
    """Add cloth-body ``cross_contact`` VT/EE normal + friction 3x3 blocks into cloth ``hess6`` in-place."""
    pairs = joint.cross_pairs
    pair_count = len(pairs.vertex_ids) + len(pairs.edge_a)
    if not pair_count or float(stiffness) <= 0.0:
        return hess6
    config = cloth_model.config
    cache = _model_cache(cloth_model)
    r_eff = float(config.body_contact_radius if radius is None else radius)
    fric_smooth = float(config.friction_eps) * float(config.dt)
    mu = float(friction) if previous is not None else 0.0
    mode = CONTACT_MODEL_IDS[config.contact_model]
    barrier_eps = float(config.barrier_eps)
    x_f32 = combined.detach().to(torch.float32).contiguous()
    cur_wp = (
        cache.topology.empty_vec3
        if previous is None
        else from_torch(previous.detach().to(torch.float32).contiguous(), dtype=wp.vec3)
    )
    fric_maj = 1 if friction_majorizer else 0
    with wp.ScopedStream(warp_stream(hess6.device), sync_enter=False, sync_exit=False):
        cache.launcher.launch(
            _cloth_pair_contact_blocks_kernel,
            pair_count,
            inputs=[
                (x_f32, wp.vec3),
                cur_wp,
                joint.faces_wp,
                joint.edges_wp,
                pairs.vertex_ids,
                pairs.face_ids,
                pairs.edge_a,
                pairs.edge_b,
                r_eff,
                float(stiffness),
                mu,
                fric_smooth,
                fric_maj,
                float(joint.solver_config.edge_eps),
                mode,
                barrier_eps,
                cache.topology.empty_counts,
                hess6,
            ],
            device=str(hess6.device),
        )
    return hess6


def _finish(hess6: torch.Tensor, geometric: bool, spd_floor: float, *, inplace: bool = False) -> torch.Tensor:
    if geometric and spd_floor > 0.0:
        floored = spd_floor_sym6(hess6, spd_floor)
        if inplace:
            hess6.copy_(floored)
            return hess6
        return floored
    if spd_floor > 0.0:
        # Tiny relative diagonal shift prevents float32 cancellation from turning
        # stiff rank-1 contact blocks (e.g. IPC k_eff ~ 1e8) slightly negative.
        trace = hess6[:, 0] + hess6[:, 1] + hess6[:, 2]
        shift = (trace * 1e-6).clamp_min(spd_floor)
        if not inplace:
            hess6 = hess6.clone()
        hess6[:, 0] = hess6[:, 0] + shift
        hess6[:, 1] = hess6[:, 1] + shift
        hess6[:, 2] = hess6[:, 2] + shift
    return hess6


def cloth_block_hessian6(
    model,
    x: torch.Tensor,
    *,
    body_contact=None,
    cloth_pairs=None,
    body_stiffness: float | None = None,
    cloth_stiffness: float | None = None,
    contact_model: str | None = None,
    barrier_eps: float | None = None,
    geometric: bool = False,
    spd_floor: float = 1e-6,
    edge_epsilon: float = 1e-5,
    pair_counts: torch.Tensor | None = None,
    current: torch.Tensor | None = None,
    body_friction: float | None = None,
    cloth_friction: float | None = None,
    friction_eps: float | None = None,
    friction_majorizer: bool = False,
    out: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """SPD 3x3 vertex block-diagonal Hessian ``(hess6, inertia_diag)`` of the cloth incremental potential.

    ``hess6`` is ``(V, 6)`` packed ``(xx, yy, zz, xy, xz, yz)`` (see :func:`nedo.energy.tet_hessian.solve_sym3x3`)
    and sums inertia, stretching, bending and contact (normal + tangential friction) blocks;
    ``inertia_diag`` is ``(V,)`` ``= vertex_mass / dt^2``.

    Args:
        model: NeDO cloth ``Model`` (``faces``, ``dm_inverse``, ``face_area``, ``bending_indices``, ...).
        x: candidate positions ``(V, 3)`` (float32; the gradient of ``Energy`` is taken with respect to it).
        body_contact: ``BodyContact``/``ContactPlanes`` with ``collision_points``/``collision_normals`` ``(V, S, 3)``.
        cloth_pairs: ``ContactPairs`` (vertex-triangle + edge-edge candidates from the detector).
        body_stiffness / cloth_stiffness: override ``config.body_contact_stiffness`` / ``cloth_contact_stiffness``.
        contact_model / barrier_eps: override ``config.contact_model`` / ``config.barrier_eps``.
        geometric: add the exact geometric stiffness of the stretching energy (exact diagonal Hessian away from
            rest) and floor the eigenvalues to ``spd_floor * lambda_max`` so the blocks stay strictly SPD.
        spd_floor: relative eigenvalue floor used with ``geometric=True`` (``<= 0`` disables the floor).
        edge_epsilon: closest-point regularization for edge-edge pairs (``SolverConfig.edge_eps``).
        current: optional previous-step positions ``(V, 3)`` for tangential friction slip; falls back to the
            last ``(x, current)`` recorded by ``Energy`` or zero cloth displacement (stick regime).
        body_friction / cloth_friction / friction_eps: override ``material.friction`` (default for body contact),
            diagonal cloth-pair friction (defaults to ``0.0`` to avoid locking multi-layer co-motion; opt-in), and
            ``config.friction_eps`` (velocity smoothing threshold; multiplied by ``dt`` internally).
        out: optional static ``(hess6, inertia_diag)`` buffers to write into in-place (CUDA Graph capture /
            lagged Hessian reuse); when given, both returned tensors are exactly these buffers.
    """
    config, material = model.config, model.material
    contact_model = config.contact_model if contact_model is None else contact_model
    barrier_eps = config.barrier_eps if barrier_eps is None else float(barrier_eps)
    body_k = config.body_contact_stiffness if body_stiffness is None else float(body_stiffness)
    cloth_k = config.cloth_contact_stiffness if cloth_stiffness is None else float(cloth_stiffness)
    body_mu = float(material.friction) if body_friction is None else float(body_friction)
    # Cloth-cloth self-contact friction pairs have H_pair = (w w^T) (x) H_fric with rigid co-motion
    # nullspace 1 (sum_c w_c = 0). Adding only diagonal w_c^2 H_fric without off-diagonal coupling
    # creates a spurious world-space anchor that locks multi-layer pinched cloth co-motion; keep it
    # opt-in while enabling exact diagonal body-contact friction by default.
    cloth_mu = 0.0 if cloth_friction is None else float(cloth_friction)
    fric_smooth = (
        float(config.friction_eps) * float(config.dt)
        if friction_eps is None
        else float(friction_eps) * float(config.dt)
    )
    mu, bulk = _stretching_coefficients(material)
    cache = _model_cache(model)
    resolved_current = _resolve_current(cache, x, current)
    if resolved_current is None:
        body_mu = 0.0
        cloth_mu = 0.0
    points = normals = body_disp = None
    if body_contact is not None and body_k > 0.0:
        points, normals = body_contact.collision_points, body_contact.collision_normals
        body_disp = getattr(body_contact, "collision_displacement", None)
    if cloth_pairs is not None and cloth_k <= 0.0:
        cloth_pairs = None
    hess6, inertia_diag = _evaluate(
        cache.launcher, cache.topology, x, points, normals, cloth_pairs,
        dt=config.dt, mu=mu, bulk=bulk, body_radius=config.body_contact_radius, body_stiffness=body_k,
        cloth_radius=config.cloth_contact_radius, cloth_stiffness=cloth_k, contact_model=contact_model,
        barrier_eps=barrier_eps, edge_epsilon=edge_epsilon, geometric=geometric,
        current=resolved_current, body_displacement=body_disp,
        body_friction=body_mu, cloth_friction=cloth_mu, friction_eps=fric_smooth,
        friction_majorizer=friction_majorizer,
        pair_counts=pair_counts, out=out,
    )
    return _finish(hess6, geometric, spd_floor, inplace=out is not None), inertia_diag


def cloth_block_hessian6_packed(
    episodes,
    x_packed: torch.Tensor,
    body_stiffness: float | None = None,
    cloth_stiffness: float | None = None,
    *,
    topology: PackedClothTopology | None = None,
    contact_model: str | None = None,
    barrier_eps: float | None = None,
    geometric: bool = False,
    spd_floor: float = 1e-6,
    edge_epsilon: float = 1e-5,
    pair_counts: torch.Tensor | None = None,
    current_packed: torch.Tensor | None = None,
    body_friction: float | None = None,
    cloth_friction: float | None = None,
    friction_eps: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched :func:`cloth_block_hessian6` for a packed group of episodes (single kernel launches).

    ``episodes`` need ``solver.model``, ``state.body_contact`` (or ``None``), ``state.collision_snapshot.contacts``
    (or ``None``) and the optional flag ``cloth_contact`` (default ``True``) exactly like the training batch.
    ``x_packed`` is the concatenated candidate ``(sum_e V_e, 3)``.  Returns packed ``(hess6, inertia_diag)``.
    Pass a prebuilt :class:`PackedClothTopology` as ``topology`` to avoid re-concatenating the static arrays.
    """
    if not episodes:
        raise ValueError("episodes must not be empty")
    topology = PackedClothTopology(episodes) if topology is None else topology
    if len(x_packed) != topology.vertex_count:
        raise ValueError(f"x_packed has {len(x_packed)} vertices but the packed topology has {topology.vertex_count}")
    config, material = topology.episodes[0].solver.model.config, topology.episodes[0].solver.model.material
    contact_model = config.contact_model if contact_model is None else contact_model
    barrier_eps = config.barrier_eps if barrier_eps is None else float(barrier_eps)
    body_k = config.body_contact_stiffness if body_stiffness is None else float(body_stiffness)
    cloth_k = config.cloth_contact_stiffness if cloth_stiffness is None else float(cloth_stiffness)
    body_mu = float(material.friction) if body_friction is None else float(body_friction)
    # Cloth-cloth self-contact friction pairs have H_pair = (w w^T) (x) H_fric with rigid co-motion
    # nullspace 1 (sum_c w_c = 0). Adding only diagonal w_c^2 H_fric without off-diagonal coupling
    # creates a spurious world-space anchor that locks multi-layer pinched cloth co-motion; keep it
    # opt-in while enabling exact diagonal body-contact friction by default.
    cloth_mu = 0.0 if cloth_friction is None else float(cloth_friction)
    fric_smooth = (
        float(config.friction_eps) * float(config.dt)
        if friction_eps is None
        else float(friction_eps) * float(config.dt)
    )
    mu, bulk = _stretching_coefficients(material)
    points = normals = body_disp = None
    if body_k > 0.0:
        points, normals = topology.body_planes()
        body_disp = topology.body_displacements()
    pairs = topology.cloth_pairs() if cloth_k > 0.0 else None
    current = topology.current_positions() if current_packed is None else current_packed
    if current is None:
        body_mu = 0.0
        cloth_mu = 0.0
    hess6, inertia_diag = _evaluate(
        topology.launcher, topology, x_packed, points, normals, pairs,
        dt=config.dt, mu=mu, bulk=bulk, body_radius=config.body_contact_radius, body_stiffness=body_k,
        cloth_radius=config.cloth_contact_radius, cloth_stiffness=cloth_k, contact_model=contact_model,
        barrier_eps=barrier_eps, edge_epsilon=edge_epsilon, geometric=geometric,
        current=current, body_displacement=body_disp,
        body_friction=body_mu, cloth_friction=cloth_mu, friction_eps=fric_smooth,
        pair_counts=pair_counts,
    )
    return _finish(hess6, geometric, spd_floor), inertia_diag
