"""Warp ``@wp.func`` symmetric 3x3 solves.

:func:`solve_sym3x3_f64_wp` performs exactly the arithmetic of
:func:`nedo.numerics.sym3.solve_sym3x3_fallback` (``eps=1e-9``, ``reg_rel=1e-5``) in float64 registers
and returns a float32 ``wp.vec3``. Callers outside the exam import closure (``nn/fused/batched_hoi.py``)
use this copy; ``tests/test_numerics_parity.py`` pins it to the torch version.
"""

import warp as wp

wp.set_module_options({"enable_backward": False})


@wp.func
def solve_sym3x3_f64_wp(
    h00: float,
    h11: float,
    h22: float,
    h01: float,
    h02: float,
    h12: float,
    r0: float,
    r1: float,
    r2: float,
) -> wp.vec3:
    """Float64 regularized symmetric 3x3 linear solve ``H x = r`` with diagonal fallback."""
    a00 = wp.float64(h00)
    a11 = wp.float64(h11)
    a22 = wp.float64(h22)
    a01 = wp.float64(h01)
    a02 = wp.float64(h02)
    a12 = wp.float64(h12)
    tr = (wp.abs(a00) + wp.abs(a11) + wp.abs(a22)) / wp.float64(3.0)
    reg = wp.max(wp.float64(1.0e-5) * tr, wp.float64(1.0e-9))
    d00 = a00 + reg
    d11 = a11 + reg
    d22 = a22 + reg

    c00 = d11 * d22 - a12 * a12
    c01 = a02 * a12 - a01 * d22
    c02 = a01 * a12 - a02 * d11
    c11 = d00 * d22 - a02 * a02
    c12 = a01 * a02 - d00 * a12
    c22 = d00 * d11 - a01 * a01

    det = d00 * c00 + a01 * c01 + a02 * c02
    det_scale = wp.max(wp.abs(d00 * d11 * d22), wp.float64(1.0e-30))
    rhs0 = wp.float64(r0)
    rhs1 = wp.float64(r1)
    rhs2 = wp.float64(r2)
    if det > wp.float64(1.0e-12) * det_scale:
        inv_det = wp.float64(1.0) / det
        x0 = (c00 * rhs0 + c01 * rhs1 + c02 * rhs2) * inv_det
        x1 = (c01 * rhs0 + c11 * rhs1 + c12 * rhs2) * inv_det
        x2 = (c02 * rhs0 + c12 * rhs1 + c22 * rhs2) * inv_det
        return wp.vec3(float(x0), float(x1), float(x2))
    return wp.vec3(
        float(rhs0 / wp.max(wp.abs(d00), wp.float64(1.0e-9))),
        float(rhs1 / wp.max(wp.abs(d11), wp.float64(1.0e-9))),
        float(rhs2 / wp.max(wp.abs(d22), wp.float64(1.0e-9))),
    )
