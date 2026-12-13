"""Warp ``@wp.func`` contact barriers.

:func:`ipc_barrier_grad_hess_clamped` is the barrier used by the packed batched HOI engine
(``nn/fused/batched_hoi.py``). It is **not** the canonical C^2 barrier of :mod:`nedo.numerics.barrier`:

* it is parameterised by ``kappa`` (canonical: ``stiffness / 3``), and
* below the *absolute* gap floor ``eps`` it evaluates the barrier derivatives at ``eps`` (constant
  gradient and Hessian) instead of the canonical quadratic C^2 continuation below
  ``barrier_eps * d_hat``; the returned Hessian there is therefore not the derivative of the returned
  gradient.

On ``eps <= gap < d_hat`` it equals the canonical ``(phi', phi'')`` with ``stiffness = 3 * kappa``
(``tests/test_numerics_parity.py`` checks both the agreement and, as a strict xfail, the documented
disagreement below ``eps``).
"""

import warp as wp

wp.set_module_options({"enable_backward": False})


@wp.func
def ipc_barrier_grad_hess_clamped(gap: float, d_hat: float, kappa: float, eps: float):
    """C^2 IPC log-barrier first & second derivatives w.r.t. gap (positive-definite)."""
    if gap >= d_hat:
        return float(0.0), float(0.0)
    g = wp.max(gap, eps)
    inv_g = 1.0 / g
    diff = g - d_hat
    log_term = wp.log(g / d_hat)
    # b(g) = -kappa * (g - d_hat)^2 * ln(g / d_hat)
    # b'(g) = -kappa * (2*(g - d_hat)*ln(g/d_hat) + (g - d_hat)^2 / g) <= 0
    # b''(g) = -kappa * (2*ln(g/d_hat) + 4*(g - d_hat)/g - (g - d_hat)^2 / g^2) >= 0
    grad = -kappa * (2.0 * diff * log_term + diff * diff * inv_g)
    hess = -kappa * (2.0 * log_term + 4.0 * diff * inv_g - diff * diff * inv_g * inv_g)
    return grad, wp.max(hess, float(0.0))
