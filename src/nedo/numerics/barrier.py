"""Canonical C^2 IPC log-barrier in torch.

The barrier, with ``coeff = stiffness / 3`` and ``d_min = barrier_eps * d_hat``, is::

    phi(d) = coeff * (d_hat - d)^2 * (-ln(d / d_hat))              d_min <= d < d_hat
    phi(d) = v0 + l0 (d_min - d) + 0.5 k0 (d_min - d)^2            d < d_min   (C^2 continuation)
    phi(d) = 0                                                     d >= d_hat

which is ``energy/contact.py:ipc_contact_potential`` (Warp; returns ``(phi, -phi')``),
``energy/cloth_hessian.py:_ipc_contact_stiffness`` (Warp; ``phi''``),
``physics/abd/surface_ipc.py:ipc_barrier_derivatives`` (torch; ``(phi, phi', phi'')``) and the locked
exam's ``bench_v2/problem.py:_ipc_potential_f64``. :func:`ipc_barrier_derivatives` here is a verbatim copy
of the ``surface_ipc`` version and is pinned to it bitwise by ``tests/test_numerics_parity.py``.

Not the same function: ``nn/fused/batched_hoi.py`` clamps the gap at an *absolute* ``eps`` (no
continuation, ``kappa`` instead of ``stiffness / 3``) and ``physics/abd/servo.py:_c2_log_barrier_one_sided``
is a pure barrier (``+inf`` for ``d <= 0``); see :mod:`nedo.numerics.warp_barrier`.
"""

from __future__ import annotations

import torch


def ipc_barrier_derivatives(
    d: torch.Tensor,
    d_hat: float,
    stiffness: float,
    barrier_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact C^2 IPC log-barrier ``(phi, phi', phi'')`` with quadratic C^2 continuation below ``d_min``.

    Returns zeros when ``d_hat <= 0`` or ``stiffness <= 0``.
    """
    d_hat_f = float(d_hat)
    k_f = float(stiffness)
    eps_f = float(barrier_eps)
    if d_hat_f <= 0.0 or k_f <= 0.0 or d.numel() == 0:
        z = torch.zeros_like(d)
        return z, z, z

    d_min = eps_f * d_hat_f
    coeff = k_f / 3.0
    active = d < d_hat_f
    in_log = active & (d >= d_min)
    in_quad = active & (d < d_min)

    # Safe d for log region
    d_safe = torch.where(in_log, d, torch.full_like(d, d_hat_f))
    pen = d_hat_f - d_safe
    neg_log = -torch.log(d_safe / d_hat_f)
    inv_d = 1.0 / d_safe
    val_log = coeff * pen * pen * neg_log
    d1_log = -coeff * (2.0 * pen * neg_log + pen * pen * inv_d)
    d2_log = coeff * (2.0 * neg_log + 4.0 * pen * inv_d + (pen * inv_d).square())

    # Exact C^2 quadratic continuation for d < d_min
    pen_m = d_hat_f - d_min
    neg_log_m = -float(torch.log(torch.tensor(eps_f, dtype=torch.float64)).item())
    v0 = coeff * pen_m * pen_m * neg_log_m
    l0 = coeff * (2.0 * pen_m * neg_log_m + (pen_m * pen_m) / d_min)
    k0 = coeff * (2.0 * neg_log_m + 4.0 * pen_m / d_min + (pen_m / d_min) ** 2)
    delta = d_min - d
    val_quad = v0 + l0 * delta + 0.5 * k0 * delta * delta
    d1_quad = -(l0 + k0 * delta)
    d2_quad = torch.full_like(d, k0)

    z = torch.zeros_like(d)
    phi = torch.where(in_log, val_log, torch.where(in_quad, val_quad, z))
    dphi = torch.where(in_log, d1_log, torch.where(in_quad, d1_quad, z))
    d2phi = torch.where(in_log, d2_log, torch.where(in_quad, d2_quad, z))
    return phi, dphi, d2phi
