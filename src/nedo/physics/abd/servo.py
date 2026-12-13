"""Unilateral C^2 joint limits and implicit PD compliant impedance servos for ABD."""
from __future__ import annotations

import math

import torch

from .joints import (
    PrismaticJoint,
    RevoluteJoint,
    _bilinear_scalar_coupled_hessian,
    _bilinear_scalar_eval,
    _bilinear_scalar_grad_hess,
    _bilinear_scalar_hvp,
    _cache_q,
    _direction_weights,
    _JointBase,
    _orthonormal_frame,
    _resolve_q,
    spd_project_dense,
)
from .math import (
    ABDTerms,
    _eye3,
    _float_like,
    _fparam,
    _lengths,
    _long_ids,
    _node_index,
    _scatter_node_blocks,
    _scatter_nodes,
    body_nodes,
    node_weights,
    outer_sym6,
    pack_sym3x3,
    spd_project_sym3x3,
)

# ----------------------------------------------------------------------------------------------
# Scalar C^2 unilateral limit barrier and implicit PD servo potentials
# ----------------------------------------------------------------------------------------------


def _c2_cubic_quad_one_sided(
    u: torch.Tensor, k: torch.Tensor, delta: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """C^2 smooth convex one-sided potential on violation ``u >= 0`` (cubic on [0, delta], quadratic beyond).

    Properties:
      * ``phi(0) = phi'(0) = phi''(0) = 0`` (zero dead-zone kink, C^2 everywhere);
      * ``phi''(u) in [0, k]`` (convex, bounded curvature for Newton/PCG & SA-AMG conditioning);
      * finite for all ``u in R`` (recovers smoothly even if initialized at or past the limit).
    """
    pos = u > 0.0
    u_pos = u.clamp_min(0.0)
    in_cubic = pos & (u_pos < delta)
    in_quad = pos & (~in_cubic)

    e_cub = (k / (6.0 * delta)) * (u_pos * u_pos * u_pos)
    d1_cub = (k / (2.0 * delta)) * (u_pos * u_pos)
    d2_cub = (k / delta) * u_pos

    e_quad = 0.5 * k * (u_pos * u_pos) - 0.5 * k * delta * u_pos + (k / 6.0) * (delta * delta)
    d1_quad = k * (u_pos - 0.5 * delta)
    d2_quad = k

    e = torch.where(in_cubic, e_cub, torch.where(in_quad, e_quad, torch.zeros_like(u)))
    d1 = torch.where(in_cubic, d1_cub, torch.where(in_quad, d1_quad, torch.zeros_like(u)))
    d2 = torch.where(in_cubic, d2_cub, torch.where(in_quad, d2_quad, torch.zeros_like(u)))
    return e, d1, d2


def _c2_log_barrier_one_sided(
    clearance: torch.Tensor, k: torch.Tensor, d_hat: torch.Tensor, bound_finite: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """IPC-style C^2 log-barrier ``-k (d - d_hat)^2 ln(d / d_hat)`` for ``0 < d < d_hat``.

    Returns ``(e, de/dd, d^2e/dd^2)`` with ``de/dd <= 0`` and ``d^2e/dd^2 >= 0`` on ``(0, d_hat)``.
    For ``d <= 0`` (when bound is finite), returns ``(+inf, -inf, +inf)`` with zero NaNs so
    backtracking line search safely rejects infeasible steps.
    """
    active = bound_finite & (clearance > 0.0) & (clearance < d_hat)
    violated = bound_finite & (clearance <= 0.0)

    d_safe = torch.where(active, clearance, d_hat).clamp_min(1e-30)
    diff = d_safe - d_hat
    ratio = d_safe / d_hat
    inv_ratio = d_hat / d_safe
    log_r = torch.log(ratio)

    e_val = -k * (diff * diff) * log_r
    d1_val = -k * (2.0 * diff * log_r + (diff * diff) / d_safe)
    d2_val = -k * (2.0 * log_r + 3.0 - 2.0 * inv_ratio - inv_ratio * inv_ratio)

    inf = torch.full_like(clearance, float("inf"))
    zero = torch.zeros_like(clearance)
    e = torch.where(violated, inf, torch.where(active, e_val, zero))
    d1 = torch.where(violated, -inf, torch.where(active, d1_val, zero))
    d2 = torch.where(violated, inf, torch.where(active, d2_val, zero))
    return e, d1, d2


def c2_unilateral_limit_potential(
    val: torch.Tensor,
    lower: torch.Tensor | float,
    upper: torch.Tensor | float,
    stiffness: torch.Tensor | float,
    *,
    barrier: str = "cubic",
    margin: torch.Tensor | float | None = None,
    transition: torch.Tensor | float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Smooth C^2 unilateral barrier on ``val in [lower, upper]``: returns ``(energy, d1, d2)``.

    Args:
        val: ``(J,)`` scalar joint coordinate (radians for revolute, metres for prismatic).
        lower, upper: ``(J,)`` or scalar bounds (``-inf`` / ``+inf`` disables a side).
        stiffness: ``(J,)`` or scalar barrier stiffness ``k >= 0``.
        barrier: ``"cubic"`` (default, globally finite C^2 cubic-to-quadratic unilateral barrier)
            or ``"log"`` (strict interior IPC C^2 log-barrier).
        margin: activation buffer inside ``[lower, upper]``. Defaults to ``0.0`` for ``"cubic"``
            and ``min(0.05, 0.25 * (upper - lower))`` for ``"log"``.
        transition: cubic-to-quadratic C^2 transition width ``delta > 0`` for ``"cubic"``.
            Defaults to ``min(1e-3, 0.05 * (upper - lower))``.
    """
    n = val.numel()
    lo = _fparam(lower, n, val)
    hi = _fparam(upper, n, val)
    k = _fparam(stiffness, n, val)
    if n == 0:
        z = val.new_zeros((0,))
        return z, z, z

    lo_fin = torch.isfinite(lo)
    hi_fin = torch.isfinite(hi)
    both_fin = lo_fin & hi_fin
    span = torch.where(both_fin, (hi - lo).clamp_min(1e-6), torch.ones_like(val))

    if barrier == "cubic":
        m = torch.zeros_like(val) if margin is None else _fparam(margin, n, val)
        if transition is None:
            delta = torch.where(both_fin, (0.05 * span).clamp(min=1e-6, max=1e-3), torch.full_like(val, 1e-3))
        else:
            delta = _fparam(transition, n, val).clamp_min(1e-9)

        lo_act = torch.where(lo_fin, lo + m, torch.full_like(val, -float("inf")))
        hi_act = torch.where(hi_fin, hi - m, torch.full_like(val, float("inf")))
        u_lo = torch.where(lo_fin, (lo_act - val).clamp_min(0.0), torch.zeros_like(val))
        u_hi = torch.where(hi_fin, (val - hi_act).clamp_min(0.0), torch.zeros_like(val))

        e_lo, g_lo, h_lo = _c2_cubic_quad_one_sided(u_lo, k, delta)
        e_hi, g_hi, h_hi = _c2_cubic_quad_one_sided(u_hi, k, delta)
        return e_lo + e_hi, g_hi - g_lo, h_lo + h_hi

    if barrier == "log":
        if margin is None:
            d_hat = torch.where(both_fin, (0.25 * span).clamp(min=1e-6, max=0.05), torch.full_like(val, 0.05))
        else:
            d_hat = _fparam(margin, n, val)
            if (not (d_hat.is_cuda and torch.cuda.is_current_stream_capturing())) and bool((d_hat <= 0.0).any()):
                raise ValueError("log barrier requires strictly positive margin (d_hat > 0)")

        d_lo = torch.where(lo_fin, val - lo, d_hat)
        d_hi = torch.where(hi_fin, hi - val, d_hat)
        e_lo, b1_lo, b2_lo = _c2_log_barrier_one_sided(d_lo, k, d_hat, lo_fin)
        e_hi, b1_hi, b2_hi = _c2_log_barrier_one_sided(d_hi, k, d_hat, hi_fin)
        # d(d_lo)/dval = +1, d(d_hi)/dval = -1
        return e_lo + e_hi, b1_lo - b1_hi, b2_lo + b2_hi

    raise ValueError(f"unsupported barrier mode {barrier!r}; expected 'cubic' or 'log'")


def implicit_pd_servo_potential(
    val: torch.Tensor,
    target: torch.Tensor | float,
    kp: torch.Tensor | float,
    *,
    kd: torch.Tensor | float = 0.0,
    prev_val: torch.Tensor | float | None = None,
    target_vel: torch.Tensor | float = 0.0,
    dt: float = 1.0 / 60.0,
    tau_max: torch.Tensor | float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Implicit Euler PD impedance potential with smooth C^inf Pseudo-Huber torque saturation.

    With effective stiffness ``k_eff = kp + kd / dt`` and unsaturated torque demand
    ``g_des = kp (val - target) + (kd / dt) (val - prev_val - dt * target_vel)``:
      * Unsaturated (``tau_max is None`` or ``inf``): ``E = 1/2 g_des^2 / k_eff``, ``d1 = g_des``, ``d2 = k_eff``.
      * Saturated (``0 < tau_max < inf``):
        ``E = (tau_max^2 / k_eff) (sqrt(1 + (g_des / tau_max)^2) - 1)``,
        ``tau = -d1 = -g_des / sqrt(1 + (g_des / tau_max)^2)`` (strictly ``|tau| < tau_max``),
        ``d2 = k_eff / (1 + (g_des / tau_max)^2)^(3/2) > 0`` (strictly convex, smooth yielding).

    Returns ``(energy, d1, d2, torque)`` where ``torque = -d1``.
    """
    n = val.numel()
    if n == 0:
        z = val.new_zeros((0,))
        return z, z, z, z
    if dt <= 0.0:
        raise ValueError("dt must be strictly positive")

    tgt = _fparam(target, n, val)
    kp_t = _fparam(kp, n, val)
    kd_t = _fparam(kd, n, val)
    if prev_val is not None:
        prev_t = _fparam(prev_val, n, val)
        tvel_t = _fparam(target_vel, n, val)
        k_d_eff = kd_t / float(dt)
        g_des = kp_t * (val - tgt) + k_d_eff * (val - prev_t - float(dt) * tvel_t)
    else:
        k_d_eff = torch.zeros_like(kp_t)
        g_des = kp_t * (val - tgt)

    k_eff = kp_t + k_d_eff
    active = k_eff > 0.0
    k_safe = k_eff.clamp_min(1e-30)

    e_quad = 0.5 * (g_des * g_des) / k_safe
    d1_quad = g_des
    d2_quad = k_eff

    if tau_max is None:
        e = torch.where(active, e_quad, torch.zeros_like(val))
        d1 = torch.where(active, d1_quad, torch.zeros_like(val))
        d2 = torch.where(active, d2_quad, torch.zeros_like(val))
        return e, d1, d2, -d1

    tmax = _fparam(tau_max, n, val)
    sat_fin = torch.isfinite(tmax)
    zero_tau = sat_fin & (tmax <= 0.0)
    sat_pos = active & sat_fin & (tmax > 0.0)
    unsat = active & (~sat_fin)

    tmax_safe = torch.where(sat_pos, tmax, torch.ones_like(val))
    z = g_des / tmax_safe
    z2 = z * z
    w = torch.sqrt(1.0 + z2)
    # Cancellation-free (w - 1) = z^2 / (w + 1)
    e_sat = (tmax_safe * tmax_safe / k_safe) * (z2 / (w + 1.0))
    d1_sat = g_des / w
    d2_sat = k_eff / (w * w * w)

    zero = torch.zeros_like(val)
    e = torch.where(zero_tau, zero, torch.where(sat_pos, e_sat, torch.where(unsat, e_quad, zero)))
    d1 = torch.where(zero_tau, zero, torch.where(sat_pos, d1_sat, torch.where(unsat, d1_quad, zero)))
    d2 = torch.where(zero_tau, zero, torch.where(sat_pos, d2_sat, torch.where(unsat, d2_quad, zero)))
    return e, d1, d2, -d1


# ----------------------------------------------------------------------------------------------
# Revolute angle coordinate exact calculus (O(3)-invariant bilinear atan2(s, c))
# ----------------------------------------------------------------------------------------------


def _revolute_angle_prepare(
    q: torch.Tensor,
    lengths: torch.Tensor,
    body_a: torch.Tensor,
    frame_a: torch.Tensor,
    theta_offset: torch.Tensor,
    *,
    body_b: torch.Tensor | None = None,
    frame_b: torch.Tensor | None = None,
    world_frame_b: torch.Tensor | None = None,
):
    """Evaluate O(3)-invariant angle ``theta = theta_offset + atan2(s, c)`` and kinematic intermediates."""
    nodes = body_nodes(q)
    u_a = frame_a[:, :, 1].to(dtype=q.dtype, device=q.device)
    w_a = _direction_weights(u_a, lengths[body_a])
    d_a = (w_a.unsqueeze(-1) * nodes[body_a]).sum(dim=1)

    off = theta_offset.to(dtype=q.dtype, device=q.device)
    cos_o = torch.cos(off).unsqueeze(-1)
    sin_o = torch.sin(off).unsqueeze(-1)

    if body_b is not None:
        assert frame_b is not None
        u_b0 = frame_b[:, :, 1].to(dtype=q.dtype, device=q.device)
        v_b0 = frame_b[:, :, 2].to(dtype=q.dtype, device=q.device)
        u_b = cos_o * u_b0 + sin_o * v_b0
        v_b = -sin_o * u_b0 + cos_o * v_b0
        len_b = lengths[body_b]
        w_bu = _direction_weights(u_b, len_b)
        w_bv = _direction_weights(v_b, len_b)
        nb = nodes[body_b]
        d_bu = (w_bu.unsqueeze(-1) * nb).sum(dim=1)
        d_bv = (w_bv.unsqueeze(-1) * nb).sum(dim=1)
    else:
        assert world_frame_b is not None
        u_b0 = world_frame_b[:, :, 1].to(dtype=q.dtype, device=q.device)
        v_b0 = world_frame_b[:, :, 2].to(dtype=q.dtype, device=q.device)
        d_bu = cos_o * u_b0 + sin_o * v_b0
        d_bv = -sin_o * u_b0 + cos_o * v_b0
        w_bu = None
        w_bv = None

    c = (d_a * d_bu).sum(dim=-1)
    s = (d_a * d_bv).sum(dim=-1)
    theta = off + torch.atan2(s, c)
    r2 = (c * c + s * s).clamp_min(1e-24)
    inv_r2 = 1.0 / r2
    inv_r4 = inv_r2 * inv_r2
    th_c = -s * inv_r2
    th_s = c * inv_r2
    th_cc = 2.0 * c * s * inv_r4
    th_ss = -th_cc
    th_cs = (s * s - c * c) * inv_r4
    return theta, w_a, w_bu, w_bv, d_a, d_bu, d_bv, th_c, th_s, th_cc, th_ss, th_cs


def _revolute_scalar_grad_hess(
    d1: torch.Tensor,
    d2: torch.Tensor,
    num_bodies: int,
    body_a: torch.Tensor,
    body_b: torch.Tensor | None,
    w_a: torch.Tensor,
    w_bu: torch.Tensor | None,
    w_bv: torch.Tensor | None,
    d_a: torch.Tensor,
    d_bu: torch.Tensor,
    d_bv: torch.Tensor,
    th_c: torch.Tensor,
    th_s: torch.Tensor,
    th_cc: torch.Tensor,
    th_ss: torch.Tensor,
    th_cs: torch.Tensor,
    *,
    need_hess: bool = True,
    grad_out: torch.Tensor | None = None,
    hess_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Accumulate exact gradient and 3x3 diagonal Hessian blocks of ``psi(theta(q))``."""
    n_nodes = int(num_bodies) * 4
    idx_a = _node_index(body_a, d_a)
    p_a = th_c.unsqueeze(-1) * d_bu + th_s.unsqueeze(-1) * d_bv
    grad = _scatter_nodes(d1.unsqueeze(-1) * p_a, idx_a, w_a, n_nodes, out=grad_out)

    alpha_b = None
    idx_b = None
    if body_b is not None:
        assert w_bu is not None and w_bv is not None
        idx_b = _node_index(body_b, d_a)
        alpha_b = th_c.unsqueeze(-1) * w_bu + th_s.unsqueeze(-1) * w_bv
        _scatter_nodes(d1.unsqueeze(-1) * d_a, idx_b, alpha_b, n_nodes, out=grad)

    hess6 = hess_out
    if need_hess:
        # 3x3 point Hessian matrix on body A:
        # M_a = d2 * (p_a p_a^T) + d1 * (th_cc d_bu d_bu^T + th_ss d_bv d_bv^T + th_cs (d_bu d_bv^T + d_bv d_bu^T))
        pa_pa = p_a.unsqueeze(-1) * p_a.unsqueeze(-2)
        uu = d_bu.unsqueeze(-1) * d_bu.unsqueeze(-2)
        vv = d_bv.unsqueeze(-1) * d_bv.unsqueeze(-2)
        uv = d_bu.unsqueeze(-1) * d_bv.unsqueeze(-2)
        m_a = (
            d2.reshape(-1, 1, 1) * pa_pa
            + (d1 * th_cc).reshape(-1, 1, 1) * uu
            + (d1 * th_ss).reshape(-1, 1, 1) * vv
            + (d1 * th_cs).reshape(-1, 1, 1) * (uv + uv.transpose(-1, -2))
        )
        hess6 = _scatter_node_blocks(pack_sym3x3(m_a), idx_a, w_a, n_nodes, out=hess_out)
        if body_b is not None:
            assert idx_b is not None and alpha_b is not None and w_bu is not None and w_bv is not None
            if body_a.numel() > 0:
                coeff_b = (
                    d2.unsqueeze(-1) * (alpha_b * alpha_b)
                    + d1.unsqueeze(-1)
                    * (
                        th_cc.unsqueeze(-1) * (w_bu * w_bu)
                        + th_ss.unsqueeze(-1) * (w_bv * w_bv)
                        + 2.0 * th_cs.unsqueeze(-1) * (w_bu * w_bv)
                    )
                )  # (J, 4)
                da_rep = d_a.unsqueeze(1).expand(-1, 4, 3).reshape(-1, 3)
                h_b_nodes = outer_sym6(da_rep, coeff_b.reshape(-1), 0.0)
                hess6.index_add_(0, idx_b.reshape(-1), h_b_nodes)
    return grad, hess6


def _revolute_scalar_coupled_hessian(
    d1: torch.Tensor,
    d2: torch.Tensor,
    w_a: torch.Tensor,
    w_bu: torch.Tensor | None,
    w_bv: torch.Tensor | None,
    d_a: torch.Tensor,
    d_bu: torch.Tensor,
    d_bv: torch.Tensor,
    th_c: torch.Tensor,
    th_s: torch.Tensor,
    th_cc: torch.Tensor,
    th_ss: torch.Tensor,
    th_cs: torch.Tensor,
) -> torch.Tensor:
    """Exact ``(J, 12, 12)`` (world) or ``(J, 24, 24)`` (body-body) coupled Hessian of ``psi(theta(q))``."""
    j = w_a.shape[0]
    dim = 12 if w_bu is None else 24
    if j == 0:
        return w_a.new_zeros((0, dim, dim))

    gc_a = w_a.unsqueeze(-1) * d_bu.unsqueeze(1)  # (J, 4, 3)
    gs_a = w_a.unsqueeze(-1) * d_bv.unsqueeze(1)
    if w_bu is not None:
        assert w_bv is not None
        gc_b = w_bu.unsqueeze(-1) * d_a.unsqueeze(1)
        gs_b = w_bv.unsqueeze(-1) * d_a.unsqueeze(1)
        g_c = torch.cat((gc_a, gc_b), dim=1).reshape(j, 24)
        g_s = torch.cat((gs_a, gs_b), dim=1).reshape(j, 24)
    else:
        g_c = gc_a.reshape(j, 12)
        g_s = gs_a.reshape(j, 12)

    g_th = th_c.unsqueeze(-1) * g_c + th_s.unsqueeze(-1) * g_s
    gc_gs = g_c.unsqueeze(-1) * g_s.unsqueeze(-2)
    h = (
        d2.reshape(j, 1, 1) * (g_th.unsqueeze(-1) * g_th.unsqueeze(-2))
        + (d1 * th_cc).reshape(j, 1, 1) * (g_c.unsqueeze(-1) * g_c.unsqueeze(-2))
        + (d1 * th_ss).reshape(j, 1, 1) * (g_s.unsqueeze(-1) * g_s.unsqueeze(-2))
        + (d1 * th_cs).reshape(j, 1, 1) * (gc_gs + gc_gs.transpose(-1, -2))
    )

    if w_bu is not None:
        assert w_bv is not None
        alpha_b = th_c.unsqueeze(-1) * w_bu + th_s.unsqueeze(-1) * w_bv
        ab = d1.reshape(j, 1, 1) * (w_a.unsqueeze(-1) * alpha_b.unsqueeze(-2))  # (J, 4, 4)
        eye = _eye3(w_a)
        h_ab = (ab[:, :, None, :, None] * eye[None, None, :, None, :]).reshape(j, 12, 12)
        h[:, :12, 12:] = h[:, :12, 12:] + h_ab
        h[:, 12:, :12] = h[:, 12:, :12] + h_ab.transpose(-1, -2)
    return h


def _revolute_scalar_hvp(
    v: torch.Tensor,
    d1: torch.Tensor,
    d2: torch.Tensor,
    num_bodies: int,
    body_a: torch.Tensor,
    body_b: torch.Tensor | None,
    w_a: torch.Tensor,
    w_bu: torch.Tensor | None,
    w_bv: torch.Tensor | None,
    d_a: torch.Tensor,
    d_bu: torch.Tensor,
    d_bv: torch.Tensor,
    th_c: torch.Tensor,
    th_s: torch.Tensor,
    th_cc: torch.Tensor,
    th_ss: torch.Tensor,
    th_cs: torch.Tensor,
) -> torch.Tensor:
    """Exact HVP ``(nabla^2 psi(theta(q))) v``."""
    n_nodes = int(num_bodies) * 4
    out = v.new_zeros((n_nodes, 3))
    if body_a.numel() == 0:
        return out

    v_nodes = body_nodes(v)
    dv_a = (w_a.unsqueeze(-1) * v_nodes[body_a]).sum(dim=1)
    if body_b is not None:
        assert w_bu is not None and w_bv is not None
        vb = v_nodes[body_b]
        dv_bu = (w_bu.unsqueeze(-1) * vb).sum(dim=1)
        dv_bv = (w_bv.unsqueeze(-1) * vb).sum(dim=1)
        dc = (dv_a * d_bu).sum(dim=-1) + (d_a * dv_bu).sum(dim=-1)
        ds = (dv_a * d_bv).sum(dim=-1) + (d_a * dv_bv).sum(dim=-1)
    else:
        dv_bu = None
        dv_bv = None
        dc = (dv_a * d_bu).sum(dim=-1)
        ds = (dv_a * d_bv).sum(dim=-1)

    dth = th_c * dc + th_s * ds
    kc = d2 * dth * th_c + d1 * (th_cc * dc + th_cs * ds)
    ks = d2 * dth * th_s + d1 * (th_cs * dc + th_ss * ds)

    idx_a = _node_index(body_a, v)
    f_a = kc.unsqueeze(-1) * d_bu + ks.unsqueeze(-1) * d_bv
    if body_b is not None:
        assert dv_bu is not None and dv_bv is not None
        f_a = f_a + d1.unsqueeze(-1) * (th_c.unsqueeze(-1) * dv_bu + th_s.unsqueeze(-1) * dv_bv)
    _scatter_nodes(f_a, idx_a, w_a, n_nodes, out=out)

    if body_b is not None:
        assert w_bu is not None and w_bv is not None
        idx_b = _node_index(body_b, v)
        alpha_b = th_c.unsqueeze(-1) * w_bu + th_s.unsqueeze(-1) * w_bv
        _scatter_nodes(kc.unsqueeze(-1) * d_a, idx_b, w_bu, n_nodes, out=out)
        _scatter_nodes(ks.unsqueeze(-1) * d_a, idx_b, w_bv, n_nodes, out=out)
        _scatter_nodes(d1.unsqueeze(-1) * dv_a, idx_b, alpha_b, n_nodes, out=out)
    return out


# ----------------------------------------------------------------------------------------------
# Shared coordinate-based potential base class (supports both Revolute and Prismatic)
# ----------------------------------------------------------------------------------------------


class _JointCoordinatePotential(_JointBase):
    """Base class for O(3)-invariant scalar potentials acting on Revolute or Prismatic coordinates."""

    joint_type: str  # "revolute" or "prismatic"
    frame_a: torch.Tensor
    frame_b: torch.Tensor | None
    world_frame_b: torch.Tensor | None
    local_a: torch.Tensor | None
    local_b: torch.Tensor | None
    world_b: torch.Tensor | None
    _cached_q: torch.Tensor | None

    def _init_geometry(
        self,
        *,
        joint_type: str,
        body_a,
        frame_a: torch.Tensor,
        body_b=None,
        frame_b: torch.Tensor | None = None,
        world_frame_b: torch.Tensor | None = None,
        local_a=None,
        local_b=None,
        world_b=None,
        dtype: torch.dtype = torch.float64,
        device=None,
    ) -> torch.Tensor:
        if joint_type not in ("revolute", "prismatic"):
            raise ValueError(f"joint_type must be 'revolute' or 'prismatic', got {joint_type!r}")
        ref = torch.zeros((), dtype=dtype, device=device)
        self.joint_type = joint_type
        self.body_a = _long_ids(body_a, ref)
        n = self.body_a.numel()
        self.frame_a = frame_a.to(dtype=dtype, device=device).reshape(n, 3, 3)

        if body_b is not None:
            self.mode_b = "body"
            self.body_b = _long_ids(body_b, ref)
            assert frame_b is not None
            self.frame_b = frame_b.to(dtype=dtype, device=device).reshape(n, 3, 3)
            self.world_frame_b = None
        else:
            self.mode_b = "world"
            self.body_b = None
            self.frame_b = None
            assert world_frame_b is not None
            self.world_frame_b = world_frame_b.to(dtype=dtype, device=device).reshape(n, 3, 3)

        if joint_type == "prismatic":
            if local_a is None:
                raise ValueError("local_a is required for prismatic potentials")
            self.local_a = _float_like(local_a, ref).reshape(n, 3)
            if self.mode_b == "body":
                if local_b is None:
                    raise ValueError("local_b is required for body-body prismatic potentials")
                self.local_b = _float_like(local_b, ref).reshape(n, 3)
                self.world_b = None
            else:
                if world_b is None:
                    raise ValueError("world_b is required for body-world prismatic potentials")
                self.local_b = None
                self.world_b = _float_like(world_b, ref).reshape(n, 3)
        else:
            self.local_a = None
            self.local_b = None
            self.world_b = None

        self.vertex_b = None
        self._cached_q = None
        self._validate(ref)
        return ref

    def _theta_offset(self, ref: torch.Tensor) -> torch.Tensor:
        return ref.new_zeros((self.body_a.numel(),))

    def _scalar_potential(self, coord: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def coordinate(self, q: torch.Tensor, lengths) -> torch.Tensor:
        """Current O(3)-invariant joint coordinate: signed angle (rad) or slider stroke (m)."""
        if self.body_a.numel() == 0:
            return q.new_zeros((0,))
        len_v = _lengths(lengths, q)
        if self.joint_type == "revolute":
            theta, *_ = _revolute_angle_prepare(
                q, len_v, self.body_a, self.frame_a, self._theta_offset(q),
                body_b=self.body_b, frame_b=self.frame_b, world_frame_b=self.world_frame_b,
            )
            return theta
        assert self.local_a is not None
        w_a = node_weights(self.local_a.to(len_v.dtype), len_v[self.body_a])
        if self.mode_b == "body":
            assert self.body_b is not None and self.local_b is not None and self.frame_b is not None
            w_b = node_weights(self.local_b.to(len_v.dtype), len_v[self.body_b])
            u_e = _direction_weights(self.frame_b[:, :, 0].to(len_v.dtype), len_v[self.body_b])
            s, _, _ = _bilinear_scalar_eval(q, self.body_a, w_a, body_b=self.body_b, w_b=w_b, u_b=u_e)
        else:
            assert self.world_b is not None and self.world_frame_b is not None
            s, _, _ = _bilinear_scalar_eval(
                q, self.body_a, w_a, world_b=self.world_b, world_dir_b=self.world_frame_b[:, :, 0]
            )
        return s

    def energy_grad_hess(
        self,
        q: torch.Tensor,
        lengths,
        num_bodies: int,
        *,
        x_vertices: torch.Tensor | None = None,
        need_hess: bool = True,
        spd_eps: float | None = None,
        _validate: bool = True,
        grad_out: torch.Tensor | None = None,
        hess_out: torch.Tensor | None = None,
        per_row_energy: bool = False,
    ) -> ABDTerms:
        _cache_q(self, q)
        n_nodes = int(num_bodies) * 4
        if self.body_a.numel() == 0:
            energy = q.new_zeros((0,)) if per_row_energy else q.new_zeros(())
            grad = q.new_zeros((n_nodes, 3)) if grad_out is None else grad_out
            hess6 = (q.new_zeros((n_nodes, 6)) if hess_out is None else hess_out) if need_hess else None
            return ABDTerms(energy, grad, hess6, None)

        len_v = _lengths(lengths, q, validate=_validate)
        if self.joint_type == "revolute":
            theta, w_a, w_bu, w_bv, d_a, d_bu, d_bv, th_c, th_s, th_cc, th_ss, th_cs = _revolute_angle_prepare(
                q, len_v, self.body_a, self.frame_a, self._theta_offset(q),
                body_b=self.body_b, frame_b=self.frame_b, world_frame_b=self.world_frame_b,
            )
            e_row, d1, d2 = self._scalar_potential(theta)
            grad, hess6 = _revolute_scalar_grad_hess(
                d1, d2, num_bodies, self.body_a, self.body_b,
                w_a, w_bu, w_bv, d_a, d_bu, d_bv, th_c, th_s, th_cc, th_ss, th_cs,
                need_hess=need_hess, grad_out=grad_out, hess_out=hess_out,
            )
        else:
            assert self.local_a is not None
            w_a = node_weights(self.local_a.to(len_v.dtype), len_v[self.body_a])
            if self.mode_b == "body":
                assert self.body_b is not None and self.local_b is not None and self.frame_b is not None
                w_b = node_weights(self.local_b.to(len_v.dtype), len_v[self.body_b])
                u_e = _direction_weights(self.frame_b[:, :, 0].to(len_v.dtype), len_v[self.body_b])
                s, r, d = _bilinear_scalar_eval(q, self.body_a, w_a, body_b=self.body_b, w_b=w_b, u_b=u_e)
                e_row, d1, d2 = self._scalar_potential(s)
                grad, hess6 = _bilinear_scalar_grad_hess(
                    r, d, d1, d2, num_bodies, self.body_a, w_a,
                    body_b=self.body_b, w_b=w_b, u_b=u_e,
                    need_hess=need_hess, grad_out=grad_out, hess_out=hess_out,
                )
            else:
                assert self.world_b is not None and self.world_frame_b is not None
                s, r, d = _bilinear_scalar_eval(
                    q, self.body_a, w_a, world_b=self.world_b, world_dir_b=self.world_frame_b[:, :, 0]
                )
                e_row, d1, d2 = self._scalar_potential(s)
                grad, hess6 = _bilinear_scalar_grad_hess(
                    r, d, d1, d2, num_bodies, self.body_a, w_a,
                    need_hess=need_hess, grad_out=grad_out, hess_out=hess_out,
                )

        energy = e_row if per_row_energy else e_row.sum()
        if hess6 is not None and spd_eps is not None:
            hess6 = spd_project_sym3x3(hess6, spd_eps)
        return ABDTerms(energy, grad, hess6 if need_hess else None, None)

    def hvp(
        self,
        v: torch.Tensor,
        lengths,
        num_bodies: int,
        *,
        q: torch.Tensor | None = None,
        x_vertices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        n_nodes = int(num_bodies) * 4
        if self.body_a.numel() == 0:
            return v.new_zeros((n_nodes, 3))
        q_ref = _resolve_q(self, q, v)
        len_v = _lengths(lengths, v)

        if self.joint_type == "revolute":
            theta, w_a, w_bu, w_bv, d_a, d_bu, d_bv, th_c, th_s, th_cc, th_ss, th_cs = _revolute_angle_prepare(
                q_ref, len_v, self.body_a, self.frame_a, self._theta_offset(q_ref),
                body_b=self.body_b, frame_b=self.frame_b, world_frame_b=self.world_frame_b,
            )
            _, d1, d2 = self._scalar_potential(theta)
            return _revolute_scalar_hvp(
                v, d1, d2, num_bodies, self.body_a, self.body_b,
                w_a, w_bu, w_bv, d_a, d_bu, d_bv, th_c, th_s, th_cc, th_ss, th_cs,
            )

        assert self.local_a is not None
        w_a = node_weights(self.local_a.to(len_v.dtype), len_v[self.body_a])
        if self.mode_b == "body":
            assert self.body_b is not None and self.local_b is not None and self.frame_b is not None
            w_b = node_weights(self.local_b.to(len_v.dtype), len_v[self.body_b])
            u_e = _direction_weights(self.frame_b[:, :, 0].to(len_v.dtype), len_v[self.body_b])
            s, r, d = _bilinear_scalar_eval(q_ref, self.body_a, w_a, body_b=self.body_b, w_b=w_b, u_b=u_e)
            _, d1, d2 = self._scalar_potential(s)
            return _bilinear_scalar_hvp(
                v, r, d, d1, d2, num_bodies, self.body_a, w_a,
                body_b=self.body_b, w_b=w_b, u_b=u_e,
            )
        assert self.world_b is not None and self.world_frame_b is not None
        s, r, d = _bilinear_scalar_eval(
            q_ref, self.body_a, w_a, world_b=self.world_b, world_dir_b=self.world_frame_b[:, :, 0]
        )
        _, d1, d2 = self._scalar_potential(s)
        return _bilinear_scalar_hvp(v, r, d, d1, d2, num_bodies, self.body_a, w_a)

    def coupled_hessian(
        self,
        q: torch.Tensor,
        lengths,
        *,
        x_vertices: torch.Tensor | None = None,
        project_psd: bool = False,
        spd_eps: float | None = None,
        _validate: bool = True,
    ) -> torch.Tensor:
        """Exact ``(J, 12, 12)`` (world) or ``(J, 24, 24)`` (body-body) coupled Hessian."""
        len_v = _lengths(lengths, q, validate=_validate)
        dim = 24 if self.mode_b == "body" else 12
        if self.body_a.numel() == 0:
            return q.new_zeros((0, dim, dim))

        if self.joint_type == "revolute":
            theta, w_a, w_bu, w_bv, d_a, d_bu, d_bv, th_c, th_s, th_cc, th_ss, th_cs = _revolute_angle_prepare(
                q, len_v, self.body_a, self.frame_a, self._theta_offset(q),
                body_b=self.body_b, frame_b=self.frame_b, world_frame_b=self.world_frame_b,
            )
            _, d1, d2 = self._scalar_potential(theta)
            h = _revolute_scalar_coupled_hessian(
                d1, d2, w_a, w_bu, w_bv, d_a, d_bu, d_bv, th_c, th_s, th_cc, th_ss, th_cs,
            )
        else:
            assert self.local_a is not None
            w_a = node_weights(self.local_a.to(len_v.dtype), len_v[self.body_a])
            if self.mode_b == "body":
                assert self.body_b is not None and self.local_b is not None and self.frame_b is not None
                w_b = node_weights(self.local_b.to(len_v.dtype), len_v[self.body_b])
                u_e = _direction_weights(self.frame_b[:, :, 0].to(len_v.dtype), len_v[self.body_b])
                s, r, d = _bilinear_scalar_eval(q, self.body_a, w_a, body_b=self.body_b, w_b=w_b, u_b=u_e)
                _, d1, d2 = self._scalar_potential(s)
                h = _bilinear_scalar_coupled_hessian(r, d, d1, d2, w_a, w_b=w_b, u_b=u_e)
            else:
                assert self.world_b is not None and self.world_frame_b is not None
                s, r, d = _bilinear_scalar_eval(
                    q, self.body_a, w_a, world_b=self.world_b, world_dir_b=self.world_frame_b[:, :, 0]
                )
                _, d1, d2 = self._scalar_potential(s)
                h = _bilinear_scalar_coupled_hessian(r, d, d1, d2, w_a)

        if spd_eps is not None:
            h = spd_project_dense(h, spd_eps)
        elif project_psd:
            h = spd_project_dense(h, 0.0)
        return h


# ----------------------------------------------------------------------------------------------
# JointLimit: Unilateral C^2 angle / stroke limit potential
# ----------------------------------------------------------------------------------------------


class JointLimit(_JointCoordinatePotential):
    """Unilateral C^2 joint angle/stroke limit potential for Revolute or Prismatic ABD joints.

    Drops directly into ``ABDSystem(joints=...)`` alongside bilateral joints.
    Strictly O(3)-invariant in body-body mode with exact gradient, 3x3 diagonal blocks,
    12x12/24x24 coupled Hessian, and HVP.
    """

    def __init__(
        self,
        *,
        joint_type: str,
        body_a,
        frame_a: torch.Tensor,
        lower,
        upper,
        stiffness,
        barrier: str = "cubic",
        margin=None,
        transition=None,
        body_b=None,
        frame_b: torch.Tensor | None = None,
        world_frame_b: torch.Tensor | None = None,
        local_a=None,
        local_b=None,
        world_b=None,
        dtype: torch.dtype = torch.float64,
        device=None,
    ):
        ref = self._init_geometry(
            joint_type=joint_type,
            body_a=body_a,
            frame_a=frame_a,
            body_b=body_b,
            frame_b=frame_b,
            world_frame_b=world_frame_b,
            local_a=local_a,
            local_b=local_b,
            world_b=world_b,
            dtype=dtype,
            device=device,
        )
        n = self.body_a.numel()
        self.lower = _fparam(lower, n, ref)
        self.upper = _fparam(upper, n, ref)
        if n > 0 and bool((self.lower >= self.upper).any()):
            raise ValueError("joint limit requires strictly lower < upper")
        if joint_type == "revolute" and n > 0:
            finite_span = torch.isfinite(self.lower) & torch.isfinite(self.upper)
            if bool(((self.upper - self.lower)[finite_span] >= 2.0 * math.pi).any()):
                raise ValueError("revolute limit span must be strictly less than 2*pi")
        self.stiffness = _fparam(stiffness, n, ref)
        if barrier not in ("cubic", "log"):
            raise ValueError(f"unsupported barrier {barrier!r}; expected 'cubic' or 'log'")
        self.barrier = barrier
        self.margin = None if margin is None else _fparam(margin, n, ref)
        self.transition = None if transition is None else _fparam(transition, n, ref)

    @classmethod
    def for_revolute(
        cls,
        joint: RevoluteJoint,
        lower,
        upper,
        stiffness,
        *,
        barrier: str = "cubic",
        margin=None,
        transition=None,
    ) -> JointLimit:
        """Construct a unilateral C^2 angle limit (radians) bound to an existing ``RevoluteJoint``."""
        return cls(
            joint_type="revolute",
            body_a=joint.body_a,
            frame_a=joint.frame_a,
            body_b=joint.body_b,
            frame_b=joint.frame_b,
            world_frame_b=joint.world_frame_b,
            lower=lower,
            upper=upper,
            stiffness=stiffness,
            barrier=barrier,
            margin=margin,
            transition=transition,
            dtype=joint.stiffness.dtype,
            device=joint.stiffness.device,
        )

    @classmethod
    def for_prismatic(
        cls,
        joint: PrismaticJoint,
        lower,
        upper,
        stiffness,
        *,
        barrier: str = "cubic",
        margin=None,
        transition=None,
    ) -> JointLimit:
        """Construct a unilateral C^2 stroke limit (metres) bound to an existing ``PrismaticJoint``."""
        return cls(
            joint_type="prismatic",
            body_a=joint.body_a,
            frame_a=joint.frame_a,
            body_b=joint.body_b,
            frame_b=joint.frame_b,
            world_frame_b=joint.world_frame_b,
            local_a=joint.local_a,
            local_b=joint.local_b,
            world_b=joint.world_b,
            lower=lower,
            upper=upper,
            stiffness=stiffness,
            barrier=barrier,
            margin=margin,
            transition=transition,
            dtype=joint.stiffness.dtype,
            device=joint.stiffness.device,
        )

    @classmethod
    def from_axes(
        cls,
        *,
        joint_type: str,
        body_a,
        axis_a,
        lower,
        upper,
        stiffness,
        barrier: str = "cubic",
        margin=None,
        transition=None,
        body_b=None,
        axis_b=None,
        world_axis_b=None,
        ref_a=None,
        ref_b=None,
        world_ref_b=None,
        local_a=None,
        local_b=None,
        world_b=None,
        dtype: torch.dtype = torch.float64,
        device=None,
    ) -> JointLimit:
        """Construct a ``JointLimit`` directly from axis vectors without an existing joint object."""
        ref = torch.zeros((), dtype=dtype, device=device)
        ax_a = _float_like(axis_a, ref).reshape(-1, 3)
        fa = _orthonormal_frame(ax_a, None if ref_a is None else _float_like(ref_a, ref))
        if body_b is not None:
            if axis_b is None:
                raise ValueError("axis_b is required with body_b")
            fb = _orthonormal_frame(_float_like(axis_b, ref).reshape(-1, 3), None if ref_b is None else _float_like(ref_b, ref))
            wfb = None
        else:
            if world_axis_b is None:
                raise ValueError("world_axis_b is required when body_b is None")
            fb = None
            wfb = _orthonormal_frame(
                _float_like(world_axis_b, ref).reshape(-1, 3),
                None if world_ref_b is None else _float_like(world_ref_b, ref),
            )
        return cls(
            joint_type=joint_type,
            body_a=body_a,
            frame_a=fa,
            body_b=body_b,
            frame_b=fb,
            world_frame_b=wfb,
            local_a=local_a,
            local_b=local_b,
            world_b=world_b,
            lower=lower,
            upper=upper,
            stiffness=stiffness,
            barrier=barrier,
            margin=margin,
            transition=transition,
            dtype=dtype,
            device=device,
        )

    def _theta_offset(self, ref: torch.Tensor) -> torch.Tensor:
        # Center the atan2 branch cut at the antipode of the midpoint so intervals near +-pi have no cut.
        lo = self.lower.to(dtype=ref.dtype, device=ref.device)
        hi = self.upper.to(dtype=ref.dtype, device=ref.device)
        both = torch.isfinite(lo) & torch.isfinite(hi)
        return torch.where(both, 0.5 * (lo + hi), torch.zeros_like(lo))

    def _scalar_potential(self, coord: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return c2_unilateral_limit_potential(
            coord,
            self.lower,
            self.upper,
            self.stiffness,
            barrier=self.barrier,
            margin=self.margin,
            transition=self.transition,
        )

    def overshoot(self, q: torch.Tensor, lengths) -> torch.Tensor:
        """Non-negative limit violation ``max(0, lower - coord, coord - upper)`` (rad or m)."""
        c = self.coordinate(q, lengths)
        lo = self.lower.to(dtype=c.dtype, device=c.device)
        hi = self.upper.to(dtype=c.dtype, device=c.device)
        v_lo = torch.where(torch.isfinite(lo), (lo - c).clamp_min(0.0), torch.zeros_like(c))
        v_hi = torch.where(torch.isfinite(hi), (c - hi).clamp_min(0.0), torch.zeros_like(c))
        return torch.maximum(v_lo, v_hi)

    def drift(self, q: torch.Tensor, lengths, *, x_vertices: torch.Tensor | None = None) -> torch.Tensor:
        # For prismatic limits, overshoot is in metres; for revolute limits, return None so angular
        # overshoot in radians isn't mixed with millimetre positional drift in abd_metrics().
        if self.joint_type == "prismatic":
            return self.overshoot(q, lengths)
        return q.new_zeros((0,))


# ----------------------------------------------------------------------------------------------
# JointPDServo: Implicit PD compliant impedance servo with smooth Huber torque saturation
# ----------------------------------------------------------------------------------------------


class JointPDServo(_JointCoordinatePotential):
    """Implicit PD compliant servo with smooth Pseudo-Huber torque/thrust saturation.

    Drops directly into ``ABDSystem(joints=...)``. Under obstacle contact, smooth torque saturation
    ``|tau| < tau_max`` yields naturally with strictly positive curvature ``d2 > 0``.
    """

    def __init__(
        self,
        *,
        joint_type: str,
        body_a,
        frame_a: torch.Tensor,
        target,
        kp,
        kd=0.0,
        prev_coord=None,
        target_vel=0.0,
        dt: float = 1.0 / 60.0,
        tau_max=None,
        body_b=None,
        frame_b: torch.Tensor | None = None,
        world_frame_b: torch.Tensor | None = None,
        local_a=None,
        local_b=None,
        world_b=None,
        dtype: torch.dtype = torch.float64,
        device=None,
    ):
        ref = self._init_geometry(
            joint_type=joint_type,
            body_a=body_a,
            frame_a=frame_a,
            body_b=body_b,
            frame_b=frame_b,
            world_frame_b=world_frame_b,
            local_a=local_a,
            local_b=local_b,
            world_b=world_b,
            dtype=dtype,
            device=device,
        )
        if dt <= 0.0:
            raise ValueError("dt must be strictly positive")
        n = self.body_a.numel()
        self.target = _fparam(target, n, ref).clone()
        self.kp = _fparam(kp, n, ref)
        self.kd = _fparam(kd, n, ref)
        self.stiffness = self.kp  # alias for _JointBase convention
        self.prev_coord = None if prev_coord is None else _fparam(prev_coord, n, ref).clone()
        self.target_vel = _fparam(target_vel, n, ref).clone()
        self.dt = float(dt)
        self.tau_max = None if tau_max is None else _fparam(tau_max, n, ref)

    @classmethod
    def for_revolute(
        cls,
        joint: RevoluteJoint,
        target,
        kp,
        *,
        kd=0.0,
        prev_angle=None,
        target_vel=0.0,
        dt: float = 1.0 / 60.0,
        tau_max=None,
    ) -> JointPDServo:
        """Construct an implicit PD torque servo bound to an existing ``RevoluteJoint``."""
        return cls(
            joint_type="revolute",
            body_a=joint.body_a,
            frame_a=joint.frame_a,
            body_b=joint.body_b,
            frame_b=joint.frame_b,
            world_frame_b=joint.world_frame_b,
            target=target,
            kp=kp,
            kd=kd,
            prev_coord=prev_angle,
            target_vel=target_vel,
            dt=dt,
            tau_max=tau_max,
            dtype=joint.stiffness.dtype,
            device=joint.stiffness.device,
        )

    @classmethod
    def for_prismatic(
        cls,
        joint: PrismaticJoint,
        target,
        kp,
        *,
        kd=0.0,
        prev_stroke=None,
        target_vel=0.0,
        dt: float = 1.0 / 60.0,
        tau_max=None,
    ) -> JointPDServo:
        """Construct an implicit PD force servo bound to an existing ``PrismaticJoint``."""
        return cls(
            joint_type="prismatic",
            body_a=joint.body_a,
            frame_a=joint.frame_a,
            body_b=joint.body_b,
            frame_b=joint.frame_b,
            world_frame_b=joint.world_frame_b,
            local_a=joint.local_a,
            local_b=joint.local_b,
            world_b=joint.world_b,
            target=target,
            kp=kp,
            kd=kd,
            prev_coord=prev_stroke,
            target_vel=target_vel,
            dt=dt,
            tau_max=tau_max,
            dtype=joint.stiffness.dtype,
            device=joint.stiffness.device,
        )

    def set_target(self, target, *, target_vel=None) -> None:
        """Update target coordinate (and optionally target velocity) in-place (CUDA-graph safe)."""
        n = self.body_a.numel()
        t_new = _fparam(target, n, self.target)
        if self.target.shape == t_new.shape and self.target.device == t_new.device and self.target.dtype == t_new.dtype:
            self.target.copy_(t_new)
        else:
            self.target = t_new.clone()
        if target_vel is not None:
            tv_new = _fparam(target_vel, n, self.target)
            if (
                self.target_vel.shape == tv_new.shape
                and self.target_vel.device == tv_new.device
                and self.target_vel.dtype == tv_new.dtype
            ):
                self.target_vel.copy_(tv_new)
            else:
                self.target_vel = tv_new.clone()

    def set_prev(self, prev_coord) -> None:
        """Set previous-step joint coordinate used by the implicit damping term (in-place when allocated)."""
        n = self.body_a.numel()
        p_new = _fparam(prev_coord, n, self.target)
        if (
            self.prev_coord is not None
            and self.prev_coord.shape == p_new.shape
            and self.prev_coord.device == p_new.device
            and self.prev_coord.dtype == p_new.dtype
        ):
            self.prev_coord.copy_(p_new)
        else:
            self.prev_coord = p_new.clone()

    def step_prev(self, q: torch.Tensor, lengths) -> torch.Tensor:
        """Record the current coordinate from state ``q`` as ``prev_coord`` for the next timestep."""
        c = self.coordinate(q, lengths).detach()
        c_cast = c.to(dtype=self.target.dtype, device=self.target.device)
        if (
            self.prev_coord is not None
            and self.prev_coord.shape == c_cast.shape
            and self.prev_coord.device == c_cast.device
            and self.prev_coord.dtype == c_cast.dtype
        ):
            self.prev_coord.copy_(c_cast)
        else:
            self.prev_coord = c_cast.clone()
        return c

    def _theta_offset(self, ref: torch.Tensor) -> torch.Tensor:
        # Center the revolute measurement frame at the effective PD equilibrium so tracking error
        # has no branch-cut discontinuity near target or prev_coord.
        tgt = self.target.to(dtype=ref.dtype, device=ref.device)
        if self.prev_coord is None:
            return tgt
        kp_t = self.kp.to(dtype=ref.dtype, device=ref.device)
        k_d_eff = self.kd.to(dtype=ref.dtype, device=ref.device) / self.dt
        k_eff = kp_t + k_d_eff
        prev = self.prev_coord.to(dtype=ref.dtype, device=ref.device)
        # Unwrap prev relative to target to keep the shortest arc
        diff = torch.atan2(torch.sin(prev - tgt), torch.cos(prev - tgt))
        prev_unwrapped = tgt + diff
        tvel = self.target_vel.to(dtype=ref.dtype, device=ref.device)
        q_eff = (kp_t * tgt + k_d_eff * (prev_unwrapped + self.dt * tvel)) / k_eff.clamp_min(1e-30)
        return torch.where(k_eff > 0.0, q_eff, tgt)

    def _scalar_potential(self, coord: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        prev = self.prev_coord
        if self.joint_type == "revolute" and prev is not None:
            # Keep prev consistent with the unwrapped branch around target
            tgt = self.target.to(dtype=coord.dtype, device=coord.device)
            p = prev.to(dtype=coord.dtype, device=coord.device)
            prev = tgt + torch.atan2(torch.sin(p - tgt), torch.cos(p - tgt))
        e, d1, d2, _ = implicit_pd_servo_potential(
            coord,
            self.target,
            self.kp,
            kd=self.kd,
            prev_val=prev,
            target_vel=self.target_vel,
            dt=self.dt,
            tau_max=self.tau_max,
        )
        return e, d1, d2

    def torque(self, q: torch.Tensor, lengths) -> torch.Tensor:
        """Generalized actuator torque (N*m for revolute) or thrust force (N for prismatic)."""
        c = self.coordinate(q, lengths)
        _, d1, _ = self._scalar_potential(c)
        return -d1

    def drift(self, q: torch.Tensor, lengths, *, x_vertices: torch.Tensor | None = None) -> torch.Tensor:
        # Compliant servos intentionally yield away from target under contact; do not count as kinematic drift.
        return q.new_zeros((0,))
