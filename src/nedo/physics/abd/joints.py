"""Bilateral joints (Ball, Revolute, Distance, Fixed, Prismatic) for Affine Body Dynamics."""
from __future__ import annotations

from typing import NamedTuple

import torch

from .math import (
    ABDTerms,
    _convert,
    _diag6_mask,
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
    spd_project_sym3x3,
    sym3x3_matvec,
    unpack_sym3x3,
)

# ----------------------------------------------------------------------------------------------
# Shared helpers for coupled Hessians, frames, and bilinear joint coordinates
# ----------------------------------------------------------------------------------------------


def spd_project_dense(h: torch.Tensor, eps: float = 0.0, *, relative: bool = False) -> torch.Tensor:
    """Project symmetric ``(..., D, D)`` dense Hessian blocks onto the PSD/SPD cone (``eig >= eps``)."""
    h_sym = 0.5 * (h + h.transpose(-1, -2))
    if h_sym.shape[0] == 0:
        return h_sym
    finite = torch.isfinite(h_sym).all(dim=(-2, -1), keepdim=True)
    dim = h_sym.shape[-1]
    eye = torch.eye(dim, dtype=h_sym.dtype, device=h_sym.device).expand_as(h_sym)
    h_safe = torch.where(finite, h_sym, eye)
    scale = h_safe.abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1e-30)
    evals_s, evecs = torch.linalg.eigh(h_safe / scale)
    evals = evals_s * scale.squeeze(-1)
    if relative:
        tiny = torch.finfo(evals.dtype).tiny
        floor = eps * evals.abs().amax(dim=-1, keepdim=True).clamp_min(max(tiny, 1e-30))
        evals = torch.maximum(evals, floor)
    else:
        evals = evals.clamp_min(eps)
    out = (evecs * evals.unsqueeze(-2)) @ evecs.transpose(-1, -2)
    out = 0.5 * (out + out.transpose(-1, -2))
    return torch.where(finite, out, eye * max(eps, 1e-6))


def _orthonormal_frame(axis: torch.Tensor, ref: torch.Tensor | None = None) -> torch.Tensor:
    """Build right-handed orthonormal triad ``(J, 3, 3)`` with columns ``[e, t1, t2]``."""
    axis_norm = axis.norm(dim=-1, keepdim=True)
    if axis.shape[0] > 0 and bool((axis_norm < 1e-12).any()):
        raise ValueError("joint axis must be non-zero")
    e = axis / axis_norm.clamp_min(1e-12)
    if ref is None:
        use_x = e[..., 0].abs() < 0.9
        cand = torch.zeros_like(e)
        cand[..., 0] = use_x.to(e.dtype)
        cand[..., 1] = (~use_x).to(e.dtype)
        t1 = cand - (cand * e).sum(dim=-1, keepdim=True) * e
    else:
        ref_t = ref.to(dtype=e.dtype, device=e.device).reshape(-1, 3)
        if ref_t.shape[0] == 1 and e.shape[0] > 1:
            ref_t = ref_t.expand(e.shape[0], 3)
        if ref_t.shape[0] != e.shape[0]:
            raise ValueError("ref must have one row per joint")
        t1 = ref_t - (ref_t * e).sum(dim=-1, keepdim=True) * e
        if e.shape[0] > 0 and bool((t1.norm(dim=-1) < 1e-8).any()):
            raise ValueError("ref axis must not be parallel to joint axis")
    t1 = t1 / t1.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    t2 = torch.linalg.cross(e, t1, dim=-1)
    return torch.stack((e, t1, t2), dim=-1)


def _direction_weights(local_dir: torch.Tensor, lengths_per_sample: torch.Tensor) -> torch.Tensor:
    """Translation-invariant node weights ``(J, 4)`` mapping nodes to ``A u = sum_i w_i q_i``."""
    w_axes = local_dir / lengths_per_sample.reshape(-1, 1)
    return torch.cat((-w_axes.sum(dim=-1, keepdim=True), w_axes), dim=-1)


def _pair_quadratic_coupled_hessian(
    stiffness: torch.Tensor,
    weights_a: torch.Tensor,
    *,
    weights_b: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact ``(J, 12, 12)`` (world) or ``(J, 24, 24)`` (body-body) Hessian of ``1/2 k ||y_A - y_B||^2``."""
    w = weights_a if weights_b is None else torch.cat((weights_a, -weights_b), dim=-1)
    j = w.shape[0]
    n_nodes = w.shape[1]
    if j == 0:
        return w.new_zeros((0, n_nodes * 3, n_nodes * 3))
    k = stiffness.reshape(j, 1, 1)
    outer = k * (w.unsqueeze(-1) * w.unsqueeze(-2))  # (J, N, N)
    eye = _eye3(w)
    return (outer[:, :, None, :, None] * eye[None, None, :, None, :]).reshape(j, n_nodes * 3, n_nodes * 3)


def _point_block_coupled_hessian(
    h_point_3x3: torch.Tensor,
    weights_a: torch.Tensor,
    *,
    weights_b: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact ``(J, 12, 12)`` or ``(J, 24, 24)`` Hessian for ``d(y_A - y_B)^T H_point d(y_A - y_B)``."""
    w = weights_a if weights_b is None else torch.cat((weights_a, -weights_b), dim=-1)
    j = w.shape[0]
    n_nodes = w.shape[1]
    if j == 0:
        return w.new_zeros((0, n_nodes * 3, n_nodes * 3))
    ww = w.unsqueeze(-1) * w.unsqueeze(-2)  # (J, N, N)
    return (ww[:, :, None, :, None] * h_point_3x3[:, None, :, None, :]).reshape(j, n_nodes * 3, n_nodes * 3)


def _bilinear_scalar_eval(
    q: torch.Tensor,
    body_a: torch.Tensor,
    w_a: torch.Tensor,
    *,
    body_b: torch.Tensor | None = None,
    w_b: torch.Tensor | None = None,
    u_b: torch.Tensor | None = None,
    world_b: torch.Tensor | None = None,
    world_dir_b: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate bilinear O(3)-invariant scalar ``f = (x_A - x_B) . d_B``, returning ``(f, r, d)``."""
    nodes = body_nodes(q)
    y_a = (w_a.unsqueeze(-1) * nodes[body_a]).sum(dim=1)
    if body_b is not None:
        assert w_b is not None and u_b is not None
        nodes_b = nodes[body_b]
        y_b = (w_b.unsqueeze(-1) * nodes_b).sum(dim=1)
        d = (u_b.unsqueeze(-1) * nodes_b).sum(dim=1)
    else:
        y_b = _float_like(world_b, q).reshape(-1, 3)
        d = _float_like(world_dir_b, q).reshape(-1, 3)
    r = y_a - y_b
    f = (r * d).sum(dim=-1)
    return f, r, d


def _bilinear_scalar_grad_hess(
    r: torch.Tensor,
    d: torch.Tensor,
    d1: torch.Tensor,
    d2: torch.Tensor,
    num_bodies: int,
    body_a: torch.Tensor,
    w_a: torch.Tensor,
    *,
    body_b: torch.Tensor | None = None,
    w_b: torch.Tensor | None = None,
    u_b: torch.Tensor | None = None,
    need_hess: bool = True,
    grad_out: torch.Tensor | None = None,
    hess_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Accumulate exact gradient and 3x3 diagonal Hessian blocks of ``psi(f)`` for ``f = (x_A - x_B) . d_B``."""
    n_nodes = int(num_bodies) * 4
    idx_a = _node_index(body_a, r)
    f_a = d1.unsqueeze(-1) * d
    grad = _scatter_nodes(f_a, idx_a, w_a, n_nodes, out=grad_out)
    idx_b = None
    if body_b is not None:
        assert w_b is not None and u_b is not None
        idx_b = _node_index(body_b, r)
        _scatter_nodes(-f_a, idx_b, w_b, n_nodes, out=grad)
        _scatter_nodes(d1.unsqueeze(-1) * r, idx_b, u_b, n_nodes, out=grad)

    hess6 = hess_out
    if need_hess:
        h_a_point = outer_sym6(d, d2, 0.0)
        hess6 = _scatter_node_blocks(h_a_point, idx_a, w_a, n_nodes, out=hess_out)
        if body_b is not None:
            assert idx_b is not None and w_b is not None and u_b is not None
            if body_a.numel() > 0:
                g_b = -w_b.unsqueeze(-1) * d.unsqueeze(1) + u_b.unsqueeze(-1) * r.unsqueeze(1)  # (J, 4, 3)
                diag_b = -2.0 * d1.unsqueeze(-1) * w_b * u_b  # (J, 4)
                h_b_nodes = outer_sym6(
                    g_b.reshape(-1, 3),
                    d2.unsqueeze(-1).expand(-1, 4).reshape(-1),
                    diag_b.reshape(-1),
                )
                hess6.index_add_(0, idx_b.reshape(-1), h_b_nodes)
    return grad, hess6


def _bilinear_scalar_coupled_hessian(
    r: torch.Tensor,
    d: torch.Tensor,
    d1: torch.Tensor,
    d2: torch.Tensor,
    w_a: torch.Tensor,
    *,
    w_b: torch.Tensor | None = None,
    u_b: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact ``(J, 12, 12)`` or ``(J, 24, 24)`` coupled Hessian of ``psi(f)`` for ``f = (x_A - x_B) . d_B``."""
    j = w_a.shape[0]
    if w_b is None:
        if j == 0:
            return w_a.new_zeros((0, 12, 12))
        g_a = (w_a.unsqueeze(-1) * d.unsqueeze(1)).reshape(j, 12)
        return d2.reshape(j, 1, 1) * (g_a.unsqueeze(-1) * g_a.unsqueeze(-2))
    assert u_b is not None
    if j == 0:
        return w_a.new_zeros((0, 24, 24))
    g_a = w_a.unsqueeze(-1) * d.unsqueeze(1)
    g_b = -w_b.unsqueeze(-1) * d.unsqueeze(1) + u_b.unsqueeze(-1) * r.unsqueeze(1)
    g_flat = torch.cat((g_a, g_b), dim=1).reshape(j, 24)
    h = d2.reshape(j, 1, 1) * (g_flat.unsqueeze(-1) * g_flat.unsqueeze(-2))

    # Geometric stiffness term d1 * H_f (block scalar multiples of I_3)
    s_mat = w_a.new_zeros((j, 8, 8))
    wu_ab = w_a.unsqueeze(-1) * u_b.unsqueeze(-2)  # (J, 4, 4)
    s_mat[:, :4, 4:] = wu_ab
    s_mat[:, 4:, :4] = wu_ab.transpose(-1, -2)
    wu_bb = w_b.unsqueeze(-1) * u_b.unsqueeze(-2)
    s_mat[:, 4:, 4:] = -(wu_bb + wu_bb.transpose(-1, -2))
    eye = _eye3(w_a)
    h_geom = (
        (d1.reshape(j, 1, 1) * s_mat)[:, :, None, :, None] * eye[None, None, :, None, :]
    ).reshape(j, 24, 24)
    return h + h_geom


def _bilinear_scalar_hvp(
    v: torch.Tensor,
    r: torch.Tensor,
    d: torch.Tensor,
    d1: torch.Tensor,
    d2: torch.Tensor,
    num_bodies: int,
    body_a: torch.Tensor,
    w_a: torch.Tensor,
    *,
    body_b: torch.Tensor | None = None,
    w_b: torch.Tensor | None = None,
    u_b: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact HVP ``(nabla^2 psi(f)) v`` for ``f = (x_A - x_B) . d_B``."""
    n_nodes = int(num_bodies) * 4
    out = v.new_zeros((n_nodes, 3))
    if body_a.numel() == 0:
        return out
    v_nodes = body_nodes(v)
    dy_a = (w_a.unsqueeze(-1) * v_nodes[body_a]).sum(dim=1)
    if body_b is not None:
        assert w_b is not None and u_b is not None
        vb = v_nodes[body_b]
        dy_b = (w_b.unsqueeze(-1) * vb).sum(dim=1)
        dd = (u_b.unsqueeze(-1) * vb).sum(dim=1)
        dr = dy_a - dy_b
        df = (dr * d).sum(dim=-1) + (r * dd).sum(dim=-1)
    else:
        dr = dy_a
        dd = torch.zeros_like(dy_a)
        df = (dr * d).sum(dim=-1)

    coeff = d2 * df
    idx_a = _node_index(body_a, v)
    f_a = coeff.unsqueeze(-1) * d + d1.unsqueeze(-1) * dd
    _scatter_nodes(f_a, idx_a, w_a, n_nodes, out=out)
    if body_b is not None:
        assert w_b is not None and u_b is not None
        idx_b = _node_index(body_b, v)
        _scatter_nodes(-f_a, idx_b, w_b, n_nodes, out=out)
        f_u = coeff.unsqueeze(-1) * r + d1.unsqueeze(-1) * dr
        _scatter_nodes(f_u, idx_b, u_b, n_nodes, out=out)
    return out


def _cache_q(obj, q: torch.Tensor) -> None:
    try:
        obj._cached_q = q.detach()
    except RuntimeError:
        pass


def _resolve_q(obj, q: torch.Tensor | None, ref: torch.Tensor) -> torch.Tensor:
    if q is not None:
        return q
    cached = getattr(obj, "_cached_q", None)
    if cached is None:
        raise ValueError(f"{type(obj).__name__}.hvp requires q=... (or a prior energy_grad_hess call)")
    if cached.dtype != ref.dtype or cached.device != ref.device:
        return cached.to(dtype=ref.dtype, device=ref.device)
    return cached

# ----------------------------------------------------------------------------------------------
# Bilateral joints
# ----------------------------------------------------------------------------------------------


class _PairQuadratic(NamedTuple):
    energy: torch.Tensor
    grad: torch.Tensor
    hess6: torch.Tensor
    residual: torch.Tensor  # y_A - y_B
    force_a: torch.Tensor  # dE/dy_A


def _pair_quadratic(
    q: torch.Tensor,
    num_bodies: int,
    stiffness: torch.Tensor,
    body_a: torch.Tensor,
    weights_a: torch.Tensor,
    *,
    body_b: torch.Tensor | None = None,
    weights_b: torch.Tensor | None = None,
    target_b: torch.Tensor | None = None,
    need_hess: bool = True,
    idx_a: torch.Tensor | None = None,
    idx_b: torch.Tensor | None = None,
    grad_out: torch.Tensor | None = None,
    hess_out: torch.Tensor | None = None,
    per_row_energy: bool = False,
) -> _PairQuadratic:
    """``E = sum_j 1/2 k_j ||y_A - y_B||^2`` with ``y_A = sum_i w_a[i] q[body_a, i]``.

    ``y_B`` is either another body anchor (``body_b``/``weights_b``) or a constant ``target_b``.
    """
    nodes = body_nodes(q)
    n_nodes = int(num_bodies) * 4
    if idx_a is None:
        idx_a = _node_index(body_a, q)
    y_a = (weights_a.unsqueeze(-1) * nodes[body_a]).sum(dim=1)
    if body_b is not None:
        if idx_b is None:
            idx_b = _node_index(body_b, q)
        y_b = (weights_b.unsqueeze(-1) * nodes[body_b]).sum(dim=1)
    else:
        idx_b = None
        y_b = _float_like(target_b, q).reshape(-1, 3)

    residual = y_a - y_b
    k = stiffness.reshape(-1, 1)
    if per_row_energy:
        energy = 0.5 * (stiffness.reshape(-1) * residual.square().sum(dim=-1))
    else:
        energy = 0.5 * (stiffness.reshape(-1) * residual.square().sum(dim=-1)).sum()
    force_a = k * residual
    grad = _scatter_nodes(force_a, idx_a, weights_a, n_nodes, out=grad_out)
    if idx_b is not None:
        _scatter_nodes(-force_a, idx_b, weights_b, n_nodes, out=grad)

    hess6 = hess_out
    if need_hess:
        h_point = k * _diag6_mask(q)
        hess6 = _scatter_node_blocks(h_point, idx_a, weights_a, n_nodes, out=hess_out)
        if idx_b is not None:
            _scatter_node_blocks(h_point, idx_b, weights_b, n_nodes, out=hess6)
    return _PairQuadratic(energy, grad, hess6, residual, force_a)


def _pair_quadratic_hvp(
    v: torch.Tensor,
    num_bodies: int,
    stiffness: torch.Tensor,
    body_a: torch.Tensor,
    weights_a: torch.Tensor,
    *,
    body_b: torch.Tensor | None = None,
    weights_b: torch.Tensor | None = None,
) -> torch.Tensor:
    nodes = body_nodes(v)
    n_nodes = int(num_bodies) * 4
    dy_a = (weights_a.unsqueeze(-1) * nodes[body_a]).sum(dim=1)
    if body_b is not None:
        dy_b = (weights_b.unsqueeze(-1) * nodes[body_b]).sum(dim=1)
    else:
        dy_b = torch.zeros_like(dy_a)
    force_a = stiffness.reshape(-1, 1) * (dy_a - dy_b)
    out = _scatter_nodes(force_a, _node_index(body_a, v), weights_a, n_nodes)
    if body_b is not None:
        out = out + _scatter_nodes(-force_a, _node_index(body_b, v), weights_b, n_nodes)
    return out


class _JointBase:
    """Common plumbing for batched joint constraints (one row per joint)."""

    body_a: torch.Tensor
    body_b: torch.Tensor | None
    mode_b: str
    stiffness: torch.Tensor

    def __len__(self) -> int:
        return int(self.body_a.numel())

    def to(self, dtype: torch.dtype, device=None):
        return _convert(self, dtype, device)

    def _validate(self, ref: torch.Tensor) -> None:
        if self.body_a.numel() == 0:
            return
        if int(self.body_a.min()) < 0:
            raise ValueError("body_a must be non-negative")
        if self.body_b is not None and self.body_b.numel() > 0:
            if self.body_b.numel() != self.body_a.numel():
                raise ValueError("body_b must have the same length as body_a")
            if int(self.body_b.min()) < 0:
                raise ValueError("body_b must be non-negative")

    def drift(self, q: torch.Tensor, lengths, *, x_vertices: torch.Tensor | None = None) -> torch.Tensor:
        raise NotImplementedError


class BallJoint(_JointBase):
    """Bilateral ball joint ``E = 1/2 k_j ||x_A(q) - x_B(q)||^2`` (batched, one row per joint).

    ``x_B`` is one of: an anchor on another body (``body_b`` + ``local_b``), a fixed world point
    (``world_b``) or a deformable vertex (``vertex_b``, positions read from ``x_vertices``).
    """

    def __init__(
        self,
        body_a,
        local_a,
        stiffness,
        *,
        body_b=None,
        local_b=None,
        world_b=None,
        vertex_b=None,
        dtype: torch.dtype = torch.float64,
        device=None,
    ):
        ref = torch.zeros((), dtype=dtype, device=device)
        self.body_a = _long_ids(body_a, ref)
        self.local_a = _float_like(local_a, ref).reshape(-1, 3)
        self.stiffness = _fparam(stiffness, self.body_a.numel(), ref)
        if self.local_a.shape[0] != self.body_a.numel():
            raise ValueError("local_a must have one row per joint")
        if self.stiffness.numel() != self.body_a.numel():
            raise ValueError("stiffness must have one entry per joint")

        given = [body_b is not None, world_b is not None, vertex_b is not None]
        if sum(given) != 1:
            raise ValueError("exactly one of body_b, world_b, vertex_b must be given")
        if body_b is not None:
            if local_b is None:
                raise ValueError("local_b is required with body_b")
            self.mode_b = "body"
            self.body_b = _long_ids(body_b, ref)
            self.local_b = _float_like(local_b, ref).reshape(-1, 3)
            self.world_b = None
            self.vertex_b = None
        elif world_b is not None:
            self.mode_b = "world"
            self.body_b = None
            self.local_b = None
            self.world_b = _float_like(world_b, ref).reshape(-1, 3)
            self.vertex_b = None
        else:
            self.mode_b = "vertex"
            self.body_b = None
            self.local_b = None
            self.world_b = None
            self.vertex_b = _long_ids(vertex_b, ref)
        self._validate(ref)

    # -- kinematics ---------------------------------------------------------------------------
    def _weights(self, lengths: torch.Tensor):
        w_a = node_weights(self.local_a.to(lengths.dtype), lengths[self.body_a])
        w_b = None
        if self.mode_b == "body":
            w_b = node_weights(self.local_b.to(lengths.dtype), lengths[self.body_b])
        return w_a, w_b

    def anchor_positions(self, q: torch.Tensor, lengths, *, x_vertices: torch.Tensor | None = None):
        nodes = body_nodes(q)
        len_v = _lengths(lengths, q)
        w_a, w_b = self._weights(len_v)
        x_a = (w_a.unsqueeze(-1) * nodes[self.body_a]).sum(dim=1)
        if self.mode_b == "body":
            x_b = (w_b.unsqueeze(-1) * nodes[self.body_b]).sum(dim=1)
        elif self.mode_b == "world":
            x_b = self.world_b.to(dtype=q.dtype, device=q.device)
        else:
            if x_vertices is None:
                raise ValueError("x_vertices is required for body-vertex ball joints")
            x_b = x_vertices[self.vertex_b]
        return x_a, x_b

    # -- energy -------------------------------------------------------------------------------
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
        len_v = _lengths(lengths, q, validate=_validate)
        w_a, w_b = self._weights(len_v)
        k = _float_like(self.stiffness, q)
        if self.mode_b == "body":
            res = _pair_quadratic(
                q, num_bodies, k, self.body_a, w_a, body_b=self.body_b, weights_b=w_b,
                need_hess=need_hess, grad_out=grad_out, hess_out=hess_out, per_row_energy=per_row_energy,
            )
            grad_vertices = None
        elif self.mode_b == "world":
            res = _pair_quadratic(
                q, num_bodies, k, self.body_a, w_a, target_b=self.world_b,
                need_hess=need_hess, grad_out=grad_out, hess_out=hess_out, per_row_energy=per_row_energy,
            )
            grad_vertices = None
        else:
            if x_vertices is None:
                raise ValueError("x_vertices is required for body-vertex ball joints")
            res = _pair_quadratic(
                q, num_bodies, k, self.body_a, w_a, target_b=x_vertices[self.vertex_b],
                need_hess=need_hess, grad_out=grad_out, hess_out=hess_out, per_row_energy=per_row_energy,
            )
            grad_vertices = torch.zeros_like(x_vertices)
            grad_vertices.index_add_(0, self.vertex_b, -res.force_a)
        hess6 = res.hess6
        if hess6 is not None and spd_eps is not None:
            hess6 = spd_project_sym3x3(hess6, spd_eps)
        return ABDTerms(res.energy, res.grad, hess6, grad_vertices)

    def hvp(self, v: torch.Tensor, lengths, num_bodies: int, *, q: torch.Tensor | None = None) -> torch.Tensor:
        len_v = _lengths(lengths, v)
        w_a, w_b = self._weights(len_v)
        k = self.stiffness.to(dtype=v.dtype, device=v.device)
        return _pair_quadratic_hvp(
            v, num_bodies, k, self.body_a, w_a, body_b=self.body_b, weights_b=w_b
        )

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
        """Exact ``(J, 12, 12)`` (world/vertex) or ``(J, 24, 24)`` (body-body) coupled Hessian."""
        len_v = _lengths(lengths, q, validate=_validate)
        w_a, w_b = self._weights(len_v)
        k = _float_like(self.stiffness, q)
        h = _pair_quadratic_coupled_hessian(k, w_a, weights_b=w_b)
        if spd_eps is not None:
            h = spd_project_dense(h, spd_eps)
        elif project_psd:
            h = spd_project_dense(h, 0.0)
        return h

    def drift(self, q: torch.Tensor, lengths, *, x_vertices: torch.Tensor | None = None) -> torch.Tensor:
        x_a, x_b = self.anchor_positions(q, lengths, x_vertices=x_vertices)
        return (x_a - x_b).norm(dim=-1)


class RevoluteJoint(_JointBase):
    """Ball joint at an anchor plus axis alignment ``1/2 k_axis ||A_A u_A - A_B u_B||^2``.

    The axis term is quadratic in the nodes with weights ``(0, u_1/L, u_2/L, u_3/L)``, i.e. it is
    a ball joint between the two "axis points" ``y = A u``.
    """

    def __init__(
        self,
        body_a,
        local_a,
        axis_a,
        stiffness,
        *,
        stiffness_axis,
        body_b=None,
        local_b=None,
        axis_b=None,
        world_b=None,
        world_axis_b=None,
        ref_a=None,
        ref_b=None,
        world_ref_b=None,
        dtype: torch.dtype = torch.float64,
        device=None,
    ):
        self.ball = BallJoint(
            body_a,
            local_a,
            stiffness,
            body_b=body_b,
            local_b=local_b,
            world_b=world_b,
            dtype=dtype,
            device=device,
        )
        ref = torch.zeros((), dtype=dtype, device=device)
        self.body_a = self.ball.body_a
        self.body_b = self.ball.body_b
        self.mode_b = self.ball.mode_b
        self.stiffness = self.ball.stiffness
        self.local_a = self.ball.local_a
        self.local_b = self.ball.local_b
        self.world_b = self.ball.world_b
        self.vertex_b = self.ball.vertex_b
        self.axis_a = _float_like(axis_a, ref).reshape(-1, 3)
        if self.axis_a.shape[0] != self.body_a.numel():
            raise ValueError("axis_a must have one row per joint")
        self.stiffness_axis = _fparam(stiffness_axis, self.body_a.numel(), ref)
        ref_a_t = None if ref_a is None else _float_like(ref_a, ref).reshape(-1, 3)
        self.frame_a = _orthonormal_frame(self.axis_a, ref_a_t)
        if self.mode_b == "body":
            if axis_b is None:
                raise ValueError("axis_b is required with body_b")
            self.axis_b = _float_like(axis_b, ref).reshape(-1, 3)
            self.world_axis_b = None
            ref_b_t = None if ref_b is None else _float_like(ref_b, ref).reshape(-1, 3)
            self.frame_b = _orthonormal_frame(self.axis_b, ref_b_t)
            self.world_frame_b = None
        elif self.mode_b == "world":
            if world_axis_b is None:
                raise ValueError("world_axis_b is required with world_b")
            self.axis_b = None
            self.world_axis_b = _float_like(world_axis_b, ref).reshape(-1, 3)
            self.frame_b = None
            wref_b_t = None if world_ref_b is None else _float_like(world_ref_b, ref).reshape(-1, 3)
            self.world_frame_b = _orthonormal_frame(self.world_axis_b, wref_b_t)
        else:
            raise ValueError("revolute joints support body-body and body-world coupling only")

    def __len__(self) -> int:
        return len(self.ball)

    def _axis_weights(self, lengths: torch.Tensor):
        # A u = sum_{k=1}^3 (u_k / L) (q_k - q_0) => node 0 carries weight -(sum_k u_k) / L
        # so the rotated axis vector is strictly translation-invariant.
        w_a_axes = self.axis_a.to(lengths.dtype) / lengths[self.body_a].reshape(-1, 1)
        w_a = torch.cat((-w_a_axes.sum(dim=-1, keepdim=True), w_a_axes), dim=-1)
        w_b = None
        if self.mode_b == "body":
            w_b_axes = self.axis_b.to(lengths.dtype) / lengths[self.body_b].reshape(-1, 1)
            w_b = torch.cat((-w_b_axes.sum(dim=-1, keepdim=True), w_b_axes), dim=-1)
        return w_a, w_b

    def axis_positions(self, q: torch.Tensor, lengths):
        nodes = body_nodes(q)
        len_v = _lengths(lengths, q)
        w_a, w_b = self._axis_weights(len_v)
        y_a = (w_a.unsqueeze(-1) * nodes[self.body_a]).sum(dim=1)
        if self.mode_b == "body":
            y_b = (w_b.unsqueeze(-1) * nodes[self.body_b]).sum(dim=1)
        else:
            y_b = self.world_axis_b.to(dtype=q.dtype, device=q.device)
        return y_a, y_b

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
        len_v = _lengths(lengths, q, validate=_validate)
        ball = self.ball.energy_grad_hess(
            q, len_v, num_bodies, need_hess=need_hess, _validate=False,
            grad_out=grad_out, hess_out=hess_out, per_row_energy=per_row_energy,
        )
        w_a, w_b = self._axis_weights(len_v)
        k_axis = _float_like(self.stiffness_axis, q)
        if self.mode_b == "body":
            res = _pair_quadratic(
                q, num_bodies, k_axis, self.body_a, w_a, body_b=self.body_b, weights_b=w_b,
                need_hess=need_hess, grad_out=ball.grad, hess_out=ball.hess6, per_row_energy=per_row_energy,
            )
        else:
            res = _pair_quadratic(
                q, num_bodies, k_axis, self.body_a, w_a, target_b=self.world_axis_b,
                need_hess=need_hess, grad_out=ball.grad, hess_out=ball.hess6, per_row_energy=per_row_energy,
            )
        hess6 = res.hess6 if need_hess else None
        if hess6 is not None and spd_eps is not None:
            hess6 = spd_project_sym3x3(hess6, spd_eps)
        return ABDTerms(ball.energy + res.energy, res.grad, hess6, None)

    def hvp(self, v: torch.Tensor, lengths, num_bodies: int, *, q: torch.Tensor | None = None) -> torch.Tensor:
        len_v = _lengths(lengths, v)
        out = self.ball.hvp(v, len_v, num_bodies)
        w_a, w_b = self._axis_weights(len_v)
        k_axis = self.stiffness_axis.to(dtype=v.dtype, device=v.device)
        return out + _pair_quadratic_hvp(
            v, num_bodies, k_axis, self.body_a, w_a, body_b=self.body_b, weights_b=w_b
        )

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
        h = self.ball.coupled_hessian(q, len_v, _validate=False)
        w_a, w_b = self._axis_weights(len_v)
        k_axis = _float_like(self.stiffness_axis, q)
        h = h + _pair_quadratic_coupled_hessian(k_axis, w_a, weights_b=w_b)
        if spd_eps is not None:
            h = spd_project_dense(h, spd_eps)
        elif project_psd:
            h = spd_project_dense(h, 0.0)
        return h

    def angle(self, q: torch.Tensor, lengths, *, angle_offset: torch.Tensor | float = 0.0) -> torch.Tensor:
        """O(3)-invariant signed hinge angle ``theta in (offset - pi, offset + pi]`` (radians)."""
        if self.body_a.numel() == 0:
            return q.new_zeros((0,))
        nodes = body_nodes(q)
        len_v = _lengths(lengths, q)
        u_a = self.frame_a[:, :, 1].to(dtype=q.dtype, device=q.device)
        w_a = _direction_weights(u_a, len_v[self.body_a])
        d_a = (w_a.unsqueeze(-1) * nodes[self.body_a]).sum(dim=1)

        off = _fparam(angle_offset, self.body_a.numel(), q)
        cos_o = torch.cos(off).unsqueeze(-1)
        sin_o = torch.sin(off).unsqueeze(-1)
        if self.mode_b == "body":
            assert self.body_b is not None and self.frame_b is not None
            u_b0 = self.frame_b[:, :, 1].to(dtype=q.dtype, device=q.device)
            v_b0 = self.frame_b[:, :, 2].to(dtype=q.dtype, device=q.device)
            u_b = cos_o * u_b0 + sin_o * v_b0
            v_b = -sin_o * u_b0 + cos_o * v_b0
            w_bu = _direction_weights(u_b, len_v[self.body_b])
            w_bv = _direction_weights(v_b, len_v[self.body_b])
            nb = nodes[self.body_b]
            d_bu = (w_bu.unsqueeze(-1) * nb).sum(dim=1)
            d_bv = (w_bv.unsqueeze(-1) * nb).sum(dim=1)
        else:
            assert self.world_frame_b is not None
            u_b0 = self.world_frame_b[:, :, 1].to(dtype=q.dtype, device=q.device)
            v_b0 = self.world_frame_b[:, :, 2].to(dtype=q.dtype, device=q.device)
            d_bu = cos_o * u_b0 + sin_o * v_b0
            d_bv = -sin_o * u_b0 + cos_o * v_b0
        c = (d_a * d_bu).sum(dim=-1)
        s = (d_a * d_bv).sum(dim=-1)
        return off + torch.atan2(s, c)

    joint_angle = angle

    def drift(self, q: torch.Tensor, lengths, *, x_vertices: torch.Tensor | None = None) -> torch.Tensor:
        return self.ball.drift(q, lengths)

    def axis_error(self, q: torch.Tensor, lengths) -> torch.Tensor:
        y_a, y_b = self.axis_positions(q, lengths)
        return (y_a - y_b).norm(dim=-1)


class DistanceJoint(_JointBase):
    """Bilateral distance constraint ``E = 1/2 k_d (||x_A - x_B|| - d_0)^2`` (batched)."""

    def __init__(
        self,
        body_a,
        local_a,
        rest_length,
        stiffness,
        *,
        body_b=None,
        local_b=None,
        world_b=None,
        vertex_b=None,
        dtype: torch.dtype = torch.float64,
        device=None,
    ):
        ref = torch.zeros((), dtype=dtype, device=device)
        self.body_a = _long_ids(body_a, ref)
        self.local_a = _float_like(local_a, ref).reshape(-1, 3)
        self.stiffness = _fparam(stiffness, self.body_a.numel(), ref)
        self.rest_length = _fparam(rest_length, self.body_a.numel(), ref)
        if self.local_a.shape[0] != self.body_a.numel():
            raise ValueError("local_a must have one row per joint")
        given = [body_b is not None, world_b is not None, vertex_b is not None]
        if sum(given) != 1:
            raise ValueError("exactly one of body_b, world_b, vertex_b must be given")
        if body_b is not None:
            if local_b is None:
                raise ValueError("local_b is required with body_b")
            self.mode_b = "body"
            self.body_b = _long_ids(body_b, ref)
            self.local_b = _float_like(local_b, ref).reshape(-1, 3)
            self.world_b = None
            self.vertex_b = None
        elif world_b is not None:
            self.mode_b = "world"
            self.body_b = None
            self.local_b = None
            self.world_b = _float_like(world_b, ref).reshape(-1, 3)
            self.vertex_b = None
        else:
            self.mode_b = "vertex"
            self.body_b = None
            self.local_b = None
            self.world_b = None
            self.vertex_b = _long_ids(vertex_b, ref)
        self._validate(ref)

    def _weights(self, lengths: torch.Tensor):
        w_a = node_weights(self.local_a.to(lengths.dtype), lengths[self.body_a])
        w_b = None
        if self.mode_b == "body":
            w_b = node_weights(self.local_b.to(lengths.dtype), lengths[self.body_b])
        return w_a, w_b

    def anchor_positions(
        self, q: torch.Tensor, lengths, *, x_vertices: torch.Tensor | None = None, _validate: bool = True,
    ):
        nodes = body_nodes(q)
        len_v = _lengths(lengths, q, validate=_validate)
        w_a, w_b = self._weights(len_v)
        x_a = (w_a.unsqueeze(-1) * nodes[self.body_a]).sum(dim=1)
        if self.mode_b == "body":
            x_b = (w_b.unsqueeze(-1) * nodes[self.body_b]).sum(dim=1)
        elif self.mode_b == "world":
            x_b = _float_like(self.world_b, q)
        else:
            if x_vertices is None:
                raise ValueError("x_vertices is required for body-vertex distance joints")
            x_b = x_vertices[self.vertex_b]
        return x_a, x_b

    def _point_hessian(
        self, q: torch.Tensor, lengths, x_vertices: torch.Tensor | None, *,
        project_psd: bool = False, _validate: bool = True, w_ab=None,
    ):
        """Packed 3x3 Hessian of the spring w.r.t. the anchor point, its force and the distance."""
        if w_ab is not None:
            nodes = body_nodes(q)
            w_a, w_b = w_ab
            x_a = (w_a.unsqueeze(-1) * nodes[self.body_a]).sum(dim=1)
            if self.mode_b == "body":
                x_b = (w_b.unsqueeze(-1) * nodes[self.body_b]).sum(dim=1)
            elif self.mode_b == "world":
                x_b = _float_like(self.world_b, q)
            else:
                if x_vertices is None:
                    raise ValueError("x_vertices is required for body-vertex distance joints")
                x_b = x_vertices[self.vertex_b]
        else:
            x_a, x_b = self.anchor_positions(q, lengths, x_vertices=x_vertices, _validate=_validate)
        r = x_a - x_b
        dist = r.norm(dim=-1)
        dist_safe = dist.clamp_min(1e-12)
        n = r / dist_safe.unsqueeze(-1)
        d0 = _float_like(self.rest_length, q)
        k = _float_like(self.stiffness, q)
        # Guard degenerate zero-distance singularity (avoid -1e12 * k * d0 negative curvature spike).
        s = torch.where(dist > 1e-12, (dist_safe - d0) / dist_safe, torch.zeros_like(dist))
        if project_psd:
            s = s.clamp_min(0.0)
        h_point = outer_sym6(n, k * (1.0 - s), k * s)
        force = (k * (dist - d0)).unsqueeze(-1) * n
        return h_point, force, dist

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
        len_v = _lengths(lengths, q, validate=_validate)
        w_a, w_b = self._weights(len_v)
        h_point, force, dist = self._point_hessian(q, len_v, x_vertices, _validate=False, w_ab=(w_a, w_b))
        d0 = _float_like(self.rest_length, q)
        k = _float_like(self.stiffness, q)
        e_row = 0.5 * (k * (dist - d0).square())
        energy = e_row if per_row_energy else e_row.sum()

        n_nodes = int(num_bodies) * 4
        idx_a = _node_index(self.body_a, q)
        idx_b = _node_index(self.body_b, q) if self.mode_b == "body" else None
        grad = _scatter_nodes(force, idx_a, w_a, n_nodes, out=grad_out)
        if idx_b is not None:
            _scatter_nodes(-force, idx_b, w_b, n_nodes, out=grad)
        grad_vertices = None
        if self.mode_b == "vertex":
            if x_vertices is None:
                raise ValueError("x_vertices is required for body-vertex distance joints")
            grad_vertices = torch.zeros_like(x_vertices)
            grad_vertices.index_add_(0, self.vertex_b, -force)

        hess6 = hess_out
        if need_hess:
            hess6 = _scatter_node_blocks(h_point, idx_a, w_a, n_nodes, out=hess_out)
            if idx_b is not None:
                _scatter_node_blocks(h_point, idx_b, w_b, n_nodes, out=hess6)
            if spd_eps is not None:
                hess6 = spd_project_sym3x3(hess6, spd_eps)
        return ABDTerms(energy, grad, hess6, grad_vertices)

    def hvp(self, v: torch.Tensor, lengths, num_bodies: int, *, q: torch.Tensor, x_vertices=None) -> torch.Tensor:
        len_v = _lengths(lengths, v)
        w_a, w_b = self._weights(len_v)
        h_point, _, _ = self._point_hessian(q, len_v, x_vertices)
        nodes = body_nodes(v)
        n_nodes = int(num_bodies) * 4
        d_res = (w_a.unsqueeze(-1) * nodes[self.body_a]).sum(dim=1)
        if self.mode_b == "body":
            d_res = d_res - (w_b.unsqueeze(-1) * nodes[self.body_b]).sum(dim=1)
        force_a = sym3x3_matvec(h_point, d_res)
        out = _scatter_nodes(force_a, _node_index(self.body_a, v), w_a, n_nodes)
        if self.mode_b == "body":
            out = out + _scatter_nodes(-force_a, _node_index(self.body_b, v), w_b, n_nodes)
        return out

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
        """Exact ``(J, 12, 12)`` or ``(J, 24, 24)`` coupled Hessian."""
        len_v = _lengths(lengths, q, validate=_validate)
        w_a, w_b = self._weights(len_v)
        h_point6, _, _ = self._point_hessian(
            q, len_v, x_vertices, project_psd=project_psd, _validate=False, w_ab=(w_a, w_b)
        )
        h = _point_block_coupled_hessian(unpack_sym3x3(h_point6), w_a, weights_b=w_b)
        if spd_eps is not None:
            h = spd_project_dense(h, spd_eps)
        elif project_psd:
            h = spd_project_dense(h, 0.0)
        return h

    def drift(self, q: torch.Tensor, lengths, *, x_vertices: torch.Tensor | None = None) -> torch.Tensor:
        x_a, x_b = self.anchor_positions(q, lengths, x_vertices=x_vertices)
        d0 = self.rest_length.to(dtype=q.dtype, device=q.device)
        return ((x_a - x_b).norm(dim=-1) - d0).abs()


def _normalize_frame_arg(frame, n: int, ref: torch.Tensor) -> torch.Tensor:
    if frame is None:
        return torch.eye(3, dtype=ref.dtype, device=ref.device).unsqueeze(0).expand(n, 3, 3).clone()
    t = _float_like(frame, ref)
    if t.ndim == 2 and t.shape == (3, 3):
        t = t.unsqueeze(0).expand(n, 3, 3).clone()
    elif t.ndim == 3 and t.shape[1:] == (3, 3):
        if t.shape[0] == 1 and n > 1:
            t = t.expand(n, 3, 3).clone()
        elif t.shape[0] != n:
            raise ValueError(f"frame must have {n} entries, got {t.shape[0]}")
    else:
        raise ValueError(f"frame must have shape (3, 3) or (J, 3, 3), got {tuple(t.shape)}")
    return t


class FixedJoint(_JointBase):
    """6-DOF bilateral rigid attachment: anchor lock + 3-axis frame lock ``1/2 k_rot ||A_A U_A - A_B U_B||_F^2``.

    Strictly quadratic in the ABD nodes and strictly O(3)-invariant in body-body mode.
    """

    def __init__(
        self,
        body_a,
        local_a,
        stiffness,
        *,
        stiffness_rot=None,
        body_b=None,
        local_b=None,
        world_b=None,
        frame_a=None,
        frame_b=None,
        world_frame_b=None,
        dtype: torch.dtype = torch.float64,
        device=None,
    ):
        self.ball = BallJoint(
            body_a,
            local_a,
            stiffness,
            body_b=body_b,
            local_b=local_b,
            world_b=world_b,
            dtype=dtype,
            device=device,
        )
        ref = torch.zeros((), dtype=dtype, device=device)
        self.body_a = self.ball.body_a
        self.body_b = self.ball.body_b
        self.mode_b = self.ball.mode_b
        self.stiffness = self.ball.stiffness
        self.local_a = self.ball.local_a
        self.local_b = self.ball.local_b
        self.world_b = self.ball.world_b
        self.vertex_b = self.ball.vertex_b
        n = self.body_a.numel()
        self.stiffness_rot = _fparam(stiffness if stiffness_rot is None else stiffness_rot, n, ref)
        self.frame_a = _normalize_frame_arg(frame_a, n, ref)
        if self.mode_b == "body":
            self.frame_b = _normalize_frame_arg(frame_b, n, ref)
            self.world_frame_b = None
        elif self.mode_b == "world":
            self.frame_b = None
            self.world_frame_b = _normalize_frame_arg(world_frame_b, n, ref)
        else:
            raise ValueError("fixed joints support body-body and body-world coupling only")

    def __len__(self) -> int:
        return len(self.ball)

    def _frame_axis_weights(self, lengths: torch.Tensor, col: int):
        w_a = _direction_weights(self.frame_a[:, :, col].to(lengths.dtype), lengths[self.body_a])
        w_b = None
        if self.mode_b == "body":
            assert self.body_b is not None and self.frame_b is not None
            w_b = _direction_weights(self.frame_b[:, :, col].to(lengths.dtype), lengths[self.body_b])
        return w_a, w_b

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
        len_v = _lengths(lengths, q, validate=_validate)
        ball = self.ball.energy_grad_hess(
            q, len_v, num_bodies, need_hess=need_hess, _validate=False,
            grad_out=grad_out, hess_out=hess_out, per_row_energy=per_row_energy,
        )
        energy = ball.energy
        grad = ball.grad
        hess6 = ball.hess6
        k_rot = _float_like(self.stiffness_rot, q)
        for col in range(3):
            w_a, w_b = self._frame_axis_weights(len_v, col)
            if self.mode_b == "body":
                res = _pair_quadratic(
                    q, num_bodies, k_rot, self.body_a, w_a, body_b=self.body_b, weights_b=w_b,
                    need_hess=need_hess, grad_out=grad, hess_out=hess6, per_row_energy=per_row_energy,
                )
            else:
                assert self.world_frame_b is not None
                res = _pair_quadratic(
                    q, num_bodies, k_rot, self.body_a, w_a, target_b=self.world_frame_b[:, :, col],
                    need_hess=need_hess, grad_out=grad, hess_out=hess6, per_row_energy=per_row_energy,
                )
            energy = energy + res.energy
            grad = res.grad
            hess6 = res.hess6
        if hess6 is not None and spd_eps is not None:
            hess6 = spd_project_sym3x3(hess6, spd_eps)
        return ABDTerms(energy, grad, hess6 if need_hess else None, None)

    def hvp(self, v: torch.Tensor, lengths, num_bodies: int, *, q: torch.Tensor | None = None) -> torch.Tensor:
        len_v = _lengths(lengths, v)
        out = self.ball.hvp(v, len_v, num_bodies)
        k_rot = self.stiffness_rot.to(dtype=v.dtype, device=v.device)
        for col in range(3):
            w_a, w_b = self._frame_axis_weights(len_v, col)
            out = out + _pair_quadratic_hvp(
                v, num_bodies, k_rot, self.body_a, w_a, body_b=self.body_b, weights_b=w_b
            )
        return out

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
        h = self.ball.coupled_hessian(q, len_v, _validate=False)
        k_rot = _float_like(self.stiffness_rot, q)
        for col in range(3):
            w_a, w_b = self._frame_axis_weights(len_v, col)
            h = h + _pair_quadratic_coupled_hessian(k_rot, w_a, weights_b=w_b)
        if spd_eps is not None:
            h = spd_project_dense(h, spd_eps)
        elif project_psd:
            h = spd_project_dense(h, 0.0)
        return h

    def drift(self, q: torch.Tensor, lengths, *, x_vertices: torch.Tensor | None = None) -> torch.Tensor:
        return self.ball.drift(q, lengths)

    def orientation_error(self, q: torch.Tensor, lengths) -> torch.Tensor:
        """Frobenius norm ``||A_A U_A - A_B U_B||_F`` per joint."""
        if self.body_a.numel() == 0:
            return q.new_zeros((0,))
        nodes = body_nodes(q)
        len_v = _lengths(lengths, q)
        sq = q.new_zeros((self.body_a.numel(),))
        for col in range(3):
            w_a, w_b = self._frame_axis_weights(len_v, col)
            y_a = (w_a.unsqueeze(-1) * nodes[self.body_a]).sum(dim=1)
            if self.mode_b == "body":
                assert self.body_b is not None and w_b is not None
                y_b = (w_b.unsqueeze(-1) * nodes[self.body_b]).sum(dim=1)
            else:
                assert self.world_frame_b is not None
                y_b = self.world_frame_b[:, :, col].to(dtype=q.dtype, device=q.device)
            sq = sq + (y_a - y_b).square().sum(dim=-1)
        return sq.sqrt()


class PrismaticJoint(_JointBase):
    """1-DOF slider joint: 2 transverse anchor constraints + 3-axis relative orientation lock.

    In body B's (or world) orthonormal frame ``[e, t1, t2]`` where ``e`` is the slider axis:
      * free stroke coordinate: ``s(q) = (x_A - x_B) . (A_B e)`` (O(3)-invariant in body-body mode);
      * transverse constraints: ``E_trans = 1/2 k_trans (c_1(q)^2 + c_2(q)^2)`` where
        ``c_m(q) = (x_A - x_B) . (A_B t_m)``;
      * orientation lock: ``E_rot = 1/2 k_rot ||A_A U_A - A_B U_B||_F^2``.
    """

    def __init__(
        self,
        body_a,
        local_a,
        axis_a,
        stiffness,
        *,
        stiffness_rot,
        body_b=None,
        local_b=None,
        axis_b=None,
        world_b=None,
        world_axis_b=None,
        ref_a=None,
        ref_b=None,
        world_ref_b=None,
        dtype: torch.dtype = torch.float64,
        device=None,
    ):
        ref = torch.zeros((), dtype=dtype, device=device)
        self.body_a = _long_ids(body_a, ref)
        n = self.body_a.numel()
        self.local_a = _float_like(local_a, ref).reshape(-1, 3)
        if self.local_a.shape[0] != n:
            raise ValueError("local_a must have one row per joint")
        self.axis_a = _float_like(axis_a, ref).reshape(-1, 3)
        if self.axis_a.shape[0] != n:
            raise ValueError("axis_a must have one row per joint")
        self.stiffness = _fparam(stiffness, n, ref)
        self.stiffness_rot = _fparam(stiffness_rot, n, ref)
        ref_a_t = None if ref_a is None else _float_like(ref_a, ref).reshape(-1, 3)
        self.frame_a = _orthonormal_frame(self.axis_a, ref_a_t)

        given = [body_b is not None, world_b is not None]
        if sum(given) != 1:
            raise ValueError("exactly one of body_b or world_b must be given")
        if body_b is not None:
            if local_b is None or axis_b is None:
                raise ValueError("local_b and axis_b are required with body_b")
            self.mode_b = "body"
            self.body_b = _long_ids(body_b, ref)
            self.local_b = _float_like(local_b, ref).reshape(-1, 3)
            self.axis_b = _float_like(axis_b, ref).reshape(-1, 3)
            if self.local_b.shape[0] != n or self.axis_b.shape[0] != n:
                raise ValueError("local_b and axis_b must have one row per joint")
            ref_b_t = None if ref_b is None else _float_like(ref_b, ref).reshape(-1, 3)
            self.frame_b = _orthonormal_frame(self.axis_b, ref_b_t)
            self.world_b = None
            self.world_axis_b = None
            self.world_frame_b = None
        else:
            if world_axis_b is None:
                raise ValueError("world_axis_b is required with world_b")
            self.mode_b = "world"
            self.body_b = None
            self.local_b = None
            self.axis_b = None
            self.frame_b = None
            self.world_b = _float_like(world_b, ref).reshape(-1, 3)
            self.world_axis_b = _float_like(world_axis_b, ref).reshape(-1, 3)
            if self.world_b.shape[0] != n or self.world_axis_b.shape[0] != n:
                raise ValueError("world_b and world_axis_b must have one row per joint")
            wref_b_t = None if world_ref_b is None else _float_like(world_ref_b, ref).reshape(-1, 3)
            self.world_frame_b = _orthonormal_frame(self.world_axis_b, wref_b_t)
        self.vertex_b = None
        self._cached_q: torch.Tensor | None = None
        self._validate(ref)

    def _anchor_weights(self, lengths: torch.Tensor):
        w_a = node_weights(self.local_a.to(lengths.dtype), lengths[self.body_a])
        w_b = None
        if self.mode_b == "body":
            assert self.body_b is not None and self.local_b is not None
            w_b = node_weights(self.local_b.to(lengths.dtype), lengths[self.body_b])
        return w_a, w_b

    def _frame_axis_weights(self, lengths: torch.Tensor, col: int):
        w_a = _direction_weights(self.frame_a[:, :, col].to(lengths.dtype), lengths[self.body_a])
        w_b = None
        if self.mode_b == "body":
            assert self.body_b is not None and self.frame_b is not None
            w_b = _direction_weights(self.frame_b[:, :, col].to(lengths.dtype), lengths[self.body_b])
        return w_a, w_b

    def stroke(self, q: torch.Tensor, lengths) -> torch.Tensor:
        """O(3)-invariant signed slider stroke ``s = (x_A - x_B) . (A_B e)`` (metres)."""
        if self.body_a.numel() == 0:
            return q.new_zeros((0,))
        len_v = _lengths(lengths, q)
        w_a, w_b = self._anchor_weights(len_v)
        if self.mode_b == "body":
            assert self.body_b is not None and self.frame_b is not None
            u_e = _direction_weights(self.frame_b[:, :, 0].to(len_v.dtype), len_v[self.body_b])
            s, _, _ = _bilinear_scalar_eval(
                q, self.body_a, w_a, body_b=self.body_b, w_b=w_b, u_b=u_e
            )
        else:
            assert self.world_frame_b is not None
            s, _, _ = _bilinear_scalar_eval(
                q, self.body_a, w_a, world_b=self.world_b, world_dir_b=self.world_frame_b[:, :, 0]
            )
        return s

    joint_stroke = stroke

    def transverse_error(self, q: torch.Tensor, lengths) -> torch.Tensor:
        """Transverse rail drift ``sqrt(c_1^2 + c_2^2)`` (metres)."""
        if self.body_a.numel() == 0:
            return q.new_zeros((0,))
        len_v = _lengths(lengths, q)
        w_a, w_b = self._anchor_weights(len_v)
        sq = q.new_zeros((self.body_a.numel(),))
        for col in (1, 2):
            if self.mode_b == "body":
                assert self.body_b is not None and self.frame_b is not None
                u_m = _direction_weights(self.frame_b[:, :, col].to(len_v.dtype), len_v[self.body_b])
                c_m, _, _ = _bilinear_scalar_eval(
                    q, self.body_a, w_a, body_b=self.body_b, w_b=w_b, u_b=u_m
                )
            else:
                assert self.world_frame_b is not None
                c_m, _, _ = _bilinear_scalar_eval(
                    q, self.body_a, w_a, world_b=self.world_b, world_dir_b=self.world_frame_b[:, :, col]
                )
            sq = sq + c_m.square()
        return sq.sqrt()

    def drift(self, q: torch.Tensor, lengths, *, x_vertices: torch.Tensor | None = None) -> torch.Tensor:
        return self.transverse_error(q, lengths)

    def orientation_error(self, q: torch.Tensor, lengths) -> torch.Tensor:
        """Frobenius norm ``||A_A U_A - A_B U_B||_F`` per joint."""
        if self.body_a.numel() == 0:
            return q.new_zeros((0,))
        nodes = body_nodes(q)
        len_v = _lengths(lengths, q)
        sq = q.new_zeros((self.body_a.numel(),))
        for col in range(3):
            w_a, w_b = self._frame_axis_weights(len_v, col)
            y_a = (w_a.unsqueeze(-1) * nodes[self.body_a]).sum(dim=1)
            if self.mode_b == "body":
                assert self.body_b is not None and w_b is not None
                y_b = (w_b.unsqueeze(-1) * nodes[self.body_b]).sum(dim=1)
            else:
                assert self.world_frame_b is not None
                y_b = self.world_frame_b[:, :, col].to(dtype=q.dtype, device=q.device)
            sq = sq + (y_a - y_b).square().sum(dim=-1)
        return sq.sqrt()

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
        k_trans = _float_like(self.stiffness, q)
        k_rot = _float_like(self.stiffness_rot, q)
        energy = q.new_zeros((self.body_a.numel(),)) if per_row_energy else q.new_zeros(())
        grad = grad_out
        hess6 = hess_out

        # 1. Orientation lock (3 frame axes)
        for col in range(3):
            w_a, w_b = self._frame_axis_weights(len_v, col)
            if self.mode_b == "body":
                res = _pair_quadratic(
                    q, num_bodies, k_rot, self.body_a, w_a, body_b=self.body_b, weights_b=w_b,
                    need_hess=need_hess, grad_out=grad, hess_out=hess6, per_row_energy=per_row_energy,
                )
            else:
                assert self.world_frame_b is not None
                res = _pair_quadratic(
                    q, num_bodies, k_rot, self.body_a, w_a, target_b=self.world_frame_b[:, :, col],
                    need_hess=need_hess, grad_out=grad, hess_out=hess6, per_row_energy=per_row_energy,
                )
            energy = energy + res.energy
            grad = res.grad
            hess6 = res.hess6

        # 2. Transverse anchor constraints (2 perpendicular axes t1, t2)
        wa_anc, wb_anc = self._anchor_weights(len_v)
        for col in (1, 2):
            if self.mode_b == "body":
                assert self.body_b is not None and self.frame_b is not None
                u_m = _direction_weights(self.frame_b[:, :, col].to(len_v.dtype), len_v[self.body_b])
                c_m, r, d = _bilinear_scalar_eval(
                    q, self.body_a, wa_anc, body_b=self.body_b, w_b=wb_anc, u_b=u_m
                )
                d1 = k_trans * c_m
                d2 = k_trans
                grad, hess6 = _bilinear_scalar_grad_hess(
                    r, d, d1, d2, num_bodies, self.body_a, wa_anc,
                    body_b=self.body_b, w_b=wb_anc, u_b=u_m,
                    need_hess=need_hess, grad_out=grad, hess_out=hess6,
                )
            else:
                assert self.world_frame_b is not None
                c_m, r, d = _bilinear_scalar_eval(
                    q, self.body_a, wa_anc, world_b=self.world_b, world_dir_b=self.world_frame_b[:, :, col]
                )
                d1 = k_trans * c_m
                d2 = k_trans
                grad, hess6 = _bilinear_scalar_grad_hess(
                    r, d, d1, d2, num_bodies, self.body_a, wa_anc,
                    need_hess=need_hess, grad_out=grad, hess_out=hess6,
                )
            e_m = 0.5 * k_trans * c_m.square()
            energy = energy + (e_m if per_row_energy else e_m.sum())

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
        len_v = _lengths(lengths, v)
        k_trans = _float_like(self.stiffness, v)
        k_rot = _float_like(self.stiffness_rot, v)
        out = v.new_zeros((n_nodes, 3))

        for col in range(3):
            w_a, w_b = self._frame_axis_weights(len_v, col)
            out = out + _pair_quadratic_hvp(
                v, num_bodies, k_rot, self.body_a, w_a, body_b=self.body_b, weights_b=w_b
            )

        wa_anc, wb_anc = self._anchor_weights(len_v)
        if self.mode_b == "body":
            q_ref = _resolve_q(self, q, v)
            assert self.body_b is not None and self.frame_b is not None
            for col in (1, 2):
                u_m = _direction_weights(self.frame_b[:, :, col].to(len_v.dtype), len_v[self.body_b])
                c_m, r, d = _bilinear_scalar_eval(
                    q_ref, self.body_a, wa_anc, body_b=self.body_b, w_b=wb_anc, u_b=u_m
                )
                out = out + _bilinear_scalar_hvp(
                    v, r, d, k_trans * c_m, k_trans, num_bodies, self.body_a, wa_anc,
                    body_b=self.body_b, w_b=wb_anc, u_b=u_m,
                )
        else:
            assert self.world_frame_b is not None
            dummy_r = v.new_zeros((self.body_a.numel(), 3))
            zeros = v.new_zeros((self.body_a.numel(),))
            for col in (1, 2):
                d = self.world_frame_b[:, :, col].to(dtype=v.dtype, device=v.device)
                out = out + _bilinear_scalar_hvp(
                    v, dummy_r, d, zeros, k_trans, num_bodies, self.body_a, wa_anc,
                )
        return out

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
        j = self.body_a.numel()
        if j == 0:
            return q.new_zeros((0, dim, dim))
        k_trans = _float_like(self.stiffness, q)
        k_rot = _float_like(self.stiffness_rot, q)

        h = q.new_zeros((j, dim, dim))
        for col in range(3):
            w_a, w_b = self._frame_axis_weights(len_v, col)
            h = h + _pair_quadratic_coupled_hessian(k_rot, w_a, weights_b=w_b)

        wa_anc, wb_anc = self._anchor_weights(len_v)
        for col in (1, 2):
            if self.mode_b == "body":
                assert self.body_b is not None and self.frame_b is not None
                u_m = _direction_weights(self.frame_b[:, :, col].to(len_v.dtype), len_v[self.body_b])
                c_m, r, d = _bilinear_scalar_eval(
                    q, self.body_a, wa_anc, body_b=self.body_b, w_b=wb_anc, u_b=u_m
                )
                h = h + _bilinear_scalar_coupled_hessian(
                    r, d, k_trans * c_m, k_trans, wa_anc, w_b=wb_anc, u_b=u_m
                )
            else:
                assert self.world_frame_b is not None
                c_m, r, d = _bilinear_scalar_eval(
                    q, self.body_a, wa_anc, world_b=self.world_b, world_dir_b=self.world_frame_b[:, :, col]
                )
                h = h + _bilinear_scalar_coupled_hessian(r, d, k_trans * c_m, k_trans, wa_anc)

        if spd_eps is not None:
            h = spd_project_dense(h, spd_eps)
        elif project_psd:
            h = spd_project_dense(h, 0.0)
        return h


