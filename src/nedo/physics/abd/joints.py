"""Bilateral joints (Ball, Revolute, Distance) for Affine Body Dynamics."""
from __future__ import annotations

from typing import NamedTuple

import torch

from .math import (
    ABDTerms,
    _convert,
    _diag6_mask,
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
)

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

    def hvp(self, v: torch.Tensor, lengths, num_bodies: int) -> torch.Tensor:
        len_v = _lengths(lengths, v)
        w_a, w_b = self._weights(len_v)
        k = self.stiffness.to(dtype=v.dtype, device=v.device)
        return _pair_quadratic_hvp(
            v, num_bodies, k, self.body_a, w_a, body_b=self.body_b, weights_b=w_b
        )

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
        if self.mode_b == "body":
            if axis_b is None:
                raise ValueError("axis_b is required with body_b")
            self.axis_b = _float_like(axis_b, ref).reshape(-1, 3)
            self.world_axis_b = None
        elif self.mode_b == "world":
            if world_axis_b is None:
                raise ValueError("world_axis_b is required with world_b")
            self.axis_b = None
            self.world_axis_b = _float_like(world_axis_b, ref).reshape(-1, 3)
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

    def hvp(self, v: torch.Tensor, lengths, num_bodies: int) -> torch.Tensor:
        len_v = _lengths(lengths, v)
        out = self.ball.hvp(v, len_v, num_bodies)
        w_a, w_b = self._axis_weights(len_v)
        k_axis = self.stiffness_axis.to(dtype=v.dtype, device=v.device)
        return out + _pair_quadratic_hvp(
            v, num_bodies, k_axis, self.body_a, w_a, body_b=self.body_b, weights_b=w_b
        )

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

    def drift(self, q: torch.Tensor, lengths, *, x_vertices: torch.Tensor | None = None) -> torch.Tensor:
        x_a, x_b = self.anchor_positions(q, lengths, x_vertices=x_vertices)
        d0 = self.rest_length.to(dtype=q.dtype, device=q.device)
        return ((x_a - x_b).norm(dim=-1) - d0).abs()


