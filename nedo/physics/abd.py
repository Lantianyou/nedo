"""Affine Body Dynamics (ABD, Lan et al., SIGGRAPH 2022) incremental potential with bilateral joints.

Every rigid body ``b`` is represented by **4 virtual 3D nodes** ``q[b,0..3]`` stacked into a
``(B*4, 3)`` tensor (node index ``4*b + k``):

* ``q[b,0]`` is the centre of mass / origin ``p_b``;
* the affine matrix ``A_b = [a_1, a_2, a_3]`` has columns ``a_k = (q[b,k] - q[b,0]) / L_b``;
* the rest state has ``A_b = I_3`` (i.e. ``q[b,k] = p_b + L_b e_k``).

Energies implemented here (all with exact analytical energy, gradient and *exact* 3x3
block-diagonal Hessian ``H_ii`` packed as ``(N, 6) = (xx, yy, zz, xy, xz, yz)``, matching
``nedo/energy/tet_hessian.py:solve_sym3x3``):

* ``E_ortho``    : ``1/2 kappa_b V_b ||A_b^T A_b - I||_F^2``      (rigidity / orthogonality)
* ``E_inertia``  : ``1/(2 dt^2) sum_ij M_ij (q_i - q~_i).(q_j - q~_j)`` with the consistent 4x4 mass matrix
* ``E_gravity``  : ``-sum_b m_b g . p_b``
* ``E_contact``  : cubic ground penalty on embedded surface samples, scattered to the 4 nodes
* joints         : ``BallJoint``, ``RevoluteJoint``, ``DistanceJoint`` (body-body, body-world, body-vertex)

Everything is vectorized PyTorch: no Python loops over bodies, joints-in-batch, or surface samples.
It runs on CPU and CUDA, in float32 or float64.  The exact block-diagonal Hessians of the
*non-convex* terms (orthogonality, distance joint) are indefinite in general, so every term
accepts ``spd_eps`` to return an SPD-projected (eigenvalue-clamped) block instead; that projected
block is what the block-Jacobi preconditioner of :func:`solve_abd_newton` consumes.
"""

from __future__ import annotations

from typing import NamedTuple, Sequence

import torch

__all__ = [
    "ABDSystem",
    "ABDTerms",
    "BallJoint",
    "DistanceJoint",
    "RevoluteJoint",
    "abd_graph_edges",
    "abd_mass_matrix",
    "abd_metrics",
    "affine_matrices",
    "body_nodes",
    "box_corner_samples",
    "embed_positions",
    "gravity_energy_grad",
    "ground_contact_energy_grad_hess",
    "ground_contact_hvp",
    "inertia_energy_grad_hess",
    "inertia_hvp",
    "node_weights",
    "ortho_energy_grad_hess",
    "ortho_hvp",
    "pack_sym3x3",
    "scatter_vertex_forces",
    "scatter_vertex_hessians",
    "solve_abd_newton",
    "solve_sym3x3_blocks",
    "spd_project_sym3x3",
    "sym3x3_matvec",
    "unpack_sym3x3",
]


# ----------------------------------------------------------------------------------------------
# Packed symmetric 3x3 helpers  (xx, yy, zz, xy, xz, yz)
# ----------------------------------------------------------------------------------------------


def pack_sym3x3(m: torch.Tensor) -> torch.Tensor:
    """Pack symmetric ``(..., 3, 3)`` matrices into ``(..., 6)`` as ``(xx, yy, zz, xy, xz, yz)``."""
    return torch.stack(
        (m[..., 0, 0], m[..., 1, 1], m[..., 2, 2], m[..., 0, 1], m[..., 0, 2], m[..., 1, 2]),
        dim=-1,
    )


def unpack_sym3x3(h6: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`pack_sym3x3`."""
    xx, yy, zz, xy, xz, yz = h6.unbind(-1)
    row0 = torch.stack((xx, xy, xz), dim=-1)
    row1 = torch.stack((xy, yy, yz), dim=-1)
    row2 = torch.stack((xz, yz, zz), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


def sym3x3_matvec(h6: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Batched ``H @ v`` for packed ``(..., 6)`` blocks and ``(..., 3)`` vectors."""
    xx, yy, zz, xy, xz, yz = h6.unbind(-1)
    vx, vy, vz = v.unbind(-1)
    return torch.stack(
        (xx * vx + xy * vy + xz * vz, xy * vx + yy * vy + yz * vz, xz * vx + yz * vy + zz * vz),
        dim=-1,
    )


def outer_sym6(n: torch.Tensor, s: torch.Tensor | float, diag_add: torch.Tensor | float) -> torch.Tensor:
    """Pack ``diag_add * I + s * (n n^T)`` into ``(..., 6)`` (``s``/``diag_add`` broadcast over points)."""
    xx, yy, zz = n[..., 0], n[..., 1], n[..., 2]
    if isinstance(s, torch.Tensor):
        s = s.reshape(-1)
    if isinstance(diag_add, torch.Tensor):
        diag_add = diag_add.reshape(-1)
    return torch.stack(
        (
            diag_add + s * xx * xx,
            diag_add + s * yy * yy,
            diag_add + s * zz * zz,
            s * xx * yy,
            s * xx * zz,
            s * yy * zz,
        ),
        dim=-1,
    )


def spd_project_sym3x3(h6: torch.Tensor, eps: float = 1e-9, *, relative: bool = False) -> torch.Tensor:
    """Project packed 3x3 blocks onto the SPD cone by clamping eigenvalues to ``>= eps``.

    With ``relative=True`` the floor is ``eps * max_i |lambda_i|`` (scale invariant).
    Scales by block infinity-norm before ``eigh`` and sanitizes non-finite blocks so
    extreme intermediate rollouts never trigger LAPACK convergence errors.
    """
    m = unpack_sym3x3(h6)
    finite = torch.isfinite(m).all(dim=(-2, -1), keepdim=True)
    eye = torch.eye(3, dtype=m.dtype, device=m.device).expand_as(m)
    m_safe = torch.where(finite, m, eye)
    scale = m_safe.abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1e-30)
    m_scaled = m_safe / scale
    evals_s, evecs = torch.linalg.eigh(m_scaled)
    evals = evals_s * scale.squeeze(-1)
    if relative:
        floor = eps * evals.abs().amax(dim=-1, keepdim=True).clamp_min(1e-300)
        evals = torch.maximum(evals, floor)
    else:
        evals = evals.clamp_min(eps)
    out = (evecs * evals.unsqueeze(-2)) @ evecs.transpose(-1, -2)
    out = 0.5 * (out + out.transpose(-1, -2))
    out = torch.where(finite, out, eye * max(eps, 1e-6))
    return pack_sym3x3(out)


def solve_sym3x3_blocks(
    h6: torch.Tensor, rhs: torch.Tensor, eps: float = 1e-12, reg_rel: float = 1e-6
) -> torch.Tensor:
    """Closed-form batched solve of SPD 3x3 blocks ``H @ x = rhs`` (same packing as tet_hessian).

    ``reg_rel`` adds a small relative diagonal shift (as in ``tet_hessian.solve_sym3x3``) to stay
    safe on near-singular blocks; pass ``reg_rel=0.0`` for an exact solve.
    """
    a, b, c = h6[..., 0], h6[..., 1], h6[..., 2]
    d, e, f = h6[..., 3], h6[..., 4], h6[..., 5]  # xy, xz, yz

    scale = (a + b + c).clamp_min(eps) / 3.0
    reg = scale * reg_rel + eps
    a, b, c = a + reg, b + reg, c + reg

    c00 = b * c - f * f
    c01 = e * f - d * c
    c02 = d * f - b * e
    c11 = a * c - e * e
    c12 = d * e - a * f
    c22 = a * b - d * d

    det = (a * c00 + d * c01 + e * c02).clamp_min(eps * eps * eps)
    inv_det = 1.0 / det

    rx, ry, rz = rhs[..., 0], rhs[..., 1], rhs[..., 2]
    return torch.stack(
        (
            (c00 * rx + c01 * ry + c02 * rz) * inv_det,
            (c01 * rx + c11 * ry + c12 * rz) * inv_det,
            (c02 * rx + c12 * ry + c22 * rz) * inv_det,
        ),
        dim=-1,
    )


# ----------------------------------------------------------------------------------------------
# Small utilities
# ----------------------------------------------------------------------------------------------


class ABDTerms(NamedTuple):
    """Energy, gradient, packed block-diagonal Hessian and (optional) deformable-vertex gradient."""

    energy: torch.Tensor
    grad: torch.Tensor
    hess6: torch.Tensor | None
    grad_vertices: torch.Tensor | None = None


_EYE_CACHE: dict[tuple, torch.Tensor] = {}


def _eye3(ref: torch.Tensor) -> torch.Tensor:
    key = (ref.dtype, ref.device)
    eye = _EYE_CACHE.get(key)
    if eye is None:
        eye = torch.eye(3, dtype=ref.dtype, device=ref.device)
        _EYE_CACHE[key] = eye
    return eye


def _fparam(x, n: int, ref: torch.Tensor) -> torch.Tensor:
    """Broadcast a scalar / 1-element / per-body parameter to a ``(n,)`` tensor like ``ref``."""
    if isinstance(x, torch.Tensor):
        t = x.to(dtype=ref.dtype, device=ref.device).reshape(-1)
    else:
        t = torch.as_tensor(x, dtype=ref.dtype, device=ref.device).reshape(-1)
    if t.numel() == 1:
        t = t.expand(n)
    if t.numel() != n:
        raise ValueError(f"expected {n} entries, got {t.numel()}")
    return t


def _lengths(lengths, ref: torch.Tensor, num_bodies: int | None = None) -> torch.Tensor:
    """Normalize ``lengths`` to a ``(B,)`` tensor like ``ref``.

    ``num_bodies`` must be given when ``ref`` is not a ``(B*4, 3)`` node tensor.
    """
    out = _float_like(lengths, ref).reshape(-1)
    n = ref.shape[0] // 4 if num_bodies is None else int(num_bodies)
    if out.numel() != n:
        raise ValueError(f"lengths must have one entry per body ({n}), got {out.numel()}")
    if bool((out <= 0).any()):
        raise ValueError("lengths must be strictly positive")
    return out


def _long_ids(ids, ref: torch.Tensor) -> torch.Tensor:
    if isinstance(ids, torch.Tensor):
        return ids.to(device=ref.device, dtype=torch.long).reshape(-1)
    return torch.as_tensor(ids, dtype=torch.long, device=ref.device).reshape(-1)


def _float_like(x, ref: torch.Tensor) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(dtype=ref.dtype, device=ref.device)
    return torch.as_tensor(x, dtype=ref.dtype, device=ref.device)


def _convert(obj, dtype: torch.dtype, device=None):
    """Return a copy of ``obj`` with every floating tensor cast to ``dtype`` (device optional)."""
    new = object.__new__(type(obj))
    for key, value in obj.__dict__.items():
        if isinstance(value, torch.Tensor):
            if value.is_floating_point():
                new.__dict__[key] = value.to(dtype=dtype, device=device)
            else:
                new.__dict__[key] = value if device is None else value.to(device=device)
        elif isinstance(value, (list, tuple)) and value and all(isinstance(v, _JointBase) for v in value):
            new.__dict__[key] = type(value)(_convert(v, dtype, device) for v in value)
        elif isinstance(value, _JointBase):
            new.__dict__[key] = _convert(value, dtype, device)
        else:
            new.__dict__[key] = value
    return new


def _node_index(body_ids: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """``(J, 4)`` node indices ``4*b + k`` for a batch of bodies."""
    four = torch.arange(4, device=ref.device)
    return body_ids.reshape(-1, 1) * 4 + four.reshape(1, 4)


def _scatter_nodes(forces: torch.Tensor, node_idx: torch.Tensor, weights: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Adjoint scatter of ``(J, 3)`` forces to ``(num_nodes, 3)`` with per-node weights ``(J, 4)``."""
    out = forces.new_zeros((num_nodes, 3))
    if forces.shape[0] == 0:
        return out
    contrib = (weights.unsqueeze(-1) * forces.unsqueeze(1)).reshape(-1, 3)
    out.index_add_(0, node_idx.reshape(-1), contrib)
    return out


def _scatter_node_blocks(
    h6: torch.Tensor, node_idx: torch.Tensor, weights: torch.Tensor, num_nodes: int
) -> torch.Tensor:
    """Scatter per-point packed 3x3 blocks to node blocks: ``H_ii += w_i^2 * H_point``."""
    out = h6.new_zeros((num_nodes, 6))
    if h6.shape[0] == 0:
        return out
    contrib = (weights.square().unsqueeze(-1) * h6.unsqueeze(1)).reshape(-1, 6)
    out.index_add_(0, node_idx.reshape(-1), contrib)
    return out


# ----------------------------------------------------------------------------------------------
# ABD kinematics: nodes <-> affine matrix, embedding and its exact adjoint
# ----------------------------------------------------------------------------------------------


def body_nodes(q: torch.Tensor) -> torch.Tensor:
    """View ``(B*4, 3)`` node positions as ``(B, 4, 3)``."""
    if q.ndim != 2 or q.shape[1] != 3:
        raise ValueError(f"q must have shape (B*4, 3), got {tuple(q.shape)}")
    if q.shape[0] % 4 != 0:
        raise ValueError(f"q must hold 4 nodes per body, got {q.shape[0]} rows")
    return q.reshape(-1, 4, 3)


def affine_matrices(q: torch.Tensor, lengths) -> torch.Tensor:
    """Affine matrices ``A`` with columns ``a_k = (q[b,k] - q[b,0]) / L_b``; returns ``(B, 3, 3)``."""
    nodes = body_nodes(q)
    inv_l = _lengths(lengths, q).reshape(-1, 1, 1)
    a_rows = (nodes[:, 1:] - nodes[:, :1]) / inv_l  # (B, 3, 3), row k-1 = a_k
    return a_rows.transpose(1, 2).contiguous()  # (B, 3, 3), column k-1 = a_k


def node_weights(local_coords: torch.Tensor, lengths_per_sample: torch.Tensor) -> torch.Tensor:
    """Node weights ``(M, 4)`` of the affine map ``x = sum_i w_i q_i``.

    ``w_0 = 1 - sum_k bar_x_k / L`` and ``w_k = bar_x_k / L`` for ``k = 1, 2, 3``.
    """
    w = local_coords / lengths_per_sample.reshape(-1, 1)
    w0 = 1.0 - w.sum(dim=-1, keepdim=True)
    return torch.cat((w0, w), dim=-1)


def embed_positions(
    q: torch.Tensor, body_ids, local_coords: torch.Tensor, lengths
) -> torch.Tensor:
    """Map local rest coordinates to world: ``x = q[b,0] + sum_k (bar_x_k / L_b) (q[b,k] - q[b,0])``."""
    nodes = body_nodes(q)
    ids = _long_ids(body_ids, q)
    if ids.numel() == 0:
        return q.new_zeros((0, 3))
    lv = _float_like(local_coords, q).reshape(-1, 3)
    w = node_weights(lv, _lengths(lengths, q)[ids])
    return (w.unsqueeze(-1) * nodes[ids]).sum(dim=1)


def scatter_vertex_forces(
    f_surf: torch.Tensor, body_ids, local_coords: torch.Tensor, lengths, num_bodies: int
) -> torch.Tensor:
    """Exact linear adjoint of :func:`embed_positions`: surface forces -> forces on the 4 nodes."""
    ids = _long_ids(body_ids, f_surf)
    out = f_surf.new_zeros((int(num_bodies) * 4, 3))
    if ids.numel() == 0:
        return out
    lv = _float_like(local_coords, f_surf).reshape(-1, 3)
    w = node_weights(lv, _lengths(lengths, f_surf, num_bodies)[ids])
    return _scatter_nodes(f_surf.reshape(-1, 3), _node_index(ids, f_surf), w, int(num_bodies) * 4)


def scatter_vertex_hessians(
    h6_surf: torch.Tensor, body_ids, local_coords: torch.Tensor, lengths, num_bodies: int
) -> torch.Tensor:
    """Scatter per-sample packed 3x3 Hessians to node blocks (``H_ii += w_i^2 H_sample``)."""
    ids = _long_ids(body_ids, h6_surf)
    out = h6_surf.new_zeros((int(num_bodies) * 4, 6))
    if ids.numel() == 0:
        return out
    lv = _float_like(local_coords, h6_surf).reshape(-1, 3)
    w = node_weights(lv, _lengths(lengths, h6_surf, num_bodies)[ids])
    return _scatter_node_blocks(h6_surf.reshape(-1, 6), _node_index(ids, h6_surf), w, int(num_bodies) * 4)


def box_corner_samples(extents: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Corner samples of boxes centred at the COM: returns ``(body_ids, local_coords)``."""
    ext = extents.reshape(-1, 3)
    signs = torch.tensor(
        [[-1.0, -1.0, -1.0], [-1.0, -1.0, 1.0], [-1.0, 1.0, -1.0], [-1.0, 1.0, 1.0],
         [1.0, -1.0, -1.0], [1.0, -1.0, 1.0], [1.0, 1.0, -1.0], [1.0, 1.0, 1.0]],
        dtype=ext.dtype,
        device=ext.device,
    )
    local = (0.5 * ext.unsqueeze(1) * signs.unsqueeze(0)).reshape(-1, 3)
    body_ids = torch.arange(ext.shape[0], device=ext.device).repeat_interleave(8)
    return body_ids, local


# ----------------------------------------------------------------------------------------------
# Consistent 4x4 ABD mass matrix, inertia and gravity
# ----------------------------------------------------------------------------------------------


def abd_mass_matrix(
    masses,
    extents,
    lengths,
    *,
    lumped: bool = False,
    dtype: torch.dtype = torch.float64,
    device=None,
) -> torch.Tensor:
    """Consistent ``(B, 4, 4)`` ABD mass matrix for boxes centred at the COM.

    With ``N_0 = 1 - sum_k bar_x_k / L`` and ``N_k = bar_x_k / L`` the entries are
    ``M_ij = int rho N_i N_j dV``:

    * ``M_00 = m (1 + sum_k w_k^2 / (12 L^2))``
    * ``M_0k = M_k0 = -m w_k^2 / (12 L^2)``
    * ``M_kl = delta_kl m w_k^2 / (12 L^2)``

    Row sums equal ``m`` (rigid translations carry the whole mass).  ``lumped=True`` returns the
    diagonal of that matrix, which keeps the inertial term strictly convex.
    """
    ref = torch.zeros((), dtype=dtype, device=device)
    ext = _float_like(extents, ref).reshape(-1, 3)
    b = ext.shape[0]
    m = _fparam(masses, b, ref)
    len_v = _fparam(lengths, b, ref)
    d = ext.square() / (12.0 * len_v.square().unsqueeze(-1))  # (B, 3)
    md = m.unsqueeze(-1) * d  # (B, 3)
    mass = torch.zeros((b, 4, 4), dtype=ext.dtype, device=ext.device)
    mass[:, 0, 0] = m * (1.0 + d.sum(dim=-1))
    mass[:, 0, 1:] = -md
    mass[:, 1:, 0] = -md
    mass[:, 1:, 1:] = torch.diag_embed(md)
    if lumped:
        mass = torch.diag_embed(torch.diagonal(mass, dim1=-2, dim2=-1))
    return mass


def inertia_energy_grad_hess(
    q: torch.Tensor,
    inertial: torch.Tensor,
    mass_matrix: torch.Tensor,
    dt: float,
    *,
    need_hess: bool = True,
    spd_eps: float | None = None,
) -> ABDTerms:
    """``E = 1/(2 dt^2) sum_ij M_ij (q_i - q~_i).(q_j - q~_j)`` with exact gradient and blocks."""
    nodes = body_nodes(q)
    b = nodes.shape[0]
    m = _float_like(mass_matrix, q).reshape(b, 4, 4)
    d = nodes - body_nodes(inertial)
    inv_dt2 = 1.0 / (dt * dt)
    md = torch.einsum("bij,bjc->bic", m, d)
    energy = 0.5 * inv_dt2 * (d * md).sum()
    grad = (inv_dt2 * md).reshape(b * 4, 3)
    hess6 = None
    if need_hess:
        diag = inv_dt2 * torch.diagonal(m, dim1=-2, dim2=-1).reshape(b * 4)
        hess6 = q.new_zeros((b * 4, 6))
        hess6[:, 0] = diag
        hess6[:, 1] = diag
        hess6[:, 2] = diag
        if spd_eps is not None:
            hess6 = spd_project_sym3x3(hess6, spd_eps)
    return ABDTerms(energy, grad, hess6)


def inertia_hvp(v: torch.Tensor, mass_matrix: torch.Tensor, dt: float) -> torch.Tensor:
    """Hessian-vector product of the inertial potential (constant SPD operator)."""
    nodes = body_nodes(v)
    b = nodes.shape[0]
    m = _float_like(mass_matrix, v).reshape(b, 4, 4)
    inv_dt2 = 1.0 / (dt * dt)
    return (inv_dt2 * torch.einsum("bij,bjc->bic", m, nodes)).reshape(b * 4, 3)


def gravity_energy_grad(q: torch.Tensor, masses, gravity) -> ABDTerms:
    """``E = -sum_b m_b g . p_b`` (``p_b = q[b,0]``); the COM node carries the whole body weight."""
    nodes = body_nodes(q)
    b = nodes.shape[0]
    m = _fparam(masses, b, q)
    g = _float_like(gravity, q).reshape(-1)
    if g.numel() == 1:
        g = torch.stack((q.new_zeros(()), -g.reshape(()), q.new_zeros(())))
    if g.numel() != 3:
        raise ValueError("gravity must be a scalar magnitude or a 3-vector")
    energy = -(m * (nodes[:, 0] * g).sum(dim=-1)).sum()
    grad = q.new_zeros((b * 4, 3))
    grad[0::4] = -m.unsqueeze(-1) * g.unsqueeze(0)
    return ABDTerms(energy, grad, None)


# ----------------------------------------------------------------------------------------------
# Orthogonality (rigidity) potential
# ----------------------------------------------------------------------------------------------


def ortho_energy_grad_hess(
    q: torch.Tensor,
    lengths,
    kappa,
    volumes,
    *,
    need_hess: bool = True,
    spd_eps: float | None = None,
) -> ABDTerms:
    """``E_ortho = 1/2 kappa_b V_b ||A_b^T A_b - I||_F^2`` with exact gradient and 3x3 node blocks.

    With ``c = kappa V``, ``S = A^T A - I`` and ``P = dE/dA = 2 c A S``:

    * ``dE/dq_k = P[:, k-1] / L`` for ``k = 1..3`` and ``dE/dq_0 = -sum_k dE/dq_k``;
    * ``H_kk = (2c/L^2) [ S[k-1,k-1] I + a_k a_k^T + A A^T ]``;
    * ``H_00 = (2c/L^2) [ (sum_ij S_ij) I + (A 1)(A 1)^T + 3 A A^T ]``.

    ``H_kk`` is exact but can be indefinite far from rest, hence the ``spd_eps`` projection.
    """
    nodes = body_nodes(q)
    b = nodes.shape[0]
    len_v = _lengths(lengths, q)
    a_mat = affine_matrices(q, len_v)
    eye = _eye3(q)
    s_mat = a_mat.transpose(1, 2) @ a_mat - eye
    c = _fparam(kappa, b, q) * _fparam(volumes, b, q)

    energy = 0.5 * (c * s_mat.square().sum(dim=(-2, -1))).sum()

    p_mat = (2.0 * c).reshape(-1, 1, 1) * (a_mat @ s_mat)  # dE/dA
    g_k = p_mat.transpose(1, 2) / len_v.reshape(-1, 1, 1)  # (B, 3, 3), row k-1 = dE/dq_k
    g_0 = -g_k.sum(dim=1, keepdim=True)
    grad = torch.cat((g_0, g_k), dim=1).reshape(b * 4, 3)

    hess6 = None
    if need_hess:
        a_at = a_mat @ a_mat.transpose(1, 2)  # (B, 3, 3)
        a_rows = a_mat.transpose(1, 2)  # (B, 3, 3), row k-1 = a_k
        outer = a_rows.unsqueeze(-1) * a_rows.unsqueeze(-2)  # (B, 3, 3, 3)
        diag_s = torch.diagonal(s_mat, dim1=-2, dim2=-1)  # (B, 3)
        scale = (2.0 * c / len_v.square()).reshape(-1, 1, 1, 1)
        blocks_k = scale * (diag_s.reshape(-1, 3, 1, 1) * eye + outer + a_at.unsqueeze(1))
        a_ones = a_mat.sum(dim=-1)  # (B, 3) = A @ (1,1,1)
        block_0 = (2.0 * c / len_v.square()).reshape(-1, 1, 1) * (
            s_mat.sum(dim=(-2, -1)).reshape(-1, 1, 1) * eye
            + a_ones.unsqueeze(-1) * a_ones.unsqueeze(-2)
            + 3.0 * a_at
        )
        blocks = torch.cat((block_0.unsqueeze(1), blocks_k), dim=1).reshape(b * 4, 3, 3)
        hess6 = pack_sym3x3(blocks)
        if spd_eps is not None:
            hess6 = spd_project_sym3x3(hess6, spd_eps)
    return ABDTerms(energy, grad, hess6)


def ortho_hvp(q: torch.Tensor, v: torch.Tensor, lengths, kappa, volumes) -> torch.Tensor:
    """Exact Hessian-vector product of ``E_ortho`` (includes all off-diagonal node blocks)."""
    nodes = body_nodes(q)
    b = nodes.shape[0]
    len_v = _lengths(lengths, q)
    a_mat = affine_matrices(q, len_v)
    da = affine_matrices(v, len_v)
    s_mat = a_mat.transpose(1, 2) @ a_mat - _eye3(q)
    ds = da.transpose(1, 2) @ a_mat + a_mat.transpose(1, 2) @ da
    c = _fparam(kappa, b, q) * _fparam(volumes, b, q)
    dp = (2.0 * c).reshape(-1, 1, 1) * (da @ s_mat + a_mat @ ds)
    g_k = dp.transpose(1, 2) / len_v.reshape(-1, 1, 1)
    g_0 = -g_k.sum(dim=1, keepdim=True)
    return torch.cat((g_0, g_k), dim=1).reshape(b * 4, 3)


# ----------------------------------------------------------------------------------------------
# Ground plane contact (cubic penalty on embedded surface samples)
# ----------------------------------------------------------------------------------------------


def ground_contact_energy_grad_hess(
    q: torch.Tensor,
    body_ids,
    local_coords: torch.Tensor,
    lengths,
    num_bodies: int,
    *,
    ground_y: float = 0.0,
    ground_k: float = 1e5,
    ground_radius: float = 0.0,
    need_hess: bool = True,
    spd_eps: float | None = None,
) -> ABDTerms:
    """Cubic ground penalty ``E = sum_m k pen_m^3 / 3`` with ``pen_m = max(radius - (y_m - y0), 0)``.

    Forces ``(0, -k pen^2, 0)`` and the exact 3x3 diagonal Hessian ``diag(0, 2 k pen, 0)`` are
    scattered back to the 4 ABD nodes through the embedding adjoint.
    """
    n_nodes = int(num_bodies) * 4
    ids = _long_ids(body_ids, q)
    if ids.numel() == 0 or ground_k <= 0.0:
        return ABDTerms(
            q.new_zeros(()), q.new_zeros((n_nodes, 3)), q.new_zeros((n_nodes, 6)) if need_hess else None
        )
    x = embed_positions(q, ids, local_coords, lengths)
    pen = (ground_radius - (x[:, 1] - ground_y)).clamp_min(0.0)
    energy = (ground_k * pen.pow(3) / 3.0).sum()

    force = torch.zeros_like(x)
    force[:, 1] = -ground_k * pen.square()
    grad = scatter_vertex_forces(force, ids, local_coords, lengths, num_bodies)

    hess6 = None
    if need_hess:
        h_point = torch.zeros_like(x)
        h_point[:, 1] = 2.0 * ground_k * pen
        h6_point = pack_sym3x3(torch.diag_embed(h_point))
        hess6 = scatter_vertex_hessians(h6_point, ids, local_coords, lengths, num_bodies)
        if spd_eps is not None:
            hess6 = spd_project_sym3x3(hess6, spd_eps)
    return ABDTerms(energy, grad, hess6)


def ground_contact_hvp(
    q: torch.Tensor,
    v: torch.Tensor,
    body_ids,
    local_coords: torch.Tensor,
    lengths,
    num_bodies: int,
    *,
    ground_y: float = 0.0,
    ground_k: float = 1e5,
    ground_radius: float = 0.0,
) -> torch.Tensor:
    """Exact Hessian-vector product of :func:`ground_contact_energy_grad_hess`."""
    ids = _long_ids(body_ids, q)
    n_nodes = int(num_bodies) * 4
    if ids.numel() == 0 or ground_k <= 0.0:
        return v.new_zeros((n_nodes, 3))
    x = embed_positions(q, ids, local_coords, lengths)
    dx = embed_positions(v, ids, local_coords, lengths)
    pen = (ground_radius - (x[:, 1] - ground_y)).clamp_min(0.0)
    force = torch.zeros_like(dx)
    force[:, 1] = 2.0 * ground_k * pen * dx[:, 1]
    return scatter_vertex_forces(force, ids, local_coords, lengths, num_bodies)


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
) -> _PairQuadratic:
    """``E = sum_j 1/2 k_j ||y_A - y_B||^2`` with ``y_A = sum_i w_a[i] q[body_a, i]``.

    ``y_B`` is either another body anchor (``body_b``/``weights_b``) or a constant ``target_b``.
    """
    nodes = body_nodes(q)
    n_nodes = int(num_bodies) * 4
    idx_a = _node_index(body_a, q)
    y_a = (weights_a.unsqueeze(-1) * nodes[body_a]).sum(dim=1)
    if body_b is not None:
        idx_b = _node_index(body_b, q)
        y_b = (weights_b.unsqueeze(-1) * nodes[body_b]).sum(dim=1)
    else:
        idx_b = None
        y_b = _float_like(target_b, q).reshape(-1, 3)

    residual = y_a - y_b
    k = stiffness.reshape(-1, 1)
    energy = 0.5 * (k * residual.square().sum(dim=-1)).sum()
    force_a = k * residual
    grad = _scatter_nodes(force_a, idx_a, weights_a, n_nodes)
    if idx_b is not None:
        grad = grad + _scatter_nodes(-force_a, idx_b, weights_b, n_nodes)

    hess6 = None
    if need_hess:
        h_point = k * torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=q.dtype, device=q.device)
        hess6 = _scatter_node_blocks(h_point, idx_a, weights_a, n_nodes)
        if idx_b is not None:
            hess6 = hess6 + _scatter_node_blocks(h_point, idx_b, weights_b, n_nodes)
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
        if int(self.body_a.max()) < 0:
            raise ValueError("body_a must be non-negative")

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
    ) -> ABDTerms:
        len_v = _lengths(lengths, q)
        w_a, w_b = self._weights(len_v)
        k = self.stiffness.to(dtype=q.dtype, device=q.device)
        if self.mode_b == "body":
            res = _pair_quadratic(
                q, num_bodies, k, self.body_a, w_a, body_b=self.body_b, weights_b=w_b, need_hess=need_hess
            )
            grad_vertices = None
        elif self.mode_b == "world":
            res = _pair_quadratic(
                q, num_bodies, k, self.body_a, w_a, target_b=self.world_b, need_hess=need_hess
            )
            grad_vertices = None
        else:
            if x_vertices is None:
                raise ValueError("x_vertices is required for body-vertex ball joints")
            res = _pair_quadratic(
                q, num_bodies, k, self.body_a, w_a, target_b=x_vertices[self.vertex_b], need_hess=need_hess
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
        w_a = torch.cat(
            (torch.zeros_like(self.axis_a[:, :1]).to(lengths.dtype),
             self.axis_a.to(lengths.dtype) / lengths[self.body_a].reshape(-1, 1)),
            dim=-1,
        )
        w_b = None
        if self.mode_b == "body":
            w_b = torch.cat(
                (torch.zeros_like(self.axis_b[:, :1]).to(lengths.dtype),
                 self.axis_b.to(lengths.dtype) / lengths[self.body_b].reshape(-1, 1)),
                dim=-1,
            )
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
    ) -> ABDTerms:
        len_v = _lengths(lengths, q)
        ball = self.ball.energy_grad_hess(q, len_v, num_bodies, need_hess=need_hess)
        w_a, w_b = self._axis_weights(len_v)
        k_axis = self.stiffness_axis.to(dtype=q.dtype, device=q.device)
        if self.mode_b == "body":
            res = _pair_quadratic(
                q, num_bodies, k_axis, self.body_a, w_a, body_b=self.body_b, weights_b=w_b, need_hess=need_hess
            )
        else:
            res = _pair_quadratic(
                q, num_bodies, k_axis, self.body_a, w_a, target_b=self.world_axis_b, need_hess=need_hess
            )
        hess6 = None
        if need_hess:
            hess6 = ball.hess6 + res.hess6
            if spd_eps is not None:
                hess6 = spd_project_sym3x3(hess6, spd_eps)
        return ABDTerms(ball.energy + res.energy, ball.grad + res.grad, hess6, None)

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
                raise ValueError("x_vertices is required for body-vertex distance joints")
            x_b = x_vertices[self.vertex_b]
        return x_a, x_b

    def _point_hessian(self, q: torch.Tensor, lengths, x_vertices: torch.Tensor | None):
        """Packed 3x3 Hessian of the spring w.r.t. the anchor point, its force and the distance."""
        x_a, x_b = self.anchor_positions(q, lengths, x_vertices=x_vertices)
        r = x_a - x_b
        dist = r.norm(dim=-1)
        dist_safe = dist.clamp_min(1e-12)
        n = r / dist_safe.unsqueeze(-1)
        d0 = self.rest_length.to(dtype=q.dtype, device=q.device)
        k = self.stiffness.to(dtype=q.dtype, device=q.device)
        s = (dist_safe - d0) / dist_safe  # tangential eigenvalue factor
        h_point = outer_sym6(n, k * (1.0 - s), k * s)
        force = (k * (dist_safe - d0)).unsqueeze(-1) * n
        return h_point, force, dist_safe

    def energy_grad_hess(
        self,
        q: torch.Tensor,
        lengths,
        num_bodies: int,
        *,
        x_vertices: torch.Tensor | None = None,
        need_hess: bool = True,
        spd_eps: float | None = None,
    ) -> ABDTerms:
        len_v = _lengths(lengths, q)
        w_a, w_b = self._weights(len_v)
        h_point, force, dist = self._point_hessian(q, len_v, x_vertices)
        d0 = self.rest_length.to(dtype=q.dtype, device=q.device)
        k = self.stiffness.to(dtype=q.dtype, device=q.device)
        energy = 0.5 * (k * (dist - d0).square()).sum()

        n_nodes = int(num_bodies) * 4
        idx_a = _node_index(self.body_a, q)
        grad = _scatter_nodes(force, idx_a, w_a, n_nodes)
        if self.mode_b == "body":
            grad = grad + _scatter_nodes(-force, _node_index(self.body_b, q), w_b, n_nodes)
        grad_vertices = None
        if self.mode_b == "vertex":
            if x_vertices is None:
                raise ValueError("x_vertices is required for body-vertex distance joints")
            grad_vertices = torch.zeros_like(x_vertices)
            grad_vertices.index_add_(0, self.vertex_b, -force)

        hess6 = None
        if need_hess:
            hess6 = _scatter_node_blocks(h_point, idx_a, w_a, n_nodes)
            if self.mode_b == "body":
                hess6 = hess6 + _scatter_node_blocks(h_point, _node_index(self.body_b, q), w_b, n_nodes)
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


# ----------------------------------------------------------------------------------------------
# Graph builder and diagnostics
# ----------------------------------------------------------------------------------------------


def abd_graph_edges(num_bodies: int, joints: Sequence[_JointBase] = (), *, device=None) -> torch.Tensor:
    """Undirected edges ``(2, E)`` of the ABD coupling graph.

    * a ``K_4`` clique inside every body (6 edges);
    * for every body-body joint, all ``4 x 4`` node pairs between the two bodies.

    Duplicates are removed and every edge is stored once with ``i < j``.
    """
    b = int(num_bodies)
    dev = device if device is not None else torch.device("cpu")
    body_ids = torch.arange(b, device=dev)
    ii = torch.tensor([0, 0, 0, 1, 1, 2], device=dev)
    jj = torch.tensor([1, 2, 3, 2, 3, 3], device=dev)
    intra = torch.stack(
        (body_ids.reshape(-1, 1) * 4 + ii.reshape(1, 6), body_ids.reshape(-1, 1) * 4 + jj.reshape(1, 6)),
        dim=-1,
    ).reshape(-1, 2)

    cross = []
    for joint in joints:
        body_b = getattr(joint, "body_b", None)
        if body_b is None or body_b.numel() == 0:
            continue
        body_a = joint.body_a.to(device=dev)
        body_b = body_b.to(device=dev)
        nodes = torch.arange(4, device=dev)
        src = (body_a.reshape(-1, 1, 1) * 4 + nodes.reshape(1, 4, 1)).expand(-1, 4, 4)
        dst = (body_b.reshape(-1, 1, 1) * 4 + nodes.reshape(1, 1, 4)).expand(-1, 4, 4)
        pair = torch.stack((src.reshape(-1), dst.reshape(-1)), dim=-1)
        cross.append(torch.stack((pair.min(dim=-1).values, pair.max(dim=-1).values), dim=-1))

    edges = torch.cat([intra] + cross, dim=0) if cross else intra
    edges = torch.unique(edges, dim=0)
    return edges.transpose(0, 1).contiguous()


def abd_metrics(
    q: torch.Tensor, lengths, joints: Sequence[_JointBase] = (), *, x_vertices: torch.Tensor | None = None
) -> dict[str, float]:
    """Rigidity and joint diagnostics in SI units (drifts reported in millimetres)."""
    len_v = _lengths(lengths, q)
    a_mat = affine_matrices(q, len_v)
    s_mat = a_mat.transpose(1, 2) @ a_mat - _eye3(q)
    ortho_err = s_mat.reshape(s_mat.shape[0], -1).norm(dim=1)
    det = torch.linalg.det(a_mat)

    drifts = []
    for joint in joints:
        d = joint.drift(q, len_v, x_vertices=x_vertices)
        if d is not None and d.numel() > 0:
            drifts.append(d.reshape(-1))
    if drifts:
        all_d = torch.cat(drifts)
        drift_max_mm = float(all_d.max()) * 1000.0
        drift_rms_mm = float(all_d.square().mean().sqrt()) * 1000.0
    else:
        drift_max_mm = 0.0
        drift_rms_mm = 0.0

    return {
        "ortho_err_max": float(ortho_err.max()),
        "ortho_err_rms": float(ortho_err.square().mean().sqrt()),
        "det_min": float(det.min()),
        "joint_drift_max_mm": drift_max_mm,
        "joint_drift_rms_mm": drift_rms_mm,
    }


# ----------------------------------------------------------------------------------------------
# Assembled system and exact float64 Newton-PCG reference solver
# ----------------------------------------------------------------------------------------------


class ABDSystem:
    """Assembled ABD incremental potential: ortho + inertia + gravity + joints + ground contact."""

    def __init__(
        self,
        lengths,
        masses,
        extents,
        *,
        kappa=1.0,
        volumes=None,
        dt: float = 1.0 / 60.0,
        gravity=9.81,
        joints: Sequence[_JointBase] = (),
        contact_body_ids=None,
        contact_local=None,
        ground_y: float = 0.0,
        ground_k: float = 0.0,
        ground_radius: float = 0.0,
        lumped_mass: bool = False,
        pinned: torch.Tensor | None = None,
        dtype: torch.dtype = torch.float64,
        device=None,
    ):
        ref = torch.zeros((), dtype=dtype, device=device)
        self.lengths = _float_like(lengths, ref).reshape(-1)
        self.num_bodies = int(self.lengths.numel())
        self.masses = _fparam(masses, self.num_bodies, ref)
        self.extents = _float_like(extents, ref).reshape(self.num_bodies, 3)
        self.volumes = (
            _fparam(volumes, self.num_bodies, ref) if volumes is not None else self.extents.prod(dim=-1)
        )
        self.kappa = _fparam(kappa, self.num_bodies, ref)
        self.dt = float(dt)
        self.gravity = gravity
        self.joints = tuple(joints)
        self.lumped_mass = bool(lumped_mass)
        self.mass_matrix = abd_mass_matrix(
            self.masses, self.extents, self.lengths, lumped=self.lumped_mass, dtype=dtype, device=device
        )
        if contact_body_ids is None:
            if ground_k > 0.0:
                contact_body_ids, contact_local = box_corner_samples(self.extents)
            else:
                contact_body_ids = torch.zeros(0, dtype=torch.long, device=self.extents.device)
                contact_local = self.extents.new_zeros((0, 3))
        self.contact_body_ids = _long_ids(contact_body_ids, ref)
        self.contact_local = _float_like(contact_local, ref).reshape(-1, 3)
        self.ground_y = float(ground_y)
        self.ground_k = float(ground_k)
        self.ground_radius = float(ground_radius)
        if pinned is None:
            pinned = torch.zeros(self.num_bodies * 4, dtype=torch.bool, device=self.extents.device)
        self.pinned = pinned.reshape(-1).to(dtype=torch.bool)

    # -- properties ----------------------------------------------------------------------------
    @property
    def num_nodes(self) -> int:
        return self.num_bodies * 4

    def to(self, dtype: torch.dtype, device=None) -> "ABDSystem":
        return _convert(self, dtype, device)

    def rest_positions(self, centers: torch.Tensor) -> torch.Tensor:
        """Rest node layout ``q[b,k] = p_b + L_b e_k`` for COM positions ``centers`` ``(B, 3)``."""
        centers = _float_like(centers, self.extents).reshape(self.num_bodies, 3)
        eye = torch.eye(3, dtype=centers.dtype, device=centers.device)
        scale = self.lengths.reshape(-1, 1, 1).to(centers.dtype)
        nodes = torch.cat((centers.unsqueeze(1), centers.unsqueeze(1) + scale * eye.unsqueeze(0)), dim=1)
        return nodes.reshape(self.num_bodies * 4, 3)

    # -- evaluation ----------------------------------------------------------------------------
    def energy_grad_hess(
        self,
        q: torch.Tensor,
        inertial: torch.Tensor,
        *,
        x_vertices: torch.Tensor | None = None,
        need_hess: bool = True,
        spd_eps: float | None = None,
    ) -> ABDTerms:
        b = self.num_bodies
        len_v = self.lengths.to(dtype=q.dtype, device=q.device)
        terms = ortho_energy_grad_hess(
            q, len_v, self.kappa.to(q.dtype), self.volumes.to(q.dtype), need_hess=need_hess, spd_eps=spd_eps
        )
        energy, grad, hess6 = terms.energy, terms.grad, terms.hess6

        inert = inertia_energy_grad_hess(
            q, inertial, self.mass_matrix.to(q.dtype), self.dt, need_hess=need_hess, spd_eps=spd_eps
        )
        grav = gravity_energy_grad(q, self.masses.to(q.dtype), self.gravity)
        energy = energy + inert.energy + grav.energy
        grad = grad + inert.grad + grav.grad
        if need_hess:
            hess6 = hess6 + inert.hess6

        grad_vertices = None
        for joint in self.joints:
            jt = joint.energy_grad_hess(
                q, len_v, b, x_vertices=x_vertices, need_hess=need_hess, spd_eps=spd_eps
            )
            energy = energy + jt.energy
            grad = grad + jt.grad
            if need_hess:
                hess6 = hess6 + jt.hess6
            if jt.grad_vertices is not None:
                grad_vertices = jt.grad_vertices if grad_vertices is None else grad_vertices + jt.grad_vertices

        if self.ground_k > 0.0 and self.contact_body_ids.numel() > 0:
            ct = ground_contact_energy_grad_hess(
                q,
                self.contact_body_ids,
                self.contact_local.to(q.dtype),
                len_v,
                b,
                ground_y=self.ground_y,
                ground_k=self.ground_k,
                ground_radius=self.ground_radius,
                need_hess=need_hess,
                spd_eps=spd_eps,
            )
            energy = energy + ct.energy
            grad = grad + ct.grad
            if need_hess:
                hess6 = hess6 + ct.hess6

        return ABDTerms(energy, grad, hess6 if need_hess else None, grad_vertices)

    def hvp(
        self,
        q: torch.Tensor,
        v: torch.Tensor,
        *,
        x_vertices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact Hessian-vector product of the assembled potential (all off-diagonal blocks)."""
        b = self.num_bodies
        len_v = self.lengths.to(dtype=q.dtype, device=q.device)
        out = ortho_hvp(q, v, len_v, self.kappa.to(q.dtype), self.volumes.to(q.dtype))
        out = out + inertia_hvp(v, self.mass_matrix.to(q.dtype), self.dt)
        for joint in self.joints:
            if isinstance(joint, DistanceJoint):
                out = out + joint.hvp(v, len_v, b, q=q, x_vertices=x_vertices)
            else:
                out = out + joint.hvp(v, len_v, b)
        if self.ground_k > 0.0 and self.contact_body_ids.numel() > 0:
            out = out + ground_contact_hvp(
                q,
                v,
                self.contact_body_ids,
                self.contact_local.to(q.dtype),
                len_v,
                b,
                ground_y=self.ground_y,
                ground_k=self.ground_k,
                ground_radius=self.ground_radius,
            )
        return out


@torch.no_grad()
def solve_abd_newton(
    system: ABDSystem,
    q0: torch.Tensor,
    inertial: torch.Tensor,
    *,
    x_vertices: torch.Tensor | None = None,
    pin_targets: torch.Tensor | None = None,
    max_newton: int = 80,
    max_cg: int = 250,
    tol_grms: float = 1e-10,
    spd_eps: float = 1e-9,
) -> tuple[torch.Tensor, dict]:
    """Exact float64 matrix-free Newton-PCG with analytical HVP and 3x3 block-Jacobi preconditioning.

    Reference ("ground truth") solver for the ABD incremental potential: Newton iterations with
    CG on the exact Hessian, an SPD-projected 3x3 block-diagonal preconditioner and an Armijo
    backtracking line search.  Returns the float64 solution and a diagnostics dict.
    """
    system = system.to(torch.float64)
    q = q0.detach().double().clone()
    inert = inertial.detach().double()
    xv = None if x_vertices is None else x_vertices.detach().double()
    pinned = system.pinned.to(device=q.device)
    free = ~pinned
    pin_t = None if pin_targets is None else pin_targets.detach().double()
    if pin_t is not None and bool(pinned.any()):
        q[pinned] = pin_t[pinned]

    def eval_f64(pos: torch.Tensor) -> ABDTerms:
        return system.energy_grad_hess(pos, inert, x_vertices=xv, need_hess=True, spd_eps=spd_eps)

    cur = eval_f64(q)
    g = cur.grad.masked_fill(pinned.unsqueeze(1), 0.0)
    h6 = cur.hess6
    e0 = float(cur.energy)
    g0_rms = float(g[free].square().mean().sqrt()) if bool(free.any()) else 0.0
    if g0_rms <= tol_grms:
        return q, {"e0": e0, "e_star": e0, "g0_rms": g0_rms, "g_star_rms": g0_rms, "newton_iters": 0}

    newton_iters = 0
    cg_iters = 0
    damp = 1e-7
    for it in range(max_newton):
        g_rms = float(g[free].square().mean().sqrt())
        if g_rms <= tol_grms:
            break
        newton_iters = it + 1

        d = torch.zeros_like(q)
        r = -g
        z = solve_sym3x3_blocks(h6, r, eps=1e-18).masked_fill(pinned.unsqueeze(1), 0.0)
        p = z.clone()
        rz = float((r * z).sum())
        r0_norm = float(r.norm())
        cg_tol = min(1e-2, max(1e-8, 0.1 * g_rms / max(g0_rms, 1e-12))) * r0_norm
        neg_curv = False

        for _ in range(max_cg):
            cg_iters += 1
            hp = system.hvp(q, p, x_vertices=xv).masked_fill(pinned.unsqueeze(1), 0.0)
            hp = hp + damp * (h6[:, :3] * p)
            php = float((p * hp).sum())
            if php <= 1e-24:
                neg_curv = True
                if float(d.norm()) == 0.0:
                    d = z
                break
            alpha = rz / php
            d = d + alpha * p
            r = r - alpha * hp
            if float(r.norm()) <= cg_tol:
                break
            z = solve_sym3x3_blocks(h6, r, eps=1e-18).masked_fill(pinned.unsqueeze(1), 0.0)
            rz_new = float((r * z).sum())
            beta = rz_new / max(rz, 1e-30)
            p = z + beta * p
            rz = rz_new

        slope = float((g * d).sum())
        if slope >= 0.0 or not torch.isfinite(d).all():
            d = -solve_sym3x3_blocks(h6, g, eps=1e-18).masked_fill(pinned.unsqueeze(1), 0.0)
            slope = float((g * d).sum())
            damp = min(damp * 10.0, 1.0)
        elif neg_curv:
            damp = min(damp * 5.0, 1.0)
        else:
            damp = max(damp * 0.5, 1e-9)

        step = 1.0
        accepted = False
        for _ in range(40):
            cand = q + step * d
            if pin_t is not None and bool(pinned.any()):
                cand[pinned] = pin_t[pinned]
            cand_terms = eval_f64(cand)
            e_new = cand_terms.energy
            if torch.isfinite(e_new) and float(e_new) <= float(cur.energy) + 1e-4 * step * slope:
                q = cand
                cur = cand_terms
                g = cand_terms.grad.masked_fill(pinned.unsqueeze(1), 0.0)
                h6 = cand_terms.hess6
                accepted = True
                break
            step *= 0.5
        if not accepted:
            damp = min(damp * 10.0, 10.0)
            if damp >= 10.0:
                break

    g_star_rms = float(g[free].square().mean().sqrt()) if bool(free.any()) else 0.0
    return q, {
        "e0": e0,
        "e_star": float(cur.energy),
        "g0_rms": g0_rms,
        "g_star_rms": g_star_rms,
        "newton_iters": newton_iters,
        "cg_iters": cg_iters,
    }
