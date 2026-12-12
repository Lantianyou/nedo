"""ABD mass matrix, inertia, gravity, orthogonality, and ground contact potentials."""
from __future__ import annotations

import torch

from .math import (
    ABDTerms,
    _eye3,
    _float_like,
    _fparam,
    _lengths,
    _long_ids,
    _node_index,
    affine_matrices,
    body_nodes,
    embed_positions,
    node_weights,
    pack_sym3x3,
    scatter_vertex_forces,
    spd_project_sym3x3,
)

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
    diagonal of that matrix as a strictly SPD diagonal preconditioner (note: in the 4-node point
    basis, truncating off-diagonals does not conserve translational mass ``1^T diag(M) 1 = m(1 + 2 sum d_k)``;
    use the default ``lumped=False`` for physical dynamics).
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
    per_body_energy: bool = False,
) -> ABDTerms:
    """``E = 1/(2 dt^2) sum_ij M_ij (q_i - q~_i).(q_j - q~_j)`` with exact gradient and blocks."""
    nodes = body_nodes(q)
    b = nodes.shape[0]
    m = _float_like(mass_matrix, q).reshape(b, 4, 4)
    d = nodes - body_nodes(inertial)
    inv_dt2 = 1.0 / (dt * dt)
    md = torch.einsum("bij,bjc->bic", m, d)
    if per_body_energy:
        energy = 0.5 * inv_dt2 * (d * md).sum(dim=(-2, -1))
    else:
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


def gravity_energy_grad(
    q: torch.Tensor, masses, gravity, *, per_body_energy: bool = False,
) -> ABDTerms:
    """``E = -sum_b m_b g . p_b`` (``p_b = q[b,0]``); the COM node carries the whole body weight."""
    nodes = body_nodes(q)
    b = nodes.shape[0]
    m = _fparam(masses, b, q)
    if isinstance(gravity, (int, float)):
        g_val = float(gravity)
        e_body = m * g_val * nodes[:, 0, 1]
        energy = e_body if per_body_energy else e_body.sum()
        grad = q.new_zeros((b * 4, 3))
        grad[0::4, 1] = m * g_val
        return ABDTerms(energy, grad, None)
    g = _float_like(gravity, q).reshape(-1)
    if g.numel() == 1:
        g = torch.stack((q.new_zeros(()), -g.reshape(()), q.new_zeros(())))
    if g.numel() != 3:
        raise ValueError("gravity must be a scalar magnitude or a 3-vector")
    e_body = -(m * (nodes[:, 0] * g).sum(dim=-1))
    energy = e_body if per_body_energy else e_body.sum()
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
    _validate: bool = True,
    per_body_energy: bool = False,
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
    len_v = _lengths(lengths, q, validate=_validate)
    a_mat = affine_matrices(q, len_v, _validate=False)
    eye = _eye3(q)
    s_mat = a_mat.transpose(1, 2) @ a_mat - eye
    c = _fparam(kappa, b, q) * _fparam(volumes, b, q)

    if per_body_energy:
        energy = 0.5 * (c * s_mat.square().sum(dim=(-2, -1)))
    else:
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
        c_over_l2 = 2.0 * c / len_v.square()
        scale = c_over_l2.reshape(-1, 1, 1, 1)
        blocks_k = scale * (diag_s.reshape(-1, 3, 1, 1) * eye + outer + a_at.unsqueeze(1))
        a_ones = a_mat.sum(dim=-1)  # (B, 3) = A @ (1,1,1)
        block_0 = c_over_l2.reshape(-1, 1, 1) * (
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
    _validate: bool = True,
    per_body_energy: bool = False,
) -> ABDTerms:
    """Cubic ground penalty ``E = sum_m k pen_m^3 / 3`` with ``pen_m = max(radius - (y_m - y0), 0)``.

    Forces ``(0, -k pen^2, 0)`` and the exact 3x3 diagonal Hessian ``diag(0, 2 k pen, 0)`` are
    scattered back to the 4 ABD nodes through the embedding adjoint.
    """
    n_nodes = int(num_bodies) * 4
    ids = _long_ids(body_ids, q)
    if ids.numel() == 0 or ground_k <= 0.0:
        empty_e = q.new_zeros(int(num_bodies)) if per_body_energy else q.new_zeros(())
        return ABDTerms(
            empty_e, q.new_zeros((n_nodes, 3)), q.new_zeros((n_nodes, 6)) if need_hess else None
        )
    nodes = body_nodes(q)
    len_v = _lengths(lengths, q, num_bodies, validate=_validate)
    lv = _float_like(local_coords, q).reshape(-1, 3)
    w = node_weights(lv, len_v[ids])
    idx = _node_index(ids, q)
    # Only y-coordinate is needed for the horizontal ground plane!
    x_y = (w * nodes[ids, :, 1]).sum(dim=1)
    pen = (ground_radius - (x_y - ground_y)).clamp_min(0.0)
    if per_body_energy:
        energy = q.new_zeros(int(num_bodies))
        energy.index_add_(0, ids, ground_k * pen.pow(3) / 3.0)
    else:
        energy = (ground_k * pen.pow(3) / 3.0).sum()

    grad = q.new_zeros((n_nodes, 3))
    fy = -ground_k * pen.square()
    grad[:, 1].index_add_(0, idx.reshape(-1), (w * fy.unsqueeze(1)).reshape(-1))

    hess6 = None
    if need_hess:
        hess6 = q.new_zeros((n_nodes, 6))
        hy = 2.0 * ground_k * pen
        hess6[:, 1].index_add_(0, idx.reshape(-1), (w.square() * hy.unsqueeze(1)).reshape(-1))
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


