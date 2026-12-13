"""Symmetric 3x3 block helpers, ABD kinematics, embedding, and scatter utilities."""
from __future__ import annotations

from typing import NamedTuple

import torch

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
    Uses a closed-form Sylvester SPD fast-path to bypass cuSOLVER ``eigh`` whenever all
    blocks are already strictly SPD (99.9%+ of ABD diagonal blocks).
    """
    if h6.numel() == 0:
        return h6
    # Fast exact Sylvester criterion check when relative=False: H - eps*I > 0 iff all 3 leading minors > 0
    is_spd: torch.Tensor | None = None
    capturing = h6.is_cuda and torch.cuda.is_current_stream_capturing()
    if not relative:
        eps_f = float(eps)
        a = h6[..., 0] - eps_f
        b = h6[..., 1] - eps_f
        c = h6[..., 2] - eps_f
        d = h6[..., 3]
        e = h6[..., 4]
        f = h6[..., 5]
        m2 = a * b - d * d
        det = a * (b * c - f * f) - d * (d * c - e * f) + e * (d * f - e * b)
        # Scale-aware positive margin to ensure strict SPD well away from float32 roundoff
        sc = (h6[..., 0].abs() + h6[..., 1].abs() + h6[..., 2].abs()).clamp_min(1e-30)
        tol1 = 1e-6 * sc
        tol2 = 1e-10 * sc * sc
        tol3 = 1e-14 * sc * sc * sc
        is_spd = torch.isfinite(h6).all(dim=-1) & (a > tol1) & (m2 > tol2) & (det > tol3)
        if (not capturing) and bool(is_spd.all()):
            return h6

    m = unpack_sym3x3(h6)
    finite = torch.isfinite(m).all(dim=(-2, -1), keepdim=True)
    eye = torch.eye(3, dtype=m.dtype, device=m.device).expand_as(m)
    m_safe = torch.where(finite, m, eye)
    scale = m_safe.abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1e-30)
    m_scaled = m_safe / scale
    if m_scaled.is_cuda and capturing:
        # Pure-PyTorch CUDA-graph-safe 3x3 cyclic Jacobi eigensolver (zero cuSOLVER, zero extra imports)
        a_j = m_scaled.clone()
        v_j = eye.clone()
        for _ in range(6):
            for p_i, q_i in ((0, 1), (0, 2), (1, 2)):
                apq = a_j[..., p_i, q_i]
                app = a_j[..., p_i, p_i]
                aqq = a_j[..., q_i, q_i]
                nz = apq.abs() > 1e-15
                tau = (aqq - app) / torch.where(nz, 2.0 * apq, torch.ones_like(apq))
                t_rot = torch.where(
                    tau >= 0.0,
                    1.0 / (tau + torch.sqrt(1.0 + tau * tau)),
                    -1.0 / (-tau + torch.sqrt(1.0 + tau * tau)),
                )
                t_rot = torch.where(nz, t_rot, torch.zeros_like(t_rot))
                c_rot = torch.rsqrt(1.0 + t_rot * t_rot)
                s_rot = t_rot * c_rot
                # Rotate columns p_i, q_i of a_j and v_j
                ap_c = a_j[..., :, p_i].clone()
                aq_c = a_j[..., :, q_i].clone()
                a_j[..., :, p_i] = c_rot.unsqueeze(-1) * ap_c - s_rot.unsqueeze(-1) * aq_c
                a_j[..., :, q_i] = s_rot.unsqueeze(-1) * ap_c + c_rot.unsqueeze(-1) * aq_c
                # Rotate rows p_i, q_i of a_j
                ap_r = a_j[..., p_i, :].clone()
                aq_r = a_j[..., q_i, :].clone()
                a_j[..., p_i, :] = c_rot.unsqueeze(-1) * ap_r - s_rot.unsqueeze(-1) * aq_r
                a_j[..., q_i, :] = s_rot.unsqueeze(-1) * ap_r + c_rot.unsqueeze(-1) * aq_r
                vp_c = v_j[..., :, p_i].clone()
                vq_c = v_j[..., :, q_i].clone()
                v_j[..., :, p_i] = c_rot.unsqueeze(-1) * vp_c - s_rot.unsqueeze(-1) * vq_c
                v_j[..., :, q_i] = s_rot.unsqueeze(-1) * vp_c + c_rot.unsqueeze(-1) * vq_c
        evals_s = torch.diagonal(a_j, dim1=-2, dim2=-1)
        evecs = v_j
    else:
        evals_s, evecs = torch.linalg.eigh(m_scaled)
    evals = evals_s * scale.squeeze(-1)
    if relative:
        tiny = torch.finfo(evals.dtype).tiny
        floor = eps * evals.abs().amax(dim=-1, keepdim=True).clamp_min(max(tiny, 1e-30))
        evals = torch.maximum(evals, floor)
    else:
        evals = evals.clamp_min(eps)
    out = (evecs * evals.unsqueeze(-2)) @ evecs.transpose(-1, -2)
    out = 0.5 * (out + out.transpose(-1, -2))
    out = torch.where(finite, out, eye * max(eps, 1e-6))
    packed = pack_sym3x3(out)
    if is_spd is not None:
        return torch.where(is_spd[..., None], h6, packed)
    return packed


def solve_sym3x3_blocks(
    h6: torch.Tensor, rhs: torch.Tensor, eps: float = 1e-12, reg_rel: float = 1e-6
) -> torch.Tensor:
    """Closed-form batched solve of SPD 3x3 blocks ``H @ x = rhs`` (same packing as tet_hessian).

    Scale-normalizes each 3x3 block by its mean diagonal before forming cofactors/determinant so
    stiff blocks (H ~ 1e13..1e30) never overflow float32. Pass ``reg_rel=0.0`` for an exact solve.
    """
    a0, b0, c0 = h6[..., 0], h6[..., 1], h6[..., 2]
    d0, e0, f0 = h6[..., 3], h6[..., 4], h6[..., 5]  # xy, xz, yz

    scale = ((a0 + b0 + c0) / 3.0).clamp_min(eps)
    inv_scale = 1.0 / scale
    reg = reg_rel + eps * inv_scale
    a = a0 * inv_scale + reg
    b = b0 * inv_scale + reg
    c = c0 * inv_scale + reg
    d = d0 * inv_scale
    e = e0 * inv_scale
    f = f0 * inv_scale

    c00 = b * c - f * f
    c01 = e * f - d * c
    c02 = d * f - b * e
    c11 = a * c - e * e
    c12 = d * e - a * f
    c22 = a * b - d * d

    det = (a * c00 + d * c01 + e * c02).clamp_min(1e-18)
    inv_det_scale = inv_scale / det

    rx, ry, rz = rhs[..., 0], rhs[..., 1], rhs[..., 2]
    return torch.stack(
        (
            (c00 * rx + c01 * ry + c02 * rz) * inv_det_scale,
            (c01 * rx + c11 * ry + c12 * rz) * inv_det_scale,
            (c02 * rx + c12 * ry + c22 * rz) * inv_det_scale,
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
_FOUR_CACHE: dict[torch.device, torch.Tensor] = {}
_DIAG6_CACHE: dict[tuple, torch.Tensor] = {}


def _eye3(ref: torch.Tensor) -> torch.Tensor:
    key = (ref.dtype, ref.device)
    eye = _EYE_CACHE.get(key)
    if eye is None:
        eye = torch.eye(3, dtype=ref.dtype, device=ref.device)
        _EYE_CACHE[key] = eye
    return eye


def _four(device: torch.device) -> torch.Tensor:
    t = _FOUR_CACHE.get(device)
    if t is None:
        t = torch.arange(4, device=device, dtype=torch.long)
        _FOUR_CACHE[device] = t
    return t


def _diag6_mask(ref: torch.Tensor) -> torch.Tensor:
    key = (ref.dtype, ref.device)
    t = _DIAG6_CACHE.get(key)
    if t is None:
        t = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=ref.dtype, device=ref.device)
        _DIAG6_CACHE[key] = t
    return t


def _fparam(x, n: int, ref: torch.Tensor) -> torch.Tensor:
    """Broadcast a scalar / 1-element / per-body parameter to a ``(n,)`` tensor like ``ref``."""
    if isinstance(x, torch.Tensor):
        if x.dtype == ref.dtype and x.device == ref.device and x.ndim == 1 and x.shape[0] == n:
            return x
        t = x.to(dtype=ref.dtype, device=ref.device).reshape(-1)
    else:
        t = torch.as_tensor(x, dtype=ref.dtype, device=ref.device).reshape(-1)
    if t.numel() == 1:
        t = t.expand(n)
    if t.numel() != n:
        raise ValueError(f"expected {n} entries, got {t.numel()}")
    return t


def _lengths(lengths, ref: torch.Tensor, num_bodies: int | None = None, *, validate: bool = True) -> torch.Tensor:
    """Normalize ``lengths`` to a ``(B,)`` tensor like ``ref``.

    ``num_bodies`` must be given when ``ref`` is not a ``(B*4, 3)`` node tensor.
    """
    out = _float_like(lengths, ref).reshape(-1)
    n = ref.shape[0] // 4 if num_bodies is None else int(num_bodies)
    if out.numel() != n:
        raise ValueError(f"lengths must have one entry per body ({n}), got {out.numel()}")
    if validate and (not (out.is_cuda and torch.cuda.is_current_stream_capturing())) and bool((out <= 0).any()):
        raise ValueError("lengths must be strictly positive")
    return out


def _long_ids(ids, ref: torch.Tensor) -> torch.Tensor:
    if isinstance(ids, torch.Tensor):
        if ids.dtype == torch.long and ids.device == ref.device and ids.ndim == 1:
            return ids
        return ids.to(device=ref.device, dtype=torch.long).reshape(-1)
    return torch.as_tensor(ids, dtype=torch.long, device=ref.device).reshape(-1)


def _float_like(x, ref: torch.Tensor) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        if x.dtype == ref.dtype and x.device == ref.device:
            return x
        return x.to(dtype=ref.dtype, device=ref.device)
    return torch.as_tensor(x, dtype=ref.dtype, device=ref.device)


def _convert(obj, dtype: torch.dtype, device=None):
    """Return a copy of ``obj`` with every floating tensor cast to ``dtype`` (device optional)."""
    from .joints import _JointBase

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
    return body_ids.reshape(-1, 1) * 4 + _four(ref.device).reshape(1, 4)


def _scatter_nodes(
    forces: torch.Tensor,
    node_idx: torch.Tensor,
    weights: torch.Tensor,
    num_nodes: int,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Adjoint scatter of ``(J, 3)`` forces to ``(num_nodes, 3)`` with per-node weights ``(J, 4)``."""
    if out is None:
        out = forces.new_zeros((num_nodes, 3))
    if forces.shape[0] == 0:
        return out
    contrib = (weights.unsqueeze(-1) * forces.unsqueeze(1)).reshape(-1, 3)
    out.index_add_(0, node_idx.reshape(-1), contrib)
    return out


def _scatter_node_blocks(
    h6: torch.Tensor,
    node_idx: torch.Tensor,
    weights: torch.Tensor,
    num_nodes: int,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Scatter per-point packed 3x3 blocks to node blocks: ``H_ii += w_i^2 * H_point``."""
    if out is None:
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


def affine_matrices(q: torch.Tensor, lengths, *, _validate: bool = True) -> torch.Tensor:
    """Affine matrices ``A`` with columns ``a_k = (q[b,k] - q[b,0]) / L_b``; returns ``(B, 3, 3)``."""
    nodes = body_nodes(q)
    inv_l = _lengths(lengths, q, validate=_validate).reshape(-1, 1, 1)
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


