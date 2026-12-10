"""Zero-rest-length stitch energies, gradients, and 3x3 block Hessians."""
from __future__ import annotations

import torch

# ---------------------------------------------------------------------------------------------
# Stitches
# ---------------------------------------------------------------------------------------------

def stitch_edges_to_nedo(stitch_edges, device=None) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert ``(S, 2)`` vertex pairs into NeDO's ``(indices (S, 3) int64, ratios (S,))`` stitch layout.

    A pair ``(i, j)`` becomes the triple ``(i, j, j)`` with ratio ``0``, i.e. vertex ``i`` is stitched to
    vertex ``j``; :class:`nedo.energy.stitch.StitchEnergy` then evaluates exactly the pair spring used
    here, and :func:`nedo.collision.topology.stitch_contact_filter_keys` merges the stitched vertices
    into one group so the seam does not self-collide.
    """
    edges = torch.as_tensor(stitch_edges, dtype=torch.long, device=device).reshape(-1, 2)
    indices = torch.stack((edges[:, 0], edges[:, 1], edges[:, 1]), dim=1).contiguous()
    ratios = torch.zeros(len(edges), dtype=torch.float32, device=edges.device)
    return indices, ratios


def _stitch_inputs(x: torch.Tensor, stitch_edges, k_stitch: float):
    if not isinstance(x, torch.Tensor):
        x = torch.as_tensor(x)
    if x.ndim != 2 or x.shape[1] != 3:
        raise ValueError(f"x must have shape (V, 3), got {tuple(x.shape)}")
    edges = torch.as_tensor(stitch_edges, dtype=torch.long, device=x.device).reshape(-1, 2)
    if len(edges) and (int(edges.min()) < 0 or int(edges.max()) >= len(x)):
        raise ValueError("stitch indices out of range")
    if (edges[:, 0] == edges[:, 1]).any():
        raise ValueError("a stitch must join two distinct vertices")
    return x, edges, float(k_stitch)


def stitch_energy(x, stitch_edges, k_stitch: float) -> torch.Tensor:
    """``0.5 * k * sum_s ||x_i - x_j||^2`` of the zero-rest-length stitch springs (scalar tensor)."""
    x, edges, k = _stitch_inputs(x, stitch_edges, k_stitch)
    if len(edges) == 0 or k == 0.0:
        return x.new_zeros(())
    gap = x[edges[:, 0]] - x[edges[:, 1]]
    return 0.5 * k * (gap * gap).sum()


def stitch_gradient(x, stitch_edges, k_stitch: float) -> torch.Tensor:
    """Gradient ``(V, 3)`` of :func:`stitch_energy` with respect to ``x``."""
    x, edges, k = _stitch_inputs(x, stitch_edges, k_stitch)
    gradient = torch.zeros_like(x)
    if len(edges) == 0 or k == 0.0:
        return gradient
    force = k * (x[edges[:, 0]] - x[edges[:, 1]])
    gradient.index_add_(0, edges[:, 0], force)
    gradient.index_add_(0, edges[:, 1], -force)
    return gradient


def stitch_hess6(x, stitch_edges, k_stitch: float) -> torch.Tensor:
    """Vertex block-diagonal Hessian ``(V, 6)`` packed ``(xx, yy, zz, xy, xz, yz)``.

    Every vertex incident to ``n`` stitches receives ``n * k * I``; the remaining blocks are zero.  The
    blocks are therefore positive semi-definite everywhere and strictly positive definite (in the 3x3
    block sense) on every stitched vertex whenever ``k > 0``.
    """
    x, edges, k = _stitch_inputs(x, stitch_edges, k_stitch)
    hess6 = x.new_zeros((len(x), 6))
    if len(edges) == 0 or k == 0.0:
        return hess6
    per_vertex = x.new_zeros(len(x))
    ones = torch.full((len(edges),), k, dtype=x.dtype, device=x.device)
    per_vertex.index_add_(0, edges[:, 0], ones)
    per_vertex.index_add_(0, edges[:, 1], ones)
    hess6[:, 0] = per_vertex
    hess6[:, 1] = per_vertex
    hess6[:, 2] = per_vertex
    return hess6


def stitch_energy_grad_hess6(x, stitch_edges, k_stitch: float):
    """``(energy, gradient (V, 3), hess6 (V, 6))`` of the stitch springs, in one pass.

    The packing of ``hess6`` matches :func:`nedo.energy.cloth_hessian.cloth_block_hessian6`, so the two
    add directly: ``cloth_block_hessian6(...)[0] + stitch_hess6(x, stitch_edges, k)``.
    """
    x, edges, k = _stitch_inputs(x, stitch_edges, k_stitch)
    gradient = stitch_gradient(x, edges, k)
    energy = stitch_energy(x, edges, k)
    return energy, gradient, stitch_hess6(x, edges, k)


