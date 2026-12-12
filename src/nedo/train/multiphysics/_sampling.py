"""Shared internal sampling, masking, and unroll-sanitization helpers for multiphysics adapters.

Private to ``nedo.train.multiphysics`` (never imported by ``bench_v2`` or ``eval``).
"""
from __future__ import annotations

import hashlib
import math

import numpy as np
import numpy.typing as npt
import torch

from nedo.nn.network import segment_reduce

__all__ = [
    "derive_domain_seed",
    "log_uniform",
    "random_so3_np",
    "safe_masked_mean",
    "sanitize_episode_grad",
    "step_finite_mask",
]


def derive_domain_seed(domain: str, base_seed: int, index: int) -> int:
    """Domain-separated 64-bit seed disjoint from evaluation/guard seed spaces."""
    payload = f"{domain}:{int(base_seed)}:{int(index)}".encode()
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=False)


def log_uniform(rng: np.random.Generator, low: float, high: float) -> float:
    """Sample a scalar log-uniformly on ``[low, high]`` (returning ``low`` when ``high <= low``)."""
    if high <= low:
        return float(low)
    return float(math.exp(rng.uniform(math.log(low), math.log(high))))


def random_so3_np(rng: np.random.Generator, *, dtype: npt.DTypeLike = np.float64) -> np.ndarray:
    """Sample a uniform proper 3D rotation matrix ``Q`` in ``SO(3)`` (``det(Q) == +1``)."""
    a = rng.standard_normal((3, 3))
    q, r = np.linalg.qr(a)
    d = np.sign(np.diag(r))
    d[d == 0.0] = 1.0
    q = q * d[None, :]
    if np.linalg.det(q) < 0.0:
        q[:, 0] *= -1.0
    return q.astype(dtype)


def safe_masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean over elements where ``mask`` is True and ``values`` is finite (0 when empty)."""
    valid = mask & torch.isfinite(values)
    zero = torch.zeros_like(values)
    denom = valid.to(values.dtype).sum().clamp_min(1.0)
    return torch.where(valid, values, zero).sum() / denom


def sanitize_episode_grad(grad: torch.Tensor, ep_ok: torch.Tensor, node_ids: torch.Tensor) -> torch.Tensor:
    """Zero out non-finite or failed-episode node gradients."""
    node_ok = ep_ok[node_ids, None] & torch.isfinite(grad)
    return torch.where(node_ok, grad, torch.zeros_like(grad))


def step_finite_mask(
    proposal: torch.Tensor,
    proposal_grad: torch.Tensor,
    after: torch.Tensor,
    lengths: torch.Tensor,
    *,
    next_log_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-episode finiteness mask over proposal positions, gradient, energy, and optional log-scale."""
    prop_ok = segment_reduce(
        torch.isfinite(proposal.detach()).all(-1).float(), "min", lengths=lengths, unsafe=True,
    ).bool()
    grad_ok = segment_reduce(
        torch.isfinite(proposal_grad).all(-1).float(), "min", lengths=lengths, unsafe=True,
    ).bool()
    ok = torch.isfinite(after) & prop_ok & grad_ok
    if next_log_scale is not None:
        ok = ok & torch.isfinite(next_log_scale).reshape(lengths.shape[0], -1).all(dim=-1)
    return ok
