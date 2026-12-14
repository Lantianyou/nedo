"""Pure-stdlib and NumPy sampling helpers for procedural multi-physics curricula."""
from __future__ import annotations

import hashlib
import math

import numpy as np
import numpy.typing as npt

__all__ = [
    "derive_domain_seed",
    "log_uniform",
    "random_so3_np",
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
