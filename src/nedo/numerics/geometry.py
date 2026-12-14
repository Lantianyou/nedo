"""Pure PyTorch FP64 triangle and segment closest-point geometry helpers."""
from __future__ import annotations

import torch


def triangle_closest_bary_f64(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    p: torch.Tensor,
) -> torch.Tensor:
    """Exact float64 barycentric coordinates ``(M, 3)`` of closest point on triangle ``(a, b, c)`` to ``p``."""
    ab = b - a
    ac = c - a
    normal = torch.linalg.cross(ab, ac, dim=-1)
    area_sq = (normal * normal).sum(dim=-1)
    safe_area = area_sq.clamp_min(1e-24)
    v = (torch.linalg.cross(p - a, ac, dim=-1) * normal).sum(dim=-1) / safe_area
    w = (torch.linalg.cross(ab, p - a, dim=-1) * normal).sum(dim=-1) / safe_area
    u = 1.0 - v - w
    interior = (area_sq > 0.0) & (u >= 0.0) & (v >= 0.0) & (w >= 0.0)

    bary = torch.stack((u, v, w), dim=-1)
    verts = torch.stack((a, b, c), dim=1)  # (M, 3, 3)
    best_d2 = ((p - a) ** 2).sum(dim=-1)
    best_bary = torch.zeros_like(bary)
    best_bary[:, 0] = 1.0
    for i in range(3):
        j = (i + 1) % 3
        vi = verts[:, i]
        vj = verts[:, j]
        edge = vj - vi
        l2 = (edge * edge).sum(dim=-1)
        t = ((p - vi) * edge).sum(dim=-1) / l2.clamp_min(1e-24)
        t = torch.where(l2 > 0.0, t.clamp(0.0, 1.0), torch.zeros_like(t))
        pt = vi + t[:, None] * edge
        d2 = ((p - pt) ** 2).sum(dim=-1)
        better = d2 < best_d2
        best_d2 = torch.where(better, d2, best_d2)
        cand = torch.zeros_like(bary)
        cand[:, i] = 1.0 - t
        cand[:, j] = t
        best_bary = torch.where(better[:, None], cand, best_bary)
    return torch.where(interior[:, None], bary, best_bary)


def segment_closest_params_f64(
    a0: torch.Tensor,
    a1: torch.Tensor,
    b0: torch.Tensor,
    b1: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized float64 exact closest-point parameters ``(s, t)`` on segments ``[a0, a1]`` and ``[b0, b1]``.

    Evaluates all 4 boundary segment-endpoint projections plus the interior skew-line solution
    so parallel, coplanar, and staggered edge pairs remain strictly continuous with zero ``1/D`` jump.
    """
    u = a1 - a0
    v = b1 - b0
    w = a0 - b0
    a = (u * u).sum(dim=-1)
    b = (u * v).sum(dim=-1)
    c = (v * v).sum(dim=-1)
    d = (u * w).sum(dim=-1)
    e = (v * w).sum(dim=-1)
    D = a * c - b * b

    safe_a = a.clamp_min(1e-24)
    safe_c = c.clamp_min(1e-24)
    zero = torch.zeros_like(a)
    one = torch.ones_like(a)

    def _dist2(s_c: torch.Tensor, t_c: torch.Tensor) -> torch.Tensor:
        diff = w + s_c[:, None] * u - t_c[:, None] * v
        return (diff * diff).sum(dim=-1)

    # 4 boundary faces of [0, 1]^2 (exact for all parallel / staggered / endpoint cases)
    t1 = torch.where(c > 0.0, (e / safe_c).clamp(0.0, 1.0), zero)
    s_best, t_best = zero, t1
    d2_best = _dist2(s_best, t_best)

    t2 = torch.where(c > 0.0, ((e + b) / safe_c).clamp(0.0, 1.0), zero)
    d2_2 = _dist2(one, t2)
    m2 = d2_2 < d2_best
    s_best = torch.where(m2, one, s_best)
    t_best = torch.where(m2, t2, t_best)
    d2_best = torch.where(m2, d2_2, d2_best)

    s3 = torch.where(a > 0.0, (-d / safe_a).clamp(0.0, 1.0), zero)
    d2_3 = _dist2(s3, zero)
    m3 = d2_3 < d2_best
    s_best = torch.where(m3, s3, s_best)
    t_best = torch.where(m3, zero, t_best)
    d2_best = torch.where(m3, d2_3, d2_best)

    s4 = torch.where(a > 0.0, ((b - d) / safe_a).clamp(0.0, 1.0), zero)
    d2_4 = _dist2(s4, one)
    m4 = d2_4 < d2_best
    s_best = torch.where(m4, s4, s_best)
    t_best = torch.where(m4, one, t_best)
    d2_best = torch.where(m4, d2_4, d2_best)

    # Interior skew-line minimum (strictly inside (0, 1)^2 and non-parallel)
    non_par = D > 1e-18 * (a * c).clamp_min(1e-24)
    safe_D = torch.where(non_par, D, one)
    s0 = (b * e - c * d) / safe_D
    t0 = (a * e - b * d) / safe_D
    valid0 = non_par & (s0 > 0.0) & (s0 < 1.0) & (t0 > 0.0) & (t0 < 1.0)
    s0_safe = torch.where(valid0, s0, s_best)
    t0_safe = torch.where(valid0, t0, t_best)
    d2_0 = _dist2(s0_safe, t0_safe)
    m0 = valid0 & (d2_0 < d2_best)
    sc = torch.where(m0, s0_safe, s_best)
    tc = torch.where(m0, t0_safe, t_best)
    return sc, tc


__all__ = ["segment_closest_params_f64", "triangle_closest_bary_f64"]
