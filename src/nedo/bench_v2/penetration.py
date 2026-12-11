"""Exact geometric penetration and continuous tunneling detectors for NeDO V2 bench.

Used both for the hard `init_penetrations == 0` assertion on every IPC scene and for
zero-penetration / zero-tunneling verification in Protocol B and Reference Certification.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class PenetrationReport:
    body_penetrations: int        # Vertices strictly inside rigid boxes / behind rigid contact planes
    self_intersections: int       # Non-adjacent triangle-triangle intersections or collapsed VT/EE contacts
    tunneling_events: int         # Continuous plane-crossing or codim-2 edge-edge crossing flips across a step
    min_clearance_m: float        # Minimum positive clearance observed (<= 0 indicates penetration)

    @property
    def total_violations(self) -> int:
        return self.body_penetrations + self.self_intersections + self.tunneling_events


def rigid_box_signed_distance(
    points: np.ndarray,
    box_min: np.ndarray,
    box_max: np.ndarray,
) -> np.ndarray:
    """Exact signed distance from points (N, 3) to an axis-aligned box [box_min, box_max].

    Positive outside, negative strictly inside the box.
    """
    center = 0.5 * (box_min + box_max)
    half = 0.5 * (box_max - box_min)
    q = np.abs(points - center[None, :]) - half[None, :]
    outside = np.linalg.norm(np.maximum(q, 0.0), axis=-1)
    inside = np.minimum(np.max(q, axis=-1), 0.0)
    return outside + inside


def count_box_penetrations(
    points: torch.Tensor,
    boxes: list[tuple[np.ndarray, np.ndarray]],
    *,
    eps: float = 1e-7,
) -> tuple[int, float]:
    """Count vertices strictly penetrating any axis-aligned rigid box collider."""
    if not boxes or points.numel() == 0:
        return 0, float("inf")
    pts = points.detach().cpu().numpy().astype(np.float64)
    min_sd = float("inf")
    penetrating = np.zeros(len(pts), dtype=bool)
    for bmin, bmax in boxes:
        sd = rigid_box_signed_distance(pts, np.asarray(bmin, dtype=np.float64), np.asarray(bmax, dtype=np.float64))
        min_sd = min(min_sd, float(sd.min()))
        penetrating |= sd < -eps
    return int(penetrating.sum()), min_sd


def count_slab_tunneling(
    x_prev: torch.Tensor,
    x_curr: torch.Tensor,
    slabs_prev: list[tuple[int, float, float]],  # (axis, plane_coord, normal_sign: +1 means valid region coord >= plane)
    slabs_curr: list[tuple[int, float, float]],
    *,
    eps: float = 1e-7,
) -> int:
    """Detect vertices that crossed from the valid side of a rigid half-space/plate to the forbidden side."""
    if not slabs_prev or not slabs_curr or x_prev.numel() == 0:
        return 0
    p0 = x_prev.detach().cpu().numpy().astype(np.float64)
    p1 = x_curr.detach().cpu().numpy().astype(np.float64)
    events = 0
    for (ax0, c0, s0), (ax1, c1, s1) in zip(slabs_prev, slabs_curr):
        assert ax0 == ax1 and s0 == s1
        sd0 = s0 * (p0[:, ax0] - c0)
        sd1 = s1 * (p1[:, ax1] - c1)
        # Vertex started on valid side (>= -eps) and ended strictly behind plane (< -eps)
        events += int(((sd0 >= -eps) & (sd1 < -eps)).sum())
    return events


def segment_segment_distance_sq_np(
    a0: np.ndarray,
    a1: np.ndarray,
    b0: np.ndarray,
    b1: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact vectorized closest parameters (s, t) and squared distance between segment pairs (M, 3)."""
    u = a1 - a0
    v = b1 - b0
    w = a0 - b0
    a = np.einsum("ij,ij->i", u, u)
    b = np.einsum("ij,ij->i", u, v)
    c = np.einsum("ij,ij->i", v, v)
    d = np.einsum("ij,ij->i", u, w)
    e = np.einsum("ij,ij->i", v, w)
    D = a * c - b * b

    eps = 1e-14
    sN = np.where(D < eps, 0.0, b * e - c * d)
    sD = np.where(D < eps, 1.0, D)
    tN = np.where(D < eps, e, a * e - b * d)
    tD = np.where(D < eps, c, D)

    # Clamp s < 0
    neg_s = sN < 0.0
    sN = np.where(neg_s, 0.0, sN)
    tN = np.where(neg_s, e, tN)
    tD = np.where(neg_s, c, tD)

    # Clamp s > sD
    gt_s = sN > sD
    sN = np.where(gt_s, sD, sN)
    tN = np.where(gt_s, e + b, tN)
    tD = np.where(gt_s, c, tD)

    # Clamp t < 0
    neg_t = tN < 0.0
    tN = np.where(neg_t, 0.0, tN)
    sN = np.where(neg_t & (-d < 0.0), 0.0, np.where(neg_t & (-d > a), sD, np.where(neg_t, -d, sN)))
    sD = np.where(neg_t & (~((-d < 0.0) | (-d > a))), a, sD)

    # Clamp t > tD
    gt_t = tN > tD
    tN = np.where(gt_t, tD, tN)
    val = -d + b
    sN = np.where(gt_t & (val < 0.0), 0.0, np.where(gt_t & (val > a), sD, np.where(gt_t, val, sN)))
    sD = np.where(gt_t & (~((val < 0.0) | (val > a))), a, sD)

    sc = np.where(np.abs(sD) < eps, 0.0, np.clip(sN / np.where(np.abs(sD) < eps, 1.0, sD), 0.0, 1.0))
    tc = np.where(np.abs(tD) < eps, 0.0, np.clip(tN / np.where(np.abs(tD) < eps, 1.0, tD), 0.0, 1.0))
    diff = w + sc[:, None] * u - tc[:, None] * v
    dist2 = np.einsum("ij,ij->i", diff, diff)
    return sc, tc, dist2


def count_rod_cross_tunneling(
    x_prev: torch.Tensor,
    x_curr: torch.Tensor,
    edges_a: torch.Tensor,
    edges_b: torch.Tensor,
    *,
    eps: float = 1e-9,
) -> tuple[int, float]:
    """Exact codim-2 continuous edge-edge crossing detector between two disjoint edge sets.

    Checks:
      1. Minimum segment-segment distance at `x_curr` across all cross pairs `(e_a, e_b)`.
      2. Exact cubic-root CCD / signed-volume flip check: for every pair `(a0, a1)` and `(b0, b1)`,
         if the oriented tetrahedron volume `V(t) = det(a1-a0, b0-a0, b1-a0)` changes sign between
         `t=0` and `t=1`, we solve `V(t) = 0` on `[0, 1]` and check whether the coplanar segments
         actually intersect at the crossing root `t*`!
    """
    p0 = x_prev.detach().cpu().numpy().astype(np.float64)
    p1 = x_curr.detach().cpu().numpy().astype(np.float64)
    ea = edges_a.detach().cpu().numpy().astype(np.int64)
    eb = edges_b.detach().cpu().numpy().astype(np.int64)
    if len(ea) == 0 or len(eb) == 0:
        return 0, float("inf")

    ia = np.repeat(np.arange(len(ea)), len(eb))
    ib = np.tile(np.arange(len(eb)), len(ea))
    a0_1, a1_1 = p1[ea[ia, 0]], p1[ea[ia, 1]]
    b0_1, b1_1 = p1[eb[ib, 0]], p1[eb[ib, 1]]
    _, _, dist2 = segment_segment_distance_sq_np(a0_1, a1_1, b0_1, b1_1)
    min_dist = float(np.sqrt(max(0.0, float(dist2.min()))))

    a0_0, a1_0 = p0[ea[ia, 0]], p0[ea[ia, 1]]
    b0_0, b1_0 = p0[eb[ib, 0]], p0[eb[ib, 1]]

    def _orient_vol(u0, u1, v0, v1):
        return np.einsum("ij,ij->i", np.cross(u1 - u0, v0 - u0), v1 - u0)

    vol0 = _orient_vol(a0_0, a1_0, b0_0, b1_0)
    vol1 = _orient_vol(a0_1, a1_1, b0_1, b1_1)
    # Candidate pairs whose signed orientation flipped or hit zero
    cand = np.nonzero((vol0 * vol1 <= 0.0) & ((np.abs(vol0) > eps) | (np.abs(vol1) > eps)))[0]
    tunneling = 0
    for idx in cand:
        # Bisect t in [0, 1] for coplanarity root V(t) = 0, then test exact segment-segment distance at t*
        lo, hi = 0.0, 1.0
        v_lo = float(vol0[idx])
        for _ in range(28):
            mid = 0.5 * (lo + hi)
            am0 = (1.0 - mid) * a0_0[idx] + mid * a0_1[idx]
            am1 = (1.0 - mid) * a1_0[idx] + mid * a1_1[idx]
            bm0 = (1.0 - mid) * b0_0[idx] + mid * b0_1[idx]
            bm1 = (1.0 - mid) * b1_0[idx] + mid * b1_1[idx]
            vm = float(np.dot(np.cross(am1 - am0, bm0 - am0), bm1 - am0))
            if v_lo * vm <= 0.0:
                hi = mid
            else:
                lo = mid
                v_lo = vm
        t_star = 0.5 * (lo + hi)
        am0 = (1.0 - t_star) * a0_0[idx] + t_star * a0_1[idx]
        am1 = (1.0 - t_star) * a1_0[idx] + t_star * a1_1[idx]
        bm0 = (1.0 - t_star) * b0_0[idx] + t_star * b0_1[idx]
        bm1 = (1.0 - t_star) * b1_0[idx] + t_star * b1_1[idx]
        _, _, d2 = segment_segment_distance_sq_np(am0[None], am1[None], bm0[None], bm1[None])
        if float(d2[0]) < 1e-10:
            tunneling += 1

    return tunneling, min_dist


def count_layer_order_inversions(
    x: torch.Tensor,
    layer_slices: list[slice],
    axis: int = 1,
    *,
    eps: float = 1e-6,
) -> tuple[int, float]:
    """For stacked horizontal cloth sheets (e.g. cnt_bilateral_pinch), detect any inter-layer crossing.

    Also computes the exact minimum vertical gap between adjacent layers at matching grid nodes.
    """
    if len(layer_slices) < 2:
        return 0, float("inf")
    pts = x.detach().cpu().numpy().astype(np.float64)
    inversions = 0
    min_gap = float("inf")
    for k in range(len(layer_slices) - 1):
        y_lo = pts[layer_slices[k], axis]
        y_hi = pts[layer_slices[k + 1], axis]
        if len(y_lo) == len(y_hi):
            gap = y_hi - y_lo
            min_gap = min(min_gap, float(gap.min()))
            inversions += int((gap <= eps).sum())
    return inversions, min_gap
