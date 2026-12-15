"""Numerical comparisons for the release perturbation probe. No solver or scoring code."""

from __future__ import annotations

import numpy as np
from research.official_lopt.protocol import passes_edges


def shift_ulps(values, original_ids, pinned, *, ulps, seed, vertex=None):
    """Walk the FP32 lattice. Reuse the same signs in original mesh order at every amplitude."""
    if not 0 <= ulps <= 1024 or values.dtype != np.float32 or not np.isfinite(values).all():
        raise ValueError("expected finite FP32 values and 0..1024 ULPs")
    if values.shape != (len(original_ids), 3) or pinned.shape != original_ids.shape or pinned.dtype != np.bool_:
        raise ValueError("unexpected vertex layout")
    free = ~pinned
    if vertex is not None:
        free = free & (original_ids == vertex)
    if not free.any():
        raise ValueError("no free vertex selected")
    signs = np.random.default_rng(seed).integers(0, 2, size=values.shape, dtype=np.uint8)
    target = np.where(signs[original_ids], np.float32(np.inf), np.float32(-np.inf))
    result = values.copy()
    with np.errstate(under="ignore", over="raise"):
        for _ in range(ulps):
            np.nextafter(result, target, out=result, where=free[:, None])
    return result


def difference(before, after, original_ids=None):
    """RMS of per-vertex Euclidean norms, including unchanged vertices. Preserve tiny FP32 inputs."""
    if before.shape != after.shape or before.dtype != np.float32 or after.dtype != before.dtype:
        raise ValueError("incompatible FP32 tensors")
    delta = after.astype(np.float64) - before
    if not np.isfinite(delta).all():
        raise ValueError("nonfinite observation")
    squared = np.square(delta.reshape(-1, 3)).sum(axis=1)
    idx = int(squared.argmax())
    changed = int(np.count_nonzero(squared))
    return dict(
        changed_components=int(np.count_nonzero(delta)),
        changed_vertices=changed,
        max_vertex=int(original_ids[idx]) if changed and original_ids is not None else None,
        max_norm=float(np.sqrt(squared[idx])),
        rms=float(np.sqrt(squared.mean())),
    )


def summarize(frames, iterations, *, steps, inject_step, count, scale):
    if [r["step"] for r in frames] != list(range(1, steps + 1)) or [
        (r["step"], r["iteration"]) for r in iterations
    ] != [(inject_step + 1, i) for i in range(1, count + 1)]:
        raise ValueError("missing, duplicate or misplaced observation")
    response = frames[inject_step:]
    peak = max(response, key=lambda row: row["positions"]["max_norm"])
    last = response[-1]["positions"]
    worst = max(frames, key=lambda row: row["bad_edge_fraction"])

    def first_change(key):
        return next((r["iteration"] for r in iterations if r[key]["changed_vertices"]), None)

    return dict(
        first_gradient_iteration=first_change("gradient"),
        first_update_iteration=first_change("update"),
        first_position_iteration=first_change("positions"),
        first_position_step=next((r["step"] for r in response if r["positions"]["changed_vertices"]), None),
        peak_step=peak["step"] if peak["positions"]["max_norm"] else None,
        peak_vertex=peak["positions"]["max_vertex"],
        peak_mm=1000 * peak["positions"]["max_norm"],
        final_mm=1000 * last["max_norm"],
        final_rms_mm=1000 * last["rms"],
        final_rms_gain=last["rms"] / scale if scale else None,
        peak_bad_edge_fraction=worst["bad_edge_fraction"],
        peak_bad_edge_step=worst["step"] if worst["bad_edge_fraction"] else None,
        peak_edge_ratio=max(row["edge_max"] for row in frames),
        first_edge_limit=next((r["step"] for r in frames if not passes_edges(r)), None),
    )
