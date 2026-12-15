"""One definition of relative convergence. Frames, scenes and runs are different units."""

from __future__ import annotations

import math
import statistics

METRIC = "frame-geomean-relative-gradient-default-k-v1"
NOISE = 0.0523


def geometric(values) -> float:
    """No clipping, no survivor filter. A zero norm needs separate inspection."""
    values = list(values)
    if not values or any(not math.isfinite(x) or x < 0 for x in values):
        raise ValueError("empty or invalid geometric mean")
    return 0.0 if min(values) == 0 else statistics.geometric_mean(values)


def diagnostic_mean(values) -> float:
    try:
        return geometric(values)
    except ValueError:
        return math.nan


def probe_stats(probes, k):
    rows = [p["by_k"][str(k)] for p in probes]
    norms = [v["grad_norm"] for v in rows]
    return {
        "mean_abs_gk": statistics.fmean(norms),
        "worst_abs_gk": max(norms),
        "mean_relative_gk": statistics.fmean(v["rel_grad"] for v in rows),
        "mean_ek": statistics.fmean(v["energy"] for v in rows),
        "energy_increases": sum(not v["endpoint_nonincrease"] for v in rows),
        "stationary_starts": sum(v["stationary_start"] for v in rows),
    }


def score(records: dict) -> dict:
    """All fixed frames have equal weight. Always retain tail and per-scene information."""
    from research.official_lopt.protocol import COLD_SCENES, SCENES, cold_checks

    if set(records) != set(COLD_SCENES):
        raise ValueError("cold suite must cover every predeclared scene exactly once")
    groups = {"all": [], "cloth": [], "tet": []}
    scenes = {}
    for name in COLD_SCENES:
        data = records[name]
        cold_checks(name, data)
        spec = SCENES[name]
        k = str(spec["iterations"])
        pairs = [(a["by_k"][k], b["by_k"][k]) for a, b in zip(data["release"], data["candidate"], strict=True)]
        groups["all"].extend(pairs)
        groups[spec["family"]].extend(pairs)
        scenes[name] = _paired(pairs)
    return {"metric": METRIC, "groups": {label: _paired(pairs) for label, pairs in groups.items()}, "scenes": scenes}


def _paired(pairs):
    row = {"frames": len(pairs)}
    for i, side in enumerate(("release", "candidate")):
        v = [pair[i] for pair in pairs]
        row[side] = {
            "gm_relative": geometric(p["rel_grad"] for p in v),
            "gm_abs": geometric(p["grad_norm"] for p in v),
            "worst_abs": max(p["grad_norm"] for p in v),
            "energy_increases": sum(not p["endpoint_nonincrease"] for p in v),
            "stationary_starts": sum(p["stationary_start"] for p in v),
        }
    # Ratios are undefined at zero and meaningless for stationary starts. Never silently
    # drop those observations or floor a large improvement into existence.
    for metric in ("gm_relative", "gm_abs"):
        a, b = (row[role][metric] for role in ("release", "candidate"))
        row[metric + "_ratio"] = (
            b / a if min(a, b) > 0 and not any(row[s]["stationary_starts"] for s in ("release", "candidate")) else None
        )
    return row
