"""Predeclared conservative screening of a complete repeated checkpoint comparison."""

from __future__ import annotations

from research.official_lopt.metrics import METRIC, NOISE
from research.official_lopt.protocol import COLD_SCENES, SCENES, passes_edges

ROLES = ("release", "candidate")
MIN_REPEATS = 3


def screen(trials, *, control):
    """Runs are the repeat unit. Never pool correlated frames to manufacture confidence."""
    if len(trials) < MIN_REPEATS:
        raise ValueError("insufficient independent executions")
    safety, instability, regression, undefined = [], [], [], []
    for i, trial in enumerate(trials):
        if trial["score"]["metric"] != METRIC or set(trial["native"]) != set(SCENES):
            raise ValueError("unexpected trial coverage")
        for name, pair in trial["native"].items():
            for role in ROLES:
                m = pair[role]
                if not passes_edges(m):
                    safety.append([i, name, role, "edge_limit"])
                for k in ("vt_dropped_last_query", "ee_dropped_last_query", "inverted_fraction"):
                    if m.get(k, 0) > 0:
                        safety.append([i, name, role, k])
    for name in SCENES:
        for key in trials[0]["native"][name]["release"]:
            # The worst observed native tail is retained even if it subsequently recovered.
            peaks = {role: max(t["native"][name][role][key] for t in trials) for role in ROLES}
            if key == "edge_max":
                values = {role: [t["native"][name][role][key] for t in trials] for role in ROLES}
                series = {"control": values["release"] + values["candidate"]} if control else values
                for role, v in series.items():
                    if max(v) > (1 + NOISE) * min(v):
                        instability.append([name, role, key, min(v), max(v)])
            if not control and peaks["candidate"] > peaks["release"]:
                regression.append([name, "native", key, peaks])
    for name in COLD_SCENES:
        rows = [t["score"]["scenes"][name] for t in trials]
        for role in ROLES:
            if any(r[role]["stationary_starts"] or not r[role]["gm_relative"] for r in rows):
                undefined.append([name, role])
        for key in ("gm_relative", "gm_abs", "worst_abs", "energy_increases"):
            values = {role: [r[role][key] for r in rows] for role in ROLES}
            if key in ("gm_relative", "gm_abs"):
                series = {"control": values["release"] + values["candidate"]} if control else values
                for role, v in series.items():
                    if min(v) > 0 and max(v) > (1 + NOISE) * min(v):
                        instability.append([name, role, key, min(v), max(v)])
            if not control and any(a > b for a, b in zip(values["candidate"], values["release"], strict=True)):
                regression.append([name, "cold", key, values])
    totals = [t["score"]["groups"]["all"] for t in trials]
    # Worst candidate vs best reference, even when run ordering happens to favor the candidate.
    ratio = (
        None
        if undefined
        else max(t["candidate"]["gm_relative"] for t in totals) / min(t["release"]["gm_relative"] for t in totals)
    )
    if safety:
        verdict = "unsafe"
    elif undefined:
        verdict = "undefined"
    elif instability:
        verdict = "unstable"
    elif control:
        verdict = "control_only"
    elif regression:
        verdict = "regression"
    elif ratio is None or ratio >= 1 - NOISE:
        verdict = "inconclusive"
    else:
        verdict = "eligible_for_review"
    return dict(
        verdict=verdict,
        promotion="not_assessed",
        scope="fixed_checkpoint",
        metric=METRIC,
        safety=safety,
        instability=instability,
        regression=regression,
        undefined=undefined,
        worst_case_ratio=ratio,
        noise=NOISE,
        control=control,
    )
