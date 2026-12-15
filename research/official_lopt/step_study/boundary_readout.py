"""Check the final paired grid and aggregate run repeats within each training seed."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import geometric_mean as gm
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from research.official_lopt import protocol
from research.official_lopt.step_study.analyze import BEAMS, KEYS, W, divide, dump
from research.official_lopt.step_study.confirm_readout import CONFIG, SHORT, SPARSE, analyze_cold
from research.official_lopt.step_study.history_readout import interval, launches

ARMS = ("base", "both")


def verify(folder):
    weights = W["weights"] | CONFIG["short"] | SPARSE
    assert len(weights) == 33 and len(KEYS) == 6 and len(SHORT) == 18
    cold, live = [], []
    for point, _, audit, rows in launches(folder / "raw", "boundary.json", weights):
        part = point["args"][3]
        assert audit["part"] == part
        assert set(audit["files"]) == {
            "run.py",
            "history.py",
            "history_eval.py",
            "confirm.py",
            "terminal.py",
            "staged.py",
            "staged_eval.py",
            "staged_weights.json",
            "boundary.py",
            "boundary_eval.py",
            "BOUNDARY.md",
            "sparse.json",
            "confirm_weights.json",
            "weights.json",
        }
        for x in rows:
            scene = x["scene"]
            k = protocol.SCENES[scene]["iterations"]
            assert x["g0"] > 0
            if part in ("mass", "stiffness"):
                assert x["ratio"] == 100 and scene == BEAMS[part == "stiffness"]
                assert x["repeat"] == int(point["args"][5])
                assert x["k"] == k and x["g"] > 0 and x["solve_ms"] > 0
                assert x["a"] == x["b"] == 1 and x["inverted"] >= 0
                assert (x["min_vol"] <= 0) == (x["inverted"] > 0)
                assert ("ref_mm" in x) == (x["frame"] in protocol.frame_ids(240))
                live.append(x)
            else:
                assert x["repeat"] is None and x["g0"] > 1e-12
                assert (x["key"] in SHORT) == (part == "short")
                assert (x["key"] in SPARSE) == (part == "sparse")
                frames = protocol.frame_ids(protocol.SCENES[scene]["total_steps"])
                assert tuple(x["arms"]) == ARMS[:: (-1 if frames.index(x["frame"]) % 2 else 1)]
                assert all(y["k"] == k and y["g"] > 0 for y in x["arms"].values())
                cold.append(x)
        if part in ("mass", "stiffness"):
            order = ARMS[:: (-1 if int(point["args"][5]) % 2 else 1)]
            assert [(x["arm"], x["frame"]) for x in rows] == [(arm, i) for arm in order for i in range(240)]
    expected = {
        (key, scene, f, r)
        for key in weights
        for scene in protocol.COLD_SCENES
        for f in protocol.frame_ids(protocol.SCENES[scene]["total_steps"])
        for r in ([100, 200, 500] if key in KEYS and scene in BEAMS else [100])
    }
    assert (
        len(cold) == len(expected) == 3888
        and {(x["key"], x["scene"], x["frame"], x["ratio"]) for x in cold} == expected
    )
    expected = {
        (key, scene, r, f, arm) for key in KEYS for scene in BEAMS for r in range(4) for f in range(240) for arm in ARMS
    }
    assert (
        len(live) == len(expected) == 23040
        and {(x["key"], x["scene"], x["repeat"], x["frame"], x["arm"]) for x in live} == expected
    )
    return cold, live


def summarize_live(live, folder):
    traces = []
    for (scene, key, r, arm), rows in divide(live, lambda x: (x["scene"], x["key"], x["repeat"], x["arm"])).items():
        traces.append(
            dict(
                scene=scene,
                key=key,
                repeat=r,
                arm=arm,
                g=gm(x["g"] for x in rows),
                peak=max(x["g"] for x in rows),
                ms=median(x["solve_ms"] for x in rows if x["frame"] >= 10),
                ref_mm=max(x["ref_mm"] for x in rows if "ref_mm" in x),
                edge=max(x["edge"] for x in rows),
                bad=max(x["bad"] for x in rows),
                inverted=sum(x["inverted"] > 0 for x in rows),
                vmax=max(x["vmax"] for x in rows),
            )
        )
    dump(folder / "trajectories.csv", traces)
    pairs, scores = [], []
    for scene, rows in divide(traces, lambda x: x["scene"]).items():
        for key, group in divide(rows, lambda x: x["key"]).items():
            base, candidate = ([x for x in group if x["arm"] == arm] for arm in ARMS)
            ratios = [q["g"] / b["g"] for b, q in zip(base, candidate, strict=True)]
            assert [x["repeat"] for x in base] == [x["repeat"] for x in candidate] == list(range(4))
            pairs.append(
                dict(
                    scene=scene,
                    key=key,
                    ratio=gm(ratios),
                    wins=sum(y < 1 for y in ratios),
                    **{f"r{i}": v for i, v in enumerate(ratios)},
                )
            )
        vals = [x["ratio"] for x in pairs if x["scene"] == scene]
        for arm in ARMS:
            ratios = vals if arm == "both" else [1.0] * 6
            chosen = [x for x in rows if x["arm"] == arm]
            scores.append(
                dict(
                    scene=scene,
                    arm=arm,
                    ratio=gm(ratios),
                    **interval(ratios),
                    wins=sum(y < 1 for y in ratios),
                    g=gm(x["g"] for x in chosen),
                    peak=max(x["peak"] for x in chosen),
                    ms=median(x["ms"] for x in chosen),
                    ref_mm=max(x["ref_mm"] for x in chosen),
                    edge=max(x["edge"] for x in chosen),
                    bad=max(x["bad"] for x in chosen),
                    inverted=sum(x["inverted"] for x in chosen),
                )
            )
    dump(folder / "paired_live.csv", pairs)
    dump(folder / "rollout.csv", scores)
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    cold, live = verify(folder)
    scores = analyze_cold(cold, folder, staged=True)
    trajectories = summarize_live(live, folder)
    decisions = {}
    for part in ("development", "short", "sparse"):
        candidate = {x["group"]: x for x in scores if x["part"] == part and x["arm"] == "both"}
        decisions[part] = bool(
            candidate["all"]["ratio"] <= 0.95
            and candidate["all"]["upper"] < 1
            and all(candidate[scene]["ratio"] < 1 for scene in BEAMS)
            and all(candidate[scene]["ratio"] <= 1.10 for scene in protocol.COLD_SCENES)
        )
    decisions["live"] = all(
        x["ratio"] <= 1 and x["edge"] <= 50 and x["bad"] <= 0.05 and not x["inverted"] for x in trajectories
    )
    result = dict(diagnostic_only=True, scores=scores, live=trajectories, gates=decisions)
    (folder / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for x in scores:
        if x["arm"] == "both" and x["group"] in ("all", "without_flat", *BEAMS, "jump", "teapot-random"):
            print(
                x["part"], x["group"], *(round(x[k], 4) for k in ("ratio", "lower", "upper", "wins", "rises", "energy"))
            )
    print(*trajectories, decisions, sep="\n")


if __name__ == "__main__":
    main()
