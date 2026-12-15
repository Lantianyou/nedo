"""Validate the disjoint-seed experiment, including each of 48 complete beam trajectories."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import fmean, median
from statistics import geometric_mean as gm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from research.official_lopt import protocol
from research.official_lopt.step_study.analyze import BEAMS, KEYS, W, divide, dump, read
from research.official_lopt.step_study.history_readout import interval, launches, summary

ARMS = ("base", "loose", "strict", "repeat")
CONFIG = read(HERE / "confirm_weights.json")
SHORT = set(CONFIG["short"])


STAGED = ("base", "terminal", "both", "repeat")
SPARSE = read(HERE / "sparse.json")


def verify(folder, staged=False):
    assert len(SPARSE) == 9 and not (set(SPARSE) & (KEYS | SHORT))
    assert len(SHORT) == 18 and not (SHORT & KEYS)
    assert read(folder.parent / "raw/summary.json")["job"] == CONFIG["fit_job"]
    heads = [read(folder.parent / "raw" / key / "fit.json")["learned"] for key in KEYS]
    assert CONFIG["affine"] == [[fmean(h[i][j] for h in heads) for j in range(3)] for i in range(2)]
    cold, live = [], []
    weights = W["weights"] | CONFIG["short"]
    if staged:
        weights.update(SPARSE)
        params = read(HERE / "staged_weights.json")
        expected_head = [x[:] for x in CONFIG["affine"]]
        expected_head[0][2] -= 8
        assert params["history"] == expected_head
    manifest = "staged.json" if staged else "confirm.json"
    for point, _, audit, rows in launches(folder / "raw", manifest, weights):
        part = point["args"][3]
        assert audit["part"] == part
        required = {
            "run.py",
            "history.py",
            "history_eval.py",
            "confirm.py",
            "confirm_weights.json",
        }
        required.update(
            {
                "terminal.py",
                "staged.py",
                "staged_eval.py",
                "staged_weights.json",
                "STAGED.md",
                "sparse.json",
                "weights.json",
            }
            if staged
            else {"CONFIRM.md"}
        )
        assert set(audit["files"]) == required
        for x in rows:
            scene = x["scene"]
            k = protocol.SCENES[scene]["iterations"]
            assert x["g0"] > 0
            if part in ("mass", "stiffness"):
                assert x["ratio"] == 100 and scene == BEAMS[part == "stiffness"]
                assert x["k"] == k and x["g"] > 0 and x["solve_ms"] > 0
                assert x["a"] == x["b"] == 1 and x["inverted"] >= 0
                assert (x["min_vol"] <= 0) == (x["inverted"] > 0)
                assert ("ref_mm" in x) == (x["frame"] in protocol.frame_ids(240))
                live.append(x)
            else:
                assert x["g0"] > 1e-12
                assert (x["key"] in SHORT) == (part == "short")
                arms = ARMS if part == "short" else (*ARMS, "minus4", "minus12")
                if staged:
                    assert (x["key"] in SPARSE) == (part == "sparse")
                    arms = (*STAGED, "cold", "constant")
                assert set(x["arms"]) == set(arms)
                assert all(y["k"] == k and y["g"] > 0 for y in x["arms"].values())
                cold.append(x)
    expected = {
        (key, scene, f, r)
        for key in weights
        for scene in protocol.COLD_SCENES
        for f in protocol.frame_ids(protocol.SCENES[scene]["total_steps"])
        for r in ([100, 200, 500] if key in KEYS and scene in BEAMS else [100])
    }
    assert (
        len(cold) == len(expected) == (3888 if staged else 2880)
        and {(x["key"], x["scene"], x["frame"], x["ratio"]) for x in cold} == expected
    )
    expected = {
        (key, scene, f, arm)
        for key in KEYS
        for scene in BEAMS
        for f in range(240)
        for arm in (STAGED if staged else ARMS)
    }
    assert (
        len(live) == len(expected) == 11520 and {(x["key"], x["scene"], x["frame"], x["arm"]) for x in live} == expected
    )
    return cold, live


def analyze_cold(cold, folder, staged=False):
    scores, seeds = [], []
    for part, keys, ratio in [
        *([("sparse", set(SPARSE), 100)] if staged else []),
        ("short", SHORT, 100),
        ("development", KEYS, 100),
        ("200", KEYS, 200),
        ("500", KEYS, 500),
    ]:
        rows = [x for x in cold if x["key"] in keys and x["ratio"] == ratio]
        groups = {"all": rows, **divide(rows, lambda x: x["scene"])}
        if ratio == 100:
            groups["transfer"] = [x for x in rows if x["scene"] not in BEAMS]
            groups["without_flat"] = [x for x in rows if x["scene"] != "teapot-flat"]
        for group, items in groups.items():
            for arm in rows[0]["arms"]:
                scores.append(dict(part=part, group=group, **summary(items, arm)))
                for key, per_seed in divide(items, lambda x: x["key"]).items():
                    seeds.append(dict(part=part, group=group, key=key, **summary(per_seed, arm)))
    dump(folder / "cold.csv", scores)
    dump(folder / "seeds.csv", seeds)
    return scores


def analyze_live(live, folder, staged=False):
    trajectories = []
    for (key, scene, arm), rows in divide(live, lambda x: (x["key"], x["scene"], x["arm"])).items():
        trajectories.append(
            dict(
                key=key,
                scene=scene,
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
    dump(folder / "trajectories.csv", trajectories)
    result = []
    for scene in BEAMS:
        base = {x["key"]: x for x in trajectories if x["scene"] == scene and x["arm"] == "base"}
        for arm in STAGED if staged else ARMS:
            rows = [x for x in trajectories if x["scene"] == scene and x["arm"] == arm]
            ratios = [x["g"] / base[x["key"]]["g"] for x in rows]
            result.append(
                dict(
                    scene=scene,
                    arm=arm,
                    ratio=gm(ratios),
                    **interval(ratios),
                    wins=sum(y < 1 for y in ratios),
                    g=gm(x["g"] for x in rows),
                    peak=max(x["peak"] for x in rows),
                    time_ratio=gm(x["ms"] / base[x["key"]]["ms"] for x in rows),
                    ms=median(x["ms"] for x in rows),
                    ref_mm=max(x["ref_mm"] for x in rows),
                    edge=max(x["edge"] for x in rows),
                    bad=max(x["bad"] for x in rows),
                    inverted=sum(x["inverted"] for x in rows),
                )
            )
    dump(folder / "rollout.csv", result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--staged", action="store_true")
    args = parser.parse_args()
    folder = args.folder
    cold, live = verify(folder, args.staged)
    scores = analyze_cold(cold, folder, args.staged)
    trajectories = analyze_live(live, folder, args.staged)
    (folder / "results.json").write_text(
        json.dumps(dict(scores=scores, live=trajectories), indent=2, allow_nan=False) + "\n"
    )
    for r in scores:
        if r["arm"] == ("both" if args.staged else "strict") or r["group"] == "all":
            print(
                r["part"],
                r["group"],
                r["arm"],
                *(round(r[k], 4) for k in ("ratio", "lower", "upper", "wins", "rises", "energy")),
            )
    print(*trajectories, sep="\n")


if __name__ == "__main__":
    main()
