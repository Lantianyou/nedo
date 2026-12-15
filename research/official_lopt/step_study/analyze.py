"""Validate all launch, artifact and pair identities before producing any scientific scores."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median, stdev
from statistics import geometric_mean as gm

import numpy as np
from scipy.stats import t

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from research.official_lopt import protocol
from scripts.cluster import batch_run
from scripts.cluster.preflight import digest

BEAMS = ("beam-mass-ratio", "beam-stiffness-ratio")
RATIOS = (1, 10, 30, 100, 300, 1000)
TRANSFER = set(protocol.COLD_SCENES) - set(BEAMS)
ROLLOUT = ("base", "extra2", "first", "last", "both", "cold_last")
KDELTA = {"short": -2, "extra1": 1, "extra2": 2}
ARMS = [x + y for x in "NFA" for y in "NFA"] + ["no_history", "no_history_first", "repeat", *KDELTA]
W = protocol.parse((HERE / "weights.json").read_text())
KEYS = set(W["weights"])
ALL = KEYS | {"release"}


def read(file):
    return protocol.parse(file.read_text())


def verify(raw):
    summary = read(raw / "summary.json")
    manifest = batch_run.load_manifest(HERE / "manifest.json")
    plan = {**manifest, "sha": summary["sha"], "replicate": summary["replicate"]}
    assert digest(plan) == summary["job"] and summary["status"] == "complete"
    assert summary["completed"] == summary["succeeded"] == len(plan["points"]) == 26
    plan["job"] = summary["job"]
    c, r = [], []
    for point, result in zip(plan["points"], summary["results"], strict=True):
        name = point["name"]
        folder = raw / name
        launch = batch_run.validate(
            plan,
            point,
            Path(summary["store"]) / name,
            (folder / "exit.json").read_text(),
            (folder / "metadata.json").read_text(),
        )
        assert launch == result and launch["rc"] == 0 and not launch["timed_out"]
        audit = read(folder / "audit.json")
        key, part = point["args"][1], point["args"][3]
        assert audit["diagnostic_only"] is True and audit["key"] == key and audit["part"] == part
        assert audit["source"] == protocol.PINS["source_sha256"] and audit["train"] == W["revision"]
        assert audit["checkpoint"] == (
            protocol.PINS["release_sha256"] if key == "release" else W["weights"][key]["sha"]
        )
        assert audit["script"] == protocol.sha(HERE / "run.py") and audit["plan"] == protocol.sha(HERE / "PLAN.md")
        assert audit["rows"] == protocol.sha(folder / "rows.jsonl")
        for line in (folder / "rows.jsonl").read_text().splitlines():
            x = protocol.parse(line)
            assert x["key"] == key
            sc = x["scene"]
            k = protocol.SCENES[sc]["iterations"]
            assert x["g0"] > 1e-12, ("stationary start", name, sc, x["frame"])
            if part == "roll":
                assert sc == point["args"][5] and x["ratio"] == 100
                assert x["k"] == k + 2 * (x["arm"] == "extra2") and x["g"] > 0
                assert 0 < x["a"] <= 1 and 0 <= x["b"] <= 1 and x["solve_ms"] > 0
                assert ("ref_mm" in x) == (x["frame"] in protocol.frame_ids(240))
                assert x["inverted"] >= 0 and (x["min_vol"] <= 0) == (x["inverted"] > 0)
                r.append(x)
                continue
            assert (part == "beams" and sc in BEAMS) or (part == "transfer" and sc in TRANSFER)
            assert set(x["arms"]) == set(ARMS)
            for arm, row in x["arms"].items():
                assert row["k"] == k + KDELTA.get(arm, 0) and row["g"] > 0
                assert 0 < row["a"] <= 1 and 0 <= row["b"] <= 1
                if arm in ("AN", "AF", "no_history", "no_history_first", "short"):
                    assert row["a"] == x["arms"]["AA"]["a"]
                if arm[0] == "F":
                    assert math.isclose(row["a"], 0.01, rel_tol=1e-6)
                if arm.endswith("F"):
                    assert row["b"] == 0.5
                if arm.endswith("N"):
                    assert row["b"] == 1
                if arm.startswith("N"):
                    assert row["a"] == 1
            c.append(x)
    expected = {
        (key, sc, ratio, f)
        for key in ALL
        for sc in protocol.COLD_SCENES
        for ratio in (RATIOS if sc in BEAMS else [None])
        for f in protocol.frame_ids(protocol.SCENES[sc]["total_steps"])
    }
    assert len(c) == len(expected) == 1344 and {(x["key"], x["scene"], x["ratio"], x["frame"]) for x in c} == expected
    trajectories = {(key, sc, arm, f) for key in KEYS for sc in BEAMS for arm in ROLLOUT for f in range(240)}
    assert (
        len(r) == len(trajectories) == 17280
        and {(x["key"], x["scene"], x["arm"], x["frame"]) for x in r} == trajectories
    )
    return summary, c, r


def dump(path, rows):
    with path.open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def q95(values):
    return float(np.quantile(list(values), 0.95))


def divide(rows, fn):
    groups = defaultdict(list)
    for x in rows:
        groups[fn(x)].append(x)
    return groups


def interval(ratios):
    if len(ratios) == 1:
        return dict(lower=None, upper=None)
    assert len(ratios) == 6
    logs = list(map(math.log, ratios))
    d = t.ppf(0.975, 5) * stdev(logs) / math.sqrt(6)
    return dict(lower=math.exp(fmean(logs) - d), upper=math.exp(fmean(logs) + d))


def grad(x, arm):
    return x["arms"][arm]["g"]


def cold_results(rows, out):
    arms, contrasts, seeds, sensitivity = [], [], [], []
    variants = [
        ("mini", [x for x in rows if x["key"] != "release"]),
        ("official", [x for x in rows if x["key"] == "release"]),
    ]
    for kind, data in variants:
        transfer = [x for x in data if x["scene"] in TRANSFER]
        groups = {
            "transfer": transfer,
            "high": [x for x in data if x["ratio"] in (300, 1000)],
            "beams": [x for x in data if x["ratio"] == 100],
        }
        for family in ("cloth", "tet"):
            groups[family] = [x for x in transfer if protocol.SCENES[x["scene"]]["family"] == family]
        for sc in sorted(TRANSFER):
            groups[sc] = [x for x in transfer if x["scene"] == sc]
        for sc in BEAMS:
            beam = [x for x in data if x["scene"] == sc]
            key = sc.split("-")[1]
            for n in RATIOS:
                groups[f"{key}-{n}"] = [x for x in beam if x["ratio"] == n]
            groups[key + "-high"] = [x for x in beam if x["ratio"] in (300, 1000)]
            groups[key + "-initial"] = [x for x in groups[key + "-100"] if x["frame"] == 0]
            groups[key + "-later"] = [x for x in groups[key + "-100"] if x["frame"] != 0]
        for leave in sorted(TRANSFER):
            sub = [x for x in transfer if x["scene"] != leave]
            sensitivity.append(dict(model=kind, omitted=leave, ratio=gm(grad(x, "AA") / grad(x, "NN") for x in sub)))
        for group, sub in groups.items():
            ids = dict(model=kind, group=group, n=len(sub))
            by_seed = divide(sub, lambda x: x["key"])
            for key, samples in by_seed.items():
                seeds.append(
                    dict(
                        **ids,
                        key=key,
                        frames=len(samples),
                        **{arm: gm(grad(x, arm) / x["g0"] for x in samples) for arm in ARMS},
                    )
                )
            for arm in ARMS:
                rel = [grad(x, arm) / x["g0"] for x in sub]
                ratio = [grad(x, arm) / grad(x, "NN") for x in sub]
                by_key = [gm(grad(x, arm) / grad(x, "NN") for x in items) for items in by_seed.values()]

                def energy_up(x, tol, arm=arm):
                    return x["arms"][arm]["e"] - x["e0"] > tol * max(1, abs(x["e0"]))

                arms.append(
                    dict(
                        **ids,
                        arm=arm,
                        rel=gm(rel),
                        absolute=gm(grad(x, arm) for x in sub),
                        vs_base=gm(ratio),
                        **interval(by_key),
                        seed_wins=sum(v < 1 for v in by_key),
                        wins=sum(v < 1 for v in ratio),
                        above=sum(v > 1 for v in rel),
                        p95=q95(rel),
                        worst=max(rel),
                        e12=sum(energy_up(x, 1e-12) for x in sub),
                        e6=sum(energy_up(x, 1e-6) for x in sub),
                        p95_abs_log_ratio=q95(abs(math.log(v)) for v in ratio),
                        a=median(x["arms"][arm]["a"] for x in sub),
                        b=median(x["arms"][arm]["b"] for x in sub),
                    )
                )
            for a, b in [
                ("AA", "extra2"),
                ("AA", "FF"),
                ("AA", "FA"),
                ("AA", "AF"),
                ("AA", "NA"),
                ("AA", "AN"),
                ("AA", "no_history"),
                ("AN", "no_history_first"),
                ("NA", "extra1"),
                ("NA", "NF"),
                ("AN", "FN"),
                ("AN", "extra1"),
                ("interaction", "NN"),
            ]:

                def effect(x, a=a, b=b):
                    if a == "interaction":
                        return grad(x, "AA") * grad(x, "NN") / (grad(x, "AN") * grad(x, "NA"))
                    return grad(x, a) / grad(x, b)

                vs = [gm(map(effect, z)) for z in by_seed.values()]
                contrasts.append(
                    dict(
                        **ids,
                        test=a,
                        control=b,
                        ratio=gm(vs),
                        **interval(vs),
                        seed_wins=sum(v < 1 for v in vs),
                        wins=sum(effect(x) < 1 for x in sub),
                    )
                )
    dump(out / "cold.csv", arms)
    dump(out / "contrasts.csv", contrasts)
    dump(out / "by_seed.csv", seeds)
    dump(out / "leave_one_out.csv", sensitivity)
    return {(x["group"], x["arm"]): x for x in arms if x["model"] == "mini"}


def roll_results(rows, out):
    stats, detail = [], []
    for sc in BEAMS:
        groups = divide((x for x in rows if x["scene"] == sc), lambda x: x["arm"])
        base = divide(groups["base"], lambda x: x["key"])
        for arm in ROLLOUT:
            sub = groups[arm]
            by_key = divide(sub, lambda x: x["key"])
            ratios = []
            for key, a in by_key.items():
                g = gm(x["g"] for x in a)
                ratio = g / gm(x["g"] for x in base[key])
                ratios.append(ratio)
                detail.append(
                    dict(
                        scene=sc,
                        arm=arm,
                        key=key,
                        g=g,
                        ratio=ratio,
                        p95=q95(x["g"] for x in a),
                        ms=median(x["solve_ms"] for x in a if x["frame"] >= 10),
                    )
                )
            stats.append(
                dict(
                    scene=sc,
                    arm=arm,
                    n=len(sub),
                    g=gm(x["g"] for x in sub),
                    vs_base=gm(ratios),
                    **interval(ratios),
                    wins=sum(v < 1 for v in ratios),
                    p95=q95(x["g"] for x in sub),
                    worst=max(x["g"] for x in sub),
                    g0=gm(x["g0"] for x in sub),
                    above=sum(x["g"] > x["g0"] for x in sub),
                    ref_mm=fmean(x["ref_mm"] for x in sub if x.get("frame") and "ref_mm" in x),
                    edge=max(x["edge"] for x in sub),
                    bad=max(x["bad"] for x in sub),
                    min_vol=min(x["min_vol"] for x in sub),
                    bad_frames=sum(x["edge"] > 50 or x["bad"] > 0.05 for x in sub),
                    inv_frames=sum(x["inverted"] > 0 for x in sub),
                    vmax=max(x["vmax"] for x in sub),
                    ms=median(x["solve_ms"] for x in sub if x["frame"] >= 10),
                    p_first_shrunk=fmean(x["a"] < 0.9999 for x in sub if x["frame"] > 0),
                    b=median(x["b"] for x in sub),
                )
            )
    dump(out / "rollout.csv", stats)
    dump(out / "trajectories.csv", detail)
    return {(x["scene"], x["arm"]): x for x in stats}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, help="Contains raw/ collected from the batch")
    out = parser.parse_args().folder
    summary, c, r = verify(out / "raw")
    s = cold_results(c, out)
    live = roll_results(r, out)
    primary = s["transfer", "AA"]
    guards = dict(
        primary=primary["vs_base"] <= 0.95 and primary["upper"] < 1,
        controls=all(s[g, "AA"]["rel"] < s[g, b]["rel"] for g in ("transfer", "high") for b in ("extra2", "FF")),
        scenes=all(s[g, "AA"]["vs_base"] <= 1.1 for g in [*TRANSFER, "mass-100", "stiffness-100"]),
        energy=all(
            s[g, "AA"]["e6"] - s[g, "NN"]["e6"] <= 0.01 * s[g, "AA"]["n"]
            for g in [*TRANSFER, *[f"{q}-{n}" for q in ("mass", "stiffness") for n in RATIOS]]
        ),
        rollout=all(
            live[sc, "both"]["vs_base"] <= 1
            and live[sc, "both"]["inv_frames"] == 0
            and live[sc, "both"]["bad_frames"] == 0
            for sc in BEAMS
        ),
    )
    report = dict(
        diagnostic_only=True,
        git_sha=summary["sha"],
        job=summary["job"],
        dev_gm=s["beams", "AA"]["vs_base"],
        holdout_gm=primary["vs_base"],
        metric="within-model AA/NN GM relative gradient, default K",
        cold_starts=len(c),
        cold_endpoints=len(c) * len(ARMS),
        rollout_frames=len(r),
        primary=primary,
        guards=guards,
        replace=all(guards.values()),
    )
    (out / "scores.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
