"""Check paired evidence, then compute equal-weight seed-level contrasts."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from statistics import fmean, stdev
from statistics import geometric_mean as gm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from research.official_lopt import protocol
from research.official_lopt.step_study.analyze import (
    BEAMS,
    KEYS,
    W,
    divide,
    dump,
    grad,
    q95,
    read,
)
from scipy.stats import t
from scripts.cluster import batch_run
from scripts.cluster.preflight import digest

ARMS = ("base", "init", "learned", "no_scale", "second", "repeat")


def interval(ratios):
    n = len(ratios)
    if n == 1:
        return dict(lower=None, upper=None)
    assert n in (6, 9, 18)
    logs = list(map(math.log, ratios))
    d = t.ppf(0.975, n - 1) * stdev(logs) / math.sqrt(n)
    return dict(lower=math.exp(fmean(logs) - d), upper=math.exp(fmean(logs) + d))


def launches(raw, manifest, weights):
    summary = read(raw / "summary.json")
    plan = {**batch_run.load_manifest(HERE / manifest), "sha": summary["sha"], "replicate": summary["replicate"]}
    assert digest(plan) == summary["job"] and summary["status"] == "complete"
    assert summary["completed"] == summary["succeeded"] == len(plan["points"])
    plan["job"] = summary["job"]
    for point, result in zip(plan["points"], summary["results"], strict=True):
        folder = raw / point["name"]
        launch = batch_run.validate(
            plan,
            point,
            Path(summary["store"]) / point["name"],
            (folder / "exit.json").read_text(),
            (folder / "metadata.json").read_text(),
        )
        assert launch == result and launch["rc"] == 0 and not launch["timed_out"]
        audit = read(folder / "audit.json")
        key = point["args"][1]
        assert audit["diagnostic_only"] is True and audit["key"] == key
        assert audit["source"] == protocol.PINS["source_sha256"]
        assert audit["checkpoint"] == weights[key]["sha"]
        assert audit["rows"] == protocol.sha(folder / "rows.jsonl")
        for file, sha in audit["files"].items():
            assert protocol.sha(HERE / file) == sha
        data = [protocol.parse(line) for line in (folder / "rows.jsonl").read_text().splitlines()]
        assert all(x["key"] == key for x in data)
        yield point, folder, audit, data


def verify(raw):
    rows, fits = [], {}
    for point, folder, audit, data in launches(raw, "history.json", W["weights"]):
        key = point["args"][1]
        assert set(audit["files"]) == {"run.py", "fit.py", "history.py", "history_eval.py", "HISTORY.md"}
        assert audit["fit"] == protocol.sha(folder / "fit.json")
        fit = read(folder / "fit.json")
        assert len(fit["losses"]) == 128 and len(fit["before"]) == len(fit["after"]) == 256
        assert fit["learned"] != fit["init"]
        fits[key] = {field: math.exp(fmean(fit[field])) for field in ["before", "after"]}
        for x in data:
            assert x["g0"] > 1e-12 and set(x["arms"]) == set(ARMS)
            for arm in x["arms"].values():
                assert arm["k"] == protocol.SCENES[x["scene"]]["iterations"] and arm["g"] > 0 and arm["g2"] > 0
        rows.extend(data)
    expected = {
        (key, scene, f)
        for key in KEYS
        for scene in protocol.COLD_SCENES
        for f in protocol.frame_ids(protocol.SCENES[scene]["total_steps"])
    }
    assert len(rows) == len(expected) == 672 and {(x["key"], x["scene"], x["frame"]) for x in rows} == expected
    return rows, fits


def summary(rows, arm):
    seeds = divide(rows, lambda x: x["key"])
    ratios = [gm(grad(x, arm) / grad(x, "base") for x in items) for items in seeds.values()]
    rel = [grad(x, arm) / x["g0"] for x in rows]
    return dict(
        arm=arm,
        n=len(rows),
        ratio=gm(ratios),
        **interval(ratios),
        wins=sum(y < 1 for y in ratios),
        paired_wins=sum(grad(x, arm) < grad(x, "base") for x in rows),
        relative=gm(rel),
        ratio2=gm(x["arms"][arm]["g2"] / x["arms"]["base"]["g2"] for x in rows)
        if "g2" in rows[0]["arms"][arm]
        else None,
        p95=q95(rel),
        worst=max(rel),
        worst_absolute=max(grad(x, arm) for x in rows),
        rises=sum(y > 1 for y in rel),
        energy=sum(x["arms"][arm]["e"] - x["e0"] > 1e-6 * max(1, abs(x["e0"])) for x in rows),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    rows, fits = verify(folder / "raw")
    groups = {
        "all": rows,
        "transfer": [x for x in rows if x["scene"] not in BEAMS],
        **divide(rows, lambda x: x["scene"]),
    }
    scores = [dict(group=group, **summary(items, arm)) for group, items in groups.items() for arm in ARMS]
    dump(folder / "cold.csv", scores)
    dump(
        folder / "seeds.csv",
        [
            dict(group=group, key=key, **summary(items, arm))
            for group, data in groups.items()
            for key, items in divide(data, lambda x: x["key"]).items()
            for arm in ARMS
        ],
    )
    print("validation", fits)
    print("group", *ARMS)
    for group in groups:
        print(group, *[round(x["ratio"], 4) for x in scores if x["group"] == group])
    print(*[x for x in scores if x["group"] == "all"], sep="\n")
    (folder / "results.json").write_text(json.dumps(dict(fits=fits, scores=scores), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
