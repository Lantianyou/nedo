"""Pair branch outcomes by scene, including nonfinite or runaway paths."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def read(root):
    summary = json.loads((root / "summary.json").read_text())
    points = json.loads((root / "plan.json").read_text())["points"]
    if summary["failed"] or summary["succeeded"] != len(points):
        raise ValueError("Incomplete batch")
    groups = defaultdict(dict)
    for pt in points:
        folder = root / pt["name"]
        event = json.loads((folder / "exit.json").read_text())
        m = json.loads((folder / "memory.json").read_text())
        if event["rc"] != 0 or event["job"] != summary["job"] or m["sha"] != summary["sha"]:
            raise ValueError("Mismatched event")
        rows = [json.loads(line) for line in (folder / "branches.jsonl").read_text().splitlines()]
        if len(rows) != m["n"]:
            raise ValueError("Missing rows")
        group = groups[m["mode"]]
        for r in rows:
            key = m["seed"], r["family"], r["index"]
            if key in group or set(r["rows"]) != set(m["keys"]):
                raise ValueError("Duplicated scene or missing intervention")
            group[key] = r
    return summary, groups


def reduce_at(rows, method, step):
    arr = np.array([r["rows"][method][step] for r in rows], dtype=float)
    before = np.array([r["rows"][method]["base"] for r in rows], dtype=float)
    if any(r["rows"][method]["base"] != next(iter(r["rows"].values()))["base"] for r in rows):
        raise ValueError("Branch inputs are different")
    e = np.array([r["e0"] for r in rows])
    g = np.array([r["g0"] for r in rows])
    valid = np.isfinite(arr).all(1) & (arr[:, 2] <= 1e3) & (arr[:, 3] <= 1e-10)
    rel = np.where(valid, arr[:, 1] / g, 1e6)
    up = arr[:, 0] > e + 1e-12 * np.maximum(1.0, np.abs(e))
    up_local = arr[:, 0] > before[:, 0] + 1e-12 * np.maximum(1.0, np.abs(before[:, 0]))
    success = (rel <= 0.01) & ~up & valid
    data = dict(
        n=len(rows),
        bad=int((~valid).sum()),
        up=int(up.sum()),
        up_local=int(up_local.sum()),
        hit=int(success.sum()),
        above1=int((rel > 1).sum()),
        med=float(np.median(rel)),
        p90=float(np.quantile(rel, 0.9)),
        p95=float(np.quantile(rel, 0.95)),
        med_local=float(np.median(np.where(valid, arr[:, 1] / before[:, 1], 1e6))),
    )
    return data, rel, success, up | ~valid


def pair(a, b, seeds):
    ratio = np.maximum(a[1], 1e-15) / np.maximum(b[1], 1e-15)
    unique = np.unique(seeds)
    chunks = np.stack([np.flatnonzero(seeds == s) for s in unique])
    indices = chunks[np.random.default_rng(889).integers(len(unique), size=(2500, len(unique)))].reshape(2500, -1)
    return dict(
        paired_median=float(np.median(ratio)),
        ci=np.quantile(np.median(ratio[indices], axis=1), [0.025, 0.975]).tolist(),
        gained=int((a[2] & ~b[2]).sum()),
        lost=int((~a[2] & b[2]).sum()),
        fewer_up=int((~a[3] & b[3]).sum()),
        new_up=int((a[3] & ~b[3]).sum()),
        lower_grad=int((a[1] < b[1]).sum()),
    )


def report(root):
    meta, groups = read(root)
    result: dict = dict(git_sha=meta["sha"], job=meta["job"], wall_s=meta["wall_s"], gpu_s=meta["gpu_s"], explosions=0)
    for mode, group in groups.items():
        result[mode] = {}
        for fam in ("all", "proc_cloth", "tet"):
            keys = sorted(k for k in group if fam == "all" or k[1] == fam)
            rows = [group[k] for k in keys]
            seeds = np.array([k[0] for k in keys])
            methods = list(rows[0]["rows"])
            steps = [k for k in rows[0]["rows"][methods[0]] if k != "base"]
            refs = ["kept"] if mode != "across" else ["probe", "minimal", "unit", "raw"]
            stats = {m: {} for m in methods}
            for step in steps:
                rec = {m: reduce_at(rows, m, step) for m in methods}
                for name, a in rec.items():
                    stats[name][step] = dict(
                        **a[0], vs={ref: pair(a, rec[ref], seeds) for ref in refs if ref != name and ref in rec}
                    )
                    if step == "g30" and fam == "all":
                        result["explosions"] += a[0]["bad"]
            result[mode][fam] = stats
            if fam == "all":
                print(mode, len(rows), "up_local first_med up2 G8_med G8_hit G30_med G30_p90 G30_hit bad up30")
                for m, v in stats.items():
                    print(
                        f"{m:14} {v['first']['up_local']:3} {v['first']['med_local']:7.3g} {v.get('second', {}).get('up', 0):3} {v['g8']['med']:.4g} {v['g8']['hit']:3} {v['g30']['med']:.4g} {v['g30']['p90']:.4g} {v['g30']['hit']:3} {v['g30']['bad']:2} {v['g30']['up']:3}"
                    )
    (root / "memory_summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    report(p.parse_args().root)
