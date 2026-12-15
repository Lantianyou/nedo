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
            group[key] = dict(r, frames=m.get("frames", 0))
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


def sequence_stats(group, frames):
    # Frames within the same trajectory are correlated. Bootstrap whole
    # seed groups and preserve missing frames as failures after an abort.
    out = {}
    for fam in ("all", "proc_cloth", "tet"):
        keys = sorted(k for k in group if fam == "all" or k[1] == fam)
        rows = [group[k] for k in keys]
        methods = list(rows[0]["rows"])
        # Max position, pin drift and FP64 energy must match bitwise. Each
        # trajectory freshly computes the Warp FP32 gradient (atomic sums).
        base = np.array([[r["rows"][m][0]["base"] for m in methods] for r in rows])
        gap = np.abs(base - base[:, 0:1])
        grad_delta = float(np.max(gap[:, :, 1] / np.maximum(1e-30, base[:, 0:1, 1])))
        if not np.isfinite(base).all() or np.any(gap[:, :, [0, 2, 3]]) or grad_delta > 1e-6:
            raise ValueError("Unmatched start")
        out[fam] = {}
        total = {}
        regressions = {}
        for method in methods:
            data = np.full((len(keys), frames, 4, 4), np.nan)
            for idx, row in enumerate(rows):
                for i, step in enumerate(row["rows"][method]):
                    data[idx, i] = [step[k] for k in ("base", "first", "g8", "g30")]
            valid = (
                np.isfinite(data).all((2, 3)) & (data[:, :, :, 2].max(2) <= 1e3) & (data[:, :, :, 3].max(2) <= 1e-10)
            )
            e0 = data[:, :, 0, 0]
            g0 = data[:, :, 0, 1]
            ratios = np.where(valid[:, :, None], data[:, :, :, 1] / np.maximum(g0[:, :, None], 1e-30), 1e6)
            up = data[:, :, :, 0] > e0[:, :, None] + 1e-12 * np.maximum(1.0, np.abs(e0[:, :, None]))
            good = (ratios <= 0.01) & ~up & valid[:, :, None]
            hits = good[:, :, 3]
            total[method] = hits
            regressions[method] = up[:, :, 1] | ~valid
            out[fam][method] = dict(
                max_init_grad_drift=grad_delta,
                scenes=len(rows),
                frames=frames,
                n=len(rows) * frames,
                bad=int((~valid).sum()),
                broken_scenes=int((~valid).any(1).sum()),
                up1=int(up[:, :, 1].sum()),
                up30=int(up[:, :, 3].sum()),
                hit8=int(good[:, :, 2].sum()),
                hit30=int(hits.sum()),
                med8=float(np.median(ratios[:, :, 2])),
                med30=float(np.median(ratios[:, :, 3])),
                all_hit=int(hits.all(1).sum()),
                per_frame=hits.sum(0).tolist(),
                up_by_frame=up[:, :, 1].sum(0).tolist(),
                bad_by_frame=(~valid).sum(0).tolist(),
                retained_obs=np.isfinite(data[:, :, 1, :]).all(2).sum(0).tolist(),
            )
        seeds = np.array([k[0] for k in keys])

        def paired_count(a, b, seeds=seeds):
            diff = a.astype(int) - b.astype(int)
            sums = np.array([diff[seeds == s].sum() for s in np.unique(seeds)])
            sampled = np.random.default_rng(420).choice(sums, size=(5000, len(sums))).sum(1)
            return dict(
                net=int(diff.sum()),
                ci=np.quantile(sampled, [0.025, 0.975]).tolist(),
                gained=int((a & ~b).sum()),
                lost=int((b & ~a).sum()),
            )

        for m, x in total.items():
            d = paired_count(x, total["probe"])
            out[fam][m].update(net_hits=d["net"], seed_ci=d["ci"])
            out[fam][m]["vs"] = {
                other: dict(
                    hit30=paired_count(x, y), first_up_or_failed=paired_count(regressions[m], regressions[other])
                )
                for other, y in total.items()
                if other != m
            }
    return out


def fits(root):
    summary = json.loads((root / "summary.json").read_text())
    if summary["failed"]:
        raise ValueError("Training runs failed")
    inputs = [json.loads(f.read_text()) for f in sorted(root.glob("*/memory.json"))]
    if len(inputs) != summary["succeeded"] or any(row["sha"] != summary["sha"] for row in inputs):
        raise ValueError("Training events missing")
    coeff = {f"{r['mode']}_{r['seed']}": r["weights"] for r in inputs}
    result = dict(
        git_sha=summary["sha"],
        job=summary["job"],
        wall_s=summary["wall_s"],
        gpu_s=summary["gpu_s"],
        n=inputs[0]["n"],
        runs=inputs,
    )
    (root / "memory_weights.json").write_text(json.dumps(coeff, indent=2, allow_nan=False) + "\n")
    (root / "memory_summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def report(root):
    meta, groups = read(root)
    result: dict = dict(git_sha=meta["sha"], job=meta["job"], wall_s=meta["wall_s"], gpu_s=meta["gpu_s"], explosions=0)
    for mode, group in groups.items():
        if mode in ("roll", "writes"):
            roll = sequence_stats(group, next(iter(group.values()))["frames"])
            result[mode] = roll
            result["explosions"] += sum(v["broken_scenes"] for v in roll["all"].values())
            for m, z in roll["all"].items():
                print(m, z)
            continue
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
    p.add_argument("--fit", action="store_true")
    args = p.parse_args()
    if args.fit:
        fits(args.root)
    else:
        report(args.root)
