"""Reduce native first-step studies. A miss or explosion stays in the denominator."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np


def read(root):
    manifest = json.loads((root / "plan.json").read_text())
    report = json.loads((root / "summary.json").read_text())
    if report["succeeded"] != len(manifest["points"]) or report["failed"]:
        raise ValueError("Incomplete run")
    rows, configs = {}, {}
    for point in manifest["points"]:
        name = point["name"]
        d = root / name
        event = json.loads((d / "exit.json").read_text())
        info = json.loads((d / "study.json").read_text())
        if event["rc"] or event["job"] != report["job"] or info["git_sha"] != report["sha"]:
            raise ValueError(d)
        configs[name] = info
        cases = {}
        for line in (d / "rows.jsonl").read_text().splitlines():
            r = json.loads(line)
            key = (r["family"], r["sample_idx"], r["frame_idx"], r["k"])
            if key in cases:
                raise ValueError(f"Duplicate {key}")
            cases[key] = r
        expected = {
            (f, i, j, k)
            for f in info["families"]
            for i in range(info["args"]["count"])
            for j in range(info["args"]["frames"])
            for k in info["ks"]
        }
        if cases.keys() != expected:
            raise ValueError(f"Incomplete {d}")
        rows[name] = cases
    return rows, configs, report


def score(r):
    return 1e6 if r["failed"] or r["rel_grad"] is None else max(1e-12, r["rel_grad"])


def summarize(cand, ref):
    values = np.array(list(map(score, cand)))
    ratios = values / np.array(list(map(score, ref)))
    clean = np.array([not r["failed"] and r["energy_decreased"] for r in cand])
    return dict(
        n=len(cand),
        failed=sum(r["failed"] for r in cand),
        energy_up=sum(not r["failed"] and not r["energy_decreased"] for r in cand),
        grew=int((values > 1).sum()),
        pin_drift=max(r["pin_drift"] or 0 for r in cand),
        passed=int(((values <= 0.01) & clean).sum()),
        p50=float(np.median(values)),
        p95=float(np.quantile(values, 0.95)),
        worst=float(max(values)),
        ratio=float(np.median(ratios)),
        paired_win=int((ratios < 1).sum()),
        p50_ms=float(np.median([r["wall_ms"] for r in cand])),
        counts={
            c: sum(r["telemetry"][c] for r in cand)
            for c in (
                "iters_run",
                "line_search_calls",
                "global_cap_applied",
                "grad_evals",
                "energy_evals",
                "full_evals",
                "pcg_iters",
                "amg_builds",
                "vcycles",
                "tier1_escalations",
            )
        },
    )


def compare(data, configs, baseline):
    ref = data[baseline]
    results = {}
    for name, rows in data.items():
        if rows.keys() != ref.keys():
            raise ValueError(f"Unpaired {name}")
        for key, r in rows.items():
            b = ref[key]
            if key[2] == 0 and (
                r["case_meta"] != b["case_meta"]
                or not math.isclose(r["g_init_norm"], b["g_init_norm"], rel_tol=1e-5, abs_tol=1e-9)
            ):
                raise ValueError(f"Initial state mismatch {key}")
        results[name] = {}
        for family in configs[name]["families"]:
            group = {}
            for k in configs[name]["ks"]:
                keys = [key for key in rows if key[0] == family and key[3] == k]
                group[str(k)] = summarize([rows[key] for key in keys], [ref[key] for key in keys])
                if k in (6, 13, 28) and k + 2 in configs[name]["ks"]:
                    same_calls = [ref[(*key[:-1], k + 2)] for key in keys]
                    if all(
                        rows[key]["telemetry"]["grad_evals"] == b["telemetry"]["grad_evals"]
                        for key, b in zip(keys, same_calls)
                    ):
                        group[str(k)]["same_grad_ratio"] = summarize([rows[key] for key in keys], same_calls)["ratio"]
            results[name][family] = group
    return results


def analyze(root, baseline="ls", split=False):
    data, configs, report = read(root)
    if split:
        blocks = {}
        for name, rows in data.items():
            tag, arm = name.split("_", 1)
            batch = "roll" if tag == "roll" else "single"
            d, c = blocks.setdefault(batch, ({}, {}))
            d.setdefault(arm, {}).update({(f, (tag, i), j, k): v for (f, i, j, k), v in rows.items()})
            c.setdefault(arm, configs[name])
        results = {b: compare(d, c, baseline) for b, (d, c) in blocks.items()}
    else:
        results = compare(data, configs, baseline)
    return dict(
        git_sha=report["sha"],
        job=report["job"],
        baseline=baseline,
        configs=configs,
        explosions=sum(r["exploded"] for rows in data.values() for r in rows.values()),
        results=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--baseline", default="ls")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--split", action="store_true")
    args = parser.parse_args()
    report = analyze(args.root, args.baseline, args.split)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if args.split:
        print("complete", report["explosions"])
        sys.exit(0)
    for name, group in report["results"].items():
        print(
            name,
            *[
                f"{fam} "
                + " ".join(f"{r['ratio']:.2f}/{r['energy_up']}" for r in stats.values())
                + f" pass {list(stats.values())[-1]['passed']}"
                for fam, stats in group.items()
            ],
        )
