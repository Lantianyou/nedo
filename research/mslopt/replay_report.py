"""Summarize repeated per-mesh measurements without treating repeats as new scenes."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import numpy as np


def passed(state):
    return (
        state["x_finite"]
        and state["rel_grad"] is not None
        and state["rel_grad"] <= 0.01
        and state["e_final"] <= state["e_init"] + 1e-12 * max(1.0, abs(state["e_init"]))
    )


def reduce_group(rows):
    def median(key):
        return statistics.median(r[key] for r in rows)

    counts = {k: sum(passed(r[k]) for r in rows) for k in ("ls", "eager", "replay")}
    return dict(
        n=len(rows),
        passed=counts,
        p50_ls_ms=median("ls_ms"),
        p50_eager_ms=median("eager_ms"),
        p50_ms=median("wall_ms"),
        p95_ms=float(np.quantile([r["wall_ms"] for r in rows], 0.95)),
        paired_eager_speedup=statistics.median(r["eager_ms"] / r["wall_ms"] for r in rows),
        paired_ls_speedup=statistics.median(r["ls_ms"] / r["wall_ms"] for r in rows),
        max_abs_position_delta=max(r["diff"]["max_abs_x"] for r in rows),
        max_abs_eager_delta=max(r["eager_noise"]["max_abs_x"] for r in rows),
        max_pin_drift=max(r["replay"]["pin_drift"] for r in rows),
        energy_up=sum(
            r["replay"]["e_final"] > r["replay"]["e_init"] + 1e-12 * max(1.0, abs(r["replay"]["e_init"])) for r in rows
        ),
        grew=sum(r["replay"]["rel_grad"] > 1 for r in rows),
        changed_pass=sum(passed(r["replay"]) != passed(r["eager"]) for r in rows),
        first_call_ms=statistics.median(r["setup_ms"] + r["wall_ms"] for r in rows),
        setup_ms=median("setup_ms"),
    )


def run(root):
    meta = json.loads((root / "summary.json").read_text())
    plan = json.loads((root / "plan.json").read_text())
    if meta["succeeded"] != len(plan["points"]) or meta["failed"]:
        raise ValueError("Incomplete")
    arms = {}
    budget = int(plan["common_args"][plan["common_args"].index("--k") + 1])
    for point in plan["points"]:
        case = root / point["name"]
        event = json.loads((case / "exit.json").read_text())
        data = json.loads((case / "replay.json").read_text())
        if event["rc"] or event["job"] != meta["job"] or data["k"] != budget or data["steps"] != 2:
            raise ValueError(case)
        arms.setdefault(point["name"].split("_")[0], []).append(data)
    groups = {}
    for name, runs in arms.items():
        unique = {(r["sha256"], r["params"], r["gpu"]) for r in runs}
        if len(unique) != 1 or len(set(r["seed"] for r in runs)) != len(runs):
            raise ValueError("Unexpected duplication or mixture")
        sha, params, gpu = unique.pop()
        rows = []
        for run_data in runs:
            for case in run_data["records"]:
                setup = sum(s["capture_ms"] + s["warmup_ms"] for s in case["setup"])
                for trial in case["results"]:
                    tel = trial["telemetry"]
                    if (
                        tel["grad_evals"] != budget + 2
                        or tel["energy_evals"]
                        or tel["line_search_calls"]
                        or tel["global_cap_applied"]
                        or trial["ls_cost"]["line_search_calls"] != budget
                    ):
                        raise ValueError("Mismatched work")
                    rows.append(dict(**trial, setup_ms=setup))
        groups[name] = dict(
            sha256=sha,
            params=params,
            gpu=gpu,
            all=reduce_group(rows),
            original=reduce_group([r for r in rows if r["velocity_factor"] == 1.0]),
        )
    return dict(k=budget, git_sha=meta["sha"], wall_s=meta["wall_s"], job=meta["job"], groups=groups)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    summary = run(args.root)
    args.out.write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n")
    for name, v in summary["groups"].items():
        print(name, v["all"])
