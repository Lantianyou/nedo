"""Reduce per-frame development JSONL into paired budgets and failure-aware timing."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median


def read(path):
    summary = json.loads(next(path.glob("*_summary.json")).read_text())
    rows = {}
    for line in next(path.glob("*.jsonl")).read_text().splitlines():
        row = json.loads(line)
        key = (row["family"], row["sample_idx"], row["frame_idx"], row["k"])
        if key in rows:
            raise ValueError(f"Repeated {key!r}")
        rows[key] = row
    if len(rows) != summary["count_per_family"] * len(summary["families"]) * len(summary["ks"]) * summary["frames"]:
        raise ValueError(f"Incomplete {path}")
    return summary, rows


def stats(rows, base, keys):
    candidates = [run[k] for run in rows for k in keys]
    ref = [base[k] for _ in rows for k in keys]

    def score(row):
        return 1e6 if row["failed"] or row["rel_grad"] is None else max(row["rel_grad"], 1e-12)

    n = len(candidates)
    ratios = [score(c) / score(b) for c, b in zip(candidates, ref)]
    return dict(
        n=n,
        failed=sum(r["failed"] for r in candidates),
        exploded=sum(r["exploded"] for r in candidates),
        energy_up=sum(not r["energy_decreased"] and not r["failed"] for r in candidates),
        residual_up=sum(score(r) > 1 for r in candidates),
        no_progress=sum(r["no_progress"] for r in candidates),
        max_pin_drift=max((r["pin_drift"] or 0) for r in candidates),
        median_rel=median(map(score, candidates)),
        median_ratio=median(ratios),
        p50_ms=median(r["wall_ms"] for r in candidates),
        pass_1pct=sum(score(r) <= 0.01 for r in candidates),
        counters={
            counter: sum(r["telemetry"].get(counter, 0) for r in candidates)
            for counter in (
                "iters_run",
                "energy_evals",
                "grad_evals",
                "line_search_calls",
                "global_cap_applied",
                "direct_fast_evals",
                "direct_energy_reuses",
                "full_evals",
                "vcycles",
                "pcg_iters",
                "amg_builds",
                "fd_hvps",
                "tier0_rejects",
            )
        },
    )


def analyze(roots, *, baseline="1205_ls", prefix=""):
    groups = defaultdict(list)
    jobs = set()
    reference = None
    shas = set()
    events = []
    for root in roots:
        results = root / "results.jsonl"
        # New batch-run outputs include the result ledger. Keep accepting
        # the original manifests for historical runs.
        tasks = (
            [json.loads(line) for line in results.read_text().splitlines()]
            if results.is_file()
            else json.loads((root / (root.name + ".json")).read_text())
        )
        for task in tasks:
            if not task["name"].startswith(prefix):
                continue
            path = root / task["name"]
            event = json.loads((path / "exit.json").read_text())
            if event["rc"] != 0:
                raise ValueError(path)
            jobs.add(str(Path(event["path"]).parent))
            events.append(event)
            summary, rows = read(path)
            shas.add(summary["git_sha"])
            if summary["variant"] == "ms":
                cfg = summary["model_config"]
                name = f"{cfg['fusion']}_w{cfg['width']}"
            else:
                name = summary["variant"]
            name += "_" + ("cap" if summary["cap_only"] else ("plain" if summary["no_ls"] else "ls"))
            if summary.get("search") or summary.get("search_budget"):
                name += f"_{summary.get('search') or 'continuous'}_{summary.get('search_budget') or 'default'}"
            if summary.get("reuse_energy"):
                name += "_reuse"
            groups[name].append(rows)
            if name == baseline:
                if reference is not None:
                    raise ValueError(f"Multiple runs for baseline {baseline}")
                reference = rows
    if reference is None or len(shas) != 1:
        raise ValueError(f"Require {baseline} and matching worker commits")
    for name, runs in groups.items():
        for run in runs:
            if run.keys() != reference.keys():
                raise ValueError(f"Unpaired {name}")
            for key, r in run.items():
                b = reference[key]
                if key[2] == 0 and (
                    r["case_meta"] != b["case_meta"]
                    or not math.isclose(r["g_init_norm"], b["g_init_norm"], rel_tol=1e-5, abs_tol=1e-9)
                ):
                    raise ValueError(f"Initial state mismatch {name} {key}")
    out = {}
    for name, runs in groups.items():
        result = {}
        for f in sorted({k[0] for k in reference}):
            keys = [k for k in reference if k[0] == f]
            budgets = sorted({k[-1] for k in keys})
            res = {str(steps): stats(runs, reference, [k for k in keys if k[-1] == steps]) for steps in budgets}
            if len(budgets) > 1:
                times = []
                for run in runs:
                    for trajectory in sorted({k[:-1] for k in keys}):
                        first = next(
                            (
                                r["wall_ms"]
                                for k in budgets
                                if not (r := run[trajectory + (k,)])["failed"]
                                and r["energy_decreased"]
                                and r["rel_grad"] is not None
                                and r["rel_grad"] <= 0.01
                            ),
                            math.inf,
                        )
                        times.append(first)
                mid = median(times)
                res["budget_to_1pct"] = dict(
                    n=len(times), hits=sum(map(math.isfinite, times)), p50_ms=mid if math.isfinite(mid) else None
                )
            result[f] = res
        out[name] = result
    return dict(
        git_sha=shas.pop(),
        baseline=baseline,
        jobs=sorted(jobs),
        worker_seconds=sum(e["elapsed_s"] for e in events),
        explosions=sum(r["exploded"] for runs in groups.values() for run in runs for r in run.values()),
        models=out,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline", default="1205_ls")
    parser.add_argument("--prefix", default="", help="Select a study in a mixed batch")
    args = parser.parse_args()
    result = analyze(args.roots, baseline=args.baseline, prefix=args.prefix)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for name, data in result["models"].items():
        print(
            name,
            *[
                (
                    family,
                    round(g[str(max(int(k) for k in g if k.isdigit()))]["median_ratio"], 3),
                    g.get("budget_to_1pct", {}).get("hits"),
                )
                for family, g in data.items()
            ],
        )
