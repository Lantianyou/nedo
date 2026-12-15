"""Compare batched study outputs on fixed samples, retaining failed trajectories.

Ratios are paired per initial state and training seed, then pooled by median.
Intervals resample entire seeds and initial-state batches within topology and dt.
Only two batches per stratum and three training seeds make these descriptive.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

KS = (5, 8, 15, 20, 30)
FAIL = 1e6


def read_run(path: Path):
    summary = json.loads((path / "summary.json").read_text())
    event = json.loads((path / "exit.json").read_text())
    if event["rc"]:
        raise ValueError(f"{path} did not complete")
    with (path / "eval_samples.csv").open() as stream:
        rows = defaultdict(dict)
        for item in csv.DictReader(stream):
            by_uid = rows[item["model"]]
            uid = item["sample_uid"]
            if uid in by_uid:
                raise ValueError(f"Duplicate sample {uid}")
            by_uid[uid] = item
    if set(rows) != set(summary["models"]):
        raise ValueError(f"Missing model in {path}")
    return summary, rows, event


def residuals(rows, ids):
    values = []
    for uid in ids:
        r = rows[uid]
        failed_at = int(r["fail_iter"])
        if bool(int(r["failed"])) != (failed_at > 0):
            raise ValueError(f"Inconsistent failure at {uid}")
        values.append([FAIL if 0 < failed_at <= k else float(r[f"r_k{k}"]) for k in KS])
    arr = np.array(values)
    if not np.isfinite(arr).all() or (arr < 0).any():
        raise ValueError("Invalid residual without a matching failure")
    return arr


def interval(x, ids, rows, draws):
    """Paired bootstrap with shared scene draws for every seed."""
    rng = np.random.default_rng(71843)
    strata = defaultdict(lambda: defaultdict(list))
    for i, uid in enumerate(ids):
        r = rows[uid]
        strata[r["case_id"], r["dt_inv"]][r["batch_seed"]].append(i)
    batches = []
    for b in strata.values():
        grid = np.array(list(b.values()))
        batches.append(grid[rng.integers(len(grid), size=(draws, len(grid)))].reshape(draws, -1))
    sample_ids = np.concatenate(batches, axis=1)
    seeds = rng.integers(len(x), size=(draws, len(x)))
    values = x[seeds[:, :, None], sample_ids[:, None, :]]
    return np.quantile(np.median(values, axis=(1, 2)), [0.025, 0.975], axis=0).T.tolist()


def analyze(paths: list[Path], refs: Path, draws: int, *, split_init: bool = False):
    ref, refs_by_name, _ = read_run(refs)
    anchor = refs_by_name["nedo_1205"]
    manifest = ref["eval_manifest"]["manifest_sha256"]
    if len(anchor) != ref["eval_manifest"]["total_samples"]:
        raise ValueError("Incomplete reference")
    data, meta = defaultdict(dict), defaultdict(list)
    shas, jobs = set(), set()
    wall, failures = [], 0
    for path in paths:
        result, rows, event = read_run(path)
        cfg = result["config"]
        if (
            result["eval_manifest"]["manifest_sha256"] != manifest
            or cfg["input_sha256"] != ref["config"]["input_sha256"]
        ):
            raise ValueError(f"Mismatch in states or input files at {path}")
        shas.add(cfg["git_sha"])
        jobs.add(str(Path(event["path"]).parent))
        wall.append(event["elapsed_s"])
        for name, model in result["models"].items():
            if not name.startswith("a"):
                continue
            if cfg["init_requested"] != cfg["init_applied"]:
                raise ValueError(f"Unintended initialization at {path}")
            key = f"{name}_w{cfg['width']}"
            if split_init:
                key = f"{cfg['init_applied']}_{key}"
            seed = cfg["seed"]
            if seed in data[key]:
                raise ValueError(f"Duplicate {key} s{seed}")
            data[key][seed] = rows[name]
            failed = sum(int(r["failed"]) for r in rows[name].values())
            failures += failed
            train = model["train"]
            meta[key].append(
                dict(
                    seed=seed,
                    failed=failed,
                    params=model["model_config"]["param_count"],
                    updates=train.get("updates_total"),
                    reset=train.get("slot_resets_bad"),
                    train_s=train.get("train_wall_s"),
                    peak_mb=train.get("peak_cuda_mem_mb"),
                    ms_batch_iter=model["eval"]["timing"]["ms_per_batch_iter"],
                    path=event["path"],
                )
            )
    if len(shas) != 1:
        raise ValueError(f"Expected one worker revision, got {shas}")
    for name, rows in refs_by_name.items():
        data[name][0] = rows
    for seeds in data.values():
        for sample in seeds.values():
            if sample.keys() != anchor.keys():
                raise ValueError("Unpaired examples")
    report = dict(
        git_sha=shas.pop(),
        jobs=sorted(jobs),
        eval_manifest=manifest,
        ks=list(KS),
        explosions=failures,
        max_worker_s=max(wall),
        worker_seconds=sum(wall),
        runs=dict(meta),
    )
    for family in ("cloth", "tet"):
        ids = sorted(uid for uid, row in anchor.items() if row["family"] == family)
        arrays = {
            name: np.array([residuals(samples[s], ids) for s in sorted(samples)]) for name, samples in data.items()
        }
        results = {}
        for name, values in arrays.items():
            out = dict(
                median=np.median(values, axis=(0, 1)).tolist(),
                p95=np.quantile(values, 0.95, axis=(0, 1)).tolist(),
                pass_1pct=(values <= 0.01).mean(axis=(0, 1)).tolist(),
                pairs={},
            )
            if "_w" in name:
                width = name.split("_w")[-1]
                baselines = ["nedo_1205", "nedo_1208", "tiny_v2", "tiny_v3"]
                prefix = name.split("_", 1)[0] + "_" if split_init else ""
                for arm in ("a0", "a5", "a7", "a10"):
                    control = f"{prefix}{arm}_w{width}"
                    if control in arrays:
                        baselines.append(control)
                if split_init and name.startswith("1208_") and (old := name.replace("1208_", "1205_", 1)) in arrays:
                    baselines.append(old)
                if name == "a9_w192" and "a9_w96" in data:
                    baselines.append("a9_w96")
                for b in baselines:
                    if b == name:
                        continue
                    if "_w" in b and data[b].keys() != data[name].keys():
                        raise ValueError(f"Unpaired training seeds for {name} vs {b}")
                    ratio = np.maximum(values, 1e-12) / np.maximum(arrays[b], 1e-12)
                    pair = dict(
                        median=np.median(ratio, axis=(0, 1)).tolist(),
                        seeds=sorted(data[name]),
                        per_seed=np.median(ratio, axis=1).tolist(),
                        win_rate=(values < arrays[b]).mean(axis=(0, 1)).tolist(),
                    )
                    if draws and (
                        split_init or b in ("nedo_1205", "a9_w96", "tiny_v3") or b.startswith(("a0_", "a7_", "a10_"))
                    ):
                        pair["ci95"] = interval(ratio, ids, anchor, draws)
                    out["pairs"][b] = pair
            results[name] = out
        report[family] = results
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("roots", nargs="+", type=Path)
    p.add_argument("--refs", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--draws", type=int, default=2000)
    p.add_argument("--split-init", action="store_true", help="Separate paired warm starts of the same variant")
    args = p.parse_args()
    points = []
    for root in args.roots:
        ledger = root / "results.jsonl"
        if ledger.is_file():
            points.extend(root / json.loads(line)["name"] for line in ledger.read_text().splitlines())
            continue
        plan = json.loads((root / f"{root.name}.json").read_text())
        points.extend(root / item["name"] for item in plan if item["script"] == "batched")
    stats = analyze(points, args.refs, args.draws, split_init=args.split_init)
    args.out.write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    print(args.out, stats["explosions"], "failed")
    for name, runs in sorted(stats["runs"].items()):
        print(
            name,
            sum(r["failed"] for r in runs),
            *(np.round(stats[f][name]["pairs"]["nedo_1205"]["median"], 3) for f in ("cloth", "tet")),
        )
