"""Same-lease basketball control through two fresh processes, unmodified by default.

Diagnostic only. A shorter trajectory is never a registered full-scene result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml
from research.official_lopt.protocol import (
    PINS,
    ROOT,
    SCENES,
    native_checks,
    native_maxima,
    number,
    parse,
    passes_edges,
    plan_for,
    schedule,
    sha,
    telemetry,
    validate_source,
)
from scripts.research.official_determinism import RECORDS

CASE = "basketball"
SPEC = SCENES[CASE]
WEIGHTS = ROOT / "checkpoints/2026-12-08.pt"


def trial(folder: Path, plan: Path, steps: int, mode="native", eager=False) -> dict:
    folder.mkdir()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "rollout"
        cmd = [
            sys.executable,
            "-u",
            str(ROOT / "infer.py"),
            "--config",
            str(plan),
            "--weights",
            str(WEIGHTS),
            "--output",
            str(work),
        ]
        if mode != "native":
            cmd = [
                sys.executable,
                "-u",
                "-m",
                "scripts.research.official_determinism",
                "--mode",
                mode,
                "--config",
                str(plan),
                "--out",
                str(work),
            ]
            if eager:
                cmd.append("--eager")
        try:
            subprocess.run(cmd, check=True)
        finally:
            for name in ("plan.yaml", "result.json", "metrics.jsonl", "determinism.json"):
                if (work / name).exists():
                    shutil.copyfile(work / name, folder / name)
        runtime = None
        if mode != "native":
            runtime = parse((folder / "determinism.json").read_bytes())
            if (
                runtime["mode"] != mode
                or runtime["worker_sha256"] != sha(Path(__file__).with_name("official_determinism.py"))
                or runtime["plan_sha256"] != sha(plan)
                or runtime["release"] != PINS["release_sha256"]
                or runtime["source"] != PINS["source_sha256"]
                or runtime["backend"] != ["FusedOptimizer"]
                or runtime["cuda_graph"] != (not eager)
                or runtime["torch_deterministic"] != (mode in ("torch", "both"))
                or runtime["warp_run_to_run"] != (sorted(RECORDS) if mode in ("warp", "both") else [])
            ):
                raise ValueError("wrong deterministic worker or coverage")
        return inspect_rollout(folder, work, plan, steps, runtime)


def inspect_rollout(folder, work, plan, steps, runtime, weights=WEIGHTS):
    """Validate official JSON and saved tensors, also for in-process diagnostic runs."""
    result = parse((folder / "result.json").read_bytes())
    rows = [parse(line) for line in (folder / "metrics.jsonl").read_bytes().splitlines()]
    metrics, terms = telemetry(CASE)
    expected_weights = str(Path(weights).resolve())
    if (
        result["status"] != "complete"
        or result["case"] != CASE
        or result["failure"]
        or result["weights"] != expected_weights
        or (runtime is not None and "model" in runtime and runtime["model"]["weights"] != expected_weights)
        or result["steps"] != steps
        or result["total_steps"] != steps
        or sha(folder / "plan.yaml") != sha(plan)
        or [r["step"] for r in rows] != schedule(steps, SPEC["check_stride"])
        or any(
            type(row["step"]) is not int
            or not metrics <= row.keys()
            or any(not number(row[k]) or row[k] < 0 for k in metrics)
            or set(row["energy"]) != terms
            or not all(number(v) for v in row["energy"].values())
            or row["bad_edge_fraction"] > 1
            or row["edge_p99"] > row["edge_max"]
            for row in rows
        )
    ):
        raise ValueError("wrong CLI inputs or incomplete rollout")
    with np.load(work / "rollout.npz", allow_pickle=False) as f:
        saved = f["saved_steps"].tolist()
        if steps == SPEC["total_steps"]:
            native_checks(CASE, result, rows, saved)
        if any(type(i) is not int for i in saved) or saved != [0, *schedule(steps, SPEC["save_stride"])]:
            raise ValueError("incomplete saved trajectory")
        cloth, body = f["positions"], f["body_positions"]
        if any(
            a.ndim != 3
            or a.shape[2] != 3
            or not a.size
            or len(a) != len(saved)
            or a.dtype != np.float32
            or not np.isfinite(a).all()
            for a in (cloth, body)
        ):
            raise ValueError("invalid trajectory")

        def digest(array):
            return hashlib.sha256(array.tobytes()).hexdigest()

        return dict(
            runtime=runtime,
            initial=digest(cloth[0]),
            first_saved=digest(cloth[1]),
            last=digest(cloth[-1]),
            body=digest(body),
            frames=[dict(step=step, sha256=digest(frame)) for step, frame in zip(saved, cloth, strict=True)],
            metrics=[{k: v for k, v in row.items() if k != "seconds"} for row in rows],
            metrics_sha256=sha(folder / "metrics.jsonl"),
            maxima=native_maxima(rows),
            first_limit=next((r["step"] for r in rows if not passes_edges(r)), None),
        )


def compare(left, right):
    if any(left[k] != right[k] for k in ("initial", "body")):
        raise ValueError("inputs diverged")
    runtime = left["runtime"]
    mass_changed = False
    if (runtime is None) != (right["runtime"] is None):
        raise ValueError("different worker or device")
    if runtime is not None:
        if any(runtime[k] != right["runtime"][k] for k in runtime if k != "mass"):
            raise ValueError("different worker or device")
        mass_changed = runtime["mass"] != right["runtime"]["mass"]
    result = {"mass_changed": mass_changed if runtime else None}
    for key in ("frames", "metrics"):
        if not left[key] or [r["step"] for r in left[key]] != [r["step"] for r in right[key]]:
            raise ValueError("incomplete or different schedules")
        result[f"first_different_{key}"] = next(
            (a["step"] for a, b in zip(left[key], right[key], strict=True) if a != b), None
        )
    result["reproduced"] = not mass_changed and all(
        result[f"first_different_{k}"] is None for k in ("frames", "metrics")
    )
    result["edge_limits_passed"] = all(trial["first_limit"] is None for trial in (left, right))
    return result


def diagnostic_plan(original, out, steps, eager):
    plan = original
    if steps != SPEC["total_steps"] or eager:
        config = yaml.safe_load(original.read_text())
        for key in ("base_config", "sequence"):
            config[key] = str((original.parent / config[key]).resolve())
        config["steps"] = steps
        if eager:
            config["solver"]["cuda_graph"] = False
        plan = out / original.name
        with plan.open("x") as f:
            yaml.safe_dump(config, f, sort_keys=False)
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", default=5280, type=int)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("native", "torch", "warp", "both"), default="native")
    parser.add_argument("--eager", action="store_true", help="disable graph batching for a separate diagnostic")
    args = parser.parse_args()
    if args.eager and args.mode == "native":
        parser.error("native CLI control requires the original graph setting")
    if not SPEC["save_stride"] <= args.steps <= SPEC["total_steps"]:
        parser.error("invalid diagnostic length")
    sys.path.insert(0, str(ROOT))
    validate_source()
    original = plan_for(CASE)
    args.out.mkdir(parents=True, exist_ok=True)
    plan = diagnostic_plan(original, args.out, args.steps, args.eager)
    inputs = dict(
        diagnostic_only=True,
        mode=args.mode,
        cuda_graph=not args.eager,
        steps=args.steps,
        original_sha256=sha(original),
        plan_sha256=sha(plan),
        weights_sha256=sha(WEIGHTS),
        source_sha256=PINS["source_sha256"],
        assets=SPEC["assets"],
    )
    with (args.out / "inputs.json").open("x") as f:
        json.dump(inputs, f, indent=2)
    trials = [trial(args.out / f"trial-{i}", plan, args.steps, args.mode, args.eager) for i in (1, 2)]
    validate_source()
    if sha(plan_for(CASE)) != inputs["original_sha256"] or sha(plan) != inputs["plan_sha256"]:
        raise ValueError("inputs diverged")
    comparison = compare(*trials)
    with (args.out / "control.json").open("x") as f:
        json.dump(dict(inputs=inputs, trials=trials, comparison=comparison), f, indent=2, allow_nan=False)
    print(json.dumps(comparison))
    if args.mode == "both" and not comparison["reproduced"]:
        raise SystemExit("deterministic replay diverged")


if __name__ == "__main__":
    main()
