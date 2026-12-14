"""Same-lease basketball control through two fresh, uninstrumented official CLIs.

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
    parse,
    passes_edges,
    plan_for,
    schedule,
    sha,
    validate_source,
)

CASE = "basketball"
SPEC = SCENES[CASE]
WEIGHTS = ROOT / "checkpoints/2026-12-08.pt"


def trial(folder: Path, plan: Path, steps: int) -> dict:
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
        try:
            subprocess.run(cmd, check=True)
        finally:
            for name in ("plan.yaml", "result.json", "metrics.jsonl"):
                if (work / name).exists():
                    shutil.copyfile(work / name, folder / name)
        result = parse((folder / "result.json").read_bytes())
        rows = [parse(line) for line in (folder / "metrics.jsonl").read_bytes().splitlines()]
        if (
            result["status"] != "complete"
            or result["case"] != CASE
            or result["failure"]
            or result["weights"] != str(WEIGHTS.resolve())
            or result["steps"] != steps
            or result["total_steps"] != steps
            or sha(folder / "plan.yaml") != sha(plan)
            or [r["step"] for r in rows] != schedule(steps, SPEC["check_stride"])
        ):
            raise ValueError("wrong CLI inputs or incomplete rollout")
        with np.load(work / "rollout.npz", allow_pickle=False) as f:
            saved = f["saved_steps"].tolist()
            if steps == SPEC["total_steps"]:
                native_checks(CASE, result, rows, saved)
            if saved != [0, *schedule(steps, SPEC["save_stride"])]:
                raise ValueError("incomplete saved trajectory")
            cloth, body = f["positions"], f["body_positions"]
            if any(len(a) != len(saved) or not np.isfinite(a).all() for a in (cloth, body)):
                raise ValueError("invalid trajectory")

            def digest(array):
                return hashlib.sha256(array.tobytes()).hexdigest()

            return dict(
                initial=digest(cloth[0]),
                first_saved=digest(cloth[1]),
                last=digest(cloth[-1]),
                body=digest(body),
                metrics_sha256=sha(folder / "metrics.jsonl"),
                maxima=native_maxima(rows),
                first_limit=next((r["step"] for r in rows if not passes_edges(r)), None),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", default=5280, type=int)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not SPEC["save_stride"] <= args.steps <= SPEC["total_steps"]:
        parser.error("invalid diagnostic length")
    sys.path.insert(0, str(ROOT))
    validate_source()
    original = plan_for(CASE)
    plan = original
    args.out.mkdir(parents=True, exist_ok=True)
    if args.steps != SPEC["total_steps"]:
        config = yaml.safe_load(original.read_text())
        for key in ("base_config", "sequence"):
            config[key] = str((original.parent / config[key]).resolve())
        config["steps"] = args.steps
        plan = args.out / original.name
        with plan.open("x") as f:
            yaml.safe_dump(config, f, sort_keys=False)
    inputs = dict(
        diagnostic_only=True,
        steps=args.steps,
        original_sha256=sha(original),
        plan_sha256=sha(plan),
        weights_sha256=sha(WEIGHTS),
        source_sha256=PINS["source_sha256"],
        assets=SPEC["assets"],
    )
    with (args.out / "inputs.json").open("x") as f:
        json.dump(inputs, f, indent=2)
    trials = [trial(args.out / f"trial-{i}", plan, args.steps) for i in (1, 2)]
    validate_source()
    if (
        sha(plan_for(CASE)) != inputs["original_sha256"]
        or sha(plan) != inputs["plan_sha256"]
        or any(trials[0][key] != trials[1][key] for key in ("body", "initial"))
    ):
        raise ValueError("inputs diverged")
    with (args.out / "control.json").open("x") as f:
        json.dump(dict(inputs=inputs, trials=trials), f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
