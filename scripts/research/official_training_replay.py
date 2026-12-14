"""Two fresh, short A/A prefixes of the release trainer, with its full schedule intact."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from research.official_lopt.protocol import PINS, ROOT, parse, sha, validate_source
from research.official_lopt.sampling import Exposure, training_inputs


def worker(folder, steps, mode):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    sys.path.insert(0, str(ROOT))
    import torch
    import warp as wp
    from research.official_lopt.reference import _hash

    from nedo.config import load_checkpoint
    from nedo.train import batch, load_train_config, runner

    validate_source()
    plan = ROOT / "train.yaml"
    if sha(plan) != PINS["train_yaml_sha256"]:
        raise ValueError("wrong training plan")
    cfg = load_train_config(plan)
    if not 1 <= steps <= cfg.train.steps:
        raise ValueError("invalid diagnostic prefix")
    torch.use_deterministic_algorithms(mode == "both")
    energy = batch.BatchedEnergy
    if mode == "both":
        from scripts.research.official_training_energy import CheckedEnergy

        energy = CheckedEnergy
    trace = []
    exposure = Exposure()
    iterate = batch.TrainingBatch.iterate_and_backward
    step = runner.GraphedOptimizers.step
    reset = runner.EpisodePool.reset

    def observe(self, episodes, selected, **kwargs):
        before = {i: (episodes[i], episodes[i].state.frame, episodes[i].state.iteration) for i in selected}
        row = dict(
            step=len(trace) + 1,
            selected=selected,
            exposure=exposure.fingerprint(before),
            weights=_hash(*self.network.parameters()),
            mass=_hash(*(episodes[i].solver.model.vertex_mass for i in selected)),
            candidate=_hash(*(episodes[i].state.candidate for i in selected)),
            resets=[],
        )
        if mode == "both":
            energy.step = row["step"]
        completed, losses, finite = iterate(self, episodes, selected, **kwargs)
        if not finite or not completed or losses is None:
            raise ValueError(f"nonfinite or skipped step {row['step']}")
        row.update(accepted=[i for i, _ in completed], losses=_hash(losses))
        trace.append(row)
        return completed, losses, finite

    def update(self, gradients, divisor):
        row = trace[-1]
        row["gradients"] = _hash(*gradients)
        step(self, gradients, divisor)
        row["updated"] = _hash(*self.network.parameters())

    def record_reset(self, index, step):
        if step != trace[-1]["step"]:
            raise ValueError("reset outside observed step")
        trace[-1]["resets"].append(index)
        return reset(self, index, step)

    info = dict(
        source=PINS["source_sha256"],
        train_plan=sha(plan),
        data=training_inputs(cfg.data),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        cublas=os.environ["CUBLAS_WORKSPACE_CONFIG"],
        warp=wp.__version__,
        gpu=str(torch.cuda.get_device_properties(0).uuid),
        config=cfg.to_dict(),
        mode=mode,
        arithmetic=energy.arithmetic if mode == "both" else None,
        diagnostic_only=True,
        worker=sha(Path(__file__)),
        reductions=sha(Path(__file__).with_name("official_training_energy.py")) if mode == "both" else None,
    )
    with (
        tempfile.TemporaryDirectory() as tmp,
        patch.object(batch, "BatchedEnergy", energy),
        patch.object(batch.TrainingBatch, "iterate_and_backward", observe),
        patch.object(runner.GraphedOptimizers, "step", update),
        patch.object(runner.EpisodePool, "reset", record_reset),
    ):
        # steps only stops the official loop early. cfg.train.steps, LR, ramp,
        # RNG, episode pool, rejection handling and optimizer stay with runner.
        checkpoint = runner.train(cfg, tmp, steps=steps)
        saved = load_checkpoint(checkpoint)
        if saved["step"] != steps or len(trace) != steps or any("updated" not in row for row in trace):
            raise ValueError("incomplete training trace")
        final = _hash(*saved["network"].values())
        if final != trace[-1]["updated"]:
            raise ValueError("checkpoint and final parameters disagree")
        events = [parse(line) for line in (Path(tmp) / "train.jsonl").read_text().splitlines()]
        if events[-1]["step"] != steps or events[-1]["resets"] != sum(len(row["resets"]) for row in trace):
            raise ValueError("incomplete reset accounting")
    validate_source()
    errors = energy.errors if mode == "both" else []
    if mode == "both" and len(errors) < 2 * steps:
        raise ValueError("missing same-input training reductions")
    with folder.open("x") as f:
        json.dump(
            dict(
                info=info,
                trace=trace,
                final=final,
                events=events,
                parity_checks=len(errors),
                max_relative_error=max(errors, default=None),
            ),
            f,
            allow_nan=False,
            indent=2,
        )


def first_difference(left, right, steps):
    if left["info"] != right["info"]:
        raise ValueError("training inputs or runtime changed")
    for report in (left, right):
        rows = report["trace"]
        if not rows or [r["step"] for r in rows] != list(range(1, steps + 1)) or report["final"] != rows[-1]["updated"]:
            raise ValueError("incomplete training trace")
    for a, b in zip(left["trace"], right["trace"], strict=True):
        for key in (
            "selected",
            "exposure",
            "weights",
            "mass",
            "candidate",
            "accepted",
            "losses",
            "gradients",
            "updated",
            "resets",
        ):
            if a[key] != b[key]:
                return dict(step=a["step"], field=key)
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--mode", choices=("native", "both"), default="both")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.worker:
        worker(args.out, args.steps, args.mode)
        return
    args.out.mkdir(parents=True, exist_ok=False)
    runs = []
    for i in (1, 2):
        target = args.out / f"trial-{i}.json"
        subprocess.run(
            [
                sys.executable,
                "-u",
                "-m",
                "scripts.research.official_training_replay",
                "--worker",
                "--out",
                str(target),
                "--steps",
                str(args.steps),
                "--mode",
                args.mode,
            ],
            check=True,
        )
        runs.append(parse(target.read_bytes()))
    difference = first_difference(*runs, args.steps)
    result = dict(
        diagnostic_only=True,
        mode=args.mode,
        steps=args.steps,
        first_difference=difference,
        final_weights_match=runs[0]["final"] == runs[1]["final"],
        max_relative_errors=[r["max_relative_error"] for r in runs],
    )
    with (args.out / "comparison.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps(result))
    if args.mode == "both" and difference:
        raise SystemExit("training prefix diverged")


if __name__ == "__main__":
    main()
