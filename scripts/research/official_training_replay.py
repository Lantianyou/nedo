"""Independent A/A training runs. Optional research recipe with a third, resumed process."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from research.official_lopt.protocol import PINS, ROOT, parse, sha, validate_source
from research.official_lopt.sampling import Exposure, training_inputs


def _with_requeried_body(restore):
    """Diagnostic intervention. Leave the saved cloth pairs, gradient cache and all other fields intact."""
    from nedo.train.pool import cpu_fields

    def replace_body(pool, rows):
        updated = [
            dict(row, body=cpu_fields(ep.state.body_contact)) for ep, row in zip(pool.episodes, rows, strict=True)
        ]
        return restore(pool, updated)

    return replace_body


def _research(tmp, arch, steps, cut, resume, requery_body):
    from research.official_lopt import recipe, train, training_log

    argv = recipe.train_args(dict(arch=arch, post_rms=False), 317, steps)
    if cut:
        argv[argv.index("--save-every") + 1] = str(cut)
    if resume:
        argv.extend(["--resume", str(resume)])
    base = train._save_payload

    def save(out, **kwargs):
        path = base(out, **kwargs)
        if kwargs["step"] == cut:
            shutil.copyfile(out / "checkpoint.pt", tmp.parent / "cut.pt")
        return path

    restore = train.prepared.restore
    with (
        patch.object(sys, "argv", ["train", *argv, "--out", str(tmp)]),
        patch.object(train, "_save_payload", save),
        patch.object(train.prepared, "restore", _with_requeried_body(restore) if requery_body else restore),
    ):
        train.main()
    training_log.audit(tmp)
    return tmp / "checkpoint.pt"


def worker(folder, steps, mode, arch=None, cut=0, resume=None, requery_body=False):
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
    start = cut if resume else 0
    trace = []
    exposure = Exposure()
    iterate = batch.TrainingBatch.iterate_and_backward
    step = runner.GraphedOptimizers.step
    reset = runner.EpisodePool.reset

    def observe(self, episodes, selected, **kwargs):
        before = {i: (episodes[i], episodes[i].state.frame, episodes[i].state.iteration) for i in selected}
        row = dict(
            step=start + len(trace) + 1,
            selected=selected,
            exposure=exposure.fingerprint(before),
            weights=_hash(*self.network.parameters()),
            mass=_hash(*(episodes[i].solver.model.vertex_mass for i in selected)),
            candidate=_hash(*(episodes[i].state.candidate for i in selected)),
            resets=[],
        )
        if arch:
            row["body"] = _hash(*(t for i in selected for t in vars(episodes[i].state.body_contact).values()))
            row["cloth"] = _hash(
                *(t for i in selected for t in episodes[i].state.collision_snapshot.contacts.tensors())
            )
        if mode == "both":
            energy.step = row["step"]
        completed, losses, finite = iterate(self, episodes, selected, **kwargs)
        if arch:
            row["buckets"] = list(self._buckets)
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
    state = {}
    with (
        tempfile.TemporaryDirectory(dir=folder.parent) as tmp,
        patch.object(batch, "BatchedEnergy", energy),
        patch.object(batch.TrainingBatch, "iterate_and_backward", observe),
        patch.object(runner.GraphedOptimizers, "step", update),
        patch.object(runner.EpisodePool, "reset", record_reset),
    ):
        # steps only stops the official loop early. cfg.train.steps, LR, ramp,
        # RNG, episode pool, rejection handling and optimizer stay with runner.
        if arch:
            checkpoint = _research(Path(tmp), arch, steps, cut, resume, requery_body)
        else:
            checkpoint = runner.train(cfg, tmp, steps=steps)
        saved = load_checkpoint(checkpoint)
        resets = 0
        if arch:
            meta = parse((Path(tmp) / "meta.json").read_bytes())
            resets = meta["start_resets"]
            if meta["step"] != start or (resume and meta["resume_sha256"] != sha(resume)):
                raise ValueError("wrong restart point")
            info.update(
                arch=arch,
                config=meta["config"],
                model=meta["model_config"],
                provenance=saved["provenance"],
                optimizer_parameters=meta["optimizer_parameters"],
                cut=cut,
            )
            state = dict(ema=_hash(*saved["ema_state_dict"].values()), rng=_hash(saved["sampler_rng"]))
        if saved["step"] != steps or len(trace) != steps - start or any("updated" not in row for row in trace):
            raise ValueError("incomplete training trace")
        final = _hash(*saved["network"].values())
        if final != trace[-1]["updated"]:
            raise ValueError("checkpoint and final parameters disagree")
        events = [parse(line) for line in (Path(tmp) / "train.jsonl").read_text().splitlines()]
        if events[-1]["step"] != steps or events[-1]["resets"] != resets + sum(len(row["resets"]) for row in trace):
            raise ValueError("incomplete reset accounting")
    validate_source()
    errors = energy.errors if mode == "both" else []
    if mode == "both" and len(errors) < 2 * (steps - start):
        raise ValueError("missing same-input training reductions")
    with folder.open("x") as f:
        json.dump(
            dict(
                info=info,
                trace=trace,
                final=final,
                events=events,
                state=state,
                start_resets=resets,
                requery_body=requery_body,
                reconstructed_contact_differences=meta["reconstructed_contact_differences"] if arch else None,
                parity_checks=len(errors),
                max_relative_error=max(errors, default=None),
            ),
            f,
            allow_nan=False,
            indent=2,
        )


def first_difference(left, right, steps, *, start=0):
    if left["info"] != right["info"]:
        raise ValueError("training inputs or runtime changed")
    for report in (left, right):
        rows = report["trace"]
        if (
            not rows
            or [r["step"] for r in rows] != list(range(start + 1, steps + 1))
            or report["final"] != rows[-1]["updated"]
        ):
            raise ValueError("incomplete training trace")
    for a, b in zip(left["trace"], right["trace"], strict=True):
        for key in (
            "selected",
            "exposure",
            "weights",
            "mass",
            "candidate",
            *(("body", "cloth", "buckets") if left["info"].get("arch") else ()),
            "accepted",
            "losses",
            "gradients",
            "updated",
            "resets",
        ):
            if a[key] != b[key]:
                return dict(step=a["step"], field=key)
    if left.get("state") != right.get("state"):
        return dict(step=steps, field="ema_or_sampler")
    return None


def resume_comparison(run, resumed, steps, cut):
    if not 0 < cut < steps or len(run["trace"]) != steps:
        raise ValueError("invalid cut")
    resets = sum(len(row["resets"]) for row in run["trace"][:cut])
    if resets != resumed["start_resets"]:
        raise ValueError("reset count changed at resume")
    difference = first_difference(dict(run, trace=run["trace"][cut:]), resumed, steps, start=cut)
    return dict(
        cut=cut,
        resets_before_cut=resets,
        first_difference=difference,
        final_weights_match=run["final"] == resumed["final"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--mode", choices=("native", "both"), default="both")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument(
        "--research-arch",
        choices=(
            "official",
            "equiv_v4",
            "equiv_v5",
            "equiv_v5_plain",
            "equiv_v5_gated",
            "equiv_v5_feedback",
            "equiv_v5_feedback_response_zero",
            "equiv_v5_feedback_response",
            "equiv_v5_feedback_response_level_zero",
            "equiv_v5_feedback_response_level",
        ),
    )
    p.add_argument("--resume-after", type=int, default=0)
    p.add_argument(
        "--compare-body-requery", action="store_true", help="also resume with only the recomputed body contacts"
    )
    p.add_argument(
        "--compare-mesh-origin", action="store_true", help="also resume without recreating the original BVH build pose"
    )
    p.add_argument("--restore", type=Path, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.resume_after and (not args.research_arch or not 0 < args.resume_after < args.steps):
        p.error("resume-after requires a research architecture and a step inside the run")
    if (args.compare_body_requery or args.compare_mesh_origin) and not args.resume_after:
        p.error("restore controls require resume-after")
    if args.worker:
        from research.official_lopt import prepared

        with patch.object(
            prepared, "restore_query", (lambda ep: None) if args.compare_mesh_origin else prepared.restore_query
        ):
            worker(
                args.out,
                args.steps,
                args.mode,
                args.research_arch,
                args.resume_after,
                args.restore,
                args.compare_body_requery,
            )
        return
    args.out.mkdir(parents=True, exist_ok=False)

    def run(name, *extra):
        target = args.out / f"{name}.json"
        cmd = [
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
        ]
        if args.research_arch:
            cmd.extend(["--research-arch", args.research_arch, "--resume-after", str(args.resume_after)])
        subprocess.run([*cmd, *extra], check=True)
        return parse(target.read_bytes())

    runs = [run("trial-1")]
    cut = args.out / "cut.pt"
    saved = args.out / "first-cut.pt"
    if args.resume_after:
        cut.rename(saved)
    runs.append(run("trial-2"))
    difference = first_difference(*runs, args.steps)
    resume = None
    if args.resume_after:
        cut.unlink()
        restored = run("resume", "--restore", str(saved))
        resume = resume_comparison(runs[0], restored, args.steps, args.resume_after)
        resume["checkpoint"] = sha(saved)
        resume["reconstructed_contact_differences"] = restored["reconstructed_contact_differences"]
        if args.compare_body_requery:
            altered = run("requery", "--restore", str(saved), "--compare-body-requery")
            resume["requery_body"] = resume_comparison(runs[0], altered, args.steps, args.resume_after)
        if args.compare_mesh_origin:
            altered = run("current-pose", "--restore", str(saved), "--compare-mesh-origin")
            resume["current_pose"] = resume_comparison(runs[0], altered, args.steps, args.resume_after)
        saved.unlink()
    result = dict(
        diagnostic_only=True,
        mode=args.mode,
        research_arch=args.research_arch,
        resume=resume,
        steps=args.steps,
        first_difference=difference,
        final_weights_match=runs[0]["final"] == runs[1]["final"],
        max_relative_errors=[r["max_relative_error"] for r in runs],
    )
    with (args.out / "comparison.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps(result))
    if args.mode == "both" and (difference or (resume and resume["first_difference"])):
        raise SystemExit("training prefix diverged")


if __name__ == "__main__":
    main()
