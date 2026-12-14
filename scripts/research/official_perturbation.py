"""Measure the response to one FP32 perturbation in a deterministic official basketball rollout."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from research.official_lopt.perturbation import difference, shift_ulps, summarize
from research.official_lopt.protocol import PINS, ROOT, plan_for, sha, validate_source
from scripts.research import official_checkpoint, official_cli_control, official_determinism
from scripts.research.official_checkpoint import (
    add_checkpoint_args,
    load_verified_checkpoint,
    parse_checkpoint_args,
    release_spec,
    verify_checkpoint_unchanged,
)
from scripts.research.official_cli_control import CASE, SPEC, compare, diagnostic_plan, inspect_rollout


def write(path, data):
    staging = path.with_suffix(".partial")
    with staging.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
    staging.rename(path)


def array(tensor):
    return tensor.detach().cpu().numpy().copy()


def digest(values):
    return hashlib.sha256(values.tobytes()).hexdigest()


def verify_pair(base, trial, *, zero):
    if trial["state_before"] != base["state_before"]:
        raise ValueError("state mismatch before injection")
    comparison = compare(base["rollout"], trial["rollout"])
    if comparison["mass_changed"]:
        raise ValueError("mass mismatch")
    if zero and (
        not comparison["reproduced"]
        or trial["trace_sha256"] != base["trace_sha256"]
        or trial["injection"] != base["injection"]
    ):
        raise ValueError("zero control diverged")
    if not zero and not trial["injection"]["changed_components"]:
        raise ValueError("ineffective injection")


def run_trial(args, plan, name, ulps, reference, checkpoint=None):
    import infer
    import torch
    from research.official_lopt.reference import _hash

    from nedo.solver.solver import Solver

    spec = release_spec() if checkpoint is None else checkpoint
    torch.manual_seed(317)
    folder = args.out / name
    folder.mkdir()
    frames, iterations = [], []
    reorder, finish, iterate = infer.reorder_scene, Solver.finish, Solver.iterate
    original_ids = None
    state_before = injection = None
    scale = None

    def observe_order(scene):
        nonlocal original_ids
        perm, inv = reorder(scene)
        original_ids = np.arange(len(scene.positions)) if perm is None else array(perm)
        if not np.array_equal(np.sort(original_ids), np.arange(SPEC["verts"])):
            raise ValueError("invalid vertex permutation")
        return perm, inv

    def record(step, iteration, tensors, **stats):
        row = dict(step=step, iteration=iteration, **stats)
        for key, value in tensors.items():
            current = array(value)
            addr = step, iteration, key
            if name == "baseline":
                reference[addr] = current
            before = reference[addr]
            ids = None if key == "log_scale" else original_ids
            if not np.isfinite(current).all():
                raise ValueError(f"nonfinite {key} at step {step}, iteration {iteration}")
            if (name == "zero" or step < args.inject_step) and before.tobytes() != current.tobytes():
                raise ValueError(f"{name} drift in {key} at step {step}, iteration {iteration}")
            if key == "log_scale":
                row[key] = dict(max_abs=float(np.abs(current.astype(np.float64) - before).max()))
            else:
                row[key] = difference(before, current, ids)
            row[key]["sha256"] = digest(current)
        trace.write(json.dumps(row, allow_nan=False) + "\n")
        (iterations if iteration else frames).append(row)

    def inner(solver, state, *a, **kw):
        first = state.frame == args.inject_step and state.iteration == 0
        prediction = dict(candidate=state.candidate, inertial=state.inertial) if first else {}
        result = iterate(solver, state, *a, **kw)
        if state.frame == args.inject_step:
            h = result.history
            record(
                state.frame + 1,
                state.iteration + 1,
                dict(
                    **prediction,
                    positions=result.positions,
                    gradient=h.last_gradient,
                    update=h.last_update,
                    log_scale=h.log_scale,
                ),
            )
        return result

    def end(solver, state, **kw):
        nonlocal state_before, injection, scale
        inject = state.frame + 1 == args.inject_step
        dt = solver.model.config.dt
        if inject and name == "division":
            delta = state.candidate - state.positions
            divided = delta / torch.full_like(delta, dt)
        finish(solver, state, **kw)
        if inject:
            snap = state.collision_snapshot
            state_before = _hash(
                state.positions,
                state.velocity,
                state.previous_velocity,
                *vars(state.history).values(),
                snap.reference,
                *snap.contacts.tensors(),
                solver.model.pinned,
                torch.from_numpy(original_ids),
            )
            target = getattr(state, args.field)
            before = array(target)
            if name == "division":
                state.velocity = divided
            elif name != "baseline":
                shifted = shift_ulps(
                    before,
                    original_ids,
                    array(solver.model.pinned),
                    ulps=ulps,
                    seed=args.direction_seed,
                    vertex=args.vertex,
                )
                setattr(state, args.field, torch.from_numpy(shifted).to(target.device))
            after = array(getattr(state, args.field))
            injection = difference(before, after, original_ids)
            injection.update(before=digest(before), after=digest(after), dt=dt)
            scale = injection["rms"] * (dt if args.field == "velocity" else 1)
            write(folder / "injection.json", dict(state_before=state_before, injection=injection))
        ratios = solver.model.edge_ratios(state.positions)
        edge = array(solver.model.edges[ratios.argmax()]).astype(np.int64)
        record(
            state.frame,
            0,
            dict(positions=state.positions, velocity=state.velocity),
            edge_max=float(ratios.max()),
            bad_edge_fraction=float((ratios > 4).float().mean()),
            worst_edge=original_ids[edge].tolist(),
        )

    path = folder / "trace.jsonl"
    with (
        path.open("x", buffering=1) as trace,
        patch.object(infer, "reorder_scene", observe_order),
        patch.object(Solver, "iterate", inner),
        patch.object(Solver, "finish", end),
        tempfile.TemporaryDirectory() as tmp,
    ):
        work = Path(tmp) / "rollout"
        try:
            runtime = official_determinism.rollout("both", plan, work, eager=True, checkpoint=spec)
        finally:
            for item in ("result.json", "metrics.jsonl", "plan.yaml"):
                if (work / item).exists():
                    shutil.copyfile(work / item, folder / item)
        evidence = inspect_rollout(folder, work, plan, args.steps, runtime, weights=spec.weights)
    summary = summarize(
        frames,
        iterations,
        steps=args.steps,
        inject_step=args.inject_step,
        count=SPEC["iterations"],
        scale=scale,
    )
    for row in evidence["metrics"]:
        if any(row[k] != frames[row["step"] - 1][k] for k in ("edge_max", "bad_edge_fraction")):
            raise ValueError("edge observations disagree with official metrics")
    return dict(
        name=name,
        ulps=ulps,
        state_before=state_before,
        injection=injection,
        summary=summary,
        trace_sha256=sha(path),
        rollout=evidence,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--inject-step", type=int, default=2, help="change state once, after this step")
    parser.add_argument("--field", choices=("velocity", "positions"), default="velocity")
    parser.add_argument("--ulps", nargs="+", type=int, default=[1, 4, 16])
    parser.add_argument("--direction-seed", type=int, default=317)
    parser.add_argument("--vertex", type=int, help="restrict to one original, zero-based, free vertex")
    add_checkpoint_args(parser)
    args = parser.parse_args()
    if not 1 <= args.inject_step < args.steps <= SPEC["total_steps"]:
        parser.error("require 1 <= inject-step < steps <= scene length")
    if args.vertex is not None and not 0 <= args.vertex < SPEC["verts"]:
        parser.error("vertex outside the original mesh")
    if len(set(args.ulps)) != len(args.ulps) or not all(1 <= n <= 1024 for n in args.ulps) or args.direction_seed < 0:
        parser.error("use distinct 1..1024 ULP counts and a nonnegative direction seed")
    spec = parse_checkpoint_args(args, parser)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    sys.path.insert(0, str(ROOT))
    import torch
    import warp as wp
    from research.official_lopt import perturbation

    validate_source()
    original = plan_for(CASE)
    _, model_meta = load_verified_checkpoint(spec)
    args.out.mkdir(parents=True)
    plan = diagnostic_plan(original, args.out, args.steps, True)
    arms = {"baseline": None, "zero": 0}
    if args.field == "velocity" and args.vertex is None:
        arms["division"] = None
    arms.update({f"ulp-{n}": n for n in args.ulps})
    code_files = [
        __file__,
        perturbation.__file__,
        official_checkpoint.__file__,
        official_determinism.__file__,
        official_cli_control.__file__,
    ]
    if model_meta["arch"] != "official":
        code_files.append(str(official_checkpoint.MODELS_PATH))
    inputs = dict(
        diagnostic_only=True,
        native_unmodified_path=False,
        scene=CASE,
        steps=args.steps,
        inject_step=args.inject_step,
        field=args.field,
        vertex=args.vertex,
        direction_seed=args.direction_seed,
        seed=317,
        arms=arms,
        cuda_graph=False,
        source=PINS["source_sha256"],
        weights=model_meta["checkpoint_sha256"],
        weights_path=model_meta["weights"],
        weights_kind=model_meta["weights_kind"],
        step=model_meta["step"],
        arch=model_meta["arch"],
        backend=model_meta["expected_backend"],
        release_checkpoint=model_meta["is_release"],
        model=model_meta,
        assets=SPEC["assets"],
        original_sha256=sha(original),
        plan_sha256=sha(plan),
        code={f.name: sha(f) for f in map(Path, code_files)},
        torch=torch.__version__,
        warp=wp.__version__,
        numpy=np.__version__,
        cuda=torch.version.cuda,
        gpu=str(torch.cuda.get_device_properties(0).uuid),
        cublas=os.environ["CUBLAS_WORKSPACE_CONFIG"],
    )
    write(args.out / "inputs.json", inputs)
    reference, trials = {}, {}
    for name, ulps in arms.items():
        print(f"Starting {name}", flush=True)
        try:
            trial = run_trial(args, plan, name, ulps, reference, checkpoint=spec)
            write(args.out / name / "trial.json", trial)
            if name != "baseline":
                verify_pair(trials["baseline"], trial, zero=name == "zero")
        except Exception as error:
            write(args.out / "failure.json", dict(trial=name, error=f"{type(error).__name__}: {error}"))
            raise
        trials[name] = trial
        print(name, json.dumps(trial["summary"]), flush=True)
    validate_source()
    verify_checkpoint_unchanged(model_meta)
    if sha(plan_for(CASE)) != inputs["original_sha256"] or sha(plan) != inputs["plan_sha256"]:
        raise ValueError("plan changed during probe")
    if any(
        t["rollout"]["runtime"]["model"] != model_meta
        or t["rollout"]["runtime"]["backend"] != [model_meta["expected_backend"]]
        for t in trials.values()
    ):
        raise ValueError("trial runtime identity disagrees with verified checkpoint")
    write(args.out / "report.json", dict(inputs=inputs, zero_reproduced=True, trials=trials))


if __name__ == "__main__":
    main()
