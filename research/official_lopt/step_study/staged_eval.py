"""Independent controls for the cold and terminal phases. No trial gradient calls."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from research.official_lopt import matched_eval as ev
from research.official_lopt import protocol
from research.official_lopt.step_study import run
from research.official_lopt.step_study.confirm import LIVE, WEIGHTS, snapshots
from research.official_lopt.step_study.staged import StagedMinimal

PARTS = {
    "sparse": json.loads((HERE / "sparse.json").read_text()),
    "short": WEIGHTS["short"],
    "development": run.WEIGHTS["weights"],
}
ARMS = ("base", "terminal", "both", "repeat", "cold", "constant")


def advance(solver, st, ctrl, end, *, net, arm, cold):
    while st.iteration < end:
        net.select_step(st.iteration, solver.config.iterations, cold=cold, arm=arm)
        solver.accept(st, solver.iterate(st, ctrl, compute_energy=False))
    assert st.iteration == end


def paired(solver, st, ctrl, k, *, net):
    assert st.history is None
    solver.prepare(st, ctrl)
    output = dict(g0=float(run.gradient(solver, st).norm()), e0=run.energy(solver, st))
    endpoints = {}
    for arm in ARMS:
        state = replace(st, history=st.history.clone())
        advance(solver, state, ctrl, k, net=net, arm=arm, cold=True)
        endpoints[arm] = dict(
            k=state.iteration, g=float(run.gradient(solver, state).norm()), e=run.energy(solver, state)
        )
    assert st.iteration == 0
    return dict(**output, arms=endpoints)


def live(scene, solver, dt, states, net, arm, total):
    # run.rollout asserts that history is empty exactly at frame zero.
    original = run.proposal

    def proposal(solver, st):
        net.select_step(st.iteration, solver.config.iterations, cold=st.frame == 0, arm=arm)
        return original(solver, st)

    def interior(solver, st, ctrl, end):
        advance(solver, st, ctrl, end, net=net, arm=arm, cold=st.frame == 0)

    with patch.object(run, "proposal", proposal), patch.object(run, "advance", interior):
        # The old diagnostic accepts "both" to do *extra* physical trials.
        # It must always run its plain solver, independently of our model arm.
        for row in run.rollout(scene, solver, dt, states, "base", total):
            assert row["a"] == row["b"] == 1
            yield {**row, "arm": arm}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--key", required=True)
    parser.add_argument("--part", choices=[*PARTS, *LIVE], required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    assert "4090" in torch.cuda.get_device_name()
    protocol.validate_source()
    from nedo.nn.fused import FusedOptimizer

    spec = PARTS.get(args.part, PARTS["development"])[args.key]
    base, meta = ev._load_model(Path(spec["store"]), run.DEVICE, "ema", spec["step"])
    assert meta["checkpoint_sha256"] == spec["sha"] and meta["n_params"] == 11667
    net = StagedMinimal(base)
    names = [LIVE[args.part]] if args.part in LIVE else ev.COLD_SCENES
    args.out.mkdir(exist_ok=True, parents=True)
    with (
        torch.inference_mode(),
        patch.object(FusedOptimizer, "supports", return_value=False),
        patch.object(run, "cold", partial(paired, net=net)),
        (args.out / "rows.jsonl").open("x") as sink,
    ):
        for name in names:
            states = snapshots(name)
            ratios = [100, 200, 500] if name in run.BEAMS and args.part == "development" else [100]
            for ratio in ratios:
                print(args.key, name, ratio, flush=True)
                cfg, scene, solver = run.build(ev, name, net, ratio)
                for arm in ARMS[:4] if args.part in LIVE else [None]:
                    if arm:
                        rows = live(scene, solver, cfg.physics.dt, states, net, arm, ev.SCENES[name]["total_steps"])
                    else:
                        rows = run.frozen(scene, solver, cfg.physics.dt, states)
                    for row in rows:
                        sink.write(
                            json.dumps(dict(key=args.key, scene=name, ratio=ratio, **row), allow_nan=False) + "\n"
                        )
                    sink.flush()
                del solver, scene
    audit = dict(
        diagnostic_only=True,
        part=args.part,
        key=args.key,
        checkpoint=spec["sha"],
        source=protocol.PINS["source_sha256"],
        files={
            f: protocol.sha(HERE / f)
            for f in (
                "run.py",
                "history.py",
                "history_eval.py",
                "confirm.py",
                "terminal.py",
                "staged.py",
                "staged_eval.py",
                "staged_weights.json",
                "STAGED.md",
                "sparse.json",
                "confirm_weights.json",
                "weights.json",
            )
        },
        rows=protocol.sha(args.out / "rows.jsonl"),
    )
    (args.out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    main()
