"""Run the locked budget-aware candidate and its exact base in alternating order."""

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
from research.official_lopt.step_study.boundary import BoundaryMinimal
from research.official_lopt.step_study.staged_eval import LIVE, PARTS, advance, live, snapshots

ARMS = ("base", "both")


def paired(solver, st, ctrl, k, *, net, frames):
    assert st.history is None
    solver.prepare(st, ctrl)
    output = dict(g0=float(run.gradient(solver, st).norm()), e0=run.energy(solver, st))
    arms = {}
    for tag in ARMS[:: (-1 if frames.index(st.frame) % 2 else 1)]:
        state = replace(st, history=st.history.clone())
        advance(solver, state, ctrl, k, net=net, arm=tag, cold=True)
        arms[tag] = dict(k=state.iteration, g=float(run.gradient(solver, state).norm()), e=run.energy(solver, state))
    assert st.iteration == 0
    return dict(**output, arms=arms)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--key", required=True)
    parser.add_argument("--part", required=True, choices=[*PARTS, *LIVE])
    parser.add_argument("--repeat", type=int, choices=range(4))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    assert (args.part in LIVE) == (args.repeat is not None)
    assert "4090" in torch.cuda.get_device_name()
    protocol.validate_source()
    from nedo.nn.fused import FusedOptimizer

    spec = PARTS.get(args.part, PARTS["development"])[args.key]
    base, meta = ev._load_model(Path(spec["store"]), run.DEVICE, "ema", spec["step"])
    assert meta["checkpoint_sha256"] == spec["sha"] and meta["n_params"] == 11667
    net = BoundaryMinimal(base)
    names = [LIVE[args.part]] if args.part in LIVE else ev.COLD_SCENES
    args.out.mkdir(exist_ok=True, parents=True)
    with (
        torch.inference_mode(),
        patch.object(FusedOptimizer, "supports", return_value=False),
        (args.out / "rows.jsonl").open("x") as sink,
    ):
        for name in names:
            states = snapshots(name)
            total = ev.SCENES[name]["total_steps"]
            trials = (
                [(100, tag) for tag in ARMS[:: (-1 if args.repeat % 2 else 1)]] if args.part in LIVE else [(100, None)]
            )
            if args.part == "development" and name in run.BEAMS:
                trials.extend([(200, None), (500, None)])
            for ratio, tag in trials:
                cfg, scene, solver = run.build(ev, name, net, ratio)
                print(name, ratio, tag, flush=True)
                fn = partial(paired, net=net, frames=protocol.frame_ids(total))
                with patch.object(run, "cold", fn):
                    if tag:
                        rows = live(scene, solver, cfg.physics.dt, states, net, tag, total)
                    else:
                        rows = run.frozen(scene, solver, cfg.physics.dt, states)
                    for row in rows:
                        sink.write(
                            json.dumps(
                                dict(key=args.key, scene=name, ratio=ratio, repeat=args.repeat, **row), allow_nan=False
                            )
                            + "\n"
                        )
                    sink.flush()
                del solver, scene
    files = (
        "run.py",
        "history.py",
        "history_eval.py",
        "confirm.py",
        "terminal.py",
        "staged.py",
        "staged_eval.py",
        "staged_weights.json",
        "boundary.py",
        "boundary_eval.py",
        "BOUNDARY.md",
        "sparse.json",
        "confirm_weights.json",
        "weights.json",
    )
    audit = dict(
        diagnostic_only=True,
        part=args.part,
        key=args.key,
        checkpoint=spec["sha"],
        source=protocol.PINS["source_sha256"],
        files={f: protocol.sha(HERE / f) for f in files},
        rows=protocol.sha(args.out / "rows.jsonl"),
    )
    (args.out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    main()
