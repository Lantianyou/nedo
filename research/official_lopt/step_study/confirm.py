"""Transfer one frozen head to new seeds and independently evolving beam simulations."""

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
from research.official_lopt.step_study.history import HistoryMinimal
from research.official_lopt.step_study.history_eval import snapshots

WEIGHTS = json.loads((HERE / "confirm_weights.json").read_text())
BIASES = {"base": None, "loose": 0, "strict": 8, "repeat": None, "minus4": 4, "minus12": 12}
LIVE = dict(zip(("mass", "stiffness"), run.BEAMS, strict=True))


@torch.no_grad()
def configure(net, tag="strict"):
    bias = BIASES[tag]
    net.enabled = bias is not None
    net.head.affine.copy_(net.head.affine.new_tensor(WEIGHTS["affine"]))
    if bias is not None:
        net.head.affine[0, 2].sub_(bias)
    return net


def paired(solver, st, ctrl, k, *, net, arms):
    solver.prepare(st, ctrl)
    output = dict(g0=float(run.gradient(solver, st).norm()), e0=run.energy(solver, st))
    endpoints = {}
    for tag in arms:
        configure(net, tag)
        state = replace(st, history=st.history.clone())
        run.advance(solver, state, ctrl, k)
        endpoints[tag] = dict(
            k=state.iteration, g=float(run.gradient(solver, state).norm()), e=run.energy(solver, state)
        )
    assert st.iteration == 0
    return dict(**output, arms=endpoints)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--key", required=True)
    parser.add_argument("--part", choices=["short", "development", *LIVE], required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    assert "4090" in torch.cuda.get_device_name()
    protocol.validate_source()
    from nedo.nn.fused import FusedOptimizer

    spec = (WEIGHTS["short"] if args.part == "short" else run.WEIGHTS["weights"])[args.key]
    base, meta = ev._load_model(Path(spec["store"]), run.DEVICE, "ema", spec["step"])
    assert meta["checkpoint_sha256"] == spec["sha"] and meta["n_params"] == 11667
    net = HistoryMinimal(base)
    names = [LIVE[args.part]] if args.part in LIVE else ev.COLD_SCENES
    arms = list(BIASES)[: 6 if args.part == "development" else 4]
    args.out.mkdir(exist_ok=True, parents=True)
    with (
        torch.inference_mode(),
        patch.object(FusedOptimizer, "supports", return_value=False),
        patch.object(run, "cold", partial(paired, net=net, arms=arms)),
        (args.out / "rows.jsonl").open("x") as sink,
    ):
        for name in names:
            states = snapshots(name)
            ratios = [100, 200, 500] if name in run.BEAMS and args.part == "development" else [100]
            for ratio in ratios:
                print(args.key, name, ratio, flush=True)
                cfg, scene, solver = run.build(ev, name, net, ratio)
                for arm in arms if args.part in LIVE else [None]:
                    if arm:
                        configure(net, arm)
                        rows = run.rollout(scene, solver, cfg.physics.dt, states, arm, ev.SCENES[name]["total_steps"])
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
            for f in ("run.py", "history.py", "history_eval.py", "confirm.py", "CONFIRM.md", "confirm_weights.json")
        },
        rows=protocol.sha(args.out / "rows.jsonl"),
    )
    (args.out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    main()
