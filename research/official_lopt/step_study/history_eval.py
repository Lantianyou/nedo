"""Fit a new head per seed, then evaluate all arms at the default budget on the same frozen states."""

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
from research.official_lopt.step_study.fit import fit
from research.official_lopt.step_study.history import HistoryMinimal

ARMS = ("base", "init", "learned", "no_scale", "second", "repeat")


def paired(solver, st, ctrl, k, *, net, init, learned):
    net.enabled = False
    solver.prepare(st, ctrl)
    p = run.proposal(solver, st)
    first = run.branch(solver, st, ctrl, p)
    output = dict(g0=float(p[0].norm()), e0=run.energy(solver, st), g1=float(run.gradient(solver, first).norm()))
    arms = {}
    for tag in ARMS:
        net.head.affine.copy_(init if tag == "init" else learned)
        net.enabled = tag not in ("base", "repeat")
        net.write_scale = tag != "no_scale"
        state = replace(first, history=first.history.clone())
        run.advance(solver, state, ctrl, 2)
        if tag == "second":
            net.enabled = False
        g2 = float(run.gradient(solver, state).norm())
        run.advance(solver, state, ctrl, k)
        arms[tag] = dict(
            k=state.iteration, g2=g2, g=float(run.gradient(solver, state).norm()), e=run.energy(solver, state)
        )
    assert first.iteration == 1
    return dict(**output, arms=arms)


def load(key):
    assert "4090" in torch.cuda.get_device_name()
    protocol.validate_source()
    spec = run.WEIGHTS["weights"][key]
    base, meta = ev._load_model(Path(spec["store"]), run.DEVICE, "ema", spec["step"])
    assert meta["checkpoint_sha256"] == spec["sha"] and meta["n_params"] == 11667
    net = HistoryMinimal(base)
    assert sum(p.numel() for p in net.parameters() if p.requires_grad) == 6
    return net, spec


def snapshots(name):
    protocol.plan_for(name)
    path = ev.REFERENCE / (name + ".pt")
    assert protocol.sha(path) == ev.SCENES[name]["ref_sha256"]
    ref = torch.load(path, map_location="cpu", weights_only=True)
    frames = protocol.frame_ids(ev.SCENES[name]["total_steps"])
    assert ref["scene"] == name and [s["frame"] for s in ref["snapshots"]] == frames
    return ref["snapshots"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--key", required=True, choices=run.WEIGHTS["weights"])
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    net, spec = load(args.key)
    from nedo.nn.fused import FusedOptimizer

    args.out.mkdir(exist_ok=True, parents=True)
    init, learned, result = fit(net)
    print(learned.tolist(), flush=True)
    (args.out / "fit.json").write_text(json.dumps(result, allow_nan=False) + "\n")
    with (
        torch.inference_mode(),
        patch.object(FusedOptimizer, "supports", return_value=False),
        patch.object(run, "cold", partial(paired, net=net, init=init, learned=learned)),
        (args.out / "rows.jsonl").open("x") as sink,
    ):
        for name in ev.COLD_SCENES:
            print(args.key, name, flush=True)
            states = snapshots(name)
            cfg, scene, solver = run.build(ev, name, net, 100 if name in run.BEAMS else None)
            for row in run.frozen(scene, solver, cfg.physics.dt, states):
                sink.write(json.dumps(dict(scene=name, key=args.key, **row), allow_nan=False) + "\n")
            sink.flush()
            del solver, scene
    audit = dict(
        diagnostic_only=True,
        key=args.key,
        checkpoint=spec["sha"],
        source=protocol.PINS["source_sha256"],
        files={f: protocol.sha(HERE / f) for f in ("run.py", "fit.py", "history.py", "history_eval.py", "HISTORY.md")},
        rows=protocol.sha(args.out / "rows.jsonl"),
        fit=protocol.sha(args.out / "fit.json"),
    )
    (args.out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    main()
