"""Post hoc matched-budget check. Run once on a leased GPU, independently of main scores."""

from __future__ import annotations

import json
import sys
from unittest.mock import patch

import run
import torch

BUDGETS = (5, 10, 15, 20, 30)
SCENES = (*run.BEAMS, "teapot-flat", "teapot-random", "jump")


def sweep(solver, st, ctrl, _k):
    solver.prepare(st, ctrl)
    p = run.proposal(solver, st)
    g = p[0]
    start = run.branch(solver, st, ctrl, p)
    a = run.first_scale(g, run.gradient(solver, start) - g, p[2])
    result = {"g0": float(g.norm()), "a": float(a), "path": {}}
    # Identical first proposal, same physical update with or without log-scale correction.
    for label, path in (
        ("N", start),
        ("A", run.branch(solver, st, ctrl, p, a, True)),
        ("H", run.branch(solver, st, ctrl, p, a, False)),
    ):
        for k in BUDGETS:
            run.advance(solver, path, ctrl, k - 1)
            q = run.proposal(solver, path)
            full = run.branch(solver, path, ctrl, q)
            gt = run.gradient(solver, full)
            b = run.last_scale(q[0], gt - q[0])
            alt = run.branch(solver, path, ctrl, q, b)
            rec = result["path"].setdefault(k, {})
            rec[label + "N"] = float(gt.norm())
            rec[label + "A"] = float(run.gradient(solver, alt).norm())
            path = full
    return result


def main():
    assert (run.TRAIN / ".nedo_sha").read_text().strip() == run.WEIGHTS["revision"]
    sys.path.insert(0, str(run.TRAIN))
    from research.official_lopt import matched_eval as ev
    from research.official_lopt import protocol

    from nedo.nn.fused import FusedOptimizer

    assert "4090" in torch.cuda.get_device_name()
    protocol.validate_source()
    print("HASH", protocol.sha(run.HERE / "run.py"), protocol.sha(run.HERE / "budget.py"), flush=True)
    with (
        torch.inference_mode(),
        patch.object(FusedOptimizer, "supports", return_value=False),
        patch.object(run, "cold", sweep),
    ):
        for name in SCENES:
            protocol.plan_for(name)
            ref = ev.REFERENCE / (name + ".pt")
            assert protocol.sha(ref) == ev.SCENES[name]["ref_sha256"]
            snapshots = torch.load(ref, map_location="cpu", weights_only=True)["snapshots"]
            assert [x["frame"] for x in snapshots] == protocol.frame_ids(ev.SCENES[name]["total_steps"])
            for key, spec in run.WEIGHTS["weights"].items():
                net, meta = ev._load_model(run.Path(spec["store"]), run.DEVICE, "ema", spec["step"])
                assert meta["checkpoint_sha256"] == spec["sha"]
                cfg, scene, solver = run.build(ev, name, net, 100 if name in run.BEAMS else None)
                for row in run.frozen(scene, solver, cfg.physics.dt, snapshots):
                    print("BUDGET", json.dumps(dict(key=key, scene=name, **row), allow_nan=False), flush=True)
                del solver, scene, net
    print("VERIFIED", flush=True)


if __name__ == "__main__":
    main()
