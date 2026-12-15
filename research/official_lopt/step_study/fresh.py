"""External validity check after freezing the budget rule. No further training or selection."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from research.domain_study import synthetic_tet as tet
from research.official_lopt import matched_eval as ev
from research.official_lopt import protocol
from research.official_lopt.step_study import run
from research.official_lopt.step_study.boundary import BoundaryMinimal


def sample(net, group, k):
    (
        _,
        lengths,
        ids,
        tet_ids,
        pos,
        rest,
        tets,
        dm,
        vol,
        mu,
        lam,
        mass,
        dt2,
        gravity,
        inertial,
        pinned,
        targets,
        h,
        u,
        scale,
        graph,
    ) = tet._pack_synthetic_batch(group)

    def evaluate(x):
        energy, grad = tet.snh_tet_energy_and_grad(
            x, tets, dm, vol, mu, lam, mass, dt2, inertial, gravity, rest, tet_ids, ids, len(group)
        )
        return energy, grad.masked_fill(pinned[:, None], 0)

    def norm(g):
        return torch.segment_reduce(g.square().sum(-1), "sum", lengths=lengths, unsafe=True).sqrt().tolist()

    def solve(arm):
        x, prev, applied, logs = pos, h, u, scale
        for i in range(k):
            net.select_step(i, k, cold=True, arm=arm)
            step, logs, prev = net.forward_packed_raw(
                evaluate(x)[1].float(), prev, applied, logs, pinned, lengths, ids, graph
            )
            nxt = torch.where(pinned[:, None], targets, x + step)
            applied = (nxt - x).masked_fill(pinned[:, None], 0)
            x = nxt
        e, g = evaluate(x)
        return norm(g), e.tolist()

    e0, g0 = evaluate(pos)
    data = dict(e0=e0.tolist(), g0=norm(g0))
    for arm in ("base", "both", "repeat"):
        data[arm], data["energy_" + arm] = solve(arm)
    for j, ep in enumerate(group):
        yield dict(
            id=ep.episode_id,
            regime=ep.regime,
            hash=ep.initial_physics_sha256,
            k=k,
            **{a: b[j] for a, b in data.items()},
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--key", choices=run.WEIGHTS["weights"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    protocol.validate_source()
    assert "4090" in torch.cuda.get_device_name()
    spec = run.WEIGHTS["weights"][args.key]
    base, meta = ev._load_model(Path(spec["store"]), run.DEVICE, "ema", spec["step"])
    assert meta["checkpoint_sha256"] == spec["sha"]
    net = BoundaryMinimal(base)
    rng = tet.make_synthetic_generator(935563, "post-freeze-generalization")
    args.out.mkdir(exist_ok=True, parents=True)
    with torch.inference_mode(), (args.out / "rows.jsonl").open("x") as sink:
        for start in range(0, 512, 32):
            group = [tet.generate_synthetic_tet_episode(rng, i, run.DEVICE) for i in range(start, start + 32)]
            for k in (5, 10, 15, 30):
                for row in sample(net, group, k):
                    sink.write(json.dumps(dict(key=args.key, **row), allow_nan=False) + "\n")
            sink.flush()
    files = ("fresh.py", "boundary.py", "staged.py", "history.py", "terminal.py", "staged_weights.json", "weights.json")
    audit = dict(
        diagnostic_only=True,
        key=args.key,
        checkpoint=spec["sha"],
        source=protocol.PINS["source_sha256"],
        files={f: protocol.sha(HERE / f) for f in files},
        rows=protocol.sha(args.out / "rows.jsonl"),
    )
    (args.out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    main()
