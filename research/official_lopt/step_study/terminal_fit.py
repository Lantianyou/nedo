"""Fit shared terminal parameters from exact gradients on synthetic solids."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from research.domain_study import synthetic_tet as tet
from research.official_lopt.step_study import history_eval, run
from research.official_lopt.step_study.terminal import TerminalHead


@torch.no_grad()
def prepare(net, rng, start, k, size=32):
    group = [tet.generate_synthetic_tet_episode(rng, i, run.DEVICE) for i in range(start, start + size)]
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

    def gradient(x):
        _, grad = tet.snh_tet_energy_and_grad(
            x, tets, dm, vol, mu, lam, mass, dt2, inertial, gravity, rest, tet_ids, ids, size
        )
        return grad.masked_fill(pinned[:, None], 0)

    def norm(g):
        return torch.segment_reduce(g.square().sum(-1), "sum", lengths=lengths, unsafe=True).clamp_min(1e-60).sqrt()

    for _ in range(k - 1):
        step, scale, h = net.forward_packed_raw(gradient(pos).float(), h, u, scale, pinned, lengths, ids, graph)
        x = torch.where(pinned[:, None], targets, pos + step)
        u = (x - pos).masked_fill(pinned[:, None], 0)
        pos = x
    proposal, _, raw = net.forward_packed_raw(gradient(pos).float(), h, u, scale, pinned, lengths, ids, graph)
    features = TerminalHead.features(raw, h, u, proposal, lengths)
    baseline = norm(gradient(pos + proposal))

    def objective(head, constant):
        factor = head(features * features.new_tensor([0, 0, 0, 0, 1]) if constant else features)
        return (norm(gradient(pos + proposal * factor[ids])) / baseline).log()

    return objective


def main():
    train, valid = [], []
    for i, key in enumerate(run.WEIGHTS["weights"]):
        net, _ = history_eval.load(key)
        net.enabled = False
        for label, store in [("train", train), ("validation", valid)]:
            rng = tet.make_synthetic_generator(912031 + i, "terminal-" + label)
            for k in (5, 10, 15, 30):
                store.append(prepare(net, rng, 32 * len(store), k))
    out = {}
    for constant in (False, True):
        head = TerminalHead().to(run.DEVICE)
        optimizer = torch.optim.Adam(head.parameters(), lr=0.05)
        for i in range(128):
            optimizer.zero_grad(set_to_none=True)
            train[(i * 7) % len(train)](head, constant).mean().backward()
            optimizer.step()
        with torch.no_grad():
            score = torch.cat([fn(head, constant) for fn in valid]).mean().exp().item()
        out["constant" if constant else "learned"] = dict(weight=head.weight.tolist(), ratio=score)
    print("TERMINAL", json.dumps(out, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
