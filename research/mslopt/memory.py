"""Causal tests of optimizer memory on native, uncoupled procedural scenes.

Three different clocks matter. An iteration writes a spatial history, a frame
writes a scalar for the next solve, and a new scene clears both. Only actual
post-step gradients are used to write the frame memory. No objective values,
Hessian blocks, line search or acceptance controls enter a decision.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import NamedTuple

import torch
import unified_eval as ue
from response import predict_log_gain
from transition import fit, get_grad

RADIUS = json.loads(Path(__file__).with_name("radius.json").read_text())
TRAIN_SEEDS = [18392071 + i * 113 for i in range(8)]
# Indices in (read features, write features). A linear read with an additive
# memory allows the previous state to be reduced to a single scalar on write.
CHANNELS = {"present": [0, 1, 2], "length": [0, 1, 2, 3], "response": [0, 1, 2, 4, 5, 6, 7, 8], "minimal": [0, 5, 6]}


class State(NamedTuple):
    x: torch.Tensor
    g: torch.Tensor
    prev: torch.Tensor
    last: torch.Tensor
    log: torch.Tensor


def log_rms(t, n):
    return 0.5 * (t.square().sum().clamp_min(1e-30) / n).log()


def cosine(a, b):
    return (a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-30)


def read_features(g, d, n):
    return torch.stack([log_rms(g, n), log_rms(d, n), -cosine(g, d)])


def write_features(g, u, g_after, s, n):
    y = g_after - g
    return torch.stack([s.double(), log_rms(g, n), log_rms(u, n), log_rms(y, n), -cosine(g, u), cosine(y, u)])


def split_weights(values, mode, device):
    w = torch.zeros(10, dtype=torch.float64, device=device)
    w[CHANNELS[mode] + [9]] = w.new_tensor(values)
    return w[:3], w[3:9], w[9]


def start(o, st):
    g = get_grad(o, st, st.x)
    zero = torch.zeros_like(g, dtype=torch.float32)
    return State(st.x, g, zero, zero, zero.new_full((1, 3), math.log(RADIUS["radius"])))


def propose(o, net, state, i):
    return net(state.g.float(), state.prev, state.last, state.log, o.pinned, o.direct_graph, i)


def commit(o, st, a, d, log, s=None):
    if s is not None:
        d = d * s.float().exp()
        log = log + s.float()
    x = a.x + d.double()
    return State(x, get_grad(o, st, x), a.g.float(), (x - a.x).float(), log)


def observed(o, st, a, d, w):
    y = get_grad(o, st, a.x + d.double()) - a.g
    return predict_log_gain(a.g, d.double(), y, w[:4]).float()


def advance(o, st, a, dt):
    x = a.x.float()
    v = ((x - st.x_prev.float()) / dt).masked_fill(o.pinned[:, None], 0.0)
    return o.make_physics_state(x, v)


@torch.no_grad()
def anchor(c, net, w):
    """One shared native frame at 30 gradients, including its two probes."""
    o = c.oracle
    if not o._can_use_direct_fast_eval() or o.dat_enabled:
        raise ValueError("Single domain gradient-only scenes required")
    st = o.make_physics_state(c.initial_positions, c.initial_velocity)
    n = 3 * (~o.pinned).sum().clamp_min(1)
    a = start(o, st)
    initial = a
    prefix = [initial]
    for i in range(28):
        d, log = propose(o, net, a, i)
        s = observed(o, st, a, d, w) if i < 2 else None
        a = commit(o, st, a, d, log, s)
        if i < 2:
            prefix.append(a)
    if not bool(torch.isfinite(a.x).all() & torch.isfinite(a.g).all()):
        raise ValueError("Invalid reference state")
    first = prefix[1]
    # Scale controller is elementwise additive. Recover the applied gain for
    # the length-only control from its observed displacement and proposal.
    d0, _ = propose(o, net, initial, 0)
    gain = log_rms(first.last.double(), n) - log_rms(d0.double(), n)
    stored = write_features(initial.g, first.last.double(), first.g, gain, n)
    return st, prefix, a, stored


def train(args, net, w):
    rows = []
    for seed in TRAIN_SEEDS:
        torch.manual_seed(seed)
        cases = ue.build_eval_cases(
            w.device, count=32, seed=seed, families=("proc_cloth",), no_ls=True, prefer_direct=True
        )
        for c in cases:
            with torch.no_grad():
                o = c.oracle
                st, _, end, stored = anchor(c, net, w)
                nxt = advance(o, st, end, c.dt)
                a = start(o, nxt)
                d, _ = propose(o, net, a, 0)
                z = torch.cat([read_features(a.g, d.double(), 3 * (~o.pinned).sum()), stored])
                rows.append((o, nxt, a.x, d.double(), z[CHANNELS[args.mode]]))
    coeff, err = fit(rows, 64, args.seed)
    return dict(
        mode=args.mode, weights=coeff.tolist(), n=len(rows), train_seeds=TRAIN_SEEDS, mean_abs_cos=[err[0], err[-1]]
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--mode", required=True)
    p.add_argument("--count", type=int, default=16)
    a = p.parse_args()
    device = torch.device("cuda")
    spec = ue.build_solver(variant="1208", device=device, inputs_dir=a.inputs)
    if spec.checkpoint_sha256 != RADIUS["sha256"]:
        raise ValueError("Wrong backbone")
    w = torch.tensor(RADIUS["first"] + RADIUS["second"], device=device, dtype=torch.float64)
    a.out.mkdir(parents=True, exist_ok=True)
    net = spec.solver.direct_model
    result = train(a, net, w)
    result.update(
        sha=ue._git_head_short(), seed=a.seed, checkpoint=spec.checkpoint_sha256, device=torch.cuda.get_device_name()
    )
    (a.out / "memory.json").write_text(json.dumps(result, allow_nan=False, indent=2))
    print(result)


if __name__ == "__main__":
    main()
