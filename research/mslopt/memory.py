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
from transition import fit, get_grad, history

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


ITERATIONS = ("kept", "no_prev", "no_step", "no_pair", "permuted", "unit_prev", "reset_log", "reset_all", "scale_only")
FRAMES = (
    "probe",
    "raw",
    "carry_all",
    "carry_log",
    "reuse",
    "unit",
    "present",
    "length",
    "response",
    "minimal",
    "swapped",
    "minimal_109",
    "minimal_257",
    "response_109",
    "response_257",
)


ORIENTATION = ("kept", "no_prev", "no_step", "permuted", "rotate", "global", "graph", "covariant", "units")


def half_turn(v, axis):
    """Preserve each vertex's norm and projection on its current gradient."""
    unit = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-30)
    return (2 * unit * (v.double() * unit).sum(-1, keepdim=True) - v.double()).to(v.dtype)


def orthogonal(a, pin):
    """Reflect across span{free mask, current gradient columns} on vertices.

    All means and cross-channel second moments of (g_now,g_old,u_old)
    are fixed. This intervention runs once and never changes the mesh.
    """
    x = torch.cat([(~pin).double()[:, None], a.g], 1)
    hist = torch.cat([a.prev, a.last], 1).double()
    projected = x @ (torch.linalg.pinv(x) @ hist)
    return (2 * projected - hist).float().masked_fill(pin[:, None], 0.0).chunk(2, dim=1)


def spatial_proposal(o, net, a, i, mode):
    if mode == "units":
        # Same history tensors expressed in different force units.
        return propose(o, net, a._replace(g=a.g * 8, prev=a.prev * 8), i)
    if mode == "covariant":
        # Permute axes in every input and then invert on the result.
        def cycle(t):
            return t.roll(1, -1)

        new = a._replace(g=cycle(a.g), prev=cycle(a.prev), last=cycle(a.last), log=cycle(a.log))
        d, s = propose(o, net, new, i)
        return d.roll(-1, -1), s.roll(-1, -1)
    if mode == "graph":
        # Reassign the complete input triplets on the original graph and undo
        # the permutation on d. The local vector triplets are unchanged.
        idx = (~o.pinned).nonzero().flatten()
        src = idx.roll(len(idx) // 2)

        def shift(t):
            return t.index_copy(0, idx, t[src])

        new = a._replace(g=shift(a.g), prev=shift(a.prev), last=shift(a.last))
        d, s = propose(o, net, new, i)
        return d.index_copy(0, src, d[idx]), s
    return propose(o, net, a, i)


def intervene(a, mode, pin):
    """One intervention before the third proposal. Keep the physical state fixed."""
    g, u, log = a.prev, a.last, a.log
    if mode in ("no_prev", "no_pair", "reset_all"):
        g = torch.zeros_like(g)
    if mode in ("no_step", "no_pair", "reset_all"):
        u = torch.zeros_like(u)
    if mode == "rotate":
        g, u = half_turn(g, a.g), half_turn(u, a.g)
    if mode == "global":
        g, u = orthogonal(a, pin)
    if mode == "unit_prev":
        g = g * (a.g.norm() / g.double().norm().clamp_min(1e-30)).float()
    if mode == "permuted":
        # Jointly move (g_prev,u_prev) by a cyclic half shift over free vertices.
        idx = (~pin).nonzero().flatten()
        src = idx.roll(len(idx) // 2)
        g = g.index_copy(0, idx, g[src])
        u = u.index_copy(0, idx, u[src])
    if mode in ("reset_log", "reset_all", "scale_only"):
        reset = torch.full_like(log, math.log(RADIUS["radius"]))
        if mode == "scale_only":
            # Hold the actual network input u / exp(log) constant.
            u = u * (reset - log).exp()
        log = reset
    return a._replace(prev=g, last=u, log=log)


def learnable(mode):
    if mode == "swapped":
        return "minimal_43"
    return mode + "_43" if mode in CHANNELS else mode


def read_gain(mode, stored, g, d, n, weights):
    if mode == "raw" or mode.startswith("carry"):
        return None
    if mode == "reuse":
        return stored[0]
    if mode == "unit":
        # Frozen constant-compliance control, no estimated coefficients.
        return log_rms(g, n) - log_rms(d, n) + stored[2] - stored[3]
    read, write, bias = weights[learnable(mode)]
    latent = write @ stored
    return read @ read_features(g, d, n) + latent + bias


def handoff(a, d, w):
    z = history(a.prev.double(), a.g, a.last.double(), d.double())
    return (z @ w[4:-1] + w[-1]).float()


def measure(o, st, a):
    e = o.system.energy_f64(a.x, st.inertial, st.x_prev)
    pin = ((a.x - st.x) * o.pinned[:, None]).abs().max()
    return torch.stack([e, a.g.norm(), a.x.abs().max(), pin])


def clean(arr):
    return {k: [v if math.isfinite(v) else None for v in row] for k, row in arr.items()}


def run_branch(o, st, initial, net, w, mode, *, frame=None, limit=30, pure=False):
    """K including all trials. Last gradient is for measurement only."""
    a = initial
    n = 3 * (~o.pinned).sum().clamp_min(1)
    data = {"base": measure(o, st, initial)}
    i = 0
    probes = 0
    if frame is None:
        a = intervene(a, mode, o.pinned)
        i, probes = 2, 0 if pure else 2
    else:
        end, stored, other, weights = frame
        if mode == "carry_all":
            a = a._replace(prev=end.prev, last=end.last, log=end.log)
        if mode == "carry_log":
            a = a._replace(log=end.log)
    while i + probes < limit:
        d, log = spatial_proposal(o, net, a, i, mode) if i == 2 else propose(o, net, a, i)
        s = None
        if i == 0 and frame is not None:
            if mode == "probe":
                s = observed(o, st, a, d, w)
                probes += 1
            else:
                s = read_gain(mode, other if mode == "swapped" else stored, a.g, d.double(), n, weights)
        if i == 1:
            s = handoff(a, d, w)
        a = commit(o, st, a, d, log, s)
        i += 1
        if i == (1 if frame is not None else 3):
            data["first"] = measure(o, st, a)
        if i == 2:
            data["second"] = measure(o, st, a)
        if i + probes in (8, 30):
            data[f"g{i + probes}"] = measure(o, st, a)
    return clean(dict(zip(data, torch.stack(list(data.values())).tolist(), strict=True)))


WRITES = ("probe", "response", "lock", "prime", "prime_lock", "carry_all", "pure_reset", "pure_carry")


def memory_controls(mode, step):
    """Primer observes once in the first follow-up frame. Lock stops writes."""
    if mode not in {*WRITES, "fresh2"}:
        raise ValueError(mode)
    primer = mode in ("prime", "prime_lock") and step == 0
    probes = 2 if mode == "fresh2" else int(primer or mode == "probe")
    read = mode in ("response", "lock", "prime", "prime_lock") and not primer
    write = mode in ("response", "prime") or primer
    return probes, read, write


def multi_frame(c, st, end, stored, net, w, weights, mode, frames):
    """Close the loop without a teacher. Each frame uses its own state."""
    o = c.oracle
    n = 3 * (~o.pinned).sum().clamp_min(1)
    carry = (end.prev, end.last, end.log)
    read, write, bias = weights["response_43"]
    latent = write @ stored
    physics = advance(o, st, end, c.dt)
    trace = []
    for frame_idx in range(frames):
        a = start(o, physics)
        before = measure(o, physics, a)
        if mode in ("carry_all", "pure_carry"):
            a = a._replace(prev=carry[0], last=carry[1], log=carry[2])
        if mode == "pure_reset":
            a = a._replace(log=torch.full_like(a.log, math.log(net.initial_scale)))
        count, do_read, do_write = memory_controls(mode, frame_idx)
        measures = [before]
        for i in range(30 - count):
            d, log = propose(o, net, a, i)
            gain = None
            if i < count:
                gain = observed(o, physics, a, d, w)
            elif i == 0 and do_read:
                gain = read @ read_features(a.g, d.double(), n) + latent + bias
            elif i == 1 and not mode.startswith("pure_"):
                gain = handoff(a, d, w)
            old = a
            a = commit(o, physics, a, d, log, gain)
            if i == 0 and do_write:
                latent = write @ write_features(old.g, a.last.double(), a.g, gain, n)
            if i == 0 or i + 1 + count in (8, 30):
                measures.append(measure(o, physics, a))
        values = clean(dict(zip(("base", "first", "g8", "g30"), torch.stack(measures).tolist(), strict=True)))
        trace.append(values)
        if any(any(v is None for v in row) or row[2] > 1e3 or row[3] > 1e-10 for row in values.values()):
            break
        if mode in ("carry_all", "pure_carry"):
            carry = (a.prev, a.last, a.log)
        physics = advance(o, physics, a, c.dt)
    return trace


@torch.no_grad()
def evaluate(args, net, w):
    if args.seed in TRAIN_SEEDS + RADIUS["train_seeds"]:
        raise ValueError("Overlapping seed")
    torch.manual_seed(args.seed)
    cases = ue.build_eval_cases(
        w.device, count=args.count, seed=args.seed, families=("proc_cloth", "tet"), no_ls=True, prefer_direct=True
    )
    heads = json.loads(Path(__file__).with_name("memory_weights.json").read_text())
    weights = {k: split_weights(v, k.split("_")[0], w.device) for k, v in heads.items()}
    anchors = [anchor(c, net, w) for c in cases]
    with (args.out / "branches.jsonl").open("w") as out:
        for j, (c, (st, prefix, end, stored)) in enumerate(zip(cases, anchors, strict=True)):
            o = c.oracle
            if args.mode in ("roll", "writes"):
                modes = WRITES if args.mode == "writes" else ("probe", "fresh2", "response", "carry_all")
                rows = {m: multi_frame(c, st, end, stored, net, w, weights, m, args.frames) for m in modes}
                swap = None
                e, g = measure(o, st, prefix[0])[:2].tolist()
            elif args.mode in ("orientation", "pure"):
                pure = args.mode == "pure"
                b = prefix[2]
                if pure:
                    b = prefix[0]._replace(log=torch.full_like(prefix[0].log, math.log(net.initial_scale)))
                    for i in range(2):
                        b = commit(o, st, b, *propose(o, net, b, i))
                rows = {m: run_branch(o, st, b, net, w, m, pure=pure) for m in ORIENTATION}
                swap = None
                e, g = measure(o, st, prefix[0])[:2].tolist()
            elif args.mode == "within":
                rows = {m: run_branch(o, st, prefix[2], net, w, m) for m in ITERATIONS}
                e, g = measure(o, st, prefix[0])[:2].tolist()
                swap = None
            else:
                nxt = advance(o, st, end, c.dt)
                a = start(o, nxt)
                swap = j // args.count * args.count + (j + args.count // 2) % args.count
                if cases[swap].family != c.family or j == swap:
                    raise ValueError("Shuffling must change the scene but preserve domain")
                ctx = (end, stored, anchors[swap][-1], weights)
                rows = {m: run_branch(o, nxt, a, net, w, m, frame=ctx) for m in FRAMES}
                e, g = measure(o, nxt, a)[:2].tolist()
            rec = dict(family=c.family, index=c.sample_idx, meta=c.metadata, swap=swap, rows=rows, e0=e, g0=g)
            out.write(json.dumps(rec, allow_nan=False) + "\n")
    return dict(mode=args.mode, n=len(cases), keys=list(rows), frames=args.frames)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument(
        "--mode", choices=(*CHANNELS, "within", "across", "pure", "orientation", "roll", "writes"), required=True
    )
    p.add_argument("--count", type=int, default=16)
    p.add_argument("--frames", type=int, default=8)
    a = p.parse_args()
    device = torch.device("cuda")
    spec = ue.build_solver(variant="1208", device=device, inputs_dir=a.inputs)
    if spec.checkpoint_sha256 != RADIUS["sha256"]:
        raise ValueError("Wrong backbone")
    w = torch.tensor(RADIUS["first"] + RADIUS["second"], device=device, dtype=torch.float64)
    a.out.mkdir(parents=True, exist_ok=True)
    net = spec.solver.direct_model
    result = train(a, net, w) if a.mode in CHANNELS else evaluate(a, net, w)
    result.update(
        sha=ue._git_head_short(), seed=a.seed, checkpoint=spec.checkpoint_sha256, device=torch.cuda.get_device_name()
    )
    (a.out / "memory.json").write_text(json.dumps(result, allow_nan=False, indent=2))
    print(result)


if __name__ == "__main__":
    main()
