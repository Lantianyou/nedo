"""Native fixed-direction first-move experiment with the 1208 recurrent state.

Each row is one uninterrupted trajectory. Diagnostics never decide a move.
All policy observations, including extra probes, are made on that trajectory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
import unified_eval as ue
from first_move import block_feature, mass_features, physical, stats
from learn_first import evaluate_head, tensors
from response import features

BUDGETS = (1, 2, 3, 4, 5, 6, 7, 8, 12, 13, 14, 15, 27, 28, 29, 30)
# Controller, active steps, synchronize memory, multiplier on initial proposal.
METHODS = {
    "bare": (None, 0, True, 1),
    "shape": ("shape_net", 1, True, 1),
    "raw": ("raw_net", 1, True, 1),
    "mass": ("mass_net", 1, True, 1),
    "material": ("physical_net", 1, True, 1),
    "block": ("block_net", 1, True, 1),
    "ratio": ("ratio_cloth", 1, True, 1),
    "work": ("response_cloth", 1, True, 1),
    "work2": ("response_cloth", 2, True, 1),
    "no_memory": ("response_cloth", 1, False, 1),
    "small": ("response_cloth", 1, True, 0.1),
    "large": ("response_cloth", 1, True, 10),
    "tiny": ("response_cloth", 1, True, 0.01),
    "huge": ("response_cloth", 1, True, 100),
    "residual": ("residual", 1, True, 1),
    "residual2": ("residual", 2, True, 1),
    "prior": ("prior", 1, True, 1),
    "prior2": ("prior", 2, True, 1),
    "secant": ("secant", 1, True, 1),
    "work3": ("response_cloth", 3, True, 1),
}


def correct(head, g, d, delta):
    z = features(g, d, delta)
    if head == "secant":
        # Unprotected numerical control. No cap or fallback on bad curvature.
        return (-(g * d).sum() / (delta * d).sum()).log()
    return z[:3] @ head["weight"] + head["bias"] if len(head["cols"]) == 3 else z[0] * head["weight"][0] + head["bias"]


def static(o, g, d, head, hessian):
    cols = head["cols"]
    # Missing observations are forbidden, not filled from the profile data.
    z = g.new_full((14,), float("nan"))
    z[:5] = stats(g, d, o.pinned)
    if 5 in cols:
        z[5:6] = mass_features(o, d)
    if 6 in cols:
        z[6:7] = block_feature(hessian, d)
    if 7 in cols:
        z[7:11] = physical(o, g)
    elif 10 in cols:
        z[10] = math.log(o.system.dt)
    return evaluate_head(z, head)


def adjust(d, log, s, sync):
    s = s.float()
    return d * s.exp(), log + s if sync else log


@torch.no_grad()
def rollout(case, net, method, heads):
    key, steps, sync, mult = METHODS[method]
    head = heads[key][case.family] if key not in (None, "secant") else key
    response = key == "secant" or (isinstance(head, dict) and 11 in head["cols"])
    o = case.oracle
    assert o._can_use_direct_fast_eval() and not o.dat_enabled
    state = o.make_physics_state(case.initial_positions, case.initial_velocity)
    x = state.x
    prev = last = torch.zeros_like(x, dtype=torch.float32)
    log = last.new_full((1, 3), math.log(net.initial_scale * mult))

    def grad(pos):
        ev = o.evaluate_direct_step(state, pos, need_energy=False)
        assert ev.direct_fast_path
        return ev.grad_f64

    def energy(pos):
        return o.system.energy_f64(pos, state.inertial, state.x_prev)

    e0 = energy(x)
    if key == "block_net":
        ev = o.evaluate(state, x, x_lag=x)
        g, h6 = ev.grad_f64, ev.hess6_f32
    else:
        g, h6 = grad(x), None
    g0 = g.norm()
    n = 3 * (~o.pinned).sum()
    measurements = []
    gains = []
    used = 0
    for i in range(max(BUDGETS)):
        d, log = net(g.float(), prev, last, log, o.pinned, o.direct_graph, i)
        if i < steps:
            if response:
                trial = grad(x + d.double())
                used += 1
                s = correct(head, g, d.double(), trial - g)
            else:
                s = static(o, g, d.double(), head, h6)
            gains.append(s)
            d, log = adjust(d, log, s, sync)
        x_new = x + d.double()
        last = (x_new - x).float()
        prev = g.float()
        x = x_new
        # Reuse this result for the next update. Only the final diagnostic
        # gradient is outside the policy budget.
        g = grad(x)
        if i + 1 in BUDGETS:
            measurements.append(
                torch.stack(
                    [
                        energy(x),
                        g.norm(),
                        last.double().norm() / n.sqrt(),
                        ((x - state.x) * o.pinned[:, None]).abs().max(),
                    ]
                )
            )
    mat = torch.stack(measurements).tolist()
    lg = torch.stack(gains).tolist() if gains else []

    def safe(v):
        return v if math.isfinite(v) else None

    return dict(
        method=method,
        family=case.family,
        index=case.sample_idx,
        meta=case.metadata,
        e0=float(e0),
        g0=float(g0),
        log_gain=[safe(v) for v in lg],
        observations=used,
        hessian=int(key == "block_net"),
        policy_energy=int(key == "block_net"),
        metrics={k: [safe(v) for v in row] for k, row in zip(BUDGETS, mat, strict=True)},
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--weights", type=Path, default=Path(__file__).with_name("first_weights.json"))
    p.add_argument("--count", type=int, default=32)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--methods", required=True)
    a = p.parse_args()
    weights = json.loads(a.weights.read_text())
    device = torch.device("cuda")
    methods = a.methods.split(",")
    spec = ue.build_solver(variant="1208", device=device, inputs_dir=a.inputs)
    if spec.checkpoint_sha256 != weights["sha256"] or a.seed in weights["train_seeds"]:
        raise ValueError("Overlapping seed or wrong backbone")
    heads = {k: {f: tensors(v, device) for f, v in rec.items()} for k, rec in weights["heads"].items()}
    torch.manual_seed(a.seed)
    cases = ue.build_eval_cases(
        device, count=a.count, seed=a.seed, families=("proc_cloth", "tet"), no_ls=True, prefer_direct=True
    )
    a.out.mkdir(parents=True, exist_ok=True)
    info = dict(
        seed=a.seed,
        git_sha=ue._git_head_short(),
        sha256=spec.checkpoint_sha256,
        head_sha=hashlib.sha256(a.weights.read_bytes()).hexdigest(),
        count=len(cases),
        methods=methods,
        device=torch.cuda.get_device_name(),
        fields=["energy", "grad", "dx_rms", "pin"],
    )
    (a.out / "run_info.json").write_text(json.dumps(info))
    with (a.out / "rows.jsonl").open("w") as f:
        for c in cases:
            for m in methods:
                r = rollout(c, spec.solver.direct_model, m, heads)
                f.write(json.dumps(r, allow_nan=False) + "\n")
    print(len(cases), methods, "complete")


if __name__ == "__main__":
    main()
