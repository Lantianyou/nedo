"""Fit a one-observation cold start and a history-only second transition.

No loss labels or offline ray sweeps. Each training example uses a single
post-move gradient each epoch. Evaluation needs one trial only at step zero.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import unified_eval as ue
from response import features


def history(prev, g, last, d):
    """Dimensionless relative magnitudes and pairwise angles on four vectors."""
    vectors = torch.stack([prev, g, last, d]).flatten(1)
    norms = vectors.norm(dim=1).clamp_min(1e-15)
    scaled = vectors / norms[:, None]
    a, b, c, e = scaled.unbind()
    return torch.stack(
        [(norms[1] / norms[0]).log(), (norms[3] / norms[2]).log(), a @ b, a @ c, a @ e, b @ c, b @ e, c @ e]
    )


def get_grad(o, state, x):
    ev = o.evaluate_direct_step(state, x, need_energy=False)
    assert ev.direct_fast_path
    return ev.grad_f64


@torch.no_grad()
def collect(cases, net, first_weights, *, radius=None, constant=False):
    rows = []
    for case in cases:
        o = case.oracle
        state = o.make_physics_state(case.initial_positions, case.initial_velocity)
        x = state.x
        g = get_grad(o, state, x)
        zero = torch.zeros_like(g, dtype=torch.float32)
        log = zero.new_full((1, 3), math.log(net.initial_scale if radius is None else radius))
        d, log = net(g.float(), zero, zero, log, o.pinned, o.direct_graph, 0)
        if constant:
            rows.append((o, state, x, d.double(), g.new_zeros(1)))
            continue
        z = features(g, d.double(), get_grad(o, state, x + d.double()) - g)[:3]
        if first_weights is not None:
            s = (z @ first_weights[:-1] + first_weights[-1]).float()
            last = d * s.exp()
            x = x + last.double()
            prev, g = g, get_grad(o, state, x)
            d, _ = net(g.float(), prev.float(), last, log + s, o.pinned, o.direct_graph, 1)
            z = history(prev, g, last.double(), d.double())
        rows.append((o, state, x, d.double(), z))
    return rows


def fit(rows, epochs, seed):
    torch.manual_seed(seed)
    z = torch.stack([r[-1] for r in rows])
    mu = z.mean(0)
    std = z.std(0).clamp_min(1e-10)
    z = (z - mu) / std
    design = torch.cat([z, torch.ones_like(z[:, :1])], 1)
    w = torch.zeros(design.shape[1], device=z.device, dtype=z.dtype, requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.055)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    errors = []
    for _ in range(epochs):
        vals = []
        for indices in torch.randperm(len(rows)).split(32):
            opt.zero_grad(set_to_none=True)
            logscale = design[indices] @ w
            grad = []
            with torch.no_grad():
                for j, s in zip(indices.tolist(), logscale, strict=True):
                    o, state, x, d, _ = rows[j]
                    g = get_grad(o, state, x + s.exp() * d)
                    grad.append((g * d).sum() / (g.norm() * d.norm()).clamp_min(1e-30))
            work = torch.stack(grad)
            logscale.backward(work / len(grad))
            opt.step()
            vals.append(work.abs().mean())
        sched.step()
        errors.append(float(torch.stack(vals).mean()))
    weight = w.detach()[:-1] / std
    return torch.cat([weight, (w.detach()[-1] - weight @ mu).view(1)]), errors


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--train-seed", type=int, default=75317)
    p.add_argument("--epochs", type=int, default=64)
    p.add_argument("--learn-radius", action="store_true")
    a = p.parse_args()
    device = torch.device("cuda")
    spec = ue.build_solver(variant="1208", device=device, inputs_dir=a.inputs)
    net = spec.solver.direct_model
    seeds = json.loads(Path(__file__).with_name("first_weights.json").read_text())["train_seeds"]
    cases = []
    for seed in seeds:
        torch.manual_seed(seed)
        cases.extend(
            ue.build_eval_cases(device, count=32, seed=seed, families=("proc_cloth",), no_ls=True, prefer_direct=True)
        )
    radius = None
    if a.learn_radius:
        # Fit the shared log radius before fitting conditional feedback.
        # Start at unit scale. No imported initial distance or teacher label.
        param, _ = fit(collect(cases, net, None, radius=1.0, constant=True), a.epochs, a.train_seed)
        radius = math.exp(float(param[-1]))
    cold, err1 = fit(collect(cases, net, None, radius=radius), a.epochs, a.train_seed)
    memory, err2 = fit(collect(cases, net, cold, radius=radius), a.epochs, a.train_seed)
    result = dict(
        train_seeds=seeds,
        n=len(cases),
        sha256=spec.checkpoint_sha256,
        train_seed=a.train_seed,
        epochs=a.epochs,
        first=cold.tolist(),
        second=memory.tolist(),
        mean_abs_cosine=[[err1[0], err1[-1]], [err2[0], err2[-1]]],
    )
    if radius is not None:
        result["radius"] = radius
    a.out.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
