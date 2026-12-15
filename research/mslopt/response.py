"""Distill a global log-gain from short, first-order response observations.

Training labels use energies. The 4-parameter affine layer uses only normalized
gradient response and direction alignment. It has no acceptance test or gain cap.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch


def features(g, d, delta):
    """One log norm ratio, two directional cosines and a bias. No scene IDs."""
    # Reduce all five moments in a single tensor operation.
    products = torch.stack([g * g, delta * delta, d * d, g * d, delta * d])
    gg, yy, dd, gd, yd = products.flatten(1).sum(1).unbind()
    gg, yy, dd = gg.clamp_min(1e-30), yy.clamp_min(1e-30), dd.clamp_min(1e-30)
    return torch.stack(
        [0.5 * (gg.log() - yy.log()), -gd * torch.rsqrt(gg * dd), yd * torch.rsqrt(yy * dd), torch.ones_like(gg)]
    )


def predict_log_gain(g, d, delta, weights):
    return features(g, d, delta) @ weights


def fit(x, y):
    """Robust affine regression on the log scale. Entirely offline."""
    design = x.double()
    target = y.double()
    w = torch.linalg.lstsq(design, target, driver="gelsd").solution
    for _ in range(10):
        residual = design @ w - target
        weights = (0.05**2 + residual.square()).pow(-0.25)
        w = torch.linalg.lstsq(design * weights[:, None], target * weights, driver="gelsd").solution
    return w


@torch.no_grad()
def train(args):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import unified_eval as ue

    device = torch.device("cuda")
    spec = ue.build_solver(variant=args.variant, device=device, inputs_dir=args.inputs)
    net = spec.solver.direct_model
    assert net is not None
    torch.manual_seed(args.seed)
    cases = ue.build_eval_cases(
        device, count=args.count, seed=args.seed, families=("proc_cloth",), no_ls=True, prefer_direct=True
    )
    samples = []
    invalid = 0
    for case in cases:
        oracle = case.oracle
        phys = oracle.make_physics_state(case.initial_positions, case.initial_velocity)
        prev = last = torch.zeros_like(phys.x, dtype=torch.float32)
        log = last.new_full((1, 3), math.log(net.initial_scale))
        for i in range(args.steps):
            ev = oracle.evaluate_direct_step(phys, phys.x, need_energy=True)
            g = ev.grad_f64
            dx, next_log = net(g.float(), prev, last, log, oracle.pinned, oracle.direct_graph, i)
            d = dx.double()
            trial = oracle.evaluate_direct_step(phys, phys.x + d, need_energy=True)
            slope = (d * g).sum()
            # Offline parabolic energy teacher. Keep all valid labels, and count
            # every trajectory for which a positive finite teacher is undefined.
            denom = 2 * (trial.energy - ev.energy - slope)
            if not bool((denom > 0) & (slope < 0) & torch.isfinite(denom)):
                invalid += 1
                break
            gain = -slope / denom
            samples.append(torch.cat([features(g, d, trial.grad_f64 - g), gain.log().view(1)]))
            x = phys.x + gain * d
            last = (x - phys.x).float()
            prev = g.float()
            log = next_log + gain.log().float()
            phys.x = x
    values = torch.stack(samples).cpu()
    x, y = values[:, :-1], values[:, -1]
    w = fit(x, y)
    return dict(
        variant=args.variant,
        teacher_sha=spec.checkpoint_sha256,
        train_seed=args.seed,
        domain="proc_cloth",
        count=args.count,
        steps=args.steps,
        observations=len(samples),
        invalid=invalid,
        median_log_error=float((x @ w - y).abs().median()),
        weights=w.tolist(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variant", default="1208", choices=("1205", "1208"))
    parser.add_argument("--seed", type=int, default=634281)
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--steps", type=int, default=5)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    model = train(args)
    print(model)
    (args.out / "response.json").write_text(json.dumps(model, indent=2, allow_nan=False) + "\n")
