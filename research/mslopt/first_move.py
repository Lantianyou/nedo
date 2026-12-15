"""Native counterfactual profiles for one fixed NeDO proposal per scene.

A sweep is a diagnostic, never a deployment procedure. Collect the energy,
gradient norm and signed directional gradient separately so the training
ablation need not see the energy minimum or a numerical-solver label.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import unified_eval as ue
from response import features

GRID = tuple(2.0 ** (j / 4) for j in range(-72, 45))


def stats(g, d, pin):
    """Summaries available from normalized gradients and d, plus absolute log RMS."""
    n = 3 * (~pin).sum().clamp_min(1)

    def log_rms(v):
        return 0.5 * (v.square().sum().clamp_min(1e-30) / n).log()

    lg, ld = log_rms(g), log_rms(d)
    cos = -(g * d).sum() / (g.norm() * d.norm()).clamp_min(1e-30)
    return torch.stack(
        [cos, ld, g.abs().amax().clamp_min(1e-30).log() - lg, d.abs().amax().clamp_min(1e-30).log() - ld, lg]
    )


def mass_features(oracle, d):
    diag = oracle.inertia_diag.double()
    w = d.square().sum(-1)
    return ((diag * w).sum() / w.sum().clamp_min(1e-30)).clamp_min(1e-30).log().reshape(1)


def block_feature(h6, d):
    """Diagonal blocks only. Explicitly charges a Hessian evaluation."""
    x, y, z = d.unbind(-1)
    packed = torch.stack([x * x, y * y, z * z, 2 * x * y, 2 * x * z, 2 * y * z], -1)
    return ((h6.double() * packed).sum() / d.square().sum().clamp_min(1e-30)).clamp_min(1e-30).log().reshape(1)


def physical(oracle, g):
    # Raw material labels are deliberately not mapped between physical domains.
    system = oracle.system
    if system.tet is None:
        m = system.cloth_model.material
        return g.new_tensor([m.tri_ke, m.tri_ka, m.edge_ke, system.dt]).log()
    t = system.tet
    return torch.stack(
        [t.tet_mu.double().mean(), t.tet_lam.double().mean(), t.tet_density.double().mean(), g.new_tensor(system.dt)]
    ).log()


@torch.no_grad()
def measure(case, net):
    o = case.oracle
    s = o.make_physics_state(case.initial_positions, case.initial_velocity)
    ev = o.evaluate(s, s.x, x_lag=s.x)
    g = ev.grad_f64
    zero = torch.zeros_like(g, dtype=torch.float32)
    d, _ = net(g.float(), zero, zero, zero.new_full((1, 3), math.log(net.initial_scale)), o.pinned, o.direct_graph, 0)
    d = d.double()
    free_grad = o.evaluate_direct_step(s, s.x, need_energy=False)
    assert free_grad.direct_fast_path

    # x, lagged geometry, inertia, active model, pins and direction never change.
    def sample(a):
        x = s.x + a * d
        v = o.evaluate_direct_step(s, x, need_energy=False).grad_f64
        e = o.system.energy_f64(x, s.inertial, s.x_prev)
        return torch.stack([e, (v * d).sum(), v.norm()])

    trial = o.evaluate_direct_step(s, s.x + d, need_energy=False).grad_f64
    z = torch.cat(
        [
            stats(g, d, o.pinned),
            mass_features(o, d),
            block_feature(ev.hess6_f32, d),
            physical(o, g),
            features(g, d, trial - g)[:3],
        ]
    )
    curve = torch.stack([sample(a) for a in GRID])
    if not bool(torch.isfinite(z).all() & torch.isfinite(curve).all()):
        raise ValueError(f"Non-finite first move profile {case.name}")
    return dict(
        family=case.family,
        index=case.sample_idx,
        meta=case.metadata,
        inputs=z.tolist(),
        e0=ev.energy,
        g0=float(g.norm()),
        dot=float((g * d).sum()),
        d_rms=float(z[1].exp()),
        fast_rel_diff=float((g - free_grad.grad_f64).norm() / g.norm().clamp_min(1e-30)),
        profile=curve.tolist(),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--count", type=int, default=32)
    p.add_argument("--families", default="proc_cloth,tet")
    p.add_argument("--split", choices=("train", "dev", "test"), required=True)
    a = p.parse_args()
    device = torch.device("cuda")
    spec = ue.build_solver(variant="1208", device=device, inputs_dir=a.inputs)
    torch.manual_seed(a.seed)
    cases = ue.build_eval_cases(
        device, count=a.count, seed=a.seed, families=ue.parse_families(a.families), no_ls=True, prefer_direct=True
    )
    a.out.mkdir(parents=True, exist_ok=True)
    info = dict(
        git_sha=ue._git_head_short(),
        seed=a.seed,
        split=a.split,
        grid=GRID,
        sha256=spec.checkpoint_sha256,
        count=len(cases),
        device=torch.cuda.get_device_name(),
    )
    (a.out / "profile_meta.json").write_text(json.dumps(info, allow_nan=False))
    with (a.out / "profiles.jsonl").open("w") as f:
        for c in cases:
            f.write(json.dumps(measure(c, spec.solver.direct_model), allow_nan=False) + "\n")
    print(info["count"], "complete")


if __name__ == "__main__":
    main()
