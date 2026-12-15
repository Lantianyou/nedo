"""Fit cold-start policies to directional feedback. Never fit on held-out scenes.

Features are nested where possible. Static material channels differ by material
model, so the material control uses separately fitted in-domain regressors.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

COLUMNS = {
    "shape": (0, 1, 2, 3),
    "raw": (0, 1, 2, 3, 4),
    "mass": (0, 1, 2, 3, 4, 5, 10),
    "physical": (0, 1, 2, 3, 4, 5, 7, 8, 9, 10),
    "block": (0, 1, 2, 3, 4, 5, 6, 10),
    "response": (11, 12, 13),
    "ratio": (11,),
}


def load(root):
    summary = json.loads((root / "summary.json").read_text())
    plan = json.loads((root / "plan.json").read_text())
    if summary["failed"] or len(plan["points"]) != summary["succeeded"]:
        raise ValueError("Incomplete batch")
    rows = []
    seeds = set()
    grid = sha = None
    for point in plan["points"]:
        folder = root / point["name"]
        event = json.loads((folder / "exit.json").read_text())
        m = json.loads((folder / "profile_meta.json").read_text())
        if event["rc"] or event["job"] != summary["job"] or m["git_sha"] != summary["sha"]:
            raise ValueError("Mismatched execution")
        if m["seed"] in seeds or (grid is not None and (m["grid"] != grid or m["sha256"] != sha)):
            raise ValueError("Seed reuse or incompatible profile")
        seeds.add(m["seed"])
        grid, sha = m["grid"], m["sha256"]
        group = [json.loads(line) for line in (folder / "profiles.jsonl").read_text().splitlines()]
        if len(group) != m["count"] or len(set((v["family"], v["index"]) for v in group)) != len(group):
            raise ValueError("Incomplete profiles")
        rows.extend(dict(r, seed=m["seed"], split=m["split"]) for r in group)
    return rows, np.log(np.asarray(grid)), summary, sha


def evaluate_head(z, head):
    x = z[..., head["cols"]]
    if "matrix" in head:
        x = torch.tanh(x @ head["matrix"] + head["offset"])
    return x @ head["weight"] + head["bias"]


def tensors(model, device="cpu"):
    return {k: v if k == "cols" else torch.as_tensor(v, dtype=torch.float64, device=device) for k, v in model.items()}


def fit(rows, grid, mode, *, mlp=False, objective="work", seed=42):
    # Only gradient data. No energy, line minimizer or solver target enters the fit.
    x = torch.tensor([v["inputs"] for v in rows], dtype=torch.float64)[:, list(COLUMNS[mode])]
    mu = x.mean(0)
    std = x.std(0).clamp_min(1e-10)
    profiles = torch.tensor([v["profile"] for v in rows], dtype=torch.float64)
    if objective == "work":
        # Signed directional derivative, normalized to a cosine at each
        # measured point. Its zero is unchanged by the positive normalization.
        norm_d = torch.tensor([v["d_rms"] * math.sqrt(3 * v["meta"]["num_free"]) for v in rows], dtype=torch.float64)
        signal = profiles[:, :, 1] / (norm_d[:, None] * profiles[:, :, 2]).clamp_min(1e-30)
    elif objective == "residual":
        signal = torch.gradient(profiles[:, :, 2].clamp_min(1e-30).log(), dim=1)[0]
    else:
        raise ValueError(objective)
    torch.manual_seed(seed)
    net = (
        torch.nn.Sequential(torch.nn.Linear(x.shape[1], 24), torch.nn.Tanh(), torch.nn.Linear(24, 1))
        if mlp
        else torch.nn.Linear(x.shape[1], 1)
    ).double()
    opt = torch.optim.Adam(net.parameters(), lr=0.03)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 800)
    batch = torch.arange(len(x))
    for _ in range(800):
        pred = net((x - mu) / std).flatten()
        # Restrict the lookup to the sampled interval, never clip a prediction.
        loc = ((pred.detach() - grid[0]) / (grid[1] - grid[0])).clamp(0, len(grid) - 1)
        j = loc.long().clamp_max(len(grid) - 2)
        grad = signal[batch, j].lerp(signal[batch, j + 1], loc - j)
        opt.zero_grad(set_to_none=True)
        pred.backward(grad / len(rows))
        opt.step()
        sched.step()
    head = {"cols": list(COLUMNS[mode])}
    weights = list(net.parameters())
    matrix = weights[0].T / std[:, None]
    offset = weights[1] - mu @ matrix
    if mlp:
        head.update(matrix=matrix.tolist(), offset=offset.tolist())
        w, b = weights[2].flatten(), weights[3][0]
    else:
        w, b = matrix.flatten(), offset[0]
    head.update(weight=w.tolist(), bias=b.item())
    torch.testing.assert_close(evaluate_head(x_full(rows), tensors(head)), net((x - mu) / std).flatten())
    return head


def x_full(rows):
    return torch.tensor([v["inputs"] for v in rows], dtype=torch.float64)


def quantify(rows, grid, models):
    profile = np.array([v["profile"] for v in rows])
    e0 = np.array([v["e0"] for v in rows])
    e = profile[:, :, 0] - e0[:, None]
    g = profile[:, :, 2] / np.array([v["g0"] for v in rows])[:, None]
    ie = e.argmin(1)
    ig = g.argmin(1)
    i = np.arange(len(e))

    def quantiles(x):
        return np.quantile(x, [0, 0.05, 0.5, 0.95, 1]).tolist()

    def measure(s):
        idx = np.abs(s[:, None] - grid[None, :]).argmin(1)
        return dict(
            above_grid=int((s > grid[-1]).sum()),
            below_grid=int((s < grid[0]).sum()),
            within2=int((np.abs(s - grid[ie]) <= math.log(2) + 1e-10).sum()),
            factor=quantiles(np.exp(np.abs(s - grid[ie]))),
            energy_up=int((e[i, idx] > 1e-12 * np.maximum(1.0, np.abs(e0))).sum()),
            captured=quantiles(e[i, idx] / np.minimum(e[i, ie], -1e-30)),
            relative_gradient=quantiles(g[i, idx]),
        )

    m = {k: measure(evaluate_head(x_full(rows), tensors(head)).numpy()) for k, head in models.items()}
    m.update(original=measure(np.zeros(len(e))), min_e=measure(grid[ie]), min_g=measure(grid[ig]))
    return dict(
        n=len(e),
        non_descent=sum(v["dot"] >= 0 for v in rows),
        no_gain=int((e[i, ie] >= 0).sum()),
        e_boundary=int(((ie == 0) | (ie == len(grid) - 1)).sum()),
        g_boundary=int(((ig == 0) | (ig == len(grid) - 1)).sum()),
        a_energy=quantiles(np.exp(grid[ie])),
        dx_energy=quantiles(np.exp(grid[ie]) * np.array([v["d_rms"] for v in rows])),
        dx_original=quantiles([v["d_rms"] for v in rows]),
        a_gradient_over_energy=quantiles(np.exp(grid[ig] - grid[ie])),
        methods=m,
    )


def export(heads, train_seeds, sha):
    # Preserve full precision for extrapolation tests and include the controls.
    names = "shape_net raw_net mass_net physical_net block_net ratio_cloth response_cloth residual prior".split()
    return (
        json.dumps(dict(train_seeds=train_seeds, sha256=sha, heads={k: heads[k] for k in names}), allow_nan=False)
        + "\n"
    )


def experiment(root, out, split):
    rows, grid, meta, sha = load(root)
    heads = {}
    reports = {}
    for fam in ("proc_cloth", "tet"):
        train = [r for r in rows if r["split"] == "train" and r["family"] == fam]
        for mode in COLUMNS:
            for mlp in (False, True):
                if mode in ("ratio", "response") and mlp:
                    continue
                key = mode + ("_net" if mlp else "")
                heads.setdefault(key, {})[fam] = fit(train, grid, mode, mlp=mlp)
        if fam == "proc_cloth":
            for key in ("response", "ratio", "raw", "mass", "block"):
                heads[key + "_cloth"] = {"proc_cloth": heads[key][fam], "tet": heads[key][fam]}
            for mlp in (False, True):
                h = fit(train, grid, "response", objective="residual", mlp=mlp)
                heads["residual" + ("_net" if mlp else "")] = {f: h for f in ("proc_cloth", "tet")}
    prior = json.loads(Path(__file__).with_name("response.json").read_text())["weights"]
    heads["prior"] = {f: dict(cols=[11, 12, 13], weight=prior[:3], bias=prior[-1]) for f in ("proc_cloth", "tet")}
    for fam in ("proc_cloth", "tet"):
        test = [r for r in rows if r["split"] == split and r["family"] == fam]
        reports[fam] = quantify(test, grid, {k: v[fam] for k, v in heads.items()})
    train_seeds = sorted({r["seed"] for r in rows if r["split"] == "train"})
    out.mkdir(parents=True, exist_ok=True)
    record = dict(
        git_sha=meta["sha"],
        job=meta["job"],
        sha256=sha,
        split=split,
        train_seeds=train_seeds,
        wall_s=meta["wall_s"],
        results=reports,
    )
    (out / f"{split}.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    (out / "first_weights.json").write_text(export(heads, train_seeds, sha))
    (out / "heads.json").write_text(
        json.dumps(dict(train_seeds=train_seeds, sha256=sha, heads=heads), allow_nan=False, indent=2) + "\n"
    )
    for f, v in reports.items():
        print(f, v["n"], v["non_descent"], v["e_boundary"], v["g_boundary"], v["a_energy"])
        for k, a in v["methods"].items():
            print(
                f"{k:17} {a['within2']:4} {a['energy_up']:3} {a['factor'][2]:6.3f} {a['factor'][3]:7.2f} {a['captured'][2]:6.3f} {a['relative_gradient'][2]:6.3f}"
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--split", choices=("dev", "test"), default="dev")
    args = p.parse_args()
    torch.set_num_threads(1)
    experiment(args.root, args.out, args.split)
