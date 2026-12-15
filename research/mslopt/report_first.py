"""Strict paired diagnostics. Compare both equal updates and equal gradient calls."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from learn_first import load


def read(root):
    rows, logs, pmeta, sha = load(root / "profiles")
    cases = {(v["seed"], v["family"], v["index"]): v for v in rows if v["split"] == "test"}
    base = root / "confirm"
    plan = json.loads((base / "plan.json").read_text())
    batch = json.loads((base / "summary.json").read_text())
    if batch["failed"] or batch["succeeded"] != len(plan["points"]):
        raise ValueError("Partial run")
    head = hashlib.sha256(Path(__file__).with_name("first_weights.json").read_bytes()).hexdigest()
    aligned = defaultdict(dict)
    gdiff = ediff = fraction = 0.0
    for point in plan["points"]:
        path = base / point["name"]
        m = json.loads((path / "run_info.json").read_text())
        event = json.loads((path / "exit.json").read_text())
        if (
            event["job"] != batch["job"]
            or event["rc"]
            or m["git_sha"] != batch["sha"]
            or m["head_sha"] != head
            or m["sha256"] != sha
        ):
            raise ValueError("Inconsistent revision, weights or job")
        for line in (path / "rows.jsonl").read_text().splitlines():
            r = json.loads(line)
            idx = m["seed"], r["family"], r["index"]
            ref = cases[idx]
            if r["meta"] != ref["meta"] or idx in aligned[r["method"]]:
                raise ValueError("Case mismatch or duplicate")
            gdiff = max(gdiff, abs(r["g0"] / ref["g0"] - 1))
            ediff = max(ediff, abs(r["e0"] - ref["e0"]) / max(abs(ref["e0"]), 1))
            gain = ref["e0"] - min(t[0] for t in ref["profile"])
            fraction = max(fraction, abs(r["e0"] - ref["e0"]) / gain)
            aligned[r["method"]][idx] = r
    expect = {s for p in plan["points"] for s in p["args"][-1].split(",")}
    if (
        set(aligned) != expect
        or any(set(v) != set(cases) for v in aligned.values())
        or gdiff > 1e-4
        or fraction > 0.005
    ):
        raise ValueError(f"Pairing error {gdiff} {ediff}")
    return (
        dict(
            git_sha=batch["sha"],
            job=batch["job"],
            profiles=pmeta["job"],
            sha256=sha,
            head_sha=head,
            n=len(cases),
            wall_s=batch["wall_s"],
            gpu_s=batch["gpu_s"],
            gdiff=gdiff,
            ediff=ediff,
            max_initial_drift_over_gain=fraction,
        ),
        aligned,
        cases,
        logs,
    )


def get(rows, k):
    z = np.asarray([r["metrics"][str(k)] for r in rows], float)
    e = np.array([r["e0"] for r in rows])
    g = np.array([r["g0"] for r in rows])
    finite = np.isfinite(z).all(1)
    up = (z[:, 0] - e) > 1e-12 * np.maximum(1, np.abs(e))
    rel = np.where(finite, z[:, 1] / g, np.inf)
    success = finite & ~up & (rel <= 0.01)
    return (
        dict(
            n=len(rows),
            bad=int((~finite).sum()),
            up=int(up.sum()),
            hit=int(success.sum()),
            above1=int((rel > 1).sum()),
            med=float(np.median(rel)),
            p90=float(np.quantile(rel, 0.9)),
            pin=float(np.nanmax(z[:, 3])),
        ),
        rel,
        success,
    )


def compare(a, b, seeds):
    """Pair before aggregating. Bootstrap held-out seed groups, not variants."""
    ca, cb = a[2], b[2]
    delta = ca.astype(int) - cb.astype(int)
    d = np.array([delta[seeds == s].sum() for s in np.unique(seeds)])
    samples = np.random.default_rng(1208).choice(d, size=(10000, len(d))).sum(1)
    return dict(
        won=int((delta > 0).sum()),
        lost=int((delta < 0).sum()),
        hits_delta=int(delta.sum()),
        hits_ci=np.quantile(samples, [0.025, 0.975]).tolist(),
        per_seed=d.tolist(),
        lower_grad=int((a[1] < b[1]).sum()),
    )


def q(a):
    return np.quantile(a, [0.05, 0.5, 0.95]).tolist()


def report(root):
    info, aligned, cases, logs = read(root)
    for fam in ("all", "proc_cloth", "tet"):
        ids = sorted(i for i in cases if fam == "all" or i[1] == fam)
        seeds = np.array([idx[0] for idx in ids])
        curve = np.asarray([cases[idx]["profile"] for idx in ids])
        idx_e = curve[:, :, 0].argmin(1)
        idx_g = curve[:, :, 2].argmin(1)
        diff = np.array([cases[idx]["e0"] for idx in ids]) - curve[:, :, 0].min(1)
        if not (diff > 0).all():
            raise ValueError("Nonpositive reference gain")

        def rms(m, ids=ids):
            return np.asarray([aligned[m][i]["metrics"]["1"][2] for i in ids], float)

        methods = {}
        recs = {}
        print(fam, "up1 cap50 med1 up2 med2 | med8 med30 P90_30 hit30 up30 hit@30moves")
        for m, results in aligned.items():
            rows = [results[idx] for idx in ids]
            extra = rows[0]["observations"]
            assert all(x["observations"] == extra for x in rows)
            metrics = {}
            for b in (1, 2, 3, 5, 8, 15, 30):
                metrics[f"k{b}"] = get(rows, b)
                if b > extra:
                    metrics[f"g{b}"] = get(rows, b - extra)
            recs[m] = metrics
            measured = np.asarray(
                [x["e0"] - x["metrics"]["1"][0] if x["metrics"]["1"][0] is not None else -np.inf for x in rows]
            )
            captured = measured / diff
            dx = rms(m)
            ref = np.exp(logs[idx_e]) * np.asarray([cases[i]["d_rms"] for i in ids])
            ratios = dx / ref
            w = {k: v[0] for k, v in metrics.items()}
            w.update(
                extra=extra,
                hessian=rows[0]["hessian"],
                policy_energy=rows[0]["policy_energy"],
                captured=q(captured),
                above90=int((captured >= 0.9).sum()),
                dx=q(dx),
                delta_vs_work=q(dx / rms("work")),
                factor=q(np.maximum(ratios, 1 / ratios)),
                first_bad=int((~np.isfinite(dx)).sum()),
                within2=int(((ratios >= 0.5) & (ratios <= 2)).sum()),
            )
            methods[m] = w
            print(
                f"{m:10} {w['k1']['up']:3} {w['captured'][1]:6.3f} {w['k1']['med']:5.2f} {w['k2']['up']:3} {w['k2']['med']:5.2f} | {w['g8']['med']:.4g} {w['g30']['med']:.4g} {w['g30']['p90']:.4g} {w['g30']['hit']:3} {w['g30']['up']:3} {w['k30']['hit']:3}"
            )
        paired = {}
        for m, a in recs.items():
            for ref in ("bare", "work", "work2", "prior2"):
                if m != ref:
                    paired[f"{m}/{ref}"] = {k: compare(a[k], recs[ref][k], seeds) for k in ("g8", "g30")}
        info[fam] = dict(
            n=len(ids),
            direction_fail=sum(cases[idx]["dot"] >= 0 for idx in ids),
            a_energy=q(np.exp(logs[idx_e])),
            a_gradient_over_energy=q(np.exp(logs[idx_g] - logs[idx_e])),
            methods=methods,
            paired=paired,
        )
    info["explosions"] = sum(w["k30"]["bad"] for w in info["all"]["methods"].values())

    def strict(v):
        if isinstance(v, dict):
            return {k: strict(z) for k, z in v.items()}
        if isinstance(v, list):
            return [strict(z) for z in v]
        return None if isinstance(v, float) and not math.isfinite(v) else v

    (root / "results.json").write_text(json.dumps(strict(info), allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    report(p.parse_args().root)
