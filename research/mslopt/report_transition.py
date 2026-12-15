"""Compare live cold-start policies on paired native scenes with charged probes."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from report_first import compare


def read(folder):
    plan = json.loads((folder / "plan.json").read_text())
    batch = json.loads((folder / "summary.json").read_text())
    if batch["failed"] or batch["succeeded"] != len(plan["points"]):
        raise ValueError("Incomplete experiment")
    weights = json.loads(Path(__file__).with_name("transition.json").read_text())
    methods = defaultdict(dict)
    for point in plan["points"]:
        p = folder / point["name"]
        event = json.loads((p / "exit.json").read_text())
        meta = json.loads((p / "study.json").read_text())
        if (
            event["job"] != batch["job"]
            or event["rc"]
            or meta["git_sha"] != batch["sha"]
            or meta["sha256"] != weights["sha256"]
        ):
            raise ValueError("Wrong job or checkpoint")
        a = meta["args"]
        name = ("r_" if a.get("learned_radius") else "") + a["method"] + str(a["steps"])
        if a["seed"] in weights["train_seeds"]:
            raise ValueError("Training seed reused")
        for line in (p / "rows.jsonl").read_text().splitlines():
            r = json.loads(line)
            k = r["k"]
            extra = {"online": a["steps"], "transition": 1, "learned": a["steps"]}.get(a["method"], 0)
            probes = min(k, extra)
            b = "k" + str(k) if k <= 2 else "g" + str(k + probes)
            key = a["seed"], r["family"], r["sample_idx"], b
            if key in methods[name]:
                raise ValueError("Duplicate row")
            t = r["telemetry"]
            if not r["failed"] and t["grad_evals"] != k + probes:
                raise ValueError(f"Unmatched gradient budget {name} {key} {t['grad_evals']}")
            if a["method"] != "ls" and (
                r["numerical_solver_used"]
                or r["global_cap_enabled"]
                or any(t[k] for k in ("full_evals", "energy_evals", "global_cap_applied", "line_search_calls"))
            ):
                raise ValueError("Hidden safeguards")
            methods[name][key] = r
    ref = methods["ls1"]
    n_budgets = len({k[3] for k in ref})
    expected = sum(
        json.loads((folder / p["name"] / "study.json").read_text())["args"]["count"] * 2 * n_budgets
        for p in plan["points"]
        if p["name"].startswith("ls1_")
    )
    if len(ref) != expected or any(set(v) != set(ref) for v in methods.values()):
        raise ValueError("Missing pairs")
    gd = ed = 0.0
    for v in methods.values():
        for k, r in v.items():
            baseline = ref[k]
            if r["case_meta"] != baseline["case_meta"]:
                raise ValueError("Scene mismatch")
            gd = max(gd, abs(r["g_init_norm"] / baseline["g_init_norm"] - 1))
            ed = max(ed, abs(r["e_init"] - baseline["e_init"]) / max(1.0, abs(baseline["e_init"])))
    if gd > 1e-4:
        raise ValueError("Unpaired initial gradients")
    return dict(
        git_sha=batch["sha"],
        job=batch["job"],
        wall_s=batch["wall_s"],
        gpu_s=batch["gpu_s"],
        sha256=weights["sha256"],
        n=expected // n_budgets,
        gdiff=gd,
        ediff=ed,
        explosions=sum(r["exploded"] for v in methods.values() for r in v.values()),
    ), methods


def summarize(rows):
    rg = np.array([r["rel_grad"] if not r["failed"] else 1e6 for r in rows])
    hits = (rg <= 0.01) & np.array([r["energy_decreased"] for r in rows])

    def total(key):
        return sum(r["telemetry"][key] for r in rows)

    return (
        dict(
            n=len(rg),
            k=rows[0]["k"],
            failed=sum(r["failed"] for r in rows),
            up=sum(r["energy_increased"] for r in rows),
            hits=int(hits.sum()),
            above1=int((rg > 1).sum()),
            med=float(np.median(rg)),
            p90=float(np.quantile(rg, 0.90)),
            p95=float(np.quantile(rg, 0.95)),
            pin=max((r["pin_drift"] or 0) for r in rows),
            grads=total("grad_evals"),
            energy=total("energy_evals"),
            ls=total("line_search_calls"),
            cap=total("global_cap_applied"),
            ms=float(np.median([r["wall_ms"] for r in rows])),
        ),
        rg,
        hits,
    )


def report(root, campaign="native"):
    info, methods = read(root / campaign)
    for fam in ("all", "proc_cloth", "tet"):
        info[fam] = dict(methods={}, paired={})
        ids = sorted(k[:3] for k in methods["ls1"] if k[3] == "k1" and (fam == "all" or k[1] == fam))
        seeds = np.array([k[0] for k in ids])
        print(fam, "up1 up2  med1 med2 med8 hits8 med30 p90 hits30 up30 >1 fail ms")
        budgets = ["k1", "k2", "g8", "g30"]
        if (*ids[0], "g60") in methods["ls1"]:
            budgets.append("g60")
        for budget in budgets:
            rec = {name: summarize([rows[(*k, budget)] for k in ids]) for name, rows in methods.items()}
            for name, a in rec.items():
                w = info[fam]["methods"].setdefault(name, {})
                w[budget] = a[0]
                if budget != "g30":
                    continue
                x = a[0]
                print(
                    f"{name:12} {w['k1']['up']:3} {w['k2']['up']:3} {w['k1']['med']:5.2f} {w['k2']['med']:5.2f} {w['g8']['med']:6.4f} {w['g8']['hits']:3} {x['med']:6.4g} {x['p90']:6.3f} {x['hits']:3} {x['up']:3} {x['above1']:3} {x['failed']:2} {x['ms']:5.1f}"
                )
            if budget in ("g8", "g30", "g60"):
                for name, a in rec.items():
                    for other, b in rec.items():
                        if name == other:
                            continue
                        result = compare(a, b, seeds)
                        ratios = np.maximum(a[1], 1e-15) / np.maximum(b[1], 1e-15)
                        result["paired_median"] = float(np.median(ratios))
                        info[fam]["paired"].setdefault(f"{name}/{other}", {})[budget] = result
            if budget in ("g30", "g60") and fam == "all":
                reference = [methods["ls1"][(*k, "g30")] for k in ids]
                base = summarize(reference)
                audit = info.setdefault("vs_ls30", {})
                for name, a in rec.items():
                    current = [methods[name][(*k, budget)] for k in ids]
                    off = np.flatnonzero(a[2] != base[2])
                    changed = [
                        dict(
                            seed=ids[i][0],
                            case=current[i]["sample_id"],
                            regime=current[i]["case_meta"]["regime"],
                            old=float(base[1][i]),
                            new=float(a[1][i]),
                            gained=bool(a[2][i]),
                        )
                        for i in off
                    ]
                    ms = np.array([v["wall_ms"] for v in current])
                    ms0 = np.array([v["wall_ms"] for v in reference])
                    audit.setdefault(name, {})[budget] = dict(
                        **compare(a, base, seeds),
                        changed=changed,
                        faster=int((ms < ms0).sum()),
                        time_ratio=float(np.median(ms / ms0)),
                    )
    (root / f"{campaign}_results.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--campaign", default="native")
    args = parser.parse_args()
    report(args.root, args.campaign)
