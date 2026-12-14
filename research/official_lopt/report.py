#!/usr/bin/env python3
"""Compare candidate pure-neural Learned Optimizers against Official NeDO on all 15 official scenes."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from research.official_lopt.eval_official import ALL_OFFICIAL_SCENES


def _geomean(vals: list[float], floor: float = 1e-6) -> float:
    clean = [v for v in vals if math.isfinite(v)]
    if not clean:
        return float("nan")
    return float(math.exp(sum(math.log(max(v, floor)) for v in clean) / len(clean)))


def load_run_dir(run_dir: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for scene in ALL_OFFICIAL_SCENES:
        for cand in (run_dir / scene / f"{scene}.json", run_dir / f"{scene}.json"):
            if cand.exists():
                out[scene] = json.loads(cand.read_text())
                break
    return out


def summarize_run(name: str, scenes: dict[str, dict[str, Any]]) -> dict[str, Any]:
    completed = sum(1 for r in scenes.values() if r.get("status") == "complete")
    cloth_rows = [r for r in scenes.values() if r.get("family") == "cloth"]
    tet_rows = [r for r in scenes.values() if r.get("family") == "tet"]
    n_params = next((r["model"]["n_params"] for r in scenes.values() if "model" in r), -1)

    def _group_k(rows: list[dict[str, Any]], k: str | None = None) -> dict[str, float]:
        g_vals, mono_vals, h1_vals, h5_vals = [], [], [], []
        for r in rows:
            key = str(r["iterations"]) if k is None else k
            ps = (r.get("probe_summary") or {}).get(key)
            if ps:
                g_vals.append(float(ps["gm_rel_grad"]))
                mono_vals.append(float(ps["monotone_rate"]))
                h1_vals.append(float(ps["hit_1pct_rate"]))
                h5_vals.append(float(ps["hit_5pct_rate"]))
        return {
            "gm_rel_grad": _geomean(g_vals),
            "monotone": sum(mono_vals) / len(mono_vals) if mono_vals else float("nan"),
            "hit_1pct": sum(h1_vals) / len(h1_vals) if h1_vals else float("nan"),
            "hit_5pct": sum(h5_vals) / len(h5_vals) if h5_vals else float("nan"),
        }

    return {
        "name": name,
        "n_scenes": len(scenes),
        "completed": completed,
        "n_params": n_params,
        "ms_per_step_mean": sum(r.get("steady_ms_per_step", r["ms_per_step"]) for r in scenes.values())
        / max(len(scenes), 1),
        "bad_edge_max": max((r["bad_edge_max"] for r in scenes.values()), default=float("nan")),
        "body_depth_max_mm": max((r["body_max_depth_mm"] for r in scenes.values()), default=0.0),
        "all_defK": _group_k(list(scenes.values()), None),
        "cloth_defK": _group_k(cloth_rows, None),
        "tet_defK": _group_k(tet_rows, None),
        "all_K5": _group_k(list(scenes.values()), "5"),
        "all_K15": _group_k(list(scenes.values()), "15"),
        "all_K30": _group_k(list(scenes.values()), "30"),
        "tet_K5": _group_k(tet_rows, "5"),
        "tet_K15": _group_k(tet_rows, "15"),
        "tet_K30": _group_k(tet_rows, "30"),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", help="label=dir pairs (first is baseline)")
    p.add_argument("--per-scene", action="store_true")
    p.add_argument("--json-out", type=Path, default=None)
    args = p.parse_args()

    loaded: list[tuple[str, dict[str, dict[str, Any]]]] = []
    for item in args.runs:
        if "=" in item:
            label, path_s = item.split("=", 1)
        else:
            path_s = item
            label = Path(path_s).name
        loaded.append((label, load_run_dir(Path(path_s))))

    summaries = [summarize_run(lbl, sc) for lbl, sc in loaded]
    print(
        f"{'Model':24s} {'Params':>8s} {'Pass':>5s} {'defK_g':>8s} {'cloth_g':>8s} "
        f"{'tet_g':>8s} {'K5_g':>8s} {'K15_g':>8s} {'K30_g':>8s} {'mono':>6s} {'ms/f':>7s} {'badE':>6s}"
    )
    print("-" * 112)
    for s in summaries:
        print(
            f"{s['name']:24s} {s['n_params']:8,d} {s['completed']:2d}/{s['n_scenes']:<2d} "
            f"{s['all_defK']['gm_rel_grad']:8.4f} {s['cloth_defK']['gm_rel_grad']:8.4f} "
            f"{s['tet_defK']['gm_rel_grad']:8.4f} {s['all_K5']['gm_rel_grad']:8.4f} "
            f"{s['all_K15']['gm_rel_grad']:8.4f} {s['all_K30']['gm_rel_grad']:8.4f} "
            f"{s['all_defK']['monotone']:6.3f} {s['ms_per_step_mean']:7.2f} {s['bad_edge_max']:6.3f}"
        )

    if args.per_scene and loaded:
        print("\nPer-scene breakdown (default K gm_rel_grad | ms/f | status):")
        header = f"{'Scene':22s} {'Fam':5s} {'K':>2s} " + " ".join(f"{lbl:>20s}" for lbl, _ in loaded)
        print(header)
        print("-" * len(header))
        for scene in ALL_OFFICIAL_SCENES:
            r0 = loaded[0][1].get(scene)
            if not r0:
                continue
            k_str = str(r0["iterations"])
            cols = []
            for _, sc in loaded:
                r = sc.get(scene)
                if not r:
                    cols.append(f"{'MISSING':>20s}")
                else:
                    g = (r.get("probe_summary") or {}).get(k_str, {}).get("gm_rel_grad", float("nan"))
                    tag = "OK" if r["status"] == "complete" else "FAIL"
                    ms = r.get("steady_ms_per_step", r["ms_per_step"])
                    cols.append(f"{g:7.4f} {ms:6.2f}ms {tag:>4s}")
            print(f"{scene:22s} {r0['family']:5s} {r0['iterations']:2d} " + " ".join(cols))

    if args.json_out is not None:
        args.json_out.write_text(json.dumps({"summaries": summaries}, indent=2) + "\n")


if __name__ == "__main__":
    main()
