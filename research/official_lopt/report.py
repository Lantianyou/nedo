#!/usr/bin/env python3
"""Legacy survivor-only diagnostics. Use acceptance.py for a complete comparison."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).resolve().parents[2]))
from research.official_lopt.protocol import COLD_SCENES, SCENES, diagnostic_json
from research.official_lopt.training_log import check_job

ALL_OFFICIAL_SCENES = tuple(SCENES)

BAD_EDGE_LIMIT = 0.05
EDGE_MAX_LIMIT = 50.0


def _geomean(vals: list[float], floor: float = 1e-6) -> float:
    clean = [v for v in vals if math.isfinite(v)]
    if not clean:
        return float("nan")
    return float(math.exp(sum(math.log(max(v, floor)) for v in clean) / len(clean)))


def scene_health(row: dict[str, Any]) -> tuple[bool, str]:
    """Check legacy rollout completion and edges only."""
    if row.get("status") != "complete":
        return False, f"status={row.get('status')} ({row.get('steps', 0)}/{row.get('total_steps', 0)})"
    if row.get("steps", 0) <= 0 or row["steps"] != row.get("total_steps"):
        return False, f"short_rollout={row.get('steps', 0)}/{row.get('total_steps', 0)}"
    if row.get("bad_edge_max") is None or row.get("edge_max") is None:
        return False, "missing_edges"
    bad_e = float(row["bad_edge_max"])
    edge_max = float(row["edge_max"])
    if not math.isfinite(bad_e) or not 0 <= bad_e <= BAD_EDGE_LIMIT:
        return False, f"bad_edge_max={bad_e:.4f}"
    if not math.isfinite(edge_max) or not 0 <= edge_max <= EDGE_MAX_LIMIT:
        return False, f"edge_max={edge_max:.2f}"
    if any(v.get("finite_rate", 1) != 1 or not math.isfinite(v.get("gm_rel_grad", math.nan))
           for v in row.get("probe_summary", {}).values()):
        return False, "invalid_probe_summary"
    if any(not v["finite"] or not math.isfinite(v["grad_norm"]) or not math.isfinite(v["energy"])
           for p in row.get("probes", []) for v in p["by_k"].values()):
        return False, "invalid_probe"
    return True, "ok"


def load_run_dir(run_dir: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for scene in ALL_OFFICIAL_SCENES:
        for cand in (run_dir / scene / f"{scene}.json", run_dir / f"{scene}.json"):
            if cand.exists():
                check_job(cand.parent)
                record = json.loads(cand.read_text())
                if record["scene"] != scene or scene in out:
                    raise ValueError(f"ambiguous legacy record for {scene}")
                out[scene] = record
    return out


def _probe_g(row: dict[str, Any], k: str | None = None) -> float:
    key = str(row["iterations"]) if k is None else k
    ps = (row.get("probe_summary") or {}).get(key)
    if not ps:
        return float("nan")
    return float(ps.get("gm_rel_grad", float("nan")))


def _probe_mono(row: dict[str, Any], k: str | None = None) -> float:
    key = str(row["iterations"]) if k is None else k
    ps = (row.get("probe_summary") or {}).get(key)
    if not ps:
        return float("nan")
    return float(ps.get("endpoint_nonincrease_rate", ps.get("monotone_rate", float("nan"))))


def _probe_abs_gk_ek(row: dict[str, Any], k: str | None = None) -> tuple[float, float]:
    """Return (mean absolute final grad_norm, mean final probe energy) at K."""
    key = str(row["iterations"]) if k is None else k
    probes = row.get("probes") or []
    gks: list[float] = []
    eks: list[float] = []
    for pr in probes:
        entry = (pr.get("by_k") or {}).get(key)
        if not entry or entry.get("grad_norm") is None or entry.get("energy") is None:
            return math.nan, math.nan
        gv = float(entry.get("grad_norm", float("nan")))
        ev = float(entry.get("energy", float("nan")))
        if math.isfinite(gv):
            gks.append(gv)
        if math.isfinite(ev):
            eks.append(ev)
    mean_gk = sum(gks) / len(gks) if gks else float("nan")
    mean_ek = sum(eks) / len(eks) if eks else float("nan")
    return mean_gk, mean_ek


def summarize_paired(
    name: str,
    scenes: dict[str, dict[str, Any]],
    baseline: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    n_params = next((r["model"]["n_params"] for r in scenes.values() if "model" in r), -1)

    healthy_names: list[str] = []
    unhealthy: dict[str, str] = {}
    for sc in ALL_OFFICIAL_SCENES:
        r = scenes.get(sc)
        if r is None:
            unhealthy[sc] = "missing"
            continue
        ok, why = scene_health(r)
        if ok:
            healthy_names.append(sc)
        else:
            unhealthy[sc] = why

    paired_names = [
        sc for sc in healthy_names if sc in baseline and scene_health(baseline[sc])[0]
        and all(scenes[sc].get(k) == baseline[sc].get(k)
                for k in ("iterations", "family", "total_steps", "protocol", "dat", "cuda_graph"))
    ]
    paired_rows = [scenes[sc] for sc in paired_names]
    paired_base = [baseline[sc] for sc in paired_names]
    cloth_paired = [(scenes[sc], baseline[sc]) for sc in paired_names if scenes[sc]["family"] == "cloth"]
    tet_paired = [(scenes[sc], baseline[sc]) for sc in paired_names if scenes[sc]["family"] == "tet"]

    def _pair_stats(pairs: list[tuple[dict[str, Any], dict[str, Any]]], k: str | None = None) -> dict[str, Any]:
        c_vals, b_vals, mono_vals, c_gks, b_gks = [], [], [], [], []
        wins, losses, gk_wins, gk_losses = 0, 0, 0, 0
        for rc, rb in pairs:
            gc, gb = _probe_g(rc, k), _probe_g(rb, k)
            if math.isfinite(gc) and math.isfinite(gb):
                c_vals.append(gc)
                b_vals.append(gb)
                if gc < gb:
                    wins += 1
                elif gc > gb:
                    losses += 1
            mc = _probe_mono(rc, k)
            if math.isfinite(mc):
                mono_vals.append(mc)
            gkc, _ = _probe_abs_gk_ek(rc, k)
            gkb, _ = _probe_abs_gk_ek(rb, k)
            if math.isfinite(gkc) and math.isfinite(gkb):
                c_gks.append(gkc)
                b_gks.append(gkb)
                if gkc < gkb:
                    gk_wins += 1
                elif gkc > gkb:
                    gk_losses += 1
        return {
            "n_probed": len(c_vals),
            "n_abs_gk": len(c_gks),
            "gm_rel_grad": _geomean(c_vals),
            "base_gm_rel_grad": _geomean(b_vals),
            "gm_abs_gk": _geomean(c_gks),
            "base_gm_abs_gk": _geomean(b_gks),
            "wins": wins,
            "losses": losses,
            "gk_wins": gk_wins,
            "gk_losses": gk_losses,
            "endpoint_nonincrease": sum(mono_vals) / len(mono_vals) if mono_vals else float("nan"),
        }

    all_pairs = list(zip(paired_rows, paired_base, strict=True))
    timing = "steady_ms_per_step" if all("steady_ms_per_step" in r for r in paired_rows + paired_base) else "ms_per_step"
    ms_c = [float(r[timing]) for r in paired_rows]
    ms_b = [float(r[timing]) for r in paired_base]
    faster_count = sum(1 for c, b in zip(ms_c, ms_b, strict=True) if c < b)

    present = list(scenes.values())
    bad_e_vals = [float(r.get("bad_edge_max", float("nan"))) for r in present if r.get("bad_edge_max") is not None and math.isfinite(r["bad_edge_max"])]
    edge_max_vals = [float(r.get("edge_max", float("nan"))) for r in present if r.get("edge_max") is not None and math.isfinite(r["edge_max"])]
    depth_vals = [r["body_max_depth_mm"] for r in present if r.get("body_max_depth_mm") is not None
                  and math.isfinite(r["body_max_depth_mm"])]

    return {
        "name": name,
        "n_params": n_params,
        "n_present": len(scenes),
        "healthy_pass": len(healthy_names),
        "unhealthy": unhealthy,
        "paired_count": len(paired_names),
        "all_defK": _pair_stats(all_pairs, None),
        "cloth_defK": _pair_stats(cloth_paired, None),
        "tet_defK": _pair_stats(tet_paired, None),
        "all_K5": _pair_stats(all_pairs, "5"),
        "all_K15": _pair_stats(all_pairs, "15"),
        "all_K30": _pair_stats(all_pairs, "30"),
        "ms_mean": sum(ms_c) / len(ms_c) if ms_c else float("nan"),
        "base_ms_mean": sum(ms_b) / len(ms_b) if ms_b else float("nan"),
        "faster_scenes": faster_count,
        "bad_edge_max_all": max(bad_e_vals) if bad_e_vals else float("nan"),
        "edge_max_all": max(edge_max_vals) if edge_max_vals else float("nan"),
        "body_depth_max_mm_all": max(depth_vals, default=math.nan),
        "depth_count": len(depth_vals),
        "timing": timing,
        "diagnostic_only": True,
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

    base_scenes = loaded[0][1]
    summaries = [summarize_paired(lbl, sc, base_scenes) for lbl, sc in loaded]

    print("DIAGNOSTIC ONLY — surviving pairs, model-specific histories. No promotion or physical verdict.")
    print(
        f"{'Model':24s} {'Params':>7s} {'Pairs':>5s} {'Probed':>6s} {'defK_g(vsB)':>15s} {'cloth_g':>8s} "
        f"{'tet_g':>7s} {'W/L(c/t)':>10s} {'abs_gk(vsB)':>14s} {'endOK':>5s} "
        f"{'ms/f(fast)':>11s} {'badE':>6s} {'eMax':>6s} {'depMM':>6s}"
    )
    print("-" * 144)
    for s in summaries:
        a = s["all_defK"]
        c = s["cloth_defK"]
        t = s["tet_defK"]
        wl = f"{a['wins']}/{a['losses']}({c['wins']}/{t['wins']})"
        def_str = f"{a['gm_rel_grad']:.4f}({a['base_gm_rel_grad']:.4f})"
        gk_str = f"{a['gm_abs_gk']:.2f}({a['base_gm_abs_gk']:.2f})"
        ms_str = f"{s['ms_mean']:5.2f}({s['faster_scenes']:2d}/{s['paired_count']:<2d})"
        print(
            f"{s['name']:24s} {s['n_params']:7,d} {s['paired_count']:2d}/15 {a['n_probed']:6d} "
            f"{def_str:>15s} {c['gm_rel_grad']:8.4f} {t['gm_rel_grad']:7.4f} {wl:>10s} "
            f"{gk_str:>14s} {a['endpoint_nonincrease']:5.2f} "
            f"{ms_str:>11s} {s['bad_edge_max_all']:6.3f} {s['edge_max_all']:6.2f} {s['body_depth_max_mm_all']:6.2f}"
        )

    print("\nUnhealthy / failed scenes per model (excluded from paired geomeans):")
    for s in summaries:
        if s["unhealthy"]:
            items = ", ".join(f"{k}: {v}" for k, v in sorted(s["unhealthy"].items()))
            print(f"  {s['name']:24s} -> {items}")
        else:
            print(f"  {s['name']:24s} -> NONE (legacy rollout checks only)")

    if args.per_scene and loaded:
        print("\nPer-scene breakdown (rel_g | abs_gk | ek | endOK | eMax | depMM | health):")
        for scene in ALL_OFFICIAL_SCENES:
            r0 = base_scenes.get(scene)
            if not r0:
                continue
            k_str = str(r0["iterations"])
            print(f"  [{scene:21s}] ({r0['family']:5s}, K={r0['iterations']:2d})")
            for lbl, sc in loaded:
                r = sc.get(scene)
                if not r:
                    print(f"    {lbl:24s}: MISSING")
                    continue
                ok, why = scene_health(r)
                g = _probe_g(r, k_str)
                gk, ek = _probe_abs_gk_ek(r, k_str)
                mono = _probe_mono(r, k_str)
                emax = float(r["edge_max"]) if r.get("edge_max") is not None else math.nan
                dep = float(r["body_max_depth_mm"]) if r.get("body_max_depth_mm") is not None else math.nan
                ms = float(r.get("steady_ms_per_step", r["ms_per_step"]))
                tag = "OK" if ok else f"FAIL({why})"
                print(
                    f"    {lbl:24s}: rel_g={g:7.4f}  gk={gk:8.3f}  ek={ek:9.2f}  "
                    f"endOK={mono:4.2f}  eMax={emax:5.2f}  dep={dep:5.2f}mm  {ms:5.2f}ms  {tag}"
                )

    if args.json_out is not None:
        args.json_out.write_text(diagnostic_json({"summaries": summaries}))
    if any(s["paired_count"] < len(ALL_OFFICIAL_SCENES) or s["all_defK"]["n_probed"] != len(COLD_SCENES)
           or s["all_defK"]["n_abs_gk"] != len(COLD_SCENES)
           for s in summaries):
        raise SystemExit("incomplete legacy comparison")


if __name__ == "__main__":
    main()
