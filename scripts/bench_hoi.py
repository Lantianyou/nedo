#!/usr/bin/env python3
"""Unified CLI for the NeDO-HOI Guard Set Benchmark, Certification, Problem Probes, and Dataset.

Usage:
  .venv/bin/python scripts/bench_hoi.py certify --out-dir outputs/bench_hoi_v1
  .venv/bin/python scripts/bench_hoi.py bench   --out-dir outputs/bench_hoi_v1 --k 15
  .venv/bin/python scripts/bench_hoi.py probes  --out-dir outputs/bench_hoi_v1
  .venv/bin/python scripts/bench_hoi.py dataset --out-dir outputs/bench_hoi_v1/dataset --episodes 32
  .venv/bin/python scripts/bench_hoi.py all     --out-dir outputs/bench_hoi_v1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from nedo.bench_hoi.certify import certify_hoi_scene
from nedo.bench_hoi.dataset import generate_hoi_dataset
from nedo.bench_hoi.eval_hoi import (
    build_default_hoi_solvers,
    format_hoi_scorecard_markdown,
    run_hoi_benchmark,
)
from nedo.bench_hoi.problem_probes import run_all_problem_probes
from nedo.bench_hoi.scenes_hoi import L2_MVP_SCENE_IDS


def _resolve_device(req: str) -> torch.device:
    if req == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(req)


def _cmd_certify(args: argparse.Namespace) -> dict[str, Any]:
    dev = _resolve_device(args.device)
    ref_dir = Path(args.out_dir) / "ref_cache"
    certs: dict[str, Any] = {}
    for sid in args.scenes:
        print(f"[hoi-certify] certifying {sid} on {dev} ...", flush=True)
        _, cert = certify_hoi_scene(
            sid,
            ref_dir,
            device=dev,
            num_frames=args.frames,
            run_bifurcation_probes=not args.skip_bifurcation,
            force=args.force,
        )
        certs[sid] = cert.to_dict()
        print(
            f"  -> {cert.status} | {cert.bifurcation_class} | max||g||={cert.max_grad_inf:.2e} "
            f"| lift={cert.obj_lift_mm:.1f}mm | rot={cert.obj_net_rot_deg:.1f}deg "
            f"| pert={cert.perturbation_delta_m*1000:.3f}mm | dt/2={cert.half_dt_delta_m*1000:.3f}mm ({cert.wall_s:.1f}s)",
            flush=True,
        )
    out_json = Path(args.out_dir) / "certificates_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(certs, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return certs


def _parse_checkpoints(specs: list[str] | None) -> list[tuple[str, str]] | None:
    if not specs:
        return None
    out: list[tuple[str, str]] = []
    for item in specs:
        if "=" in item:
            name, path = item.split("=", 1)
            out.append((name.strip(), path.strip()))
        else:
            p = Path(item.strip())
            out.append((p.stem, str(p)))
    return out


def _cmd_bench(args: argparse.Namespace) -> dict[str, Any]:
    dev = _resolve_device(args.device)
    ref_dir = Path(args.out_dir) / "ref_cache"
    k_vals = tuple(int(k) for k in args.k)
    ckpts = _parse_checkpoints(getattr(args, "checkpoints", None))
    learned_mode = getattr(args, "learned_mode", "both")
    solvers = build_default_hoi_solvers(
        dev,
        checkpoints=ckpts,
        include_cheater=not getattr(args, "no_cheater", False),
        learned_mode=learned_mode,
        include_block_jacobi=not getattr(args, "no_block_jacobi", False),
    )
    print(
        f"[hoi-bench] running L2-MVP scenes={list(args.scenes)} K={k_vals} learned_mode={learned_mode} on {dev} ...",
        flush=True,
    )
    summary = run_hoi_benchmark(
        ref_dir,
        scene_ids=tuple(args.scenes),
        solvers=solvers,
        K_values=k_vals,
        device=dev,
        num_frames=args.frames,
        run_bifurcation_probes=not args.skip_bifurcation,
    )
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    json_path = out_root / "hoi_benchmark_summary.json"
    md_path = out_root / "hoi_scorecard.md"
    json_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_text = format_hoi_scorecard_markdown(summary)
    md_path.write_text(md_text, encoding="utf-8")
    print(md_text, flush=True)
    print(f"[hoi-bench] wrote {json_path} and {md_path} ({summary['wall_s']:.1f}s)", flush=True)
    return summary


def _cmd_probes(args: argparse.Namespace) -> dict[str, Any]:
    dev = _resolve_device(args.device)
    print(f"[hoi-probes] running executable Problem-Set probes (PROB-001/003/004/005/007) on {dev} ...", flush=True)
    res = run_all_problem_probes(device=dev)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    json_path = out_root / "problem_probes_report.json"
    json_path.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)
    print(f"[hoi-probes] wrote {json_path}", flush=True)
    return res


def _cmd_dataset(args: argparse.Namespace) -> dict[str, Any]:
    dev = _resolve_device(args.device)
    ds_dir = Path(args.dataset_dir) if args.dataset_dir else (Path(args.out_dir) / "dataset")
    print(f"[hoi-dataset] generating {args.episodes} procedural HOI episodes -> {ds_dir} on {dev} ...", flush=True)
    summary = generate_hoi_dataset(
        ds_dir,
        num_episodes=args.episodes,
        seed=args.seed,
        device=dev,
        num_frames=args.dataset_frames,
        solve_f64_episodes=args.f64_episodes,
    )
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="NeDO-HOI Guard Set Benchmark, Certification, Probes & Dataset CLI.")
    sub = p.add_subparsers(dest="cmd", required=True)

    def _add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--out-dir", default="outputs/bench_hoi_v1", help="Output directory for caches & reports")
        sp.add_argument("--device", default="auto", help="Device: auto | cuda | cpu")
        sp.add_argument("--scenes", nargs="+", default=list(L2_MVP_SCENE_IDS), help="HOI scene IDs")
        sp.add_argument("--frames", type=int, default=None, help="Optional override frame count per scene")
        sp.add_argument("--skip-bifurcation", action="store_true", help="Skip 3-seed perturbation & dt/2 probes")
        sp.add_argument("--force", action="store_true", help="Force regenerate cached F64 references")

    sp_cert = sub.add_parser("certify", help="Generate & anti-bifurcation certify Float64 references")
    _add_common(sp_cert)

    sp_bench = sub.add_parser("bench", help="Run multi-solver HOI Guard Set benchmark")
    _add_common(sp_bench)
    sp_bench.add_argument("--k", nargs="+", type=int, default=[15], help="Iteration budgets K to evaluate")
    sp_bench.add_argument(
        "--learned-mode",
        choices=("both", "dynamic", "static"),
        default="both",
        help="Evaluate checkpoints with both static & dynamic-contact SA-AMG (default), dynamic only, or static only",
    )
    sp_bench.add_argument(
        "--checkpoints",
        nargs="+",
        default=None,
        help="Optional list of checkpoints as `name=path` or `path`",
    )
    sp_bench.add_argument("--no-cheater", action="store_true", help="Omit CheatingViscousGraspSolver canary")
    sp_bench.add_argument("--no-block-jacobi", action="store_true", help="Omit BlockJacobiPCGSolver baseline")

    sp_probes = sub.add_parser("probes", help="Run Problem-Set quantitative diagnostic probes")
    _add_common(sp_probes)

    sp_ds = sub.add_parser("dataset", help="Generate procedural HOI multi-axis dataset")
    _add_common(sp_ds)
    sp_ds.add_argument("--dataset-dir", default=None, help="Optional explicit dataset directory")
    sp_ds.add_argument("--episodes", type=int, default=32, help="Number of randomized HOI episodes")
    sp_ds.add_argument("--dataset-frames", type=int, default=24, help="Frames per procedural episode")
    sp_ds.add_argument("--f64-episodes", type=int, default=4, help="Episodes with short F64 Newton-CCD targets")
    sp_ds.add_argument("--seed", type=int, default=20261213, help="Deterministic RNG seed")

    sp_all = sub.add_parser("all", help="Run certify + bench + probes + dataset end-to-end")
    _add_common(sp_all)
    sp_all.add_argument("--k", nargs="+", type=int, default=[15], help="Iteration budgets K to evaluate")
    sp_all.add_argument("--learned-mode", choices=("both", "dynamic", "static"), default="both")
    sp_all.add_argument("--checkpoints", nargs="+", default=None)
    sp_all.add_argument("--no-cheater", action="store_true")
    sp_all.add_argument("--no-block-jacobi", action="store_true")
    sp_all.add_argument("--dataset-dir", default=None, help="Optional explicit dataset directory")
    sp_all.add_argument("--episodes", type=int, default=32, help="Number of randomized HOI episodes")
    sp_all.add_argument("--dataset-frames", type=int, default=24, help="Frames per procedural episode")
    sp_all.add_argument("--f64-episodes", type=int, default=4, help="Episodes with short F64 Newton-CCD targets")
    sp_all.add_argument("--seed", type=int, default=20261213, help="Deterministic RNG seed")

    args = p.parse_args(argv)
    if args.cmd == "certify":
        _cmd_certify(args)
    elif args.cmd == "bench":
        _cmd_bench(args)
    elif args.cmd == "probes":
        _cmd_probes(args)
    elif args.cmd == "dataset":
        _cmd_dataset(args)
    elif args.cmd == "all":
        _cmd_certify(args)
        _cmd_bench(args)
        _cmd_probes(args)
        _cmd_dataset(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
