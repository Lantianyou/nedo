#!/usr/bin/env python3
"""Shadow Health-Check & Tier-4 60Hz Real-Time Latency CLI for NeDO Frontier Scenes.

Evaluates any candidate NeDO checkpoint (including live autoresearch champions) on:
  - Tier-4 Real-Time 60Hz Scale Suite (76k cloth, 30k 4-way multiphysics, 10k cable bundle)
  - Frontier Wave-3 New Physics / Robotics Manipulation Suite (6 OOD physics scenes)

Strictly isolated from `src/nedo/bench_v2/` locks and `research/EXPERIMENTS.jsonl`.

Examples:
  # Dry-run validation (zero GPU compute):
  .venv/bin/python scripts/frontier_bench.py --suite all --compare-classical --dry-run --out-dir /tmp/frontier_dry

  # Tier-4 76k 60Hz real-time latency vs PCG/Newton + Original NeDO on CUDA:
  .venv/bin/python scripts/frontier_bench.py --suite tier4 --ckpt checkpoints/2026-12-10-foundation-v2-w128.pt \
      --include-original-nedo --compare-classical --device cuda --out-dir /tmp/frontier_tier4

  # Full Wave-3 + Tier-4 shadow health check for an autoresearch champion:
  .venv/bin/python scripts/frontier_bench.py --suite all --ckpt /path/to/champion.pt --name champion \
      --include-original-nedo --compare-classical --device cuda --out-dir /tmp/frontier_shadow
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import torch

from nedo.bench_v2.scorecard import ORIGINAL_NEDO_DEFAULT_CKPT
from nedo.frontier_scenes.runner import (
    build_dry_run_plan,
    build_solvers,
    run_frontier_benchmark,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="NeDO Frontier Wave-3 OOD Generalization & Tier-4 60Hz Real-Time Scale Shadow CLI"
    )
    p.add_argument(
        "--suite",
        type=str,
        default="all",
        choices=("tier4", "wave3", "all"),
        help="Benchmark suite to run: tier4 | wave3 | all",
    )
    p.add_argument(
        "--ckpt",
        type=str,
        default=None,
        help="Optional candidate NeDO checkpoint path (e.g., autoresearch champion)",
    )
    p.add_argument(
        "--name",
        type=str,
        default=None,
        help="Optional display label for --ckpt (default: checkpoint filename stem)",
    )
    p.add_argument(
        "--include-original-nedo",
        action="store_true",
        help="Include Original NeDO anchor (checkpoints/2026-12-05.pt) in scorecard",
    )
    p.add_argument(
        "--orig-ckpt",
        type=str,
        default=ORIGINAL_NEDO_DEFAULT_CKPT,
        help="Override path for Original NeDO anchor checkpoint",
    )
    p.add_argument(
        "--compare-classical",
        action="store_true",
        help="Include classical Block-Jacobi PCG and Damped Newton-CCD baselines",
    )
    p.add_argument(
        "--out-dir",
        type=str,
        default="/tmp/nedo_frontier_bench",
        help="Output directory for frontier_summary.json, frontier_report.md, and manifests/",
    )
    p.add_argument(
        "--ref-cache",
        type=str,
        default=None,
        help="Isolated directory for Wave-3 certified float64 references (default: <out-dir>/ref_cache)",
    )
    p.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        choices=("cpu", "cuda"),
        help="Execution device: cpu | cuda",
    )
    p.add_argument("--K", type=int, default=15, help="Iteration budget per frame (iso-K)")
    p.add_argument(
        "--tier4-scale",
        type=float,
        default=1.0,
        help="Vertex scaling factor in (0, 1] for Tier-4 scenes (1.0 = full 76k/30k/10k)",
    )
    p.add_argument("--tier4-warmup", type=int, default=2, help="Warmup steps excluded from Tier-4 latency stats")
    p.add_argument("--tier4-steps", type=int, default=8, help="Measured steps per Tier-4 scene")
    p.add_argument(
        "--rollout-frames",
        type=int,
        default=None,
        help="Optional frame count override for Wave-3 float64 references and Protocol B",
    )
    p.add_argument(
        "--scenes",
        type=str,
        default=None,
        help="Optional comma-separated subset of frontier scene_ids",
    )
    p.add_argument("--no-fused", action="store_true", help="Disable FusedMultigridOptimizer Triton backend")
    p.add_argument("--skip-protocol-b", action="store_true", help="Run Protocol A only on Wave-3 scenes")
    p.add_argument("--force-rebuild-ref", action="store_true", help="Rebuild Wave-3 float64 reference bundles")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate manifests, spec hashes, and solver plan without running simulation",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scene_ids = [s.strip() for s in args.scenes.split(",") if s.strip()] if args.scenes else None

    if args.dry_run:
        plan = build_dry_run_plan(
            suite=args.suite,
            ckpt=args.ckpt,
            name=args.name,
            include_original_nedo=args.include_original_nedo,
            compare_classical=args.compare_classical,
            device=args.device,
            K=args.K,
            tier4_scale=args.tier4_scale,
            scene_ids=scene_ids,
        )
        plan_path = out_dir / "frontier_dry_run_plan.json"
        plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(plan, indent=2))
        return 0

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("Requested --device cuda, but CUDA is unavailable on this machine.")

    solvers = build_solvers(
        device=device,
        ckpt=args.ckpt,
        name=args.name,
        include_original_nedo=args.include_original_nedo,
        orig_ckpt=args.orig_ckpt,
        compare_classical=args.compare_classical,
        use_fused=not args.no_fused,
    )
    if not solvers:
        raise SystemExit(
            "No solvers selected: pass --ckpt <path>, --include-original-nedo, and/or --compare-classical."
        )

    ref_cache = Path(args.ref_cache) if args.ref_cache else (out_dir / "ref_cache")
    run_frontier_benchmark(
        suite=args.suite,
        solvers=solvers,
        out_dir=out_dir,
        ref_cache_dir=ref_cache,
        device=device,
        scene_ids=scene_ids,
        K=args.K,
        tier4_scale=args.tier4_scale,
        tier4_warmup=args.tier4_warmup,
        tier4_steps=args.tier4_steps,
        rollout_frames=args.rollout_frames,
        force_rebuild_ref=args.force_rebuild_ref,
        run_protocol_b=not args.skip_protocol_b,
    )
    print(f"[frontier_bench] Report written to {out_dir / 'frontier_report.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
