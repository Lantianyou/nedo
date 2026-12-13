"""Certification harness for NeDO vNext (NPCO v2) on Core 13, Extended 10, and HOI L2-MVP."""
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
from typing import Any

import torch

from nedo.bench_hoi.eval_hoi import format_hoi_scorecard_markdown, run_hoi_benchmark
from nedo.bench_hoi.scenes_hoi import L2_MVP_SCENE_IDS
from nedo.bench_v2.manifest import UNIFIED_CORE_SCENE_IDS
from nedo.bench_v2.runner import run_bench_v2
from nedo.bench_v2.scorecard import EXTENDED_WAVE1_SCENE_IDS
from nedo.bench_v2.solvers import BenchSolver
from nedo.vnext import NPCOv2BenchSolver, load_npco_v2_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Certify an NPCO v2 checkpoint across Core 13 / Extended 10 / HOI L2-MVP")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to NPCO v2 .pt checkpoint")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory to save JSON/Markdown reports")
    parser.add_argument(
        "--suite",
        type=str,
        default="all",
        choices=("core13", "extended10", "hoi", "all"),
        help="Benchmark suite to certify",
    )
    parser.add_argument("--k", type=int, default=15, help="Iteration budget K")
    parser.add_argument("--max-escalations", type=int, default=8, help="Max Tier-1 escalations for full NPCO v2")
    parser.add_argument("--tier1-n-cg", type=int, default=8, help="Tier-1 PCG iterations per escalation (0 extra AMG builds)")
    parser.add_argument("--include-pure-tier0", action="store_true", help="Also evaluate Pure Tier-0 (max_escalations=0)")
    parser.add_argument("--core-ref-cache", type=Path, default=Path("/data/shared/ref_caches/bench_unified"))
    parser.add_argument("--ext-ref-cache", type=Path, default=Path("/data/shared/ref_caches/bench_v2_extended"))
    parser.add_argument("--hoi-ref-cache", type=Path, default=Path("/data/shared/bench_hoi_v1/ref_cache"))
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    dev = torch.device(args.device)
    model, base_cfg, meta = load_npco_v2_checkpoint(args.checkpoint, device=dev, use_ema=True, eval_mode=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    solvers: list[BenchSolver] = []
    if args.include_pure_tier0:
        cfg_t0 = dataclasses.replace(base_cfg, max_escalations=0, use_fused_kernels=(dev.type == "cuda"))
        solvers.append(NPCOv2BenchSolver(model, cfg_t0, name="npco_v2_tier0"))
    cfg_full = dataclasses.replace(
        base_cfg,
        max_escalations=int(args.max_escalations),
        tier1_n_cg=int(args.tier1_n_cg),
        use_fused_kernels=(dev.type == "cuda"),
    )
    solvers.append(NPCOv2BenchSolver(model, cfg_full, name=f"npco_v2_esc{args.max_escalations}_cg{args.tier1_n_cg}"))

    report: dict[str, Any] = {"checkpoint": str(args.checkpoint), "metadata": meta, "K": args.k, "suites": {}}

    if args.suite in ("core13", "all"):
        report["suites"]["core13"] = run_bench_v2(
            solvers=solvers,
            scene_ids=list(UNIFIED_CORE_SCENE_IDS),
            ref_cache_dir=args.core_ref_cache,
            out_dir=args.out_dir / "core13",
            device=dev,
            stage=2,
            K=args.k,
        )

    if args.suite in ("extended10", "all"):
        report["suites"]["extended10"] = run_bench_v2(
            solvers=solvers,
            scene_ids=list(EXTENDED_WAVE1_SCENE_IDS),
            ref_cache_dir=args.ext_ref_cache,
            out_dir=args.out_dir / "extended10",
            device=dev,
            stage=2,
            K=args.k,
        )

    if args.suite in ("hoi", "all"):
        hoi_res = run_hoi_benchmark(
            cache_dir=args.hoi_ref_cache,
            scene_ids=L2_MVP_SCENE_IDS,
            solvers=solvers,
            K_values=(args.k,),
            device=dev,
        )
        report["suites"]["hoi"] = hoi_res
        (args.out_dir / "hoi_scorecard.md").write_text(format_hoi_scorecard_markdown(hoi_res), encoding="utf-8")

    (args.out_dir / "certification_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[npco-v2] Certification written to {args.out_dir / 'certification_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
