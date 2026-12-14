"""Certification harness for NeDO NPCO v2 across Core 13, Extended 10, and HOI L2-MVP."""
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
from typing import Any, Literal

import torch

from ..bench_hoi.eval_hoi import format_hoi_scorecard_markdown, run_hoi_benchmark
from ..bench_hoi.scenes_hoi import L2_MVP_SCENE_IDS
from ..bench_v2.manifest import UNIFIED_CORE_SCENE_IDS
from ..bench_v2.runner import run_bench_v2
from ..bench_v2.scorecard import EXTENDED_WAVE1_SCENE_IDS
from ..bench_v2.solvers import BenchSolver
from ..network.checkpoint import load_npco_v2_checkpoint
from ..solver.config import NPCOv2Config
from .adapter import NPCOv2BenchSolver


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Certify an NPCO v2 checkpoint across Core 13 / Extended 10 / HOI L2-MVP"
    )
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
    parser.add_argument(
        "--max-escalations",
        type=int,
        default=None,
        help="Optional override for max Tier-1 escalations (defaults to checkpoint config)",
    )
    parser.add_argument(
        "--tier1-n-cg",
        type=int,
        default=None,
        help="Optional override for Tier-1 PCG iterations per escalation (defaults to checkpoint config)",
    )
    parser.add_argument("--w-d", type=float, default=None, help="Optional override for unified subspace trust weight w_d")
    parser.add_argument("--w-c", type=float, default=None, help="Optional override for unified subspace trust weight w_c")
    parser.add_argument(
        "--amg-refresh-interval",
        type=int,
        default=None,
        help="Optional explicit override for AMG refresh interval (defaults to checkpoint config)",
    )
    parser.add_argument(
        "--exact-subspace-hvp",
        action="store_true",
        help="Use batched Warp FP64 exact HVP inside the 2D/4D micro-subspace when supported by the oracle",
    )
    parser.add_argument(
        "--history-subspace",
        action="store_true",
        help="Enable strictly causal cross-frame historical subspace warm-start (C7) at k=0",
    )
    parser.add_argument(
        "--history-subspace-mode",
        type=str,
        default=None,
        choices=("safeguarded", "conservative"),
        help="Safeguard mode for cross-frame history subspace warm-start",
    )
    parser.add_argument("--include-pure-tier0", action="store_true", help="Also evaluate Pure Tier-0 (max_escalations=0)")
    parser.add_argument(
        "--include-no-gnn",
        action="store_true",
        help="Also evaluate classical Tier-0/Tier-1 2D control (model=None)",
    )
    parser.add_argument("--core-ref-cache", type=Path, default=Path("/data/shared/ref_caches/bench_unified"))
    parser.add_argument("--ext-ref-cache", type=Path, default=Path("/data/shared/ref_caches/bench_v2_extended"))
    parser.add_argument("--hoi-ref-cache", type=Path, default=Path("/data/shared/bench_hoi_v1/ref_cache"))
    parser.add_argument(
        "--weight-branch",
        type=str,
        default="auto",
        choices=("auto", "ema", "online"),
        help="Weight branch to load from checkpoint ('ema' fails loudly if missing; 'auto' prefers EMA)",
    )
    parser.add_argument("--device", type=str, default="cuda")
    return parser


def resolve_eval_npco_solver_config(
    base_cfg: NPCOv2Config,
    args: argparse.Namespace,
    *,
    device: torch.device,
) -> NPCOv2Config:
    """Resolve ``NPCOv2Config`` for certification without silently overriding checkpoint fields."""
    overrides: dict[str, Any] = {
        "use_fused_kernels": (device.type == "cuda" and base_cfg.use_fused_kernels),
    }
    if args.w_d is not None:
        overrides["w_d"] = float(args.w_d)
    if args.w_c is not None:
        overrides["w_c"] = float(args.w_c)
    if args.max_escalations is not None:
        overrides["max_escalations"] = int(args.max_escalations)
    if args.tier1_n_cg is not None:
        overrides["tier1_n_cg"] = int(args.tier1_n_cg)
    if args.amg_refresh_interval is not None:
        if args.amg_refresh_interval < 1:
            raise ValueError(f"--amg-refresh-interval must be >= 1, got {args.amg_refresh_interval}")
        overrides["amg_refresh_interval"] = int(args.amg_refresh_interval)
    if getattr(args, "exact_subspace_hvp", False):
        overrides["use_exact_subspace_hvp"] = True
    if getattr(args, "history_subspace", False):
        overrides["use_history_subspace"] = True
    if getattr(args, "history_subspace_mode", None) is not None:
        overrides["history_subspace_mode"] = str(args.history_subspace_mode)
    return dataclasses.replace(base_cfg, **overrides)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    branch_map: dict[str, bool | Literal["auto"]] = {
        "auto": "auto",
        "ema": True,
        "online": False,
    }
    dev = torch.device(args.device)
    model, base_cfg, meta = load_npco_v2_checkpoint(
        args.checkpoint,
        device=dev,
        use_ema=branch_map[args.weight_branch],
        eval_mode=True,
    )
    assert isinstance(base_cfg, NPCOv2Config)
    cfg_full = resolve_eval_npco_solver_config(base_cfg, args, device=dev)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    solvers: list[BenchSolver] = []
    if args.include_no_gnn:
        solvers.append(
            NPCOv2BenchSolver.build_no_gnn_control(
                cfg_full,
                name=f"npco_v2_no_gnn_esc{cfg_full.max_escalations}_cg{cfg_full.tier1_n_cg}",
            )
        )
    if args.include_pure_tier0:
        cfg_t0 = dataclasses.replace(cfg_full, max_escalations=0)
        solvers.append(NPCOv2BenchSolver(model, cfg_t0, name="npco_v2_tier0"))
    solvers.append(
        NPCOv2BenchSolver(model, cfg_full, name=f"npco_v2_esc{cfg_full.max_escalations}_cg{cfg_full.tier1_n_cg}")
    )

    report: dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "metadata": meta,
        "K": args.k,
        "w_d": float(cfg_full.w_d),
        "w_c": float(cfg_full.w_c),
        "amg_refresh_interval": int(cfg_full.amg_refresh_interval),
        "suites": {},
    }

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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
