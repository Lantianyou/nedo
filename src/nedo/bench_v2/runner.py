"""Three-Stage Autoresearch Funnel Runner & Report Generator for NeDO V2 bench.

Funnel stages:
  - Stage 1 (`--stage 1`): Tier 0 (4 canaries) + Tier 1 Protocol A (fast minutes-scale screen)
  - Stage 2 (`--stage 2`): Tier 0 + Tier 1/2 Protocol A & Protocol B (full closed-loop rollout)
  - Stage 3 (`--stage 3 --unlock-holdout`): Tier 3 Holdout (physically isolated; forbidden in autoresearch)

Always runs classical baselines (`BlockJacobiPCGSolver` and `DampedNewtonCCDSolver`) on the
same GPU & same energy assembly for `iso-K` and `iso-wallclock` reference curves.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
from pathlib import Path
from typing import Any

import torch

from .gates import TwoStageReport, evaluate_two_stage_gates
from .manifest import BATCH1_SCENE_IDS, BENCH_VERSION, export_manifests, list_manifests
from .problem import BenchProblem
from .protocols import ProtocolAResult, ProtocolBResult, eval_protocol_a, eval_protocol_b
from .reference import load_or_build_reference
from .scenes_batch1 import build_scene
from .solvers import BenchSolver, BlockJacobiPCGSolver, DampedNewtonCCDSolver, LearnedNeDOSolver


def _set_deterministic(seed: int = 0) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def _gpu_name() -> str:
    if not torch.cuda.is_available():
        return "cpu"
    return str(torch.cuda.get_device_name(0))


def _git_sha() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short=12", "HEAD"], stderr=subprocess.DEVNULL)
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


def run_bench_v2(
    *,
    solvers: list[BenchSolver],
    scene_ids: list[str],
    ref_cache_dir: Path,
    out_dir: Path,
    device: torch.device,
    stage: int = 2,
    K: int = 15,
    iso_wallclock_ms: float | None = None,
    rollout_frames: int | None = None,
    target_eps: float = 1e-2,
    force_rebuild_ref: bool = False,
    allow_holdout: bool = False,
    parent_groups: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Execute NeDO V2 bench for a list of solvers (classical baselines + optional learned models)."""
    _set_deterministic(0)
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_cache_dir.mkdir(parents=True, exist_ok=True)

    # Export deterministic manifests alongside results
    export_manifests(out_dir / "manifests", include_holdout=False)

    problems: dict[str, BenchProblem] = {}
    refs: dict[str, dict[str, Any]] = {}
    certificates: dict[str, dict[str, Any]] = {}

    for sid in scene_ids:
        prob = build_scene(sid, device=device, allow_holdout=allow_holdout)
        problems[sid] = prob
        ref = load_or_build_reference(
            prob, ref_cache_dir, num_frames=rollout_frames, force_rebuild=force_rebuild_ref
        )
        refs[sid] = ref
        certificates[sid] = ref["certificate"]
        print(
            f"[ref] {sid:22s} | contract={prob.energy_contract:14s} | status={ref['certificate']['status']} "
            f"| max|g|={ref['certificate']['max_grad_inf']:.2e} | pen={ref['certificate']['total_penetrations']} "
            f"| tun={ref['certificate']['total_tunneling']} | sha={ref['ref_sha256'][:12]}",
            flush=True,
        )

    all_proto_a: dict[str, dict[str, ProtocolAResult]] = {}
    all_proto_b: dict[str, dict[str, ProtocolBResult]] = {}

    for solver in solvers:
        pa_map: dict[str, ProtocolAResult] = {}
        pb_map: dict[str, ProtocolBResult] = {}
        for sid, prob in problems.items():
            ra = eval_protocol_a(
                prob, solver, refs[sid], K=K, wall_budget_ms=iso_wallclock_ms, target_eps=target_eps
            )
            pa_map[sid] = ra
            # Stage 1 runs Tier 0 Protocol B (hard canaries) + Tier 1 Protocol A only;
            # Stage 2/3 runs Protocol B on all scenes.
            run_b = (stage >= 2) or (prob.manifest.tier == 0)
            if run_b:
                rb = eval_protocol_b(
                    prob, solver, refs[sid], num_frames=rollout_frames, K=K, wall_budget_ms=iso_wallclock_ms
                )
                pb_map[sid] = rb
            b_str = ""
            if sid in pb_map:
                rb = pb_map[sid]
                b_str = f" | B: pen={rb.total_penetrations} tun={rb.total_tunneling} disp={rb.disp_ratio:.3f}"
            print(
                f"[{solver.name:24s}] {sid:22s} | A: gap={ra.rel_energy_gap_median:.3e} "
                f"pg={ra.precond_grad_res_mean:.3e} {ra.step_wall_ms_mean:.2f}ms{b_str}",
                flush=True,
            )
        all_proto_a[solver.name] = pa_map
        all_proto_b[solver.name] = pb_map

    # Compute two-stage reports (extracting classical baseline group GMs for ratio reporting)
    raw_reports: dict[str, TwoStageReport] = {}
    for s in solvers:
        raw_reports[s.name] = evaluate_two_stage_gates(s.name, all_proto_a[s.name], all_proto_b[s.name])

    pcg_groups = None
    newton_groups = None
    for s in solvers:
        if "pcg" in s.name.lower() and not s.is_learned:
            pcg_groups = raw_reports[s.name].group_gm_rel_energy_gap
        elif "newton" in s.name.lower() and not s.is_learned:
            newton_groups = raw_reports[s.name].group_gm_rel_energy_gap

    reports: dict[str, TwoStageReport] = {}
    for s in solvers:
        reports[s.name] = evaluate_two_stage_gates(
            s.name,
            all_proto_a[s.name],
            all_proto_b[s.name],
            parent_groups=parent_groups,
            pcg_groups=pcg_groups,
            newton_groups=newton_groups,
        )

    summary = {
        "bench_version": BENCH_VERSION,
        "git_sha": _git_sha(),
        "gpu": _gpu_name(),
        "stage": stage,
        "K": K,
        "iso_wallclock_ms": iso_wallclock_ms,
        "scene_ids": scene_ids,
        "certificates": certificates,
        "reports": {k: v.to_dict() for k, v in reports.items()},
        "protocol_a": {s: {sid: r.to_dict() for sid, r in m.items()} for s, m in all_proto_a.items()},
        "protocol_b": {s: {sid: r.to_dict() for sid, r in m.items()} for s, m in all_proto_b.items()},
    }

    (out_dir / "bench_v2_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    md = render_markdown_report(summary)
    (out_dir / "bench_v2_report.md").write_text(md, encoding="utf-8")
    return summary


def render_markdown_report(summary: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append(f"# NeDO V2 Benchmark Report (`{summary['bench_version']}`)")
    lines.append("")
    lines.append(
        f"- **GPU**: `{summary['gpu']}` | **Git**: `{summary['git_sha']}` | "
        f"**Stage**: `{summary['stage']}` | **Budget**: `K={summary['K']}`"
        + (f", `wall={summary['iso_wallclock_ms']} ms`" if summary.get("iso_wallclock_ms") else "")
    )
    lines.append("")
    lines.append("## 1. Float64 Certified References")
    lines.append("| Scene | Contract | Status | `init_pen` | `pen/tun` | `max|g|_inf` | `mono` | `ref_sha256` |")
    lines.append("|---|---|---|---:|---|---:|---:|---|")
    for sid, c in summary["certificates"].items():
        lines.append(
            f"| `{sid}` | `{c['energy_contract']}` | **{c['status']}** | {c['init_penetrations']} "
            f"| {c['total_penetrations']}/{c['total_tunneling']} | {c['max_grad_inf']:.2e} "
            f"| {c['energy_monotone_rate']:.2f} | `{c['ref_sha256'][:12]}` |"
        )
    lines.append("")
    lines.append("## 2. Two-Stage Gate & Per-Group Geometric Means")
    lines.append("| Solver | Stage 1 Gate | Tier 0 | IPC 0-Pen | Non-Freeze | `spec_lock` GM | `contact_filter` GM | vs PCG (`spec/cnt`) | vs Newton (`spec/cnt`) |")
    lines.append("|---|---|---|---|---|---:|---:|---|---|")
    for sname, rep in summary["reports"].items():
        g = rep["group_gm_rel_energy_gap"]
        rp = rep["ratios_vs_pcg"]
        rn = rep["ratios_vs_newton"]
        sl = f"{g['spec_lock']:.3e}" if "spec_lock" in g else "—"
        cf = f"{g['contact_filter']:.3e}" if "contact_filter" in g else "—"
        pcg_s = f"{rp.get('spec_lock', float('nan')):.2f}x / {rp.get('contact_filter', float('nan')):.2f}x" if rp else "—"
        new_s = f"{rn.get('spec_lock', float('nan')):.2f}x / {rn.get('contact_filter', float('nan')):.2f}x" if rn else "—"
        lines.append(
            f"| `{sname}` | {'**PASS**' if rep['stage1_pass'] else '**FAIL**'} "
            f"| {'PASS' if rep['tier0_pass'] else 'FAIL'} "
            f"| {'PASS' if rep['ipc_zero_pen_pass'] else 'FAIL'} "
            f"| {'PASS' if rep['non_freeze_pass'] else 'FAIL'} "
            f"| {sl} | {cf} | {pcg_s} | {new_s} |"
        )
    lines.append("")
    lines.append("## 3. Per-Scene Protocol A, Protocol B & DAT Diagnostics")
    for sname in summary["reports"]:
        lines.append(f"### `{sname}`")
        lines.append(
            "| Scene | A: `relE_gap` | A: `||g||_D` | A: `ms` | B: `pen/tun` | B: `disp` | DAT `clip` / `w_N` / `w_T` / `dE+` / `ref` |"
        )
        lines.append("|---|---:|---:|---:|---|---:|---|")
        pa_map = summary["protocol_a"][sname]
        pb_map = summary["protocol_b"][sname]
        for sid, ra in pa_map.items():
            rb = pb_map.get(sid)
            b_pen = f"{rb['total_penetrations']}/{rb['total_tunneling']}" if rb else "—"
            b_disp = f"{rb['disp_ratio']:.3f}" if (rb and math.isfinite(rb["disp_ratio"])) else "—"
            dd = ra.get("dat_diag") or (rb.get("dat_diag") if rb else None)
            if dd:
                d_str = (
                    f"{dd['clip_frac']:.2f} / {dd['waste_norm_ratio_normal']:.2f} / "
                    f"{dd['waste_norm_ratio_tangent']:.2f} / {dd['delta_e_post_mean']:.2e} / {dd['dat_refreshes']}"
                )
            else:
                d_str = "—"
            lines.append(
                f"| `{sid}` | {ra['rel_energy_gap_median']:.3e} | {ra['precond_grad_res_mean']:.3e} "
                f"| {ra['step_wall_ms_mean']:.2f} | {b_pen} | {b_disp} | {d_str} |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description="NeDO V2 Orthogonal Solver Benchmark Suite (bench_v2)")
    p.add_argument("--out", type=str, required=True, help="Output directory for manifests, JSON, and Markdown report")
    p.add_argument("--ref-cache", type=str, required=True, help="Directory for certified float64 reference bundles")
    p.add_argument("--ckpt", type=str, default=None, help="Optional NeDO checkpoint path to evaluate")
    p.add_argument("--name", type=str, default="candidate", help="Label for the evaluated checkpoint")
    p.add_argument("--stage", type=int, default=2, choices=(1, 2, 3), help="Funnel stage (1=fast A, 2=full A+B, 3=holdout)")
    p.add_argument("--unlock-holdout", action="store_true", help="Required flag to run Tier 3 Holdout (forbidden in autoresearch)")
    p.add_argument("--K", type=int, default=15, help="Iteration budget per frame (iso-K)")
    p.add_argument("--iso-wallclock-ms", type=float, default=None, help="Optional per-frame wall-clock budget in ms")
    p.add_argument("--rollout-frames", type=int, default=None, help="Optional frame count override for Protocol B / refs")
    p.add_argument("--scenes", type=str, default=None, help="Comma-separated scene_ids (default: Batch 1 8 scenes)")
    p.add_argument("--skip-baselines", action="store_true", help="Skip classical PCG/Newton baselines (not recommended)")
    p.add_argument("--force-rebuild-ref", action="store_true", help="Rebuild float64 certified references from scratch")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    if args.stage == 3 and not args.unlock_holdout:
        raise SystemExit("Stage 3 (Tier 3 Holdout) requires --unlock-holdout and must never run inside autoresearch.")

    device = torch.device(args.device)
    if args.scenes:
        scene_ids = [s.strip() for s in args.scenes.split(",") if s.strip()]
    elif args.stage == 3:
        scene_ids = [m.scene_id for m in list_manifests(tiers=(3,), implemented_only=True, allow_holdout=True)]
    else:
        scene_ids = list(BATCH1_SCENE_IDS)

    solvers: list[BenchSolver] = []
    if not args.skip_baselines:
        solvers.append(BlockJacobiPCGSolver())
        solvers.append(DampedNewtonCCDSolver())
    if args.ckpt is not None:
        solvers.append(LearnedNeDOSolver.from_checkpoint(args.ckpt, device=device, name=args.name))

    if not solvers:
        raise SystemExit("No solvers selected (provide --ckpt or omit --skip-baselines).")

    run_bench_v2(
        solvers=solvers,
        scene_ids=scene_ids,
        ref_cache_dir=Path(args.ref_cache),
        out_dir=Path(args.out),
        device=device,
        stage=args.stage,
        K=args.K,
        iso_wallclock_ms=args.iso_wallclock_ms,
        rollout_frames=args.rollout_frames,
        force_rebuild_ref=args.force_rebuild_ref,
        allow_holdout=args.unlock_holdout,
    )


if __name__ == "__main__":
    main()
