"""First-principles Unified Parallel Benchmark Engine for NeDO (`nedo.bench_v2.unified`).

Replaces the legacy split between `eval_v2` and single-GPU `bench_v2` with ONE
orthogonal, float64-certified, multi-GPU parallel benchmark:
  - 13 core scenes covering Tier 0 (4 mathematical invariant canaries) and all 4
    Tier 1 groups across all 4 physics families (Cloth/Tet/Rod/ABD) + 4-way coupling.
  - Pre-cached classical baselines (Block-Jacobi PCG & Damped Newton-CCD) so every
    candidate run reports exact `vs PCG` and `vs Newton` ratios at zero baseline cost.
  - Multi-K scaling contraction (`rho_K = GM(K=30) / GM(K=15)`).
  - Multi-GPU cluster sharding across `gpu-131` + `gpu-133` eval pool (~1-3 min).
  - Single canonical JSON + Markdown report + append-only `experiments.jsonl` ledger.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from .gates import GM_FLOOR, TwoStageReport, evaluate_two_stage_gates
from .manifest import BENCH_VERSION, TIER1_GROUPS, UNIFIED_CORE_SCENE_IDS
from .protocols import ProtocolAResult, ProtocolBResult, eval_protocol_a, eval_protocol_b
from .reference import load_or_build_reference
from .runner import _git_sha, _gpu_name, _set_deterministic
from .scenes_batch1 import build_scene
from .scenes_tier1_extra import EXTENDED_STRESS_SCENE_IDS, TIER1_EXTRA_SCENE_IDS
from .scenes_tier2_manip import TIER2_MANIP_WAVE1_SCENE_IDS
from .scenes_tier2_wave2 import TIER2_MANIP_WAVE2_SCENE_IDS
from .scenes_tier3_holdout import TIER3_HOLDOUT_SCENE_IDS
from .scorecard import (
    EXTENDED_WAVE1_SCENE_IDS,
    ORIGINAL_NEDO_DEFAULT_CKPT,
    ORIGINAL_NEDO_NAME,
    SCORECARD_GROUPS,
    build_ratchet_scorecard,
    render_scorecard_markdown,
)
from .solvers import BenchSolver, BlockJacobiPCGSolver, DampedNewtonCCDSolver, LearnedNeDOSolver

DEFAULT_REF_CACHE = Path("/data/shared/ref_caches/bench_unified")
DEFAULT_EXTENDED_REF_CACHE = Path("/data/shared/ref_caches/bench_v2_extended")
DEFAULT_WAVE2_REF_CACHE = Path("/data/shared/ref_caches/bench_v2_wave2")
DEFAULT_HOLDOUT_REF_CACHE = Path("/data/shared/ref_caches/bench_v2_holdout_sealed")
DEFAULT_BASELINES_CACHE = DEFAULT_REF_CACHE / "baselines_rtx4090.json"
DEFAULT_EXTENDED_BASELINES_CACHE = DEFAULT_EXTENDED_REF_CACHE / "baselines_rtx4090.json"
DEFAULT_WAVE2_BASELINES_CACHE = DEFAULT_WAVE2_REF_CACHE / "baselines_rtx4090.json"
DEFAULT_HOLDOUT_BASELINES_CACHE = DEFAULT_HOLDOUT_REF_CACHE / "baselines_rtx4090.json"
DEFAULT_LEDGER = Path("/data/shared/runs/unified/experiments.jsonl")
DEFAULT_EVAL_POOL: tuple[str, ...] = (
    "gpu-131:1",
    "gpu-131:2",
    "gpu-131:6",
    "gpu-133:1",
    "gpu-133:2",
    "gpu-133:3",
)
REMOTE_PYTHON = "/data/workspace/nedo-foundation/.venv/bin/python"

PROFILES: dict[str, dict[str, Any]] = {
    "fast": {"stage": 1, "ks": [30], "scenes": list(UNIFIED_CORE_SCENE_IDS)},
    "standard": {"stage": 2, "ks": [15, 30], "scenes": list(UNIFIED_CORE_SCENE_IDS)},
    "full": {"stage": 2, "ks": [15, 30], "scenes": list(UNIFIED_CORE_SCENE_IDS), "e2e": True},
    "extended": {
        "stage": 2,
        "ks": [15, 30],
        "scenes": list(EXTENDED_WAVE1_SCENE_IDS),
        "extended": True,
    },
    "tier1_extra": {
        "stage": 2,
        "ks": [15, 30],
        "scenes": list(TIER1_EXTRA_SCENE_IDS),
        "extended": True,
    },
    "manip": {
        "stage": 2,
        "ks": [15, 30],
        "scenes": list(TIER2_MANIP_WAVE1_SCENE_IDS),
        "extended": True,
    },
    "scale": {
        "stage": 2,
        "ks": [15, 30],
        "scenes": list(EXTENDED_STRESS_SCENE_IDS),
        "extended": True,
    },
    "all": {
        "stage": 2,
        "ks": [15, 30],
        "scenes": [*UNIFIED_CORE_SCENE_IDS, *EXTENDED_WAVE1_SCENE_IDS],
        "extended": True,
    },
    "wave2": {
        "stage": 2,
        "ks": [15, 30],
        "scenes": list(TIER2_MANIP_WAVE2_SCENE_IDS),
        "extended": True,
        "ref_cache": DEFAULT_WAVE2_REF_CACHE,
        "baselines_cache": DEFAULT_WAVE2_BASELINES_CACHE,
    },
    "holdout_sealed": {
        "stage": 2,
        "ks": [15, 30],
        "scenes": list(TIER3_HOLDOUT_SCENE_IDS),
        "extended": True,
        "holdout": True,
        "ref_cache": DEFAULT_HOLDOUT_REF_CACHE,
        "baselines_cache": DEFAULT_HOLDOUT_BASELINES_CACHE,
    },
}


def _rehydrate_pa(d: dict[str, Any]) -> ProtocolAResult:
    return ProtocolAResult(**d)


def _rehydrate_pb(d: dict[str, Any]) -> ProtocolBResult:
    return ProtocolBResult(**d)


def _run_shard_local(
    *,
    scene_ids: list[str],
    ks: list[int],
    stage: int,
    ref_cache_dir: Path,
    device: torch.device,
    ckpt: str | None,
    name: str,
    anchor_ckpt: str | None = None,
    anchor_name: str = ORIGINAL_NEDO_NAME,
    include_classical: bool,
    newton_proto_a_only: bool = False,
    rollout_frames: int | None,
    force_rebuild_ref: bool,
    use_fused: bool,
    allow_holdout: bool = False,
) -> dict[str, Any]:
    _set_deterministic(0)
    ref_cache_dir.mkdir(parents=True, exist_ok=True)

    solvers: list[BenchSolver] = []
    if include_classical:
        solvers.append(BlockJacobiPCGSolver())
        solvers.append(DampedNewtonCCDSolver())
    if anchor_ckpt is not None:
        solvers.append(LearnedNeDOSolver.from_checkpoint(anchor_ckpt, device=device, name=anchor_name, use_fused=use_fused))
    if ckpt is not None:
        solvers.append(LearnedNeDOSolver.from_checkpoint(ckpt, device=device, name=name, use_fused=use_fused))

    certificates: dict[str, dict[str, Any]] = {}
    by_k: dict[str, dict[str, Any]] = {
        str(k): {"protocol_a": {s.name: {} for s in solvers}, "protocol_b": {s.name: {} for s in solvers}}
        for k in ks
    }

    for sid in scene_ids:
        prob = build_scene(sid, device=device, allow_holdout=allow_holdout)
        ref = load_or_build_reference(
            prob, ref_cache_dir, num_frames=rollout_frames, force_rebuild=force_rebuild_ref
        )
        certificates[sid] = ref["certificate"]
        print(
            f"[ref] {sid:22s} | {ref['certificate']['status']} "
            f"| max|g|={ref['certificate']['max_grad_inf']:.2e} | pen={ref['certificate']['total_penetrations']}",
            flush=True,
        )
        for k in ks:
            k_key = str(k)
            for solver in solvers:
                ra = eval_protocol_a(prob, solver, ref, K=k)
                by_k[k_key]["protocol_a"][solver.name][sid] = ra.to_dict()
                skip_newton_b = newton_proto_a_only and isinstance(solver, DampedNewtonCCDSolver)
                run_b = ((stage >= 2) or (prob.manifest.tier == 0)) and not skip_newton_b
                if run_b:
                    rb = eval_protocol_b(prob, solver, ref, num_frames=rollout_frames, K=k)
                    by_k[k_key]["protocol_b"][solver.name][sid] = rb.to_dict()
                    b_msg = f" | B: pen={rb.total_penetrations} disp={rb.disp_ratio:.2f} rot={rb.body_rot_err_max_deg:.1f}deg"
                else:
                    b_msg = ""
                print(
                    f"[K={k:2d}][{solver.name:24s}] {sid:22s} | A: gap={ra.rel_energy_gap_median:.3e} "
                    f"pg={ra.precond_grad_res_mean:.3e} {ra.step_wall_ms_mean:.1f}ms{b_msg}",
                    flush=True,
                )

    return {
        "gpu": _gpu_name(),
        "scene_ids": scene_ids,
        "ks": ks,
        "stage": stage,
        "certificates": certificates,
        "by_k": by_k,
    }


def _extract_group_gms_from_baselines(
    baselines: dict[str, Any] | None, k: int
) -> tuple[dict[str, float] | None, dict[str, float] | None, dict[str, float] | None]:
    if not baselines:
        return None, None, None
    k_block = baselines.get("by_k", {}).get(str(k), {})
    reps = k_block.get("reports", {})
    pcg_rep = reps.get("baseline_block_jacobi_pcg")
    newton_rep = reps.get("baseline_damped_newton_ccd")
    pcg_gm = pcg_rep.get("group_gm_rel_energy_gap") if pcg_rep else None
    newton_gm = newton_rep.get("group_gm_rel_energy_gap") if newton_rep else None
    pcg_ms = pcg_rep.get("group_wall_ms_mean") if pcg_rep else None
    return pcg_gm, newton_gm, pcg_ms


def _merge_and_score(
    *,
    shards: list[dict[str, Any]],
    scene_ids: list[str],
    ks: list[int],
    stage: int,
    profile: str,
    ckpt: str | None,
    name: str,
    baselines_cache: dict[str, Any] | None,
    wall_s: float,
    e2e_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    certificates: dict[str, dict[str, Any]] = {}
    merged_by_k: dict[str, dict[str, Any]] = {}
    solver_names: list[str] = []

    for sh in shards:
        certificates.update(sh["certificates"])
    for k in ks:
        k_key = str(k)
        pa_all: dict[str, dict[str, Any]] = {}
        pb_all: dict[str, dict[str, Any]] = {}
        for sh in shards:
            kb = sh["by_k"][k_key]
            for sname, smap in kb["protocol_a"].items():
                if sname not in solver_names:
                    solver_names.append(sname)
                pa_all.setdefault(sname, {}).update(smap)
            for sname, smap in kb["protocol_b"].items():
                pb_all.setdefault(sname, {}).update(smap)

        # Compute raw reports first to extract in-run baselines if present
        raw_reports: dict[str, TwoStageReport] = {}
        for sname in solver_names:
            pa_obj = {sid: _rehydrate_pa(d) for sid, d in pa_all.get(sname, {}).items()}
            pb_obj = {sid: _rehydrate_pb(d) for sid, d in pb_all.get(sname, {}).items()}
            raw_reports[sname] = evaluate_two_stage_gates(sname, pa_obj, pb_obj)

        pcg_gm, newton_gm, pcg_ms = _extract_group_gms_from_baselines(baselines_cache, k)
        if "baseline_block_jacobi_pcg" in raw_reports:
            pcg_gm = raw_reports["baseline_block_jacobi_pcg"].group_gm_rel_energy_gap
            pcg_ms = raw_reports["baseline_block_jacobi_pcg"].group_wall_ms_mean
        if "baseline_damped_newton_ccd" in raw_reports:
            newton_gm = raw_reports["baseline_damped_newton_ccd"].group_gm_rel_energy_gap

        reports: dict[str, dict[str, Any]] = {}
        diagnostics: dict[str, dict[str, Any]] = {}
        for sname in solver_names:
            pa_obj = {sid: _rehydrate_pa(d) for sid, d in pa_all.get(sname, {}).items()}
            pb_obj = {sid: _rehydrate_pb(d) for sid, d in pb_all.get(sname, {}).items()}
            rep = evaluate_two_stage_gates(
                sname, pa_obj, pb_obj, pcg_groups=pcg_gm, newton_groups=newton_gm
            )
            rep_d = rep.to_dict()
            # Wallclock speedup vs PCG (pcg_ms / solver_ms; >1 means faster than PCG)
            speedup_vs_pcg: dict[str, float] = {}
            if pcg_ms:
                for grp, ms in rep.group_wall_ms_mean.items():
                    p_ms = pcg_ms.get(grp)
                    if p_ms and ms > 0:
                        speedup_vs_pcg[grp] = round(float(p_ms / ms), 3)
            rep_d["wall_speedup_vs_pcg"] = speedup_vs_pcg
            reports[sname] = rep_d

            # Extract rigid/coupled + DAT aggregate diagnostics
            rot_max = max((r.body_rot_err_max_deg for r in pb_obj.values()), default=0.0)
            com_max = max((r.body_pos_err_max_mm for r in pb_obj.values()), default=0.0)
            dat_rows = [r.dat_diag for r in pa_obj.values() if r.dat_diag is not None]
            if dat_rows:
                dat_summary = {
                    "clip_frac": sum(float(d["clip_frac"]) for d in dat_rows) / len(dat_rows),
                    "waste_N": sum(float(d["waste_norm_ratio_normal"]) for d in dat_rows) / len(dat_rows),
                    "waste_T": sum(float(d["waste_norm_ratio_tangent"]) for d in dat_rows) / len(dat_rows),
                    "delta_e_post": sum(float(d["delta_e_post_mean"]) for d in dat_rows) / len(dat_rows),
                }
            else:
                dat_summary = None
            diagnostics[sname] = {
                "rot_err_max_deg": round(float(rot_max), 3),
                "com_err_max_mm": round(float(com_max), 3),
                "dat_mean": dat_summary,
            }

        merged_by_k[k_key] = {
            "reports": reports,
            "diagnostics": diagnostics,
            "protocol_a": pa_all,
            "protocol_b": pb_all,
        }

    # K-scaling contraction ratio: GM(K_max) / GM(K_min) (< 1.0 means monotone improvement)
    k_scaling: dict[str, dict[str, float]] = {}
    if len(ks) >= 2:
        k_lo, k_hi = str(min(ks)), str(max(ks))
        for sname in solver_names:
            g_lo = merged_by_k[k_lo]["reports"][sname]["group_gm_rel_energy_gap"]
            g_hi = merged_by_k[k_hi]["reports"][sname]["group_gm_rel_energy_gap"]
            ratios: dict[str, float] = {}
            for grp in SCORECARD_GROUPS:
                if grp in g_lo and grp in g_hi and math.isfinite(g_lo[grp]) and math.isfinite(g_hi[grp]):
                    ratios[grp] = round(float(g_hi[grp] / max(g_lo[grp], GM_FLOOR)), 4)
            k_scaling[sname] = ratios

    return {
        "bench_version": f"{BENCH_VERSION}-unified",
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_sha": _git_sha(),
        "gpu": shards[0]["gpu"] if shards else _gpu_name(),
        "profile": profile,
        "stage": stage,
        "ks": ks,
        "ckpt": ckpt,
        "name": name,
        "wall_s": round(float(wall_s), 2),
        "scene_ids": scene_ids,
        "certificates": certificates,
        "by_k": merged_by_k,
        "k_scaling": k_scaling,
        "e2e_speed": e2e_metrics,
    }


def render_unified_markdown(summary: dict[str, Any]) -> str:
    lines: list[str] = [
        f"# NeDO Unified Benchmark Report (`{summary['bench_version']}`)",
        "",
        f"- **Name**: `{summary['name']}` | **Profile**: `{summary['profile']}` | **Stage**: `{summary['stage']}` | "
        f"**K**: `{summary['ks']}` | **Git**: `{summary['git_sha']}` | **GPU**: `{summary['gpu']}` | "
        f"**Wall**: `{summary['wall_s']}s`",
        "",
    ]
    if summary.get("ckpt"):
        lines.append(f"- **Checkpoint**: `{summary['ckpt']}`")
        lines.append("")

    for k in summary["ks"]:
        k_key = str(k)
        kb = summary["by_k"][k_key]
        lines.append(f"## Results at `K={k}`")
        lines.append(
            "| Solver | Gate | T0 | IPC0 | NonFrz | `spec_lock` | `nonlin` | `contact` | `time` | "
            "vs PCG (`spec/nonlin/cnt/time`) | `rot/com` | DAT `clip/wN/wT` |"
        )
        lines.append("|---|---|---|---|---|---:|---:|---:|---:|---|---|---|")
        for sname, rep in kb["reports"].items():
            g = rep["group_gm_rel_energy_gap"]
            rp = rep["ratios_vs_pcg"]
            diag = kb["diagnostics"][sname]

            def _fmt(d: dict[str, float], key: str) -> str:
                return f"{d[key]:.2e}" if key in d else "—"

            def _fmtr(d: dict[str, float], key: str) -> str:
                return f"{d[key]:.2f}x" if key in d else "—"

            pcg_str = "/".join(_fmtr(rp, grp) for grp in TIER1_GROUPS)
            rot_com = f"{diag['rot_err_max_deg']:.1f}° / {diag['com_err_max_mm']:.1f}mm"
            dm = diag.get("dat_mean")
            dat_str = (
                f"{dm['clip_frac']:.2f}/{dm['waste_N']:.2f}/{dm['waste_T']:.2f}" if dm is not None else "—"
            )
            lines.append(
                f"| `{sname}` | **{'PASS' if rep['stage1_pass'] else 'FAIL'}** | "
                f"{'P' if rep['tier0_pass'] else 'F'} | {'P' if rep['ipc_zero_pen_pass'] else 'F'} | "
                f"{'P' if rep['non_freeze_pass'] else 'F'} | "
                f"{_fmt(g, 'spec_lock')} | {_fmt(g, 'nonlin_lowfreq')} | "
                f"{_fmt(g, 'contact_filter')} | {_fmt(g, 'friction_time')} | "
                f"{pcg_str} | {rot_com} | {dat_str} |"
            )
        lines.append("")
        # List any Stage 1 violations concisely
        for sname, rep in kb["reports"].items():
            viols = rep.get("violations", [])
            if viols:
                v_str = ", ".join(f"`{v['scene_id']}:{v['rule']}={v['value']}`" for v in viols[:6])
                extra = f" (+{len(viols) - 6} more)" if len(viols) > 6 else ""
                lines.append(f"- `{sname}` violations: {v_str}{extra}")
        lines.append("")

    if summary.get("k_scaling"):
        lines.append(f"## K-Scaling Contraction (`GM(K={max(summary['ks'])}) / GM(K={min(summary['ks'])})`, `<1.0` = better)")
        lines.append("| Solver | `spec_lock` | `nonlin_lowfreq` | `contact_filter` | `friction_time` |")
        lines.append("|---|---:|---:|---:|---:|")
        for sname, ratios in summary["k_scaling"].items():
            cols = [f"{ratios[g]:.3f}" if g in ratios else "—" for g in TIER1_GROUPS]
            lines.append(f"| `{sname}` | " + " | ".join(cols) + " |")
        lines.append("")

    if summary.get("e2e_speed"):
        lines.append("## E2E CUDA-Graph Speed (Exclusive `gpu-133:0`)")
        lines.append(f"```json\n{json.dumps(summary['e2e_speed'], indent=2)}\n```")
        lines.append("")

    return "\n".join(lines)


def _append_ledger(summary: dict[str, Any], ledger_path: Path) -> None:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    primary_k = str(max(summary["ks"]))
    sname = summary["name"]
    kb = summary["by_k"][primary_k]
    rep = kb["reports"].get(sname) or next(iter(kb["reports"].values()))
    diag = kb["diagnostics"].get(sname) or next(iter(kb["diagnostics"].values()))
    row = {
        "ts": summary["timestamp_utc"],
        "name": sname,
        "git_sha": summary["git_sha"],
        "ckpt": summary["ckpt"],
        "profile": summary["profile"],
        "primary_k": int(primary_k),
        "stage1_pass": rep["stage1_pass"],
        "tier0_pass": rep["tier0_pass"],
        "ipc_zero_pen_pass": rep["ipc_zero_pen_pass"],
        "non_freeze_pass": rep["non_freeze_pass"],
        "n_violations": len(rep["violations"]),
        "group_gm": rep["group_gm_rel_energy_gap"],
        "vs_pcg": rep["ratios_vs_pcg"],
        "vs_newton": rep["ratios_vs_newton"],
        "wall_speedup_vs_pcg": rep.get("wall_speedup_vs_pcg", {}),
        "k_scaling": summary["k_scaling"].get(sname, {}),
        "rot_err_max_deg": diag["rot_err_max_deg"],
        "com_err_max_mm": diag["com_err_max_mm"],
        "dat_mean": diag["dat_mean"],
        "wall_s": summary["wall_s"],
    }
    with ledger_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")


def _partition_scenes(scene_ids: list[str], n_workers: int) -> list[list[str]]:
    buckets: list[list[str]] = [[] for _ in range(max(1, min(n_workers, len(scene_ids))))]
    for i, sid in enumerate(scene_ids):
        buckets[i % len(buckets)].append(sid)
    return [b for b in buckets if b]


def _run_remote_shard(
    *,
    slot: str,
    checkout_dir: str,
    scene_ids: list[str],
    ks: list[int],
    stage: int,
    ref_cache_dir: Path,
    shard_out: Path,
    ckpt: str | None,
    name: str,
    anchor_ckpt: str | None = None,
    anchor_name: str = ORIGINAL_NEDO_NAME,
    include_classical: bool,
    newton_proto_a_only: bool = False,
    rollout_frames: int | None,
    force_rebuild_ref: bool,
    use_fused: bool,
    allow_holdout: bool = False,
) -> dict[str, Any]:
    host, gpu_idx = slot.split(":", 1)
    cmd_parts = [
        f"cd '{checkout_dir}'",
        f"PYTHONPATH='{checkout_dir}/src'",
        f"CUDA_VISIBLE_DEVICES={gpu_idx}",
        f"'{REMOTE_PYTHON}' -u -m nedo.bench_v2.unified --worker",
        f"--scenes '{','.join(scene_ids)}'",
        f"--K '{','.join(str(k) for k in ks)}'",
        f"--stage {stage}",
        f"--ref-cache '{ref_cache_dir}'",
        f"--out-json '{shard_out}'",
        f"--name '{name}'",
    ]
    if anchor_ckpt is not None:
        cmd_parts.append(f"--anchor-ckpt '{anchor_ckpt}'")
        cmd_parts.append(f"--anchor-name '{anchor_name}'")
    if ckpt is not None:
        cmd_parts.append(f"--ckpt '{ckpt}'")
    if include_classical:
        cmd_parts.append("--include-classical")
    if newton_proto_a_only:
        cmd_parts.append("--newton-proto-a-only")
    if rollout_frames is not None:
        cmd_parts.append(f"--rollout-frames {rollout_frames}")
    if force_rebuild_ref:
        cmd_parts.append("--force-rebuild-ref")
    if not use_fused:
        cmd_parts.append("--no-fused")
    if allow_holdout:
        cmd_parts.append("--allow-holdout")

    remote_cmd = f"mkdir -p '{shard_out.parent}' && " + " ".join(cmd_parts[:1]) + " && " + " ".join(cmd_parts[1:])
    proc: subprocess.CompletedProcess[str] | None = None
    for attempt in range(3):
        proc = subprocess.run(
            ["ssh", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=30", host, remote_cmd],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 or proc.returncode != 255:
            break
        time.sleep(2.0 * (attempt + 1))
    assert proc is not None
    if proc.returncode != 0:
        raise RuntimeError(
            f"Shard on {slot} ({scene_ids}) failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
        )
    # Read shard JSON via ssh (works even when local host does not mount /data/shared)
    cat_proc: subprocess.CompletedProcess[str] | None = None
    for attempt in range(3):
        cat_proc = subprocess.run(
            ["ssh", "-o", "ConnectTimeout=20", host, f"cat '{shard_out}'"],
            capture_output=True,
            text=True,
            check=False,
        )
        if cat_proc.returncode == 0:
            break
        time.sleep(1.5 * (attempt + 1))
    assert cat_proc is not None and cat_proc.returncode == 0, f"Failed to read {shard_out}: {cat_proc.stderr if cat_proc else ''}"
    return json.loads(cat_proc.stdout)


def _read_remote_or_local_json(path: Path, ssh_host: str | None) -> dict[str, Any] | None:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    if ssh_host:
        proc = subprocess.run(
            ["ssh", "-o", "ConnectTimeout=10", ssh_host, f"test -f '{path}' && cat '{path}'"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return json.loads(proc.stdout)
    return None


def _write_remote_or_local_text(path: Path, text: str, ssh_host: str | None) -> None:
    if ssh_host is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return
    subprocess.run(
        ["ssh", "-o", "ConnectTimeout=10", ssh_host, f"mkdir -p '{path.parent}' && cat > '{path}'"],
        input=text,
        text=True,
        check=True,
    )


def _append_remote_or_local_line(path: Path, line: str, ssh_host: str | None) -> None:
    if ssh_host is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(line)
        return
    subprocess.run(
        ["ssh", "-o", "ConnectTimeout=10", ssh_host, f"mkdir -p '{path.parent}' && cat >> '{path}'"],
        input=line,
        text=True,
        check=True,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="NeDO Unified First-Principles Parallel Benchmark")
    ap.add_argument("--worker", action="store_true", help="Internal worker mode for a single GPU shard")
    ap.add_argument("--profile", "--suite", dest="profile", choices=tuple(PROFILES.keys()), default="standard")
    ap.add_argument("--stage", type=int, choices=(1, 2), default=None)
    ap.add_argument("--K", type=str, default=None, help="Comma-separated K budgets (e.g. 15,30)")
    ap.add_argument("--scenes", type=str, default=None, help="Comma-separated scene IDs")
    ap.add_argument("--ckpt", type=str, default=None, help="Learned checkpoint path")
    ap.add_argument("--name", type=str, default="learned_model")
    ap.add_argument("--anchor-ckpt", type=str, default=None, help="Optional anchor checkpoint (e.g. Original NeDO checkpoints/2026-12-05.pt)")
    ap.add_argument("--anchor-name", type=str, default=ORIGINAL_NEDO_NAME, help="Solver label for --anchor-ckpt")
    ap.add_argument("--include-original-nedo", action="store_true", help="Include Original NeDO (checkpoints/2026-12-05.pt) as baseline anchor")
    ap.add_argument("--include-classical", action="store_true", help="Run PCG & Damped Newton-CCD baselines")
    ap.add_argument(
        "--newton-proto-a-only",
        action="store_true",
        help="Run DampedNewtonCCD on Protocol A keyframes only (avoids redundant 120f Newton rollouts when f64 ref is already certified)",
    )
    ap.add_argument("--build-baselines", action="store_true", help="Certify refs + compute & cache classical baselines")
    ap.add_argument("--ref-cache", type=Path, default=None)
    ap.add_argument("--baselines-cache", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=False, default=None)
    ap.add_argument("--out-json", type=Path, default=None, help="Worker output JSON path")
    ap.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    ap.add_argument("--no-ledger", action="store_true")
    ap.add_argument("--rollout-frames", type=int, default=None)
    ap.add_argument("--force-rebuild-ref", action="store_true")
    ap.add_argument("--no-fused", action="store_true")
    ap.add_argument(
        "--allow-holdout",
        action="store_true",
        help="Explicitly unlock Tier-3 Sealed Holdout scenes (never enabled in autoresearch)",
    )
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--cluster", action="store_true", help="Fan out shards across remote cluster eval pool via SSH")
    ap.add_argument("--merge-shards", action="store_true", help="Merge existing shard_*.json files in --out/shards without re-running")
    ap.add_argument("--pool", type=str, default=",".join(DEFAULT_EVAL_POOL), help="Comma-separated host:gpu slots")
    ap.add_argument("--checkout-dir", type=str, default=None, help="Remote NFS checkout dir for --cluster")
    args = ap.parse_args(argv)

    prof = PROFILES[args.profile]
    is_extended = bool(prof.get("extended", False))
    if prof.get("holdout", False) and not args.allow_holdout:
        raise PermissionError(
            "Profile 'holdout_sealed' belongs to Tier 3 Sealed Holdout; "
            "pass --allow-holdout explicitly (never enabled in autoresearch)."
        )
    stage = int(args.stage if args.stage is not None else prof["stage"])
    ks = [int(x) for x in args.K.split(",")] if args.K else list(prof["ks"])
    scene_ids = [s.strip() for s in args.scenes.split(",") if s.strip()] if args.scenes else list(prof["scenes"])
    default_ref = prof.get("ref_cache", DEFAULT_EXTENDED_REF_CACHE if is_extended else DEFAULT_REF_CACHE)
    default_baselines = prof.get(
        "baselines_cache", DEFAULT_EXTENDED_BASELINES_CACHE if is_extended else DEFAULT_BASELINES_CACHE
    )
    ref_cache = args.ref_cache if args.ref_cache is not None else default_ref
    baselines_cache_path = args.baselines_cache if args.baselines_cache is not None else default_baselines
    anchor_ckpt = args.anchor_ckpt
    if anchor_ckpt is None and args.include_original_nedo:
        anchor_ckpt = ORIGINAL_NEDO_DEFAULT_CKPT

    if args.worker:
        assert args.out_json is not None, "--worker requires --out-json"
        dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
        shard = _run_shard_local(
            scene_ids=scene_ids,
            ks=ks,
            stage=stage,
            ref_cache_dir=ref_cache,
            device=dev,
            ckpt=args.ckpt,
            name=args.name,
            anchor_ckpt=anchor_ckpt,
            anchor_name=args.anchor_name,
            include_classical=args.include_classical,
            newton_proto_a_only=args.newton_proto_a_only,
            rollout_frames=args.rollout_frames,
            force_rebuild_ref=args.force_rebuild_ref,
            use_fused=not args.no_fused,
            allow_holdout=args.allow_holdout,
        )
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(shard, indent=2) + "\n", encoding="utf-8")
        return 0

    include_classical = bool(args.include_classical or args.build_baselines)
    if args.ckpt is None and anchor_ckpt is None and not include_classical:
        ap.error("Provide --ckpt, --anchor-ckpt / --include-original-nedo, or --include-classical / --build-baselines")

    out_dir = args.out or Path(f"/data/shared/runs/unified/bench/{args.name}_{args.profile}")
    t0 = time.perf_counter()
    ssh_host: str | None = None

    if args.merge_shards:
        slots = [s.strip() for s in args.pool.split(",") if s.strip()]
        ssh_host = slots[0].split(":", 1)[0] if args.cluster else None
        shards = []
        if ssh_host:
            ls_out = subprocess.check_output(
                ["ssh", "-o", "ConnectTimeout=15", ssh_host, f"ls -1 '{out_dir}/shards'/shard_*.json | sort -V"],
                text=True,
            ).splitlines()
            for p_str in ls_out:
                raw = subprocess.check_output(["ssh", "-o", "ConnectTimeout=15", ssh_host, f"cat '{p_str}'"], text=True)
                shards.append(json.loads(raw))
        else:
            for p in sorted((out_dir / "shards").glob("shard_*.json")):
                shards.append(json.loads(p.read_text(encoding="utf-8")))
    elif args.cluster:
        slots = [s.strip() for s in args.pool.split(",") if s.strip()]
        ssh_host = slots[0].split(":", 1)[0]
        checkout_dir = args.checkout_dir
        if not checkout_dir:
            repo_root = Path(__file__).resolve().parents[3]
            sync_script = repo_root / "scripts" / "cluster" / "sync_sha.sh"
            checkout_dir = subprocess.check_output(["bash", str(sync_script)], text=True).strip()
            print(f"[cluster] synced immutable checkout: {checkout_dir}", flush=True)
        buckets = _partition_scenes(scene_ids, len(slots))
        print(f"[cluster] fanning out {len(scene_ids)} scenes across {len(buckets)} GPUs: {slots[:len(buckets)]}", flush=True)
        shards: list[dict[str, Any]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(buckets)) as ex:
            futs = [
                ex.submit(
                    _run_remote_shard,
                    slot=slots[i],
                    checkout_dir=checkout_dir,
                    scene_ids=buckets[i],
                    ks=ks,
                    stage=stage,
                    ref_cache_dir=ref_cache,
                    shard_out=out_dir / "shards" / f"shard_{i}.json",
                    ckpt=args.ckpt,
                    name=args.name,
                    anchor_ckpt=anchor_ckpt,
                    anchor_name=args.anchor_name,
                    include_classical=include_classical,
                    newton_proto_a_only=args.newton_proto_a_only,
                    rollout_frames=args.rollout_frames,
                    force_rebuild_ref=args.force_rebuild_ref,
                    use_fused=not args.no_fused,
                    allow_holdout=args.allow_holdout,
                )
                for i in range(len(buckets))
            ]
            for fut in concurrent.futures.as_completed(futs):
                shards.append(fut.result())
    else:
        dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
        shards = [
            _run_shard_local(
                scene_ids=scene_ids,
                ks=ks,
                stage=stage,
                ref_cache_dir=ref_cache,
                device=dev,
                ckpt=args.ckpt,
                name=args.name,
                anchor_ckpt=anchor_ckpt,
                anchor_name=args.anchor_name,
                include_classical=include_classical,
                newton_proto_a_only=args.newton_proto_a_only,
                rollout_frames=args.rollout_frames,
                force_rebuild_ref=args.force_rebuild_ref,
                use_fused=not args.no_fused,
                allow_holdout=args.allow_holdout,
            )
        ]

    wall_s = time.perf_counter() - t0
    baselines_cache = None if args.build_baselines else _read_remote_or_local_json(baselines_cache_path, ssh_host)
    summary = _merge_and_score(
        shards=shards,
        scene_ids=scene_ids,
        ks=ks,
        stage=stage,
        profile=args.profile,
        ckpt=args.ckpt,
        name=args.name if args.ckpt else (args.anchor_name if anchor_ckpt else "classical_baselines"),
        baselines_cache=baselines_cache,
        wall_s=wall_s,
    )

    summary_text = json.dumps(summary, indent=2) + "\n"
    report_md = render_unified_markdown(summary)
    if is_extended or any(
        sid in (*EXTENDED_WAVE1_SCENE_IDS, *TIER2_MANIP_WAVE2_SCENE_IDS, *TIER3_HOLDOUT_SCENE_IDS)
        for sid in scene_ids
    ):
        cand_label = args.name if args.ckpt else (args.anchor_name if anchor_ckpt else "baseline_block_jacobi_pcg")
        for k in ks:
            sc = build_ratchet_scorecard(
                summary,
                candidate_name=cand_label,
                K=k,
                orig_nedo_name=args.anchor_name,
                baselines_summary=baselines_cache,
            )
            sc_md = render_scorecard_markdown(sc)
            _write_remote_or_local_text(out_dir / f"scorecard_K{k}.json", json.dumps(sc.to_dict(), indent=2) + "\n", ssh_host)
            _write_remote_or_local_text(out_dir / f"scorecard_K{k}.md", sc_md, ssh_host)
            report_md = report_md + "\n" + sc_md
    _write_remote_or_local_text(out_dir / "bench_summary.json", summary_text, ssh_host)
    _write_remote_or_local_text(out_dir / "bench_report.md", report_md, ssh_host)
    if args.build_baselines:
        _write_remote_or_local_text(baselines_cache_path, summary_text, ssh_host)
        print(f"[baselines] cached classical baselines to {baselines_cache_path}", flush=True)
    if not args.no_ledger and not args.build_baselines:
        primary_k = str(max(summary["ks"]))
        sname = summary["name"]
        kb = summary["by_k"][primary_k]
        rep = kb["reports"].get(sname) or next(iter(kb["reports"].values()))
        diag = kb["diagnostics"].get(sname) or next(iter(kb["diagnostics"].values()))
        row = {
            "ts": summary["timestamp_utc"],
            "name": sname,
            "git_sha": summary["git_sha"],
            "ckpt": summary["ckpt"],
            "profile": summary["profile"],
            "primary_k": int(primary_k),
            "stage1_pass": rep["stage1_pass"],
            "tier0_pass": rep["tier0_pass"],
            "ipc_zero_pen_pass": rep["ipc_zero_pen_pass"],
            "non_freeze_pass": rep["non_freeze_pass"],
            "n_violations": len(rep["violations"]),
            "group_gm": rep["group_gm_rel_energy_gap"],
            "vs_pcg": rep["ratios_vs_pcg"],
            "vs_newton": rep["ratios_vs_newton"],
            "wall_speedup_vs_pcg": rep.get("wall_speedup_vs_pcg", {}),
            "k_scaling": summary["k_scaling"].get(sname, {}),
            "rot_err_max_deg": diag["rot_err_max_deg"],
            "com_err_max_mm": diag["com_err_max_mm"],
            "dat_mean": diag["dat_mean"],
            "wall_s": summary["wall_s"],
        }
        _append_remote_or_local_line(args.ledger, json.dumps(row, sort_keys=True) + "\n", ssh_host)

    print("\n" + report_md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
