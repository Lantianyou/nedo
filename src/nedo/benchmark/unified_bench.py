"""Canonical NPCO v2 unified benchmark runner reusing locked ``nedo.bench_v2`` scoring & gates.

Drop-in replacement for legacy ``python -m nedo.bench_v2.unified`` (which remains SHA256-locked):
  - Evaluates ``--ckpt`` via ``NPCOv2BenchSolver.from_checkpoint`` (preserving the checkpoint's
    trained ``NPCOv2Config`` verbatim unless explicit overrides are requested).
  - Reuses 100% of locked ``nedo.bench_v2.unified`` profiles, certified references, Protocol A/B
    evaluators, two-stage gates, ``bench_summary.json`` schema, and Markdown/ledger rendering.
  - Invoked by ``scripts/cluster/autobench.py``, ``scripts/bench.py``, and ``nedo eval bench``.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import torch

from ..bench_v2.protocols import eval_protocol_a, eval_protocol_b
from ..bench_v2.reference import load_or_build_reference
from ..bench_v2.runner import _gpu_name, _set_deterministic
from ..bench_v2.scenes_batch1 import build_scene
from ..bench_v2.solvers import BenchSolver, BlockJacobiPCGSolver, DampedNewtonCCDSolver
from ..bench_v2.unified import (
    DEFAULT_BASELINES_CACHE,
    DEFAULT_EXTENDED_BASELINES_CACHE,
    DEFAULT_EXTENDED_REF_CACHE,
    DEFAULT_LEDGER,
    DEFAULT_REF_CACHE,
    PROFILES,
    REMOTE_PYTHON,
    _append_ledger,
    _merge_and_score,
    _partition_scenes,
    _read_remote_or_local_json,
    _write_remote_or_local_text,
    render_unified_markdown,
)
from .adapter import NPCOv2BenchSolver


def run_shard_local(
    *,
    scene_ids: list[str],
    ks: list[int],
    stage: int,
    ref_cache_dir: Path,
    device: torch.device,
    ckpt: str | None,
    name: str,
    include_classical: bool,
    newton_proto_a_only: bool = False,
    rollout_frames: int | None,
    force_rebuild_ref: bool,
    use_fused: bool,
    allow_holdout: bool = False,
    cfg_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute one local GPU/CPU shard of ``bench_v2`` using ``NPCOv2BenchSolver``."""
    _set_deterministic(0)
    ref_cache_dir.mkdir(parents=True, exist_ok=True)

    solvers: list[BenchSolver] = []
    if include_classical:
        solvers.append(BlockJacobiPCGSolver())
        solvers.append(DampedNewtonCCDSolver())
    if ckpt is not None:
        overrides = dict(cfg_overrides or {})
        overrides["use_fused_kernels"] = bool(use_fused and device.type == "cuda")
        solvers.append(
            NPCOv2BenchSolver.from_checkpoint(
                ckpt,
                device=device,
                name=name,
                use_ema="auto",
                cfg_overrides=overrides,
            )
        )

    certificates: dict[str, dict[str, Any]] = {}
    by_k: dict[str, dict[str, Any]] = {
        str(k): {"protocol_a": {s.name: {} for s in solvers}, "protocol_b": {s.name: {} for s in solvers}}
        for k in ks
    }

    for sid in scene_ids:
        prob = build_scene(sid, device=device, allow_holdout=allow_holdout)
        ref = load_or_build_reference(
            prob,
            ref_cache_dir,
            num_frames=rollout_frames,
            force_rebuild=force_rebuild_ref,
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
                    b_msg = (
                        f" | B: pen={rb.total_penetrations} disp={rb.disp_ratio:.2f} "
                        f"rot={rb.body_rot_err_max_deg:.1f}deg"
                    )
                else:
                    b_msg = ""
                print(
                    f"[K={k:2d}][{solver.name:24s}] {sid:22s} | A: gap={ra.rel_energy_gap_median:.3e} "
                    f"pg={ra.precond_grad_res_mean:.3e} {ra.step_wall_ms_mean:.1f}ms{b_msg}",
                    flush=True,
                )

    return {
        "gpu": _gpu_name() if device.type == "cuda" else str(device),
        "scene_ids": scene_ids,
        "ks": ks,
        "stage": stage,
        "certificates": certificates,
        "by_k": by_k,
    }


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
    include_classical: bool,
    newton_proto_a_only: bool = False,
    rollout_frames: int | None,
    force_rebuild_ref: bool,
    use_fused: bool,
    allow_holdout: bool = False,
    amg_refresh_interval: int | None = None,
    w_d: float | None = None,
    w_c: float | None = None,
) -> dict[str, Any]:
    host, gpu_idx = slot.split(":", 1)
    cmd_parts = [
        f"cd '{checkout_dir}'",
        f"PYTHONPATH='{checkout_dir}/src'",
        f"CUDA_VISIBLE_DEVICES={gpu_idx}",
        f"'{REMOTE_PYTHON}' -u -m nedo.benchmark.unified_bench --worker",
        f"--scenes '{','.join(scene_ids)}'",
        f"--K '{','.join(str(k) for k in ks)}'",
        f"--stage {stage}",
        f"--ref-cache '{ref_cache_dir}'",
        f"--out-json '{shard_out}'",
        f"--name '{name}'",
    ]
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
    if amg_refresh_interval is not None:
        cmd_parts.append(f"--amg-refresh-interval {int(amg_refresh_interval)}")
    if w_d is not None:
        cmd_parts.append(f"--w-d {float(w_d)}")
    if w_c is not None:
        cmd_parts.append(f"--w-c {float(w_c)}")

    remote_cmd = f"mkdir -p '{shard_out.parent}' && " + cmd_parts[0] + " && " + " ".join(cmd_parts[1:])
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
    assert cat_proc is not None and cat_proc.returncode == 0
    return json.loads(cat_proc.stdout)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="NeDO Unified Benchmark (NPCO v2 on locked bench_v2)")
    ap.add_argument("--worker", action="store_true", help="Internal worker mode for a single shard")
    ap.add_argument("--profile", "--suite", dest="profile", choices=tuple(PROFILES.keys()), default="standard")
    ap.add_argument("--stage", type=int, choices=(1, 2), default=None)
    ap.add_argument("--K", type=str, default=None, help="Comma-separated K budgets (e.g. 15,30)")
    ap.add_argument("--scenes", type=str, default=None, help="Comma-separated scene IDs")
    ap.add_argument("--ckpt", type=str, default=None, help="NPCO v2 checkpoint path")
    ap.add_argument("--name", type=str, default="npco_v2")
    ap.add_argument("--include-classical", action="store_true", help="Run PCG & Damped Newton-CCD baselines")
    ap.add_argument("--newton-proto-a-only", action="store_true")
    ap.add_argument("--build-baselines", action="store_true")
    ap.add_argument("--ref-cache", type=Path, default=None)
    ap.add_argument("--baselines-cache", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    ap.add_argument("--no-ledger", action="store_true")
    ap.add_argument("--rollout-frames", type=int, default=None)
    ap.add_argument("--force-rebuild-ref", action="store_true")
    ap.add_argument("--no-fused", action="store_true")
    ap.add_argument("--allow-holdout", action="store_true")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--slots", type=str, default=None, help="Comma-separated remote GPU slots (host:gpu)")
    ap.add_argument("--checkout-dir", type=str, default=str(Path(__file__).resolve().parents[3]))
    ap.add_argument("--ssh-host", type=str, default=None)
    ap.add_argument("--amg-refresh-interval", type=int, default=None)
    ap.add_argument("--w-d", type=float, default=None)
    ap.add_argument("--w-c", type=float, default=None)
    args = ap.parse_args(argv)

    prof = PROFILES[args.profile]
    is_extended = bool(prof.get("extended", False))
    scene_ids = (
        [s.strip() for s in args.scenes.split(",") if s.strip()]
        if args.scenes
        else list(prof["scenes"])
    )
    ks = [int(k.strip()) for k in args.K.split(",") if k.strip()] if args.K else list(prof["ks"])
    stage = int(args.stage if args.stage is not None else prof["stage"])
    ref_cache = args.ref_cache or Path(
        prof.get("ref_cache", DEFAULT_EXTENDED_REF_CACHE if is_extended else DEFAULT_REF_CACHE)
    )
    baselines_path = args.baselines_cache or Path(
        prof.get("baselines_cache", DEFAULT_EXTENDED_BASELINES_CACHE if is_extended else DEFAULT_BASELINES_CACHE)
    )
    allow_holdout = bool(args.allow_holdout or prof.get("allow_holdout", False))
    include_classical = bool(args.include_classical or args.build_baselines)
    use_fused = not bool(args.no_fused)

    cfg_overrides: dict[str, Any] = {}
    if args.amg_refresh_interval is not None:
        if args.amg_refresh_interval < 1:
            raise ValueError(f"--amg-refresh-interval must be >= 1, got {args.amg_refresh_interval}")
        cfg_overrides["amg_refresh_interval"] = int(args.amg_refresh_interval)
    if args.w_d is not None:
        cfg_overrides["w_d"] = float(args.w_d)
    if args.w_c is not None:
        cfg_overrides["w_c"] = float(args.w_c)

    if args.worker:
        dev = torch.device(args.device)
        shard = run_shard_local(
            scene_ids=scene_ids,
            ks=ks,
            stage=stage,
            ref_cache_dir=ref_cache,
            device=dev,
            ckpt=args.ckpt,
            name=args.name,
            include_classical=include_classical,
            newton_proto_a_only=args.newton_proto_a_only,
            rollout_frames=args.rollout_frames,
            force_rebuild_ref=args.force_rebuild_ref,
            use_fused=use_fused,
            allow_holdout=allow_holdout,
            cfg_overrides=cfg_overrides,
        )
        assert args.out_json is not None
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(shard, indent=2) + "\n", encoding="utf-8")
        return 0

    t0 = time.monotonic()
    out_dir = args.out or Path(f"outputs/bench_{args.name}")
    shards: list[dict[str, Any]]
    if args.slots:
        slot_list = [s.strip() for s in args.slots.split(",") if s.strip()]
        buckets = _partition_scenes(scene_ids, len(slot_list))
        shards = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(buckets)) as pool:
            futs = [
                pool.submit(
                    _run_remote_shard,
                    slot=slot_list[idx],
                    checkout_dir=args.checkout_dir,
                    scene_ids=bucket,
                    ks=ks,
                    stage=stage,
                    ref_cache_dir=ref_cache,
                    shard_out=out_dir / "shards" / f"shard_{idx}.json",
                    ckpt=args.ckpt,
                    name=args.name,
                    include_classical=include_classical,
                    newton_proto_a_only=args.newton_proto_a_only,
                    rollout_frames=args.rollout_frames,
                    force_rebuild_ref=args.force_rebuild_ref,
                    use_fused=use_fused,
                    allow_holdout=allow_holdout,
                    amg_refresh_interval=args.amg_refresh_interval,
                    w_d=args.w_d,
                    w_c=args.w_c,
                )
                for idx, bucket in enumerate(buckets)
            ]
            for fut in futs:
                shards.append(fut.result())
    else:
        dev = torch.device(args.device)
        shards = [
            run_shard_local(
                scene_ids=scene_ids,
                ks=ks,
                stage=stage,
                ref_cache_dir=ref_cache,
                device=dev,
                ckpt=args.ckpt,
                name=args.name,
                include_classical=include_classical,
                newton_proto_a_only=args.newton_proto_a_only,
                rollout_frames=args.rollout_frames,
                force_rebuild_ref=args.force_rebuild_ref,
                use_fused=use_fused,
                allow_holdout=allow_holdout,
                cfg_overrides=cfg_overrides,
            )
        ]

    wall_s = time.monotonic() - t0
    baselines_cache = _read_remote_or_local_json(baselines_path, args.ssh_host)
    summary = _merge_and_score(
        shards=shards,
        scene_ids=scene_ids,
        ks=ks,
        stage=stage,
        profile=args.profile,
        ckpt=args.ckpt,
        name=args.name,
        baselines_cache=baselines_cache,
        wall_s=wall_s,
    )
    summary_text = json.dumps(summary, indent=2) + "\n"
    report_md = render_unified_markdown(summary)
    _write_remote_or_local_text(out_dir / "bench_summary.json", summary_text, args.ssh_host)
    _write_remote_or_local_text(out_dir / "bench_report.md", report_md, args.ssh_host)

    if args.build_baselines:
        _write_remote_or_local_text(baselines_path, summary_text, args.ssh_host)
    if not args.no_ledger and args.ssh_host is None:
        _append_ledger(summary, args.ledger)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
