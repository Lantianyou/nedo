#!/usr/bin/env python3
"""Persistent Warm CUDA/Warp Worker for Single-Scene `bench_v2` Evaluation.

Stays resident on a single pinned GPU (`CUDA_VISIBLE_DEVICES=<i>`) for a given
immutable checkout (`PYTHONPATH=<checkout>/src`) and serves newline-delimited
JSON RPC requests over stdin/stdout:
  - Eliminates repeated Python/PyTorch/Warp/CUDA cold import (~10-20s/shard).
  - Keeps Float64 reference tensors hot in RAM (zero repeat NFS loads).
  - Keeps up to 2 `NPCOv2BenchSolver` checkpoints hot in memory (LRU by mtime).
  - Calls the EXACT locked `nedo.bench_v2` evaluators (`eval_protocol_a`,
    `eval_protocol_b`, `build_scene`, `load_or_build_reference`) bit-for-bit.
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from collections import OrderedDict
from pathlib import Path
from typing import Any


def main() -> int:
    # Reserve real fd-1 stdout exclusively for JSON-RPC frames; send all library
    # prints (Warp init, bench progress, warnings) to stderr.
    proto_fd = os.dup(1)
    os.dup2(2, 1)
    proto_out = os.fdopen(proto_fd, "w", encoding="utf-8", buffering=1)

    def _emit(obj: dict[str, Any]) -> None:
        proto_out.write(json.dumps(obj) + "\n")
        proto_out.flush()

    t_boot = time.perf_counter()
    try:
        import torch

        from nedo.bench_v2.protocols import eval_protocol_a, eval_protocol_b
        from nedo.bench_v2.reference import load_or_build_reference
        from nedo.bench_v2.runner import _gpu_name, _set_deterministic
        from nedo.bench_v2.scenes_batch1 import build_scene
        from nedo.bench_v2.solvers import (
            BenchSolver,
            BlockJacobiPCGSolver,
            DampedNewtonCCDSolver,
        )
        from nedo.benchmark.adapter import NPCOv2BenchSolver

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type == "cuda":
            # Warm up CUDA context once at process boot.
            _ = torch.zeros(1, device=device)
            torch.cuda.synchronize()
        gpu_label = _gpu_name()
    except Exception as exc:
        _emit({"ready": False, "error": f"Boot failed: {exc}", "traceback": traceback.format_exc()})
        return 1

    # In-RAM caches: read-only Float64 refs & LRU solver weights
    ref_cache_mem: dict[tuple[str, str, int | None], dict[str, Any]] = {}
    solver_cache: OrderedDict[tuple[str, int, int, bool, str], NPCOv2BenchSolver] = OrderedDict()
    max_cached_solvers = 2

    def _get_learned_solver(ckpt_path: str, name: str, use_fused: bool) -> NPCOv2BenchSolver:
        st = Path(ckpt_path).stat()
        key = (str(Path(ckpt_path).resolve()), st.st_mtime_ns, st.st_size, bool(use_fused), name)
        if key in solver_cache:
            solver_cache.move_to_end(key)
            return solver_cache[key]
        solver = NPCOv2BenchSolver.from_checkpoint(
            ckpt_path,
            device=device,
            name=name,
            cfg_overrides={"use_fused_kernels": bool(use_fused and device.type == "cuda")},
        )
        solver_cache[key] = solver
        while len(solver_cache) > max_cached_solvers:
            _, evicted = solver_cache.popitem(last=False)
            del evicted
            if device.type == "cuda":
                torch.cuda.empty_cache()
        return solver

    _emit(
        {
            "ready": True,
            "pid": os.getpid(),
            "gpu": gpu_label,
            "boot_s": round(time.perf_counter() - t_boot, 2),
        }
    )

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception as exc:
            _emit({"ok": False, "error": f"Invalid JSON: {exc}"})
            continue

        if req.get("cmd") == "shutdown":
            _emit({"ok": True, "shutdown": True})
            break

        task_id = str(req.get("task_id", ""))
        t0 = time.perf_counter()
        try:
            scene_id = str(req["scene_id"])
            ks = [int(k) for k in req["ks"]]
            stage = int(req["stage"])
            ref_cache_dir = Path(req["ref_cache"])
            ckpt = req.get("ckpt")
            name = str(req.get("name", "learned_model"))
            anchor_ckpt = req.get("anchor_ckpt")
            anchor_name = str(req.get("anchor_name", "original_nedo_2026_12_05"))
            include_classical = bool(req.get("include_classical", False))
            newton_proto_a_only = bool(req.get("newton_proto_a_only", False))
            rollout_frames = req.get("rollout_frames")
            use_fused = bool(req.get("use_fused", True))
            allow_holdout = bool(req.get("allow_holdout", False))

            _set_deterministic(0)
            ref_cache_dir.mkdir(parents=True, exist_ok=True)

            solvers: list[BenchSolver] = []
            if include_classical:
                solvers.append(BlockJacobiPCGSolver())
                solvers.append(DampedNewtonCCDSolver())
            if anchor_ckpt is not None:
                solvers.append(_get_learned_solver(anchor_ckpt, anchor_name, use_fused))
            if ckpt is not None:
                solvers.append(_get_learned_solver(ckpt, name, use_fused))

            prob = build_scene(scene_id, device=device, allow_holdout=allow_holdout)
            rkey = (str(ref_cache_dir), scene_id, rollout_frames)
            ref = ref_cache_mem.get(rkey)
            if ref is None:
                ref = load_or_build_reference(
                    prob, ref_cache_dir, num_frames=rollout_frames, force_rebuild=False
                )
                # Keep RAM footprint bounded (each ref is small ~5-25 MB)
                if len(ref_cache_mem) < 32:
                    ref_cache_mem[rkey] = ref

            certificates = {scene_id: ref["certificate"]}
            by_k: dict[str, dict[str, Any]] = {
                str(k): {
                    "protocol_a": {s.name: {} for s in solvers},
                    "protocol_b": {s.name: {} for s in solvers},
                }
                for k in ks
            }

            for k in ks:
                k_key = str(k)
                for solver in solvers:
                    ra = eval_protocol_a(prob, solver, ref, K=k)
                    by_k[k_key]["protocol_a"][solver.name][scene_id] = ra.to_dict()
                    skip_newton_b = newton_proto_a_only and isinstance(solver, DampedNewtonCCDSolver)
                    run_b = ((stage >= 2) or (prob.manifest.tier == 0)) and not skip_newton_b
                    if run_b:
                        rb = eval_protocol_b(prob, solver, ref, num_frames=rollout_frames, K=k)
                        by_k[k_key]["protocol_b"][solver.name][scene_id] = rb.to_dict()

            shard = {
                "gpu": gpu_label,
                "scene_ids": [scene_id],
                "ks": ks,
                "stage": stage,
                "certificates": certificates,
                "by_k": by_k,
            }
            if device.type == "cuda":
                torch.cuda.empty_cache()

            _emit(
                {
                    "ok": True,
                    "task_id": task_id,
                    "wall_s": round(time.perf_counter() - t0, 3),
                    "shard": shard,
                }
            )
        except Exception as exc:
            if device.type == "cuda":
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
            _emit(
                {
                    "ok": False,
                    "task_id": task_id,
                    "wall_s": round(time.perf_counter() - t0, 3),
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc()[-2000:],
                }
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
