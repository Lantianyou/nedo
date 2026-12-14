"""One-scene development screen. Never appends to the benchmark ledger."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import torch

from nedo.bench_v2.gates import HARD_GATE_THRESHOLDS, evaluate_two_stage_gates
from nedo.bench_v2.protocols import eval_protocol_a, eval_protocol_b
from nedo.bench_v2.reference import load_or_build_reference, ref_cache_path
from nedo.bench_v2.runner import _git_sha, _gpu_name, _set_deterministic
from nedo.bench_v2.scenes_batch1 import build_scene
from nedo.bench_v2.unified import DEFAULT_EXTENDED_REF_CACHE, DEFAULT_REF_CACHE, PROFILES
from nedo.benchmark.adapter import NPCOv2BenchSolver


class Overshoot(Exception):
    """The prefix alone exceeds the upper bound for the complete rollout."""


class BoundedRollout:
    """Observe the locked B rollout. Never extrapolate from low motion."""

    def __init__(self, solver, problem, reference: torch.Tensor):
        self.solver = solver
        self.name = solver.name
        self.is_learned = solver.is_learned
        self.free = ~problem.pinned
        ref = reference.to(device=problem.device, dtype=torch.float32)
        if len(ref) != problem.manifest.num_frames + 1:
            raise ValueError("reference does not cover the full rollout")
        self.total = float((ref[1:, self.free] - ref[:-1, self.free]).norm(dim=-1).sum())
        if not math.isfinite(self.total):
            raise ValueError("invalid reference travel")
        self.dynamic = self.total > 1e-6 and problem.manifest.tier in (1, 2)

    def reset_scene(self, problem):
        self.solver.reset_scene(problem)
        self.frame = 0
        self.traveled = 0.0

    def solve_step(self, problem, x_curr, *args, **kwargs):
        result = self.solver.solve_step(problem, x_curr, *args, **kwargs)
        self.frame += 1
        if self.dynamic and not result.exploded:
            delta = result.positions.float()[self.free] - x_curr[self.free]
            self.traveled += float(delta.norm(dim=-1).double().sum())
            ratio = self.traveled / self.total
            # Leave a margin for different reduction orders. Near the boundary
            # only the unmodified gate, with its original float32 sum, decides.
            if math.isfinite(ratio) and ratio > HARD_GATE_THRESHOLDS["disp_ratio_max"] + 1e-3:
                raise Overshoot(self.frame, ratio)
        return result


def trial(ckpt: Path, scene: str, k: int, cache: Path | None, device: str, *, bounded: bool) -> dict:
    start = time.monotonic()
    _set_deterministic(0)
    extended = scene in PROFILES["extended"]["scenes"]
    cache = cache or (DEFAULT_EXTENDED_REF_CACHE if extended else DEFAULT_REF_CACHE)
    dev = torch.device(device)
    solver = NPCOv2BenchSolver.from_checkpoint(
        ckpt,
        device=dev,
        cfg_overrides={"use_fused_kernels": (dev.type == "cuda")},
    )
    problem = build_scene(scene, device=dev)
    path = ref_cache_path(cache, problem)
    if not path.is_file():
        raise FileNotFoundError(f"No cached reference at {path}")
    ref = load_or_build_reference(problem, cache)
    if ref["certificate"]["status"] != "CERTIFIED":
        raise ValueError(f"Uncertified reference at {path}")

    sha_path = Path(__file__).resolve().parents[2] / ".nedo_sha"
    report = {
        "scene": scene,
        "k": k,
        "frames": problem.manifest.num_frames,
        "profile": "extended" if extended else "standard",
        "device": _gpu_name() if device == "cuda" else device,
        "git_sha": sha_path.read_text().strip() if sha_path.exists() else _git_sha(),
        "ckpt": str(ckpt),
        "ckpt_sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest(),
        "ref_sha256": ref["ref_sha256"],
        "spec_sha256": ref["spec_sha256"],
        "setup_s": time.monotonic() - start,
    }
    ra = eval_protocol_a(problem, solver, ref, K=k)
    rollout = BoundedRollout(solver, problem, ref["x_traj_f64"]) if bounded else solver
    try:
        rb = eval_protocol_b(problem, rollout, ref, K=k)
    except Overshoot as exc:
        frame, ratio = exc.args
        report.update(
            passed=False,
            reason="disp_ratio_prefix",
            frame=frame,
            lower_bound=ratio,
            limit=HARD_GATE_THRESHOLDS["disp_ratio_max"],
        )
    else:
        gate = evaluate_two_stage_gates(solver.name, {scene: ra}, {scene: rb})
        report.update(
            passed=gate.stage1_pass,
            reason="pass" if gate.stage1_pass else "gate",
            disp_ratio=rb.disp_ratio if math.isfinite(rb.disp_ratio) else str(rb.disp_ratio),
            violations=gate.to_dict()["violations"],
        )
    return {**report, "wall_s": time.monotonic() - start}


def screen(ckpt: Path, scene: str, k: int, cache: Path | None, device: str, out: Path) -> dict:
    """A failed trajectory is not proof that a fresh GPU rollout will fail."""
    start = time.monotonic()
    first = trial(ckpt, scene, k, cache, device, bounded=True)
    if first["passed"]:
        return {**first, "attempts": 1, "disagreement": False}
    # Surface provisional feedback immediately, but only the final file is actionable.
    provisional = out.with_suffix(".first.json")
    provisional.write_text(json.dumps(first, indent=2) + "\n")
    print(f"[screen] provisional rejection, repeating unmodified A+B: {first}", flush=True)
    repeat = trial(ckpt, scene, k, cache, device, bounded=False)
    for key in ("ckpt_sha256", "ref_sha256", "spec_sha256"):
        if first[key] != repeat[key]:
            raise ValueError(f"{key} changed during confirmation")
    return {**repeat, "attempts": 2, "disagreement": repeat["passed"], "wall_s": time.monotonic() - start}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--scene", default="extreme_stiff_1e8_coupled", choices=PROFILES["all"]["scenes"])
    parser.add_argument("--k", type=int, default=30)
    parser.add_argument("--ref-cache", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.k < 1:
        parser.error("K must be positive")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result = screen(args.ckpt, args.scene, args.k, args.ref_cache, args.device, args.out)
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2) + "\n")
    tmp.replace(args.out)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
