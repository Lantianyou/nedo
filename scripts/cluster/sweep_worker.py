"""One isolated diagnostic per process. This never writes official benchmark results."""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from preflight import digest

STORE = Path("/data/shared/runs/unified/sweeps")
ROOT = Path(__file__).resolve().parents[2]
ALLOWED_CFG_PARAMS = frozenset(
    {
        "w_d",
        "w_c",
        "amg_contact_mult",
        "proposal_vcycle_clip",
        "tier1_n_cg",
        "max_escalations",
        "tier1_init_step",
        "amg_refresh_interval",
        "subspace_mode",
    }
)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare(ckpt, scenes, backend):
    from nedo.bench_v2.manifest import get_manifest
    from nedo.bench_v2.reference import load_or_build_reference, ref_cache_path
    from nedo.bench_v2.unified import DEFAULT_EXTENDED_REF_CACHE, DEFAULT_REF_CACHE, PROFILES
    from nedo.benchmark.adapter import NPCOv2BenchSolver

    if backend not in ("fused", "eager"):
        raise ValueError(f"Invalid backend {backend!r}; expected 'fused' or 'eager'")
    if not Path(ckpt).resolve().is_relative_to("/data/shared") or "latest" in Path(ckpt).name:
        raise ValueError("Provide an immutable numbered checkpoint on /data/shared")
    weight = sha(ckpt)
    # Validate checkpoint schema & NPCO v2 solver adapter construction on CPU.
    NPCOv2BenchSolver.from_checkpoint(ckpt, device="cpu", cfg_overrides={"use_fused_kernels": False})
    refs = {}
    for scene in scenes:
        m = get_manifest(scene)
        problem = SimpleNamespace(manifest=m, energy_contract=m.energy_contract)
        cache = DEFAULT_REF_CACHE if scene in PROFILES["standard"]["scenes"] else DEFAULT_EXTENDED_REF_CACHE
        if not ref_cache_path(cache, problem).is_file():
            raise FileNotFoundError(ref_cache_path(cache, problem))
        ref = load_or_build_reference(problem, cache)
        if ref["certificate"]["status"] != "CERTIFIED":
            raise ValueError(f"Uncertified reference {scene}")
        refs[scene] = dict(cache=str(cache), ref=ref["ref_sha256"], spec=m.spec_sha256())
    return dict(weights=weight, refs=refs, git_sha=(ROOT / ".nedo_sha").read_text().strip())


def measure(task, ckpt):
    from nedo.bench_v2.gates import evaluate_two_stage_gates
    from nedo.bench_v2.protocols import eval_protocol_a, eval_protocol_b
    from nedo.bench_v2.reference import load_or_build_reference, ref_cache_path
    from nedo.bench_v2.runner import _gpu_name, _set_deterministic
    from nedo.bench_v2.scenes_batch1 import build_scene
    from nedo.benchmark.adapter import NPCOv2BenchSolver

    if task["weights"] != sha(ckpt) or task["git_sha"] != (ROOT / ".nedo_sha").read_text().strip():
        raise ValueError("Checkpoint or engine changed after preflight")
    fused = task["backend"] == "fused"
    _set_deterministic(task["seed"])
    param, value = task["param"], task["value"]
    cfg_overrides: dict[str, Any] = {"use_fused_kernels": fused}
    if param != "baseline":
        if param not in ALLOWED_CFG_PARAMS:
            raise ValueError(f"Unsupported sweep parameter {param!r}")
        cfg_overrides[param] = value

    solver = NPCOv2BenchSolver.from_checkpoint(ckpt, device="cuda", cfg_overrides=cfg_overrides)
    if param != "baseline" and getattr(solver.cfg, param) != value:
        raise RuntimeError(f"Config override failed: {param}={getattr(solver.cfg, param)!r} != {value!r}")

    rows = []
    for scene, ref_key in task["refs"].items():
        cache = Path(ref_key["cache"])
        problem = build_scene(scene, device="cuda")
        if not ref_cache_path(cache, problem).is_file() or ref_key["spec"] != problem.manifest.spec_sha256():
            raise ValueError(f"Missing or changed reference for {scene}")
        ref = load_or_build_reference(problem, cache, expected_ref_sha256=ref_key["ref"])
        for k in task["ks"]:
            _set_deterministic(task["seed"])
            start = time.monotonic()
            a = eval_protocol_a(problem, solver, ref, K=k)
            b = eval_protocol_b(problem, solver, ref, K=k)
            actual = "fused" if solver.cfg.use_fused_kernels else "eager"
            calls = (int(a.n_snapshots) + int(b.num_frames)) if param != "baseline" else 0
            if actual != task["backend"] or (param != "baseline" and calls <= 0):
                raise RuntimeError(f"{scene} K={k}: backend={actual}, intervention calls={calls}")
            gate = evaluate_two_stage_gates(solver.name, {scene: a}, {scene: b})
            metrics = dict(gap=a.rel_energy_gap_median, disp=b.disp_ratio, rotation_deg=b.body_rot_err_max_deg)
            finite = all(math.isfinite(v) for v in metrics.values())
            rows.append(
                dict(
                    scene=scene,
                    k=k,
                    backend=actual,
                    calls=calls,
                    passed=bool(finite and gate.stage1_pass and not (a.exploded or b.exploded)),
                    exploded=bool(a.exploded or b.exploded),
                    penetrations=b.total_penetrations,
                    violations=gate.to_dict()["violations"],
                    wall_s=time.monotonic() - start,
                    **{m_key: v if math.isfinite(v) else None for m_key, v in metrics.items()},
                )
            )
    return {"rows": rows, "gpu": _gpu_name()}


def execute(req):
    from autobench import available, publish
    from submit import ALL_LANES, QUEUE_BASE, _lane_lock_dir, _queue_search_buckets_for_lane

    lane, dev, task = req["lane"], req["dev"], req["task"]
    if lane == "solo0" or dev not in ALL_LANES[lane][1].split(","):
        raise ValueError("Invalid sweep slot")
    key = digest(task)
    out = STORE / key
    out.mkdir(parents=True, exist_ok=True)
    done = out / "result.json"
    with (out / "lease").open("a+") as job, Path(f"/tmp/nedo-autobench-{dev}.lock").open("a+") as gpu:
        # NFS locks live as long as the job, even across a dropped SSH connection.
        try:
            fcntl.flock(job, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if done.exists():
                result = json.loads(done.read_text())
                if result["key"] != key or result["task"] != task:
                    raise ValueError("Cache identity mismatch")
                return {**result, "cached": True}
            fcntl.flock(gpu, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {"busy": True}
        if any(any((Path(QUEUE_BASE) / b).glob("*.json")) for b in _queue_search_buckets_for_lane(lane)):
            return {"busy": True}
        if not available(dev, Path(_lane_lock_dir(lane))):
            return {"busy": True}
        os.environ["CUDA_VISIBLE_DEVICES"] = dev
        start = time.monotonic()
        metrics = measure(task, req["ckpt"])
        result = dict(
            task=task,
            key=key,
            slot=f"{ALL_LANES[lane][0]}:{dev}",
            wall_s=time.monotonic() - start,
            artifact=str(done),
            cached=False,
            **metrics,
        )
        json.dumps(result, allow_nan=False)
        publish(done, result)
        return result


if __name__ == "__main__":
    request = json.loads(sys.argv[2])
    if sys.argv[1] == "prepare":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        response = prepare(**request)
    else:
        response = execute(request)
    print("NEDO_RESULT " + json.dumps(response, allow_nan=False))
