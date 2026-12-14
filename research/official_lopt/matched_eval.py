#!/usr/bin/env python3
"""Frozen Matched-State & Iso-Time Official NeDO Benchmark.

Eliminates trajectory-drift confounding by evaluating every candidate model from
the EXACT SAME frozen physical states collected along Official NeDO's rollout
across all 15 official scenes (including `kick` using its recorded body poses).

Measures:
  1. Matched-K convergence at K in {5, 10, 15, 30} and scene default K
     (gm_rel_grad, energy_drop, monotone_rate, hit_1pct_rate).
  2. Honest trained-weight steady-state GPU ms/iter on the SAME RTX 4090
     inside Official IterationGraph CUDA Graph.
  3. Iso-Time convergence at K_iso = max(1, round(K_default * ms_official / ms_model)).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_ROOT = Path("/data/shared/assets/official_nedo_5f9e94f")
OFFICIAL_CKPT = OFFICIAL_ROOT / "checkpoints" / "2026-12-08.pt"

if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))
if str(OFFICIAL_ROOT) in sys.path:
    sys.path.remove(str(OFFICIAL_ROOT))
sys.path.insert(0, str(OFFICIAL_ROOT))

from research.official_lopt.eval_official import (  # noqa: E402
    ALL_OFFICIAL_SCENES,
    _load_model,
    _probe_frame_convergence,
)


def _geomean(vals: list[float], floor: float = 1e-6) -> float:
    clean = [v for v in vals if math.isfinite(v)]
    if not clean:
        return float("nan")
    return float(math.exp(sum(math.log(max(v, floor)) for v in clean) / len(clean)))


def _build_scene_solver(scene_name: str, network: torch.nn.Module, device: torch.device, *, use_cuda_graph: bool):
    from infer import load_plan_and_scene, reorder_scene, with_scene_constraints

    from nedo.config import TetMaterial
    from nedo.model import ModelBuilder, TetModelBuilder
    from nedo.solver.solver import Solver

    cfg_path = OFFICIAL_ROOT / "examples" / "configs" / f"{scene_name}.yaml"
    plan, config, scene = load_plan_and_scene(cfg_path, device)
    if not use_cuda_graph:
        config = replace(config, solver=replace(config.solver, cuda_graph=False))
    is_tet = scene.tets is not None
    reorder_scene(scene)
    collision_faces = (
        scene.body_faces_without_hands
        if plan.get("exclude_hand_contact")
        else scene.body_faces
    )
    if is_tet:
        tet_material = TetMaterial(**(plan.get("material") or {}))
        model = TetModelBuilder(
            scene.rest,
            scene.tets,
            pinned=scene.pin_mask,
            tet_density=scene.tet_density,
            tet_stiffness_scale=scene.tet_stiffness_scale,
        ).build(tet_material, config.physics, filter_rings=config.solver.filter_rings)
    else:
        model = ModelBuilder(
            scene.rest,
            scene.faces,
            pinned=scene.pin_mask,
            stitches=(scene.stitch_indices, scene.stitch_ratios),
        ).build(config.material, config.physics, filter_rings=config.solver.filter_rings)

    solver = Solver(
        model,
        network,
        collision_faces,
        config=config.solver,
        prescribe_pins=scene.prescribe_before_step,
    )
    solver.energy = with_scene_constraints(solver.energy, scene, plan)
    return plan, config, scene, model, solver, is_tet, collision_faces


@torch.no_grad()
def collect_reference(scene_name: str, out_dir: Path, *, max_probes: int = 8) -> Path:
    """Run Official NeDO on one scene and save frozen reference snapshots + steady timing."""
    from nedo.collision.joint import JointBodyConfig
    from nedo.energy import StitchEnergy
    from nedo.solver.joint_body import JointBody
    from nedo.state import Control, State

    device = torch.device("cuda")
    net, _ = _load_model(OFFICIAL_CKPT, device)
    plan, config, scene, model, solver, is_tet, collision_faces = _build_scene_solver(
        scene_name, net, device, use_cuda_graph=True
    )
    has_attachments = isinstance(solver.energy, StitchEnergy) and solver.energy.attachment_ids.numel() > 0
    previous_body = scene.body_at(0)
    joint_body = None
    if "body_motion" in plan:
        joint_body = JointBody(
            solver,
            previous_body,
            collision_faces,
            JointBodyConfig(**plan["body_motion"]),
            scene.targets if has_attachments else None,
        )

    state = State(scene.positions.clone(), scene.velocity.clone())
    dt = config.physics.dt
    total_steps = int(plan.get("steps", int(np.floor(float(scene.times[-1] - scene.times[0]) / dt + 1e-7))))
    pts = np.linspace(0, max(0, total_steps - 1), min(max_probes, total_steps), dtype=int)
    probe_frames = {int(x) for x in pts}

    snapshots: list[dict[str, Any]] = []
    while state.frame < total_steps:
        if state.frame in probe_frames:
            b_cur = joint_body.positions.detach().cpu() if joint_body is not None else scene.body_at(state.frame * dt).detach().cpu()
            b_nxt = scene.body_at((state.frame + 1) * dt).detach().cpu()
            snapshots.append(
                {
                    "frame": int(state.frame),
                    "positions": state.positions.detach().cpu(),
                    "velocity": state.velocity.detach().cpu(),
                    "previous_velocity": None if state.previous_velocity is None else state.previous_velocity.detach().cpu(),
                    "body_current": b_cur,
                    "body_next": b_nxt,
                }
            )
        t = (state.frame + 1) * dt
        body = scene.body_at(t)
        pins = scene.pins_at(t).to(device) if solver.has_pins else None
        att = scene.targets(body) if has_attachments and joint_body is None else None
        ctrl = Control(previous_body, body, pins, att)
        previous_body = body
        if joint_body is None:
            solver.step_many(state, [ctrl], compute_last_energy=False)
        else:
            joint_body.step(state, ctrl, compute_energy=False)
            previous_body = joint_body.positions
            # Update next body target on snapshot we just recorded if joint_body moved
            if snapshots and snapshots[-1]["frame"] == state.frame - 1:
                snapshots[-1]["body_next"] = joint_body.positions.detach().cpu()

    out_dir.mkdir(parents=True, exist_ok=True)
    ref_path = out_dir / f"{scene_name}.pt"
    torch.save(
        {
            "scene": scene_name,
            "family": "tet" if is_tet else "cloth",
            "iterations": int(config.solver.iterations),
            "total_steps": total_steps,
            "snapshots": snapshots,
        },
        ref_path,
    )
    return ref_path


@torch.no_grad()
def _measure_steady_ms(
    scene_name: str,
    net: torch.nn.Module,
    device: torch.device,
    *,
    warmup_frames: int = 15,
    timed_frames: int = 60,
) -> float:
    """Measure honest trained-weight steady-state ms/frame inside official CUDA Graph."""
    from nedo.collision.joint import JointBodyConfig
    from nedo.energy import StitchEnergy
    from nedo.solver.joint_body import JointBody
    from nedo.state import Control, State

    plan, config, scene, _, solver, _, collision_faces = _build_scene_solver(
        scene_name, net, device, use_cuda_graph=True
    )
    has_attachments = isinstance(solver.energy, StitchEnergy) and solver.energy.attachment_ids.numel() > 0
    dt = config.physics.dt
    total_steps = int(plan.get("steps", int(np.floor(float(scene.times[-1] - scene.times[0]) / dt + 1e-7))))
    n_warm = min(warmup_frames, max(2, total_steps // 4))
    n_time = min(timed_frames, max(5, total_steps - n_warm))

    previous_body = scene.body_at(0)
    joint_body = None
    if "body_motion" in plan:
        joint_body = JointBody(
            solver,
            previous_body,
            collision_faces,
            JointBodyConfig(**plan["body_motion"]),
            scene.targets if has_attachments else None,
        )

    state = State(scene.positions.clone(), scene.velocity.clone())
    ctrls = []
    for f in range(1, n_warm + n_time + 1):
        t = f * dt
        b = scene.body_at(t)
        pins = scene.pins_at(t).to(device) if solver.has_pins else None
        att = scene.targets(b) if has_attachments and joint_body is None else None
        ctrls.append(Control(previous_body, b, pins, att))
        previous_body = b

    if joint_body is None:
        solver.step_many(state, ctrls[:n_warm], compute_last_energy=False)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        solver.step_many(state, ctrls[n_warm : n_warm + n_time], compute_last_energy=False)
        torch.cuda.synchronize(device)
    else:
        for c in ctrls[:n_warm]:
            joint_body.step(state, c, compute_energy=False)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for c in ctrls[n_warm : n_warm + n_time]:
            joint_body.step(state, c, compute_energy=False)
        torch.cuda.synchronize(device)
    return round(1000.0 * (time.perf_counter() - t0) / max(n_time, 1), 3)


@torch.no_grad()
def eval_matched_scene(
    scene_name: str,
    weights_path: Path,
    ref_dir: Path,
    *,
    compile_model: bool = True,
    official_ms: float | None = None,
) -> dict[str, Any]:
    """Evaluate a trained model on frozen reference snapshots + honest steady-state ms/f + Iso-Time."""
    from nedo.energy import StitchEnergy
    from nedo.state import Control, State

    device = torch.device("cuda")
    ref = torch.load(ref_dir / f"{scene_name}.pt", map_location="cpu", weights_only=False)
    net, meta = _load_model(weights_path, device)
    if compile_model and meta["arch"] != "official" and hasattr(net, "compile_for_inference"):
        net.compile_for_inference()

    steady_ms = _measure_steady_ms(scene_name, net, device)
    torch.cuda.empty_cache()

    # Probe solver (no CUDA graph overhead on cloned frozen states; fresh history per snapshot)
    _, config, scene, _, probe_solver, is_tet, _ = _build_scene_solver(
        scene_name, net, device, use_cuda_graph=False
    )
    has_attachments = isinstance(probe_solver.energy, StitchEnergy) and probe_solver.energy.attachment_ids.numel() > 0
    k_def = int(config.solver.iterations)
    k_iso = k_def
    if official_ms is not None and steady_ms > 0:
        k_iso = max(1, min(60, round(k_def * (official_ms / steady_ms))))
    ks = tuple(sorted({5, 10, 15, 30, k_def, k_iso}))

    probes = []
    dt = config.physics.dt
    for snap in ref["snapshots"]:
        f_idx = int(snap["frame"])
        st = State(
            snap["positions"].to(device),
            snap["velocity"].to(device),
            previous_velocity=None if snap["previous_velocity"] is None else snap["previous_velocity"].to(device),
            history=None,
            frame=f_idx,
        )
        b_cur = snap["body_current"].to(device)
        b_nxt = snap["body_next"].to(device)
        pins_nxt = scene.pins_at((f_idx + 1) * dt).to(device) if probe_solver.has_pins else None
        att_nxt = scene.targets(b_nxt) if has_attachments else None
        ctrl = Control(b_cur, b_nxt, pins_nxt, att_nxt)
        probes.append(_probe_frame_convergence(probe_solver, st, ctrl, ks))

    by_k: dict[str, Any] = {}
    for k in ks:
        ks_s = str(k)
        entries = [p["by_k"][ks_s] for p in probes if ks_s in p["by_k"]]
        rels = [float(e["rel_grad"]) for e in entries]
        by_k[ks_s] = {
            "n": len(entries),
            "gm_rel_grad": _geomean(rels),
            "monotone_rate": sum(1 for e in entries if e["monotone"]) / max(len(entries), 1),
            "hit_1pct_rate": sum(1 for e in entries if e["hit_1pct"]) / max(len(entries), 1),
            "hit_5pct_rate": sum(1 for e in entries if e["hit_5pct"]) / max(len(entries), 1),
            "finite_rate": sum(1 for e in entries if e["finite"]) / max(len(entries), 1),
        }

    return {
        "scene": scene_name,
        "family": "tet" if is_tet else "cloth",
        "iterations": k_def,
        "k_iso": k_iso,
        "steady_ms_per_step": steady_ms,
        "official_ms_ref": official_ms,
        "model": meta,
        "by_k": by_k,
        "iso": by_k[str(k_iso)],
        "defK": by_k[str(k_def)],
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("collect")
    pc.add_argument("--scene", type=str, default="all", choices=[*ALL_OFFICIAL_SCENES, "all"])
    pc.add_argument("--out", type=Path, required=True)
    pc.add_argument("--max-probes", type=int, default=8)

    pe = sub.add_parser("eval")
    pe.add_argument("--scene", type=str, default="all", choices=[*ALL_OFFICIAL_SCENES, "all"])
    pe.add_argument("--weights", type=Path, default=OFFICIAL_CKPT)
    pe.add_argument("--ref-dir", type=Path, required=True)
    pe.add_argument("--official-timing-dir", type=Path, default=None)
    pe.add_argument("--out", type=Path, required=True)
    pe.add_argument("--no-compile", action="store_true")

    args = p.parse_args()
    scenes = list(ALL_OFFICIAL_SCENES) if args.scene == "all" else [args.scene]
    args.out.mkdir(parents=True, exist_ok=True)

    if args.cmd == "collect":
        for sc in scenes:
            rp = collect_reference(sc, args.out, max_probes=args.max_probes)
            print(f"[collect] {sc:22s} -> {rp}", flush=True)
        return

    off_ms_map: dict[str, float] = {}
    if args.official_timing_dir is not None:
        for sc in scenes:
            jf = args.official_timing_dir / f"{sc}.json"
            if jf.exists():
                off_ms_map[sc] = float(json.loads(jf.read_text())["steady_ms_per_step"])

    rows = []
    for sc in scenes:
        res = eval_matched_scene(
            sc,
            args.weights,
            args.ref_dir,
            compile_model=not args.no_compile,
            official_ms=off_ms_map.get(sc),
        )
        rows.append(res)
        (args.out / f"{sc}.json").write_text(json.dumps(res, indent=2) + "\n")
        print(
            f"[matched {sc:21s}] K={res['iterations']:2d}->{res['defK']['gm_rel_grad']:.4f} "
            f"isoK={res['k_iso']:2d}->{res['iso']['gm_rel_grad']:.4f} "
            f"steady={res['steady_ms_per_step']:6.2f}ms/f",
            flush=True,
        )
    (args.out / "summary.json").write_text(json.dumps({"weights": str(args.weights), "scenes": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
