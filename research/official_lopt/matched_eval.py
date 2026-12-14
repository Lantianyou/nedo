#!/usr/bin/env python3
"""Independent paired FP32 cold solves on frozen inputs. Use native.py for live dynamics.

The legacy eval subcommand measures transfer from a donor's history and estimates
iso-time K. It is a diagnostic only. Joint kick dynamics require native.py.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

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
    _diagnostic_backend,
    _load_model,
    _probe_frame_convergence,
)
from research.official_lopt.protocol import (  # noqa: E402
    COLD_SCENES,
    PINS,
    REFERENCE,
    SCENES,
    budgets,
    cold_checks,
    diagnostic_json,
    plan_for,
    validate_source,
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
    """Run Official NeDO on one scene and save frozen reference snapshots INCLUDING live History."""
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
            b_cur = (
                joint_body.positions.detach().cpu()
                if joint_body is not None
                else scene.body_at(state.frame * dt).detach().cpu()
            )
            b_nxt = scene.body_at((state.frame + 1) * dt).detach().cpu()
            hist_cpu = None
            if state.history is not None:
                hist_cpu = {
                    "last_gradient": state.history.last_gradient.detach().cpu(),
                    "last_update": state.history.last_update.detach().cpu(),
                    "log_scale": state.history.log_scale.detach().cpu(),
                }
            snapshots.append(
                {
                    "frame": int(state.frame),
                    "positions": state.positions.detach().cpu(),
                    "velocity": state.velocity.detach().cpu(),
                    "previous_velocity": None if state.previous_velocity is None else state.previous_velocity.detach().cpu(),
                    "history": hist_cpu,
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
    warmup_frames: int = 20,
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
    elapsed = 1000.0 * (time.perf_counter() - t0) / max(n_time, 1)
    solver.iteration_graph = None
    return round(elapsed, 3)


def _paired_measure_ms(
    scene_name: str,
    off_net: torch.nn.Module,
    cand_net: torch.nn.Module,
    device: torch.device,
    *,
    repeats: int = 2,
    warmup_frames: int = 20,
    timed_frames: int = 60,
) -> tuple[float, float]:
    """Interleaved back-to-back paired same-GPU timing: (Official, Candidate) x repeats."""
    off_samples: list[float] = []
    cand_samples: list[float] = []
    for r in range(repeats):
        if r % 2 == 0:
            off_samples.append(_measure_steady_ms(scene_name, off_net, device, warmup_frames=warmup_frames, timed_frames=timed_frames))
            torch.cuda.empty_cache()
            cand_samples.append(_measure_steady_ms(scene_name, cand_net, device, warmup_frames=warmup_frames, timed_frames=timed_frames))
            torch.cuda.empty_cache()
        else:
            cand_samples.append(_measure_steady_ms(scene_name, cand_net, device, warmup_frames=warmup_frames, timed_frames=timed_frames))
            torch.cuda.empty_cache()
            off_samples.append(_measure_steady_ms(scene_name, off_net, device, warmup_frames=warmup_frames, timed_frames=timed_frames))
            torch.cuda.empty_cache()
    return round(float(np.median(off_samples)), 3), round(float(np.median(cand_samples)), 3)


def _probe_snapshots(
    probe_solver: Any,
    scene: Any,
    config: Any,
    snapshots: list[dict[str, Any]],
    ks: tuple[int, ...],
    device: torch.device,
    *,
    use_warm_history: bool,
) -> list[dict[str, Any]]:
    from nedo.energy import StitchEnergy
    from nedo.state import Control, History, State

    has_attachments = isinstance(probe_solver.energy, StitchEnergy) and probe_solver.energy.attachment_ids.numel() > 0
    dt = config.physics.dt
    probes = []
    for snap in snapshots:
        f_idx = int(snap["frame"])
        hist = None
        if use_warm_history and snap.get("history") is not None:
            hd = snap["history"]
            hist = History(
                hd["last_gradient"].to(device),
                hd["last_update"].to(device),
                hd["log_scale"].to(device),
            )
        st = State(
            snap["positions"].to(device),
            snap["velocity"].to(device),
            previous_velocity=None if snap["previous_velocity"] is None else snap["previous_velocity"].to(device),
            history=hist,
            frame=f_idx,
        )
        b_cur = snap["body_current"].to(device)
        b_nxt = snap["body_next"].to(device)
        pins_nxt = scene.pins_at((f_idx + 1) * dt).to(device) if probe_solver.has_pins else None
        att_nxt = scene.targets(b_nxt) if has_attachments else None
        ctrl = Control(b_cur, b_nxt, pins_nxt, att_nxt)
        probes.append(_probe_frame_convergence(probe_solver, st, ctrl, ks))

    return probes


def _donor_summary(probes, ks):
    by_k: dict[str, Any] = {}
    for k in ks:
        ks_s = str(k)
        entries = [p["by_k"][ks_s] for p in probes if ks_s in p["by_k"]]
        rels = [float(e["rel_grad"]) for e in entries]
        by_k[ks_s] = {
            "n": len(entries),
            "gm_rel_grad": _geomean(rels),
            "endpoint_nonincrease_rate": sum(1 for e in entries if e["endpoint_nonincrease"]) / max(len(entries), 1),
            "hit_1pct_rate": sum(1 for e in entries if e["hit_1pct"]) / max(len(entries), 1),
            "hit_5pct_rate": sum(1 for e in entries if e["hit_5pct"]) / max(len(entries), 1),
            "finite_rate": sum(1 for e in entries if e["finite"]) / max(len(entries), 1),
        }
    return by_k


@torch.no_grad()
def eval_matched_scene(
    scene_name: str,
    weights_path: Path,
    ref_dir: Path,
    *,
    weights_kind: str = "online",
    compile_model: bool = True,
    use_fused: bool = False,
    repeats: int = 2,
) -> dict[str, Any]:
    """Evaluate Official vs Candidate on the SAME frozen snapshots + paired same-GPU Iso-Time."""
    if scene_name not in COLD_SCENES:
        raise ValueError("joint kick requires native.py")
    device = torch.device("cuda")
    ref = torch.load(ref_dir / f"{scene_name}.pt", map_location="cpu", weights_only=True)
    is_official_self = Path(weights_path).resolve() == OFFICIAL_CKPT.resolve() and weights_kind == "online"

    off_net, off_meta = _load_model(OFFICIAL_CKPT, device)
    if is_official_self:
        cand_net, cand_meta = off_net, off_meta
    else:
        cand_net, cand_meta = _load_model(weights_path, device, weights_kind)
    backend = _diagnostic_backend(cand_net, cand_meta, use_fused=use_fused, compile_model=compile_model)

    # Paired back-to-back timing on the EXACT SAME GPU!
    if is_official_self:
        off_ms = _measure_steady_ms(scene_name, off_net, device)
        cand_ms = off_ms
    else:
        off_ms, cand_ms = _paired_measure_ms(scene_name, off_net, cand_net, device, repeats=repeats)
    torch.cuda.empty_cache()

    _, config, scene, _, cand_solver, is_tet, _ = _build_scene_solver(
        scene_name, cand_net, device, use_cuda_graph=False
    )
    k_def = int(config.solver.iterations)
    k_iso = max(1, min(60, round(k_def * (off_ms / max(cand_ms, 1e-6)))))
    ks = tuple(sorted({5, 10, 15, 30, k_def, k_iso}))

    # Diagnostic only. The saved History belongs to the donor model.
    cand_warm = _probe_snapshots(cand_solver, scene, config, ref["snapshots"], ks, device, use_warm_history=True)
    # Also evaluate Official on the exact same snapshots & K_def for 100% self-contained paired comparison
    if is_official_self:
        off_warm = cand_warm
    else:
        _, _, _, _, off_solver, _, _ = _build_scene_solver(scene_name, off_net, device, use_cuda_graph=False)
        off_warm = _probe_snapshots(off_solver, scene, config, ref["snapshots"], (5, 10, 15, 30, k_def), device, use_warm_history=True)

    cand_warm = _donor_summary(cand_warm, ks)
    off_warm = _donor_summary(off_warm, sorted({5, 10, 15, 30, k_def}))
    return {
        "protocol": "diagnostic-donor-history",
        "diagnostic_backend": backend,
        "scene": scene_name,
        "family": "tet" if is_tet else "cloth",
        "iterations": k_def,
        "k_iso": k_iso,
        "official_ms_paired": off_ms,
        "steady_ms_per_step": cand_ms,
        "speedup_vs_official": round(off_ms / max(cand_ms, 1e-6), 4),
        "model": cand_meta,
        "by_k": cand_warm,
        "official_by_k": off_warm,
        "defK": cand_warm[str(k_def)],
        "official_defK": off_warm[str(k_def)],
        "iso": cand_warm[str(k_iso)],
    }


@torch.no_grad()
def cold_scene(name: str, weights: Path, kind: str, step: int, out: Path, ref_dir: Path):
    from nedo.nn.fused import FusedOptimizer

    if name not in COLD_SCENES:
        raise ValueError("joint kick requires native.py")
    if any((out / f"{name}.{suffix}.json").exists() for suffix in ("cold", "invalid")):
        raise FileExistsError(f"existing cold evidence for {name} in {out}")
    plan_for(name)
    spec = SCENES[name]
    raw = (ref_dir / f"{name}.pt").read_bytes()
    if hashlib.sha256(raw).hexdigest() != spec["ref_sha256"]:
        raise ValueError("wrong reference bytes")
    ref = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if ref["scene"] != name or any(ref[k] != spec[k] for k in ("family", "iterations", "total_steps")):
        raise ValueError("wrong reference metadata")
    device = torch.device("cuda")
    ks = tuple(budgets(name))

    def solve(path, selected, expected):
        net, meta = _load_model(path, device, selected, expected)
        plan, cfg, scene, model, solver, tet, _ = _build_scene_solver(name, net, device, use_cuda_graph=False)
        if ("body_motion" in plan or ("tet" if tet else "cloth") != spec["family"]
                or len(model.rest) != spec["verts"] or cfg.solver.iterations != spec["iterations"]
                or cfg.solver.dat != spec["dat"] or solver.inference_network() is not net
                or any(p.dtype != torch.float32 for p in net.parameters())):
            raise ValueError("solver or FP32 backend mismatch")
        probes = _probe_snapshots(solver, scene, cfg, ref["snapshots"], ks, device, use_warm_history=False)
        return probes, meta

    # Rebuild both solvers, even for A/A. No donor state, timing loop, or timing-derived K.
    with patch.object(FusedOptimizer, "supports", return_value=False):
        release, base = solve(OFFICIAL_CKPT, "online", -1)
        candidate, model = solve(weights, kind, step)
    data = {
        "protocol": "cold-rebuilt-fp32-v1", "scene": name, "source_sha256": PINS["source_sha256"],
        **{k: spec[k] for k in ("plan_sha256", "ref_sha256", "iterations", "total_steps", "family")},
        "baseline": base, "model": model, "release": release, "candidate": candidate,
    }
    try:
        cold_checks(name, data)
    except Exception:
        with (out / f"{name}.invalid.json").open("x") as f:
            f.write(diagnostic_json(data))
        raise
    with (out / f"{name}.cold.json").open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
    print(name, len(candidate), "paired probes", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("collect")
    pc.add_argument("--scene", type=str, default="all", choices=[*ALL_OFFICIAL_SCENES, "all"])
    pc.add_argument("--out", type=Path, required=True)
    pc.add_argument("--max-probes", type=int, default=8)

    cold = sub.add_parser("cold")
    cold.add_argument("--scene", default="all", choices=[*COLD_SCENES, "all"])
    cold.add_argument("--weights", type=Path, default=OFFICIAL_CKPT)
    cold.add_argument("--weights-kind", choices=["online", "ema"], required=True)
    cold.add_argument("--step", type=int, required=True)
    cold.add_argument("--ref-dir", type=Path, default=REFERENCE)
    cold.add_argument("--out", type=Path, required=True)

    pe = sub.add_parser("eval", help="diagnostic only, uses donor History")
    pe.add_argument("--weights-kind", choices=["online", "ema"], default="online")
    pe.add_argument("--scene", type=str, default="all", choices=[*COLD_SCENES, "all"])
    pe.add_argument("--weights", type=Path, default=OFFICIAL_CKPT)
    pe.add_argument("--ref-dir", type=Path, required=True)
    pe.add_argument("--out", type=Path, required=True)
    pe.add_argument("--repeats", type=int, default=2)
    pe.add_argument("--no-compile", action="store_true")
    pe.add_argument("--fused", action="store_true", help="Opt-in FP16 FusedEquivV4 Triton kernel.")

    args = p.parse_args()
    scenes = list(ALL_OFFICIAL_SCENES) if args.scene == "all" else [args.scene]
    args.out.mkdir(parents=True, exist_ok=True)

    if args.cmd == "collect":
        for sc in scenes:
            rp = collect_reference(sc, args.out, max_probes=args.max_probes)
            print(f"[collect] {sc:22s} -> {rp}", flush=True)
        return

    if args.scene == "all":
        scenes = list(COLD_SCENES)
    if args.cmd == "cold":
        validate_source()
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        for sc in scenes:
            cold_scene(sc, args.weights, args.weights_kind, args.step, args.out, args.ref_dir)
        return

    rows = []
    for sc in scenes:
        res = eval_matched_scene(
            sc,
            args.weights,
            args.ref_dir,
            weights_kind=args.weights_kind,
            compile_model=not args.no_compile,
            use_fused=args.fused,
            repeats=args.repeats,
        )
        rows.append(res)
        (args.out / f"{sc}.json").write_text(diagnostic_json(res))
        print(
            f"[matched {sc:21s}] off={res['official_defK']['gm_rel_grad']:.4f} "
            f"defK({res['iterations']:2d})={res['defK']['gm_rel_grad']:.4f} "
            f"isoK({res['k_iso']:2d})={res['iso']['gm_rel_grad']:.4f} "
            f"ms={res['steady_ms_per_step']:5.2f} vs {res['official_ms_paired']:5.2f} ({res['speedup_vs_official']:.2f}x)",
            flush=True,
        )
    (args.out / "summary.json").write_text(diagnostic_json({"weights": str(args.weights), "scenes": rows}))
    if any(p["finite_rate"] != 1 for row in rows for key in ("by_k", "official_by_k") for p in row[key].values()):
        raise SystemExit("nonfinite donor-history diagnostic")


if __name__ == "__main__":
    main()
