#!/usr/bin/env python3
"""Development probes on native histories. Use native.py for official full rollouts.

Probing changes batch boundaries and reconstructs contacts. These diagnostics
must not be mixed with unmodified official rollout or frozen-state scores.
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

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_ROOT = Path("/data/shared/assets/official_nedo_5f9e94f")
OFFICIAL_CKPT = OFFICIAL_ROOT / "checkpoints" / "2026-12-08.pt"

if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))
from research.official_lopt.metrics import diagnostic_mean as _geomean
from research.official_lopt.protocol import SCENES, diagnostic_json, finite_tree, sha

ALL_OFFICIAL_SCENES = tuple(SCENES)


def _ensure_official_import() -> None:
    # OFFICIAL_ROOT must precede REPO_ROOT so `import examples.scenes` resolves to 5f9e94f
    repo_s = str(REPO_ROOT)
    off_s = str(OFFICIAL_ROOT)
    if repo_s not in sys.path:
        sys.path.append(repo_s)
    if off_s in sys.path:
        sys.path.remove(off_s)
    sys.path.insert(0, off_s)


def checkpoint(weights_path: Path, weights_kind: str, expected_step: int | None = None):
    """Bind the selected tensors and the reported digest to the very same bytes."""
    data = weights_path.read_bytes()
    raw = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    key = {"online": "network", "ema": "ema_state_dict"}[weights_kind]
    if not raw.get(key):
        raise ValueError(f"{weights_path}: missing {key}")
    step = raw.get("step", -1)
    if type(step) is not int:
        raise ValueError("checkpoint step must be an integer")
    if expected_step is not None and step != expected_step:
        raise ValueError(f"expected step {expected_step}, found {step}")
    arch = raw.get("arch", "official")
    cfg = raw["model_config"] if "model_config" in raw else raw["config"]["network"]
    state = raw[key]
    if not all(torch.isfinite(t).all() for t in state.values()):
        raise ValueError(f"nonfinite {key}")
    info = {
        "arch": arch, "model_config": cfg, "step": step, "weights_kind": weights_kind,
        "state_key": key, "checkpoint_sha256": hashlib.sha256(data).hexdigest(),
        "weights": str(weights_path.resolve()), "n_params": sum(t.numel() for t in state.values()),
    }
    source = weights_path.parent / "metadata.json"
    if arch != "official":
        info["model_source_sha256"] = sha(Path(__file__).with_name("models.py"))
    if "provenance" in raw:
        provenance = raw["provenance"]
        if provenance["model_source_sha256"] != info.get("model_source_sha256"):
            raise ValueError("model implementation differs from training checkpoint")
        info["provenance"] = provenance
    if "ema_decay" in raw:
        info["ema_decay"] = float(raw["ema_decay"])
    if source.is_file():
        training = json.loads(source.read_text())
        args = training.get("command", [])
        info["train_sha"] = training.get("sha")
        if "--ema-decay" in args:
            decay = float(args[args.index("--ema-decay") + 1])
            if info.get("ema_decay", decay) != decay:
                raise ValueError("checkpoint EMA decay disagrees with job command")
            info["ema_decay"] = decay
    return state, info


def _load_model(weights_path: Path, device: torch.device, weights_kind: str = "online",
                expected_step: int | None = None) -> tuple[torch.nn.Module, dict[str, Any]]:
    _ensure_official_import()
    from research.official_lopt.models import build_model

    state, meta = checkpoint(weights_path, weights_kind, expected_step)
    net = build_model(meta["arch"], **meta["model_config"]).to(device).eval()
    net.load_state_dict(state, strict=True)
    return net, meta


def _clone_history(hist: Any) -> Any:
    if hist is None:
        return None
    if hasattr(hist, "clone"):
        return hist.clone()
    return hist


def _diagnostic_backend(network, meta, *, use_fused: bool, compile_model: bool) -> str:
    if use_fused:
        if meta["arch"] != "equiv_v4" or not network.enable_fused_inference():
            raise ValueError(f"unsupported FusedEquivV4 request: {meta['arch']} {meta['model_config']}")
        return "FusedEquivV4"
    if meta["arch"] == "official":
        return "official"
    if compile_model:
        if not hasattr(network, "compile_for_inference"):
            raise ValueError(f"cannot compile {meta['arch']}")
        network.compile_for_inference()
        return "compiled"
    return "eager"


@torch.no_grad()
def _probe_frame_convergence(
    solver: Any,
    state: Any,
    control: Any,
    ks: tuple[int, ...],
) -> dict[str, Any]:
    """Measure clean single-frame optimization convergence at each K without mutating state."""
    from nedo.state import State

    probe_state = State(
        state.positions.clone(),
        state.velocity.clone(),
        previous_velocity=None if state.previous_velocity is None else state.previous_velocity.clone(),
        history=_clone_history(state.history),
        frame=state.frame,
        collision_snapshot=state.collision_snapshot,
    )
    # Run prepare on cloned state using exact same physics
    solver.prepare(probe_state, control)
    pinned = solver.model.pinned

    def _eval_e_g(pos: torch.Tensor) -> tuple[float, float]:
        e, _ = solver.energy.evaluate(
            pos,
            probe_state.inertial,
            probe_state.positions,
            probe_state.body_contact,
            cloth_pairs=probe_state.collision_snapshot.contacts,
        )
        g = solver.energy.gradient(
            pos,
            probe_state.inertial,
            probe_state.positions,
            probe_state.body_contact,
            cloth_pairs=probe_state.collision_snapshot.contacts,
        )
        if pinned is not None and bool(pinned.any()):
            g = g.masked_fill(pinned[:, None], 0.0)
        e_val = float(e.item())
        g_norm = float(g.double().norm().item())
        return e_val, g_norm

    e0, g0 = _eval_e_g(probe_state.candidate)
    max_k = max(ks)
    ks_set = set(ks)
    by_k: dict[str, dict[str, Any]] = {}
    failed = not (math.isfinite(e0) and math.isfinite(g0))
    for k in range(1, max_k + 1):
        if failed:
            break
        res = solver.iterate(probe_state, control, compute_energy=False)
        solver.accept(probe_state, res)
        if k in ks_set:
            ek, gk = _eval_e_g(probe_state.candidate)
            finite = math.isfinite(ek) and math.isfinite(gk)
            if not finite:
                failed = True
                by_k[str(k)] = {
                    "energy": float("nan"),
                    "grad_norm": float("nan"),
                    "rel_grad": 1e6,
                    "endpoint_nonincrease": False,
                    "hit_1pct": False,
                    "hit_5pct": False,
                    "finite": False,
                }
            else:
                rel_g = gk / max(g0, 1e-12)
                tol = 1e-12 * max(1.0, abs(e0))
                mono = ek <= e0 + tol
                by_k[str(k)] = {
                    "energy": ek,
                    "grad_norm": gk,
                    "rel_grad": rel_g,
                    "energy_drop": e0 - ek,
                    "endpoint_nonincrease": mono,
                    "stationary_start": g0 <= 1e-12,
                    "hit_1pct": bool(mono and rel_g <= 0.01),
                    "hit_5pct": bool(mono and rel_g <= 0.05),
                    "finite": True,
                }
    for k in ks:
        if str(k) not in by_k:
            by_k[str(k)] = {
                "energy": float("nan"),
                "grad_norm": float("nan"),
                "rel_grad": 1e6,
                "endpoint_nonincrease": False,
                "hit_1pct": False,
                "hit_5pct": False,
                "finite": False,
            }
    return {"frame": int(state.frame), "e0": e0, "g0": g0, "by_k": by_k}


@torch.no_grad()
def evaluate_scene(
    scene_name: str,
    weights_path: Path,
    *,
    device: torch.device,
    weights_kind: str = "online",
    iters_override: int | None = None,
    max_steps: int | None = None,
    probe_ks: tuple[int, ...] = (5, 10, 15, 30),
    max_probes: int = 8,
    use_cuda_graph: bool = True,
    compile_model: bool = False,
    use_fused: bool = False,
) -> dict[str, Any]:
    """Run one official NeDO scene and return structured rollout + convergence metrics."""
    _ensure_official_import()
    from infer import compute_metrics, load_plan_and_scene, reorder_scene, with_scene_constraints

    from nedo.collision.joint import JointBodyConfig
    from nedo.config import TetMaterial
    from nedo.energy import StitchEnergy
    from nedo.model import ModelBuilder, TetModelBuilder
    from nedo.solver.joint_body import JointBody
    from nedo.solver.solver import Solver
    from nedo.state import Control, State

    cfg_path = OFFICIAL_ROOT / "examples" / "configs" / f"{scene_name}.yaml"
    plan, config, scene = load_plan_and_scene(cfg_path, device)
    if iters_override is not None:
        config = replace(config, solver=replace(config.solver, iterations=int(iters_override)))
    if not use_cuda_graph:
        config = replace(config, solver=replace(config.solver, cuda_graph=False))

    network, model_meta = _load_model(weights_path, device, weights_kind)
    backend = _diagnostic_backend(network, model_meta, use_fused=use_fused, compile_model=compile_model)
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
    check_stride = int(plan["check_stride"])
    total_steps = int(plan.get("steps", int(np.floor(float(scene.times[-1] - scene.times[0]) / dt + 1e-7))))
    full_steps = total_steps
    if max_steps is not None:
        total_steps = min(total_steps, int(max_steps))

    # Choose evenly spaced frames to snapshot for post-rollout probing

    probe_frames: set[int] = set()
    if joint_body is None and max_probes > 0 and total_steps >= 2:
        pts = np.linspace(0, max(0, total_steps - 1), min(max_probes, total_steps), dtype=int)
        probe_frames = {int(x) for x in pts}

    all_ks = tuple(sorted(set(probe_ks) | {int(config.solver.iterations)}))
    metrics_rows: list[dict[str, Any]] = []
    probe_snapshots: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor | None, Any]] = []
    probes: list[dict[str, Any]] = []
    failure: str | None = None
    rollout_sec = 0.0
    steady_sec = 0.0
    steady_steps = 0
    first_chunk_done = False

    # Probe boundaries split the native batches.
    can_batch = joint_body is None and solver.config.cuda_graph
    try:
        while state.frame < total_steps:
            if state.frame in probe_frames:
                hist_cpu = None
                if state.history is not None:
                    hist_cpu = (
                        state.history.last_gradient.detach().cpu(),
                        state.history.last_update.detach().cpu(),
                        state.history.log_scale.detach().cpu(),
                    )
                probe_snapshots.append(
                    (
                        int(state.frame),
                        state.positions.detach().cpu(),
                        state.velocity.detach().cpu(),
                        None if state.previous_velocity is None else state.previous_velocity.detach().cpu(),
                        hist_cpu,
                    )
                )

            start = state.frame
            if can_batch:
                next_check = min((start // check_stride + 1) * check_stride, total_steps)
                later_probes = [f for f in probe_frames if f > start]
                next_probe = min(later_probes) if later_probes else total_steps
                step_to = min(next_check, next_probe, total_steps)
            else:
                step_to = start + 1

            controls = []
            body = previous_body
            for frame in range(start + 1, step_to + 1):
                t = frame * dt
                body = scene.body_at(t)
                pins = scene.pins_at(t).to(device) if solver.has_pins else None
                att = scene.targets(body) if has_attachments and joint_body is None else None
                controls.append(Control(previous_body, body, pins, att))
                previous_body = body

            measure_step = step_to % check_stride == 0 or step_to == total_steps
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            if joint_body is None:
                terms = solver.step_many(state, controls, compute_last_energy=measure_step)
            else:
                terms = joint_body.step(state, controls[0], compute_energy=measure_step)
                body = joint_body.positions
            torch.cuda.synchronize(device)
            dt_chunk = time.perf_counter() - t0
            rollout_sec += dt_chunk
            if first_chunk_done:
                steady_sec += dt_chunk
                steady_steps += step_to - start
            else:
                first_chunk_done = True

            if not bool(torch.isfinite(state.positions).all()):
                raise FloatingPointError(f"Non-finite positions at frame {state.frame}")

            if measure_step:
                row = compute_metrics(state, model, solver, joint_body, body, terms, dt, rollout_sec)
                if not row.get("energy") or not finite_tree(row):
                    raise ValueError(f"missing energy or nonfinite rollout metrics at frame {state.frame}")
                metrics_rows.append(row)
    except Exception as exc:
        failure = f"{type(exc).__name__}: {exc}"

    # Release resident CUDA Graph memory before running clean single-frame convergence probes
    solver.iteration_graph = None
    torch.cuda.empty_cache()

    if probe_snapshots:
        from nedo.state import History

        probe_cfg = replace(config.solver, cuda_graph=False)
        probe_solver = Solver(
            model,
            network,
            collision_faces,
            config=probe_cfg,
            prescribe_pins=scene.prescribe_before_step,
            body_query=solver.body_query,
            graph=solver.graph,
            pin_indices=solver.pin_indices,
        )
        probe_solver.energy = solver.energy
        for f_idx, pos_c, vel_c, pvel_c, hist_c in probe_snapshots:
            hist_gpu = None
            if hist_c is not None:
                hist_gpu = History(hist_c[0].to(device), hist_c[1].to(device), hist_c[2].to(device))
            snap_state = State(
                pos_c.to(device),
                vel_c.to(device),
                previous_velocity=None if pvel_c is None else pvel_c.to(device),
                history=hist_gpu,
                frame=f_idx,
            )
            b_cur = scene.body_at(f_idx * dt)
            b_nxt = scene.body_at((f_idx + 1) * dt)
            pins_nxt = scene.pins_at((f_idx + 1) * dt).to(device) if solver.has_pins else None
            att_nxt = scene.targets(b_nxt) if has_attachments else None
            ctrl = Control(b_cur, b_nxt, pins_nxt, att_nxt)
            probes.append(_probe_frame_convergence(probe_solver, snap_state, ctrl, all_ks))

    # Aggregate rollout metrics
    edge_p99_max = max((r["edge_p99"] for r in metrics_rows), default=float("nan"))
    edge_max = max((r["edge_max"] for r in metrics_rows), default=float("nan"))
    bad_edge_max = max((r["bad_edge_fraction"] for r in metrics_rows), default=float("nan"))
    body_depth_vals = [r["body_max_depth_mm"] for r in metrics_rows if "body_max_depth_mm" in r]
    body_depth_max = max(body_depth_vals, default=None)
    total_energies = [
        float(r["energy"]["total"])
        if "total" in r["energy"]
        else float(sum(float(v) for v in r["energy"].values()))
        for r in metrics_rows
        if isinstance(r.get("energy"), dict) and len(r["energy"]) > 0
    ]

    # Aggregate per-K convergence probes
    probe_summary: dict[str, Any] = {}
    for k in all_ks:
        ks_str = str(k)
        entries = [p["by_k"][ks_str] for p in probes if ks_str in p["by_k"]]
        if not entries:
            continue
        rels = [float(e["rel_grad"]) for e in entries]
        probe_summary[ks_str] = {
            "n": len(entries),
            "gm_rel_grad": _geomean(rels),
            "median_rel_grad": float(np.median(rels)),
            "endpoint_nonincrease_rate": sum(1 for e in entries if e["endpoint_nonincrease"]) / len(entries),
            "hit_1pct_rate": sum(1 for e in entries if e["hit_1pct"]) / len(entries),
            "hit_5pct_rate": sum(1 for e in entries if e["hit_5pct"]) / len(entries),
            "finite_rate": sum(1 for e in entries if e["finite"]) / len(entries),
        }

    done_steps = int(state.frame)
    return {
        "scene": scene_name,
        "family": "tet" if is_tet else "cloth",
        "verts": int(len(scene.rest)),
        "iterations": int(config.solver.iterations),
        "dat": bool(config.solver.dat),
        "cuda_graph": bool(config.solver.cuda_graph),
        "weights": str(weights_path),
        "model": model_meta,
        "status": "failed" if failure else ("complete" if done_steps == full_steps else "partial"),
        "diagnostic_backend": backend,
        "failure": failure,
        "steps": done_steps,
        "total_steps": full_steps,
        "protocol": "development-native-history",
        "compile_requested": compile_model,
        "fused_requested": use_fused,
        "rollout_seconds": round(rollout_sec, 4),
        "ms_per_step": round(1000.0 * rollout_sec / max(done_steps, 1), 3),
        "steady_ms_per_step": round(
            1000.0 * (steady_sec / steady_steps) if steady_steps > 0 else 1000.0 * rollout_sec / max(done_steps, 1), 3
        ),
        "edge_p99_max": edge_p99_max,
        "edge_max": edge_max,
        "bad_edge_max": bad_edge_max,
        "body_max_depth_mm": body_depth_max,
        "energy_mean": float(np.mean(total_energies)) if total_energies else float("nan"),
        "energy_final": float(total_energies[-1]) if total_energies else float("nan"),
        "probe_summary": probe_summary,
        "probes": probes,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", type=str, required=True, choices=[*ALL_OFFICIAL_SCENES, "all"])
    p.add_argument("--weights", type=Path, default=OFFICIAL_CKPT)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--weights-kind", choices=("online", "ema"), default="online")
    p.add_argument("--iters", type=int, default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--probe-ks", type=str, default="5,10,15,30")
    p.add_argument("--max-probes", type=int, default=8)
    p.add_argument("--no-cuda-graph", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--fused", action="store_true", help="Opt-in FP16 FusedEquivV4 Triton kernel (never auto-enabled).")
    args = p.parse_args()
    if args.fused and args.compile:
        p.error("choose one diagnostic backend")

    device = torch.device("cuda")
    probe_ks = tuple(int(x) for x in args.probe_ks.split(",") if x.strip())
    scenes = list(ALL_OFFICIAL_SCENES) if args.scene == "all" else [args.scene]
    args.out.mkdir(parents=True, exist_ok=True)

    results = []
    for name in scenes:
        res = evaluate_scene(
            name,
            args.weights,
            device=device,
            weights_kind=args.weights_kind,
            iters_override=args.iters,
            max_steps=args.max_steps,
            probe_ks=probe_ks,
            max_probes=args.max_probes,
            use_cuda_graph=not args.no_cuda_graph,
            compile_model=args.compile,
            use_fused=args.fused,
        )
        results.append(res)
        (args.out / f"{name}.json").write_text(diagnostic_json(res))
        k_def = str(res["iterations"])
        ps = res["probe_summary"].get(k_def, {})
        print(
            f"[{res['scene']:21s}] {res['status']:8s} {res['steps']:4d}/{res['total_steps']:<4d} "
            f"K={res['iterations']:2d} {res['ms_per_step']:6.2f} ms/f "
            f"gm_g={ps.get('gm_rel_grad', float('nan')):.4f} "
            f"end_nonincrease={ps.get('endpoint_nonincrease_rate', float('nan')):.2f} "
            f"bad_e={res['bad_edge_max']:.4f} depth_mm={res['body_max_depth_mm']}",
            flush=True,
        )

    summary = {"protocol": "development-native-history", "weights": str(args.weights), "scenes": results}
    (args.out / "summary.json").write_text(diagnostic_json(summary))
    if any(r["status"] != "complete" or not 0 <= r["bad_edge_max"] <= 0.05 or not 0 <= r["edge_max"] <= 50
           or any(p["finite_rate"] != 1.0 for p in r["probe_summary"].values()) for r in results):
        raise SystemExit("diagnostic rollout, edge or finite-probe check failed")


if __name__ == "__main__":
    main()
