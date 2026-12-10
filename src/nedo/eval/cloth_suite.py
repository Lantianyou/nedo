"""Rung 3 Cloth & Multi-Physics Official Suite Evaluator (structured JSONL + CSV output).

Evaluates any LearnedOptimizer checkpoint (legacy 9D, PR#8 37D, or Foundation 46D with cloth_hessian)
across key official nedo-examples scenes at both standard dt=1/300 and large dt=1/60 & 1/30, plus ipc_cloth+DAT.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import yaml

from nedo.checkpoint import load_optimizer as load_foundation_network
from nedo.config import Material, PhysicsConfig, SolverConfig, TetMaterial
from nedo.model import ModelBuilder, TetModelBuilder
from nedo.nn import (
    OptimizerNetwork as LearnedOptimizer,
)
from nedo.scene import Scene
from nedo.scenes import generated_scene
from nedo.solver.solver import Solver
from nedo.state import Control, State


def _load_net(path: str, device: torch.device) -> LearnedOptimizer:
    return load_foundation_network(path, device)


def _build_scene_and_model(cfg_path: Path, examples_dir: Path, device: torch.device, *, dt_override: float | None = None, contact_model: str | None = None, dat_override: bool | None = None, iters_override: int | None = None):
    raw = yaml.safe_load(cfg_path.read_text()) or {}
    base_cfg = None
    if "base_config" in raw:
        from nedo.config import load_config
        base_cfg = load_config(cfg_path.parent / raw["base_config"])
    phys_dict = dict(raw.get("physics") or {})
    if dt_override is not None:
        phys_dict["dt"] = dt_override
    if contact_model is not None:
        phys_dict["contact_model"] = contact_model
    phys_base = base_cfg.physics if base_cfg is not None else PhysicsConfig()
    phys = replace(phys_base, **{k: v for k, v in phys_dict.items() if k in PhysicsConfig.__dataclass_fields__})

    sol_dict = dict(raw.get("solver") or {})
    sol_dict["cuda_graph"] = False  # clean diagnostic rollout
    if dat_override is not None:
        sol_dict["dat"] = dat_override
    if iters_override is not None:
        sol_dict["iterations"] = iters_override
    sol_base = base_cfg.solver if base_cfg is not None else SolverConfig()
    sol_cfg = replace(sol_base, **{k: v for k, v in sol_dict.items() if k in SolverConfig.__dataclass_fields__})

    if "scene" in raw:
        scene = generated_scene(raw, cfg_path.parent, phys.dt, device)
    else:
        scene = Scene.from_dir((cfg_path.parent / raw["sequence"]).resolve(), device)

    mat_dict = dict(raw.get("material") or {})
    if scene.tets is not None:
        mat = TetMaterial(**{k: v for k, v in mat_dict.items() if k in TetMaterial.__dataclass_fields__})
        model = TetModelBuilder(
            scene.rest, scene.tets, pinned=scene.pin_mask,
            tet_density=scene.tet_density, tet_stiffness_scale=scene.tet_stiffness_scale,
        ).build(mat, phys, filter_rings=sol_cfg.filter_rings)
    else:
        mat_base = base_cfg.material if base_cfg is not None else Material()
        mat = replace(mat_base, **{k: v for k, v in mat_dict.items() if k in Material.__dataclass_fields__})
        stitches = (scene.stitch_indices, scene.stitch_ratios) if len(scene.stitch_indices) else None
        model = ModelBuilder(scene.rest, scene.faces, pinned=scene.pin_mask, stitches=stitches).build(
            mat, phys, filter_rings=sol_cfg.filter_rings,
        )
    return scene, model, sol_cfg, raw


@torch.no_grad()
def eval_suite(model_name: str, ckpt_path: str, examples_dir: Path, configs_dir: Path, device: torch.device) -> list[dict]:
    net = _load_net(ckpt_path, device)
    use_hess = getattr(net, "hessian_features", "none") != "none"

    # Curated high-signal official suite covering cloth, multi-layer DAT/IPC, robot, high-res, and tet
    cases = [
        ("ballet_dt300", "ballet.yaml", 1.0 / 300.0, "cubic", True, 5, 120),
        ("ballet_dt60", "ballet.yaml", 1.0 / 60.0, "cubic", True, 10, 60),
        ("ballet_dt30", "ballet.yaml", 1.0 / 30.0, "cubic", True, 15, 30),
        ("two_layers_dt60_ipc", "two-layers.yaml", 1.0 / 60.0, "ipc_cloth", True, 10, 60),
        ("franka_dt300_ipc", "franka.yaml", 1.0 / 300.0, "ipc_cloth", True, 5, 120),
        ("sphere_dt60", "sphere.yaml", 1.0 / 60.0, "cubic", True, 15, 60),
        ("squishy_ball_dt60", "squishy-ball.yaml", 1.0 / 60.0, "cubic", False, 15, 60),
        ("teapot_flat_dt60", "teapot-flat.yaml", 1.0 / 60.0, "cubic", False, 15, 30),
        ("beam_stiff100x_dt60", "beam-stiffness-ratio.yaml", 1.0 / 60.0, "cubic", False, 15, 40),
    ]

    results = []
    for case_name, cfg_file, dt, cmode, dat_on, K, n_steps in cases:
        scene, model, sol_cfg, _ = _build_scene_and_model(
            configs_dir / cfg_file, examples_dir, device,
            dt_override=dt, contact_model=cmode, dat_override=dat_on, iters_override=K,
        )
        # Single assembly path: let Solver build self.graph from model.rest Hessian
        body_faces = scene.body_faces_without_hands if scene.body_faces_without_hands is not None else scene.body_faces
        solver = Solver(model, net, body_faces, config=sol_cfg, prescribe_pins=scene.prescribe_before_step)
        graph = solver.graph
        state = State(scene.positions.clone(), scene.velocity.clone())
        free = ~model.pinned

        grms_list = []
        edge99_peak = 0.0
        bad_edge_peak = 0.0
        exploded = False
        dat_refreshes = 0
        t0 = time.perf_counter()

        for step_idx in range(n_steps):
            t_cur = step_idx * dt
            t_nxt = (step_idx + 1) * dt
            b_cur = scene.body_at(t_cur)
            b_nxt = scene.body_at(t_nxt)
            pins = scene.pins_at(t_nxt)
            ctrl = Control(b_cur, b_nxt, pins)

            solver.prepare(state, ctrl)
            infer_net = solver.inference_network()
            for _ in range(K):
                g = solver.energy.gradient(
                    state.candidate, state.inertial, state.positions, state.body_contact,
                    cloth_pairs=state.collision_snapshot.contacts,
                )
                kwargs = dict(gradient=g[None], history=state.history, pinned=model.pinned, graph=graph)
                if use_hess:
                    h6, idg = solver.compute_block_hessian(
                        state.candidate,
                        body_contact=state.body_contact,
                        cloth_pairs=state.collision_snapshot.contacts,
                    )
                    kwargs["hessian6"] = h6
                    kwargs["inertia_diag"] = idg
                upd, hist = infer_net(**kwargs)
                proposed = solver.constrain(state.candidate + upd[0], ctrl)
                prev_c = state.candidate
                if solver.dat is not None:
                    proj = solver.dat.project(state.collision_snapshot, proposed, prev_c)
                    proposed = proj.positions
                    if bool(proj.needs_refresh[0]):
                        state.collision_snapshot = solver.detect(proposed)
                        dat_refreshes += 1
                state.candidate = proposed
                state.history = type(hist)(
                    hist.last_gradient.clone(),
                    (proposed - prev_c)[None],
                    solver.clamp_log_scale(hist.log_scale).clone(),
                    None if hist.latent is None else hist.latent.clone(),
                )
                state.iteration += 1
            if step_idx % 10 == 9:
                # Evaluate optimization residual BEFORE solver.finish() clears inertial and body_contact.
                g_end = solver.energy.gradient(
                    state.candidate, state.inertial, state.positions, state.body_contact,
                    cloth_pairs=state.collision_snapshot.contacts,
                )
                g_end = g_end.masked_fill(model.pinned[:, None], 0.0)
                if bool(free.any()):
                    grms_list.append(float(g_end[free].square().mean().sqrt()))
            solver.finish(state)

            if not torch.isfinite(state.positions).all():
                exploded = True
                break
            ratios = model.edge_ratios(state.positions)
            edge99_peak = max(edge99_peak, float(torch.quantile(ratios, 0.99)))
            bad_edge_peak = max(bad_edge_peak, float((ratios > 4.0).float().mean()))

        torch.cuda.synchronize()
        ms_step = (time.perf_counter() - t0) * 1000.0 / max(1, n_steps)
        rec = {
            "model": model_name,
            "scene": case_name,
            "family": "tet_official" if model.tets is not None else "cloth_official",
            "dt": dt,
            "K": K,
            "exploded": exploded,
            "r_gRMS": float(np.mean(grms_list)) if grms_list else float("nan"),
            "edge_p99": edge99_peak,
            "bad_edge_frac": bad_edge_peak,
            "dat_refreshes_per_frame": dat_refreshes / max(1, n_steps),
            "ms_per_step": ms_step,
        }
        results.append(rec)
        print(
            f"[{model_name:18s}] {case_name:22s} | expl={str(exploded):5s} | gRMS={rec['r_gRMS']:.3e} "
            f"| e99={edge99_peak:.3f} | bad={bad_edge_peak:.4f} | {ms_step:.2f}ms/st",
            flush=True,
        )
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--name", type=str, required=True)
    repo_root = Path(__file__).resolve().parents[3]
    parser.add_argument("--examples", type=str, default=str(repo_root.parent / "nedo-examples"))
    parser.add_argument("--configs", type=str, default=str(repo_root / "examples" / "configs"))
    args = parser.parse_args()

    device = torch.device("cuda:0")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = eval_suite(args.name, args.ckpt, Path(args.examples), Path(args.configs), device)
    with (out_dir / f"cloth_suite_{args.name}.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with (out_dir / f"cloth_suite_{args.name}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
