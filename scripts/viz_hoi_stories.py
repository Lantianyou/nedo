#!/usr/bin/env python3
"""Zero-dependency offline 3D qualitative replay & profiling tool for NeDO-HOI User-Story scenes.

Runs rollouts of ``CoupledHOIBenchProblem`` user-story scenes (US-1, US-2, and future US-3)
under Float64 reference (``solve_coupled_reference`` or ``DampedNewtonCCDSolver``) and
``NPCOv2BenchSolver`` (e.g. K=8, K=15), records per-frame physics telemetry and
stage-by-stage GPU latency breakdown, and exports a single self-contained offline HTML file
with an interactive 3D renderer (zero external CDNs).

Usage example:
    PYTHONPATH=src .venv/bin/python scripts/viz_hoi_stories.py \\
        --scene story_dex_hand_inhand_reorient \\
        --solvers ref,learned_k8,learned_k15 \\
        --ckpt checkpoints/npco_v2.pt \\
        --frames 72 --profile --out-dir artifacts/hoi_stories
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from nedo.bench_hoi.coupled_hoi import (
    CoupledHOIBenchProblem,
    profile_dynamic_contact_step,
)
from nedo.bench_hoi.scenes_stories import USER_STORY_SCENE_IDS, build_user_story_scene
from nedo.bench_v2.solvers import DampedNewtonCCDSolver
from nedo.benchmark.adapter import NPCOv2BenchSolver
from nedo.physics.abd.math import body_nodes, node_weights
from nedo.physics.abd.surface_ipc import extract_tet_boundary_faces
from nedo.solver.config import NPCOv2Config


@dataclass
class RolloutRecord:
    """Complete rollout data for one solver on a ``CoupledHOIBenchProblem``."""

    label: str
    is_ref: bool
    frames_x: list[np.ndarray]          # list of (N, 3) float32 unified positions (T + 1 frames)
    telemetry: list[dict[str, Any]]     # per-frame telemetry (T + 1 entries)
    stage_summary_ms: dict[str, float]  # mean per-step stage breakdown (ms)
    total_wall_s: float
    exploded: bool = False


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def run_story_rollout(
    problem: CoupledHOIBenchProblem,
    *,
    mode: str,
    label: str | None = None,
    ckpt_path: str | Path | None = None,
    K: int = 15,
    num_frames: int | None = None,
    ref_max_iter: int = 45,
    ref_dense_dof_limit: int = 1500,
    newton_cg_iters: int = 24,
    profile_stages: bool = False,
    verbose: bool = True,
) -> RolloutRecord:
    """Execute a full closed-loop rollout on ``CoupledHOIBenchProblem`` and collect telemetry.

    Supported ``mode`` values:
      * ``"ref"``: Float64 exact coupled reference (``solve_coupled_reference``).
      * ``"newton_ccd"``: ``DampedNewtonCCDSolver`` baseline (K iterations per frame).
      * ``"learned"``: ``NPCOv2BenchSolver`` loaded from ``ckpt_path``.
      * ``"no_gnn"``: ``NPCOv2BenchSolver.build_no_gnn_control`` classical 2D control.
    """
    n_frames = int(problem.manifest.num_frames if num_frames is None else num_frames)
    run_label = label or (f"{mode}_k{K}" if mode != "ref" else "f64_ref")
    dev = problem.device

    problem.reset_servos(problem.initial_positions)
    x = problem.initial_positions.detach().clone().to(device=dev, dtype=torch.float32)
    v = problem.initial_velocity.detach().clone().to(device=dev, dtype=torch.float32)

    solver: Any = None
    if mode == "learned":
        if ckpt_path is None:
            raise ValueError("mode='learned' requires --ckpt path")
        solver = NPCOv2BenchSolver.from_checkpoint(
            ckpt_path,
            device=dev,
            name=run_label,
            cfg_overrides={"use_fused_kernels": dev.type == "cuda"},
        )
        solver.reset_scene(problem)
        # Re-reset servos cleanly after reset_scene() probed frame 0
        problem.reset_servos(x)
    elif mode == "no_gnn":
        solver = NPCOv2BenchSolver.build_no_gnn_control(
            NPCOv2Config(use_fused_kernels=(dev.type == "cuda")),
            name=run_label,
        )
        solver.reset_scene(problem)
        problem.reset_servos(x)
    elif mode == "newton_ccd":
        solver = DampedNewtonCCDSolver(name=run_label, cg_iters=newton_cg_iters, dense_dof_limit=ref_dense_dof_limit)
        solver.reset_scene(problem)
    elif mode != "ref":
        raise ValueError(f"Unsupported rollout mode {mode!r}; expected 'ref', 'newton_ccd', 'learned', or 'no_gnn'")

    frames_x: list[np.ndarray] = [x.detach().cpu().numpy().astype(np.float32)]
    telemetry: list[dict[str, Any]] = [problem.frame_telemetry(x, x, step_wall_ms=0.0)]
    stage_accum: dict[str, float] = {}
    stage_frames = 0
    exploded = False

    _sync(dev)
    t_all0 = time.perf_counter()

    for f_idx in range(n_frames):
        ctrl = problem.control_at(f_idx)
        ctx = problem.prepare_step(x, None, ctrl)
        stage_ms: dict[str, float] | None = None

        if mode == "ref":
            x_next, info = problem.solve_reference_step(
                x, v, ctrl, ctx, max_iter=ref_max_iter, dense_dof_limit=ref_dense_dof_limit
            )
            step_ms = float(info.get("wall_ms", 0.0))
            step_exploded = (not bool(torch.isfinite(x_next).all())) or float(x_next.abs().max().item()) > 1e3
        elif mode in ("learned", "no_gnn") and profile_stages:
            outcome, stage_ms = profile_dynamic_contact_step(problem, solver, x, v, ctrl, ctx, K=K)
            x_next = outcome.positions
            step_ms = float(outcome.wall_ms)
            step_exploded = bool(outcome.exploded)
            for k_s, v_s in stage_ms.items():
                stage_accum[k_s] = stage_accum.get(k_s, 0.0) + float(v_s)
            stage_frames += 1
        else:
            outcome = solver.solve_step(problem, x, v, None, ctrl, ctx, K=K)
            x_next = outcome.positions
            step_ms = float(outcome.wall_ms)
            step_exploded = bool(outcome.exploded)

        tel = problem.frame_telemetry(x, x_next, step_wall_ms=step_ms, stage_ms=stage_ms)
        telemetry.append(tel)
        frames_x.append(x_next.detach().cpu().numpy().astype(np.float32))

        if step_exploded:
            exploded = True
            if verbose:
                print(f"[{run_label}] EXPLODED at frame {f_idx + 1}")
            break

        v = (x_next - x) / problem.dt
        x = x_next

        if verbose and ((f_idx + 1) % max(1, n_frames // 6) == 0 or f_idx == n_frames - 1):
            extra = ""
            if "obj_lift_mm" in tel:
                extra = f" lift={tel['obj_lift_mm']:+.1f}mm yaw={tel['obj_yaw_deg']:+.1f}deg rot={tel['obj_rot_deg']:.1f}deg"
            elif "cloth_tracked_y_mm" in tel:
                c_dist = tel.get("cloth_pad_min_dist_mm", -1.0)
                extra = f" tab_xy=({tel['cloth_tracked_x_mm']:+.1f},{tel['cloth_tracked_y_mm']:.1f})mm pad_clr={c_dist:.1f}mm"
            print(
                f"  [{run_label}] f={f_idx + 1:02d}/{n_frames} ms={step_ms:6.1f} "
                f"pen={tel['penetrations']} tun={tel['tunneling']} "
                f"ortho={tel['ortho_err_rms']:.2e} lim={tel.get('joint_limit_overshoot_deg', 0.0):.2f}deg{extra}"
            )

    _sync(dev)
    total_s = time.perf_counter() - t_all0
    stage_summary = (
        {k: v / max(1, stage_frames) for k, v in stage_accum.items()}
        if stage_frames > 0
        else {}
    )
    return RolloutRecord(
        label=run_label,
        is_ref=(mode == "ref"),
        frames_x=frames_x,
        telemetry=telemetry,
        stage_summary_ms=stage_summary,
        total_wall_s=total_s,
        exploded=exploded,
    )


def _extract_scene_visual_payload(
    problem: CoupledHOIBenchProblem,
    rollouts: list[RolloutRecord],
) -> dict[str, Any]:
    """Convert unified ``CoupledSystem`` meshes, joint skeletons, and rollout frames into compact JSON."""
    sys = problem.system
    dev = problem.device

    # 1. Static surface mesh descriptors for ABD, Tet, Cloth, and Rod
    abd_info: dict[str, Any] | None = None
    if sys.abd is not None:
        sl_a = sys.slices["abd"].sl
        mesh = (
            sys.surface_ipc_engine
            if sys.surface_ipc_engine is not None and sys.surface_ipc_engine.num_abd_bodies > 0
            else None
        )
        if mesh is not None:
            abd_mask = mesh.surface_body_ids >= 0
            abd_v_ids = abd_mask.nonzero().flatten()
            # Map surface vertex indices into compact [0, V_abd)
            v_map = torch.full((mesh.num_surface_verts,), -1, dtype=torch.int64, device=dev)
            v_map[abd_v_ids] = torch.arange(len(abd_v_ids), dtype=torch.int64, device=dev)
            f_mask = mesh.face_body_ids >= 0
            abd_faces = v_map[mesh.faces[f_mask]].cpu().numpy().astype(np.int32)
            abd_face_bids = mesh.face_body_ids[f_mask].cpu().numpy().astype(np.int32)
            abd_v_bids = mesh.surface_body_ids[abd_v_ids].cpu().numpy().astype(np.int32)
            abd_v_local = mesh.surface_local_coords[abd_v_ids].to(dtype=torch.float64, device=dev)
            abd_lengths = sys.abd.lengths.to(dtype=torch.float64, device=dev)
            abd_w = node_weights(abd_v_local, abd_lengths[mesh.surface_body_ids[abd_v_ids]])
            abd_info = {
                "slice": (sl_a.start, sl_a.stop),
                "num_bodies": int(sys.abd.num_bodies),
                "roles": list(problem.body_roles) if problem.body_roles else [f"body_{b}" for b in range(sys.abd.num_bodies)],
                "faces": abd_faces.tolist(),
                "face_body_ids": abd_face_bids.tolist(),
                "vert_body_ids": abd_v_bids,
                "vert_weights": abd_w,
                "lengths": abd_lengths,
            }

    tet_info: dict[str, Any] | None = None
    if sys.tet is not None:
        sl_t = sys.slices["tet"].sl
        bnd_f = extract_tet_boundary_faces(sys.tet.tets, sys.tet.rest).cpu().numpy().astype(np.int32)
        uniq_v, inv_f = np.unique(bnd_f.reshape(-1), return_inverse=True)
        compact_f = inv_f.reshape(-1, 3).astype(np.int32)
        # Assign pad index per boundary face
        face_pad_ids = np.zeros(len(compact_f), dtype=np.int32)
        if problem.finger_pad_tet_slices:
            for p_idx, (a_s, b_s) in enumerate(problem.finger_pad_tet_slices):
                v0_orig = uniq_v[compact_f[:, 0]]
                mask = (v0_orig >= a_s) & (v0_orig < b_s)
                face_pad_ids[mask] = p_idx
        tet_info = {
            "slice": (sl_t.start, sl_t.stop),
            "global_verts": (uniq_v + sl_t.start).astype(np.int32),
            "faces": compact_f.tolist(),
            "face_pad_ids": face_pad_ids.tolist(),
        }

    cloth_info: dict[str, Any] | None = None
    if sys.cloth_model is not None:
        sl_c = sys.slices["cloth"].sl
        c_faces = sys.cloth_model.faces.detach().cpu().numpy().astype(np.int32)
        n_c = sl_c.stop - sl_c.start
        face_layers = np.zeros(len(c_faces), dtype=np.int32)
        if len(problem.cloth_layer_sizes) >= 2:
            cum = 0
            for l_idx, sz in enumerate(problem.cloth_layer_sizes):
                mask = (c_faces[:, 0] >= cum) & (c_faces[:, 0] < cum + sz)
                face_layers[mask] = l_idx
                cum += sz
        cloth_info = {
            "slice": (sl_c.start, sl_c.stop),
            "num_verts": int(n_c),
            "faces": c_faces.tolist(),
            "face_layers": face_layers.tolist(),
        }

    rod_info: dict[str, Any] | None = None
    if sys.rod is not None:
        sl_r = sys.slices["rod"].sl
        rod_info = {
            "slice": (sl_r.start, sl_r.stop),
            "edges": sys.rod.edges.detach().cpu().numpy().astype(np.int32).tolist(),
        }

    # Joint skeleton metadata (hinge pivots + bone links connecting body COM -> pivot -> parent COM)
    joint_specs: list[dict[str, Any]] = []
    if sys.abd is not None:
        len_f64 = sys.abd.lengths.to(dtype=torch.float64, device=dev)
        for rj in problem.revolute_joints_f32:
            for row in range(len(rj)):
                ba = int(rj.body_a[row].item())
                la = rj.local_a[row : row + 1].to(dtype=torch.float64, device=dev)
                wa = node_weights(la, len_f64[ba : ba + 1])[0].cpu().numpy()
                bb = int(rj.body_b[row].item()) if rj.body_b is not None else -1
                joint_specs.append({"body_a": ba, "body_b": bb, "w_a": wa})

    def _round_pts(arr: np.ndarray) -> list[list[float]]:
        # Round to 0.01mm (5 decimal places) for compact self-contained HTML size
        return np.round(arr.astype(np.float64), 5).tolist()

    # Build per-rollout frame geometries
    rollout_payloads: list[dict[str, Any]] = []
    all_pts_bounds: list[np.ndarray] = []

    for rec in rollouts:
        frames_out: list[dict[str, Any]] = []
        for x_np in rec.frames_x:
            x_t = torch.as_tensor(x_np, dtype=torch.float64, device=dev)
            frame_obj: dict[str, Any] = {}

            if abd_info is not None:
                s0, s1 = abd_info["slice"]
                q_a = x_t[s0:s1]
                nodes_a = body_nodes(q_a)  # (B, 4, 3)
                v_bids = torch.as_tensor(abd_info["vert_body_ids"], dtype=torch.int64, device=dev)
                v_pts = (abd_info["vert_weights"].unsqueeze(-1) * nodes_a[v_bids]).sum(dim=1).cpu().numpy()
                frame_obj["abd_v"] = _round_pts(v_pts)
                # Compute joint pivot positions & body COMs for articulated skeleton overlay
                coms = nodes_a[:, 0, :].cpu().numpy()
                pivots = []
                bones = []
                for js in joint_specs:
                    ba = js["body_a"]
                    bb = js["body_b"]
                    wa = js["w_a"]
                    p_hinge = (wa[:, None] * nodes_a[ba].cpu().numpy()).sum(axis=0)
                    pivots.append(np.round(p_hinge, 5).tolist())
                    bones.append([np.round(coms[ba], 5).tolist(), np.round(p_hinge, 5).tolist()])
                    if bb >= 0:
                        bones.append([np.round(p_hinge, 5).tolist(), np.round(coms[bb], 5).tolist()])
                frame_obj["joints"] = pivots
                frame_obj["bones"] = bones
                # Exclude table (body 0) from auto camera bounds so camera focuses tightly on hand/cloth
                non_table = abd_info["vert_body_ids"] > 0
                if bool(non_table.any()):
                    all_pts_bounds.append(v_pts[non_table])

            if tet_info is not None:
                tv = x_np[tet_info["global_verts"]]
                frame_obj["tet_v"] = _round_pts(tv)
                all_pts_bounds.append(tv)

            if cloth_info is not None:
                c0, c1 = cloth_info["slice"]
                cv = x_np[c0:c1]
                frame_obj["cloth_v"] = _round_pts(cv)
                all_pts_bounds.append(cv)

            if rod_info is not None:
                r0, r1 = rod_info["slice"]
                rv = x_np[r0:r1]
                frame_obj["rod_v"] = _round_pts(rv)
                all_pts_bounds.append(rv)

            frames_out.append(frame_obj)

        rollout_payloads.append(
            {
                "label": rec.label,
                "is_ref": rec.is_ref,
                "exploded": rec.exploded,
                "total_wall_s": round(rec.total_wall_s, 3),
                "stage_summary_ms": {k: round(v, 3) for k, v in rec.stage_summary_ms.items()},
                "telemetry": rec.telemetry,
                "frames": frames_out,
            }
        )

    if all_pts_bounds:
        stacked = np.concatenate(all_pts_bounds, axis=0)
        lo = stacked.min(axis=0)
        hi = stacked.max(axis=0)
        center = (0.5 * (lo + hi)).tolist()
        radius = float(max(0.06, 0.55 * float(np.linalg.norm(hi - lo))))
    else:
        center = [0.0, 0.05, 0.0]
        radius = 0.15

    return {
        "scene_id": problem.manifest.scene_id,
        "title": problem.manifest.title,
        "dt": problem.dt,
        "num_nodes": problem.num_nodes,
        "families": list(problem.manifest.families),
        "slices": {k: [v.start, v.stop] for k, v in sys.slices.items()},
        "material_params": problem.manifest.material_params,
        "camera_target": [round(c, 5) for c in center],
        "camera_radius": round(radius, 5),
        "abd": None
        if abd_info is None
        else {
            "num_bodies": abd_info["num_bodies"],
            "roles": abd_info["roles"],
            "faces": abd_info["faces"],
            "face_body_ids": abd_info["face_body_ids"],
        },
        "tet": None
        if tet_info is None
        else {
            "faces": tet_info["faces"],
            "face_pad_ids": tet_info["face_pad_ids"],
        },
        "cloth": None
        if cloth_info is None
        else {
            "faces": cloth_info["faces"],
            "face_layers": cloth_info["face_layers"],
        },
        "rod": None if rod_info is None else {"edges": rod_info["edges"]},
        "rollouts": rollout_payloads,
    }


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>__TITLE__ — NeDO-HOI 3D Replay</title>
<style>
  :root {
    --bg: #0f131a;
    --panel: #161c26;
    --panel-border: #263042;
    --text: #e6edf7;
    --muted: #8ea0b8;
    --accent: #38bdf8;
    --accent2: #f59e0b;
    --ok: #34d399;
    --bad: #fb7185;
    --canvas-bg-top: #111827;
    --canvas-bg-bot: #090d14;
    --grid: rgba(148, 163, 184, 0.18);
  }
  [data-theme="light"] {
    --bg: #f3f6fb;
    --panel: #ffffff;
    --panel-border: #d5dfec;
    --text: #152033;
    --muted: #5a6b82;
    --accent: #0284c7;
    --accent2: #d97706;
    --ok: #059669;
    --bad: #e11d48;
    --canvas-bg-top: #eef3fa;
    --canvas-bg-bot: #dce5f2;
    --grid: rgba(30, 41, 59, 0.14);
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    background: var(--bg);
    color: var(--text);
    display: flex;
    flex-direction: column;
    height: 100vh;
    overflow: hidden;
  }
  header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 8px 14px;
    background: var(--panel);
    border-bottom: 1px solid var(--panel-border);
    gap: 10px;
    flex-wrap: wrap;
  }
  .title-block h1 { margin: 0; font-size: 14px; font-weight: 650; }
  .title-block .sub { font-size: 11px; color: var(--muted); margin-top: 2px; }
  .toolbar { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
  button, select {
    background: var(--bg);
    color: var(--text);
    border: 1px solid var(--panel-border);
    border-radius: 6px;
    padding: 4px 9px;
    font-size: 12px;
    cursor: pointer;
  }
  button:hover { border-color: var(--accent); }
  button.active { background: var(--accent); color: #08101a; border-color: var(--accent); font-weight: 600; }
  label.chk {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    font-size: 12px;
    color: var(--text);
    cursor: pointer;
    padding: 3px 6px;
    border-radius: 6px;
    border: 1px solid var(--panel-border);
    background: var(--bg);
  }
  main {
    flex: 1;
    display: grid;
    grid-template-columns: 1fr 340px;
    min-height: 0;
  }
  @media (max-width: 960px) {
    main { grid-template-columns: 1fr; grid-template-rows: 1fr 280px; }
  }
  .viewport-wrap {
    position: relative;
    display: flex;
    flex-direction: column;
    min-height: 0;
  }
  #sceneCanvas {
    flex: 1;
    width: 100%;
    height: 100%;
    display: block;
    cursor: grab;
  }
  #sceneCanvas:active { cursor: grabbing; }
  .hud-badge {
    position: absolute;
    top: 10px;
    left: 12px;
    background: color-mix(in srgb, var(--panel) 84%, transparent);
    border: 1px solid var(--panel-border);
    border-radius: 8px;
    padding: 6px 10px;
    font-size: 11px;
    line-height: 1.45;
    pointer-events: none;
    backdrop-filter: blur(4px);
  }
  .legend {
    position: absolute;
    bottom: 56px;
    left: 12px;
    display: flex;
    gap: 10px;
    flex-wrap: wrap;
    background: color-mix(in srgb, var(--panel) 84%, transparent);
    border: 1px solid var(--panel-border);
    border-radius: 8px;
    padding: 4px 9px;
    font-size: 11px;
    pointer-events: none;
  }
  .swatch { display: inline-block; width: 9px; height: 9px; border-radius: 2px; margin-right: 4px; vertical-align: middle; }
  .playback {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 8px 12px;
    background: var(--panel);
    border-top: 1px solid var(--panel-border);
  }
  #frameSlider { flex: 1; accent-color: var(--accent); }
  .frame-readout { font-family: ui-monospace, SFMono-Regular, monospace; font-size: 12px; min-width: 108px; text-align: right; }
  aside {
    background: var(--panel);
    border-left: 1px solid var(--panel-border);
    padding: 10px 12px;
    overflow-y: auto;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .card {
    background: var(--bg);
    border: 1px solid var(--panel-border);
    border-radius: 8px;
    padding: 8px 10px;
  }
  .card h2 { margin: 0 0 6px 0; font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }
  .kv-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 4px 8px;
    font-size: 11.5px;
    font-family: ui-monospace, SFMono-Regular, monospace;
  }
  .kv-label { color: var(--muted); }
  .kv-val { text-align: right; font-weight: 600; }
  .ok { color: var(--ok); }
  .bad { color: var(--bad); }
  canvas.spark { width: 100%; height: 74px; display: block; border-radius: 4px; }
  .stage-row { display: flex; align-items: center; gap: 6px; font-size: 11px; margin: 3px 0; }
  .stage-name { width: 88px; color: var(--muted); font-family: ui-monospace, monospace; }
  .stage-bar-wrap { flex: 1; height: 9px; background: var(--panel); border-radius: 4px; overflow: hidden; }
  .stage-bar { height: 100%; border-radius: 4px; }
  .stage-val { width: 52px; text-align: right; font-family: ui-monospace, monospace; }
</style>
</head>
<body>
<header>
  <div class="title-block">
    <h1 id="hdrTitle">NeDO-HOI 3D Replay</h1>
    <div class="sub" id="hdrSub"></div>
  </div>
  <div class="toolbar">
    <select id="rolloutSelect" title="Select trajectory"></select>
    <label class="chk"><input type="checkbox" id="chkRefOverlay" checked /> F64 Ref Wireframe</label>
    <label class="chk"><input type="checkbox" id="chkSkeleton" checked /> Joints</label>
    <label class="chk"><input type="checkbox" id="chkWire" /> Wire</label>
    <button data-view="iso" class="active">Iso</button>
    <button data-view="front">Front</button>
    <button data-view="side">Side</button>
    <button data-view="top">Top</button>
    <button id="btnTheme">Light</button>
  </div>
</header>
<main>
  <div class="viewport-wrap">
    <canvas id="sceneCanvas"></canvas>
    <div class="hud-badge" id="hudBadge"></div>
    <div class="legend" id="legendBox"></div>
    <div class="playback">
      <button id="btnPlay">Pause</button>
      <button id="btnPrev">&lt;</button>
      <button id="btnNext">&gt;</button>
      <input type="range" id="frameSlider" min="0" max="1" value="0" />
      <select id="speedSelect">
        <option value="0.25">0.25x</option>
        <option value="0.5">0.5x</option>
        <option value="1" selected>1x</option>
        <option value="2">2x</option>
      </select>
      <div class="frame-readout" id="frameReadout">0 / 0</div>
    </div>
  </div>
  <aside>
    <div class="card">
      <h2>Live Physics Gates</h2>
      <div class="kv-grid" id="kvGates"></div>
    </div>
    <div class="card">
      <h2 id="chart1Title">Task Progress</h2>
      <canvas class="spark" id="chart1" width="310" height="74"></canvas>
    </div>
    <div class="card">
      <h2>Errors (Pen / Ortho / Limit)</h2>
      <canvas class="spark" id="chart2" width="310" height="74"></canvas>
    </div>
    <div class="card">
      <h2>Per-Frame Latency (ms)</h2>
      <canvas class="spark" id="chart3" width="310" height="74"></canvas>
    </div>
    <div class="card" id="stageCard" style="display:none">
      <h2>Mean Stage Breakdown (ms/step)</h2>
      <div id="stageBars"></div>
    </div>
  </aside>
</main>
<script>
const DATA = __PAYLOAD_JSON__;

const canvas = document.getElementById("sceneCanvas");
const ctx = canvas.getContext("2d");
const rolloutSelect = document.getElementById("rolloutSelect");
const chkRefOverlay = document.getElementById("chkRefOverlay");
const chkSkeleton = document.getElementById("chkSkeleton");
const chkWire = document.getElementById("chkWire");
const frameSlider = document.getElementById("frameSlider");
const frameReadout = document.getElementById("frameReadout");
const btnPlay = document.getElementById("btnPlay");
const speedSelect = document.getElementById("speedSelect");
const btnTheme = document.getElementById("btnTheme");

document.getElementById("hdrTitle").textContent = DATA.title;
document.getElementById("hdrSub").textContent =
  `${DATA.scene_id} | N=${DATA.num_nodes} nodes | families=[${DATA.families.join("+")}] | dt=${(DATA.dt*1000).toFixed(2)}ms | mu=${DATA.material_params.friction ?? "-"}`;

// Populate rollout selector
let refIdx = DATA.rollouts.findIndex(r => r.is_ref);
DATA.rollouts.forEach((r, idx) => {
  const opt = document.createElement("option");
  opt.value = String(idx);
  opt.textContent = `${r.label}${r.is_ref ? " (F64 Ref)" : ""} [${r.frames.length - 1}f]`;
  rolloutSelect.appendChild(opt);
});
// Prefer first non-ref rollout if present so ref wireframe overlay is immediately useful
let curRollout = DATA.rollouts.findIndex(r => !r.is_ref);
if (curRollout < 0) curRollout = 0;
rolloutSelect.value = String(curRollout);
if (refIdx < 0) { chkRefOverlay.checked = false; chkRefOverlay.disabled = true; }

// Build legend
const legendItems = [
  ["#60a5fa", "ABD Hand"],
  ["#f97316", "ABD Object"],
  ["#fb7185", "Soft Tet Pad"],
  ["#2dd4bf", "Cloth L0 (Bottom)"],
  ["#facc15", "Cloth L1 Top / #c084fc Back"],
  ["#22d3ee", "F64 Ref Wire"],
];
document.getElementById("legendBox").innerHTML = legendItems.map(
  ([c, t]) => `<span><span class="swatch" style="background:${c}"></span>${t}</span>`
).join("");

// Orbit camera state
const cam = {
  target: DATA.camera_target.slice(),
  dist: DATA.camera_radius * 2.55,
  yaw: 0.65,
  pitch: 0.42,
  fov: 42 * Math.PI / 180,
};

function setPreset(name) {
  document.querySelectorAll("button[data-view]").forEach(b => b.classList.toggle("active", b.dataset.view === name));
  if (name === "iso") { cam.yaw = 0.65; cam.pitch = 0.42; }
  else if (name === "front") { cam.yaw = 0.0; cam.pitch = 0.14; }
  else if (name === "side") { cam.yaw = Math.PI * 0.5; cam.pitch = 0.14; }
  else if (name === "top") { cam.yaw = 0.0; cam.pitch = 1.48; }
}
document.querySelectorAll("button[data-view]").forEach(btn => {
  btn.addEventListener("click", () => { setPreset(btn.dataset.view); render(); });
});

btnTheme.addEventListener("click", () => {
  const html = document.documentElement;
  const dark = html.getAttribute("data-theme") === "dark";
  html.setAttribute("data-theme", dark ? "light" : "dark");
  btnTheme.textContent = dark ? "Dark" : "Light";
  render();
});

// Mouse orbit / pan / wheel zoom
let dragMode = null, lastX = 0, lastY = 0;
canvas.addEventListener("mousedown", e => {
  dragMode = e.shiftKey ? "pan" : "orbit";
  lastX = e.clientX; lastY = e.clientY;
});
window.addEventListener("mouseup", () => { dragMode = null; });
window.addEventListener("mousemove", e => {
  if (!dragMode) return;
  const dx = e.clientX - lastX, dy = e.clientY - lastY;
  lastX = e.clientX; lastY = e.clientY;
  if (dragMode === "orbit") {
    cam.yaw -= dx * 0.008;
    cam.pitch = Math.max(-1.45, Math.min(1.52, cam.pitch + dy * 0.008));
  } else {
    const scale = cam.dist * 0.0018;
    const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw);
    cam.target[0] -= (cy * dx) * scale;
    cam.target[2] -= (-sy * dx) * scale;
    cam.target[1] += dy * scale;
  }
  render();
});
canvas.addEventListener("wheel", e => {
  e.preventDefault();
  cam.dist = Math.max(0.05, Math.min(3.0, cam.dist * (1 + e.deltaY * 0.0012)));
  render();
}, { passive: false });

// Playback state
let frameIdx = 0;
let playing = true;
let lastTick = performance.now();
let accum = 0;

function syncSliderRange() {
  const n = DATA.rollouts[curRollout].frames.length;
  frameSlider.max = String(Math.max(0, n - 1));
  if (frameIdx >= n) frameIdx = n - 1;
  frameSlider.value = String(frameIdx);
  updateStageBars();
}

rolloutSelect.addEventListener("change", () => {
  curRollout = Number(rolloutSelect.value);
  syncSliderRange();
  render();
});
chkRefOverlay.addEventListener("change", render);
chkSkeleton.addEventListener("change", render);
chkWire.addEventListener("change", render);
frameSlider.addEventListener("input", () => { frameIdx = Number(frameSlider.value); render(); });
btnPlay.addEventListener("click", () => { playing = !playing; btnPlay.textContent = playing ? "Pause" : "Play"; });
document.getElementById("btnPrev").addEventListener("click", () => {
  playing = false; btnPlay.textContent = "Play";
  const n = DATA.rollouts[curRollout].frames.length;
  frameIdx = (frameIdx - 1 + n) % n; frameSlider.value = String(frameIdx); render();
});
document.getElementById("btnNext").addEventListener("click", () => {
  playing = false; btnPlay.textContent = "Play";
  const n = DATA.rollouts[curRollout].frames.length;
  frameIdx = (frameIdx + 1) % n; frameSlider.value = String(frameIdx); render();
});
window.addEventListener("keydown", e => {
  if (e.code === "Space") { e.preventDefault(); btnPlay.click(); }
  else if (e.code === "ArrowLeft") document.getElementById("btnPrev").click();
  else if (e.code === "ArrowRight") document.getElementById("btnNext").click();
});

// 3D math helpers
function cameraBasis() {
  const cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
  const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw);
  const eye = [
    cam.target[0] + cam.dist * cp * sy,
    cam.target[1] + cam.dist * sp,
    cam.target[2] + cam.dist * cp * cy,
  ];
  // Forward from eye to target
  let fx = cam.target[0] - eye[0], fy = cam.target[1] - eye[1], fz = cam.target[2] - eye[2];
  const fl = Math.hypot(fx, fy, fz) || 1;
  fx /= fl; fy /= fl; fz /= fl;
  // Right = forward x worldUp(0,1,0)
  let rx = -fz, ry = 0, rz = fx;
  const rl = Math.hypot(rx, ry, rz) || 1;
  rx /= rl; rz /= rl;
  // Up = right x forward
  const ux = ry * fz - rz * fy;
  const uy = rz * fx - rx * fz;
  const uz = rx * fy - ry * fx;
  return { eye, f: [fx, fy, fz], r: [rx, ry, rz], u: [ux, uy, uz] };
}

function projectPoint(p, basis, w, h) {
  const dx = p[0] - basis.eye[0], dy = p[1] - basis.eye[1], dz = p[2] - basis.eye[2];
  const z = dx * basis.f[0] + dy * basis.f[1] + dz * basis.f[2];
  const x = dx * basis.r[0] + dy * basis.r[1] + dz * basis.r[2];
  const y = dx * basis.u[0] + dy * basis.u[1] + dz * basis.u[2];
  const focal = (0.5 * h) / Math.tan(0.5 * cam.fov);
  const invZ = focal / Math.max(z, 0.005);
  return [w * 0.5 + x * invZ, h * 0.5 - y * invZ, z];
}

function shadeRGB(base, nx, ny, nz, isFront) {
  // Key light + fill light
  const lx = 0.45, ly = 0.80, lz = 0.38;
  const dot = nx * lx + ny * ly + nz * lz;
  const ndl = isFront ? Math.max(0, dot) : Math.max(0, -dot);
  const hemi = 0.28 + 0.14 * (isFront ? ny : -ny);
  const k = Math.min(1.12, hemi + 0.72 * ndl);
  return [
    Math.max(0, Math.min(255, Math.round(base[0] * k))),
    Math.max(0, Math.min(255, Math.round(base[1] * k))),
    Math.max(0, Math.min(255, Math.round(base[2] * k))),
  ];
}

function roleColor(role) {
  if (role === "table") return [71, 85, 105];
  if (role === "object") return [249, 115, 22];
  if (role === "palm" || role === "wrist") return [100, 116, 139];
  if (role.includes("finger0") || role.includes("fingerL")) return [59, 130, 246];
  if (role.includes("finger1") || role.includes("fingerR")) return [99, 102, 241];
  if (role.includes("finger2")) return [14, 165, 233];
  return [148, 163, 184];
}

function render() {
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  if (canvas.width !== Math.round(rect.width * dpr) || canvas.height !== Math.round(rect.height * dpr)) {
    canvas.width = Math.max(1, Math.round(rect.width * dpr));
    canvas.height = Math.max(1, Math.round(rect.height * dpr));
  }
  const w = canvas.width, h = canvas.height;
  ctx.setTransform(1, 0, 0, 1, 0, 0);

  const st = getComputedStyle(document.documentElement);
  const grad = ctx.createLinearGradient(0, 0, 0, h);
  grad.addColorStop(0, st.getPropertyValue("--canvas-bg-top").trim());
  grad.addColorStop(1, st.getPropertyValue("--canvas-bg-bot").trim());
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, w, h);

  const basis = cameraBasis();
  const rObj = DATA.rollouts[curRollout];
  const fIdx = Math.min(frameIdx, rObj.frames.length - 1);
  const fr = rObj.frames[fIdx];

  // Draw ground reference grid at y = 0.0002
  ctx.strokeStyle = st.getPropertyValue("--grid").trim();
  ctx.lineWidth = Math.max(1, dpr * 0.8);
  const gridHalf = 0.16, gridN = 8;
  ctx.beginPath();
  for (let i = -gridN; i <= gridN; i++) {
    const c = (i / gridN) * gridHalf;
    const p1 = projectPoint([c, 0.0002, -gridHalf], basis, w, h);
    const p2 = projectPoint([c, 0.0002, +gridHalf], basis, w, h);
    ctx.moveTo(p1[0], p1[1]); ctx.lineTo(p2[0], p2[1]);
    const p3 = projectPoint([-gridHalf, 0.0002, c], basis, w, h);
    const p4 = projectPoint([+gridHalf, 0.0002, c], basis, w, h);
    ctx.moveTo(p3[0], p3[1]); ctx.lineTo(p4[0], p4[1]);
  }
  ctx.stroke();

  // Collect all drawable triangles & rods for exact painter's Z-sorting
  const drawList = [];
  const showWire = chkWire.checked;

  function pushMesh(verts, faces, colorFn, doubleSided, alpha, edgeColor) {
    if (!verts || !faces) return;
    const proj = verts.map(v => projectPoint(v, basis, w, h));
    for (let i = 0; i < faces.length; i++) {
      const [a, b, c] = faces[i];
      const pa = proj[a], pb = proj[b], pc = proj[c];
      if (pa[2] < 0.01 || pb[2] < 0.01 || pc[2] < 0.01) continue;
      const va = verts[a], vb = verts[b], vc = verts[c];
      const e1x = vb[0]-va[0], e1y = vb[1]-va[1], e1z = vb[2]-va[2];
      const e2x = vc[0]-va[0], e2y = vc[1]-va[1], e2z = vc[2]-va[2];
      let nx = e1y*e2z - e1z*e2y, ny = e1z*e2x - e1x*e2z, nz = e1x*e2y - e1y*e2x;
      const nl = Math.hypot(nx, ny, nz) || 1;
      nx /= nl; ny /= nl; nz /= nl;
      // Screen-space winding determines front vs back
      const area2 = (pb[0]-pa[0])*(pc[1]-pa[1]) - (pb[1]-pa[1])*(pc[0]-pa[0]);
      const isFront = area2 < 0;
      if (!doubleSided && !isFront) continue;
      const base = colorFn(i, isFront);
      const rgb = shadeRGB(base, nx, ny, nz, isFront);
      drawList.push({
        kind: "tri",
        z: (pa[2] + pb[2] + pc[2]) / 3,
        pa, pb, pc,
        fill: `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${alpha})`,
        stroke: edgeColor || (showWire ? "rgba(15,23,42,0.42)" : null),
      });
    }
  }

  // 1. ABD rigid bodies
  if (DATA.abd && fr.abd_v) {
    const roles = DATA.abd.roles;
    const fbids = DATA.abd.face_body_ids;
    pushMesh(
      fr.abd_v,
      DATA.abd.faces,
      (fi) => roleColor(roles[fbids[fi]] || ""),
      false,
      0.92,
      showWire ? "rgba(15,23,42,0.55)" : "rgba(15,23,42,0.18)"
    );
  }

  // 2. Tet soft silicone fingerpads
  if (DATA.tet && fr.tet_v) {
    const padPalette = [[251, 113, 133], [244, 114, 182], [251, 146, 60]];
    const pids = DATA.tet.face_pad_ids;
    pushMesh(
      fr.tet_v,
      DATA.tet.faces,
      (fi) => padPalette[pids[fi] % padPalette.length],
      false,
      0.96,
      showWire ? "rgba(88,28,45,0.5)" : "rgba(88,28,45,0.14)"
    );
  }

  // 3. Cloth (double-sided with distinct Layer 0 vs Layer 1 front/back colors!)
  if (DATA.cloth && fr.cloth_v) {
    const fl = DATA.cloth.face_layers;
    pushMesh(
      fr.cloth_v,
      DATA.cloth.faces,
      (fi, isFront) => {
        if (fl[fi] === 0) return isFront ? [45, 212, 191] : [20, 184, 166];
        return isFront ? [250, 204, 21] : [192, 132, 252];
      },
      true,
      0.94,
      showWire ? "rgba(15,23,42,0.48)" : "rgba(15,23,42,0.16)"
    );
  }

  // 4. Rod (reserved for US-3)
  if (DATA.rod && fr.rod_v) {
    const proj = fr.rod_v.map(v => projectPoint(v, basis, w, h));
    for (const [a, b] of DATA.rod.edges) {
      const pa = proj[a], pb = proj[b];
      drawList.push({ kind: "seg", z: 0.5*(pa[2]+pb[2]), pa, pb, color: "#a3e635", lw: 3 * dpr });
    }
  }

  // Sort back-to-front
  drawList.sort((a, b) => b.z - a.z);
  for (const item of drawList) {
    if (item.kind === "tri") {
      ctx.beginPath();
      ctx.moveTo(item.pa[0], item.pa[1]);
      ctx.lineTo(item.pb[0], item.pb[1]);
      ctx.lineTo(item.pc[0], item.pc[1]);
      ctx.closePath();
      ctx.fillStyle = item.fill;
      ctx.fill();
      if (item.stroke) {
        ctx.strokeStyle = item.stroke;
        ctx.lineWidth = Math.max(0.6, dpr * 0.65);
        ctx.stroke();
      }
    } else if (item.kind === "seg") {
      ctx.beginPath();
      ctx.moveTo(item.pa[0], item.pa[1]);
      ctx.lineTo(item.pb[0], item.pb[1]);
      ctx.strokeStyle = item.color;
      ctx.lineWidth = item.lw;
      ctx.stroke();
    }
  }

  // 5. F64 Reference Wireframe Overlay (object + cloth + tet silhouette)
  if (chkRefOverlay.checked && refIdx >= 0 && refIdx !== curRollout) {
    const refObj = DATA.rollouts[refIdx];
    const rfr = refObj.frames[Math.min(fIdx, refObj.frames.length - 1)];
    ctx.strokeStyle = "rgba(34, 211, 238, 0.72)";
    ctx.lineWidth = Math.max(1.0, dpr * 1.0);
    ctx.beginPath();
    const drawWire = (verts, faces, filterFn) => {
      if (!verts || !faces) return;
      const proj = verts.map(v => projectPoint(v, basis, w, h));
      for (let i = 0; i < faces.length; i++) {
        if (filterFn && !filterFn(i)) continue;
        const [a, b, c] = faces[i];
        const pa = proj[a], pb = proj[b], pc = proj[c];
        ctx.moveTo(pa[0], pa[1]); ctx.lineTo(pb[0], pb[1]);
        ctx.lineTo(pc[0], pc[1]); ctx.lineTo(pa[0], pa[1]);
      }
    };
    if (DATA.abd && rfr.abd_v) {
      drawWire(rfr.abd_v, DATA.abd.faces, fi => DATA.abd.roles[DATA.abd.face_body_ids[fi]] === "object");
    }
    if (DATA.cloth && rfr.cloth_v) {
      drawWire(rfr.cloth_v, DATA.cloth.faces, fi => DATA.cloth.face_layers[fi] === 1);
    }
    ctx.stroke();
  }

  // 6. Articulated joint hinges & skeleton bones overlay
  if (chkSkeleton.checked && fr.bones && fr.joints) {
    ctx.strokeStyle = "rgba(250, 204, 21, 0.9)";
    ctx.lineWidth = 2.0 * dpr;
    ctx.beginPath();
    for (const [p0, p1] of fr.bones) {
      const a = projectPoint(p0, basis, w, h);
      const b = projectPoint(p1, basis, w, h);
      ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]);
    }
    ctx.stroke();
    ctx.fillStyle = "#facc15";
    for (const pj of fr.joints) {
      const a = projectPoint(pj, basis, w, h);
      ctx.beginPath();
      ctx.arc(a[0], a[1], 3.4 * dpr, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // Update HUD & Telemetry sidebar
  const tel = rObj.telemetry[fIdx] || {};
  frameReadout.textContent = `${fIdx} / ${rObj.frames.length - 1} (${(fIdx * DATA.dt).toFixed(2)}s)`;
  let hud = `<b>${rObj.label}</b> &nbsp; f=${fIdx} (${(fIdx*DATA.dt).toFixed(2)}s)<br/>`;
  if ("obj_lift_mm" in tel) {
    hud += `Object lift: <b>${tel.obj_lift_mm.toFixed(1)} mm</b> | yaw: <b>${tel.obj_yaw_deg.toFixed(1)}&deg;</b> | rot: ${tel.obj_rot_deg.toFixed(1)}&deg;`;
  } else if ("cloth_tracked_y_mm" in tel) {
    hud += `Tab pos: x=<b>${tel.cloth_tracked_x_mm.toFixed(1)}mm</b>, y=<b>${tel.cloth_tracked_y_mm.toFixed(1)}mm</b> | Pad-cloth gap: <b>${(tel.cloth_pad_min_dist_mm ?? -1).toFixed(1)}mm</b>`;
  }
  document.getElementById("hudBadge").innerHTML = hud;

  const kvRows = [
    ["Penetrations", tel.penetrations ?? 0, (tel.penetrations ?? 0) === 0 ? "ok" : "bad"],
    ["Tunneling", tel.tunneling ?? 0, (tel.tunneling ?? 0) === 0 ? "ok" : "bad"],
    ["ABD Ortho RMS", (tel.ortho_err_rms ?? 0).toExponential(2), (tel.ortho_err_rms ?? 0) < 1e-2 ? "ok" : "bad"],
    ["Joint Drift", `${(tel.joint_drift_max_mm ?? 0).toFixed(2)} mm`, (tel.joint_drift_max_mm ?? 0) < 2.0 ? "ok" : "bad"],
    ["Limit Overshoot", `${(tel.joint_limit_overshoot_deg ?? 0).toFixed(2)} deg`, (tel.joint_limit_overshoot_deg ?? 0) < 2.0 ? "ok" : "bad"],
    ["Step Latency", `${(tel.step_wall_ms ?? 0).toFixed(1)} ms`, (tel.step_wall_ms ?? 0) <= 16.6 ? "ok" : ""],
  ];
  document.getElementById("kvGates").innerHTML = kvRows.map(
    ([k, v, cls]) => `<div class="kv-label">${k}</div><div class="kv-val ${cls}">${v}</div>`
  ).join("");

  drawSparklines(rObj, fIdx);
}

function drawSpark(canvasId, seriesList, curIdx) {
  const c = document.getElementById(canvasId);
  const g = c.getContext("2d");
  const W = c.width, H = c.height;
  g.clearRect(0, 0, W, H);
  const padL = 6, padR = 6, padT = 10, padB = 14;
  let ymin = Infinity, ymax = -Infinity, nMax = 1;
  for (const s of seriesList) {
    nMax = Math.max(nMax, s.vals.length);
    for (const v of s.vals) { if (Number.isFinite(v)) { ymin = Math.min(ymin, v); ymax = Math.max(ymax, v); } }
  }
  if (!Number.isFinite(ymin)) { ymin = 0; ymax = 1; }
  if (Math.abs(ymax - ymin) < 1e-9) { ymax = ymin + 1; }
  const sx = i => padL + (i / Math.max(1, nMax - 1)) * (W - padL - padR);
  const sy = v => H - padB - ((v - ymin) / (ymax - ymin)) * (H - padT - padB);

  // Baseline + cursor
  g.strokeStyle = "rgba(148,163,184,0.22)";
  g.lineWidth = 1;
  g.beginPath(); g.moveTo(padL, H - padB); g.lineTo(W - padR, H - padB); g.stroke();
  const cx = sx(curIdx);
  g.strokeStyle = "rgba(248,250,252,0.35)";
  g.beginPath(); g.moveTo(cx, padT); g.lineTo(cx, H - padB); g.stroke();

  for (const s of seriesList) {
    g.strokeStyle = s.color;
    g.lineWidth = 1.7;
    g.beginPath();
    s.vals.forEach((v, i) => {
      const x = sx(i), y = sy(v);
      if (i === 0) g.moveTo(x, y); else g.lineTo(x, y);
    });
    g.stroke();
  }
  g.font = "10px ui-monospace, monospace";
  g.fillStyle = "#94a3b8";
  let lx = padL;
  for (const s of seriesList) {
    const vNow = s.vals[Math.min(curIdx, s.vals.length - 1)] ?? 0;
    const txt = `${s.name}:${Math.abs(vNow) < 1e-2 && vNow !== 0 ? vNow.toExponential(1) : vNow.toFixed(1)}`;
    g.fillStyle = s.color;
    g.fillText(txt, lx, H - 3);
    lx += g.measureText(txt).width + 10;
  }
}

function drawSparklines(rObj, fIdx) {
  const tels = rObj.telemetry;
  if (tels.length > 0 && "obj_lift_mm" in tels[0]) {
    document.getElementById("chart1Title").textContent = "Object Lift (mm) & Yaw (deg)";
    drawSpark("chart1", [
      { name: "lift", color: "#38bdf8", vals: tels.map(t => t.obj_lift_mm ?? 0) },
      { name: "yaw", color: "#f59e0b", vals: tels.map(t => t.obj_yaw_deg ?? 0) },
    ], fIdx);
  } else {
    document.getElementById("chart1Title").textContent = "Cloth Tab Y & Pad Clearance (mm)";
    drawSpark("chart1", [
      { name: "tabY", color: "#facc15", vals: tels.map(t => t.cloth_tracked_y_mm ?? 0) },
      { name: "gap", color: "#34d399", vals: tels.map(t => Math.max(0, t.cloth_pad_min_dist_mm ?? 0)) },
    ], fIdx);
  }
  drawSpark("chart2", [
    { name: "pen", color: "#fb7185", vals: tels.map(t => t.penetrations ?? 0) },
    { name: "lim°", color: "#c084fc", vals: tels.map(t => t.joint_limit_overshoot_deg ?? 0) },
    { name: "ortho*1e3", color: "#38bdf8", vals: tels.map(t => (t.ortho_err_rms ?? 0) * 1000) },
  ], fIdx);
  drawSpark("chart3", [
    { name: "ms", color: "#34d399", vals: tels.map(t => t.step_wall_ms ?? 0) },
  ], fIdx);
}

function updateStageBars() {
  const rObj = DATA.rollouts[curRollout];
  const card = document.getElementById("stageCard");
  const sm = rObj.stage_summary_ms || {};
  const keys = Object.keys(sm);
  if (keys.length === 0) { card.style.display = "none"; return; }
  card.style.display = "block";
  const maxVal = Math.max(1e-3, ...keys.map(k => sm[k]));
  const colors = {
    eval_ipc_ms: "#fb7185",
    eval_non_ipc_ms: "#60a5fa",
    contact_pack_ms: "#f59e0b",
    dat_ms: "#c084fc",
    amg_ms: "#34d399",
    gnn_ms: "#38bdf8",
    secant_ms: "#fb923c",
    line_search_ms: "#facc15",
  };
  document.getElementById("stageBars").innerHTML = keys.map(k => {
    const pct = Math.min(100, (sm[k] / maxVal) * 100);
    return `<div class="stage-row">
      <div class="stage-name">${k.replace("_ms", "")}</div>
      <div class="stage-bar-wrap"><div class="stage-bar" style="width:${pct.toFixed(1)}%;background:${colors[k] || "#38bdf8"}"></div></div>
      <div class="stage-val">${sm[k].toFixed(1)}ms</div>
    </div>`;
  }).join("");
}

syncSliderRange();
render();

function animate(now) {
  const dtSec = Math.min(0.1, (now - lastTick) / 1000);
  lastTick = now;
  if (playing) {
    accum += dtSec * Number(speedSelect.value);
    const stepDt = DATA.dt;
    const n = DATA.rollouts[curRollout].frames.length;
    if (accum >= stepDt && n > 1) {
      const adv = Math.floor(accum / stepDt);
      accum -= adv * stepDt;
      frameIdx = (frameIdx + adv) % n;
      frameSlider.value = String(frameIdx);
      render();
    }
  }
  requestAnimationFrame(animate);
}
requestAnimationFrame(animate);
window.addEventListener("resize", render);
</script>
</body>
</html>
"""


def export_story_html(
    problem: CoupledHOIBenchProblem,
    rollouts: list[RolloutRecord],
    out_path: str | Path,
) -> Path:
    """Export a zero-dependency single-file interactive 3D HTML replay for ``problem``."""
    payload = _extract_scene_visual_payload(problem, rollouts)
    json_str = json.dumps(payload, separators=(",", ":"))
    html = (
        _HTML_TEMPLATE.replace("__TITLE__", problem.manifest.title)
        .replace("__PAYLOAD_JSON__", json_str)
    )
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out


def _summarize_rollout(problem: CoupledHOIBenchProblem, rec: RolloutRecord, ref_rec: RolloutRecord | None) -> dict[str, Any]:
    tels = rec.telemetry
    step_ms = [float(t.get("step_wall_ms", 0.0)) for t in tels[1:]]
    summary: dict[str, Any] = {
        "label": rec.label,
        "frames": len(tels) - 1,
        "exploded": rec.exploded,
        "total_penetrations": int(sum(int(t.get("penetrations", 0)) for t in tels)),
        "total_tunneling": int(sum(int(t.get("tunneling", 0)) for t in tels)),
        "max_ortho_err_rms": float(max((float(t.get("ortho_err_rms", 0.0)) for t in tels), default=0.0)),
        "max_joint_drift_mm": float(max((float(t.get("joint_drift_max_mm", 0.0)) for t in tels), default=0.0)),
        "max_limit_overshoot_deg": float(max((float(t.get("joint_limit_overshoot_deg", 0.0)) for t in tels), default=0.0)),
        "max_inv_tet_frac": float(max((float(t.get("inv_tet_frac", 0.0)) for t in tels), default=0.0)),
        "mean_step_ms": float(sum(step_ms) / max(1, len(step_ms))),
        "p50_step_ms": float(np.median(step_ms)) if step_ms else 0.0,
        "p95_step_ms": float(np.percentile(step_ms, 95)) if step_ms else 0.0,
        "total_wall_s": round(rec.total_wall_s, 3),
        "stage_summary_ms": rec.stage_summary_ms,
    }
    end_tel = tels[-1]
    if "obj_lift_mm" in end_tel:
        summary["end_obj_lift_mm"] = float(end_tel["obj_lift_mm"])
        summary["max_obj_lift_mm"] = float(max(float(t["obj_lift_mm"]) for t in tels))
        summary["end_obj_yaw_deg"] = float(end_tel["obj_yaw_deg"])
        summary["end_obj_rot_deg"] = float(end_tel["obj_rot_deg"])
        if ref_rec is not None and not rec.is_ref and len(ref_rec.telemetry) == len(tels):
            ref_end = ref_rec.telemetry[-1]
            p_err = math.dist(end_tel["obj_pos_m"], ref_end["obj_pos_m"]) * 1000.0
            summary["end_obj_pos_err_vs_ref_mm"] = p_err
            summary["end_obj_yaw_err_vs_ref_deg"] = abs(float(end_tel["obj_yaw_deg"]) - float(ref_end["obj_yaw_deg"]))
    if "cloth_tracked_y_mm" in end_tel:
        summary["max_cloth_tab_y_mm"] = float(max(float(t["cloth_tracked_y_mm"]) for t in tels))
        summary["end_cloth_tab_x_mm"] = float(end_tel["cloth_tracked_x_mm"])
        summary["end_cloth_tab_y_mm"] = float(end_tel["cloth_tracked_y_mm"])
        summary["end_cloth_pad_min_dist_mm"] = float(end_tel.get("cloth_pad_min_dist_mm", -1.0))
        if ref_rec is not None and not rec.is_ref and len(ref_rec.frames_x) == len(rec.frames_x):
            sl_c = problem.system.slices["cloth"].sl
            c_err_mm = float(np.linalg.norm(rec.frames_x[-1][sl_c] - ref_rec.frames_x[-1][sl_c], axis=-1).mean()) * 1000.0
            summary["end_cloth_rms_err_vs_ref_mm"] = c_err_mm
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run & visualize NeDO-HOI User-Story scenes (US-1 / US-2).")
    parser.add_argument(
        "--scene",
        default="all",
        help=f"Scene ID ({', '.join(USER_STORY_SCENE_IDS)}, story_dex_hand_inhand_reorient_neg, or 'all')",
    )
    parser.add_argument(
        "--solvers",
        default="ref,learned_k8,learned_k15",
        help="Comma-separated solver specs: ref, newton_ccd_k8, no_gnn_k15, learned_k8, learned_k15, ...",
    )
    parser.add_argument("--ckpt", default=None, help="NPCO v2 checkpoint path for NPCOv2BenchSolver")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--frames", type=int, default=72)
    parser.add_argument("--ref-max-iter", type=int, default=45)
    parser.add_argument("--ref-dense-dof-limit", type=int, default=1500)
    parser.add_argument("--profile", action="store_true", help="Collect exact per-stage GPU timing breakdown")
    parser.add_argument("--out-dir", default="artifacts/hoi_stories", help="Output directory for HTML & JSON reports")
    args = parser.parse_args(argv)

    scene_ids = (
        list(USER_STORY_SCENE_IDS)
        if args.scene == "all"
        else [s.strip() for s in args.scene.split(",") if s.strip()]
    )
    solver_specs = [s.strip() for s in args.solvers.split(",") if s.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    full_report: dict[str, Any] = {}
    for sid in scene_ids:
        print(f"\n=== Building User-Story Scene: {sid} (device={args.device}, frames={args.frames}) ===")
        prob = build_user_story_scene(sid, device=args.device, num_frames=args.frames)
        print(f"    nodes={prob.num_nodes}, slices={ {k: (v.start, v.stop) for k, v in prob.system.slices.items()} }")

        rollouts: list[RolloutRecord] = []
        ref_rec: RolloutRecord | None = None
        for spec in solver_specs:
            if spec == "ref":
                rec = run_story_rollout(
                    prob,
                    mode="ref",
                    label="f64_ref",
                    num_frames=args.frames,
                    ref_max_iter=args.ref_max_iter,
                    ref_dense_dof_limit=args.ref_dense_dof_limit,
                )
                ref_rec = rec
            elif spec.startswith("learned_k"):
                k_val = int(spec.split("learned_k", 1)[1])
                rec = run_story_rollout(
                    prob,
                    mode="learned",
                    label=spec,
                    ckpt_path=args.ckpt,
                    K=k_val,
                    num_frames=args.frames,
                    profile_stages=args.profile,
                )
            elif spec.startswith("no_gnn_k"):
                k_val = int(spec.split("no_gnn_k", 1)[1])
                rec = run_story_rollout(
                    prob,
                    mode="no_gnn",
                    label=spec,
                    K=k_val,
                    num_frames=args.frames,
                    profile_stages=args.profile,
                )
            elif spec.startswith("newton_ccd_k"):
                k_val = int(spec.split("newton_ccd_k", 1)[1])
                rec = run_story_rollout(
                    prob,
                    mode="newton_ccd",
                    label=spec,
                    K=k_val,
                    num_frames=args.frames,
                    ref_dense_dof_limit=args.ref_dense_dof_limit,
                )
            else:
                raise ValueError(f"Unknown solver spec {spec!r}")
            rollouts.append(rec)

        html_path = export_story_html(prob, rollouts, out_dir / f"{sid}.html")
        summaries = [_summarize_rollout(prob, r, ref_rec) for r in rollouts]
        full_report[sid] = {
            "num_nodes": prob.num_nodes,
            "html_path": str(html_path.resolve()),
            "summaries": summaries,
        }
        print(f"    Exported 3D HTML replay -> {html_path.resolve()}")
        for s in summaries:
            print("   ", json.dumps(s, ensure_ascii=False))

    report_path = out_dir / "story_eval_summary.json"
    report_path.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved summary JSON -> {report_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
