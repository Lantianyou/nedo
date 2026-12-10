"""eval-v2 Visual Verification Pipeline: RRD Exporter + Ref-Ghost Event-Driven Contact Sheets.

Key upgrades over legacy `/tmp/export_v3_vis.py` & `/tmp/render_v3_rrd_views.py`:
1. ZERO learned-model `ref` fallback — strictly uses certified classical `ref` trajectories
   from `ref_cache.py` (coupled) or `solve_newton_pcg` float64 (tet). Stress-only scenes
   without a converged classical ref are labeled `stress_no_explode` with no fake ref.
2. Translucent grey `ref` ghost overlay directly inside every model panel so 10 deg tilt
   or 15% motion lag is immediately unmistakable.
3. Physics-event-driven frame selection (`t_peak_vel`, `t_impact`, `t_max_err`, `t_end`)
   instead of hardcoded frame indices.
4. Structured `vis_manifest.json` binding `eval_version`, `git_sha`, `eval_harness_sha`,
   `ckpt_sha256`, `deploy_K`, panel-to-event mapping, and per-frame key scalars.
5. Blind A/B contact sheet rendering (`Model A` vs `Model B` with `ref` ghost, zero
   checkpoint names on the image) feeding directly into `vlm_veto.py`.
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..checkpoint import load_optimizer
from ..energy.tet_hessian import tet_deformation_det
from ..physics.abd import abd_metrics, box_corner_samples, embed_positions
from ..physics.coupled import CoupledSystem
from .coupled_benchmarks import CoupledCrucibleSpec, build_coupled_crucibles
from .eval_v2 import (
    EVAL_VERSION,
    LearnedCoupledStepper,
    compute_eval_harness_sha,
    evaluate_coupled_scene_v2,
    file_sha256,
    get_git_sha,
)
from .holdout_coupled import build_holdout_coupled_crucibles
from .ref_cache import build_or_load_coupled_ref, compute_coupled_contact_diagnostics
from .vlm_veto import build_blind_ab_assignment, build_vlm_veto_prompt

_BOX_TRIS = np.array(
    [
        [0, 1, 3], [0, 3, 2],
        [4, 6, 7], [4, 7, 5],
        [0, 4, 5], [0, 5, 1],
        [2, 3, 7], [2, 7, 6],
        [0, 2, 6], [0, 6, 4],
        [1, 5, 7], [1, 7, 3],
    ],
    dtype=np.uint32,
)

PALETTE_HEX = [
    "#2986e8",  # blue
    "#26a66b",  # green
    "#f08224",  # orange
    "#9b59b6",  # purple
    "#e74c3c",  # red
    "#16a085",  # teal
]
REF_GHOST_HEX = "#64748b"


def _extract_tet_surface(tets: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    t = tets.detach().cpu().to(torch.int64)
    faces = t[:, [[0, 2, 1], [0, 3, 2], [0, 1, 3], [1, 2, 3]]].reshape(-1, 3)
    _, inv, counts = faces.sort(dim=1).values.unique(dim=0, return_inverse=True, return_counts=True)
    b_faces = faces[counts[inv] == 1]
    surf_verts, remapped = torch.unique(b_faces, return_inverse=True)
    return surf_verts.numpy().astype(np.int64), remapped.reshape(-1, 3).numpy().astype(np.uint32)


def _decompose_rod_strips(edges: torch.Tensor) -> list[np.ndarray]:
    e_np = edges.detach().cpu().numpy().astype(np.int64)
    if len(e_np) == 0:
        return []
    adj: dict[int, list[tuple[int, int]]] = {}
    for eid, (u, v) in enumerate(e_np):
        adj.setdefault(int(u), []).append((int(v), eid))
        adj.setdefault(int(v), []).append((int(u), eid))
    used = [False] * len(e_np)
    strips: list[np.ndarray] = []

    def trace(start: int, nxt: int, first_eid: int) -> np.ndarray:
        used[first_eid] = True
        chain = [start, nxt]
        cur = nxt
        while len(adj.get(cur, [])) == 2:
            cands = [(nb, eid) for nb, eid in adj[cur] if not used[eid]]
            if not cands:
                break
            nb, eid = cands[0]
            used[eid] = True
            chain.append(nb)
            cur = nb
        return np.asarray(chain, dtype=np.int64)

    for v in sorted(adj):
        if len(adj[v]) != 2:
            for nb, eid in adj[v]:
                if not used[eid]:
                    strips.append(trace(v, nb, eid))
    for eid, (u, v) in enumerate(e_np):
        if not used[eid]:
            strips.append(trace(int(u), int(v), eid))
    return strips


def select_physics_event_frames(
    x_ref_traj: np.ndarray,
    model_trajs: dict[str, np.ndarray],
    contact_pen_by_frame: list[float],
    dt: float,
) -> list[dict[str, Any]]:
    """Select physics-event-driven frames: t_peak_vel, t_impact, t_max_err, t_end."""
    t_total = x_ref_traj.shape[0] - 1  # frames 0..t_total
    if t_total <= 1:
        return [{"frame": 0, "event": "t_end"}]

    # 1. t_peak_vel: max RMS velocity in ref
    vels = (x_ref_traj[1:] - x_ref_traj[:-1]) / max(dt, 1e-6)
    vel_rms = np.sqrt(np.mean(vels ** 2, axis=(1, 2)))
    t_peak_vel = int(np.argmax(vel_rms)) + 1

    # 2. t_impact: first frame with contact penetration > 0, else peak acceleration
    impact_frames = [i for i, pen in enumerate(contact_pen_by_frame) if pen > 0.0]
    if impact_frames:
        t_impact = int(impact_frames[0])
    elif len(vels) >= 2:
        acc = vels[1:] - vels[:-1]
        acc_rms = np.sqrt(np.mean(acc ** 2, axis=(1, 2)))
        t_impact = int(np.argmax(acc_rms)) + 1
    else:
        t_impact = max(1, t_total // 2)

    # 3. t_max_err: frame with max position error across compared models
    err_per_frame = np.zeros(t_total + 1, dtype=np.float64)
    for m_traj in model_trajs.values():
        t_len = min(len(m_traj), len(x_ref_traj))
        diff = np.sqrt(np.mean((m_traj[:t_len] - x_ref_traj[:t_len]) ** 2, axis=(1, 2)))
        err_per_frame[:t_len] = np.maximum(err_per_frame[:t_len], diff)
    t_max_err = int(np.argmax(err_per_frame[1:])) + 1 if t_total >= 1 else 0

    # 4. t_end
    t_end = t_total

    raw_events = [
        (t_peak_vel, "t_peak_vel"),
        (t_impact, "t_impact"),
        (t_max_err, "t_max_err"),
        (t_end, "t_end"),
    ]
    # Merge identical frame indices cleanly (e.g. "t_max_err+t_end") and keep chronological order
    merged: dict[int, list[str]] = {}
    for fr, ev in raw_events:
        fr_c = max(0, min(t_total, int(fr)))
        merged.setdefault(fr_c, []).append(ev)
    ordered = [{"frame": fr, "event": "+".join(merged[fr])} for fr in sorted(merged.keys())]
    # Ensure at least 3 distinct frames for visual motion context
    if len(ordered) < 3 and t_total >= 4:
        mid = t_total // 2
        if mid not in merged:
            ordered.append({"frame": mid, "event": "t_mid"})
            ordered.sort(key=lambda d: d["frame"])
    return ordered


def _extract_scene_meshes(sys_c: CoupledSystem, x_t: torch.Tensor) -> dict[str, Any]:
    """Extract triangles (abd, tet, cloth), rod polylines, and ground violations for one state."""
    meshes: list[tuple[str, np.ndarray, np.ndarray]] = []
    rods: list[np.ndarray] = []

    if sys_c.abd is not None:
        sl = sys_c.slices["abd"].sl
        body_ids, local_c = box_corner_samples(sys_c.abd.extents)
        pts = embed_positions(x_t[sl], body_ids, local_c, sys_c.abd.lengths).detach().cpu().numpy().astype(np.float32)
        n_b = sys_c.abd.num_bodies
        tris = np.concatenate([_BOX_TRIS + np.uint32(8 * b) for b in range(n_b)], axis=0)
        meshes.append(("abd", pts, tris))

    if sys_c.tet is not None:
        sl = sys_c.slices["tet"].sl
        s_ids, s_faces = _extract_tet_surface(sys_c.tet.tets)
        xt = x_t[sl].detach().cpu().numpy().astype(np.float32)
        meshes.append(("tet", xt[s_ids], s_faces))

    if sys_c.cloth_model is not None:
        sl = sys_c.slices["cloth"].sl
        xc = x_t[sl].detach().cpu().numpy().astype(np.float32)
        cf = sys_c.cloth_model.faces.detach().cpu().numpy().astype(np.uint32)
        meshes.append(("cloth", xc, cf))

    if sys_c.rod is not None:
        sl = sys_c.slices["rod"].sl
        xr = x_t[sl].detach().cpu().numpy().astype(np.float32)
        for strip in _decompose_rod_strips(sys_c.rod.edges):
            rods.append(xr[strip])

    # Violation points
    viol_pts = np.zeros((0, 3), dtype=np.float32)
    vparts: list[np.ndarray] = []
    if sys_c.abd is not None and sys_c.abd.ground_k > 0.0 and sys_c.abd.contact_body_ids.numel() > 0:
        pts = embed_positions(x_t[sys_c.slices["abd"].sl], sys_c.abd.contact_body_ids, sys_c.abd.contact_local, sys_c.abd.lengths)
        gap = (pts[:, 1] - float(sys_c.abd.ground_y)) - float(sys_c.abd.ground_radius)
        if bool((gap <= 0.0).any()):
            vparts.append(pts[gap <= 0.0].detach().cpu().numpy().astype(np.float32))
    if sys_c.tet is not None and sys_c.tet.has_ground and sys_c.tet.ground_k > 0.0:
        xt = x_t[sys_c.slices["tet"].sl]
        gap = (xt[:, 1] - float(sys_c.tet.ground_y)) - float(sys_c.tet.ground_radius)
        if bool((gap <= 0.0).any()):
            vparts.append(xt[gap <= 0.0].detach().cpu().numpy().astype(np.float32))
    if sys_c.cloth_model is not None and sys_c.cloth_ground_y is not None and sys_c.cloth_ground_k > 0.0:
        xc = x_t[sys_c.slices["cloth"].sl]
        gap = (xc[:, 1] - float(sys_c.cloth_ground_y)) - 0.002
        if bool((gap <= 0.0).any()):
            vparts.append(xc[gap <= 0.0].detach().cpu().numpy().astype(np.float32))
    if vparts:
        viol_pts = np.concatenate(vparts, axis=0)

    return {"meshes": meshes, "rods": rods, "viol_pts": viol_pts}


def _export_coupled_rrd(
    rrd_path: Path,
    sys_c: CoupledSystem,
    x_ref_traj: torch.Tensor,
    model_trajs: dict[str, torch.Tensor],
    per_frame_curves: dict[str, dict[str, list[float]]],
    x_spacing: float,
) -> None:
    """Export certified ref + models into an interactive `.rrd` archive."""
    rr: Any = importlib.import_module("rerun")

    rrd_path.parent.mkdir(parents=True, exist_ok=True)
    rec = rr.RecordingStream(f"nedo_eval_v2_{sys_c.name}")
    rec.save(str(rrd_path))

    all_names = ["ref", *model_trajs.keys()]
    has_ground = bool(
        (sys_c.abd is not None and sys_c.abd.ground_k > 0.0)
        or (sys_c.tet is not None and sys_c.tet.has_ground)
        or (sys_c.cloth_model is not None and sys_c.cloth_ground_k > 0.0)
    )
    if has_ground:
        gx_min = -1.0
        gx_max = x_spacing * len(all_names) + 1.0
        gv = np.array([[gx_min, 0.0, -1.5], [gx_max, 0.0, -1.5], [gx_max, 0.0, 1.5], [gx_min, 0.0, 1.5]], dtype=np.float32)
        gf = np.array([[0, 2, 1], [0, 3, 2]], dtype=np.uint32)
        rec.log("world/ground", rr.Mesh3D(vertex_positions=gv, triangle_indices=gf, albedo_factor=[200, 210, 220, 180]), static=True)

    # Log frame-by-frame geometry & scalar curves
    t_len = len(x_ref_traj)
    for f in range(t_len):
        rec.set_time("frame", sequence=f)
        for idx, m_name in enumerate(all_names):
            traj = x_ref_traj if m_name == "ref" else model_trajs[m_name]
            if f >= len(traj):
                continue
            x_off = np.array([idx * x_spacing, 0.0, 0.0], dtype=np.float32)
            geom = _extract_scene_meshes(sys_c, traj[f].to(sys_c.device))
            for fam, verts, tris in geom["meshes"]:
                rec.log(
                    f"world/{m_name}/{fam}",
                    rr.Mesh3D(vertex_positions=verts + x_off, triangle_indices=tris),
                )
            if geom["rods"]:
                rec.log(
                    f"world/{m_name}/rod",
                    rr.LineStrips3D([r + x_off for r in geom["rods"]], radii=0.002),
                )
            if len(geom["viol_pts"]) > 0:
                rec.log(
                    f"world/{m_name}/contact_violations",
                    rr.Points3D(geom["viol_pts"] + x_off, colors=[[255, 30, 30, 220]]),
                )
        for m_key, by_m in per_frame_curves.items():
            for m_name, vals in by_m.items():
                if f < len(vals) and math.isfinite(vals[f]):
                    rec.log(f"metrics/{m_key}/{m_name}", rr.Scalars(vals[f]))


def _render_contact_sheet_png(
    out_png: Path,
    sys_c: CoupledSystem,
    x_ref_traj: torch.Tensor,
    model_trajs: dict[str, torch.Tensor],
    model_labels: dict[str, str],
    event_frames: list[dict[str, Any]],
    per_frame_curves: dict[str, dict[str, list[float]]],
    *,
    show_ref_column: bool = True,
    overlay_ref_ghost: bool = True,
    cam_dir: tuple[float, float, float] = (0.18, 0.28, 1.0),
) -> None:
    """Render upgraded multi-panel contact sheet with translucent grey `ref` ghost overlay + curves."""
    matplotlib: Any = importlib.import_module("matplotlib")
    matplotlib.use("Agg")
    plt: Any = importlib.import_module("matplotlib.pyplot")
    pv: Any = importlib.import_module("pyvista")
    image_mod: Any = importlib.import_module("PIL.Image")

    pv.OFF_SCREEN = True

    def _make_poly(verts: np.ndarray, faces: np.ndarray) -> pv.PolyData:
        cells = np.column_stack([np.full(len(faces), 3, dtype=np.int64), faces]).ravel()
        mesh = pv.PolyData(verts, cells)
        mesh.compute_normals(cell_normals=False, consistent_normals=False, inplace=True)
        return mesh

    cols = (["ref"] if show_ref_column else []) + list(model_trajs.keys())
    col_colors: dict[str, str] = {"ref": REF_GHOST_HEX}
    for i, m in enumerate(model_trajs.keys()):
        col_colors[m] = PALETTE_HEX[i % len(PALETTE_HEX)]

    # Compute scene span for clean column spacing
    ref_np = x_ref_traj.cpu().numpy()
    span_x = float(ref_np[:, :, 0].max() - ref_np[:, :, 0].min())
    x_spacing = max(span_x * 1.45, 0.65)

    # Compute overall bounds across selected frames & columns
    pts_all = []
    for ev in event_frames:
        f = int(ev["frame"])
        for c_idx, m_name in enumerate(cols):
            traj = x_ref_traj if m_name == "ref" else model_trajs[m_name]
            ff = min(f, len(traj) - 1)
            pts_all.append(traj[ff].cpu().numpy() + np.array([c_idx * x_spacing, 0.0, 0.0], dtype=np.float32))
    stacked = np.concatenate(pts_all, axis=0)
    bmin, bmax = stacked.min(axis=0), stacked.max(axis=0)

    has_ground = bool(
        (sys_c.abd is not None and sys_c.abd.ground_k > 0.0)
        or (sys_c.tet is not None and sys_c.tet.has_ground)
        or (sys_c.cloth_model is not None and sys_c.cloth_ground_k > 0.0)
    )

    panels: list[np.ndarray] = []
    win_w, win_h = 1800, 460
    for ev in event_frames:
        f = int(ev["frame"])
        pl = pv.Plotter(off_screen=True, window_size=(win_w, win_h))
        pl.set_background("#f7f8fa")

        if has_ground:
            gv = np.array(
                [[bmin[0] - 0.4, 0.0, bmin[2] - 0.5], [bmax[0] + 0.4, 0.0, bmin[2] - 0.5],
                 [bmax[0] + 0.4, 0.0, bmax[2] + 0.5], [bmin[0] - 0.4, 0.0, bmax[2] + 0.5]],
                dtype=np.float32,
            )
            gf = np.array([[0, 2, 1], [0, 3, 2]], dtype=np.int64)
            pl.add_mesh(_make_poly(gv, gf), color="#cfd6df", opacity=0.6, show_edges=False, ambient=0.45)

        ref_geom = _extract_scene_meshes(sys_c, x_ref_traj[min(f, len(x_ref_traj) - 1)].to(sys_c.device))

        lbl_pts = []
        lbl_txt = []
        for c_idx, m_name in enumerate(cols):
            x_off = np.array([c_idx * x_spacing, 0.0, 0.0], dtype=np.float32)
            traj = x_ref_traj if m_name == "ref" else model_trajs[m_name]
            ff = min(f, len(traj) - 1)
            geom = ref_geom if m_name == "ref" else _extract_scene_meshes(sys_c, traj[ff].to(sys_c.device))

            # Translucent grey `ref` ghost overlay directly inside each model panel!
            if overlay_ref_ghost and m_name != "ref":
                for _fam, rv, rt in ref_geom["meshes"]:
                    if len(rv) == 0:
                        continue
                    g_poly = _make_poly(rv + x_off, rt)
                    pl.add_mesh(
                        g_poly,
                        color="#94a3b8",
                        opacity=0.22,
                        show_edges=True,
                        edge_color="#475569",
                        line_width=1.0,
                        ambient=0.5,
                    )
                for r_strip in ref_geom["rods"]:
                    if len(r_strip) >= 2:
                        line = pv.lines_from_points(r_strip + x_off)
                        pl.add_mesh(line.tube(radius=0.0025, n_sides=6), color="#64748b", opacity=0.35)

            # Main model geometry
            c_hex = col_colors[m_name]
            for fam, verts, tris in geom["meshes"]:
                if len(verts) == 0:
                    continue
                poly = _make_poly(verts, tris)
                poly.points += x_off
                if fam == "abd":
                    pl.add_mesh(poly, color=c_hex, opacity=0.48, show_edges=True, edge_color="#1f2937", line_width=1.4, ambient=0.4)
                else:
                    pl.add_mesh(poly, color=c_hex, opacity=0.95, show_edges=(len(tris) < 3000), edge_color="#1f2937", line_width=0.5, ambient=0.35, specular=0.2)

            for r_strip in geom["rods"]:
                if len(r_strip) >= 2:
                    line = pv.lines_from_points(r_strip + x_off)
                    pl.add_mesh(line.tube(radius=0.0045, n_sides=8), color=c_hex, ambient=0.35, specular=0.25)

            if len(geom["viol_pts"]) > 0:
                pl.add_mesh(pv.PolyData(geom["viol_pts"] + x_off), color="#ff1e1e", point_size=5.0, render_points_as_spheres=True, opacity=0.9)

            col_center_x = 0.5 * (ref_np[0, :, 0].min() + ref_np[0, :, 0].max()) + c_idx * x_spacing
            lbl_pts.append([col_center_x, bmax[1] + max(0.05, 0.09 * float(bmax[1] - bmin[1])), 0.0])
            lbl_txt.append(model_labels.get(m_name, m_name))

        center = 0.5 * (bmin + bmax)
        ext = bmax - bmin
        d_vec = np.asarray(cam_dir, dtype=np.float64)
        d_vec /= max(np.linalg.norm(d_vec), 1e-8)
        dist = max(float(ext[0]) * 0.9, float(ext[1]) * 2.2, float(ext[2]) * 2.2, 0.7)
        pl.camera_position = [center + d_vec * dist, center, (0.0, 1.0, 0.0)]
        pl.enable_parallel_projection()
        aspect = win_w / float(win_h)
        pl.camera.parallel_scale = max(float(ext[1]) * 0.72, (float(ext[0]) * 0.62) / aspect, 0.16) / 1.12
        pl.reset_camera_clipping_range()

        if lbl_pts:
            pl.add_point_labels(
                np.asarray(lbl_pts, dtype=np.float32),
                lbl_txt,
                font_size=14,
                bold=True,
                text_color="#111827",
                shape_color="#ffffff",
                shape_opacity=0.88,
                point_size=0,
                always_visible=True,
            )
        ghost_note = " | grey wireframe = certified ref ghost" if overlay_ref_ghost else ""
        pl.add_text(f"{sys_c.name} | frame {f}/{len(x_ref_traj) - 1} [{ev['event']}]{ghost_note}", position="upper_left", font_size=12, color="#111827")
        pl.render()
        panels.append(np.ascontiguousarray(pl.screenshot(return_img=True)[:, :, :3]))
        pl.close()

    # Synchronized metric curves strip (disp_ratio, pos_nrmse, min(det F) / abd_ortho, max_pen_mm)
    curve_specs = [
        ("disp_ratio", "disp_ratio vs ref", False),
        ("pos_nrmse_frame", "per-frame pos_nrmse", False),
        ("min_det_F", "Tet min(det F)", False),
        ("abd_ortho_rms", "ABD ||A^T A - I||_F", True),
        ("max_pen_mm", "Max penetration (mm)", False),
    ]
    active = [(k, lbl, logy) for k, lbl, logy in curve_specs if k in per_frame_curves and any(per_frame_curves[k].values())][:4]
    if active:
        dpi = 100
        fig, axes = plt.subplots(1, len(active), figsize=(win_w / dpi, 3.4), dpi=dpi)
        if len(active) == 1:
            axes = [axes]
        ev_frames_set = [int(ev["frame"]) for ev in event_frames]
        for ax, (ck, clbl, use_log) in zip(axes, active):
            for m_name in cols:
                ys = per_frame_curves[ck].get(m_name, [])
                if not ys:
                    continue
                xs = list(range(len(ys)))
                ax.plot(xs, ys, label=model_labels.get(m_name, m_name), color=col_colors[m_name], linestyle="--" if m_name == "ref" else "-", linewidth=2.0)
            for ef in ev_frames_set:
                ax.axvline(ef, color="#9ca3af", linestyle=":", linewidth=1.0)
            if ck == "disp_ratio":
                ax.axhline(1.0, color="#64748b", linestyle=":", linewidth=1.0)
            if ck == "min_det_F":
                ax.axhline(0.0, color="#ef4444", linestyle=":", linewidth=1.2)
            if use_log:
                vals_pos = [v for m in cols for v in per_frame_curves[ck].get(m, []) if math.isfinite(v) and v > 0]
                if vals_pos:
                    ax.set_yscale("log")
            ax.set_title(clbl, fontsize=11, fontweight="bold")
            ax.set_xlabel("frame", fontsize=9)
            ax.grid(True, alpha=0.3)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=min(5, len(cols)), fontsize=10, frameon=True, bbox_to_anchor=(0.5, 0.99))
        fig.tight_layout(rect=(0.0, 0.02, 1.0, 0.87))
        fig.canvas.draw()
        panels.append(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
        plt.close(fig)

    pad = 8
    w = max(im.shape[1] for im in panels)
    h_tot = sum(im.shape[0] for im in panels) + pad * (len(panels) - 1)
    canvas = image_mod.new("RGB", (w, h_tot), (240, 242, 245))
    y = 0
    for im in panels:
        pil = image_mod.fromarray(im)
        canvas.paste(pil, ((w - pil.width) // 2, y))
        y += pil.height + pad
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)


def _compute_per_frame_curves(
    sys_c: CoupledSystem,
    x_ref_traj: torch.Tensor,
    trajs: dict[str, torch.Tensor],
) -> tuple[dict[str, dict[str, list[float]]], list[float]]:
    x0 = x_ref_traj[0].to(sys_c.device)
    free = ~sys_c.pinned
    curves: dict[str, dict[str, list[float]]] = {
        "disp_ratio": {},
        "pos_nrmse_frame": {},
        "min_det_F": {},
        "abd_ortho_rms": {},
        "max_pen_mm": {},
    }
    ref_pen_by_frame: list[float] = []
    t_len = len(x_ref_traj)

    for m_name, traj in [("ref", x_ref_traj), *trajs.items()]:
        d_rat, nrmse_f, det_f, ortho_f, pen_f = [], [], [], [], []
        for f in range(min(t_len, len(traj))):
            xt = traj[f].to(sys_c.device)
            xr = x_ref_traj[f].to(sys_c.device)
            ref_d = float((xr[free] - x0[free]).square().mean().sqrt().item()) if bool(free.any()) else 0.0
            mod_d = float((xt[free] - x0[free]).square().mean().sqrt().item()) if bool(free.any()) else 0.0
            d_rat.append(mod_d / ref_d if ref_d > 1e-3 else 1.0)
            err = float((xt[free] - xr[free]).square().mean().sqrt().item()) if bool(free.any()) else 0.0
            nrmse_f.append(err / max(ref_d, 1e-3))
            if sys_c.tet is not None:
                j = tet_deformation_det(xt[sys_c.slices["tet"].sl], sys_c.tet.tets, sys_c.tet.dm_inv)
                det_f.append(float(j.min().item()))
            if sys_c.abd is not None:
                am = abd_metrics(xt[sys_c.slices["abd"].sl], sys_c.abd.lengths, sys_c.abd.joints)
                ortho_f.append(float(am["ortho_err_rms"]))
            cd = compute_coupled_contact_diagnostics(sys_c, xt)
            pen_f.append(float(cd["max_penetration_mm"]))
            if m_name == "ref":
                ref_pen_by_frame.append(float(cd["max_penetration_mm"]))
        curves["disp_ratio"][m_name] = d_rat
        curves["pos_nrmse_frame"][m_name] = nrmse_f
        if det_f:
            curves["min_det_F"][m_name] = det_f
        if ortho_f:
            curves["abd_ortho_rms"][m_name] = ortho_f
        if any(p > 0.0 for p in pen_f):
            curves["max_pen_mm"][m_name] = pen_f
    return curves, ref_pen_by_frame


def render_coupled_vis_bundle(
    scene_name: str,
    model_specs: list[tuple[str, str, int]],  # (model_name, ckpt_path, deploy_K)
    ref_cache_dir: Path,
    out_dir: Path,
    device: torch.device,
    *,
    export_rrd: bool = True,
    blind_ab_pair: tuple[str, str] | None = None,
) -> dict[str, Any]:
    """Roll out models at exact `deploy_K`, export `.rrd`, render ref-ghost sheet + `vis_manifest.json`."""
    all_specs: dict[str, CoupledCrucibleSpec] = {s.name: s for s in build_coupled_crucibles(device)}
    all_specs.update({s.name: s for s in build_holdout_coupled_crucibles(device)})
    if scene_name not in all_specs:
        raise ValueError(f"Unknown coupled scene {scene_name!r}")
    spec = all_specs[scene_name]
    sys_c = spec.system
    ref_payload = build_or_load_coupled_ref(sys_c, spec.frames, ref_cache_dir)
    x_ref_traj = ref_payload["x_traj"]

    model_trajs: dict[str, torch.Tensor] = {}
    model_meta: dict[str, dict[str, Any]] = {}
    model_labels: dict[str, str] = {"ref": "certified ref"}

    for m_name, ckpt_path, deploy_K in model_specs:
        net = load_optimizer(ckpt_path, device)
        stepper = LearnedCoupledStepper(net, device)
        res = evaluate_coupled_scene_v2(
            m_name, stepper, spec, ref_payload, device,
            deploy_K=deploy_K, step_ref_max_iter=0, record_traj=True,
        )
        assert res.x_traj is not None
        model_trajs[m_name] = res.x_traj
        model_labels[m_name] = f"{m_name} (K={deploy_K})"
        model_meta[m_name] = {
            "ckpt": str(ckpt_path),
            "ckpt_sha256": file_sha256(Path(ckpt_path)),
            "deploy_K": int(deploy_K),
            "scene_metrics": res.row,
        }

    curves, ref_pen = _compute_per_frame_curves(sys_c, x_ref_traj, model_trajs)
    event_frames = select_physics_event_frames(
        x_ref_traj.numpy(), {k: v.numpy() for k, v in model_trajs.items()}, ref_pen, sys_c.dt,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    rrd_path = out_dir / f"{scene_name}.rrd"
    if export_rrd:
        span_x = float(x_ref_traj[:, :, 0].max().item() - x_ref_traj[:, :, 0].min().item())
        _export_coupled_rrd(rrd_path, sys_c, x_ref_traj, model_trajs, curves, max(span_x * 1.45, 0.65))

    sheet_png = out_dir / f"{scene_name}_sheet.png"
    _render_contact_sheet_png(
        sheet_png, sys_c, x_ref_traj, model_trajs, model_labels, event_frames, curves,
        show_ref_column=True, overlay_ref_ghost=True,
    )

    # Structured per-panel key scalars bound into vis_manifest.json
    panel_entries = []
    for ev in event_frames:
        f = int(ev["frame"])
        scalars_at_f: dict[str, dict[str, float]] = {}
        for m_name in model_trajs:
            s_m: dict[str, float] = {}
            for ck in ("disp_ratio", "pos_nrmse_frame", "min_det_F", "abd_ortho_rms", "max_pen_mm"):
                vals = curves.get(ck, {}).get(m_name, [])
                if f < len(vals):
                    s_m[ck] = float(vals[f])
            scalars_at_f[m_name] = s_m
        panel_entries.append({"frame": f, "event": ev["event"], "scalars": scalars_at_f})

    manifest: dict[str, Any] = {
        "eval_version": EVAL_VERSION,
        "git_sha": get_git_sha(),
        "eval_harness_sha": compute_eval_harness_sha(),
        "scene": scene_name,
        "ref_certificate": ref_payload["certificate"],
        "rrd_path": str(rrd_path) if export_rrd else None,
        "sheet_png": str(sheet_png),
        "models": model_meta,
        "panels": panel_entries,
    }

    # Optional Blind A/B contact sheet for VLM veto / human blind review
    if blind_ab_pair is not None:
        par_name, cand_name = blind_ab_pair
        if par_name in model_trajs and cand_name in model_trajs:
            blind_key = build_blind_ab_assignment(par_name, cand_name, seed_salt=scene_name)
            ab_trajs = {
                "Model A": model_trajs[blind_key["A"]["model"]],
                "Model B": model_trajs[blind_key["B"]["model"]],
            }
            ab_labels = {"Model A": "Model A (+ref ghost)", "Model B": "Model B (+ref ghost)"}
            ab_curves: dict[str, dict[str, list[float]]] = {}
            for ck, by_m in curves.items():
                ab_curves[ck] = {}
                if "ref" in by_m:
                    ab_curves[ck]["ref"] = by_m["ref"]
                if blind_key["A"]["model"] in by_m:
                    ab_curves[ck]["Model A"] = by_m[blind_key["A"]["model"]]
                if blind_key["B"]["model"] in by_m:
                    ab_curves[ck]["Model B"] = by_m[blind_key["B"]["model"]]
            ab_png = out_dir / f"{scene_name}_blind_AB.png"
            _render_contact_sheet_png(
                ab_png, sys_c, x_ref_traj, ab_trajs, ab_labels, event_frames, ab_curves,
                show_ref_column=False, overlay_ref_ghost=True,
            )
            key_path = out_dir / f"{scene_name}_blind_key.json"
            key_path.write_text(json.dumps(blind_key, indent=2) + "\n", encoding="utf-8")
            prompt_path = out_dir / f"{scene_name}_vlm_veto_prompt.txt"
            prompt_path.write_text(build_vlm_veto_prompt(scene_name, panel_entries), encoding="utf-8")
            manifest["blind_ab"] = {
                "image": str(ab_png),
                "blind_key_path": str(key_path),
                "prompt_path": str(prompt_path),
            }

    manifest_path = out_dir / f"{scene_name}_vis_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description="Export RRD & render eval-v2 ref-ghost contact sheets + vis_manifest.json.")
    p.add_argument("--scenes", type=str, required=True, help="Comma-separated coupled scene names.")
    p.add_argument(
        "--models",
        type=str,
        required=True,
        help="Comma-separated `name:ckpt_path:deploy_K` specs.",
    )
    p.add_argument("--ref-cache", type=str, required=True)
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--no-rrd", action="store_true")
    p.add_argument("--blind-pair", type=str, default=None, help="Optional `parent:candidate` for blind A/B sheet.")
    p.add_argument("--device", type=str, default="cuda")
    args = p.parse_args()

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model_specs: list[tuple[str, str, int]] = []
    for item in args.models.split(","):
        name, path, k_str = item.split(":", 2)
        model_specs.append((name.strip(), path.strip(), int(k_str)))

    blind_pair = tuple(args.blind_pair.split(":", 1)) if args.blind_pair else None
    all_manifests = []
    for sc in [s.strip() for s in args.scenes.split(",") if s.strip()]:
        m = render_coupled_vis_bundle(
            sc,
            model_specs,
            Path(args.ref_cache),
            Path(args.out),
            dev,
            export_rrd=not args.no_rrd,
            blind_ab_pair=blind_pair,  # type: ignore[arg-type]
        )
        all_manifests.append(m)
        print(f"[vis_v2] Rendered {sc} -> {m['sheet_png']}", flush=True)

    (Path(args.out) / "vis_manifest.json").write_text(json.dumps(all_manifests, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
