#!/usr/bin/env python3
"""Build & certify an eval-disjoint float64 Newton coupled trajectory cache (NeDO V2).

Generates 60-120 diverse, strictly eval-disjoint float64 Newton-certified training
trajectories across 4 nonlinear manifold regimes:
  1. large_dt_swing   — Large-dt (1/25, 1/30, 1/40) articulated 4-way & 2-way swings (30°-180° rotations)
  2. hetero_extreme   — Extreme heterogeneous (1e5-1e7) beams, plates & membrane-locked sheets
  3. se3_free_spin    — Zero-g free-flight SE(3) spinning coupled bodies (exact P & L conservation)
  4. stiff_suspension — Stiff rod/cable (1e5-1e7) + cloth/rigid suspension swings

Certification contract (enforced on EVERY saved frame):
  - Exact float64 autograd gradient max|g_free| < 1e-6
  - Zero NaNs / Infs, bounded positions (|x| <= 25.0 m)
  - Zero inverted tets (det(F) > 0) and rigid orthogonality preserved
  - Strict zero overlap with ALL 79 eval/holdout scenes in nedo.eval/* & nedo.bench_v2/*
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

from nedo.data.coupled_manifold import (
    BUILDER_ID,
    MANIFOLD_REGIMES,
    TRAIN_SEED_MIN,
    build_manifold_system,
    sample_manifold_spec,
    system_disjointness_signature,
)
from nedo.energy.tet_hessian import tet_deformation_det
from nedo.physics.abd.math import affine_matrices
from nedo.physics.coupled import CoupledSystem, solve_coupled_reference


@torch.no_grad()
def _polish_newton_f64(
    sys_c: CoupledSystem,
    x: torch.Tensor,
    i64: torch.Tensor,
    c64: torch.Tensor,
    *,
    grad_tol: float = 1e-6,
    max_polish: int = 18,
    dense_dof_limit: int = 1200,
) -> tuple[torch.Tensor, float, float]:
    """Polish a float64 solution with exact dense Newton steps until max|g_free| < grad_tol."""
    free_idx = (~sys_c.pinned).nonzero().flatten()
    if free_idx.numel() == 0:
        return x, 0.0, 0.0

    tet_sl = sys_c.slices["tet"].sl if sys_c.tet is not None else None
    tet_tets = sys_c.tet.tets if sys_c.tet is not None else None
    tet_dm64 = sys_c.tet.dm_inv.to(dtype=torch.float64) if sys_c.tet is not None else None
    tet_guard = False
    if tet_sl is not None and tet_tets is not None and tet_dm64 is not None:
        j0 = tet_deformation_det(x[tet_sl], tet_tets, tet_dm64)
        tet_guard = bool((j0 > 0.0).all().item())

    m = int(free_idx.numel()) * 3
    x_cur = x.clone()
    g_max = float("inf")
    dx_max = float("inf")

    for _ in range(max_polish):
        _, g_full, _ = sys_c.eval_f64(x_cur, i64, c64, need_grad=True, need_hess_diag=False)
        assert g_full is not None
        g_free = g_full[free_idx]
        if not bool(torch.isfinite(g_free).all()):
            return x_cur, float("inf"), float("inf")
        g_max = float(g_free.abs().max().item())
        if g_max < grad_tol and dx_max < 1e-6:
            break
        if m > dense_dof_limit:
            break

        e_t, g_flat, h_mat = sys_c.full_hessian_f64(x_cur, i64, c64, free_idx)
        cur_e = float(e_t.item())
        diag_abs = h_mat.diagonal().abs()
        reg_vec = (1e-13 * diag_abs).clamp_min(1e-12)
        h_reg = h_mat.clone()
        h_reg.diagonal().add_(reg_vec)
        chol, info_c = torch.linalg.cholesky_ex(h_reg)
        evals = evecs = proj_g = None
        if int(info_c.item()) == 0:
            dx_flat = -torch.cholesky_solve(g_flat[:, None], chol).squeeze(-1)
        else:
            evals, evecs = torch.linalg.eigh(h_mat)
            floor = max(1e-14 * float(diag_abs.max().item()), 1e-12)
            proj_g = evecs.T @ g_flat
            dx_flat = -(evecs @ (proj_g / evals.abs().clamp_min(floor)))
        dx_max = float(dx_flat.reshape(-1, 3).norm(dim=-1).max().item())
        if g_max < grad_tol and dx_max < 1e-6:
            break

        accepted = False
        for lam in (0.0, 1e-8, 1e-5, 1e-3, 1e-1, 10.0, 1e3):
            if lam == 0.0:
                p_flat = dx_flat
            else:
                if evals is None or evecs is None or proj_g is None:
                    evals, evecs = torch.linalg.eigh(h_mat)
                    proj_g = evecs.T @ g_flat
                floor = max(1e-14 * float(diag_abs.max().item()), 1e-12)
                p_flat = -(evecs @ (proj_g / (evals.abs().clamp_min(floor) + lam)))
            slope = float((g_flat * p_flat).sum().item())
            if slope >= 0.0:
                continue
            p_3d = p_flat.reshape(-1, 3)
            alpha = 1.0
            for _ls in range(24):
                xc = x_cur.clone()
                xc[free_idx] = x_cur[free_idx] + alpha * p_3d
                if tet_guard and tet_sl is not None and tet_tets is not None and tet_dm64 is not None:
                    jc = tet_deformation_det(xc[tet_sl], tet_tets, tet_dm64)
                    if not bool((jc > 0.0).all().item()):
                        alpha *= 0.5
                        continue
                ec = sys_c.energy_f64(xc, i64, c64)
                ec_val = float(ec.item())
                if torch.isfinite(ec) and ec_val <= cur_e + 1e-4 * alpha * slope + 1e-13 * max(abs(cur_e), 1.0):
                    x_cur = xc
                    accepted = True
                    break
                alpha *= 0.5
            if accepted:
                break
        if not accepted:
            break

    # Final exact float64 gradient check
    _, g_final, _ = sys_c.eval_f64(x_cur, i64, c64, need_grad=True, need_hess_diag=False)
    assert g_final is not None
    g_max = float(g_final[free_idx].abs().max().item()) if bool(torch.isfinite(g_final[free_idx]).all()) else float("inf")
    if not math.isfinite(dx_max):
        diag = sys_c.true_newton_dx_f64(x_cur, i64, c64, dense_dof_limit=dense_dof_limit)
        dx_max = float(diag["true_dx_max_m"])
    return x_cur, g_max, dx_max


@torch.no_grad()
def _max_abd_rotation_deg(sys_c: CoupledSystem, x_traj_f64: list[torch.Tensor]) -> float:
    """Measure peak cumulative rigid-body rotation angle (degrees) over a trajectory."""
    if sys_c.abd is None or len(x_traj_f64) < 2:
        return 0.0
    sl = sys_c.slices["abd"].sl
    lengths = sys_c.abd.lengths.to(device=x_traj_f64[0].device, dtype=torch.float64)
    a0 = affine_matrices(x_traj_f64[0][sl], lengths)
    u0, _, vh0 = torch.linalg.svd(a0)
    r0 = u0 @ vh0
    max_deg = 0.0
    for xt in x_traj_f64[1:]:
        at = affine_matrices(xt[sl], lengths)
        ut, _, vht = torch.linalg.svd(at)
        rt = ut @ vht
        rel = rt @ r0.transpose(1, 2)
        tr = rel.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        cos_th = ((tr - 1.0) * 0.5).clamp(-1.0, 1.0)
        deg = float(torch.rad2deg(torch.acos(cos_th)).max().item())
        if deg > max_deg:
            max_deg = deg
    return max_deg


@torch.no_grad()
def _compute_se3_momentum_drift(sys_c: CoupledSystem, x_traj: list[torch.Tensor], v_traj: list[torch.Tensor]) -> tuple[float, float]:
    """Compute exact linear momentum drift & discrete BDF1 Noether angular momentum residual."""
    from nedo.eval.ref_cache import compute_coupled_momenta

    p0, l0, _ = compute_coupled_momenta(sys_c, x_traj[0], v_traj[0])
    p0_n = max(float(p0.norm().item()), 1e-8)
    l0_n = max(float(l0.norm().item()), 1e-8)
    max_dp = 0.0
    max_dl_noether = 0.0
    for t in range(len(x_traj) - 1):
        xt1, vt, vt1 = x_traj[t + 1], v_traj[t], v_traj[t + 1]
        pt1, lt1, _ = compute_coupled_momenta(sys_c, xt1, vt1)
        _, l_inert, _ = compute_coupled_momenta(sys_c, xt1, vt)
        max_dp = max(max_dp, float((pt1 - p0).norm().item()) / p0_n)
        # Exact BDF1 rotational Noether identity: sum x_{t+1} x M(v_{t+1} - v_t) == 0
        max_dl_noether = max(max_dl_noether, float((lt1 - l_inert).norm().item()) / l0_n)
    return max_dp, max_dl_noether


@torch.no_grad()
def certify_scene_trajectory(
    spec: dict[str, Any],
    device: torch.device,
    *,
    frames: int,
    max_iter: int,
    grad_tol: float,
) -> tuple[bool, dict[str, Any] | None, str]:
    """Build scene from spec and certify a float64 Newton trajectory."""
    sys_c = build_manifold_system(spec, device=device)
    pos = sys_c.initial_positions.to(dtype=torch.float64).clone()
    vel = sys_c.initial_velocity.to(dtype=torch.float64).clone()
    pin_targets = pos[sys_c.pinned].clone() if bool(sys_c.pinned.any()) else None

    x_list_f64 = [pos.clone()]
    v_list_f64 = [vel.clone()]
    frame_g_max: list[float] = []
    frame_dx_max: list[float] = []
    frame_iters: list[float] = []
    max_ortho = 0.0

    for f_idx in range(frames):
        inert = pos + sys_c.dt * vel
        if pin_targets is not None:
            inert[sys_c.pinned] = pin_targets
        try:
            x_star, info = solve_coupled_reference(
                sys_c,
                inert,
                inert,
                pos,
                pin_targets=pin_targets,
                max_iter=max_iter,
                dense_dof_limit=1200,
                return_f64=True,
            )
            x_star, g_max, dx_max = _polish_newton_f64(
                sys_c, x_star, inert, pos, grad_tol=grad_tol, max_polish=25, dense_dof_limit=1200,
            )
        except Exception as exc:
            return False, None, f"frame {f_idx} exception: {exc}"

        if not bool(torch.isfinite(x_star).all()):
            return False, None, f"frame {f_idx} non-finite x_star"
        if float(x_star.abs().max().item()) > 25.0:
            return False, None, f"frame {f_idx} unbounded |x|={float(x_star.abs().max().item()):.2f}"
        if not math.isfinite(g_max) or g_max >= grad_tol:
            return False, None, f"frame {f_idx} max|g|={g_max:.3e} >= {grad_tol:.1e}"
        if not math.isfinite(dx_max) or dx_max > 1e-5:
            return False, None, f"frame {f_idx} true_dx={dx_max:.3e} > 1e-5"

        # Check physical validity (zero tet inversion, rigid orthogonality)
        cm = sys_c.coupling_metrics(x_star.float())
        if cm["inv_tet_frac"] > 0.0:
            return False, None, f"frame {f_idx} inverted tet frac={cm['inv_tet_frac']:.3f}"
        if cm["ortho_err_rms"] > 0.05:
            return False, None, f"frame {f_idx} ortho_err_rms={cm['ortho_err_rms']:.4f}"
        max_ortho = max(max_ortho, cm["ortho_err_rms"])

        vel = (x_star - pos) / sys_c.dt
        pos = x_star.detach()
        x_list_f64.append(pos.clone())
        v_list_f64.append(vel.clone())
        frame_g_max.append(g_max)
        frame_dx_max.append(dx_max)
        frame_iters.append(float(info["newton_iters"]))

    rot_deg = _max_abd_rotation_deg(sys_c, x_list_f64)
    p_drift = l_drift = 0.0
    if spec["regime"] == "se3_free_spin":
        p_drift, l_drift = _compute_se3_momentum_drift(sys_c, x_list_f64, v_list_f64)
        if p_drift > 1e-5 or l_drift > 1e-4:
            return False, None, f"SE3 momentum drift P={p_drift:.2e} L_noether={l_drift:.2e}"

    combo, slice_sig = system_disjointness_signature(sys_c)
    payload = {
        "builder": BUILDER_ID,
        "spec": spec,
        "seed": int(spec["seed"]),
        "index": int(spec["index"]),
        "name": sys_c.name,
        "regime": str(spec["regime"]),
        "combination": combo,
        "num_nodes": int(sys_c.num_nodes),
        "slices": dict(slice_sig),
        "dt": float(sys_c.dt),
        "x_traj": torch.stack([t.cpu().float() for t in x_list_f64], dim=0),
        "v_traj": torch.stack([t.cpu().float() for t in v_list_f64], dim=0),
        "cert": {
            "frames": frames,
            "max_g_abs": max(frame_g_max),
            "mean_g_abs": sum(frame_g_max) / len(frame_g_max),
            "max_true_dx_m": max(frame_dx_max),
            "mean_newton_iters": sum(frame_iters) / len(frame_iters),
            "max_ortho_err_rms": max_ortho,
            "max_abd_rot_deg": rot_deg,
            "se3_p_rel_drift": p_drift,
            "se3_l_rel_drift": l_drift,
            "grad_tol": grad_tol,
        },
    }
    return True, payload, "ok"


def audit_live_eval_disjointness(cache_dir: Path) -> dict[str, Any]:
    """Cross-check EVERY cached scene against ALL 79 live scenes in nedo.eval/* & nedo.bench_v2/*."""
    from nedo.bench_v2.manifest import CORE_SCENE_MANIFESTS, HOLDOUT_SCENE_MANIFESTS
    from nedo.eval.abd_benchmarks import build_abd_crucibles
    from nedo.eval.coupled_benchmarks import build_coupled_crucibles
    from nedo.eval.holdout_coupled import build_holdout_coupled_crucibles
    from nedo.eval.rod_benchmarks import build_rod_crucibles
    from nedo.eval.tet_benchmarks import build_tet_crucibles

    dev = torch.device("cpu")
    eval_total_n: set[int] = set()
    eval_sigs: set[tuple[str, tuple[tuple[str, int], ...]]] = set()
    eval_seeds: set[int] = {202601}
    eval_cloth_grids: set[tuple[int, int]] = {
        (12, 12), (10, 12), (12, 10), (14, 10), (10, 10), (8, 8), (8, 14), (11, 11), (7, 7),
    }
    eval_tet_cells: set[tuple[int, int, int]] = {(8, 3, 3), (6, 3, 3), (6, 4, 4), (4, 3, 4), (3, 3, 3)}
    eval_rod_verts: set[int] = set()
    eval_names: set[str] = set()

    for s in build_coupled_crucibles(dev) + build_holdout_coupled_crucibles(dev):
        eval_names.add(s.name)
        eval_total_n.add(s.system.num_nodes)
        eval_sigs.add(system_disjointness_signature(s.system))
        if "rod" in s.system.slices:
            eval_rod_verts.add(s.system.slices["rod"].count)
    for s in build_tet_crucibles(dev):
        eval_names.add(s.name)
        eval_total_n.add(len(s.rest))
        eval_sigs.add(("tet", (("tet", len(s.rest)),)))
    for name, sample, _, _ in build_rod_crucibles(dev):
        eval_names.add(name)
        eval_total_n.add(len(sample.rest))
        eval_rod_verts.add(len(sample.rest))
        eval_sigs.add(("rod", (("rod", len(sample.rest)),)))
    for s in build_abd_crucibles(dev):
        eval_names.add(s.name)
        eval_total_n.add(s.system.num_nodes)
        eval_sigs.add(("abd", (("abd", s.system.num_nodes),)))
    for m in CORE_SCENE_MANIFESTS + HOLDOUT_SCENE_MANIFESTS:
        eval_names.add(m.scene_id)
        eval_seeds.add(int(m.seed))
        mp = m.mesh_params
        if "tet_cells" in mp:
            tc = tuple(int(v) for v in mp["tet_cells"])
            eval_tet_cells.add((tc[0], tc[1], tc[2]))
            nt = (tc[0] + 1) * (tc[1] + 1) * (tc[2] + 1)
            if "abd_extents" in mp and "cloth_nx" in mp:
                nc = int(mp["cloth_nx"]) * int(mp["cloth_ny"])
                nr = int(mp["rod_verts"])
                eval_cloth_grids.add((int(mp["cloth_nx"]), int(mp["cloth_ny"])))
                eval_rod_verts.add(nr)
                eval_total_n.add(4 + nt + nc + nr)
                eval_sigs.add(("4way", (("abd", 4), ("cloth", nc), ("rod", nr), ("tet", nt))))
            elif "abd_extents" in mp:
                eval_total_n.add(4 + nt)
                eval_sigs.add(("abd+tet", (("abd", 4), ("tet", nt))))
            else:
                eval_total_n.add(nt)
                eval_sigs.add(("tet", (("tet", nt),)))
        elif "nx" in mp and "ny" in mp:
            eval_cloth_grids.add((int(mp["nx"]), int(mp["ny"])))
            layers = int(mp.get("layers", 1))
            eval_total_n.add(int(mp["nx"]) * int(mp["ny"]) * layers)
            eval_total_n.add(int(mp["nx"]) * int(mp["ny"]))
        elif "n_verts" in mp:
            eval_rod_verts.add(int(mp["n_verts"]))
            eval_total_n.add(int(mp["n_verts"]))
        elif "n_verts_per_rod" in mp:
            eval_rod_verts.add(int(mp["n_verts_per_rod"]))
            eval_total_n.add(int(mp["n_verts_per_rod"]))
            eval_total_n.add(2 * int(mp["n_verts_per_rod"]))

    paths = sorted(cache_dir.glob("scene_*.pt"))
    if not paths:
        raise FileNotFoundError(f"No scene_*.pt files found in {cache_dir}")

    train_total_n: set[int] = set()
    train_sigs: set[tuple[str, tuple[tuple[str, int], ...]]] = set()
    train_cloth_grids: set[tuple[int, int]] = set()
    train_tet_cells: set[tuple[int, int, int]] = set()
    train_rod_verts: set[int] = set()
    train_seeds: set[int] = set()
    train_dts: set[str] = set()
    by_regime: dict[str, list[dict[str, Any]]] = {r: [] for r in MANIFOLD_REGIMES}

    max_g_all = 0.0
    max_dx_all = 0.0
    total_transitions = 0
    total_states = 0
    nan_count = 0
    overlaps: list[str] = []

    for cp in paths:
        d = torch.load(cp, map_location="cpu", weights_only=False)
        spec = d["spec"]
        xt = d["x_traj"]
        vt = d["v_traj"]
        if not (bool(torch.isfinite(xt).all()) and bool(torch.isfinite(vt).all())):
            nan_count += 1
        n_v = int(d["num_nodes"])
        sig = (str(d["combination"]), tuple(sorted((str(k), int(v)) for k, v in d["slices"].items())))
        seed = int(d["seed"])
        train_total_n.add(n_v)
        train_sigs.add(sig)
        train_seeds.add(seed)
        train_dts.add(f"1/{round(1.0 / float(d['dt']))}")
        if spec.get("cloth_grid") is not None:
            cg = (int(spec["cloth_grid"][0]), int(spec["cloth_grid"][1]))
            train_cloth_grids.add(cg)
            if cg in eval_cloth_grids:
                overlaps.append(f"{cp.name}: cloth_grid {cg} in eval")
        if spec.get("tet_cells") is not None:
            tc = (int(spec["tet_cells"][0]), int(spec["tet_cells"][1]), int(spec["tet_cells"][2]))
            train_tet_cells.add(tc)
            if tc in eval_tet_cells:
                overlaps.append(f"{cp.name}: tet_cells {tc} in eval")
        if spec.get("rod_verts") is not None:
            rv = int(spec["rod_verts"])
            train_rod_verts.add(rv)
            if rv in eval_rod_verts:
                overlaps.append(f"{cp.name}: rod_verts {rv} in eval")
        if n_v in eval_total_n:
            overlaps.append(f"{cp.name}: total_verts {n_v} in eval")
        if sig in eval_sigs:
            overlaps.append(f"{cp.name}: signature {sig} in eval")
        if seed in eval_seeds or seed < TRAIN_SEED_MIN:
            overlaps.append(f"{cp.name}: seed {seed} overlaps eval")
        if d["name"] in eval_names:
            overlaps.append(f"{cp.name}: name {d['name']} in eval")

        cert = d["cert"]
        max_g_all = max(max_g_all, float(cert["max_g_abs"]))
        max_dx_all = max(max_dx_all, float(cert["max_true_dx_m"]))
        total_transitions += int(xt.shape[0]) - 1
        total_states += int(xt.shape[0])
        by_regime[str(d["regime"])].append({
            "file": cp.name,
            "name": d["name"],
            "combination": d["combination"],
            "num_nodes": n_v,
            "dt": float(d["dt"]),
            "frames": int(xt.shape[0]) - 1,
            "max_g_abs": float(cert["max_g_abs"]),
            "max_true_dx_m": float(cert["max_true_dx_m"]),
            "max_abd_rot_deg": float(cert["max_abd_rot_deg"]),
            "se3_p_rel_drift": float(cert["se3_p_rel_drift"]),
            "se3_l_rel_drift": float(cert["se3_l_rel_drift"]),
        })

    if nan_count > 0:
        raise AssertionError(f"Found {nan_count} scenes with NaN/Inf tensors!")
    if overlaps:
        raise AssertionError(f"Eval overlap violations detected ({len(overlaps)}): {overlaps[:10]}")
    if max_g_all >= 1e-6:
        raise AssertionError(f"Certification failure: max|g_free| = {max_g_all:.3e} >= 1e-6")

    regime_summary: dict[str, Any] = {}
    for reg, items in by_regime.items():
        if not items:
            continue
        regime_summary[reg] = {
            "episodes": len(items),
            "transitions": sum(i["frames"] for i in items),
            "max_g_abs": max(i["max_g_abs"] for i in items),
            "max_true_dx_m": max(i["max_true_dx_m"] for i in items),
            "rot_deg_range": [
                min(i["max_abd_rot_deg"] for i in items),
                max(i["max_abd_rot_deg"] for i in items),
            ],
            "vertex_count_range": [
                min(i["num_nodes"] for i in items),
                max(i["num_nodes"] for i in items),
            ],
        }
        if reg == "se3_free_spin":
            regime_summary[reg]["max_se3_p_rel_drift"] = max(i["se3_p_rel_drift"] for i in items)
            regime_summary[reg]["max_se3_l_rel_drift"] = max(i["se3_l_rel_drift"] for i in items)

    summary = {
        "builder": BUILDER_ID,
        "cache_dir": str(cache_dir),
        "num_episodes": len(paths),
        "total_transitions": total_transitions,
        "total_states": total_states,
        "nan_count": nan_count,
        "max_g_abs_all": max_g_all,
        "max_true_dx_m_all": max_dx_all,
        "eval_scenes_checked": len(eval_names),
        "zero_eval_overlap": True,
        "disjointness": {
            "total_verts_overlap": sorted(train_total_n & eval_total_n),
            "signature_overlap_count": len(train_sigs & eval_sigs),
            "cloth_grid_overlap": sorted(train_cloth_grids & eval_cloth_grids),
            "tet_cells_overlap": sorted(train_tet_cells & eval_tet_cells),
            "rod_verts_overlap": sorted(train_rod_verts & eval_rod_verts),
            "seed_overlap": sorted(train_seeds & eval_seeds),
            "train_total_verts": sorted(train_total_n),
            "train_cloth_grids": sorted(train_cloth_grids),
            "train_tet_cells": sorted(train_tet_cells),
            "train_rod_verts": sorted(train_rod_verts),
            "train_seeds": sorted(train_seeds),
            "train_dts": sorted(train_dts),
        },
        "regimes": regime_summary,
    }
    return summary


def _run_worker(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    saved = 0
    for idx in range(args.start_idx, args.end_idx):
        out_path = out_dir / f"scene_{idx:05d}.pt"
        if out_path.exists() and not args.overwrite:
            saved += 1
            continue
        reg = MANIFOLD_REGIMES[idx % len(MANIFOLD_REGIMES)]
        frames = args.frames if reg != "hetero_extreme" else max(8, args.frames - 2)
        ok = False
        payload: dict[str, Any] | None = None
        last_err = ""
        for attempt in range(args.max_attempts):
            spec = sample_manifold_spec(idx, seed=args.seed, regime=reg, attempt=attempt)
            ok, payload, last_err = certify_scene_trajectory(
                spec, device, frames=frames, max_iter=args.max_iter, grad_tol=args.grad_tol,
            )
            if ok and payload is not None:
                break
        if not ok or payload is None:
            raise RuntimeError(
                f"Failed to certify scene idx={idx} regime={reg} after {args.max_attempts} attempts: {last_err}"
            )
        tmp_path = out_dir / f".tmp_scene_{idx:05d}_{os.getpid()}.pt"
        torch.save(payload, tmp_path)
        tmp_path.replace(out_path)
        saved += 1
        cert = payload["cert"]
        print(
            f"[{idx:03d}/{args.end_idx - 1:03d}] {payload['regime']:16s} {payload['combination']:9s} "
            f"N={payload['num_nodes']:3d} dt=1/{round(1/payload['dt']):2d} F={frames:2d} "
            f"max|g|={cert['max_g_abs']:.2e} dx={cert['max_true_dx_m']:.2e} "
            f"rot={cert['max_abd_rot_deg']:5.1f}deg ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )


def main() -> None:
    p = argparse.ArgumentParser(description="Build & certify eval-disjoint float64 Newton coupled ref cache.")
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--count", type=int, default=96, help="Total number of certified trajectories (multiple of 4).")
    p.add_argument("--seed", type=int, default=TRAIN_SEED_MIN, help="Base seed (>= 420000).")
    p.add_argument("--frames", type=int, default=12, help="Frames per swing/spin/suspension trajectory.")
    p.add_argument("--max-iter", type=int, default=80, help="Max Newton iterations per frame.")
    p.add_argument("--grad-tol", type=float, default=1e-6, help="Strict float64 max|g_free| certification threshold.")
    p.add_argument("--max-attempts", type=int, default=12, help="Max resampling attempts if a random draw stalls.")
    p.add_argument("--workers", type=int, default=1, help="Parallel worker processes sharing the assigned GPU.")
    p.add_argument("--start-idx", type=int, default=-1)
    p.add_argument("--end-idx", type=int, default=-1)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--audit-only", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.audit_only:
        summary = audit_live_eval_disjointness(out_dir)
        (out_dir / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2), flush=True)
        return

    if args.start_idx >= 0 and args.end_idx > args.start_idx:
        _run_worker(args)
        return

    t0 = time.perf_counter()
    if args.workers <= 1:
        args.start_idx = 0
        args.end_idx = args.count
        _run_worker(args)
    else:
        procs: list[subprocess.Popen[str]] = []
        chunk = math.ceil(args.count / args.workers)
        for w in range(args.workers):
            s_i = w * chunk
            e_i = min(args.count, (w + 1) * chunk)
            if s_i >= e_i:
                continue
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--out", str(out_dir),
                "--seed", str(args.seed),
                "--frames", str(args.frames),
                "--max-iter", str(args.max_iter),
                "--grad-tol", str(args.grad_tol),
                "--max-attempts", str(args.max_attempts),
                "--start-idx", str(s_i),
                "--end-idx", str(e_i),
            ]
            if args.overwrite:
                cmd.append("--overwrite")
            procs.append(subprocess.Popen(cmd))
        failed = [proc.wait() for proc in procs if proc.wait() != 0]
        if failed:
            raise RuntimeError(f"Worker processes failed with exit codes: {failed}")

    summary = audit_live_eval_disjointness(out_dir)
    summary["wall_seconds"] = round(time.perf_counter() - t0, 2)
    (out_dir / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n[CERTIFIED] {summary['num_episodes']} episodes, {summary['total_transitions']} transitions, "
          f"max|g|={summary['max_g_abs_all']:.2e}, zero_eval_overlap={summary['zero_eval_overlap']}, "
          f"wall={summary['wall_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
