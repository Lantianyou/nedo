"""Rung 0 Micro-Crucible: Ground-truth Newton-PCG & 5-layer diagnostic baseline audit.

Outputs structured JSONL and CSV artifacts (no plotting code):
  - <out>/newton_truth.pt         : Ground-truth E*, deflection, trajectory per tet crucible
  - <out>/summary.jsonl & .csv    : One record per (model, scene, K) with 5-layer diagnostics
  - <out>/iter_profiles.jsonl     : Per-iteration convergence & zig-zag trajectories (View 1 & 2)
  - <out>/stiffness_buckets.csv   : 10-bucket stiffness-stratified drop & saturation (View 3)
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from examples.scenes import _cuboid_tets
from nedo.config import Config, Material, NetworkConfig, PhysicsConfig, SolverConfig, TetMaterial, load_checkpoint
from nedo.energy.tet_hessian import HeterogeneousTetSystem, solve_newton_pcg, solve_sym3x3, tet_deformation_det
from nedo.model import ModelBuilder, TetModelBuilder
from experiments.foundation._compat import (
    MeshGraph,
    OptimizerModule as LearnedOptimizer,
    build_foundation_graph,
    eval_node_features,
    load_foundation_network,
)
from nedo.solver.solver import Solver
from nedo.state import Control, History, State


def _lame(young: float, nu: float, shift: bool = True) -> tuple[float, float]:
    mu = young / (2.0 * (1.0 + nu))
    lam = young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    return mu, (lam + mu if shift else lam)


def _unique_tet_edges(tets: torch.Tensor) -> torch.Tensor:
    pairs = torch.cat([tets[:, [i, j]] for i in range(4) for j in range(i + 1, 4)], dim=0)
    return pairs.sort(dim=1).values.unique(dim=0)


@dataclass
class TetCrucibleSpec:
    name: str
    family: str
    rest: torch.Tensor
    initial_positions: torch.Tensor
    tets: torch.Tensor
    pinned: torch.Tensor
    tet_mu: torch.Tensor
    tet_lam: torch.Tensor
    tet_density: torch.Tensor
    dt: float
    frames: int
    K: int
    gravity: float = 9.81
    has_ground: bool = False
    ground_y: float = 0.0
    tip_mask: torch.Tensor | None = None
    tip_axis: int = 1
    poisson_ratio: float = 0.4
    stiffness_ratio: float = 1.0
    mass_ratio: float = 1.0


def build_tet_crucibles(device: torch.device) -> list[TetCrucibleSpec]:
    specs: list[TetCrucibleSpec] = []

    def add_cantilever(name: str, nx: int, ny: int, nz: int, cell: float, young: float, nu: float, dt: float, frames: int, K: int):
        rest_np, tets_np = _cuboid_tets(nx, ny, nz, cell)
        rest = torch.as_tensor(rest_np, dtype=torch.float32, device=device)
        tets = torch.as_tensor(tets_np, dtype=torch.int64, device=device)
        pinned = rest[:, 0] < 1e-6
        tip_mask = rest[:, 0] > (nx * cell - 1e-5)
        m = len(tets)
        mu, lam = _lame(young, nu)
        specs.append(TetCrucibleSpec(
            name=name,
            family="tet_locking",
            rest=rest,
            initial_positions=rest.clone(),
            tets=tets,
            pinned=pinned,
            tet_mu=torch.full((m,), mu, device=device),
            tet_lam=torch.full((m,), lam, device=device),
            tet_density=torch.full((m,), 1000.0, device=device),
            dt=dt,
            frames=frames,
            K=K,
            tip_mask=tip_mask,
            poisson_ratio=nu,
        ))

    # Group A: Volumetric locking ladder (nu = 0.40 -> 0.499, dt = 1/60 & 1/30)
    add_cantilever("tet_cantilever_nu40_dt60", 12, 3, 3, 0.05, 1e5, 0.40, 1.0 / 60.0, 24, 15)
    add_cantilever("tet_cantilever_nu48_dt60", 12, 3, 3, 0.05, 1e5, 0.48, 1.0 / 60.0, 24, 15)
    add_cantilever("tet_cantilever_nu495_dt60", 12, 3, 3, 0.05, 1e5, 0.495, 1.0 / 60.0, 24, 15)
    add_cantilever("tet_cantilever_nu499_dt60", 12, 3, 3, 0.05, 1e5, 0.499, 1.0 / 60.0, 24, 15)
    add_cantilever("tet_cantilever_nu495_dt30", 12, 3, 3, 0.05, 1e5, 0.495, 1.0 / 30.0, 16, 15)
    add_cantilever("tet_cantilever_med_nu495_dt60", 20, 5, 5, 0.04, 1e5, 0.495, 1.0 / 60.0, 16, 15)

    # Group B: Extreme heterogeneity (100:1, 1000:1, 10000:1 stiffness; 1000:1 mass)
    for ratio in (100.0, 1000.0, 10000.0):
        nx, ny, nz, cell = 12, 3, 3, 0.05
        rest_np, tets_np = _cuboid_tets(nx, ny, nz, cell)
        rest = torch.as_tensor(rest_np, dtype=torch.float32, device=device)
        tets = torch.as_tensor(tets_np, dtype=torch.int64, device=device)
        pinned = rest[:, 0] < 1e-6
        tip_mask = rest[:, 0] > (nx * cell - 1e-5)
        band = (torch.floor(rest[tets, 0].mean(1) / (nx * cell / 4.0)).long() % 2)
        base_e = 1e5
        young = torch.where(band == 0, base_e, base_e * ratio)
        nu = 0.40
        mu = young / (2.0 * (1.0 + nu))
        lam = young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)) + mu
        specs.append(TetCrucibleSpec(
            name=f"tet_stiff_{int(ratio)}x_dt60",
            family="tet_hetero",
            rest=rest,
            initial_positions=rest.clone(),
            tets=tets,
            pinned=pinned,
            tet_mu=mu,
            tet_lam=lam,
            tet_density=torch.full((len(tets),), 1000.0, device=device),
            dt=1.0 / 60.0,
            frames=24,
            K=15,
            tip_mask=tip_mask,
            poisson_ratio=nu,
            stiffness_ratio=ratio,
        ))

    # 1000:1 hanging mass ratio
    nx, ny, nz, cell = 12, 3, 3, 0.05
    rest_np, tets_np = _cuboid_tets(nx, ny, nz, cell)
    dist = rest_np[:, 0].copy()
    pin_np = dist < 1e-6
    band_np = np.floor(dist[tets_np].mean(1) / (nx * cell / 4.0)).astype(np.int64) % 2
    rest_np = rest_np[:, [1, 0, 2]].copy()
    rest_np[:, 1] *= -1.0
    rest = torch.as_tensor(rest_np, dtype=torch.float32, device=device)
    tets = torch.as_tensor(tets_np, dtype=torch.int64, device=device)
    pinned = torch.as_tensor(pin_np, dtype=torch.bool, device=device)
    tip_mask = rest[:, 1] < (-nx * cell + 1e-5)
    mu, lam = _lame(5e5, 0.40)
    dens = torch.where(torch.as_tensor(band_np, device=device) == 0, 100.0, 100000.0)
    specs.append(TetCrucibleSpec(
        name="tet_mass_1000x_dt60",
        family="tet_hetero",
        rest=rest,
        initial_positions=rest.clone(),
        tets=tets,
        pinned=pinned,
        tet_mu=torch.full((len(tets),), mu, device=device),
        tet_lam=torch.full((len(tets),), lam, device=device),
        tet_density=dens,
        dt=1.0 / 60.0,
        frames=24,
        K=15,
        tip_mask=tip_mask,
        poisson_ratio=0.40,
        mass_ratio=1000.0,
    ))

    # Group C: Flattened inversion recovery (nu = 0.45, dt = 1/60)
    rest_np, tets_np = _cuboid_tets(8, 4, 4, 0.05)
    rest = torch.as_tensor(rest_np, dtype=torch.float32, device=device)
    tets = torch.as_tensor(tets_np, dtype=torch.int64, device=device)
    init = rest.clone()
    init[:, 1] = 0.0
    mu, lam = _lame(1e5, 0.45)
    specs.append(TetCrucibleSpec(
        name="tet_flat_recovery_nu45_dt60",
        family="tet_inversion",
        rest=rest,
        initial_positions=init,
        tets=tets,
        pinned=torch.zeros(len(rest), dtype=torch.bool, device=device),
        tet_mu=torch.full((len(tets),), mu, device=device),
        tet_lam=torch.full((len(tets),), lam, device=device),
        tet_density=torch.full((len(tets),), 1000.0, device=device),
        dt=1.0 / 60.0,
        frames=16,
        K=20,
        gravity=0.0,
        tip_mask=None,
        poisson_ratio=0.45,
    ))

    return specs


def _make_graph(spec: TetCrucibleSpec, network: LearnedOptimizer | None, vertex_stiffness: torch.Tensor | None = None) -> MeshGraph:
    graph_edges = _unique_tet_edges(spec.tets)
    loops = torch.arange(len(spec.rest), device=spec.rest.device).expand(2, -1)
    edges = torch.cat((graph_edges.T, graph_edges.T.flip(0), loops), dim=1)
    mg = False if network is None else getattr(network, "multigrid", False)
    cl = 2 if network is None else getattr(network, "coarse_levels", 2)
    cm = "fixed" if network is None else getattr(network, "coarsen_mode", "fixed")
    tr = 10.0 if network is None else getattr(network, "target_coarsen_ratio", 10.0)
    at = 10.0 if network is None else getattr(network, "amg_ratio_threshold", 10.0)
    return build_foundation_graph(
        edges, len(spec.rest), multigrid=mg, coarse_levels=cl,
        coarsen_mode=cm, target_coarsen_ratio=tr, vertex_stiffness=vertex_stiffness, amg_ratio_threshold=at,
    )


def _compute_newton_truth(specs: list[TetCrucibleSpec], out_path: Path) -> dict[str, dict]:
    if out_path.exists():
        return torch.load(out_path, map_location="cpu", weights_only=False)
    truth: dict[str, dict] = {}
    for spec in specs:
        sys = HeterogeneousTetSystem(
            spec.rest, spec.tets,
            tet_mu=spec.tet_mu, tet_lam=spec.tet_lam, tet_density=spec.tet_density,
            pinned=spec.pinned, dt=spec.dt, gravity=spec.gravity,
            has_ground=spec.has_ground, ground_y=spec.ground_y,
        )
        pos = spec.initial_positions.clone()
        vel = torch.zeros_like(pos)
        pin_targets = spec.rest[spec.pinned].clone() if bool(spec.pinned.any()) else None
        frame_records = []
        t0 = time.perf_counter()
        for f in range(spec.frames):
            inertial = pos + spec.dt * vel
            if pin_targets is not None:
                inertial[spec.pinned] = pin_targets
            x_star, info = solve_newton_pcg(
                sys, inertial, inertial, pos, pin_targets=pin_targets,
                max_newton=100, max_cg=160, tol_grms=1e-5,
            )
            vel = (x_star - pos) / spec.dt
            pos = x_star
            tip_disp = float((pos[spec.tip_mask, spec.tip_axis] - spec.rest[spec.tip_mask, spec.tip_axis]).mean()) if spec.tip_mask is not None else 0.0
            j = tet_deformation_det(pos, spec.tets, sys.dm_inv)
            frame_records.append({
                "frame": f,
                "e0": info["e0"],
                "e_star": info["e_star"],
                "g0_rms": info["g0_rms"],
                "g_star_rms": info["g_star_rms"],
                "newton_iters": info["newton_iters"],
                "tip_disp": tip_disp,
                "vol_err_p99": float(torch.quantile((j - 1.0).abs(), 0.99)),
                "j_min": float(j.min()),
            })
        elapsed = time.perf_counter() - t0
        truth[spec.name] = {
            "frames": frame_records,
            "final_tip_disp": frame_records[-1]["tip_disp"],
            "final_pos": pos.cpu(),
            "elapsed_s": elapsed,
        }
        print(
            f"[Newton-PCG] {spec.name:30s} | final_tip={frame_records[-1]['tip_disp']*1000:7.2f}mm "
            f"| g*={frame_records[-1]['g_star_rms']:.2e} | vol_p99={frame_records[-1]['vol_err_p99']:.4f} "
            f"| {elapsed:.1f}s",
            flush=True,
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(truth, out_path)
    return truth


def _load_network(weights_path: str, device: torch.device) -> LearnedOptimizer:
    return load_foundation_network(weights_path, device)


@torch.no_grad()
def evaluate_tet_model(
    model_name: str,
    network: LearnedOptimizer | None,
    specs: list[TetCrucibleSpec],
    truth: dict[str, dict],
    *,
    mode: str = "network",  # "network" or "block_jacobi"
    k_override: int | None = None,
) -> tuple[list[dict], list[dict], list[dict]]:
    summaries = []
    iter_profiles = []
    stiff_rows = []

    for spec in specs:
        K = spec.K if k_override is None else k_override
        sys = HeterogeneousTetSystem(
            spec.rest, spec.tets,
            tet_mu=spec.tet_mu, tet_lam=spec.tet_lam, tet_density=spec.tet_density,
            pinned=spec.pinned, dt=spec.dt, gravity=spec.gravity,
            has_ground=spec.has_ground, ground_y=spec.ground_y,
        )
        _, _, h6_rest = sys.eval_all(spec.rest, spec.rest, spec.rest, need_energy=False, need_grad=False, need_hess=True)
        v_stiff = (h6_rest[:, 0] + h6_rest[:, 1] + h6_rest[:, 2]) / 3.0
        inertia_diag = sys.vertex_mass / (spec.dt * spec.dt)
        graph = _make_graph(spec, network, vertex_stiffness=v_stiff)
        coarse_nodes = 0 if graph.coarse is None else (len(graph.coarse.row_ptr) - 1)
        need_hess_every_iter = (
            mode == "block_jacobi"
            or (network is not None and getattr(network, "hessian_features", "none") != "none")
        )
        pin_targets = spec.rest[spec.pinned].clone() if bool(spec.pinned.any()) else None
        free = ~spec.pinned

        pos = spec.initial_positions.clone()
        vel = torch.zeros_like(pos)
        history = network.initial_history(pos[None]) if network is not None else None
        truth_frames = truth[spec.name]["frames"]
        ref_final_tip = truth[spec.name]["final_tip_disp"]

        # Track 5-layer diagnostics across rollout
        rho_list = []
        rel_gap_list = []
        grms_end_list = []
        monotone_hits = 0
        monotone_tot = 0
        zigzag_vals = []
        step_newton_ratios = []
        soft_drops = []
        hard_drops = []
        sat_rates = []
        coarse_ratios = []
        exploded = False

        # For single-step exact E* comparison on probe frames (frame 0, mid, last)
        probe_frames = {0, spec.frames // 2, spec.frames - 1}

        torch.cuda.synchronize()
        t_start = time.perf_counter()

        for f in range(spec.frames):
            inertial = pos + spec.dt * vel
            if pin_targets is not None:
                inertial[spec.pinned] = pin_targets
            cand = inertial.clone()

            e_init, g_init, h6_init = sys.eval_all(cand, inertial, pos, need_energy=True, need_grad=True, need_hess=True)
            g_init_free = g_init.masked_fill(spec.pinned[:, None], 0.0)
            g0_rms = float(g_init_free[free].square().mean().sqrt()) if bool(free.any()) else 0.0
            h_trace_init = (h6_init[:, 0] + h6_init[:, 1] + h6_init[:, 2]) / 3.0

            # Compute exact single-frame E* from THIS rollout's (inertial, pos) on probe frames!
            e_star_local = None
            if f in probe_frames and torch.isfinite(e_init) and g0_rms > 1e-7:
                _, ref_info = solve_newton_pcg(
                    sys, cand, inertial, pos, pin_targets=pin_targets,
                    max_newton=60, max_cg=120, tol_grms=1e-5,
                )
                e_star_local = ref_info["e_star"]

            prev_e = float(e_init)
            prev_u = None
            g_cur = g_init
            h6_cur = h6_init

            for k in range(K):
                if mode == "block_jacobi":
                    u = -0.5 * solve_sym3x3(h6_cur, g_cur)
                    u = u.masked_fill(spec.pinned[:, None], 0.0)
                    sat_frac = 0.0
                else:
                    use_hess = getattr(network, "hessian_features", "none") != "none"
                    upd, history = network(
                        gradient=g_cur[None],
                        history=history,
                        pinned=spec.pinned,
                        graph=graph,
                        hessian6=h6_cur if use_hess else None,
                        inertia_diag=inertia_diag if use_hess else None,
                    )
                    u = upd[0].masked_fill(spec.pinned[:, None], 0.0)
                    # Measure per-vertex scale saturation & coarse contribution on probe frames
                    if f in probe_frames and k == K - 1 and getattr(network, "per_vertex_scale", False):
                        feats, _ = eval_node_features(
                            network,
                            gradient=g_cur[None], history=history, pinned=spec.pinned,
                            graph=graph,
                            hessian6=h6_cur if use_hess else None,
                            inertia_diag=inertia_diag if use_hess else None,
                        )
                        h_pre = network.input_encoder(feats[0].to(network.input_encoder[0].weight.dtype))
                        for blk in network.blocks:
                            h_pre = blk(h_pre, graph)
                        if getattr(network, "multigrid", False) and graph.coarse is not None:
                            c_h = network.restrict_proj(graph.restrict(network.restrict_norm(h_pre)))
                            for _ in range(network.coarse_depth):
                                c_h = network.coarse_block(c_h, graph.coarse)
                            c_delta = network.prolong_proj(graph.neighbor_mean(graph.prolongate(network.coarse_out_norm(c_h))))
                            coarse_ratios.append(float(c_delta[free].norm() / h_pre[free].norm().clamp_min(1e-12)))
                            h_post = h_pre + c_delta
                            if network.post_block is not None:
                                h_post = network.post_block(h_post, graph)
                        else:
                            h_post = h_pre
                        _, loc_off, _ = network._head_outputs(network.output_norm(h_post))
                        if loc_off is not None:
                            sat = ((loc_off[free] < -4.8) | (loc_off[free] > 0.9)).any(dim=-1).float().mean()
                            sat_rates.append(float(sat))

                # Newton step ratio diagnostics
                u_newt = solve_sym3x3(h6_cur, g_cur).masked_fill(spec.pinned[:, None], 0.0)
                u_norm = u[free].norm(dim=-1)
                un_norm = u_newt[free].norm(dim=-1)
                valid_n = un_norm > 1e-10
                if bool(valid_n.any()):
                    ratio_p50 = float(torch.median(u_norm[valid_n] / un_norm[valid_n]))
                    step_newton_ratios.append(ratio_p50)
                else:
                    ratio_p50 = 0.0

                if prev_u is not None:
                    un = u[free].norm(dim=-1)
                    pun = prev_u[free].norm(dim=-1)
                    mask_z = (un > 1e-12) & (pun > 1e-12)
                    if bool(mask_z.any()):
                        cos_v = ((u[free][mask_z] * prev_u[free][mask_z]).sum(-1) / (un[mask_z] * pun[mask_z])).clamp(-1.0, 1.0)
                        zigzag_vals.append(cos_v.cpu())
                        cos_med = float(torch.median(cos_v))
                    else:
                        cos_med = 0.0
                else:
                    cos_med = 0.0
                prev_u = u

                cand = cand + u
                if pin_targets is not None:
                    cand[spec.pinned] = pin_targets

                e_next, g_next, h6_next = sys.eval_all(cand, inertial, pos, need_energy=True, need_grad=True, need_hess=(need_hess_every_iter or k == K - 1))
                if not torch.isfinite(e_next) or not torch.isfinite(cand).all():
                    exploded = True
                    break

                en_val = float(e_next)
                monotone_tot += 1
                if en_val < prev_e:
                    monotone_hits += 1
                prev_e = en_val
                g_cur = g_next
                if h6_next is not None:
                    h6_cur = h6_next

                if f in probe_frames:
                    g_k_rms = float(g_cur.masked_fill(spec.pinned[:, None], 0.0)[free].square().mean().sqrt())
                    rel_gap = None
                    if e_star_local is not None and (float(e_init) - e_star_local) > 1e-12:
                        rel_gap = (en_val - e_star_local) / (float(e_init) - e_star_local)
                    iter_profiles.append({
                        "model": model_name,
                        "scene": spec.name,
                        "family": spec.family,
                        "frame": f,
                        "iter": k + 1,
                        "K": K,
                        "g_rms": g_k_rms,
                        "energy": en_val,
                        "rel_energy_gap": rel_gap,
                        "zigzag_cos_p50": cos_med,
                        "step_newton_ratio_p50": ratio_p50,
                    })

            if exploded:
                break

            g_end_free = g_cur.masked_fill(spec.pinned[:, None], 0.0)
            g_end_rms = float(g_end_free[free].square().mean().sqrt()) if bool(free.any()) else 0.0
            grms_end_list.append(g_end_rms)
            if g0_rms > 1e-12 and g_end_rms > 0.0:
                rho_list.append(math.log10(g0_rms / max(g_end_rms, 1e-20)) / K)
            if e_star_local is not None and (float(e_init) - e_star_local) > 1e-12:
                rel_gap_list.append((prev_e - e_star_local) / (float(e_init) - e_star_local))

            # Stiffness-stratified drop (Top-10% hard vs Bottom-50% soft)
            ht = h_trace_init[free]
            g0_v = g_init_free[free].norm(dim=-1)
            gk_v = g_end_free[free].norm(dim=-1)
            q90 = torch.quantile(ht, 0.90)
            q50 = torch.quantile(ht, 0.50)
            hard_m = ht >= q90
            soft_m = ht <= q50
            if bool(hard_m.any()) and float(g0_v[hard_m].mean()) > 1e-12:
                hard_drops.append(1.0 - float(gk_v[hard_m].mean() / g0_v[hard_m].mean()))
            if bool(soft_m.any()) and float(g0_v[soft_m].mean()) > 1e-12:
                soft_drops.append(1.0 - float(gk_v[soft_m].mean() / g0_v[soft_m].mean()))

            # 10-bucket stiffness diagnostic on middle frame
            if f == spec.frames // 2:
                log_h = torch.log10(ht.clamp_min(1e-12))
                edges_q = torch.quantile(log_h, torch.linspace(0.0, 1.0, 11, device=log_h.device))
                for b in range(10):
                    lo, hi = edges_q[b], edges_q[b + 1]
                    bm = (log_h >= lo) & (log_h <= hi if b == 9 else log_h < hi)
                    if bool(bm.any()):
                        g0b = float(g0_v[bm].mean())
                        gkb = float(gk_v[bm].mean())
                        stiff_rows.append({
                            "model": model_name,
                            "scene": spec.name,
                            "family": spec.family,
                            "bucket": b,
                            "log10_H_mean": float(log_h[bm].mean()),
                            "count": int(bm.sum()),
                            "g0_mean": g0b,
                            "gK_mean": gkb,
                            "drop_ratio": 1.0 - gkb / max(g0b, 1e-12),
                        })

            vel = (cand - pos) / spec.dt
            pos = cand

        torch.cuda.synchronize()
        ms_per_step = (time.perf_counter() - t_start) * 1000.0 / max(1, spec.frames)

        # Final physical observables
        if not exploded:
            j = tet_deformation_det(pos, spec.tets, sys.dm_inv)
            vol_err_p99 = float(torch.quantile((j - 1.0).abs(), 0.99))
            inv_tet_frac = float((j <= 0.0).float().mean())
            final_tip = float((pos[spec.tip_mask, spec.tip_axis] - spec.rest[spec.tip_mask, spec.tip_axis]).mean()) if spec.tip_mask is not None else 0.0
            deflection_ratio = (final_tip / ref_final_tip) if (spec.tip_mask is not None and abs(ref_final_tip) > 1e-6) else None
        else:
            vol_err_p99 = float("nan")
            inv_tet_frac = float("nan")
            final_tip = float("nan")
            deflection_ratio = float("nan")

        if zigzag_vals:
            zz_all = torch.cat(zigzag_vals)
            zz_p50 = float(torch.quantile(zz_all, 0.50))
            zz_p10 = float(torch.quantile(zz_all, 0.10))
        else:
            zz_p50, zz_p10 = float("nan"), float("nan")

        rec = {
            "model": model_name,
            "scene": spec.name,
            "family": spec.family,
            "verts": len(spec.rest),
            "tets": len(spec.tets),
            "coarse_nodes": coarse_nodes,
            "dt": spec.dt,
            "K": K,
            "poisson_ratio": spec.poisson_ratio,
            "stiffness_ratio": spec.stiffness_ratio,
            "mass_ratio": spec.mass_ratio,
            "exploded": exploded,
            "rho_K": float(np.mean(rho_list)) if rho_list else float("nan"),
            "rel_energy_gap": float(np.mean(rel_gap_list)) if rel_gap_list else float("nan"),
            "r_gRMS": float(np.mean(grms_end_list)) if grms_end_list else float("nan"),
            "deflection_mm": final_tip * 1000.0 if not math.isnan(final_tip) else float("nan"),
            "newton_deflection_mm": ref_final_tip * 1000.0,
            "deflection_ratio": deflection_ratio,
            "vol_err_p99": vol_err_p99,
            "inv_tet_frac": inv_tet_frac,
            "monotone_rate": monotone_hits / max(1, monotone_tot),
            "zigzag_cos_p50": zz_p50,
            "zigzag_cos_p10": zz_p10,
            "step_newton_ratio_p50": float(np.median(step_newton_ratios)) if step_newton_ratios else float("nan"),
            "soft_drop": float(np.mean(soft_drops)) if soft_drops else float("nan"),
            "hard_drop": float(np.mean(hard_drops)) if hard_drops else float("nan"),
            "scale_sat_rate": float(np.mean(sat_rates)) if sat_rates else float("nan"),
            "coarse_ratio": float(np.mean(coarse_ratios)) if coarse_ratios else float("nan"),
            "ms_per_step": ms_per_step,
        }
        summaries.append(rec)
        dr_str = f"{deflection_ratio:.3f}" if (deflection_ratio is not None and not math.isnan(deflection_ratio)) else "  n/a"
        print(
            f"[{model_name:14s}] {spec.name:30s} | expl={str(exploded):5s} | rhoK={rec['rho_K']:+.3f} "
            f"| relE={rec['rel_energy_gap']:.3e} | defl={dr_str} | zz50={zz_p50:+.2f} "
            f"| soft/hard={rec['soft_drop']:+.2f}/{rec['hard_drop']:+.2f} | C={coarse_nodes}",
            flush=True,
        )

    return summaries, iter_profiles, stiff_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--models", type=str, default="all")
    parser.add_argument("--ckpt", type=str, default=None, help="Optional explicit checkpoint path to evaluate")
    parser.add_argument("--name", type=str, default="custom", help="Model name when using --ckpt")
    parser.add_argument("--truth-path", type=str, default=None, help="Shared newton_truth.pt path")
    parser.add_argument("--truth-only", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda:0")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = build_tet_crucibles(device)
    truth_path = Path(args.truth_path) if args.truth_path else (out_dir / "newton_truth.pt")
    truth = _compute_newton_truth(specs, truth_path)
    if args.truth_only:
        return

    if args.ckpt is not None:
        model_registry = {args.name: ("network", args.ckpt)}
        selected = [args.name]
    else:
        repo_root = Path(__file__).resolve().parents[2]
        model_registry = {
            "block_jacobi": ("block_jacobi", None),
            "official_1205": ("network", str(repo_root / "checkpoints" / "2026-12-05.pt")),
            "official_1208": ("network", str(repo_root / "checkpoints" / "2026-12-08.pt")),
            "multigrid": ("network", str(repo_root / "checkpoints" / "2026-12-09-multigrid.pt")),
            "dat_ipc": ("network", str(repo_root / "checkpoints" / "2026-12-09-dat-ipc.pt")),
            "foundation_v2_w128": ("network", str(repo_root / "checkpoints" / "2026-12-10-foundation-v2-w128.pt")),
            "foundation_v2_w192": ("network", str(repo_root / "checkpoints" / "2026-12-10-foundation-v2-w192.pt")),
        }
        selected = list(model_registry) if args.models == "all" else [m.strip() for m in args.models.split(",") if m.strip()]

    all_summaries = []
    all_profiles = []
    all_stiff = []
    for name in selected:
        mode, path = model_registry[name]
        net = None if mode == "block_jacobi" else _load_network(path, device)
        s, p, st = evaluate_tet_model(name, net, specs, truth, mode=mode)
        all_summaries.extend(s)
        all_profiles.extend(p)
        all_stiff.extend(st)

    # Save structured JSONL + CSV
    tag = args.name if args.ckpt is not None else ("all" if args.models == "all" else "_".join(selected))
    with (out_dir / f"summary_{tag}.jsonl").open("w") as f:
        for row in all_summaries:
            f.write(json.dumps(row) + "\n")
    if all_summaries:
        with (out_dir / f"summary_{tag}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_summaries[0].keys()))
            writer.writeheader()
            writer.writerows(all_summaries)
    with (out_dir / f"iter_profiles_{tag}.jsonl").open("w") as f:
        for row in all_profiles:
            f.write(json.dumps(row) + "\n")
    if all_stiff:
        with (out_dir / f"stiffness_buckets_{tag}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_stiff[0].keys()))
            writer.writeheader()
            writer.writerows(all_stiff)


if __name__ == "__main__":
    main()
