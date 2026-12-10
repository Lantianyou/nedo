"""Phase 0 Unified Gate Evaluator: E2E 10k CUDA-Graph timing, 20-scene Coupled OOD Crucible, and 300-frame Rollout Survival.

Emits structured JSONL/CSV tables containing the three mandatory scaling-gate columns:
  - ``e2e_frame_ms_10k``      : Full end-to-end 10k-vert frame wall-clock via IterationGraph (Warp + Hessian + DAT/IPC + NN)
  - ``coupled_ood_gm``        : Geometric-mean |rel_energy_gap| across the fixed 20-scene Coupled OOD Crucible
  - ``rollout_300f_survival`` : Fraction of multi-physics & coupled scenes surviving 300 closed-loop frames
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import torch

from ..checkpoint import load_optimizer
from ..config import Material, PhysicsConfig, SolverConfig, TetMaterial
from ..data.cloth import generate_cloth_sample
from ..data.tet import generate_tet_sample
from ..energy.tet_hessian import HeterogeneousTetSystem, tet_deformation_det
from ..model import ModelBuilder, TetModelBuilder
from ..nn import build_graph as build_foundation_graph
from ..nn import fused_backend
from ..physics.abd import ABDSystem, BallJoint, RevoluteJoint, abd_graph_edges, abd_metrics
from ..physics.rod import RodSystem, rod_metrics
from ..solver import Solver
from ..state import Control, State
from .cloth_suite import _build_scene_and_model
from .coupled_benchmarks import build_coupled_crucibles, evaluate_coupled_crucibles


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def benchmark_e2e_10k(
    network,
    device: torch.device,
    *,
    K: int = 15,
    warmup_frames: int = 5,
    timed_frames: int = 20,
    contact_model: str = "ipc_cloth",
    dat: bool = True,
    hessian_interval: int = 1,
) -> dict[str, float]:
    """Measure true end-to-end 10k-vert Cloth + DAT/IPC + Hessian + NN frame time and component breakdown."""
    if hessian_interval < 1:
        raise ValueError(f"hessian_interval must be >= 1, got {hessian_interval!r}")
    nx, ny = 100, 100  # 10,000 vertices
    xs = torch.linspace(-0.5, 0.5, nx, device=device, dtype=torch.float32)
    zs = torch.linspace(-0.5, 0.5, ny, device=device, dtype=torch.float32)
    gx, gz = torch.meshgrid(xs, zs, indexing="ij")
    rest = torch.stack((gx.reshape(-1), torch.full((nx * ny,), 0.15, device=device), gz.reshape(-1)), dim=-1)
    ids = torch.arange(nx * ny, device=device, dtype=torch.long).reshape(nx, ny)
    f1 = torch.stack((ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:]), dim=-1).reshape(-1, 3)
    f2 = torch.stack((ids[:-1, :-1], ids[1:, 1:], ids[:-1, 1:]), dim=-1).reshape(-1, 3)
    faces = torch.cat((f1, f2), dim=0)
    pinned = torch.zeros(nx * ny, dtype=torch.bool, device=device)
    pinned[ids[0, :]] = True
    pin_targets = rest[pinned].clone()

    body_v = torch.tensor([[-2.0, 0.0, -2.0], [2.0, 0.0, -2.0], [2.0, 0.0, 2.0], [-2.0, 0.0, 2.0]], dtype=torch.float32, device=device)
    body_f = torch.tensor([[0, 2, 1], [0, 3, 2]], dtype=torch.long, device=device)

    phys = PhysicsConfig(dt=1.0 / 60.0, contact_model=contact_model, cloth_contact_stiffness=10000.0)
    model = ModelBuilder(rest, faces, pinned=pinned).build(Material(), phys)
    ctrl = Control(body_v, body_v, pin_targets)

    # 1. Single assembly path via Solver: build graph & measure one-time stiffness_amg construction
    cfg_graph = SolverConfig(
        iterations=K, cuda_graph=True, dat=dat, reuse_contacts=True, hessian_interval=hessian_interval,
    )
    solver_g = Solver(model, network, body_f, config=cfg_graph)
    graph = solver_g.graph
    loops = torch.arange(len(model.rest), device=device).expand(2, -1)
    adj = torch.cat((model.edges.T, model.edges.T.flip(0), loops), dim=1)
    h0, _ = solver_g.compute_block_hessian(model.rest)
    v_stiff = (h0[:, 0] + h0[:, 1] + h0[:, 2]).clamp_min(1e-6)
    _sync(device)
    t_amg0 = time.perf_counter()
    network.build_graph(adj, len(model.rest), vertex_stiffness=v_stiff)
    _sync(device)
    amg_build_ms = (time.perf_counter() - t_amg0) * 1000.0

    # 2. Full captured IterationGraph E2E timing (mean + per-frame P50 / P95)
    state_g = State(rest.clone(), torch.zeros_like(rest))
    for _ in range(warmup_frames):
        solver_g.step(state_g, ctrl, compute_energy=False)
    _sync(device)
    t0 = time.perf_counter()
    solver_g.step_many(state_g, [ctrl] * timed_frames, compute_last_energy=False)
    _sync(device)
    e2e_graph_ms = (time.perf_counter() - t0) * 1000.0 / timed_frames

    # Per-frame latency distribution (P50 / P95) via single-step resident replays
    per_frame_ms: list[float] = []
    for _ in range(timed_frames):
        _sync(device)
        tf0 = time.perf_counter()
        solver_g.step(state_g, ctrl, compute_energy=False)
        _sync(device)
        per_frame_ms.append((time.perf_counter() - tf0) * 1000.0)
    per_frame_sorted = sorted(per_frame_ms)
    p50_idx = len(per_frame_sorted) // 2
    p95_idx = min(len(per_frame_sorted) - 1, int(math.ceil(0.95 * len(per_frame_sorted))) - 1)
    e2e_p50_ms = per_frame_sorted[p50_idx]
    e2e_p95_ms = per_frame_sorted[p95_idx]

    # 3. Eager E2E timing (reference) + exact DAT truncation / contact refresh diagnostics
    cfg_eager = SolverConfig(
        iterations=K, cuda_graph=False, dat=dat, reuse_contacts=True, hessian_interval=hessian_interval,
    )
    solver_e = Solver(model, network, body_f, config=cfg_eager, graph=graph)
    state_e = State(rest.clone(), torch.zeros_like(rest))
    for _ in range(2):
        solver_e.step(state_e, ctrl, compute_energy=False)
    solver_e.reset_diagnostics()
    eager_frames = min(5, timed_frames)
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(eager_frames):
        solver_e.step(state_e, ctrl, compute_energy=False)
    _sync(device)
    e2e_eager_ms = (time.perf_counter() - t0) * 1000.0 / eager_frames
    dat_truncation_rate = solver_e.dat_truncations / max(1, solver_e.dat_steps) if dat else 0.0
    contact_refresh_per_frame = solver_e.contact_refreshes / max(1, eager_frames) if dat else 0.0

    # 4. Component breakdown (per K-iteration frame)
    solver_e.prepare(state_e, ctrl)
    assert state_e.candidate is not None and state_e.inertial is not None and state_e.collision_snapshot is not None
    cand = state_e.candidate.detach()
    inert = state_e.inertial.detach()
    pos = state_e.positions.detach()
    pairs = state_e.collision_snapshot.contacts
    use_hess = getattr(network, "hessian_features", "none") != "none"

    # 4a. Warp gradient x K
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(K * 5):
        grad = solver_e.energy.gradient(cand, inert, pos, state_e.body_contact, cloth_pairs=pairs)
    _sync(device)
    warp_grad_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

    # 4b. Warp 3x3 Hessian x ceil(K / hessian_interval)  (lagged Hessian recomputes only every M iterations)
    hess6 = None
    inertia_diag = None
    hess_evals = math.ceil(K / hessian_interval)
    if use_hess:
        _sync(device)
        t0 = time.perf_counter()
        for _ in range(hess_evals * 5):
            hess6, inertia_diag = solver_e.compute_block_hessian(cand, body_contact=state_e.body_contact, cloth_pairs=pairs)
        _sync(device)
        warp_hess_ms = (time.perf_counter() - t0) * 1000.0 / 5.0
    else:
        warp_hess_ms = 0.0

    # 4c. Fused NN CUDA-Graph replay x K
    fused_cls = fused_backend(network, graph)
    if fused_cls is not None and device.type == "cuda":
        fused = fused_cls(network, graph, len(model.rest))
        fused.load(grad[None], state_e.history, model.pinned, hessian6=hess6, inertia_diag=inertia_diag)
        fused.capture(warmup=2, feedback=True, has_inertia=inertia_diag is not None)
        _sync(device)
        t0 = time.perf_counter()
        for _ in range(K * 10):
            fused.replay()
        _sync(device)
        nn_fused_ms = (time.perf_counter() - t0) * 1000.0 / 10.0
    else:
        _sync(device)
        t0 = time.perf_counter()
        for _ in range(K * 5):
            network(gradient=grad[None], history=state_e.history, pinned=model.pinned, graph=graph, hessian6=hess6, inertia_diag=inertia_diag)
        _sync(device)
        nn_fused_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

    # 4d. Collision detection + DAT projection per frame
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(5):
        snap = solver_e.detect(cand)
        if solver_e.dat is not None:
            for _ in range(K):
                solver_e.dat.project(snap, cand, cand)
    _sync(device)
    dat_contact_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

    phys_grad_hess_ms = warp_grad_ms + warp_hess_ms
    overhead_ms = e2e_graph_ms - (nn_fused_ms + phys_grad_hess_ms + dat_contact_ms)
    return {
        "K": float(K),
        "hessian_interval": float(hessian_interval),
        "hessian_evals_per_frame": float(hess_evals if use_hess else 0),
        "vertices": float(len(model.rest)),
        "coarse_nodes": float(0 if graph.coarse is None else len(graph.coarse.row_ptr) - 1),
        "graph_captured": float(solver_g.iteration_graph is not None),
        "e2e_frame_ms_10k": e2e_graph_ms,
        "e2e_frame_p50_ms_10k": e2e_p50_ms,
        "e2e_frame_p95_ms_10k": e2e_p95_ms,
        "e2e_eager_ms_10k": e2e_eager_ms,
        "graph_speedup": e2e_eager_ms / max(e2e_graph_ms, 1e-6),
        "warp_grad_ms": warp_grad_ms,
        "warp_hess_ms": warp_hess_ms,
        "phys_grad_hess_ms": phys_grad_hess_ms,
        "nn_fused_ms": nn_fused_ms,
        "dat_contact_ms": dat_contact_ms,
        "overhead_ms": overhead_ms,
        "amg_build_ms": amg_build_ms,
        "dat_truncation_rate": float(dat_truncation_rate),
        "contact_refresh_per_frame": float(contact_refresh_per_frame),
    }


def _run_solver_rollout(
    name: str,
    family: str,
    model,
    network,
    body_v: torch.Tensor,
    body_f: torch.Tensor,
    init_pos: torch.Tensor,
    init_vel: torch.Tensor,
    pin_targets: torch.Tensor | None,
    *,
    K: int,
    frames: int,
    dat: bool,
    device: torch.device,
) -> dict:
    cfg = SolverConfig(iterations=K, cuda_graph=True, dat=dat, reuse_contacts=True)
    solver = Solver(model, network, body_f, config=cfg)
    state = State(init_pos.clone(), init_vel.clone())
    ctrl = Control(body_v, body_v, pin_targets)

    exploded = False
    survived = 0
    max_stretch = 1.0
    max_pen_mm = 0.0
    e_first = None
    e_last = None

    _sync(device)
    t0 = time.perf_counter()
    for frame in range(frames):
        need_e = (frame == 0) or (frame == frames - 1) or (frame % 50 == 49)
        terms = solver.step(state, ctrl, compute_energy=need_e)
        if (not bool(torch.isfinite(state.positions).all())) or float(state.positions.abs().max().item()) > 1e3:
            exploded = True
            break
        survived = frame + 1
        if need_e and terms:
            e_tot = sum(float(v) for v in terms.values())
            if e_first is None:
                e_first = e_tot
            e_last = e_tot
        if frame % 20 == 19 or frame == frames - 1:
            ratios = model.edge_ratios(state.positions)
            if ratios.numel() > 0:
                q99 = float(torch.quantile(ratios, 0.99).item())
                if math.isfinite(q99):
                    max_stretch = max(max_stretch, q99)
                if q99 > 10.0:
                    exploded = True
                    break
            if len(body_v) > 0:
                min_y = float(state.positions[:, 1].min().item())
                max_pen_mm = max(max_pen_mm, max(0.0, -min_y) * 1000.0)
    _sync(device)
    ms_per_step = (time.perf_counter() - t0) * 1000.0 / max(1, survived)
    e_drift = abs(e_last - e_first) / max(abs(e_first), 1.0) if (e_first is not None and e_last is not None) else 0.0
    return {
        "scene": name,
        "family": family,
        "frames": frames,
        "survived_frames": survived,
        "survival_rate": survived / max(1, frames),
        "exploded": exploded,
        "max_edge_stretch_p99": max_stretch,
        "max_penetration_mm": max_pen_mm,
        "joint_drift_max_mm": 0.0,
        "energy_drift_ratio": e_drift,
        "ms_per_step": ms_per_step,
    }


@torch.no_grad()
def evaluate_rollout_300f(
    model_name: str,
    network,
    device: torch.device,
    *,
    frames: int = 300,
    K: int = 15,
    examples_dir: Path | None = None,
    configs_dir: Path | None = None,
    require_official_assets: bool = False,
) -> tuple[list[dict], dict]:
    """Run 300-frame closed-loop survival tests across Cloth, Tet (incl. official squishy_ball_dt60), ABD, Rod, and Coupled."""
    rows: list[dict] = []
    repo_root = Path(__file__).resolve().parents[3]
    cfg_root = configs_dir if configs_dir is not None else (repo_root / "examples" / "configs")
    ex_root = examples_dir if examples_dir is not None else (repo_root.parent / "nedo-examples")
    ground_v = torch.tensor([[-3.0, 0.0, -3.0], [3.0, 0.0, -3.0], [3.0, 0.0, 3.0], [-3.0, 0.0, 3.0]], dtype=torch.float32, device=device)
    ground_f = torch.tensor([[0, 2, 1], [0, 3, 2]], dtype=torch.long, device=device)
    empty_v = torch.empty((0, 3), dtype=torch.float32, device=device)
    empty_f = torch.empty((0, 3), dtype=torch.long, device=device)

    # 1. Cloth drop onto ground with DAT + IPC
    c1 = generate_cloth_sample("rectangular_sheet", "drop_onto_ground", rng=1001, dt=1.0 / 60.0, max_verts=400, device=device)
    m1 = ModelBuilder(c1.model.rest, c1.model.faces, pinned=c1.pins).build(
        c1.model.material, PhysicsConfig(dt=1.0 / 60.0, contact_model="ipc_cloth", cloth_contact_stiffness=5000.0),
    )
    rows.append(_run_solver_rollout(
        "cloth_sheet_drop_ipc_300f", "cloth", m1, network, ground_v, ground_f,
        c1.x0 + torch.tensor([0.0, 0.25, 0.0], device=device), c1.v0, c1.pin_targets,
        K=K, frames=frames, dat=True, device=device,
    ))

    # 2. Multi-layer cloth stack with DAT + IPC
    c2 = generate_cloth_sample("multi_layer_stack", "gravity_drape", rng=1002, dt=1.0 / 60.0, max_verts=450, device=device)
    m2 = ModelBuilder(c2.model.rest, c2.model.faces, pinned=c2.pins).build(
        c2.model.material, PhysicsConfig(dt=1.0 / 60.0, contact_model="ipc_cloth", cloth_contact_stiffness=5000.0),
    )
    rows.append(_run_solver_rollout(
        "cloth_2layer_stack_ipc_300f", "cloth", m2, network, empty_v, empty_f,
        c2.x0, c2.v0, c2.pin_targets,
        K=K, frames=frames, dat=True, device=device,
    ))

    # 3. High-impact volumetric squishy drop (reproduces squishy_ball impact regime) with DAT=True and DAT=False
    t_drop = generate_tet_sample("deformed_ellipsoid_or_sphere", "uniform", "drop_impact", rng=1003, young=1e5, nu=0.40, dt=1.0 / 60.0, max_verts=350, device=device)
    tm_drop = TetMaterial(density=1000.0, young_modulus=1e5, poisson_ratio=0.40)
    m_drop = TetModelBuilder(t_drop.rest, t_drop.tets, pinned=t_drop.pin_mask).build(
        tm_drop, PhysicsConfig(dt=1.0 / 60.0, body_contact_stiffness=1000.0, cloth_contact_stiffness=1000.0),
    )
    x_drop = t_drop.rest.clone()
    x_drop[:, 1] += 0.50 - float(x_drop[:, 1].min().item())
    rows.append(_run_solver_rollout(
        "tet_squishy_drop_nodat_300f", "tet", m_drop, network, ground_v, ground_f,
        x_drop, torch.zeros_like(x_drop), None,
        K=K, frames=frames, dat=False, device=device,
    ))
    rows.append(_run_solver_rollout(
        "tet_squishy_drop_dat_300f", "tet", m_drop, network, ground_v, ground_f,
        x_drop, torch.zeros_like(x_drop), None,
        K=K, frames=frames, dat=True, device=device,
    ))

    # 3b. Official 76k-vert squishy_ball:
    #   - stress_no_explode: dt=1/60, dat=False, soft cubic (stress-only non-explosion check; NOT physical truth)
    #   - phys: official squishy-ball.yaml config (dt=1/300, dat=True)
    sq_cfg = cfg_root / "squishy-ball.yaml"
    sq_mesh = ex_root / "squishy-ball" / "ball_e10.npz"
    if sq_cfg.exists() and sq_mesh.exists():
        sq_scene, sq_model, _, _ = _build_scene_and_model(
            sq_cfg, ex_root, device,
            dt_override=1.0 / 60.0, contact_model="cubic", dat_override=False, iters_override=K,
        )
        sq_stress_row = _run_solver_rollout(
            "squishy_ball_dt60_stress_no_explode", "tet", sq_model, network,
            sq_scene.body_at(0.0), sq_scene.body_faces,
            sq_scene.positions, sq_scene.velocity, None,
            K=K, frames=frames, dat=False, device=device,
        )
        sq_stress_row["category"] = "stress_no_explode"
        rows.append(sq_stress_row)

        sq_phys_scene, sq_phys_model, _, _ = _build_scene_and_model(
            sq_cfg, ex_root, device,
            dt_override=1.0 / 300.0, contact_model="cubic", dat_override=True, iters_override=K,
        )
        sq_phys_row = _run_solver_rollout(
            "squishy_ball_dt300_dat_phys_300f", "tet", sq_phys_model, network,
            sq_phys_scene.body_at(0.0), sq_phys_scene.body_faces,
            sq_phys_scene.positions, sq_phys_scene.velocity, None,
            K=K, frames=frames, dat=True, device=device,
        )
        sq_phys_row["category"] = "physical"
        rows.append(sq_phys_row)
    elif require_official_assets:
        raise FileNotFoundError(
            f"Official squishy_ball assets required but missing: cfg={sq_cfg} mesh={sq_mesh}"
        )

    # 4. Near-incompressible nu=0.495 cantilever & 1000x heterogeneous cantilever (300 frames)
    for tag, mat_pat, nu, sr in (
        ("tet_nu495_cantilever_300f", "uniform", 0.495, 1.0),
        ("tet_hetero1000x_cantilever_300f", "layered_bands", 0.42, 1000.0),
    ):
        ts = generate_tet_sample(
            "cuboid_beam", mat_pat, "cantilever_gravity", rng=1004,
            young=5e4, nu=nu, stiffness_ratio=sr, dt=1.0 / 60.0, max_verts=300, device=device,
        )
        tmu, tlam = ts.lame(shift=True)
        sys_t = HeterogeneousTetSystem(
            rest=ts.rest, tets=ts.tets, tet_mu=tmu, tet_lam=tlam, tet_density=ts.tet_density,
            pinned=ts.pin_mask, dt=ts.dt, gravity=ts.gravity,
        )
        use_hess = getattr(network, "hessian_features", "none") != "none"
        _, _, h0 = sys_t.eval_all(ts.rest, ts.rest, ts.rest, need_energy=False, need_grad=False, need_hess=True)
        assert h0 is not None
        v_stiff = ((h0[:, 0] + h0[:, 1] + h0[:, 2]) / 3.0).clamp_min(1e-6)
        te = torch.cat([ts.tets[:, [i, j]] for i in range(4) for j in range(i + 1, 4)], dim=0)
        te = te.sort(dim=1).values.unique(dim=0)
        loops = torch.arange(len(ts.rest), device=device).expand(2, -1)
        adj = torch.cat((te.T, te.T.flip(0), loops), dim=1)
        g = build_foundation_graph(
            adj, len(ts.rest), multigrid=getattr(network, "multigrid", False),
            coarse_levels=getattr(network, "coarse_levels", 2), coarsen_mode=getattr(network, "coarsen_mode", "fixed"),
            target_coarsen_ratio=getattr(network, "target_coarsen_ratio", 10.0), vertex_stiffness=v_stiff,
            amg_ratio_threshold=getattr(network, "amg_ratio_threshold", 10.0),
        )
        cls = fused_backend(network, g) if device.type == "cuda" else None
        runner = cls(network, g, len(ts.rest)) if cls is not None else network
        pos = ts.initial_positions.clone()
        vel = ts.initial_velocity.clone()
        hist = network.initial_history(pos[None])
        inert_d = sys_t.vertex_mass / (sys_t.dt * sys_t.dt)
        exploded = False
        survived = 0
        inv_peak = 0.0
        _sync(device)
        t0 = time.perf_counter()
        for f in range(frames):
            inert = pos + sys_t.dt * vel
            if ts.pin_targets is not None and bool(ts.pin_mask.any()):
                inert[ts.pin_mask] = ts.pin_targets
            cand = inert.clone()
            for _ in range(K):
                _, gr, h6 = sys_t.eval_all(cand, inert, pos, need_energy=False, need_grad=True, need_hess=use_hess)
                assert gr is not None
                upd, hist = runner(gradient=gr[None], history=hist, pinned=ts.pin_mask, graph=g, hessian6=h6 if use_hess else None, inertia_diag=inert_d if use_hess else None)
                cand = cand + upd[0].masked_fill(ts.pin_mask[:, None], 0.0)
                if ts.pin_targets is not None and bool(ts.pin_mask.any()):
                    cand[ts.pin_mask] = ts.pin_targets
                if (not bool(torch.isfinite(cand).all())) or float(cand.abs().max().item()) > 1e3:
                    exploded = True
                    break
            if exploded:
                break
            survived = f + 1
            if f % 25 == 24:
                j = tet_deformation_det(cand, ts.tets, sys_t.dm_inv)
                inv_peak = max(inv_peak, float((j <= 0.0).float().mean().item()))
            vel = (cand - pos) / sys_t.dt
            pos = cand
        _sync(device)
        rows.append({
            "scene": tag,
            "family": "tet",
            "frames": frames,
            "survived_frames": survived,
            "survival_rate": survived / max(1, frames),
            "exploded": exploded,
            "max_edge_stretch_p99": 1.0,
            "max_penetration_mm": 0.0,
            "joint_drift_max_mm": 0.0,
            "energy_drift_ratio": inv_peak,
            "ms_per_step": (time.perf_counter() - t0) * 1000.0 / max(1, survived),
        })

    # 5. ABD 4-link pendulum (300 frames)
    dt = 1.0 / 60.0
    abd4 = ABDSystem(
        lengths=torch.full((4,), 0.125, device=device),
        masses=torch.full((4,), 1.5, device=device),
        extents=torch.tensor([[0.25, 0.05, 0.05]] * 4, device=device),
        kappa=torch.full((4,), 2e6, device=device),
        dt=dt,
        joints=(
            RevoluteJoint(
                body_a=torch.tensor([0], device=device), local_a=torch.tensor([[-0.125, 0.0, 0.0]], device=device),
                axis_a=torch.tensor([[0.0, 0.0, 1.0]], device=device), stiffness=torch.tensor([2e6], device=device),
                stiffness_axis=torch.tensor([2e6], device=device),
                world_b=torch.tensor([[0.0, 1.2, 0.0]], device=device), world_axis_b=torch.tensor([[0.0, 0.0, 1.0]], device=device),
                dtype=torch.float32, device=device,
            ),
            BallJoint(
                body_a=torch.tensor([1, 2, 3], device=device), local_a=torch.tensor([[-0.125, 0.0, 0.0]] * 3, device=device),
                stiffness=torch.full((3,), 2e6, device=device),
                body_b=torch.tensor([0, 1, 2], device=device), local_b=torch.tensor([[0.125, 0.0, 0.0]] * 3, device=device),
                dtype=torch.float32, device=device,
            ),
        ),
        dtype=torch.float32, device=device,
    )
    q_abd = abd4.rest_positions(torch.tensor([[0.125 + 0.25 * i, 1.2, 0.0] for i in range(4)], device=device))
    v_abd = torch.zeros_like(q_abd)
    res0 = abd4.energy_grad_hess(q_abd, q_abd, need_hess=True, spd_eps=1e-6)
    assert res0.hess6 is not None
    v_stiff = ((res0.hess6[:, 0] + res0.hess6[:, 1] + res0.hess6[:, 2]) / 3.0).clamp_min(1e-6)
    e_abd = abd_graph_edges(4, abd4.joints, device=device)
    loops = torch.arange(abd4.num_nodes, device=device).expand(2, -1)
    adj_abd = torch.cat((e_abd, e_abd.flip(0), loops), dim=1)
    g_abd = build_foundation_graph(
        adj_abd, abd4.num_nodes, multigrid=getattr(network, "multigrid", False),
        coarse_levels=getattr(network, "coarse_levels", 2), coarsen_mode=getattr(network, "coarsen_mode", "fixed"),
        target_coarsen_ratio=getattr(network, "target_coarsen_ratio", 10.0), vertex_stiffness=v_stiff,
        amg_ratio_threshold=getattr(network, "amg_ratio_threshold", 10.0),
    )
    use_hess = getattr(network, "hessian_features", "none") != "none"
    inert_abd = (abd4.mass_matrix.diagonal(dim1=-2, dim2=-1).reshape(-1) / (dt * dt)).to(torch.float32)
    hist = network.initial_history(q_abd[None])
    exploded = False
    survived = 0
    drift_peak = 0.0
    _sync(device)
    t0 = time.perf_counter()
    for f in range(frames):
        inert = q_abd + dt * v_abd
        cand = inert.clone()
        for _ in range(K):
            r = abd4.energy_grad_hess(cand, inert, need_hess=use_hess, spd_eps=1e-6)
            upd, hist = network(gradient=r.grad[None], history=hist, pinned=abd4.pinned, graph=g_abd, hessian6=r.hess6 if use_hess else None, inertia_diag=inert_abd if use_hess else None)
            cand = cand + upd[0]
            if (not bool(torch.isfinite(cand).all())) or float(cand.abs().max().item()) > 1e3:
                exploded = True
                break
        if exploded:
            break
        survived = f + 1
        if f % 25 == 24:
            am = abd_metrics(cand, abd4.lengths, abd4.joints)
            drift_peak = max(drift_peak, am["joint_drift_max_mm"])
        v_abd = (cand - q_abd) / dt
        q_abd = cand
    _sync(device)
    rows.append({
        "scene": "abd_4link_pendulum_300f",
        "family": "abd",
        "frames": frames,
        "survived_frames": survived,
        "survival_rate": survived / max(1, frames),
        "exploded": exploded,
        "max_edge_stretch_p99": 1.0,
        "max_penetration_mm": 0.0,
        "joint_drift_max_mm": drift_peak,
        "energy_drift_ratio": 0.0,
        "ms_per_step": (time.perf_counter() - t0) * 1000.0 / max(1, survived),
    })

    # 6. Stiff 1D Rod cable (1e5:1 stretch/bend, 300 frames)
    n_r = 32
    t_r = torch.linspace(0.0, 1.0, n_r, device=device)
    rest_r = torch.stack((t_r, torch.zeros_like(t_r), torch.zeros_like(t_r)), dim=-1)
    idx_r = torch.arange(n_r, device=device)
    edges_r = torch.stack((idx_r[:-1], idx_r[1:]), dim=1)
    hinges_r = torch.stack((idx_r[:-2], idx_r[1:-1], idx_r[2:]), dim=1)
    pin_r = torch.zeros(n_r, dtype=torch.bool, device=device)
    pin_r[0] = True
    rod = RodSystem(
        rest=rest_r, edges=edges_r, hinges=hinges_r,
        stretch_stiffness=torch.full((len(edges_r),), 1e5, device=device),
        bend_stiffness=torch.full((len(hinges_r),), 1.0, device=device),
        mass=torch.full((n_r,), 0.02, device=device),
        pinned=pin_r, dt=dt, gravity=9.81,
    )
    _, _, hr0 = rod.eval_all(rest_r, rest_r, rest_r, need_energy=False, need_grad=False, need_hess=True)
    assert hr0 is not None
    v_stiff_r = ((hr0[:, 0] + hr0[:, 1] + hr0[:, 2]) / 3.0).clamp_min(1e-6)
    loops_r = torch.arange(n_r, device=device).expand(2, -1)
    adj_r = torch.cat((edges_r.T, edges_r.T.flip(0), loops_r), dim=1)
    g_r = build_foundation_graph(
        adj_r, n_r, multigrid=getattr(network, "multigrid", False),
        coarse_levels=getattr(network, "coarse_levels", 2), coarsen_mode=getattr(network, "coarsen_mode", "fixed"),
        target_coarsen_ratio=getattr(network, "target_coarsen_ratio", 10.0), vertex_stiffness=v_stiff_r,
        amg_ratio_threshold=getattr(network, "amg_ratio_threshold", 10.0),
    )
    inert_r = rod.vertex_mass / (dt * dt)
    pos_r = rest_r.clone()
    vel_r = torch.zeros_like(rest_r)
    hist_r = network.initial_history(pos_r[None])
    exploded = False
    survived = 0
    strain_peak = 0.0
    _sync(device)
    t0 = time.perf_counter()
    for f in range(frames):
        inert = pos_r + dt * vel_r
        inert[pin_r] = rest_r[pin_r]
        cand = inert.clone()
        for _ in range(K):
            _, gr, h6 = rod.eval_all(cand, inert, pos_r, need_energy=False, need_grad=True, need_hess=use_hess)
            assert gr is not None
            upd, hist_r = network(gradient=gr[None], history=hist_r, pinned=pin_r, graph=g_r, hessian6=h6 if use_hess else None, inertia_diag=inert_r if use_hess else None)
            cand = cand + upd[0].masked_fill(pin_r[:, None], 0.0)
            cand[pin_r] = rest_r[pin_r]
            if (not bool(torch.isfinite(cand).all())) or float(cand.abs().max().item()) > 1e3:
                exploded = True
                break
        if exploded:
            break
        survived = f + 1
        if f % 25 == 24:
            rm = rod_metrics(cand, edges_r, rod.rest_lengths)
            strain_peak = max(strain_peak, float(rm["stretch_p99"]))
        vel_r = (cand - pos_r) / dt
        pos_r = cand
    _sync(device)
    rows.append({
        "scene": "rod_cable_1e5_300f",
        "family": "rod",
        "frames": frames,
        "survived_frames": survived,
        "survival_rate": survived / max(1, frames),
        "exploded": exploded,
        "max_edge_stretch_p99": 1.0 + strain_peak,
        "max_penetration_mm": 0.0,
        "joint_drift_max_mm": 0.0,
        "energy_drift_ratio": 0.0,
        "ms_per_step": (time.perf_counter() - t0) * 1000.0 / max(1, survived),
    })

    # 7. Four Coupled Multi-Physics 300-frame closed-loop rollouts
    all_coupled = {s.name: s for s in build_coupled_crucibles(device)}
    coupled_picks = [
        all_coupled["coupled_abd_cloth_drape_dt60"],
        all_coupled["coupled_abd_tet_drop_impact_dt60"],
        all_coupled["coupled_rod_abd_crane_dt60"],
        all_coupled["coupled_4way_crane_assembly_dt60"],
    ]
    c_rows, _ = evaluate_coupled_crucibles(
        model_name, network, device, specs=coupled_picks, k_override=K, frames_override=frames, ref_max_iter=0,
    )
    for cr in c_rows:
        rows.append({
            "scene": f"{cr['scene']}_300f",
            "family": f"coupled:{cr['combination']}",
            "frames": frames,
            "survived_frames": cr["survived_frames"],
            "survival_rate": cr["survived_frames"] / max(1, frames),
            "exploded": cr["exploded"],
            "max_edge_stretch_p99": 1.0 + (cr["strain_rms"] if not cr["exploded"] else 1e3),
            "max_penetration_mm": 0.0,
            "joint_drift_max_mm": cr["joint_drift_max_mm"],
            "energy_drift_ratio": cr["inv_tet_frac"],
            "ms_per_step": cr["ms_per_step"],
        })

    survived_scenes = sum(1 for r in rows if not r["exploded"] and r["survived_frames"] == frames)
    sq_row = next((r for r in rows if r["scene"] == "squishy_ball_dt60_stress_no_explode"), None)
    sq_phys_row = next((r for r in rows if r["scene"] == "squishy_ball_dt300_dat_phys_300f"), None)
    summary = {
        "model": model_name,
        "frames": frames,
        "rollout_300f_survival": survived_scenes / max(1, len(rows)),
        "rollout_300f_survived_scenes": survived_scenes,
        "rollout_300f_total_scenes": len(rows),
        "rollout_300f_mean_survival_frac": sum(r["survival_rate"] for r in rows) / max(1, len(rows)),
        "squishy_ball_dt60_stress_survived": (
            float(not sq_row["exploded"] and sq_row["survived_frames"] == frames)
            if sq_row is not None
            else -1.0
        ),
        "squishy_ball_dt60_survived": (
            float(not sq_row["exploded"] and sq_row["survived_frames"] == frames)
            if sq_row is not None
            else -1.0
        ),
        "squishy_ball_dt300_dat_phys_survived": (
            float(not sq_phys_row["exploded"] and sq_phys_row["survived_frames"] == frames)
            if sq_phys_row is not None
            else -1.0
        ),
    }
    return rows, summary


def run_phase0_gate(
    ckpt_path: str,
    model_name: str,
    out_dir: Path,
    device: torch.device,
    *,
    K: int = 15,
    rollout_frames: int = 300,
    coupled_frames: int | None = None,
    hessian_interval: int = 1,
    skip_e2e: bool = False,
    skip_coupled: bool = False,
    skip_rollout: bool = False,
    examples_dir: Path | None = None,
    configs_dir: Path | None = None,
    require_official_assets: bool = False,
) -> dict:
    """Run all three locked Phase 0 gates and persist structured JSONL/CSV logs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    network = load_optimizer(ckpt_path, device)
    n_params = sum(p.numel() for p in network.parameters())

    e2e = benchmark_e2e_10k(network, device, K=K, hessian_interval=hessian_interval) if not skip_e2e else {"e2e_frame_ms_10k": -1.0}
    if not skip_e2e:
        (out_dir / f"e2e_10k_{model_name}.json").write_text(json.dumps(e2e, indent=2) + "\n")

    if not skip_coupled:
        c_rows, c_sum = evaluate_coupled_crucibles(
            model_name, network, device, k_override=K, frames_override=coupled_frames,
        )
        c_stem = out_dir / f"coupled_ood_{model_name}"
        with c_stem.with_suffix(".jsonl").open("w", encoding="utf-8") as fh:
            for r in c_rows:
                fh.write(json.dumps(r) + "\n")
        with c_stem.with_suffix(".csv").open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(c_rows[0].keys()))
            w.writeheader()
            w.writerows(c_rows)
    else:
        c_sum: dict = {"coupled_ood_gm": -1.0, "coupled_exploded": 0, "coupled_total": 0, "by_combination_gm": {}}

    if not skip_rollout:
        r_rows, r_sum = evaluate_rollout_300f(
            model_name, network, device, frames=rollout_frames, K=K,
            examples_dir=examples_dir, configs_dir=configs_dir,
            require_official_assets=require_official_assets,
        )
        r_stem = out_dir / f"rollout_{rollout_frames}f_{model_name}"
        with r_stem.with_suffix(".jsonl").open("w", encoding="utf-8") as fh:
            for r in r_rows:
                fh.write(json.dumps(r) + "\n")
        with r_stem.with_suffix(".csv").open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(r_rows[0].keys()))
            w.writeheader()
            w.writerows(r_rows)
    else:
        r_sum: dict = {"rollout_300f_survival": -1.0, "rollout_300f_survived_scenes": 0, "rollout_300f_total_scenes": 0}

    gate_record = {
        "model": model_name,
        "ckpt": str(ckpt_path),
        "params": n_params,
        "K": K,
        "hessian_interval": int(hessian_interval),
        # Mandatory three scaling-plan gate columns:
        "e2e_frame_ms_10k": float(e2e.get("e2e_frame_ms_10k", -1.0)),
        "coupled_ood_gm": float(c_sum.get("coupled_ood_gm", -1.0)),
        "rollout_300f_survival": float(r_sum.get("rollout_300f_survival", -1.0)),
        # Supporting diagnostics:
        "e2e_eager_ms_10k": float(e2e.get("e2e_eager_ms_10k", -1.0)),
        "nn_fused_ms_10k": float(e2e.get("nn_fused_ms", -1.0)),
        "warp_grad_ms_10k": float(e2e.get("warp_grad_ms", -1.0)),
        "warp_hess_ms_10k": float(e2e.get("warp_hess_ms", -1.0)),
        "dat_contact_ms_10k": float(e2e.get("dat_contact_ms", -1.0)),
        "amg_build_ms_10k": float(e2e.get("amg_build_ms", -1.0)),
        "coupled_exploded": int(c_sum.get("coupled_exploded", 0)),
        "coupled_total": int(c_sum.get("coupled_total", 0)),
        "rollout_300f_survived": int(r_sum.get("rollout_300f_survived_scenes", 0)),
        "rollout_300f_total": int(r_sum.get("rollout_300f_total_scenes", 0)),
        "squishy_ball_dt60_survived": float(r_sum.get("squishy_ball_dt60_survived", -1.0)),
    }
    for combo, val in c_sum.get("by_combination_gm", {}).items():
        gate_record[f"coupled_gm_{combo}"] = float(val)

    # Append to gate_summary.jsonl and rebuild gate_summary.csv
    jsonl_path = out_dir / "gate_summary.jsonl"
    with jsonl_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(gate_record) + "\n")
    all_records = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    fieldnames = list(dict.fromkeys(k for rec in all_records for k in rec.keys()))
    with (out_dir / "gate_summary.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_records)
    return gate_record


def main() -> None:
    p = argparse.ArgumentParser(description="Run Phase 0 Unified Scaling Gate (E2E 10k + 20 Coupled OOD + 300f Rollout).")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--name", type=str, required=True)
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--k", type=int, default=15)
    p.add_argument("--rollout-frames", type=int, default=300)
    p.add_argument("--hessian-interval", type=int, default=1,
                   help="Lagged Hessian: recompute the 3x3 block Hessian every N iterations (default 1 = exact).")
    p.add_argument("--coupled-frames", type=int, default=None)
    p.add_argument("--skip-e2e", action="store_true")
    p.add_argument("--skip-coupled", action="store_true")
    p.add_argument("--skip-rollout", action="store_true")
    p.add_argument("--examples-dir", type=str, default=None)
    p.add_argument("--configs-dir", type=str, default=None)
    p.add_argument("--require-official-assets", action="store_true")
    p.add_argument("--device", type=str, default="cuda")
    args = p.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    rec = run_phase0_gate(
        args.ckpt,
        args.name,
        Path(args.out),
        device,
        K=args.k,
        rollout_frames=args.rollout_frames,
        coupled_frames=args.coupled_frames,
        hessian_interval=args.hessian_interval,
        skip_e2e=args.skip_e2e,
        skip_coupled=args.skip_coupled,
        skip_rollout=args.skip_rollout,
        examples_dir=Path(args.examples_dir) if args.examples_dir else None,
        configs_dir=Path(args.configs_dir) if args.configs_dir else None,
        require_official_assets=args.require_official_assets,
    )
    print(json.dumps(rec, indent=2), flush=True)


if __name__ == "__main__":
    main()
