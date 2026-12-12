#!/usr/bin/env python3
"""Phase-by-Phase 16.67ms (60Hz) CUDA-Event Profiler for Dynamic Rigid-Deformable HOI Steps (PROB-007).

Measures exact GPU wall-clock time per phase using ``torch.cuda.Event(enable_timing=True)``:
  - Broadphase  (Detector / BodyDAT.detect / body_query)
  - IPC Eval    (eval_f32: energy + gradient + elastic/contact 3x3 block Hessian6)
  - SA-AMG      (SA-AMG surrogate build + V-cycle/CG preconditioning)
  - GNN         (Multigrid GNN message passing + Krylov subspace + heads)
  - DAT         (BodyDAT.project Eager vs BodyDATGraph zero-sync CUDA Graph replay)
  - Other       (inertial prediction, history bookkeeping, pin enforcement)

Also optionally profiles the packed multi-environment ``BatchedHOIEngine`` (B=1, 16, 64).

Usage::
    PYTHONPATH=src .venv/bin/python scripts/profile_hoi_step.py \\
        --scenes manip_cloth_pinch_lift hoi_synth_1500 tier4_cloth_76k_60hz \\
        --K 8 15 --steps 6 --warmup 2 --json-out /tmp/hoi_profile.json
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from nedo.bench_hoi.eval_hoi import DynamicContactLearnedNeDOSolver
from nedo.bench_hoi.scenes_hoi import L2_MVP_SCENE_IDS, build_hoi_scene
from nedo.bench_v2.manifest import SceneManifest
from nedo.bench_v2.problem import BenchProblem, ClothIPCProblem, FrameControl, StepContext
from nedo.bench_v2.scenes_batch1 import build_scene
from nedo.checkpoint import load_optimizer
from nedo.collision.joint import BodyDAT, BodyDATGraph, JointBodyConfig
from nedo.config import Material, PhysicsConfig, SolverConfig
from nedo.frontier_scenes.tier4_scale import TIER4_BUILDERS, build_tier4_scene
from nedo.model import ModelBuilder
from nedo.nn import build_graph as build_foundation_graph
from nedo.nn import build_optimizer, fused_backend
from nedo.nn.fused import FusedMultigridOptimizer
from nedo.state import History

BUDGET_60HZ_MS = 1000.0 / 60.0  # 16.6667 ms


@dataclass
class PhaseProfileRow:
    scene_id: str
    backend: str
    device_name: str
    num_nodes: int
    K: int
    steps_measured: int
    broadphase_ms: float
    ipc_eval_ms: float
    sa_amg_ms: float
    gnn_ms: float
    dat_eager_ms: float
    dat_graph_ms: float | None
    other_ms: float
    total_ms: float
    total_with_dat_graph_ms: float | None
    hz: float
    hz_with_dat_graph: float | None
    pct_of_16_6ms: float
    meets_60hz: bool
    peak_mem_mb: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _cuda_time_call(device: torch.device, fn, *args, **kwargs):
    if device.type == "cuda":
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        out = fn(*args, **kwargs)
        e.record()
        return out, (s, e)
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return out, dt_ms


def _elapsed_ms(token: Any) -> float:
    if isinstance(token, tuple):
        s, e = token
        return float(s.elapsed_time(e))
    return float(token)


def _build_synthetic_hoi_1500(device: torch.device, *, grid_n: int = 39) -> ClothIPCProblem:
    """Build a ~1.5k-node dynamic rigid-deformable Cloth+BodyDAT+IPC HOI profiling scene."""
    xs = torch.linspace(-0.18, 0.18, grid_n, device=device, dtype=torch.float32)
    zs = torch.linspace(-0.18, 0.18, grid_n, device=device, dtype=torch.float32)
    gx, gz = torch.meshgrid(xs, zs, indexing="ij")
    rest = torch.stack((gx, torch.zeros_like(gx), gz), dim=-1).reshape(-1, 3)

    faces_list: list[list[int]] = []
    for i in range(grid_n - 1):
        for j in range(grid_n - 1):
            v00 = i * grid_n + j
            v10 = (i + 1) * grid_n + j
            v01 = i * grid_n + (j + 1)
            v11 = (i + 1) * grid_n + (j + 1)
            faces_list.append([v00, v11, v10])
            faces_list.append([v00, v01, v11])
    faces = torch.tensor(faces_list, dtype=torch.long, device=device)

    pinned = torch.zeros(len(rest), dtype=torch.bool, device=device)
    pinned[0] = True
    pinned[grid_n - 1] = True
    pinned[(grid_n - 1) * grid_n] = True
    pinned[grid_n * grid_n - 1] = True

    dt = 1.0 / 60.0
    phys = PhysicsConfig(
        dt=dt,
        gravity=-9.81,
        body_contact_radius=0.0025,
        body_contact_stiffness=1.0e5,
        cloth_contact_radius=0.002,
        cloth_contact_stiffness=5.0e4,
        contact_model="ipc",
    )
    mat = Material(density=0.25, tri_ke=5.0e3, tri_ka=5.0e3, edge_ke=0.5, friction=0.45)
    model = ModelBuilder(rest, faces, pinned=pinned).build(mat, phys)

    # Two moving rigid gripper fingers (box prisms) pinching and lifting the central cloth patch.
    def _box_mesh(cx: float, cy: float, cz: float, hx: float, hy: float, hz: float):
        v = torch.tensor(
            [
                [cx - hx, cy - hy, cz - hz],
                [cx + hx, cy - hy, cz - hz],
                [cx + hx, cy + hy, cz - hz],
                [cx - hx, cy + hy, cz - hz],
                [cx - hx, cy - hy, cz + hz],
                [cx + hx, cy - hy, cz + hz],
                [cx + hx, cy + hy, cz + hz],
                [cx - hx, cy + hy, cz + hz],
            ],
            dtype=torch.float32,
            device=device,
        )
        f = torch.tensor(
            [
                [0, 2, 1], [0, 3, 2],
                [4, 5, 6], [4, 6, 7],
                [0, 1, 5], [0, 5, 4],
                [2, 3, 7], [2, 7, 6],
                [0, 4, 7], [0, 7, 3],
                [1, 2, 6], [1, 6, 5],
            ],
            dtype=torch.long,
            device=device,
        )
        return v, f

    v_bot, f_bot = _box_mesh(0.0, -0.008, 0.0, 0.04, 0.005, 0.04)
    v_top, f_top = _box_mesh(0.0, +0.008, 0.0, 0.04, 0.005, 0.04)
    body_rest = torch.cat((v_bot, v_top), dim=0)
    body_faces = torch.cat((f_bot, f_top + len(v_bot)), dim=0)

    def body_fn(t: float) -> torch.Tensor:
        out = body_rest.clone()
        close = min(0.0022, 0.012 * t)
        lift = max(0.0, 0.04 * (t - 0.15))
        out[: len(v_bot), 1] += close + lift
        out[len(v_bot) :, 1] += -close + lift
        return out

    manifest = SceneManifest(
        scene_id="hoi_synth_1500",
        tier=2,
        group="manip",
        stress_axes=("contact_codim", "dat_stress"),
        seed=0,
        dt=dt,
        num_frames=60,
        energy_contract="ipc_cloth",
        dat_enabled=True,
        mesh_params={"grid_n": grid_n, "num_nodes": int(len(rest))},
        material_params={"query_radius": 0.02, "dat_gamma": 0.85, "friction": 0.45},
        kinematic_fn="dual_gripper_pinch_lift",
        snapshot_frames=(0, 20, 40, 59),
        implemented=True,
    )
    scfg = SolverConfig(query_radius=0.02, dat_gamma=0.85)
    return ClothIPCProblem(
        manifest=manifest,
        model=model,
        solver_config=scfg,
        body_faces=body_faces,
        body_at=body_fn,
        moving_body=True,
        rigid_component_slices=[slice(0, len(v_bot)), slice(len(v_bot), len(body_rest))],
        initial_positions=rest.clone(),
        initial_velocity=torch.zeros_like(rest),
    )


def _load_or_build_network(ckpt_path: str | None, device: torch.device, *, force_sa_amg: bool = False):
    if (not force_sa_amg) and ckpt_path is not None and Path(ckpt_path).is_file():
        net = load_optimizer(str(ckpt_path), device)
        net.eval()
        return net, Path(ckpt_path).stem
    # Default canonical foundation checkpoint unless --force-sa-amg is specified.
    default_ckpt = Path("checkpoints/2026-12-10-foundation-v2-w128.pt")
    if (not force_sa_amg) and default_ckpt.is_file():
        net = load_optimizer(str(default_ckpt), device)
        net.eval()
        return net, default_ckpt.stem
    torch.manual_seed(0)
    net = build_optimizer(
        width=128,
        depth=1,
        initial_scale=1e-4,
        multigrid=True,
        coarse_depth=2,
        coarse_levels=2,
        post_smooth=True,
        per_vertex_scale=True,
        local_features=True,
        latent_dim=16,
        max_log_scale=0.0,
        hessian_features="diag3x3",
        coarsen_mode="stiffness_twin_amg",
        offset_min=-5.0,
        offset_max=1.0,
        coarse_skip=True,
        interface_features=True,
        spectral_film=True,
        secant_momentum=True,
        hessian_frame=True,
        stiff_msg=True,
        rodrigues_coarse=True,
        conserve_momentum=True,
        geom_features=True,
        zero_dir_bias=True,
        krylov_dim=12,
        krylov_pre_residual=True,
        krylov_res_encoder=True,
        sa_amg_precond=True,
        sa_amg_nn_residual=0.0,
    ).to(device).eval()
    return net, "v2_sa_amg_w128_init"


def _build_profile_scene(scene_id: str, device: torch.device, scale: float) -> BenchProblem:
    if scene_id == "hoi_synth_1500":
        return _build_synthetic_hoi_1500(device)
    if scene_id in TIER4_BUILDERS:
        return build_tier4_scene(scene_id, device=device, scale=scale)
    return build_scene(scene_id, device=device)


@torch.no_grad()
def _measure_sa_amg_share(runner: Any, net: Any, kwargs: dict[str, Any], device: torch.device) -> float:
    """Measure exact GPU fraction of solver step spent in SA-AMG vs GNN without mutating core files."""
    if not bool(getattr(net, "sa_amg_precond", False)):
        return 0.0
    if device.type != "cuda":
        return 0.0
    if not isinstance(runner, FusedMultigridOptimizer) or not runner.has_sa_amg:
        return 0.0

    # Temporarily wrap SA-AMG sub-methods on this runner instance during one non-graph forward pass.
    orig_pre = runner._sa_amg_pre_gate_io
    orig_bld = runner._sa_amg_build_surrogate_io
    orig_slv = runner._sa_amg_solve_only_io
    sa_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []

    def _wrap(fn):
        def _wrapped(*a, **kw):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            res = fn(*a, **kw)
            e.record()
            sa_events.append((s, e))
            return res
        return _wrapped

    has_pos = kwargs.get("positions") is not None
    hist = kwargs["history"]
    has_hist_pos = hist.positions is not None
    has_inertia = kwargs.get("inertia_diag") is not None

    snap = runner._snapshot_io()
    try:
        runner._copy_inputs_to_io(
            kwargs["gradient"],
            hist,
            kwargs["pinned"],
            kwargs.get("hessian6"),
            kwargs.get("inertia_diag"),
            kwargs.get("positions"),
        )
        runner._sa_amg_pre_gate_io = _wrap(orig_pre)
        runner._sa_amg_build_surrogate_io = _wrap(orig_bld)
        runner._sa_amg_solve_only_io = _wrap(orig_slv)

        s_tot = torch.cuda.Event(enable_timing=True)
        e_tot = torch.cuda.Event(enable_timing=True)
        s_tot.record()
        runner._forward_io(has_pos=has_pos, has_hist_pos=has_hist_pos, has_inertia=has_inertia)
        e_tot.record()
        torch.cuda.synchronize(device)
        tot_ms = max(float(s_tot.elapsed_time(e_tot)), 1e-6)
        sa_ms = sum(float(s.elapsed_time(e)) for s, e in sa_events)
        return float(max(0.0, min(1.0, sa_ms / tot_ms)))
    finally:
        runner._sa_amg_pre_gate_io = orig_pre
        runner._sa_amg_build_surrogate_io = orig_bld
        runner._sa_amg_solve_only_io = orig_slv
        runner._restore_io(snap)


@torch.no_grad()
def profile_scene(
    scene_id: str,
    net: Any,
    device: torch.device,
    *,
    K: int = 15,
    warmup_steps: int = 2,
    measure_steps: int = 6,
    scale: float = 1.0,
    use_fused: bool = True,
) -> PhaseProfileRow:
    problem = _build_profile_scene(scene_id, device, scale)
    is_cuda = device.type == "cuda" and torch.cuda.is_available()

    # Build solver graph + fused runner
    ctx0 = problem.prepare_step(problem.initial_positions, problem.initial_body(), problem.control_at(0))
    _, _, h_rest = problem.eval_f32(
        problem.initial_positions, problem.initial_positions, problem.initial_positions, ctx0,
        need_energy=False, need_grad=False, need_hess=True,
    )
    assert h_rest is not None
    v_stiff = ((h_rest[:, 0] + h_rest[:, 1] + h_rest[:, 2]) / 3.0).clamp_min(1e-6)
    graph = build_foundation_graph(
        problem.adjacency,
        problem.num_nodes,
        multigrid=getattr(net, "multigrid", False),
        coarse_levels=getattr(net, "coarse_levels", 2),
        coarsen_mode=getattr(net, "coarsen_mode", "fixed"),
        target_coarsen_ratio=getattr(net, "target_coarsen_ratio", 10.0),
        vertex_stiffness=v_stiff,
        amg_ratio_threshold=getattr(net, "amg_ratio_threshold", 10.0),
    )
    runner: Any = net
    backend = "eager_pytorch"
    if use_fused and is_cuda:
        cls = fused_backend(net, graph)
        if cls is not None:
            runner = cls(net, graph, problem.num_nodes)
            backend = "fused_triton_graph"

    use_hess = getattr(net, "hessian_features", "none") != "none"
    max_log_scale: float | None = None
    if problem.dat_enabled:
        q_r = float(problem.manifest.material_params.get("query_radius", 0.02))
        gam = float(problem.manifest.material_params.get("dat_gamma", 0.85))
        max_log_scale = math.log(0.5 * gam * q_r)

    x = problem.initial_positions.float().clone()
    v = problem.initial_velocity.float().clone()
    b0 = problem.initial_body()
    b_cur = b0.float().clone() if b0 is not None else None
    history = net.initial_history(x[None])
    pinned = problem.pinned

    # Optional BodyDATGraph side-by-side benchmark when problem uses BodyDAT
    dat_graph_runner: BodyDATGraph | None = None
    if is_cuda and isinstance(problem, ClothIPCProblem) and problem.body_faces is not None and b_cur is not None:
        bdat_g = BodyDAT(
            problem.model,
            b_cur.clone(),
            problem.body_faces,
            problem.solver_config,
            JointBodyConfig(refresh_interval=None, self_contact=False),
        )
        bdat_g.detect(bdat_g.pack(x, b_cur))
        assert bdat_g.snapshot is not None
        n_vt = int(bdat_g.snapshot.contacts.vertex_ids.numel())
        n_ee = int(bdat_g.snapshot.contacts.edge_a.numel())
        dat_graph_runner = BodyDATGraph(
            bdat_g, x, b_cur, max_vt=max(8192, n_vt * 4), max_ee=max(8192, n_ee * 4),
        )

    if is_cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    broad_list: list[float] = []
    eval_list: list[float] = []
    sa_list: list[float] = []
    gnn_list: list[float] = []
    dat_e_list: list[float] = []
    dat_g_list: list[float] = []
    other_list: list[float] = []
    sa_share: float | None = None

    total_steps = warmup_steps + measure_steps
    for step_idx in range(total_steps):
        frame = step_idx % max(1, problem.manifest.num_frames)
        ctrl: FrameControl = problem.control_at(frame)
        is_meas = step_idx >= warmup_steps

        broad_toks: list[Any] = []
        eval_toks: list[Any] = []
        net_toks: list[Any] = []
        dat_e_toks: list[Any] = []
        dat_g_toks: list[Any] = []
        other_toks: list[Any] = []

        # 1. Inertial prediction
        inertial, tok = _cuda_time_call(device, problem.predict, x, v, ctrl)
        other_toks.append(tok)

        # 2. Broadphase (prepare_step builds BodyDAT / Detector spatial hash + body_query)
        ctx: StepContext
        ctx, tok = _cuda_time_call(device, problem.prepare_step, x, b_cur, ctrl)
        broad_toks.append(tok)

        b_tgt = ctrl.body_next.to(device=device, dtype=torch.float32) if ctrl.body_next is not None else b_cur

        # Initial candidate projection
        def _init_cand(inert_t, ctrl_t, x_t, b_t, ctx_t):
            x_prop = inert_t.float().clone()
            if ctrl_t.pin_targets is not None and bool(pinned.any()):
                x_prop[pinned] = ctrl_t.pin_targets.to(device=device, dtype=torch.float32)
            if not problem.dat_enabled:
                return x_prop, b_t
            proj = problem.project_dat(x_prop, x_t, b_t, b_t, ctx_t)
            return proj.positions, (b_t if proj.body_positions is None else proj.body_positions)

        (cand, b_pos), tok = _cuda_time_call(device, _init_cand, inertial, ctrl, x, b_cur, ctx)
        (dat_e_toks if problem.dat_enabled else other_toks).append(tok)

        for it in range(K):
            # IPC / Elastic Eval (grad + hess6)
            (_, grad, h6), tok = _cuda_time_call(
                device,
                problem.eval_f32,
                cand,
                inertial,
                x,
                ctx,
                need_energy=False,
                need_grad=True,
                need_hess=use_hess,
            )
            assert grad is not None
            eval_toks.append(tok)

            kwargs: dict[str, Any] = {
                "gradient": grad[None],
                "history": history,
                "pinned": pinned,
                "graph": graph,
                "positions": cand[None],
            }
            if use_hess:
                kwargs["hessian6"] = h6
                kwargs["inertia_diag"] = problem.inertia_diag

            if is_meas and sa_share is None and it == 0:
                sa_share = _measure_sa_amg_share(runner, net, kwargs, device)

            # Solver step (SA-AMG + GNN)
            (upd, next_hist), tok = _cuda_time_call(device, runner, **kwargs)
            net_toks.append(tok)

            def _apply_upd(c_t, u_t, ctrl_t):
                dx = u_t[0].masked_fill(pinned[:, None], 0.0)
                xp = c_t + dx
                if ctrl_t.pin_targets is not None and bool(pinned.any()):
                    xp[pinned] = c_t[pinned]
                return xp

            x_prop, tok = _cuda_time_call(device, _apply_upd, cand, upd, ctrl)
            other_toks.append(tok)

            if problem.dat_enabled:
                if dat_graph_runner is not None and ctx.body_dat is not None and b_pos is not None and b_tgt is not None:
                    snap_live = ctx.body_dat.snapshot
                    if snap_live is not None:
                        _, gtok = _cuda_time_call(
                            device,
                            dat_graph_runner.replay,
                            cand,
                            b_pos,
                            x_prop,
                            b_tgt,
                            snapshot=snap_live,
                        )
                        dat_g_toks.append(gtok)

                proj, tok = _cuda_time_call(device, problem.project_dat, x_prop, cand, b_pos, b_tgt, ctx)
                dat_e_toks.append(tok)
                x_new = proj.positions
                b_pos = proj.body_positions
                ls = next_hist.log_scale if max_log_scale is None else next_hist.log_scale.clamp_max(max_log_scale)
                history = History(
                    next_hist.last_gradient,
                    (x_new - cand)[None],
                    ls,
                    next_hist.latent,
                    positions=x_new[None] if next_hist.positions is not None else None,
                    ext_force_seen=next_hist.ext_force_seen,
                    krylov_s=next_hist.krylov_s,
                    krylov_y=next_hist.krylov_y,
                    krylov_valid=next_hist.krylov_valid,
                    krylov_ptr=next_hist.krylov_ptr,
                )
            else:
                x_new = x_prop
                history = next_hist
            cand = x_new

        if is_cuda:
            torch.cuda.synchronize(device)

        if is_meas:
            b_ms = sum(_elapsed_ms(t) for t in broad_toks)
            e_ms = sum(_elapsed_ms(t) for t in eval_toks)
            n_ms = sum(_elapsed_ms(t) for t in net_toks)
            de_ms = sum(_elapsed_ms(t) for t in dat_e_toks)
            dg_ms = sum(_elapsed_ms(t) for t in dat_g_toks) if dat_g_toks else None
            o_ms = sum(_elapsed_ms(t) for t in other_toks)
            share = 0.0 if sa_share is None else sa_share
            broad_list.append(b_ms)
            eval_list.append(e_ms)
            sa_list.append(n_ms * share)
            gnn_list.append(n_ms * (1.0 - share))
            dat_e_list.append(de_ms)
            if dg_ms is not None:
                dat_g_list.append(dg_ms)
            other_list.append(o_ms)

        v = (cand - x) / problem.dt
        x = cand
        b_cur = b_pos

    peak_mem_mb = 0.0
    dev_name = "cpu"
    if is_cuda:
        torch.cuda.synchronize(device)
        peak_mem_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
        idx = 0 if device.index is None else int(device.index)
        dev_name = str(torch.cuda.get_device_name(idx))

    broad_p50 = float(np.median(broad_list))
    eval_p50 = float(np.median(eval_list))
    sa_p50 = float(np.median(sa_list))
    gnn_p50 = float(np.median(gnn_list))
    dat_e_p50 = float(np.median(dat_e_list))
    dat_g_p50 = float(np.median(dat_g_list)) if dat_g_list else None
    other_p50 = float(np.median(other_list))
    total_ms = broad_p50 + eval_p50 + sa_p50 + gnn_p50 + dat_e_p50 + other_p50
    total_graph_ms = (
        broad_p50 + eval_p50 + sa_p50 + gnn_p50 + dat_g_p50 + other_p50
        if dat_g_p50 is not None
        else None
    )
    return PhaseProfileRow(
        scene_id=scene_id,
        backend=backend,
        device_name=dev_name,
        num_nodes=int(problem.num_nodes),
        K=int(K),
        steps_measured=len(eval_list),
        broadphase_ms=broad_p50,
        ipc_eval_ms=eval_p50,
        sa_amg_ms=sa_p50,
        gnn_ms=gnn_p50,
        dat_eager_ms=dat_e_p50,
        dat_graph_ms=dat_g_p50,
        other_ms=other_p50,
        total_ms=total_ms,
        total_with_dat_graph_ms=total_graph_ms,
        hz=1000.0 / max(total_ms, 1e-6),
        hz_with_dat_graph=(1000.0 / max(total_graph_ms, 1e-6)) if total_graph_ms is not None else None,
        pct_of_16_6ms=100.0 * total_ms / BUDGET_60HZ_MS,
        meets_60hz=total_ms <= BUDGET_60HZ_MS,
        peak_mem_mb=peak_mem_mb,
    )


def format_markdown_table(rows: list[PhaseProfileRow]) -> str:
    lines = [
        "| Scene | Nodes | K | Broadphase (ms) | IPC Eval (ms) | SA-AMG (ms) | GNN (ms) | DAT Eager (ms) | DAT Graph (ms) | Other (ms) | Total (ms) | Hz | % of 16.67ms | Peak VRAM (MB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        dg = f"{r.dat_graph_ms:.3f}" if r.dat_graph_ms is not None else "—"
        lines.append(
            f"| `{r.scene_id}` | {r.num_nodes} | {r.K} | {r.broadphase_ms:.3f} | {r.ipc_eval_ms:.3f} | "
            f"{r.sa_amg_ms:.3f} | {r.gnn_ms:.3f} | {r.dat_eager_ms:.3f} | {dg} | {r.other_ms:.3f} | "
            f"**{r.total_ms:.3f}** | {r.hz:.1f} | {r.pct_of_16_6ms:.1f}% | {r.peak_mem_mb:.1f} |"
        )
    return "\n".join(lines)


@dataclass
class BenchHOIProfileRow:
    scene_id: str
    backend: str
    device_name: str
    num_nodes: int
    K: int
    frames_measured: int
    p50_ms: float
    p95_ms: float
    mean_ms: float
    hz_p50: float
    meets_60hz_p50: bool
    meets_60hz_p95: bool
    eval_ms_iter: float
    v2_ms_iter: float
    amg_ms_iter: float
    dat_arm_ms_iter: float
    peak_mem_mb: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@torch.no_grad()
def profile_bench_hoi_scene(
    scene_id: str,
    net: Any,
    device: torch.device,
    *,
    K: int = 8,
    use_cuda_graph: bool = True,
) -> BenchHOIProfileRow:
    """Profile end-to-end two-way rigid-soft HOI step wall-time + per-iter breakdown on ``bench_hoi``."""
    prob = build_hoi_scene(scene_id, device=device)
    solver = DynamicContactLearnedNeDOSolver(
        net,
        device,
        use_cuda_graph=(use_cuda_graph and device.type == "cuda"),
    )
    solver.reset_scene(prob)
    is_cuda = device.type == "cuda" and torch.cuda.is_available()
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)

    x = prob.initial_positions.float().clone()
    v = prob.initial_velocity.float().clone()
    w_ms: list[float] = []
    n_frames = int(prob.manifest.num_frames)
    for f in range(n_frames):
        ctrl = prob.control_at(f)
        ctx = prob.prepare_step(x, None, ctrl)
        out = solver.solve_step(prob, x, v, None, ctrl, ctx, K=K)
        w_ms.append(float(out.wall_ms))
        v = (out.positions - x) / prob.dt
        x = out.positions

    arr = np.asarray(w_ms, dtype=np.float64)
    p50_ms = float(np.percentile(arr, 50))
    p95_ms = float(np.percentile(arr, 95))
    mean_ms = float(arr.mean())

    eval_ms = 0.0
    v2_ms = 0.0
    amg_ms = 0.0
    dat_arm_ms = 0.0
    if is_cuda and solver._graph_exec is not None:
        from nedo.nn.dynamic_contact_amg import dynamic_contact_sa_amg_step

        ge = solver._graph_exec
        eng = ge.engine
        runner = ge.runner
        hist = ge.static_history
        graph = solver.graph
        bb = runner._get_v2_backbone(graph, prob.num_nodes)

        def _graph_bench(fn, n_rep: int = 15) -> float:
            fn()
            torch.cuda.synchronize(device)
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg):
                fn()
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for _ in range(n_rep):
                cg.replay()
            torch.cuda.synchronize(device)
            return (time.perf_counter() - t0) * 1000.0 / float(n_rep)

        eval_ms = _graph_bench(lambda: eng.eval_and_pack(ge.cand, ge.i64, ge.c64, ge.targets64))
        if bb is not None:
            v2_ms = _graph_bench(
                lambda: bb.run_stages_0_to_3(eng.grad32[None], hist, prob.pinned, eng.hess6_32, prob.inertia_diag, ge.cand)
            )
        amg_ms = _graph_bench(
            lambda: dynamic_contact_sa_amg_step(
                raw_gradient=eng.grad32,
                hessian6=eng.hess6_32,
                inertia_diag=prob.inertia_diag,
                pinned=prob.pinned,
                graph=graph,
                x_rest=None if hist.positions is None else hist.positions[0],
                S_m=hist.krylov_s,
                Y_m=hist.krylov_y,
                valid=hist.krylov_valid,
                ptr=hist.krylov_ptr,
                is_frame_boundary=torch.zeros((), dtype=torch.bool, device=device),
                cache=runner._cache,
                contact_pack=ge.static_cpack,
                live_positions=ge.cand,
                u_nn=eng.grad32,
                nn_residual_scale=float(getattr(net, "sa_amg_nn_residual", 0.0)),
            )
        )
        dat_arm_ms = _graph_bench(
            lambda: eng.project_dat_and_armijo_into(
                ge.cand, ge.cand, ge.i64, ge.c64, ge.targets64, ge.cand_next, ge.h_last_upd, use_line_search=True
            )
        )

    peak_mem_mb = 0.0
    dev_name = "cpu"
    if is_cuda:
        torch.cuda.synchronize(device)
        peak_mem_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
        idx = 0 if device.index is None else int(device.index)
        dev_name = str(torch.cuda.get_device_name(idx))

    return BenchHOIProfileRow(
        scene_id=scene_id,
        backend="cuda_graph_fused" if (use_cuda_graph and is_cuda) else "eager_python",
        device_name=dev_name,
        num_nodes=int(prob.num_nodes),
        K=int(K),
        frames_measured=n_frames,
        p50_ms=p50_ms,
        p95_ms=p95_ms,
        mean_ms=mean_ms,
        hz_p50=1000.0 / max(p50_ms, 1e-6),
        meets_60hz_p50=p50_ms <= BUDGET_60HZ_MS,
        meets_60hz_p95=p95_ms <= BUDGET_60HZ_MS,
        eval_ms_iter=eval_ms,
        v2_ms_iter=v2_ms,
        amg_ms_iter=amg_ms,
        dat_arm_ms_iter=dat_arm_ms,
        peak_mem_mb=peak_mem_mb,
    )


def format_bench_hoi_markdown_table(rows: list[BenchHOIProfileRow]) -> str:
    lines = [
        "| Scene | Nodes | K | Backend | p50 (ms) | p95 (ms) | Mean (ms) | Hz (p50) | 60Hz (p50/p95) | Eval/it | V2/it | AMG/it | DAT+LS/it | Peak VRAM (MB) |",
        "|---|---:|---:|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        g60 = f"{'PASS' if r.meets_60hz_p50 else 'OVER'}/{'PASS' if r.meets_60hz_p95 else 'OVER'}"
        lines.append(
            f"| `{r.scene_id}` | {r.num_nodes} | {r.K} | `{r.backend}` | **{r.p50_ms:.2f}** | {r.p95_ms:.2f} | "
            f"{r.mean_ms:.2f} | {r.hz_p50:.1f} | {g60} | {r.eval_ms_iter:.2f} | {r.v2_ms_iter:.2f} | "
            f"{r.amg_ms_iter:.2f} | {r.dat_arm_ms_iter:.2f} | {r.peak_mem_mb:.1f} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase-by-Phase 16.6ms CUDA-Event Profiler for NeDO-HOI (PROB-007)")
    ap.add_argument(
        "--scenes",
        nargs="+",
        default=["manip_cloth_pinch_lift", "hoi_synth_1500", "tier4_cloth_76k_60hz"],
        help="Scene IDs to profile (supports both bench_v2/tier4 and bench_hoi L2-MVP scene IDs)",
    )
    ap.add_argument(
        "--bench-hoi",
        action="store_true",
        help="Profile all 4 bench_hoi L2-MVP two-way rigid-soft HOI scenes using DynamicContactLearnedNeDOSolver",
    )
    ap.add_argument("--K", nargs="+", type=int, default=[8, 15], help="Solver iteration budgets K")
    ap.add_argument("--checkpoint", type=str, default=None, help="Optional NeDO optimizer checkpoint path")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--scale", type=float, default=1.0, help="Scale factor for Tier-4 scenes (0, 1]")
    ap.add_argument("--no-fused", action="store_true", help="Disable FusedMultigridOptimizer / CUDA Graph executor")
    ap.add_argument("--force-sa-amg", action="store_true", help="Use SA-AMG+Krylov V2 architecture (w=128)")
    ap.add_argument("--profile-batched", action="store_true", help="Also benchmark BatchedHOIEngine B=1,16,64")
    ap.add_argument("--profile-batched-nn", action="store_true", help="Also benchmark packed MultigridOptimizer B=1,16")
    ap.add_argument("--json-out", type=str, default=None, help="Optional path to write JSON report")
    args = ap.parse_args(argv)

    device = torch.device(args.device)
    net, ckpt_label = _load_or_build_network(args.checkpoint, device, force_sa_amg=args.force_sa_amg)
    rows: list[PhaseProfileRow] = []
    bench_hoi_rows: list[BenchHOIProfileRow] = []

    scene_list = list(L2_MVP_SCENE_IDS) if args.bench_hoi else list(args.scenes)
    for scene_id in scene_list:
        for k_val in args.K:
            if scene_id in L2_MVP_SCENE_IDS:
                bench_hoi_rows.append(
                    profile_bench_hoi_scene(
                        scene_id,
                        net,
                        device,
                        K=k_val,
                        use_cuda_graph=(not args.no_fused),
                    )
                )
            else:
                row = profile_scene(
                    scene_id,
                    net,
                    device,
                    K=k_val,
                    warmup_steps=args.warmup,
                    measure_steps=args.steps,
                    scale=args.scale,
                    use_fused=not args.no_fused,
                )
                rows.append(row)

    if bench_hoi_rows:
        print(f"# NeDO-HOI L2-MVP Real-Time 16.67ms Profile ({ckpt_label} on {bench_hoi_rows[0].device_name})")
        print()
        print(format_bench_hoi_markdown_table(bench_hoi_rows))
        print()
    if rows:
        print(f"# NeDO-HOI Phase-by-Phase 16.67ms Profiling Baseline ({ckpt_label} on {rows[0].device_name})")
        print()
        print(format_markdown_table(rows))

    batched_rows: list[dict[str, Any]] = []
    if args.profile_batched or args.profile_batched_nn:
        from nedo.nn.fused.batched_hoi import benchmark_batched_hoi

        print()
        print("## Packed Multi-Env BatchedHOIEngine Throughput (~1.5k nodes/env)")
        print()
        print("| Batch B | Nodes/Env | Total Nodes | K | Mode | Step p50 (ms) | Env-Hz (per env) | Total Env-Steps/s | Max Slot Drift (m) |")
        print("|---:|---:|---:|---:|---|---:|---:|---:|---:|")
        if args.profile_batched:
            for b_val in (1, 16, 64):
                for k_val in args.K:
                    res = benchmark_batched_hoi(
                        batch_size=b_val,
                        nodes_per_env=1521,
                        K=k_val,
                        device=device,
                        use_cuda_graph=(device.type == "cuda"),
                    )
                    batched_rows.append(res)
                    print(
                        f"| {res['batch_size']} | {res['nodes_per_env']} | {res['total_nodes']} | {res['K']} | "
                        f"`{res['mode']}` | **{res['step_ms_p50']:.3f}** | {res['env_hz']:.1f} | "
                        f"{res['total_env_steps_per_sec']:.1f} | {res['max_slot_drift_m']:.2e} |"
                    )
        if args.profile_batched_nn:
            for b_val in (1, 16):
                for k_val in args.K:
                    res = benchmark_batched_hoi(
                        batch_size=b_val,
                        nodes_per_env=1521,
                        K=k_val,
                        device=device,
                        use_cuda_graph=(device.type == "cuda"),
                        network=net,
                    )
                    batched_rows.append(res)
                    print(
                        f"| {res['batch_size']} | {res['nodes_per_env']} | {res['total_nodes']} | {res['K']} | "
                        f"`{res['mode']}` | **{res['step_ms_p50']:.3f}** | {res['env_hz']:.1f} | "
                        f"{res['total_env_steps_per_sec']:.1f} | {res['max_slot_drift_m']:.2e} |"
                    )

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "checkpoint": ckpt_label,
            "budget_60hz_ms": BUDGET_60HZ_MS,
            "bench_hoi": [r.to_dict() for r in bench_hoi_rows],
            "phases": [r.to_dict() for r in rows],
            "batched": batched_rows,
        }
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\n[profile_hoi_step] wrote JSON report -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
