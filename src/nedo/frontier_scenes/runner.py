"""Unified Evaluation Runner, Tier-4 60Hz Wall-Clock Telemetry & Markdown/JSON Reporter.

Provides strictly read-only shadow diagnostics for any candidate NPCO v2 checkpoint against:
  - NPCO v2 classical 2D control (`npco_v2_no_gnn`)
  - Block-Jacobi PCG (`baseline_block_jacobi_pcg`)
  - Damped Newton-CCD (`baseline_damped_newton_ccd`)

NEVER mutates `src/nedo/bench_v2/`, `research/EXPERIMENTS.jsonl`, or any locked cache.
"""
from __future__ import annotations

import json
import math
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..bench_v2.gates import GM_FLOOR, HARD_GATE_THRESHOLDS, _geomean
from ..bench_v2.problem import BenchProblem
from ..bench_v2.protocols import ProtocolAResult, ProtocolBResult, eval_protocol_a, eval_protocol_b
from ..bench_v2.reference import load_or_build_reference
from ..bench_v2.solvers import BenchSolver, BlockJacobiPCGSolver, DampedNewtonCCDSolver
from ..benchmark.adapter import NPCOv2BenchSolver
from ..solver.config import NPCOv2Config
from .manifest import (
    FRAME_BUDGET_60HZ_MS,
    FRONTIER_VERSION,
    TIER4_SCENE_IDS,
    WAVE3_SCENE_IDS,
    export_frontier_manifests,
    get_frontier_manifest,
)
from .tier4_scale import TIER4_BUILDERS, build_tier4_scene
from .wave3_frontier import WAVE3_BUILDERS, build_wave3_scene


def build_frontier_scene(
    scene_id: str,
    *,
    device: torch.device | str = "cuda",
    scale: float = 1.0,
) -> BenchProblem:
    """Build any Frontier Wave-3 or Tier-4 scene by `scene_id`."""
    if scene_id in TIER4_BUILDERS:
        return build_tier4_scene(scene_id, device=device, scale=scale)
    if scene_id in WAVE3_BUILDERS:
        return build_wave3_scene(scene_id, device=device)
    raise KeyError(
        f"Unknown frontier scene {scene_id!r}. Valid IDs: {(*TIER4_SCENE_IDS, *WAVE3_SCENE_IDS)}"
    )


def _git_sha() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short=12", "HEAD"], stderr=subprocess.DEVNULL)
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


def _device_label(device: torch.device) -> str:
    if device.type == "cuda" and torch.cuda.is_available():
        idx = 0 if device.index is None else int(device.index)
        return str(torch.cuda.get_device_name(idx))
    return "cpu"


def _precond_grad_norm(g: torch.Tensor, h6: torch.Tensor, free: torch.Tensor) -> float:
    if not bool(free.any()):
        return 0.0
    gf = g[free].double()
    hd = ((h6[free, 0] + h6[free, 1] + h6[free, 2]) / 3.0).double().clamp_min(1e-12).unsqueeze(-1)
    return float((gf * hd.rsqrt()).square().mean().sqrt().item())


def _solver_backend_info(solver: BenchSolver) -> tuple[str, list[int]]:
    if isinstance(solver, NPCOv2BenchSolver):
        oracle = solver._active_oracle
        dev_type = oracle.device.type if oracle is not None else "cpu"
        use_fused = bool(solver.cfg.use_fused_kernels) and dev_type == "cuda"
        if not solver.is_learned:
            backend = "npco_v2_no_gnn_fused" if use_fused else "npco_v2_no_gnn_eager"
        elif use_fused:
            backend = "npco_v2_fused_graph" if solver.cfg.use_core_cuda_graph else "npco_v2_fused"
        else:
            backend = "npco_v2_eager"
        tel = solver.last_telemetry
        if tel is not None and tel.tier1_escalations > 0:
            backend = f"{backend}+tier1"
        graph: Any = oracle.mesh_graph if oracle is not None else None
        level_nodes: list[int] = []
        cur: Any = graph
        while cur is not None:
            rp = getattr(cur, "row_ptr", None)
            if isinstance(rp, torch.Tensor) and rp.numel() >= 1:
                level_nodes.append(int(rp.numel()) - 1)
            cur = getattr(cur, "coarse", None)
        return backend, level_nodes
    if not solver.is_learned:
        return "classical", []
    return "eager_pytorch", []


# ---------------------------------------------------------------------------
# Tier-4 Real-Time 60Hz Scale Telemetry
# ---------------------------------------------------------------------------


@dataclass
class Tier4SolverMetrics:
    scene_id: str
    solver_name: str
    is_learned: bool
    backend: str
    num_nodes: int
    num_dofs: int
    scale: float
    K: int
    steps_measured: int
    exploded: bool
    nan_steps: int
    step_wall_ms_p50: float
    step_wall_ms_p95: float
    step_wall_ms_mean: float
    ms_per_iter: float
    budget_60hz_ms: float
    meets_60hz_p50: bool
    meets_60hz_p95: bool
    peak_mem_mb: float
    precond_grad_init_mean: float
    precond_grad_end_mean: float
    precond_grad_ratio_median: float
    energy_drop_mean: float
    amg_level_nodes: list[int] = field(default_factory=list)
    speedup_vs_pcg: float | None = None
    speedup_vs_newton: float | None = None
    speedup_eq_acc_vs_pcg: float | None = None
    speedup_eq_acc_vs_newton: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@torch.no_grad()
def evaluate_tier4_scene(
    problem: BenchProblem,
    solver: BenchSolver,
    *,
    K: int = 15,
    warmup_steps: int = 2,
    measure_steps: int = 8,
    newton_large_cap_steps: int = 2,
    newton_large_cap_k: int = 4,
) -> Tier4SolverMetrics:
    """Measure Tier-4 real-time 60Hz latency (p50/p95), ms/iter, peak VRAM, and residual stability."""
    device = problem.device
    free = ~problem.pinned
    is_cuda = device.type == "cuda" and torch.cuda.is_available()

    # For Newton-CG on >5k-node Tier-4 scenes, cap measured steps/K so exact HVP profiling finishes promptly
    eff_k = int(K)
    eff_warmup = int(warmup_steps)
    eff_steps = int(measure_steps)
    if isinstance(solver, DampedNewtonCCDSolver) and problem.num_nodes >= 5000:
        eff_k = min(eff_k, int(newton_large_cap_k))
        eff_warmup = min(eff_warmup, 1)
        eff_steps = min(eff_steps, int(newton_large_cap_steps))

    x = problem.initial_positions.float().clone()
    v = problem.initial_velocity.float().clone()
    b = problem.initial_body()
    b_cur = b.float().clone() if b is not None else None

    if is_cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    solver.reset_scene(problem)
    backend, amg_levels = _solver_backend_info(solver)

    wall_ms_samples: list[float] = []
    iters_samples: list[int] = []
    g0_samples: list[float] = []
    gk_samples: list[float] = []
    gr_samples: list[float] = []
    edrop_samples: list[float] = []
    exploded = False
    nan_steps = 0

    total_steps = eff_warmup + eff_steps
    for step_idx in range(total_steps):
        frame = step_idx % max(1, problem.manifest.num_frames)
        ctrl = problem.control_at(frame)
        inertial = problem.predict(x, v, ctrl)
        ctx = problem.prepare_step(x, b_cur, ctrl)

        # Initial gradient & energy before solve (only needed on measured steps)
        is_measured = step_idx >= eff_warmup
        e0 = 0.0
        g0_norm = 0.0
        if is_measured:
            x0_eval = inertial.clone()
            if ctrl.pin_targets is not None and bool(problem.pinned.any()):
                x0_eval[problem.pinned] = ctrl.pin_targets
            e0_t, g0_t, h0_t = problem.eval_f32(
                x0_eval, inertial, x, ctx, need_energy=True, need_grad=True, need_hess=True
            )
            e0 = float(e0_t.item()) if e0_t is not None else 0.0
            if g0_t is not None and h0_t is not None:
                g0_norm = _precond_grad_norm(g0_t, h0_t, free)

        outcome = solver.solve_step(problem, x, v, b_cur, ctrl, ctx, K=eff_k)
        if outcome.exploded or not bool(torch.isfinite(outcome.positions).all()):
            exploded = True
            nan_steps += 1
            if is_measured:
                wall_ms_samples.append(float(outcome.wall_ms))
                iters_samples.append(max(1, int(outcome.iters_run)))
            break

        x_next = outcome.positions.float()
        b_next = outcome.body_positions.float() if outcome.body_positions is not None else b_cur

        if is_measured:
            wall_ms_samples.append(float(outcome.wall_ms))
            iters_samples.append(max(1, int(outcome.iters_run)))
            ek_t, gk_t, hk_t = problem.eval_f32(
                x_next, inertial, x, ctx, need_energy=True, need_grad=True, need_hess=True
            )
            ek = float(ek_t.item()) if ek_t is not None else float("nan")
            gk_norm = _precond_grad_norm(gk_t, hk_t, free) if (gk_t is not None and hk_t is not None) else float("inf")
            if not (math.isfinite(ek) and math.isfinite(gk_norm)):
                exploded = True
                nan_steps += 1
                break
            g0_samples.append(g0_norm)
            gk_samples.append(gk_norm)
            gr_samples.append(gk_norm / max(g0_norm, 1e-12))
            edrop_samples.append(e0 - ek)

        v = (x_next - x) / problem.dt
        x = x_next
        b_cur = b_next

    backend, amg_levels = _solver_backend_info(solver)

    peak_mem_mb = 0.0
    if is_cuda:
        torch.cuda.synchronize(device)
        peak_mem_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)

    p50 = float(np.percentile(wall_ms_samples, 50)) if wall_ms_samples else float("inf")
    p95 = float(np.percentile(wall_ms_samples, 95)) if wall_ms_samples else float("inf")
    mean_ms = float(np.mean(wall_ms_samples)) if wall_ms_samples else float("inf")
    mean_iters = float(np.mean(iters_samples)) if iters_samples else float(eff_k)
    ms_per_it = p50 / max(mean_iters, 1.0) if math.isfinite(p50) else float("inf")

    budget = float(getattr(problem.manifest, "target_frame_budget_ms", None) or FRAME_BUDGET_60HZ_MS)
    scale_val = float(problem.manifest.mesh_params.get("scale", 1.0))

    return Tier4SolverMetrics(
        scene_id=problem.manifest.scene_id,
        solver_name=solver.name,
        is_learned=bool(solver.is_learned),
        backend=backend,
        num_nodes=int(problem.num_nodes),
        num_dofs=int(problem.num_nodes * 3),
        scale=scale_val,
        K=eff_k,
        steps_measured=len(wall_ms_samples),
        exploded=exploded,
        nan_steps=nan_steps,
        step_wall_ms_p50=p50,
        step_wall_ms_p95=p95,
        step_wall_ms_mean=mean_ms,
        ms_per_iter=ms_per_it,
        budget_60hz_ms=budget,
        meets_60hz_p50=(not exploded) and math.isfinite(p50) and (p50 <= budget),
        meets_60hz_p95=(not exploded) and math.isfinite(p95) and (p95 <= budget),
        peak_mem_mb=peak_mem_mb,
        precond_grad_init_mean=float(np.mean(g0_samples)) if g0_samples else float("inf"),
        precond_grad_end_mean=float(np.mean(gk_samples)) if gk_samples else float("inf"),
        precond_grad_ratio_median=float(np.median(gr_samples)) if gr_samples else float("inf"),
        energy_drop_mean=float(np.mean(edrop_samples)) if edrop_samples else 0.0,
        amg_level_nodes=amg_levels,
    )


def _annotate_tier4_speedups(per_solver: dict[str, Tier4SolverMetrics]) -> None:
    """Populate wall-clock and equal-accuracy speedup ratios vs PCG and Newton on the same scene."""
    pcg = next((m for m in per_solver.values() if (not m.is_learned) and "pcg" in m.solver_name.lower()), None)
    newton = next((m for m in per_solver.values() if (not m.is_learned) and "newton" in m.solver_name.lower()), None)
    for m in per_solver.values():
        if m.exploded or not math.isfinite(m.step_wall_ms_p50) or m.step_wall_ms_p50 <= 0.0:
            continue
        if pcg is not None and not pcg.exploded and math.isfinite(pcg.step_wall_ms_p50):
            m.speedup_vs_pcg = float(pcg.step_wall_ms_p50 / m.step_wall_ms_p50)
            if m.precond_grad_ratio_median <= max(pcg.precond_grad_ratio_median * 1.05, 1e-6):
                m.speedup_eq_acc_vs_pcg = m.speedup_vs_pcg
        if newton is not None and not newton.exploded and math.isfinite(newton.step_wall_ms_p50):
            m.speedup_vs_newton = float(newton.step_wall_ms_p50 / m.step_wall_ms_p50)
            if m.precond_grad_ratio_median <= max(newton.precond_grad_ratio_median * 1.05, 1e-6):
                m.speedup_eq_acc_vs_newton = m.speedup_vs_newton


# ---------------------------------------------------------------------------
# Wave-3 Scorecard Construction
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Wave3SceneScore:
    scene_id: str
    group: str
    energy_contract: str
    dat_enabled: bool
    num_nodes: int
    solver_name: str
    stage1_pass: bool
    violations: list[str]
    rel_energy_gap_median: float
    precond_grad_res_mean: float
    penetrations: int
    tunneling: int
    disp_ratio: float
    step_wall_ms_mean: float
    gain_vs_no_gnn: float | None = None
    newton_parity_ratio: float | None = None
    pcg_ratio: float | None = None
    speedup_vs_pcg: float | None = None
    speedup_vs_newton: float | None = None
    macroscopic: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _check_wave3_stage1(pa: ProtocolAResult, pb: ProtocolBResult | None) -> tuple[bool, list[str]]:
    viols: list[str] = []
    if pa.exploded:
        viols.append("proto_a_exploded")
    if pa.dat_enabled and (pa.penetrations_total > 0 or pa.tunneling_total > 0):
        viols.append(f"proto_a_pen={pa.penetrations_total}/tun={pa.tunneling_total}")
    if pb is not None:
        if pb.exploded or pb.nan_frames > 0:
            viols.append(f"proto_b_nan={pb.nan_frames}")
        if pb.dat_enabled and (pb.init_penetrations > 0 or pb.total_penetrations > 0 or pb.total_tunneling > 0):
            viols.append(f"proto_b_pen={pb.total_penetrations}/tun={pb.total_tunneling}")
        dr = float(pb.disp_ratio)
        if (
            (not math.isfinite(dr))
            or dr < HARD_GATE_THRESHOLDS["disp_ratio_min"]
            or dr > HARD_GATE_THRESHOLDS["disp_ratio_max"]
        ):
            viols.append(f"disp_ratio={dr:.3f}")
    return len(viols) == 0, viols


def _safe_ratio(num: float | None, den: float | None, *, floor: float = GM_FLOOR) -> float | None:
    if num is None or den is None:
        return None
    if not math.isfinite(num) or not math.isfinite(den):
        return float("inf") if (math.isinf(num) and math.isfinite(den)) else None
    return float(max(num, floor) / max(den, floor))


# ---------------------------------------------------------------------------
# Unified Frontier Runner
# ---------------------------------------------------------------------------


def build_solvers(
    *,
    device: torch.device,
    ckpt: str | None = None,
    name: str | None = None,
    include_no_gnn: bool = False,
    compare_classical: bool = True,
    use_fused: bool = True,
    newton_cg_iters: int = 24,
) -> list[BenchSolver]:
    """Assemble the requested list of classical and NPCO v2 learned solvers."""
    solvers: list[BenchSolver] = []
    if compare_classical:
        solvers.append(BlockJacobiPCGSolver())
        solvers.append(DampedNewtonCCDSolver(cg_iters=newton_cg_iters))
    if include_no_gnn:
        solvers.append(
            NPCOv2BenchSolver.build_no_gnn_control(
                NPCOv2Config(use_fused_kernels=bool(use_fused and device.type == "cuda")),
                name="npco_v2_no_gnn",
            )
        )
    if ckpt is not None:
        ckpt_path = Path(ckpt)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Candidate checkpoint not found: {ckpt_path}")
        label = name if name else ckpt_path.stem
        solvers.append(
            NPCOv2BenchSolver.from_checkpoint(
                ckpt_path,
                device=device,
                name=label,
                cfg_overrides={"use_fused_kernels": bool(use_fused and device.type == "cuda")},
            )
        )
    return solvers


def run_frontier_benchmark(
    *,
    suite: str = "all",
    solvers: list[BenchSolver],
    out_dir: Path,
    ref_cache_dir: Path | None = None,
    device: torch.device | str = "cuda",
    scene_ids: list[str] | None = None,
    K: int = 15,
    tier4_scale: float = 1.0,
    tier4_warmup: int = 2,
    tier4_steps: int = 8,
    rollout_frames: int | None = None,
    force_rebuild_ref: bool = False,
    run_protocol_b: bool = True,
) -> dict[str, Any]:
    """Execute Tier-4 real-time scale suite and/or Wave-3 frontier generalization suite."""
    if suite not in ("tier4", "wave3", "all"):
        raise ValueError(f"Unknown suite {suite!r}; expected 'tier4', 'wave3', or 'all'")
    if not solvers:
        raise ValueError("At least one solver is required")

    dev = torch.device(device)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = (out_dir / "ref_cache") if ref_cache_dir is None else ref_cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    export_frontier_manifests(out_dir / "manifests", suite=suite)

    if scene_ids is not None:
        selected_tier4 = [s for s in scene_ids if s in TIER4_BUILDERS]
        selected_wave3 = [s for s in scene_ids if s in WAVE3_BUILDERS]
        unknown = [s for s in scene_ids if s not in TIER4_BUILDERS and s not in WAVE3_BUILDERS]
        if unknown:
            raise KeyError(f"Unknown frontier scene_id(s): {unknown}")
    else:
        selected_tier4 = list(TIER4_SCENE_IDS) if suite in ("tier4", "all") else []
        selected_wave3 = list(WAVE3_SCENE_IDS) if suite in ("wave3", "all") else []

    # ---- 1. Tier-4 60Hz Wall-Clock Scale Suite ----
    tier4_results: dict[str, dict[str, dict[str, Any]]] = {}
    tier4_specs: dict[str, dict[str, Any]] = {}
    for sid in selected_tier4:
        prob = build_tier4_scene(sid, device=dev, scale=tier4_scale)
        tier4_specs[sid] = {
            "num_nodes": int(prob.num_nodes),
            "num_dofs": int(prob.num_nodes * 3),
            "scale": float(tier4_scale),
            "spec_sha256": prob.manifest.spec_sha256(),
            "budget_60hz_ms": float(getattr(prob.manifest, "target_frame_budget_ms", None) or FRAME_BUDGET_60HZ_MS),
        }
        scene_map: dict[str, Tier4SolverMetrics] = {}
        for solver in solvers:
            metrics = evaluate_tier4_scene(
                prob,
                solver,
                K=K,
                warmup_steps=tier4_warmup,
                measure_steps=tier4_steps,
            )
            scene_map[solver.name] = metrics
            print(
                f"[tier4] {sid:30s} | {solver.name:26s} | N={metrics.num_nodes:6d} "
                f"| p50={metrics.step_wall_ms_p50:7.2f}ms p95={metrics.step_wall_ms_p95:7.2f}ms "
                f"({metrics.ms_per_iter:5.2f}ms/it) | 60Hz={'YES' if metrics.meets_60hz_p50 else 'NO ':3s} "
                f"| VRAM={metrics.peak_mem_mb:6.1f}MB | ||g||_rat={metrics.precond_grad_ratio_median:.2e}",
                flush=True,
            )
        _annotate_tier4_speedups(scene_map)
        tier4_results[sid] = {sname: m.to_dict() for sname, m in scene_map.items()}

    # ---- 2. Frontier Wave-3 OOD Generalization Suite ----
    wave3_certificates: dict[str, dict[str, Any]] = {}
    wave3_proto_a: dict[str, dict[str, dict[str, Any]]] = {s.name: {} for s in solvers}
    wave3_proto_b: dict[str, dict[str, dict[str, Any]]] = {s.name: {} for s in solvers}
    wave3_scores: dict[str, list[dict[str, Any]]] = {s.name: [] for s in solvers}
    wave3_solver_summary: dict[str, dict[str, Any]] = {}

    if selected_wave3:
        problems_w3: dict[str, BenchProblem] = {}
        refs_w3: dict[str, dict[str, Any]] = {}
        for sid in selected_wave3:
            prob = build_wave3_scene(sid, device=dev)
            problems_w3[sid] = prob
            ref = load_or_build_reference(
                prob,
                cache_dir,
                num_frames=rollout_frames,
                force_rebuild=force_rebuild_ref,
            )
            refs_w3[sid] = ref
            wave3_certificates[sid] = ref["certificate"]
            print(
                f"[wave3-ref] {sid:32s} | {prob.energy_contract:14s} | {ref['certificate']['status']} "
                f"| max|g|={ref['certificate']['max_grad_inf']:.2e} | pen={ref['certificate']['total_penetrations']} "
                f"| tun={ref['certificate']['total_tunneling']}",
                flush=True,
            )

        pa_objs: dict[str, dict[str, ProtocolAResult]] = {s.name: {} for s in solvers}
        pb_objs: dict[str, dict[str, ProtocolBResult]] = {s.name: {} for s in solvers}

        for solver in solvers:
            for sid, prob in problems_w3.items():
                ra = eval_protocol_a(prob, solver, refs_w3[sid], K=K)
                pa_objs[solver.name][sid] = ra
                wave3_proto_a[solver.name][sid] = ra.to_dict()
                rb: ProtocolBResult | None = None
                if run_protocol_b:
                    rb = eval_protocol_b(prob, solver, refs_w3[sid], num_frames=rollout_frames, K=K)
                    pb_objs[solver.name][sid] = rb
                    wave3_proto_b[solver.name][sid] = rb.to_dict()
                b_str = (
                    f" | B: pen={rb.total_penetrations} tun={rb.total_tunneling} disp={rb.disp_ratio:.3f}"
                    if rb is not None
                    else ""
                )
                print(
                    f"[wave3] {solver.name:26s} | {sid:32s} | A: gap={ra.rel_energy_gap_median:.3e} "
                    f"pg={ra.precond_grad_res_mean:.3e} {ra.step_wall_ms_mean:.2f}ms{b_str}",
                    flush=True,
                )

        no_gnn_name = next((s.name for s in solvers if isinstance(s, NPCOv2BenchSolver) and not s.is_learned), None)
        pcg_name = next((s.name for s in solvers if (not s.is_learned) and "pcg" in s.name.lower()), None)
        newton_name = next((s.name for s in solvers if (not s.is_learned) and "newton" in s.name.lower()), None)

        for solver in solvers:
            rows: list[Wave3SceneScore] = []
            gaps_all: list[float] = []
            pass_count = 0
            for sid in selected_wave3:
                prob = problems_w3[sid]
                ra = pa_objs[solver.name][sid]
                rb = pb_objs[solver.name].get(sid)
                ok, viols = _check_wave3_stage1(ra, rb)
                if ok:
                    pass_count += 1
                gaps_all.append(ra.rel_energy_gap_median)

                g_no_gnn = pa_objs[no_gnn_name][sid].rel_energy_gap_median if no_gnn_name else None
                g_pcg = pa_objs[pcg_name][sid].rel_energy_gap_median if pcg_name else None
                g_new = pa_objs[newton_name][sid].rel_energy_gap_median if newton_name else None
                ms_pcg = pa_objs[pcg_name][sid].step_wall_ms_mean if pcg_name else None
                ms_new = pa_objs[newton_name][sid].step_wall_ms_mean if newton_name else None

                row = Wave3SceneScore(
                    scene_id=sid,
                    group=prob.manifest.group,
                    energy_contract=prob.energy_contract,
                    dat_enabled=prob.dat_enabled,
                    num_nodes=int(prob.num_nodes),
                    solver_name=solver.name,
                    stage1_pass=ok,
                    violations=viols,
                    rel_energy_gap_median=float(ra.rel_energy_gap_median),
                    precond_grad_res_mean=float(ra.precond_grad_res_mean),
                    penetrations=int(rb.total_penetrations) if rb is not None else int(ra.penetrations_total),
                    tunneling=int(rb.total_tunneling) if rb is not None else int(ra.tunneling_total),
                    disp_ratio=float(rb.disp_ratio) if rb is not None else 1.0,
                    step_wall_ms_mean=float(ra.step_wall_ms_mean),
                    gain_vs_no_gnn=_safe_ratio(g_no_gnn, ra.rel_energy_gap_median),
                    newton_parity_ratio=_safe_ratio(ra.rel_energy_gap_median, g_new),
                    pcg_ratio=_safe_ratio(ra.rel_energy_gap_median, g_pcg),
                    speedup_vs_pcg=(ms_pcg / ra.step_wall_ms_mean) if (ms_pcg and ra.step_wall_ms_mean > 0) else None,
                    speedup_vs_newton=(ms_new / ra.step_wall_ms_mean) if (ms_new and ra.step_wall_ms_mean > 0) else None,
                    macroscopic=dict(rb.macroscopic) if rb is not None else {},
                )
                rows.append(row)

            wave3_scores[solver.name] = [r.to_dict() for r in rows]
            gains = [r.gain_vs_no_gnn for r in rows if r.gain_vs_no_gnn is not None and math.isfinite(r.gain_vs_no_gnn)]
            newt_r = [r.newton_parity_ratio for r in rows if r.newton_parity_ratio is not None and math.isfinite(r.newton_parity_ratio)]
            wave3_solver_summary[solver.name] = {
                "pass_count": pass_count,
                "total_scenes": len(selected_wave3),
                "pass_rate": float(pass_count / max(1, len(selected_wave3))),
                "gm_rel_energy_gap": _geomean(gaps_all),
                "median_gain_vs_no_gnn": float(np.median(gains)) if gains else None,
                "median_newton_parity_ratio": float(np.median(newt_r)) if newt_r else None,
                "mean_step_wall_ms": float(np.mean([r.step_wall_ms_mean for r in rows])),
            }

    summary: dict[str, Any] = {
        "frontier_version": FRONTIER_VERSION,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "git_sha": _git_sha(),
        "device": _device_label(dev),
        "suite": suite,
        "K": int(K),
        "tier4_scale": float(tier4_scale),
        "solvers": [s.name for s in solvers],
        "tier4": {
            "scene_ids": selected_tier4,
            "specs": tier4_specs,
            "results": tier4_results,
        },
        "wave3": {
            "scene_ids": selected_wave3,
            "certificates": wave3_certificates,
            "solver_summary": wave3_solver_summary,
            "scorecards": wave3_scores,
            "protocol_a": wave3_proto_a,
            "protocol_b": wave3_proto_b,
        },
    }

    (out_dir / "frontier_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    md = render_frontier_markdown(summary)
    (out_dir / "frontier_report.md").write_text(md, encoding="utf-8")
    return summary


def _fmt_opt(val: float | None, fmt: str = ".2f", suffix: str = "") -> str:
    if val is None or not math.isfinite(val):
        return "—"
    return f"{val:{fmt}}{suffix}"


def render_frontier_markdown(summary: dict[str, Any]) -> str:
    """Render a concise, publication-grade Markdown report for Tier-4 & Wave-3 results."""
    lines: list[str] = []
    lines.append(f"# NeDO Frontier Scenes & Tier-4 60Hz Shadow Report (`{summary['frontier_version']}`)")
    lines.append("")
    lines.append(
        f"- **Device**: `{summary['device']}` | **Git**: `{summary['git_sha']}` | "
        f"**Suite**: `{summary['suite']}` | **K**: `{summary['K']}` | "
        f"**Tier-4 Scale**: `{summary['tier4_scale']}`"
    )
    lines.append("")

    t4 = summary.get("tier4", {})
    if t4.get("scene_ids"):
        lines.append("## 1. Tier-4 Real-Time 60Hz Scale Suite (`<= 16.67 ms` Budget)")
        lines.append("")
        lines.append(
            "| Scene | Verts | Solver | Backend | K | `p50 (ms)` | `p95 (ms)` | `ms/iter` | 60Hz | Peak VRAM | `||g||_D` ratio | vs PCG | vs Newton | Stability |"
        )
        lines.append("|---|---:|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|")
        for sid in t4["scene_ids"]:
            res_map = t4["results"].get(sid, {})
            for sname, m in res_map.items():
                hz = "**PASS**" if m["meets_60hz_p50"] else "FAIL"
                stab = "EXPLODED" if m["exploded"] else "OK (0 NaN)"
                lines.append(
                    f"| `{sid}` | {m['num_nodes']:,} | `{sname}` | `{m['backend']}` | {m['K']} "
                    f"| {m['step_wall_ms_p50']:.2f} | {m['step_wall_ms_p95']:.2f} | {m['ms_per_iter']:.2f} "
                    f"| {hz} | {m['peak_mem_mb']:.1f} MB | {m['precond_grad_ratio_median']:.2e} "
                    f"| {_fmt_opt(m.get('speedup_vs_pcg'), '.2f', 'x')} "
                    f"| {_fmt_opt(m.get('speedup_vs_newton'), '.2f', 'x')} | {stab} |"
                )
        lines.append("")

    w3 = summary.get("wave3", {})
    if w3.get("scene_ids"):
        lines.append("## 2. Frontier Wave-3 OOD Generalization Scorecard")
        lines.append("")
        lines.append("### 2.1 Float64 Certified References")
        lines.append("| Scene | Contract | Status | `init_pen` | `pen/tun` | `max|g|_inf` | `mono` |")
        lines.append("|---|---|---|---:|---|---:|---:|")
        for sid, c in w3.get("certificates", {}).items():
            lines.append(
                f"| `{sid}` | `{c['energy_contract']}` | **{c['status']}** | {c['init_penetrations']} "
                f"| {c['total_penetrations']}/{c['total_tunneling']} | {c['max_grad_inf']:.2e} "
                f"| {c['energy_monotone_rate']:.2f} |"
            )
        lines.append("")

        lines.append("### 2.2 Solver Summary (NPCO v2 vs No-GNN Control vs PCG vs Newton)")
        lines.append("| Solver | Stage-1 Pass | GM `relE_gap` | Gain vs No-GNN | Newton-Parity | Mean `ms/step` |")
        lines.append("|---|---|---:|---:|---:|---:|")
        for sname, agg in w3.get("solver_summary", {}).items():
            lines.append(
                f"| `{sname}` | **{agg['pass_count']}/{agg['total_scenes']}** | {agg['gm_rel_energy_gap']:.3e} "
                f"| {_fmt_opt(agg.get('median_gain_vs_no_gnn'), '.2f', 'x')} "
                f"| {_fmt_opt(agg.get('median_newton_parity_ratio'), '.2f', 'x')} "
                f"| {agg['mean_step_wall_ms']:.2f} |"
            )
        lines.append("")

        lines.append("### 2.3 Per-Scene Breakdown")
        for sname, rows in w3.get("scorecards", {}).items():
            lines.append(f"#### `{sname}`")
            lines.append(
                "| Scene | Group | Verts | Gate | `relE_gap` | `pen/tun` | `disp` | `ms` | vs No-GNN | vs Newton |"
            )
            lines.append("|---|---|---:|---|---:|---|---:|---:|---:|---:|")
            for r in rows:
                gate = "PASS" if r["stage1_pass"] else f"FAIL ({','.join(r['violations'])})"
                lines.append(
                    f"| `{r['scene_id']}` | `{r['group']}` | {r['num_nodes']} | {gate} "
                    f"| {r['rel_energy_gap_median']:.3e} | {r['penetrations']}/{r['tunneling']} "
                    f"| {r['disp_ratio']:.3f} | {r['step_wall_ms_mean']:.2f} "
                    f"| {_fmt_opt(r.get('gain_vs_no_gnn'), '.2f', 'x')} "
                    f"| {_fmt_opt(r.get('newton_parity_ratio'), '.2f', 'x')} |"
                )
            lines.append("")

    return "\n".join(lines) + "\n"


def build_dry_run_plan(
    *,
    suite: str = "all",
    ckpt: str | None = None,
    name: str | None = None,
    include_no_gnn: bool = False,
    compare_classical: bool = True,
    device: str = "cpu",
    K: int = 15,
    tier4_scale: float = 1.0,
    scene_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Build a zero-compute deterministic dry-run execution plan for CLI validation & CPU tests."""
    if suite not in ("tier4", "wave3", "all"):
        raise ValueError(f"Unknown suite {suite!r}")
    if scene_ids is not None:
        t4_ids = [s for s in scene_ids if s in TIER4_BUILDERS]
        w3_ids = [s for s in scene_ids if s in WAVE3_BUILDERS]
    else:
        t4_ids = list(TIER4_SCENE_IDS) if suite in ("tier4", "all") else []
        w3_ids = list(WAVE3_SCENE_IDS) if suite in ("wave3", "all") else []

    solver_names: list[str] = []
    if compare_classical:
        solver_names.extend(["baseline_block_jacobi_pcg", "baseline_damped_newton_ccd"])
    if include_no_gnn:
        solver_names.append("npco_v2_no_gnn")
    if ckpt is not None:
        solver_names.append(name if name else Path(ckpt).stem)

    return {
        "frontier_version": FRONTIER_VERSION,
        "dry_run": True,
        "suite": suite,
        "device": device,
        "K": int(K),
        "tier4_scale": float(tier4_scale),
        "solvers": solver_names,
        "tier4_scenes": [
            {
                "scene_id": sid,
                "spec_sha256": get_frontier_manifest(sid).spec_sha256(),
                "expected_vertices_full": get_frontier_manifest(sid).expected_vertices_full,
                "budget_60hz_ms": get_frontier_manifest(sid).target_frame_budget_ms,
            }
            for sid in t4_ids
        ],
        "wave3_scenes": [
            {
                "scene_id": sid,
                "group": get_frontier_manifest(sid).group,
                "energy_contract": get_frontier_manifest(sid).energy_contract,
                "dat_enabled": get_frontier_manifest(sid).dat_enabled,
                "spec_sha256": get_frontier_manifest(sid).spec_sha256(),
            }
            for sid in w3_ids
        ],
    }
