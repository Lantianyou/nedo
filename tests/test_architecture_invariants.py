"""Executable architecture & forward-consistency invariant tests for unified NeDO.

Enforces the single-path guarantees permanently in CI:
1. Core package import isolation (importing `nedo`, `nedo.solver`, `nedo.network`,
   `nedo.numerics`, `nedo.kernels`, `nedo.inference` never loads benchmark/train modules).
2. Locked exam import closure excludes `nedo.{network,solver,train,inference,benchmark,bench_hoi}`.
3. Exact forward parity (`record_trace=True` vs `record_trace=False`) across:
   - normal elastic problems,
   - extreme stiffness contrast (`extreme_cond > 1e7`),
   - uphill neural proposals (descent safeguard parity),
   - rejected steps,
   - CUDA fused vs eager subspace & `CapturedCoreGraph`.
4. Rejected-step state & secant non-duplication invariance (`pending_secant` & latent cloning).
5. Single-gravity (1g, not 2g) physical correctness in `SceneOracle`.
"""
from __future__ import annotations

import dataclasses
import json
import os
import socket
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import yaml
from tests.test_npco import _PureSpringOracle

from nedo.benchmark.adapter import NPCOv2BenchSolver
from nedo.benchmark.eval_npco import build_parser as build_eval_npco_parser
from nedo.benchmark.eval_npco import resolve_eval_npco_solver_config
from nedo.config import Material, PhysicsConfig, SolverConfig
from nedo.inference import build_rollout_solver_config, run_rollout
from nedo.model import ModelBuilder
from nedo.network import NPCOv2Net, ProposalOutput, clip_proposals_to_vcycle, load_npco_v2_checkpoint
from nedo.numerics.coarsening import build_graph
from nedo.numerics.metric import build_local_metric_f64
from nedo.numerics.sa_amg import SAAMGStateCache
from nedo.numerics.vcycle import build_honest_amg_bundle
from nedo.solver import (
    NPCOv2Config,
    OptimizerState,
    OracleEval,
    PhysicsState,
    ProjectionResult,
    SceneOracle,
    SolverBudget,
    StepPolicy,
    SurrogateAnchoredSecantOp,
    UnifiedSolver,
    solve_subspace_4d_anchored,
)
from nedo.train import EpisodePool, NPCOv2TrainConfig, NPCOv2Trainer, TrainingEpisode
from nedo.train.cli import _init_distributed, resolve_train_solver_config
from nedo.train.cli import build_parser as build_train_parser

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_core_packages_import_without_benchmark_or_train_modules() -> None:
    """Fresh-subprocess check: core runtime packages must never import train/benchmark modules."""
    code = """
import sys
import nedo
import nedo.numerics
import nedo.kernels
import nedo.network
import nedo.solver
import nedo.inference

forbidden = (
    "nedo.bench_v2",
    "nedo.bench_hoi",
    "nedo.frontier_scenes",
    "nedo.benchmark",
    "nedo.train",
    "nedo.eval",
    "nedo.vnext",
    "nedo.nn",
    "nedo.checkpoint",
)
loaded = [m for m in sys.modules if any(m == f or m.startswith(f + ".") for f in forbidden)]
assert not loaded, f"Forbidden modules loaded by core imports: {loaded}"
"""
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src"), "CUDA_VISIBLE_DEVICES": ""}
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_exam_closure_excludes_solver_network_train_and_inference() -> None:
    """Locked exam import closure must stay isolated from learned solver, network, and training."""
    sys.path.insert(0, str(REPO_ROOT / "scripts" / "research"))
    try:
        import exam_closure

        mods, _ = exam_closure.closure()
    finally:
        if sys.path and sys.path[0] == str(REPO_ROOT / "scripts" / "research"):
            sys.path.pop(0)

    forbidden_prefixes = (
        "nedo.network",
        "nedo.solver",
        "nedo.train",
        "nedo.inference",
        "nedo.benchmark",
        "nedo.bench_hoi",
        "nedo.frontier_scenes",
        "nedo.vnext",
    )
    leaked = sorted(m for m in mods if any(m == p or m.startswith(p + ".") for p in forbidden_prefixes))
    assert leaked == [], f"Locked exam closure leaked non-exam modules: {leaked}"


class _UphillProposalNet(torch.nn.Module):
    """Deterministic proposal net emitting an uphill direction (+g) to test descent-guard parity."""

    def __init__(self, latent_dim: int = 8) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.use_learned_vcycle = False
        self.gain = torch.nn.Parameter(torch.tensor(1.0, dtype=torch.float64))

    def forward(
        self,
        grad_f64: torch.Tensor,
        metric,
        inertia_diag: torch.Tensor,
        k_rest_tr: torch.Tensor,
        mesh_graph,
        pinned: torch.Tensor,
        vertex_degree: torch.Tensor,
        opt_state: OptimizerState,
        amg_bundle,
        *,
        live_positions: torch.Tensor | None = None,
        hessian6: torch.Tensor | None = None,
        free_idx: torch.Tensor | None = None,
    ) -> ProposalOutput:
        del metric, inertia_diag, k_rest_tr, mesh_graph, vertex_degree, amg_bundle, live_positions, hessian6, free_idx
        pin_m = pinned[:, None]
        z = (self.gain * grad_f64).masked_fill(pin_m, 0.0)
        next_lat = opt_state.latent.detach() + 0.25
        return ProposalOutput(z_fine=z, z_coarse=z, omega_v=None, s_c=None, next_latent=next_lat, s_g=1.0)


def test_subspace_4d_descent_safeguard_matches_in_train_and_eval() -> None:
    """Uphill proposals must fall back to p_vcycle identically regardless of `requires_grad`."""
    g = torch.tensor([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]], dtype=torch.float64)
    pin = torch.tensor([False, False])
    p_vc = -g.clone()
    s_prev = torch.zeros_like(g)
    b0_3x3 = torch.eye(3, dtype=torch.float64).unsqueeze(0).expand(2, 3, 3).clone() * 10.0
    sec_op = SurrogateAnchoredSecantOp(max_mem=4)
    sec_op.prepare_iter([], [], b0_3x3=b0_3x3, pinned=pin)

    results = {}
    for req_grad in (False, True):
        z = g.clone().requires_grad_(req_grad)
        zf, zc = clip_proposals_to_vcycle(z, z, p_vc, pin, clip_mult=3.0)
        out = solve_subspace_4d_anchored(
            zf,
            zc,
            p_vc,
            s_prev,
            g,
            pin,
            sec_op,
            w_d=0.35,
            w_c=0.15,
            use_fused=False,
            compute_critics=req_grad,
        )
        slope = float((out.p_f64.detach() * g).sum().item())
        assert slope < 0.0, f"Expected strict descent for requires_grad={req_grad}, got slope={slope}"
        assert out.coeffs == [0.0, 0.0, 1.0, 0.0], f"Expected fallback coeffs, got {out.coeffs}"
        results[req_grad] = out.p_f64.detach()

    diff = float((results[True] - results[False]).abs().max().item())
    assert diff == 0.0, f"Train vs eval descent fallback diverged by {diff:.3e}"


def _make_spring_phys(oracle: _PureSpringOracle, x0: torch.Tensor) -> PhysicsState:
    x64 = x0.double().clone()
    return PhysicsState(
        x=x64.clone(),
        x_prev=oracle.rest_positions.double().clone(),
        v_prev=torch.zeros_like(x64),
        inertial=x64.clone(),
        x_lag=x64.clone(),
    )


def test_forward_parity_normal_extreme_cond_and_uphill_cpu() -> None:
    """`record_trace=True` and `record_trace=False` must produce identical trajectories."""
    dev = torch.device("cpu")
    cfg = NPCOv2Config(width=16, latent_dim=8, use_fused_kernels=False, max_escalations=1)
    budget = SolverBudget(K=6, max_escalations=1)

    for label, stiff_override, model in (
        ("normal", None, NPCOv2Net(width=16, latent_dim=8).eval()),
        ("extreme_cond", 1e9, NPCOv2Net(width=16, latent_dim=8).eval()),
        ("uphill_guard", None, _UphillProposalNet(latent_dim=8)),
    ):
        torch.manual_seed(7)
        if isinstance(model, NPCOv2Net):
            with torch.no_grad():
                for p in model.parameters():
                    p.normal_(0.0, 0.05)

        trajs: dict[bool, torch.Tensor] = {}
        for rec in (False, True):
            oracle = _PureSpringOracle(nx=4, ny=2, device=dev)
            if stiff_override is not None:
                oracle._k_e[0] = stiff_override
            x0 = oracle.rest_positions.double().clone()
            free_m = ~oracle.pinned
            x0[free_m] += 0.03 * torch.sin(
                torch.arange(int(free_m.sum().item()), dtype=torch.float64)[:, None]
                + torch.arange(3, dtype=torch.float64)
            )
            phys = _make_spring_phys(oracle, x0)
            opt = OptimizerState.zeros(oracle.num_nodes, model.latent_dim, dev)
            res = UnifiedSolver(model=model, cfg=cfg).solve_frame(oracle, phys, opt, budget, record_trace=rec)
            trajs[rec] = res.phys.x.detach().clone()

        max_diff = float((trajs[True] - trajs[False]).abs().max().item())
        assert max_diff < 1e-11, f"Forward parity failed for {label}: max_diff={max_diff:.3e}"


class _RejectOnStepOracle(_PureSpringOracle):
    """Oracle that forces line-search rejection by returning +inf trial energy when toggled."""

    def __init__(self, *, nx: int = 4, ny: int = 2, device: torch.device | None = None) -> None:
        super().__init__(nx=nx, ny=ny, device=device)
        self.force_reject = False

    def evaluate_lagged_energy(
        self, phys: PhysicsState, x_f64: torch.Tensor, *, x_lag: torch.Tensor | None = None
    ) -> float:
        if self.force_reject:
            return float("inf")
        return super().evaluate_lagged_energy(phys, x_f64, x_lag=x_lag)


def test_rejected_step_preserves_state_and_prevents_duplicate_secant_pairs() -> None:
    """Rejected steps must never pollute `last_step`/`latent` or append duplicate `(s, y)` pairs."""
    dev = torch.device("cpu")
    oracle = _RejectOnStepOracle(nx=4, ny=2, device=dev)
    model = NPCOv2Net(width=16, latent_dim=8).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0.0, 0.02)
    cfg = NPCOv2Config(width=16, latent_dim=8, use_fused_kernels=False, max_escalations=0)
    solver = UnifiedSolver(model=model, cfg=cfg)

    x0 = oracle.rest_positions.double().clone()
    x0[~oracle.pinned] += 0.05
    phys = _make_spring_phys(oracle, x0)
    opt = OptimizerState.zeros(oracle.num_nodes, cfg.latent_dim, dev)

    # Iter 0: normal accepted step -> pending_secant=True
    stop0, _ = solver.iterate(oracle, phys, opt, iter_idx=0, max_escalations=0, record_trace=False)
    assert not stop0
    assert opt.pending_secant is True
    step_after_0 = opt.last_step.clone()
    lat_after_0 = opt.latent.clone()
    x_after_0 = phys.x.clone()
    assert float(step_after_0.norm().item()) > 1e-12

    # Iter 1: consumes pending secant pair (count -> 1), then forces rejection -> state must stay intact!
    oracle.force_reject = True
    stop1, _ = solver.iterate(oracle, phys, opt, iter_idx=1, max_escalations=0, record_trace=False)
    assert not stop1
    assert len(opt.secant_s) == 1
    assert opt.pending_secant is False
    assert torch.equal(phys.x, x_after_0)
    assert torch.equal(opt.last_step, step_after_0)
    assert torch.equal(opt.latent, lat_after_0)

    # Iter 2: MUST NOT re-append duplicate (s_0, g_1 - g_0) pair!
    oracle.force_reject = False
    stop2, _ = solver.iterate(oracle, phys, opt, iter_idx=2, max_escalations=0, record_trace=False)
    assert not stop2
    assert len(opt.secant_s) == 1, f"Duplicate secant pair injected after rejected step: len={len(opt.secant_s)}"
    assert opt.pending_secant is True


def test_scene_oracle_predict_step_does_not_double_subtract_gravity_cpu() -> None:
    """`SceneOracle._predict_step` must NOT subtract `g*dt^2` from `inertial` (Energy already adds m*g*y)."""
    from types import SimpleNamespace

    dt = 1.0 / 300.0
    g = 9.81
    stub = SimpleNamespace(
        _dt=dt,
        model=SimpleNamespace(config=SimpleNamespace(damping_rate=0.0, gravity=g)),
        cfg=SolverConfig(initialization="gravity"),
        _pin_indices=torch.empty(0, dtype=torch.int64),
        _has_pins=False,
        prescribe_pins=False,
    )
    x_prev = torch.tensor([[0.0, 1.0, 0.0], [0.1, 1.0, 0.0]], dtype=torch.float32)
    v_prev = torch.zeros_like(x_prev)
    inertial, target = SceneOracle._predict_step(stub, x_prev, v_prev, None, None)  # type: ignore[arg-type]
    assert torch.allclose(inertial, x_prev, atol=1e-7), (
        f"inertial must stay at x + dt*v (1g comes from Energy), got delta={float((inertial - x_prev).abs().max()):.3e}"
    )
    expected_target = x_prev.clone()
    expected_target[:, 1] -= g * dt * dt
    assert torch.allclose(target, expected_target, atol=1e-7)


@pytest.mark.cuda
def test_scene_oracle_applies_single_gravity_1g_not_2g_cuda() -> None:
    """Unpinned mesh in free fall under `SceneOracle` must accelerate at 1g (`9.81 m/s^2`), never 2g."""
    dev = torch.device("cuda")
    dt = 1.0 / 300.0
    g = 9.81
    rest = torch.tensor(
        [
            [0.0, 1.0, 0.0],
            [0.1, 1.0, 0.0],
            [0.0, 1.0, 0.1],
            [0.1, 1.0, 0.1],
        ],
        dtype=torch.float32,
        device=dev,
    )
    faces = torch.tensor([[0, 1, 2], [1, 3, 2]], dtype=torch.int64, device=dev)
    physics = PhysicsConfig(
        dt=dt,
        gravity=g,
        damping_rate=0.0,
        body_contact_stiffness=0.0,
        cloth_contact_stiffness=0.0,
    )
    solver_cfg = SolverConfig(iterations=10, dat=False, cuda_graph=False, initialization="inertial")
    model = ModelBuilder(rest, faces).build(Material(density=0.2, tri_ke=10.0, tri_ka=20.0, edge_ke=0.0), physics)
    oracle = SceneOracle(model, solver_config=solver_cfg)

    x_prev = rest.clone()
    v_prev = torch.zeros_like(rest)
    phys = oracle.make_physics_state(x_prev, v_prev)
    assert torch.allclose(phys.inertial.float(), x_prev, atol=1e-7)

    cfg = NPCOv2Config(width=16, latent_dim=8, use_fused_kernels=True, max_escalations=0)
    opt = OptimizerState.zeros(oracle.num_nodes, cfg.latent_dim, dev)
    res = UnifiedSolver(model=None, cfg=cfg).solve_frame(
        oracle, phys, opt, SolverBudget(K=8, max_escalations=0), record_trace=False
    )
    dy = float((res.phys.x[:, 1].mean() - x_prev[:, 1].double().mean()).item())
    expected_1g = -g * dt * dt
    assert abs(dy - expected_1g) < 0.05 * abs(expected_1g), (
        f"SceneOracle free-fall drop dy={dy:.6e} disagrees with 1g implicit Euler {expected_1g:.6e} "
        f"(2g would be {2.0 * expected_1g:.6e})"
    )


@pytest.mark.cuda
def test_cuda_forward_parity_fused_vs_eager_and_captured_graph() -> None:
    """CUDA fused vs eager subspace and `CapturedCoreGraph` vs eager must match tightly."""
    dev = torch.device("cuda")
    torch.manual_seed(11)
    model = NPCOv2Net(width=32, latent_dim=8).to(dev).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0.0, 0.03)

    oracle_eager = _PureSpringOracle(nx=4, ny=3, device=dev)
    oracle_fused = _PureSpringOracle(nx=4, ny=3, device=dev)
    oracle_graph = _PureSpringOracle(nx=4, ny=3, device=dev)

    x0 = oracle_eager.rest_positions.double().clone()
    free_m = ~oracle_eager.pinned
    x0[free_m] += 0.04 * torch.randn((int(free_m.sum().item()), 3), dtype=torch.float64, device=dev)

    budget = SolverBudget(K=4, max_escalations=0)
    res_eager = UnifiedSolver(
        model=model,
        cfg=NPCOv2Config(width=32, latent_dim=8, use_fused_kernels=False, amg_refresh_interval=15),
    ).solve_frame(oracle_eager, _make_spring_phys(oracle_eager, x0), OptimizerState.zeros(12, 8, dev), budget)

    res_fused = UnifiedSolver(
        model=model,
        cfg=NPCOv2Config(width=32, latent_dim=8, use_fused_kernels=True, amg_refresh_interval=15),
    ).solve_frame(oracle_fused, _make_spring_phys(oracle_fused, x0), OptimizerState.zeros(12, 8, dev), budget)

    res_graph = UnifiedSolver(
        model=model,
        cfg=NPCOv2Config(
            width=32,
            latent_dim=8,
            use_fused_kernels=True,
            amg_refresh_interval=15,
            use_core_cuda_graph=True,
        ),
    ).solve_frame(oracle_graph, _make_spring_phys(oracle_graph, x0), OptimizerState.zeros(12, 8, dev), budget)

    diff_fused = float((res_eager.phys.x - res_fused.phys.x).abs().max().item())
    diff_graph = float((res_fused.phys.x - res_graph.phys.x).abs().max().item())
    assert diff_fused < 1e-6, f"CUDA fused vs eager diverged: {diff_fused:.3e}"
    assert diff_graph < 1e-6, f"CUDA CapturedCoreGraph vs fused diverged: {diff_graph:.3e}"


def test_local_metric_nan_sanitization_and_secant_op_clean_fallback() -> None:
    """Verify NaN off-diagonals sanitize to clean I_3 (0 off-diag) and StepPolicy defaults cleanly."""
    h6 = torch.tensor([[float("nan"), 2.0, 3.0, float("nan"), float("inf"), -float("inf")]], dtype=torch.float32)
    m = build_local_metric_f64(h6, use_fused=False)
    assert torch.isfinite(m.m_spd).all()
    assert abs(float(m.m_spd[0, 0, 1].item())) < 1e-12
    assert abs(float(m.m_spd[0, 0, 2].item())) < 1e-12
    assert abs(float(m.m_spd[0, 1, 2].item())) < 1e-12
    assert StepPolicy().step_scale == 1.0
    # Verify numerics graph + AMG bundle build cleanly without bench/train modules
    edges = torch.tensor([[0, 1], [1, 2]], dtype=torch.int64)
    g = build_graph(edges, 3, multigrid=True, coarse_levels=1)
    cache = SAAMGStateCache()
    rest = torch.tensor([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.2, 0.0, 0.0]], dtype=torch.float32)
    h = torch.tensor([[10.0, 10.0, 10.0, 0.0, 0.0, 0.0]] * 3, dtype=torch.float32)
    inert = torch.ones(3, dtype=torch.float32)
    sa_state = cache.get_or_build(g, rest, h, inert, max_coarse=2, is_cold_start=False)
    bundle = build_honest_amg_bundle(h, inert, torch.tensor([True, False, False]), sa_state, rest.double(), None)
    assert bundle.solver is not None
    assert OracleEval(energy=0.0, grad_f64=torch.zeros(3, 3, dtype=torch.float64), hess6_f32=h).contact_pack is None


# ---------------------------------------------------------------------------
# Entrypoint-level parity & PR #66 review regression invariants
# ---------------------------------------------------------------------------


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_entrypoint_train_infer_eval_solver_config_and_trajectory_parity(tmp_path: Path) -> None:
    """Train, rollout, bench_v2, and eval_npco entrypoints must construct identical algorithms by default."""
    dev = torch.device("cpu")
    ckpt_path = REPO_ROOT / "checkpoints" / "npco_v2.pt"
    assert ckpt_path.is_file(), f"Bundled checkpoint missing: {ckpt_path}"

    net, ckpt_cfg, _ = load_npco_v2_checkpoint(ckpt_path, device=dev, use_ema="auto", eval_mode=True)
    assert ckpt_cfg.amg_refresh_interval == 1
    assert ckpt_cfg.amg_frame_refresh == 1

    train_args = build_train_parser().parse_args(["--out-dir", str(tmp_path / "tr"), "--device", "cpu"])
    cfg_train = resolve_train_solver_config(train_args, device=dev, loaded_cfg=ckpt_cfg)

    cfg_infer = build_rollout_solver_config(ckpt_cfg, device=dev, cuda_graph_enabled=True)

    bench_solver = NPCOv2BenchSolver.from_checkpoint(
        ckpt_path,
        device=dev,
        use_ema="auto",
        cfg_overrides={"use_fused_kernels": False},
    )
    cfg_bench = bench_solver.cfg

    eval_args = build_eval_npco_parser().parse_args(
        ["--checkpoint", str(ckpt_path), "--out-dir", str(tmp_path / "ev"), "--device", "cpu"]
    )
    cfg_eval = resolve_eval_npco_solver_config(ckpt_cfg, eval_args, device=dev)

    algo_fields = (
        "width",
        "latent_dim",
        "use_learned_vcycle",
        "subspace_mode",
        "secant_mem",
        "w_d",
        "w_c",
        "subspace_reg_eps",
        "proposal_vcycle_clip",
        "amg_contact_mult",
        "amg_refresh_interval",
        "amg_frame_refresh",
        "ls_mode",
        "fixed_lag_friction",
        "max_escalations",
        "tier1_n_cg",
    )
    for label, cfg in (("infer", cfg_infer), ("bench", cfg_bench), ("eval_npco", cfg_eval)):
        for field in algo_fields:
            assert getattr(cfg, field) == getattr(cfg_train, field), (
                f"Entrypoint {label!r} diverged from train on {field}: "
                f"{getattr(cfg, field)!r} != {getattr(cfg_train, field)!r}"
            )

    # Nonlinear spring K=6 trajectory parity across all 4 entrypoints
    def _run_spring(cfg: NPCOv2Config, *, record_trace: bool) -> tuple[torch.Tensor, float]:
        oracle = _PureSpringOracle(nx=4, ny=2, device=dev, quartic=50.0)
        x0 = oracle.rest_positions.double().clone()
        free_m = ~oracle.pinned
        x0[free_m] += 0.08 * torch.sin(
            torch.arange(int(free_m.sum().item()), dtype=torch.float64)[:, None]
            + torch.arange(3, dtype=torch.float64)
        )
        phys = _make_spring_phys(oracle, x0)
        opt = OptimizerState.zeros(oracle.num_nodes, net.latent_dim, dev)
        res = UnifiedSolver(model=net, cfg=cfg).solve_frame(
            oracle,
            phys,
            opt,
            SolverBudget(K=6, max_escalations=cfg.max_escalations),
            record_trace=record_trace,
        )
        e_final = oracle.evaluate_lagged_energy(res.phys, res.phys.x, x_lag=res.phys.x)
        return res.phys.x.detach().clone(), e_final

    x_train, e_train = _run_spring(cfg_train, record_trace=True)
    for label, cfg in (("infer", cfg_infer), ("bench", cfg_bench), ("eval_npco", cfg_eval)):
        x_got, e_got = _run_spring(cfg, record_trace=False)
        pos_diff = float((x_got - x_train).abs().max().item())
        e_diff = abs(e_got - e_train)
        assert pos_diff < 1e-11, f"Nonlinear spring parity failed for {label}: max_pos_diff={pos_diff:.3e}"
        assert e_diff < 1e-11, f"Nonlinear spring energy parity failed for {label}: e_diff={e_diff:.3e}"

    # Explicit refresh-interval override is still honored and measurably changes nonlinear spring trajectory
    cfg_override = build_rollout_solver_config(ckpt_cfg, device=dev, amg_refresh_interval=15)
    assert cfg_override.amg_refresh_interval == 15
    x_override, _ = _run_spring(cfg_override, record_trace=False)
    assert float((x_override - x_train).abs().max().item()) > 1e-6


def _ddp_cpu_train_worker(
    rank: int,
    world_size: int,
    port: int,
    out_dir_str: str,
    snap_dir_str: str,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)

    r, ws, _local_rank, dev, created_pg = _init_distributed("cpu")
    assert r == rank and ws == world_size and dev.type == "cpu"
    try:
        # Intentionally seed ranks differently before rank-0 broadcast to prove broadcast synchronizes them
        torch.manual_seed(100 + rank * 77)
        cfg = NPCOv2Config(width=16, latent_dim=8, use_learned_vcycle=True, bptt_window=1, max_escalations=0)
        model = NPCOv2Net(use_learned_vcycle=True, width=cfg.width, latent_dim=cfg.latent_dim).to(dev)
        for p in model.parameters():
            dist.broadcast(p.data, src=0)
        for b in model.buffers():
            dist.broadcast(b.data, src=0)

        init_snap = {k: v.detach().clone() for k, v in model.state_dict().items()}

        oracle = _PureSpringOracle(nx=3, ny=2, device=dev, quartic=10.0)
        dz = 0.04 + 0.03 * float(rank)

        def _make_state() -> PhysicsState:
            x0 = oracle.rest_positions.double()
            inert = x0.clone()
            inert[~oracle.pinned, 2] -= dz
            return PhysicsState(
                x=x0.clone(),
                x_prev=x0.clone(),
                v_prev=torch.zeros_like(x0),
                inertial=inert,
                x_lag=x0.clone(),
            )

        pool = EpisodePool([TrainingEpisode("smooth", f"spring_r{rank}", oracle, _make_state)], seed=rank * 1000)
        tcfg = NPCOv2TrainConfig(
            total_steps=2,
            lr=1e-3,
            episodes_per_step=1,
            k_choices=(2,),
            max_escalations_train=0,
            save_interval=2,
            log_interval=1,
            seed=7,
        )
        trainer = NPCOv2Trainer(model, cfg, tcfg, pool, rank=rank, world_size=world_size)
        trainer.train(2, out_dir=Path(out_dir_str))

        changed = any(float((v - init_snap[k]).abs().max().item()) > 0.0 for k, v in model.state_dict().items())
        assert changed, f"Rank {rank} parameters did not update during DDP training"
        torch.save(
            {
                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "ema": {k: v.detach().cpu() for k, v in trainer.ema.shadow.state_dict().items()},
            },
            Path(snap_dir_str) / f"rank_{rank}.pt",
        )
    finally:
        if created_pg and dist.is_initialized():
            dist.destroy_process_group()


def test_ddp_two_process_cpu_syncs_grads_and_writes_rank0_only(tmp_path: Path) -> None:
    """Two-process gloo DDP must synchronize weights bit-identically and write logs/checkpoints on rank 0 only."""
    out_dir = tmp_path / "ddp_run"
    snap_dir = tmp_path / "snaps"
    snap_dir.mkdir(parents=True, exist_ok=True)
    port = _free_tcp_port()

    mp.spawn(
        _ddp_cpu_train_worker,
        args=(2, port, str(out_dir), str(snap_dir)),
        nprocs=2,
        join=True,
    )

    metrics_lines = [
        json.loads(line)
        for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [row["step"] for row in metrics_lines] == [1, 2], (
        f"Expected exactly 2 unique step rows from rank 0 only, got {[row['step'] for row in metrics_lines]}"
    )

    ema_ckpt = out_dir / "weights_ema_000002.pt"
    latest_ckpt = out_dir / "weights_latest.pt"
    assert ema_ckpt.is_file() and latest_ckpt.is_file()
    loaded_net, loaded_cfg, meta = load_npco_v2_checkpoint(ema_ckpt, device="cpu", use_ema=True)
    assert meta["step"] == 2 and loaded_cfg.width == 16

    s0 = torch.load(snap_dir / "rank_0.pt", map_location="cpu", weights_only=True)
    s1 = torch.load(snap_dir / "rank_1.pt", map_location="cpu", weights_only=True)
    for k in s0["model"]:
        assert float((s0["model"][k] - s1["model"][k]).abs().max().item()) == 0.0, f"DDP model desync on {k}"
    for k in s0["ema"]:
        assert float((s0["ema"][k] - s1["ema"][k]).abs().max().item()) == 0.0, f"DDP EMA desync on {k}"
    for p_disk, p_r0 in zip(loaded_net.parameters(), s0["ema"].values()):
        assert float((p_disk - p_r0).abs().max().item()) == 0.0


def test_auto_bench_ready_events_early_stop_and_promotion_wiring_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Trainer must emit atomic auto_bench/*.ready events, honor stop.json, guard stale dirs, and promote via NPCO v2."""
    dev = torch.device("cpu")
    oracle = _PureSpringOracle(nx=3, ny=2, device=dev)

    def _make_state() -> PhysicsState:
        x0 = oracle.rest_positions.double()
        inert = x0.clone()
        inert[~oracle.pinned, 2] -= 0.04
        return PhysicsState(
            x=x0.clone(),
            x_prev=x0.clone(),
            v_prev=torch.zeros_like(x0),
            inertial=inert,
            x_lag=x0.clone(),
        )

    pool = EpisodePool([TrainingEpisode("smooth", "spring", oracle, _make_state)], seed=0)
    cfg = NPCOv2Config(width=16, latent_dim=8, use_learned_vcycle=True, bptt_window=1, max_escalations=0)
    tcfg = NPCOv2TrainConfig(
        total_steps=4,
        lr=1e-3,
        episodes_per_step=1,
        k_choices=(2,),
        max_escalations_train=0,
        save_interval=2,
        log_interval=2,
        seed=0,
        auto_bench="funnel",
        screen_scene="cnt_narrow_slide",
        screen_k=15,
        screen_patience=2,
    )
    model = NPCOv2Net(use_learned_vcycle=True, width=16, latent_dim=8).to(dev)
    trainer = NPCOv2Trainer(model, cfg, tcfg, pool)
    out_dir = tmp_path / "run_autobench"
    observed_ready: dict[str, object] = {}

    orig_publish = trainer._publish_checkpoint_event

    def _spy_publish(events_dir: Path, step: int) -> None:
        # Checkpoint must already exist on disk BEFORE the ready event is emitted
        assert (out_dir / f"weights_ema_{step:06d}.pt").is_file()
        orig_publish(events_dir, step)
        ready_path = events_dir / f"{step:09d}.ready"
        assert ready_path.is_file(), f"Expected atomic {ready_path}"
        assert not ready_path.with_suffix(".tmp").exists()
        payload = json.loads(ready_path.read_text(encoding="utf-8"))
        observed_ready.update(payload)
        ckpt_file = out_dir / str(payload["ckpt"])
        assert ckpt_file.is_file(), f"Ready event referenced missing checkpoint {ckpt_file}"
        load_npco_v2_checkpoint(ckpt_file, device="cpu", use_ema=True)
        # Simulate external screener writing stop.json right after receiving the ready event
        if step == 2:
            (events_dir / "stop.json").write_text(
                json.dumps({"step": 2, "reason": "test_patience_exceeded"}),
                encoding="utf-8",
            )

    monkeypatch.setattr(trainer, "_publish_checkpoint_event", _spy_publish)
    hist = trainer.train(4, out_dir=out_dir)
    assert len(hist) == 2, f"Trainer should stop early after stop.json at step 2, ran {len(hist)} steps"
    assert observed_ready["step"] == 2
    assert observed_ready["ckpt"] == "weights_ema_000002.pt"
    assert observed_ready["scene"] == "cnt_narrow_slide"
    assert observed_ready["k"] == 15
    assert observed_ready["patience"] == 2
    early_stop = json.loads((out_dir / "early_stop.json").read_text(encoding="utf-8"))
    assert early_stop["stopped_at_step"] == 2
    assert early_stop["reason"] == "test_patience_exceeded"

    # Reusing a stale auto_bench output dir must fail fast
    with pytest.raises(FileExistsError, match="auto_bench"):
        trainer.train(2, out_dir=out_dir)

    # Promotion in autobench.py must target nedo.benchmark.unified_bench (never retired nedo.bench_v2.unified)
    sys.path.insert(0, str(REPO_ROOT))
    try:
        from scripts.cluster import autobench
    finally:
        if sys.path and sys.path[0] == str(REPO_ROOT):
            sys.path.pop(0)

    captured_cmds: list[list[str]] = []
    ckpt_path = out_dir / "weights_ema_000002.pt"
    import hashlib

    sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    dest = out_dir / "bench_000002"
    dest.mkdir(parents=True, exist_ok=True)
    eval_args = SimpleNamespace(out=out_dir, device="0", lane_lock=None, repo=REPO_ROOT)

    def _fake_run_gpu(_args, cmd: list[str], _log: Path) -> None:
        captured_cmds.append(list(cmd))
        out_idx = cmd.index("--out") + 1
        name_idx = cmd.index("--name") + 1
        summary_dir = Path(cmd[out_idx])
        summary_dir.mkdir(parents=True, exist_ok=True)
        run_name = cmd[name_idx]
        (summary_dir / "bench_summary.json").write_text(
            json.dumps(
                {
                    "profile": "standard",
                    "ckpt": str(ckpt_path),
                    "by_k": {
                        "15": {"reports": {run_name: {"stage1_pass": True}}},
                        "30": {"reports": {run_name: {"stage1_pass": True}}},
                    },
                }
            ),
            encoding="utf-8",
        )

    monkeypatch.setattr(autobench, "run_gpu", _fake_run_gpu)
    autobench.evaluate(
        eval_args,
        ckpt_path,
        dest,
        {"step": 2, "profile": "standard", "ckpt_sha256": sha, "passed": True},
    )
    assert len(captured_cmds) == 1
    assert "nedo.benchmark.unified_bench" in captured_cmds[0]
    assert "nedo.bench_v2.unified" not in captured_cmds[0]
    full_res = json.loads((dest / "full.json").read_text(encoding="utf-8"))
    assert full_res["status"] == "complete" and full_res["stage1_pass"] is True


def _write_minimal_beam_plan(tmp_path: Path, *, steps: int = 2, iterations: int = 2) -> Path:
    plan = {
        "base_config": str((REPO_ROOT / "configs" / "default.yaml").resolve()),
        "steps": steps,
        "save_stride": 1,
        "check_stride": 1,
        "physics": {"body_contact_stiffness": 0.0, "cloth_contact_stiffness": 0.0},
        "solver": {"iterations": iterations, "dat": False, "cuda_graph": False},
        "material": {"density": 1000.0, "young_modulus": 1e5},
        "scene": {
            "type": "layered_beam",
            "cells": [2, 1, 1],
            "cell_size": 0.05,
            "bands": 2,
            "duration": 0.02,
        },
    }
    cfg_path = tmp_path / "beam.yaml"
    cfg_path.write_text(yaml.safe_dump(plan), encoding="utf-8")
    return cfg_path


def test_rollout_fails_fast_on_explosion_and_preserves_valid_frames_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When UnifiedSolver detects NaN/explosion on frame 2, run_rollout must fail fast and retain frames [0, 1]."""
    cfg_path = _write_minimal_beam_plan(tmp_path, steps=2, iterations=2)
    out_dir = tmp_path / "rollout_fail"
    frame_counter = {"n": 0}

    orig_make_state = SceneOracle.make_physics_state

    def _counting_make_state(self: SceneOracle, *args, **kwargs):
        frame_counter["n"] += 1
        return orig_make_state(self, *args, **kwargs)

    def _fake_eval_step(
        self: SceneOracle,
        phys: PhysicsState,
        x_f64: torch.Tensor,
        *,
        x_lag: torch.Tensor | None = None,
        need_energy: bool = True,
        need_contact_pack: bool = True,
    ) -> OracleEval:
        del x_lag, need_energy, need_contact_pack
        n = self.num_nodes
        h6 = torch.zeros((n, 6), dtype=torch.float32, device=self.device)
        h6[:, :3] = 100.0
        if frame_counter["n"] >= 2:
            g_nan = torch.full((n, 3), float("nan"), dtype=torch.float64, device=self.device)
            return OracleEval(energy=float("nan"), grad_f64=g_nan, hess6_f32=h6)
        diff = (x_f64 - phys.inertial).masked_fill(self.pinned[:, None], 0.0)
        e = float(50.0 * (diff * diff).sum().item())
        g = (100.0 * diff).masked_fill(self.pinned[:, None], 0.0)
        return OracleEval(energy=e, grad_f64=g, hess6_f32=h6)

    def _fake_eval_energy(
        self: SceneOracle,
        phys: PhysicsState,
        x_f64: torch.Tensor,
        *,
        x_lag: torch.Tensor | None = None,
    ) -> float:
        del x_lag
        diff = (x_f64 - phys.inertial).masked_fill(self.pinned[:, None], 0.0)
        return float(50.0 * (diff * diff).sum().item())

    def _fake_terms(self: SceneOracle, phys: PhysicsState, *, iters_run: int = 0) -> dict[str, float]:
        del phys
        return {"total": 0.0, "iters": float(iters_run)}

    monkeypatch.setattr(SceneOracle, "make_physics_state", _counting_make_state)
    monkeypatch.setattr(SceneOracle, "evaluate_step", _fake_eval_step)
    monkeypatch.setattr(SceneOracle, "evaluate_lagged_energy", _fake_eval_energy)
    monkeypatch.setattr(SceneOracle, "compute_energy_terms", _fake_terms)

    with pytest.raises(RuntimeError, match=r"exploded.*frame 2/2"):
        run_rollout(cfg_path, REPO_ROOT / "checkpoints" / "npco_v2.pt", out_dir, device="cpu")

    result = json.loads((out_dir / "result.json").read_text(encoding="utf-8"))
    assert result["status"] == "failed"
    assert result["steps"] == 1
    assert result["total_steps"] == 2
    assert result["failure"] is not None and "exploded" in result["failure"]

    npz = np.load(out_dir / "rollout.npz")
    assert npz["saved_steps"].tolist() == [0, 1]
    assert np.isfinite(npz["positions"]).all()


class _ZeroGradMovingBodyOracle(_PureSpringOracle):
    """Zero-gradient equilibrium cloth paired with a kinematic/joint moving-body target."""

    def __init__(self, *, max_body_step: float | None = None, device: torch.device | None = None) -> None:
        super().__init__(nx=3, ny=2, device=device)
        self.max_body_step = max_body_step
        self.project_calls = 0

    @property
    def step_policy(self) -> StepPolicy:
        return StepPolicy(use_line_search=False, enable_tier1=False)

    @torch.no_grad()
    def evaluate(
        self,
        phys: PhysicsState,
        x_f64: torch.Tensor,
        *,
        x_lag: torch.Tensor | None = None,
    ) -> OracleEval:
        del phys, x_f64, x_lag
        n = self.num_nodes
        h6 = torch.zeros((n, 6), dtype=torch.float32, device=self.device)
        h6[:, :3] = 10.0
        return OracleEval(
            energy=0.0,
            grad_f64=torch.zeros((n, 3), dtype=torch.float64, device=self.device),
            hess6_f32=h6,
        )

    def project_feasible(
        self,
        phys: PhysicsState,
        x_base_f64: torch.Tensor,
        x_prop_f64: torch.Tensor,
        *,
        advance_body: bool = False,
    ) -> ProjectionResult:
        del x_base_f64
        self.project_calls += 1
        b_next = phys.body_pos
        if advance_body and phys.body_pos is not None and phys.body_target is not None:
            delta = phys.body_target - phys.body_pos
            if self.max_body_step is None:
                b_next = phys.body_target.clone()
            else:
                norm = float(delta.abs().max().item())
                frac = min(1.0, self.max_body_step / max(norm, 1e-12))
                b_next = phys.body_pos + frac * delta
        zeros_nrm = torch.zeros((self.num_nodes, 3), dtype=torch.float64, device=self.device)
        return ProjectionResult(
            x_dat_f64=x_prop_f64.clone(),
            body_positions=b_next,
            needs_refresh=False,
            clipped_mask=torch.zeros(self.num_nodes, dtype=torch.bool, device=self.device),
            avg_normals_f64=zeros_nrm,
            win_normals_f64=zeros_nrm,
            clip_normals_f64=zeros_nrm,
        )


def test_zero_grad_equilibrium_still_advances_moving_body_target() -> None:
    """Zero cloth gradient must not early-return before moving body_pos reaches body_target."""
    dev = torch.device("cpu")
    cfg = NPCOv2Config(width=16, latent_dim=8, use_fused_kernels=False, max_escalations=0)

    # Case 1: unobstructed 100 mm body target advances in 1 iteration and stops cleanly on iter 2
    oracle_one = _ZeroGradMovingBodyOracle(max_body_step=None, device=dev)
    x0 = oracle_one.rest_positions.double().clone()
    body_start = torch.tensor([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]], dtype=torch.float32, device=dev)
    body_target = body_start + torch.tensor([[0.0, 0.1, 0.0]], dtype=torch.float32, device=dev)
    phys_one = dataclasses.replace(
        _make_spring_phys(oracle_one, x0),
        body_pos=body_start.clone(),
        body_target=body_target.clone(),
    )
    res_one = UnifiedSolver(model=None, cfg=cfg).solve_frame(
        oracle_one,
        phys_one,
        OptimizerState.zeros(oracle_one.num_nodes, cfg.latent_dim, dev),
        SolverBudget(K=5, max_escalations=0),
    )
    assert res_one.telemetry.iters_run == 1
    assert oracle_one.project_calls == 1
    assert res_one.phys.body_pos is not None
    assert float((res_one.phys.body_pos - body_target).abs().max().item()) < 1e-7

    # Case 2: 50 mm per-step substepped advancement reaches 100 mm target in 2 iterations
    oracle_two = _ZeroGradMovingBodyOracle(max_body_step=0.05, device=dev)
    phys_two = dataclasses.replace(
        _make_spring_phys(oracle_two, x0),
        body_pos=body_start.clone(),
        body_target=body_target.clone(),
    )
    res_two = UnifiedSolver(model=None, cfg=cfg).solve_frame(
        oracle_two,
        phys_two,
        OptimizerState.zeros(oracle_two.num_nodes, cfg.latent_dim, dev),
        SolverBudget(K=5, max_escalations=0),
    )
    assert res_two.telemetry.iters_run == 2
    assert oracle_two.project_calls == 2
    assert res_two.phys.body_pos is not None
    assert float((res_two.phys.body_pos - body_target).abs().max().item()) < 1e-7


class _FrictionLagEnergyOracle(_PureSpringOracle):
    """Oracle returning distinct lagged (x_lag != x) vs unlagged (x_lag == x) friction energies."""

    def __init__(self, *, lagged_energy: float, unlagged_energy: float, device: torch.device | None = None) -> None:
        super().__init__(nx=3, ny=2, device=device)
        self.lagged_energy = float(lagged_energy)
        self.unlagged_energy = float(unlagged_energy)
        self.unlagged_eval_calls = 0

    @torch.no_grad()
    def evaluate(
        self,
        phys: PhysicsState,
        x_f64: torch.Tensor,
        *,
        x_lag: torch.Tensor | None = None,
    ) -> OracleEval:
        ev = super().evaluate(phys, x_f64, x_lag=x_lag)
        return OracleEval(energy=1.0, grad_f64=ev.grad_f64, hess6_f32=ev.hess6_f32)

    def evaluate_lagged_energy(
        self,
        phys: PhysicsState,
        x_f64: torch.Tensor,
        *,
        x_lag: torch.Tensor | None = None,
    ) -> float:
        del phys
        if x_lag is not None and torch.equal(x_f64, x_lag):
            self.unlagged_eval_calls += 1
            return self.unlagged_energy
        return self.lagged_energy


def test_time_to_eps_evaluates_fresh_unlagged_energy_not_cached_lagged() -> None:
    """`time_to_eps_ms` must evaluate unlagged friction energy at `(phys.x, x_lag=phys.x)`, not cached lagged LS energy."""
    dev = torch.device("cpu")
    cfg = NPCOv2Config(width=16, latent_dim=8, use_fused_kernels=False, max_escalations=0)
    budget = SolverBudget(K=2, max_escalations=0, target_eps=0.01, e_init_ref=1.0, e_star_ref=0.0)

    # True unlagged gap 0.00935 <= 0.01 while lagged LS cache 0.01321 > 0.01 -> MUST record time_to_eps_ms
    oracle_hit = _FrictionLagEnergyOracle(lagged_energy=0.01321, unlagged_energy=0.00935, device=dev)
    x0 = oracle_hit.rest_positions.double().clone()
    x0[~oracle_hit.pinned] += 0.04
    phys_hit = _make_spring_phys(oracle_hit, x0)
    res_hit = UnifiedSolver(model=None, cfg=cfg).solve_frame(
        oracle_hit,
        phys_hit,
        OptimizerState.zeros(oracle_hit.num_nodes, cfg.latent_dim, dev),
        budget,
    )
    assert res_hit.phys.cached_energy == pytest.approx(0.01321)
    assert oracle_hit.unlagged_eval_calls >= 1
    assert res_hit.telemetry.time_to_eps_ms is not None and res_hit.telemetry.time_to_eps_ms >= 0.0

    # Converse: lagged LS cache 0.00935 <= 0.01 while true unlagged gap 0.01321 > 0.01 -> MUST NOT falsely trigger
    oracle_miss = _FrictionLagEnergyOracle(lagged_energy=0.00935, unlagged_energy=0.01321, device=dev)
    phys_miss = _make_spring_phys(oracle_miss, x0)
    res_miss = UnifiedSolver(model=None, cfg=cfg).solve_frame(
        oracle_miss,
        phys_miss,
        OptimizerState.zeros(oracle_miss.num_nodes, cfg.latent_dim, dev),
        budget,
    )
    assert res_miss.phys.cached_energy == pytest.approx(0.00935)
    assert oracle_miss.unlagged_eval_calls >= 1
    assert res_miss.telemetry.time_to_eps_ms is None


@pytest.mark.cuda
def test_rollout_nan_gradient_injection_fails_fast_cuda(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real CUDA 2-frame beam rollout with injected NaN gradient on frame 2 must fail fast and retain frames [0, 1]."""
    cfg_path = _write_minimal_beam_plan(tmp_path, steps=2, iterations=2)
    out_dir = tmp_path / "rollout_fail_cuda"
    frame_counter = {"n": 0}

    orig_make_state = SceneOracle.make_physics_state
    orig_eval_step = SceneOracle.evaluate_step

    def _counting_make_state(self: SceneOracle, *args, **kwargs):
        frame_counter["n"] += 1
        return orig_make_state(self, *args, **kwargs)

    def _inject_nan_on_frame2(
        self: SceneOracle,
        phys: PhysicsState,
        x_f64: torch.Tensor,
        *,
        x_lag: torch.Tensor | None = None,
        need_energy: bool = True,
        need_contact_pack: bool = True,
    ) -> OracleEval:
        ev = orig_eval_step(
            self,
            phys,
            x_f64,
            x_lag=x_lag,
            need_energy=need_energy,
            need_contact_pack=need_contact_pack,
        )
        if frame_counter["n"] >= 2:
            return OracleEval(
                energy=float("nan"),
                grad_f64=torch.full_like(ev.grad_f64, float("nan")),
                hess6_f32=ev.hess6_f32,
                contact_pack=ev.contact_pack,
            )
        return ev

    monkeypatch.setattr(SceneOracle, "make_physics_state", _counting_make_state)
    monkeypatch.setattr(SceneOracle, "evaluate_step", _inject_nan_on_frame2)

    with pytest.raises(RuntimeError, match=r"exploded.*frame 2/2"):
        run_rollout(cfg_path, REPO_ROOT / "checkpoints" / "npco_v2.pt", out_dir, device="cuda")

    result = json.loads((out_dir / "result.json").read_text(encoding="utf-8"))
    assert result["status"] == "failed"
    assert result["steps"] == 1
    assert result["total_steps"] == 2
    assert result["failure"] is not None and "exploded" in result["failure"]
    npz = np.load(out_dir / "rollout.npz")
    assert npz["saved_steps"].tolist() == [0, 1]
    assert np.isfinite(npz["positions"]).all()


@pytest.mark.cuda
def test_unified_bench_promotes_npco_v2_checkpoint_cuda(tmp_path: Path) -> None:
    """End-to-end CUDA promotion via `nedo.benchmark.unified_bench` must score `checkpoints/npco_v2.pt` cleanly."""
    from nedo.benchmark.unified_bench import main as unified_bench_main

    ckpt = REPO_ROOT / "checkpoints" / "npco_v2.pt"
    out_dir = tmp_path / "bench_out"
    rc = unified_bench_main(
        [
            "--scenes",
            "canary_equilibrium",
            "--K",
            "2",
            "--stage",
            "1",
            "--rollout-frames",
            "1",
            "--ckpt",
            str(ckpt),
            "--name",
            "npco_promo_smoke",
            "--ref-cache",
            str(tmp_path / "refs"),
            "--out",
            str(out_dir),
            "--no-ledger",
            "--device",
            "cuda",
        ]
    )
    assert rc == 0
    summary = json.loads((out_dir / "bench_summary.json").read_text(encoding="utf-8"))
    assert summary["ckpt"] == str(ckpt)
    report = summary["by_k"]["2"]["reports"]["npco_promo_smoke"]
    assert isinstance(report["stage1_pass"], bool)
