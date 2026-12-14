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

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from tests.test_npco import _PureSpringOracle

from nedo.config import Material, PhysicsConfig, SolverConfig
from nedo.model import ModelBuilder
from nedo.network import NPCOv2Net, ProposalOutput, clip_proposals_to_vcycle
from nedo.numerics.coarsening import build_graph
from nedo.numerics.metric import build_local_metric_f64
from nedo.numerics.sa_amg import SAAMGStateCache
from nedo.numerics.vcycle import build_honest_amg_bundle
from nedo.solver import (
    NPCOv2Config,
    OptimizerState,
    OracleEval,
    PhysicsState,
    SceneOracle,
    SolverBudget,
    StepPolicy,
    SurrogateAnchoredSecantOp,
    UnifiedSolver,
    solve_subspace_4d_anchored,
)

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
