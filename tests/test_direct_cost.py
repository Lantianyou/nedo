"""Focused CPU tests for CoupledSystemOracle.evaluate_direct_step cost reduction and telemetry."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest
import torch

from nedo.data.coupled import CoupledCurriculumSampler
from nedo.numerics.coarsening import MeshGraph
from nedo.solver import (
    CoupledSystemOracle,
    OptimizerState,
    SolverBudget,
    StepPolicy,
    UnifiedSolver,
)


@dataclass
class _FakeSlice:
    name: str
    start: int
    stop: int

    @property
    def sl(self) -> slice:
        return slice(self.start, self.stop)


class _FakeSystemBase:
    """Minimal fake CoupledSystem recording exact eval_all flags."""

    def __init__(
        self,
        *,
        domain: str = "cloth",
        extra_attrs: dict[str, Any] | None = None,
    ) -> None:
        self.device = torch.device("cpu")
        self.dt = 0.01
        self.num_nodes = 4
        self.initial_positions = torch.tensor(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
            dtype=torch.float32,
        )
        self.initial_velocity = torch.zeros_like(self.initial_positions)
        self.pinned = torch.tensor([True, False, False, False], dtype=torch.bool)
        self.inertia_diag = torch.full((4,), 10.0, dtype=torch.float32)
        edges = torch.tensor([[0, 1, 0, 2, 1, 3, 2, 3], [1, 0, 2, 0, 3, 1, 3, 2]], dtype=torch.int64)
        loops = torch.arange(4, dtype=torch.int64).expand(2, -1)
        self.adjacency = torch.cat((edges, loops), dim=1)

        self.surface_ipc_engine: Any = None
        self.surface_ipc_config: Any = None
        self.rigid_dat: Any = None
        self.abd: Any = None
        self.rod: Any = None
        self.tet: Any = None
        self.cloth_model: Any = None
        self.body_vertex_couplings: list[Any] = []
        self.vertex_spring_couplings: list[Any] = []
        self.slices: dict[str, Any] = {}

        if domain == "cloth":
            self.cloth_model = object()
            self.slices = {"cloth": _FakeSlice("cloth", 0, 4)}
        elif domain == "tet":
            self.tet = object()
            self.slices = {"tet": _FakeSlice("tet", 0, 4)}
        elif domain == "rod":
            self.rod = object()
            self.slices = {"rod": _FakeSlice("rod", 0, 4)}
        elif domain == "custom":
            self.slices = {"custom": _FakeSlice("custom", 0, 4)}
        elif domain == "cloth+tet":
            self.cloth_model = object()
            self.tet = object()
            self.slices = {"cloth": _FakeSlice("cloth", 0, 2), "tet": _FakeSlice("tet", 2, 4)}

        if extra_attrs:
            for k, v in extra_attrs.items():
                setattr(self, k, v)

        self.eval_all_calls: list[tuple[bool, bool, bool]] = []
        self.energy_f64_calls: int = 0
        self.target = self.initial_positions.double().clone()
        self.target[1:, 1] -= 0.25

    def _potential_f64(self, x64: torch.Tensor, inertial64: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        diff = x64 - inertial64
        g = 10.0 * diff
        g[:, 1] += 2.0
        e = 5.0 * diff.square().sum() + (2.0 * x64[:, 1]).sum()
        return e, g

    def eval_all(
        self,
        x: torch.Tensor,
        inertial: torch.Tensor,
        current: torch.Tensor,
        *,
        need_energy: bool = True,
        need_grad: bool = True,
        need_hess: bool = True,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        del current
        self.eval_all_calls.append((bool(need_energy), bool(need_grad), bool(need_hess)))
        e64, g64 = self._potential_f64(x.double(), inertial.double())
        e_out = e64.float() if need_energy else None
        g_out = g64.float() if need_grad else None
        h_out = None
        if need_hess:
            h_out = torch.zeros((self.num_nodes, 6), dtype=torch.float32, device=x.device)
            h_out[:, :3] = 10.0
        return e_out, g_out, h_out


class _FakeSystem(_FakeSystemBase):
    """Fake CoupledSystem with explicit energy_f64."""

    def energy_f64(self, x: torch.Tensor, inertial: torch.Tensor, current: torch.Tensor) -> torch.Tensor:
        del current
        self.energy_f64_calls += 1
        e64, _ = self._potential_f64(x.double(), inertial.double())
        return e64


class _SimpleDirectModel(torch.nn.Module):
    initial_scale = 1e-2

    def __init__(self, step_size: float = 0.02) -> None:
        super().__init__()
        self.gain = torch.nn.Parameter(torch.tensor(-float(step_size)))

    def forward(self, grad, last_grad, last_step, log_scale, pinned, graph, iteration):
        del last_grad, last_step, pinned, iteration
        assert type(graph) is MeshGraph
        return grad * self.gain, log_scale


@pytest.mark.parametrize("domain", ["cloth", "tet"])
def test_direct_fast_step_exact_flags_no_ls(domain: str) -> None:
    sys_obj = _FakeSystem(domain=domain)
    policy = StepPolicy(use_line_search=False, enable_tier1=False, disable_global_cap=True)
    oracle = CoupledSystemOracle(sys_obj, step_policy_override=policy)
    sys_obj.eval_all_calls.clear()
    sys_obj.energy_f64_calls = 0

    solver = UnifiedSolver(None, direct_model=_SimpleDirectModel())
    phys = oracle.make_physics_state()
    opt = OptimizerState.zeros(oracle.num_nodes, 0, oracle.device)

    res = solver.solve_frame(oracle, phys, opt, SolverBudget(K=3), record_trace=False)
    t = res.telemetry
    assert not t.exploded
    assert t.iters_run == 3
    assert sys_obj.eval_all_calls == [(False, True, False)] * 3
    assert sys_obj.energy_f64_calls == 0
    assert t.direct_fast_evals == 3
    assert t.full_evals == 0
    assert t.grad_evals == 3
    assert t.energy_evals == 0
    assert t.line_search_calls == 0
    assert t.global_cap_applied == 0


@pytest.mark.parametrize("domain", ["cloth", "tet"])
def test_direct_fast_step_exact_flags_with_ls_and_no_improper_energy_cache_reuse(domain: str) -> None:
    sys_obj = _FakeSystem(domain=domain)
    policy = StepPolicy(use_line_search=True, enable_tier1=False, disable_global_cap=False)
    oracle = CoupledSystemOracle(sys_obj, step_policy_override=policy)
    sys_obj.eval_all_calls.clear()
    sys_obj.energy_f64_calls = 0

    solver = UnifiedSolver(None, direct_model=_SimpleDirectModel())
    phys = oracle.make_physics_state()
    # Pre-seed a bogus cached_energy; evaluate_direct_step must never improperly reuse it.
    phys.cached_energy = -999999.0
    opt = OptimizerState.zeros(oracle.num_nodes, 0, oracle.device)

    res = solver.solve_frame(oracle, phys, opt, SolverBudget(K=3), record_trace=False)
    t = res.telemetry
    assert not t.exploded
    assert t.iters_run == 3
    # energy_f64 exists -> eval_all skips f32 energy AND hessian
    assert sys_obj.eval_all_calls == [(False, True, False)] * 3
    # 3 step-start energy_f64 calls (not cached!) + >= 3 line-search trial energy_f64 calls
    assert sys_obj.energy_f64_calls == t.energy_evals
    assert sys_obj.energy_f64_calls >= 6
    assert t.direct_fast_evals == 3
    assert t.full_evals == 0
    assert t.line_search_calls == 3
    assert t.global_cap_applied == 3


def test_direct_fast_step_without_energy_f64_uses_e32_only_when_needed() -> None:
    sys_obj = _FakeSystemBase(domain="cloth")
    policy = StepPolicy(use_line_search=True, enable_tier1=False, disable_global_cap=False)
    oracle = CoupledSystemOracle(sys_obj, step_policy_override=policy)
    sys_obj.eval_all_calls.clear()

    solver = UnifiedSolver(None, direct_model=_SimpleDirectModel())
    res = solver.solve_frame(
        oracle,
        oracle.make_physics_state(),
        OptimizerState.zeros(oracle.num_nodes, 0, oracle.device),
        SolverBudget(K=2),
        record_trace=False,
    )
    assert res.telemetry.direct_fast_evals == 2
    assert res.telemetry.full_evals == 0
    # First eval of each iter is evaluate_direct_step (need_energy=True, need_grad=True, need_hess=False);
    # subsequent calls are evaluate_lagged_energy (need_energy=True, need_grad=False, need_hess=False).
    grad_calls = [c for c in sys_obj.eval_all_calls if c[1]]
    assert grad_calls == [(True, True, False)] * 2
    assert all(not c[2] for c in sys_obj.eval_all_calls)


@pytest.mark.parametrize("use_ls", [True, False])
def test_training_and_numeric_always_use_full_path_with_exact_parity(use_ls: bool) -> None:
    policy = StepPolicy(use_line_search=use_ls, enable_tier1=False, disable_global_cap=not use_ls)

    sys_eval = _FakeSystem(domain="cloth")
    oracle_eval = CoupledSystemOracle(sys_eval, step_policy_override=policy)
    sys_eval.eval_all_calls.clear()
    res_eval = UnifiedSolver(None, direct_model=_SimpleDirectModel()).solve_frame(
        oracle_eval,
        oracle_eval.make_physics_state(),
        OptimizerState.zeros(oracle_eval.num_nodes, 0, oracle_eval.device),
        SolverBudget(K=3),
        record_trace=False,
    )

    sys_train = _FakeSystem(domain="cloth")
    oracle_train = CoupledSystemOracle(sys_train, step_policy_override=policy)
    sys_train.eval_all_calls.clear()
    res_train = UnifiedSolver(None, direct_model=_SimpleDirectModel()).solve_frame(
        oracle_train,
        oracle_train.make_physics_state(),
        OptimizerState.zeros(oracle_train.num_nodes, 0, oracle_train.device),
        SolverBudget(K=3),
        record_trace=True,
    )

    assert res_eval.telemetry.direct_fast_evals == 3 and res_eval.telemetry.full_evals == 0
    assert res_train.telemetry.direct_fast_evals == 0 and res_train.telemetry.full_evals == 3
    assert sys_train.eval_all_calls[:3] == [(True, True, True)] * 3
    torch.testing.assert_close(res_eval.phys.x, res_train.phys.x, atol=0.0, rtol=0.0)

    # Hybrid / numeric mode (direct_model=None) must never take direct fast path
    sys_num = _FakeSystem(domain="cloth")
    oracle_num = CoupledSystemOracle(sys_num, step_policy_override=policy)
    sys_num.eval_all_calls.clear()
    res_num = UnifiedSolver(None).solve_frame(
        oracle_num,
        oracle_num.make_physics_state(),
        OptimizerState.zeros(oracle_num.num_nodes, 0, oracle_num.device),
        SolverBudget(K=2),
        record_trace=False,
    )
    assert res_num.telemetry.direct_fast_evals == 0
    assert res_num.telemetry.full_evals == res_num.telemetry.grad_evals
    assert all(c == (True, True, True) for c in sys_num.eval_all_calls)


@pytest.mark.parametrize(
    "domain,extra",
    [
        ("cloth", {"surface_ipc_config": object()}),
        ("cloth", {"body_vertex_couplings": [object()]}),
        ("tet", {"vertex_spring_couplings": [object()]}),
        ("rod", {}),
        ("custom", {}),
        ("cloth+tet", {}),
    ],
)
def test_direct_fast_step_guard_falls_back_on_unusual_or_coupled_systems(
    domain: str,
    extra: dict[str, Any],
) -> None:
    sys_obj = _FakeSystem(domain=domain, extra_attrs=extra)
    policy = StepPolicy(use_line_search=False, enable_tier1=False, disable_global_cap=True)
    oracle = CoupledSystemOracle(sys_obj, step_policy_override=policy)
    sys_obj.eval_all_calls.clear()

    res = UnifiedSolver(None, direct_model=_SimpleDirectModel()).solve_frame(
        oracle,
        oracle.make_physics_state(),
        OptimizerState.zeros(oracle.num_nodes, 0, oracle.device),
        SolverBudget(K=2),
        record_trace=False,
    )
    assert res.telemetry.direct_fast_evals == 0
    assert res.telemetry.full_evals == 2
    assert sys_obj.eval_all_calls == [(True, True, True)] * 2


def test_direct_fast_step_guard_rejects_contact_and_abd_attributes() -> None:
    for attr in ("surface_ipc_engine", "rigid_dat", "abd"):
        sys_obj = _FakeSystem(domain="cloth", extra_attrs={attr: object()})
        oracle = CoupledSystemOracle(sys_obj)
        assert not oracle._can_use_direct_fast_eval(), f"{attr} must force full fallback"


def test_cap_step_is_host_sync_free_and_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    def _forbid_item(self: torch.Tensor) -> Any:
        pytest.fail("Tensor.item() host sync called inside _cap_step")

    monkeypatch.setattr(torch.Tensor, "item", _forbid_item)

    dx_small = torch.tensor([[0.01, 0.0, 0.0], [0.0, 0.02, 0.0]], dtype=torch.float64, requires_grad=True)
    out_small = UnifiedSolver._cap_step(dx_small, 0.05)
    assert torch.equal(out_small.detach(), dx_small.detach())
    out_small.sum().backward()
    assert dx_small.grad is not None and torch.equal(dx_small.grad, torch.ones_like(dx_small))

    dx_big = torch.tensor([[0.3, 0.4, 0.0], [0.0, 0.1, 0.0]], dtype=torch.float64, requires_grad=True)
    out_big = UnifiedSolver._cap_step(dx_big, 0.25)
    torch.testing.assert_close(out_big.detach(), dx_big.detach() * 0.5, atol=0.0, rtol=0.0)
    out_big.sum().backward()
    assert dx_big.grad is not None
    torch.testing.assert_close(dx_big.grad, torch.full_like(dx_big, 0.5), atol=0.0, rtol=0.0)


def test_real_rod_abd_coupled_system_falls_back_on_cpu() -> None:
    dev = torch.device("cpu")
    sys_obj = CoupledCurriculumSampler(seed=17, device=dev).sample(0, combination="rod+abd")
    oracle = CoupledSystemOracle(sys_obj)
    assert not oracle._can_use_direct_fast_eval()
    res = UnifiedSolver(None, direct_model=_SimpleDirectModel(1e-4)).solve_frame(
        oracle,
        oracle.make_physics_state(),
        OptimizerState.zeros(oracle.num_nodes, 0, dev),
        SolverBudget(K=2),
        record_trace=False,
    )
    assert not res.telemetry.exploded
    assert res.telemetry.direct_fast_evals == 0
    assert res.telemetry.full_evals == res.telemetry.grad_evals == 2
    assert res.telemetry.line_search_calls == 2
    assert res.telemetry.global_cap_applied == 2


def test_plain_direct_setup_defers_stiffness_and_allows_switching_to_hybrid() -> None:
    system = _FakeSystem(domain="tet")
    oracle = CoupledSystemOracle(system, prefer_direct=True)
    assert system.eval_all_calls == []
    solver = UnifiedSolver(None, direct_model=_SimpleDirectModel())
    solver.solve_frame(oracle, oracle.make_physics_state(), OptimizerState.zeros(oracle.num_nodes, 0, oracle.device),
                       SolverBudget(K=2), record_trace=False)
    assert all(not flags[2] for flags in system.eval_all_calls)
    assert oracle.direct_graph is not None
    assert torch.equal(oracle.direct_graph.row_ptr, oracle.mesh_graph.row_ptr)
    assert torch.equal(oracle.direct_graph.neighbors, oracle.mesh_graph.neighbors)
    assert sum(flags[2] for flags in system.eval_all_calls) == 1
    assert oracle.sa_cache is not None


@pytest.mark.parametrize("domain", ["cloth", "tet"])
@pytest.mark.parametrize("gain", [0.02, -0.02])
def test_accepted_trial_reuse_is_frame_local(domain, gain):
    def run(reuse, trace=False):
        system = _FakeSystem(domain=domain)
        oracle = CoupledSystemOracle(system, prefer_direct=True)
        solver = UnifiedSolver(None, direct_model=_SimpleDirectModel(gain), reuse_direct_energy=reuse)
        phys = oracle.make_physics_state()
        opt = OptimizerState.zeros(oracle.num_nodes, 0, oracle.device)
        # A caller may hand iterate a stale value. Only consecutive steps of
        # solve_frame may reuse accepted trials.
        phys.cached_energy = -999999.0
        solver.iterate(oracle, phys, opt, iter_idx=2, max_escalations=0)
        assert system.energy_f64_calls >= 2
        system.energy_f64_calls = 0
        runs = []
        for _ in range(2):
            phys.cached_energy = -999999.0
            result = solver.solve_frame(oracle, phys, opt, SolverBudget(K=4), record_trace=trace)
            runs.append(result.telemetry)
            phys.inertial = phys.inertial.clone() + 0.01
        if not trace:
            assert system.energy_f64_calls == sum(t.energy_evals for t in runs)
        return phys.x, runs

    orig, base = run(False)
    cached, reuse = run(True)
    torch.testing.assert_close(orig, cached, atol=0, rtol=0)
    for b, r in zip(base, reuse):
        assert b.direct_energy_reuses == 0
        assert r.direct_energy_reuses == (3 if gain > 0 else 0)
        assert b.energy_evals - r.energy_evals == r.direct_energy_reuses
        assert b.tier0_rejects == r.tier0_rejects
    assert all(t.direct_energy_reuses == 0 for t in run(True, trace=True)[1])
