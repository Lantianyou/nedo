"""Direct updates share the physics loop, bypass numerical directions and commit projected history."""
from __future__ import annotations

import math

import pytest
import torch
from tests.test_npco import _PureSpringOracle

from nedo.data.coupled import CoupledCurriculumSampler
from nedo.numerics.coarsening import MeshGraph
from nedo.numerics.sa_amg import SAAMGStateCache
from nedo.solver import CoupledSystemOracle, OptimizerState, PhysicsState, SolverBudget, StepPolicy, UnifiedSolver
from nedo.solver import unified as core


class _Direction(torch.nn.Module):
    initial_scale = 1e-4

    def __init__(self, gain=-1.0):
        super().__init__()
        self.gain = torch.nn.Parameter(torch.tensor(gain))
        self.history = []

    def forward(self, grad, last_grad, last_step, log_scale, pinned, graph, iteration):
        assert type(graph) is MeshGraph
        self.history.append((iteration, last_step.clone(), log_scale.clone()))
        return grad * self.gain * 0.0001, log_scale + 0.2


def _state(oracle):
    x = oracle.rest_positions.double().clone()
    target = x.clone()
    target[~oracle.pinned, 2] -= 0.25
    return PhysicsState(x, x.clone(), torch.zeros_like(x), target, x.clone())


def _forbid_numerics(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("A numerical solve leaked into direct mode")

    monkeypatch.setattr(SAAMGStateCache, "get_or_build", forbidden)
    for name in ("build_honest_amg_bundle", "build_local_metric_f64", "apply_learned_spd_vcycle",
                 "solve_tier1_pcg", "solve_subspace_4d_anchored", "solve_subspace_2d_num",
                 "clip_proposals_to_vcycle", "SurrogateAnchoredSecantOp"):
        monkeypatch.setattr(core, name, forbidden)


@pytest.mark.parametrize("line_search", [True, False])
def test_direct_update_train_eval_parity_and_history(monkeypatch, line_search):
    oracle = _PureSpringOracle(floor_z=-0.00003)
    monkeypatch.setattr(type(oracle), "step_policy", StepPolicy(use_line_search=line_search))
    _forbid_numerics(monkeypatch)
    net = _Direction()
    solver = UnifiedSolver(None, direct_model=net)
    opt = OptimizerState.zeros(oracle.num_nodes, 0, oracle.device)
    outputs = []
    for train in (False, True):
        net.history.clear()
        result = solver.solve_frame(oracle, _state(oracle), opt, SolverBudget(K=3), record_trace=train)
        t = result.telemetry
        assert not t.exploded and t.iters_run == 3
        assert t.amg_builds == t.vcycles == t.pcg_iters == t.tier1_escalations == 0
        assert t.secant_ms == 0 and not opt.pending_secant and not opt.secant_s
        assert net.history[0][1].count_nonzero() == 0
        assert torch.allclose(net.history[0][2], torch.full((1, 3), math.log(net.initial_scale)))
        assert torch.allclose(net.history[1][2], net.history[0][2] + 0.2)
        assert torch.allclose(net.history[1][1][~oracle.pinned, 2], torch.tensor(-0.00003))
        assert torch.equal(result.phys.x[oracle.pinned], result.phys.x_prev[oracle.pinned])
        outputs.append(result.phys.x)
    torch.testing.assert_close(*outputs, atol=0, rtol=0)
    loss = solver.compute_frame_loss(result, oracle.pinned)
    assert loss.total is not None
    loss.total.backward()
    assert net.gain.grad is not None and torch.isfinite(net.gain.grad)


def test_rejected_direct_update_preserves_controller_and_provides_gradient(monkeypatch):
    oracle = _PureSpringOracle()
    _forbid_numerics(monkeypatch)
    net = _Direction(1.0)
    solver = UnifiedSolver(None, direct_model=net)
    opt = OptimizerState.zeros(oracle.num_nodes, 0, oracle.device)
    result = solver.solve_frame(oracle, _state(oracle), opt, SolverBudget(K=2), record_trace=True)
    assert result.telemetry.tier0_rejects == 2 and opt.log_scale is None
    assert opt.last_step.count_nonzero() == 0
    torch.testing.assert_close(net.history[0][2], net.history[1][2])
    loss = solver.compute_frame_loss(result, oracle.pinned)
    assert loss.total is not None
    loss.total.backward()
    assert net.gain.grad is not None and net.gain.grad > 0


def test_nonfinite_direct_model_fails_before_projection():
    oracle = _PureSpringOracle()
    solver = UnifiedSolver(None, direct_model=_Direction(float("nan")))
    opt = OptimizerState.zeros(oracle.num_nodes, 0, oracle.device)
    result = solver.solve_frame(oracle, _state(oracle), opt, SolverBudget(K=2))
    assert result.telemetry.exploded and not result.telemetry.tier0_accepts
    assert torch.equal(result.phys.x, result.phys.x_prev)


def test_direct_coupled_oracle_skips_even_initial_amg_setup(monkeypatch):
    _forbid_numerics(monkeypatch)
    dev = torch.device("cpu")
    oracle = CoupledSystemOracle(CoupledCurriculumSampler(seed=17, device=dev).sample(0, combination="rod+abd"))
    solver = UnifiedSolver(None, direct_model=_Direction())
    opt = OptimizerState.zeros(oracle.num_nodes, 0, dev)
    result = solver.solve_frame(oracle, oracle.make_physics_state(), opt, SolverBudget(K=2))
    assert not result.telemetry.exploded and result.telemetry.iters_run > 0
