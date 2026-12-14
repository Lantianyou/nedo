"""Coupled multi-physics curriculum sampler and UnifiedSolver/CoupledSystemOracle integration tests."""
from __future__ import annotations

import math

import pytest
import torch

from nedo.data.coupled import COUPLED_COMBINATIONS, COUPLED_DT_CHOICES, CoupledCurriculumSampler
from nedo.network import NPCOv2Net
from nedo.physics.abd import unpack_sym3x3
from nedo.solver import (
    CoupledSystemOracle,
    NPCOv2Config,
    OptimizerState,
    SolverBudget,
    UnifiedSolver,
)


@pytest.mark.cuda
def test_sampler_all_regimes_finite_spd_and_strict_ood_isolation() -> None:
    device = torch.device("cuda")
    sampler = CoupledCurriculumSampler(seed=13, device=device)
    training = [sampler.sample(i) for i in range(len(COUPLED_COMBINATIONS))]
    assert {system.combination for system in training} == set(COUPLED_COMBINATIONS)

    for system in training:
        assert system.dt in COUPLED_DT_CHOICES
        assert 1e2 <= system.stiffness_span <= 1e5
        assert 1.0 <= system.mass_ratio <= 1e3
        assert system.body_vertex_couplings or system.vertex_spring_couplings
        assert bool(system.interface_mask.any())
        energy, gradient, hess6 = system.eval_all(
            system.initial_positions,
            system.initial_positions,
            system.initial_positions,
        )
        assert energy is not None and bool(torch.isfinite(energy))
        assert gradient is not None and bool(torch.isfinite(gradient).all())
        assert hess6 is not None and bool(torch.isfinite(hess6).all())
        eigenvalues = torch.linalg.eigvalsh(unpack_sym3x3(hess6))
        assert float(eigenvalues.min()) > 0.0, system.name
        assert system.name.startswith("train_coupled_")


def test_coupled_system_oracle_and_unified_solver_rod_abd_cpu() -> None:
    """Exercise CoupledSystemOracle + UnifiedSolver forward & W=1 autograd backward on CPU."""
    dev = torch.device("cpu")
    torch.manual_seed(17)
    sampler = CoupledCurriculumSampler(seed=17, device=dev)
    system = sampler.sample(0, combination="rod+abd")
    oracle = CoupledSystemOracle(system)

    cfg = NPCOv2Config(width=32, latent_dim=8, use_learned_vcycle=True, use_fused_kernels=False, max_escalations=0)
    net = NPCOv2Net(use_learned_vcycle=cfg.use_learned_vcycle, width=cfg.width, latent_dim=cfg.latent_dim).to(dev)
    solver = UnifiedSolver(net, cfg)

    phys = oracle.make_physics_state()
    opt = OptimizerState.zeros(oracle.num_nodes, cfg.latent_dim, dev)
    e0 = oracle.evaluate_lagged_energy(phys, phys.x)

    res = solver.solve_frame(oracle, phys, opt, SolverBudget(K=3), record_trace=True)
    assert not res.telemetry.exploded
    assert bool(torch.isfinite(res.phys.x).all())
    assert oracle.evaluate_lagged_energy(res.phys, res.phys.x) <= e0 + 1e-6

    net.zero_grad()
    loss_bd = solver.compute_frame_loss(res, oracle.pinned)
    assert loss_bd.total is not None and bool(torch.isfinite(loss_bd.total))
    loss_bd.total.backward()
    grad_tot = sum(float(p.grad.abs().sum().item()) for p in net.parameters() if p.grad is not None)
    assert math.isfinite(grad_tot) and grad_tot > 0.0


@pytest.mark.cuda
def test_coupled_system_oracle_and_unified_solver_4way_cuda() -> None:
    """Exercise CoupledSystemOracle + UnifiedSolver on a full 4-way coupled system on CUDA."""
    dev = torch.device("cuda")
    torch.manual_seed(19)
    sampler = CoupledCurriculumSampler(seed=19, device=dev)
    system = sampler.sample(0, combination="4way")
    oracle = CoupledSystemOracle(system)

    cfg = NPCOv2Config(width=32, latent_dim=8, use_learned_vcycle=True, use_fused_kernels=True, max_escalations=1)
    net = NPCOv2Net(use_learned_vcycle=cfg.use_learned_vcycle, width=cfg.width, latent_dim=cfg.latent_dim).to(dev)
    solver = UnifiedSolver(net, cfg)

    phys = oracle.make_physics_state()
    opt = OptimizerState.zeros(oracle.num_nodes, cfg.latent_dim, dev)
    res = solver.solve_frame(oracle, phys, opt, SolverBudget(K=3), record_trace=True)
    assert not res.telemetry.exploded
    assert bool(torch.isfinite(res.phys.x).all())

    net.zero_grad()
    loss_bd = solver.compute_frame_loss(res, oracle.pinned)
    assert loss_bd.total is not None and bool(torch.isfinite(loss_bd.total))
    loss_bd.total.backward()
    grad_tot = sum(float(p.grad.abs().sum().item()) for p in net.parameters() if p.grad is not None)
    assert math.isfinite(grad_tot) and grad_tot > 0.0
