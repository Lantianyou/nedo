"""Rung 1 coupled curriculum, backward losses, isolation, and GPU training tests."""
from __future__ import annotations

import pytest
import torch

from nedo.checkpoint import build_optimizer_from_config
from nedo.config import NetworkConfig
from nedo.data.coupled import COUPLED_COMBINATIONS, COUPLED_DT_CHOICES, CoupledCurriculumSampler
from nedo.eval.coupled_benchmarks import build_coupled_crucibles
from nedo.physics.abd import unpack_sym3x3
from nedo.train.batch import _TotalEnergyNormalized
from nedo.train.multiphysics import CoupledFamilyAdapter
from nedo.train.multiphysics.coupled import (
    _CoupledEnergyNormalized,
    _normalized_coupled_backward,
)


def _small_net(device: torch.device):
    config = NetworkConfig(
        width=32,
        depth=1,
        multigrid=True,
        coarse_depth=1,
        coarse_levels=1,
        post_smooth=True,
        per_vertex_scale=True,
        local_features=True,
        latent_dim=4,
        hessian_features="diag3x3",
        coarsen_mode="stiffness_amg",
        coarse_skip=True,
    )
    return build_optimizer_from_config(config, device, train=True)


def _adapter(network, device: torch.device, mode: str, *, seed: int = 5) -> CoupledFamilyAdapter:
    return CoupledFamilyAdapter(
        network,
        device,
        pool_size=2,
        batch_size=2,
        unroll_steps=2,
        grad_norm_mode="l2",
        grad_asinh_scale=1.0,
        seed=seed,
        loss_mode=mode,
        max_verts=1000,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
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

    # A matching family/count signature would permit identical graph topology.
    # Every generated regime must differ from all four fixed OOD scenes in its
    # regime, in addition to living in a separate training-only name namespace.
    ood = [spec for spec in build_coupled_crucibles(device)]
    assert len(ood) == 20
    ood_signatures = {
        (spec.combination, tuple(sorted((name, part.count) for name, part in spec.system.slices.items())))
        for spec in ood
    }
    for system in training:
        signature = (
            system.combination,
            tuple(sorted((name, part.count) for name, part in system.slices.items())),
        )
        assert signature not in ood_signatures
        assert system.name.startswith("train_coupled_")
        assert all(system.name != spec.name for spec in ood)


@pytest.mark.parametrize("mode", ["global", "subdomain", "precond_h050"])
def test_coupled_custom_backward_matches_explicit_surrogate(mode: str) -> None:
    torch.manual_seed(4)
    dtype = torch.float64
    candidate = torch.randn((5, 3), dtype=dtype, requires_grad=True)
    gradient = torch.randn((5, 3), dtype=dtype)
    total = torch.tensor([1.2, -0.4], dtype=dtype)
    node_ids = torch.tensor([0, 0, 0, 1, 1])
    lengths = torch.tensor([3, 2])
    subdomain_ids = torch.tensor([0, 0, 1, 2, 2])
    subdomain_lengths = torch.tensor([2, 1, 2])
    sizes = (3, 2)
    subdomain_sizes = (2, 1, 2)
    pinned = torch.tensor([True, False, False, False, True])
    preconditioner = torch.linspace(0.2, 1.4, 5, dtype=dtype)[:, None] if mode == "precond_h050" else None

    loss = _CoupledEnergyNormalized.apply(
        candidate, total, gradient, node_ids, lengths, subdomain_ids, subdomain_lengths,
        sizes, subdomain_sizes, "l2", 1.0, preconditioner, pinned, mode,
    )
    loss.sum().backward()
    expected = _normalized_coupled_backward(
        gradient, node_ids, lengths, subdomain_ids, subdomain_lengths,
        sizes, subdomain_sizes, "l2", 1.0, preconditioner, pinned, mode,
    )
    assert candidate.grad is not None
    torch.testing.assert_close(candidate.grad, expected)

    # Finite-difference the explicit position-space linear scalar whose exact
    # derivative is the custom backward vector.  All normalization constants
    # and frozen-Hessian weights are detached, hence no HVP is involved.
    direction = torch.randn_like(candidate).detach()
    direction /= direction.norm()

    def surrogate(x: torch.Tensor) -> torch.Tensor:
        return sum((x[node_ids == row] * expected[node_ids == row]).sum() for row in range(2))

    epsilon = 1e-6
    fd = (surrogate(candidate.detach() + epsilon * direction) - surrogate(candidate.detach() - epsilon * direction)) / (2 * epsilon)
    analytical = (expected * direction).sum()
    torch.testing.assert_close(fd, analytical, rtol=1e-9, atol=1e-9)


def test_coupled_global_backward_matches_standard_normalized_energy() -> None:
    torch.manual_seed(8)
    candidate = torch.randn((4, 3), dtype=torch.float64, requires_grad=True)
    candidate_ref = candidate.detach().clone().requires_grad_(True)
    gradient = torch.randn((4, 3), dtype=torch.float64)
    total = torch.tensor([2.0, 1.0], dtype=torch.float64)
    node_ids = torch.tensor([0, 0, 1, 1])
    lengths = torch.tensor([2, 2])
    subdomain_ids = node_ids.clone()
    pinned = torch.zeros(4, dtype=torch.bool)
    args = (node_ids, lengths, (2, 2), "l2", 1.0, None, None, pinned)
    coupled = _CoupledEnergyNormalized.apply(
        candidate, total, gradient, node_ids, lengths, subdomain_ids, lengths,
        (2, 2), (2, 2), "l2", 1.0, None, pinned, "global",
    )
    standard = _TotalEnergyNormalized.apply(candidate_ref, total, gradient, *args)
    coupled.sum().backward()
    standard.sum().backward()
    torch.testing.assert_close(candidate.grad, candidate_ref.grad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode", ["global", "subdomain", "precond_h025", "precond_h050"])
def test_coupled_forward_backward_gpu_finite(mode: str) -> None:
    device = torch.device("cuda")
    network = _small_net(device)
    adapter = _adapter(network, device, mode, seed=20 + len(mode))
    loss, stats = adapter.forward_loss(step=1)
    assert loss is not None and bool(torch.isfinite(loss))
    assert stats["valid_frac"] == 1.0
    assert stats["loss_mode"] == mode
    loss.backward()
    gradients = [parameter.grad for parameter in network.parameters() if parameter.grad is not None]
    assert gradients
    assert all(bool(torch.isfinite(grad).all()) for grad in gradients)
    assert any(bool((grad != 0.0).any()) for grad in gradients)
    for episode in adapter.episodes:
        assert episode.graph is not None
        assert episode.system.inertia_diag.device.type == "cuda"
        if mode.startswith("precond"):
            assert episode.frozen_preconditioner is not None
            assert not episode.frozen_preconditioner.requires_grad
            assert bool(torch.isfinite(episode.frozen_preconditioner).all())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_coupled_nan_explosion_reset_and_zero_family_id_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    device = torch.device("cuda")
    network = _small_net(device)
    adapter = _adapter(network, device, "subdomain", seed=91)
    calls = []

    from nedo.train.multiphysics import coupled as coupled_module

    real_step = coupled_module._net_step_packed

    def recording_step(*args, **kwargs):
        calls.append((args, kwargs))
        return real_step(*args, **kwargs)

    monkeypatch.setattr(coupled_module, "_net_step_packed", recording_step)
    first_episode = adapter.episodes[0]
    first_episode.candidate[0, 0] = float("nan")
    resets = adapter.resets
    loss, stats = adapter.forward_loss(step=1)
    assert loss is not None and bool(torch.isfinite(loss))
    assert adapter.resets == resets + 1
    assert adapter.episodes[0] is not first_episode
    assert bool(torch.isfinite(adapter.episodes[0].candidate).all())
    assert calls
    for args, kwargs in calls:
        assert len(args) == 12  # standard packed optimizer schema only
        assert set(kwargs) == {"grad_scale", "positions", "krylov_g_rem"}
        assert not any("family" in key.lower() for key in kwargs)

    exploded = adapter.episodes[0]
    exploded.candidate.fill_(100.0)
    resets = adapter.resets
    loss, stats = adapter.forward_loss(step=2)
    assert loss is not None and bool(torch.isfinite(loss))
    assert adapter.resets == resets + 1
    assert adapter.episodes[0] is not exploded
    assert stats["resets"] == adapter.resets


def test_coupled_adapter_validates_options() -> None:
    device = torch.device("cpu")
    network = _small_net(device)
    with pytest.raises(ValueError, match="unknown coupled loss mode"):
        CoupledFamilyAdapter(
            network, device, pool_size=1, batch_size=1, unroll_steps=1,
            grad_norm_mode="l2", grad_asinh_scale=1.0, seed=0, loss_mode="invalid",
        )
