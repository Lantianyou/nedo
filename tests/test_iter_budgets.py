"""Iteration-budget CLI parsing and family-adapter sampling regression tests."""
from __future__ import annotations

import argparse
from pathlib import Path

import pytest
import torch

from nedo.checkpoint import build_optimizer_from_config
from nedo.config import NetworkConfig
from nedo.train.multiphysics import (
    ABDFamilyAdapter,
    ClothFamilyAdapter,
    CoupledFamilyAdapter,
    ProcClothFamilyAdapter,
    RodFamilyAdapter,
    TetFamilyAdapter,
)
from nedo.train.multiphysics import adapters as adapters_module
from nedo.train.multiphysics.generalist import _parse_iter_budgets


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


def test_iter_budget_parser() -> None:
    assert _parse_iter_budgets("10,15,25") == (10, 15, 25)
    assert _parse_iter_budgets(" 6, 8 ") == (6, 8)
    assert _parse_iter_budgets("12") == (12,)


@pytest.mark.parametrize("spec", ["", "6,", ",6", "0", "6,-8", "6,eight", "6 8"])
def test_iter_budget_parser_rejects_invalid_values(spec: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError, match="positive integers"):
        _parse_iter_budgets(spec)


def test_cloth_adapter_forwards_budgets_to_train_config(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = {}

    class FakeEpisodePool:
        def __init__(self, config, *_args, **_kwargs) -> None:
            captured["iteration_budgets"] = config.train.iteration_budgets

    monkeypatch.setattr(adapters_module, "EpisodePool", FakeEpisodePool)
    ClothFamilyAdapter(
        object(),
        torch.device("cpu"),
        pool_size=1,
        batch_size=1,
        unroll_steps=1,
        grad_norm_mode="l2",
        grad_asinh_scale=1.0,
        seed=0,
        data_root=Path("datasets"),
        iteration_budgets=(6, 8),
    )
    assert captured["iteration_budgets"] == [6, 8]


def _make_adapter(adapter_cls, network, device: torch.device, seed: int):
    kwargs = dict(
        pool_size=2,
        batch_size=2,
        unroll_steps=2,
        grad_norm_mode="l2",
        grad_asinh_scale=1.0,
        seed=seed,
        iteration_budgets=(6, 8),
        max_verts=4000,
    )
    if adapter_cls is ProcClothFamilyAdapter:
        kwargs.update(vert_range=(150, 300), max_verts_mesh=400)
    return adapter_cls(network, device, **kwargs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("adapter_cls", "seed"),
    [
        (ProcClothFamilyAdapter, 1),
        (TetFamilyAdapter, 2),
        (RodFamilyAdapter, 3),
        (ABDFamilyAdapter, 4),
        (CoupledFamilyAdapter, 20),
    ],
)
def test_custom_iteration_budgets_and_finite_backward(adapter_cls, seed: int) -> None:
    device = torch.device("cuda")
    network = _small_net(device)
    adapter = _make_adapter(adapter_cls, network, device, seed)
    episodes = adapter.pool.episodes if hasattr(adapter, "pool") else adapter.episodes

    assert len(episodes) == 2
    assert all(episode.budget in {6, 8} for episode in episodes)

    loss, stats = adapter.forward_loss(step=1)
    assert loss is not None and bool(torch.isfinite(loss)), adapter.name
    assert stats["valid_frac"] == 1.0
    loss.backward()

    gradients = [parameter.grad for parameter in network.parameters() if parameter.grad is not None]
    assert gradients
    assert all(bool(torch.isfinite(gradient).all()) for gradient in gradients)
    assert any(bool((gradient != 0.0).any()) for gradient in gradients)

    # Forward may complete a one-frame horizon and sample replacement episodes.
    current_episodes = adapter.pool.episodes if hasattr(adapter, "pool") else adapter.episodes
    assert all(episode.budget in {6, 8} for episode in current_episodes)
