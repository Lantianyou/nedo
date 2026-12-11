"""Unit tests for clean-cloth-init config and heterogeneous Tet precond/BPTT training."""
from __future__ import annotations

import torch

from nedo.checkpoint import build_optimizer_from_config
from nedo.config import NetworkConfig
from nedo.train.config import TrainConfig
from nedo.train.multiphysics.adapters import TetFamilyAdapter


def test_train_config_clean_cloth_init_defaults() -> None:
    cfg = TrainConfig()
    assert cfg.clean_cloth_init is False
    cfg_on = TrainConfig(clean_cloth_init=True, clean_cloth_min_clearance=0.0025)
    assert cfg_on.clean_cloth_init is True
    assert cfg_on.clean_cloth_min_clearance == 0.0025


def test_tet_adapter_precond_h025_and_bptt_forward_backward() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net_cfg = NetworkConfig(
        width=32,
        depth=1,
        multigrid=True,
        coarse_depth=2,
        coarse_levels=2,
        hessian_features="diag3x3",
        coarsen_mode="stiffness_twin_amg",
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
    )
    net = build_optimizer_from_config(net_cfg, device, train=True)
    adapter = TetFamilyAdapter(
        net,
        device,
        pool_size=2,
        batch_size=2,
        unroll_steps=3,
        grad_norm_mode="l2",
        grad_asinh_scale=1.0,
        seed=123,
        max_hetero_ratio=1e6,
        loss_mode="precond_h025",
        bptt_unroll=True,
        iteration_budgets=(6,),
        sync_k_steps=False,
    )
    for ep in adapter.pool.episodes:
        assert ep.frozen_preconditioner is not None
        assert ep.frozen_preconditioner.shape == (len(ep.sample.rest),)
        assert bool(torch.isfinite(ep.frozen_preconditioner).all())
        assert bool((ep.frozen_preconditioner > 0.0).all())

    net.zero_grad(set_to_none=True)
    loss, stats = adapter.forward_loss(step=1)
    assert loss is not None
    assert bool(torch.isfinite(loss))
    loss.backward()
    has_grad = False
    for p in net.parameters():
        if p.grad is not None:
            has_grad = True
            assert bool(torch.isfinite(p.grad).all())
    assert has_grad
    assert stats["valid_frac"] > 0.0
