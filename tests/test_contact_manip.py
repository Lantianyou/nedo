"""Unit tests for procedural bilateral contact-friction & cloth manipulation curriculum."""
from __future__ import annotations

import pytest
import torch

from nedo.checkpoint import build_optimizer_from_config
from nedo.config import NetworkConfig
from nedo.train.multiphysics.config import load_generalist_yaml
from nedo.train.multiphysics.contact_manip import (
    ContactManipFamilyAdapter,
    obb_contact_planes,
    project_obb_dat,
)


@pytest.mark.cpu
def test_obb_contact_planes_o3_equivariant_and_moving_displacement():
    """Analytical multi-OBB closest points, normals, and moving-wall displacements are O(3)-equivariant."""
    torch.manual_seed(3)
    x = torch.tensor([[0.0, 0.012, 0.0], [0.05, 0.013, -0.02], [-0.04, 0.011, 0.03]], dtype=torch.float32)
    he = torch.tensor([[0.2, 0.01, 0.2], [0.2, 0.01, 0.2]], dtype=torch.float32)
    c_prv = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.025, 0.0]], dtype=torch.float32)
    c_cur = torch.tensor([[0.0, 0.0, 0.0], [0.005, 0.025, -0.002]], dtype=torch.float32)
    r_eye = torch.eye(3, dtype=torch.float32).unsqueeze(0).expand(2, 3, 3).clone()

    planes, sd = obb_contact_planes(x, c_cur, r_eye, c_prv, r_eye, he)
    # Vertex 0 is at y=0.012 between top of box 0 (y=0.01) and bottom of box 1 (y=0.015)
    assert torch.allclose(sd[0], torch.tensor([0.002, 0.003], dtype=torch.float64), atol=1e-6)
    assert torch.allclose(planes.collision_normals[0, 0], torch.tensor([0.0, 1.0, 0.0]), atol=1e-5)
    assert torch.allclose(planes.collision_normals[0, 1], torch.tensor([0.0, -1.0, 0.0]), atol=1e-5)
    assert torch.allclose(planes.collision_displacement[0, 1], torch.tensor([0.005, 0.0, -0.002]), atol=1e-5)

    # Rotate whole scene by random orthogonal matrix Q
    q, _ = torch.linalg.qr(torch.randn(3, 3))
    r_rot = torch.matmul(q.unsqueeze(0), r_eye)
    planes_r, sd_r = obb_contact_planes(x @ q.T, c_cur @ q.T, r_rot, c_prv @ q.T, r_rot, he)
    assert torch.allclose(sd, sd_r, atol=1e-5)
    assert torch.allclose(planes.collision_normals @ q.T, planes_r.collision_normals, atol=1e-5)
    assert torch.allclose(planes.collision_displacement @ q.T, planes_r.collision_displacement, atol=1e-5)


@pytest.mark.cpu
def test_project_obb_dat_prevents_penetration():
    """Continuous OBB DAT truncation strictly maintains positive clearance under aggressive overshoot."""
    he = torch.tensor([[0.2, 0.01, 0.2], [0.2, 0.01, 0.2]], dtype=torch.float32)
    c = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.024, 0.0]], dtype=torch.float32)
    r = torch.eye(3, dtype=torch.float32).unsqueeze(0).expand(2, 3, 3).clone()
    x_cur = torch.tensor([[0.0, 0.012, 0.0], [0.02, 0.012, 0.0]], dtype=torch.float32)
    # Proposed positions try to tunnel right through both plates
    x_prop = torch.tensor([[0.0, -0.05, 0.0], [0.02, 0.08, 0.0]], dtype=torch.float32)

    x_proj = project_obb_dat(x_prop, x_cur, c, r, he, dat_gamma=0.85)
    _, sd_proj = obb_contact_planes(x_proj, c, r, c, r, he)
    assert bool((sd_proj > 1e-4).all())


@pytest.mark.cpu
def test_contact_manip_all_regimes_penetration_free_and_trainable(tmp_path):
    """All 4 procedural contact_manip regimes start penetration-free and run a finite backward pass."""
    if not torch.cuda.is_available():
        # Verify regime specs & config parsing on CPU when CUDA Warp device is unavailable
        yml = tmp_path / "cm.yaml"
        yml.write_text(
            "families: contact_manip\n"
            "batch_spec: contact_manip=4\n"
            "pool_spec: contact_manip=8\n"
            "weight_spec: contact_manip=4.0\n"
            "contact_manip_loss_mode: precond_3x3_h025\n"
            "contact_manip_overshoot_weight: 2.0\n"
            "contact_manip_cold_reset_prob: 0.5\n",
            encoding="utf-8",
        )
        cfg = load_generalist_yaml(yml)
        assert cfg.parsed_families() == ["contact_manip"]
        assert cfg.contact_manip_loss_mode == "precond_3x3_h025"
        assert cfg.contact_manip_overshoot_weight == pytest.approx(2.0)
        assert cfg.contact_manip_cold_reset_prob == pytest.approx(0.5)
        return

    dev = torch.device("cuda")
    net_cfg = NetworkConfig(
        width=32, depth=1, multigrid=True, coarse_depth=2, coarse_levels=2,
        hessian_features="diag3x3", coarsen_mode="stiffness_twin_amg",
        krylov_dim=6, krylov_pre_residual=True, krylov_res_encoder=True,
    )
    net = build_optimizer_from_config(net_cfg, dev, train=True)
    adapter = ContactManipFamilyAdapter(
        net, dev, pool_size=8, batch_size=4, unroll_steps=3,
        grad_norm_mode="asinh", grad_asinh_scale=1.0, seed=123,
        loss_mode="precond_3x3_h050", krylov_cotrain=False, bptt_unroll=True,
        mag_weight=False, overshoot_weight=2.0, cold_reset_prob=1.0,
        regime_probs=(0.35, 0.35, 0.20, 0.10),
        iteration_budgets=(3,),
    )
    # Confirm 8 random draws of every regime build with strictly positive clearance against all OBBs
    # and that pre-pinched / pre-inserted regimes engage active IPC contact (< d_hat) at frame 0.
    for reg in adapter._regimes:
        any_active = False
        for _ in range(8):
            (model, _, he, box_pose_at, _, _, _, _, _) = adapter._build_regime_spec(reg)
            c0, r0 = box_pose_at(0.0)
            _, sd0 = obb_contact_planes(model.rest, c0, r0, c0, r0, he)
            assert bool((sd0 > 1e-4).all()), f"Regime {reg} had initial penetration min_sd={sd0.min().item()}"
            if float(sd0.min().item()) < float(model.config.body_contact_radius):
                any_active = True
        if reg in ("multilayer_pinch_lift", "narrow_slot_insert"):
            assert any_active, f"Regime {reg} never engaged active IPC contact (< d_hat) across 8 samples"

    loss, stats = adapter.forward_loss(step=1)
    assert loss is not None and bool(torch.isfinite(loss))
    loss.backward()
    grad_norm = sum(float(p.grad.norm()) for p in net.parameters() if p.grad is not None)
    assert grad_norm > 0.0
    assert stats["valid_frac"] > 0.5
    # With iteration_budgets=(3,) and unroll_steps=3, episodes advance a frame and cold_reset_prob=1.0
    # must zero last_update & last_gradient on every advanced episode.
    advanced = [ep for ep in adapter.episodes if ep.frame >= 1]
    assert len(advanced) >= 1
    for ep in advanced:
        assert float(ep.history.last_update.abs().max()) == 0.0
        assert float(ep.history.last_gradient.abs().max()) == 0.0
