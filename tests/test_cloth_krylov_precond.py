"""CPU unit tests for anisotropic 3x3 Hessian loss preconditioning and batched Krylov co-training."""
from __future__ import annotations

import torch

from nedo.train.multiphysics.config import GeneralistConfig, load_generalist_yaml
from nedo.train.multiphysics.krylov_cotrain import (
    KrylovRingBatch,
    precond_grad_scalar,
    precond_grad_sym3x3,
)


def _pack_sym3x3(mat: torch.Tensor) -> torch.Tensor:
    return torch.stack(
        (mat[:, 0, 0], mat[:, 1, 1], mat[:, 2, 2], mat[:, 0, 1], mat[:, 0, 2], mat[:, 1, 2]),
        dim=-1,
    )


def test_precond_grad_sym3x3_preserves_tangent_under_normal_barrier_spike():
    """Anisotropic 3x3 preconditioning damps normal IPC spikes without crushing tangential friction."""
    # Vertex 0: normal along y with lambda_n = 1e6, tangential x/z with lambda_t = 1e2.
    h_mat = torch.diag(torch.tensor([1e2, 1e6, 1e2], dtype=torch.float32)).unsqueeze(0)
    hess6 = _pack_sym3x3(h_mat)
    grad = torch.tensor([[10.0, 1000.0, 0.0]], dtype=torch.float32)

    # Exact H^{-1/2} g: tangent = 10 / 10 = 1.0, normal = 1000 / 1000 = 1.0 (equalized!)
    p_aniso = precond_grad_sym3x3(grad, hess6, alpha=0.5)
    assert torch.allclose(p_aniso[0, 0], torch.tensor(1.0), rtol=1e-4, atol=1e-5)
    assert torch.allclose(p_aniso[0, 1], torch.tensor(1.0), rtol=1e-4, atol=1e-5)

    # Compare against isotropic scalar preconditioning which crushes tangent by ~100x
    p_scalar = precond_grad_scalar(grad, hess6, alpha=0.5)
    assert float(p_aniso[0, 0].abs() / p_aniso[0, 1].abs()) > 50.0 * float(p_scalar[0, 0].abs() / p_scalar[0, 1].abs())


def test_precond_grad_sym3x3_o3_equivariant_and_strictly_descent():
    """H_i^{-alpha} g_i is strictly O(3)-equivariant and preserves positive inner product g^T (H^{-alpha} g) > 0."""
    torch.manual_seed(7)
    n = 16
    a = torch.randn(n, 3, 3, dtype=torch.float64)
    h_mat = a.transpose(1, 2) @ a + 0.5 * torch.eye(3, dtype=torch.float64)[None]
    # Inject extreme anisotropic spike along arbitrary directions
    v = torch.randn(n, 3, dtype=torch.float64)
    v = v / v.norm(dim=-1, keepdim=True)
    h_mat = h_mat + 1e5 * (v[:, :, None] * v[:, None, :])
    g = torch.randn(n, 3, dtype=torch.float64)

    # Random orthogonal rotation matrix Q
    q, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64))
    h_rot = q @ h_mat @ q.T
    g_rot = g @ q.T

    p = precond_grad_sym3x3(g, _pack_sym3x3(h_mat), alpha=0.5)
    p_rot = precond_grad_sym3x3(g_rot, _pack_sym3x3(h_rot), alpha=0.5)
    assert torch.allclose(p @ q.T, p_rot, rtol=1e-6, atol=1e-7)

    # Strictly descent preserving on every vertex
    dots = (g * p).sum(dim=-1)
    assert bool((dots > 0.0).all())


def test_precond_grad_sym3x3_handles_nan_rows_safely():
    """Corrupted Hessian blocks fall back cleanly without raising cuSOLVER errors."""
    h6 = torch.tensor([[10.0, 20.0, 30.0, 0.0, 0.0, 0.0], [float("nan"), 1.0, 1.0, 0.0, 0.0, 0.0]])
    g = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    out = precond_grad_sym3x3(g, h6, alpha=0.25)
    assert bool(torch.isfinite(out).all())
    assert torch.allclose(out[1], g[1])


def test_krylov_ring_batch_differentiable_and_contact_capped():
    """KrylovRingBatch builds valid secant subspace, flows gradient through z_orth, and enforces trust cap."""
    torch.manual_seed(11)
    sizes = [8, 12]
    total_n = sum(sizes)
    lengths = torch.tensor(sizes, dtype=torch.long)
    node_ids = torch.repeat_interleave(torch.arange(len(sizes)), lengths)
    pinned = torch.zeros(total_n, dtype=torch.bool)
    pinned[0] = True
    pin_mask = pinned[:, None]

    # SPD quadratic energy: g(x) = H x with diagonal block H
    h_diag = torch.linspace(10.0, 5000.0, total_n)
    hess6 = torch.zeros(total_n, 6)
    hess6[:, 0] = h_diag
    hess6[:, 1] = h_diag * 2.0
    hess6[:, 2] = h_diag * 0.5

    ring = KrylovRingBatch(sizes, krylov_dim=6, device=torch.device("cpu"))
    x = torch.randn(total_n, 3) * 0.01
    x[pinned] = 0.0

    def grad_fn(pos: torch.Tensor) -> torch.Tensor:
        out = torch.stack((h_diag * pos[:, 0], 2.0 * h_diag * pos[:, 1], 0.5 * h_diag * pos[:, 2]), dim=-1)
        return out.masked_fill(pin_mask, 0.0)

    g0 = grad_fn(x)
    # Step 0: cold start, no valid secants yet
    g_net0, g_rem0, st0 = ring.prepare_step(
        0, g0, torch.zeros_like(g0), torch.zeros_like(g0), hess6, pin_mask, node_ids,
        krylov_pre_res=True, krylov_res_enc=True,
    )
    assert torch.allclose(g_net0, g0)
    assert g_rem0 is not None and float(g_rem0.abs().max()) == 0.0
    assert not bool(st0.has_valid.any())

    u0 = (-0.5 * g0 / h_diag[:, None]).detach().requires_grad_(True)
    p0 = ring.combine_step(u0, g0, hess6, lengths, pin_mask, st0, contact_trust_cap=True)
    assert bool(torch.isfinite(p0).all())
    assert float(p0[pinned].detach().abs().max()) == 0.0

    # Step 1: secant (p0, g1 - g0) enters ring buffer
    x1 = (x + p0.detach())
    g1 = grad_fn(x1)
    g_net1, g_rem1, st1 = ring.prepare_step(
        1, g1, g0, p0.detach(), hess6, pin_mask, node_ids,
        krylov_pre_res=True, krylov_res_enc=True, pure_polish_thresh=0.0,
    )
    assert bool(st1.has_valid.all())
    assert g_rem1 is not None and float(g_rem1.norm()) > 0.0
    assert torch.allclose(g_net1, g_rem1)

    # Differentiable gradient flows cleanly through z_orth into u1
    u1 = (-0.1 * g_net1 / h_diag[:, None]).detach().requires_grad_(True)
    p1 = ring.combine_step(u1, g1, hess6, lengths, pin_mask, st1, contact_trust_cap=True)
    loss = (p1 * g1).sum()
    loss.backward()
    assert u1.grad is not None and bool(torch.isfinite(u1.grad).all())
    assert float(u1.grad.norm()) > 0.0

    # Extract per-episode state matches expected shapes
    ks, ky, kv, kp = ring.extract_episode_state(1, sizes[1])
    assert tuple(ks.shape) == (6, sizes[1], 3)
    assert tuple(ky.shape) == (6, sizes[1], 3)
    assert bool(kv[0].item()) and int(kp.item()) == 1


def test_generalist_config_cloth_krylov_fields_roundtrip(tmp_path):
    """New Track-2 cloth training flags validate cleanly and preserve defaults."""
    default_cfg = GeneralistConfig()
    assert default_cfg.cloth_loss_mode == "global"
    assert default_cfg.cloth_krylov_cotrain is False
    assert default_cfg.cloth_bptt_unroll is False
    assert default_cfg.cloth_dat_waste_weight == 0.0
    assert default_cfg.cloth_dat_gamma == -1.0

    yml = tmp_path / "preset.yaml"
    yml.write_text(
        "cloth_loss_mode: precond_3x3_h025\n"
        "cloth_krylov_cotrain: true\n"
        "cloth_bptt_unroll: true\n"
        "cloth_dat_waste_weight: 0.15\n"
        "cloth_dat_gamma: 0.85\n",
        encoding="utf-8",
    )
    loaded = load_generalist_yaml(yml)
    assert loaded.cloth_loss_mode == "precond_3x3_h025"
    assert loaded.cloth_krylov_cotrain is True
    assert loaded.cloth_bptt_unroll is True
    assert loaded.cloth_dat_waste_weight == 0.15
    assert loaded.cloth_dat_gamma == 0.85
