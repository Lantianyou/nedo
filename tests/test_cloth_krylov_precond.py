"""CPU unit tests for anisotropic 3x3 Hessian loss preconditioning."""
from __future__ import annotations

import torch

from nedo.numerics.metric import precond_grad_scalar, precond_grad_sym3x3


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
