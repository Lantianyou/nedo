"""Unit tests for Krylov K > m wraparound stability (Weyl indefiniteness guard + min-res damping)."""
from __future__ import annotations

import torch

from nedo.nn.multigrid import MultigridOptimizer
from nedo.state import History


def test_krylov_wraparound_never_amplifies_linearized_residual() -> None:
    torch.manual_seed(0)
    m = 8
    nv = 64
    net = MultigridOptimizer(
        width=16, depth=1, coarse_depth=1, coarse_levels=1, latent_dim=0,
        hessian_features="diag3x3", krylov_dim=m,
    ).eval()
    pinned = torch.zeros(nv, dtype=torch.bool)
    pinned[0] = True
    # Construct a nonlinearly perturbed / indefinite ring buffer simulating K > m wraparound
    S_m = torch.randn((m, nv, 3), dtype=torch.float64) * 0.01
    S_m[:, pinned] = 0.0
    # Create an inconsistent nonlinear Y_m so G_sy = S_v @ Y_v.T is asymmetric and indefinite
    Y_m = S_m * 10.0 + torch.randn((m, nv, 3), dtype=torch.float64) * 0.15
    Y_m[:, pinned] = 0.0
    for i in range(m):
        sy = (S_m[i] * Y_m[i]).sum().clamp_min(1e-6)
        inv_h = sy.rsqrt()
        S_m[i] *= inv_h
        Y_m[i] *= inv_h

    g = torch.randn((1, nv, 3), dtype=torch.float32)
    g[:, pinned] = 0.0
    h6 = torch.zeros((nv, 6), dtype=torch.float32)
    h6[:, :3] = 10.0
    hist = History(
        last_gradient=g.clone(),
        last_update=torch.randn((1, nv, 3), dtype=torch.float32) * 1e-3,
        log_scale=torch.zeros((1, 1, 3), dtype=torch.float32),
        latent=None,
        krylov_s=S_m,
        krylov_y=Y_m,
        krylov_valid=torch.ones((m,), dtype=torch.bool),
        krylov_ptr=torch.tensor([3], dtype=torch.long),
    )

    _, _, _, _, _, _, _, u_sub, g_rem, d_inv_sqrt = net._krylov_prepare_single(
        g, pinned, hist, positions=None, hessian6=h6,
    )
    g_d = (d_inv_sqrt * g[0].double().masked_fill(pinned[:, None], 0.0)).norm().item()
    grem_d = (d_inv_sqrt * g_rem).norm().item()
    assert grem_d <= g_d * (1.0 + 1e-9), f"Krylov amplified residual: grem_d={grem_d:.4e} > g_d={g_d:.4e}"
    assert float(u_sub.abs().max().item()) <= 0.04 + 1e-12


def test_krylov_cross_frame_reset_even_when_buffer_empty() -> None:
    """Ensure cross-frame jump (ratio > 2.2 or g_jump) resets even when valid buffer was just emptied."""
    torch.manual_seed(1)
    m = 8
    nv = 32
    net = MultigridOptimizer(
        width=16, depth=1, coarse_depth=1, coarse_levels=1, latent_dim=0,
        hessian_features="diag3x3", krylov_dim=m,
    ).eval()
    pinned = torch.zeros(nv, dtype=torch.bool)
    h6 = torch.zeros((nv, 6), dtype=torch.float32)
    h6[:, :3] = 10.0
    # Simulate k=29 reset (valid all False) followed by k=0 of next frame (tiny s_prev, huge new g)
    s_prev = torch.randn((1, nv, 3), dtype=torch.float32) * 1e-5
    g_prev = torch.randn((1, nv, 3), dtype=torch.float32) * 1e-4
    g_new = s_prev * 1e4 + torch.randn((1, nv, 3), dtype=torch.float32) * 0.1  # sy > 0, ratio >> 2.2
    hist = History(
        last_gradient=g_prev,
        last_update=s_prev,
        log_scale=torch.zeros((1, 1, 3), dtype=torch.float32),
        latent=None,
        krylov_s=torch.zeros((m, nv, 3), dtype=torch.float64),
        krylov_y=torch.zeros((m, nv, 3), dtype=torch.float64),
        krylov_valid=torch.zeros((m,), dtype=torch.bool),
        krylov_ptr=torch.zeros((1,), dtype=torch.long),
    )
    _, _, valid, ptr, _, _, _, u_sub, _, _ = net._krylov_prepare_single(
        g_new, pinned, hist, positions=None, hessian6=h6,
    )
    assert int(valid.sum().item()) == 0, f"Cross-frame pair leaked into empty buffer! valid={valid.sum().item()}"
    assert int(ptr.item()) == 0
    assert float(u_sub.abs().max().item()) == 0.0


if __name__ == "__main__":
    test_krylov_wraparound_never_amplifies_linearized_residual()
    test_krylov_cross_frame_reset_even_when_buffer_empty()
    print("ALL KRYLOV WRAPAROUND TESTS PASSED")
