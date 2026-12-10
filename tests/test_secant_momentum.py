"""Unit tests for Lane C2 world-frame secant curvature features and learned momentum/backtrack skip."""
from __future__ import annotations

import torch

from nedo.checkpoint import adapt_optimizer_state_dict
from nedo.nn import MultigridOptimizer, build_graph, join_multigrid_graphs
from nedo.nn.features import SECANT_DIM, _secant_channels
from nedo.state import History
from nedo.train.multiphysics.optim import net_step_packed


def _ring_graph(n: int = 12):
    u = torch.arange(n)
    v = (u + 1) % n
    edges = torch.stack((torch.cat((u, v, u)), torch.cat((v, u, u))), dim=0)
    stiff = torch.linspace(10.0, 1e5, n)
    return build_graph(edges, n, multigrid=True, coarsen_mode="stiffness_amg", vertex_stiffness=stiff)


def _rand_spd_hess6(n: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    a = torch.randn((n, 3, 3), generator=g)
    h = a @ a.transpose(-1, -2) + 0.5 * torch.eye(3)[None]
    return torch.stack((h[:, 0, 0], h[:, 1, 1], h[:, 2, 2], h[:, 0, 1], h[:, 0, 2], h[:, 1, 2]), dim=-1)


def test_secant_channels_invariances_and_nullspace_signal():
    n = 16
    g = torch.Generator().manual_seed(7)
    grad = torch.randn((n, 3), generator=g) * 10.0
    prev_grad = torch.randn((n, 3), generator=g) * 10.0
    prev_upd = torch.randn((n, 3), generator=g) * 1e-2
    h6 = _rand_spd_hess6(n, seed=11) * 1e4
    pinned = torch.zeros((n, 1), dtype=torch.bool)
    pinned[0] = True

    f0 = _secant_channels(grad, prev_grad, prev_upd, h6, pinned)
    assert f0.shape == (n, SECANT_DIM)
    assert torch.all(f0[0] == 0.0)
    assert torch.isfinite(f0).all()

    # Exact zero when prev_update == 0
    f_zero = _secant_channels(grad, prev_grad, torch.zeros_like(prev_upd), h6, pinned)
    assert torch.all(f_zero == 0.0)

    # Exact positive scale invariance: (c*g, c*g_prev, s, c*H) -> identical features
    c = 137.5
    f_scaled = _secant_channels(c * grad, c * prev_grad, prev_upd, c * h6, pinned)
    assert (f0 - f_scaled).abs().max().item() < 1e-5

    # Exact SO(3) invariance of the 3 scalar curvature/overshoot channels under arbitrary 3D rotation
    q, _ = torch.linalg.qr(torch.randn((3, 3), generator=g))
    if torch.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    h_mat = torch.zeros((n, 3, 3))
    h_mat[:, 0, 0], h_mat[:, 1, 1], h_mat[:, 2, 2] = h6[:, 0], h6[:, 1], h6[:, 2]
    h_mat[:, 0, 1] = h_mat[:, 1, 0] = h6[:, 3]
    h_mat[:, 0, 2] = h_mat[:, 2, 0] = h6[:, 4]
    h_mat[:, 1, 2] = h_mat[:, 2, 1] = h6[:, 5]
    h_rot = q[None] @ h_mat @ q.T[None]
    h6_rot = torch.stack(
        (h_rot[:, 0, 0], h_rot[:, 1, 1], h_rot[:, 2, 2], h_rot[:, 0, 1], h_rot[:, 0, 2], h_rot[:, 1, 2]),
        dim=-1,
    )
    f_rot = _secant_channels(grad @ q.T, prev_grad @ q.T, prev_upd @ q.T, h6_rot, pinned)
    assert (f0[:, 3:] - f_rot[:, 3:]).abs().max().item() < 1e-5

    # Physical sign test: rigid-body nullspace (y = 1e-3 * Hs) -> negative curv_ratio;
    # stiff wall overshoot (y = 100 * Hs, g = +0.8 * y) -> positive curv_ratio & positive overshoot
    s = torch.ones((2, 3)) * 1e-2
    h_id = torch.tensor([[1e4, 1e4, 1e4, 0.0, 0.0, 0.0], [1e4, 1e4, 1e4, 0.0, 0.0, 0.0]])
    y_soft = 1e-3 * (1e4 * s)
    y_wall = 100.0 * (1e4 * s)
    g_cur = torch.stack((-10.0 * s[0], +0.8 * y_wall[1]), dim=0)
    g_prv = torch.stack((g_cur[0] - y_soft[0], g_cur[1] - y_wall[1]), dim=0)
    f_sig = _secant_channels(g_cur, g_prv, s, h_id, torch.zeros((2, 1), dtype=torch.bool))
    assert f_sig[0, 3].item() < -0.5  # rigid-body soft nullspace
    assert f_sig[1, 3].item() > +0.5  # stiff wall
    assert f_sig[1, 5].item() > +0.3  # overshoot > 0


def test_secant_momentum_warmstart_parity_packed_and_grad_flow():
    torch.manual_seed(0)
    base = MultigridOptimizer(
        width=64, depth=1, coarse_depth=2, coarse_levels=2, latent_dim=16,
        hessian_features="diag3x3", coarsen_mode="stiffness_amg", coarse_skip=True,
        interface_features=True, spectral_film=True, secant_momentum=False,
    ).eval()
    ext = MultigridOptimizer(
        width=64, depth=1, coarse_depth=2, coarse_levels=2, latent_dim=16,
        hessian_features="diag3x3", coarsen_mode="stiffness_amg", coarse_skip=True,
        interface_features=True, spectral_film=True, secant_momentum=True,
    ).eval()

    adapted, notes = adapt_optimizer_state_dict(ext, base.state_dict())
    assert "input_encoder.0.weight" in notes
    missing, unexpected = ext.load_state_dict(adapted, strict=False)
    assert set(missing) == {"momentum_head.weight", "momentum_head.bias"}
    assert not unexpected

    n = 12
    graph = _ring_graph(n)
    pinned = torch.zeros(n, dtype=torch.bool)
    pinned[0] = True
    grad = torch.randn(1, n, 3) * 5.0
    h6 = _rand_spd_hess6(n, seed=3) * 1e3
    inert = torch.full((n,), 100.0)
    hist = History(torch.randn(1, n, 3) * 5.0, torch.randn(1, n, 3) * 1e-2, torch.full((1, 1, 3), -5.0), torch.randn(1, n, 16))

    with torch.no_grad():
        u_base, _ = base(gradient=grad, history=hist, pinned=pinned, graph=graph, hessian6=h6, inertia_diag=inert)
        u_ext, _ = ext(gradient=grad, history=hist, pinned=pinned, graph=graph, hessian6=h6, inertia_diag=inert)
    assert (u_base - u_ext).abs().max().item() < 1e-6

    # Non-zero momentum_head -> single vs packed parity + zero-gradient fixed point + grad flow
    assert ext.momentum_head is not None
    with torch.no_grad():
        ext.momentum_head.weight.fill_(0.05)
        ext.momentum_head.bias.fill_(0.2)
    with torch.no_grad():
        u_single, h_single = ext(gradient=grad, history=hist, pinned=pinned, graph=graph, hessian6=h6, inertia_diag=inert)
        packed_g = join_multigrid_graphs([graph])
        u_packed, ls_packed, lat_packed, _ = net_step_packed(
            ext, grad[0], hist.last_gradient[0], hist.last_update[0], hist.log_scale, hist.latent[0],
            pinned, torch.tensor([n]), torch.zeros(n, dtype=torch.long), packed_g, h6, inert,
        )
    assert (u_single[0] - u_packed).abs().max().item() < 1e-5
    assert (h_single.log_scale - ls_packed).abs().max().item() < 1e-6
    assert h_single.latent is not None and lat_packed is not None
    assert (h_single.latent[0] - lat_packed).abs().max().item() < 1e-5

    # Gradient flow into both secant input columns and momentum_head
    ext.train()
    ext.zero_grad()
    u_train, _ = ext(gradient=grad, history=hist, pinned=pinned, graph=graph, hessian6=h6, inertia_diag=inert)
    loss = (u_train * grad).sum()
    loss.backward()
    assert ext.momentum_head.weight.grad is not None and ext.momentum_head.weight.grad.abs().sum().item() > 0.0
    enc0 = ext.input_encoder[0]
    assert isinstance(enc0, torch.nn.Linear) and enc0.weight.grad is not None
    secant_slice = enc0.weight.grad[:, -ext.latent_dim - SECANT_DIM : -ext.latent_dim]
    assert secant_slice.abs().sum().item() > 0.0


def test_hessian_frame_channels_and_warmstart_parity():
    from nedo.nn.features import HESS_FRAME_DIM, _hessian_frame_channels

    h_x = torch.tensor([[1e6 + 1e3, 1e3, 1e3, 0.0, 0.0, 0.0]])
    h_y = torch.tensor([[1e3, 1e6 + 1e3, 1e3, 0.0, 0.0, 0.0]])
    h_iso = torch.tensor([[1e5, 1e5, 1e5, 0.0, 0.0, 0.0]])
    h6 = torch.cat((h_x, h_y, h_iso), dim=0)
    pinned = torch.zeros((3, 1), dtype=torch.bool)
    f = _hessian_frame_channels(h6, pinned)
    assert f.shape == (3, HESS_FRAME_DIM)
    # Positive scale invariance
    f_s = _hessian_frame_channels(73.2 * h6, pinned)
    assert (f - f_s).abs().max().item() < 1e-5
    # Distinct x vs y orientation, isotropic near zero, unit norm for anisotropic
    assert f[0, 0].item() > 0.7 and f[1, 1].item() > 0.7
    assert f[2].abs().max().item() < 1e-4
    assert abs(float(f[0].norm().item()) - 1.0) < 1e-2

    # Warm-start parity from secant_momentum -> secant_momentum + hessian_frame
    torch.manual_seed(1)
    parent = MultigridOptimizer(
        width=64, depth=1, coarse_depth=2, coarse_levels=2, latent_dim=16,
        hessian_features="diag3x3", coarsen_mode="stiffness_amg", coarse_skip=True,
        interface_features=True, spectral_film=True, secant_momentum=True, hessian_frame=False,
    ).eval()
    child = MultigridOptimizer(
        width=64, depth=1, coarse_depth=2, coarse_levels=2, latent_dim=16,
        hessian_features="diag3x3", coarsen_mode="stiffness_amg", coarse_skip=True,
        interface_features=True, spectral_film=True, secant_momentum=True, hessian_frame=True,
    ).eval()
    adapted, notes = adapt_optimizer_state_dict(child, parent.state_dict())
    assert "input_encoder.0.weight" in notes
    missing, unexpected = child.load_state_dict(adapted, strict=False)
    assert not missing and not unexpected

    n = 12
    graph = _ring_graph(n)
    pin = torch.zeros(n, dtype=torch.bool)
    grad = torch.randn(1, n, 3) * 5.0
    h_rand = _rand_spd_hess6(n, seed=5) * 1e4
    inert = torch.full((n,), 100.0)
    hist = History(torch.randn(1, n, 3) * 5.0, torch.randn(1, n, 3) * 1e-2, torch.full((1, 1, 3), -5.0), torch.randn(1, n, 16))
    with torch.no_grad():
        up, _ = parent(gradient=grad, history=hist, pinned=pin, graph=graph, hessian6=h_rand, inertia_diag=inert)
        uc, _ = child(gradient=grad, history=hist, pinned=pin, graph=graph, hessian6=h_rand, inertia_diag=inert)
    assert (up - uc).abs().max().item() < 1e-6


def test_stiff_msg_warmstart_parity_selectivity_and_grad_flow():
    from nedo.nn.network import MeanGraphBlock

    # 1. Stiff-neighbor selectivity: 1 stiff neighbor (w=100) vs 10 soft neighbors (w=0.1)
    n_soft = 10
    n_tot = 2 + n_soft  # 0: query, 1: stiff nbr, 2..11: soft nbrs
    nbrs = torch.arange(1, n_tot)
    edges = torch.stack((torch.cat((torch.zeros_like(nbrs), nbrs)), torch.cat((nbrs, torch.zeros_like(nbrs)))), dim=0)
    g_star = build_graph(edges, n_tot, multigrid=False)
    blk = MeanGraphBlock(8, stiff_msg=True).eval()
    assert blk.stiff_proj is not None
    with torch.no_grad():
        blk.projection.weight.zero_()
        blk.projection.bias.zero_()
        for m in blk.mlp:
            if isinstance(m, torch.nn.Linear):
                m.weight.zero_()
                m.bias.zero_()
        blk.stiff_proj.weight.copy_(torch.eye(8))
        blk.stiff_proj.bias.zero_()
        x = torch.zeros(n_tot, 8)
        x[1] = torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
        x[2:] = -x[1]
        w = torch.full((n_tot, 1), 0.1)
        w[1] = 100.0
        out = blk(x, g_star, w)
    # Without stiffness weighting, soft neighbors (10 vs 1) would dominate with sign -x[1];
    # with stiff_weights, out[0] must align strongly (> 0.9) with stiff neighbor x[1].
    assert (out[0] * x[1]).mean().item() > 0.9

    # 2. Exact step-0 warm-start parity from V4_C3 -> V4_B6 (stiff_msg=True)
    torch.manual_seed(2)
    parent = MultigridOptimizer(
        width=64, depth=1, coarse_depth=2, coarse_levels=2, latent_dim=16,
        hessian_features="diag3x3", coarsen_mode="stiffness_amg", coarse_skip=True,
        interface_features=True, spectral_film=True, secant_momentum=True, hessian_frame=True, stiff_msg=False,
    ).eval()
    child = MultigridOptimizer(
        width=64, depth=1, coarse_depth=2, coarse_levels=2, latent_dim=16,
        hessian_features="diag3x3", coarsen_mode="stiffness_amg", coarse_skip=True,
        interface_features=True, spectral_film=True, secant_momentum=True, hessian_frame=True, stiff_msg=True,
    ).eval()
    adapted, _ = adapt_optimizer_state_dict(child, parent.state_dict())
    missing, unexpected = child.load_state_dict(adapted, strict=False)
    assert all("stiff_proj" in k for k in missing) and len(missing) == 6
    assert not unexpected

    n = 12
    graph = _ring_graph(n)
    pin = torch.zeros(n, dtype=torch.bool)
    grad = torch.randn(1, n, 3) * 5.0
    h_rand = _rand_spd_hess6(n, seed=9) * 1e4
    inert = torch.full((n,), 100.0)
    hist = History(torch.randn(1, n, 3) * 5.0, torch.randn(1, n, 3) * 1e-2, torch.full((1, 1, 3), -5.0), torch.randn(1, n, 16))
    with torch.no_grad():
        up, _ = parent(gradient=grad, history=hist, pinned=pin, graph=graph, hessian6=h_rand, inertia_diag=inert)
        uc, _ = child(gradient=grad, history=hist, pinned=pin, graph=graph, hessian6=h_rand, inertia_diag=inert)
    assert (up - uc).abs().max().item() < 1e-6

    # 3. Single vs packed parity & gradient flow when heads & stiff_proj are non-zero (trained state)
    dir_last = child.direction_head[-1]
    assert isinstance(dir_last, torch.nn.Linear)
    with torch.no_grad():
        dir_last.weight.fill_(0.05)
        for name, param in child.named_parameters():
            if "stiff_proj.weight" in name:
                param.fill_(0.02)
        u_single, h_single = child(gradient=grad, history=hist, pinned=pin, graph=graph, hessian6=h_rand, inertia_diag=inert)
        packed_g = join_multigrid_graphs([graph])
        u_packed, ls_packed, _, _ = net_step_packed(
            child, grad[0], hist.last_gradient[0], hist.last_update[0], hist.log_scale, hist.latent[0],
            pin, torch.tensor([n]), torch.zeros(n, dtype=torch.long), packed_g, h_rand, inert,
        )
    assert (u_single[0] - u_packed).abs().max().item() < 1e-5
    assert (h_single.log_scale - ls_packed).abs().max().item() < 1e-6

    child.train()
    child.zero_grad()
    u_tr, _ = child(gradient=grad, history=hist, pinned=pin, graph=graph, hessian6=h_rand, inertia_diag=inert)
    (u_tr * grad).sum().backward()
    stiff_grads = [p.grad.abs().sum().item() for n_, p in child.named_parameters() if "stiff_proj.weight" in n_ and p.grad is not None]
    assert len(stiff_grads) == 3 and all(g > 0.0 for g in stiff_grads)
