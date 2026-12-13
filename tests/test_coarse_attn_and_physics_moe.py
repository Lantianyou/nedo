"""Unit tests for CoarseGlobalAttention (C1), PhysicsSparseMoE (C2), net_bf16 (C3), and GPU DAT parity."""
from __future__ import annotations

import pytest
import torch

from nedo.arch import network_from_preset, with_solver_overrides
from nedo.nn import build_graph, build_optimizer, extract_packed_features, forward_packed_step, join_multigrid_graphs
from nedo.nn.fused import fused_unsupported_reasons
from nedo.state import History


def _make_synthetic_scene(n: int, seed: int, cfg):
    g = torch.Generator().manual_seed(seed)
    edges = torch.tensor(
        [[i, i + 1] for i in range(n - 1)] + [[i, i + 4] for i in range(n - 4)],
        dtype=torch.long,
    ).t().contiguous()
    stiff = torch.linspace(1.0, 1e4, n)
    graph = build_graph(
        edges,
        n,
        multigrid=True,
        coarse_levels=cfg.coarse_levels,
        coarsen_mode=cfg.coarsen_mode,
        vertex_stiffness=stiff,
    )
    pos = torch.randn(n, 3, generator=g)
    grad = torch.randn(n, 3, generator=g)
    prev_grad = torch.randn(n, 3, generator=g)
    prev_upd = torch.randn(n, 3, generator=g) * 1e-2
    pinned = torch.zeros(n, dtype=torch.bool)
    pinned[:2] = True
    a = torch.randn(n, 3, 3, generator=g) * 0.2 + torch.eye(3)
    h = a @ a.transpose(-1, -2) * stiff[:, None, None]
    h6 = torch.stack((h[:, 0, 0], h[:, 1, 1], h[:, 2, 2], h[:, 0, 1], h[:, 0, 2], h[:, 1, 2]), dim=1)
    inert = torch.ones(n) * 0.5
    hist = History(
        last_gradient=prev_grad[None],
        last_update=prev_upd[None],
        log_scale=torch.full((1, 1, 3), -4.0),
        latent=torch.randn(1, n, cfg.latent_dim, generator=g) * 0.1,
        positions=pos[None],
        ext_force_seen=torch.zeros(3, dtype=torch.bool),
    )
    return graph, pos, grad, prev_grad, prev_upd, pinned, h6, inert, hist


def test_warm_start_exact_step0_identity() -> None:
    """Enabling coarse_attn / physics_moe on a warm-started checkpoint leaves step-0 outputs bit-identical."""
    torch.manual_seed(0)
    base_cfg = with_solver_overrides(network_from_preset("frontier_v3", width=64, coarse_depth=2), krylov_dim=0)
    base_net = build_optimizer(base_cfg).eval()
    with torch.no_grad():
        for name, p in base_net.named_parameters():
            if "weight" in name and p.abs().max() == 0:
                p.normal_(0.0, 0.05)

    ext_cfg = with_solver_overrides(
        network_from_preset("frontier_v3", width=64, coarse_depth=2, coarse_attn=True, physics_moe=True),
        krylov_dim=0,
    )
    ext_net = build_optimizer(ext_cfg).eval()
    missing, unexpected = ext_net.load_state_dict(base_net.state_dict(), strict=False)
    assert not unexpected
    assert any("coarse_attn_block" in k for k in missing)
    assert any("physics_moe_layer" in k for k in missing)

    graph, pos, grad, _, _, pinned, h6, inert, hist = _make_synthetic_scene(32, 7, base_cfg)
    with torch.no_grad():
        u_base, h_base = base_net(
            gradient=grad[None], history=hist, pinned=pinned, graph=graph,
            hessian6=h6, inertia_diag=inert, positions=pos[None],
        )
        u_ext, h_ext = ext_net(
            gradient=grad[None], history=hist, pinned=pinned, graph=graph,
            hessian6=h6, inertia_diag=inert, positions=pos[None],
        )
    assert torch.allclose(u_base, u_ext, atol=1e-6, rtol=1e-5)
    assert torch.allclose(h_base.log_scale, h_ext.log_scale, atol=1e-6, rtol=1e-5)


def test_packed_multi_episode_isolation_and_parity() -> None:
    """CoarseGlobalAttention + PhysicsSparseMoE match single forward() identically with zero cross-episode bleed."""
    torch.manual_seed(1)
    cfg = with_solver_overrides(
        network_from_preset("frontier_v3", width=64, coarse_depth=2, coarse_attn=True, physics_moe=True),
        krylov_dim=0,
    )
    net = build_optimizer(cfg).eval()
    with torch.no_grad():
        for name, p in net.named_parameters():
            if ("weight" in name or name.endswith(".w2")) and p.abs().max() == 0:
                p.normal_(0.0, 0.05)

    s1 = _make_synthetic_scene(24, 11, cfg)
    s2 = _make_synthetic_scene(36, 22, cfg)

    with torch.no_grad():
        u1, h1 = net(
            gradient=s1[2][None], history=s1[8], pinned=s1[5], graph=s1[0],
            hessian6=s1[6], inertia_diag=s1[7], positions=s1[1][None],
        )
        u2, h2 = net(
            gradient=s2[2][None], history=s2[8], pinned=s2[5], graph=s2[0],
            hessian6=s2[6], inertia_diag=s2[7], positions=s2[1][None],
        )

        # Pack both episodes together and verify exact isolation
        sizes = [24, 36]
        lengths = torch.tensor(sizes, dtype=torch.long)
        node_ids = torch.repeat_interleave(torch.arange(2, dtype=torch.long), lengths)
        jgraph = join_multigrid_graphs([s1[0], s2[0]])
        assert jgraph.coarse_lengths is not None and len(jgraph.coarse_lengths) == 2

        packed_hist = History(
            last_gradient=torch.cat([s1[3], s2[3]], dim=0),
            last_update=torch.cat([s1[4], s2[4]], dim=0),
            log_scale=torch.cat([s1[8].log_scale, s2[8].log_scale], dim=0),
            latent=torch.cat([s1[8].latent[0], s2[8].latent[0]], dim=0),
            positions=torch.cat([s1[1], s2[1]], dim=0),
        )
        grad_cat = torch.cat([s1[2], s2[2]], dim=0)
        pin_cat = torch.cat([s1[5], s2[5]], dim=0)
        h6_cat = torch.cat([s1[6], s2[6]], dim=0)
        inert_cat = torch.cat([s1[7], s2[7]], dim=0)
        pos_cat = torch.cat([s1[1], s2[1]], dim=0)

        feats, _, p_n, p_s = extract_packed_features(
            net, gradient=grad_cat, history=packed_hist, pinned=pin_cat,
            lengths=lengths, node_ids=node_ids, graph=jgraph,
            hessian6=h6_cat, inertia_diag=inert_cat, return_newton=True,
        )
        u_pk, ls_pk, _ = forward_packed_step(
            net, feats, jgraph, packed_hist.log_scale, lengths, node_ids,
            previous_latent=packed_hist.latent, pinned=pin_cat,
            p_newton=p_n, p_scale=p_s,
            previous_update=packed_hist.last_update,
            raw_gradient=grad_cat.masked_fill(pin_cat[:, None], 0.0),
            positions=pos_cat, hessian6=h6_cat, inertia_diag=inert_cat,
            previous_gradient=packed_hist.last_gradient,
        )

    assert torch.allclose(u1[0], u_pk[:24], atol=1e-5, rtol=1e-4)
    assert torch.allclose(u2[0], u_pk[24:], atol=1e-5, rtol=1e-4)
    assert torch.allclose(h1.log_scale, ls_pk[0:1], atol=1e-5, rtol=1e-4)
    assert torch.allclose(h2.log_scale, ls_pk[1:2], atol=1e-5, rtol=1e-4)


def test_moe_aux_loss_and_grad_flow() -> None:
    """PhysicsSparseMoE computes valid load-balance aux loss >= 1.0 and propagates gradients to router & experts."""
    torch.manual_seed(2)
    cfg = with_solver_overrides(
        network_from_preset("frontier_v3", width=64, coarse_depth=2, coarse_attn=True, physics_moe=True),
        krylov_dim=0,
    )
    net = build_optimizer(cfg).train()
    # Non-zero heads, w2, and out_proj so both task & aux gradients flow on step 1
    with torch.no_grad():
        assert net.physics_moe_layer is not None and net.coarse_attn_block is not None
        for name, p in net.named_parameters():
            if ("weight" in name or name.endswith(".w2")) and p.abs().max() == 0:
                p.normal_(0.0, 0.05)

    s1 = _make_synthetic_scene(32, 33, cfg)
    net.pop_moe_aux_loss()
    u, _ = net(
        gradient=s1[2][None], history=s1[8], pinned=s1[5], graph=s1[0],
        hessian6=s1[6], inertia_diag=s1[7], positions=s1[1][None],
    )
    aux = net.pop_moe_aux_loss()
    assert aux is not None
    assert float(aux.item()) >= 0.99
    assert net.pop_moe_aux_loss() is None

    loss = u.square().mean() + 0.01 * aux
    loss.backward()
    assert net.physics_moe_layer.w1.grad is not None and net.physics_moe_layer.w1.grad.abs().sum() > 0
    assert net.physics_moe_layer.w2.grad is not None and net.physics_moe_layer.w2.grad.abs().sum() > 0
    assert net.physics_moe_layer.router[0].weight.grad is not None
    assert net.coarse_attn_block.qkv.weight.grad is not None and net.coarse_attn_block.qkv.weight.grad.abs().sum() > 0


def test_fused_backend_compat() -> None:
    """Default frontier_v3 stays 100% fused-compatible; experimental knobs cleanly report unsupported reasons."""
    base = build_optimizer(network_from_preset("frontier_v3"))
    assert fused_unsupported_reasons(base) == []

    for knob in ("coarse_attn", "physics_moe", "net_bf16"):
        net = build_optimizer(network_from_preset("frontier_v3", **{knob: True}))
        reasons = fused_unsupported_reasons(net)
        assert any(knob in r for r in reasons), (knob, reasons)


@pytest.mark.cuda
def test_gpu_hoi_dat_parity_cuda() -> None:
    from nedo.train.multiphysics import hoi_manip as hoi_mod

    device = torch.device("cuda")
    sampler = hoi_mod.HOICurriculumSampler(seed=777, device=device, dat_gamma=0.85, enable_rigid_dat=True)
    gen = torch.Generator(device=device).manual_seed(42)
    for idx in range(6):
        sample = sampler.sample(idx)
        sys_e = sample.system
        x_cur = sys_e.initial_positions.clone()
        dx = torch.randn(x_cur.shape, generator=gen, device=device, dtype=x_cur.dtype) * 0.02
        dx[sys_e.pinned] = 0.0
        x_prop = x_cur + dx
        assert sys_e.rigid_dat is not None
        ref = sys_e.rigid_dat.project(x_prop.detach().cpu(), x_cur.detach().cpu()).positions.to(device=device, dtype=x_cur.dtype)
        gpu = hoi_mod._project_hoi_dat(sys_e, x_prop, x_cur)
        assert float((ref - gpu).abs().max().item()) <= 1e-5
