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


def test_krylov_newton_trust_and_secant_backtrack() -> None:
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
        krylov_dim=8,
        krylov_res_encoder=True,
        # Pure non-SA-AMG Neural Krylov local 16 * ||H_diag^-1 g|| trust-region test
        sa_amg_precond=False,
    )
    net = build_optimizer_from_config(net_cfg, device, train=False)
    n = 12
    idx = torch.arange(n, device=device)
    edges = torch.stack((idx[:-1], idx[1:]), dim=0)
    loops = torch.stack((idx, idx), dim=0)
    adj = torch.cat((edges, edges.flip(0), loops), dim=1)
    graph = net.build_graph(adj, n)
    pinned = torch.zeros(n, dtype=torch.bool, device=device)
    pinned[0] = True
    pos = torch.randn(n, 3, device=device)
    hist = net.initial_history(pos[None])

    # 1. Near-equilibrium tiny gradient: step must stay bounded by 16 * ||H^-1 g||_max
    h6 = torch.zeros(n, 6, device=device)
    h6[:, :3] = 100.0
    g_tiny = torch.full((1, n, 3), 1e-6, device=device)
    g_tiny[0, 0] = 0.0
    inert = torch.ones(n, device=device)
    with torch.no_grad():
        upd, hist1 = net(gradient=g_tiny, history=hist, pinned=pinned, graph=graph, hessian6=h6, inertia_diag=inert)
    p_max = (g_tiny[0].norm(dim=-1) / 100.0).amax().item()
    u_max = upd[0].norm(dim=-1).amax().item()
    assert u_max <= 16.0 * p_max + 1e-9

    # 2. Uphill gradient spike after previous same-frame step (e.g. IPC barrier contact where
    # post-step H_3x3 rises consistently with y/s): must retract opposite to last_update and halve log_scale.
    s_prev = torch.full((1, n, 3), 0.01, device=device)
    s_prev[0, 0] = 0.0
    g_prev = torch.full((1, n, 3), -1.0, device=device)
    g_prev[0, 0] = 0.0
    g_spike = torch.full((1, n, 3), 50.0, device=device)
    g_spike[0, 0] = 0.0
    h6_spike = torch.zeros(n, 6, device=device)
    h6_spike[:, :3] = 5000.0
    from nedo.state import History

    hist_spike = History(g_prev, s_prev, torch.full((1, 1, 3), -6.0, device=device), hist1.latent, positions=pos[None])
    with torch.no_grad():
        upd_bt, hist_bt = net(
            gradient=g_spike, history=hist_spike, pinned=pinned, graph=graph, hessian6=h6_spike, inertia_diag=inert,
        )
    # Retraction must oppose s_prev and shrink log_scale by log(2)
    assert float((upd_bt * s_prev).sum().item()) < 0.0
    assert float(hist_bt.log_scale.mean().item()) < -6.5

    # 3. True frame boundary (positions jump): must NOT trigger spurious backtrack along previous frame's s_prev
    with torch.no_grad():
        _, hist_nf = net(
            gradient=g_spike,
            history=hist_spike,
            pinned=pinned,
            graph=graph,
            hessian6=h6_spike,
            inertia_diag=inert,
            positions=(pos + 0.25),
        )
    assert float(hist_nf.log_scale.mean().item()) > -6.5


def test_krylov_h_orthogonal_step_does_not_false_reset() -> None:
    """An H-orthogonal step (S_3^T y_k ≈ 0, Y_3^T s_prev ≈ 0 with fp32 noise) must NOT trigger sym_reset."""
    device = torch.device("cpu")
    net_cfg = NetworkConfig(
        width=16,
        depth=1,
        multigrid=True,
        coarse_depth=1,
        coarse_levels=1,
        hessian_features="diag3x3",
        coarsen_mode="stiffness_twin_amg",
        secant_momentum=True,
        hessian_frame=True,
        stiff_msg=True,
        rodrigues_coarse=True,
        conserve_momentum=True,
        geom_features=True,
        zero_dir_bias=True,
        krylov_dim=8,
        krylov_res_encoder=True,
    )
    net = build_optimizer_from_config(net_cfg, device, train=False)
    n = 12
    pinned = torch.zeros(n, dtype=torch.bool, device=device)
    pinned[0] = True
    # Diagonal SPD Hessian spanning 6 orders of magnitude (like spec_hetero_beam)
    diag_h = torch.logspace(3, 9, n, dtype=torch.float64, device=device)
    h6 = torch.zeros(n, 6, dtype=torch.float32, device=device)
    h6[:, :3] = diag_h.float()[:, None]

    # Populate 3 mutually H-orthogonal basis vectors on nodes 1, 2, 3
    m = net.krylov_dim
    S_m = torch.zeros((m, n, 3), dtype=torch.float64, device=device)
    Y_m = torch.zeros((m, n, 3), dtype=torch.float64, device=device)
    valid = torch.zeros((m,), dtype=torch.bool, device=device)
    for k in range(3):
        v = k + 1
        s = torch.zeros((n, 3), dtype=torch.float64, device=device)
        s[v, 0] = 1.0
        y = diag_h[:, None] * s
        inv_h = 1.0 / (s * y).sum().sqrt()
        S_m[k] = s * inv_h
        Y_m[k] = y * inv_h
        valid[k] = True
    ptr = torch.tensor([3], dtype=torch.long, device=device)

    # Next step on node 4 (strictly H-orthogonal to nodes 1..3) + realistic fp32 rounding noise on nodes 1..3
    s_prev = torch.zeros((1, n, 3), dtype=torch.float32, device=device)
    s_prev[0, 4, 0] = 1e-3
    g_prev = torch.zeros((1, n, 3), dtype=torch.float32, device=device)
    g_prev[0, 4, 0] = -(diag_h[4].item() * 2e-3)
    g_cur = g_prev.clone()
    g_cur[0, 4, 0] += float(diag_h[4].item() * 1e-3)
    # Inject small fp32 noise on nodes 1..3 so a3 != b3 while both are ~0
    g_cur[0, 1:4, 0] = torch.tensor([1e-3, -2e-3, 1e-3], dtype=torch.float32, device=device)

    from nedo.state import History

    hist = History(
        g_prev,
        s_prev,
        torch.full((1, 1, 3), -6.0, device=device),
        None,
        krylov_s=S_m,
        krylov_y=Y_m,
        krylov_valid=valid,
        krylov_ptr=ptr,
    )
    with torch.no_grad():
        state = net._krylov_prepare_single_with_flag(
            g_cur, pinned, hist, positions=None, hessian6=h6,
        )
    next_valid, is_fb = state.valid, state.is_frame_boundary
    assert not bool(is_fb.item())
    assert int(next_valid.sum().item()) == 4


def test_krylov_stale_secant_window_eviction_restores_spd_subspace() -> None:
    """When old nonlinear secants push g_sy_asym > 0.65, evicting to recent W=8 restores a clean SPD Galerkin step."""
    device = torch.device("cpu")
    net_cfg = NetworkConfig(
        width=16,
        depth=1,
        multigrid=True,
        coarse_depth=1,
        coarse_levels=1,
        hessian_features="diag3x3",
        coarsen_mode="stiffness_twin_amg",
        secant_momentum=True,
        hessian_frame=True,
        stiff_msg=True,
        rodrigues_coarse=True,
        conserve_momentum=True,
        geom_features=True,
        zero_dir_bias=True,
        krylov_dim=16,
        krylov_res_encoder=True,
    )
    net = build_optimizer_from_config(net_cfg, device, train=False)
    n = 20
    m = net.krylov_dim
    pinned = torch.zeros(n, dtype=torch.bool, device=device)
    pinned[0] = True
    h6 = torch.zeros(n, 6, dtype=torch.float32, device=device)
    h6[:, :3] = 100.0

    # Fill 12 slots: slots 0..4 are stale (strongly skew against current Hessian), slots 5..11 are fresh SPD (H = 100 I).
    S_m = torch.zeros((m, n, 3), dtype=torch.float64, device=device)
    Y_m = torch.zeros((m, n, 3), dtype=torch.float64, device=device)
    valid = torch.zeros((m,), dtype=torch.bool, device=device)
    for k in range(5):
        s = torch.zeros((n, 3), dtype=torch.float64, device=device)
        s[1 + k, 0] = 1.0
        # Stale secant: y_stale couples asymmetrically into the fresh slots 6..10
        y = 100.0 * s.clone()
        y[6 + k, 0] = 500.0
        inv_h = 1.0 / (s * y).sum().sqrt()
        S_m[k] = s * inv_h
        Y_m[k] = y * inv_h
        valid[k] = True
    for k in range(5, 12):
        s = torch.zeros((n, 3), dtype=torch.float64, device=device)
        s[1 + k, 0] = 1.0
        y = 100.0 * s
        inv_h = 1.0 / (s * y).sum().sqrt()
        S_m[k] = s * inv_h
        Y_m[k] = y * inv_h
        valid[k] = True
    ptr = torch.tensor([12], dtype=torch.long, device=device)

    # Next fresh step on vertex 13 (H = 100 I) -> brings total slots to 13 (> 8), full buffer has g_sy_asym > 0.65.
    s_prev = torch.zeros((1, n, 3), dtype=torch.float32, device=device)
    s_prev[0, 13, 0] = 1e-3
    g_prev = torch.zeros((1, n, 3), dtype=torch.float32, device=device)
    g_prev[0, 10, 0] = 10.0  # Active residual in fresh slot 9
    g_prev[0, 13, 0] = -0.2
    g_cur = g_prev.clone()
    g_cur[0, 13, 0] += 100.0 * 1e-3

    from nedo.state import History

    hist = History(
        g_prev,
        s_prev,
        torch.full((1, 1, 3), -6.0, device=device),
        None,
        positions=torch.zeros((1, n, 3), dtype=torch.float32, device=device),
        krylov_s=S_m,
        krylov_y=Y_m,
        krylov_valid=valid,
        krylov_ptr=ptr,
    )
    with torch.no_grad():
        state = net._krylov_prepare_single_with_flag(
            g_cur, pinned, hist, positions=s_prev[0], hessian6=h6,
        )
    next_valid, u_sub, is_fb = state.valid, state.u_sub, state.is_frame_boundary
    assert not bool(is_fb.item())
    # Stale slots 0..4 must be evicted, leaving exactly the 8 most recent fresh slots (5..12).
    assert int(next_valid.sum().item()) == 8
    assert not bool(next_valid[:5].any().item())
    assert bool(next_valid[5:13].all().item())
    # Clean SPD Galerkin step on fresh slot 9 (vertex 10) must be non-zero and descend along -g_cur.
    assert float(u_sub[10, 0].item()) < -0.01


def test_clean_pending_body_sweep_projects_penetrating_frame_gt0() -> None:
    """_clean_pending_body_sweep projects swept multi-frame cloth vertices out of body_next and clamps inward velocity."""
    from types import SimpleNamespace

    from nedo.config import PhysicsConfig
    from nedo.train.config import TrainConfig, TrainingConfig
    from nedo.train.pool import EpisodePool

    pool = object.__new__(EpisodePool)
    pool.config = TrainingConfig(
        physics=PhysicsConfig(contact_model="ipc"),
        train=TrainConfig(clean_cloth_init=True, clean_cloth_min_clearance=0.0025),
    )
    pool.resets = 0
    pool._last_step = 10

    # 3 vertices: v0 pinned (stays put), v1 swept -10mm inside body along +y normal, v2 clear (+5mm).
    pos = torch.tensor([[0.0, -0.005, 0.0], [0.0, -0.010, 0.0], [0.0, 0.005, 0.0]], dtype=torch.float32)
    vel = torch.tensor([[0.0, -1.0, 0.0], [0.1, -2.0, 0.0], [0.0, -0.5, 0.0]], dtype=torch.float32)
    pinned = torch.tensor([True, False, False])

    class _DummyBQ:
        def query(self, x: torch.Tensor, _b_next: torch.Tensor, _b_curr: torch.Tensor):
            pts = torch.zeros_like(x)
            nrms = torch.zeros_like(x)
            nrms[:, 1] = 1.0
            clr = x[:, 1]
            return SimpleNamespace(points=pts, outward_normals=nrms, clearance=clr)

    class _DummyModel:
        def __init__(self) -> None:
            self.pinned = pinned

        def edge_ratios(self, _x: torch.Tensor) -> torch.Tensor:
            return torch.ones(2, dtype=torch.float32)

    ep = SimpleNamespace(
        state=SimpleNamespace(frame=1, positions=pos.clone(), velocity=vel.clone()),
        control=SimpleNamespace(body_next=torch.zeros(1, 3), body_current=torch.zeros(1, 3)),
        solver=SimpleNamespace(body_query=_DummyBQ(), model=_DummyModel()),
    )
    pool.episodes = [ep]  # type: ignore[assignment]
    pool._pending = [ep]  # type: ignore[assignment]
    pool._clean_pending_body_sweep()

    # v0 is pinned -> unchanged; v1 projected to +0.0025m with inward vy clamped to 0 (vx=0.1 preserved); v2 untouched.
    assert abs(float(ep.state.positions[0, 1].item()) - (-0.005)) < 1e-6
    assert abs(float(ep.state.positions[1, 1].item()) - 0.0025) < 1e-6
    assert abs(float(ep.state.velocity[1, 0].item()) - 0.1) < 1e-6
    assert abs(float(ep.state.velocity[1, 1].item())) < 1e-6
    assert abs(float(ep.state.positions[2, 1].item()) - 0.005) < 1e-6
    assert abs(float(ep.state.velocity[2, 1].item()) - (-0.5)) < 1e-6


def test_clean_cloth_init_relaxes_against_body_next_not_body0() -> None:
    """Guardrail: _sample_clean_sequence must target seq.body_at(1) (body_next) to prevent step-1 penetrations."""
    import inspect

    from nedo.train.pool import EpisodePool

    src = inspect.getsource(EpisodePool._sample_clean_sequence)
    assert "seq.body_at(1)" in src
    assert "bq.query(x, b_tgt, b0, refit=True)" in src
