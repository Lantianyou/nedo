"""Unit tests for strictly O(N+E) 2-level 6-DOF SA-AMG preconditioner and Neural Krylov integration."""
from __future__ import annotations

import math

import pytest
import torch

from nedo.nn import MultigridOptimizer, build_graph
from nedo.nn.sa_amg import (
    ExactCliqueTopology,
    ResidualActivity,
    SAAMGSolver,
    _align_axes_so3,
    _eigh3x3_jacobi,
    _polar_orthonormalize_3x3,
    _spd_safeguard3x3,
    build_exact_coupled_surrogate,
)


def _make_coupled_toy(device: torch.device):
    """Build a synthetic 4-clique ABD + ball-joint + rod + tet graph with exact analytic Hessian blocks."""
    # Vertices 0..3: ABD clique (origin q0=[0,0,0], axes L=0.2 along x,y,z)
    # Vertices 4..7: 1D rod attached to ABD at [0, 0.2, 0] via vertex 4
    # Vertices 8..11: 3D tetrahedron attached to ABD at [0, -0.2, 0] via vertex 8
    x_rest = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.2, 0.0, 0.0],
            [0.0, 0.2, 0.0],
            [0.0, 0.0, 0.2],
            [0.0, 0.25, 0.0],
            [0.0, 0.45, 0.0],
            [0.0, 0.65, 0.0],
            [0.0, 0.85, 0.0],
            [0.0, -0.25, 0.0],
            [0.15, -0.40, 0.0],
            [0.0, -0.40, 0.15],
            [-0.15, -0.40, -0.10],
        ],
        dtype=torch.float32,
        device=device,
    )
    edges_u: list[int] = []
    edges_v: list[int] = []

    def add_undir(u: int, v: int) -> None:
        edges_u.extend((u, v))
        edges_v.extend((v, u))

    # ABD true-twin 4-clique
    for a in range(4):
        for b in range(a + 1, 4):
            add_undir(a, b)
    # Ball joints from vertex 4 (rod tip) and vertex 8 (tet top) to all 4 clique vertices
    for q in range(4):
        add_undir(q, 4)
        add_undir(q, 8)
    # Rod chain 4-5-6-7
    for r in (4, 5, 6):
        add_undir(r, r + 1)
    # Tet 8-9-10-11
    for a in range(8, 12):
        for b in range(a + 1, 12):
            add_undir(a, b)

    edges = torch.tensor([edges_u, edges_v], dtype=torch.long, device=device)
    n = len(x_rest)
    m_diag = torch.full((n,), 10.0, dtype=torch.float32, device=device)

    # Analytic diagonal 3x3 blocks (stored as symmetric 6-vectors [xx, yy, zz, xy, xz, yz])
    c_ortho = 2.0e6
    k_joint = 5.0e5
    k_rod = 5.0e5
    k_tet = 2.0e4
    h33 = torch.zeros((n, 3, 3), dtype=torch.float64, device=device)
    eye3 = torch.eye(3, dtype=torch.float64, device=device)
    for i in range(n):
        h33[i] = m_diag[i].double() * eye3
    # ABD ortho diagonals: q_k gets c_ortho * (I + e_k e_k^T), q_0 gets sum
    for k in range(3):
        ek = eye3[k]
        blk = c_ortho * (eye3 + ek[:, None] * ek[None, :])
        h33[k + 1] += blk
        h33[0] += blk
    # Ball joints at v=4 and v=8
    for v_j in (4, 8):
        b_mat = torch.stack([x_rest[k + 1].double() - x_rest[0].double() for k in range(3)], dim=1)
        w123 = torch.linalg.solve(b_mat, x_rest[v_j].double() - x_rest[0].double())
        w4 = torch.cat(((1.0 - w123.sum())[None], w123))
        h33[v_j] += k_joint * eye3
        for s in range(4):
            h33[s] += k_joint * (w4[s] ** 2) * eye3
    # Rod stretch along y
    ty = eye3[1]
    rod_blk = k_rod * (ty[:, None] * ty[None, :])
    for r in (4, 5, 6):
        h33[r] += rod_blk
        h33[r + 1] += rod_blk
    # Tet isotropic stiffness
    for a in range(8, 12):
        h33[a] += k_tet * eye3

    h6 = torch.stack(
        (h33[:, 0, 0], h33[:, 1, 1], h33[:, 2, 2], h33[:, 0, 1], h33[:, 0, 2], h33[:, 1, 2]),
        dim=-1,
    ).float()
    v_stiff = ((h6[:, 0] + h6[:, 1] + h6[:, 2]) / 3.0).clamp_min(1e-6)
    graph = build_graph(edges, n, multigrid=True, coarsen_mode="stiffness_twin_amg", vertex_stiffness=v_stiff)
    pinned = torch.zeros(n, dtype=torch.bool, device=device)
    pinned[7] = True  # pin top of rod
    return graph, x_rest, h6, m_diag, pinned


def test_jacobi_eigh3x3_and_so3_polar():
    torch.manual_seed(0)
    a = torch.randn(32, 3, 3, dtype=torch.float64)
    sym = a @ a.transpose(-1, -2) + 0.1 * torch.eye(3, dtype=torch.float64)[None]
    ev_j, vec_j = _eigh3x3_jacobi(sym, sweeps=6)
    ev_ref, _ = torch.linalg.eigh(sym)
    assert torch.allclose(ev_j, ev_ref, rtol=1e-10, atol=1e-10)
    recon = (vec_j * ev_j[:, None, :]) @ vec_j.transpose(-1, -2)
    assert torch.allclose(recon, sym, rtol=1e-10, atol=1e-10)

    # SO(3) polar projection & alignment
    theta = torch.tensor(0.4, dtype=torch.float64)
    r_true = torch.tensor(
        [[torch.cos(theta), -torch.sin(theta), 0.0], [torch.sin(theta), torch.cos(theta), 0.0], [0.0, 0.0, 1.0]],
        dtype=torch.float64,
    )[None]
    v_flipped = r_true.clone()
    v_flipped[:, 0, :] *= -1.0
    v_flipped[:, 2, :] *= -1.0
    prev = torch.eye(3, dtype=torch.float64)[None]
    aligned = _align_axes_so3(v_flipped, prev)
    orth = _polar_orthonormalize_3x3(aligned)
    assert torch.allclose(orth @ orth.transpose(-1, -2), torch.eye(3, dtype=torch.float64)[None], atol=1e-12)
    assert float(torch.linalg.det(orth[0])) > 0.999999
    assert torch.allclose(orth, r_true, atol=1e-10)


def test_spd_safeguard3x3():
    k = torch.tensor(
        [
            [[2.0, 0.5, 0.0], [0.5, 2.0, 0.0], [0.0, 0.0, 2.0]],      # SPD
            [[1.0, 5.0, 0.0], [5.0, 1.0, 0.0], [0.0, 0.0, 1.0]],      # indefinite -> diag fallback
            [[-1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]],     # negative diag -> clamped diag
        ],
        dtype=torch.float64,
    )
    out = _spd_safeguard3x3(k)
    ev = torch.linalg.eigvalsh(out)
    assert float(ev.min()) >= -1e-12
    assert torch.allclose(out[0], k[0])


def test_exact_clique_topology_and_coupled_sa_amg_solve():
    dev = torch.device("cpu")
    graph, x_rest, h6, m_diag, pinned = _make_coupled_toy(dev)
    topo = ExactCliqueTopology(graph, x_rest, max_coarse=16)
    assert topo.num_cliques == 1
    assert topo.joint_v.numel() == 2
    assert topo.C_top <= 16

    # Check exact barycentric weights: sum_{s=0..3} w_s x_rest[q_s] == x_rest[joint_v]
    for j in range(topo.joint_v.numel()):
        pts = x_rest[topo.joint_nodes5[j]].double()
        err = (topo.joint_w5[j, :, None] * pts).sum(dim=0).norm()
        assert float(err) < 1e-12

    k_rest_tr = (graph.vertex_stiffness.double() - m_diag.double()).clamp_min(1e-6)
    w_e, k_contact, joint_k, abd_h12, a_orth, _, contact_active = build_exact_coupled_surrogate(
        h6, k_rest_tr, m_diag, topo, topo.clique_r0_axes,
    )
    assert not bool(contact_active)
    assert abd_h12 is not None and a_orth is not None
    # Recovered joint_k must match true 5e5 within 2% without disconnecting the Tet block!
    assert torch.allclose(joint_k, torch.full_like(joint_k, 5.0e5), rtol=0.02)

    solver = SAAMGSolver(m_diag, pinned, topo, w_e, k_contact, joint_k, abd_h12, a_orth)
    # Verify exact 6-DOF rigid nullspace of ABD ortho: abd_H12 @ B_clique == 0
    b_clq = solver.b_i[topo.clique_nodes[0]].reshape(12, 6)
    assert float((abd_h12[0] @ b_clq).abs().max()) < 1e-8

    # Verify SA-AMG PCG drives residual down > 3 orders of magnitude on cond ~ 1e8 system
    torch.manual_seed(7)
    rhs = torch.randn(len(x_rest), 3, 2, dtype=torch.float64)
    rhs[pinned] = 0.0
    sol = solver.solve_batched(rhs, n_cg=12)
    rel_res = (rhs - solver.spmv_batched(sol)).norm(dim=(0, 1)) / rhs.norm(dim=(0, 1))
    assert float(rel_res.max()) < 1e-3


def test_bounded_coarse_dim_large_grid_scaling():
    """Verify C_top <= 16 (n_c <= 96) strictly holds on a 2,500-vertex 2D grid (O(N+E) scaling)."""
    side = 50
    n = side * side
    u, v = [], []
    for r in range(side):
        for c in range(side):
            i = r * side + c
            if c + 1 < side:
                u.extend((i, i + 1))
                v.extend((i + 1, i))
            if r + 1 < side:
                u.extend((i, i + side))
                v.extend((i + side, i))
    edges = torch.tensor([u, v], dtype=torch.long)
    gx = torch.arange(side, dtype=torch.float32)
    yy, xx = torch.meshgrid(gx, gx, indexing="ij")
    x_rest = torch.stack((xx.reshape(-1) * 0.02, torch.zeros(n), yy.reshape(-1) * 0.02), dim=-1)
    v_stiff = torch.full((n,), 100.0)
    graph = build_graph(edges, n, multigrid=True, coarsen_mode="stiffness_twin_amg", vertex_stiffness=v_stiff)
    topo = ExactCliqueTopology(graph, x_rest, max_coarse=16)
    assert topo.C_top <= 16
    assert 6 * topo.C_top <= 96

    # Verify planar normal barrier detector: smooth cloth -> False; normal barrier -> True
    m_diag = torch.ones(n)
    k_rest_tr = torch.full((n,), 99.0, dtype=torch.float64)
    h6_smooth = torch.tensor([[100.0, 2.0, 100.0, 0.0, 0.0, 0.0]]).expand(n, 6).clone()
    _, _, _, _, _, _, ca_smooth = build_exact_coupled_surrogate(h6_smooth, k_rest_tr, m_diag, topo, topo.clique_r0_axes)
    assert not bool(ca_smooth)

    h6_pinch = h6_smooth.clone()
    h6_pinch[100:120, 1] = 1.0e5  # strong normal y-axis plate contact barrier
    _, _, _, _, _, _, ca_pinch = build_exact_coupled_surrogate(h6_pinch, k_rest_tr, m_diag, topo, topo.clique_r0_axes)
    assert bool(ca_pinch)


def test_multigrid_optimizer_zero_retrain_and_autograd():
    dev = torch.device("cpu")
    graph, x_rest, h6, m_diag, pinned = _make_coupled_toy(dev)
    # Build two identical MultigridOptimizer models: one with sa_amg_precond=False (legacy), one True
    net_old = MultigridOptimizer(
        width=32, depth=1, coarse_depth=2, hessian_features="diag3x3", krylov_dim=8, sa_amg_precond=False,
    )
    net_new = MultigridOptimizer(
        width=32, depth=1, coarse_depth=2, hessian_features="diag3x3", krylov_dim=8,
        sa_amg_precond=True, sa_amg_nn_residual=0.15,
    )
    # Must load strict=True with zero missing/unexpected keys!
    net_new.load_state_dict(net_old.state_dict(), strict=True)

    # Zero-gradient equilibrium fixed point check
    hist = net_new.initial_history(x_rest[None])
    g_zero = torch.zeros_like(x_rest)[None]
    u0, _ = net_new(gradient=g_zero, history=hist, pinned=pinned, graph=graph, hessian6=h6, inertia_diag=m_diag)
    assert float(u0.detach().abs().max()) < 1e-12

    # Training differentiability check: gradients flow through neural parameters
    g_rand = torch.randn_like(x_rest)[None]
    g_rand[:, pinned] = 0.0
    net_new.train()
    u1, hist1 = net_new(gradient=g_rand, history=hist, pinned=pinned, graph=graph, hessian6=h6, inertia_diag=m_diag)
    assert torch.isfinite(u1).all()
    assert float(u1[0, pinned].detach().abs().max()) == 0.0
    # Step must be a descent direction
    assert float((u1[0].detach().double() * g_rand[0].double()).sum()) < 0.0
    # Second step with valid secant in ring buffer + backward pass
    g_next = (g_rand[0] + 0.1 * torch.randn_like(x_rest))[None]
    g_next[:, pinned] = 0.0
    u2, _ = net_new(gradient=g_next, history=hist1, pinned=pinned, graph=graph, hessian6=h6, inertia_diag=m_diag)
    loss = u2.square().sum()
    loss.backward()
    has_grad = any(p.grad is not None and torch.isfinite(p.grad).all() for p in net_new.parameters())
    assert has_grad


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for CUDA graph capture test")
def test_sa_amg_cuda_graph_capture():
    dev = torch.device("cuda")
    graph, x_rest, h6, m_diag, pinned = _make_coupled_toy(dev)
    net = MultigridOptimizer(
        width=64, depth=1, coarse_depth=2, hessian_features="diag3x3", krylov_dim=8, sa_amg_precond=True,
    ).to(dev).eval()
    hist = net.initial_history(x_rest[None])
    grad = torch.randn_like(x_rest)[None]
    grad[:, pinned] = 0.0

    # Warmup outside capture so ExactCliqueTopology & SAAMGSceneState are cached
    with torch.no_grad():
        for _ in range(3):
            _, hist = net(gradient=grad, history=hist, pinned=pinned, graph=graph, hessian6=h6, inertia_diag=m_diag)
    torch.cuda.synchronize()

    # Capture inside CUDAGraph (proves zero host syncs & zero cuSOLVER capture hazards!)
    cg = torch.cuda.CUDAGraph()
    with torch.no_grad(), torch.cuda.graph(cg):
        u_cap, hist_cap = net(gradient=grad, history=hist, pinned=pinned, graph=graph, hessian6=h6, inertia_diag=m_diag)
    cg.replay()
    torch.cuda.synchronize()
    assert torch.isfinite(u_cap).all()
    assert torch.isfinite(hist_cap.last_update).all()
    assert float(u_cap[0, pinned].abs().max()) == 0.0


def test_sa_amg_nn_residual_config_and_cooldown():
    """Verify NetworkConfig/CLI exposure of --sa-amg-nn-residual and 2-frame planar contact cooldown."""
    from nedo.checkpoint import build_optimizer_from_config
    from nedo.config import NetworkConfig
    from nedo.nn.sa_amg import SAAMGStateCache, sa_amg_lbfgs_step

    cfg_default = NetworkConfig()
    assert cfg_default.sa_amg_nn_residual == 0.0
    cfg_res = NetworkConfig(
        width=32, depth=1, coarse_depth=1, multigrid=True, hessian_features="diag3x3",
        krylov_dim=8, sa_amg_precond=True, sa_amg_nn_residual=0.2,
    )
    net = build_optimizer_from_config(cfg_res, torch.device("cpu"), train=False)
    assert getattr(net, "sa_amg_precond", False) is True
    assert abs(float(getattr(net, "sa_amg_nn_residual", 0.0)) - 0.2) < 1e-12

    # Planar 5x5 sheet: trigger normal barrier spike on step 1, verify 2-frame hysteresis release
    side = 5
    n = side * side
    u, v = [], []
    for r in range(side):
        for c in range(side):
            i = r * side + c
            if c + 1 < side:
                u.extend((i, i + 1))
                v.extend((i + 1, i))
            if r + 1 < side:
                u.extend((i, i + side))
                v.extend((i + side, i))
    edges = torch.tensor([u, v], dtype=torch.long)
    gx = torch.arange(side, dtype=torch.float32)
    yy, xx = torch.meshgrid(gx, gx, indexing="ij")
    x_rest = torch.stack((xx.reshape(-1) * 0.05, torch.zeros(n), yy.reshape(-1) * 0.05), dim=-1)
    v_stiff = torch.full((n,), 100.0)
    graph = build_graph(edges, n, multigrid=True, coarsen_mode="stiffness_twin_amg", vertex_stiffness=v_stiff)
    pinned = torch.zeros(n, dtype=torch.bool)
    pinned[0] = True
    m_diag = torch.ones(n)
    h6_smooth = torch.tensor([[100.0, 2.0, 100.0, 0.0, 0.0, 0.0]]).expand(n, 6).clone()
    h6_pinch = h6_smooth.clone()
    h6_pinch[12, 1] = 2000.0
    g = torch.randn(n, 3)
    g[pinned] = 0.0
    S_m = torch.zeros(4, n, 3, dtype=torch.float64)
    Y_m = torch.zeros(4, n, 3, dtype=torch.float64)
    valid = torch.zeros(4, dtype=torch.bool)
    ptr = torch.zeros(1, dtype=torch.long)
    cache = SAAMGStateCache()

    def step(h6, fb):
        _, ca = sa_amg_lbfgs_step(
            raw_gradient=g, hessian6=h6, inertia_diag=m_diag, pinned=pinned, graph=graph, x_rest=x_rest,
            S_m=S_m, Y_m=Y_m, valid=valid, ptr=ptr, is_frame_boundary=torch.tensor(fb), cache=cache,
        )
        return bool(ca.item())

    assert step(h6_smooth, True) is False   # frame 0: no contact
    assert step(h6_pinch, False) is True    # barrier engages -> cd=60
    for _ in range(59):
        assert step(h6_smooth, True) is True  # stays True for 59 contact-free iters (immune to mid-frame resets)
    assert step(h6_smooth, False) is False  # 60th contact-free iter -> cd=0 (smoothly releases!)


def test_sa_amg_soft_filter_adjoint_and_sheared_abd_jacobi():
    """Verify exact SPD adjoint FD gradient of _SAAMGSoftFilterFn, 9x9 Jacobi SPD parity, and cotrain step."""
    from nedo.nn.sa_amg import (
        SAAMGSolver,
        SAAMGStateCache,
        _eigh_sym_jacobi,
        build_exact_coupled_surrogate,
        sa_amg_cotrain_step,
        sa_amg_filter_diff,
    )

    dev = torch.device("cpu")
    torch.manual_seed(123)
    # 1. Exact 9x9 cyclic Jacobi PSD projection parity vs torch.linalg.eigh
    a_rand = torch.randn(3, 9, 9, dtype=torch.float64, device=dev)
    a_sym = 0.5 * (a_rand + a_rand.transpose(-1, -2))
    ev_ref, v_ref = torch.linalg.eigh(a_sym)
    ev_jac, v_jac = _eigh_sym_jacobi(a_sym, sweeps=6)
    psd_ref = torch.bmm(v_ref * ev_ref.clamp_min(0.0)[:, None, :], v_ref.transpose(-1, -2))
    psd_jac = torch.bmm(v_jac * ev_jac.clamp_min(0.0)[:, None, :], v_jac.transpose(-1, -2))
    assert float((psd_ref - psd_jac).abs().max()) < 1e-10

    # 2. Exact SPD adjoint finite-difference check of sa_amg_filter_diff on a stiff planar thin shell
    side = 5
    n_sh = side * side
    u_sh, v_sh = [], []
    for r_i in range(side):
        for c_i in range(side):
            idx = r_i * side + c_i
            if c_i + 1 < side:
                u_sh.extend((idx, idx + 1))
                v_sh.extend((idx + 1, idx))
            if r_i + 1 < side:
                u_sh.extend((idx, idx + side))
                v_sh.extend((idx + side, idx))
    edges_sh = torch.tensor([u_sh, v_sh], dtype=torch.long, device=dev)
    gx = torch.arange(side, dtype=torch.float32, device=dev)
    yy, xx = torch.meshgrid(gx, gx, indexing="ij")
    x_sh = torch.stack((xx.reshape(-1) * 0.05, torch.zeros(n_sh, device=dev), yy.reshape(-1) * 0.05), dim=-1)
    h6_sh = torch.tensor([[1.5e4, 8.0e3, 1.5e4, 0.0, 0.0, 0.0]], device=dev).expand(n_sh, 6).clone()
    m_sh = torch.ones(n_sh, device=dev)
    pin_sh = torch.zeros(n_sh, dtype=torch.bool, device=dev)
    pin_sh[0] = True
    graph_sh = build_graph(
        edges_sh, n_sh, multigrid=True, coarsen_mode="stiffness_twin_amg",
        vertex_stiffness=torch.full((n_sh,), 1.2e4, device=dev),
    )
    cache = SAAMGStateCache()
    st = cache.get_or_build(graph_sh, x_sh, h6_sh, m_sh, is_cold_start=True)
    w_e, k_ct, jk, abd_h12, a_orth, _, _ = build_exact_coupled_surrogate(
        h6_sh, st.k_rest_tr, m_sh, st.topo, st.prev_axes,
    )
    solver = SAAMGSolver(m_sh, pin_sh, st.topo, w_e, k_ct, jk, abd_h12, a_orth)
    assert float(solver.d_soft.max()) > 10.0
    u = torch.randn_like(x_sh, dtype=torch.float64, requires_grad=True)
    w_probe = torch.randn_like(x_sh, dtype=torch.float64)
    y = sa_amg_filter_diff(u, solver, n_cg=16)
    loss = (y * w_probe).sum()
    loss.backward()
    assert u.grad is not None and torch.isfinite(u.grad).all()
    eps = 1e-5
    d_vec = torch.randn_like(x_sh, dtype=torch.float64)
    with torch.no_grad():
        lp = (sa_amg_filter_diff(u.detach() + eps * d_vec, solver, n_cg=16) * w_probe).sum()
        lm = (sa_amg_filter_diff(u.detach() - eps * d_vec, solver, n_cg=16) * w_probe).sum()
    fd_dir = float((lp - lm) / (2.0 * eps))
    ad_dir = float((u.grad * d_vec).sum())
    assert abs(fd_dir - ad_dir) / max(abs(fd_dir), 1e-8) < 1e-4

    # 3. Verify d_soft is strictly 0 on 3D coupled solid/rigid toy (SE(3) protection) & cotrain step on shell
    graph_c, x_c, h6_c, m_c, pin_c = _make_coupled_toy(dev)
    st_c = SAAMGStateCache().get_or_build(graph_c, x_c, h6_c, m_c, is_cold_start=True)
    w_ec, k_ctc, jkc, abd_c, a_oc, _, _ = build_exact_coupled_surrogate(
        h6_c, st_c.k_rest_tr, m_c, st_c.topo, st_c.prev_axes,
    )
    assert float(SAAMGSolver(m_c, pin_c, st_c.topo, w_ec, k_ctc, jkc, abd_c, a_oc).d_soft.abs().max()) == 0.0

    g_sh = torch.randn(n_sh, 3, device=dev)
    g_sh[pin_sh] = 0.0
    u_nn = torch.randn(n_sh, 3, device=dev, requires_grad=True)
    activity = ResidualActivity()
    p_tot, p_amg, _ = sa_amg_cotrain_step(
        activity=activity, raw_gradient=g_sh, hessian6=h6_sh, inertia_diag=m_sh, pinned=pin_sh,
        graph=graph_sh, x_rest=x_sh,
        S_m=torch.zeros(4, n_sh, 3, dtype=torch.float64, device=dev),
        Y_m=torch.zeros(4, n_sh, 3, dtype=torch.float64, device=dev),
        valid=torch.zeros(4, dtype=torch.bool, device=dev),
        ptr=torch.zeros(1, dtype=torch.long, device=dev),
        step_in_frame=0, cache=SAAMGStateCache(), u_nn=u_nn, nn_residual_scale=0.5,
    )
    assert torch.isfinite(p_tot).all() and torch.isfinite(p_amg).all()
    assert float(p_tot[pin_sh].detach().abs().max()) == 0.0
    p_tot.square().sum().backward()
    assert u_nn.grad is not None and float(u_nn.grad.abs().max()) > 0.0
    stats = activity.report([float(x) for x in activity.totals()])
    assert stats == {"residual_calls": 1, "residual_eligible": 1, "residual_active": 1, "residual_bypassed": 0}


def test_sa_amg_nonplanar_bypass(monkeypatch):
    from nedo.nn import sa_amg

    graph, x, h, m, pins = _make_coupled_toy(torch.device("cpu"))
    n = len(x)
    u = torch.randn_like(x, requires_grad=True)
    activity = ResidualActivity()
    args = dict(raw_gradient=torch.randn_like(x), hessian6=h, inertia_diag=m, pinned=pins, graph=graph, x_rest=x,
                S_m=torch.zeros(4, n, 3, dtype=torch.float64), Y_m=torch.zeros(4, n, 3, dtype=torch.float64),
                valid=torch.zeros(4, dtype=torch.bool), ptr=torch.zeros(1, dtype=torch.long), step_in_frame=0,
                u_nn=u, nn_residual_scale=0.5)
    cache = sa_amg.SAAMGStateCache()
    state = cache.get_or_build(graph, x, h, m, is_cold_start=True)
    assert not state.topo.any_planar
    # Force the old PCG path on the same inactive mask for a numerical control.
    state.topo.any_planar = True
    control, base, contact = sa_amg.sa_amg_cotrain_step(**args, cache=cache, is_cold_start=False)
    control_grad, = torch.autograd.grad(control.square().sum(), u)
    monkeypatch.setattr(sa_amg, "sa_amg_filter_diff", lambda *a, **kw: pytest.fail("inactive filter executed"))
    fast, step, active = sa_amg.sa_amg_cotrain_step(**args, cache=sa_amg.SAAMGStateCache(), activity=activity)
    fast_grad, = torch.autograd.grad(fast.square().sum(), u)
    assert torch.equal(fast, control) and torch.equal(step, base) and torch.equal(contact, active)
    assert torch.equal(fast_grad, control_grad) and fast_grad.count_nonzero() == 0
    assert activity.report([]) == {"residual_calls": 1, "residual_eligible": 0, "residual_active": 0, "residual_bypassed": 1}


def test_sa_amg_f32_secant_precision_guard():
    """Verify extreme-contrast (kappa_tr > 1e7) symmetry-gated L-BFGS (W=20, min_v>=4, asym<0.03)."""
    from nedo.nn.sa_amg import SAAMGStateCache, sa_amg_lbfgs_step

    dev = torch.device("cpu")
    torch.manual_seed(7)
    graph, x_rest, h6, m_diag, pinned = _make_coupled_toy(dev)
    n = x_rest.shape[0]
    g = torch.randn(n, 3, dtype=torch.float32, device=dev)
    g[pinned] = 0.0

    # Ring buffer of size M=24 with 4 strictly symmetric (orthogonal) secants in slots [2, 3, 4, 5],
    # where slot 2 is 10 steps old (outside base lbfgs_window=8, inside expanded W=20).
    m = 24
    S_m = torch.zeros(m, n, 3, dtype=torch.float64, device=dev)
    Y_m = torch.zeros(m, n, 3, dtype=torch.float64, device=dev)
    basis_vecs: list[torch.Tensor] = []
    for k in range(4):
        v = torch.randn(n, 3, dtype=torch.float64, device=dev).masked_fill(pinned[:, None], 0.0)
        for prev in basis_vecs:
            v = v - (v * prev).sum() * prev
        v = v / v.norm().clamp_min(1e-12)
        basis_vecs.append(v)
        S_m[2 + k] = v
        Y_m[2 + k] = v
    valid_old1 = torch.zeros(m, dtype=torch.bool, device=dev)
    valid_old1[2] = True
    valid_sym4 = torch.zeros(m, dtype=torch.bool, device=dev)
    valid_sym4[2:6] = True
    ptr = torch.tensor([13], dtype=torch.long, device=dev)
    fb_false = torch.tensor(False, device=dev)

    # 1. Moderate contrast (kappa_tr <= 1e7): slot 2 outside base lbfgs_window=8 must be ignored identically.
    p_mod_old, _ = sa_amg_lbfgs_step(
        raw_gradient=g, hessian6=h6, inertia_diag=m_diag, pinned=pinned, graph=graph, x_rest=x_rest,
        S_m=S_m, Y_m=Y_m, valid=valid_old1, ptr=ptr, is_frame_boundary=fb_false,
        cache=SAAMGStateCache(), is_cold_start=True,
    )
    p_mod_w0, _ = sa_amg_lbfgs_step(
        raw_gradient=g, hessian6=h6, inertia_diag=m_diag, pinned=pinned, graph=graph, x_rest=x_rest,
        S_m=S_m, Y_m=Y_m, valid=torch.zeros_like(valid_old1), ptr=ptr, is_frame_boundary=fb_false,
        cache=SAAMGStateCache(), is_cold_start=True,
    )
    assert torch.allclose(p_mod_old, p_mod_w0, atol=1e-12, rtol=1e-12)

    # 2. Extreme contrast (kappa_tr > 1e7):
    # (a) Cold step damps init_step from 0.30 -> 0.20,
    # (b) < 4 secants (valid_old1) stays on pure float64 SA-AMG,
    # (c) >= 4 strictly symmetric secants (asym < 0.05) actively engage expanded W=20 L-BFGS,
    # (d) Asymmetric secants (asym >= 0.05) are bypassed back to pure float64 SA-AMG.
    h6_ext = h6.clone()
    h6_ext[0:4, :3] *= 1e5
    p_ext_w0, _ = sa_amg_lbfgs_step(
        raw_gradient=g, hessian6=h6_ext, inertia_diag=m_diag, pinned=pinned, graph=graph, x_rest=x_rest,
        S_m=S_m, Y_m=Y_m, valid=torch.zeros_like(valid_old1), ptr=ptr, is_frame_boundary=fb_false,
        cache=SAAMGStateCache(), is_cold_start=True, init_step=0.30,
    )
    p_ext_w0_ref, _ = sa_amg_lbfgs_step(
        raw_gradient=g, hessian6=h6_ext, inertia_diag=m_diag, pinned=pinned, graph=graph, x_rest=x_rest,
        S_m=S_m, Y_m=Y_m, valid=torch.zeros_like(valid_old1), ptr=ptr, is_frame_boundary=fb_false,
        cache=SAAMGStateCache(), is_cold_start=True, init_step=0.20,
    )
    assert torch.allclose(p_ext_w0, p_ext_w0_ref, atol=1e-12, rtol=1e-12)

    p_ext_few, _ = sa_amg_lbfgs_step(
        raw_gradient=g, hessian6=h6_ext, inertia_diag=m_diag, pinned=pinned, graph=graph, x_rest=x_rest,
        S_m=S_m, Y_m=Y_m, valid=valid_old1, ptr=ptr, is_frame_boundary=fb_false,
        cache=SAAMGStateCache(), is_cold_start=True,
    )
    assert torch.allclose(p_ext_few, p_ext_w0, atol=1e-12, rtol=1e-12)

    p_ext_sym4, _ = sa_amg_lbfgs_step(
        raw_gradient=g, hessian6=h6_ext, inertia_diag=m_diag, pinned=pinned, graph=graph, x_rest=x_rest,
        S_m=S_m, Y_m=Y_m, valid=valid_sym4, ptr=ptr, is_frame_boundary=fb_false,
        cache=SAAMGStateCache(), is_cold_start=True,
    )
    assert float((p_ext_sym4 - p_ext_w0).abs().max().item()) > 1e-6
    assert float((p_ext_sym4 * g.double()).sum().item()) < 0.0

    Y_asym = Y_m.clone()
    Y_asym[2] = Y_m[2] + 0.5 * S_m[3]  # introduces strong off-diagonal asymmetry G[2,3] != G[3,2]
    p_ext_asym, _ = sa_amg_lbfgs_step(
        raw_gradient=g, hessian6=h6_ext, inertia_diag=m_diag, pinned=pinned, graph=graph, x_rest=x_rest,
        S_m=S_m, Y_m=Y_asym, valid=valid_sym4, ptr=ptr, is_frame_boundary=fb_false,
        cache=SAAMGStateCache(), is_cold_start=True,
    )
    assert torch.allclose(p_ext_asym, p_ext_w0, atol=1e-12, rtol=1e-12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for fused parity test")
def test_sa_amg_f32_secant_precision_guard_fused_parity():
    """Verify eager vs FusedMultigridV2Engine parity under kappa_tr > 1e7 (symmetry-gated W=20 & valley filter)."""
    from nedo.nn.fused.v2 import FusedMultigridV2Engine

    dev = torch.device("cuda", 0)
    torch.manual_seed(0)
    graph, x_rest, h6, m_diag, pinned = _make_coupled_toy(dev)
    h6_ext = h6.clone()
    h6_ext[0:4, :3] *= 1e5
    net = MultigridOptimizer(
        width=64, depth=1, coarse_depth=2, hessian_features="diag3x3", krylov_dim=28, sa_amg_precond=True,
    ).to(dev).eval()
    for pass_pos in [True, False]:
        fused = FusedMultigridV2Engine(net, graph, dev, dtype=torch.float32)
        hist_e = net.initial_history(x_rest[None])
        hist_f = net.initial_history(x_rest[None])
        g0 = torch.randn_like(x_rest)[None]
        g0[:, pinned] = 0.0
        with torch.no_grad():
            for step in range(8):
                # Step 3 flips gradient sign to trigger valley-crossing backtrack & overshoot secant skip
                g = (-0.6 * g0) if step == 3 else (g0 * (0.75 ** step))
                pos_arg = x_rest[None] if pass_pos else None
                u_e, hist_e = net(
                    gradient=g, history=hist_e, pinned=pinned, graph=graph,
                    hessian6=h6_ext, inertia_diag=m_diag, positions=pos_arg,
                )
                u_f, hist_f = fused(
                    gradient=g, history=hist_f, pinned=pinned, graph=graph,
                    hessian6=h6_ext, inertia_diag=m_diag, positions=pos_arg,
                )
                assert torch.isfinite(u_e).all() and torch.isfinite(u_f).all()
                assert torch.allclose(u_e, u_f, atol=1e-4, rtol=1e-3), (
                    f"pass_pos={pass_pos} step={step} max diff {(u_e - u_f).abs().max().item()}"
                )


def _make_contact_spd_krylov_case(
    dev: torch.device, *, asymmetric: bool = False, overshoot: bool = False, nonplanar_3d: bool = False,
):
    """Build a contact case where ||u_sub|| >> 4 * ||H_{3x3}^{-1} g||."""
    torch.manual_seed(17)
    nx, ny = 4, 4
    n = nx * ny
    xs, ys = torch.meshgrid(
        torch.linspace(0.0, 0.3, nx, device=dev),
        torch.linspace(0.0, 0.3, ny, device=dev),
        indexing="ij",
    )
    zs = torch.randn(n, device=dev) * 0.15 if nonplanar_3d else torch.zeros(n, device=dev)
    x_rest = torch.stack((xs.reshape(-1), ys.reshape(-1), zs), dim=-1)
    edges = []
    for i in range(nx):
        for j in range(ny):
            u = i * ny + j
            if i + 1 < nx:
                v = (i + 1) * ny + j
                edges.append((u, v))
                edges.append((v, u))
            if j + 1 < ny:
                v = i * ny + j + 1
                edges.append((u, v))
                edges.append((v, u))
    if nonplanar_3d:
        # Ensure every vertex has >=3 non-coplanar 3D neighbors (like a 3D tet mesh, any_planar=False)
        for u in range(n):
            for off in (3, 5, 7):
                v = (u + off) % n
                edges.append((u, v))
                edges.append((v, u))
    e_t = torch.tensor(edges, dtype=torch.long, device=dev).T.contiguous()
    graph = MultigridOptimizer().build_graph(e_t, n)
    pinned = torch.zeros(n, dtype=torch.bool, device=dev)
    pinned[0] = True
    m_diag = torch.full((n,), 1.0, dtype=torch.float32, device=dev)
    # Membrane-dominated diagonal Hessian (1e4) with one vertex carrying a >50x contact barrier spike
    h6_rest = torch.zeros((n, 6), dtype=torch.float32, device=dev)
    h6_rest[:, :3] = 1e4
    h6_contact = h6_rest.clone()
    h6_contact[1, :3] = 2e6  # triggers contact_active (>50x rest)

    # Two mutually orthogonal soft-mode secants with stiffness k_soft = 500 (20x softer than diag 1e4),
    # so exact subspace Newton step u_sub = -g / 500 has ||u_sub|| = 20 * ||H_{3x3}^{-1} g||!
    s0 = torch.zeros((n, 3), dtype=torch.float64, device=dev)
    s0[2:8, 2] = 1.0
    s1 = torch.zeros((n, 3), dtype=torch.float64, device=dev)
    s1[8:14, 2] = 1.0
    k_soft = 500.0
    y0 = k_soft * s0
    y1 = k_soft * s1
    if asymmetric:
        # Inject strong off-diagonal asymmetry S^T Y != Y^T S (g_sy_asym > 0.20)
        y1 = y1 + 0.5 * k_soft * s0
    s0_n = s0 / float((s0 * y0).sum().sqrt())
    y0_n = y0 / float((s0 * y0).sum().sqrt())
    s1_n = s1 / float((s1 * y1).sum().sqrt())
    y1_n = y1 / float((s1 * y1).sum().sqrt())

    g = torch.zeros((1, n, 3), dtype=torch.float32, device=dev)
    g[0, 2:8, 2] = 1.0  # p_max = 1 / 1e4 = 1e-4; exact u_sub_max = 1 / 500 = 2e-3 (= 20 * p_max)
    g[0, 8:14, 2] = 0.5

    net = MultigridOptimizer(
        width=64, depth=1, coarse_depth=2, hessian_features="diag3x3", krylov_dim=8, sa_amg_precond=True,
    ).to(dev).eval()
    # Prime cache with rest Hessian so h6_contact triggers contact_active
    hist = net.initial_history(x_rest[None])
    with torch.no_grad():
        net(
            gradient=torch.zeros_like(g), history=hist, pinned=pinned, graph=graph,
            hessian6=h6_rest, inertia_diag=m_diag, positions=x_rest[None],
        )

    # Populate 2 valid Krylov secants and a non-frame-boundary previous step
    hist = net.initial_history(x_rest[None])
    assert hist.krylov_s is not None and hist.krylov_y is not None
    assert hist.krylov_valid is not None and hist.krylov_ptr is not None
    hist.krylov_s[0] = s0_n
    hist.krylov_y[0] = y0_n
    hist.krylov_s[1] = s1_n
    hist.krylov_y[1] = y1_n
    hist.krylov_valid[:2] = True
    hist.krylov_ptr.fill_(2)
    # Set tiny non-zero last_update so step is same-frame, with controlled sign for overshoot check
    s_prev = torch.zeros_like(g)
    s_prev[0, 2, 2] = 1e-6 if overshoot else -1e-6
    hist.last_update.copy_(s_prev)
    hist.last_gradient.copy_(g)
    pos_cur = (x_rest + s_prev[0])[None]
    return net, graph, x_rest, pos_cur, g, h6_rest, h6_contact, m_diag, pinned, hist


def test_contact_krylov_spd_cap_relaxation():
    """Verified symmetric SPD Krylov (>=2 secants, asym<0.10) relaxes contact trust cap 4x -> 32x,
    while asymmetric secants stay at 4x and valley-crossing overshoots stay at 1.5x."""
    dev = torch.device("cpu")
    with torch.no_grad():
        # 1. Symmetric SPD secants, no overshoot -> step exceeds 4 * p_max (p_max ~ 1e-4, u_sub ~ 2e-3 = 20 * p_max)
        net, graph, _, pos_cur, g, _, h6_c, m_diag, pinned, hist = _make_contact_spd_krylov_case(dev)
        u_spd, _ = net(
            gradient=g, history=hist, pinned=pinned, graph=graph,
            hessian6=h6_c, inertia_diag=m_diag, positions=pos_cur,
        )
        u_spd_max = float(u_spd[0].norm(dim=-1).amax().item())
        assert u_spd_max > 1.0e-3, f"expected relaxed SPD contact step > 1e-3, got {u_spd_max}"

        # 2. Asymmetric secants (asym >= 0.10) -> tightly capped at 4.0 * p_max (~4e-4)
        net_a, graph_a, _, pos_a, g_a, _, h6_ca, m_a, pin_a, hist_a = _make_contact_spd_krylov_case(
            dev, asymmetric=True,
        )
        u_asym, _ = net_a(
            gradient=g_a, history=hist_a, pinned=pin_a, graph=graph_a,
            hessian6=h6_ca, inertia_diag=m_a, positions=pos_a,
        )
        u_asym_max = float(u_asym[0].norm(dim=-1).amax().item())
        assert u_asym_max <= 4.1e-4, f"expected asymmetric contact step <= 4*p_max (~4e-4), got {u_asym_max}"

        # 3. Valley-crossing overshoot (g . s_prev > 0) -> tightly capped at 1.5 * p_max (~1.5e-4)
        net_o, graph_o, _, pos_o, g_o, _, h6_co, m_o, pin_o, hist_o = _make_contact_spd_krylov_case(
            dev, overshoot=True,
        )
        u_ov, _ = net_o(
            gradient=g_o, history=hist_o, pinned=pin_o, graph=graph_o,
            hessian6=h6_co, inertia_diag=m_o, positions=pos_o,
        )
        u_ov_max = float(u_ov[0].norm(dim=-1).amax().item())
        assert u_ov_max <= 1.6e-4, f"expected overshoot contact step <= 1.5*p_max (~1.5e-4), got {u_ov_max}"

        # 4. Non-planar 3D solid (any_planar=False) -> stays capped at 4.0 * p_max even with symmetric SPD secants
        net_3d, graph_3d, _, pos_3d, g_3d, _, h6_3d, m_3d, pin_3d, hist_3d = _make_contact_spd_krylov_case(
            dev, nonplanar_3d=True,
        )
        u_3d, _ = net_3d(
            gradient=g_3d, history=hist_3d, pinned=pin_3d, graph=graph_3d,
            hessian6=h6_3d, inertia_diag=m_3d, positions=pos_3d,
        )
        u_3d_max = float(u_3d[0].norm(dim=-1).amax().item())
        assert u_3d_max <= 4.1e-4, f"expected non-planar 3D contact step <= 4*p_max (~4e-4), got {u_3d_max}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for fused parity test")
def test_contact_krylov_spd_cap_fused_parity():
    """Verify exact eager vs FusedMultigridV2Engine parity for relaxed SPD contact Krylov trust cap."""
    from nedo.nn.fused.v2 import FusedMultigridV2Engine

    dev = torch.device("cuda", 0)
    for asym, ov, np3d in [(False, False, False), (True, False, False), (False, True, False), (False, False, True)]:
        net, graph, x_rest, pos_cur, g, h6_rest, h6_c, m_diag, pinned, hist_e = _make_contact_spd_krylov_case(
            dev, asymmetric=asym, overshoot=ov, nonplanar_3d=np3d,
        )
        fused = FusedMultigridV2Engine(net, graph, dev, dtype=torch.float32)
        with torch.no_grad():
            # Prime fused rest cache identically
            h0 = net.initial_history(x_rest[None])
            fused(
                gradient=torch.zeros_like(g), history=h0, pinned=pinned, graph=graph,
                hessian6=h6_rest, inertia_diag=m_diag, positions=x_rest[None],
            )
            hist_f = net.initial_history(x_rest[None])
            assert hist_f.krylov_s is not None and hist_e.krylov_s is not None
            assert hist_f.krylov_y is not None and hist_e.krylov_y is not None
            assert hist_f.krylov_valid is not None and hist_e.krylov_valid is not None
            assert hist_f.krylov_ptr is not None and hist_e.krylov_ptr is not None
            hist_f.krylov_s.copy_(hist_e.krylov_s)
            hist_f.krylov_y.copy_(hist_e.krylov_y)
            hist_f.krylov_valid.copy_(hist_e.krylov_valid)
            hist_f.krylov_ptr.copy_(hist_e.krylov_ptr)
            hist_f.last_update.copy_(hist_e.last_update)
            hist_f.last_gradient.copy_(hist_e.last_gradient)
            u_e, _ = net(
                gradient=g, history=hist_e, pinned=pinned, graph=graph,
                hessian6=h6_c, inertia_diag=m_diag, positions=pos_cur,
            )
            u_f, _ = fused(
                gradient=g, history=hist_f, pinned=pinned, graph=graph,
                hessian6=h6_c, inertia_diag=m_diag, positions=pos_cur,
            )
            assert torch.allclose(u_e, u_f, atol=1e-4, rtol=1e-3), (
                f"asym={asym} ov={ov} max diff {(u_e - u_f).abs().max().item()}"
            )


def _pack_sym3x3(m: torch.Tensor) -> torch.Tensor:
    return torch.stack((m[:, 0, 0], m[:, 1, 1], m[:, 2, 2], m[:, 0, 1], m[:, 0, 2], m[:, 1, 2]), dim=-1)


def _make_buckled_shell_case(dev: torch.device, tilt_deg: float = 40.0):
    """Build a 4x4 planar shell with membrane-stiff Hessian rotated by ``tilt_deg`` around Y."""
    nx, ny = 4, 4
    n = nx * ny
    xs, ys = torch.meshgrid(
        torch.linspace(0.0, 0.3, nx, device=dev),
        torch.linspace(0.0, 0.3, ny, device=dev),
        indexing="ij",
    )
    x_rest = torch.stack((xs.reshape(-1), ys.reshape(-1), torch.zeros(n, device=dev)), dim=-1)
    edges = []
    for i in range(nx):
        for j in range(ny):
            u = i * ny + j
            if i + 1 < nx:
                v = (i + 1) * ny + j
                edges.extend([(u, v), (v, u)])
            if j + 1 < ny:
                v = i * ny + j + 1
                edges.extend([(u, v), (v, u)])
    e_t = torch.tensor(edges, dtype=torch.long, device=dev).T.contiguous()
    graph = MultigridOptimizer().build_graph(e_t, n)
    pinned = torch.zeros(n, dtype=torch.bool, device=dev)
    pinned[0] = True
    m_diag = torch.ones(n, dtype=torch.float32, device=dev)
    th = math.radians(tilt_deg)
    c, s = math.cos(th), math.sin(th)
    r_y = torch.tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=torch.float64, device=dev)
    k_loc = torch.diag(torch.tensor([1e4, 1e4, 2e3], dtype=torch.float64, device=dev))
    k_rot = (r_y @ k_loc @ r_y.T)[None].expand(n, 3, 3) + torch.eye(3, dtype=torch.float64, device=dev)[None]
    h6 = _pack_sym3x3(k_rot).float()
    return graph, x_rest, r_y, h6, m_diag, pinned


def test_edge_aligned_shell_delocking_so3_equivariant_and_spd():
    """Co-rotational edge-aligned shell de-locking is strictly SPD, de-locks transverse/normal modes,
    and is strictly SO(3)-equivariant under arbitrary 3D rotations."""
    dev = torch.device("cpu")
    graph, x_rest, r_y, h6, m_diag, _ = _make_buckled_shell_case(dev, tilt_deg=35.0)
    topo = ExactCliqueTopology(graph, x_rest)
    k_rest_tr = torch.full((x_rest.shape[0],), (1e4 + 1e4 + 2e3) / 3.0, dtype=torch.float64, device=dev)
    empty_ax = torch.empty((0, 3, 3), dtype=torch.float64, device=dev)

    w_e, _, _, _, _, _, _ = build_exact_coupled_surrogate(
        h6, k_rest_tr, m_diag, topo, empty_ax, pos_ref=x_rest,
    )
    ev_w = torch.linalg.eigvalsh(0.5 * (w_e + w_e.transpose(-1, -2)))
    assert float(ev_w.min().item()) > 0.0, "de-locked edge blocks must remain strictly SPD"
    # Axial eigenvalue should dominate transverse/normal eigenvalues by >10x on shell edges
    assert float((ev_w[:, 2] / ev_w[:, 1].clamp_min(1e-12)).median().item()) > 10.0

    # Verify exact SO(3) equivariance under random 3D rotation Q
    torch.manual_seed(7)
    q_mat, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64, device=dev))
    if float(torch.linalg.det(q_mat)) < 0.0:
        q_mat[:, 0] = -q_mat[:, 0]
    x_rot = (x_rest.double() @ q_mat.T).float()
    topo_q = ExactCliqueTopology(graph, x_rot)
    h33 = torch.zeros((x_rest.shape[0], 3, 3), dtype=torch.float64, device=dev)
    h33[:, 0, 0], h33[:, 1, 1], h33[:, 2, 2] = h6[:, 0], h6[:, 1], h6[:, 2]
    h33[:, 0, 1] = h33[:, 1, 0] = h6[:, 3]
    h33[:, 0, 2] = h33[:, 2, 0] = h6[:, 4]
    h33[:, 1, 2] = h33[:, 2, 1] = h6[:, 5]
    h6_q = _pack_sym3x3(q_mat[None] @ h33 @ q_mat.T[None]).float()
    w_q, _, _, _, _, _, _ = build_exact_coupled_surrogate(
        h6_q, k_rest_tr, m_diag, topo_q, empty_ax, pos_ref=x_rot,
    )
    w_expected = q_mat[None] @ w_e @ q_mat.T[None]
    assert torch.allclose(w_q, w_expected, atol=1e-7, rtol=1e-6), (
        f"SO(3) equivariance error {(w_q - w_expected).abs().max().item()}"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for fused parity test")
def test_edge_aligned_shell_delocking_fused_parity():
    """Verify exact eager vs FusedMultigridV2Engine parity for co-rotational edge-aligned shell de-locking
    (both stale-rest Rodrigues transport and live positions, pinned and unpinned)."""
    from nedo.nn.fused.v2 import FusedMultigridV2Engine

    dev = torch.device("cuda", 0)
    torch.manual_seed(11)
    graph, x_rest, r_y, h6, m_diag, pinned = _make_buckled_shell_case(dev, tilt_deg=40.0)
    x_live = (x_rest.double() @ r_y.T).float()
    net = MultigridOptimizer(
        width=64, depth=1, coarse_depth=2, hessian_features="diag3x3", krylov_dim=8, sa_amg_precond=True,
    ).to(dev).eval()
    for pass_live in [False, True]:
        for use_pins in [True, False]:
            pin_cur = pinned if use_pins else torch.zeros_like(pinned)
            fused = FusedMultigridV2Engine(net, graph, dev, dtype=torch.float32)
            assert fused._sa_bufs is not None and (not fused._sa_bufs.use_f32_pcg)
            fused._exact_parity_mode = True
            hist_e = net.initial_history(x_rest[None])
            hist_f = net.initial_history(x_rest[None])
            with torch.no_grad():
                for step in range(3):
                    g = torch.randn_like(x_rest)[None] * 10.0
                    g[:, pin_cur] = 0.0
                    pos_arg = x_live[None] if pass_live else None
                    u_e, hist_e = net(
                        gradient=g, history=hist_e, pinned=pin_cur, graph=graph,
                        hessian6=h6, inertia_diag=m_diag, positions=pos_arg,
                    )
                    u_f, hist_f = fused(
                        gradient=g, history=hist_f, pinned=pin_cur, graph=graph,
                        hessian6=h6, inertia_diag=m_diag, positions=pos_arg,
                    )
                    assert torch.allclose(u_e, u_f, atol=1e-4, rtol=1e-3), (
                        f"pass_live={pass_live} use_pins={use_pins} step={step} max diff {(u_e - u_f).abs().max().item()}"
                    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for fused determinism test")
def test_fused_v2_deterministic_dot_reductions():
    """Verify bit-for-bit determinism across repeated multi-block GPU runs and sa_amg_surr_interval=2 default."""
    from nedo.nn.fused.v2 import FusedMultigridV2Engine

    dev = torch.device("cuda", 0)
    torch.manual_seed(17)
    nx, ny = 25, 25
    n = nx * ny  # 625 vertices -> parts=3, sa_parts=10, g_parts=4 (all multi-block!)
    xs, ys = torch.meshgrid(torch.linspace(0.0, 1.0, nx), torch.linspace(0.0, 1.0, ny), indexing="ij")
    x_rest = torch.stack([xs.reshape(-1), ys.reshape(-1), torch.zeros(n)], dim=-1).to(dev)
    src: list[int] = []
    dst: list[int] = []
    for i in range(nx):
        for j in range(ny):
            u = i * ny + j
            if i + 1 < nx:
                src.extend((u, u + ny))
                dst.extend((u + ny, u))
            if j + 1 < ny:
                src.extend((u, u + 1))
                dst.extend((u + 1, u))
    graph = build_graph(torch.tensor([src, dst], dtype=torch.long, device=dev), n, multigrid=True)
    net = MultigridOptimizer(
        width=64, depth=1, coarse_depth=2, hessian_features="diag3x3", krylov_dim=16, sa_amg_precond=True,
    ).to(dev).eval()

    fused_prod = FusedMultigridV2Engine(net, graph, dev, dtype=torch.bfloat16)
    fused_exact = FusedMultigridV2Engine(net, graph, dev, dtype=torch.float32)
    assert fused_prod.sa_amg_surr_interval == 2
    assert fused_exact.sa_amg_surr_interval == 1
    assert fused_prod.parts >= 3 and fused_prod.g_parts >= 4

    inert = torch.full((n,), 1e-2, dtype=torch.float32, device=dev)
    for mode in ("krylov_only", "sa_amg_elastic", "sa_amg_contact"):
        pinned = torch.zeros(n, dtype=torch.bool, device=dev)
        if mode == "sa_amg_elastic":
            pinned[:ny] = True
        h6 = torch.zeros((n, 6), dtype=torch.float32, device=dev)
        k_val = 1e4 if mode == "sa_amg_elastic" else (1e5 if mode == "sa_amg_contact" else 10.0)
        h6[:, :3] = k_val
        if mode == "sa_amg_contact":
            h6[:20, 2] = 1e8

        ref_u: torch.Tensor | None = None
        for _ in range(4):
            fused = FusedMultigridV2Engine(net, graph, dev, dtype=torch.bfloat16)
            pos = x_rest.unsqueeze(0).clone()
            state = net.initial_history(pos)
            g_gen = torch.Generator(device=dev).manual_seed(123)
            with torch.no_grad():
                for _step in range(6):
                    g = torch.randn((1, n, 3), generator=g_gen, device=dev) * 0.1
                    g[:, pinned] = 0.0
                    u, state = fused(
                        gradient=g, history=state, pinned=pinned, graph=graph,
                        hessian6=h6, inertia_diag=inert, positions=pos,
                    )
                    pos = pos + u * 0.01
            if ref_u is None:
                ref_u = u.clone()
            else:
                assert torch.equal(u, ref_u), f"{mode}: non-deterministic diff {(u - ref_u).abs().max().item()}"


def _make_curved_rod_case(dev: torch.device, n: int = 20):
    """Build a curved 1D codim-2 rod with high stretch/bend ratio and optional peg radial contact."""
    t = torch.linspace(0.0, 1.0, n, device=dev)
    x = torch.stack([t, 0.15 * torch.sin(3.14159265 * t), 0.08 * torch.cos(2.0 * 3.14159265 * t)], dim=-1).float()
    src = list(range(n - 1)) + list(range(1, n))
    dst = list(range(1, n)) + list(range(n - 1))
    graph = build_graph(torch.tensor([src, dst], dtype=torch.long, device=dev), n, multigrid=True)

    # Assemble realistic 1D rod vertex diagonal Hessian: stretch along incident edges + 6*k_bend*I + peg barrier
    k_stretch = 3.0e6
    k_bend = 3.5e4
    m_diag = torch.full((n,), 10.0, dtype=torch.float32, device=dev)
    h33 = m_diag.double()[:, None, None] * torch.eye(3, dtype=torch.float64, device=dev)[None]
    xd = x.double()
    for i in range(n - 1):
        de = xd[i + 1] - xd[i]
        eh = de / de.norm().clamp_min(1e-12)
        ks = k_stretch * (eh[:, None] * eh[None, :])
        h33[i] += ks
        h33[i + 1] += ks
    for v in range(1, n - 1):
        kb3 = k_bend * torch.eye(3, dtype=torch.float64, device=dev)
        h33[v - 1] += kb3
        h33[v] += 4.0 * kb3
        h33[v + 1] += kb3
    # Add a radial peg barrier at midpoint vertex (orthogonal to tangent)
    mid = n // 2
    n_peg = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64, device=dev)
    h33[mid] += 5.0e5 * (n_peg[:, None] * n_peg[None, :])

    h6 = torch.stack(
        (h33[:, 0, 0], h33[:, 1, 1], h33[:, 2, 2], h33[:, 0, 1], h33[:, 0, 2], h33[:, 1, 2]), dim=-1,
    ).float()
    pinned = torch.zeros(n, dtype=torch.bool, device=dev)
    pinned[0] = True
    pinned[-1] = True
    return graph, x, h6, m_diag, pinned


def test_rod_biharmonic_topology_spd_and_o3_equivariance():
    """Verify pure local 1D-rod detection, strict SPD operator, and exact O(3) equivariance (incl. reflections)."""
    from nedo.nn.sa_amg import ExactCliqueTopology

    dev = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    graph, x, h6, m_diag, pinned = _make_curved_rod_case(dev, n=20)
    topo = ExactCliqueTopology(graph, x, max_coarse=16)
    assert topo.num_rod_hinges == 18
    assert torch.allclose(topo.rod_h_div[0], torch.tensor(5.0, dtype=torch.float64, device=dev))
    assert torch.allclose(topo.rod_h_div[1], torch.tensor(6.0, dtype=torch.float64, device=dev))
    assert torch.allclose(topo.rod_h_div[-1], torch.tensor(5.0, dtype=torch.float64, device=dev))

    # Non-rod topologies must have num_rod_hinges == 0 (triangulated shell + 4-cycle quad)
    g_sh, x_sh, _, _, _, _ = _make_buckled_shell_case(dev, tilt_deg=20.0)
    assert ExactCliqueTopology(g_sh, x_sh, max_coarse=16).num_rod_hinges == 0
    quad_e = torch.tensor([[0, 1, 1, 2, 2, 3, 3, 0], [1, 0, 2, 1, 3, 2, 0, 3]], dtype=torch.long, device=dev)
    g_quad = build_graph(quad_e, 4, multigrid=True)
    x_quad = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]], device=dev)
    assert ExactCliqueTopology(g_quad, x_quad, max_coarse=16).num_rod_hinges == 0
    # Rigid ABD clique + attached 1D rod tail must also stay untouched (num_rod_hinges == 0)
    clq_src = [0, 0, 0, 1, 1, 2, 1, 2, 3, 2, 3, 3, 0, 4, 1, 4, 2, 4, 3, 4, 4, 5, 5, 6, 6, 7]
    clq_dst = [1, 2, 3, 2, 3, 3, 0, 0, 0, 1, 1, 2, 4, 0, 4, 1, 4, 2, 4, 3, 5, 4, 6, 5, 7, 6]
    g_clq_rod = build_graph(torch.tensor([clq_src, clq_dst], dtype=torch.long, device=dev), 8, multigrid=True)
    x_clq_rod = torch.tensor([
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0],
        [1.0, 1.0, 1.0], [2.0, 1.0, 1.0], [3.0, 1.0, 1.0], [4.0, 1.0, 1.0],
    ], device=dev)
    t_clq_rod = ExactCliqueTopology(g_clq_rod, x_clq_rod, max_coarse=16)
    assert t_clq_rod.num_cliques == 1 and t_clq_rod.num_rod_hinges == 0

    # Strict SPD & O(3) equivariance (orthogonal matrix with det(Q) = -1)
    k_rest_tr = ((h6[:, 0] + h6[:, 1] + h6[:, 2]).double() / 3.0 - m_diag.double()).clamp_min(1e-6)
    rod_k = torch.zeros(topo.num_rod_hinges, dtype=torch.float64, device=dev)
    w_e, k_ct, jk, abd_h12, a_orth, _, _ = build_exact_coupled_surrogate(
        h6, k_rest_tr, m_diag, topo, topo.clique_r0_axes, pos_ref=x, pinned=pinned, rod_k_out=rod_k,
    )
    assert float(rod_k.min()) > 0.0
    solver = SAAMGSolver(m_diag, pinned, topo, w_e, k_ct, jk, abd_h12, a_orth, live_positions=x, rod_k=rod_k)
    torch.manual_seed(7)
    u = torch.randn((20, 3, 2), dtype=torch.float64, device=dev)
    v = torch.randn((20, 3, 2), dtype=torch.float64, device=dev)
    au = solver.spmv_batched(u)
    av = solver.spmv_batched(v)
    assert torch.allclose((u * av).sum(dim=(0, 1)), (v * au).sum(dim=(0, 1)), atol=1e-6, rtol=1e-10)
    assert bool(((u * au).sum(dim=(0, 1)) > 0.0).all())

    # Apply improper orthogonal reflection+rotation Q in O(3) (in float64 for exact equivariance check)
    q_mat, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64, device=dev))
    if float(torch.linalg.det(q_mat)) > 0:
        q_mat[:, 0] = -q_mat[:, 0]
    x_d = x.double()
    x_q = x_d @ q_mat.T
    h33 = torch.zeros((20, 3, 3), dtype=torch.float64, device=dev)
    h33[:, 0, 0] = h6[:, 0]
    h33[:, 1, 1] = h6[:, 1]
    h33[:, 2, 2] = h6[:, 2]
    h33[:, 0, 1] = h33[:, 1, 0] = h6[:, 3]
    h33[:, 0, 2] = h33[:, 2, 0] = h6[:, 4]
    h33[:, 1, 2] = h33[:, 2, 1] = h6[:, 5]
    h6_d = h6.double()
    h33_q = q_mat[None] @ h33 @ q_mat.T[None]
    h6_q = torch.stack(
        (h33_q[:, 0, 0], h33_q[:, 1, 1], h33_q[:, 2, 2], h33_q[:, 0, 1], h33_q[:, 0, 2], h33_q[:, 1, 2]), dim=-1,
    )
    rod_k_d = torch.zeros_like(rod_k)
    w_d, k_ct_d, _, _, _, _, _ = build_exact_coupled_surrogate(
        h6_d, k_rest_tr, m_diag.double(), topo, topo.clique_r0_axes, pos_ref=x_d, pinned=pinned, rod_k_out=rod_k_d,
    )
    rod_k_q = torch.zeros_like(rod_k)
    w_q, k_ct_q, _, _, _, _, _ = build_exact_coupled_surrogate(
        h6_q, k_rest_tr, m_diag.double(), topo, topo.clique_r0_axes, pos_ref=x_q, pinned=pinned, rod_k_out=rod_k_q,
    )
    assert torch.allclose(rod_k_q, rod_k_d, atol=1e-6, rtol=1e-9)
    assert torch.allclose(w_q, q_mat[None] @ w_d @ q_mat.T[None], atol=1e-6, rtol=1e-9)
    assert torch.allclose(k_ct_q, q_mat[None] @ k_ct_d @ q_mat.T[None], atol=1e-5, rtol=1e-7)

    # Verify live v2-eigenvector tangents stay O(3)-equivariant even when pos_ref is stale rest geometry
    rod_k_stale = torch.zeros_like(rod_k)
    w_stale, k_ct_stale, _, _, _, _, _ = build_exact_coupled_surrogate(
        h6_q, k_rest_tr, m_diag.double(), topo, topo.clique_r0_axes, pos_ref=x_d, pinned=pinned, rod_k_out=rod_k_stale,
    )
    assert torch.allclose(rod_k_stale, rod_k_q, atol=1e-6, rtol=1e-9)
    assert torch.allclose(w_stale, w_q, atol=1e-6, rtol=1e-9)
    assert torch.allclose(k_ct_stale, k_ct_q, atol=1e-5, rtol=1e-7)

    # Extreme stretch/bend anisotropy (l2/l0 = 400 > rod_aniso_max=80, e.g. slender cantilever whip)
    # must cleanly fall back to 1-hop SA-AMG (rod_k == 0)
    h33_whip = m_diag.double()[:, None, None] * torch.eye(3, dtype=torch.float64, device=dev)[None]
    for i in range(19):
        de = x_d[i + 1] - x_d[i]
        eh = de / de.norm().clamp_min(1e-12)
        ks = 1.2e7 * (eh[:, None] * eh[None, :])
        h33_whip[i] += ks
        h33_whip[i + 1] += ks
    for v in range(1, 19):
        kb3 = 1.0e4 * torch.eye(3, dtype=torch.float64, device=dev)
        h33_whip[v - 1] += kb3
        h33_whip[v] += 4.0 * kb3
        h33_whip[v + 1] += kb3
    h6_whip = _pack_sym3x3(h33_whip).float()
    k_rest_whip = ((h6_whip[:, 0] + h6_whip[:, 1] + h6_whip[:, 2]).double() / 3.0 - m_diag.double()).clamp_min(1e-6)
    rod_k_whip = torch.ones_like(rod_k)
    build_exact_coupled_surrogate(
        h6_whip, k_rest_whip, m_diag, topo, topo.clique_r0_axes, pos_ref=x, pinned=pinned, rod_k_out=rod_k_whip,
    )
    assert float(rod_k_whip.abs().max().item()) == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for fused rod parity test")
def test_rod_biharmonic_fused_parity_and_cuda_graph():
    """Verify exact eager vs FusedMultigridV2Engine parity and CUDA-graph capture on 1D biharmonic rods."""
    from nedo.nn.fused.v2 import FusedMultigridV2Engine

    dev = torch.device("cuda", 0)
    torch.manual_seed(23)
    graph, x_rest, h6, m_diag, pinned = _make_curved_rod_case(dev, n=20)
    net = MultigridOptimizer(
        width=64, depth=1, coarse_depth=2, hessian_features="diag3x3", krylov_dim=8, sa_amg_precond=True,
    ).to(dev).eval()
    for pass_live in (True, False):
        fused = FusedMultigridV2Engine(net, graph, dev, dtype=torch.float32)
        assert fused._sa_bufs is not None
        assert fused._sa_bufs.has_rod_hinges and fused._sa_bufs.num_rod_hinges == 18
        assert not fused._sa_bufs.use_f32_pcg
        fused._exact_parity_mode = True
        hist_e = net.initial_history(x_rest[None])
        hist_f = net.initial_history(x_rest[None])
        pos = x_rest[None].clone()
        with torch.no_grad():
            for step in range(4):
                g = torch.randn_like(x_rest)[None] * 20.0
                g[:, pinned] = 0.0
                pos_arg = pos if pass_live else None
                u_e, hist_e = net(
                    gradient=g, history=hist_e, pinned=pinned, graph=graph,
                    hessian6=h6, inertia_diag=m_diag, positions=pos_arg,
                )
                u_f, hist_f = fused(
                    gradient=g, history=hist_f, pinned=pinned, graph=graph,
                    hessian6=h6, inertia_diag=m_diag, positions=pos_arg,
                )
                assert torch.allclose(u_e, u_f, atol=1e-4, rtol=1e-3), (
                    f"pass_live={pass_live} step={step} max diff {(u_e - u_f).abs().max().item()}"
                )
                pos = pos + u_e * 0.001
        assert len(fused._auto_graphs) > 0, "Expected FusedMultigridV2Engine to capture a CUDA graph on 1D rod"
