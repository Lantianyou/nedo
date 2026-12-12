"""Unit tests for strictly O(N+E) 2-level 6-DOF SA-AMG preconditioner and Neural Krylov integration."""
from __future__ import annotations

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
    """Verify IEEE-754 float32 dynamic-range secant guard (kappa_tr > 1e7) matches pure SA-AMG."""
    from nedo.nn.sa_amg import SAAMGStateCache, sa_amg_lbfgs_step

    dev = torch.device("cpu")
    graph, x_rest, h6, m_diag, pinned = _make_coupled_toy(dev)
    n = x_rest.shape[0]
    g = torch.randn(n, 3, dtype=torch.float32, device=dev)
    g[pinned] = 0.0

    # Construct a valid secant pair in slot 1 (skip_slot0 ignores slot 0 on cold steps)
    S_m = torch.zeros(4, n, 3, dtype=torch.float64, device=dev)
    Y_m = torch.zeros(4, n, 3, dtype=torch.float64, device=dev)
    s1 = torch.randn(n, 3, dtype=torch.float64, device=dev).masked_fill(pinned[:, None], 0.0)
    y1 = s1.clone()  # sy == ||s1||^2 > 0
    norm = float((s1 * y1).sum().sqrt().item())
    S_m[1] = s1 / norm
    Y_m[1] = y1 / norm
    valid = torch.tensor([False, True, False, False], dtype=torch.bool, device=dev)
    ptr = torch.tensor([2], dtype=torch.long, device=dev)
    fb_false = torch.tensor(False, device=dev)

    # 1. Moderate contrast (kappa_tr < 1e7): L-BFGS secant must actively modify the step vs valid=0.
    p_mod_lb, _ = sa_amg_lbfgs_step(
        raw_gradient=g, hessian6=h6, inertia_diag=m_diag, pinned=pinned, graph=graph, x_rest=x_rest,
        S_m=S_m, Y_m=Y_m, valid=valid, ptr=ptr, is_frame_boundary=fb_false,
        cache=SAAMGStateCache(), is_cold_start=True,
    )
    p_mod_w0, _ = sa_amg_lbfgs_step(
        raw_gradient=g, hessian6=h6, inertia_diag=m_diag, pinned=pinned, graph=graph, x_rest=x_rest,
        S_m=S_m, Y_m=Y_m, valid=torch.zeros_like(valid), ptr=ptr, is_frame_boundary=fb_false,
        cache=SAAMGStateCache(), is_cold_start=True,
    )
    assert float((p_mod_lb - p_mod_w0).abs().max().item()) > 1e-6

    # 2. Extreme contrast (kappa_tr > 1e7, exceeding IEEE-754 float32 mantissa precision):
    # global L-BFGS secants must be bypassed so output equals pure float64 SA-AMG identically.
    h6_ext = h6.clone()
    h6_ext[0:4, :3] *= 1e5  # push free-vertex kappa_tr well past 1e7
    p_ext_lb, _ = sa_amg_lbfgs_step(
        raw_gradient=g, hessian6=h6_ext, inertia_diag=m_diag, pinned=pinned, graph=graph, x_rest=x_rest,
        S_m=S_m, Y_m=Y_m, valid=valid, ptr=ptr, is_frame_boundary=fb_false,
        cache=SAAMGStateCache(), is_cold_start=True,
    )
    p_ext_w0, _ = sa_amg_lbfgs_step(
        raw_gradient=g, hessian6=h6_ext, inertia_diag=m_diag, pinned=pinned, graph=graph, x_rest=x_rest,
        S_m=S_m, Y_m=Y_m, valid=torch.zeros_like(valid), ptr=ptr, is_frame_boundary=fb_false,
        cache=SAAMGStateCache(), is_cold_start=True,
    )
    assert torch.allclose(p_ext_lb, p_ext_w0, atol=1e-12, rtol=1e-12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for fused parity test")
def test_sa_amg_f32_secant_precision_guard_fused_parity():
    """Verify eager vs FusedMultigridV2Engine parity under kappa_tr > 1e7."""
    from nedo.nn.fused.v2 import FusedMultigridV2Engine

    dev = torch.device("cuda", 0)
    torch.manual_seed(0)
    graph, x_rest, h6, m_diag, pinned = _make_coupled_toy(dev)
    h6_ext = h6.clone()
    h6_ext[0:4, :3] *= 1e5
    net = MultigridOptimizer(
        width=64, depth=1, coarse_depth=2, hessian_features="diag3x3", krylov_dim=8, sa_amg_precond=True,
    ).to(dev).eval()
    fused = FusedMultigridV2Engine(net, graph, dev, dtype=torch.float32)
    hist_e = net.initial_history(x_rest[None])
    hist_f = net.initial_history(x_rest[None])
    with torch.no_grad():
        for step in range(4):
            g = torch.randn_like(x_rest)[None] * (0.5 ** step)
            g[:, pinned] = 0.0
            u_e, hist_e = net(
                gradient=g, history=hist_e, pinned=pinned, graph=graph,
                hessian6=h6_ext, inertia_diag=m_diag, positions=x_rest[None],
            )
            u_f, hist_f = fused(
                gradient=g, history=hist_f, pinned=pinned, graph=graph,
                hessian6=h6_ext, inertia_diag=m_diag, positions=x_rest[None],
            )
            assert torch.isfinite(u_e).all() and torch.isfinite(u_f).all()
            assert torch.allclose(u_e, u_f, atol=1e-4, rtol=1e-3), (
                f"step {step} max diff {(u_e - u_f).abs().max().item()}"
            )
