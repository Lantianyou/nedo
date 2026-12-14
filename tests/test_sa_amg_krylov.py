"""Unit tests for strictly O(N+E) 2-level 6-DOF SA-AMG preconditioner."""
from __future__ import annotations

import math

import torch

from nedo.numerics.coarsening import build_graph
from nedo.numerics.sa_amg import (
    ExactCliqueTopology,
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
    graph = build_graph(e_t, n, multigrid=True)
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


def test_rod_biharmonic_topology_spd_and_o3_equivariance(device: torch.device):
    """Verify pure local 1D-rod detection, strict SPD operator, and exact O(3) equivariance (incl. reflections)."""
    dev = device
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
