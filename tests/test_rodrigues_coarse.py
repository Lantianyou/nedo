"""Unit tests for M3a: live-pose exact SO(3) Rodrigues 6-DOF coarse transfer & clique-preserving AMG."""
from __future__ import annotations

import math

import pytest
import torch

from nedo.nn import MultigridMeshGraph, MultigridOptimizer, forward_packed_step, join_multigrid_graphs
from nedo.nn.coarsening import rodrigues_displacement
from nedo.nn.features import packed_multigrid_node_features
from nedo.physics.abd.math import affine_matrices
from nedo.state import History


def _make_abd_simplex(center: tuple[float, float, float] = (0.2, 0.5, -0.1), length: float = 0.3) -> torch.Tensor:
    c = torch.tensor(center, dtype=torch.float32)
    return torch.stack(
        (
            c,
            c + torch.tensor([length, 0.0, 0.0]),
            c + torch.tensor([0.0, length, 0.0]),
            c + torch.tensor([0.0, 0.0, length]),
        ),
        dim=0,
    )


def _k4_edges() -> torch.Tensor:
    pairs = [(i, j) for i in range(4) for j in range(4)]
    return torch.tensor(pairs, dtype=torch.long).T


def test_rodrigues_exact_so3_orthogonality_30_and_90_deg():
    """Large-angle 30 deg & 90 deg Rodrigues updates keep ABD orthogonality error at machine precision."""
    q0 = _make_abd_simplex()
    length = torch.tensor([0.3], dtype=torch.float32)
    graph = MultigridMeshGraph.build(
        _k4_edges(), 4, coarse_levels=1, coarsen_mode="stiffness_clique_amg",
        vertex_stiffness=torch.tensor([1e8, 4e6, 1.2e5, 9e7]),
    )
    assert int(graph.fine_to_coarse.unique().numel()) == 1, "Hinged K_4 rigid body must stay in 1 coarse aggregate"

    r_phys, _, _ = graph.compute_live_lever_arms(q0)
    for deg in (30.0, 90.0, 145.0):
        axis = torch.tensor([1.0, -2.0, 1.5], dtype=torch.float32)
        omega = (axis / axis.norm()) * math.radians(deg)
        dx = rodrigues_displacement(omega.expand(4, 3), r_phys)
        q1 = q0 + dx
        a_mat = affine_matrices(q1, length)
        ortho_err = float((a_mat.transpose(1, 2) @ a_mat - torch.eye(3)).norm())
        det = float(torch.linalg.det(a_mat).item())
        assert ortho_err < 2e-6, f"Expected machine-precision ortho at {deg} deg, got {ortho_err}"
        assert abs(det - 1.0) < 1e-6


def test_rodrigues_offcenter_hinge_and_free_com_translation():
    """Off-center hinge rotation + free CoM translation produce zero strain and exact pivot invariance."""
    q0 = _make_abd_simplex(center=(0.16, 0.80, 0.0), length=0.32)
    length = torch.tensor([0.32], dtype=torch.float32)
    c_k = q0.mean(dim=0)
    r_phys = q0 - c_k
    hinge = torch.tensor([0.0, 0.80, 0.0], dtype=torch.float32)
    omega = torch.tensor([0.0, 0.0, math.radians(60.0)], dtype=torch.float32)

    # Pure translation: zero strain & exact CoM shift
    t_free = torch.tensor([0.45, -0.25, 0.12], dtype=torch.float32)
    q_tr = q0 + t_free
    a_tr = affine_matrices(q_tr, length)
    assert float((a_tr.transpose(1, 2) @ a_tr - torch.eye(3)).norm()) < 1e-6
    assert float((q_tr.mean(dim=0) - (c_k + t_free)).norm()) < 1e-6

    # Off-center hinge rotation decomposes exactly into t_c = (R-I)(c_k - hinge) + (R-I)(q - c_k)
    t_hinge = rodrigues_displacement(omega[None], (c_k - hinge)[None])[0]
    q_rot = q0 + t_hinge + rodrigues_displacement(omega.expand(4, 3), r_phys)
    a_rot = affine_matrices(q_rot, length)
    assert float((a_rot.transpose(1, 2) @ a_rot - torch.eye(3)).norm()) < 2e-6
    # Check embedded hinge point in local coordinates stays stationary
    local_hinge = hinge - q0[0]
    hinge_after = q_rot[0] + (a_rot[0] @ local_hinge)
    assert float((hinge_after - hinge).norm()) < 2e-6


def test_stiffness_clique_amg_keeps_hinged_k4_intact_and_isolates_soft_cloth():
    """Hinged K_4 body with 854x intra-body stiffness ratio stays intact while 50-stiff cloth is isolated."""
    # Nodes 0..3: K_4 rigid body with [9.7e7, 4.1e6, 1.14e5, 8.9e7]; nodes 4..11: soft cloth chain (stiff=50)
    edges = [(i, j) for i in range(4) for j in range(4)]
    edges += [(3, 4), (4, 3)]
    for i in range(4, 11):
        edges += [(i, i + 1), (i + 1, i)]
    for i in range(4, 12):
        edges.append((i, i))
    e_t = torch.tensor(edges, dtype=torch.long).T
    st = torch.tensor([9.7e7, 4.1e6, 1.14e5, 8.9e7, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0])
    g = MultigridMeshGraph.build(
        e_t, 12, coarse_levels=2, coarsen_mode="stiffness_clique_amg", vertex_stiffness=st, amg_ratio_threshold=10.0,
    )
    f2c = g.fine_to_coarse
    assert f2c is not None
    assert int(f2c[:4].unique().numel()) == 1, f"K_4 body shattered into {f2c[:4].tolist()}"
    body_c = int(f2c[0].item())
    assert all(int(c) != body_c for c in f2c[4:].tolist()), "Soft cloth leaked into rigid body aggregate"


def test_rodrigues_warm_start_identity_and_packed_parity():
    """Zero-initialized rodrigues_coarse matches parent M1 identically and has exact single-vs-packed parity."""
    torch.manual_seed(0)
    common = dict(
        width=32, depth=1, coarse_depth=2, coarse_levels=2, latent_dim=4,
        hessian_features="diag3x3", coarsen_mode="stiffness_clique_amg", coarse_skip=True,
        interface_features=True, spectral_film=True, secant_momentum=True,
        hessian_frame=True, stiff_msg=True,
    )
    m1 = MultigridOptimizer(**common, rodrigues_coarse=False).eval()
    m3a = MultigridOptimizer(**common, rodrigues_coarse=True).eval()
    missing, unexpected = m3a.load_state_dict(m1.state_dict(), strict=False)
    assert not unexpected
    assert set(missing) == {
        "restrict_torque_proj.weight", "restrict_torque_proj.bias",
        "coarse_rot_head.weight", "coarse_rot_head.bias",
    }

    V = 12
    edges = [(i, j) for i in range(4) for j in range(4)] + [(3, 4), (4, 3)]
    for i in range(4, V - 1):
        edges += [(i, i + 1), (i + 1, i)]
    edges += [(i, i) for i in range(V)]
    e_t = torch.tensor(edges, dtype=torch.long).T
    st = torch.tensor([1e7, 2e6, 2e5, 8e6] + [1e2] * (V - 4))
    g = m3a.build_graph(e_t, V, vertex_stiffness=st)

    pos = torch.randn(1, V, 3)
    grad = torch.randn(1, V, 3)
    h6 = torch.zeros(V, 6)
    h6[:, :3] = st[:, None]
    inert = torch.ones(V) * 10.0
    pinned = torch.zeros(V, dtype=torch.bool)
    pinned[-1] = True

    hist_m1 = m1.initial_history(pos)
    hist_m3a = m3a.initial_history(pos)
    with torch.no_grad():
        u1, _ = m1(gradient=grad, history=hist_m1, pinned=pinned, graph=g, hessian6=h6, inertia_diag=inert)
        u3, _ = m3a(gradient=grad, history=hist_m3a, pinned=pinned, graph=g, hessian6=h6, inertia_diag=inert)
    assert float((u1 - u3).abs().max()) < 1e-6, "Warm-start identity broken!"

    # Activate non-zero Rodrigues weights and verify single vs packed parity
    with torch.no_grad():
        assert m3a.restrict_torque_proj is not None and m3a.coarse_rot_head is not None
        torch.nn.init.normal_(m3a.restrict_torque_proj.weight, std=0.1)
        torch.nn.init.normal_(m3a.coarse_rot_head.weight, std=0.1)
        u_single, h_next = m3a(
            gradient=grad, history=hist_m3a, pinned=pinned, graph=g, hessian6=h6, inertia_diag=inert, positions=pos[0],
        )
        lengths = torch.tensor([V], dtype=torch.long)
        node_ids = torch.zeros(V, dtype=torch.long)
        feats, raw_g = packed_multigrid_node_features(
            gradient=grad[0], history=History(hist_m3a.last_gradient[0], hist_m3a.last_update[0], hist_m3a.log_scale, hist_m3a.latent[0]),
            pinned=pinned, lengths=lengths, node_ids=node_ids, graph=join_multigrid_graphs([g]),
            local_features=True, latent_dim=4, hessian6=h6, inertia_diag=inert,
            hessian_features="diag3x3", interface_features=True, secant_momentum=True, hessian_frame=True,
        )
        u_packed, ls_packed, _ = forward_packed_step(
            m3a, feats, join_multigrid_graphs([g]), hist_m3a.log_scale, lengths, node_ids,
            previous_latent=hist_m3a.latent[0], pinned=pinned, previous_update=hist_m3a.last_update[0],
            raw_gradient=raw_g, positions=pos[0], inertia_diag=inert,
        )
    assert float((u_single[0] - u_packed).abs().max()) < 1e-5
    assert float((h_next.log_scale - ls_packed).abs().max()) < 1e-5
    assert float(u_single[0, -1].abs().max()) == 0.0, "Pinned vertex must stay zero"

    # Verify exact 1000x mass/stiffness scale invariance and log_scale shrinkage
    with torch.no_grad():
        u_scaled, _ = m3a(
            gradient=grad * 1000.0, history=hist_m3a, pinned=pinned, graph=g,
            hessian6=h6 * 1000.0, inertia_diag=inert * 1000.0, positions=pos[0],
        )
        hist_small = History(hist_m3a.last_gradient, hist_m3a.last_update, torch.full_like(hist_m3a.log_scale, -14.0), hist_m3a.latent, positions=hist_m3a.positions)
        u_tiny, _ = m3a(
            gradient=grad, history=hist_small, pinned=pinned, graph=g,
            hessian6=h6, inertia_diag=inert, positions=pos[0],
        )
    assert float((u_single - u_scaled).abs().max()) < 1e-5, "1000x mass/stiffness scale invariance broken!"
    assert float(u_tiny.abs().max()) < 1e-4, f"rigid_dx failed to shrink with log_scale: {u_tiny.abs().max()}"


def test_corotational_lever_arms_exact_so3_without_positions():
    """Hessian eigenvector Kabsch SO(3) recovers exact live lever arms at 71 deg / 135 deg without positions."""
    q0 = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    edges = torch.tensor([[i, j] for i in range(4) for j in range(4) if i != j], dtype=torch.long).t()
    stiff = torch.tensor([1e8, 1e6, 1e6, 1e6])
    g = MultigridMeshGraph.build(edges, 4, coarsen_mode="stiffness_clique_amg", vertex_stiffness=stiff)
    assert g.coarse is not None and (len(g.coarse.row_ptr) - 1) == 1

    def abd_h6(pts: torch.Tensor) -> torch.Tensor:
        h6 = torch.zeros(4, 6)
        # q_0 has large isotropic hinge stiffness; q_1..q_3 have c*(I + a_k a_k^T) + alpha*I
        h6[0, :3] = 1e8
        for k in (1, 2, 3):
            a = pts[k] - pts[0]
            a = a / a.norm()
            mat = 1e6 * (torch.eye(3) + torch.outer(a, a)) + (5e7 if k == 1 else 0.0) * torch.eye(3)
            h6[k] = torch.tensor([mat[0, 0], mat[1, 1], mat[2, 2], mat[0, 1], mat[0, 2], mat[1, 2]])
        return h6

    _, _, _, e_init, e_prev, e_val = g.compute_corotational_lever_arms(q0, abd_h6(q0), None, None, None)
    # Step smoothly in 30 deg increments up to 120 deg (exact sign continuity)
    pts = q0.clone()
    d_omega = torch.tensor([0.3, -0.35, 0.25]).expand(4, 3)
    for _ in range(4):
        c = pts.mean(dim=0, keepdim=True)
        pts = pts + rodrigues_displacement(d_omega, pts - c)
        r_rec, _, _, e_init, e_prev, e_val = g.compute_corotational_lever_arms(q0, abd_h6(pts), e_init, e_prev, e_val)
        r_true, _, _ = g.compute_live_lever_arms(pts)
        assert float((r_rec - r_true).abs().max()) < 1e-4, f"Co-rotational lever arm error: {(r_rec - r_true).abs().max()}"


def test_monotone_guard_backtracks_overshoot_without_throttling_rigid():
    """M3b guard backtracks exact full-system trapezoidal energy increases and leaves descent untouched."""
    net = MultigridOptimizer(
        width=16, depth=1, coarse_depth=1, coarse_levels=1, latent_dim=4,
        hessian_features="diag3x3", coarsen_mode="stiffness_clique_amg", coarse_skip=True,
        interface_features=True, spectral_film=True, secant_momentum=True,
        hessian_frame=True, stiff_msg=True, rodrigues_coarse=True, monotone_guard=True,
    ).eval()
    V = 4
    pinned = torch.zeros(V, dtype=torch.bool)
    u_big = torch.zeros(1, V, 3)
    u_big[0, :, 0] = -1e-2

    # 1. Overshoot: prev step s = -1e-2 flipped g from +10 to -90 (overshot 10x!)
    g_prev = torch.zeros(1, V, 3)
    g_prev[0, :, 0] = 10.0
    g_cur = torch.zeros(1, V, 3)
    g_cur[0, :, 0] = -90.0
    hist = History(last_gradient=g_prev, last_update=u_big, log_scale=torch.zeros(1, 1, 3))
    u_bt, did_bt = net._apply_secant_backtrack_single(torch.zeros_like(u_big), g_cur, hist, pinned)
    assert did_bt, "Expected posterior secant backtrack to trigger on 10x overshoot"
    # Exact alpha* = -gp_s / sy = 0.1 -> x_new = x_cur + (0.1 - 1.0) * (-1e-2) = x_prev - 1e-3 (exact min!)
    assert abs(float(u_bt[0, 0, 0]) - (+9e-3)) < 1e-6, f"Expected exact +9e-3 backtrack, got {u_bt[0, 0, 0]}"

    # 2. Valid rigid descent (small full-system gradient decrease): must NEVER trigger
    g_desc = torch.zeros(1, V, 3)
    g_desc[0, :, 0] = 8.0
    u_ok, did_bt2 = net._apply_secant_backtrack_single(u_big, g_desc, hist, pinned)
    assert not bool(did_bt2), "Valid descent must never trigger backtrack"
    assert float((u_ok - u_big).abs().max()) == 0.0


def test_conserve_momentum_and_coarse_local_scale_single_packed_parity():
    """Exact Newton's 3rd Law free-axis projection zeroes unforced x/z drift while rejecting world joints."""
    V = 4
    pinned = torch.zeros(V, dtype=torch.bool)
    inert = torch.tensor([2.0, 3.0, 5.0, 10.0])
    # Internal balanced x/z forces (sum=0) + net downward gravity on y (sum != 0)
    g = torch.tensor([[[1.0, -2.0, -3.0], [-1.0, -3.0, 3.0], [2.0, -5.0, 1.0], [-2.0, -10.0, -1.0]]])
    s_prev = torch.tensor([[[0.01, 0.01, 0.01], [0.01, 0.01, 0.01], [0.01, 0.01, 0.01], [0.01, 0.01, 0.01]]])
    # Free axes x, z satisfy |dG| <= sum(I |s_prev|); gravity axis y has net force g_sum != 0
    g_prev = g.clone()
    g_prev[0, :, 0] -= inert * s_prev[0, :, 0]
    g_prev[0, :, 2] -= inert * s_prev[0, :, 2]
    hist_free = History(last_gradient=g_prev, last_update=s_prev, log_scale=torch.zeros(1, 1, 3))
    u = torch.tensor([[[0.05, 0.01, -0.02], [0.04, 0.02, -0.03], [0.06, 0.01, -0.01], [0.03, 0.03, -0.04]]])
    u_s, ext_free = MultigridOptimizer._apply_momentum_conservation_single(u, g, inert, pinned, hist_free)
    lengths = torch.tensor([V], dtype=torch.long)
    node_ids = torch.zeros(V, dtype=torch.long)
    u_p = MultigridOptimizer._apply_momentum_conservation_packed(
        u[0], g[0], inert, pinned, lengths, node_ids, g_prev[0], s_prev[0],
    )
    assert float((u_s[0] - u_p).abs().max()) < 1e-6, "Single vs packed momentum conservation mismatch"
    # Net momentum along unforced x and z must be 0; gravity axis y must be untouched
    mom = (inert[:, None] * u_s[0]).sum(dim=0)
    assert abs(float(mom[0])) < 1e-6 and abs(float(mom[2])) < 1e-6, f"Unforced momentum leaked: {mom}"
    assert float((u_s[0, :, 1] - u[0, :, 1]).abs().max()) < 1e-6, "Forced gravity axis y must remain untouched"
    assert ext_free is not None and not bool(ext_free[0]) and not bool(ext_free[2])

    # Transient 3x impact (< 5x threshold) must NOT permanently latch the axis
    g_prev_imp = g.clone()
    g_prev_imp[0, 0, :] -= 3.0 * (inert * s_prev[0, :, 0]).sum()
    hist_imp = History(last_gradient=g_prev_imp, last_update=s_prev, log_scale=torch.zeros(1, 1, 3))
    _, ext_imp = MultigridOptimizer._apply_momentum_conservation_single(u, g, inert, pinned, hist_imp)
    assert ext_imp is not None and not bool(ext_imp.any()), "Transient 3x impact must not permanently latch"

    # World-jointed ABD scene (no pins, yet external joint makes |dG| = 100x dP_abs): must NOT trigger,
    # and the persistent ext_force_seen latch must block even a later calm step!
    g_prev_wj = g.clone()
    g_prev_wj[0, 0, :] -= 100.0 * (inert * s_prev[0, :, 0]).sum()
    hist_wj = History(last_gradient=g_prev_wj, last_update=s_prev, log_scale=torch.zeros(1, 1, 3))
    u_wj, ext_wj = MultigridOptimizer._apply_momentum_conservation_single(u, g, inert, pinned, hist_wj)
    assert float((u_wj - u).abs().max()) == 0.0, "World-jointed scene must never trigger free-axis projection"
    assert ext_wj is not None and bool(ext_wj.all()), "Persistent ext_force_seen latch must mark all forced axes"
    hist_calm_after_wj = History(
        last_gradient=g_prev, last_update=s_prev, log_scale=torch.zeros(1, 1, 3), ext_force_seen=ext_wj,
    )
    u_after, _ = MultigridOptimizer._apply_momentum_conservation_single(u, g, inert, pinned, hist_calm_after_wj)
    assert float((u_after - u).abs().max()) == 0.0, "Latched world-jointed scene must stay blocked on later steps"


def test_geom_features_single_packed_parity_and_zero_init():
    """geom_features=True preserves exact zero-init identity and single-vs-packed numerical parity."""
    torch.manual_seed(7)
    base = MultigridOptimizer(
        width=16, depth=1, coarse_depth=1, coarse_levels=1, latent_dim=4,
        hessian_features="diag3x3", coarsen_mode="stiffness_clique_amg", coarse_skip=True,
        interface_features=True, spectral_film=True, secant_momentum=True,
        hessian_frame=True, stiff_msg=True, rodrigues_coarse=True,
    ).eval()
    geo = MultigridOptimizer(
        width=16, depth=1, coarse_depth=1, coarse_levels=1, latent_dim=4,
        hessian_features="diag3x3", coarsen_mode="stiffness_clique_amg", coarse_skip=True,
        interface_features=True, spectral_film=True, secant_momentum=True,
        hessian_frame=True, stiff_msg=True, rodrigues_coarse=True, geom_features=True,
    ).eval()
    geo.load_state_dict(base.state_dict(), strict=False)
    pos = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]])
    edges = torch.tensor([[i, j] for i in range(4) for j in range(4) if i != j], dtype=torch.long).t()
    stiff = torch.tensor([1e8, 1e6, 1e6, 1e6])
    g = MultigridMeshGraph.build(edges, 4, coarsen_mode="stiffness_clique_amg", vertex_stiffness=stiff)
    pinned = torch.zeros(4, dtype=torch.bool)
    grad = torch.randn(1, 4, 3)
    h6 = torch.tensor([[1e8, 1e8, 1e8, 0, 0, 0], [1e6, 1e6, 1e6, 0, 0, 0], [1e6, 1e6, 1e6, 0, 0, 0], [1e6, 1e6, 1e6, 0, 0, 0]])
    inert = torch.ones(4) * 100.0
    hist = base.initial_history(pos)
    with torch.no_grad():
        u_base, _ = base(gradient=grad, history=hist, pinned=pinned, graph=g, hessian6=h6, inertia_diag=inert, positions=pos[0])
        u_geo0, _ = geo(gradient=grad, history=hist, pinned=pinned, graph=g, hessian6=h6, inertia_diag=inert, positions=pos[0])
        assert float((u_base - u_geo0).abs().max()) < 1e-6, "Zero-init geom_features must match base identically"
        assert geo.geom_enc_proj is not None and geo.geom_post_proj is not None
        torch.nn.init.normal_(geo.geom_enc_proj.weight, std=0.2)
        torch.nn.init.normal_(geo.geom_post_proj.weight, std=0.2)
        u_s, _ = geo(gradient=grad, history=hist, pinned=pinned, graph=g, hessian6=h6, inertia_diag=inert, positions=pos[0])
        lengths = torch.tensor([4], dtype=torch.long)
        node_ids = torch.zeros(4, dtype=torch.long)
        hist_p = History(hist.last_gradient[0], hist.last_update[0], hist.log_scale, hist.latent[0])
        feats, raw_g = packed_multigrid_node_features(
            gradient=grad[0], history=hist_p, pinned=pinned, lengths=lengths, node_ids=node_ids,
            graph=g, local_features=True, latent_dim=4, hessian6=h6, inertia_diag=inert,
            hessian_features="diag3x3", interface_features=True, secant_momentum=True, hessian_frame=True,
        )
        u_p, _, _ = forward_packed_step(
            geo, feats, join_multigrid_graphs([g]), hist.log_scale, lengths, node_ids,
            previous_latent=hist.latent[0], pinned=pinned, previous_update=hist.last_update[0],
            raw_gradient=raw_g, positions=pos[0], inertia_diag=inert,
        )
        assert float((u_s[0] - u_p).abs().max()) < 1e-5, "geom_features single vs packed mismatch"


def test_jacobi_smoother_and_zero_dir_bias_parity() -> None:
    """Bounded damped Jacobi smoother + zero_dir_bias match between forward() and forward_packed()."""
    from nedo.nn import forward_packed_step, join_multigrid_graphs, packed_multigrid_node_features
    from nedo.nn.multigrid import MultigridOptimizer
    from nedo.state import History

    torch.manual_seed(11)
    net = MultigridOptimizer(
        width=16, depth=1, coarse_depth=1, coarse_levels=1, latent_dim=4,
        hessian_features="diag3x3", coarsen_mode="stiffness_clique_amg", coarse_skip=True,
        interface_features=True, spectral_film=True, secant_momentum=True,
        hessian_frame=True, stiff_msg=True, rodrigues_coarse=True,
        monotone_guard=True, conserve_momentum=True, jacobi_smoother=True, zero_dir_bias=True,
    ).eval()
    assert net.jacobi_head is not None
    # Verify zero_dir_bias makes output invariant to vector readout biases
    pos = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]])
    edges = torch.tensor([[i, j] for i in range(4) for j in range(4) if i != j], dtype=torch.long).t()
    stiff = torch.tensor([1e8, 1e6, 1e6, 1e6])
    g = MultigridMeshGraph.build(edges, 4, coarsen_mode="stiffness_clique_amg", vertex_stiffness=stiff)
    pinned = torch.tensor([True, False, False, False])
    grad = torch.randn(1, 4, 3) * 100.0
    h6 = torch.tensor([[1e8, 1e8, 1e8, 0, 0, 0], [1e6, 1e6, 1e6, 0, 0, 0], [1e6, 1e6, 1e6, 0, 0, 0], [1e6, 1e6, 1e6, 0, 0, 0]])
    inert = torch.ones(4) * 100.0
    hist = net.initial_history(pos)
    with torch.no_grad():
        u1, _ = net(gradient=grad, history=hist, pinned=pinned, graph=g, hessian6=h6, inertia_diag=inert, positions=pos[0])
        assert float(u1[0, 0].abs().max()) == 0.0, "Pinned vertex must remain strictly zero"
        net.direction_head[-1].bias[:3].fill_(5.0)
        assert net.coarse_update_head is not None and net.coarse_rot_head is not None
        net.coarse_update_head.bias.fill_(-3.0)
        net.coarse_rot_head.bias[:6].fill_(2.0)
        u2, ls2 = net(gradient=grad, history=hist, pinned=pinned, graph=g, hessian6=h6, inertia_diag=inert, positions=pos[0])
        assert float((u1 - u2).abs().max()) < 1e-6, "zero_dir_bias must eliminate vector readout bias sensitivity"

        # Single vs packed parity including jacobi_smoother + damped_ls
        lengths = torch.tensor([4], dtype=torch.long)
        node_ids = torch.zeros(4, dtype=torch.long)
        hist_p = History(hist.last_gradient[0], hist.last_update[0], hist.log_scale, hist.latent[0])
        feats, raw_g = packed_multigrid_node_features(
            gradient=grad[0], history=hist_p, pinned=pinned, lengths=lengths, node_ids=node_ids,
            graph=g, local_features=True, latent_dim=4, hessian6=h6, inertia_diag=inert,
            hessian_features="diag3x3", interface_features=True, secant_momentum=True, hessian_frame=True,
        )
        u_p, ls_p, _ = forward_packed_step(
            net, feats, join_multigrid_graphs([g]), hist.log_scale, lengths, node_ids,
            previous_latent=hist.latent[0], pinned=pinned, previous_update=hist.last_update[0],
            raw_gradient=raw_g, positions=pos[0], hessian6=h6, inertia_diag=inert,
            previous_gradient=hist.last_gradient[0],
        )
        assert float((u2[0] - u_p).abs().max()) < 1e-5, "jacobi_smoother single vs packed mismatch"
        assert float((ls2.log_scale - ls_p).abs().max()) < 1e-5, "log_scale single vs packed mismatch"


@pytest.mark.cpu
def test_multiaxis_n3l_latch() -> None:
    """Bilateral multi-axis world constraints latch permanently; 1-axis ground contact does not."""
    from nedo.nn.multigrid import MultigridOptimizer
    from nedo.state import History

    pinned = torch.zeros(4, dtype=torch.bool)
    inert = torch.ones(4) * 10.0
    s_prev = torch.ones(1, 4, 3) * 0.01
    g_prev = torch.zeros(1, 4, 3)
    hist = History(g_prev, s_prev, torch.zeros(1, 1, 3), None)
    u = torch.zeros(1, 4, 3)
    # 1-axis ground impact on y only: dG_y >> 5*dP_abs_y, x & z free -> must NOT latch
    g_ground = torch.zeros(1, 4, 3)
    g_ground[0, :, 1] = 100.0
    _, ext1 = MultigridOptimizer._apply_momentum_conservation_single(u, g_ground, inert, pinned, hist)
    assert ext1 is not None and not bool(ext1.any()), f"1-axis ground force must not latch: {ext1}"
    # 3-axis world ball joint: all 3 axes exceed 5*dP_abs -> must latch all 3 axes
    g_joint = torch.ones(1, 4, 3) * 100.0
    _, ext3 = MultigridOptimizer._apply_momentum_conservation_single(u, g_joint, inert, pinned, hist)
    assert ext3 is not None and bool(ext3.all()), f"3-axis world joint must latch: {ext3}"


@pytest.mark.cpu
def test_n3l_latch_rejects_tiny_noise_and_preserves_free_axis_conservation() -> None:
    """Tiny ~1e-5 noise when dP_abs is slightly above 1e-6 must never latch or break free-axis conservation."""
    pinned = torch.zeros(4, dtype=torch.bool)
    inert = torch.tensor([2.0, 3.0, 5.0, 10.0])  # inert_sum = 20.0
    u_zero = torch.zeros(1, 4, 3)

    # (a1) Multi-axis ~1e-5 noise on all 3 axes with dP_abs = 2e-6 (slightly above 1e-6):
    # dG = 2e-5 > 5 * dP_abs = 1e-5, yet far below the real-force noise floor -> must NOT latch.
    s_tiny = torch.full((1, 4, 3), 1e-7)  # dP_abs = 20.0 * 1e-7 = 2e-6
    g_prev_tiny = torch.zeros(1, 4, 3)
    g_noisy_all = torch.zeros(1, 4, 3)
    g_noisy_all[0, 0, :] = 2e-5  # dG = [2e-5, 2e-5, 2e-5]
    hist_tiny = History(g_prev_tiny, s_tiny, torch.zeros(1, 1, 3), None)
    _, ext_tiny_all = MultigridOptimizer._apply_momentum_conservation_single(
        u_zero, g_noisy_all, inert, pinned, hist_tiny,
    )
    assert ext_tiny_all is not None and not bool(ext_tiny_all.any()), (
        f"Tiny ~1e-5 multi-axis noise must not latch ext_force_seen: {ext_tiny_all}"
    )

    # (a2) Bilateral contact pinch regime: real strong external plate force on y combined with
    # tiny ~1e-5 edge/body-advance noise on unforced x & z (dP_abs slightly above 1e-6) -> must NOT latch.
    s_pinch = torch.tensor([[[1e-7, 1e-2, 1e-7]]] * 4).transpose(0, 1)  # (1, 4, 3): dP_abs = [2e-6, 0.2, 2e-6]
    g_pinch_prev = torch.zeros(1, 4, 3)
    g_pinch = torch.zeros(1, 4, 3)
    g_pinch[0, 0, 0] = 2e-5
    g_pinch[0, 0, 1] = 50.0  # strong bilateral plate contact on y
    g_pinch[0, 0, 2] = 2e-5
    hist_pinch = History(g_pinch_prev, s_pinch, torch.zeros(1, 1, 3), None, ext_force_seen=ext_tiny_all)
    _, ext_after_pinch = MultigridOptimizer._apply_momentum_conservation_single(
        u_zero, g_pinch, inert, pinned, hist_pinch,
    )
    assert ext_after_pinch is not None and not bool(ext_after_pinch.any()), (
        f"Bilateral y contact + tiny lateral x/z noise must not latch ext_force_seen: {ext_after_pinch}"
    )

    # (d) Subsequent intra-frame step carrying ext_force_seen after tiny noise must still zero
    # lateral (x, z) drift via free-axis linear momentum conservation while leaving forced y untouched.
    g_calm = torch.tensor([[[1.0, -2.0, -3.0], [-1.0, -3.0, 3.0], [2.0, -5.0, 1.0], [-2.0, -10.0, -1.0]]])
    s_calm = torch.full((1, 4, 3), 0.01)
    g_calm_prev = g_calm.clone()
    g_calm_prev[0, :, 0] -= inert * s_calm[0, :, 0]
    g_calm_prev[0, :, 2] -= inert * s_calm[0, :, 2]
    hist_after_noise = History(
        g_calm_prev, s_calm, torch.zeros(1, 1, 3), None, ext_force_seen=ext_after_pinch,
    )
    u_drift = torch.tensor([[[0.05, 0.01, -0.02], [0.04, 0.02, -0.03], [0.06, 0.01, -0.01], [0.03, 0.03, -0.04]]])
    u_proj, ext_post = MultigridOptimizer._apply_momentum_conservation_single(
        u_drift, g_calm, inert, pinned, hist_after_noise,
    )
    assert ext_post is not None and not bool(ext_post.any()), f"Calm step must remain unlatched: {ext_post}"
    mom = (inert[:, None] * u_proj[0]).sum(dim=0)
    assert abs(float(mom[0])) < 1e-6 and abs(float(mom[2])) < 1e-6, (
        f"Free-axis momentum conservation failed to zero lateral drift after tiny noise: {mom}"
    )
    assert float((u_proj[0, :, 1] - u_drift[0, :, 1]).abs().max()) < 1e-6, (
        "Forced y-axis must remain untouched"
    )


@pytest.mark.cpu
def test_n3l_latch_world_joint_persistence_and_frame_boundary_gating() -> None:
    """Real multi-axis world joints latch persistently; is_frame_boundary=True prevents false latching."""
    pinned = torch.zeros(4, dtype=torch.bool)
    inert = torch.tensor([2.0, 3.0, 5.0, 10.0])  # inert_sum = 20.0
    g_calm = torch.tensor([[[1.0, -2.0, -3.0], [-1.0, -3.0, 3.0], [2.0, -5.0, 1.0], [-2.0, -10.0, -1.0]]])
    s_prev = torch.full((1, 4, 3), 0.01)  # dP_abs = [0.2, 0.2, 0.2]
    u_drift = torch.tensor([[[0.05, 0.01, -0.02], [0.04, 0.02, -0.03], [0.06, 0.01, -0.01], [0.03, 0.03, -0.04]]])

    # (c) Frame-boundary gating: even a huge multi-axis gradient jump across a frame boundary
    # must NOT latch ext_force_seen (tested for both Python bool True and 0-d Tensor True).
    g_jump_prev = g_calm.clone()
    g_jump_prev[0, 0, :] -= 100.0 * (inert * s_prev[0, :, 0]).sum()  # dG = [20.0, 20.0, 20.0]
    hist_fb = History(g_jump_prev, s_prev, torch.zeros(1, 1, 3), None)
    for fb_val in (True, torch.tensor(True)):
        u_fb, ext_fb = MultigridOptimizer._apply_momentum_conservation_single(
            u_drift, g_calm, inert, pinned, hist_fb, is_frame_boundary=fb_val,
        )
        assert ext_fb is not None and ext_fb.dtype == torch.bool and not bool(ext_fb.any()), (
            f"is_frame_boundary={fb_val!r} must prevent false latching: {ext_fb}"
        )
        assert float((u_fb - u_drift).abs().max()) == 0.0, (
            f"is_frame_boundary={fb_val!r} must not apply momentum projection on boundary step"
        )

    # (b) Real multi-axis bilateral world-joint force on an intra-frame step (is_frame_boundary=False)
    # latches persistently and continues blocking free-axis projection on later calm steps.
    u_wj, ext_wj = MultigridOptimizer._apply_momentum_conservation_single(
        u_drift, g_calm, inert, pinned, hist_fb, is_frame_boundary=torch.tensor(False),
    )
    assert ext_wj is not None and bool(ext_wj.all()), f"Real 3-axis world joint must latch: {ext_wj}"
    assert float((u_wj - u_drift).abs().max()) == 0.0

    # Later calm step with latched ext_force_seen must stay latched and skip projection.
    g_calm_prev = g_calm.clone()
    g_calm_prev[0, :, 0] -= inert * s_prev[0, :, 0]
    g_calm_prev[0, :, 2] -= inert * s_prev[0, :, 2]
    hist_after_wj = History(g_calm_prev, s_prev, torch.zeros(1, 1, 3), None, ext_force_seen=ext_wj)
    u_after_wj, ext_after_wj = MultigridOptimizer._apply_momentum_conservation_single(
        u_drift, g_calm, inert, pinned, hist_after_wj, is_frame_boundary=torch.tensor(False),
    )
    assert ext_after_wj is not None and bool(ext_after_wj.all()), "World-joint latch must persist across calm steps"
    assert float((u_after_wj - u_drift).abs().max()) == 0.0, "Latched axes must remain blocked from projection"

    # Real 2-axis world constraint (x & y latched, z free) on a small step (dP_abs=5e-5, dG=0.1)
    # still latches only x & y persistently while keeping z free.
    s_small = torch.full((1, 4, 3), 2.5e-6)  # dP_abs = 20.0 * 2.5e-6 = 5e-5
    g_2ax_prev = torch.zeros(1, 4, 3)
    g_2ax = torch.zeros(1, 4, 3)
    g_2ax[0, 0, 0] = 0.1
    g_2ax[0, 0, 1] = 0.1
    hist_2ax = History(g_2ax_prev, s_small, torch.zeros(1, 1, 3), None)
    _, ext_2ax = MultigridOptimizer._apply_momentum_conservation_single(
        u_drift, g_2ax, inert, pinned, hist_2ax,
    )
    assert ext_2ax is not None and bool(ext_2ax[0]) and bool(ext_2ax[1]) and not bool(ext_2ax[2]), (
        f"2-axis world joint must latch x & y while leaving z free: {ext_2ax}"
    )


def test_jacobi_eigh_small_parity() -> None:
    """Parallel cyclic Jacobi eigensolver matches torch.linalg.eigh on indefinite m=16 & odd m=7 matrices."""
    from nedo.nn.multigrid import _jacobi_eigh_small

    torch.manual_seed(123)
    for m in (7, 16):
        M = torch.randn(m, m, dtype=torch.float64)
        A = 0.5 * (M + M.T)
        # Make strongly indefinite & ill-conditioned
        A[0, 0] += 1e4
        A[-1, -1] -= 1e3
        ev_ref, V_ref = torch.linalg.eigh(A)
        ev_j, V_j = _jacobi_eigh_small(A, sweeps=6)
        ev_j_sorted, _ = torch.sort(ev_j)
        assert float((ev_j_sorted - ev_ref).abs().max()) < 1e-8 * float(ev_ref.abs().max()), "Eigenvalue mismatch"
        recon = (V_j * ev_j[None, :]) @ V_j.T
        assert float((recon - A).abs().max()) < 1e-7 * float(A.abs().max()), "Eigenvector reconstruction mismatch"
        ortho = V_j.T @ V_j - torch.eye(m, dtype=torch.float64)
        assert float(ortho.abs().max()) < 1e-10, "Eigenvectors not orthonormal"


def test_krylov_subspace_quadratic_convergence_and_frame_reset() -> None:
    """Built-in krylov_dim=16 solves ill-conditioned quadratic, respects pins, and resets on frame jumps."""
    from nedo.nn.multigrid import MultigridOptimizer

    torch.manual_seed(17)
    V = 5
    edges = torch.tensor([[i, i + 1] for i in range(V - 1)] + [[i + 1, i] for i in range(V - 1)], dtype=torch.long).t()
    stiff = torch.tensor([1e6, 1e6, 1e6, 1e2, 1e2])
    g = MultigridMeshGraph.build(edges, V, coarsen_mode="stiffness_amg", vertex_stiffness=stiff)
    net = MultigridOptimizer(
        width=16, depth=1, coarse_depth=1, coarse_levels=1, latent_dim=4,
        hessian_features="diag3x3", coarsen_mode="stiffness_amg", coarse_skip=True,
        stiff_msg=True, krylov_dim=16,
    ).eval()
    # Non-zero small weights so network produces non-zero diverse directions
    with torch.no_grad():
        torch.nn.init.normal_(net.direction_head[-1].weight, std=0.1)
    # Build an SPD quadratic H with condition number ~1e5 on free vertices 1..4 (12 free DOF <= krylov_dim=16)
    R = torch.randn(3 * V, 3 * V, dtype=torch.float64)
    Q, _ = torch.linalg.qr(R)
    eigs = torch.logspace(0.0, 5.0, 3 * V, dtype=torch.float64)
    H = (Q * eigs[None, :]) @ Q.T
    h6 = torch.zeros(V, 6)
    for i in range(V):
        blk = H[3 * i:3 * i + 3, 3 * i:3 * i + 3].float()
        h6[i] = torch.tensor([blk[0, 0], blk[1, 1], blk[2, 2], blk[0, 1], blk[0, 2], blk[1, 2]])
    pinned = torch.zeros(V, dtype=torch.bool)
    pinned[0] = True
    inert = torch.ones(V) * 10.0
    x_star = torch.randn(V, 3, dtype=torch.float64) * 0.02
    x_star[0] = 0.0
    x = torch.zeros(V, 3, dtype=torch.float64)
    hist = net.initial_history(x.float()[None])
    g0_norm = None
    with torch.no_grad():
        for k in range(22):
            grad_k = (H @ (x - x_star).reshape(-1)).reshape(V, 3).float()
            grad_k[0] = 0.0
            if k == 0:
                g0_norm = float(grad_k.norm())
            upd, hist = net(
                gradient=grad_k[None], history=hist, pinned=pinned, graph=g,
                hessian6=h6, inertia_diag=inert, positions=x.float(),
            )
            assert float(upd[0, 0].abs().max()) == 0.0, "Pinned vertex must stay strictly zero"
            x = x + upd[0].double()
        g_end = (H @ (x - x_star).reshape(-1)).reshape(V, 3).float()
        g_end[0] = 0.0
        assert g0_norm is not None and float(g_end.norm()) < 2e-2 * g0_norm, (
            f"Expected >50x residual drop via Galerkin Krylov, got {float(g_end.norm()):.4e} vs {g0_norm:.4e}"
        )
        assert hist.krylov_valid is not None and int(hist.krylov_valid.sum()) >= 3

        # 1) Frame reset with positions passed: jumping x without matching s_prev resets krylov_valid
        x_jump = x + 0.5
        grad_jump = (H @ (x_jump - x_star).reshape(-1)).reshape(V, 3).float()
        grad_jump[0] = 0.0
        _, hist_after = net(
            gradient=grad_jump[None], history=hist, pinned=pinned, graph=g,
            hessian6=h6, inertia_diag=inert, positions=x_jump.float(),
        )
        assert hist_after.krylov_valid is not None and int(hist_after.krylov_valid.sum()) == 0, (
            "Position jump must reset krylov buffer on frame boundary"
        )

        # 2) Frame reset with positions=None (eval_v2.py path): huge gradient jump resets krylov_valid
        _, hist_nopos = net(
            gradient=(grad_jump * 100.0)[None], history=hist, pinned=pinned, graph=g,
            hessian6=h6, inertia_diag=inert, positions=None,
        )
        assert hist_nopos.krylov_valid is not None and int(hist_nopos.krylov_valid.sum()) == 0, (
            "Zero-positions frame boundary jump must reset krylov buffer"
        )


def test_krylov_cuda_graph_capture() -> None:
    """MultigridOptimizer with krylov_dim=16 captures and replays inside CUDA Graph without cuSOLVER errors."""
    if not torch.cuda.is_available():
        return
    from nedo.nn.multigrid import MultigridOptimizer

    device = torch.device("cuda")
    torch.manual_seed(19)
    V = 8
    edges = torch.tensor([[i, i + 1] for i in range(V - 1)] + [[i + 1, i] for i in range(V - 1)], dtype=torch.long).t()
    stiff = torch.ones(V) * 1e4
    g = MultigridMeshGraph.build(edges.to(device), V, coarsen_mode="stiffness_amg", vertex_stiffness=stiff.to(device))
    net = MultigridOptimizer(
        width=16, depth=1, coarse_depth=1, coarse_levels=1, latent_dim=4,
        hessian_features="diag3x3", coarsen_mode="stiffness_amg", coarse_skip=True,
        stiff_msg=True, krylov_dim=16,
    ).to(device).eval()
    pos = torch.randn(V, 3, device=device)
    grad = torch.randn(1, V, 3, device=device)
    pinned = torch.zeros(V, dtype=torch.bool, device=device)
    h6 = torch.tensor([[1e4, 1e4, 1e4, 0.0, 0.0, 0.0]], device=device).expand(V, 6).contiguous()
    inert = torch.ones(V, device=device) * 10.0
    hist = net.initial_history(pos[None])
    # Warmup
    with torch.no_grad():
        for _ in range(3):
            upd, hist = net(
                gradient=grad, history=hist, pinned=pinned, graph=g,
                hessian6=h6, inertia_diag=inert, positions=pos,
            )
    torch.cuda.synchronize()
    cg = torch.cuda.CUDAGraph()
    with torch.no_grad(), torch.cuda.graph(cg):
        out_u, out_h = net(
            gradient=grad, history=hist, pinned=pinned, graph=g,
            hessian6=h6, inertia_diag=inert, positions=pos,
        )
    cg.replay()
    torch.cuda.synchronize()
    assert bool(torch.isfinite(out_u).all()) and out_h.krylov_s is not None


def test_krylov_pre_residual_and_dmetric_cuda_graph() -> None:
    """Pre-Krylov residual feedback keeps true raw_gradient in History and captures inside CUDA Graph."""
    from nedo.nn.multigrid import MultigridOptimizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(23)
    V = 5
    edges = torch.tensor([[i, i + 1] for i in range(V - 1)] + [[i + 1, i] for i in range(V - 1)], dtype=torch.long).t()
    stiff = torch.tensor([1e6, 1e6, 1e6, 1e2, 1e2])
    g = MultigridMeshGraph.build(edges.to(device), V, coarsen_mode="stiffness_amg", vertex_stiffness=stiff.to(device))
    net = MultigridOptimizer(
        width=16, depth=1, coarse_depth=1, coarse_levels=1, latent_dim=4,
        hessian_features="diag3x3", coarsen_mode="stiffness_amg", coarse_skip=True,
        stiff_msg=True, krylov_dim=16, krylov_pre_residual=True,
    ).to(device).eval()
    with torch.no_grad():
        torch.nn.init.normal_(net.direction_head[-1].weight, std=0.1)
    R = torch.randn(3 * V, 3 * V, dtype=torch.float64)
    Q, _ = torch.linalg.qr(R)
    eigs = torch.logspace(0.0, 5.0, 3 * V, dtype=torch.float64)
    H = ((Q * eigs[None, :]) @ Q.T).to(device)
    h6 = torch.zeros(V, 6, device=device)
    for i in range(V):
        blk = H[3 * i:3 * i + 3, 3 * i:3 * i + 3].float()
        h6[i] = torch.tensor([blk[0, 0], blk[1, 1], blk[2, 2], blk[0, 1], blk[0, 2], blk[1, 2]], device=device)
    pinned = torch.zeros(V, dtype=torch.bool, device=device)
    pinned[0] = True
    inert = torch.ones(V, device=device) * 10.0
    x_star = (torch.randn(V, 3, dtype=torch.float64, device=device) * 0.02)
    x_star[0] = 0.0
    x = torch.zeros(V, 3, dtype=torch.float64, device=device)
    hist = net.initial_history(x.float()[None])
    g0_norm = None
    with torch.no_grad():
        for k in range(22):
            grad_k = (H @ (x - x_star).reshape(-1)).reshape(V, 3).float()
            grad_k[0] = 0.0
            if k == 0:
                g0_norm = float(grad_k.norm())
            upd, hist = net(
                gradient=grad_k[None], history=hist, pinned=pinned, graph=g,
                hessian6=h6, inertia_diag=inert, positions=x.float(),
            )
            assert float(upd[0, 0].abs().max()) == 0.0
            # History must preserve true raw gradient (not g_rem) so next secant y_k = g - g_prev stays exact
            assert float((hist.last_gradient[0] - grad_k).abs().max()) < 1e-6
            x = x + upd[0].double()
        g_end = (H @ (x - x_star).reshape(-1)).reshape(V, 3).float()
        g_end[0] = 0.0
        assert g0_norm is not None and float(g_end.norm()) < 5e-2 * g0_norm
        if device.type == "cuda":
            torch.cuda.synchronize()
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg):
                out_u, _ = net(
                    gradient=g_end[None], history=hist, pinned=pinned, graph=g,
                    hessian6=h6, inertia_diag=inert, positions=x.float(),
                )
            cg.replay()
            torch.cuda.synchronize()
            assert bool(torch.isfinite(out_u).all())


def test_krylov_hnorm_unit_diagonal_and_res_encoder_parity() -> None:
    """H-energy-norm gives unit diagonal H_sub across 1e8 stiffness; krylov_res_encoder is zero-init SO(3)-equivariant."""
    from nedo.nn.multigrid import MultigridOptimizer

    torch.manual_seed(31)
    V = 4
    edges = torch.tensor([[i, j] for i in range(V) for j in range(V) if i != j], dtype=torch.long).t()
    stiff = torch.tensor([1e8, 1e8, 1e2, 1e2])
    g = MultigridMeshGraph.build(edges, V, coarsen_mode="stiffness_clique_amg", vertex_stiffness=stiff)
    h6 = torch.tensor([
        [1e8, 1e8, 1e8, 0.0, 0.0, 0.0],
        [1e8, 1e8, 1e8, 0.0, 0.0, 0.0],
        [1e2, 1e2, 1e2, 0.0, 0.0, 0.0],
        [1e2, 1e2, 1e2, 0.0, 0.0, 0.0],
    ])
    pinned = torch.tensor([False, False, False, False])
    inert = torch.ones(V) * 10.0
    pos = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]])

    base = MultigridOptimizer(
        width=16, depth=1, coarse_depth=1, coarse_levels=1, latent_dim=4,
        hessian_features="diag3x3", coarsen_mode="stiffness_clique_amg", coarse_skip=True,
        interface_features=True, spectral_film=True, secant_momentum=True,
        hessian_frame=True, stiff_msg=True, rodrigues_coarse=True, geom_features=True,
        zero_dir_bias=True, krylov_dim=8, krylov_res_encoder=False,
    ).eval()
    renc = MultigridOptimizer(
        width=16, depth=1, coarse_depth=1, coarse_levels=1, latent_dim=4,
        hessian_features="diag3x3", coarsen_mode="stiffness_clique_amg", coarse_skip=True,
        interface_features=True, spectral_film=True, secant_momentum=True,
        hessian_frame=True, stiff_msg=True, rodrigues_coarse=True, geom_features=True,
        zero_dir_bias=True, krylov_dim=8, krylov_res_encoder=True,
    ).eval()
    with torch.no_grad():
        torch.nn.init.normal_(base.direction_head[-1].weight, std=0.1)
    renc.load_state_dict(base.state_dict(), strict=False)

    # 1. Exact step-0 warm-start identity (zero-init krylov_res_enc_proj / krylov_res_torque_proj)
    grad = torch.randn(1, V, 3) * 10.0
    h0 = base.initial_history(pos)
    with torch.no_grad():
        u_b, h_b = base(gradient=grad, history=h0, pinned=pinned, graph=g, hessian6=h6, inertia_diag=inert, positions=pos[0])
        u_r, h_r = renc(gradient=grad, history=h0, pinned=pinned, graph=g, hessian6=h6, inertia_diag=inert, positions=pos[0])
        assert float((u_b - u_r).abs().max()) < 1e-6, "krylov_res_encoder must preserve exact step-0 identity"

        # 2. H-energy-norm normalization produces exact unit diagonal H_sub[i,i] = 1.0
        g_next = grad + torch.tensor([[[1e8, 1e8, 1e8], [1e8, 1e8, 1e8], [1e2, 1e2, 1e2], [1e2, 1e2, 1e2]]]) * u_b
        ks = renc._krylov_prepare_single(g_next, pinned, h_b, positions=(pos[0] + u_b[0]), hessian6=h6)
        S_v, Y_v, valid = ks[4], ks[5], ks[2]
        assert bool(valid[0]), "Valid secant pair must be pushed"
        H_sub = 0.5 * (S_v @ Y_v.T + Y_v @ S_v.T)
        assert abs(float(H_sub[0, 0]) - 1.0) < 1e-10, f"Expected unit diagonal H_sub[0,0]=1.0, got {float(H_sub[0, 0])}"

        # 3. Exact g_rem=0 fixed point & SO(3) equivariance of _compute_krylov_res6_single
        z0 = renc._compute_krylov_res6_single(torch.zeros(V, 3), h6, pinned)
        assert float(z0.abs().max()) == 0.0
        g_rem = torch.randn(V, 3)
        res_orig = renc._compute_krylov_res6_single(g_rem, h6, pinned)
        # Random orthogonal rotation R in SO(3)
        Q, _ = torch.linalg.qr(torch.randn(3, 3))
        if torch.det(Q) < 0:
            Q[:, 0] = -Q[:, 0]
        # For isotropic diagonal h6 = c*I, R H R^T = H
        res_rot = renc._compute_krylov_res6_single(g_rem @ Q.T, h6, pinned)
        assert float((res_rot[:, :3] - res_orig[:, :3] @ Q.T).abs().max()) < 1e-5
        assert float((res_rot[:, 3:6] - res_orig[:, 3:6] @ Q.T).abs().max()) < 1e-5

        # 4. Single vs packed parity with non-zero krylov_res_enc_proj / krylov_res_torque_proj
        assert renc.krylov_res_enc_proj is not None and renc.krylov_res_torque_proj is not None
        torch.nn.init.normal_(renc.krylov_res_enc_proj.weight, std=0.1)
        torch.nn.init.normal_(renc.krylov_res_torque_proj.weight, std=0.1)
        res_s = renc._compute_krylov_res6_single(g_rem, h6, pinned)
        lengths = torch.tensor([V], dtype=torch.long)
        node_ids = torch.zeros(V, dtype=torch.long)
        res_p = renc._compute_krylov_res6_packed(g_rem, h6, pinned, lengths, node_ids)
        assert float((res_s - res_p).abs().max()) < 1e-6, "krylov_res6 single vs packed mismatch"


def test_stiffness_twin_amg_isolates_hinged_bodies_and_attachments() -> None:
    """stiffness_twin_amg isolates 4-node true-twin rigid bodies from hinged neighbors and attached soft vertices."""
    # Body 0 = {0,1,2,3}, Body 1 = {4,5,6,7} hinged via K_8, soft chain {8,9,10,11} attached to Body 1
    edges_list: list[tuple[int, int]] = []
    for a in range(8):
        for b in range(8):
            if a != b:
                edges_list.append((a, b))
    for a in range(4, 8):
        edges_list.append((a, 8))
        edges_list.append((8, a))
    for u in range(8, 11):
        edges_list.append((u, u + 1))
        edges_list.append((u + 1, u))
    edges = torch.tensor(edges_list, dtype=torch.long).t()
    stiff = torch.tensor([1e8, 1e7, 1e6, 1e8, 1e7, 1e7, 1e6, 1e6, 1e6, 1e2, 1e2, 1e2])
    g = MultigridMeshGraph.build(
        edges, 12, coarse_levels=2, coarsen_mode="stiffness_twin_amg", vertex_stiffness=stiff,
    )
    assert g.fine_to_coarse is not None
    f2c = g.fine_to_coarse.tolist()
    c0, c1, c_soft = set(f2c[0:4]), set(f2c[4:8]), set(f2c[8:12])
    assert len(c0) == 1, f"Body 0 must collapse to 1 cluster: {f2c[0:4]}"
    assert len(c1) == 1, f"Body 1 must collapse to 1 cluster: {f2c[4:8]}"
    assert c0 != c1, f"Hinged Body 0 and Body 1 must not weld: {f2c[0:8]}"
    assert c0.isdisjoint(c_soft) and c1.isdisjoint(c_soft), f"Soft attachment absorbed into rigid cluster: {f2c}"


def _rotate_h6(h6: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
    """Transform (N, 6) symmetric 3x3 blocks by R H R^T."""
    N = h6.shape[0]
    H = torch.zeros(N, 3, 3, dtype=h6.dtype, device=h6.device)
    H[:, 0, 0], H[:, 1, 1], H[:, 2, 2] = h6[:, 0], h6[:, 1], h6[:, 2]
    H[:, 0, 1] = H[:, 1, 0] = h6[:, 3]
    H[:, 0, 2] = H[:, 2, 0] = h6[:, 4]
    H[:, 1, 2] = H[:, 2, 1] = h6[:, 5]
    Hr = R @ H @ R.T
    return torch.stack((Hr[:, 0, 0], Hr[:, 1, 1], Hr[:, 2, 2], Hr[:, 0, 1], Hr[:, 0, 2], Hr[:, 1, 2]), dim=-1)


def test_equivariant_multigrid_o3_rotations_reflections_and_parity() -> None:
    """EquivariantMultigridOptimizer satisfies F(Rx, Rg, RHR^T) = R F(x, g, H) for all R in O(3),
    conserves exact planar reflection symmetry (0 spurious out-of-plane drift), matches single==packed,
    and passes gradients to every parameter."""
    from nedo.nn import EquivariantMultigridOptimizer, build_optimizer
    from nedo.train.multiphysics.optim import net_step_packed

    torch.manual_seed(42)
    # Two 4-node rigid bodies hinged + 4-node soft tail (12 nodes)
    edges_list: list[tuple[int, int]] = []
    for a in range(8):
        for b in range(8):
            if a != b:
                edges_list.append((a, b))
    for a in range(4, 8):
        edges_list.extend([(a, 8), (8, a)])
    for u in range(8, 11):
        edges_list.extend([(u, u + 1), (u + 1, u)])
    edges = torch.tensor(edges_list, dtype=torch.long).t()
    V = 12
    stiff = torch.tensor([1e6, 1e6, 1e6, 1e6, 1e5, 1e5, 1e5, 1e5, 1e3, 1e2, 1e2, 1e2])
    g = MultigridMeshGraph.build(edges, V, coarse_levels=2, coarsen_mode="stiffness_twin_amg", vertex_stiffness=stiff)

    net = build_optimizer(
        width=32, depth=2, coarse_depth=2, coarse_levels=2, latent_dim=8, multigrid=True,
        hessian_features="diag3x3", coarsen_mode="stiffness_twin_amg", coarse_skip=True,
        interface_features=True, spectral_film=True, secant_momentum=True, hessian_frame=True,
        stiff_msg=True, rodrigues_coarse=True, conserve_momentum=False, geom_features=True,
        zero_dir_bias=True, krylov_dim=8, krylov_res_encoder=True, equivariant_vec=True, equiv_rigid_scale=True, equiv_scale_gap=True,
    )
    assert isinstance(net, EquivariantMultigridOptimizer)
    # Non-zero random init of zero-initialized heads so every branch (fine, coarse trans, Rodrigues rot, Featherstone) is active!
    with torch.no_grad():
        for _name, p in net.named_parameters():
            if p.abs().max() == 0:
                torch.nn.init.normal_(p, std=0.15)
    net.eval()

    # Build SPD anisotropic per-vertex 3x3 Hessian blocks
    A = torch.randn(V, 3, 3)
    H_mat = A @ A.transpose(-1, -2) + torch.eye(3)[None] * stiff[:, None, None] * 1e-3
    h6 = torch.stack((H_mat[:, 0, 0], H_mat[:, 1, 1], H_mat[:, 2, 2], H_mat[:, 0, 1], H_mat[:, 0, 2], H_mat[:, 1, 2]), dim=-1)
    x0 = torch.randn(V, 3)
    pinned = torch.zeros(V, dtype=torch.bool)
    pinned[0] = True
    inert = torch.ones(V) * 5.0

    # 1. Exact O(3) equivariance across 3 consecutive Krylov steps for BOTH rotation (det=+1) and reflection (det=-1)
    Q, _ = torch.linalg.qr(torch.randn(3, 3))
    R_rot = Q.clone()
    if torch.det(R_rot) < 0:
        R_rot[:, 0] = -R_rot[:, 0]
    R_ref = R_rot.clone()
    R_ref[:, 0] = -R_ref[:, 0]  # det = -1 reflection!

    for label, R in (("SO(3) rotation", R_rot), ("O(3) reflection", R_ref)):
        hist_a = net.initial_history(x0[None])
        hist_b = net.initial_history((x0 @ R.T)[None])
        xa = x0.clone()
        xb = (x0 @ R.T).clone()
        h6_r = _rotate_h6(h6, R)
        with torch.no_grad():
            for step in range(3):
                ga = torch.randn(V, 3) * (10.0 / (step + 1))
                gb = ga @ R.T
                ua, hist_a = net(gradient=ga[None], history=hist_a, pinned=pinned, graph=g, hessian6=h6, inertia_diag=inert, positions=xa[None])
                ub, hist_b = net(gradient=gb[None], history=hist_b, pinned=pinned, graph=g, hessian6=h6_r, inertia_diag=inert, positions=xb[None])
                err = float((ub[0] - ua[0] @ R.T).abs().max().item())
                scale = max(float(ua[0].abs().max().item()), 1e-6)
                assert err / scale < 5e-4, f"{label} step={step} equivariance violated: rel_err={err/scale:.3e} (abs={err:.3e})"
                xa = xa + ua[0]
                xb = xb + ub[0]

    # 2. Exact planar reflection symmetry (mimicking sling/4way/core_skin: g_z=0, x in XY plane -> |u_z| == 0!)
    x_xy = x0.clone()
    x_xy[:, 2] = 0.0
    g_xy = torch.randn(V, 3)
    g_xy[:, 2] = 0.0
    h6_xy = h6.clone()
    h6_xy[:, 4] = 0.0  # H_xz = 0
    h6_xy[:, 5] = 0.0  # H_yz = 0
    hist_xy = net.initial_history(x_xy[None])
    with torch.no_grad():
        u_xy, _ = net(gradient=g_xy[None], history=hist_xy, pinned=pinned, graph=g, hessian6=h6_xy, inertia_diag=inert, positions=x_xy[None])
    assert float(u_xy[0, :, 2].abs().max().item()) < 1e-7, f"Spurious out-of-plane Z drift: {u_xy[0, :, 2].abs().max().item()}"

    # 3. Single forward() == packed forward_packed() parity (k=0, krylov_dim=0 parity)
    net.krylov_dim = 0
    hist_s = net.initial_history(x0[None])
    hist_s = type(hist_s)(
        last_gradient=torch.randn(1, V, 3),
        last_update=torch.randn(1, V, 3) * 1e-3,
        log_scale=hist_s.log_scale,
        latent=torch.randn(1, V, 8) * 0.1,
        positions=x0[None],
    )
    g_test = torch.randn(V, 3)
    with torch.no_grad():
        u_single, hist_after = net(gradient=g_test[None], history=hist_s, pinned=pinned, graph=g, hessian6=h6, inertia_diag=inert, positions=x0[None])
        u_packed, ls_packed, lat_packed, _ = net_step_packed(
            net, g_test, hist_s.last_gradient[0], hist_s.last_update[0], hist_s.log_scale, hist_s.latent[0],
            pinned, torch.tensor([V], dtype=torch.long), torch.zeros(V, dtype=torch.long), g, h6, inert,
            positions=x0,
        )
    rel_p = float((u_single[0] - u_packed).abs().max().item()) / max(float(u_single[0].abs().max().item()), 1e-6)
    assert rel_p < 1e-5, f"Single vs packed mismatch: rel={rel_p:.3e}"
    assert float((hist_after.log_scale - ls_packed).abs().max().item()) < 1e-6
    assert hist_after.latent is not None and lat_packed is not None
    assert float((hist_after.latent[0] - lat_packed).abs().max().item()) < 1e-5

    # 4. Every parameter receives a non-zero gradient under forward_packed (clean DDP, no unused params)
    net.train()
    net.zero_grad()
    u_tr, ls_tr, lat_tr, _ = net_step_packed(
        net, g_test, hist_s.last_gradient[0], hist_s.last_update[0], hist_s.log_scale, hist_s.latent[0],
        pinned, torch.tensor([V], dtype=torch.long), torch.zeros(V, dtype=torch.long), g, h6, inert,
        positions=x0, krylov_g_rem=torch.randn(V, 3),
    )
    loss = u_tr.square().sum() + ls_tr.square().sum() + (lat_tr.square().sum() if lat_tr is not None else 0.0)
    loss.backward()
    unused = [n for n, p in net.named_parameters() if p.requires_grad and p.grad is None]
    assert not unused, f"Unused parameters in EquivariantMultigridOptimizer (would fail DDP): {unused}"





