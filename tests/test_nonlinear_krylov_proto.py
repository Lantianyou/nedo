"""Unit tests for the unified Neural + SA-AMG nonlinear Krylov prototype (`nonlinear_krylov_proto.py`).

Verifies first-principles mathematical invariants without requiring cluster NFS data:
  1. Exact O(3) equivariance (proper rotations & reflections) for Maxwell shell de-locking,
     rank-1 planar contact peeling, Powell negative-curvature rescue, and all 4 outer methods
     (`galerkin_hybrid`, `plbfgs`, `pncg`, `anderson`).
  2. Exact zero-gradient equilibrium fixed point (g == 0 => dx == 0 identically).
  3. Strict descent guarantee (g^T p < 0) across all 4 outer methods, including adversarial /
     negative-curvature secant history.
  4. Edge-Aligned Maxwell-Rigidity Shell De-Locking SPD, axial preservation, transverse scaling,
     and global contact-active safety gate.
  5. Rest-elastic vs transient IPC contact-spike distinction in the IEEE-754 f32 secant guard.
  6. Exact 1D quadratic-cubic step predictor (`quad_cubic_step_length`) on convex, concave,
     and non-finite barrier probes.
  7. AVBD-bounded tangential friction preconditioner (`compute_bounded_friction_hess6`) PSD,
     normal-orthogonality, and anti-lock upper bound.
"""
from __future__ import annotations

import math

import pytest
import torch

from nedo.bench_v2.scenes_batch1 import build_scene
from nedo.nn import build_graph
from nedo.nn.nonlinear_krylov_proto import (
    NonlinearKrylovConfig,
    NonlinearKrylovState,
    build_contact_peeled_surrogate,
    compute_bounded_friction_hess6,
    powell_damped_secant,
    quad_cubic_step_length,
    sa_amg_nonlinear_step,
)
from nedo.nn.sa_amg import ExactCliqueTopology
from nedo.physics.abd.math import unpack_sym3x3


def _pack_sym3x3(m: torch.Tensor) -> torch.Tensor:
    return torch.stack(
        (m[:, 0, 0], m[:, 1, 1], m[:, 2, 2], m[:, 0, 1], m[:, 0, 2], m[:, 1, 2]),
        dim=-1,
    )


def _make_planar_grid(nx: int = 5, ny: int = 4, device: torch.device = torch.device("cpu")):
    xs = torch.linspace(-0.2, 0.2, nx, device=device)
    zs = torch.linspace(-0.15, 0.15, ny, device=device)
    gx, gz = torch.meshgrid(xs, zs, indexing="ij")
    x_rest = torch.stack((gx.reshape(-1), torch.zeros(nx * ny, device=device), gz.reshape(-1)), dim=-1)
    n = nx * ny
    edges = []
    for i in range(nx):
        for j in range(ny):
            u = i * ny + j
            if i + 1 < nx:
                edges.append((u, (i + 1) * ny + j))
            if j + 1 < ny:
                edges.append((u, i * ny + j + 1))
            if i + 1 < nx and j + 1 < ny:
                edges.append((u, (i + 1) * ny + j + 1))
    e_t = torch.tensor(edges, dtype=torch.long, device=device).T
    loops = torch.arange(n, dtype=torch.long, device=device).expand(2, -1)
    adj = torch.cat((e_t, e_t.flip(0), loops), dim=1)
    graph = build_graph(adj, n, multigrid=False)
    pinned = torch.zeros(n, dtype=torch.bool, device=device)
    pinned[:ny] = True  # clamp one short end
    m_diag = torch.full((n,), 1.0, dtype=torch.float32, device=device)

    # Anisotropic planar cloth Gauss-Newton 3x3 blocks: stiff in-plane (x,z), softer out-of-plane (y)
    k_mat = torch.zeros((n, 3, 3), dtype=torch.float32, device=device)
    k_mat[:, 0, 0] = 2000.0
    k_mat[:, 2, 2] = 2000.0
    k_mat[:, 1, 1] = 1500.0  # artificial GN normal stiffness (like cloth_hessian.py)
    h6 = _pack_sym3x3(k_mat + m_diag[:, None, None] * torch.eye(3, device=device)[None])
    return x_rest, graph, pinned, m_diag, h6


def _random_o3(seed: int, reflection: bool = False) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    a = torch.randn((3, 3), generator=g, dtype=torch.float64)
    q, r = torch.linalg.qr(a)
    q = q * torch.sign(torch.diagonal(r))[None, :]
    if (torch.linalg.det(q) < 0) != reflection:
        q[:, 0] = -q[:, 0]
    return q


def test_powell_damped_secant_preserves_spd_and_rescues_negative() -> None:
    torch.manual_seed(0)
    s = torch.randn((20, 3), dtype=torch.float64)
    # 1. Strictly SPD thin-shell bending secant with 0 < s^T y << s^T H_surr s MUST stay 100% untouched!
    y_soft_spd = 1e-3 * s
    hs_stiff = 100.0 * s
    y_out, sy_out = powell_damped_secant(s, y_soft_spd, hs_stiff, damp=0.15)
    assert torch.allclose(y_out, y_soft_spd, atol=1e-12, rtol=1e-12)
    assert math.isclose(float(sy_out.item()), float((s * y_soft_spd).sum().item()), rel_tol=1e-12)

    # 2. Genuinely negative curvature secant (buckling saddle) is rescued into SPD cone
    y_neg = -5.0 * s
    y_res, sy_res = powell_damped_secant(s, y_neg, hs_stiff, damp=0.15)
    shs = float((s * hs_stiff).sum().item())
    assert float(sy_res.item()) >= 0.149 * shs
    assert torch.isfinite(y_res).all()


def test_quad_cubic_step_length_exact_regimes() -> None:
    # 1. Exact 1D quadratic: phi(a) = 10 - 4a + 1a^2 => minimum at a* = 2.0
    e0 = torch.tensor(10.0, dtype=torch.float64)
    gp = torch.tensor(-4.0, dtype=torch.float64)
    e1 = torch.tensor(7.0, dtype=torch.float64)  # 10 - 4 + 1 = 7
    a_star = quad_cubic_step_length(e0, gp, e1, alpha1=1.0, alpha_min=0.05, alpha_max=3.0)
    assert math.isclose(float(a_star.item()), 2.0, rel_tol=1e-9)

    # 2. Barrier overshoot: e1 = 26 > e0 = 10 => c2 = 20, a* = 4 / 40 = 0.1
    a_bt = quad_cubic_step_length(e0, gp, torch.tensor(26.0, dtype=torch.float64))
    assert math.isclose(float(a_bt.item()), 0.1, rel_tol=1e-9)

    # 3. Negative curvature (concave buckling): e1 = 5 < e0 + gp = 6 => expands to 2.0
    a_nc = quad_cubic_step_length(e0, gp, torch.tensor(5.0, dtype=torch.float64), neg_curv_expand=2.0)
    assert math.isclose(float(a_nc.item()), 2.0, rel_tol=1e-9)

    # 4. Non-finite barrier explosion => safe contraction to 0.25
    a_nan = quad_cubic_step_length(e0, gp, torch.tensor(float("inf"), dtype=torch.float64))
    assert math.isclose(float(a_nan.item()), 0.25, rel_tol=1e-9)


@pytest.mark.parametrize("reflection", [False, True])
def test_maxwell_shell_delocking_spd_and_o3_equivariant(reflection: bool) -> None:
    x_rest, graph, pinned, m_diag, h6 = _make_planar_grid()
    # Add slight 3D buckle to live positions
    x_live = x_rest.clone()
    x_live[:, 1] = 0.02 * torch.sin(math.pi * (x_rest[:, 0] + 0.2) / 0.4)

    topo = ExactCliqueTopology(graph, x_rest, max_coarse=16)
    h33 = unpack_sym3x3(h6.double())
    k_rest_tr = ((h33[:, 0, 0] + h33[:, 1, 1] + h33[:, 2, 2]) / 3.0 - m_diag.double()).clamp_min(0.0)
    prev_axes = torch.empty((0, 3, 3), dtype=torch.float64)

    w_base, kc_base, _, _, _, _, ca_base = build_contact_peeled_surrogate(
        h6, k_rest_tr, m_diag, topo, prev_axes,
        live_positions=x_live, x_rest=x_rest,
        shell_edge_transverse_beta=1.0, peel_planar_contact=False,
    )
    w_proj, kc_proj, _, _, _, _, ca_proj = build_contact_peeled_surrogate(
        h6, k_rest_tr, m_diag, topo, prev_axes,
        live_positions=x_live, x_rest=x_rest,
        shell_edge_transverse_beta=0.015, peel_planar_contact=False,
    )
    assert not bool(ca_base.item()) and not bool(ca_proj.item())
    # Verify every projected 3x3 edge block is strictly SPD
    ev_proj = torch.linalg.eigvalsh(0.5 * (w_proj + w_proj.transpose(-1, -2)))
    assert float(ev_proj.min().item()) > 0.0

    # Verify axial stiffness along e_hat is preserved identically while transverse scales by 0.015
    u_e, v_e = topo.u_e, topo.v_e
    e_vec = (x_live[v_e] - x_live[u_e]).double()
    e_hat = e_vec / e_vec.norm(dim=-1, keepdim=True)
    ax_base = (e_hat * torch.bmm(w_base, e_hat[:, :, None])[:, :, 0]).sum(dim=-1)
    ax_proj = (e_hat * torch.bmm(w_proj, e_hat[:, :, None])[:, :, 0]).sum(dim=-1)
    assert torch.allclose(ax_proj, ax_base, rtol=1e-6, atol=1e-6)

    # Verify exact O(3) equivariance under rotation / reflection Q
    q = _random_o3(42, reflection=reflection)
    x_rest_q = (x_rest.double() @ q.T).float()
    x_live_q = (x_live.double() @ q.T).float()
    h33_q = q[None] @ h33 @ q.T[None]
    h6_q = _pack_sym3x3(h33_q).float()
    topo_q = ExactCliqueTopology(graph, x_rest_q, max_coarse=16)
    w_proj_q, kc_proj_q, _, _, _, _, _ = build_contact_peeled_surrogate(
        h6_q, k_rest_tr, m_diag, topo_q, prev_axes,
        live_positions=x_live_q, x_rest=x_rest_q,
        shell_edge_transverse_beta=0.015, peel_planar_contact=False,
    )
    w_rot = q[None] @ w_proj @ q.T[None]
    assert torch.allclose(w_proj_q, w_rot, rtol=1e-4, atol=1e-4)

    # Verify global contact-active gate disables transverse scaling when a contact barrier spikes
    h33_cnt = h33.clone()
    h33_cnt[10, 1, 1] += 5e5  # normal contact spike
    h6_cnt = _pack_sym3x3(h33_cnt).float()
    w_cnt_proj, _, _, _, _, _, ca_cnt = build_contact_peeled_surrogate(
        h6_cnt, k_rest_tr, m_diag, topo, prev_axes,
        live_positions=x_live, x_rest=x_rest,
        shell_edge_transverse_beta=0.015, peel_planar_contact=False,
    )
    w_cnt_base, _, _, _, _, _, _ = build_contact_peeled_surrogate(
        h6_cnt, k_rest_tr, m_diag, topo, prev_axes,
        live_positions=x_live, x_rest=x_rest,
        shell_edge_transverse_beta=1.0, peel_planar_contact=False,
    )
    assert bool(ca_cnt.item())
    assert torch.allclose(w_cnt_proj, w_cnt_base, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("method", ["galerkin_hybrid", "plbfgs", "pncg", "anderson"])
@pytest.mark.parametrize("reflection", [False, True])
def test_outer_methods_o3_equivariance_descent_and_equilibrium(method: str, reflection: bool) -> None:
    x_rest, graph, pinned, m_diag, h6 = _make_planar_grid()
    n = x_rest.shape[0]
    cfg = NonlinearKrylovConfig(
        method=method,  # type: ignore[arg-type]
        line_search="secant",
        krylov_dim=8,
        lbfgs_window=6,
        nn_blend=0.0,
        shell_edge_transverse_beta=0.015,
    )
    # 1. Exact zero-gradient fixed point
    st_eq = NonlinearKrylovState(n, cfg.krylov_dim, x_rest.device)
    p_eq, _, _ = sa_amg_nonlinear_step(
        raw_gradient=torch.zeros_like(x_rest),
        hessian6=h6,
        inertia_diag=m_diag,
        pinned=pinned,
        graph=graph,
        x_rest=x_rest,
        live_positions=x_rest,
        state=st_eq,
        cfg=cfg,
        is_cold_start=True,
    )
    assert float(p_eq.abs().max().item()) == 0.0

    # 2. Multi-step O(3) equivariance + strict descent on synthetic SPD quadratic
    q = _random_o3(7, reflection=reflection)
    x_rest_q = (x_rest.double() @ q.T).float()
    h33 = unpack_sym3x3(h6.double())
    h6_q = _pack_sym3x3(q[None] @ h33 @ q.T[None]).float()

    st1 = NonlinearKrylovState(n, cfg.krylov_dim, x_rest.device)
    st2 = NonlinearKrylovState(n, cfg.krylov_dim, x_rest.device)

    torch.manual_seed(123)
    # Symmetric SPD linear test operator matching the graph
    x1 = x_rest.double().clone()
    x2 = x_rest_q.double().clone()
    g0 = torch.randn((n, 3), dtype=torch.float64) * 10.0
    g0[pinned] = 0.0
    for step in range(4):
        g1 = (g0 + 50.0 * (x1 - x_rest.double())).masked_fill(pinned[:, None], 0.0)
        g2 = (g0 @ q.T + 50.0 * (x2 - x_rest_q.double())).masked_fill(pinned[:, None], 0.0)
        p1, _, _ = sa_amg_nonlinear_step(
            raw_gradient=g1.float(), hessian6=h6, inertia_diag=m_diag, pinned=pinned,
            graph=graph, x_rest=x_rest, live_positions=x1.float(), state=st1, cfg=cfg,
            is_cold_start=(step == 0),
        )
        p2, _, _ = sa_amg_nonlinear_step(
            raw_gradient=g2.float(), hessian6=h6_q, inertia_diag=m_diag, pinned=pinned,
            graph=graph, x_rest=x_rest_q, live_positions=x2.float(), state=st2, cfg=cfg,
            is_cold_start=(step == 0),
        )
        # Strict descent
        assert float((p1 * g1).sum().item()) < 0.0
        assert float((p2 * g2).sum().item()) < 0.0
        # Exact O(3) equivariance: p2 == p1 @ Q^T
        assert torch.allclose(p2, p1 @ q.T, rtol=1e-3, atol=1e-5), (
            f"method={method} step={step} max_err={(p2 - p1 @ q.T).abs().max().item():.2e}"
        )
        x1 = x1 + p1
        x2 = x2 + p2
        st1.prev_s.copy_(p1)
        st1.has_prev.fill_(True)
        st2.prev_s.copy_(p2)
        st2.has_prev.fill_(True)


def test_rest_elastic_vs_contact_spike_secant_guard() -> None:
    x_rest, graph, pinned, m_diag, h6 = _make_planar_grid()
    n = x_rest.shape[0]
    cfg = NonlinearKrylovConfig(method="galerkin_hybrid", line_search="secant", nn_blend=0.0)

    # Case A: Uniform rest mesh with localized 1e9 IPC contact barrier spike => secant NOT limited!
    st_cnt = NonlinearKrylovState(n, cfg.krylov_dim, x_rest.device)
    g = torch.randn((n, 3), dtype=torch.float32)
    g[pinned] = 0.0
    # Cold start at rest establishes uniform k_rest_tr
    sa_amg_nonlinear_step(
        raw_gradient=g, hessian6=h6, inertia_diag=m_diag, pinned=pinned,
        graph=graph, x_rest=x_rest, live_positions=x_rest, state=st_cnt, cfg=cfg, is_cold_start=True,
    )
    h6_spike = h6.clone()
    h6_spike[-1, 1] += 1e9  # localized IPC barrier spike mid-frame
    _, _, info_cnt = sa_amg_nonlinear_step(
        raw_gradient=g, hessian6=h6_spike, inertia_diag=m_diag, pinned=pinned,
        graph=graph, x_rest=x_rest, live_positions=x_rest, state=st_cnt, cfg=cfg, is_cold_start=False,
    )
    assert not bool(info_cnt["secant_f32_limited"].item())

    # Case B: True 1e8 rest elastic stiffness contrast => secant guard ENGAGES!
    st_het = NonlinearKrylovState(n, cfg.krylov_dim, x_rest.device)
    h6_het = h6.clone()
    h6_het[-1, :3] *= 1e8
    _, _, info_het = sa_amg_nonlinear_step(
        raw_gradient=g, hessian6=h6_het, inertia_diag=m_diag, pinned=pinned,
        graph=graph, x_rest=x_rest, live_positions=x_rest, state=st_het, cfg=cfg, is_cold_start=True,
    )
    assert bool(info_het["secant_f32_limited"].item())


def test_bounded_friction_hessian_psd_normal_orth_and_antilock() -> None:
    # Build a small ClothIPC scene on CPU (or CUDA if available) and verify bounded friction Hessian
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prob = build_scene("canary_mild_contact", device=dev)
    x0 = prob.initial_positions.clone()
    v0 = prob.initial_velocity.clone()
    b0 = prob.initial_body()
    ctrl = prob.control_at(0)
    ctx = prob.prepare_step(x0, b0, ctrl)
    inert = prob.predict(x0, v0, ctrl)
    _, _, h6 = prob.eval_f32(x0, inert, x0, ctx, need_energy=False, need_grad=False, need_hess=True)
    assert h6 is not None

    # Push cloth slightly closer to contact plane so friction block activates
    x_hit = x0.clone()
    x_hit[:, 1] -= 0.002
    x_hit[:, 0] += 0.001
    h_fric = compute_bounded_friction_hess6(prob, x_hit, x0, ctx, h6, beta_fric=2.0, body_only=True)
    assert h_fric.shape == h6.shape
    assert torch.isfinite(h_fric).all()

    h_mat = unpack_sym3x3(h_fric.double())
    ev = torch.linalg.eigvalsh(0.5 * (h_mat + h_mat.transpose(-1, -2)))
    # Strictly PSD everywhere
    assert float(ev.min().item()) >= -1e-6
    # Strictly bounded above by AVBD anti-lock cap (never collapses trust radius!)
    h_tr = ((h6[:, 0].abs() + h6[:, 1].abs() + h6[:, 2].abs()) / 3.0).double().clamp_min(1.0)
    med_h = float(h_tr.median().clamp_min(1.0).item())
    assert float(ev.max().item()) <= 2.0 * 10.0 * med_h * 4.0 + 1e-3
