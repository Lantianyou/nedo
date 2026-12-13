"""Unit tests for Stage 2 (Hybrid ABD Core + O(3)-Equivariant Contact-Edge GNN)
and Stage 3 (Multi-Environment Batched CoupledSystem Engine).
"""
from __future__ import annotations

import pytest
import torch

from nedo.bench_hoi.scenes_stories import build_user_story_scene
from nedo.nn.hybrid_abd_gnn import (
    ContactEdgeEquivariantGNN,
    HybridABDCoreContactSolver,
)
from nedo.physics.batched_coupled import BatchedCoupledHOIEngine


def test_contact_edge_gnn_zero_init_warm_start() -> None:
    """Untrained ContactEdgeEquivariantGNN outputs exact dx_base (zero residual)."""
    torch.manual_seed(42)
    m = ContactEdgeEquivariantGNN(hidden_dim=24, n_layers=2).eval()
    n = 32
    dx_b = torch.randn(n, 3) * 1e-3
    p_j = torch.randn(n, 3) * 1e-3
    g = torch.randn(n, 3) * 1e2
    sp = torch.randn(n, 3) * 1e-4
    htr = torch.rand(n) * 1e4 + 1.0
    inert = torch.rand(n) * 1e2 + 1.0
    ctr = torch.rand(n) * 1e3
    pin = torch.zeros(n, dtype=torch.bool)
    pin[:2] = True
    inclq = torch.zeros(n, dtype=torch.bool)
    inclq[:8] = True
    pos = torch.randn(n, 3)
    u_e = torch.arange(0, n - 1)
    v_e = torch.arange(1, n)
    f2c = torch.arange(n) // 8

    with torch.no_grad():
        out = m(
            dx_base=dx_b,
            p_jacobi=p_j,
            gradient=g,
            s_prev=sp,
            h_tr=htr,
            inertia_diag=inert,
            contact_tr=ctr,
            pinned=pin,
            in_clique=inclq,
            live_positions=pos,
            u_e=u_e,
            v_e=v_e,
            f2c=f2c,
            c_cnt=4,
        )
    expected = dx_b.masked_fill(pin[:, None], 0.0)
    assert torch.allclose(out, expected, atol=1e-6, rtol=1e-5)


def test_contact_edge_gnn_strict_o3_equivariance_and_finite_backward() -> None:
    """ContactEdgeEquivariantGNN is strictly O(3)-equivariant (including det=-1 reflections)
    and has finite gradients even on degenerate/zero contact stencils."""
    torch.manual_seed(7)
    m = ContactEdgeEquivariantGNN(hidden_dim=24, n_layers=2)
    with torch.no_grad():
        m.out_head[-1].weight.normal_(0.0, 0.1)
        m.out_head[-1].bias.normal_(0.0, 0.1)

    n = 40
    dx_b = torch.randn(n, 3) * 1e-3
    p_j = torch.randn(n, 3) * 1e-3
    g = torch.randn(n, 3) * 1e2
    sp = torch.zeros(n, 3)  # zero s_prev exercises _safe_norm backward at 0
    htr = torch.rand(n) * 1e5 + 1.0
    inert = torch.rand(n) * 1e2 + 1.0
    ctr = torch.rand(n) * 1e4
    pin = torch.zeros(n, dtype=torch.bool)
    pin[:2] = True
    inclq = torch.zeros(n, dtype=torch.bool)
    inclq[:8] = True
    pos = torch.randn(n, 3)
    u_e = torch.arange(0, n - 1)
    v_e = torch.arange(1, n)
    f2c = torch.arange(n) // 8
    st_n = torch.randint(0, n, (20, 4))
    st_n[0] = 3  # degenerate identical-node stencil
    st_w = torch.tensor([[1.0, -0.3, -0.3, -0.4]]).expand(20, 4).clone()
    st_w[1] = 0.0
    st_k = torch.eye(3)[None].expand(20, 3, 3) * 1e5

    # 1. Finite backward check
    out = m(
        dx_base=dx_b,
        p_jacobi=p_j,
        gradient=g,
        s_prev=sp,
        h_tr=htr,
        inertia_diag=inert,
        contact_tr=ctr,
        pinned=pin,
        in_clique=inclq,
        live_positions=pos,
        u_e=u_e,
        v_e=v_e,
        f2c=f2c,
        c_cnt=5,
        st_nodes=st_n,
        st_weights=st_w,
        st_k33=st_k,
    )
    out.square().sum().backward()
    for name, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"

    # 2. Strict O(3) equivariance with improper orthogonal reflection (det(Q) = -1)
    m.eval()
    q_mat, _ = torch.linalg.qr(torch.randn(3, 3))
    if float(torch.det(q_mat).item()) > 0.0:
        q_mat[:, 0] *= -1.0
    assert float(torch.det(q_mat).item()) < -0.99

    st_k_rot = q_mat[None] @ st_k @ q_mat.T[None]
    with torch.no_grad():
        y1 = m(
            dx_base=dx_b,
            p_jacobi=p_j,
            gradient=g,
            s_prev=sp,
            h_tr=htr,
            inertia_diag=inert,
            contact_tr=ctr,
            pinned=pin,
            in_clique=inclq,
            live_positions=pos,
            u_e=u_e,
            v_e=v_e,
            f2c=f2c,
            c_cnt=5,
            st_nodes=st_n,
            st_weights=st_w,
            st_k33=st_k,
        )
        y2 = m(
            dx_base=dx_b @ q_mat.T,
            p_jacobi=p_j @ q_mat.T,
            gradient=g @ q_mat.T,
            s_prev=sp @ q_mat.T,
            h_tr=htr,
            inertia_diag=inert,
            contact_tr=ctr,
            pinned=pin,
            in_clique=inclq,
            live_positions=pos @ q_mat.T,
            u_e=u_e,
            v_e=v_e,
            f2c=f2c,
            c_cnt=5,
            st_nodes=st_n,
            st_weights=st_w,
            st_k33=st_k_rot,
        )
    rel_err = float(((y2 - y1 @ q_mat.T).norm() / y1.norm().clamp_min(1e-12)).item())
    assert rel_err < 1e-5, f"O(3) equivariance error too large: {rel_err}"


@pytest.mark.cuda
def test_stage2_hybrid_solver_and_stage3_batched_engine_cuda() -> None:
    """Verify Stage 2 HybridABDCoreContactSolver and Stage 3 BatchedCoupledHOIEngine on CUDA."""
    dev = torch.device("cuda")
    prob = build_user_story_scene("story_dex_hand_inhand_reorient", device=dev)

    # Stage 2: Hybrid solver 2-frame smoke with 0 penetrations & CUDA Graph capture
    gnn = ContactEdgeEquivariantGNN(hidden_dim=24, n_layers=2).to(dev).eval()
    solver = HybridABDCoreContactSolver(model=gnn, device=dev, n_soft_sweeps=2, use_cuda_graph=True)
    solver.reset_scene(prob)
    x = prob.initial_positions.clone()
    v = prob.initial_velocity.clone()
    b = prob.initial_body()
    for f in range(2):
        ctrl = prob.control_at(f)
        ctx = prob.prepare_step(x, b, ctrl)
        out = solver.solve_step(prob, x, v, b, ctrl, ctx, K=4)
        assert not out.exploded
        assert torch.isfinite(out.positions).all()
        assert int(prob.system.count_surface_intersections(out.positions)) == 0
        v = (out.positions - x) / prob.dt
        x = out.positions
        b = out.body_positions
    assert len(solver._step_graphs) >= 1

    # Stage 3: BatchedCoupledHOIEngine B=4 vs B=1 consistency, 0 penetrations, independent per-env controls
    eng1 = BatchedCoupledHOIEngine(prob, batch_size=1, model=gnn)
    eng4 = BatchedCoupledHOIEngine(prob, batch_size=4, model=gnn)
    x1, v1 = eng1.initial_state()
    x4, v4 = eng4.initial_state()
    for f in range(2):
        x1, v1, _ = eng1.step(x1, v1, f, K=4)
        x4, v4, _ = eng4.step(x4, v4, f, K=4)
    assert torch.isfinite(x4).all()
    assert eng4.count_penetrations(x4) == 0
    assert float((x4[0] - x1[0]).abs().max().item()) < 1e-3

    # Independent per-env servo targets diverge cleanly across envs with 0 penetrations
    n_srv = eng4._total_servos_per_env
    t_indep = torch.linspace(-0.3, 0.3, 4, device=dev)[:, None].expand(4, n_srv).contiguous()
    x4_i, v4_i = eng4.initial_state()
    for f in range(3):
        x4_i, v4_i, _ = eng4.step(x4_i, v4_i, f, K=4, servo_targets_b=t_indep)
    assert eng4.count_penetrations(x4_i) == 0
    assert float((x4_i[-1] - x4_i[0]).abs().max().item()) > 1e-3
