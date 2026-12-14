"""Parity, CUDA-graph capture, and integration tests for PR 2 fused NPCO v2 kernels & conditional graph dispatch."""
from __future__ import annotations

import pytest
import torch

from nedo.bench_hoi.scenes_hoi import build_hoi_scene
from nedo.bench_v2.scenes_batch1 import build_scene
from nedo.benchmark import NPCOv2BenchSolver
from nedo.kernels import (
    EscalationPredicateState,
    LocalMetricWorkspace,
    Secant4DFusedWorkspace,
    TieredGraphDispatcher,
    build_local_metric_f64_fused,
    extract_winning_body_normals_fused,
    has_fused_npco_kernels,
    has_fused_vnext_kernels,
    solve_subspace_4d_fused,
    supports_cuda_conditional_graph,
    update_escalation_predicate_gpu,
)
from nedo.kernels.npco_kernels import solve_tier1_pcg_zero_cusolver
from nedo.network import NPCOv2Net
from nedo.numerics import build_honest_amg_bundle, build_local_metric_f64
from nedo.numerics.coarsening import build_graph as build_foundation_graph
from nedo.numerics.sa_amg import SAAMGStateCache
from nedo.solver import (
    NPCOv2Config,
    SurrogateAnchoredSecantOp,
    solve_subspace_4d_anchored,
)

# ---------------------------------------------------------------------------
# 1. CPU Tests (Must Pass Under CUDA_VISIBLE_DEVICES="")
# ---------------------------------------------------------------------------


def test_cpu_capability_probes_and_dispatcher_eager_fallback() -> None:
    cpu = torch.device("cpu")
    assert not has_fused_npco_kernels(cpu)
    assert not has_fused_vnext_kernels(cpu)
    assert not supports_cuda_conditional_graph(cpu)

    esc_flag = torch.zeros((1,), dtype=torch.bool, device=cpu)
    t0_cnt = 0
    t1_cnt = 0
    hooks: list[int] = []

    def _t0() -> None:
        nonlocal t0_cnt
        t0_cnt += 1
        esc_flag.fill_(t0_cnt in (2, 5))

    def _t1() -> None:
        nonlocal t1_cnt
        t1_cnt += 1

    disp = TieredGraphDispatcher(
        device=cpu,
        esc_flag=esc_flag,
        tier0_fn=_t0,
        tier1_fn=_t1,
        mode="auto",
        chunk_c=3,
    )
    rep = disp.capture()
    assert rep.active_mode == "eager"
    assert not rep.has_cond_if_graph
    assert not rep.has_static_graphs

    host_t1 = disp.run_loop(6, post_iter_hook=hooks.append)
    assert t0_cnt == 6
    assert t1_cnt == 2
    assert host_t1 == 2
    assert hooks == [0, 1, 2, 3, 4, 5]


def test_dispatcher_rejects_non_bool_flag() -> None:
    bad_flag = torch.zeros((1,), dtype=torch.uint8)
    with pytest.raises(ValueError, match="torch.bool"):
        TieredGraphDispatcher(
            device=torch.device("cpu"),
            esc_flag=bad_flag,
            tier0_fn=lambda: None,
            tier1_fn=lambda: None,
        )


# ---------------------------------------------------------------------------
# 2. CUDA Fused Kernel Parity Tests
# ---------------------------------------------------------------------------


@pytest.mark.cuda
@pytest.mark.parametrize("n_nodes", [12, 169, 4096])
def test_fused_local_metric_f64_parity_and_graph_capture(n_nodes: int) -> None:
    dev = torch.device("cuda")
    torch.manual_seed(100 + n_nodes)

    a = torch.randn((n_nodes, 3, 3), dtype=torch.float64, device=dev)
    spd = torch.bmm(a, a.transpose(-1, -2)) + 0.5 * torch.eye(3, dtype=torch.float64, device=dev)[None]
    # Include high stiffness contrast (1e6x) and a couple of indefinite/degenerate blocks
    scale = torch.logspace(0.0, 6.0, n_nodes, dtype=torch.float64, device=dev)
    spd = spd * scale[:, None, None]
    spd[0] = -10.0 * torch.eye(3, dtype=torch.float64, device=dev)
    h6 = torch.stack(
        (spd[:, 0, 0], spd[:, 1, 1], spd[:, 2, 2], spd[:, 0, 1], spd[:, 0, 2], spd[:, 1, 2]),
        dim=-1,
    ).float()
    h6[1, 0] = float("nan")
    inertia = torch.linspace(0.05, 5.0, n_nodes, dtype=torch.float32, device=dev)
    pinned = torch.zeros(n_nodes, dtype=torch.bool, device=dev)
    pinned[2] = True

    ref = build_local_metric_f64(h6, inertia, pinned=pinned, use_fused=False)
    ws = LocalMetricWorkspace.alloc(n_nodes, dev)
    got = build_local_metric_f64_fused(h6, inertia, pinned=pinned, workspace=ws)

    def _rel(x: torch.Tensor, y: torch.Tensor) -> float:
        return float((x - y).norm().item() / y.norm().clamp_min(1e-12).item())

    assert _rel(got.m_spd, ref.m_spd) < 1e-10
    assert _rel(got.m_inv_sqrt, ref.m_inv_sqrt) < 1e-10
    assert _rel(got.m_sqrt, ref.m_sqrt) < 1e-10
    assert _rel(got.m_inv, ref.m_inv) < 1e-10
    assert _rel(got.h_trace, ref.h_trace) < 1e-10
    assert _rel(got.evals, ref.evals) < 1e-10
    assert _rel(got.aniso, ref.aniso) < 1e-9

    # Verify zero-sync CUDA Graph capture on static workspace
    stream = torch.cuda.Stream(device=dev)
    g = torch.cuda.CUDAGraph()
    stream.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.graph(g, stream=stream):
        build_local_metric_f64_fused(h6, inertia, pinned=pinned, workspace=ws)
    torch.cuda.current_stream(dev).wait_stream(stream)
    ws.m_inv_sqrt.zero_()
    g.replay()
    assert _rel(ws.m_inv_sqrt, ref.m_inv_sqrt) < 1e-10


@pytest.mark.cuda
@pytest.mark.parametrize("n_nodes", [25, 2048])
@pytest.mark.parametrize("w_d,w_c", [(0.0, 0.0), (0.25, 0.02)])
def test_fused_secant_4d_parity_and_zero_init_safety(n_nodes: int, w_d: float, w_c: float) -> None:
    dev = torch.device("cuda")
    torch.manual_seed(200 + n_nodes)

    pinned = torch.zeros(n_nodes, dtype=torch.bool, device=dev)
    pinned[:3] = True
    a = torch.randn((n_nodes, 3, 3), dtype=torch.float64, device=dev)
    b0 = torch.bmm(a, a.transpose(-1, -2)) + 2.0 * torch.eye(3, dtype=torch.float64, device=dev)[None]

    s_list: list[torch.Tensor] = []
    y_list: list[torch.Tensor] = []
    for _ in range(2):
        s_j = torch.randn((n_nodes, 3), dtype=torch.float64, device=dev).masked_fill(pinned[:, None], 0.0) * 0.05
        y_j = 1.4 * torch.bmm(b0, s_j.unsqueeze(-1)).squeeze(-1) + 0.1 * s_j
        SurrogateAnchoredSecantOp.append_pair(s_list, y_list, s_j, y_j, pinned, max_mem=6)

    secant_op = SurrogateAnchoredSecantOp(max_mem=6)
    secant_op.prepare_iter(s_list, y_list, b0_3x3=b0, pinned=pinned)

    g = torch.randn((n_nodes, 3), dtype=torch.float64, device=dev).masked_fill(pinned[:, None], 0.0)
    z_f = torch.randn((n_nodes, 3), dtype=torch.float64, device=dev).masked_fill(pinned[:, None], 0.0) * 0.05
    z_c = torch.randn((n_nodes, 3), dtype=torch.float64, device=dev).masked_fill(pinned[:, None], 0.0) * 0.05
    p_vc = -torch.linalg.solve(b0, g.unsqueeze(-1)).squeeze(-1).masked_fill(pinned[:, None], 0.0)
    s_prev = s_list[-1]

    out_ref = solve_subspace_4d_anchored(
        z_f, z_c, p_vc, s_prev, g, pinned, secant_op, w_d=w_d, w_c=w_c, use_fused=False
    )
    out_fused = solve_subspace_4d_anchored(
        z_f, z_c, p_vc, s_prev, g, pinned, secant_op, w_d=w_d, w_c=w_c, use_fused=True
    )

    rel_err = float((out_fused.p_f64 - out_ref.p_f64).norm().item() / out_ref.p_f64.norm().clamp_min(1e-12).item())
    assert rel_err < 1e-8

    # Zero-init neural heads (rank-2 Gram) must produce finite descent step matching reference
    z0 = torch.zeros_like(z_f)
    out_z_ref = solve_subspace_4d_anchored(z0, z0, p_vc, s_prev, g, pinned, secant_op, w_d=w_d, w_c=w_c, use_fused=False)
    out_z_fus = solve_subspace_4d_anchored(z0, z0, p_vc, s_prev, g, pinned, secant_op, w_d=w_d, w_c=w_c, use_fused=True)
    assert bool(torch.isfinite(out_z_fus.p_f64).all())
    assert float((out_z_fus.p_f64 * g).sum().item()) < 0.0
    rel_z = float((out_z_fus.p_f64 - out_z_ref.p_f64).norm().item() / out_z_ref.p_f64.norm().clamp_min(1e-12).item())
    assert rel_z < 1e-6


@pytest.mark.cuda
def test_fused_winning_body_plane_normals_parity() -> None:
    dev = torch.device("cuda")
    torch.manual_seed(303)
    n, c = 256, 4
    x0 = torch.randn((n, 3), dtype=torch.float64, device=dev)
    dx = torch.randn((n, 3), dtype=torch.float64, device=dev) * 0.2
    # Construct opposing bilateral planes + random oblique planes
    nrms = torch.randn((n, c, 3), dtype=torch.float32, device=dev)
    nrms = nrms / nrms.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    nrms[:, 0] = torch.tensor([0.0, 0.0, 1.0], device=dev)
    nrms[:, 1] = torch.tensor([0.0, 0.0, -1.0], device=dev)
    # Place planes at small positive gaps from x0
    gaps_init = torch.rand((n, c, 1), dtype=torch.float32, device=dev) * 0.05
    pts = x0.float()[:, None, :] - gaps_init * nrms
    clipped = torch.rand((n,), device=dev) > 0.3

    best_t_fus, best_n_fus = extract_winning_body_normals_fused(x0, dx, pts, nrms, clipped)

    # PyTorch reference
    pts64 = pts.double()
    nrms64 = nrms.double()
    gaps = ((x0[:, None, :] - pts64) * nrms64).sum(dim=-1)
    vn = (dx[:, None, :] * nrms64).sum(dim=-1)
    valid = (vn < -1e-12) & (gaps > -1e-6) & (nrms64.norm(dim=-1) > 0.5) & clipped[:, None]
    t_b = torch.where(valid, gaps.clamp_min(0.0) / (-vn).clamp_min(1e-12), torch.full_like(gaps, 1e9))
    min_tb, arg_b = t_b.min(dim=-1)
    win_nb = nrms64[torch.arange(n, device=dev), arg_b]
    has_win = min_tb < 1e8
    ref_n = torch.where(has_win[:, None], win_nb, torch.zeros_like(win_nb))

    assert float((best_t_fus - min_tb).abs().max().item()) < 1e-11
    assert float((best_n_fus - ref_n).abs().max().item()) < 1e-11


# ---------------------------------------------------------------------------
# 3. Zero-Sync GPU Escalation Predicate & CUDA 12.6 Conditional-IF Graph Test
# ---------------------------------------------------------------------------


@pytest.mark.cuda
def test_gpu_escalation_predicate_and_cuda_cond_if_dispatcher() -> None:
    dev = torch.device("cuda")
    st = EscalationPredicateState.alloc(dev)
    st.reset_frame()

    # Step 1: Good progress -> no escalation
    st.e_before.fill_(10.0)
    st.e_after.fill_(5.0)
    st.t0_rejected.fill_(0)
    st.g_hinv_g.fill_(1.0)
    st.pg_vc_sq.fill_(1.0)
    update_escalation_predicate_gpu(st, max_escalations=2, stall_patience=2)
    assert not bool(st.esc_flag.item())
    assert int(st.stall_count.item()) == 0

    # Step 2: 1st stall step -> stall_count=1, still no escalation
    st.e_before.fill_(5.0)
    st.e_after.fill_(4.9999)
    update_escalation_predicate_gpu(st, max_escalations=2, stall_patience=2)
    assert not bool(st.esc_flag.item())
    assert int(st.stall_count.item()) == 1

    # Step 3: 2nd consecutive stall step -> triggers escalation!
    update_escalation_predicate_gpu(st, max_escalations=2, stall_patience=2)
    assert bool(st.esc_flag.item())
    assert int(st.escalations_used.item()) == 1
    assert int(st.stall_count.item()) == 0

    # Step 4: Converged below residual floor -> NEVER escalates even on rejection
    st.t0_rejected.fill_(1)
    st.g_hinv_g.fill_(1e-20)
    st.pg_vc_sq.fill_(1e-20)
    update_escalation_predicate_gpu(st, max_escalations=2, stall_patience=2)
    assert not bool(st.esc_flag.item())
    assert int(st.escalations_used.item()) == 1

    # Step 5: Unconverged rejection -> triggers 2nd (final) escalation; 3rd is capped
    st.g_hinv_g.fill_(0.5)
    st.pg_vc_sq.fill_(0.5)
    update_escalation_predicate_gpu(st, max_escalations=2, stall_patience=2)
    assert bool(st.esc_flag.item())
    assert int(st.escalations_used.item()) == 2
    update_escalation_predicate_gpu(st, max_escalations=2, stall_patience=2)
    assert not bool(st.esc_flag.item())
    assert int(st.escalations_used.item()) == 2

    # --- Full CUDA 12.6 Conditional-IF + C=3 Graph Dispatch Test with real fused Tier-0 & Zero-cuSOLVER Tier-1 ---
    n = 36
    xs = torch.linspace(0.0, 1.0, 6, device=dev)
    ys = torch.linspace(0.0, 1.0, 6, device=dev)
    grid_pts = torch.stack(torch.meshgrid(xs, ys, indexing="xy"), dim=-1).reshape(-1, 2)
    pos = torch.cat((grid_pts, torch.zeros((n, 1), device=dev)), dim=-1).float()
    src, dst = [], []
    for j in range(6):
        for i in range(6):
            u = j * 6 + i
            if i + 1 < 6:
                src.extend((u, u + 1))
                dst.extend((u + 1, u))
            if j + 1 < 6:
                src.extend((u, u + 6))
                dst.extend((u + 6, u))
    edges = torch.tensor([src, dst], dtype=torch.long, device=dev)
    pinned = torch.zeros(n, dtype=torch.bool, device=dev)
    pinned[0] = True
    pinned_u8 = pinned.to(torch.uint8)
    inertia = torch.ones(n, dtype=torch.float32, device=dev)
    h6 = torch.zeros((n, 6), dtype=torch.float32, device=dev)
    h6[:, :3] = 50.0
    graph = build_foundation_graph(edges, n, multigrid=True, coarse_levels=1, coarsen_mode="stiffness_twin_amg")
    cache = SAAMGStateCache()
    sa_state = cache.get_or_build(graph, pos, h6, inertia, max_coarse=8, is_cold_start=True)
    # Factor outside IF node (mandatory CUDA 12.6 rule!)
    bundle = build_honest_amg_bundle(h6, inertia, pinned, sa_state, pos, contact_pack=None)

    g64 = torch.randn((n, 3), dtype=torch.float64, device=dev).masked_fill(pinned[:, None], 0.0)
    V = torch.randn((n, 3, 4), dtype=torch.float64, device=dev) * 0.05
    BV = bundle.solver.spmv_batched(V)
    metric_ws = LocalMetricWorkspace.alloc(n, dev)
    sec_ws = Secant4DFusedWorkspace.alloc(n, dev)

    # Schedule triggering Tier-1 on iter 2 and iter 5 out of 6
    schedule = torch.tensor([False, False, True, False, False, True], dtype=torch.bool, device=dev)
    it_counter = torch.zeros((1,), dtype=torch.long, device=dev)
    gpu_t1_hits = torch.zeros((1,), dtype=torch.int32, device=dev)
    esc_flag = torch.zeros((1,), dtype=torch.bool, device=dev)
    t1_out = torch.zeros((n, 3), dtype=torch.float64, device=dev)

    def _reset() -> None:
        it_counter.zero_()
        gpu_t1_hits.zero_()
        esc_flag.zero_()
        t1_out.zero_()

    def _tier0() -> None:
        build_local_metric_f64_fused(h6, inertia, pinned=pinned, workspace=metric_ws)
        solve_subspace_4d_fused(V, BV, g64, pinned_u8, w_d=0.0, w_c=0.0, workspace=sec_ws)
        idx = it_counter.clamp(0, 5)
        esc_flag.copy_(torch.gather(schedule, 0, idx))
        it_counter.add_(1)

    def _tier1() -> None:
        p = solve_tier1_pcg_zero_cusolver(bundle.solver, -g64, n_cg=3)
        t1_out.copy_(p)
        gpu_t1_hits.add_(1)

    # A) Native CUDA 12.6 Conditional-IF (0 host syncs)
    disp_if = TieredGraphDispatcher(
        device=dev, esc_flag=esc_flag, tier0_fn=_tier0, tier1_fn=_tier1, mode="auto", chunk_c=3
    )
    rep_if = disp_if.capture(warmup_steps=2, reset_before_capture=_reset)
    assert rep_if.active_mode in ("cond_if", "chunk_c3")
    if supports_cuda_conditional_graph(dev):
        assert rep_if.active_mode == "cond_if"
        _reset()
        host_t1 = disp_if.run_loop(6)
        assert host_t1 == 0  # ZERO host-side Tier-1 dispatches!
        assert int(gpu_t1_hits.item()) == 2  # Triggered natively on GPU on iters 2 & 5!
        assert bool(torch.isfinite(t1_out).all()) and float(t1_out.norm().item()) > 0.0

    # B) Portable C=3 segmented static graphs
    disp_c3 = TieredGraphDispatcher(
        device=dev, esc_flag=esc_flag, tier0_fn=_tier0, tier1_fn=_tier1, mode="chunk_c3", chunk_c=3
    )
    rep_c3 = disp_c3.capture(warmup_steps=2, reset_before_capture=_reset)
    assert rep_c3.active_mode == "chunk_c3"
    _reset()
    host_t1_c3 = disp_c3.run_loop(6)
    assert host_t1_c3 == 2
    assert int(gpu_t1_hits.item()) == 2


# ---------------------------------------------------------------------------
# 4. End-to-End Fused vs Eager UnifiedSolver Parity on Real CUDA Scenes
# ---------------------------------------------------------------------------


@pytest.mark.cuda
@pytest.mark.parametrize(
    "scene_id,is_hoi",
    [
        ("spec_hetero_beam", False),
        ("cnt_bilateral_pinch", False),
        ("hoi_soft_pad_rigid_twist", True),
    ],
)
def test_unified_solver_fused_vs_eager_parity_cuda(scene_id: str, is_hoi: bool) -> None:
    dev = torch.device("cuda")
    torch.manual_seed(77)
    net = NPCOv2Net(use_learned_vcycle=True, width=32, latent_dim=8).to(dev).eval()
    problem = build_hoi_scene(scene_id, device=dev) if is_hoi else build_scene(scene_id, device=dev)

    x0 = problem.initial_positions.clone()
    v0 = torch.zeros_like(x0)
    b0 = problem.initial_body()
    ctrl = problem.control_at(0)

    cfg_eager = NPCOv2Config(width=32, latent_dim=8, use_learned_vcycle=True, max_escalations=2, use_fused_kernels=False)
    cfg_fused = NPCOv2Config(width=32, latent_dim=8, use_learned_vcycle=True, max_escalations=2, use_fused_kernels=True)

    bs_eager = NPCOv2BenchSolver(net, cfg_eager, name="eager")
    bs_fused = NPCOv2BenchSolver(net, cfg_fused, name="fused")
    bs_eager.reset_scene(problem)
    bs_fused.reset_scene(problem)

    out_e = bs_eager.solve_step(problem, x0, v0, b0, ctrl, problem.prepare_step(x0, b0, ctrl), K=6)
    out_f = bs_fused.solve_step(problem, x0, v0, b0, ctrl, problem.prepare_step(x0, b0, ctrl), K=6)

    assert not out_e.exploded and not out_f.exploded
    diff = float((out_f.positions - out_e.positions).abs().max().item())
    assert diff < 1e-5
    pen = problem.audit_penetrations(x0, out_f.positions, b0, out_f.body_positions)
    assert pen.total_violations == 0
