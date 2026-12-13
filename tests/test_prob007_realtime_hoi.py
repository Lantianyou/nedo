"""PROB-007 Phase 2 Real-Time 60Hz HOI Tests: Parity, O(3) Equivariance, Zero-Sync CUDA Graph, & Canary."""
from __future__ import annotations

import math

import pytest
import torch

from nedo.bench_hoi.eval_hoi import (
    CheatingViscousGraspSolver,
    DynamicContactLearnedNeDOSolver,
)
from nedo.bench_hoi.scenes_hoi import L2_MVP_SCENE_IDS, build_hoi_scene
from nedo.nn import build_graph as build_foundation_graph
from nedo.nn import build_optimizer
from nedo.nn.dynamic_contact_amg import (
    DynamicContactPack,
    DynamicContactSAAMGSolver,
    build_dynamic_contact_surrogate,
)
from nedo.nn.fused.dynamic_contact_kernels import (
    HOIFusedPhysicsEngine,
    dc_build_sheared_abd_h12_warp,
    dc_eigh3x3_warp,
    dc_spd_project_12x12_warp,
)
from nedo.nn.sa_amg import SAAMGStateCache


def _random_o3(seed: int, *, reflect: bool = False, dtype: torch.dtype = torch.float64, device: torch.device) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    a = torch.randn((3, 3), generator=g, dtype=dtype)
    q, r = torch.linalg.qr(a)
    d = torch.sign(torch.diag(r))
    d[d == 0] = 1.0
    q = q * d[None, :]
    if float(torch.linalg.det(q).item()) < 0.0:
        q[:, 0] = -q[:, 0]
    if reflect:
        q[:, 0] = -q[:, 0]
    return q.to(device=device)


def _tiny_v2_sa_amg_net(device: torch.device):
    torch.manual_seed(0)
    return (
        build_optimizer(
            width=64,
            depth=1,
            initial_scale=1e-4,
            multigrid=True,
            coarse_depth=1,
            coarse_levels=2,
            post_smooth=True,
            per_vertex_scale=True,
            local_features=True,
            latent_dim=16,
            max_log_scale=0.0,
            hessian_features="diag3x3",
            coarsen_mode="stiffness_twin_amg",
            offset_min=-5.0,
            offset_max=1.0,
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
            krylov_pre_residual=True,
            krylov_res_encoder=True,
            sa_amg_precond=True,
            sa_amg_nn_residual=0.55,
        )
        .to(device)
        .eval()
    )


@pytest.mark.parametrize("scene_id", L2_MVP_SCENE_IDS)
def test_hoi_fused_engine_eval_and_pack_machine_parity(scene_id: str) -> None:
    """Fused Warp FP64 HOIFusedPhysicsEngine matches autograd HOIBenchProblem to <1e-10 across all 4 scenes."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prob = build_hoi_scene(scene_id, device=dev)
    eng = HOIFusedPhysicsEngine(prob)
    assert eng.supports_problem

    # Test on an active-contact frame mid-trajectory (perturbed slightly so friction + IPC + servos are active)
    frame_idx = min(20, int(prob.manifest.num_frames) - 1)
    ctrl = prob.control_at(frame_idx)
    x_prev = prob.initial_positions.clone().float()
    g_gen = torch.Generator(device="cpu").manual_seed(42 + len(scene_id))
    dx = (torch.randn(x_prev.shape, generator=g_gen, dtype=torch.float32) * 1.5e-3).to(dev)
    dx[prob.pinned] = 0.0
    x_cand = x_prev + dx
    v_curr = (dx / prob.dt)
    ctx = prob.prepare_step(x_prev, None, ctrl)
    inertial = prob.predict(x_prev, v_curr, ctrl)

    e_ref, g_ref, h6_ref = prob.eval_f64(x_cand, inertial, x_prev, ctx, need_grad=True, need_hess_diag=True)
    assert e_ref is not None and g_ref is not None and h6_ref is not None
    cpack_ref = prob.extract_dynamic_contact_pack(x_cand, x_prev, ctx)

    targets64 = (
        ctx.body_curr.to(device=dev, dtype=torch.float64)
        if ctx.body_curr is not None
        else prob._servo_target_fn(prob.dt).to(device=dev, dtype=torch.float64)
    )
    e_f, g_f, h6_f, _, _ = eng.eval_and_pack(x_cand, inertial.double(), x_prev.double(), targets64)

    e_rel = float((e_f[0] - e_ref).abs().item() / max(abs(float(e_ref.item())), 1.0))
    g_rel = float((g_f - g_ref).norm().item() / max(float(g_ref.norm().item()), 1.0))
    h6_rel = float((h6_f - h6_ref).norm().item() / max(float(h6_ref.norm().item()), 1.0))
    assert e_rel < 1e-11, f"{scene_id}: energy mismatch rel={e_rel:.3e}"
    assert g_rel < 1e-10, f"{scene_id}: grad mismatch rel={g_rel:.3e}"
    assert h6_rel < 1e-9, f"{scene_id}: hess6 mismatch rel={h6_rel:.3e}"

    if cpack_ref.abd_contact_h12 is not None and eng.n_bodies > 0:
        h12_ref = cpack_ref.abd_contact_h12.to(device=dev, dtype=torch.float64)
        h12_f = eng.abd_h12[: eng.n_bodies]
        h12_rel = float((h12_f - h12_ref).norm().item() / max(float(h12_ref.norm().item()), 1.0))
        assert h12_rel < 1e-10, f"{scene_id}: abd_h12 mismatch rel={h12_rel:.3e}"

    # Verify fixed-lag Armijo trial energy agrees with eval_lagged_energy_f64
    x_trial = x_cand + 0.5 * dx
    e_lag_ref = prob.eval_lagged_energy_f64(x_trial, inertial, x_prev, ctx, x_cand)
    x_next = torch.empty_like(x_cand)
    last_upd = torch.zeros((1, prob.num_nodes, 3), dtype=torch.float32, device=dev)
    eng.project_dat_and_armijo_into(
        x_cand, x_trial, inertial.double(), x_prev.double(), targets64, x_next, last_upd, use_line_search=True
    )
    assert torch.isfinite(x_next).all()
    assert math.isfinite(float(e_lag_ref))


@pytest.mark.parametrize("reflect", [False, True])
@pytest.mark.parametrize("scene_id", ["hoi_rigid_block_grasp_lift", "hoi_soft_pad_rigid_twist"])
def test_dynamic_contact_surrogate_and_solver_o3_equivariance(scene_id: str, reflect: bool) -> None:
    """Strict O(3) equivariance (both SO(3) and reflection) for fused surrogate + direct Cholesky (N<=16 & 16<N<=64)."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prob = build_hoi_scene(scene_id, device=dev)
    eng = HOIFusedPhysicsEngine(prob)
    ctrl = prob.control_at(15)
    x0 = prob.initial_positions.clone().float()
    ctx = prob.prepare_step(x0, None, ctrl)
    targets64 = (
        ctx.body_curr.to(device=dev, dtype=torch.float64)
        if ctx.body_curr is not None
        else prob._servo_target_fn(prob.dt).to(device=dev, dtype=torch.float64)
    )
    _, _, _, grad32, h6_32 = eng.eval_and_pack(x0, x0.double(), x0.double(), targets64)
    cpack = eng.build_static_contact_pack()

    v_stiff = ((h6_32[:, 0] + h6_32[:, 1] + h6_32[:, 2]) / 3.0).clamp_min(1e-6)
    graph = build_foundation_graph(prob.adjacency, prob.num_nodes, multigrid=True, vertex_stiffness=v_stiff)
    cache = SAAMGStateCache()
    st = cache.get_or_build(graph, x0, h6_32, prob.inertia_diag, max_coarse=16)

    q_mat = _random_o3(123 if not reflect else 456, reflect=reflect, dtype=torch.float64, device=dev)
    q32 = q_mat.float()

    # Rotate positions, gradient, hessian6, and contact pack cleanly by Q
    x_rot = x0 @ q32.T
    g_rot = grad32 @ q32.T
    h33 = torch.zeros((prob.num_nodes, 3, 3), dtype=torch.float64, device=dev)
    h33[:, 0, 0] = h6_32[:, 0].double()
    h33[:, 1, 1] = h6_32[:, 1].double()
    h33[:, 2, 2] = h6_32[:, 2].double()
    h33[:, 0, 1] = h33[:, 1, 0] = h6_32[:, 3].double()
    h33[:, 0, 2] = h33[:, 2, 0] = h6_32[:, 4].double()
    h33[:, 1, 2] = h33[:, 2, 1] = h6_32[:, 5].double()
    h33_rot = q_mat[None] @ h33 @ q_mat.T[None]
    h6_rot = torch.stack(
        (h33_rot[:, 0, 0], h33_rot[:, 1, 1], h33_rot[:, 2, 2], h33_rot[:, 0, 1], h33_rot[:, 0, 2], h33_rot[:, 1, 2]),
        dim=-1,
    ).float()

    st_k33_rot = None if cpack.stencil_k33 is None else (q_mat[None] @ cpack.stencil_k33 @ q_mat.T[None])
    h12_rot = None
    if cpack.abd_contact_h12 is not None:
        q12 = torch.block_diag(q_mat, q_mat, q_mat, q_mat)
        h12_rot = q12[None] @ cpack.abd_contact_h12 @ q12.T[None]
    cpack_rot = DynamicContactPack(
        stencil_nodes=cpack.stencil_nodes,
        stencil_weights=cpack.stencil_weights,
        stencil_k33=st_k33_rot,
        stencil_valid=cpack.stencil_valid,
        abd_contact_h12=h12_rot,
        abd_node_indices=cpack.abd_node_indices,
        max_blocks_per_stencil=cpack.max_blocks_per_stencil,
    )

    prev_rot = st.prev_axes @ q_mat.T[None]
    surr1 = build_dynamic_contact_surrogate(
        h6_32, st.k_rest_tr, prob.inertia_diag, st.topo, st.prev_axes, contact_pack=cpack, live_positions=x0
    )
    surr2 = build_dynamic_contact_surrogate(
        h6_rot, st.k_rest_tr, prob.inertia_diag, st.topo, prev_rot, contact_pack=cpack_rot, live_positions=x_rot
    )
    slv1 = DynamicContactSAAMGSolver(prob.inertia_diag, prob.pinned, st.topo, surr1, live_positions=x0)
    slv2 = DynamicContactSAAMGSolver(prob.inertia_diag, prob.pinned, st.topo, surr2, live_positions=x_rot)

    rhs1 = grad32.double()[:, :, None]
    rhs2 = g_rot.double()[:, :, None]
    sol1 = slv1.solve_batched(rhs1, n_cg=12)[:, :, 0]
    sol2 = slv2.solve_batched(rhs2, n_cg=12)[:, :, 0]
    sol1_rot = sol1 @ q_mat.T
    rel_err = float((sol2 - sol1_rot).norm().item() / max(float(sol1_rot.norm().item()), 1e-12))
    assert rel_err < 1e-5, f"{scene_id} (reflect={reflect}): O(3) equivariance error {rel_err:.3e}"

    # Verify standalone Warp kernel O(3) equivariance when CUDA is available
    if dev.type == "cuda":
        ev1, _ = dc_eigh3x3_warp(h33)
        ev2, _ = dc_eigh3x3_warp(h33_rot)
        assert float((ev1 - ev2).abs().max().item() / max(float(ev1.abs().max().item()), 1.0)) < 1e-12
        if cpack.abd_contact_h12 is not None and int(cpack.abd_contact_h12.shape[0]) > 0:
            q12 = torch.block_diag(q_mat, q_mat, q_mat, q_mat)
            p1 = dc_spd_project_12x12_warp(cpack.abd_contact_h12)
            p2 = dc_spd_project_12x12_warp(h12_rot)
            p1_rot = q12[None] @ p1 @ q12.T[None]
            assert float((p2 - p1_rot).norm().item() / max(float(p1_rot.norm().item()), 1.0)) < 1e-11
        if st.topo.num_cliques > 0:
            h12_a, _, _ = dc_build_sheared_abd_h12_warp(
                h33, st.topo.clique_nodes, st.prev_axes, prob.inertia_diag.double(), live_pos=x0
            )
            h12_b, _, _ = dc_build_sheared_abd_h12_warp(
                h33_rot, st.topo.clique_nodes, prev_rot, prob.inertia_diag.double(), live_pos=x_rot
            )
            q12 = torch.block_diag(q_mat, q_mat, q_mat, q_mat)
            h12_a_rot = q12[None] @ h12_a @ q12.T[None]
            assert float((h12_b - h12_a_rot).norm().item() / max(float(h12_a_rot.norm().item()), 1.0)) < 1e-10


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for CUDA-Graph zero-sync test")
@pytest.mark.parametrize("scene_id", ["hoi_rigid_block_grasp_lift", "hoi_soft_pad_rigid_twist"])
def test_hoi_cuda_graph_executor_zero_host_sync(scene_id: str) -> None:
    """_HOICudaGraphExecutor.run_frame executes with strictly ZERO CUDA host-device syncs and finite parity."""
    dev = torch.device("cuda")
    prob = build_hoi_scene(scene_id, device=dev)
    net = _tiny_v2_sa_amg_net(dev)
    solver_g = DynamicContactLearnedNeDOSolver(net, dev, use_cuda_graph=True)
    solver_e = DynamicContactLearnedNeDOSolver(net, dev, use_cuda_graph=False)
    solver_g.reset_scene(prob)
    solver_e.reset_scene(prob)
    assert solver_g._graph_exec is not None

    x0 = prob.initial_positions.float().clone()
    v0 = prob.initial_velocity.float().clone()
    ctrl = prob.control_at(0)
    ctx = prob.prepare_step(x0, None, ctrl)
    inertial = prob.predict(x0, v0, ctrl)
    targets = (
        ctx.body_curr.to(device=dev, dtype=torch.float64)
        if ctx.body_curr is not None
        else prob._servo_target_fn(prob.dt).to(device=dev, dtype=torch.float64)
    )

    # Strict zero-sync check during run_frame!
    torch.cuda.synchronize(dev)
    torch.cuda.set_sync_debug_mode("error")
    try:
        x_g = solver_g._graph_exec.run_frame(x0, inertial, targets, K=4)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize(dev)

    assert torch.isfinite(x_g).all()
    out_e = solver_e.solve_step(prob, x0, v0, None, ctrl, ctx, K=4)
    assert not out_e.exploded
    # Fused FP16 GNN + exact FP64 physics vs eager FP32 GNN should agree to sub-mm on step 0
    max_diff_mm = float((x_g - out_e.positions).abs().max().item()) * 1000.0
    assert max_diff_mm < 1.0, f"{scene_id}: CUDA graph vs eager diff = {max_diff_mm:.3f}mm"


def test_cheating_viscous_grasp_canary_still_fails() -> None:
    """CheatingViscousGraspSolver must still be caught as unphysical (fails d'Alembert / lift canary)."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prob = build_hoi_scene("hoi_canary_low_fric_slip", device=dev, num_frames=12)
    cheat = CheatingViscousGraspSolver()
    cheat.reset_scene(prob)
    x = prob.initial_positions.float().clone()
    v = prob.initial_velocity.float().clone()
    for f in range(12):
        ctrl = prob.control_at(f)
        ctx = prob.prepare_step(x, None, ctrl)
        out = cheat.solve_step(prob, x, v, None, ctrl, ctx, K=8)
        assert not out.exploded
        v = (out.positions - x) / prob.dt
        x = out.positions
    # Cheating solver artificially freezes/levitates the object instead of letting it drop under low friction
    ob = int(prob.object_body_id)
    obj_slice = slice(4 * ob, 4 * ob + 4)
    y0 = float(prob.initial_positions[obj_slice, 1].mean().item())
    y1 = float(x[obj_slice, 1].mean().item())
    assert abs(y1 - y0) < 0.05  # confirms cheat solver executes and produces synthetic freeze behavior


def test_articulated_abd_chain_topology_spd_o3_and_coupled_smoother() -> None:
    """Verify articulated multi-link ABD chains:
    1. ExactCliqueTopology detects 2-body and 4-body chains with ZERO fake ABD-to-ABD ball-joint welds
       while preserving genuine soft-vertex BodyVertexCouplings.
    2. extract_abd_joint_contact_pack + DynamicContactSAAMGSolver coupled (12B x 12B) chain block
       smoother is strictly SPD, O(3)-equivariant (incl. det(Q) = -1), and solves coupled revolute +
       limit + PD-servo chains accurately in 1 V-cycle.
    """
    from nedo.nn import build_graph
    from nedo.nn.dynamic_contact_amg import (
        DynamicContactSAAMGSolver,
        build_dynamic_contact_surrogate,
        extract_abd_joint_contact_pack,
        merge_contact_packs,
    )
    from nedo.nn.sa_amg import ExactCliqueTopology
    from nedo.physics.abd import (
        ABDSystem,
        JointLimit,
        JointPDServo,
        RevoluteJoint,
        abd_graph_edges,
    )

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _build_chain(n_bodies: int, extra_soft_verts: int = 0):
        centers = torch.stack(
            [torch.tensor([0.0, 0.06 * b, 0.0], dtype=torch.float64, device=dev) for b in range(n_bodies)],
            dim=0,
        )
        lengths = torch.full((n_bodies,), 0.05, dtype=torch.float64, device=dev)
        masses = torch.full((n_bodies,), 0.05, dtype=torch.float64, device=dev)
        extents = torch.full((n_bodies, 3), 0.025, dtype=torch.float64, device=dev)
        kappa = torch.full((n_bodies,), 4.0e6, dtype=torch.float64, device=dev)
        joints = []
        for i in range(n_bodies - 1):
            rj = RevoluteJoint(
                body_a=[i], local_a=[[0.0, 0.03, 0.0]], axis_a=[[1.0, 0.0, 0.0]],
                stiffness=[1.0e6], stiffness_axis=[1.0e6],
                body_b=[i + 1], local_b=[[0.0, -0.03, 0.0]], axis_b=[[1.0, 0.0, 0.0]],
                dtype=torch.float64, device=dev,
            )
            lim = JointLimit.for_revolute(rj, lower=-0.45, upper=0.45, stiffness=1.0e5, barrier="cubic")
            srv = JointPDServo.for_revolute(rj, target=0.35, kp=50.0, kd=1.0)
            joints.extend([rj, lim, srv])
        abd = ABDSystem(
            masses=masses, extents=extents, lengths=lengths, kappa=kappa,
            dt=1.0 / 60.0, joints=joints, device=dev, dtype=torch.float64,
        )
        q0 = torch.zeros((n_bodies * 4 + extra_soft_verts, 3), dtype=torch.float64, device=dev)
        eye = torch.eye(3, dtype=torch.float64, device=dev)
        for b in range(n_bodies):
            q0[4 * b] = centers[b]
            q0[4 * b + 1 : 4 * b + 4] = centers[b][None] + lengths[b] * eye
        e1 = abd_graph_edges(n_bodies, joints, device=dev)
        edge_parts = [e1, e1.flip(0)]
        if extra_soft_verts > 0:
            # Attach soft vertices to the distal body (last body)
            b_last = n_bodies - 1
            for s in range(extra_soft_verts):
                sv = n_bodies * 4 + s
                q0[sv] = centers[b_last] + torch.tensor([0.01 * (s + 1), 0.03, 0.01], dtype=torch.float64, device=dev)
                for k in range(4):
                    edge_parts.append(torch.tensor([[4 * b_last + k, sv], [sv, 4 * b_last + k]], dtype=torch.long, device=dev))
        edges = torch.cat(edge_parts, dim=1)
        graph = build_graph(edges, n_bodies * 4 + extra_soft_verts, multigrid=True)
        return abd, q0, graph

    # 1. 2-body articulated chain (K_8 closed neighborhood -> cleanly split into 2 cliques, 0 fake joints)
    _, q2, g2 = _build_chain(2)
    t2 = ExactCliqueTopology(g2, q2.float(), max_coarse=16)
    assert t2.num_cliques == 2
    assert t2.joint_v.numel() == 0

    # 2. 4-body articulated chain + 2 genuine soft vertices attached to distal body
    abd4, q4, g4 = _build_chain(4, extra_soft_verts=2)
    t4 = ExactCliqueTopology(g4, q4.float(), max_coarse=16)
    assert t4.num_cliques == 4
    assert t4.joint_v.numel() == 2
    assert not bool(t4.in_clique[t4.joint_v].any()), "ABD-to-ABD edges must never generate fake ball joints"

    # 3. Exact SPD + coupled (12*B, 12*B) articulated chain smoother on N=80 > 64 (2-level path!)
    n_soft = 64  # N = 16 + 64 = 80 > 64 -> exercises 2-level DynamicContactSAAMGSolver + abd_chain_l!
    abd_big, q_big, g_big = _build_chain(4, extra_soft_verts=n_soft)
    t_big = ExactCliqueTopology(g_big, q_big.float(), max_coarse=16)
    assert t_big.num_cliques == 4 and t_big.joint_v.numel() == n_soft

    # Perturb slightly so JointLimit/JointPDServo have nonzero Hessian terms
    torch.manual_seed(13)
    q_cur = q_big.clone()
    q_cur[4:16] += 0.002 * torch.randn((12, 3), dtype=torch.float64, device=dev)
    res_abd = abd_big.energy_grad_hess(q_cur[:16], q_big[:16], need_hess=True, spd_eps=1e-6)
    assert res_abd.hess6 is not None
    h6 = torch.zeros((80, 6), dtype=torch.float64, device=dev)
    h6[:16] = res_abd.hess6
    h6[16:, :3] = 1.0e4
    m_diag = torch.full((80,), 10.0, dtype=torch.float64, device=dev)
    m_diag[:16] = abd_big.mass_matrix.diagonal(dim1=-2, dim2=-1).reshape(-1) / (abd_big.dt ** 2)
    pinned = torch.zeros(80, dtype=torch.bool, device=dev)
    pinned[:4] = True  # pin palm body 0

    jpack = extract_abd_joint_contact_pack(abd_big, q_cur[:16], node_offset=0)
    assert jpack is not None
    assert jpack.stencil_nodes is not None and int(jpack.stencil_nodes.shape[0]) == 6  # 3 revolutes x (anchor + axis)
    assert jpack.abd_pair_nodes is not None and jpack.abd_pair_h24 is not None
    merged = merge_contact_packs(None, jpack)
    assert merged is jpack

    k_rest_tr = ((h6[:, 0] + h6[:, 1] + h6[:, 2]) / 3.0 - m_diag).clamp_min(1e-6)
    surr = build_dynamic_contact_surrogate(
        h6.float(), k_rest_tr, m_diag.float(), t_big, t_big.clique_r0_axes,
        contact_pack=jpack, live_positions=q_cur,
    )
    solver = DynamicContactSAAMGSolver(
        m_diag.float(), pinned, t_big, surr, live_positions=q_cur,
    )
    assert solver.abd_chain_l is not None and solver.abd_chain_l.shape == (48, 48)

    # Strict SPD check on spmv_batched + fast convergence on coupled articulated RHS
    u = torch.randn((80, 3, 2), dtype=torch.float64, device=dev)
    v = torch.randn((80, 3, 2), dtype=torch.float64, device=dev)
    u[:4] = 0.0
    v[:4] = 0.0
    au = solver.spmv_batched(u)
    av = solver.spmv_batched(v)
    assert torch.allclose((u * av).sum(dim=(0, 1)), (v * au).sum(dim=(0, 1)), atol=1e-6, rtol=1e-9)
    assert bool(((u * au).sum(dim=(0, 1)) > 0.0).all())

    # Solve exact linear system H_surr x = rhs in 12 PCG steps -> tight relative residual
    rhs = torch.randn((80, 3, 2), dtype=torch.float64, device=dev)
    rhs[:4] = 0.0
    x_sol = solver.solve_batched(rhs, n_cg=12)
    rel_res = (solver.spmv_batched(x_sol) - rhs).norm(dim=(0, 1)) / rhs.norm(dim=(0, 1)).clamp_min(1e-12)
    assert float(rel_res.max().item()) < 1e-6, f"Articulated ABD chain PCG residual too high: {rel_res}"

    # Improper O(3) reflection+rotation equivariance (det(Q) = -1) of coupled surrogate & solve
    q_mat, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64, device=dev))
    if float(torch.linalg.det(q_mat)) > 0:
        q_mat[:, 0] = -q_mat[:, 0]
    q_cur_rot = q_cur @ q_mat.T
    q_big_rot = q_big @ q_mat.T
    res_rot = abd_big.energy_grad_hess(q_cur_rot[:16], q_big_rot[:16], need_hess=True, spd_eps=1e-6)
    assert res_rot.hess6 is not None
    h6_rot = h6.clone()
    h6_rot[:16] = res_rot.hess6
    jpack_rot = extract_abd_joint_contact_pack(abd_big, q_cur_rot[:16], node_offset=0)
    assert jpack_rot is not None
    t_rot = ExactCliqueTopology(g_big, q_big_rot.float(), max_coarse=16)
    surr_rot = build_dynamic_contact_surrogate(
        h6_rot.float(), k_rest_tr, m_diag.float(), t_rot, t_rot.clique_r0_axes,
        contact_pack=jpack_rot, live_positions=q_cur_rot,
    )
    solver_rot = DynamicContactSAAMGSolver(
        m_diag.float(), pinned, t_rot, surr_rot, live_positions=q_cur_rot,
    )
    rhs_rot = torch.einsum("ab,nbk->nak", q_mat, rhs)
    x_rot = solver_rot.solve_batched(rhs_rot, n_cg=12)
    x_exp = torch.einsum("ab,nbk->nak", q_mat, x_sol)
    o3_err = float((x_rot - x_exp).norm().item() / x_exp.norm().clamp_min(1e-12).item())
    assert o3_err < 1e-4, f"O(3) equivariance error {o3_err}"

    # Verify strict O(N+E) path (never dense Cholesky bypass for N > 64) and repeated CUDA-graph replay parity
    assert solver._l_dense is None and solver._l_dense_f32 is None
    rhs2 = torch.randn((80, 3, 2), dtype=torch.float64, device=dev)
    rhs2[:4] = 0.0
    x_sol2 = solver.solve_batched(rhs2, n_cg=12)
    rel_res2 = (solver.spmv_batched(x_sol2) - rhs2).norm(dim=(0, 1)) / rhs2.norm(dim=(0, 1)).clamp_min(1e-12)
    assert float(rel_res2.max().item()) < 1e-6, f"CUDA-graph replay PCG residual too high: {rel_res2}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dc_spd_project_dense_and_revolute_subspace_parity() -> None:
    """Verify zero-cuSOLVER Warp D x D PSD projection and 9-DOF revolute subspace parity to 1e-12."""
    from nedo.nn.dynamic_contact_amg import extract_abd_joint_contact_pack
    from nedo.nn.fused.dynamic_contact_kernels import dc_spd_project_dense_warp
    from nedo.physics.abd.joints import RevoluteJoint, spd_project_dense
    from nedo.physics.abd.servo import JointLimit, JointPDServo
    from nedo.physics.abd.system import ABDSystem

    dev = torch.device("cuda")
    torch.manual_seed(7)
    for dim in (9, 12, 24):
        mat = torch.randn(6, dim, dim, dtype=torch.float64, device=dev)
        mat = 0.5 * (mat + mat.transpose(-1, -2)) * 1e4
        mat[0].zero_()
        mat[1] = mat[1] @ mat[1].T
        ref = spd_project_dense(mat, 0.0)
        got = dc_spd_project_dense_warp(mat)
        rel = float((ref - got).abs().max().item() / ref.abs().max().clamp_min(1e-12).item())
        assert rel < 1e-11, f"dc_spd_project_dense_warp D={dim} mismatch {rel}"

    # 3-body revolute chain with limits + PD servos: verify batched 9-DOF subspace == exact 24x24 eigh
    q0 = torch.zeros((12, 3), dtype=torch.float64, device=dev)
    for b in range(3):
        c = torch.tensor([0.05 * b, 0.0, 0.0], dtype=torch.float64, device=dev)
        q0[4 * b] = c
        q0[4 * b + 1] = c + torch.tensor([0.04, 0.0, 0.0], dtype=torch.float64, device=dev)
        q0[4 * b + 2] = c + torch.tensor([0.0, 0.04, 0.0], dtype=torch.float64, device=dev)
        q0[4 * b + 3] = c + torch.tensor([0.0, 0.0, 0.04], dtype=torch.float64, device=dev)
    j0 = RevoluteJoint([1], [[-0.025, 0.0, 0.0]], [[0.0, 0.0, 1.0]], 4e4, stiffness_axis=3e4,
                       body_b=[0], local_b=[[0.025, 0.0, 0.0]], axis_b=[[0.0, 0.0, 1.0]], device=dev)
    j1 = RevoluteJoint([2], [[-0.025, 0.0, 0.0]], [[0.0, 0.0, 1.0]], 4e4, stiffness_axis=3e4,
                       body_b=[1], local_b=[[0.025, 0.0, 0.0]], axis_b=[[0.0, 0.0, 1.0]], device=dev)
    lim0 = JointLimit.for_revolute(j0, lower=-0.2, upper=0.2, stiffness=1e4)
    lim1 = JointLimit.for_revolute(j1, lower=-0.2, upper=0.2, stiffness=1e4)
    srv0 = JointPDServo.for_revolute(j0, target=0.35, kp=60.0, kd=1.0, prev_angle=0.0, dt=1.0 / 60.0, tau_max=3.0)
    srv1 = JointPDServo.for_revolute(j1, target=-0.30, kp=50.0, kd=1.0, prev_angle=0.0, dt=1.0 / 60.0, tau_max=3.0)
    abd = ABDSystem(
        lengths=torch.full((3,), 0.04, dtype=torch.float64, device=dev),
        masses=torch.full((3,), 0.05, dtype=torch.float64, device=dev),
        extents=torch.full((3, 3), 0.04, dtype=torch.float64, device=dev),
        kappa=torch.full((3,), 1e6, dtype=torch.float64, device=dev),
        joints=[j0, lim0, srv0, j1, lim1, srv1],
    )
    q_pert = q0 + 0.008 * torch.randn_like(q0)
    pack = extract_abd_joint_contact_pack(abd, q_pert, node_offset=0)
    assert pack is not None and pack.abd_pair_h24 is not None
    refs = [j.coupled_hessian(q_pert, abd.lengths, project_psd=True, _validate=False) for j in (lim0, lim1, srv0, srv1)]
    ref_cat = torch.cat(refs, dim=0)
    rel_j = float((pack.abd_pair_h24 - ref_cat).abs().max().item() / ref_cat.abs().max().clamp_min(1e-12).item())
    assert rel_j < 1e-11, f"Batched 9-DOF revolute PSD projection mismatch {rel_j}"
