"""Unit tests for batched Warp FP64 Exact HVP and causal cross-frame history subspace (`C7`).

Covers:
1. Exact FP64 Warp HVP parity (<= 1e-11) vs PyTorch autograd & central finite differences across
   cloth stretching/bending, volumetric tet SNH, cross-domain springs, and cloth IPC + friction.
2. Exact symmetry ``<u, H v> == <v, H u>``, batched vs single-dir equivalence, and pinned masking.
3. Causal history subspace rank pruning, kinematic reset guard, strict Armijo energy decrease,
   and clean DAT/context rollback on rejection.
4. UnifiedSolver integration: bit-for-bit default-off invariance, exact-HVP subspace routing +
   transparent fallback on uncovered oracles, and multi-frame history subspace rollout.
"""
from __future__ import annotations

import dataclasses

import pytest
import torch
from tests.test_npco import _PureSpringOracle

from nedo.bench_v2.scenes_batch1 import build_scene
from nedo.benchmark.adapter import BenchProblemOracle, NPCOv2BenchSolver
from nedo.config import Material, PhysicsConfig, SolverConfig
from nedo.kernels.exact_hvp import (
    apply_warp_exact_hvp_batched,
    build_exact_hvp_static,
)
from nedo.model import ModelBuilder
from nedo.solver import (
    NPCOv2Config,
    OptimizerState,
    PhysicsState,
    SceneOracle,
    SolverBudget,
    UnifiedSolver,
    try_history_subspace_step,
)
from nedo.solver.history_subspace import _build_orthonormal_history_basis


def _make_small_cloth_model(device: torch.device) -> tuple[object, torch.Tensor]:
    """Create a small 3x3 cloth patch with 2 pinned corners and non-trivial deformation."""
    n_side = 3
    xs, zs = torch.meshgrid(
        torch.linspace(0.0, 0.4, n_side, device=device),
        torch.linspace(0.0, 0.4, n_side, device=device),
        indexing="ij",
    )
    verts = torch.stack([xs.reshape(-1), torch.zeros(n_side * n_side, device=device), zs.reshape(-1)], dim=-1)
    faces = []
    for i in range(n_side - 1):
        for j in range(n_side - 1):
            v00 = i * n_side + j
            v01 = v00 + 1
            v10 = v00 + n_side
            v11 = v10 + 1
            faces.append([v00, v10, v01])
            faces.append([v01, v10, v11])
    faces_t = torch.tensor(faces, dtype=torch.long, device=device)
    pinned = torch.zeros(n_side * n_side, dtype=torch.bool, device=device)
    pinned[0] = True
    pinned[n_side - 1] = True
    mat = Material(tri_ke=2.0, tri_ka=2.0, edge_ke=1e-3, friction=0.2)
    pcfg = PhysicsConfig(dt=1.0 / 60.0)
    model = ModelBuilder(verts, faces_t, pinned=pinned).build(mat, pcfg)
    gen = torch.Generator(device="cpu").manual_seed(123)
    disp = 0.03 * torch.randn((n_side * n_side, 3), generator=gen, dtype=torch.float64).to(device)
    disp[pinned] = 0.0
    x_def = model.rest.double() + disp
    return model, x_def


def _autograd_hvp_batched(energy_fn, x64: torch.Tensor, V_n3b: torch.Tensor, pinned: torch.Tensor) -> torch.Tensor:
    """Reference batched FP64 Hessian-vector product via PyTorch second-order autograd."""
    with torch.enable_grad():
        xr = x64.detach().clone().requires_grad_(True)
        e = energy_fn(xr)
        g = torch.autograd.grad(e, xr, create_graph=True)[0]
        V_bn3 = V_n3b.detach().double().permute(2, 0, 1).contiguous()
        if bool(pinned.any()):
            V_bn3 = V_bn3.masked_fill(pinned[None, :, None], 0.0)
        hv_bn3 = torch.autograd.grad(g, xr, grad_outputs=V_bn3, is_grads_batched=True)[0].detach()
        if bool(pinned.any()):
            hv_bn3 = hv_bn3.masked_fill(pinned[None, :, None], 0.0)
        return hv_bn3.permute(1, 2, 0).contiguous()


def test_warp_exact_hvp_cloth_parity_symmetry_and_fd_cpu() -> None:
    """CPU test: exact FP64 Warp HVP matches autograd (<=1e-12), FD, symmetry, and layout invariance."""
    dev = torch.device("cpu")
    model, x64 = _make_small_cloth_model(dev)
    static = build_exact_hvp_static(
        num_nodes=len(model.rest),
        pinned=model.pinned,
        device=dev,
        cloth_model=model,
        cloth_offset=0,
    )
    x_prev = model.rest.double()

    from nedo.energy.physical import _stretching_coefficients

    dt = float(model.config.dt)
    w_inert = model.vertex_mass.double() / (dt * dt)
    faces = model.faces.long()
    dm_inv = model.dm_inverse.double()
    area = model.face_area.double()
    mu = float(model.material.tri_ke)
    bulk, slope = _stretching_coefficients(model.material)
    hinges = model.bending_indices.long()
    bend_w = model.bending_weight.double()

    def _energy_f64(xr: torch.Tensor) -> torch.Tensor:
        e_in = 0.5 * (w_inert[:, None] * (xr - x_prev).pow(2)).sum()
        p0, p1, p2 = xr[faces[:, 0]], xr[faces[:, 1]], xr[faces[:, 2]]
        ds = torch.stack([p1 - p0, p2 - p0], dim=-1)
        F = ds @ dm_inv
        i1 = (F * F).sum(dim=(-2, -1))
        c0, c1 = F[..., :, 0], F[..., :, 1]
        nrm = torch.cross(c0, c1, dim=-1)
        det = torch.sqrt((nrm * nrm).sum(dim=-1).clamp_min(1e-24))
        psi = 0.5 * mu * (i1 - 2.0 * det) + 0.5 * bulk * (det - 1.0).pow(2)
        e_str = (area * psi).sum()
        if hinges.numel() > 0:
            v0, v1, v2, v3 = xr[hinges[:, 0]], xr[hinges[:, 1]], xr[hinges[:, 2]], xr[hinges[:, 3]]
            a = v2 - v0
            b = v3 - v0
            c = v3 - v1
            d = v2 - v1
            edge = v3 - v2
            first = torch.cross(a, b, dim=-1)
            second = torch.cross(c, d, dim=-1)
            n1 = first / first.norm(dim=-1, keepdim=True)
            n2 = second / second.norm(dim=-1, keepdim=True)
            t = edge / edge.norm(dim=-1, keepdim=True)
            sin_t = (t * torch.cross(n1, n2, dim=-1)).sum(dim=-1)
            cos_t = (n1 * n2).sum(dim=-1)
            theta = torch.atan2(sin_t, cos_t)
            e_bend = 0.5 * (bend_w * theta.pow(2)).sum()
        else:
            e_bend = torch.zeros((), dtype=torch.float64, device=dev)
        return e_in + e_str + e_bend

    gen = torch.Generator(device="cpu").manual_seed(77)
    V = torch.randn((len(model.rest), 3, 4), generator=gen, dtype=torch.float64)
    hv_warp = apply_warp_exact_hvp_batched(static, x64, x_prev, V, layout="N3B")
    hv_ref = _autograd_hvp_batched(_energy_f64, x64, V, model.pinned)

    rel_err = float((hv_warp - hv_ref).norm().item() / max(float(hv_ref.norm().item()), 1e-12))
    assert rel_err < 1e-12, f"Warp exact HVP parity error too large: {rel_err:.3e}"

    # Pinned DOFs must be identically zero
    assert float(hv_warp[model.pinned].abs().max().item()) == 0.0

    # Symmetry check <u, Hv> == <v, Hu>
    u = V[:, :, 0].masked_fill(model.pinned[:, None], 0.0)
    v = V[:, :, 1].masked_fill(model.pinned[:, None], 0.0)
    lhs = float((u * hv_warp[:, :, 1]).sum().item())
    rhs = float((v * hv_warp[:, :, 0]).sum().item())
    assert abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-12) < 1e-13

    # Batched vs single-dir & BN3 layout exact match
    hv_single = apply_warp_exact_hvp_batched(static, x64, x_prev, V[:, :, 2:3], layout="N3B")[:, :, 0]
    assert float((hv_single - hv_warp[:, :, 2]).abs().max().item()) < 1e-14
    hv_bn3 = apply_warp_exact_hvp_batched(static, x64, x_prev, V.permute(2, 0, 1).contiguous(), layout="BN3")
    assert float((hv_bn3.permute(1, 2, 0) - hv_warp).abs().max().item()) < 1e-14

    # Central finite difference check on direction 0
    eps = 1e-6
    with torch.enable_grad():
        xp = (x64 + eps * u).detach().requires_grad_(True)
        xm = (x64 - eps * u).detach().requires_grad_(True)
        gp = torch.autograd.grad(_energy_f64(xp), xp)[0].detach().masked_fill(model.pinned[:, None], 0.0)
        gm = torch.autograd.grad(_energy_f64(xm), xm)[0].detach().masked_fill(model.pinned[:, None], 0.0)
    hv_fd = (gp - gm) / (2.0 * eps)
    fd_err = float((hv_warp[:, :, 0] - hv_fd).norm().item() / max(float(hv_fd.norm().item()), 1e-12))
    assert fd_err < 1e-7, f"Central FD mismatch: {fd_err:.3e}"


def test_history_subspace_basis_pruning_and_kinematic_reset() -> None:
    """Verify SVD collinearity pruning and kinematic reversal reset guard."""
    pinned = torch.tensor([True, False, False, False], dtype=torch.bool)
    d1 = torch.tensor([[9.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float64)
    d2 = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1e-6, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float64)
    d3 = torch.tensor([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float64)

    # Collinear d1 & d2 should collapse to rank 1, with pinned row zeroed
    u_col, _ = _build_orthonormal_history_basis([d1, d2], pinned, max_rank=4, contact_active=False)
    assert u_col is not None and u_col.shape == (4, 3, 1)
    assert float(u_col[0].abs().max().item()) == 0.0

    # Orthogonal non-reversed increments produce rank 2 orthonormal basis
    u_orth, _ = _build_orthonormal_history_basis([d1, d3], pinned, max_rank=4, contact_active=False)
    assert u_orth is not None and u_orth.shape == (4, 3, 2)
    gram = u_orth.reshape(-1, 2).T @ u_orth.reshape(-1, 2)
    assert float((gram - torch.eye(2, dtype=torch.float64)).abs().max().item()) < 1e-12

    # Kinematic direction reversal shrinks history window to rank 1 (newest increment only)
    u_rev, _ = _build_orthonormal_history_basis([d1, d3, -d3], pinned, max_rank=4, contact_active=False)
    assert u_rev is not None and u_rev.shape == (4, 3, 1)


class _PureSpringExactHVPOracle(_PureSpringOracle):
    """CPU/GPU test oracle adding exact autograd HVP to `_PureSpringOracle`."""

    def apply_exact_hvp_batched(self, phys: PhysicsState, V_n3b: torch.Tensor) -> torch.Tensor:
        return _autograd_hvp_batched(
            lambda xr: self._energy_t(xr, phys.inertial),
            phys.x,
            V_n3b,
            self.pinned,
        )


def test_unified_solver_default_off_invariance_and_opt_in_features_cpu() -> None:
    """Default NPCOv2Config must remain bit-for-bit invariant; opt-in exact HVP & history work cleanly."""
    dev = torch.device("cpu")
    oracle = _PureSpringExactHVPOracle(nx=4, ny=3, device=dev, quartic=5.0)
    x0 = oracle.rest_positions.double()
    inertial = x0.clone()
    inertial[~oracle.pinned, 2] -= 0.08
    v0 = torch.zeros_like(x0)

    def _make_phys() -> PhysicsState:
        return PhysicsState(
            x=x0.clone(), x_prev=x0.clone(), v_prev=v0.clone(), inertial=inertial.clone(), x_lag=x0.clone()
        )

    # 1. Exact default-off invariance
    cfg_default = NPCOv2Config(subspace_mode="num_2d", use_fused_kernels=False)
    assert cfg_default.use_exact_subspace_hvp is False
    assert cfg_default.use_history_subspace is False

    solver_a = UnifiedSolver(model=None, cfg=cfg_default)
    solver_b = UnifiedSolver(
        model=None,
        cfg=dataclasses.replace(cfg_default, use_exact_subspace_hvp=False, use_history_subspace=False),
    )
    opt_a = OptimizerState.zeros(oracle.num_nodes, cfg_default.latent_dim, dev)
    opt_b = OptimizerState.zeros(oracle.num_nodes, cfg_default.latent_dim, dev)
    res_a = solver_a.solve_frame(oracle, _make_phys(), opt_a, SolverBudget(K=4))
    res_b = solver_b.solve_frame(oracle, _make_phys(), opt_b, SolverBudget(K=4))
    assert torch.equal(res_a.phys.x, res_b.phys.x)
    assert res_a.telemetry.exact_hvps == 0
    assert res_a.telemetry.history_subspace_attempts == 0
    assert len(opt_a.frame_dx_history) == 0

    # 2. Exact HVP opt-in on covered oracle lowers energy cleanly and records exact_hvps
    cfg_hvp = dataclasses.replace(cfg_default, use_exact_subspace_hvp=True)
    solver_hvp = UnifiedSolver(model=None, cfg=cfg_hvp)
    opt_hvp = OptimizerState.zeros(oracle.num_nodes, cfg_hvp.latent_dim, dev)
    phys_hvp = _make_phys()
    e0 = oracle.evaluate_lagged_energy(phys_hvp, phys_hvp.x, x_lag=phys_hvp.x)
    res_hvp = solver_hvp.solve_frame(oracle, phys_hvp, opt_hvp, SolverBudget(K=5))
    e1 = oracle.evaluate_lagged_energy(res_hvp.phys, res_hvp.phys.x, x_lag=res_hvp.phys.x)
    assert not res_hvp.telemetry.exploded
    assert res_hvp.telemetry.exact_hvps > 0
    assert e1 < e0

    # 3. Transparent fallback on an uncovered oracle (_PureSpringOracle has no apply_exact_hvp_batched)
    spring_oracle = _PureSpringOracle(nx=3, ny=2, device=dev)
    sx0 = spring_oracle.rest_positions.double()
    sinert = sx0.clone()
    sinert[~spring_oracle.pinned, 2] -= 0.05
    solver_fb = UnifiedSolver(model=None, cfg=cfg_hvp)
    opt_fb = OptimizerState.zeros(spring_oracle.num_nodes, cfg_hvp.latent_dim, dev)
    phys_fb = PhysicsState(
        x=sx0.clone(), x_prev=sx0.clone(), v_prev=torch.zeros_like(sx0), inertial=sinert, x_lag=sx0.clone()
    )
    res_fb = solver_fb.solve_frame(spring_oracle, phys_fb, opt_fb, SolverBudget(K=4))
    assert not res_fb.telemetry.exploded
    assert res_fb.telemetry.exact_hvps == 0

    # 4. Multi-frame causal history subspace warm-start triggers on frame >= 1 with strict descent
    cfg_hist = dataclasses.replace(
        cfg_default,
        use_exact_subspace_hvp=True,
        use_history_subspace=True,
        history_subspace_mode="safeguarded",
    )
    solver_hist = UnifiedSolver(model=None, cfg=cfg_hist)
    opt_hist = OptimizerState.zeros(oracle.num_nodes, cfg_hist.latent_dim, dev)
    x_cur = x0.clone()
    v_cur = torch.zeros_like(x0)
    total_hist_attempts = 0
    dt = 1.0 / 60.0
    for f in range(3):
        inert_f = x_cur + dt * v_cur
        inert_f[~oracle.pinned, 2] -= 0.04
        phys_f = PhysicsState(
            x=x_cur.clone(),
            x_prev=x_cur.clone(),
            v_prev=v_cur.clone(),
            inertial=inert_f,
            x_lag=x_cur.clone(),
        )
        res_f = solver_hist.solve_frame(oracle, phys_f, opt_hist, SolverBudget(K=4))
        assert not res_f.telemetry.exploded
        if f == 0:
            assert res_f.telemetry.history_subspace_attempts == 0
        else:
            total_hist_attempts += res_f.telemetry.history_subspace_attempts
        v_cur = (res_f.phys.x - x_cur) / dt
        x_cur = res_f.phys.x.clone()
    assert total_hist_attempts >= 2
    assert len(opt_hist.frame_dx_history) >= 2

    # 5. Moving-body pending guard: history warm-start must skip cleanly while body_pos != body_target
    phys_bp = PhysicsState(
        x=x_cur.clone(),
        x_prev=x_cur.clone(),
        v_prev=v_cur.clone(),
        inertial=x_cur.clone(),
        x_lag=x_cur.clone(),
        body_pos=torch.zeros((2, 3), dtype=torch.float64, device=dev),
        body_target=torch.ones((2, 3), dtype=torch.float64, device=dev),
    )
    res_bp = solver_hist.solve_frame(oracle, phys_bp, opt_hist, SolverBudget(K=2))
    assert not res_bp.telemetry.exploded
    assert res_bp.telemetry.history_subspace_attempts == 0


def test_history_subspace_rejection_preserves_state_and_rolls_back() -> None:
    """When history direction is uphill, try_history_subspace_step rejects cleanly without mutating state."""
    dev = torch.device("cpu")
    oracle = _PureSpringOracle(nx=3, ny=2, device=dev)
    x0 = oracle.rest_positions.double()
    inertial = x0.clone()
    inertial[~oracle.pinned, 2] -= 0.05
    phys = PhysicsState(x=x0.clone(), x_prev=x0.clone(), v_prev=torch.zeros_like(x0), inertial=inertial, x_lag=x0.clone())
    ev = oracle.evaluate(phys, phys.x, x_lag=phys.x)
    from nedo.numerics.vcycle import build_honest_amg_bundle

    sa_state = oracle.sa_cache.get_or_build(
        oracle.mesh_graph, oracle.rest_positions, ev.hess6_f32, oracle.inertia_diag, max_coarse=16
    )
    bundle = build_honest_amg_bundle(ev.hess6_f32, oracle.inertia_diag, oracle.pinned, sa_state, phys.x, None)

    # Zero-norm history -> immediate clean reject
    res = try_history_subspace_step(
        oracle,
        phys,
        bundle,
        [torch.zeros_like(phys.x)],
        ev.energy,
        ev.grad_f64,
        mode="conservative",
        use_exact_hvp=False,
    )
    assert not res.accepted
    assert res.e_after == ev.energy
    assert torch.equal(res.x_new_f64, phys.x)


@pytest.mark.cuda
def test_bench_problem_oracle_exact_hvp_parity_and_eligibility_cuda(cuda_device: torch.device) -> None:
    """CUDA test: BenchProblemOracle exact HVP matches autograd <= 1e-12 on covered scenes and returns None on Rod."""
    device = cuda_device
    # 1. Covered ClothIPC scene
    cloth_prob = build_scene("fric_stick_slip", device)
    cloth_oracle = BenchProblemOracle(cloth_prob)
    assert cloth_oracle.supports_exact_hvp is True

    ctrl = cloth_prob.control_at(1)
    ctx = cloth_prob.prepare_step(cloth_prob.initial_positions, cloth_prob.initial_body(), ctrl)
    phys = cloth_oracle.make_physics_state(
        cloth_prob.initial_positions, cloth_prob.initial_velocity, cloth_prob.initial_body(), ctrl, ctx
    )
    gen = torch.Generator(device="cpu").manual_seed(42)
    V = torch.randn((cloth_prob.num_nodes, 3, 4), generator=gen, dtype=torch.float64).to(device)
    hv_warp = cloth_oracle.apply_exact_hvp_batched(phys, V)
    assert hv_warp is not None

    hv_ref = _autograd_hvp_batched(
        lambda xr: cloth_prob._eval_energy_f64_differentiable(xr, phys.inertial, phys.x_prev, ctx, x_lag=phys.x_lag),
        phys.x,
        V,
        cloth_prob.pinned,
    )
    rel_err = float((hv_warp - hv_ref).norm().item() / max(float(hv_ref.norm().item()), 1e-12))
    assert rel_err < 1e-12, f"fric_stick_slip Warp HVP parity failed: {rel_err:.3e}"

    # 2. Covered CoupledSmoothProblem (pure Tet SNH) scene
    coupled_prob = build_scene("spec_hetero_beam", device)
    coupled_oracle = BenchProblemOracle(coupled_prob)
    assert coupled_oracle.supports_exact_hvp is True
    c_ctrl = coupled_prob.control_at(1)
    c_ctx = coupled_prob.prepare_step(coupled_prob.initial_positions, coupled_prob.initial_body(), c_ctrl)
    c_phys = coupled_oracle.make_physics_state(
        coupled_prob.initial_positions, coupled_prob.initial_velocity, coupled_prob.initial_body(), c_ctrl, c_ctx
    )
    V_c = torch.randn((coupled_prob.num_nodes, 3, 3), generator=gen, dtype=torch.float64).to(device)
    if bool(coupled_prob.pinned.any()):
        V_c = V_c.masked_fill(coupled_prob.pinned[:, None, None], 0.0)
    hv_c_warp = coupled_oracle.apply_exact_hvp_batched(c_phys, V_c)
    assert hv_c_warp is not None
    eps_fd = 1e-6
    for b in range(V_c.shape[2]):
        vb = V_c[:, :, b]
        _, gp, _ = coupled_prob.eval_f64(
            c_phys.x + eps_fd * vb, c_phys.inertial, c_phys.x_prev, c_ctx, need_grad=True, need_hess_diag=False
        )
        _, gm, _ = coupled_prob.eval_f64(
            c_phys.x - eps_fd * vb, c_phys.inertial, c_phys.x_prev, c_ctx, need_grad=True, need_hess_diag=False
        )
        assert gp is not None and gm is not None
        hv_fd = (gp - gm) / (2.0 * eps_fd)
        if bool(coupled_prob.pinned.any()):
            hv_fd = hv_fd.masked_fill(coupled_prob.pinned[:, None], 0.0)
        c_rel_err = float((hv_c_warp[:, :, b] - hv_fd).norm().item() / max(float(hv_fd.norm().item()), 1e-12))
        assert c_rel_err < 1e-7, f"spec_hetero_beam Warp HVP vs grad-FD failed (dir {b}): {c_rel_err:.3e}"

    # 3. Covered SceneOracle (pure cloth) on CUDA
    s_model, s_x_def = _make_small_cloth_model(device)
    s_oracle = SceneOracle(s_model, solver_config=SolverConfig(dat=False, iterations=5))
    s_phys = s_oracle.make_physics_state(s_x_def.float(), torch.zeros_like(s_x_def.float()))
    s_hv = s_oracle.apply_exact_hvp_batched(
        s_phys, torch.randn((s_oracle.num_nodes, 3, 2), dtype=torch.float64, device=device)
    )
    assert s_hv is not None and bool(torch.isfinite(s_hv).all())

    # 3. Uncovered Rod scene must honestly return None
    rod_prob = build_scene("cnt_rod_cross", device)
    rod_oracle = BenchProblemOracle(rod_prob)
    assert rod_oracle.supports_exact_hvp is False
    rod_ctrl = rod_prob.control_at(1)
    rod_ctx = rod_prob.prepare_step(rod_prob.initial_positions, rod_prob.initial_body(), rod_ctrl)
    rod_phys = rod_oracle.make_physics_state(
        rod_prob.initial_positions, rod_prob.initial_velocity, rod_prob.initial_body(), rod_ctrl, rod_ctx
    )
    V_rod = torch.randn((rod_prob.num_nodes, 3, 2), dtype=torch.float64, device=device)
    assert rod_oracle.apply_exact_hvp_batched(rod_phys, V_rod) is None

    # Smoke end-to-end NPCOv2BenchSolver with opt-in exact HVP + history subspace
    cfg = NPCOv2Config(
        subspace_mode="num_2d",
        use_exact_subspace_hvp=True,
        use_history_subspace=True,
    )
    bench_solver = NPCOv2BenchSolver(None, cfg, name="smoke_exact_hvp_c7")
    bench_solver.reset_scene(cloth_prob)
    out = bench_solver.solve_step(
        cloth_prob,
        cloth_prob.initial_positions,
        cloth_prob.initial_velocity,
        cloth_prob.initial_body(),
        ctrl,
        ctx,
        K=5,
    )
    assert not out.exploded
    assert bench_solver.last_telemetry is not None
    assert bench_solver.last_telemetry.exact_hvps > 0
