"""Unit and integration tests for the canonical NeDO NPCO v2 unified solver package."""
from __future__ import annotations

import math

import pytest
import torch

from nedo.bench_hoi.scenes_hoi import build_hoi_scene
from nedo.bench_v2.scenes_batch1 import build_scene
from nedo.benchmark import BenchProblemOracle, NPCOv2BenchSolver
from nedo.network import NPCOv2Net, clip_proposals_to_vcycle
from nedo.numerics import (
    apply_learned_spd_vcycle,
    build_honest_amg_bundle,
    build_local_metric_f64,
)
from nedo.numerics.coarsening import build_graph as build_foundation_graph
from nedo.numerics.sa_amg import SAAMGStateCache
from nedo.solver import (
    NPCOv2Config,
    OptimizerState,
    OracleEval,
    PhysicsState,
    ProjectionResult,
    SceneOracle,
    SolverBudget,
    StepPolicy,
    SurrogateAnchoredSecantOp,
    UnifiedSolver,
    adaptive_max_coarse,
    apply_dat_boundary,
    pre_dat_waste_loss,
    run_line_search_1d,
    solve_subspace_2d_num,
    solve_subspace_4d_anchored,
)


def _make_grid_adjacency(nx: int, ny: int) -> tuple[torch.Tensor, torch.Tensor]:
    xs = torch.linspace(0.0, 1.0, nx)
    ys = torch.linspace(0.0, 1.0, ny)
    pts = []
    for j in range(ny):
        for i in range(nx):
            pts.append([float(xs[i]), float(ys[j]), 0.0])
    pos = torch.tensor(pts, dtype=torch.float32)
    src: list[int] = []
    dst: list[int] = []

    def _add(u: int, v: int) -> None:
        src.extend((u, v))
        dst.extend((v, u))

    for j in range(ny):
        for i in range(nx):
            u = j * nx + i
            if i + 1 < nx:
                _add(u, u + 1)
            if j + 1 < ny:
                _add(u, u + nx)
            if i + 1 < nx and j + 1 < ny:
                _add(u, u + nx + 1)
    edges = torch.tensor([src, dst], dtype=torch.long)
    return pos, edges


def _make_small_amg_fixture(device: torch.device, nx: int = 5, ny: int = 5):
    pos, edges = _make_grid_adjacency(nx, ny)
    pos = pos.to(device)
    edges = edges.to(device)
    n = int(pos.shape[0])
    pinned = torch.zeros(n, dtype=torch.bool, device=device)
    pinned[0] = True
    pinned[nx - 1] = True
    inertia = torch.full((n,), 0.25, dtype=torch.float32, device=device)

    torch.manual_seed(7)
    a = torch.randn((n, 3, 3), dtype=torch.float64, device=device)
    spd = torch.bmm(a, a.transpose(-1, -2)) + 2.0 * torch.eye(3, dtype=torch.float64, device=device)[None]
    scale = torch.linspace(1.0, 500.0, n, dtype=torch.float64, device=device)
    spd = spd * scale[:, None, None]
    h6 = torch.stack(
        (spd[:, 0, 0], spd[:, 1, 1], spd[:, 2, 2], spd[:, 0, 1], spd[:, 0, 2], spd[:, 1, 2]),
        dim=-1,
    ).float()

    v_stiff = ((h6[:, 0] + h6[:, 1] + h6[:, 2]) / 3.0).clamp_min(1e-6)
    graph = build_foundation_graph(
        edges,
        n,
        multigrid=True,
        coarse_levels=2,
        coarsen_mode="stiffness_twin_amg",
        target_coarsen_ratio=4.0,
        vertex_stiffness=v_stiff,
        amg_ratio_threshold=4.0,
    )
    deg = (graph.row_ptr[1:] - graph.row_ptr[:-1]).to(device=device, dtype=torch.float32)
    cache = SAAMGStateCache()
    sa_state = cache.get_or_build(graph, pos, h6, inertia, max_coarse=8, is_cold_start=True)
    bundle = build_honest_amg_bundle(h6, inertia, pinned, sa_state, pos, contact_pack=None)
    return pos, h6, inertia, pinned, graph, deg, sa_state, bundle


class _PureSpringOracle:
    """Pure-PyTorch CPU/GPU `PhysicsOracle` with coupled anisotropic springs + optional floor plane DAT."""

    def __init__(
        self,
        nx: int = 5,
        ny: int = 5,
        *,
        device: torch.device | None = None,
        floor_z: float | None = None,
        quartic: float = 0.0,
    ) -> None:
        dev = torch.device("cpu") if device is None else torch.device(device)
        pos, edges = _make_grid_adjacency(nx, ny)
        self._dev = dev
        self._rest = pos.to(dev)
        self._n = int(pos.shape[0])
        self._pinned = torch.zeros(self._n, dtype=torch.bool, device=dev)
        self._pinned[0] = True
        self._pinned[nx - 1] = True
        self._inertia = torch.full((self._n,), 2.0, dtype=torch.float32, device=dev)
        self._floor_z = floor_z
        self._quartic = float(quartic)

        # Undirected unique edges for spring potential
        u_all, v_all = edges[0], edges[1]
        keep = u_all < v_all
        self._u = u_all[keep].to(dev)
        self._v = v_all[keep].to(dev)
        self._k_e = torch.linspace(20.0, 2000.0, int(self._u.shape[0]), dtype=torch.float64, device=dev)
        self._rest_d = (self._rest[self._u] - self._rest[self._v]).double()

        h6_0 = self._hess6(self._rest.double())
        v_stiff = ((h6_0[:, 0] + h6_0[:, 1] + h6_0[:, 2]) / 3.0).clamp_min(1e-6)
        self._graph = build_foundation_graph(
            edges.to(dev),
            self._n,
            multigrid=True,
            coarse_levels=2,
            coarsen_mode="stiffness_twin_amg",
            target_coarsen_ratio=4.0,
            vertex_stiffness=v_stiff,
            amg_ratio_threshold=4.0,
        )
        self._deg = (self._graph.row_ptr[1:] - self._graph.row_ptr[:-1]).to(device=dev, dtype=torch.float32)
        self._cache = SAAMGStateCache()
        self._cache.get_or_build(self._graph, self._rest, h6_0, self._inertia, max_coarse=8, is_cold_start=True)

    @property
    def num_nodes(self) -> int:
        return self._n

    @property
    def device(self) -> torch.device:
        return self._dev

    @property
    def pinned(self) -> torch.Tensor:
        return self._pinned

    @property
    def inertia_diag(self) -> torch.Tensor:
        return self._inertia

    @property
    def rest_positions(self) -> torch.Tensor:
        return self._rest

    @property
    def dat_enabled(self) -> bool:
        return self._floor_z is not None

    @property
    def moving_body(self) -> bool:
        return False

    @property
    def step_cap_contact(self) -> float:
        return 0.08

    @property
    def step_policy(self) -> StepPolicy:
        return StepPolicy()

    @property
    def mesh_graph(self):
        return self._graph

    @property
    def vertex_degree(self) -> torch.Tensor:
        return self._deg

    @property
    def sa_cache(self) -> SAAMGStateCache:
        return self._cache

    def reset_frame_caches(self) -> None:
        for st in self._cache._by_graph.values():
            st.step_in_frame.zero_()
            st.contact_cooldown.zero_()

    def invalidate_caches(self) -> None:
        pass

    def advance_moving_bodies(self, phys: PhysicsState) -> bool:
        del phys
        return False

    def _energy_t(self, x64: torch.Tensor, inertial: torch.Tensor) -> torch.Tensor:
        m = self._inertia.double()[:, None]
        e_in = 0.5 * (m * (x64 - inertial).square()).sum()
        diff = (x64[self._u] - x64[self._v]) - self._rest_d
        e_sp = 0.5 * (self._k_e[:, None] * diff.square()).sum()
        e_q = 0.25 * self._quartic * (x64 - self._rest.double()).square().sum().square() if self._quartic > 0.0 else 0.0
        return e_in + e_sp + e_q

    def _hess6(self, x64: torch.Tensor) -> torch.Tensor:
        del x64
        diag = self._inertia.double().clone()
        diag.index_add_(0, self._u, self._k_e)
        diag.index_add_(0, self._v, self._k_e)
        h6 = torch.zeros((self._n, 6), dtype=torch.float32, device=self._dev)
        h6[:, 0] = diag.float()
        h6[:, 1] = diag.float()
        h6[:, 2] = (diag * 1.2).float()
        return h6

    @torch.no_grad()
    def evaluate_lagged_energy(
        self, phys: PhysicsState, x_f64: torch.Tensor, *, x_lag: torch.Tensor | None = None
    ) -> float:
        del x_lag
        return float(self._energy_t(x_f64.double(), phys.inertial).item())

    @torch.no_grad()
    def evaluate(
        self, phys: PhysicsState, x_f64: torch.Tensor, *, x_lag: torch.Tensor | None = None
    ) -> OracleEval:
        del x_lag
        with torch.enable_grad():
            x_req = x_f64.detach().double().requires_grad_(True)
            e = self._energy_t(x_req, phys.inertial)
            g = torch.autograd.grad(e, x_req)[0].detach()
        return OracleEval(
            energy=float(e.detach().item()),
            grad_f64=g.masked_fill(self._pinned[:, None], 0.0),
            hess6_f32=self._hess6(x_f64),
            contact_pack=None,
        )

    @torch.no_grad()
    def project_feasible(
        self,
        phys: PhysicsState,
        x_base_f64: torch.Tensor,
        x_prop_f64: torch.Tensor,
        *,
        advance_body: bool = False,
    ) -> ProjectionResult:
        del advance_body
        xp = torch.where(self._pinned[:, None], x_base_f64, x_prop_f64)
        zeros = torch.zeros_like(xp)
        if self._floor_z is None:
            return ProjectionResult(
                x_dat_f64=xp,
                body_positions=phys.body_pos,
                needs_refresh=False,
                clipped_mask=torch.zeros(self._n, dtype=torch.bool, device=self._dev),
                avg_normals_f64=zeros,
                win_normals_f64=zeros,
                clip_normals_f64=zeros,
            )
        clipped = xp[:, 2] < self._floor_z
        xd = xp.clone()
        xd[clipped, 2] = self._floor_z
        nrm = torch.zeros_like(xp)
        nrm[clipped, 2] = 1.0
        return ProjectionResult(
            x_dat_f64=xd,
            body_positions=phys.body_pos,
            needs_refresh=False,
            clipped_mask=clipped,
            avg_normals_f64=nrm,
            win_normals_f64=nrm,
            clip_normals_f64=nrm,
        )

    def snapshot_context(self, phys: PhysicsState) -> dict:
        del phys
        return {}

    def restore_context(self, phys: PhysicsState, snap: dict) -> None:
        del phys, snap

    def sync_feasible_state(
        self,
        phys: PhysicsState,
        x_final_f64: torch.Tensor,
        body_final: torch.Tensor | None,
    ) -> None:
        del phys, x_final_f64, body_final


# ---------------------------------------------------------------------------
# 1. LocalMetric64 Exact FP64 SPD & Frozen Backward Tests
# ---------------------------------------------------------------------------


def test_local_metric_f64_spd_and_frozen_backward() -> None:
    torch.manual_seed(0)
    n = 32
    raw = torch.randn((n, 6), dtype=torch.float32, requires_grad=True)
    h6 = raw * 100.0
    inertia = torch.linspace(0.1, 10.0, n, dtype=torch.float32)
    pinned = torch.zeros(n, dtype=torch.bool)
    pinned[:2] = True

    metric = build_local_metric_f64(h6, inertia, pinned=pinned)
    assert metric.m_inv_sqrt.dtype == torch.float64
    assert not metric.m_inv_sqrt.requires_grad
    assert not metric.m_spd.requires_grad

    eye = torch.eye(3, dtype=torch.float64)[None].expand(n, 3, 3)
    ident_1 = torch.bmm(torch.bmm(metric.m_inv_sqrt, metric.m_spd), metric.m_inv_sqrt)
    assert float((ident_1 - eye).abs().max().item()) < 1e-10
    ident_2 = torch.bmm(metric.m_inv_sqrt, metric.m_sqrt)
    assert float((ident_2 - eye).abs().max().item()) < 1e-10
    ident_3 = torch.bmm(metric.m_inv, metric.m_spd)
    assert float((ident_3 - eye).abs().max().item()) < 1e-10
    assert bool((metric.evals[2:] >= 0.25 * inertia[2:].double()[:, None] - 1e-12).all())


# ---------------------------------------------------------------------------
# 2. Honest 2-Level Learned-SPD V-Cycle: Symmetry, SPD, Step-0 Identity, Grad
# ---------------------------------------------------------------------------


def test_learned_spd_vcycle_honest_2level_symmetry_spd_and_step0_identity() -> None:
    dev = torch.device("cpu")
    pos, h6, inertia, pinned, graph, deg, sa_state, bundle = _make_small_amg_fixture(dev, nx=5, ny=5)
    n = int(pos.shape[0])
    assert n <= 64
    assert bundle.solver._l_dense is None
    assert bundle.solver._l_dense_f32 is None
    assert bundle.solver.l_ac_inv is not None

    torch.manual_seed(11)
    net = NPCOv2Net(use_learned_vcycle=True, width=32, latent_dim=8).to(dev)
    metric = build_local_metric_f64(h6, inertia, pinned=pinned)
    opt = OptimizerState.zeros(n, 8, dev)
    g = torch.randn((n, 3), dtype=torch.float64, device=dev).masked_fill(pinned[:, None], 0.0)

    prop = net(g, metric, inertia, sa_state.k_rest_tr, graph, pinned, deg, opt, bundle)
    assert prop.omega_v is not None and prop.s_c is not None
    assert float((prop.omega_v - bundle.solver.smooth_omega).abs().max().item()) < 1e-5
    assert float((prop.s_c - 1.0).abs().max().item()) < 1e-6

    p_classical = apply_learned_spd_vcycle(bundle, -g, omega_v=None, s_c=None)
    p_step0 = apply_learned_spd_vcycle(bundle, -g, omega_v=prop.omega_v, s_c=prop.s_c)
    rel_diff = float((p_step0 - p_classical).norm().item() / p_classical.norm().clamp_min(1e-12).item())
    assert rel_diff < 1e-5

    # Strict symmetry (<1e-12) and SPD (<x, Mx> > 0) for arbitrary positive (omega_v, s_c)
    omega_rand = torch.empty(n, dtype=torch.float64, device=dev).uniform_(0.1, bundle.omega_max)
    s_tr = torch.empty((bundle.solver.c_cnt, 2), dtype=torch.float64, device=dev).uniform_(0.3, 3.5)
    s_c_rand = torch.cat((s_tr[:, 0:1].expand(-1, 3), s_tr[:, 1:2].expand(-1, 3)), dim=-1)

    for _ in range(5):
        x = torch.randn((n, 3), dtype=torch.float64, device=dev).masked_fill(pinned[:, None], 0.0)
        y = torch.randn((n, 3), dtype=torch.float64, device=dev).masked_fill(pinned[:, None], 0.0)
        mx = apply_learned_spd_vcycle(bundle, x, omega_v=omega_rand, s_c=s_c_rand)
        my = apply_learned_spd_vcycle(bundle, y, omega_v=omega_rand, s_c=s_c_rand)
        x_my = float((x * my).sum().item())
        y_mx = float((y * mx).sum().item())
        scale = max(abs(x_my), abs(y_mx), 1.0)
        assert abs(x_my - y_mx) / scale < 1e-12
        assert float((x * mx).sum().item()) > 0.0

    # Non-zero autograd into both Learned-SPD heads
    loss = (p_step0 * g).sum()
    loss.backward()
    assert net.smoother_omega_head is not None and net.coarse_spd_head is not None
    om_grad = sum(p.grad.abs().sum().item() for p in net.smoother_omega_head.parameters() if p.grad is not None)
    sc_grad = sum(p.grad.abs().sum().item() for p in net.coarse_spd_head.parameters() if p.grad is not None)
    assert math.isfinite(om_grad) and om_grad > 0.0
    assert math.isfinite(sc_grad) and sc_grad > 0.0


# ---------------------------------------------------------------------------
# 3. 0-HVP Secant Operator & 4D Micro-Subspace (Theorem 1 + Eval Ritz Law)
# ---------------------------------------------------------------------------


def test_secant_subspace_theorem1_zero_init_and_eval_ritz_optimality() -> None:
    dev = torch.device("cpu")
    pos, h6, inertia, pinned, _, _, _, bundle = _make_small_amg_fixture(dev, nx=4, ny=4)
    n = int(pos.shape[0])
    torch.manual_seed(23)

    s_list: list[torch.Tensor] = []
    y_list: list[torch.Tensor] = []
    for _ in range(3):
        s_j = torch.randn((n, 3), dtype=torch.float64, device=dev).masked_fill(pinned[:, None], 0.0) * 0.05
        y_j = 1.5 * bundle.solver.spmv_batched(s_j.unsqueeze(-1)).squeeze(-1) + 0.1 * s_j
        assert SurrogateAnchoredSecantOp.append_pair(s_list, y_list, s_j, y_j, pinned, max_mem=6)

    secant_op = SurrogateAnchoredSecantOp(max_mem=6)
    secant_op.prepare_iter(s_list, y_list, solver=bundle.solver)

    bs_last = secant_op.apply_batched(s_list[-1].unsqueeze(-1)).squeeze(-1)
    rel_sec_err = float((bs_last - y_list[-1]).norm().item() / y_list[-1].norm().clamp_min(1e-12).item())
    assert rel_sec_err < 1e-6

    g = torch.randn((n, 3), dtype=torch.float64, device=dev).masked_fill(pinned[:, None], 0.0)
    p_vc = apply_learned_spd_vcycle(bundle, -g)
    s_prev = s_list[-1]

    # A) Theorem 1 safeguard: w_d=0.25 produces non-zero gradient even at exact zero-init
    z_f = torch.zeros((n, 3), dtype=torch.float64, device=dev, requires_grad=True)
    z_c = torch.zeros((n, 3), dtype=torch.float64, device=dev, requires_grad=True)
    out_tr = solve_subspace_4d_anchored(
        z_f, z_c, p_vc, s_prev, g, pinned, secant_op, w_d=0.25, w_c=0.02, compute_critics=True
    )
    assert out_tr.q_nn_norm is not None
    bp = secant_op.apply_batched(out_tr.p_f64.detach().unsqueeze(-1)).squeeze(-1)
    q_tr = (out_tr.p_f64 * g).sum() + 0.5 * (out_tr.p_f64 * bp).sum() + out_tr.q_nn_norm
    q_tr.backward()
    assert z_f.grad is not None and float(z_f.grad.norm().item()) > 1e-6
    assert z_c.grad is not None and float(z_c.grad.norm().item()) > 1e-6

    # B) Eval Ritz law: with w_d=0, w_c=0, Q_{B_k}(p_4D) <= Q_{B_k}(p_2D)
    z_f_nz = torch.randn((n, 3), dtype=torch.float64, device=dev).masked_fill(pinned[:, None], 0.0) * 0.1
    z_c_nz = torch.randn((n, 3), dtype=torch.float64, device=dev).masked_fill(pinned[:, None], 0.0) * 0.1
    out_2d = solve_subspace_2d_num(p_vc, s_prev, g, pinned, secant_op)
    out_4d = solve_subspace_4d_anchored(z_f_nz, z_c_nz, p_vc, s_prev, g, pinned, secant_op, w_d=0.0, w_c=0.0)

    def _quad(v: torch.Tensor) -> float:
        bv = secant_op.apply_batched(v.unsqueeze(-1)).squeeze(-1)
        return float((v * g).sum().item() + 0.5 * (v * bv).sum().item())

    assert _quad(out_4d.p_f64) <= _quad(out_2d.p_f64) + 1e-10


def test_clip_proposals_to_vcycle_homogeneous_and_outlier_safe() -> None:
    torch.manual_seed(31)
    n = 32
    pinned = torch.zeros(n, dtype=torch.bool)
    pinned[0] = True
    p_vc = torch.randn((n, 3), dtype=torch.float64) * 0.1
    p_vc[0] = 0.0
    z_f = p_vc.clone()
    z_c = p_vc.clone() * 0.5
    # Inject a 100x outlier spike on vertex 1 (like low-stiffness boundary vertex under high contrast)
    z_f[1] = torch.tensor([18.0, 0.0, 0.0], dtype=torch.float64)
    z_c[1] = torch.tensor([9.0, 0.0, 0.0], dtype=torch.float64)

    zf_c, zc_c = clip_proposals_to_vcycle(z_f, z_c, p_vc, pinned, clip_mult=3.0)
    # Outlier spike is smoothly bounded below 3 * sqrt(||p_vc_1||^2 + (0.25*rms)^2)
    assert float(zf_c[1].norm().item()) < 1.0
    assert float(zc_c[1].norm().item()) < 1.0
    # Well-scaled vertices remain nearly untouched (>94%)
    assert float(zf_c[5].norm().item() / z_f[5].norm().clamp_min(1e-12).item()) > 0.94
    assert float(zf_c[0].norm().item()) == 0.0

    # Exact degree-1 homogeneity under arbitrary positive scaling alpha > 0
    alpha = 7.3
    zf_s, zc_s = clip_proposals_to_vcycle(alpha * z_f, alpha * z_c, alpha * p_vc, pinned, clip_mult=3.0)
    assert torch.allclose(zf_s, alpha * zf_c, atol=1e-12, rtol=1e-12)
    assert torch.allclose(zc_s, alpha * zc_c, atol=1e-12, rtol=1e-12)

    # Smooth gradients flow back through clipped proposals
    z_f_req = z_f.detach().clone().requires_grad_(True)
    z_c_req = z_c.detach().clone().requires_grad_(True)
    zf_g, zc_g = clip_proposals_to_vcycle(z_f_req, z_c_req, p_vc, pinned, clip_mult=3.0)
    (zf_g.pow(2).sum() + zc_g.pow(2).sum()).backward()
    assert z_f_req.grad is not None and torch.isfinite(z_f_req.grad).all()
    assert z_c_req.grad is not None and torch.isfinite(z_c_req.grad).all()
    assert float(z_f_req.grad[2:].norm().item()) > 1e-6


# ---------------------------------------------------------------------------
# 4. Safety Gate: Continuous 1D Quad/Cubic LS & Winning-Plane Tangent DAT
# ---------------------------------------------------------------------------


def test_continuous_line_search_1d_exact_quadratic_and_quartic_monotone() -> None:
    oracle = _PureSpringOracle(nx=4, ny=4, quartic=0.0)
    x0 = oracle.rest_positions.double()
    inertial = x0.clone()
    inertial[:, 2] -= 0.15
    phys = PhysicsState(x=x0, x_prev=x0, v_prev=torch.zeros_like(x0), inertial=inertial, x_lag=x0)
    ev = oracle.evaluate(phys, x0)

    # Deliberate overshoot along steepest descent -> continuous quadratic LS finds exact interior alpha*
    u = -0.05 * ev.grad_f64
    ls = run_line_search_1d(oracle, phys, x0, u, ev.energy, ev.grad_f64, ls_mode="continuous_quad_cubic")
    assert ls.accepted is not None
    assert 0.0 < ls.accepted.alpha <= 1.0
    assert ls.accepted.e_val < ev.energy

    # Steep quartic barrier where alpha=1 explodes -> continuous backtracking finds monotone Armijo step
    oracle_q = _PureSpringOracle(nx=4, ny=4, quartic=2000.0)
    ev_q = oracle_q.evaluate(phys, x0)
    ls_q = run_line_search_1d(oracle_q, phys, x0, -0.1 * ev_q.grad_f64, ev_q.energy, ev_q.grad_f64, ls_mode="continuous_quad_cubic")
    assert ls_q.accepted is not None
    assert 0.0 < ls_q.accepted.alpha < 1.0
    assert ls_q.accepted.e_val < ev_q.energy


def test_winning_plane_scaled_tangent_dat_jacobian_and_dimensionless_waste() -> None:
    x_base = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float64)
    x_prop = torch.tensor([[1.0, 2.0, -1.0], [0.2, 0.1, 0.0]], dtype=torch.float64, requires_grad=True)
    x_dat = torch.tensor([[0.4, 0.8, -0.4], [0.2, 0.1, 0.0]], dtype=torch.float64)
    clipped = torch.tensor([True, False], dtype=torch.bool)
    win_normals = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]], dtype=torch.float64)

    out = apply_dat_boundary(x_prop, x_dat, x_base, clipped, win_normals, mode="scaled_tangent")
    grad_out = torch.tensor([[3.0, -5.0, 7.0], [1.5, -2.0, 0.5]], dtype=torch.float64)
    out.backward(grad_out)
    assert x_prop.grad is not None

    expected = torch.tensor([[1.2, -2.0, 0.0], [1.5, -2.0, 0.5]], dtype=torch.float64)
    assert float((x_prop.grad - expected).abs().max().item()) < 1e-12

    pinned = torch.tensor([False, False], dtype=torch.bool)
    m_loc = torch.eye(3, dtype=torch.float64)[None].expand(2, 3, 3) * 10.0
    g_hinv_g = 2.5
    w1 = pre_dat_waste_loss(x_prop.detach(), x_dat, clipped, win_normals, m_loc, pinned, g_hinv_g=g_hinv_g)
    w2 = pre_dat_waste_loss(x_prop.detach(), x_dat, clipped, win_normals, 100.0 * m_loc, pinned, g_hinv_g=100.0 * g_hinv_g)
    assert abs(float(w1.item()) - float(w2.item())) < 1e-12


# ---------------------------------------------------------------------------
# 5. OptimizerState Non-Pollution & Residual-Floor Guard
# ---------------------------------------------------------------------------


def test_optimizer_state_non_pollution_and_frame_reset() -> None:
    dev = torch.device("cpu")
    pinned = torch.tensor([True, False, False, False], dtype=torch.bool, device=dev)
    opt = OptimizerState.zeros(4, 8, dev)

    step_ok = torch.ones((4, 3), dtype=torch.float64, device=dev) * 0.02
    g_ok = torch.ones((4, 3), dtype=torch.float64, device=dev) * 0.5
    lat_ok = torch.ones((4, 8), dtype=torch.float32, device=dev) * 0.3
    opt.commit_step(accepted=True, actual_step_f64=step_ok, grad_before_f64=g_ok, next_latent=lat_ok, pinned=pinned)
    assert float(opt.last_step[0].abs().sum().item()) == 0.0
    assert float((opt.last_step[1:] - 0.02).abs().max().item()) < 1e-12
    assert float((opt.latent - 0.3).abs().max().item()) < 1e-6

    step_bad = torch.ones((4, 3), dtype=torch.float64, device=dev) * 9.0
    lat_bad = torch.ones((4, 8), dtype=torch.float32, device=dev) * -5.0
    opt.commit_step(accepted=False, actual_step_f64=step_bad, grad_before_f64=g_ok, next_latent=lat_bad, pinned=pinned)
    assert float((opt.last_step[1:] - 0.02).abs().max().item()) < 1e-12
    assert float((opt.latent - 0.3).abs().max().item()) < 1e-6

    opt.stall_count = 2
    opt.escalations_used = 3
    opt.secant_s.append(step_ok)
    opt.secant_y.append(g_ok)
    opt.on_new_frame()
    assert opt.stall_count == 0
    assert opt.escalations_used == 0
    assert len(opt.secant_s) == 0 and len(opt.secant_y) == 0
    assert float(opt.last_step.abs().sum().item()) == 0.0


# ---------------------------------------------------------------------------
# 6. UnifiedSolver Parity, W=1 Autograd, Residual-Floor Guard (CPU)
# ---------------------------------------------------------------------------


def test_unified_solver_train_eval_parity_w1_autograd_and_residual_floor_cpu() -> None:
    dev = torch.device("cpu")
    oracle = _PureSpringOracle(nx=5, ny=5, device=dev, floor_z=-0.03)

    torch.manual_seed(42)
    net = NPCOv2Net(use_learned_vcycle=True, width=32, latent_dim=8).to(dev)
    cfg_parity = NPCOv2Config(
        width=32,
        latent_dim=8,
        use_learned_vcycle=True,
        w_d=0.25,
        w_c=0.02,
        max_escalations=2,
        bptt_window=1,
    )
    solver = UnifiedSolver(net, cfg_parity)

    x0 = oracle.rest_positions.double()
    inertial = x0.clone()
    inertial[~oracle.pinned, 2] -= 0.08
    v0 = torch.zeros_like(x0)

    phys_a = PhysicsState(x=x0.clone(), x_prev=x0.clone(), v_prev=v0, inertial=inertial, x_lag=x0.clone())
    opt_a = OptimizerState.zeros(oracle.num_nodes, 8, dev)
    res_inf = solver.solve_frame(oracle, phys_a, opt_a, SolverBudget(K=5), record_trace=False)
    assert res_inf.traces is None
    assert not res_inf.telemetry.exploded
    assert res_inf.telemetry.fd_hvps == 0
    assert float(res_inf.phys.x[:, 2].min().item()) >= -0.03 - 1e-12

    phys_b = PhysicsState(x=x0.clone(), x_prev=x0.clone(), v_prev=v0, inertial=inertial, x_lag=x0.clone())
    opt_b = OptimizerState.zeros(oracle.num_nodes, 8, dev)
    res_tr = solver.solve_frame(oracle, phys_b, opt_b, SolverBudget(K=5), record_trace=True)
    assert res_tr.traces is not None and len(res_tr.traces) > 0
    assert not res_tr.telemetry.exploded

    # Strict train vs inference forward parity
    assert float((res_inf.phys.x - res_tr.phys.x).abs().max().item()) < 1e-11

    # W=1 decoupled loss yields finite non-zero gradients into all 4 head groups
    net.zero_grad()
    loss_bd = solver.compute_frame_loss(res_tr, oracle.pinned)
    assert loss_bd.total is not None and bool(torch.isfinite(loss_bd.total))
    loss_bd.total.backward()

    for name, mod in (
        ("head_fine", net.head_fine),
        ("head_coarse", net.head_coarse),
        ("smoother_omega_head", net.smoother_omega_head),
        ("coarse_spd_head", net.coarse_spd_head),
    ):
        assert mod is not None
        g_sum = sum(p.grad.abs().sum().item() for p in mod.parameters() if p.grad is not None)
        assert math.isfinite(g_sum) and g_sum > 0.0, f"Zero or non-finite grad on {name}"

    # Residual-floor guard: at exact equilibrium (inertial == rest), 0 Tier-1 escalations!
    phys_eq = PhysicsState(x=x0.clone(), x_prev=x0.clone(), v_prev=v0, inertial=x0.clone(), x_lag=x0.clone())
    opt_eq = OptimizerState.zeros(oracle.num_nodes, 8, dev)
    res_eq = solver.solve_frame(oracle, phys_eq, opt_eq, SolverBudget(K=5), record_trace=False)
    assert res_eq.telemetry.tier1_escalations == 0
    assert float((res_eq.phys.x - x0).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 7. CUDA Integration Tests (Real Deformable, Contact, HOI, SceneOracle)
# ---------------------------------------------------------------------------


@pytest.mark.cuda
def test_unified_solver_cuda_real_scenes_and_hoi() -> None:
    dev = torch.device("cuda")
    torch.manual_seed(17)
    net = NPCOv2Net(use_learned_vcycle=True, width=32, latent_dim=8).to(dev)
    cfg = NPCOv2Config(width=32, latent_dim=8, use_learned_vcycle=True, max_escalations=2, tier1_n_cg=3)

    for scene_id, is_hoi in (
        ("spec_hetero_beam", False),
        ("cnt_bilateral_pinch", False),
        ("hoi_soft_pad_rigid_twist", True),
    ):
        problem = build_hoi_scene(scene_id, device=dev) if is_hoi else build_scene(scene_id, device=dev)
        bs = NPCOv2BenchSolver(net, cfg, name="npco_v2_cuda")
        bs.reset_scene(problem)
        x = problem.initial_positions.clone()
        v = torch.zeros_like(x)
        b = problem.initial_body()
        ctrl = problem.control_at(0)
        ctx = problem.prepare_step(x, b, ctrl)
        out = bs.solve_step(problem, x, v, b, ctrl, ctx, K=6)
        assert not out.exploded
        assert bool(torch.isfinite(out.positions).all())
        assert bs.last_telemetry is not None
        assert bs.last_telemetry.fd_hvps == 0
        pen = problem.audit_penetrations(x, out.positions, b, out.body_positions)
        assert pen.total_violations == 0

    # Verify W=1 autograd works on a real CUDA BenchProblem as well
    prob_beam = build_scene("spec_hetero_beam", device=dev)
    oracle_beam = BenchProblemOracle(prob_beam)
    solver = UnifiedSolver(net, cfg)
    x0 = prob_beam.initial_positions.clone()
    v0 = torch.zeros_like(x0)
    ctrl0 = prob_beam.control_at(0)
    ctx0 = prob_beam.prepare_step(x0, prob_beam.initial_body(), ctrl0)
    phys0 = oracle_beam.make_physics_state(x0, v0, prob_beam.initial_body(), ctrl0, ctx0)
    opt0 = OptimizerState.zeros(prob_beam.num_nodes, 8, dev)
    res_tr = solver.solve_frame(oracle_beam, phys0, opt0, SolverBudget(K=3), record_trace=True)
    net.zero_grad()
    loss_bd = solver.compute_frame_loss(res_tr, prob_beam.pinned)
    assert loss_bd.total is not None and bool(torch.isfinite(loss_bd.total))
    loss_bd.total.backward()
    grad_tot = sum(p.grad.abs().sum().item() for p in net.parameters() if p.grad is not None)
    assert math.isfinite(grad_tot) and grad_tot > 0.0


@pytest.mark.cuda
def test_scene_oracle_cloth_tet_and_joint_body_unified_step() -> None:
    from nedo.collision.joint import JointBodyConfig
    from nedo.config import Material, PhysicsConfig, SolverConfig, TetMaterial
    from nedo.model import ModelBuilder, TetModelBuilder

    assert adaptive_max_coarse(128) == 16
    assert adaptive_max_coarse(2048) == 16
    assert adaptive_max_coarse(12146) == 64

    dev = torch.device("cuda")
    torch.manual_seed(23)
    # 1. Cloth SceneOracle (with MM friction majorizer)
    xs = torch.linspace(0.0, 0.4, 5, device=dev)
    gx, gz = torch.meshgrid(xs, xs, indexing="ij")
    pos = torch.stack((gx.reshape(-1), torch.zeros(25, device=dev), gz.reshape(-1)), dim=-1)
    tri_list = []
    for r in range(4):
        for c in range(4):
            i0 = r * 5 + c
            tri_list.append([i0, i0 + 1, i0 + 6])
            tri_list.append([i0, i0 + 6, i0 + 5])
    faces = torch.tensor(tri_list, dtype=torch.long, device=dev)
    pin = torch.zeros(len(pos), dtype=torch.bool, device=dev)
    pin[:5] = True
    c_model = ModelBuilder(pos, faces, pinned=pin).build(
        Material(friction=0.8, cloth_friction=0.8),
        PhysicsConfig(dt=1.0 / 300.0, gravity=9.81, body_contact_stiffness=0.0, cloth_contact_stiffness=0.0),
    )
    c_oracle = SceneOracle(c_model, None, solver_config=SolverConfig(dat=False), friction_majorizer=True)
    net = NPCOv2Net(use_learned_vcycle=True, width=32, latent_dim=8).to(dev)
    cfg = NPCOv2Config(width=32, latent_dim=8, use_learned_vcycle=True)
    solver = UnifiedSolver(net, cfg)
    phys_c = c_oracle.make_physics_state(pos.clone(), torch.zeros_like(pos))
    opt_c = OptimizerState.zeros(c_oracle.num_nodes, 8, dev)
    res_c = solver.solve_frame(c_oracle, phys_c, opt_c, SolverBudget(K=3), record_trace=True)
    assert not res_c.telemetry.exploded
    net.zero_grad()
    loss_c = solver.compute_frame_loss(res_c, c_oracle.pinned)
    assert loss_c.total is not None and bool(torch.isfinite(loss_c.total))
    loss_c.total.backward()
    assert sum(p.grad.abs().sum().item() for p in net.parameters() if p.grad is not None) > 0.0

    # 2. Cloth SceneOracle in JointBody mode (coupled cloth + moving collider DAT)
    jb_model = ModelBuilder(pos, faces, pinned=pin).build(
        Material(friction=0.6, cloth_friction=0.6),
        PhysicsConfig(dt=1.0 / 300.0, gravity=9.81, body_contact_stiffness=1000.0, cloth_contact_stiffness=0.0),
    )
    body_init = torch.tensor(
        [
            [-0.1, -0.02, -0.1],
            [0.5, -0.02, -0.1],
            [0.5, -0.02, 0.5],
            [-0.1, -0.02, 0.5],
        ],
        dtype=torch.float32,
        device=dev,
    )
    body_faces = torch.tensor([[0, 2, 1], [0, 3, 2]], dtype=torch.long, device=dev)
    jb_cfg = JointBodyConfig(refresh_interval=1, self_contact=False, pair_contact_stiffness=100.0)
    jb_oracle = SceneOracle(
        jb_model,
        body_faces,
        solver_config=SolverConfig(dat=True, iterations=3),
        joint_body_config=jb_cfg,
        initial_body=body_init,
        friction_majorizer=True,
    )
    assert jb_oracle.joint is not None
    assert jb_oracle.dat_enabled is True
    assert jb_oracle.step_policy.use_line_search is False
    body_next = body_init.clone()
    body_next[:, 1] += 0.004
    opt_jb = OptimizerState.zeros(jb_oracle.num_nodes, 8, dev)
    x_jb, v_jb, terms_jb, res_jb = jb_oracle.step_frame(
        solver,
        opt_jb,
        pos.clone(),
        torch.zeros_like(pos),
        body_curr=body_init,
        body_next=body_next,
        budget=SolverBudget(K=3),
        compute_energy=True,
    )
    assert not res_jb.telemetry.exploded
    assert bool(torch.isfinite(x_jb).all()) and bool(torch.isfinite(v_jb).all())
    assert "body_motion_max_mm" in jb_oracle.joint_metrics
    assert isinstance(terms_jb, dict)
    jb_oracle.invalidate_caches()
    assert jb_oracle.amg_dirty is True

    # 3. Scrambled/inverted Tet SceneOracle
    rest_t = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
        device=dev,
    )
    tets = torch.tensor([[0, 1, 2, 3]], dtype=torch.long, device=dev)
    t_model = TetModelBuilder(rest_t, tets).build(
        TetMaterial(young_modulus=1e4, poisson_ratio=0.35, density=1000.0),
        PhysicsConfig(dt=1.0 / 300.0, gravity=0.0, body_contact_stiffness=0.0, cloth_contact_stiffness=0.0),
    )
    t_oracle = SceneOracle(t_model, None, solver_config=SolverConfig(dat=False), friction_majorizer=True)
    x_inv = rest_t.clone()
    x_inv[3, 2] = -1.0  # inverted tet (det(F) < 0)
    phys_t = t_oracle.make_physics_state(x_inv, torch.zeros_like(x_inv))
    e_init_t = t_oracle.evaluate_lagged_energy(phys_t, phys_t.x)
    opt_t = OptimizerState.zeros(t_oracle.num_nodes, 8, dev)
    res_t = solver.solve_frame(t_oracle, phys_t, opt_t, SolverBudget(K=3), record_trace=True)
    assert not res_t.telemetry.exploded
    assert t_oracle.evaluate_lagged_energy(res_t.phys, res_t.phys.x) <= e_init_t + 1e-6


def test_amg_contact_mult_and_unified_npco_config_defaults() -> None:
    """Verify canonical NPCOv2Config defaults (amg_contact_mult, unified w_d/w_c) on CPU."""
    cfg = NPCOv2Config()
    assert cfg.amg_contact_mult == 50.0
    assert cfg.w_d == 0.35
    assert cfg.w_c == 0.15
    assert cfg.use_fused_kernels is True
    assert not hasattr(cfg, "w_d_train")
    assert not hasattr(cfg, "w_d_eval")


@pytest.mark.cuda
def test_joint_body_cloth_contact_pack_zero_sum_and_external_isolation() -> None:
    """Verify zero-sum cloth+stitch+external JointBody contact pack on CUDA."""
    from nedo.config import Material, PhysicsConfig
    from nedo.energy.cloth_hessian import cloth_block_hessian6
    from nedo.model import ModelBuilder
    from nedo.numerics.dynamic_contact_amg import extract_joint_body_cloth_contact_pack
    from nedo.state import ContactPairs

    dev = torch.device("cuda")
    rest = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.1, 0.0, 0.0],
            [0.0, 0.1, 0.0],
            [0.02, 0.02, 0.0005],
        ],
        dtype=torch.float32,
        device=dev,
    )
    faces = torch.tensor([[0, 1, 2]], dtype=torch.long, device=dev)
    model = ModelBuilder(rest, faces).build(
        Material(),
        PhysicsConfig(dt=1.0 / 300.0, cloth_contact_radius=0.002, cloth_contact_stiffness=1e4),
    )
    pairs = ContactPairs(
        vertex_ids=torch.tensor([3], dtype=torch.int32, device=dev),
        face_ids=torch.tensor([0], dtype=torch.int32, device=dev),
        edge_a=torch.empty(0, dtype=torch.int32, device=dev),
        edge_b=torch.empty(0, dtype=torch.int32, device=dev),
    )
    h6_int, _ = cloth_block_hessian6(
        model, rest, cloth_pairs=pairs, current=rest, friction_majorizer=True,
    )
    h6_tot = h6_int.clone()
    h6_tot[0, :3] += 500.0  # external contact on vertex 0 only
    pack = extract_joint_body_cloth_contact_pack(
        model, rest, h6_tot, pairs, rest, friction_majorizer=True,
    )
    assert pack is not None
    assert pack.stencil_nodes is not None and pack.stencil_weights is not None
    # Expect 1 external 1-node stencil (vertex 0) + 1 active VT 4-node zero-sum stencil
    assert pack.stencil_nodes.shape[0] == 2
    assert int(pack.stencil_nodes[0, 0].item()) == 0
    assert abs(float(pack.stencil_weights[0].sum().item()) - 1.0) < 1e-12
    assert abs(float(pack.stencil_weights[1].sum().item())) < 1e-12
