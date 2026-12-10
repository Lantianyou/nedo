"""Unit and GPU parity tests for the Lagged Hessian (``SolverConfig.hessian_interval``).

Covers:
1. Config validation and the ``hessian_interval == 1`` exactness guarantee (bit-identical to baseline).
2. Eager ``Solver`` schedule: strictly ``ceil(K / M)`` block-Hessian evaluations per frame (plus contact refreshes).
3. Eager vs captured ``IterationGraph`` CUDA-Graph parity at ``hessian_interval = 3`` (Cloth + DAT/IPC and Tet).
4. Real wall-clock scaling of the Warp Hessian kernels inside ``benchmark_e2e_10k`` (~1/M).
"""
from __future__ import annotations

import math

import pytest
import torch

from nedo.checkpoint import build_optimizer_from_config
from nedo.config import Material, NetworkConfig, PhysicsConfig, SolverConfig, TetMaterial
from nedo.eval.phase0_gate import benchmark_e2e_10k
from nedo.model import ModelBuilder, TetModelBuilder
from nedo.scenes import _cuboid_tets
from nedo.solver import Solver
from nedo.state import Control, State

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _small_v2_net(device: torch.device):
    cfg = NetworkConfig(
        width=64,
        depth=1,
        multigrid=True,
        coarse_depth=2,
        coarse_levels=2,
        post_smooth=True,
        per_vertex_scale=True,
        local_features=True,
        latent_dim=16,
        hessian_features="diag3x3",
        coarsen_mode="stiffness_amg",
        offset_min=-9.0,
        offset_max=2.0,
        coarse_skip=True,
    )
    return build_optimizer_from_config(cfg, device, train=False).eval()


def _cloth_scene(device: torch.device, *, nx: int = 16, ny: int = 16):
    xs = torch.linspace(-0.2, 0.2, nx, device=device)
    zs = torch.linspace(-0.2, 0.2, ny, device=device)
    gx, gz = torch.meshgrid(xs, zs, indexing="ij")
    rest = torch.stack((gx.reshape(-1), torch.full((nx * ny,), 0.1, device=device), gz.reshape(-1)), dim=-1)
    ids = torch.arange(nx * ny, device=device).reshape(nx, ny)
    faces = torch.cat((
        torch.stack((ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:]), dim=-1).reshape(-1, 3),
        torch.stack((ids[:-1, :-1], ids[1:, 1:], ids[:-1, 1:]), dim=-1).reshape(-1, 3),
    ), dim=0)
    pinned = torch.zeros(nx * ny, dtype=torch.bool, device=device)
    pinned[ids[0, :]] = True
    body_v = torch.tensor([[-1, 0, -1], [1, 0, -1], [1, 0, 1], [-1, 0, 1]], dtype=torch.float32, device=device)
    body_f = torch.tensor([[0, 2, 1], [0, 3, 2]], dtype=torch.long, device=device)
    phys = PhysicsConfig(dt=1.0 / 60.0, contact_model="ipc_cloth", cloth_contact_stiffness=5000.0)
    model = ModelBuilder(rest, faces, pinned=pinned).build(Material(), phys)
    ctrl = Control(body_v, body_v, rest[pinned].clone())
    return model, body_f, rest, ctrl


def _tet_scene(device: torch.device):
    rest_np, tets_np = _cuboid_tets(6, 2, 2, 0.05)
    rest = torch.as_tensor(rest_np, dtype=torch.float32, device=device)
    tets = torch.as_tensor(tets_np, dtype=torch.long, device=device)
    pinned = rest[:, 0] < 1e-6
    model = TetModelBuilder(rest, tets, pinned=pinned).build(
        TetMaterial(density=1000.0, young_modulus=1e5, poisson_ratio=0.45),
        PhysicsConfig(dt=1.0 / 60.0),
    )
    ctrl = Control(torch.empty((0, 3), device=device), torch.empty((0, 3), device=device), rest[pinned].clone())
    empty_f = torch.empty((0, 3), dtype=torch.long, device=device)
    return model, empty_f, rest, ctrl


def _run(solver, state, ctrl, frames):
    for _ in range(frames):
        solver.step(state, ctrl, compute_energy=False)
    return state


class TestLaggedHessianConfig:
    def test_default_is_exact_every_iteration(self):
        assert SolverConfig().hessian_interval == 1

    @pytest.mark.parametrize("bad", [0, -1, -7])
    def test_rejects_interval_below_one(self, bad):
        with pytest.raises(ValueError, match="hessian_interval"):
            SolverConfig(hessian_interval=bad)

    @pytest.mark.parametrize("bad", [1.5, "3", None, True])
    def test_rejects_non_int_interval(self, bad):
        with pytest.raises(ValueError, match="hessian_interval"):
            SolverConfig(hessian_interval=bad)

    def test_accepts_positive_intervals(self):
        for good in (1, 2, 3, 15):
            assert SolverConfig(hessian_interval=good).hessian_interval == good


class TestLaggedHessianEager:
    def test_interval_one_is_bit_identical_to_baseline(self):
        device = torch.device("cuda")
        net = _small_v2_net(device)
        model, body_f, rest, ctrl = _cloth_scene(device)

        base = Solver(model, net, body_f, config=SolverConfig(
            iterations=6, cuda_graph=False, dat=True, reuse_contacts=True))
        lag1 = Solver(model, net, body_f, config=SolverConfig(
            iterations=6, cuda_graph=False, dat=True, reuse_contacts=True, hessian_interval=1))
        st_base = State(rest.clone(), torch.zeros_like(rest))
        st_lag1 = State(rest.clone(), torch.zeros_like(rest))

        _run(base, st_base, ctrl, 4)
        _run(lag1, st_lag1, ctrl, 4)

        # hessian_interval == 1 must not change a single bit of the trajectory.
        assert torch.equal(st_base.positions, st_lag1.positions)
        assert base.hessian_calls == lag1.hessian_calls

    def test_eager_hessian_eval_count_is_ceil_k_over_m(self):
        device = torch.device("cuda")
        net = _small_v2_net(device)
        model, body_f, rest, ctrl = _cloth_scene(device)
        K, M, frames = 9, 3, 3

        solver = Solver(model, net, body_f, config=SolverConfig(
            iterations=K, cuda_graph=False, dat=True, reuse_contacts=True, hessian_interval=M))
        state = State(rest.clone(), torch.zeros_like(rest))
        _run(solver, state, ctrl, 1)  # warm caches (contact buffers, tet cache, ...)

        solver.hessian_calls = 0
        _run(solver, state, ctrl, frames)

        per_frame = math.ceil(K / M)
        # Strict lower bound: ceil(K/M) per frame, plus any extra DAT contact refreshes.
        assert solver.hessian_calls >= per_frame * frames
        # ... and never the every-iteration count unless DAT refreshed on every iteration.
        assert solver.hessian_calls < K * frames

    def test_eager_reuses_cached_hessian_buffers_between_recomputes(self):
        device = torch.device("cuda")
        net = _small_v2_net(device)
        model, body_f, rest, ctrl = _cloth_scene(device)

        solver = Solver(model, net, body_f, config=SolverConfig(
            iterations=6, cuda_graph=False, dat=True, reuse_contacts=True, hessian_interval=3))
        state = State(rest.clone(), torch.zeros_like(rest))
        solver.prepare(state, ctrl)
        assert state.collision_snapshot is not None

        first = solver.network_inputs(state, state.candidate.detach())
        ptr = first["hessian6"].data_ptr()
        assert state.iteration == 0

        # Intermediate iterations (iteration % M != 0) reuse the exact same static buffers.
        for iteration in (1, 2):
            state.iteration = iteration
            assert solver.hessian_due(state) is False
            reused = solver.network_inputs(state, state.candidate.detach())
            assert reused["hessian6"].data_ptr() == ptr
            assert reused["inertia_diag"].data_ptr() == first["inertia_diag"].data_ptr()

        # Iteration % M == 0 forces a recompute into the same static buffers.
        state.iteration = 3
        assert solver.hessian_due(state) is True
        recomputed = solver.network_inputs(state, state.candidate.detach())
        assert recomputed["hessian6"].data_ptr() == ptr

        # A contact refresh must always force fresh contact curvature.
        state.iteration = 4
        assert solver.hessian_due(state) is False
        solver.invalidate_hessian()
        assert solver.hessian_due(state) is True

    def test_contact_refresh_forces_recompute(self):
        device = torch.device("cuda")
        net = _small_v2_net(device)
        model, body_f, rest, ctrl = _cloth_scene(device)
        solver = Solver(model, net, body_f, config=SolverConfig(
            iterations=6, cuda_graph=False, dat=True, reuse_contacts=True, hessian_interval=3))
        state = State(rest.clone(), torch.zeros_like(rest))
        solver.prepare(state, ctrl)
        assert state.collision_snapshot is not None
        solver.network_inputs(state, state.candidate.detach())

        state.iteration = 1  # 1 % 3 != 0 -> not due
        assert solver.hessian_due(state) is False
        # Simulate a DAT refresh producing a new snapshot object.
        state.collision_snapshot = solver.detect(state.candidate)
        assert solver.hessian_due(state) is True


class TestLaggedHessianIterationGraph:
    def test_cloth_eager_vs_graph_parity_interval_3(self):
        device = torch.device("cuda")
        net = _small_v2_net(device)
        model, body_f, rest, ctrl = _cloth_scene(device)

        s_e = Solver(model, net, body_f, config=SolverConfig(
            iterations=9, cuda_graph=False, dat=True, reuse_contacts=True, hessian_interval=3))
        s_g = Solver(model, net, body_f, config=SolverConfig(
            iterations=9, cuda_graph=True, dat=True, reuse_contacts=True, hessian_interval=3))
        st_e = State(rest.clone(), torch.zeros_like(rest))
        st_g = State(rest.clone(), torch.zeros_like(rest))

        for _ in range(4):
            s_e.step(st_e, ctrl, compute_energy=False)
            s_g.step(st_g, ctrl, compute_energy=False)

        assert s_g.iteration_graph is not None
        assert s_g.iteration_graph.lag_hessian is True
        assert s_g.iteration_graph.hessian_interval == 3
        assert (st_e.positions - st_g.positions).abs().max().item() < 5e-4

        # Resident multi-step replay stays finite and matches eager.
        s_g.step_many(st_g, [ctrl] * 3, compute_last_energy=True)
        s_e.step_many(st_e, [ctrl] * 3, compute_last_energy=False)
        assert torch.isfinite(st_g.positions).all()
        assert (st_e.positions - st_g.positions).abs().max().item() < 5e-4

    def test_tet_eager_vs_graph_parity_interval_3(self):
        device = torch.device("cuda")
        net = _small_v2_net(device)
        model, empty_f, rest, ctrl = _tet_scene(device)

        s_e = Solver(model, net, empty_f, config=SolverConfig(
            iterations=9, cuda_graph=False, dat=False, reuse_contacts=True, hessian_interval=3))
        s_g = Solver(model, net, empty_f, config=SolverConfig(
            iterations=9, cuda_graph=True, dat=False, reuse_contacts=True, hessian_interval=3))
        st_e = State(rest.clone(), torch.zeros_like(rest))
        st_g = State(rest.clone(), torch.zeros_like(rest))

        for _ in range(4):
            s_e.step(st_e, ctrl, compute_energy=False)
            s_g.step(st_g, ctrl, compute_energy=False)

        assert s_g.iteration_graph is not None
        assert (st_e.positions - st_g.positions).abs().max().item() < 5e-4

    def test_graph_interval_one_is_bit_identical_to_baseline(self):
        device = torch.device("cuda")
        net = _small_v2_net(device)
        model, body_f, rest, ctrl = _cloth_scene(device)

        s_base = Solver(model, net, body_f, config=SolverConfig(
            iterations=6, cuda_graph=True, dat=True, reuse_contacts=True))
        s_lag1 = Solver(model, net, body_f, config=SolverConfig(
            iterations=6, cuda_graph=True, dat=True, reuse_contacts=True, hessian_interval=1))
        st_base = State(rest.clone(), torch.zeros_like(rest))
        st_lag1 = State(rest.clone(), torch.zeros_like(rest))

        for _ in range(4):
            s_base.step(st_base, ctrl, compute_energy=False)
            s_lag1.step(st_lag1, ctrl, compute_energy=False)

        assert s_base.iteration_graph is not None
        assert s_lag1.iteration_graph is not None
        # interval == 1 keeps the exact single-iteration captured loop: no lag machinery at all.
        assert s_lag1.iteration_graph.lag_hessian is False
        assert s_lag1.iteration_graph.hess_due is None
        assert torch.equal(st_base.positions, st_lag1.positions)

    def test_lagged_graph_is_faster_and_still_stable(self):
        """The conditional node must actually skip the Warp Hessian kernels (wall clock drops)."""
        device = torch.device("cuda")
        net = _small_v2_net(device)
        model, body_f, rest, ctrl = _cloth_scene(device, nx=48, ny=48)

        def time_it(interval: int) -> tuple[float, State]:
            solver = Solver(model, net, body_f, config=SolverConfig(
                iterations=15, cuda_graph=True, dat=True, reuse_contacts=True, hessian_interval=interval))
            state = State(rest.clone(), torch.zeros_like(rest))
            for _ in range(3):
                solver.step(state, ctrl, compute_energy=False)
            torch.cuda.synchronize(device)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            solver.step_many(state, [ctrl] * 10, compute_last_energy=False)
            end.record()
            torch.cuda.synchronize(device)
            return start.elapsed_time(end), state

        ms1, st1 = time_it(1)
        ms3, st3 = time_it(3)
        assert torch.isfinite(st1.positions).all()
        assert torch.isfinite(st3.positions).all()
        # Sanity bound only: the Hessian is one of several per-iteration costs, so require a strict win.
        assert ms3 < ms1, f"lagged Hessian did not reduce wall clock: M=1 {ms1:.2f} ms vs M=3 {ms3:.2f} ms"


class TestLaggedHessianBenchmark:
    def test_benchmark_e2e_10k_scales_warp_hess_ms(self):
        device = torch.device("cuda")
        net = _small_v2_net(device)

        base = benchmark_e2e_10k(net, device, K=15, warmup_frames=2, timed_frames=4, hessian_interval=1)
        lagged = benchmark_e2e_10k(net, device, K=15, warmup_frames=2, timed_frames=4, hessian_interval=3)

        for result in (base, lagged):
            assert math.isfinite(result["e2e_frame_ms_10k"])
            assert result["warp_hess_ms"] > 0.0
        assert base["hessian_interval"] == 1.0
        assert lagged["hessian_interval"] == 3.0
        assert base["hessian_evals_per_frame"] == 15.0
        assert lagged["hessian_evals_per_frame"] == 5.0
        # ~1/M of the per-frame Warp Hessian cost.
        ratio = lagged["warp_hess_ms"] / base["warp_hess_ms"]
        assert 0.15 < ratio < 0.55, f"warp_hess_ms ratio {ratio:.3f} is not ~1/3"

    def test_benchmark_e2e_10k_default_is_unchanged(self):
        device = torch.device("cuda")
        net = _small_v2_net(device)
        default = benchmark_e2e_10k(net, device, K=6, warmup_frames=1, timed_frames=2)
        explicit = benchmark_e2e_10k(net, device, K=6, warmup_frames=1, timed_frames=2, hessian_interval=1)
        assert default["hessian_interval"] == 1.0
        assert explicit["hessian_interval"] == 1.0
        assert default["hessian_evals_per_frame"] == explicit["hessian_evals_per_frame"]
