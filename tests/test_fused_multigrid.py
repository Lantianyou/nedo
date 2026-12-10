"""Unit tests for ``FusedMultigridOptimizer``: the Rung 5 FP16 Triton + CUDA-Graph fused inference engine for the
Foundation V2 ``LearnedOptimizer`` (diag3x3 Hessian features, ``coarse_skip``, bounded per-vertex offsets, widths
64 / 96 / 128 / 192).

Run with ``.venv/bin/python -m unittest tests/test_fused_multigrid.py -v``.
"""
import math
import sys
import time
import unittest
from pathlib import Path

import torch

from examples.scenes import _cuboid_tets
from nedo.config import Material, PhysicsConfig, SolverConfig, TetMaterial, load_checkpoint
from nedo.energy.tet_hessian import HeterogeneousTetSystem
from nedo.model import ModelBuilder, TetModelBuilder
from nedo.nn import build_optimizer, fused_backend
from nedo.nn.fused import FusedMultigridOptimizer
from nedo.nn.multigrid import MultigridMeshGraph
from nedo.nn.network import MeshGraph
from nedo.solver.solver import Solver
from nedo.state import Control, History, State

STEPS = 5
# FP16 engine: the cosine similarity of the update must exceed 0.9999 (measured >= 0.999999, rel error ~2e-4..1e-3).
FP16 = dict(rel=5e-3, cos=0.9999, log_scale=2e-3, latent=5e-3)
# FP32 engine (IEEE tl.dot): every output tracks the FP32 reference to rounding noise (measured ~1e-6).
FP32 = dict(rel=1e-4, cos=1.0 - 1e-9, log_scale=1e-4, latent=1e-3)

# The three required Foundation V2 configurations.
CONFIGS = (
    ("w96_cd2_diag3x3", dict(width=96, coarse_depth=2, hessian_features="diag3x3", coarse_skip=False)),
    ("w128_cd4_diag3x3_skip_-9_2",
     dict(width=128, coarse_depth=4, hessian_features="diag3x3", coarse_skip=True, offset_min=-9.0, offset_max=2.0)),
    ("w192_cd4_diag3x3_skip", dict(width=192, coarse_depth=4, hessian_features="diag3x3", coarse_skip=True)),
)


def _report(message):
    """Print straight to the real stdout: the unittest runner swallows ``print`` of passing tests."""
    stream = sys.__stdout__ or sys.stdout
    stream.write(message + "\n")
    stream.flush()


def _grid_mesh(n_side, device):
    """Square triangulated grid with its directed graph edges (with self-loops), as the Solver builds them."""
    ys, xs = torch.meshgrid(
        torch.linspace(0.0, 1.0, n_side, device=device),
        torch.linspace(0.0, 1.0, n_side, device=device),
        indexing="ij",
    )
    rest = torch.stack((xs, ys, torch.zeros_like(xs)), dim=-1).reshape(-1, 3)
    idx = torch.arange(n_side * n_side, device=device).reshape(n_side, n_side)
    v00 = idx[:-1, :-1].reshape(-1)
    idx[:-1, 1:].reshape(-1)
    idx[1:, :-1].reshape(-1)
    v11 = idx[1:, 1:].reshape(-1)
    undir = torch.cat((
        torch.stack((idx[:-1, :].reshape(-1), idx[1:, :].reshape(-1)), dim=1),
        torch.stack((idx[:, :-1].reshape(-1), idx[:, 1:].reshape(-1)), dim=1),
        torch.stack((v00, v11), dim=1),
    ), dim=0)
    loops = torch.arange(len(rest), device=device).expand(2, -1)
    return rest, torch.cat((undir.T, undir.T.flip(0), loops), dim=1)


def _tet_graph(rest, tets):
    pairs = torch.cat([tets[:, [i, j]] for i in range(4) for j in range(i + 1, 4)], dim=0)
    edges = pairs.sort(dim=1).values.unique(dim=0)
    loops = torch.arange(len(rest), device=rest.device).expand(2, -1)
    adj = torch.cat((edges.T, edges.T.flip(0), loops), dim=1)
    return MultigridMeshGraph.build(adj, len(rest), coarse_levels=2, coarsen_mode="adaptive_ratio")


def _graph(edges, n, coarse_levels=2):
    return MultigridMeshGraph.build(edges, n, coarse_levels=coarse_levels)


def _network(device, **overrides):
    """Foundation V2 network with non-trivial output heads so the comparison exercises every branch."""
    kwargs = dict(width=96, depth=1, initial_scale=1e-4, multigrid=True, coarse_depth=2, coarse_levels=2,
                  post_smooth=True, per_vertex_scale=True, local_features=True, latent_dim=16,
                  hessian_features="diag3x3", max_log_scale=0.0)
    kwargs.update(overrides)
    torch.manual_seed(0)
    net = build_optimizer(**kwargs).to(device).eval()
    with torch.no_grad():
        # The last layers of every head are zero-initialised by default: give them weights (but keep the
        # offset bias z0, which pins the initial per-vertex offset to 0).
        for head in (net.direction_head[-1], net.scale_head[-1]):
            head.weight.normal_(std=0.05)
        net.direction_head[-1].bias[:3].normal_(std=0.3)
        if getattr(net, "latent_head", None) is not None:
            net.latent_head.weight.normal_(std=0.05)
            net.latent_head.bias.normal_(std=0.3)
        if getattr(net, "coarse_update_head", None) is not None:
            net.coarse_update_head.weight.normal_(std=0.05)
            net.coarse_update_head.bias.normal_(std=0.3)
        if getattr(net, "coarse_out_norm", None) is not None:
            # Perturb coarse_out_norm affine so tests catch any missing scale/shift before coarse_update_head.
            net.coarse_out_norm.weight.uniform_(0.7, 1.4)
            net.coarse_out_norm.bias.normal_(std=0.2)
    return net


def _physics(n, device, generator):
    """SPD 3x3 blocks spanning a 1e20 stiffness range with per-block conditioning up to ~e^14, plus inertia
    diagonals.  (network.py's anisotropy channel overflows float32 for H > ~1e19, so the range stops at 1e17.)"""
    q = torch.linalg.qr(torch.randn(n, 3, 3, device=device, dtype=torch.float64, generator=generator)).Q
    base = torch.exp(torch.empty(n, device=device, dtype=torch.float64).uniform_(-7.0, 39.0, generator=generator))
    eig = base[:, None] * torch.exp(
        torch.empty(n, 3, device=device, dtype=torch.float64).uniform_(-14.0, 0.0, generator=generator))
    a = (q * eig[:, None, :]) @ q.transpose(1, 2)
    hess6 = torch.stack((a[:, 0, 0], a[:, 1, 1], a[:, 2, 2], a[:, 0, 1], a[:, 0, 2], a[:, 1, 2]), dim=1)
    inertia = torch.exp(torch.empty(n, device=device, dtype=torch.float64).uniform_(-3.0, 20.0, generator=generator))
    return hess6.float().contiguous(), inertia.float()


def _history(net, like, generator):
    """Non-trivial recurrent state: random previous gradient / update / latent and a log scale near the clamp."""
    h = net.initial_history(like)
    return History(
        torch.randn(like.shape, device=like.device, generator=generator) * 0.7,
        torch.randn(like.shape, device=like.device, generator=generator) * 1e-3,
        h.log_scale + 0.4 * torch.randn(h.log_scale.shape, device=like.device, generator=generator) + 7.5,
        0.5 * torch.randn(h.latent.shape, device=like.device, generator=generator),
    )


def _gradients(n, device, steps, seed=11):
    gen = torch.Generator(device=device).manual_seed(seed)
    return [torch.randn(1, n, 3, device=device, generator=gen) * (0.7 ** k + 0.2) * 10.0 ** (-0.5 * k)
            for k in range(steps)]


def _bench(fn, iters, warmup):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / iters * 1e3


def _check(test, label, u_ref, h_ref, u_fus, h_fus, pinned, tol):
    """Compare one fused step against ``LearnedOptimizer.forward`` and report max abs diff / cosine similarity."""
    a = u_ref[0].double()
    b = u_fus[0].double()
    cos = float((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-300))
    rel = float((a - b).norm() / a.norm().clamp_min(1e-300))
    max_abs = float((a - b).abs().max()) / max(float(a.abs().max()), 1e-300)
    ls_err = float((h_fus.log_scale - h_ref.log_scale).abs().max())
    lat_err = float((h_fus.latent - h_ref.latent).abs().max())
    raw_err = float((h_fus.last_gradient - h_ref.last_gradient).abs().max())
    _report(f"    {label:58s} cos={cos:.7f} rel={rel:.2e} max|du|/max|u|={max_abs:.2e} "
           f"dlog_scale={ls_err:.2e} dlatent={lat_err:.2e}")
    test.assertTrue(torch.isfinite(u_fus).all() and torch.isfinite(h_fus.latent).all(), label)
    test.assertGreaterEqual(cos, tol["cos"], f"{label}: cosine {cos}")
    test.assertLess(rel, tol["rel"], f"{label}: relative error {rel}")
    test.assertLess(ls_err, tol["log_scale"], f"{label}: log_scale error {ls_err}")
    test.assertLess(lat_err, tol["latent"], f"{label}: latent error {lat_err}")
    test.assertEqual(raw_err, 0.0, f"{label}: last_gradient must equal the masked gradient")
    test.assertEqual(float(h_fus.latent[0, pinned].abs().max()), 0.0, f"{label}: latent on pinned vertices")


def _run_mode(test, mode, fused, graph, pinned, hess6, inertia, hist):
    """Build `run(grad) -> History` for one execution mode.  Every mode feeds the engine its own previous outputs."""
    if mode == "eager":
        def run(grad):
            # Feed the engine its own (static-buffer) History: the engine must be alias-safe.
            run.history = fused(gradient=grad, history=run.history, pinned=pinned, graph=graph,
                                hessian6=hess6, inertia_diag=inertia)[1]
            return run.history
        run.history = hist

    elif mode == "graph-caller-tensors":
        # CUDA graph over caller-owned static input tensors (the FusedMultigridOptimizer capture pattern).
        g_buf = torch.zeros_like(hist.last_gradient)
        h_buf = History(hist.last_gradient.clone(), hist.last_update.clone(), hist.log_scale.clone(),
                        hist.latent.clone())

        def step():
            return fused(gradient=g_buf, history=h_buf, pinned=pinned, graph=graph,
                         hessian6=hess6, inertia_diag=inertia)

        step()
        torch.cuda.synchronize()
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured):
            step()

        def run(grad):
            g_buf.copy_(grad)
            captured.replay()
            out = fused.history
            h_buf.last_gradient.copy_(out.last_gradient)
            h_buf.last_update.copy_(fused.update)
            h_buf.log_scale.copy_(out.log_scale)
            h_buf.latent.copy_(out.latent)
            return out
    else:
        raise ValueError(mode)
    return run


def _rollout(test, label, net, graph, fused, pinned, hess6, inertia, grads, tol, mode):
    device = pinned.device
    gen = torch.Generator(device=device).manual_seed(5)
    h_ref = _history(net, grads[0], gen)
    hist = History(h_ref.last_gradient.clone(), h_ref.last_update.clone(), h_ref.log_scale.clone(),
                   h_ref.latent.clone())
    run = _run_mode(test, mode, fused, graph, pinned, hess6, inertia, hist)
    with torch.no_grad():
        for k, grad in enumerate(grads):
            h_fus = run(grad)
            u_ref, h_ref = net(gradient=grad, history=h_ref, pinned=pinned, graph=graph,
                               hessian6=hess6, inertia_diag=inertia)
            _check(test, f"{label} [{mode}] step {k}", u_ref, h_ref, fused.update, h_fus, pinned, tol)


@unittest.skipUnless(torch.cuda.is_available(), "NeDO requires a CUDA GPU")
class TestFusedMultigridOptimizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = torch.device("cuda:0")
        torch.backends.cuda.matmul.allow_tf32 = False  # the reference must be true FP32

    def _scene(self, n_side=14, coarse_levels=2):
        rest, edges = _grid_mesh(n_side, self.device)
        n = len(rest)
        pinned = torch.zeros(n, dtype=torch.bool, device=self.device)
        pinned[:n_side] = True
        return _graph(edges, n, coarse_levels), pinned

    def test_supports_matrix(self):
        graph, _ = self._scene()
        self.assertTrue(FusedMultigridOptimizer.supports(_network(self.device)))
        self.assertTrue(FusedMultigridOptimizer.supports(_network(self.device), graph))
        # Constructor contracts: (network, graph, vertices) like FusedMultigridOptimizer, and (network, graph, device).
        net = _network(self.device)
        n = len(graph.row_ptr) - 1
        self.assertEqual(FusedMultigridOptimizer(net, graph, n).vertices, n)
        self.assertEqual(FusedMultigridOptimizer(net, graph, self.device).device, self.device)
        self.assertEqual(FusedMultigridOptimizer.from_model(net, graph, device=self.device).vertices, n)
        with self.assertRaises(ValueError):
            FusedMultigridOptimizer(net, graph, n + 1)
        # The classic V1 configuration (no Hessian features, no coarse skip, default offsets) is a subset.
        v1 = _network(self.device, hessian_features="none")
        self.assertTrue(FusedMultigridOptimizer.supports(v1, graph))
        self.assertTrue(FusedMultigridOptimizer.supports(v1, graph))
        diag = _network(self.device)
        self.assertTrue(FusedMultigridOptimizer.supports(diag, graph))
        for overrides in (
            dict(width=48), dict(depth=2), dict(multigrid=False), dict(per_vertex_scale=False),
            dict(local_features=False), dict(latent_dim=0), dict(step_anchor="newton_hybrid"),
            dict(hessian_features="bogus"), dict(coarse_depth=0),
        ):
            self.assertFalse(FusedMultigridOptimizer.supports(_network(self.device, **overrides), graph), overrides)
        # coarse_skip=True needs the coarse_update_head that the constructor only builds with coarse_skip.
        skip = _network(self.device, coarse_skip=True)
        self.assertTrue(FusedMultigridOptimizer.supports(skip, graph))
        skip.coarse_update_head = None
        self.assertFalse(FusedMultigridOptimizer.supports(skip, graph))
        # Graph requirements: a multigrid graph with restriction / prolongation tables.
        self.assertFalse(FusedMultigridOptimizer.supports(_network(self.device), MeshGraph(graph.neighbors, graph.row_ptr)))
        self.assertFalse(FusedMultigridOptimizer.supports("not a network"))
        self.assertFalse(FusedMultigridOptimizer.supports(FusedMultigridOptimizer))

    def test_fp16_equivalence_configs(self):
        graph, pinned = self._scene()
        n = len(pinned)
        grads = _gradients(n, self.device, STEPS)
        for label, cfg in CONFIGS:
            net = _network(self.device, **cfg)
            hess6, inertia = _physics(n, self.device, torch.Generator(device=self.device).manual_seed(3))
            fused = FusedMultigridOptimizer.from_model(net, graph, self.device)
            self.assertEqual(fused.dtype, torch.float16)
            for mode in ("eager", "graph-caller-tensors"):
                _rollout(self, label, net, graph, fused, pinned, hess6, inertia, grads, FP16, mode)

    def test_fp32_mode_equivalence(self):
        graph, pinned = self._scene()
        n = len(pinned)
        grads = _gradients(n, self.device, STEPS, seed=23)
        for label, cfg in CONFIGS:
            net = _network(self.device, **cfg)
            hess6, inertia = _physics(n, self.device, torch.Generator(device=self.device).manual_seed(3))
            fused = FusedMultigridOptimizer.from_model(net, graph, self.device, dtype=torch.float32)
            self.assertEqual(fused.dtype, torch.float32)
            _rollout(self, label, net, graph, fused, pinned, hess6, inertia, grads, FP32, "eager")

    def test_hessian_modes_and_variants(self):
        """scalar / none Hessian modes, missing inertia, post_smooth=False, coarse_levels=1, coarse_depth 1 and 3,
        width 64, asymmetric offsets."""
        n_side = 14
        rest, edges = _grid_mesh(n_side, self.device)
        n = len(rest)
        pinned = torch.zeros(n, dtype=torch.bool, device=self.device)
        pinned[:n_side] = True
        grads = _gradients(n, self.device, 3, seed=17)
        hess6, inertia = _physics(n, self.device, torch.Generator(device=self.device).manual_seed(3))
        cases = (
            ("w64_cd1_scalar_lv1", 1, dict(width=64, coarse_depth=1, hessian_features="scalar"), False),
            ("w96_cd2_none_skip_nosmooth", 2,
             dict(width=96, coarse_depth=2, hessian_features="none", coarse_skip=True, post_smooth=False), True),
            ("w64_cd3_diag_maxls_none_no_inertia", 2, dict(width=64, coarse_depth=3, max_log_scale=None), True),
            ("w128_cd3_diag_skip_offset_-3_0.5_lv1", 1,
             dict(width=128, coarse_depth=3, coarse_skip=True, offset_min=-3.0, offset_max=0.5), True),
        )
        for label, levels, cfg, no_inertia in cases:
            graph = _graph(edges, n, levels)
            net = _network(self.device, **cfg)
            fused = FusedMultigridOptimizer.from_model(net, graph, self.device)
            _rollout(self, label, net, graph, fused, pinned, hess6, None if no_inertia else inertia, grads, FP16,
                     "eager")
        # Without hessian6 the Hessian modes must refuse to run; "none" must ignore it.
        net = _network(self.device, hessian_features="none")
        fused = FusedMultigridOptimizer.from_model(net, _graph(edges, n), self.device)
        _rollout(self, "w96_cd2_none_no_physics", net, _graph(edges, n), fused, pinned, hess6, None, grads, FP16,
                 "eager")
        with self.assertRaises(ValueError):
            FusedMultigridOptimizer.from_model(_network(self.device), _graph(edges, n), self.device)(
                gradient=grads[0], history=net.initial_history(grads[0]), pinned=pinned, graph=graph)

    def test_tet_mesh_physics_inputs(self):
        """Real block-diagonal Hessian / inertia from the tet system, on a tet graph with adaptive coarsening."""
        rest_np, tets_np = _cuboid_tets(6, 3, 3, 0.05)
        rest = torch.as_tensor(rest_np, dtype=torch.float32, device=self.device)
        tets = torch.as_tensor(tets_np, dtype=torch.int64, device=self.device)
        m = len(tets)
        system = HeterogeneousTetSystem(
            rest, tets, tet_mu=torch.full((m,), 3e4, device=self.device),
            tet_lam=torch.full((m,), 3e6, device=self.device), tet_density=torch.full((m,), 1000.0, device=self.device),
            pinned=rest[:, 0] < 1e-6, dt=1.0 / 60.0,
        )
        pinned = system.pinned
        x = rest + 0.002 * torch.randn_like(rest)
        _, grad, hess6 = system.eval_all(x, rest, rest, need_energy=False, need_grad=True, need_hess=True)
        inertia = system.vertex_mass / (system.dt * system.dt)
        n = len(rest)
        graph = _tet_graph(rest, tets)
        self.assertIsNotNone(graph.coarse)
        grads = [grad[None]] + _gradients(n, self.device, STEPS - 1, seed=29)
        for dtype, tol in ((torch.float16, FP16), (torch.float32, FP32)):
            label, cfg = CONFIGS[1]
            net = _network(self.device, **cfg)
            fused = FusedMultigridOptimizer.from_model(net, graph, self.device, dtype=dtype)
            # Physics inputs in both accepted layouts: (V, 6) / (1, V, 6) and (V,) / (1, V).
            hess_in = hess6 if dtype == torch.float16 else hess6[None]
            inertia_in = inertia if dtype == torch.float16 else inertia[None]
            _rollout(self, f"tet_{label}", net, graph, fused, pinned, hess_in, inertia_in, grads, tol, "eager")

    def test_static_buffer_replay(self):
        """Zero-overhead static-buffer API: replay is bit-identical to eager launches, independent of the block
        configuration, and the recurrent feedback graph reproduces the reference rollout."""
        graph, pinned = self._scene()
        n = len(pinned)
        label, cfg = CONFIGS[0]
        net = _network(self.device, **cfg)
        hess6, inertia = _physics(n, self.device, torch.Generator(device=self.device).manual_seed(3))
        grads = _gradients(n, self.device, STEPS)
        fused = FusedMultigridOptimizer.from_model(net, graph, self.device)
        hist = _history(net, grads[0], torch.Generator(device=self.device).manual_seed(5))
        fused.load(grads[0], hist, pinned, hessian6=hess6, inertia_diag=inertia)
        fused.capture()
        with torch.no_grad():
            fused.replay()
            graph_out = [fused.update.clone(), fused.last_gradient.clone(), fused.log_scale.clone(), fused.latent.clone()]
            io = fused.io
            eager = fused(
                gradient=io.gradient,
                history=History(io.last_gradient, io.last_update, io.log_scale, io.latent),
                pinned=io.pinned.view(torch.bool), graph=graph, hessian6=io.hessian6, inertia_diag=io.inertia_diag,
            )
            for name, got, want in zip(("update", "last_gradient", "log_scale", "latent"), graph_out,
                                       (eager[0], eager[1].last_gradient, eager[1].log_scale, eager[1].latent)):
                self.assertTrue(torch.equal(got, want), f"graph replay must be bit-identical to eager ({name})")
            # inv_g_rms output buffer == 1 / gradient_rms of the reference definition.
            free = (~pinned).sum() * 3
            rms_ref = math.sqrt(float(grads[0][0].masked_fill(pinned[:, None], 0).square().sum()) / max(int(free), 1))
            self.assertAlmostEqual(float(fused.inv_g_rms), 1.0 / rms_ref, delta=1e-5 * (1.0 / rms_ref))
            # A differently tiled engine (other BM / warp counts / gather unroll) tracks the reference equally
            # well.  (It is not bit-identical: the tile layout changes the LayerNorm reduction trees, which flips
            # a few FP16 roundings.)
            other = FusedMultigridOptimizer.from_model(
                net, graph, self.device, block=(32, 2), coarse_block=(16, 2), encode_block=(32, 4), gather_unroll=2)
            other_out = other(gradient=io.gradient,
                              history=History(io.last_gradient, io.last_update, io.log_scale, io.latent),
                              pinned=io.pinned.view(torch.bool), graph=graph, hessian6=io.hessian6,
                              inertia_diag=io.inertia_diag)
            u_ref, h_ref = net(gradient=io.gradient,
                               history=History(io.last_gradient, io.last_update, io.log_scale, io.latent),
                               pinned=io.pinned.view(torch.bool), graph=graph, hessian6=io.hessian6,
                               inertia_diag=io.inertia_diag)
            _check(self, f"{label} [retiled engine]", u_ref, h_ref, other_out[0], other_out[1], pinned, FP16)

        # Self-contained recurrent graph: write the gradient, replay, read the update.
        fused.load(grads[0], hist, pinned, hessian6=hess6, inertia_diag=inertia)
        fused.capture(feedback=True)
        h_ref = History(hist.last_gradient.clone(), hist.last_update.clone(), hist.log_scale.clone(),
                        hist.latent.clone())
        with torch.no_grad():
            for k, grad in enumerate(grads):
                fused.io.gradient.copy_(grad)
                fused.replay()
                u_ref, h_ref = net(gradient=grad, history=h_ref, pinned=pinned, graph=graph,
                                   hessian6=hess6, inertia_diag=inertia)
                _check(self, f"{label} [graph-static-feedback] step {k}", u_ref, h_ref, fused.update,
                       fused.history, pinned, FP16)


    def test_benchmark_10k_vertices(self):
        """Eager ``LearnedOptimizer`` vs the fused engine replayed from a CUDA graph on a 10,000-vertex mesh."""
        n_side = 100
        rest, edges = _grid_mesh(n_side, self.device)
        n = len(rest)
        self.assertEqual(n, 10_000)
        graph = _graph(edges, n)
        pinned = torch.zeros(n, dtype=torch.bool, device=self.device)
        pinned[:n_side] = True
        label, cfg = CONFIGS[1]
        net = _network(self.device, **cfg)
        hess6, inertia = _physics(n, self.device, torch.Generator(device=self.device).manual_seed(3))
        grad = torch.randn(1, n, 3, device=self.device)
        hist = _history(net, grad, torch.Generator(device=self.device).manual_seed(5))
        fused = FusedMultigridOptimizer.from_model(net, graph, self.device)

        hold = [hist]

        def eager_step():
            with torch.no_grad():
                _, hold[0] = net(gradient=grad, history=hold[0], pinned=pinned, graph=graph,
                                 hessian6=hess6, inertia_diag=inertia)

        eager_ms = _bench(eager_step, iters=10, warmup=3)

        def fused_step():
            fused(gradient=grad, history=hold[0], pinned=pinned, graph=graph, hessian6=hess6, inertia_diag=inertia)

        fused_ms = _bench(fused_step, iters=30, warmup=5)
        fused.load(grad, hist, pinned, hessian6=hess6, inertia_diag=inertia)
        fused.capture()
        graph_ms = _bench(fused.replay, iters=200, warmup=20)

        # The benchmarked engine is the verified one: one replay against the reference on identical inputs.
        with torch.no_grad():
            fused.load(grad, hist, pinned, hessian6=hess6, inertia_diag=inertia)
            fused.replay()
            u_ref, _ = net(gradient=grad, history=hist, pinned=pinned, graph=graph, hessian6=hess6,
                           inertia_diag=inertia)
            rel = float((fused.update - u_ref).double().norm() / u_ref.double().norm())
        self.assertLess(rel, FP16["rel"])

        _report(f"\n  10,000 vertices, {label}: eager MultigridOptimizer {eager_ms:.3f} ms/iter | fused eager "
                f"launches {fused_ms:.3f} ms/iter ({eager_ms / fused_ms:.1f}x) | fused CUDA-Graph replay "
                f"{graph_ms:.3f} ms/iter ({eager_ms / graph_ms:.1f}x)\n")
        self.assertGreater(eager_ms / graph_ms, 2.0, "fused CUDA-Graph replay must be > 2x faster than eager")

    def test_bundled_foundation_v2_checkpoints_in_solver(self):
        """All bundled Foundation V2 checkpoints load cleanly, dispatch to FusedMultigridOptimizer, and step."""
        ckpt_dir = Path(__file__).resolve().parents[1] / "checkpoints"
        ckpts = [
            "2026-12-10-foundation-v2-w128.pt",
            "2026-12-10-foundation-v2-w128-smooth.pt",
            "2026-12-10-foundation-v2-w192.pt",
        ]
        # Build a small tet model (tests TetMaterial.lame + stiffness_amg + FusedMultigridOptimizer).
        rest_np, tets_np = _cuboid_tets(4, 2, 2, 0.05)
        rest = torch.as_tensor(rest_np, dtype=torch.float32, device=self.device)
        tets = torch.as_tensor(tets_np, dtype=torch.int64, device=self.device)
        pinned = rest[:, 0] < 1e-6
        tet_model = TetModelBuilder(rest, tets, pinned=pinned).build(
            TetMaterial(young_modulus=5e4, poisson_ratio=0.45),
            PhysicsConfig(dt=1.0 / 60.0),
        )
        # Build a small cloth model as well.
        n_side = 8
        ys, xs = torch.meshgrid(
            torch.linspace(0.0, 0.5, n_side, device=self.device),
            torch.linspace(0.0, 0.5, n_side, device=self.device),
            indexing="ij",
        )
        c_rest = torch.stack((xs, ys, torch.zeros_like(xs)), dim=-1).reshape(-1, 3)
        idx = torch.arange(n_side * n_side, device=self.device).reshape(n_side, n_side)
        f0 = torch.stack((idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:]), dim=-1).reshape(-1, 3)
        f1 = torch.stack((idx[:-1, :-1], idx[1:, 1:], idx[:-1, 1:]), dim=-1).reshape(-1, 3)
        c_pinned = torch.zeros(len(c_rest), dtype=torch.bool, device=self.device)
        c_pinned[:n_side] = True
        cloth_model = ModelBuilder(c_rest, torch.cat((f0, f1), dim=0), pinned=c_pinned).build(
            Material(), PhysicsConfig(dt=1.0 / 60.0, cloth_contact_stiffness=0.0),
        )
        empty_faces = torch.empty((0, 3), dtype=torch.int64, device=self.device)
        empty_body = torch.empty((0, 3), dtype=torch.float32, device=self.device)

        for name in ckpts:
            path = ckpt_dir / name
            self.assertTrue(path.exists(), f"missing checkpoint {path}")
            payload = load_checkpoint(path)
            net = build_optimizer(**payload["config"]["network"]).to(self.device).eval()
            net.load_state_dict(payload["network"])
            for model in (tet_model, cloth_model):
                solver = Solver(model, net, empty_faces, config=SolverConfig(iterations=5, cuda_graph=False))
                self.assertIs(fused_backend(net, solver.graph), FusedMultigridOptimizer)
                self.assertIsInstance(solver.inference_network(), FusedMultigridOptimizer)
                state = State(model.rest.clone(), torch.zeros_like(model.rest))
                ctrl = Control(empty_body, empty_body, model.rest[model.pinned].clone())
                terms = solver.step(state, ctrl, compute_energy=True)
                self.assertTrue(torch.isfinite(state.positions).all(), f"NaN in {name}")
                self.assertIn("inertia", terms)

    def test_zero_and_extreme_gradients_hessians_and_static_no_inertia(self):
        """Regression: zero/tiny/huge gradients, H > 1e19 anisotropy, and capture() with inertia_diag=None."""
        graph, pinned = self._scene(n_side=10)
        n = len(pinned)
        net = _network(self.device, width=128, coarse_depth=4, hessian_features="diag3x3", coarse_skip=True)
        fused = FusedMultigridOptimizer.from_model(net, graph, self.device)
        hist = net.initial_history(torch.zeros(1, n, 3, device=self.device))
        hess_extreme = torch.zeros(n, 6, device=self.device)
        hess_extreme[:, :3] = 1e25
        hess_extreme[:, 3] = 2e24
        inert = torch.full((n,), 10.0, device=self.device)

        with torch.no_grad():
            for g in (
                torch.zeros(1, n, 3, device=self.device),
                torch.randn(1, n, 3, device=self.device) * 1e-24,
                torch.randn(1, n, 3, device=self.device) * 1e22,
            ):
                u_ref, h_ref = net(gradient=g, history=hist, pinned=pinned, graph=graph,
                                   hessian6=hess_extreme, inertia_diag=inert)
                u_fus, h_fus = fused(gradient=g, history=hist, pinned=pinned, graph=graph,
                                     hessian6=hess_extreme, inertia_diag=inert)
                self.assertTrue(torch.isfinite(u_ref).all() and torch.isfinite(u_fus).all())
                self.assertTrue(torch.isfinite(h_fus.latent).all())
                if float(u_ref.norm()) > 1e-12:
                    cos = float(torch.nn.functional.cosine_similarity(u_ref.flatten(), u_fus.flatten(), dim=0))
                    self.assertGreater(cos, 0.999)

            # capture()/replay() without inertia_diag must match eager inertia_diag=None (f_inert == 0).
            g = torch.randn(1, n, 3, device=self.device)
            fused_no_i = FusedMultigridOptimizer.from_model(net, graph, self.device)
            fused_no_i.load(g, hist, pinned, hessian6=hess_extreme)
            fused_no_i.capture()
            fused_no_i.replay()
            u_ref, _ = net(gradient=g, history=hist, pinned=pinned, graph=graph,
                           hessian6=hess_extreme, inertia_diag=None)
            cos = float(torch.nn.functional.cosine_similarity(u_ref.flatten(), fused_no_i.update.flatten(), dim=0))
            self.assertGreater(cos, 0.999)


if __name__ == "__main__":
    unittest.main()
