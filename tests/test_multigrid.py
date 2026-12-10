"""Unit and regression tests for Multigrid coarsening, optimizer, short-unroll training, and fused inference."""
import math
import unittest
from pathlib import Path

import torch

from nedo.config import (
    Material,
    NetworkConfig,
    PhysicsConfig,
    SolverConfig,
    inference_weights,
    load_checkpoint,
    load_config,
)
from nedo.model import ModelBuilder
from nedo.nn import build_optimizer, fused_backend
from nedo.nn.fused import FusedMultigridOptimizer, FusedOptimizer
from nedo.nn.multigrid import (
    MultigridMeshGraph,
    MultigridOptimizer,
    ScaleBackward,
    join_multigrid_graphs,
    packed_multigrid_node_features,
)
from nedo.nn.network import LearnedOptimizer, MeshGraph, NormalizePackedBackward
from nedo.solver.solver import Solver
from nedo.state import Control, History, State
from nedo.train.batch import EpisodeCache, TrainingBatch, _TotalEnergyNormalized, cache_episode_trajectory
from nedo.train.config import TrainConfig, load_train_config
from nedo.train.unroll import UnrolledTrainingBatch

_ROOT = Path(__file__).resolve().parent.parent


def _grid_mesh(n_side: int, device: torch.device):
    """Create a square triangulated cloth grid and its directed graph edges with self-loops."""
    ys, xs = torch.meshgrid(
        torch.linspace(0.0, 1.0, n_side, device=device),
        torch.linspace(0.0, 1.0, n_side, device=device),
        indexing="ij",
    )
    rest = torch.stack((xs, ys, torch.zeros_like(xs)), dim=-1).reshape(-1, 3)
    idx = torch.arange(n_side * n_side, device=device).reshape(n_side, n_side)
    v00, v01 = idx[:-1, :-1].reshape(-1), idx[:-1, 1:].reshape(-1)
    v10, v11 = idx[1:, :-1].reshape(-1), idx[1:, 1:].reshape(-1)
    faces = torch.cat((torch.stack((v00, v10, v11), dim=1), torch.stack((v00, v11, v01), dim=1)), dim=0)
    undir = torch.cat((
        torch.stack((idx[:-1, :].reshape(-1), idx[1:, :].reshape(-1)), dim=1),
        torch.stack((idx[:, :-1].reshape(-1), idx[:, 1:].reshape(-1)), dim=1),
        torch.stack((v00, v11), dim=1),
    ), dim=0)
    loops = torch.arange(len(rest), device=device).expand(2, -1)
    edges = torch.cat((undir.T, undir.T.flip(0), loops), dim=1)
    return rest, faces, edges


def _multigrid_network(device: torch.device, seed: int = 0) -> MultigridOptimizer:
    torch.manual_seed(seed)
    net = build_optimizer(multigrid=True).to(device)
    with torch.no_grad():
        for head in (net.direction_head[-1], net.scale_head[-1]):
            head.weight.normal_(std=0.05)
    return net


@unittest.skipUnless(torch.cuda.is_available(), "NeDO requires a CUDA GPU")
class TestMultigridCoarsening(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = torch.device("cuda:0")

    def test_coarsening_determinism_and_preservation(self):
        _, _, e1 = _grid_mesh(20, self.device)
        g1a = MultigridMeshGraph.build(e1, 400)
        g1b = MultigridMeshGraph.build(e1, 400)

        self.assertIsInstance(g1a, MeshGraph)
        self.assertIsNotNone(g1a.coarse)
        self.assertTrue(torch.equal(g1a.fine_to_coarse, g1b.fine_to_coarse))
        self.assertTrue(torch.equal(g1a.coarse.neighbors, g1b.coarse.neighbors))
        self.assertTrue(torch.equal(g1a.restrict_members, g1b.restrict_members))

        n_coarse = len(g1a.coarse.row_ptr) - 1
        self.assertGreater(n_coarse, 0)
        self.assertLess(n_coarse, 400)
        self.assertEqual(int(g1a.fine_to_coarse.min()), 0)
        self.assertEqual(int(g1a.fine_to_coarse.max()), n_coarse - 1)

        ones = torch.ones(400, 7, device=self.device)
        c_ones = g1a.restrict(ones)
        self.assertLess((c_ones - 1.0).abs().max().item(), 1e-6)
        self.assertLess((g1a.prolongate(c_ones) - 1.0).abs().max().item(), 1e-6)

        single_edge = torch.zeros((2, 1), dtype=torch.int64, device=self.device)
        self.assertIsNone(MultigridMeshGraph.build(single_edge, 1).coarse)

    def test_join_multigrid_graphs(self):
        _, _, e1 = _grid_mesh(20, self.device)
        _, _, e2 = _grid_mesh(14, self.device)
        g1 = MultigridMeshGraph.build(e1, 400)
        g2 = MultigridMeshGraph.build(e2, 196)
        joined = join_multigrid_graphs([g1, g2])

        x1 = torch.randn(400, 12, device=self.device)
        x2 = torch.randn(196, 12, device=self.device)
        xj = torch.cat((x1, x2), dim=0)
        self.assertLess(
            (joined.neighbor_mean(xj) - torch.cat((g1.neighbor_mean(x1), g2.neighbor_mean(x2)))).abs().max().item(),
            1e-6,
        )
        r1, r2 = g1.restrict(x1), g2.restrict(x2)
        rj = joined.restrict(xj)
        self.assertLess((rj - torch.cat((r1, r2))).abs().max().item(), 1e-6)
        self.assertLess(
            (joined.prolongate(rj) - torch.cat((g1.prolongate(r1), g2.prolongate(r2)))).abs().max().item(),
            1e-6,
        )

        f1, f2 = MeshGraph.build(e1, 400), MeshGraph.build(e2, 196)
        fj = join_multigrid_graphs([f1, f2])
        self.assertIs(type(fj), MeshGraph)
        self.assertLess(
            (fj.neighbor_mean(xj) - torch.cat((f1.neighbor_mean(x1), f2.neighbor_mean(x2)))).abs().max().item(),
            1e-6,
        )
        with self.assertRaises(ValueError):
            join_multigrid_graphs([f1, g2])


@unittest.skipUnless(torch.cuda.is_available(), "NeDO requires a CUDA GPU")
class TestMultigridOptimizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = torch.device("cuda:0")

    def test_default_off_factory_and_checkpoint_schema(self):
        self.assertFalse(NetworkConfig().multigrid)
        self.assertFalse(load_config(_ROOT / "configs" / "default.yaml").network.multigrid)

        net = build_optimizer().to(self.device).eval()
        mg = build_optimizer(multigrid=True).to(self.device).eval()
        self.assertIs(type(net), LearnedOptimizer)
        self.assertIs(type(mg), MultigridOptimizer)
        self.assertIs(fused_backend(net), FusedOptimizer)
        self.assertFalse(FusedOptimizer.supports(mg))

        # Default inference_weights strips multigrid=False so legacy LearnedOptimizer(**cfg) stays compatible.
        default_payload = {
            "network": net.state_dict(),
            "config": {"network": {"width": 96, "depth": 1, "initial_scale": 1e-4, "multigrid": False}},
        }
        w_default = inference_weights(default_payload)
        self.assertNotIn("multigrid", w_default["config"]["network"])
        reloaded = LearnedOptimizer(**w_default["config"]["network"]).to(self.device).eval()
        reloaded.load_state_dict(w_default["network"])

        mg_payload = {
            "network": mg.state_dict(),
            "config": {"network": {"width": 96, "depth": 1, "initial_scale": 1e-4, "multigrid": True}},
        }
        w_mg = inference_weights(mg_payload)
        self.assertTrue(w_mg["config"]["network"]["multigrid"])
        reloaded_mg = build_optimizer(**w_mg["config"]["network"]).to(self.device).eval()
        reloaded_mg.load_state_dict(w_mg["network"])
        self.assertIs(type(reloaded_mg), MultigridOptimizer)

    def test_forward_vs_forward_packed_multimesh(self):
        _, _, e1 = _grid_mesh(16, self.device)
        _, _, e2 = _grid_mesh(12, self.device)
        n1, n2 = 256, 144
        g1, g2 = MultigridMeshGraph.build(e1, n1), MultigridMeshGraph.build(e2, n2)
        gj = join_multigrid_graphs([g1, g2])
        net = _multigrid_network(self.device, seed=2).eval()

        pin1 = torch.zeros(n1, dtype=torch.bool, device=self.device)
        pin1[:16] = True
        pin2 = torch.zeros(n2, dtype=torch.bool, device=self.device)
        pin2[:12] = True
        grad1 = torch.randn(1, n1, 3, device=self.device)
        grad2 = torch.randn(1, n2, 3, device=self.device)
        h1, h2 = net.initial_history(grad1), net.initial_history(grad2)

        lengths = torch.tensor([n1, n2], dtype=torch.int64, device=self.device)
        node_ids = torch.repeat_interleave(torch.arange(2, device=self.device), lengths)
        pin_j = torch.cat((pin1, pin2))
        hp = History(
            torch.zeros(n1 + n2, 3, device=self.device),
            torch.zeros(n1 + n2, 3, device=self.device),
            torch.full((2, 1, 3), math.log(net.initial_scale), device=self.device),
            torch.zeros(n1 + n2, net.latent_dim, device=self.device),
        )

        with torch.no_grad():
            for _ in range(3):
                u1, h1 = net(gradient=grad1, history=h1, pinned=pin1, graph=g1)
                u2, h2 = net(gradient=grad2, history=h2, pinned=pin2, graph=g2)
                feats, raw_j = packed_multigrid_node_features(
                    gradient=torch.cat((grad1[0], grad2[0]), dim=0),
                    history=hp, pinned=pin_j, lengths=lengths, node_ids=node_ids, graph=gj,
                )
                uj, ls_j, lat_j = net.forward_packed(
                    feats, gj, hp.log_scale, lengths, node_ids, previous_latent=hp.latent, pinned=pin_j,
                )
                hp = History(raw_j, uj, ls_j, lat_j)

                self.assertLess((uj - torch.cat((u1[0], u2[0]), dim=0)).abs().max().item(), 1e-5)
                self.assertLess((ls_j - torch.cat((h1.log_scale, h2.log_scale), dim=0)).abs().max().item(), 1e-5)
                self.assertLess((lat_j - torch.cat((h1.latent[0], h2.latent[0]), dim=0)).abs().max().item(), 1e-5)
                self.assertEqual(h1.latent[0, pin1].abs().max().item(), 0.0)
                grad1 = grad1 * 0.7 + 0.2 * torch.randn_like(grad1)
                grad2 = grad2 * 0.7 + 0.2 * torch.randn_like(grad2)

    def test_numerical_stability_extreme_and_zero_drop_gradients(self):
        _, _, edges = _grid_mesh(16, self.device)
        n = 256
        g = MultigridMeshGraph.build(edges, n)
        net = _multigrid_network(self.device, seed=6).eval()
        pinned = torch.zeros(n, dtype=torch.bool, device=self.device)
        pinned[:16] = True

        cases = [(0.0, 0.0), (1e-30, 5e-31), (1e-18, 5e-19), (1e-14, 5e-15), (1e20, 5e19), (10.0, 0.0), (1e20, 0.0)]
        for s1, s2 in cases:
            h = net.initial_history(torch.zeros(1, n, 3, device=self.device))
            base = torch.randn(1, n, 3, device=self.device)
            with torch.no_grad():
                u1, h = net(gradient=base * s1, history=h, pinned=pinned, graph=g)
                u2, h2 = net(gradient=base * s2, history=h, pinned=pinned, graph=g)
            self.assertTrue(torch.isfinite(u1).all(), f"non-finite step-1 update for ({s1}, {s2})")
            self.assertTrue(torch.isfinite(u2).all(), f"non-finite step-2 update for ({s1}, {s2})")
            self.assertTrue(torch.isfinite(h2.log_scale).all(), f"non-finite log_scale for ({s1}, {s2})")
            self.assertTrue(torch.isfinite(h2.latent).all(), f"non-finite latent for ({s1}, {s2})")
            self.assertEqual(h2.latent[0, pinned].abs().max().item(), 0.0)

    def test_official_checkpoints_load_as_legacy(self):
        for filename in ("2026-12-05.pt", "2026-12-08.pt"):
            path = _ROOT / "checkpoints" / filename
            if not path.exists():
                continue
            weights = inference_weights(load_checkpoint(path))
            net = build_optimizer(**weights["config"]["network"]).to(self.device).eval()
            net.load_state_dict(weights["network"])
            self.assertIs(type(net), LearnedOptimizer)
            self.assertIs(fused_backend(net), FusedOptimizer)


@unittest.skipUnless(torch.cuda.is_available(), "NeDO requires a CUDA GPU")
class TestShortUnrollTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = torch.device("cuda:0")

    def _make_episode(self, n_side: int, net, *, iterations: int = 12):
        from dataclasses import dataclass, field

        @dataclass
        class _DummyEpisode:
            solver: Solver
            state: State
            control: Control
            cloth_contact: bool = False
            _cache: EpisodeCache = field(default_factory=EpisodeCache)

        rest, faces, _ = _grid_mesh(n_side, self.device)
        pinned = torch.zeros(len(rest), dtype=torch.bool, device=self.device)
        pinned[:n_side] = True
        model = ModelBuilder(rest, faces, pinned=pinned).build(
            Material(),
            PhysicsConfig(dt=1 / 60, cloth_contact_stiffness=0.0, body_contact_stiffness=0.0),
        )
        empty_body = torch.empty(0, 3, dtype=torch.int32, device=self.device)
        empty_pos = torch.empty(0, 3, device=self.device)
        solver = Solver(
            model, net, empty_body,
            config=SolverConfig(iterations=iterations, cuda_graph=False, dat=False),
        )
        state = State(rest.clone(), torch.zeros_like(rest))
        control = Control(empty_pos, empty_pos, rest[pinned].clone())
        solver.prepare(state, control)
        ep = _DummyEpisode(solver, state, control)
        cache_episode_trajectory(ep)
        return ep

    def test_train_config_validation_and_legacy_training_batch(self):
        self.assertEqual(TrainConfig().unroll_steps, 1)
        with self.assertRaises(ValueError):
            TrainConfig(unroll_steps=0)
        with self.assertRaises(ValueError):
            TrainConfig(unroll_weight_mode="invalid")

        train_yaml = load_train_config(_ROOT / "configs" / "train" / "cloth.yaml")
        self.assertFalse(train_yaml.network.multigrid)
        self.assertEqual(train_yaml.train.unroll_steps, 1)

        mg_yaml = load_train_config(_ROOT / "configs" / "train" / "multigrid.yaml")
        self.assertTrue(mg_yaml.network.multigrid)
        self.assertEqual(mg_yaml.train.unroll_steps, 4)
        self.assertEqual(mg_yaml.train.unroll_weight_mode, "linear")

        torch.manual_seed(7)
        net = LearnedOptimizer().to(self.device).train()
        with torch.no_grad():
            net.direction_head[-1].weight.normal_(std=0.02)
            net.scale_head[-1].weight.normal_(std=0.02)

        ep_bucket = self._make_episode(16, net)
        ep_eager = self._make_episode(16, net)

        net.zero_grad(set_to_none=True)
        res_ref = ep_eager.solver.iterate(
            ep_eager.state, ep_eager.control, body_stiffness=0.0, cloth_stiffness=0.0, compute_energy=True,
        )
        res_ref.energy.backward()
        ref_grads = [p.grad.clone() for p in net.parameters() if p.requires_grad]

        batch = TrainingBatch(net)
        completed, losses, finite = batch.iterate_and_backward(
            [ep_bucket], [0], body_stiffness=0.0, cloth_stiffness=0.0,
        )
        self.assertTrue(finite)
        self.assertEqual(len(completed), 1)
        self.assertTrue(len(batch._buckets) > 0, "Legacy TrainingBatch must still use _StaticGraphBucket")
        self.assertLess(
            (losses[0] - res_ref.energy.detach()).abs().item() / res_ref.energy.detach().abs().clamp_min(1.0).item(),
            1e-4,
        )
        for g_ref, p in zip(ref_grads, (p for p in net.parameters() if p.requires_grad)):
            rel = (p.grad - g_ref).norm() / g_ref.norm().clamp_min(1e-6)
            self.assertLess(rel.item(), 1e-3)

    def test_scale_backward_and_pinned_normalized_energy(self):
        n = 64
        lengths = torch.tensor([n], dtype=torch.int64, device=self.device)
        node_ids = torch.zeros(n, dtype=torch.int64, device=self.device)
        x0 = torch.randn(n, 3, device=self.device, requires_grad=True)
        x1 = x0.detach().clone().requires_grad_(True)
        upstream = torch.randn(n, 3, device=self.device)

        NormalizePackedBackward.apply(ScaleBackward.apply(x0, x0.new_tensor(1.0 / 3.0)), lengths, node_ids).backward(upstream)
        NormalizePackedBackward.apply(ScaleBackward.apply(x1, x1.new_tensor(2.0 / 3.0)), lengths, node_ids).backward(upstream)
        self.assertAlmostEqual((x1.grad.norm() / x0.grad.norm()).item(), 2.0, places=5)

        pinned = torch.zeros(n, dtype=torch.bool, device=self.device)
        pinned[:4] = True
        cand = torch.zeros(n, 3, device=self.device, requires_grad=True)
        grad = torch.randn(n, 3, device=self.device)
        grad[pinned] = 1e8
        _TotalEnergyNormalized.apply(
            cand, torch.ones(1, device=self.device), grad, node_ids, lengths, (len(cand),), "l2", 1.0, None, None, pinned,
        ).sum().backward()
        self.assertEqual(cand.grad[pinned].abs().max().item(), 0.0)
        self.assertAlmostEqual(cand.grad[~pinned].norm().item(), 1.0, places=5)

    def test_unrolled_training_batch_multigrid_and_base(self):
        # Multigrid 3-step BPTT exercises coarse/post/latent gradient flow and StepResult.steps.
        mg = _multigrid_network(self.device, seed=8).train()
        ep1 = self._make_episode(16, mg, iterations=12)
        ep2 = self._make_episode(12, mg, iterations=12)
        batch = UnrolledTrainingBatch(mg, unroll_steps=3, unroll_weight_mode="linear")
        completed, losses, finite = batch.iterate_and_backward(
            [ep1, ep2], [0, 1], body_stiffness=0.0, cloth_stiffness=0.0,
        )
        self.assertTrue(finite)
        self.assertEqual(len(completed), 2)
        self.assertTrue(torch.isfinite(losses).all())
        for _, res in completed:
            self.assertEqual(res.steps, 3)
            self.assertIsNotNone(res.history.latent)
            self.assertTrue(torch.isfinite(res.history.latent).all())
        for name in ("input_encoder", "coarse_block", "prolong_proj", "post_block",
                     "direction_head", "scale_head", "latent_head"):
            norms = [p.grad.norm().item() for p in getattr(mg, name).parameters() if p.grad is not None]
            self.assertTrue(norms and all(math.isfinite(v) for v in norms), f"bad grad in {name}")
            self.assertGreater(max(norms), 0.0, f"zero grad in {name}")
        ep1.solver.accept(ep1.state, completed[0][1])
        self.assertEqual(ep1.state.iteration, 3)

        # Base LearnedOptimizer with unroll_steps > 1 also runs cleanly through UnrolledTrainingBatch.
        torch.manual_seed(11)
        base = LearnedOptimizer().to(self.device).train()
        with torch.no_grad():
            base.direction_head[-1].weight.normal_(std=0.02)
            base.scale_head[-1].weight.normal_(std=0.02)
        ep_base = self._make_episode(12, base, iterations=12)
        base_batch = UnrolledTrainingBatch(base, unroll_steps=3, unroll_weight_mode="linear")
        completed_b, losses_b, finite_b = base_batch.iterate_and_backward(
            [ep_base], [0], body_stiffness=0.0, cloth_stiffness=0.0,
        )
        self.assertTrue(finite_b)
        self.assertEqual(completed_b[0][1].steps, 3)
        self.assertIsNone(completed_b[0][1].history.latent)
        self.assertTrue(torch.isfinite(losses_b).all())


@unittest.skipUnless(torch.cuda.is_available(), "NeDO requires a CUDA GPU")
class TestFusedMultigridInference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = torch.device("cuda:0")

    def test_fused_multigrid_equivalence_and_cuda_graph(self):
        net = _multigrid_network(self.device, seed=4).eval()
        # Exercise both block=32 (V < 12000) and block=64 (V >= 12000).
        for n_side in (24, 112):
            _, _, edges = _grid_mesh(n_side, self.device)
            n = n_side * n_side
            g = MultigridMeshGraph.build(edges, n)
            self.assertIs(fused_backend(net, g), FusedMultigridOptimizer)

            fused = FusedMultigridOptimizer(net, g, n)
            pinned = torch.zeros(n, dtype=torch.bool, device=self.device)
            pinned[:n_side] = True
            torch.manual_seed(10 + n_side)
            h_ref = net.initial_history(torch.zeros(1, n, 3, device=self.device))
            h_fus = net.initial_history(torch.zeros(1, n, 3, device=self.device))

            with torch.no_grad():
                for step in range(6):
                    grad = torch.randn(1, n, 3, device=self.device) * (0.5 ** step + 0.1)
                    u_ref, h_ref = net(gradient=grad, history=h_ref, pinned=pinned, graph=g)
                    u_fus, h_fus = fused(gradient=grad, history=h_fus, pinned=pinned, graph=g)
                    rel = (u_fus - u_ref).norm() / u_ref.norm().clamp_min(1e-12)
                    self.assertLess(rel.item(), 1.5e-2, f"V={n} step={step} rel={rel.item()}")
                    self.assertLess((h_fus.log_scale - h_ref.log_scale).abs().max().item(), 2e-3)
                    self.assertLess((h_fus.latent - h_ref.latent).abs().max().item(), 1.5e-2)
                    self.assertEqual(h_fus.latent[0, pinned].abs().max().item(), 0.0)

        # Verify CUDA Graph capture & replay on FusedMultigridOptimizer.
        _, _, edges = _grid_mesh(24, self.device)
        n = 576
        g = MultigridMeshGraph.build(edges, n)
        fused = FusedMultigridOptimizer(net, g, n)
        pinned = torch.zeros(n, dtype=torch.bool, device=self.device)
        pinned[:24] = True
        grad_buf = torch.randn(1, n, 3, device=self.device)
        h_buf = net.initial_history(grad_buf)
        with torch.no_grad():
            fused(gradient=grad_buf, history=h_buf, pinned=pinned, graph=g)
            torch.cuda.synchronize()
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg):
                u_cg, h_cg = fused(gradient=grad_buf, history=h_buf, pinned=pinned, graph=g)
            for _ in range(3):
                grad_buf.copy_(torch.randn_like(grad_buf))
                cg.replay()
                u_eager, h_eager = fused(gradient=grad_buf, history=h_buf, pinned=pinned, graph=g)
                self.assertLess((u_cg - u_eager).abs().max().item(), 1e-6)
                self.assertLess((h_cg.latent - h_eager.latent).abs().max().item(), 1e-6)

    def test_fused_multigrid_extreme_and_zero_drop_stability(self):
        _, _, edges = _grid_mesh(16, self.device)
        n = 256
        g = MultigridMeshGraph.build(edges, n)
        net = _multigrid_network(self.device, seed=9).eval()
        fused = FusedMultigridOptimizer(net, g, n)
        pinned = torch.zeros(n, dtype=torch.bool, device=self.device)
        pinned[:16] = True

        cases = [(0.0, 0.0), (1e-30, 5e-31), (1e-18, 5e-19), (1e-14, 5e-15), (1e20, 5e19), (10.0, 0.0), (1e20, 0.0)]
        for s1, s2 in cases:
            h_ref = net.initial_history(torch.zeros(1, n, 3, device=self.device))
            h_fus = net.initial_history(torch.zeros(1, n, 3, device=self.device))
            base = torch.randn(1, n, 3, device=self.device)
            with torch.no_grad():
                u_ref, h_ref = net(gradient=base * s1, history=h_ref, pinned=pinned, graph=g)
                u_fus, h_fus = fused(gradient=base * s1, history=h_fus, pinned=pinned, graph=g)
                u_ref2, h_ref2 = net(gradient=base * s2, history=h_ref, pinned=pinned, graph=g)
                u_fus2, h_fus2 = fused(gradient=base * s2, history=h_fus, pinned=pinned, graph=g)
            self.assertTrue(torch.isfinite(u_fus).all(), f"non-finite fused step-1 for ({s1}, {s2})")
            self.assertTrue(torch.isfinite(u_fus2).all(), f"non-finite fused step-2 for ({s1}, {s2})")
            self.assertTrue(torch.isfinite(h_fus2.latent).all(), f"non-finite fused latent for ({s1}, {s2})")
            rel = (u_fus2 - u_ref2).norm() / u_ref2.norm().clamp_min(1e-12)
            self.assertLess(rel.item(), 2e-2, f"fused vs eager mismatch for ({s1}, {s2}): rel={rel.item()}")

    def test_solver_cuda_graph_resident_integration(self):
        rest, faces, _ = _grid_mesh(16, self.device)
        pinned = torch.zeros(len(rest), dtype=torch.bool, device=self.device)
        pinned[:16] = True
        model = ModelBuilder(rest, faces, pinned=pinned).build(
            Material(),
            PhysicsConfig(dt=1 / 60, cloth_contact_stiffness=0.0, body_contact_stiffness=0.0),
        )
        net = _multigrid_network(self.device, seed=5).eval()
        empty_body = torch.empty(0, 3, dtype=torch.int32, device=self.device)
        empty_pos = torch.empty(0, 3, device=self.device)
        controls = [Control(empty_pos, empty_pos, rest[pinned].clone()) for _ in range(4)]

        solver_cg = Solver(
            model, net, empty_body,
            config=SolverConfig(iterations=5, cuda_graph=True, dat=False, reuse_contacts=True),
        )
        solver_eager = Solver(
            model, net, empty_body,
            config=SolverConfig(iterations=5, cuda_graph=False, dat=False, reuse_contacts=False),
        )
        self.assertIsInstance(solver_cg.inference_network(), FusedMultigridOptimizer)

        s_cg = State(rest.clone(), torch.zeros_like(rest))
        s_eg = State(rest.clone(), torch.zeros_like(rest))
        solver_cg.step_many(s_cg, controls, compute_last_energy=True)
        for ctrl in controls:
            solver_eager.step(s_eg, ctrl, compute_energy=False)

        self.assertTrue(torch.isfinite(s_cg.positions).all())
        self.assertIsNotNone(s_cg.history.latent)
        self.assertGreater(s_cg.history.latent.abs().max().item(), 0.0)
        self.assertLess((s_cg.positions - s_eg.positions).abs().max().item(), 1e-4)

    def test_legacy_checkpoint_solver_inference_regression(self):
        rest, faces, _ = _grid_mesh(16, self.device)
        pinned = torch.zeros(len(rest), dtype=torch.bool, device=self.device)
        pinned[:16] = True
        model = ModelBuilder(rest, faces, pinned=pinned).build(
            Material(),
            PhysicsConfig(dt=1 / 300, cloth_contact_stiffness=0.0, body_contact_stiffness=0.0),
        )
        empty_body = torch.empty(0, 3, dtype=torch.int32, device=self.device)
        empty_pos = torch.empty(0, 3, device=self.device)
        controls = [Control(empty_pos, empty_pos, rest[pinned].clone()) for _ in range(4)]

        for filename in ("2026-12-05.pt", "2026-12-08.pt"):
            path = _ROOT / "checkpoints" / filename
            if not path.exists():
                continue
            weights = inference_weights(load_checkpoint(path))
            net = build_optimizer(**weights["config"]["network"]).to(self.device).eval()
            net.load_state_dict(weights["network"])
            solver_cg = Solver(
                model, net, empty_body,
                config=SolverConfig(iterations=5, cuda_graph=True, dat=False, reuse_contacts=True),
            )
            solver_eager = Solver(
                model, net, empty_body,
                config=SolverConfig(iterations=5, cuda_graph=False, dat=False, reuse_contacts=False),
            )
            self.assertIsInstance(solver_cg.inference_network(), FusedOptimizer)
            self.assertFalse(FusedMultigridOptimizer.supports(net, solver_cg.graph))

            s_cg = State(rest.clone(), torch.zeros_like(rest))
            s_eg = State(rest.clone(), torch.zeros_like(rest))
            solver_cg.step_many(s_cg, controls, compute_last_energy=True)
            for ctrl in controls:
                solver_eager.step(s_eg, ctrl, compute_energy=False)
            self.assertIsNone(s_cg.history.latent)
            self.assertTrue(torch.isfinite(s_cg.positions).all())
            self.assertLess((s_cg.positions - s_eg.positions).abs().max().item(), 1e-4)


if __name__ == "__main__":
    unittest.main()
