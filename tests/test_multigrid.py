"""Unit tests for Multigrid LearnedOptimizer, FusedMultigridOptimizer, and CUDA Graph integration."""
import math
import unittest

import torch

from nedo.config import Material, NetworkConfig, PhysicsConfig, SolverConfig
from nedo.model import ModelBuilder
from nedo.nn.fused import FusedOptimizer
from nedo.nn.fused_multigrid import FusedMultigridOptimizer
from nedo.nn.network import (
    LearnedOptimizer,
    MeshGraph,
    forward_packed,
    packed_node_features,
)
from nedo.solver.solver import Solver
from nedo.state import Control, State
from nedo.train.batch import join_graphs


def _grid_mesh(n_side: int, device: torch.device):
    """Create a square triangulated cloth grid and its directed graph edges with self-loops."""
    ys, xs = torch.meshgrid(
        torch.linspace(0.0, 1.0, n_side, device=device),
        torch.linspace(0.0, 1.0, n_side, device=device),
        indexing="ij",
    )
    rest = torch.stack((xs, ys, torch.zeros_like(xs)), dim=-1).reshape(-1, 3)
    idx = torch.arange(n_side * n_side, device=device).reshape(n_side, n_side)
    v00 = idx[:-1, :-1].reshape(-1)
    v01 = idx[:-1, 1:].reshape(-1)
    v10 = idx[1:, :-1].reshape(-1)
    v11 = idx[1:, 1:].reshape(-1)
    faces = torch.cat((
        torch.stack((v00, v10, v11), dim=1),
        torch.stack((v00, v11, v01), dim=1),
    ), dim=0)
    undir = torch.cat((
        torch.stack((idx[:-1, :].reshape(-1), idx[1:, :].reshape(-1)), dim=1),
        torch.stack((idx[:, :-1].reshape(-1), idx[:, 1:].reshape(-1)), dim=1),
        torch.stack((v00, v11), dim=1),
    ), dim=0)
    loops = torch.arange(len(rest), device=device).expand(2, -1)
    edges = torch.cat((undir.T, undir.T.flip(0), loops), dim=1)
    return rest, faces, edges


def _multigrid_network(device: torch.device, seed: int = 0) -> LearnedOptimizer:
    torch.manual_seed(seed)
    net = LearnedOptimizer(
        width=96,
        depth=1,
        initial_scale=1e-4,
        multigrid=True,
        coarse_depth=2,
        coarse_levels=2,
        post_smooth=True,
        per_vertex_scale=True,
        local_features=True,
        latent_dim=16,
        max_log_scale=0.0,
    ).to(device)
    # Give output heads non-zero weights so equivalence tests exercise every branch.
    with torch.no_grad():
        for head in (net.direction_head[-1], net.scale_head[-1]):
            head.weight.normal_(std=0.05)
    return net


@unittest.skipUnless(torch.cuda.is_available(), "NeDO requires a CUDA GPU")
class TestMultigridOptimizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = torch.device("cuda:0")

    def test_legacy_compatibility(self):
        rest, _, edges = _grid_mesh(16, self.device)
        n = len(rest)
        g = MeshGraph.build(edges, n, multigrid=False)
        torch.manual_seed(1)
        net = LearnedOptimizer().to(self.device).eval()
        with torch.no_grad():
            net.direction_head[-1].weight.normal_(std=0.05)
            net.scale_head[-1].weight.normal_(std=0.05)

        self.assertTrue(FusedOptimizer.supports(net))
        self.assertFalse(FusedMultigridOptimizer.supports(net, g))

        pinned = torch.zeros(n, dtype=torch.bool, device=self.device)
        pinned[:16] = True
        grad = torch.randn(1, n, 3, device=self.device)
        h = net.initial_history(grad)
        self.assertIsNone(h.latent)
        self.assertEqual(tuple(h.log_scale.shape), (1, 1, 3))

        fused = FusedOptimizer(net, g, n)
        with torch.no_grad():
            u_ref, h_ref = net(gradient=grad, history=h, pinned=pinned, graph=g)
            u_fus, h_fus = fused(gradient=grad, history=h, pinned=pinned, graph=g)
        rel = (u_fus - u_ref).norm() / u_ref.norm().clamp_min(1e-12)
        self.assertLess(rel.item(), 1e-2)
        self.assertLess((h_fus.log_scale - h_ref.log_scale).abs().max().item(), 2e-3)

    def test_multigrid_coarsening_and_join_graphs(self):
        _, _, e1 = _grid_mesh(20, self.device)
        _, _, e2 = _grid_mesh(14, self.device)
        g1a = MeshGraph.build(e1, 400, multigrid=True, coarse_levels=2)
        g1b = MeshGraph.build(e1, 400, multigrid=True, coarse_levels=2)
        g2 = MeshGraph.build(e2, 196, multigrid=True, coarse_levels=2)

        # Determinism
        self.assertTrue(torch.equal(g1a.fine_to_coarse, g1b.fine_to_coarse))
        self.assertTrue(torch.equal(g1a.coarse.neighbors, g1b.coarse.neighbors))
        self.assertTrue(torch.equal(g1a.restrict_members, g1b.restrict_members))

        # Constant-field preservation through restrict -> prolongate
        ones = torch.ones(400, 7, device=self.device)
        c_ones = g1a.restrict(ones)
        self.assertLess((c_ones - 1.0).abs().max().item(), 1e-6)
        self.assertLess((g1a.prolongate(c_ones) - 1.0).abs().max().item(), 1e-6)

        # Packed join_graphs equivalence
        joined = join_graphs([g1a, g2])
        x1 = torch.randn(400, 12, device=self.device)
        x2 = torch.randn(196, 12, device=self.device)
        xj = torch.cat((x1, x2), dim=0)
        self.assertLess((joined.neighbor_mean(xj) - torch.cat((g1a.neighbor_mean(x1), g2.neighbor_mean(x2)))).abs().max().item(), 1e-6)
        r1, r2 = g1a.restrict(x1), g2.restrict(x2)
        rj = joined.restrict(xj)
        self.assertLess((rj - torch.cat((r1, r2))).abs().max().item(), 1e-6)
        self.assertLess((joined.prolongate(rj) - torch.cat((g1a.prolongate(r1), g2.prolongate(r2)))).abs().max().item(), 1e-6)

    def test_forward_vs_forward_packed_multimesh(self):
        _, _, e1 = _grid_mesh(16, self.device)
        _, _, e2 = _grid_mesh(12, self.device)
        n1, n2 = 256, 144
        g1 = MeshGraph.build(e1, n1, multigrid=True, coarse_levels=2)
        g2 = MeshGraph.build(e2, n2, multigrid=True, coarse_levels=2)
        gj = join_graphs([g1, g2])
        net = _multigrid_network(self.device, seed=2).eval()

        pin1 = torch.zeros(n1, dtype=torch.bool, device=self.device)
        pin1[:16] = True
        pin2 = torch.zeros(n2, dtype=torch.bool, device=self.device)
        pin2[:12] = True
        grad1 = torch.randn(1, n1, 3, device=self.device)
        grad2 = torch.randn(1, n2, 3, device=self.device)
        h1 = net.initial_history(grad1)
        h2 = net.initial_history(grad2)

        lengths = torch.tensor([n1, n2], dtype=torch.int64, device=self.device)
        node_ids = torch.repeat_interleave(torch.arange(2, device=self.device), lengths)
        pin_j = torch.cat((pin1, pin2))

        hp = type(h1)(
            torch.zeros(n1 + n2, 3, device=self.device),
            torch.zeros(n1 + n2, 3, device=self.device),
            torch.full((2, 1, 3), math.log(net.initial_scale), device=self.device),
            torch.zeros(n1 + n2, net.latent_dim, device=self.device),
        )

        with torch.no_grad():
            for _ in range(3):
                u1, h1 = net(gradient=grad1, history=h1, pinned=pin1, graph=g1)
                u2, h2 = net(gradient=grad2, history=h2, pinned=pin2, graph=g2)

                g_j = torch.cat((grad1[0], grad2[0]), dim=0)
                feats, raw_j = packed_node_features(
                    gradient=g_j, history=hp, pinned=pin_j, lengths=lengths, node_ids=node_ids,
                    graph=gj, local_features=True,
                )
                uj, ls_j, lat_j = forward_packed(
                    net, feats, gj, hp.log_scale, lengths, node_ids,
                    previous_latent=hp.latent, pinned=pin_j,
                )
                hp = type(h1)(raw_j, uj, ls_j, lat_j)

                u_ref = torch.cat((u1[0], u2[0]), dim=0)
                ls_ref = torch.cat((h1.log_scale, h2.log_scale), dim=0)
                lat_ref = torch.cat((h1.latent[0], h2.latent[0]), dim=0)
                self.assertLess((uj - u_ref).abs().max().item(), 1e-5)
                self.assertLess((ls_j - ls_ref).abs().max().item(), 1e-5)
                self.assertLess((lat_j - lat_ref).abs().max().item(), 1e-5)
                self.assertEqual(h1.latent[0, pin1].abs().max().item(), 0.0)
                grad1 = grad1 * 0.7 + 0.2 * torch.randn_like(grad1)
                grad2 = grad2 * 0.7 + 0.2 * torch.randn_like(grad2)

    def test_unroll_bptt_gradient_flow(self):
        _, _, edges = _grid_mesh(16, self.device)
        n = 256
        g = MeshGraph.build(edges, n, multigrid=True, coarse_levels=2)
        net = _multigrid_network(self.device, seed=3).train()
        pinned = torch.zeros(n, dtype=torch.bool, device=self.device)
        pinned[:16] = True
        lengths = torch.tensor([n], dtype=torch.int64, device=self.device)
        node_ids = torch.zeros(n, dtype=torch.int64, device=self.device)

        h = net.initial_history(torch.zeros(1, n, 3, device=self.device))
        last_g = h.last_gradient[0]
        last_u = h.last_update[0]
        ls = h.log_scale
        lat = h.latent[0]
        x = torch.randn(n, 3, device=self.device)
        loss = torch.zeros((), device=self.device)
        for k in range(3):
            grad = x.detach()
            feats, raw_g = packed_node_features(
                gradient=grad,
                history=type(h)(last_g, last_u, ls, lat),
                pinned=pinned,
                lengths=lengths,
                node_ids=node_ids,
                graph=g,
                local_features=True,
            )
            upd, ls, lat = forward_packed(
                net, feats, g, ls, lengths, node_ids,
                previous_latent=lat, pinned=pinned,
                grad_scale=x.new_tensor((k + 1) / 6.0),
            )
            x_next = x.detach() + upd.masked_fill(pinned[:, None], 0.0)
            loss = loss + 0.5 * x_next.square().sum() * ((k + 1) / 6.0)
            x = x_next
            last_g = raw_g.detach()
            last_u = upd.detach()
        loss.backward()

        self.assertEqual(sum(p.numel() for p in net.parameters()), 232_361)
        for name in ("input_encoder", "coarse_block", "prolong_proj", "post_block",
                     "direction_head", "scale_head", "latent_head"):
            mod = getattr(net, name)
            norms = [p.grad.norm().item() for p in mod.parameters() if p.grad is not None]
            self.assertTrue(norms and all(math.isfinite(v) for v in norms), f"bad grad in {name}")
            self.assertGreater(max(norms), 0.0, f"zero grad in {name}")

    def test_fused_multigrid_equivalence_and_cuda_graph(self):
        net = _multigrid_network(self.device, seed=4).eval()
        # Test both block=32 (V < 12000) and block=64 (V >= 12000)
        for n_side in (24, 112):
            _, _, edges = _grid_mesh(n_side, self.device)
            n = n_side * n_side
            g = MeshGraph.build(edges, n, multigrid=True, coarse_levels=2)
            self.assertTrue(FusedMultigridOptimizer.supports(net, g))
            self.assertFalse(FusedOptimizer.supports(net))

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

        # Verify CUDA Graph capture & replay on FusedMultigridOptimizer
        _, _, edges = _grid_mesh(24, self.device)
        n = 576
        g = MeshGraph.build(edges, n, multigrid=True, coarse_levels=2)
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

    def test_solver_cuda_graph_resident_integration(self):
        rest, faces, _ = _grid_mesh(16, self.device)
        n = len(rest)
        pinned = torch.zeros(n, dtype=torch.bool, device=self.device)
        pinned[:16] = True
        model = ModelBuilder(rest, faces, pinned=pinned).build(
            Material(),
            PhysicsConfig(dt=1 / 60, cloth_contact_stiffness=0.0, body_contact_stiffness=0.0),
        )
        net = _multigrid_network(self.device, seed=5).eval()
        empty_body = torch.empty(0, 3, dtype=torch.int32, device=self.device)
        empty_pos = torch.empty(0, 3, device=self.device)
        pin_targets = rest[pinned].clone()
        controls = [Control(empty_pos, empty_pos, pin_targets) for _ in range(4)]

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

    def test_pretrained_checkpoints_load(self):
        from pathlib import Path
        from nedo.config import inference_weights, load_checkpoint

        root = Path(__file__).resolve().parent.parent / "checkpoints"
        for filename, expect_mg in (
            ("2026-12-05.pt", False),
            ("2026-12-08.pt", False),
            ("2026-12-09-multigrid.pt", True),
        ):
            path = root / filename
            if not path.exists():
                continue
            weights = inference_weights(load_checkpoint(path))
            net = LearnedOptimizer(**weights["config"]["network"]).to(self.device).eval()
            net.load_state_dict(weights["network"])
            if expect_mg:
                self.assertTrue(FusedMultigridOptimizer.supports(net))
                self.assertFalse(FusedOptimizer.supports(net))
            else:
                self.assertTrue(FusedOptimizer.supports(net))
                self.assertFalse(FusedMultigridOptimizer.supports(net))


if __name__ == "__main__":
    unittest.main()
