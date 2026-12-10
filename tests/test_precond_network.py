"""GPU unit tests for Rung 1 physics preconditioning features, Newton step anchoring, and AMG/adaptive coarsening."""
import unittest

import torch

from examples.scenes import _cuboid_tets
from nedo.energy.tet_hessian import HeterogeneousTetSystem
from nedo.nn import build_optimizer
from nedo.nn.multigrid import MultigridMeshGraph, join_multigrid_graphs, packed_multigrid_node_features
from nedo.state import History


def _tet_graph(rest, tets, *, coarsen_mode="fixed", vertex_stiffness=None, target_ratio=10.0, amg_thresh=10.0):
    pairs = torch.cat([tets[:, [i, j]] for i in range(4) for j in range(i + 1, 4)], dim=0)
    edges = pairs.sort(dim=1).values.unique(dim=0)
    loops = torch.arange(len(rest), device=rest.device).expand(2, -1)
    adj = torch.cat((edges.T, edges.T.flip(0), loops), dim=1)
    return MultigridMeshGraph.build(
        adj, len(rest), coarse_levels=2,
        coarsen_mode=coarsen_mode, target_coarsen_ratio=target_ratio,
        vertex_stiffness=vertex_stiffness, amg_ratio_threshold=amg_thresh,
    )


@unittest.skipUnless(torch.cuda.is_available(), "NeDO requires a CUDA GPU")
class TestPrecondNetwork(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = torch.device("cuda:0")

    def test_adaptive_and_stiffness_amg_coarsening_prevents_overcoarsening(self):
        rest_np, tets_np = _cuboid_tets(12, 3, 3, 0.05)
        rest = torch.as_tensor(rest_np, dtype=torch.float32, device=self.device)
        tets = torch.as_tensor(tets_np, dtype=torch.int64, device=self.device)
        # Stiffness jumps 1000x across x = 0.3
        v_stiff = torch.where(rest[:, 0] < 0.3, 1.0, 1000.0)

        g_fixed = _tet_graph(rest, tets, coarsen_mode="fixed")
        g_adapt = _tet_graph(rest, tets, coarsen_mode="adaptive_ratio", target_ratio=10.0)
        g_amg = _tet_graph(rest, tets, coarsen_mode="stiffness_amg", vertex_stiffness=v_stiff, target_ratio=10.0, amg_thresh=10.0)

        c_fixed = len(g_fixed.coarse.row_ptr) - 1
        c_adapt = len(g_adapt.coarse.row_ptr) - 1
        c_amg = len(g_amg.coarse.row_ptr) - 1

        # Fixed 2-pass over-coarsens 425-vert 3D mesh to ~6 nodes; adaptive keeps ~30-60 nodes!
        self.assertLess(c_fixed, 15)
        self.assertGreater(c_adapt, 25)
        self.assertGreater(c_amg, 25)

        # AMG must NEVER merge a soft vertex (1.0) and a stiff vertex (1000.0) into the same coarse node!
        f2c = g_amg.fine_to_coarse
        for c in range(c_amg):
            members = (f2c == c)
            st_vals = v_stiff[members]
            self.assertLessEqual(float(st_vals.max() / st_vals.min()), 10.0)

    def test_forward_vs_forward_packed_with_hessian_and_newton_hybrid(self):
        torch.manual_seed(0)
        rest_np, tets_np = _cuboid_tets(5, 2, 2, 0.05)
        rest = torch.as_tensor(rest_np, dtype=torch.float32, device=self.device)
        tets = torch.as_tensor(tets_np, dtype=torch.int64, device=self.device)
        m = len(tets)
        mu = torch.full((m,), 3e4, device=self.device)
        lam = torch.full((m,), 3e6, device=self.device)
        dens = torch.full((m,), 1000.0, device=self.device)
        pinned = rest[:, 0] < 1e-6

        sys = HeterogeneousTetSystem(rest, tets, tet_mu=mu, tet_lam=lam, tet_density=dens, pinned=pinned, dt=1.0 / 60.0)
        x = rest + 0.002 * torch.randn_like(rest)
        _, grad, h6 = sys.eval_all(x, rest, rest, need_energy=False, need_grad=True, need_hess=True)
        inert_diag = sys.vertex_mass / (sys.dt * sys.dt)
        graph = _tet_graph(rest, tets, coarsen_mode="adaptive_ratio")

        for h_mode in ("scalar", "diag3x3"):
            for anchor, c_skip, omin, omax in (
                ("none", False, -5.0, 1.0),
                ("none", True, -9.0, 2.0),
                ("newton_scale", False, -5.0, 1.0),
                ("newton_hybrid", False, -5.0, 1.0),
            ):
                net = build_optimizer(
                    width=96, depth=1, initial_scale=0.1 if anchor != "none" else 1e-4,
                    multigrid=True, coarse_depth=2, coarse_levels=2, post_smooth=True,
                    per_vertex_scale=True, local_features=True, latent_dim=16, max_log_scale=3.0,
                    hessian_features=h_mode, step_anchor=anchor,
                    offset_min=omin, offset_max=omax, coarse_skip=c_skip,
                ).to(self.device).train()
                with torch.no_grad():
                    net.direction_head[-1].weight.normal_(std=0.05)
                    net.scale_head[-1].weight.normal_(std=0.05)
                    if net.coarse_update_head is not None:
                        net.coarse_update_head.weight.normal_(std=0.05)

                hist = net.initial_history(rest[None])
                u_single, h_single = net(
                    gradient=grad[None], history=hist, pinned=pinned, graph=graph,
                    hessian6=h6, inertia_diag=inert_diag,
                )

                # Pack 2 copies
                n = len(rest)
                lengths = torch.tensor([n, n], dtype=torch.int64, device=self.device)
                node_ids = torch.repeat_interleave(torch.arange(2, device=self.device), lengths)
                p_graph = join_multigrid_graphs([graph, graph])
                p_hist = History(
                    torch.cat([hist.last_gradient[0], hist.last_gradient[0]]),
                    torch.cat([hist.last_update[0], hist.last_update[0]]),
                    torch.cat([hist.log_scale, hist.log_scale]),
                    torch.cat([hist.latent[0], hist.latent[0]]),
                )
                feats, _, p_newt, p_sc = packed_multigrid_node_features(
                    gradient=torch.cat([grad, grad]),
                    history=p_hist,
                    pinned=torch.cat([pinned, pinned]),
                    lengths=lengths,
                    node_ids=node_ids,
                    graph=p_graph,
                    local_features=True,
                    hessian6=torch.cat([h6, h6]),
                    inertia_diag=torch.cat([inert_diag, inert_diag]),
                    hessian_features=h_mode,
                    return_newton=True,
                )
                u_pack, ls_pack, lat_pack = net.forward_packed(
                    feats, p_graph, p_hist.log_scale, lengths, node_ids,
                    previous_latent=p_hist.latent, pinned=torch.cat([pinned, pinned]),
                    p_newton=p_newt, p_scale=p_sc,
                )
                self.assertTrue(torch.allclose(u_single[0], u_pack[:n], atol=1e-5, rtol=1e-4))
                self.assertTrue(torch.allclose(h_single.log_scale[0], ls_pack[0], atol=1e-5, rtol=1e-4))
                self.assertTrue(torch.allclose(h_single.latent[0], lat_pack[:n], atol=1e-5, rtol=1e-4))
                # Backward flow check
                loss = u_pack.square().sum()
                loss.backward()
                self.assertIsNotNone(net.direction_head[-1].weight.grad)
                self.assertTrue(torch.isfinite(net.direction_head[-1].weight.grad).all())


if __name__ == "__main__":
    unittest.main()
