"""Unit & multi-step parity tests for NeDO V2 Fused Triton + CUDA-Graph inference.

Run on a CUDA GPU with ``.venv/bin/pytest -q tests/test_fused_v2.py``.
"""
from __future__ import annotations

import unittest

import torch

from examples.scenes import _cuboid_tets
from nedo.config import PhysicsConfig, SolverConfig, TetMaterial
from nedo.model import TetModelBuilder
from nedo.nn import build_graph, build_optimizer, fused_backend
from nedo.nn.fused import FusedMultigridOptimizer
from nedo.nn.network import MeshGraph
from nedo.solver.solver import Solver
from nedo.state import Control, State


def _grid_mesh(n_side: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    ys, xs = torch.meshgrid(
        torch.linspace(0.0, 1.0, n_side, device=device),
        torch.linspace(0.0, 1.0, n_side, device=device),
        indexing="ij",
    )
    rest = torch.stack((xs, ys, torch.zeros_like(xs)), dim=-1).reshape(-1, 3)
    idx = torch.arange(n_side * n_side, device=device).reshape(n_side, n_side)
    v00, v11 = idx[:-1, :-1].reshape(-1), idx[1:, 1:].reshape(-1)
    undir = torch.cat(
        (
            torch.stack((idx[:-1, :].reshape(-1), idx[1:, :].reshape(-1)), dim=1),
            torch.stack((idx[:, :-1].reshape(-1), idx[:, 1:].reshape(-1)), dim=1),
            torch.stack((v00, v11), dim=1),
        ),
        dim=0,
    )
    loops = torch.arange(len(rest), device=device).expand(2, -1)
    return rest, torch.cat((undir.T, undir.T.flip(0), loops), dim=1)


def _v2_network(device: torch.device, **overrides):
    """Build a full NeDO V2 MultigridOptimizer with non-zero heads so every branch is exercised."""
    cfg = dict(
        width=128,
        depth=1,
        initial_scale=1e-4,
        multigrid=True,
        coarse_depth=6,
        coarse_levels=2,
        post_smooth=True,
        per_vertex_scale=True,
        local_features=True,
        latent_dim=16,
        max_log_scale=0.0,
        hessian_features="diag3x3",
        coarsen_mode="stiffness_twin_amg",
        offset_min=-9.0,
        offset_max=2.0,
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
        krylov_dim=28,
        krylov_res_encoder=True,
    )
    cfg.update(overrides)
    torch.manual_seed(7)
    net = build_optimizer(**cfg).to(device).eval()
    with torch.no_grad():
        for mod in (
            net.direction_head[-1],
            net.scale_head[-1],
            getattr(net, "coarse_update_head", None),
            getattr(net, "coarse_rot_head", None),
            getattr(net, "restrict_torque_proj", None),
            getattr(net, "geom_enc_proj", None),
            getattr(net, "geom_post_proj", None),
            getattr(net, "momentum_head", None),
            getattr(net, "jacobi_head", None),
            getattr(net, "krylov_res_enc_proj", None),
            getattr(net, "krylov_res_torque_proj", None),
            getattr(net, "latent_head", None),
        ):
            if mod is not None:
                mod.weight.normal_(std=0.04)
                if mod.bias is not None:
                    mod.bias.normal_(std=0.1)
        for blk in [net.blocks[0], net.coarse_block] + ([net.post_block] if net.post_block is not None else []):
            if getattr(blk, "stiff_proj", None) is not None:
                blk.stiff_proj.weight.normal_(std=0.04)
                blk.stiff_proj.bias.normal_(std=0.05)
        if getattr(net, "film", None) is not None:
            net.film.last.weight.normal_(std=0.04)
            net.film.last.bias.normal_(std=0.05)
    return net


def _make_physics(n: int, device: torch.device, seed: int = 3) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device=device).manual_seed(seed)
    q = torch.linalg.qr(torch.randn(n, 3, 3, device=device, dtype=torch.float64, generator=gen)).Q
    eig = torch.exp(torch.empty(n, 3, device=device, dtype=torch.float64).uniform_(1.0, 8.0, generator=gen))
    a = (q * eig[:, None, :]) @ q.transpose(1, 2)
    h6 = torch.stack((a[:, 0, 0], a[:, 1, 1], a[:, 2, 2], a[:, 0, 1], a[:, 0, 2], a[:, 1, 2]), dim=1)
    inert = torch.exp(torch.empty(n, device=device, dtype=torch.float64).uniform_(0.0, 4.0, generator=gen))
    return h6.float().contiguous(), inert.float().contiguous()


class TestFusedV2SupportsCPU(unittest.TestCase):
    """CPU-safe structural checks for NeDO V2 support detection."""

    def test_supports_v2_matrix(self):
        dev = torch.device("cpu")
        net_v2 = _v2_network(dev)
        self.assertTrue(FusedMultigridOptimizer.supports(net_v2))
        self.assertIs(fused_backend(net_v2), FusedMultigridOptimizer)

        for extra in (
            dict(monotone_guard=True, krylov_dim=0, krylov_res_encoder=False),
            dict(coarse_local_scale=True),
            dict(jacobi_smoother=True),
            dict(krylov_pre_residual=True),
            dict(post_smooth=False),
            dict(spectral_film=False),
        ):
            self.assertTrue(FusedMultigridOptimizer.supports(_v2_network(dev, **extra)), extra)

        for unsupported in (
            dict(equivariant_vec=True),
            dict(krylov_dim=80),
            dict(width=48),
        ):
            self.assertFalse(FusedMultigridOptimizer.supports(_v2_network(dev, **unsupported)), unsupported)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for fused Triton V2 tests")
class TestFusedV2CUDA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = torch.device("cuda:0")
        torch.backends.cuda.matmul.allow_tf32 = False

    def _scene(self, n_side: int = 12, *, pinned_top: bool = True):
        rest, edges = _grid_mesh(n_side, self.device)
        n = len(rest)
        h6, inert = _make_physics(n, self.device)
        v_stiff = ((h6[:, 0] + h6[:, 1] + h6[:, 2]) / 3.0).clamp_min(1e-6)
        graph = build_graph(
            edges, n, multigrid=True, coarse_levels=2, coarsen_mode="stiffness_twin_amg", vertex_stiffness=v_stiff,
        )
        pinned = torch.zeros(n, dtype=torch.bool, device=self.device)
        if pinned_top:
            pinned[:n_side] = True
        return rest, graph, pinned, h6, inert

    def test_supports_with_graph(self):
        _, graph, _, _, _ = self._scene(10)
        net = _v2_network(self.device)
        self.assertTrue(FusedMultigridOptimizer.supports(net, graph))
        self.assertIs(fused_backend(net, graph), FusedMultigridOptimizer)
        self.assertFalse(FusedMultigridOptimizer.supports(net, MeshGraph(graph.neighbors, graph.row_ptr)))

    def test_single_and_multistep_parity_corot_and_live(self):
        """Teacher-forced 15-step parity (fp16 & fp32) + closed-loop 15-step parity on full NeDO V2."""
        rest, graph, pinned, h6, inert = self._scene(12)
        n = len(rest)
        net = _v2_network(self.device)
        gen = torch.Generator(device=self.device).manual_seed(99)
        x_star = rest + 0.02 * torch.randn(n, 3, device=self.device, generator=gen)

        def eval_grad(x: torch.Tensor) -> torch.Tensor:
            dx = x - x_star
            gx = h6[:, 0] * dx[:, 0] + h6[:, 3] * dx[:, 1] + h6[:, 4] * dx[:, 2]
            gy = h6[:, 3] * dx[:, 0] + h6[:, 1] * dx[:, 1] + h6[:, 5] * dx[:, 2]
            gz = h6[:, 4] * dx[:, 0] + h6[:, 5] * dx[:, 1] + h6[:, 2] * dx[:, 2]
            return (torch.stack((gx, gy, gz), dim=-1) + 10.0 * (dx - graph.neighbor_mean(dx)))[None]

        for dtype, tol_abs, tol_cos in ((torch.float16, 1e-4, 0.99999), (torch.float32, 1e-5, 0.999999)):
            fused = FusedMultigridOptimizer(net, graph, n, dtype=dtype)
            for pass_pos in (False, True):
                h_ref = net.initial_history(rest[None])
                x_ref = rest.clone()
                with torch.no_grad():
                    for step in range(15):
                        g = eval_grad(x_ref)
                        kw = dict(gradient=g, history=h_ref.clone(), pinned=pinned, graph=graph, hessian6=h6, inertia_diag=inert)
                        if pass_pos:
                            kw["positions"] = x_ref
                        u_fus, h_fus = fused(**kw)
                        kw["history"] = h_ref
                        u_ref, h_ref = net(**kw)
                        max_abs = float((u_ref - u_fus).abs().max().item())
                        cos = float(
                            torch.nn.functional.cosine_similarity(
                                u_ref.flatten().double(), u_fus.flatten().double(), dim=0,
                            ).item()
                        )
                        self.assertTrue(torch.isfinite(u_fus).all())
                        self.assertLess(max_abs, tol_abs, f"dtype={dtype} pos={pass_pos} step={step}: {max_abs}")
                        self.assertGreater(cos, tol_cos, f"dtype={dtype} pos={pass_pos} step={step}: {cos}")
                        self.assertEqual(float((h_ref.last_gradient - h_fus.last_gradient).abs().max().item()), 0.0)
                        x_ref = x_ref + u_ref[0].masked_fill(pinned[:, None], 0.0)

    def test_unpinned_momentum_conservation_and_variants(self):
        """Exercise conserve_momentum on unpinned mesh + monotone_guard + jacobi_smoother + coarse_local_scale."""
        rest, graph, pinned, h6, inert = self._scene(10, pinned_top=False)
        n = len(rest)
        gen = torch.Generator(device=self.device).manual_seed(17)
        g0 = torch.randn(1, n, 3, device=self.device, generator=gen)
        g0 = g0 - g0.mean(dim=1, keepdim=True)  # zero net force so momentum conservation triggers!
        g1 = g0 * 0.85

        for overrides in (
            dict(conserve_momentum=True),
            dict(monotone_guard=True, krylov_dim=0, krylov_res_encoder=False, jacobi_smoother=True, coarse_local_scale=True),
            dict(krylov_pre_residual=True, post_smooth=False, spectral_film=False),
        ):
            net = _v2_network(self.device, **overrides)
            fused = FusedMultigridOptimizer(net, graph, n, dtype=torch.float32)
            h_ref = net.initial_history(rest[None])
            h_fus = net.initial_history(rest[None])
            with torch.no_grad():
                for g in (g0, g1):
                    u_r, h_ref = net(gradient=g, history=h_ref, pinned=pinned, graph=graph, hessian6=h6, inertia_diag=inert)
                    u_f, h_fus = fused(gradient=g, history=h_fus, pinned=pinned, graph=graph, hessian6=h6, inertia_diag=inert)
                    self.assertLess(float((u_r - u_f).abs().max().item()), 1e-5, overrides)

    def test_static_capture_feedback_and_solver_cuda_graph(self):
        """Verify load/capture/replay static API and full Solver(cuda_graph=True) outer graph capture."""
        rest_np, tets_np = _cuboid_tets(4, 2, 2, 0.05)
        rest = torch.as_tensor(rest_np, dtype=torch.float32, device=self.device)
        tets = torch.as_tensor(tets_np, dtype=torch.int64, device=self.device)
        pinned = rest[:, 0] < 1e-6
        tet_model = TetModelBuilder(rest, tets, pinned=pinned).build(
            TetMaterial(young_modulus=5e4, poisson_ratio=0.45),
            PhysicsConfig(dt=1.0 / 60.0),
        )
        net = _v2_network(self.device, coarse_depth=2)
        empty_faces = torch.empty((0, 3), dtype=torch.int64, device=self.device)
        empty_body = torch.empty((0, 3), dtype=torch.float32, device=self.device)
        ctrl = Control(empty_body, empty_body, tet_model.rest[tet_model.pinned].clone())

        s_cg = Solver(tet_model, net, empty_faces, config=SolverConfig(iterations=5, cuda_graph=True))
        self.assertIsInstance(s_cg.inference_network(), FusedMultigridOptimizer)
        st_cg = State(tet_model.rest.clone(), torch.zeros_like(tet_model.rest))

        s_eag = Solver(tet_model, net, empty_faces, config=SolverConfig(iterations=5, cuda_graph=False))
        ver = (id(net), id(s_eag.graph), net.max_log_scale, tuple(p._version for p in net.parameters()))
        s_eag._fused_cache = (ver, net)
        st_eag = State(tet_model.rest.clone(), torch.zeros_like(tet_model.rest))

        for _ in range(2):
            s_cg.step(st_cg, ctrl, compute_energy=False)
            s_eag.step(st_eag, ctrl, compute_energy=False)
        self.assertTrue(torch.isfinite(st_cg.positions).all())
        self.assertLess(float((st_cg.positions - st_eag.positions).abs().max().item()), 1e-4)

        # Static load() / capture(feedback=True) / replay()
        fused = s_cg.inference_network()
        n = len(rest)
        h6, inert = _make_physics(n, self.device, seed=11)
        g = torch.randn(1, n, 3, device=self.device)
        hist = net.initial_history(rest[None])
        fused.load(g, hist, pinned, hessian6=h6, inertia_diag=inert)
        fused.capture(feedback=True)
        fused.replay()
        self.assertTrue(torch.isfinite(fused.update).all())

    def test_sa_amg_coupled_abd_parity_and_planar_handoff(self):
        """Verify FusedMultigridV2Engine + SA-AMG exact parity on coupled ABD+joint+tet and planar IPC handoff."""
        dev = self.device
        x_rest = torch.tensor(
            [
                [0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, 0.2],
                [0.0, 0.25, 0.0], [0.0, 0.45, 0.0], [0.0, 0.65, 0.0], [0.0, 0.85, 0.0],
                [0.0, -0.25, 0.0], [0.15, -0.40, 0.0], [0.0, -0.40, 0.15], [-0.15, -0.40, -0.10],
            ],
            dtype=torch.float32,
            device=dev,
        )
        eu, ev = [], []
        for a in range(4):
            for b in range(a + 1, 4):
                eu.extend((a, b))
                ev.extend((b, a))
        for q in range(4):
            eu.extend((q, 4, q, 8))
            ev.extend((4, q, 8, q))
        for r in (4, 5, 6):
            eu.extend((r, r + 1))
            ev.extend((r + 1, r))
        for a in range(8, 12):
            for b in range(a + 1, 12):
                eu.extend((a, b))
                ev.extend((b, a))
        edges = torch.tensor([eu, ev], dtype=torch.long, device=dev)
        n = len(x_rest)
        inert = torch.full((n,), 10.0, dtype=torch.float32, device=dev)
        eye3 = torch.eye(3, dtype=torch.float64, device=dev)
        h33 = inert.double()[:, None, None] * eye3[None]
        for k in range(3):
            ek = eye3[k]
            blk = 2.0e6 * (eye3 + ek[:, None] * ek[None, :])
            h33[k + 1] += blk
            h33[0] += blk
        b_mat = torch.stack([x_rest[k + 1].double() - x_rest[0].double() for k in range(3)], dim=1)
        for v_j in (4, 8):
            w123 = torch.linalg.solve(b_mat, x_rest[v_j].double() - x_rest[0].double())
            w4 = torch.cat(((1.0 - w123.sum())[None], w123))
            h33[v_j] += 5.0e5 * eye3
            for s in range(4):
                h33[s] += 5.0e5 * (w4[s] ** 2) * eye3
        rod_blk = 5.0e5 * (eye3[1][:, None] * eye3[1][None, :])
        for r in (4, 5, 6):
            h33[r] += rod_blk
            h33[r + 1] += rod_blk
        h33[8:12] += 2.0e4 * eye3[None]
        h6 = torch.stack(
            (h33[:, 0, 0], h33[:, 1, 1], h33[:, 2, 2], h33[:, 0, 1], h33[:, 0, 2], h33[:, 1, 2]), dim=-1,
        ).float()
        v_stiff = ((h6[:, 0] + h6[:, 1] + h6[:, 2]) / 3.0).clamp_min(1.0)
        graph = build_graph(edges, n, multigrid=True, coarsen_mode="stiffness_twin_amg", vertex_stiffness=v_stiff)
        pinned = torch.zeros(n, dtype=torch.bool, device=dev)
        pinned[7] = True
        gen = torch.Generator(device=dev).manual_seed(2026)

        for nn_res, tol in ((0.0, 2e-5), (0.15, 1e-4)):
            net = _v2_network(self.device, sa_amg_precond=True, sa_amg_nn_residual=nn_res)
            fused = FusedMultigridOptimizer(net, graph, n, dtype=torch.float32)
            h_ref = net.initial_history(x_rest[None])
            h_fus = net.initial_history(x_rest[None])
            x_ref = x_rest.clone()
            x_fus = x_rest.clone()
            with torch.no_grad():
                for step in range(8):
                    g = (0.05 * torch.randn(1, n, 3, device=self.device, generator=gen)).masked_fill(
                        pinned[None, :, None], 0.0,
                    )
                    u_r, h_ref = net(
                        gradient=g, history=h_ref, pinned=pinned, graph=graph,
                        hessian6=h6, inertia_diag=inert, positions=x_ref,
                    )
                    u_f, h_fus = fused(
                        gradient=g, history=h_fus, pinned=pinned, graph=graph,
                        hessian6=h6, inertia_diag=inert, positions=x_fus,
                    )
                    diff = float((u_r - u_f).abs().max().item())
                    self.assertTrue(torch.isfinite(u_f).all())
                    self.assertLess(diff, tol, f"nn_res={nn_res} step={step}: max_diff={diff}")
                    x_ref = x_ref + u_r[0]
                    x_fus = x_fus + u_f[0]

        # Planar cloth IPC contact barrier handoff + 2-frame cooldown parity
        rest, p_graph, p_pin, p_h6, p_inert = self._scene(8)
        pn = len(rest)
        p_net = _v2_network(self.device, sa_amg_precond=True)
        p_fus = FusedMultigridOptimizer(p_net, p_graph, pn, dtype=torch.float32)
        h6_smooth = torch.tensor([[100.0, 2.0, 100.0, 0.0, 0.0, 0.0]], device=self.device).expand(pn, 6).clone()
        h6_pinch = h6_smooth.clone()
        h6_pinch[20:25, 1] = 20000.0
        hr = p_net.initial_history(rest[None])
        hf = p_net.initial_history(rest[None])
        with torch.no_grad():
            for idx, h_cur in enumerate((h6_smooth, h6_pinch, h6_smooth, h6_smooth)):
                g = (0.02 * torch.randn(1, pn, 3, device=self.device, generator=gen)).masked_fill(
                    p_pin[None, :, None], 0.0,
                )
                ur, hr = p_net(gradient=g, history=hr, pinned=p_pin, graph=p_graph, hessian6=h_cur, inertia_diag=p_inert)
                uf, hf = p_fus(gradient=g, history=hf, pinned=p_pin, graph=p_graph, hessian6=h_cur, inertia_diag=p_inert)
                self.assertLess(float((ur - uf).abs().max().item()), 1e-5, f"planar step={idx}")

    def test_stream_pool_wraparound_graph_isolation(self):
        """Ensure private capture stream survives >32 external torch.cuda.Stream graph captures."""
        rest, graph, pinned, h6, inert = self._scene(8)
        n = len(rest)
        net = _v2_network(self.device, sa_amg_precond=True, sa_amg_nn_residual=0.55)
        fused = FusedMultigridOptimizer(net, graph, n)
        hist = net.initial_history(rest[None])
        gen = torch.Generator(device=self.device).manual_seed(99)
        scratch = torch.zeros(128, dtype=torch.float64, device=self.device)
        with torch.no_grad():
            for frame in range(40):
                # Simulate per-frame external Detector/BodyDAT graph capture & GC wrapping PyTorch's 32-stream pool
                ext_s = torch.cuda.Stream(device=self.device)
                ext_s.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(ext_s):
                    scratch.zero_()
                torch.cuda.current_stream(self.device).wait_stream(ext_s)
                ext_g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(ext_g, stream=ext_s):
                    scratch.zero_()
                    scratch.add_(1.0)
                ext_g.replay()
                del ext_g

                g = (0.02 * torch.randn(1, n, 3, device=self.device, generator=gen)).masked_fill(
                    pinned[None, :, None], 0.0,
                )
                upd, hist = fused(gradient=g, history=hist, pinned=pinned, graph=graph, hessian6=h6, inertia_diag=inert)
                self.assertTrue(torch.isfinite(upd).all(), f"non-finite update at frame {frame}")
            torch.cuda.synchronize(self.device)

        # Verify workspace-free Cholesky inverse parity (M=96 single & B=8 M=12 batched) + singular fallback
        from nedo.nn.fused.jacobi import spd_cholesky_inv_f64

        for shape in ((96, 96), (8, 12, 12)):
            m = shape[-1]
            r = torch.randn(*shape, dtype=torch.float64, device=self.device, generator=gen)
            a = r @ r.transpose(-1, -2) + 0.5 * torch.eye(m, dtype=torch.float64, device=self.device)
            scratch = torch.empty_like(a)
            out = torch.empty_like(a)
            spd_cholesky_inv_f64(a, scratch, out)
            ref = torch.linalg.inv(a)
            self.assertLess(float((out - ref).abs().max().item()), 1e-11, f"chol inv mismatch for {shape}")

        sing = torch.zeros(12, 12, dtype=torch.float64, device=self.device)
        out_s = torch.empty_like(sing)
        spd_cholesky_inv_f64(sing, torch.empty_like(sing), out_s)
        self.assertTrue(torch.equal(out_s, torch.eye(12, dtype=torch.float64, device=self.device)))


if __name__ == "__main__":
    unittest.main()
