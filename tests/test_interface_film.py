"""Tests for Rung 3/4 Cross-Interface Stiffness-Jump Features & Zero-Scatter Spectral FiLM + Triton kernels."""
from __future__ import annotations

import pytest
import torch

from nedo.checkpoint import adapt_optimizer_state_dict, build_optimizer_from_config
from nedo.config import Material, NetworkConfig, PhysicsConfig, SolverConfig
from nedo.model import ModelBuilder
from nedo.nn import build_graph, fused_backend
from nedo.solver import Solver
from nedo.state import Control, State


def _make_cfg(*, interface_features: bool, spectral_film: bool, width: int = 128, coarse_depth: int = 2) -> NetworkConfig:
    return NetworkConfig(
        width=width,
        depth=1,
        multigrid=True,
        coarse_depth=coarse_depth,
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
        interface_features=interface_features,
        spectral_film=spectral_film,
    )


def _sample_hetero_problem(device: torch.device, nv: int = 128):
    torch.manual_seed(123)
    src = torch.arange(nv - 1, device=device)
    dst = src + 1
    loops = torch.arange(nv, device=device)
    edges = torch.stack((torch.cat((src, dst, loops)), torch.cat((dst, src, loops))), dim=0)
    # Create sharp 1e4 stiffness jump halfway along the graph
    stiff = torch.where(torch.arange(nv, device=device) < nv // 2, 1.0e5, 1.0e1)
    hess6 = torch.zeros((nv, 6), device=device, dtype=torch.float32)
    hess6[:, 0] = stiff * (1.0 + 0.3 * torch.rand(nv, device=device))
    hess6[:, 1] = stiff * (1.0 + 0.5 * torch.rand(nv, device=device))
    hess6[:, 2] = stiff * (1.0 + 0.2 * torch.rand(nv, device=device))
    hess6[:, 3] = 0.05 * stiff * torch.randn(nv, device=device)
    inertia = (stiff * 0.1).clamp_min(1.0)
    grad = torch.randn((1, nv, 3), device=device, dtype=torch.float32) * stiff[None, :, None].sqrt()
    pinned = torch.zeros(nv, dtype=torch.bool, device=device)
    pinned[0] = True
    graph = build_graph(edges, nv, multigrid=True, coarse_levels=2, coarsen_mode="stiffness_amg", vertex_stiffness=stiff)
    return grad, hess6, inertia, pinned, graph


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestInterfaceFeaturesAndSpectralFiLM:
    def test_scale_invariance_1e4x(self):
        device = torch.device("cuda")
        torch.manual_seed(7)
        net = build_optimizer_from_config(_make_cfg(interface_features=True, spectral_film=True), device, train=False)
        # Non-zero FiLM last weights so FiLM path is actively exercised
        with torch.no_grad():
            assert net.film is not None
            net.film.last.weight.normal_(std=0.05)
            net.film.last.bias.normal_(std=0.05)
        grad, hess6, inertia, pinned, graph = _sample_hetero_problem(device)
        pos = torch.randn((1, len(pinned), 3), device=device)
        hist = net.initial_history(pos)

        upd1, h1 = net(gradient=grad, history=hist, pinned=pinned, graph=graph, hessian6=hess6, inertia_diag=inertia)
        upd2, h2 = net(
            gradient=grad * 1.0e4, history=hist, pinned=pinned, graph=graph,
            hessian6=hess6 * 1.0e4, inertia_diag=inertia * 1.0e4,
        )
        assert torch.allclose(upd1, upd2, atol=1e-5, rtol=1e-4)
        assert torch.allclose(h1.log_scale, h2.log_scale, atol=1e-5, rtol=1e-4)

    def test_warmstart_v2_identity_zero_padding_and_film(self):
        device = torch.device("cuda")
        torch.manual_seed(11)
        v2 = build_optimizer_from_config(_make_cfg(interface_features=False, spectral_film=False), device, train=False)
        # Non-zero output weights so updates are non-trivial
        with torch.no_grad():
            v2.direction_head[-1].weight.normal_(std=0.05)
            v2.direction_head[-1].bias[:3].normal_(std=0.05)
            v2.scale_head[-1].weight.normal_(std=0.05)

        v3 = build_optimizer_from_config(_make_cfg(interface_features=True, spectral_film=True), device, train=False)
        adapted, notes = adapt_optimizer_state_dict(v3, v2.state_dict())
        assert "input_encoder.0.weight" in notes
        v3.load_state_dict(adapted, strict=False)

        grad, hess6, inertia, pinned, graph = _sample_hetero_problem(device)
        pos = torch.randn((1, len(pinned), 3), device=device)
        hist = v2.initial_history(pos)

        u_v2, h_v2 = v2(gradient=grad, history=hist, pinned=pinned, graph=graph, hessian6=hess6, inertia_diag=inertia)
        u_v3, h_v3 = v3(gradient=grad, history=hist, pinned=pinned, graph=graph, hessian6=hess6, inertia_diag=inertia)
        assert torch.allclose(u_v2, u_v3, atol=1e-6, rtol=1e-5)
        assert torch.allclose(h_v2.log_scale, h_v3.log_scale, atol=1e-6, rtol=1e-5)

    @pytest.mark.parametrize("interface_features", [False, True])
    @pytest.mark.parametrize("spectral_film", [False, True])
    def test_fused_triton_parity_fp32_and_fp16(self, interface_features: bool, spectral_film: bool):
        device = torch.device("cuda")
        torch.manual_seed(19)
        net = build_optimizer_from_config(
            _make_cfg(interface_features=interface_features, spectral_film=spectral_film, width=128, coarse_depth=4),
            device, train=False,
        )
        with torch.no_grad():
            net.direction_head[-1].weight.normal_(std=0.05)
            net.direction_head[-1].bias[:3].normal_(std=0.05)
            net.scale_head[-1].weight.normal_(std=0.05)
            if net.film is not None:
                net.film.last.weight.normal_(std=0.05)
                net.film.last.bias.normal_(std=0.05)

        grad, hess6, inertia, pinned, graph = _sample_hetero_problem(device, nv=256)
        fused_cls = fused_backend(net, graph)
        assert fused_cls is not None, f"Fused backend must support if={interface_features}, film={spectral_film}"

        pos = torch.randn((1, len(pinned), 3), device=device)
        hist = net.initial_history(pos)
        u_ref, h_ref = net(gradient=grad, history=hist, pinned=pinned, graph=graph, hessian6=hess6, inertia_diag=inertia)

        for dtype, min_cos in ((torch.float32, 0.99999), (torch.float16, 0.9995)):
            fused = fused_cls(net, graph, len(pinned), dtype=dtype)
            u_f, h_f = fused(gradient=grad, history=hist, pinned=pinned, graph=graph, hessian6=hess6, inertia_diag=inertia)
            cos = torch.nn.functional.cosine_similarity(u_ref.reshape(-1), u_f.reshape(-1), dim=0).item()
            assert cos > min_cos, f"parity cos={cos:.6f} < {min_cos} for dtype={dtype}, if={interface_features}, film={spectral_film}"
            assert torch.isfinite(u_f).all() and torch.isfinite(h_f.log_scale).all()

    def test_iteration_graph_capture_with_interface_and_film(self):
        device = torch.device("cuda")
        torch.manual_seed(29)
        net = build_optimizer_from_config(
            _make_cfg(interface_features=True, spectral_film=True, width=128, coarse_depth=2),
            device, train=False,
        )
        with torch.no_grad():
            net.direction_head[-1].weight.normal_(std=0.02)
            assert net.film is not None
            net.film.last.weight.normal_(std=0.02)

        nx, ny = 14, 14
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

        model = ModelBuilder(rest, faces, pinned=pinned).build(
            Material(), PhysicsConfig(dt=1.0 / 60.0, contact_model="ipc_cloth", cloth_contact_stiffness=5000.0),
        )
        ctrl = Control(body_v, body_v, rest[pinned].clone())
        s_e = Solver(model, net, body_f, config=SolverConfig(iterations=5, cuda_graph=False, dat=True, reuse_contacts=True))
        s_g = Solver(model, net, body_f, config=SolverConfig(iterations=5, cuda_graph=True, dat=True, reuse_contacts=True))
        st_e = State(rest.clone(), torch.zeros_like(rest))
        st_g = State(rest.clone(), torch.zeros_like(rest))
        for _ in range(3):
            s_e.step(st_e, ctrl, compute_energy=False)
            s_g.step(st_g, ctrl, compute_energy=False)
        assert s_g.iteration_graph is not None
        assert (st_e.positions - st_g.positions).abs().max().item() < 5e-4
