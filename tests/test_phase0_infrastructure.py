"""Unit and GPU regression tests for Phase 0 scaling infrastructure.

Covers:
1. Fixed TetEpisodePool & TetFamilyAdapter integration with TetCurriculumSampler
2. ModelEMA, vertex-budget episode selection, and per-episode NaN masking
3. Foundation V2 (diag3x3 Hessian) full-loop IterationGraph capture & eager parity (Cloth + Tet)
4. CoupledSystem exact gradient / SPD 3x3 block-diagonal Hessian verification & 20-scene Coupled OOD Crucible
5. Phase 0 unified gate output schema (e2e_frame_ms_10k, coupled_ood_gm, rollout_300f_survival)
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from nedo.checkpoint import build_optimizer_from_config
from nedo.config import Material, NetworkConfig, PhysicsConfig, SolverConfig, TetMaterial
from nedo.data.tet import TetCurriculumSampler
from nedo.eval.coupled_benchmarks import build_coupled_crucibles
from nedo.eval.phase0_gate import run_phase0_gate
from nedo.model import ModelBuilder, TetModelBuilder
from nedo.physics.coupled import solve_coupled_reference
from nedo.scenes import _cuboid_tets
from nedo.solver import Solver
from nedo.state import Control, State
from nedo.train.multiphysics import (
    ABDFamilyAdapter,
    ModelEMA,
    ProcClothFamilyAdapter,
    RodFamilyAdapter,
    TetFamilyAdapter,
    select_episode_indices,
)
from nedo.train.multiphysics.tet import TetEpisodePool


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
    return build_optimizer_from_config(cfg, device, train=False)


class TestPhase0TrainingInfra:
    def test_select_episode_indices_respects_vertex_budget(self):
        rng = np.random.default_rng(0)
        sizes = [1000, 2000, 3000, 4000, 5000]
        sel = select_episode_indices(rng, sizes, batch_size=4, max_verts=5500)
        assert len(sel) >= 1
        assert len(set(sel)) == len(sel)
        if len(sel) > 1:
            assert sum(sizes[i] for i in sel) <= 5500
        # Always returns at least 1 even when every episode exceeds budget
        sel_one = select_episode_indices(rng, sizes, batch_size=4, max_verts=100)
        assert len(sel_one) == 1

    def test_model_ema_updates_and_restores(self):
        model = torch.nn.Linear(4, 3)
        with torch.no_grad():
            model.weight.fill_(1.0)
            model.bias.zero_()
        ema = ModelEMA(model, decay=0.9)
        with torch.no_grad():
            model.weight.fill_(3.0)
        ema.update(model)
        # First update uses warmup decay min(0.9, 2/11) = 2/11 -> weight moves significantly toward 3.0
        w_ema = ema.state_dict()["weight"]
        assert torch.all(w_ema > 1.5) and torch.all(w_ema < 3.0)
        ema.copy_to(model)
        assert torch.allclose(model.weight, w_ema)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_tet_episode_pool_and_all_procedural_adapters_step(self):
        device = torch.device("cuda")
        net = _small_v2_net(device).train()
        sampler = TetCurriculumSampler(seed=7, nu_range=(0.30, 0.495), stiffness_ratio_range=(1.0, 1000.0), device=str(device))
        pool = TetEpisodePool(sampler, net, device, pool_size=4)
        assert len(pool.episodes) == 4
        assert all(ep.tet_mu.device.type == "cuda" for ep in pool.episodes)

        adapters = [
            ProcClothFamilyAdapter(net, device, pool_size=2, batch_size=2, unroll_steps=2, grad_norm_mode="l2", grad_asinh_scale=1.0, seed=1, vert_range=(150, 500), max_verts_mesh=600, max_verts=1200),
            TetFamilyAdapter(net, device, pool_size=2, batch_size=2, unroll_steps=2, grad_norm_mode="l2", grad_asinh_scale=1.0, seed=2, max_verts=2000),
            RodFamilyAdapter(net, device, pool_size=2, batch_size=2, unroll_steps=2, grad_norm_mode="l2", grad_asinh_scale=1.0, seed=3, max_verts=2000),
            ABDFamilyAdapter(net, device, pool_size=2, batch_size=2, unroll_steps=2, grad_norm_mode="l2", grad_asinh_scale=1.0, seed=4, max_verts=2000),
        ]
        for adapter in adapters:
            net.zero_grad(set_to_none=True)
            loss, stats = adapter.forward_loss(step=1)
            assert loss is not None and torch.isfinite(loss), f"{adapter.name} loss invalid"
            loss.backward()
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())
            assert "valid_frac" in stats


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestFoundationV2IterationGraph:
    def test_cloth_v2_iteration_graph_capture_and_parity(self):
        device = torch.device("cuda")
        net = _small_v2_net(device).eval()

        nx, ny = 16, 16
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

        s_e = Solver(model, net, body_f, config=SolverConfig(iterations=5, cuda_graph=False, dat=True, reuse_contacts=True))
        s_g = Solver(model, net, body_f, config=SolverConfig(iterations=5, cuda_graph=True, dat=True, reuse_contacts=True))
        st_e = State(rest.clone(), torch.zeros_like(rest))
        st_g = State(rest.clone(), torch.zeros_like(rest))

        for _ in range(3):
            s_e.step(st_e, ctrl, compute_energy=False)
            s_g.step(st_g, ctrl, compute_energy=False)

        assert s_g.iteration_graph is not None
        assert (st_e.positions - st_g.positions).abs().max().item() < 5e-4

        # Verify step_many resident replay works cleanly
        s_g.step_many(st_g, [ctrl] * 3, compute_last_energy=True)
        assert torch.isfinite(st_g.positions).all()

    def test_tet_v2_iteration_graph_capture_and_parity(self):
        device = torch.device("cuda")
        net = _small_v2_net(device).eval()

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

        s_e = Solver(model, net, empty_f, config=SolverConfig(iterations=5, cuda_graph=False, dat=False, reuse_contacts=True))
        s_g = Solver(model, net, empty_f, config=SolverConfig(iterations=5, cuda_graph=True, dat=False, reuse_contacts=True))
        st_e = State(rest.clone(), torch.zeros_like(rest))
        st_g = State(rest.clone(), torch.zeros_like(rest))

        for _ in range(3):
            s_e.step(st_e, ctrl, compute_energy=False)
            s_g.step(st_g, ctrl, compute_energy=False)

        assert s_g.iteration_graph is not None
        assert (st_e.positions - st_g.positions).abs().max().item() < 5e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestCoupledSystemAndGate:
    def test_coupled_crucibles_20_scenes_valid_and_gradient_consistent(self):
        device = torch.device("cuda")
        specs = build_coupled_crucibles(device)
        assert len(specs) == 20
        combos = {s.combination for s in specs}
        assert combos == {"abd+cloth", "abd+tet", "rod+cloth", "rod+abd", "4way"}

        # Check every scene evaluates finite energy/grad/SPD Hessian
        for spec in specs:
            sys = spec.system
            x = sys.initial_positions.clone()
            inert = x + torch.randn_like(x) * 1e-3
            e, g, h6 = sys.eval_all(x, inert, x, need_energy=True, need_grad=True, need_hess=True)
            assert e is not None and torch.isfinite(e)
            assert g is not None and torch.isfinite(g).all()
            assert h6 is not None and torch.isfinite(h6).all()
            # Diagonal entries strictly positive (SPD blocks)
            assert bool((h6[:, :3] > 0.0).all()), f"Non-positive Hessian diagonal in {spec.name}"

        # Finite-difference directional derivative check on a 4-way composite scene
        spec_4way = next(s for s in specs if s.combination == "4way")
        sys4 = spec_4way.system
        torch.manual_seed(0)
        x = sys4.initial_positions + 2e-3 * torch.randn_like(sys4.initial_positions)
        inert = sys4.initial_positions.clone()
        e0, g0, _ = sys4.eval_all(x, inert, x, need_energy=True, need_grad=True, need_hess=False)
        assert e0 is not None and g0 is not None
        d = torch.randn_like(x)
        d = d / d.norm()
        eps = 1e-4
        ep, _, _ = sys4.eval_all(x + eps * d, inert, x, need_energy=True, need_grad=False, need_hess=False)
        em, _, _ = sys4.eval_all(x - eps * d, inert, x, need_energy=True, need_grad=False, need_hess=False)
        assert ep is not None and em is not None
        fd = float((ep - em) / (2.0 * eps))
        an = float((g0 * d).sum())
        assert abs(fd - an) / max(abs(an), 1.0) < 2e-2

        # Reference L-BFGS solver strictly reduces energy on 4-way composite
        _, ref = solve_coupled_reference(sys4, x, inert, x, max_iter=40)
        assert ref["e_star"] <= ref["e0"] + 1e-5

    def test_phase0_gate_smoke_emits_required_columns(self):
        device = torch.device("cuda")
        net = _small_v2_net(device).eval()
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "tiny_v2.pt"
            torch.save({
                "network": net.state_dict(),
                "config": {
                    "network": {
                        "width": 64, "depth": 1, "multigrid": True, "coarse_depth": 2,
                        "coarse_levels": 2, "post_smooth": True, "per_vertex_scale": True,
                        "local_features": True, "latent_dim": 16, "hessian_features": "diag3x3",
                        "coarsen_mode": "stiffness_amg", "offset_min": -9.0, "offset_max": 2.0,
                        "coarse_skip": True,
                    }
                },
            }, ckpt)
            out_dir = Path(tmp) / "gate_out"
            rec = run_phase0_gate(
                str(ckpt), "tiny_v2", out_dir, device,
                K=3, rollout_frames=5, coupled_frames=2,
            )
            for col in ("e2e_frame_ms_10k", "coupled_ood_gm", "rollout_300f_survival"):
                assert col in rec
                assert rec[col] >= 0.0
            assert (out_dir / "gate_summary.jsonl").exists()
            assert (out_dir / "gate_summary.csv").exists()
            parsed = json.loads((out_dir / "gate_summary.jsonl").read_text().strip())
            assert parsed["model"] == "tiny_v2"
