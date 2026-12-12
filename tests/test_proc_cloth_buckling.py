"""CPU unit tests for procedural SO(3)-equivariant thin-shell buckling curriculum in ``proc_cloth``."""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import torch

from nedo.checkpoint import build_optimizer_from_config as build_from_config
from nedo.config import NetworkConfig
from nedo.train.multiphysics.adapters import ProcClothFamilyAdapter
from nedo.train.multiphysics.config import GeneralistConfig, load_generalist_yaml
from nedo.train.multiphysics.proc_cloth import (
    _EXCLUDED_LATTICES,
    ProceduralBucklingSampler,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.cpu
def test_proc_cloth_zero_leakage_imports():
    """proc_cloth.py must never import evaluation or benchmark modules."""
    src = (REPO_ROOT / "src/nedo/train/multiphysics/proc_cloth.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden = ("nedo.eval", "nedo.bench_v2", "nedo.bench_hoi")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not any(alias.name.startswith(bad) for bad in forbidden), alias.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not any(node.module.startswith(bad) for bad in forbidden), node.module


@pytest.mark.cpu
def test_buckling_sampler_determinism_so3_and_topology_exclusion():
    """Sampler is reproducible, SO(3)-rotated, planar-rest, and excludes fixed exam lattices."""
    s1 = ProceduralBucklingSampler(seed=202601, vert_range=(60, 260), max_verts=300, prebuckled_prob=0.5)
    s2 = ProceduralBucklingSampler(seed=202601, vert_range=(60, 260), max_verts=300, prebuckled_prob=0.5)

    spec_a = s1.sample(7)
    spec_b = s2.sample(7)
    assert torch.allclose(spec_a.sample.model.rest, spec_b.sample.model.rest)
    assert torch.allclose(spec_a.sample.x0, spec_b.sample.x0)
    assert spec_a.sample.pin_targets is not None and spec_b.sample.pin_targets is not None
    assert torch.allclose(spec_a.sample.pin_targets, spec_b.sample.pin_targets)

    normals = []
    saw_prebuckled = False
    saw_onset = False
    for idx in range(24):
        spec = s1.sample(idx)
        meta = spec.sample.metadata
        nx, ny = int(meta["nx"]), int(meta["ny"])
        assert (nx, ny) not in _EXCLUDED_LATTICES
        saw_prebuckled = saw_prebuckled or bool(meta["prebuckled"])
        saw_onset = saw_onset or (not bool(meta["prebuckled"]))

        # Rest mesh must be planar (smallest singular value ~ 0)
        rest_np = spec.sample.model.rest.numpy().astype(np.float64)
        centered = rest_np - rest_np.mean(axis=0, keepdims=True)
        _, sv, vh = np.linalg.svd(centered, full_matrices=False)
        assert sv[2] < 1e-6 * max(sv[0], 1e-6), f"rest mesh not planar: sv={sv}"
        normals.append(vh[2])

        # Trajectory targets must match exact boundary pins at start_frame and advance monotonically
        traj = spec.pin_trajectory
        pins = spec.sample.pins
        x0_pins = spec.sample.x0[pins]
        t_start = traj.targets_at(traj.start_frame)
        t_next = traj.targets_at(traj.start_frame + 1)
        t_end = traj.targets_at(traj.total_frames)
        assert torch.allclose(x0_pins, t_start, atol=1e-5)
        assert torch.allclose(spec.sample.pin_targets, t_next, atol=1e-6)
        assert float((t_end - traj.pin_rest).norm().item()) > 1e-3

    assert saw_prebuckled and saw_onset
    # SO(3) diversity: normals must not all collapse to a single axis
    n_arr = np.stack(normals, axis=0)
    dots = np.abs(n_arr @ n_arr[0])
    assert float(dots.min()) < 0.85


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Warp cloth Hessian requires CUDA")
def test_proc_cloth_adapter_buckling_precond_bptt_sa_amg_grad_flow():
    """ProcClothFamilyAdapter with buckling + precond_3x3_h050 + BPTT + SA-AMG produces finite grads."""
    dev = torch.device("cuda")
    cfg = NetworkConfig(
        width=32,
        depth=1,
        multigrid=True,
        coarse_depth=2,
        coarse_levels=2,
        post_smooth=True,
        per_vertex_scale=True,
        local_features=True,
        latent_dim=8,
        hessian_features="diag3x3",
        coarsen_mode="stiffness_twin_amg",
        krylov_dim=4,
        krylov_pre_residual=True,
        krylov_res_encoder=True,
        sa_amg_nn_residual=0.55,
    )
    net = build_from_config(cfg, dev, train=True)
    adapter = ProcClothFamilyAdapter(
        net,
        dev,
        pool_size=4,
        batch_size=2,
        unroll_steps=3,
        grad_norm_mode="l2",
        grad_asinh_scale=1.0,
        seed=1234,
        vert_range=(60, 140),
        max_verts_mesh=160,
        iteration_budgets=(3,),
        sync_k_steps=False,
        sa_amg_cotrain=True,
        sa_amg_nn_residual=0.55,
        buckling_prob=1.0,
        prebuckled_prob=0.5,
        loss_mode="precond_3x3_h050",
        bptt_unroll=True,
        cold_reset_prob=0.5,
    )
    assert all(ep.pin_trajectory is not None for ep in adapter.episodes)

    net.zero_grad(set_to_none=True)
    loss, stats = adapter.forward_loss(step=0)
    assert loss is not None and torch.isfinite(loss)
    assert stats["residual_eligible"] > 0
    assert not stats["zero_residual_jacobian"]
    loss.backward()
    grad_norms = [float(p.grad.norm().item()) for p in net.parameters() if p.grad is not None]
    assert len(grad_norms) > 0
    assert all(np.isfinite(g) for g in grad_norms)
    assert sum(grad_norms) > 0.0


@pytest.mark.cpu
def test_new_buckling_and_hoi_yaml_configs_load_cleanly():
    """All new Route A/B/C YAML configs validate against GeneralistConfig."""
    for rel in (
        "configs/train/t2_buckling_aniso_v1.yaml",
        "configs/train/t2_soup_hoi_buckling_v1.yaml",
        "configs/train/t2_buckling_fast_scout_v1.yaml",
    ):
        path = REPO_ROOT / rel
        if path.exists():
            cfg = load_generalist_yaml(path)
            assert isinstance(cfg, GeneralistConfig)
            assert cfg.proc_cloth_buckling_prob > 0.0
            assert cfg.sa_amg_cotrain is True
