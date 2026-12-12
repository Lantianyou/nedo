"""Tests for eval-disjoint nonlinear manifold coupled ref cache and adapter integration."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from nedo.bench_v2.manifest import CORE_SCENE_MANIFESTS, HOLDOUT_SCENE_MANIFESTS
from nedo.checkpoint import build_optimizer_from_config
from nedo.config import NetworkConfig
from nedo.data.coupled_manifold import (
    BUILDER_ID,
    MANIFOLD_REGIMES,
    TRAIN_SEED_MIN,
    build_manifold_system,
    sample_manifold_spec,
    system_disjointness_signature,
)
from nedo.eval.abd_benchmarks import build_abd_crucibles
from nedo.eval.coupled_benchmarks import build_coupled_crucibles
from nedo.eval.holdout_coupled import build_holdout_coupled_crucibles
from nedo.eval.rod_benchmarks import build_rod_crucibles
from nedo.eval.tet_benchmarks import build_tet_crucibles
from nedo.physics.abd import unpack_sym3x3
from nedo.physics.coupled import solve_coupled_reference
from nedo.train.multiphysics import CoupledFamilyAdapter


def _small_net(device: torch.device):
    cfg = NetworkConfig(
        width=32,
        depth=1,
        multigrid=True,
        coarse_depth=1,
        coarse_levels=1,
        post_smooth=True,
        per_vertex_scale=True,
        local_features=True,
        latent_dim=4,
        hessian_features="diag3x3",
        coarsen_mode="stiffness_amg",
        coarse_skip=True,
    )
    return build_optimizer_from_config(cfg, device, train=True)


def test_manifold_generator_strict_eval_disjointness_all_79_eval_scenes() -> None:
    """Verify 96 sampled procedural specs have ZERO overlap with all 79 eval/holdout scenes."""
    dev = torch.device("cpu")
    eval_total_n: set[int] = set()
    eval_sigs: set[tuple[str, tuple[tuple[str, int], ...]]] = set()
    eval_seeds: set[int] = {202601}
    eval_names: set[str] = set()

    for s in build_coupled_crucibles(dev) + build_holdout_coupled_crucibles(dev):
        eval_names.add(s.name)
        eval_total_n.add(s.system.num_nodes)
        eval_sigs.add(system_disjointness_signature(s.system))
    for s in build_tet_crucibles(dev):
        eval_names.add(s.name)
        eval_total_n.add(len(s.rest))
        eval_sigs.add(("tet", (("tet", len(s.rest)),)))
    for name, sample, _, _ in build_rod_crucibles(dev):
        eval_names.add(name)
        eval_total_n.add(len(sample.rest))
        eval_sigs.add(("rod", (("rod", len(sample.rest)),)))
    for s in build_abd_crucibles(dev):
        eval_names.add(s.name)
        eval_total_n.add(s.system.num_nodes)
        eval_sigs.add(("abd", (("abd", s.system.num_nodes),)))
    for m in CORE_SCENE_MANIFESTS + HOLDOUT_SCENE_MANIFESTS:
        eval_names.add(m.scene_id)
        eval_seeds.add(int(m.seed))
        mp = m.mesh_params
        if "tet_cells" in mp:
            tc = mp["tet_cells"]
            nt = (int(tc[0]) + 1) * (int(tc[1]) + 1) * (int(tc[2]) + 1)
            if "abd_extents" in mp and "cloth_nx" in mp:
                nc = int(mp["cloth_nx"]) * int(mp["cloth_ny"])
                nr = int(mp["rod_verts"])
                eval_total_n.add(4 + nt + nc + nr)
                eval_sigs.add(("4way", (("abd", 4), ("cloth", nc), ("rod", nr), ("tet", nt))))
            elif "abd_extents" in mp:
                eval_total_n.add(4 + nt)
                eval_sigs.add(("abd+tet", (("abd", 4), ("tet", nt))))
            else:
                eval_total_n.add(nt)
                eval_sigs.add(("tet", (("tet", nt),)))
        elif "nx" in mp and "ny" in mp:
            eval_total_n.add(int(mp["nx"]) * int(mp["ny"]))
            eval_total_n.add(int(mp["nx"]) * int(mp["ny"]) * int(mp.get("layers", 1)))
        elif "n_verts" in mp:
            eval_total_n.add(int(mp["n_verts"]))
        elif "n_verts_per_rod" in mp:
            eval_total_n.add(int(mp["n_verts_per_rod"]))
            eval_total_n.add(2 * int(mp["n_verts_per_rod"]))

    seen_regimes: set[str] = set()
    seen_variants: set[tuple[str, str]] = set()
    for idx in range(96):
        spec = sample_manifold_spec(idx, seed=TRAIN_SEED_MIN)
        sys_c = build_manifold_system(spec, device=dev)
        seen_regimes.add(str(spec["regime"]))
        seen_variants.add((str(spec["regime"]), str(spec.get("sub_variant", spec["combination"]))))
        assert sys_c.name not in eval_names
        assert sys_c.num_nodes not in eval_total_n, f"{sys_c.name} N={sys_c.num_nodes} collides"
        assert system_disjointness_signature(sys_c) not in eval_sigs
        assert int(spec["seed"]) not in eval_seeds and int(spec["seed"]) >= TRAIN_SEED_MIN
        assert bool(torch.isfinite(sys_c.initial_positions).all())
        assert bool(torch.isfinite(sys_c.initial_velocity).all())
        assert bool((sys_c.inertia_diag > 0.0).all())
    assert seen_regimes == set(MANIFOLD_REGIMES)
    assert len(seen_variants) == 16, f"Expected all 16 sub-variants, got {sorted(seen_variants)}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_manifold_cache_save_load_and_adapter_disp_supervision(tmp_path: Path) -> None:
    """Verify float64 Newton ref cache integrates cleanly with CoupledFamilyAdapter."""
    device = torch.device("cuda")
    for idx in range(4):
        spec = sample_manifold_spec(idx, seed=TRAIN_SEED_MIN)
        sys_c = build_manifold_system(spec, device=device)
        # Verify SPD block Hessian & finite physics
        e0, g0, h0 = sys_c.eval_all(
            sys_c.initial_positions, sys_c.initial_positions, sys_c.initial_positions,
        )
        assert e0 is not None and bool(torch.isfinite(e0))
        assert g0 is not None and bool(torch.isfinite(g0).all())
        assert h0 is not None and float(torch.linalg.eigvalsh(unpack_sym3x3(h0)).min()) > 0.0

        pos = sys_c.initial_positions.double().clone()
        vel = sys_c.initial_velocity.double().clone()
        inert = pos + sys_c.dt * vel
        pin_t = pos[sys_c.pinned].clone() if bool(sys_c.pinned.any()) else None
        if pin_t is not None:
            inert[sys_c.pinned] = pin_t
        x_star, _ = solve_coupled_reference(sys_c, inert, inert, pos, pin_targets=pin_t, max_iter=40, return_f64=True)
        v_next = (x_star - pos) / sys_c.dt
        torch.save(
            {
                "builder": BUILDER_ID,
                "spec": spec,
                "seed": int(spec["seed"]),
                "index": idx,
                "name": sys_c.name,
                "regime": str(spec["regime"]),
                "x_traj": torch.stack((pos.cpu().float(), x_star.cpu().float()), dim=0),
                "v_traj": torch.stack((vel.cpu().float(), v_next.cpu().float()), dim=0),
            },
            tmp_path / f"scene_{idx:05d}.pt",
        )

    net = _small_net(device)
    adapter = CoupledFamilyAdapter(
        net,
        device,
        pool_size=4,
        batch_size=2,
        unroll_steps=2,
        grad_norm_mode="l2",
        grad_asinh_scale=1.0,
        seed=7,
        loss_mode="precond_h050",
        ref_cache_dir=tmp_path,
        disp_weight=0.35,
        bptt_unroll=True,
    )
    loss, stats = adapter.forward_loss(step=1)
    assert loss is not None and bool(torch.isfinite(loss))
    assert stats["valid_frac"] == 1.0
    assert "disp_err_mm" in stats and float(stats["disp_err_mm"]) >= 0.0
    loss.backward()
    grads = [p.grad for p in net.parameters() if p.grad is not None]
    assert grads and all(bool(torch.isfinite(g).all()) for g in grads)
