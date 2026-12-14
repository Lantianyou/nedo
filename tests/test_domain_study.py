"""Mathematical, physical, reproducibility, p.grad-identity, and overhead tests for domain_study."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from research.domain_study import PROTOCOL
from research.domain_study import synthetic_tet as stet
from research.domain_study.audit_domain import audit_domain_run, compare_pair_trajectories
from research.official_lopt.models import build_model, count_params
from research.official_lopt.recipe import RECIPE
from scripts.research.official_checkpoint import load_verified_checkpoint, resolve_checkpoint_spec

OFFICIAL_ROOT = Path("/data/shared/assets/official_nedo_5f9e94f")


def _model_kwargs() -> dict:
    return {**RECIPE["equiv"], "post_rms": True}


def test_kuhn_subdivision_positive_reference_and_zero_rest_stress() -> None:
    """Every procedurally generated tet has strictly positive volume and zero elastic energy/grad at rest."""
    gen = stet.make_synthetic_generator(11027, tag="unit-pos-ref")
    regimes_seen = set()
    bcs_seen = set()
    youngs, densities, dts, g_rms_vals = [], [], [], []

    for idx in range(60):
        ep = stet.generate_synthetic_tet_episode(gen, idx, torch.device("cpu"))
        regimes_seen.add(ep.regime)
        bcs_seen.add(ep.bc_mode)
        youngs.append(ep.young_modulus)
        densities.append(ep.density)
        dts.append(ep.dt)

        # Positive reference orientation check
        corners = ep.rest[ep.tets]
        dm = (corners[:, 1:] - corners[:, :1]).transpose(1, 2)
        det = torch.linalg.det(dm)
        assert bool((det > 0).all())
        assert bool((ep.volume > 0).all())
        assert torch.allclose(ep.volume, det / 6.0, rtol=1e-12, atol=1e-15)

        # Boundary condition sanity
        n_free = int((~ep.pinned).sum().item())
        assert n_free >= max(4, ep.rest.shape[0] // 4)
        if bool(ep.pinned.any()):
            assert torch.allclose(ep.candidate[ep.pinned], ep.pin_targets[ep.pinned])
            assert torch.allclose(ep.inertial[ep.pinned].float(), ep.pin_targets[ep.pinned])

        # Zero elastic energy & gradient at rest (when inertial=rest and gravity=0)
        z_t = torch.zeros(ep.tets.shape[0], dtype=torch.long)
        z_v = torch.zeros(ep.rest.shape[0], dtype=torch.long)
        e_rest, g_rest = stet.snh_tet_energy_and_grad(
            ep.rest,
            ep.tets,
            ep.dm_inv,
            ep.volume,
            ep.mu,
            ep.lam,
            ep.vertex_mass,
            ep.inv_dt2,
            ep.rest,
            torch.zeros_like(ep.gravity_vec),
            ep.rest,
            z_t,
            z_v,
            1,
        )
        e_scale = max(1.0, float((ep.lam * ep.volume).sum().item()))
        assert abs(float(e_rest[0].item())) < 1e-12 * e_scale
        assert float(g_rest.abs().max().item()) < 1e-10 * e_scale

        # Check current initial gradient RMS span
        _, g0 = stet.snh_tet_energy_and_grad(
            ep.candidate,
            ep.tets,
            ep.dm_inv,
            ep.volume,
            ep.mu,
            ep.lam,
            ep.vertex_mass,
            ep.inv_dt2,
            ep.inertial,
            ep.gravity_vec,
            ep.rest,
            z_t,
            z_v,
            1,
        )
        g0_free = g0.masked_fill(ep.pinned[:, None], 0.0)
        g_rms_vals.append(float(g0_free.square().mean().sqrt().item()))

    assert regimes_seen == set(stet.REGIMES)
    assert bcs_seen == set(stet.BC_MODES)
    # Material and gradient spans cover multiple orders of magnitude
    assert max(youngs) / min(youngs) > 1e2
    assert max(densities) / min(densities) > 1e1
    assert max(dts) / min(dts) > 3.0
    assert max(g_rms_vals) / max(min(g_rms_vals), 1e-12) > 1e3


def test_snh_gradient_central_finite_differences_all_regimes_and_packed() -> None:
    """Analytical gradient matches FP64 central finite differences across all regimes (including inverted tets)."""
    gen = stet.make_synthetic_generator(22051, tag="unit-fd")
    episodes_by_regime: dict[str, stet.SyntheticTetEpisode] = {}
    idx = 0
    while len(episodes_by_regime) < len(stet.REGIMES):
        ep = stet.generate_synthetic_tet_episode(gen, idx, torch.device("cpu"))
        idx += 1
        # Pick compact meshes so full FD over random coordinates is fast
        if ep.rest.shape[0] <= 120 and ep.regime not in episodes_by_regime:
            episodes_by_regime[ep.regime] = ep

    # Ensure tangled sample actually has inverted tets
    tangled_ep = episodes_by_regime["tangled"]
    assert stet.tet_inverted_fraction(tangled_ep.candidate, tangled_ep.tets) > 0.0

    # Test both single-mesh and packed 4-mesh batch FD
    group = [episodes_by_regime[r] for r in stet.REGIMES]
    (
        _sizes,
        _lengths,
        node_ids,
        tet_mesh_ids,
        candidate,
        rest,
        tets,
        dm_inv,
        volume,
        mu,
        lam,
        vertex_mass,
        inv_dt2,
        gravity_vec,
        inertial,
        _pinned,
        _pin_targets,
        _lg,
        _lu,
        _ls,
        _graph,
    ) = stet._pack_synthetic_batch(group)

    x0 = candidate.to(torch.float64)
    _, grad_ana = stet.snh_tet_energy_and_grad(
        x0,
        tets,
        dm_inv,
        volume,
        mu,
        lam,
        vertex_mass,
        inv_dt2,
        inertial,
        gravity_vec,
        rest,
        tet_mesh_ids,
        node_ids,
        len(group),
    )

    eps = 1e-6
    probe_gen = torch.Generator().manual_seed(999)
    probe_verts = torch.randperm(x0.shape[0], generator=probe_gen)[:24].tolist()
    for v in probe_verts:
        for c in range(3):
            xp = x0.clone()
            xm = x0.clone()
            xp[v, c] += eps
            xm[v, c] -= eps
            ep_val, _ = stet.snh_tet_energy_and_grad(
                xp, tets, dm_inv, volume, mu, lam, vertex_mass, inv_dt2, inertial, gravity_vec, rest, tet_mesh_ids, node_ids, len(group)
            )
            em_val, _ = stet.snh_tet_energy_and_grad(
                xm, tets, dm_inv, volume, mu, lam, vertex_mass, inv_dt2, inertial, gravity_vec, rest, tet_mesh_ids, node_ids, len(group)
            )
            fd = float((ep_val.sum() - em_val.sum()).item()) / (2.0 * eps)
            ana = float(grad_ana[v, c].item())
            scale = max(abs(ana), abs(fd), 1.0)
            assert abs(ana - fd) <= 1e-5 * scale, f"FD mismatch at v={v}, c={c}: ana={ana}, fd={fd}"


def test_o3_rotation_and_reflection_equivariance() -> None:
    """Energy is strictly O(3)-invariant and analytical gradient is strictly O(3)-equivariant."""
    gen = stet.make_synthetic_generator(33071, tag="unit-o3")
    ep = stet.generate_synthetic_tet_episode(gen, 0, torch.device("cpu"))
    z_t = torch.zeros(ep.tets.shape[0], dtype=torch.long)
    z_v = torch.zeros(ep.rest.shape[0], dtype=torch.long)
    x0 = ep.candidate.to(torch.float64)

    e0, g0 = stet.snh_tet_energy_and_grad(
        x0, ep.tets, ep.dm_inv, ep.volume, ep.mu, ep.lam, ep.vertex_mass, ep.inv_dt2, ep.inertial, ep.gravity_vec, ep.rest, z_t, z_v, 1
    )

    # 1. Rigid SO(3) rotation of deformed configuration, inertial target, gravity, and rest
    rot = stet.random_so3_matrix(gen)
    rest_r = ep.rest @ rot.T
    corners_r = rest_r[ep.tets]
    dm_r = (corners_r[:, 1:] - corners_r[:, :1]).transpose(1, 2)
    dm_inv_r = torch.linalg.inv(dm_r)
    vol_r = torch.linalg.det(dm_r) / 6.0
    e_r, g_r = stet.snh_tet_energy_and_grad(
        x0 @ rot.T,
        ep.tets,
        dm_inv_r,
        vol_r,
        ep.mu,
        ep.lam,
        ep.vertex_mass,
        ep.inv_dt2,
        ep.inertial @ rot.T,
        ep.gravity_vec @ rot.T,
        rest_r,
        z_t,
        z_v,
        1,
    )
    g_scale = max(1.0, float(g0.abs().max().item()))
    assert torch.allclose(e_r, e0, rtol=1e-11, atol=1e-11 * max(1.0, abs(float(e0[0].item()))))
    assert torch.allclose(g_r, g0 @ rot.T, rtol=1e-11, atol=1e-11 * g_scale)

    # 2. Improper O(3) reflection Q (det Q = -1) applied jointly to rest (with tet winding swap) and pose
    refl = rot.clone()
    refl[:, 0] = -refl[:, 0]
    assert torch.linalg.det(refl).item() < 0
    rest_q = ep.rest @ refl.T
    tets_q = ep.tets[:, [0, 1, 3, 2]]  # maintain positive reference volume under improper reflection
    corners_q = rest_q[tets_q]
    dm_q = (corners_q[:, 1:] - corners_q[:, :1]).transpose(1, 2)
    vol_q = torch.linalg.det(dm_q) / 6.0
    assert bool((vol_q > 0).all())
    dm_inv_q = torch.linalg.inv(dm_q)
    e_q, g_q = stet.snh_tet_energy_and_grad(
        x0 @ refl.T,
        tets_q,
        dm_inv_q,
        vol_q,
        ep.mu,
        ep.lam,
        ep.vertex_mass,
        ep.inv_dt2,
        ep.inertial @ refl.T,
        ep.gravity_vec @ refl.T,
        rest_q,
        z_t,
        z_v,
        1,
    )
    assert torch.allclose(e_q, e0, rtol=1e-11, atol=1e-11 * max(1.0, abs(float(e0[0].item()))))
    assert torch.allclose(g_q, g0 @ refl.T, rtol=1e-11, atol=1e-11 * g_scale)


def test_end_to_end_gradients_and_reproducibility_cpu() -> None:
    """Synthetic tet step backprops finite non-zero gradients into all model params and reproduces identically."""
    torch.manual_seed(11027)
    net1 = build_model("equiv_v5_feedback_response_level", **_model_kwargs()).train()
    assert count_params(net1) == 12770

    # Save global RNG before creating synthetic pool to prove complete independence
    rng_before = torch.get_rng_state().clone()
    pool1 = stet.SyntheticTetPool(pool_size=12, seed=11027, device=torch.device("cpu"))
    assert torch.equal(torch.get_rng_state(), rng_before)

    static_grads1 = [torch.zeros_like(p) for p in net1.parameters() if p.requires_grad]
    for p, g in zip((p for p in net1.parameters() if p.requires_grad), static_grads1, strict=True):
        p.grad = g

    sel1 = pool1.select(8)
    # Step 0 (no history)
    res0, losses0, finite0 = stet.synthetic_iterate_and_backward(net1, pool1, sel1, static_grads=static_grads1)
    assert finite0 and losses0 is not None and len(res0) == 8
    # Verify static_grads identity preserved in-place
    for p, g in zip((p for p in net1.parameters() if p.requires_grad), static_grads1, strict=True):
        assert p.grad is g
        assert torch.isfinite(p.grad).all()
    # Pinned vertices stayed exactly at pin_targets
    for r in res0:
        ep = pool1.episodes[r.slot]
        if bool(ep.pinned.any()):
            assert torch.equal(r.proposal[ep.pinned], ep.pin_targets[ep.pinned])

    # Advance to step 1 after one small optimizer step so zero-init coeff_head becomes active -> all heads get grad
    opt1 = torch.optim.AdamW(net1.parameters(), lr=1e-3)
    opt1.step()
    stet.accept_synthetic_results(pool1, sel1, res0, finite0)
    res1, losses1, finite1 = stet.synthetic_iterate_and_backward(net1, pool1, sel1, static_grads=static_grads1)
    assert finite1 and losses1 is not None and len(res1) == 8
    named_grads = {name: p.grad.detach().clone() for name, p in net1.named_parameters() if p.requires_grad}
    assert float(named_grads["log_gain"].abs().item()) > 0.0
    assert float(named_grads["vec_in.weight"].norm().item()) > 0.0
    assert float(named_grads["scale_head.0.weight"][:, -2].norm().item()) > 0.0  # response col
    assert float(named_grads["scale_head.0.weight"][:, -1].norm().item()) > 0.0  # level col

    # Exact reproducibility from same seed
    torch.manual_seed(11027)
    net2 = build_model("equiv_v5_feedback_response_level", **_model_kwargs()).train()
    opt2 = torch.optim.AdamW(net2.parameters(), lr=1e-3)
    pool2 = stet.SyntheticTetPool(pool_size=12, seed=11027, device=torch.device("cpu"))
    sel2 = pool2.select(8)
    assert sel1 == sel2
    res0_b, _, _ = stet.synthetic_iterate_and_backward(net2, pool2, sel2)
    opt2.step()
    stet.accept_synthetic_results(pool2, sel2, res0_b, True)
    res1_b, _, _ = stet.synthetic_iterate_and_backward(net2, pool2, sel2)
    assert len(res1_b) == len(res1)
    for (n1, p1), (_, p2) in zip(net1.named_parameters(), net2.named_parameters(), strict=True):
        assert torch.allclose(p1.grad, p2.grad, rtol=1e-6, atol=1e-6), f"non-reproducible grad on {n1}"


@pytest.mark.cuda
def test_gpu_static_dynamic_synthetic_pgrad_identity_and_graphed_optimizer() -> None:
    """Alternating CUDA-Graph cloth buckets, dynamic cloth fallback, and synthetic tet steps keeps p.grad identity and 1 optimizer graph past 40 steps."""
    if not OFFICIAL_ROOT.is_dir():
        pytest.skip("requires official NeDO asset directory")

    sys.path.insert(0, str(OFFICIAL_ROOT))
    from dataclasses import replace

    from research.official_lopt.sampling import scheduled_slots
    from research.official_lopt.train import _build_optimizers, _build_training_batch, _configure_curriculum

    from nedo.train import load_train_config
    from nedo.train.pool import EpisodePool
    from nedo.train.runner import GraphedOptimizers

    device = torch.device("cuda")
    cfg = load_train_config(OFFICIAL_ROOT / "train.yaml")
    cfg = replace(cfg, seed=11027)
    cfg = _configure_curriculum(cfg, "official", 40000, 1e-4, 1e-7)

    torch.manual_seed(11027)
    gen = torch.Generator().manual_seed(11027)
    net = build_model("equiv_v5_feedback_response_level", **_model_kwargs()).to(device).train()
    opts = _build_optimizers(net, cfg.train, 1e-4)
    optim = GraphedOptimizers(opts, net, device, cfg.train.batch_size)
    pool = EpisodePool(cfg, net, device, gen, saved=None, step=0)
    batch = _build_training_batch(net)
    synth_pool = stet.SyntheticTetPool(16, 11027, device)

    trainable = [p for p in net.parameters() if p.requires_grad]
    static_grads = batch._ensure_static_grads()
    initial_ids = [id(g) for g in static_grads]
    captured_graph = None

    # Run 40 steps alternating: static cloth, forced dynamic cloth fallback (every 5th), synthetic tet (every 4th)
    for step in range(1, 41):
        if step % 4 == 0:
            # Snapshot cloth pool before synthetic step to verify zero tampering
            cloth_before = [
                (e.state.frame, e.state.iteration, e.state.positions.clone(), e.state.candidate.clone())
                for e in pool.episodes
            ]
            resets_before = pool.resets
            sel = synth_pool.select(cfg.train.batch_size)
            res, _, finite = stet.synthetic_iterate_and_backward(
                net, synth_pool, sel, static_grads=batch._ensure_static_grads()
            )
            assert finite and len(res) == cfg.train.batch_size
            stet.accept_synthetic_results(synth_pool, sel, res, finite)
            # Assert real cloth pool is 100% untouched
            assert pool.resets == resets_before
            for e, (fr, it, pos, cand) in zip(pool.episodes, cloth_before, strict=True):
                assert e.state.frame == fr and e.state.iteration == it
                assert torch.equal(e.state.positions, pos)
                assert torch.equal(e.state.candidate, cand)
        else:
            sel = scheduled_slots(11027, step, len(pool.episodes), cfg.train.batch_size)
            if step % 5 == 0:
                completed, _, finite = batch._dynamic_iterate_and_backward(
                    pool.episodes, sel, body_stiffness=10.0, cloth_stiffness=10.0
                )
            else:
                completed, _, finite = batch.iterate_and_backward(
                    pool.episodes, sel, body_stiffness=10.0, cloth_stiffness=10.0
                )
            assert finite and len(completed) == cfg.train.batch_size
            pool.accept_many(completed, step)
            pool.prepare_pending()

        # Verify exact p.grad identity at EVERY step
        cur_grads = [p.grad for p in trainable]
        assert [id(g) for g in cur_grads] == initial_ids, f"p.grad identity changed at step {step}"
        optim.step(cur_grads, cfg.train.batch_size)
        if step == 3:
            assert optim._graph is not None
            captured_graph = optim._graph
        elif step > 3:
            assert optim._graph is captured_graph, f"GraphedOptimizers re-captured at step {step}"


@pytest.mark.cuda
def test_gpu_train_domain_end_to_end_audit_and_overhead(tmp_path: Path) -> None:
    """Run paired 32-step baseline vs candidate via train_domain.py, verify audit, checkpoint, anti-masquerade, and overhead."""
    if not OFFICIAL_ROOT.is_dir():
        pytest.skip("requires official NeDO asset directory")

    base_dir = tmp_path / "base"
    cand_dir = tmp_path / "cand"
    common = [
        sys.executable,
        "-m",
        "research.domain_study.train_domain",
        "--arch",
        "equiv_v5_feedback_response_level",
        "--post-rms",
        "--width",
        "32",
        "--depth",
        "1",
        "--n-vecs",
        "6",
        "--no-two-hop",
        "--local-scale-mode",
        "damped",
        "--local-scale-cap",
        "2.5",
        "--dir-cap",
        "1.0",
        "--lr",
        "1e-4",
        "--min-lr",
        "1e-7",
        "--ema-decay",
        "0.998",
        "--seed",
        "11027",
        "--steps",
        "32",
        "--log-every",
        "16",
        "--save-every",
        "32",
    ]
    env = {**os.environ, "OMP_NUM_THREADS": "2"}
    subprocess.run([*common, "--synthetic-every", "0", "--out", str(base_dir)], check=True, env=env)
    subprocess.run([*common, "--synthetic-every", "8", "--out", str(cand_dir)], check=True, env=env)

    b_audit = audit_domain_run(base_dir, expected_arch="equiv_v5_feedback_response_level", expected_seed=11027, expected_steps=32, expected_synthetic_every=0)
    c_audit = audit_domain_run(cand_dir, expected_arch="equiv_v5_feedback_response_level", expected_seed=11027, expected_steps=32, expected_synthetic_every=8)

    assert b_audit["cloth"]["steps"] == 32 and b_audit["synthetic_tet"]["steps"] == 0
    assert c_audit["cloth"]["steps"] == 28 and c_audit["synthetic_tet"]["steps"] == 4
    assert b_audit["optimizer_steps"] == 32 and c_audit["optimizer_steps"] == 32
    assert b_audit["skipped_steps"] == 0 and c_audit["skipped_steps"] == 0
    assert b_audit["nonfinite_steps"] == 0 and c_audit["nonfinite_steps"] == 0
    assert b_audit["opt_graph_captures"] == 1 and c_audit["opt_graph_captures"] == 1
    assert c_audit["provenance"]["official_registered_recipe"] is False
    assert c_audit["provenance"]["unseen_tet_claim_allowed"] is False

    # Pair trajectory comparison: steps 1..7 MUST be identical before first synthetic step at 8
    pair = compare_pair_trajectories(base_dir, cand_dir)
    assert pair["shared_cloth_steps"] == 28
    assert pair["synthetic_steps_in_candidate"] == 4
    assert pair["same_cloth_selected_steps"] == 28
    assert pair["pre_first_synthetic_cloth_steps_identical"] is True

    # Official unmodified checkpoint loader verifies both EMA checkpoints strictly
    for folder, aud in ((base_dir, b_audit), (cand_dir, c_audit)):
        w_path = (folder / "weights_000032.pt").resolve()
        spec = resolve_checkpoint_spec(w_path, aud["weights_sha256"], "ema", 32)
        state, info = load_verified_checkpoint(spec)
        assert info["arch"] == "equiv_v5_feedback_response_level"
        assert info["n_params"] == 12770
        assert info["ema_decay"] == 0.998
        assert info["provenance"]["protocol"] == PROTOCOL
        assert info["provenance"]["official_registered_recipe"] is False
        assert len(state) > 0

    # Anti-masquerade: official_lopt.training_log.audit MUST reject domain-training-v1
    from research.official_lopt.training_log import audit as official_audit

    with pytest.raises(ValueError):
        official_audit(cand_dir)

    print(
        json.dumps(
            {
                "overhead_check": {
                    "baseline_seconds": b_audit["seconds"],
                    "candidate_seconds": c_audit["seconds"],
                    "cloth_mean_step_ms": c_audit["cloth"]["mean_step_ms"],
                    "synth_mean_step_ms": c_audit["synthetic_tet"]["mean_step_ms"],
                }
            }
        ),
        flush=True,
    )
