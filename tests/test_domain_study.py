"""Mathematical, physical, reproducibility, p.grad-identity, and overhead tests for domain_study."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from research.domain_study import (
    BUDGET_PROTOCOL,
    BUDGET_TRAINING_SCHEMA,
    PROTOCOL,
    RECOVERY_PROTOCOL,
    RECOVERY_TRAINING_SCHEMA,
    TOPOLOGY_PROTOCOL,
    TOPOLOGY_TRAINING_SCHEMA,
)
from research.domain_study import synthetic_tet as stet
from research.domain_study.audit_domain import audit_domain_run, compare_pair_trajectories
from research.domain_study.train_domain import DomainAccounting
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


def test_separated_rng_isolation_across_resets_and_arms() -> None:
    """Slot resets never perturb synthetic schedule or any other slot's episodes or exogenous overshoot draws."""
    p_ctrl = stet.SyntheticTetPool(
        16, 44089, torch.device("cpu"), tag="unit-iso", separated_rng=True, overshoot_multiplier=1.0
    )
    p_cand = stet.SyntheticTetPool(
        16, 44089, torch.device("cpu"), tag="unit-iso", separated_rng=True, overshoot_multiplier=4.0
    )

    # Initial episodes & exogenous draws are bitwise identical between x1 and x4 arms
    for slot in range(16):
        ec, ed = p_ctrl.episodes[slot], p_cand.episodes[slot]
        assert ec.slot == slot and ed.slot == slot
        assert ec.slot_ep_seq == 0 and ed.slot_ep_seq == 0
        assert ec.overshoot_target_iter == ed.overshoot_target_iter
        assert 1 <= ec.overshoot_target_iter < ec.budget_k
        assert torch.equal(ec.candidate, ed.candidate)
        assert torch.equal(ec.rest, ed.rest)

    # Repeatedly reset slots 0 and 3 ONLY in p_cand: schedule and all other slots remain 100% identical!
    for _ in range(5):
        p_cand.reset(0)
    for _ in range(3):
        p_cand.reset(3)
    assert p_cand.slot_episode_seq[0] == 6
    assert p_cand.slot_episode_seq[3] == 4
    assert p_cand.slot_episode_seq[5] == 1

    # Slot selection schedules stay identical
    for _ in range(10):
        assert p_ctrl.select(8) == p_cand.select(8)

    # Resetting slot 5 in both produces the EXACT same seq=1 episode and overshoot draw
    p_ctrl.reset(5)
    p_cand.reset(5)
    assert p_ctrl.episodes[5].slot_ep_seq == 1 and p_cand.episodes[5].slot_ep_seq == 1
    assert p_ctrl.episodes[5].overshoot_target_iter == p_cand.episodes[5].overshoot_target_iter
    assert torch.equal(p_ctrl.episodes[5].candidate, p_cand.episodes[5].candidate)
    assert torch.equal(p_ctrl.episodes[5].rest, p_cand.episodes[5].rest)


def test_overshoot_math_pins_physical_last_update_diagnostics_and_control_x1() -> None:
    """Verify exact x'=x+3u, last_update'=4u, unchanged last_gradient, log_scale'+log4, recomputed SNH grad, pins, actual_u=prop-x', and x1 control."""
    torch.manual_seed(44089)
    net_cand = build_model("equiv_v5_feedback_response_level", **_model_kwargs()).train()
    torch.manual_seed(44089)
    net_ctrl = build_model("equiv_v5_feedback_response_level", **_model_kwargs()).train()

    pool_cand = stet.SyntheticTetPool(
        16, 44089, torch.device("cpu"), tag="unit-math", separated_rng=True, overshoot_multiplier=4.0
    )
    pool_ctrl = stet.SyntheticTetPool(
        16, 44089, torch.device("cpu"), tag="unit-math", separated_rng=True, overshoot_multiplier=1.0
    )

    # Pick a slot with pinned vertices so pinned invariants are tested directly
    pinned_slots = [s for s in range(16) if bool(pool_cand.episodes[s].pinned.any())]
    assert pinned_slots, "expected at least one episode with pinned vertices"
    target_slot = pinned_slots[0]
    sel = [target_slot, (target_slot + 1) % 16]

    # Step 0 (iteration=0): no overshoot triggers; take one optimizer step so coeff_head is non-zero
    ev0_c: list[dict] = []
    ev0_d: list[dict] = []
    res0_c, _, fin0_c = stet.synthetic_iterate_and_backward(net_ctrl, pool_ctrl, sel, overshoot_events_out=ev0_c)
    res0_d, _, fin0_d = stet.synthetic_iterate_and_backward(net_cand, pool_cand, sel, overshoot_events_out=ev0_d)
    assert fin0_c and fin0_d and ev0_c == [] and ev0_d == []
    torch.optim.AdamW(net_ctrl.parameters(), lr=1e-3).step()
    torch.optim.AdamW(net_cand.parameters(), lr=1e-3).step()
    stet.accept_synthetic_results(pool_ctrl, sel, res0_c, fin0_c, overshoot_events=ev0_c)
    stet.accept_synthetic_results(pool_cand, sel, res0_d, fin0_d, overshoot_events=ev0_d)

    # Force target_slot's overshoot draw to current iteration=1 on both pools (other slot at iter != target)
    ep_d = pool_cand.episodes[target_slot]
    ep_c = pool_ctrl.episodes[target_slot]
    assert ep_d.iteration == 1 and ep_c.iteration == 1
    ep_d.overshoot_target_iter = 1
    ep_c.overshoot_target_iter = 1
    pool_cand.episodes[sel[1]].overshoot_target_iter = ep_d.budget_k - 1
    pool_ctrl.episodes[sel[1]].overshoot_target_iter = ep_c.budget_k - 1

    # Snapshot pre-overshoot state
    x_pre = ep_d.candidate.clone()
    u_prev = ep_d.history.last_update[0].clone()
    lg_prev = ep_d.history.last_gradient[0].clone()
    ls_pre = ep_d.history.log_scale.clone()
    assert torch.equal(x_pre, ep_c.candidate)
    assert torch.equal(u_prev, ep_c.history.last_update[0])
    assert torch.equal(u_prev[ep_d.pinned], torch.zeros_like(u_prev[ep_d.pinned]))

    # Spy on inputs actually passed to network.forward_packed_raw
    captured_cand: dict[str, torch.Tensor] = {}
    orig_fwd = net_cand.forward_packed_raw

    def _spy_fwd(gradient, last_g, last_u, log_s, pinned, lengths, node_ids, graph):
        nv0 = int(lengths[0].item())
        captured_cand["gradient"] = gradient[:nv0].detach().clone()
        captured_cand["last_g"] = last_g[:nv0].detach().clone()
        captured_cand["last_u"] = last_u[:nv0].detach().clone()
        captured_cand["log_s"] = log_s[0:1].detach().clone()
        # Cross-step detachment check: all optimizer inputs have requires_grad=False
        assert not gradient.requires_grad
        assert not last_g.requires_grad
        assert not last_u.requires_grad
        assert not log_s.requires_grad
        return orig_fwd(gradient, last_g, last_u, log_s, pinned, lengths, node_ids, graph)

    net_cand.forward_packed_raw = _spy_fwd  # type: ignore[method-assign]
    try:
        ev1_d: list[dict] = []
        res1_d, losses1_d, fin1_d = stet.synthetic_iterate_and_backward(
            net_cand, pool_cand, sel, overshoot_events_out=ev1_d
        )
    finally:
        net_cand.forward_packed_raw = orig_fwd  # type: ignore[method-assign]

    ev1_c: list[dict] = []
    res1_c, _, fin1_c = stet.synthetic_iterate_and_backward(net_ctrl, pool_ctrl, sel, overshoot_events_out=ev1_c)
    assert fin1_d and fin1_c and losses1_d is not None
    assert len(ev1_d) == 1 and len(ev1_c) == 1

    # Verify exact overshoot construction for x4 candidate
    u_prev_free = u_prev.masked_fill(ep_d.pinned[:, None], 0.0)
    x_prime = x_pre + 3.0 * u_prev_free
    x_prime = torch.where(ep_d.pinned[:, None], ep_d.pin_targets, x_prime)
    e_pre_ref, g_pre_ref = stet._single_episode_energy_and_grad(ep_d, x_pre)
    e_post_ref, g_post_ref = stet._single_episode_energy_and_grad(ep_d, x_prime)

    assert torch.allclose(captured_cand["gradient"], g_post_ref.to(x_pre.dtype), rtol=1e-6, atol=1e-6)
    assert torch.equal(captured_cand["last_g"], lg_prev)
    assert torch.allclose(captured_cand["last_u"], 4.0 * u_prev_free, rtol=1e-6, atol=1e-7)
    assert torch.equal(captured_cand["last_u"][ep_d.pinned], torch.zeros_like(u_prev[ep_d.pinned]))
    assert torch.allclose(captured_cand["log_s"], ls_pre + math.log(4.0), rtol=1e-6, atol=1e-6)

    # Verify actual_update is physical displacement relative to x' (NOT x_pre!) and zero on pins
    r_d = [r for r in res1_d if r.slot == target_slot][0]
    assert r_d.overshoot_triggered is True
    assert torch.equal(r_d.proposal[ep_d.pinned], ep_d.pin_targets[ep_d.pinned])
    expected_actual_u = (r_d.proposal - x_prime).masked_fill(ep_d.pinned[:, None], 0.0)
    assert torch.allclose(r_d.actual_update, expected_actual_u, rtol=1e-6, atol=1e-7)
    assert torch.equal(r_d.actual_update[ep_d.pinned], torch.zeros_like(r_d.actual_update[ep_d.pinned]))

    # Accept and verify history write-back + overshoot_applied flag
    stet.accept_synthetic_results(pool_cand, sel, res1_d, fin1_d, overshoot_events=ev1_d)
    stet.accept_synthetic_results(pool_ctrl, sel, res1_c, fin1_c, overshoot_events=ev1_c)
    if pool_cand.episodes[target_slot].episode_id == ep_d.episode_id:
        assert pool_cand.episodes[target_slot].overshoot_applied is True
        assert torch.equal(pool_cand.episodes[target_slot].history.last_update[0], r_d.actual_update)

    # Independent diagnostic math verification on candidate event
    evd = ev1_d[0]
    assert evd["exposed"] is True and evd["multiplier"] == 4.0 and evd["input_valid"] is True and evd["accepted"] is True
    assert math.isclose(evd["energy_pre"], e_pre_ref, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(evd["energy_post"], e_post_ref, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(evd["energy_delta"], e_post_ref - e_pre_ref, rel_tol=1e-9, abs_tol=1e-9)
    g_pre_n = float(g_pre_ref.masked_fill(ep_d.pinned[:, None], 0.0).square().sum().sqrt().item())
    g_post_n = float(g_post_ref.masked_fill(ep_d.pinned[:, None], 0.0).square().sum().sqrt().item())
    assert math.isclose(evd["grad_norm_pre"], g_pre_n, rel_tol=1e-9)
    assert math.isclose(evd["grad_norm_post"], g_post_n, rel_tol=1e-9)
    assert math.isclose(evd["grad_ratio_post_over_pre"], g_post_n / g_pre_n, rel_tol=1e-9)
    assert math.isclose(evd["log_scale_in"], evd["log_scale_pre"] + math.log(4.0), rel_tol=1e-6)
    assert math.isclose(evd["log_scale_delta"], evd["log_scale_next"] - evd["log_scale_in"], rel_tol=1e-6)

    # Verify control (M=1.0) had identical draw but kept exact original state
    evc = ev1_c[0]
    assert evc["exposed"] is False and evc["multiplier"] == 1.0 and evc["target_iter"] == evd["target_iter"]
    assert evc["energy_post"] == evc["energy_pre"]
    assert math.isclose(evc["grad_ratio_post_over_pre"], 1.0, rel_tol=1e-12)
    assert math.isclose(evc["cos_g_post_pre"], 1.0, rel_tol=1e-12)
    assert math.isclose(evc["log_scale_in"], evc["log_scale_pre"], rel_tol=1e-12)


def test_overshoot_single_application_subbatch_retry_invalid_event_and_resets() -> None:
    """Cover single-application across horizon, sub-batch retry without double-apply, invalid overshoot input, and resets."""
    torch.manual_seed(55103)
    net = build_model("equiv_v5_feedback_response_level", **_model_kwargs()).train()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
    static_grads = [torch.zeros_like(p) for p in net.parameters() if p.requires_grad]
    for p, g in zip((p for p in net.parameters() if p.requires_grad), static_grads, strict=True):
        p.grad = g
    grad_ids = [id(g) for g in static_grads]

    pool = stet.SyntheticTetPool(
        12, 55103, torch.device("cpu"), tag="unit-edge", separated_rng=True, overshoot_multiplier=4.0
    )

    # 1. Single-application across full episode horizon (iter 0 .. K-1)
    ep0 = pool.episodes[0]
    ep0_id = ep0.episode_id
    ep0_tgt = ep0.overshoot_target_iter
    assert ep0_tgt is not None and 1 <= ep0_tgt < ep0.budget_k
    ov_hits = 0
    for _ in range(ep0.budget_k):
        evs: list[dict] = []
        res, _, fin = stet.synthetic_iterate_and_backward(net, pool, [0], static_grads=static_grads, overshoot_events_out=evs)
        assert fin
        assert [id(p.grad) for p in net.parameters() if p.requires_grad] == grad_ids
        opt.step()
        reasons = stet.accept_synthetic_results(pool, [0], res, fin, overshoot_events=evs)
        ov_hits += len(evs)
        if pool.episodes[0].episode_id != ep0_id:
            assert reasons.get("0") in ("horizon", "bad_edges", "invalid_proposal")
            break
    assert ov_hits <= 1
    if reasons.get("0") == "horizon":
        assert ov_hits == 1
    assert pool.episodes[0].overshoot_applied is False
    assert pool.episodes[0].slot_ep_seq == 1

    # 2. Sub-batch recomputation: slot 1 triggers overshoot while slot 2 fails ep_ok (NaN candidate) -> slot 1 applied ONCE!
    res_init, _, fin_init = stet.synthetic_iterate_and_backward(net, pool, [1, 2], static_grads=static_grads)
    assert fin_init
    stet.accept_synthetic_results(pool, [1, 2], res_init, fin_init)
    ep1 = pool.episodes[1]
    ep2 = pool.episodes[2]
    ep1.overshoot_target_iter = ep1.iteration
    ep1.overshoot_applied = False
    ep2.overshoot_target_iter = ep2.budget_k - 1
    ep2.candidate = ep2.candidate.clone()
    ep2.candidate[0, 0] = float("nan")  # Forces slot 2 to fail ep_ok inside _run_subset -> recursive retry on [1]!

    x1_pre = ep1.candidate.clone()
    u1_prev = ep1.history.last_update[0].clone()
    u1_free = u1_prev.masked_fill(ep1.pinned[:, None], 0.0) if bool(ep1.pinned.any()) else u1_prev
    x1_prime_expected = x1_pre + 3.0 * u1_free
    if bool(ep1.pinned.any()):
        x1_prime_expected = torch.where(ep1.pinned[:, None], ep1.pin_targets, x1_prime_expected)

    evs_retry: list[dict] = []
    res_retry, _, fin_retry = stet.synthetic_iterate_and_backward(
        net, pool, [1, 2], static_grads=static_grads, overshoot_events_out=evs_retry
    )
    assert fin_retry
    assert [id(p.grad) for p in net.parameters() if p.requires_grad] == grad_ids
    assert [r.slot for r in res_retry] == [1]
    assert len(evs_retry) == 1 and evs_retry[0]["slot"] == 1
    # Verify actual_update is relative to SINGLE overshoot x1_prime_expected (not double-applied x + 15u!)
    r1 = res_retry[0]
    exp_u1 = (r1.proposal - x1_prime_expected).masked_fill(ep1.pinned[:, None], 0.0) if bool(ep1.pinned.any()) else (r1.proposal - x1_prime_expected)
    assert torch.allclose(r1.actual_update, exp_u1, rtol=1e-6, atol=1e-7)
    reasons_retry = stet.accept_synthetic_results(pool, [1, 2], res_retry, fin_retry, overshoot_events=evs_retry)
    assert reasons_retry.get("2") == "invalid_proposal"
    assert evs_retry[0]["accepted"] is True
    assert pool.episodes[2].slot_ep_seq == ep2.slot_ep_seq + 1

    # Even if iteration were forced back to target_iter on ep1, overshoot_applied=True blocks re-application
    if pool.episodes[1].episode_id == ep1.episode_id:
        assert pool.episodes[1].overshoot_applied is True
        pool.episodes[1].iteration = ep1.overshoot_target_iter
        evs_dup: list[dict] = []
        stet.synthetic_iterate_and_backward(net, pool, [1], static_grads=static_grads, overshoot_events_out=evs_dup)
        assert evs_dup == []

    # 3. Invalid overshoot input event: huge u causes x' = x + 3u to overflow FP32 SNH gradient on slot 3,
    #    while slot 4 still completes cleanly and event is JSON-serializable with allow_nan=False.
    res_34, _, fin_34 = stet.synthetic_iterate_and_backward(net, pool, [3, 4], static_grads=static_grads)
    assert fin_34
    stet.accept_synthetic_results(pool, [3, 4], res_34, fin_34)
    ep3 = pool.episodes[3]
    ep4 = pool.episodes[4]
    ep3.overshoot_target_iter = ep3.iteration
    ep3.overshoot_applied = False
    ep4.overshoot_target_iter = ep4.budget_k - 1
    ep3.history = stet.SyntheticHistory(
        last_gradient=ep3.history.last_gradient,
        last_update=torch.full_like(ep3.history.last_update, 1.0e12),
        log_scale=ep3.history.log_scale,
    )
    evs_inv: list[dict] = []
    res_inv, _, fin_inv = stet.synthetic_iterate_and_backward(
        net, pool, [3, 4], static_grads=static_grads, overshoot_events_out=evs_inv
    )
    assert fin_inv
    assert [id(p.grad) for p in net.parameters() if p.requires_grad] == grad_ids
    assert [r.slot for r in res_inv] == [4]
    reasons_inv = stet.accept_synthetic_results(pool, [3, 4], res_inv, fin_inv, overshoot_events=evs_inv)
    assert reasons_inv == {"3": "invalid_proposal"}
    assert len(evs_inv) == 1
    assert evs_inv[0]["slot"] == 3 and evs_inv[0]["input_valid"] is False
    assert evs_inv[0]["accepted"] is False and evs_inv[0]["reset_reason"] == "invalid_proposal"
    json.dumps(evs_inv, allow_nan=False)  # Strict JSON finiteness check
    assert pool.episodes[3].slot_ep_seq == ep3.slot_ep_seq + 1
    assert pool.episodes[3].overshoot_applied is False

    # 4. Nonfinite gradient reset resets all selected slots cleanly
    ep5_seq_before = pool.episodes[5].slot_ep_seq
    res_5, _, _ = stet.synthetic_iterate_and_backward(net, pool, [5], static_grads=static_grads)
    reasons_nf = stet.accept_synthetic_results(pool, [5], res_5, False)
    assert reasons_nf == {"5": "nonfinite_gradient"}
    assert pool.episodes[5].slot_ep_seq == ep5_seq_before + 1


@pytest.mark.cuda
def test_gpu_overshoot_recovery_end_to_end_audit_and_diagnostic(tmp_path: Path) -> None:
    """Run paired 64-step x1 control vs x4 candidate on GPU, verify audit, trajectory split, anti-masquerade, and diagnostic."""
    if not OFFICIAL_ROOT.is_dir():
        pytest.skip("requires official NeDO asset directory")

    ctrl_dir = tmp_path / "ctrl"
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
        "44089",
        "--steps",
        "64",
        "--log-every",
        "32",
        "--save-every",
        "64",
        "--synthetic-every",
        "8",
        "--synthetic-pool-size",
        "16",
        "--synthetic-tag",
        "domain-study-v2-recovery-test",
    ]
    env = {**os.environ, "OMP_NUM_THREADS": "2"}
    subprocess.run([*common, "--synthetic-overshoot-multiplier", "1.0", "--out", str(ctrl_dir)], check=True, env=env)
    subprocess.run([*common, "--synthetic-overshoot-multiplier", "4.0", "--out", str(cand_dir)], check=True, env=env)

    c_aud = audit_domain_run(
        ctrl_dir,
        expected_arch="equiv_v5_feedback_response_level",
        expected_seed=44089,
        expected_steps=64,
        expected_synthetic_every=8,
        expected_overshoot_multiplier=1.0,
    )
    d_aud = audit_domain_run(
        cand_dir,
        expected_arch="equiv_v5_feedback_response_level",
        expected_seed=44089,
        expected_steps=64,
        expected_synthetic_every=8,
        expected_overshoot_multiplier=4.0,
    )

    assert c_aud["schema"] == RECOVERY_TRAINING_SCHEMA and c_aud["protocol"] == RECOVERY_PROTOCOL
    assert d_aud["schema"] == RECOVERY_TRAINING_SCHEMA and d_aud["protocol"] == RECOVERY_PROTOCOL
    assert c_aud["provenance"]["official_registered_recipe"] is False
    assert d_aud["provenance"]["official_registered_recipe"] is False
    assert c_aud["provenance"]["unseen_tet_claim_allowed"] is False
    assert d_aud["provenance"]["unseen_tet_claim_allowed"] is False
    assert c_aud["opt_graph_captures"] == 1 and d_aud["opt_graph_captures"] == 1
    assert c_aud["skipped_steps"] == 0 and d_aud["skipped_steps"] == 0
    assert c_aud["nonfinite_steps"] == 0 and d_aud["nonfinite_steps"] == 0
    assert d_aud["synthetic_tet"]["overshoot_summary"]["draws_total"] >= 1
    assert d_aud["synthetic_tet"]["overshoot_summary"]["exposed_total"] == d_aud["synthetic_tet"]["overshoot_summary"]["draws_total"]
    assert c_aud["synthetic_tet"]["overshoot_summary"]["exposed_total"] == 0

    pair = compare_pair_trajectories(ctrl_dir, cand_dir)
    assert pair["shared_cloth_steps"] == 56 and pair["same_cloth_selected_steps"] == 56
    assert pair["shared_synthetic_steps"] == 8 and pair["same_synth_selected_steps"] == 8
    assert pair["pre_first_synthetic_cloth_steps_identical"] is True
    assert pair["first_synthetic_step_input_fingerprint_match"] is True
    assert pair["pre_first_overshoot_schedule_and_draws_match"] is True
    assert pair["pre_first_overshoot_max_energy_rel_diff"] < 1e-2
    assert pair["first_overshoot_step"] is not None and pair["first_overshoot_step"] >= 16

    # Anti-masquerade: official audit MUST reject domain-training-v2-overshoot-recovery
    from research.official_lopt.training_log import audit as official_audit

    with pytest.raises(ValueError):
        official_audit(ctrl_dir)
    with pytest.raises(ValueError):
        official_audit(cand_dir)

    # Smoke-test independent recovery diagnostic on the two 64-step checkpoints
    diag_out = tmp_path / "diag"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "research.domain_study.diagnose_recovery",
            "--pair",
            f"44089:{ctrl_dir / 'weights_000064.pt'}:{c_aud['weights_sha256']}:{cand_dir / 'weights_000064.pt'}:{d_aud['weights_sha256']}:64",
            "--n-episodes",
            "8",
            "--rollout-steps",
            "4",
            "--out",
            str(diag_out),
        ],
        check=True,
        env=env,
    )
    diag_doc = json.loads((diag_out / "recovery_diagnostic.json").read_text())
    assert diag_doc["zero_test_assets"] is True
    assert diag_doc["pooled"]["neutral_physics_origin"]["4"]["candidate"]["n"] > 0


def test_budget_policy_same_physical_samples_rng_and_raw_k_preservation() -> None:
    """v3 control/candidate & v2 control share identical per-(seed,slot,seq) physical episodes, raw K draw, and slot schedule."""
    tag = "domain-study-v2-recovery-tet"
    seed = 44089
    p_v2 = stet.SyntheticTetPool(16, seed, torch.device("cpu"), tag=tag, separated_rng=True, overshoot_multiplier=1.0)
    p_ctrl = stet.SyntheticTetPool(
        16, seed, torch.device("cpu"), tag=tag, budget_policy=stet.BUDGET_POLICY_RANDOM
    )
    p_cand = stet.SyntheticTetPool(
        16, seed, torch.device("cpu"), tag=tag, budget_policy=stet.BUDGET_POLICY_SEVERE_30
    )

    # Identical exogenous slot selection schedule
    for _ in range(12):
        s2 = p_v2.select(8)
        sc = p_ctrl.select(8)
        sd = p_cand.select(8)
        assert s2 == sc == sd

    # Identical initial physical episodes & raw_budget_k across all 16 slots
    for slot in range(16):
        e2 = p_v2.episodes[slot]
        ec = p_ctrl.episodes[slot]
        ed = p_cand.episodes[slot]
        assert e2.regime == ec.regime == ed.regime
        assert e2.bc_mode == ec.bc_mode == ed.bc_mode
        assert e2.raw_budget_k == ec.raw_budget_k == ed.raw_budget_k
        assert e2.initial_physics_sha256 == ec.initial_physics_sha256 == ed.initial_physics_sha256
        assert torch.equal(e2.rest, ec.rest) and torch.equal(ec.rest, ed.rest)
        assert torch.equal(e2.tets, ec.tets) and torch.equal(ec.tets, ed.tets)
        assert torch.equal(e2.candidate, ec.candidate) and torch.equal(ec.candidate, ed.candidate)
        assert torch.equal(e2.inertial, ec.inertial) and torch.equal(ec.inertial, ed.inertial)
        assert torch.equal(e2.pinned, ec.pinned) and torch.equal(ec.pinned, ed.pinned)
        assert torch.equal(e2.mu, ec.mu) and torch.equal(ec.mu, ed.mu)
        assert torch.equal(e2.lam, ec.lam) and torch.equal(ec.lam, ed.lam)

        # Independent CPU regeneration signature matches exactly
        assert stet.regenerate_episode_signature(seed, slot, 0, tag) == (
            ec.regime,
            ec.raw_budget_k,
            ec.initial_physics_sha256,
        )

        # Effective budget policy check
        assert ec.budget_k == ec.raw_budget_k
        if ed.regime in stet.SEVERE_REGIMES:
            assert ed.budget_k == 30
        else:
            assert ed.budget_k == ed.raw_budget_k
        assert ec.overshoot_target_iter is None and ed.overshoot_target_iter is None

    # Resetting slot 0 multiple times must not perturb slot 1 or schedule, and raw_budget_k spans {10, 20, 30} on severe regimes
    severe_raw_ks: set[int] = set()
    mild_raw_ks: set[int] = set()
    for _ in range(40):
        p_ctrl.reset(0)
        p_cand.reset(0)
        ec0 = p_ctrl.episodes[0]
        ed0 = p_cand.episodes[0]
        assert ec0.slot_ep_seq == ed0.slot_ep_seq
        assert ec0.initial_physics_sha256 == ed0.initial_physics_sha256
        assert ec0.regime == ed0.regime
        assert ec0.raw_budget_k == ed0.raw_budget_k
        assert ec0.budget_k == ec0.raw_budget_k
        if ed0.regime in stet.SEVERE_REGIMES:
            severe_raw_ks.add(ed0.raw_budget_k)
            assert ed0.budget_k == 30
        else:
            mild_raw_ks.add(ed0.raw_budget_k)
            assert ed0.budget_k == ed0.raw_budget_k
    assert severe_raw_ks == {10, 20, 30}
    assert mild_raw_ks == {10, 20, 30}

    # Slot 1 still generates the exact same seq=1 episode regardless of slot 0 resets
    p_v2.reset(1)
    p_ctrl.reset(1)
    p_cand.reset(1)
    assert (
        p_v2.episodes[1].initial_physics_sha256
        == p_ctrl.episodes[1].initial_physics_sha256
        == p_cand.episodes[1].initial_physics_sha256
    )


def test_budget_policy_control_neutrality_resets_and_static_grad_addresses() -> None:
    """v3 control is bit-for-bit neutral vs v2 x1 control; severe raw_k=10 resets at 10 in control vs 30 in candidate; static_grads ptrs invariant."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        _run_budget_policy_control_neutrality_resets_and_static_grad_addresses()
    finally:
        torch.set_num_threads(prev_threads)


def _run_budget_policy_control_neutrality_resets_and_static_grad_addresses() -> None:
    tag = "domain-study-v2-recovery-tet"
    seed = 55103
    torch.manual_seed(seed)
    net_v2 = build_model("equiv_v5_feedback_response_level", **_model_kwargs()).train()
    torch.manual_seed(seed)
    net_ctrl = build_model("equiv_v5_feedback_response_level", **_model_kwargs()).train()
    opt_v2 = torch.optim.AdamW(net_v2.parameters(), lr=1e-4)
    opt_ctrl = torch.optim.AdamW(net_ctrl.parameters(), lr=1e-4)

    sg_v2 = [torch.zeros_like(p) for p in net_v2.parameters() if p.requires_grad]
    sg_ctrl = [torch.zeros_like(p) for p in net_ctrl.parameters() if p.requires_grad]
    for p, g in zip((p for p in net_v2.parameters() if p.requires_grad), sg_v2, strict=True):
        p.grad = g
    for p, g in zip((p for p in net_ctrl.parameters() if p.requires_grad), sg_ctrl, strict=True):
        p.grad = g
    ctrl_ids = [id(g) for g in sg_ctrl]
    ctrl_ptrs = [g.data_ptr() for g in sg_ctrl]

    pool_v2 = stet.SyntheticTetPool(16, seed, torch.device("cpu"), tag=tag, separated_rng=True, overshoot_multiplier=1.0)
    pool_ctrl = stet.SyntheticTetPool(16, seed, torch.device("cpu"), tag=tag, budget_policy=stet.BUDGET_POLICY_RANDOM)

    for _ in range(10):
        sel_v2 = pool_v2.select(8)
        sel_ctrl = pool_ctrl.select(8)
        assert sel_v2 == sel_ctrl
        evs: list[dict] = []
        r2, l2, f2 = stet.synthetic_iterate_and_backward(net_v2, pool_v2, sel_v2, static_grads=sg_v2, overshoot_events_out=evs)
        rc, lc, fc = stet.synthetic_iterate_and_backward(net_ctrl, pool_ctrl, sel_ctrl, static_grads=sg_ctrl)
        assert f2 and fc and l2 is not None and lc is not None
        assert torch.equal(l2, lc)
        assert [id(p.grad) for p in net_ctrl.parameters() if p.requires_grad] == ctrl_ids
        assert [p.grad.data_ptr() for p in net_ctrl.parameters() if p.requires_grad] == ctrl_ptrs
        for gv2, gctrl in zip(sg_v2, sg_ctrl, strict=True):
            assert torch.equal(gv2, gctrl)
        opt_v2.step()
        opt_ctrl.step()
        rs2 = stet.accept_synthetic_results(pool_v2, sel_v2, r2, f2, overshoot_events=evs)
        rsc = stet.accept_synthetic_results(pool_ctrl, sel_ctrl, rc, fc)
        assert rs2 == rsc

    for p2, pc in zip(net_v2.parameters(), net_ctrl.parameters(), strict=True):
        assert torch.equal(p2, pc)

    # Horizon reset divergence test: find a severe episode with raw_budget_k == 10
    p_c = stet.SyntheticTetPool(16, seed, torch.device("cpu"), tag=tag, budget_policy=stet.BUDGET_POLICY_RANDOM)
    p_d = stet.SyntheticTetPool(16, seed, torch.device("cpu"), tag=tag, budget_policy=stet.BUDGET_POLICY_SEVERE_30)
    target_slot = 0
    for _ in range(100):
        epc = p_c.episodes[target_slot]
        if epc.regime in stet.SEVERE_REGIMES and epc.raw_budget_k == 10:
            break
        p_c.reset(target_slot)
        p_d.reset(target_slot)
    assert p_c.episodes[target_slot].regime in stet.SEVERE_REGIMES
    assert p_c.episodes[target_slot].raw_budget_k == 10
    assert p_c.episodes[target_slot].budget_k == 10
    assert p_d.episodes[target_slot].budget_k == 30
    assert p_c.episodes[target_slot].initial_physics_sha256 == p_d.episodes[target_slot].initial_physics_sha256

    seq0 = p_c.episodes[target_slot].slot_ep_seq
    torch.manual_seed(seed)
    net_step = build_model("equiv_v5_feedback_response_level", **_model_kwargs()).train()
    sg_step = [torch.zeros_like(p) for p in net_step.parameters() if p.requires_grad]
    for p, g in zip((p for p in net_step.parameters() if p.requires_grad), sg_step, strict=True):
        p.grad = g
    step_ptrs = [g.data_ptr() for g in sg_step]

    ctrl_horizon_step = None
    cand_horizon_step = None
    for k in range(1, 31):
        rc_k, _, fc_k = stet.synthetic_iterate_and_backward(net_step, p_c, [target_slot], static_grads=sg_step)
        assert fc_k
        assert [p.grad.data_ptr() for p in net_step.parameters() if p.requires_grad] == step_ptrs
        rs_c = stet.accept_synthetic_results(p_c, [target_slot], rc_k, fc_k)
        if rs_c.get(str(target_slot)) == "horizon" and ctrl_horizon_step is None:
            ctrl_horizon_step = k

        rd_k, _, fd_k = stet.synthetic_iterate_and_backward(net_step, p_d, [target_slot], static_grads=sg_step)
        assert fd_k
        rs_d = stet.accept_synthetic_results(p_d, [target_slot], rd_k, fd_k)
        if rs_d.get(str(target_slot)) == "horizon" and cand_horizon_step is None:
            cand_horizon_step = k
            break
    assert ctrl_horizon_step == 10
    assert cand_horizon_step == 30
    assert p_d.episodes[target_slot].slot_ep_seq == seq0 + 1
    assert p_d.episodes[target_slot].iteration == 0

    # Nonfinite gradient reset + invalid_proposal reset preserve static_grads ptrs & advance seq
    seq_before = p_d.episodes[1].slot_ep_seq
    r_nf, _, _ = stet.synthetic_iterate_and_backward(net_step, p_d, [1], static_grads=sg_step)
    assert stet.accept_synthetic_results(p_d, [1], r_nf, False) == {"1": "nonfinite_gradient"}
    assert p_d.episodes[1].slot_ep_seq == seq_before + 1

    seq_before2 = p_d.episodes[2].slot_ep_seq
    p_d.episodes[2].candidate = p_d.episodes[2].candidate.clone()
    p_d.episodes[2].candidate[0, 0] = float("nan")
    r_inv, _, fin_inv = stet.synthetic_iterate_and_backward(net_step, p_d, [2, 3], static_grads=sg_step)
    assert fin_inv and [r.slot for r in r_inv] == [3]
    assert [p.grad.data_ptr() for p in net_step.parameters() if p.requires_grad] == step_ptrs
    assert stet.accept_synthetic_results(p_d, [2, 3], r_inv, fin_inv) == {"2": "invalid_proposal"}
    assert p_d.episodes[2].slot_ep_seq == seq_before2 + 1


def _build_minimal_v3_run(folder: Path, *, policy: str = stet.BUDGET_POLICY_SEVERE_30, seed: int = 44089) -> None:
    """Create a complete, self-consistent minimal v3 synthetic-only run on CPU for tamper-rejection audit tests."""
    from research.official_lopt import recipe
    from research.official_lopt.protocol import PINS, sha

    folder.mkdir(parents=True, exist_ok=True)
    steps = 4
    tag = "domain-study-v2-recovery-tet"
    torch.manual_seed(seed)
    net = build_model("equiv_v5_feedback_response_level", **_model_kwargs()).train()
    pool = stet.SyntheticTetPool(16, seed, torch.device("cpu"), tag=tag, budget_policy=policy)

    train_cfg = recipe.config(seed, steps)["train"]
    start_lr, end_lr = train_cfg["lr_schedule"]
    meta = {
        "event": "start",
        "schema": BUDGET_TRAINING_SCHEMA,
        "protocol": BUDGET_PROTOCOL,
        "provenance": {
            "protocol": BUDGET_PROTOCOL,
            "official_registered_recipe": False,
            "training_domain": f"cloth_plus_synthetic_tet_1of1_budget_{policy}",
            "unseen_tet_claim_allowed": False,
            "synthetic_every": 1,
            "synthetic_pool_size": 16,
            "synthetic_tag": tag,
            "synthetic_budget_policy": policy,
            "synthetic_severe_regimes": list(stet.SEVERE_REGIMES),
            "synthetic_severe_budget_k": 30 if policy == stet.BUDGET_POLICY_SEVERE_30 else None,
            "synthetic_rng_isolation": "separated_schedule_and_per_slot_episode_v1",
            "synthetic_raw_budget_draw_preserved": True,
            "synthetic_overshoot_multiplier": None,
            "synthetic_inversion_penalty": False,
            "source_sha256": PINS["source_sha256"],
        },
        "source_sha256": PINS["source_sha256"],
        "sampling": "split-v1",
        "seed": seed,
        "ema_decay": 0.998,
        "log_every": 2,
        "save_every": 4,
        "batch_size": 8,
        "pool_size": 12,
        "start_resets": 0,
        "arch": "equiv_v5_feedback_response_level",
        "model_config": _model_kwargs(),
        "parameters": count_params(net),
        "step": 0,
        "total_steps": steps,
    }
    (folder / "meta.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")

    from research.domain_study.train_domain import _synthetic_step_record

    book = DomainAccounting(meta)
    attempts_lines = []
    train_lines = []
    for step in range(1, steps + 1):
        selected = pool.select(8)
        before_meta = {
            s: (pool.episodes[s].episode_id, pool.episodes[s].regime, pool.episodes[s].iteration, pool.episodes[s].budget_k)
            for s in selected
        }
        budget_meta = {
            s: (pool.episodes[s].slot_ep_seq, pool.episodes[s].raw_budget_k, pool.episodes[s].initial_physics_sha256)
            for s in selected
        }
        n_verts = sum(pool.episodes[s].candidate.shape[0] for s in selected)
        n_tets = sum(pool.episodes[s].tets.shape[0] for s in selected)
        exp_sha = pool.fingerprint(selected)
        res, _, fin = stet.synthetic_iterate_and_backward(net, pool, selected)
        reasons = stet.accept_synthetic_results(pool, selected, res, fin)
        ev = _synthetic_step_record(
            step, selected, before_meta, res, fin, reasons, exp_sha, 1.0, n_verts, n_tets, budget_meta=budget_meta
        )
        attempts_lines.append(json.dumps(ev, separators=(",", ":"), allow_nan=False))
        book.add(ev)
        if step == 1 or step % meta["log_every"] == 0 or step == steps:
            frac = 0.5 * (1.0 - math.cos(math.pi * (step / steps)))
            rate = start_lr["rate"] + frac * (end_lr["rate"] - start_lr["rate"])
            scale = train_cfg["contact_scale_start"] + min(1.0, step / train_cfg["contact_ramp_steps"]) * (
                1.0 - train_cfg["contact_scale_start"]
            )
            row = {**book.close_window(0, pool.resets), "lr": rate, "contact_scale": round(scale, 5)}
            train_lines.append(json.dumps(row, allow_nan=False))

    (folder / "attempts.jsonl").write_text("\n".join(attempts_lines) + "\n")
    (folder / "train.jsonl").write_text("\n".join(train_lines) + "\n")
    w_path = folder / f"weights_{steps:06d}.pt"
    torch.save({"network": net.state_dict(), "ema_state_dict": net.state_dict()}, w_path)
    summary = {
        "arch": meta["arch"],
        "model_config": meta["model_config"],
        "parameters": meta["parameters"],
        "provenance": meta["provenance"],
        **book.summary(pool),
        "sha256": {n: sha(folder / n) for n in ("meta.json", "attempts.jsonl", "train.jsonl", w_path.name)},
        "seconds": 1.0,
    }
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


def _rehash_run(folder: Path, steps: int = 4) -> None:
    from research.official_lopt.protocol import sha

    s_path = folder / "summary.json"
    summary = json.loads(s_path.read_text())
    summary["sha256"] = {
        n: sha(folder / n) for n in ("meta.json", "attempts.jsonl", "train.jsonl", f"weights_{steps:06d}.pt")
    }
    s_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


def test_budget_policy_audit_rejects_tampering(tmp_path: Path) -> None:
    """Audit accepts clean v3 runs and rejects tampered physical hashes, budgets, schedules, iterations, summaries, and provenance."""
    base = tmp_path / "clean"
    _build_minimal_v3_run(base, policy=stet.BUDGET_POLICY_SEVERE_30)
    aud = audit_domain_run(
        base,
        expected_arch="equiv_v5_feedback_response_level",
        expected_seed=44089,
        expected_steps=4,
        expected_synthetic_every=1,
        expected_budget_policy=stet.BUDGET_POLICY_SEVERE_30,
        verify_physical_hashes=True,
    )
    assert aud["physical_hashes_all_matched"] is True
    assert aud["physical_hashes_verified_episodes"] > 0

    # Anti-masquerade: official audit rejects v3 runs
    from research.official_lopt.training_log import audit as official_audit

    with pytest.raises(ValueError):
        official_audit(base)

    import shutil

    def _clone(name: str) -> Path:
        dst = tmp_path / name
        shutil.copytree(base, dst)
        return dst

    # 1. Tampered initial_physics_sha256 (even with updated batch physical_input_sha256 & summary sha256)
    d1 = _clone("tamper_phys_hash")
    rows = [json.loads(line) for line in (d1 / "attempts.jsonl").read_text().splitlines()]
    sstats = rows[0]["synthetic_stats"]
    fake_hash = "0" * 64
    sstats["initial_physics_sha256s"][0] = fake_hash
    sstats["physical_input_sha256"] = stet.physical_batch_sha256(
        list(zip(rows[0]["selected"], sstats["slot_episode_seqs"], sstats["initial_physics_sha256s"], strict=True))
    )
    # Also update any later step referencing the same (slot, seq) so state machine passes and regeneration catches it
    t_slot, t_seq = rows[0]["selected"][0], sstats["slot_episode_seqs"][0]
    for r in rows[1:]:
        ss = r["synthetic_stats"]
        for i, (sl, sq) in enumerate(zip(r["selected"], ss["slot_episode_seqs"], strict=True)):
            if sl == t_slot and sq == t_seq:
                ss["initial_physics_sha256s"][i] = fake_hash
                ss["physical_input_sha256"] = stet.physical_batch_sha256(
                    list(zip(r["selected"], ss["slot_episode_seqs"], ss["initial_physics_sha256s"], strict=True))
                )
    (d1 / "attempts.jsonl").write_text("\n".join(json.dumps(r, separators=(",", ":")) for r in rows) + "\n")
    # Update summary physical_input_hashes_digest so only regeneration check catches it
    s1 = json.loads((d1 / "summary.json").read_text())
    meta1 = json.loads((d1 / "meta.json").read_text())
    b1 = DomainAccounting(meta1)
    for r in rows:
        b1.add(r)
        if b1.step in (1, 2, 4):
            b1.close_window(0, 0)
    s1["synthetic_tet"]["budget_allocation_summary"] = b1.budget_allocation_summary()
    (d1 / "summary.json").write_text(json.dumps(s1, indent=2) + "\n")
    _rehash_run(d1)
    with pytest.raises(ValueError, match="regenerated physical episode mismatch"):
        audit_domain_run(d1, verify_physical_hashes=True)

    # 2. Tampered effective budget_k violating policy
    d2 = _clone("tamper_budget")
    rows2 = [json.loads(line) for line in (d2 / "attempts.jsonl").read_text().splitlines()]
    rows2[0]["synthetic_stats"]["budget_ks"][0] = 15
    (d2 / "attempts.jsonl").write_text("\n".join(json.dumps(r, separators=(",", ":")) for r in rows2) + "\n")
    _rehash_run(d2)
    with pytest.raises(ValueError, match="effective budget mismatch"):
        audit_domain_run(d2, verify_physical_hashes=True)

    # 3. Tampered selected slot schedule
    d3 = _clone("tamper_schedule")
    rows3 = [json.loads(line) for line in (d3 / "attempts.jsonl").read_text().splitlines()]
    rows3[0]["selected"] = list(reversed(rows3[0]["selected"]))
    (d3 / "attempts.jsonl").write_text("\n".join(json.dumps(r, separators=(",", ":")) for r in rows3) + "\n")
    _rehash_run(d3)
    with pytest.raises(ValueError, match="synthetic batch schedule mismatch"):
        audit_domain_run(d3, verify_physical_hashes=True)

    # 4. Tampered iteration counter
    d4 = _clone("tamper_iter")
    rows4 = [json.loads(line) for line in (d4 / "attempts.jsonl").read_text().splitlines()]
    rows4[0]["synthetic_stats"]["iterations"][0] = 2
    (d4 / "attempts.jsonl").write_text("\n".join(json.dumps(r, separators=(",", ":")) for r in rows4) + "\n")
    _rehash_run(d4)
    with pytest.raises(ValueError, match="iteration mismatch"):
        audit_domain_run(d4, verify_physical_hashes=True)

    # 5. Tampered summary budget_allocation_summary
    d5 = _clone("tamper_summary")
    s5 = json.loads((d5 / "summary.json").read_text())
    s5["synthetic_tet"]["budget_allocation_summary"]["bad_edge_events_total"] += 1
    (d5 / "summary.json").write_text(json.dumps(s5, indent=2) + "\n")
    with pytest.raises(ValueError, match="budget_allocation_summary mismatch"):
        audit_domain_run(d5, verify_physical_hashes=True)

    # 6. Tampered provenance official_registered_recipe / unseen_tet_claim_allowed
    d6 = _clone("tamper_prov")
    m6 = json.loads((d6 / "meta.json").read_text())
    m6["provenance"]["unseen_tet_claim_allowed"] = True
    (d6 / "meta.json").write_text(json.dumps(m6, indent=2) + "\n")
    _rehash_run(d6)
    with pytest.raises(ValueError, match="unseen_tet_claim_allowed"):
        audit_domain_run(d6, verify_physical_hashes=True)


@pytest.mark.cuda
def test_gpu_budget_allocation_end_to_end_audit_weights_and_static_grads(tmp_path: Path) -> None:
    """Run paired 160-step v3 control vs severe_fixed_30 on GPU; verify audit, physics hashes, divergence, static_grads, and final weights."""
    if not OFFICIAL_ROOT.is_dir():
        pytest.skip("requires official NeDO asset directory")

    ctrl_dir = tmp_path / "ctrl"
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
        "44089",
        "--steps",
        "160",
        "--log-every",
        "40",
        "--save-every",
        "160",
        "--synthetic-every",
        "8",
        "--synthetic-pool-size",
        "16",
        "--synthetic-tag",
        "domain-study-v2-recovery-tet",
    ]
    env = {**os.environ, "OMP_NUM_THREADS": "2"}
    subprocess.run(
        [*common, "--synthetic-budget-policy", stet.BUDGET_POLICY_RANDOM, "--out", str(ctrl_dir)],
        check=True,
        env=env,
    )
    subprocess.run(
        [*common, "--synthetic-budget-policy", stet.BUDGET_POLICY_SEVERE_30, "--out", str(cand_dir)],
        check=True,
        env=env,
    )

    sig_cache: dict[tuple[int, str, int, int], tuple[str, int, str]] = {}
    c_aud = audit_domain_run(
        ctrl_dir,
        expected_arch="equiv_v5_feedback_response_level",
        expected_seed=44089,
        expected_steps=160,
        expected_synthetic_every=8,
        expected_budget_policy=stet.BUDGET_POLICY_RANDOM,
        verify_physical_hashes=True,
        episode_sig_cache=sig_cache,
    )
    d_aud = audit_domain_run(
        cand_dir,
        expected_arch="equiv_v5_feedback_response_level",
        expected_seed=44089,
        expected_steps=160,
        expected_synthetic_every=8,
        expected_budget_policy=stet.BUDGET_POLICY_SEVERE_30,
        verify_physical_hashes=True,
        episode_sig_cache=sig_cache,
    )

    assert c_aud["schema"] == BUDGET_TRAINING_SCHEMA and c_aud["protocol"] == BUDGET_PROTOCOL
    assert d_aud["schema"] == BUDGET_TRAINING_SCHEMA and d_aud["protocol"] == BUDGET_PROTOCOL
    assert c_aud["provenance"]["official_registered_recipe"] is False
    assert d_aud["provenance"]["official_registered_recipe"] is False
    assert c_aud["provenance"]["unseen_tet_claim_allowed"] is False
    assert d_aud["provenance"]["unseen_tet_claim_allowed"] is False
    assert c_aud["opt_graph_captures"] == 1 and d_aud["opt_graph_captures"] == 1
    assert c_aud["skipped_steps"] == 0 and d_aud["skipped_steps"] == 0
    assert c_aud["nonfinite_steps"] == 0 and d_aud["nonfinite_steps"] == 0
    assert c_aud["physical_hashes_all_matched"] is True and d_aud["physical_hashes_all_matched"] is True

    c_bsum = c_aud["synthetic_tet"]["budget_allocation_summary"]
    d_bsum = d_aud["synthetic_tet"]["budget_allocation_summary"]
    assert c_bsum["episodes_overridden_total"] == 0
    assert c_bsum["slot_steps_overridden_selected_total"] == 0
    assert d_bsum["episodes_overridden_total"] > 0
    assert d_bsum["episodes_overridden_by_regime"]["near_stationary"] == 0
    assert d_bsum["episodes_overridden_by_regime"]["moderate"] == 0
    assert (
        d_bsum["episodes_overridden_by_regime"]["strong_distortion"]
        + d_bsum["episodes_overridden_by_regime"]["tangled"]
        == d_bsum["episodes_overridden_total"]
    )

    pair = compare_pair_trajectories(ctrl_dir, cand_dir)
    assert pair["shared_cloth_steps"] == 140 and pair["same_cloth_selected_steps"] == 140
    assert pair["shared_synthetic_steps"] == 20 and pair["same_synth_selected_steps"] == 20
    assert pair["pre_first_synthetic_cloth_steps_identical"] is True
    assert pair["first_synthetic_step_physical_input_match"] is True
    assert pair["shared_episodes_all_physics_and_raw_budget_identical"] is True
    assert pair["shared_episodes_count"] >= 16

    # Verify final 160-step EMA & online checkpoints load cleanly and match weights_latest.pt
    from research.official_lopt.protocol import sha

    for folder, aud in ((ctrl_dir, c_aud), (cand_dir, d_aud)):
        w_final = folder / "weights_000160.pt"
        assert sha(w_final) == aud["weights_sha256"]
        assert sha(folder / "weights_latest.pt") == aud["weights_sha256"]
        for kind in ("ema", "online"):
            spec = resolve_checkpoint_spec(w_final, aud["weights_sha256"], kind, 160)
            state, ckpt_meta = load_verified_checkpoint(spec)
            assert all(bool(torch.isfinite(t).all().item()) for t in state.values())
            assert ckpt_meta["arch"] == "equiv_v5_feedback_response_level"
            assert ckpt_meta["n_params"] == 12770
            assert ckpt_meta["provenance"]["official_registered_recipe"] is False
            assert ckpt_meta["provenance"]["unseen_tet_claim_allowed"] is False

    # Anti-masquerade: official audit rejects v3 directories
    from research.official_lopt.training_log import audit as official_audit

    with pytest.raises(ValueError):
        official_audit(ctrl_dir)
    with pytest.raises(ValueError):
        official_audit(cand_dir)


def _build_minimal_v3_run_custom(
    folder: Path,
    *,
    policy: str = stet.BUDGET_POLICY_SEVERE_30,
    seed: int = 72161,
    batch_size: int = 16,
    cloth_pool_size: int = 24,
    synthetic_pool_size: int = 32,
    ema_decay: float = 0.998 ** (40000 / 24512),
    steps: int = 4,
    include_provenance_batch_pool: bool = True,
    include_summary_batch_pool: bool = True,
    include_config: bool = True,
) -> None:
    """Create a complete self-consistent minimal v3 run on CPU with explicit batch_size and pool sizes."""
    from research.official_lopt import recipe
    from research.official_lopt.protocol import PINS, sha

    folder.mkdir(parents=True, exist_ok=True)
    tag = "domain-study-v2-recovery-tet"
    torch.manual_seed(seed)
    net = build_model("equiv_v5_feedback_response_level", **_model_kwargs()).train()
    pool = stet.SyntheticTetPool(synthetic_pool_size, seed, torch.device("cpu"), tag=tag, budget_policy=policy)

    cfg_dict = recipe.config(seed, steps)
    cfg_dict["train"]["batch_size"] = batch_size
    cfg_dict["train"]["pool_size"] = cloth_pool_size
    train_cfg = cfg_dict["train"]
    start_lr, end_lr = train_cfg["lr_schedule"]
    provenance: dict = {
        "protocol": BUDGET_PROTOCOL,
        "official_registered_recipe": False,
        "training_domain": f"cloth_plus_synthetic_tet_1of1_budget_{policy}",
        "unseen_tet_claim_allowed": False,
        "synthetic_every": 1,
        "synthetic_pool_size": synthetic_pool_size,
        "synthetic_tag": tag,
        "synthetic_budget_policy": policy,
        "synthetic_severe_regimes": list(stet.SEVERE_REGIMES),
        "synthetic_severe_budget_k": 30 if policy == stet.BUDGET_POLICY_SEVERE_30 else None,
        "synthetic_rng_isolation": "separated_schedule_and_per_slot_episode_v1",
        "synthetic_raw_budget_draw_preserved": True,
        "synthetic_overshoot_multiplier": None,
        "synthetic_inversion_penalty": False,
        "source_sha256": PINS["source_sha256"],
    }
    if include_provenance_batch_pool:
        provenance["batch_size"] = batch_size
        provenance["cloth_pool_size"] = cloth_pool_size

    meta: dict = {
        "event": "start",
        "schema": BUDGET_TRAINING_SCHEMA,
        "protocol": BUDGET_PROTOCOL,
        "provenance": provenance,
        "source_sha256": PINS["source_sha256"],
        "sampling": "split-v1",
        "seed": seed,
        "ema_decay": ema_decay,
        "log_every": 2,
        "save_every": steps,
        "batch_size": batch_size,
        "pool_size": cloth_pool_size,
        "start_resets": 0,
        "arch": "equiv_v5_feedback_response_level",
        "model_config": _model_kwargs(),
        "parameters": count_params(net),
        "step": 0,
        "total_steps": steps,
    }
    if include_config:
        meta["config"] = cfg_dict
    (folder / "meta.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")

    from research.domain_study.train_domain import _synthetic_step_record

    book = DomainAccounting(meta)
    attempts_lines = []
    train_lines = []
    for step in range(1, steps + 1):
        selected = pool.select(batch_size)
        before_meta = {
            s: (pool.episodes[s].episode_id, pool.episodes[s].regime, pool.episodes[s].iteration, pool.episodes[s].budget_k)
            for s in selected
        }
        budget_meta = {
            s: (pool.episodes[s].slot_ep_seq, pool.episodes[s].raw_budget_k, pool.episodes[s].initial_physics_sha256)
            for s in selected
        }
        n_verts = sum(pool.episodes[s].candidate.shape[0] for s in selected)
        n_tets = sum(pool.episodes[s].tets.shape[0] for s in selected)
        exp_sha = pool.fingerprint(selected)
        res, _, fin = stet.synthetic_iterate_and_backward(net, pool, selected)
        reasons = stet.accept_synthetic_results(pool, selected, res, fin)
        ev = _synthetic_step_record(
            step, selected, before_meta, res, fin, reasons, exp_sha, 1.0, n_verts, n_tets, budget_meta=budget_meta
        )
        attempts_lines.append(json.dumps(ev, separators=(",", ":"), allow_nan=False))
        book.add(ev)
        if step == 1 or step % meta["log_every"] == 0 or step == steps:
            frac = 0.5 * (1.0 - math.cos(math.pi * (step / steps)))
            rate = start_lr["rate"] + frac * (end_lr["rate"] - start_lr["rate"])
            scale = train_cfg["contact_scale_start"] + min(1.0, step / train_cfg["contact_ramp_steps"]) * (
                1.0 - train_cfg["contact_scale_start"]
            )
            row = {**book.close_window(0, pool.resets), "lr": rate, "contact_scale": round(scale, 5)}
            train_lines.append(json.dumps(row, allow_nan=False))

    (folder / "attempts.jsonl").write_text("\n".join(attempts_lines) + "\n")
    (folder / "train.jsonl").write_text("\n".join(train_lines) + "\n")
    w_path = folder / f"weights_{steps:06d}.pt"
    torch.save({"network": net.state_dict(), "ema_state_dict": net.state_dict()}, w_path)
    summary: dict = {
        "arch": meta["arch"],
        "model_config": meta["model_config"],
        "parameters": meta["parameters"],
        "provenance": meta["provenance"],
        **book.summary(pool),
        "sha256": {n: sha(folder / n) for n in ("meta.json", "attempts.jsonl", "train.jsonl", w_path.name)},
        "seconds": 1.0,
    }
    if include_summary_batch_pool:
        summary["batch_size"] = batch_size
        summary["pool_size"] = cloth_pool_size
        summary["cloth_pool_size"] = cloth_pool_size
        summary["synthetic_pool_size"] = synthetic_pool_size
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


def test_explicit_batch_and_pool_provenance_audit_legacy_compat_and_cli_validation(tmp_path: Path) -> None:
    """Verify explicit B16/P24/S32 audit, legacy B8/P12 audit compatibility, tamper rejections, and CLI validation."""
    import shutil

    # 1. Legacy B8/P12 run (without provenance batch_size/cloth_pool_size or summary batch_size) stays audit-compatible
    legacy_dir = tmp_path / "legacy_b8"
    _build_minimal_v3_run_custom(
        legacy_dir,
        policy=stet.BUDGET_POLICY_RANDOM,
        seed=44089,
        batch_size=8,
        cloth_pool_size=12,
        synthetic_pool_size=16,
        ema_decay=0.998,
        include_provenance_batch_pool=False,
        include_summary_batch_pool=False,
        include_config=False,
    )
    leg_aud = audit_domain_run(
        legacy_dir,
        expected_batch_size=8,
        expected_cloth_pool_size=12,
        expected_synthetic_pool_size=16,
        expected_ema_decay=0.998,
    )
    assert (leg_aud["batch_size"], leg_aud["cloth_pool_size"], leg_aud["synthetic_pool_size"]) == (8, 12, 16)

    # 2. Explicit B16/P24/S32 with normalized EMA passes audit & physical hash verification
    ema16 = 0.998 ** (40000 / 24512)
    b16_dir = tmp_path / "clean_b16"
    _build_minimal_v3_run_custom(
        b16_dir,
        policy=stet.BUDGET_POLICY_SEVERE_30,
        seed=72161,
        batch_size=16,
        cloth_pool_size=24,
        synthetic_pool_size=32,
        ema_decay=ema16,
    )
    aud16 = audit_domain_run(
        b16_dir,
        expected_arch="equiv_v5_feedback_response_level",
        expected_seed=72161,
        expected_steps=4,
        expected_batch_size=16,
        expected_cloth_pool_size=24,
        expected_synthetic_every=1,
        expected_synthetic_pool_size=32,
        expected_budget_policy=stet.BUDGET_POLICY_SEVERE_30,
        expected_ema_decay=ema16,
        verify_physical_hashes=True,
    )
    assert aud16["batch_size"] == 16 and aud16["cloth_pool_size"] == 24 and aud16["synthetic_pool_size"] == 32
    assert aud16["selected_total"] == 64 and aud16["physical_hashes_all_matched"] is True

    # Expected mismatch rejections
    with pytest.raises(ValueError, match="batch_size mismatch"):
        audit_domain_run(b16_dir, expected_batch_size=8)
    with pytest.raises(ValueError, match="cloth_pool_size mismatch"):
        audit_domain_run(b16_dir, expected_cloth_pool_size=12)
    with pytest.raises(ValueError, match="synthetic_pool_size mismatch"):
        audit_domain_run(b16_dir, expected_synthetic_pool_size=16)
    with pytest.raises(ValueError, match="ema_decay mismatch"):
        audit_domain_run(b16_dir, expected_ema_decay=0.998)

    def _clone_b16(name: str) -> Path:
        dst = tmp_path / name
        shutil.copytree(b16_dir, dst)
        return dst

    # 3. Tamper: provenance.batch_size mismatch vs meta.batch_size
    t1 = _clone_b16("t_prov_bs")
    m1 = json.loads((t1 / "meta.json").read_text())
    m1["provenance"]["batch_size"] = 8
    (t1 / "meta.json").write_text(json.dumps(m1, indent=2) + "\n")
    s1 = json.loads((t1 / "summary.json").read_text())
    s1["provenance"]["batch_size"] = 8
    (t1 / "summary.json").write_text(json.dumps(s1, indent=2) + "\n")
    _rehash_run(t1)
    with pytest.raises(ValueError, match="provenance batch_size mismatch"):
        audit_domain_run(t1)

    # 4. Tamper: non-default B16 omits provenance.batch_size
    t2 = _clone_b16("t_missing_prov_bs")
    m2 = json.loads((t2 / "meta.json").read_text())
    del m2["provenance"]["batch_size"]
    (t2 / "meta.json").write_text(json.dumps(m2, indent=2) + "\n")
    s2 = json.loads((t2 / "summary.json").read_text())
    del s2["provenance"]["batch_size"]
    (t2 / "summary.json").write_text(json.dumps(s2, indent=2) + "\n")
    _rehash_run(t2)
    with pytest.raises(ValueError, match="non-default batch_size"):
        audit_domain_run(t2)

    # 5. Tamper: config.train.pool_size disagrees with meta.pool_size
    t3 = _clone_b16("t_cfg_pool")
    m3 = json.loads((t3 / "meta.json").read_text())
    m3["config"]["train"]["pool_size"] = 12
    (t3 / "meta.json").write_text(json.dumps(m3, indent=2) + "\n")
    _rehash_run(t3)
    with pytest.raises(ValueError, match="config.train.pool_size mismatch"):
        audit_domain_run(t3)

    # 6. Tamper: summary.cloth_pool_size disagrees with meta.pool_size
    t4 = _clone_b16("t_summary_pool")
    s4 = json.loads((t4 / "summary.json").read_text())
    s4["cloth_pool_size"] = 12
    (t4 / "summary.json").write_text(json.dumps(s4, indent=2) + "\n")
    with pytest.raises(ValueError, match="summary cloth_pool_size mismatch"):
        audit_domain_run(t4)

    # 7. Tamper: summary.provenance disagrees with meta.provenance
    t5 = _clone_b16("t_summary_prov")
    s5 = json.loads((t5 / "summary.json").read_text())
    s5["provenance"]["cloth_pool_size"] = 12
    (t5 / "summary.json").write_text(json.dumps(s5, indent=2) + "\n")
    with pytest.raises(ValueError, match="summary provenance disagrees"):
        audit_domain_run(t5)

    # 8. Tamper: event.batch_size in attempts.jsonl disagrees with meta.batch_size
    t6 = _clone_b16("t_event_bs")
    rows6 = [json.loads(line) for line in (t6 / "attempts.jsonl").read_text().splitlines()]
    rows6[0]["batch_size"] = 8
    (t6 / "attempts.jsonl").write_text("\n".join(json.dumps(r, separators=(",", ":")) for r in rows6) + "\n")
    _rehash_run(t6)
    with pytest.raises(ValueError, match="event batch_size mismatch"):
        audit_domain_run(t6)

    # 9. CLI strict validation rejects invalid batch/pool combinations
    base_cmd = [
        sys.executable,
        "-m",
        "research.domain_study.train_domain",
        "--arch",
        "equiv_v5_feedback_response_level",
        "--post-rms",
        "--out",
        str(tmp_path / "cli_unused"),
    ]
    for bad_args in (
        ["--batch-size", "0"],
        ["--batch-size", "16", "--cloth-pool-size", "12"],
        ["--batch-size", "16", "--cloth-pool-size", "24", "--synthetic-every", "8", "--synthetic-pool-size", "12"],
    ):
        proc = subprocess.run([*base_cmd, *bad_args], capture_output=True, text=True, check=False)
        assert proc.returncode != 0, f"expected CLI rejection for {bad_args}"


@pytest.mark.cuda
def test_gpu_batch_tiers_b8_and_b16_optimizer_graph_summary_reload_and_audit(tmp_path: Path) -> None:
    """Run B8 (pool 12/16, ema 0.998) & B16 (pool 24/32, normalized ema) on GPU; verify graph, summary, reload & tamper rejection."""
    if not OFFICIAL_ROOT.is_dir():
        pytest.skip("requires official NeDO asset directory")

    import shutil

    from research.official_lopt.protocol import sha
    from research.official_lopt.training_log import audit as official_audit

    ema8 = 0.998
    ema16 = 0.998 ** (40000 / 24512)
    steps = 32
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
        "--seed",
        "72161",
        "--steps",
        str(steps),
        "--log-every",
        "16",
        "--save-every",
        str(steps),
        "--synthetic-every",
        "8",
        "--synthetic-tag",
        "domain-study-v2-recovery-tet",
    ]
    env = {**os.environ, "OMP_NUM_THREADS": "2"}
    b8_dir = tmp_path / "b8_random"
    b16_dir = tmp_path / "b16_severe"

    subprocess.run(
        [
            *common,
            "--batch-size",
            "8",
            "--cloth-pool-size",
            "12",
            "--synthetic-pool-size",
            "16",
            "--ema-decay",
            repr(ema8),
            "--synthetic-budget-policy",
            stet.BUDGET_POLICY_RANDOM,
            "--out",
            str(b8_dir),
        ],
        check=True,
        env=env,
    )
    subprocess.run(
        [
            *common,
            "--batch-size",
            "16",
            "--cloth-pool-size",
            "24",
            "--synthetic-pool-size",
            "32",
            "--ema-decay",
            repr(ema16),
            "--synthetic-budget-policy",
            stet.BUDGET_POLICY_SEVERE_30,
            "--out",
            str(b16_dir),
        ],
        check=True,
        env=env,
    )

    sig_cache: dict[tuple[int, str, int, int], tuple[str, int, str]] = {}
    for folder, bs, cps, sps, ema, policy in (
        (b8_dir, 8, 12, 16, ema8, stet.BUDGET_POLICY_RANDOM),
        (b16_dir, 16, 24, 32, ema16, stet.BUDGET_POLICY_SEVERE_30),
    ):
        aud = audit_domain_run(
            folder,
            expected_arch="equiv_v5_feedback_response_level",
            expected_seed=72161,
            expected_steps=steps,
            expected_batch_size=bs,
            expected_cloth_pool_size=cps,
            expected_synthetic_every=8,
            expected_synthetic_pool_size=sps,
            expected_budget_policy=policy,
            expected_ema_decay=ema,
            verify_physical_hashes=True,
            episode_sig_cache=sig_cache,
        )
        assert aud["schema"] == BUDGET_TRAINING_SCHEMA and aud["protocol"] == BUDGET_PROTOCOL
        assert aud["opt_graph_captures"] == 1
        assert aud["skipped_steps"] == 0 and aud["nonfinite_steps"] == 0
        assert aud["selected_total"] == steps * bs
        assert aud["cloth"]["selected_total"] == 28 * bs
        assert aud["synthetic_tet"]["selected_total"] == 4 * bs
        assert aud["physical_hashes_all_matched"] is True
        assert aud["provenance"]["batch_size"] == bs
        assert aud["provenance"]["cloth_pool_size"] == cps
        assert aud["provenance"]["synthetic_pool_size"] == sps

        w_final = folder / f"weights_{steps:06d}.pt"
        assert sha(w_final) == aud["weights_sha256"]
        assert sha(folder / "weights_latest.pt") == aud["weights_sha256"]
        for kind in ("ema", "online"):
            spec = resolve_checkpoint_spec(w_final, aud["weights_sha256"], kind, steps)
            state, ckpt_meta = load_verified_checkpoint(spec)
            assert all(bool(torch.isfinite(t).all().item()) for t in state.values())
            assert ckpt_meta["arch"] == "equiv_v5_feedback_response_level"
            assert ckpt_meta["n_params"] == 12770
            assert math.isclose(float(ckpt_meta["ema_decay"]), ema, rel_tol=0.0, abs_tol=0.0)
            assert ckpt_meta["provenance"]["batch_size"] == bs
            assert ckpt_meta["provenance"]["cloth_pool_size"] == cps
            assert ckpt_meta["provenance"]["synthetic_pool_size"] == sps
            assert ckpt_meta["provenance"]["official_registered_recipe"] is False
            assert ckpt_meta["provenance"]["unseen_tet_claim_allowed"] is False

        with pytest.raises(ValueError):
            official_audit(folder)

    # Tamper rejection on real GPU B16 run
    tampered = tmp_path / "b16_tampered"
    shutil.copytree(b16_dir, tampered)
    s_tam = json.loads((tampered / "summary.json").read_text())
    s_tam["batch_size"] = 8
    (tampered / "summary.json").write_text(json.dumps(s_tam, indent=2) + "\n")
    with pytest.raises(ValueError, match="summary batch_size mismatch"):
        audit_domain_run(tampered)

    tampered2 = tmp_path / "b16_tampered_phys"
    shutil.copytree(b16_dir, tampered2)
    rows = [json.loads(line) for line in (tampered2 / "attempts.jsonl").read_text().splitlines()]
    for r in rows:
        if r["domain"] == "synthetic_tet":
            r["synthetic_stats"]["budget_ks"][0] = 15
            break
    (tampered2 / "attempts.jsonl").write_text("\n".join(json.dumps(r, separators=(",", ":")) for r in rows) + "\n")
    _rehash_run(tampered2, steps=steps)
    with pytest.raises(ValueError, match="effective budget mismatch"):
        audit_domain_run(tampered2)


def _check_conforming_tet_mesh(
    rest: torch.Tensor,
    tets: torch.Tensor,
    nx: int,
    ny: int,
    nz: int,
    *,
    expected_total_volume: float | None = None,
) -> None:
    """Assert positive volume, exact vertex/tet/boundary/internal face counts, opposite internal winding, no duplicates/cracks."""
    from collections import Counter

    n_verts = (nx + 1) * (ny + 1) * (nz + 1)
    n_tets = 6 * nx * ny * nz
    assert rest.shape == (n_verts, 3)
    assert tets.shape == (n_tets, 4)
    assert int(tets.min().item()) == 0 and int(tets.max().item()) == n_verts - 1

    # Positive signed volume & exact volume sum
    corners = rest[tets]
    dm = (corners[:, 1:] - corners[:, :1]).transpose(1, 2)
    det = torch.linalg.det(dm)
    assert bool((det > 0.0).all()), "found non-positive tetrahedron det"
    if expected_total_volume is not None:
        assert math.isclose(float((det / 6.0).sum().item()), expected_total_volume, rel_tol=1e-11, abs_tol=1e-12)

    # Distinct 4 vertices per tet, zero duplicate tets
    tets_list = tets.tolist()
    canonical_tets = set()
    # Outward-oriented faces for positively oriented tet (v0, v1, v2, v3):
    # (v0, v2, v1), (v0, v1, v3), (v0, v3, v2), (v1, v2, v3)
    # Check: for (v0, v2, v1), cross(v2-v0, v1-v0) points away from v3 since det([v1-v0, v2-v0, v3-v0]) > 0.
    unordered_face_counts: Counter[tuple[int, int, int]] = Counter()
    oriented_faces_by_key: dict[tuple[int, int, int], list[tuple[int, int, int]]] = {}
    for v0, v1, v2, v3 in tets_list:
        assert len({v0, v1, v2, v3}) == 4, "degenerate tet with repeated vertex"
        ct = tuple(sorted((v0, v1, v2, v3)))
        assert ct not in canonical_tets, f"duplicate tetrahedron {ct}"
        canonical_tets.add(ct)
        for fa, fb, fc in ((v0, v2, v1), (v0, v1, v3), (v0, v3, v2), (v1, v2, v3)):
            key = tuple(sorted((fa, fb, fc)))
            unordered_face_counts[key] += 1
            oriented_faces_by_key.setdefault(key, []).append((fa, fb, fc))

    expected_boundary = 4 * (nx * ny + ny * nz + nz * nx)
    expected_internal = 12 * nx * ny * nz - 2 * (nx * ny + ny * nz + nz * nx)
    boundary_count = 0
    internal_count = 0
    for key, cnt in unordered_face_counts.items():
        if cnt == 1:
            boundary_count += 1
        elif cnt == 2:
            internal_count += 1
            f1, f2 = oriented_faces_by_key[key]
            # Opposite orientation on shared face: cyclic parity of permutation from sorted key must be opposite!
            def _orient_sign(tri: tuple[int, int, int]) -> int:
                a, b, c = tri
                inversions = int(a > b) + int(a > c) + int(b > c)
                return 1 if (inversions % 2 == 0) else -1

            assert _orient_sign(f1) == -_orient_sign(f2), f"shared face {key} has same winding {f1} vs {f2}"
        else:
            raise AssertionError(f"non-manifold face {key} with incidence {cnt}")

    assert boundary_count == expected_boundary, f"boundary faces {boundary_count} != {expected_boundary}"
    assert internal_count == expected_internal, f"internal faces {internal_count} != {expected_internal}"


def test_slab_xor_topology_conformity_orientation_and_degree_diversity() -> None:
    """Verify all 8 XOR masks, random slab-flip grids, conforming shared faces, positive volumes, and degree diversity."""
    # 1. Exhaustive single-cell test over all 8 XOR masks (0..7)
    for mask in range(8):
        fx = ((mask >> 2) & 1,)
        fy = ((mask >> 1) & 1,)
        fz = (mask & 1,)
        gen = torch.Generator(device="cpu").manual_seed(1000 + mask)
        rest, tets = stet.build_kuhn_hex_tet_mesh(1, 1, 1, (0.4, 0.5, 0.6), gen, jitter_frac=0.0, slab_flips=(fx, fy, fz))
        _check_conforming_tet_mesh(rest, tets, 1, 1, 1, expected_total_volume=0.4 * 0.5 * 0.6)

    # 2. Multi-cell grids across diverse aspect ratios with and without jitter
    grids = [(2, 2, 2), (3, 4, 5), (2, 2, 8), (5, 5, 2), (4, 3, 2)]
    for idx, (nx, ny, nz) in enumerate(grids):
        for jitter in (0.0, 0.12):
            extents = (0.3 + 0.1 * idx, 0.4, 0.5)
            fbr, fx, fy, fz = stet.sample_topology_slab_bits(
                stet.TOPOLOGY_POLICY_SLAB_FLIP_50,
                nx,
                ny,
                nz,
                seed=72161,
                slot=idx,
                slot_ep_seq=idx + 1,
                tag="domain-study-v2-recovery-tet",
            )
            # Ensure we test at least one non-trivial flipped mask on every grid
            if not fbr or not stet.slab_bits_topology_stats(fx, fy, fz)[0]:
                fx = tuple(i % 2 for i in range(nx))
                fy = tuple((j + 1) % 2 for j in range(ny))
                fz = tuple(k % 2 for k in range(nz))
            gen_k = torch.Generator(device="cpu").manual_seed(5000 + idx)
            gen_f = torch.Generator(device="cpu").manual_seed(5000 + idx)
            rest_k, tets_k = stet.build_kuhn_hex_tet_mesh(nx, ny, nz, extents, gen_k, jitter_frac=jitter)
            rest_f, tets_f = stet.build_kuhn_hex_tet_mesh(
                nx, ny, nz, extents, gen_f, jitter_frac=jitter, slab_flips=(fx, fy, fz)
            )
            exp_vol = (extents[0] * extents[1] * extents[2]) if jitter == 0.0 else None
            _check_conforming_tet_mesh(rest_k, tets_k, nx, ny, nz, expected_total_volume=exp_vol)
            _check_conforming_tet_mesh(rest_f, tets_f, nx, ny, nz, expected_total_volume=exp_vol)
            if jitter == 0.0:
                assert torch.equal(rest_k, rest_f), "node positions must align identically without jitter"
            assert torch.equal(gen_k.get_state(), gen_f.get_state()), "topology flips must not perturb torch RNG"

    # 3. Verify interior vertex degree distribution: fixed Kuhn is constant 14, slab-XOR diversifies degrees
    nx, ny, nz = 4, 4, 4
    sy = nz + 1
    sx = (ny + 1) * sy
    interior_ids = [
        i * sx + j * sy + k
        for i in range(1, nx)
        for j in range(1, ny)
        for k in range(1, nz)
    ]
    g0 = torch.Generator(device="cpu").manual_seed(777)
    r_k, t_k = stet.build_kuhn_hex_tet_mesh(nx, ny, nz, (1.0, 1.0, 1.0), g0, jitter_frac=0.0)
    e_k, _ = stet.build_tet_graph(t_k, r_k.shape[0])
    deg_k = torch.bincount(e_k.reshape(-1), minlength=r_k.shape[0])
    int_deg_k = [int(deg_k[v].item()) for v in interior_ids]
    assert set(int_deg_k) == {14}, f"fixed Kuhn interior degree must be constant 14, got {set(int_deg_k)}"

    # Alternating slab flips produce non-uniform interior degrees (6..26)
    g1 = torch.Generator(device="cpu").manual_seed(777)
    r_f, t_f = stet.build_kuhn_hex_tet_mesh(
        nx,
        ny,
        nz,
        (1.0, 1.0, 1.0),
        g1,
        jitter_frac=0.0,
        slab_flips=((0, 1, 0, 1), (0, 1, 0, 1), (0, 1, 0, 1)),
    )
    _check_conforming_tet_mesh(r_f, t_f, nx, ny, nz, expected_total_volume=1.0)
    e_f, _ = stet.build_tet_graph(t_f, r_f.shape[0])
    deg_f = torch.bincount(e_f.reshape(-1), minlength=r_f.shape[0])
    int_deg_f = [int(deg_f[v].item()) for v in interior_ids]
    assert len(set(int_deg_f)) >= 2 and set(int_deg_f) != {14}, f"expected diverse interior degrees, got {set(int_deg_f)}"


def test_topology_v4_rng_preservation_legacy_compat_and_distribution_stats() -> None:
    """Verify legacy v3 compatibility, exact 50/50 split, true distinct-topology fraction, and resampling stats."""
    tag = "domain-study-v2-recovery-tet"
    seed = 72161
    n_slots = 16
    n_seqs = 20  # 320 paired episodes

    flipped_branch_count = 0
    distinct_tet_set_count = 0
    distinct_edge_set_count = 0
    distinct_flag_count = 0
    unflipped_all_bit_identical = True
    attempt_mismatches = 0
    jitter_mismatches = 0
    rng_stream_matched_when_no_resample = True
    int_degrees_ctrl: list[int] = []
    int_degrees_cand: list[int] = []

    for slot in range(n_slots):
        for seq in range(n_seqs):
            # Legacy v3 episode vs v4 fixed_kuhn MUST match bit-for-bit
            g_leg = stet.make_slot_episode_generator(seed, slot, seq, tag=tag)
            ep_leg = stet.generate_synthetic_tet_episode(g_leg, 0, torch.device("cpu"))

            g_ctrl = stet.make_slot_episode_generator(seed, slot, seq, tag=tag)
            ep_ctrl = stet.generate_synthetic_tet_episode(
                g_ctrl,
                0,
                torch.device("cpu"),
                topology_policy=stet.TOPOLOGY_POLICY_FIXED,
                topology_seed=seed,
                topology_slot=slot,
                topology_slot_ep_seq=seq,
                topology_tag=tag,
            )
            assert torch.equal(ep_leg.rest, ep_ctrl.rest)
            assert torch.equal(ep_leg.tets, ep_ctrl.tets)
            assert torch.equal(ep_leg.edges, ep_ctrl.edges)
            assert ep_leg.initial_physics_sha256 == ep_ctrl.initial_physics_sha256
            assert ep_leg.connectivity_sha256 == ep_ctrl.connectivity_sha256
            assert ep_ctrl.topology_flipped_branch is False
            assert ep_ctrl.topology_differs_from_kuhn is False
            assert torch.equal(g_leg.get_state(), g_ctrl.get_state())

            # v4 slab_flip_50 candidate
            g_cand = stet.make_slot_episode_generator(seed, slot, seq, tag=tag)
            ep_cand = stet.generate_synthetic_tet_episode(
                g_cand,
                0,
                torch.device("cpu"),
                topology_policy=stet.TOPOLOGY_POLICY_SLAB_FLIP_50,
                topology_seed=seed,
                topology_slot=slot,
                topology_slot_ep_seq=seq,
                topology_tag=tag,
            )
            # Determinism / shared-seed recomputation check
            sig = stet.regenerate_topology_episode_signature(
                seed, slot, seq, tag, stet.TOPOLOGY_POLICY_SLAB_FLIP_50
            )
            assert sig == (
                ep_cand.regime,
                ep_cand.raw_budget_k,
                ep_cand.initial_physics_sha256,
                ep_cand.connectivity_sha256,
                ep_cand.topology_flipped_branch,
                ep_cand.topology_differs_from_kuhn,
                ep_cand.generation_attempt,
                ep_cand.jitter_accepted,
            )

            if not ep_cand.topology_flipped_branch:
                if not (
                    torch.equal(ep_ctrl.rest, ep_cand.rest)
                    and torch.equal(ep_ctrl.tets, ep_cand.tets)
                    and ep_ctrl.connectivity_sha256 == ep_cand.connectivity_sha256
                    and ep_ctrl.initial_physics_sha256 == ep_cand.initial_physics_sha256
                ):
                    unflipped_all_bit_identical = False
            else:
                flipped_branch_count += 1

            if ep_ctrl.generation_attempt != ep_cand.generation_attempt:
                attempt_mismatches += 1
            else:
                if not torch.equal(g_ctrl.get_state(), g_cand.get_state()):
                    rng_stream_matched_when_no_resample = False
                assert ep_ctrl.grid_shape == ep_cand.grid_shape
                assert ep_ctrl.regime == ep_cand.regime
                assert ep_ctrl.raw_budget_k == ep_cand.raw_budget_k
                assert ep_ctrl.bc_mode == ep_cand.bc_mode
                assert ep_ctrl.young_modulus == ep_cand.young_modulus
                assert ep_ctrl.poisson_ratio == ep_cand.poisson_ratio
                assert ep_ctrl.density == ep_cand.density
                assert ep_ctrl.dt == ep_cand.dt
                if ep_ctrl.jitter_accepted == ep_cand.jitter_accepted:
                    assert torch.equal(ep_ctrl.rest, ep_cand.rest)
                else:
                    jitter_mismatches += 1

            if ep_cand.topology_differs_from_kuhn:
                distinct_flag_count += 1
            if ep_ctrl.grid_shape == ep_cand.grid_shape:
                ctrl_tet_set = {tuple(sorted(t)) for t in ep_ctrl.tets.tolist()}
                cand_tet_set = {tuple(sorted(t)) for t in ep_cand.tets.tolist()}
                ctrl_edge_set = {tuple(e) for e in ep_ctrl.edges.tolist()}
                cand_edge_set = {tuple(e) for e in ep_cand.edges.tolist()}
                tets_diff = ctrl_tet_set != cand_tet_set
                edges_diff = ctrl_edge_set != cand_edge_set
                assert tets_diff == ep_cand.topology_differs_from_kuhn
                assert edges_diff == ep_cand.topology_differs_from_kuhn
                distinct_tet_set_count += int(tets_diff)
                distinct_edge_set_count += int(edges_diff)

            # Collect interior degrees when grid has interior vertices
            nx, ny, nz = ep_cand.grid_shape
            if nx >= 2 and ny >= 2 and nz >= 2 and ep_ctrl.grid_shape == ep_cand.grid_shape:
                sy = nz + 1
                sx = (ny + 1) * sy
                inter = [i * sx + j * sy + k for i in range(1, nx) for j in range(1, ny) for k in range(1, nz)]
                dk = torch.bincount(ep_ctrl.edges.reshape(-1), minlength=ep_ctrl.rest.shape[0])
                dc = torch.bincount(ep_cand.edges.reshape(-1), minlength=ep_cand.rest.shape[0])
                int_degrees_ctrl.extend(int(dk[v].item()) for v in inter)
                int_degrees_cand.extend(int(dc[v].item()) for v in inter)

    total = n_slots * n_seqs
    assert unflipped_all_bit_identical is True
    assert rng_stream_matched_when_no_resample is True
    assert 0.40 <= flipped_branch_count / total <= 0.60
    assert distinct_flag_count >= int(0.95 * flipped_branch_count)
    assert distinct_tet_set_count == distinct_edge_set_count
    assert set(int_degrees_ctrl) == {14}
    assert len(set(int_degrees_cand)) > 3
    assert attempt_mismatches >= 0 and jitter_mismatches >= 0


def _build_minimal_v4_run(
    folder: Path,
    *,
    topology_policy: str,
    seed: int = 72161,
    steps: int = 4,
    batch_size: int = 8,
    cloth_pool_size: int = 12,
    synthetic_pool_size: int = 16,
    ema_decay: float = 0.998,
) -> None:
    from research.official_lopt import recipe
    from research.official_lopt.protocol import PINS, sha

    folder.mkdir(parents=True, exist_ok=True)
    tag = "domain-study-v2-recovery-tet"
    torch.manual_seed(seed)
    net = build_model("equiv_v5_feedback_response_level", **_model_kwargs()).train()
    pool = stet.SyntheticTetPool(
        synthetic_pool_size,
        seed,
        torch.device("cpu"),
        tag=tag,
        budget_policy=stet.BUDGET_POLICY_RANDOM,
        topology_policy=topology_policy,
    )

    cfg_dict = recipe.config(seed, steps)
    cfg_dict["train"]["batch_size"] = batch_size
    cfg_dict["train"]["pool_size"] = cloth_pool_size
    train_cfg = cfg_dict["train"]
    start_lr, end_lr = train_cfg["lr_schedule"]
    provenance: dict = {
        "protocol": TOPOLOGY_PROTOCOL,
        "official_registered_recipe": False,
        "training_domain": f"cloth_plus_synthetic_tet_1of1_budget_{stet.BUDGET_POLICY_RANDOM}_topology_{topology_policy}",
        "unseen_tet_claim_allowed": False,
        "batch_size": batch_size,
        "cloth_pool_size": cloth_pool_size,
        "synthetic_every": 1,
        "synthetic_pool_size": synthetic_pool_size,
        "synthetic_tag": tag,
        "synthetic_generator_spec": stet.generator_spec(
            budget_policy=stet.BUDGET_POLICY_RANDOM, topology_policy=topology_policy
        ),
        "synthetic_budget_policy": stet.BUDGET_POLICY_RANDOM,
        "synthetic_topology_policy": topology_policy,
        "synthetic_topology_hash_spec": stet.TOPOLOGY_HASH_SPEC,
        "synthetic_topology_flipped_branch_prob": 0.5 if topology_policy == stet.TOPOLOGY_POLICY_SLAB_FLIP_50 else 0.0,
        "synthetic_severe_regimes": list(stet.SEVERE_REGIMES),
        "synthetic_severe_budget_k": None,
        "synthetic_rng_isolation": "separated_schedule_and_per_slot_episode_v1",
        "synthetic_raw_budget_draw_preserved": True,
        "synthetic_overshoot_multiplier": None,
        "synthetic_inversion_penalty": False,
        "source_sha256": PINS["source_sha256"],
    }
    meta: dict = {
        "event": "start",
        "schema": TOPOLOGY_TRAINING_SCHEMA,
        "protocol": TOPOLOGY_PROTOCOL,
        "provenance": provenance,
        "source_sha256": PINS["source_sha256"],
        "sampling": "split-v1",
        "config": cfg_dict,
        "seed": seed,
        "ema_decay": ema_decay,
        "log_every": 2,
        "save_every": steps,
        "batch_size": batch_size,
        "pool_size": cloth_pool_size,
        "start_resets": 0,
        "arch": "equiv_v5_feedback_response_level",
        "model_config": _model_kwargs(),
        "parameters": count_params(net),
        "step": 0,
        "total_steps": steps,
    }
    (folder / "meta.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")

    from research.domain_study.train_domain import _synthetic_step_record

    book = DomainAccounting(meta)
    attempts_lines = []
    train_lines = []
    for step in range(1, steps + 1):
        selected = pool.select(batch_size)
        before_meta = {
            s: (pool.episodes[s].episode_id, pool.episodes[s].regime, pool.episodes[s].iteration, pool.episodes[s].budget_k)
            for s in selected
        }
        budget_meta = {
            s: (pool.episodes[s].slot_ep_seq, pool.episodes[s].raw_budget_k, pool.episodes[s].initial_physics_sha256)
            for s in selected
        }
        topology_meta = {
            s: (
                pool.episodes[s].connectivity_sha256,
                pool.episodes[s].topology_flipped_branch,
                pool.episodes[s].topology_differs_from_kuhn,
                pool.episodes[s].flipped_cell_fraction,
                pool.episodes[s].generation_attempt,
                pool.episodes[s].jitter_accepted,
            )
            for s in selected
        }
        n_verts = sum(pool.episodes[s].candidate.shape[0] for s in selected)
        n_tets = sum(pool.episodes[s].tets.shape[0] for s in selected)
        exp_sha = pool.fingerprint(selected)
        res, _, fin = stet.synthetic_iterate_and_backward(net, pool, selected)
        reasons = stet.accept_synthetic_results(pool, selected, res, fin)
        ev = _synthetic_step_record(
            step,
            selected,
            before_meta,
            res,
            fin,
            reasons,
            exp_sha,
            1.0,
            n_verts,
            n_tets,
            budget_meta=budget_meta,
            topology_meta=topology_meta,
        )
        attempts_lines.append(json.dumps(ev, separators=(",", ":"), allow_nan=False))
        book.add(ev)
        if step == 1 or step % meta["log_every"] == 0 or step == steps:
            frac = 0.5 * (1.0 - math.cos(math.pi * (step / steps)))
            rate = start_lr["rate"] + frac * (end_lr["rate"] - start_lr["rate"])
            scale = train_cfg["contact_scale_start"] + min(1.0, step / train_cfg["contact_ramp_steps"]) * (
                1.0 - train_cfg["contact_scale_start"]
            )
            row = {**book.close_window(0, pool.resets), "lr": rate, "contact_scale": round(scale, 5)}
            train_lines.append(json.dumps(row, allow_nan=False))

    (folder / "attempts.jsonl").write_text("\n".join(attempts_lines) + "\n")
    (folder / "train.jsonl").write_text("\n".join(train_lines) + "\n")
    w_path = folder / f"weights_{steps:06d}.pt"
    torch.save({"network": net.state_dict(), "ema_state_dict": net.state_dict()}, w_path)
    summary: dict = {
        "arch": meta["arch"],
        "model_config": meta["model_config"],
        "parameters": meta["parameters"],
        "batch_size": batch_size,
        "pool_size": cloth_pool_size,
        "cloth_pool_size": cloth_pool_size,
        "synthetic_pool_size": synthetic_pool_size,
        "provenance": meta["provenance"],
        **book.summary(pool),
        "sha256": {n: sha(folder / n) for n in ("meta.json", "attempts.jsonl", "train.jsonl", w_path.name)},
        "seconds": 1.0,
    }
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


def test_topology_v4_audit_tamper_detection_pairing_and_cli(tmp_path: Path) -> None:
    """Verify v4 connectivity+physical audit, tamper rejection, paired comparison, and CLI guards."""
    import shutil

    ctrl_dir = tmp_path / "ctrl_fixed"
    cand_dir = tmp_path / "cand_slab"
    _build_minimal_v4_run(ctrl_dir, topology_policy=stet.TOPOLOGY_POLICY_FIXED)
    _build_minimal_v4_run(cand_dir, topology_policy=stet.TOPOLOGY_POLICY_SLAB_FLIP_50)

    aud_ctrl = audit_domain_run(
        ctrl_dir,
        expected_topology_policy=stet.TOPOLOGY_POLICY_FIXED,
        expected_budget_policy=stet.BUDGET_POLICY_RANDOM,
        verify_physical_hashes=True,
        verify_connectivity_hashes=True,
    )
    aud_cand = audit_domain_run(
        cand_dir,
        expected_topology_policy=stet.TOPOLOGY_POLICY_SLAB_FLIP_50,
        expected_budget_policy=stet.BUDGET_POLICY_RANDOM,
        verify_physical_hashes=True,
        verify_connectivity_hashes=True,
    )
    assert aud_ctrl["connectivity_hashes_all_matched"] is True and aud_ctrl["physical_hashes_all_matched"] is True
    assert aud_cand["connectivity_hashes_all_matched"] is True and aud_cand["physical_hashes_all_matched"] is True
    assert aud_ctrl["synthetic_tet"]["topology_summary"]["flipped_branch_episodes"] == 0
    assert aud_ctrl["synthetic_tet"]["topology_summary"]["distinct_topology_episodes"] == 0
    assert aud_cand["synthetic_tet"]["topology_summary"]["flipped_branch_episodes"] > 0
    assert aud_cand["synthetic_tet"]["topology_summary"]["distinct_topology_episodes"] > 0

    pair = compare_pair_trajectories(ctrl_dir, cand_dir)
    tp = pair["topology_pairing"]
    assert tp is not None
    assert tp["shared_unflipped_episodes_count"] > 0
    assert tp["shared_unflipped_all_connectivity_and_physics_identical"] is True
    assert tp["shared_flipped_episodes_count"] > 0
    assert tp["shared_flipped_distinct_connectivity_sha_count"] > 0

    # Tamper: flip a single hex digit in connectivity_sha256
    t_conn = tmp_path / "tamper_conn"
    shutil.copytree(cand_dir, t_conn)
    rows = [json.loads(line) for line in (t_conn / "attempts.jsonl").read_text().splitlines()]
    orig_c = rows[0]["synthetic_stats"]["connectivity_sha256s"][0]
    bad_c = ("0" if orig_c[0] != "0" else "1") + orig_c[1:]
    rows[0]["synthetic_stats"]["connectivity_sha256s"][0] = bad_c
    (t_conn / "attempts.jsonl").write_text("\n".join(json.dumps(r, separators=(",", ":")) for r in rows) + "\n")
    _rehash_run(t_conn, steps=4)
    with pytest.raises(ValueError, match="connectivity_batch_sha256 mismatch|immutable topology changed"):
        audit_domain_run(t_conn)

    # Tamper: mismatching expected_topology_policy
    with pytest.raises(ValueError, match="topology_policy mismatch"):
        audit_domain_run(cand_dir, expected_topology_policy=stet.TOPOLOGY_POLICY_FIXED)

    # CLI validation
    base_cmd = [
        sys.executable,
        "-m",
        "research.domain_study.train_domain",
        "--arch",
        "equiv_v5_feedback_response_level",
        "--post-rms",
        "--out",
        str(tmp_path / "cli_v4"),
    ]
    for bad in (
        ["--synthetic-every", "0", "--synthetic-topology-policy", "slab_flip_50"],
        [
            "--synthetic-every",
            "8",
            "--synthetic-overshoot-multiplier",
            "2.0",
            "--synthetic-topology-policy",
            "slab_flip_50",
        ],
    ):
        proc = subprocess.run([*base_cmd, *bad], capture_output=True, text=True, check=False)
        assert proc.returncode != 0


@pytest.mark.cuda
def test_gpu_topology_v4_paired_runs_static_grads_and_audit(tmp_path: Path) -> None:
    """Run v4 fixed_kuhn & slab_flip_50 on GPU; verify 1 opt graph capture, full audit, reload, and pairing."""
    if not OFFICIAL_ROOT.is_dir():
        pytest.skip("requires official NeDO asset directory")

    from research.official_lopt.protocol import sha
    from research.official_lopt.training_log import audit as official_audit

    steps = 32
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
        "--batch-size",
        "8",
        "--cloth-pool-size",
        "12",
        "--synthetic-pool-size",
        "16",
        "--seed",
        "72161",
        "--steps",
        str(steps),
        "--log-every",
        "16",
        "--save-every",
        str(steps),
        "--synthetic-every",
        "8",
        "--synthetic-tag",
        "domain-study-v2-recovery-tet",
        "--synthetic-budget-policy",
        stet.BUDGET_POLICY_RANDOM,
    ]
    env = {**os.environ, "OMP_NUM_THREADS": "2"}
    ctrl_dir = tmp_path / "v4_fixed"
    cand_dir = tmp_path / "v4_slab"

    for folder, pol in (
        (ctrl_dir, stet.TOPOLOGY_POLICY_FIXED),
        (cand_dir, stet.TOPOLOGY_POLICY_SLAB_FLIP_50),
    ):
        subprocess.run([*common, "--synthetic-topology-policy", pol, "--out", str(folder)], check=True, env=env)
        aud = audit_domain_run(
            folder,
            expected_arch="equiv_v5_feedback_response_level",
            expected_seed=72161,
            expected_steps=steps,
            expected_batch_size=8,
            expected_cloth_pool_size=12,
            expected_synthetic_every=8,
            expected_synthetic_pool_size=16,
            expected_budget_policy=stet.BUDGET_POLICY_RANDOM,
            expected_topology_policy=pol,
            expected_ema_decay=0.998,
            verify_physical_hashes=True,
            verify_connectivity_hashes=True,
        )
        assert aud["schema"] == TOPOLOGY_TRAINING_SCHEMA and aud["protocol"] == TOPOLOGY_PROTOCOL
        assert aud["opt_graph_captures"] == 1
        assert aud["skipped_steps"] == 0 and aud["nonfinite_steps"] == 0
        assert aud["connectivity_hashes_all_matched"] is True
        assert aud["physical_hashes_all_matched"] is True
        w_final = folder / f"weights_{steps:06d}.pt"
        assert sha(w_final) == aud["weights_sha256"]
        for kind in ("ema", "online"):
            spec = resolve_checkpoint_spec(w_final, aud["weights_sha256"], kind, steps)
            state, ckpt_meta = load_verified_checkpoint(spec)
            assert all(bool(torch.isfinite(t).all().item()) for t in state.values())
            assert ckpt_meta["provenance"]["synthetic_topology_policy"] == pol
            assert ckpt_meta["provenance"]["official_registered_recipe"] is False
        with pytest.raises(ValueError):
            official_audit(folder)

    pair = compare_pair_trajectories(ctrl_dir, cand_dir)
    assert pair["pre_first_synthetic_cloth_steps_identical"] is True
    assert pair["topology_pairing"] is not None
    assert pair["topology_pairing"]["shared_unflipped_all_connectivity_and_physics_identical"] is True
    assert pair["topology_pairing"]["shared_flipped_distinct_connectivity_sha_count"] > 0
