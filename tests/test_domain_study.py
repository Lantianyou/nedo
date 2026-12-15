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
from research.domain_study import PROTOCOL, RECOVERY_PROTOCOL, RECOVERY_TRAINING_SCHEMA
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
