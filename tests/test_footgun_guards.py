"""Regression tests for anti-footgun invariants across checkpoints, Hessian, trainer, solver, and acceptance."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch
from tests.test_npco import _PureSpringOracle

from nedo.benchmark.acceptance import (
    ProvenanceRecord,
    aggregate_paired_observations,
    audit_batch_execution,
    audit_training_metrics,
    canonical_geomean,
    evaluate_experiment_acceptance,
)
from nedo.network import (
    ModelEMA,
    NPCOv2Net,
    load_npco_v2_checkpoint,
    save_npco_v2_checkpoint,
    tensor_state_sha256,
)
from nedo.solver import (
    NPCOv2Config,
    OptimizerState,
    PhysicsState,
    SolverBudget,
    UnifiedSolver,
)
from nedo.train import (
    EpisodePool,
    NPCOv2TrainConfig,
    NPCOv2Trainer,
    TrainingEpisode,
)


def _make_spring_state(oracle: _PureSpringOracle, dz: float = 0.05) -> PhysicsState:
    x0 = oracle.rest_positions.double()
    inertial = x0.clone()
    inertial[~oracle.pinned, 2] -= dz
    return PhysicsState(
        x=x0.clone(),
        x_prev=x0.clone(),
        v_prev=torch.zeros_like(x0),
        inertial=inertial,
        x_lag=x0.clone(),
    )


def test_checkpoint_strict_ema_never_falls_back_silently_and_fingerprints_weights(tmp_path: Path) -> None:
    dev = torch.device("cpu")
    torch.manual_seed(3)
    cfg = NPCOv2Config(width=16, latent_dim=8, decouple_direction_scale=True, keep_latent_across_frames=True)
    net = NPCOv2Net(
        use_learned_vcycle=cfg.use_learned_vcycle,
        width=cfg.width,
        latent_dim=cfg.latent_dim,
        decouple_direction_scale=cfg.decouple_direction_scale,
    ).to(dev)

    # Checkpoint without ema_network
    no_ema_path = tmp_path / "online_only.pt"
    save_npco_v2_checkpoint(no_ema_path, net, cfg, ema=None, step=5)

    with pytest.raises(KeyError, match="ema_network"):
        load_npco_v2_checkpoint(no_ema_path, device=dev, use_ema=True)

    loaded_auto, cfg_auto, meta_auto = load_npco_v2_checkpoint(no_ema_path, device=dev, use_ema="auto")
    assert cfg_auto.decouple_direction_scale is True
    assert cfg_auto.keep_latent_across_frames is True
    assert loaded_auto.decouple_direction_scale is True
    assert meta_auto["has_ema"] is False
    assert meta_auto["used_ema"] is False
    assert meta_auto["weight_branch"] == "network"
    assert meta_auto["weights_sha256"] == tensor_state_sha256(net.state_dict())

    # Checkpoint with distinct EMA weights produces distinct tensor SHA-256 per branch
    ema = ModelEMA(net, decay=0.9)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(0.05)
    with_ema_path = tmp_path / "with_ema.pt"
    save_npco_v2_checkpoint(with_ema_path, net, cfg, ema=ema, step=6)

    _, _, meta_ema = load_npco_v2_checkpoint(with_ema_path, device=dev, use_ema=True)
    _, _, meta_online = load_npco_v2_checkpoint(with_ema_path, device=dev, use_ema=False)
    assert meta_ema["weight_branch"] == "ema_network" and meta_ema["used_ema"] is True
    assert meta_online["weight_branch"] == "network" and meta_online["used_ema"] is False
    assert meta_ema["weights_sha256"] != meta_online["weights_sha256"]


def test_trainer_records_skips_normalizes_by_valid_episodes_and_never_logs_fake_zero_loss(
    tmp_path: Path,
) -> None:
    dev = torch.device("cpu")
    torch.manual_seed(17)
    oracle = _PureSpringOracle(nx=3, ny=3, device=dev)

    def _exploding_state() -> PhysicsState:
        st = _make_spring_state(oracle, dz=0.04)
        st.x = torch.full_like(st.x, float("nan"))
        return st

    # 1) All-exploded batch: must NOT apply optimizer step, must NOT report loss_total=0.0
    pool_all_bad = EpisodePool(
        [TrainingEpisode("smooth", "bad", oracle, _exploding_state)],
        seed=0,
    )
    cfg = NPCOv2Config(width=16, latent_dim=8, max_escalations=0)
    tcfg = NPCOv2TrainConfig(total_steps=1, episodes_per_step=2, k_choices=(2,), save_interval=1, seed=0)
    model_bad = NPCOv2Net(width=16, latent_dim=8).to(dev)
    snap_before = {k: v.detach().clone() for k, v in model_bad.state_dict().items()}
    trainer_bad = NPCOv2Trainer(model_bad, cfg, tcfg, pool_all_bad)
    out_bad = tmp_path / "all_bad"
    hist_bad = trainer_bad.train(1, out_dir=out_bad)
    m_bad = hist_bad[0]
    assert m_bad.valid_episodes == 0
    assert m_bad.exploded_episodes == 2
    assert m_bad.optimizer_step_applied is False
    assert m_bad.optimizer_steps_total == 0
    assert math.isnan(m_bad.loss_total)
    # Serialized JSONL must be strict JSON (null, not NaN) and fail training integrity audit
    row_json = json.loads((out_bad / "metrics.jsonl").read_text(encoding="utf-8").strip())
    assert row_json["loss_total"] is None
    assert row_json["optimizer_step_applied"] is False
    for k, v in snap_before.items():
        assert torch.equal(v, model_bad.state_dict()[k])
    audit_bad = audit_training_metrics(out_bad / "metrics.jsonl")
    assert audit_bad.status == "fail"
    assert audit_bad.optimizer_steps == 0 and audit_bad.exploded_episodes == 2

    # 2) Partial explosion (1 valid + 1 exploded): gradient must match 1-valid-episode gradient (no 0.5x LR shrink)
    torch.manual_seed(99)
    model_a = NPCOv2Net(width=16, latent_dim=8).to(dev)
    model_b = NPCOv2Net(width=16, latent_dim=8).to(dev)
    model_b.load_state_dict(model_a.state_dict())

    pool_clean = EpisodePool(
        [TrainingEpisode("smooth", "ok", oracle, lambda: _make_spring_state(oracle, dz=0.05))],
        seed=0,
    )
    pool_mixed = EpisodePool(
        [
            TrainingEpisode("a_ok", "ok", oracle, lambda: _make_spring_state(oracle, dz=0.05)),
            TrainingEpisode("b_bad", "bad", oracle, _exploding_state),
        ],
        seed=0,
    )
    tr_clean = NPCOv2Trainer(
        model_a,
        cfg,
        NPCOv2TrainConfig(total_steps=1, episodes_per_step=1, k_choices=(2,), seed=0),
        pool_clean,
    )
    tr_mixed = NPCOv2Trainer(
        model_b,
        cfg,
        NPCOv2TrainConfig(total_steps=1, episodes_per_step=2, k_choices=(2,), seed=0),
        pool_mixed,
    )
    mc = tr_clean.train_step()
    mm = tr_mixed.train_step()
    assert mc.valid_episodes == 1 and mm.valid_episodes == 1 and mm.exploded_episodes == 1
    assert mm.optimizer_step_applied is True and mm.optimizer_steps_total == 1
    assert mm.grad_norm == pytest.approx(mc.grad_norm, rel=1e-5, abs=1e-6)
    for k in model_a.state_dict():
        torch.testing.assert_close(model_b.state_dict()[k], model_a.state_dict()[k], rtol=1e-5, atol=1e-6)


def test_solver_keep_latent_across_frames_config_is_honored() -> None:
    dev = torch.device("cpu")
    torch.manual_seed(5)
    oracle = _PureSpringOracle(nx=3, ny=3, device=dev)
    net = NPCOv2Net(width=16, latent_dim=8).to(dev).eval()
    # Non-zero latent head so latent evolves across iterations
    with torch.no_grad():
        net.latent_head.weight.fill_(0.1)

    opt_reset = OptimizerState.zeros(oracle.num_nodes, 8, dev)
    opt_reset.latent.fill_(1.5)
    solver_reset = UnifiedSolver(net, NPCOv2Config(width=16, latent_dim=8, max_escalations=0, keep_latent_across_frames=False))
    # With K=0 iterations, on_new_frame is directly observable
    solver_reset.solve_frame(oracle, _make_spring_state(oracle), opt_reset, SolverBudget(K=0))
    assert float(opt_reset.latent.abs().max().item()) == 0.0

    opt_keep = OptimizerState.zeros(oracle.num_nodes, 8, dev)
    opt_keep.latent.fill_(1.5)
    solver_keep = UnifiedSolver(net, NPCOv2Config(width=16, latent_dim=8, max_escalations=0, keep_latent_across_frames=True))
    solver_keep.solve_frame(oracle, _make_spring_state(oracle), opt_keep, SolverBudget(K=0))
    assert float(opt_keep.latent.abs().max().item()) == pytest.approx(1.5)


def test_decouple_direction_scale_bounds_direction_norm_against_scale_bypass() -> None:
    dev = torch.device("cpu")
    torch.manual_seed(11)
    net = NPCOv2Net(width=16, latent_dim=8, decouple_direction_scale=True).to(dev).eval()
    head = net.head_fine
    # Inflate direction weights 1000x while clamping scale head to 0
    with torch.no_grad():
        head.mlp[-1].weight[:3].mul_(1000.0)
        head.mlp[-1].weight[3:].zero_()
        head.mlp[-1].bias.zero_()
        head.global_log_scale.fill_(0.0)

    n = 12
    h = torch.randn((n, 16), device=dev)
    g_hat_u = torch.randn((n, 3), device=dev)
    pinned = torch.zeros((n,), dtype=torch.bool, device=dev)
    eye3 = torch.eye(3, dtype=torch.float64, device=dev).unsqueeze(0).expand(n, 3, 3).clone()
    from nedo.numerics.metric import LocalMetric64

    metric = LocalMetric64(
        m_spd=eye3,
        m_inv_sqrt=eye3,
        m_sqrt=eye3,
        m_inv=eye3,
        h_trace=torch.full((n,), 3.0, dtype=torch.float64, device=dev),
        evals=torch.ones((n, 3), dtype=torch.float64, device=dev),
        aniso=torch.ones((n,), dtype=torch.float64, device=dev),
    )
    s_g = torch.tensor(1.0, dtype=torch.float64, device=dev)
    z = head(h, g_hat_u, metric, s_g, pinned)
    # With identity metric, s_g=1, and ls_tot=0, decoupled unit direction strictly bounds per-vertex norm <= 1.0 (FP32 tol)
    assert float(z.norm(dim=-1).max().item()) <= 1.0 + 1e-5


def test_canonical_acceptance_rejects_survivor_bias_timeout_and_abs_regression() -> None:
    # 1) Fixed-denominator geomean refuses dropped scenes
    with pytest.raises(ValueError, match="Fixed-denominator"):
        canonical_geomean([0.1, 0.2], expected_count=3)

    # 2) Batch execution audit flags timed-out or stalled runs
    exec_status, exec_reasons = audit_batch_execution(
        {
            "planned": 2,
            "completed": 2,
            "failed": ["p2"],
            "pending": [],
            "error": None,
            "results": [
                {"name": "p1", "rc": 0, "timed_out": False, "stalled": False},
                {"name": "p2", "rc": 124, "timed_out": True, "stalled": True},
            ],
        }
    )
    assert exec_status == "failed"
    assert any("timed out" in r for r in exec_reasons)

    # 3) Paired comparison catches relative-better / absolute-100x-worse illusion
    base_obs: dict[str, dict[str, Any]] = {
        "s1": {"rel_residual": 0.022, "abs_residual": 15.5, "energy_increased": 0},
        "s2": {"rel_residual": 0.050, "abs_residual": 10.0, "energy_increased": 0},
    }
    cand_obs_trap: dict[str, dict[str, Any]] = {
        "s1": {"rel_residual": 0.006, "abs_residual": 1571.8, "energy_increased": 0},
        "s2": {"rel_residual": 0.040, "abs_residual": 8.0, "energy_increased": 0},
    }
    comp_status, paired = aggregate_paired_observations(base_obs, cand_obs_trap, expected_keys=["s1", "s2"])
    assert comp_status == "pass"
    assert "s1" in paired.regression_keys

    prov_b = ProvenanceRecord(code_sha="a" * 40, weight_sha256="1" * 64, weight_branch="ema_network", backend="fp32")
    prov_c = ProvenanceRecord(code_sha="a" * 40, weight_sha256="2" * 64, weight_branch="ema_network", backend="fp32")
    rep_reg = evaluate_experiment_acceptance(
        execution_status="complete",
        baseline_provenance=prov_b,
        candidate_provenance=prov_c,
        comparison_status=comp_status,
        paired_metrics=paired,
    )
    assert rep_reg.scientific_verdict == "regression"
    assert rep_reg.eligible_for_review is False

    # 4) Clean improvement beyond 5.23% noise band -> eligible_for_review (never auto-KEEP)
    cand_obs_good: dict[str, dict[str, Any]] = {
        "s1": {"rel_residual": 0.015, "abs_residual": 11.0, "energy_increased": 0},
        "s2": {"rel_residual": 0.035, "abs_residual": 7.5, "energy_increased": 0},
    }
    cs_good, pm_good = aggregate_paired_observations(base_obs, cand_obs_good, expected_keys=["s1", "s2"])
    rep_good = evaluate_experiment_acceptance(
        execution_status="complete",
        baseline_provenance=prov_b,
        candidate_provenance=prov_c,
        comparison_status=cs_good,
        paired_metrics=pm_good,
        repeat_spread_ratio=1.01,
    )
    assert rep_good.scientific_verdict == "eligible_for_review"
    assert rep_good.eligible_for_review is True


@pytest.mark.cuda
def test_add_contact_hessian6_refuses_silent_friction_zeroing_without_current() -> None:
    from nedo.bench_v2.scenes_batch1 import build_scene
    from nedo.energy.cloth_hessian import add_contact_hessian6, cloth_block_hessian6

    device = torch.device("cuda:0")
    prob = build_scene("manip_cloth_pinch_lift", device=device)
    x_c = prob.initial_positions.clone()
    b_c = prob.initial_body()
    ctrl = prob.control_at(0)
    ctx = prob.prepare_step(x_c.clone(), None if b_c is None else b_c.clone(), ctrl)

    # Fresh tensor with no cached Energy.gradient call and current=None must fail loudly when friction > 0
    x_fresh = x_c.float().clone()
    h6, _ = cloth_block_hessian6(prob.model, x_fresh, geometric=False)
    with pytest.raises(ValueError, match="requires `current`"):
        add_contact_hessian6(prob.model, x_fresh, h6, body_contact=ctx.body_contact, current=None)

    # Explicitly opting out of friction (body_friction=0.0) succeeds cleanly
    add_contact_hessian6(
        prob.model,
        x_fresh,
        h6,
        body_contact=ctx.body_contact,
        current=None,
        body_friction=0.0,
        cloth_friction=0.0,
    )
