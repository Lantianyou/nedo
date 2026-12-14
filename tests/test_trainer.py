"""Unit and integration tests for PR 3: NPCO v2 checkpointing, CoupledSystemOracle, and unified W=1 trainer."""
from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
from tests.test_npco import _PureSpringOracle

from nedo.bench_hoi.scenes_hoi import build_hoi_scene
from nedo.bench_v2.scenes_batch1 import build_scene
from nedo.benchmark import BenchProblemOracle, NPCOv2BenchSolver
from nedo.data.coupled import CoupledCurriculumSampler
from nedo.network import (
    ModelEMA,
    NPCOv2Net,
    load_npco_v2_checkpoint,
    save_npco_v2_checkpoint,
)
from nedo.solver import (
    CoupledSystemOracle,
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

# ---------------------------------------------------------------------------
# 1. CPU Tests (Must Pass Under CUDA_VISIBLE_DEVICES="")
# ---------------------------------------------------------------------------


def test_checkpoint_roundtrip_ema_and_schema_validation(tmp_path: Path) -> None:
    dev = torch.device("cpu")
    torch.manual_seed(13)
    cfg = NPCOv2Config(width=32, latent_dim=8, use_learned_vcycle=True, max_escalations=2, tier1_n_cg=3)
    net = NPCOv2Net(use_learned_vcycle=cfg.use_learned_vcycle, width=cfg.width, latent_dim=cfg.latent_dim).to(dev)
    ema = ModelEMA(net, decay=0.9)

    # Perturb raw weights so EMA differs from raw
    with torch.no_grad():
        for p in net.parameters():
            p.add_(0.05)

    ckpt_path = tmp_path / "npco_v2_test.pt"
    save_npco_v2_checkpoint(
        ckpt_path, net, cfg, ema=ema, step=42, metadata={"families": ["cloth", "hoi"]}
    )

    loaded_ema, loaded_cfg, meta_ema = load_npco_v2_checkpoint(ckpt_path, device=dev, use_ema=True)
    assert loaded_cfg == cfg
    assert meta_ema["step"] == 42
    assert meta_ema["used_ema"] is True
    assert meta_ema["families"] == ["cloth", "hoi"]
    for p_got, p_exp in zip(loaded_ema.parameters(), ema.shadow.parameters()):
        assert float((p_got - p_exp).abs().max().item()) == 0.0

    loaded_raw, _, meta_raw = load_npco_v2_checkpoint(ckpt_path, device=dev, use_ema=False)
    assert meta_raw["used_ema"] is False
    for p_got, p_exp in zip(loaded_raw.parameters(), net.parameters()):
        assert float((p_got - p_exp).abs().max().item()) == 0.0

    # Reject bad schema version
    bad_path = tmp_path / "bad_schema.pt"
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    payload["schema_version"] = 999
    torch.save(payload, bad_path)
    with pytest.raises(ValueError, match="schema_version"):
        load_npco_v2_checkpoint(bad_path, device=dev)


def test_episode_pool_stratified_balance_and_trainer_cpu(tmp_path: Path) -> None:
    dev = torch.device("cpu")
    torch.manual_seed(21)

    oracle_smooth = _PureSpringOracle(nx=4, ny=4, device=dev, floor_z=None)
    oracle_contact = _PureSpringOracle(nx=4, ny=4, device=dev, floor_z=-0.03)

    def _make_state(o: _PureSpringOracle, dz: float) -> PhysicsState:
        x0 = o.rest_positions.double()
        inertial = x0.clone()
        inertial[~o.pinned, 2] -= dz
        return PhysicsState(x=x0.clone(), x_prev=x0.clone(), v_prev=torch.zeros_like(x0), inertial=inertial, x_lag=x0.clone())

    pool = EpisodePool(
        [
            TrainingEpisode("smooth", "spring_smooth", oracle_smooth, lambda: _make_state(oracle_smooth, 0.05)),
            TrainingEpisode("contact", "spring_floor", oracle_contact, lambda: _make_state(oracle_contact, 0.08)),
        ],
        seed=0,
    )
    batch = pool.sample_batch(4)
    fams = [e.family for e in batch]
    assert fams.count("smooth") == 2 and fams.count("contact") == 2

    cfg = NPCOv2Config(width=32, latent_dim=8, use_learned_vcycle=True, bptt_window=1, max_escalations=0)
    tcfg = NPCOv2TrainConfig(
        total_steps=3,
        lr=1e-3,
        episodes_per_step=2,
        k_choices=(3,),
        max_escalations_train=0,
        save_interval=3,
        seed=0,
    )
    model = NPCOv2Net(use_learned_vcycle=True, width=32, latent_dim=8).to(dev)
    init_snap = {k: v.detach().clone() for k, v in model.state_dict().items()}

    trainer = NPCOv2Trainer(model, cfg, tcfg, pool)
    out_dir = tmp_path / "run_cpu"
    hist = trainer.train(3, out_dir=out_dir)

    assert len(hist) == 3
    for m in hist:
        assert m.valid_episodes == 2
        assert math.isfinite(m.loss_total) and math.isfinite(m.grad_norm) and m.grad_norm > 0.0
        assert set(m.family_losses.keys()) == {"smooth", "contact"}

    # Verify all 4 head groups actually updated!
    for prefix in ("head_fine.", "head_coarse.", "smoother_omega_head.", "coarse_spd_head."):
        delta = sum(
            float((model.state_dict()[k] - init_snap[k]).abs().sum().item())
            for k in init_snap
            if k.startswith(prefix)
        )
        assert delta > 0.0, f"Expected non-zero weight update for {prefix}"

    assert (out_dir / "weights_latest.pt").is_file()
    assert (out_dir / "weights_ema_000003.pt").is_file()
    assert (out_dir / "metrics.jsonl").is_file()

    # Load saved EMA checkpoint and run inference cleanly
    loaded, loaded_cfg, _ = load_npco_v2_checkpoint(out_dir / "weights_latest.pt", device=dev, use_ema=True)
    solver = UnifiedSolver(loaded, loaded_cfg)
    st = _make_state(oracle_contact, 0.08)
    opt = solver.solve_frame(
        oracle_contact,
        st,
        OptimizerState.zeros(oracle_contact.num_nodes, 8, dev),
        SolverBudget(K=4),
        record_trace=False,
    )
    assert not opt.telemetry.exploded


# ---------------------------------------------------------------------------
# 2. CUDA Integration Tests (CoupledCurriculumSampler + Multi-Family Trainer)
# ---------------------------------------------------------------------------


@pytest.mark.cuda
def test_coupled_oracle_and_multifamily_trainer_cuda(tmp_path: Path) -> None:
    dev = torch.device("cuda")
    torch.manual_seed(31)

    sampler = CoupledCurriculumSampler(device=dev, seed=7)
    sys_4way = sampler.sample(0, combination="4way")
    oracle_4way = CoupledSystemOracle(sys_4way)

    prob_cnt = build_scene("cnt_bilateral_pinch", device=dev)
    oracle_cnt = BenchProblemOracle(prob_cnt)

    prob_hoi = build_hoi_scene("hoi_soft_pad_rigid_twist", device=dev)
    oracle_hoi = BenchProblemOracle(prob_hoi)

    def _mk_cnt():
        x = prob_cnt.initial_positions.clone()
        b = prob_cnt.initial_body()
        ctrl = prob_cnt.control_at(0)
        return oracle_cnt.make_physics_state(x, torch.zeros_like(x), b, ctrl, prob_cnt.prepare_step(x, b, ctrl))

    def _mk_hoi():
        x = prob_hoi.initial_positions.clone()
        b = prob_hoi.initial_body()
        ctrl = prob_hoi.control_at(0)
        return oracle_hoi.make_physics_state(x, torch.zeros_like(x), b, ctrl, prob_hoi.prepare_step(x, b, ctrl))

    pool = EpisodePool(
        [
            TrainingEpisode("coupled_4way", sys_4way.name, oracle_4way, oracle_4way.make_physics_state),
            TrainingEpisode("contact_manip", "cnt_bilateral_pinch", oracle_cnt, _mk_cnt),
            TrainingEpisode("hoi_manip", "hoi_soft_pad_rigid_twist", oracle_hoi, _mk_hoi),
        ],
        seed=0,
    )

    cfg = NPCOv2Config(width=32, latent_dim=8, use_learned_vcycle=True, bptt_window=1, use_fused_kernels=True)
    tcfg = NPCOv2TrainConfig(
        total_steps=2,
        lr=8e-4,
        episodes_per_step=3,
        k_choices=(4,),
        max_escalations_train=0,
        save_interval=2,
        seed=0,
    )
    model = NPCOv2Net(use_learned_vcycle=True, width=32, latent_dim=8).to(dev)
    trainer = NPCOv2Trainer(model, cfg, tcfg, pool)
    out_dir = tmp_path / "run_cuda"
    hist = trainer.train(2, out_dir=out_dir)

    assert len(hist) == 2
    assert all(m.valid_episodes == 3 and math.isfinite(m.loss_total) and m.grad_norm > 0.0 for m in hist)

    # Load saved checkpoint into NPCOv2BenchSolver and certify 0 penetrations on HOI
    loaded, loaded_cfg, _ = load_npco_v2_checkpoint(out_dir / "weights_latest.pt", device=dev, use_ema=True)
    bs = NPCOv2BenchSolver(loaded, loaded_cfg, name="npco_v2_trained")
    bs.reset_scene(prob_hoi)
    x0 = prob_hoi.initial_positions.clone()
    v0 = torch.zeros_like(x0)
    b0 = prob_hoi.initial_body()
    ctrl0 = prob_hoi.control_at(0)
    out = bs.solve_step(prob_hoi, x0, v0, b0, ctrl0, prob_hoi.prepare_step(x0, b0, ctrl0), K=6)
    assert not out.exploded
    assert bool(torch.isfinite(out.positions).all())
    assert prob_hoi.audit_penetrations(x0, out.positions, b0, out.body_positions).total_violations == 0
