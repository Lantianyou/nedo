"""CPU unit tests for the canonical Typer CLI, YAML config loading, and NPCO v2 checkpoints."""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import pytest
import torch
from typer.testing import CliRunner

from nedo.checkpoint import load_optimizer
from nedo.cli import app
from nedo.config import load_config
from nedo.data.prepare import PrepareConfig, load_prepare_config
from nedo.network import (
    NPCO_V2_SCHEMA_VERSION,
    ModelEMA,
    NPCOv2Net,
    count_parameters,
    load_npco_v2_checkpoint,
    save_npco_v2_checkpoint,
)
from nedo.solver import NPCOv2Config

REPO_ROOT = Path(__file__).resolve().parents[1]
runner = CliRunner()


def test_default_and_prepare_configs_load() -> None:
    default_path = REPO_ROOT / "configs" / "default.yaml"
    default_cfg = load_config(default_path)
    assert default_cfg.material.density == pytest.approx(0.2)
    assert default_cfg.material.tri_ke == pytest.approx(10.0)
    assert default_cfg.physics.contact_model == "cubic"
    assert default_cfg.physics.gravity == pytest.approx(9.81)
    assert default_cfg.solver.iterations == 30
    assert default_cfg.solver.dat is True
    assert default_cfg.solver.initialization == "adaptive"

    prep_cfg = load_prepare_config(default_path)
    assert isinstance(prep_cfg, PrepareConfig)
    assert prep_cfg.physics.body_contact_radius == pytest.approx(0.002)
    assert "tshirt" in prep_cfg.data.hood_garments
    assert Path(prep_cfg.data.smpl_root).is_absolute()


def test_npco_v2_checkpoint_roundtrip_legacy_migration_and_inspect(tmp_path: Path) -> None:
    dev = torch.device("cpu")
    torch.manual_seed(7)
    cfg = NPCOv2Config(
        width=32,
        latent_dim=8,
        use_learned_vcycle=True,
        w_d=0.4,
        w_c=0.1,
        amg_contact_mult=50.0,
    )
    model = NPCOv2Net(use_learned_vcycle=cfg.use_learned_vcycle, width=cfg.width, latent_dim=cfg.latent_dim).to(dev)
    ema = ModelEMA(model, decay=0.95)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.02)

    ckpt_path = tmp_path / "npco_v2_roundtrip.pt"
    save_npco_v2_checkpoint(
        ckpt_path,
        model,
        cfg,
        ema=ema,
        step=123,
        metadata={"tag": "unit_test", "families": ["proc_cloth", "hoi_manip"]},
    )

    loaded_ema, loaded_cfg, meta = load_npco_v2_checkpoint(ckpt_path, device=dev, use_ema=True)
    assert loaded_cfg == cfg
    assert meta["step"] == 123
    assert meta["used_ema"] is True
    assert meta["tag"] == "unit_test"
    assert meta["families"] == ["proc_cloth", "hoi_manip"]
    for p_got, p_exp in zip(loaded_ema.parameters(), ema.shadow.parameters()):
        assert float((p_got - p_exp).abs().max().item()) == 0.0

    # Legacy split trust-weight migration (w_d_train/w_d_eval, w_c_train/w_c_eval -> unified w_d/w_c)
    raw_payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    legacy_cfg = dict(raw_payload["config"])
    legacy_cfg.pop("w_d")
    legacy_cfg.pop("w_c")
    legacy_cfg["w_d_train"] = 0.25
    legacy_cfg["w_d_eval"] = 0.25
    legacy_cfg["w_c_train"] = 0.05
    legacy_cfg["w_c_eval"] = 0.05
    legacy_match = tmp_path / "legacy_match.pt"
    torch.save({**raw_payload, "config": legacy_cfg}, legacy_match)
    _, mig_cfg, _ = load_npco_v2_checkpoint(legacy_match, device=dev)
    assert mig_cfg.w_d == pytest.approx(0.25)
    assert mig_cfg.w_c == pytest.approx(0.05)

    # Mismatched legacy train vs eval keys prefer eval value with a warning
    legacy_mismatch_cfg = dict(legacy_cfg)
    legacy_mismatch_cfg["w_d_train"] = 0.20
    legacy_mismatch_cfg["w_d_eval"] = 0.30
    legacy_mismatch = tmp_path / "legacy_mismatch.pt"
    torch.save({**raw_payload, "config": legacy_mismatch_cfg}, legacy_mismatch)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _, mism_cfg, _ = load_npco_v2_checkpoint(legacy_mismatch, device=dev)
    assert mism_cfg.w_d == pytest.approx(0.30)
    assert any("w_d_train" in str(w.message) for w in caught)

    # Unknown config keys must be rejected loudly
    bad_cfg = dict(raw_payload["config"])
    bad_cfg["unknown_future_knob"] = 42
    unknown_path = tmp_path / "unknown_key.pt"
    torch.save({**raw_payload, "config": bad_cfg}, unknown_path)
    with pytest.raises(ValueError, match="unknown_future_knob"):
        load_npco_v2_checkpoint(unknown_path, device=dev)

    # `nedo inspect <tmp_ckpt>` JSON output contract
    res = runner.invoke(app, ["inspect", str(ckpt_path)])
    assert res.exit_code == 0, res.output
    info = json.loads(res.stdout)
    assert info["arch"] == "npco_v2"
    assert info["schema_version"] == NPCO_V2_SCHEMA_VERSION
    assert isinstance(info["sha256"], str) and len(info["sha256"]) == 64
    assert info["parameters"] == count_parameters(model)
    assert info["step"] == 123
    assert info["used_ema"] is True
    assert info["config"]["width"] == 32
    assert info["config"]["w_d"] == pytest.approx(0.4)
    assert info["metadata"] == {"tag": "unit_test", "families": ["proc_cloth", "hoi_manip"]}


def test_typer_cli_help_and_retired_multiphysics_removed() -> None:
    for argv in (
        ["--help"],
        ["train", "--help"],
        ["eval", "--help"],
        ["eval", "npco", "--help"],
        ["infer", "--help"],
        ["inspect", "--help"],
    ):
        res = runner.invoke(app, argv)
        assert res.exit_code == 0, f"argv={argv} failed:\n{res.output}"

    root_help = runner.invoke(app, ["--help"])
    assert "multiphysics" not in root_help.stdout
    retired = runner.invoke(app, ["multiphysics", "--help"])
    assert retired.exit_code != 0


def test_locked_exam_load_optimizer_stub_raises_not_implemented(tmp_path: Path) -> None:
    with pytest.raises(NotImplementedError, match="load_npco_v2_checkpoint"):
        load_optimizer(tmp_path / "legacy.pt", device="cpu")


def test_bundled_npco_v2_checkpoint_loads_and_inspects() -> None:
    ckpt = REPO_ROOT / "checkpoints" / "npco_v2.pt"
    assert ckpt.is_file(), f"Missing bundled NPCO v2 checkpoint at {ckpt}"
    model, cfg, meta = load_npco_v2_checkpoint(ckpt, device="cpu", use_ema="auto", eval_mode=True)
    assert isinstance(model, NPCOv2Net)
    assert cfg.width == 64
    assert cfg.latent_dim == 16
    assert cfg.w_d == pytest.approx(0.35)
    assert cfg.w_c == pytest.approx(0.15)
    assert int(meta["step"]) > 0
    assert isinstance(meta["weights_sha256"], str) and len(meta["weights_sha256"]) == 64
    assert meta["weight_branch"] in ("ema_network", "network")

    # Requesting EMA strictly when checkpoint has no ema_network must fail loudly (no silent fallback)
    if not meta["has_ema"]:
        with pytest.raises(KeyError, match="ema_network"):
            load_npco_v2_checkpoint(ckpt, device="cpu", use_ema=True, eval_mode=True)

    res = runner.invoke(app, ["inspect", str(ckpt)])
    assert res.exit_code == 0, res.output
    info = json.loads(res.stdout)
    assert info["arch"] == "npco_v2"
    assert info["schema_version"] == NPCO_V2_SCHEMA_VERSION
    assert info["parameters"] == count_parameters(model)
    assert info["weights_sha256"] == meta["weights_sha256"]
    assert info["weight_branch"] == meta["weight_branch"]
