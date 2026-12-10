"""CPU unit tests for the Typer CLI, YAML config inheritance, and checkpoint loading."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from nedo.checkpoint import load_optimizer
from nedo.cli import app
from nedo.config import load_config
from nedo.nn import FusedMultigridOptimizer, FusedOptimizer, fused_backend
from nedo.train import load_train_config

REPO_ROOT = Path(__file__).resolve().parents[1]
runner = CliRunner()


@pytest.mark.cpu
def test_default_and_training_configs_load() -> None:
    default_cfg = load_config(REPO_ROOT / "configs" / "default.yaml")
    assert default_cfg.network.width == 96
    assert default_cfg.physics.contact_model == "cubic"

    cloth_train = load_train_config(REPO_ROOT / "configs" / "train" / "cloth.yaml")
    assert cloth_train.network.multigrid is False
    assert cloth_train.solver.dat is False

    mg_train = load_train_config(REPO_ROOT / "configs" / "train" / "multigrid.yaml")
    assert mg_train.network.multigrid is True
    assert mg_train.train.unroll_steps == 4

    dat_train = load_train_config(REPO_ROOT / "configs" / "train" / "dat_ipc.yaml")
    assert dat_train.physics.contact_model == "ipc_cloth"
    assert dat_train.solver.dat is True
    assert dat_train.train.init_weights is not None
    assert Path(dat_train.train.init_weights).exists()


@pytest.mark.cpu
def test_all_bundled_checkpoints_load_and_dispatch() -> None:
    ckpt_paths = sorted((REPO_ROOT / "checkpoints").glob("*.pt"))
    assert len(ckpt_paths) >= 7
    for path in ckpt_paths:
        net = load_optimizer(path, device="cpu", eval_mode=True)
        backend = fused_backend(net)
        if net.multigrid:
            assert backend is FusedMultigridOptimizer, f"Unexpected backend for {path.name}: {backend}"
        else:
            assert backend is FusedOptimizer, f"Unexpected backend for {path.name}: {backend}"


@pytest.mark.cpu
def test_typer_cli_help_and_inspect() -> None:
    for argv in (["--help"], ["eval", "--help"], ["multiphysics", "--help"]):
        res = runner.invoke(app, argv)
        assert res.exit_code == 0, res.output

    ckpt = REPO_ROOT / "checkpoints" / "2026-12-10-foundation-v2-w128.pt"
    res = runner.invoke(app, ["inspect", str(ckpt)])
    assert res.exit_code == 0, res.output
    payload = json.loads(res.stdout)
    assert payload["architecture"] == "MultigridOptimizer"
    assert payload["fused_backend"] == "FusedMultigridOptimizer"
    assert payload["parameters"] == 409644
