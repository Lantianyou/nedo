"""CPU unit tests for RunManifest, CheckpointLineage, nedo inspect, and log_exp --manifest."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pytest
from pydantic import ValidationError
from scripts.research import log_exp
from typer.testing import CliRunner

from nedo.checkpoint import (
    CHECKPOINT_SCHEMA_VERSION,
    build_optimizer_from_config,
    extract_lineage,
    inference_weights,
    load_checkpoint,
    save_checkpoint,
)
from nedo.cli import app
from nedo.config import NetworkConfig
from nedo.manifest import (
    CheckpointLineage,
    RunManifest,
    canonical_config_hash,
    capture_environment,
    detect_git_state,
    infer_algorithm_id,
    load_manifest,
    make_run_id,
    sha256_file,
    write_manifest,
)

pytestmark = pytest.mark.cpu
runner = CliRunner()


def test_canonical_config_hash_and_algorithm_id() -> None:
    cfg_a = NetworkConfig(
        width=128,
        multigrid=True,
        coarse_depth=6,
        coarsen_mode="stiffness_twin_amg",
        krylov_dim=28,
        rodrigues_coarse=True,
        spectral_film=True,
    )
    assert infer_algorithm_id(cfg_a) == "mg-w128-d1-cd6-stiffness_twin_amg-krylov28-rodrigues-film"
    assert infer_algorithm_id(NetworkConfig(width=96, depth=2, multigrid=False)) == "flat-w96-d2"

    # Key order independence
    h1 = canonical_config_hash({"b": 2, "a": 1, "nested": {"y": True, "x": False}})
    h2 = canonical_config_hash({"a": 1, "nested": {"x": False, "y": True}, "b": 2})
    assert h1 == h2 and len(h1) == 64


def test_detect_git_state_env_override_and_checkout_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("NEDO_GIT_SHA", "deadbeef1234")
    sha, dirty = detect_git_state(tmp_path)
    assert sha == "deadbeef1234"
    assert dirty is False

    monkeypatch.delenv("NEDO_GIT_SHA", raising=False)
    fake_checkout = tmp_path / "checkouts" / "1f375b1"
    fake_checkout.mkdir(parents=True)
    sha2, dirty2 = detect_git_state(fake_checkout)
    assert sha2 == "1f375b1"
    assert dirty2 is False


def test_run_manifest_roundtrip_and_strict_schema(tmp_path: Path) -> None:
    cfg = NetworkConfig(width=32, multigrid=True, coarse_depth=2)
    env = capture_environment(world_size=4)
    assert env.world_size == 4
    assert env.python

    manifest = RunManifest(
        run_id=make_run_id("w5_test", "39acd84"),
        run_name="w5_test",
        run_kind="train_generalist",
        algorithm_id=infer_algorithm_id(cfg),
        git_sha="39acd84",
        config_hash=canonical_config_hash(cfg),
        network_config=asdict(cfg),
        families=["cloth", "tet", "rod", "abd", "coupled"],
        seed=42,
        n_params=12345,
        environment=env,
        artifacts={"train_log": "train.jsonl"},
    )
    path = tmp_path / "run_manifest.json"
    write_manifest(path, manifest)
    loaded = load_manifest(path)
    assert loaded == manifest

    with pytest.raises(ValidationError):
        RunManifest.model_validate({**manifest.model_dump(mode="json"), "unknown_field": 1})


def test_checkpoint_lineage_weights_only_roundtrip_and_inspect(tmp_path: Path) -> None:
    cfg = NetworkConfig(width=16, depth=1, multigrid=False)
    net = build_optimizer_from_config(cfg, device="cpu", train=False)
    manifest = RunManifest(
        run_id="20261212T000000Z_unit_39acd84_abcdef",
        run_name="unit",
        run_kind="train_cloth",
        algorithm_id=infer_algorithm_id(cfg),
        git_sha="39acd84",
        config_hash=canonical_config_hash(cfg),
        network_config=asdict(cfg),
        environment=capture_environment(),
    )
    lineage = manifest.make_checkpoint_lineage(step=200, variant="raw")
    payload = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "step": 200,
        "network": net.state_dict(),
        "config": {"network": asdict(cfg)},
        "lineage": lineage.model_dump(mode="json"),
    }
    raw_path = tmp_path / "weights_raw.pt"
    save_checkpoint(raw_path, payload)

    # Must load cleanly under weights_only=True
    reloaded = load_checkpoint(raw_path)
    parsed = extract_lineage(reloaded)
    assert isinstance(parsed, CheckpointLineage)
    assert parsed.run_id == manifest.run_id
    assert parsed.step == 200
    assert parsed.variant == "raw"

    # inference_weights preserves lineage and marks variant="inference"
    inf_payload = inference_weights(reloaded)
    inf_path = tmp_path / "weights_inf.pt"
    save_checkpoint(inf_path, inf_payload)
    inf_reloaded = load_checkpoint(inf_path)
    inf_lineage = extract_lineage(inf_reloaded)
    assert inf_lineage is not None
    assert inf_lineage.variant == "inference"
    assert inf_lineage.run_id == manifest.run_id
    assert inf_reloaded["schema_version"] == CHECKPOINT_SCHEMA_VERSION

    # Legacy checkpoints without lineage return None cleanly
    assert extract_lineage({"network": {}, "config": {"network": {}}}) is None

    # `nedo inspect` emits checkpoint_sha256, schema_version, and lineage
    res = runner.invoke(app, ["inspect", str(inf_path)])
    assert res.exit_code == 0, res.output
    info = json.loads(res.stdout)
    assert info["checkpoint_sha256"] == sha256_file(inf_path)
    assert info["schema_version"] == CHECKPOINT_SCHEMA_VERSION
    assert info["lineage"]["run_id"] == manifest.run_id
    assert info["lineage"]["variant"] == "inference"


def test_log_exp_ingests_run_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ledger = tmp_path / "EXPERIMENTS.jsonl"
    monkeypatch.setattr(log_exp, "LEDGER", ledger)

    cfg = NetworkConfig(width=64, multigrid=True, coarse_depth=4, krylov_dim=16)
    manifest = RunManifest(
        run_id="20261212T000000Z_exp_abc1234_112233",
        run_name="exp",
        run_kind="train_generalist",
        status="completed",
        algorithm_id=infer_algorithm_id(cfg),
        git_sha="abc1234567890",
        config_hash="f" * 64,
        network_config=asdict(cfg),
        parent_checkpoint="/data/shared/base.pt",
        parent_checkpoint_sha256="a" * 64,
        latest_step=1000,
        latest_checkpoint="weights_ema_latest.pt",
        latest_checkpoint_sha256="b" * 64,
        environment=capture_environment(),
    )
    m_path = tmp_path / "run_manifest.json"
    write_manifest(m_path, manifest)

    rc = log_exp.main([
        "--exp-id", "exp_manifest_test",
        "--decision", "SCOUT",
        "--hypothesis", "Verify manifest ingestion",
        "--lane", "lane1",
        "--manifest", str(m_path),
    ])
    assert rc == 0
    rows = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 1
    row = rows[0]
    assert row["sha"] == "abc1234"
    assert row["run_id"] == manifest.run_id
    assert row["algorithm_id"] == manifest.algorithm_id
    assert row["config_hash"] == "f" * 64
    assert row["parent_ckpt_sha256"] == "a" * 64
    assert row["ckpt_sha256"] == "b" * 64
