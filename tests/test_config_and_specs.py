"""CPU unit tests for Pydantic v2 config dataclasses, checkpoint normalization, and experiment logging."""
from __future__ import annotations

import dataclasses
import importlib.util
import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml
from pydantic import ValidationError

from nedo.checkpoint import (
    _MULTIGRID_CONFIG_KEYS,
    CHECKPOINT_SCHEMA_VERSION,
    inference_weights,
    load_optimizer,
    save_checkpoint,
)
from nedo.config import (
    Config,
    Material,
    NetworkConfig,
    PhysicsConfig,
    SolverConfig,
    TetMaterial,
    load_config,
)
from nedo.train.config import DataConfig, TrainConfig, TrainingConfig, load_train_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_log_exp_module():
    path = REPO_ROOT / "scripts" / "research" / "log_exp.py"
    spec = importlib.util.spec_from_file_location("nedo_log_exp", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.cpu
def test_network_config_validation_and_invariants() -> None:
    cfg = NetworkConfig(
        width=128,
        depth=2,
        multigrid=True,
        hessian_features="diag3x3",
        coarsen_mode="stiffness_twin_amg",
        offset_min=-9.0,
        offset_max=2.0,
        krylov_dim=4,
    )
    assert cfg.width == 128
    assert cfg.coarsen_mode == "stiffness_twin_amg"
    assert cfg.krylov_dim == 4

    with pytest.raises(ValidationError):
        NetworkConfig(hessian_features="full3x3")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        NetworkConfig(coarsen_mode="unknown_amg")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        NetworkConfig(offset_min=1.0, offset_max=1.0)
    with pytest.raises(ValidationError):
        NetworkConfig(offset_min=2.0, offset_max=-1.0)
    with pytest.raises(ValidationError):
        NetworkConfig(krylov_dim=1)
    with pytest.raises(ValidationError):
        NetworkConfig(krylov_dim=-1)
    with pytest.raises(ValidationError):
        NetworkConfig(width=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        NetworkConfig(width=0)
    with pytest.raises(ValidationError):
        NetworkConfig(initial_scale=float("nan"))
    with pytest.raises(ValidationError):
        NetworkConfig(unknown_knob=True)  # type: ignore[call-arg]


@pytest.mark.cpu
def test_physics_solver_and_material_validation() -> None:
    for model in ("cubic", "ipc", "ipc_cloth"):
        assert PhysicsConfig(contact_model=model).contact_model == model
    with pytest.raises(ValidationError):
        PhysicsConfig(contact_model="bad")  # type: ignore[arg-type]
    for bad_eps in (0.0, -1e-3, 1.0, 1.5, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValidationError):
            PhysicsConfig(barrier_eps=bad_eps)
    with pytest.raises(ValidationError):
        PhysicsConfig(dt=0.0)
    with pytest.raises(ValidationError):
        PhysicsConfig(extra_field=1)  # type: ignore[call-arg]

    for init in ("inertial", "adaptive", "gravity"):
        assert SolverConfig(initialization=init).initialization == init
    with pytest.raises(ValidationError):
        SolverConfig(initialization="zero")  # type: ignore[arg-type]
    for bad_interval in (True, False, 0, -2, 1.5, "2", None):
        with pytest.raises(ValidationError, match="hessian_interval"):
            SolverConfig(hessian_interval=bad_interval)  # type: ignore[arg-type]
    for bad_iters in (True, 0, -1):
        with pytest.raises(ValidationError, match="iterations"):
            SolverConfig(iterations=bad_iters)  # type: ignore[arg-type]

    # YAML lists coerce to tuples for reserve fields while enforcing non-negative StrictInt elements.
    s = SolverConfig(grid_row_reserve=[1024, 2048], graph_pair_reserve=[64, 128])  # type: ignore[arg-type]
    assert s.grid_row_reserve == (1024, 2048)
    assert isinstance(s.grid_row_reserve, tuple)
    assert s.graph_pair_reserve == (64, 128)
    assert isinstance(s.graph_pair_reserve, tuple)
    with pytest.raises(ValidationError):
        SolverConfig(grid_row_reserve=[True, 10])  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        SolverConfig(unknown_flag=1)  # type: ignore[call-arg]

    tm = TetMaterial(density=1000.0, young_modulus=1e5, poisson_ratio=0.4)
    mu, lam_shifted = tm.lame
    assert math.isfinite(mu) and lam_shifted > mu
    for bad_nu in (-1.0, 0.5, 0.6, float("nan")):
        with pytest.raises(ValidationError):
            TetMaterial(poisson_ratio=bad_nu)
    with pytest.raises(ValidationError):
        Material(density=0.0)
    with pytest.raises(ValidationError):
        Material(bogus=1.0)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        Config(bogus=1)  # type: ignore[call-arg]


@pytest.mark.cpu
def test_train_config_validation() -> None:
    tc = TrainConfig()
    assert tc.unroll_steps == 1
    assert DataConfig().body_shape_range == [-3.0, 3.0]
    full = TrainingConfig()
    assert isinstance(full.to_dict(), dict)

    with pytest.raises(ValidationError):
        TrainConfig(unroll_steps=0)
    with pytest.raises(ValidationError):
        TrainConfig(unroll_steps=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        TrainConfig(unroll_weight_mode="exp")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        TrainConfig(grad_norm_mode="l1")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        TrainConfig(grad_asinh_scale=float("inf"))
    with pytest.raises(ValidationError):
        TrainConfig(dat_ste_mode="identity")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        TrainConfig(dat_unproj_weight=1.5)
    with pytest.raises(ValidationError):
        TrainConfig(not_a_field=1)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        DataConfig(not_a_field="x")  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        TrainingConfig(not_a_field=1)  # type: ignore[call-arg]


@pytest.mark.cpu
def test_dataclass_protocol_compatibility_for_locked_eval() -> None:
    """Locked src/nedo/eval/cloth_suite.py relies on __dataclass_fields__, replace(), and asdict()."""
    for cls in (NetworkConfig, Material, TetMaterial, PhysicsConfig, SolverConfig, Config, DataConfig, TrainConfig, TrainingConfig):
        assert dataclasses.is_dataclass(cls)
        assert hasattr(cls, "__dataclass_fields__")
        assert len(cls.__dataclass_fields__) > 0

    phys = PhysicsConfig()
    phys2 = dataclasses.replace(phys, contact_model="ipc_cloth", barrier_eps=5e-4)
    assert phys2.contact_model == "ipc_cloth"
    assert phys2.barrier_eps == 5e-4
    with pytest.raises(ValidationError):
        dataclasses.replace(phys, barrier_eps=1.5)

    sol = SolverConfig()
    sol2 = dataclasses.replace(sol, iterations=12, hessian_interval=3)
    assert sol2.iterations == 12
    assert sol2.hessian_interval == 3
    with pytest.raises(ValidationError):
        dataclasses.replace(sol, hessian_interval=0)

    cfg = Config(network=NetworkConfig(multigrid=True), physics=phys2, solver=sol2)
    as_dict = dataclasses.asdict(cfg)
    assert as_dict["network"]["multigrid"] is True
    assert as_dict["physics"]["contact_model"] == "ipc_cloth"
    assert as_dict["solver"]["hessian_interval"] == 3


@pytest.mark.cpu
def test_all_repo_yaml_configs_load_cleanly() -> None:
    yaml_paths = sorted((REPO_ROOT / "configs").rglob("*.yaml"))
    assert len(yaml_paths) >= 4
    for path in yaml_paths:
        raw = yaml.safe_load(path.read_text()) or {}
        if any(k in raw for k in ("base_config", "data", "train")):
            loaded = load_train_config(path)
            assert isinstance(loaded, TrainingConfig)
        else:
            loaded = load_config(path)
            assert isinstance(loaded, Config)


@pytest.mark.cpu
def test_checkpoint_canonical_config_and_validation(tmp_path: Path) -> None:
    # Dynamic derivation must track every NetworkConfig field beyond flat core keys.
    expected_mg_keys = set(NetworkConfig.__dataclass_fields__) - {"width", "depth", "initial_scale", "multigrid"}
    assert set(_MULTIGRID_CONFIG_KEYS) == expected_mg_keys
    assert {"krylov_dim", "rodrigues_coarse", "geom_features", "zero_dir_bias"} <= set(_MULTIGRID_CONFIG_KEYS)

    dummy_state = {"w": torch.zeros(2, 2)}

    # Schema 4: inference_weights stores the complete canonical config, so changing a default can never change the
    # meaning of a released checkpoint.
    mg_cfg = NetworkConfig(width=128, multigrid=True, coarsen_mode="stiffness_twin_amg", krylov_dim=4,
                           rodrigues_coarse=True)
    mg_ckpt = {"network": dummy_state, "config": {"network": dataclasses.asdict(mg_cfg)}}
    mg_inf = inference_weights(mg_ckpt)
    assert mg_inf["schema_version"] == CHECKPOINT_SCHEMA_VERSION
    assert mg_inf["config"]["network"] == mg_cfg.canonical()
    assert mg_inf["config"]["network"]["sa_amg_precond"] is True  # auto value resolved explicitly
    assert set(mg_inf["config"]["network"]) == set(NetworkConfig.__dataclass_fields__)

    # Legacy (schema <= 3) partial dicts are read with the frozen legacy defaults.
    flat_legacy = {"network": dummy_state, "config": {"network": {"width": 64, "depth": 1, "initial_scale": 1e-4}}}
    assert inference_weights(flat_legacy)["config"]["network"] == NetworkConfig(width=64).canonical()

    # Corrupt enum value in checkpoint network config must be rejected by load_optimizer(), even for flat networks
    # that never read the field.
    bad_ckpt = tmp_path / "bad_enum.pt"
    save_checkpoint(
        bad_ckpt,
        {"network": dummy_state, "config": {"network": {"width": 64, "coarsen_mode": "corrupt_mode"}}},
    )
    with pytest.raises(ValidationError):
        load_optimizer(bad_ckpt, device="cpu")

    # Unknown keys are rejected instead of silently dropped (a dropped behaviour flag would change the solver
    # without failing the strict state_dict load).
    bundled = REPO_ROOT / "checkpoints" / "2026-12-05.pt"
    raw_bundled = torch.load(bundled, map_location="cpu", weights_only=True)
    raw_bundled["config"]["network"]["future_experimental_flag_v9"] = 123
    unknown_ckpt = tmp_path / "unknown_key.pt"
    save_checkpoint(unknown_ckpt, raw_bundled)
    with pytest.raises(ValueError, match="future_experimental_flag_v9"):
        load_optimizer(unknown_ckpt, device="cpu", eval_mode=True)

    # Checkpoints from a newer schema fail loudly.
    raw_bundled = torch.load(bundled, map_location="cpu", weights_only=True)
    raw_bundled["schema_version"] = CHECKPOINT_SCHEMA_VERSION + 1
    future_ckpt = tmp_path / "future_schema.pt"
    save_checkpoint(future_ckpt, raw_bundled)
    with pytest.raises(ValueError, match="newer"):
        load_optimizer(future_ckpt, device="cpu")


@pytest.mark.cpu
def test_log_exp_models_and_ledger_compatibility(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    log_exp = _load_log_exp_module()
    ExperimentRow = log_exp.ExperimentRow
    UnifiedBenchSummary = log_exp.UnifiedBenchSummary

    # Every existing row in research/EXPERIMENTS.jsonl must validate against ExperimentRow.
    ledger_path = REPO_ROOT / "research" / "EXPERIMENTS.jsonl"
    if ledger_path.exists():
        lines = [line for line in ledger_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert lines
        for line in lines:
            parsed = json.loads(line)
            row = ExperimentRow.model_validate(parsed)
            assert row.to_ledger_dict() == parsed

    # Core None fields stay serialized; unset optional gate fields are omitted.
    minimal = ExperimentRow(
        ts="2026-12-12T00:00:00+08:00",
        exp_id="exp_minimal",
        decision="SCOUT",
        sha="abc1234",
        hypothesis="Minimal scout row",
    )
    dumped = minimal.to_ledger_dict()
    assert dumped["dev_gm"] is None
    assert dumped["holdout_gm"] is None
    assert dumped["p50_ms"] is None
    assert dumped["explosions"] is None
    assert dumped["inv_tet_frames"] is None
    for opt_key in ("stage1_pass", "tier0_pass", "ipc_zero_pen_pass", "non_freeze_pass", "n_violations", "wall_s"):
        assert opt_key not in dumped

    # Invalid decision, non-finite float, or extra fields must raise ValidationError.
    with pytest.raises(ValidationError):
        ExperimentRow(ts="2026-12-12T00:00:00Z", exp_id="x", decision="MAYBE", sha="abc", hypothesis="h")
    with pytest.raises(ValidationError):
        ExperimentRow(ts="2026-12-12T00:00:00Z", exp_id="x", decision="KEEP", sha="abc", hypothesis="h", dev_gm=float("nan"))
    with pytest.raises(ValidationError):
        ExperimentRow(ts="2026-12-12T00:00:00Z", exp_id="x", decision="KEEP", sha="abc", hypothesis="h", rogue_col=1)

    # UnifiedBenchSummary allows extra fields and extracts primary-K metrics cleanly.
    bench_payload: dict[str, Any] = {
        "name": "cand_v4",
        "git_sha": "deadbeef123456",
        "wall_s": 42.5,
        "extra_cluster_meta": {"node": "gpu-130"},
        "ks": [15, 30],
        "by_k": {
            "15": {"reports": {"cand_v4": {"stage1_pass": False, "violations": ["v1"]}}},
            "30": {
                "reports": {
                    "cand_v4": {
                        "stage1_pass": True,
                        "tier0_pass": True,
                        "ipc_zero_pen_pass": True,
                        "non_freeze_pass": True,
                        "violations": [],
                        "group_gm_rel_energy_gap": {"spec_lock": 0.0002, "contact_filter": 0.0006},
                    },
                },
            },
        },
    }
    summary = UnifiedBenchSummary.model_validate(bench_payload)
    extracted = log_exp._extract_unified_bench_metrics(summary)
    assert extracted == {
        "sha": "deadbee",
        "wall_s": 42.5,
        "stage1_pass": True,
        "tier0_pass": True,
        "ipc_zero_pen_pass": True,
        "non_freeze_pass": True,
        "n_violations": 0,
        "dev_gm": 0.0004,
    }

    # End-to-end CLI invocation with local JSON into an isolated temp ledger.
    summary_file = tmp_path / "bench_summary.json"
    summary_file.write_text(json.dumps(bench_payload), encoding="utf-8")
    tmp_ledger = tmp_path / "EXPERIMENTS.jsonl"
    monkeypatch.setattr(log_exp, "LEDGER", tmp_ledger)
    rc = log_exp.main([
        "--exp-id", "test_cli_run",
        "--decision", "KEEP",
        "--hypothesis", "Verify Pydantic log_exp CLI",
        "--lane", "lane0",
        "--metrics-json", str(summary_file),
        "--note", "ok",
    ])
    assert rc == 0
    written = json.loads(tmp_ledger.read_text(encoding="utf-8").strip())
    assert written["exp_id"] == "test_cli_run"
    assert written["sha"] == "deadbee"
    assert written["dev_gm"] == 0.0004
    assert written["stage1_pass"] is True
    assert written["n_violations"] == 0
    assert written["wall_s"] == 42.5
    assert written["holdout_gm"] is None
