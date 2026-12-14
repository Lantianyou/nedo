"""CPU unit tests for Pydantic v2 config dataclasses, NPCO v2 checkpoint schemas, and experiment logging."""
from __future__ import annotations

import dataclasses
import importlib.util
import json
import math
import warnings
from pathlib import Path
from typing import Any

import pytest
import torch
from pydantic import ValidationError

from nedo.config import (
    Config,
    Material,
    PhysicsConfig,
    SolverConfig,
    TetMaterial,
    load_config,
)
from nedo.data.prepare import (
    DataConfig,
    PrepareConfig,
    PreparePhysicsConfig,
    load_prepare_config,
)
from nedo.network import (
    NPCO_V2_SCHEMA_VERSION,
    ModelEMA,
    NPCOv2Net,
    load_npco_v2_checkpoint,
    save_npco_v2_checkpoint,
)
from nedo.solver import NPCOv2Config
from nedo.train import NPCOv2TrainConfig

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_log_exp_module():
    path = REPO_ROOT / "scripts" / "research" / "log_exp.py"
    spec = importlib.util.spec_from_file_location("nedo_log_exp", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_npco_v2_config_and_train_config_invariants() -> None:
    cfg = NPCOv2Config(
        width=64,
        latent_dim=16,
        use_learned_vcycle=True,
        subspace_mode="anchored_4d",
        w_d=0.35,
        w_c=0.15,
        amg_contact_mult=50.0,
    )
    assert cfg.width == 64
    assert cfg.latent_dim == 16
    assert cfg.use_learned_vcycle is True
    assert cfg.subspace_mode == "anchored_4d"
    assert cfg.w_d == pytest.approx(0.35)
    assert cfg.w_c == pytest.approx(0.15)
    assert cfg.amg_contact_mult == pytest.approx(50.0)
    assert cfg.use_fused_kernels is True

    cfg2 = dataclasses.replace(cfg, width=128, w_d=0.25, tier1_n_cg=4)
    assert cfg2.width == 128
    assert cfg2.w_d == pytest.approx(0.25)
    assert cfg2.tier1_n_cg == 4
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.width = 32  # type: ignore[misc]

    tcfg = NPCOv2TrainConfig()
    assert tcfg.total_steps == 600
    assert tcfg.k_choices == (8, 15)
    assert tcfg.max_escalations_train == 0
    assert tcfg.episodes_per_step == 4
    tcfg2 = dataclasses.replace(tcfg, total_steps=100, k_choices=(6, 12))
    assert tcfg2.total_steps == 100
    assert tcfg2.k_choices == (6, 12)
    with pytest.raises(dataclasses.FrozenInstanceError):
        tcfg.lr = 1e-3  # type: ignore[misc]


def test_physics_solver_and_material_validation() -> None:
    for model in ("cubic", "ipc", "ipc_cloth"):
        assert PhysicsConfig(contact_model=model).contact_model == model
    with pytest.raises(ValidationError):
        PhysicsConfig(contact_model="bad")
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


def test_load_config_ignores_legacy_network_key_and_prepare_config_validation(tmp_path: Path) -> None:
    assert DataConfig().body_shape_range == [-3.0, 3.0]
    prep = PrepareConfig()
    assert isinstance(prep.to_dict(), dict)

    with pytest.raises(ValidationError):
        DataConfig(not_a_field="x")  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        PreparePhysicsConfig(body_contact_radius=-0.01)
    with pytest.raises(ValidationError):
        PrepareConfig(not_a_field=1)  # type: ignore[call-arg]

    # Legacy YAML with removed `network:` and `train:` sections still loads cleanly via load_config & load_prepare_config
    legacy_yaml = tmp_path / "legacy_scene.yaml"
    legacy_yaml.write_text(
        "network:\n  width: 96\n  multigrid: true\n"
        "train:\n  unroll_steps: 4\n"
        "material:\n  density: 0.3\n"
        "physics:\n  contact_model: ipc_cloth\n  body_contact_radius: 0.003\n"
        "solver:\n  iterations: 15\n  dat: true\n"
        "data:\n  smpl_root: ./smpl\n",
        encoding="utf-8",
    )
    loaded_cfg = load_config(legacy_yaml)
    assert loaded_cfg.material.density == pytest.approx(0.3)
    assert loaded_cfg.physics.contact_model == "ipc_cloth"
    assert loaded_cfg.solver.iterations == 15

    loaded_prep = load_prepare_config(legacy_yaml)
    assert loaded_prep.physics.body_contact_radius == pytest.approx(0.003)
    assert Path(loaded_prep.data.smpl_root) == (tmp_path / "smpl").resolve()

    # Cyclic base_config inheritance must be rejected
    cyc_a = tmp_path / "cyc_a.yaml"
    cyc_b = tmp_path / "cyc_b.yaml"
    cyc_a.write_text("base_config: cyc_b.yaml\n", encoding="utf-8")
    cyc_b.write_text("base_config: cyc_a.yaml\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Cyclic"):
        load_prepare_config(cyc_a)


def test_dataclass_protocol_compatibility_for_locked_eval() -> None:
    """Locked src/nedo/bench_v2/ and src/nedo/eval/ rely on __dataclass_fields__, replace(), and asdict()."""
    for cls in (
        Material,
        TetMaterial,
        PhysicsConfig,
        SolverConfig,
        Config,
        DataConfig,
        PreparePhysicsConfig,
        PrepareConfig,
        NPCOv2Config,
        NPCOv2TrainConfig,
    ):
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

    cfg = Config(physics=phys2, solver=sol2)
    as_dict = dataclasses.asdict(cfg)
    assert as_dict["physics"]["contact_model"] == "ipc_cloth"
    assert as_dict["solver"]["hessian_interval"] == 3


def test_all_repo_yaml_configs_load_cleanly() -> None:
    yaml_paths = sorted((REPO_ROOT / "configs").rglob("*.yaml"))
    assert len(yaml_paths) >= 1
    for path in yaml_paths:
        loaded = load_config(path)
        assert isinstance(loaded, Config)
        prep = load_prepare_config(path)
        assert isinstance(prep, PrepareConfig)


def test_npco_v2_checkpoint_schema_and_validation(tmp_path: Path) -> None:
    dev = torch.device("cpu")
    torch.manual_seed(11)
    cfg = NPCOv2Config(width=32, latent_dim=8, use_learned_vcycle=True, w_d=0.35, w_c=0.15)
    net = NPCOv2Net(use_learned_vcycle=cfg.use_learned_vcycle, width=cfg.width, latent_dim=cfg.latent_dim).to(dev)
    ema = ModelEMA(net, decay=0.9)

    ckpt_path = tmp_path / "valid.pt"
    save_npco_v2_checkpoint(ckpt_path, net, cfg, ema=ema, step=10, metadata={"note": "schema_check"})
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert raw["schema_version"] == NPCO_V2_SCHEMA_VERSION
    assert raw["arch"] == "npco_v2"
    assert set(raw["config"]) == {f.name for f in dataclasses.fields(NPCOv2Config)}

    # Legacy split w_d_train/w_d_eval keys migrate cleanly (with warning on mismatch)
    legacy_cfg = {k: v for k, v in raw["config"].items() if k not in ("w_d", "w_c")}
    legacy_cfg.update({"w_d_train": 0.25, "w_d_eval": 0.45, "w_c_train": 0.05, "w_c_eval": 0.05})
    legacy_ckpt = tmp_path / "legacy_split.pt"
    torch.save({**raw, "config": legacy_cfg}, legacy_ckpt)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _, migrated_cfg, _ = load_npco_v2_checkpoint(legacy_ckpt, device=dev)
    assert migrated_cfg.w_d == pytest.approx(0.45)
    assert migrated_cfg.w_c == pytest.approx(0.05)
    assert caught

    # Unknown config keys are rejected instead of silently dropped
    bad_cfg = {**raw["config"], "future_experimental_flag_v9": 123}
    unknown_ckpt = tmp_path / "unknown_key.pt"
    torch.save({**raw, "config": bad_cfg}, unknown_ckpt)
    with pytest.raises(ValueError, match="future_experimental_flag_v9"):
        load_npco_v2_checkpoint(unknown_ckpt, device=dev)

    # Newer / wrong schema version fails loudly
    future_ckpt = tmp_path / "future_schema.pt"
    torch.save({**raw, "schema_version": NPCO_V2_SCHEMA_VERSION + 1}, future_ckpt)
    with pytest.raises(ValueError, match="schema_version"):
        load_npco_v2_checkpoint(future_ckpt, device=dev)

    # Wrong arch fails loudly
    wrong_arch = tmp_path / "wrong_arch.pt"
    torch.save({**raw, "arch": "legacy_v6"}, wrong_arch)
    with pytest.raises(ValueError, match="npco_v2"):
        load_npco_v2_checkpoint(wrong_arch, device=dev)

    # Missing config mapping fails loudly
    no_cfg = tmp_path / "no_cfg.pt"
    torch.save({k: v for k, v in raw.items() if k != "config"}, no_cfg)
    with pytest.raises(KeyError, match="config"):
        load_npco_v2_checkpoint(no_cfg, device=dev)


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
