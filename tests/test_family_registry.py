"""Tests for FamilyAdapter protocol, FamilyStats, registry, GradSync, config groups, and YAML migration."""
from __future__ import annotations

import importlib
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import yaml

from nedo.train.multiphysics import family, generalist
from nedo.train.multiphysics._sampling import (
    derive_domain_seed,
    log_uniform,
    random_so3_np,
    safe_masked_mean,
    sanitize_episode_grad,
    step_finite_mask,
)
from nedo.train.multiphysics.config import (
    ALL_FAMILIES,
    DEFAULT_BATCH_SPEC,
    DEFAULT_POOL_SPEC,
    DEFAULT_WEIGHT_SPEC,
    GeneralistConfig,
    dump_generalist_yaml,
    load_generalist_yaml,
)
from nedo.train.multiphysics.family import (
    FamilyAdapter,
    FamilyBuildContext,
    FamilyStats,
    as_family_stats,
    build_family_adapter,
    family_spec,
    family_specs,
    register_family,
    registered_families,
)
from nedo.train.multiphysics.generalist import GradSync
from nedo.train.multiphysics.krylov_cotrain import precond_grad_for_mode

pytestmark = pytest.mark.cpu

REPO_ROOT = Path(__file__).resolve().parents[1]


def _raw_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _generalist_presets() -> list[Path]:
    return sorted(p for p in (REPO_ROOT / "configs" / "train").glob("*.yaml") if "base_config" not in _raw_yaml(p))


def _sweep_specs() -> list[Path]:
    return sorted((REPO_ROOT / "research" / "sweeps").glob("*.yaml"))


# ---------------------------------------------------------------------------
# FamilyStats and FamilyAdapter protocol
# ---------------------------------------------------------------------------


def test_family_stats_mapping_view_matches_legacy_dict_semantics():
    st = FamilyStats(rho_K=0.5, monotone_rate=1.0, resets=3, loss=2.0, valid_frac=1.0, extra={"loss_mode": "global"})
    assert st["rho_K"] == 0.5 and st["loss_mode"] == "global"
    assert "clip_frac" not in st and st.get("residual_calls", 0) == 0
    with pytest.raises(KeyError):
        _ = st["clip_frac"]
    st["backward_bypassed"] = 1
    st["custom"] = 4.0
    assert st.backward_bypassed == 1 and st.extra["custom"] == 4.0
    assert st.to_log_dict() == {
        "rho_K": 0.5, "monotone_rate": 1.0, "resets": 3, "loss": 2.0, "valid_frac": 1.0,
        "backward_bypassed": 1, "loss_mode": "global", "custom": 4.0,
    }
    assert dict(st) == st.to_log_dict() and len(st) == 8


def test_as_family_stats_adapts_legacy_dicts_once():
    legacy = {"loss": 1, "rho_K": 1, "monotone_rate": 1, "resets": 0, "zero_residual_jacobian": True, "foo": 2.0}
    st = as_family_stats(legacy)
    assert isinstance(st, FamilyStats)
    assert (st.loss, st.zero_residual_jacobian, st.extra) == (1, True, {"foo": 2.0})
    assert as_family_stats(st) is st
    assert st.to_log_dict() == {
        "rho_K": 1, "monotone_rate": 1, "resets": 0, "loss": 1, "zero_residual_jacobian": True, "foo": 2.0,
    }


def test_residual_activity_fields():
    st = FamilyStats(rho_K=0.0, monotone_rate=0.0, resets=0, loss=0.0).with_residual_activity(
        {"residual_calls": 4, "residual_eligible": 2, "residual_active": 1, "residual_bypassed": 0}
    )
    assert (st["residual_calls"], st["residual_eligible"], st["residual_active"], st["residual_bypassed"]) == (4, 2, 1, 0)


def test_every_builtin_adapter_class_conforms_to_protocol():
    from nedo.train.multiphysics.adapters import (
        ABDFamilyAdapter,
        ClothFamilyAdapter,
        CoupledFamilyAdapter,
        HOIManipFamilyAdapter,
        ProcClothFamilyAdapter,
        RodFamilyAdapter,
        TetFamilyAdapter,
    )
    from nedo.train.multiphysics.contact_manip import ContactManipFamilyAdapter

    classes = (
        ClothFamilyAdapter, ProcClothFamilyAdapter, TetFamilyAdapter, RodFamilyAdapter, ABDFamilyAdapter,
        CoupledFamilyAdapter, ContactManipFamilyAdapter, HOIManipFamilyAdapter,
    )
    for cls in classes:
        bare = object.__new__(cls)
        assert isinstance(bare, FamilyAdapter), cls
        assert cls.forward_loss.__annotations__["return"].endswith("FamilyStats]"), cls


# ---------------------------------------------------------------------------
# Family registry
# ---------------------------------------------------------------------------


def test_registry_defines_canonical_families_and_defaults():
    expected = ("cloth", "proc_cloth", "tet", "rod", "abd", "coupled", "contact_manip", "hoi_manip")
    assert registered_families() == expected
    assert ALL_FAMILIES == expected
    assert DEFAULT_BATCH_SPEC == {s.name: s.default_batch for s in family_specs()}
    assert DEFAULT_POOL_SPEC == {s.name: s.default_pool for s in family_specs()}
    assert DEFAULT_WEIGHT_SPEC == {s.name: s.default_weight for s in family_specs()}
    with pytest.raises(ValueError, match="Unknown family"):
        family_spec("nonexistent_family")


def test_register_family_duplicate_replace_and_build(monkeypatch, tmp_path):
    monkeypatch.setattr(family, "_REGISTRY", dict(family._REGISTRY))

    class DummyAdapter:
        name = "dummy_test"

        def __init__(self, ctx: FamilyBuildContext):
            self.ctx = ctx

        def forward_loss(self, step: int) -> tuple[torch.Tensor | None, FamilyStats]:
            return None, FamilyStats(rho_K=0.0, monotone_rate=1.0, resets=0, loss=0.0)

    register_family("dummy_test", DummyAdapter, default_batch=3, default_pool=9, default_weight=0.5)
    assert "dummy_test" in registered_families()
    with pytest.raises(ValueError, match="already registered"):
        register_family("dummy_test", DummyAdapter, default_batch=3, default_pool=9)

    register_family("dummy_test", DummyAdapter, default_batch=5, default_pool=11, replace=True)
    assert family_spec("dummy_test").default_batch == 5
    ctx = FamilyBuildContext(
        network=torch.nn.Linear(1, 1),
        device=torch.device("cpu"),
        cfg=GeneralistConfig(),
        pool_size=11,
        batch_size=5,
        grad_norm_mode="l2",
        seed=7,
        data_root=tmp_path,
        iteration_budgets=(10,),
    )
    adapter = build_family_adapter("dummy_test", ctx)
    assert isinstance(adapter, DummyAdapter)
    assert isinstance(adapter, FamilyAdapter)
    assert adapter.ctx is ctx


# ---------------------------------------------------------------------------
# Per-family config views, dict specs, and YAML migration
# ---------------------------------------------------------------------------


def test_nested_family_groups_and_dict_specs_yaml_roundtrip(tmp_path):
    preset = tmp_path / "nested.yaml"
    preset.write_text(
        yaml.safe_dump({
            "families": "cloth,proc_cloth,contact_manip,hoi_manip",
            "batch_spec": {"cloth": 2, "proc_cloth": 3, "contact_manip": 4, "hoi_manip": 2},
            "pool_spec": {"cloth": 8, "proc_cloth": 10},
            "weight_spec": {"cloth": 1.5, "hoi_manip": 0.5},
            "family_grad_norm_spec": {"cloth": "asinh", "proc_cloth": "l2"},
            "iter_budgets": [5, 10],
            "cloth": {"dat_ipc": True, "dat_gamma": 0.65, "loss_mode": "precond_3x3_h025", "clean_init": True},
            "proc_cloth": {
                "min_verts": 120,
                "max_verts": 900,
                "buckling_prob": 0.5,
                "prebuckled_prob": 0.3,
                "loss_mode": "precond_3x3_h050",
                "bptt_unroll": True,
                "cold_reset_prob": 0.2,
            },
            "contact_manip": {
                "mag_weight": True,
                "overshoot_weight": 1.25,
                "cold_reset_prob": 0.15,
                "regime_probs": [0.4, 0.3, 0.2, 0.1],
            },
            "hoi_manip": {"dynamic_contact_amg": True, "rigid_dat": False},
        }),
        encoding="utf-8",
    )
    cfg = load_generalist_yaml(preset)
    assert cfg.parsed_batch_spec()["proc_cloth"] == 3
    assert cfg.parsed_pool_spec()["cloth"] == 8
    assert cfg.parsed_weight_spec()["hoi_manip"] == 0.5
    assert cfg.parsed_grad_norm_spec()["cloth"] == "asinh"
    assert cfg.cloth.dat_ipc is True and cfg.cloth.dat_gamma == 0.65 and cfg.cloth.clean_init is True
    assert cfg.proc_cloth.buckling_prob == 0.5 and cfg.proc_cloth.cold_reset_prob == 0.2
    assert cfg.contact_manip.adapter_kwargs()["regime_probs"] == (0.4, 0.3, 0.2, 0.1)
    assert cfg.hoi_manip.adapter_kwargs()["use_dynamic_contact_amg"] is True
    assert cfg.hoi_manip.adapter_kwargs()["use_rigid_dat"] is False
    assert cfg.family_options("rod") is None
    assert cfg.family_options("cloth") == cfg.cloth

    snap = tmp_path / "config.yaml"
    dump_generalist_yaml(cfg, snap)
    again = load_generalist_yaml(snap)
    again.config = cfg.config
    assert asdict(again) == asdict(cfg)


def test_nested_family_group_rejects_unknown_keys_and_flat_conflicts(tmp_path):
    bad_unknown = tmp_path / "bad_unknown.yaml"
    bad_unknown.write_text(yaml.safe_dump({"cloth": {"no_such_knob": 1}}), encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown cloth option"):
        load_generalist_yaml(bad_unknown)

    bad_conflict = tmp_path / "bad_conflict.yaml"
    bad_conflict.write_text(
        yaml.safe_dump({"cloth_dat_gamma": 0.4, "cloth": {"dat_gamma": 0.8}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="conflicts with"):
        load_generalist_yaml(bad_conflict)

    bad_probs = GeneralistConfig(contact_manip_regime_probs="0.5,0.5")
    with pytest.raises(ValueError, match="must have 4 values"):
        bad_probs.contact_manip.adapter_kwargs()


def test_python_dict_spec_canonicalization():
    cfg = GeneralistConfig(
        batch_spec={"cloth": 6, "tet": 2},  # type: ignore[arg-type]
        weight_spec={"cloth": 2.0},  # type: ignore[arg-type]
    )
    assert cfg.batch_spec == "cloth=6,tet=2"
    assert cfg.parsed_batch_spec()["cloth"] == 6
    assert cfg.parsed_weight_spec()["cloth"] == 2.0


@pytest.mark.parametrize("preset", _generalist_presets(), ids=lambda p: p.name)
def test_every_generalist_preset_loads_and_roundtrips(preset: Path, tmp_path: Path):
    cfg = load_generalist_yaml(preset)
    assert cfg.parsed_families()
    snap = tmp_path / "config.yaml"
    dump_generalist_yaml(cfg, snap)
    again = load_generalist_yaml(snap)
    again.config = cfg.config
    assert asdict(again) == asdict(cfg)


@pytest.mark.parametrize("spec", _sweep_specs(), ids=lambda p: p.name)
def test_every_sweep_base_config_loads(spec: Path):
    raw = _raw_yaml(spec)
    merged = GeneralistConfig().to_args_dict()
    merged.update(raw.get("base_config", {}))
    cfg = GeneralistConfig(**merged)
    cfg.validate(require_out=False)


def test_registry_forwards_all_family_kwargs_through_generalist_main(monkeypatch, tmp_path):
    recorded: dict[str, dict[str, Any]] = {}
    adapter_classes = (
        "ClothFamilyAdapter", "ProcClothFamilyAdapter", "TetFamilyAdapter", "RodFamilyAdapter",
        "ABDFamilyAdapter", "CoupledFamilyAdapter", "ContactManipFamilyAdapter", "HOIManipFamilyAdapter",
    )

    def make_rec(name: str):
        class Rec:
            def __init__(self, network, device, **kwargs):
                self.p = next(network.parameters())
                recorded[name] = kwargs

            def forward_loss(self, step):
                return self.p.sum() * 0.0 + 1.0, FamilyStats(rho_K=0.0, monotone_rate=1.0, resets=0, loss=1.0)

        return Rec

    for mod_name in ("adapters", "coupled", "contact_manip", "hoi_manip"):
        mod = importlib.import_module(f"nedo.train.multiphysics.{mod_name}")
        for cls_name in adapter_classes:
            if hasattr(mod, cls_name):
                monkeypatch.setattr(mod, cls_name, make_rec(cls_name))
    monkeypatch.setattr(generalist, "build_from_config", lambda *a, **kw: torch.nn.Linear(1, 1))
    monkeypatch.setattr(generalist, "_parameter_groups", lambda *a: {})
    monkeypatch.setattr(generalist, "_build_optimizers", lambda model, lr: [torch.optim.SGD(model.parameters(), lr)])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(sys, "argv", ["train"])

    generalist.main([
        "--out", str(tmp_path), "--steps", "1", "--init-weights", "",
        "--families", ",".join(ALL_FAMILIES),
        "--proc-cloth-buckling-prob", "0.5", "--proc-cloth-cold-reset-prob", "0.25",
        "--contact-manip-mag-weight", "--contact-manip-regime-probs", "0.4,0.3,0.2,0.1",
        "--hoi-manip-dynamic-contact-amg",
    ])
    assert set(recorded) == set(adapter_classes)
    assert recorded["ProcClothFamilyAdapter"]["buckling_prob"] == 0.5
    assert recorded["ProcClothFamilyAdapter"]["cold_reset_prob"] == 0.25
    assert recorded["ContactManipFamilyAdapter"]["mag_weight"] is True
    assert recorded["ContactManipFamilyAdapter"]["regime_probs"] == (0.4, 0.3, 0.2, 0.1)
    assert recorded["HOIManipFamilyAdapter"]["use_dynamic_contact_amg"] is True


# ---------------------------------------------------------------------------
# GradSync helper
# ---------------------------------------------------------------------------


def test_grad_sync_single_rank_clipping_and_zero_guard():
    p = torch.nn.Parameter(torch.zeros(4))
    p.grad = torch.tensor([3.0, 4.0, 0.0, 0.0])
    sync = GradSync(world_size=1, device=torch.device("cpu"), grad_clip=1.0)
    ok, pruned = sync.sync_and_clip([p], local_ok=True, local_norm=5.0, requested_stop=False)
    assert ok and not pruned
    assert float(p.grad.norm()) == pytest.approx(1.0, rel=1e-5)

    p.grad = torch.zeros(4)
    ok_zero, _ = sync.sync_and_clip([p], local_ok=True, local_norm=0.0, requested_stop=False)
    assert not ok_zero


def test_grad_sync_multi_rank_uses_valid_ranks_denominator(monkeypatch):
    p = torch.nn.Parameter(torch.zeros(2))
    p.grad = torch.tensor([2.0, 4.0])
    calls: list[torch.Tensor] = []

    def fake_all_reduce(tensor, op=None):
        calls.append(tensor.clone())
        # Simulate rank 0 having [2, 4] and rank 1 being bad (contributing [0, 0])
        tensor.copy_(torch.tensor([2.0, 4.0]))

    monkeypatch.setattr(generalist.dist, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(generalist, "rank_consensus", lambda ok, pos, req, dev: (1, True, False))
    sync = GradSync(world_size=2, device=torch.device("cpu"), grad_clip=0.0)
    ok, pruned = sync.sync_and_clip([p], local_ok=True, local_norm=float(p.grad.norm()), requested_stop=False)
    assert ok and not pruned and len(calls) == 1
    assert torch.allclose(p.grad, torch.tensor([2.0, 4.0]))


# ---------------------------------------------------------------------------
# Shared internal helpers (_sampling.py & precond_grad_for_mode)
# ---------------------------------------------------------------------------


def test_shared_sampling_and_masking_helpers():
    rng = np.random.default_rng(123)
    assert log_uniform(rng, 2.0, 2.0) == 2.0
    v = log_uniform(rng, 1.0, 100.0)
    assert 1.0 <= v <= 100.0

    for dt in (np.float32, np.float64):
        q = random_so3_np(rng, dtype=dt)
        assert q.dtype == dt and q.shape == (3, 3)
        assert np.allclose(q.T @ q, np.eye(3), atol=1e-5)
        assert np.linalg.det(q) == pytest.approx(1.0, abs=1e-5)

    s1 = derive_domain_seed("dom_a", 42, 0)
    s2 = derive_domain_seed("dom_b", 42, 0)
    assert s1 != s2 and s1 == derive_domain_seed("dom_a", 42, 0)

    vals = torch.tensor([1.0, float("nan"), 3.0, 10.0])
    mask = torch.tensor([True, True, True, False])
    assert float(safe_masked_mean(vals, mask)) == pytest.approx(2.0)
    assert float(safe_masked_mean(vals, torch.zeros_like(mask))) == 0.0

    grad = torch.tensor([[1.0, float("inf"), 2.0], [3.0, 4.0, 5.0]])
    clean = sanitize_episode_grad(grad, torch.tensor([True, False]), torch.tensor([0, 1]))
    assert torch.equal(clean, torch.tensor([[1.0, 0.0, 2.0], [0.0, 0.0, 0.0]]))

    prop = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [float("nan"), 0.0, 0.0]])
    pgrad = torch.zeros_like(prop)
    after = torch.tensor([1.0, 2.0])
    lengths = torch.tensor([2, 1])
    ls = torch.tensor([[[0.0]], [[0.0]]])
    ok = step_finite_mask(prop, pgrad, after, lengths, next_log_scale=ls)
    assert ok.tolist() == [True, False]

    g = torch.tensor([[2.0, 0.0, 0.0], [0.0, 4.0, 0.0]])
    h6 = torch.tensor([[4.0, 4.0, 4.0, 0.0, 0.0, 0.0], [16.0, 16.0, 16.0, 0.0, 0.0, 0.0]])
    assert torch.equal(precond_grad_for_mode(g, h6, "global"), g)
    assert torch.isfinite(precond_grad_for_mode(g, h6, "precond_h025")).all()
    assert torch.isfinite(precond_grad_for_mode(g, h6, "precond_3x3_h050")).all()
