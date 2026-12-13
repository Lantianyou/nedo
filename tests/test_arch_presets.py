"""Switch hygiene: every network knob is declared once, presets are immutable, invalid combinations are rejected."""
from __future__ import annotations

import dataclasses
import warnings
from pathlib import Path

import pytest
import torch

from nedo.arch import (
    ARCH_PRESETS,
    LEGACY_V3_DEFAULTS,
    match_preset,
    migrate_network_config,
    network_from_preset,
    preset_hash,
    with_solver_overrides,
)
from nedo.checkpoint import network_config_of
from nedo.config import NetworkConfig
from nedo.knobs import knobs
from nedo.nn import MultigridOptimizer, build_optimizer
from nedo.train.multiphysics.config import (
    ARCH_FIELDS,
    GENERALIST_BASE_NETWORK,
    GeneralistConfig,
    dump_generalist_yaml,
    load_generalist_yaml,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

#: Presets are immutable: a changed hash means a released architecture changed meaning.  Add a new preset instead.
PRESET_HASHES = {
    "upstream_flat": "168a6ad860e5747b",
    "multigrid_v1": "5ea456439ba6d0e5",
    "foundation_v2": "af2af90a55071282",
    "frontier_v3": "fad589ca6a78a180",
}

#: Experimental knobs must be promoted into a preset (or deleted) quickly; keep the backlog small.
MAX_EXPERIMENTAL_KNOBS = 4

#: NetworkConfig fields intentionally not exposed as trainer flags (fixed by every preset / never tuned).
NOT_TRAINER_FLAGS = {
    "multigrid", "initial_scale", "post_smooth", "per_vertex_scale", "local_features", "max_log_scale",
    "sa_amg_precond",
}


def test_every_field_declares_a_knob() -> None:
    table = knobs(NetworkConfig)  # raises if any field lacks metadata
    assert set(table) == set(NetworkConfig.__dataclass_fields__)
    for name, knob in table.items():
        assert knob.doc, name
        for req in knob.requires:
            assert req.field in table, f"{name} requires unknown field {req.field}"
    assert sum(k.stability == "experimental" for k in table.values()) <= MAX_EXPERIMENTAL_KNOBS


def test_solver_knobs_are_the_only_ones_applied_outside_forward_packed() -> None:
    table = knobs(NetworkConfig)
    assert {n for n, k in table.items() if k.packed == "external"} == {n for n, k in table.items() if k.kind == "solver"}


def test_trainer_exposes_every_tunable_knob() -> None:
    fields = set(NetworkConfig.__dataclass_fields__)
    assert set(ARCH_FIELDS) <= fields
    assert set(ARCH_FIELDS) | NOT_TRAINER_FLAGS == fields, "decide whether a new knob is a trainer flag"


def test_module_mirrors_config_attributes() -> None:
    # The locked bench_v2 harness and the fused engine read knobs as network attributes.
    net = MultigridOptimizer(network_from_preset("frontier_v3", width=64))
    for name in NetworkConfig.__dataclass_fields__:
        assert hasattr(net, name), name
    assert net.config == network_from_preset("frontier_v3", width=64)


@pytest.mark.parametrize("name", sorted(ARCH_PRESETS))
def test_presets_are_frozen(name: str) -> None:
    assert preset_hash(name) == PRESET_HASHES[name], f"preset {name} changed; add a new preset instead"


def test_preset_hashes_cover_all_presets() -> None:
    assert set(PRESET_HASHES) == set(ARCH_PRESETS)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (dict(multigrid=True, interface_features=True), "requires hessian_features"),
        (dict(multigrid=True, hessian_frame=True), "requires hessian_features"),
        (dict(multigrid=True, stiff_msg=True), "requires hessian_features"),
        (dict(multigrid=True, krylov_pre_residual=True), "requires krylov_dim"),
        (dict(multigrid=True, sa_amg_precond=True), "requires krylov_dim"),
        (dict(multigrid=True, krylov_dim=8, sa_amg_precond=False, sa_amg_nn_residual=0.5), "requires sa_amg_precond"),
        (dict(multigrid=True, per_vertex_scale=False), "frozen"),
        (dict(multigrid=True, local_features=False), "frozen"),
        (dict(multigrid=False, krylov_dim=8), "only applies to multigrid"),
        (dict(multigrid=True, krylov_dim=1), "krylov_dim must be 0"),
    ],
)
def test_invalid_combinations_are_rejected(kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        NetworkConfig(**kwargs)


def test_sa_amg_residual_is_bounded() -> None:
    with pytest.raises(ValueError):
        NetworkConfig(multigrid=True, krylov_dim=8, sa_amg_nn_residual=1.5)


def test_inert_arch_knob_only_warns() -> None:
    with pytest.warns(UserWarning, match="krylov_res_encoder"):
        NetworkConfig(multigrid=True, krylov_res_encoder=True)


def test_build_optimizer_takes_config_or_kwargs() -> None:
    cfg = network_from_preset("foundation_v2", width=64)
    torch.manual_seed(0)
    a = build_optimizer(cfg)
    torch.manual_seed(0)
    b = build_optimizer(**dataclasses.asdict(cfg))
    assert a.state_dict().keys() == b.state_dict().keys()
    with pytest.raises(TypeError):
        build_optimizer(cfg, width=96)


def test_solver_overrides_cascade_and_reject_trained_knobs() -> None:
    cfg = network_from_preset("frontier_v3")
    off = with_solver_overrides(cfg, krylov_dim=0)
    assert (off.krylov_dim, off.krylov_pre_residual, off.effective("sa_amg_precond"), off.sa_amg_nn_residual) == (
        0, False, False, 0.0,
    )
    assert off.krylov_res_encoder  # arch knob keeps its parameters (inert without Krylov)
    no_amg = with_solver_overrides(cfg, sa_amg_precond=False)
    assert no_amg.krylov_dim == 28 and no_amg.sa_amg_nn_residual == 0.0
    with pytest.raises(ValueError, match="Only solver knobs"):
        with_solver_overrides(cfg, width=64)


@pytest.mark.parametrize(
    "ckpt, preset",
    [
        ("2026-12-05.pt", "upstream_flat"),
        ("2026-12-08.pt", "upstream_flat"),
        ("2026-12-09-dat-ipc.pt", "upstream_flat"),
        ("2026-12-09-multigrid.pt", "multigrid_v1"),
        ("2026-12-10-foundation-v2-w128.pt", "foundation_v2"),
        ("2026-12-10-foundation-v2-w128-smooth.pt", "foundation_v2"),
    ],
)
def test_bundled_checkpoints_migrate_to_presets(ckpt: str, preset: str) -> None:
    raw = torch.load(REPO_ROOT / "checkpoints" / ckpt, map_location="cpu", weights_only=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cfg = network_config_of(raw)
    assert match_preset(cfg) == preset


def test_legacy_migration_uses_frozen_defaults_and_normalises_inert_flags() -> None:
    stable_fields = {n for n, k in knobs(NetworkConfig).items() if k.stability != "experimental"}
    assert set(LEGACY_V3_DEFAULTS) == stable_fields
    with pytest.warns(UserWarning, match="krylov_pre_residual"):
        cfg = migrate_network_config({"multigrid": True, "krylov_pre_residual": True}, 3)
    assert not cfg.krylov_pre_residual
    with pytest.raises(ValueError, match="missing"):
        migrate_network_config({"multigrid": True}, 4)
    full = network_from_preset("frontier_v3").canonical()
    assert migrate_network_config(full, 4).canonical() == full


def test_generalist_default_network_is_unchanged() -> None:
    cfg = GeneralistConfig()
    assert cfg.to_network_config() == NetworkConfig(**GENERALIST_BASE_NETWORK)


def test_generalist_arch_preset_with_overrides(tmp_path: Path) -> None:
    cfg = GeneralistConfig(out=str(tmp_path), arch="frontier_v3", sa_amg_nn_residual=0.4, width=192)
    net = cfg.validate()
    assert net == network_from_preset("frontier_v3", sa_amg_nn_residual=0.4, width=192)
    assert cfg.krylov_dim == 28  # resolved in place after validation
    snap = tmp_path / "config.yaml"
    dump_generalist_yaml(cfg, snap)
    assert load_generalist_yaml(snap).to_network_config() == net


@pytest.mark.parametrize("path", sorted((REPO_ROOT / "configs" / "train").glob("*.yaml")), ids=lambda p: p.name)
def test_repo_generalist_presets_resolve(path: Path) -> None:
    import yaml

    raw = yaml.safe_load(path.read_text()) or {}
    if "arch" not in raw:
        pytest.skip("not an arch-preset generalist YAML")
    net = load_generalist_yaml(path).to_network_config()
    assert match_preset(net) == raw["arch"] or any(k in raw for k in ARCH_FIELDS)


def test_fused_backend_reports_reasons_and_strict_mode(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    import logging

    from nedo.nn.fused import _WARNED, STRICT_ENV, fused_backend, fused_unsupported_reasons

    unsupported = build_optimizer(network_from_preset("foundation_v2", width=48))
    reasons = fused_unsupported_reasons(unsupported)
    assert any("width=48" in r for r in reasons)

    _WARNED.clear()
    with caplog.at_level(logging.WARNING, logger="nedo.nn.fused"):
        assert fused_backend(unsupported) is None
    assert any("width=48" in rec.message for rec in caplog.records)

    monkeypatch.setenv(STRICT_ENV, "1")
    with pytest.raises(RuntimeError, match="width=48"):
        fused_backend(unsupported)


def test_forward_and_forward_packed_neural_core_parity() -> None:
    """With solver wrapper off (krylov_dim=0), single forward() and training forward_packed() match identically."""
    from nedo.nn import build_graph, extract_packed_features, forward_packed_step
    from nedo.state import History

    torch.manual_seed(0)
    cfg = with_solver_overrides(network_from_preset("frontier_v3", width=64, coarse_depth=2), krylov_dim=0)
    net = build_optimizer(cfg).eval()
    # Non-zero init on zero-init heads so every arch branch is exercised by the parity check.
    with torch.no_grad():
        for name, p in net.named_parameters():
            if "weight" in name and p.abs().max() == 0:
                p.normal_(0.0, 0.05)

    n = 24
    edges = torch.tensor(
        [[i, i + 1] for i in range(n - 1)] + [[i, i + 4] for i in range(n - 4)], dtype=torch.long
    ).t().contiguous()
    stiff = torch.linspace(1.0, 1e3, n)
    graph = build_graph(
        edges, n, multigrid=True, coarse_levels=cfg.coarse_levels, coarsen_mode=cfg.coarsen_mode, vertex_stiffness=stiff,
    )
    pos = torch.randn(n, 3)
    grad = torch.randn(n, 3)
    prev_grad = torch.randn(n, 3)
    prev_upd = torch.randn(n, 3) * 1e-2
    pinned = torch.zeros(n, dtype=torch.bool)
    pinned[:2] = True
    # SPD 3x3 diagonal blocks [h00, h11, h22, h01, h02, h12]
    a = torch.randn(n, 3, 3) * 0.2 + torch.eye(3)
    h = a @ a.transpose(-1, -2) * stiff[:, None, None]
    h6 = torch.stack((h[:, 0, 0], h[:, 1, 1], h[:, 2, 2], h[:, 0, 1], h[:, 0, 2], h[:, 1, 2]), dim=1)
    inert = torch.ones(n) * 0.5
    hist = History(
        last_gradient=prev_grad[None],
        last_update=prev_upd[None],
        log_scale=torch.full((1, 1, 3), -4.0),
        latent=torch.randn(1, n, cfg.latent_dim) * 0.1,
        positions=pos[None],
        ext_force_seen=torch.zeros(3, dtype=torch.bool),
    )

    with torch.no_grad():
        u_single, next_hist = net(
            gradient=grad[None], history=hist, pinned=pinned, graph=graph, hessian6=h6, inertia_diag=inert,
            positions=pos[None],
        )
        lengths = torch.tensor([n], dtype=torch.long)
        node_ids = torch.zeros(n, dtype=torch.long)
        packed_hist = History(
            last_gradient=prev_grad,
            last_update=prev_upd,
            log_scale=hist.log_scale,
            latent=hist.latent[0],
            positions=pos,
        )
        feats, _, p_newton, p_scale = extract_packed_features(
            net,
            gradient=grad,
            history=packed_hist,
            pinned=pinned,
            lengths=lengths,
            node_ids=node_ids,
            graph=graph,
            hessian6=h6,
            inertia_diag=inert,
            return_newton=True,
        )
        u_packed, ls_packed, lat_packed = forward_packed_step(
            net,
            feats,
            graph,
            hist.log_scale,
            lengths,
            node_ids,
            previous_latent=hist.latent[0],
            pinned=pinned,
            p_newton=p_newton,
            p_scale=p_scale,
            previous_update=prev_upd,
            raw_gradient=grad.masked_fill(pinned[:, None], 0.0),
            positions=pos,
            hessian6=h6,
            inertia_diag=inert,
            previous_gradient=prev_grad,
        )

    assert torch.allclose(u_single[0], u_packed, atol=1e-5, rtol=1e-4)
    assert torch.allclose(next_hist.log_scale, ls_packed, atol=1e-5, rtol=1e-4)
    assert next_hist.latent is not None and lat_packed is not None
    assert torch.allclose(next_hist.latent[0], lat_packed, atol=1e-5, rtol=1e-4)


def test_history_detach_and_clone_cover_all_fields() -> None:
    from nedo.state import History

    h = History.zeros(torch.randn(1, 6, 3, requires_grad=True), initial_scale=1e-3, latent_dim=4, krylov_dim=4)
    h_det = h.detach()
    h_cln = h.clone()
    for f in dataclasses.fields(History):
        v0 = getattr(h, f.name)
        vd = getattr(h_det, f.name)
        vc = getattr(h_cln, f.name)
        if v0 is None:
            assert vd is None and vc is None
        else:
            assert vd is not None and not vd.requires_grad
            assert vc is not None and torch.equal(v0, vc) and vc.data_ptr() != v0.data_ptr()
