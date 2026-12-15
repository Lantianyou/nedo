"""Verification and end-to-end tests for custom-checkpoint perturbation diagnostics."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from research.official_lopt.acceptance import RELEASE
from research.official_lopt.protocol import PINS, ROOT, sha, telemetry
from scripts.research.official_checkpoint import (
    MODELS_PATH,
    OFFICIAL_CKPT,
    expected_backend,
    load_verified_checkpoint,
    release_spec,
    resolve_checkpoint_spec,
    verify_checkpoint_unchanged,
)
from scripts.research.official_cli_control import inspect_rollout
from scripts.research.official_perturbation import verify_pair

LEGACY_BATCH_DIR = Path(
    "/data/shared/runs/unified/batch/8225aab5b5de8753ed72440cdd0bc4687ca625a5bfb399dccaebda9456a37660"
)


def _provenance(arch: str) -> dict[str, object]:
    return {
        "sampling": "split-v1",
        "source_sha256": PINS["source_sha256"],
        "model_source_sha256": None if arch == "official" else sha(MODELS_PATH),
    }


def _save_trained(
    path: Path,
    *,
    arch: str = "equiv_v4",
    model_config: dict[str, object] | None = None,
    step: int = 10,
    online: dict[str, torch.Tensor] | None = None,
    ema: dict[str, torch.Tensor] | None = None,
    provenance: dict[str, object] | None = None,
    include_provenance: bool = True,
    ema_decay: float = 0.998,
    extra: dict[str, object] | None = None,
) -> str:
    online = {"w": torch.tensor([1.0, 2.0])} if online is None else online
    ema = {"w": torch.tensor([1.5, 2.5])} if ema is None else ema
    cfg = {"width": 32, "depth": 1} if model_config is None else model_config
    payload: dict[str, object] = {
        "arch": arch,
        "model_config": cfg,
        "step": step,
        "ema_decay": ema_decay,
        "network": online,
        "ema_state_dict": ema,
        "n_params": sum(t.numel() for t in online.values()),
    }
    if include_provenance:
        payload["provenance"] = _provenance(arch) if provenance is None else provenance
    if extra:
        payload.update(extra)
    torch.save(payload, path)
    return sha(path)


def test_resolve_checkpoint_spec_release_and_strict_flags(tmp_path):
    default = release_spec()
    assert resolve_checkpoint_spec(None, None, None, None) == default
    assert resolve_checkpoint_spec(OFFICIAL_CKPT, RELEASE[0], RELEASE[1], RELEASE[2]) == default

    custom = tmp_path / "weights_000010.pt"
    digest = "a" * 64
    spec = resolve_checkpoint_spec(custom, digest, "ema", 10)
    assert not spec.is_release and spec.weights == custom and spec.kind == "ema" and spec.step == 10

    with pytest.raises(ValueError, match="together"):
        resolve_checkpoint_spec(custom, None, "ema", 10)
    with pytest.raises(ValueError, match="together"):
        resolve_checkpoint_spec(None, None, "ema", None)
    with pytest.raises(ValueError, match="absolute"):
        resolve_checkpoint_spec(Path("relative/weights.pt"), digest, "ema", 10)
    with pytest.raises(ValueError, match="64-character lowercase"):
        resolve_checkpoint_spec(custom, "A" * 64, "ema", 10)
    with pytest.raises(ValueError, match="64-character lowercase"):
        resolve_checkpoint_spec(custom, "deadbeef", "ema", 10)
    with pytest.raises(ValueError, match="positive"):
        resolve_checkpoint_spec(custom, digest, "ema", 0)
    with pytest.raises(ValueError, match="positive"):
        resolve_checkpoint_spec(custom, digest, "ema", -1)
    with pytest.raises(ValueError, match="integer"):
        resolve_checkpoint_spec(custom, digest, "ema", True)
    with pytest.raises(ValueError, match="pinned release"):
        resolve_checkpoint_spec(OFFICIAL_CKPT, RELEASE[0], "ema", -1)
    with pytest.raises(ValueError, match="pinned release"):
        resolve_checkpoint_spec(custom, RELEASE[0], "online", -1)
    with pytest.raises(ValueError, match="pinned release"):
        resolve_checkpoint_spec(OFFICIAL_CKPT, digest, "online", 10)


def test_expected_backend_resolution_and_ambiguous_guard():
    assert expected_backend("official", {"width": 96, "depth": 1}) == "FusedOptimizer"
    assert expected_backend("official", {"width": 48, "depth": 2}) == "LearnedOptimizer"
    assert expected_backend("equiv_v4", {"width": 32, "depth": 1}) == "EquivOptV4"
    assert expected_backend("equiv_v5", {"width": 32, "depth": 1}) == "EquivOptV5"
    assert expected_backend("equiv_v5_feedback_response_zero", {"width": 32, "depth": 1}) == "EquivOptV5FeedbackResponseZero"
    assert expected_backend("equiv_v5_feedback_response", {"width": 32, "depth": 1}) == "EquivOptV5FeedbackResponse"
    assert (
        expected_backend("equiv_v5_feedback_response_level_zero", {"width": 32, "depth": 1})
        == "EquivOptV5FeedbackResponseLevelZero"
    )
    assert (
        expected_backend("equiv_v5_feedback_response_level", {"width": 32, "depth": 1})
        == "EquivOptV5FeedbackResponseLevel"
    )
    assert (
        expected_backend("equiv_v5_feedback_response_level_slow_gain", {"width": 32, "depth": 1})
        == "EquivOptV5FeedbackResponseLevelSlowGain"
    )
    assert (
        expected_backend("equiv_v5_feedback_response_level_adaptive_gain", {"width": 32, "depth": 1})
        == "EquivOptV5FeedbackResponseLevelAdaptiveGain"
    )
    with pytest.raises(ValueError, match="ambiguous dispatch"):
        expected_backend("equiv_v4", {"width": 96, "depth": 1})
    with pytest.raises(ValueError, match="ambiguous dispatch"):
        expected_backend("equiv_v5", {"width": 96, "depth": 1})
    with pytest.raises(ValueError, match="unsupported architecture"):
        expected_backend("unknown_arch", {"width": 32, "depth": 1})


def test_load_verified_checkpoint_checks_sha_kind_step_provenance_and_siblings(tmp_path):
    w = tmp_path / "weights_000010.pt"
    digest = _save_trained(w, arch="equiv_v5", step=10)

    state_ema, meta_ema = load_verified_checkpoint(resolve_checkpoint_spec(w, digest, "ema", 10))
    state_on, meta_on = load_verified_checkpoint(resolve_checkpoint_spec(w, digest, "online", 10))
    assert torch.equal(state_ema["w"], torch.tensor([1.5, 2.5]))
    assert torch.equal(state_on["w"], torch.tensor([1.0, 2.0]))
    assert meta_ema["expected_backend"] == "EquivOptV5"
    assert meta_ema["weights_kind"] == "ema" and meta_ema["state_key"] == "ema_state_dict"
    assert meta_ema["model_source_sha256"] == sha(MODELS_PATH)
    assert meta_ema["is_release"] is False
    verify_checkpoint_unchanged(meta_ema)

    # Wrong sha256, wrong step, nonfinite weights, missing ema branch
    with pytest.raises(ValueError, match="sha256 mismatch"):
        load_verified_checkpoint(resolve_checkpoint_spec(w, "0" * 64, "ema", 10))
    with pytest.raises(ValueError, match="expected step 11, found 10"):
        load_verified_checkpoint(resolve_checkpoint_spec(w, digest, "ema", 11))

    nonfinite = tmp_path / "nonfinite.pt"
    nf_sha = _save_trained(nonfinite, ema={"w": torch.tensor([float("nan"), 1.0])})
    with pytest.raises(ValueError, match="nonfinite"):
        load_verified_checkpoint(resolve_checkpoint_spec(nonfinite, nf_sha, "ema", 10))

    no_ema = tmp_path / "no_ema.pt"
    ne_sha = _save_trained(no_ema, ema={})
    with pytest.raises(ValueError, match="missing or empty ema_state_dict"):
        load_verified_checkpoint(resolve_checkpoint_spec(no_ema, ne_sha, "ema", 10))

    # Missing provenance (legacy v1) must be rejected, with or without sibling meta.json
    legacy_dir = tmp_path / "legacy"
    legacy_dir.mkdir()
    legacy = legacy_dir / "weights_500000.pt"
    leg_sha = _save_trained(legacy, arch="equiv_v4", step=500000, include_provenance=False)
    with pytest.raises(ValueError, match="missing provenance"):
        load_verified_checkpoint(resolve_checkpoint_spec(legacy, leg_sha, "ema", 500000))
    (legacy_dir / "meta.json").write_text(
        json.dumps({"schema": "official-training-v1", "model_source_sha256": "b" * 64, "source_sha256": None})
    )
    with pytest.raises(ValueError, match="missing provenance.*official-training-v1"):
        load_verified_checkpoint(resolve_checkpoint_spec(legacy, leg_sha, "ema", 500000))

    # Provenance source_sha256 or model_source_sha256 mismatch rejected
    bad_src = tmp_path / "bad_src.pt"
    bs_sha = _save_trained(bad_src, provenance={"source_sha256": "c" * 64, "model_source_sha256": sha(MODELS_PATH)})
    with pytest.raises(ValueError, match="official source_sha256 mismatch"):
        load_verified_checkpoint(resolve_checkpoint_spec(bad_src, bs_sha, "ema", 10))

    bad_model = tmp_path / "bad_model.pt"
    bm_sha = _save_trained(
        bad_model, arch="equiv_v4", provenance={"source_sha256": PINS["source_sha256"], "model_source_sha256": "d" * 64}
    )
    with pytest.raises(ValueError, match="model implementation differs"):
        load_verified_checkpoint(resolve_checkpoint_spec(bad_model, bm_sha, "ema", 10))

    bad_off = tmp_path / "bad_official.pt"
    bo_sha = _save_trained(
        bad_off,
        arch="official",
        model_config={"width": 96, "depth": 1, "initial_scale": 1e-4},
        provenance={"source_sha256": PINS["source_sha256"], "model_source_sha256": sha(MODELS_PATH)},
    )
    with pytest.raises(ValueError, match="model implementation differs"):
        load_verified_checkpoint(resolve_checkpoint_spec(bad_off, bo_sha, "online", 10))

    # Official retrain with proper provenance resolves to FusedOptimizer (96x1) or LearnedOptimizer (non-96x1)
    off = tmp_path / "official_ok.pt"
    off_sha = _save_trained(off, arch="official", model_config={"width": 96, "depth": 1, "initial_scale": 1e-4})
    _, off_meta = load_verified_checkpoint(resolve_checkpoint_spec(off, off_sha, "ema", 10))
    assert off_meta["expected_backend"] == "FusedOptimizer" and off_meta["model_source_sha256"] is None

    # Sibling meta.json / metadata.json disagreement rejected
    sib_dir = tmp_path / "sib"
    sib_dir.mkdir()
    sib_w = sib_dir / "weights_000010.pt"
    sib_sha = _save_trained(sib_w, arch="equiv_v4", step=10)
    (sib_dir / "meta.json").write_text(json.dumps({"arch": "equiv_v5"}))
    with pytest.raises(ValueError, match="sibling meta.json arch"):
        load_verified_checkpoint(resolve_checkpoint_spec(sib_w, sib_sha, "ema", 10))
    (sib_dir / "meta.json").unlink()
    (sib_dir / "metadata.json").write_text(json.dumps({"command": ["--ema-decay", "0.5"]}))
    with pytest.raises(ValueError, match="EMA decay"):
        load_verified_checkpoint(resolve_checkpoint_spec(sib_w, sib_sha, "ema", 10))

    # File mutation detection
    w.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="changed during evaluation"):
        verify_checkpoint_unchanged(meta_ema)


def test_inspect_rollout_and_verify_pair_enforce_checkpoint_identity(tmp_path):
    weights = tmp_path / "custom.pt"
    weights.write_bytes(b"weights")
    plan = tmp_path / "basketball.yaml"
    plan.write_text("steps: 10\n")
    folder = tmp_path / "trial"
    work = tmp_path / "work"
    folder.mkdir()
    work.mkdir()
    (folder / "plan.yaml").write_bytes(plan.read_bytes())
    required, terms = telemetry("basketball")
    row = {"step": 10, **dict.fromkeys(required, 0), "energy": dict.fromkeys(terms, 1.0), "edge_max": 2.0}
    (folder / "metrics.jsonl").write_text(json.dumps(row) + "\n")
    (folder / "result.json").write_text(
        json.dumps(
            dict(
                case="basketball",
                status="complete",
                failure=None,
                weights=str(weights.resolve()),
                steps=10,
                total_steps=10,
            )
        )
    )
    frames = np.zeros((2, 4, 3), dtype=np.float32)
    np.savez(work / "rollout.npz", saved_steps=np.array([0, 10]), positions=frames, body_positions=frames)

    runtime = {"mass": "m", "backend": ["EquivOptV4"], "model": {"weights": str(weights.resolve())}}
    out = inspect_rollout(folder, work, plan, 10, runtime, weights=weights)
    assert out["runtime"] == runtime

    with pytest.raises(ValueError, match="wrong CLI inputs"):
        inspect_rollout(folder, work, plan, 10, runtime, weights=tmp_path / "other.pt")
    with pytest.raises(ValueError, match="wrong CLI inputs"):
        inspect_rollout(
            folder, work, plan, 10, {**runtime, "model": {"weights": str(tmp_path / "other.pt")}}, weights=weights
        )

    base = dict(state_before="s", rollout=out, trace_sha256="t", injection=dict(changed_components=0))
    verify_pair(base, base, zero=True)
    changed_backend = dict(base, rollout={**out, "runtime": {**runtime, "backend": ["FusedOptimizer"]}})
    with pytest.raises(ValueError, match="different worker"):
        verify_pair(base, changed_backend, zero=True)


def _make_synthetic_checkpoint(path: Path, arch: str, model_config: dict[str, object], step: int) -> str:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from research.official_lopt.models import build_model

    torch.manual_seed(11)
    online_net = build_model(arch, **model_config).eval()
    torch.manual_seed(29)
    ema_net = build_model(arch, **model_config).eval()
    # Perturb EMA weights slightly so online and ema produce distinct rollouts while staying finite and small.
    with torch.no_grad():
        for p_ema, p_on in zip(ema_net.parameters(), online_net.parameters(), strict=True):
            p_ema.copy_(p_on)
            p_ema.add_(torch.full_like(p_ema, 1e-3))
    online_sd = {k: v.detach().cpu().clone() for k, v in online_net.state_dict().items()}
    ema_sd = {k: v.detach().cpu().clone() for k, v in ema_net.state_dict().items()}
    return _save_trained(
        path,
        arch=arch,
        model_config=model_config,
        step=step,
        online=online_sd,
        ema=ema_sd,
        extra={"config": {"network": model_config}} if arch == "official" else None,
    )


@pytest.mark.cuda
def test_rejects_incompatible_legacy_shared_checkpoints(tmp_path):
    if not ROOT.is_dir() or not LEGACY_BATCH_DIR.is_dir():
        pytest.skip("shared cluster assets and legacy batch directory are provisioned on the cluster")
    for subdir in ("official_s317_500k", "equiv_v4_postrms_s317_500k", "equiv_v5_postrms_s317_500k"):
        ckpt = LEGACY_BATCH_DIR / subdir / "weights_500000.pt"
        out = tmp_path / subdir
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.research.official_perturbation",
                "--out",
                str(out),
                "--weights",
                str(ckpt),
                "--sha256",
                sha(ckpt),
                "--kind",
                "ema",
                "--step",
                "500000",
                "--steps",
                "4",
                "--ulps",
                "1",
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc.returncode != 0
        assert "missing provenance" in proc.stderr
        assert not out.exists()


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("arch", "model_config", "expected"),
    [
        ("official", {"width": 96, "depth": 1, "initial_scale": 1e-4}, "FusedOptimizer"),
        (
            "equiv_v4",
            {
                "width": 32,
                "n_vecs": 6,
                "depth": 1,
                "two_hop": False,
                "local_scale_mode": "damped",
                "local_scale_cap": 2.5,
                "dir_cap": 1.0,
                "initial_scale": 1e-4,
                "post_rms": True,
            },
            "EquivOptV4",
        ),
        (
            "equiv_v5",
            {
                "width": 32,
                "n_vecs": 6,
                "depth": 1,
                "two_hop": False,
                "local_scale_mode": "damped",
                "local_scale_cap": 2.5,
                "dir_cap": 1.0,
                "initial_scale": 1e-4,
                "post_rms": True,
            },
            "EquivOptV5",
        ),
    ],
)
def test_custom_checkpoint_perturbation_zero_control_and_backend(tmp_path, arch, model_config, expected):
    if not ROOT.is_dir():
        pytest.skip("official assets are provisioned on the cluster")
    ckpt = tmp_path / f"{arch}_weights_000004.pt"
    digest = _make_synthetic_checkpoint(ckpt, arch, model_config, step=4)
    (tmp_path / "metadata.json").write_text(json.dumps({"sha": "a" * 40}))

    out_ema = tmp_path / f"{arch}_ema"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.research.official_perturbation",
            "--out",
            str(out_ema),
            "--weights",
            str(ckpt),
            "--sha256",
            digest,
            "--kind",
            "ema",
            "--step",
            "4",
            "--steps",
            "4",
            "--ulps",
            "1",
        ],
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    report = json.loads((out_ema / "report.json").read_text())
    assert report["zero_reproduced"] is True
    inputs = report["inputs"]
    assert inputs["diagnostic_only"] is True
    assert inputs["native_unmodified_path"] is False
    assert inputs["release_checkpoint"] is False
    assert inputs["weights"] == digest
    assert inputs["weights_path"] == str(ckpt.resolve())
    assert inputs["weights_kind"] == "ema"
    assert inputs["step"] == 4
    assert inputs["arch"] == arch
    assert inputs["backend"] == expected
    assert inputs["model"]["checkpoint_sha256"] == digest
    assert inputs["model"]["expected_backend"] == expected
    assert inputs["model"]["model_source_sha256"] == (None if arch == "official" else sha(MODELS_PATH))
    trials = report["trials"]
    assert set(trials) == {"baseline", "zero", "division", "ulp-1"}
    assert len({t["state_before"] for t in trials.values()}) == 1
    assert trials["zero"]["trace_sha256"] == trials["baseline"]["trace_sha256"]
    assert trials["ulp-1"]["injection"]["changed_components"] > 0
    assert trials["division"]["injection"]["changed_components"] > 0
    from research.official_lopt.acceptance import _identity
    from research.official_lopt.probe_audit import audit_probe

    registered = dict(
        ulps=[1], probe_steps=4, spec=dict(steps=4, kind="ema"), revision="a" * 40, probe_code=inputs["code"]
    )
    trained = dict(weights_sha256=digest, identity=_identity(inputs["model"], (digest, "ema", 4)), path=str(ckpt))
    recomputed = audit_probe(out_ema, registered, trained)
    assert recomputed["response"]["ulp-1"] == trials["ulp-1"]["summary"]
    with pytest.raises(ValueError):
        audit_probe(out_ema, dict(registered, spec=dict(steps=4, kind="online")), trained)
    with (out_ema / "zero/trace.jsonl").open("ab") as trace:
        trace.write(b"\n")
    with pytest.raises(ValueError, match="trace"):
        audit_probe(out_ema, registered, trained)

    for trial in trials.values():
        assert trial["rollout"]["runtime"]["backend"] == [expected]
        assert trial["rollout"]["runtime"]["native_unmodified_path"] is False
        assert trial["rollout"]["runtime"]["model"]["weights_kind"] == "ema"

    # Verify online vs ema branch actually changes the loaded weights and trajectory for equiv_v5.
    if arch == "equiv_v5":
        out_online = tmp_path / f"{arch}_online"
        proc_on = subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.research.official_perturbation",
                "--out",
                str(out_online),
                "--weights",
                str(ckpt),
                "--sha256",
                digest,
                "--kind",
                "online",
                "--step",
                "4",
                "--steps",
                "4",
                "--ulps",
                "1",
            ],
            capture_output=True,
            text=True,
            timeout=240,
        )
        assert proc_on.returncode == 0, proc_on.stdout + proc_on.stderr
        report_on = json.loads((out_online / "report.json").read_text())
        assert report_on["zero_reproduced"] is True
        assert report_on["inputs"]["weights_kind"] == "online"
        assert report_on["trials"]["baseline"]["state_before"] != trials["baseline"]["state_before"]
