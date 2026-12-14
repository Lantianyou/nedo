"""Regression tests for rejection accounting and independent offline evidence checks."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch
from research.official_lopt.acceptance import RELEASE, compare
from research.official_lopt.protocol import (
    COLD_SCENES,
    PINS,
    SCENES,
    budgets,
    frame_ids,
    native_maxima,
    schedule,
    sha,
    telemetry,
)
from research.official_lopt.train import _measure_peak
from research.official_lopt.training_log import LEGACY, Accounting, audit, capture_slots, check_job, step_record


def _episode():
    return SimpleNamespace(
        sequence=SimpleNamespace(garment="dress", num_steps=2),
        solver=SimpleNamespace(
            config=SimpleNamespace(iterations=10), model=SimpleNamespace(pinned=torch.tensor([True, False]))
        ),
        state=SimpleNamespace(frame=1, iteration=9),
    )


def _attempt(step, finite=True):
    pool = SimpleNamespace(episodes=[_episode() for _ in range(3)])
    before = capture_slots(pool, [2, 0, 1])
    # The same slots are replaced for both final-frame outcomes, only the old state reveals why.
    pool.episodes[0].state.iteration = 10
    pool.episodes[2].state = SimpleNamespace(frame=2, iteration=0)
    pool.episodes = [_episode() for _ in range(3)]
    history = SimpleNamespace(
        last_update=torch.tensor([[[900.0, 900.0, 900.0], [2.0, 2.0, 2.0]]]), log_scale=torch.zeros(1, 1, 3)
    )
    completed = [(0, SimpleNamespace(history=history)), (2, None)]
    event = step_record(step, before, pool, completed, torch.tensor([99.0, 3.0]), finite)
    _measure_peak(event, None, completed, before)
    return event


def _meta():
    return dict(
        schema=LEGACY,
        step=10,
        total_steps=12,
        pool_size=3,
        batch_size=3,
        log_every=4,
        start_resets=7,
        arch="equiv_v4",
        model_source_sha256="a" * 64,
        parameters=42,
        model_config={},
        curriculum="official",
        ema_decay=0.998,
    )


def _write(path, obj):
    path.write_text(json.dumps(obj) + "\n")


def test_training_audit_replays_resets_and_skips(tmp_path):
    meta = _meta()
    book = Accounting(meta)
    a, b = _attempt(11), _attempt(12, False)
    assert a["peak"] == [0, "dress", 1, 9, 10]
    assert a["peak_update"]["rms"] == pytest.approx(2.0)
    assert a["peak_update"]["scale_xyz"] == [1.0, 1.0, 1.0]
    assert a["proposal_energy"] == [3.0, 99.0, None]
    assert a["reset"] == {"2": "horizon", "0": "bad_edges", "1": "invalid_proposal"}
    book.add(a)
    book.add(b)
    row = book.close_window(13)
    assert row["selected"] == 6 and row["accepted"] == 2
    assert row["loss_mean"] == 51 and row["energy_per_selected_on_updates"] == 34
    assert row["accepted_energy"]["p100"] == 99
    assert row["optimizer_steps"] == row["skipped_steps"] == row["nonfinite_steps"] == 1
    _write(tmp_path / "meta.json", meta)
    _write(tmp_path / "train.jsonl", row)
    (tmp_path / "attempts.jsonl").write_text(json.dumps(a) + "\n" + json.dumps(b) + "\n")
    weights = tmp_path / "weights_000012.pt"
    weights.write_bytes(b"final")
    summary = {
        **book.summary(),
        **{k: meta[k] for k in ("arch", "parameters", "model_config", "curriculum")},
        "sha256": {p.name: sha(p) for p in tmp_path.iterdir()},
    }
    _write(tmp_path / "summary.json", summary)
    result = audit(tmp_path)
    assert result["weights_verified"]
    assert result["training_status"] == "review_required"
    assert result["segment_resets"] == dict(horizon=1, invalid_proposal=2, nonfinite_gradient=2, bad_edges=1)
    weights.write_bytes(b"different")
    with pytest.raises(ValueError, match="artifact changed"):
        audit(tmp_path)
    weights.unlink()
    assert not audit(tmp_path)["weights_verified"]
    _write(tmp_path / "train.jsonl", {**row, "accepted": 6})
    with pytest.raises(ValueError, match="window disagrees"):
        audit(tmp_path)


def test_no_survivor_and_corrupt_training_logs(tmp_path):
    _write(tmp_path / "meta.json", {"step": 0})
    with pytest.raises(ValueError, match="legacy"):
        audit(tmp_path)
    book = Accounting(_meta())
    with pytest.raises(ValueError, match="discontinuity"):
        book.add(_attempt(12))
    with pytest.raises(ValueError, match="missing proposal"):
        book.add({**_attempt(11), "reset": {}})
    with pytest.raises(ValueError, match="incomplete"):
        book.summary()
    pool = SimpleNamespace(episodes=[_episode() for _ in range(3)])
    before = capture_slots(pool, [0, 1, 2])
    pool.episodes = [_episode() for _ in range(3)]
    book.add(step_record(11, before, pool, [], None, True))
    window = book.close_window(10)
    assert window["loss_mean"] is None and window["skipped_steps"] == 1
    book.add(_attempt(12))
    with pytest.raises(ValueError, match="resets do not reconcile"):
        book.close_window(11)


def test_batch_evidence_must_belong_to_completed_job(tmp_path):
    _write(tmp_path / "exit.json", dict(rc=124, timed_out=True))
    with pytest.raises(ValueError, match="rc=124"):
        check_job(tmp_path)
    ident = dict(job="job", name="candidate", slot="host:1")
    _write(tmp_path / "metadata.json", dict(**ident, started=20))
    _write(tmp_path / "exit.json", dict(**ident, rc=0, timed_out=False, finished=19))
    with pytest.raises(ValueError, match="stale"):
        check_job(tmp_path)
    _write(tmp_path / "exit.json", dict(**ident, rc=0, timed_out=False, finished=21))
    check_job(tmp_path)


def _make_native(folder, name, model):
    spec = SCENES[name]
    n = spec["total_steps"]
    saved = [0, *schedule(n, spec["save_stride"])]
    rows = []
    for i in schedule(n, spec["check_stride"]):
        metrics, energy = telemetry(name)
        row = dict.fromkeys(metrics, 0)
        row.update(step=i, energy=dict.fromkeys(energy,1.0), edge_max=2.0)
        if name == "kick":
            row.update(iterations=spec["iterations"], body_target_max_mm=0.75)
        rows.append(row)
    metrics = folder / f"{name}.metrics.jsonl"
    metrics.write_text("".join(json.dumps(r) + "\n" for r in rows))
    result = dict(status="complete", failure=None, steps=n, total_steps=n, case=name, weights=model["weights"])
    _write(folder / f"{name}.result.json", result)
    record = {
        **result,
        **{k: spec[k] for k in ("iterations", "plan_sha256", "verts", "dat", "family", "cuda_graph")},
        "model": model,
        "source_sha256": PINS["source_sha256"],
        "saved_frames": saved,
        "metrics_sha256": sha(metrics),
        "edge_pass": True,
        "maxima": native_maxima(rows),
        "protocol": "official-native-v1",
        "engine": "FusedOptimizer",
        "compiled": False,
    }
    _write(folder / f"{name}.native.json", record)


def _make_cold(folder, name, model):
    spec = SCENES[name]
    endpoint = dict(
        finite=True, grad_norm=0.25, energy=1.1, endpoint_nonincrease=False, rel_grad=0.125, stationary_start=False,
        energy_drop=1.0-1.1, hit_1pct=False, hit_5pct=False,
    )
    probes = [
        dict(frame=i, e0=1.0, g0=2.0, by_k={str(k): endpoint for k in budgets(name)})
        for i in frame_ids(spec["total_steps"])
    ]
    _write(
        folder / f"{name}.cold.json",
        {
            **{k: spec[k] for k in ("iterations", "plan_sha256", "ref_sha256", "family", "total_steps")},
            "scene": name,
            "protocol": "cold-rebuilt-fp32-v1",
            "source_sha256": PINS["source_sha256"],
            "model": model,
            "baseline": model,
            "release": probes,
            "candidate": probes,
        },
    )


def test_complete_evidence_is_not_a_win(tmp_path):
    model = dict(
        weights="release.pt",
        weights_kind="online",
        state_key="network",
        step=-1,
        arch="official",
        model_config={},
        n_params=10,
        checkpoint_sha256=RELEASE[0],
    )
    for name in SCENES:
        _make_native(tmp_path, name, model)
    for name in COLD_SCENES:
        _make_cold(tmp_path, name, model)

    def check():
        return compare(tmp_path, tmp_path, tmp_path, RELEASE)

    result = check()
    assert result["promotion"] == "not_assessed"
    assert len(result["native"]) == 15 and len(result["cold"]) == 14
    assert result["cold"]["ballet"]["1"]["candidate"]["energy_increases"] == 8
    assert "ballet/candidate: endpoint energy increased at default K" in result["review_reasons"]
    assert "kick" in result["native"] and "kick" not in result["cold"]

    def corrupt(file, change, pattern):
        path = tmp_path / file
        original = path.read_bytes()
        record = json.loads(original)
        change(record)
        _write(path, record)
        with pytest.raises(ValueError, match=pattern):
            check()
        path.write_bytes(original)

    corrupt("ballet.cold.json", lambda r: r["model"].update(weights_kind="ema"), "wrong checkpoint")
    corrupt("ballet.cold.json", lambda r: r["candidate"].pop(), "incomplete frames")
    corrupt("ballet.cold.json", lambda r: r["candidate"][0]["by_k"]["1"].update(rel_grad=0.0), "inconsistent")
    corrupt("ballet.cold.json", lambda r: r["candidate"][0].update(g0=float("nan")), "nonfinite evidence")
    corrupt("kick.native.json", lambda r: r["maxima"].update(edge_max=0.0), "maxima")
    corrupt("kick.native.json", lambda r: r["saved_frames"].pop(), "recorded frame")
    corrupt("kick.result.json", lambda r: r.update(status="failed"), "inconsistent raw")
    (tmp_path / "kick.metrics.jsonl").write_bytes(b"")
    with pytest.raises(ValueError, match="inconsistent raw"):
        check()
    (tmp_path / "kick.native.json").unlink()
    with pytest.raises(ValueError, match="kick.native.json"):
        check()


def test_checkpoint_selection_and_fused_request_fail_closed(tmp_path):
    from research.official_lopt.eval_official import _diagnostic_backend, checkpoint

    weights = tmp_path / "weights_000012.pt"
    payload = dict(
        network={"w": torch.tensor([1.0])},
        ema_state_dict={"w": torch.tensor([2.0])},
        arch="equiv_v5",
        step=12,
        model_config={},
        ema_decay=0.998,
    )
    torch.save(payload, weights)
    state, meta = checkpoint(weights, "ema", 12)
    assert state["w"].item() == 2 and meta["ema_decay"] == 0.998
    assert meta["checkpoint_sha256"] == sha(weights)
    with pytest.raises(ValueError, match="unsupported"):
        _diagnostic_backend(None, meta, use_fused=True, compile_model=False)
    with pytest.raises(ValueError, match="expected step"):
        checkpoint(weights, "online", 13)
    _write(tmp_path / "metadata.json", {"command": ["--ema-decay", "0.0"]})
    with pytest.raises(ValueError, match="EMA decay"):
        checkpoint(weights, "ema", 12)
    torch.save({**payload, "ema_state_dict": {}}, weights)
    with pytest.raises(ValueError, match="missing ema_state_dict"):
        checkpoint(weights, "ema", 12)


def test_legacy_counters_and_missing_depth():
    from research.official_lopt.report import scene_health, summarize_paired

    row = dict(
        status="complete",
        steps=42,
        total_steps=42,
        bad_edge_max=0.0,
        edge_max=2.0,
        family="cloth",
        iterations=5,
        ms_per_step=2.0,
        probes=[],
        probe_summary={},
    )
    summary = summarize_paired("demo", {"kick": row}, {"kick": row})
    assert summary["diagnostic_only"] and summary["paired_count"] == 1
    assert summary["all_defK"]["n_probed"] == summary["all_defK"]["n_abs_gk"] == summary["depth_count"] == 0
    assert not scene_health({**row, "steps": 43})[0]
    assert not scene_health({**row, "probe_summary": {"5": {"finite_rate": 0.75, "gm_rel_grad": 0.001}}})[0]
