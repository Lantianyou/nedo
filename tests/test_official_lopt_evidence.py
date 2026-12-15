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
from scripts.research.training_incidents import incidents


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
    report = incidents(tmp_path)
    assert report["abnormal_resets"] == 5
    assert report["by_garment"] == {"dress": {"invalid_proposal": 2, "nonfinite_gradient": 2, "bad_edges": 1}}
    bad, invalid, *_ = report["events"]
    assert bad == dict(step=11, slot=0, garment="dress", frame=1, iteration=9, budget=10,
                       reason="bad_edges", proposal_energy=99)
    assert invalid["reason"] == "invalid_proposal" and invalid["proposal_energy"] is None
    weights.write_bytes(b"different")
    with pytest.raises(ValueError, match="artifact changed"):
        audit(tmp_path)
    with pytest.raises(ValueError, match="artifact changed"):
        incidents(tmp_path)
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
        row.update(step=i, energy=dict.fromkeys(energy, 1.0), edge_max=2.0)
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
        finite=True,
        grad_norm=0.25,
        energy=1.1,
        endpoint_nonincrease=False,
        rel_grad=0.125,
        stationary_start=False,
        energy_drop=1.0 - 1.1,
        hit_1pct=False,
        hit_5pct=False,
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


def _release_model():
    return dict(
        weights="release.pt",
        weights_kind="online",
        state_key="network",
        step=-1,
        arch="official",
        model_config={},
        n_params=10,
        checkpoint_sha256=RELEASE[0],
    )


def _cold_records(root):
    for name in COLD_SCENES:
        _make_cold(root, name, _release_model())
    return {name: json.loads((root / f"{name}.cold.json").read_bytes()) for name in COLD_SCENES}


def _set_endpoint(record, frame, ratio):
    row = record["candidate"][frame]
    row["by_k"][str(record["iterations"])].update(grad_norm=row["g0"] * ratio, rel_grad=ratio)


def test_frame_metric_does_not_average_scenes_or_clip(tmp_path):
    import math
    import statistics

    from research.official_lopt.metrics import geometric, score

    records = _cold_records(tmp_path)
    # The high outlier would reverse the ranking with the GM of per-scene arithmetic means.
    for data in records.values():
        for i in range(8):
            _set_endpoint(data, i, 1e-8 if i < 7 else 8.0)
    paired = score(records)["groups"]["all"]
    assert paired["frames"] == 112
    assert paired["candidate"]["gm_relative"] == pytest.approx(math.exp(7 / 8 * math.log(1e-8) + math.log(8) / 8))
    assert paired["candidate"]["gm_relative"] < paired["release"]["gm_relative"] < statistics.fmean([1e-8] * 7 + [8.0])
    assert paired["candidate"]["worst_abs"] == 16.0
    _set_endpoint(records["basketball"], 0, 0.0)
    assert score(records)["groups"]["all"]["gm_relative_ratio"] is None
    records.pop("basketball")
    with pytest.raises(ValueError, match="every predeclared"):
        score(records)
    for invalid in ([], [1, math.inf], [math.nan, 2], [-1, 3]):
        with pytest.raises(ValueError):
            geometric(invalid)


def test_only_a_complete_stable_repeated_result_can_reach_review(tmp_path):
    import copy

    from research.official_lopt.decision import screen
    from research.official_lopt.metrics import score

    records = _cold_records(tmp_path)
    for rec in records.values():
        for i in range(8):
            _set_endpoint(rec, i, 0.1)
    native = {
        scene: {side: dict(edge_max=2.0, bad_edge_fraction=0.0) for side in ("release", "candidate")}
        for scene in SCENES
    }
    trial = dict(native=native, score=score(records))
    trials = [copy.deepcopy(trial) for _ in range(3)]
    assert screen(trials, control=False)["verdict"] == "eligible_for_review"
    assert screen(trials, control=True)["verdict"] == "unstable"
    with pytest.raises(ValueError, match="insufficient"):
        screen(trials[:2], control=False)
    # A single recovered mid-trajectory failure in the reference invalidates even a very strong candidate.
    for side in ("release", "candidate"):
        peak = trials[1]["native"]["basketball"][side]
        peak["bad_edge_fraction"] = 0.1338
        assert screen(trials, control=False)["verdict"] == "unsafe"
        peak.update(bad_edge_fraction=0.0, edge_max=2.3)
        assert screen(trials, control=False)["verdict"] == "unstable"
        peak["edge_max"] = 2.0
    scene = trials[0]["score"]["scenes"]["basketball"]
    scene["candidate"]["worst_abs"] = 10
    assert screen(trials, control=False)["verdict"] == "regression"
    scene["release"]["stationary_starts"] = 1
    assert screen(trials, control=False)["verdict"] == "undefined"
    for rec in records.values():
        for i in range(8):
            _set_endpoint(rec, i, 0.124)
    trial["score"] = score(records)
    assert screen([trial] * 3, control=False)["verdict"] == "inconclusive"


def test_reject_ambiguous_or_missing_raw_evidence(tmp_path):
    from research.official_lopt.protocol import cold_checks, native_checks, parse

    for raw in ('{"step":1,"step":2}', '{"a":[{"n":1e400}]}', "[NaN]"):
        with pytest.raises(ValueError):
            parse(raw)
    name = "basketball"
    _make_native(tmp_path, name, _release_model())
    saved = parse((tmp_path / f"{name}.native.json").read_bytes())["saved_frames"]
    result = parse((tmp_path / f"{name}.result.json").read_bytes())
    rows = [parse(line) for line in (tmp_path / f"{name}.metrics.jsonl").read_bytes().splitlines()]
    for row in rows:
        del row["vt_dropped_last_query"]
    with pytest.raises(ValueError, match="telemetry"):
        native_checks(name, result, rows, saved)
    cold = _cold_records(tmp_path)[name]
    endpoint = cold["candidate"][0]["by_k"]["1"]
    for key, value in (("rel_grad", True), ("energy_drop", 0.0), ("hit_1pct", True), ("endpoint_nonincrease", 0)):
        old = endpoint[key]
        endpoint[key] = value
        with pytest.raises(ValueError, match="inconsistent"):
            cold_checks(name, cold)
        endpoint[key] = old


def test_step_addressing_and_exposure_are_distinct():
    from dataclasses import dataclass

    from research.official_lopt.sampling import SPLIT, Exposure, compare_exposures, scheduled_slots
    from research.official_lopt.training_log import SCHEMA

    @dataclass
    class Sequence:
        motion: torch.Tensor

    @dataclass
    class Material:
        density: float

    def exposure(motion, frame=0):
        ep = _episode()
        ep.sequence = Sequence(torch.tensor(motion))
        ep.cloth_contact = True
        ep.solver.model.material = Material(0.5)
        return Exposure().fingerprint({3: (ep, frame, 0)})

    # Step 709 in Wave 5 reset an extra slot, changing torch.randperm at step 710.
    initial = torch.Generator().manual_seed(317)
    again = torch.Generator().manual_seed(317)
    torch.rand(7, generator=initial)
    assert torch.randperm(64, generator=initial).tolist() != torch.randperm(64, generator=again).tolist()
    slots = [scheduled_slots(317, i, 64, 8) for i in range(1, 712)]
    assert slots[709:] == [scheduled_slots(317, i, 64, 8) for i in (710, 711)]
    assert all(len(set(s)) == 8 for s in slots)
    a = dict(step=709, selected=[3], reset={}, exposure_sha256=exposure([1.0, 2.0]))
    b = {**a, "step": 710}
    c = {**a, "reset": {"3": "bad_edges"}}
    d = {**b, "exposure_sha256": exposure([1.0, 3.0])}
    assert exposure([1.0, 2.0], 1) != a["exposure_sha256"]
    result = compare_exposures(map(json.dumps, [a, b]), map(json.dumps, [c, d]))
    assert result["first_difference"] == {"reset": 709, "selected": None, "exposure_sha256": 710}
    assert not result["same_exposure"]
    event = {**_attempt(11), "exposure_sha256": "f" * 64}
    meta = {**_meta(), "schema": SCHEMA, "sampling": SPLIT, "seed": 317}
    event["selected"] = list(reversed(scheduled_slots(317, 11, 3, 3)))
    with pytest.raises(ValueError, match="schedule"):
        Accounting(meta).add(event)


def _synthetic_batch(root):
    from research.official_lopt import study

    reg = study.registration("a" * 40, "0" * 32, 3, str(study.OFFICIAL), *RELEASE)
    batch = study.manifest(reg)
    lock = study.digest(reg)
    job = study.job_id(reg, batch)
    events = []
    for point in batch["points"]:
        key = point["name"]
        trial, scene = key.split("-", 1)
        out = root / key
        data = out / "data"
        for side in ("release", "candidate"):
            (data / side).mkdir(parents=True)
            _make_native(data / side, scene, _release_model())
        if scene in COLD_SCENES:
            (data / "cold").mkdir()
            _make_cold(data / "cold", scene, _release_model())
        path = f"/batch/{job}/{key}"
        identity = dict(job=job, name=key, slot="gpu-130:0")
        cmd = ["python", "-u", "-m", study.MODULE, *point["args"], "--out", path]
        _write(out / "metadata.json", dict(**identity, sha=reg["revision"], started=1, command=cmd))
        events.append(dict(**identity, path=path, finished=2, rc=0, cached=False, timed_out=False))
        _write(out / "exit.json", events[-1])
        _write(
            out / "attempt.json",
            dict(registration=lock, trial=int(trial[1:]), scene=scene, metadata=sha(out / "metadata.json")),
        )
        env = dict.fromkeys(("python", "torch", "warp", "cuda", "driver", "numpy", "triton"), "pinned")
        env.update(gpu="NVIDIA GeForce RTX 4090", capability=[8, 9], tf32_override=None, omp="2")
        _write(out / "receipt.json", dict(attempt=sha(out / "attempt.json"), files=study._files(data), runtime=env))
    _write(
        root / "summary.json",
        dict(
            job=job,
            sha=reg["revision"],
            name=batch["name"],
            status="complete",
            failed=[],
            pending=[],
            error=None,
            results=events,
            planned=45,
            completed=45,
            succeeded=45,
        ),
    )
    return reg, lock


def test_study_requires_every_original_execution_and_recomputes_offline(tmp_path):
    from research.official_lopt import study

    reg, lock = _synthetic_batch(tmp_path)

    def check():
        return study.audit(reg, lock, tmp_path)

    report = check()
    assert report["verdict"] == "control_only" and report["promotion"] == "not_assessed"
    assert len(report["trials"]) == 3 and report["trials"][0]["score"]["groups"]["all"]["frames"] == 112
    with pytest.raises(ValueError, match="digest"):
        study.audit({**reg, "repeats": 4}, lock, tmp_path)
    with pytest.raises(ValueError, match="changed"):
        study.manifest({**reg, "code": "0" * 64})
    folder = tmp_path / "r002-ballet"
    with pytest.raises(FileExistsError):
        study.worker(reg, 2, "ballet", folder)

    def invalid(path, modify):
        old = path.read_bytes()
        obj = json.loads(old)
        modify(obj)
        _write(path, obj)
        result = check()
        assert result["verdict"] == "invalid" and result["errors"] and "trials" not in result
        path.write_bytes(old)

    invalid(folder / "exit.json", lambda r: r.update(rc=255))
    invalid(folder / "metadata.json", lambda r: r.update(sha="b" * 40))
    invalid(folder / "receipt.json", lambda r: r["runtime"].update(warp="other"))
    invalid(folder / "data/cold/ballet.cold.json", lambda r: r["model"].update(weights_kind="ema"))
    invalid(tmp_path / "summary.json", lambda r: r["results"].append(r["results"][0]))
    (folder / "attempt.json").write_bytes((tmp_path / "r001-ballet/attempt.json").read_bytes())
    assert check()["verdict"] == "invalid"
    (folder / "exit.json").unlink()
    assert check()["verdict"] == "invalid"


@pytest.mark.cuda
def test_official_reference_replays_a_prepared_tet_step():
    import subprocess
    import sys

    from research.official_lopt.protocol import ROOT

    if not ROOT.is_dir():
        pytest.skip("pinned official assets are provisioned on the cluster")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "research.official_lopt.reference",
            "--scene",
            "beam-mass-ratio",
            "--iterations",
            "2",
            "--repeats",
            "2",
        ],
        capture_output=True,
        text=True,
        timeout=160,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout.splitlines()[-1])
    assert report["first_difference"]["ordered"] == [None]


def test_official_cli_control_requires_full_diagnostic_trace_and_keeps_peak(tmp_path, monkeypatch):
    import numpy as np
    from scripts.research import official_cli_control as cli

    plan = tmp_path / "basketball.yaml"
    plan.write_text("steps: 120\n")
    rows = [
        {"step": 60, "edge_max": 51, "bad_edge_fraction": 0.06},
        {"step": 120, "edge_max": 2, "bad_edge_fraction": 0},
    ]
    required, terms = telemetry("basketball")
    for row in rows:
        row.update(dict.fromkeys(required - row.keys(), 0), energy=dict.fromkeys(terms, 1.0))

    def run(cmd, check):
        from pathlib import Path

        assert check and cmd[2] == str(cli.ROOT / "infer.py")
        assert cmd[3:7] == ["--config", str(plan), "--weights", str(cli.WEIGHTS)]
        work = Path(cmd[-1])
        work.mkdir()
        (work / "plan.yaml").write_bytes(plan.read_bytes())
        _write(work / "result.json", dict(case="basketball", status="complete", failure=None,
                weights=str(cli.WEIGHTS.resolve()), steps=120, total_steps=120))
        (work / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        frames = np.zeros((13, 4, 3), dtype=np.float32)
        np.savez(work / "rollout.npz", saved_steps=np.arange(0, 121, 10), positions=frames, body_positions=frames)

    monkeypatch.setattr(cli.subprocess, "run", run)
    result = cli.trial(tmp_path / "ok", plan, 120)
    assert result["first_limit"] == 60 and result["maxima"]["bad_edge_fraction"] == 0.06
    assert "seconds" not in result["metrics"][0]
    assert cli.compare(result, result)["reproduced"] and not cli.compare(result, result)["edge_limits_passed"]
    del rows[-1]["energy"]["stitch"]
    with pytest.raises(ValueError, match="incomplete rollout"):
        cli.trial(tmp_path / "missing-term", plan, 120)
    rows[-1]["energy"]["stitch"] = 1.0
    rows.pop(0)
    with pytest.raises(ValueError, match="incomplete rollout"):
        cli.trial(tmp_path / "incomplete", plan, 120)
    assert (tmp_path / "incomplete" / "metrics.jsonl").is_file()


def test_diagnostic_replay_checks_middle_frames_mass_and_all_physical_metrics():
    import copy

    from scripts.research.official_cli_control import compare

    run = dict(
        initial="initial",
        body="body",
        runtime=dict(mass="same", gpu="1", cuda_graph=True, captures=1),
        frames=[{"step": i, "sha256": str(i)} for i in (0, 10, 20)],
        metrics=[dict(step=20, energy=dict(stitch=0.5))],
        first_limit=None,
    )
    other = copy.deepcopy(run)
    other["frames"][1]["sha256"] = "different"
    assert compare(run, other)["first_different_frames"] == 10
    assert not compare(run, other)["reproduced"]
    other = copy.deepcopy(run)
    other["metrics"][0]["energy"]["stitch"] += 0.1
    assert compare(run, other)["first_different_metrics"] == 20
    other = copy.deepcopy(run)
    other["runtime"]["mass"] = "new"
    assert compare(run, other)["mass_changed"] and not compare(run, other)["reproduced"]
    other["runtime"]["cuda_graph"] = False
    with pytest.raises(ValueError, match="different worker"):
        compare(run, other)
    with pytest.raises(ValueError, match="inputs diverged"):
        compare(run, dict(run, body="different"))
    with pytest.raises(ValueError, match="schedules"):
        compare(run, dict(run, frames=run["frames"][:-1]))


def test_debug_mode_boundary_and_contact_capacity():
    from scripts.research.official_determinism import first_operator, one_pair_per_thread

    entry = dict(op="index_add_", input="a", output="b")
    assert first_operator([entry], [entry]) is None
    for field in ("op", "input", "output"):
        other = dict(entry, **{field: "x"})
        diff = first_operator([entry, entry], [entry, other])
        assert diff["field"] == field and diff["index"] == 1
    assert first_operator([entry], [])["field"] == "length"
    view = SimpleNamespace(shape=(4_194_304,))
    inputs = [None] * 4 + [view, view, None, 524288, "grad"]
    count, updated = one_pair_per_thread(524288, inputs)
    assert updated[-2] == count == view.shape[0]
    assert inputs[-2] == 524288 and updated[-1] == "grad"
    with pytest.raises(ValueError, match="layout"):
        one_pair_per_thread(1, inputs)


def test_training_replay_catches_transient_divergence_and_truncation():
    from scripts.research.official_training_replay import first_difference

    one = dict(
        step=1, weights="1", updated="2", mass="m", resets=[], selected=[0], exposure="e", candidate="x",
        accepted=[0], losses="l", gradients="g",
    )
    two = dict(one, step=2, weights="2", updated="3")
    run = dict(info={"gpu": "one"}, trace=[one, two], final="3")
    assert first_difference(run, run, 2) is None
    for key in ("exposure", "losses", "gradients"):
        other = dict(run, trace=[dict(one, **{key: "other"}), two])
        assert first_difference(run, other, 2) == dict(step=1, field=key)
    with pytest.raises(ValueError, match="incomplete training"):
        first_difference(run, dict(run, trace=[two]), 2)
    with pytest.raises(ValueError, match="runtime"):
        first_difference(run, dict(run, info={"gpu": "two"}), 2)


@pytest.mark.cuda
def test_official_deterministic_graph_pair_and_debugmode(tmp_path):
    import subprocess
    import sys

    from research.official_lopt.protocol import ROOT

    if not ROOT.is_dir():
        pytest.skip("pinned official assets are provisioned on the cluster")
    for module, argv in (
        ("official_determinism", ["--mode", "geometry"]),
        ("official_cli_control", ["--mode", "both", "--steps", "10"]),
    ):
        proc = subprocess.run(
            [sys.executable, "-m", f"scripts.research.{module}", *argv, "--out", str(tmp_path / module)],
            capture_output=True, text=True, timeout=180,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
    data = json.loads((tmp_path / "official_cli_control/control.json").read_text())
    assert data["comparison"]["reproduced"] and data["comparison"]["mass_changed"] is False
    assert all(r["runtime"]["captures"] > 0 for r in data["trials"])


@pytest.mark.cuda
def test_official_training_replays_through_optimizer_graph(tmp_path):
    import subprocess
    import sys

    from research.official_lopt.protocol import ROOT

    if not ROOT.is_dir():
        pytest.skip("pinned official assets are provisioned on the cluster")
    output = tmp_path / "train"
    # Two optimizer warmups, capture, then a replay.
    proc = subprocess.run(
        [
            sys.executable, "-m", "scripts.research.official_training_replay", "--steps", "4",
            "--out", str(output),
        ],
        capture_output=True, text=True, timeout=300,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    report = json.loads((output / "comparison.json").read_text())
    assert report["first_difference"] is None and report["final_weights_match"]
    trial = json.loads((output / "trial-1.json").read_text())
    assert trial["info"]["config"]["train"]["steps"] == 500_000
    assert trial["info"]["arithmetic"]["fuse_fp"] is False
    assert trial["parity_checks"] >= 8 and trial["max_relative_error"] <= 1e-5
