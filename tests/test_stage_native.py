"""Replay split batches offline, with the same evidence checks as on the cluster."""

import json

import pytest
from research.official_lopt import acceptance, experiment, protocol, study
from scripts.cluster import batch_run
from scripts.cluster.preflight import digest
from scripts.research import stage_native as stage


def _spec(root):
    model = {
        "weights_kind": "ema",
        "state_key": "ema_state_dict",
        "step": 40000,
        "arch": "equiv_minimal",
        "model_config": {},
        "n_params": 32,
        "model_source_sha256": "e" * 64,
    }
    models = {
        "release": dict(
            weights=str(stage.OFFICIAL_CKPT),
            checkpoint_sha256=acceptance.RELEASE[0],
            step=-1,
            weights_kind="online",
            state_key="network",
            arch="official",
            model_config={},
            n_params=113574,
        )
    }
    checkpoints = {}
    for arm, label in zip("abc", ("s1-b16-severe", "s1-b8-severe", "s1-b8-random"), strict=True):
        trained = dict(model, weights=f"/{arm}/weights_040000.pt", checkpoint_sha256=arm * 64)
        models[arm] = trained
        identity = acceptance._identity(trained, (arm * 64, "ema", 40000))
        checkpoints[label] = dict(path=trained["weights"], weights_sha256=arm * 64, identity=identity)
    study.write(root / "checkpoints.json", checkpoints)
    # Point names deliberately disagree with the scenes.
    points = []
    scenes = {
        "kick": "squishy-ball",
        "beam": "teapot-random",
        "again": "teapot-random",
        "teapot": "kick",
        "short": "breakdancing",
    }
    for key, scene in scenes.items():
        for arm, model in models.items():
            args = [
                "--scene",
                scene,
                "--weights",
                model["weights"],
                "--weights-kind",
                model["weights_kind"],
                "--step",
                str(model["step"]),
                "--out",
                "{out}/native",
            ]
            points.append(dict(name=f"{arm}-{key}", args=args))
    study.write(root / "full.json", dict(name="native", module="research.official_lopt.native", points=points))
    return models


def _evidence(folder, scene, model, problems):
    spec = protocol.SCENES[scene]
    n = spec["total_steps"]
    metrics, terms = protocol.telemetry(scene)
    rows = []
    for i in protocol.schedule(n, spec["check_stride"]):
        row = dict.fromkeys(metrics, 0)
        row.update(step=i, energy=dict.fromkeys(terms, 0), edge_max=2)
        rows.append(row)
    rows[0].update(problems)
    raw = folder / f"{scene}.metrics.jsonl"
    raw.write_text("".join(json.dumps(r) + "\n" for r in rows))
    maxima = protocol.native_maxima(rows)
    result = dict(status="complete", failure=None, case=scene, steps=n, total_steps=n, weights=model["weights"])
    study.write(folder / f"{scene}.result.json", result)
    record = dict(
        **result,
        **{k: spec[k] for k in ("plan_sha256", "iterations", "dat", "cuda_graph", "family", "verts")},
        model=model,
        engine=acceptance.ENGINES[model["arch"]],
        compiled=False,
        saved_frames=[0, *protocol.schedule(n, spec["save_stride"])],
        protocol="official-native-v1",
        source_sha256=protocol.PINS["source_sha256"],
        maxima=maxima,
        metrics_sha256=protocol.sha(raw),
        edge_pass=protocol.passes_edges(maxima),
    )
    study.write(folder / f"{scene}.native.json", record)


def _prepare(root, issue=None, candidate="s1-b16-severe"):
    models = _spec(root)
    out = root / "staged"
    lock = stage.plan(root / "full.json", root / "checkpoints.json", [candidate], "a" * 40, out)
    reg = experiment.read(out / "registration.json")
    batch = batch_run.load_manifest(out / "quick.json")
    assert batch["points"] == reg["manifest"]["points"][:12]
    job = study.job_id(reg, batch)
    store = batch_run.STORE / job
    events = []
    for point in batch["points"]:
        name = point["name"]
        folder = out / "quick" / name
        (folder / "native").mkdir(parents=True)
        keys = dict(name=name, job=job, slot="gpu-130:2")
        command = batch_run.build_point_command(
            point, store / name, keys["slot"], python_exe=batch_run.submit.REMOTE_PYTHON
        )
        meta = dict(**keys, command=command, started=1, sha=reg["revision"], point_sha256=digest(point))
        exit_event = dict(
            **keys,
            path=str(store / name),
            rc=0,
            finished=2,
            timed_out=False,
            stalled=False,
            cached=False,
            elapsed_s=1,
            metadata_sha256=digest(meta),
        )
        study.write(folder / "metadata.json", meta)
        study.write(folder / "exit.json", exit_event)
        events.append(exit_event)
        model = models[name.split("-")[0]]
        _evidence(folder / "native", point["args"][1], model, (issue or {}).get(name, {}))
    count = len(events)
    summary = dict(
        job=job,
        sha=reg["revision"],
        name=batch["name"],
        store=str(store),
        replicate="",
        status="complete",
        results=events,
        planned=count,
        completed=count,
        succeeded=count,
        failed=[],
        pending=[],
        missing=[],
        invalid={},
        error=None,
    )
    study.write(out / "quick" / "summary.json", summary)
    return out, lock, out / "quick"


def test_complete_mirror_unlocks_exact_remainder_and_never_promotes(tmp_path, capsys):
    args = _prepare(tmp_path, {"release-kick": {"inverted_fraction": 0.1}, "c-kick": {"ee_dropped_last_query": 1}})
    out = args[0]
    assert not (out / "long.json").exists()
    stage.main(["gate", "--out", str(out), "--lock", args[1]])
    report = json.loads(capsys.readouterr().out)
    assert report["results"]["release-kick"]["failures"] == ["inverted_fraction"]
    assert report["proceed"] and report["promotion"] == "not_assessed"
    assert report == stage.gate(*args)
    full = batch_run.load_manifest(tmp_path / "full.json")
    long = batch_run.load_manifest(out / "long.json")
    assert long["points"] == full["points"][12:]
    assert report["long_job"] == study.job_id(experiment.read(out / "registration.json"), long)


def test_retain_failed_repeats_and_check_first_frame(tmp_path):
    args = _prepare(
        tmp_path,
        {"a-again": {"inverted_fraction": 0.001}, "a-beam": {"edge_max": 55}, "a-kick": {"vt_dropped_last_query": 1}},
    )
    report = stage.gate(*args)
    assert report["rejected"] == ["a-kick", "a-beam", "a-again"]
    assert report["long_job"] is None and not report["proceed"]
    assert not (args[0] / "long.json").exists()
    assert len(experiment.read(args[0] / "decision.json")["results"]) == 12


def test_only_failed_checkpoint_loses_long_scenes(tmp_path):
    args = _prepare(tmp_path, {"a-again": {"inverted_fraction": 0.001}}, candidate="s*-severe")
    report = stage.gate(*args)
    assert report["proceed"]
    assert report["eliminated"] == ["s1-b16-severe"]
    assert report["passed"] == ["s1-b8-severe"]
    long = batch_run.load_manifest(args[0] / "long.json")
    assert [p["name"] for p in long["points"]] == [
        "release-teapot",
        "b-teapot",
        "c-teapot",
        "release-short",
        "b-short",
        "c-short",
    ]


@pytest.mark.parametrize("change", ["lock", "manifest", "stale", "missing", "failed", "raw", "identity"])
def test_incomplete_or_mixed_evidence_never_unlocks(tmp_path, change):
    out, lock, quick = _prepare(tmp_path)
    folder = quick / "a-again"
    if change == "lock":
        lock = "f" * 64
    elif change == "manifest":
        path = out / "quick.json"
        path.write_text(path.read_text().replace("again", "again-2"))
    elif change == "stale":
        path = folder / "metadata.json"
        path.write_text(json.dumps({**experiment.read(path), "job": "b" * 64}))
    elif change == "missing":
        (folder / "exit.json").unlink()
    elif change == "failed":
        path = folder / "exit.json"
        path.write_text(json.dumps({**experiment.read(path), "rc": 1}))
    elif change == "raw":
        path = folder / "native/teapot-random.metrics.jsonl"
        path.write_text(path.read_text() + "\n")
    elif change == "identity":
        path = folder / "native/teapot-random.native.json"
        path.write_text(path.read_text().replace("a" * 64, "c" * 64))
    with pytest.raises((OSError, ValueError)):
        stage.gate(out, lock, quick)
    assert not (out / "long.json").exists()


def test_bad_plan_cannot_skip_candidate(tmp_path):
    _spec(tmp_path)
    with pytest.raises(ValueError, match="no checkpoint"):
        stage.plan(tmp_path / "full.json", tmp_path / "checkpoints.json", ["s*-typo"], "b" * 40, tmp_path / "p")
    path = tmp_path / "full.json"
    full = experiment.read(path)
    full["points"] = [p for p in full["points"] if p["name"] != "a-again"]
    path.write_text(json.dumps(full))
    with pytest.raises(ValueError, match="quick coverage"):
        stage.plan(path, tmp_path / "checkpoints.json", ["s*-severe"], "b" * 40, tmp_path / "p")


def test_missing_contact_counter_is_not_zero(tmp_path):
    args = _prepare(tmp_path)
    folder = args[2] / "a-kick/native"
    metrics, record = folder / "squishy-ball.metrics.jsonl", folder / "squishy-ball.native.json"
    rows = [json.loads(r) for r in metrics.read_text().splitlines()]
    for row in rows:
        del row["ee_dropped_last_query"]
    metrics.write_text("".join(json.dumps(r) + "\n" for r in rows))
    record.write_text(
        json.dumps(
            {**experiment.read(record), "metrics_sha256": protocol.sha(metrics), "maxima": protocol.native_maxima(rows)}
        )
    )
    with pytest.raises(ValueError, match="incomplete native telemetry"):
        stage.gate(*args)
    assert not (args[0] / "long.json").exists()


def test_new_plan_rejects_same_inputs_from_previous_batch(tmp_path, capsys):
    old = _prepare(tmp_path)
    out = tmp_path / "independent"
    stage.main(
        [
            "plan",
            str(tmp_path / "full.json"),
            "--checkpoints",
            str(tmp_path / "checkpoints.json"),
            "--candidate",
            "s1-b16-severe",
            "--revision",
            "a" * 40,
            "--out",
            str(out),
        ]
    )
    lock = capsys.readouterr().out.strip()
    assert lock != old[1]
    with pytest.raises(ValueError, match="mixed batch"):
        stage.gate(out, lock, old[2])
    assert not (out / "long.json").exists()
