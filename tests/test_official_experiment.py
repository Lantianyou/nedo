"""The author of a report must not be able to select a different experiment after training."""

from copy import deepcopy

import pytest
from research.official_lopt import experiment as ex
from research.official_lopt import recipe
from scripts.research.official_training_replay import resume_comparison

ENV = dict(cuda="12.6", torch="t", warp="w", numpy="n")


def spec(**changes):
    return {**ex.read(recipe.HERE / "pilot.json"), **changes}


def plan(**changes):
    return ex.register(spec(**changes), "f" * 40, "1" * 32)


@pytest.mark.parametrize(
    "bad",
    [
        dict(steps=True),
        dict(seeds=[]),
        dict(seeds=[317, 317]),
        dict(seeds=[True]),
        dict(evaluation="best"),
        dict(candidate=dict(arch="equiv_v5", post_rms=False)),
        dict(candidate=dict(arch="official", post_rms=True)),
        dict(candidate=dict(arch="equiv_v4", post_rms=True)),
        dict(kind="latest"),
        dict(resume="some.pt"),
    ],
)
def test_plan_rejects_ambiguous_pairs(bad):
    with pytest.raises(ValueError):
        plan(**bad)


def test_locked_pair_and_followups(tmp_path):
    reg = plan(seeds=[41, 42], evaluation="suite")
    manifest = ex.manifest(reg)
    path = tmp_path / "batch.json"
    ex.study.write(path, manifest)
    assert ex.batch_run.load_manifest(path) == manifest
    a, b, c, d = manifest["points"]
    assert b["args"] == [*a["args"][:-2], "--post-rms", *a["args"][-2:]]
    assert a["name"] == "s41-baseline" and d["name"] == "s42-candidate"
    assert c["args"] == ["42" if v == "41" else v for v in a["args"]]
    job = ex.study.job_id(reg, manifest)
    different = plan(seeds=[41, 42], evaluation="suite", kind="online")
    assert ex.study.job_id(different, ex.manifest(different)) != job
    trained = {name: dict(weights_sha256=ex.digest(name), path=f"/{name}.pt") for name, _, _ in ex.arms(reg)}
    runs = dict(ex.evaluations(reg, trained))
    assert len(runs) == 4
    assert len({r["nonce"] for r in runs.values()}) == 4
    for name, r in runs.items():
        assert len(ex.study.manifest(r)["points"]) == 45
        assert r["checkpoint"] == trained[name]["weights_sha256"]
        assert r["kind"] == "ema" and r["step"] == reg["spec"]["steps"]
    assert list(ex.evaluations(plan(), trained)) == []


def test_pilot_and_disagreement_never_promote():
    reg = plan()
    data = {name: dict(review_reasons=[], runtime=ENV) for name, _, _ in ex.arms(reg)}
    probes = {name: dict(runtime=ENV, response={"zero": dict(first_edge_limit=None)}) for name in data}
    exposure = {"317": dict(same_exposure=True)}
    report = ex.verdict(reg, data, exposure, probes, {})
    assert report["verdict"] == "diagnostic_only"
    assert report["promotion"] == report["architecture_effect"] == "not_assessed"
    exposure["317"]["same_exposure"] = False
    r = ex.verdict(reg, data, exposure, probes, {})
    assert r["verdict"] == "review_required" and "different realized inputs" in r["warnings"][0]
    exposure["317"]["same_exposure"] = True
    probes["s317-baseline"]["response"]["zero"]["first_edge_limit"] = 3
    data["s317-candidate"]["review_reasons"] = ["bad_edges"]
    assert len(ex.verdict(reg, data, exposure, probes, {})["warnings"]) == 2


def test_recipe_validates_resolved_config_optimizer_and_sampler():
    arm = spec()["baseline"]
    cfg = recipe.config(317, 500000)
    assert cfg["train"]["horizon_unlock_steps"] == 5000 and cfg["train"]["contact_ramp_steps"] == 100000
    meta = dict(
        **recipe.provenance(arm),
        schema=recipe.SCHEMA,
        seed=317,
        step=0,
        total_steps=500000,
        start_resets=0,
        resume_sha256=None,
        config=cfg,
        curriculum="official",
        arch=arm["arch"],
        model_config=recipe.model(arm),
        optimizer_parameters=recipe.RECIPE["optimizer_parameters"]["equiv"],
        batch_size=8,
        pool_size=12,
        ema_decay=0.998,
        log_every=500,
        save_every=10000,
        gpu_name="NVIDIA GeForce RTX 4090",
    )
    recipe.check_meta(meta, arm, 317, 500000)
    for field, value in (
        ("seed", 1),
        ("sampling", "official"),
        ("step", 1),
        ("data_sha256", "f" * 64),
        ("config", recipe.config(317, 10000)),
        ("optimizer_parameters", {}),
    ):
        with pytest.raises(ValueError, match=field):
            recipe.check_meta({**meta, field: value}, arm, 317, 500000)


def test_reconcile_does_not_dispatch_new_stage_or_adopt_modified_plan(tmp_path, monkeypatch):
    def reject(*args, **kwargs):
        pytest.fail("unexpected dispatch")

    monkeypatch.setattr(ex.batch_run, "dispatch", reject)
    reg = plan()
    batch = ex.manifest(reg)
    with pytest.raises(ex.Pending):
        ex.stage(tmp_path, reg, "training", batch, "reconcile", 0)
    changed = deepcopy(batch)
    changed["points"].pop()
    ex.study.write(tmp_path / "training.json", changed)
    with pytest.raises(ValueError, match="manifest"):
        ex.stage(tmp_path, reg, "training", batch, "run", 0)
    ex.study.write(tmp_path / "registration.json", reg)
    with pytest.raises(ValueError, match="registration"):
        ex.execute(tmp_path, "wrong", "run")


def test_after_reset_resume_detects_a_transient_error():
    def row(i):
        return dict(
            step=i,
            selected=[0],
            weights="w",
            exposure="e",
            mass="m",
            candidate="c",
            accepted=[0],
            losses="l",
            gradients="g",
            updated="z",
            resets=[0] if i == 2 else [],
        )

    all_rows = dict(info={}, trace=[row(i) for i in range(1, 5)], final="z", state={"ema": "a", "rng": "b"})
    resumed = dict(all_rows, trace=[row(3), row(4)], start_resets=1)
    assert resume_comparison(all_rows, resumed, 4, 2)["first_difference"] is None
    resumed["trace"][0]["gradients"] = "other"
    assert resume_comparison(all_rows, resumed, 4, 2)["first_difference"] == dict(step=3, field="gradients")
    resumed["start_resets"] = 0
    with pytest.raises(ValueError, match="reset"):
        resume_comparison(all_rows, resumed, 4, 2)


def test_batch_requires_each_original_attempt_and_unmodified_argv(tmp_path):
    reg = plan()
    batch = ex.manifest(reg)
    job = ex.study.job_id(reg, batch)
    store = ex.batch_run.STORE / job
    events = []
    for point in batch["points"]:
        name = point["name"]
        slot = "server:0"
        command = ex.batch_run.build_point_command(
            point, store / name, slot, python_exe=ex.batch_run.submit.REMOTE_PYTHON
        )
        start = dict(
            job=job,
            name=name,
            sha=reg["revision"],
            slot=slot,
            command=command,
            started=1,
            point_sha256=ex.digest(point),
        )
        end = dict(
            name=name,
            job=job,
            slot=slot,
            path=str(store / name),
            rc=0,
            finished=2,
            timed_out=False,
            elapsed_s=1,
            cached=False,
            metadata_sha256=ex.digest(start),
        )
        (tmp_path / name).mkdir()
        ex.study.write(tmp_path / name / "metadata.json", start)
        ex.study.write(tmp_path / name / "exit.json", end)
        events.append(end)
    ex.study.write(
        tmp_path / "summary.json",
        dict(
            job=job,
            name=batch["name"],
            sha=reg["revision"],
            status="complete",
            pending=[],
            failed=[],
            error=None,
            completed=2,
            succeeded=2,
            planned=2,
            results=events,
        ),
    )
    assert ex.check_batch(tmp_path, reg, batch) == store
    path = tmp_path / "s317-baseline" / "metadata.json"
    path.write_text(path.read_text().replace("split-v1", "official"))
    with pytest.raises(ValueError, match="command"):
        ex.check_batch(tmp_path, reg, batch)


def test_full_suite_does_not_hide_a_failed_arm():
    reg = plan(evaluation="suite")
    trained = {name: dict(runtime=ENV, review_reasons=[], identity={"arm": name}) for name, _, _ in ex.arms(reg)}
    probes = {name: dict(runtime=ENV, response={"zero": dict(first_edge_limit=None)}) for name in trained}
    studies = {
        name: dict(verdict="eligible_for_review", identity=dict(runtime=ENV, models=dict(candidate=t["identity"])))
        for name, t in trained.items()
    }
    exposure = {"317": {"same_exposure": True}}
    studies["s317-baseline"]["verdict"] = "unsafe"
    assert ex.verdict(reg, trained, exposure, probes, studies)["verdict"] == "review_required"
    studies["s317-baseline"] = studies["s317-candidate"]
    with pytest.raises(ValueError, match="mismatched"):
        ex.verdict(reg, trained, exposure, probes, studies)


@pytest.mark.cuda
@pytest.mark.slow
def test_research_training_after_reset_matches_uninterrupted(tmp_path):
    import subprocess
    import sys

    from research.official_lopt.protocol import ROOT

    if not ROOT.is_dir():
        pytest.skip("pinned official assets are provisioned on the cluster")
    out = tmp_path / "replay"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.research.official_training_replay",
            "--research-arch",
            "equiv_v5",
            "--steps",
            "44",
            "--resume-after",
            "40",
            "--out",
            str(out),
        ],
        check=True,
        timeout=600,
    )
    r = ex.read(out / "comparison.json")
    assert r["first_difference"] is None
    assert r["resume"]["resets_before_cut"] > 0
    assert r["resume"]["first_difference"] is None and r["resume"]["final_weights_match"]


def test_controlled_requires_recording_before_both_arms(tmp_path):
    reg = plan(mode="controlled")
    with pytest.raises(ValueError, match="audited recording"):
        ex.manifest(reg)
    record = ex.recordings(reg)
    assert [point["name"] for point in record["points"]] == ["s317"]
    stream = {"path": "/data/s317", "stream_manifest_sha256": "1" * 64}
    train = ex.manifest(reg, streams={"317": stream})
    for i, batch in enumerate((record, train)):
        path = tmp_path / f"{i}.json"
        ex.study.write(path, batch)
        assert ex.batch_run.load_manifest(path) == batch
    for point in train["points"]:
        assert point["args"][:5] == ["train", "--stream", stream["path"], "--registered-stream", "1" * 64]
        assert "--sampling" not in point["args"]
    for opts in (dict(steps=513), dict(evaluation="suite")):
        with pytest.raises(ValueError):
            plan(mode="controlled", **opts)


def test_registration_requires_first_incident_evidence(tmp_path):
    ex.study.write(tmp_path / "summary.json", {"first_incident_capture": None})
    assert ex.incident_evidence(tmp_path, None, dict(review_reasons=[]), collect=False) is None
    with pytest.raises(ValueError, match="missing"):
        ex.incident_evidence(tmp_path, None, dict(review_reasons=["bad_edges"]), collect=False)
    (tmp_path / "first_incident").mkdir()
    with pytest.raises(ValueError, match="unexplained"):
        ex.incident_evidence(tmp_path, None, dict(review_reasons=[]), collect=False)


@pytest.mark.parametrize(
    "arch",
    [
        "equiv_v5",
        "equiv_v5_plain",
        "equiv_v5_gated",
        "equiv_v5_feedback",
        "equiv_v5_feedback_response_zero",
        "equiv_v5_feedback_response",
        "equiv_v5_feedback_response_level_zero",
        "equiv_v5_feedback_response_level",
        "equiv_v5_feedback_response_level_slow_gain",
        "equiv_v5_feedback_response_level_adaptive_gain",
        "equiv_v5_feedback_response_level_neutral_slow_gain",
        "equiv_v5_feedback_response_level_neutral_adaptive_gain",
    ],
)
def test_registered_optimizer_groups_match_training(arch):
    from types import SimpleNamespace

    from research.official_lopt import acceptance, controlled
    from research.official_lopt.models import build_model
    from research.official_lopt.train import _build_optimizers

    arm = dict(arch=arch, post_rms=True)
    expected_cfg = recipe.model(arm)
    net = build_model(arch, **expected_cfg)
    assert acceptance.ENGINES[arch] == type(net).__name__
    ctrl_kwargs = {k: v for k, v in expected_cfg.items() if k not in ("initial_scale", "two_hop")}
    assert controlled.build_model_config(arch, no_two_hop=not expected_cfg["two_hop"], **ctrl_kwargs) == expected_cfg
    opts = _build_optimizers(net, SimpleNamespace(optimizer="muon", weight_decay=1e-6), 1e-4)
    names = {id(p): name for name, p in net.named_parameters()}
    actual = {
        kind: [names[id(p)] for group in opt.param_groups for p in group["params"]]
        for kind, opt in opts.items()
    }
    assert actual == recipe.optimizer_parameters(arch)
    assert ("log_gain" in actual["adamw"]) == (
        arch
        in (
            "equiv_v5_gated",
            "equiv_v5_feedback",
            "equiv_v5_feedback_response_zero",
            "equiv_v5_feedback_response",
            "equiv_v5_feedback_response_level_zero",
            "equiv_v5_feedback_response_level",
            "equiv_v5_feedback_response_level_slow_gain",
            "equiv_v5_feedback_response_level_adaptive_gain",
            "equiv_v5_feedback_response_level_neutral_slow_gain",
            "equiv_v5_feedback_response_level_neutral_adaptive_gain",
        )
    )
