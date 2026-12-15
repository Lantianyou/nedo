"""Exercise the live checkpoint observer without leasing GPUs or running a trainer."""

import fcntl
import hashlib
import json
import subprocess
import sys

import pytest
from scripts.research import watch_cold as wc

from test_official_lopt_evidence import _cold_records

REV = "a" * 40


def _training():
    return dict(
        name="train",
        points=[
            wc.experiment.point(
                "s1-control", "research.official_lopt.train", ["--steps", "40", "--save-every", "10"], 1200
            ),
            wc.experiment.point(
                "s1-large", "research.domain_study.train_domain", ["--steps=24", "--save-every=10"], 1200
            ),
        ],
    )


def test_mixed_budgets_and_point_selection_keep_batch_identity():
    reg = wc.register(_training(), REV, ["10", "20", "final"])
    assert [v["step"] for v in reg["targets"].values()] == [10, 20, 40, 10, 20, 24]
    subset = wc.register(_training(), REV, ["final", "24"], ["s1-large"])
    assert subset["training"]["job"] == reg["training"]["job"] == wc.study.job_id(reg, _training())
    assert len(subset["targets"]) == 1
    assert subset["targets"]["s1-large-k000024"]["path"].endswith("/s1-large/weights_000024.pt")
    assert wc.register(_training(), REV, ["final"], replicate="r2")["training"]["job"] != reg["training"]["job"]


@pytest.mark.parametrize("steps,names", [(["0"], None), (["11"], None), (["30"], None), (["final"], ["unknown"])])
def test_invalid_schedule(steps, names):
    with pytest.raises(ValueError):
        wc.register(_training(), REV, steps, names)


@pytest.mark.parametrize(
    "extra",
    [["--res=old.pt"], ["--step=9"], ["--steps=12"], ["--out", "{out}"], ["--resume=from.pt"], ["--save-every=0"]],
)
def test_refuse_ambiguous_training(extra):
    manifest = _training()
    manifest["points"][0]["args"] += extra
    with pytest.raises(ValueError):
        wc.register(manifest, REV, ["final"])


def _read_local(paths, wait=0):
    result = subprocess.check_output(
        [sys.executable, "-c", wc._READ_READY], input=json.dumps([paths, wait]), text=True, timeout=5
    )
    return wc.parse(result)


def test_numbered_file_not_latest_or_temporary(tmp_path):
    paths = {"x": str(tmp_path / "weights_000010.pt")}
    (tmp_path / "weights_latest.pt").write_bytes(b"unrelated")
    (tmp_path / "weights_000010.pt.tmp").write_bytes(b"raw")
    assert _read_local(paths) == {}
    (tmp_path / "weights_000010.pt.tmp").rename(paths["x"])
    assert _read_local(paths)["x"] == dict(meta=None, exit=None, sha256=hashlib.sha256(b"raw").hexdigest())
    (tmp_path / "exit.json").write_text("{}")
    assert _read_local({"missing": str(tmp_path / "absent.pt")})["missing"]["sha256"] is None


def test_wait_only_blocks_on_an_existing_exclusive_lease(tmp_path):
    lock = tmp_path / "lease"
    cmd = [sys.executable, "-c", wc._WAIT_RELEASE, "0.05", str(lock)]
    assert subprocess.run(cmd, timeout=5).returncode == 3
    assert not lock.exists()
    with lock.open("a") as writer:
        fcntl.flock(writer, fcntl.LOCK_EX)
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as child:
            assert child.wait(timeout=5) == 1
    assert subprocess.run(cmd, timeout=5).returncode == 3


def _attempt(job, p):
    folder = wc.batch_run.STORE / job / p["name"]
    common = dict(job=job, name=p["name"], slot="gpu-131:1")
    cmd = wc.batch_run.build_point_command(p, folder, common["slot"], python_exe=wc.batch_run.submit.REMOTE_PYTHON)
    meta = dict(**common, sha=REV, started=1, command=cmd, point_sha256=wc.digest(p))
    event = dict(
        **common,
        path=str(folder),
        rc=0,
        timed_out=False,
        stalled=False,
        cached=False,
        finished=2,
        elapsed_s=1,
        metadata_sha256=wc.digest(meta),
    )
    return meta, event


def _source(reg, key, done=False):
    t = reg["targets"][key]
    p = next(p for p in reg["training"]["points"] if p["name"] == t["name"])
    meta, event = _attempt(reg["training"]["job"], p)
    return dict(meta=json.dumps(meta), exit=json.dumps(event) if done else None, sha256="e" * 64)


def test_exit_does_not_change_identity_and_failed_jobs_are_rejected():
    reg = wc.register(_training(), REV, ["10"])
    key = next(iter(reg["targets"]))
    launched = _source(reg, key)
    done = _source(reg, key, True)
    assert wc.cold_manifest(reg, {key: launched}) == wc.cold_manifest(reg, {key: done})
    failed = dict(done, exit=json.dumps({**json.loads(done["exit"]), "rc": 1}))
    for wrong in (
        failed,
        dict(done, sha256=None),
        dict(launched, meta=None),
        dict(launched, meta=launched["meta"].replace(REV, "c" * 40)),
    ):
        with pytest.raises(ValueError):
            wc.cold_manifest(reg, {key: wrong})


def _mirror(reg, manifest, root):
    job = wc.study.job_id(reg, manifest)
    events = []
    for p in manifest["points"]:
        key = p["name"]
        target = reg["targets"][key]
        t = root / key
        (t / "cold").mkdir(parents=True)
        meta, event = _attempt(job, p)
        events.append(event)
        wc.study.write(t / "metadata.json", meta)
        wc.study.write(t / "exit.json", event)
        for name, row in _cold_records(t / "cold").items():
            row["model"].update(
                weights=target["path"],
                weights_kind="ema",
                step=target["step"],
                state_key="ema_state_dict",
                checkpoint_sha256="e" * 64,
            )
            (t / "cold" / f"{name}.cold.json").write_text(json.dumps(row))
    wc.study.write(
        root / "summary.json",
        dict(
            job=job,
            name=manifest["name"],
            sha=REV,
            pending=[],
            failed=[],
            error=None,
            planned=len(events),
            completed=len(events),
            succeeded=len(events),
            results=events,
            status="complete",
        ),
    )


def test_resume_before_next_checkpoint_and_full_offline_replay(tmp_path, monkeypatch):
    reg = wc.register(_training(), REV, ["10", "final"], ["s1-large"])
    wc.study.write(tmp_path / "plan.json", reg)
    lock = wc.digest(reg)
    jobs = []

    def one_event(paths, wait):
        key = next(iter(paths))
        return {key: _source(reg, key)}

    def dispatch(path, **kwargs):
        assert kwargs["ref"] == REV and not kwargs["sync"] and kwargs["pool"] == "eval"
        manifest = wc.batch_run.load_manifest(path)
        jobs.append(manifest["name"])
        if len(jobs) == 1:
            return dict(status="pending", missing=["a"], failed=[])
        _mirror(reg, manifest, kwargs["collect_dir"])
        return dict(status="complete")

    monkeypatch.setattr(wc, "ready", one_event)
    monkeypatch.setattr(wc.batch_run, "dispatch", dispatch)
    with pytest.raises(ValueError, match="lock"):
        wc.execute(tmp_path, "wrong")
    with pytest.raises(wc.experiment.Pending):
        wc.execute(tmp_path, lock, wait=0)
    with pytest.raises(wc.experiment.Pending):
        wc.execute(tmp_path, lock, audit=True)
    results = wc.execute(tmp_path, lock)
    assert len(jobs) == 3 and jobs[0] == jobs[1] != jobs[2]
    assert results["diagnostic_only"] and set(results["results"]) == set(reg["targets"])
    assert all(x["groups"]["all"]["frames"] == 8 * len(wc.COLD_SCENES) for x in results["results"].values())
    assert wc.execute(tmp_path, lock, audit=True) == wc.execute(tmp_path, lock) == results
    assert len(jobs) == 3
    record = next(tmp_path.rglob("*.cold.json"))
    data = wc.experiment.read(record)
    data["model"]["checkpoint_sha256"] = "a" * 64
    record.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="checkpoint"):
        wc.execute(tmp_path, lock, audit=True)


def test_lease_release_resumes_same_manifest(tmp_path, monkeypatch):
    calls = []

    def dispatch(path, **kwargs):
        calls.append(path)
        if len(calls) == 2:
            kwargs["collect_dir"].mkdir()
        return dict(status="pending", missing=["one"], failed=[])

    monkeypatch.setattr(wc.batch_run, "dispatch", dispatch)
    monkeypatch.setattr(wc, "wait_for_release", lambda seconds, pool, budget: len(calls) == 1)
    wc._dispatch(tmp_path / "cold.json", REV, tmp_path / "mirror", 2, None, 60)
    assert calls == [tmp_path / "cold.json"] * 2


def test_already_launched_wave_waits_for_exits_instead_of_redispatching(tmp_path, monkeypatch):
    calls = []

    def dispatch(path, **kwargs):
        calls.append(kwargs)
        if kwargs.get("reconcile"):
            kwargs["collect_dir"].mkdir()
        return dict(status="pending", missing=[], failed=[])

    monkeypatch.setattr(wc.batch_run, "dispatch", dispatch)
    wc._dispatch(tmp_path / "cold.json", REV, tmp_path / "mirror", 2, None, 60)
    first, second = calls
    assert first["pool"] == "eval"
    assert second["reconcile"] and 0 < second["wait_exit"] <= 60


def test_cli_refuses_unexpected_job_before_writing_plan(tmp_path, monkeypatch):
    manifest = tmp_path / "training.json"
    wc.study.write(manifest, _training())
    out = tmp_path / "watch"
    monkeypatch.setattr(
        sys, "argv", ["watch_cold", "plan", str(manifest), "--out", str(out), "--revision", REV, "--job", "other"]
    )
    with pytest.raises(SystemExit) as exc:
        wc.main()
    assert exc.value.code == 2 and not out.exists()


def test_other_eval_host_wakes_waiter_and_cancels_first_listener(monkeypatch):
    popen = subprocess.Popen
    hosts = []

    def local_listener(cmd, **kw):
        hosts.append(cmd[-2])
        # The first host keeps a busy lease. Time out the test if the second
        # release cannot cancel it by closing the input pipe.
        if len(hosts) == 1:
            code = "import signal, sys; signal.alarm(3); sys.stdin.read(); sys.exit(2)"
        else:
            code = "pass"
        return popen([sys.executable, "-c", code], **kw)

    monkeypatch.setattr(wc.subprocess, "Popen", local_listener)
    assert wc.wait_for_release(30, "eval", 2)
    assert hosts == sorted({s.split(":")[0] for s in wc.batch_run.submit.DEFAULT_EVAL_SLOTS})


@pytest.mark.parametrize("pool", ["eval", "ddp", "auto"])
def test_explicit_pool_preserves_batch_identity_and_lease_policy(tmp_path, monkeypatch, pool):
    def dispatch(path, **kwargs):
        assert kwargs["pool"] == pool and kwargs["max_gpus"] == 12
        assert kwargs["ref"] == REV and kwargs["refill_on_completion"]
        assert "replicate" not in kwargs and "name_override" not in kwargs
        kwargs["collect_dir"].mkdir()
        return dict(status="complete")

    monkeypatch.setattr(wc.batch_run, "dispatch", dispatch)
    wc._dispatch(tmp_path / "batch.json", REV, tmp_path / "mirror", 12, None, 30, pool)
