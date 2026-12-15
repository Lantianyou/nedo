"""CPU unit tests for scripts/cluster/batch_run.py dynamic GPU work-stealing dispatcher."""

from __future__ import annotations

import importlib.util
import json
import shlex
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

CLUSTER_DIR = Path(__file__).resolve().parents[1] / "scripts" / "cluster"
if str(CLUSTER_DIR) not in sys.path:
    sys.path.insert(0, str(CLUSTER_DIR))

_SPEC = importlib.util.spec_from_file_location("nedo_cluster_batch_run", CLUSTER_DIR / "batch_run.py")
assert _SPEC and _SPEC.loader
batch_run = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(batch_run)


def test_load_manifest_supports_list_and_object_defaults(tmp_path: Path) -> None:
    list_path = tmp_path / "list_run.json"
    list_path.write_text(
        json.dumps(
            [
                {"name": "p1", "script": "research/demo.py", "args": ["--seed", "1"]},
                {"name": "p2", "module": "nedo.train", "args": ["--steps", "10"]},
            ]
        ),
        encoding="utf-8",
    )
    loaded = batch_run.load_manifest(list_path)
    assert loaded["name"] == "list_run"
    assert [p["name"] for p in loaded["points"]] == ["p1", "p2"]
    assert loaded["points"][0]["script"] == "research/demo.py"
    assert loaded["points"][1]["module"] == "nedo.train"

    obj_path = tmp_path / "obj_run.json"
    obj_path.write_text(
        json.dumps(
            {
                "name": "mslopt_wave",
                "script": "research/mslopt/batched.py",
                "common_args": ["--inputs", "/data/shared/assets/tiny_nedo_ref"],
                "env": {"FOO": "bar"},
                "timeout": 120,
                "points": [
                    {"name": "a0", "args": ["--variant", "a0"]},
                    {"name": "a1", "args": ["--variant", "a1"], "timeout": 300, "env": {"BAZ": "1"}},
                ],
            }
        ),
        encoding="utf-8",
    )
    loaded_obj = batch_run.load_manifest(obj_path)
    assert loaded_obj["name"] == "mslopt_wave"
    assert loaded_obj["points"][0]["args"] == ["--inputs", "/data/shared/assets/tiny_nedo_ref", "--variant", "a0"]
    assert loaded_obj["points"][1]["timeout"] == 300
    assert loaded_obj["points"][1]["env"] == {"FOO": "bar", "BAZ": "1"}


@pytest.mark.parametrize(
    "payload",
    [
        [],
        [{"name": "bad", "script": "../escape.py"}],
        [{"name": "bad", "script": "/abs/path.py"}],
        [{"name": "bad", "script": "a.py", "module": "nedo.train"}],
        [{"name": "bad", "script": "a.py", "env": {"CUDA_VISIBLE_DEVICES": "0"}}],
        [{"name": "dup", "script": "a.py"}, {"name": "dup", "script": "a.py"}],
    ],
)
def test_load_manifest_rejects_invalid_inputs(tmp_path: Path, payload: Any) -> None:
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        batch_run.load_manifest(p)


def test_build_point_command_placeholders_and_out_flag(tmp_path: Path) -> None:
    out = tmp_path / "pt1"
    pt_auto = {
        "name": "pt1",
        "script": "research/x.py",
        "module": None,
        "args": ["--seed", "7"],
        "out_flag": "--out",
    }
    cmd = batch_run.build_point_command(pt_auto, out, "gpu-130:2", python_exe="/usr/bin/py")
    assert cmd == ["/usr/bin/py", "-u", "research/x.py", "--seed", "7", "--out", str(out)]

    pt_placeholder = {
        "name": "pt1",
        "script": None,
        "module": "nedo.demo",
        "args": ["--output-dir={out}", "--tag", "{name}@{slot}"],
        "out_flag": "--out",
    }
    cmd2 = batch_run.build_point_command(pt_placeholder, out, "gpu-131:4", python_exe="/usr/bin/py")
    assert cmd2 == ["/usr/bin/py", "-u", "-m", "nedo.demo", f"--output-dir={out}", "--tag", "pt1@gpu-131:4"]

    pt_no_out = {
        "name": "pt1",
        "script": "research/x.py",
        "module": None,
        "args": ["--flag"],
        "out_flag": None,
    }
    cmd3 = batch_run.build_point_command(pt_no_out, out, "gpu-133:1", python_exe="/usr/bin/py")
    assert cmd3 == ["/usr/bin/py", "-u", "research/x.py", "--flag"]


@pytest.fixture
def local_records(tmp_path, monkeypatch):
    """Execute the actual remote snapshot reader against a temporary filesystem."""
    run = subprocess.run

    def simulate_remote(command, **kwargs):
        assert command[0] == "ssh"
        _, flag, script, base = shlex.split(command[-1])
        assert Path(base).is_relative_to(tmp_path)
        return run([sys.executable, flag, script, base], **kwargs)

    monkeypatch.setattr(batch_run, "_is_worktree_dirty", lambda repo_root=None: False)
    monkeypatch.setattr(batch_run.subprocess, "run", simulate_remote)
    monkeypatch.setattr(
        batch_run.subprocess, "check_output", lambda cmd, **kw: "b" * 40 if cmd[0] == "git" else "/checkout"
    )
    monkeypatch.setattr(batch_run.submit, "kick_queue", lambda: None)
    monkeypatch.setattr(batch_run.sweep, "free_slots", lambda spec, count: [("scout0", "1")])
    monkeypatch.setattr(batch_run, "_write_remote_summary", lambda *a: None)
    return tmp_path / "store"


def write_attempt(out, point, sha, *, slot="gpu-130:4", rc=0):
    out.mkdir(parents=True, exist_ok=False)
    common = dict(job=out.parent.name, name=point["name"], slot=slot)
    command = batch_run.build_point_command(point, out, slot, python_exe=batch_run.submit.REMOTE_PYTHON)
    meta = dict(**common, sha=sha, command=command, started=100)
    (out / "metadata.json").write_text(json.dumps(meta))
    event = dict(**common, path=str(out), rc=rc, timed_out=rc == 124, elapsed_s=10, finished=110, cached=False)
    if rc is not None:
        (out / "exit.json").write_text(json.dumps(event))
    return event


def write_worker(req, slot, rc=0):
    plan = req["plan"]
    point = plan["points"][req["index"]]
    return write_attempt(Path(req["store"]) / plan["job"] / point["name"], point, plan["sha"], slot=slot, rc=rc)


def test_dispatch_work_steals_more_points_than_free_slots_and_handles_busy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, local_records
) -> None:
    manifest = tmp_path / "wave.json"
    manifest.write_text(
        json.dumps(
            {
                "name": "wave5",
                "script": "research/demo.py",
                "points": [{"name": f"p{i}", "args": ["--id", str(i)]} for i in range(5)],
            }
        ),
        encoding="utf-8",
    )

    fake_sha = "a" * 40
    monkeypatch.setattr(batch_run, "_is_worktree_dirty", lambda repo_root=None: False)
    monkeypatch.setattr(
        batch_run.subprocess,
        "check_output",
        lambda cmd, **kw: fake_sha if cmd[0] == "git" else f"/data/shared/checkouts/{fake_sha[:10]}\n",
    )
    # Only 2 slots free for 5 points (plus 1 slot that immediately turns busy)
    monkeypatch.setattr(
        batch_run.sweep,
        "free_slots",
        lambda spec, count: [("scout0", "1"), ("scout0", "2"), ("scout1", "1")],
    )
    saved_summaries: list[dict[str, Any]] = []
    monkeypatch.setattr(batch_run, "_write_remote_summary", lambda job_dir, rep: saved_summaries.append(rep))
    board_events: list[tuple[str, Any]] = []
    monkeypatch.setattr(
        batch_run.board,
        "register",
        lambda job, name, parent, prefix="batch": board_events.append(("register", prefix)) or "msg_batch_1",
    )
    monkeypatch.setattr(
        batch_run.board,
        "finish",
        lambda job, outcome, evidence, **kw: board_events.append(("finish", outcome)) or {},
    )
    kicked = []
    monkeypatch.setattr(batch_run.submit, "kick_queue", lambda: kicked.append(True))

    lock = threading.Lock()
    executed: list[tuple[str, str]] = []

    def fake_worker(host: str, checkout: str, req: dict[str, Any], timeout_s: int) -> dict[str, Any]:
        pt_name = req["plan"]["points"][req["index"]]["name"]
        slot = f"{host}:{req['dev']}"
        if req["lane"] == "scout1" and req["dev"] == "1":
            return {"busy": True, "name": pt_name, "slot": slot}
        time.sleep(0.01)
        with lock:
            executed.append((pt_name, slot))
        return write_worker(req, slot)

    monkeypatch.setattr(batch_run, "_run_remote_worker", fake_worker)

    report = batch_run.dispatch(manifest, store=local_records, max_gpus=22, task_parent="msg_parent_1")
    assert report["status"] == "complete"
    assert report["planned"] == 5
    assert report["succeeded"] == 5
    assert report["failed"] == []
    assert report["pending"] == []
    assert sorted(name for name, _ in executed) == ["p0", "p1", "p2", "p3", "p4"]
    assert all(slot != "gpu-133:1" for _, slot in executed)
    assert len(saved_summaries) == 1
    assert board_events == [("register", "batch"), ("finish", "complete")]
    assert kicked == [True]


def test_refill_grows_during_active_dispatch_without_delaying_slot_reuse(tmp_path, monkeypatch, local_records):
    manifest = tmp_path / "refill.json"
    manifest.write_text(json.dumps([dict(name=f"p{i}", module="demo") for i in range(5)]))
    plan = batch_run.dispatch(manifest, dry_run=True, store=local_records)
    root = Path(plan["store"])
    write_attempt(root / "p0", batch_run.load_manifest(manifest)["points"][0], plan["sha"])
    reused = threading.Event()
    joined = threading.Event()
    searches = []

    def discover(spec, count):
        searches.append((spec["pool"], count))
        if len(searches) == 1:
            return [("scout0", "1")]
        # The original slot must start another point before discovery finishes.
        assert reused.wait(3)
        return [("scout0", "1"), ("scout0", "2"), ("scout0", "2"), ("scout1", "1")]

    def run(host, checkout, req, timeout):
        if req["index"] == 2:
            reused.set()
            assert joined.wait(3)
        if req["dev"] == "2":
            joined.set()
        return write_worker(req, f"{host}:{req['dev']}")

    monkeypatch.setattr(batch_run.sweep, "free_slots", discover)
    monkeypatch.setattr(batch_run, "_run_remote_worker", run)
    report = batch_run.dispatch(
        manifest, store=local_records, max_gpus=2, pool="eval", refill_on_completion=True, no_board=True
    )
    assert report["job"] == plan["job"] and report["reused"] == ["p0"]
    assert report["status"] == "complete" and not report["transport_errors"] and not report["dispatch_error"]
    assert [r["slot"] for r in report["results"][1:4]] == ["gpu-131:1", "gpu-131:1", "gpu-131:2"]
    assert {r["slot"] for r in report["results"][1:]} == {"gpu-131:1", "gpu-131:2"}
    assert searches == [("eval", 2), ("eval", 1)]


@pytest.mark.parametrize(
    "enabled,points,mode,expected_searches",
    [
        (False, 8, "empty", 1),
        (True, 2, "empty", 1),
        (True, 8, "error", 2),
        (True, 8, "empty", 2),
        (True, 8, "fail_fast", 1),
        (True, 8, "busy", 1),
    ],
)
def test_refill_only_discovers_on_demand(tmp_path, local_records, monkeypatch, enabled, points, mode, expected_searches):
    manifest = tmp_path / "wave.json"
    manifest.write_text(json.dumps([dict(name=f"p{i}", module="demo") for i in range(points)]))
    searches = []

    def discover(spec, count):
        searches.append(count)
        if len(searches) == 1:
            return [("scout0", "1")]
        if mode == "error":
            raise OSError("unreachable host")
        return []

    def run(host, checkout, req, timeout):
        if mode == "busy":
            return {"busy": True}
        return write_worker(req, f"{host}:{req['dev']}", rc=int(mode == "fail_fast"))

    monkeypatch.setattr(batch_run.sweep, "free_slots", discover)
    monkeypatch.setattr(batch_run, "_run_remote_worker", run)
    report = batch_run.dispatch(
        manifest, store=local_records, refill_on_completion=enabled, fail_fast=mode == "fail_fast", no_board=True
    )
    assert len(searches) == expected_searches and not report["dispatch_error"]
    assert report["completed"] == {"busy": 0, "fail_fast": 1}.get(mode, points)


def test_refill_preserves_disconnected_slot_and_requeues_raced_work(tmp_path, local_records, monkeypatch):
    manifest = tmp_path / "races.json"
    manifest.write_text(json.dumps([dict(name=f"p{i}", module="demo") for i in range(6)]))
    raced = threading.Event()
    searches = []

    def discover(spec, count):
        searches.append(count)
        original = [("scout0", "1"), ("scout0", "2")]
        return original if len(searches) == 1 else [*original, ("scout0", "6"), ("scout1", "1")]

    def run(host, checkout, req, timeout):
        slot = f"{host}:{req['dev']}"
        if req["index"] == 0:
            write_worker(req, slot, rc=None)
            raise subprocess.TimeoutExpired("ssh", 10)
        if req["index"] == 2:
            assert raced.wait(3)
        if req["dev"] == "6":
            raced.set()
            return {"busy": True}
        return write_worker(req, slot)

    monkeypatch.setattr(batch_run.sweep, "free_slots", discover)
    monkeypatch.setattr(batch_run, "_run_remote_worker", run)
    report = batch_run.dispatch(manifest, max_gpus=3, store=local_records, refill_on_completion=True, no_board=True)
    assert report["pending"] == ["p0"] and not report["missing"] and not report["dispatch_error"]
    assert list(report["transport_errors"]) == ["p0"] and report["succeeded"] == 5
    assert {r["slot"] for r in report["results"]} == {"gpu-131:2"}
    assert searches == [3, 1]


@pytest.mark.parametrize("old_exit", [True, False])
def test_refill_reserves_prior_attempt_until_verified_exit(tmp_path, local_records, monkeypatch, old_exit):
    manifest = tmp_path / "resume.json"
    manifest.write_text(json.dumps([dict(name=f"p{i}", module="demo") for i in range(4)]))
    options = dict(store=local_records, no_board=True, refill_on_completion=True)
    plan = batch_run.dispatch(manifest, dry_run=True, **options)
    old = Path(plan["store"]) / "p0"
    point = batch_run.load_manifest(manifest)["points"][0]
    event = write_attempt(old, point, plan["sha"], slot="gpu-131:2", rc=None)
    monkeypatch.setattr(batch_run.sweep, "free_slots", never)
    assert batch_run.dispatch(manifest, max_gpus=1, **options)["missing"] == ["p1", "p2", "p3"]
    searches = []
    joined = threading.Event()

    def discover(spec, count):
        searches.append(count)
        return [("scout0", "1"), ("scout0", "2")]

    def run(host, checkout, req, timeout):
        if old_exit and req["index"] == 1:
            (old / "exit.json").write_text(json.dumps({**event, "rc": 0}))
        if old_exit and req["index"] == 2:
            assert joined.wait(3)
        if req["dev"] == "2":
            joined.set()
        return write_worker(req, f"{host}:{req['dev']}")

    monkeypatch.setattr(batch_run.sweep, "free_slots", discover)
    monkeypatch.setattr(batch_run, "_run_remote_worker", run)
    report = batch_run.dispatch(manifest, max_gpus=2, **options)
    assert not report["transport_errors"] and not report["dispatch_error"] and not report["missing"]
    assert report["pending"] == ([] if old_exit else ["p0"])
    assert joined.is_set() == old_exit
    assert searches == ([1, 1] if old_exit else [1])


def test_cli_refill_is_opt_in_and_keeps_plan_identity(batch, tmp_path, capsys):
    manifest = str(tmp_path / "run.json")
    assert batch_run.main([manifest, "--plan"]) == 0
    original = json.loads(capsys.readouterr().out)
    assert batch_run.main([manifest, "--plan", "--refill-on-completion"]) == 0
    refill = json.loads(capsys.readouterr().out)
    assert not original["refill_on_completion"] and refill["refill_on_completion"]
    assert original["job"] == refill["job"]


def test_dispatch_resumes_cached_points_and_reports_partial_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, local_records
) -> None:
    manifest = tmp_path / "resume.json"
    manifest.write_text(
        json.dumps(
            [
                {"name": "done_before", "script": "research/demo.py"},
                {"name": "will_fail", "script": "research/demo.py"},
                {"name": "will_pass", "script": "research/demo.py"},
            ]
        ),
        encoding="utf-8",
    )

    fake_sha = "b" * 40
    monkeypatch.setattr(batch_run, "_is_worktree_dirty", lambda repo_root=None: False)
    monkeypatch.setattr(
        batch_run.subprocess,
        "check_output",
        lambda cmd, **kw: fake_sha if cmd[0] == "git" else f"/data/shared/checkouts/{fake_sha[:10]}\n",
    )
    root = Path(batch_run.dispatch(manifest, store=local_records, dry_run=True)["store"])
    write_attempt(root / "done_before", batch_run.load_manifest(manifest)["points"][0], fake_sha)

    ran: list[str] = []

    def fake_worker(host: str, checkout: str, req: dict[str, Any], timeout_s: int) -> dict[str, Any]:
        pt_name = req["plan"]["points"][req["index"]]["name"]
        ran.append(pt_name)
        return write_worker(req, f"{host}:{req['dev']}", 1 if pt_name == "will_fail" else 0)

    monkeypatch.setattr(batch_run, "_run_remote_worker", fake_worker)

    report = batch_run.dispatch(manifest, store=local_records, no_board=True)
    assert ran == ["will_fail", "will_pass"]
    assert report["status"] == "failed"
    assert report["execution_status"] == "failed"
    assert report["scientific_status"] == "unverified_execution_only"
    assert report["succeeded"] == 2
    assert report["failed"] == ["will_fail"]
    assert report["pending"] == []


def test_dispatch_rejects_dirty_worktree_unless_snapshot_or_explicit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = tmp_path / "dirty.json"
    manifest.write_text(json.dumps([{"name": "p0", "script": "research/demo.py"}]), encoding="utf-8")
    monkeypatch.setattr(batch_run, "_is_worktree_dirty", lambda repo_root=None: True)

    with pytest.raises(RuntimeError, match="uncommitted changes"):
        batch_run.dispatch(manifest, dry_run=True, no_board=True)

    # --snapshot resolves via sync_sha.sh --resolve-only --snapshot
    snap_sha = "c" * 40
    seen_cmds: list[list[str]] = []

    def fake_check_output(cmd: list[str], **kw: Any) -> str:
        seen_cmds.append(list(cmd))
        return f"{snap_sha}\n"

    monkeypatch.setattr(batch_run.subprocess, "check_output", fake_check_output)
    plan = batch_run.dispatch(manifest, snapshot=True, dry_run=True, no_board=True)
    assert plan["dry_run"] is True
    assert plan["snapshot"] is True
    assert plan["sha"] == snap_sha
    assert any("--snapshot" in c and "--resolve-only" in c for c in seen_cmds)

    # --allow-dirty-head explicitly permits committed HEAD
    head_sha = "d" * 40
    monkeypatch.setattr(batch_run.subprocess, "check_output", lambda cmd, **kw: f"{head_sha}\n")
    plan2 = batch_run.dispatch(manifest, allow_dirty_head=True, dry_run=True, no_board=True)
    assert plan2["sha"] == head_sha
    assert plan2["snapshot"] is False


def test_collect_artifacts_quarantines_failed_points(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[Path, list[str]]] = []

    def fake_stream(job_dir: Path, dest_dir: Path, members: list[str]) -> None:
        calls.append((dest_dir, list(members)))

    monkeypatch.setattr(batch_run, "_stream_tar_subset", fake_stream)
    dest = tmp_path / "collected"
    batch_run.collect_artifacts(
        Path("/data/shared/runs/unified/batch/job123"),
        dest,
        succeeded_names=["ok_a", "ok_b"],
        failed_names=["hung_c"],
    )
    assert calls == [
        (dest, ["summary.json", "results.jsonl", "ok_a", "ok_b"]),
        (dest / "_failed", ["hung_c"]),
    ]


def test_ssh_drop_reattaches_via_flock_and_recovers_exit_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import fcntl

    job = "job_reattach_1"
    job_dir = tmp_path / job
    pt_dir = job_dir / "pt0"
    pt_dir.mkdir(parents=True)
    lease_path = pt_dir / "lease"
    exit_path = pt_dir / "exit.json"
    expected_event = {
        "job": job,
        "name": "pt0",
        "slot": "gpu-130:1",
        "path": str(pt_dir),
        "rc": 0,
        "timed_out": False,
        "stalled": False,
        "elapsed_s": 1.2,
        "cached": False,
    }

    # Hold lease on a background thread simulating a detached remote worker that finishes shortly.
    started = threading.Event()

    def remote_worker_sim() -> None:
        with lease_path.open("a+") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            started.set()
            time.sleep(0.05)
            exit_path.write_text(json.dumps(expected_event), encoding="utf-8")

    t = threading.Thread(target=remote_worker_sim)
    t.start()
    started.wait(timeout=2.0)

    recovered = batch_run.reattach_worker(job_dir, "pt0", job)
    t.join(timeout=2.0)
    assert recovered["rc"] == 0
    assert recovered["reattached"] is True

    # Also verify _run_remote_worker invokes _reattach_remote_worker on SSH rc=255
    monkeypatch.setattr(
        batch_run.subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 255, stdout="", stderr="Connection reset by peer"),
    )
    reattach_calls: list[tuple[str, str]] = []

    def fake_reattach(host: str, checkout: str, jdir: Path, pt_name: str, ejob: str, timeout_s: int) -> dict[str, Any]:
        reattach_calls.append((host, pt_name))
        return {**expected_event, "reattached": True}

    monkeypatch.setattr(batch_run, "_reattach_remote_worker", fake_reattach)
    req = {
        "lane": "scout0",
        "dev": "1",
        "index": 0,
        "store": str(tmp_path),
        "plan": {"job": job, "sha": "a" * 40, "points": [{"name": "pt0"}]},
    }
    res = batch_run._run_remote_worker("gpu-130", "/data/shared/checkouts/aaaaaaaaaa", req, 60, reattach_backoff_s=0.0)
    assert res["rc"] == 0 and res["reattached"] is True
    assert reattach_calls == [("gpu-130", "pt0")]


def test_worker_stall_timeout_kills_silent_hung_subprocess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_root = tmp_path / "repo"
    fake_root.mkdir()
    sha = "e" * 40
    (fake_root / ".nedo_sha").write_text(sha, encoding="utf-8")
    hung_script = fake_root / "hung.py"
    hung_script.write_text("import time\ntime.sleep(30)\n", encoding="utf-8")

    monkeypatch.setattr(batch_run, "ROOT", fake_root)
    # A live cluster job may hold the actual device lease, including pytest itself.
    monkeypatch.setattr(batch_run, "gpu_lease_path", lambda dev: tmp_path / f"gpu-{dev}.lock")
    monkeypatch.setattr(batch_run, "available", lambda dev, lock_dir: True)
    monkeypatch.setattr(batch_run.submit, "_queue_search_buckets_for_lane", lambda lane: [])
    monkeypatch.setattr(batch_run.submit, "_lane_lock_dir", lambda lane: str(tmp_path / "locks"))

    store = tmp_path / "store"
    plan_payload = {
        "name": "job_stall",
        "sha": sha,
        "replicate": "",
        "points": [
            {
                "name": "hung_pt",
                "script": "hung.py",
                "module": None,
                "args": [],
                "env": {},
                "out_flag": None,
                "timeout": 20,
                "stall_timeout": 1,
            }
        ],
    }
    job_id = batch_run.digest(plan_payload)
    req = {
        "lane": "scout0",
        "dev": "1",
        "index": 0,
        "store": str(store),
        "plan": {**plan_payload, "job": job_id},
    }
    t0 = time.monotonic()
    ev = batch_run.worker(req)
    elapsed = time.monotonic() - t0
    assert (tmp_path / "gpu-1.lock").is_file()
    assert ev["rc"] == 124
    assert ev["timed_out"] is True
    assert ev["stalled"] is True
    assert elapsed < 6.0
    log_text = (store / job_id / "hung_pt" / "run.log").read_text(encoding="utf-8")
    assert "STALLED" in log_text


def test_sync_sha_script_passes_shell_syntax_check() -> None:
    sync_script = CLUSTER_DIR / "sync_sha.sh"
    proc = subprocess.run(["bash", "-n", str(sync_script)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    text = sync_script.read_text(encoding="utf-8")
    assert "NEDO_CLUSTER_HOSTS" in text
    assert "NEDO_SKIP_NFS_WARM" in text


@pytest.fixture
def batch(tmp_path, local_records):
    manifest = tmp_path / "run.json"
    manifest.write_text(json.dumps([dict(name="p0", script="research/demo.py")]))

    def dispatch(**kwargs):
        return batch_run.dispatch(manifest, store=local_records, no_board=True, **kwargs)

    root = Path(dispatch(dry_run=True)["store"])
    point = batch_run.load_manifest(manifest)["points"][0]
    return dispatch, root, point


def never(*args, **kwargs):
    pytest.fail("unexpected side effect")


def test_reconcile_absent_is_read_only_and_dispatch_prepares_parent(batch, monkeypatch):
    dispatch, root, _ = batch
    monkeypatch.setattr(batch_run.sweep, "free_slots", never)
    monkeypatch.setattr(batch_run.submit, "kick_queue", never)
    monkeypatch.setattr(batch_run, "_write_remote_summary", never)
    report = dispatch(reconcile=True)
    assert report["status"] == "pending" and report["missing"] == ["p0"] and not root.exists()
    assert dispatch(reconcile=True, replicate="second")["job"] != report["job"]
    assert not root.parent.exists()
    with pytest.raises(ValueError):
        dispatch(reconcile=True, force=True)


@pytest.mark.parametrize("rc,expected", [(None, "pending"), (0, "complete"), (1, "failed"), (124, "failed")])
def test_disconnect_cannot_decide_outcome_or_repeat_attempt(batch, monkeypatch, rc, expected):
    dispatch, root, _ = batch

    def disconnected(host, checkout, req, timeout):
        assert root.is_dir()
        write_worker(req, "gpu-131:1", rc)
        raise RuntimeError("ssh exited 255 without event")

    monkeypatch.setattr(batch_run, "_run_remote_worker", disconnected)
    report = dispatch()
    assert report["status"] == expected
    assert "255" in report["transport_errors"]["p0"]
    assert report["failed"] == (["p0"] if rc else [])
    assert report["completed"] == int(rc is not None)
    assert report["pending"] == (["p0"] if rc is None else [])
    assert report["missing"] == []
    monkeypatch.setattr(batch_run, "_run_remote_worker", never)
    monkeypatch.setattr(batch_run.sweep, "free_slots", never)
    assert dispatch()["status"] == expected
    with pytest.raises(ValueError, match="replicate"):
        dispatch(force=True)


def test_lost_slot_is_retired_without_failing_board(tmp_path, local_records, monkeypatch):
    manifest = tmp_path / "run.json"
    manifest.write_text(json.dumps([dict(name=n, module="demo") for n in ("first", "second")]))
    ran = []

    def lost(host, checkout, req, timeout):
        ran.append(req["index"])
        write_worker(req, "gpu-131:1", None)
        raise subprocess.TimeoutExpired("ssh", 10)

    monkeypatch.setattr(batch_run, "_run_remote_worker", lost)
    monkeypatch.setattr(batch_run.board, "register", lambda *a, **kw: "board-task")
    monkeypatch.setattr(batch_run.board, "finish", never)
    monkeypatch.setattr(batch_run, "_write_remote_summary", never)
    dest = tmp_path / "dest"
    report = batch_run.dispatch(manifest, store=local_records, collect_dir=dest)
    assert ran == [0] and not dest.exists()
    assert report["pending"] == ["first", "second"] and report["missing"] == ["second"]
    assert not report["failed"] and not report["results"]


def test_reconcile_late_exit_preserves_contradictory_summary(batch, monkeypatch, tmp_path):
    dispatch, root, pt = batch
    event = write_attempt(root / "p0", pt, "b" * 40, rc=None)
    stale = dict(status="failed", results=[dict(rc=1, error="ssh 255")])
    (root / "summary.json").write_text(json.dumps(stale))
    dest = tmp_path / "dest"
    monkeypatch.setattr(batch_run.sweep, "free_slots", never)
    monkeypatch.setattr(batch_run, "_write_remote_summary", never)
    monkeypatch.setattr(batch_run.submit, "kick_queue", never)
    monkeypatch.setattr(batch_run, "_download", lambda src, dst: shutil.copytree(src, dst, dirs_exist_ok=True))
    assert dispatch(reconcile=True, collect_dir=dest)["status"] == "pending"
    assert not dest.exists()
    event["rc"] = 0
    (root / "p0" / "exit.json").write_text(json.dumps(event))
    report = dispatch(reconcile=True, wait_exit=2, collect_dir=dest)
    assert report["status"] == "complete" and report["collected_to"] == str(dest)
    assert json.loads((dest / "summary.json").read_text())["results"] == [event]
    assert (
        json.loads((dest / "dispatch-summary.json").read_text())
        == stale
        == json.loads((root / "summary.json").read_text())
    )
    assert "collection_error" in dispatch(reconcile=True, collect_dir=dest)


@pytest.mark.parametrize(
    "file,patch",
    [
        ("exit", {"slot": "another:2"}),
        ("exit", {"job": "wrong"}),
        ("exit", {"name": "another"}),
        ("exit", {"finished": 99}),
        ("exit", {"rc": False}),
        ("exit", {"timed_out": True}),
        ("exit", {"elapsed_s": float("nan")}),
        ("exit", {"cached": True}),
        ("exit", {"path": "/wrong"}),
        ("metadata", {"command": ["changed"]}),
        ("metadata", {"sha": "wrong"}),
        ("metadata", None),
        ("exit", '{"rc":1,"rc":0}'),
        ("exit", "{unfinished"),
    ],
)
def test_reject_stale_or_corrupt_evidence(batch, monkeypatch, file, patch):
    dispatch, root, point = batch
    write_attempt(root / "p0", point, "b" * 40)
    f = root / "p0" / (file + ".json")
    if patch is None:
        f.unlink()
    elif isinstance(patch, str):
        f.write_text(patch)
    else:
        f.write_text(json.dumps({**json.loads(f.read_text()), **patch}))
    monkeypatch.setattr(batch_run.sweep, "free_slots", never)
    report = dispatch()
    assert report["status"] == "invalid" and "p0" in report["invalid"]
    assert not report["completed"] and not report["failed"]


def test_read_error_is_not_an_empty_cache(batch, monkeypatch):
    dispatch, root, _ = batch
    monkeypatch.setattr(
        batch_run.subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess([], 255, "", "disconnected")
    )
    monkeypatch.setattr(batch_run.sweep, "free_slots", never)
    report = dispatch()
    assert report["status"] == "unknown" and report["pending"] == ["p0"]
    assert not report["missing"] and not report["failed"] and not root.exists()


@pytest.mark.parametrize("mode", ["interrupted", "changed"])
def test_partial_download_never_published(batch, monkeypatch, tmp_path, mode):
    dispatch, root, pt = batch
    event = write_attempt(root / "p0", pt, "b" * 40)
    dest = tmp_path / "dest"

    def download(src, dst):
        shutil.copytree(src, dst, dirs_exist_ok=True)
        if mode == "interrupted":
            raise subprocess.CalledProcessError(255, "ssh")
        (dst / "p0" / "exit.json").write_text(json.dumps({**event, "rc": 1}))

    monkeypatch.setattr(batch_run, "_download", download)
    report = dispatch(reconcile=True, collect_dir=dest)
    assert report["status"] == "complete" and report["collection_error"]
    assert not dest.exists() and not list(tmp_path.glob(".dest.*"))


def test_orphaned_training_artifacts_never_restart(batch, monkeypatch):
    dispatch, root, _ = batch
    (root / "p0").mkdir(parents=True)
    (root / "p0" / "run.log").write_text("step=300000")
    monkeypatch.setattr(batch_run.sweep, "free_slots", never)
    assert dispatch()["status"] == "invalid"


def test_exit_seals_exact_start_and_environment(batch):
    dispatch, root, pt = batch
    exit_event = write_attempt(root / "p0", pt, "b" * 40)
    path = root / "p0" / "metadata.json"
    meta = json.loads(path.read_bytes())
    meta["point_sha256"] = batch_run.digest(pt)
    path.write_text(json.dumps(meta))
    assert dispatch(reconcile=True)["status"] == "invalid"
    exit_event["metadata_sha256"] = batch_run.digest(meta)
    (path.parent / "exit.json").write_text(json.dumps(exit_event))
    assert dispatch(reconcile=True)["status"] == "complete"
    path.write_text(json.dumps({**meta, "started": 99}))
    assert dispatch(reconcile=True)["status"] == "invalid"
    meta["point_sha256"] = batch_run.digest({**pt, "env": {"OMP_NUM_THREADS": "1"}})
    path.write_text(json.dumps(meta))
    (path.parent / "exit.json").write_text(json.dumps({**exit_event, "metadata_sha256": batch_run.digest(meta)}))
    assert dispatch(reconcile=True)["status"] == "invalid"


def test_summary_publication_preserves_first_dispatch(tmp_path, monkeypatch):
    run = subprocess.run

    def simulate_remote(command, **kwargs):
        _, flag, script, base = shlex.split(command[-1])
        assert base == str(tmp_path)
        return run([sys.executable, flag, script, base], **kwargs)

    monkeypatch.setattr(batch_run.subprocess, "run", simulate_remote)
    original = dict(status="failed", results=[{"rc": 1, "error": "ssh 255"}])
    batch_run._write_remote_summary(tmp_path, original)
    new = dict(status="complete", results=[{"rc": 0}])
    batch_run._write_remote_summary(tmp_path, new)
    batch_run._write_remote_summary(tmp_path, new)
    (previous,) = tmp_path.glob("previous-*-summary.json")
    assert json.loads(previous.read_text()) == original
    assert json.loads((tmp_path / "summary.json").read_text()) == new


@pytest.mark.parametrize(
    "status,extra,rc",
    [
        ("complete", {}, 0),
        ("failed", {}, 1),
        ("pending", {}, 2),
        ("unknown", {}, 2),
        ("invalid", {}, 3),
        ("complete", {"collection_error": "broken stream"}, 4),
    ],
)
def test_cli_distinguishes_exit_evidence_from_collection(monkeypatch, status, extra, rc):
    def fake_dispatch(manifest, **kw):
        assert kw["reconcile"] and kw["wait_exit"] == 20
        return {"status": status, **extra}

    monkeypatch.setattr(batch_run, "dispatch", fake_dispatch)
    assert batch_run.main(["batch.json", "--reconcile", "--wait-exit", "20"]) == rc


def test_duplicate_seed_override_cannot_change_manifest_identity(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text('[{"name":"trial","module":"train","args":["--seed","1"],"args":["--seed","2"]}]')
    with pytest.raises(ValueError, match="duplicate"):
        batch_run.load_manifest(path)
