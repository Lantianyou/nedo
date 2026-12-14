"""CPU unit tests for scripts/cluster/batch_run.py dynamic GPU work-stealing dispatcher."""

from __future__ import annotations

import importlib.util
import json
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


def test_dispatch_work_steals_more_points_than_free_slots_and_handles_busy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
    monkeypatch.setattr(batch_run, "_fetch_existing_results", lambda job_dir, names: {})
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
        lambda job, name, parent, prefix="batch": (board_events.append(("register", prefix)) or "msg_batch_1"),
    )
    monkeypatch.setattr(
        batch_run.board,
        "finish",
        lambda job, outcome, evidence, **kw: (board_events.append(("finish", outcome)) or {}),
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
        return {
            "job": req["plan"]["job"],
            "name": pt_name,
            "slot": slot,
            "path": f"/data/shared/runs/unified/batch/{req['plan']['job']}/{pt_name}",
            "rc": 0,
            "elapsed_s": 0.01,
            "cached": False,
        }

    monkeypatch.setattr(batch_run, "_run_remote_worker", fake_worker)

    report = batch_run.dispatch(manifest, max_gpus=22, task_parent="msg_parent_1")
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


def test_dispatch_resumes_cached_points_and_reports_partial_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
    monkeypatch.setattr(
        batch_run,
        "_fetch_existing_results",
        lambda job_dir, names: {
            "done_before": {
                "name": "done_before",
                "slot": "gpu-130:4",
                "path": str(job_dir / "done_before"),
                "rc": 0,
                "elapsed_s": 12.0,
                "cached": True,
            }
        },
    )
    monkeypatch.setattr(batch_run.sweep, "free_slots", lambda spec, count: [("scout0", "1")])
    monkeypatch.setattr(batch_run, "_write_remote_summary", lambda job_dir, rep: None)
    monkeypatch.setattr(batch_run.submit, "kick_queue", lambda: None)

    ran: list[str] = []

    def fake_worker(host: str, checkout: str, req: dict[str, Any], timeout_s: int) -> dict[str, Any]:
        pt_name = req["plan"]["points"][req["index"]]["name"]
        ran.append(pt_name)
        return {
            "job": req["plan"]["job"],
            "name": pt_name,
            "slot": f"{host}:{req['dev']}",
            "path": f"/tmp/{pt_name}",
            "rc": 1 if pt_name == "will_fail" else 0,
            "elapsed_s": 0.5,
            "cached": False,
        }

    monkeypatch.setattr(batch_run, "_run_remote_worker", fake_worker)

    report = batch_run.dispatch(manifest, no_board=True)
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
    monkeypatch.setattr(batch_run, "available", lambda dev, lock_dir: True)
    monkeypatch.setattr(batch_run.submit, "_queue_search_buckets_for_lane", lambda lane: [])
    monkeypatch.setattr(batch_run.submit, "_lane_lock_dir", lambda lane: str(tmp_path / "locks"))

    store = tmp_path / "store"
    req = {
        "lane": "scout0",
        "dev": "1",
        "index": 0,
        "store": str(store),
        "force": True,
        "plan": {
            "job": "job_stall",
            "sha": sha,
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
        },
    }
    t0 = time.monotonic()
    ev = batch_run.worker(req)
    elapsed = time.monotonic() - t0
    assert ev["rc"] == 124
    assert ev["timed_out"] is True
    assert ev["stalled"] is True
    assert elapsed < 6.0
    log_text = (store / "job_stall" / "hung_pt" / "run.log").read_text(encoding="utf-8")
    assert "STALLED" in log_text


def test_sync_sha_script_passes_shell_syntax_check() -> None:
    sync_script = CLUSTER_DIR / "sync_sha.sh"
    proc = subprocess.run(["bash", "-n", str(sync_script)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    text = sync_script.read_text(encoding="utf-8")
    assert "NEDO_CLUSTER_HOSTS" in text
    assert "NEDO_SKIP_NFS_WARM" in text


def test_prepare_shared_directory_before_fanout(tmp_path, monkeypatch):
    import shlex

    run = subprocess.run

    def simulate_remote(command, **kwargs):
        _, flag, script, base, names = shlex.split(command[-1])
        return run([sys.executable, flag, script, base, names], **kwargs)

    monkeypatch.setattr(batch_run.subprocess, "run", simulate_remote)
    job = tmp_path / "batch" / "job"
    assert batch_run._fetch_existing_results(job, ["p0", "p1"]) == {}
    assert job.is_dir()
    (job / "p1").mkdir()
    (job / "p1" / "exit.json").write_text('{"rc":0}')
    assert batch_run._fetch_existing_results(job, ["p0", "p1"]) == {"p1": {"rc": 0, "cached": True}}
    with pytest.raises(RuntimeError, match="cannot prepare"):
        batch_run._fetch_existing_results(job / "p1" / "exit.json", [])
