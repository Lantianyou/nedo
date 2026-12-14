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
    assert report["succeeded"] == 2
    assert report["failed"] == ["will_fail"]
    assert report["pending"] == []


def test_sync_sha_script_passes_shell_syntax_check() -> None:
    sync_script = CLUSTER_DIR / "sync_sha.sh"
    proc = subprocess.run(["bash", "-n", str(sync_script)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    text = sync_script.read_text(encoding="utf-8")
    assert "NEDO_CLUSTER_HOSTS" in text
    assert "NEDO_SKIP_NFS_WARM" in text
