"""CPU unit tests for scripts/cluster/submit.py atomic NFS lane locks and kill."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

SUBMIT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "cluster" / "submit.py"
_SPEC = importlib.util.spec_from_file_location("nedo_cluster_submit", SUBMIT_PATH)
assert _SPEC and _SPEC.loader
submit = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(submit)


def _ok(stdout: str = "", returncode: int = 0) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=["ssh"], returncode=returncode, stdout=stdout, stderr="")


@pytest.mark.cpu
def test_atomic_claim_lane_prevents_concurrent_collision(monkeypatch: pytest.MonkeyPatch) -> None:
    locks: dict[str, str] = {}

    def fake_ssh(host: str, cmd: str, *, check: bool = True) -> subprocess.CompletedProcess[str]:
        if "nvidia-smi" in cmd:
            return _ok("0, uuid-0, 10 MiB\n1, uuid-1, 10 MiB\n2, uuid-2, 10 MiB\n3, uuid-3, 10 MiB\n---\n")
        if "mkdir /data/shared/locks/lanes/lane0.lock" in cmd:
            if "lane0" in locks:
                return _ok("", returncode=1)
            locks["lane0"] = "{}"
            return _ok()
        if "cat /data/shared/locks/lanes/lane0.lock/lease.json" in cmd:
            return _ok(locks.get("lane0", ""))
        if "cat > /data/shared/locks/lanes/lane0.lock/lease.json" in cmd:
            payload = cmd.split("<<'LEOF'\n", 1)[1].split("\nLEOF", 1)[0]
            locks["lane0"] = payload
            return _ok()
        if "rm -rf /data/shared/locks/lanes/lane0.lock" in cmd:
            locks.pop("lane0", None)
            return _ok()
        raise AssertionError(f"Unexpected ssh cmd on {host}: {cmd}")

    monkeypatch.setattr(submit, "_ssh", fake_ssh)

    assert submit._try_claim_lane("lane0", "run_a", "/data/shared/checkouts/aaa") is True
    # Second concurrent worker sees fresh lease and must NOT steal lane0
    assert submit._try_claim_lane("lane0", "run_b", "/data/shared/checkouts/bbb") is False


@pytest.mark.cpu
def test_stale_lock_with_dead_pid_is_recovered(monkeypatch: pytest.MonkeyPatch) -> None:
    stale_payload = json.dumps(
        {
            "lane": "lane0",
            "name": "dead_run",
            "host": "gpu-130",
            "devs": "0,1,2,3",
            "pid": 99999,
            "claimed_at": time.time() - (submit.STALE_LOCK_GRACE_SEC + 30),
        }
    )
    locks: dict[str, str] = {"lane0": stale_payload}

    def fake_ssh(host: str, cmd: str, *, check: bool = True) -> subprocess.CompletedProcess[str]:
        if "nvidia-smi" in cmd:
            return _ok("0, uuid-0, 10 MiB\n1, uuid-1, 10 MiB\n2, uuid-2, 10 MiB\n3, uuid-3, 10 MiB\n---\n")
        if "mkdir /data/shared/locks/lanes/lane0.lock" in cmd:
            if "lane0" in locks:
                return _ok("", returncode=1)
            locks["lane0"] = "{}"
            return _ok()
        if "cat /data/shared/locks/lanes/lane0.lock/lease.json" in cmd:
            return _ok(locks.get("lane0", ""))
        if "kill -0 99999" in cmd:
            return _ok("DEAD\n")
        if "rm -rf /data/shared/locks/lanes/lane0.lock" in cmd:
            locks.pop("lane0", None)
            return _ok()
        if "cat > /data/shared/locks/lanes/lane0.lock/lease.json" in cmd:
            payload = cmd.split("<<'LEOF'\n", 1)[1].split("\nLEOF", 1)[0]
            locks["lane0"] = payload
            return _ok()
        raise AssertionError(f"Unexpected ssh cmd on {host}: {cmd}")

    monkeypatch.setattr(submit, "_ssh", fake_ssh)

    assert submit._try_claim_lane("lane0", "fresh_run", "/data/shared/checkouts/ccc") is True
    assert json.loads(locks["lane0"])["name"] == "fresh_run"


@pytest.mark.cpu
def test_cmd_kill_terminates_process_group_and_releases_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str]] = []
    lease = json.dumps({"lane": "lane1", "name": "exp42", "host": "gpu-130", "pid": 4242})

    def fake_ssh(host: str, cmd: str, *, check: bool = True) -> subprocess.CompletedProcess[str]:
        calls.append((host, cmd))
        if "lease.json" in cmd:
            return _ok(lease)
        return _ok()

    monkeypatch.setattr(submit, "_ssh", fake_ssh)

    rc = submit.cmd_kill(SimpleNamespace(lane="lane1", name=None))
    assert rc == 0
    assert any(h == "gpu-130" and "kill -TERM -- -4242" in c for h, c in calls)
    assert any("rm -rf /data/shared/locks/lanes/lane1.lock" in c for _, c in calls)


@pytest.mark.cpu
def test_log_exp_ingests_unified_bench_summary_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    log_path = Path(__file__).resolve().parents[1] / "scripts" / "research" / "log_exp.py"
    spec = importlib.util.spec_from_file_location("nedo_log_exp", log_path)
    assert spec and spec.loader
    log_exp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(log_exp)

    summary = {
        "name": "exp_demo",
        "git_sha": "abc1234deadbeef",
        "ks": [15, 30],
        "wall_s": 88.5,
        "by_k": {
            "30": {
                "reports": {
                    "exp_demo": {
                        "stage1_pass": True,
                        "tier0_pass": True,
                        "ipc_zero_pen_pass": True,
                        "non_freeze_pass": False,
                        "violations": ["4way_freeze"],
                        "group_gm_rel_energy_gap": {"coupled": 0.12, "contact": 0.08},
                    }
                }
            }
        },
    }
    summary_file = tmp_path / "bench_summary.json"
    summary_file.write_text(json.dumps(summary), encoding="utf-8")
    ledger_file = tmp_path / "EXPERIMENTS.jsonl"
    monkeypatch.setattr(log_exp, "LEDGER", ledger_file)

    rc = log_exp.main(
        [
            "--exp-id",
            "exp_demo",
            "--decision",
            "SCOUT",
            "--hypothesis",
            "test auto-ingest",
            "--lane",
            "lane2",
            "--metrics-json",
            str(summary_file),
        ]
    )
    assert rc == 0
    row = json.loads(ledger_file.read_text(encoding="utf-8").strip())
    assert row["sha"] == "abc1234"
    assert row["dev_gm"] == pytest.approx(0.10)
    assert row["stage1_pass"] is True
    assert row["non_freeze_pass"] is False
    assert row["n_violations"] == 1
    assert row["wall_s"] == pytest.approx(88.5)
