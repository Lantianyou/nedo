"""CPU unit tests for scripts/cluster/submit.py atomic NFS lane locks and kill."""
from __future__ import annotations

import importlib.util
import json
import shutil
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


def test_jj_sync_and_log_exp_resolve_sha_in_colocated_and_secondary_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if shutil.which("jj") is None:
        pytest.skip("jj not installed")

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["jj", "--no-pager", "git", "init", "--colocate", str(repo)], check=True)
    subprocess.run(["jj", "--no-pager", "-R", str(repo), "config", "set", "--repo", "user.name", "Test"], check=True)
    subprocess.run(
        ["jj", "--no-pager", "-R", str(repo), "config", "set", "--repo", "user.email", "test@example.com"], check=True
    )

    # Copy sync_sha.sh into repo so REPO_ROOT inside sync_sha.sh points at the temp repo
    sync_src = Path(__file__).resolve().parents[1] / "scripts" / "cluster" / "sync_sha.sh"
    sync_dst = repo / "scripts" / "cluster" / "sync_sha.sh"
    sync_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(sync_src, sync_dst)
    (repo / "hello.txt").write_text("v1\n", encoding="utf-8")
    subprocess.run(["jj", "--no-pager", "-R", str(repo), "commit", "-m", "initial commit"], check=True)

    parent_sha = subprocess.check_output(
        ["jj", "--no-pager", "-R", str(repo), "log", "--no-graph", "-r", "@-", "-T", "commit_id"],
        text=True,
    ).strip()

    # 1. Clean empty @ -> HEAD resolves to @-
    resolved = subprocess.check_output(["bash", str(sync_dst), "--resolve-only", "HEAD"], text=True).strip()
    assert resolved == parent_sha

    # 2. Secondary jj workspace resolves both sync_sha.sh and log_exp._git_short_sha
    ws = tmp_path / "ws_secondary"
    subprocess.run(
        ["jj", "--no-pager", "-R", str(repo), "workspace", "add", str(ws), "--name", "sec", "-r", "@-"],
        check=True,
    )
    assert (ws / ".jj").exists()
    ws_sync = ws / "scripts" / "cluster" / "sync_sha.sh"
    resolved_ws = subprocess.check_output(["bash", str(ws_sync), "--resolve-only", "HEAD"], text=True).strip()
    assert resolved_ws == parent_sha

    # Modify file in secondary workspace -> HEAD resolves to @ snapshot commit ID
    (ws / "hello.txt").write_text("v2\n", encoding="utf-8")
    resolved_dirty = subprocess.check_output(["bash", str(ws_sync), "--resolve-only", "HEAD"], text=True).strip()
    dirty_sha = subprocess.check_output(
        ["jj", "--no-pager", "-R", str(ws), "log", "--no-graph", "-r", "@", "-T", "commit_id"],
        text=True,
    ).strip()
    assert resolved_dirty == dirty_sha
    assert dirty_sha != parent_sha

    # log_exp._git_short_sha works in secondary jj workspace
    log_path = Path(__file__).resolve().parents[1] / "scripts" / "research" / "log_exp.py"
    spec = importlib.util.spec_from_file_location("nedo_log_exp_jj", log_path)
    assert spec and spec.loader
    log_exp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(log_exp)
    monkeypatch.setattr(log_exp, "REPO_ROOT", ws)
    assert log_exp._git_short_sha("HEAD") == dirty_sha[:7]
    assert log_exp._git_short_sha("@-") == parent_sha[:7]

    # 3. Non-colocated jj repo (no .git directory at all) also resolves via jj git root
    nocol = tmp_path / "nocol"
    nocol.mkdir()
    subprocess.run(["jj", "--no-pager", "git", "init", "--no-colocate", str(nocol)], check=True)
    assert not (nocol / ".git").exists()
    nocol_sync = nocol / "scripts" / "cluster" / "sync_sha.sh"
    nocol_sync.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(sync_src, nocol_sync)
    subprocess.run(["jj", "--no-pager", "-R", str(nocol), "commit", "-m", "nocol init"], check=True)
    nocol_sha = subprocess.check_output(
        ["jj", "--no-pager", "-R", str(nocol), "log", "--no-graph", "-r", "@-", "-T", "commit_id"],
        text=True,
    ).strip()
    assert subprocess.check_output(["bash", str(nocol_sync), "--resolve-only", "HEAD"], text=True).strip() == nocol_sha
    monkeypatch.setattr(log_exp, "REPO_ROOT", nocol)
    assert log_exp._git_short_sha("HEAD") == nocol_sha[:7]


def test_cmd_bench_precreates_remote_shards_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    ssh_calls: list[tuple[str, str]] = []
    bench_cmds: list[list[str]] = []

    def fake_check_output(cmd: list[str], text: bool = True) -> str:
        return "/data/shared/checkouts/abc1234567\n"

    def fake_ssh(host: str, cmd: str, *, check: bool = True) -> subprocess.CompletedProcess[str]:
        ssh_calls.append((host, cmd))
        return _ok()

    def fake_call(cmd: list[str]) -> int:
        bench_cmds.append(cmd)
        return 0

    monkeypatch.setattr(submit.subprocess, "check_output", fake_check_output)
    monkeypatch.setattr(submit, "_ssh", fake_ssh)
    monkeypatch.setattr(submit.subprocess, "call", fake_call)

    rc = submit.cmd_bench(
        SimpleNamespace(
            name="exp_shards",
            profile="standard",
            ckpt="/data/shared/ckpt.pt",
            build_baselines=False,
            out=None,
            ref="HEAD",
        )
    )
    assert rc == 0
    assert any(
        host == submit.LOCK_HOST and "mkdir -p /data/shared/runs/unified/bench/exp_shards_standard/shards" in cmd
        for host, cmd in ssh_calls
    )
    assert len(bench_cmds) == 1
    assert "--cluster" in bench_cmds[0]


def test_log_exp_rejects_manual_transcription_and_metric_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log_path = Path(__file__).resolve().parents[1] / "scripts" / "research" / "log_exp.py"
    spec = importlib.util.spec_from_file_location("nedo_log_exp_strict", log_path)
    assert spec and spec.loader
    log_exp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(log_exp)

    ledger_file = tmp_path / "EXPERIMENTS.jsonl"
    monkeypatch.setattr(log_exp, "LEDGER", ledger_file)

    # 1. KEEP without --metrics-json must be rejected
    rc_missing = log_exp.main(
        ["--exp-id", "hand_typed", "--decision", "KEEP", "--hypothesis", "no json", "--dev-gm", "0.01"]
    )
    assert rc_missing == 2
    assert not ledger_file.exists()

    # 2. Combining --metrics-json with manual --dev-gm override must be rejected
    summary_file = tmp_path / "summary.json"
    summary_file.write_text(json.dumps({"dev_gm": 0.123, "git_sha": "deadbee"}), encoding="utf-8")
    rc_override = log_exp.main(
        [
            "--exp-id",
            "override_attempt",
            "--decision",
            "DISCARD",
            "--hypothesis",
            "manual override",
            "--metrics-json",
            str(summary_file),
            "--dev-gm",
            "0.001",
        ]
    )
    assert rc_override == 2
    assert not ledger_file.exists()


def test_23_gpu_topology_disjoint_and_run_sh_nproc_and_queue_drain() -> None:
    seen: set[str] = set()
    for lname, (host, devs, _port) in submit.ALL_LANES.items():
        for d in devs.split(","):
            slot = f"{host}:{d}"
            assert slot not in seen, f"Duplicate GPU slot {slot} in {lname}"
            seen.add(slot)
    assert len(seen) == 23
    assert submit.TOTAL_CLUSTER_GPUS == 23

    sh3 = submit._render_run_sh(
        lane="scout0",
        host="gpu-131",
        devs="1,2,6",
        port=29914,
        checkout="/data/shared/checkouts/abc",
        out_dir="/data/shared/runs/unified/s0",
        train_args=["--steps", "500"],
    )
    assert "--nproc_per_node=3" in sh3
    assert "any-flex" in sh3
    assert "/data/shared/queue" in sh3

    sh1 = submit._render_run_sh(
        lane="solo0",
        host="gpu-133",
        devs="0",
        port=29916,
        checkout="/data/shared/checkouts/abc",
        out_dir="/data/shared/runs/unified/s1",
        train_args=["--steps", "100"],
    )
    launch_tail = sh1.rsplit("export CUDA_VISIBLE_DEVICES=0", 1)[1]
    assert "torch.distributed.run" not in launch_tail
    assert "-m nedo.train" in launch_tail
    assert "-m nedo.train.multiphysics" not in launch_tail


def test_cmd_bench_precreates_shards_and_avoids_locked_gpus(monkeypatch: pytest.MonkeyPatch) -> None:
    ssh_cmds: list[tuple[str, str]] = []
    bench_invoked: list[list[str]] = []

    def fake_ssh(host: str, cmd: str, *, check: bool = True) -> subprocess.CompletedProcess[str]:
        ssh_cmds.append((host, cmd))
        if "scout0.lock" in cmd:
            return _ok('{"lane": "scout0", "name": "busy_scout"}')
        if "lease.json" in cmd:
            return _ok("")
        if "nvidia-smi" in cmd:
            return _ok("0, u0, 10 MiB\n1, u1, 10 MiB\n2, u2, 10 MiB\n3, u3, 10 MiB\n---\n")
        return _ok()

    monkeypatch.setattr(submit, "_ssh", fake_ssh)
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "/data/shared/checkouts/deadbeef00\n")
    monkeypatch.setattr(subprocess, "call", lambda cmd, *a, **kw: (bench_invoked.append(list(cmd)), 0)[1])

    rc = submit.cmd_bench(
        SimpleNamespace(
            name="demo_eval",
            ckpt="/data/shared/runs/unified/x/weights_ema_001000.pt",
            profile="fast",
            build_baselines=False,
            out=None,
            ref="HEAD",
            pool=None,
            all_free=False,
            include_latency_slot=False,
        )
    )
    assert rc == 0
    assert any("mkdir -p /data/shared/runs/unified/bench/demo_eval_fast/shards" in c for _, c in ssh_cmds)
    assert len(bench_invoked) == 1
    pool_idx = bench_invoked[0].index("--pool") + 1
    chosen_slots = bench_invoked[0][pool_idx].split(",")
    # scout0 (gpu-131:1,2,6) is locked, so none of its GPUs may be chosen, and gpu-133:0 is reserved
    assert not (set(chosen_slots) & {"gpu-131:1", "gpu-131:2", "gpu-131:6", "gpu-133:0"})
    assert len(chosen_slots) == 6


def test_cmd_queue_add_enqueue_only_and_list(monkeypatch: pytest.MonkeyPatch) -> None:
    written: list[str] = []

    def fake_ssh(host: str, cmd: str, *, check: bool = True) -> subprocess.CompletedProcess[str]:
        written.append(cmd)
        if "find /data/shared/queue" in cmd:
            return _ok("/data/shared/queue/any-4gpu/123_exp_next.json\n")
        return _ok()

    monkeypatch.setattr(submit, "_ssh", fake_ssh)
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "/data/shared/checkouts/abc1234567\n")

    rc = submit.cmd_queue(
        SimpleNamespace(
            queue_cmd="add",
            name="exp_next",
            target="any-4gpu",
            ref="HEAD",
            auto_bench=None,
            enqueue_only=True,
            train_args=["--", "--steps", "2000"],
        )
    )
    assert rc == 0
    assert any("/data/shared/queue/any-4gpu/" in c and '"exp_next"' in c for c in written)
    assert submit.cmd_queue(SimpleNamespace(queue_cmd="list")) == 0


def test_render_single_gpu_run_sh_multislot_and_mps() -> None:
    # Default exclusive single-slot preserves direct CUDA_VISIBLE_DEVICES and exports WARP_CACHE_PATH
    sh_plain = submit._render_single_gpu_run_sh(
        lease_id="lease-aaa",
        host="gpu-133",
        devs="1",
        checkout="/data/shared/checkouts/56103285de",
        out_dir="/data/shared/runs/unified/exp_plain",
        extra=["--steps", "100"],
        slot_idx=0,
        max_slots=1,
        use_mps=False,
    )
    assert "export CUDA_VISIBLE_DEVICES=1" in sh_plain
    assert 'export WARP_CACHE_PATH="$LOCAL_CACHE/warp_cache"' in sh_plain
    assert "nvidia-cuda-mps-control" not in sh_plain
    assert "taskset -c" not in sh_plain

    # Multi-slot + user-space MPS isolates pipe/log dir per GPU, pins NUMA-local cores, and remaps client GPU to 0
    sh_mps = submit._render_single_gpu_run_sh(
        lease_id="lease-bbb",
        host="gpu-133",
        devs="1",
        checkout="/data/shared/checkouts/56103285de",
        out_dir="/data/shared/runs/unified/exp_mps",
        extra=["--steps", "100"],
        slot_idx=2,
        max_slots=4,
        use_mps=True,
    )
    assert "/tmp/nedo-mps-gpu1" in sh_mps
    assert "CUDA_VISIBLE_DEVICES=1 CUDA_MPS_PIPE_DIRECTORY=" in sh_mps
    assert "export CUDA_VISIBLE_DEVICES=0" in sh_mps
    assert "nvidia-cuda-mps-control <<< \"quit\"" in sh_mps
    assert f"taskset -c {submit._slot_cpu_affinity(1, 2)}" in sh_mps
    assert "trap cleanup EXIT INT TERM" in sh_mps

    # Disjoint NUMA-local cores for slots 0..3 on GPU 1 (NUMA 0) and GPU 4 (NUMA 1)
    assert len({submit._slot_cpu_affinity(1, s) for s in range(4)}) == 4
    assert submit._slot_cpu_affinity(1, 0).startswith(("0-", "8-"))
    assert int(submit._slot_cpu_affinity(4, 0).split("-")[0]) >= 32
