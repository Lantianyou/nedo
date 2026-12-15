"""Unit tests for scripts/cluster/gpu_run.py and sync_sha.sh --snapshot."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import threading
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CLUSTER_DIR = REPO_ROOT / "scripts" / "cluster"
if str(CLUSTER_DIR) not in sys.path:
    sys.path.insert(0, str(CLUSTER_DIR))

_SPEC = importlib.util.spec_from_file_location("nedo_cluster_gpu_run", CLUSTER_DIR / "gpu_run.py")
assert _SPEC and _SPEC.loader
gpu_run = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(gpu_run)


def test_candidate_slots_prioritize_eval_then_ddp_and_protect_latency() -> None:
    auto = gpu_run.candidate_slots("auto", include_latency=False)
    eval_only = gpu_run.candidate_slots("eval", include_latency=False)
    ddp_only = gpu_run.candidate_slots("ddp", include_latency=False)

    assert len(eval_only) == 6
    assert auto[: len(eval_only)] == eval_only
    assert auto[len(eval_only) :] == ddp_only
    assert ("solo0", "0") not in auto

    with_latency = gpu_run.candidate_slots("auto", include_latency=True)
    assert with_latency[-1] == ("solo0", "0")


def test_discover_free_slots_skips_busy_gpus_and_claimed_lanes(monkeypatch: pytest.MonkeyPatch) -> None:
    busy_map = {
        "gpu-130": {0, 1, 2, 3, 4, 5, 6},
        "gpu-131": {1},
        "gpu-133": {0, 1},
    }
    monkeypatch.setattr(gpu_run.submit, "_busy_gpu_indices", lambda host: set(busy_map[host]))

    def fake_ssh(host: str, cmd: str, *, check: bool = True) -> subprocess.CompletedProcess[str]:
        # lane3 has an active lock; lane2 has a queued training job targeting it.
        return subprocess.CompletedProcess(
            args=["ssh", host, cmd],
            returncode=0,
            stdout="lane3\n---\nlane2\n",
            stderr="",
        )

    monkeypatch.setattr(gpu_run.submit, "_ssh", fake_ssh)
    free = gpu_run.discover_free_slots(max_gpus=6, pool="auto")
    # Should pick free eval cards on scout0 (2,6) and scout1 (2,3), skip locked lane3 & queued lane2,
    # and then borrow gpu-130:7 from lane1.
    assert free == [
        ("scout0", "2"),
        ("scout0", "6"),
        ("scout1", "2"),
        ("scout1", "3"),
        ("lane1", "7"),
    ]


def test_build_exec_and_pytest_commands() -> None:
    assert gpu_run.build_exec_command(["scripts/bench_hoi.py", "probes"], python_exe="/py") == [
        "/py",
        "-u",
        "scripts/bench_hoi.py",
        "probes",
    ]
    assert gpu_run.build_exec_command(["-m", "nedo.cli", "--help"], python_exe="/py") == [
        "/py",
        "-u",
        "-m",
        "nedo.cli",
        "--help",
    ]
    assert gpu_run.build_exec_command(["python", "foo.py"], python_exe="/py") == ["/py", "-u", "foo.py"]
    assert gpu_run.build_exec_command(["nedo", "inspect", "x.pt"], python_exe="/py") == ["nedo", "inspect", "x.pt"]

    assert gpu_run.build_pytest_command(["-q", "tests/a.py"], python_exe="/py", has_pytest=True) == [
        "/py",
        "-m",
        "pytest",
        "-q",
        "tests/a.py",
    ]
    assert gpu_run.build_pytest_command(
        ["-q", "tests/a.py"], python_exe="/py", has_pytest=False, uv_bin="/usr/bin/uv", offline=True
    ) == [
        "/usr/bin/uv",
        "run",
        "--offline",
        "--no-project",
        "--python",
        "/py",
        "--with",
        "pytest",
        "--with",
        "hypothesis",
        "python",
        "-m",
        "pytest",
        "-q",
        "tests/a.py",
    ]
    assert gpu_run._split_exec_front_flags(["--pool", "eval", "-c", "print(1)"]) == (
        ["--pool", "eval"],
        ["-c", "print(1)"],
    )
    assert gpu_run._split_exec_front_flags(["--local", "--", "-m", "nedo.cli"]) == (
        ["--local"],
        ["-m", "nedo.cli"],
    )


def test_plan_pytest_shards_filters_cuda_and_sorts_lpt(tmp_path: Path) -> None:
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_small_cuda.py").write_text("import pytest\n@pytest.mark.cuda\ndef test_a(): pass\n")
    (tests_dir / "test_big_cuda.py").write_text("import pytest\n@pytest.mark.cuda\n" + ("# pad\n" * 100) + "def test_b(): pass\n")
    (tests_dir / "test_cpu_only.py").write_text("def test_c(): pass\n")

    flags, cuda_shards = gpu_run.plan_pytest_shards(["-q", "-m", "cuda and not slow"], repo_root=tmp_path, max_gpus=4)
    assert flags == ["-q", "-m", "cuda and not slow"]
    assert cuda_shards == [["tests/test_big_cuda.py"], ["tests/test_small_cuda.py"]]

    flags2, mixed_shards = gpu_run.plan_pytest_shards(["-q", "-m", "not slow"], repo_root=tmp_path, max_gpus=4)
    assert flags2 == ["-q", "-m", "not slow"]
    assert mixed_shards[:2] == [["tests/test_big_cuda.py"], ["tests/test_small_cuda.py"]]
    assert mixed_shards[2:] == [["tests/test_cpu_only.py"]]

    flags3, explicit = gpu_run.plan_pytest_shards(
        ["-q", "-k", "foo", "tests/test_big_cuda.py::test_b", "tests/test_cpu_only.py"],
        repo_root=tmp_path,
        max_gpus=4,
    )
    assert flags3 == ["-q", "-k", "foo"]
    assert explicit == [["tests/test_big_cuda.py::test_b"], ["tests/test_cpu_only.py"]]


def test_run_pytest_work_steals_handles_busy_and_deselected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gpu_run, "sync_checkout", lambda *, ref="HEAD", snapshot=True: "/data/shared/checkouts/deadbeef00")
    monkeypatch.setattr(
        gpu_run,
        "discover_free_slots",
        lambda max_gpus, *, pool="auto", include_latency=False: [("scout0", "2"), ("scout1", "2")][:max_gpus],
    )

    seen_calls: list[tuple[str, str, list[str]]] = []
    lock = threading.Lock()
    busy_once = {"fired": False}

    def fake_invoke(
        checkout: str,
        lane: str,
        dev: str,
        argv: list[str],
        *,
        is_pytest: bool,
        timeout: int,
        env: dict[str, str],
        stream: bool,
    ) -> tuple[int, str]:
        assert checkout == "/data/shared/checkouts/deadbeef00"
        assert is_pytest is True
        with lock:
            seen_calls.append((lane, dev, list(argv)))
            if lane == "scout0" and not busy_once["fired"]:
                busy_once["fired"] = True
                return gpu_run.BUSY_EXIT_CODE, "NEDO_GPU_RUN_BUSY gpu-131:2\n"
        target = argv[-1]
        if target.endswith("deselected.py"):
            return 5, "no tests ran in 0.01s\n"
        return 0, "3 passed in 0.12s\n"

    monkeypatch.setattr(gpu_run, "_invoke_remote_worker", fake_invoke)

    rc = gpu_run.main(["pytest", "--max-gpus", "2", "-q", "tests/a.py", "tests/b.py", "tests/deselected.py"])
    assert rc == 0
    ran_targets = {argv[-1] for _, _, argv in seen_calls}
    assert ran_targets == {"tests/a.py", "tests/b.py", "tests/deselected.py"}
    assert busy_once["fired"] is True


def test_sync_sha_snapshot_is_deterministic_and_leaves_worktree_untouched(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    script_dir = repo / "scripts" / "cluster"
    script_dir.mkdir(parents=True)
    sync_dst = script_dir / "sync_sha.sh"
    sync_dst.write_text((CLUSTER_DIR / "sync_sha.sh").read_text(encoding="utf-8"), encoding="utf-8")
    (repo / "a.txt").write_text("base\n", encoding="utf-8")

    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()

    git("init")
    git("config", "user.name", "tester")
    git("config", "user.email", "tester@example.com")
    git("add", ".")
    git("commit", "-m", "init")
    head_sha = git("rev-parse", "HEAD")

    # Clean tree resolves directly to HEAD.
    clean_sha = subprocess.check_output(
        ["bash", str(sync_dst), "--resolve-only", "--snapshot", "HEAD"], cwd=repo, text=True
    ).strip()
    assert clean_sha == head_sha

    # Dirty tree (modified tracked file + untracked file) produces a deterministic snapshot commit
    # without modifying HEAD, staging area, or git status.
    (repo / "a.txt").write_text("modified\n", encoding="utf-8")
    (repo / "new_untracked.py").write_text("X = 1\n", encoding="utf-8")
    status_before = git("status", "--porcelain")

    snap1 = subprocess.check_output(
        ["bash", str(sync_dst), "--resolve-only", "--snapshot", "HEAD"], cwd=repo, text=True
    ).strip()
    snap2 = subprocess.check_output(
        ["bash", str(sync_dst), "--resolve-only", "--snapshot", "HEAD"], cwd=repo, text=True
    ).strip()

    assert len(snap1) == 40
    assert snap1 != head_sha
    assert snap1 == snap2
    assert git("rev-parse", "HEAD") == head_sha
    assert git("status", "--porcelain") == status_before
    assert git("show", f"{snap1}:a.txt") == "modified"
    assert git("show", f"{snap1}:new_untracked.py") == "X = 1"


def test_sync_serializes_publish_for_one_sha_across_worktrees(tmp_path, monkeypatch):
    """Stop at the first remote operation, before any actual transfer."""
    import os

    repo = tmp_path / "repo"
    script = repo / "scripts" / "cluster" / "sync_sha.sh"
    script.parent.mkdir(parents=True)
    script.write_bytes((CLUSTER_DIR / "sync_sha.sh").read_bytes())
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(
        ["git", "-c", "user.name=test", "-c", "user.email=test@example.com", "commit", "--allow-empty", "-qm", "test"],
        cwd=repo,
        check=True,
    )
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    lock = repo / ".git" / "nedo-sync" / rev[:10]
    stub = tmp_path / "ssh"
    stub.write_text('#!/bin/sh\n[ -f "$LOCK" ] || exit 70\nflock -n "$LOCK" true && exit 71\nexit 72\n')
    stub.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    monkeypatch.setenv("LOCK", str(lock))
    assert subprocess.run(["bash", str(script), rev], cwd=repo).returncode == 72
    subprocess.run(["flock", "-n", str(lock), "true"], check=True)
