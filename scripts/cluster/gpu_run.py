#!/usr/bin/env python3
"""Cluster-first single-command GPU runner and parallel multi-GPU pytest sharder.

Default target is the 23-GPU RTX 4090 cluster (``gpu-130``, ``gpu-131``, ``gpu-133``)
rather than the local desktop GB10 (``alan``). Supports dirty worktrees via
content-addressed ephemeral snapshots (``sync_sha.sh --snapshot``) without touching
git HEAD, staging area, or working tree.

Usage:
  # Run any Python / pytest / shell command on 1 leased free cluster RTX 4090:
  .venv/bin/python scripts/cluster/gpu_run.py exec -- scripts/bench_hoi.py probes
  .venv/bin/python scripts/cluster/gpu_run.py exec -- -c "import torch; print(torch.cuda.get_device_name(0))"

  # Shard pytest across up to N free cluster RTX 4090s in parallel (work-stealing):
  .venv/bin/python scripts/cluster/gpu_run.py pytest -m "cuda and not slow"
  .venv/bin/python scripts/cluster/gpu_run.py pytest --max-gpus 12 tests/test_kernels.py tests/test_npco.py
"""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import fcntl
import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

CLUSTER_DIR = Path(__file__).resolve().parent
ROOT = CLUSTER_DIR.parents[1]
if str(CLUSTER_DIR) not in sys.path:
    sys.path.insert(0, str(CLUSTER_DIR))

import autobench  # noqa: E402
import submit  # noqa: E402

BUSY_EXIT_CODE = 75
BUSY_SENTINEL = "NEDO_GPU_RUN_BUSY"
REMOTE_PYTEST_PACKAGES: tuple[str, ...] = ("pytest", "hypothesis")
CUDA_MARKER_RE = re.compile(r"^\s*(?:@pytest\.mark\.cuda\b|pytestmark\s*=.*pytest\.mark\.cuda\b)", re.MULTILINE)
DEFAULT_UV_CANDIDATES: tuple[str, ...] = (
    "/home/alan/.local/bin/uv",
    "/usr/local/bin/uv",
)
_RESERVED_ENV_KEYS = frozenset({"CUDA_VISIBLE_DEVICES", "PYTHONPATH"})
_PYTEST_VALUE_FLAGS = frozenset(
    {
        "-m",
        "-k",
        "-o",
        "-c",
        "-n",
        "-W",
        "-p",
        "--tb",
        "--color",
        "--dist",
        "--maxfail",
        "--rootdir",
        "--basetemp",
        "--junitxml",
        "--durations",
        "--durations-min",
        "--confcutdir",
        "--ignore",
        "--ignore-glob",
        "--deselect",
        "--log-level",
        "--log-cli-level",
        "--capture",
        "--show-capture",
        "--timeout",
    }
)


def parse_env_overrides(items: list[str] | None) -> dict[str, str]:
    env: dict[str, str] = {}
    for raw in items or []:
        if "=" not in raw:
            raise ValueError(f"Invalid --env entry (expected KEY=VALUE): {raw!r}")
        key, val = raw.split("=", 1)
        key = key.strip()
        if not key or key in _RESERVED_ENV_KEYS:
            raise ValueError(f"Invalid or reserved --env key: {key!r}")
        env[key] = val
    return env


def candidate_slots(pool: str = "auto", *, include_latency: bool = False) -> list[tuple[str, str]]:
    """Return ordered ``(lane, dev)`` candidates: free eval/flex cards first, then DDP lanes."""
    if pool not in ("auto", "eval", "ddp"):
        raise ValueError(f"Unknown pool: {pool!r}")

    eval_slots = [
        (lane, dev)
        for lane, (host, devs, _) in submit.FLEX_LANES.items()
        for dev in devs.split(",")
        if f"{host}:{dev}" in submit.DEFAULT_EVAL_SLOTS
    ]
    ddp_order = ("lane3", "lane2", "lane1", "lane0")
    ddp_slots = [
        (lane, dev)
        for lane in ddp_order
        if lane in submit.DDP_LANES
        for dev in submit.DDP_LANES[lane][1].split(",")
    ]
    latency_slots = (
        [(lane, dev) for lane, (host, devs, _) in submit.FLEX_LANES.items() for dev in devs.split(",") if f"{host}:{dev}" == submit.LATENCY_SLOT]
        if include_latency
        else []
    )

    if pool == "eval":
        return eval_slots + latency_slots
    if pool == "ddp":
        return ddp_slots
    return eval_slots + ddp_slots + latency_slots


def discover_free_slots(
    max_gpus: int,
    *,
    pool: str = "auto",
    include_latency: bool = False,
) -> list[tuple[str, str]]:
    """Probe cluster nodes in parallel and return up to ``max_gpus`` unlocked free ``(lane, dev)`` slots."""
    candidates = candidate_slots(pool, include_latency=include_latency)
    if max_gpus <= 0 or not candidates:
        return []

    hosts = sorted({submit.ALL_LANES[lane][0] for lane, _ in candidates})

    def probe_host(host: str) -> set[int]:
        try:
            return submit._busy_gpu_indices(host)
        except (OSError, subprocess.SubprocessError):
            return set(range(submit.HOST_GPU_COUNTS[host]))

    def probe_claimed_lanes() -> set[str]:
        """Check active NFS lane locks and queued training buckets in one SSH round-trip."""
        try:
            proc = submit._ssh(
                submit.LOCK_HOST,
                (
                    f"for d in {shlex.quote(submit.LOCK_BASE)}/*.lock; do "
                    "[ -d \"$d\" ] && basename \"$d\" .lock; done; echo '---'; "
                    f"for b in {shlex.quote(submit.QUEUE_BASE)}/*; do "
                    "[ -d \"$b\" ] && ls -1 \"$b\"/*.json >/dev/null 2>&1 && basename \"$b\"; done"
                ),
                check=False,
            )
            if proc.returncode != 0:
                return set()
        except (OSError, subprocess.SubprocessError):
            return set()
        locks_part, _, queue_part = proc.stdout.partition("---")
        claimed = {ln.strip() for ln in locks_part.splitlines() if ln.strip()}
        queued_buckets = {ln.strip() for ln in queue_part.splitlines() if ln.strip()}
        if queued_buckets:
            for lane in submit.ALL_LANES:
                if any(b in queued_buckets for b in submit._queue_search_buckets_for_lane(lane)):
                    claimed.add(lane)
        return claimed

    with futures.ThreadPoolExecutor(max_workers=len(hosts) + 1) as ex:
        host_futs = {h: ex.submit(probe_host, h) for h in hosts}
        claimed_fut = ex.submit(probe_claimed_lanes)
        used = {h: fut.result() for h, fut in host_futs.items()}
        claimed_lanes = claimed_fut.result()

    free: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for lane, dev in candidates:
        if lane in claimed_lanes:
            continue
        host = submit.ALL_LANES[lane][0]
        if int(dev) in used[host]:
            continue
        key = (host, dev)
        if key in seen:
            continue
        seen.add(key)
        free.append((lane, dev))
        if len(free) >= max_gpus:
            break
    return free


def sync_checkout(*, ref: str = "HEAD", snapshot: bool = True) -> str:
    """Sync ref (or ephemeral dirty-worktree snapshot) to an immutable NFS checkout."""
    cmd = ["bash", str(submit.SYNC_SCRIPT)]
    if snapshot:
        cmd.append("--snapshot")
    cmd.append(ref)
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"sync_sha.sh failed (rc={proc.returncode}): {msg}")
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if not lines:
        raise RuntimeError("sync_sha.sh returned empty checkout path")
    return lines[-1]


def find_uv_bin() -> str | None:
    found = shutil.which("uv")
    if found:
        return found
    for cand in DEFAULT_UV_CANDIDATES:
        if Path(cand).is_file() and os.access(cand, os.X_OK):
            return cand
    return None


def build_pytest_command(
    pytest_args: list[str],
    *,
    python_exe: str = sys.executable,
    has_pytest: bool | None = None,
    uv_bin: str | None = None,
    offline: bool = True,
) -> list[str]:
    """Build pytest invocation, using cached ``uv --with pytest --with hypothesis`` when remote venv lacks them."""
    installed = (
        all(importlib.util.find_spec(pkg) is not None for pkg in REMOTE_PYTEST_PACKAGES)
        if has_pytest is None
        else has_pytest
    )
    if installed:
        return [python_exe, "-m", "pytest", *pytest_args]
    uv = uv_bin if uv_bin is not None else find_uv_bin()
    if not uv:
        raise RuntimeError("pytest/hypothesis not installed in remote venv and `uv` was not found")
    cmd = [uv, "run"]
    if offline:
        cmd.append("--offline")
    cmd.extend(["--no-project", "--python", python_exe])
    for pkg in REMOTE_PYTEST_PACKAGES:
        cmd.extend(["--with", pkg])
    cmd.extend(["python", "-m", "pytest", *pytest_args])
    return cmd


def build_exec_command(
    argv: list[str],
    *,
    python_exe: str = sys.executable,
    has_pytest: bool | None = None,
    uv_bin: str | None = None,
    offline_uv: bool = True,
) -> list[str]:
    """Normalize user command for cluster execution (Python scripts, modules, pytest, or shell bins)."""
    if not argv:
        raise ValueError("Empty command")
    head = argv[0]
    if head in ("pytest", ".venv/bin/pytest"):
        return build_pytest_command(
            argv[1:], python_exe=python_exe, has_pytest=has_pytest, uv_bin=uv_bin, offline=offline_uv
        )
    if head in ("python", "python3", ".venv/bin/python"):
        rest = argv[1:]
        if rest and rest[0] == "-u":
            return [python_exe, *rest]
        return [python_exe, "-u", *rest]
    if head in ("-m", "-c") or head.endswith(".py"):
        return [python_exe, "-u", *argv]
    return list(argv)


def _split_pytest_args(args: list[str]) -> tuple[list[str], list[str], str | None]:
    """Separate pytest flags from positional test targets and extract any ``-m`` marker expression."""
    flags: list[str] = []
    targets: list[str] = []
    marker: str | None = None
    i = 0
    while i < len(args):
        tok = args[i]
        if tok == "--":
            targets.extend(args[i + 1 :])
            break
        if tok == "-m" and i + 1 < len(args):
            marker = args[i + 1]
            flags.extend([tok, args[i + 1]])
            i += 2
            continue
        if tok.startswith("-m="):
            marker = tok[3:]
            flags.append(tok)
            i += 1
            continue
        if tok in _PYTEST_VALUE_FLAGS and i + 1 < len(args):
            flags.extend([tok, args[i + 1]])
            i += 2
            continue
        if tok.startswith("-"):
            flags.append(tok)
            i += 1
            continue
        targets.append(tok)
        i += 1
    return flags, targets, marker


def _is_cuda_only_marker(marker: str | None) -> bool:
    if not marker:
        return False
    low = marker.lower()
    return "cuda" in low and "not cuda" not in low


def _file_has_cuda_marker(path: Path) -> bool:
    try:
        return bool(CUDA_MARKER_RE.search(path.read_text(encoding="utf-8", errors="ignore")))
    except OSError:
        return False


def plan_pytest_shards(
    pytest_args: list[str],
    *,
    repo_root: Path = ROOT,
    max_gpus: int = 8,
) -> tuple[list[str], list[list[str]]]:
    """Plan balanced parallel pytest shards: LPT-ordered CUDA files (1/GPU) + chunked CPU files."""
    flags, explicit_targets, marker = _split_pytest_args(pytest_args)

    if explicit_targets:
        shards: list[list[str]] = []
        for target in explicit_targets:
            candidate = repo_root / target
            if "::" not in target and candidate.is_dir():
                dir_files = sorted(p.relative_to(repo_root).as_posix() for p in candidate.rglob("test_*.py"))
                shards.extend([[f] for f in dir_files])
            else:
                shards.append([target])
        return flags, shards

    tests_dir = repo_root / "tests"
    all_files = sorted(p for p in tests_dir.rglob("test_*.py") if p.is_file())
    if _is_cuda_only_marker(marker):
        cuda_files = [p for p in all_files if _file_has_cuda_marker(p)]
        # Largest files first (LPT heuristic) to minimize parallel tail latency.
        cuda_files.sort(key=lambda p: (-p.stat().st_size, p.as_posix()))
        return flags, [[p.relative_to(repo_root).as_posix()] for p in cuda_files]

    if marker and "not cuda" in marker.lower():
        cpu_files = [p.relative_to(repo_root).as_posix() for p in all_files]
        n_chunks = max(1, min(len(cpu_files), max_gpus))
        chunks: list[list[str]] = [[] for _ in range(n_chunks)]
        for idx, rel in enumerate(cpu_files):
            chunks[idx % n_chunks].append(rel)
        return flags, [c for c in chunks if c]

    # Mixed GPU + CPU suite (e.g. `just test-fast`): 1 GPU per CUDA file, chunk pure-CPU files.
    cuda_files = [p for p in all_files if _file_has_cuda_marker(p)]
    cpu_only = [p for p in all_files if not _file_has_cuda_marker(p)]
    cuda_files.sort(key=lambda p: (-p.stat().st_size, p.as_posix()))
    shards = [[p.relative_to(repo_root).as_posix()] for p in cuda_files]
    if cpu_only:
        cpu_only.sort(key=lambda p: (-p.stat().st_size, p.as_posix()))
        n_cpu_chunks = max(1, min(len(cpu_only), max(2, max_gpus // 2)))
        cpu_chunks: list[list[str]] = [[] for _ in range(n_cpu_chunks)]
        for idx, p in enumerate(cpu_only):
            cpu_chunks[idx % n_cpu_chunks].append(p.relative_to(repo_root).as_posix())
        shards.extend(c for c in cpu_chunks if c)
    return flags, shards


def _run_worker(request: dict[str, Any]) -> int:
    """Remote worker entrypoint: acquires non-blocking GPU lock, runs command, returns exit code."""
    lane = str(request["lane"])
    dev = str(request["dev"])
    argv = [str(x) for x in request["argv"]]
    is_pytest = bool(request.get("is_pytest", False))
    timeout = int(request.get("timeout", 1800))
    extra_env = dict(request.get("env") or {})

    if lane not in submit.ALL_LANES:
        print(f"[gpu-run] invalid lane: {lane}", file=sys.stderr)
        return 2
    host, devices, _ = submit.ALL_LANES[lane]
    if dev not in devices.split(","):
        print(f"[gpu-run] invalid device {dev} for lane {lane}", file=sys.stderr)
        return 2

    with Path(f"/tmp/nedo-autobench-{dev}.lock").open("a+") as gpu_lock:
        try:
            fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"{BUSY_SENTINEL} {host}:{dev} flock", file=sys.stderr, flush=True)
            return BUSY_EXIT_CODE

        if any(any((Path(submit.QUEUE_BASE) / b).glob("*.json")) for b in submit._queue_search_buckets_for_lane(lane)):
            print(f"{BUSY_SENTINEL} {host}:{dev} queued_training", file=sys.stderr, flush=True)
            return BUSY_EXIT_CODE
        if not autobench.available(dev, Path(submit._lane_lock_dir(lane))):
            print(f"{BUSY_SENTINEL} {host}:{dev} unavailable", file=sys.stderr, flush=True)
            return BUSY_EXIT_CODE

        venv_bin = str(Path(sys.executable).parent)
        env = {
            **os.environ,
            "PATH": f"{venv_bin}:{os.environ.get('PATH', '')}",
            "OMP_NUM_THREADS": "4",
            "PYTHONDONTWRITEBYTECODE": "1",
            **extra_env,
            "CUDA_VISIBLE_DEVICES": dev,
            "PYTHONPATH": str(ROOT / "src"),
        }

        def _make_cmd(offline_uv: bool) -> list[str]:
            if is_pytest:
                return build_pytest_command(argv, python_exe=sys.executable, offline=offline_uv)
            return build_exec_command(argv, python_exe=sys.executable, offline_uv=offline_uv)

        cmd = _make_cmd(offline_uv=True)
        # If running pytest via uv --offline and cache is cold on this host, warm once online.
        if (is_pytest or (argv and argv[0] in ("pytest", ".venv/bin/pytest"))) and not all(
            importlib.util.find_spec(pkg) is not None for pkg in REMOTE_PYTEST_PACKAGES
        ):
            uv_bin = find_uv_bin()
            if uv_bin:
                with_flags: list[str] = []
                for pkg in REMOTE_PYTEST_PACKAGES:
                    with_flags.extend(["--with", pkg])
                probe = subprocess.run(
                    [
                        uv_bin,
                        "run",
                        "--offline",
                        "--no-project",
                        "--python",
                        sys.executable,
                        *with_flags,
                        "python",
                        "-c",
                        "import pytest, hypothesis",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if probe.returncode != 0:
                    cmd = _make_cmd(offline_uv=False)

        try:
            proc = subprocess.run(cmd, cwd=ROOT, env=env, timeout=timeout, check=False)
            return int(proc.returncode)
        except subprocess.TimeoutExpired:
            print(f"\n[gpu-run] TIMEOUT after {timeout}s on {host}:{dev}", file=sys.stderr, flush=True)
            return 124


def _invoke_remote_worker(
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
    """Invoke ``gpu_run.py --_worker`` over SSH on the target slot."""
    host = submit.ALL_LANES[lane][0]
    payload = json.dumps(
        {
            "lane": lane,
            "dev": dev,
            "argv": argv,
            "is_pytest": is_pytest,
            "timeout": timeout,
            "env": env,
        }
    )
    remote_cmd = (
        f"cd {shlex.quote(checkout)} && "
        f"{shlex.quote(submit.REMOTE_PYTHON)} -u scripts/cluster/gpu_run.py --_worker"
    )
    ssh_cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, remote_cmd]
    if stream:
        proc = subprocess.run(ssh_cmd, input=payload, text=True, timeout=timeout + 60, check=False)
        return int(proc.returncode), ""
    proc = subprocess.run(
        ssh_cmd,
        input=payload,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=timeout + 60,
        check=False,
    )
    return int(proc.returncode), proc.stdout


def _should_use_local(flag_local: bool) -> bool:
    if flag_local:
        return True
    target = os.environ.get("NEDO_GPU_TARGET", "").strip().lower()
    return target == "local"


def run_exec(args: argparse.Namespace) -> int:
    argv = list(args.cmd)
    if argv and argv[0] == "--":
        argv = argv[1:]
    if not argv:
        raise SystemExit("Usage: gpu_run.py exec [options] -- <command...>")
    extra_env = parse_env_overrides(args.env)

    if _should_use_local(args.local):
        local_py = str(ROOT / ".venv" / "bin" / "python")
        py_exe = local_py if Path(local_py).is_file() else sys.executable
        cmd = build_exec_command(argv, python_exe=py_exe, has_pytest=True)
        env = {**os.environ, **extra_env, "PYTHONPATH": str(ROOT / "src")}
        proc = subprocess.run(cmd, cwd=ROOT, env=env, timeout=args.timeout, check=False)
        return int(proc.returncode)

    t0 = time.monotonic()
    checkout = args.checkout or (
        sync_checkout(ref=args.ref, snapshot=not args.no_snapshot)
        if not args.no_sync
        else _resolve_existing_checkout(args.ref)
    )
    sync_s = time.monotonic() - t0

    free = discover_free_slots(max_gpus=6, pool=args.pool, include_latency=args.include_latency)
    if not free:
        print(
            "[gpu-run] No free unlocked cluster GPU available right now (check `just status` or pass `--local`).",
            file=sys.stderr,
        )
        return 1

    for lane, dev in free:
        host = submit.ALL_LANES[lane][0]
        print(
            f"[gpu-run] {host}:{dev} ({lane}) | checkout={Path(checkout).name} (sync {sync_s:.1f}s)",
            file=sys.stderr,
            flush=True,
        )
        rc, _ = _invoke_remote_worker(
            checkout,
            lane,
            dev,
            argv,
            is_pytest=False,
            timeout=args.timeout,
            env=extra_env,
            stream=True,
        )
        if rc == BUSY_EXIT_CODE:
            print(f"[gpu-run] {host}:{dev} raced busy; trying next free cluster GPU...", file=sys.stderr, flush=True)
            continue
        return rc

    print("[gpu-run] All candidate cluster GPUs became busy concurrently; retry or check `just status`.", file=sys.stderr)
    return 1


def _resolve_existing_checkout(ref: str) -> str:
    full_sha = subprocess.check_output(
        ["bash", str(submit.SYNC_SCRIPT), "--resolve-only", ref], cwd=ROOT, text=True
    ).strip()
    return f"/data/shared/checkouts/{full_sha[:10]}"


def run_pytest(args: argparse.Namespace, pytest_args: list[str]) -> int:
    if pytest_args and pytest_args[0] == "--":
        pytest_args = pytest_args[1:]
    extra_env = parse_env_overrides(args.env)

    if _should_use_local(args.local):
        local_pytest = str(ROOT / ".venv" / "bin" / "pytest")
        cmd = [local_pytest, *pytest_args] if Path(local_pytest).is_file() else [sys.executable, "-m", "pytest", *pytest_args]
        env = {**os.environ, **extra_env, "PYTHONPATH": str(ROOT / "src")}
        proc = subprocess.run(cmd, cwd=ROOT, env=env, timeout=args.timeout, check=False)
        return int(proc.returncode)

    flags, shards = plan_pytest_shards(pytest_args, repo_root=ROOT, max_gpus=args.max_gpus)
    if not shards:
        print("[gpu-run] No matching test files found.", file=sys.stderr)
        return 5

    # Single shard fast-path: stream directly on 1 free RTX 4090.
    if len(shards) == 1:
        t0 = time.monotonic()
        checkout = args.checkout or (
            sync_checkout(ref=args.ref, snapshot=not args.no_snapshot)
            if not args.no_sync
            else _resolve_existing_checkout(args.ref)
        )
        sync_s = time.monotonic() - t0
        free = discover_free_slots(max_gpus=6, pool=args.pool, include_latency=args.include_latency)
        if not free:
            print("[gpu-run] No free unlocked cluster GPU available (check `just status` or pass `--local`).", file=sys.stderr)
            return 1
        shard_argv = [*flags, *shards[0]]
        for lane, dev in free:
            host = submit.ALL_LANES[lane][0]
            print(
                f"[gpu-run] pytest on {host}:{dev} ({lane}) | {shards[0][0]} | checkout={Path(checkout).name} (sync {sync_s:.1f}s)",
                file=sys.stderr,
                flush=True,
            )
            rc, _ = _invoke_remote_worker(
                checkout,
                lane,
                dev,
                shard_argv,
                is_pytest=True,
                timeout=args.timeout,
                env=extra_env,
                stream=True,
            )
            if rc == BUSY_EXIT_CODE:
                continue
            return rc
        return 1

    t_start = time.monotonic()
    checkout = args.checkout or (
        sync_checkout(ref=args.ref, snapshot=not args.no_snapshot)
        if not args.no_sync
        else _resolve_existing_checkout(args.ref)
    )
    sync_s = time.monotonic() - t_start

    wanted_gpus = min(len(shards), max(1, int(args.max_gpus)))
    free = discover_free_slots(max_gpus=wanted_gpus, pool=args.pool, include_latency=args.include_latency)
    if not free:
        print("[gpu-run] No free unlocked cluster GPU available (check `just status` or pass `--local`).", file=sys.stderr)
        return 1

    exitfirst = any(f in ("-x", "--exitfirst") for f in flags)
    slot_names = [f"{submit.ALL_LANES[lane][0]}:{dev}" for lane, dev in free]
    print(
        f"[gpu-run] pytest {len(shards)} shards across {len(free)} cluster GPUs "
        f"({', '.join(slot_names)}) | checkout={Path(checkout).name} (sync {sync_s:.1f}s)",
        file=sys.stderr,
        flush=True,
    )

    pending: deque[int] = deque(range(len(shards)))
    available_slots: deque[tuple[str, str]] = deque(free)
    running: dict[futures.Future[tuple[int, str, float]], tuple[int, tuple[str, str]]] = {}
    results: dict[int, dict[str, Any]] = {}
    stop_new = False

    def run_shard(shard_idx: int, slot: tuple[str, str]) -> tuple[int, str, float]:
        lane, dev = slot
        t_s = time.monotonic()
        rc, out = _invoke_remote_worker(
            checkout,
            lane,
            dev,
            [*flags, *shards[shard_idx]],
            is_pytest=True,
            timeout=args.timeout,
            env=extra_env,
            stream=False,
        )
        return rc, out, time.monotonic() - t_s

    with futures.ThreadPoolExecutor(max_workers=len(free)) as ex:
        while pending or running:
            while pending and available_slots and not stop_new:
                idx = pending.popleft()
                slot = available_slots.popleft()
                running[ex.submit(run_shard, idx, slot)] = (idx, slot)

            if not running:
                break

            done, _ = futures.wait(list(running), return_when=futures.FIRST_COMPLETED)
            for fut in done:
                idx, slot = running.pop(fut)
                host_slot = f"{submit.ALL_LANES[slot[0]][0]}:{slot[1]}"
                label = shards[idx][0] if len(shards[idx]) == 1 else f"{shards[idx][0]} (+{len(shards[idx]) - 1})"
                try:
                    rc, out, elapsed = fut.result()
                except Exception as exc:
                    results[idx] = {"rc": 1, "slot": host_slot, "label": label, "elapsed": 0.0, "out": f"{exc}\n"}
                    available_slots.append(slot)
                    if exitfirst:
                        stop_new = True
                    continue

                if rc == BUSY_EXIT_CODE:
                    # Slot raced busy; requeue shard and retire that slot.
                    pending.appendleft(idx)
                    print(f"[gpu-run] BUSY {host_slot} -> requeuing {label}", file=sys.stderr, flush=True)
                    if not available_slots and not running:
                        refreshed = discover_free_slots(
                            max_gpus=min(len(pending), wanted_gpus),
                            pool=args.pool,
                            include_latency=args.include_latency,
                        )
                        available_slots.extend(refreshed)
                        if not available_slots:
                            results[idx] = {
                                "rc": 1,
                                "slot": host_slot,
                                "label": label,
                                "elapsed": elapsed,
                                "out": "All cluster GPUs became busy concurrently.\n",
                            }
                            stop_new = True
                    continue

                available_slots.append(slot)
                results[idx] = {"rc": rc, "slot": host_slot, "label": label, "elapsed": elapsed, "out": out}
                summary_line = _last_nonempty_line(out)
                tag = "PASS" if rc == 0 else ("SKIP" if rc == 5 else f"FAIL(rc={rc})")
                print(
                    f"[gpu-run] {tag:<10} {host_slot:<10} {elapsed:5.1f}s  {label}"
                    + (f"  | {summary_line}" if summary_line else ""),
                    file=sys.stderr,
                    flush=True,
                )
                if rc not in (0, 5) and exitfirst:
                    stop_new = True

    wall_s = time.monotonic() - t_start
    failed = [results[i] for i in sorted(results) if results[i]["rc"] not in (0, 5)]
    passed = [results[i] for i in sorted(results) if results[i]["rc"] == 0]
    deselected = [results[i] for i in sorted(results) if results[i]["rc"] == 5]

    if failed:
        print("\n=== FAILED SHARDS ===", flush=True)
        for item in failed:
            print(f"\n--- {item['label']} ({item['slot']}, rc={item['rc']}, {item['elapsed']:.1f}s) ---", flush=True)
            print(item["out"].rstrip(), flush=True)

    print(
        f"[gpu-run] DONE in {wall_s:.1f}s (sync {sync_s:.1f}s) | "
        f"passed={len(passed)} deselected={len(deselected)} failed={len(failed)} | gpus={len(free)}",
        file=sys.stderr,
        flush=True,
    )

    if failed:
        return int(failed[0]["rc"]) or 1
    if not passed and deselected:
        return 5
    if pending:
        return 1
    return 0


def _last_nonempty_line(text: str) -> str:
    for line in reversed(text.splitlines()):
        stripped = line.strip()
        if stripped:
            return stripped[:120]
    return ""


def _add_common_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--pool", choices=("auto", "eval", "ddp"), default="auto", help="GPU pool (default: auto)")
    parser.add_argument("--ref", default="HEAD", help="Git ref / jj revset to sync (default: HEAD)")
    parser.add_argument("--no-snapshot", action="store_true", help="Sync only committed ref instead of dirty snapshot")
    parser.add_argument("--no-sync", action="store_true", help="Skip sync_sha.sh (checkout must already exist)")
    parser.add_argument("--checkout", default=None, help="Explicit remote checkout path on NFS")
    parser.add_argument("--timeout", type=int, default=1800, help="Per-invocation timeout in seconds")
    parser.add_argument("--env", action="append", default=[], help="Extra KEY=VALUE env var (repeatable)")
    parser.add_argument("--include-latency", action="store_true", help="Allow borrowing solo0 latency GPU")
    parser.add_argument("--local", action="store_true", help="Run on local host instead of cluster")


_EXEC_VALUE_FLAGS = frozenset({"--pool", "--ref", "--checkout", "--timeout", "--env"})
_EXEC_BOOL_FLAGS = frozenset({"--no-snapshot", "--no-sync", "--include-latency", "--local"})


def _split_exec_front_flags(tokens: list[str]) -> tuple[list[str], list[str]]:
    """Split leading ``gpu_run.py exec`` options from the target command without requiring ``--``."""
    opts: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "--":
            return opts, tokens[i + 1 :]
        if tok in ("-h", "--help"):
            opts.append(tok)
            i += 1
            continue
        if tok in _EXEC_BOOL_FLAGS:
            opts.append(tok)
            i += 1
            continue
        if tok in _EXEC_VALUE_FLAGS and i + 1 < len(tokens):
            opts.extend([tok, tokens[i + 1]])
            i += 2
            continue
        if any(tok.startswith(f"{flag}=") for flag in _EXEC_VALUE_FLAGS):
            opts.append(tok)
            i += 1
            continue
        return opts, tokens[i:]
    return opts, []


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] == "--_worker":
        return _run_worker(json.loads(sys.stdin.read()))

    ap = argparse.ArgumentParser(description="Cluster-first GPU runner & parallel multi-GPU pytest sharder")
    sub = ap.add_subparsers(dest="mode", required=True)

    p_exec = sub.add_parser("exec", help="Run a single command on 1 free cluster RTX 4090")
    _add_common_flags(p_exec)
    p_exec.add_argument("cmd", nargs=argparse.REMAINDER, help="Command to execute on the cluster GPU")

    p_pytest = sub.add_parser("pytest", help="Run pytest sharded across free cluster RTX 4090s in parallel")
    _add_common_flags(p_pytest)
    p_pytest.add_argument("--max-gpus", type=int, default=8, help="Max cluster GPUs to shard across (default: 8)")

    if raw and raw[0] == "pytest":
        ns, extra = ap.parse_known_args(raw)
        return run_pytest(ns, extra)

    if raw and raw[0] == "exec":
        opts, cmd = _split_exec_front_flags(raw[1:])
        ns = ap.parse_args(["exec", *opts])
        ns.cmd = cmd
        return run_exec(ns)

    ns = ap.parse_args(raw)
    if ns.mode == "exec":
        return run_exec(ns)
    return run_pytest(ns, [])


if __name__ == "__main__":
    raise SystemExit(main())
