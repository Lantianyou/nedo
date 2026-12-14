"""Run arbitrary manifest-defined GPU experiments on leased cluster slots with work stealing.

Unlike ``sweep.py`` (single-factor UnifiedSolver diagnostics), ``batch_run.py`` executes
any repo-relative Python script or module across up to 22 free GPUs using event-driven
work stealing (``FIRST_COMPLETED``). It never requires all points to fit in one gang wave:
if 12 GPUs are free for 40 points, 12 launch immediately and each finished GPU pulls the next
point until drained.

Manifest formats (JSON):
  1. Array of point specs:
       [{"name": "a0_s41", "script": "research/mslopt/batched.py", "args": ["--variant", "a0"]}]
  2. Object with shared defaults:
       {
         "name": "mslopt_warm",
         "script": "research/mslopt/batched.py",
         "common_args": ["--inputs", "/data/shared/assets/tiny_nedo_ref"],
         "out_flag": "--out",
         "env": {"OMP_NUM_THREADS": "2"},
         "timeout": 600,
         "points": [{"name": "a0_s41", "args": ["--variant", "a0"]}]
       }

Each point may set ``script`` (repo-relative ``.py``) or ``module`` (dotted Python module).
Argument placeholders ``{out}``, ``{name}``, and ``{slot}`` are expanded on the worker.
If ``{out}`` is not present and ``out_flag`` (default ``--out``; set ``null`` to disable)
is not already supplied, ``[out_flag, <point_dir>]`` is appended automatically.
"""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import fcntl
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

CLUSTER_DIR = Path(__file__).resolve().parent
ROOT = CLUSTER_DIR.parents[1]
if str(CLUSTER_DIR) not in sys.path:
    sys.path.insert(0, str(CLUSTER_DIR))

import board  # noqa: E402
import submit  # noqa: E402
import sweep  # noqa: E402
from autobench import available, publish  # noqa: E402
from preflight import digest, valid_name  # noqa: E402

STORE = Path("/data/shared/runs/unified/batch")
EVENT_PREFIX = "NEDO_BATCH_EVENT "
_MODULE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$")
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_RESERVED_ENV_KEYS = frozenset({"CUDA_VISIBLE_DEVICES", "PYTHONPATH"})


def _validate_script_path(raw: str) -> str:
    if not isinstance(raw, str) or not raw.strip() or raw.startswith("/"):
        raise ValueError(f"Script path must be repo-relative: {raw!r}")
    norm = Path(raw)
    if norm.is_absolute() or ".." in norm.parts or norm.suffix != ".py":
        raise ValueError(f"Invalid repo-relative Python script path: {raw!r}")
    return norm.as_posix()


def _validate_module(raw: str) -> str:
    if not isinstance(raw, str) or not _MODULE_RE.fullmatch(raw):
        raise ValueError(f"Invalid Python module name: {raw!r}")
    return raw


def _validate_env(raw: Any) -> dict[str, str]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError("env must be a JSON object mapping string keys to string values")
    cleaned: dict[str, str] = {}
    for k, v in raw.items():
        if not isinstance(k, str) or not _ENV_KEY_RE.fullmatch(k) or not isinstance(v, str):
            raise ValueError(f"Invalid env entry {k!r}={v!r}")
        if k in _RESERVED_ENV_KEYS:
            raise ValueError(f"Reserved env key cannot be overridden: {k}")
        cleaned[k] = v
    return cleaned


def _validate_args(raw: Any) -> list[str]:
    if raw is None:
        return []
    if not isinstance(raw, list) or not all(isinstance(a, str) for a in raw):
        raise ValueError("args/common_args must be a JSON array of strings")
    return list(raw)


def _validate_out_flag(raw: Any) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.startswith("-") or any(ch.isspace() for ch in raw):
        raise ValueError(f"Invalid out_flag: {raw!r}")
    return raw


def _is_worktree_dirty(repo_root: Path = ROOT) -> bool:
    """Return True when the local git working tree has uncommitted or untracked non-ignored files."""
    proc = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return False
    return bool(proc.stdout.strip())


def _kill_process_group(proc: subprocess.Popen[Any]) -> None:
    """Terminate a spawned subprocess group cleanly, escalating to SIGKILL if needed."""
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=5.0)


def load_manifest(
    path: Path,
    *,
    default_timeout: int = 600,
    default_stall_timeout: int | None = None,
    name_override: str | None = None,
) -> dict[str, Any]:
    """Load, validate, and normalize a batch manifest into canonical form."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        top: dict[str, Any] = {"points": raw}
    elif isinstance(raw, dict) and isinstance(raw.get("points"), list):
        top = raw
    else:
        raise ValueError("Manifest must be a JSON list of points or an object with a 'points' list")

    raw_points = top["points"]
    if not raw_points:
        raise ValueError("Manifest must contain at least one point")

    batch_name = valid_name(name_override or str(top.get("name") or path.stem))
    top_script = _validate_script_path(top["script"]) if top.get("script") is not None else None
    top_module = _validate_module(top["module"]) if top.get("module") is not None else None
    if top_script and top_module:
        raise ValueError("Manifest defaults cannot set both 'script' and 'module'")
    common_args = _validate_args(top.get("common_args"))
    top_env = _validate_env(top.get("env"))
    top_out_flag = _validate_out_flag(top["out_flag"]) if "out_flag" in top else "--out"
    top_timeout = int(top.get("timeout", default_timeout))
    if not (1 <= top_timeout <= 14400):
        raise ValueError(f"Invalid default timeout {top_timeout}; expected 1..14400 seconds")
    top_stall_raw = top.get("stall_timeout", default_stall_timeout)
    top_stall_timeout = None if top_stall_raw is None else int(top_stall_raw)
    if top_stall_timeout is not None and not (1 <= top_stall_timeout <= 14400):
        raise ValueError(f"Invalid default stall_timeout {top_stall_timeout}; expected 1..14400 seconds")

    seen: set[str] = set()
    points: list[dict[str, Any]] = []
    for idx, entry in enumerate(raw_points):
        if not isinstance(entry, dict):
            raise ValueError(f"Point #{idx} must be a JSON object")
        name = valid_name(str(entry["name"]))
        if name in seen:
            raise ValueError(f"Duplicate point name: {name}")
        seen.add(name)

        script = _validate_script_path(entry["script"]) if entry.get("script") is not None else None
        module = _validate_module(entry["module"]) if entry.get("module") is not None else None
        if script and module:
            raise ValueError(f"Point {name} cannot set both 'script' and 'module'")
        if not script and not module:
            script, module = top_script, top_module
        if not script and not module:
            raise ValueError(f"Point {name} must specify 'script' or 'module'")

        pt_args = [*common_args, *_validate_args(entry.get("args"))]
        pt_env = {**top_env, **_validate_env(entry.get("env"))}
        out_flag = _validate_out_flag(entry["out_flag"]) if "out_flag" in entry else top_out_flag
        timeout = int(entry.get("timeout", top_timeout))
        if not (1 <= timeout <= 14400):
            raise ValueError(f"Point {name} timeout {timeout} out of bounds (1..14400)")
        pt_stall_raw = entry.get("stall_timeout", top_stall_timeout)
        stall_timeout = None if pt_stall_raw is None else int(pt_stall_raw)
        if stall_timeout is not None and not (1 <= stall_timeout <= timeout):
            raise ValueError(
                f"Point {name} stall_timeout {stall_timeout} out of bounds (1..{timeout})"
            )

        pt_record: dict[str, Any] = {
            "name": name,
            "script": script,
            "module": module,
            "args": pt_args,
            "env": pt_env,
            "out_flag": out_flag,
            "timeout": timeout,
        }
        if stall_timeout is not None:
            pt_record["stall_timeout"] = stall_timeout
        points.append(pt_record)

    return {"name": batch_name, "points": points}


def build_point_command(point: dict[str, Any], out_dir: Path, slot: str, *, python_exe: str = sys.executable) -> list[str]:
    """Build the worker subprocess argv with placeholder substitution and optional out_flag."""
    mapping = {"out": str(out_dir), "name": str(point["name"]), "slot": slot}
    had_out_placeholder = any("{out}" in arg for arg in point["args"])
    rendered_args = [
        arg.replace("{out}", mapping["out"]).replace("{name}", mapping["name"]).replace("{slot}", mapping["slot"])
        for arg in point["args"]
    ]
    out_flag = point.get("out_flag")
    if out_flag and not had_out_placeholder:
        has_flag = any(a == out_flag or a.startswith(f"{out_flag}=") for a in rendered_args)
        if not has_flag:
            rendered_args.extend([out_flag, str(out_dir)])

    if point.get("module"):
        return [python_exe, "-u", "-m", str(point["module"]), *rendered_args]
    return [python_exe, "-u", str(point["script"]), *rendered_args]


def _parse_worker_event(stdout: str) -> dict[str, Any] | None:
    for line in reversed(stdout.splitlines()):
        if line.startswith(EVENT_PREFIX):
            return json.loads(line[len(EVENT_PREFIX) :])
    return None


def worker(request: dict[str, Any]) -> dict[str, Any]:
    """Execute one manifest point on a leased remote GPU with non-blocking lock hygiene."""
    lane = str(request["lane"])
    dev = str(request["dev"])
    plan = request["plan"]
    index = int(request["index"])
    store = Path(str(request.get("store") or STORE))
    force = bool(request.get("force", False))

    if lane not in submit.ALL_LANES or lane == "solo0":
        raise ValueError(f"Invalid batch lane: {lane}")
    host, devices, _ = submit.ALL_LANES[lane]
    if dev not in devices.split(","):
        raise ValueError(f"Invalid device {dev} for lane {lane}")

    sha_file = ROOT / ".nedo_sha"
    if not sha_file.is_file() or sha_file.read_text(encoding="utf-8").strip() != plan["sha"]:
        raise ValueError(f"Worker checkout SHA mismatch under {ROOT}")

    point = plan["points"][index]
    if point.get("script") and not (ROOT / point["script"]).is_file():
        raise FileNotFoundError(f"Script not found in checkout: {point['script']}")

    job = str(plan["job"])
    job_dir = store / job
    out = job_dir / point["name"]
    out.mkdir(parents=True, exist_ok=True)
    exit_path = out / "exit.json"

    with (out / "lease").open("a+") as job_lock, Path(f"/tmp/nedo-autobench-{dev}.lock").open("a+") as gpu_lock:
        try:
            fcntl.flock(job_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if exit_path.is_file() and not force:
                cached = json.loads(exit_path.read_text(encoding="utf-8"))
                if cached.get("rc") == 0 and cached.get("job") == job and cached.get("name") == point["name"]:
                    return {**cached, "cached": True}
            fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {"busy": True, "name": point["name"], "slot": f"{host}:{dev}"}

        if any(any((Path(submit.QUEUE_BASE) / b).glob("*.json")) for b in submit._queue_search_buckets_for_lane(lane)):
            return {"busy": True, "name": point["name"], "slot": f"{host}:{dev}"}
        if not available(dev, Path(submit._lane_lock_dir(lane))):
            return {"busy": True, "name": point["name"], "slot": f"{host}:{dev}"}

        slot = f"{host}:{dev}"
        command = build_point_command(point, out, slot, python_exe=sys.executable)
        env = {
            **os.environ,
            "OMP_NUM_THREADS": "2",
            "PYTHONDONTWRITEBYTECODE": "1",
            **point.get("env", {}),
            "CUDA_VISIBLE_DEVICES": dev,
            "PYTHONPATH": str(ROOT / "src"),
        }
        publish(
            out / "metadata.json",
            {
                "job": job,
                "name": point["name"],
                "sha": plan["sha"],
                "slot": slot,
                "command": command,
                "started": time.time(),
            },
        )
        start = time.monotonic()
        timed_out = False
        stalled = False
        point_timeout = int(point["timeout"])
        stall_timeout = point.get("stall_timeout")
        stall_limit = None if stall_timeout is None else float(stall_timeout)
        with (out / "run.log").open("w", encoding="utf-8") as log_file:
            proc = subprocess.Popen(
                command,
                cwd=ROOT,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
            last_output_ts = start
            last_size = 0
            deadline = start + float(point_timeout)
            rc = 1
            while True:
                now = time.monotonic()
                remaining = deadline - now
                if remaining <= 0.0:
                    timed_out = True
                    rc = 124
                    _kill_process_group(proc)
                    log_file.write(f"\n[batch_run] TIMEOUT after {point_timeout}s\n")
                    log_file.flush()
                    break
                if stall_limit is not None:
                    cur_size = os.fstat(log_file.fileno()).st_size
                    if cur_size > last_size:
                        last_size = cur_size
                        last_output_ts = now
                    elif (now - last_output_ts) >= stall_limit:
                        stalled = True
                        timed_out = True
                        rc = 124
                        _kill_process_group(proc)
                        log_file.write(
                            f"\n[batch_run] STALLED (no log output for {int(stall_limit)}s)\n"
                        )
                        log_file.flush()
                        break
                    wait_step = min(remaining, max(0.05, min(1.0, stall_limit / 4.0)))
                else:
                    wait_step = remaining
                try:
                    rc = int(proc.wait(timeout=wait_step))
                    break
                except subprocess.TimeoutExpired:
                    continue
        elapsed_s = round(time.monotonic() - start, 3)
        tail = ""
        if rc != 0 and (out / "run.log").is_file():
            tail = (out / "run.log").read_text(encoding="utf-8", errors="replace")[-1200:]
        event: dict[str, Any] = {
            "job": job,
            "name": point["name"],
            "slot": slot,
            "path": str(out),
            "rc": rc,
            "timed_out": timed_out,
            "stalled": stalled,
            "elapsed_s": elapsed_s,
            "finished": time.time(),
            "cached": False,
        }
        if tail:
            event["tail"] = tail
        publish(exit_path, event)
        return event


def reattach_worker(job_dir: Path, point_name: str, expected_job: str) -> dict[str, Any]:
    """Wait on the remote point's ``lease`` flock (no polling) and return its ``exit.json``."""
    out = job_dir / point_name
    lease_path = out / "lease"
    exit_path = out / "exit.json"
    if not lease_path.is_file():
        raise FileNotFoundError(f"No lease file found to reattach at {lease_path}")
    with lease_path.open("a+") as job_lock:
        fcntl.flock(job_lock, fcntl.LOCK_EX)
        if not exit_path.is_file():
            raise FileNotFoundError(f"Worker released lease without writing {exit_path}")
        event = json.loads(exit_path.read_text(encoding="utf-8"))
        if event.get("job") != expected_job or event.get("name") != point_name:
            raise ValueError(
                f"exit.json mismatch at {exit_path}: expected ({expected_job}, {point_name}), "
                f"got ({event.get('job')}, {event.get('name')})"
            )
        return {**event, "reattached": True}


def _reattach_remote_worker(
    host: str,
    checkout: str,
    job_dir: Path,
    point_name: str,
    expected_job: str,
    timeout_s: int,
) -> dict[str, Any] | None:
    cmd = shlex.join(
        [
            "timeout",
            "--kill-after=10s",
            str(timeout_s + 30),
            submit.REMOTE_PYTHON,
            "-u",
            "scripts/cluster/batch_run.py",
            "--reattach",
            str(job_dir),
            point_name,
            expected_job,
        ]
    )
    remote_cmd = f"cd {shlex.quote(checkout)} && {cmd}"
    proc = subprocess.run(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            "-o",
            "ServerAliveInterval=20",
            "-o",
            "ServerAliveCountMax=3",
            host,
            remote_cmd,
        ],
        capture_output=True,
        text=True,
        timeout=timeout_s + 90,
        check=False,
    )
    return _parse_worker_event(proc.stdout)


def _run_remote_worker(
    host: str,
    checkout: str,
    request: dict[str, Any],
    timeout_s: int,
    *,
    max_reattach: int = 3,
    reattach_backoff_s: float = 5.0,
) -> dict[str, Any]:
    cmd = shlex.join(
        [
            "nohup",
            "timeout",
            "--kill-after=10s",
            str(timeout_s + 30),
            submit.REMOTE_PYTHON,
            "-u",
            "scripts/cluster/batch_run.py",
            "--worker",
            json.dumps(request),
        ]
    )
    # Refresh NFS parent directory cache before cd as belt-and-suspenders against negative dentry cache.
    # Detach stdin from SSH and ignore SIGHUP so transient SSH drops never kill in-flight GPU jobs.
    remote_cmd = f"ls -A /data/shared/checkouts >/dev/null 2>&1 || true; cd {shlex.quote(checkout)} && {cmd} </dev/null"
    proc = subprocess.run(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            "-o",
            "ServerAliveInterval=20",
            "-o",
            "ServerAliveCountMax=3",
            host,
            remote_cmd,
        ],
        capture_output=True,
        text=True,
        timeout=timeout_s + 90,
        check=False,
    )
    event = _parse_worker_event(proc.stdout)
    if event is not None:
        return event

    # SSH transport drops (rc=255) leave the detached remote worker running under `lease`.
    # Re-attach via blocking flock wait rather than misreporting failure or duplicating work.
    if proc.returncode == 255 and max_reattach > 0:
        plan = request["plan"]
        point_name = str(plan["points"][int(request["index"])]["name"])
        expected_job = str(plan["job"])
        job_dir = Path(str(request.get("store") or STORE)) / expected_job
        waiter = threading.Event()
        for attempt in range(max_reattach):
            if attempt > 0 and reattach_backoff_s > 0.0:
                waiter.wait(reattach_backoff_s)
            recovered = _reattach_remote_worker(
                host, checkout, job_dir, point_name, expected_job, timeout_s
            )
            if recovered is not None:
                return recovered

    detail = (proc.stdout + "\n" + proc.stderr).strip()[-1800:]
    raise RuntimeError(f"{host} worker exited {proc.returncode} without event: {detail}")


def _fetch_existing_results(job_dir: Path, point_names: list[str]) -> dict[str, dict[str, Any]]:
    """Create the shared job directory once before fan-out and discover completed points."""
    script = (
        "import json, pathlib, sys\n"
        "base = pathlib.Path(sys.argv[1])\n"
        "base.mkdir(parents=True, exist_ok=True)\n"
        "names = json.loads(sys.argv[2])\n"
        "found = {}\n"
        "for n in names:\n"
        "  p = base / n / 'exit.json'\n"
        "  if p.is_file():\n"
        "    try:\n"
        "      d = json.loads(p.read_text())\n"
        "      if d.get('rc') == 0 and not d.get('timed_out') and not d.get('stalled'):\n"
        "        found[n] = {**d, 'cached': True}\n"
        "    except Exception:\n"
        "      pass\n"
        "print(json.dumps(found))\n"
    )
    cmd = shlex.join([submit.REMOTE_PYTHON, "-c", script, str(job_dir), json.dumps(point_names)])
    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", submit.LOCK_HOST, cmd],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        raise RuntimeError(f"cannot prepare batch directory {job_dir}: {proc.stderr.strip()}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _write_remote_summary(job_dir: Path, report: dict[str, Any]) -> None:
    """Persist summary.json and results.jsonl atomically to NFS on LOCK_HOST."""
    script = (
        "import json, os, pathlib, sys\n"
        "base = pathlib.Path(sys.argv[1])\n"
        "base.mkdir(parents=True, exist_ok=True)\n"
        "report = json.loads(sys.stdin.read())\n"
        "for fname, content in [\n"
        "  ('summary.json', json.dumps(report, indent=2) + '\\n'),\n"
        "  ('results.jsonl', ''.join(json.dumps(r) + '\\n' for r in report.get('results', []))),\n"
        "]:\n"
        "  tmp = base / f'{fname}.{os.getpid()}.tmp'\n"
        "  tmp.write_text(content, encoding='utf-8')\n"
        "  tmp.replace(base / fname)\n"
    )
    cmd = shlex.join([submit.REMOTE_PYTHON, "-c", script, str(job_dir)])
    subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", submit.LOCK_HOST, cmd],
        input=json.dumps(report),
        text=True,
        timeout=30,
        check=True,
    )


def _stream_tar_subset(job_dir: Path, dest_dir: Path, members: list[str]) -> None:
    if not members:
        return
    dest_dir.mkdir(parents=True, exist_ok=True)
    quoted_members = " ".join(shlex.quote(m) for m in members)
    remote_tar = (
        f"cd {shlex.quote(str(job_dir))} && "
        "tar -czf - --ignore-failed-read --exclude='*.pt' --exclude='*.pth' "
        f"--exclude='*.ckpt' --exclude='*.safetensors' {quoted_members}"
    )
    ssh_proc = subprocess.Popen(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", submit.LOCK_HOST, remote_tar],
        stdout=subprocess.PIPE,
    )
    try:
        tar_proc = subprocess.run(
            ["tar", "-C", str(dest_dir), "-xzf", "-"],
            stdin=ssh_proc.stdout,
            check=True,
        )
        assert tar_proc.returncode == 0
    finally:
        if ssh_proc.stdout:
            ssh_proc.stdout.close()
        ssh_rc = ssh_proc.wait()
        if ssh_rc != 0:
            raise RuntimeError(f"Artifact stream from {submit.LOCK_HOST}:{job_dir} failed (exit {ssh_rc})")


def collect_artifacts(
    job_dir: Path,
    dest_dir: Path,
    *,
    succeeded_names: list[str] | None = None,
    failed_names: list[str] | None = None,
) -> Path:
    """Mirror lightweight job artifacts (excluding checkpoints) from NFS to a local directory.

    When ``succeeded_names`` / ``failed_names`` are supplied, ONLY clean ``rc == 0`` (non-timed-out)
    points are mirrored into ``dest_dir/`` alongside top-level ``summary.json`` and ``results.jsonl``;
    failed or timed-out points are quarantined under ``dest_dir/_failed/`` so downstream evaluators
    cannot accidentally ingest partial outputs.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    if succeeded_names is None and failed_names is None:
        _stream_tar_subset(job_dir, dest_dir, ["."])
        return dest_dir

    clean_members = ["summary.json", "results.jsonl", *(succeeded_names or [])]
    _stream_tar_subset(job_dir, dest_dir, clean_members)
    if failed_names:
        _stream_tar_subset(job_dir, dest_dir / "_failed", list(failed_names))
    return dest_dir


def dispatch(
    manifest_path: Path,
    *,
    ref: str = "HEAD",
    task_parent: str | None = None,
    name_override: str | None = None,
    max_gpus: int = 22,
    pool: str = "auto",
    timeout: int = 600,
    stall_timeout: int | None = None,
    replicate: str = "",
    sync: bool = True,
    snapshot: bool = False,
    allow_dirty_head: bool = False,
    force: bool = False,
    fail_fast: bool = False,
    dry_run: bool = False,
    store: Path = STORE,
    collect_dir: Path | None = None,
    no_board: bool = False,
) -> dict[str, Any]:
    """Execute a validated manifest across free cluster GPUs with dynamic work stealing."""
    if not (1 <= max_gpus <= 22):
        raise ValueError(f"max_gpus must be in 1..22, got {max_gpus}")
    if pool not in {"auto", "ddp", "eval"}:
        raise ValueError(f"pool must be one of auto|ddp|eval, got {pool}")

    start_wall = time.monotonic()
    normalized = load_manifest(
        manifest_path,
        default_timeout=timeout,
        default_stall_timeout=stall_timeout,
        name_override=name_override,
    )
    points: list[dict[str, Any]] = normalized["points"]
    batch_name: str = normalized["name"]

    if ref == "HEAD" and not snapshot and not allow_dirty_head and _is_worktree_dirty(ROOT):
        raise RuntimeError(
            "Working tree has uncommitted changes while dispatching ref='HEAD'. "
            "Commit your changes, pass --snapshot to run dirty worktree edits, "
            "or pass --allow-dirty-head to run committed HEAD explicitly."
        )

    if snapshot:
        sha = subprocess.check_output(
            ["bash", str(submit.SYNC_SCRIPT), "--resolve-only", "--snapshot", ref],
            cwd=ROOT,
            text=True,
        ).strip()
    else:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}"],
            cwd=ROOT,
            text=True,
        ).strip()

    plan_payload = {
        "name": batch_name,
        "sha": sha,
        "replicate": replicate,
        "points": points,
    }
    job = digest(plan_payload)
    plan = {**plan_payload, "job": job}
    job_dir = store / job

    if dry_run:
        return {
            "dry_run": True,
            "job": job,
            "name": batch_name,
            "sha": sha,
            "snapshot": snapshot,
            "store": str(job_dir),
            "planned": len(points),
            "max_gpus": max_gpus,
            "pool": pool,
            "points": [p["name"] for p in points],
        }

    setup_start = time.monotonic()
    if sync:
        sync_cmd = ["bash", str(submit.SYNC_SCRIPT), *(("--snapshot",) if snapshot else ()), ref]
        checkout = subprocess.check_output(
            sync_cmd,
            cwd=ROOT,
            text=True,
        ).strip()
    else:
        checkout = f"/data/shared/checkouts/{sha[:10]}"
        subprocess.run(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=10",
                submit.LOCK_HOST,
                f'test "$(cat {shlex.quote(checkout)}/.nedo_sha)" = {shlex.quote(sha)}',
            ],
            check=True,
        )
    setup_s = round(time.monotonic() - setup_start, 3)

    results_by_idx: dict[int, dict[str, Any]] = {}
    todo: deque[int] = deque()
    # Racing mkdir(parents=True) across clients can see both ENOENT and EEXIST for
    # the same parent. Create it on one host before any point may observe it.
    existing = _fetch_existing_results(job_dir, [] if force else [p["name"] for p in points])
    if not force:
        for idx, pt in enumerate(points):
            if pt["name"] in existing:
                results_by_idx[idx] = existing[pt["name"]]
            else:
                todo.append(idx)
    else:
        todo.extend(range(len(points)))

    board_task: str | None = None
    if not no_board:
        board_task = board.register(job, batch_name, task_parent, prefix="batch")
        print(f"Board {board_task} · {job_dir}", flush=True)
    else:
        print(f"Batch {job[:12]} · {job_dir}", flush=True)

    run_error: str | None = None
    try:
        if todo:
            slot_spec = {"max_gpus": max_gpus, "pool": pool}
            free = sweep.free_slots(slot_spec, min(len(todo), max_gpus))
            if not free:
                raise RuntimeError("No free unlocked GPU slots available; retry once a slot releases")
            choices: deque[tuple[str, str]] = deque(free[:max_gpus])
            running: dict[futures.Future[dict[str, Any]], tuple[int, tuple[str, str]]] = {}
            aborted = False

            def launch_one(idx: int, slot: tuple[str, str]) -> dict[str, Any]:
                lane, dev = slot
                host = submit.ALL_LANES[lane][0]
                req = {
                    "lane": lane,
                    "dev": dev,
                    "plan": plan,
                    "index": idx,
                    "store": str(store),
                    "force": force,
                }
                return _run_remote_worker(host, checkout, req, int(points[idx]["timeout"]))

            with futures.ThreadPoolExecutor(max_workers=len(choices)) as executor:
                while running or (todo and choices and not aborted):
                    while choices and todo and not aborted:
                        idx = todo.popleft()
                        slot = choices.popleft()
                        running[executor.submit(launch_one, idx, slot)] = (idx, slot)
                    if not running:
                        break
                    done, _ = futures.wait(running, return_when=futures.FIRST_COMPLETED)
                    for fut in done:
                        idx, slot = running.pop(fut)
                        pt_name = points[idx]["name"]
                        try:
                            event = fut.result()
                        except Exception as exc:
                            event = {
                                "job": job,
                                "name": pt_name,
                                "slot": f"{submit.ALL_LANES[slot[0]][0]}:{slot[1]}",
                                "path": str(job_dir / pt_name),
                                "rc": 1,
                                "error": str(exc),
                                "elapsed_s": 0.0,
                                "cached": False,
                            }
                            results_by_idx[idx] = event
                            print(json.dumps(event), flush=True)
                            choices.append(slot)
                            if fail_fast:
                                aborted = True
                            continue

                        if event.get("busy"):
                            # Slot became busy concurrently: requeue point and retire busy slot.
                            todo.appendleft(idx)
                            continue

                        results_by_idx[idx] = event
                        print(json.dumps(event), flush=True)
                        choices.append(slot)
                        if event.get("rc", 1) != 0 and fail_fast:
                            aborted = True
    except Exception as exc:
        run_error = str(exc)
    finally:
        try:
            submit.kick_queue()
        except Exception:
            pass

    ordered = [results_by_idx[i] for i in sorted(results_by_idx)]
    succeeded_names = [
        r["name"]
        for r in ordered
        if r.get("rc") == 0 and not r.get("timed_out") and not r.get("stalled")
    ]
    succeeded_set = set(succeeded_names)
    succeeded = len(succeeded_names)
    failed_names = [r["name"] for r in ordered if r["name"] not in succeeded_set]
    pending_names = [points[i]["name"] for i in range(len(points)) if i not in results_by_idx]
    status = "complete" if (not run_error and not failed_names and not pending_names) else "failed"

    report: dict[str, Any] = {
        "job": job,
        "name": batch_name,
        "sha": sha,
        "snapshot": snapshot,
        "status": status,
        "execution_status": status,
        "scientific_status": "unverified_execution_only",
        "store": str(job_dir),
        "board_task": board_task,
        "planned": len(points),
        "completed": len(ordered),
        "succeeded": succeeded,
        "failed": failed_names,
        "pending": pending_names,
        "setup_s": setup_s,
        "wall_s": round(time.monotonic() - start_wall, 3),
        "gpu_s": round(sum(float(r.get("elapsed_s", 0.0)) for r in ordered if not r.get("cached")), 3),
        "error": run_error,
        "results": ordered,
    }
    try:
        _write_remote_summary(job_dir, report)
    except Exception as exc:
        report["summary_write_error"] = str(exc)

    if collect_dir is not None and ordered:
        collect_artifacts(
            job_dir,
            collect_dir,
            succeeded_names=succeeded_names,
            failed_names=failed_names,
        )
        report["collected_to"] = str(collect_dir)
        if failed_names:
            report["failed_quarantined_to"] = str(collect_dir / "_failed")

    if board_task is not None:
        outcome = "complete" if status == "complete" else "failed"
        board.finish(
            job,
            outcome,
            str(job_dir / "summary.json"),
            task_id=board_task,
            parent_task=task_parent,
            name=batch_name,
            prefix="batch",
        )

    return report


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw[:1] == ["--worker"]:
        if len(raw) != 2:
            raise SystemExit("--worker expects a single JSON payload argument")
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        event = worker(json.loads(raw[1]))
        print(EVENT_PREFIX + json.dumps(event, allow_nan=False), flush=True)
        return 0
    if raw[:1] == ["--reattach"]:
        if len(raw) != 4:
            raise SystemExit("--reattach expects <job_dir> <point_name> <expected_job>")
        event = reattach_worker(Path(raw[1]), raw[2], raw[3])
        print(EVENT_PREFIX + json.dumps(event, allow_nan=False), flush=True)
        return 0

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest", type=Path, help="Path to JSON batch manifest")
    ap.add_argument("--name", help="Override batch name (default: manifest name or file stem)")
    ap.add_argument("--task", help="Optional parent Vercel Board task ID")
    ap.add_argument("--ref", default="HEAD", help="Git/jj revision to sync and run (default: HEAD)")
    ap.add_argument("--max-gpus", type=int, default=22, help="Max concurrent GPUs to use (1..22, default: 22)")
    ap.add_argument("--pool", choices=["auto", "ddp", "eval"], default="auto", help="GPU pool preference")
    ap.add_argument("--timeout", type=int, default=600, help="Default per-point timeout in seconds")
    ap.add_argument(
        "--stall-timeout",
        type=int,
        default=None,
        help="Optional log-inactivity timeout in seconds (kills hung GPU kernels early)",
    )
    ap.add_argument("--replicate", default="", help="Distinguish intentional repeats in job digest")
    ap.add_argument("--no-sync", action="store_true", help="Skip sync_sha.sh (checkout must already exist)")
    ap.add_argument(
        "--snapshot",
        action="store_true",
        help="Package uncommitted dirty worktree edits into an ephemeral snapshot (like just gpu-run)",
    )
    ap.add_argument(
        "--allow-dirty-head",
        action="store_true",
        help="Explicitly allow dispatching committed HEAD even when the working tree has uncommitted edits",
    )
    ap.add_argument("--force", action="store_true", help="Re-run even if point already has rc=0 exit.json")
    ap.add_argument("--fail-fast", action="store_true", help="Stop launching new points after first failure")
    ap.add_argument("--plan", action="store_true", help="Validate manifest and print job plan without running")
    ap.add_argument("--collect-dir", type=Path, help="Automatically mirror lightweight artifacts (no *.pt) here")
    ap.add_argument("--no-board", action="store_true", help="Skip Vercel Board registration (e.g. local smoke)")
    args = ap.parse_args(raw)

    report = dispatch(
        args.manifest,
        ref=args.ref,
        task_parent=args.task,
        name_override=args.name,
        max_gpus=args.max_gpus,
        pool=args.pool,
        timeout=args.timeout,
        stall_timeout=args.stall_timeout,
        replicate=args.replicate,
        sync=not args.no_sync,
        snapshot=args.snapshot,
        allow_dirty_head=args.allow_dirty_head,
        force=args.force,
        fail_fast=args.fail_fast,
        dry_run=args.plan,
        collect_dir=args.collect_dir,
        no_board=args.no_board,
    )
    print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2))
    return 0 if report.get("dry_run") or report.get("status") == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
