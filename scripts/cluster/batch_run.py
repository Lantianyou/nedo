"""Run arbitrary manifest-defined GPU experiments on leased cluster slots with work stealing.

``batch_run.py`` executes any repo-relative Python script or module across up to 22 free
GPUs using event-driven work stealing (``FIRST_COMPLETED``). It never requires all points
to fit in one gang wave: if 12 GPUs are free for 40 points, 12 launch immediately and each
finished GPU pulls the next point until drained. With `--refill-on-completion`, a worker
exit can also bring newly available slots into the batch while existing workers keep taking
points. A resumed batch reserves capacity for prior attempts until their exits are verified.
If those attempts already fill the cap, dispatch returns pending without starting more work.

Manifest formats (JSON):
  1. Array of point specs:
       [{"name": "minimal_s41", "module": "research.official_lopt.train", "args": ["--seed", "41"]}]
  2. Object with shared defaults:
       {
         "name": "lopt_ablation",
         "module": "research.official_lopt.train",
         "common_args": ["--steps", "40000"],
         "out_flag": "--out",
         "env": {"OMP_NUM_THREADS": "2"},
         "timeout": 3600,
         "points": [{"name": "minimal_s41", "args": ["--seed", "41"]}]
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
import tempfile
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
from autobench import available, publish  # noqa: E402
from batch_evidence import build_point_command, observe, parse_record, validate  # noqa: E402
from preflight import digest, valid_name  # noqa: E402


def slots(spec: dict[str, Any], count: int) -> list[tuple[str, str]]:
    """Pack whole idle training lanes first, then borrow individual evaluation cards."""
    budget = min(count, spec["max_gpus"])
    result: list[tuple[str, str]] = []
    if spec["pool"] != "eval" and budget >= 4:
        for lane, (_, devs, _) in submit.DDP_LANES.items():
            result.extend((lane, d) for d in devs.split(","))
    if spec["pool"] != "ddp":
        result.extend(
            (lane, d)
            for lane, (host, devs, _) in submit.FLEX_LANES.items()
            for d in devs.split(",")
            if f"{host}:{d}" in submit.DEFAULT_EVAL_SLOTS
        )
    if spec["pool"] == "ddp" and not result:
        result.extend((lane, d) for lane, (_, devs, _) in submit.DDP_LANES.items() for d in devs.split(","))
    return result


def free_slots(spec: dict[str, Any], count: int) -> list[tuple[str, str]]:
    possible = slots(spec, count)

    def busy(host: str) -> set[int]:
        try:
            return submit._busy_gpu_indices(host)
        except (OSError, subprocess.SubprocessError):
            return set(range(submit.HOST_GPU_COUNTS[host]))

    hosts = sorted({submit.ALL_LANES[lane][0] for lane, _ in possible})
    with futures.ThreadPoolExecutor(max_workers=3) as ex:
        used = dict(zip(hosts, ex.map(busy, hosts)))
    result: list[tuple[str, str]] = []
    ddp_limit = min(count, spec["max_gpus"]) // 4 * 4 if spec["pool"] == "auto" else 16
    for lane in dict.fromkeys(l for l, _ in possible):
        host, devs, _ = submit.ALL_LANES[lane]
        if lane in submit.DDP_LANES and (len(result) >= ddp_limit or set(map(int, devs.split(","))) & used[host]):
            continue
        result.extend((lane, d) for d in devs.split(",") if int(d) not in used[host])
    return result

STORE = Path("/data/shared/runs/unified/batch")
EVENT_PREFIX = "NEDO_BATCH_EVENT "
_REFILL_COOLDOWN_S = 5.0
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
    raw = parse_record(path.read_text(encoding="utf-8"))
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


def _parse_worker_event(stdout: str) -> dict[str, Any] | None:
    for line in reversed(stdout.splitlines()):
        if line.startswith(EVENT_PREFIX):
            return json.loads(line[len(EVENT_PREFIX) :])
    return None


def gpu_lease_path(dev: str) -> Path:
    """Shared host-local lease used by workers and release notifications."""
    return Path(f"/tmp/nedo-autobench-{dev}.lock")


def worker(request: dict[str, Any]) -> dict[str, Any]:
    """Execute one manifest point on a leased remote GPU with non-blocking lock hygiene."""
    lane = str(request["lane"])
    dev = str(request["dev"])
    plan = request["plan"]
    index = int(request["index"])
    store = Path(str(request.get("store") or STORE))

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
    if job != digest({k: plan[k] for k in ("name", "sha", "replicate", "points")}):
        raise ValueError("batch plan has changed")
    job_dir = store / job
    out = job_dir / point["name"]
    out.mkdir(parents=True, exist_ok=True)
    exit_path = out / "exit.json"

    with (out / "lease").open("a+") as job_lock, gpu_lease_path(dev).open("a+") as gpu_lock:
        try:
            fcntl.flock(job_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            meta = out / "metadata.json"
            if meta.exists() or exit_path.exists():
                event = validate(
                    plan, point, out, exit_path.read_text() if exit_path.exists() else None, meta.read_text()
                )
                if event is None:
                    raise RuntimeError(f"existing attempt without exit at {out}")
                return {**event, "cached": True}
            if any(p.name != "lease" for p in out.iterdir()):
                raise ValueError(f"orphaned artifacts in {out}")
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
            "PYTHONPATH": str(ROOT),
        }
        metadata = {
            "job": job,
            "name": point["name"],
            "sha": plan["sha"],
            "slot": slot,
            "command": command,
            "started": time.time(),
            "point_sha256": digest(point),
        }
        publish(meta, metadata)
        start = time.monotonic()
        timed_out = False
        stalled = False
        point_timeout = int(point["timeout"])
        stall_timeout = point.get("stall_timeout")
        stall_limit = None if stall_timeout is None else float(stall_timeout)
        with (out / "run.log").open("w", encoding="utf-8") as log_file:
            # Keep children off the SSH pipes. A timed-out or stalled study can itself own
            # solver processes, so stop its process group before dropping the lease.
            with subprocess.Popen(
                command,
                cwd=ROOT,
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            ) as proc:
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
            "metadata_sha256": digest(metadata),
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
            "setsid",
            "--wait",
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


def _write_remote_summary(job_dir: Path, report: dict[str, Any]) -> None:
    """Persist summary.json and results.jsonl atomically to NFS on LOCK_HOST."""
    script = (
        "import hashlib, json, os, pathlib, sys\n"
        "base = pathlib.Path(sys.argv[1])\n"
        "base.mkdir(parents=True, exist_ok=True)\n"
        "report = json.loads(sys.stdin.read())\n"
        "for fname, content in [\n"
        "  ('summary.json', json.dumps(report, indent=2) + '\\n'),\n"
        "  ('results.jsonl', ''.join(json.dumps(r) + '\\n' for r in report.get('results', []))),\n"
        "]:\n"
        "  previous = base / fname\n"
        "  if previous.exists():\n"
        "    old = previous.read_bytes()\n"
        "    if old != content.encode():\n"
        "      archive = base / f'previous-{hashlib.sha256(old).hexdigest()}-{fname}'\n"
        "      if not archive.exists():\n"
        "        archive.write_bytes(old)\n"
        "      if archive.read_bytes() != old:\n"
        "        raise RuntimeError('could not archive prior dispatcher evidence')\n"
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
    with subprocess.Popen(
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
            submit.LOCK_HOST,
            remote_tar,
        ],
        stdout=subprocess.PIPE,
    ) as ssh:
        assert ssh.stdout is not None
        with ssh.stdout:
            subprocess.run(["tar", "-C", str(dest_dir), "-xzf", "-"], stdin=ssh.stdout, check=True)
        if ssh.wait():
            raise RuntimeError(f"artifact stream from {job_dir} failed (exit {ssh.returncode})")


def _download(job_dir: Path, dest_dir: Path) -> None:
    _stream_tar_subset(job_dir, dest_dir, ["."])


def collect_artifacts(
    plan_or_job_dir: dict[str, Any] | Path,
    report_or_dest: dict[str, Any] | Path,
    dest: Path | None = None,
    *,
    succeeded_names: list[str] | None = None,
    failed_names: list[str] | None = None,
) -> Path | None:
    """Publish a verified complete mirror or stream a clean/quarantined subset.

    Supports both:
    - ``collect_artifacts(plan, report, dest)``: atomic verified mirror preserving
      contradictory dispatcher summaries as ``dispatch-summary.json``.
    - ``collect_artifacts(job_dir, dest_dir, succeeded_names=..., failed_names=...)``:
      subset mirror quarantining failed/timed-out points under ``dest_dir/_failed/``.
    """
    if isinstance(plan_or_job_dir, Path):
        job_dir = plan_or_job_dir
        assert isinstance(report_or_dest, Path)
        dest_dir = report_or_dest
        dest_dir.mkdir(parents=True, exist_ok=True)
        if succeeded_names is None and failed_names is None:
            _stream_tar_subset(job_dir, dest_dir, ["."])
            return dest_dir
        clean_members = ["summary.json", "results.jsonl", *(succeeded_names or [])]
        _stream_tar_subset(job_dir, dest_dir, clean_members)
        if failed_names:
            _stream_tar_subset(job_dir, dest_dir / "_failed", list(failed_names))
        return dest_dir

    plan = plan_or_job_dir
    assert isinstance(report_or_dest, dict) and dest is not None
    report = report_or_dest
    if report["status"] not in {"complete", "failed"}:
        return None
    job_dir = Path(report["store"])
    try:
        if dest.is_symlink() or (dest.exists() and any(dest.iterdir())):
            raise FileExistsError(f"collect into a new or empty directory: {dest}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent, prefix=f".{dest.name}.") as temp:
            stage = Path(temp)
            _download(job_dir, stage)
            for pt, event in zip(plan["points"], report["results"], strict=True):
                folder = stage / pt["name"]
                copied = validate(
                    plan,
                    pt,
                    job_dir / pt["name"],
                    (folder / "exit.json").read_text(),
                    (folder / "metadata.json").read_text(),
                )
                if copied != event:
                    raise ValueError(f"exit changed during collection: {pt['name']}")
            for name, data in (
                ("summary.json", json.dumps(report, allow_nan=False, indent=2) + "\n"),
                ("results.jsonl", "".join(json.dumps(e, allow_nan=False) + "\n" for e in report["results"])),
            ):
                path = stage / name
                if path.exists():
                    path.rename(stage / f"dispatch-{name}")
                path.write_text(data)
            stage.rename(dest)
        report["collected_to"] = str(dest)
        return dest
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
        report["collection_error"] = str(exc)
        return None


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
    refill_on_completion: bool = False,
    dry_run: bool = False,
    reconcile: bool = False,
    wait_exit: int = 0,
    store: Path = STORE,
    collect_dir: Path | None = None,
    no_board: bool = False,
) -> dict[str, Any]:
    """Execute a validated manifest across free cluster GPUs with dynamic work stealing."""
    if not (1 <= max_gpus <= 22):
        raise ValueError(f"max_gpus must be in 1..22, got {max_gpus}")
    if pool not in {"auto", "ddp", "eval"}:
        raise ValueError(f"pool must be one of auto|ddp|eval, got {pool}")

    if wait_exit < 0 or (wait_exit and not reconcile) or (reconcile and (force or dry_run)):
        raise ValueError("--wait-exit requires --reconcile, which excludes --plan and --force")
    start_wall = time.monotonic()
    normalized = load_manifest(
        manifest_path,
        default_timeout=timeout,
        default_stall_timeout=stall_timeout,
        name_override=name_override,
    )
    points: list[dict[str, Any]] = normalized["points"]
    batch_name: str = normalized["name"]

    if not reconcile and ref == "HEAD" and not snapshot and not allow_dirty_head and _is_worktree_dirty(ROOT):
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
            "refill_on_completion": refill_on_completion,
            "points": [p["name"] for p in points],
        }

    if reconcile:
        report = observe(plan, job_dir, wait=wait_exit)
        report.update(
            reconciled=True,
            snapshot=snapshot,
            execution_status=report["status"],
            scientific_status="unverified_execution_only",
        )
        if collect_dir is not None:
            collect_artifacts(plan, report, collect_dir)
        return report

    # Only start never-attempted points. Failures and uncertain attempts keep
    # their directory and exit record even if a later dispatcher is restarted.
    before = observe(plan, job_dir, prepare=True)
    before.update(
        snapshot=snapshot,
        execution_status=before["status"],
        scientific_status="unverified_execution_only",
    )
    if before["status"] in {"unknown", "invalid"}:
        return before
    if force and len(before["missing"]) != len(points):
        raise ValueError("existing batch evidence cannot be overwritten; use a new --replicate")
    missing = set(before["missing"])
    todo = deque(i for i, pt in enumerate(points) if pt["name"] in missing)
    inherited = set(before["pending"]) - missing if refill_on_completion else set()
    if not todo or (fail_fast and before["failed"]) or len(inherited) >= max_gpus:
        if collect_dir is not None:
            collect_artifacts(plan, before, collect_dir)
        return before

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

    transport_errors: dict[str, str] = {}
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
            budget = max_gpus - len(inherited)
            free = free_slots(slot_spec, min(len(todo), budget))
            if not free:
                raise RuntimeError("No free unlocked GPU slots available; retry once a slot releases")
            choices: deque[tuple[str, str]] = deque(free[:budget])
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
                }
                return _run_remote_worker(host, checkout, req, int(points[idx]["timeout"]))

            def discover(capacity: int, queued: int) -> tuple[set[str], list[tuple[str, str]], bool]:
                # Refresh prior attempts only on completion events, never from a timer.
                pending = inherited
                if pending:
                    latest = observe(plan, job_dir)
                    if latest["status"] in {"unknown", "invalid"}:
                        raise RuntimeError("cannot verify prior worker exits")
                    if fail_fast and latest["failed"]:
                        return pending, [], True
                    pending = pending.difference(row["name"] for row in latest["results"])
                # Preserve auto pool's whole-lane rule for the incremental budget.
                need = min(capacity - len(pending), queued)
                return pending, free_slots(slot_spec, need) if need > 0 else [], False

            # Discovery gets one extra thread so it cannot stall a free slot's next launch.
            # A disconnected worker might still be running. Keep its slot in the budget.
            admitted = set(choices)
            busy: set[tuple[str, str]] = set()
            discovery = None
            next_refill = 0.0
            workers = max_gpus + 1 if refill_on_completion else len(choices)
            with futures.ThreadPoolExecutor(max_workers=workers) as executor:
                while running or (todo and not aborted and (choices or discovery is not None)):
                    while choices and todo and not aborted:
                        idx = todo.popleft()
                        slot = choices.popleft()
                        running[executor.submit(launch_one, idx, slot)] = (idx, slot)
                    waiting: list[futures.Future[Any]] = list(running)
                    if discovery is not None:
                        waiting.append(discovery)
                    done, _ = futures.wait(waiting, return_when=futures.FIRST_COMPLETED)
                    completed = False
                    for fut in done:
                        if fut is discovery:
                            continue
                        idx, slot = running.pop(fut)
                        pt_name = points[idx]["name"]
                        try:
                            event = fut.result()
                        except Exception as exc:
                            # The worker may still own this slot and be writing.
                            # Never fabricate an rc or schedule more work on it.
                            # TimeoutExpired includes the entire SSH argv, including
                            # unrelated points and their environment overrides.
                            reason = (
                                f"SSH timed out after {exc.timeout}s without an event"
                                if isinstance(exc, subprocess.TimeoutExpired)
                                else str(exc)
                            )
                            transport_errors[pt_name] = reason
                            print(json.dumps(dict(name=pt_name, transport_error=reason)), flush=True)
                            if fail_fast:
                                aborted = True
                            continue

                        if event.get("busy"):
                            # Slot became busy concurrently: requeue point and retire busy slot.
                            todo.appendleft(idx)
                            admitted.remove(slot)
                            busy.add(slot)
                            continue

                        print(json.dumps(event), flush=True)
                        choices.append(slot)
                        completed = True
                        if event.get("rc", 1) != 0 and fail_fast:
                            aborted = True
                    if discovery is not None and discovery in done:
                        try:
                            inherited, candidates, failed = discovery.result()
                            aborted |= failed
                            for candidate in candidates:
                                if len(admitted) + len(inherited) >= max_gpus or len(choices) >= len(todo):
                                    break
                                if candidate not in admitted and candidate not in busy:
                                    admitted.add(candidate)
                                    choices.append(candidate)
                        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                            print(f"[batch-run] slot refill failed: {exc}", file=sys.stderr, flush=True)
                        discovery = None
                        next_refill = time.monotonic() + _REFILL_COOLDOWN_S
                    if refill_on_completion and completed and not aborted and discovery is None:
                        room = max_gpus - len(admitted)
                        queued = len(todo) - len(choices)
                        if room > 0 and queued > 0 and time.monotonic() >= next_refill:
                            discovery = executor.submit(discover, room, queued)
    except Exception as exc:
        run_error = str(exc)
    finally:
        try:
            submit.kick_queue()
        except Exception:
            pass

    report = observe(plan, job_dir)
    report.update(
        snapshot=snapshot,
        execution_status=report["status"],
        scientific_status="unverified_execution_only",
        board_task=board_task,
        setup_s=setup_s,
        wall_s=round(time.monotonic() - start_wall, 3),
        gpu_s=round(sum(r["elapsed_s"] for r in report["results"] if r["name"] in missing), 3),
        reused=[r["name"] for r in before["results"]],
        transport_errors=transport_errors,
        dispatch_error=run_error,
    )
    if report["status"] not in {"complete", "failed"}:
        return report
    try:
        _write_remote_summary(job_dir, report)
    except Exception as exc:
        report["summary_write_error"] = str(exc)

    if collect_dir is not None:
        collect_artifacts(plan, report, collect_dir)

    if board_task is not None and "summary_write_error" not in report:
        board.finish(
            job,
            report["status"],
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
        event = worker(parse_record(raw[1]))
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
    ap.add_argument(
        "--refill-on-completion",
        action="store_true",
        help="On worker exits, admit newly free slots up to --max-gpus while work remains (5s cooldown)",
    )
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
    ap.add_argument(
        "--force", action="store_true", help="Require a fresh batch. Use --replicate for intentional repeats"
    )
    ap.add_argument("--fail-fast", action="store_true", help="Stop launching new points after first failure")
    ap.add_argument("--plan", action="store_true", help="Validate manifest and print job plan without running")
    ap.add_argument(
        "--reconcile", action="store_true", help="Read original exits without sync, launch, board or remote writes"
    )
    ap.add_argument("--wait-exit", type=int, default=0, metavar="SECONDS", help="Wait for durable exits in --reconcile")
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
        refill_on_completion=args.refill_on_completion,
        dry_run=args.plan,
        reconcile=args.reconcile,
        wait_exit=args.wait_exit,
        collect_dir=args.collect_dir,
        no_board=args.no_board,
    )
    print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2))
    if report.get("dry_run"):
        return 0
    if "collection_error" in report:
        return 4
    return {"complete": 0, "failed": 1, "pending": 2, "unknown": 2, "invalid": 3}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
