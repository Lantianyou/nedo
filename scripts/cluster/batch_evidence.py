"""Reconstruct a batch from its immutable plan and per-point records.

The dispatcher's connection, stdout and derived summary are never completion
evidence. The reader works even for old checkouts without this module.
"""

from __future__ import annotations

import json
import math
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

import submit
from preflight import digest


def build_point_command(
    point: dict[str, Any], out_dir: Path, slot: str, *, python_exe: str = sys.executable
) -> list[str]:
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


# Read exit before metadata. A concurrent publication can leave us one event
# behind, but cannot pair a new exit with an earlier missing start. NFS does
# not reliably forward inotify events from other clients.
_READ = """
import json, pathlib, sys, time
base = pathlib.Path(sys.argv[1])
opts = json.load(sys.stdin)
if opts['prepare']:
    base.mkdir(parents=True, exist_ok=True)
paths = {n: base / n for n in opts['names']}
deadline = time.monotonic() + opts['wait']
while time.monotonic() < deadline and not all((p / 'exit.json').is_file() for p in paths.values()):
    time.sleep(min(5, max(0, deadline - time.monotonic())))

def read(path):
    try:
        return path.read_text(encoding='utf-8')
    except FileNotFoundError:
        return None

def inspect(p):
    event, meta = read(p / 'exit.json'), read(p / 'metadata.json')
    if event is None and meta is None:
        try:
            if any(item.name != 'lease' for item in p.iterdir()):
                # A worker that lost its metadata must not be dispatched again.
                return [None, None, True]
        except FileNotFoundError:
            pass
    return [event, meta]

print(json.dumps({n: inspect(p) for n, p in paths.items()}))
"""


def read_records(job_dir: Path, names: list[str], *, prepare=False, wait=0) -> dict:
    """Only the initial dispatch may create the shared parent before fan-out."""
    cmd = shlex.join([submit.REMOTE_PYTHON, "-c", _READ, str(job_dir)])
    proc = subprocess.run(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ControlPath=none",
            "-o",
            "ConnectTimeout=10",
            "-o",
            "ServerAliveInterval=20",
            "-o",
            "ServerAliveCountMax=3",
            submit.LOCK_HOST,
            cmd,
        ],
        input=json.dumps(dict(names=names, prepare=prepare, wait=wait)),
        capture_output=True,
        text=True,
        timeout=wait + 45,
        check=False,
    )
    if proc.returncode:
        raise RuntimeError(f"cannot read batch {job_dir} (ssh {proc.returncode}): {proc.stderr.strip()}")
    records = parse_record(proc.stdout)
    if not isinstance(records, dict) or set(records) != set(names):
        raise ValueError("incomplete record snapshot")
    return records


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate record key")
    return obj


def parse_record(raw):
    """Manifest, launch and exit records must have one unambiguous interpretation."""
    return json.loads(raw, object_pairs_hook=_unique)


def _time(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def validate(plan, point, out, raw_exit, raw_meta, orphaned=False):
    """Return the original worker event, or None for an unfinished point."""
    if raw_meta is None:
        if raw_exit is not None or orphaned:
            raise ValueError("evidence without metadata")
        return None
    meta = parse_record(raw_meta)
    slot = meta["slot"]
    command = build_point_command(point, out, slot, python_exe=submit.REMOTE_PYTHON)
    if (
        meta["name"] != point["name"]
        or meta["job"] != plan["job"]
        or meta["sha"] != plan["sha"]
        or not isinstance(slot, str)
        or not slot
        or meta["command"] != command
        or ("point_sha256" in meta and meta["point_sha256"] != digest(point))
        or not _time(meta["started"])
    ):
        raise ValueError("wrong job, point, checkout, command, slot or start time")
    if raw_exit is None:
        return None
    event = parse_record(raw_exit)
    # Older jobs have neither field. Once either is present, require both.
    if "point_sha256" in meta or "metadata_sha256" in event:
        if "point_sha256" not in meta or event.get("metadata_sha256") != digest(meta):
            raise ValueError("exit does not match its launch record")
    if (
        any(event[k] != meta[k] for k in ("job", "name", "slot"))
        or event["path"] != str(out)
        or not _time(event["finished"])
        or event["finished"] < meta["started"]
        or not _time(event["elapsed_s"])
        or event["cached"] is not False
        or type(event["rc"]) is not int
        or type(event["timed_out"]) is not bool
        or (event["timed_out"] and event["rc"] != 124)
    ):
        raise ValueError("stale or inconsistent exit")
    return event


def observe(plan, job_dir, *, prepare=False, wait=0):
    """Partition every planned point exactly once. Only a verified exit has an rc."""
    names = [pt["name"] for pt in plan["points"]]
    report = dict(
        job=plan["job"],
        name=plan["name"],
        sha=plan["sha"],
        replicate=plan["replicate"],
        store=str(job_dir),
        planned=len(names),
        completed=0,
        succeeded=0,
        failed=[],
        results=[],
        pending=[],
        missing=[],
        invalid={},
        error=None,
    )
    try:
        records = read_records(job_dir, names, prepare=prepare, wait=wait)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        return dict(report, status="unknown", pending=names, error=str(exc))

    for point in plan["points"]:
        name = point["name"]
        try:
            event = validate(plan, point, job_dir / name, *records[name])
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            report["invalid"][name] = str(exc)
            continue
        if event is None:
            report["pending"].append(name)
            if records[name] == [None, None]:
                report["missing"].append(name)
            continue
        report["results"].append(event)
        if event["rc"] != 0:
            report["failed"].append(name)

    report["completed"] = len(report["results"])
    report["succeeded"] = report["completed"] - len(report["failed"])
    if report["invalid"]:
        report["status"] = "invalid"
    elif report["pending"]:
        report["status"] = "pending"
    elif report["failed"]:
        report["status"] = "failed"
    else:
        report["status"] = "complete"
    return report
