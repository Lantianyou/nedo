"""T3-side bridge for committed checkpoint decisions. No inbound cluster credentials."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess

import board
from preflight import digest, valid_name
from submit import HOSTS, LOCK_HOST, _ssh, kick_queue


def start(name):
    valid_name(name)
    job = digest({"training": name})
    board.register(job, "Checkpoint results for " + name, None, prefix="train")
    p = subprocess.run(
        ["t3", "workflow", "start", "nedo-checkpoints", "--key", job, "--input", json.dumps({"name": name})],
        check=True,
        capture_output=True,
        text=True,
    )
    print(p.stdout.strip())


def collect(name):
    """Wait behind the auto-bench worker's existing NFS lock, including promotion drain."""
    valid_name(name)
    events = "/data/shared/runs/unified/" + name + "/auto_bench"
    # Read on the publisher itself. A different NFS client can still see
    # ENOENT just after the worker renames outcome.json and releases its lock.
    request = json.loads(_ssh(LOCK_HOST, f"cat {events}/request.json").stdout)
    host = request.get("host", LOCK_HOST)
    if host not in HOSTS:
        raise ValueError("Unknown checkpoint worker")
    kick_queue()
    cmd = shlex.join(
        ["flock", "--shared", "--timeout", "86400", events + "/worker.lock", "cat", events + "/outcome.json"]
    )
    output = subprocess.check_output(
        [
            "ssh",
            "-o",
            "ConnectTimeout=8",
            "-o",
            "ServerAliveInterval=20",
            host,
            f"test -f {events}/worker.lock && {cmd}",
        ],
        text=True,
    )
    report = json.loads(output)
    if report["name"] != name or report["status"] not in {"complete", "error"}:
        raise ValueError("Wrong training outcome")
    job = digest({"training": name})
    board.finish(job, report["status"], events + "/outcome.json", name=name, prefix="train")
    kick_queue()
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("start", "collect"))
    p.add_argument("name")
    args = p.parse_args()
    if args.action == "start":
        start(args.name)
    else:
        print(json.dumps(collect(args.name)))
