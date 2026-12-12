"""T3-side bridge for committed checkpoint decisions. No inbound cluster credentials."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess

import board
from preflight import digest, valid_name
from submit import LOCK_HOST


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
            LOCK_HOST,
            f"test -f {events}/worker.lock && {cmd}",
        ],
        text=True,
    )
    report = json.loads(output)
    if report["name"] != name or report["status"] not in {"complete", "error"}:
        raise ValueError("Wrong training outcome")
    job = digest({"training": name})
    board.finish(job, report["status"], events + "/outcome.json")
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
