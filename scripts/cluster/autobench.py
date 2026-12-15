"""Host-local GPU availability check, advisory lease, and atomic JSON publish helpers."""

from __future__ import annotations

import fcntl
import json
import subprocess
from contextlib import contextmanager
from pathlib import Path


def publish(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


@contextmanager
def reserve(devices: list[str], lane_lock: Path):
    """One host-local advisory lease per GPU. A release, not a GPU poll, wakes waiters."""
    if lane_lock.exists():
        raise RuntimeError(f"training lane claimed: {lane_lock}")
    waiting = []
    for dev in devices:
        with Path(f"/tmp/nedo-autobench-{dev}.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                waiting.append(dev)
                continue
            if available(dev, lane_lock):
                yield dev
                return
    if waiting:
        dev = waiting[0]
        with Path(f"/tmp/nedo-autobench-{dev}.lock").open("a") as lock:
            subprocess.run(["flock", "-w", "1800", str(lock.fileno())], pass_fds=(lock.fileno(),), check=True)
            if available(dev, lane_lock):
                yield dev
                return
    raise RuntimeError("No unlocked GPU, retry later")


def available(dev: str, lane_lock: Path) -> bool:
    def query(kind: str, field: str) -> str:
        return subprocess.check_output(
            ["nvidia-smi", "-i", dev, f"--query-{kind}={field}", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        ).strip()

    return int(query("gpu", "memory.used")) < 500 and not query("compute-apps", "pid") and not lane_lock.exists()
