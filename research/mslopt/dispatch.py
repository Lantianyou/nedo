"""Run a fixed manifest of independent MS experiments on leased sweep slots.

Local: python research/mslopt/dispatch.py MANIFEST.json --task BOARD_PARENT
Each manifest entry is {"name": "...", "script": "batched" or "unified_eval", "args": [...]}.
Run from a verified, committed checkout. Remote workers own their slot until the subprocess exits.
"""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/cluster"))
import board
import submit
import sweep
from autobench import publish, reserve
from preflight import digest, valid_name

INPUT_SHA = "ba19c3bc27b5fe231af0380166d0885c30c47963057076926f2a43ae36000197"
INPUTS = Path("/data/shared/scratch/mslopt") / f"inputs-{INPUT_SHA[:12]}"
STORE = Path("/data/shared/runs/unified/mslopt")


def validate(points):
    if not isinstance(points, list) or not points or len(points) > 22:
        raise ValueError("One simultaneous wave must contain 1 to 22 points")
    names = set()
    for spec in points:
        name = valid_name(spec["name"])
        if name in names or spec["script"] not in {"batched", "unified_eval"}:
            raise ValueError(f"Invalid or repeated point {name}")
        names.add(name)
        args = spec["args"]
        if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
            raise ValueError("args must be an array of strings")
        if any(a.split("=")[0] in {"--out", "--inputs", "--device"} for a in args):
            raise ValueError("Output, inputs and device are assigned by the worker")


def worker(request):
    lane, dev, plan, index = request
    validate(plan["points"])
    point = plan["points"][index]
    host, devices, _ = submit.ALL_LANES[lane]
    if dev not in devices.split(",") or lane == "solo0":
        raise ValueError("Invalid sweep slot")
    if (ROOT / ".nedo_sha").read_text().strip() != plan["sha"] or plan["inputs"] != INPUT_SHA:
        raise ValueError("Worker checkout or inputs changed")
    if hashlib.sha256((INPUTS / "inputs.sha256").read_bytes()).hexdigest() != INPUT_SHA:
        raise ValueError("Reference manifest changed")
    subprocess.run(["sha256sum", "--check", "--quiet", "inputs.sha256"], cwd=INPUTS, check=True)
    job = digest(plan)
    out = STORE / job / point["name"]
    with reserve([dev], Path(submit._lane_lock_dir(lane))):
        # mkdir excludes identical dispatches; partial points require a new experiment ID.
        out.mkdir(parents=True, exist_ok=False)
        command = [
            sys.executable,
            "-u",
            f"research/mslopt/{point['script']}.py",
            "--inputs",
            str(INPUTS),
            "--out",
            str(out),
            "--device",
            "cuda",
            *point["args"],
        ]
        start = time.monotonic()
        publish(out / "metadata.json", dict(plan=plan, slot=f"{host}:{dev}", command=command, started=time.time()))
        with (out / "run.log").open("w") as log:
            rc = subprocess.run(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                env={
                    **os.environ,
                    "CUDA_VISIBLE_DEVICES": dev,
                    "OMP_NUM_THREADS": "2",
                    "PYTHONPATH": "src",
                    "PYTHONDONTWRITEBYTECODE": "1",
                },
            ).returncode
        event = dict(
            name=point["name"], slot=f"{host}:{dev}", path=str(out), rc=rc, elapsed_s=round(time.monotonic() - start, 3)
        )
        publish(out / "exit.json", event)
        print(json.dumps(event), flush=True)
        if rc:
            print((out / "run.log").read_text()[-2000:], file=sys.stderr)
            raise SystemExit(rc)


def dispatch(manifest, parent, ref="HEAD"):
    points = json.loads(manifest.read_text())
    validate(points)
    sha = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}"], text=True
    ).strip()
    checkout = f"/data/shared/checkouts/{sha[:10]}"
    plan = dict(points=points, sha=sha, inputs=INPUT_SHA)
    job = digest(plan)
    count = len(points)
    slots = sweep.free_slots(dict(max_gpus=count, pool="auto"), count)
    if len(slots) < count:
        raise RuntimeError(f"Insufficient slots for simultaneous dispatch ({len(slots)}/{count})")
    subprocess.run(["ssh", submit.LOCK_HOST, f'test "$(cat {checkout}/.nedo_sha)" = {sha}'], check=True)
    task = board.register(job, manifest.stem, parent, prefix="mslopt")
    print(f"Board {task} · {STORE / job}", flush=True)

    def execute(i):
        lane, dev = slots[i]
        cmd = shlex.join(
            [submit.REMOTE_PYTHON, "-u", "research/mslopt/dispatch.py", "--worker", json.dumps([lane, dev, plan, i])]
        )
        host = submit.ALL_LANES[lane][0]
        return subprocess.run(
            ["ssh", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=20", host, f"cd {checkout} && {cmd}"]
        ).returncode

    with futures.ThreadPoolExecutor(max_workers=count) as pool:
        codes = list(pool.map(execute, range(count)))
    outcome = "failed" if any(codes) else "complete"
    board.finish(job, outcome, str(STORE / job), task_id=task, parent_task=parent, name=manifest.stem, prefix="mslopt")
    if any(codes):
        raise SystemExit(f"Point exit codes {codes}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(json.loads(sys.argv[2]))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("manifest", type=Path)
        parser.add_argument("--task", required=True)
        parser.add_argument("--ref", default="HEAD", help="Already verified and synchronized revision")
        cli = parser.parse_args()
        dispatch(cli.manifest, cli.task, cli.ref)
