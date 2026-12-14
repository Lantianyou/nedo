"""Consume atomic checkpoint notices on NFS. Run on an evaluation host, outside DDP."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import Event

ROOT = Path(__file__).resolve().parents[2]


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
    raise RuntimeError("No unlocked evaluation GPU, retry this event later")


def available(dev: str, lane_lock: Path) -> bool:
    def query(kind, field):
        return subprocess.check_output(
            ["nvidia-smi", "-i", dev, f"--query-{kind}={field}", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        ).strip()

    return int(query("gpu", "memory.used")) < 500 and not query("compute-apps", "pid") and not lane_lock.exists()


def run_gpu(args, cmd: list[str], log: Path) -> None:
    with reserve(args.devices.split(","), args.lane_lock) as dev, log.open("a") as stream:
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": dev, "PYTHONPATH": str(ROOT / "src")}
        subprocess.run(
            [sys.executable, "-u", *cmd],
            cwd=ROOT,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=3600,
        )


def screen_event(args, event: dict, ckpt: Path, dest: Path, sha: str) -> dict:
    path = dest / "screen.json"
    run_gpu(
        args,
        [
            str(ROOT / "scripts/cluster/screen.py"),
            "--ckpt",
            str(ckpt),
            "--scene",
            event["scene"],
            "--k",
            str(event["k"]),
            "--out",
            str(path),
        ],
        dest / "screen.log",
    )
    result = json.loads(path.read_text())
    if (
        result["ckpt_sha256"] != sha
        or result["scene"] != event["scene"]
        or result["k"] != event["k"]
        or result["profile"] not in ("standard", "extended")
        or type(result["passed"]) is not bool
        or (not result["passed"] and result["attempts"] != 2)
    ):
        raise ValueError("Unconfirmed or mismatched screen result")
    return result


def evaluate(args, ckpt: Path, dest: Path, decision: dict):
    """Promotion is asynchronous. A successful process may still report failed gates."""
    result = dest / "full.json"
    if result.exists() and json.loads(result.read_text()).get("status") == "complete":
        return
    try:
        name = f"{args.out.name}_{decision['step']:06d}"
        profile = decision["profile"]
        if hashlib.sha256(ckpt.read_bytes()).hexdigest() != decision["ckpt_sha256"]:
            raise ValueError("Checkpoint changed after screening")
        run_gpu(
            args,
            [
                "-m",
                "nedo.benchmark.unified_bench",
                "--profile",
                profile,
                "--name",
                name,
                "--ckpt",
                str(ckpt),
                "--out",
                str(dest),
            ],
            dest / "bench.log",
        )
        summary = json.loads((dest / "bench_summary.json").read_text())
        ks = [30] if profile == "fast" else [15, 30]
        gates = {str(k): summary["by_k"][str(k)]["reports"][name]["stage1_pass"] for k in ks}
        if (
            summary["profile"] != profile
            or summary["ckpt"] != str(ckpt)
            or any(type(p) is not bool for p in gates.values())
        ):
            raise ValueError("Invalid benchmark summary")
        publish(result, {**decision, "status": "complete", "gates": gates, "stage1_pass": all(gates.values())})
    except Exception as exc:
        publish(result, {**decision, "status": "error", "error": str(exc)})
        print(f"[bench] {ckpt}: {exc}", flush=True)


def watch(args):
    events = args.out / "auto_bench"
    seen = set()
    streak = 0
    expiry = time.monotonic() + args.idle_timeout
    sha_path = ROOT / ".nedo_sha"
    engine = sha_path.read_text().strip() if sha_path.is_file() else "local"
    with ThreadPoolExecutor(max_workers=1) as promotions:
        while True:
            # Read EOF before scanning. Even a checkpoint published immediately
            # before the EXIT trap must make it through the final drain.
            done = (events / "done").exists()
            for notice in sorted(events.glob("*.ready")):
                if notice in seen:
                    continue
                seen.add(notice)
                expiry = time.monotonic() + args.idle_timeout
                try:
                    event = json.loads(notice.read_text())
                    step = int(event["step"])
                    if notice.stem != f"{step:09d}" or event["ckpt"] not in (
                        f"weights_ema_{step:06d}.pt",
                        f"weights_{step:06d}.pt",
                    ):
                        raise ValueError("Invalid checkpoint notice")
                    dest = args.out / f"bench_{step:06d}"
                    dest.mkdir(exist_ok=True)
                    ckpt = args.out / event["ckpt"]
                    path = dest / "decision.json"
                    record = json.loads(path.read_text()) if path.exists() else {}
                    if not record:
                        sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
                        action, profile = "promote", args.mode
                        if args.mode == "funnel":
                            screen = screen_event(args, event, ckpt, dest, sha)
                            action = "promote" if screen["passed"] else "reject"
                            profile = screen["profile"]
                        record = {
                            "step": step,
                            "action": action,
                            "profile": profile,
                            "git_sha": engine,
                            "ckpt_sha256": sha,
                            "feedback_s": time.time() - event["created"],
                        }
                        publish(path, record)
                    print(f"[auto-bench] {record}", flush=True)
                    if record["action"] == "promote":
                        streak = 0
                        promotions.submit(evaluate, args, ckpt, dest, record)
                    elif record["action"] == "reject" and args.mode == "funnel":
                        streak += 1
                        if 0 < event["patience"] <= streak and not (events / "stop.json").exists():
                            publish(events / "stop.json", {**record, "streak": streak})
                    else:
                        raise ValueError("Unknown action")
                    notice.with_suffix(".error.json").unlink(missing_ok=True)
                except Exception as exc:
                    streak = 0
                    publish(notice.with_suffix(".error.json"), {"error": str(exc)})
                    print(f"[auto-bench] {notice}: {exc}", flush=True)
            if done:
                return
            if time.monotonic() >= expiry:
                raise TimeoutError(f"no checkpoint or completion notice in {events}")
            # Remote renames on NFS do not reliably generate local inotify events.
            # Only scan the run's notice directory. No GPU or process polling.
            Event().wait(1.0)


def outcome(out: Path) -> dict:
    """Summarize the complete evidence after all promotion workers have drained."""
    events = out / "auto_bench"
    records = []
    errors = []
    for notice in sorted(events.glob("*.ready")):
        step = int(notice.stem)
        dest = out / f"bench_{step:06d}"
        decision = dest / "decision.json"
        if not decision.exists() or notice.with_suffix(".error.json").exists():
            errors.append(step)
            continue
        d = json.loads(decision.read_text())
        row = dict(step=step, action=d["action"], engine=d["git_sha"], ckpt=d["ckpt_sha256"])
        if d["action"] == "promote":
            full = dest / "full.json"
            data = json.loads(full.read_text()) if full.exists() else {}
            if data.get("status") != "complete" or data.get("ckpt_sha256") != row["ckpt"]:
                errors.append(step)
                continue
            row["gates"] = data["gates"]
        records.append(row)
    return dict(
        name=out.name,
        status="complete" if records and not errors else "error",
        decisions=records,
        errors=errors,
        early_stop=(out / "early_stop.json").exists(),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mode", choices=("fast", "standard", "funnel", "screen"), required=True)
    ap.add_argument("--devices", required=True)
    ap.add_argument("--lane-lock", type=Path, required=True)
    ap.add_argument("--idle-timeout", type=int, default=86400)
    ap.add_argument("--ckpt", type=Path)
    ap.add_argument("--scene")
    ap.add_argument("--k", type=int)
    args = ap.parse_args()
    if args.mode == "screen":
        if not args.ckpt or not args.scene or not args.k:
            ap.error("screen requires --ckpt --scene --k")
        args.out.mkdir(parents=True)
        sha = hashlib.sha256(args.ckpt.read_bytes()).hexdigest()
        result = screen_event(args, vars(args), args.ckpt, args.out, sha)
        print(json.dumps(result))
        return
    with (args.out / "auto_bench/worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        watch(args)
        publish(args.out / "auto_bench/outcome.json", outcome(args.out))


if __name__ == "__main__":
    main()
