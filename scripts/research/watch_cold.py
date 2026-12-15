"""Run diagnostic cold comparisons as immutable numbered training checkpoints appear."""

from __future__ import annotations

import argparse
import fcntl
import json
import re
import selectors
import shlex
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

from research.official_lopt import experiment, metrics, study
from research.official_lopt.acceptance import RELEASE, _identity
from research.official_lopt.protocol import COLD_SCENES, parse
from scripts.cluster import batch_run
from scripts.cluster.preflight import digest, valid_name

_SSH = [
    "ssh",
    "-o",
    "BatchMode=yes",
    "-o",
    "ConnectTimeout=10",
    "-o",
    "ServerAliveInterval=20",
    "-o",
    "ServerAliveCountMax=3",
]

# The pinned official save_checkpoint publishes weights_NNNNNN.pt by os.replace.
# As in batch_evidence, use one NFS reader: remote renames don't deliver inotify.
# Read exits first so an exit and its last weight in one scan cannot race.
_READ_READY = """
import hashlib, json, sys, time
from pathlib import Path
paths, wait = json.load(sys.stdin)
end = time.monotonic() + wait
def read(p):
    try:
        return p.read_text()
    except FileNotFoundError:
        return None
while True:
    events = {}
    for key, filename in paths.items():
        path = Path(filename)
        done = read(path.parent / 'exit.json')
        present = path.is_file()
        if present or done is not None:
            meta = read(path.parent / 'metadata.json')
            sha = None
            if present:
                with path.open('rb') as f:
                    sha = hashlib.file_digest(f, 'sha256').hexdigest()
            events[key] = dict(meta=meta, exit=done, sha256=sha)
    if events or time.monotonic() >= end:
        print(json.dumps(events))
        break
    time.sleep(min(3, max(0, end - time.monotonic())))
"""


# Wait for an actual lease release, never a timed loop over GPU state. Leave the
# device free for the normal batch worker, which rechecks lane and queue policy.
_WAIT_RELEASE = """
import fcntl, os, sys, threading
released = threading.Event()
def wait_one(f):
    with f:
        fcntl.flock(f, fcntl.LOCK_SH)
    released.set()
waiting = False
for path in sys.argv[2:]:
    try:
        f = open(path, "rb")
    except FileNotFoundError:
        continue
    try:
        fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        waiting = True
        threading.Thread(target=wait_one, args=(f,), daemon=True).start()
    else:
        f.close()
if waiting:
    def cancel_on_disconnect():
        # Local controller closes the SSH input when another host wins.
        os.read(0, 1)
        os._exit(2)
    threading.Thread(target=cancel_on_disconnect, daemon=True).start()
    sys.exit(0 if released.wait(float(sys.argv[1])) else 1)
sys.exit(3)
"""


def wait_for_release(seconds, pool, budget):
    slots = {}
    for lane, dev in batch_run.sweep.slots({"pool": pool, "max_gpus": budget}, budget):
        host = batch_run.submit.ALL_LANES[lane][0]
        slots.setdefault(host, []).append(str(batch_run.gpu_lease_path(dev)))
    with ExitStack() as stack, selectors.DefaultSelector() as done:
        for host, locks in slots.items():
            cmd = shlex.join([batch_run.submit.REMOTE_PYTHON, "-c", _WAIT_RELEASE, str(seconds), *locks])
            child = stack.enter_context(
                subprocess.Popen(
                    [*_SSH, host, cmd],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                )
            )
            assert child.stdout is not None
            done.register(child.stdout, selectors.EVENT_READ, child)
        while done.get_map():
            for key, _ in done.select():
                child = key.data
                if not child.stdout.read(1):
                    done.unregister(key.fileobj)
                    if child.wait() == 0:
                        return True
    return False


def ready(paths, wait):
    remote = shlex.join([batch_run.submit.REMOTE_PYTHON, "-c", _READ_READY])
    data = subprocess.check_output(
        [*_SSH, batch_run.submit.LOCK_HOST, remote],
        input=json.dumps([paths, wait]),
        text=True,
        timeout=wait + 60,
    )
    return parse(data)


def _value(args, option):
    if args and args[-1] == option:
        raise ValueError(f"missing value for {option}")
    values = [
        args[i + 1] if x == option else x.split("=", 1)[1]
        for i, x in enumerate(args)
        if x == option or x.startswith(option + "=")
    ]
    if len(values) != 1 or not values[0].isdecimal() or int(values[0]) <= 0:
        raise ValueError(f"expected one positive {option}")
    return int(values[0])


def _ambiguous(arg):
    # Reject argparse abbreviations that could redirect the output or override
    # the registered schedule, even if the full option appears elsewhere.
    flag = arg.partition("=")[0]
    if "{out}" in arg:
        return True
    if not flag.startswith("--") or flag in ("--steps", "--save-every"):
        return False
    return any(k.startswith(flag) for k in ("--out", "--resume", "--steps", "--save-every"))


def register(training, revision, at, names=None, replicate=""):
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("use the immutable 40-character training revision")
    plan: dict = dict(**training, sha=revision, replicate=replicate)
    plan["job"] = digest(plan)
    points = {p["name"]: p for p in plan["points"]}
    selected = names if names is not None else list(points)
    if not selected or not set(selected) <= points.keys() or len(set(selected)) != len(selected):
        raise ValueError("empty, duplicate or unknown training point")
    targets = {}
    for name in selected:
        p = points[name]
        args = p["args"]
        if (
            p["module"] not in ("research.domain_study.train_domain", "research.official_lopt.train")
            or p["out_flag"] != "--out"
            or any(_ambiguous(x) for x in args)
        ):
            raise ValueError(f"{name}: need a fresh official/domain training point with standard output")
        steps, every = _value(args, "--steps"), _value(args, "--save-every")
        for value in at:
            step = steps if value == "final" else int(value)
            if not 0 < step <= steps or (step != steps and step % every):
                raise ValueError(f"{name}: step {step} is not a scheduled checkpoint")
            key = valid_name(f"{name}-k{step:06d}")
            path = batch_run.STORE / plan["job"] / name / f"weights_{step:06d}.pt"
            targets[key] = dict(name=name, step=step, path=str(path))
    if not targets:
        raise ValueError("select at least one checkpoint")
    return dict(training=plan, revision=revision, targets=targets)


def cold_manifest(reg, events):
    plan = reg["training"]
    source = {p["name"]: p for p in plan["points"]}
    points = []
    for key, notice in sorted(events.items()):
        t = reg["targets"][key]
        p = source[t["name"]]
        folder = Path(t["path"]).parent
        if not notice["meta"]:
            raise ValueError(f"{key}: missing training launch")
        exit_event = batch_run.validate(plan, p, folder, notice["exit"], notice["meta"])
        if exit_event and (exit_event["rc"] or exit_event["timed_out"] or exit_event.get("stalled")):
            raise ValueError(f"{key}: training failed, inspect {folder}")
        if not re.fullmatch("[a-f0-9]{64}", notice["sha256"] or ""):
            raise ValueError(f"{key}: missing numbered weight at training exit")
        args = [
            "cold",
            "--scene",
            "all",
            "--weights",
            t["path"],
            "--weights-kind",
            "ema",
            "--step",
            str(t["step"]),
            "--out",
            "{out}/cold",
        ]
        points.append(experiment.point(key, "research.official_lopt.matched_eval", args, 1200))
    # Job identity must not depend on whether training has already exited.
    ids = {k: n["sha256"] for k, n in events.items()}
    return dict(name="live-cold-" + digest([plan["job"], ids])[:24], points=points)


def scores(folder, reg, events, manifest):
    experiment.check_batch(folder, reg, manifest)
    result = {}
    for key, event in events.items():
        target = reg["targets"][key]
        expected = (event["sha256"], "ema", target["step"])
        root = folder / key / "cold"
        data = {s: experiment.read(root / f"{s}.cold.json") for s in COLD_SCENES}
        identity = None
        for row in data.values():
            model = (_identity(row["baseline"], RELEASE), _identity(row["model"], expected))
            if row["model"]["weights"] != target["path"] or (identity is not None and identity != model):
                raise ValueError(f"{key}: inconsistent checkpoint identity")
            identity = model
        result[key] = dict(**target, sha256=expected[0], groups=metrics.score(data)["groups"])
    return result


def _dispatch(path, revision, mirror, max_gpus, task, wait, pool="eval"):
    deadline = time.monotonic() + wait
    while True:
        report = batch_run.dispatch(
            path,
            ref=revision,
            sync=False,
            pool=pool,
            max_gpus=max_gpus,
            task_parent=task,
            collect_dir=mirror,
            refill_on_completion=True,
        )
        if mirror.exists():
            return
        left = int(deadline - time.monotonic())
        if left > 0 and report["status"] == "pending" and not report["missing"]:
            # Interrupted after every point launched. Wait only for durable receipts.
            report = batch_run.dispatch(path, ref=revision, reconcile=True, wait_exit=left, collect_dir=mirror)
            if mirror.exists():
                return
        reason = report.get("collection_error") or report.get("dispatch_error") or report["status"]
        if report["status"] in ("invalid", "failed"):
            raise ValueError(f"{path}: {reason}")
        left = deadline - time.monotonic()
        if not (
            left > 0
            and report["status"] == "pending"
            and report["missing"]
            and not report["failed"]
            and not report.get("transport_errors")
            and wait_for_release(left, pool, min(max_gpus, len(report["missing"])))
        ):
            raise experiment.Pending(f"{path}: {reason}")


def execute(out, lock, *, audit=False, wait=14400, max_gpus=6, task=None, pool="eval"):
    reg = experiment.read(out / "plan.json")
    if digest(reg) != lock:
        raise ValueError("cold plan lock mismatch")
    remaining = {key: t["path"] for key, t in reg["targets"].items()}
    reports = {}
    index = 0
    # Freeze each group before dispatch. On restart always resume the same job,
    # even if additional files have since appeared or the original SSH link died.
    while remaining:
        wave = out / f"wave-{index:04d}"
        if not wave.exists():
            if audit:
                raise experiment.Pending(f"unobserved checkpoints: {list(remaining)}")
            events = ready(remaining, wait)
            if not events:
                raise experiment.Pending(f"no new numbered weights: {list(remaining)}")
            manifest = cold_manifest(reg, events)
            with tempfile.TemporaryDirectory(dir=out) as temp:
                stage = Path(temp) / "wave"
                stage.mkdir()
                study.write(stage / "sources.json", events)
                study.write(stage / "cold.json", manifest)
                stage.rename(wave)
        events = experiment.read(wave / "sources.json")
        if not events or not events.keys() <= remaining.keys():
            raise ValueError(f"duplicate or unknown checkpoint in {wave}")
        manifest = cold_manifest(reg, events)
        path = wave / "cold.json"
        if experiment.read(path) != manifest or batch_run.load_manifest(path) != manifest:
            raise ValueError(f"changed cold manifest: {path}")
        mirror = wave / "results"
        if not mirror.exists():
            if audit:
                raise experiment.Pending(f"missing mirror: {mirror}")
            _dispatch(path, reg["revision"], mirror, max_gpus, task, wait, pool)
        rows = scores(mirror, reg, events, manifest)
        reports.update(rows)
        for key in events:
            remaining.pop(key)
        if not audit:
            print(json.dumps(dict(wave=index, diagnostic_only=True, results=rows), allow_nan=False), flush=True)
        index += 1
    if len(list(out.glob("wave-*"))) != index:
        raise ValueError("unexpected extra cold wave")
    return dict(lock=lock, training_job=reg["training"]["job"], diagnostic_only=True, results=reports)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    plan = commands.add_parser("plan")
    plan.add_argument("training", type=Path)
    plan.add_argument("--revision", required=True)
    plan.add_argument("--replicate", default="")
    plan.add_argument("--job", help="expected job from the training dispatcher or its --plan output")
    plan.add_argument("--at", nargs="+", default=["final"], help="saved steps or final, per training point")
    plan.add_argument("--point", action="append", help="restrict diagnostics to a named point (repeatable)")
    plan.add_argument("--out", type=Path, required=True)
    for action in ("run", "audit"):
        sub = commands.add_parser(action)
        sub.add_argument("--out", type=Path, required=True)
        sub.add_argument("--lock", required=True)
        if action == "run":
            sub.add_argument("--wait", type=int, default=14400, help="seconds to wait per checkpoint event")
            sub.add_argument("--max-gpus", type=int, default=6)
            sub.add_argument(
                "--pool",
                choices=("eval", "auto", "ddp"),
                default="eval",
                help="use batch-run lane policy, defaulting to evaluation cards",
            )
            sub.add_argument("--task")
    a = cli.parse_args()
    try:
        if a.action == "plan":
            reg = register(batch_run.load_manifest(a.training), a.revision, a.at, a.point, a.replicate)
            if a.job is not None and a.job != reg["training"]["job"]:
                raise ValueError("training job mismatch: check manifest, revision and replicate")
            a.out.mkdir(parents=True)
            study.write(a.out / "plan.json", reg)
            print(f"Training job {reg['training']['job']} · {len(reg['targets'])} checkpoints", file=sys.stderr)
            print(digest(reg))
            return
        if a.action == "audit":
            result = execute(a.out, a.lock, audit=True)
        else:
            if a.wait < 0 or not 1 <= a.max_gpus <= 22:
                cli.error("expected --wait >= 0 and 1..22 GPUs")
            with (a.out / "plan.json").open() as plan_file:
                fcntl.flock(plan_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                result = execute(a.out, a.lock, wait=a.wait, max_gpus=a.max_gpus, task=a.task, pool=a.pool)
                if not (a.out / "report.json").exists():
                    with tempfile.TemporaryDirectory(dir=a.out) as temp:
                        staged = Path(temp) / "report.json"
                        study.write(staged, result)
                        staged.rename(a.out / "report.json")
        if (a.out / "report.json").exists() and experiment.read(a.out / "report.json") != result:
            raise ValueError("stored diagnostic report differs from evidence")
        print(json.dumps(result, allow_nan=False, indent=2))
    except experiment.Pending as exc:
        cli.exit(3, f"{exc}. Continue with the same run command.\n")
    except (OSError, ValueError, KeyError, TypeError, IndexError, RuntimeError, subprocess.SubprocessError) as exc:
        cli.exit(2, f"cold diagnostics: {exc}\n")


if __name__ == "__main__":
    main()
