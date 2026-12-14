"""Submit replayable, single-factor development experiments from a committed SHA."""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import fcntl
import json
import math
import os
import re
import shlex
import subprocess
import sys
import time
from collections import deque

import board
import submit
from preflight import digest, valid_name

DEFAULT_CKPT = "/data/shared/runs/unified/npco_v2/weights_ema_000800.pt"
ALIASES = {
    "membrane": "spec_membrane_lock",
    "buckling": "nonlin_buckling_strip",
    "large_dt": "time_large_dt_coupled",
    "4way": "nonlin_coupled_4way",
}

FLOAT_NONNEG_PARAMS = frozenset({"w_d", "w_c", "amg_contact_mult"})
FLOAT_POS_PARAMS = frozenset({"proposal_vcycle_clip", "tier1_init_step"})
INT_PARAMS: dict[str, tuple[int, int]] = {
    "tier1_n_cg": (0, 128),
    "max_escalations": (0, 64),
    "amg_refresh_interval": (1, 128),
}
CHOICE_PARAMS: dict[str, frozenset[str]] = {
    "subspace_mode": frozenset({"anchored_4d", "num_2d"}),
}
VALID_SWEEP_PARAMS = FLOAT_NONNEG_PARAMS | FLOAT_POS_PARAMS | frozenset(INT_PARAMS) | frozenset(CHOICE_PARAMS) | {"baseline"}


def write(path, value):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def location(job):
    if not re.fullmatch("[0-9a-f]{64}", job):
        raise ValueError("Invalid sweep ID")
    return board.HOME / "sweeps" / job


def plan(args):
    if args.direct and args.review:
        raise ValueError("--review requires T3")
    param, sep, raw = args.param.partition("=")
    if param not in VALID_SWEEP_PARAMS:
        allowed = ", ".join(sorted(VALID_SWEEP_PARAMS))
        raise ValueError(f"Unknown sweep parameter {param!r}; choose from: {allowed}")
    if param == "baseline":
        if args.param != "baseline":
            raise ValueError("Use --param baseline without values")
        values: list[object] = [None]
    else:
        if not sep or not raw.strip():
            raise ValueError(f"Expected {param}=<comma-separated values>")
        tokens = [tok.strip() for tok in raw.split(",")]
        if param in INT_PARAMS:
            lo, hi = INT_PARAMS[param]
            values = [int(v) for v in tokens]
            if not all(lo <= v <= hi for v in values):
                raise ValueError(f"{param} values must satisfy {lo} <= v <= {hi}")
        elif param in FLOAT_NONNEG_PARAMS:
            values = [float(v) for v in tokens]
            if not all(math.isfinite(v) and v >= 0.0 for v in values):
                raise ValueError(f"{param} values must be finite and non-negative")
        elif param in FLOAT_POS_PARAMS:
            values = [float(v) for v in tokens]
            if not all(math.isfinite(v) and v > 0.0 for v in values):
                raise ValueError(f"{param} values must be finite and positive")
        else:
            allowed_choices = CHOICE_PARAMS[param]
            values = tokens
            if not all(v in allowed_choices for v in values):
                raise ValueError(f"{param} values must be in {sorted(allowed_choices)}")
    scenes = [ALIASES.get(s, s) for s in args.scenes.split(",")]
    ks = [int(k) for k in args.K.split(",")]
    if not all(re.fullmatch("[a-z0-9_]+", s) for s in scenes) or not 1 <= min(ks) <= max(ks) <= 1024:
        raise ValueError("Invalid scene/K")
    if any(len(set(v)) != len(v) for v in (ks, scenes, values)):
        raise ValueError("Duplicate axis entry; use --replicate to repeat a measurement")
    if not (1 <= args.max_gpus <= 22 and 1 <= args.timeout <= 3600 and 0 <= args.seed < 2**32):
        raise ValueError("Invalid GPU cap, timeout or seed")
    return dict(
        name=valid_name(args.name),
        ckpt=args.ckpt,
        param=param,
        values=values,
        ks=ks,
        scenes=scenes,
        backend=args.backend,
        seed=args.seed,
        replicate=args.replicate,
        max_gpus=args.max_gpus,
        timeout=args.timeout,
        pool=args.pool,
        stop_on_pass=args.stop_on_pass,
        review=args.review,
    )


def remote(host, checkout, action, request, timeout):
    command = shlex.join(
        [
            "timeout",
            "--kill-after=10s",
            str(timeout),
            submit.REMOTE_PYTHON,
            "-u",
            "scripts/cluster/sweep_worker.py",
            action,
            json.dumps(request),
        ]
    )
    proc = subprocess.run(
        [
            "ssh",
            "-o",
            "ConnectTimeout=8",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=3",
            host,
            f"cd {shlex.quote(checkout)} && PYTHONPATH=src OMP_NUM_THREADS=2 {command}",
        ],
        capture_output=True,
        text=True,
        timeout=timeout + 60,
    )
    for line in reversed(proc.stdout.splitlines()):
        if not proc.returncode and line.startswith("NEDO_RESULT "):
            return json.loads(line[12:])
    raise RuntimeError(f"{host} {action} exit {proc.returncode}: " + (proc.stdout + proc.stderr)[-1800:])


def slots(spec, count):
    """Pack whole idle training lanes first, then borrow individual evaluation cards."""
    budget = min(count, spec["max_gpus"])
    result = []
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


def free_slots(spec, count):
    possible = slots(spec, count)

    def busy(host):
        try:
            return submit._busy_gpu_indices(host)
        except (OSError, subprocess.SubprocessError):
            return set(range(submit.HOST_GPU_COUNTS[host]))

    hosts = sorted({submit.ALL_LANES[lane][0] for lane, _ in possible})
    with futures.ThreadPoolExecutor(max_workers=3) as ex:
        used = dict(zip(hosts, ex.map(busy, hosts)))
    result = []
    ddp_limit = min(count, spec["max_gpus"]) // 4 * 4 if spec["pool"] == "auto" else 16
    for lane in dict.fromkeys(l for l, _ in possible):
        host, devs, _ = submit.ALL_LANES[lane]
        if lane in submit.DDP_LANES and (len(result) >= ddp_limit or set(map(int, devs.split(","))) & used[host]):
            continue
        result.extend((lane, d) for d in devs.split(",") if int(d) not in used[host])
    return result


def task_list(spec):
    return [
        {
            **spec["inputs"],
            "seed": spec["seed"],
            "replicate": spec["replicate"],
            "ks": spec["ks"],
            "backend": spec["backend"],
            "param": spec["param"],
            "value": v,
        }
        for v in spec["values"]
    ]


def validate(task, result):
    expected = [(s, k) for s in task["refs"] for k in task["ks"]]
    if (
        result["key"] != digest(task)
        or result["task"] != task
        or [(r["scene"], r["k"]) for r in result["rows"]] != expected
        or any(r["backend"] != task["backend"] or type(r["passed"]) is not bool for r in result["rows"])
    ):
        raise ValueError("Wrong experiment, backend or missing A/B rows")


def dispatch(spec, out):
    """Completion events drive work stealing. No GPU polls or coordinator heartbeat."""
    start = time.monotonic()
    tasks = task_list(spec)
    todo = deque()
    results = {}
    for i, task in enumerate(tasks):
        path = out / f"{i}.json"
        if path.exists():
            result = json.loads(path.read_text())
            validate(task, result)
            results[i] = result
        else:
            todo.append(i)

    def enough():
        return spec["stop_on_pass"] and any(all(r["passed"] for r in v["rows"]) for v in results.values())

    def run(i, slot):
        lane, dev = slot
        return remote(
            submit.ALL_LANES[lane][0],
            spec["checkout"],
            "execute",
            dict(lane=lane, dev=dev, ckpt=spec["ckpt"], task=tasks[i]),
            spec["timeout"],
        )

    cancelled = out / "cancel"
    errors = []
    if todo and not enough() and not cancelled.exists():
        choices = deque(free_slots(spec, len(todo)))
        running = {}
        with futures.ThreadPoolExecutor(max_workers=spec["max_gpus"]) as pool:
            while running or todo:
                while (
                    choices
                    and todo
                    and len(running) < spec["max_gpus"]
                    and not enough()
                    and not cancelled.exists()
                    and not errors
                ):
                    i, slot = todo.popleft(), choices.popleft()
                    running[pool.submit(run, i, slot)] = (i, slot, time.time())
                if not running:
                    break
                done, _ = futures.wait(running, return_when=futures.FIRST_COMPLETED)
                for future in done:
                    i, slot, launched = running.pop(future)
                    try:
                        result = future.result()
                        if result.get("busy"):
                            todo.appendleft(i)
                            continue
                        validate(tasks[i], result)
                        result.update(dispatched=launched, finished=time.time())
                        write(out / f"{i}.json", result)
                        results[i] = result
                        choices.appendleft(slot)
                    except Exception as exc:
                        errors.append(f"point {i}: {exc}")
        if errors:
            raise RuntimeError("\n".join(errors))
    if todo and not enough() and not cancelled.exists():
        raise RuntimeError("Pending work: no matching unlocked slot or task is still active. Resume on release.")
    status = "cancelled" if cancelled.exists() else ("early_stop" if todo else "complete")
    ordered = [results[i] for i in sorted(results)]
    report = dict(
        status=status,
        name=spec["name"],
        git_sha=spec["inputs"]["git_sha"],
        job=spec["job"],
        planned=len(tasks),
        completed=len(ordered),
        results=ordered,
        wall_s=time.time() - spec["submitted"],
        setup_s=spec.get("setup_s"),
        dispatch_s=time.monotonic() - start,
        gpu_s=sum(r["wall_s"] for r in ordered if not r["cached"]),
        explosions=sum(row["exploded"] for r in ordered for row in r["rows"]),
    )
    write(out / "summary.json", report)
    return report


def stage(job, action):
    out = location(job)
    spec = json.loads((out / "plan.json").read_text())
    if spec["job"] != job or digest(task_list(spec)) != job:
        raise ValueError("Plan changed")
    summary = out / "summary.json"
    if action == "inspect":
        return {"name": spec["name"], "points": len(spec["values"]), "review": spec["review"]}
    if action == "cancel":
        if not summary.exists():
            (out / "cancel").touch()
        return {"job": job, "cancel_pending": not summary.exists()}
    with (out / "dispatch.lock").open("a+") as lock:
        if action == "execute":
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if not summary.exists():
                try:
                    dispatch(spec, out)
                except Exception as e:
                    write(out / "error.json", dict(time=time.time(), error=str(e)))
                    raise
                finally:
                    submit.kick_queue()
        if not summary.exists():
            return dict(
                job=job,
                completed=sum((out / f"{i}.json").exists() for i in range(len(spec["values"]))),
                planned=len(spec["values"]),
                last_error=json.loads((out / "error.json").read_text()) if (out / "error.json").exists() else None,
            )
        report = json.loads(summary.read_text())
        if action == "finish":
            board.finish(
                job,
                "cancelled" if report["status"] == "cancelled" else "complete",
                str(summary),
                task_id=spec.get("board_task"),
                parent_task=spec.get("parent_task"),
                name=spec["name"],
                prefix="sweep",
            )
        return {**{k: v for k, v in report.items() if k != "results"}, "summary": str(summary)}


def launch(args):
    start = time.monotonic()
    spec = plan(args)
    if args.plan:
        return spec
    checkout = subprocess.check_output(["bash", str(submit.SYNC_SCRIPT), "HEAD"], text=True).strip()
    spec.update(
        checkout=checkout,
        inputs=remote(submit.LOCK_HOST, checkout, "prepare", {k: spec[k] for k in ("ckpt", "scenes", "backend")}, 120),
    )
    job = digest(task_list(spec))
    out = location(job)
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (out / "create.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = out / "plan.json"
        if path.exists():
            previous = json.loads(path.read_text())
            if any(previous[k] != spec[k] for k in ("stop_on_pass", "review", "pool", "max_gpus", "timeout")):
                raise ValueError("Existing job has different execution options. Reuse its plan or set --replicate")
        task_id = board.register(job, spec["name"], args.task, prefix="sweep")
        if not path.exists():
            write(
                path,
                {
                    **spec,
                    "setup_s": time.monotonic() - start,
                    "submitted": time.time(),
                    "job": job,
                    "board_task": task_id,
                    "parent_task": args.task,
                },
            )
    print(f"[sweep] {job} -> {out}", file=sys.stderr, flush=True)
    if args.direct:
        stage(job, "execute")
        return stage(job, "finish")
    info = subprocess.check_output(
        ["t3", "workflow", "start", "nedo-sweep", "--key", job, "--input", json.dumps({"job": job}), "--json"],
        text=True,
    )
    return {"job": job, "workflow": json.loads(info)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    if sys.argv[1:2] == ["stage"]:
        p.add_argument("stage")
        p.add_argument("action", choices=["inspect", "execute", "finish", "status", "cancel"])
        p.add_argument("job")
        args = p.parse_args()
        print(json.dumps(stage(args.job, args.action)))
        return
    p.add_argument("name")
    p.add_argument("--ckpt", default=DEFAULT_CKPT)
    p.add_argument("--param", default="baseline")
    p.add_argument("--scenes", default="membrane")
    p.add_argument("--K", default="8")
    p.add_argument("--max-gpus", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--replicate", default="")
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--pool", choices=["auto", "ddp", "eval"], default="auto")
    p.add_argument("--backend", choices=["fused", "eager"], default="fused")
    p.add_argument("--task", help="Optional parent Vercel Board task ID to link updates to")
    for flag in ("stop-on-pass", "plan", "direct", "review"):
        p.add_argument("--" + flag, action="store_true")
    print(json.dumps(launch(p.parse_args()), indent=2))


if __name__ == "__main__":
    main()
