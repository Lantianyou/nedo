"""Register, execute and audit paired trials on the pinned official suite."""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import subprocess
import sys
from pathlib import Path

from research.official_lopt.acceptance import RELEASE, _identity, read_native
from research.official_lopt.decision import MIN_REPEATS, ROLES, screen
from research.official_lopt.metrics import METRIC, NOISE, score
from research.official_lopt.protocol import COLD_SCENES, ROOT, SCENES, parse, sha
from research.official_lopt.training_log import check_job
from scripts.cluster.preflight import digest

MODULE = "research.official_lopt.study"
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OFFICIAL = ROOT / "checkpoints/2026-12-08.pt"
ERRORS = (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, ArithmeticError)


def _code():
    return digest({p.name: sha(p) for p in [*HERE.glob("*.py"), HERE / "protocol.json"]})


def registration(revision, nonce, repeats, weights, checkpoint, kind, step):
    if (
        not re.fullmatch("[0-9a-f]{40}", revision)
        or not re.fullmatch("[0-9a-f]{32}", nonce)
        or type(repeats) is not int
        or repeats < MIN_REPEATS
        or type(step) is not int
        or not re.fullmatch("[0-9a-f]{64}", checkpoint)
        or kind not in ("online", "ema")
        or not Path(weights).is_absolute()
        or any(c in weights for c in "{}")
    ):
        raise ValueError("invalid registration")
    if checkpoint == RELEASE[0]:
        if (checkpoint, kind, step) != RELEASE or Path(weights) != OFFICIAL:
            raise ValueError("release control requires the pinned online release")
    elif step <= 0 or Path(weights) == OFFICIAL:
        raise ValueError("candidate requires a distinct checkpoint and a positive training step")
    return dict(
        schema="official-study-v1",
        code=_code(),
        metric=METRIC,
        noise=NOISE,
        revision=revision,
        nonce=nonce,
        repeats=repeats,
        weights=str(weights),
        checkpoint=checkpoint,
        kind=kind,
        step=step,
    )


def validate(reg):
    fields = ("revision", "nonce", "repeats", "weights", "checkpoint", "kind", "step")
    if reg != registration(*(reg[k] for k in fields)):
        raise ValueError("study inputs, code or decision policy changed")


def manifest(reg):
    validate(reg)
    points = []
    for i in range(reg["repeats"]):
        for scene in SCENES:
            name = f"r{i:03}-{scene}"
            args = [
                "worker",
                "--registration",
                json.dumps(reg, sort_keys=True, separators=(",", ":")),
                "--trial",
                str(i),
                "--scene",
                scene,
            ]
            points.append(
                dict(name=name, script=None, module=MODULE, args=args, env={}, out_flag="--out", timeout=3600)
            )
    return {"name": "official-" + digest(reg)[:24], "points": points}


def job_id(reg, batch):
    # Same normalized manifest as scripts.cluster.batch_run, no name or replicate overrides.
    return digest({**batch, "sha": reg["revision"], "replicate": ""})


def write(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, allow_nan=False, indent=2)
        f.write("\n")


def _files(folder):
    return {str(p.relative_to(folder)): sha(p) for p in folder.rglob("*") if p.is_file()}


def runtime():
    import platform

    import numpy
    import torch
    import triton
    import warp

    return dict(
        python=platform.python_version(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        warp=warp.__version__,
        triton=triton.__version__,
        numpy=numpy.__version__,
        gpu=torch.cuda.get_device_name(),
        capability=list(torch.cuda.get_device_capability()),
        driver=torch.cuda.driver_version()
        if hasattr(torch.cuda, "driver_version")
        else Path("/proc/driver/nvidia/version").read_text().splitlines()[0],
        tf32_override=os.getenv("NVIDIA_TF32_OVERRIDE"),
        omp=os.getenv("OMP_NUM_THREADS"),
    )


def check_runtime(env):
    if (
        not all(env[k] for k in ("python", "torch", "cuda", "warp", "triton", "numpy", "driver"))
        or env["gpu"] != "NVIDIA GeForce RTX 4090"
        or env["capability"] != [8, 9]
        or env["omp"] != "2"
        or env["tf32_override"] not in (None, "0")
    ):
        raise ValueError("unexpected runtime")


def _metadata(meta, reg, point, job, path):
    if (
        meta["job"] != job
        or meta["name"] != point["name"]
        or meta["sha"] != reg["revision"]
        or not meta["slot"]
        or meta["command"][1:] != ["-u", "-m", MODULE, *point["args"], "--out", path]
        or Path(path).name != point["name"]
        or Path(path).parent.name != job
    ):
        raise ValueError("wrong job, revision, point or command")


def worker(reg, trial, scene, out):
    # Create before loading weights. A rerun, including --force after a crash, cannot erase this attempt.
    write(
        out / "attempt.json",
        dict(registration=digest(reg), trial=trial, scene=scene, metadata=sha(out / "metadata.json")),
    )
    batch = manifest(reg)
    if not 0 <= trial < reg["repeats"]:
        raise ValueError("trial outside registration")
    point = batch["points"][trial * len(SCENES) + list(SCENES).index(scene)]
    meta = parse((out / "metadata.json").read_bytes())
    _metadata(meta, reg, point, job_id(reg, batch), str(out))
    if (REPO / ".nedo_sha").read_text().strip() != reg["revision"] or meta["slot"].split(":")[-1] != os.environ[
        "CUDA_VISIBLE_DEVICES"
    ]:
        raise ValueError("wrong checkout or device")
    env = runtime()
    if sha(Path(reg["weights"])) != reg["checkpoint"]:
        raise ValueError("wrong checkpoint bytes")
    data = out / "data"
    data.mkdir()
    order = ROLES if trial % 2 == 0 else ROLES[::-1]
    for role in order:
        # Independent processes prevent global patches, random streams and CUDA graphs leaking between arms.
        cmd = [sys.executable, "-m", MODULE, "native", "--scene", scene, "--out", str(data / role)]
        if role == "candidate":
            cmd.extend(["--weights", reg["weights"], "--kind", reg["kind"], "--step", str(reg["step"])])
        subprocess.run(cmd, check=True)
    if scene in COLD_SCENES:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "research.official_lopt.matched_eval",
                "cold",
                "--scene",
                scene,
                "--weights",
                reg["weights"],
                "--weights-kind",
                reg["kind"],
                "--step",
                str(reg["step"]),
                "--out",
                str(data / "cold"),
            ],
            check=True,
        )
    write(out / "receipt.json", dict(attempt=sha(out / "attempt.json"), runtime=env, files=_files(data)))


def _read_point(folder, reg, point, job, trial, scene, event):
    check_job(folder)
    meta = parse((folder / "metadata.json").read_bytes())
    status = parse((folder / "exit.json").read_bytes())
    _metadata(meta, reg, point, job, status["path"])
    if status != event or status["cached"] is not False:
        raise ValueError("stale or mismatched exit")
    attempt = parse((folder / "attempt.json").read_bytes())
    if attempt != dict(registration=digest(reg), trial=trial, scene=scene, metadata=sha(folder / "metadata.json")):
        raise ValueError("wrong attempt or overwritten metadata")
    receipt = parse((folder / "receipt.json").read_bytes())
    data = folder / "data"
    expected_files = {
        f"{role}/{scene}.{suffix}" for role in ROLES for suffix in ("native.json", "result.json", "metrics.jsonl")
    }
    if scene in COLD_SCENES:
        expected_files.add(f"cold/{scene}.cold.json")
    if (
        receipt["attempt"] != sha(folder / "attempt.json")
        or set(receipt["files"]) != expected_files
        or receipt["files"] != _files(data)
    ):
        raise ValueError("unsealed, changed or additional data")
    env = receipt["runtime"]
    check_runtime(env)
    target = (reg["checkpoint"], reg["kind"], reg["step"])
    models = {}
    maxima = {}
    for role, spec in zip(ROLES, (RELEASE, target), strict=True):
        model, m, compiled = read_native(data / role, scene, spec)
        if model["arch"] != "official" and model["model_source_sha256"] != sha(HERE / "models.py"):
            raise ValueError("wrong model implementation")
        if compiled:
            raise ValueError("unexpected compiled model")
        models[role] = model
        maxima[role] = m
    cold = None
    if scene in COLD_SCENES:
        cold = parse((data / "cold" / f"{scene}.cold.json").read_bytes())
        if (
            _identity(cold["baseline"], RELEASE) != models["release"]
            or _identity(cold["model"], target) != models["candidate"]
        ):
            raise ValueError("native and frozen model identities differ")
    return dict(models=models, runtime=env), maxima, cold


def audit(reg, lock, root):
    if digest(reg) != lock:
        raise ValueError("registration digest mismatch")
    batch = manifest(reg)
    job = job_id(reg, batch)
    expected = {p["name"] for p in batch["points"]}
    errors = {}
    events = {}
    try:
        summary = parse((root / "summary.json").read_bytes())
        events = {event["name"]: event for event in summary["results"]}
        if (
            summary["job"] != job
            or summary["sha"] != reg["revision"]
            or summary["name"] != batch["name"]
            or summary["status"] != "complete"
            or summary["failed"]
            or summary["pending"]
            or summary["error"]
            or len(summary["results"]) != len(expected)
            or set(events) != expected
            or any(summary[k] != len(expected) for k in ("planned", "completed", "succeeded"))
            or {p.name for p in root.iterdir() if p.is_dir()} != expected
        ):
            errors["batch"] = "incomplete, duplicated, extra or failed jobs"
    except ERRORS as exc:
        errors["batch"] = str(exc)
    identity = None
    trials = []
    points = iter(batch["points"])
    for i in range(reg["repeats"]):
        native = {}
        records = {}
        for name in SCENES:
            point = next(points)
            key = point["name"]
            try:
                event = events.get(key)
                if event and event.get("error"):
                    raise ValueError(event["error"])
                stamp, n, c = _read_point(root / key, reg, point, job, i, name, event)
                if identity is None:
                    identity = stamp
                if stamp != identity:
                    raise ValueError("different runtime or model")
                native[name] = n
                if c is not None:
                    records[name] = c
            except ERRORS as exc:
                errors[key] = str(exc)
        if len(native) == len(SCENES):
            try:
                trials.append(dict(native=native, score=score(records)))
            except ERRORS as exc:
                errors[f"r{i:03}"] = str(exc)
    base = dict(registration=lock, job=job, planned=len(expected), errors=errors, promotion="not_assessed")
    if errors:
        return {**base, "verdict": "invalid"}
    return {**base, **screen(trials, control=reg["checkpoint"] == RELEASE[0]), "identity": identity, "trials": trials}


def _weights(p):
    p.add_argument("--weights", default=str(OFFICIAL))
    p.add_argument("--kind", choices=("online", "ema"), default="online")
    p.add_argument("--step", type=int, default=-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    plan = sub.add_parser("plan")
    _weights(plan)
    plan.add_argument("--sha256", default=RELEASE[0])
    plan.add_argument("--repeats", type=int, default=MIN_REPEATS)
    plan.add_argument("--out", type=Path, required=True)
    read = sub.add_parser("audit")
    read.add_argument("--registration", type=Path, required=True)
    read.add_argument("--lock", required=True)
    read.add_argument("--results", type=Path, required=True)
    w = sub.add_parser("worker")
    w.add_argument("--registration", required=True)
    w.add_argument("--trial", type=int, required=True)
    n = sub.add_parser("native")
    _weights(n)
    for p in (n, w):
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--scene", choices=SCENES, required=True)
    a = parser.parse_args()
    if a.mode == "worker":
        worker(parse(a.registration), a.trial, a.scene, a.out)
    elif a.mode == "native":
        import torch
        from research.official_lopt.native import run_native

        torch.manual_seed(317)
        run_native(a.scene, Path(a.weights), a.kind, a.step, a.out)
    elif a.mode == "plan":
        if subprocess.check_output(["git", "status", "--porcelain", "--", str(HERE)], cwd=REPO):
            parser.error("commit the study implementation before registering a cluster batch")
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=REPO).strip()
        reg = registration(revision, secrets.token_hex(16), a.repeats, a.weights, a.sha256, a.kind, a.step)
        a.out.mkdir(parents=True, exist_ok=False)
        write(a.out / "registration.json", reg)
        write(a.out / "batch.json", manifest(reg))
        print(digest(reg))
    else:
        try:
            report = audit(parse(a.registration.read_bytes()), a.lock, a.results)
            print(json.dumps(report, indent=2, allow_nan=False))
        except ERRORS as exc:
            parser.exit(2, f"invalid study: {exc}\n")
        raise SystemExit(
            2
            if report["verdict"] == "invalid"
            else int(report["verdict"] not in ("control_only", "eligible_for_review"))
        )


if __name__ == "__main__":
    main()
