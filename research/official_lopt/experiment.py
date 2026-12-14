"""Pre-register a pair, run or reconcile its batches, and independently replay the evidence."""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import subprocess
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

from research.official_lopt import recipe, study, training_log
from research.official_lopt.protocol import parse, sha
from research.official_lopt.sampling import compare_exposures
from scripts.cluster import batch_run
from scripts.cluster.preflight import digest

ROLES = ("baseline", "candidate")
CONTROLLED = "research.official_lopt.controlled"
PROBE = "scripts.research.official_perturbation"
SCRIPTS = study.REPO / "scripts/research"


def register(spec, revision, nonce):
    if set(spec) != {"seeds", "steps", "kind", "evaluation", "mode", *ROLES}:
        raise ValueError("spec has missing or unrecognized fields")
    seeds = spec["seeds"]
    if (
        not re.fullmatch("[a-f0-9]{40}", revision)
        or not re.fullmatch("[a-f0-9]{32}", nonce)
        or type(seeds) is not list
        or not seeds
        or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds)
        or len(seeds) != len(set(seeds))
        or type(spec["steps"]) is not int
        or not 1 <= spec["steps"] <= 500000
        or spec["kind"] not in ("online", "ema")
        or spec["mode"] not in ("closed_loop", "controlled")
        or (spec["mode"] == "controlled" and (spec["evaluation"] != "pilot" or spec["steps"] > 512))
        or spec["evaluation"] not in ("pilot", "suite")
    ):
        raise ValueError("invalid training plan")
    for role in ROLES:
        arm = spec[role]
        if (
            set(arm) != {"arch", "post_rms"}
            or arm["arch"] not in recipe.ARCHES
            or type(arm["post_rms"]) is not bool
            or (arm["arch"] == "official" and arm["post_rms"])
        ):
            raise ValueError(f"invalid {role}")
    changes = [k for k in ("arch", "post_rms") if spec["baseline"][k] != spec["candidate"][k]]
    if len(changes) != 1:
        raise ValueError("declare exactly one change, arch or post_rms")
    suite = spec["evaluation"] == "suite"
    return dict(
        schema="official-experiment-v1",
        spec=spec,
        change=changes[0],
        revision=revision,
        nonce=nonce,
        code=study._code(),
        recipe=digest(recipe.RECIPE),
        metric=study.METRIC,
        noise=study.NOISE,
        probe_code={p.name: sha(p) for p in SCRIPTS.glob("official_*.py")},
        probe_steps=60 if suite else 10,
        ulps=[1, 4, 16] if suite else [1],
        repeats=study.MIN_REPEATS if suite else 0,
    )


def arms(reg):
    spec = reg["spec"]
    for seed in spec["seeds"]:
        for role in ROLES:
            yield f"s{seed}-{role}", seed, spec[role]


def point(name, module, args, timeout):
    return dict(name=name, module=module, args=args, timeout=timeout, script=None, env={}, out_flag="--out")


def recordings(reg):
    spec = reg["spec"]
    start, end = recipe.RECIPE["config"]["train"]["lr_schedule"]
    points = []
    for seed in spec["seeds"]:
        args = [
            "record",
            "--steps",
            str(spec["steps"]),
            "--source",
            "donor",
            "--seed",
            str(seed),
            "--curriculum",
            "official",
            "--lr",
            str(start["rate"]),
            "--min-lr",
            str(end["rate"]),
        ]
        points.append(point(f"s{seed}", CONTROLLED, args, 1800))
    return dict(name=f"record-{digest(reg)[:24]}", points=points)


def manifest(reg, trained=None, *, streams=None):
    spec = reg["spec"]
    points = []
    for name, seed, arm in arms(reg):
        if trained is None and reg["spec"]["mode"] == "controlled":
            if streams is None:
                raise ValueError("training requires an audited recording")
            stream = streams[str(seed)]
            module = CONTROLLED
            args = [
                "train",
                "--stream",
                stream["path"],
                "--registered-stream",
                stream["stream_manifest_sha256"],
                *recipe.train_args(arm, seed, spec["steps"], controlled=True),
            ]
            timeout = 3600
        elif trained is None:
            module = "research.official_lopt.train"
            args = [*recipe.train_args(arm, seed, spec["steps"]), "--registered-recipe", "--capture-first-incident"]
            timeout = 14400
        else:
            module = PROBE
            args = [
                "--weights",
                trained[name]["path"],
                "--sha256",
                trained[name]["weights_sha256"],
                "--kind",
                spec["kind"],
                "--step",
                str(spec["steps"]),
                "--steps",
                str(reg["probe_steps"]),
                "--ulps",
                *map(str, reg["ulps"]),
                "--out",
                "{out}/probe",
            ]
            timeout = 900
        points.append(point(name, module, args, timeout))
    stage = "train" if trained is None else "probe"
    return dict(name=f"{stage}-{digest(reg)[:24]}", points=points)


def evaluations(reg, trained):
    """Derive every suite registration. No choice of seeds, weights, branch or repeats after training."""
    spec = reg["spec"]
    if reg["repeats"]:
        for name, _, _ in arms(reg):
            row = trained[name]
            nonce = digest([digest(reg), name])[:32]
            yield (
                name,
                study.registration(
                    reg["revision"],
                    nonce,
                    reg["repeats"],
                    row["path"],
                    row["weights_sha256"],
                    spec["kind"],
                    spec["steps"],
                ),
            )


def read(path):
    return parse(path.read_bytes())


def check_batch(root, reg, batch):
    """Use the very same launch/exit checks as the read-only recovery path."""
    job = study.job_id(reg, batch)
    store = batch_run.STORE / job
    plan = dict(**batch, sha=reg["revision"], job=job)
    summary = read(root / "summary.json")
    names = {p["name"] for p in batch["points"]}
    if (
        {p.name for p in root.iterdir() if p.is_dir()} != names
        or summary["job"] != job
        or summary["sha"] != reg["revision"]
        or summary["name"] != batch["name"]
        or summary["status"] != "complete"
        or summary["pending"]
        or summary["failed"]
        or summary["error"]
        or any(summary[k] != len(names) for k in ("completed", "planned", "succeeded"))
    ):
        raise ValueError(f"incomplete or mixed batch: {job}")
    events = []
    for point in batch["points"]:
        folder = root / point["name"]
        meta = (folder / "metadata.json").read_bytes()
        status = batch_run.validate(plan, point, store / point["name"], (folder / "exit.json").read_bytes(), meta)
        if not status or status["rc"] or status.get("error") or status.get("metadata_sha256") != digest(parse(meta)):
            raise ValueError(f"invalid exit: {folder}")
        events.append(status)
    if events != summary["results"]:
        raise ValueError("dispatch summary disagrees with durable exits")
    return store


def collect_file(remote, target):
    """The standard batch mirror skips all checkpoints. Fetch only explicitly selected evidence."""
    if target.exists():
        return
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        path = Path(tmp) / target.name
        try:
            subprocess.run(["scp", "-q", f"{batch_run.submit.LOCK_HOST}:{remote}", str(path)], check=True, timeout=180)
        except subprocess.SubprocessError as exc:
            raise Pending(f"cannot retrieve {remote}") from exc
        os.link(path, target)


def freeze(reg, root, store, *, collect):
    import torch
    from research.official_lopt.controlled_stream import validate_stream_manifest, verify_stream_payload

    streams = {}
    steps = reg["spec"]["steps"]
    for seed in reg["spec"]["seeds"]:
        name = f"s{seed}"
        folder = root / name
        path = folder / "stream_manifest.json"
        m = read(path)
        if (
            m["stream_file"] != "stream.pt"
            or m["seed"] != seed
            or m["steps"] != steps
            or m["schedule_steps"] != steps
            or m["curriculum"] != "official"
            or m["source"] != "donor"
            or m["provenance"] != recipe.stream_provenance()
            or m["config"] != recipe.config(seed, steps)
        ):
            raise ValueError("frozen inputs do not match the registered donor or schedule")
        if collect:
            collect_file(store / name / "stream.pt", folder / "stream.pt")
        validate_stream_manifest(m, manifest_dir=folder, verify_stream_bytes=True)
        verify_stream_payload(torch.load(folder / "stream.pt", map_location="cpu", weights_only=True), m)
        streams[str(seed)] = dict(
            path=str(store / name),
            stream_manifest_sha256=sha(path),
            stream_sha256=m["stream_sha256"],
            step_digests_sha256=m["step_digests_sha256"],
            nonzero_history_items=m["nonzero_history_items"],
        )
    return streams


def incident_evidence(folder, remote, row, *, collect):
    from research.official_lopt import incident

    cap = read(folder / "summary.json")["first_incident_capture"]
    bundle = folder / incident.INCIDENT_DIRNAME
    if not row["review_reasons"]:
        if cap is not None or bundle.exists():
            raise ValueError("unexplained incident evidence")
        return None
    if cap is None or not bundle.is_dir():
        raise ValueError("missing first incident evidence")
    if collect:
        collect_file(remote / bundle.name / incident.SNAPSHOT_FILENAME, bundle / incident.SNAPSHOT_FILENAME)
    _, m, _, checks, provenance = incident.load_and_verify_bundle(bundle, verify_official_source=False)
    if (
        not all(
            checks[k] for k in ("meta_verified", "attempts_verified", "summary_verified", "is_first_incident_in_log")
        )
        or not all(v for k, v in provenance.items() if k != "official_source_verified")
        or cap["dir"] != bundle.name
        or cap["categories"] != m["incident_categories"]
        or cap["incident_resets"] != m["incident_resets"]
        or cap["incident_resets"] != {i: r for i, r in m["recorded_event"]["reset"].items() if r != "horizon"}
    ):
        raise ValueError("incident bundle disagrees with the first anomaly or implementation")
    return cap


def training(reg, root, store, *, collect=False, streams=None):
    from scripts.research.official_checkpoint import load_verified_checkpoint, resolve_checkpoint_spec

    spec = reg["spec"]
    steps = spec["steps"]
    trained, exposure = {}, {}
    for name, seed, arm in arms(reg):
        folder = root / name
        start = read(folder / "meta.json")
        stream = streams[str(seed)] if streams is not None else None
        provenance = recipe.check_meta(start, arm, seed, steps, stream)
        study.check_runtime(start["runtime"])
        recipe.check_schedule(folder, steps)
        weights = f"weights_{steps:06d}.pt"
        if collect:
            collect_file(store / name / weights, folder / weights)
        if stream is None:
            if start["capture_first_incident"] is not True:
                raise ValueError("missing incident capture")
            row = training_log.audit(folder)
            row["first_incident_capture"] = incident_evidence(folder, store / name, row, collect=collect)
        else:
            from research.official_lopt.controlled_stream import audit_run, hash_tensors

            row = audit_run(folder, stream_manifest=root.parent / "streams" / f"s{seed}", verify_stream_bytes=True)
            online = resolve_checkpoint_spec((folder / weights).absolute(), row["weights_sha256"], "online", steps)
            state, _ = load_verified_checkpoint(online)
            if hash_tensors(*state.values()) != row["final_weights_tensor_sha256"]:
                raise ValueError("controlled final parameters disagree with checkpoint")
        if not row["weights_verified"] or not row["optimizer_steps"]:
            raise ValueError(f"missing numbered checkpoint or no optimizer updates: {name}")
        checkpoint = resolve_checkpoint_spec((folder / weights).absolute(), row["weights_sha256"], spec["kind"], steps)
        _, meta = load_verified_checkpoint(checkpoint)
        identity = study._identity(meta, (row["weights_sha256"], spec["kind"], steps))
        if (
            identity["arch"] != arm["arch"]
            or identity["model_config"] != row["model_config"]
            or identity["n_params"] != row["parameters"]
            or identity["ema_decay"] != row["ema_decay"]
            or identity["provenance"] != provenance
            or meta["train_sha"] != reg["revision"]
        ):
            raise ValueError(f"wrong checkpoint contents: {name}")
        trained[name] = dict(row, path=str(store / name / weights), identity=identity, runtime=start["runtime"])
    if len({digest(row["runtime"]) for row in trained.values()}) != 1:
        raise ValueError("different training environments")
    for seed in spec["seeds"]:
        left, right = [root / f"s{seed}-{role}" / "attempts.jsonl" for role in ROLES]
        with left.open() as a, right.open() as b:
            if streams is None:
                exposure[str(seed)] = compare_exposures(a, b)
            else:
                from research.official_lopt.controlled_stream import compare_controlled_exposures

                exposure[str(seed)] = compare_controlled_exposures(a, b)
                if not exposure[str(seed)]["same_exposure"]:
                    raise ValueError("controlled training diverged from the frozen samples")
    return trained, exposure


def verdict(reg, trained, exposure, probes, studies):
    warnings = []
    for name, _, _ in arms(reg):
        warnings.extend(f"{name}: {issue}" for issue in trained[name]["review_reasons"])
        if any(v["first_edge_limit"] is not None for v in probes[name]["response"].values()):
            warnings.append(f"{name}: perturbation edge limit")
        if any(trained[name]["runtime"][k] != probes[name]["runtime"][k] for k in ("cuda", "torch", "warp", "numpy")):
            raise ValueError(f"{name}: training and diagnostic environments differ")
        if reg["repeats"]:
            result = studies[name]
            if (
                result["verdict"] == "invalid"
                or result["identity"]["models"]["candidate"] != trained[name]["identity"]
                or result["identity"]["runtime"] != trained[name]["runtime"]
            ):
                raise ValueError(f"{name}: missing or mismatched evaluation")
            if result["verdict"] != "eligible_for_review":
                warnings.append(f"{name} vs release: {result['verdict']}")
    for seed, row in exposure.items():
        if not row["same_exposure"]:
            warnings.append(f"seed {seed}: different realized inputs")
    return dict(
        verdict="review_required" if warnings else ("checkpoint_review" if reg["repeats"] else "diagnostic_only"),
        warnings=warnings,
        scope=reg["spec"]["mode"],
        architecture_effect="not_assessed",
        promotion="not_assessed",
    )


class Pending(Exception):
    pass


def stage(out, reg, name, batch, action, wait):
    path, root = out / f"{name}.json", out / name
    if not path.exists() and action == "run":
        study.write(path, batch)
    if not path.exists() and action == "reconcile":
        raise Pending(f"{name} has not been dispatched")
    if read(path) != batch or batch_run.load_manifest(path) != batch:
        raise ValueError(f"manifest changed: {path}")
    if action != "audit" and not root.exists():
        report = batch_run.dispatch(
            path,
            ref=reg["revision"],
            collect_dir=root,
            reconcile=action == "reconcile",
            wait_exit=wait,
        )
        if report.get("collection_error") or report["status"] in ("pending", "unknown"):
            raise Pending(f"{name}: {report.get('collection_error') or report['status']}")
        if report["status"] != "complete":
            raise ValueError(f"{name}: {report['status']}, see {root}")
    return root, check_batch(root, reg, batch)


def execute(out, lock, action, wait=0):
    from research.official_lopt.probe_audit import audit_probe

    reg = read(out / "registration.json")
    if digest(reg) != lock or reg != register(reg["spec"], reg["revision"], reg["nonce"]):
        raise ValueError("registration digest, code or policy mismatch")
    streams = None
    if reg["spec"]["mode"] == "controlled":
        root, store = stage(out, reg, "streams", recordings(reg), action, wait)
        streams = freeze(reg, root, store, collect=action != "audit")
    root, store = stage(out, reg, "training", manifest(reg, streams=streams), action, wait)
    trained, exposure = training(reg, root, store, collect=action != "audit", streams=streams)
    probe_root, _ = stage(out, reg, "probes", manifest(reg, trained), action, wait)
    probes = {name: audit_probe(probe_root / name / "probe", reg, row) for name, row in trained.items()}
    if len({digest(probe["runtime"]) for probe in probes.values()}) != 1:
        raise ValueError("different probe environments")
    studies = {}
    for name, ev in evaluations(reg, trained):
        root, _ = stage(out, reg, f"suite-{name}", study.manifest(ev), action, wait)
        studies[name] = study.audit(ev, digest(ev), root)
    return dict(
        **verdict(reg, trained, exposure, probes, studies),
        registration=lock,
        change=reg["change"],
        streams=streams,
        training=trained,
        exposure=exposure,
        probes=probes,
        studies=studies,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for action in ("plan", "run", "reconcile", "audit"):
        a = sub.add_parser(action)
        a.add_argument("--out", type=Path, required=True)
        if action == "plan":
            a.add_argument("--spec", type=Path, required=True)
        else:
            a.add_argument("--lock", required=True)
        if action == "reconcile":
            a.add_argument("--wait-exit", type=int, default=0)
    args = p.parse_args()
    try:
        if args.action == "plan":
            if subprocess.check_output(
                ["git", "status", "--porcelain", "--", str(study.HERE), str(SCRIPTS), "scripts/cluster"], cwd=study.REPO
            ):
                raise ValueError("commit the implementation before registration")
            rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=study.REPO, text=True).strip()
            reg = register(read(args.spec), rev, secrets.token_hex(16))
            args.out.mkdir(parents=True, exist_ok=False)
            study.write(args.out / "registration.json", reg)
            if reg["spec"]["mode"] == "controlled":
                study.write(args.out / "streams.json", recordings(reg))
            else:
                study.write(args.out / "training.json", manifest(reg))
            print(digest(reg))
            return
        with redirect_stdout(sys.stderr):
            result = execute(args.out, args.lock, args.action, getattr(args, "wait_exit", 0))
    except Pending as exc:
        p.exit(3, f"pending: {exc}\n")
    except (*study.ERRORS, RuntimeError, subprocess.SubprocessError) as exc:
        p.exit(2, f"invalid: {exc}\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    sys.exit(int(result["verdict"] == "review_required"))


if __name__ == "__main__":
    main()
