"""Screen an official_lopt native manifest before spending GPU time on long scenes."""

from __future__ import annotations

import argparse
import json
import re
import secrets
from collections import Counter, defaultdict
from fnmatch import fnmatchcase
from pathlib import Path

from research.official_lopt import acceptance, experiment, protocol, study
from scripts.cluster import batch_run
from scripts.cluster.preflight import digest
from scripts.research.official_checkpoint import OFFICIAL_CKPT, resolve_checkpoint_spec

QUICK = ("teapot-random", "beam-mass-ratio", "squishy-ball")
SCHEMA = "native-dev-screen-v1"


def _target(point, targets):
    """Interpret the worker's explicit scene and weight flags, never its point name."""
    if point["module"] != "research.official_lopt.native" and point["script"] != "research/official_lopt/native.py":
        raise ValueError(f"{point['name']}: expected a native evaluator")
    args = point["args"].copy()
    compile_model = "--compile" in args
    if compile_model:
        args.remove("--compile")
    opts = dict(zip(args[::2], args[1::2], strict=True))
    if (
        len(opts) * 2 != len(args)
        or not opts.keys() <= {"--scene", "--weights", "--weights-kind", "--step", "--out"}
        or opts.get("--scene") not in protocol.SCENES
        or opts.get("--out", "{out}") not in ("{out}/native", "{out}")
        or ("--out" not in opts and point["out_flag"] != "--out")
    ):
        raise ValueError(f"{point['name']}: expected one scene and an isolated output directory")
    path = opts.get("--weights", str(OFFICIAL_CKPT))
    target = targets.get(path)
    if (
        not target
        or opts.get("--weights-kind") != target["expected"][1]
        or opts.get("--step") != str(target["expected"][2])
        or (compile_model and path == str(OFFICIAL_CKPT))
    ):
        raise ValueError(f"{point['name']}: unknown checkpoint or wrong step / branch")
    return opts["--scene"], path, compile_model


def _split(reg):
    quick, long = [], []
    modes = {}
    coverage = defaultdict(Counter)
    deferred = set()
    trained = set(reg["targets"]) - {str(OFFICIAL_CKPT)}
    for point in reg["manifest"]["points"]:
        scene, path, compiled = _target(point, reg["targets"])
        if modes.setdefault(path, compiled) != compiled:
            raise ValueError(f"{point['name']}: mixed compilation modes")
        if scene in QUICK:
            quick.append(point)
            coverage[path][scene] += 1
        else:
            long.append(point)
            deferred.add(path)
    # A partial matrix must not silently qualify an arm via fewer or cheaper trials.
    if (
        not trained <= deferred
        or coverage.keys() != modes.keys()
        or len({frozenset(c.items()) for c in coverage.values()}) != 1
    ):
        raise ValueError("expected long scenes and identical quick coverage and repeats per checkpoint")
    key = digest(reg)[:24]
    return dict(name=f"quick-{key}", points=quick), dict(name=f"long-{key}", points=long)


def plan(manifest, checkpoints, candidates, revision, out):
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("use the full immutable evaluation commit")
    targets = {str(OFFICIAL_CKPT): dict(label="release", expected=acceptance.RELEASE, candidate=False)}
    records = experiment.read(checkpoints)
    selected = set()
    for pattern in candidates:
        matches = {key for key in records if fnmatchcase(key, pattern)}
        if not matches:
            raise ValueError(f"no checkpoint matches {pattern!r}")
        selected.update(matches)
    if not selected:
        raise ValueError("specify at least one candidate")
    for label, row in records.items():
        ident = row["identity"]
        path = row["path"]
        expected = (row["weights_sha256"], ident["weights_kind"], ident["step"])
        if (
            label == "release"
            or path in targets
            or "{" in path
            or ident["checkpoint_sha256"] != expected[0]
            or type(expected[2]) is not int
            or resolve_checkpoint_spec(Path(path), *expected).is_release
        ):
            raise ValueError(f"{label}: ambiguous checkpoint")
        targets[path] = dict(label=label, expected=expected, identity=ident, candidate=label in selected)
    reg = dict(
        schema=SCHEMA,
        revision=revision,
        nonce=secrets.token_hex(16),
        manifest=batch_run.load_manifest(manifest),
        targets=targets,
    )
    quick, _ = _split(reg)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("use a fresh directory for the staged plan")
    study.write(out / "registration.json", reg)
    study.write(out / "quick.json", quick)
    return digest(reg)


def _publish(path, record):
    if not path.exists():
        study.write(path, record)
    elif digest(experiment.read(path)) != digest(record):
        raise ValueError(f"conflicting existing evidence: {path}")


def gate(out, lock, collected):
    reg = experiment.read(out / "registration.json")
    if reg["schema"] != SCHEMA or digest(reg) != lock:
        raise ValueError("wrong registration lock")
    quick, long = _split(reg)
    if digest(experiment.read(out / "quick.json")) != digest(quick):
        raise ValueError("quick manifest changed")
    store = experiment.check_batch(collected, reg, quick)
    summary = experiment.read(collected / "summary.json")
    if (
        summary["store"] != str(store)
        or summary["replicate"] != ""
        or summary["invalid"]
        or summary["missing"]
        or any(e["stalled"] is not False for e in summary["results"])
    ):
        raise ValueError("invalid or stalled quick batch")
    issues, results, eliminated = [], {}, set()
    identities = {path: digest(t["identity"]) for path, t in reg["targets"].items() if "identity" in t}
    for point in quick["points"]:
        scene, path, compiled = _target(point, reg["targets"])
        name = point["name"]
        folder = collected / name
        target = reg["targets"][path]
        if "identity" in target and target["identity"]["arch"] not in acceptance.ENGINES:
            raise ValueError(f"{name}: use PYTHONPATH pointing to the evaluation checkout for this architecture")
        identity, maxima, actual = acceptance.read_native(folder, scene, tuple(target["expected"]))
        dest = folder / "native" if "{out}/native" in point["args"] else folder
        raw = experiment.read(dest / f"{scene}.native.json")
        fingerprint = digest(identity)
        if (
            actual != compiled
            or raw["model"]["weights"] != path
            or fingerprint != identities.setdefault(path, fingerprint)
        ):
            raise ValueError(f"{name}: inconsistent checkpoint or backend")
        failures = [] if protocol.passes_edges(maxima) else ["edge_limit"]
        required, _ = protocol.telemetry(scene)
        for metric in ("inverted_fraction", "vt_dropped_last_query", "ee_dropped_last_query"):
            if (metric in required or metric in maxima) and maxima[metric] > 0:
                failures.append(metric)
        results[name] = dict(label=target["label"], candidate=target["candidate"], maxima=maxima, failures=failures)
        if target["candidate"] and failures:
            issues.append(name)
            eliminated.add(path)

    selected = {path for path, target in reg["targets"].items() if target["candidate"]}
    passed = selected - eliminated
    long["points"] = [p for p in long["points"] if _target(p, reg["targets"])[1] not in eliminated]
    report = dict(
        scope="native_development_only",
        promotion="not_assessed",
        lock=lock,
        quick_job=store.name,
        results=results,
        rejected=issues,
        passed=sorted(reg["targets"][p]["label"] for p in passed),
        eliminated=sorted(reg["targets"][p]["label"] for p in eliminated),
        proceed=bool(passed),
        long_job=study.job_id(reg, long) if passed else None,
    )
    _publish(out / "decision.json", report)
    if passed:
        _publish(out / "long.json", long)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    p = actions.add_parser("plan")
    p.add_argument("manifest", type=Path)
    p.add_argument("--checkpoints", type=Path, required=True)
    p.add_argument("--candidate", action="append", required=True, help="checkpoint label glob, repeatable")
    p.add_argument("--revision", required=True)
    p.add_argument("--out", type=Path, required=True)
    g = actions.add_parser("gate")
    g.add_argument("--out", type=Path, required=True)
    g.add_argument("--lock", required=True)
    g.add_argument("--collected", type=Path, help="quick-stage batch mirror, defaults to OUT/quick")
    args = parser.parse_args(argv)
    try:
        if args.action == "plan":
            print(plan(args.manifest, args.checkpoints, args.candidate, args.revision, args.out))
        else:
            report = gate(args.out, args.lock, args.collected or args.out / "quick")
            print(json.dumps(report, indent=2, allow_nan=False))
            if not report["proceed"]:
                raise SystemExit(1)
    except (ValueError, OSError, TypeError, KeyError, AttributeError, IndexError, ArithmeticError) as exc:
        parser.exit(2, f"invalid native screen: {exc}\n")


if __name__ == "__main__":
    main()
