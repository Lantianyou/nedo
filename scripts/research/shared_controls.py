"""Expand one development study into a locked batch with one control per seed."""

from __future__ import annotations

import argparse
import json
import re
import secrets
import subprocess
from pathlib import Path

from research.official_lopt import study
from research.official_lopt.experiment import point
from research.official_lopt.protocol import parse
from scripts.cluster import batch_run
from scripts.cluster.preflight import digest, valid_name


def _args(options):
    """Use named options so no arm can inject another seed or worker output path."""
    for key in ("steps", "save-every"):
        if type(options.get(key)) is not int or options[key] <= 0:
            raise ValueError(f"expected a positive integer for {key}")
    args = []
    for key, value in sorted(options.items()):
        # argparse accepts unique prefixes of long options.
        if (
            not re.fullmatch(r"[a-z][a-z0-9-]*", key)
            or key in ("module", "protocol", "revision")
            or any(k.startswith(key) for k in ("seed", "out", "resume", "help"))
            or any(k.startswith(key) and k != key for k in ("steps", "save-every"))
        ):
            raise ValueError(f"reserved or invalid option: {key}")
        if type(value) is bool:
            if value:
                args.append("--" + key)
            continue
        if type(value) not in (str, float, int) or (
            isinstance(value, str)
            and (not value or value.startswith("-") or "{" in value or "}" in value or "\0" in value)
        ):
            raise ValueError(f"invalid option value: {key}")
        args.extend(["--" + key, str(value)])
    return args


def expand(spec, revision, nonce):
    if not isinstance(spec, dict) or spec.keys() != {"protocol", "module", "seeds", "control", "candidates"}:
        raise ValueError("expected protocol, module, seeds, control and candidates")
    valid_name(spec["protocol"])
    module = spec["module"]
    if not isinstance(module, str) or not re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*", module, re.ASCII):
        raise ValueError("expected a dotted training module")
    seeds, control, candidates = spec["seeds"], spec["control"], spec["candidates"]
    if (
        not isinstance(seeds, list)
        or not seeds
        or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("expected distinct uint32 seeds")
    if not isinstance(control, dict) or not isinstance(candidates, dict) or not candidates or "control" in candidates:
        raise ValueError("declare one control and at least one named candidate")
    if not re.fullmatch(r"[a-f0-9]{40}", revision) or not re.fullmatch(r"[a-f0-9]{32}", nonce):
        raise ValueError("invalid revision or nonce")
    arms, seen = {}, set()
    for name, patch in [("control", {}), *sorted(candidates.items())]:
        valid_name(name)
        if not isinstance(patch, dict) or not patch.keys() <= control.keys():
            raise ValueError(f"{name}: only options declared on the control can vary")
        if any(
            type(v) is not type(control[k]) and not (type(v) in (int, float) and type(control[k]) in (int, float))
            for k, v in patch.items()
        ):
            raise ValueError(f"{name}: option type differs from control")
        options = {**control, **patch}
        arms[name] = _args(options)
        # Logging or saving more often does not make another training hypothesis.
        identity = tuple(sorted((k, v) for k, v in options.items() if k not in ("log-every", "save-every")))
        if identity in seen:
            raise ValueError(f"{name}: duplicate training configuration")
        seen.add(identity)

    index = dict(
        schema="shared-controls-v1", protocol=spec["protocol"], revision=revision, nonce=nonce, spec_sha256=digest(spec)
    )
    batch = {"name": "shared-" + digest(index)[:24], "points": []}
    pairs = []
    for seed in seeds:
        for arm, args in arms.items():
            name = valid_name(f"s{seed}-{arm}")
            batch["points"].append(point(name, spec["module"], ["--seed", str(seed), *args], 14400))
            if arm != "control":
                pairs.append(dict(seed=seed, arm=arm, control=f"s{seed}-control", candidate=name))
    return batch, {**index, "job": study.job_id(index, batch), "pairs": pairs}


def verify(out: Path, lock: str):
    spec = parse((out / "spec.json").read_bytes())
    index = parse((out / "pairs.json").read_bytes())
    path = out / "training.json"
    if digest(index) != lock:
        raise ValueError("pairing lock mismatch")
    batch, expected = expand(spec, index["revision"], index["nonce"])
    if (
        digest(expected) != lock
        or digest(parse(path.read_bytes())) != digest(batch)
        or batch_run.load_manifest(path) != batch
    ):
        raise ValueError("study spec, pairings or training manifest changed")
    return index


def plan(spec: dict, out: Path, ref: str):
    revision = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}"], cwd=study.REPO, text=True
    ).strip()
    batch, index = expand(spec, revision, secrets.token_hex(16))
    module = spec["module"]
    subprocess.run(["git", "cat-file", "-e", f"{revision}:{module.replace('.', '/')}.py"], cwd=study.REPO, check=True)
    out.mkdir(parents=True, exist_ok=False)
    study.write(out / "spec.json", spec)
    study.write(out / "training.json", batch)
    study.write(out / "pairs.json", index)
    lock = digest(index)
    verify(out, lock)
    return lock


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    create = sub.add_parser("plan")
    create.add_argument("--spec", type=Path, required=True)
    create.add_argument("--ref", default="HEAD", help="Git revision containing the trainer")
    create.add_argument("--out", type=Path, required=True)
    check = sub.add_parser("verify")
    check.add_argument("--out", type=Path, required=True)
    check.add_argument("--lock", required=True)
    check.add_argument("--summary", type=Path, help="also match the batch plan or dispatch identity")
    args = p.parse_args()
    try:
        if args.action == "plan":
            print(plan(parse(args.spec.read_bytes()), args.out, args.ref))
            return
        index = verify(args.out, args.lock)
        if args.summary:
            summary = parse(args.summary.read_bytes())
            if summary["job"] != index["job"] or summary["sha"] != index["revision"]:
                raise ValueError("dispatch does not match the registered job and revision")
        print(json.dumps(index, indent=2))
    except (OSError, KeyError, TypeError, ValueError, subprocess.SubprocessError) as exc:
        p.exit(2, f"invalid study: {exc}\n")


if __name__ == "__main__":
    main()
