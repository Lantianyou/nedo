"""Independent auditor for domain-training-v1 training runs and paired baseline/candidate trajectories."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

from research.domain_study import PROTOCOL, TRAINING_SCHEMA
from research.domain_study.train_domain import DomainAccounting
from research.official_lopt import recipe
from research.official_lopt.protocol import PINS, parse, sha
from research.official_lopt.training_log import check_job
from scripts.cluster.preflight import digest


def check_domain_schedule(folder: Path, steps: int) -> None:
    """Independently verify global-step cosine LR and linear contact ramp schedules."""
    train = recipe.config(0, steps)["train"]
    start, end = train["lr_schedule"]
    with (folder / "train.jsonl").open() as stream:
        for line in stream:
            row = parse(line)
            step = row["step"]
            fraction = 0.5 * (1.0 - math.cos(math.pi * (step / steps)))
            rate = start["rate"] + fraction * (end["rate"] - start["rate"])
            initial = train["contact_scale_start"]
            scale = initial + min(1.0, step / train["contact_ramp_steps"]) * (1.0 - initial)
            if not math.isclose(rate, row["lr"], rel_tol=1e-12) or row["contact_scale"] != round(scale, 5):
                raise ValueError(f"wrong learning or contact schedule at step {step}")


def audit_domain_run(
    folder: Path,
    *,
    expected_arch: str | None = None,
    expected_seed: int | None = None,
    expected_steps: int | None = None,
    expected_synthetic_every: int | None = None,
    expected_ema_decay: float = 0.998,
) -> dict[str, Any]:
    """Replay every attempt line, reconcile train.jsonl/summary.json, and verify hashes & schedules."""
    check_job(folder)
    meta = parse((folder / "meta.json").read_text())
    if meta.get("schema") != TRAINING_SCHEMA or meta.get("protocol") != PROTOCOL:
        raise ValueError(f"unexpected schema/protocol in {folder}: {meta.get('schema')!r}/{meta.get('protocol')!r}")
    prov = meta["provenance"]
    if prov.get("official_registered_recipe") is not False:
        raise ValueError("domain-training-v1 must explicitly declare official_registered_recipe=False")
    if prov.get("source_sha256") != PINS["source_sha256"]:
        raise ValueError("official source_sha256 mismatch")

    if expected_arch is not None and meta["arch"] != expected_arch:
        raise ValueError(f"arch mismatch: {meta['arch']} != {expected_arch}")
    if expected_seed is not None and meta["seed"] != expected_seed:
        raise ValueError(f"seed mismatch: {meta['seed']} != {expected_seed}")
    if expected_steps is not None and meta["total_steps"] != expected_steps:
        raise ValueError(f"steps mismatch: {meta['total_steps']} != {expected_steps}")
    if expected_synthetic_every is not None and prov["synthetic_every"] != expected_synthetic_every:
        raise ValueError(f"synthetic_every mismatch: {prov['synthetic_every']} != {expected_synthetic_every}")
    if not math.isclose(float(meta["ema_decay"]), expected_ema_decay, rel_tol=0, abs_tol=0):
        raise ValueError(f"ema_decay mismatch: {meta['ema_decay']} != {expected_ema_decay}")

    summary = parse((folder / "summary.json").read_text())
    book = DomainAccounting(meta)

    with (folder / "attempts.jsonl").open() as raw, (folder / "train.jsonl").open() as windows:
        for line in raw:
            book.add(parse(line))
            if book.step == 1 or book.step % meta["log_every"] == 0 or book.step == meta["total_steps"]:
                row = parse(windows.readline())
                expected_row = book.close_window(row["cloth_resets"], row["synthetic_resets"])
                for k, v in expected_row.items():
                    if row[k] != v:
                        raise ValueError(f"step {book.step}: window field {k} disagrees with attempts ({row[k]} != {v})")
        if windows.readline():
            raise ValueError("extra training windows in train.jsonl")

    check_domain_schedule(folder, meta["total_steps"])

    expected = book.summary()
    for key in (
        "schema",
        "protocol",
        "execution",
        "start_step",
        "steps",
        "selected_total",
        "accepted_total",
        "optimizer_steps",
        "skipped_steps",
        "nonfinite_steps",
        "resets",
        "segment_resets",
        "peak_proposal",
        "review_reasons",
        "training_status",
    ):
        if summary[key] != expected[key]:
            raise ValueError(f"summary disagrees with attempts on {key}: {summary[key]} != {expected[key]}")

    for dom in ("cloth", "synthetic_tet"):
        for k, v in expected[dom].items():
            if isinstance(v, float):
                if not math.isclose(summary[dom][k], v, rel_tol=1e-9, abs_tol=1e-4):
                    raise ValueError(f"summary.{dom}.{k} mismatch: {summary[dom][k]} != {v}")
            elif summary[dom][k] != v:
                raise ValueError(f"summary.{dom}.{k} mismatch: {summary[dom][k]} != {v}")

    weights_name = f"weights_{book.step:06d}.pt"
    weights_sha = summary["sha256"][weights_name]
    if not re.fullmatch("[0-9a-f]{64}", weights_sha):
        raise ValueError("invalid final weights sha256")

    for name in ("meta.json", "attempts.jsonl", "train.jsonl", weights_name):
        p = folder / name
        if name.endswith(".pt") and not p.exists():
            continue
        if sha(p) != summary["sha256"][name]:
            raise ValueError(f"artifact sha256 mismatch: {name}")

    expected["arch"] = meta["arch"]
    expected["seed"] = meta["seed"]
    expected["model_config"] = meta["model_config"]
    expected["parameters"] = meta["parameters"]
    expected["ema_decay"] = meta["ema_decay"]
    expected["provenance"] = prov
    expected["weights_sha256"] = weights_sha
    expected["weights_verified"] = (folder / weights_name).is_file()
    expected["seconds"] = summary["seconds"]
    expected["opt_graph_captures"] = summary.get("opt_graph_captures")
    expected["cloth_bucket_count"] = summary.get("cloth_bucket_count")
    if "episodes_created" in summary["synthetic_tet"]:
        expected["synthetic_tet"]["episodes_created"] = summary["synthetic_tet"]["episodes_created"]
        expected["synthetic_tet"]["regime_counts"] = summary["synthetic_tet"]["regime_counts"]
    return expected


def compare_pair_trajectories(baseline_dir: Path, candidate_dir: Path) -> dict[str, Any]:
    """Compare baseline (all-cloth) and candidate (cloth + 1/8 synthetic) per-step exposure and trajectories."""
    shared_cloth_steps = 0
    same_cloth_selected = 0
    same_cloth_exposure = 0
    first_cloth_exposure_diff = None
    first_cloth_reset_diff = None
    diff_cloth_resets = 0
    synth_steps = 0
    pre_first_synth_identical = True

    with (baseline_dir / "attempts.jsonl").open() as lb, (candidate_dir / "attempts.jsonl").open() as lc:
        for line_b, line_c in zip(lb, lc, strict=True):
            eb = parse(line_b)
            ec = parse(line_c)
            if eb["step"] != ec["step"]:
                raise ValueError("step misalignment between paired runs")
            step = eb["step"]
            if ec["domain"] == "synthetic_tet":
                synth_steps += 1
                continue
            shared_cloth_steps += 1
            if eb["selected"] == ec["selected"]:
                same_cloth_selected += 1
            if eb["exposure_sha256"] == ec["exposure_sha256"]:
                same_cloth_exposure += 1
            else:
                if first_cloth_exposure_diff is None:
                    first_cloth_exposure_diff = step
                if synth_steps == 0:
                    pre_first_synth_identical = False
            if eb["reset"] != ec["reset"]:
                diff_cloth_resets += 1
                if first_cloth_reset_diff is None:
                    first_cloth_reset_diff = step

    return {
        "shared_cloth_steps": shared_cloth_steps,
        "synthetic_steps_in_candidate": synth_steps,
        "same_cloth_selected_steps": same_cloth_selected,
        "same_cloth_exposure_steps": same_cloth_exposure,
        "different_cloth_exposure_steps": shared_cloth_steps - same_cloth_exposure,
        "first_cloth_exposure_diff_step": first_cloth_exposure_diff,
        "different_cloth_reset_steps": diff_cloth_resets,
        "first_cloth_reset_diff_step": first_cloth_reset_diff,
        "pre_first_synthetic_cloth_steps_identical": pre_first_synth_identical,
        "baseline_meta_digest": digest(parse((baseline_dir / "meta.json").read_text())),
        "candidate_meta_digest": digest(parse((candidate_dir / "meta.json").read_text())),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--pair", type=Path, default=None, help="optional candidate dir to compare against baseline folder")
    args = p.parse_args()
    out = audit_domain_run(args.folder)
    if args.pair is not None:
        out["pair_audit"] = audit_domain_run(args.pair)
        out["trajectory_comparison"] = compare_pair_trajectories(args.folder, args.pair)
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
