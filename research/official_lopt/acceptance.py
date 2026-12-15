"""Offline evidence check. A complete comparison is not a promotion decision."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from research.official_lopt.metrics import probe_stats, score
from research.official_lopt.protocol import (
    COLD_SCENES,
    PINS,
    SCENES,
    budgets,
    cold_checks,
    finite_tree,
    native_checks,
    native_maxima,
    parse,
    passes_edges,
)
from research.official_lopt.training_log import audit, check_job, digest

ENGINES = {
    "official": "FusedOptimizer",
    "equiv_v4": "EquivOptV4",
    "equiv_v5": "EquivOptV5",
    "equiv_v5_plain": "EquivOptV5Plain",
    "equiv_v5_gated": "EquivOptV5Gated",
    "equiv_v5_feedback": "EquivOptV5Feedback",
    "equiv_v5_feedback_response_zero": "EquivOptV5FeedbackResponseZero",
    "equiv_v5_feedback_response": "EquivOptV5FeedbackResponse",
    "equiv_v5_feedback_response_level_zero": "EquivOptV5FeedbackResponseLevelZero",
    "equiv_v5_feedback_response_level": "EquivOptV5FeedbackResponseLevel",
    "equiv_v5_feedback_response_level_slow_gain": "EquivOptV5FeedbackResponseLevelSlowGain",
    "equiv_v5_feedback_response_level_adaptive_gain": "EquivOptV5FeedbackResponseLevelAdaptiveGain",
    "equiv_v5_feedback_response_level_neutral_slow_gain": "EquivOptV5FeedbackResponseLevelNeutralSlowGain",
    "equiv_v5_feedback_response_level_neutral_adaptive_gain": "EquivOptV5FeedbackResponseLevelNeutralAdaptiveGain",
    "equiv_v3": "EquivOptV3",
    "equiv_v2": "EquivOptV2",
    "equiv_opt": "EquivVectorScalarOpt",
    "equiv_multihop": "EquivMultiHopOpt",
    "local_scale_gnn": "LocalScaleGlobalGNN",
}
RELEASE = (PINS["release_sha256"], "online", -1)


def _unique(folder: Path, name: str, suffix: str) -> Path:
    matches = list(folder.rglob(f"{name}.{suffix}"))
    if len(matches) != 1:
        raise ValueError(f"expected one {name}.{suffix} under {folder}, found {len(matches)}")
    check_job(matches[0].parent)
    return matches[0]


def _identity(model: dict, expected: tuple) -> dict:
    sha, kind, step = expected
    if (
        model["checkpoint_sha256"] != sha
        or model["weights_kind"] != kind
        or model["step"] != step
        or model["state_key"] != {"online": "network", "ema": "ema_state_dict"}[kind]
        or (sha == RELEASE[0] and (expected != RELEASE or model["arch"] != "official"))
        or type(model["step"]) is not int
        or type(model["n_params"]) is not int
        or model["n_params"] <= 0
        or not finite_tree(model)
    ):
        raise ValueError("wrong checkpoint, step, or state selection")
    identity = {k: model[k] for k in ("arch", "model_config", "n_params", "step", "weights_kind", "checkpoint_sha256")}
    if model["arch"] != "official":
        identity["model_source_sha256"] = model["model_source_sha256"]
    identity["provenance"] = model.get("provenance")
    identity["ema_decay"] = model.get("ema_decay")
    return identity


def read_native(folder: Path, name: str, expected: tuple) -> tuple[dict, dict, bool]:
    path = _unique(folder, name, "native.json")
    row = parse(path.read_text())
    spec = SCENES[name]
    model = _identity(row["model"], expected)
    if (
        row["protocol"] != "official-native-v1"
        or row["source_sha256"] != PINS["source_sha256"]
        or any(row[k] != spec[k] for k in ("plan_sha256", "iterations", "dat", "cuda_graph", "family", "verts"))
        or row["engine"] != ENGINES[model["arch"]]
        or type(row["compiled"]) is not bool
        or (row["compiled"] and model["arch"] == "official")
    ):
        raise ValueError(f"{name}: native runtime mismatch")
    result = parse((path.parent / f"{name}.result.json").read_text())
    raw = (path.parent / f"{name}.metrics.jsonl").read_bytes()
    if (
        hashlib.sha256(raw).hexdigest() != row["metrics_sha256"]
        or result["weights"] != row["model"]["weights"]
        or any(row[k] != v for k, v in result.items())
    ):
        raise ValueError(f"{name}: inconsistent raw rollout artifacts")
    rows = [parse(line) for line in raw.splitlines()]
    native_checks(name, result, rows, row["saved_frames"])
    maxima = native_maxima(rows)
    if row["maxima"] != maxima or row["edge_pass"] is not passes_edges(maxima):
        raise ValueError(f"{name}: maxima or edge verdict differs from trace")
    return model, maxima, row["compiled"]


def compare(native: Path, baseline: Path, cold: Path, expected: tuple, training: Path | None = None) -> dict:
    """Require the fixed suite and one identity. Never substitute a surviving subset."""
    train = audit(training) if training is not None else None
    if train and (train["weights_sha256"] != expected[0] or train["steps"] != expected[2]):
        raise ValueError("training segment does not match evaluation checkpoint")
    physical = {}
    paired = {}
    records = {}
    issues = []
    candidate = release = compiled = None
    for name in SCENES:
        model, cur, backend = read_native(native, name, expected)
        ref, base, _ = read_native(baseline, name, RELEASE)
        if candidate is None:
            candidate, release, compiled = model, ref, backend
            if train and (
                train["arch"] != model["arch"]
                or train["model_config"] != model["model_config"]
                or train["parameters"] != model["n_params"]
                or train["ema_decay"] != model["ema_decay"]
                or train["model_source_sha256"] != model.get("model_source_sha256")
            ):
                raise ValueError("training and evaluation models disagree")
        if (candidate, release, compiled) != (model, ref, backend):
            raise ValueError(f"{name}: mixed models or deployment modes")
        if cur.keys() != base.keys():
            raise ValueError(f"{name}: different diagnostic coverage")
        physical[name] = {"candidate": cur, "release": base, "larger_maxima": [k for k in cur if cur[k] > base[k]]}
        for label, maxima in (("candidate", cur), ("release", base)):
            if not passes_edges(maxima):
                issues.append(f"{name}/{label}: edge limit")
            for k in ("vt_dropped_last_query", "ee_dropped_last_query", "inverted_fraction"):
                if maxima.get(k, 0) > 0:
                    issues.append(f"{name}/{label}: {k} > 0")
    if next(cold.rglob("*.invalid.json"), None) is not None:
        raise ValueError("invalid probe evidence present")
    for name in COLD_SCENES:
        data = parse(_unique(cold, name, "cold.json").read_text())
        records[name] = data
        cold_checks(name, data)
        if _identity(data["model"], expected) != candidate or _identity(data["baseline"], RELEASE) != release:
            raise ValueError(f"{name}: cold and native models disagree")
        paired[name] = {
            str(k): {label: probe_stats(data[label], k) for label in ("release", "candidate")} for k in budgets(name)
        }
        default = paired[name][str(SCENES[name]["iterations"])]
        for label, stats in default.items():
            if stats["energy_increases"]:
                issues.append(f"{name}/{label}: endpoint energy increased at default K")
    if train:
        issues.extend(f"training/{r}" for r in train["review_reasons"])
        if train["start_step"]:
            issues.append("training covers only the resumed segment")
    elif expected != RELEASE:
        issues.append("training evidence unavailable")
    return {
        "evidence": "complete_evaluation",
        "promotion": "not_assessed",
        "candidate": candidate,
        "release": release,
        "compiled": compiled,
        "training": train,
        "review_reasons": issues,
        "native": physical,
        "cold": paired,
        "score": score(records),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("native", "baseline-native", "cold", "weights"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--weights-kind", choices=["online", "ema"], required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--training", type=Path)
    args = parser.parse_args()
    try:
        expected = (digest(args.weights), args.weights_kind, args.step)
        report = compare(args.native, args.baseline_native, args.cold, expected, args.training)
        print(json.dumps(report, indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, ArithmeticError) as exc:
        parser.exit(2, f"invalid comparison: {exc}\n")
    raise SystemExit(1 if report["review_reasons"] else 0)


if __name__ == "__main__":
    main()
