"""Canonical experiment integrity, fixed-denominator aggregation, and 5-axis acceptance.

Prevents recurring agent evaluation & reporting footguns:
  1. Conflating scheduler exit code (``rc == 0``) with scientific/physical pass.
  2. Survivor bias (silently dropping exploded/timed-out scenes from geometric means).
  3. Aggregation-order drift (scene-arithmetic-then-geomean vs flat frame geomean).
  4. Relative-residual denominator illusions (ignoring absolute residual regressions).
  5. Unverified provenance (mixed EMA/online branches, stale code SHA, missing weight SHA).
  6. Auto-promoting results without exceeding the repository ±5.23% noise band.
"""
from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

DEFAULT_NOISE_BAND: float = 0.0523
RATIO_FLOOR: float = 1e-12

ExecutionStatus = Literal["complete", "failed", "incomplete"]
IntegrityStatus = Literal["pass", "fail", "unknown"]
ScientificVerdict = Literal[
    "eligible_for_review",
    "rejected",
    "regression",
    "unsafe",
    "unstable",
    "inconclusive",
    "invalid",
]


@dataclass(frozen=True)
class ProvenanceRecord:
    """Explicit identity of code, weights, weight branch, and backend for one arm."""

    code_sha: str
    weight_sha256: str
    weight_branch: Literal["ema_network", "network", "none"]
    backend: str
    config_hash: str = ""
    step: int | None = None


@dataclass(frozen=True)
class TrainingIntegritySummary:
    """Step-level audit summary of a training run's numerical and update integrity."""

    total_steps: int
    optimizer_steps: int
    exploded_episodes: int
    nonfinite_loss_episodes: int
    nonfinite_grad_skips: int
    status: IntegrityStatus
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class PairedMetricSummary:
    """Fixed-denominator paired metric comparison across an immutable set of keys."""

    expected_count: int
    observed_count: int
    baseline_gm: float | None
    candidate_gm: float | None
    ratio_cand_over_base: float | None
    baseline_abs_gm: float | None
    candidate_abs_gm: float | None
    abs_ratio_cand_over_base: float | None
    worst_ratio_key: str | None
    worst_ratio: float | None
    regression_keys: tuple[str, ...] = ()
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class AcceptanceReport:
    """Five-axis experiment verdict separating execution, integrity, safety, and merit."""

    execution_status: ExecutionStatus
    training_integrity: IntegrityStatus
    physical_integrity: IntegrityStatus
    comparison_validity: IntegrityStatus
    scientific_verdict: ScientificVerdict
    eligible_for_review: bool
    reasons: tuple[str, ...] = ()
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def canonical_geomean(
    values: Sequence[float],
    *,
    expected_count: int,
    floor: float = RATIO_FLOOR,
) -> float:
    """Compute flat equal-weight geometric mean over an exact fixed denominator.

    Refuses partial/survivor-filtered subsets (``len(values) != expected_count``) and
    non-finite or negative values.
    """
    if expected_count <= 0:
        raise ValueError(f"expected_count must be positive, got {expected_count}")
    if len(values) != expected_count:
        raise ValueError(
            f"Fixed-denominator violation: expected {expected_count} observations, got {len(values)}"
        )
    if floor <= 0.0 or not math.isfinite(floor):
        raise ValueError(f"floor must be a positive finite float, got {floor!r}")

    log_sum = 0.0
    for idx, raw in enumerate(values):
        val = float(raw)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"Observation #{idx} is invalid for geometric mean: {raw!r}")
        log_sum += math.log(max(val, floor))
    return math.exp(log_sum / float(expected_count))


def audit_batch_execution(summary: Mapping[str, Any] | Path) -> tuple[ExecutionStatus, list[str]]:
    """Verify a ``batch_run.py`` summary represents a clean, complete execution.

    A complete execution only proves processes exited cleanly; it never implies physical
    or scientific validity.
    """
    data: Mapping[str, Any]
    if isinstance(summary, Path):
        if not summary.is_file():
            return "incomplete", [f"missing batch summary: {summary}"]
        data = json.loads(summary.read_text(encoding="utf-8"))
    else:
        data = summary

    reasons: list[str] = []
    planned = int(data.get("planned", 0))
    completed = int(data.get("completed", 0))
    failed = list(data.get("failed") or [])
    pending = list(data.get("pending") or [])
    run_error = data.get("error")
    results = list(data.get("results") or [])

    if planned <= 0:
        reasons.append(f"invalid planned count: {planned}")
    if run_error:
        reasons.append(f"dispatcher error: {run_error}")
    if failed:
        reasons.append(f"failed points ({len(failed)}): {failed}")
    if pending:
        reasons.append(f"pending points ({len(pending)}): {pending}")
    if completed != planned:
        reasons.append(f"incomplete batch: completed={completed} != planned={planned}")
    if len(results) != planned:
        reasons.append(f"results length {len(results)} != planned {planned}")

    for row in results:
        name = str(row.get("name", "?"))
        if int(row.get("rc", 1)) != 0:
            reasons.append(f"point {name} exited rc={row.get('rc')}")
        if bool(row.get("timed_out", False)):
            reasons.append(f"point {name} timed out")
        if bool(row.get("stalled", False)):
            reasons.append(f"point {name} stalled")

    if not reasons:
        return "complete", []
    if pending or completed < planned or planned <= 0:
        return "incomplete", reasons
    return "failed", reasons


def audit_training_metrics(
    rows_or_path: Sequence[Mapping[str, Any]] | Path,
    *,
    expected_min_optimizer_steps: int = 1,
    max_exploded_episodes: int = 0,
    max_nonfinite_grad_skips: int = 0,
) -> TrainingIntegritySummary:
    """Audit step-level training logs for skipped updates, explosions, and missing evidence."""
    rows: list[Mapping[str, Any]]
    if isinstance(rows_or_path, Path):
        if not rows_or_path.is_file():
            return TrainingIntegritySummary(
                total_steps=0,
                optimizer_steps=0,
                exploded_episodes=0,
                nonfinite_loss_episodes=0,
                nonfinite_grad_skips=0,
                status="unknown",
                reasons=(f"missing training metrics log: {rows_or_path}",),
            )
        rows = [
            json.loads(line)
            for line in rows_or_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        rows = list(rows_or_path)

    if not rows:
        return TrainingIntegritySummary(
            total_steps=0,
            optimizer_steps=0,
            exploded_episodes=0,
            nonfinite_loss_episodes=0,
            nonfinite_grad_skips=0,
            status="unknown",
            reasons=("empty training metrics log",),
        )

    required_evidence_keys = ("optimizer_step_applied", "exploded_episodes", "nonfinite_grad_skipped")
    missing_evidence = any(any(k not in r for k in required_evidence_keys) for r in rows)
    if missing_evidence:
        return TrainingIntegritySummary(
            total_steps=len(rows),
            optimizer_steps=0,
            exploded_episodes=0,
            nonfinite_loss_episodes=0,
            nonfinite_grad_skips=0,
            status="unknown",
            reasons=("legacy training metrics log lacks step-level integrity fields",),
        )

    opt_steps = sum(1 for r in rows if bool(r.get("optimizer_step_applied", False)))
    exploded = sum(int(r.get("exploded_episodes", 0)) for r in rows)
    nonfinite_loss = sum(int(r.get("nonfinite_loss_episodes", 0)) for r in rows)
    nonfinite_grads = sum(1 for r in rows if bool(r.get("nonfinite_grad_skipped", False)))

    reasons: list[str] = []
    if opt_steps < expected_min_optimizer_steps:
        reasons.append(f"optimizer_steps={opt_steps} < required {expected_min_optimizer_steps}")
    if exploded > max_exploded_episodes:
        reasons.append(f"exploded_episodes={exploded} > allowed {max_exploded_episodes}")
    if nonfinite_grads > max_nonfinite_grad_skips:
        reasons.append(f"nonfinite_grad_skips={nonfinite_grads} > allowed {max_nonfinite_grad_skips}")

    status: IntegrityStatus = "pass" if not reasons else "fail"
    return TrainingIntegritySummary(
        total_steps=len(rows),
        optimizer_steps=opt_steps,
        exploded_episodes=exploded,
        nonfinite_loss_episodes=nonfinite_loss,
        nonfinite_grad_skips=nonfinite_grads,
        status=status,
        reasons=tuple(reasons),
    )


def aggregate_paired_observations(
    baseline: Mapping[str, Mapping[str, Any]],
    candidate: Mapping[str, Mapping[str, Any]],
    *,
    expected_keys: Sequence[str],
    rel_key: str = "rel_residual",
    abs_key: str = "abs_residual",
    energy_rise_key: str | None = "energy_increased",
    regression_tol: float = DEFAULT_NOISE_BAND,
    floor: float = RATIO_FLOOR,
) -> tuple[IntegrityStatus, PairedMetricSummary]:
    """Compare baseline vs candidate on a strict fixed denominator with zero survivor filtering."""
    keys = list(expected_keys)
    expected_count = len(keys)
    if expected_count == 0 or len(set(keys)) != expected_count:
        return (
            "fail",
            PairedMetricSummary(
                expected_count=expected_count,
                observed_count=0,
                baseline_gm=None,
                candidate_gm=None,
                ratio_cand_over_base=None,
                baseline_abs_gm=None,
                candidate_abs_gm=None,
                abs_ratio_cand_over_base=None,
                worst_ratio_key=None,
                worst_ratio=None,
                reasons=("expected_keys must be non-empty and unique",),
            ),
        )

    reasons: list[str] = []
    base_rel: list[float] = []
    cand_rel: list[float] = []
    base_abs: list[float] = []
    cand_abs: list[float] = []
    regression_keys: list[str] = []
    worst_key: str | None = None
    worst_ratio: float | None = None
    observed = 0

    for k in keys:
        b_row = baseline.get(k)
        c_row = candidate.get(k)
        if b_row is None or c_row is None:
            reasons.append(f"missing key {k!r} (baseline={b_row is not None}, candidate={c_row is not None})")
            continue
        b_rv = b_row.get(rel_key)
        c_rv = c_row.get(rel_key)
        b_av = b_row.get(abs_key)
        c_av = c_row.get(abs_key)
        if b_rv is None or c_rv is None or b_av is None or c_av is None:
            reasons.append(f"missing metric field at key {k!r}")
            continue
        if any(isinstance(v, bool) or not math.isfinite(float(v)) or float(v) < 0.0 for v in (b_rv, c_rv, b_av, c_av)):
            reasons.append(f"invalid non-finite/negative metric at key {k!r}")
            continue

        br, cr, ba, ca = float(b_rv), float(c_rv), float(b_av), float(c_av)
        base_rel.append(br)
        cand_rel.append(cr)
        base_abs.append(ba)
        cand_abs.append(ca)
        observed += 1

        rel_ratio = max(cr, floor) / max(br, floor)
        abs_ratio = max(ca, floor) / max(ba, floor)
        if worst_ratio is None or rel_ratio > worst_ratio:
            worst_ratio = rel_ratio
            worst_key = k

        limit = 1.0 + float(regression_tol)
        key_regressed = rel_ratio > limit or abs_ratio > limit
        if energy_rise_key is not None and energy_rise_key in b_row and energy_rise_key in c_row:
            if int(c_row[energy_rise_key]) > int(b_row[energy_rise_key]):
                key_regressed = True
        if key_regressed:
            regression_keys.append(k)

    if reasons or observed != expected_count:
        return (
            "fail",
            PairedMetricSummary(
                expected_count=expected_count,
                observed_count=observed,
                baseline_gm=None,
                candidate_gm=None,
                ratio_cand_over_base=None,
                baseline_abs_gm=None,
                candidate_abs_gm=None,
                abs_ratio_cand_over_base=None,
                worst_ratio_key=worst_key,
                worst_ratio=worst_ratio,
                regression_keys=tuple(regression_keys),
                reasons=tuple(reasons),
            ),
        )

    b_gm = canonical_geomean(base_rel, expected_count=expected_count, floor=floor)
    c_gm = canonical_geomean(cand_rel, expected_count=expected_count, floor=floor)
    b_agm = canonical_geomean(base_abs, expected_count=expected_count, floor=floor)
    c_agm = canonical_geomean(cand_abs, expected_count=expected_count, floor=floor)
    return (
        "pass",
        PairedMetricSummary(
            expected_count=expected_count,
            observed_count=observed,
            baseline_gm=b_gm,
            candidate_gm=c_gm,
            ratio_cand_over_base=c_gm / b_gm,
            baseline_abs_gm=b_agm,
            candidate_abs_gm=c_agm,
            abs_ratio_cand_over_base=c_agm / b_agm,
            worst_ratio_key=worst_key,
            worst_ratio=worst_ratio,
            regression_keys=tuple(regression_keys),
            reasons=(),
        ),
    )


def evaluate_experiment_acceptance(
    *,
    execution_status: ExecutionStatus,
    execution_reasons: Sequence[str] = (),
    baseline_provenance: ProvenanceRecord,
    candidate_provenance: ProvenanceRecord,
    training_summary: TrainingIntegritySummary | None = None,
    physical_violations: Sequence[str] = (),
    comparison_status: IntegrityStatus,
    paired_metrics: PairedMetricSummary,
    repeat_spread_ratio: float | None = None,
    noise_band: float = DEFAULT_NOISE_BAND,
    allow_backend_diff: bool = False,
) -> AcceptanceReport:
    """Produce a deterministic 5-axis acceptance verdict (never auto-promotes to KEEP)."""
    reasons: list[str] = list(execution_reasons)
    comp_status: IntegrityStatus = comparison_status

    if not baseline_provenance.code_sha or not candidate_provenance.code_sha:
        comp_status = "fail"
        reasons.append("missing code_sha provenance")
    elif baseline_provenance.code_sha != candidate_provenance.code_sha:
        comp_status = "fail"
        reasons.append(
            f"code_sha mismatch: baseline={baseline_provenance.code_sha[:10]} "
            f"!= candidate={candidate_provenance.code_sha[:10]}"
        )
    if (not allow_backend_diff) and (baseline_provenance.backend != candidate_provenance.backend):
        comp_status = "fail"
        reasons.append(
            f"backend mismatch: baseline={baseline_provenance.backend!r} "
            f"!= candidate={candidate_provenance.backend!r}"
        )
    if not candidate_provenance.weight_sha256:
        comp_status = "fail"
        reasons.append("missing candidate weight_sha256 provenance")

    reasons.extend(paired_metrics.reasons)

    train_status: IntegrityStatus = "unknown" if training_summary is None else training_summary.status
    if training_summary is not None:
        reasons.extend(training_summary.reasons)

    phys_status: IntegrityStatus = "fail" if physical_violations else "pass"
    reasons.extend(physical_violations)

    unstable = repeat_spread_ratio is not None and (
        (not math.isfinite(repeat_spread_ratio)) or repeat_spread_ratio > (1.0 + noise_band)
    )
    if unstable:
        reasons.append(
            f"repeatability spread {repeat_spread_ratio!r} exceeds noise band {1.0 + noise_band:.4f}"
        )

    verdict: ScientificVerdict
    if execution_status != "complete" or comp_status != "pass":
        verdict = "invalid"
    elif phys_status != "pass":
        verdict = "unsafe"
    elif unstable:
        verdict = "unstable"
    elif train_status == "fail":
        verdict = "rejected"
    elif paired_metrics.regression_keys:
        verdict = "regression"
        reasons.append(f"regressions on keys: {list(paired_metrics.regression_keys)}")
    else:
        rel_ratio = paired_metrics.ratio_cand_over_base
        abs_ratio = paired_metrics.abs_ratio_cand_over_base
        assert rel_ratio is not None and abs_ratio is not None
        # Require improvement strictly beyond the noise band on relative AND non-regression on absolute.
        if rel_ratio < (1.0 - noise_band) and abs_ratio <= (1.0 + noise_band):
            verdict = "eligible_for_review"
        else:
            verdict = "inconclusive"
            reasons.append(
                f"improvement within noise band (rel_ratio={rel_ratio:.4f}, abs_ratio={abs_ratio:.4f}, "
                f"threshold<{1.0 - noise_band:.4f})"
            )

    return AcceptanceReport(
        execution_status=execution_status,
        training_integrity=train_status,
        physical_integrity=phys_status,
        comparison_validity=comp_status,
        scientific_verdict=verdict,
        eligible_for_review=(verdict == "eligible_for_review"),
        reasons=tuple(reasons),
        details={
            "baseline_provenance": asdict(baseline_provenance),
            "candidate_provenance": asdict(candidate_provenance),
            "paired_metrics": asdict(paired_metrics),
            "training_summary": None if training_summary is None else asdict(training_summary),
            "repeat_spread_ratio": repeat_spread_ratio,
            "noise_band": noise_band,
        },
    )


__all__ = [
    "DEFAULT_NOISE_BAND",
    "RATIO_FLOOR",
    "AcceptanceReport",
    "ExecutionStatus",
    "IntegrityStatus",
    "PairedMetricSummary",
    "ProvenanceRecord",
    "ScientificVerdict",
    "TrainingIntegritySummary",
    "aggregate_paired_observations",
    "audit_batch_execution",
    "audit_training_metrics",
    "canonical_geomean",
    "evaluate_experiment_acceptance",
]
