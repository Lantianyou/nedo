"""Canonical benchmark adapter & experiment acceptance package decoupling ``nedo.solver`` from locked ``nedo.bench_v2``."""
from __future__ import annotations

from .acceptance import (
    DEFAULT_NOISE_BAND,
    AcceptanceReport,
    PairedMetricSummary,
    ProvenanceRecord,
    TrainingIntegritySummary,
    aggregate_paired_observations,
    audit_batch_execution,
    audit_training_metrics,
    canonical_geomean,
    evaluate_experiment_acceptance,
)
from .adapter import BenchProblemOracle, NPCOv2BenchSolver

__all__ = [
    "DEFAULT_NOISE_BAND",
    "AcceptanceReport",
    "BenchProblemOracle",
    "NPCOv2BenchSolver",
    "PairedMetricSummary",
    "ProvenanceRecord",
    "TrainingIntegritySummary",
    "aggregate_paired_observations",
    "audit_batch_execution",
    "audit_training_metrics",
    "canonical_geomean",
    "evaluate_experiment_acceptance",
]
