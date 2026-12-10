"""Unified multi-physics benchmark suites (Cloth, Tet, ABD, Rod) and metric aggregation."""
from __future__ import annotations

from .abd_benchmarks import build_abd_crucibles, evaluate_abd_model
from .cloth_suite import eval_suite as evaluate_cloth_suite
from .coupled_benchmarks import build_coupled_crucibles, evaluate_coupled_crucibles
from .metrics import merge_jsonl_to_csv
from .phase0_gate import benchmark_e2e_10k, evaluate_rollout_300f, run_phase0_gate
from .rod_benchmarks import build_rod_crucibles, evaluate_rod_crucibles
from .tet_benchmarks import build_tet_crucibles, evaluate_tet_model

__all__ = [
    "benchmark_e2e_10k",
    "build_abd_crucibles",
    "build_coupled_crucibles",
    "build_rod_crucibles",
    "build_tet_crucibles",
    "evaluate_abd_model",
    "evaluate_cloth_suite",
    "evaluate_coupled_crucibles",
    "evaluate_rod_crucibles",
    "evaluate_rollout_300f",
    "evaluate_tet_model",
    "merge_jsonl_to_csv",
    "run_phase0_gate",
]
