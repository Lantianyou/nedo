"""Unified multi-physics benchmark suites (Cloth, Tet, ABD, Rod) and metric aggregation."""
from __future__ import annotations

from .abd_benchmarks import build_abd_crucibles, evaluate_abd_model
from .cloth_suite import eval_suite as evaluate_cloth_suite
from .metrics import merge_jsonl_to_csv
from .rod_benchmarks import build_rod_crucibles, evaluate_rod_crucibles
from .tet_benchmarks import build_tet_crucibles, evaluate_tet_model

__all__ = [
    "build_abd_crucibles",
    "build_rod_crucibles",
    "build_tet_crucibles",
    "evaluate_abd_model",
    "evaluate_cloth_suite",
    "evaluate_rod_crucibles",
    "evaluate_tet_model",
    "merge_jsonl_to_csv",
]
