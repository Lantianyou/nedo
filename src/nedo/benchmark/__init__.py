"""Canonical benchmark adapter package decoupling ``nedo.solver`` from locked ``nedo.bench_v2``."""
from __future__ import annotations

from .adapter import BenchProblemOracle, NPCOv2BenchSolver

__all__ = [
    "BenchProblemOracle",
    "NPCOv2BenchSolver",
]
