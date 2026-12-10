"""Articulated Affine Body Dynamics (ABD) curriculum, packed batch evaluator, and specialist trainer."""
from __future__ import annotations

from .batch import ABDEpisode, ABDEpisodePool, PackedBatch
from .curriculum import (
    ABDCurriculumSampler,
    ABDProblem,
    JointSpec,
    RevoluteJointAligned,
    TetPart,
    build_joints,
    build_system,
    problem_system,
)
from .trainer import main

__all__ = [
    "ABDCurriculumSampler",
    "ABDEpisode",
    "ABDEpisodePool",
    "ABDProblem",
    "JointSpec",
    "PackedBatch",
    "RevoluteJointAligned",
    "TetPart",
    "build_joints",
    "build_system",
    "main",
    "problem_system",
]
