"""Datasets, SMPL helpers, and procedural multi-physics curriculum generators."""
from __future__ import annotations

from .cloth import ClothCurriculumSampler, ProceduralClothSample, generate_cloth_sample
from .coupled import CoupledCurriculumSampler
from .dataset import GarmentDataset, Sequence
from .hoi import HOICurriculumSampler, HOISample, HOISampleMeta
from .prepare import DataConfig, PrepareConfig, load_prepare_config
from .tet import ProceduralTetSample, TetCurriculumSampler, generate_tet_sample

__all__ = [
    "ClothCurriculumSampler",
    "CoupledCurriculumSampler",
    "DataConfig",
    "GarmentDataset",
    "HOICurriculumSampler",
    "HOISample",
    "HOISampleMeta",
    "PrepareConfig",
    "ProceduralClothSample",
    "ProceduralTetSample",
    "Sequence",
    "TetCurriculumSampler",
    "generate_cloth_sample",
    "generate_tet_sample",
    "load_prepare_config",
]
