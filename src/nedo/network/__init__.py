"""Canonical NPCO v2 neural network architecture, building blocks, and checkpoint I/O."""
from __future__ import annotations

from .blocks import CoarseGlobalAttention, MeanGraphBlock, soft_clip
from .checkpoint import (
    NPCO_V2_SCHEMA_VERSION,
    load_checkpoint,
    load_npco_v2_checkpoint,
    save_checkpoint,
    save_npco_v2_checkpoint,
    tensor_state_sha256,
)
from .multiscale import MultiScaleOptimizer
from .npco import (
    ModelEMA,
    NPCOv2Net,
    ProposalNetwork,
    ProposalOutput,
    clip_proposals_to_vcycle,
    count_parameters,
)

__all__ = [
    "CoarseGlobalAttention",
    "MeanGraphBlock",
    "ModelEMA",
    "MultiScaleOptimizer",
    "NPCO_V2_SCHEMA_VERSION",
    "NPCOv2Net",
    "ProposalNetwork",
    "ProposalOutput",
    "clip_proposals_to_vcycle",
    "count_parameters",
    "load_checkpoint",
    "load_npco_v2_checkpoint",
    "save_checkpoint",
    "save_npco_v2_checkpoint",
    "soft_clip",
    "tensor_state_sha256",
]
