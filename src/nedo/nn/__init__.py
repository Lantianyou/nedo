"""Neural optimizer architectures, multigrid coarsening, feature extraction, and fused Triton backends."""
from __future__ import annotations

from typing import Any

import torch

from ..config import NetworkConfig
from .coarsening import MultigridMeshGraph, join_multigrid_graphs
from .features import (
    INTERFACE_DIM,
    REGIME_DIM,
    extract_features,
    extract_packed_features,
    multigrid_node_features,
    packed_multigrid_node_features,
)
from .fused import FusedMultigridOptimizer, fused_backend
from .multigrid import FILM_HIDDEN, MultigridOptimizer, SpectralFiLM
from .network import LearnedOptimizer, MeshGraph, node_features, packed_node_features

OptimizerNetwork = LearnedOptimizer | MultigridOptimizer


def build_optimizer(config: NetworkConfig | None = None, /, **overrides: Any) -> OptimizerNetwork:
    """Build the optimizer network described by a validated :class:`NetworkConfig`.

    ``build_optimizer(width=128, multigrid=True, ...)`` is shorthand for ``build_optimizer(NetworkConfig(...))``; all
    defaults and cross-field rules live in ``NetworkConfig``.  Prefer presets: ``nedo.arch.network_from_preset``.
    """
    if config is None:
        config = NetworkConfig(**overrides)
    elif overrides:
        raise TypeError("pass either a NetworkConfig or keyword overrides, not both")
    if config.multigrid:
        return MultigridOptimizer(config)
    return LearnedOptimizer(width=config.width, depth=config.depth, initial_scale=config.initial_scale)


def build_graph(
    edges: torch.Tensor,
    vertices: int,
    *,
    multigrid: bool = False,
    coarse_levels: int = 2,
    coarsen_mode: str = "fixed",
    target_coarsen_ratio: float = 10.0,
    vertex_stiffness: torch.Tensor | None = None,
    amg_ratio_threshold: float = 10.0,
) -> MeshGraph:
    if not multigrid:
        return MeshGraph.build(edges, vertices)
    return MultigridMeshGraph.build(
        edges,
        vertices,
        coarse_levels=coarse_levels,
        coarsen_mode=coarsen_mode,
        target_coarsen_ratio=target_coarsen_ratio,
        vertex_stiffness=vertex_stiffness,
        amg_ratio_threshold=amg_ratio_threshold,
    )


def forward_packed_step(
    network: OptimizerNetwork,
    features: torch.Tensor,
    graph: MeshGraph,
    previous_log_scale: torch.Tensor,
    lengths: torch.Tensor,
    node_ids: torch.Tensor,
    *,
    previous_latent: torch.Tensor | None = None,
    pinned: torch.Tensor | None = None,
    grad_scale: torch.Tensor | None = None,
    p_newton: torch.Tensor | None = None,
    p_scale: torch.Tensor | None = None,
    previous_update: torch.Tensor | None = None,
    raw_gradient: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
    hessian6: torch.Tensor | None = None,
    inertia_diag: torch.Tensor | None = None,
    previous_gradient: torch.Tensor | None = None,
    krylov_g_rem: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Polymorphic packed-batch forward pass returning ``(update, next_log_scale, next_latent)``."""
    if isinstance(network, MultigridOptimizer):
        return network.forward_packed(
            features,
            graph,
            previous_log_scale,
            lengths,
            node_ids,
            previous_latent=previous_latent,
            pinned=pinned,
            grad_scale=grad_scale,
            p_newton=p_newton,
            p_scale=p_scale,
            previous_update=previous_update,
            raw_gradient=raw_gradient,
            positions=positions,
            hessian6=hessian6,
            inertia_diag=inertia_diag,
            previous_gradient=previous_gradient,
            krylov_g_rem=krylov_g_rem,
        )
    update, next_log_scale = network.forward_packed(features, graph, previous_log_scale, lengths, node_ids)
    return update, next_log_scale, None


__all__ = [
    "FILM_HIDDEN",
    "FusedMultigridOptimizer",
    "INTERFACE_DIM",
    "LearnedOptimizer",
    "MeshGraph",
    "MultigridMeshGraph",
    "MultigridOptimizer",
    "OptimizerNetwork",
    "REGIME_DIM",
    "SpectralFiLM",
    "build_graph",
    "build_optimizer",
    "extract_features",
    "extract_packed_features",
    "forward_packed_step",
    "fused_backend",
    "join_multigrid_graphs",
    "multigrid_node_features",
    "node_features",
    "packed_multigrid_node_features",
    "packed_node_features",
]
