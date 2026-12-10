"""Shared compatibility helpers for Foundation V2 training and evaluation scripts."""
from __future__ import annotations

from dataclasses import asdict

import torch

from nedo.config import NetworkConfig, load_checkpoint
from nedo.nn import build_optimizer
from nedo.nn.multigrid import (
    MultigridMeshGraph,
    MultigridOptimizer,
    join_multigrid_graphs,
    multigrid_node_features,
    packed_multigrid_node_features,
)
from nedo.nn.network import LearnedOptimizer, MeshGraph, node_features, packed_node_features

OptimizerModule = LearnedOptimizer | MultigridOptimizer


def build_foundation_graph(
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


def load_foundation_network(weights_path, device: torch.device) -> OptimizerModule:
    ckpt = load_checkpoint(weights_path)
    cfg = dict(ckpt["config"]["network"])
    valid = {f.name for f in NetworkConfig.__dataclass_fields__.values()}
    filtered = {k: v for k, v in cfg.items() if k in valid}
    net = build_optimizer(**filtered).to(device).eval()
    net.load_state_dict(ckpt.get("network", ckpt.get("model")), strict=True)
    return net


def build_from_config(cfg: NetworkConfig, device: torch.device, *, train: bool = True) -> OptimizerModule:
    net = build_optimizer(**asdict(cfg)).to(device)
    return net.train() if train else net.eval()


def eval_node_features(
    network: OptimizerModule,
    *,
    gradient: torch.Tensor,
    history,
    pinned: torch.Tensor,
    graph: MeshGraph,
    hessian6: torch.Tensor | None = None,
    inertia_diag: torch.Tensor | None = None,
):
    if isinstance(network, MultigridOptimizer):
        return multigrid_node_features(
            gradient=gradient,
            history=history,
            pinned=pinned,
            graph=graph,
            local_features=network.local_features,
            latent_dim=network.latent_dim,
            hessian6=hessian6,
            inertia_diag=inertia_diag,
            hessian_features=network.hessian_features,
        )
    return node_features(gradient=gradient, history=history, pinned=pinned)


def packed_features_for(
    network: OptimizerModule,
    *,
    gradient: torch.Tensor,
    history,
    pinned: torch.Tensor,
    lengths: torch.Tensor,
    node_ids: torch.Tensor,
    graph: MeshGraph,
    local_features: bool | None = None,
    hessian6: torch.Tensor | None = None,
    inertia_diag: torch.Tensor | None = None,
    hessian_features: str | None = None,
    return_newton: bool = False,
):
    if isinstance(network, MultigridOptimizer):
        return packed_multigrid_node_features(
            gradient=gradient,
            history=history,
            pinned=pinned,
            lengths=lengths,
            node_ids=node_ids,
            graph=graph,
            local_features=network.local_features if local_features is None else local_features,
            latent_dim=network.latent_dim,
            hessian6=hessian6,
            inertia_diag=inertia_diag,
            hessian_features=network.hessian_features if hessian_features is None else hessian_features,
            return_newton=return_newton,
        )
    feats, raw_grad = packed_node_features(
        gradient=gradient, history=history, pinned=pinned, lengths=lengths, node_ids=node_ids,
    )
    if return_newton:
        return feats, raw_grad, None, None
    return feats, raw_grad


def forward_packed_any(
    network: OptimizerModule,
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
):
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
        )
    update, next_log_scale = network.forward_packed(features, graph, previous_log_scale, lengths, node_ids)
    return update, next_log_scale, None


__all__ = [
    "MeshGraph",
    "MultigridMeshGraph",
    "OptimizerModule",
    "build_foundation_graph",
    "build_from_config",
    "eval_node_features",
    "forward_packed_any",
    "join_multigrid_graphs",
    "load_foundation_network",
    "packed_features_for",
]
