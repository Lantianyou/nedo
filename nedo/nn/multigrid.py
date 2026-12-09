"""Opt-in 2-level Multigrid graph coarsening, local features, and optimizer."""
from dataclasses import dataclass
import math

import torch
from torch import nn

from ..state import History
from .network import (
    MIN_LOG_SCALE,
    MeanGraphBlock,
    MeshGraph,
    NormalizeBackward,
    NormalizePackedBackward,
    _packed_gradient_rms,
    free_rms,
    soft_clip,
)

COARSE_DEPTH = 2
COARSEN_PASSES = 2
LATENT_DIM = 16
MAX_LOG_SCALE = 0.0
_REL_CLAMP = 1e18


def _coarsen_once(src: torch.Tensor, dst: torch.Tensor, num_vertices: int):
    """Deterministic parallel greedy MIS-1 graph coarsening on GPU/CPU."""
    device = src.device
    if num_vertices == 0:
        empty = torch.empty(0, dtype=torch.int64, device=device)
        return empty, 0, empty, empty
    if num_vertices >= (1 << 24):
        raise ValueError(f"MIS coarsening supports up to {(1 << 24) - 1} vertices, got {num_vertices}")

    mask = src != dst
    src = src[mask].to(torch.int64)
    dst = dst[mask].to(torch.int64)

    idx = torch.arange(num_vertices, device=device, dtype=torch.int64)
    # Strictly unique positive deterministic priority (supports up to 16.7M vertices).
    h = (idx * 2654435761) & 0xFFFFFFFF
    priority = (h << 24) | idx

    assigned = torch.full((num_vertices,), -1, dtype=torch.int64, device=device)
    has_edges = src.numel() > 0

    for _ in range(64):
        unassigned = assigned < 0
        if not bool(unassigned.any()):
            break
        if has_edges:
            e_active = unassigned[src] & unassigned[dst]
            max_nbr = torch.full((num_vertices,), -1, dtype=torch.int64, device=device)
            if bool(e_active.any()):
                max_nbr.scatter_reduce_(0, dst[e_active], priority[src[e_active]], reduce="amax", include_self=True)
            seeds = unassigned & (priority > max_nbr)
        else:
            seeds = unassigned

        seed_ids = seeds.nonzero().flatten()
        assigned[seed_ids] = seed_ids

        if has_edges:
            e_from_seed = seeds[src] & (assigned[dst] < 0)
            if bool(e_from_seed.any()):
                best_seed_prio = torch.full((num_vertices,), -1, dtype=torch.int64, device=device)
                best_seed_prio.scatter_reduce_(
                    0, dst[e_from_seed], priority[src[e_from_seed]], reduce="amax", include_self=True,
                )
                covered = (assigned < 0) & (best_seed_prio >= 0)
                assigned[covered] = best_seed_prio[covered] & 0xFFFFFF

    remaining = assigned < 0
    if bool(remaining.any()):
        rem_ids = remaining.nonzero().flatten()
        assigned[rem_ids] = rem_ids

    unique_seeds, fine_to_coarse = torch.unique(assigned, return_inverse=True)
    num_coarse = int(unique_seeds.numel())

    if has_edges:
        c_src = fine_to_coarse[src]
        c_dst = fine_to_coarse[dst]
        c_mask = c_src != c_dst
        if bool(c_mask.any()):
            pairs = torch.unique(torch.stack((c_src[c_mask], c_dst[c_mask]), dim=1), dim=0)
            c_src, c_dst = pairs[:, 0], pairs[:, 1]
        else:
            c_src = c_src[:0]
            c_dst = c_dst[:0]
    else:
        c_src = src[:0]
        c_dst = dst[:0]
    return fine_to_coarse, num_coarse, c_src, c_dst


@dataclass(frozen=True)
class MultigridMeshGraph(MeshGraph):
    """Fine MeshGraph augmented with deterministic MIS coarsening, restriction, and prolongation."""

    coarse: MeshGraph | None = None
    fine_to_coarse: torch.Tensor | None = None
    restrict_members: torch.Tensor | None = None
    restrict_row_ptr: torch.Tensor | None = None

    @classmethod
    def build(cls, edges: torch.Tensor, vertices: int, *, coarse_levels: int = COARSEN_PASSES) -> "MultigridMeshGraph":
        base = MeshGraph.build(edges, vertices)
        if vertices <= 1:
            return cls(base.neighbors, base.row_ptr)

        sources, destinations = edges
        f2c, n_coarse, c_src, c_dst = _coarsen_once(sources, destinations, vertices)
        for _ in range(1, max(coarse_levels, 1)):
            if n_coarse <= 32:
                break
            m2c, n_next, c_src, c_dst = _coarsen_once(c_src, c_dst, n_coarse)
            if n_next >= n_coarse:
                break
            f2c = m2c[f2c]
            n_coarse = n_next

        c_loops = torch.arange(n_coarse, device=edges.device, dtype=torch.int64).expand(2, -1)
        if c_src.numel() > 0:
            c_edges = torch.cat((torch.stack((c_src, c_dst), dim=0), c_loops), dim=1)
        else:
            c_edges = c_loops
        coarse_graph = MeshGraph.build(c_edges, n_coarse)

        restrict_members = f2c.argsort(stable=True)
        c_counts = torch.bincount(f2c, minlength=n_coarse)
        restrict_row_ptr = torch.cat((c_counts.new_zeros(1), c_counts.cumsum(0)))
        return cls(
            neighbors=base.neighbors,
            row_ptr=base.row_ptr,
            coarse=coarse_graph,
            fine_to_coarse=f2c,
            restrict_members=restrict_members,
            restrict_row_ptr=restrict_row_ptr,
        )

    def restrict(self, values: torch.Tensor) -> torch.Tensor:
        mean = torch.nn.functional.embedding_bag(
            self.restrict_members, values.flatten(1).float(), self.restrict_row_ptr,
            mode="mean", include_last_offset=True)
        return mean.to(values.dtype).reshape(-1, *values.shape[1:])

    def prolongate(self, coarse_values: torch.Tensor) -> torch.Tensor:
        return coarse_values[self.fine_to_coarse]


def join_multigrid_graphs(graphs: list[MeshGraph]) -> MeshGraph:
    """Pack a list of MeshGraph or MultigridMeshGraph instances into a single disjoint graph."""
    has_coarse_flags = [getattr(g, "coarse", None) is not None for g in graphs]
    if any(has_coarse_flags) and not all(has_coarse_flags):
        raise ValueError("Cannot join a mix of flat MeshGraph and coarsened MultigridMeshGraph instances")

    neighbors = []
    rows = []
    vertices = 0
    edge_count = 0
    has_coarse = bool(graphs) and has_coarse_flags[0]
    coarse_graphs = [] if has_coarse else None
    f2c_list = [] if has_coarse else None
    r_members = [] if has_coarse else None
    r_rows = [] if has_coarse else None
    coarse_vertices = 0

    for graph in graphs:
        nv = len(graph.row_ptr) - 1
        ne = len(graph.neighbors)
        neighbors.append(graph.neighbors + vertices)
        rows.append(graph.row_ptr[:-1] + edge_count)
        if has_coarse:
            nc = len(graph.coarse.row_ptr) - 1
            coarse_graphs.append(graph.coarse)
            f2c_list.append(graph.fine_to_coarse + coarse_vertices)
            r_members.append(graph.restrict_members + vertices)
            r_rows.append(graph.restrict_row_ptr[:-1] + vertices)
            coarse_vertices += nc
        vertices += nv
        edge_count += ne

    rows.append(graphs[-1].row_ptr.new_full((1,), edge_count))
    if not has_coarse:
        return MeshGraph(torch.cat(neighbors), torch.cat(rows))
    r_rows.append(graphs[-1].restrict_row_ptr.new_full((1,), vertices))
    return MultigridMeshGraph(
        torch.cat(neighbors),
        torch.cat(rows),
        coarse=join_multigrid_graphs(coarse_graphs),
        fine_to_coarse=torch.cat(f2c_list),
        restrict_members=torch.cat(r_members),
        restrict_row_ptr=torch.cat(r_rows),
    )


def _safe_vec_norm(value: torch.Tensor) -> torch.Tensor:
    """Overflow/underflow-safe L2 norm along the last dimension."""
    peak = value.abs().amax(dim=-1, keepdim=True)
    scaled = value / torch.where(peak > 0, peak, torch.ones_like(peak))
    return peak * scaled.square().sum(dim=-1, keepdim=True).sqrt()


def _safe_cosine(
    a: torch.Tensor, b: torch.Tensor, a_norm: torch.Tensor, b_norm: torch.Tensor, eps_sq: float = 1e-12,
) -> torch.Tensor:
    """Overflow/underflow-safe cosine similarity matching (a·b) / (||a|| ||b|| + eps_sq) in normal range."""
    tiny = torch.finfo(a.dtype).tiny
    a_scale = a_norm.clamp_min(1.0)
    b_scale = b_norm.clamp_min(1.0)
    reg = (eps_sq / (a_scale * b_scale)).clamp_min(tiny)
    return ((a / a_scale) * (b / b_scale)).sum(dim=-1, keepdim=True) / ((a_norm / a_scale) * (b_norm / b_scale) + reg)


def _assemble_features(
    raw_gradient: torch.Tensor,
    prev_gradient: torch.Tensor,
    prev_update: torch.Tensor,
    gradient_rms: torch.Tensor,
    update_scale: torch.Tensor,
    pinned_mask: torch.Tensor,
    latent: torch.Tensor,
    graph: MeshGraph,
) -> torch.Tensor:
    """Build 37 per-vertex features: 9 base + 12 scale-invariant local diagnostics + 16 latent."""
    tiny = torch.finfo(raw_gradient.dtype).tiny
    g_rms = gradient_rms.clamp_min(tiny)
    u_mean = update_scale.mean(dim=-1, keepdim=True).clamp_min(tiny)

    g_rel = raw_gradient / g_rms
    # Clamp ratios so a sudden drop from non-zero gradient to exact 0 cannot overflow to inf -> NaN.
    pg_rel = (prev_gradient / g_rms).clamp(-_REL_CLAMP, _REL_CLAMP)
    u_rel = (prev_update / u_mean).clamp(-_REL_CLAMP, _REL_CLAMP)
    u_scaled = (prev_update / update_scale).clamp(-_REL_CLAMP, _REL_CLAMP)

    g_sq = g_rel.square().mean(dim=-1, keepdim=True)
    local_rms_rel = graph.neighbor_mean(g_sq).clamp_min(0.0).sqrt().clamp_min(1e-6)

    g_norm = _safe_vec_norm(g_rel)
    pg_norm = _safe_vec_norm(pg_rel)
    u_norm = _safe_vec_norm(u_rel)
    dg_norm = _safe_vec_norm(g_rel - pg_rel)

    return torch.cat((
        soft_clip(g_rel),
        soft_clip(pg_rel),
        soft_clip(u_scaled),
        soft_clip(g_rel / local_rms_rel),
        soft_clip((pg_rel / local_rms_rel).clamp(-1e4, 1e4)),
        soft_clip(torch.log(local_rms_rel)).masked_fill(pinned_mask, 0.0),
        _safe_cosine(g_rel, pg_rel, g_norm, pg_norm),
        _safe_cosine(g_rel, u_rel, g_norm, u_norm),
        soft_clip(torch.log(dg_norm + 1e-6) - torch.log(g_norm + 1e-6)).masked_fill(pinned_mask, 0.0),
        soft_clip(torch.log(g_norm + 1e-6) - torch.log(pg_norm + 1e-6)).masked_fill(pinned_mask, 0.0),
        pinned_mask.to(raw_gradient.dtype),
        latent.masked_fill(pinned_mask, 0.0),
    ), dim=-1)


def multigrid_node_features(
    *, gradient: torch.Tensor, history: History, pinned: torch.Tensor, graph: MeshGraph,
) -> tuple[torch.Tensor, torch.Tensor]:
    if gradient.shape[0] != 1:
        raise ValueError(f"multigrid_node_features requires batch size 1, got {gradient.shape[0]}")
    mask = pinned[None, :, None]
    raw_gradient = gradient.detach().masked_fill(mask, 0)
    gradient_rms = free_rms(raw_gradient, pinned)
    tiny = torch.finfo(history.last_update.dtype).tiny
    update_scale = history.log_scale.detach().exp().clamp_min(tiny)
    prev_g = history.last_gradient.detach().masked_fill(mask, 0)
    prev_u = history.last_update.detach().masked_fill(mask, 0)
    latent = (
        raw_gradient.new_zeros((raw_gradient.shape[1], LATENT_DIM))
        if history.latent is None
        else history.latent[0]
    )
    features = _assemble_features(
        raw_gradient[0], prev_g[0], prev_u[0], gradient_rms[0], update_scale[0], pinned[:, None], latent, graph,
    )
    return features[None], raw_gradient


def packed_multigrid_node_features(
    *,
    gradient: torch.Tensor,
    history: History,
    pinned: torch.Tensor,
    lengths: torch.Tensor,
    node_ids: torch.Tensor,
    graph: MeshGraph,
) -> tuple[torch.Tensor, torch.Tensor]:
    mask = pinned[:, None]
    raw_gradient = gradient.detach().masked_fill(mask, 0)
    tiny = torch.finfo(raw_gradient.dtype).tiny
    gradient_rms = _packed_gradient_rms(raw_gradient, pinned, lengths, node_ids)
    update_scale = history.log_scale.detach().exp().clamp_min(tiny).squeeze(1)[node_ids]
    prev_g = history.last_gradient.detach().masked_fill(mask, 0)
    prev_u = history.last_update.detach().masked_fill(mask, 0)
    latent = raw_gradient.new_zeros((raw_gradient.shape[0], LATENT_DIM)) if history.latent is None else history.latent
    features = _assemble_features(
        raw_gradient, prev_g, prev_u, gradient_rms, update_scale, mask, latent, graph,
    )
    return features, raw_gradient


class ScaleBackward(torch.autograd.Function):
    """Multiply incoming backward gradients by a scalar tensor without altering forward values."""

    @staticmethod
    def forward(ctx, value: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(scale)
        return value

    @staticmethod
    def backward(ctx, gradient: torch.Tensor):
        (scale,) = ctx.saved_tensors
        return gradient * scale, None


class MultigridOptimizer(nn.Module):
    """Opt-in 2-level Multigrid graph neural optimizer (enabled via NetworkConfig.multigrid=True)."""

    multigrid: bool = True
    coarse_depth: int = COARSE_DEPTH
    coarse_levels: int = COARSEN_PASSES
    latent_dim: int = LATENT_DIM
    max_log_scale: float = MAX_LOG_SCALE

    def __init__(self, width: int = 96, depth: int = 1, initial_scale: float = 1e-4):
        super().__init__()
        self.width = width
        self.depth = depth
        self.initial_scale = initial_scale

        in_dim = 21 + LATENT_DIM
        self.input_encoder = nn.Sequential(nn.Linear(in_dim, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(MeanGraphBlock(width) for _ in range(depth))

        self.restrict_norm = nn.LayerNorm(width)
        self.restrict_proj = nn.Linear(width, width)
        # Weight-tied coarse smoother applied `coarse_depth` times on the coarse graph.
        self.coarse_block = MeanGraphBlock(width, mlp_ratio=2)
        self.coarse_out_norm = nn.LayerNorm(width)
        self.prolong_proj = nn.Linear(width, width)
        nn.init.normal_(self.prolong_proj.weight, std=0.02)
        nn.init.zeros_(self.prolong_proj.bias)
        self.post_block = MeanGraphBlock(width, mlp_ratio=2)

        self.output_norm = nn.LayerNorm(width)
        self.direction_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 6))
        self.scale_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3))
        nn.init.zeros_(self.direction_head[-1].weight)
        nn.init.zeros_(self.direction_head[-1].bias)
        # Bounded per-vertex offset -2.0 + 3.0 * tanh(z / 3.0) in (-5.0, +1.0); init z so offset = 0.0.
        with torch.no_grad():
            self.direction_head[-1].bias[3:].fill_(3.0 * math.atanh(2.0 / 3.0))
        nn.init.zeros_(self.scale_head[-1].weight)
        nn.init.constant_(self.scale_head[-1].bias, math.log(3.0))

        self.latent_head = nn.Linear(width, 2 * LATENT_DIM)
        nn.init.normal_(self.latent_head.weight, std=0.02)
        nn.init.zeros_(self.latent_head.bias)

    def _clamp_scale(self, log_scale: torch.Tensor) -> torch.Tensor:
        return log_scale.clamp(MIN_LOG_SCALE, self.max_log_scale)

    def _update_latent(
        self, normalized: torch.Tensor, previous_latent: torch.Tensor | None, pinned: torch.Tensor | None = None,
    ) -> torch.Tensor:
        gate_logit, candidate = self.latent_head(normalized).chunk(2, dim=-1)
        gate = torch.sigmoid(gate_logit - 1.0)
        cand = torch.tanh(candidate)
        next_latent = gate * cand if previous_latent is None else (1.0 - gate) * previous_latent.to(gate.dtype) + gate * cand
        if pinned is not None:
            next_latent = next_latent.masked_fill(pinned[..., None], 0.0)
        return next_latent

    def _head_outputs(self, normalized: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.direction_head(normalized)
        direction = torch.tanh(out[..., :3])
        local_offset = -2.0 + 3.0 * torch.tanh(out[..., 3:] / 3.0)
        return direction, local_offset

    def _encode_hidden(self, features: torch.Tensor, graph: MeshGraph) -> torch.Tensor:
        dtype = self.input_encoder[0].weight.dtype
        hidden = self.input_encoder(features.to(dtype))
        for block in self.blocks:
            hidden = block(hidden, graph)
        if getattr(graph, "coarse", None) is not None:
            coarse = self.restrict_proj(graph.restrict(self.restrict_norm(hidden)))
            for _ in range(self.coarse_depth):
                coarse = self.coarse_block(coarse, graph.coarse)
            prolongated = graph.neighbor_mean(graph.prolongate(self.coarse_out_norm(coarse)))
            hidden = hidden + self.prolong_proj(prolongated)
            hidden = self.post_block(hidden, graph)
        return self.output_norm(hidden)

    def encode(self, features: torch.Tensor, graph: MeshGraph) -> tuple[torch.Tensor, torch.Tensor]:
        normalized = self._encode_hidden(features, graph)
        return normalized, self._head_outputs(normalized)[0]

    def forward(
        self, *, gradient: torch.Tensor, history: History, pinned: torch.Tensor, graph: MeshGraph,
    ) -> tuple[torch.Tensor, History]:
        batch, vertices, _ = gradient.shape
        features, raw_gradient = multigrid_node_features(
            gradient=gradient, history=history, pinned=pinned, graph=graph,
        )
        normalized = self._encode_hidden(features.flatten(0, 1), graph)
        direction, local_offset = self._head_outputs(normalized)
        hidden = normalized.reshape(batch, vertices, *normalized.shape[1:])
        direction = NormalizeBackward.apply(direction.reshape(batch, vertices, 3))
        delta_global = NormalizeBackward.apply(self.scale_controller(hidden.mean(dim=1, keepdim=True)))
        log_scale = self._clamp_scale(history.log_scale + delta_global.to(history.log_scale.dtype))
        local_offset = NormalizeBackward.apply(local_offset.reshape(batch, vertices, 3))
        effective_log_scale = self._clamp_scale(log_scale + local_offset.to(log_scale.dtype))
        update = effective_log_scale.exp() * direction
        next_latent = self._update_latent(hidden, history.latent, pinned[None] if pinned is not None else None)
        return update, History(raw_gradient, update, log_scale, next_latent)

    def forward_packed(
        self,
        features: torch.Tensor,
        graph: MeshGraph,
        previous_log_scale: torch.Tensor,
        lengths: torch.Tensor,
        node_ids: torch.Tensor,
        *,
        previous_latent: torch.Tensor | None = None,
        pinned: torch.Tensor | None = None,
        grad_scale: torch.Tensor | None = None,
    ):
        hidden = self._encode_hidden(features, graph)
        direction, raw_local = self._head_outputs(hidden)
        # ScaleBackward sits before Normalize*Backward in forward so it runs AFTER normalization in backward,
        # restoring exact unroll step weights w_k that Normalize*Backward would otherwise cancel.
        if grad_scale is not None:
            direction = ScaleBackward.apply(direction, grad_scale)
            raw_local = ScaleBackward.apply(raw_local, grad_scale)
        direction = NormalizePackedBackward.apply(direction, lengths, node_ids)
        pooled = hidden.new_zeros(lengths.shape[0], hidden.shape[1]).index_add(0, node_ids, hidden)
        pooled = pooled / lengths.clamp_min(1)[:, None]
        raw_global = self.scale_controller(pooled[:, None])
        if grad_scale is not None:
            raw_global = ScaleBackward.apply(raw_global, grad_scale)
        delta_global = NormalizeBackward.apply(raw_global)
        log_scale = self._clamp_scale(previous_log_scale + delta_global.to(previous_log_scale.dtype))
        local_offset = NormalizePackedBackward.apply(raw_local, lengths, node_ids)
        effective_log_scale = self._clamp_scale(log_scale.squeeze(1)[node_ids] + local_offset.to(log_scale.dtype))
        update = effective_log_scale.exp() * direction
        next_latent = self._update_latent(hidden, previous_latent, pinned)
        return update, log_scale, next_latent

    def build_graph(self, edges: torch.Tensor, vertices: int) -> MultigridMeshGraph:
        return MultigridMeshGraph.build(edges, vertices, coarse_levels=self.coarse_levels)

    def initial_history(self, positions: torch.Tensor) -> History:
        return History.zeros(positions, self.initial_scale, latent_dim=self.latent_dim)

    def scale_controller(self, features: torch.Tensor) -> torch.Tensor:
        return 2.0 * torch.tanh(self.scale_head(features) / 2.0) - 1.0
