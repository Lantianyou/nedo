from dataclasses import dataclass
import math

import torch
from torch import nn

from ..state import History

MIN_LOG_SCALE = -20.0


def soft_clip(value: torch.Tensor) -> torch.Tensor:
    return 10.0 * torch.tanh(value / 10.0)


def free_rms(value: torch.Tensor, pinned: torch.Tensor) -> torch.Tensor:
    peak = value.abs().amax(dim=(1, 2), keepdim=True)
    scaled = value / torch.where(peak > 0, peak, torch.ones_like(peak))
    count = ((~pinned).sum() * value.shape[-1]).clamp_min(1)
    mean_square = scaled.square().sum(dim=(1, 2), keepdim=True) / count
    tiny = torch.finfo(value.dtype).tiny
    return (peak * mean_square.clamp_min(tiny).sqrt()).clamp_min(tiny)


def feature_channels(raw_gradient, history, mask, gradient_rms, update_scale):
    return torch.cat((
        soft_clip(raw_gradient / gradient_rms),
        soft_clip(history.last_gradient.masked_fill(mask, 0) / gradient_rms),
        soft_clip(history.last_update.masked_fill(mask, 0) / update_scale),
    ), dim=-1)


def _local_diagnostic_channels(
    raw_gradient: torch.Tensor,
    prev_gradient: torch.Tensor,
    prev_update: torch.Tensor,
    gradient_rms: torch.Tensor,
    update_scale: torch.Tensor,
    pinned_mask: torch.Tensor,
    graph: "MeshGraph",
) -> torch.Tensor:
    """Build 12 scale-invariant local features per vertex (6 local-RMS grads + 6 scalar diagnostics)."""
    tiny = torch.finfo(raw_gradient.dtype).tiny
    floor = (gradient_rms * 1e-6).clamp_min(tiny)
    g_sq = raw_gradient.square().mean(dim=-1, keepdim=True)
    nbr_sq = graph.neighbor_mean(g_sq)
    local_rms = nbr_sq.clamp_min(0.0).sqrt().clamp_min(floor)

    f_g_local = soft_clip(raw_gradient / local_rms)
    f_pg_local = soft_clip(prev_gradient / local_rms)

    g_norm = raw_gradient.norm(dim=-1, keepdim=True)
    pg_norm = prev_gradient.norm(dim=-1, keepdim=True)
    u_norm = prev_update.norm(dim=-1, keepdim=True)
    u_floor = (update_scale.mean(dim=-1, keepdim=True) * 1e-6).clamp_min(tiny)

    log_rms_ratio = soft_clip(torch.log(local_rms / gradient_rms.clamp_min(tiny))).masked_fill(pinned_mask, 0.0)
    cos_g_pg = (raw_gradient * prev_gradient).sum(dim=-1, keepdim=True) / (g_norm * pg_norm + floor * floor)
    cos_g_u = (raw_gradient * prev_update).sum(dim=-1, keepdim=True) / (g_norm * u_norm + floor * u_floor)
    dg_norm = (raw_gradient - prev_gradient).norm(dim=-1, keepdim=True)
    log_dg_ratio = soft_clip(torch.log((dg_norm + floor) / (g_norm + floor))).masked_fill(pinned_mask, 0.0)
    log_g_change = soft_clip(torch.log((g_norm + floor) / (pg_norm + floor))).masked_fill(pinned_mask, 0.0)
    pinned_feat = pinned_mask.to(raw_gradient.dtype)

    return torch.cat((
        f_g_local,
        f_pg_local,
        log_rms_ratio,
        cos_g_pg,
        cos_g_u,
        log_dg_ratio,
        log_g_change,
        pinned_feat,
    ), dim=-1)


def _assemble_features(
    raw_gradient: torch.Tensor,
    prev_gradient: torch.Tensor,
    prev_update: torch.Tensor,
    gradient_rms: torch.Tensor,
    update_scale: torch.Tensor,
    pinned_mask: torch.Tensor,
    latent: torch.Tensor | None,
    graph: "MeshGraph | None",
    local_features: bool,
) -> torch.Tensor:
    parts = [torch.cat((
        soft_clip(raw_gradient / gradient_rms),
        soft_clip(prev_gradient / gradient_rms),
        soft_clip(prev_update / update_scale),
    ), dim=-1)]
    if local_features:
        if graph is None:
            raise ValueError("local_features requires a MeshGraph")
        parts.append(_local_diagnostic_channels(
            raw_gradient, prev_gradient, prev_update, gradient_rms, update_scale, pinned_mask, graph,
        ))
    if latent is not None:
        parts.append(latent.masked_fill(pinned_mask, 0.0))
    return torch.cat(parts, dim=-1)


def node_features(
    *,
    gradient: torch.Tensor,
    history: History,
    pinned: torch.Tensor,
    graph: "MeshGraph | None" = None,
    local_features: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    mask = pinned[None, :, None]
    raw_gradient = gradient.detach().masked_fill(mask, 0)
    gradient_rms = free_rms(raw_gradient, pinned)
    tiny = torch.finfo(history.last_update.dtype).tiny
    update_scale = history.log_scale.detach().exp().clamp_min(tiny)

    if not local_features and history.latent is None:
        return feature_channels(raw_gradient, history, mask, gradient_rms, update_scale), raw_gradient

    if raw_gradient.shape[0] != 1:
        raise ValueError(f"node_features with local_features/latent requires batch size 1, got {raw_gradient.shape[0]}")
    prev_g = history.last_gradient.detach().masked_fill(mask, 0)
    prev_u = history.last_update.detach().masked_fill(mask, 0)
    features = _assemble_features(
        raw_gradient[0],
        prev_g[0],
        prev_u[0],
        gradient_rms[0],
        update_scale[0],
        pinned[:, None],
        None if history.latent is None else history.latent[0],
        graph,
        local_features,
    )
    return features[None], raw_gradient


def packed_node_features(
    *,
    gradient: torch.Tensor,
    history: History,
    pinned: torch.Tensor,
    lengths: torch.Tensor,
    node_ids: torch.Tensor,
    graph: "MeshGraph | None" = None,
    local_features: bool = False,
):
    mask = pinned[:, None]
    raw_gradient = gradient.detach().masked_fill(mask, 0)
    tiny = torch.finfo(raw_gradient.dtype).tiny
    peak = torch.segment_reduce(raw_gradient.abs().amax(-1), "max", lengths=lengths, unsafe=True)
    scaled = raw_gradient / torch.where(peak > 0, peak, 1.0)[node_ids, None]
    free_count = torch.segment_reduce((~pinned).to(raw_gradient.dtype), "sum", lengths=lengths, unsafe=True)
    count = (free_count * 3).clamp_min(1)
    mean_square = torch.segment_reduce(scaled.square().sum(-1), "sum", lengths=lengths, unsafe=True) / count
    gradient_rms = (peak * mean_square.clamp_min(tiny).sqrt()).clamp_min(tiny)[node_ids, None]
    update_scale = history.log_scale.detach().exp().clamp_min(tiny).squeeze(1)[node_ids]

    if not local_features and history.latent is None:
        return feature_channels(raw_gradient, history, mask, gradient_rms, update_scale), raw_gradient

    prev_g = history.last_gradient.detach().masked_fill(mask, 0)
    prev_u = history.last_update.detach().masked_fill(mask, 0)
    features = _assemble_features(
        raw_gradient, prev_g, prev_u, gradient_rms, update_scale, mask, history.latent, graph, local_features,
    )
    return features, raw_gradient


def _coarsen_once(src: torch.Tensor, dst: torch.Tensor, num_vertices: int):
    """Deterministic parallel greedy MIS-1 graph coarsening on GPU/CPU."""
    device = src.device
    if num_vertices == 0:
        empty = torch.empty(0, dtype=torch.int64, device=device)
        return empty, 0, empty, empty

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
class MeshGraph:
    neighbors: torch.Tensor
    row_ptr: torch.Tensor
    coarse: "MeshGraph | None" = None
    fine_to_coarse: torch.Tensor | None = None
    restrict_members: torch.Tensor | None = None
    restrict_row_ptr: torch.Tensor | None = None

    @classmethod
    def build(
        cls,
        edges: torch.Tensor,
        vertices: int,
        *,
        multigrid: bool = False,
        coarse_levels: int = 2,
    ) -> "MeshGraph":
        sources, destinations = edges
        neighbors = sources[destinations.argsort(stable=True)]
        counts = torch.bincount(destinations, minlength=vertices)
        row_ptr = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
        if not multigrid or vertices <= 1:
            return cls(neighbors, row_ptr)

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
        coarse_graph = cls.build(c_edges, n_coarse, multigrid=False)

        restrict_members = f2c.argsort(stable=True)
        c_counts = torch.bincount(f2c, minlength=n_coarse)
        restrict_row_ptr = torch.cat((c_counts.new_zeros(1), c_counts.cumsum(0)))
        return cls(
            neighbors=neighbors,
            row_ptr=row_ptr,
            coarse=coarse_graph,
            fine_to_coarse=f2c,
            restrict_members=restrict_members,
            restrict_row_ptr=restrict_row_ptr,
        )

    def neighbor_mean(self, values: torch.Tensor) -> torch.Tensor:
        mean = torch.nn.functional.embedding_bag(
            self.neighbors, values.flatten(1).float(), self.row_ptr,
            mode="mean", include_last_offset=True)
        return mean.to(values.dtype).reshape_as(values)

    def restrict(self, values: torch.Tensor) -> torch.Tensor:
        mean = torch.nn.functional.embedding_bag(
            self.restrict_members, values.flatten(1).float(), self.restrict_row_ptr,
            mode="mean", include_last_offset=True)
        return mean.to(values.dtype).reshape(-1, *values.shape[1:])

    def prolongate(self, coarse_values: torch.Tensor) -> torch.Tensor:
        return coarse_values[self.fine_to_coarse]


class NormalizeBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value: torch.Tensor) -> torch.Tensor:
        return value

    @staticmethod
    def backward(ctx, gradient: torch.Tensor) -> tuple[torch.Tensor]:
        dims = tuple(range(1, gradient.ndim))
        peak = gradient.abs().amax(dim=dims, keepdim=True)
        scaled = gradient / torch.where(peak > 0, peak, torch.ones_like(peak))
        norm = scaled.square().sum(dim=dims, keepdim=True).sqrt()
        return (scaled / torch.where(norm > 0, norm, torch.ones_like(norm)),)


class NormalizePackedBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, lengths, node_ids):
        ctx.save_for_backward(lengths, node_ids)
        return value

    @staticmethod
    def backward(ctx, gradient):
        lengths, node_ids = ctx.saved_tensors
        peak = torch.segment_reduce(gradient.abs().amax(-1), "max", lengths=lengths, unsafe=True)
        scaled = gradient / torch.where(peak > 0, peak, 1.0)[node_ids, None]
        norm = torch.segment_reduce(scaled.square().sum(-1), "sum", lengths=lengths, unsafe=True).sqrt()
        return scaled / torch.where(norm > 0, norm, 1.0)[node_ids, None], None, None


class ScaleBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(scale)
        return value

    @staticmethod
    def backward(ctx, gradient: torch.Tensor):
        (scale,) = ctx.saved_tensors
        return gradient * scale, None


class MeanGraphBlock(nn.Module):
    def __init__(self, width: int, mlp_ratio: int = 4):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.projection = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, mlp_ratio * width), nn.GELU(), nn.Linear(mlp_ratio * width, width),
        )

    def forward(self, x: torch.Tensor, graph: MeshGraph) -> torch.Tensor:
        mean = graph.neighbor_mean(self.norm1(x))
        x = x + self.projection(mean)
        return x + self.mlp(self.norm2(x))


class LearnedOptimizer(nn.Module):
    """Graph neural optimizer predicting per-vertex updates and adaptive log step scales."""

    def __init__(
        self,
        width: int = 96,
        depth: int = 1,
        initial_scale: float = 1e-4,
        *,
        multigrid: bool = False,
        coarse_depth: int = 2,
        coarse_levels: int = 2,
        post_smooth: bool = True,
        per_vertex_scale: bool = False,
        local_features: bool = False,
        latent_dim: int = 0,
        max_log_scale: float | None = None,
    ):
        super().__init__()
        self.width = width
        self.depth = depth
        self.initial_scale = initial_scale
        self.multigrid = multigrid
        self.coarse_depth = coarse_depth
        self.coarse_levels = coarse_levels
        self.post_smooth = post_smooth
        self.per_vertex_scale = per_vertex_scale
        self.local_features = local_features
        self.latent_dim = latent_dim
        self.max_log_scale = max_log_scale

        in_dim = (21 if local_features else 9) + latent_dim
        self.input_encoder = nn.Sequential(nn.Linear(in_dim, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(MeanGraphBlock(width) for _ in range(depth))

        if multigrid:
            self.restrict_norm = nn.LayerNorm(width)
            self.restrict_proj = nn.Linear(width, width)
            # Single weight-tied coarse smoother applied `coarse_depth` times on the coarse graph.
            self.coarse_block = MeanGraphBlock(width, mlp_ratio=2)
            self.coarse_out_norm = nn.LayerNorm(width)
            self.prolong_proj = nn.Linear(width, width)
            nn.init.normal_(self.prolong_proj.weight, std=0.02)
            nn.init.zeros_(self.prolong_proj.bias)
            self.post_block = MeanGraphBlock(width, mlp_ratio=2) if post_smooth else None
        else:
            self.coarse_block = None
            self.post_block = None

        self.output_norm = nn.LayerNorm(width)
        dir_out = 6 if per_vertex_scale else 3
        self.direction_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, dir_out))
        self.scale_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3))
        nn.init.zeros_(self.direction_head[-1].weight)
        nn.init.zeros_(self.direction_head[-1].bias)
        if per_vertex_scale:
            # Bounded asymmetric offset -2.0 + 3.0 * tanh(z / 3.0) in (-5.0, +1.0); init z so offset = 0.0.
            with torch.no_grad():
                self.direction_head[-1].bias[3:].fill_(3.0 * math.atanh(2.0 / 3.0))
        nn.init.zeros_(self.scale_head[-1].weight)
        nn.init.constant_(self.scale_head[-1].bias, math.log(3.0))

        if latent_dim > 0:
            self.latent_head = nn.Linear(width, 2 * latent_dim)
            nn.init.normal_(self.latent_head.weight, std=0.02)
            nn.init.zeros_(self.latent_head.bias)
        else:
            self.latent_head = None

    def _clamp_scale(self, log_scale: torch.Tensor) -> torch.Tensor:
        log_scale = log_scale.clamp_min(MIN_LOG_SCALE)
        if self.max_log_scale is not None:
            log_scale = log_scale.clamp_max(self.max_log_scale)
        return log_scale

    def _update_latent(
        self,
        normalized: torch.Tensor,
        previous_latent: torch.Tensor | None,
        pinned: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        if self.latent_head is None:
            return None
        gate_logit, candidate = self.latent_head(normalized).chunk(2, dim=-1)
        gate = torch.sigmoid(gate_logit - 1.0)
        cand = torch.tanh(candidate)
        if previous_latent is None:
            next_latent = gate * cand
        else:
            next_latent = (1.0 - gate) * previous_latent.to(gate.dtype) + gate * cand
        if pinned is not None:
            mask = pinned[..., None]
            next_latent = next_latent.masked_fill(mask, 0.0)
        return next_latent

    def _head_outputs(self, normalized: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        out = self.direction_head(normalized)
        if not self.per_vertex_scale:
            return torch.tanh(out), None
        direction = torch.tanh(out[..., :3])
        local_offset = -2.0 + 3.0 * torch.tanh(out[..., 3:] / 3.0)
        return direction, local_offset

    def forward(
        self, *, gradient: torch.Tensor, history: History,
        pinned: torch.Tensor, graph: MeshGraph,
    ) -> tuple[torch.Tensor, History]:
        batch, vertices, _ = gradient.shape
        features, raw_gradient = node_features(
            gradient=gradient,
            history=history,
            pinned=pinned,
            graph=graph,
            local_features=self.local_features,
        )
        normalized = self._encode_hidden(features.flatten(0, 1), graph)
        direction, local_offset = self._head_outputs(normalized)
        hidden = normalized.reshape(batch, vertices, *normalized.shape[1:])
        direction = NormalizeBackward.apply(direction.reshape(batch, vertices, 3))
        delta_global = NormalizeBackward.apply(self.scale_controller(hidden.mean(dim=1, keepdim=True)))
        log_scale = self._clamp_scale(history.log_scale + delta_global.to(history.log_scale.dtype))
        if local_offset is not None:
            local_offset = NormalizeBackward.apply(local_offset.reshape(batch, vertices, 3))
            effective_log_scale = self._clamp_scale(log_scale + local_offset.to(log_scale.dtype))
            update = effective_log_scale.exp() * direction
        else:
            update = log_scale.exp() * direction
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
        direction = NormalizePackedBackward.apply(direction, lengths, node_ids)
        pooled = hidden.new_zeros(lengths.shape[0], hidden.shape[1]).index_add(0, node_ids, hidden)
        pooled = pooled / lengths.clamp_min(1)[:, None]
        raw_global = self.scale_controller(pooled[:, None])
        if grad_scale is not None:
            raw_global = ScaleBackward.apply(raw_global, grad_scale)
        delta_global = NormalizeBackward.apply(raw_global)
        log_scale = self._clamp_scale(previous_log_scale + delta_global.to(previous_log_scale.dtype))
        if raw_local is not None:
            if grad_scale is not None:
                raw_local = ScaleBackward.apply(raw_local, grad_scale)
            local_offset = NormalizePackedBackward.apply(raw_local, lengths, node_ids)
            effective_log_scale = self._clamp_scale(
                log_scale.squeeze(1)[node_ids] + local_offset.to(log_scale.dtype),
            )
            update = effective_log_scale.exp() * direction
        else:
            update = log_scale.exp().squeeze(1)[node_ids] * direction
        next_latent = self._update_latent(hidden, previous_latent, pinned)
        return update, log_scale, next_latent

    def _encode_hidden(self, features: torch.Tensor, graph: MeshGraph) -> torch.Tensor:
        dtype = self.input_encoder[0].weight.dtype
        hidden = self.input_encoder(features.to(dtype))
        for block in self.blocks:
            hidden = block(hidden, graph)
        if self.multigrid and graph.coarse is not None:
            coarse = self.restrict_proj(graph.restrict(self.restrict_norm(hidden)))
            for _ in range(self.coarse_depth):
                coarse = self.coarse_block(coarse, graph.coarse)
            prolongated = graph.neighbor_mean(graph.prolongate(self.coarse_out_norm(coarse)))
            hidden = hidden + self.prolong_proj(prolongated)
            if self.post_block is not None:
                hidden = self.post_block(hidden, graph)
        return self.output_norm(hidden)

    def encode(self, features: torch.Tensor, graph: MeshGraph) -> tuple[torch.Tensor, torch.Tensor]:
        normalized = self._encode_hidden(features, graph)
        return normalized, self._head_outputs(normalized)[0]

    def initial_history(self, positions: torch.Tensor) -> History:
        return History.zeros(
            positions,
            self.initial_scale,
            latent_dim=self.latent_dim,
        )

    def scale_controller(self, features: torch.Tensor) -> torch.Tensor:
        return 2.0 * torch.tanh(self.scale_head(features) / 2.0) - 1.0


def forward_packed(
    network: LearnedOptimizer,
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
    return network.forward_packed(
        features,
        graph,
        previous_log_scale,
        lengths,
        node_ids,
        previous_latent=previous_latent,
        pinned=pinned,
        grad_scale=grad_scale,
    )
