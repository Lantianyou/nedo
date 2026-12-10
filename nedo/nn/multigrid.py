"""Opt-in 2-level Multigrid and Foundation V2 physics-preconditioned graph neural optimizer."""
from dataclasses import dataclass
import math

import torch
from torch import nn

from ..energy.tet_hessian import solve_sym3x3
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
    """Fine MeshGraph augmented with deterministic MIS / stiffness-AMG coarsening, restriction, and prolongation."""

    coarse: MeshGraph | None = None
    fine_to_coarse: torch.Tensor | None = None
    restrict_members: torch.Tensor | None = None
    restrict_row_ptr: torch.Tensor | None = None

    @classmethod
    def build(
        cls,
        edges: torch.Tensor,
        vertices: int,
        *,
        coarse_levels: int = COARSEN_PASSES,
        coarsen_mode: str = "fixed",
        target_coarsen_ratio: float = 10.0,
        vertex_stiffness: torch.Tensor | None = None,
        amg_ratio_threshold: float = 10.0,
    ) -> "MultigridMeshGraph":
        base = MeshGraph.build(edges, vertices)
        if vertices <= 1:
            return cls(base.neighbors, base.row_ptr)

        sources, destinations = edges
        agg_src, agg_dst = sources, destinations
        if coarsen_mode == "stiffness_amg" and vertex_stiffness is not None:
            st = vertex_stiffness.detach().float().clamp_min(1e-12)
            s_u = st[sources]
            s_v = st[destinations]
            ratio = torch.maximum(s_u, s_v) / torch.minimum(s_u, s_v)
            strong = (sources != destinations) & (ratio <= float(amg_ratio_threshold))
            agg_src, agg_dst = sources[strong], destinations[strong]

        f2c, n_coarse, c_src, c_dst = _coarsen_once(agg_src, agg_dst, vertices)
        for _ in range(1, max(coarse_levels, 1)):
            if n_coarse <= 32:
                break
            if coarsen_mode in ("adaptive_ratio", "stiffness_amg") and (vertices / max(n_coarse, 1)) >= float(target_coarsen_ratio):
                break
            m2c, n_next, c_src, c_dst = _coarsen_once(c_src, c_dst, n_coarse)
            if n_next >= n_coarse:
                break
            if coarsen_mode in ("adaptive_ratio", "stiffness_amg") and n_next < 16:
                break
            f2c = m2c[f2c]
            n_coarse = n_next

        # Rebuild coarse connectivity from all fine edges so forces still propagate across stiff/soft interfaces.
        all_mask = sources != destinations
        if bool(all_mask.any()):
            ac_src = f2c[sources[all_mask]]
            ac_dst = f2c[destinations[all_mask]]
            ac_diff = ac_src != ac_dst
            if bool(ac_diff.any()):
                pairs = torch.unique(torch.stack((ac_src[ac_diff], ac_dst[ac_diff]), dim=1), dim=0)
                c_src, c_dst = pairs[:, 0], pairs[:, 1]
            else:
                c_src = ac_src[:0]
                c_dst = ac_dst[:0]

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


def _hessian_precond_channels(
    raw_gradient: torch.Tensor,
    hessian6: torch.Tensor,
    inertia_diag: torch.Tensor | None,
    pinned_mask: torch.Tensor,
    graph: MeshGraph,
    mode: str,
    *,
    lengths: torch.Tensor | None = None,
    node_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build 9 strictly scale-invariant physics preconditioning channels + Newton step and local step scale."""
    tiny = torch.finfo(raw_gradient.dtype).tiny
    xx, yy, zz = hessian6[:, 0], hessian6[:, 1], hessian6[:, 2]
    xy, xz, yz = hessian6[:, 3], hessian6[:, 4], hessian6[:, 5]
    h_trace = ((xx + yy + zz) / 3.0).clamp_min(1e-12)

    if mode == "diag3x3":
        p_newton = solve_sym3x3(hessian6, raw_gradient).masked_fill(pinned_mask, 0.0)
    elif mode == "scalar":
        p_newton = (raw_gradient / h_trace[:, None]).masked_fill(pinned_mask, 0.0)
    else:
        raise ValueError(f"Unknown hessian_features mode: {mode!r}")

    free_f = (~pinned_mask[:, 0]).to(raw_gradient.dtype)
    if lengths is not None and node_ids is not None:
        peak = torch.segment_reduce(p_newton.abs().amax(-1), "max", lengths=lengths, unsafe=True)
        scaled = p_newton / torch.where(peak > 0, peak, 1.0)[node_ids, None]
        cnt = (torch.segment_reduce(free_f, "sum", lengths=lengths, unsafe=True) * 3.0).clamp_min(1.0)
        ms = torch.segment_reduce(scaled.square().sum(-1), "sum", lengths=lengths, unsafe=True) / cnt
        p_rms = (peak * ms.clamp_min(tiny).sqrt()).clamp_min(tiny)[node_ids, None]
        log_h = torch.log(h_trace)
        h_cnt = torch.segment_reduce(free_f, "sum", lengths=lengths, unsafe=True).clamp_min(1.0)
        log_h_mean = (torch.segment_reduce(log_h * free_f, "sum", lengths=lengths, unsafe=True) / h_cnt)[node_ids]
    else:
        peak = p_newton.abs().amax().clamp_min(0.0)
        scaled = p_newton / (peak if float(peak) > 0.0 else 1.0)
        cnt = (free_f.sum() * 3.0).clamp_min(1.0)
        p_rms = (peak * (scaled.square().sum() / cnt).clamp_min(tiny).sqrt()).clamp_min(tiny).expand(len(raw_gradient), 1)
        log_h = torch.log(h_trace)
        log_h_mean = ((log_h * free_f).sum() / free_f.sum().clamp_min(1.0)).expand(len(raw_gradient))

    p_floor = (p_rms * 1e-6).clamp_min(tiny)
    p_sq = p_newton.square().mean(dim=-1, keepdim=True)
    p_local_rms = graph.neighbor_mean(p_sq).clamp_min(0.0).sqrt().clamp_min(p_floor)

    f_p_global = soft_clip(p_newton / p_rms)
    f_p_local = soft_clip(p_newton / p_local_rms)
    f_log_h = soft_clip((log_h - log_h_mean)[:, None]).masked_fill(pinned_mask, 0.0)

    if inertia_diag is not None:
        inert_ratio = (inertia_diag.clamp_min(1e-12) / h_trace).clamp_min(1e-12)
        f_inert = soft_clip(torch.log(inert_ratio)[:, None]).masked_fill(pinned_mask, 0.0)
    else:
        f_inert = torch.zeros((len(raw_gradient), 1), dtype=raw_gradient.dtype, device=raw_gradient.device)

    frob2 = xx * xx + yy * yy + zz * zz + 2.0 * (xy * xy + xz * xz + yz * yz)
    aniso = (frob2 / (3.0 * h_trace * h_trace).clamp_min(1e-24) - 1.0).clamp_min(0.0)
    f_aniso = soft_clip(torch.log(aniso + 1e-4)[:, None]).masked_fill(pinned_mask, 0.0)

    feats = torch.cat((f_p_global, f_p_local, f_log_h, f_inert, f_aniso), dim=-1)
    p_norm = p_newton.norm(dim=-1, keepdim=True)
    p_scale = graph.neighbor_mean(p_norm).clamp_min(p_rms * 1e-3).clamp_min(1e-12)
    return feats, p_newton, p_scale


def _assemble_features(
    raw_gradient: torch.Tensor,
    prev_gradient: torch.Tensor,
    prev_update: torch.Tensor,
    gradient_rms: torch.Tensor,
    update_scale: torch.Tensor,
    pinned_mask: torch.Tensor,
    latent: torch.Tensor | None,
    graph: MeshGraph,
    *,
    local_features: bool = True,
    hessian6: torch.Tensor | None = None,
    inertia_diag: torch.Tensor | None = None,
    hessian_features: str = "none",
    lengths: torch.Tensor | None = None,
    node_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Build per-vertex features: 9 base + optional 12 local + optional 9 Hessian + optional latent."""
    tiny = torch.finfo(raw_gradient.dtype).tiny
    g_rms = gradient_rms.clamp_min(tiny)
    u_mean = update_scale.mean(dim=-1, keepdim=True).clamp_min(tiny)

    g_rel = raw_gradient / g_rms
    # Clamp ratios so a sudden drop from non-zero gradient to exact 0 cannot overflow to inf -> NaN.
    pg_rel = (prev_gradient / g_rms).clamp(-_REL_CLAMP, _REL_CLAMP)
    u_rel = (prev_update / u_mean).clamp(-_REL_CLAMP, _REL_CLAMP)
    u_scaled = (prev_update / update_scale).clamp(-_REL_CLAMP, _REL_CLAMP)

    parts = [torch.cat((soft_clip(g_rel), soft_clip(pg_rel), soft_clip(u_scaled)), dim=-1)]

    if local_features:
        g_sq = g_rel.square().mean(dim=-1, keepdim=True)
        local_rms_rel = graph.neighbor_mean(g_sq).clamp_min(0.0).sqrt().clamp_min(1e-6)

        g_norm = _safe_vec_norm(g_rel)
        pg_norm = _safe_vec_norm(pg_rel)
        u_norm = _safe_vec_norm(u_rel)
        dg_norm = _safe_vec_norm(g_rel - pg_rel)

        parts.append(torch.cat((
            soft_clip(g_rel / local_rms_rel),
            soft_clip((pg_rel / local_rms_rel).clamp(-1e4, 1e4)),
            soft_clip(torch.log(local_rms_rel)).masked_fill(pinned_mask, 0.0),
            _safe_cosine(g_rel, pg_rel, g_norm, pg_norm),
            _safe_cosine(g_rel, u_rel, g_norm, u_norm),
            soft_clip(torch.log(dg_norm + 1e-6) - torch.log(g_norm + 1e-6)).masked_fill(pinned_mask, 0.0),
            soft_clip(torch.log(g_norm + 1e-6) - torch.log(pg_norm + 1e-6)).masked_fill(pinned_mask, 0.0),
            pinned_mask.to(raw_gradient.dtype),
        ), dim=-1))

    p_newton, p_scale = None, None
    if hessian_features != "none":
        if hessian6 is None:
            raise ValueError(f"hessian_features={hessian_features!r} requires hessian6")
        h_feats, p_newton, p_scale = _hessian_precond_channels(
            raw_gradient, hessian6, inertia_diag, pinned_mask, graph, hessian_features,
            lengths=lengths, node_ids=node_ids,
        )
        parts.append(h_feats)

    if latent is not None:
        parts.append(latent.masked_fill(pinned_mask, 0.0))

    return torch.cat(parts, dim=-1), p_newton, p_scale


def multigrid_node_features(
    *,
    gradient: torch.Tensor,
    history: History,
    pinned: torch.Tensor,
    graph: MeshGraph,
    local_features: bool = True,
    latent_dim: int = LATENT_DIM,
    hessian6: torch.Tensor | None = None,
    inertia_diag: torch.Tensor | None = None,
    hessian_features: str = "none",
    return_newton: bool = False,
):
    if gradient.shape[0] != 1:
        raise ValueError(f"multigrid_node_features requires batch size 1, got {gradient.shape[0]}")
    mask = pinned[None, :, None]
    raw_gradient = gradient.detach().masked_fill(mask, 0)
    gradient_rms = free_rms(raw_gradient, pinned)
    tiny = torch.finfo(history.last_update.dtype).tiny
    update_scale = history.log_scale.detach().exp().clamp_min(tiny)
    prev_g = history.last_gradient.detach().masked_fill(mask, 0)
    prev_u = history.last_update.detach().masked_fill(mask, 0)
    if latent_dim > 0:
        latent = (
            raw_gradient.new_zeros((raw_gradient.shape[1], latent_dim))
            if history.latent is None
            else history.latent[0]
        )
    else:
        latent = None
    features, p_newton, p_scale = _assemble_features(
        raw_gradient[0],
        prev_g[0],
        prev_u[0],
        gradient_rms[0],
        update_scale[0],
        pinned[:, None],
        latent,
        graph,
        local_features=local_features,
        hessian6=None if hessian6 is None else (hessian6[0] if hessian6.ndim == 3 else hessian6),
        inertia_diag=None if inertia_diag is None else (inertia_diag[0] if inertia_diag.ndim == 2 else inertia_diag),
        hessian_features=hessian_features,
    )
    if return_newton:
        return features[None], raw_gradient, p_newton, p_scale
    return features[None], raw_gradient


def packed_multigrid_node_features(
    *,
    gradient: torch.Tensor,
    history: History,
    pinned: torch.Tensor,
    lengths: torch.Tensor,
    node_ids: torch.Tensor,
    graph: MeshGraph,
    local_features: bool = True,
    latent_dim: int = LATENT_DIM,
    hessian6: torch.Tensor | None = None,
    inertia_diag: torch.Tensor | None = None,
    hessian_features: str = "none",
    return_newton: bool = False,
):
    mask = pinned[:, None]
    raw_gradient = gradient.detach().masked_fill(mask, 0)
    tiny = torch.finfo(raw_gradient.dtype).tiny
    gradient_rms = _packed_gradient_rms(raw_gradient, pinned, lengths, node_ids)
    update_scale = history.log_scale.detach().exp().clamp_min(tiny).squeeze(1)[node_ids]
    prev_g = history.last_gradient.detach().masked_fill(mask, 0)
    prev_u = history.last_update.detach().masked_fill(mask, 0)
    if latent_dim > 0:
        latent = raw_gradient.new_zeros((raw_gradient.shape[0], latent_dim)) if history.latent is None else history.latent
    else:
        latent = None
    features, p_newton, p_scale = _assemble_features(
        raw_gradient,
        prev_g,
        prev_u,
        gradient_rms,
        update_scale,
        mask,
        latent,
        graph,
        local_features=local_features,
        hessian6=hessian6,
        inertia_diag=inertia_diag,
        hessian_features=hessian_features,
        lengths=lengths,
        node_ids=node_ids,
    )
    if return_newton:
        return features, raw_gradient, p_newton, p_scale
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
    """Opt-in 2-level Multigrid / Foundation V2 graph neural optimizer (NetworkConfig.multigrid=True)."""

    multigrid: bool = True

    def __init__(
        self,
        width: int = 96,
        depth: int = 1,
        initial_scale: float = 1e-4,
        *,
        coarse_depth: int = COARSE_DEPTH,
        coarse_levels: int = COARSEN_PASSES,
        post_smooth: bool = True,
        per_vertex_scale: bool = True,
        local_features: bool = True,
        latent_dim: int = LATENT_DIM,
        max_log_scale: float | None = MAX_LOG_SCALE,
        hessian_features: str = "none",
        step_anchor: str = "none",
        coarsen_mode: str = "fixed",
        target_coarsen_ratio: float = 10.0,
        amg_ratio_threshold: float = 10.0,
        offset_min: float = -5.0,
        offset_max: float = 1.0,
        coarse_skip: bool = False,
    ):
        super().__init__()
        self.width = width
        self.depth = depth
        self.initial_scale = initial_scale
        self.coarse_depth = int(coarse_depth)
        self.coarse_levels = int(coarse_levels)
        self.post_smooth = bool(post_smooth)
        self.per_vertex_scale = bool(per_vertex_scale)
        self.local_features = bool(local_features)
        self.latent_dim = int(latent_dim)
        self.max_log_scale = max_log_scale
        self.hessian_features = hessian_features
        self.step_anchor = step_anchor
        self.coarsen_mode = coarsen_mode
        self.target_coarsen_ratio = float(target_coarsen_ratio)
        self.amg_ratio_threshold = float(amg_ratio_threshold)
        self.offset_min = float(offset_min)
        self.offset_max = float(offset_max)
        self.coarse_skip = bool(coarse_skip)

        in_dim = (21 if self.local_features else 9) + (9 if self.hessian_features != "none" else 0) + self.latent_dim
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
        self.post_block = MeanGraphBlock(width, mlp_ratio=2) if self.post_smooth else None
        if self.coarse_skip:
            # Piecewise-constant AMG coarse rigid-body displacement head (zero strain inside stiff aggregates).
            self.coarse_update_head = nn.Linear(width, 3)
            nn.init.zeros_(self.coarse_update_head.weight)
            nn.init.zeros_(self.coarse_update_head.bias)
        else:
            self.coarse_update_head = None

        self.output_norm = nn.LayerNorm(width)
        dir_out = (6 if self.per_vertex_scale else 3) + (1 if self.step_anchor == "newton_hybrid" else 0)
        self.direction_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, dir_out))
        self.scale_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3))
        nn.init.zeros_(self.direction_head[-1].weight)
        nn.init.zeros_(self.direction_head[-1].bias)
        if self.per_vertex_scale:
            # Bounded asymmetric offset mid + half * tanh(z / half) in (offset_min, offset_max); init z so offset = 0.0.
            mid = 0.5 * (self.offset_min + self.offset_max)
            half = 0.5 * (self.offset_max - self.offset_min)
            with torch.no_grad():
                z0 = half * math.atanh(max(-0.999, min(0.999, -mid / max(half, 1e-6))))
                self.direction_head[-1].bias[3:6].fill_(z0)
        if self.step_anchor == "newton_hybrid":
            with torch.no_grad():
                self.direction_head[-1].bias[-1].fill_(-1.9459)
        nn.init.zeros_(self.scale_head[-1].weight)
        nn.init.constant_(self.scale_head[-1].bias, math.log(3.0))

        if self.latent_dim > 0:
            self.latent_head = nn.Linear(width, 2 * self.latent_dim)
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
        self, normalized: torch.Tensor, previous_latent: torch.Tensor | None, pinned: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        if self.latent_head is None:
            return None
        gate_logit, candidate = self.latent_head(normalized).chunk(2, dim=-1)
        gate = torch.sigmoid(gate_logit - 1.0)
        cand = torch.tanh(candidate)
        next_latent = gate * cand if previous_latent is None else (1.0 - gate) * previous_latent.to(gate.dtype) + gate * cand
        if pinned is not None:
            next_latent = next_latent.masked_fill(pinned[..., None], 0.0)
        return next_latent

    def _head_outputs(
        self, normalized: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        out = self.direction_head(normalized)
        direction = torch.tanh(out[..., :3])
        if self.per_vertex_scale:
            mid = 0.5 * (self.offset_min + self.offset_max)
            half = 0.5 * (self.offset_max - self.offset_min)
            local_offset = mid + half * torch.tanh(out[..., 3:6] / half)
        else:
            local_offset = None
        jacobi_w = 2.0 * torch.sigmoid(out[..., -1:]) if self.step_anchor == "newton_hybrid" else None
        return direction, local_offset, jacobi_w

    def _encode_hidden_with_coarse(
        self, features: torch.Tensor, graph: MeshGraph,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        dtype = self.input_encoder[0].weight.dtype
        hidden = self.input_encoder(features.to(dtype))
        for block in self.blocks:
            hidden = block(hidden, graph)
        coarse_dir = None
        if getattr(graph, "coarse", None) is not None:
            coarse = self.restrict_proj(graph.restrict(self.restrict_norm(hidden)))
            for _ in range(self.coarse_depth):
                coarse = self.coarse_block(coarse, graph.coarse)
            coarse_normed = self.coarse_out_norm(coarse)
            if self.coarse_update_head is not None:
                # Piecewise-constant prolongation: zero spurious strain inside stiff AMG aggregates.
                coarse_dir = graph.prolongate(torch.tanh(self.coarse_update_head(coarse_normed)))
            prolongated = graph.neighbor_mean(graph.prolongate(coarse_normed))
            hidden = hidden + self.prolong_proj(prolongated)
            if self.post_block is not None:
                hidden = self.post_block(hidden, graph)
        return self.output_norm(hidden), coarse_dir

    def _encode_hidden(self, features: torch.Tensor, graph: MeshGraph) -> torch.Tensor:
        return self._encode_hidden_with_coarse(features, graph)[0]

    def encode(self, features: torch.Tensor, graph: MeshGraph) -> tuple[torch.Tensor, torch.Tensor]:
        normalized = self._encode_hidden(features, graph)
        return normalized, self._head_outputs(normalized)[0]

    def forward(
        self,
        *,
        gradient: torch.Tensor,
        history: History,
        pinned: torch.Tensor,
        graph: MeshGraph,
        hessian6: torch.Tensor | None = None,
        inertia_diag: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, History]:
        batch, vertices, _ = gradient.shape
        features, raw_gradient, p_newton, p_scale = multigrid_node_features(
            gradient=gradient,
            history=history,
            pinned=pinned,
            graph=graph,
            local_features=self.local_features,
            latent_dim=self.latent_dim,
            hessian6=hessian6,
            inertia_diag=inertia_diag,
            hessian_features=self.hessian_features,
            return_newton=True,
        )
        normalized, coarse_dir = self._encode_hidden_with_coarse(features.flatten(0, 1), graph)
        direction, local_offset, jacobi_w = self._head_outputs(normalized)
        hidden = normalized.reshape(batch, vertices, *normalized.shape[1:])
        direction = NormalizeBackward.apply(direction.reshape(batch, vertices, 3))
        delta_global = NormalizeBackward.apply(self.scale_controller(hidden.mean(dim=1, keepdim=True)))
        log_scale = self._clamp_scale(history.log_scale + delta_global.to(history.log_scale.dtype))
        if local_offset is not None:
            local_offset = NormalizeBackward.apply(local_offset.reshape(batch, vertices, 3))
            effective_log_scale = self._clamp_scale(log_scale + local_offset.to(log_scale.dtype))
            multigrid_step = effective_log_scale.exp() * direction
        else:
            multigrid_step = log_scale.exp() * direction
        if self.step_anchor in ("newton_scale", "newton_hybrid") and p_scale is not None:
            multigrid_step = multigrid_step * p_scale[None]
        if coarse_dir is not None:
            c_dir = NormalizeBackward.apply(coarse_dir.reshape(batch, vertices, 3))
            multigrid_step = multigrid_step + log_scale.exp() * c_dir
        if self.step_anchor == "newton_hybrid" and jacobi_w is not None and p_newton is not None:
            jw = NormalizeBackward.apply(jacobi_w.reshape(batch, vertices, 1))
            update = -jw * p_newton[None] + multigrid_step
        else:
            update = multigrid_step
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
        p_newton: torch.Tensor | None = None,
        p_scale: torch.Tensor | None = None,
    ):
        hidden, coarse_dir = self._encode_hidden_with_coarse(features, graph)
        direction, raw_local, raw_jw = self._head_outputs(hidden)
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
            effective_log_scale = self._clamp_scale(log_scale.squeeze(1)[node_ids] + local_offset.to(log_scale.dtype))
            multigrid_step = effective_log_scale.exp() * direction
        else:
            multigrid_step = log_scale.exp().squeeze(1)[node_ids] * direction
        if self.step_anchor in ("newton_scale", "newton_hybrid") and p_scale is not None:
            multigrid_step = multigrid_step * p_scale
        if coarse_dir is not None:
            if grad_scale is not None:
                coarse_dir = ScaleBackward.apply(coarse_dir, grad_scale)
            c_dir = NormalizePackedBackward.apply(coarse_dir, lengths, node_ids)
            multigrid_step = multigrid_step + log_scale.exp().squeeze(1)[node_ids] * c_dir
        if self.step_anchor == "newton_hybrid" and raw_jw is not None and p_newton is not None:
            if grad_scale is not None:
                raw_jw = ScaleBackward.apply(raw_jw, grad_scale)
            jw = NormalizePackedBackward.apply(raw_jw, lengths, node_ids)
            update = -jw * p_newton + multigrid_step
        else:
            update = multigrid_step
        next_latent = self._update_latent(hidden, previous_latent, pinned)
        return update, log_scale, next_latent

    def build_graph(
        self, edges: torch.Tensor, vertices: int, *, vertex_stiffness: torch.Tensor | None = None,
    ) -> MultigridMeshGraph:
        return MultigridMeshGraph.build(
            edges,
            vertices,
            coarse_levels=self.coarse_levels,
            coarsen_mode=self.coarsen_mode,
            target_coarsen_ratio=self.target_coarsen_ratio,
            vertex_stiffness=vertex_stiffness,
            amg_ratio_threshold=self.amg_ratio_threshold,
        )

    def initial_history(self, positions: torch.Tensor) -> History:
        return History.zeros(positions, self.initial_scale, latent_dim=self.latent_dim)

    def scale_controller(self, features: torch.Tensor) -> torch.Tensor:
        return 2.0 * torch.tanh(self.scale_head(features) / 2.0) - 1.0
