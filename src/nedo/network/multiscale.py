"""Topology-only multiscale learned optimizer with original-NeDO backbone compatibility.

Provides :class:`MultiScaleOptimizer`, extending the original NeDO local graph optimizer
backbone (``input_encoder``, ``blocks``, ``output_norm``, ``direction_head``, ``scale_head``)
with optional topology-only coarse residual branches (2 or 3 scales) and per-state gating.

Key design invariants:
- Original ``checkpoint["network"]`` weights load strictly via :meth:`MultiScaleOptimizer.load_backbone`,
  leaving only newly added coarse/gate parameters untouched.
- Coarse hierarchies are derived strictly from mesh topology via
  :class:`nedo.numerics.coarsening.MultigridMeshGraph` (never stiffness/numeric AMG or V-cycle solves)
  and cached per graph topology with weakref eviction.
- Coarse branch output projections are zero-initialized so step-0 warm-start reproduces the
  original local policy on free vertices while preserving nonzero trainable gradients.
- All internal math runs in FP32 with strict per-batch-element isolation (zero cross-batch leakage)
  and exact zero-masking of ``dx`` on pinned vertices.
"""

from __future__ import annotations

import math
import threading
import weakref
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from ..numerics.coarsening import COARSEN_PASSES, MeshGraph, MultigridMeshGraph

MIN_LOG_SCALE = -20.0
EARLY_LEVEL2_ITERS = 5
VALID_LEVELS = (1, 2, 3)
VALID_FUSIONS = ("always", "early", "gated", "early_all", "early_fine", "early_direction", "early_scale", "early_scale_fine")
_HIERARCHY_CACHE_MAXSIZE = 128


def soft_clip(value: torch.Tensor) -> torch.Tensor:
    """Smoothly bound feature values to ``(-10, 10)`` via ``10 * tanh(x / 10)``."""
    return 10.0 * torch.tanh(value / 10.0)


def _free_rms(value: torch.Tensor, pinned: torch.Tensor) -> torch.Tensor:
    """Overflow-safe per-batch RMS over free-vertex channels.

    Args:
        value: ``[B, N, 3]`` tensor already masked to zero on pinned vertices.
        pinned: ``[B, N]`` boolean tensor (``True`` = pinned).

    Returns:
        ``[B, 1, 1]`` strictly positive RMS tensor matching ``value.dtype``.
    """
    peak = value.abs().amax(dim=(1, 2), keepdim=True)
    scaled = value / torch.where(peak > 0, peak, torch.ones_like(peak))
    free_verts = (~pinned).to(dtype=value.dtype).sum(dim=1, keepdim=True).unsqueeze(-1)
    count = (free_verts * float(value.shape[-1])).clamp_min(1.0)
    mean_square = scaled.square().sum(dim=(1, 2), keepdim=True) / count
    tiny = torch.finfo(value.dtype).tiny
    return (peak * mean_square.clamp_min(tiny).sqrt()).clamp_min(tiny)


class _NormalizeBackward(torch.autograd.Function):
    """Identity in forward; per-batch L2 gradient normalization in backward."""

    @staticmethod
    def forward(ctx: Any, value: torch.Tensor) -> torch.Tensor:
        return value

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor) -> tuple[torch.Tensor]:
        gradient = grad_outputs[0]
        dims = tuple(range(1, gradient.ndim))
        peak = gradient.abs().amax(dim=dims, keepdim=True)
        scaled = gradient / torch.where(peak > 0, peak, torch.ones_like(peak))
        norm = scaled.square().sum(dim=dims, keepdim=True).sqrt()
        return (scaled / torch.where(norm > 0, norm, torch.ones_like(norm)),)


def _normalize_backward(value: torch.Tensor) -> torch.Tensor:
    out = _NormalizeBackward.apply(value)
    assert isinstance(out, torch.Tensor)
    return out


def _neighbor_mean_batched(graph: MeshGraph, values: torch.Tensor) -> torch.Tensor:
    """Apply ``MeshGraph.neighbor_mean`` over ``[B, N, C]`` without cross-batch mixing."""
    if values.shape[1] == 0:
        return values
    transposed = values.transpose(0, 1).contiguous()
    mean = graph.neighbor_mean(transposed)
    return mean.transpose(0, 1).contiguous()


@dataclass(frozen=True)
class CoarseTransfer:
    """Topology-only restriction/prolongation pair and coarse adjacency graph."""

    coarse_graph: MeshGraph
    fine_to_coarse: torch.Tensor
    restrict_members: torch.Tensor
    restrict_row_ptr: torch.Tensor
    num_coarse: int

    def restrict_batched(self, values: torch.Tensor) -> torch.Tensor:
        """Mean-pool ``[B, N_in, C]`` onto ``[B, N_out, C]`` with zero cross-batch mixing."""
        batch, n_in, channels = values.shape
        if n_in == 0 or self.num_coarse == 0:
            return values.new_zeros((batch, self.num_coarse, channels))
        transposed = values.transpose(0, 1).contiguous()
        mean = F.embedding_bag(
            self.restrict_members,
            transposed.reshape(n_in, batch * channels).float(),
            self.restrict_row_ptr,
            mode="mean",
            include_last_offset=True,
        )
        return mean.to(values.dtype).reshape(self.num_coarse, batch, channels).transpose(0, 1).contiguous()

    def prolongate_batched(self, coarse_values: torch.Tensor) -> torch.Tensor:
        """Piecewise-constant prolongation ``[B, N_out, C] -> [B, N_in, C]``."""
        if self.fine_to_coarse.numel() == 0:
            return coarse_values.new_zeros((coarse_values.shape[0], 0, coarse_values.shape[2]))
        return coarse_values[:, self.fine_to_coarse, :]


@dataclass(frozen=True)
class TopologyHierarchy:
    """Cached topology-only coarse levels derived from a fine :class:`MeshGraph`."""

    num_vertices: int
    level1: CoarseTransfer | None = None
    level2: CoarseTransfer | None = None
    fine_to_level2: CoarseTransfer | None = None


@dataclass
class _HierarchyCacheEntry:
    neighbors_ref: weakref.ReferenceType[torch.Tensor]
    row_ptr_ref: weakref.ReferenceType[torch.Tensor]
    neighbors_version: int
    row_ptr_version: int
    device: torch.device
    hierarchy: TopologyHierarchy


_HIERARCHY_CACHE: OrderedDict[tuple[int, int, int], _HierarchyCacheEntry] = OrderedDict()
_HIERARCHY_CACHE_LOCK = threading.Lock()


def clear_hierarchy_cache() -> None:
    """Clear the cached topology-only multiscale hierarchies."""
    with _HIERARCHY_CACHE_LOCK:
        _HIERARCHY_CACHE.clear()


def _extract_symmetric_edges(graph: MeshGraph) -> tuple[torch.Tensor, int]:
    """Extract symmetrized non-self edge list ``[2, E]`` and vertex count from a CSR ``MeshGraph``."""
    num_vertices = max(int(graph.row_ptr.numel()) - 1, 0)
    device = graph.row_ptr.device
    if num_vertices == 0 or graph.neighbors.numel() == 0:
        return torch.empty((2, 0), dtype=torch.int64, device=device), num_vertices

    counts = (graph.row_ptr[1:] - graph.row_ptr[:-1]).to(dtype=torch.int64)
    dst = torch.repeat_interleave(torch.arange(num_vertices, device=device, dtype=torch.int64), counts)
    src = graph.neighbors.to(device=device, dtype=torch.int64)
    non_self = src != dst
    if not bool(non_self.any()):
        return torch.empty((2, 0), dtype=torch.int64, device=device), num_vertices

    src_ns = src[non_self]
    dst_ns = dst[non_self]
    edges = torch.stack((torch.cat((src_ns, dst_ns), dim=0), torch.cat((dst_ns, src_ns), dim=0)), dim=0)
    return edges, num_vertices


def _identity_transfer(num_vertices: int, device: torch.device) -> CoarseTransfer:
    """Degenerate 1-to-1 transfer for tiny graphs (``N == 1``)."""
    idx = torch.arange(num_vertices, device=device, dtype=torch.int64)
    loops = idx.expand(2, -1)
    coarse_graph = MeshGraph.build(loops, num_vertices)
    row_ptr = torch.arange(num_vertices + 1, device=device, dtype=torch.int64)
    return CoarseTransfer(
        coarse_graph=coarse_graph,
        fine_to_coarse=idx,
        restrict_members=idx,
        restrict_row_ptr=row_ptr,
        num_coarse=num_vertices,
    )


def _coarsen_graph_topology(graph: MeshGraph) -> CoarseTransfer:
    """Build one topology-only coarse level from ``graph`` via existing MIS-1 coarsening."""
    num_vertices = max(int(graph.row_ptr.numel()) - 1, 0)
    device = graph.row_ptr.device
    if num_vertices == 0:
        empty = torch.empty(0, dtype=torch.int64, device=device)
        zero_ptr = torch.zeros(1, dtype=torch.int64, device=device)
        return CoarseTransfer(
            coarse_graph=MeshGraph(empty, zero_ptr),
            fine_to_coarse=empty,
            restrict_members=empty,
            restrict_row_ptr=zero_ptr,
            num_coarse=0,
        )
    if num_vertices == 1:
        return _identity_transfer(1, device)

    # Reuse an existing topology-only MultigridMeshGraph level when it was not stiffness-coarsened.
    if (
        isinstance(graph, MultigridMeshGraph)
        and graph.vertex_stiffness is None
        and graph.coarse is not None
        and graph.fine_to_coarse is not None
        and graph.restrict_members is not None
        and graph.restrict_row_ptr is not None
    ):
        num_coarse = max(int(graph.coarse.row_ptr.numel()) - 1, 0)
        return CoarseTransfer(
            coarse_graph=graph.coarse,
            fine_to_coarse=graph.fine_to_coarse.to(device=device, dtype=torch.int64),
            restrict_members=graph.restrict_members.to(device=device, dtype=torch.int64),
            restrict_row_ptr=graph.restrict_row_ptr.to(device=device, dtype=torch.int64),
            num_coarse=num_coarse,
        )

    edges, _ = _extract_symmetric_edges(graph)
    mg = MultigridMeshGraph.build(
        edges,
        num_vertices,
        coarse_levels=COARSEN_PASSES,
        coarsen_mode="fixed",
        vertex_stiffness=None,
    )
    if (
        mg.coarse is None
        or mg.fine_to_coarse is None
        or mg.restrict_members is None
        or mg.restrict_row_ptr is None
    ):
        return _identity_transfer(num_vertices, device)

    num_coarse = max(int(mg.coarse.row_ptr.numel()) - 1, 0)
    return CoarseTransfer(
        coarse_graph=mg.coarse,
        fine_to_coarse=mg.fine_to_coarse.to(device=device, dtype=torch.int64),
        restrict_members=mg.restrict_members.to(device=device, dtype=torch.int64),
        restrict_row_ptr=mg.restrict_row_ptr.to(device=device, dtype=torch.int64),
        num_coarse=num_coarse,
    )


def _compose_transfers(level1: CoarseTransfer, level2: CoarseTransfer) -> CoarseTransfer:
    """Compose ``fine -> C1`` and ``C1 -> C2`` into a direct ``fine -> C2`` transfer."""
    if level1.fine_to_coarse.numel() == 0 or level2.num_coarse == 0:
        device = level1.fine_to_coarse.device
        empty = torch.empty(0, dtype=torch.int64, device=device)
        zero_ptr = torch.zeros(level2.num_coarse + 1, dtype=torch.int64, device=device)
        return CoarseTransfer(
            coarse_graph=level2.coarse_graph,
            fine_to_coarse=empty,
            restrict_members=empty,
            restrict_row_ptr=zero_ptr,
            num_coarse=level2.num_coarse,
        )
    f2c2 = level2.fine_to_coarse[level1.fine_to_coarse]
    restrict_members = f2c2.argsort(stable=True)
    counts = torch.bincount(f2c2, minlength=level2.num_coarse)
    restrict_row_ptr = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
    return CoarseTransfer(
        coarse_graph=level2.coarse_graph,
        fine_to_coarse=f2c2,
        restrict_members=restrict_members,
        restrict_row_ptr=restrict_row_ptr,
        num_coarse=level2.num_coarse,
    )


def get_topology_hierarchy(graph: MeshGraph, levels: int) -> TopologyHierarchy:
    """Build or retrieve a cached topology-only hierarchy for ``graph`` and ``levels``."""
    num_vertices = max(int(graph.row_ptr.numel()) - 1, 0)
    if levels <= 1 or num_vertices == 0:
        return TopologyHierarchy(num_vertices=num_vertices)

    nbr = graph.neighbors
    ptr = graph.row_ptr
    key = (id(nbr), id(ptr), int(levels))
    # Inference tensors have no mutation counter. They cannot safely key the cache.
    cacheable = not (torch.is_inference(nbr) or torch.is_inference(ptr))
    nbr_ver = int(nbr._version) if cacheable else -1
    ptr_ver = int(ptr._version) if cacheable else -1
    device = ptr.device

    with _HIERARCHY_CACHE_LOCK:
        entry = _HIERARCHY_CACHE.get(key)
        if (
            entry is not None
            and entry.neighbors_ref() is nbr
            and entry.row_ptr_ref() is ptr
            and entry.neighbors_version == nbr_ver
            and entry.row_ptr_version == ptr_ver
            and entry.device == device
        ):
            _HIERARCHY_CACHE.move_to_end(key)
            return entry.hierarchy

    # Normal graphs may be reused for training after an inference-only warmup.
    with torch.inference_mode(False), torch.no_grad():
        level1 = _coarsen_graph_topology(graph)
        level2: CoarseTransfer | None = None
        fine_to_level2: CoarseTransfer | None = None
        if levels >= 3:
            level2 = _coarsen_graph_topology(level1.coarse_graph)
            fine_to_level2 = _compose_transfers(level1, level2)
        hierarchy = TopologyHierarchy(
            num_vertices=num_vertices,
            level1=level1,
            level2=level2,
            fine_to_level2=fine_to_level2,
        )

    if not cacheable:
        return hierarchy

    def _evict(_ref: weakref.ReferenceType[torch.Tensor], cache_key: tuple[int, int, int] = key) -> None:
        with _HIERARCHY_CACHE_LOCK:
            _HIERARCHY_CACHE.pop(cache_key, None)

    new_entry = _HierarchyCacheEntry(
        neighbors_ref=weakref.ref(nbr, _evict),
        row_ptr_ref=weakref.ref(ptr, _evict),
        neighbors_version=nbr_ver,
        row_ptr_version=ptr_ver,
        device=device,
        hierarchy=hierarchy,
    )
    with _HIERARCHY_CACHE_LOCK:
        _HIERARCHY_CACHE[key] = new_entry
        _HIERARCHY_CACHE.move_to_end(key)
        while len(_HIERARCHY_CACHE) > _HIERARCHY_CACHE_MAXSIZE:
            _HIERARCHY_CACHE.popitem(last=False)
    return hierarchy


class MultiScaleGraphBlock(nn.Module):
    """Original Pre-LN mean-aggregation graph block with optional zero-init coarse residual branches."""

    def __init__(self, width: int, levels: int = 1) -> None:
        super().__init__()
        self.width = int(width)
        self.levels = int(levels)

        # Original NeDO backbone submodules (exact original parameter names).
        self.norm1 = nn.LayerNorm(self.width)
        self.projection = nn.Linear(self.width, self.width)
        self.norm2 = nn.LayerNorm(self.width)
        self.mlp = nn.Sequential(
            nn.Linear(self.width, 4 * self.width),
            nn.GELU(),
            nn.Linear(4 * self.width, self.width),
        )

        # Optional topology-only coarse residual branches (parallel additive so both levels
        # get direct step-0 gradients even when both output projections are zero-initialized).
        self.c1_proj1: nn.Linear | None
        self.c1_proj2: nn.Linear | None
        if self.levels >= 2:
            self.c1_proj1 = nn.Linear(self.width, self.width)
            self.c1_proj2 = nn.Linear(self.width, self.width)
            nn.init.zeros_(self.c1_proj2.weight)
            nn.init.zeros_(self.c1_proj2.bias)
        else:
            self.c1_proj1 = None
            self.c1_proj2 = None

        self.c2_proj1: nn.Linear | None
        self.c2_proj2: nn.Linear | None
        if self.levels >= 3:
            self.c2_proj1 = nn.Linear(self.width, self.width)
            self.c2_proj2 = nn.Linear(self.width, self.width)
            nn.init.zeros_(self.c2_proj2.weight)
            nn.init.zeros_(self.c2_proj2.bias)
        else:
            self.c2_proj1 = None
            self.c2_proj2 = None

    def forward(
        self,
        x: torch.Tensor,
        graph: MeshGraph,
        hierarchy: TopologyHierarchy | None = None,
        *,
        gate1: torch.Tensor | None = None,
        gate2: torch.Tensor | None = None,
        use_level2: bool = True,
        fine_control: bool = False,
    ) -> torch.Tensor:
        v = self.norm1(x)
        fine_mean = _neighbor_mean_batched(graph, v)
        delta = self.projection(fine_mean)
        if fine_control:
            # Same projections, parameters and hop count as both coarse branches.
            for first, second in ((self.c1_proj1, self.c1_proj2), (self.c2_proj1, self.c2_proj2)):
                if first is not None and second is not None:
                    delta = delta + second(_neighbor_mean_batched(graph, F.silu(first(fine_mean))))

        if (
            self.c1_proj1 is not None
            and self.c1_proj2 is not None
            and hierarchy is not None
            and hierarchy.level1 is not None
        ):
            l1 = hierarchy.level1
            c1_in = l1.restrict_batched(v)
            c1_h = F.silu(self.c1_proj1(_neighbor_mean_batched(l1.coarse_graph, c1_in)))
            c1_out = self.c1_proj2(_neighbor_mean_batched(l1.coarse_graph, c1_h))
            delta_1 = l1.prolongate_batched(c1_out)
            if gate1 is not None:
                delta_1 = gate1 * delta_1
            delta = delta + delta_1

        if (
            use_level2
            and self.c2_proj1 is not None
            and self.c2_proj2 is not None
            and hierarchy is not None
            and hierarchy.fine_to_level2 is not None
        ):
            l2 = hierarchy.fine_to_level2
            c2_in = l2.restrict_batched(v)
            c2_h = F.silu(self.c2_proj1(_neighbor_mean_batched(l2.coarse_graph, c2_in)))
            c2_out = self.c2_proj2(_neighbor_mean_batched(l2.coarse_graph, c2_h))
            delta_2 = l2.prolongate_batched(c2_out)
            if gate2 is not None:
                delta_2 = gate2 * delta_2
            delta = delta + delta_2

        x = x + delta
        return x + self.mlp(self.norm2(x))


def _safe_l2_norm(values: torch.Tensor, dim: int | tuple[int, ...]) -> torch.Tensor:
    """Exact L2 norm with finite zero-gradient behavior at zero inputs."""
    sq = values.square().sum(dim=dim)
    nonzero = sq > 0
    safe_sq = torch.where(nonzero, sq, torch.ones_like(sq))
    return torch.where(nonzero, safe_sq.sqrt(), torch.zeros_like(sq))


def _cluster_coherence(values: torch.Tensor, transfer: CoarseTransfer) -> torch.Tensor:
    """Compute per-batch intra-cluster directional coherence ``||P R v||^2 / ||v||^2`` in ``[0, 1]``."""
    energy = values.square().sum(dim=(1, 2))
    coarse_proj = transfer.prolongate_batched(transfer.restrict_batched(values))
    coarse_energy = coarse_proj.square().sum(dim=(1, 2))
    has_energy = energy > 0
    safe_energy = torch.where(has_energy, energy, torch.ones_like(energy))
    ratio = coarse_energy / safe_energy
    return torch.where(has_energy, ratio.clamp(0.0, 1.0), torch.zeros_like(energy))


class MultiScaleOptimizer(nn.Module):
    """Direct learned optimizer with original NeDO backbone and topology-only multiscale branches.

    Args:
        width: Hidden feature width (default ``96`` for original NeDO compatibility).
        levels: Number of scales (``1`` = local only, ``2`` = fine + coarse, ``3`` = fine + coarse + super-coarse).
        fusion: Coarse fusion policy:
            - ``"always"``: all configured coarse levels active on every iteration.
            - ``"early"``: disables only the coarsest (level-2) branch of a 3-level model after the first
              5 iterations (active for ``iteration < 5``, disabled for ``iteration >= 5``).
            - ``"early_all"``: disable both residual branches after the first five proposals.
            - ``"early_direction"``, ``"early_scale"``: isolate the coarse residual to one readout.
            - ``"early_fine"``: same schedule and weights, but both branches use fine neighbors.
            - ``"gated"``: per-state sigmoid gates predicted from normalized gradient, gradient change,
              actual displacement, and intra-cluster coherence (zero scene/material IDs).
        depth: Number of message-passing blocks (default ``1``).
        initial_scale: Initial step scale metadata attribute (default ``1e-4``).
    """

    def __init__(
        self,
        width: int = 96,
        levels: int = 1,
        fusion: str = "always",
        depth: int = 1,
        initial_scale: float = 1e-4,
    ) -> None:
        super().__init__()
        if width <= 0:
            raise ValueError(f"width must be positive, got {width}")
        if levels not in VALID_LEVELS:
            raise ValueError(f"levels must be one of {VALID_LEVELS}, got {levels}")
        if fusion not in VALID_FUSIONS:
            raise ValueError(f"fusion must be one of {VALID_FUSIONS}, got {fusion!r}")
        if depth <= 0:
            raise ValueError(f"depth must be positive, got {depth}")
        if initial_scale <= 0.0:
            raise ValueError(f"initial_scale must be positive, got {initial_scale}")

        self.width = int(width)
        self.levels = int(levels)
        self.fusion = str(fusion)
        self.depth = int(depth)
        self.initial_scale = float(initial_scale)

        # Original NeDO backbone modules (exact state_dict key compatibility).
        self.input_encoder = nn.Sequential(
            nn.Linear(9, self.width),
            nn.SiLU(),
            nn.Linear(self.width, self.width),
        )
        self.blocks = nn.ModuleList(MultiScaleGraphBlock(self.width, levels=self.levels) for _ in range(self.depth))
        self.output_norm = nn.LayerNorm(self.width)
        dir_out = nn.Linear(self.width, 3)
        scale_out = nn.Linear(self.width, 3)
        nn.init.zeros_(dir_out.weight)
        nn.init.zeros_(dir_out.bias)
        nn.init.zeros_(scale_out.weight)
        nn.init.constant_(scale_out.bias, math.log(3.0))
        self.direction_head = nn.Sequential(
            nn.Linear(self.width, self.width),
            nn.SiLU(),
            dir_out,
        )
        self.scale_head = nn.Sequential(
            nn.Linear(self.width, self.width),
            nn.SiLU(),
            scale_out,
        )

        # Per-state learned gate over coarse residual branches (only when levels >= 2 and fusion == "gated").
        self.gate_net: nn.Sequential | None
        if self.fusion == "gated" and self.levels >= 2:
            num_coarse = self.levels - 1
            gate_in_dim = 8 + 2 * num_coarse
            gate_hidden = min(32, max(16, self.width // 3))
            gate_out = nn.Linear(gate_hidden, self.depth * num_coarse)
            # Small random weights + zero bias keep initial gates strictly positive (~0.5),
            # preventing zero-gradient saddle points with zero-init coarse output projections
            # while enabling immediate state-sensitive gradients once coarse outputs move.
            nn.init.normal_(gate_out.weight, mean=0.0, std=0.05)
            nn.init.zeros_(gate_out.bias)
            self.gate_net = nn.Sequential(
                nn.Linear(gate_in_dim, gate_hidden),
                nn.SiLU(),
                gate_out,
            )
        else:
            self.gate_net = None

    def backbone_keys(self) -> set[str]:
        """Return the exact set of original NeDO backbone state_dict keys."""
        keys: set[str] = {
            "input_encoder.0.weight",
            "input_encoder.0.bias",
            "input_encoder.2.weight",
            "input_encoder.2.bias",
            "output_norm.weight",
            "output_norm.bias",
            "direction_head.0.weight",
            "direction_head.0.bias",
            "direction_head.2.weight",
            "direction_head.2.bias",
            "scale_head.0.weight",
            "scale_head.0.bias",
            "scale_head.2.weight",
            "scale_head.2.bias",
        }
        for idx in range(self.depth):
            prefix = f"blocks.{idx}"
            keys.update(
                {
                    f"{prefix}.norm1.weight",
                    f"{prefix}.norm1.bias",
                    f"{prefix}.projection.weight",
                    f"{prefix}.projection.bias",
                    f"{prefix}.norm2.weight",
                    f"{prefix}.norm2.bias",
                    f"{prefix}.mlp.0.weight",
                    f"{prefix}.mlp.0.bias",
                    f"{prefix}.mlp.2.weight",
                    f"{prefix}.mlp.2.bias",
                }
            )
        return keys

    def load_widened_backbone(self, state_dict: Mapping[str, torch.Tensor]) -> None:
        """Replicate every hidden channel uniformly, preserving the original local map.

        Layer norm sees the same moments. Each outgoing weight is shared equally
        over input copies. Independently initialized residual branches break
        channel symmetry during adaptation. Only integer widening is exact.
        """
        source = state_dict["input_encoder.0.weight"].shape[0]
        if not source or self.width % source:
            raise ValueError("The new width must be an integer multiple of the source width")
        if set(state_dict) != self.backbone_keys():
            raise ValueError("Widening requires a complete local backbone")
        factor = self.width // source
        widened = {}
        target = self.state_dict()
        for key, value in state_dict.items():
            if value.ndim != target[key].ndim:
                raise ValueError(f"Invalid rank for {key}")
            copies = tuple(1 if n == m else factor for n, m in zip(value.shape, target[key].shape))
            expanded = value.repeat(*copies)
            if expanded.shape != target[key].shape:
                raise ValueError(f"Invalid shape for {key}")
            widened[key] = expanded / copies[1] if value.ndim == 2 else expanded
        self.load_backbone(widened)

    def load_backbone(self, state_dict: Mapping[str, torch.Tensor]) -> Any:
        """Strictly load original NeDO ``checkpoint['network']`` base keys, leaving branch params untouched."""
        expected_backbone = self.backbone_keys()
        incoming = set(state_dict.keys())
        missing_backbone = sorted(expected_backbone - incoming)
        unexpected = sorted(incoming - expected_backbone)
        if missing_backbone or unexpected:
            parts: list[str] = []
            if missing_backbone:
                parts.append(f"missing backbone keys: {missing_backbone}")
            if unexpected:
                parts.append(f"unexpected non-backbone keys: {unexpected}")
            raise RuntimeError(f"load_backbone strict key mismatch ({'; '.join(parts)})")

        incompatible = self.load_state_dict(state_dict, strict=False)
        expected_branch_keys = set(self.state_dict().keys()) - expected_backbone
        if set(incompatible.missing_keys) != expected_branch_keys or incompatible.unexpected_keys:
            raise RuntimeError(
                "load_backbone state mismatch: "
                f"missing={incompatible.missing_keys}, unexpected={incompatible.unexpected_keys}"
            )
        return incompatible

    def scale_controller(self, features: torch.Tensor) -> torch.Tensor:
        """Original NeDO bounded log-scale controller ``2 * tanh(h / 2) - 1``."""
        return 2.0 * torch.tanh(self.scale_head(features) / 2.0) - 1.0

    @staticmethod
    def _normalize_inputs(
        grad: torch.Tensor,
        last_grad: torch.Tensor,
        last_step: torch.Tensor,
        log_scale: torch.Tensor,
        pinned: torch.Tensor,
        graph: MeshGraph,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool]:
        """Validate and canonicalize inputs to batched ``[B, N, 3]``, ``[B, 1, 3]``, ``[B, N]``."""
        if pinned.dtype != torch.bool:
            raise TypeError(f"pinned must be a bool tensor, got {pinned.dtype}")
        if grad.ndim not in (2, 3) or grad.shape[-1] != 3:
            raise ValueError(f"grad must have shape [N, 3] or [B, N, 3], got {tuple(grad.shape)}")
        if last_grad.shape != grad.shape:
            raise ValueError(f"last_grad shape {tuple(last_grad.shape)} != grad shape {tuple(grad.shape)}")
        if last_step.shape != grad.shape:
            raise ValueError(f"last_step shape {tuple(last_step.shape)} != grad shape {tuple(grad.shape)}")

        unbatched = grad.ndim == 2
        if unbatched:
            n_verts = int(grad.shape[0])
            if log_scale.shape != (1, 3):
                raise ValueError(f"unbatched log_scale must have shape [1, 3], got {tuple(log_scale.shape)}")
            if pinned.shape != (n_verts,):
                raise ValueError(f"unbatched pinned must have shape [{n_verts}], got {tuple(pinned.shape)}")
            grad_b = grad.unsqueeze(0)
            last_grad_b = last_grad.unsqueeze(0)
            last_step_b = last_step.unsqueeze(0)
            log_scale_b = log_scale.unsqueeze(0)
            pinned_b = pinned.unsqueeze(0)
        else:
            batch, n_verts, _ = grad.shape
            if log_scale.shape != (batch, 1, 3):
                raise ValueError(
                    f"batched log_scale must have shape [{batch}, 1, 3], got {tuple(log_scale.shape)}"
                )
            if pinned.ndim == 1:
                if pinned.shape != (n_verts,):
                    raise ValueError(f"shared pinned must have shape [{n_verts}], got {tuple(pinned.shape)}")
                pinned_b = pinned.unsqueeze(0).expand(batch, n_verts)
            elif pinned.ndim == 2:
                if pinned.shape != (batch, n_verts):
                    raise ValueError(
                        f"batched pinned must have shape [{batch}, {n_verts}], got {tuple(pinned.shape)}"
                    )
                pinned_b = pinned
            else:
                raise ValueError(f"pinned must have 1 or 2 dimensions, got {tuple(pinned.shape)}")
            grad_b = grad
            last_grad_b = last_grad
            last_step_b = last_step
            log_scale_b = log_scale

        graph_verts = max(int(graph.row_ptr.numel()) - 1, 0)
        if graph_verts != n_verts:
            raise ValueError(f"graph has {graph_verts} vertices, expected {n_verts}")
        if graph.row_ptr.device != grad.device or graph.neighbors.device != grad.device:
            raise ValueError(
                f"graph device ({graph.row_ptr.device}) does not match grad device ({grad.device})"
            )
        if pinned_b.device != grad.device:
            pinned_b = pinned_b.to(device=grad.device)
        return grad_b, last_grad_b, last_step_b, log_scale_b, pinned_b, unbatched

    def _compute_gate_features(
        self,
        raw_grad: torch.Tensor,
        prev_grad: torch.Tensor,
        prev_step: torch.Tensor,
        grad_rms: torch.Tensor,
        g_hat: torch.Tensor,
        u_hat: torch.Tensor,
        pinned_b: torch.Tensor,
        hierarchy: TopologyHierarchy,
    ) -> torch.Tensor:
        """Compute per-batch state summary features for coarse-branch gating (no scene/material IDs)."""
        mask3 = pinned_b.unsqueeze(-1)
        free_mask = (~pinned_b).to(dtype=torch.float32)
        free_count = free_mask.sum(dim=1).clamp_min(1.0)

        g_norms = _safe_l2_norm(g_hat, dim=-1) * free_mask
        g_norm_mean = g_norms.sum(dim=1) / free_count
        g_norm_max = g_norms.amax(dim=1) / 10.0

        dg_scaled = ((raw_grad - prev_grad) / grad_rms).clamp(-1e6, 1e6)
        dg_hat = soft_clip(dg_scaled).masked_fill(mask3, 0.0)
        dg_norms = _safe_l2_norm(dg_hat, dim=-1) * free_mask
        dg_norm_mean = dg_norms.sum(dim=1) / free_count

        prev_rms = _free_rms(prev_grad, pinned_b)
        has_cur = raw_grad.abs().amax(dim=(1, 2)) > 0
        has_prev = prev_grad.abs().amax(dim=(1, 2)) > 0
        has_both_g = has_cur & has_prev
        g_cur_unit = raw_grad / grad_rms
        g_prev_unit = prev_grad / prev_rms
        g_dot = (g_cur_unit * g_prev_unit).sum(dim=(1, 2))
        n_cur = _safe_l2_norm(g_cur_unit, dim=(1, 2))
        n_prev = _safe_l2_norm(g_prev_unit, dim=(1, 2))
        g_denom = torch.where(has_both_g, (n_cur * n_prev).clamp_min(1e-8), torch.ones_like(g_dot))
        g_cos = torch.where(has_both_g, (g_dot / g_denom).clamp(-1.0, 1.0), torch.zeros_like(g_dot))

        cur_rms_flat = grad_rms.view(-1)
        prev_rms_flat = prev_rms.view(-1)
        safe_cur_rms = torch.where(has_both_g, cur_rms_flat, torch.ones_like(cur_rms_flat))
        safe_prev_rms = torch.where(has_both_g, prev_rms_flat, torch.ones_like(prev_rms_flat))
        g_log_ratio = torch.where(
            has_both_g,
            torch.tanh(torch.log(safe_cur_rms) - torch.log(safe_prev_rms)),
            torch.zeros_like(g_dot),
        )

        u_norms = _safe_l2_norm(u_hat, dim=-1) * free_mask
        u_norm_mean = u_norms.sum(dim=1) / free_count
        u_norm_max = u_norms.amax(dim=1) / 10.0

        has_step = prev_step.abs().amax(dim=(1, 2)) > 0
        has_ug = has_cur & has_step
        ug_dot = (u_hat * (-g_hat)).sum(dim=(1, 2))
        n_u_hat = _safe_l2_norm(u_hat, dim=(1, 2))
        n_g_hat = _safe_l2_norm(g_hat, dim=(1, 2))
        ug_denom = torch.where(has_ug, (n_u_hat * n_g_hat).clamp_min(1e-8), torch.ones_like(ug_dot))
        ug_cos = torch.where(has_ug, (ug_dot / ug_denom).clamp(-1.0, 1.0), torch.zeros_like(ug_dot))

        stats: list[torch.Tensor] = [
            g_norm_mean,
            g_norm_max,
            dg_norm_mean,
            g_cos,
            g_log_ratio,
            u_norm_mean,
            u_norm_max,
            ug_cos,
        ]
        if self.levels >= 2:
            if hierarchy.level1 is not None:
                stats.append(_cluster_coherence(g_hat, hierarchy.level1))
                stats.append(_cluster_coherence(u_hat, hierarchy.level1))
            else:
                zeros = torch.zeros_like(g_norm_mean)
                stats.extend((zeros, zeros))
        if self.levels >= 3:
            if hierarchy.fine_to_level2 is not None:
                stats.append(_cluster_coherence(g_hat, hierarchy.fine_to_level2))
                stats.append(_cluster_coherence(u_hat, hierarchy.fine_to_level2))
            else:
                zeros = torch.zeros_like(g_norm_mean)
                stats.extend((zeros, zeros))
        return torch.stack(stats, dim=-1)

    def compute_gates(
        self,
        grad: torch.Tensor,
        last_grad: torch.Tensor,
        last_step: torch.Tensor,
        log_scale: torch.Tensor,
        pinned: torch.Tensor,
        graph: MeshGraph,
    ) -> torch.Tensor | None:
        """Compute per-state coarse gates ``[B, depth, levels - 1]`` (or ``[depth, levels - 1]`` unbatched).

        Returns ``None`` when ``fusion != 'gated'`` or ``levels < 2``.
        """
        if self.gate_net is None:
            return None
        grad_b, last_grad_b, last_step_b, log_scale_b, pinned_b, unbatched = self._normalize_inputs(
            grad, last_grad, last_step, log_scale, pinned, graph
        )
        with torch.amp.autocast(device_type=grad.device.type, enabled=False):
            mask3 = pinned_b.unsqueeze(-1)
            raw_grad = grad_b.detach().to(dtype=torch.float32).masked_fill(mask3, 0.0)
            prev_grad = last_grad_b.to(dtype=torch.float32).masked_fill(mask3, 0.0)
            prev_step = last_step_b.to(dtype=torch.float32).masked_fill(mask3, 0.0)
            log_scale_f = log_scale_b.to(dtype=torch.float32)

            grad_rms = _free_rms(raw_grad, pinned_b)
            tiny = torch.finfo(torch.float32).tiny
            update_scale = log_scale_f.exp().clamp_min(tiny)
            g_hat = soft_clip(raw_grad / grad_rms)
            u_hat = soft_clip(prev_step / update_scale)
            hierarchy = get_topology_hierarchy(graph, self.levels)
            gate_feats = self._compute_gate_features(
                raw_grad, prev_grad, prev_step, grad_rms, g_hat, u_hat, pinned_b, hierarchy
            )
            num_coarse = self.levels - 1
            gates = torch.sigmoid(self.gate_net(gate_feats)).reshape(grad_b.shape[0], self.depth, num_coarse)
        return gates[0] if unbatched else gates

    def forward(
        self,
        grad: torch.Tensor,
        last_grad: torch.Tensor,
        last_step: torch.Tensor,
        log_scale: torch.Tensor,
        pinned: torch.Tensor,
        graph: MeshGraph,
        iteration: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict per-vertex displacement ``dx`` and updated ``next_log_scale``.

        Args:
            grad: Current energy gradient ``[N, 3]`` or ``[B, N, 3]``.
            last_grad: Previous gradient ``[N, 3]`` or ``[B, N, 3]``.
            last_step: Previous applied displacement ``[N, 3]`` or ``[B, N, 3]``.
            log_scale: Current per-axis log step scale ``[1, 3]`` or ``[B, 1, 3]``.
            pinned: Boolean vertex pin mask ``[N]`` (or ``[B, N]`` when batched).
            graph: Common-topology :class:`MeshGraph` or :class:`MultigridMeshGraph`.
            iteration: 0-based optimization iteration index.

        Returns:
            ``(dx, next_log_scale)`` matching the input shapes and dtypes, with ``dx`` masked to
            exact zero on pinned vertices.
        """
        if iteration < 0:
            raise ValueError(f"iteration must be non-negative, got {iteration}")

        grad_dtype = grad.dtype
        scale_dtype = log_scale.dtype
        grad_b, last_grad_b, last_step_b, log_scale_b, pinned_b, unbatched = self._normalize_inputs(
            grad, last_grad, last_step, log_scale, pinned, graph
        )
        batch, n_verts, _ = grad_b.shape

        if n_verts == 0:
            dx_empty = grad_b.new_zeros((batch, 0, 3), dtype=grad_dtype)
            scale_out = log_scale_b.to(dtype=torch.float32).clamp_min(MIN_LOG_SCALE).to(dtype=scale_dtype)
            return (dx_empty[0], scale_out[0]) if unbatched else (dx_empty, scale_out)

        with torch.amp.autocast(device_type=grad.device.type, enabled=False):
            mask3 = pinned_b.unsqueeze(-1)
            raw_grad = grad_b.detach().to(dtype=torch.float32).masked_fill(mask3, 0.0)
            prev_grad = last_grad_b.to(dtype=torch.float32).masked_fill(mask3, 0.0)
            prev_step = last_step_b.to(dtype=torch.float32).masked_fill(mask3, 0.0)
            log_scale_f = log_scale_b.to(dtype=torch.float32)

            grad_rms = _free_rms(raw_grad, pinned_b)
            tiny = torch.finfo(torch.float32).tiny
            update_scale = log_scale_f.exp().clamp_min(tiny)

            g_hat = soft_clip(raw_grad / grad_rms)
            g_prev_hat = soft_clip(prev_grad / grad_rms)
            u_hat = soft_clip(prev_step / update_scale)
            features = torch.cat((g_hat, g_prev_hat, u_hat), dim=-1)

            early = iteration < EARLY_LEVEL2_ITERS
            fine_only = self.fusion in ("early_fine", "early_scale_fine")
            fine_control = fine_only and early
            split_head = early and self.fusion in ("early_direction", "early_scale", "early_scale_fine")
            use_coarse = not fine_only and (not self.fusion.startswith("early_") or early)
            hierarchy = get_topology_hierarchy(graph, self.levels) if self.levels >= 2 and use_coarse else None
            use_level2 = not (self.fusion == "early" and self.levels == 3 and iteration >= EARLY_LEVEL2_ITERS)

            gates: torch.Tensor | None = None
            if self.gate_net is not None and hierarchy is not None:
                gate_feats = self._compute_gate_features(
                    raw_grad, prev_grad, prev_step, grad_rms, g_hat, u_hat, pinned_b, hierarchy
                )
                num_coarse = self.levels - 1
                gates = torch.sigmoid(self.gate_net(gate_feats)).reshape(batch, self.depth, num_coarse)

            hidden = self.input_encoder(features)
            local_hidden = hidden
            for idx, block in enumerate(self.blocks):
                if split_head:
                    local_hidden = block(local_hidden, graph)
                g1 = gates[:, idx, 0].view(batch, 1, 1) if gates is not None else None
                g2 = gates[:, idx, 1].view(batch, 1, 1) if (gates is not None and self.levels >= 3) else None
                hidden = block(
                    hidden, graph, hierarchy, gate1=g1, gate2=g2, use_level2=use_level2, fine_control=fine_control
                )

            normalized = self.output_norm(hidden)
            dir_features = scale_features = normalized
            if split_head:
                if self.fusion == "early_direction":
                    scale_features = self.output_norm(local_hidden)
                else:
                    dir_features = self.output_norm(local_hidden)
            direction = _normalize_backward(torch.tanh(self.direction_head(dir_features)))
            controller = _normalize_backward(self.scale_controller(scale_features.mean(dim=1, keepdim=True)))
            next_log_scale_f = (log_scale_f + controller).clamp_min(MIN_LOG_SCALE)
            dx_f = (next_log_scale_f.exp() * direction).masked_fill(mask3, 0.0)

        dx_out = dx_f.to(dtype=grad_dtype).masked_fill(mask3, 0.0)
        next_log_scale_out = next_log_scale_f.to(dtype=scale_dtype)
        if unbatched:
            return dx_out[0], next_log_scale_out[0]
        return dx_out, next_log_scale_out


__all__ = [
    "CoarseTransfer",
    "EARLY_LEVEL2_ITERS",
    "MIN_LOG_SCALE",
    "MultiScaleGraphBlock",
    "MultiScaleOptimizer",
    "TopologyHierarchy",
    "VALID_FUSIONS",
    "VALID_LEVELS",
    "clear_hierarchy_cache",
    "get_topology_hierarchy",
    "soft_clip",
]
