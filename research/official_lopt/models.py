"""Pure-neural Learned Optimizer architectures (zero traditional optimization algorithms).

Every model here takes ONLY ``(gradient, history, pinned, graph)`` — zero Hessian,
zero AMG/PCG/V-cycle, zero line search, zero energy queries, zero material IDs —
and shares Official NeDO's ``History(last_gradient, last_update, log_scale)``
interface so every architecture runs natively inside Official ``Solver``,
``IterationGraph`` CUDA Graphs, and ``TrainingBatch`` bucketed CUDA-Graph training.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import torch
from torch import nn

OFFICIAL_ROOT = Path("/data/shared/assets/official_nedo_5f9e94f")
if OFFICIAL_ROOT.exists() and str(OFFICIAL_ROOT) not in sys.path:
    sys.path.insert(0, str(OFFICIAL_ROOT))

MIN_LOG_SCALE = -20.0


def _soft_clip(x: torch.Tensor, limit: float = 10.0) -> torch.Tensor:
    return limit * torch.tanh(x / limit)


def _safe_vec_norm(v: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Overflow-safe exact O(3)-invariant L2 norm along last dim: (..., 1)."""
    scale_c = v.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
    scaled = v / scale_c
    return scale_c * scaled.square().sum(dim=-1, keepdim=True).add(eps * eps).sqrt()


def _radial_soft_clip(v: torch.Tensor, limit: float = 10.0) -> torch.Tensor:
    """Overflow-safe exact O(3)-equivariant soft radial clip with exact unit gradient at v == 0."""
    scale_c = v.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
    vs = v / scale_c
    norm_s = vs.square().sum(dim=-1, keepdim=True).add(1e-24).sqrt()
    norm = scale_c * norm_s
    factor = (limit * torch.tanh(norm / limit)) / norm
    return v * factor


class _NormalizeBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, value: torch.Tensor) -> torch.Tensor:
        return value

    @staticmethod
    def backward(ctx: Any, gradient: torch.Tensor) -> tuple[torch.Tensor]:
        dims = tuple(range(1, gradient.ndim))
        peak = gradient.abs().amax(dim=dims, keepdim=True)
        scaled = gradient / torch.where(peak > 0, peak, torch.ones_like(peak))
        norm = scaled.square().sum(dim=dims, keepdim=True).sqrt()
        return (scaled / torch.where(norm > 0, norm, torch.ones_like(norm)),)


class _NormalizePackedBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, value: torch.Tensor, lengths: torch.Tensor, node_ids: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(lengths, node_ids)
        return value

    @staticmethod
    def backward(ctx: Any, gradient: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        lengths, node_ids = ctx.saved_tensors
        peak = torch.segment_reduce(gradient.abs().amax(-1), "max", lengths=lengths, unsafe=True)
        scaled = gradient / torch.where(peak > 0, peak, 1.0)[node_ids, None]
        norm = torch.segment_reduce(scaled.square().sum(-1), "sum", lengths=lengths, unsafe=True).sqrt()
        return scaled / torch.where(norm > 0, norm, 1.0)[node_ids, None], None, None


def _free_rms_single(value: torch.Tensor, pinned: torch.Tensor) -> torch.Tensor:
    """Isotropic O(3)-invariant RMS over free vertices: (B, 1, 1)."""
    peak = value.abs().amax(dim=(1, 2), keepdim=True)
    scaled = value / torch.where(peak > 0, peak, torch.ones_like(peak))
    count = ((~pinned).sum() * value.shape[-1]).clamp_min(1)
    ms = scaled.square().sum(dim=(1, 2), keepdim=True) / count
    tiny = torch.finfo(value.dtype).tiny
    return (peak * ms.clamp_min(tiny).sqrt()).clamp_min(tiny)


def _free_rms_packed(
    value: torch.Tensor,
    pinned: torch.Tensor,
    lengths: torch.Tensor,
    node_ids: torch.Tensor,
) -> torch.Tensor:
    """Isotropic O(3)-invariant RMS per packed mesh: (N_total, 1)."""
    tiny = torch.finfo(value.dtype).tiny
    peak = torch.segment_reduce(value.abs().amax(-1), "max", lengths=lengths, unsafe=True)
    scaled = value / torch.where(peak > 0, peak, 1.0)[node_ids, None]
    free_count = torch.segment_reduce((~pinned).to(value.dtype), "sum", lengths=lengths, unsafe=True)
    count = (free_count * 3).clamp_min(1)
    ms = torch.segment_reduce(scaled.square().sum(-1), "sum", lengths=lengths, unsafe=True) / count
    return (peak * ms.clamp_min(tiny).sqrt()).clamp_min(tiny)[node_ids, None]


def _pool_mean(x: torch.Tensor, lengths: torch.Tensor, node_ids: torch.Tensor) -> torch.Tensor:
    """Per-mesh mean pool of packed node tensor (N_total, C) -> (B, C)."""
    pooled = x.new_zeros(lengths.shape[0], x.shape[1]).index_add(0, node_ids, x)
    return pooled / lengths.clamp_min(1)[:, None]


def _neighbor_mean_vectors(v: torch.Tensor, graph: Any) -> torch.Tensor:
    """O(3)-equivariant neighbor mean on vector bank (N, Kv, 3) -> (N, Kv, 3)."""
    n, kv, _ = v.shape
    flat = v.reshape(n, kv * 3)
    out = graph.neighbor_mean(flat)
    return out.reshape(n, kv, 3)


def _make_history(raw_gradient: torch.Tensor, update: torch.Tensor, log_scale: torch.Tensor) -> Any:
    from nedo.state import History

    return History(raw_gradient, update, log_scale)


def _init_history(positions: torch.Tensor, initial_scale: float) -> Any:
    from nedo.state import History

    return History.zeros(positions, initial_scale)


# ---------------------------------------------------------------------------
# 1. LocalScaleGlobalGNN: Per-vertex log-scale + global context + invariant cues
# ---------------------------------------------------------------------------


class _GlobalMeanGraphBlock(nn.Module):
    """Mean graph message passing with O(N) global-context injection."""

    def __init__(self, width: int, mlp_mult: int = 3) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.nbr_proj = nn.Linear(width, width)
        self.glob_proj = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        hid = width * mlp_mult
        self.mlp = nn.Sequential(nn.Linear(width, hid), nn.GELU(), nn.Linear(hid, width))

    def forward(
        self,
        x: torch.Tensor,
        graph: Any,
        lengths: torch.Tensor | None = None,
        node_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        nx = self.norm1(x)
        nbr = graph.neighbor_mean(nx)
        if lengths is None or node_ids is None:
            glob = nx.mean(dim=0, keepdim=True).expand_as(nx)
        else:
            glob = _pool_mean(nx, lengths, node_ids)[node_ids]
        x = x + self.nbr_proj(nbr) + self.glob_proj(glob)
        return x + self.mlp(self.norm2(x))


class LocalScaleGlobalGNN(nn.Module):
    """Upgraded pure-neural GNN optimizer:
    - 14 scale-invariant channels (9 normalized vectors + 5 dimensionless curvature/alignment cues)
    - Multi-hop message passing with O(N) global context broadcast (zero AMG/Hessian)
    - Per-vertex residual log-scale modulation (up to exp(±local_scale_cap) local adaptation)
    - Radial sphere-preserving direction clip (no per-axis tanh distortion)
    """

    def __init__(
        self,
        width: int = 64,
        depth: int = 2,
        mlp_mult: int = 3,
        local_scale_cap: float = 3.0,
        dir_cap: float = 2.0,
        initial_scale: float = 1e-4,
    ) -> None:
        super().__init__()
        self.width = int(width)
        self.depth = int(depth)
        self.mlp_mult = int(mlp_mult)
        self.local_scale_cap = float(local_scale_cap)
        self.dir_cap = float(dir_cap)
        self.initial_scale = float(initial_scale)

        self.input_encoder = nn.Sequential(nn.Linear(14, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(_GlobalMeanGraphBlock(width, mlp_mult=mlp_mult) for _ in range(depth))
        self.output_norm = nn.LayerNorm(width)
        self.direction_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3))
        self.local_scale_head = nn.Sequential(nn.Linear(width, width // 2), nn.SiLU(), nn.Linear(width // 2, 1))
        self.scale_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3))

        nn.init.zeros_(self.direction_head[-1].weight)
        nn.init.zeros_(self.direction_head[-1].bias)
        nn.init.zeros_(self.local_scale_head[-1].weight)
        nn.init.zeros_(self.local_scale_head[-1].bias)
        nn.init.zeros_(self.scale_head[-1].weight)
        nn.init.constant_(self.scale_head[-1].bias, math.log(3.0))

    def _build_features(
        self,
        raw_g: torch.Tensor,
        last_g: torch.Tensor,
        last_u: torch.Tensor,
        g_rms: torch.Tensor,
        u_scale: torch.Tensor,
    ) -> torch.Tensor:
        g_n = raw_g / g_rms
        lg_n = last_g / g_rms
        lu_n = last_u / u_scale
        dg_n = g_n - lg_n

        gn_norm = g_n.square().sum(-1, keepdim=True).add(1e-12).sqrt()
        lgn_norm = lg_n.square().sum(-1, keepdim=True).add(1e-12).sqrt()
        lun_norm = lu_n.square().sum(-1, keepdim=True).add(1e-12).sqrt()
        dgn_norm = dg_n.square().sum(-1, keepdim=True).add(1e-12).sqrt()

        log_g = _soft_clip(gn_norm.log(), 6.0)
        log_u = _soft_clip(lun_norm.log(), 6.0)
        log_sec = _soft_clip((dgn_norm / (lun_norm + 1e-4)).log(), 6.0)
        cos_g_lg = (g_n * lg_n).sum(-1, keepdim=True) / (gn_norm * lgn_norm)
        cos_dg_lu = (dg_n * lu_n).sum(-1, keepdim=True) / (dgn_norm * lun_norm)

        return torch.cat(
            (_soft_clip(g_n), _soft_clip(lg_n), _soft_clip(lu_n), log_g, log_u, log_sec, cos_g_lg, cos_dg_lu),
            dim=-1,
        )

    def _encode_core(
        self,
        feats: torch.Tensor,
        graph: Any,
        lengths: torch.Tensor | None = None,
        node_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dtype = self.input_encoder[0].weight.dtype
        h = self.input_encoder(feats.to(dtype))
        for block in self.blocks:
            h = block(h, graph, lengths=lengths, node_ids=node_ids)
        nh = self.output_norm(h)
        raw_dir = self.direction_head(nh)
        direction = _radial_soft_clip(raw_dir, self.dir_cap)
        local_ls = self.local_scale_cap * torch.tanh(self.local_scale_head(nh) / self.local_scale_cap)
        return nh, direction, local_ls

    def scale_controller(self, pooled: torch.Tensor) -> torch.Tensor:
        return 2.0 * torch.tanh(self.scale_head(pooled) / 2.0) - 1.0

    def initial_history(self, positions: torch.Tensor) -> Any:
        return _init_history(positions, self.initial_scale)

    def forward(
        self,
        *,
        gradient: torch.Tensor,
        history: Any,
        pinned: torch.Tensor,
        graph: Any,
    ) -> tuple[torch.Tensor, Any]:
        batch, vertices, _ = gradient.shape
        assert batch == 1
        mask = pinned[None, :, None]
        raw_g = gradient.detach().masked_fill(mask, 0)
        g_rms = _free_rms_single(raw_g, pinned)
        tiny = torch.finfo(history.last_update.dtype).tiny
        u_scale = history.log_scale.exp().clamp_min(tiny)
        feats = self._build_features(
            raw_g[0],
            history.last_gradient.masked_fill(mask, 0)[0],
            history.last_update.masked_fill(mask, 0)[0],
            g_rms[0],
            u_scale[0],
        )
        nh, direction, local_ls = self._encode_core(feats, graph)
        direction = _NormalizeBackward.apply(direction.unsqueeze(0))
        local_ls = _NormalizeBackward.apply(local_ls.unsqueeze(0))
        pooled = nh.mean(dim=0, keepdim=True).unsqueeze(0)
        controller = _NormalizeBackward.apply(self.scale_controller(pooled))
        log_scale = (history.log_scale + controller.to(history.log_scale.dtype)).clamp_min(MIN_LOG_SCALE)
        eff_scale = (log_scale + local_ls.to(log_scale.dtype)).clamp(MIN_LOG_SCALE, 5.0).exp()
        update = eff_scale * direction
        return update, _make_history(raw_g, update, log_scale)

    def forward_packed_raw(
        self,
        gradient: torch.Tensor,
        last_gradient: torch.Tensor,
        last_update: torch.Tensor,
        previous_log_scale: torch.Tensor,
        pinned: torch.Tensor,
        lengths: torch.Tensor,
        node_ids: torch.Tensor,
        graph: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mask = pinned[:, None]
        raw_g = gradient.detach().masked_fill(mask, 0)
        g_rms = _free_rms_packed(raw_g, pinned, lengths, node_ids)
        tiny = torch.finfo(last_update.dtype).tiny
        u_scale = previous_log_scale.exp().clamp_min(tiny).squeeze(1)[node_ids]
        feats = self._build_features(
            raw_g,
            last_gradient.masked_fill(mask, 0),
            last_update.masked_fill(mask, 0),
            g_rms,
            u_scale,
        )
        nh, direction, local_ls = self._encode_core(feats, graph, lengths=lengths, node_ids=node_ids)
        direction = _NormalizePackedBackward.apply(direction, lengths, node_ids)
        local_ls = _NormalizePackedBackward.apply(local_ls, lengths, node_ids)
        pooled = _pool_mean(nh, lengths, node_ids)
        controller = _NormalizeBackward.apply(self.scale_controller(pooled[:, None]))
        log_scale = (previous_log_scale + controller.to(previous_log_scale.dtype)).clamp_min(MIN_LOG_SCALE)
        eff_scale = (log_scale.squeeze(1)[node_ids] + local_ls.to(log_scale.dtype)).clamp(MIN_LOG_SCALE, 5.0).exp()
        return eff_scale * direction, log_scale, raw_g


# ---------------------------------------------------------------------------
# 2. EquivVectorScalarOpt: Ultra-compact EXACT O(3)-equivariant learned optimizer
# ---------------------------------------------------------------------------


class _EquivVectorScalarBlock(nn.Module):
    """Exact O(3)-equivariant vector-scalar graph block with global scalar context."""

    def __init__(self, width: int, n_vecs: int) -> None:
        super().__init__()
        self.width = width
        self.n_vecs = n_vecs

        # Linear mixing across vector channels (no bias -> exact O(3) equivariant)
        self.vec_self = nn.Linear(n_vecs, n_vecs, bias=False)
        self.vec_nbr = nn.Linear(n_vecs, n_vecs, bias=False)

        # Scalar update reads: LayerNorm(s), neighbor_mean(s), global_mean(s),
        # plus 4 * n_vecs invariant vector statistics (norms & inner products).
        self.s_norm = nn.LayerNorm(width)
        self.s_nbr_proj = nn.Linear(width, width)
        self.s_glob_proj = nn.Linear(width, width)
        self.s_inv_proj = nn.Linear(4 * n_vecs, width)
        self.s_mlp = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 2 * width),
            nn.SiLU(),
            nn.Linear(2 * width, width),
        )
        # Scalar-gated vector update coefficients (3 gates per vector channel: self, nbr, diff)
        self.vec_gate = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 3 * n_vecs),
        )
        nn.init.zeros_(self.vec_gate[-1].weight)
        nn.init.zeros_(self.vec_gate[-1].bias)

    def forward(
        self,
        s: torch.Tensor,
        v: torch.Tensor,
        v_ref: torch.Tensor,
        graph: Any,
        lengths: torch.Tensor | None = None,
        node_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # v: (N, Kv, 3), v_ref: (N, 3) normalized gradient reference
        v_t = v.transpose(1, 2)  # (N, 3, Kv)
        v_s = self.vec_self(v_t).transpose(1, 2)  # (N, Kv, 3)
        v_n_in = self.vec_nbr(v_t).transpose(1, 2)
        v_n = _neighbor_mean_vectors(v_n_in, graph)  # (N, Kv, 3)
        v_d = v_s - v_n  # Graph Laplacian on vector channels

        # Exact O(3)-invariant scalar cues from vectors
        norm_s = v_s.square().sum(-1).add(1e-12).sqrt()
        norm_n = v_n.square().sum(-1).add(1e-12).sqrt()
        dot_sn = (v_s * v_n).sum(-1) / (norm_s * norm_n)
        dot_sg = (v_s * v_ref[:, None, :]).sum(-1) / norm_s
        vec_inv = torch.cat(
            (_soft_clip(norm_s, 6.0), _soft_clip(norm_n, 6.0), dot_sn, _soft_clip(dot_sg, 6.0)),
            dim=-1,
        )

        # Scalar update with neighbor & global context
        ns = self.s_norm(s)
        sn = graph.neighbor_mean(ns)
        if lengths is None or node_ids is None:
            sg = ns.mean(dim=0, keepdim=True).expand_as(ns)
        else:
            sg = _pool_mean(ns, lengths, node_ids)[node_ids]
        s = s + self.s_nbr_proj(sn) + self.s_glob_proj(sg) + self.s_inv_proj(vec_inv)
        s = s + self.s_mlp(s)

        # Scalar-gated equivariant vector residual update
        gates = 2.0 * torch.tanh(self.vec_gate(s) / 2.0)
        g_s, g_n, g_d = gates.chunk(3, dim=-1)
        v_next = v + g_s[..., None] * v_s + g_n[..., None] * v_n + g_d[..., None] * v_d
        # Smooth radial stabilization keeps vector bank strictly bounded & O(3)-equivariant
        v_next = _radial_soft_clip(v_next, 12.0)
        return s, v_next


class EquivVectorScalarOpt(nn.Module):
    """Exact O(3)-equivariant, ultra-compact pure-neural Learned Optimizer.

    Zero parameters wasted memorizing 3D orientations: typically 14k–45k params
    (3x–8x smaller than Official NeDO's 113,574 params) with exact rotation/reflection
    equivariance, learned per-vertex local preconditioning scale, multi-hop vector
    Laplacian diffusion, and O(N) global context coupling.
    """

    def __init__(
        self,
        width: int = 48,
        n_vecs: int = 8,
        depth: int = 2,
        local_scale_cap: float = 3.0,
        dir_cap: float = 2.0,
        initial_scale: float = 1e-4,
    ) -> None:
        super().__init__()
        self.width = int(width)
        self.n_vecs = int(n_vecs)
        self.depth = int(depth)
        self.local_scale_cap = float(local_scale_cap)
        self.dir_cap = float(dir_cap)
        self.initial_scale = float(initial_scale)

        # 4 input vectors -> n_vecs vector bank (no bias -> exact O(3) equivariant)
        self.vec_in = nn.Linear(4, n_vecs, bias=False)
        # 15 exact O(3)-invariant input scalars -> width
        self.scalar_in = nn.Sequential(nn.Linear(15, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(_EquivVectorScalarBlock(width, n_vecs) for _ in range(depth))

        self.out_norm = nn.LayerNorm(width)
        self.coeff_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, n_vecs))
        self.local_scale_head = nn.Sequential(nn.Linear(width, width // 2), nn.SiLU(), nn.Linear(width // 2, 1))
        # Global isotropic scalar log-scale controller (1 scalar broadcast to 3 axes)
        self.scale_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))

        nn.init.zeros_(self.coeff_head[-1].weight)
        nn.init.zeros_(self.coeff_head[-1].bias)
        nn.init.zeros_(self.local_scale_head[-1].weight)
        nn.init.zeros_(self.local_scale_head[-1].bias)
        nn.init.zeros_(self.scale_head[-1].weight)
        nn.init.constant_(self.scale_head[-1].bias, math.log(3.0))

    def _build_inputs(
        self,
        raw_g: torch.Tensor,
        last_g: torch.Tensor,
        last_u: torch.Tensor,
        g_rms: torch.Tensor,
        u_scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Isotropic scalar scale from log_scale (average across 3 components guarantees exact O(3) invariance)
        u_iso = u_scale.mean(dim=-1, keepdim=True)
        g_n = raw_g / g_rms
        lg_n = last_g / g_rms
        lu_n = last_u / u_iso
        dg_n = g_n - lg_n

        # Exact O(3)-equivariant clipped vector basis: (N, 4, 3)
        v0 = _radial_soft_clip(g_n, 10.0)
        v1 = _radial_soft_clip(lg_n, 10.0)
        v2 = _radial_soft_clip(lu_n, 10.0)
        v3 = _radial_soft_clip(dg_n, 10.0)
        vecs = torch.stack((v0, v1, v2, v3), dim=1)

        # Exact O(3)-invariant scalar features (15 dims)
        n0 = g_n.square().sum(-1, keepdim=True).add(1e-12).sqrt()
        n1 = lg_n.square().sum(-1, keepdim=True).add(1e-12).sqrt()
        n2 = lu_n.square().sum(-1, keepdim=True).add(1e-12).sqrt()
        n3 = dg_n.square().sum(-1, keepdim=True).add(1e-12).sqrt()

        # Clipped magnitudes of basis vectors
        m0 = v0.square().sum(-1, keepdim=True).add(1e-12).sqrt()
        m1 = v1.square().sum(-1, keepdim=True).add(1e-12).sqrt()
        m2 = v2.square().sum(-1, keepdim=True).add(1e-12).sqrt()
        m3 = v3.square().sum(-1, keepdim=True).add(1e-12).sqrt()

        # Log magnitudes & local secant ratio (stiffness/curvature proxy)
        l0 = _soft_clip(n0.log(), 6.0)
        l1 = _soft_clip(n1.log(), 6.0)
        l2 = _soft_clip(n2.log(), 6.0)
        l3 = _soft_clip(n3.log(), 6.0)
        l_sec = _soft_clip((n3 / (n2 + 1e-4)).log(), 6.0)

        # All 6 pairwise cosines
        c01 = (g_n * lg_n).sum(-1, keepdim=True) / (n0 * n1)
        c02 = (g_n * lu_n).sum(-1, keepdim=True) / (n0 * n2)
        c03 = (g_n * dg_n).sum(-1, keepdim=True) / (n0 * n3)
        c12 = (lg_n * lu_n).sum(-1, keepdim=True) / (n1 * n2)
        c13 = (lg_n * dg_n).sum(-1, keepdim=True) / (n1 * n3)
        c23 = (lu_n * dg_n).sum(-1, keepdim=True) / (n2 * n3)

        scalars = torch.cat((l0, l1, l2, l3, l_sec, m0, m1, m2, m3, c01, c02, c03, c12, c13, c23), dim=-1)
        return scalars, vecs, v0

    def _encode_core(
        self,
        scalars: torch.Tensor,
        vecs: torch.Tensor,
        v_ref: torch.Tensor,
        graph: Any,
        lengths: torch.Tensor | None = None,
        node_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dtype = self.scalar_in[0].weight.dtype
        s = self.scalar_in(scalars.to(dtype))
        v = self.vec_in(vecs.to(dtype).transpose(1, 2)).transpose(1, 2)  # (N, Kv, 3)
        vr = v_ref.to(dtype)
        for block in self.blocks:
            s, v = block(s, v, vr, graph, lengths=lengths, node_ids=node_ids)
        ns = self.out_norm(s)
        coeffs = self.coeff_head(ns)  # (N, Kv)
        raw_dir = (coeffs[..., None] * v).sum(dim=1)  # (N, 3)
        direction = _radial_soft_clip(raw_dir, self.dir_cap)
        local_ls = self.local_scale_cap * torch.tanh(self.local_scale_head(ns) / self.local_scale_cap)
        return ns, direction, local_ls

    def scale_controller(self, pooled: torch.Tensor) -> torch.Tensor:
        delta = 2.0 * torch.tanh(self.scale_head(pooled) / 2.0) - 1.0
        return delta.expand(*delta.shape[:-1], 3)

    def initial_history(self, positions: torch.Tensor) -> Any:
        return _init_history(positions, self.initial_scale)

    def forward(
        self,
        *,
        gradient: torch.Tensor,
        history: Any,
        pinned: torch.Tensor,
        graph: Any,
    ) -> tuple[torch.Tensor, Any]:
        batch, vertices, _ = gradient.shape
        assert batch == 1
        mask = pinned[None, :, None]
        raw_g = gradient.detach().masked_fill(mask, 0)
        g_rms = _free_rms_single(raw_g, pinned)
        tiny = torch.finfo(history.last_update.dtype).tiny
        u_scale = history.log_scale.exp().clamp_min(tiny)
        scalars, vecs, v_ref = self._build_inputs(
            raw_g[0],
            history.last_gradient.masked_fill(mask, 0)[0],
            history.last_update.masked_fill(mask, 0)[0],
            g_rms[0],
            u_scale[0],
        )
        ns, direction, local_ls = self._encode_core(scalars, vecs, v_ref, graph)
        direction = _NormalizeBackward.apply(direction.unsqueeze(0))
        local_ls = _NormalizeBackward.apply(local_ls.unsqueeze(0))
        pooled = ns.mean(dim=0, keepdim=True).unsqueeze(0)
        controller = _NormalizeBackward.apply(self.scale_controller(pooled))
        log_scale = (history.log_scale + controller.to(history.log_scale.dtype)).clamp_min(MIN_LOG_SCALE)
        eff_scale = (log_scale + local_ls.to(log_scale.dtype)).clamp(MIN_LOG_SCALE, 5.0).exp()
        update = eff_scale * direction
        return update, _make_history(raw_g, update, log_scale)

    def forward_packed_raw(
        self,
        gradient: torch.Tensor,
        last_gradient: torch.Tensor,
        last_update: torch.Tensor,
        previous_log_scale: torch.Tensor,
        pinned: torch.Tensor,
        lengths: torch.Tensor,
        node_ids: torch.Tensor,
        graph: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mask = pinned[:, None]
        raw_g = gradient.detach().masked_fill(mask, 0)
        g_rms = _free_rms_packed(raw_g, pinned, lengths, node_ids)
        tiny = torch.finfo(last_update.dtype).tiny
        u_scale = previous_log_scale.exp().clamp_min(tiny).squeeze(1)[node_ids]
        scalars, vecs, v_ref = self._build_inputs(
            raw_g,
            last_gradient.masked_fill(mask, 0),
            last_update.masked_fill(mask, 0),
            g_rms,
            u_scale,
        )
        ns, direction, local_ls = self._encode_core(scalars, vecs, v_ref, graph, lengths=lengths, node_ids=node_ids)
        direction = _NormalizePackedBackward.apply(direction, lengths, node_ids)
        local_ls = _NormalizePackedBackward.apply(local_ls, lengths, node_ids)
        pooled = _pool_mean(ns, lengths, node_ids)
        controller = _NormalizeBackward.apply(self.scale_controller(pooled[:, None]))
        log_scale = (previous_log_scale + controller.to(previous_log_scale.dtype)).clamp_min(MIN_LOG_SCALE)
        eff_scale = (log_scale.squeeze(1)[node_ids] + local_ls.to(log_scale.dtype)).clamp(MIN_LOG_SCALE, 5.0).exp()
        return eff_scale * direction, log_scale, raw_g


# ---------------------------------------------------------------------------
# 3. EquivMultiHopOpt: Deeper diffusion (2-hop dilated + 1-hop) O(3)-equivariant
# ---------------------------------------------------------------------------


class _MultiHopEquivBlock(nn.Module):
    """Exact O(3)-equivariant block with simultaneous 1-hop and 2-hop (diffused) vector mixing.

    Zero coarsening/AMG/Hessian overhead — captures medium-range smooth modes inside
    a single CUDA Graph via nested neighbor_mean (1-hop + 2-hop + global scalar).
    """

    def __init__(self, width: int, n_vecs: int) -> None:
        super().__init__()
        self.vec_self = nn.Linear(n_vecs, n_vecs, bias=False)
        self.vec_hop1 = nn.Linear(n_vecs, n_vecs, bias=False)
        self.s_norm = nn.LayerNorm(width)
        self.s_nbr_proj = nn.Linear(width, width)
        self.s_nbr2_proj = nn.Linear(width, width)
        self.s_glob_proj = nn.Linear(width, width)
        self.s_inv_proj = nn.Linear(5 * n_vecs, width)
        self.s_mlp = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 2 * width),
            nn.SiLU(),
            nn.Linear(2 * width, width),
        )
        self.vec_gate = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 4 * n_vecs),
        )
        nn.init.zeros_(self.vec_gate[-1].weight)
        nn.init.zeros_(self.vec_gate[-1].bias)

    def forward(
        self,
        s: torch.Tensor,
        v: torch.Tensor,
        v_ref: torch.Tensor,
        graph: Any,
        lengths: torch.Tensor | None = None,
        node_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        v_t = v.transpose(1, 2)
        v_s = self.vec_self(v_t).transpose(1, 2)
        v_h1 = _neighbor_mean_vectors(self.vec_hop1(v_t).transpose(1, 2), graph)
        v_h2 = _neighbor_mean_vectors(v_h1, graph)  # 2-hop smooth mode!
        v_d = v_s - v_h1

        ns_v = v_s.square().sum(-1).add(1e-12).sqrt()
        n1_v = v_h1.square().sum(-1).add(1e-12).sqrt()
        n2_v = v_h2.square().sum(-1).add(1e-12).sqrt()
        dot_s1 = (v_s * v_h1).sum(-1) / (ns_v * n1_v)
        dot_sg = (v_s * v_ref[:, None, :]).sum(-1) / ns_v
        vec_inv = torch.cat(
            (_soft_clip(ns_v, 6.0), _soft_clip(n1_v, 6.0), _soft_clip(n2_v, 6.0), dot_s1, _soft_clip(dot_sg, 6.0)),
            dim=-1,
        )

        ns = self.s_norm(s)
        sn1 = graph.neighbor_mean(ns)
        sn2 = graph.neighbor_mean(sn1)
        if lengths is None or node_ids is None:
            sg = ns.mean(dim=0, keepdim=True).expand_as(ns)
        else:
            sg = _pool_mean(ns, lengths, node_ids)[node_ids]
        s = s + self.s_nbr_proj(sn1) + self.s_nbr2_proj(sn2) + self.s_glob_proj(sg) + self.s_inv_proj(vec_inv)
        s = s + self.s_mlp(s)

        gates = 2.0 * torch.tanh(self.vec_gate(s) / 2.0)
        g_s, g_1, g_2, g_d = gates.chunk(4, dim=-1)
        v_next = v + g_s[..., None] * v_s + g_1[..., None] * v_h1 + g_2[..., None] * v_h2 + g_d[..., None] * v_d
        return s, _radial_soft_clip(v_next, 12.0)


class EquivMultiHopOpt(EquivVectorScalarOpt):
    """Exact O(3)-equivariant multi-hop (1-hop + 2-hop smooth + global) learned optimizer."""

    def __init__(
        self,
        width: int = 48,
        n_vecs: int = 8,
        depth: int = 2,
        local_scale_cap: float = 3.0,
        dir_cap: float = 2.0,
        initial_scale: float = 1e-4,
    ) -> None:
        super().__init__(
            width=width,
            n_vecs=n_vecs,
            depth=depth,
            local_scale_cap=local_scale_cap,
            dir_cap=dir_cap,
            initial_scale=initial_scale,
        )
        self.blocks = nn.ModuleList(_MultiHopEquivBlock(width, n_vecs) for _ in range(depth))


# ---------------------------------------------------------------------------
# 4. EquivOptV2: Fused-gather, drift-free, exact O(3)-equivariant learned optimizer
# ---------------------------------------------------------------------------


class _EquivV2Block(nn.Module):
    """Exact O(3)-equivariant block with SINGLE fused graph gather for [vectors, scalars].

    Cuts `embedding_bag` launches by 2x (1-hop) or 2x (2-hop) while keeping exact
    O(3) equivariance, graph Laplacian vector diffusion, and O(N) global context.
    """

    def __init__(self, width: int, n_vecs: int, *, two_hop: bool = True) -> None:
        super().__init__()
        self.width = width
        self.n_vecs = n_vecs
        self.two_hop = bool(two_hop)

        self.vec_self = nn.Linear(n_vecs, n_vecs, bias=False)
        self.vec_nbr = nn.Linear(n_vecs, n_vecs, bias=False)
        self.s_norm = nn.LayerNorm(width)
        self.s_nbr_proj = nn.Linear(width, width)
        self.s_nbr2_proj = nn.Linear(width, width) if self.two_hop else None
        self.s_glob_proj = nn.Linear(width, width)
        n_inv = (5 if self.two_hop else 4) * n_vecs
        self.s_inv_proj = nn.Linear(n_inv, width)
        self.s_mlp = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 2 * width),
            nn.SiLU(),
            nn.Linear(2 * width, width),
        )
        n_gates = 4 if self.two_hop else 3
        self.vec_gate = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, n_gates * n_vecs))
        nn.init.zeros_(self.vec_gate[-1].weight)
        nn.init.zeros_(self.vec_gate[-1].bias)

    def forward(
        self,
        s: torch.Tensor,
        v: torch.Tensor,
        v_ref: torch.Tensor,
        graph: Any,
        lengths: torch.Tensor | None = None,
        node_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n = s.shape[0]
        v_dim = self.n_vecs * 3
        v_t = v.transpose(1, 2)
        v_s = self.vec_self(v_t).transpose(1, 2)
        v_nbr_in = self.vec_nbr(v_t).transpose(1, 2).reshape(n, v_dim)
        ns = self.s_norm(s)

        # Single fused neighbor_mean over concatenated [vectors, scalars]
        packed_in = torch.cat((v_nbr_in, ns), dim=-1)
        h1 = graph.neighbor_mean(packed_in)
        v_h1 = h1[:, :v_dim].reshape(n, self.n_vecs, 3)
        sn1 = h1[:, v_dim:]
        v_d = v_s - v_h1

        ns_v = v_s.square().sum(-1).add(1e-12).sqrt()
        n1_v = v_h1.square().sum(-1).add(1e-12).sqrt()
        dot_s1 = (v_s * v_h1).sum(-1) / (ns_v * n1_v)
        dot_sg = (v_s * v_ref[:, None, :]).sum(-1) / ns_v

        if self.two_hop:
            h2 = graph.neighbor_mean(h1)
            v_h2 = h2[:, :v_dim].reshape(n, self.n_vecs, 3)
            sn2 = h2[:, v_dim:]
            n2_v = v_h2.square().sum(-1).add(1e-12).sqrt()
            vec_inv = torch.cat(
                (_soft_clip(ns_v, 6.0), _soft_clip(n1_v, 6.0), _soft_clip(n2_v, 6.0), dot_s1, _soft_clip(dot_sg, 6.0)),
                dim=-1,
            )
        else:
            v_h2 = None
            sn2 = None
            vec_inv = torch.cat(
                (_soft_clip(ns_v, 6.0), _soft_clip(n1_v, 6.0), dot_s1, _soft_clip(dot_sg, 6.0)),
                dim=-1,
            )

        if lengths is None or node_ids is None:
            sg = ns.mean(dim=0, keepdim=True).expand_as(ns)
        else:
            sg = _pool_mean(ns, lengths, node_ids)[node_ids]

        s = s + self.s_nbr_proj(sn1) + self.s_glob_proj(sg) + self.s_inv_proj(vec_inv)
        if self.two_hop and self.s_nbr2_proj is not None and sn2 is not None:
            s = s + self.s_nbr2_proj(sn2)
        s = s + self.s_mlp(s)

        gates = 2.0 * torch.tanh(self.vec_gate(s) / 2.0)
        if self.two_hop and v_h2 is not None:
            g_s, g_1, g_2, g_d = gates.chunk(4, dim=-1)
            v_next = v + g_s[..., None] * v_s + g_1[..., None] * v_h1 + g_2[..., None] * v_h2 + g_d[..., None] * v_d
        else:
            g_s, g_1, g_d = gates.chunk(3, dim=-1)
            v_next = v + g_s[..., None] * v_s + g_1[..., None] * v_h1 + g_d[..., None] * v_d
        return s, _radial_soft_clip(v_next, 12.0)


class EquivOptV2(EquivVectorScalarOpt):
    """Drift-free, fused-gather, exact O(3)-equivariant Learned Optimizer.

    Key fixes over Wave-1 EquivVectorScalarOpt:
    1. Single joint backward normalization on ``exp(local_ls) * direction`` (never
       independently amplifying local_ls gradients to unit norm!).
    2. Drift-free per-vertex local scale modes:
       - ``centered``: zero-mean across mesh so geometric-mean step == exp(history.log_scale)
       - ``damped``: strictly ``<= 0`` so eff_scale <= exp(history.log_scale) everywhere (DAT-safe)
       - ``none``: pure global isotropic scale ablation
    3. ``dir_cap = 1.0`` matching Official NeDO's tanh peak bound, preventing single-vertex spikes.
    4. Single fused ``neighbor_mean`` gather per hop (2x fewer graph gathers).
    """

    def __init__(
        self,
        width: int = 48,
        n_vecs: int = 8,
        depth: int = 2,
        two_hop: bool = True,
        local_scale_mode: str = "centered",
        local_scale_cap: float = 2.0,
        dir_cap: float = 1.0,
        initial_scale: float = 1e-4,
    ) -> None:
        if local_scale_mode not in ("centered", "damped", "none"):
            raise ValueError(f"Invalid local_scale_mode: {local_scale_mode!r}")
        super().__init__(
            width=width,
            n_vecs=n_vecs,
            depth=depth,
            local_scale_cap=local_scale_cap,
            dir_cap=dir_cap,
            initial_scale=initial_scale,
        )
        self.two_hop = bool(two_hop)
        self.local_scale_mode = str(local_scale_mode)
        self.blocks = nn.ModuleList(_EquivV2Block(width, n_vecs, two_hop=self.two_hop) for _ in range(depth))
        if self.local_scale_mode == "damped":
            # Start near 0 damping: -cap * sigmoid(-3.0) ~= -0.05 * cap
            nn.init.constant_(self.local_scale_head[-1].bias, -3.0)
        elif self.local_scale_mode == "none":
            self.local_scale_head = None  # type: ignore[assignment]
        self._compiled_infer: Any = None
        self._use_fused: bool = False
        self._fused_cache: dict[tuple[int, int], Any] = {}

    def _compute_local_scale(
        self,
        ns: torch.Tensor,
        lengths: torch.Tensor | None = None,
        node_ids: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        if self.local_scale_mode == "none" or self.local_scale_head is None:
            return None
        raw = self.local_scale_head(ns)
        cap = self.local_scale_cap
        if self.local_scale_mode == "damped":
            return -cap * torch.sigmoid(raw)
        # centered: zero-mean per mesh, bounded in [-cap, +cap]
        bounded = cap * torch.tanh(raw / cap)
        if lengths is None or node_ids is None:
            mean = bounded.mean(dim=0, keepdim=True)
        else:
            mean = _pool_mean(bounded, lengths, node_ids)[node_ids]
        return (bounded - mean).clamp(-cap, cap)

    def _encode_v2(
        self,
        scalars: torch.Tensor,
        vecs: torch.Tensor,
        v_ref: torch.Tensor,
        graph: Any,
        lengths: torch.Tensor | None = None,
        node_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dtype = self.scalar_in[0].weight.dtype
        s = self.scalar_in(scalars.to(dtype))
        v = self.vec_in(vecs.to(dtype).transpose(1, 2)).transpose(1, 2)
        vr = v_ref.to(dtype)
        for block in self.blocks:
            s, v = block(s, v, vr, graph, lengths=lengths, node_ids=node_ids)
        ns = self.out_norm(s)
        coeffs = self.coeff_head(ns)
        raw_dir = (coeffs[..., None] * v).sum(dim=1)
        direction = _radial_soft_clip(raw_dir, self.dir_cap)
        local_ls = self._compute_local_scale(ns, lengths=lengths, node_ids=node_ids)
        scaled_dir = direction if local_ls is None else (local_ls.exp() * direction)
        return ns, scaled_dir

    def _infer_step(
        self,
        gradient: torch.Tensor,
        last_gradient: torch.Tensor,
        last_update: torch.Tensor,
        previous_log_scale: torch.Tensor,
        pinned: torch.Tensor,
        neighbors: torch.Tensor,
        row_ptr: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        from nedo.nn.network import MeshGraph

        mask = pinned[None, :, None]
        raw_g = gradient.detach().masked_fill(mask, 0)
        g_rms = _free_rms_single(raw_g, pinned)
        tiny = torch.finfo(last_update.dtype).tiny
        u_scale = previous_log_scale.exp().clamp_min(tiny)
        scalars, vecs, v_ref = self._build_inputs(
            raw_g[0],
            last_gradient.masked_fill(mask, 0)[0],
            last_update.masked_fill(mask, 0)[0],
            g_rms[0],
            u_scale[0],
        )
        ns, scaled_dir = self._encode_v2(scalars, vecs, v_ref, MeshGraph(neighbors, row_ptr))
        pooled = ns.mean(dim=0, keepdim=True).unsqueeze(0)
        controller = self.scale_controller(pooled)
        log_scale = (previous_log_scale + controller.to(previous_log_scale.dtype)).clamp_min(MIN_LOG_SCALE)
        update = log_scale.exp() * scaled_dir.unsqueeze(0)
        return update, log_scale, raw_g

    def compile_for_inference(self) -> None:
        """Compile the full single-mesh inference step for CUDA-Graph-compatible Inductor fusion."""
        self._compiled_infer = torch.compile(self._infer_step, mode="default")

    def forward(
        self,
        *,
        gradient: torch.Tensor,
        history: Any,
        pinned: torch.Tensor,
        graph: Any,
    ) -> tuple[torch.Tensor, Any]:
        if not self.training and self._use_fused and gradient.is_cuda and gradient.shape[0] == 1:
            key = (int(graph.neighbors.data_ptr()), int(gradient.shape[1]))
            eng = self._fused_cache.get(key)
            if eng is None:
                from research.official_lopt.fused_equiv import FusedEquivV4

                eng = FusedEquivV4(self, graph, int(gradient.shape[1]))
                self._fused_cache[key] = eng
            return eng(gradient=gradient, history=history, pinned=pinned, graph=graph)
        if not self.training and self._compiled_infer is not None:
            update, log_scale, raw_g = self._compiled_infer(
                gradient,
                history.last_gradient,
                history.last_update,
                history.log_scale,
                pinned,
                graph.neighbors,
                graph.row_ptr,
            )
            return update, _make_history(raw_g, update, log_scale)

        mask = pinned[None, :, None]
        raw_g = gradient.detach().masked_fill(mask, 0)
        g_rms = _free_rms_single(raw_g, pinned)
        tiny = torch.finfo(history.last_update.dtype).tiny
        u_scale = history.log_scale.exp().clamp_min(tiny)
        scalars, vecs, v_ref = self._build_inputs(
            raw_g[0],
            history.last_gradient.masked_fill(mask, 0)[0],
            history.last_update.masked_fill(mask, 0)[0],
            g_rms[0],
            u_scale[0],
        )
        ns, scaled_dir = self._encode_v2(scalars, vecs, v_ref, graph)
        scaled_dir = _NormalizeBackward.apply(scaled_dir.unsqueeze(0))
        pooled = ns.mean(dim=0, keepdim=True).unsqueeze(0)
        controller = _NormalizeBackward.apply(self.scale_controller(pooled))
        log_scale = (history.log_scale + controller.to(history.log_scale.dtype)).clamp_min(MIN_LOG_SCALE)
        update = log_scale.exp() * scaled_dir
        return update, _make_history(raw_g, update, log_scale)

    def forward_packed_raw(
        self,
        gradient: torch.Tensor,
        last_gradient: torch.Tensor,
        last_update: torch.Tensor,
        previous_log_scale: torch.Tensor,
        pinned: torch.Tensor,
        lengths: torch.Tensor,
        node_ids: torch.Tensor,
        graph: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mask = pinned[:, None]
        raw_g = gradient.detach().masked_fill(mask, 0)
        g_rms = _free_rms_packed(raw_g, pinned, lengths, node_ids)
        tiny = torch.finfo(last_update.dtype).tiny
        u_scale = previous_log_scale.exp().clamp_min(tiny).squeeze(1)[node_ids]
        scalars, vecs, v_ref = self._build_inputs(
            raw_g,
            last_gradient.masked_fill(mask, 0),
            last_update.masked_fill(mask, 0),
            g_rms,
            u_scale,
        )
        ns, scaled_dir = self._encode_v2(scalars, vecs, v_ref, graph, lengths=lengths, node_ids=node_ids)
        scaled_dir = _NormalizePackedBackward.apply(scaled_dir, lengths, node_ids)
        pooled = _pool_mean(ns, lengths, node_ids)
        controller = _NormalizeBackward.apply(self.scale_controller(pooled[:, None]))
        log_scale = (previous_log_scale + controller.to(previous_log_scale.dtype)).clamp_min(MIN_LOG_SCALE)
        update = log_scale.exp().squeeze(1)[node_ids] * scaled_dir
        return update, log_scale, raw_g


# ---------------------------------------------------------------------------
# 5. EquivOptV3: Overflow-safe, global-feedback, drift-free O(3)-equivariant
# ---------------------------------------------------------------------------


def _global_feedback_single(
    raw_g: torch.Tensor,
    last_g: torch.Tensor,
    last_u: torch.Tensor,
) -> torch.Tensor:
    """4 exact O(3)-invariant, scale-invariant global feedback scalars (1, 1, 4).

    Distinguishes cold start (has_hist=0) from overshoot/gradient explosion
    (has_hist=1, log(||g||/||last_g||) >> 0, cos(g, last_g) < 0) with zero
    extra gradient evaluations and zero traditional algorithms.
    """
    # Normalize each vector field by its own peak before squaring -> zero FP32 overflow even at 1e35!
    g_p = raw_g.abs().amax().clamp_min(1e-30)
    lg_p = last_g.abs().amax().clamp_min(1e-30)
    lu_p = last_u.abs().amax().clamp_min(1e-30)

    g_s = raw_g / g_p
    lg_s = last_g / lg_p
    lu_s = last_u / lu_p

    g_n_s = g_s.square().sum().add(1e-24).sqrt()
    lg_n_s = lg_s.square().sum().add(1e-24).sqrt()
    lu_n_s = lu_s.square().sum().add(1e-24).sqrt()

    has_hist = ((last_u.abs().amax() > 1e-12) & (last_g.abs().amax() > 1e-30)).to(raw_g.dtype)
    log_g_ratio = has_hist * _soft_clip((g_p.log() + g_n_s.log()) - (lg_p.log() + lg_n_s.log()), 6.0)
    cos_g_lg = has_hist * ((g_s * lg_s).sum() / (g_n_s * lg_n_s))

    # Global secant direction alignment cos(g - last_g, last_u)
    dg_p = torch.maximum(g_p, lg_p)
    dg_s = (raw_g / dg_p) - (last_g / dg_p)
    dg_n_s = dg_s.square().sum().add(1e-24).sqrt()
    cos_dg_lu = has_hist * ((dg_s * lu_s).sum() / (dg_n_s * lu_n_s))

    return torch.stack((has_hist, log_g_ratio, cos_g_lg, cos_dg_lu)).view(1, 1, 4)


def _global_feedback_packed(
    raw_g: torch.Tensor,
    last_g: torch.Tensor,
    last_u: torch.Tensor,
    lengths: torch.Tensor,
    node_ids: torch.Tensor,
) -> torch.Tensor:
    """Per-mesh 4 exact O(3)-invariant, scale-invariant global feedback scalars (B, 1, 4)."""
    g_raw_p = torch.segment_reduce(raw_g.abs().amax(-1), "max", lengths=lengths, unsafe=True)
    lg_raw_p = torch.segment_reduce(last_g.abs().amax(-1), "max", lengths=lengths, unsafe=True)
    lu_raw_p = torch.segment_reduce(last_u.abs().amax(-1), "max", lengths=lengths, unsafe=True)

    g_p = g_raw_p.clamp_min(1e-30)
    lg_p = lg_raw_p.clamp_min(1e-30)
    lu_p = lu_raw_p.clamp_min(1e-30)

    g_s = raw_g / g_p[node_ids, None]
    lg_s = last_g / lg_p[node_ids, None]
    lu_s = last_u / lu_p[node_ids, None]

    g_n_s = torch.segment_reduce(g_s.square().sum(-1), "sum", lengths=lengths, unsafe=True).add(1e-24).sqrt()
    lg_n_s = torch.segment_reduce(lg_s.square().sum(-1), "sum", lengths=lengths, unsafe=True).add(1e-24).sqrt()
    lu_n_s = torch.segment_reduce(lu_s.square().sum(-1), "sum", lengths=lengths, unsafe=True).add(1e-24).sqrt()

    has_hist = ((lu_raw_p > 1e-12) & (lg_raw_p > 1e-30)).to(raw_g.dtype)
    log_g_ratio = has_hist * _soft_clip((g_p.log() + g_n_s.log()) - (lg_p.log() + lg_n_s.log()), 6.0)
    dot_g_lg = torch.segment_reduce((g_s * lg_s).sum(-1), "sum", lengths=lengths, unsafe=True)
    cos_g_lg = has_hist * (dot_g_lg / (g_n_s * lg_n_s))

    dg_p = torch.maximum(g_p, lg_p)
    dg_s = (raw_g / dg_p[node_ids, None]) - (last_g / dg_p[node_ids, None])
    dg_n_s = torch.segment_reduce(dg_s.square().sum(-1), "sum", lengths=lengths, unsafe=True).add(1e-24).sqrt()
    dot_dg_lu = torch.segment_reduce((dg_s * lu_s).sum(-1), "sum", lengths=lengths, unsafe=True)
    cos_dg_lu = has_hist * (dot_dg_lu / (dg_n_s * lu_n_s))

    return torch.stack((has_hist, log_g_ratio, cos_g_lg, cos_dg_lu), dim=-1).unsqueeze(1)


class EquivOptV3(EquivOptV2):
    """Overflow-safe, global-feedback, drift-free exact O(3)-equivariant Learned Optimizer.

    Fixes the teapot-random overshoot aliasing discovered in Wave 2:
    1. Overflow-safe peak-normalized norms throughout input feature construction (zero FP32 Inf/NaN
       even at ||g|| ~ 1e35 on scrambled inverted tets).
    2. Feeds 4 exact O(3)-invariant, scale-invariant global feedback scalars
       ``[has_hist, log(||g||/||last_g||), cos(g, last_g), cos(g - last_g, last_u)]``
       directly into ``scale_head`` so the network cleanly distinguishes cold-start ramp-up
       from gradient overshoot without any line search or energy evaluation.
    """

    def __init__(
        self,
        width: int = 48,
        n_vecs: int = 8,
        depth: int = 2,
        two_hop: bool = True,
        local_scale_mode: str = "damped",
        local_scale_cap: float = 2.5,
        dir_cap: float = 1.0,
        initial_scale: float = 1e-4,
    ) -> None:
        super().__init__(
            width=width,
            n_vecs=n_vecs,
            depth=depth,
            two_hop=two_hop,
            local_scale_mode=local_scale_mode,
            local_scale_cap=local_scale_cap,
            dir_cap=dir_cap,
            initial_scale=initial_scale,
        )
        # Upgrade scale_head to read pooled features + 4 global feedback invariants
        self.scale_head = nn.Sequential(nn.Linear(width + 4, width), nn.SiLU(), nn.Linear(width, 1))
        nn.init.zeros_(self.scale_head[-1].weight)
        nn.init.constant_(self.scale_head[-1].bias, math.log(3.0))

    def _build_inputs(
        self,
        raw_g: torch.Tensor,
        last_g: torch.Tensor,
        last_u: torch.Tensor,
        g_rms: torch.Tensor,
        u_scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Overflow-safe exact O(3)-equivariant inputs (never squares unnormalized huge vectors!)
        u_iso = u_scale.mean(dim=-1, keepdim=True)
        g_n = raw_g / g_rms
        lg_n = last_g / g_rms
        lu_n = last_u / u_iso
        dg_n = g_n - lg_n

        v0 = _radial_soft_clip(g_n, 10.0)
        v1 = _radial_soft_clip(lg_n, 10.0)
        v2 = _radial_soft_clip(lu_n, 10.0)
        v3 = _radial_soft_clip(dg_n, 10.0)
        vecs = torch.stack((v0, v1, v2, v3), dim=1)

        # Safe unit vectors & log norms via peak-normalized norms (zero FP32 overflow at 1e35!)
        n0 = _safe_vec_norm(g_n).clamp_min(1e-12)
        n1 = _safe_vec_norm(lg_n).clamp_min(1e-12)
        n2 = _safe_vec_norm(lu_n).clamp_min(1e-12)
        n3 = _safe_vec_norm(dg_n).clamp_min(1e-12)

        u0 = g_n / n0
        u1 = lg_n / n1
        u2 = lu_n / n2
        u3 = dg_n / n3

        m0 = v0.square().sum(-1, keepdim=True).add(1e-12).sqrt()
        m1 = v1.square().sum(-1, keepdim=True).add(1e-12).sqrt()
        m2 = v2.square().sum(-1, keepdim=True).add(1e-12).sqrt()
        m3 = v3.square().sum(-1, keepdim=True).add(1e-12).sqrt()

        l0 = _soft_clip(n0.log(), 6.0)
        l1 = _soft_clip(n1.log(), 6.0)
        l2 = _soft_clip(n2.log(), 6.0)
        l3 = _soft_clip(n3.log(), 6.0)
        l_sec = _soft_clip((n3.log() - (n2 + 1e-4).log()), 6.0)

        c01 = (u0 * u1).sum(-1, keepdim=True)
        c02 = (u0 * u2).sum(-1, keepdim=True)
        c03 = (u0 * u3).sum(-1, keepdim=True)
        c12 = (u1 * u2).sum(-1, keepdim=True)
        c13 = (u1 * u3).sum(-1, keepdim=True)
        c23 = (u2 * u3).sum(-1, keepdim=True)

        scalars = torch.cat((l0, l1, l2, l3, l_sec, m0, m1, m2, m3, c01, c02, c03, c12, c13, c23), dim=-1)
        return scalars, vecs, v0

    def _infer_step(
        self,
        gradient: torch.Tensor,
        last_gradient: torch.Tensor,
        last_update: torch.Tensor,
        previous_log_scale: torch.Tensor,
        pinned: torch.Tensor,
        neighbors: torch.Tensor,
        row_ptr: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        from nedo.nn.network import MeshGraph

        mask = pinned[None, :, None]
        raw_g = gradient.detach().masked_fill(mask, 0)
        lg = last_gradient.masked_fill(mask, 0)
        lu = last_update.masked_fill(mask, 0)
        g_rms = _free_rms_single(raw_g, pinned)
        tiny = torch.finfo(last_update.dtype).tiny
        u_scale = previous_log_scale.exp().clamp_min(tiny)
        scalars, vecs, v_ref = self._build_inputs(raw_g[0], lg[0], lu[0], g_rms[0], u_scale[0])
        ns, scaled_dir = self._encode_v2(scalars, vecs, v_ref, MeshGraph(neighbors, row_ptr))
        pooled = ns.mean(dim=0, keepdim=True).unsqueeze(0)
        fb = _global_feedback_single(raw_g[0], lg[0], lu[0]).to(pooled.dtype)
        controller = self.scale_controller(torch.cat((pooled, fb), dim=-1))
        log_scale = (previous_log_scale + controller.to(previous_log_scale.dtype)).clamp_min(MIN_LOG_SCALE)
        update = log_scale.exp() * scaled_dir.unsqueeze(0)
        return update, log_scale, raw_g

    def forward(
        self,
        *,
        gradient: torch.Tensor,
        history: Any,
        pinned: torch.Tensor,
        graph: Any,
    ) -> tuple[torch.Tensor, Any]:
        if not self.training and self._use_fused and gradient.is_cuda and gradient.shape[0] == 1:
            key = (int(graph.neighbors.data_ptr()), int(gradient.shape[1]))
            eng = self._fused_cache.get(key)
            if eng is None:
                from research.official_lopt.fused_equiv import FusedEquivV4

                eng = FusedEquivV4(self, graph, int(gradient.shape[1]))
                self._fused_cache[key] = eng
            return eng(gradient=gradient, history=history, pinned=pinned, graph=graph)
        if not self.training and self._compiled_infer is not None:
            update, log_scale, raw_g = self._compiled_infer(
                gradient,
                history.last_gradient,
                history.last_update,
                history.log_scale,
                pinned,
                graph.neighbors,
                graph.row_ptr,
            )
            return update, _make_history(raw_g, update, log_scale)

        mask = pinned[None, :, None]
        raw_g = gradient.detach().masked_fill(mask, 0)
        lg = history.last_gradient.masked_fill(mask, 0)
        lu = history.last_update.masked_fill(mask, 0)
        g_rms = _free_rms_single(raw_g, pinned)
        tiny = torch.finfo(history.last_update.dtype).tiny
        u_scale = history.log_scale.exp().clamp_min(tiny)
        scalars, vecs, v_ref = self._build_inputs(raw_g[0], lg[0], lu[0], g_rms[0], u_scale[0])
        ns, scaled_dir = self._encode_v2(scalars, vecs, v_ref, graph)
        scaled_dir = _NormalizeBackward.apply(scaled_dir.unsqueeze(0))
        pooled = ns.mean(dim=0, keepdim=True).unsqueeze(0)
        fb = _global_feedback_single(raw_g[0], lg[0], lu[0]).to(pooled.dtype)
        controller = _NormalizeBackward.apply(self.scale_controller(torch.cat((pooled, fb), dim=-1)))
        log_scale = (history.log_scale + controller.to(history.log_scale.dtype)).clamp_min(MIN_LOG_SCALE)
        update = log_scale.exp() * scaled_dir
        return update, _make_history(raw_g, update, log_scale)

    def forward_packed_raw(
        self,
        gradient: torch.Tensor,
        last_gradient: torch.Tensor,
        last_update: torch.Tensor,
        previous_log_scale: torch.Tensor,
        pinned: torch.Tensor,
        lengths: torch.Tensor,
        node_ids: torch.Tensor,
        graph: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mask = pinned[:, None]
        raw_g = gradient.detach().masked_fill(mask, 0)
        lg = last_gradient.masked_fill(mask, 0)
        lu = last_update.masked_fill(mask, 0)
        g_rms = _free_rms_packed(raw_g, pinned, lengths, node_ids)
        tiny = torch.finfo(last_update.dtype).tiny
        u_scale = previous_log_scale.exp().clamp_min(tiny).squeeze(1)[node_ids]
        scalars, vecs, v_ref = self._build_inputs(raw_g, lg, lu, g_rms, u_scale)
        ns, scaled_dir = self._encode_v2(scalars, vecs, v_ref, graph, lengths=lengths, node_ids=node_ids)
        scaled_dir = _NormalizePackedBackward.apply(scaled_dir, lengths, node_ids)
        pooled = _pool_mean(ns, lengths, node_ids)[:, None]
        fb = _global_feedback_packed(raw_g, lg, lu, lengths, node_ids).to(pooled.dtype)
        controller = _NormalizeBackward.apply(self.scale_controller(torch.cat((pooled, fb), dim=-1)))
        log_scale = (previous_log_scale + controller.to(previous_log_scale.dtype)).clamp_min(MIN_LOG_SCALE)
        update = log_scale.exp().squeeze(1)[node_ids] * scaled_dir
        return update, log_scale, raw_g


# ---------------------------------------------------------------------------
# 6. EquivOptV4: RMS-Direction-Normalized O(3)-equivariant (eliminates log_scale inflation!)
# ---------------------------------------------------------------------------


class EquivOptV4(EquivOptV3):
    """Exact O(3)-equivariant Learned Optimizer with free-vertex RMS direction normalization.

    Fixes the Frame-1 log_scale inflation discovered on ``teapot-random``:
    Normalizing ``raw_dir`` by its free-vertex RMS before radial clipping guarantees
    that ``rms(direction) ~ O(1)`` and ``max(||direction_i||) <= dir_cap`` at every
    step, so ``exp(history.log_scale)`` always matches the true physical RMS step size
    and cannot inflate 10x to compensate for tiny raw vector outputs.
    """

    def __init__(
        self,
        width: int = 48,
        n_vecs: int = 8,
        depth: int = 2,
        two_hop: bool = True,
        local_scale_mode: str = "damped",
        local_scale_cap: float = 2.5,
        dir_cap: float = 1.0,
        initial_scale: float = 1e-4,
        post_rms: bool = False,
    ) -> None:
        super().__init__(
            width=width,
            n_vecs=n_vecs,
            depth=depth,
            two_hop=two_hop,
            local_scale_mode=local_scale_mode,
            local_scale_cap=local_scale_cap,
            dir_cap=dir_cap,
            initial_scale=initial_scale,
        )
        self.post_rms = bool(post_rms)
        # Learnable descent anchor so step-0 starts as a clean unit-RMS descent direction
        self.grad_skip = nn.Parameter(torch.tensor(-0.1, dtype=torch.float32))
        self._use_fused: bool = False
        self._fused_cache: dict[tuple[int, int], Any] = {}

    def enable_fused_inference(self) -> bool:
        """Enable the hand-tuned 4-stage FusedEquivV4 Triton pipeline when supported."""
        from research.official_lopt.fused_equiv import FusedEquivV4

        if FusedEquivV4.supports(self):
            self._use_fused = True
            self._fused_cache.clear()
            return True
        return False

    def _encode_v4(
        self,
        scalars: torch.Tensor,
        vecs: torch.Tensor,
        v_ref: torch.Tensor,
        pinned: torch.Tensor,
        graph: Any,
        lengths: torch.Tensor | None = None,
        node_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dtype = self.scalar_in[0].weight.dtype
        s = self.scalar_in(scalars.to(dtype))
        v = self.vec_in(vecs.to(dtype).transpose(1, 2)).transpose(1, 2)
        vr = v_ref.to(dtype)
        for block in self.blocks:
            s, v = block(s, v, vr, graph, lengths=lengths, node_ids=node_ids)
        ns = self.out_norm(s)
        coeffs = self.coeff_head(ns)
        raw_dir = (coeffs[..., None] * v).sum(dim=1) + self.grad_skip.to(dtype) * vr
        raw_dir = raw_dir.masked_fill(pinned[:, None], 0)
        local_ls = self._compute_local_scale(ns, lengths=lengths, node_ids=node_ids)

        if self.post_rms and local_ls is not None:
            # Apply local preconditioning BEFORE RMS normalization so exp(log_scale) ALWAYS
            # equals true RMS step size (zero log_scale inflation loophole!).
            pre_dir = local_ls.exp() * raw_dir
            if lengths is None or node_ids is None:
                d_rms = _free_rms_single(pre_dir.unsqueeze(0), pinned)[0].clamp_min(1e-6)
            else:
                d_rms = _free_rms_packed(pre_dir, pinned, lengths, node_ids).clamp_min(1e-6)
            scaled_dir = _radial_soft_clip(pre_dir / d_rms, self.dir_cap)
            return ns, scaled_dir

        # Free-vertex RMS normalization (exact O(3)-equivariant!) locks exp(log_scale) to true RMS step size
        if lengths is None or node_ids is None:
            d_rms = _free_rms_single(raw_dir.unsqueeze(0), pinned)[0].clamp_min(1e-6)
        else:
            d_rms = _free_rms_packed(raw_dir, pinned, lengths, node_ids).clamp_min(1e-6)
        direction = _radial_soft_clip(raw_dir / d_rms, self.dir_cap)
        scaled_dir = direction if local_ls is None else (local_ls.exp() * direction)
        return ns, scaled_dir

    def _infer_step(
        self,
        gradient: torch.Tensor,
        last_gradient: torch.Tensor,
        last_update: torch.Tensor,
        previous_log_scale: torch.Tensor,
        pinned: torch.Tensor,
        neighbors: torch.Tensor,
        row_ptr: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        from nedo.nn.network import MeshGraph

        mask = pinned[None, :, None]
        raw_g = gradient.detach().masked_fill(mask, 0)
        lg = last_gradient.masked_fill(mask, 0)
        lu = last_update.masked_fill(mask, 0)
        g_rms = _free_rms_single(raw_g, pinned)
        tiny = torch.finfo(last_update.dtype).tiny
        u_scale = previous_log_scale.exp().clamp_min(tiny)
        scalars, vecs, v_ref = self._build_inputs(raw_g[0], lg[0], lu[0], g_rms[0], u_scale[0])
        ns, scaled_dir = self._encode_v4(scalars, vecs, v_ref, pinned, MeshGraph(neighbors, row_ptr))
        pooled = ns.mean(dim=0, keepdim=True).unsqueeze(0)
        fb = _global_feedback_single(raw_g[0], lg[0], lu[0]).to(pooled.dtype)
        controller = self.scale_controller(torch.cat((pooled, fb), dim=-1))
        log_scale = (previous_log_scale + controller.to(previous_log_scale.dtype)).clamp_min(MIN_LOG_SCALE)
        update = log_scale.exp() * scaled_dir.unsqueeze(0)
        return update, log_scale, raw_g

    def forward(
        self,
        *,
        gradient: torch.Tensor,
        history: Any,
        pinned: torch.Tensor,
        graph: Any,
    ) -> tuple[torch.Tensor, Any]:
        if not self.training and self._use_fused and gradient.is_cuda and gradient.shape[0] == 1:
            key = (int(graph.neighbors.data_ptr()), int(gradient.shape[1]))
            eng = self._fused_cache.get(key)
            if eng is None:
                from research.official_lopt.fused_equiv import FusedEquivV4

                eng = FusedEquivV4(self, graph, int(gradient.shape[1]))
                self._fused_cache[key] = eng
            return eng(gradient=gradient, history=history, pinned=pinned, graph=graph)
        if not self.training and self._compiled_infer is not None:
            update, log_scale, raw_g = self._compiled_infer(
                gradient,
                history.last_gradient,
                history.last_update,
                history.log_scale,
                pinned,
                graph.neighbors,
                graph.row_ptr,
            )
            return update, _make_history(raw_g, update, log_scale)

        mask = pinned[None, :, None]
        raw_g = gradient.detach().masked_fill(mask, 0)
        lg = history.last_gradient.masked_fill(mask, 0)
        lu = history.last_update.masked_fill(mask, 0)
        g_rms = _free_rms_single(raw_g, pinned)
        tiny = torch.finfo(history.last_update.dtype).tiny
        u_scale = history.log_scale.exp().clamp_min(tiny)
        scalars, vecs, v_ref = self._build_inputs(raw_g[0], lg[0], lu[0], g_rms[0], u_scale[0])
        ns, scaled_dir = self._encode_v4(scalars, vecs, v_ref, pinned, graph)
        scaled_dir = _NormalizeBackward.apply(scaled_dir.unsqueeze(0))
        pooled = ns.mean(dim=0, keepdim=True).unsqueeze(0)
        fb = _global_feedback_single(raw_g[0], lg[0], lu[0]).to(pooled.dtype)
        controller = _NormalizeBackward.apply(self.scale_controller(torch.cat((pooled, fb), dim=-1)))
        log_scale = (history.log_scale + controller.to(history.log_scale.dtype)).clamp_min(MIN_LOG_SCALE)
        update = log_scale.exp() * scaled_dir
        return update, _make_history(raw_g, update, log_scale)

    def forward_packed_raw(
        self,
        gradient: torch.Tensor,
        last_gradient: torch.Tensor,
        last_update: torch.Tensor,
        previous_log_scale: torch.Tensor,
        pinned: torch.Tensor,
        lengths: torch.Tensor,
        node_ids: torch.Tensor,
        graph: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mask = pinned[:, None]
        raw_g = gradient.detach().masked_fill(mask, 0)
        lg = last_gradient.masked_fill(mask, 0)
        lu = last_update.masked_fill(mask, 0)
        g_rms = _free_rms_packed(raw_g, pinned, lengths, node_ids)
        tiny = torch.finfo(last_update.dtype).tiny
        u_scale = previous_log_scale.exp().clamp_min(tiny).squeeze(1)[node_ids]
        scalars, vecs, v_ref = self._build_inputs(raw_g, lg, lu, g_rms, u_scale)
        ns, scaled_dir = self._encode_v4(scalars, vecs, v_ref, pinned, graph, lengths=lengths, node_ids=node_ids)
        scaled_dir = _NormalizePackedBackward.apply(scaled_dir, lengths, node_ids)
        pooled = _pool_mean(ns, lengths, node_ids)[:, None]
        fb = _global_feedback_packed(raw_g, lg, lu, lengths, node_ids).to(pooled.dtype)
        controller = _NormalizeBackward.apply(self.scale_controller(torch.cat((pooled, fb), dim=-1)))
        log_scale = (previous_log_scale + controller.to(previous_log_scale.dtype)).clamp_min(MIN_LOG_SCALE)
        update = log_scale.exp().squeeze(1)[node_ids] * scaled_dir
        return update, log_scale, raw_g


# ---------------------------------------------------------------------------
# 7. EquivOptV5: Anisotropic Curvature-Projected O(3)-Equivariant + 6-Scalar Unaliased Feedback
# ---------------------------------------------------------------------------


def _global_feedback_v5_single(
    raw_g: torch.Tensor,
    last_g: torch.Tensor,
    last_u: torch.Tensor,
) -> torch.Tensor:
    """6 exact O(3)-invariant, scale-invariant, overflow-safe global feedback scalars (1, 1, 6).

    Adds ``log(||dg|| / ||last_g||)`` (eliminating tiny-step vs 2x-overshoot aliasing where
    ``||g|| == ||last_g||``) and ``cos(g, last_u)`` (exact 1D step-optimality residual).
    """
    g_p = raw_g.abs().amax().clamp_min(1e-30)
    lg_p = last_g.abs().amax().clamp_min(1e-30)
    lu_p = last_u.abs().amax().clamp_min(1e-30)

    g_s = raw_g / g_p
    lg_s = last_g / lg_p
    lu_s = last_u / lu_p

    g_n_s = g_s.square().sum().add(1e-24).sqrt()
    lg_n_s = lg_s.square().sum().add(1e-24).sqrt()
    lu_n_s = lu_s.square().sum().add(1e-24).sqrt()

    has_hist = ((last_u.abs().amax() > 1e-12) & (last_g.abs().amax() > 1e-30)).to(raw_g.dtype)
    log_g_ratio = has_hist * _soft_clip((g_p.log() + g_n_s.log()) - (lg_p.log() + lg_n_s.log()), 6.0)
    cos_g_lg = has_hist * ((g_s * lg_s).sum() / (g_n_s * lg_n_s))
    cos_g_lu = has_hist * ((g_s * lu_s).sum() / (g_n_s * lu_n_s))

    # Overflow-safe difference: pre-scale by max(g_p, lg_p) before subtracting (immune to ±2e38!)
    ref_p = torch.maximum(g_p, lg_p)
    dg_r = (raw_g / ref_p) - (last_g / ref_p)
    dg_rp = dg_r.abs().amax().clamp_min(1e-30)
    dg_s = dg_r / dg_rp
    dg_n_s = dg_s.square().sum().add(1e-24).sqrt()
    log_dg_ratio = has_hist * _soft_clip(
        (ref_p.log() + dg_rp.log() + dg_n_s.log()) - (lg_p.log() + lg_n_s.log()), 6.0
    )
    cos_dg_lu = has_hist * ((dg_s * lu_s).sum() / (dg_n_s * lu_n_s))

    return torch.stack((has_hist, log_g_ratio, log_dg_ratio, cos_g_lg, cos_dg_lu, cos_g_lu)).view(1, 1, 6)


def _global_feedback_v5_packed(
    raw_g: torch.Tensor,
    last_g: torch.Tensor,
    last_u: torch.Tensor,
    lengths: torch.Tensor,
    node_ids: torch.Tensor,
) -> torch.Tensor:
    """Per-mesh 6 exact O(3)-invariant, scale-invariant global feedback scalars (B, 1, 6)."""
    g_raw_p = torch.segment_reduce(raw_g.abs().amax(-1), "max", lengths=lengths, unsafe=True)
    lg_raw_p = torch.segment_reduce(last_g.abs().amax(-1), "max", lengths=lengths, unsafe=True)
    lu_raw_p = torch.segment_reduce(last_u.abs().amax(-1), "max", lengths=lengths, unsafe=True)

    g_p = g_raw_p.clamp_min(1e-30)
    lg_p = lg_raw_p.clamp_min(1e-30)
    lu_p = lu_raw_p.clamp_min(1e-30)

    g_s = raw_g / g_p[node_ids, None]
    lg_s = last_g / lg_p[node_ids, None]
    lu_s = last_u / lu_p[node_ids, None]

    g_n_s = torch.segment_reduce(g_s.square().sum(-1), "sum", lengths=lengths, unsafe=True).add(1e-24).sqrt()
    lg_n_s = torch.segment_reduce(lg_s.square().sum(-1), "sum", lengths=lengths, unsafe=True).add(1e-24).sqrt()
    lu_n_s = torch.segment_reduce(lu_s.square().sum(-1), "sum", lengths=lengths, unsafe=True).add(1e-24).sqrt()

    has_hist = ((lu_raw_p > 1e-12) & (lg_raw_p > 1e-30)).to(raw_g.dtype)
    log_g_ratio = has_hist * _soft_clip((g_p.log() + g_n_s.log()) - (lg_p.log() + lg_n_s.log()), 6.0)
    dot_g_lg = torch.segment_reduce((g_s * lg_s).sum(-1), "sum", lengths=lengths, unsafe=True)
    cos_g_lg = has_hist * (dot_g_lg / (g_n_s * lg_n_s))
    dot_g_lu = torch.segment_reduce((g_s * lu_s).sum(-1), "sum", lengths=lengths, unsafe=True)
    cos_g_lu = has_hist * (dot_g_lu / (g_n_s * lu_n_s))

    # Overflow-safe difference: pre-scale by max(g_p, lg_p) before subtracting (immune to ±2e38!)
    ref_p = torch.maximum(g_p, lg_p)
    dg_r = (raw_g / ref_p[node_ids, None]) - (last_g / ref_p[node_ids, None])
    dg_rp = torch.segment_reduce(dg_r.abs().amax(-1), "max", lengths=lengths, unsafe=True).clamp_min(1e-30)
    dg_s = dg_r / dg_rp[node_ids, None]
    dg_n_s = torch.segment_reduce(dg_s.square().sum(-1), "sum", lengths=lengths, unsafe=True).add(1e-24).sqrt()
    log_dg_ratio = has_hist * _soft_clip(
        (ref_p.log() + dg_rp.log() + dg_n_s.log()) - (lg_p.log() + lg_n_s.log()), 6.0
    )
    dot_dg_lu = torch.segment_reduce((dg_s * lu_s).sum(-1), "sum", lengths=lengths, unsafe=True)
    cos_dg_lu = has_hist * (dot_dg_lu / (dg_n_s * lu_n_s))

    return torch.stack((has_hist, log_g_ratio, log_dg_ratio, cos_g_lg, cos_dg_lu, cos_g_lu), dim=-1).unsqueeze(1)


class EquivOptV5(EquivOptV4):
    """Anisotropic curvature-projected, unaliased-feedback O(3)-equivariant Learned Optimizer.

    Upgrades EquivOptV4 with two physically motivated, zero-traditional-algorithm signals:
    1. 7-vector exact O(3)-equivariant input basis adding:
       - ``v4 = (v0 · u_dg) u_dg``: stiff-curvature / contact-normal projection of gradient
         (linearly spans both stiff normal ``g_||`` and soft tangent ``g_perp = g - g_||``)
       - ``v5 = (v0 · u_lu) u_lu``: last-step-aligned projection for oscillation cancellation
       - ``v6 = log(1 + ||g_n||) * u_g``: log-compressed gradient preventing high-stiffness
         contact spikes from drowning out soft neighbors during graph diffusion.
    2. 6-scalar unaliased global feedback adding ``log(||dg|| / ||last_g||)`` and
       ``cos(g, last_u)`` to cleanly separate undershoot, optimal step, and 2x overshoot.
    """

    def __init__(
        self,
        width: int = 48,
        n_vecs: int = 8,
        depth: int = 2,
        two_hop: bool = True,
        local_scale_mode: str = "damped",
        local_scale_cap: float = 2.5,
        dir_cap: float = 1.0,
        initial_scale: float = 1e-4,
        post_rms: bool = False,
    ) -> None:
        super().__init__(
            width=width,
            n_vecs=n_vecs,
            depth=depth,
            two_hop=two_hop,
            local_scale_mode=local_scale_mode,
            local_scale_cap=local_scale_cap,
            dir_cap=dir_cap,
            initial_scale=initial_scale,
            post_rms=post_rms,
        )
        # 7 input vectors -> n_vecs (no bias -> exact O(3) equivariant)
        self.vec_in = nn.Linear(7, n_vecs, bias=False)
        # 6 unaliased global feedback scalars into scale_head
        self.scale_head = nn.Sequential(nn.Linear(width + 6, width), nn.SiLU(), nn.Linear(width, 1))
        nn.init.zeros_(self.scale_head[-1].weight)
        nn.init.constant_(self.scale_head[-1].bias, math.log(3.0))

    def _build_inputs(
        self,
        raw_g: torch.Tensor,
        last_g: torch.Tensor,
        last_u: torch.Tensor,
        g_rms: torch.Tensor,
        u_scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u_iso = u_scale.mean(dim=-1, keepdim=True)
        g_n = raw_g / g_rms
        lg_n = last_g / g_rms
        lu_n = last_u / u_iso
        dg_n = g_n - lg_n

        v0 = _radial_soft_clip(g_n, 10.0)
        v1 = _radial_soft_clip(lg_n, 10.0)
        v2 = _radial_soft_clip(lu_n, 10.0)
        v3 = _radial_soft_clip(dg_n, 10.0)

        n0 = _safe_vec_norm(g_n).clamp_min(1e-12)
        n1 = _safe_vec_norm(lg_n).clamp_min(1e-12)
        n2 = _safe_vec_norm(lu_n).clamp_min(1e-12)
        n3 = _safe_vec_norm(dg_n).clamp_min(1e-12)

        u0 = g_n / n0
        u1 = lg_n / n1
        u2 = lu_n / n2
        u3 = dg_n / n3

        # Exact O(3)-equivariant anisotropic curvature & step projections + log-compressed gradient
        v4 = (v0 * u3).sum(-1, keepdim=True) * u3
        v5 = (v0 * u2).sum(-1, keepdim=True) * u2
        v6 = u0 * (1.0 + n0).log().clamp_max(6.0)
        vecs = torch.stack((v0, v1, v2, v3, v4, v5, v6), dim=1)

        m0 = v0.square().sum(-1, keepdim=True).add(1e-12).sqrt()
        m1 = v1.square().sum(-1, keepdim=True).add(1e-12).sqrt()
        m2 = v2.square().sum(-1, keepdim=True).add(1e-12).sqrt()
        m3 = v3.square().sum(-1, keepdim=True).add(1e-12).sqrt()

        l0 = _soft_clip(n0.log(), 6.0)
        l1 = _soft_clip(n1.log(), 6.0)
        l2 = _soft_clip(n2.log(), 6.0)
        l3 = _soft_clip(n3.log(), 6.0)
        l_sec = _soft_clip((n3.log() - (n2 + 1e-4).log()), 6.0)

        c01 = (u0 * u1).sum(-1, keepdim=True)
        c02 = (u0 * u2).sum(-1, keepdim=True)
        c03 = (u0 * u3).sum(-1, keepdim=True)
        c12 = (u1 * u2).sum(-1, keepdim=True)
        c13 = (u1 * u3).sum(-1, keepdim=True)
        c23 = (u2 * u3).sum(-1, keepdim=True)

        scalars = torch.cat((l0, l1, l2, l3, l_sec, m0, m1, m2, m3, c01, c02, c03, c12, c13, c23), dim=-1)
        return scalars, vecs, v0

    def _infer_step(
        self,
        gradient: torch.Tensor,
        last_gradient: torch.Tensor,
        last_update: torch.Tensor,
        previous_log_scale: torch.Tensor,
        pinned: torch.Tensor,
        neighbors: torch.Tensor,
        row_ptr: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        from nedo.nn.network import MeshGraph

        mask = pinned[None, :, None]
        raw_g = gradient.detach().masked_fill(mask, 0)
        lg = last_gradient.masked_fill(mask, 0)
        lu = last_update.masked_fill(mask, 0)
        g_rms = _free_rms_single(raw_g, pinned)
        tiny = torch.finfo(last_update.dtype).tiny
        u_scale = previous_log_scale.exp().clamp_min(tiny)
        scalars, vecs, v_ref = self._build_inputs(raw_g[0], lg[0], lu[0], g_rms[0], u_scale[0])
        ns, scaled_dir = self._encode_v4(scalars, vecs, v_ref, pinned, MeshGraph(neighbors, row_ptr))
        pooled = ns.mean(dim=0, keepdim=True).unsqueeze(0)
        fb = _global_feedback_v5_single(raw_g[0], lg[0], lu[0]).to(pooled.dtype)
        controller = self.scale_controller(torch.cat((pooled, fb), dim=-1))
        log_scale = (previous_log_scale + controller.to(previous_log_scale.dtype)).clamp_min(MIN_LOG_SCALE)
        update = log_scale.exp() * scaled_dir.unsqueeze(0)
        return update, log_scale, raw_g

    def forward(
        self,
        *,
        gradient: torch.Tensor,
        history: Any,
        pinned: torch.Tensor,
        graph: Any,
    ) -> tuple[torch.Tensor, Any]:
        if not self.training and self._compiled_infer is not None:
            update, log_scale, raw_g = self._compiled_infer(
                gradient,
                history.last_gradient,
                history.last_update,
                history.log_scale,
                pinned,
                graph.neighbors,
                graph.row_ptr,
            )
            return update, _make_history(raw_g, update, log_scale)

        mask = pinned[None, :, None]
        raw_g = gradient.detach().masked_fill(mask, 0)
        lg = history.last_gradient.masked_fill(mask, 0)
        lu = history.last_update.masked_fill(mask, 0)
        g_rms = _free_rms_single(raw_g, pinned)
        tiny = torch.finfo(history.last_update.dtype).tiny
        u_scale = history.log_scale.exp().clamp_min(tiny)
        scalars, vecs, v_ref = self._build_inputs(raw_g[0], lg[0], lu[0], g_rms[0], u_scale[0])
        ns, scaled_dir = self._encode_v4(scalars, vecs, v_ref, pinned, graph)
        scaled_dir = _NormalizeBackward.apply(scaled_dir.unsqueeze(0))
        pooled = ns.mean(dim=0, keepdim=True).unsqueeze(0)
        fb = _global_feedback_v5_single(raw_g[0], lg[0], lu[0]).to(pooled.dtype)
        controller = _NormalizeBackward.apply(self.scale_controller(torch.cat((pooled, fb), dim=-1)))
        log_scale = (history.log_scale + controller.to(history.log_scale.dtype)).clamp_min(MIN_LOG_SCALE)
        update = log_scale.exp() * scaled_dir
        return update, _make_history(raw_g, update, log_scale)

    def forward_packed_raw(
        self,
        gradient: torch.Tensor,
        last_gradient: torch.Tensor,
        last_update: torch.Tensor,
        previous_log_scale: torch.Tensor,
        pinned: torch.Tensor,
        lengths: torch.Tensor,
        node_ids: torch.Tensor,
        graph: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mask = pinned[:, None]
        raw_g = gradient.detach().masked_fill(mask, 0)
        lg = last_gradient.masked_fill(mask, 0)
        lu = last_update.masked_fill(mask, 0)
        g_rms = _free_rms_packed(raw_g, pinned, lengths, node_ids)
        tiny = torch.finfo(last_update.dtype).tiny
        u_scale = previous_log_scale.exp().clamp_min(tiny).squeeze(1)[node_ids]
        scalars, vecs, v_ref = self._build_inputs(raw_g, lg, lu, g_rms, u_scale)
        ns, scaled_dir = self._encode_v4(scalars, vecs, v_ref, pinned, graph, lengths=lengths, node_ids=node_ids)
        scaled_dir = _NormalizePackedBackward.apply(scaled_dir, lengths, node_ids)
        pooled = _pool_mean(ns, lengths, node_ids)[:, None]
        fb = _global_feedback_v5_packed(raw_g, lg, lu, lengths, node_ids).to(pooled.dtype)
        controller = _NormalizeBackward.apply(self.scale_controller(torch.cat((pooled, fb), dim=-1)))
        log_scale = (previous_log_scale + controller.to(previous_log_scale.dtype)).clamp_min(MIN_LOG_SCALE)
        update = log_scale.exp().squeeze(1)[node_ids] * scaled_dir
        return update, log_scale, raw_g


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


def build_model(arch: str, **kwargs: Any) -> nn.Module:
    if arch == "official":
        from nedo.nn.network import LearnedOptimizer

        return LearnedOptimizer(**kwargs)
    if arch == "local_scale_gnn":
        return LocalScaleGlobalGNN(**kwargs)
    if arch == "equiv_opt":
        return EquivVectorScalarOpt(**kwargs)
    if arch == "equiv_multihop":
        return EquivMultiHopOpt(**kwargs)
    if arch == "equiv_v2":
        return EquivOptV2(**kwargs)
    if arch == "equiv_v3":
        return EquivOptV3(**kwargs)
    if arch == "equiv_v4":
        return EquivOptV4(**kwargs)
    if arch == "equiv_v5":
        return EquivOptV5(**kwargs)
    raise ValueError(f"Unknown architecture: {arch!r}")


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
