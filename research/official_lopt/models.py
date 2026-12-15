"""Minimal O(3)-equivariant optimizer for NeDO's single and packed mesh interfaces."""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

MIN_LOG_SCALE = -20.0


def _soft_clip(x: torch.Tensor, limit: float = 10.0) -> torch.Tensor:
    return limit * torch.tanh(x / limit)


def _radial_soft_clip(v: torch.Tensor, limit: float = 10.0) -> torch.Tensor:
    """Overflow-safe exact O(3)-equivariant soft radial clip with exact unit gradient at v == 0."""
    scale_c = v.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
    vs = v / scale_c
    norm_s = vs.square().sum(dim=-1, keepdim=True).add(1e-24).sqrt()
    # A finite FP32 vector can have an unrepresentable norm. Keep the
    # direction in scaled coordinates. tanh is saturated well before 32.
    arg = (scale_c.clamp_max(max(1.0, 32.0 * limit)) / limit) * norm_s
    return vs * ((limit * torch.tanh(arg)) / norm_s)


def _history_ratio(value: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Keep FP32 history features finite even when the current field vanishes."""
    peak = value.detach().abs().amax(-1, keepdim=True).clamp_min(1.0)
    scaled_norm = (value / peak).square().sum(-1, keepdim=True).add(1e-24).sqrt()
    # Bound the ratio by its radial norm, not a component-wise cutoff.
    return value / torch.maximum(scale, (peak * 1e-30) * scaled_norm)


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


def _make_history(raw_gradient: torch.Tensor, update: torch.Tensor, log_scale: torch.Tensor) -> Any:
    from nedo.state import History

    return History(raw_gradient, update, log_scale)


def _init_history(positions: torch.Tensor, initial_scale: float) -> Any:
    from nedo.state import History

    return History.zeros(positions, initial_scale)


class _EquivBlock(nn.Module):
    """Gather vector and scalar features together in one hop."""

    def __init__(self, width: int, n_vecs: int) -> None:
        super().__init__()
        self.n_vecs = n_vecs

        self.vec_self = nn.Linear(n_vecs, n_vecs, bias=False)
        self.vec_nbr = nn.Linear(n_vecs, n_vecs, bias=False)
        self.s_norm = nn.LayerNorm(width)
        self.s_nbr_proj = nn.Linear(width, width)
        self.s_glob_proj = nn.Linear(width, width)
        n_inv = 4 * n_vecs
        self.s_inv_proj = nn.Linear(n_inv, width)
        self.s_mlp = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 2 * width),
            nn.SiLU(),
            nn.Linear(2 * width, width),
        )
        self.vec_gate = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3 * n_vecs))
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

        vec_inv = torch.cat(
            (_soft_clip(ns_v, 6.0), _soft_clip(n1_v, 6.0), dot_s1, _soft_clip(dot_sg, 6.0)), dim=-1
        )

        if lengths is None or node_ids is None:
            sg = ns.mean(dim=0, keepdim=True).expand_as(ns)
        else:
            sg = _pool_mean(ns, lengths, node_ids)[node_ids]

        s = s + self.s_nbr_proj(sn1) + self.s_glob_proj(sg) + self.s_inv_proj(vec_inv)
        s = s + self.s_mlp(s)

        gates = 2.0 * torch.tanh(self.vec_gate(s) / 2.0)
        g_s, g_1, g_d = gates.chunk(3, dim=-1)
        v_next = v + g_s[..., None] * v_s + g_1[..., None] * v_h1 + g_d[..., None] * v_d
        return s, _radial_soft_clip(v_next, 12.0)


class EquivOptMinimal(nn.Module):
    """One isotropic step size per graph and a free-length polar vector per vertex.

    Only the current gradient, previous gradient and applied displacement enter
    the network. Their Gram matrix supplies the six invariant input channels.
    The base model has no direct gradient path or normalization of the output.
    """

    def __init__(
        self,
        width: int = 32,
        n_vecs: int = 6,
        depth: int = 1,
        dir_cap: float = 1.0,
        initial_scale: float = 1e-4,
    ) -> None:
        super().__init__()
        if (width, n_vecs, depth, dir_cap, initial_scale) != (32, 6, 1, 1.0, 1e-4):
            raise ValueError("equiv_minimal requires width=32, n_vecs=6, depth=1, dir_cap=1 and initial_scale=1e-4")
        self.width, self.depth, self.n_vecs = width, depth, n_vecs
        self.initial_scale, self.dir_cap = initial_scale, dir_cap
        self.vec_in = nn.Linear(3, n_vecs, bias=False)
        self.scalar_in = nn.Sequential(nn.Linear(6, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList([_EquivBlock(width, n_vecs)])
        self.out_norm = nn.LayerNorm(width)
        self.coeff_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, n_vecs))
        self.scale_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))
        nn.init.zeros_(self.coeff_head[-1].weight)
        nn.init.zeros_(self.coeff_head[-1].bias)
        nn.init.zeros_(self.scale_head[-1].weight)
        nn.init.constant_(self.scale_head[-1].bias, math.log(3.0))

    def compile_for_inference(self) -> None:
        self._compiled_step = torch.compile(self._step, mode="default")

    def initial_history(self, positions: torch.Tensor) -> Any:
        return _init_history(positions, self.initial_scale)

    def _step(self, gradient, last_gradient, last_update, previous_log_scale, pinned, graph, lengths=None, node_ids=None):
        # Single and packed meshes share the same forward and history semantics.
        mask = pinned[:, None]
        raw = gradient.detach().masked_fill(mask, 0)
        previous = previous_log_scale.mean(-1, keepdim=True)
        scale = previous.exp().squeeze(1)
        if lengths is None:
            rms = _free_rms_single(raw[None], pinned)[0]
        else:
            rms = _free_rms_packed(raw, pinned, lengths, node_ids)
            scale = scale[node_ids]

        g = _radial_soft_clip(raw / rms)
        h = _radial_soft_clip(_history_ratio(last_gradient.masked_fill(mask, 0), rms))
        u = _radial_soft_clip(_history_ratio(last_update.masked_fill(mask, 0), scale))
        vectors = torch.stack((g, h, u), dim=1)
        dots = torch.stack(((g * h).sum(-1), (g * u).sum(-1), (h * u).sum(-1)), dim=1)
        s = self.scalar_in(torch.cat((vectors.square().sum(-1), dots), dim=1))
        v = self.vec_in(vectors.transpose(1, 2)).transpose(1, 2)
        for block in self.blocks:
            s, v = block(s, v, g, graph, lengths=lengths, node_ids=node_ids)
        ns = self.out_norm(s)
        z = (self.coeff_head(ns)[..., None] * v).sum(1)
        direction = _radial_soft_clip(z.masked_fill(mask, 0), self.dir_cap)
        if lengths is None:
            direction = _NormalizeBackward.apply(direction[None])[0]
            pooled = ns.mean(0, keepdim=True)
        else:
            direction = _NormalizePackedBackward.apply(direction, lengths, node_ids)
            pooled = _pool_mean(ns, lengths, node_ids)
        delta = 2.0 * torch.tanh(self.scale_head(pooled[:, None]) / 2.0) - 1.0
        log_scale = (previous + _NormalizeBackward.apply(delta)).clamp_min(MIN_LOG_SCALE)
        amplitude = log_scale.exp().squeeze(1)
        update = (amplitude if lengths is None else amplitude[node_ids]) * direction
        return update, log_scale.expand(-1, -1, 3), raw

    def forward(self, *, gradient: torch.Tensor, history: Any, pinned: torch.Tensor, graph: Any) -> tuple[torch.Tensor, Any]:
        if gradient.shape[0] != 1:
            raise ValueError("single-mesh forward requires batch size 1, use forward_packed_raw for multiple meshes")
        step = getattr(self, "_compiled_step", self._step)
        update, log_scale, raw = step(
            gradient[0], history.last_gradient[0], history.last_update[0], history.log_scale, pinned, graph
        )
        # The official CUDA graph wraps the three scale entries as a Warp vec3.
        # A broadcast view has stride zero along that axis.
        return update[None], _make_history(raw[None], update[None], log_scale.contiguous())

    def forward_packed_raw(
        self, gradient, last_gradient, last_update, previous_log_scale, pinned, lengths, node_ids, graph
    ):
        return self._step(gradient, last_gradient, last_update, previous_log_scale, pinned, graph, lengths, node_ids)


def build_model(arch: str = "equiv_minimal", **kwargs: Any) -> nn.Module:
    if arch == "official":
        from nedo.nn.network import LearnedOptimizer

        return LearnedOptimizer(**kwargs)
    if arch == "equiv_minimal":
        return EquivOptMinimal(**kwargs)
    raise ValueError(f"unsupported architecture: {arch!r}")


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
