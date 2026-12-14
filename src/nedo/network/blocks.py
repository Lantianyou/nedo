"""Self-contained neural graph and coarse global-attention building blocks for NPCO v2."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ..numerics.coarsening import MeshGraph


def soft_clip(x: torch.Tensor) -> torch.Tensor:
    """Smoothly bound feature magnitudes to ``(-10, 10)`` via ``10 * tanh(x / 10)``."""
    return 10.0 * torch.tanh(x / 10.0)


class MeanGraphBlock(nn.Module):
    """Pre-LN mean-aggregation graph residual block with optional stiffness-weighted messaging."""

    def __init__(self, width: int, mlp_ratio: int = 4, *, stiff_msg: bool = False) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.projection = nn.Linear(width, width)
        if stiff_msg:
            self.stiff_proj: nn.Linear | None = nn.Linear(width, width)
            nn.init.zeros_(self.stiff_proj.weight)
            nn.init.zeros_(self.stiff_proj.bias)
        else:
            self.stiff_proj = None
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, mlp_ratio * width),
            nn.GELU(),
            nn.Linear(mlp_ratio * width, width),
        )

    def forward(
        self,
        x: torch.Tensor,
        graph: MeshGraph,
        stiff_weights: torch.Tensor | None = None,
        *,
        stiff_inv_den: torch.Tensor | None = None,
    ) -> torch.Tensor:
        normed = self.norm1(x)
        mean = graph.neighbor_mean(normed)
        delta = self.projection(mean)
        if self.stiff_proj is not None and stiff_weights is not None:
            w = stiff_weights.float()
            num = graph.neighbor_mean(normed.float() * w)
            if stiff_inv_den is not None:
                weighted = num * stiff_inv_den
            else:
                weighted = num / graph.neighbor_mean(w).clamp_min(1e-12)
            delta = delta + self.stiff_proj(weighted.to(normed.dtype))
        x = x + delta
        return x + self.mlp(self.norm2(x))


class CoarseGlobalAttention(nn.Module):
    """Pre-LN multi-head global self-attention over coarsest-level aggregates (zero-init residual).

    Captures all-to-all long-range mechanical coupling across the entire coarsened mesh in 1 hop.
    In packed multi-episode batches, attention is strictly block-diagonal per episode via
    ``MultigridMeshGraph.coarse_pad_idx`` / ``coarse_pad_mask`` (zero cross-episode leakage).
    Zero-init ``out_proj`` guarantees exact step-0 warm-start identity from non-attention checkpoints.
    """

    def __init__(self, width: int, num_heads: int = 4) -> None:
        super().__init__()
        self.width = int(width)
        h = int(num_heads)
        while h > 1 and (self.width % h) != 0:
            h //= 2
        self.num_heads = h
        self.head_dim = self.width // h
        self.norm = nn.LayerNorm(self.width)
        self.qkv = nn.Linear(self.width, 3 * self.width, bias=False)
        self.out_proj = nn.Linear(self.width, self.width, bias=False)
        nn.init.zeros_(self.out_proj.weight)

    def forward(
        self,
        x: torch.Tensor,
        *,
        coarse_lengths: tuple[int, ...] | None = None,
        pad_idx: torch.Tensor | None = None,
        pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        c_tot, d = int(x.shape[0]), int(x.shape[1])
        if c_tot <= 1:
            return x
        h_in = self.norm(x)
        if coarse_lengths is None or len(coarse_lengths) <= 1 or pad_idx is None or pad_mask is None:
            qkv = self.qkv(h_in).reshape(1, c_tot, 3, self.num_heads, self.head_dim)
            q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)  # each (1, H, C, D_h)
            out = F.scaled_dot_product_attention(q, k, v)
            out = out.transpose(1, 2).reshape(c_tot, d)
            return x + self.out_proj(out)

        b_cnt, c_max = int(pad_mask.shape[0]), int(pad_mask.shape[1])
        x_pad = h_in.new_zeros((b_cnt * c_max, d))
        x_pad.index_copy_(0, pad_idx, h_in)
        x_pad = x_pad.reshape(b_cnt, c_max, d)
        qkv = self.qkv(x_pad).reshape(b_cnt, c_max, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)  # each (B, H, C_max, D_h)
        attn_mask = pad_mask[:, None, None, :]  # (B, 1, 1, C_max) bool; every row has >=1 True
        out_pad = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out_flat = out_pad.transpose(1, 2).reshape(b_cnt * c_max, d)[pad_idx]
        return x + self.out_proj(out_flat)


__all__ = [
    "CoarseGlobalAttention",
    "MeanGraphBlock",
    "soft_clip",
]
