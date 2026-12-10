"""Shared Triton constants, weight packers, and SoA neighbor-table builders for fused inference."""
from __future__ import annotations

import torch
import triton
import triton.language as tl

TINY = tl.constexpr(1.1754943508222875e-38)
INV_SQRT2 = tl.constexpr(0.7071067811865476)
POOL_SCALE = tl.constexpr(4294967296.0)  # 2**32 fixed-point for deterministic atomic_add
MIN_LOG_SCALE = tl.constexpr(-20.0)


def pack_weight(
    linear: torch.nn.Linear,
    device: torch.device,
    *,
    columns: int | None = None,
    rows: int | None = None,
    scale: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    w = linear.weight.detach().double().T
    if scale is not None:
        w = scale.detach().double()[:, None] * w
    out = torch.zeros(rows or w.shape[0], columns or w.shape[1], dtype=torch.float64, device=device)
    out[: w.shape[0], : w.shape[1]] = w
    return out.to(out_dtype).contiguous()


def pack_bias(
    linear: torch.nn.Linear,
    device: torch.device,
    *,
    size: int | None = None,
    norm: torch.nn.LayerNorm | None = None,
) -> torch.Tensor:
    b = linear.bias.detach().double()
    if norm is not None:
        b = b + norm.bias.detach().double() @ linear.weight.detach().double().T
    out = torch.zeros(size or len(b), dtype=torch.float64, device=device)
    out[: len(b)] = b
    return out.float()


def pack_norm(norm: torch.nn.LayerNorm, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    return norm.weight.detach().float().to(device).clone(), norm.bias.detach().float().to(device).clone()


def pack_graph_block(block_mod, device: torch.device, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    """Pack a MeanGraphBlock with norm2 folded into mlp[0]."""
    mlp = block_mod.mlp
    return {
        "p": pack_weight(block_mod.projection, device, out_dtype=dtype),
        "bp": pack_bias(block_mod.projection, device),
        "w3": pack_weight(mlp[0], device, scale=block_mod.norm2.weight, out_dtype=dtype),
        "b3": pack_bias(mlp[0], device, norm=block_mod.norm2),
        "w4": pack_weight(mlp[2], device, out_dtype=dtype),
        "b4": pack_bias(mlp[2], device),
    }


def build_soa_table(
    members: torch.Tensor,
    row_ptr: torch.Tensor,
    n_rows: int,
    block: int,
    sentinel: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Build coalesced SoA neighbor table (degree, padded) + per-block max degree to skip padded slots."""
    device = row_ptr.device
    padded = triton.cdiv(n_rows, block) * block
    counts = row_ptr[1:] - row_ptr[:-1]
    degree = max(int(counts.max()), 1) if n_rows > 0 else 1
    table = torch.full((degree, padded), sentinel, dtype=torch.int32, device=device)
    if len(members) > 0:
        rows = torch.repeat_interleave(torch.arange(n_rows, device=device), counts)
        slots = torch.arange(len(rows), device=device) - row_ptr[rows]
        table[slots, rows] = members.to(torch.int32)
    padded_counts = torch.zeros(padded, dtype=torch.int32, device=device)
    padded_counts[:n_rows] = counts.to(torch.int32)
    block_degree = padded_counts.view(-1, block).amax(dim=1).clamp_min(1).contiguous()
    inv_degree = torch.ones(padded, device=device)
    inv_degree[:n_rows] = 1.0 / counts.clamp_min(1)
    return table, block_degree, inv_degree, padded


def build_padded_soa_table(
    members: torch.Tensor,
    row_ptr: torch.Tensor,
    rows: int,
    block: int,
    padded: int,
    sentinel: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build an SoA neighbor table padded to exact column stride ``padded``."""
    nbr, block_degree, inv_degree, table_padded = build_soa_table(
        members, row_ptr, rows, block, sentinel=sentinel,
    )
    if table_padded != padded:
        full = torch.full((nbr.shape[0], padded), sentinel, dtype=nbr.dtype, device=nbr.device)
        full[:, :table_padded] = nbr
        nbr = full
    return nbr, block_degree, inv_degree
