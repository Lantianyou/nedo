"""Shared Triton constants, weight packers, and SoA neighbor-table builders for fused inference."""
from __future__ import annotations

import torch
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as libdevice

TINY = tl.constexpr(1.1754943508222875e-38)
INV_SQRT2 = tl.constexpr(0.7071067811865476)
POOL_SCALE = tl.constexpr(4294967296.0)  # 2**32 fixed-point for deterministic atomic_add
MIN_LOG_SCALE = tl.constexpr(-20.0)
HESS_EPS = tl.constexpr(1e-12)


@triton.jit
def _soft_clip(x):
    return 10.0 * libdevice.tanh(x / 10.0)


@triton.jit
def _sigmoid(x):
    return 1.0 / (1.0 + libdevice.exp(-x))


@triton.jit
def _silu(x):
    return x * _sigmoid(x)


@triton.jit
def _gelu(x):
    return 0.5 * x * (1.0 + libdevice.erf(x * INV_SQRT2))


@triton.jit
def _safe_vec_norm(x, y, z):
    peak = tl.maximum(tl.maximum(tl.abs(x), tl.abs(y)), tl.abs(z))
    div = tl.where(peak > 0.0, peak, 1.0)
    sx, sy, sz = x / div, y / div, z / div
    return peak * libdevice.sqrt(sx * sx + sy * sy + sz * sz)


@triton.jit
def _safe_cosine(ax, ay, az, bx, by, bz, an, bn):
    a_scale = tl.maximum(an, 1.0)
    b_scale = tl.maximum(bn, 1.0)
    reg = tl.maximum(1e-12 / (a_scale * b_scale), TINY)
    dot = (ax / a_scale) * (bx / b_scale) + (ay / a_scale) * (by / b_scale) + (az / a_scale) * (bz / b_scale)
    return dot / ((an / a_scale) * (bn / b_scale) + reg)


@triton.jit
def _bias_tiles(B, n0, N: tl.constexpr, BM: tl.constexpr):
    accs = ()
    for p in tl.static_range(0, N, 64):
        accs = accs + (
            tl.zeros((BM, min(64, N - p)), tl.float32) + tl.load(B + n0 + p + tl.arange(0, min(64, N - p)))[None, :],
        )
    return accs


@triton.jit
def _dot(xs, Wmat, accs, OUT: tl.constexpr, K: tl.constexpr, n0, N: tl.constexpr, PREC: tl.constexpr):
    outs = ()
    for p in tl.static_range(0, N, 64):
        acc = accs[p // 64]
        for q in tl.static_range(0, K, 64):
            acc = tl.dot(
                xs[q // 64],
                tl.load(
                    Wmat
                    + (q + tl.arange(0, min(64, K - q)))[:, None] * OUT
                    + (n0 + p + tl.arange(0, min(64, N - p)))[None, :]
                ),
                acc,
                out_dtype=tl.float32,
                input_precision=PREC,
            )
        outs = outs + (acc,)
    return outs


@triton.jit
def _linear(
    xs, Wmat, B, OUT: tl.constexpr, K: tl.constexpr, n0, N: tl.constexpr, BM: tl.constexpr, PREC: tl.constexpr,
):
    return _dot(xs, Wmat, _bias_tiles(B, n0, N, BM), OUT, K, n0, N, PREC)


@triton.jit
def _dot_rows(xs, Wmat, accs, OUT: tl.constexpr, row0, K: tl.constexpr, n0, N: tl.constexpr, PREC: tl.constexpr):
    """``accs[p] += xs[0] @ Wmat[row0 : row0 + K, n0 + p : ...]`` for every 64-wide output tile."""
    outs = ()
    for p in tl.static_range(0, N, 64):
        acc = tl.dot(
            xs[0],
            tl.load(
                Wmat + (row0 + tl.arange(0, K))[:, None] * OUT
                + (n0 + p + tl.arange(0, min(64, N - p)))[None, :]
            ),
            accs[p // 64],
            out_dtype=tl.float32,
            input_precision=PREC,
        )
        outs = outs + (acc,)
    return outs


@triton.jit
def _dot_split(x, W_HI, W_LO, accs, OUT: tl.constexpr, row0, K: tl.constexpr, n0, N: tl.constexpr, PASSES: tl.constexpr):
    """FP16 hi/lo split dot (x_hi @ W_hi + x_hi @ W_lo + x_lo @ W_hi)."""
    x_hi = x.to(tl.float16)
    accs = _dot_rows((x_hi,), W_HI, accs, OUT, row0, K, n0, N, "tf32")
    if PASSES > 1:
        x_lo = (x - x_hi.to(tl.float32)).to(tl.float16)
        accs = _dot_rows((x_hi,), W_LO, accs, OUT, row0, K, n0, N, "tf32")
        accs = _dot_rows((x_lo,), W_HI, accs, OUT, row0, K, n0, N, "tf32")
    return accs


@triton.jit
def _normalize(xs, W: tl.constexpr, EPS: tl.constexpr):
    sums = [tl.sum(x, 1) for x in xs]
    s = 0.0
    for i in tl.static_range(0, len(sums)):
        s = s + sums[i]
    mean = s / W
    cen = [x - mean[:, None] for x in xs]
    sqs = [tl.sum(x * x, 1) for x in cen]
    sq = 0.0
    for i in tl.static_range(0, len(sqs)):
        sq = sq + sqs[i]
    scale = 1.0 / libdevice.sqrt(sq / W + EPS)
    return [c * scale[:, None] for c in cen]


@triton.jit
def _scale_shift(xs, GAMMA, BETA, W: tl.constexpr):
    outs = ()
    for p in tl.static_range(0, W, 64):
        c = p + tl.arange(0, min(64, W - p))
        outs = outs + (xs[p // 64] * tl.load(GAMMA + c)[None, :] + tl.load(BETA + c)[None, :],)
    return outs


@triton.jit
def _load(base, rows, W: tl.constexpr, mask, other):
    xs = ()
    for p in tl.static_range(0, W, 64):
        xs = xs + (
            tl.load(base + rows[:, None] * W + (p + tl.arange(0, min(64, W - p)))[None, :], mask[:, None], other),
        )
    return xs


@triton.jit
def _store(base, rows, xs, W: tl.constexpr):
    for p in tl.static_range(0, W, 64):
        tl.store(
            base + rows[:, None] * W + (p + tl.arange(0, min(64, W - p)))[None, :],
            xs[p // 64].to(base.dtype.element_ty),
        )


@triton.jit
def _accum_feat(accs, feat, Wmat, k: tl.constexpr, W: tl.constexpr):
    outs = ()
    for p in tl.static_range(0, W, 64):
        w = tl.load(Wmat + k * W + p + tl.arange(0, min(64, W - p)))
        outs = outs + (accs[p // 64] + feat[:, None] * w[None, :],)
    return outs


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
