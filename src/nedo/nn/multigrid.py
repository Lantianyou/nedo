"""2-level Multigrid physics-preconditioned graph neural optimizer."""
from __future__ import annotations

import math
from typing import Any, NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from .. import profile as _prof
from ..config import NetworkConfig
from ..physics.abd.math import solve_sym3x3_blocks
from ..state import History
from .coarsening import COARSEN_PASSES, MultigridMeshGraph, join_multigrid_graphs, rodrigues_displacement
from .features import (
    HESS_FRAME_DIM,
    INTERFACE_DIM,
    LATENT_DIM,
    REGIME_DIM,
    SECANT_DIM,
    multigrid_node_features,
    packed_multigrid_node_features,
)
from .network import (
    MIN_LOG_SCALE,
    MeanGraphBlock,
    MeshGraph,
    NormalizeBackward,
    NormalizePackedBackward,
)
from .sa_amg import SAAMGStateCache, sa_amg_lbfgs_step

FILM_HIDDEN = 32


class KrylovState(NamedTuple):
    """Galerkin Krylov state produced by ``MultigridOptimizer._krylov_prepare_single_with_flag``.

    A ``NamedTuple`` so existing positional unpacking keeps working while call sites use names (the tuple grew from
    10 to 13 entries over time and positional consumers silently broke).
    """

    S_m: torch.Tensor
    Y_m: torch.Tensor
    valid: torch.Tensor
    ptr: torch.Tensor
    S_v: torch.Tensor
    Y_v: torch.Tensor
    H_inv: torch.Tensor
    u_sub: torch.Tensor
    g_rem: torch.Tensor
    d_inv_sqrt: torch.Tensor
    is_frame_boundary: torch.Tensor
    g_exact_rem: torch.Tensor
    use_galerkin: torch.Tensor


def _round_robin_pairs(m: int) -> tuple[list[list[int]], list[list[int]]]:
    M = m + (m % 2)
    half = M // 2
    ring = list(range(M))
    p_rounds: list[list[int]] = []
    q_rounds: list[list[int]] = []
    for _ in range(M - 1):
        ps, qs = [], []
        for k in range(half):
            p, q = ring[k], ring[M - 1 - k]
            if p > q:
                p, q = q, p
            ps.append(p)
            qs.append(q)
        p_rounds.append(ps)
        q_rounds.append(qs)
        ring = [ring[0], ring[-1], *ring[1:-1]]
    return p_rounds, q_rounds


_ROUND_ROBIN_CACHE: dict[tuple[int, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}


def _get_round_robin_tensors(m: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    key = (m, device)
    cached = _ROUND_ROBIN_CACHE.get(key)
    if cached is not None:
        return cached
    pr, qr = _round_robin_pairs(m)
    pair = (
        torch.tensor(pr, dtype=torch.long, device=device),
        torch.tensor(qr, dtype=torch.long, device=device),
    )
    _ROUND_ROBIN_CACHE[key] = pair
    return pair


def _jacobi_eigh_small(
    A: torch.Tensor,
    sweeps: int = 8,
    p_rounds: torch.Tensor | None = None,
    q_rounds: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """CUDA-graph-capturable parallel cyclic Jacobi eigensolver for small symmetric float64 matrices.

    Uses a single-block fused Triton kernel on CUDA (m <= 64, float64) with zero host syncs and
    falls back to the pure-PyTorch cyclic Jacobi loop on CPU or unsupported dtypes/sizes.
    """
    m = int(A.shape[0])
    if m == 1:
        return A.reshape(1).clone(), torch.ones((1, 1), dtype=A.dtype, device=A.device)
    if p_rounds is None or q_rounds is None:
        p_rounds, q_rounds = _get_round_robin_tensors(m, A.device)
    from .fused.jacobi import jacobi_eigh_triton

    fused = jacobi_eigh_triton(A, p_rounds, q_rounds, sweeps=sweeps)
    if fused is not None:
        return fused

    pad = m % 2
    if pad:
        M = m + 1
        B = A.new_zeros((M, M))
        B[:m, :m] = A
    else:
        M = m
        B = A.clone()
    V = torch.eye(M, dtype=A.dtype, device=A.device)
    n_rounds = int(p_rounds.shape[0])
    for _ in range(sweeps):
        for r in range(n_rounds):
            p_idx = p_rounds[r]
            q_idx = q_rounds[r]
            app = B[p_idx, p_idx]
            aqq = B[q_idx, q_idx]
            apq = B[p_idx, q_idx]
            active = apq.abs() > 1e-30
            safe_apq = torch.where(active, apq, torch.ones_like(apq))
            tau = (aqq - app) / (2.0 * safe_apq)
            sign_tau = torch.where(tau >= 0.0, 1.0, -1.0)
            t = torch.where(active, sign_tau / (tau.abs() + torch.sqrt(1.0 + tau * tau)), torch.zeros_like(tau))
            c = torch.rsqrt(1.0 + t * t)
            s = t * c
            # Left multiply: B <- G^T B on disjoint row pairs (p, q).
            bp = B[p_idx, :]
            bq = B[q_idx, :]
            B[p_idx, :] = c[:, None] * bp - s[:, None] * bq
            B[q_idx, :] = s[:, None] * bp + c[:, None] * bq
            # Right multiply: B <- B G on disjoint column pairs (p, q).
            bcp = B[:, p_idx]
            bcq = B[:, q_idx]
            B[:, p_idx] = c[None, :] * bcp - s[None, :] * bcq
            B[:, q_idx] = s[None, :] * bcp + c[None, :] * bcq
            # Accumulate eigenvectors: V <- V G.
            vp = V[:, p_idx]
            vq = V[:, q_idx]
            V[:, p_idx] = c[None, :] * vp - s[None, :] * vq
            V[:, q_idx] = s[None, :] * vp + c[None, :] * vq
    evals = torch.diagonal(B)[:m]
    evecs = V[:m, :m]
    return evals, evecs


class ScaleBackward(torch.autograd.Function):
    """Multiply incoming backward gradients by a scalar tensor without altering forward values."""

    @staticmethod
    def forward(ctx, value: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(scale)
        return value

    @staticmethod
    def backward(ctx, gradient: torch.Tensor):  # ty: ignore[incompatible-method-override]
        (scale,) = ctx.saved_tensors
        return gradient * scale, None


class SpectralFiLM(nn.Module):
    """Zero-scatter per-vertex feature-wise modulation driven by scale-invariant regime descriptors.

    ``cond -> Linear(cond_dim, 32) -> SiLU -> Linear(32, 2 * width)`` split into ``(gamma, beta)``.  The last layer
    is zero-initialised, so a fresh module is the identity ``(1 + 0) * h + 0`` and a checkpoint trained without it
    warm-starts without changing step-0 outputs.  Every conditioning input is a per-vertex feature that the input
    encoder already computed, so eager execution only slices the feature tensor (no gather / scatter / family ID).
    """

    def __init__(self, cond_dim: int, width: int, hidden: int = FILM_HIDDEN):
        super().__init__()
        self.cond_dim = int(cond_dim)
        self.width = int(width)
        self.hidden = int(hidden)
        self.first = nn.Linear(self.cond_dim, self.hidden)
        self.last = nn.Linear(self.hidden, 2 * self.width)
        nn.init.zeros_(self.last.weight)
        nn.init.zeros_(self.last.bias)

    def forward(self, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.last(F.silu(self.first(cond.to(self.first.weight.dtype))))
        return out[..., : self.width], out[..., self.width :]


class CoarseGlobalAttention(nn.Module):
    """Pre-LN multi-head global self-attention over coarsest-level aggregates (zero-init residual).

    Captures all-to-all long-range mechanical coupling across the entire coarsened mesh in 1 hop.
    In packed multi-episode batches, attention is strictly block-diagonal per episode via
    ``MultigridMeshGraph.coarse_pad_idx`` / ``coarse_pad_mask`` (zero cross-episode leakage).
    Zero-init ``out_proj`` guarantees exact step-0 warm-start identity from non-attention checkpoints.
    """

    def __init__(self, width: int, num_heads: int = 4):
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


class PhysicsSparseMoE(nn.Module):
    """Sparse Top-2 of 8 MoE FFN routed strictly by dimensionless local physical invariants.

    Strict invariants:
      - Router consumes ONLY scale-invariant local physical descriptors (``f_log_h, f_inert, f_aniso`` +
        optional cross-interface jumps); NEVER a family ID.
      - Uses true sparse Top-2 execution via zero-sync CUDA ``F.grouped_mm`` in BF16 (only 2/8 FLOPs)
        and exact sorted-expert dispatch in FP32/CPU.
      - Computes the Switch/GShard load-balancing auxiliary loss ``E * sum_e (f_e * P_e)`` in FP32 to
        prevent expert collapse.
      - Zero-initialized ``w2`` guarantees exact step-0 warm-start identity.
    """

    def __init__(
        self,
        cond_dim: int,
        width: int,
        *,
        num_experts: int = 8,
        top_k: int = 2,
        hidden_mult: int = 2,
    ):
        super().__init__()
        self.cond_dim = int(cond_dim)
        self.width = int(width)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.expert_hidden = int(hidden_mult) * self.width

        self.norm = nn.LayerNorm(self.width)
        self.router = nn.Sequential(
            nn.Linear(self.cond_dim, FILM_HIDDEN),
            nn.SiLU(),
            nn.Linear(FILM_HIDDEN, self.num_experts),
        )
        r_last = self.router[-1]
        assert isinstance(r_last, nn.Linear)
        nn.init.normal_(r_last.weight, std=0.02)
        nn.init.zeros_(r_last.bias)

        self.w1 = nn.Parameter(torch.empty(self.num_experts, self.width, self.expert_hidden))
        self.w2 = nn.Parameter(torch.empty(self.num_experts, self.expert_hidden, self.width))
        nn.init.kaiming_uniform_(self.w1, a=math.sqrt(5.0))
        nn.init.zeros_(self.w2)
        self._last_expert_frac: torch.Tensor | None = None

    def forward(self, x: torch.Tensor, phys_inv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n_tok, d = int(x.shape[0]), int(x.shape[1])
        x_norm = self.norm(x)

        # Router runs in FP32 on strictly dimensionless local physical invariants (never family ID).
        r_first = self.router[0]
        assert isinstance(r_first, nn.Linear)
        logits = self.router(phys_inv.detach().to(r_first.weight.dtype)).float()
        probs = F.softmax(logits, dim=-1)  # (N, E)
        top_vals, top_idx = torch.topk(probs, k=self.top_k, dim=-1)  # (N, K)
        gates = (top_vals / top_vals.sum(dim=-1, keepdim=True).clamp_min(1e-9)).to(x_norm.dtype)

        # Differentiable Switch/GShard load-balancing auxiliary loss (min=1.0 when perfectly uniform).
        one_hot = F.one_hot(top_idx, num_classes=self.num_experts).float()  # (N, K, E)
        f_e = one_hot.mean(dim=(0, 1))
        p_e = probs.mean(dim=0)
        aux_loss = float(self.num_experts) * (f_e * p_e).sum()
        self._last_expert_frac = f_e.detach()

        flat_e = top_idx.reshape(-1)  # (N*K,)
        flat_tok = torch.arange(n_tok, device=x.device, dtype=torch.long).repeat_interleave(self.top_k)
        flat_gate = gates.reshape(-1, 1)

        order = torch.argsort(flat_e, stable=True)
        sorted_tok = flat_tok[order]
        sorted_e = flat_e[order]
        sorted_gate = flat_gate[order]
        x_sorted = x_norm[sorted_tok]  # (N*K, D)
        counts = torch.bincount(sorted_e, minlength=self.num_experts)

        use_grouped_bf16 = (
            x_sorted.is_cuda
            and x_sorted.dtype == torch.bfloat16
            and hasattr(F, "grouped_mm")
        )
        if use_grouped_bf16:
            offs = counts.cumsum(0).to(torch.int32)
            w1_bf = self.w1.to(torch.bfloat16)
            w2_bf = self.w2.to(torch.bfloat16)
            h1 = F.gelu(F.grouped_mm(x_sorted, w1_bf, offs=offs))
            y_sorted = F.grouped_mm(h1, w2_bf, offs=offs).to(x_norm.dtype)
        elif x_sorted.is_cuda and torch.cuda.is_current_stream_capturing():
            # CUDA-graph-safe zero-sync FP32 fallback (dense matmul masked to exact Top-2)
            h_all = F.gelu(torch.einsum("nd,edh->neh", x_norm, self.w1.to(x_norm.dtype)))
            y_all = torch.einsum("neh,ehd->ned", h_all, self.w2.to(x_norm.dtype))
            y_sel = y_all.gather(1, top_idx.unsqueeze(-1).expand(-1, -1, d))  # (N, K, D)
            out = (y_sel * gates.unsqueeze(-1)).sum(dim=1)
            return x + out.to(x.dtype), aux_loss
        else:
            # Exact sparse Top-2 sorted-slice dispatch (FP32 / CPU)
            y_sorted = x_sorted.new_empty(x_sorted.shape)
            counts_list = counts.tolist()
            w1_t = self.w1.to(x_sorted.dtype)
            w2_t = self.w2.to(x_sorted.dtype)
            off = 0
            for e_idx, cnt in enumerate(counts_list):
                if cnt <= 0:
                    continue
                sl = slice(off, off + cnt)
                y_sorted[sl] = F.gelu(x_sorted[sl] @ w1_t[e_idx]) @ w2_t[e_idx]
                off += cnt

        out = x_norm.new_zeros((n_tok, d)).index_add(0, sorted_tok, y_sorted * sorted_gate)
        return x + out.to(x.dtype), aux_loss


class MultigridOptimizer(nn.Module):
    """2-level Multigrid physics-preconditioned graph neural optimizer (NetworkConfig.multigrid=True)."""

    multigrid: bool = True

    def __init__(self, config: NetworkConfig | None = None, /, **overrides: Any):
        """Build from a validated :class:`NetworkConfig` (the single source of every default).

        ``MultigridOptimizer(width=128, krylov_dim=8)`` is accepted as shorthand for
        ``MultigridOptimizer(NetworkConfig(multigrid=True, width=128, krylov_dim=8))``.
        """
        super().__init__()
        if config is None:
            merged: dict[str, Any] = {"multigrid": True, **overrides}
            config = NetworkConfig(**merged)
        elif overrides:
            raise TypeError("pass either a NetworkConfig or keyword overrides, not both")
        if not config.multigrid:
            raise ValueError("MultigridOptimizer requires NetworkConfig.multigrid=True")
        self.config = config
        width = config.width
        depth = config.depth
        self.width = width
        self.depth = depth
        self.initial_scale = config.initial_scale
        self.coarse_depth = config.coarse_depth
        self.coarse_levels = config.coarse_levels
        self.post_smooth = config.post_smooth
        self.per_vertex_scale = config.per_vertex_scale
        self.local_features = config.local_features
        self.latent_dim = config.latent_dim
        self.max_log_scale = config.max_log_scale
        self.hessian_features = config.hessian_features
        self.coarsen_mode = config.coarsen_mode
        self.target_coarsen_ratio = config.target_coarsen_ratio
        self.amg_ratio_threshold = config.amg_ratio_threshold
        self.offset_min = config.offset_min
        self.offset_max = config.offset_max
        self.coarse_skip = config.coarse_skip
        self.interface_features = config.interface_features
        self.spectral_film = config.spectral_film
        self.secant_momentum = config.secant_momentum
        self.hessian_frame = config.hessian_frame
        self.stiff_msg = config.stiff_msg
        self.rodrigues_coarse = config.rodrigues_coarse
        self.conserve_momentum = config.conserve_momentum
        self.geom_features = config.geom_features
        self.zero_dir_bias = config.zero_dir_bias
        self.krylov_dim = config.krylov_dim
        self.krylov_pre_residual = config.krylov_pre_residual
        self.krylov_res_encoder = config.krylov_res_encoder
        self.sa_amg_precond = bool(config.effective("sa_amg_precond"))
        self.sa_amg_nn_residual = config.sa_amg_nn_residual
        self.coarse_attn = bool(config.coarse_attn)
        self.physics_moe = bool(config.physics_moe)
        self.net_bf16 = bool(config.net_bf16)
        self._moe_aux_losses: list[torch.Tensor] = []
        self._sa_amg_cache = SAAMGStateCache(max_entries=16)
        interface_dim = INTERFACE_DIM if self.interface_features else 0
        secant_dim = SECANT_DIM if self.secant_momentum else 0
        hframe_dim = HESS_FRAME_DIM if self.hessian_frame else 0
        in_dim = (
            (21 if self.local_features else 9) + (9 if self.hessian_features != "none" else 0) + interface_dim
            + secant_dim + hframe_dim + self.latent_dim
        )
        # Spectral FiLM conditioning: the last 3 Hessian channels (f_log_h, f_inert, f_aniso) + optional interface.
        self.cond_start = (21 if self.local_features else 9) + (9 if self.hessian_features != "none" else 0) - REGIME_DIM
        self.cond_dim = REGIME_DIM + interface_dim
        self.input_encoder = nn.Sequential(nn.Linear(in_dim, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(MeanGraphBlock(width, stiff_msg=self.stiff_msg) for _ in range(depth))

        self.restrict_norm = nn.LayerNorm(width)
        self.restrict_proj = nn.Linear(width, width)
        self.coarse_block = MeanGraphBlock(width, mlp_ratio=2, stiff_msg=self.stiff_msg)
        self.coarse_out_norm = nn.LayerNorm(width)
        self.prolong_proj = nn.Linear(width, width)
        nn.init.normal_(self.prolong_proj.weight, std=0.02)
        nn.init.zeros_(self.prolong_proj.bias)
        self.post_block = MeanGraphBlock(width, mlp_ratio=2, stiff_msg=self.stiff_msg) if self.post_smooth else None
        if self.coarse_skip:
            self.coarse_update_head: nn.Linear | None = nn.Linear(width, 3)
            nn.init.zeros_(self.coarse_update_head.weight)
            nn.init.zeros_(self.coarse_update_head.bias)
        else:
            self.coarse_update_head = None

        self.output_norm = nn.LayerNorm(width)
        dir_out = 6 if self.per_vertex_scale else 3
        self.direction_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, dir_out))
        self.scale_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3))
        dir_last = self.direction_head[-1]
        scale_last = self.scale_head[-1]
        assert isinstance(dir_last, nn.Linear) and isinstance(scale_last, nn.Linear)
        nn.init.zeros_(dir_last.weight)
        nn.init.zeros_(dir_last.bias)
        if self.per_vertex_scale:
            mid = 0.5 * (self.offset_min + self.offset_max)
            half = 0.5 * (self.offset_max - self.offset_min)
            with torch.no_grad():
                z0 = half * math.atanh(max(-0.999, min(0.999, -mid / max(half, 1e-6))))
                dir_last.bias[3:6].fill_(z0)
        nn.init.zeros_(scale_last.weight)
        nn.init.constant_(scale_last.bias, math.log(3.0))

        if self.latent_dim > 0:
            self.latent_head: nn.Linear | None = nn.Linear(width, 2 * self.latent_dim)
            nn.init.normal_(self.latent_head.weight, std=0.02)
            nn.init.zeros_(self.latent_head.bias)
        else:
            self.latent_head = None
        # Built last so that, for a fixed seed, every parameter shared with the V2 network keeps its V2 value.
        self.film: SpectralFiLM | None = SpectralFiLM(self.cond_dim, width) if self.spectral_film else None
        if self.secant_momentum:
            self.momentum_head: nn.Linear | None = nn.Linear(width, 1)
            nn.init.zeros_(self.momentum_head.weight)
            nn.init.zeros_(self.momentum_head.bias)
        else:
            self.momentum_head = None
        if self.rodrigues_coarse or self.geom_features:
            self.restrict_torque_proj: nn.Linear | None = nn.Linear(6, width)
            nn.init.zeros_(self.restrict_torque_proj.weight)
            nn.init.zeros_(self.restrict_torque_proj.bias)
            # Outputs (omega_dir[3], t_dir[3], s_rigid_raw[1]) where s_rigid in [-4, +8] (init=+2.0).
            # Zero-init identity is preserved because omega_dir=t_dir=0 at init, while s_rigid=+2.0
            # breaks the double saddle point so torque/rotation gradients immediately wake up.
            self.coarse_rot_head: nn.Linear | None = nn.Linear(width, 7)
            nn.init.zeros_(self.coarse_rot_head.weight)
            nn.init.zeros_(self.coarse_rot_head.bias)
        else:
            self.restrict_torque_proj = None
            self.coarse_rot_head = None
        if self.geom_features:
            # Zero-init geometric co-rotational lever-arm projections: [r_hat (3), log(sigma_c) (1)].
            # Preserves exact step-0 identity on warm-start while giving fine and post-prolongation
            # blocks exact 3D vertex offsets inside each coarse aggregate (e.g. ABD q0..q3).
            self.geom_enc_proj: nn.Linear | None = nn.Linear(4, width)
            self.geom_post_proj: nn.Linear | None = nn.Linear(4, width)
            nn.init.zeros_(self.geom_enc_proj.weight)
            nn.init.zeros_(self.geom_enc_proj.bias)
            nn.init.zeros_(self.geom_post_proj.weight)
            nn.init.zeros_(self.geom_post_proj.bias)
        else:
            self.geom_enc_proj = None
            self.geom_post_proj = None
        if self.krylov_dim > 0:
            pr, qr = _round_robin_pairs(self.krylov_dim)
            self.register_buffer("_krylov_p_rounds", torch.tensor(pr, dtype=torch.long), persistent=False)
            self.register_buffer("_krylov_q_rounds", torch.tensor(qr, dtype=torch.long), persistent=False)
            self.register_buffer("_krylov_slots", torch.arange(self.krylov_dim, dtype=torch.long), persistent=False)
            self.register_buffer("_krylov_rec_offsets", torch.tensor([1, 2, 3], dtype=torch.long), persistent=False)
        if self.krylov_res_encoder:
            # Zero-init, zero-bias SO(3)-equivariant unsolved Krylov residual projections:
            # exact step-0 warm-start identity and exact g_rem=0 fixed point without corrupting secant_momentum.
            self.krylov_res_enc_proj: nn.Linear | None = nn.Linear(6, width, bias=False)
            self.krylov_res_torque_proj: nn.Linear | None = nn.Linear(6, width, bias=False)
            nn.init.zeros_(self.krylov_res_enc_proj.weight)
            nn.init.zeros_(self.krylov_res_torque_proj.weight)
        else:
            self.krylov_res_enc_proj = None
            self.krylov_res_torque_proj = None
        # Experimental next-gen modules built last so existing seeds/weights remain 100% unchanged when OFF.
        self.coarse_attn_block: CoarseGlobalAttention | None = (
            CoarseGlobalAttention(width) if self.coarse_attn else None
        )
        self.physics_moe_layer: PhysicsSparseMoE | None = (
            PhysicsSparseMoE(self.cond_dim, width) if self.physics_moe else None
        )

    def pop_moe_aux_loss(self) -> torch.Tensor | None:
        """Return mean MoE load-balancing auxiliary loss accumulated since last call and clear buffer."""
        if not self._moe_aux_losses:
            return None
        losses = self._moe_aux_losses
        self._moe_aux_losses = []
        return torch.stack(losses).mean()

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
        next_latent = (
            gate * cand
            if previous_latent is None
            else (1.0 - gate) * previous_latent.to(gate.dtype) + gate * cand
        )
        if pinned is not None:
            next_latent = next_latent.masked_fill(pinned[..., None], 0.0)
        return next_latent

    def _head_outputs(
        self, normalized: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        out = self.direction_head(normalized)
        dir_raw = out[..., :3]
        if self.zero_dir_bias:
            dir_last = self.direction_head[-1]
            assert isinstance(dir_last, nn.Linear)
            dir_raw = dir_raw - dir_last.bias[:3]
        direction = torch.tanh(dir_raw)
        if self.per_vertex_scale:
            mid = 0.5 * (self.offset_min + self.offset_max)
            half = 0.5 * (self.offset_max - self.offset_min)
            local_offset = mid + half * torch.tanh(out[..., 3:6] / half)
        else:
            local_offset = None
        return direction, local_offset, None

    def _encode_hidden_with_coarse(
        self,
        features: torch.Tensor,
        graph: MeshGraph,
        *,
        live_positions: torch.Tensor | None = None,
        lever_triple: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        base_log_scale_per_vertex: torch.Tensor | None = None,
        krylov_res6: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        _p = _prof.ENABLED
        if _p:
            _prof.push("mg.encode_hidden")
        try:
            enc0 = self.input_encoder[0]
            assert isinstance(enc0, nn.Linear)
            hidden = self.input_encoder(features.to(enc0.weight.dtype))
            if self.krylov_res_enc_proj is not None and krylov_res6 is not None:
                hidden = hidden + self.krylov_res_enc_proj(krylov_res6.to(hidden.dtype))
            r_phys: torch.Tensor | None = None
            r_hat: torch.Tensor | None = None
            sigma_c: torch.Tensor | None = None
            geom_4: torch.Tensor | None = None
            if (
                (self.rodrigues_coarse or self.geom_features)
                and isinstance(graph, MultigridMeshGraph)
                and graph.coarse is not None
                and (lever_triple is not None or live_positions is not None)
            ):
                if lever_triple is not None:
                    r_phys, r_hat, sigma_c = lever_triple
                else:
                    assert live_positions is not None
                    r_phys, r_hat, sigma_c = graph.compute_live_lever_arms(live_positions)
                if self.geom_features:
                    log_sig_v = graph.prolongate(sigma_c.float().clamp_min(1e-3).log())
                    geom_4 = torch.cat((r_hat.float(), log_sig_v), dim=-1).to(hidden.dtype)
                    if self.geom_enc_proj is not None:
                        hidden = hidden + self.geom_enc_proj(geom_4)
            if self.stiff_msg:
                with torch.no_grad():
                    f_log_h_det = features[:, self.cond_start : self.cond_start + 1].detach().float()
                    w_fine: torch.Tensor | None = torch.exp(0.5 * f_log_h_det.clamp(-10.0, 10.0))
                    w_fine_inv_den: torch.Tensor | None = 1.0 / graph.neighbor_mean(w_fine).clamp_min(1e-12)
            else:
                f_log_h_det = None
                w_fine = None
                w_fine_inv_den = None
            for block in self.blocks:
                hidden = block(hidden, graph, w_fine, stiff_inv_den=w_fine_inv_den)
            coarse_dir = None
            rigid_dx = None
            if isinstance(graph, MultigridMeshGraph) and graph.coarse is not None:
                if self.stiff_msg and f_log_h_det is not None:
                    with torch.no_grad():
                        w_coarse: torch.Tensor | None = torch.exp(0.5 * graph.restrict(f_log_h_det).clamp(-10.0, 10.0))
                        w_coarse_inv_den: torch.Tensor | None = 1.0 / graph.coarse.neighbor_mean(w_coarse).clamp_min(1e-12)
                else:
                    w_coarse = None
                    w_coarse_inv_den = None
                coarse = self.restrict_proj(graph.restrict(self.restrict_norm(hidden)))
                if (
                    self.rodrigues_coarse
                    and self.restrict_torque_proj is not None
                    and r_hat is not None
                ):
                    with torch.no_grad():
                        f_g = features[:, 0:3].detach()
                        tau_g = graph.restrict_torque(f_g, r_hat.detach())
                        if self.hessian_features != "none":
                            p_off = 21 if self.local_features else 9
                            f_pn = features[:, p_off : p_off + 3].detach()
                            tau_pn = graph.restrict_torque(f_pn, r_hat.detach())
                        else:
                            tau_pn = torch.zeros_like(tau_g)
                        tau_6 = torch.cat((tau_g, tau_pn), dim=-1).to(coarse.dtype)
                    coarse = coarse + self.restrict_torque_proj(tau_6)
                if (
                    self.krylov_res_torque_proj is not None
                    and krylov_res6 is not None
                    and r_hat is not None
                ):
                    with torch.no_grad():
                        tau_rg = graph.restrict_torque(krylov_res6[:, :3].detach(), r_hat.detach())
                        tau_rp = graph.restrict_torque(krylov_res6[:, 3:6].detach(), r_hat.detach())
                        tau_kr6 = torch.cat((tau_rg, tau_rp), dim=-1).to(coarse.dtype)
                    coarse = coarse + self.krylov_res_torque_proj(tau_kr6)
                attn_steps = (
                    {self.coarse_depth // 2 - 1, self.coarse_depth - 1}
                    if self.coarse_depth >= 2
                    else {0}
                )
                for c_idx in range(self.coarse_depth):
                    coarse = self.coarse_block(coarse, graph.coarse, w_coarse, stiff_inv_den=w_coarse_inv_den)
                    if self.coarse_attn_block is not None and c_idx in attn_steps:
                        coarse = self.coarse_attn_block(
                            coarse,
                            coarse_lengths=graph.coarse_lengths,
                            pad_idx=graph.coarse_pad_idx,
                            pad_mask=graph.coarse_pad_mask,
                        )
                coarse_normed = self.coarse_out_norm(coarse)
                if self.coarse_update_head is not None:
                    c_raw = F.linear(
                        coarse_normed,
                        self.coarse_update_head.weight,
                        None if self.zero_dir_bias else self.coarse_update_head.bias,
                    )
                    coarse_dir = graph.prolongate(torch.tanh(c_raw))
                if (
                    self.rodrigues_coarse
                    and self.coarse_rot_head is not None
                    and r_phys is not None
                    and sigma_c is not None
                ):
                    raw_twist = self.coarse_rot_head(coarse_normed)
                    if self.zero_dir_bias:
                        omega_raw = raw_twist[:, :3] - self.coarse_rot_head.bias[:3]
                        t_raw = raw_twist[:, 3:6] - self.coarse_rot_head.bias[3:6]
                    else:
                        omega_raw = raw_twist[:, :3]
                        t_raw = raw_twist[:, 3:6]
                    omega_dir = torch.tanh(omega_raw)
                    t_dir = torch.tanh(t_raw)
                    # Log-scale-coupled bounded coarse rigid step: s_rigid in [-4, +8] (init=+2.0).
                    # Safe on cloth/rod (zero-init omega_dir=t_dir=0) while allowing hinged ABD cliques
                    # to step up to exp(+8) above choked fine log_scale with zero H_ortho leak.
                    s_rigid = 2.0 + 6.0 * torch.tanh(raw_twist[:, 6:7].float() / 6.0)
                    if base_log_scale_per_vertex is not None:
                        with torch.no_grad():
                            base_ls_c = graph.restrict(base_log_scale_per_vertex.detach().float())
                    else:
                        base_ls_c = s_rigid.new_full((s_rigid.shape[0], 1), -9.0)
                    step_rigid = (base_ls_c + s_rigid).clamp(MIN_LOG_SCALE, math.log(0.25)).exp()
                    omega_scale = (step_rigid / sigma_c.detach().float().clamp_min(0.05)).clamp_max(0.25)
                    omega_c = omega_scale.to(raw_twist.dtype) * omega_dir
                    t_rigid_c = step_rigid.to(raw_twist.dtype) * t_dir
                    rigid_dx = graph.prolongate(t_rigid_c) + rodrigues_displacement(
                        graph.prolongate(omega_c), r_phys.detach(),
                    )
                prolongated = graph.neighbor_mean(graph.prolongate(coarse_normed))
                hidden = hidden + self.prolong_proj(prolongated)
                if self.geom_post_proj is not None and geom_4 is not None:
                    hidden = hidden + self.geom_post_proj(geom_4)
                if self.post_block is not None:
                    hidden = self.post_block(hidden, graph, w_fine, stiff_inv_den=w_fine_inv_den)
            normalized = self._modulate(self.output_norm(hidden), features)
            if self.physics_moe_layer is not None:
                phys_inv = features[:, self.cond_start : self.cond_start + self.cond_dim].detach()
                normalized, moe_aux = self.physics_moe_layer(normalized, phys_inv)
                if self.training:
                    self._moe_aux_losses.append(moe_aux)
            return normalized, coarse_dir, rigid_dx
        finally:
            if _p:
                _prof.pop()

    def _modulate(self, normalized: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        """Spectral FiLM epilogue ``(1 + gamma) * normalized + beta``; a no-op without ``spectral_film``."""
        film = self.film
        if film is None:
            return normalized
        gamma, beta = film(features[:, self.cond_start : self.cond_start + self.cond_dim].detach())
        return (1.0 + gamma.to(normalized.dtype)) * normalized + beta.to(normalized.dtype)

    def _encode_hidden(self, features: torch.Tensor, graph: MeshGraph) -> torch.Tensor:
        return self._encode_hidden_with_coarse(features, graph)[0]

    def encode(self, features: torch.Tensor, graph: MeshGraph) -> tuple[torch.Tensor, torch.Tensor]:
        normalized = self._encode_hidden(features, graph)
        return normalized, self._head_outputs(normalized)[0]

    def _apply_krylov_trust_and_backtrack_single(
        self,
        u_total: torch.Tensor,
        log_scale: torch.Tensor,
        raw_gradient: torch.Tensor,
        history: History,
        pinned: torch.Tensor,
        p_newton: torch.Tensor | None,
        has_valid_krylov: torch.Tensor,
        is_frame_boundary: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """CUDA-graph-safe posterior secant backtrack + scale-invariant Newton trust-region guard.

        1. If the previous same-frame step increased trapezoidal energy with a >25% gradient spike
           (e.g. IPC barrier impact or nonlinear overshoot), retract along ``(alpha* - 1) s_prev``
           and halve ``log_scale`` (exact 1D secant monotone backtrack). Gated by
           ``~is_frame_boundary`` so true frame transitions never backtrack along the previous
           frame's final step.
        2. Otherwise, bound ``||u||_max <= C_trust * ||H_{3x3}^{-1} g||_max`` (``C_trust=16`` on
           cold-start iter 0 before any secant exists, ``128`` once Krylov has valid secants),
           clamped at ``0.08``, and sync ``log_scale`` down when cold-start scale exceeds the envelope.
           Zero host syncs, 100% SO(3)-equivariant and stiffness/mass-scale-invariant.
        """
        pin_m = pinned[:, None]
        g = raw_gradient[0].detach().float().masked_fill(pin_m, 0.0)
        s_prev = history.last_update[0].detach().float().masked_fill(pin_m, 0.0)
        g_prev = history.last_gradient[0].detach().float().masked_fill(pin_m, 0.0)
        s_n2 = (s_prev * s_prev).sum()
        gp_s = (g_prev * s_prev).sum()
        gc_s = (g * s_prev).sum()
        de_trap = 0.5 * (gp_s + gc_s)
        gc_n2 = (g * g).sum()
        gp_n2 = (g_prev * g_prev).sum()
        did_bt = (s_n2 > 1e-20) & (de_trap > 0.0) & (gc_n2 > 1.5625 * gp_n2)
        did_ov = (s_n2 > 1e-20) & (gc_s > 0.0)
        if is_frame_boundary is not None:
            did_bt = did_bt & (~is_frame_boundary)
            did_ov = did_ov & (~is_frame_boundary)
        sy = gc_s - gp_s
        alpha_star = torch.where(
            (gp_s < 0.0) & (sy > 1e-12),
            (-gp_s / sy.clamp_min(1e-12)).clamp(0.0, 0.5),
            gp_s.new_zeros(()),
        )
        u_bt = ((alpha_star - 1.0) * s_prev).masked_fill(pin_m, 0.0)[None].to(u_total.dtype)
        damped_ls = self._clamp_scale(history.log_scale - math.log(2.0))

        u_cand = u_total
        ls_cand = log_scale
        if p_newton is not None:
            p_max = p_newton.detach().float().masked_fill(pin_m, 0.0).norm(dim=-1).amax()
            u_max = u_total[0].float().masked_fill(pin_m, 0.0).norm(dim=-1).amax()
            c_trust = torch.where(has_valid_krylov, p_max.new_full((), 128.0), p_max.new_full((), 16.0))
            cap = (c_trust * p_max).clamp_max(0.08)
            need_cap = (u_max > cap) & (u_max > 1e-18)
            scale = torch.where(need_cap, cap / u_max.clamp_min(1e-18), u_max.new_ones(()))
            u_cand = u_total * scale.to(u_total.dtype)
            max_ls = cap.clamp_min(1e-12).log().to(log_scale.dtype)
            ls_cand = torch.where(need_cap, self._clamp_scale(torch.minimum(log_scale, max_ls)), log_scale)

        u_out = torch.where(did_bt, u_bt, u_cand)
        ls_out = torch.where(did_bt, damped_ls, ls_cand)
        return u_out, ls_out, did_bt, did_ov

    @staticmethod
    def _apply_momentum_conservation_single(
        u_total: torch.Tensor,
        raw_gradient: torch.Tensor,
        inertia_diag: torch.Tensor | None,
        pinned: torch.Tensor,
        history: History | None = None,
        is_frame_boundary: torch.Tensor | bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """CUDA-graph-safe Newton's 3rd Law free-axis linear momentum conservation (zero .item() syncs).

        Uses the exact Newton's 3rd Law invariance check ``|sum(g - g_prev)| <= 1.05 * sum(I_i |s_prev_i|)``
        plus a persistent per-scene ``ext_force_seen`` latch in ``History`` so world-jointed ABD scenes
        (where ``|dG|/dP_abs ~ 10-1000`` on step 0->1) never falsely trigger on any later step.
        The latch requires ``dG`` to exceed both ``5.0 * dP_abs`` and a noise floor
        ``max(1e-3, 1e-6 * sum(|g| + |g_prev|))`` so tiny ~1e-5 edge/body-advance noise when
        ``dP_abs`` is barely above ``1e-6`` never latches unforced axes, and is gated by
        ``~is_frame_boundary`` so cross-frame jumps never falsely latch ``ext_force_seen``.
        """
        prev_ext = None if history is None else history.ext_force_seen
        if inertia_diag is None or history is None:
            return u_total, prev_ext
        no_pins = ~pinned.any()
        g = raw_gradient[0].float().masked_fill(pinned[:, None], 0.0)
        u = u_total[0].float().masked_fill(pinned[:, None], 0.0)
        g_prev = history.last_gradient[0].detach().float().masked_fill(pinned[:, None], 0.0)
        s_prev = history.last_update[0].detach().float().masked_fill(pinned[:, None], 0.0)
        inert_w = inertia_diag.detach().float().clamp_min(1e-12)[:, None]
        inert_sum = inert_w.sum().clamp_min(1e-12)
        g_sum = g.sum(dim=0)
        g_abs = g.abs().sum(dim=0)
        g_prev_abs = g_prev.abs().sum(dim=0)
        dG = (g - g_prev).sum(dim=0).abs()
        dP_abs = (inert_w * s_prev.abs()).sum(dim=0)
        dG_floor = (1e-6 * (g_abs + g_prev_abs)).clamp_min(1e-3)
        ext_now = (dP_abs > 1e-6) & (dG > 5.0 * dP_abs) & (dG > dG_floor)
        not_fb: torch.Tensor | bool | None = None
        if is_frame_boundary is not None:
            not_fb = ~is_frame_boundary if isinstance(is_frame_boundary, torch.Tensor) else (not is_frame_boundary)
            ext_now = ext_now & not_fb
        # Only permanently latch bilateral multi-axis world constraints (>=2 axes simultaneously);
        # unilateral 1-axis ground contact (e.g. y-plane) is guarded per-step by dG <= 1.05*dP_abs.
        multi_latch = ext_now & (ext_now.sum() >= 2)
        next_ext = multi_latch if prev_ext is None else (prev_ext | multi_latch)
        no_ext_force = (~next_ext) & (dP_abs > 1e-6) & (dG <= 1.05 * dP_abs)
        if not_fb is not None:
            no_ext_force = no_ext_force & not_fb
        g_bar = g_sum / inert_sum
        unforced = (
            no_pins
            & no_ext_force
            & (g_sum.abs() <= 0.10 * g_abs.clamp_min(1e-6))
            & (g_bar.abs() <= 0.02)
        )
        du_bar = ((inert_w * u).sum(dim=0) + g_sum) / inert_sum
        shift = torch.where(unforced, du_bar, torch.zeros_like(du_bar))[None, :]
        return (u - shift).masked_fill(pinned[:, None], 0.0)[None].to(u_total.dtype), next_ext

    @staticmethod
    def _apply_momentum_conservation_packed(
        u_total: torch.Tensor,
        raw_gradient: torch.Tensor,
        inertia_diag: torch.Tensor | None,
        pinned: torch.Tensor | None,
        lengths: torch.Tensor,
        node_ids: torch.Tensor,
        previous_gradient: torch.Tensor | None = None,
        previous_update: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if inertia_diag is None or previous_gradient is None or previous_update is None:
            return u_total
        from .network import segment_reduce

        g = raw_gradient.detach().float()
        u = u_total.float()
        g_prev = previous_gradient.detach().float()
        s_prev = previous_update.detach().float()
        if pinned is not None:
            g = g.masked_fill(pinned[:, None], 0.0)
            u = u.masked_fill(pinned[:, None], 0.0)
            g_prev = g_prev.masked_fill(pinned[:, None], 0.0)
            s_prev = s_prev.masked_fill(pinned[:, None], 0.0)
            pin_cnt = segment_reduce(pinned.float(), "sum", lengths=lengths, unsafe=True)
            no_pins = (pin_cnt < 0.5)[:, None]
        else:
            no_pins = torch.ones((lengths.shape[0], 1), dtype=torch.bool, device=u.device)
        inert_w = inertia_diag.detach().float().clamp_min(1e-12)[:, None]
        inert_sum = segment_reduce(inert_w, "sum", lengths=lengths, unsafe=True).clamp_min(1e-12)
        dG = segment_reduce(g - g_prev, "sum", lengths=lengths, unsafe=True).abs()
        dP_abs = segment_reduce(inert_w * s_prev.abs(), "sum", lengths=lengths, unsafe=True)
        no_ext_force = (dP_abs > 1e-6) & (dG <= 1.05 * dP_abs)
        g_sum = segment_reduce(g, "sum", lengths=lengths, unsafe=True)
        g_abs = segment_reduce(g.abs(), "sum", lengths=lengths, unsafe=True)
        g_bar = g_sum / inert_sum
        unforced = (
            no_pins
            & no_ext_force
            & (g_sum.abs() <= 0.10 * g_abs.clamp_min(1e-6))
            & (g_bar.abs() <= 0.02)
        )
        u_mom = segment_reduce(inert_w * u, "sum", lengths=lengths, unsafe=True)
        du_bar = (u_mom + g_sum) / inert_sum
        shift = torch.where(unforced, du_bar, torch.zeros_like(du_bar))[node_ids]
        out = u - shift
        if pinned is not None:
            out = out.masked_fill(pinned[:, None], 0.0)
        return out.to(u_total.dtype)

    @staticmethod
    def _compute_krylov_res6_single(
        g_rem: torch.Tensor,
        hessian6: torch.Tensor | None,
        pinned: torch.Tensor | None,
    ) -> torch.Tensor:
        """SO(3)-equivariant, zero-bias unit-RMS features [g_rem_u, H_3x3^{-1} g_rem_u] (N, 6)."""
        g_r = g_rem.detach().float()
        if pinned is not None:
            g_r = g_r.masked_fill(pinned[:, None], 0.0)
        p_r = (
            solve_sym3x3_blocks(hessian6.detach().float(), g_r, eps=1e-9, reg_rel=1e-4)
            if hessian6 is not None
            else g_r
        )
        if pinned is not None:
            p_r = p_r.masked_fill(pinned[:, None], 0.0)
        g_rms = (g_r.square().mean() + 1e-12).sqrt()
        p_rms = (p_r.square().mean() + 1e-12).sqrt()
        g_u = g_r / g_rms
        p_u = p_r / p_rms
        g_u = g_u / (1.0 + 0.1 * g_u.norm(dim=-1, keepdim=True))
        p_u = p_u / (1.0 + 0.1 * p_u.norm(dim=-1, keepdim=True))
        return torch.cat((g_u, p_u), dim=-1)

    @staticmethod
    def _compute_krylov_res6_packed(
        g_rem: torch.Tensor,
        hessian6: torch.Tensor | None,
        pinned: torch.Tensor | None,
        lengths: torch.Tensor,
        node_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Packed-batch counterpart of ``_compute_krylov_res6_single`` with exact per-episode parity."""
        from .network import segment_reduce

        g_r = g_rem.detach().float()
        if pinned is not None:
            g_r = g_r.masked_fill(pinned[:, None], 0.0)
        p_r = (
            solve_sym3x3_blocks(hessian6.detach().float(), g_r, eps=1e-9, reg_rel=1e-4)
            if hessian6 is not None
            else g_r
        )
        if pinned is not None:
            p_r = p_r.masked_fill(pinned[:, None], 0.0)
        denom = lengths.clamp_min(1).float()
        g_ms = segment_reduce(g_r.square().mean(dim=-1), "sum", lengths=lengths, unsafe=True) / denom
        p_ms = segment_reduce(p_r.square().mean(dim=-1), "sum", lengths=lengths, unsafe=True) / denom
        g_rms = (g_ms + 1e-12).sqrt()[node_ids, None]
        p_rms = (p_ms + 1e-12).sqrt()[node_ids, None]
        g_u = g_r / g_rms
        p_u = p_r / p_rms
        g_u = g_u / (1.0 + 0.1 * g_u.norm(dim=-1, keepdim=True))
        p_u = p_u / (1.0 + 0.1 * p_u.norm(dim=-1, keepdim=True))
        return torch.cat((g_u, p_u), dim=-1)

    def _krylov_prepare_single(
        self,
        raw_gradient: torch.Tensor,
        pinned: torch.Tensor,
        history: History,
        positions: torch.Tensor | None = None,
        hessian6: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor,
    ]:
        """Prepare H-energy-norm O(m^2 N) Galerkin Krylov state, subspace Newton step u_sub, and residual g_rem."""
        return self._krylov_prepare_single_with_flag(
            raw_gradient, pinned, history, positions=positions, hessian6=hessian6,
        )[:10]

    def _krylov_prepare_single_with_flag(
        self,
        raw_gradient: torch.Tensor,
        pinned: torch.Tensor,
        history: History,
        positions: torch.Tensor | None = None,
        hessian6: torch.Tensor | None = None,
    ) -> KrylovState:
        """Prepare H-energy-norm O(m^2 N) Galerkin Krylov state plus frame-boundary indicator.

        Zero host syncs, 100% CUDA-graph safe, zero K/family info:
        - Normalizes secant pairs by exact H-energy norm ``sqrt(s^T y)`` so ``diag(H_sub) = 1.0`` across
          all 10 orders of magnitude of stiffness (from 1e-1 cloth to 1e8 ABD ortho + 1e2 rigid swing).
        - Detects frame boundaries via ``positions`` when provided, or via Gershgorin bound
          ``||D^{-1/2} y|| / ||D^{1/2} s|| > 2.2``, orthogonal curvature + symmetry/jump, and
          H-scale-normalized recent-3-slot symmetry ``s3_err > 0.80`` (immune to 0/0 noise when
          ``s_prev`` is H-orthogonal to ``S_3``) when ``positions is None``.
        """
        _p = _prof.ENABLED
        if _p:
            _prof.push("mg.krylov_prepare")
        try:
            m = self.krylov_dim
            pin_m = pinned[:, None]
            g = raw_gradient[0].detach().double().masked_fill(pin_m, 0.0)
            g_prev = history.last_gradient[0].detach().double().masked_fill(pin_m, 0.0)
            s_prev = history.last_update[0].detach().double().masked_fill(pin_m, 0.0)
            nv = int(g.shape[0])
            if hessian6 is not None:
                h6_f = hessian6.detach().double()
                h_tr_kp = ((h6_f[:, 0].abs() + h6_f[:, 1].abs() + h6_f[:, 2].abs()) / 3.0).clamp_min(1e-12)
                d_i = h_tr_kp.clamp_min(1e-6)
                sec_lim_kp = (
                    h_tr_kp.masked_fill(pinned, 0.0).amax()
                    / h_tr_kp.masked_fill(pinned, 1e30).amin().clamp_min(1e-12)
                ) > 1e7
            else:
                d_i = torch.ones((nv,), dtype=torch.float64, device=g.device)
                sec_lim_kp = torch.tensor(False, dtype=torch.bool, device=g.device)
            d_sqrt = d_i.sqrt()[:, None]
            d_inv_sqrt = 1.0 / d_sqrt

            if (
                history.krylov_s is not None
                and history.krylov_y is not None
                and history.krylov_valid is not None
                and history.krylov_ptr is not None
                and int(history.krylov_s.shape[0]) == m
            ):
                S_m = history.krylov_s.detach()
                Y_m = history.krylov_y.detach()
                valid = history.krylov_valid.detach()
                ptr = history.krylov_ptr.detach()
            else:
                S_m = torch.zeros((m, nv, 3), dtype=torch.float64, device=g.device)
                Y_m = torch.zeros((m, nv, 3), dtype=torch.float64, device=g.device)
                valid = torch.zeros((m,), dtype=torch.bool, device=g.device)
                ptr = torch.zeros((1,), dtype=torch.long, device=g.device)

            u_prev_max = s_prev.abs().amax()
            y_k = g - g_prev
            sn_d = (d_sqrt * s_prev).square().sum().sqrt()
            yn_d = (d_inv_sqrt * y_k).square().sum().sqrt()
            sy = (s_prev * y_k).sum()
            has_prev = valid.any()

            if positions is not None and history.positions is not None:
                x_cur = (positions[0] if positions.ndim == 3 else positions).detach().double()
                x_prev = history.positions[0].detach().double()
                diff_pos = x_cur - (x_prev + s_prev)
                pos_mismatch = diff_pos.abs().amax() > 1e-4
                is_new_frame = pos_mismatch | (u_prev_max < 1e-14)
                is_frame_boundary = is_new_frame
            else:
                rec_off = self._krylov_rec_offsets
                assert isinstance(rec_off, torch.Tensor)
                rec_idx = (ptr - rec_off) % m
                rec_v = valid[rec_idx].to(torch.float64)
                S3 = S_m[rec_idx].reshape(3, -1) * rec_v[:, None]
                Y3 = Y_m[rec_idx].reshape(3, -1) * rec_v[:, None]
                a3 = S3 @ y_k.reshape(-1)
                b3 = Y3 @ s_prev.reshape(-1)
                # Include 0.5 * sqrt(||s||_D * ||y||_{D^{-1}}) in the denominator so H-orthogonal
                # steps (where both a3 = S3 y_k and b3 = Y3 s_prev are ~0) never trigger 0/0 false resets.
                scale_h = (sn_d * yn_d).sqrt()
                s3_err = (a3 - b3).norm() / (a3.norm() + b3.norm() + 0.5 * scale_h).clamp_min(1e-18)
                ratio = yn_d / sn_d.clamp_min(1e-18)
                cos = sy / (sn_d * yn_d).clamp_min(1e-18)
                g_jump = (sn_d > 1e-12) & (g.square().sum() > 16.0 * g_prev.square().sum().clamp_min(1e-24))
                ratio_reset = (sn_d > 1e-12) & (ratio > 2.2)
                orth_reset = has_prev & (cos < 0.015) & ((s3_err > 0.65) | g_jump)
                sym_reset = (valid.sum() >= 2) & (s3_err > 0.80)
                if self.sa_amg_precond:
                    # True frame boundaries trigger ratio > 2.2, orth break, or large g_jump;
                    # omit sym_reset (nonlinear mid-frame rotation can push s3_err > 0.8 at K=20..30)
                    # and protect modest mid-frame directional overshoots from suppressing backtracking.
                    gp_s_fb = (g_prev * s_prev).sum()
                    gc_s_fb = (g * s_prev).sum()
                    g_sq_cur = g.square().sum()
                    g_sq_prev = g_prev.square().sum().clamp_min(1e-24)
                    same_frame_overshoot = (
                        (gp_s_fb < 0.0)
                        & (gc_s_fb > 0.0)
                        & (0.5 * (gp_s_fb + gc_s_fb) > 0.0)
                        & (g_sq_cur < torch.where(sec_lim_kp, 256.0, 64.0) * g_sq_prev)
                        & (ratio < torch.where(sec_lim_kp, 12.0, 8.0))
                    )
                    is_frame_boundary = (u_prev_max < 1e-14) | ((ratio_reset | orth_reset | sym_reset) & (~same_frame_overshoot))
                    is_new_frame = is_frame_boundary | (g_jump & (~(sec_lim_kp & same_frame_overshoot)))
                else:
                    is_frame_boundary = (u_prev_max < 1e-14) | ratio_reset | orth_reset | sym_reset
                    is_new_frame = is_frame_boundary | g_jump

            # Reset ring buffer cleanly on frame boundary (zero host syncs).
            valid = torch.where(is_new_frame, torch.zeros_like(valid), valid)
            ptr = torch.where(is_new_frame, torch.zeros_like(ptr), ptr)
            S_m = torch.where(is_new_frame, torch.zeros_like(S_m), S_m)
            Y_m = torch.where(is_new_frame, torch.zeros_like(Y_m), Y_m)

            # Push H-energy-norm normalized secant pair (s / sqrt(s^T y), y / sqrt(s^T y)) -> diag(H_sub) = 1.0.
            # Under extreme Hessian contrast (kappa_tr > 1e7), skip storing valley-crossing overshoot secants
            # (gc_s > -0.25 * gp_s) so clean L-BFGS secants are not polluted by nonlinear overshoot spikes.
            gp_s_push = (g_prev * s_prev).sum()
            gc_s_push = (g * s_prev).sum()
            ov_ext_push = (
                sec_lim_kp & (gp_s_push < 0.0) & (gc_s_push > -0.25 * gp_s_push)
                if self.sa_amg_precond
                else torch.zeros_like(sec_lim_kp)
            )
            push_ok = (~is_new_frame) & (~ov_ext_push) & (sn_d > 1e-12) & (yn_d > 1e-12) & (sy > 1e-4 * sn_d * yn_d) & (sy > 1e-20)
            slot_mask = self._krylov_slots == ptr
            write_mask = push_ok & slot_mask
            inv_h = torch.where(push_ok, 1.0 / sy.clamp_min(1e-24).sqrt(), torch.zeros_like(sy))
            S_m = torch.where(write_mask[:, None, None], (s_prev * inv_h)[None], S_m)
            Y_m = torch.where(write_mask[:, None, None], (y_k * inv_h)[None], Y_m)
            valid = valid | write_mask
            ptr = torch.where(push_ok, (ptr + 1) % m, ptr)

            # Build symmetric Galerkin projected Hessian H_sub = 0.5 * (S^T Y + Y^T S) in O(m^2 N).
            v_mask = valid.to(torch.float64)
            S_v = S_m.reshape(m, -1) * v_mask[:, None]
            Y_v = Y_m.reshape(m, -1) * v_mask[:, None]
            G_sy = S_v @ Y_v.T
            g_sy_asym = (G_sy - G_sy.T).norm() / G_sy.norm().clamp_min(1e-18)
            # Nonlinear stale-secant recovery: when severe mid-frame rotation/deformation makes
            # the full ring buffer strongly asymmetric (g_sy_asym > 0.65, where u_sub would otherwise
            # be zeroed out), evict older slots outside the most recent W=min(8, m) local tangent
            # window so Krylov immediately rebuilds a clean SPD subspace (CUDA-graph safe, zero syncs).
            win_w = min(8, m)
            if win_w < m:
                slots = self._krylov_slots
                assert isinstance(slots, torch.Tensor)
                age = (ptr - slots - 1) % m + 1
                win_valid = valid & (age <= win_w)
                do_trim = (g_sy_asym > 0.65) & (valid.sum() > win_w)
                valid = torch.where(do_trim, win_valid, valid)
                v_mask = valid.to(torch.float64)
                S_v = S_m.reshape(m, -1) * v_mask[:, None]
                Y_v = Y_m.reshape(m, -1) * v_mask[:, None]
                G_sy = S_v @ Y_v.T
                g_sy_asym = (G_sy - G_sy.T).norm() / G_sy.norm().clamp_min(1e-18)
            H_sub = 0.5 * (G_sy + G_sy.T)
            if g.is_cuda and torch.cuda.is_current_stream_capturing():
                p_r = self._krylov_p_rounds
                q_r = self._krylov_q_rounds
                assert isinstance(p_r, torch.Tensor) and isinstance(q_r, torch.Tensor)
                evals, evecs = _jacobi_eigh_small(H_sub, sweeps=8, p_rounds=p_r, q_rounds=q_r)
            else:
                evals, evecs = torch.linalg.eigh(H_sub)
            ev_max = evals.amax().clamp_min(1e-12)
            ev_neg = (-evals.amin()).clamp_min(0.0)
            # Weyl indefiniteness guard: when ring-buffer wraparound or nonlinear curvature shifts make
            # H_sub indefinite (ev_min < 0), small positive eigenvalues below |ev_min| are noise.
            ev_floor = torch.maximum((1e-3 * ev_max).clamp_min(1e-12), ev_neg)
            inv_evals = torch.where(evals > ev_floor, 1.0 / evals.clamp_min(ev_floor), torch.zeros_like(evals))
            H_inv = (evecs * inv_evals[None, :]) @ evecs.T

            g_flat = g.reshape(-1)
            c_newt = H_inv @ (S_v @ g_flat)
            u_sub = -(c_newt @ S_v).reshape_as(g)
            y_step = (c_newt @ Y_v).reshape_as(g).masked_fill(pin_m, 0.0)
            # Exact D^{-1}-metric minimum-residual step length alpha_mr in [0, 1] along u_sub:
            # guarantees ||g_rem||_{D^{-1}} <= ||g||_{D^{-1}} under nonlinear/wraparound secant mismatch.
            r0_d = d_inv_sqrt * g
            w_d = d_inv_sqrt * y_step
            gw_d = (r0_d * w_d).sum()
            ww_d = w_d.square().sum()
            alpha_mr = torch.where(ww_d > 1e-24, (gw_d / ww_d.clamp_min(1e-24)).clamp(0.0, 1.0), torch.ones_like(ww_d))
            u_sub_max = u_sub.abs().amax()
            scale_cap = torch.where(u_sub_max > 0.04, 0.04 / u_sub_max.clamp_min(1e-18), torch.ones_like(u_sub_max))
            # Exact Galerkin step minimizes quadratic energy (guaranteed descent -g^T u_sub >= 0) even
            # when cross-stiffness coupling makes g^T D^{-1} y_step < 0. Use scale_cap when H_sub is
            # clean & SPD; fall back to D^{-1} min-res damping alpha_mr under nonlinear/wraparound skew.
            sub_clean = (g_sy_asym <= 0.35) & (ev_neg <= 0.05 * ev_max)
            sub_bad = g_sy_asym > 0.65
            scale_mr = torch.minimum(scale_cap, alpha_mr)
            scale_u = torch.where(sub_bad, torch.zeros_like(scale_cap), torch.where(sub_clean, scale_cap, scale_mr))
            scale_grem = torch.where(sub_bad, torch.zeros_like(scale_mr), scale_mr)
            u_sub = u_sub * scale_u
            g_rem = (g - scale_grem * y_step).masked_fill(pin_m, 0.0)
            g_exact_rem = (g - scale_u * y_step).masked_fill(pin_m, 0.0)
            use_galerkin = (valid.sum() >= 1) & (g_sy_asym < 0.25) & (ev_neg <= 0.05 * ev_max)
            return KrylovState(
                S_m, Y_m, valid, ptr, S_v, Y_v, H_inv, u_sub, g_rem, d_inv_sqrt, is_frame_boundary, g_exact_rem,
                use_galerkin,
            )
        finally:
            if _p:
                _prof.pop()

    def _krylov_combine_single(
        self,
        u_total: torch.Tensor,
        raw_gradient: torch.Tensor,
        pinned: torch.Tensor,
        S_v: torch.Tensor,
        Y_v: torch.Tensor,
        H_inv: torch.Tensor,
        u_sub: torch.Tensor,
        g_rem: torch.Tensor,
        d_inv_sqrt: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        """Combine subspace Newton step ``u_sub`` with guarded H-orthogonal neural proposal ``z_orth``."""
        _p = _prof.ENABLED
        if _p:
            _prof.push("mg.krylov_combine")
        try:
            pin_m = pinned[:, None]
            g = raw_gradient[0].detach().double().masked_fill(pin_m, 0.0)
            z = u_total[0].detach().double().masked_fill(pin_m, 0.0)
            c_z = H_inv @ (Y_v @ z.reshape(-1))
            z_orth = z - (c_z @ S_v).reshape_as(z)
            # Amplification guard: prevent H_inv projection error from blowing up z_orth beyond 1.5x ||z||_D.
            d_sqrt = 1.0 / d_inv_sqrt
            zn_d = (d_sqrt * z).square().sum().sqrt().clamp_min(1e-18)
            zon_d = (d_sqrt * z_orth).square().sum().sqrt()
            amp_cap = torch.where(zon_d > 1.5 * zn_d, (1.5 * zn_d) / zon_d.clamp_min(1e-18), torch.ones_like(zon_d))
            z_orth = z_orth * amp_cap
            zg = (z_orth * g_rem).sum()
            z_orth = torch.where(zg > 0.0, -z_orth, z_orth)
            zo_max = z_orth.abs().amax()
            scale_z = torch.where(zo_max > 0.04, 0.04 / zo_max.clamp_min(1e-18), torch.ones_like(zo_max))
            z_orth = z_orth * scale_z

            has_valid = valid.any()
            g_sq_d = (d_inv_sqrt * g).square().sum()
            g_rem_sq_d = (d_inv_sqrt * g_rem).square().sum()
            pure_polish = has_valid & (g_rem_sq_d < 0.25 * g_sq_d)
            p = torch.where(has_valid, torch.where(pure_polish, u_sub, u_sub + z_orth), z)
            p_max = p.abs().amax()
            scale_p = torch.where(p_max > 0.08, 0.08 / p_max.clamp_min(1e-18), torch.ones_like(p_max))
            p = (p * scale_p).masked_fill(pin_m, 0.0)
            return p[None].to(u_total.dtype)
        finally:
            if _p:
                _prof.pop()

    def _sa_amg_combine_single(
        self,
        u_nn: torch.Tensor,
        raw_gradient: torch.Tensor,
        hessian6: torch.Tensor,
        inertia_diag: torch.Tensor,
        pinned: torch.Tensor,
        graph: MeshGraph,
        history: History,
        S_m: torch.Tensor,
        Y_m: torch.Tensor,
        valid: torch.Tensor,
        ptr: torch.Tensor,
        is_frame_boundary: torch.Tensor,
        positions: torch.Tensor | None = None,
        S_v: torch.Tensor | None = None,
        Y_v: torch.Tensor | None = None,
        H_inv: torch.Tensor | None = None,
        u_sub: torch.Tensor | None = None,
        g_exact_rem: torch.Tensor | None = None,
        use_galerkin: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Combine strictly O(N+E) 6-DOF SA-AMG Preconditioned L-BFGS with stiff-mode-filtered neural residual."""
        pin_m = pinned[:, None]
        live_pos_2d = None if positions is None else (positions[0] if positions.ndim == 3 else positions)
        x_rest = None if history.positions is None else history.positions[0]
        is_capturing = raw_gradient.is_cuda and torch.cuda.is_current_stream_capturing()
        is_cold_start = (not is_capturing) and (
            history.krylov_valid is None
            or ((not bool(history.krylov_valid.any())) and float(history.last_update.detach().abs().amax()) < 1e-14)
        )
        p_amg, contact_active = sa_amg_lbfgs_step(
            raw_gradient=raw_gradient[0],
            hessian6=hessian6,
            inertia_diag=inertia_diag,
            pinned=pinned,
            graph=graph,
            x_rest=x_rest,
            S_m=S_m,
            Y_m=Y_m,
            valid=valid,
            ptr=ptr,
            is_frame_boundary=is_frame_boundary,
            cache=self._sa_amg_cache,
            live_positions=live_pos_2d,
            u_nn=u_nn[0],
            nn_residual_scale=self.sa_amg_nn_residual,
            is_cold_start=is_cold_start,
            S_v=S_v,
            Y_v=Y_v,
            H_inv=H_inv,
            u_sub=u_sub,
            g_exact_rem=g_exact_rem,
            use_galerkin=use_galerkin,
        )
        p_max = p_amg.detach().norm(dim=-1).amax()
        h_tr_free = ((hessian6[:, 0] + hessian6[:, 1] + hessian6[:, 2]).double() / 3.0).clamp_min(1e-12)
        h_tr_max = h_tr_free.masked_fill(pinned, 0.0).amax()
        h_tr_min = h_tr_free.masked_fill(pinned, 1e30).amin().clamp_min(1e-12)
        secant_f32_limited = (h_tr_max / h_tr_min) > 1e7
        amg_cap = torch.where(contact_active | secant_f32_limited, p_max.new_full((), 0.02), p_max.new_full((), 0.08))
        p_scale = torch.where((p_max > amg_cap) & (p_max > 1e-18), amg_cap / p_max.clamp_min(1e-18), torch.ones_like(p_max))
        p_out = (p_amg * p_scale).masked_fill(pin_m, 0.0)
        return p_out[None].to(u_nn.dtype), contact_active

    def forward(
        self,
        *,
        gradient: torch.Tensor,
        history: History,
        pinned: torch.Tensor,
        graph: MeshGraph,
        hessian6: torch.Tensor | None = None,
        inertia_diag: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, History]:
        _p = _prof.ENABLED
        if _p:
            _prof.push("mg.forward")
        try:
            batch, vertices, _ = gradient.shape
            true_raw_gradient = gradient.masked_fill(pinned[None, :, None], 0.0) if pinned is not None else gradient
            krylov_state: KrylovState | None = None
            net_gradient = gradient
            krylov_res6: torch.Tensor | None = None
            if self.krylov_dim > 0:
                krylov_state = self._krylov_prepare_single_with_flag(
                    true_raw_gradient, pinned, history, positions=positions, hessian6=hessian6,
                )
                has_v = krylov_state.valid.any()
                if self.krylov_pre_residual:
                    # Pre-Krylov residual feedback: feed unsolved residual g_rem = g + H u_sub into
                    # MultigridOptimizer whenever Krylov has >=1 basis vector, while History preserves true g.
                    g_rem_in = krylov_state.g_rem.to(gradient.dtype)[None]
                    net_gradient = torch.where(has_v, g_rem_in, gradient)
                if self.krylov_res_encoder:
                    g_rem_zeroed = torch.where(has_v, krylov_state.g_rem, torch.zeros_like(krylov_state.g_rem))
                    krylov_res6 = self._compute_krylov_res6_single(g_rem_zeroed, hessian6, pinned)
            features, _, p_newton, p_scale = multigrid_node_features(
                gradient=net_gradient,
                history=history,
                pinned=pinned,
                graph=graph,
                local_features=self.local_features,
                latent_dim=self.latent_dim,
                hessian6=hessian6,
                inertia_diag=inertia_diag,
                hessian_features=self.hessian_features,
                interface_features=self.interface_features,
                secant_momentum=self.secant_momentum,
                hessian_frame=self.hessian_frame,
                return_newton=True,
            )
            raw_gradient = true_raw_gradient
            live_pos: torch.Tensor | None = None
            lever_triple: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
            next_evec_init = history.evec_init
            next_evec_prev = history.evec_prev
            next_evec_valid = history.evec_valid
            if self.rodrigues_coarse or self.geom_features:
                if positions is not None:
                    pos = positions.detach()
                    live_pos = pos[None] if pos.ndim == 2 else pos
                elif (
                    history.positions is not None
                    and hessian6 is not None
                    and isinstance(graph, MultigridMeshGraph)
                    and graph.coarse is not None
                ):
                    r_phys, r_hat, sigma_c, next_evec_init, next_evec_prev, next_evec_valid = (
                        graph.compute_corotational_lever_arms(
                            history.positions.flatten(0, 1),
                            hessian6,
                            history.evec_init,
                            history.evec_prev,
                            history.evec_valid,
                        )
                    )
                    lever_triple = (r_phys, r_hat, sigma_c)
                elif history.positions is not None:
                    live_pos = history.positions
            base_ls_v = history.log_scale.mean(dim=-1, keepdim=True).expand(batch, vertices, 1).flatten(0, 1)
            use_bf16 = self.net_bf16 and features.is_cuda
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                normalized, coarse_dir, rigid_dx = self._encode_hidden_with_coarse(
                    features.flatten(0, 1),
                    graph,
                    live_positions=None if live_pos is None else live_pos.flatten(0, 1),
                    lever_triple=lever_triple,
                    base_log_scale_per_vertex=base_ls_v,
                    krylov_res6=krylov_res6,
                )
                direction, local_offset, jacobi_w = self._head_outputs(normalized)
                hidden = normalized.reshape(batch, vertices, *normalized.shape[1:])
                raw_delta_global = self.scale_controller(hidden.mean(dim=1, keepdim=True))
            if use_bf16:
                direction = direction.float()
                if local_offset is not None:
                    local_offset = local_offset.float()
                if coarse_dir is not None:
                    coarse_dir = coarse_dir.float()
                if rigid_dx is not None:
                    rigid_dx = rigid_dx.float()
                raw_delta_global = raw_delta_global.float()
            direction = NormalizeBackward.apply(direction.reshape(batch, vertices, 3))
            delta_global = NormalizeBackward.apply(raw_delta_global)
            assert isinstance(direction, torch.Tensor) and isinstance(delta_global, torch.Tensor)
            log_scale = self._clamp_scale(history.log_scale + delta_global.to(history.log_scale.dtype))
            if local_offset is not None:
                local_offset_n = NormalizeBackward.apply(local_offset.reshape(batch, vertices, 3))
                assert isinstance(local_offset_n, torch.Tensor)
                effective_log_scale = self._clamp_scale(log_scale + local_offset_n.to(log_scale.dtype))
                step_scale = effective_log_scale.exp()
                multigrid_step = step_scale * direction
            else:
                step_scale = log_scale.exp()
                multigrid_step = step_scale * direction
            if coarse_dir is not None:
                c_dir = NormalizeBackward.apply(coarse_dir.reshape(batch, vertices, 3))
                assert isinstance(c_dir, torch.Tensor)
                multigrid_step = multigrid_step + log_scale.exp() * c_dir
            update = multigrid_step
            g_norm = raw_gradient.float().square().sum(dim=(1, 2), keepdim=True).sqrt()
            g_gate = (g_norm / (g_norm + 1e-12)).to(update.dtype)
            contact_latched: torch.Tensor | None = None
            if (
                self.sa_amg_precond
                and hessian6 is not None
                and inertia_diag is not None
                and history.krylov_valid is not None
            ):
                cd = self._sa_amg_cache.peek_contact_cooldown(graph, vertices, update.device)
                if cd is not None:
                    is_cold = (~history.krylov_valid.any()) & (history.last_update.detach().abs().amax() < 1e-14)
                    contact_latched = (cd > 0) & (~is_cold)
            if rigid_dx is not None:
                r_dx = NormalizeBackward.apply(rigid_dx.reshape(batch, vertices, 3))
                assert isinstance(r_dx, torch.Tensor)
                if pinned is not None:
                    r_dx = r_dx.masked_fill(pinned[None, :, None], 0.0)
                r_gate = g_gate if contact_latched is None else torch.where(contact_latched, torch.zeros_like(g_gate), g_gate)
                update = update + r_gate * r_dx.to(update.dtype)
            if self.momentum_head is not None:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    raw_beta = 0.95 * torch.tanh(self.momentum_head(normalized))
                if use_bf16:
                    raw_beta = raw_beta.float()
                beta = NormalizeBackward.apply(raw_beta.reshape(batch, vertices, 1))
                assert isinstance(beta, torch.Tensor)
                if contact_latched is not None:
                    beta = torch.where(contact_latched, torch.zeros_like(beta), beta)
                s_prev = history.last_update.detach().to(update.dtype)
                if pinned is not None:
                    s_prev = s_prev.masked_fill(pinned[None, :, None], 0.0)
                update = update + (beta * g_gate) * s_prev
            next_krylov_s = history.krylov_s
            next_krylov_y = history.krylov_y
            next_krylov_valid = history.krylov_valid
            next_krylov_ptr = history.krylov_ptr
            if krylov_state is not None:
                (
                    next_krylov_s,
                    next_krylov_y,
                    next_krylov_valid,
                    next_krylov_ptr,
                    S_v,
                    Y_v,
                    H_inv,
                    u_sub,
                    g_rem,
                    d_inv_sqrt,
                    is_frame_boundary,
                    g_exact_rem,
                    use_galerkin,
                ) = krylov_state
                u_krylov = self._krylov_combine_single(
                    update, raw_gradient, pinned, S_v, Y_v, H_inv, u_sub, g_rem, d_inv_sqrt, next_krylov_valid,
                )
                p_trust = p_newton
                if self.krylov_pre_residual and hessian6 is not None:
                    p_trust = solve_sym3x3_blocks(hessian6.detach().float(), raw_gradient[0].detach().float(), eps=1e-9, reg_rel=1e-4)
                u_krylov, ls_krylov, did_bt_krylov, did_ov_krylov = self._apply_krylov_trust_and_backtrack_single(
                    u_krylov,
                    log_scale,
                    raw_gradient,
                    history,
                    pinned,
                    p_trust,
                    next_krylov_valid.any(),
                    is_frame_boundary=is_frame_boundary,
                )
                if self.sa_amg_precond and hessian6 is not None and inertia_diag is not None:
                    u_amg, contact_active = self._sa_amg_combine_single(
                        update,
                        raw_gradient,
                        hessian6,
                        inertia_diag,
                        pinned,
                        graph,
                        history,
                        next_krylov_s,
                        next_krylov_y,
                        next_krylov_valid,
                        next_krylov_ptr,
                        is_frame_boundary,
                        positions=positions,
                        S_v=S_v,
                        Y_v=Y_v,
                        H_inv=H_inv,
                        u_sub=u_sub,
                        g_exact_rem=g_exact_rem,
                        use_galerkin=use_galerkin,
                    )
                    # Posterior directional secant monotone backtrack (CUDA-graph safe, zero host syncs)
                    pin_m = pinned[:, None]
                    g_bt = raw_gradient[0].detach().double().masked_fill(pin_m, 0.0)
                    s_prev_bt = history.last_update[0].detach().double().masked_fill(pin_m, 0.0)
                    g_prev_bt = history.last_gradient[0].detach().double().masked_fill(pin_m, 0.0)
                    s_n2_bt = (s_prev_bt * s_prev_bt).sum()
                    gp_s_bt = (g_prev_bt * s_prev_bt).sum()
                    gc_s_bt = (g_bt * s_prev_bt).sum()
                    h6_bt = hessian6.detach().double()
                    h_tr_bt = ((h6_bt[:, 0].abs() + h6_bt[:, 1].abs() + h6_bt[:, 2].abs()) / 3.0).clamp_min(1e-12)
                    sec_lim_bt = (
                        h_tr_bt.masked_fill(pinned, 0.0).amax()
                        / h_tr_bt.masked_fill(pinned, 1e30).amin().clamp_min(1e-12)
                    ) > 1e7
                    de_trap_bt = 0.5 * (gp_s_bt + gc_s_bt)
                    sy_bt = gc_s_bt - gp_s_bt
                    did_bt = (s_n2_bt > 1e-20) & (~is_frame_boundary) & torch.where(
                        sec_lim_bt,
                        (gp_s_bt < 0.0) & (gc_s_bt > -0.25 * gp_s_bt),
                        (de_trap_bt > 0.0) & (gc_s_bt > 0.0),
                    )
                    alpha_hi = torch.where(sec_lim_bt, gp_s_bt.new_full((), 0.80), gp_s_bt.new_full((), 0.50))
                    alpha_bt = torch.where(
                        (gp_s_bt < 0.0) & (sy_bt > 1e-18),
                        torch.minimum(torch.maximum(-gp_s_bt / sy_bt.clamp_min(1e-18), gp_s_bt.new_full((), 0.05)), alpha_hi),
                        gp_s_bt.new_full((), 0.25),
                    )
                    u_bt = ((alpha_bt - 1.0) * s_prev_bt).masked_fill(pin_m, 0.0)[None].to(u_amg.dtype)
                    damped_ls = self._clamp_scale(history.log_scale - math.log(2.0))
                    u_amg = torch.where(did_bt, u_bt, u_amg)
                    ls_amg = torch.where(did_bt, damped_ls, ls_krylov)
                    # Seamless zero-sync handoff to Neural Krylov + DAT when IPC contact barrier spikes engage,
                    # or exact Galerkin polish ONLY when H_sub is strictly symmetric quadratic and spans >99.99% of residual.
                    if history.ext_force_seen is not None:
                        ext_unpinned = (~pinned.any()) & history.ext_force_seen.any()
                        contact_active = contact_active | ext_unpinned
                    g_sq_d = (d_inv_sqrt * g_bt).square().sum()
                    g_rem_sq_d = (d_inv_sqrt * g_rem).square().sum()
                    G_sy_chk = S_v @ Y_v.T
                    g_sy_asym_chk = (G_sy_chk - G_sy_chk.T).norm() / G_sy_chk.norm().clamp_min(1e-18)
                    v_cnt_chk = next_krylov_valid.sum()
                    if p_trust is not None:
                        # Contact-gated scale-invariant Krylov trust cap + valley-crossing overshoot guard:
                        # under active contact, bound cold/unverified warm steps to (1.0, 4.0) * ||H_{3x3}^{-1} g||_max
                        # (and (0.5, 1.5) with no log_scale inflation right after a valley crossing g_curr . s_prev > 0),
                        # plus 4x backtrack log_scale damping (-ln 4) on barrier impacts. When the Krylov secant
                        # subspace is verified tightly symmetric SPD (>=2 valid secants, g_sy_asym < 0.10, SPD eigh),
                        # relax the nominal cap to 32.0 * ||H_{3x3}^{-1} g||_max so thin-shell low-frequency subspace
                        # Newton steps are not strangled by membrane-dominated diagonal blocks.
                        p_max_c = p_trust.detach().float().masked_fill(pin_m, 0.0).norm(dim=-1).amax()
                        u_kr_max = u_krylov[0].detach().float().masked_fill(pin_m, 0.0).norm(dim=-1).amax()
                        ov_kr = contact_active & did_ov_krylov
                        any_planar_c = self._sa_amg_cache.peek_any_planar(graph, vertices, raw_gradient.device)
                        gal_spd_c = (
                            use_galerkin & (v_cnt_chk >= 2) & (g_sy_asym_chk < 0.10)
                            if any_planar_c
                            else torch.zeros_like(use_galerkin)
                        )
                        c_nom = torch.where(
                            gal_spd_c,
                            p_max_c.new_full((), 32.0),
                            torch.where(
                                next_krylov_valid.any(),
                                p_max_c.new_full((), 4.0),
                                p_max_c.new_full((), 1.0),
                            ),
                        )
                        c_ov = torch.where(
                            next_krylov_valid.any(),
                            p_max_c.new_full((), 1.5),
                            p_max_c.new_full((), 0.5),
                        )
                        c_contact = torch.where(ov_kr, c_ov, c_nom)
                        cap_c = (c_contact * p_max_c).clamp_max(0.08)
                        need_cap_c = contact_active & (~did_bt_krylov) & (u_kr_max > cap_c) & (u_kr_max > 1e-18)
                        sc_c = torch.where(need_cap_c, cap_c / u_kr_max.clamp_min(1e-18), u_kr_max.new_ones(()))
                        u_krylov = u_krylov * sc_c.to(u_krylov.dtype)
                        damped_ls_c = self._clamp_scale(history.log_scale - math.log(4.0))
                        ls_no_grow = torch.minimum(ls_krylov, history.log_scale)
                        ls_krylov = torch.where(
                            contact_active & did_bt_krylov,
                            damped_ls_c,
                            torch.where(ov_kr, ls_no_grow, ls_krylov),
                        )
                    h6_chk = hessian6.detach().double()
                    h_tr_chk = ((h6_chk[:, 0].abs() + h6_chk[:, 1].abs() + h6_chk[:, 2].abs()) / 3.0).clamp_min(1e-12)
                    secant_f32_lim = (
                        h_tr_chk.masked_fill(pinned, 0.0).amax()
                        / h_tr_chk.masked_fill(pinned, 1e30).amin().clamp_min(1e-12)
                    ) > 1e7
                    exact_polish = (
                        (v_cnt_chk >= 2)
                        & (g_sy_asym_chk < 1e-2)
                        & (g_rem_sq_d < 1e-4 * g_sq_d)
                        & (g_sq_d > 1e-24)
                        & (~secant_f32_lim)
                    )
                    use_krylov = contact_active | exact_polish
                    update = torch.where(use_krylov, u_krylov, u_amg)
                    log_scale = torch.where(use_krylov, ls_krylov, ls_amg)
                else:
                    update = u_krylov
                    log_scale = ls_krylov
            next_ext_force_seen = history.ext_force_seen
            if self.conserve_momentum:
                fb_flag = None if krylov_state is None else krylov_state.is_frame_boundary
                update, next_ext_force_seen = self._apply_momentum_conservation_single(
                    update, raw_gradient, inertia_diag, pinned, history, is_frame_boundary=fb_flag,
                )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                next_latent = self._update_latent(hidden, history.latent, pinned[None] if pinned is not None else None)
            if use_bf16 and next_latent is not None:
                next_latent = next_latent.float()
            next_positions = (
                (positions[None] if positions.ndim == 2 else positions).detach()
                if positions is not None
                else history.positions
            )
            return update, History(
                raw_gradient, update, log_scale, next_latent,
                positions=next_positions,
                evec_init=next_evec_init,
                evec_prev=next_evec_prev,
                evec_valid=next_evec_valid,
                ext_force_seen=next_ext_force_seen,
                krylov_s=next_krylov_s,
                krylov_y=next_krylov_y,
                krylov_valid=next_krylov_valid,
                krylov_ptr=next_krylov_ptr,
            )
        finally:
            if _p:
                _prof.pop()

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
        previous_update: torch.Tensor | None = None,
        raw_gradient: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        hessian6: torch.Tensor | None = None,
        inertia_diag: torch.Tensor | None = None,
        previous_gradient: torch.Tensor | None = None,
        krylov_g_rem: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        _p = _prof.ENABLED
        if _p:
            _prof.push("mg.forward_packed")
        try:
            base_ls_v = previous_log_scale.squeeze(1).mean(dim=-1, keepdim=True)[node_ids]
            krylov_res6 = (
                self._compute_krylov_res6_packed(krylov_g_rem, hessian6, pinned, lengths, node_ids)
                if (self.krylov_res_encoder and krylov_g_rem is not None)
                else None
            )
            use_bf16 = self.net_bf16 and features.is_cuda
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                hidden, coarse_dir, rigid_dx = self._encode_hidden_with_coarse(
                    features,
                    graph,
                    live_positions=positions,
                    base_log_scale_per_vertex=base_ls_v,
                    krylov_res6=krylov_res6,
                )
                direction, raw_local, raw_jw = self._head_outputs(hidden)
                pooled = hidden.new_zeros(lengths.shape[0], hidden.shape[1]).index_add(0, node_ids, hidden)
                pooled = pooled / lengths.clamp_min(1)[:, None]
                raw_global = self.scale_controller(pooled[:, None])
                raw_beta_packed = (
                    0.95 * torch.tanh(self.momentum_head(hidden))
                    if (self.momentum_head is not None and previous_update is not None)
                    else None
                )
                next_latent = self._update_latent(hidden, previous_latent, pinned)
            if use_bf16:
                direction = direction.float()
                if raw_local is not None:
                    raw_local = raw_local.float()
                if coarse_dir is not None:
                    coarse_dir = coarse_dir.float()
                if rigid_dx is not None:
                    rigid_dx = rigid_dx.float()
                raw_global = raw_global.float()
                if raw_beta_packed is not None:
                    raw_beta_packed = raw_beta_packed.float()
                if next_latent is not None:
                    next_latent = next_latent.float()
            if grad_scale is not None:
                direction = ScaleBackward.apply(direction, grad_scale)
            direction = NormalizePackedBackward.apply(direction, lengths, node_ids)
            assert isinstance(direction, torch.Tensor)
            if grad_scale is not None:
                raw_global = ScaleBackward.apply(raw_global, grad_scale)
            delta_global = NormalizeBackward.apply(raw_global)
            assert isinstance(delta_global, torch.Tensor)
            log_scale = self._clamp_scale(previous_log_scale + delta_global.to(previous_log_scale.dtype))
            if raw_local is not None:
                if grad_scale is not None:
                    raw_local = ScaleBackward.apply(raw_local, grad_scale)
                local_offset = NormalizePackedBackward.apply(raw_local, lengths, node_ids)
                assert isinstance(local_offset, torch.Tensor)
                effective_log_scale = self._clamp_scale(log_scale.squeeze(1)[node_ids] + local_offset.to(log_scale.dtype))
                step_scale = effective_log_scale.exp()
                multigrid_step = step_scale * direction
            else:
                step_scale = log_scale.exp().squeeze(1)[node_ids]
                multigrid_step = step_scale * direction
            if coarse_dir is not None:
                if grad_scale is not None:
                    coarse_dir = ScaleBackward.apply(coarse_dir, grad_scale)
                c_dir = NormalizePackedBackward.apply(coarse_dir, lengths, node_ids)
                assert isinstance(c_dir, torch.Tensor)
                multigrid_step = multigrid_step + log_scale.exp().squeeze(1)[node_ids] * c_dir
            update = multigrid_step
            g_gate: torch.Tensor | None = None
            if raw_gradient is not None and (rigid_dx is not None or self.momentum_head is not None):
                from .network import segment_reduce

                g_sq = segment_reduce(raw_gradient.float().square().sum(dim=-1), "sum", lengths=lengths, unsafe=True)
                g_norm = g_sq.clamp_min(0.0).sqrt()
                g_gate = (g_norm / (g_norm + 1e-12)).to(update.dtype)[node_ids, None]
            if rigid_dx is not None:
                if grad_scale is not None:
                    rigid_dx = ScaleBackward.apply(rigid_dx, grad_scale)
                r_dx = NormalizePackedBackward.apply(rigid_dx, lengths, node_ids)
                assert isinstance(r_dx, torch.Tensor)
                if pinned is not None:
                    r_dx = r_dx.masked_fill(pinned[:, None], 0.0)
                update = update + (r_dx.to(update.dtype) if g_gate is None else g_gate * r_dx.to(update.dtype))
            if raw_beta_packed is not None and previous_update is not None:
                raw_beta = raw_beta_packed
                if grad_scale is not None:
                    raw_beta = ScaleBackward.apply(raw_beta, grad_scale)
                beta = NormalizePackedBackward.apply(raw_beta, lengths, node_ids)
                assert isinstance(beta, torch.Tensor)
                s_prev = previous_update.detach().to(update.dtype)
                if pinned is not None:
                    s_prev = s_prev.masked_fill(pinned[:, None], 0.0)
                update = update + ((beta * g_gate) * s_prev if g_gate is not None else beta * s_prev)
            if self.conserve_momentum and raw_gradient is not None:
                update = self._apply_momentum_conservation_packed(
                    update, raw_gradient, inertia_diag, pinned, lengths, node_ids,
                    previous_gradient, previous_update,
                )
            return update, log_scale, next_latent
        finally:
            if _p:
                _prof.pop()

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
        return History.zeros(
            positions, self.initial_scale, latent_dim=self.latent_dim, krylov_dim=self.krylov_dim,
        )

    def scale_controller(self, features: torch.Tensor) -> torch.Tensor:
        return 2.0 * torch.tanh(self.scale_head(features) / 2.0) - 1.0


__all__ = [
    "COARSEN_PASSES",
    "FILM_HIDDEN",
    "KrylovState",
    "INTERFACE_DIM",
    "LATENT_DIM",
    "REGIME_DIM",
    "MultigridMeshGraph",
    "MultigridOptimizer",
    "ScaleBackward",
    "SpectralFiLM",
    "join_multigrid_graphs",
    "multigrid_node_features",
    "packed_multigrid_node_features",
]
