"""Shared learning-rate schedules, EMA, Muon/AdamW parameter grouping, and packed optimizer step helpers."""
from __future__ import annotations

import copy
import math

import numpy as np
import torch
import torch.distributed as dist

from ... import profile as _prof
from ...nn import MeshGraph, OptimizerNetwork, extract_packed_features, forward_packed_step
from ...state import History


class ModelEMA:
    """Exponential moving average of network parameters with warmup ramp for multi-physics stability."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.999) -> None:
        if not (0.0 <= decay < 1.0):
            raise ValueError(f"EMA decay must lie in [0, 1), got {decay}")
        self.decay = float(decay)
        self.updates = 0
        self.shadow: dict[str, torch.Tensor] = {
            k: v.detach().clone() for k, v in model.state_dict().items()
        }

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        fp_dst: list[torch.Tensor] = []
        fp_src: list[torch.Tensor] = []
        for k, v in model.state_dict().items():
            src = v.detach()
            dst = self.shadow.get(k)
            if dst is None or dst.shape != src.shape or dst.device != src.device:
                self.shadow[k] = src.clone()
            elif src.is_floating_point() and dst.dtype == src.dtype:
                fp_dst.append(dst)
                fp_src.append(src)
            elif src.is_floating_point():
                dst.lerp_(src, 1.0 - d)
            else:
                dst.copy_(src)
        if fp_dst:
            torch._foreach_lerp_(fp_dst, fp_src, 1.0 - d)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().clone() for k, v in self.shadow.items()}

    def load_state_dict(self, state: dict[str, torch.Tensor], *, device: torch.device | None = None) -> None:
        self.shadow = {
            k: (v.detach().to(device).clone() if device is not None else v.detach().clone())
            for k, v in state.items()
        }

    def copy_to(self, model: torch.nn.Module) -> None:
        model.load_state_dict(self.shadow, strict=True)

    def clone_module(self, model: torch.nn.Module) -> torch.nn.Module:
        ema_model = copy.deepcopy(model)
        ema_model.load_state_dict(self.shadow, strict=True)
        return ema_model


def sync_ddp_k_steps(k_local: int, device: torch.device, enabled: bool = True) -> int:
    """Broadcast rank 0's sampled unroll length ``k_steps`` to all DDP ranks to eliminate barrier idle wait."""
    if enabled and dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        t = torch.tensor([int(k_local)], dtype=torch.int64, device=device)
        dist.broadcast(t, src=0)
        return int(t.item())
    return int(k_local)


def select_episode_indices(
    rng: np.random.Generator,
    sizes: list[int],
    batch_size: int,
    max_verts: int = 0,
) -> list[int]:
    """Sample up to ``batch_size`` unique episode indices, honoring an optional vertex budget.

    Always selects at least one episode even when that single episode exceeds ``max_verts``.
    """
    n = len(sizes)
    if n == 0:
        return []
    k = min(max(1, int(batch_size)), n)
    order = rng.permutation(n).tolist()
    if max_verts <= 0:
        return order[:k]
    selected: list[int] = []
    total = 0
    for idx in order:
        sz = int(sizes[idx])
        if selected and total + sz > max_verts:
            continue
        selected.append(idx)
        total += sz
        if len(selected) >= k:
            break
    return selected if selected else [order[0]]


def cosine_lr(step: int, total_steps: int, lr_max: float, lr_min: float, warmup: int = 500) -> float:
    """Linear warmup followed by cosine decay from ``lr_max`` to ``lr_min``."""
    if warmup > 0 and step < warmup:
        return lr_max * (step + 1) / warmup
    t = min(1.0, max(0.0, (step - warmup) / max(1, total_steps - warmup)))
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * t))


def build_optimizers(
    network: OptimizerNetwork, lr: float, weight_decay: float = 1e-6,
) -> list[torch.optim.Optimizer]:
    """Build Muon (hidden 2D matrices) + AdamW (biases, norms, output heads), falling back to AdamW."""
    muon_params: list[torch.nn.Parameter] = []
    adam_params: list[torch.nn.Parameter] = []
    output_heads: list[torch.nn.Module] = [network.direction_head[-1], network.scale_head[-1]]
    latent_head = getattr(network, "latent_head", None)
    if isinstance(latent_head, torch.nn.Module):
        output_heads.append(latent_head)
    coarse_head = getattr(network, "coarse_update_head", None)
    if isinstance(coarse_head, torch.nn.Module):
        output_heads.append(coarse_head)
    film = getattr(network, "film", None)
    if film is not None and isinstance(getattr(film, "last", None), torch.nn.Module):
        output_heads.append(film.last)
    coarse_attn = getattr(network, "coarse_attn_block", None)
    if coarse_attn is not None and isinstance(getattr(coarse_attn, "out_proj", None), torch.nn.Module):
        output_heads.append(coarse_attn.out_proj)
    physics_moe = getattr(network, "physics_moe_layer", None)
    if physics_moe is not None and isinstance(getattr(physics_moe, "router", None), torch.nn.Module):
        output_heads.append(physics_moe.router)
    momentum_head = getattr(network, "momentum_head", None)
    if isinstance(momentum_head, torch.nn.Module):
        output_heads.append(momentum_head)
    for extra_head_name in ("restrict_torque_proj", "coarse_rot_head", "coarse_rigid_scale_head", "scale_gap_in_proj", "scale_gap_out_proj"):
        extra_head = getattr(network, extra_head_name, None)
        if isinstance(extra_head, torch.nn.Module):
            output_heads.append(extra_head)
    out_ids = {id(p) for h in output_heads for p in h.parameters()}
    for p in network.parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 2 and id(p) not in out_ids:
            muon_params.append(p)
        else:
            adam_params.append(p)
    opts: list[torch.optim.Optimizer] = []
    if muon_params and hasattr(torch.optim, "Muon"):
        opts.append(
            torch.optim.Muon(muon_params, lr=lr, weight_decay=weight_decay, adjust_lr_fn="match_rms_adamw"),
        )
        if adam_params:
            opts.append(torch.optim.AdamW(adam_params, lr=lr, weight_decay=weight_decay))
    else:
        opts.append(torch.optim.AdamW(list(network.parameters()), lr=lr, weight_decay=weight_decay))
    return opts


def parameter_groups(network: OptimizerNetwork) -> dict[str, list[int]]:
    """Map architectural layer groups to indices in ``list(network.parameters())``."""
    groups: dict[str, list[int]] = {
        "encoder": [],
        "fine_blocks": [],
        "coarse_blocks": [],
        "output_head": [],
    }
    for idx, (name, p) in enumerate(network.named_parameters()):
        if not p.requires_grad:
            continue
        if name.startswith("input_encoder"):
            groups["encoder"].append(idx)
        elif name.startswith(("coarse_block", "coarse_attn_block", "coarse_out_norm", "restrict_", "prolong_")):
            groups["coarse_blocks"].append(idx)
        elif name.startswith(("blocks", "post_block")):
            groups["fine_blocks"].append(idx)
        else:
            groups["output_head"].append(idx)
    return groups


def net_step_packed(
    net: OptimizerNetwork,
    grad: torch.Tensor,
    last_grad: torch.Tensor,
    last_upd: torch.Tensor,
    log_scale: torch.Tensor,
    latent: torch.Tensor | None,
    pinned: torch.Tensor,
    lengths: torch.Tensor,
    node_ids: torch.Tensor,
    graph: MeshGraph,
    hess6: torch.Tensor | None,
    inertia_diag: torch.Tensor | None,
    *,
    grad_scale: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
    krylov_g_rem: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Run one packed-batch forward step across any flat or multigrid optimizer."""
    hist = History(last_grad, last_upd, log_scale, latent)
    if _prof.ENABLED:
        with _prof.nvtx_range("train.features_packed"):
            features, raw_grad = extract_packed_features(
                net,
                gradient=grad,
                history=hist,
                pinned=pinned,
                lengths=lengths,
                node_ids=node_ids,
                graph=graph,
                hessian6=hess6,
                inertia_diag=inertia_diag,
                return_newton=False,
            )
    else:
        features, raw_grad = extract_packed_features(
            net,
            gradient=grad,
            history=hist,
            pinned=pinned,
            lengths=lengths,
            node_ids=node_ids,
            graph=graph,
            hessian6=hess6,
            inertia_diag=inertia_diag,
            return_newton=False,
        )
    if _prof.ENABLED:
        with _prof.nvtx_range("train.net_forward_packed"):
            updates, next_log_scale, next_latent = forward_packed_step(
                net,
                features,
                graph,
                log_scale,
                lengths,
                node_ids,
                previous_latent=latent,
                pinned=pinned,
                grad_scale=grad_scale,
                previous_update=last_upd,
                raw_gradient=raw_grad,
                positions=positions,
                hessian6=hess6,
                inertia_diag=inertia_diag,
                previous_gradient=last_grad,
                krylov_g_rem=krylov_g_rem,
            )
    else:
        updates, next_log_scale, next_latent = forward_packed_step(
            net,
            features,
            graph,
            log_scale,
            lengths,
            node_ids,
            previous_latent=latent,
            pinned=pinned,
            grad_scale=grad_scale,
            previous_update=last_upd,
            raw_gradient=raw_grad,
            positions=positions,
            hessian6=hess6,
            inertia_diag=inertia_diag,
            previous_gradient=last_grad,
            krylov_g_rem=krylov_g_rem,
        )
    return updates, next_log_scale, next_latent, raw_grad


def _unroll_weights(k_steps: int, mode: str) -> list[float]:
    if k_steps <= 1:
        return [1.0]
    if mode == "uniform":
        return [1.0 / k_steps] * k_steps
    if mode == "linear":
        denom = k_steps * (k_steps + 1) / 2.0
        return [(k + 1) / denom for k in range(k_steps)]
    raise ValueError(f"Unknown unroll_weight_mode: {mode!r}")


__all__ = [
    "ModelEMA",
    "_unroll_weights",
    "build_optimizers",
    "cosine_lr",
    "net_step_packed",
    "parameter_groups",
    "select_episode_indices",
]
