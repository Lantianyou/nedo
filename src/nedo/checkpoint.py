"""Centralized checkpoint serialization, schema normalization, and model loading."""
from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from .config import NetworkConfig

if TYPE_CHECKING:
    from .nn import OptimizerNetwork

CHECKPOINT_SCHEMA_VERSION = 2

_MULTIGRID_CONFIG_KEYS = (
    "coarse_depth",
    "coarse_levels",
    "post_smooth",
    "per_vertex_scale",
    "local_features",
    "latent_dim",
    "max_log_scale",
    "hessian_features",
    "step_anchor",
    "coarsen_mode",
    "target_coarsen_ratio",
    "amg_ratio_threshold",
    "offset_min",
    "offset_max",
    "coarse_skip",
)

def save_checkpoint(path: str | Path, payload: dict[str, Any]) -> None:
    """Atomically write a checkpoint dictionary to disk."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    with tmp.open("wb") as handle:
        torch.save(payload, handle)
    os.replace(tmp, target)


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    """Load a checkpoint tensor payload safely on CPU."""
    return torch.load(path, map_location="cpu", weights_only=True)


def inference_weights(checkpoint: dict[str, Any]) -> dict[str, Any]:
    """Extract a minimal, inference-only checkpoint dict compatible with all NeDO versions."""
    raw_state = checkpoint.get("network", checkpoint.get("model"))
    if raw_state is None:
        raise KeyError("Checkpoint is missing 'network' / 'model' state dict")
    network = {key: value.detach().cpu() for key, value in raw_state.items()}
    net_config = dict(checkpoint["config"]["network"])
    if not net_config.get("multigrid", False):
        net_config.pop("multigrid", None)
        for key in _MULTIGRID_CONFIG_KEYS:
            net_config.pop(key, None)
    else:
        defaults = NetworkConfig()
        for key in _MULTIGRID_CONFIG_KEYS:
            if key in net_config and net_config[key] == getattr(defaults, key):
                net_config.pop(key)
    return {
        "network": network,
        "config": {"network": net_config},
    }


def load_optimizer(
    path: str | Path,
    device: torch.device | str = "cuda",
    *,
    eval_mode: bool = True,
) -> OptimizerNetwork:
    """Load any NeDO checkpoint (flat, multigrid, or preconditioned) into an initialized optimizer."""
    from .nn import build_optimizer

    ckpt = load_checkpoint(path)
    raw_cfg = dict(ckpt["config"]["network"])
    valid_fields = {f.name for f in NetworkConfig.__dataclass_fields__.values()}
    filtered = {k: v for k, v in raw_cfg.items() if k in valid_fields}
    net = build_optimizer(**filtered).to(device)
    state_dict = ckpt.get("network", ckpt.get("model"))
    if state_dict is None:
        raise KeyError(f"Checkpoint {path} is missing 'network' / 'model' weights")
    net.load_state_dict(state_dict, strict=True)
    return net.eval() if eval_mode else net.train()


def build_optimizer_from_config(
    cfg: NetworkConfig,
    device: torch.device | str = "cuda",
    *,
    train: bool = True,
) -> OptimizerNetwork:
    """Instantiate an optimizer directly from a NetworkConfig dataclass."""
    from .nn import build_optimizer

    net = build_optimizer(**asdict(cfg)).to(device)
    return net.train() if train else net.eval()


__all__ = [
    "CHECKPOINT_SCHEMA_VERSION",
    "build_optimizer_from_config",
    "inference_weights",
    "load_checkpoint",
    "load_optimizer",
    "save_checkpoint",
]
