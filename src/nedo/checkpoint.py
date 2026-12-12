"""Centralized checkpoint serialization, schema normalization, and model loading."""
from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from pydantic import TypeAdapter

from .config import NetworkConfig
from .manifest import CheckpointLineage

if TYPE_CHECKING:
    from .nn import OptimizerNetwork

CHECKPOINT_SCHEMA_VERSION = 3

_FLAT_NETWORK_CONFIG_KEYS = frozenset({"width", "depth", "initial_scale", "multigrid"})
_MULTIGRID_CONFIG_KEYS: tuple[str, ...] = tuple(
    name for name in NetworkConfig.__dataclass_fields__ if name not in _FLAT_NETWORK_CONFIG_KEYS
)
_NETWORK_CONFIG_ADAPTER: TypeAdapter[NetworkConfig] = TypeAdapter(NetworkConfig)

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
    out: dict[str, Any] = {
        "network": network,
        "config": {"network": net_config},
    }
    if "schema_version" in checkpoint:
        out["schema_version"] = checkpoint["schema_version"]
    raw_lineage = checkpoint.get("lineage")
    if isinstance(raw_lineage, Mapping):
        lineage = CheckpointLineage.model_validate(raw_lineage).model_copy(update={"variant": "inference"})
        out["lineage"] = lineage.model_dump(mode="json")
    return out


def extract_lineage(checkpoint: Mapping[str, Any]) -> CheckpointLineage | None:
    """Validate and return checkpoint lineage metadata if present, else ``None``."""
    raw = checkpoint.get("lineage")
    if raw is None:
        return None
    return CheckpointLineage.model_validate(raw)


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
    valid_fields = set(NetworkConfig.__dataclass_fields__)
    filtered = {k: v for k, v in raw_cfg.items() if k in valid_fields}
    cfg = _NETWORK_CONFIG_ADAPTER.validate_python(filtered)
    net = build_optimizer(**asdict(cfg)).to(device)
    state_dict = ckpt.get("network", ckpt.get("model"))
    if state_dict is None:
        raise KeyError(f"Checkpoint {path} is missing 'network' / 'model' weights")
    net.load_state_dict(state_dict, strict=True)
    return net.eval() if eval_mode else net.train()


def adapt_optimizer_state_dict(
    network: OptimizerNetwork, state_dict: Mapping[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Adapt a Foundation V2 checkpoint for warm-starting ``network`` (extended architecture).

    Returns ``(state_dict_to_load, notes)``; ``load_state_dict(..., strict=False)`` then accepts the result.

    - ``interface_features=True``: ``input_encoder[0].weight`` has ``INTERFACE_DIM`` extra input columns.  They are
      inserted as **zeros** right behind the Hessian block (in front of the latent block), so every V2 weight keeps
      multiplying the same feature and step-0 outputs are mathematically identical to V2.
    - ``spectral_film=True``: a V2 checkpoint has no ``film.*`` keys; the freshly built zero-initialised FiLM (the
      identity) is kept, again leaving step-0 outputs identical to V2.

    Any other ``input_encoder[0]`` column mismatch raises ``ValueError``.
    """
    from .nn.features import HESS_FRAME_DIM, INTERFACE_DIM, SECANT_DIM

    adapted = dict(state_dict)
    notes: dict[str, str] = {}
    key = "input_encoder.0.weight"
    source = adapted.get(key)
    encoder = getattr(network, "input_encoder", None)
    if source is None or encoder is None:
        return adapted, notes
    first = encoder[0]
    if not isinstance(first, torch.nn.Linear) or tuple(source.shape) == tuple(first.weight.shape):
        return adapted, notes
    cols_old, cols_new = int(source.shape[1]), int(first.weight.shape[1])
    delta = cols_new - cols_old
    extra_dims = [
        d for flag, d in (
            (getattr(network, "interface_features", False), INTERFACE_DIM),
            (getattr(network, "secant_momentum", False), SECANT_DIM),
            (getattr(network, "hessian_frame", False), HESS_FRAME_DIM),
        )
        if flag
    ]
    allowed_deltas: set[int] = set()
    for mask in range(1, 1 << len(extra_dims)):
        allowed_deltas.add(sum(extra_dims[i] for i in range(len(extra_dims)) if (mask >> i) & 1))
    if delta not in allowed_deltas or int(source.shape[0]) != int(first.weight.shape[0]):
        raise ValueError(
            f"{key} has {cols_old} input columns in the checkpoint but {cols_new} in the network; unsupported "
            "warm-start column expansion",
        )
    latent_head = adapted.get("latent_head.weight")
    latent_dim = 0 if latent_head is None else int(latent_head.shape[0]) // 2
    split = cols_old - latent_dim
    padded = source.new_zeros(first.weight.shape)
    padded[:, :split] = source[:, :split]
    padded[:, split + delta :] = source[:, split:]
    adapted[key] = padded
    notes[key] = f"inserted {delta} zero input columns at [{split}, {split + delta})"
    return adapted, notes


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
    "adapt_optimizer_state_dict",
    "build_optimizer_from_config",
    "extract_lineage",
    "inference_weights",
    "load_checkpoint",
    "load_optimizer",
    "save_checkpoint",
]
