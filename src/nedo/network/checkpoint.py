"""Atomic checkpoint serialization and safe loading for NPCO v2."""
from __future__ import annotations

import hashlib
import os
import warnings
from collections.abc import Mapping
from dataclasses import asdict, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import torch

from .npco import ModelEMA, NPCOv2Net

if TYPE_CHECKING:
    from ..solver.config import NPCOv2Config

NPCO_V2_SCHEMA_VERSION = 1

_LEGACY_UNIFIED_KEYS = frozenset({"w_d_train", "w_d_eval", "w_c_train", "w_c_eval"})


def tensor_state_sha256(state_dict: Mapping[str, torch.Tensor]) -> str:
    """Compute a deterministic SHA-256 fingerprint over a tensor ``state_dict``."""
    h = hashlib.sha256()
    for key in sorted(state_dict.keys()):
        tensor = state_dict[key].detach().cpu().contiguous()
        h.update(key.encode("utf-8"))
        h.update(b"\0")
        h.update(str(tensor.dtype).encode("utf-8"))
        h.update(b"\0")
        h.update(repr(tuple(tensor.shape)).encode("utf-8"))
        h.update(b"\0")
        h.update(tensor.numpy().tobytes())
    return h.hexdigest()


def save_npco_v2_checkpoint(
    path: str | Path,
    model: NPCOv2Net,
    cfg: NPCOv2Config,
    *,
    ema: ModelEMA | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    step: int = 0,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically write an NPCO v2 checkpoint to disk."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "schema_version": NPCO_V2_SCHEMA_VERSION,
        "arch": "npco_v2",
        "step": int(step),
        "config": asdict(cfg),
        "network": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    if ema is not None:
        payload["ema_network"] = {k: v.detach().cpu() for k, v in ema.shadow.state_dict().items()}
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if metadata is not None:
        payload["metadata"] = dict(metadata)

    tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("wb") as handle:
            torch.save(payload, handle)
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return target


def _config_from_dict(raw: Mapping[str, Any]) -> NPCOv2Config:
    from ..solver.config import NPCOv2Config

    valid_names = {f.name for f in fields(NPCOv2Config)}
    unknown = set(raw.keys()) - valid_names - _LEGACY_UNIFIED_KEYS
    if unknown:
        raise ValueError(f"Unknown NPCOv2Config keys in checkpoint: {sorted(unknown)}")

    cleaned: dict[str, Any] = {k: v for k, v in raw.items() if k in valid_names}
    for unified_key, eval_key, train_key in (
        ("w_d", "w_d_eval", "w_d_train"),
        ("w_c", "w_c_eval", "w_c_train"),
    ):
        if unified_key in cleaned:
            continue
        has_eval = eval_key in raw and raw[eval_key] is not None
        has_train = train_key in raw and raw[train_key] is not None
        if has_eval and has_train and float(raw[eval_key]) != float(raw[train_key]):
            warnings.warn(
                f"Checkpoint has mismatched legacy keys {train_key}={raw[train_key]!r} vs "
                f"{eval_key}={raw[eval_key]!r}; using {unified_key}={raw[eval_key]!r}.",
                stacklevel=3,
            )
        if has_eval:
            cleaned[unified_key] = float(raw[eval_key])
        elif has_train:
            cleaned[unified_key] = float(raw[train_key])
    return NPCOv2Config(**cleaned)


def load_npco_v2_checkpoint(
    path: str | Path,
    device: torch.device | str = "cuda",
    *,
    use_ema: bool | Literal["auto"] = "auto",
    eval_mode: bool = True,
) -> tuple[NPCOv2Net, NPCOv2Config, dict[str, Any]]:
    """Load an NPCO v2 checkpoint safely (``weights_only=True``) and return ``(model, cfg, metadata)``.

    Weight branch selection never falls back silently when EMA is explicitly requested:
      - ``use_ema=True`` requires ``'ema_network'`` to be present and raises ``KeyError`` if missing.
      - ``use_ema=False`` loads online ``'network'`` weights.
      - ``use_ema='auto'`` loads ``'ema_network'`` when present, otherwise ``'network'``.
    """
    if use_ema not in (True, False, "auto"):
        raise ValueError(f"use_ema must be True, False, or 'auto', got {use_ema!r}")
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(ckpt, Mapping):
        raise ValueError(f"Invalid NPCO v2 checkpoint payload at {path}")
    version = int(ckpt.get("schema_version", 0))
    if version != NPCO_V2_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported NPCO v2 checkpoint schema_version={version} (expected {NPCO_V2_SCHEMA_VERSION})"
        )
    if ckpt.get("arch") != "npco_v2":
        raise ValueError(f"Expected arch='npco_v2', got {ckpt.get('arch')!r}")

    raw_cfg = ckpt.get("config")
    if not isinstance(raw_cfg, Mapping):
        raise KeyError("NPCO v2 checkpoint is missing 'config' mapping")
    cfg = _config_from_dict(raw_cfg)

    has_ema = "ema_network" in ckpt and isinstance(ckpt.get("ema_network"), Mapping)
    if use_ema is True:
        if not has_ema:
            raise KeyError(
                f"NPCO v2 checkpoint at {path} has no 'ema_network' weights; "
                "pass use_ema=False to load online 'network' weights or use_ema='auto'."
            )
        weight_branch = "ema_network"
    elif use_ema is False:
        weight_branch = "network"
    else:
        weight_branch = "ema_network" if has_ema else "network"

    weights = ckpt.get(weight_branch)
    if not isinstance(weights, Mapping):
        raise KeyError(f"NPCO v2 checkpoint at {path} is missing {weight_branch!r} weights")

    dev = torch.device(device)
    model = NPCOv2Net(
        use_learned_vcycle=cfg.use_learned_vcycle,
        width=cfg.width,
        latent_dim=cfg.latent_dim,
        decouple_direction_scale=cfg.decouple_direction_scale,
    ).to(dev)

    model.load_state_dict(weights, strict=True)
    model.eval() if eval_mode else model.train()

    meta: dict[str, Any] = {
        "step": int(ckpt.get("step", 0)),
        "used_ema": bool(weight_branch == "ema_network"),
        "has_ema": bool(has_ema),
        "weight_branch": weight_branch,
        "weights_sha256": tensor_state_sha256(weights),
    }
    raw_meta = ckpt.get("metadata")
    if isinstance(raw_meta, Mapping):
        meta.update(raw_meta)
    return model, cfg, meta


save_checkpoint = save_npco_v2_checkpoint
load_checkpoint = load_npco_v2_checkpoint

__all__ = [
    "NPCO_V2_SCHEMA_VERSION",
    "load_checkpoint",
    "load_npco_v2_checkpoint",
    "save_checkpoint",
    "save_npco_v2_checkpoint",
    "tensor_state_sha256",
]
