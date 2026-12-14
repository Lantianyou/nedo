"""Prepare garment assets and cache 30 Hz source motions for training."""
from __future__ import annotations

import pickle
from dataclasses import asdict, field, replace
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import torch
import yaml
from pydantic import ConfigDict, Field
from pydantic.dataclasses import dataclass

_STRICT_CONFIG = ConfigDict(extra="forbid")

type _NonNegativeFloat = Annotated[float, Field(ge=0.0, allow_inf_nan=False)]

_DATA_PATH_FIELDS = ("smpl_root", "hood_root", "ccraft_root", "vto_root", "motion_root")


@dataclass(frozen=True, config=_STRICT_CONFIG)
class DataConfig:
    """Dataset roots, garment lists, and SMPL shape bounds."""

    smpl_root: str = "../datasets/SMPL_python_v.1.1.0"
    hood_root: str = "../datasets/hood_data"
    ccraft_root: str = "../datasets/ccraft_data"
    vto_root: str = "../datasets/vto-dataset/dress"
    motion_root: str = "../datasets/vto-dataset/motions_dress_shape01_30hz"
    hood_garments: list[str] = field(default_factory=lambda: [
        "tshirt", "dress", "longsleeve", "pants", "shorts", "tank", "tshirt_unzipped",
    ])
    ccraft_garments: list[str] = field(default_factory=list)
    body_shape_range: list[Annotated[float, Field(allow_inf_nan=False)]] = field(default_factory=lambda: [-3.0, 3.0])


@dataclass(frozen=True, config=_STRICT_CONFIG)
class PreparePhysicsConfig:
    """Minimal physics subset required by garment SMPL-X transfer during dataset preparation."""

    body_contact_radius: _NonNegativeFloat = 0.002


@dataclass(frozen=True, config=_STRICT_CONFIG)
class PrepareConfig:
    """Self-contained dataset preparation configuration (independent of legacy training configs)."""

    data: DataConfig = field(default_factory=DataConfig)
    physics: PreparePhysicsConfig = field(default_factory=PreparePhysicsConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _load_prepare_config_impl(path: Path, seen: frozenset[Path]) -> tuple[PrepareConfig, bool]:
    path = path.resolve()
    if path in seen:
        raise ValueError(f"Cyclic base_config reference detected at {path}")
    seen = seen | {path}
    root = path.parent
    raw = yaml.safe_load(path.read_text()) or {}

    base_ref = raw.get("base_config")
    if base_ref:
        parent, parent_has_data = _load_prepare_config_impl((root / base_ref).resolve(), seen)
    else:
        parent, parent_has_data = PrepareConfig(), False

    raw_data = dict(raw.get("data") or {})
    for key in _DATA_PATH_FIELDS:
        if key in raw_data:
            raw_data[key] = str((root / raw_data[key]).resolve())
    data = replace(parent.data, **raw_data)
    has_data = parent_has_data or ("data" in raw)
    if has_data and not parent_has_data:
        data = replace(data, **{key: str((root / getattr(data, key)).resolve()) for key in _DATA_PATH_FIELDS})

    raw_physics = raw.get("physics") or {}
    if isinstance(raw_physics, dict) and "body_contact_radius" in raw_physics:
        physics = replace(parent.physics, body_contact_radius=raw_physics["body_contact_radius"])
    else:
        physics = parent.physics

    return PrepareConfig(data=data, physics=physics), has_data


def load_prepare_config(path: str | Path) -> PrepareConfig:
    """Load dataset preparation settings from a YAML config, ignoring legacy ``network:``/``train:`` keys."""
    resolved = Path(path).resolve()
    cfg, has_data = _load_prepare_config_impl(resolved, frozenset())
    if not has_data:
        root = resolved.parent
        data = replace(cfg.data, **{key: str((root / getattr(cfg.data, key)).resolve()) for key in _DATA_PATH_FIELDS})
        cfg = replace(cfg, data=data)
    return cfg


def save_garment(raw: dict[str, Any], target: Path) -> None:
    asset: dict[str, Any] = {
        key: torch.as_tensor(np.asarray(raw[key]).copy()) for key in ("rest_pos", "faces", "node_type")
    }
    asset["rest_pos"] = asset["rest_pos"].float()
    asset["faces"] = asset["faces"].long()
    asset["gender"] = str(raw.get("gender", "female"))
    asset["lbs"] = {
        key: torch.as_tensor(np.asarray(raw["lbs"][key]).copy()).float()
        for key in ("v", "shapedirs", "posedirs", "lbs_weights")
    }
    torch.save(asset, target)
    print(f"Prepared {target.stem}: {len(asset['rest_pos'])} vertices", flush=True)


def prepare_garments(config: Any) -> None:
    """Prepare garment assets from a :class:`PrepareConfig` or any object exposing ``.data`` and ``.physics``."""
    data = config.data
    output = Path(data.hood_root) / "nedo_garments"
    output.mkdir(exist_ok=True)
    with (Path(data.hood_root) / "aux_data/garments_dict.pkl").open("rb") as handle:
        garments = pickle.load(handle)
    for name in data.hood_garments:
        save_garment(garments[name], output / f"{name}.pt")
    output = Path(data.ccraft_root) / "nedo_garments"
    if data.ccraft_garments:
        output.mkdir(exist_ok=True)
    for name in data.ccraft_garments:
        source = Path(data.ccraft_root) / "aux_data/garment_dicts/smpl" / f"{name}.pkl"
        convert = not source.exists()
        if convert:
            source = Path(data.ccraft_root) / "aux_data/garment_dicts/smplx" / f"{name}.pkl"
        with source.open("rb") as handle:
            raw = pickle.load(handle, encoding="latin1")
        if convert:
            from .smpl import transfer_smplx

            raw = transfer_smplx(
                raw,
                Path(data.ccraft_root) / "aux_data/body_models/canonical_meshes",
                data.smpl_root,
                config.physics.body_contact_radius,
            )
        save_garment(raw, output / f"{name}.pt")


def prepare_motions(config: Any) -> None:
    """Cache 30 Hz source motion sequences from a :class:`PrepareConfig` or any object exposing ``.data``."""
    data = config.data
    output = Path(data.motion_root)
    output.mkdir(exist_ok=True)
    paths = sorted((Path(data.vto_root) / "simulations").glob("dress_shape01_*.pkl"))
    for path in paths:
        with path.open("rb") as handle:
            raw = pickle.load(handle, encoding="latin1")
        np.savez_compressed(
            output / (path.stem + ".npz"),
            pose=np.asarray(raw["pose"], dtype=np.float32),
            translation=np.asarray(raw["translation"], dtype=np.float32),
        )
    print(f"Prepared {len(paths)} motion sequences", flush=True)


def prepare_dataset(config: Any) -> None:
    """Prepare garments and cached motions from a :class:`PrepareConfig` or any object with ``.data`` & ``.physics``."""
    prepare_garments(config)
    prepare_motions(config)


__all__ = [
    "DataConfig",
    "PrepareConfig",
    "PreparePhysicsConfig",
    "load_prepare_config",
    "prepare_dataset",
    "prepare_garments",
    "prepare_motions",
    "save_garment",
]
