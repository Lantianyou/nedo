"""Prepare garment assets and cache 30 Hz source motions for training."""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch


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


def prepare_garments(config) -> None:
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


def prepare_motions(config) -> None:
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


def prepare_dataset(config) -> None:
    prepare_garments(config)
    prepare_motions(config)


__all__ = ["prepare_dataset", "prepare_garments", "prepare_motions", "save_garment"]
