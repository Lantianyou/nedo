"""Separate batch scheduling from resets and measure actual exposure independently."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, fields

SPLIT = "split-v1"
OFFICIAL = "official"


def scheduled_slots(seed: int, step: int, size: int, count: int) -> list[int]:
    """Sample without replacement by independent random priorities, addressable by step."""
    if not 0 < count <= size or step < 1:
        raise ValueError("invalid batch schedule")
    prefix = f"nedo/{SPLIT}/{seed}/{step}/".encode()
    return sorted(range(size), key=lambda slot: hashlib.sha256(prefix + str(slot).encode()).digest())[:count]


def _episode_digest(episode) -> bytes:
    # Hash the realized sequence once, including generated body motion, material and boundary
    # conditions. Equal slot IDs alone say nothing about the data those slots currently hold.
    h = hashlib.sha256()
    seq = episode.sequence
    for field in fields(seq):
        value = getattr(seq, field.name)
        if hasattr(value, "detach"):
            arr = value.detach().cpu().contiguous().numpy()
            h.update(str((field.name, arr.dtype.str, arr.shape)).encode())
            h.update(arr.tobytes())
        else:
            h.update(json.dumps([field.name, value], allow_nan=False).encode())
    h.update(
        json.dumps(
            [asdict(episode.solver.model.material), episode.cloth_contact, episode.solver.config.iterations],
            sort_keys=True,
            allow_nan=False,
        ).encode()
    )
    return h.digest()


class Exposure:
    """Track immutable inputs. Simulated state is intentionally free to depend on the model."""

    def __init__(self):
        self._slots = {}

    def fingerprint(self, before: dict) -> str:
        h = hashlib.sha256()
        for slot, (ep, frame, iteration) in before.items():
            cached = self._slots.get(slot)
            if cached is None or cached[0] is not ep.sequence:
                cached = self._slots[slot] = (ep.sequence, _episode_digest(ep))
            h.update(f"{slot}/{frame}/{iteration}/".encode())
            h.update(cached[1])
        return h.hexdigest()


def compare_exposures(left, right):
    """Report divergence at the first affected step, even if the two schedules later rejoin."""
    from research.official_lopt.protocol import parse

    mismatches = {"selected": 0, "exposure_sha256": 0, "reset": 0}
    first = dict.fromkeys(mismatches)
    count = 0
    for a, b in zip(left, right, strict=True):
        x, y = parse(a), parse(b)
        if x["step"] != y["step"]:
            raise ValueError("different step ranges")
        count += 1
        for field in mismatches:
            if x[field] != y[field]:
                mismatches[field] += 1
                if first[field] is None:
                    first[field] = x["step"]
    if not count:
        raise ValueError("no matching training steps")
    return {
        "steps": count,
        "first_difference": first,
        "different_steps": mismatches,
        "same_exposure": not mismatches["selected"] and not mismatches["exposure_sha256"],
    }


def training_inputs(data):
    """Bind the sampled data pool, including motion file order, before training or resuming."""
    from pathlib import Path

    from research.official_lopt.protocol import sha

    from nedo.train.smpl import resolve_smpl_file

    paths = sorted(Path(data.motion_root).glob("*.npz"))
    for root, garments in ((data.hood_root, data.hood_garments), (data.ccraft_root, data.ccraft_garments)):
        paths.extend(Path(root) / "nedo_garments" / f"{g}.pt" for g in garments)
    for gender in ("female", "male", "neutral"):
        try:
            paths.append(resolve_smpl_file(Path(data.smpl_root), gender))
        except FileNotFoundError:
            continue  # Only genders needed by a garment are required by the dataset.
    return hashlib.sha256(json.dumps([(str(p), sha(p)) for p in paths]).encode()).hexdigest()
