"""Pinned official benchmark inputs and shared completeness checks."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

ROOT = Path("/data/shared/assets/official_nedo_5f9e94f")
REFERENCE = ROOT.parent / "official_nedo_matched_ref_v2"
PINS = json.loads(Path(__file__).with_suffix(".json").read_text())
SCENES = PINS["scenes"]
COLD_SCENES = tuple(name for name in SCENES if name != "kick")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_source():
    import infer

    import nedo

    for module in (infer, nedo):
        if not Path(module.__file__).resolve().is_relative_to(ROOT.resolve()):
            raise RuntimeError(f"wrong official namespace: {module.__file__}")
    files = sorted([ROOT / "infer.py", ROOT / "config.yaml",
                    *(ROOT / "nedo").rglob("*.py"), *(ROOT / "examples").rglob("*.py")])
    h = hashlib.sha256()
    for p in files:
        h.update(str(p.relative_to(ROOT)).encode() + b"\0" + p.read_bytes() + b"\0")
    if h.hexdigest() != PINS["source_sha256"] or sha(ROOT / "checkpoints/2026-12-08.pt") != PINS["release_sha256"]:
        raise ValueError("official source or release weights changed")


def plan_for(name: str) -> Path:
    path = ROOT / "examples/configs" / f"{name}.yaml"
    if sha(path) != SCENES[name]["plan_sha256"]:
        raise ValueError(f"scene plan changed: {name}")
    return path


def frame_ids(total: int, count: int = 8):
    return [i * (total - 1) // (count - 1) for i in range(count)]


def schedule(total: int, stride: int):
    return [*range(stride, total, stride), total]


def finite_tree(obj):
    if isinstance(obj, dict):
        return all(finite_tree(v) for v in obj.values())
    if isinstance(obj, list):
        return all(finite_tree(v) for v in obj)
    return not isinstance(obj, float) or math.isfinite(obj)


def native_checks(name: str, result: dict, rows: list[dict], saved: list[int]) -> None:
    spec = SCENES[name]
    total = spec["total_steps"]
    if (result["status"] != "complete" or result["failure"] or result["case"] != name
            or result["steps"] != total or result["total_steps"] != total):
        raise ValueError(f"incomplete rollout: {name}")
    if saved != [0, *schedule(total, spec["save_stride"])]:
        raise ValueError("wrong recorded frame IDs")
    if [row["step"] for row in rows] != schedule(total, spec["check_stride"]):
        raise ValueError("missing or duplicate metric frames")
    if not finite_tree(rows):
        raise ValueError("nonfinite metric")
    for r in rows:
        if not r["energy"] or not all(math.isfinite(v) for v in r["energy"].values()):
            raise ValueError("missing or nonfinite energy")
        if not (0 <= r["bad_edge_fraction"] <= 1 and 0 <= r["edge_max"]):
            raise ValueError("invalid edge statistics")
        if name == "kick" and ("pair_contact" not in r["energy"] or "body_target_max_mm" not in r):
            raise ValueError("missing joint-body metrics")
        if spec["family"] == "tet" and "inverted_fraction" not in r:
            raise ValueError("missing tet diagnostics")
