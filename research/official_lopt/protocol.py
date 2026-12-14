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
MAX_METRICS = (
    "edge_max", "bad_edge_fraction", "body_max_depth_mm", "inverted_fraction",
    "body_target_max_mm", "vt_dropped_last_query", "ee_dropped_last_query",
)


def native_maxima(rows: list[dict]) -> dict:
    maxima = {}
    for key in MAX_METRICS:
        if any(key in r for r in rows):
            if not all(key in r and math.isfinite(r[key]) and r[key] >= 0 for r in rows):
                raise ValueError(f"invalid or incomplete metric: {key}")
            maxima[key] = max(r[key] for r in rows)
    return maxima


def passes_edges(maxima: dict) -> bool:
    return maxima["edge_max"] <= 50 and maxima["bad_edge_fraction"] <= 0.05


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


def diagnostic_json(obj) -> str:
    """Retain failed observations as missing values in strict JSON. Never use on evidence."""
    def clean(item):
        if isinstance(item, dict):
            return {k: clean(v) for k, v in item.items()}
        if isinstance(item, list):
            return [clean(v) for v in item]
        return None if isinstance(item, float) and not math.isfinite(item) else item

    return json.dumps(clean(obj), indent=2, allow_nan=False) + "\n"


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
    if not finite_tree(rows) or not finite_tree(result):
        raise ValueError("nonfinite metric")
    for r in rows:
        if not r["energy"] or not all(math.isfinite(v) for v in r["energy"].values()):
            raise ValueError("missing or nonfinite energy")
        if not (0 <= r["bad_edge_fraction"] <= 1 and 0 <= r["edge_max"]):
            raise ValueError("invalid edge statistics")
        if name == "kick" and ("pair_contact" not in r["energy"] or "body_target_max_mm" not in r):
            raise ValueError("missing joint-body metrics")
        if spec["family"] == "tet" and (not 0 <= r["inverted_fraction"] <= 1
                                       or not math.isfinite(r["min_signed_volume"])):
            raise ValueError("invalid tet diagnostics")


def budgets(name: str) -> list[int]:
    return sorted({1, 2, 5, 10, 15, 30, SCENES[name]["iterations"]})


def cold_checks(name: str, data: dict):
    spec = SCENES[name]
    if (name not in COLD_SCENES or data["scene"] != name or data["protocol"] != "cold-rebuilt-fp32-v1"
            or data["source_sha256"] != PINS["source_sha256"] or data["ref_sha256"] != spec["ref_sha256"]
            or data["baseline"]["checkpoint_sha256"] != PINS["release_sha256"]
            or data["baseline"]["state_key"] != "network" or data["plan_sha256"] != spec["plan_sha256"]
            or any(data[k] != spec[k] for k in ("iterations", "total_steps", "family"))):
        raise ValueError(f"{name}: protocol mismatch")
    frames = frame_ids(spec["total_steps"])
    for key in ("release", "candidate"):
        if [p["frame"] for p in data[key]] != frames:
            raise ValueError(f"{name}: incomplete frames")
        for p in data[key]:
            if not finite_tree(p) or p["g0"] < 0 or set(p["by_k"]) != set(map(str, budgets(name))):
                raise ValueError(f"{name}: invalid probe or K")
            for k, v in p["by_k"].items():
                if (v["finite"] is not True or v["grad_norm"] < 0
                        or v["stationary_start"] != (p["g0"] <= 1e-12)
                        or not math.isclose(v["rel_grad"], v["grad_norm"] / max(p["g0"], 1e-12))
                        or v["endpoint_nonincrease"] != (v["energy"] <= p["e0"] + 1e-12 * max(1.0, abs(p["e0"])))):
                    raise ValueError(f"{name} frame {p['frame']} K={k}: inconsistent metrics")
    for a, b in zip(data["release"], data["candidate"], strict=True):
        if any(not math.isclose(a[key], b[key], rel_tol=1e-5, abs_tol=1e-7) for key in ("g0", "e0")):
            raise ValueError(f"{name} frame {a['frame']}: unequal initial conditions")
