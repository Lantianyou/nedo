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
    "edge_max",
    "bad_edge_fraction",
    "body_max_depth_mm",
    "inverted_fraction",
    "body_target_max_mm",
    "vt_dropped_last_query",
    "ee_dropped_last_query",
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
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def parse(raw):
    """Reject non-JSON numbers and ambiguous object keys in evidence."""

    def unique(items):
        data = dict(items)
        if len(data) != len(items):
            raise ValueError("duplicate JSON key")
        return data

    value = json.loads(raw, object_pairs_hook=unique)
    if not finite_tree(value):
        raise ValueError("nonfinite evidence")
    return value


def number(x):
    return type(x) in (float, int) and math.isfinite(x)


def telemetry(name):
    metrics = set("time seconds edge_p99 edge_max bad_edge_fraction".split())
    energy = set("inertia stretching bending gravity body_contact body_friction cloth_contact cloth_friction".split())
    if SCENES[name]["family"] == "tet":
        metrics.update(("inverted_fraction", "min_signed_volume"))
        energy.add("tet_elasticity")
    if SCENES[name]["family"] == "cloth" or name == "squishy-ball":
        metrics.update(("vt_max_candidates", "ee_max_candidates", "vt_dropped_last_query", "ee_dropped_last_query"))
        if name != "twist":
            metrics.add("body_max_depth_mm")
    if name in ("basketball", "breakdancing", "kick", "rumba"):
        energy.add("stitch")
        if name != "rumba":
            energy.add("attachment")
    if name == "kick":
        energy.add("pair_contact")
        metrics.update(
            (
                "iterations",
                "body_motion_max_mm",
                "body_target_max_mm",
                "body_target_rms_mm",
                "body_target_p99_mm",
                "joint_detections",
            )
        )
    return metrics, energy


def validate_source():
    import infer

    import nedo

    for module in (infer, nedo):
        if not Path(module.__file__).resolve().is_relative_to(ROOT.resolve()):
            raise RuntimeError(f"wrong official namespace: {module.__file__}")
    files = sorted(
        [ROOT / "infer.py", ROOT / "config.yaml", *(ROOT / "nedo").rglob("*.py"), *(ROOT / "examples").rglob("*.py")]
    )
    h = hashlib.sha256()
    for p in files:
        h.update(str(p.relative_to(ROOT)).encode() + b"\0" + p.read_bytes() + b"\0")
    if h.hexdigest() != PINS["source_sha256"] or sha(ROOT / "checkpoints/2026-12-08.pt") != PINS["release_sha256"]:
        raise ValueError("official source or release weights changed")


def plan_for(name: str) -> Path:
    path = ROOT / "examples/configs" / f"{name}.yaml"
    if sha(path) != SCENES[name]["plan_sha256"]:
        raise ValueError(f"scene plan changed: {name}")
    for relative, expected in SCENES[name]["assets"].items():
        if sha(ROOT.parent / relative) != expected:
            raise ValueError(f"changed scene asset: {relative}")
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
    if (
        result["status"] != "complete"
        or result["failure"]
        or result["case"] != name
        or result["steps"] != total
        or result["total_steps"] != total
    ):
        raise ValueError(f"incomplete rollout: {name}")
    if any(type(i) is not int for i in saved) or saved != [0, *schedule(total, spec["save_stride"])]:
        raise ValueError("wrong recorded frame IDs")
    if [row["step"] for row in rows] != schedule(total, spec["check_stride"]):
        raise ValueError("missing or duplicate metric frames")
    if not finite_tree(rows) or not finite_tree(result):
        raise ValueError("nonfinite metric")
    required, terms = telemetry(name)
    for r in rows:
        if (
            type(r["step"]) is not int
            or not required <= r.keys()
            or any(not number(r[k]) or (r[k] < 0 and k != "min_signed_volume") for k in required)
            or r["edge_p99"] > r["edge_max"]
            or any(type(r[k]) is not int for k in required if k.endswith(("_query", "_candidates")))
            or (name == "kick" and r["iterations"] != spec["iterations"])
        ):
            raise ValueError(f"{name}: invalid or incomplete native telemetry")
        if set(r["energy"]) != terms or not all(number(v) for v in r["energy"].values()):
            raise ValueError("missing or nonfinite energy")
        if not (0 <= r["bad_edge_fraction"] <= 1 and 0 <= r["edge_max"]):
            raise ValueError("invalid edge statistics")
        if spec["family"] == "tet" and (
            not 0 <= r["inverted_fraction"] <= 1 or not math.isfinite(r["min_signed_volume"])
        ):
            raise ValueError("invalid tet diagnostics")


def budgets(name: str) -> list[int]:
    return sorted({1, 2, 5, 10, 15, 30, SCENES[name]["iterations"]})


def cold_checks(name: str, data: dict):
    spec = SCENES[name]
    if (
        name not in COLD_SCENES
        or data["scene"] != name
        or data["protocol"] != "cold-rebuilt-fp32-v1"
        or data["source_sha256"] != PINS["source_sha256"]
        or data["ref_sha256"] != spec["ref_sha256"]
        or data["baseline"]["checkpoint_sha256"] != PINS["release_sha256"]
        or data["baseline"]["state_key"] != "network"
        or data["plan_sha256"] != spec["plan_sha256"]
        or any(data[k] != spec[k] for k in ("iterations", "total_steps", "family"))
    ):
        raise ValueError(f"{name}: protocol mismatch")
    frames = frame_ids(spec["total_steps"])
    for key in ("release", "candidate"):
        if [p["frame"] for p in data[key]] != frames:
            raise ValueError(f"{name}: incomplete frames")
        for p in data[key]:
            if (
                type(p["frame"]) is not int
                or not number(p["g0"])
                or not number(p["e0"])
                or not finite_tree(p)
                or p["g0"] < 0
                or set(p["by_k"]) != set(map(str, budgets(name)))
            ):
                raise ValueError(f"{name}: invalid probe or K")
            for k, v in p["by_k"].items():
                if (
                    v["finite"] is not True
                    or not all(number(v[m]) for m in ("grad_norm", "rel_grad", "energy"))
                    or v["grad_norm"] < 0
                    or not number(v["energy_drop"])
                    or v["energy_drop"] != p["e0"] - v["energy"]
                    or v["hit_1pct"] is not (v["endpoint_nonincrease"] and v["rel_grad"] <= 0.01)
                    or v["hit_5pct"] is not (v["endpoint_nonincrease"] and v["rel_grad"] <= 0.05)
                    or v["stationary_start"] is not (p["g0"] <= 1e-12)
                    or v["rel_grad"] != v["grad_norm"] / max(p["g0"], 1e-12)
                    or v["endpoint_nonincrease"] is not (v["energy"] <= p["e0"] + 1e-12 * max(1.0, abs(p["e0"])))
                ):
                    raise ValueError(f"{name} frame {p['frame']} K={k}: inconsistent metrics")
    for a, b in zip(data["release"], data["candidate"], strict=True):
        if any(not math.isclose(a[key], b[key], rel_tol=1e-5, abs_tol=1e-7) for key in ("g0", "e0")):
            raise ValueError(f"{name} frame {a['frame']}: unequal initial conditions")
