"""Strict checkpoint identity and backend resolution for basketball diagnostics."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from research.official_lopt.acceptance import ENGINES, RELEASE
from research.official_lopt.protocol import PINS, ROOT, finite_tree, parse, sha

OFFICIAL_CKPT = ROOT / "checkpoints/2026-12-08.pt"
MODELS_PATH = Path(__file__).resolve().parents[2] / "research/official_lopt/models.py"
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
STATE_KEYS = {"online": "network", "ema": "ema_state_dict"}


@dataclass(frozen=True)
class CheckpointSpec:
    weights: Path
    sha256: str
    kind: str
    step: int
    is_release: bool


def release_spec() -> CheckpointSpec:
    return CheckpointSpec(
        weights=OFFICIAL_CKPT,
        sha256=RELEASE[0],
        kind=RELEASE[1],
        step=RELEASE[2],
        is_release=True,
    )


def add_checkpoint_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--weights", type=Path, default=None, help="absolute path to a checkpoint file")
    parser.add_argument("--sha256", type=str, default=None, help="expected 64-hex SHA-256 of --weights")
    parser.add_argument("--kind", choices=("online", "ema"), default=None, help="checkpoint tensor branch")
    parser.add_argument("--step", type=int, default=None, help="checkpoint training step (-1 only for pinned release)")


def has_custom_checkpoint_args(args: argparse.Namespace) -> bool:
    return any(getattr(args, name) is not None for name in ("weights", "sha256", "kind", "step"))


def resolve_checkpoint_spec(
    weights: Path | None,
    sha256: str | None,
    kind: str | None,
    step: int | None,
) -> CheckpointSpec:
    raw_flags = (weights, sha256, kind, step)
    if all(v is None for v in raw_flags):
        return release_spec()
    if any(v is None for v in raw_flags):
        raise ValueError("specify all of --weights, --sha256, --kind, and --step together")
    assert weights is not None and sha256 is not None and kind is not None and step is not None
    if not weights.is_absolute():
        raise ValueError("--weights must be an absolute path")
    if not SHA256_RE.fullmatch(sha256):
        raise ValueError("--sha256 must be a 64-character lowercase hex digest")
    if kind not in STATE_KEYS:
        raise ValueError(f"unsupported --kind: {kind!r}")
    if type(step) is not int:
        raise ValueError("--step must be an integer")

    is_release = sha256 == RELEASE[0] or weights == OFFICIAL_CKPT
    if is_release:
        if weights != OFFICIAL_CKPT or (sha256, kind, step) != RELEASE:
            raise ValueError("pinned release weights require the official path, release sha256, kind=online, and step=-1")
        return release_spec()
    if step <= 0:
        raise ValueError("trained checkpoint requires a positive --step")
    return CheckpointSpec(weights=weights, sha256=sha256, kind=kind, step=step, is_release=False)


def parse_checkpoint_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> CheckpointSpec:
    try:
        return resolve_checkpoint_spec(args.weights, args.sha256, args.kind, args.step)
    except ValueError as exc:
        parser.error(str(exc))


def expected_backend(arch: str, model_config: dict[str, Any]) -> str:
    if arch not in ENGINES:
        raise ValueError(f"unsupported architecture: {arch!r}")
    if arch == "official":
        width = model_config.get("width", 96)
        depth = model_config.get("depth", 1)
        return "FusedOptimizer" if width == 96 and depth == 1 else "LearnedOptimizer"
    if model_config.get("width") == 96 and model_config.get("depth") == 1:
        raise ValueError("ambiguous dispatch to official FP16 kernel")
    return ENGINES[arch]


def _sibling_meta_context(weights: Path, arch: str, expected_model_sha: str | None) -> str:
    meta_path = weights.parent / "meta.json"
    if not meta_path.is_file():
        return ""
    try:
        meta = json.loads(meta_path.read_text())
    except Exception:
        return ""
    details = []
    schema = meta.get("schema")
    if schema is not None:
        details.append(f"sibling meta.json schema={schema!r}")
    recorded = meta.get("model_source_sha256")
    if arch != "official" and recorded != expected_model_sha:
        details.append(f"model_source_sha256={recorded!r} != current {expected_model_sha!r}")
    source = meta.get("source_sha256")
    if source != PINS["source_sha256"]:
        details.append(f"source_sha256={source!r}")
    return f" ({'; '.join(details)})" if details else ""


def _check_sibling_metadata(
    weights: Path,
    arch: str,
    model_config: dict[str, Any],
    expected_model_sha: str | None,
    ema_decay: float | None,
) -> tuple[float | None, str | None]:
    meta_path = weights.parent / "meta.json"
    if meta_path.is_file():
        meta = parse(meta_path.read_bytes())
        if meta.get("arch") not in (None, arch):
            raise ValueError(f"sibling meta.json arch {meta.get('arch')!r} disagrees with checkpoint {arch!r}")
        if "model_config" in meta and meta["model_config"] != model_config:
            raise ValueError("sibling meta.json model_config disagrees with checkpoint")
        if "model_source_sha256" in meta and meta["model_source_sha256"] != expected_model_sha:
            raise ValueError("sibling meta.json model_source_sha256 disagrees with current models.py")
        if "source_sha256" in meta and meta["source_sha256"] != PINS["source_sha256"]:
            raise ValueError("sibling meta.json source_sha256 disagrees with pinned official source")
    train_sha = None
    source_path = weights.parent / "metadata.json"
    if source_path.is_file():
        training = parse(source_path.read_bytes())
        train_sha = training.get("sha")
        args = training.get("command", [])
        if isinstance(args, list) and "--ema-decay" in args:
            idx = args.index("--ema-decay")
            if idx + 1 >= len(args):
                raise ValueError("malformed --ema-decay in sibling metadata.json")
            decay = float(args[idx + 1])
            if not math.isfinite(decay):
                raise ValueError("nonfinite --ema-decay in sibling metadata.json")
            if ema_decay is not None and ema_decay != decay:
                raise ValueError("checkpoint EMA decay disagrees with job command")
            ema_decay = decay
    return ema_decay, train_sha


def load_verified_checkpoint(spec: CheckpointSpec) -> tuple[dict[str, Any], dict[str, Any]]:
    """Atomically read, hash, and strictly verify a checkpoint and its code identity."""
    import torch

    if not spec.weights.is_absolute():
        raise ValueError("checkpoint path must be absolute")
    if not spec.weights.is_file():
        raise FileNotFoundError(f"checkpoint not found: {spec.weights}")

    resolved = spec.weights.resolve()
    official_resolved = OFFICIAL_CKPT.resolve() if OFFICIAL_CKPT.exists() else OFFICIAL_CKPT
    if (resolved == official_resolved) != spec.is_release:
        raise ValueError("checkpoint path aliases pinned release weights inconsistently")

    data = spec.weights.read_bytes()
    actual_sha = hashlib.sha256(data).hexdigest()
    if actual_sha != spec.sha256:
        raise ValueError(f"checkpoint sha256 mismatch: expected {spec.sha256}, found {actual_sha}")

    raw = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    if not isinstance(raw, dict):
        raise ValueError("checkpoint payload must be a dict")

    state_key = STATE_KEYS[spec.kind]
    state = raw.get(state_key)
    if not isinstance(state, dict) or not state:
        raise ValueError(f"{spec.weights}: missing or empty {state_key}")
    if any(not isinstance(k, str) or not isinstance(v, torch.Tensor) for k, v in state.items()):
        raise ValueError(f"{spec.weights}: invalid tensor entries in {state_key}")
    if not all(bool(torch.isfinite(t).all()) for t in state.values()):
        raise ValueError(f"{spec.weights}: nonfinite values in {state_key}")

    if spec.is_release:
        step = raw.get("step", -1)
        if type(step) is not int or step != -1:
            raise ValueError(f"unexpected step {step!r} in release checkpoint")
        arch = raw.get("arch", "official")
        if arch != "official":
            raise ValueError(f"unexpected arch {arch!r} in release checkpoint")
        if "config" not in raw or not isinstance(raw["config"], dict) or not isinstance(raw["config"].get("network"), dict):
            raise ValueError("release checkpoint missing config.network")
        model_config = raw["config"]["network"]
        provenance = None
        model_source_sha = None
        ema_decay = None
        train_sha = None
    else:
        if "step" not in raw or type(raw["step"]) is not int or raw["step"] <= 0:
            raise ValueError(f"trained checkpoint must carry a positive integer step, found {raw.get('step')!r}")
        step = raw["step"]
        if step != spec.step:
            raise ValueError(f"expected step {spec.step}, found {step}")
        arch = raw.get("arch")
        if not isinstance(arch, str) or arch not in ENGINES:
            raise ValueError(f"trained checkpoint has missing or unsupported arch: {arch!r}")
        model_config = raw.get("model_config")
        if not isinstance(model_config, dict) or not finite_tree(model_config):
            raise ValueError("trained checkpoint missing valid model_config")
        if arch == "official" and isinstance(raw.get("config"), dict):
            cfg_net = raw["config"].get("network")
            if isinstance(cfg_net, dict) and cfg_net != model_config:
                raise ValueError("official checkpoint model_config disagrees with config.network")
        expected_model_sha = None if arch == "official" else sha(MODELS_PATH)
        provenance = raw.get("provenance")
        if not isinstance(provenance, dict):
            ctx = _sibling_meta_context(spec.weights, arch, expected_model_sha)
            raise ValueError(
                f"trained checkpoint missing provenance; cannot verify official source_sha256 and model_source_sha256{ctx}"
            )
        if not finite_tree(provenance):
            raise ValueError("checkpoint provenance contains nonfinite values")
        if provenance.get("source_sha256") != PINS["source_sha256"]:
            raise ValueError(
                f"checkpoint official source_sha256 mismatch: expected {PINS['source_sha256']}, "
                f"found {provenance.get('source_sha256')!r}"
            )
        if "model_source_sha256" not in provenance:
            raise ValueError("checkpoint provenance missing model_source_sha256")
        if provenance["model_source_sha256"] != expected_model_sha:
            raise ValueError(
                f"model implementation differs from training checkpoint: expected {expected_model_sha!r}, "
                f"found {provenance['model_source_sha256']!r}"
            )
        model_source_sha = expected_model_sha
        ema_decay = None
        if "ema_decay" in raw:
            ema_decay = float(raw["ema_decay"])
            if not math.isfinite(ema_decay) or not 0.0 <= ema_decay < 1.0:
                raise ValueError(f"invalid ema_decay: {raw['ema_decay']!r}")
        ema_decay, train_sha = _check_sibling_metadata(spec.weights, arch, model_config, expected_model_sha, ema_decay)

    backend = expected_backend(arch, model_config)
    n_params = sum(int(t.numel()) for t in state.values())
    if n_params <= 0:
        raise ValueError("checkpoint contains zero parameters")
    if "n_params" in raw and (type(raw["n_params"]) is not int or raw["n_params"] != n_params):
        raise ValueError(f"checkpoint n_params {raw['n_params']!r} disagrees with tensor count {n_params}")

    info: dict[str, Any] = {
        "arch": arch,
        "model_config": model_config,
        "step": step,
        "weights_kind": spec.kind,
        "state_key": state_key,
        "checkpoint_sha256": actual_sha,
        "weights": str(resolved),
        "n_params": n_params,
        "is_release": spec.is_release,
        "model_source_sha256": model_source_sha,
        "provenance": provenance,
        "expected_backend": backend,
    }
    if ema_decay is not None:
        info["ema_decay"] = ema_decay
    if train_sha is not None:
        info["train_sha"] = train_sha
    if not finite_tree(info):
        raise ValueError("nonfinite checkpoint metadata")
    return state, info


def verify_checkpoint_unchanged(model_meta: dict[str, Any]) -> None:
    if sha(Path(model_meta["weights"])) != model_meta["checkpoint_sha256"]:
        raise ValueError("checkpoint changed during evaluation")
    if model_meta["arch"] != "official" and sha(MODELS_PATH) != model_meta["model_source_sha256"]:
        raise ValueError("models.py changed during evaluation")
