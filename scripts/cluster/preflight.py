"""Validate the actual training configuration on CPU before acquiring a lane."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path


def valid_name(name: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,119}", name):
        raise ValueError(f"Invalid run name {name!r}")
    return name


def digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


def _is_json_network_config(options: list[str]) -> Path | None:
    if len(options) != 2 or options[0] not in {"--network-config", "--config"}:
        return None
    p = Path(options[1])
    if options[0] == "--network-config" or p.suffix.lower() == ".json":
        return p
    return None


def check(options: list[str], mode: str | None = None, *, allow_eager: bool = False) -> dict:
    import torch

    from nedo.checkpoint import build_optimizer_from_config
    from nedo.config import NetworkConfig
    from nedo.nn import fused_backend
    from nedo.train.multiphysics.config import (
        ALL_FAMILIES,
        _parse_kv_float,
        _parse_kv_int,
        _parse_kv_str,
        parse_generalist_config,
    )

    while options[:1] == ["--"]:
        options = options[1:]
    json_cfg_path = _is_json_network_config(options)
    if json_cfg_path is not None:
        raw = json.loads(json_cfg_path.read_text(encoding="utf-8"))
        net_data = raw["network_config"] if "network_config" in raw else raw
        cfg = NetworkConfig(**net_data)
        settings = cfg.model_dump() if hasattr(cfg, "model_dump") else vars(cfg)
    else:
        if any(a.split("=")[0] in {"--out", "--auto-bench"} for a in options):
            raise ValueError("Use the submission command to choose output and automatic evaluation")
        args = parse_generalist_config(["--out", "preflight", *options, *(["--auto-bench", mode] if mode else [])])
        families = args.parsed_families()
        if len(set(families)) != len(families):
            raise ValueError("Expected unique, known training families")
        for spec in (args.batch_spec, args.pool_spec):
            sizes = _parse_kv_int(spec, {})
            if set(sizes) - set(ALL_FAMILIES) or any(v <= 0 for v in sizes.values()):
                raise ValueError(f"Invalid family sizes {spec}")
        weights = _parse_kv_float(args.weight_spec, {})
        norms = _parse_kv_str(args.family_grad_norm_spec, {})
        if (set(weights) | set(norms)) - set(ALL_FAMILIES) or set(norms.values()) - {"l2", "asinh"}:
            raise ValueError("Invalid per-family weight or norm")
        if any(not math.isfinite(w) or w < 0 for w in weights.values()) or not any(
            weights.get(f, 1.0) > 0 for f in families
        ):
            raise ValueError("Expected positive training weight")
        if args.sa_amg_cotrain and (
            "proc_cloth" not in families
            or not weights.get("proc_cloth", 1.0)
            or args.krylov_dim <= 0
            or args.sa_amg_nn_residual <= 0
        ):
            raise ValueError("Inactive co-training: require proc_cloth, Krylov and a positive neural residual")
        settings = args.to_args_dict()
        settings.pop("out", None)
        cfg = args.to_network_config()
    if min(cfg.depth, cfg.coarse_depth, cfg.width) < 1 or cfg.offset_min >= cfg.offset_max:
        raise ValueError("Invalid network dimensions or scale interval")
    network = build_optimizer_from_config(cfg, torch.device("cpu"), train=False)
    engine = fused_backend(network)
    if engine is None and not allow_eager:
        raise ValueError(
            f"Fused backend unavailable (depth={cfg.depth}). For an intentional eager experiment set NEDO_ALLOW_EAGER=1"
        )
    digest(settings)  # reject nonfinite values
    return {"engine": engine.__name__ if engine else "eager", "options": settings}


def reserve_training(root: Path, name: str, fingerprint: dict) -> str:
    """One durable intent per science configuration and one per output directory."""
    import fcntl

    valid_name(name)
    data = root / ".training-intents"
    data.mkdir(exist_ok=True, parents=True)
    init = fingerprint["options"].get("init_weights")
    if init:
        with Path(init).open("rb") as f:
            fingerprint["options"]["init_weights"] = hashlib.file_digest(f, "sha256").hexdigest()
    key = digest(fingerprint)
    with (data / ".lock").open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        record = data / (key + ".json")
        if record.exists():
            previous = json.loads(record.read_text())["name"]
            raise ValueError(f"Duplicate training {previous}. Use a distinct NEDO_REPLICATE for intentional repeats.")
        slot = data / ("run-" + name)
        if (root / name).exists() or slot.exists():
            raise ValueError(f"Output name is already used: {name}")
        slot.write_text(key)
        tmp = record.with_suffix(".tmp")
        tmp.write_text(json.dumps({"name": name, **fingerprint}))
        tmp.replace(record)
    return key


if __name__ == "__main__":
    options = sys.argv[1:]
    mode = "funnel" if options[:1] == ["--funnel"] else None
    report = check(options[1:] if mode else options, mode, allow_eager=os.environ.get("NEDO_ALLOW_EAGER") == "1")
    print(json.dumps({"engine": report["engine"], "config_sha256": digest(report["options"])}))
