"""Validate canonical NPCO v2 training configuration on CPU before acquiring a lane."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
from collections.abc import Mapping
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any


def valid_name(name: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,119}", name):
        raise ValueError(f"Invalid run name {name!r}")
    return name


def digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


def _is_config_file_only(options: list[str]) -> Path | None:
    if len(options) != 2 or options[0] not in {"--network-config", "--config"}:
        return None
    p = Path(options[1])
    if options[0] == "--network-config" or p.suffix.lower() in {".json", ".yaml", ".yml"}:
        return p
    return None


def _load_structured_file(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        raw = json.loads(text)
    else:
        import yaml

        raw = yaml.safe_load(text) or {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"Expected mapping in config file {path}")
    return dict(raw)


def _validate_npco_config(cfg: Any, *, allow_eager: bool) -> None:
    from nedo.solver.config import NPCOv2Config

    if not isinstance(cfg, NPCOv2Config):
        raise TypeError(f"Expected NPCOv2Config, got {type(cfg).__name__}")
    raw = asdict(cfg)
    for k, v in raw.items():
        if isinstance(v, float) and not math.isfinite(v):
            raise ValueError(f"Non-finite NPCOv2Config.{k}={v!r}")
    if cfg.width < 1 or cfg.latent_dim < 1:
        raise ValueError(f"Invalid network dimensions: width={cfg.width}, latent_dim={cfg.latent_dim}")
    if cfg.secant_mem < 1 or cfg.bptt_window < 1:
        raise ValueError(f"Invalid secant_mem={cfg.secant_mem} or bptt_window={cfg.bptt_window}")
    if cfg.amg_refresh_interval < 1 or cfg.amg_frame_refresh < 1:
        raise ValueError(
            f"Invalid AMG refresh intervals: iter={cfg.amg_refresh_interval}, frame={cfg.amg_frame_refresh}"
        )
    if cfg.w_d < 0.0 or cfg.w_c < 0.0 or cfg.amg_contact_mult < 0.0:
        raise ValueError(
            f"Negative trust/contact weights: w_d={cfg.w_d}, w_c={cfg.w_c}, amg_contact_mult={cfg.amg_contact_mult}"
        )
    if cfg.proposal_vcycle_clip <= 0.0 or cfg.subspace_reg_eps <= 0.0 or cfg.tier1_init_step <= 0.0:
        raise ValueError(
            "Positive clip/reg/step required: "
            f"proposal_vcycle_clip={cfg.proposal_vcycle_clip}, "
            f"subspace_reg_eps={cfg.subspace_reg_eps}, tier1_init_step={cfg.tier1_init_step}"
        )
    if cfg.tier1_n_cg < 0 or cfg.max_escalations < 0:
        raise ValueError(f"Negative Tier-1 bounds: tier1_n_cg={cfg.tier1_n_cg}, max_escalations={cfg.max_escalations}")
    if cfg.subspace_mode not in ("anchored_4d", "num_2d"):
        raise ValueError(f"Invalid subspace_mode={cfg.subspace_mode!r}")
    if cfg.ls_mode not in ("continuous_quad_cubic", "discrete_armijo", "first_accept_quad_backtrack"):
        raise ValueError(f"Invalid ls_mode={cfg.ls_mode!r}")
    if cfg.graph_dispatch_mode not in ("auto", "cond_if", "chunk_c3", "eager"):
        raise ValueError(f"Invalid graph_dispatch_mode={cfg.graph_dispatch_mode!r}")
    if not cfg.use_fused_kernels and not allow_eager:
        raise ValueError(
            "Fused kernels disabled (use_fused_kernels=False). "
            "For an intentional eager experiment set NEDO_ALLOW_EAGER=1"
        )


def _json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return [_json_safe(v) for v in value]
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    return value


def check(options: list[str], mode: str | None = None, *, allow_eager: bool = False) -> dict[str, Any]:
    """Validate NPCO v2 training CLI arguments or config file on CPU."""
    import torch

    from nedo.network import NPCOv2Net, count_parameters
    from nedo.solver.config import NPCOv2Config
    from nedo.solver.unified import UnifiedSolver
    from nedo.train import cli as train_cli

    while options[:1] == ["--"]:
        options = options[1:]

    cfg_file = _is_config_file_only(options)
    if cfg_file is not None:
        raw = _load_structured_file(cfg_file)
        cfg_data = raw.get("config", raw.get("solver_config", raw.get("network_config", raw)))
        if not isinstance(cfg_data, Mapping):
            raise ValueError(f"Expected config mapping inside {cfg_file}")
        valid_fields = {f.name for f in fields(NPCOv2Config)}
        unknown = set(cfg_data.keys()) - valid_fields
        if unknown:
            raise ValueError(f"Unknown NPCOv2Config keys in {cfg_file}: {sorted(unknown)}")
        cfg = NPCOv2Config(**dict(cfg_data))
        settings: dict[str, Any] = asdict(cfg)
    else:
        if any(a.split("=")[0] in {"--out", "--out-dir", "--auto-bench"} for a in options):
            raise ValueError("Use the submission command to choose output and automatic evaluation")
        parser = train_cli.build_parser()
        opt_actions = getattr(parser, "_option_string_actions", {})
        out_flag = "--out-dir" if "--out-dir" in opt_actions else "--out"
        argv = [out_flag, "preflight", *options]
        if mode and "--auto-bench" in opt_actions:
            argv.extend(["--auto-bench", mode])
        try:
            args = parser.parse_args(argv)
        except SystemExit as exc:
            raise ValueError(f"Invalid training CLI arguments: {options}") from exc

        if args.steps < 1 or args.episodes_per_step < 1 or args.horizon < 1:
            raise ValueError(
                f"Expected positive steps/episodes/horizon, got steps={args.steps}, "
                f"episodes_per_step={args.episodes_per_step}, horizon={args.horizon}"
            )
        if args.save_interval < 1 or args.log_interval < 1:
            raise ValueError(
                f"Expected positive save/log intervals, got save={args.save_interval}, log={args.log_interval}"
            )
        for name in (
            "cloth_count",
            "tet_count",
            "coupled_per_combo",
            "hoi_count",
            "garment_count",
            "tet_untangle_count",
            "max_escalations_train",
        ):
            val = getattr(args, name, 0)
            if val < 0:
                raise ValueError(f"Expected non-negative {name}, got {val}")
        has_active_family = (
            args.cloth_count > 0
            or args.tet_count > 0
            or args.coupled_per_combo > 0
            or args.hoi_count > 0
            or (not args.no_contact_manip)
            or args.garment_count > 0
            or args.tet_untangle_count > 0
        )
        if not has_active_family:
            raise ValueError("Expected at least one active training family")
        if args.garment_count > 0:
            if args.dataset_root is None:
                raise ValueError("--dataset-root is required when --garment-count > 0")
            if args.garment_horizon < 1 or args.garment_family_slots < 1:
                raise ValueError("Expected positive garment_horizon and garment_family_slots")
        if not math.isfinite(args.lr) or args.lr <= 0.0:
            raise ValueError(f"Expected finite positive lr, got {args.lr}")
        if not math.isfinite(args.min_lr) or args.min_lr < 0.0 or args.min_lr > args.lr:
            raise ValueError(f"Expected 0 <= min_lr <= lr, got min_lr={args.min_lr}, lr={args.lr}")
        try:
            k_choices = [int(tok.strip()) for tok in str(args.k_choices).split(",") if tok.strip()]
        except ValueError as exc:
            raise ValueError(f"Invalid --k-choices={args.k_choices!r}") from exc
        if not k_choices or any(k < 1 for k in k_choices):
            raise ValueError(f"Expected positive integer --k-choices, got {args.k_choices!r}")

        default_cfg = NPCOv2Config()
        cfg = NPCOv2Config(
            width=int(args.width),
            latent_dim=int(args.latent_dim),
            use_learned_vcycle=True,
            w_d=(default_cfg.w_d if args.w_d is None else float(args.w_d)),
            w_c=(default_cfg.w_c if args.w_c is None else float(args.w_c)),
            bptt_window=1,
            use_fused_kernels=True,
        )
        settings = _json_safe(vars(args))
        settings.pop("out_dir", None)
        settings.pop("out", None)
        if mode is not None:
            settings["auto_bench"] = mode

    _validate_npco_config(cfg, allow_eager=allow_eager)

    model = NPCOv2Net(
        use_learned_vcycle=cfg.use_learned_vcycle,
        width=cfg.width,
        latent_dim=cfg.latent_dim,
    ).to(torch.device("cpu"))
    solver = UnifiedSolver(model=model, cfg=cfg)
    n_params = count_parameters(model)
    if n_params <= 0:
        raise ValueError("NPCOv2Net instantiated with zero parameters")

    cfg_dict = asdict(cfg)
    digest(cfg_dict)
    digest(settings)  # reject nonfinite values
    engine = "NPCOv2Fused" if solver.cfg.use_fused_kernels else "NPCOv2Eager"
    return {
        "status": "ok",
        "engine": engine,
        "arch": "npco_v2",
        "params": int(n_params),
        "config": cfg_dict,
        "options": settings,
    }


def reserve_training(root: Path, name: str, fingerprint: dict[str, Any]) -> str:
    """One durable intent per science configuration and one per output directory."""
    import fcntl

    valid_name(name)
    data = root / ".training-intents"
    data.mkdir(exist_ok=True, parents=True)
    opts = fingerprint.get("options")
    if isinstance(opts, dict):
        for init_key in ("init_weights", "init_checkpoint"):
            init_val = opts.get(init_key)
            if init_val:
                with Path(init_val).open("rb") as f:
                    opts[init_key] = hashlib.file_digest(f, "sha256").hexdigest()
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
    print(
        json.dumps(
            {
                "status": report["status"],
                "engine": report["engine"],
                "arch": report["arch"],
                "params": report["params"],
                "config_sha256": digest(report["options"]),
            }
        )
    )
