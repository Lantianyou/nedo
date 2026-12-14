"""Unified Typer CLI entrypoint for NeDO (`nedo`)."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

import typer

from .eval import eval_app

app = typer.Typer(
    name="nedo",
    help="NeDO — Neural Deformable & General Dynamics Optimizer.",
    no_args_is_help=True,
    pretty_exceptions_enable=False,
)
app.add_typer(eval_app, name="eval")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@app.command("infer")
def infer_cmd(
    config: Annotated[Path, typer.Option("--config", "-c", help="Path to scene YAML configuration.")],
    weights: Annotated[Path, typer.Option("--weights", "-w", help="Path to NPCO v2 checkpoint (.pt).")],
    output: Annotated[Path, typer.Option("--output", "-o", help="Output directory for rollout.npz and metrics.")],
    profile_trace: Annotated[
        Path | None,
        typer.Option("--profile-trace", help="Optional output directory for PyTorch profiler trace and summary."),
    ] = None,
    amg_refresh_interval: Annotated[
        int | None,
        typer.Option(
            "--amg-refresh-interval",
            help="Explicit AMG refresh interval override (defaults to the checkpoint's trained value).",
        ),
    ] = None,
) -> None:
    """Run a physics simulation rollout from a scene config and NPCO v2 checkpoint."""
    from ..inference import run_rollout

    run_rollout(
        config,
        weights,
        output,
        profile_trace=profile_trace,
        amg_refresh_interval=amg_refresh_interval,
    )


@app.command(
    "train",
    add_help_option=False,
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
    help="Train an NPCO v2 model via the unified W=1 multi-family trainer (`nedo.train.cli`).",
)
def train_cmd(ctx: typer.Context) -> None:
    """Forward arguments to the canonical NPCO v2 training CLI."""
    from ..train.cli import main

    rc = main(list(ctx.args))
    if rc:
        raise typer.Exit(code=int(rc))


@app.command("prepare")
def prepare_cmd(
    config: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path to YAML configuration containing dataset paths."),
    ] = Path("configs/default.yaml"),
) -> None:
    """Prepare cached garment meshes and 30 Hz source motion sequences."""
    from ..data.prepare import load_prepare_config, prepare_dataset

    prepare_dataset(load_prepare_config(config))


@app.command("render")
def render_cmd(
    folder: Annotated[Path, typer.Argument(help="Rollout output directory containing rollout.npz.")],
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Output MP4 path (defaults to <folder>/rollout.mp4)."),
    ] = None,
) -> None:
    """Render a saved rollout to an MP4 video (requires PyVista)."""
    from ..render import render_rollout

    render_rollout(folder, output=output)


@app.command("inspect")
def inspect_cmd(
    weights: Annotated[Path, typer.Argument(help="NPCO v2 checkpoint (.pt) file to inspect.")],
) -> None:
    """Inspect a canonical NPCO v2 checkpoint's architecture, parameter count, config, and metadata."""
    from ..network.checkpoint import NPCO_V2_SCHEMA_VERSION, load_npco_v2_checkpoint
    from ..network.npco import count_parameters

    model, cfg, meta = load_npco_v2_checkpoint(weights, device="cpu", use_ema="auto", eval_mode=True)
    step = int(meta.get("step", 0))
    used_ema = bool(meta.get("used_ema", False))
    has_ema = bool(meta.get("has_ema", False))
    weight_branch = str(meta.get("weight_branch", "network"))
    weights_sha256 = str(meta.get("weights_sha256", ""))
    extra_meta = {
        k: v
        for k, v in meta.items()
        if k not in ("step", "used_ema", "has_ema", "weight_branch", "weights_sha256")
    }
    info = {
        "path": str(weights),
        "sha256": _sha256_file(weights),
        "weights_sha256": weights_sha256,
        "arch": "npco_v2",
        "schema_version": NPCO_V2_SCHEMA_VERSION,
        "step": step,
        "used_ema": used_ema,
        "has_ema": has_ema,
        "weight_branch": weight_branch,
        "parameters": count_parameters(model),
        "config": asdict(cfg),
        "metadata": extra_meta,
    }
    typer.echo(json.dumps(info, indent=2, default=str))


__all__ = ["app"]
