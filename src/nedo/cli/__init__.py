"""Unified Typer CLI entrypoint for NeDO (`nedo`)."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Annotated

import typer

from .eval import eval_app
from .multiphysics import multiphysics_app

app = typer.Typer(
    name="nedo",
    help="NeDO — Neural Deformable & General Dynamics Optimizer.",
    no_args_is_help=True,
    pretty_exceptions_enable=False,
)
app.add_typer(eval_app, name="eval")
app.add_typer(multiphysics_app, name="multiphysics")


@app.command("infer")
def infer_cmd(
    config: Annotated[Path, typer.Option("--config", "-c", help="Path to scene YAML configuration.")],
    weights: Annotated[Path, typer.Option("--weights", "-w", help="Path to pretrained checkpoint (.pt).")],
    output: Annotated[Path, typer.Option("--output", "-o", help="Output directory for rollout.npz and metrics.")],
    profile_trace: Annotated[
        Path | None,
        typer.Option("--profile-trace", help="Optional output directory for PyTorch profiler trace and summary."),
    ] = None,
) -> None:
    """Run a physics simulation rollout from a scene config and checkpoint."""
    from ..inference import run_rollout

    run_rollout(config, weights, output, profile_trace=profile_trace)


@app.command("train")
def train_cmd(
    config: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path to training YAML configuration."),
    ] = Path("configs/train/cloth.yaml"),
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Output directory for logs and checkpoints."),
    ] = Path("outputs/train"),
    resume: Annotated[
        Path | None,
        typer.Option("--resume", "-r", help="Optional checkpoint to resume training from."),
    ] = None,
    steps: Annotated[
        int | None,
        typer.Option("--steps", help="Override total training steps."),
    ] = None,
) -> None:
    """Train a NeDO optimizer via self-supervised physical energy minimization."""
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

    from ..train import load_train_config, train

    train(load_train_config(config), output, resume=resume, steps=steps)


@app.command("prepare")
def prepare_cmd(
    config: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path to training YAML configuration."),
    ] = Path("configs/train/cloth.yaml"),
) -> None:
    """Prepare cached garment meshes and 30 Hz source motion sequences."""
    from ..data.prepare import prepare_dataset
    from ..train import load_train_config

    prepare_dataset(load_train_config(config))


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
    weights: Annotated[Path, typer.Argument(help="Checkpoint (.pt) file to inspect.")],
) -> None:
    """Inspect a NeDO checkpoint's architecture, parameter count, config, lineage, and fused backend."""
    from ..checkpoint import extract_lineage, load_checkpoint, load_optimizer
    from ..manifest import sha256_file
    from ..nn import fused_backend

    ckpt = load_checkpoint(weights)
    net = load_optimizer(weights, device="cpu", eval_mode=True)
    n_params = sum(p.numel() for p in net.parameters())
    backend = fused_backend(net)
    lineage = extract_lineage(ckpt)
    info = {
        "path": str(weights),
        "checkpoint_sha256": sha256_file(weights),
        "schema_version": ckpt.get("schema_version"),
        "architecture": type(net).__name__,
        "parameters": n_params,
        "fused_backend": None if backend is None else backend.__name__,
        "network_config": ckpt.get("config", {}).get("network", {}),
        "lineage": None if lineage is None else lineage.model_dump(mode="json"),
    }
    typer.echo(json.dumps(info, indent=2))


__all__ = ["app"]
