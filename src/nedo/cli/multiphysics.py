"""Typer subcommands for multi-physics specialist and generalist training."""
from __future__ import annotations

import sys

import typer

multiphysics_app = typer.Typer(
    name="multiphysics",
    help="Train specialist (Tet, ABD, Rod) or multi-physics generalist optimizers.",
    no_args_is_help=True,
)


def _forward_argv(module_main, extra_args: list[str]) -> None:
    prev = sys.argv
    try:
        sys.argv = [prev[0], *extra_args]
        module_main()
    finally:
        sys.argv = prev


@multiphysics_app.command(
    "tet",
    add_help_option=False,
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
    help="Train a 3D tetrahedral elasticity specialist.",
)
def train_tet_cmd(ctx: typer.Context) -> None:
    from ..train.multiphysics.tet import main

    _forward_argv(main, ctx.args)


@multiphysics_app.command(
    "abd",
    add_help_option=False,
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
    help="Train an articulated Affine Body Dynamics (ABD) specialist.",
)
def train_abd_cmd(ctx: typer.Context) -> None:
    from ..train.multiphysics.abd import main

    _forward_argv(main, ctx.args)


@multiphysics_app.command(
    "rod",
    add_help_option=False,
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
    help="Train a 1D discrete rod/cable specialist.",
)
def train_rod_cmd(ctx: typer.Context) -> None:
    from ..train.multiphysics.rod import main

    _forward_argv(main, ctx.args)


@multiphysics_app.command(
    "generalist",
    add_help_option=False,
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
    help="Train a unified multi-physics generalist optimizer (supports DDP).",
)
def train_generalist_cmd(ctx: typer.Context) -> None:
    from ..train.multiphysics.generalist import main

    _forward_argv(main, ctx.args)
