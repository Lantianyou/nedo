"""Typer subcommands for benchmark evaluation (`bench_v2`)."""
from __future__ import annotations

import sys

import typer

eval_app = typer.Typer(
    name="eval",
    help="Run NeDO V2 benchmark suites (`bench_v2`).",
    no_args_is_help=True,
)


def _forward_argv(module_main, extra_args: list[str]) -> None:
    prev = sys.argv
    try:
        sys.argv = [prev[0], *extra_args]
        module_main()
    finally:
        sys.argv = prev


@eval_app.command(
    "bench",
    add_help_option=False,
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
    help="Run the unified NeDO V2 benchmark (`nedo.bench_v2.unified`).",
)
def eval_bench_cmd(ctx: typer.Context) -> None:
    from ..bench_v2.unified import main

    _forward_argv(main, ctx.args)
