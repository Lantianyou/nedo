"""Typer subcommands for benchmark evaluation (`bench_v2` and NPCO v2 certification)."""
from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any

import typer

eval_app = typer.Typer(
    name="eval",
    help="Run NeDO V2 benchmark and NPCO v2 certification suites.",
    no_args_is_help=True,
)


def _forward_argv(module_main: Callable[[], Any], extra_args: list[str]) -> None:
    prev = sys.argv
    try:
        sys.argv = [prev[0], *extra_args]
        rc = module_main()
        if isinstance(rc, int) and rc != 0:
            raise typer.Exit(code=rc)
    finally:
        sys.argv = prev


@eval_app.command(
    "bench",
    add_help_option=False,
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
    help="Run the unified NeDO V2 benchmark with NPCO v2 (`nedo.benchmark.unified_bench`).",
)
def eval_bench_cmd(ctx: typer.Context) -> None:
    from ..benchmark.unified_bench import main

    _forward_argv(main, ctx.args)


@eval_app.command(
    "npco",
    add_help_option=False,
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
    help="Certify an NPCO v2 checkpoint across Core 13, Extended 10, and HOI L2-MVP (`nedo.benchmark.eval_npco`).",
)
def eval_npco_cmd(ctx: typer.Context) -> None:
    from ..benchmark.eval_npco import main

    _forward_argv(main, ctx.args)


__all__ = ["eval_app"]
