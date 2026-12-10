"""Typer subcommands for running multi-physics benchmarks and metric aggregation."""
from __future__ import annotations

import sys
from typing import Annotated

import typer

eval_app = typer.Typer(
    name="eval",
    help="Run unified and per-family physics benchmarks.",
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
    "suite",
    add_help_option=False,
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
    help="Run the unified 30-scene 4-family benchmark suite (Cloth, Tet, ABD, Rod).",
)
def eval_suite_cmd(ctx: typer.Context) -> None:
    from ..eval.suite import main

    _forward_argv(main, ctx.args)


@eval_app.command(
    "cloth",
    add_help_option=False,
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
    help="Run the cloth DAT/IPC benchmark suite.",
)
def eval_cloth_cmd(ctx: typer.Context) -> None:
    from ..eval.cloth_suite import main

    _forward_argv(main, ctx.args)


@eval_app.command(
    "tet",
    add_help_option=False,
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
    help="Run 3D tetrahedral locking & heterogeneity crucibles.",
)
def eval_tet_cmd(ctx: typer.Context) -> None:
    from ..eval.tet_benchmarks import main

    _forward_argv(main, ctx.args)


@eval_app.command(
    "abd",
    add_help_option=False,
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
    help="Run articulated Affine Body Dynamics (ABD) & rigid-soft coupling crucibles.",
)
def eval_abd_cmd(ctx: typer.Context) -> None:
    from ..eval.abd_benchmarks import main

    _forward_argv(main, ctx.args)


@eval_app.command(
    "coupled",
    add_help_option=False,
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
    help="Run the fixed 20-scene Coupled OOD Crucible (ABD+Cloth, ABD+Tet, Rod+Cloth, Rod+ABD, 4-Way).",
)
def eval_coupled_cmd(ctx: typer.Context) -> None:
    from ..eval.coupled_benchmarks import main

    _forward_argv(main, ctx.args)


@eval_app.command(
    "gate",
    add_help_option=False,
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
    help="Run the Phase 0 Scaling Gate (E2E 10k CUDA-Graph + 20 Coupled OOD + 300-frame Rollout Survival).",
)
def eval_gate_cmd(ctx: typer.Context) -> None:
    from ..eval.phase0_gate import main

    _forward_argv(main, ctx.args)


@eval_app.command(
    "v2",
    add_help_option=False,
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
    help="Run the eval-v2 Multi-Dimensional Quantitative Gate (6 dimensions, full-trajectory, strict deploy_K).",
)
def eval_v2_cmd(ctx: typer.Context) -> None:
    from ..eval.eval_v2 import main

    _forward_argv(main, ctx.args)


@eval_app.command(
    "canary",
    add_help_option=False,
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
    help="Run the eval-v2 3/3 Canary Fake-Solver Refutation Suite.",
)
def eval_canary_cmd(ctx: typer.Context) -> None:
    from ..eval.canaries import main

    _forward_argv(main, ctx.args)


@eval_app.command(
    "report",
    add_help_option=False,
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
    help="Render eval-v2 Markdown scaling report directly from eval_v2_results.jsonl.",
)
def eval_report_cmd(ctx: typer.Context) -> None:
    from ..eval.report_v2 import main

    _forward_argv(main, ctx.args)


@eval_app.command(
    "render",
    add_help_option=False,
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
    help="Export RRD & render eval-v2 ref-ghost contact sheets + vis_manifest.json.",
)
def eval_render_cmd(ctx: typer.Context) -> None:
    from ..eval.vis_v2 import main

    _forward_argv(main, ctx.args)


@eval_app.command(
    "aggregate",
    add_help_option=False,
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
    help="Aggregate JSONL benchmark records into CSV summary tables.",
)
def eval_aggregate_cmd(
    ctx: typer.Context,
    _dummy: Annotated[bool, typer.Option("--_internal", hidden=True)] = False,
) -> None:
    from ..eval.metrics import main

    _forward_argv(main, ctx.args)
