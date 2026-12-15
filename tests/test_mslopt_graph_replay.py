"""Unit & single-GPU smoke tests for research/mslopt/graph_replay.py."""
from __future__ import annotations

import math

import pytest
import torch
from research.mslopt.graph_replay import (
    DEFAULT_INPUTS_DIR,
    PureDirect1208GraphRunner,
    compare_snapshots,
    probe_graph_breaks,
    run_unified_solver_frame,
)
from research.mslopt.unified_eval import build_eval_cases, build_solver

_HAS_INPUTS = (DEFAULT_INPUTS_DIR / "reference" / "2026-12-08.pt").exists()


@pytest.mark.cuda
@pytest.mark.skipif(not _HAS_INPUTS, reason="Requires CUDA and mslopt pilot 1208 checkpoint")
def test_pure_direct_1208_cuda_graph_parity_and_initial_scale() -> None:
    device = torch.device("cuda")
    solver_spec = build_solver(variant="1208", device=device, inputs_dir=DEFAULT_INPUTS_DIR)
    model = solver_spec.solver.direct_model
    assert model is not None

    cases = build_eval_cases(
        device,
        count=1,
        seed=2280151,
        families=("proc_cloth", "tet"),
        no_ls=True,
        prefer_direct=True,
    )
    k_steps = 8

    for case in cases:
        oracle = case.oracle
        phys0 = oracle.make_physics_state(case.initial_positions, case.initial_velocity)

        runner_1e6 = PureDirect1208GraphRunner(oracle, model, initial_scale=1e-6)
        runner_1e4 = PureDirect1208GraphRunner(oracle, model, initial_scale=1e-4)

        snap_eager_1, _, _, _ = runner_1e6.run_pure_eager_once(
            phys0, k_steps, use_nested_physics_graph=False
        )
        snap_eager_2, _, _, _ = runner_1e6.run_pure_eager_once(
            phys0, k_steps, use_nested_physics_graph=False
        )
        snap_1e4, _, _, _ = runner_1e4.run_pure_eager_once(
            phys0, k_steps, use_nested_physics_graph=False
        )

        # --initial-scale must materially change the initial log_scale and resulting trajectory
        assert (snap_eager_1.log_scale - snap_1e4.log_scale).abs().max().item() > 1e-2
        assert (snap_eager_1.log_scale - math.log(1e-6)).abs().max().item() > 1e-3

        # Capture and replay both 1-step (xK) and unrolled K-step graphs
        cap_step = runner_1e6.capture_step_graph(phys0, warmup_steps=2)
        assert cap_step.succeeded, f"1-step capture failed on {case.name}: {cap_step.error}"
        snap_step, _, _, _ = runner_1e6.run_step_graph_frame(phys0, k_steps)

        cap_unrolled = runner_1e6.capture_unrolled_graph(phys0, k_steps, warmup_steps=2)
        assert cap_unrolled.succeeded, f"Unrolled capture failed on {case.name}: {cap_unrolled.error}"
        snap_unrolled_a, _, _, _ = runner_1e6.run_unrolled_graph_frame(phys0)
        snap_unrolled_b, _, _, _ = runner_1e6.run_unrolled_graph_frame(phys0)

        # Exact zero pin drift
        pinned = oracle.pinned
        if bool(pinned.any()):
            assert (snap_step.x[pinned] - phys0.x[pinned]).abs().max().item() == 0.0
            assert (snap_unrolled_a.x[pinned] - phys0.x[pinned]).abs().max().item() == 0.0
            assert snap_step.last_step[pinned].abs().max().item() == 0.0
            assert snap_step.last_grad[pinned].abs().max().item() == 0.0

        # Parity with eager (allowing Warp FP32 atomicAdd nondeterminism)
        d_eager_nondet = compare_snapshots(snap_eager_1, snap_eager_2, pinned)
        d_step = compare_snapshots(snap_step, snap_eager_1, pinned)
        d_unrolled = compare_snapshots(snap_unrolled_a, snap_eager_1, pinned)
        d_rep = compare_snapshots(snap_unrolled_a, snap_unrolled_b, pinned)

        assert d_step["a_finite"] and d_unrolled["a_finite"]
        tol_x = max(1e-4, 50.0 * float(d_eager_nondet["max_abs_x"] or 0.0))
        assert float(d_step["max_abs_x"]) < tol_x
        assert float(d_unrolled["max_abs_x"]) < tol_x
        assert float(d_rep["max_abs_x"]) < tol_x

        # Parity with UnifiedSolver.solve_frame(..., no_ls=True) when it runs all K steps
        snap_u, _, _, tel_u = run_unified_solver_frame(
            solver_spec, case, k_steps=k_steps, initial_scale=1e-6, device=device
        )
        assert tel_u["energy_evals"] == 0
        assert tel_u["global_cap_applied"] == 0
        assert tel_u["amg_builds"] == 0
        if tel_u["iters_run"] == k_steps and not tel_u["exploded"]:
            d_u = compare_snapshots(snap_unrolled_a, snap_u, pinned)
            assert float(d_u["max_abs_x"]) < tol_x


@pytest.mark.cuda
@pytest.mark.skipif(not _HAS_INPUTS, reason="Requires CUDA and mslopt pilot 1208 checkpoint")
def test_graph_break_probes_identify_host_sync_failures() -> None:
    device = torch.device("cuda")
    solver_spec = build_solver(variant="1208", device=device, inputs_dir=DEFAULT_INPUTS_DIR)
    cases = build_eval_cases(
        device,
        count=1,
        seed=2280151,
        families=("proc_cloth",),
        no_ls=True,
        prefer_direct=True,
    )
    probes = probe_graph_breaks(cases[0], solver_spec, initial_scale=1e-6, device=device)
    assert probes["unified_solver_iterate_direct_capture"]["captured"] is False
    assert probes["evaluate_direct_step_need_energy_true"]["captured"] is False
