"""GPU verification & integrity tests for NeDO V2 Orthogonal Solver Benchmark (`bench_v2`)."""
from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from nedo.bench_v2.gates import evaluate_two_stage_gates
from nedo.bench_v2.manifest import (
    ALL_SCENE_MANIFESTS,
    BATCH1_SCENE_IDS,
    CORE_SCENE_MANIFESTS,
    HOLDOUT_SCENE_MANIFESTS,
    UNIFIED_CORE_SCENE_IDS,
    export_manifests,
    get_manifest,
    load_manifest,
)
from nedo.bench_v2.protocols import ProtocolAResult, ProtocolBResult
from nedo.bench_v2.reference import (
    assert_energy_contract_compatible,
    load_or_build_reference,
)
from nedo.bench_v2.runner import run_bench_v2
from nedo.bench_v2.scenes_batch1 import build_scene
from nedo.bench_v2.solvers import BlockJacobiPCGSolver, DampedNewtonCCDSolver

DEVICE = torch.device("cuda")  # only used by @pytest.mark.cuda tests (Warp kernels)


def test_manifest_taxonomy_and_holdout_isolation(tmp_path: Path) -> None:
    assert len(CORE_SCENE_MANIFESTS) == 25
    assert len(HOLDOUT_SCENE_MANIFESTS) == 6
    assert len(ALL_SCENE_MANIFESTS) == 31
    assert len(BATCH1_SCENE_IDS) == 8
    assert len(UNIFIED_CORE_SCENE_IDS) == 13

    # Holdout is strictly gated against accidental autoresearch reads
    with pytest.raises(PermissionError):
        get_manifest("holdout_hetero_beam_extrap")
    ho = get_manifest("holdout_hetero_beam_extrap", allow_holdout=True)
    assert ho.tier == 3

    # Deterministic JSON round-trip & SHA256 stability
    written = export_manifests(tmp_path / "core", include_holdout=True, holdout_dir=tmp_path / "sealed_ho")
    assert len(written) == 31
    reloaded = load_manifest(tmp_path / "core" / "cnt_narrow_slide.json")
    assert reloaded.spec_sha256() == get_manifest("cnt_narrow_slide").spec_sha256()


@pytest.mark.cuda
def test_energy_contract_binding_and_parity() -> None:
    # Check contract mismatch guard
    prob_ipc = build_scene("cnt_narrow_slide", device=DEVICE)
    assert_energy_contract_compatible(prob_ipc, solver_dat=True, solver_contact_model="ipc")
    with pytest.raises(ValueError):
        assert_energy_contract_compatible(prob_ipc, solver_dat=False)
    with pytest.raises(ValueError):
        assert_energy_contract_compatible(prob_ipc, solver_dat=True, solver_contact_model="cubic")

    # Verify float32 Warp/PyTorch vs float64 autograd gradient parity across all 3 problem backends
    for sid in ("spec_hetero_beam", "canary_mild_contact", "cnt_narrow_slide", "cnt_rod_cross"):
        prob = build_scene(sid, device=DEVICE)
        ctrl = prob.control_at(0)
        x = prob.initial_positions.clone()
        v = prob.initial_velocity.clone()
        b = prob.initial_body()
        inertial = prob.predict(x, v, ctrl)
        ctx = prob.prepare_step(x, b, ctrl)

        # Small perturbation to activate elasticity + contact gradients
        g_gen = torch.Generator(device=DEVICE).manual_seed(42)
        x_pert = x + 2e-4 * torch.randn(x.shape, generator=g_gen, device=DEVICE, dtype=torch.float32)
        if bool(prob.pinned.any()):
            x_pert[prob.pinned] = x[prob.pinned]

        e32, g32, h32 = prob.eval_f32(x_pert, inertial, x, ctx, need_energy=True, need_grad=True, need_hess=True)
        e64, g64, _ = prob.eval_f64(x_pert, inertial, x, ctx, need_grad=True, need_hess_diag=False)
        assert e32 is not None and g32 is not None and h32 is not None and g64 is not None

        free = ~prob.pinned
        rel_e = abs(float(e32.item()) - float(e64.item())) / max(abs(float(e64.item())), 1e-6)
        g_diff = (g32[free].double() - g64[free]).norm() / max(float(g64[free].norm().item()), 1e-6)
        assert rel_e < 1e-3, f"{sid}: f32/f64 energy mismatch rel_e={rel_e:.3e}"
        assert float(g_diff.item()) < 2e-2, f"{sid}: f32/f64 grad mismatch g_diff={float(g_diff.item()):.3e}"


@pytest.mark.cuda
@pytest.mark.slow
def test_batch1_certified_refs_and_sha_verification(tmp_path: Path) -> None:
    cache_dir = tmp_path / "ref_cache"
    for sid in BATCH1_SCENE_IDS:
        prob = build_scene(sid, device=DEVICE)
        ref = load_or_build_reference(prob, cache_dir, num_frames=4)
        cert = ref["certificate"]
        assert cert["init_penetrations"] == 0, f"{sid}: init_penetrations={cert['init_penetrations']}"
        assert cert["total_penetrations"] == 0, f"{sid}: total_penetrations={cert['total_penetrations']}"
        assert cert["total_tunneling"] == 0, f"{sid}: total_tunneling={cert['total_tunneling']}"
        assert cert["status"] == "CERTIFIED", f"{sid}: ref not certified: {cert}"
        # Reload with bound SHA256 succeeds
        reloaded = load_or_build_reference(prob, cache_dir, num_frames=4, expected_ref_sha256=ref["ref_sha256"])
        assert reloaded["ref_sha256"] == ref["ref_sha256"]
        # Wrong SHA256 must fail
        with pytest.raises(ValueError):
            load_or_build_reference(prob, cache_dir, num_frames=4, expected_ref_sha256="0" * 64)


def test_two_stage_gates_reject_freeze_and_penetration() -> None:
    # Synthetic anti-cheat test: a frozen solver with disp_ratio=0.10 MUST fail Stage 1
    pa = {
        "spec_hetero_beam": ProtocolAResult(
            scene_id="spec_hetero_beam", tier=1, group="spec_lock", solver_name="cheater",
            energy_contract="coupled_smooth", dat_enabled=False, K=15, wall_budget_ms=None,
            n_snapshots=5, exploded=False, rel_energy_gap_mean=0.01, rel_energy_gap_median=0.01,
            rel_energy_gap_worst=0.02, precond_grad_res_mean=0.01, precond_grad_res_worst=0.02,
            precond_grad_ratio_mean=0.05, step_wall_ms_mean=1.0, time_to_eps_ms_median=1.0,
            eps_reached_frac=1.0, penetrations_total=0, tunneling_total=0,
        ),
        "cnt_narrow_slide": ProtocolAResult(
            scene_id="cnt_narrow_slide", tier=1, group="contact_filter", solver_name="cheater",
            energy_contract="ipc", dat_enabled=True, K=15, wall_budget_ms=None,
            n_snapshots=5, exploded=False, rel_energy_gap_mean=0.01, rel_energy_gap_median=0.01,
            rel_energy_gap_worst=0.02, precond_grad_res_mean=0.01, precond_grad_res_worst=0.02,
            precond_grad_ratio_mean=0.05, step_wall_ms_mean=1.0, time_to_eps_ms_median=1.0,
            eps_reached_frac=1.0, penetrations_total=0, tunneling_total=0,
        ),
    }
    pb_frozen = {
        "spec_hetero_beam": ProtocolBResult(
            scene_id="spec_hetero_beam", tier=1, group="spec_lock", solver_name="cheater",
            energy_contract="coupled_smooth", dat_enabled=False, K=15, wall_budget_ms=None,
            num_frames=10, exploded=False, nan_frames=0, init_penetrations=0,
            total_penetrations=0, total_tunneling=0, min_clearance_mm=float("inf"),
            disp_ratio=0.10, pos_nrmse=0.8, body_pos_err_max_mm=0.0, body_pos_err_rms_mm=0.0,
            body_rot_err_max_deg=0.0, energy_jitter_d2=0.0, contact_force_jitter_d2=0.0,
            step_wall_ms_mean=1.0,
        ),
        "cnt_narrow_slide": ProtocolBResult(
            scene_id="cnt_narrow_slide", tier=1, group="contact_filter", solver_name="cheater",
            energy_contract="ipc", dat_enabled=True, K=15, wall_budget_ms=None,
            num_frames=10, exploded=False, nan_frames=0, init_penetrations=0,
            total_penetrations=1, total_tunneling=0, min_clearance_mm=-0.2,
            disp_ratio=1.0, pos_nrmse=0.1, body_pos_err_max_mm=0.0, body_pos_err_rms_mm=0.0,
            body_rot_err_max_deg=0.0, energy_jitter_d2=0.0, contact_force_jitter_d2=0.0,
            step_wall_ms_mean=1.0,
        ),
    }
    rep = evaluate_two_stage_gates("cheater", pa, pb_frozen)
    assert not rep.stage1_pass
    assert not rep.non_freeze_pass
    assert not rep.ipc_zero_pen_pass
    assert "spec_lock" in rep.group_gm_rel_energy_gap
    assert "contact_filter" in rep.group_gm_rel_energy_gap


@pytest.mark.cuda
@pytest.mark.slow
def test_end_to_end_batch1_funnel_with_classical_baselines(tmp_path: Path) -> None:
    summary = run_bench_v2(
        solvers=[BlockJacobiPCGSolver(), DampedNewtonCCDSolver()],
        scene_ids=list(BATCH1_SCENE_IDS),
        ref_cache_dir=tmp_path / "refs",
        out_dir=tmp_path / "out",
        device=DEVICE,
        stage=2,
        K=12,
        rollout_frames=10,
    )
    assert (tmp_path / "out" / "bench_v2_summary.json").exists()
    assert (tmp_path / "out" / "bench_v2_report.md").exists()
    assert (tmp_path / "out" / "manifests" / "cnt_rod_cross.json").exists()

    # Classical Damped Newton-CCD must pass all Tier 0 canaries and IPC zero-penetration gates
    newton_rep = summary["reports"]["baseline_damped_newton_ccd"]
    assert newton_rep["tier0_pass"], f"Newton failed Tier 0: {newton_rep['violations']}"
    assert newton_rep["ipc_zero_pen_pass"], f"Newton failed IPC 0-pen: {newton_rep['violations']}"
    assert math.isfinite(newton_rep["group_gm_rel_energy_gap"]["spec_lock"])
    assert math.isfinite(newton_rep["group_gm_rel_energy_gap"]["contact_filter"])

    # DAT diagnostics must be populated on narrow_slide
    ns_a = summary["protocol_a"]["baseline_block_jacobi_pcg"]["cnt_narrow_slide"]
    assert ns_a["dat_diag"] is not None
    for key in ("clip_frac", "waste_norm_ratio_normal", "waste_norm_ratio_tangent", "delta_e_post_mean", "dat_refreshes"):
        assert key in ns_a["dat_diag"]
