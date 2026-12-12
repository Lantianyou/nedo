"""Verification & contract tests for the 10 Extended Wave-1 scenes and Ratchet Scorecard of `bench_v2`."""
from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from nedo.bench_v2.manifest import (
    ALL_SCENE_MANIFESTS,
    CORE_SCENE_MANIFESTS,
    HOLDOUT_SCENE_MANIFESTS,
    UNIFIED_CORE_SCENE_IDS,
    get_manifest,
)
from nedo.bench_v2.reference import assert_energy_contract_compatible, load_or_build_reference
from nedo.bench_v2.scenes_batch1 import build_scene
from nedo.bench_v2.scenes_tier1_extra import (
    EXTENDED_STRESS_MANIFESTS,
    EXTENDED_STRESS_SCENE_IDS,
    TIER1_EXTRA_SCENE_IDS,
)
from nedo.bench_v2.scenes_tier2_manip import TIER2_MANIP_WAVE1_SCENE_IDS
from nedo.bench_v2.scorecard import (
    EXTENDED_WAVE1_SCENE_IDS,
    ORIGINAL_NEDO_NAME,
    build_ratchet_scorecard,
    render_scorecard_markdown,
)
from nedo.bench_v2.unified import PROFILES

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Bit-identical regression lock for all 13 Floor-1 `bench_v2` core scenes
LOCKED_CORE_SPEC_PREFIXES: dict[str, str] = {
    "canary_se3_free": "f6c3c376ea381737",
    "canary_equilibrium": "3a9445e425dca383",
    "canary_mild_contact": "e5dd158ae28e9656",
    "canary_impossible_jam": "fd473a08acd1aa0d",
    "spec_hetero_beam": "792e0392ae8beb4d",
    "spec_membrane_lock": "678476080d0e7c48",
    "spec_incomp_squash": "7e78aa84b9577fea",
    "nonlin_long_whip": "042c6028467541e6",
    "nonlin_coupled_4way": "fba206122a621bf5",
    "cnt_bilateral_pinch": "bb56984e92c65eab",
    "cnt_narrow_slide": "50de6fc861dd2f17",
    "cnt_rod_cross": "3b0c059b896de455",
    "time_large_dt_coupled": "fb42c985a99b5a2c",
}


def test_locked_core_spec_hashes_bit_identical() -> None:
    """Guarantee ZERO drift in any of the 13 locked `bench_v2` core scenes."""
    assert len(CORE_SCENE_MANIFESTS) == 25
    assert len(HOLDOUT_SCENE_MANIFESTS) == 6
    assert len(ALL_SCENE_MANIFESTS) == 31
    assert len(UNIFIED_CORE_SCENE_IDS) == 13
    for sid, expected_prefix in LOCKED_CORE_SPEC_PREFIXES.items():
        actual = get_manifest(sid).spec_sha256()[:16]
        assert actual == expected_prefix, f"Core scene {sid} spec_sha256 drifted: {actual} != {expected_prefix}"


def test_extended_wave1_manifests_and_profiles() -> None:
    assert len(TIER1_EXTRA_SCENE_IDS) == 4
    assert len(TIER2_MANIP_WAVE1_SCENE_IDS) == 4
    assert len(EXTENDED_STRESS_SCENE_IDS) == 2
    assert len(EXTENDED_STRESS_MANIFESTS) == 2
    assert len(EXTENDED_WAVE1_SCENE_IDS) == 10
    assert "extended" in PROFILES
    assert PROFILES["extended"]["scenes"] == list(EXTENDED_WAVE1_SCENE_IDS)

    seen_hashes: set[str] = set()
    for sid in EXTENDED_WAVE1_SCENE_IDS:
        m = get_manifest(sid)
        assert m.implemented is True, f"{sid} must be marked implemented=True"
        h1 = m.spec_sha256()
        h2 = get_manifest(sid).spec_sha256()
        assert h1 == h2 and len(h1) == 64
        assert h1 not in seen_hashes
        seen_hashes.add(h1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Warp cloth kernels require CUDA")
def test_extended_scenes_zero_init_penetration_and_f32_f64_parity() -> None:
    for sid in EXTENDED_WAVE1_SCENE_IDS:
        prob = build_scene(sid, device=DEVICE)
        if sid == "scale_hires_cloth_tet_10k":
            assert prob.num_nodes >= 10_000, f"Expected >=10k vertices, got {prob.num_nodes}"

        assert_energy_contract_compatible(
            prob,
            solver_dat=prob.dat_enabled,
            solver_contact_model=prob.energy_contract if prob.energy_contract in ("ipc", "ipc_cloth", "cubic") else None,
        )
        if prob.dat_enabled:
            with pytest.raises(ValueError):
                assert_energy_contract_compatible(prob, solver_dat=False)

        x = prob.initial_positions.clone()
        v = prob.initial_velocity.clone()
        b = prob.initial_body()
        rep0 = prob.audit_penetrations(x, x, b, b)
        assert rep0.total_violations == 0, f"{sid}: init penetration violation {rep0}"

        ctrl = prob.control_at(0)
        inertial = prob.predict(x, v, ctrl)
        ctx = prob.prepare_step(x, b, ctrl)

        gen = torch.Generator(device=DEVICE).manual_seed(123)
        x_pert = x + 1e-4 * torch.randn(x.shape, generator=gen, device=DEVICE, dtype=torch.float32)
        if bool(prob.pinned.any()):
            x_pert[prob.pinned] = x[prob.pinned]

        e32, g32, h32 = prob.eval_f32(x_pert, inertial, x, ctx, need_energy=True, need_grad=True, need_hess=True)
        e64, g64, _ = prob.eval_f64(x_pert, inertial, x, ctx, need_grad=True, need_hess_diag=False)
        assert e32 is not None and g32 is not None and h32 is not None and g64 is not None

        free = ~prob.pinned
        rel_e = abs(float(e32.item()) - float(e64.item())) / max(abs(float(e64.item())), 1e-6)
        g_diff = float((g32[free].double() - g64[free]).norm().item()) / max(float(g64[free].norm().item()), 1e-6)
        assert rel_e < 1e-3, f"{sid}: f32/f64 energy mismatch {rel_e:.3e}"
        assert g_diff < 2e-2, f"{sid}: f32/f64 grad mismatch {g_diff:.3e}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Warp cloth kernels require CUDA")
def test_extended_new_backends_short_certification(tmp_path: Path) -> None:
    """Verify float64 Newton-CCD certification on each newly added problem backend."""
    cache_dir = tmp_path / "ext_refs"
    for sid in (
        "nonlin_buckling_strip",
        "nonlin_rod_twist",
        "fric_stick_slip",
        "manip_sheet_insert",
        "manip_cable_peg_wrap",
        "manip_soft_grasp_rotate",
        "extreme_stiff_1e8_coupled",
    ):
        prob = build_scene(sid, device=DEVICE)
        ref = load_or_build_reference(prob, cache_dir, num_frames=2)
        cert = ref["certificate"]
        assert cert["init_penetrations"] == 0, f"{sid}: {cert}"
        assert cert["total_penetrations"] == 0, f"{sid}: {cert}"
        assert cert["total_tunneling"] == 0, f"{sid}: {cert}"
        assert cert["status"] == "CERTIFIED", f"{sid}: not certified: {cert}"


def test_ratchet_scorecard_and_promotion_rule() -> None:
    """Verify Original NeDO vs NeDO V2 vs Classical scorecard math and Wave-2 promotion gate."""
    def _mk_pa(sid: str, tier: int, grp: str, gap: float, ms: float, t_eps: float | None, dat: bool) -> dict:
        return {
            "scene_id": sid,
            "tier": tier,
            "group": grp,
            "solver_name": "x",
            "energy_contract": "ipc" if dat else "coupled_smooth",
            "dat_enabled": dat,
            "K": 30,
            "wall_budget_ms": None,
            "n_snapshots": 5,
            "exploded": False,
            "rel_energy_gap_mean": gap,
            "rel_energy_gap_median": gap,
            "rel_energy_gap_worst": gap,
            "precond_grad_res_mean": gap,
            "precond_grad_res_worst": gap,
            "precond_grad_ratio_mean": gap,
            "step_wall_ms_mean": ms,
            "time_to_eps_ms_median": t_eps,
            "eps_reached_frac": 1.0 if t_eps is not None else 0.0,
            "penetrations_total": 0,
            "tunneling_total": 0,
        }

    def _mk_pb(sid: str, tier: int, grp: str, disp: float, pen: int, dat: bool) -> dict:
        return {
            "scene_id": sid,
            "tier": tier,
            "group": grp,
            "solver_name": "x",
            "energy_contract": "ipc" if dat else "coupled_smooth",
            "dat_enabled": dat,
            "K": 30,
            "wall_budget_ms": None,
            "num_frames": 20,
            "exploded": False,
            "nan_frames": 0,
            "init_penetrations": 0,
            "total_penetrations": pen,
            "total_tunneling": 0,
            "min_clearance_mm": 1.0,
            "disp_ratio": disp,
            "pos_nrmse": 0.05,
            "body_pos_err_max_mm": 0.0,
            "body_pos_err_rms_mm": 0.0,
            "body_rot_err_max_deg": 1.2,
            "energy_jitter_d2": 0.01,
            "contact_force_jitter_d2": 0.01,
            "step_wall_ms_mean": 1.0,
            "macroscopic": {},
        }

    pa_v2, pb_v2, pa_orig, pa_pcg, pa_new = {}, {}, {}, {}, {}
    for sid in EXTENDED_WAVE1_SCENE_IDS:
        m = get_manifest(sid)
        pa_v2[sid] = _mk_pa(sid, m.tier, m.group, 1e-4, 2.0, 1.0, m.dat_enabled)
        pb_v2[sid] = _mk_pb(sid, m.tier, m.group, 1.0, 0, m.dat_enabled)
        pa_orig[sid] = _mk_pa(sid, m.tier, m.group, 1e-1, 1.5, None, m.dat_enabled)
        pa_pcg[sid] = _mk_pa(sid, m.tier, m.group, 5e-3, 10.0, 8.0, m.dat_enabled)
        pa_new[sid] = _mk_pa(sid, m.tier, m.group, 1e-4, 40.0, 15.0, m.dat_enabled)

    summary = {
        "scene_ids": list(EXTENDED_WAVE1_SCENE_IDS),
        "by_k": {
            "30": {
                "protocol_a": {
                    "nedo_v2": pa_v2,
                    ORIGINAL_NEDO_NAME: pa_orig,
                    "baseline_block_jacobi_pcg": pa_pcg,
                    "baseline_damped_newton_ccd": pa_new,
                },
                "protocol_b": {"nedo_v2": pb_v2},
            }
        },
    }

    sc_pass = build_ratchet_scorecard(summary, candidate_name="nedo_v2", K=30, floor1_k15_pass=True)
    assert sc_pass.promotion.ready_for_wave2 is True
    assert sc_pass.promotion.wave1_pass_count == 10
    assert math.isclose(sc_pass.group_gain_vs_orig_nedo["manip"], 1000.0, rel_tol=1e-3)
    assert math.isclose(sc_pass.group_newton_parity["manip"], 1.0, rel_tol=1e-3)
    md = render_scorecard_markdown(sc_pass)
    assert "Orig NeDO" in md and "NeDO V2" in md and "Newton" in md

    # Inject a penetration violation on 2 scenes -> pass rate 8/10 = 80% < 90% -> Wave 2 blocked
    pb_v2["manip_sheet_insert"]["total_penetrations"] = 1
    pb_v2["manip_cable_peg_wrap"]["disp_ratio"] = 0.20
    sc_fail = build_ratchet_scorecard(summary, candidate_name="nedo_v2", K=30, floor1_k15_pass=True)
    assert sc_fail.promotion.ready_for_wave2 is False
    assert sc_fail.promotion.wave1_pass_count == 8
