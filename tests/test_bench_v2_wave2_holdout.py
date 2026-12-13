"""Verification & contract tests for bench_v2 Wave-2 (4 Tier-2 Manip) and Tier-3 Sealed Holdout (6 x 300f)."""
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
    list_manifests,
)
from nedo.bench_v2.reference import assert_energy_contract_compatible, load_or_build_reference
from nedo.bench_v2.scenes_batch1 import build_scene
from nedo.bench_v2.scenes_tier2_wave2 import TIER2_MANIP_WAVE2_SCENE_IDS
from nedo.bench_v2.scenes_tier3_holdout import TIER3_HOLDOUT_SCENE_IDS, build_tier3_holdout_scene
from nedo.bench_v2.scorecard import (
    EXTENDED_WAVE1_SCENE_IDS,
    ORIGINAL_NEDO_NAME,
    build_ratchet_scorecard,
    render_scorecard_markdown,
)
from nedo.bench_v2.unified import (
    DEFAULT_EXTENDED_REF_CACHE,
    DEFAULT_HOLDOUT_REF_CACHE,
    DEFAULT_REF_CACHE,
    DEFAULT_WAVE2_REF_CACHE,
    PROFILES,
)
from nedo.bench_v2.unified import (
    main as unified_main,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Full 64-char bit-identical SHA256 regression lock for ALL 23 existing scenes (13 Core + 10 Wave-1 Extended)
LOCKED_23_EXISTING_SPEC_SHA256: dict[str, str] = {
    # Floor 1: 13 Locked Core Scenes
    "canary_se3_free": "f6c3c376ea3817370af100fd46f4a1f290049880f753ea0da75def9e437cd34a",
    "canary_equilibrium": "3a9445e425dca383ba49adda07704bec5adeb976cbf85b93ae0d74d89c094586",
    "canary_mild_contact": "e5dd158ae28e96560f12e06d0392338b515b3834ea867126c992577e255f48c3",
    "canary_impossible_jam": "fd473a08acd1aa0df774289d3027f35ab6514a73604b2305b6dec6cdf1e9cbec",
    "spec_hetero_beam": "792e0392ae8beb4d46a14bcc69c749609193c2bad5cbe089934aeb2201e169d8",
    "spec_membrane_lock": "678476080d0e7c48c6a19b21fff18b238d582e6f4518049edbad8734c859302a",
    "spec_incomp_squash": "7e78aa84b9577fea9f6f2b61411e888b3cfb8dcfee6e01f6f5058f52317aee35",
    "nonlin_long_whip": "042c6028467541e60e1b12eccbeb619a5dfc8237eda70dc80ec5b01ad2bf6027",
    "nonlin_coupled_4way": "fba206122a621bf5cc7bbd7d1f339bcb50d405db212a0724c57011888ce73401",
    "cnt_bilateral_pinch": "bb56984e92c65eab28ee3341490d36f80cb02cdcf198f2b80d11014b66cfb191",
    "cnt_narrow_slide": "50de6fc861dd2f17d9845a77e8a1f293530698b89944ee688a7af8bea12011e4",
    "cnt_rod_cross": "3b0c059b896de455bd9f54bdcb7b9ad8599707ca0cb40da949a1dd7ce9f036ee",
    "time_large_dt_coupled": "fb42c985a99b5a2c5828bf534a26166296f4d500015b341c1980740f07375b7c",
    # Extended Wave 1: 10 Existing Scenes
    "nonlin_buckling_strip": "3eed2aa0d211d35193a1af9a0bed7c7804a08492b810a6e086a4e84e12f80c5b",
    "nonlin_rod_twist": "d9f60d44224b4c45ba25a36a21339489f5bca16b38af42fcb63aec07b5e15ed1",
    "cnt_layer_pile": "30cdc493dcfff499a9eefec76e7b159d1e1efbed89032463f9f848fbb2552a49",
    "fric_stick_slip": "ba5abb1ae8d28657fd1b0fcbeb32d5fc79365b9b892ffc5e8791f68bb5031818",
    "manip_sheet_insert": "fd6c4bfbb565103eaf7137b26eb3cc8c353d1198328b7fcc412afba6cc20cfb9",
    "manip_cloth_pinch_lift": "2336d42815f885e51ff1b90f0f203a256427fef3a96885f60717fb388e177f7b",
    "manip_cable_peg_wrap": "04a3707e7abd0f5ad298a31bb06b0f84201924f858b8de94d1b4c430d70e10f9",
    "manip_soft_grasp_rotate": "61fca36eece89b91709e3822923fe91d146c186559987dc02aa65946c1b24ece",
    "extreme_stiff_1e8_coupled": "4ebda66c4cfea71827d0b9a0a19af1a9a38dc00d540a4320802e2833a9698330",
    "scale_hires_cloth_tet_10k": "38c18d4030a8e5595e4f9357526229bb4e6e739857a6b1c8c92d2664c30fd991",
}


@pytest.mark.cpu
def test_existing_23_scenes_and_profiles_bit_identical() -> None:
    """Strict orthogonality lock: all 23 existing scenes & legacy profiles must remain bit-identical."""
    assert len(CORE_SCENE_MANIFESTS) == 25
    assert len(HOLDOUT_SCENE_MANIFESTS) == 6
    assert len(ALL_SCENE_MANIFESTS) == 31
    assert len(UNIFIED_CORE_SCENE_IDS) == 13
    assert len(EXTENDED_WAVE1_SCENE_IDS) == 10

    for sid, expected_sha in LOCKED_23_EXISTING_SPEC_SHA256.items():
        actual_sha = get_manifest(sid).spec_sha256()
        assert actual_sha == expected_sha, f"Existing scene {sid} spec_sha256 drifted: {actual_sha} != {expected_sha}"

    # Legacy profiles untouched
    assert PROFILES["standard"]["scenes"] == list(UNIFIED_CORE_SCENE_IDS)
    assert PROFILES["extended"]["scenes"] == list(EXTENDED_WAVE1_SCENE_IDS)
    assert PROFILES["all"]["scenes"] == [*UNIFIED_CORE_SCENE_IDS, *EXTENDED_WAVE1_SCENE_IDS]
    assert DEFAULT_REF_CACHE == Path("/data/shared/ref_caches/bench_unified")
    assert DEFAULT_EXTENDED_REF_CACHE == Path("/data/shared/ref_caches/bench_v2_extended")

    # Isolated new profiles & ref caches
    assert PROFILES["wave2"]["scenes"] == list(TIER2_MANIP_WAVE2_SCENE_IDS)
    assert PROFILES["wave2"]["ref_cache"] == DEFAULT_WAVE2_REF_CACHE
    assert DEFAULT_WAVE2_REF_CACHE == Path("/data/shared/ref_caches/bench_v2_wave2")
    assert PROFILES["holdout_sealed"]["scenes"] == list(TIER3_HOLDOUT_SCENE_IDS)
    assert PROFILES["holdout_sealed"]["holdout"] is True
    assert PROFILES["holdout_sealed"]["ref_cache"] == DEFAULT_HOLDOUT_REF_CACHE
    assert DEFAULT_HOLDOUT_REF_CACHE == Path("/data/shared/ref_caches/bench_v2_holdout_sealed")


@pytest.mark.cpu
def test_wave2_and_tier3_manifests_and_sealed_holdout_gate() -> None:
    assert len(TIER2_MANIP_WAVE2_SCENE_IDS) == 4
    assert len(TIER3_HOLDOUT_SCENE_IDS) == 6

    seen_hashes: set[str] = set(LOCKED_23_EXISTING_SPEC_SHA256.values())
    for sid in TIER2_MANIP_WAVE2_SCENE_IDS:
        m = get_manifest(sid)
        assert m.tier == 2 and m.group == "manip" and m.implemented is True
        h = m.spec_sha256()
        assert len(h) == 64 and h not in seen_hashes
        seen_hashes.add(h)

    # Tier-3 Sealed Holdout MUST raise PermissionError by default across all entrypoints
    default_ids = {m.scene_id for m in list_manifests(implemented_only=True, allow_holdout=False)}
    for sid in TIER3_HOLDOUT_SCENE_IDS:
        assert sid not in default_ids
        with pytest.raises(PermissionError):
            get_manifest(sid)
        with pytest.raises(PermissionError):
            build_scene(sid, device="cpu")
        m = get_manifest(sid, allow_holdout=True)
        assert m.tier == 3 and m.group == "holdout" and m.implemented is True and m.num_frames == 300
        with pytest.raises(PermissionError):
            build_tier3_holdout_scene(m, torch.device("cpu"), allow_holdout=False)
        h = m.spec_sha256()
        assert len(h) == 64 and h not in seen_hashes
        seen_hashes.add(h)

    # CLI unified.py MUST refuse --profile holdout_sealed without --allow-holdout
    with pytest.raises(PermissionError):
        unified_main(["--profile", "holdout_sealed", "--include-classical"])


@pytest.mark.cpu
def test_scorecard_supports_wave2_and_tier3_holdout_groups() -> None:
    def _mk_pa(sid: str, tier: int, grp: str, gap: float, dat: bool) -> dict:
        return {
            "scene_id": sid,
            "tier": tier,
            "group": grp,
            "solver_name": "cand",
            "energy_contract": "ipc" if dat else "coupled_smooth",
            "dat_enabled": dat,
            "K": 30,
            "wall_budget_ms": None,
            "n_snapshots": 6,
            "exploded": False,
            "rel_energy_gap_mean": gap,
            "rel_energy_gap_median": gap,
            "rel_energy_gap_worst": gap,
            "precond_grad_res_mean": gap,
            "precond_grad_res_worst": gap,
            "precond_grad_ratio_mean": gap,
            "step_wall_ms_mean": 3.0,
            "time_to_eps_ms_median": 2.0,
            "eps_reached_frac": 1.0,
            "penetrations_total": 0,
            "tunneling_total": 0,
        }

    def _mk_pb(sid: str, tier: int, grp: str, disp: float, dat: bool) -> dict:
        return {
            "scene_id": sid,
            "tier": tier,
            "group": grp,
            "solver_name": "cand",
            "energy_contract": "ipc" if dat else "coupled_smooth",
            "dat_enabled": dat,
            "K": 30,
            "wall_budget_ms": None,
            "num_frames": 300 if tier == 3 else 120,
            "exploded": False,
            "nan_frames": 0,
            "init_penetrations": 0,
            "total_penetrations": 0,
            "total_tunneling": 0,
            "min_clearance_mm": 1.0,
            "disp_ratio": disp,
            "pos_nrmse": 0.04,
            "body_pos_err_max_mm": 0.0,
            "body_pos_err_rms_mm": 0.0,
            "body_rot_err_max_deg": 0.0,
            "energy_jitter_d2": 0.01,
            "contact_force_jitter_d2": 0.01,
            "step_wall_ms_mean": 3.0,
            "macroscopic": {},
        }

    pa_cand, pb_cand, pa_orig, pa_new = {}, {}, {}, {}
    for sid in TIER3_HOLDOUT_SCENE_IDS:
        m = get_manifest(sid, allow_holdout=True)
        pa_cand[sid] = _mk_pa(sid, 3, "holdout", 2e-4, m.dat_enabled)
        pb_cand[sid] = _mk_pb(sid, 3, "holdout", 1.02, m.dat_enabled)
        pa_orig[sid] = _mk_pa(sid, 3, "holdout", 2e-2, m.dat_enabled)
        pa_new[sid] = _mk_pa(sid, 3, "holdout", 1e-4, m.dat_enabled)

    summary = {
        "scene_ids": list(TIER3_HOLDOUT_SCENE_IDS),
        "by_k": {
            "30": {
                "protocol_a": {
                    "cand": pa_cand,
                    ORIGINAL_NEDO_NAME: pa_orig,
                    "baseline_damped_newton_ccd": pa_new,
                },
                "protocol_b": {"cand": pb_cand},
            }
        },
    }
    sc = build_ratchet_scorecard(summary, candidate_name="cand", K=30)
    assert "holdout" in sc.group_gm_model
    assert math.isclose(sc.group_gain_vs_orig_nedo["holdout"], 100.0, rel_tol=1e-3)
    assert math.isclose(sc.group_newton_parity["holdout"], 2.0, rel_tol=1e-3)
    assert all(r.stage1_pass for r in sc.scene_rows)
    md = render_scorecard_markdown(sc)
    assert "`holdout`" in md

    # Freeze violation on a Tier-3 holdout scene must be caught
    pb_cand["holdout_narrow_slide_long"]["disp_ratio"] = 0.20
    sc_bad = build_ratchet_scorecard(summary, candidate_name="cand", K=30)
    bad_row = next(r for r in sc_bad.scene_rows if r.scene_id == "holdout_narrow_slide_long")
    assert not bad_row.stage1_pass
    assert any("disp_ratio" in v for v in bad_row.violations)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Warp cloth kernels require CUDA")
def test_wave2_and_tier3_determinism_init_pen_and_f32_f64_parity() -> None:
    """Verify deterministic build, init_penetrations==0, and exact f32/f64 parity on all 10 new scenes."""
    all_new: list[tuple[str, bool]] = [
        *((sid, False) for sid in TIER2_MANIP_WAVE2_SCENE_IDS),
        *((sid, True) for sid in TIER3_HOLDOUT_SCENE_IDS),
    ]
    for sid, allow_ho in all_new:
        prob = build_scene(sid, device=DEVICE, allow_holdout=allow_ho)
        prob2 = build_scene(sid, device=DEVICE, allow_holdout=allow_ho)

        # Deterministic construction
        assert torch.equal(prob.initial_positions, prob2.initial_positions), f"{sid}: non-deterministic x0"
        assert torch.equal(prob.initial_velocity, prob2.initial_velocity), f"{sid}: non-deterministic v0"
        b1, b2 = prob.initial_body(), prob2.initial_body()
        if b1 is not None:
            assert b2 is not None and torch.equal(b1, b2), f"{sid}: non-deterministic body0"
        c1, c2 = prob.control_at(10), prob2.control_at(10)
        if c1.body_next is not None:
            assert c2.body_next is not None and torch.equal(c1.body_next, c2.body_next), f"{sid}: non-deterministic body(10)"
        if c1.pin_targets is not None:
            assert c2.pin_targets is not None and torch.equal(c1.pin_targets, c2.pin_targets), f"{sid}: non-deterministic pins(10)"

        # Energy contract enforcement
        assert_energy_contract_compatible(
            prob,
            solver_dat=prob.dat_enabled,
            solver_contact_model=prob.energy_contract if prob.energy_contract in ("ipc", "ipc_cloth", "cubic") else None,
        )
        if prob.dat_enabled:
            with pytest.raises(ValueError):
                assert_energy_contract_compatible(prob, solver_dat=False)

        # Hard init_penetrations == 0 invariant
        x = prob.initial_positions.clone()
        v = prob.initial_velocity.clone()
        b = prob.initial_body()
        rep0 = prob.audit_penetrations(x, x, b, b)
        assert rep0.total_violations == 0, f"{sid}: init penetration violation {rep0}"

        # Float32 vs Float64 energy & gradient parity
        ctrl = prob.control_at(0)
        inertial = prob.predict(x, v, ctrl)
        ctx = prob.prepare_step(x, b, ctrl)

        gen = torch.Generator(device=DEVICE).manual_seed(321)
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
def test_wave2_and_tier3_short_f64_certification(tmp_path: Path) -> None:
    """Verify Float64 DampedNewtonCCD certifies all 4 Wave-2 scenes and all 6 Tier-3 scenes (short horizon)."""
    cache_dir = tmp_path / "wave2_ho_refs"
    all_new: list[tuple[str, bool]] = [
        *((sid, False) for sid in TIER2_MANIP_WAVE2_SCENE_IDS),
        *((sid, True) for sid in TIER3_HOLDOUT_SCENE_IDS),
    ]
    for sid, allow_ho in all_new:
        prob = build_scene(sid, device=DEVICE, allow_holdout=allow_ho)
        ref = load_or_build_reference(prob, cache_dir, num_frames=2)
        cert = ref["certificate"]
        assert cert["init_penetrations"] == 0, f"{sid}: {cert}"
        assert cert["total_penetrations"] == 0, f"{sid}: {cert}"
        assert cert["total_tunneling"] == 0, f"{sid}: {cert}"
        assert cert["status"] == "CERTIFIED", f"{sid}: not certified: {cert}"
