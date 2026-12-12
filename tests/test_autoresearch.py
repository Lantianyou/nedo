"""CPU unit tests for NeDO Autoresearch (engine, ratchet, lane policy, Tier-2 worktree guardrails)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_RESEARCH = REPO_ROOT / "scripts" / "research"
if str(SCRIPTS_RESEARCH) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_RESEARCH))

import autoresearch as ar  # noqa: E402
import autoresearch_worktree as ar_wt  # noqa: E402

from nedo.train.multiphysics.config import parse_generalist_config  # noqa: E402


def _make_summary(
    *,
    name: str,
    k15_pass: bool = True,
    k30_pass: bool = True,
    k15_viols: int = 0,
    k30_viols: int = 0,
    gm_k15: float = 5e-5,
    gm_k30: float = 1e-5,
    np_k15: dict[str, float] | None = None,
    np_k30: dict[str, float] | None = None,
) -> dict:
    return {
        "name": name,
        "git_sha": "abc1234",
        "ks": [15, 30],
        "by_k": {
            "15": {
                "reports": {
                    name: {
                        "stage1_pass": k15_pass,
                        "violations": [{"scene_id": f"v{i}"} for i in range(k15_viols)],
                        "group_gm_rel_energy_gap": {"spec_lock": gm_k15, "nonlin_lowfreq": gm_k15},
                        "ratios_vs_newton": np_k15 or {},
                    }
                }
            },
            "30": {
                "reports": {
                    name: {
                        "stage1_pass": k30_pass,
                        "violations": [{"scene_id": f"v{i}"} for i in range(k30_viols)],
                        "group_gm_rel_energy_gap": {"spec_lock": gm_k30, "nonlin_lowfreq": gm_k30},
                        "ratios_vs_newton": np_k30 or {},
                    }
                }
            },
        },
    }


@pytest.mark.cpu
def test_ratchet_enforces_core13_guard_and_noise_floor() -> None:
    inc_core = _make_summary(name="inc", k15_pass=True, k30_pass=True)
    inc_ext = _make_summary(
        name="inc",
        k15_pass=False,
        k30_pass=False,
        k15_viols=1,
        k30_viols=2,
        np_k15={"nonlin_lowfreq": 100.0, "contact_filter": 1.0, "friction_time": 1000.0, "manip": 80.0},
        np_k30={"nonlin_lowfreq": 6.0, "contact_filter": 1.0, "friction_time": 60.0, "manip": 20.0},
    )
    inc = ar.score_bench_summaries(inc_core, inc_ext)
    assert inc.n_groups_le_2x_newton_k30 == 1
    assert not inc.wave2_eligible

    # 1) Core 13 regression -> hard DISCARD even if Ext10 improves hugely.
    bad_core = _make_summary(name="c1", k15_pass=False, k30_pass=True, k15_viols=1)
    great_ext = _make_summary(
        name="c1",
        k15_pass=True,
        k30_pass=True,
        k15_viols=0,
        k30_viols=0,
        np_k15={"nonlin_lowfreq": 1.2, "contact_filter": 1.0, "friction_time": 1.2, "manip": 1.2},
        np_k30={"nonlin_lowfreq": 1.1, "contact_filter": 1.0, "friction_time": 1.1, "manip": 1.1},
    )
    dec, reason, _ = ar.decide_ratchet(ar.score_bench_summaries(bad_core, great_ext), inc)
    assert dec == "DISCARD"
    assert "core13_guard_regression" in reason

    # 2) Tiny improvement inside +-5.23% noise floor -> SCOUT (not promoted to KEEP).
    tiny_ext = _make_summary(
        name="c2",
        k15_pass=False,
        k30_pass=False,
        k15_viols=1,
        k30_viols=2,
        np_k15={"nonlin_lowfreq": 98.0, "contact_filter": 1.0, "friction_time": 980.0, "manip": 78.0},
        np_k30={"nonlin_lowfreq": 5.9, "contact_filter": 1.0, "friction_time": 58.0, "manip": 19.5},
    )
    dec2, _, imp2 = ar.decide_ratchet(ar.score_bench_summaries(inc_core, tiny_ext), inc)
    assert dec2 == "SCOUT"
    assert 0.0 < imp2 <= 5.23

    # 3) Strong Newton-parity improvement (>5.23%) + Wave-2 eligibility -> KEEP.
    win_ext = _make_summary(
        name="c3",
        k15_pass=False,
        k30_pass=False,
        k15_viols=1,
        k30_viols=1,
        np_k15={"nonlin_lowfreq": 8.0, "contact_filter": 1.0, "friction_time": 12.0, "manip": 6.0},
        np_k30={"nonlin_lowfreq": 1.8, "contact_filter": 1.0, "friction_time": 1.9, "manip": 3.0},
    )
    win_score = ar.score_bench_summaries(inc_core, win_ext)
    assert win_score.n_groups_le_2x_newton_k30 == 3
    assert win_score.wave2_eligible
    dec3, _, imp3 = ar.decide_ratchet(win_score, inc)
    assert dec3 == "KEEP"
    assert imp3 > 5.23


@pytest.mark.cpu
def test_lane_selection_respects_preferred_and_peer_coexistence() -> None:
    spec = ar.load_campaign_spec(REPO_ROOT / "research" / "autoresearch" / "newton_parity_wave1.yaml")
    # Peer session active on lane0 -> only lane1..lane3 selected.
    assert ar.select_dispatch_lanes(spec, {"lane1", "lane2", "lane3"}) == ["lane1", "lane2", "lane3"]
    # Peer session idle on lane0 -> preferred first, then lane0 overflow.
    assert ar.select_dispatch_lanes(spec, {"lane0", "lane1", "lane2", "lane3"}) == [
        "lane1",
        "lane2",
        "lane3",
        "lane0",
    ]
    # Peer session idle on lane0 + scout0 -> preferred first, then lane0 + scout0 overflow (19 train GPUs).
    assert ar.select_dispatch_lanes(spec, {"lane0", "lane1", "lane2", "lane3", "scout0"}) == [
        "lane1",
        "lane2",
        "lane3",
        "lane0",
        "scout0",
    ]
    assert ar._lane_gpu_count("lane0") == 4
    assert ar._lane_gpu_count("scout0") == 3
    # Explicit no-overflow -> never uses lane0/scout0 even when idle.
    assert ar.select_dispatch_lanes(spec, {"lane0", "lane1", "lane2", "lane3", "scout0"}, allow_overflow=False) == [
        "lane1",
        "lane2",
        "lane3",
    ]


@pytest.mark.cpu
def test_tier2_worktree_path_guardrails_block_fused_and_locked_exam() -> None:
    assert ar_wt.validate_mutation_paths(["src/nedo/train/multiphysics/coupled.py"]) == []
    assert ar_wt.validate_mutation_paths(["src/nedo/nn/multigrid.py", "src/nedo/nn/sa_amg.py"]) == []

    # Strictly orthogonal: fused solver paths must be hard-rejected.
    v_fused = ar_wt.validate_mutation_paths(["src/nedo/nn/fused/v2.py"])
    assert any("forbidden" in v for v in v_fused)

    # Locked benchmark & eval paths must be hard-rejected.
    v_bench = ar_wt.validate_mutation_paths(["src/nedo/bench_v2/gates.py"])
    assert any("forbidden" in v for v in v_bench)
    v_eval = ar_wt.validate_mutation_paths(["src/nedo/eval/ref_cache.py"])
    assert any("forbidden" in v for v in v_eval)
    v_lock = ar_wt.validate_mutation_paths([".auto/bench_v2_lock.sha256"])
    assert any("forbidden" in v for v in v_lock)

    # Arbitrary unrelated files outside allowlist must be rejected.
    v_other = ar_wt.validate_mutation_paths(["README.md"])
    assert any("allowlist" in v for v in v_other)


@pytest.mark.cpu
def test_campaign_spec_seed_configs_roundtrip_cli_and_preflight() -> None:
    spec = ar.load_campaign_spec(REPO_ROOT / "research" / "autoresearch" / "newton_parity_wave1.yaml")
    assert len(spec.seed_proposals) >= 3
    for idx, proposal in enumerate(spec.seed_proposals):
        cfg = ar.build_candidate_config(
            spec,
            proposal.overrides,
            out_dir=f"/tmp/test_ar_seed_{idx}",
            init_weights=proposal.init_weights or spec.init_weights,
            seed=spec.seed + idx,
        )
        cli = ar.config_to_cli_args(cfg)
        assert "--out" not in cli
        assert "--auto-bench" not in cli
        parsed = parse_generalist_config(["--out", "preflight", *cli])
        assert parsed.families == cfg.families
        assert parsed.lr_max == pytest.approx(cfg.lr_max)
        assert parsed.sa_amg_nn_residual == pytest.approx(cfg.sa_amg_nn_residual)
        assert parsed.weight_spec == cfg.weight_spec
        assert parsed.iter_budgets == cfg.iter_budgets


@pytest.mark.cpu
def test_dry_run_end_to_end_campaign_and_worktree_patch_apply(tmp_path: Path) -> None:
    spec_path = REPO_ROOT / "research" / "autoresearch" / "newton_parity_wave1.yaml"
    state_dir = tmp_path / "ar_state"

    # Run 6 dry-run trials across lanes (exercises seed wave + Optuna TPE + evolutionary mutations).
    rc = ar.main(["run", "--spec", str(spec_path), "--state-dir", str(state_dir), "--max-trials", "6", "--dry-run"])
    assert rc == 0

    store = ar.StateStore(state_dir)
    state = store.load()
    assert len(state.trials) == 6
    assert all(t.status == "completed" for t in state.trials)
    assert (state_dir / "dashboard.html").exists()

    tel = ar.compute_telemetry(state)
    assert tel["completed"] == 6
    assert tel["error"] == 0

    # Verify graceful STOP prevents dispatching additional trials.
    assert ar.main(["stop", "--state-dir", str(state_dir), "--reason", "unit-test"]) == 0
    assert store.stop_requested()
    assert ar.main(["run", "--spec", str(spec_path), "--state-dir", str(state_dir), "--max-trials", "2", "--dry-run"]) == 0
    assert len(store.load().trials) == 6

    # Verify Tier-2 worktree mutator creates, applies, commits, and cleans up on a scratch git repo.
    scratch_repo = tmp_path / "scratch_repo"
    scratch_repo.mkdir()
    subprocess.run(["git", "init", "-b", "main"], cwd=scratch_repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "ar@test.local"], cwd=scratch_repo, check=True)
    subprocess.run(["git", "config", "user.name", "AR Test"], cwd=scratch_repo, check=True)
    target = scratch_repo / "src" / "nedo" / "train" / "multiphysics" / "health.py"
    target.parent.mkdir(parents=True)
    target.write_text("VALUE = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=scratch_repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=scratch_repo, check=True, capture_output=True)

    patch = (
        "--- a/src/nedo/train/multiphysics/health.py\n"
        "+++ b/src/nedo/train/multiphysics/health.py\n"
        "@@ -1 +1 @@\n"
        "-VALUE = 1\n"
        "+VALUE = 2\n"
    )
    mut = ar_wt.apply_patch_and_commit(
        campaign="unit",
        trial_id="t001",
        patch_text=patch,
        hypothesis="bump constant",
        base_ref="HEAD",
        run_gate=False,
        repo_root=scratch_repo,
        worktree_root=tmp_path / "wts",
    )
    assert mut.branch == "ar/unit/t001"
    assert (mut.worktree_path / "src/nedo/train/multiphysics/health.py").read_text(encoding="utf-8") == "VALUE = 2\n"
    ar_wt.cleanup_worktree(mut.worktree_path, mut.branch, repo_root=scratch_repo, delete_branch=True)
    assert not mut.worktree_path.exists()
    branches = subprocess.check_output(["git", "branch", "--list", "ar/unit/t001"], cwd=scratch_repo, text=True).strip()
    assert branches == ""


@pytest.mark.cpu
def test_submit_bench_accepts_extended_profile_and_retry_eval_rescues_ckpt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Verify submit.py bench CLI accepts --profile extended (fixes autoresearch eval bug).
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "cluster" / "submit.py"), "bench", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "extended" in proc.stdout

    # Verify Core 13 fail-fast skips extended profile to avoid wasting eval GPU-hours.
    spec_path = REPO_ROOT / "research" / "autoresearch" / "newton_parity_wave1.yaml"
    state_dir = tmp_path / "ar_rescue"
    assert ar.main(["run", "--spec", str(spec_path), "--state-dir", str(state_dir), "--max-trials", "2", "--dry-run"]) == 0
    store = ar.StateStore(state_dir)

    def _corrupt(st: ar.CampaignState) -> None:
        st.trials[0].status = "failed"
        st.trials[0].decision = "ERROR"
        st.trials[0].score = None
        st.trials[1].status = "failed"
        st.trials[1].decision = "ERROR"
        st.trials[1].ckpt_path = ""
        st.trials[1].score = None

    store.mutate(_corrupt)
    assert (
        ar.main(
            [
                "retry-eval",
                "--spec",
                str(spec_path),
                "--state-dir",
                str(state_dir),
                "--requeue-untrained",
                "--dry-run",
            ]
        )
        == 0
    )
    rescued = store.load()
    assert rescued.trials[0].status == "completed"
    assert rescued.trials[0].decision != "ERROR"
    queued = list((state_dir / "proposals").glob("*.json"))
    assert len(queued) == 1

    # Verify fail-fast Core 13 guard skips extended bench when standard fails.
    engine = ar.AutoresearchEngine(
        ar.load_campaign_spec(spec_path),
        spec_path,
        state_dir,
        dry_run=False,
        log_to_ledger=False,
        sync_board=False,
    )
    bench_profiles_called: list[str] = []

    def _fake_bench(record: ar.TrialRecord, profile: str, out_dir: str, ref: str) -> None:
        bench_profiles_called.append(profile)

    monkeypatch.setattr(engine, "_run_bench_profile", _fake_bench)
    monkeypatch.setattr(
        ar,
        "_load_json_local_or_remote",
        lambda _p: _make_summary(name="fail_core", k15_pass=False, k30_pass=True, k15_viols=1),
    )
    rec = rescued.trials[0].model_copy(deep=True)
    rec.trial_id = "fail_core"
    out = engine._evaluate_and_ratchet(rec, None, override_ref="deadbeef" * 5)
    assert bench_profiles_called == ["standard"]
    assert out.decision == "DISCARD"
    assert "core13_guard_regression" in out.decision_reason


@pytest.mark.cpu
def test_tiered_pareto_gate_green_zone_and_gap_group_rules() -> None:
    core_ok = _make_summary(name="ok", k15_pass=True, k30_pass=True, gm_k15=3.2e-5, gm_k30=4.5e-6)
    inc_ext = _make_summary(
        name="inc",
        k15_pass=True,
        k30_pass=True,
        np_k15={"nonlin_lowfreq": 90.0, "contact_filter": 1.05, "friction_time": 9000.0, "manip": 85.0},
        np_k30={"nonlin_lowfreq": 5.91, "contact_filter": 1.01, "friction_time": 73.57, "manip": 14.40},
    )
    inc = ar.score_bench_summaries(core_ok, inc_ext)

    # 1) Green-zone contact_filter 1.01x -> 1.08x (<= 1.5x) must NOT be falsely blocked.
    green_ok_ext = _make_summary(
        name="green_ok",
        k15_pass=True,
        k30_pass=True,
        np_k15={"nonlin_lowfreq": 80.0, "contact_filter": 1.08, "friction_time": 7000.0, "manip": 75.0},
        np_k30={"nonlin_lowfreq": 4.90, "contact_filter": 1.08, "friction_time": 24.0, "manip": 6.50},
    )
    dec, reason, imp = ar.decide_ratchet(ar.score_bench_summaries(core_ok, green_ok_ext), inc)
    assert dec == "KEEP", f"expected KEEP for green-zone 1.01->1.08, got {dec}: {reason}"
    assert imp > 5.23

    # 2) Green-zone group in (1.5x, 2.0x]: <= 15% regression vs best passes, > 15% or > 2.0x blocks to SCOUT.
    inc_hi_green = ar.score_bench_summaries(
        core_ok,
        _make_summary(
            name="inc_hi",
            k15_pass=True,
            k30_pass=True,
            np_k15={"nonlin_lowfreq": 80.0, "contact_filter": 1.60, "friction_time": 5000.0, "manip": 60.0},
            np_k30={"nonlin_lowfreq": 5.0, "contact_filter": 1.60, "friction_time": 20.0, "manip": 10.0},
        ),
    )
    # 1.60 -> 1.80 (+12.5% <= 15%, <= 2.0x) -> KEEP
    green_band_ok = ar.score_bench_summaries(
        core_ok,
        _make_summary(
            name="gb_ok",
            k15_pass=True,
            k30_pass=True,
            np_k15={"nonlin_lowfreq": 60.0, "contact_filter": 1.75, "friction_time": 3000.0, "manip": 45.0},
            np_k30={"nonlin_lowfreq": 3.5, "contact_filter": 1.80, "friction_time": 12.0, "manip": 7.0},
        ),
    )
    dec_gb, _, _ = ar.decide_ratchet(green_band_ok, inc_hi_green)
    assert dec_gb == "KEEP"

    # 1.60 -> 1.90 (+18.75% > 15%, above 1.5x) -> blocked to SCOUT
    green_band_reg = ar.score_bench_summaries(
        core_ok,
        _make_summary(
            name="gb_reg",
            k15_pass=True,
            k30_pass=True,
            np_k15={"nonlin_lowfreq": 60.0, "contact_filter": 1.85, "friction_time": 3000.0, "manip": 45.0},
            np_k30={"nonlin_lowfreq": 3.5, "contact_filter": 1.90, "friction_time": 12.0, "manip": 7.0},
        ),
    )
    dec_gr, reason_gr, _ = ar.decide_ratchet(green_band_reg, inc_hi_green)
    assert dec_gr == "SCOUT"
    assert "pareto_seesaw_blocked" in reason_gr
    assert "contact_filter" in reason_gr

    # Historical best prevents slow creep inside (1.5x, 2.0x]: best=1.55, inc=1.70, cand=1.85 (+19.4% vs best).
    inc_mid_green = ar.score_bench_summaries(
        core_ok,
        _make_summary(
            name="inc_mid",
            k15_pass=True,
            k30_pass=True,
            np_k15={"nonlin_lowfreq": 80.0, "contact_filter": 1.70, "friction_time": 5000.0, "manip": 60.0},
            np_k30={"nonlin_lowfreq": 5.0, "contact_filter": 1.70, "friction_time": 20.0, "manip": 10.0},
        ),
    )
    creep_cand = ar.score_bench_summaries(
        core_ok,
        _make_summary(
            name="creep",
            k15_pass=True,
            k30_pass=True,
            np_k15={"nonlin_lowfreq": 55.0, "contact_filter": 1.80, "friction_time": 2500.0, "manip": 40.0},
            np_k30={"nonlin_lowfreq": 3.2, "contact_filter": 1.85, "friction_time": 10.0, "manip": 6.5},
        ),
    )
    dec_cr, reason_cr, _ = ar.decide_ratchet(
        creep_cand, inc_mid_green, best_group_ratios={"contact_filter": 1.55}
    )
    assert dec_cr == "SCOUT"
    assert "pareto_seesaw_blocked" in reason_cr
    assert "contact_filter" in reason_cr

    # Green-zone exit: 1.01x -> 2.05x (> 2.0x) -> blocked to SCOUT
    green_exit = ar.score_bench_summaries(
        core_ok,
        _make_summary(
            name="g_exit",
            k15_pass=True,
            k30_pass=True,
            np_k15={"nonlin_lowfreq": 50.0, "contact_filter": 2.1, "friction_time": 2000.0, "manip": 40.0},
            np_k30={"nonlin_lowfreq": 3.0, "contact_filter": 2.05, "friction_time": 8.0, "manip": 5.0},
        ),
    )
    dec_ge, reason_ge, _ = ar.decide_ratchet(green_exit, inc)
    assert dec_ge == "SCOUT"
    assert "green_exit" in reason_ge

    # 3) Unmet gap group 10% boundary: 14.40 -> 15.84 (+10.0%) passes, 14.40 -> 15.85 (+10.07%) blocks to SCOUT.
    gap_boundary_ok = ar.score_bench_summaries(
        core_ok,
        _make_summary(
            name="gap_ok",
            k15_pass=True,
            k30_pass=True,
            np_k15={"nonlin_lowfreq": 80.0, "contact_filter": 1.05, "friction_time": 5000.0, "manip": 80.0},
            np_k30={"nonlin_lowfreq": 4.50, "contact_filter": 1.05, "friction_time": 18.0, "manip": 15.84},
        ),
    )
    dec_b_ok, _, _ = ar.decide_ratchet(gap_boundary_ok, inc)
    assert dec_b_ok == "KEEP"

    gap_boundary_fail = ar.score_bench_summaries(
        core_ok,
        _make_summary(
            name="gap_fail",
            k15_pass=True,
            k30_pass=True,
            np_k15={"nonlin_lowfreq": 80.0, "contact_filter": 1.05, "friction_time": 5000.0, "manip": 80.0},
            np_k30={"nonlin_lowfreq": 4.50, "contact_filter": 1.05, "friction_time": 18.0, "manip": 15.85},
        ),
    )
    dec_b_fail, reason_b_fail, _ = ar.decide_ratchet(gap_boundary_fail, inc)
    assert dec_b_fail == "SCOUT"
    assert "pareto_seesaw_blocked" in reason_b_fail
    assert "manip" in reason_b_fail

    # 4) Even a Wave-2 group-count milestone cannot sneak past a >10% gap regression.
    wave2_seesaw = ar.score_bench_summaries(
        core_ok,
        _make_summary(
            name="w2_seesaw",
            k15_pass=True,
            k30_pass=True,
            np_k15={"nonlin_lowfreq": 20.0, "contact_filter": 1.02, "friction_time": 2000.0, "manip": 95.0},
            np_k30={"nonlin_lowfreq": 1.80, "contact_filter": 1.02, "friction_time": 15.0, "manip": 21.0},
        ),
    )
    assert wave2_seesaw.n_groups_le_2x_newton_k30 == 2
    dec_w2, reason_w2, _ = ar.decide_ratchet(wave2_seesaw, inc)
    assert dec_w2 == "SCOUT"
    assert "pareto_seesaw_blocked" in reason_w2
    assert "manip" in reason_w2

    # 5) Core 13 non-zero violations must DISCARD even if stage1_pass flags are True.
    core_sneaky_viol = _make_summary(name="bad_c", k15_pass=True, k30_pass=True, k15_viols=1, k30_viols=0)
    dec_cv, reason_cv, _ = ar.decide_ratchet(ar.score_bench_summaries(core_sneaky_viol, green_ok_ext), inc)
    assert dec_cv == "DISCARD"
    assert "core13_guard_regression" in reason_cv


@pytest.mark.cpu
def test_tiered_pareto_gate_offline_historical_replay_wave1() -> None:
    """Offline replay of real newton_parity_wave1 history (anchor, t000..t013) from PROB-005."""
    core_ok = _make_summary(name="core_ok", k15_pass=True, k30_pass=True, gm_k15=3.2e-5, gm_k30=4.5e-6)

    def _hist(
        name: str,
        *,
        k15_viols: int,
        k30_viols: int,
        np_k15: dict[str, float],
        np_k30: dict[str, float],
    ) -> ar.ScoreBreakdown:
        return ar.score_bench_summaries(
            core_ok,
            _make_summary(
                name=name,
                k15_pass=(k15_viols == 0),
                k30_pass=(k30_viols == 0),
                k15_viols=k15_viols,
                k30_viols=k30_viols,
                np_k15=np_k15,
                np_k30=np_k30,
            ),
        )

    anchor = _hist(
        "anchor",
        k15_viols=1,
        k30_viols=0,
        np_k15={"nonlin_lowfreq": 101.8173, "contact_filter": 1.0572, "friction_time": 13913.76, "manip": 96.331},
        np_k30={"nonlin_lowfreq": 5.9110, "contact_filter": 1.0073, "friction_time": 73.5725, "manip": 14.4046},
    )
    t000 = _hist(
        "t000",
        k15_viols=0,
        k30_viols=0,
        np_k15={"nonlin_lowfreq": 114.4455, "contact_filter": 1.0079, "friction_time": 15283.5239, "manip": 91.5947},
        np_k30={"nonlin_lowfreq": 5.8596, "contact_filter": 1.0113, "friction_time": 18.2722, "manip": 15.5621},
    )
    t002 = _hist(
        "t002",
        k15_viols=1,
        k30_viols=0,
        np_k15={"nonlin_lowfreq": 73.4759, "contact_filter": 1.0271, "friction_time": 28756.9804, "manip": 87.5897},
        np_k30={"nonlin_lowfreq": 4.7297, "contact_filter": 1.0083, "friction_time": 52.0682, "manip": 16.1482},
    )
    t007 = _hist(
        "t007",
        k15_viols=0,
        k30_viols=0,
        np_k15={"nonlin_lowfreq": 90.7808, "contact_filter": 1.0091, "friction_time": 10446.8877, "manip": 98.8621},
        np_k30={"nonlin_lowfreq": 5.9685, "contact_filter": 1.0074, "friction_time": 10.8104, "manip": 20.8413},
    )
    t013 = _hist(
        "t013",
        k15_viols=0,
        k30_viols=0,
        np_k15={"nonlin_lowfreq": 88.7803, "contact_filter": 1.0082, "friction_time": 8580.3248, "manip": 80.9657},
        np_k30={"nonlin_lowfreq": 4.9684, "contact_filter": 1.0372, "friction_time": 24.5321, "manip": 6.2066},
    )

    # Direct vs anchor checks:
    # - t000 (manip +8.0% <= 10%, fric -75.2%, nonlin -0.9%, contact 1.01 <= 1.5) -> KEEP
    dec_t000, _, imp_t000 = ar.decide_ratchet(t000, anchor)
    assert dec_t000 == "KEEP"
    assert imp_t000 > 5.23

    # - t007 (manip 14.40 -> 20.84, +44.7% > 10%) -> blocked as SCOUT despite higher composite
    dec_t007_vs_anchor, reason_t007_anchor, imp_t007_anchor = ar.decide_ratchet(t007, anchor)
    assert dec_t007_vs_anchor == "SCOUT"
    assert imp_t007_anchor > 5.23
    assert "pareto_seesaw_blocked" in reason_t007_anchor
    assert "manip" in reason_t007_anchor

    # - t013 vs anchor (all 3 gap groups improved sharply, contact 1.04 <= 1.5) -> KEEP
    dec_t013_vs_anchor, _, imp_t013_anchor = ar.decide_ratchet(t013, anchor)
    assert dec_t013_vs_anchor == "KEEP"
    assert imp_t013_anchor > 5.23

    # Sequential replay (anchor -> t000 -> t002 -> t007 -> t013 -> balanced successor):
    champion = anchor
    best_ratios = dict(anchor.ext10_newton_ratios_k30)

    def _step(cand: ar.ScoreBreakdown) -> tuple[str, str, float]:
        nonlocal champion
        dec, reason, imp = ar.decide_ratchet(cand, champion, best_group_ratios=best_ratios)
        if dec == "KEEP":
            champion = cand
            for g, v in cand.ext10_newton_ratios_k30.items():
                best_ratios[g] = min(best_ratios.get(g, v), v)
        return dec, reason, imp

    assert _step(t000)[0] == "KEEP"
    assert champion is t000

    # t002 regressed K=15 violations (1 > 0) -> DISCARD
    dec_t002, reason_t002, _ = _step(t002)
    assert dec_t002 == "DISCARD"
    assert "ext10_k15_violation_regression" in reason_t002

    # t007 vs t000 (manip 15.56 -> 20.84, +33.9% > 10%) -> SCOUT; champion remains t000!
    dec_t007, reason_t007, _ = _step(t007)
    assert dec_t007 == "SCOUT"
    assert "pareto_seesaw_blocked" in reason_t007
    assert "manip" in reason_t007
    assert champion is t000

    # t013 vs t000 (manip improved 15.56 -> 6.21, but friction_time regressed 18.27 -> 24.53, +34.3% > 10%) -> SCOUT
    dec_t013, reason_t013, _ = _step(t013)
    assert dec_t013 == "SCOUT"
    assert "pareto_seesaw_blocked" in reason_t013
    assert "friction_time" in reason_t013
    assert champion is t000

    # Balanced candidate improving all gap groups while contact_filter jitters 1.01 -> 1.08 -> KEEP!
    t_balanced = _hist(
        "t_balanced",
        k15_viols=0,
        k30_viols=0,
        np_k15={"nonlin_lowfreq": 78.0, "contact_filter": 1.06, "friction_time": 6500.0, "manip": 70.0},
        np_k30={"nonlin_lowfreq": 4.20, "contact_filter": 1.08, "friction_time": 12.50, "manip": 5.80},
    )
    dec_bal, _, imp_bal = _step(t_balanced)
    assert dec_bal == "KEEP"
    assert imp_bal > 5.23
    assert champion is t_balanced
    assert best_ratios["contact_filter"] == pytest.approx(1.0073)


@pytest.mark.cpu
def test_engine_serializes_concurrent_train_submissions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure multi-lane train launches serialize submit.py calls to prevent sync_sha.sh races (t014)."""
    import threading
    import time

    spec_path = REPO_ROOT / "research" / "autoresearch" / "newton_parity_wave1.yaml"
    engine = ar.AutoresearchEngine(
        ar.load_campaign_spec(spec_path),
        spec_path,
        tmp_path / "ar_serial",
        dry_run=False,
        log_to_ledger=False,
        sync_board=False,
    )
    active = 0
    max_active = 0
    guard = threading.Lock()

    def _fake_run(*args, **kwargs):
        nonlocal active, max_active
        with guard:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.05)
        with guard:
            active -= 1
        return subprocess.CompletedProcess(args[0], returncode=1, stdout="", stderr="expected mock stop")

    monkeypatch.setattr(ar.subprocess, "run", _fake_run)
    errors: list[str] = []

    def _worker(lane: str, num: int) -> None:
        rec = ar.TrialRecord(
            trial_id=f"race_t{num:03d}",
            trial_num=num,
            campaign="newton_parity_wave1",
            hypothesis="race check",
            lane=lane,
            parent_ckpt=engine.spec.init_weights,
        )
        try:
            engine._run_training(rec, {}, None)
        except RuntimeError as exc:
            errors.append(str(exc))

    t1 = threading.Thread(target=_worker, args=("lane1", 1))
    t2 = threading.Thread(target=_worker, args=("lane2", 2))
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert len(errors) == 2
    assert max_active == 1
