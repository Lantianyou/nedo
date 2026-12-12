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
    # Explicit no-overflow -> never uses lane0 even when idle.
    assert ar.select_dispatch_lanes(spec, {"lane0", "lane1", "lane2", "lane3"}, allow_overflow=False) == [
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
