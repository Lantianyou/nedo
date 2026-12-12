"""Unit & invariant tests for the isolated NeDO-HOI Guard Set and Problem-Set framework (`src/nedo/bench_hoi/`)."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from nedo.bench_hoi.dataset import generate_hoi_dataset
from nedo.bench_hoi.gates import (
    HOISceneEvalReport,
    evaluate_hoi_scene_gates,
    evaluate_tiered_pareto_gate,
)
from nedo.bench_hoi.physics_hoi import (
    box_surface_samples_with_area,
    friction_tangent_hessian6_spd_f64,
)
from nedo.bench_hoi.problem_probes import (
    probe_prob001_twoway_ipc_and_dat,
    probe_prob004_joint_limits_and_pd,
    probe_prob005_tiered_pareto_replay,
)
from nedo.bench_hoi.scenes_hoi import L2_MVP_SCENE_IDS, build_hoi_scene
from nedo.bench_v2.problem import _friction_work_f64
from nedo.physics.abd.math import unpack_sym3x3


@pytest.mark.cpu
def test_box_surface_voronoi_area_weights() -> None:
    ext = (0.06, 0.04, 0.08)
    coords, weights = box_surface_samples_with_area(ext, subdiv=2)
    assert coords.shape[1] == 3
    assert len(coords) == 26
    assert abs(float(weights.mean().item()) - 1.0) < 1e-12
    assert bool((weights > 0.0).all())


@pytest.mark.cpu
def test_friction_tangent_hessian_spd_and_fd_exact() -> None:
    """Verify exact C^2 tangential friction 3x3 Hessian matches float64 autograd in stick & slip and is PSD."""
    eps = 1e-3
    n = torch.tensor([[0.0, 1.0, 0.0], [0.6, 0.8, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64)
    n = n / n.norm(dim=-1, keepdim=True)
    # Case 0: pure stick (td=0), Case 1: partial stick (0 < td < eps), Case 2: slip (td > eps)
    slip = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.0003, -0.000225, 0.0002],
            [0.004, -0.003, 0.001],
        ],
        dtype=torch.float64,
    )
    fload = torch.tensor([5.0, 8.0, 4.0], dtype=torch.float64)

    h6 = friction_tangent_hessian6_spd_f64(n, slip, fload, eps)
    h33 = unpack_sym3x3(h6)

    for i in range(3):
        evals = torch.linalg.eigvalsh(h33[i])
        assert float(evals.min().item()) >= -1e-10, f"case {i} not PSD: {evals}"
        # Zero normal leakage: H @ n == 0
        hn = h33[i] @ n[i]
        assert float(hn.norm().item()) < 1e-9, f"case {i} leaked into normal direction: {hn}"

        # Compare against exact float64 Hessian of `_friction_work_f64`
        n_i = n[i : i + 1]
        fl_i = fload[i : i + 1]

        def _e_i(u: torch.Tensor, *, _n: torch.Tensor = n_i, _fl: torch.Tensor = fl_i) -> torch.Tensor:
            return _friction_work_f64(u.unsqueeze(0), _n, _fl, eps).squeeze()

        h_auto = torch.func.hessian(_e_i)(slip[i])
        rel = float((h33[i] - h_auto).norm().item() / max(float(h_auto.norm().item()), 1e-12))
        assert rel < 1e-6, f"case {i} mismatch vs autograd Hessian: rel={rel}"


@pytest.mark.cpu
def test_prob001_newton_third_law_fd_and_antilock_dat() -> None:
    res = probe_prob001_twoway_ipc_and_dat(device="cpu")
    assert res["newton_3rd_law_force_rel"] < 1e-10
    assert res["newton_3rd_law_torque_rel"] < 1e-6
    assert res["fd_grad_rel_err"] < 1e-6
    assert res["dat_antilock_gain_x"] > 2.0
    assert res["dat_post_penetrations"] == 0
    assert res["pass"] is True


@pytest.mark.cpu
def test_prob004_huber_pd_saturation_and_joint_limit() -> None:
    res = probe_prob004_joint_limits_and_pd(device="cpu")
    assert res["pd_saturation_ratio"] <= 1.0001
    assert res["barrier_overpowers_saturated_pd"] is True
    assert res["pass"] is True


@pytest.mark.cpu
def test_prob005_tiered_pareto_anti_seesaw_gate() -> None:
    res = probe_prob005_tiered_pareto_replay()
    assert res["t007_replay"]["decision"] == "SCOUT"
    assert "manip" in res["t007_replay"]["regressed_unmet_groups"]
    assert res["green_jitter_breakthrough_replay"]["decision"] == "CHAMPION"
    assert res["pass"] is True

    # Stage-1 failure always DISCARD regardless of group gains
    dec_fail = evaluate_tiered_pareto_gate({"manip": 1.0}, {"manip": 14.4}, stage1_pass=False)
    assert dec_fail.decision == "DISCARD"


@pytest.mark.cpu
def test_negative_control_canary_catches_cheating_solver() -> None:
    base = dict(
        scene_id="hoi_canary_low_fric_slip",
        group="hoi_canary_neg",
        solver_name="cheater",
        K=15,
        bifurcation_class="UNIQUE_TRAJECTORY",
        stage1_pass=False,
        proto_a_gap_median=1e-4,
        proto_a_gap_mean=1e-4,
        proto_a_precond_grad=1e-4,
        abd_ortho_err_max=1e-4,
        abd_det_min=1.0,
        dalembert_force_res_p95=0.01,
        dalembert_torque_res_p95=0.01,
        friction_cone_ratio_max=1.0,
        friction_dissip_min=0.0,
    )
    cheat_rep = evaluate_hoi_scene_gates(
        HOISceneEvalReport(**base, obj_lift_mm=35.0),
        object_char_size_m=0.06,
        d_hat=0.003,
        negative_control=True,
    )
    assert not cheat_rep.stage1_pass
    assert any(v.rule == "negative_control_must_slip" for v in cheat_rep.violations)

    honest_rep = evaluate_hoi_scene_gates(
        HOISceneEvalReport(**base, obj_lift_mm=0.5),
        object_char_size_m=0.06,
        d_hat=0.003,
        negative_control=True,
    )
    assert honest_rep.stage1_pass


@pytest.mark.cpu
def test_l2_mvp_pure_abd_scenes_zero_init_penetration() -> None:
    for sid in ("hoi_rigid_block_grasp_lift", "hoi_peg_in_hole_compliant", "hoi_canary_low_fric_slip"):
        assert sid in L2_MVP_SCENE_IDS
        prob = build_hoi_scene(sid, device="cpu", num_frames=12)
        rep = prob.audit_penetrations(prob.initial_positions, prob.initial_positions, None, None)
        assert rep.total_violations == 0
        assert rep.min_clearance_m > 1e-4


def test_procedural_hoi_dataset_smoke(tmp_path: Path) -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    summary = generate_hoi_dataset(
        tmp_path / "ds",
        num_episodes=4,
        seed=42,
        device=dev,
        num_frames=8,
        solve_f64_episodes=0,
    )
    assert summary["num_episodes"] == 4
    assert sum(summary["family_counts"].values()) == 4
    assert (tmp_path / "ds" / "manifest.jsonl").exists()
    assert (tmp_path / "ds" / "dataset_summary.json").exists()
