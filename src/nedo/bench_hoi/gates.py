"""HOI Stage-1 Hard Gates, Stage-2 Per-Group Metrics, and Tiered Pareto Anti-Seesaw Gate.

Implements:
  - `docs/NEDO_HOI_SPEC.md` §4.4 (HOI Stage-1 Hard Gates & Dimensionless 6D Pose / DSR / Negative Control)
  - `research/PROBLEMS.md` §1.2 (`PROB-005` Tiered Pareto Non-Regression Gate replacing scalar composite_score)
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

from ..bench_v2.gates import GM_FLOOR, _geomean

HOI_GATE_THRESHOLDS: dict[str, float] = {
    "abd_ortho_err_max": 5.0e-3,          # ||A^T A - I||_F <= 5e-3
    "abd_det_min": 0.99,                  # det(A) > 0.99 (no rigid squashing cheat)
    "joint_drift_max_mm": 1.0,            # <= 1.0 mm
    "joint_limit_viol_max_deg": 0.5,      # <= 0.5 deg
    "joint_limit_viol_max_mm": 1.0,       # <= 1.0 mm
    "dalembert_force_res_max": 0.05,      # <= 5% dynamic force balance residual
    "dalembert_torque_res_max": 0.05,     # <= 5% dynamic torque balance residual
    "friction_cone_ratio_max": 1.01,      # ||f_t|| <= 1.01 * mu * f_n
    "friction_dissip_min": -1.0e-6,       # f_t . du_t >= -1e-6
    "pose_rot_err_max_deg": 3.0,          # SO(3) error <= 3.0 deg (UNIQUE_TRAJECTORY)
    "disp_ratio_min": 0.55,
    "disp_ratio_max": 1.55,
    "jitter_ratio_max": 2.5,              # contact_force_jitter_d2 <= 2.5x ref
    "negative_control_max_lift_mm": 12.0, # low-friction canary MUST slip/drop (cannot stay lifted)
}


@dataclass(frozen=True)
class HOIGateViolation:
    scene_id: str
    rule: str
    value: float | str
    limit: float | str


@dataclass
class HOISceneEvalReport:
    scene_id: str
    group: str
    solver_name: str
    K: int
    bifurcation_class: str  # "UNIQUE_TRAJECTORY" | "MULTI_BRANCH_INVARIANT"
    stage1_pass: bool
    violations: list[HOIGateViolation] = field(default_factory=list)
    # Protocol A (frozen keyframe optimization accuracy)
    proto_a_gap_median: float = float("inf")
    proto_a_gap_mean: float = float("inf")
    proto_a_precond_grad: float = float("inf")
    proto_a_wall_ms: float = 0.0
    # Protocol B (closed-loop HOI physical invariants)
    exploded: bool = False
    total_penetrations: int = 0
    total_tunneling: int = 0
    inverted_tets: int = 0
    min_clearance_mm: float = 0.0
    abd_ortho_err_max: float = 0.0
    abd_det_min: float = 1.0
    joint_drift_max_mm: float = 0.0
    joint_limit_viol_max_deg: float = 0.0
    dalembert_force_res_p95: float = 0.0
    dalembert_torque_res_p95: float = 0.0
    friction_cone_ratio_max: float = 0.0
    friction_dissip_min: float = 0.0
    obj_pos_err_max_mm: float = 0.0
    obj_rot_err_max_deg: float = 0.0
    obj_lift_mm: float = 0.0
    obj_net_rot_deg: float = 0.0
    disp_ratio: float = 1.0
    contact_force_jitter_d2: float = 0.0
    step_wall_ms_mean: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_hoi_scene_gates(
    report: HOISceneEvalReport,
    *,
    object_char_size_m: float,
    d_hat: float,
    negative_control: bool = False,
    ref_jitter_d2: float | None = None,
    enforce_pose_gate: bool = True,
) -> HOISceneEvalReport:
    """Apply all HOI Stage-1 Hard Gates from `docs/NEDO_HOI_SPEC.md` §4.4 to a scene report."""
    sid = report.scene_id
    viols: list[HOIGateViolation] = []
    th = HOI_GATE_THRESHOLDS

    if report.exploded or not math.isfinite(report.proto_a_gap_median):
        viols.append(HOIGateViolation(sid, "no_explosion_nan", "exploded", "False"))
    if report.total_penetrations > 0 or report.total_tunneling > 0 or report.inverted_tets > 0:
        viols.append(
            HOIGateViolation(
                sid,
                "zero_pen_tun_inv",
                f"pen={report.total_penetrations},tun={report.total_tunneling},inv={report.inverted_tets}",
                "0",
            )
        )
    if report.abd_ortho_err_max > th["abd_ortho_err_max"]:
        viols.append(HOIGateViolation(sid, "abd_ortho_err", round(report.abd_ortho_err_max, 6), th["abd_ortho_err_max"]))
    if report.abd_det_min < th["abd_det_min"]:
        viols.append(HOIGateViolation(sid, "abd_det_min", round(report.abd_det_min, 6), th["abd_det_min"]))
    if report.joint_drift_max_mm > th["joint_drift_max_mm"]:
        viols.append(HOIGateViolation(sid, "joint_drift_mm", round(report.joint_drift_max_mm, 4), th["joint_drift_max_mm"]))
    if report.joint_limit_viol_max_deg > th["joint_limit_viol_max_deg"]:
        viols.append(
            HOIGateViolation(sid, "joint_limit_viol_deg", round(report.joint_limit_viol_max_deg, 4), th["joint_limit_viol_max_deg"])
        )
    if report.dalembert_force_res_p95 > th["dalembert_force_res_max"]:
        viols.append(
            HOIGateViolation(sid, "dalembert_force_res", round(report.dalembert_force_res_p95, 4), th["dalembert_force_res_max"])
        )
    if report.dalembert_torque_res_p95 > th["dalembert_torque_res_max"]:
        viols.append(
            HOIGateViolation(sid, "dalembert_torque_res", round(report.dalembert_torque_res_p95, 4), th["dalembert_torque_res_max"])
        )
    if report.friction_cone_ratio_max > th["friction_cone_ratio_max"]:
        viols.append(
            HOIGateViolation(sid, "coulomb_friction_cone", round(report.friction_cone_ratio_max, 4), th["friction_cone_ratio_max"])
        )
    if report.friction_dissip_min < th["friction_dissip_min"]:
        viols.append(
            HOIGateViolation(sid, "friction_dissipation", round(report.friction_dissip_min, 7), th["friction_dissip_min"])
        )

    # Anti-cheating negative control canary: low friction MUST slip (cannot falsely lift!)
    if negative_control:
        if report.obj_lift_mm > th["negative_control_max_lift_mm"]:
            viols.append(
                HOIGateViolation(
                    sid,
                    "negative_control_must_slip",
                    round(report.obj_lift_mm, 3),
                    f"<= {th['negative_control_max_lift_mm']} mm",
                )
            )
    else:
        if report.disp_ratio < th["disp_ratio_min"] or report.disp_ratio > th["disp_ratio_max"]:
            viols.append(
                HOIGateViolation(
                    sid,
                    "non_freeze_disp_ratio",
                    round(report.disp_ratio, 4),
                    f"[{th['disp_ratio_min']}, {th['disp_ratio_max']}]",
                )
            )
        if enforce_pose_gate and report.bifurcation_class == "UNIQUE_TRAJECTORY":
            pos_limit_mm = min(0.05 * object_char_size_m, 1.5 * d_hat) * 1000.0
            if report.obj_pos_err_max_mm > pos_limit_mm:
                viols.append(
                    HOIGateViolation(sid, "pose_pos_err_mm", round(report.obj_pos_err_max_mm, 3), round(pos_limit_mm, 3))
                )
            if report.obj_rot_err_max_deg > th["pose_rot_err_max_deg"]:
                viols.append(
                    HOIGateViolation(sid, "pose_rot_err_deg", round(report.obj_rot_err_max_deg, 3), th["pose_rot_err_max_deg"])
                )
        if ref_jitter_d2 is not None and math.isfinite(ref_jitter_d2):
            jitter_lim = max(th["jitter_ratio_max"] * max(ref_jitter_d2, 0.05), 0.25)
            if report.contact_force_jitter_d2 > jitter_lim:
                viols.append(
                    HOIGateViolation(
                        sid, "contact_force_jitter_d2", round(report.contact_force_jitter_d2, 4), round(jitter_lim, 4)
                    )
                )

    report.violations = viols
    report.stage1_pass = len(viols) == 0
    return report


def aggregate_hoi_group_geomeans(reports: list[HOISceneEvalReport]) -> dict[str, float]:
    by_group: dict[str, list[float]] = {}
    for r in reports:
        by_group.setdefault(r.group, []).append(r.proto_a_gap_median)
    return {grp: _geomean(vals, floor=GM_FLOOR) for grp, vals in sorted(by_group.items())}


# ---------------------------------------------------------------------------
# Tiered Pareto Anti-Seesaw Gate (PROB-005, research/PROBLEMS.md §1.2)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TieredParetoDecision:
    decision: str  # "CHAMPION" | "SCOUT" | "DISCARD"
    passed_stage1: bool
    passed_non_regression: bool
    improved_groups: list[str]
    regressed_green_groups: list[str]
    regressed_unmet_groups: list[str]
    reasons: list[str]
    group_deltas: dict[str, float]  # candidate / incumbent ratio per group (<1.0 improved)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_tiered_pareto_gate(
    candidate_ratios: dict[str, float],
    incumbent_ratios: dict[str, float],
    *,
    stage1_pass: bool,
    parity_threshold: float = 2.0,
    green_safe_ceiling: float = 1.5,
    green_max_regression: float = 1.15,
    unmet_max_regression: float = 1.10,
    noise_floor_improvement: float = 0.9477,  # 1 - 0.0523 calibrated noise floor
) -> TieredParetoDecision:
    """Enforce the Tiered Pareto Non-Regression Gate (`PROB-005`).

    Input maps `{group_name: newton_parity_ratio}` (lower is better; `<= 2.0` is green parity).
    Rules:
      1. Stage-1 hard gate failure -> immediate `DISCARD`.
      2. Already-met green groups (`incumbent <= parity_threshold`):
         allowed if `candidate <= green_safe_ceiling` OR
         (`candidate <= parity_threshold` and `candidate / incumbent <= green_max_regression`).
      3. Unmet target groups (`incumbent > parity_threshold`):
         STRICTLY FORBIDDEN to regress by more than 10% (`candidate / incumbent > unmet_max_regression`).
         If a candidate improves another group substantially while violating this guardrail,
         it is downgraded to `SCOUT` (for diagnosis) and BLOCKED from `CHAMPION` promotion.
      4. Promotion to `CHAMPION` requires non-regression pass AND either at least one group
         improving beyond the calibrated noise floor (`<= 0.9477x`) or strict geometric-mean win
         with zero unmet regressions.
    """
    reasons: list[str] = []
    if not stage1_pass:
        return TieredParetoDecision(
            decision="DISCARD",
            passed_stage1=False,
            passed_non_regression=False,
            improved_groups=[],
            regressed_green_groups=[],
            regressed_unmet_groups=[],
            reasons=["Stage-1 hard gate failed"],
            group_deltas={},
        )

    deltas: dict[str, float] = {}
    improved: list[str] = []
    reg_green: list[str] = []
    reg_unmet: list[str] = []

    for grp, inc in sorted(incumbent_ratios.items()):
        if grp not in candidate_ratios:
            continue
        cand = float(candidate_ratios[grp])
        inc_v = max(float(inc), 1e-9)
        rel = cand / inc_v
        deltas[grp] = rel

        if rel <= noise_floor_improvement:
            improved.append(grp)

        if inc_v <= parity_threshold:
            ok_green = (cand <= green_safe_ceiling) or (cand <= parity_threshold and rel <= green_max_regression)
            if not ok_green:
                reg_green.append(grp)
                reasons.append(f"green group '{grp}' regressed: {inc_v:.3f}x -> {cand:.3f}x ({rel:.3f}x)")
        else:
            if rel > unmet_max_regression:
                reg_unmet.append(grp)
                reasons.append(
                    f"unmet group '{grp}' regressed >{(unmet_max_regression - 1.0) * 100:.0f}%: "
                    f"{inc_v:.3f}x -> {cand:.3f}x (+{(rel - 1.0) * 100:.1f}%)"
                )

    non_reg_ok = len(reg_green) == 0 and len(reg_unmet) == 0
    if not non_reg_ok:
        verdict = "SCOUT" if improved else "DISCARD"
        if verdict == "SCOUT":
            reasons.append(f"downgraded to SCOUT: improved {improved} but triggered anti-seesaw guardrail")
        return TieredParetoDecision(
            decision=verdict,
            passed_stage1=True,
            passed_non_regression=False,
            improved_groups=improved,
            regressed_green_groups=reg_green,
            regressed_unmet_groups=reg_unmet,
            reasons=reasons,
            group_deltas=deltas,
        )

    if improved:
        reasons.append(f"passed Tiered Pareto gate with significant improvements in {improved}")
        decision = "CHAMPION"
    else:
        reasons.append("no group improved beyond calibrated noise floor (-5.23%)")
        decision = "DISCARD"

    return TieredParetoDecision(
        decision=decision,
        passed_stage1=True,
        passed_non_regression=True,
        improved_groups=improved,
        regressed_green_groups=reg_green,
        regressed_unmet_groups=reg_unmet,
        reasons=reasons,
        group_deltas=deltas,
    )
