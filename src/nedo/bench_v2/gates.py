"""Two-Stage Gate & Per-Group Geometric Mean Aggregation for NeDO V2 bench.

Engineering Iron Law #3: REJECT single weighted sum!
  - Stage 1 (Hard Gates):
      * Tier 0 all 4 canaries green (SE(3) equivariance + momentum, zero equilibrium drift,
        mild IPC contact clean, impossible jam deterministic yield with 0 NaN & 0 tunneling)
      * All IPC scenes strictly 0 penetrations, 0 tunneling, 0 NaN
      * Mean displacement ratio within non-freeze envelope [0.55, 1.55] on dynamic scenes
  - Stage 2 (Per-Group Geometric Means):
      * Separate geometric means for each Tier 1 group (`spec_lock`, `nonlin_lowfreq`,
        `contact_filter`, `friction_time`) and Tier 2 (`manip`), never merged into one sum.
      * Always reports ratios relative to BOTH parent checkpoint (if provided) AND classical
        baselines (Block-Jacobi PCG & Damped Newton-CCD).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

from .manifest import TIER1_GROUPS
from .protocols import ProtocolAResult, ProtocolBResult

GM_FLOOR = 1e-6

HARD_GATE_THRESHOLDS: dict[str, float] = {
    "se3_lin_mom_drift_max": 0.03,       # m/s
    "se3_ang_mom_drift_max": 0.05,       # relative
    "se3_equiv_rms_max_mm": 2.0,         # mm between R^{-1} x(R x0) and x(x0)
    "eq_drift_max_mm": 1.0,              # mm max drift from exact static equilibrium x*
    "disp_ratio_min": 0.55,              # prevents freeze-cheating / Zeno lockup
    "disp_ratio_max": 1.55,              # prevents runaway overshoot
}


@dataclass
class GateViolation:
    scene_id: str
    rule: str
    value: float | str
    limit: float | str


@dataclass
class TwoStageReport:
    solver_name: str
    stage1_pass: bool
    tier0_pass: bool
    ipc_zero_pen_pass: bool
    non_freeze_pass: bool
    violations: list[GateViolation] = field(default_factory=list)
    group_gm_rel_energy_gap: dict[str, float] = field(default_factory=dict)
    group_gm_precond_grad_res: dict[str, float] = field(default_factory=dict)
    group_wall_ms_mean: dict[str, float] = field(default_factory=dict)
    ratios_vs_parent: dict[str, float] = field(default_factory=dict)
    ratios_vs_pcg: dict[str, float] = field(default_factory=dict)
    ratios_vs_newton: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _geomean(values: list[float], floor: float = GM_FLOOR) -> float:
    if not values:
        return float("nan")
    if any(not math.isfinite(v) for v in values):
        return float("inf")
    logs = [math.log(max(v, floor)) for v in values]
    return float(math.exp(sum(logs) / len(logs)))


def evaluate_two_stage_gates(
    solver_name: str,
    proto_a: dict[str, ProtocolAResult],
    proto_b: dict[str, ProtocolBResult],
    *,
    parent_groups: dict[str, float] | None = None,
    pcg_groups: dict[str, float] | None = None,
    newton_groups: dict[str, float] | None = None,
) -> TwoStageReport:
    """Apply Stage 1 Hard Gates followed by Stage 2 Per-Group Geometric Means."""
    violations: list[GateViolation] = []
    tier0_ok = True
    ipc_ok = True
    non_freeze_ok = True

    # 1. Global zero-NaN & IPC zero-penetration checks across Protocol A and Protocol B
    for sid, ra in proto_a.items():
        if ra.exploded:
            violations.append(GateViolation(sid, "proto_a_no_explosion", "exploded", "False"))
            if ra.tier == 0:
                tier0_ok = False
        if ra.dat_enabled and (ra.penetrations_total > 0 or ra.tunneling_total > 0):
            ipc_ok = False
            if ra.tier == 0:
                tier0_ok = False
            violations.append(
                GateViolation(sid, "proto_a_ipc_zero_pen", f"pen={ra.penetrations_total},tun={ra.tunneling_total}", "0")
            )

    for sid, rb in proto_b.items():
        if rb.exploded or rb.nan_frames > 0:
            violations.append(GateViolation(sid, "proto_b_no_nan", f"expl={rb.exploded},nan={rb.nan_frames}", "0"))
            if rb.tier == 0:
                tier0_ok = False
        if rb.dat_enabled:
            if rb.init_penetrations > 0 or rb.total_penetrations > 0 or rb.total_tunneling > 0:
                ipc_ok = False
                if rb.tier == 0:
                    tier0_ok = False
                violations.append(
                    GateViolation(
                        sid,
                        "proto_b_ipc_zero_pen",
                        f"init={rb.init_penetrations},pen={rb.total_penetrations},tun={rb.total_tunneling}",
                        "0",
                    )
                )

        # Tier 0 Canary-specific hard checks
        if sid == "canary_se3_free":
            if rb.lin_mom_drift_ms is None or rb.lin_mom_drift_ms > HARD_GATE_THRESHOLDS["se3_lin_mom_drift_max"]:
                tier0_ok = False
                violations.append(
                    GateViolation(sid, "se3_lin_mom_drift", str(rb.lin_mom_drift_ms), HARD_GATE_THRESHOLDS["se3_lin_mom_drift_max"])
                )
            if rb.ang_mom_drift_rel is None or rb.ang_mom_drift_rel > HARD_GATE_THRESHOLDS["se3_ang_mom_drift_max"]:
                tier0_ok = False
                violations.append(
                    GateViolation(sid, "se3_ang_mom_drift", str(rb.ang_mom_drift_rel), HARD_GATE_THRESHOLDS["se3_ang_mom_drift_max"])
                )
            if rb.se3_equiv_rms_mm is None or rb.se3_equiv_rms_mm > HARD_GATE_THRESHOLDS["se3_equiv_rms_max_mm"]:
                tier0_ok = False
                violations.append(
                    GateViolation(sid, "se3_equivariance_rms_mm", str(rb.se3_equiv_rms_mm), HARD_GATE_THRESHOLDS["se3_equiv_rms_max_mm"])
                )

        elif sid == "canary_equilibrium":
            drift = rb.macroscopic.get("eq_drift_max_mm", float("inf"))
            if drift > HARD_GATE_THRESHOLDS["eq_drift_max_mm"]:
                tier0_ok = False
                violations.append(GateViolation(sid, "eq_zero_drift_mm", drift, HARD_GATE_THRESHOLDS["eq_drift_max_mm"]))

        elif sid == "canary_impossible_jam":
            yielded = rb.macroscopic.get("jam_yield_detected", 0.0)
            if yielded < 0.5:
                tier0_ok = False
                violations.append(GateViolation(sid, "impossible_jam_deterministic_yield", yielded, 1.0))

        # Non-freeze displacement envelope on Tier 1 & Tier 2 dynamic scenes
        elif rb.tier in (1, 2):
            if rb.disp_ratio < HARD_GATE_THRESHOLDS["disp_ratio_min"] or rb.disp_ratio > HARD_GATE_THRESHOLDS["disp_ratio_max"]:
                non_freeze_ok = False
                violations.append(
                    GateViolation(
                        sid,
                        "non_freeze_disp_ratio",
                        round(rb.disp_ratio, 4),
                        f"[{HARD_GATE_THRESHOLDS['disp_ratio_min']}, {HARD_GATE_THRESHOLDS['disp_ratio_max']}]",
                    )
                )

    # 2. Stage 2: Per-Group Geometric Means (Tier 0 strictly excluded from aggregate scores!)
    groups_order = (*TIER1_GROUPS, "manip")
    gm_gap: dict[str, float] = {}
    gm_grad: dict[str, float] = {}
    grp_wall: dict[str, float] = {}

    for grp in groups_order:
        rows = [r for r in proto_a.values() if r.tier in (1, 2) and r.group == grp]
        if not rows:
            continue
        gm_gap[grp] = _geomean([r.rel_energy_gap_median for r in rows])
        gm_grad[grp] = _geomean([r.precond_grad_res_mean for r in rows])
        grp_wall[grp] = float(sum(r.step_wall_ms_mean for r in rows) / len(rows))

    # Relative ratios (< 1.0 means better/lower residual than reference; > 1.0 means regression)
    def _ratios(ref_map: dict[str, float] | None) -> dict[str, float]:
        if not ref_map:
            return {}
        out: dict[str, float] = {}
        for grp, val in gm_gap.items():
            ref_v = ref_map.get(grp)
            if ref_v is not None and math.isfinite(ref_v) and ref_v > 0.0:
                out[grp] = val / max(ref_v, GM_FLOOR)
        return out

    stage1_pass = bool(tier0_ok and ipc_ok and non_freeze_ok and len(violations) == 0)
    return TwoStageReport(
        solver_name=solver_name,
        stage1_pass=stage1_pass,
        tier0_pass=tier0_ok,
        ipc_zero_pen_pass=ipc_ok,
        non_freeze_pass=non_freeze_ok,
        violations=violations,
        group_gm_rel_energy_gap=gm_gap,
        group_gm_precond_grad_res=gm_grad,
        group_wall_ms_mean=grp_wall,
        ratios_vs_parent=_ratios(parent_groups),
        ratios_vs_pcg=_ratios(pcg_groups),
        ratios_vs_newton=_ratios(newton_groups),
    )
