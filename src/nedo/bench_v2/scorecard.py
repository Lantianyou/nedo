"""Dynamic Benchmark Ratchet Scorecard for NeDO V2 (`bench_v2`).

Provides an honest, apples-to-apples evaluation comparing:
  - **Original NeDO** (`checkpoints/2026-12-05.pt`) — primary learned baseline anchor
  - **NeDO V2** (candidate checkpoint)
  - **Block-Jacobi PCG** (`baseline_block_jacobi_pcg`) — classical first-order baseline
  - **Damped Newton-CCD** (`baseline_damped_newton_ccd`) — classical second-order baseline
against Float64 `DampedNewtonCCD` certified ground truth.

Tracks:
  - **Floor 1 (Locked 13-Scene Core)**: tightened target `K=15` ALL PASS & `K=8` Newton-gap.
  - **Extended Wave 1 (10 New Hard Scenes)**: 4 remaining Tier-1 probes + 4 flagship Tier-2
    manipulation scenes + 2 extreme stress/scale probes (1e8:1 nu=0.499 & 10.6k vertices).
  - **Per-scene & per-group metrics**: Newton-Parity Ratio (`gap_model / gap_newton`),
    Original-NeDO Gain (`gap_orig / gap_model`), `rot_err_max_deg`, zero-penetration/tunneling,
    non-freeze `disp_ratio`, wall-clock speedup, and `speedup_at_equal_accuracy`.
  - **Formal Promotion Rule**: deterministic criteria for promoting Wave 2 (remaining 4 Tier-2
    manipulation scenes + 300-frame Tier-3 Sealed Holdout + 76k 60Hz Tier-4 wall-clock suite).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

from .gates import GM_FLOOR, HARD_GATE_THRESHOLDS, _geomean
from .manifest import TIER1_GROUPS, UNIFIED_CORE_SCENE_IDS
from .scenes_tier1_extra import EXTENDED_STRESS_SCENE_IDS, TIER1_EXTRA_SCENE_IDS
from .scenes_tier2_manip import TIER2_MANIP_WAVE1_SCENE_IDS
from .scenes_tier2_wave2 import TIER2_MANIP_WAVE2_SCENE_IDS
from .scenes_tier3_holdout import TIER3_HOLDOUT_SCENE_IDS

EXTENDED_WAVE1_SCENE_IDS: tuple[str, ...] = (
    *TIER1_EXTRA_SCENE_IDS,
    *TIER2_MANIP_WAVE1_SCENE_IDS,
    *EXTENDED_STRESS_SCENE_IDS,
)

EXTENDED_WAVE2_SCENE_IDS: tuple[str, ...] = TIER2_MANIP_WAVE2_SCENE_IDS
HOLDOUT_SEALED_SCENE_IDS: tuple[str, ...] = TIER3_HOLDOUT_SCENE_IDS

EXTENDED_GROUPS: tuple[str, ...] = (*TIER1_GROUPS, "manip", "stress_scale")
SCORECARD_GROUPS: tuple[str, ...] = (*EXTENDED_GROUPS, "holdout")

ORIGINAL_NEDO_NAME = "original_nedo_2026_12_05"
ORIGINAL_NEDO_DEFAULT_CKPT = "checkpoints/2026-12-05.pt"

# Formal Promotion Thresholds for Wave 1 -> Wave 2 Ratchet
PROMOTION_THRESHOLDS: dict[str, float] = {
    "wave1_pass_rate_min": 0.90,         # >= 9/10 extended scenes pass Stage-1 hard gates
    "orig_nedo_gain_median_min": 5.0,    # >= 5x median energy-gap reduction vs Original NeDO
    "newton_parity_ratio_max": 2.0,      # <= 2.0x Newton gap on >= 3/4 active extended groups
    "newton_parity_groups_min": 3,
}


@dataclass(frozen=True)
class SceneScoreRow:
    scene_id: str
    tier: int
    group: str
    energy_contract: str
    dat_enabled: bool
    stage1_pass: bool
    violations: list[str]
    gap_model: float
    gap_orig_nedo: float | None
    gap_pcg: float | None
    gap_newton: float | None
    gain_vs_orig_nedo: float | None       # gap_orig / gap_model (>1.0 => NeDO V2 better)
    newton_parity_ratio: float | None     # gap_model / gap_newton (<=1.0 => matches/beats Newton)
    pcg_ratio: float | None               # gap_model / gap_pcg (<1.0 => beats PCG)
    penetrations: int
    tunneling: int
    disp_ratio: float
    rot_err_deg: float
    wall_ms_model: float
    wall_ms_pcg: float | None
    wall_ms_newton: float | None
    speedup_vs_pcg: float | None
    speedup_vs_newton: float | None
    speedup_eq_acc_vs_pcg: float | None   # t_eps(pcg) / t_eps(model) when both reach target_eps
    speedup_eq_acc_vs_newton: float | None


@dataclass
class PromotionVerdict:
    ready_for_wave2: bool
    floor1_k15_pass: bool | None
    wave1_pass_count: int
    wave1_total: int
    wave1_pass_rate: float
    median_gain_vs_orig_nedo: float | None
    groups_within_newton_parity: int
    reasons: list[str] = field(default_factory=list)
    next_wave_scenes: list[str] = field(default_factory=lambda: [
        "manip_cloth_fold_drag",
        "manip_thin_scoop",
        "manip_adversarial_poke",
        "manip_overconstrain_jam",
        "tier3_holdout_300f (6 scenes)",
        "tier4_realtime_76k_60hz",
    ])


@dataclass
class RatchetScorecard:
    candidate_name: str
    K: int
    scene_rows: list[SceneScoreRow]
    group_gm_model: dict[str, float]
    group_gm_orig_nedo: dict[str, float]
    group_gm_pcg: dict[str, float]
    group_gm_newton: dict[str, float]
    group_gain_vs_orig_nedo: dict[str, float]
    group_newton_parity: dict[str, float]
    promotion: PromotionVerdict

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _check_scene_stage1(pa: dict[str, Any], pb: dict[str, Any] | None) -> tuple[bool, list[str]]:
    viols: list[str] = []
    if pa.get("exploded", False):
        viols.append("proto_a_exploded")
    if pa.get("dat_enabled", False) and (pa.get("penetrations_total", 0) > 0 or pa.get("tunneling_total", 0) > 0):
        viols.append(f"proto_a_pen={pa.get('penetrations_total', 0)}/tun={pa.get('tunneling_total', 0)}")
    if pb is not None:
        if pb.get("exploded", False) or pb.get("nan_frames", 0) > 0:
            viols.append(f"proto_b_nan={pb.get('nan_frames', 0)}")
        if pb.get("dat_enabled", False):
            if (
                pb.get("init_penetrations", 0) > 0
                or pb.get("total_penetrations", 0) > 0
                or pb.get("total_tunneling", 0) > 0
            ):
                viols.append(
                    f"proto_b_pen={pb.get('total_penetrations', 0)}/tun={pb.get('total_tunneling', 0)}"
                )
        if pb.get("tier", 0) in (1, 2, 3):
            dr = float(pb.get("disp_ratio", 1.0))
            if (not math.isfinite(dr)) or dr < HARD_GATE_THRESHOLDS["disp_ratio_min"] or dr > HARD_GATE_THRESHOLDS["disp_ratio_max"]:
                viols.append(f"disp_ratio={dr:.3f}")
    return len(viols) == 0, viols


def _safe_ratio(num: float | None, den: float | None, *, floor: float = GM_FLOOR) -> float | None:
    if num is None or den is None:
        return None
    if not math.isfinite(num) or not math.isfinite(den):
        return float("inf") if (math.isinf(num) and math.isfinite(den)) else None
    return float(max(num, floor) / max(den, floor))


def _speedup_eq_acc(pa_ref: dict[str, Any] | None, pa_mod: dict[str, Any]) -> float | None:
    """Wall-clock speedup at equal accuracy using time_to_eps_ms (fallback: step_wall_ms if model <= ref gap)."""
    if pa_ref is None:
        return None
    t_mod = pa_mod.get("time_to_eps_ms_median")
    t_ref = pa_ref.get("time_to_eps_ms_median")
    if t_mod is not None and t_ref is not None and t_mod > 0.0 and t_ref > 0.0:
        return float(t_ref / t_mod)
    # If model reaches equal or lower energy gap than ref, direct wall-clock ratio is a conservative lower bound
    g_mod = float(pa_mod.get("rel_energy_gap_median", float("inf")))
    g_ref = float(pa_ref.get("rel_energy_gap_median", float("inf")))
    ms_mod = float(pa_mod.get("step_wall_ms_mean", 0.0))
    ms_ref = float(pa_ref.get("step_wall_ms_mean", 0.0))
    if math.isfinite(g_mod) and g_mod <= max(g_ref * 1.05, 1e-6) and ms_mod > 0.0 and ms_ref > 0.0:
        return float(ms_ref / ms_mod)
    return None


def build_ratchet_scorecard(
    summary: dict[str, Any],
    *,
    candidate_name: str,
    K: int,
    orig_nedo_name: str = ORIGINAL_NEDO_NAME,
    pcg_name: str = "baseline_block_jacobi_pcg",
    newton_name: str = "baseline_damped_newton_ccd",
    baselines_summary: dict[str, Any] | None = None,
    floor1_k15_pass: bool | None = None,
) -> RatchetScorecard:
    """Build a structured RatchetScorecard for `candidate_name` at iteration budget `K`."""
    k_key = str(K)
    kb = summary["by_k"][k_key]
    pa_all = kb["protocol_a"]
    pb_all = kb.get("protocol_b", {})

    def _get_solver_maps(sname: str) -> tuple[dict[str, Any], dict[str, Any]]:
        if sname in pa_all:
            return pa_all[sname], pb_all.get(sname, {})
        if baselines_summary is not None:
            bkb = baselines_summary.get("by_k", {}).get(k_key, {})
            if sname in bkb.get("protocol_a", {}):
                return bkb["protocol_a"][sname], bkb.get("protocol_b", {}).get(sname, {})
        return {}, {}

    pa_mod, pb_mod = _get_solver_maps(candidate_name)
    pa_orig, _ = _get_solver_maps(orig_nedo_name)
    pa_pcg, _ = _get_solver_maps(pcg_name)
    pa_new, _ = _get_solver_maps(newton_name)

    rows: list[SceneScoreRow] = []
    for sid in summary["scene_ids"]:
        if sid not in pa_mod:
            continue
        rm = pa_mod[sid]
        bm = pb_mod.get(sid)
        ro = pa_orig.get(sid)
        rp = pa_pcg.get(sid)
        rn = pa_new.get(sid)

        ok, viols = _check_scene_stage1(rm, bm)
        g_mod = float(rm["rel_energy_gap_median"])
        g_orig = float(ro["rel_energy_gap_median"]) if ro is not None else None
        g_pcg = float(rp["rel_energy_gap_median"]) if rp is not None else None
        g_new = float(rn["rel_energy_gap_median"]) if rn is not None else None

        ms_mod = float(rm["step_wall_ms_mean"])
        ms_pcg = float(rp["step_wall_ms_mean"]) if rp is not None else None
        ms_new = float(rn["step_wall_ms_mean"]) if rn is not None else None

        # Rotation error: check ABD rot err or soft-grasp Kabsch rot err if present
        rot_err = 0.0
        if bm is not None:
            rot_err = float(bm.get("body_rot_err_max_deg", 0.0))
            macro = bm.get("macroscopic") or {}
            if "rot_err_vs_ref_deg" in macro:
                rot_err = max(rot_err, float(macro["rot_err_vs_ref_deg"]))

        rows.append(
            SceneScoreRow(
                scene_id=sid,
                tier=int(rm["tier"]),
                group=str(rm["group"]),
                energy_contract=str(rm["energy_contract"]),
                dat_enabled=bool(rm["dat_enabled"]),
                stage1_pass=ok,
                violations=viols,
                gap_model=g_mod,
                gap_orig_nedo=g_orig,
                gap_pcg=g_pcg,
                gap_newton=g_new,
                gain_vs_orig_nedo=_safe_ratio(g_orig, g_mod),
                newton_parity_ratio=_safe_ratio(g_mod, g_new),
                pcg_ratio=_safe_ratio(g_mod, g_pcg),
                penetrations=int(bm["total_penetrations"]) if bm is not None else int(rm["penetrations_total"]),
                tunneling=int(bm["total_tunneling"]) if bm is not None else int(rm["tunneling_total"]),
                disp_ratio=float(bm["disp_ratio"]) if bm is not None else 1.0,
                rot_err_deg=rot_err,
                wall_ms_model=ms_mod,
                wall_ms_pcg=ms_pcg,
                wall_ms_newton=ms_new,
                speedup_vs_pcg=(ms_pcg / ms_mod) if (ms_pcg is not None and ms_mod > 0.0) else None,
                speedup_vs_newton=(ms_new / ms_mod) if (ms_new is not None and ms_mod > 0.0) else None,
                speedup_eq_acc_vs_pcg=_speedup_eq_acc(rp, rm),
                speedup_eq_acc_vs_newton=_speedup_eq_acc(rn, rm),
            )
        )

    # Per-group geometric means (Tier 0 strictly excluded)
    gm_mod: dict[str, float] = {}
    gm_orig: dict[str, float] = {}
    gm_pcg: dict[str, float] = {}
    gm_new: dict[str, float] = {}
    gain_orig: dict[str, float] = {}
    parity_new: dict[str, float] = {}

    for grp in SCORECARD_GROUPS:
        g_rows = [r for r in rows if r.tier in (1, 2, 3) and r.group == grp]
        if not g_rows:
            continue
        gm_mod[grp] = _geomean([r.gap_model for r in g_rows])
        orig_vals = [r.gap_orig_nedo for r in g_rows if r.gap_orig_nedo is not None]
        if len(orig_vals) == len(g_rows):
            gm_orig[grp] = _geomean(orig_vals)
            ratio = _safe_ratio(gm_orig[grp], gm_mod[grp])
            if ratio is not None:
                gain_orig[grp] = ratio
        pcg_vals = [r.gap_pcg for r in g_rows if r.gap_pcg is not None]
        if len(pcg_vals) == len(g_rows):
            gm_pcg[grp] = _geomean(pcg_vals)
        new_vals = [r.gap_newton for r in g_rows if r.gap_newton is not None]
        if len(new_vals) == len(g_rows):
            gm_new[grp] = _geomean(new_vals)
            pr = _safe_ratio(gm_mod[grp], gm_new[grp])
            if pr is not None:
                parity_new[grp] = pr

    # Evaluate formal Wave 1 -> Wave 2 Promotion Rule
    w1_rows = [r for r in rows if r.scene_id in EXTENDED_WAVE1_SCENE_IDS]
    w1_pass = sum(1 for r in w1_rows if r.stage1_pass)
    w1_tot = len(w1_rows)
    w1_rate = float(w1_pass / w1_tot) if w1_tot > 0 else 0.0

    gains = sorted(g for g in gain_orig.values() if math.isfinite(g))
    med_gain = gains[len(gains) // 2] if gains else None
    parity_ok_cnt = sum(1 for v in parity_new.values() if math.isfinite(v) and v <= PROMOTION_THRESHOLDS["newton_parity_ratio_max"])

    reasons: list[str] = []
    if floor1_k15_pass is False:
        reasons.append("Floor 1 (13 core scenes) has not yet reached K=15 ALL PASS")
    if w1_tot < len(EXTENDED_WAVE1_SCENE_IDS):
        reasons.append(f"Only {w1_tot}/{len(EXTENDED_WAVE1_SCENE_IDS)} Wave-1 extended scenes evaluated")
    if w1_rate < PROMOTION_THRESHOLDS["wave1_pass_rate_min"]:
        reasons.append(
            f"Wave-1 pass rate {w1_pass}/{w1_tot} ({100.0 * w1_rate:.0f}%) < {100.0 * PROMOTION_THRESHOLDS['wave1_pass_rate_min']:.0f}%"
        )
    if med_gain is not None and med_gain < PROMOTION_THRESHOLDS["orig_nedo_gain_median_min"]:
        reasons.append(f"Median gain vs Original NeDO {med_gain:.2f}x < {PROMOTION_THRESHOLDS['orig_nedo_gain_median_min']:.1f}x")
    if parity_new and parity_ok_cnt < int(PROMOTION_THRESHOLDS["newton_parity_groups_min"]):
        reasons.append(
            f"Only {parity_ok_cnt}/{len(parity_new)} extended groups within {PROMOTION_THRESHOLDS['newton_parity_ratio_max']:.1f}x Newton parity"
        )

    ready = (len(reasons) == 0) and (floor1_k15_pass is not False) and (w1_tot == len(EXTENDED_WAVE1_SCENE_IDS))
    promo = PromotionVerdict(
        ready_for_wave2=ready,
        floor1_k15_pass=floor1_k15_pass,
        wave1_pass_count=w1_pass,
        wave1_total=w1_tot,
        wave1_pass_rate=w1_rate,
        median_gain_vs_orig_nedo=med_gain,
        groups_within_newton_parity=parity_ok_cnt,
        reasons=reasons,
    )
    return RatchetScorecard(
        candidate_name=candidate_name,
        K=K,
        scene_rows=rows,
        group_gm_model=gm_mod,
        group_gm_orig_nedo=gm_orig,
        group_gm_pcg=gm_pcg,
        group_gm_newton=gm_new,
        group_gain_vs_orig_nedo=gain_orig,
        group_newton_parity=parity_new,
        promotion=promo,
    )


def render_scorecard_markdown(sc: RatchetScorecard) -> str:
    """Render an honest apples-to-apples Markdown scorecard: Original NeDO vs NeDO V2 vs Classical."""
    lines: list[str] = [
        f"# NeDO V2 Benchmark Scorecard (`bench_v2` Extended, `K={sc.K}`)",
        "",
        f"- **Candidate**: `{sc.candidate_name}` | **Primary Anchor**: `{ORIGINAL_NEDO_NAME}` (`{ORIGINAL_NEDO_DEFAULT_CKPT}`)",
        f"- **Wave-1 Pass Rate**: **{sc.promotion.wave1_pass_count}/{sc.promotion.wave1_total}** "
        f"({100.0 * sc.promotion.wave1_pass_rate:.1f}%) | "
        f"**Wave-2 Promotion Ready**: **{'YES' if sc.promotion.ready_for_wave2 else 'NO'}**",
        "",
    ]
    if sc.promotion.reasons:
        lines.append("**Open Gaps Blocking Wave-2 Promotion:**")
        for r in sc.promotion.reasons:
            lines.append(f"- {r}")
        lines.append("")

    def _fexp(v: float | None) -> str:
        if v is None:
            return "—"
        if not math.isfinite(v):
            return "EXPL"
        return f"{v:.2e}"

    def _fx(v: float | None) -> str:
        if v is None:
            return "—"
        if not math.isfinite(v):
            return "inf"
        return f"{v:.2f}x"

    lines.append("## 1. Per-Group Geometric Mean Comparison (Original NeDO vs NeDO V2 vs PCG vs Newton)")
    lines.append("| Group | Orig NeDO | NeDO V2 | PCG | Newton | V2 Gain vs Orig | V2 / Newton |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for grp in SCORECARD_GROUPS:
        if grp not in sc.group_gm_model:
            continue
        lines.append(
            f"| `{grp}` | {_fexp(sc.group_gm_orig_nedo.get(grp))} | {_fexp(sc.group_gm_model.get(grp))} | "
            f"{_fexp(sc.group_gm_pcg.get(grp))} | {_fexp(sc.group_gm_newton.get(grp))} | "
            f"{_fx(sc.group_gain_vs_orig_nedo.get(grp))} | {_fx(sc.group_newton_parity.get(grp))} |"
        )
    lines.append("")

    lines.append("## 2. Per-Scene Breakdown (Accuracy, Safety, Wall-Clock & Speedup)")
    lines.append(
        "| Scene | Group | Gate | Orig NeDO gap | NeDO V2 gap | PCG gap | Newton gap | "
        "V2/Newton | `pen/tun` | `disp` | `rot°` | ms (V2 / PCG / Newt) | EqAcc Spdup (PCG / Newt) |"
    )
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|---|")
    for r in sc.scene_rows:
        gate = "**PASS**" if r.stage1_pass else f"**FAIL** ({','.join(r.violations[:2])})"
        ms_str = f"{r.wall_ms_model:.1f} / " + (f"{r.wall_ms_pcg:.1f}" if r.wall_ms_pcg is not None else "—") + " / " + (
            f"{r.wall_ms_newton:.1f}" if r.wall_ms_newton is not None else "—"
        )
        eq_str = f"{_fx(r.speedup_eq_acc_vs_pcg)} / {_fx(r.speedup_eq_acc_vs_newton)}"
        lines.append(
            f"| `{r.scene_id}` | `{r.group}` | {gate} | {_fexp(r.gap_orig_nedo)} | {_fexp(r.gap_model)} | "
            f"{_fexp(r.gap_pcg)} | {_fexp(r.gap_newton)} | {_fx(r.newton_parity_ratio)} | "
            f"{r.penetrations}/{r.tunneling} | {r.disp_ratio:.2f} | {r.rot_err_deg:.1f} | {ms_str} | {eq_str} |"
        )
    lines.append("")
    return "\n".join(lines)


__all__ = [
    "EXTENDED_GROUPS",
    "EXTENDED_WAVE1_SCENE_IDS",
    "EXTENDED_WAVE2_SCENE_IDS",
    "HOLDOUT_SEALED_SCENE_IDS",
    "ORIGINAL_NEDO_DEFAULT_CKPT",
    "ORIGINAL_NEDO_NAME",
    "PROMOTION_THRESHOLDS",
    "SCORECARD_GROUPS",
    "UNIFIED_CORE_SCENE_IDS",
    "PromotionVerdict",
    "RatchetScorecard",
    "SceneScoreRow",
    "build_ratchet_scorecard",
    "render_scorecard_markdown",
]
