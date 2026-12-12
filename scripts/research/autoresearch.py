#!/usr/bin/env python3
"""NeDO Autoresearch — Autonomous Multi-Lane Cluster Research Engine.

Runs a Karpathy-style closed-loop research ratchet across NeDO's 3-node, 23-GPU
cluster while staying strictly orthogonal to active solver/fused work:
  - Dual-tier mutation engine:
      * Tier 1: Validated ``GeneralistConfig`` curriculum/loss/warm-start recipes
        (Seed Wave -> Evolutionary Champion Hill-Climbing + Optuna TPE + external
        LLM proposal inbox).
      * Tier 2: Isolated worktree code mutations scoped strictly to
        ``src/nedo/train/multiphysics/**`` and non-fused ``src/nedo/nn/*.py``
        (hard-forbids ``src/nedo/nn/fused/**``, ``src/nedo/eval/**``, and
        ``src/nedo/bench_v2/**``).
  - Decoupled Train/Eval pipeline:
      * Claims free 4-GPU DDP lanes atomically via ``submit.py`` (preferred lanes
        first, optional overflow lane when idle, never stealing busy/locked GPUs).
      * Waits event-driven via remote kernel ``tail --pid=$PID -f /dev/null``
        (zero GPU polling).
      * Hands completed checkpoints to an async Eval & Ratchet worker on the
        eval pool so DDP lanes immediately start the next training run.
  - Quantitative Keep/Discard ratchet (NEDO_HOI_SPEC §5.2 Tiered Pareto Gate):
      * Enforces Core 13 K=15/K=30 hard zero-regression gate (13/13 PASS, 0 violations).
      * Optimizes Extended 10 Newton-Parity distance toward Wave-2 promotion
        (>=3/4 active groups <= 2.0x Newton).
      * Enforces tiered Pareto anti-seesaw guardrails on Extended 10 K=30 groups:
          - Green-zone groups (incumbent <= 2.0x): pass if <= 1.5x, or <= 2.0x
            with <= 15% regression vs historical best.
          - Unmet gap groups (incumbent > 2.0x): forbid > 10% regression
            (> 1.10x) vs incumbent; violating candidates are demoted to SCOUT.
      * Promotes a new champion only beyond the calibrated +-5.23% noise floor
        (or on a strict violation/Wave-2 group milestone) with zero Pareto breaches.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import math
import os
import random
import re
import shlex
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal

import optuna
import yaml
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from pydantic import BaseModel, ConfigDict, Field

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_RESEARCH = Path(__file__).resolve().parent
SCRIPTS_CLUSTER = REPO_ROOT / "scripts" / "cluster"
for _p in (str(SRC_DIR), str(SCRIPTS_RESEARCH), str(SCRIPTS_CLUSTER)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import autoresearch_worktree as ar_wt  # noqa: E402

from nedo.train.multiphysics.config import (  # noqa: E402
    DEFAULT_WEIGHT_SPEC,
    GeneralistConfig,
    _parse_kv_float,
)

SUBMIT_SCRIPT = SCRIPTS_CLUSTER / "submit.py"
LOG_EXP_SCRIPT = SCRIPTS_RESEARCH / "log_exp.py"
BOARD_SCRIPT = SCRIPTS_CLUSTER / "board.py"
PREFLIGHT_SCRIPT = SCRIPTS_CLUSTER / "preflight.py"
DEFAULT_SSH_HOST = "gpu-130"
NOISE_FLOOR_PCT = 5.23
ACTIVE_EXT_GROUPS: tuple[str, ...] = ("nonlin_lowfreq", "contact_filter", "friction_time", "manip")
PARETO_GREEN_ZONE_THRESHOLD = 2.0
PARETO_GREEN_SAFE_CEILING = 1.5
PARETO_GREEN_MAX_REGRESSION_RATIO = 1.15
PARETO_GAP_MAX_REGRESSION_RATIO = 1.10

# ---------------------------------------------------------------------------
# Strict Pydantic Specifications & State Schemas
# ---------------------------------------------------------------------------


class FloatParamSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["float"] = "float"
    low: float
    high: float
    log: bool = False
    step: float | None = None


class IntParamSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["int"] = "int"
    low: int
    high: int
    step: int = 1
    log: bool = False


class CategoricalParamSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["categorical"] = "categorical"
    choices: list[str | int | float | bool] = Field(min_length=1)


type ParamSpec = Annotated[
    FloatParamSpec | IntParamSpec | CategoricalParamSpec,
    Field(discriminator="type"),
]


class SeedProposal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    hypothesis: str = Field(min_length=1)
    tier: Literal["config", "code"] = "config"
    overrides: dict[str, Any] = Field(default_factory=dict)
    patch_file: str | None = None
    init_weights: str | None = None


class Tier2CodeSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    allowed_paths: list[str] = Field(default_factory=lambda: list(ar_wt.DEFAULT_ALLOWED_PATTERNS))
    forbidden_paths: list[str] = Field(default_factory=lambda: list(ar_wt.HARD_FORBIDDEN_PATTERNS))


class AutoresearchCampaignSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    campaign_name: str = Field(min_length=1)
    program_md: str = ""
    init_weights: str = Field(min_length=1)
    anchor_core_summary: str = ""
    anchor_ext_summary: str = ""
    preferred_lanes: list[str] = Field(default_factory=lambda: ["lane1", "lane2", "lane3"])
    overflow_lanes: list[str] = Field(default_factory=lambda: ["lane0"])
    allow_overflow: bool = True
    eval_profiles: list[Literal["standard", "extended"]] = Field(default_factory=lambda: ["standard", "extended"])
    noise_floor_pct: float = Field(default=NOISE_FLOOR_PCT, ge=0.0)
    warm_start_from_champion: bool = True
    seed: int = 42
    max_trials: int = Field(default=24, ge=1)
    wave_size: int = Field(default=4, ge=1)
    base_config: dict[str, Any] = Field(default_factory=dict)
    seed_proposals: list[SeedProposal] = Field(default_factory=list)
    search_space: dict[str, ParamSpec] = Field(min_length=1)
    tier2_code: Tier2CodeSpec = Field(default_factory=Tier2CodeSpec)


class ScoreBreakdown(BaseModel):
    model_config = ConfigDict(extra="forbid")

    core13_pass_k15: bool = False
    core13_pass_k30: bool = False
    core13_violations: int = 99
    core13_gm_k15: float = 1e6
    core13_gm_k30: float = 1e6
    ext10_pass_k15: bool = False
    ext10_pass_k30: bool = False
    ext10_violations_k15: int = 99
    ext10_violations_k30: int = 99
    ext10_gm_k15: float = 1e6
    ext10_gm_k30: float = 1e6
    ext10_newton_ratios_k15: dict[str, float] = Field(default_factory=dict)
    ext10_newton_ratios_k30: dict[str, float] = Field(default_factory=dict)
    ext10_newton_parity_gm_k15: float = 1e6
    ext10_newton_parity_gm_k30: float = 1e6
    n_groups_le_2x_newton_k15: int = 0
    n_groups_le_2x_newton_k30: int = 0
    wave2_eligible: bool = False
    composite_score: float = 1e6


class TrialRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trial_id: str
    trial_num: int
    campaign: str
    tier: Literal["config", "code"] = "config"
    source: str = "seed"
    hypothesis: str
    lane: str
    n_gpus: int = 4
    sha: str = "unknown"
    commit_sha: str = ""
    branch: str | None = None
    parent_ckpt: str = ""
    ckpt_path: str = ""
    core_summary_path: str = ""
    ext_summary_path: str = ""
    config_overrides: dict[str, Any] = Field(default_factory=dict)
    status: Literal["running", "evaluating", "completed", "failed"] = "running"
    decision: Literal["KEEP", "SCOUT", "DISCARD", "ERROR", "PENDING"] = "PENDING"
    decision_reason: str = ""
    improvement_pct: float | None = None
    score: ScoreBreakdown | None = None
    submitted_at: float = 0.0
    train_start_at: float = 0.0
    train_end_at: float = 0.0
    eval_start_at: float = 0.0
    eval_end_at: float = 0.0
    train_s: float = 0.0
    eval_s: float = 0.0
    error: str = ""


class ChampionRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trial_id: str
    ckpt_path: str
    sha: str
    core_summary_path: str = ""
    ext_summary_path: str = ""
    config_overrides: dict[str, Any] = Field(default_factory=dict)
    score: ScoreBreakdown
    promoted_at: str


class CampaignState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    campaign_name: str
    spec_path: str
    created_at: str
    updated_at: str
    anchor_sha: str
    latest_main_sha: str = ""
    main_drift_detected: bool = False
    board_parent_task: str | None = None
    anchor: ChampionRecord
    champion: ChampionRecord
    next_trial_num: int = 0
    seed_cursor: int = 0
    trials: list[TrialRecord] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Pure Scoring & Keep/Discard Ratchet
# ---------------------------------------------------------------------------


def _geo_mean(vals: list[float], floor: float = 1e-9) -> float:
    finite = [max(float(v), floor) for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))]
    if not finite:
        return 1e6
    return math.exp(sum(math.log(v) for v in finite) / len(finite))


def _extract_k_report(payload: dict[str, Any] | None, k: str) -> dict[str, Any] | None:
    if not isinstance(payload, dict):
        return None
    by_k = payload.get("by_k")
    if not isinstance(by_k, dict):
        return None
    kb = by_k.get(k)
    if not isinstance(kb, dict):
        return None
    reports = kb.get("reports")
    if not isinstance(reports, dict) or not reports:
        return None
    run_name = str(payload.get("name", ""))
    if run_name in reports and isinstance(reports[run_name], dict):
        return reports[run_name]
    for rep in reports.values():
        if isinstance(rep, dict):
            return rep
    return None


def _count_violations(rep: dict[str, Any] | None) -> int:
    if rep is None:
        return 99
    viols = rep.get("violations")
    if isinstance(viols, list):
        return len(viols)
    return 0 if rep.get("stage1_pass") else 1


def _extract_group_floats(rep: dict[str, Any] | None, field: str, groups: tuple[str, ...] | None = None) -> dict[str, float]:
    if rep is None:
        return {}
    raw = rep.get(field)
    if not isinstance(raw, dict):
        return {}
    out: dict[str, float] = {}
    for k, v in raw.items():
        if groups is not None and k not in groups:
            continue
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
            out[str(k)] = float(v)
    return out


def score_bench_summaries(
    core_payload: dict[str, Any] | None,
    ext_payload: dict[str, Any] | None,
) -> ScoreBreakdown:
    """Compute canonical Wave-1 Newton-Parity + Core-13 guard score from locked bench_v2 summaries."""
    c15 = _extract_k_report(core_payload, "15")
    c30 = _extract_k_report(core_payload, "30")
    e15 = _extract_k_report(ext_payload, "15")
    e30 = _extract_k_report(ext_payload, "30")

    core13_pass_k15 = bool(c15 and c15.get("stage1_pass") is True)
    core13_pass_k30 = bool(c30 and c30.get("stage1_pass") is True)
    core13_violations = _count_violations(c15) + _count_violations(c30)
    core13_gm_k15 = _geo_mean(list(_extract_group_floats(c15, "group_gm_rel_energy_gap").values()), floor=1e-9)
    core13_gm_k30 = _geo_mean(list(_extract_group_floats(c30, "group_gm_rel_energy_gap").values()), floor=1e-9)

    ext10_pass_k15 = bool(e15 and e15.get("stage1_pass") is True)
    ext10_pass_k30 = bool(e30 and e30.get("stage1_pass") is True)
    ext10_violations_k15 = _count_violations(e15)
    ext10_violations_k30 = _count_violations(e30)
    ext10_gm_k15 = _geo_mean(list(_extract_group_floats(e15, "group_gm_rel_energy_gap").values()), floor=1e-9)
    ext10_gm_k30 = _geo_mean(list(_extract_group_floats(e30, "group_gm_rel_energy_gap").values()), floor=1e-9)

    np15 = _extract_group_floats(e15, "ratios_vs_newton", ACTIVE_EXT_GROUPS)
    np30 = _extract_group_floats(e30, "ratios_vs_newton", ACTIVE_EXT_GROUPS)
    np_gm_k15 = _geo_mean(list(np15.values()), floor=0.1) if np15 else 1e6
    np_gm_k30 = _geo_mean(list(np30.values()), floor=0.1) if np30 else 1e6

    n_le_2x_k15 = sum(1 for v in np15.values() if v <= 2.0)
    n_le_2x_k30 = sum(1 for v in np30.values() if v <= 2.0)
    wave2_eligible = bool(core13_pass_k15 and core13_pass_k30 and ext10_violations_k30 <= 1 and n_le_2x_k30 >= 3)

    # Lower is strictly better: 60% Ext10 K=30 Newton-parity GM + 30% Ext10 K=15 Newton-parity GM
    # + 10% normalized Core13 K=15 energy-gap GM.
    c15_norm = max(core13_gm_k15 / 1e-4, 1e-3)
    composite = math.exp(
        0.60 * math.log(max(np_gm_k30, 1e-3))
        + 0.30 * math.log(max(np_gm_k15, 1e-3))
        + 0.10 * math.log(c15_norm)
    )
    if not math.isfinite(composite):
        composite = 1e6

    return ScoreBreakdown(
        core13_pass_k15=core13_pass_k15,
        core13_pass_k30=core13_pass_k30,
        core13_violations=core13_violations,
        core13_gm_k15=round(core13_gm_k15, 9),
        core13_gm_k30=round(core13_gm_k30, 9),
        ext10_pass_k15=ext10_pass_k15,
        ext10_pass_k30=ext10_pass_k30,
        ext10_violations_k15=ext10_violations_k15,
        ext10_violations_k30=ext10_violations_k30,
        ext10_gm_k15=round(ext10_gm_k15, 9),
        ext10_gm_k30=round(ext10_gm_k30, 9),
        ext10_newton_ratios_k15={k: round(v, 4) for k, v in np15.items()},
        ext10_newton_ratios_k30={k: round(v, 4) for k, v in np30.items()},
        ext10_newton_parity_gm_k15=round(np_gm_k15, 6),
        ext10_newton_parity_gm_k30=round(np_gm_k30, 6),
        n_groups_le_2x_newton_k15=n_le_2x_k15,
        n_groups_le_2x_newton_k30=n_le_2x_k30,
        wave2_eligible=wave2_eligible,
        composite_score=round(composite, 6),
    )


def compute_best_champion_group_ratios(state: CampaignState) -> dict[str, float]:
    """Return the historical best (lowest) K=30 Newton-parity ratio per group across anchor and KEEP champions."""
    best: dict[str, float] = {}
    scores = [state.anchor.score, state.champion.score]
    scores.extend(t.score for t in state.trials if t.decision == "KEEP" and t.score is not None)
    for sc in scores:
        for group, val in sc.ext10_newton_ratios_k30.items():
            if (
                isinstance(val, (int, float))
                and not isinstance(val, bool)
                and math.isfinite(float(val))
                and float(val) > 0.0
            ):
                fv = float(val)
                if group not in best or fv < best[group]:
                    best[group] = fv
    return best


def check_tiered_pareto_guard(
    candidate: ScoreBreakdown,
    incumbent: ScoreBreakdown,
    *,
    best_group_ratios: dict[str, float] | None = None,
    green_zone_threshold: float = PARETO_GREEN_ZONE_THRESHOLD,
    green_safe_ceiling: float = PARETO_GREEN_SAFE_CEILING,
    green_max_regression_ratio: float = PARETO_GREEN_MAX_REGRESSION_RATIO,
    gap_max_regression_ratio: float = PARETO_GAP_MAX_REGRESSION_RATIO,
) -> list[str]:
    """Enforce NEDO_HOI_SPEC §5.2 tiered Pareto anti-seesaw guardrails on Extended 10 K=30 groups.

    - Green-zone groups (incumbent <= 2.0x Newton): pass if candidate <= 1.5x,
      OR (candidate <= 2.0x and regression vs historical best <= 15%).
    - Unmet gap groups (incumbent > 2.0x Newton): strictly forbid > 10%
      regression relative to incumbent (candidate / incumbent > 1.10x).
    """
    inc_ratios = incumbent.ext10_newton_ratios_k30
    cand_ratios = candidate.ext10_newton_ratios_k30
    if not inc_ratios:
        return []

    eps = 1e-9
    violations: list[str] = []
    ordered_groups = [g for g in ACTIVE_EXT_GROUPS if g in inc_ratios]
    for g in sorted(inc_ratios):
        if g not in ordered_groups:
            ordered_groups.append(g)

    for group in ordered_groups:
        inc_val = float(inc_ratios[group])
        if not (math.isfinite(inc_val) and inc_val > 0.0):
            continue
        raw_cand = cand_ratios.get(group)
        if (
            raw_cand is None
            or not isinstance(raw_cand, (int, float))
            or isinstance(raw_cand, bool)
            or not math.isfinite(float(raw_cand))
        ):
            violations.append(f"{group}:missing(inc={inc_val:.2f}x)")
            continue
        cand_val = float(raw_cand)

        if inc_val <= green_zone_threshold + eps:
            # Already-passing green-zone group (<= 2.0x Newton).
            if cand_val <= green_safe_ceiling + eps:
                continue
            ref_best = inc_val
            if best_group_ratios and group in best_group_ratios:
                hb = float(best_group_ratios[group])
                if math.isfinite(hb) and hb > 0.0:
                    ref_best = min(ref_best, hb)
            ratio_vs_best = cand_val / ref_best
            if cand_val <= green_zone_threshold + eps and ratio_vs_best <= green_max_regression_ratio + eps:
                continue
            pct = 100.0 * (ratio_vs_best - 1.0)
            if cand_val > green_zone_threshold + eps:
                violations.append(f"{group}:green_exit({inc_val:.2f}x->{cand_val:.2f}x>{green_zone_threshold:.1f}x)")
            else:
                violations.append(f"{group}:green_reg({ref_best:.2f}x->{cand_val:.2f}x,{pct:+.1f}%)")
        else:
            # Unmet gap group (> 2.0x Newton): forbid > 10% regression vs incumbent.
            ratio = cand_val / inc_val
            if ratio > gap_max_regression_ratio + eps:
                pct = 100.0 * (ratio - 1.0)
                violations.append(f"{group}:{inc_val:.2f}x->{cand_val:.2f}x({pct:+.1f}%)")
    return violations


def decide_ratchet(
    candidate: ScoreBreakdown,
    incumbent: ScoreBreakdown,
    *,
    noise_floor_pct: float = NOISE_FLOOR_PCT,
    best_group_ratios: dict[str, float] | None = None,
    green_zone_threshold: float = PARETO_GREEN_ZONE_THRESHOLD,
    green_safe_ceiling: float = PARETO_GREEN_SAFE_CEILING,
    green_max_regression_ratio: float = PARETO_GREEN_MAX_REGRESSION_RATIO,
    gap_max_regression_ratio: float = PARETO_GAP_MAX_REGRESSION_RATIO,
) -> tuple[Literal["KEEP", "SCOUT", "DISCARD"], str, float]:
    """Compare candidate against incumbent with Stage-1 redlines, tiered Pareto guard, and +-5.23% noise floor."""
    if not (candidate.core13_pass_k15 and candidate.core13_pass_k30 and candidate.core13_violations == 0):
        return (
            "DISCARD",
            f"core13_guard_regression(k15={candidate.core13_pass_k15},k30={candidate.core13_pass_k30},viol={candidate.core13_violations})",
            -100.0,
        )
    if candidate.ext10_violations_k30 > incumbent.ext10_violations_k30:
        return (
            "DISCARD",
            f"ext10_k30_violation_regression({candidate.ext10_violations_k30}>{incumbent.ext10_violations_k30})",
            -100.0,
        )
    if candidate.ext10_violations_k15 > incumbent.ext10_violations_k15:
        return (
            "DISCARD",
            f"ext10_k15_violation_regression({candidate.ext10_violations_k15}>{incumbent.ext10_violations_k15})",
            -100.0,
        )

    denom = max(incumbent.composite_score, 1e-9)
    improvement_pct = 100.0 * (incumbent.composite_score - candidate.composite_score) / denom

    would_keep_viol = (
        candidate.ext10_violations_k30 < incumbent.ext10_violations_k30
        and improvement_pct >= -noise_floor_pct
    )
    would_keep_wave2 = (
        candidate.n_groups_le_2x_newton_k30 > incumbent.n_groups_le_2x_newton_k30
        and improvement_pct >= -noise_floor_pct
    )
    would_keep_comp = improvement_pct > noise_floor_pct

    pareto_violations = check_tiered_pareto_guard(
        candidate,
        incumbent,
        best_group_ratios=best_group_ratios,
        green_zone_threshold=green_zone_threshold,
        green_safe_ceiling=green_safe_ceiling,
        green_max_regression_ratio=green_max_regression_ratio,
        gap_max_regression_ratio=gap_max_regression_ratio,
    )
    if pareto_violations and (would_keep_viol or would_keep_wave2 or would_keep_comp or improvement_pct > 0.0):
        return (
            "SCOUT",
            f"pareto_seesaw_blocked(delta={improvement_pct:+.2f}%,groups={','.join(pareto_violations)})",
            round(improvement_pct, 3),
        )

    # Structural milestone win: strictly fewer Extended 10 violations or more Wave-2 <=2x Newton groups
    # without degrading composite score beyond the noise floor (and passing tiered Pareto guard).
    if would_keep_viol:
        return (
            "KEEP",
            f"ext10_k30_violations_reduced({incumbent.ext10_violations_k30}->{candidate.ext10_violations_k30},delta={improvement_pct:+.2f}%)",
            round(improvement_pct, 3),
        )
    if would_keep_wave2:
        return (
            "KEEP",
            f"wave2_newton_groups_increased({incumbent.n_groups_le_2x_newton_k30}->{candidate.n_groups_le_2x_newton_k30},delta={improvement_pct:+.2f}%)",
            round(improvement_pct, 3),
        )

    if would_keep_comp:
        return (
            "KEEP",
            f"composite_improved_beyond_noise({improvement_pct:+.2f}%>{noise_floor_pct:.2f}%)",
            round(improvement_pct, 3),
        )
    if improvement_pct > 0.0:
        return (
            "SCOUT",
            f"within_noise_floor({improvement_pct:+.2f}%<={noise_floor_pct:.2f}%)",
            round(improvement_pct, 3),
        )
    return (
        "DISCARD",
        f"no_improvement({improvement_pct:+.2f}%)",
        round(improvement_pct, 3),
    )


# ---------------------------------------------------------------------------
# Config Construction & Adaptive Dual-Tier Proposer
# ---------------------------------------------------------------------------


def load_campaign_spec(path: str | Path) -> AutoresearchCampaignSpec:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Campaign spec {path} must be a YAML mapping")
    return AutoresearchCampaignSpec.model_validate(raw)


def build_candidate_config(
    spec: AutoresearchCampaignSpec,
    overrides: dict[str, Any],
    *,
    out_dir: str,
    init_weights: str,
    seed: int,
) -> GeneralistConfig:
    """Merge base_config + overrides into a strictly validated ``GeneralistConfig``."""
    merged = GeneralistConfig().to_args_dict()
    merged.update(spec.base_config)
    merged["out"] = out_dir
    merged["config"] = None
    merged["init_weights"] = init_weights
    merged["seed"] = seed

    weight_updates: dict[str, float] = {}
    for key, val in overrides.items():
        if key.startswith("weight_spec."):
            fam = key.split(".", 1)[1]
            weight_updates[fam] = float(val)
        else:
            merged[key] = val

    if weight_updates:
        cur_weights = _parse_kv_float(str(merged.get("weight_spec", "")), DEFAULT_WEIGHT_SPEC)
        cur_weights.update(weight_updates)
        fams = [f.strip() for f in str(merged.get("families", "")).split(",") if f.strip()]
        keys = fams if fams else sorted(cur_weights.keys())
        merged["weight_spec"] = ",".join(f"{k}={cur_weights[k]:.4g}" for k in keys if k in cur_weights)

    cfg = GeneralistConfig(**merged)
    cfg.validate(require_out=True)
    return cfg


def config_to_cli_args(cfg: GeneralistConfig) -> list[str]:
    """Serialize non-default ``GeneralistConfig`` fields into ``tyro`` CLI flags.

    Omits ``out``, ``config``, and ``auto_bench`` so ``submit.py train`` and
    local ``preflight.py`` both validate the exact same argv without requiring
    remote NFS config files locally.
    """
    defaults = GeneralistConfig().to_args_dict()
    cur = cfg.to_args_dict()
    argv: list[str] = []
    for key, val in cur.items():
        if key in ("out", "config", "auto_bench"):
            continue
        if val == defaults.get(key):
            continue
        if val is None:
            continue
        flag = "--" + key.replace("_", "-")
        if isinstance(val, bool):
            argv.append(flag if val else "--no-" + key.replace("_", "-"))
        else:
            argv.extend([flag, str(val)])
    return argv


def _sample_param_value(param: ParamSpec, rng: random.Random) -> Any:
    if isinstance(param, CategoricalParamSpec):
        return rng.choice(param.choices)
    if isinstance(param, IntParamSpec):
        if param.log:
            lo, hi = math.log(max(param.low, 1)), math.log(max(param.high, 1))
            val = int(round(math.exp(rng.uniform(lo, hi))))
        else:
            steps = max(1, (param.high - param.low) // max(param.step, 1))
            val = param.low + rng.randint(0, steps) * param.step
        return max(param.low, min(param.high, val))
    if param.log:
        val_f = math.exp(rng.uniform(math.log(max(param.low, 1e-12)), math.log(max(param.high, 1e-12))))
    else:
        val_f = rng.uniform(param.low, param.high)
    if param.step:
        val_f = param.low + round((val_f - param.low) / param.step) * param.step
    return round(max(param.low, min(param.high, val_f)), 8)


def _make_optuna_study(spec: AutoresearchCampaignSpec, storage_path: Path) -> optuna.Study:
    storage_path.parent.mkdir(parents=True, exist_ok=True)
    storage = JournalStorage(JournalFileBackend(str(storage_path)))
    return optuna.create_study(
        study_name=f"ar_{spec.campaign_name}",
        storage=storage,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=spec.seed),
        load_if_exists=True,
    )


def _suggest_optuna_overrides(study: optuna.Study, spec: AutoresearchCampaignSpec) -> tuple[int, dict[str, Any]]:
    trial = study.ask()
    sampled: dict[str, Any] = {}
    for name, pspec in spec.search_space.items():
        if isinstance(pspec, FloatParamSpec):
            sampled[name] = trial.suggest_float(name, pspec.low, pspec.high, step=pspec.step, log=pspec.log)
        elif isinstance(pspec, IntParamSpec):
            sampled[name] = trial.suggest_int(name, pspec.low, pspec.high, step=pspec.step, log=pspec.log)
        else:
            sampled[name] = trial.suggest_categorical(name, pspec.choices)
    return trial.number, sampled


def _mutate_champion_overrides(
    champion_overrides: dict[str, Any],
    spec: AutoresearchCampaignSpec,
    rng: random.Random,
    *,
    n_mutations: int = 2,
) -> dict[str, Any]:
    """Evolutionary local hill-climb: preserve champion overrides and perturb 1-2 parameters."""
    mutated = dict(champion_overrides)
    keys = list(spec.search_space.keys())
    k = min(max(1, n_mutations), len(keys))
    for name in rng.sample(keys, k):
        mutated[name] = _sample_param_value(spec.search_space[name], rng)
    return mutated


# ---------------------------------------------------------------------------
# Cluster / SSH / Lane Allocation Helpers
# ---------------------------------------------------------------------------


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _ssh(host: str, cmd: str, *, check: bool = True, timeout: int = 30) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["ssh", "-o", "ConnectTimeout=10", host, cmd],
        capture_output=True,
        text=True,
        check=check,
        timeout=timeout,
    )


def _load_json_local_or_remote(path_str: str) -> dict[str, Any] | None:
    if not path_str:
        return None
    p = Path(path_str)
    if p.exists() and p.is_file():
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    host = DEFAULT_SSH_HOST
    remote_path = path_str
    if ":" in path_str and not path_str.startswith("/"):
        host, remote_path = path_str.split(":", 1)
    if remote_path.startswith("/data/"):
        proc = _ssh(host, f"cat {shlex.quote(remote_path)}", check=False)
        if proc.returncode == 0 and proc.stdout.strip():
            data = json.loads(proc.stdout)
            return data if isinstance(data, dict) else None
    return None


def _git_short_sha(ref: str = "HEAD") -> str:
    proc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "--short=7", ref],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() or "unknown"


def _git_full_sha(ref: str = "HEAD") -> str:
    proc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "--verify", f"{ref}^{{commit}}"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip()


def _check_origin_main_sha() -> str:
    subprocess.run(
        ["git", "-C", str(REPO_ROOT), "fetch", "--quiet", "origin", "main"],
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    return _git_short_sha("origin/main")


def _resolve_wave_commit_sha() -> str:
    """Resolve an immutable 40-char commit SHA once per wave so mid-wave PR merges never abort eval.

    If ``HEAD`` is a clean ancestor of ``origin/main`` (i.e. ``origin/main`` advanced with
    orthogonal wins while this checkout has no local commits ahead of main), automatically
    target ``origin/main``'s latest commit SHA.
    """
    subprocess.run(
        ["git", "-C", str(REPO_ROOT), "fetch", "--quiet", "origin", "main"],
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    head_sha = _git_full_sha("HEAD")
    main_sha = _git_full_sha("origin/main")
    if head_sha and main_sha and head_sha != main_sha:
        is_anc = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "merge-base", "--is-ancestor", head_sha, main_sha],
            capture_output=True,
            text=True,
            check=False,
        )
        clean = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "diff", "--quiet", "HEAD", "--", "src", "scripts"],
            capture_output=True,
            text=True,
            check=False,
        )
        if is_anc.returncode == 0 and clean.returncode == 0:
            return main_sha
    return head_sha or main_sha or "HEAD"


def _lane_gpu_count(lane: str) -> int:
    try:
        import submit as cluster_submit

        if lane in cluster_submit.ALL_LANES:
            return len(cluster_submit.ALL_LANES[lane][1].split(","))
    except Exception:
        pass
    if lane.startswith("scout"):
        return 3
    if lane.startswith("solo"):
        return 1
    return 4


def select_dispatch_lanes(
    spec: AutoresearchCampaignSpec,
    free_lanes: set[str],
    *,
    allow_overflow: bool | None = None,
) -> list[str]:
    """Select lanes respecting preferred order and friendly coexistence with peer sessions."""
    use_overflow = spec.allow_overflow if allow_overflow is None else allow_overflow
    chosen: list[str] = [ln for ln in spec.preferred_lanes if ln in free_lanes]
    if use_overflow:
        for ln in spec.overflow_lanes:
            if ln in free_lanes and ln not in chosen:
                chosen.append(ln)
    return chosen


def query_free_ddp_lanes(*, include_flex: bool = True) -> set[str]:
    """Query live free + unlocked training lanes using ``submit.py`` primitives."""
    import submit as cluster_submit

    lane_map = cluster_submit.ALL_LANES if include_flex else cluster_submit.DDP_LANES
    free: set[str] = set()
    busy_cache: dict[str, set[int]] = {}
    for lane, (host, devs, _port) in lane_map.items():
        if cluster_submit._read_lane_lock(lane) is not None:
            continue
        if host not in busy_cache:
            try:
                busy_cache[host] = cluster_submit._busy_gpu_indices(host)
            except Exception:
                busy_cache[host] = set(range(cluster_submit.HOST_GPU_COUNTS[host]))
        dev_set = {int(d) for d in devs.split(",")}
        if dev_set.isdisjoint(busy_cache[host]):
            free.add(lane)
    return free


def _wait_remote_pid_exit(host: str, pid: int, *, timeout_s: int = 7200) -> None:
    """Event-driven wait for a remote PID using kernel ``tail --pid`` (zero GPU polling)."""
    subprocess.run(
        [
            "ssh",
            "-o",
            "ConnectTimeout=10",
            "-o",
            "ServerAliveInterval=20",
            "-o",
            "ServerAliveCountMax=6",
            host,
            f"tail --pid={int(pid)} -f /dev/null 2>/dev/null || true",
        ],
        check=False,
        timeout=timeout_s,
    )


def _find_latest_remote_ckpt(remote_out: str) -> str:
    cmd = (
        f"ls -1 {shlex.quote(remote_out)}/weights_ema_*.pt 2>/dev/null | sort | tail -n 1 || "
        f"ls -1 {shlex.quote(remote_out)}/weights_step_*.pt 2>/dev/null | sort | tail -n 1 || true"
    )
    proc = _ssh(DEFAULT_SSH_HOST, cmd, check=False)
    return proc.stdout.strip()


# ---------------------------------------------------------------------------
# State Persistence & Reporting
# ---------------------------------------------------------------------------


class StateStore:
    """Thread-safe atomic JSON state store for an autoresearch campaign."""

    def __init__(self, state_dir: Path) -> None:
        self.state_dir = state_dir
        self.state_dir.mkdir(parents=True, exist_ok=True)
        (self.state_dir / "proposals").mkdir(parents=True, exist_ok=True)
        (self.state_dir / "proposals" / "consumed").mkdir(parents=True, exist_ok=True)
        self.state_path = self.state_dir / "state.json"
        self.stop_path = self.state_dir / "STOP"
        self.journal_path = self.state_dir / "optuna.journal"
        self._lock = threading.Lock()

    def exists(self) -> bool:
        return self.state_path.exists()

    def stop_requested(self) -> bool:
        return self.stop_path.exists()

    def request_stop(self, reason: str = "manual") -> None:
        self.stop_path.write_text(f"{_utc_now()} {reason}\n", encoding="utf-8")

    def clear_stop(self) -> None:
        if self.stop_path.exists():
            self.stop_path.unlink()

    def load(self) -> CampaignState:
        with self._lock:
            return CampaignState.model_validate_json(self.state_path.read_text(encoding="utf-8"))

    def save(self, state: CampaignState) -> None:
        with self._lock:
            state.updated_at = _utc_now()
            tmp = self.state_path.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(state.model_dump_json(indent=2) + "\n", encoding="utf-8")
            tmp.replace(self.state_path)

    def mutate(self, fn: Any) -> CampaignState:
        with self._lock:
            state = CampaignState.model_validate_json(self.state_path.read_text(encoding="utf-8"))
            fn(state)
            state.updated_at = _utc_now()
            tmp = self.state_path.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(state.model_dump_json(indent=2) + "\n", encoding="utf-8")
            tmp.replace(self.state_path)
            return state

    def pop_external_proposal(self) -> dict[str, Any] | None:
        """Pop the oldest JSON proposal dropped into ``<state_dir>/proposals/``."""
        with self._lock:
            files = sorted(p for p in (self.state_dir / "proposals").glob("*.json") if p.is_file())
            if not files:
                return None
            src = files[0]
            dest = self.state_dir / "proposals" / "consumed" / src.name
            data = json.loads(src.read_text(encoding="utf-8"))
            src.replace(dest)
            return data if isinstance(data, dict) else None


def _synthetic_eval(
    overrides: dict[str, Any],
    trial_num: int,
    *,
    tier: Literal["config", "code"],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Deterministic synthetic Core13 + Ext10 bench summaries for zero-GPU dry runs."""
    digest = hashlib.sha256(json.dumps({"o": overrides, "n": trial_num, "t": tier}, sort_keys=True).encode()).digest()
    u = int.from_bytes(digest[:4], "big") / float(1 << 32)
    # Give later/well-tuned trials realistic improvement trajectories so dry-run exercises KEEP/SCOUT/DISCARD.
    sa_res = float(overrides.get("sa_amg_nn_residual", 0.55))
    lr = float(overrides.get("lr_max", 1.5e-5))
    quality = (
        abs(sa_res - 0.35) * 2.0
        + abs(math.log10(max(lr, 1e-8)) + 4.5) * 0.6
        + (0.0 if tier == "config" else -0.25)
        + 0.35 * u
    )
    scale = max(0.08, 0.25 + 0.55 * quality)
    core_k15_gm = 8.0e-5 * (0.7 + 0.5 * scale)
    core_k30_gm = 1.5e-5 * (0.7 + 0.5 * scale)
    core_pass = scale < 1.35

    core_payload = {
        "name": f"dry_{trial_num}",
        "git_sha": "dryrun0",
        "ks": [15, 30],
        "by_k": {
            "15": {
                "reports": {
                    f"dry_{trial_num}": {
                        "stage1_pass": core_pass,
                        "tier0_pass": True,
                        "ipc_zero_pen_pass": True,
                        "non_freeze_pass": core_pass,
                        "violations": [] if core_pass else [{"scene_id": "spec_hetero_beam"}],
                        "group_gm_rel_energy_gap": {
                            "spec_lock": core_k15_gm,
                            "nonlin_lowfreq": core_k15_gm * 0.6,
                            "contact_filter": core_k15_gm * 0.1,
                            "friction_time": core_k15_gm * 0.25,
                        },
                    }
                }
            },
            "30": {
                "reports": {
                    f"dry_{trial_num}": {
                        "stage1_pass": core_pass,
                        "tier0_pass": True,
                        "ipc_zero_pen_pass": True,
                        "non_freeze_pass": core_pass,
                        "violations": [] if core_pass else [{"scene_id": "spec_hetero_beam"}],
                        "group_gm_rel_energy_gap": {
                            "spec_lock": core_k30_gm,
                            "nonlin_lowfreq": core_k30_gm * 0.5,
                            "contact_filter": 1e-6,
                            "friction_time": 1.5e-6,
                        },
                    }
                }
            },
        },
    }
    ext_payload = {
        "name": f"dry_{trial_num}",
        "git_sha": "dryrun0",
        "ks": [15, 30],
        "by_k": {
            "15": {
                "reports": {
                    f"dry_{trial_num}": {
                        "stage1_pass": False,
                        "tier0_pass": True,
                        "ipc_zero_pen_pass": True,
                        "non_freeze_pass": False,
                        "violations": [{"scene_id": "extreme_stiff_1e8_coupled"}],
                        "group_gm_rel_energy_gap": {
                            "nonlin_lowfreq": 1e-4 * scale,
                            "contact_filter": 2.5e-6,
                            "friction_time": 0.12 * scale,
                            "manip": 3.5e-4 * scale,
                        },
                        "ratios_vs_newton": {
                            "nonlin_lowfreq": max(1.1, 60.0 * scale),
                            "contact_filter": 1.02,
                            "friction_time": max(1.2, 4000.0 * scale),
                            "manip": max(1.1, 45.0 * scale),
                        },
                    }
                }
            },
            "30": {
                "reports": {
                    f"dry_{trial_num}": {
                        "stage1_pass": False,
                        "tier0_pass": True,
                        "ipc_zero_pen_pass": scale < 0.7,
                        "non_freeze_pass": False,
                        "violations": (
                            [{"scene_id": "extreme_stiff_1e8_coupled"}]
                            if scale < 0.7
                            else [{"scene_id": "extreme_stiff_1e8_coupled"}, {"scene_id": "manip_soft_grasp_rotate"}]
                        ),
                        "group_gm_rel_energy_gap": {
                            "nonlin_lowfreq": 5.5e-6 * scale,
                            "contact_filter": 2.5e-6,
                            "friction_time": 6.5e-4 * scale,
                            "manip": 9.5e-5 * scale,
                        },
                        "ratios_vs_newton": {
                            "nonlin_lowfreq": max(1.05, 5.2 * scale),
                            "contact_filter": 1.01,
                            "friction_time": max(1.1, 48.0 * scale),
                            "manip": max(1.1, 16.0 * scale),
                        },
                    }
                }
            },
        },
    }
    return core_payload, ext_payload


def _initialize_campaign(
    spec: AutoresearchCampaignSpec,
    spec_path: Path,
    store: StateStore,
    *,
    dry_run: bool,
    sync_board: bool,
) -> CampaignState:
    if store.exists():
        return store.load()

    anchor_sha = _git_short_sha("HEAD")
    if dry_run:
        core_p, ext_p = _synthetic_eval({}, -1, tier="config")
        anchor_score = score_bench_summaries(core_p, ext_p)
    else:
        core_p = _load_json_local_or_remote(spec.anchor_core_summary)
        ext_p = _load_json_local_or_remote(spec.anchor_ext_summary)
        anchor_score = score_bench_summaries(core_p, ext_p)

    anchor = ChampionRecord(
        trial_id="anchor",
        ckpt_path=spec.init_weights,
        sha=anchor_sha,
        core_summary_path=spec.anchor_core_summary,
        ext_summary_path=spec.anchor_ext_summary,
        config_overrides={},
        score=anchor_score,
        promoted_at=_utc_now(),
    )

    parent_task: str | None = None
    if sync_board and not dry_run:
        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(BOARD_SCRIPT),
                    "tasks",
                    "create",
                    "nedo",
                    f"Autoresearch campaign: {spec.campaign_name} (anchor composite={anchor_score.composite_score:.4f}, ext30_np_gm={anchor_score.ext10_newton_parity_gm_k30:.3f})",
                    "--label",
                    "kind=autoresearch",
                    "--idempotency-key",
                    f"ar-campaign-{spec.campaign_name}",
                    "--as",
                    "nedo-autoresearch",
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=20,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                data = json.loads(proc.stdout)
                parent_task = str(data.get("task", {}).get("id", "")) or None
        except Exception:
            parent_task = None

    state = CampaignState(
        campaign_name=spec.campaign_name,
        spec_path=str(spec_path.resolve()),
        created_at=_utc_now(),
        updated_at=_utc_now(),
        anchor_sha=anchor_sha,
        latest_main_sha=anchor_sha,
        board_parent_task=parent_task,
        anchor=anchor,
        champion=anchor,
    )
    store.save(state)
    return state


def _board_post(parent_task: str | None, message: str, idempotency_key: str) -> None:
    if not parent_task:
        return
    try:
        subprocess.run(
            [
                sys.executable,
                str(BOARD_SCRIPT),
                "reply",
                parent_task,
                message,
                "--idempotency-key",
                idempotency_key,
                "--as",
                "nedo-autoresearch",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=20,
        )
    except Exception:
        pass


def _append_ledger_row(trial: TrialRecord) -> None:
    """Append verified trial metrics to research/EXPERIMENTS.jsonl via log_exp.py."""
    if not trial.ext_summary_path or trial.decision not in ("KEEP", "DISCARD", "SCOUT"):
        return
    sc = trial.score
    note = (
        f"[autoresearch:{trial.campaign}] {trial.decision_reason}; "
        f"core13=({sc.core13_pass_k15}/{sc.core13_pass_k30}) "
        f"ext30_np_gm={sc.ext10_newton_parity_gm_k30:.3f} "
        f"le2x={sc.n_groups_le_2x_newton_k30}/4"
        if sc
        else trial.decision_reason
    )
    cmd = [
        sys.executable,
        str(LOG_EXP_SCRIPT),
        "--exp-id",
        trial.trial_id,
        "--decision",
        trial.decision,
        "--sha",
        trial.sha,
        "--lane",
        trial.lane,
        "--hypothesis",
        trial.hypothesis,
        "--metrics-json",
        trial.ext_summary_path,
        "--note",
        note,
    ]
    subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False, timeout=30)


# ---------------------------------------------------------------------------
# Multi-Lane Pipelined Campaign Runner
# ---------------------------------------------------------------------------


class AutoresearchEngine:
    """Pipelined multi-lane training + asynchronous evaluation & ratchet engine."""

    def __init__(
        self,
        spec: AutoresearchCampaignSpec,
        spec_path: Path,
        state_dir: Path,
        *,
        dry_run: bool = False,
        allow_overflow: bool | None = None,
        log_to_ledger: bool = True,
        sync_board: bool = True,
    ) -> None:
        self.spec = spec
        self.spec_path = spec_path
        self.store = StateStore(state_dir)
        self.dry_run = dry_run
        self.allow_overflow = spec.allow_overflow if allow_overflow is None else allow_overflow
        self.log_to_ledger = log_to_ledger and not dry_run
        self.sync_board = sync_board and not dry_run
        self.rng = random.Random(spec.seed)
        self._propose_lock = threading.Lock()
        self._optuna_lock = threading.Lock()
        self._submit_lock = threading.Lock()
        self._optuna_study = _make_optuna_study(spec, self.store.journal_path)
        self._optuna_trial_map: dict[str, int] = {}
        self._wave_commit_sha: str = ""
        self.state = _initialize_campaign(
            spec,
            spec_path,
            self.store,
            dry_run=dry_run,
            sync_board=self.sync_board,
        )

    def _refresh_main_drift(self) -> None:
        if self.dry_run:
            return
        try:
            latest = _check_origin_main_sha()
            if latest and latest != "unknown":
                def _upd(st: CampaignState) -> None:
                    st.latest_main_sha = latest
                    st.main_drift_detected = latest != st.anchor_sha
                self.state = self.store.mutate(_upd)
        except Exception:
            pass

    def _next_candidate(self, lane: str) -> tuple[TrialRecord, dict[str, Any], ar_wt.WorktreeMutation | None]:
        """Thread-safely allocate the next trial (Inbox -> Seed -> Evolutionary/TPE)."""
        with self._propose_lock:
            state = self.store.load()
            trial_num = state.next_trial_num
            safe_camp = re.sub(r"[^a-zA-Z0-9_]", "_", self.spec.campaign_name)[:20]
            trial_id = f"ar_{safe_camp}_t{trial_num:03d}"

            external = self.store.pop_external_proposal()
            tier: Literal["config", "code"] = "config"
            source = "tpe"
            overrides: dict[str, Any] = {}
            hypothesis = ""
            patch_text: str | None = None
            init_weights = (
                state.champion.ckpt_path
                if self.spec.warm_start_from_champion
                else self.spec.init_weights
            )

            if external is not None:
                tier = "code" if external.get("tier") == "code" else "config"
                source = str(external.get("source", "inbox"))
                overrides = dict(external.get("overrides") or {})
                hypothesis = str(external.get("hypothesis", f"External proposal #{trial_num}"))
                if external.get("init_weights"):
                    init_weights = str(external["init_weights"])
                if tier == "code":
                    if external.get("patch_text"):
                        patch_text = str(external["patch_text"])
                    elif external.get("patch_file"):
                        patch_text = Path(str(external["patch_file"])).read_text(encoding="utf-8")
            elif state.seed_cursor < len(self.spec.seed_proposals):
                seed_p = self.spec.seed_proposals[state.seed_cursor]
                tier = seed_p.tier
                source = f"seed:{seed_p.name}"
                overrides = dict(seed_p.overrides)
                hypothesis = seed_p.hypothesis
                if seed_p.init_weights:
                    init_weights = seed_p.init_weights
                if tier == "code" and seed_p.patch_file:
                    patch_text = (self.spec_path.parent / seed_p.patch_file).read_text(encoding="utf-8")
                def _bump_seed(st: CampaignState) -> None:
                    st.seed_cursor += 1
                self.store.mutate(_bump_seed)
            else:
                # Alternate between evolutionary hill-climbing around current champion and Optuna TPE.
                if trial_num % 2 == 0 and state.champion.trial_id != "anchor":
                    source = f"evolve:{state.champion.trial_id}"
                    overrides = _mutate_champion_overrides(state.champion.config_overrides, self.spec, self.rng)
                    hypothesis = f"Evolutionary local mutation around {state.champion.trial_id}: {overrides}"
                else:
                    with self._optuna_lock:
                        opt_num, overrides = _suggest_optuna_overrides(self._optuna_study, self.spec)
                    self._optuna_trial_map[trial_id] = opt_num
                    source = f"optuna_tpe:{opt_num}"
                    hypothesis = f"Optuna TPE Bayesian sample #{opt_num}: {overrides}"

            mutation: ar_wt.WorktreeMutation | None = None
            target_full_sha = self._wave_commit_sha or _git_full_sha("HEAD")
            target_sha = target_full_sha[:7] if target_full_sha else _git_short_sha("HEAD")
            branch: str | None = None
            if tier == "code":
                if not self.spec.tier2_code.enabled:
                    raise RuntimeError("Tier-2 code mutations are disabled by campaign spec")
                if not patch_text:
                    raise ValueError(f"Tier-2 code proposal {trial_id} missing patch_text/patch_file")
                mutation = ar_wt.apply_patch_and_commit(
                    campaign=self.spec.campaign_name,
                    trial_id=trial_id,
                    patch_text=patch_text,
                    hypothesis=hypothesis,
                    base_ref=target_full_sha or "HEAD",
                    allowed_patterns=tuple(self.spec.tier2_code.allowed_paths),
                    forbidden_patterns=tuple(self.spec.tier2_code.forbidden_paths),
                    run_gate=not self.dry_run,
                    run_tests=not self.dry_run,
                )
                target_full_sha = mutation.commit_sha
                target_sha = mutation.commit_sha[:7]
                branch = mutation.branch

            record = TrialRecord(
                trial_id=trial_id,
                trial_num=trial_num,
                campaign=self.spec.campaign_name,
                tier=tier,
                source=source,
                hypothesis=hypothesis,
                lane=lane,
                n_gpus=_lane_gpu_count(lane),
                sha=target_sha,
                commit_sha=target_full_sha,
                branch=branch,
                parent_ckpt=init_weights,
                config_overrides=overrides,
                status="running",
                submitted_at=time.time(),
            )

            def _register(st: CampaignState) -> None:
                st.next_trial_num = trial_num + 1
                st.trials.append(record)

            self.state = self.store.mutate(_register)
            return record, overrides, mutation

    def _run_training(
        self,
        record: TrialRecord,
        overrides: dict[str, Any],
        mutation: ar_wt.WorktreeMutation | None,
    ) -> str:
        """Preflight, dispatch 4-GPU DDP training on ``record.lane``, and wait event-driven."""
        remote_out = (
            str(self.store.state_dir / "dry_runs" / record.trial_id)
            if self.dry_run
            else f"/data/shared/runs/unified/{record.trial_id}"
        )
        cfg = build_candidate_config(
            self.spec,
            overrides,
            out_dir=remote_out,
            init_weights=record.parent_ckpt,
            seed=self.spec.seed + record.trial_num * 17,
        )

        record.train_start_at = time.time()
        self._update_trial(record)

        if self.dry_run:
            time.sleep(0.05)
            ckpt_dir = Path(remote_out)
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            ckpt_path = ckpt_dir / f"weights_ema_{cfg.steps:06d}.pt"
            ckpt_path.write_text("dry-run-ckpt\n", encoding="utf-8")
            record.train_end_at = time.time()
            record.train_s = round(record.train_end_at - record.train_start_at, 3)
            record.ckpt_path = str(ckpt_path)
            record.status = "evaluating"
            self._update_trial(record)
            return str(ckpt_path)

        # Launch via submit.py train with explicit CLI flags so local preflight.py
        # validates the exact same config and reserve_training sees an unused out_dir.
        train_cli = config_to_cli_args(cfg)
        ref = mutation.commit_sha if mutation is not None else (record.commit_sha or self._wave_commit_sha or "HEAD")
        env = {**os.environ, "NEDO_REPLICATE": record.trial_id, "PYTHONPATH": str(SRC_DIR)}
        # Serialize submit.py train launches so concurrent lane workers never race in sync_sha.sh
        # when materializing a new commit SHA (prevents t014-style lane1 drop-out).
        with self._submit_lock:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SUBMIT_SCRIPT),
                    "train",
                    "--name",
                    record.trial_id,
                    "--lane",
                    record.lane,
                    "--ref",
                    ref,
                    "--",
                    *train_cli,
                ],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
        if proc.returncode != 0:
            raise RuntimeError(f"submit.py train failed on {record.lane}: {(proc.stderr or proc.stdout).strip()}")

        # Parse remote host and PID from meta.json / lane mapping, then wait event-driven (zero polling).
        import submit as cluster_submit

        host, _devs, _port = cluster_submit.ALL_LANES[record.lane]
        pid_proc = _ssh(host, f"cat {shlex.quote(remote_out + '/train.pid')}", check=False)
        pid = int(pid_proc.stdout.strip()) if pid_proc.returncode == 0 and pid_proc.stdout.strip().isdigit() else 0
        if pid > 0:
            _wait_remote_pid_exit(host, pid)

        ckpt_path = _find_latest_remote_ckpt(remote_out)
        if not ckpt_path:
            raise RuntimeError(f"Training completed without producing checkpoint in {remote_out}")

        record.train_end_at = time.time()
        record.train_s = round(record.train_end_at - record.train_start_at, 2)
        record.ckpt_path = ckpt_path
        record.status = "evaluating"
        self._update_trial(record)
        return ckpt_path

    def _run_bench_profile(self, record: TrialRecord, profile: str, out_dir: str, ref: str) -> None:
        cmd = [
            sys.executable,
            str(SUBMIT_SCRIPT),
            "bench",
            "--name",
            record.trial_id,
            "--profile",
            profile,
            "--ckpt",
            record.ckpt_path,
            "--out",
            out_dir,
            "--ref",
            ref,
            "--all-free",
            "--include-latency-slot",
        ]
        max_attempts = 6
        for attempt in range(1, max_attempts + 1):
            bproc = subprocess.run(
                cmd,
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            if bproc.returncode == 0:
                return
            combined = (bproc.stderr or bproc.stdout).strip()
            if "no free unlocked GPUs available" in combined and attempt < max_attempts:
                time.sleep(20)
                continue
            raise RuntimeError(f"bench ({profile}) failed for {record.trial_id}: {combined[-800:]}")

    def _evaluate_and_ratchet(
        self,
        record: TrialRecord,
        mutation: ar_wt.WorktreeMutation | None,
        *,
        override_ref: str | None = None,
    ) -> TrialRecord:
        """Run locked Core 13 + Extended 10 benchmarks, apply ratchet, and update champion."""
        record.eval_start_at = time.time()
        record.error = ""
        self._update_trial(record)
        try:
            core_path = ""
            ext_path = ""
            core_p: dict[str, Any] | None = None
            ext_p: dict[str, Any] | None = None
            if self.dry_run:
                core_p, ext_p = _synthetic_eval(record.config_overrides, record.trial_num, tier=record.tier)
                core_path = str(self.store.state_dir / "dry_runs" / record.trial_id / "core_summary.json")
                ext_path = str(self.store.state_dir / "dry_runs" / record.trial_id / "ext_summary.json")
                Path(core_path).write_text(json.dumps(core_p, indent=2) + "\n", encoding="utf-8")
                Path(ext_path).write_text(json.dumps(ext_p, indent=2) + "\n", encoding="utf-8")
            else:
                ref = override_ref or (
                    mutation.commit_sha
                    if mutation is not None
                    else (record.commit_sha or self._wave_commit_sha or "HEAD")
                )
                core_out = f"/data/shared/runs/unified/bench/{record.trial_id}_standard"
                ext_out = f"/data/shared/runs/unified/bench/{record.trial_id}_extended"
                run_ext = "extended" in self.spec.eval_profiles
                if "standard" in self.spec.eval_profiles:
                    self._run_bench_profile(record, "standard", core_out, ref)
                    core_path = f"{core_out}/bench_summary.json"
                    core_p = _load_json_local_or_remote(core_path)
                    # Fail-fast Core 13 guard: skip Extended 10 when Core 13 already regresses.
                    c15 = _extract_k_report(core_p, "15")
                    c30 = _extract_k_report(core_p, "30")
                    if not (c15 and c15.get("stage1_pass") is True and c30 and c30.get("stage1_pass") is True):
                        run_ext = False
                        print(
                            f"[autoresearch] {record.trial_id} failed Core 13 guard; skipping Extended 10 to save GPU-hours",
                            flush=True,
                        )
                if run_ext:
                    self._run_bench_profile(record, "extended", ext_out, ref)
                    ext_path = f"{ext_out}/bench_summary.json"
                    ext_p = _load_json_local_or_remote(ext_path)

            score = score_bench_summaries(core_p, ext_p)
            cur_state = self.store.load()
            incumbent = cur_state.champion.score
            best_group_ratios = compute_best_champion_group_ratios(cur_state)
            decision, reason, imp_pct = decide_ratchet(
                score,
                incumbent,
                noise_floor_pct=self.spec.noise_floor_pct,
                best_group_ratios=best_group_ratios,
            )

            record.core_summary_path = core_path
            record.ext_summary_path = ext_path
            record.score = score
            record.decision = decision
            record.decision_reason = reason
            record.improvement_pct = imp_pct
            record.eval_end_at = time.time()
            record.eval_s = round(record.eval_end_at - record.eval_start_at, 2)
            record.status = "completed"

            def _commit_outcome(st: CampaignState) -> None:
                for idx, item in enumerate(st.trials):
                    if item.trial_id == record.trial_id:
                        st.trials[idx] = record
                        break
                if decision == "KEEP":
                    st.champion = ChampionRecord(
                        trial_id=record.trial_id,
                        ckpt_path=record.ckpt_path,
                        sha=record.sha,
                        core_summary_path=record.core_summary_path,
                        ext_summary_path=record.ext_summary_path,
                        config_overrides=dict(record.config_overrides),
                        score=score,
                        promoted_at=_utc_now(),
                    )

            self.state = self.store.mutate(_commit_outcome)

            # Report to Optuna study if sampled via TPE.
            opt_num = self._optuna_trial_map.pop(record.trial_id, None)
            if opt_num is not None:
                with self._optuna_lock:
                    if not (score.core13_pass_k15 and score.core13_pass_k30 and score.core13_violations == 0):
                        penalty = 1e5
                    elif "pareto_seesaw_blocked" in reason:
                        penalty = max(score.composite_score, incumbent.composite_score * 1.15)
                    else:
                        penalty = score.composite_score
                    try:
                        self._optuna_study.tell(opt_num, penalty)
                    except Exception:
                        pass

            # Tier-2 worktree lifecycle: preserve KEEP branch for PR promotion, clean up DISCARD.
            if mutation is not None and decision != "KEEP":
                ar_wt.cleanup_worktree(mutation.worktree_path, mutation.branch, delete_branch=True)

            if self.log_to_ledger:
                _append_ledger_row(record)
            if self.sync_board and decision == "KEEP":
                _board_post(
                    self.state.board_parent_task,
                    (
                        f"NEW CHAMPION `{record.trial_id}` ({record.decision_reason}) | "
                        f"composite={score.composite_score:.4f} | "
                        f"ext30_np_gm={score.ext10_newton_parity_gm_k30:.3f} | "
                        f"le2x_newton={score.n_groups_le_2x_newton_k30}/4 | "
                        f"ckpt={record.ckpt_path}"
                    ),
                    f"ar-keep-{record.trial_id}",
                )
            print(
                f"[autoresearch] {record.trial_id} ({record.lane}) -> {decision} ({reason}) "
                f"| composite={score.composite_score:.4f} ({imp_pct:+.2f}%) "
                f"| ext30_np_gm={score.ext10_newton_parity_gm_k30:.3f} "
                f"| le2x={score.n_groups_le_2x_newton_k30}/4 "
                f"| train={record.train_s:.1f}s eval={record.eval_s:.1f}s",
                flush=True,
            )
            return record
        except Exception as exc:
            record.status = "failed"
            record.decision = "ERROR"
            record.error = str(exc)
            record.eval_end_at = time.time()
            record.eval_s = round(record.eval_end_at - record.eval_start_at, 2)
            self._update_trial(record)
            if mutation is not None:
                ar_wt.cleanup_worktree(mutation.worktree_path, mutation.branch, delete_branch=True)
            print(f"[autoresearch] ERROR evaluating {record.trial_id}: {exc}", file=sys.stderr, flush=True)
            return record

    def _update_trial(self, record: TrialRecord) -> None:
        def _upd(st: CampaignState) -> None:
            for idx, item in enumerate(st.trials):
                if item.trial_id == record.trial_id:
                    st.trials[idx] = record
                    return
            st.trials.append(record)

        self.state = self.store.mutate(_upd)

    def run_trials(self, *, max_new_trials: int) -> CampaignState:
        """Run up to ``max_new_trials`` across all available lanes with decoupled async eval."""
        self._refresh_main_drift()
        if not self.dry_run:
            self._wave_commit_sha = _resolve_wave_commit_sha()
        if self.dry_run:
            free_lanes = set(self.spec.preferred_lanes) | (set(self.spec.overflow_lanes) if self.allow_overflow else set())
        else:
            free_lanes = query_free_ddp_lanes(include_flex=True)

        lanes = select_dispatch_lanes(self.spec, free_lanes, allow_overflow=self.allow_overflow)
        if not lanes:
            print("[autoresearch] No free training lanes available right now (respecting active peer sessions).", flush=True)
            return self.store.load()

        total_train_gpus = sum(_lane_gpu_count(ln) for ln in lanes)
        print(
            f"[autoresearch] Starting campaign={self.spec.campaign_name} | lanes={lanes} "
            f"({total_train_gpus} train GPUs) | target_trials={max_new_trials} "
            f"| sha={(self._wave_commit_sha or 'dryrun')[:7]} | dry_run={self.dry_run}",
            flush=True,
        )

        budget_lock = threading.Lock()
        dispatched = 0
        eval_futures: list[cf.Future[TrialRecord]] = []

        with cf.ThreadPoolExecutor(max_workers=1, thread_name_prefix="ar-eval") as eval_pool:
            def _lane_worker(lane: str) -> None:
                nonlocal dispatched
                while True:
                    if self.store.stop_requested():
                        return
                    with budget_lock:
                        if dispatched >= max_new_trials:
                            return
                        dispatched += 1
                    record: TrialRecord | None = None
                    mutation: ar_wt.WorktreeMutation | None = None
                    try:
                        record, overrides, mutation = self._next_candidate(lane)
                        print(
                            f"[autoresearch] Dispatch {record.trial_id} on {lane} "
                            f"(source={record.source}, tier={record.tier})",
                            flush=True,
                        )
                        self._run_training(record, overrides, mutation)
                        # Decoupled pipeline: immediately hand checkpoint to async eval worker
                        # so this 4-GPU DDP lane starts the next training run with zero idle gap!
                        fut = eval_pool.submit(self._evaluate_and_ratchet, record, mutation)
                        eval_futures.append(fut)
                    except Exception as exc:
                        if record is not None:
                            record.status = "failed"
                            record.decision = "ERROR"
                            record.error = str(exc)
                            record.train_end_at = time.time()
                            self._update_trial(record)
                        if mutation is not None:
                            ar_wt.cleanup_worktree(mutation.worktree_path, mutation.branch, delete_branch=True)
                        print(f"[autoresearch] Lane {lane} error: {exc}", file=sys.stderr, flush=True)
                        # Avoid tight failure loops on a lane that became claimed by a peer.
                        return

            with cf.ThreadPoolExecutor(max_workers=len(lanes), thread_name_prefix="ar-lane") as lane_pool:
                lane_futs = [lane_pool.submit(_lane_worker, ln) for ln in lanes]
                for f in cf.as_completed(lane_futs):
                    f.result()

            # Drain all asynchronous evaluations cleanly before returning.
            for ef in cf.as_completed(eval_futures):
                ef.result()

        return self.store.load()


# ---------------------------------------------------------------------------
# Telemetry, Status & HTML Progress Report
# ---------------------------------------------------------------------------


def compute_telemetry(state: CampaignState) -> dict[str, Any]:
    completed = [t for t in state.trials if t.status == "completed"]
    keeps = [t for t in completed if t.decision == "KEEP"]
    scouts = [t for t in completed if t.decision == "SCOUT"]
    discards = [t for t in completed if t.decision == "DISCARD"]
    errors = [t for t in state.trials if t.status == "failed" or t.decision == "ERROR"]
    active = [t for t in state.trials if t.status in ("running", "evaluating")]

    total_train_gpu_h = sum(t.train_s * t.n_gpus for t in state.trials if t.train_s > 0) / 3600.0
    total_eval_s = sum(t.eval_s for t in state.trials if t.eval_s > 0)

    starts = [t.train_start_at for t in state.trials if t.train_start_at > 0]
    ends = [max(t.train_end_at, t.eval_end_at) for t in state.trials if max(t.train_end_at, t.eval_end_at) > 0]
    wall_s = (max(ends) - min(starts)) if (starts and ends and max(ends) > min(starts)) else 0.0
    used_lane_names = {t.lane for t in state.trials if t.lane}
    used_gpus = sum(_lane_gpu_count(ln) for ln in used_lane_names) if used_lane_names else 4
    cap_gpu_h = (wall_s * used_gpus) / 3600.0 if wall_s > 0 else 0.0
    ddp_saturation_pct = min(100.0, 100.0 * total_train_gpu_h / cap_gpu_h) if cap_gpu_h > 0 else 0.0
    trials_per_hour = (len(completed) / (wall_s / 3600.0)) if wall_s > 60.0 else 0.0

    anchor_comp = max(state.anchor.score.composite_score, 1e-9)
    champ_comp = state.champion.score.composite_score
    total_gain_pct = 100.0 * (anchor_comp - champ_comp) / anchor_comp

    return {
        "campaign": state.campaign_name,
        "total_trials": len(state.trials),
        "completed": len(completed),
        "active": len(active),
        "keep": len(keeps),
        "scout": len(scouts),
        "discard": len(discards),
        "error": len(errors),
        "keep_rate_pct": round(100.0 * len(keeps) / len(completed), 1) if completed else 0.0,
        "train_gpu_hours": round(total_train_gpu_h, 3),
        "eval_minutes": round(total_eval_s / 60.0, 2),
        "wall_minutes": round(wall_s / 60.0, 2),
        "effective_ddp_saturation_pct": round(ddp_saturation_pct, 1),
        "trials_per_hour": round(trials_per_hour, 2),
        "anchor_composite": state.anchor.score.composite_score,
        "champion_composite": champ_comp,
        "cumulative_gain_pct": round(total_gain_pct, 2),
        "champion_id": state.champion.trial_id,
        "champion_ckpt": state.champion.ckpt_path,
        "wave2_eligible": state.champion.score.wave2_eligible,
        "n_groups_le_2x_newton_k30": state.champion.score.n_groups_le_2x_newton_k30,
        "main_drift_detected": state.main_drift_detected,
        "latest_main_sha": state.latest_main_sha,
    }


def render_html_report(state: CampaignState, out_path: Path) -> Path:
    """Write a self-contained HTML autoresearch progression & Newton-Parity dashboard."""
    tel = compute_telemetry(state)
    rows_html = []
    for t in state.trials:
        sc = t.score
        comp = f"{sc.composite_score:.4f}" if sc else "-"
        np30 = f"{sc.ext10_newton_parity_gm_k30:.3f}x" if sc else "-"
        le2 = f"{sc.n_groups_le_2x_newton_k30}/4" if sc else "-"
        rows_html.append(
            f"<tr><td>{t.trial_id}</td><td>{t.lane}</td><td>{t.tier}</td>"
            f"<td><b>{t.decision}</b></td><td>{comp}</td><td>{np30}</td><td>{le2}</td>"
            f"<td>{t.train_s:.0f}s</td><td>{t.hypothesis[:90]}</td></tr>"
        )
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>NeDO Autoresearch · {state.campaign_name}</title>
<style>
body{{font-family:system-ui,sans-serif;background:#0f172a;color:#e2e8f0;margin:24px;}}
.grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:20px;}}
.card{{background:#1e293b;padding:14px;border-radius:10px;border:1px solid #334155;}}
.val{{font-size:24px;font-weight:700;color:#38bdf8;}}
table{{width:100%;border-collapse:collapse;background:#1e293b;border-radius:10px;overflow:hidden;}}
th,td{{padding:8px 10px;border-bottom:1px solid #334155;text-align:left;font-size:13px;}}
th{{background:#0b1220;color:#94a3b8;}}
</style></head><body>
<h1>NeDO Autoresearch · {state.campaign_name}</h1>
<div class="grid">
  <div class="card"><div>Champion</div><div class="val">{tel['champion_id']}</div><div>Gain: {tel['cumulative_gain_pct']:+.2f}%</div></div>
  <div class="card"><div>Wave-2 Newton Groups (K=30)</div><div class="val">{tel['n_groups_le_2x_newton_k30']}/4</div><div>Target: >=3/4 &lt;=2.0x</div></div>
  <div class="card"><div>Completed / Keep</div><div class="val">{tel['completed']} / {tel['keep']}</div><div>Keep rate: {tel['keep_rate_pct']}%</div></div>
  <div class="card"><div>DDP Saturation</div><div class="val">{tel['effective_ddp_saturation_pct']}%</div><div>{tel['train_gpu_hours']} GPU-h</div></div>
</div>
<table><thead><tr><th>Trial</th><th>Lane</th><th>Tier</th><th>Decision</th><th>Composite</th><th>Ext30 NP GM</th><th>&lt;=2x Grps</th><th>Train</th><th>Hypothesis</th></tr></thead>
<tbody>{''.join(rows_html)}</tbody></table>
</body></html>"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path


# ---------------------------------------------------------------------------
# CLI Commands
# ---------------------------------------------------------------------------


def cmd_plan(args: argparse.Namespace) -> int:
    spec = load_campaign_spec(args.spec)
    print(f"=== NeDO Autoresearch Plan: {spec.campaign_name} ===")
    print(f"  init_weights   : {spec.init_weights}")
    print(f"  preferred_lanes: {spec.preferred_lanes} (overflow={spec.overflow_lanes if spec.allow_overflow else []})")
    print(f"  eval_profiles  : {spec.eval_profiles} | noise_floor=+-{spec.noise_floor_pct}%")
    print(f"  tier2_code     : enabled={spec.tier2_code.enabled} (allowed={len(spec.tier2_code.allowed_paths)}, forbidden={len(spec.tier2_code.forbidden_paths)})")
    print(f"  seed_proposals : {len(spec.seed_proposals)}")
    for idx, p in enumerate(spec.seed_proposals):
        cfg = build_candidate_config(
            spec,
            p.overrides,
            out_dir=f"/tmp/ar_plan_{idx}",
            init_weights=p.init_weights or spec.init_weights,
            seed=spec.seed + idx,
        )
        print(f"    [{idx}] {p.name} ({p.tier}, steps={cfg.steps}, lr={cfg.lr_max}, sa_res={cfg.sa_amg_nn_residual}): {p.hypothesis}")
    if not args.offline:
        free = query_free_ddp_lanes(include_flex=True)
        chosen = select_dispatch_lanes(spec, free)
        total_gpus = sum(_lane_gpu_count(ln) for ln in chosen)
        print(f"  live_free_lanes: {sorted(free)} -> would dispatch on {chosen} ({total_gpus} train GPUs)")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    spec_path = Path(args.spec).resolve()
    spec = load_campaign_spec(spec_path)
    state_dir = Path(args.state_dir).resolve()
    engine = AutoresearchEngine(
        spec,
        spec_path,
        state_dir,
        dry_run=args.dry_run,
        allow_overflow=False if args.no_overflow else None,
        log_to_ledger=not args.no_ledger,
        sync_board=not args.no_board,
    )
    if args.clear_stop:
        engine.store.clear_stop()
    max_new = args.max_trials if args.max_trials is not None else spec.max_trials
    state = engine.run_trials(max_new_trials=max_new)
    render_html_report(state, state_dir / "dashboard.html")
    print(json.dumps(compute_telemetry(state), indent=2))
    return 0


def cmd_run_wave(args: argparse.Namespace) -> int:
    spec_path = Path(args.spec).resolve()
    spec = load_campaign_spec(spec_path)
    state_dir = Path(args.state_dir).resolve()
    engine = AutoresearchEngine(
        spec,
        spec_path,
        state_dir,
        dry_run=args.dry_run,
        allow_overflow=False if args.no_overflow else None,
        log_to_ledger=not args.no_ledger,
        sync_board=not args.no_board,
    )
    wave_n = args.wave_trials if args.wave_trials is not None else spec.wave_size
    state = engine.run_trials(max_new_trials=wave_n)
    render_html_report(state, state_dir / "dashboard.html")
    print(json.dumps(compute_telemetry(state)))
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    store = StateStore(Path(args.state_dir).resolve())
    if not store.exists():
        print(f"[autoresearch] No campaign state found at {store.state_path}", file=sys.stderr)
        return 1
    state = store.load()
    tel = compute_telemetry(state)
    if args.json:
        print(json.dumps({"telemetry": tel, "champion": state.champion.model_dump(), "anchor": state.anchor.model_dump()}, indent=2))
        return 0

    print(f"=== NeDO Autoresearch Status: {state.campaign_name} ===")
    print(f"  Anchor SHA     : {state.anchor_sha} | Latest origin/main: {state.latest_main_sha} (drift={state.main_drift_detected})")
    print(f"  Board Task     : {state.board_parent_task or 'none'} | Stop flag: {store.stop_requested()}")
    print(
        f"  Trials         : total={tel['total_trials']} completed={tel['completed']} active={tel['active']} "
        f"KEEP={tel['keep']} SCOUT={tel['scout']} DISCARD={tel['discard']} ERR={tel['error']} (keep_rate={tel['keep_rate_pct']}%)"
    )
    print(
        f"  Throughput     : {tel['train_gpu_hours']} GPU-h | DDP sat={tel['effective_ddp_saturation_pct']}% "
        f"| {tel['trials_per_hour']} trials/h | eval={tel['eval_minutes']}m"
    )
    a = state.anchor.score
    c = state.champion.score
    print("\n--- Champion vs Anchor ---")
    print(f"  Anchor   ({state.anchor.trial_id:16s}): composite={a.composite_score:.4f} | ext30_np_gm={a.ext10_newton_parity_gm_k30:.3f}x | <=2x={a.n_groups_le_2x_newton_k30}/4 | core13_k15={a.core13_gm_k15:.2e}")
    print(f"  Champion ({state.champion.trial_id:16s}): composite={c.composite_score:.4f} ({tel['cumulative_gain_pct']:+.2f}%) | ext30_np_gm={c.ext10_newton_parity_gm_k30:.3f}x | <=2x={c.n_groups_le_2x_newton_k30}/4 | wave2={c.wave2_eligible}")
    print(f"  Champion ckpt  : {state.champion.ckpt_path}")
    print("  Ext10 K=30 Newton-Parity per group:")
    for g in ACTIVE_EXT_GROUPS:
        av = a.ext10_newton_ratios_k30.get(g)
        cv = c.ext10_newton_ratios_k30.get(g)
        a_s = f"{av:.2f}x" if av is not None else "-"
        c_s = f"{cv:.2f}x" if cv is not None else "-"
        tag = "PASS <=2x" if (cv is not None and cv <= 2.0) else "gap"
        print(f"    {g:18s}: {a_s:>10s} -> {c_s:>10s}  [{tag}]")
    if state.trials:
        print("\n--- Recent Trials (last 12) ---")
        for t in state.trials[-12:]:
            sc_s = f"comp={t.score.composite_score:.4f} np30={t.score.ext10_newton_parity_gm_k30:.2f}x le2x={t.score.n_groups_le_2x_newton_k30}/4" if t.score else t.status
            extra = f" [{t.decision_reason}]" if (t.decision == "SCOUT" and "pareto_seesaw_blocked" in t.decision_reason) else ""
            print(f"  {t.trial_id:22s} {t.lane:6s} {t.decision:7s} {sc_s:42s} | {t.source}{extra}")
    return 0


def cmd_stop(args: argparse.Namespace) -> int:
    store = StateStore(Path(args.state_dir).resolve())
    store.request_stop(args.reason)
    print(f"[autoresearch] Wrote graceful STOP sentinel -> {store.stop_path}")
    return 0


def cmd_retry_eval(args: argparse.Namespace) -> int:
    """Rescue and evaluate failed/error trials that already produced a checkpoint."""
    spec_path = Path(args.spec).resolve()
    spec = load_campaign_spec(spec_path)
    state_dir = Path(args.state_dir).resolve()
    engine = AutoresearchEngine(
        spec,
        spec_path,
        state_dir,
        dry_run=args.dry_run,
        log_to_ledger=not args.no_ledger,
        sync_board=not args.no_board,
    )
    ref = args.ref or ("" if args.dry_run else _resolve_wave_commit_sha())
    if args.refresh_anchor and not args.dry_run:
        core_p = _load_json_local_or_remote(spec.anchor_core_summary)
        ext_p = _load_json_local_or_remote(spec.anchor_ext_summary)
        new_score = score_bench_summaries(core_p, ext_p)
        short_sha = ref[:7] if ref else _git_short_sha("HEAD")

        def _upd_anchor(st: CampaignState) -> None:
            st.spec_path = str(spec_path)
            st.anchor_sha = short_sha
            st.latest_main_sha = short_sha
            st.main_drift_detected = False
            st.anchor = ChampionRecord(
                trial_id="anchor",
                ckpt_path=spec.init_weights,
                sha=short_sha,
                core_summary_path=spec.anchor_core_summary,
                ext_summary_path=spec.anchor_ext_summary,
                config_overrides={},
                score=new_score,
                promoted_at=_utc_now(),
            )
            if st.champion.trial_id == "anchor":
                st.champion = st.anchor.model_copy(deep=True)

        engine.state = engine.store.mutate(_upd_anchor)

    state = engine.store.load()
    to_eval = [
        t
        for t in state.trials
        if (t.status == "failed" or t.decision == "ERROR") and bool(t.ckpt_path)
    ]
    if args.requeue_untrained:
        untrained = [
            t
            for t in state.trials
            if (t.status == "failed" or t.decision == "ERROR") and not t.ckpt_path and t.tier == "config"
        ]
        for idx, t in enumerate(untrained):
            payload = {
                "tier": "config",
                "source": f"requeue:{t.source}",
                "hypothesis": t.hypothesis,
                "overrides": dict(t.config_overrides),
            }
            dest = engine.store.state_dir / "proposals" / f"{int(time.time() * 1000)}_{idx:02d}_requeue_{t.trial_id}.json"
            dest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            print(f"[autoresearch] Requeued untrained trial {t.trial_id} -> {dest}", flush=True)

    print(f"[autoresearch] Rescuing {len(to_eval)} checkpointed trial(s) using ref={(ref or 'dryrun')[:10]}", flush=True)
    for rec in to_eval:
        if ref:
            rec.commit_sha = ref
            rec.sha = ref[:7]
        engine._evaluate_and_ratchet(rec, None, override_ref=ref or None)

    final_state = engine.store.load()
    render_html_report(final_state, state_dir / "dashboard.html")
    print(json.dumps(compute_telemetry(final_state), indent=2))
    return 0


def cmd_propose(args: argparse.Namespace) -> int:
    store = StateStore(Path(args.state_dir).resolve())
    src = Path(args.file).resolve()
    payload = json.loads(src.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not payload.get("hypothesis"):
        raise ValueError("Proposal JSON must be an object containing 'hypothesis'")
    if payload.get("tier") == "code":
        patch_text = str(payload.get("patch_text") or "")
        if not patch_text and payload.get("patch_file"):
            patch_text = Path(str(payload["patch_file"])).read_text(encoding="utf-8")
        viols = ar_wt.validate_mutation_paths(ar_wt._extract_patch_paths(patch_text))
        if viols:
            raise ValueError("Tier-2 proposal rejected: " + "; ".join(viols))
    dest = store.state_dir / "proposals" / f"{int(time.time() * 1000)}_{src.name}"
    dest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[autoresearch] Enqueued proposal -> {dest}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="NeDO Autoresearch — Multi-lane autonomous cluster research engine.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_plan = sub.add_parser("plan", help="Validate campaign spec and preview seed wave + live lanes.")
    p_plan.add_argument("--spec", required=True)
    p_plan.add_argument("--offline", action="store_true", help="Skip live SSH lane probe.")
    p_plan.set_defaults(func=cmd_plan)

    p_run = sub.add_parser("run", help="Run continuous multi-lane autoresearch loop.")
    p_run.add_argument("--spec", required=True)
    p_run.add_argument("--state-dir", required=True)
    p_run.add_argument("--max-trials", type=int, default=None)
    p_run.add_argument("--dry-run", action="store_true")
    p_run.add_argument("--no-overflow", action="store_true")
    p_run.add_argument("--no-ledger", action="store_true")
    p_run.add_argument("--no-board", action="store_true")
    p_run.add_argument("--clear-stop", action="store_true")
    p_run.set_defaults(func=cmd_run)

    p_wave = sub.add_parser("run-wave", help="Run one wave (used by T3 Durable Workflow nedo-autoresearch).")
    p_wave.add_argument("--spec", required=True)
    p_wave.add_argument("--state-dir", required=True)
    p_wave.add_argument("--wave-trials", type=int, default=None)
    p_wave.add_argument("--dry-run", action="store_true")
    p_wave.add_argument("--no-overflow", action="store_true")
    p_wave.add_argument("--no-ledger", action="store_true")
    p_wave.add_argument("--no-board", action="store_true")
    p_wave.set_defaults(func=cmd_run_wave)

    p_st = sub.add_parser("status", help="Display live champion, Newton-Parity progress, and GPU saturation.")
    p_st.add_argument("--state-dir", required=True)
    p_st.add_argument("--json", action="store_true")
    p_st.set_defaults(func=cmd_status)

    p_stop = sub.add_parser("stop", help="Write graceful STOP sentinel so active trials finish cleanly.")
    p_stop.add_argument("--state-dir", required=True)
    p_stop.add_argument("--reason", default="manual")
    p_stop.set_defaults(func=cmd_stop)

    p_prop = sub.add_parser("propose", help="Enqueue an external Tier-1 config or Tier-2 code patch proposal.")
    p_prop.add_argument("--state-dir", required=True)
    p_prop.add_argument("--file", required=True)
    p_prop.set_defaults(func=cmd_propose)

    p_re = sub.add_parser("retry-eval", help="Rescue and evaluate failed trials that already saved a checkpoint.")
    p_re.add_argument("--spec", required=True)
    p_re.add_argument("--state-dir", required=True)
    p_re.add_argument("--ref", default=None, help="Override commit SHA for evaluation (default: latest main/HEAD).")
    p_re.add_argument("--refresh-anchor", action="store_true", help="Refresh anchor/champion baseline from spec.")
    p_re.add_argument("--requeue-untrained", action="store_true", help="Requeue failed trials that never trained.")
    p_re.add_argument("--dry-run", action="store_true")
    p_re.add_argument("--no-ledger", action="store_true")
    p_re.add_argument("--no-board", action="store_true")
    p_re.set_defaults(func=cmd_retry_eval)

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
