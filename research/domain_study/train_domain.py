#!/usr/bin/env python3
"""Isolated training-distribution study trainer (all-cloth vs cloth + procedural 3D elastic solids).

Strictly separated from research/official_lopt/train.py and official registered recipes:
- Emits schema='domain-training-v1' and provenance.official_registered_recipe=False.
- Never modifies official assets, locked evals, or official recipe/audit validators.
- Uses an independent procedural 3D elastic solid pool on steps where (step % synthetic_every == 0)
  without touching the real cloth EpisodePool.
- Preserves persistent p.grad buffers (static_grads) across cloth static CUDA graphs, cloth dynamic
  fallbacks, and synthetic 3D elastic batches so GraphedOptimizers remains on one captured graph.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import sys
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
OFFICIAL_ROOT = Path("/data/shared/assets/official_nedo_5f9e94f")

from research.domain_study import (
    BUDGET_PROTOCOL,
    BUDGET_TRAINING_SCHEMA,
    PROTOCOL,
    RECOVERY_PROTOCOL,
    RECOVERY_TRAINING_SCHEMA,
    TOPOLOGY_PROTOCOL,
    TOPOLOGY_TRAINING_SCHEMA,
    TRAINING_SCHEMA,
)
from research.domain_study import synthetic_tet as stet
from research.official_lopt import prepared, study
from research.official_lopt.models import build_model, count_params
from research.official_lopt.protocol import PINS, sha, validate_source
from research.official_lopt.recipe import POST_RMS_ARCHES
from research.official_lopt.sampling import OFFICIAL, SPLIT, Exposure, scheduled_slots, training_inputs
from research.official_lopt.train import (
    _build_optimizers,
    _build_training_batch,
    _configure_curriculum,
    _measure_peak,
    _update_ema,
)
from research.official_lopt.training_log import REASONS, capture_slots, step_record

STAGE3_KEYS: tuple[str, ...] = ("early_1_10", "mid_11_20", "late_21_30")
STAGE2_KEYS: tuple[str, ...] = ("k_1_15", "k_16_30")


def _stage3_for_iter(it: int) -> str:
    if it < 10:
        return "early_1_10"
    if it < 20:
        return "mid_11_20"
    return "late_21_30"


def _stage2_for_iter(it: int) -> str:
    return "k_1_15" if it < 15 else "k_16_30"


class DomainAccounting:
    """Reconcilable per-step accounting tracking cloth and synthetic_tet domains separately."""

    def __init__(self, meta: dict[str, Any]) -> None:
        self.meta = meta
        self.schema = str(meta["schema"])
        self.protocol = str(meta["protocol"])
        self.is_recovery = self.schema == RECOVERY_TRAINING_SCHEMA
        self.is_budget = self.schema == BUDGET_TRAINING_SCHEMA
        self.is_topology = self.schema == TOPOLOGY_TRAINING_SCHEMA
        self.step = int(meta["step"])
        self.synthetic_every = int(meta["provenance"]["synthetic_every"])
        raw_bs = meta.get("batch_size")
        raw_ps = meta.get("pool_size")
        if type(raw_bs) is not int or raw_bs < 1:
            raise ValueError(f"invalid meta batch_size: {raw_bs!r}")
        if type(raw_ps) is not int or raw_ps < raw_bs:
            raise ValueError(f"invalid meta pool_size: {raw_ps!r} for batch_size={raw_bs}")
        self.batch_size = raw_bs
        self.pool_size = raw_ps
        raw_sps = meta["provenance"].get("synthetic_pool_size")
        if type(raw_sps) is not int or raw_sps < 0:
            raise ValueError(f"invalid provenance synthetic_pool_size: {raw_sps!r}")
        if self.synthetic_every > 0 and raw_sps < self.batch_size:
            raise ValueError(
                f"synthetic_pool_size ({raw_sps}) must be >= batch_size ({self.batch_size}) when synthetic_every > 0"
            )
        self.synthetic_pool_size = raw_sps
        prov = meta["provenance"]
        if "batch_size" in prov:
            if type(prov["batch_size"]) is not int or prov["batch_size"] != self.batch_size:
                raise ValueError(f"provenance batch_size mismatch: {prov['batch_size']!r} != {self.batch_size}")
        elif self.batch_size != 8:
            raise ValueError(f"non-default batch_size={self.batch_size} must be declared in provenance")
        if "cloth_pool_size" in prov:
            if type(prov["cloth_pool_size"]) is not int or prov["cloth_pool_size"] != self.pool_size:
                raise ValueError(
                    f"provenance cloth_pool_size mismatch: {prov['cloth_pool_size']!r} != {self.pool_size}"
                )
        elif self.pool_size != 12:
            raise ValueError(f"non-default cloth_pool_size={self.pool_size} must be declared in provenance")
        cfg_train = meta.get("config", {}).get("train") if isinstance(meta.get("config"), dict) else None
        if isinstance(cfg_train, dict):
            if cfg_train.get("batch_size") != self.batch_size:
                raise ValueError(f"config.train.batch_size mismatch: {cfg_train.get('batch_size')!r} != {self.batch_size}")
            if cfg_train.get("pool_size") != self.pool_size:
                raise ValueError(f"config.train.pool_size mismatch: {cfg_train.get('pool_size')!r} != {self.pool_size}")
        self.synthetic_tag = str(meta["provenance"].get("synthetic_tag") or "domain-study-v1-tet")
        raw_mult = meta["provenance"].get("synthetic_overshoot_multiplier")
        self.overshoot_multiplier: float | None = float(raw_mult) if raw_mult is not None else None
        raw_policy = meta["provenance"].get("synthetic_budget_policy")
        self.budget_policy: str | None = str(raw_policy) if raw_policy is not None else None
        if (self.is_budget or self.is_topology) and self.budget_policy not in stet.BUDGET_POLICIES:
            raise ValueError(f"invalid synthetic_budget_policy for {self.schema}: {self.budget_policy!r}")
        raw_topo = meta["provenance"].get("synthetic_topology_policy")
        self.topology_policy: str | None = str(raw_topo) if raw_topo is not None else None
        if self.is_topology and self.topology_policy not in stet.TOPOLOGY_POLICIES:
            raise ValueError(f"invalid synthetic_topology_policy for {TOPOLOGY_TRAINING_SCHEMA}: {self.topology_policy!r}")

        self.total: Counter[str] = Counter()
        self.window: Counter[str] = Counter()
        self.cloth_total: Counter[str] = Counter()
        self.synth_total: Counter[str] = Counter()
        self.cloth_ms = 0.0
        self.synth_ms = 0.0
        self.energies: list[float] = []
        self.step_means: list[float] = []
        self.peak: dict[str, Any] | None = None
        self.window_peak: dict[str, Any] | None = None

        # Overshoot recovery audit state (active only when schema == RECOVERY_TRAINING_SCHEMA)
        self.synth_step_idx = 0
        self.overshoot_seen_episodes: set[tuple[int, int]] = set()
        self.overshoot_counts: Counter[str] = Counter()
        self.overshoot_series: dict[str, list[float]] = {
            "energy_delta": [],
            "grad_ratio_post_over_pre": [],
            "grad_ratio_post_over_prev": [],
            "grad_ratio_proposal_over_post": [],
            "cos_g_pre_prev": [],
            "cos_g_post_prev": [],
            "cos_g_post_pre": [],
            "cos_g_proposal_post": [],
            "cos_u_next_u_in": [],
            "cos_u_next_neg_g_post": [],
            "log_scale_delta": [],
            "inverted_pre": [],
            "inverted_post": [],
            "inverted_proposal": [],
        }

        # Budget-allocation audit state (active only when schema == BUDGET_TRAINING_SCHEMA)
        self.slot_expected_seq: list[int] = [0] * self.synthetic_pool_size
        self.slot_expected_iter: list[int] = [0] * self.synthetic_pool_size
        self.budget_episodes: dict[tuple[int, int], tuple[str, int, int, str]] = {}
        self.budget_slot_steps_selected: Counter[tuple[str, int]] = Counter()
        self.budget_slot_steps_accepted: Counter[tuple[str, int]] = Counter()
        self.budget_slot_steps_overridden_selected: Counter[str] = Counter()
        self.budget_slot_steps_overridden_accepted: Counter[str] = Counter()
        self.budget_completed: Counter[tuple[str, int, int]] = Counter()
        self.budget_resets: Counter[tuple[str, str, int]] = Counter()

        # Topology audit state (active only when schema == TOPOLOGY_TRAINING_SCHEMA)
        # maps (slot, seq) -> (connectivity_sha256, flipped_branch, differs_from_kuhn, flipped_cell_frac, gen_attempt, jitter_acc)
        self.topology_episodes: dict[tuple[int, int], tuple[str, bool, bool, float, int, bool]] = {}
        self.topology_slot_steps_selected: Counter[str] = Counter()
        self.topology_slot_steps_accepted: Counter[str] = Counter()

    def expected_domain(self, step: int) -> str:
        if self.synthetic_every > 0 and step % self.synthetic_every == 0:
            return "synthetic_tet"
        return "cloth"

    def _audit_recovery_synthetic_event(
        self,
        step: int,
        slots: list[int],
        proposal: dict[int, float],
        finite: bool,
        reasons: dict[str, str],
        event: dict[str, Any],
    ) -> None:
        assert self.overshoot_multiplier is not None
        self.synth_step_idx += 1
        exp_synth_slots = stet.scheduled_synthetic_slots(
            int(self.meta["seed"]),
            self.synth_step_idx,
            self.synthetic_pool_size,
            self.batch_size,
            tag=self.synthetic_tag,
        )
        if slots != exp_synth_slots:
            raise ValueError(f"step {step}: synthetic batch schedule mismatch ({slots} != {exp_synth_slots})")

        sstats = event.get("synthetic_stats") or {}
        seqs = sstats.get("slot_episode_seqs")
        iters = sstats.get("iterations")
        bks = sstats.get("budget_ks")
        targets = sstats.get("overshoot_target_iters")
        draw_slots = sstats.get("overshoot_draw_slots")
        ov_events = sstats.get("overshoot_events")
        if not (
            isinstance(seqs, list)
            and isinstance(iters, list)
            and isinstance(bks, list)
            and isinstance(targets, list)
            and isinstance(draw_slots, list)
            and isinstance(ov_events, list)
            and len(seqs) == len(iters) == len(bks) == len(targets) == len(slots)
        ):
            raise ValueError(f"step {step}: missing or malformed recovery synthetic_stats fields")

        expected_draw_slots: list[int] = []
        slot_meta_map: dict[int, tuple[int, int, int, int | None]] = {}
        for slot, seq, it, bk, tgt in zip(slots, seqs, iters, bks, targets, strict=True):
            exp_tgt = stet.scheduled_overshoot_iter(int(self.meta["seed"]), int(slot), int(seq), int(bk), tag=self.synthetic_tag)
            if tgt != exp_tgt:
                raise ValueError(f"step {step}: slot {slot} overshoot draw mismatch ({tgt} != {exp_tgt})")
            slot_meta_map[int(slot)] = (int(seq), int(it), int(bk), exp_tgt)
            if exp_tgt is not None and int(it) == exp_tgt:
                if (int(slot), int(seq)) in self.overshoot_seen_episodes:
                    raise ValueError(f"step {step}: duplicate overshoot on (slot={slot}, seq={seq})")
                expected_draw_slots.append(int(slot))

        if draw_slots != expected_draw_slots:
            raise ValueError(f"step {step}: overshoot_draw_slots mismatch ({draw_slots} != {expected_draw_slots})")
        if [int(ev["slot"]) for ev in ov_events] != expected_draw_slots:
            raise ValueError(f"step {step}: overshoot_events slot list mismatch")

        mult = self.overshoot_multiplier
        for ev in ov_events:
            slot = int(ev["slot"])
            seq, it, bk, exp_tgt = slot_meta_map[slot]
            key = (slot, seq)
            if key in self.overshoot_seen_episodes:
                raise ValueError(f"step {step}: episode {key} received overshoot more than once")
            self.overshoot_seen_episodes.add(key)

            if (
                int(ev["slot_ep_seq"]) != seq
                or int(ev["iteration"]) != it
                or int(ev["budget_k"]) != bk
                or ev["target_iter"] != exp_tgt
                or it != exp_tgt
                or it < 1
            ):
                raise ValueError(f"step {step}: overshoot event metadata mismatch for slot {slot}")
            if not math.isclose(float(ev["multiplier"]), mult, rel_tol=0.0, abs_tol=0.0):
                raise ValueError(f"step {step}: overshoot multiplier mismatch ({ev['multiplier']} != {mult})")
            if bool(ev["exposed"]) != (mult != 1.0):
                raise ValueError(f"step {step}: overshoot exposed flag mismatch")

            exp_ls_in = float(ev["log_scale_pre"]) + math.log(mult)
            if not math.isclose(float(ev["log_scale_in"]), exp_ls_in, rel_tol=1e-5, abs_tol=1e-5):
                raise ValueError(f"step {step}: log_scale_in mismatch ({ev['log_scale_in']} vs {exp_ls_in})")

            if mult == 1.0:
                if ev["energy_post"] != ev["energy_pre"]:
                    raise ValueError(f"step {step}: control (x1) altered energy ({ev['energy_post']} != {ev['energy_pre']})")
                if ev["grad_ratio_post_over_pre"] is not None and not math.isclose(
                    float(ev["grad_ratio_post_over_pre"]), 1.0, rel_tol=1e-9, abs_tol=1e-9
                ):
                    raise ValueError(f"step {step}: control (x1) altered gradient norm")
                if ev["cos_g_post_pre"] is not None and not math.isclose(
                    float(ev["cos_g_post_pre"]), 1.0, rel_tol=1e-9, abs_tol=1e-9
                ):
                    raise ValueError(f"step {step}: control (x1) altered gradient direction")
            elif ev["u_prev_norm"] is not None and ev["u_in_norm"] is not None:
                if not math.isclose(float(ev["u_in_norm"]), mult * float(ev["u_prev_norm"]), rel_tol=1e-5, abs_tol=1e-7):
                    raise ValueError(f"step {step}: u_in_norm mismatch ({ev['u_in_norm']} vs {mult * float(ev['u_prev_norm'])})")

            exp_reason = reasons.get(str(slot))
            exp_accepted = bool(slot in proposal and finite)
            if ev["reset_reason"] != exp_reason or bool(ev["accepted"]) != exp_accepted:
                raise ValueError(
                    f"step {step}: overshoot outcome mismatch for slot {slot}: "
                    f"ev=({ev['accepted']}, {ev['reset_reason']}) vs exp=({exp_accepted}, {exp_reason})"
                )

            self.overshoot_counts["draws_total"] += 1
            if ev["exposed"]:
                self.overshoot_counts["exposed_total"] += 1
            if ev["input_valid"]:
                self.overshoot_counts["input_valid_total"] += 1
            else:
                self.overshoot_counts["input_invalid_total"] += 1
            if ev["accepted"]:
                self.overshoot_counts["accepted_total"] += 1
            if exp_reason is not None:
                self.overshoot_counts[f"reset_{exp_reason}"] += 1
            if ev["proposal_energy_decreased_from_post"] is True:
                self.overshoot_counts["energy_decreased_from_post"] += 1
            if ev["proposal_energy_decreased_from_pre"] is True:
                self.overshoot_counts["energy_decreased_from_pre"] += 1
            if ev["energy_delta"] is not None and float(ev["energy_delta"]) > 0.0:
                self.overshoot_counts["energy_increased_by_overshoot"] += 1

            for skey, buf in self.overshoot_series.items():
                val = ev.get(skey)
                if val is not None and math.isfinite(float(val)):
                    buf.append(float(val))

    def overshoot_summary(self) -> dict[str, Any]:
        c = self.overshoot_counts

        def _stats(vals: list[float]) -> dict[str, float | int | None]:
            if not vals:
                return {"n": 0, "mean": None, "p50": None, "p95": None, "min": None, "max": None}
            s = sorted(vals)
            n = len(s)
            return {
                "n": n,
                "mean": round(math.fsum(s) / n, 6),
                "p50": round(s[math.ceil(n * 0.50) - 1], 6),
                "p95": round(s[math.ceil(n * 0.95) - 1], 6),
                "min": round(s[0], 6),
                "max": round(s[-1], 6),
            }

        draws = int(c["draws_total"])
        accepted = int(c["accepted_total"])
        return {
            "multiplier": self.overshoot_multiplier,
            "unique_episodes_drawn": len(self.overshoot_seen_episodes),
            "draws_total": draws,
            "exposed_total": int(c["exposed_total"]),
            "input_valid_total": int(c["input_valid_total"]),
            "input_invalid_total": int(c["input_invalid_total"]),
            "accepted_total": accepted,
            "resets_on_overshoot_step": {r: int(c[f"reset_{r}"]) for r in REASONS},
            "energy_increased_by_overshoot_count": int(c["energy_increased_by_overshoot"]),
            "energy_decreased_from_post_count": int(c["energy_decreased_from_post"]),
            "energy_decreased_from_pre_count": int(c["energy_decreased_from_pre"]),
            "energy_decreased_from_post_rate": round(c["energy_decreased_from_post"] / accepted, 6) if accepted else None,
            "energy_decreased_from_pre_rate": round(c["energy_decreased_from_pre"] / accepted, 6) if accepted else None,
            "metrics": {k: _stats(v) for k, v in self.overshoot_series.items()},
        }

    def _audit_budget_synthetic_event(
        self,
        step: int,
        slots: list[int],
        proposal: dict[int, float],
        finite: bool,
        reasons: dict[str, str],
        event: dict[str, Any],
    ) -> None:
        assert self.budget_policy is not None
        self.synth_step_idx += 1
        exp_synth_slots = stet.scheduled_synthetic_slots(
            int(self.meta["seed"]),
            self.synth_step_idx,
            self.synthetic_pool_size,
            self.batch_size,
            tag=self.synthetic_tag,
        )
        if slots != exp_synth_slots:
            raise ValueError(f"step {step}: synthetic batch schedule mismatch ({slots} != {exp_synth_slots})")

        sstats = event.get("synthetic_stats") or {}
        regimes = sstats.get("regimes")
        seqs = sstats.get("slot_episode_seqs")
        iters = sstats.get("iterations")
        raw_bks = sstats.get("raw_budget_ks")
        eff_bks = sstats.get("budget_ks")
        overridden = sstats.get("budget_overridden")
        phys_shas = sstats.get("initial_physics_sha256s")
        batch_phys_sha = sstats.get("physical_input_sha256")
        if not (
            isinstance(regimes, list)
            and isinstance(seqs, list)
            and isinstance(iters, list)
            and isinstance(raw_bks, list)
            and isinstance(eff_bks, list)
            and isinstance(overridden, list)
            and isinstance(phys_shas, list)
            and isinstance(batch_phys_sha, str)
            and len(regimes)
            == len(seqs)
            == len(iters)
            == len(raw_bks)
            == len(eff_bks)
            == len(overridden)
            == len(phys_shas)
            == len(slots)
        ):
            raise ValueError(f"step {step}: missing or malformed v3 budget synthetic_stats fields")

        valid_raw_budgets = set(stet.GENERATOR_SPEC["iteration_budgets"])
        batch_items: list[tuple[int, int, str]] = []
        for slot, regime, seq, it, raw_bk, eff_bk, ov, phys_sha in zip(
            slots, regimes, seqs, iters, raw_bks, eff_bks, overridden, phys_shas, strict=True
        ):
            if regime not in stet.REGIMES:
                raise ValueError(f"step {step}: unknown regime {regime!r}")
            if type(seq) is not int or type(it) is not int or type(raw_bk) is not int or type(eff_bk) is not int:
                raise ValueError(f"step {step}: non-integer sequence/iteration/budget for slot {slot}")
            if type(ov) is not bool:
                raise ValueError(f"step {step}: non-bool budget_overridden for slot {slot}")
            if not isinstance(phys_sha, str) or not re.fullmatch("[0-9a-f]{64}", phys_sha):
                raise ValueError(f"step {step}: invalid initial_physics_sha256 for slot {slot}")
            if raw_bk not in valid_raw_budgets:
                raise ValueError(f"step {step}: invalid raw_budget_k={raw_bk} for slot {slot}")
            exp_eff_bk = stet.resolve_effective_budget(regime, raw_bk, self.budget_policy)
            if eff_bk != exp_eff_bk:
                raise ValueError(
                    f"step {step}: slot {slot} effective budget mismatch ({eff_bk} != {exp_eff_bk}) "
                    f"for regime={regime}, raw_k={raw_bk}, policy={self.budget_policy}"
                )
            if ov != (eff_bk != raw_bk):
                raise ValueError(f"step {step}: slot {slot} budget_overridden flag mismatch")
            if seq != self.slot_expected_seq[slot]:
                raise ValueError(
                    f"step {step}: slot {slot} slot_ep_seq discontinuity ({seq} != {self.slot_expected_seq[slot]})"
                )
            if it != self.slot_expected_iter[slot] or not (0 <= it < eff_bk):
                raise ValueError(
                    f"step {step}: slot {slot} iteration mismatch ({it} != {self.slot_expected_iter[slot]}, eff_bk={eff_bk})"
                )

            ep_key = (slot, seq)
            sig = (regime, raw_bk, eff_bk, phys_sha)
            prev_sig = self.budget_episodes.get(ep_key)
            if prev_sig is None:
                self.budget_episodes[ep_key] = sig
            elif prev_sig != sig:
                raise ValueError(f"step {step}: episode {ep_key} immutable metadata changed ({sig} != {prev_sig})")

            batch_items.append((slot, seq, phys_sha))

            slot_accepted = bool(slot in proposal and finite)
            reason = reasons.get(str(slot))
            self.budget_slot_steps_selected[(regime, it)] += 1
            if slot_accepted:
                self.budget_slot_steps_accepted[(regime, it)] += 1
            if ov:
                self.budget_slot_steps_overridden_selected[regime] += 1
                if slot_accepted:
                    self.budget_slot_steps_overridden_accepted[regime] += 1

            if reason is not None:
                if reason == "horizon":
                    if not slot_accepted or it + 1 != eff_bk:
                        raise ValueError(
                            f"step {step}: slot {slot} horizon reset inconsistent with iter={it}, eff_bk={eff_bk}, accepted={slot_accepted}"
                        )
                    self.budget_completed[(regime, raw_bk, eff_bk)] += 1
                self.budget_resets[(reason, regime, it)] += 1
                self.slot_expected_seq[slot] += 1
                self.slot_expected_iter[slot] = 0
            else:
                if not slot_accepted or it + 1 >= eff_bk:
                    raise ValueError(
                        f"step {step}: slot {slot} missing reset at iter={it}, eff_bk={eff_bk}, accepted={slot_accepted}"
                    )
                self.slot_expected_iter[slot] = it + 1

        exp_batch_phys = stet.physical_batch_sha256(batch_items)
        if batch_phys_sha != exp_batch_phys:
            raise ValueError(f"step {step}: physical_input_sha256 mismatch ({batch_phys_sha} != {exp_batch_phys})")

        if self.is_topology:
            assert self.topology_policy is not None
            conn_shas = sstats.get("connectivity_sha256s")
            batch_conn_sha = sstats.get("connectivity_batch_sha256")
            flipped_branches = sstats.get("topology_flipped_branches")
            differs_flags = sstats.get("topology_differs_from_kuhn")
            flipped_fracs = sstats.get("flipped_cell_fractions")
            gen_attempts = sstats.get("generation_attempts")
            jitter_flags = sstats.get("jitter_accepted")
            if not (
                isinstance(conn_shas, list)
                and isinstance(batch_conn_sha, str)
                and isinstance(flipped_branches, list)
                and isinstance(differs_flags, list)
                and isinstance(flipped_fracs, list)
                and isinstance(gen_attempts, list)
                and isinstance(jitter_flags, list)
                and len(conn_shas)
                == len(flipped_branches)
                == len(differs_flags)
                == len(flipped_fracs)
                == len(gen_attempts)
                == len(jitter_flags)
                == len(slots)
            ):
                raise ValueError(f"step {step}: missing or malformed v4 topology synthetic_stats fields")

            conn_items: list[tuple[int, int, str]] = []
            for slot, seq, conn_sha, fbr, diff_k, fcf, gatt, jacc in zip(
                slots,
                seqs,
                conn_shas,
                flipped_branches,
                differs_flags,
                flipped_fracs,
                gen_attempts,
                jitter_flags,
                strict=True,
            ):
                if not isinstance(conn_sha, str) or not re.fullmatch("[0-9a-f]{64}", conn_sha):
                    raise ValueError(f"step {step}: invalid connectivity_sha256 for slot {slot}")
                if type(fbr) is not bool or type(diff_k) is not bool or type(jacc) is not bool:
                    raise ValueError(f"step {step}: non-bool topology flags for slot {slot}")
                if type(gatt) is not int or gatt < 0:
                    raise ValueError(f"step {step}: invalid generation_attempt={gatt!r} for slot {slot}")
                if type(fcf) not in (int, float) or not (math.isfinite(float(fcf)) and 0.0 <= float(fcf) <= 1.0):
                    raise ValueError(f"step {step}: invalid flipped_cell_fraction={fcf!r} for slot {slot}")
                exp_fbr = stet.scheduled_topology_flipped_branch(
                    int(self.meta["seed"]), int(slot), int(seq), self.synthetic_tag, self.topology_policy
                )
                if fbr != exp_fbr:
                    raise ValueError(
                        f"step {step}: slot {slot} topology_flipped_branch mismatch ({fbr} != {exp_fbr}) "
                        f"for policy={self.topology_policy}"
                    )
                if not fbr and (diff_k or float(fcf) != 0.0):
                    raise ValueError(
                        f"step {step}: slot {slot} unflipped branch reported differs={diff_k}, frac={fcf}"
                    )
                if diff_k and float(fcf) <= 0.0:
                    raise ValueError(f"step {step}: slot {slot} topology_differs_from_kuhn=True with frac={fcf}")
                if not diff_k and float(fcf) != 0.0:
                    raise ValueError(f"step {step}: slot {slot} topology_differs_from_kuhn=False with frac={fcf}")

                ep_key = (slot, seq)
                tsig = (conn_sha, fbr, diff_k, round(float(fcf), 6), gatt, jacc)
                prev_tsig = self.topology_episodes.get(ep_key)
                if prev_tsig is None:
                    self.topology_episodes[ep_key] = tsig
                elif prev_tsig != tsig:
                    raise ValueError(f"step {step}: episode {ep_key} immutable topology changed ({tsig} != {prev_tsig})")

                conn_items.append((slot, seq, conn_sha))
                slot_accepted = bool(slot in proposal and finite)
                self.topology_slot_steps_selected["total"] += 1
                if fbr:
                    self.topology_slot_steps_selected["flipped_branch"] += 1
                if diff_k:
                    self.topology_slot_steps_selected["distinct_topology"] += 1
                if slot_accepted:
                    self.topology_slot_steps_accepted["total"] += 1
                    if fbr:
                        self.topology_slot_steps_accepted["flipped_branch"] += 1
                    if diff_k:
                        self.topology_slot_steps_accepted["distinct_topology"] += 1

            exp_batch_conn = stet.connectivity_batch_sha256(conn_items)
            if batch_conn_sha != exp_batch_conn:
                raise ValueError(
                    f"step {step}: connectivity_batch_sha256 mismatch ({batch_conn_sha} != {exp_batch_conn})"
                )

    def topology_summary(self) -> dict[str, Any]:
        total_eps = len(self.topology_episodes)
        flipped_eps = 0
        distinct_eps = 0
        resampled_eps = 0
        jitter_eps = 0
        fcf_all: list[float] = []
        fcf_distinct: list[float] = []
        h_conn = hashlib.sha256()
        for (slot, seq), (conn_sha, fbr, diff_k, fcf, gatt, jacc) in sorted(self.topology_episodes.items()):
            flipped_eps += int(fbr)
            distinct_eps += int(diff_k)
            resampled_eps += int(gatt > 0)
            jitter_eps += int(jacc)
            fcf_all.append(fcf)
            if diff_k:
                fcf_distinct.append(fcf)
            h_conn.update(f"{slot}:{seq}:{int(fbr)}:{int(diff_k)}:{conn_sha}\n".encode())

        def _rate(num: int, den: int) -> float:
            return round(num / den, 6) if den > 0 else 0.0

        sel_tot = int(self.topology_slot_steps_selected["total"])
        acc_tot = int(self.topology_slot_steps_accepted["total"])
        return {
            "topology_policy": self.topology_policy,
            "topology_hash_spec": stet.TOPOLOGY_HASH_SPEC,
            "unique_episodes_seen_total": total_eps,
            "flipped_branch_episodes": flipped_eps,
            "flipped_branch_rate": _rate(flipped_eps, total_eps),
            "distinct_topology_episodes": distinct_eps,
            "distinct_topology_rate": _rate(distinct_eps, total_eps),
            "resampled_episodes_count": resampled_eps,
            "resampled_episodes_rate": _rate(resampled_eps, total_eps),
            "jitter_accepted_episodes": jitter_eps,
            "jitter_accepted_rate": _rate(jitter_eps, total_eps),
            "mean_flipped_cell_fraction_all": round(math.fsum(fcf_all) / len(fcf_all), 6) if fcf_all else 0.0,
            "mean_flipped_cell_fraction_distinct": round(math.fsum(fcf_distinct) / len(fcf_distinct), 6)
            if fcf_distinct
            else 0.0,
            "slot_steps_selected_total": sel_tot,
            "slot_steps_selected_flipped_branch": int(self.topology_slot_steps_selected["flipped_branch"]),
            "slot_steps_selected_flipped_branch_rate": _rate(
                int(self.topology_slot_steps_selected["flipped_branch"]), sel_tot
            ),
            "slot_steps_selected_distinct_topology": int(self.topology_slot_steps_selected["distinct_topology"]),
            "slot_steps_selected_distinct_topology_rate": _rate(
                int(self.topology_slot_steps_selected["distinct_topology"]), sel_tot
            ),
            "slot_steps_accepted_total": acc_tot,
            "slot_steps_accepted_flipped_branch": int(self.topology_slot_steps_accepted["flipped_branch"]),
            "slot_steps_accepted_distinct_topology": int(self.topology_slot_steps_accepted["distinct_topology"]),
            "connectivity_hashes_digest": h_conn.hexdigest(),
        }

    def budget_allocation_summary(self) -> dict[str, Any]:
        max_k = max(int(k) for k in stet.GENERATOR_SPEC["iteration_budgets"])
        valid_ks = [str(k) for k in stet.GENERATOR_SPEC["iteration_budgets"]]

        ep_by_regime: Counter[str] = Counter()
        ep_overridden_by_regime: Counter[str] = Counter()
        ep_raw_k: dict[str, Counter[str]] = {r: Counter() for r in stet.REGIMES}
        ep_eff_k: dict[str, Counter[str]] = {r: Counter() for r in stet.REGIMES}
        h = hashlib.sha256()
        for (slot, seq), (regime, raw_bk, eff_bk, phys_sha) in sorted(self.budget_episodes.items()):
            ep_by_regime[regime] += 1
            ep_raw_k[regime][str(raw_bk)] += 1
            ep_eff_k[regime][str(eff_bk)] += 1
            if eff_bk != raw_bk:
                ep_overridden_by_regime[regime] += 1
            h.update(f"{slot}:{seq}:{regime}:{raw_bk}:{phys_sha}\n".encode())

        sel_total = sum(self.budget_slot_steps_selected.values())
        acc_total = sum(self.budget_slot_steps_accepted.values())

        def _share(num: int, den: int) -> float:
            return round(num / den, 6) if den > 0 else 0.0

        stage3_all_sel: Counter[str] = Counter()
        stage3_all_acc: Counter[str] = Counter()
        stage2_all_sel: Counter[str] = Counter()
        stage2_all_acc: Counter[str] = Counter()
        by_regime_steps: dict[str, Any] = {}
        for r in stet.REGIMES:
            r_sel = sum(self.budget_slot_steps_selected[(r, it)] for it in range(max_k))
            r_acc = sum(self.budget_slot_steps_accepted[(r, it)] for it in range(max_k))
            s3_sel: Counter[str] = Counter()
            s3_acc: Counter[str] = Counter()
            s2_sel: Counter[str] = Counter()
            s2_acc: Counter[str] = Counter()
            by_iter_sel: list[int] = []
            by_iter_acc: list[int] = []
            for it in range(max_k):
                cs = int(self.budget_slot_steps_selected[(r, it)])
                ca = int(self.budget_slot_steps_accepted[(r, it)])
                by_iter_sel.append(cs)
                by_iter_acc.append(ca)
                k3 = _stage3_for_iter(it)
                k2 = _stage2_for_iter(it)
                s3_sel[k3] += cs
                s3_acc[k3] += ca
                s2_sel[k2] += cs
                s2_acc[k2] += ca
                stage3_all_sel[k3] += cs
                stage3_all_acc[k3] += ca
                stage2_all_sel[k2] += cs
                stage2_all_acc[k2] += ca
            by_regime_steps[r] = {
                "selected": r_sel,
                "accepted": r_acc,
                "selected_share": _share(r_sel, sel_total),
                "accepted_share": _share(r_acc, acc_total),
                "overridden_selected": int(self.budget_slot_steps_overridden_selected[r]),
                "overridden_accepted": int(self.budget_slot_steps_overridden_accepted[r]),
                "by_stage3": {
                    k: {"selected": int(s3_sel[k]), "accepted": int(s3_acc[k])} for k in STAGE3_KEYS
                },
                "by_stage2": {
                    k: {"selected": int(s2_sel[k]), "accepted": int(s2_acc[k])} for k in STAGE2_KEYS
                },
                "by_iter_selected": by_iter_sel,
                "by_iter_accepted": by_iter_acc,
            }

        completed_by_regime: dict[str, int] = {r: 0 for r in stet.REGIMES}
        completed_by_regime_budget: dict[str, dict[str, int]] = {r: {} for r in stet.REGIMES}
        for (r, raw_bk, eff_bk), cnt in sorted(self.budget_completed.items()):
            completed_by_regime[r] += int(cnt)
            completed_by_regime_budget[r][f"raw_{raw_bk}_eff_{eff_bk}"] = int(cnt)

        bad_edge_by_regime: dict[str, int] = {r: 0 for r in stet.REGIMES}
        bad_edge_by_stage3: dict[str, int] = {k: 0 for k in STAGE3_KEYS}
        bad_edge_by_stage2: dict[str, int] = {k: 0 for k in STAGE2_KEYS}
        bad_edge_by_regime_stage3: dict[str, dict[str, int]] = {
            r: {k: 0 for k in STAGE3_KEYS} for r in stet.REGIMES
        }
        invalid_by_regime: dict[str, int] = {r: 0 for r in stet.REGIMES}
        nonfinite_by_regime: dict[str, int] = {r: 0 for r in stet.REGIMES}
        for (reason, r, it), cnt in self.budget_resets.items():
            c = int(cnt)
            if reason == "bad_edges":
                bad_edge_by_regime[r] += c
                k3 = _stage3_for_iter(it)
                k2 = _stage2_for_iter(it)
                bad_edge_by_stage3[k3] += c
                bad_edge_by_stage2[k2] += c
                bad_edge_by_regime_stage3[r][k3] += c
            elif reason == "invalid_proposal":
                invalid_by_regime[r] += c
            elif reason == "nonfinite_gradient":
                nonfinite_by_regime[r] += c

        return {
            "policy": self.budget_policy,
            "severe_regimes": list(stet.SEVERE_REGIMES),
            "severe_effective_budget_k": stet.SEVERE_FIXED_BUDGET_K
            if self.budget_policy == stet.BUDGET_POLICY_SEVERE_30
            else None,
            "unique_episodes_seen_total": len(self.budget_episodes),
            "unique_episodes_seen_by_regime": {r: int(ep_by_regime[r]) for r in stet.REGIMES},
            "episodes_overridden_total": sum(int(v) for v in ep_overridden_by_regime.values()),
            "episodes_overridden_by_regime": {r: int(ep_overridden_by_regime[r]) for r in stet.REGIMES},
            "episodes_by_regime_raw_budget": {
                r: {k: int(ep_raw_k[r][k]) for k in valid_ks} for r in stet.REGIMES
            },
            "episodes_by_regime_effective_budget": {
                r: {k: int(ep_eff_k[r][k]) for k in valid_ks} for r in stet.REGIMES
            },
            "slot_steps_selected_total": sel_total,
            "slot_steps_accepted_total": acc_total,
            "slot_steps_overridden_selected_total": sum(int(v) for v in self.budget_slot_steps_overridden_selected.values()),
            "slot_steps_overridden_accepted_total": sum(int(v) for v in self.budget_slot_steps_overridden_accepted.values()),
            "slot_steps_by_stage3": {
                k: {
                    "selected": int(stage3_all_sel[k]),
                    "accepted": int(stage3_all_acc[k]),
                    "selected_share": _share(int(stage3_all_sel[k]), sel_total),
                    "accepted_share": _share(int(stage3_all_acc[k]), acc_total),
                }
                for k in STAGE3_KEYS
            },
            "slot_steps_by_stage2": {
                k: {
                    "selected": int(stage2_all_sel[k]),
                    "accepted": int(stage2_all_acc[k]),
                    "selected_share": _share(int(stage2_all_sel[k]), sel_total),
                    "accepted_share": _share(int(stage2_all_acc[k]), acc_total),
                }
                for k in STAGE2_KEYS
            },
            "slot_steps_by_regime": by_regime_steps,
            "completed_episodes_total": sum(completed_by_regime.values()),
            "completed_episodes_by_regime": completed_by_regime,
            "completed_episodes_by_regime_and_budget": completed_by_regime_budget,
            "bad_edge_events_total": sum(bad_edge_by_regime.values()),
            "bad_edge_events_by_regime": bad_edge_by_regime,
            "bad_edge_events_by_stage3": bad_edge_by_stage3,
            "bad_edge_events_by_stage2": bad_edge_by_stage2,
            "bad_edge_events_by_regime_and_stage3": bad_edge_by_regime_stage3,
            "invalid_proposal_events_by_regime": invalid_by_regime,
            "nonfinite_gradient_events_by_regime": nonfinite_by_regime,
            "physical_input_hashes_digest": h.hexdigest(),
        }

    def add(self, event: dict[str, Any]) -> None:
        step = int(event["step"])
        domain = event["domain"]
        if step != self.step + 1 or step > self.meta["total_steps"]:
            raise ValueError(f"step {step}: discontinuity")
        if domain != self.expected_domain(step):
            raise ValueError(f"step {step}: expected domain {self.expected_domain(step)}, got {domain}")

        slots = event["selected"]
        values = event["proposal_energy"]
        finite = event["finite_gradient"]
        reasons = event["reset"]
        step_ms = float(event["step_ms"])
        if not (math.isfinite(step_ms) and step_ms >= 0.0):
            raise ValueError(f"step {step}: invalid step_ms")

        max_pool = self.pool_size if domain == "cloth" else self.synthetic_pool_size
        if "batch_size" in event and (type(event["batch_size"]) is not int or event["batch_size"] != self.batch_size):
            raise ValueError(f"step {step}: event batch_size mismatch ({event['batch_size']!r} != {self.batch_size})")
        if (
            type(finite) is not bool
            or len(slots) != self.batch_size
            or len(set(slots)) != len(slots)
            or any(type(i) is not int or not 0 <= i < max_pool for i in slots)
            or not reasons.keys() <= {str(i) for i in slots}
        ):
            raise ValueError(f"step {step}: invalid slot or reset structure")

        if domain == "cloth" and self.meta["sampling"] == SPLIT:
            exp_slots = scheduled_slots(self.meta["seed"], step, self.pool_size, self.batch_size)
            if slots != exp_slots:
                raise ValueError(f"step {step}: cloth batch schedule mismatch")

        accepted: list[float] = []
        proposal: dict[int, float] = {}
        for slot, val in zip(slots, values, strict=True):
            reason = reasons.get(str(slot))
            if val is None:
                if reason != "invalid_proposal":
                    raise ValueError(f"step {step}: missing proposal without invalid_proposal reset")
                continue
            if not math.isfinite(val):
                raise ValueError(f"step {step}: nonfinite proposal energy")
            proposal[slot] = val
            if finite:
                if reason not in (None, "horizon", "bad_edges"):
                    raise ValueError(f"step {step}: inconsistent accepted slot reset {reason!r}")
                accepted.append(val)
            elif reason != "nonfinite_gradient":
                raise ValueError(f"step {step}: nonfinite gradient without reset")

        if proposal and domain == "cloth":
            peak = event["peak"]
            if not peak or proposal.get(peak[0]) != max(proposal.values()):
                raise ValueError(f"step {step}: incorrect peak slot")
            pval = proposal[peak[0]]
            if self.window_peak is None or pval > self.window_peak["energy"]:
                self.window_peak = {
                    "energy": pval,
                    "step": step,
                    "domain": domain,
                    "context": peak,
                    "update": event.get("peak_update"),
                }
                if self.peak is None or pval > self.peak["energy"]:
                    self.peak = self.window_peak

        if [ctx[0] for ctx in event["anomalies"]] != [int(i) for i, r in reasons.items() if r != "horizon"]:
            raise ValueError(f"step {step}: anomaly list mismatch")

        if domain == "synthetic_tet" and self.is_recovery:
            self._audit_recovery_synthetic_event(step, slots, proposal, finite, reasons, event)
        elif domain == "synthetic_tet" and (self.is_budget or self.is_topology):
            self._audit_budget_synthetic_event(step, slots, proposal, finite, reasons, event)

        if accepted:
            self.step_means.append(math.fsum(accepted) / len(accepted))
            self.energies.extend(accepted)

        update_count = int(bool(accepted))
        skipped_count = 1 - update_count
        nf_count = int(not finite)

        self.window.update(reasons.values())
        self.window.update(
            attempts=1,
            selected=len(slots),
            accepted=len(accepted),
            updates=update_count,
            skipped=skipped_count,
            nonfinite_steps=nf_count,
            cloth_steps=int(domain == "cloth"),
            synth_steps=int(domain == "synthetic_tet"),
        )
        bucket = self.cloth_total if domain == "cloth" else self.synth_total
        bucket.update(reasons.values())
        bucket.update(
            attempts=1,
            selected=len(slots),
            accepted=len(accepted),
            updates=update_count,
            skipped=skipped_count,
            nonfinite_steps=nf_count,
        )
        if domain == "cloth":
            self.cloth_ms += step_ms
        else:
            self.synth_ms += step_ms
        self.step = step

    def close_window(self, cloth_resets: int, synth_resets: int) -> dict[str, Any]:
        w = self.window
        if not w["attempts"]:
            raise ValueError("empty window")
        self.total.update(w)
        exp_cloth_resets = int(self.meta["start_resets"]) + sum(self.cloth_total[r] for r in REASONS)
        exp_synth_resets = sum(self.synth_total[r] for r in REASONS)
        if exp_cloth_resets != cloth_resets:
            raise ValueError(f"step {self.step}: cloth resets mismatch ({exp_cloth_resets} vs {cloth_resets})")
        if exp_synth_resets != synth_resets:
            raise ValueError(f"step {self.step}: synth resets mismatch ({exp_synth_resets} vs {synth_resets})")
        ordered = sorted(self.energies)
        row = {
            "step": self.step,
            "first_step": self.step - w["attempts"] + 1,
            "cloth_steps": w["cloth_steps"],
            "synthetic_steps": w["synth_steps"],
            "selected": w["selected"],
            "accepted": w["accepted"],
            "optimizer_steps": w["updates"],
            "skipped_steps": w["skipped"],
            "nonfinite_steps": w["nonfinite_steps"],
            "cloth_resets": cloth_resets,
            "synthetic_resets": synth_resets,
            "window_resets": {r: w[r] for r in REASONS},
            "loss_mean": math.fsum(self.step_means) / len(self.step_means) if self.step_means else None,
            "accepted_energy": {
                f"p{p}": ordered[math.ceil(len(ordered) * p / 100) - 1] if ordered else None for p in (50, 95, 99, 100)
            },
            "peak_proposal": self.window_peak,
        }
        w.clear()
        self.step_means.clear()
        self.energies.clear()
        self.window_peak = None
        return row

    def summary(self, synth_pool: stet.SyntheticTetPool | None = None) -> dict[str, Any]:
        if self.window or self.step != self.meta["total_steps"] or not self.total["attempts"]:
            raise ValueError("incomplete training run")
        t = self.total
        ct = self.cloth_total
        st = self.synth_total
        issues = [key for key in ("invalid_proposal", "nonfinite_steps", "bad_edges") if t[key]]

        def _domain_block(c: Counter[str], total_ms: float) -> dict[str, Any]:
            n_steps = int(c["attempts"])
            return {
                "steps": n_steps,
                "selected_total": int(c["selected"]),
                "accepted_total": int(c["accepted"]),
                "optimizer_steps": int(c["updates"]),
                "skipped_steps": int(c["skipped"]),
                "nonfinite_steps": int(c["nonfinite_steps"]),
                "resets": sum(int(c[r]) for r in REASONS),
                "segment_resets": {r: int(c[r]) for r in REASONS},
                "total_step_ms": round(total_ms, 3),
                "mean_step_ms": round(total_ms / n_steps, 4) if n_steps else 0.0,
            }

        synth_block = _domain_block(st, self.synth_ms)
        if self.is_recovery:
            synth_block["overshoot_summary"] = self.overshoot_summary()
        if self.is_budget or self.is_topology:
            synth_block["budget_allocation_summary"] = self.budget_allocation_summary()
        if self.is_topology:
            synth_block["topology_summary"] = self.topology_summary()
        if synth_pool is not None:
            synth_block["episodes_created"] = int(synth_pool.next_episode_id)
            synth_block["regime_counts"] = dict(synth_pool.regime_counts)

        return {
            "schema": self.schema,
            "protocol": self.protocol,
            "execution": "complete",
            "start_step": int(self.meta["step"]),
            "steps": self.step,
            "selected_total": int(t["selected"]),
            "accepted_total": int(t["accepted"]),
            "optimizer_steps": int(t["updates"]),
            "skipped_steps": int(t["skipped"]),
            "nonfinite_steps": int(t["nonfinite_steps"]),
            "resets": int(self.meta["start_resets"]) + sum(int(t[r]) for r in REASONS),
            "segment_resets": {r: int(t[r]) for r in REASONS},
            "cloth": _domain_block(ct, self.cloth_ms),
            "synthetic_tet": synth_block,
            "peak_proposal": self.peak,
            "review_reasons": issues,
            "training_status": "review_required" if issues else "no_recorded_rejections",
        }


def _save_domain_payload(
    out: Path,
    *,
    arch: str,
    model_config: dict[str, Any],
    curriculum: str,
    step: int,
    network: torch.nn.Module,
    ema_net: torch.nn.Module,
    optimizers: dict[str, torch.optim.Optimizer],
    pool: Any,
    batch: Any,
    generator: torch.Generator,
    provenance: dict[str, Any],
    cfg: Any,
    ema_decay: float,
) -> Path:
    from nedo.config import save_checkpoint

    for label, model in (("online", network), ("ema", ema_net)):
        if not torch.stack([torch.isfinite(t).all() for t in model.state_dict().values()]).all():
            raise FloatingPointError(f"step {step}: nonfinite {label} checkpoint")
    weights_payload = {
        "provenance": provenance,
        "arch": arch,
        "model_config": model_config,
        "curriculum": curriculum,
        "step": step,
        "config": cfg.to_dict(),
        "ema_decay": ema_decay,
        "network": network.state_dict(),
        "state_dict": network.state_dict(),
        "ema_state_dict": ema_net.state_dict(),
        "n_params": count_params(network),
    }
    w_path = out / f"weights_{step:06d}.pt"
    save_checkpoint(w_path, weights_payload)
    save_checkpoint(out / "weights_latest.pt", weights_payload)
    full_payload = {
        **weights_payload,
        "optimizers": {k: opt.state_dict() for k, opt in optimizers.items()},
        "pool": pool.checkpoint(),
        "prepared": prepared.snapshot(pool),
        "bucket_keys": list(batch._buckets),
        "sampler_rng": generator.get_state(),
    }
    save_checkpoint(out / "checkpoint.pt", full_payload)
    return w_path


def _synthetic_step_record(
    step: int,
    selected: list[int],
    before_meta: dict[int, tuple[int, str, int, int]],
    results: list[stet.SyntheticStepResult],
    finite: bool,
    reasons: dict[str, str],
    exposure_sha256: str,
    step_ms: float,
    n_verts: int,
    n_tets: int,
    *,
    recovery_meta: dict[int, tuple[int, int | None]] | None = None,
    overshoot_events: list[dict[str, Any]] | None = None,
    budget_meta: dict[int, tuple[int, int, str]] | None = None,
    topology_meta: dict[int, tuple[str, bool, bool, float, int, bool]] | None = None,
) -> dict[str, Any]:
    by_slot = {r.slot: r for r in results}
    energies = [by_slot[s].energy_val if s in by_slot else None for s in selected]
    valid_slots = [s for s in selected if s in by_slot]
    peak_slot = max(valid_slots, key=lambda s: by_slot[s].energy_val) if valid_slots else None

    def _ctx(slot: int) -> list[Any]:
        ep_id, regime, it, bk = before_meta[slot]
        return [slot, f"synth:{ep_id}:{regime}", ep_id, it, bk]

    inv_b = [by_slot[s].inverted_before for s in valid_slots]
    inv_a = [by_slot[s].inverted_after for s in valid_slots]
    emaxes = [by_slot[s].max_edge_ratio for s in valid_slots]

    synth_stats: dict[str, Any] = {
        "n_verts": n_verts,
        "n_tets": n_tets,
        "inverted_before_mean": round(sum(inv_b) / len(inv_b), 6) if inv_b else None,
        "inverted_after_mean": round(sum(inv_a) / len(inv_a), 6) if inv_a else None,
        "max_edge_ratio": round(max(emaxes), 6) if emaxes else None,
        "regimes": [before_meta[s][1] for s in selected],
        "episode_ids": [before_meta[s][0] for s in selected],
    }
    if recovery_meta is not None:
        ev_list = list(overshoot_events or [])
        synth_stats.update(
            {
                "slot_episode_seqs": [recovery_meta[s][0] for s in selected],
                "iterations": [before_meta[s][2] for s in selected],
                "budget_ks": [before_meta[s][3] for s in selected],
                "overshoot_target_iters": [recovery_meta[s][1] for s in selected],
                "overshoot_draw_slots": [int(ev["slot"]) for ev in ev_list],
                "overshoot_events": ev_list,
            }
        )
    if budget_meta is not None:
        seqs = [budget_meta[s][0] for s in selected]
        raw_bks = [budget_meta[s][1] for s in selected]
        eff_bks = [before_meta[s][3] for s in selected]
        phys_shas = [budget_meta[s][2] for s in selected]
        synth_stats.update(
            {
                "slot_episode_seqs": seqs,
                "iterations": [before_meta[s][2] for s in selected],
                "raw_budget_ks": raw_bks,
                "budget_ks": eff_bks,
                "budget_overridden": [eff != raw for eff, raw in zip(eff_bks, raw_bks, strict=True)],
                "initial_physics_sha256s": phys_shas,
                "physical_input_sha256": stet.physical_batch_sha256(
                    list(zip(selected, seqs, phys_shas, strict=True))
                ),
                "max_edge_ratios": [
                    round(by_slot[s].max_edge_ratio, 6) if s in by_slot else None for s in selected
                ],
                "bad_edge_fractions": [
                    round(by_slot[s].bad_edge_fraction, 6) if s in by_slot else None for s in selected
                ],
            }
        )
        if topology_meta is not None:
            conn_shas = [topology_meta[s][0] for s in selected]
            synth_stats.update(
                {
                    "connectivity_sha256s": conn_shas,
                    "connectivity_batch_sha256": stet.connectivity_batch_sha256(
                        list(zip(selected, seqs, conn_shas, strict=True))
                    ),
                    "topology_flipped_branches": [bool(topology_meta[s][1]) for s in selected],
                    "topology_differs_from_kuhn": [bool(topology_meta[s][2]) for s in selected],
                    "flipped_cell_fractions": [round(float(topology_meta[s][3]), 6) for s in selected],
                    "generation_attempts": [int(topology_meta[s][4]) for s in selected],
                    "jitter_accepted": [bool(topology_meta[s][5]) for s in selected],
                }
            )

    return {
        "step": step,
        "domain": "synthetic_tet",
        "batch_size": len(selected),
        "selected": list(selected),
        "proposal_energy": energies,
        "finite_gradient": bool(finite),
        "reset": reasons,
        "exposure_sha256": exposure_sha256,
        "peak": _ctx(peak_slot) if peak_slot is not None else None,
        "anomalies": [_ctx(int(s)) for s, r in reasons.items() if r != "horizon"],
        "step_ms": round(step_ms, 4),
        "synthetic_stats": synth_stats,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arch", type=str, required=True, choices=POST_RMS_ARCHES)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=40000)
    p.add_argument("--sampling", choices=(SPLIT, OFFICIAL), default=SPLIT)
    p.add_argument("--seed", type=int, default=11027)
    p.add_argument("--curriculum", type=str, default="official", choices=("official",))
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--depth", type=int, default=1)
    p.add_argument("--n-vecs", type=int, default=6)
    p.add_argument("--local-scale-mode", type=str, default="damped", choices=("centered", "damped", "none"))
    p.add_argument("--no-two-hop", action="store_true")
    p.add_argument("--local-scale-cap", type=float, default=2.5)
    p.add_argument("--dir-cap", type=float, default=1.0)
    p.add_argument("--post-rms", action="store_true")
    p.add_argument("--lr", type=float, default=1.0e-4)
    p.add_argument("--min-lr", type=float, default=1.0e-7)
    p.add_argument("--ema-decay", type=float, default=0.998)
    p.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Explicit training batch size (default: official train.yaml batch_size=8).",
    )
    p.add_argument(
        "--cloth-pool-size",
        type=int,
        default=None,
        help="Explicit cloth EpisodePool size (default: official train.yaml pool_size=12).",
    )
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--save-every", type=int, default=10000)
    p.add_argument(
        "--synthetic-every",
        type=int,
        default=0,
        help="0 = all-cloth baseline; N > 0 replaces every Nth step (step mod N == 0) with synthetic 3D elastic batch.",
    )
    p.add_argument("--synthetic-pool-size", type=int, default=16)
    p.add_argument("--synthetic-tag", type=str, default="domain-study-v1-tet")
    p.add_argument(
        "--synthetic-overshoot-multiplier",
        type=float,
        default=None,
        help="Optional overshoot-recovery v2 mode: exogenous once-per-episode draw in 1..K-1 with multiplier M >= 1.0 (1.0=control, 4.0=candidate).",
    )
    p.add_argument(
        "--synthetic-budget-policy",
        type=str,
        default=None,
        choices=stet.BUDGET_POLICIES,
        help="Optional distortion-budget v3 mode: 'random_10_20_30' (control) or 'severe_fixed_30' (strong_distortion & tangled fixed K_train=30).",
    )
    p.add_argument(
        "--synthetic-topology-policy",
        type=str,
        default=None,
        choices=stet.TOPOLOGY_POLICIES,
        help="Optional tet-topology v4 mode: 'fixed_kuhn' (control) or 'slab_flip_50' (50%% fixed Kuhn / 50%% conforming slab-XOR).",
    )
    args = p.parse_args()

    if not args.post_rms or args.local_scale_mode == "none":
        p.error("domain study requires --post-rms with active local scaling")
    if (
        min(args.log_every, args.save_every, args.steps) <= 0
        or not (math.isfinite(args.ema_decay) and 0.0 <= args.ema_decay < 1.0)
        or not (math.isfinite(args.lr) and args.lr > 0.0)
        or not (math.isfinite(args.min_lr) and args.min_lr > 0.0)
    ):
        p.error("invalid step/interval/lr/ema parameters")
    if args.batch_size is not None and args.batch_size < 1:
        p.error("--batch-size must be >= 1")
    if args.cloth_pool_size is not None and args.cloth_pool_size < 1:
        p.error("--cloth-pool-size must be >= 1")
    if args.batch_size is not None and args.cloth_pool_size is not None and args.cloth_pool_size < args.batch_size:
        p.error("--cloth-pool-size must be >= --batch-size")
    eff_check_bs = args.batch_size if args.batch_size is not None else 8
    eff_check_cps = args.cloth_pool_size if args.cloth_pool_size is not None else 12
    if eff_check_cps < eff_check_bs:
        p.error(f"cloth pool size ({eff_check_cps}) must be >= batch size ({eff_check_bs})")
    if args.synthetic_every < 0 or (args.synthetic_every > 0 and args.synthetic_pool_size < eff_check_bs):
        p.error("invalid synthetic-every or synthetic-pool-size (< batch_size)")
    if args.synthetic_overshoot_multiplier is not None and (
        args.synthetic_budget_policy is not None or args.synthetic_topology_policy is not None
    ):
        p.error("--synthetic-overshoot-multiplier is mutually exclusive with --synthetic-budget-policy and --synthetic-topology-policy")
    if args.synthetic_overshoot_multiplier is not None:
        if args.synthetic_every <= 0:
            p.error("--synthetic-overshoot-multiplier requires --synthetic-every > 0")
        if not (math.isfinite(args.synthetic_overshoot_multiplier) and args.synthetic_overshoot_multiplier >= 1.0):
            p.error("--synthetic-overshoot-multiplier must be finite and >= 1.0")
    if args.synthetic_budget_policy is not None and args.synthetic_every <= 0:
        p.error("--synthetic-budget-policy requires --synthetic-every > 0")
    if args.synthetic_topology_policy is not None and args.synthetic_every <= 0:
        p.error("--synthetic-topology-policy requires --synthetic-every > 0")

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if (
        any((out / n).exists() for n in ("meta.json", "train.jsonl", "attempts.jsonl", "summary.json", "checkpoint.pt"))
        or any(out.glob("weights_*.pt"))
    ):
        p.error("use a fresh --out directory for every run")

    sys.path.insert(0, str(OFFICIAL_ROOT))
    validate_source()
    if sha(OFFICIAL_ROOT / "train.yaml") != PINS["train_yaml_sha256"]:
        raise ValueError("unexpected training config")

    from nedo.config import resolve_device
    from nedo.train import load_train_config
    from nedo.train.pool import EpisodePool
    from nedo.train.runner import GraphedOptimizers, contact_scale, learning_rate

    cfg = load_train_config(OFFICIAL_ROOT / "train.yaml")
    cfg = replace(cfg, seed=args.seed)
    cfg = _configure_curriculum(cfg, args.curriculum, args.steps, args.lr, args.min_lr)
    batch_size = int(cfg.train.batch_size if args.batch_size is None else args.batch_size)
    cloth_pool_size = int(cfg.train.pool_size if args.cloth_pool_size is None else args.cloth_pool_size)
    if not 1 <= batch_size <= cloth_pool_size:
        p.error(f"batch_size ({batch_size}) must satisfy 1 <= batch_size <= cloth_pool_size ({cloth_pool_size})")
    if args.synthetic_every > 0 and args.synthetic_pool_size < batch_size:
        p.error(
            f"synthetic_pool_size ({args.synthetic_pool_size}) must be >= batch_size ({batch_size})"
        )
    cfg = replace(cfg, train=replace(cfg.train, batch_size=batch_size, pool_size=cloth_pool_size))

    model_cfg: dict[str, Any] = {
        "width": args.width,
        "n_vecs": args.n_vecs,
        "depth": args.depth,
        "two_hop": not args.no_two_hop,
        "local_scale_mode": args.local_scale_mode,
        "local_scale_cap": args.local_scale_cap,
        "dir_cap": args.dir_cap,
        "initial_scale": 1e-4,
        "post_rms": True,
    }

    is_recovery = args.synthetic_overshoot_multiplier is not None
    is_topology = args.synthetic_topology_policy is not None
    is_budget = args.synthetic_budget_policy is not None and not is_topology
    eff_budget_policy = (
        args.synthetic_budget_policy
        if args.synthetic_budget_policy is not None
        else (stet.BUDGET_POLICY_RANDOM if is_topology else None)
    )
    if is_topology:
        active_protocol = TOPOLOGY_PROTOCOL
        active_schema = TOPOLOGY_TRAINING_SCHEMA
    elif is_budget:
        active_protocol = BUDGET_PROTOCOL
        active_schema = BUDGET_TRAINING_SCHEMA
    elif is_recovery:
        active_protocol = RECOVERY_PROTOCOL
        active_schema = RECOVERY_TRAINING_SCHEMA
    else:
        active_protocol = PROTOCOL
        active_schema = TRAINING_SCHEMA
    if args.synthetic_every == 0:
        training_domain = "cloth_only"
    elif is_topology:
        training_domain = (
            f"cloth_plus_synthetic_tet_1of{args.synthetic_every}_budget_{eff_budget_policy}"
            f"_topology_{args.synthetic_topology_policy}"
        )
    elif is_budget:
        training_domain = f"cloth_plus_synthetic_tet_1of{args.synthetic_every}_budget_{args.synthetic_budget_policy}"
    elif is_recovery:
        mult = float(args.synthetic_overshoot_multiplier)
        mult_tag = str(int(mult)) if mult.is_integer() else str(mult).replace(".", "p")
        training_domain = f"cloth_plus_synthetic_tet_1of{args.synthetic_every}_overshoot_x{mult_tag}"
    else:
        training_domain = f"cloth_plus_synthetic_tet_1of{args.synthetic_every}"

    provenance: dict[str, Any] = {
        "protocol": active_protocol,
        "official_registered_recipe": False,
        "training_domain": training_domain,
        "unseen_tet_claim_allowed": args.synthetic_every == 0,
        "batch_size": int(cfg.train.batch_size),
        "cloth_pool_size": int(cfg.train.pool_size),
        "synthetic_every": int(args.synthetic_every),
        "synthetic_pool_size": int(args.synthetic_pool_size) if args.synthetic_every > 0 else 0,
        "synthetic_tag": args.synthetic_tag if args.synthetic_every > 0 else None,
        "synthetic_generator_spec": stet.generator_spec(
            args.synthetic_overshoot_multiplier,
            budget_policy=eff_budget_policy,
            topology_policy=args.synthetic_topology_policy,
        )
        if args.synthetic_every > 0
        else None,
        "synthetic_generator_sha256": sha(Path(stet.__file__)),
        "sampling": args.sampling,
        "source_sha256": PINS["source_sha256"],
        "sampler_sha256": sha(REPO_ROOT / "research/official_lopt/sampling.py"),
        "prepared_sha256": sha(REPO_ROOT / "research/official_lopt/prepared.py"),
        "trainer_sha256": sha(Path(__file__)),
        "model_source_sha256": sha(REPO_ROOT / "research/official_lopt/models.py"),
        "data_sha256": training_inputs(cfg.data),
        "train_yaml_sha256": PINS["train_yaml_sha256"],
    }
    if is_recovery:
        provenance.update(
            {
                "synthetic_overshoot_multiplier": float(args.synthetic_overshoot_multiplier),
                "synthetic_rng_isolation": "separated_schedule_and_per_slot_episode_v1",
                "synthetic_overshoot_schedule": "exogenous_uniform_once_per_episode_iter_1_to_k_minus_1",
            }
        )
    if is_budget or is_topology:
        provenance.update(
            {
                "synthetic_budget_policy": eff_budget_policy,
                "synthetic_severe_regimes": list(stet.SEVERE_REGIMES),
                "synthetic_severe_budget_k": stet.SEVERE_FIXED_BUDGET_K
                if eff_budget_policy == stet.BUDGET_POLICY_SEVERE_30
                else None,
                "synthetic_rng_isolation": "separated_schedule_and_per_slot_episode_v1",
                "synthetic_raw_budget_draw_preserved": True,
                "synthetic_overshoot_multiplier": None,
                "synthetic_inversion_penalty": False,
            }
        )
    if is_topology:
        provenance.update(
            {
                "synthetic_topology_policy": args.synthetic_topology_policy,
                "synthetic_topology_hash_spec": stet.TOPOLOGY_HASH_SPEC,
                "synthetic_topology_flipped_branch_prob": 0.5
                if args.synthetic_topology_policy == stet.TOPOLOGY_POLICY_SLAB_FLIP_50
                else 0.0,
            }
        )

    device = resolve_device()
    # Exact identical RNG & initialization sequence for both baseline and candidate BEFORE synthetic pool creation
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    network = build_model(args.arch, **model_cfg).to(device).train()
    ema_net = copy.deepcopy(network).eval()
    optimizers = _build_optimizers(network, cfg.train, args.lr)
    optim = GraphedOptimizers(optimizers, network, device, cfg.train.batch_size)
    pool = EpisodePool(cfg, network, device, generator, saved=None, step=0)
    batch = _build_training_batch(network)

    # Independent procedural 3D elastic pool (never touches torch global RNG or cloth generator)
    synth_pool = (
        stet.SyntheticTetPool(
            args.synthetic_pool_size,
            args.seed,
            device,
            initial_scale=float(model_cfg["initial_scale"]),
            tag=args.synthetic_tag,
            separated_rng=(is_recovery or is_budget or is_topology),
            overshoot_multiplier=args.synthetic_overshoot_multiplier,
            budget_policy=eff_budget_policy,
            topology_policy=args.synthetic_topology_policy,
        )
        if args.synthetic_every > 0
        else None
    )

    ema_params = list(ema_net.parameters())
    src_params = list(network.parameters())
    names = {id(t): name for name, t in network.named_parameters()}
    rt = study.runtime()
    study.check_runtime(rt)

    started = time.monotonic()
    meta: dict[str, Any] = {
        "event": "start",
        "schema": active_schema,
        "protocol": active_protocol,
        "provenance": provenance,
        "source_sha256": PINS["source_sha256"],
        "model_source_sha256": provenance["model_source_sha256"],
        "sampling": args.sampling,
        "config": cfg.to_dict(),
        "seed": args.seed,
        "ema_decay": args.ema_decay,
        "log_every": args.log_every,
        "save_every": args.save_every,
        "batch_size": cfg.train.batch_size,
        "pool_size": cfg.train.pool_size,
        "start_resets": pool.resets,
        "optimizer_parameters": {
            kind: [names[id(t)] for group in opt.param_groups for t in group["params"]]
            for kind, opt in optimizers.items()
        },
        "arch": args.arch,
        "model_config": model_cfg,
        "curriculum": args.curriculum,
        "parameters": count_params(network),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device),
        "runtime": rt,
        "sequences": len(pool.dataset),
        "step": 0,
        "total_steps": args.steps,
    }
    print(json.dumps(meta, allow_nan=False), flush=True)
    with (out / "meta.json").open("x") as f:
        json.dump(meta, f, indent=2, allow_nan=False)

    exposure = Exposure()
    book = DomainAccounting(meta)
    opt_graph_captures = 0
    last_opt_graph = None

    with (out / "attempts.jsonl").open("x") as attempts, (out / "train.jsonl").open("x") as windows:
        for step in range(1, args.steps + 1):
            t0 = time.perf_counter()
            scale = contact_scale(cfg, step)
            rate = learning_rate(cfg.train, step)
            optim.set_lr(rate)

            is_synth = synth_pool is not None and (step % args.synthetic_every == 0)

            if not is_synth:
                if args.sampling == SPLIT:
                    selected = scheduled_slots(args.seed, step, len(pool.episodes), cfg.train.batch_size)
                else:
                    selected = torch.randperm(len(pool.episodes), generator=generator)[: cfg.train.batch_size].tolist()
                before = capture_slots(pool, selected)
                exposure_sha256 = exposure.fingerprint(before)
                body_stiffness = cfg.physics.body_contact_stiffness * scale
                cloth_stiffness = cfg.physics.cloth_contact_stiffness * scale
                completed, losses, finite = batch.iterate_and_backward(
                    pool.episodes,
                    selected,
                    body_stiffness=body_stiffness,
                    cloth_stiffness=cloth_stiffness,
                )
                accepted_ids = {index for index, _ in completed}
                for index in selected:
                    if index not in accepted_ids:
                        pool.reset(index, step)

                gradients = [p.grad for p in network.parameters() if p.grad is not None]
                if completed and finite:
                    if not gradients:
                        raise RuntimeError(f"step {step}: optimizer has no gradients")
                    optim.step(gradients, len(selected))
                    _update_ema(ema_params, src_params, args.ema_decay)
                    pool.accept_many(completed, step)
                elif not finite:
                    for index, _ in completed:
                        pool.reset(index, step)

                step_ms = (time.perf_counter() - t0) * 1000.0
                event = step_record(step, before, pool, completed, losses, finite)
                event["domain"] = "cloth"
                event["batch_size"] = len(selected)
                event["exposure_sha256"] = exposure_sha256
                event["step_ms"] = round(step_ms, 4)
                _measure_peak(event, book.window_peak, completed, before)
                del before
                pool.prepare_pending()
            else:
                assert synth_pool is not None
                selected = synth_pool.select(cfg.train.batch_size)
                before_meta = {
                    s: (
                        synth_pool.episodes[s].episode_id,
                        synth_pool.episodes[s].regime,
                        synth_pool.episodes[s].iteration,
                        synth_pool.episodes[s].budget_k,
                    )
                    for s in selected
                }
                recovery_meta = (
                    {
                        s: (
                            synth_pool.episodes[s].slot_ep_seq,
                            synth_pool.episodes[s].overshoot_target_iter,
                        )
                        for s in selected
                    }
                    if is_recovery
                    else None
                )
                budget_meta = (
                    {
                        s: (
                            synth_pool.episodes[s].slot_ep_seq,
                            synth_pool.episodes[s].raw_budget_k,
                            synth_pool.episodes[s].initial_physics_sha256,
                        )
                        for s in selected
                    }
                    if (is_budget or is_topology)
                    else None
                )
                topology_meta = (
                    {
                        s: (
                            synth_pool.episodes[s].connectivity_sha256,
                            synth_pool.episodes[s].topology_flipped_branch,
                            synth_pool.episodes[s].topology_differs_from_kuhn,
                            synth_pool.episodes[s].flipped_cell_fraction,
                            synth_pool.episodes[s].generation_attempt,
                            synth_pool.episodes[s].jitter_accepted,
                        )
                        for s in selected
                    }
                    if is_topology
                    else None
                )
                n_verts = sum(synth_pool.episodes[s].candidate.shape[0] for s in selected)
                n_tets = sum(synth_pool.episodes[s].tets.shape[0] for s in selected)
                exposure_sha256 = synth_pool.fingerprint(selected)

                # Reuse persistent static_grads from batch so p.grad tensor identity never changes
                static_grads = batch._ensure_static_grads()
                overshoot_events: list[dict[str, Any]] = []
                results, _losses, finite = stet.synthetic_iterate_and_backward(
                    network,
                    synth_pool,
                    selected,
                    static_grads=static_grads,
                    overshoot_events_out=overshoot_events if is_recovery else None,
                )
                gradients = [p.grad for p in network.parameters() if p.grad is not None]
                if results and finite:
                    if not gradients:
                        raise RuntimeError(f"step {step}: optimizer has no gradients on synthetic batch")
                    optim.step(gradients, len(selected))
                    _update_ema(ema_params, src_params, args.ema_decay)
                reasons = stet.accept_synthetic_results(
                    synth_pool,
                    selected,
                    results,
                    finite,
                    overshoot_events=overshoot_events if is_recovery else None,
                )
                step_ms = (time.perf_counter() - t0) * 1000.0
                event = _synthetic_step_record(
                    step,
                    selected,
                    before_meta,
                    results,
                    finite,
                    reasons,
                    exposure_sha256,
                    step_ms,
                    n_verts,
                    n_tets,
                    recovery_meta=recovery_meta,
                    overshoot_events=overshoot_events if is_recovery else None,
                    budget_meta=budget_meta,
                    topology_meta=topology_meta,
                )

            if optim._graph is not last_opt_graph and optim._graph is not None:
                opt_graph_captures += 1
                last_opt_graph = optim._graph

            attempts.write(json.dumps(event, separators=(",", ":"), allow_nan=False) + "\n")
            book.add(event)
            if event["anomalies"] or step % args.save_every == 0:
                attempts.flush()

            if step == 1 or step % args.log_every == 0 or step == args.steps:
                elapsed = time.monotonic() - started
                row = {
                    **book.close_window(pool.resets, synth_pool.resets if synth_pool is not None else 0),
                    "lr": rate,
                    "contact_scale": round(scale, 5),
                    "opt_graph_captures": opt_graph_captures,
                    "steps_per_s": round(step / max(elapsed, 1e-3), 1),
                    "seconds": round(elapsed, 2),
                }
                attempts.flush()
                line = json.dumps(row, allow_nan=False)
                windows.write(line + "\n")
                windows.flush()
                print(line, flush=True)

            if step % args.save_every == 0 or step == args.steps:
                _save_domain_payload(
                    out,
                    arch=args.arch,
                    model_config=model_cfg,
                    curriculum=args.curriculum,
                    step=step,
                    network=network,
                    ema_net=ema_net,
                    optimizers=optimizers,
                    pool=pool,
                    batch=batch,
                    generator=generator,
                    provenance=provenance,
                    cfg=cfg,
                    ema_decay=args.ema_decay,
                )

    summary = {
        "arch": args.arch,
        "model_config": model_cfg,
        "curriculum": args.curriculum,
        "parameters": count_params(network),
        "batch_size": int(cfg.train.batch_size),
        "pool_size": int(cfg.train.pool_size),
        "cloth_pool_size": int(cfg.train.pool_size),
        "synthetic_pool_size": int(args.synthetic_pool_size) if args.synthetic_every > 0 else 0,
        "provenance": provenance,
        "opt_graph_captures": opt_graph_captures,
        "cloth_bucket_count": len(batch._buckets),
        **book.summary(synth_pool),
        "sha256": {
            name: sha(out / name)
            for name in ("meta.json", "attempts.jsonl", "train.jsonl", f"weights_{args.steps:06d}.pt")
        },
        "seconds": round(time.monotonic() - started, 2),
        "weights_latest": str(out / "weights_latest.pt"),
    }
    with (out / "summary.json").open("x") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
    print(json.dumps({"event": "execution_complete", **summary}), flush=True)
    if not summary["optimizer_steps"]:
        raise SystemExit("training produced zero optimizer updates")


if __name__ == "__main__":
    main()
