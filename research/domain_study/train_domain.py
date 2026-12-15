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
import json
import math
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
    PROTOCOL,
    RECOVERY_PROTOCOL,
    RECOVERY_TRAINING_SCHEMA,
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


class DomainAccounting:
    """Reconcilable per-step accounting tracking cloth and synthetic_tet domains separately."""

    def __init__(self, meta: dict[str, Any]) -> None:
        self.meta = meta
        self.schema = str(meta["schema"])
        self.protocol = str(meta["protocol"])
        self.is_recovery = self.schema == RECOVERY_TRAINING_SCHEMA
        self.step = int(meta["step"])
        self.synthetic_every = int(meta["provenance"]["synthetic_every"])
        self.batch_size = int(meta["batch_size"])
        self.pool_size = int(meta["pool_size"])
        self.synthetic_pool_size = int(meta["provenance"]["synthetic_pool_size"])
        self.synthetic_tag = str(meta["provenance"].get("synthetic_tag") or "domain-study-v1-tet")
        raw_mult = meta["provenance"].get("synthetic_overshoot_multiplier")
        self.overshoot_multiplier: float | None = float(raw_mult) if raw_mult is not None else None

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
    args = p.parse_args()

    if not args.post_rms or args.local_scale_mode == "none":
        p.error("domain study requires --post-rms with active local scaling")
    if min(args.log_every, args.save_every, args.steps) <= 0 or not 0 <= args.ema_decay < 1:
        p.error("invalid step/interval/ema parameters")
    if args.synthetic_every < 0 or (args.synthetic_every > 0 and args.synthetic_pool_size < 8):
        p.error("invalid synthetic-every or synthetic-pool-size")
    if args.synthetic_overshoot_multiplier is not None:
        if args.synthetic_every <= 0:
            p.error("--synthetic-overshoot-multiplier requires --synthetic-every > 0")
        if not (math.isfinite(args.synthetic_overshoot_multiplier) and args.synthetic_overshoot_multiplier >= 1.0):
            p.error("--synthetic-overshoot-multiplier must be finite and >= 1.0")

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
    active_protocol = RECOVERY_PROTOCOL if is_recovery else PROTOCOL
    active_schema = RECOVERY_TRAINING_SCHEMA if is_recovery else TRAINING_SCHEMA
    if args.synthetic_every == 0:
        training_domain = "cloth_only"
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
        "synthetic_every": int(args.synthetic_every),
        "synthetic_pool_size": int(args.synthetic_pool_size) if args.synthetic_every > 0 else 0,
        "synthetic_tag": args.synthetic_tag if args.synthetic_every > 0 else None,
        "synthetic_generator_spec": stet.generator_spec(args.synthetic_overshoot_multiplier)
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
            separated_rng=is_recovery,
            overshoot_multiplier=args.synthetic_overshoot_multiplier,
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
