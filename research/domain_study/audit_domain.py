"""Independent auditor for domain-training-v1 training runs and paired baseline/candidate trajectories."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

from research.domain_study import (
    BUDGET_PROTOCOL,
    BUDGET_TRAINING_SCHEMA,
    PROTOCOL,
    RECOVERY_PROTOCOL,
    RECOVERY_TRAINING_SCHEMA,
    TRAINING_SCHEMA,
)
from research.domain_study import synthetic_tet as stet
from research.domain_study.train_domain import DomainAccounting
from research.official_lopt import recipe
from research.official_lopt.protocol import PINS, parse, sha
from research.official_lopt.training_log import check_job
from scripts.cluster.preflight import digest


def check_domain_schedule(folder: Path, steps: int) -> None:
    """Independently verify global-step cosine LR and linear contact ramp schedules."""
    train = recipe.config(0, steps)["train"]
    start, end = train["lr_schedule"]
    with (folder / "train.jsonl").open() as stream:
        for line in stream:
            row = parse(line)
            step = row["step"]
            fraction = 0.5 * (1.0 - math.cos(math.pi * (step / steps)))
            rate = start["rate"] + fraction * (end["rate"] - start["rate"])
            initial = train["contact_scale_start"]
            scale = initial + min(1.0, step / train["contact_ramp_steps"]) * (1.0 - initial)
            if not math.isclose(rate, row["lr"], rel_tol=1e-12) or row["contact_scale"] != round(scale, 5):
                raise ValueError(f"wrong learning or contact schedule at step {step}")


def audit_domain_run(
    folder: Path,
    *,
    expected_arch: str | None = None,
    expected_seed: int | None = None,
    expected_steps: int | None = None,
    expected_batch_size: int | None = None,
    expected_cloth_pool_size: int | None = None,
    expected_synthetic_every: int | None = None,
    expected_synthetic_pool_size: int | None = None,
    expected_overshoot_multiplier: float | None = None,
    expected_budget_policy: str | None = None,
    expected_ema_decay: float | None = None,
    verify_physical_hashes: bool = True,
    episode_sig_cache: dict[tuple[int, str, int, int], tuple[str, int, str]] | None = None,
) -> dict[str, Any]:
    """Replay every attempt line, reconcile train.jsonl/summary.json, and verify hashes & schedules."""
    check_job(folder)
    meta = parse((folder / "meta.json").read_text())
    schema = meta.get("schema")
    protocol = meta.get("protocol")
    valid_pairs = {
        (TRAINING_SCHEMA, PROTOCOL),
        (RECOVERY_TRAINING_SCHEMA, RECOVERY_PROTOCOL),
        (BUDGET_TRAINING_SCHEMA, BUDGET_PROTOCOL),
    }
    if (schema, protocol) not in valid_pairs:
        raise ValueError(f"unexpected schema/protocol in {folder}: {schema!r}/{protocol!r}")
    prov = meta["provenance"]
    if prov.get("official_registered_recipe") is not False:
        raise ValueError(f"{schema} must explicitly declare official_registered_recipe=False")
    if prov.get("source_sha256") != PINS["source_sha256"]:
        raise ValueError("official source_sha256 mismatch")
    if int(prov.get("synthetic_every", 0)) > 0 and prov.get("unseen_tet_claim_allowed") is not False:
        raise ValueError("mixed-domain run must explicitly declare unseen_tet_claim_allowed=False")

    batch_size = meta.get("batch_size")
    pool_size = meta.get("pool_size")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError(f"invalid meta batch_size: {batch_size!r}")
    if type(pool_size) is not int or pool_size < batch_size:
        raise ValueError(f"invalid meta pool_size: {pool_size!r} for batch_size={batch_size}")
    synth_every = prov.get("synthetic_every", 0)
    synth_pool_size = prov.get("synthetic_pool_size", 0)
    if type(synth_every) is not int or synth_every < 0:
        raise ValueError(f"invalid provenance synthetic_every: {synth_every!r}")
    if type(synth_pool_size) is not int or synth_pool_size < 0:
        raise ValueError(f"invalid provenance synthetic_pool_size: {synth_pool_size!r}")
    if synth_every > 0 and synth_pool_size < batch_size:
        raise ValueError(f"synthetic_pool_size ({synth_pool_size}) must be >= batch_size ({batch_size})")
    if synth_every == 0 and synth_pool_size != 0:
        raise ValueError(f"all-cloth run must have synthetic_pool_size=0, got {synth_pool_size}")

    # Provenance batch_size / cloth_pool_size strict check with legacy B8/P12 compatibility
    if "batch_size" in prov:
        if type(prov["batch_size"]) is not int or prov["batch_size"] != batch_size:
            raise ValueError(f"provenance batch_size mismatch: {prov['batch_size']!r} != {batch_size}")
    elif batch_size != 8:
        raise ValueError(f"non-default batch_size={batch_size} must be explicitly recorded in provenance")
    if "cloth_pool_size" in prov:
        if type(prov["cloth_pool_size"]) is not int or prov["cloth_pool_size"] != pool_size:
            raise ValueError(f"provenance cloth_pool_size mismatch: {prov['cloth_pool_size']!r} != {pool_size}")
    elif pool_size != 12:
        raise ValueError(f"non-default cloth_pool_size={pool_size} must be explicitly recorded in provenance")

    cfg_train = meta.get("config", {}).get("train") if isinstance(meta.get("config"), dict) else None
    if isinstance(cfg_train, dict):
        if cfg_train.get("batch_size") != batch_size:
            raise ValueError(f"config.train.batch_size mismatch: {cfg_train.get('batch_size')!r} != {batch_size}")
        if cfg_train.get("pool_size") != pool_size:
            raise ValueError(f"config.train.pool_size mismatch: {cfg_train.get('pool_size')!r} != {pool_size}")
        if cfg_train.get("steps") != meta["total_steps"]:
            raise ValueError(f"config.train.steps mismatch: {cfg_train.get('steps')!r} != {meta['total_steps']}")

    if expected_arch is not None and meta["arch"] != expected_arch:
        raise ValueError(f"arch mismatch: {meta['arch']} != {expected_arch}")
    if expected_seed is not None and meta["seed"] != expected_seed:
        raise ValueError(f"seed mismatch: {meta['seed']} != {expected_seed}")
    if expected_steps is not None and meta["total_steps"] != expected_steps:
        raise ValueError(f"steps mismatch: {meta['total_steps']} != {expected_steps}")
    if expected_batch_size is not None and batch_size != expected_batch_size:
        raise ValueError(f"batch_size mismatch: {batch_size} != {expected_batch_size}")
    if expected_cloth_pool_size is not None and pool_size != expected_cloth_pool_size:
        raise ValueError(f"cloth_pool_size mismatch: {pool_size} != {expected_cloth_pool_size}")
    if expected_synthetic_every is not None and synth_every != expected_synthetic_every:
        raise ValueError(f"synthetic_every mismatch: {synth_every} != {expected_synthetic_every}")
    if expected_synthetic_pool_size is not None and synth_pool_size != expected_synthetic_pool_size:
        raise ValueError(f"synthetic_pool_size mismatch: {synth_pool_size} != {expected_synthetic_pool_size}")
    if expected_overshoot_multiplier is not None:
        if schema != RECOVERY_TRAINING_SCHEMA:
            raise ValueError(f"expected {RECOVERY_TRAINING_SCHEMA} for overshoot multiplier check, got {schema!r}")
        actual_mult = prov.get("synthetic_overshoot_multiplier")
        if actual_mult is None or not math.isclose(float(actual_mult), expected_overshoot_multiplier, rel_tol=0.0, abs_tol=0.0):
            raise ValueError(f"overshoot_multiplier mismatch: {actual_mult!r} != {expected_overshoot_multiplier!r}")
    if schema == BUDGET_TRAINING_SCHEMA:
        if prov.get("synthetic_overshoot_multiplier") is not None:
            raise ValueError("v3 budget-allocation run must not set synthetic_overshoot_multiplier")
        if prov.get("synthetic_inversion_penalty") is not False:
            raise ValueError("v3 budget-allocation run must explicitly declare synthetic_inversion_penalty=False")
        if prov.get("synthetic_raw_budget_draw_preserved") is not True:
            raise ValueError("v3 budget-allocation run must preserve raw_budget_k draw")
    if expected_budget_policy is not None:
        if schema != BUDGET_TRAINING_SCHEMA:
            raise ValueError(f"expected {BUDGET_TRAINING_SCHEMA} for budget_policy check, got {schema!r}")
        actual_policy = prov.get("synthetic_budget_policy")
        if actual_policy != expected_budget_policy:
            raise ValueError(f"budget_policy mismatch: {actual_policy!r} != {expected_budget_policy!r}")
    ema_val = float(meta["ema_decay"])
    if not (math.isfinite(ema_val) and 0.0 <= ema_val < 1.0):
        raise ValueError(f"invalid meta ema_decay: {meta['ema_decay']!r}")
    if expected_ema_decay is not None and not math.isclose(ema_val, expected_ema_decay, rel_tol=0.0, abs_tol=0.0):
        raise ValueError(f"ema_decay mismatch: {meta['ema_decay']} != {expected_ema_decay}")

    summary = parse((folder / "summary.json").read_text())
    if summary.get("provenance") != prov:
        raise ValueError("summary provenance disagrees with meta.json")
    for s_key, exp_val in (
        ("batch_size", batch_size),
        ("pool_size", pool_size),
        ("cloth_pool_size", pool_size),
        ("synthetic_pool_size", synth_pool_size),
    ):
        if s_key in summary and (type(summary[s_key]) is not int or summary[s_key] != exp_val):
            raise ValueError(f"summary {s_key} mismatch: {summary[s_key]!r} != {exp_val}")
    book = DomainAccounting(meta)

    with (folder / "attempts.jsonl").open() as raw, (folder / "train.jsonl").open() as windows:
        for line in raw:
            book.add(parse(line))
            if book.step == 1 or book.step % meta["log_every"] == 0 or book.step == meta["total_steps"]:
                row = parse(windows.readline())
                expected_row = book.close_window(row["cloth_resets"], row["synthetic_resets"])
                for k, v in expected_row.items():
                    if row[k] != v:
                        raise ValueError(f"step {book.step}: window field {k} disagrees with attempts ({row[k]} != {v})")
        if windows.readline():
            raise ValueError("extra training windows in train.jsonl")

    check_domain_schedule(folder, meta["total_steps"])

    expected = book.summary()
    for key in (
        "schema",
        "protocol",
        "execution",
        "start_step",
        "steps",
        "selected_total",
        "accepted_total",
        "optimizer_steps",
        "skipped_steps",
        "nonfinite_steps",
        "resets",
        "segment_resets",
        "peak_proposal",
        "review_reasons",
        "training_status",
    ):
        if summary[key] != expected[key]:
            raise ValueError(f"summary disagrees with attempts on {key}: {summary[key]} != {expected[key]}")

    for dom in ("cloth", "synthetic_tet"):
        for k, v in expected[dom].items():
            if isinstance(v, float):
                if not math.isclose(summary[dom][k], v, rel_tol=1e-9, abs_tol=1e-4):
                    raise ValueError(f"summary.{dom}.{k} mismatch: {summary[dom][k]} != {v}")
            elif summary[dom][k] != v:
                raise ValueError(f"summary.{dom}.{k} mismatch: {summary[dom][k]} != {v}")

    weights_name = f"weights_{book.step:06d}.pt"
    weights_sha = summary["sha256"][weights_name]
    if not re.fullmatch("[0-9a-f]{64}", weights_sha):
        raise ValueError("invalid final weights sha256")

    for name in ("meta.json", "attempts.jsonl", "train.jsonl", weights_name):
        p = folder / name
        if name.endswith(".pt") and not p.exists():
            continue
        if sha(p) != summary["sha256"][name]:
            raise ValueError(f"artifact sha256 mismatch: {name}")

    expected["arch"] = meta["arch"]
    expected["seed"] = meta["seed"]
    expected["model_config"] = meta["model_config"]
    expected["parameters"] = meta["parameters"]
    expected["batch_size"] = batch_size
    expected["pool_size"] = pool_size
    expected["cloth_pool_size"] = pool_size
    expected["synthetic_pool_size"] = synth_pool_size
    expected["ema_decay"] = meta["ema_decay"]
    expected["provenance"] = prov
    expected["weights_sha256"] = weights_sha
    expected["weights_verified"] = (folder / weights_name).is_file()
    expected["seconds"] = summary["seconds"]
    expected["opt_graph_captures"] = summary.get("opt_graph_captures")
    expected["cloth_bucket_count"] = summary.get("cloth_bucket_count")
    if "episodes_created" in summary["synthetic_tet"]:
        expected["synthetic_tet"]["episodes_created"] = summary["synthetic_tet"]["episodes_created"]
        expected["synthetic_tet"]["regime_counts"] = summary["synthetic_tet"]["regime_counts"]
    expected["physical_hashes_verified_episodes"] = 0
    expected["physical_hashes_all_matched"] = None
    if schema == BUDGET_TRAINING_SCHEMA and verify_physical_hashes:
        seed_int = int(meta["seed"])
        tag_str = str(prov["synthetic_tag"])
        cache = episode_sig_cache if episode_sig_cache is not None else {}
        for (slot, seq), (regime, raw_bk, _eff_bk, phys_sha) in sorted(book.budget_episodes.items()):
            ckey = (seed_int, tag_str, slot, seq)
            sig = cache.get(ckey)
            if sig is None:
                sig = stet.regenerate_episode_signature(seed_int, slot, seq, tag_str)
                cache[ckey] = sig
            exp_regime, exp_raw_bk, exp_phys_sha = sig
            if (regime, raw_bk, phys_sha) != (exp_regime, exp_raw_bk, exp_phys_sha):
                raise ValueError(
                    f"regenerated physical episode mismatch for (seed={seed_int}, slot={slot}, seq={seq}): "
                    f"logged=({regime}, {raw_bk}, {phys_sha[:12]}) vs expected=({exp_regime}, {exp_raw_bk}, {exp_phys_sha[:12]})"
                )
        expected["physical_hashes_verified_episodes"] = len(book.budget_episodes)
        expected["physical_hashes_all_matched"] = True
    return expected


def compare_pair_trajectories(baseline_dir: Path, candidate_dir: Path) -> dict[str, Any]:
    """Compare paired baseline/control and candidate per-step exposure, schedules, draws, and divergence."""
    shared_cloth_steps = 0
    same_cloth_selected = 0
    same_cloth_exposure = 0
    first_cloth_exposure_diff = None
    first_cloth_reset_diff = None
    diff_cloth_resets = 0
    shared_synth_steps = 0
    same_synth_selected = 0
    same_synth_exposure = 0
    same_synth_physical_input = 0
    same_synth_draws_pre_overshoot = True
    first_synth_step_input_match = None
    first_synth_step_physical_input_match = None
    first_synth_exposure_diff = None
    first_synth_physical_input_diff = None
    first_overshoot_step = None
    first_budget_divergence_step = None
    synth_steps_in_candidate = 0
    pre_first_synth_identical = True
    pre_first_overshoot_schedule_match = True
    pre_first_overshoot_max_energy_rel_diff = 0.0
    pre_first_budget_div_schedule_match = True
    pre_first_budget_div_max_energy_rel_diff = 0.0
    base_episodes: dict[tuple[int, int], tuple[str, int, str]] = {}
    cand_episodes: dict[tuple[int, int], tuple[str, int, str]] = {}

    with (baseline_dir / "attempts.jsonl").open() as lb, (candidate_dir / "attempts.jsonl").open() as lc:
        for line_b, line_c in zip(lb, lc, strict=True):
            eb = parse(line_b)
            ec = parse(line_c)
            if eb["step"] != ec["step"]:
                raise ValueError("step misalignment between paired runs")
            step = eb["step"]
            if ec["domain"] == "synthetic_tet":
                synth_steps_in_candidate += 1
                if eb["domain"] == "synthetic_tet":
                    shared_synth_steps += 1
                    if eb["selected"] == ec["selected"]:
                        same_synth_selected += 1
                    else:
                        if first_overshoot_step is None:
                            pre_first_overshoot_schedule_match = False
                        if first_budget_divergence_step is None:
                            pre_first_budget_div_schedule_match = False
                    sb = eb.get("synthetic_stats") or {}
                    sc = ec.get("synthetic_stats") or {}
                    ev_c = sc.get("overshoot_events") or []
                    has_exposed_now = any(bool(ev.get("exposed")) for ev in ev_c)
                    if has_exposed_now and first_overshoot_step is None:
                        first_overshoot_step = step
                    pb = sb.get("physical_input_sha256")
                    pc = sc.get("physical_input_sha256")
                    if pb is not None and pc is not None:
                        if shared_synth_steps == 1:
                            first_synth_step_physical_input_match = pb == pc
                        if pb == pc:
                            same_synth_physical_input += 1
                        elif first_synth_physical_input_diff is None:
                            first_synth_physical_input_diff = step
                        for slot, seq, reg, rbk, psha in zip(
                            eb["selected"],
                            sb["slot_episode_seqs"],
                            sb["regimes"],
                            sb["raw_budget_ks"],
                            sb["initial_physics_sha256s"],
                            strict=True,
                        ):
                            base_episodes.setdefault((int(slot), int(seq)), (str(reg), int(rbk), str(psha)))
                        for slot, seq, reg, rbk, psha in zip(
                            ec["selected"],
                            sc["slot_episode_seqs"],
                            sc["regimes"],
                            sc["raw_budget_ks"],
                            sc["initial_physics_sha256s"],
                            strict=True,
                        ):
                            cand_episodes.setdefault((int(slot), int(seq)), (str(reg), int(rbk), str(psha)))
                        if first_budget_divergence_step is None and (
                            sb.get("slot_episode_seqs") != sc.get("slot_episode_seqs")
                            or sb.get("iterations") != sc.get("iterations")
                            or pb != pc
                        ):
                            first_budget_divergence_step = step
                    if shared_synth_steps == 1:
                        first_synth_step_input_match = eb["exposure_sha256"] == ec["exposure_sha256"]
                    if eb["exposure_sha256"] == ec["exposure_sha256"]:
                        same_synth_exposure += 1
                    elif first_synth_exposure_diff is None:
                        first_synth_exposure_diff = step
                    if first_overshoot_step is None:
                        for key in ("slot_episode_seqs", "iterations", "budget_ks", "overshoot_target_iters"):
                            if sb.get(key) != sc.get(key):
                                same_synth_draws_pre_overshoot = False
                        if eb["reset"] != ec["reset"]:
                            pre_first_overshoot_schedule_match = False
                        for vb, vc in zip(eb["proposal_energy"], ec["proposal_energy"], strict=True):
                            if vb is not None and vc is not None:
                                rel = abs(vb - vc) / max(abs(vb), abs(vc), 1e-12)
                                pre_first_overshoot_max_energy_rel_diff = max(pre_first_overshoot_max_energy_rel_diff, rel)
                    if pb is not None and pc is not None and first_budget_divergence_step is None:
                        for vb, vc in zip(eb["proposal_energy"], ec["proposal_energy"], strict=True):
                            if vb is not None and vc is not None:
                                rel = abs(vb - vc) / max(abs(vb), abs(vc), 1e-12)
                                pre_first_budget_div_max_energy_rel_diff = max(
                                    pre_first_budget_div_max_energy_rel_diff, rel
                                )
                        # If resets differ on this step (e.g., control hits raw horizon while candidate continues to 30),
                        # the NEXT step is where inputs diverge; record this step if reset already differed.
                        if eb["reset"] != ec["reset"]:
                            first_budget_divergence_step = step
                continue

            shared_cloth_steps += 1
            if eb["selected"] == ec["selected"]:
                same_cloth_selected += 1
            else:
                if first_overshoot_step is None:
                    pre_first_overshoot_schedule_match = False
                if first_budget_divergence_step is None:
                    pre_first_budget_div_schedule_match = False
            if eb["exposure_sha256"] == ec["exposure_sha256"]:
                same_cloth_exposure += 1
            else:
                if first_cloth_exposure_diff is None:
                    first_cloth_exposure_diff = step
                if synth_steps_in_candidate == 0:
                    pre_first_synth_identical = False
                if first_overshoot_step is None:
                    pre_first_overshoot_schedule_match = False
                if first_budget_divergence_step is None:
                    pre_first_budget_div_schedule_match = False
            if first_overshoot_step is None:
                if eb["reset"] != ec["reset"]:
                    pre_first_overshoot_schedule_match = False
                for vb, vc in zip(eb["proposal_energy"], ec["proposal_energy"], strict=True):
                    if vb is not None and vc is not None:
                        rel = abs(vb - vc) / max(abs(vb), abs(vc), 1e-12)
                        pre_first_overshoot_max_energy_rel_diff = max(pre_first_overshoot_max_energy_rel_diff, rel)
            if first_budget_divergence_step is None:
                if eb["reset"] != ec["reset"]:
                    pre_first_budget_div_schedule_match = False
                for vb, vc in zip(eb["proposal_energy"], ec["proposal_energy"], strict=True):
                    if vb is not None and vc is not None:
                        rel = abs(vb - vc) / max(abs(vb), abs(vc), 1e-12)
                        pre_first_budget_div_max_energy_rel_diff = max(
                            pre_first_budget_div_max_energy_rel_diff, rel
                        )
            if eb["reset"] != ec["reset"]:
                diff_cloth_resets += 1
                if first_cloth_reset_diff is None:
                    first_cloth_reset_diff = step

    shared_ep_keys = sorted(set(base_episodes) & set(cand_episodes))
    shared_ep_identical = (
        all(base_episodes[k] == cand_episodes[k] for k in shared_ep_keys) if shared_ep_keys else None
    )

    return {
        "shared_cloth_steps": shared_cloth_steps,
        "shared_synthetic_steps": shared_synth_steps,
        "synthetic_steps_in_candidate": synth_steps_in_candidate,
        "same_cloth_selected_steps": same_cloth_selected,
        "same_synth_selected_steps": same_synth_selected,
        "same_cloth_exposure_steps": same_cloth_exposure,
        "different_cloth_exposure_steps": shared_cloth_steps - same_cloth_exposure,
        "same_synth_exposure_steps": same_synth_exposure,
        "different_synth_exposure_steps": shared_synth_steps - same_synth_exposure,
        "same_synth_physical_input_steps": same_synth_physical_input,
        "first_synthetic_step_input_fingerprint_match": first_synth_step_input_match,
        "first_synthetic_step_physical_input_match": first_synth_step_physical_input_match,
        "first_overshoot_step": first_overshoot_step,
        "first_budget_divergence_step": first_budget_divergence_step,
        "first_synth_exposure_diff_step": first_synth_exposure_diff,
        "first_synth_physical_input_diff_step": first_synth_physical_input_diff,
        "first_cloth_exposure_diff_step": first_cloth_exposure_diff,
        "different_cloth_reset_steps": diff_cloth_resets,
        "first_cloth_reset_diff_step": first_cloth_reset_diff,
        "pre_first_synthetic_cloth_steps_identical": pre_first_synth_identical,
        "pre_first_overshoot_schedule_and_draws_match": bool(
            pre_first_overshoot_schedule_match and same_synth_draws_pre_overshoot
        ),
        "pre_first_overshoot_max_energy_rel_diff": pre_first_overshoot_max_energy_rel_diff,
        "pre_first_budget_divergence_schedule_and_physics_match": bool(pre_first_budget_div_schedule_match)
        if shared_ep_keys
        else None,
        "pre_first_budget_divergence_max_energy_rel_diff": pre_first_budget_div_max_energy_rel_diff
        if shared_ep_keys
        else None,
        "shared_episodes_count": len(shared_ep_keys),
        "shared_episodes_all_physics_and_raw_budget_identical": shared_ep_identical,
        "input_fingerprint_note": "cloth exposure_sha256 hashes immutable inputs; synthetic physical_input_sha256 hashes immutable per-(seed,slot,seq) initial physics + raw K draw independent of effective budget_k",
        "baseline_meta_digest": digest(parse((baseline_dir / "meta.json").read_text())),
        "candidate_meta_digest": digest(parse((candidate_dir / "meta.json").read_text())),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--pair", type=Path, default=None, help="optional candidate dir to compare against baseline folder")
    p.add_argument("--expected-batch-size", type=int, default=None)
    p.add_argument("--expected-cloth-pool-size", type=int, default=None)
    p.add_argument("--expected-synthetic-pool-size", type=int, default=None)
    p.add_argument("--expected-ema-decay", type=float, default=None)
    args = p.parse_args()
    out = audit_domain_run(
        args.folder,
        expected_batch_size=args.expected_batch_size,
        expected_cloth_pool_size=args.expected_cloth_pool_size,
        expected_synthetic_pool_size=args.expected_synthetic_pool_size,
        expected_ema_decay=args.expected_ema_decay,
    )
    if args.pair is not None:
        out["pair_audit"] = audit_domain_run(args.pair)
        out["trajectory_comparison"] = compare_pair_trajectories(args.folder, args.pair)
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
