"""Account for each attempted training step. Replay a run with python -m research.official_lopt.training_log DIR."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from research.official_lopt.protocol import parse, sha
from research.official_lopt.sampling import OFFICIAL, SPLIT, compare_exposures, scheduled_slots

SCHEMA = "official-training-v2"
LEGACY = "official-training-v1"
REASONS = ("invalid_proposal", "nonfinite_gradient", "bad_edges", "horizon")


digest = sha


def check_job(folder: Path) -> None:
    """A batch worker may time out after writing some valid-looking artifacts."""
    metadata = folder / "metadata.json"
    exit_file = folder / "exit.json"
    if not metadata.exists() and not exit_file.exists():
        return  # Standalone runs have no cluster wrapper.
    status = parse(exit_file.read_text())
    if status["rc"] != 0 or status["timed_out"] is not False:
        raise ValueError(f"failed batch in {folder}: rc={status['rc']} timed_out={status['timed_out']}")
    if metadata.exists():
        submitted = parse(metadata.read_text())
        if any(submitted[k] != status[k] for k in ("job", "name", "slot")) or status["finished"] < submitted["started"]:
            raise ValueError(f"stale exit record in {folder}")


def capture_slots(pool, selected):
    before = {}
    for i in selected:
        ep = pool.episodes[i]
        before[i] = (ep, ep.state.frame, ep.state.iteration)
    return before


def step_record(step, before, pool, completed, losses, finite):
    """Observe the original EpisodePool without re-running its edge checks or changing its RNG."""
    ids = [index for index, _ in completed]
    values = losses.detach().tolist() if losses is not None else []
    energy = dict(zip(ids, values, strict=True))
    if len(energy) != len(ids) or not energy.keys() <= before.keys():
        raise ValueError("unexpected completed episode IDs")
    reasons = {}
    for slot, (episode, _, _) in before.items():
        if pool.episodes[slot] is episode:
            continue
        if slot not in energy:
            reason = "invalid_proposal"
        elif not finite:
            reason = "nonfinite_gradient"
        # In 5f9e94f, accept_many resets bad edges before finish(). A normal
        # horizon reset happens after finish() advances the frame and clears K.
        elif episode.state.iteration == episode.solver.config.iterations:
            reason = "bad_edges"
        elif episode.state.iteration == 0 and episode.state.frame == episode.sequence.num_steps:
            reason = "horizon"
        else:
            raise ValueError(f"step {step}: unclassified reset for slot {slot}")
        reasons[str(slot)] = reason

    def context(slot):
        ep, frame, iteration = before[slot]
        return [slot, ep.sequence.garment, frame, iteration, ep.solver.config.iterations]

    peak = max(energy, key=energy.__getitem__) if energy else None
    return {
        "step": step,
        "selected": list(before),
        "proposal_energy": [energy.get(i) for i in before],
        "finite_gradient": bool(finite),
        "reset": reasons,
        "peak": context(peak) if peak is not None else None,
        "anomalies": [context(int(i)) for i, reason in reasons.items() if reason != "horizon"],
    }


class Accounting:
    """Bound memory by one reporting window. Keep attempt, update and frame outcomes separate."""

    def __init__(self, meta: dict[str, Any]):
        if (
            not 0 <= meta["step"] < meta["total_steps"]
            or not 0 < meta["batch_size"] <= meta["pool_size"]
            or meta["log_every"] <= 0
            or meta["start_resets"] < 0
        ):
            raise ValueError("invalid training bounds")
        if meta.get("schema") == SCHEMA and meta["sampling"] not in (OFFICIAL,SPLIT):
            raise ValueError("unknown sampling mode")
        self.meta = meta
        self.step = meta["step"]
        self.total: Counter[str] = Counter()
        self.window: Counter[str] = Counter()
        self.energies: list[float] = []
        self.step_means: list[float] = []
        self.peak: dict | None = None
        self.window_peak: dict | None = None

    def add(self, event: dict) -> None:
        step = event["step"]
        slots, values = event["selected"], event["proposal_energy"]
        finite, reasons = event["finite_gradient"], event["reset"]
        if (
            step != self.step + 1
            or step > self.meta["total_steps"]
            or type(finite) is not bool
            or len(slots) != self.meta["batch_size"]
            or len(set(slots)) != len(slots)
            or any(type(i) is not int or not 0 <= i < self.meta["pool_size"] for i in slots)
            or not reasons.keys() <= {str(i) for i in slots}
        ):
            raise ValueError(f"step {step}: invalid attempt or discontinuity")
        if self.meta.get("schema") == SCHEMA:
            if not re.fullmatch("[a-f0-9]{64}", event["exposure_sha256"]):
                raise ValueError("invalid exposure hash")
            if self.meta["sampling"] == SPLIT and slots != scheduled_slots(
                self.meta["seed"],step,self.meta["pool_size"],self.meta["batch_size"]):
                raise ValueError(f"step {step}: wrong batch schedule")
        accepted = []
        proposal = {}
        for slot, value in zip(slots, values, strict=True):
            reason = reasons.get(str(slot))
            if value is None:
                if reason != "invalid_proposal":
                    raise ValueError(f"step {step}: missing proposal without rejection")
                continue
            if not math.isfinite(value):
                raise ValueError(f"step {step}: nonfinite energy escaped proposal validation")
            proposal[slot] = value
            if finite:
                if reason not in (None, "horizon", "bad_edges"):
                    raise ValueError(f"step {step}: inconsistent accepted slot")
                accepted.append(value)
            elif reason != "nonfinite_gradient":
                raise ValueError(f"step {step}: nonfinite gradient without reset")
        if proposal:
            peak = event["peak"]
            if not peak or proposal.get(peak[0]) != max(proposal.values()):
                raise ValueError(f"step {step}: incorrect peak slot")
            value = proposal[peak[0]]
            if self.window_peak is None or value > self.window_peak["energy"]:
                measurement = event["peak_update"]
                rms = measurement["rms"]
                if (
                    measurement["free_vertices"] < 0
                    or (measurement["free_vertices"] == 0) != (rms is None)
                    or (rms is not None and not (math.isfinite(rms) and rms >= 0))
                    or len(measurement["scale_xyz"]) != 3
                    or not all(math.isfinite(s) and s > 0 for s in measurement["scale_xyz"])
                ):
                    raise ValueError(f"step {step}: invalid peak update")
                self.window_peak = {"energy": value, "step": step, "context": peak, "update": measurement}
                if self.peak is None or value > self.peak["energy"]:
                    self.peak = self.window_peak
        if [ctx[0] for ctx in event["anomalies"]] != [int(i) for i, r in reasons.items() if r != "horizon"]:
            raise ValueError(f"step {step}: missing anomaly context")
        if accepted:
            self.step_means.append(math.fsum(accepted) / len(accepted))
            self.energies.extend(accepted)
        self.window.update(reasons.values())
        self.window.update(
            attempts=1,
            selected=len(slots),
            accepted=len(accepted),
            updates=int(bool(accepted)),
            nonfinite_steps=int(not finite),
        )
        self.step = step

    def close_window(self, resets: int) -> dict:
        w = self.window
        if not w["attempts"]:
            raise ValueError("empty training window")
        self.total.update(w)
        if self.meta["start_resets"] + sum(self.total[r] for r in REASONS) != resets:
            raise ValueError(f"step {self.step}: pool resets do not reconcile")
        ordered = sorted(self.energies)
        row = {
            "step": self.step,
            "first_step": self.step - w["attempts"] + 1,
            "selected": w["selected"],
            "accepted": w["accepted"],
            "optimizer_steps": w["updates"],
            "skipped_steps": w["attempts"] - w["updates"],
            "nonfinite_steps": w["nonfinite_steps"],
            "resets": resets,
            "window_resets": {r: w[r] for r in REASONS},
            "loss_mean": math.fsum(self.step_means) / len(self.step_means) if self.step_means else None,
            "energy_per_selected_on_updates": (
                math.fsum(ordered) / (w["updates"] * self.meta["batch_size"]) if w["updates"] else None
            ),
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

    def summary(self) -> dict:
        if self.window or self.step != self.meta["total_steps"] or not self.total["attempts"]:
            raise ValueError("incomplete training segment")
        t = self.total
        issues = [key for key in ("invalid_proposal", "nonfinite_steps", "bad_edges") if t[key]]
        return {
            "schema": self.meta["schema"],
            "execution": "complete",
            "start_step": self.meta["step"],
            "steps": self.step,
            "selected_total": t["selected"],
            "accepted_total": t["accepted"],
            "optimizer_steps": t["updates"],
            "skipped_steps": t["attempts"] - t["updates"],
            "nonfinite_steps": t["nonfinite_steps"],
            "resets": self.meta["start_resets"] + sum(t[r] for r in REASONS),
            "segment_resets": {r: t[r] for r in REASONS},
            "peak_proposal": self.peak,
            "review_reasons": issues,
            "training_status": "review_required" if issues else "no_recorded_rejections",
        }


def audit(folder: Path) -> dict:
    """Replay the full segment, checking window boundaries, totals and artifact hashes."""
    check_job(folder)
    meta = parse((folder / "meta.json").read_text())
    if meta.get("schema") not in (SCHEMA, LEGACY):
        raise ValueError("legacy log has no per-attempt evidence")
    summary = parse((folder / "summary.json").read_text())
    book = Accounting(meta)
    with (folder / "attempts.jsonl").open() as raw, (folder / "train.jsonl").open() as windows:
        for line in raw:
            book.add(parse(line))
            if book.step == 1 or book.step % meta["log_every"] == 0 or book.step == meta["total_steps"]:
                row = parse(windows.readline())
                if any(row[k] != v for k, v in book.close_window(row["resets"]).items()):
                    raise ValueError(f"step {book.step}: window disagrees with attempts")
        if windows.readline():
            raise ValueError("extra training windows")
    expected = book.summary()
    if any(summary[k] != v for k, v in expected.items()):
        raise ValueError("summary disagrees with attempts")
    for key in ("arch", "model_config", "parameters", "curriculum"):
        if summary[key] != meta[key]:
            raise ValueError(f"summary disagrees with metadata: {key}")
        expected[key] = meta[key]
    if meta["schema"] == SCHEMA:
        expected["sampling"] = meta["sampling"]
        for field in ("source_sha256","data_sha256","trainer_sha256","sampler_sha256","train_yaml_sha256"):
            if not re.fullmatch("[a-f0-9]{64}", meta[field]):
                raise ValueError(f"invalid {field}")
            expected[field] = meta[field]
    expected["ema_decay"] = meta["ema_decay"]
    expected["model_source_sha256"] = meta["model_source_sha256"]
    weights = f"weights_{book.step:06d}.pt"
    expected["weights_sha256"] = summary["sha256"][weights]
    if not re.fullmatch("[0-9a-f]{64}", expected["weights_sha256"]):
        raise ValueError("invalid final weight digest")
    expected["weights_verified"] = (folder / weights).is_file()
    for name in ("meta.json", "attempts.jsonl", "train.jsonl", weights):
        path = folder / name
        if name.endswith(".pt") and not path.exists():  # batch-run mirrors lightweight logs only
            continue
        if digest(path) != summary["sha256"][name]:
            raise ValueError(f"artifact changed: {name}")
    return expected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    try:
        parser.add_argument("--pair",type=Path)
        args = parser.parse_args()
        result = audit(args.folder)
        if args.pair:
            other = audit(args.pair)
            if result["schema"] != SCHEMA or other["schema"] != SCHEMA:
                raise ValueError("legacy logs cannot establish equal training exposure")
            with (args.folder/"attempts.jsonl").open() as left, (args.pair/"attempts.jsonl").open() as right:
                result["exposure_comparison"] = compare_exposures(left,right)
            if not result["exposure_comparison"]["same_exposure"]:
                result["review_reasons"].append("different training exposure")
            if other["review_reasons"] or other["start_step"] or not other["weights_verified"]:
                result["review_reasons"].append("paired training requires review")
    except (OSError, KeyError, ValueError, TypeError, AttributeError, IndexError) as exc:
        parser.exit(2, f"training evidence invalid: {exc}\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(1 if result["review_reasons"] or result["start_step"] or not result["weights_verified"] else 0)
