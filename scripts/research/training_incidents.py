"""Index abnormal resets by garment and optimizer step after replaying a complete training segment.

Run with python -m scripts.research.training_incidents RUN. Output is diagnostic,
including non-finite optimizer batches. Counts refer to resets, not exposure rates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from research.official_lopt.protocol import parse
from research.official_lopt.training_log import audit


def incidents(folder: Path) -> dict:
    summary = (folder / "summary.json").read_bytes()
    expected = parse(summary)["sha256"]["attempts.jsonl"]
    training = audit(folder)
    if summary != (folder / "summary.json").read_bytes():
        raise ValueError("summary changed during replay")
    by_garment = defaultdict(Counter)
    counts = Counter()
    events = []
    log = hashlib.sha256()
    with (folder / "attempts.jsonl").open("rb") as stream:
        for line in stream:
            log.update(line)
            row = parse(line)
            for slot, garment, frame, iteration, budget in row["anomalies"]:
                reason = row["reset"][str(slot)]
                if (
                    not isinstance(garment, str)
                    or not garment
                    or any(type(n) is not int for n in (slot, frame, iteration, budget))
                    or frame < 0
                    or not 0 <= iteration < budget
                ):
                    raise ValueError(f"invalid anomaly context at step {row['step']}")
                energy = row["proposal_energy"][row["selected"].index(slot)]
                events.append(
                    dict(
                        step=row["step"],
                        slot=slot,
                        garment=garment,
                        frame=frame,
                        iteration=iteration,
                        budget=budget,
                        reason=reason,
                        proposal_energy=energy,
                    )
                )
                by_garment[garment][reason] += 1
                counts[reason] += 1
    resets = {k: v for k, v in training["segment_resets"].items() if k != "horizon" and v}
    if log.hexdigest() != expected or counts != resets:
        raise ValueError("incident index disagrees with audited attempts")
    return dict(
        training=training,
        attempts_sha256=expected,
        abnormal_resets=len(events),
        by_garment=dict(sorted(by_garment.items())),
        events=events,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    try:
        report = incidents(args.folder)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError, ArithmeticError) as exc:
        parser.exit(2, f"invalid incident evidence: {exc}\n")
    print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))
