"""Aggregate Rung 0/1/2/3/4 evaluation JSONL & CSV outputs into clean canonical tables for external visualization."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def merge_jsonl_to_csv(pattern_dir: Path, glob_pat: str, out_jsonl: Path, out_csv: Path, dedup_keys: tuple[str, ...]):
    rows = []
    seen = {}
    for p in sorted(pattern_dir.rglob(glob_pat)):
        if p.resolve() == out_jsonl.resolve():
            continue
        for line in p.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            key = tuple(rec.get(k) for k in dedup_keys)
            seen[key] = rec
    rows = list(seen.values())
    if not rows:
        return 0
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    fieldnames = list(dict.fromkeys(k for r in rows for k in r.keys()))
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default="outputs/foundation")
    args = parser.parse_args()
    root = Path(args.root)
    tables = root / "tables"
    tables.mkdir(parents=True, exist_ok=True)

    n_sum = merge_jsonl_to_csv(
        root, "summary_*.jsonl",
        tables / "all_crucible_summary.jsonl",
        tables / "all_crucible_summary.csv",
        dedup_keys=("model", "scene", "K"),
    )
    n_prof = merge_jsonl_to_csv(
        root, "iter_profiles_*.jsonl",
        tables / "all_iter_profiles.jsonl",
        tables / "all_iter_profiles.csv",
        dedup_keys=("model", "scene", "frame", "iter", "K"),
    )
    n_found = merge_jsonl_to_csv(
        root, "foundation_eval_*.jsonl",
        tables / "all_foundation_eval.jsonl",
        tables / "all_foundation_eval.csv",
        dedup_keys=("model", "family", "scene", "K"),
    )
    n_cloth = merge_jsonl_to_csv(
        root, "cloth_suite_*.jsonl",
        tables / "all_cloth_suite.jsonl",
        tables / "all_cloth_suite.csv",
        dedup_keys=("model", "scene", "K"),
    )
    print(
        f"Aggregated {n_sum} summary, {n_prof} iter_profile, {n_found} foundation_eval, "
        f"and {n_cloth} cloth_suite rows into {tables}"
    )


if __name__ == "__main__":
    main()
