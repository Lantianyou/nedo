"""Pool only arms common to both studies, pair initial conditions, keep rollouts separate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from startup_report import compare, contrasts, read


def pool(roots):
    records = {"single": {}, "roll": {}}
    metadata = {"single": {}, "roll": {}}
    seeds = set()
    jobs = []
    hashes = {}
    for root in roots:
        data, configs, job = read(root)
        jobs.append(job["job"])
        for name, rows in data.items():
            group, arm = name.split("_", 1)
            if arm not in ("ls", "raw", "l2", "l5"):
                continue
            d = "roll" if group == "roll" else "single"
            m = configs[name]
            if hashes.setdefault(arm, m["sha256"]) != m["sha256"]:
                raise ValueError("Mismatched backbone")
            config = m["args"]
            seed = config["seed"]
            if (arm, seed) in seeds:
                raise ValueError("Repeated seed")
            seeds.add((arm, seed))
            info = metadata[d].setdefault(arm, m)
            if any(
                config[k] != info["args"][k] for k in ("method", "steps", "variant", "scale", "ks", "frames", "no_sync")
            ):
                raise ValueError("Changed arm")
            for (fam, i, j, k), r in rows.items():
                t = r["telemetry"]
                if arm in ("l2", "l5", "raw"):
                    if any(
                        t[c]
                        for c in (
                            "full_evals",
                            "energy_evals",
                            "line_search_calls",
                            "global_cap_applied",
                            "pcg_iters",
                            "amg_builds",
                            "vcycles",
                            "tier1_escalations",
                        )
                    ):
                        raise ValueError("Unexpected numerical call")
                    extra = {"l2": 2, "l5": 5, "raw": 0}[arm]
                    if not r["failed"] and t["grad_evals"] != k + min(k, extra):
                        raise ValueError("Unexpected gradient count")
                records[d].setdefault(arm, {})[(fam, (seed, i), j, k)] = r
    results = {key: compare(rows, metadata[key], "ls") for key, rows in records.items()}
    effects = contrasts(records["single"], "ls")
    return dict(jobs=jobs, backbones=hashes, results=results, effects=effects)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("roots", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.write_text(json.dumps(pool(args.roots), indent=2, allow_nan=False) + "\n")
