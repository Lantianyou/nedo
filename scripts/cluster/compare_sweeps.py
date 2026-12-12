"""Compare fresh, complete repetitions of a fixed sweep. First job is the timing control."""

from __future__ import annotations

import argparse
import json
import math

import sweep
from preflight import digest


def read_run(job):
    path = sweep.location(job)
    spec = json.loads((path / "plan.json").read_text())
    data = json.loads((path / "summary.json").read_text())
    tasks = sweep.task_list(spec)
    points = data["results"]
    if (
        job != digest(tasks)
        or data["job"] != job
        or data["status"] != "complete"
        or not tasks
        or len(points) != len(tasks)
        or not math.isfinite(data["wall_s"])
        or data["wall_s"] <= 0
    ):
        raise ValueError(f"Invalid or incomplete sweep {job}")
    rows = {}
    for task, point in zip(tasks, points, strict=True):
        sweep.validate(task, point)
        if point["cached"]:
            raise ValueError(f"Cached result in {job}. Set a unique --replicate for timing runs")
        for row in point["rows"]:
            if task["param"] != "baseline" and row["calls"] <= 0:
                raise ValueError("Inactive intervention")
            rows[task["value"], row["scene"], row["k"]] = row
    science = digest([{k: v for k, v in task.items() if k != "replicate"} for task in tasks])
    slots = sorted({p["slot"] for p in points})
    info = dict(
        job=job,
        name=spec["name"],
        summary=str(path / "summary.json"),
        replicate=spec["replicate"],
        slots=slots,
        devices=len(slots),
        cap=spec["max_gpus"],
        models=sorted({p["gpu"] for p in points}),
        points=len(points),
        rows=len(rows),
        passed=sum(r["passed"] for r in rows.values()),
        first_dispatch_s=min(p["dispatched"] for p in points) - spec["submitted"],
        first_result_s=min(p["finished"] for p in points) - spec["submitted"],
        wall_s=data["wall_s"],
        worker_s=sum(p["wall_s"] for p in points),
        setup_s=spec.get("setup_s"),
    )
    return science, info, rows


def compare(jobs):
    if len(jobs) < 2 or len(set(jobs)) != len(jobs):
        raise ValueError("Specify at least two distinct jobs")
    runs = []
    for job in jobs:
        science, info, rows = read_run(job)
        if not runs:
            control, reference = science, rows
        if science != control or rows.keys() != reference.keys() or (runs and info["models"] != runs[0]["models"]):
            raise ValueError("Mismatched inputs, scene coverage or GPU models")
        info["speedup"] = (runs[0] if runs else info)["wall_s"] / info["wall_s"]
        info["guard_changes"] = [
            dict(value=v, scene=s, k=k, field=field, control=reference[v, s, k][field], observed=row[field])
            for (v, s, k), row in rows.items()
            for field in ("passed", "exploded", "penetrations")
            if row[field] != reference[v, s, k][field]
        ]
        info["max_abs_delta"] = {}
        for field in ("disp", "gap", "rotation_deg"):
            pairs = [(reference[key][field], row[field]) for key, row in rows.items()]
            info["max_abs_delta"][field] = (
                max(abs(x - y) for x, y in pairs) if all(x is not None and y is not None for x, y in pairs) else None
            )
        runs.append(info)
    return dict(science_key=control, timing="plan submission through summary, excluding setup and review", runs=runs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jobs", nargs="+")
    print(json.dumps(compare(p.parse_args().jobs), indent=2, allow_nan=False))
