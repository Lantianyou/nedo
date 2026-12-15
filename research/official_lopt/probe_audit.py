"""Recompute registered perturbation diagnostics without loading a solver or CUDA."""

from __future__ import annotations

from pathlib import Path

from research.official_lopt.acceptance import ENGINES, _identity
from research.official_lopt.perturbation import summarize
from research.official_lopt.protocol import PINS, native_maxima, parse, schedule, sha
from scripts.research.official_cli_control import CASE, SPEC
from scripts.research.official_determinism import RECORDS
from scripts.research.official_perturbation import verify_pair


def _read(path):
    return parse(path.read_bytes())


def _lines(path):
    return [parse(line) for line in path.read_bytes().splitlines()]


def _trial(path, trial, name, ulps, steps, plan, trained):
    rollout = trial["rollout"]
    runtime = rollout["runtime"]
    result = _read(path / "result.json")
    injection = trial["injection"]
    if (
        trial != _read(path / "trial.json")
        or trial["name"] != name
        or trial["ulps"] != ulps
        or _read(path / "injection.json") != dict(state_before=trial["state_before"], injection=injection)
        or sha(path / "trace.jsonl") != trial["trace_sha256"]
        or sha(path / "metrics.jsonl") != rollout["metrics_sha256"]
        or runtime["plan_sha256"] != plan
        or sha(path / "plan.yaml") != plan
        or runtime["backend"] != [ENGINES[trained["identity"]["arch"]]]
        or runtime["torch_deterministic"] is not True
        or runtime["warp_run_to_run"] != sorted(RECORDS)
        or runtime["cuda_graph"] is not False
        or runtime["captures"] != 0
        or result["case"] != CASE
        or result["status"] != "complete"
        or result["failure"]
        or result["weights"] != trained["path"]
        or result["steps"] != steps
        or result["total_steps"] != steps
        or [v["step"] for v in rollout["frames"]] != [0, *schedule(steps, SPEC["save_stride"])]
    ):
        raise ValueError(f"{name}: inconsistent trial, backend, plan or trace")
    rows = _lines(path / "trace.jsonl")
    frames = [r for r in rows if r["iteration"] == 0]
    inner = [r for r in rows if r["iteration"] != 0]
    summary = summarize(
        frames, inner, steps=steps, inject_step=2, count=SPEC["iterations"], scale=injection["dt"] * injection["rms"]
    )
    metrics = [{k: v for k, v in r.items() if k != "seconds"} for r in _lines(path / "metrics.jsonl")]
    if (
        metrics != rollout["metrics"]
        or native_maxima(metrics) != rollout["maxima"]
        or [v["step"] for v in metrics] != schedule(steps, SPEC["check_stride"])
        or any(m[k] != frames[m["step"] - 1][k] for m in metrics for k in ("edge_max", "bad_edge_fraction"))
        or summary != trial["summary"]
        or injection["after"] != frames[1]["velocity"]["sha256"]
    ):
        raise ValueError(f"{name}: trace disagrees with metrics, injection or summary")
    return summary


def audit_probe(root, reg, trained):
    base = {"baseline": None, "zero": 0, "division": None}
    arms = {**base, **{f"ulp-{n}": n for n in reg["ulps"]}}
    steps = reg["probe_steps"]
    plan = sha(root / f"{CASE}.yaml")
    report = _read(root / "report.json")
    trials = report["trials"]
    inputs = _read(root / "inputs.json")
    expected = dict(
        diagnostic_only=True,
        scene=CASE,
        steps=steps,
        inject_step=2,
        field="velocity",
        vertex=None,
        seed=317,
        direction_seed=317,
        cuda_graph=False,
        arms=arms,
        source=PINS["source_sha256"],
        assets=SPEC["assets"],
        original_sha256=SPEC["plan_sha256"],
        plan_sha256=plan,
        weights=trained["weights_sha256"],
        weights_path=trained["path"],
        weights_kind=reg["spec"]["kind"],
        step=reg["spec"]["steps"],
        arch=trained["identity"]["arch"],
        backend=ENGINES[trained["identity"]["arch"]],
        release_checkpoint=False,
        native_unmodified_path=False,
        cublas=":4096:8",
    )
    model = inputs["model"]
    target = trained["weights_sha256"], reg["spec"]["kind"], reg["spec"]["steps"]
    if (
        _identity(model, target) != trained["identity"]
        or model["weights"] != trained["path"]
        or model["is_release"] is not False
        or model["train_sha"] != reg["revision"]
        or model["expected_backend"] != expected["backend"]
        or (model["arch"] != "official" and inputs["code"]["models.py"] != model["model_source_sha256"])
        or report["inputs"] != inputs
        or report["zero_reproduced"] is not True
        or set(trials) != set(arms)
        or (root / "failure.json").exists()
        or {d.name for d in root.iterdir() if d.is_dir()} != set(arms)
        or any(inputs[k] != v for k, v in expected.items())
        or inputs["code"]["perturbation.py"] != sha(Path(__file__).with_name("perturbation.py"))
        or any(
            inputs["code"][f"official_{m}.py"] != reg["probe_code"][f"official_{m}.py"]
            for m in ("cli_control", "determinism", "perturbation", "checkpoint")
        )
    ):
        raise ValueError("wrong perturbation inputs, incomplete or failed probe")
    response = {}
    for name, ulps in arms.items():
        t = trials[name]
        runtime = t["rollout"]["runtime"]
        if (
            runtime["model"] != model
            or runtime["expected_backend"] != expected["backend"]
            or runtime["native_unmodified_path"] is not False
        ):
            raise ValueError(f"{name}: wrong model or backend")
        response[name] = _trial(root / name, t, name, ulps, steps, plan, trained)
        if name != "baseline":
            verify_pair(trials["baseline"], t, zero=name == "zero")
        if t["injection"]["before"] != trials["baseline"]["injection"]["after"]:
            raise ValueError("different velocity before injection")
    runtime = {k: inputs[k] for k in ("torch", "warp", "cuda", "numpy", "cublas", "plan_sha256")}
    return dict(runtime=runtime, response=response, report_sha256=sha(root / "report.json"), zero_reproduced=True)
