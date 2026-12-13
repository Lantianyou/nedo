#!/usr/bin/env python3
"""Optuna 4-lane cluster HPO runner wired to NeDO's typed ``GeneralistConfig`` & ``submit.py``.

Uses Optuna's NFS-safe ``JournalStorage(JournalFileBackend(...))`` so up to 4 independent lane
workers (``lane0..lane3``) can pull trials concurrently with zero database server setup.

Subcommands:
  run          Run ``--n-trials`` on a cluster lane (or locally with ``--dry-run``).
  status       Print study leaderboard, Pareto frontier (if multi-objective), and fANOVA importances.
  export-best  Export the winning trial as a canonical ``GeneralistConfig`` YAML preset.
"""
import argparse
import hashlib
import json
import math
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Annotated, Any, Literal

import optuna
import yaml
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from pydantic import BaseModel, ConfigDict, Field

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from nedo.train.multiphysics.config import (  # noqa: E402
    DEFAULT_WEIGHT_SPEC,
    GeneralistConfig,
    _parse_kv_float,
    dump_generalist_yaml,
    load_generalist_yaml,
)

DEFAULT_SSH_HOST = "gpu-130"
SUBMIT_SCRIPT = REPO_ROOT / "scripts" / "cluster" / "submit.py"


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


class SweepSpec(BaseModel):
    """YAML-defined Optuna sweep specification bound to ``GeneralistConfig``."""

    model_config = ConfigDict(extra="forbid")

    study_name: str = Field(min_length=1)
    base_preset: str | None = None
    base_config: dict[str, Any] = Field(default_factory=dict)
    objective_mode: Literal["single", "multi"] = "single"
    metric: Literal[
        "stage1_penalty_gm",
        "dev_gm_k30",
        "dev_gm_k15",
        "n_violations_k15",
        "n_violations_k30",
    ] = "stage1_penalty_gm"
    eval_profile: Literal["fast", "standard"] = "fast"
    checkpoints: list[int] = Field(default_factory=lambda: [500, 1000, 2000], min_length=1)
    pruner: Literal["median", "hyperband", "none"] = "median"
    seed: int = 42
    search_space: dict[str, ParamSpec] = Field(min_length=1)


def load_sweep_spec(path: str | Path) -> SweepSpec:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Sweep spec {path} must be a YAML mapping")
    return SweepSpec.model_validate(raw)


def _suggest_params(trial: optuna.Trial, search_space: dict[str, ParamSpec]) -> dict[str, Any]:
    sampled: dict[str, Any] = {}
    for name, spec in search_space.items():
        if isinstance(spec, FloatParamSpec):
            sampled[name] = trial.suggest_float(name, spec.low, spec.high, step=spec.step, log=spec.log)
        elif isinstance(spec, IntParamSpec):
            sampled[name] = trial.suggest_int(name, spec.low, spec.high, step=spec.step, log=spec.log)
        else:
            sampled[name] = trial.suggest_categorical(name, spec.choices)
    return sampled


def build_trial_config(
    spec: SweepSpec,
    sampled_params: dict[str, Any],
    *,
    out_dir: str,
) -> GeneralistConfig:
    """Merge ``base_preset`` + ``base_config`` + ``sampled_params`` into a validated ``GeneralistConfig``."""
    base = load_generalist_yaml(spec.base_preset) if spec.base_preset else GeneralistConfig()
    merged = base.to_args_dict()
    merged.update(spec.base_config)
    merged["out"] = out_dir
    merged["config"] = None

    weight_updates: dict[str, float] = {}
    for key, val in sampled_params.items():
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

    if spec.checkpoints:
        max_step = max(spec.checkpoints)
        merged["steps"] = max(int(merged.get("steps", max_step)), max_step)
        merged["save_every"] = math.gcd(*spec.checkpoints)

    cfg = GeneralistConfig(**merged)
    cfg.validate(require_out=True)
    return cfg


def _geo_mean(vals: list[float]) -> float:
    pos = [max(v, 1e-12) for v in vals if math.isfinite(v)]
    if not pos:
        return float("inf")
    return math.exp(sum(math.log(v) for v in pos) / len(pos))


def extract_bench_objective(
    payload: dict[str, Any],
    *,
    metric: str = "stage1_penalty_gm",
    objective_mode: Literal["single", "multi"] = "single",
) -> float | tuple[float, float]:
    """Extract scalar (single-objective) or ``(n_violations, dev_gm)`` (multi-objective) from ``bench_summary.json``."""
    by_k = payload.get("by_k")
    ks = payload.get("ks") or []
    if not isinstance(by_k, dict) or not by_k:
        return (1e6, 1e6) if objective_mode == "multi" else 1e6

    run_name = str(payload.get("name", ""))
    prefer_k15 = metric.endswith("_k15")
    target_k = "15" if (prefer_k15 and "15" in by_k) else str(max(int(k) for k in (ks or by_k.keys())))
    kb = by_k.get(target_k) or next(iter(by_k.values()))
    reports = kb.get("reports", {}) if isinstance(kb, dict) else {}
    rep = reports.get(run_name) or (next(iter(reports.values())) if reports else None)
    if not isinstance(rep, dict):
        return (1e6, 1e6) if objective_mode == "multi" else 1e6

    violations = rep.get("violations")
    n_viol = float(len(violations)) if isinstance(violations, list) else (0.0 if rep.get("stage1_pass") else 1.0)
    group_gm = rep.get("group_gm_rel_energy_gap") or {}
    gm_vals = [float(v) for v in group_gm.values() if isinstance(v, (int, float)) and not isinstance(v, bool)]
    dev_gm = _geo_mean(gm_vals)

    if objective_mode == "multi":
        return (n_viol, dev_gm)
    if metric in ("n_violations_k15", "n_violations_k30"):
        return n_viol
    if metric in ("dev_gm_k15", "dev_gm_k30"):
        return dev_gm
    # stage1_penalty_gm: any 0-violation run strictly dominates any failing run.
    return dev_gm + 10.0 * n_viol


def make_study(
    spec: SweepSpec,
    storage_path: Path,
) -> optuna.Study:
    """Create or load an NFS-safe ``JournalStorage`` Optuna study."""
    storage_path.parent.mkdir(parents=True, exist_ok=True)
    storage = JournalStorage(JournalFileBackend(str(storage_path)))

    if spec.objective_mode == "multi":
        return optuna.create_study(
            study_name=spec.study_name,
            storage=storage,
            directions=["minimize", "minimize"],
            sampler=optuna.samplers.NSGAIISampler(seed=spec.seed),
            load_if_exists=True,
        )

    pruner: optuna.pruners.BasePruner
    if spec.pruner == "hyperband":
        pruner = optuna.pruners.HyperbandPruner(
            min_resource=min(spec.checkpoints),
            max_resource=max(spec.checkpoints),
            reduction_factor=2,
        )
    elif spec.pruner == "median":
        pruner = optuna.pruners.MedianPruner(n_startup_trials=2, n_warmup_steps=0)
    else:
        pruner = optuna.pruners.NopPruner()

    return optuna.create_study(
        study_name=spec.study_name,
        storage=storage,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=spec.seed),
        pruner=pruner,
        load_if_exists=True,
    )


def _dry_run_objective(spec: SweepSpec, trial: optuna.Trial, cfg: GeneralistConfig) -> float | tuple[float, float]:
    """Deterministic local synthetic objective for testing sweep specs without GPUs."""
    digest = hashlib.sha256(json.dumps(cfg.to_args_dict(), sort_keys=True).encode("utf-8")).digest()
    base_noise = int.from_bytes(digest[:4], "big") / float(1 << 32)
    # Mild smooth preference around sa_amg_nn_residual=0.35 and lr_max=1e-4 so TPE converges visibly.
    score = (
        abs(cfg.to_network_config().sa_amg_nn_residual - 0.35) * 0.5
        + abs(math.log10(max(cfg.lr_max, 1e-8)) + 4.0) * 0.25
        + 0.1 * base_noise
    )
    if spec.objective_mode == "multi":
        n_viol = 0.0 if score < 0.25 else 1.0
        return (n_viol, round(1e-3 * (1.0 + score), 6))

    for step in sorted(spec.checkpoints):
        step_score = round(1e-3 * (1.0 + score) * (1.0 + 500.0 / max(step, 1)), 6)
        trial.report(step_score, step=step)
        if trial.should_prune():
            raise optuna.TrialPruned(f"Pruned at step {step} with score={step_score:.6f}")
    return round(1e-3 * (1.0 + score), 6)


def _ssh(host: str, cmd: str, *, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["ssh", "-o", "ConnectTimeout=10", host, cmd],
        capture_output=True,
        text=True,
        check=check,
    )


def _cluster_objective(
    spec: SweepSpec,
    trial: optuna.Trial,
    cfg: GeneralistConfig,
    *,
    lane: str,
    ref: str,
) -> float | tuple[float, float]:
    trial_name = f"opt_{spec.study_name}_t{trial.number:04d}"
    remote_out = f"/data/shared/runs/unified/{trial_name}"
    remote_cfg_yaml = f"{remote_out}/optuna_preset.yaml"
    yaml_text = yaml.safe_dump(cfg.to_args_dict(), sort_keys=False)

    _ssh(
        DEFAULT_SSH_HOST,
        f"mkdir -p {shlex.quote(remote_out)} && "
        f"cat > {shlex.quote(remote_cfg_yaml)} <<'YEOF'\n{yaml_text}YEOF\n",
        check=True,
    )

    subprocess.run(
        [
            sys.executable,
            str(SUBMIT_SCRIPT),
            "train",
            "--name",
            trial_name,
            "--lane",
            lane,
            "--ref",
            ref,
            "--",
            "--config",
            remote_cfg_yaml,
            "--out",
            remote_out,
        ],
        check=True,
    )

    last_val: float | tuple[float, float] = (1e6, 1e6) if spec.objective_mode == "multi" else 1e6
    try:
        for step in sorted(spec.checkpoints):
            ckpt_path = f"{remote_out}/weights_ema_{step:06d}.pt"
            _ssh(
                DEFAULT_SSH_HOST,
                f"/data/shared/bin/wait_ckpt_and_run.sh {shlex.quote(ckpt_path)} 30 -- true",
                check=True,
            )
            bench_name = f"{trial_name}_{step:06d}"
            bench_out = f"{remote_out}/bench_{step:06d}"
            subprocess.run(
                [
                    sys.executable,
                    str(SUBMIT_SCRIPT),
                    "bench",
                    "--name",
                    bench_name,
                    "--profile",
                    spec.eval_profile,
                    "--ckpt",
                    ckpt_path,
                    "--out",
                    bench_out,
                    "--ref",
                    ref,
                ],
                check=True,
            )
            summary_proc = _ssh(
                DEFAULT_SSH_HOST,
                f"cat {shlex.quote(bench_out + '/bench_summary.json')}",
                check=True,
            )
            payload = json.loads(summary_proc.stdout)
            last_val = extract_bench_objective(payload, metric=spec.metric, objective_mode=spec.objective_mode)
            trial.set_user_attr(f"bench_{step:06d}", f"{bench_out}/bench_summary.json")
            if spec.objective_mode == "single":
                assert isinstance(last_val, float)
                trial.report(last_val, step=step)
                if trial.should_prune():
                    subprocess.run(
                        [sys.executable, str(SUBMIT_SCRIPT), "kill", "--name", trial_name],
                        check=False,
                    )
                    raise optuna.TrialPruned(f"Pruned {trial_name} at step {step} (val={last_val:.6g})")
    except Exception:
        subprocess.run(
            [sys.executable, str(SUBMIT_SCRIPT), "kill", "--name", trial_name],
            check=False,
        )
        raise
    return last_val


def cmd_run(args: argparse.Namespace) -> int:
    spec = load_sweep_spec(args.spec)
    study = make_study(spec, Path(args.storage))

    def _objective(trial: optuna.Trial) -> float | tuple[float, float]:
        sampled = _suggest_params(trial, spec.search_space)
        trial_name = f"opt_{spec.study_name}_t{trial.number:04d}"
        out_dir = (
            str(Path(args.storage).parent / "dry_runs" / trial_name)
            if args.dry_run
            else f"/data/shared/runs/unified/{trial_name}"
        )
        cfg = build_trial_config(spec, sampled, out_dir=out_dir)
        trial.set_user_attr("config_dict", cfg.to_args_dict())
        if args.dry_run:
            return _dry_run_objective(spec, trial, cfg)
        return _cluster_objective(spec, trial, cfg, lane=args.lane, ref=args.ref)

    study.optimize(_objective, n_trials=args.n_trials)
    print(f"[optuna] completed {args.n_trials} trial(s) in study={spec.study_name} storage={args.storage}")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    storage = JournalStorage(JournalFileBackend(str(args.storage)))
    study = optuna.load_study(study_name=args.study, storage=storage)
    trials = study.trials
    complete = [t for t in trials if t.state == optuna.trial.TrialState.COMPLETE]
    pruned = [t for t in trials if t.state == optuna.trial.TrialState.PRUNED]
    failed = [t for t in trials if t.state == optuna.trial.TrialState.FAIL]
    print(
        f"Study={study.study_name} | total={len(trials)} complete={len(complete)} "
        f"pruned={len(pruned)} failed={len(failed)}"
    )
    if complete:
        if len(study.directions) == 1:
            best = study.best_trial
            print(f"Best trial #{best.number}: value={best.value:.6g} params={best.params}")
            if len(complete) >= 4:
                try:
                    importances = optuna.importance.get_param_importances(study)
                    print("Param importances (fANOVA):")
                    for k, v in importances.items():
                        print(f"  {k}: {v:.3f}")
                except Exception:
                    pass
        else:
            print(f"Pareto front ({len(study.best_trials)} trials):")
            for t in study.best_trials:
                print(f"  #{t.number}: values={t.values} params={t.params}")
    return 0


def cmd_export_best(args: argparse.Namespace) -> int:
    storage = JournalStorage(JournalFileBackend(str(args.storage)))
    study = optuna.load_study(study_name=args.study, storage=storage)
    if len(study.directions) == 1:
        best = study.best_trial
    else:
        if not study.best_trials:
            raise RuntimeError("No completed Pareto trials available to export")
        best = min(study.best_trials, key=lambda t: tuple(t.values or ()))
    cfg_dict = best.user_attrs.get("config_dict")
    if not isinstance(cfg_dict, dict):
        raise RuntimeError(f"Best trial #{best.number} has no stored config_dict user_attr")
    cfg = GeneralistConfig(**cfg_dict)
    cfg.out = ""
    dump_generalist_yaml(cfg, args.out)
    print(f"[optuna] exported best trial #{best.number} preset -> {args.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Optuna 4-lane cluster HPO runner for NeDO.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Execute Optuna HPO trials on a cluster lane or in dry-run mode.")
    p_run.add_argument("--spec", required=True, help="Path to YAML sweep specification.")
    p_run.add_argument("--storage", required=True, help="Path to NFS-safe Optuna JournalStorage file.")
    p_run.add_argument("--n-trials", type=int, default=4)
    p_run.add_argument("--lane", default="auto", choices=("auto", "lane0", "lane1", "lane2", "lane3"))
    p_run.add_argument("--ref", default="HEAD")
    p_run.add_argument("--dry-run", action="store_true", help="Evaluate synthetic local objective (no GPUs).")
    p_run.set_defaults(func=cmd_run)

    p_st = sub.add_parser("status", help="Inspect study leaderboard, Pareto front, and fANOVA importances.")
    p_st.add_argument("--study", required=True)
    p_st.add_argument("--storage", required=True)
    p_st.set_defaults(func=cmd_status)

    p_ex = sub.add_parser("export-best", help="Export best trial as a GeneralistConfig YAML preset.")
    p_ex.add_argument("--study", required=True)
    p_ex.add_argument("--storage", required=True)
    p_ex.add_argument("--out", required=True, help="Output YAML preset path.")
    p_ex.set_defaults(func=cmd_export_best)

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
