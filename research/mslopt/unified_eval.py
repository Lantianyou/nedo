#!/usr/bin/env python3
"""Shared-checkout development evaluation harness for NeDO multi-scale learned optimizers.

Evaluates paired procedural cloth (`ClothCurriculumSampler`) and heterogeneous tetrahedral
(`TetCurriculumSampler`) initial states through the canonical `UnifiedSolver.solve_frame` loop
under a shared `StepPolicy`, with optional `--no-ls` plain-direct ablation via `dataclasses.replace`
on `oracle.step_policy`.

Design invariants:
  - Zero benchmark leakage: uses only procedural curriculum samplers (identical to
    `src/nedo/train/cli.py`), never touching locked `bench_v2` / `bench_hoi` / `eval` suites.
  - Strict pairing: every K budget starts from identical fresh initial states and freshly reset
    solver/oracle caches; failed/exploded trajectories are always preserved in JSONL and summary.
  - Honest metrics: recomputes fresh unlagged energy and free-vertex gradient residual at the
    final positions after K iterations, with explicit CUDA device synchronization around timings.
  - No hidden clamping: no velocity clamping or silent filtering of exploded/non-finite rows.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime
import hashlib
import json
import math
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Ensure this checkout's src/ precedes any shared-venv editable install from another worktree.
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.is_dir():
    _src_str = str(_SRC_DIR)
    if _src_str not in sys.path:
        sys.path.insert(0, _src_str)

import numpy as np
import torch

from nedo.data.cloth.curriculum import ClothCurriculumSampler
from nedo.data.tet.curriculum import TetCurriculumSampler
from nedo.energy.tet_hessian import HeterogeneousTetSystem
from nedo.network.checkpoint import load_npco_v2_checkpoint
from nedo.physics.coupled import CoupledSystem
from nedo.solver.config import NPCOv2Config, SolverBudget, StepPolicy
from nedo.solver.oracle import CoupledSystemOracle
from nedo.solver.state import FrameTelemetry, OptimizerState
from nedo.solver.unified import UnifiedSolver

VARIANTS: tuple[str, ...] = ("numeric", "npco", "1205", "1208", "ms")
FUSIONS: tuple[str, ...] = ("always", "early", "gated", "early_all", "early_fine", "early_direction", "early_scale", "early_scale_fine")
RESIDUAL_THRESHOLDS: tuple[tuple[str, float], ...] = (
    ("1e-1", 1e-1),
    ("1e-2", 1e-2),
    ("1e-3", 1e-3),
)
POSITION_BLOWUP_LIMIT = 1e3


@dataclass
class EvalCase:
    """One paired procedural evaluation instance."""

    family: str
    sample_idx: int
    name: str
    oracle: Any
    dt: float
    initial_positions: torch.Tensor
    initial_velocity: torch.Tensor
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SolverSpec:
    """Loaded solver instance plus provenance metadata."""

    variant: str
    solver: UnifiedSolver
    checkpoint_path: str | None
    checkpoint_sha256: str | None
    num_params: int
    model_config: dict[str, Any]
    solver_config: dict[str, Any]


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _finite_or_none(value: float | None) -> float | None:
    if value is None:
        return None
    fval = float(value)
    return fval if math.isfinite(fval) else None


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_head_short() -> str | None:
    if (_REPO_ROOT / ".nedo_sha").exists():
        return (_REPO_ROOT / ".nedo_sha").read_text().strip()
    try:
        proc = subprocess.run(
            ["git", "-C", str(_REPO_ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=3.0,
        )
        if proc.returncode == 0:
            sha = proc.stdout.strip()
            return sha or None
    except Exception:
        return None
    return None


def _count_params(module: torch.nn.Module | None) -> int:
    if module is None:
        return 0
    return int(sum(p.numel() for p in module.parameters()))


def parse_ks(raw: str) -> tuple[int, ...]:
    """Parse a comma-separated list of positive iteration budgets K."""
    tokens = [tok.strip() for tok in raw.split(",") if tok.strip()]
    if not tokens:
        raise ValueError("--ks must specify at least one positive integer")
    out: list[int] = []
    seen: set[int] = set()
    for tok in tokens:
        val = int(tok)
        if val < 1:
            raise ValueError(f"All K values in --ks must be >= 1, got {val}")
        if val not in seen:
            seen.add(val)
            out.append(val)
    return tuple(out)


def parse_families(raw: str) -> tuple[str, ...]:
    """Parse requested evaluation families (`proc_cloth`, `tet`)."""
    aliases = {
        "cloth": "proc_cloth",
        "proc_cloth": "proc_cloth",
        "tet": "tet",
    }
    tokens = [tok.strip().lower() for tok in raw.split(",") if tok.strip()]
    if not tokens:
        raise ValueError("--families must specify at least one family (proc_cloth, tet)")
    out: list[str] = []
    for tok in tokens:
        if tok not in aliases:
            raise ValueError(f"Unsupported family {tok!r}; expected subset of ('proc_cloth', 'tet')")
        fam = aliases[tok]
        if fam not in out:
            out.append(fam)
    return tuple(out)


def configure_oracle_step_policy(oracle: Any, *, no_ls: bool) -> StepPolicy:
    """Return effective StepPolicy, applying `--no-ls` via `dataclasses.replace` on `oracle.step_policy`."""
    base_policy: StepPolicy = getattr(oracle, "step_policy", None) or StepPolicy()
    if not no_ls:
        return base_policy
    new_policy = dataclasses.replace(
        base_policy,
        use_line_search=False,
        enable_tier1=False,
        disable_global_cap=True,
    )
    if hasattr(oracle, "_step_policy"):
        oracle._step_policy = new_policy
    else:
        oracle.step_policy = new_policy
    return new_policy


def _resolve_checkpoint_path(
    variant: str,
    *,
    inputs_dir: Path | None,
    checkpoint: Path | None,
) -> Path | None:
    if variant == "numeric":
        return None
    if checkpoint is not None:
        return checkpoint
    if variant == "npco":
        candidates = [
            Path("checkpoints/npco_v2.pt"),
            _REPO_ROOT / "checkpoints" / "npco_v2.pt",
        ]
        if inputs_dir is not None:
            candidates.append(inputs_dir / "checkpoints" / "npco_v2.pt")
        for cand in candidates:
            if cand.exists():
                return cand
        raise FileNotFoundError(
            f"Could not find NPCO v2 checkpoint (checked {[str(c) for c in candidates]}); pass --checkpoint"
        )
    if variant in ("1205", "1208"):
        if inputs_dir is None:
            raise ValueError(f"--inputs DIR (or explicit --checkpoint) is required for --variant {variant}")
        fname = "2026-12-05.pt" if variant == "1205" else "2026-12-08.pt"
        path = inputs_dir / "reference" / fname
        if not path.exists():
            raise FileNotFoundError(f"Reference checkpoint not found at {path}")
        return path
    if variant == "ms":
        raise ValueError("--checkpoint PATH is required for --variant ms")
    raise ValueError(f"Unknown variant {variant!r}")


def build_solver(
    *,
    variant: str,
    device: torch.device,
    inputs_dir: Path | None = None,
    checkpoint: Path | None = None,
    width: int = 96,
    levels: int = 3,
    fusion: str = "gated",
) -> SolverSpec:
    """Construct the requested `UnifiedSolver` variant."""
    if variant not in VARIANTS:
        raise ValueError(f"Unsupported variant {variant!r}; expected one of {VARIANTS}")

    use_fused = device.type == "cuda"
    ckpt_path = _resolve_checkpoint_path(variant, inputs_dir=inputs_dir, checkpoint=checkpoint)
    if ckpt_path is not None and not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    if variant == "numeric":
        cfg = NPCOv2Config(subspace_mode="num_2d", use_fused_kernels=use_fused)
        solver = UnifiedSolver(None, cfg)
        return SolverSpec(
            variant=variant,
            solver=solver,
            checkpoint_path=None,
            checkpoint_sha256=None,
            num_params=0,
            model_config={"mode": "num_2d"},
            solver_config=dataclasses.asdict(cfg),
        )

    if variant == "npco":
        assert ckpt_path is not None
        model, loaded_cfg, meta = load_npco_v2_checkpoint(
            ckpt_path,
            device=device,
            use_ema="auto",
            eval_mode=True,
        )
        cfg = dataclasses.replace(
            loaded_cfg,
            use_fused_kernels=(use_fused and loaded_cfg.use_fused_kernels),
        )
        solver = UnifiedSolver(model, cfg)
        return SolverSpec(
            variant=variant,
            solver=solver,
            checkpoint_path=str(ckpt_path),
            checkpoint_sha256=_sha256_file(ckpt_path),
            num_params=_count_params(model),
            model_config={"arch": "npco_v2", "width": cfg.width, "latent_dim": cfg.latent_dim, "meta": meta},
            solver_config=dataclasses.asdict(cfg),
        )

    # Direct neural optimizer variants: 1205, 1208, ms
    from nedo.network.multiscale import MultiScaleOptimizer

    assert ckpt_path is not None
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if not isinstance(ckpt, Mapping):
        raise ValueError(f"Expected mapping checkpoint at {ckpt_path}, got {type(ckpt).__name__}")

    cfg = NPCOv2Config(use_fused_kernels=use_fused)

    if variant in ("1205", "1208"):
        raw_net_cfg = ckpt.get("config", {})
        net_cfg = raw_net_cfg.get("network", {}) if isinstance(raw_net_cfg, Mapping) else {}
        model_width = int(net_cfg.get("width", width))
        model_depth = int(net_cfg.get("depth", 1))
        model_init_scale = float(net_cfg.get("initial_scale", 1e-4))
        model = MultiScaleOptimizer(
            width=model_width,
            levels=1,
            fusion="always",
            depth=model_depth,
            initial_scale=model_init_scale,
        )
        if "network" not in ckpt or not isinstance(ckpt["network"], Mapping):
            raise KeyError(f"Reference checkpoint {ckpt_path} is missing 'network' weights")
        model.load_backbone(ckpt["network"])
        model = model.to(device).eval()
        solver = UnifiedSolver(None, cfg, direct_model=model)
        return SolverSpec(
            variant=variant,
            solver=solver,
            checkpoint_path=str(ckpt_path),
            checkpoint_sha256=_sha256_file(ckpt_path),
            num_params=_count_params(model),
            model_config={
                "arch": "MultiScaleOptimizer",
                "width": model_width,
                "levels": 1,
                "fusion": "always",
                "depth": model_depth,
                "initial_scale": model_init_scale,
                "loader": "load_backbone",
                "ckpt_config": dict(raw_net_cfg) if isinstance(raw_net_cfg, Mapping) else {},
            },
            solver_config=dataclasses.asdict(cfg),
        )

    # variant == "ms"
    if fusion not in FUSIONS:
        raise ValueError(f"Unsupported --fusion {fusion!r}; expected one of {FUSIONS}")
    saved = ckpt.get("model_config", {})
    if saved:
        for name, value in (("width", width), ("levels", levels), ("fusion", fusion)):
            if name in saved and saved[name] != value:
                raise ValueError(f"{name} mismatch: checkpoint has {saved[name]}, CLI specified {value}")
    model = MultiScaleOptimizer(
        width=int(width), levels=int(levels), fusion=fusion,
        depth=int(saved.get("depth", 1)), initial_scale=float(saved.get("initial_scale", 1e-4)),
    )
    if "state_dict" in ckpt and isinstance(ckpt["state_dict"], Mapping):
        state_dict = ckpt["state_dict"]
        loader_used = "state_dict"
    elif all(isinstance(v, torch.Tensor) for v in ckpt.values()):
        state_dict = ckpt
        loader_used = "raw_state_dict"
    else:
        raise KeyError(
            f"Multi-scale checkpoint {ckpt_path} must contain 'state_dict' (found keys: {sorted(ckpt.keys())})"
        )
    model.load_state_dict(state_dict)
    model = model.to(device).eval()
    solver = UnifiedSolver(None, cfg, direct_model=model)
    return SolverSpec(
        variant=variant,
        solver=solver,
        checkpoint_path=str(ckpt_path),
        checkpoint_sha256=_sha256_file(ckpt_path),
        num_params=_count_params(model),
        model_config={
            "arch": "MultiScaleOptimizer",
            "width": int(width),
            "levels": int(levels),
            "fusion": str(fusion),
            "depth": model.depth,
            "initial_scale": model.initial_scale,
            "loader": loader_used,
        },
        solver_config=dataclasses.asdict(cfg),
    )


def build_proc_cloth_cases(
    device: torch.device,
    *,
    count: int,
    seed: int,
    no_ls: bool = False,
    prefer_direct: bool = False,
) -> list[EvalCase]:
    """Build deterministic procedural cloth cases matching `src/nedo/train/cli.py`."""
    sampler = ClothCurriculumSampler(seed=seed + 101, device=device)
    cases: list[EvalCase] = []
    for i in range(int(count)):
        sample = sampler.sample(i)
        dt = float(sample.model.config.dt)
        x0 = sample.x0.to(device=device, dtype=torch.float32).detach().clone()
        v0 = sample.v0.to(device=device, dtype=torch.float32).detach().clone()
        sys_obj = CoupledSystem(
            name=f"eval_cloth_{i:04d}",
            dt=dt,
            device=device,
            cloth_model=sample.model,
            cloth_x0=x0,
            cloth_v0=v0,
            cloth_ground_y=None,
            cloth_ground_k=0.0,
        )
        oracle = CoupledSystemOracle(sys_obj, prefer_direct=prefer_direct)
        configure_oracle_step_policy(oracle, no_ls=no_ls)
        cases.append(
            EvalCase(
                family="proc_cloth",
                sample_idx=i,
                name=sys_obj.name,
                oracle=oracle,
                dt=dt,
                initial_positions=sys_obj.initial_positions.detach().clone(),
                initial_velocity=sys_obj.initial_velocity.detach().clone(),
                metadata={
                    "geometry": str(sample.geometry),
                    "regime": str(sample.regime),
                    "num_nodes": int(oracle.num_nodes),
                    "num_pins": int(oracle.pinned.sum().item()),
                    "num_free": int((~oracle.pinned).sum().item()),
                    "num_faces": int(sample.num_faces),
                    "num_stitches": int(sample.num_stitches),
                    "dt": dt,
                    "tri_ke": float(sample.material.tri_ke),
                    "tri_ka": float(sample.material.tri_ka),
                    "edge_ke": float(sample.material.edge_ke),
                    "density": float(sample.material.density),
                },
            )
        )
    return cases


def build_tet_cases(
    device: torch.device,
    *,
    count: int,
    seed: int,
    no_ls: bool = False,
    prefer_direct: bool = False,
) -> list[EvalCase]:
    """Build deterministic heterogeneous tet cases matching `src/nedo/train/cli.py`."""
    sampler = TetCurriculumSampler(seed=seed + 202, device=device)
    cases: list[EvalCase] = []
    for i in range(int(count)):
        s = sampler.sample(i)
        dt = float(s.dt)
        tet_sys = HeterogeneousTetSystem(
            s.rest.to(device),
            s.tets.to(device),
            tet_mu=s.tet_mu.to(device),
            tet_lam=s.tet_lam.to(device),
            tet_density=s.tet_density.to(device),
            pinned=s.pin_mask.to(device),
            dt=dt,
            gravity=float(s.gravity),
            has_ground=bool(s.has_ground),
            ground_y=float(s.ground_y),
        )
        x0 = s.initial_positions.to(device=device, dtype=torch.float32).detach().clone()
        v0 = s.initial_velocity.to(device=device, dtype=torch.float32).detach().clone()
        sys_obj = CoupledSystem(
            name=f"eval_tet_{i:04d}",
            dt=dt,
            device=device,
            tet=tet_sys,
            tet_x0=x0,
            tet_v0=v0,
        )
        oracle = CoupledSystemOracle(sys_obj, prefer_direct=prefer_direct)
        configure_oracle_step_policy(oracle, no_ls=no_ls)
        cases.append(
            EvalCase(
                family="tet",
                sample_idx=i,
                name=sys_obj.name,
                oracle=oracle,
                dt=dt,
                initial_positions=sys_obj.initial_positions.detach().clone(),
                initial_velocity=sys_obj.initial_velocity.detach().clone(),
                metadata={
                    "geometry": str(s.geometry),
                    "regime": str(s.regime),
                    "material_pattern": str(s.material_pattern),
                    "num_nodes": int(oracle.num_nodes),
                    "num_pins": int(oracle.pinned.sum().item()),
                    "num_free": int((~oracle.pinned).sum().item()),
                    "num_tets": int(s.num_tets),
                    "dt": dt,
                    "poisson_ratio": float(s.poisson_ratio),
                    "stiffness_ratio": float(s.stiffness_ratio),
                    "mass_ratio": float(s.mass_ratio),
                    "has_ground": bool(s.has_ground),
                },
            )
        )
    return cases


def build_eval_cases(
    device: torch.device,
    *,
    count: int,
    seed: int,
    families: Sequence[str] = ("proc_cloth", "tet"),
    no_ls: bool = False,
    prefer_direct: bool = False,
) -> list[EvalCase]:
    """Build the ordered paired case list for the selected families."""
    cases: list[EvalCase] = []
    for fam in families:
        if fam == "proc_cloth":
            cases.extend(build_proc_cloth_cases(device, count=count, seed=seed, no_ls=no_ls, prefer_direct=prefer_direct))
        elif fam == "tet":
            cases.extend(build_tet_cases(device, count=count, seed=seed, no_ls=no_ls, prefer_direct=prefer_direct))
        else:
            raise ValueError(f"Unsupported family {fam!r}")
    return cases


def _extract_telemetry_dict(tel: FrameTelemetry | None) -> dict[str, Any]:
    if tel is None:
        return dataclasses.asdict(FrameTelemetry())
    if dataclasses.is_dataclass(tel):
        return _sanitize_json(dataclasses.asdict(tel))
    return _sanitize_json(dict(vars(tel)))


def _evaluate_single_frame(
    *,
    solver: UnifiedSolver,
    variant: str,
    no_ls: bool,
    case: EvalCase,
    k: int,
    frame_idx: int,
    x_curr: torch.Tensor,
    v_curr: torch.Tensor,
    opt: OptimizerState,
    device: torch.device,
) -> tuple[dict[str, Any], torch.Tensor | None, torch.Tensor | None]:
    """Run one frame solve at budget K and recompute fresh unlagged residual & energy."""
    oracle = case.oracle
    pinned = oracle.pinned
    free = ~pinned
    num_nodes = int(oracle.num_nodes)
    num_pins = int(pinned.sum().item())
    num_free = int(free.sum().item())

    phys = oracle.make_physics_state(x_curr, v_curr)
    x_init = phys.x.detach().double().clone()
    phys.cached_eval = None
    phys.cached_energy = None

    # Fresh pre-solve evaluation from the exact frame initial state
    ev_init = oracle.evaluate(phys, x_init, x_lag=x_init)
    e_init = float(ev_init.energy)
    g_init_free = ev_init.grad_f64.detach().double()[free]
    g_init_finite = bool(torch.isfinite(g_init_free).all().item())
    g_init_norm = float(g_init_free.norm().item()) if g_init_finite else float("nan")
    g_init_max = (
        float(g_init_free.abs().max().item()) if (g_init_finite and g_init_free.numel() > 0) else 0.0
    )

    phys.cached_eval = None
    phys.cached_energy = None

    exc_reason: str | None = None
    res = None
    _sync_device(device)
    t0 = time.perf_counter()
    try:
        with torch.no_grad():
            res = solver.solve_frame(oracle, phys, opt, SolverBudget(K=int(k)))
        _sync_device(device)
    except Exception as exc:
        try:
            _sync_device(device)
        except Exception:
            pass
        exc_reason = f"exception:{type(exc).__name__}:{exc}"
    eval_wall_ms = (time.perf_counter() - t0) * 1000.0

    tel = res.telemetry if res is not None else FrameTelemetry(exploded=True)
    tel_dict = _extract_telemetry_dict(tel)

    x_finite = False
    e_final: float | None = None
    e_final_finite = False
    g_final_norm: float | None = None
    g_final_max: float | None = None
    g_final_finite = False
    rel_grad: float | None = None
    delta_e: float | None = None
    rel_delta_e: float | None = None
    energy_decreased = False
    max_abs_x: float | None = None
    pin_drift: float | None = None
    disp_norm: float | None = None
    disp_max: float | None = None
    failure_reasons: list[str] = []

    if exc_reason is not None:
        failure_reasons.append(exc_reason)
    if bool(tel_dict.get("exploded", False)):
        failure_reasons.append("exploded")

    x_next_out: torch.Tensor | None = None
    v_next_out: torch.Tensor | None = None

    if res is not None:
        x_final = res.phys.x.detach().double()
        x_finite = bool(torch.isfinite(x_final).all().item())
        if not x_finite:
            failure_reasons.append("non_finite_x")
        else:
            max_abs_x_val = float(x_final.abs().max().item()) if x_final.numel() > 0 else 0.0
            max_abs_x = _finite_or_none(max_abs_x_val)
            if max_abs_x_val > POSITION_BLOWUP_LIMIT:
                failure_reasons.append("position_blowup")
            pin_drift = (
                float((x_final[pinned] - x_init[pinned]).abs().max().item()) if num_pins > 0 else 0.0
            )
            diff_free = (x_final - x_init)[free]
            disp_norm = float(diff_free.norm().item()) if diff_free.numel() > 0 else 0.0
            disp_max = float(diff_free.norm(dim=-1).max().item()) if diff_free.numel() > 0 else 0.0

            # Fresh post-K unlagged energy & free gradient recomputation
            try:
                ev_final = oracle.evaluate(res.phys, x_final, x_lag=x_final)
                e_final_raw = float(ev_final.energy)
                e_final_finite = math.isfinite(e_final_raw)
                e_final = _finite_or_none(e_final_raw)
                if not e_final_finite:
                    failure_reasons.append("non_finite_energy")

                g_final_free = ev_final.grad_f64.detach().double()[free]
                g_final_finite = bool(torch.isfinite(g_final_free).all().item())
                if not g_final_finite:
                    failure_reasons.append("non_finite_grad")
                else:
                    g_final_norm_raw = float(g_final_free.norm().item())
                    g_final_max_raw = (
                        float(g_final_free.abs().max().item()) if g_final_free.numel() > 0 else 0.0
                    )
                    g_final_norm = _finite_or_none(g_final_norm_raw)
                    g_final_max = _finite_or_none(g_final_max_raw)
                    if g_init_finite and math.isfinite(g_init_norm):
                        if g_init_norm > 0.0:
                            rel_grad = _finite_or_none(g_final_norm_raw / g_init_norm)
                        elif g_final_norm_raw == 0.0:
                            rel_grad = 0.0
                if e_final_finite and math.isfinite(e_init):
                    de_raw = e_final_raw - e_init
                    delta_e = _finite_or_none(de_raw)
                    rel_delta_e = _finite_or_none(de_raw / max(abs(e_init), 1e-12))
                    energy_decreased = bool(e_final_raw <= e_init + 1e-12 * max(1.0, abs(e_init)))
            except Exception as exc:
                failure_reasons.append(f"post_eval_exception:{type(exc).__name__}:{exc}")

            x_new_f32 = res.phys.x.detach().float()
            x_old_f32 = res.phys.x_prev.detach().float()
            v_new_f32 = (x_new_f32 - x_old_f32) / max(case.dt, 1e-6)
            v_new_f32[pinned] = 0.0
            x_next_out = x_new_f32
            v_next_out = v_new_f32

    failed = len(failure_reasons) > 0
    failure_reason = ";".join(failure_reasons) if failed else None
    no_progress = bool(
        (not failed)
        and disp_norm is not None
        and disp_norm <= 1e-12
        and g_init_finite
        and g_init_norm > 1e-9
    )

    amg_builds = int(tel_dict.get("amg_builds", 0) or 0)
    vcycles = int(tel_dict.get("vcycles", 0) or 0)
    pcg_iters = int(tel_dict.get("pcg_iters", 0) or 0)
    pcg_col_iters = int(tel_dict.get("pcg_col_iters", 0) or 0)
    tier1_esc = int(tel_dict.get("tier1_escalations", 0) or 0)
    fd_hvps = int(tel_dict.get("fd_hvps", 0) or 0)
    t0_acc = int(tel_dict.get("tier0_accepts", 0) or 0)
    t0_first = int(tel_dict.get("tier0_first_try_accepts", 0) or 0)
    t0_rej = int(tel_dict.get("tier0_rejects", 0) or 0)
    t0_trials = t0_acc + t0_rej
    iters_run = int(tel_dict.get("iters_run", 0) or 0)
    solver_wall_ms = _finite_or_none(tel_dict.get("wall_ms"))

    numerical_solver_used = bool(
        amg_builds > 0
        or vcycles > 0
        or pcg_iters > 0
        or pcg_col_iters > 0
        or tier1_esc > 0
        or fd_hvps > 0
    )

    row: dict[str, Any] = {
        "variant": variant,
        "no_ls": bool(no_ls),
        "family": case.family,
        "sample_idx": int(case.sample_idx),
        "sample_id": f"{case.family}:{case.sample_idx:04d}",
        "name": case.name,
        "frame_idx": int(frame_idx),
        "k": int(k),
        "num_nodes": num_nodes,
        "num_free": num_free,
        "num_pins": num_pins,
        "dt": float(case.dt),
        "e_init": _finite_or_none(e_init),
        "e_final": e_final,
        "delta_e": delta_e,
        "rel_delta_e": rel_delta_e,
        "energy_decreased": bool(energy_decreased),
        "g_init_norm": _finite_or_none(g_init_norm),
        "g_init_max": _finite_or_none(g_init_max),
        "g_final_norm": g_final_norm,
        "g_final_max": g_final_max,
        "rel_grad": rel_grad,
        "disp_norm": disp_norm,
        "disp_max": disp_max,
        "pin_drift": pin_drift,
        "max_abs_x": max_abs_x,
        "x_finite": bool(x_finite),
        "e_final_finite": bool(e_final_finite),
        "grad_final_finite": bool(g_final_finite),
        "exploded": bool(tel_dict.get("exploded", False)),
        "failed": bool(failed),
        "failure_reason": failure_reason,
        "no_progress": bool(no_progress),
        "wall_ms": _finite_or_none(eval_wall_ms),
        "solver_wall_ms": solver_wall_ms,
        "ms_per_iter": _finite_or_none(eval_wall_ms / max(iters_run, 1)),
        # Legacy field counts multigrid / PCG / FD, not acceptance or caps.
        "numerical_solver_used": numerical_solver_used,
        "line_search_enabled": bool(case.oracle.step_policy.use_line_search),
        "global_cap_enabled": not case.oracle.step_policy.disable_global_cap,
        "energy_increased": not failed and not energy_decreased,
        "residual_grew": rel_grad is not None and rel_grad > 1.0,
        "tier0_accept_rate": (float(t0_acc) / float(t0_trials)) if t0_trials > 0 else None,
        "tier0_first_try_accept_rate": (float(t0_first) / float(t0_trials)) if t0_trials > 0 else None,
        "tier0_reject_rate": (float(t0_rej) / float(t0_trials)) if t0_trials > 0 else None,
        "telemetry": tel_dict,
        "case_meta": _sanitize_json(case.metadata),
    }
    return row, x_next_out, v_next_out


def evaluate_cases(
    *,
    solver: UnifiedSolver,
    variant: str,
    cases: Sequence[EvalCase],
    ks: Sequence[int],
    frames: int,
    device: torch.device,
    no_ls: bool = False,
) -> list[dict[str, Any]]:
    """Evaluate all paired `(case, k, frame)` trajectories from identical fresh initial states."""
    rows: list[dict[str, Any]] = []
    latent_dim = int(solver.cfg.latent_dim)
    for case in cases:
        for k in ks:
            solver.invalidate_caches()
            case.oracle.reset_frame_caches()
            x_curr = case.initial_positions.detach().clone()
            v_curr = case.initial_velocity.detach().clone()
            opt = OptimizerState.zeros(case.oracle.num_nodes, latent_dim, device)
            prev_failed = False

            for frame_idx in range(int(frames)):
                if prev_failed:
                    rows.append(
                        {
                            "variant": variant,
                            "no_ls": bool(no_ls),
                            "family": case.family,
                            "sample_idx": int(case.sample_idx),
                            "sample_id": f"{case.family}:{case.sample_idx:04d}",
                            "name": case.name,
                            "frame_idx": int(frame_idx),
                            "k": int(k),
                            "num_nodes": int(case.oracle.num_nodes),
                            "num_free": int((~case.oracle.pinned).sum().item()),
                            "num_pins": int(case.oracle.pinned.sum().item()),
                            "dt": float(case.dt),
                            "e_init": None,
                            "e_final": None,
                            "delta_e": None,
                            "rel_delta_e": None,
                            "energy_decreased": False,
                            "g_init_norm": None,
                            "g_init_max": None,
                            "g_final_norm": None,
                            "g_final_max": None,
                            "rel_grad": None,
                            "disp_norm": None,
                            "disp_max": None,
                            "pin_drift": None,
                            "max_abs_x": None,
                            "x_finite": False,
                            "e_final_finite": False,
                            "grad_final_finite": False,
                            "exploded": True,
                            "failed": True,
                            "failure_reason": "prev_frame_failed",
                            "no_progress": False,
                            "wall_ms": 0.0,
                            "solver_wall_ms": 0.0,
                            "ms_per_iter": None,
                            "numerical_solver_used": False,
                            "tier0_accept_rate": None,
                            "tier0_first_try_accept_rate": None,
                            "tier0_reject_rate": None,
                            "telemetry": _extract_telemetry_dict(FrameTelemetry(exploded=True)),
                            "case_meta": _sanitize_json(case.metadata),
                        }
                    )
                    continue

                row, x_next, v_next = _evaluate_single_frame(
                    solver=solver,
                    variant=variant,
                    no_ls=no_ls,
                    case=case,
                    k=int(k),
                    frame_idx=frame_idx,
                    x_curr=x_curr,
                    v_curr=v_curr,
                    opt=opt,
                    device=device,
                )
                rows.append(row)
                if row["failed"] or x_next is None or v_next is None:
                    prev_failed = True
                else:
                    x_curr = x_next
                    v_curr = v_next
    return rows


def _robust_stats(values: Sequence[float], *, include_geom_mean: bool = False) -> dict[str, Any]:
    finite = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not finite:
        out: dict[str, Any] = {
            "count": 0,
            "min": None,
            "p25": None,
            "median": None,
            "p75": None,
            "iqr": None,
            "p90": None,
            "p95": None,
            "max": None,
            "mean": None,
        }
        if include_geom_mean:
            out["geom_mean"] = None
            out["geom_mean_count"] = 0
        return out

    arr = np.asarray(finite, dtype=np.float64)
    p25, med, p75, p90, p95 = np.percentile(arr, [25.0, 50.0, 75.0, 90.0, 95.0])
    out = {
        "count": int(arr.size),
        "min": float(arr.min()),
        "p25": float(p25),
        "median": float(med),
        "p75": float(p75),
        "iqr": float(p75 - p25),
        "p90": float(p90),
        "p95": float(p95),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
    }
    if include_geom_mean:
        pos = arr[arr > 0.0]
        out["geom_mean"] = float(np.exp(np.mean(np.log(pos)))) if pos.size > 0 else None
        out["geom_mean_count"] = int(pos.size)
    return out


def _penalized_median(ok_values: Sequence[float], n_failed: int) -> tuple[float | None, bool]:
    """Median treating every failed sample as +inf so high failure rates cannot look artificially good."""
    finite = [float(v) for v in ok_values if math.isfinite(float(v))]
    n_total = len(finite) + int(n_failed)
    if n_total == 0:
        return None, False
    full = sorted(finite) + [math.inf] * int(n_failed)
    mid = n_total // 2
    if n_total % 2 == 1:
        val = full[mid]
    else:
        a, b = full[mid - 1], full[mid]
        val = math.inf if (math.isinf(a) or math.isinf(b)) else 0.5 * (a + b)
    if math.isinf(val):
        return None, True
    return float(val), False


def _summarize_group(group_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n_total = len(group_rows)
    ok_rows = [r for r in group_rows if not bool(r.get("failed", False))]
    failed_rows = [r for r in group_rows if bool(r.get("failed", False))]
    n_ok = len(ok_rows)
    n_failed = len(failed_rows)

    rel_grads_ok = [
        float(r["rel_grad"])
        for r in ok_rows
        if r.get("rel_grad") is not None and math.isfinite(float(r["rel_grad"]))
    ]
    n_missing_rel = n_ok - len(rel_grads_ok)
    pen_med, pen_med_inf = _penalized_median(rel_grads_ok, n_failed + n_missing_rel)

    pass_rates = {
        label: (
            sum(
                1
                for r in ok_rows
                if r.get("rel_grad") is not None and float(r["rel_grad"]) <= thresh
            )
            / float(n_total)
            if n_total > 0
            else None
        )
        for label, thresh in RESIDUAL_THRESHOLDS
    }

    delta_es_ok = [float(r["delta_e"]) for r in ok_rows if r.get("delta_e") is not None]
    rel_delta_es_ok = [float(r["rel_delta_e"]) for r in ok_rows if r.get("rel_delta_e") is not None]
    disp_norms_ok = [float(r["disp_norm"]) for r in ok_rows if r.get("disp_norm") is not None]
    wall_ms_all = [float(r["wall_ms"]) for r in group_rows if r.get("wall_ms") is not None]
    solver_wall_ms_all = [
        float(r["solver_wall_ms"]) for r in group_rows if r.get("solver_wall_ms") is not None
    ]
    ms_per_iter_all = [float(r["ms_per_iter"]) for r in group_rows if r.get("ms_per_iter") is not None]

    def _tel_sum(key: str) -> int:
        return int(sum(int((r.get("telemetry") or {}).get(key, 0) or 0) for r in group_rows))

    def _tel_float_sum(key: str) -> float:
        return float(sum(float((r.get("telemetry") or {}).get(key, 0.0) or 0.0) for r in group_rows))

    t0_acc = _tel_sum("tier0_accepts")
    t0_first = _tel_sum("tier0_first_try_accepts")
    t0_rej = _tel_sum("tier0_rejects")
    t0_trials = t0_acc + t0_rej

    phys_ms = _tel_float_sum("physics_dat_ms")
    vc_ms = _tel_float_sum("vcycle_tier1_ms")
    gnn_ms = _tel_float_sum("gnn_ms")
    sec_ms = _tel_float_sum("secant_ms")
    sol_ms = _tel_float_sum("wall_ms")
    num_used_frames = sum(1 for r in group_rows if bool(r.get("numerical_solver_used", False)))

    reason_counts: dict[str, int] = {}
    failed_cases: list[dict[str, Any]] = []
    for r in failed_rows:
        reason = str(r.get("failure_reason") or "unknown")
        reason_counts[reason] = reason_counts.get(reason, 0) + 1
        failed_cases.append(
            {
                "sample_id": r.get("sample_id"),
                "name": r.get("name"),
                "frame_idx": r.get("frame_idx"),
                "k": r.get("k"),
                "reason": reason,
            }
        )

    n_energy_dec = sum(1 for r in group_rows if bool(r.get("energy_decreased", False)))
    n_exploded = sum(1 for r in group_rows if bool(r.get("exploded", False)))
    n_non_finite = sum(
        1
        for r in group_rows
        if (not bool(r.get("x_finite", False)))
        or (not bool(r.get("e_final_finite", False)))
        or (not bool(r.get("grad_final_finite", False)))
    )
    n_no_progress = sum(1 for r in group_rows if bool(r.get("no_progress", False)))
    clip_fracs = [
        float((r.get("telemetry") or {}).get("dat_clip_frac_mean", 0.0) or 0.0) for r in group_rows
    ]

    return {
        "n_total": n_total,
        "n_ok": n_ok,
        "n_failed": n_failed,
        "fail_rate": (float(n_failed) / float(n_total)) if n_total > 0 else None,
        "n_exploded": n_exploded,
        "n_non_finite": n_non_finite,
        "n_no_progress": n_no_progress,
        "no_progress_rate": (float(n_no_progress) / float(n_total)) if n_total > 0 else None,
        "n_energy_decreased": n_energy_dec,
        "n_energy_increased": sum(bool(r.get("energy_increased")) for r in group_rows),
        "n_residual_grew": sum(bool(r.get("residual_grew")) for r in group_rows),
        "energy_decrease_rate": (float(n_energy_dec) / float(n_total)) if n_total > 0 else None,
        "pass_rates": pass_rates,
        "rel_grad_ok": _robust_stats(rel_grads_ok, include_geom_mean=True),
        "rel_grad_penalized_median": pen_med,
        "rel_grad_penalized_median_is_inf": pen_med_inf,
        "delta_e_ok": _robust_stats(delta_es_ok),
        "rel_delta_e_ok": _robust_stats(rel_delta_es_ok),
        "disp_norm_ok": _robust_stats(disp_norms_ok),
        "wall_ms": {
            **_robust_stats(wall_ms_all),
            "total": float(sum(wall_ms_all)),
        },
        "solver_wall_ms": {
            **_robust_stats(solver_wall_ms_all),
            "total": float(sum(solver_wall_ms_all)),
        },
        "ms_per_iter": _robust_stats(ms_per_iter_all),
        "telemetry": {
            "numerical_solver_used_frames": num_used_frames,
            "numerical_solver_used_rate": (float(num_used_frames) / float(n_total)) if n_total > 0 else None,
            "amg_builds_total": _tel_sum("amg_builds"),
            "amg_builds_mean": (_tel_sum("amg_builds") / float(n_total)) if n_total > 0 else None,
            "vcycles_total": _tel_sum("vcycles"),
            "vcycles_mean": (_tel_sum("vcycles") / float(n_total)) if n_total > 0 else None,
            "pcg_iters_total": _tel_sum("pcg_iters"),
            "pcg_iters_mean": (_tel_sum("pcg_iters") / float(n_total)) if n_total > 0 else None,
            "pcg_col_iters_total": _tel_sum("pcg_col_iters"),
            "tier1_escalations_total": _tel_sum("tier1_escalations"),
            "tier1_escalations_mean": (_tel_sum("tier1_escalations") / float(n_total)) if n_total > 0 else None,
            "armijo_rej_escalations_total": _tel_sum("armijo_rej_escalations"),
            "stall_escalations_total": _tel_sum("stall_escalations"),
            "energy_evals_total": _tel_sum("energy_evals"),
            "energy_evals_mean": (_tel_sum("energy_evals") / float(n_total)) if n_total > 0 else None,
            "grad_evals_total": _tel_sum("grad_evals"),
            "grad_evals_mean": (_tel_sum("grad_evals") / float(n_total)) if n_total > 0 else None,
            "fd_hvps_total": _tel_sum("fd_hvps"),
            "tier0_accepts_total": t0_acc,
            "tier0_first_try_accepts_total": t0_first,
            "tier0_rejects_total": t0_rej,
            "tier0_accept_rate": (float(t0_acc) / float(t0_trials)) if t0_trials > 0 else None,
            "tier0_first_try_accept_rate": (float(t0_first) / float(t0_trials)) if t0_trials > 0 else None,
            "tier0_reject_rate": (float(t0_rej) / float(t0_trials)) if t0_trials > 0 else None,
            "dat_refreshes_total": _tel_sum("dat_refreshes"),
            "dat_clip_frac_mean": (float(sum(clip_fracs)) / float(len(clip_fracs))) if clip_fracs else None,
            "timing_ms_totals": {
                "physics_dat_ms": phys_ms,
                "vcycle_tier1_ms": vc_ms,
                "gnn_ms": gnn_ms,
                "secant_ms": sec_ms,
                "solver_wall_ms": sol_ms,
            },
            "timing_shares": {
                "physics_dat": (phys_ms / sol_ms) if sol_ms > 1e-9 else None,
                "vcycle_tier1": (vc_ms / sol_ms) if sol_ms > 1e-9 else None,
                "gnn": (gnn_ms / sol_ms) if sol_ms > 1e-9 else None,
                "secant": (sec_ms / sol_ms) if sol_ms > 1e-9 else None,
            },
        },
        "failure_reasons": reason_counts,
        "failed_cases": failed_cases,
    }


def summarize_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute grouped robust summaries by `(family, k)`, `all` per `k`, and overall."""
    families = sorted({str(r["family"]) for r in rows})
    ks = sorted({int(r["k"]) for r in rows})

    by_family_k: dict[str, dict[str, Any]] = {}
    for fam in families:
        by_family_k[fam] = {}
        for k in ks:
            grp = [r for r in rows if r["family"] == fam and int(r["k"]) == k]
            if grp:
                by_family_k[fam][str(k)] = _summarize_group(grp)

    by_k_all: dict[str, Any] = {}
    for k in ks:
        grp = [r for r in rows if int(r["k"]) == k]
        if grp:
            by_k_all[str(k)] = _summarize_group(grp)

    by_family_all_k: dict[str, Any] = {}
    for fam in families:
        grp = [r for r in rows if r["family"] == fam]
        if grp:
            by_family_all_k[fam] = _summarize_group(grp)

    return {
        "families": families,
        "ks": ks,
        "overall": _summarize_group(rows),
        "by_k": by_k_all,
        "by_family": by_family_all_k,
        "by_family_k": by_family_k,
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load per-row JSONL output produced by `unified_eval.py`."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{lineno}: expected JSON object")
            rows.append(row)
    return rows


def _pair_key(row: Mapping[str, Any]) -> tuple[str, int, int, int]:
    return (str(row["family"]), int(row["sample_idx"]), int(row["frame_idx"]), int(row["k"]))


def _compare_pair_group(pairs: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]]) -> dict[str, Any]:
    n_pairs = len(pairs)
    n_both_ok = 0
    n_cand_only_fail = 0
    n_base_only_fail = 0
    n_both_fail = 0
    wins = 0
    losses = 0
    ties = 0
    energy_wins = 0
    energy_losses = 0
    rel_ratios: list[float] = []
    wall_ratios: list[float] = []

    for cand, base in pairs:
        c_fail = bool(cand.get("failed", False))
        b_fail = bool(base.get("failed", False))
        if c_fail and b_fail:
            n_both_fail += 1
            ties += 1
            continue
        if c_fail and not b_fail:
            n_cand_only_fail += 1
            losses += 1
            energy_losses += 1
            continue
        if not c_fail and b_fail:
            n_base_only_fail += 1
            wins += 1
            energy_wins += 1
            continue

        n_both_ok += 1
        c_rg = cand.get("rel_grad")
        b_rg = base.get("rel_grad")
        if c_rg is not None and b_rg is not None:
            cf, bf = float(c_rg), float(b_rg)
            if math.isfinite(cf) and math.isfinite(bf):
                if cf < bf - 1e-15:
                    wins += 1
                elif cf > bf + 1e-15:
                    losses += 1
                else:
                    ties += 1
                if bf > 0.0 and cf > 0.0:
                    rel_ratios.append(cf / bf)

        c_ef = cand.get("e_final")
        b_ef = base.get("e_final")
        if c_ef is not None and b_ef is not None:
            cef, bef = float(c_ef), float(b_ef)
            if math.isfinite(cef) and math.isfinite(bef):
                if cef < bef - 1e-12 * max(1.0, abs(bef)):
                    energy_wins += 1
                elif cef > bef + 1e-12 * max(1.0, abs(bef)):
                    energy_losses += 1

        c_w = cand.get("wall_ms")
        b_w = base.get("wall_ms")
        if c_w is not None and b_w is not None:
            cw, bw = float(c_w), float(b_w)
            if math.isfinite(cw) and math.isfinite(bw) and bw > 0.0 and cw > 0.0:
                wall_ratios.append(cw / bw)

    return {
        "n_pairs": n_pairs,
        "n_both_ok": n_both_ok,
        "n_cand_only_fail": n_cand_only_fail,
        "n_base_only_fail": n_base_only_fail,
        "n_both_fail": n_both_fail,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "win_rate": (float(wins) / float(n_pairs)) if n_pairs > 0 else None,
        "energy_wins": energy_wins,
        "energy_losses": energy_losses,
        "energy_win_rate": (float(energy_wins) / float(n_pairs)) if n_pairs > 0 else None,
        "rel_grad_ratio_cand_over_base": _robust_stats(rel_ratios, include_geom_mean=True),
        "wall_ms_ratio_cand_over_base": _robust_stats(wall_ratios, include_geom_mean=True),
    }


def compare_runs(
    candidate_rows: Sequence[Mapping[str, Any]],
    baseline_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute strictly paired comparison metrics (`candidate / baseline`, `< 1` = candidate better)."""
    cand_map = {_pair_key(r): r for r in candidate_rows}
    base_map = {_pair_key(r): r for r in baseline_rows}
    shared_keys = sorted(set(cand_map.keys()) & set(base_map.keys()))
    all_pairs = [(cand_map[key], base_map[key]) for key in shared_keys]

    families = sorted({key[0] for key in shared_keys})
    ks = sorted({key[3] for key in shared_keys})

    by_family_k: dict[str, dict[str, Any]] = {}
    for fam in families:
        by_family_k[fam] = {}
        for k in ks:
            grp = [(c, b) for c, b in all_pairs if c["family"] == fam and int(c["k"]) == k]
            if grp:
                by_family_k[fam][str(k)] = _compare_pair_group(grp)

    by_k: dict[str, Any] = {}
    for k in ks:
        grp = [(c, b) for c, b in all_pairs if int(c["k"]) == k]
        if grp:
            by_k[str(k)] = _compare_pair_group(grp)

    return {
        "n_matched": len(shared_keys),
        "unmatched_candidate": len(set(cand_map.keys()) - set(base_map.keys())),
        "unmatched_baseline": len(set(base_map.keys()) - set(cand_map.keys())),
        "overall": _compare_pair_group(all_pairs),
        "by_k": by_k,
        "by_family_k": by_family_k,
    }


def write_outputs(
    *,
    out_dir: Path,
    run_tag: str,
    rows: Sequence[Mapping[str, Any]],
    summary: Mapping[str, Any],
) -> tuple[Path, Path]:
    """Write strict RFC-8259 JSONL rows and summary JSON to `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"{run_tag}.jsonl"
    summary_path = out_dir / f"{run_tag}_summary.json"

    with jsonl_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(_sanitize_json(dict(row)), allow_nan=False) + "\n")

    summary_path.write_text(
        json.dumps(_sanitize_json(dict(summary)), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return jsonl_path, summary_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Paired development evaluation for NeDO numeric, NPCO v2, 1205/1208 original direct, "
            "and multi-scale learned optimizers through UnifiedSolver.solve_frame."
        ),
    )
    parser.add_argument(
        "--variant",
        type=str,
        required=True,
        choices=VARIANTS,
        help="Solver variant to evaluate: numeric|npco|1205|1208|ms",
    )
    parser.add_argument(
        "--inputs",
        type=Path,
        default=None,
        help="Inputs root containing reference/2026-12-05.pt and reference/2026-12-08.pt",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output directory for per-row JSONL and summary JSON",
    )
    parser.add_argument("--reuse-energy", action="store_true", help="Reuse the previous accepted trial for plain direct physics")
    parser.add_argument("--search", choices=("continuous_quad_cubic", "discrete_armijo", "first_accept_quad_backtrack"))
    parser.add_argument("--search-budget", type=int, help="Maximum trial energy evaluations, at least two")
    parser.add_argument("--cap-only", action="store_true", help="Remove search but retain global cap")
    parser.add_argument("--device", type=str, default="cuda", help="Evaluation device (e.g. cuda, cpu)")
    parser.add_argument("--count", type=int, default=6, help="Procedural samples per family")
    parser.add_argument("--seed", type=int, default=13731, help="Base deterministic sampler seed")
    parser.add_argument("--frames", type=int, default=1, help="Consecutive frames per trajectory")
    parser.add_argument(
        "--ks",
        type=str,
        default="5,8,15,20,30",
        help="Comma-separated iteration budgets K (each run fresh from identical initial states)",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Checkpoint path (required for ms; optional override for npco/1205/1208)",
    )
    parser.add_argument("--width", type=int, default=96, help="MultiScaleOptimizer hidden width (for ms)")
    parser.add_argument("--levels", type=int, default=3, help="MultiScaleOptimizer scale levels (for ms)")
    parser.add_argument(
        "--fusion",
        type=str,
        default="gated",
        choices=FUSIONS,
        help="MultiScaleOptimizer fusion mode (for ms)",
    )
    parser.add_argument(
        "--no-ls",
        action="store_true",
        help=(
            "Plain direct ablation: applies dataclasses.replace(oracle.step_policy, "
            "use_line_search=False, enable_tier1=False, disable_global_cap=True)"
        ),
    )
    parser.add_argument(
        "--families",
        type=str,
        default="proc_cloth,tet",
        help="Comma-separated procedural families to evaluate (default: proc_cloth,tet)",
    )
    parser.add_argument(
        "--baseline-jsonl",
        type=Path,
        default=None,
        help="Optional baseline per-row JSONL to attach paired comparisons to the summary JSON",
    )
    parser.add_argument(
        "--run-tag",
        type=str,
        default=None,
        help="Optional output filename stem (default: <variant>[_no_ls])",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.count < 1:
        raise ValueError(f"--count must be >= 1, got {args.count}")
    if args.frames < 1:
        raise ValueError(f"--frames must be >= 1, got {args.frames}")
    ks = parse_ks(args.ks)
    families = parse_families(args.families)
    device = torch.device(args.device)
    torch.manual_seed(int(args.seed))

    solver_spec = build_solver(
        variant=args.variant,
        device=device,
        inputs_dir=args.inputs,
        checkpoint=args.checkpoint,
        width=int(args.width),
        levels=int(args.levels),
        fusion=str(args.fusion),
    )

    if args.reuse_energy:
        if args.cap_only or args.no_ls or solver_spec.solver.direct_model is None:
            raise ValueError("Energy reuse requires a direct model with line search")
        solver_spec.solver.reuse_direct_energy = True
    if args.search is not None or args.search_budget is not None:
        if args.cap_only or args.no_ls or (args.search_budget is not None and args.search_budget < 2):
            raise ValueError("Search overrides require line search and at least two trials")
        cfg = solver_spec.solver.cfg
        solver_spec.solver.cfg = dataclasses.replace(
            cfg, ls_mode=args.search or cfg.ls_mode, max_ls_evals=args.search_budget or cfg.max_ls_evals,
        )
        solver_spec.solver_config = dataclasses.asdict(solver_spec.solver.cfg)
    # Sampling must be independent of model initialization.
    torch.manual_seed(int(args.seed))
    cases = build_eval_cases(
        device,
        count=int(args.count),
        seed=int(args.seed),
        families=families,
        no_ls=bool(args.no_ls),
        prefer_direct=solver_spec.solver.direct_model is not None,
    )
    if args.cap_only:
        if args.no_ls:
            raise ValueError("--cap-only and --no-ls are mutually exclusive")
        for case in cases:
            case.oracle._step_policy = dataclasses.replace(case.oracle.step_policy, use_line_search=False, enable_tier1=False)
    effective_policy = (
        dataclasses.asdict(cases[0].oracle.step_policy)
        if cases
        else dataclasses.asdict(StepPolicy())
    )

    if solver_spec.solver.direct_model is not None:
        effective_policy["enable_tier1"] = False

    # Warm each family separately. The measured solve still starts at the
    # original initial state with a fresh optimizer and graph-local caches.
    if device.type == "cuda":
        for family in families:
            warm = evaluate_cases(
                solver=solver_spec.solver, variant=args.variant,
                cases=[next(c for c in cases if c.family == family)], ks=(2,),
                frames=1, device=device, no_ls=not effective_policy["use_line_search"],
            )
            if warm[0]["failed"]:
                raise RuntimeError(f"Warmup failed: {warm[0]['failure_reason']}")

    rows = evaluate_cases(
        solver=solver_spec.solver,
        variant=args.variant,
        cases=cases,
        ks=ks,
        frames=int(args.frames),
        device=device,
        no_ls=not effective_policy["use_line_search"],
    )

    stats = summarize_rows(rows)
    paired_comparison: dict[str, Any] | None = None
    if args.baseline_jsonl is not None:
        base_rows = load_jsonl(args.baseline_jsonl)
        paired_comparison = {
            "baseline_jsonl": str(args.baseline_jsonl),
            **compare_runs(rows, base_rows),
        }

    run_tag = args.run_tag or (f"{args.variant}_cap" if args.cap_only else f"{args.variant}{'_no_ls' if args.no_ls else ''}")
    summary: dict[str, Any] = {
        "schema_version": 1,
        "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "git_sha": _git_head_short(),
        "torch_version": str(torch.__version__),
        "device": str(device),
        "device_name": (
            torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
        ),
        "run_tag": run_tag,
        "variant": args.variant,
        "no_ls": not effective_policy["use_line_search"],
        "cap_only": bool(args.cap_only),
        "search": args.search,
        "reuse_energy": args.reuse_energy,
        "search_budget": args.search_budget,
        "step_policy": effective_policy,
        "seed": int(args.seed),
        "count_per_family": int(args.count),
        "frames": int(args.frames),
        "ks": list(ks),
        "families": list(families),
        "checkpoint_path": solver_spec.checkpoint_path,
        "checkpoint_sha256": solver_spec.checkpoint_sha256,
        "num_params": solver_spec.num_params,
        "model_config": solver_spec.model_config,
        "solver_config": solver_spec.solver_config,
        "summary": stats,
    }
    if paired_comparison is not None:
        summary["paired_comparison"] = paired_comparison

    jsonl_path, summary_path = write_outputs(
        out_dir=args.out,
        run_tag=run_tag,
        rows=rows,
        summary=summary,
    )

    print(f"[mslopt-eval] variant={args.variant} no_ls={not effective_policy['use_line_search']} rows={len(rows)}", flush=True)
    for fam in stats["families"]:
        parts: list[str] = []
        for k in stats["ks"]:
            g = stats["by_family_k"][fam].get(str(k))
            if not g:
                continue
            med = g["rel_grad_ok"]["median"]
            med_s = f"{med:.4e}" if med is not None else "FAIL"
            w_med = g["wall_ms"]["median"]
            w_s = f"{w_med:.1f}ms" if w_med is not None else "n/a"
            parts.append(f"K={k}:med={med_s}(ok={g['n_ok']}/{g['n_total']},{w_s})")
        print(f"  {fam}: " + " | ".join(parts), flush=True)
    print(f"[mslopt-eval] wrote {jsonl_path} and {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
