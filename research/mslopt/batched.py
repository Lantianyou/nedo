#!/usr/bin/env python3
"""FAST batched multiscale learned-optimizer development study on external Tiny/NeDO simulator.

Scope: DEVELOPMENT STUDY ONLY (not production UnifiedSolver, not locked Core 13 / Extended 10 / HOI).
Uses external simulator code and reference weights from ``--inputs`` loaded lazily (never imports
``repeat.py`` and never imports external dependencies at module top level).

CLI example:
    python research/mslopt/batched.py \\
        --inputs /home/lantianyou/.local/share/nedo/reviews/mslopt-pilot-9lMLUdSA \\
        --out /tmp/mslopt_a0 \\
        --variant a0 --width 96 --steps 500 --seed 41 --device cuda \\
        --init 1205 --batch 8 --train-size 24
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch import nn

if TYPE_CHECKING:
    from nedo.network.multiscale import MultiScaleOptimizer as OptimizerModel

# Support running either as `python research/mslopt/batched.py` or `python -m research.mslopt.batched`
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import batched_data as bdata  # noqa: E402

TRAIN_K_HORIZONS: tuple[int, ...] = (5, 8, 12, 15, 20, 30)
TRAIN_FRAME_HORIZONS: tuple[int, ...] = (1, 2, 4)
POS_BLOWUP_LIMIT = 50.0
RES_BLOWUP_LIMIT = 1e6


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _atomic_write_json(path: Path, payload: Any) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=False) + "\n")


def _atomic_save_torch(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("wb") as handle:
            torch.save(payload, handle)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _git_sha(repo_root: Path) -> str:
    if (repo_root / ".nedo_sha").exists():
        return (repo_root / ".nedo_sha").read_text().strip()
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(device_str)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Requested device {device_str!r} but CUDA is not available")
    return dev


def _count_params(module: nn.Module) -> int:
    return sum(int(p.numel()) for p in module.parameters())


def _import_multiscale_optimizer() -> type[OptimizerModel]:
    """Lazily import ``MultiScaleOptimizer`` from local ``src/nedo/network/multiscale.py``."""
    bdata.ensure_local_src_on_path()
    from nedo.network.multiscale import MultiScaleOptimizer

    return MultiScaleOptimizer


@dataclass(frozen=True)
class VariantModelSpec:
    variant: str
    width: int
    base_width: int
    levels: int
    fusion: str
    depth: int
    initial_scale: float
    param_count: int
    target_match_params: int | None = None


def resolve_variant_model(
    variant: str,
    *,
    width: int,
    depth: int,
    initial_scale: float,
    seed: int,
) -> tuple[OptimizerModel, VariantModelSpec]:
    """Instantiate a trainable ``MultiScaleOptimizer`` for ``variant`` in ``a0..a10``."""
    MultiScaleOptimizer = _import_multiscale_optimizer()
    torch.manual_seed(int(seed))
    random.seed(int(seed))
    np.random.seed(int(seed) % (2**32 - 1))

    if variant == "a0":
        levels, fusion, actual_width, target_params = 1, "always", width, None
    elif variant == "a1":
        levels, fusion, actual_width, target_params = 2, "always", width, None
    elif variant == "a2":
        levels, fusion, actual_width, target_params = 3, "always", width, None
    elif variant == "a3":
        levels, fusion, actual_width, target_params = 3, "early", width, None
    elif variant == "a4":
        levels, fusion, actual_width, target_params = 3, "gated", width, None
    elif variant in ("a6", "a7"):
        levels, fusion, actual_width, target_params = 3, ("early_all" if variant == "a6" else "early_fine"), width, None
    elif variant in ("a8", "a9"):
        levels, fusion, actual_width, target_params = 3, ("early_direction" if variant == "a8" else "early_scale"), width, None
    elif variant == "a10":
        levels, fusion, actual_width, target_params = 3, "early_scale_fine", width, None
    elif variant == "a5":
        levels, fusion = 1, "always"
        ref_a4 = MultiScaleOptimizer(
            width=width, levels=3, fusion="gated", depth=depth, initial_scale=initial_scale
        )
        ref_a0 = MultiScaleOptimizer(
            width=width, levels=1, fusion="always", depth=depth, initial_scale=initial_scale
        )
        target_params = _count_params(ref_a4)
        base_params = max(1, _count_params(ref_a0))
        est = max(width, int(round(width * math.sqrt(float(target_params) / float(base_params)))))
        lo = max(width, est - 4)
        hi = est + 5
        best_w = width
        best_err = abs(base_params - target_params)
        for cand_w in range(lo, hi + 1):
            cand = MultiScaleOptimizer(
                width=cand_w, levels=1, fusion="always", depth=depth, initial_scale=initial_scale
            )
            err = abs(_count_params(cand) - target_params)
            # Prefer multiples of 4 on near-ties
            if err < best_err or (err == best_err and cand_w % 4 == 0 and best_w % 4 != 0):
                best_err = err
                best_w = cand_w
        actual_width = best_w
        del ref_a4, ref_a0
    else:
        raise ValueError(f"Unsupported trainable variant: {variant!r}")

    torch.manual_seed(int(seed))
    model = MultiScaleOptimizer(
        width=actual_width,
        levels=levels,
        fusion=fusion,
        depth=depth,
        initial_scale=initial_scale,
    )
    spec = VariantModelSpec(
        variant=variant,
        width=actual_width,
        base_width=width,
        levels=levels,
        fusion=fusion,
        depth=depth,
        initial_scale=initial_scale,
        param_count=_count_params(model),
        target_match_params=target_params,
    )
    return model, spec


def maybe_warm_start_model(
    model: nn.Module,
    spec: VariantModelSpec,
    *,
    init_mode: str,
    inputs_dir: Path,
) -> dict[str, Any]:
    """Load NeDO 1205/1208 backbone via ``model.load_backbone(ckpt['network'])`` when compatible."""
    info: dict[str, Any] = {
        "init_requested": init_mode,
        "init_applied": "scratch",
        "warm_started": False,
        "warm_start_path": None,
        "warm_start_note": None,
    }
    if init_mode == "scratch":
        return info

    fname = "2026-12-05.pt" if init_mode == "1205" else "2026-12-08.pt"
    ckpt_path = inputs_dir / "reference" / fname
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Requested warm-start checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    net_cfg = ckpt.get("config", {}).get("network", {})
    ckpt_w = int(net_cfg.get("width", 96))
    ckpt_d = int(net_cfg.get("depth", 1))
    info["warm_start_path"] = str(ckpt_path)

    if spec.width % ckpt_w or spec.depth != ckpt_d:
        raise ValueError(
            f"Incompatible --init, specify --init scratch: model(width={spec.width}, depth={spec.depth}) "
            f"!= ckpt(width={ckpt_w}, depth={ckpt_d})"
        )

    info["width_multiplier"] = spec.width // ckpt_w
    load_fn = getattr(model, "load_widened_backbone" if spec.width != ckpt_w else "load_backbone", None)
    if load_fn is None:
        raise AttributeError("MultiScaleOptimizer is missing required .load_backbone(state_dict) method")
    ret = load_fn(ckpt["network"])

    info["init_applied"] = init_mode
    info["warm_started"] = True
    if ret is not None:
        info["warm_start_note"] = str(ret)
    return info


# ---------------------------------------------------------------------------
# Shared Optimizer Step Loop (IDENTICAL for Train and Eval)
# ---------------------------------------------------------------------------

StepFn = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int],
    tuple[torch.Tensor, torch.Tensor],
]


@dataclass
class StepOutputs:
    x_next: torch.Tensor
    g_next: torch.Tensor
    next_last_grad: torch.Tensor
    actual_step: torch.Tensor
    next_log_scale: torch.Tensor
    dx_free: torch.Tensor


def run_optimizer_step(
    *,
    step_fn: StepFn,
    pool: Any,
    x: torch.Tensor,
    grad: torch.Tensor,
    last_grad: torch.Tensor,
    last_step: torch.Tensor,
    log_scale: torch.Tensor,
    iteration: int,
    with_grad: bool,
    cuda_events: list[tuple[torch.cuda.Event, torch.cuda.Event, torch.cuda.Event]] | None = None,
    cpu_timers: list[float] | None = None,
) -> StepOutputs:
    """Single closed-loop step shared identically by training and evaluation.

    Uses actual projected displacement ``x_next - x`` as ``last_step`` and masked free gradient
    as ``last_grad`` in both train and eval.
    """
    ctx = torch.enable_grad() if with_grad else torch.no_grad()
    if cuda_events is not None:
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev2 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        with ctx:
            dx, next_log_scale = step_fn(
                grad,
                last_grad,
                last_step,
                log_scale,
                pool.pinned,
                iteration,
            )
            dx_free = dx.masked_fill(pool.pinned.unsqueeze(-1), 0.0)
        ev1.record()
        with torch.no_grad():
            x_next = pool.dat_and_sdf_project(x, (x + dx_free).detach())
            actual_step = x_next - x
            g_next = pool.compute_grads(x_next)
            next_last_grad = grad.detach() * pool.free_f
        ev2.record()
        cuda_events.append((ev0, ev1, ev2))
    elif cpu_timers is not None:
        t0 = time.perf_counter()
        with ctx:
            dx, next_log_scale = step_fn(
                grad,
                last_grad,
                last_step,
                log_scale,
                pool.pinned,
                iteration,
            )
            dx_free = dx.masked_fill(pool.pinned.unsqueeze(-1), 0.0)
        t1 = time.perf_counter()
        with torch.no_grad():
            x_next = pool.dat_and_sdf_project(x, (x + dx_free).detach())
            actual_step = x_next - x
            g_next = pool.compute_grads(x_next)
            next_last_grad = grad.detach() * pool.free_f
        t2 = time.perf_counter()
        cpu_timers[0] += t1 - t0
        cpu_timers[1] += t2 - t1
    else:
        with ctx:
            dx, next_log_scale = step_fn(
                grad,
                last_grad,
                last_step,
                log_scale,
                pool.pinned,
                iteration,
            )
            dx_free = dx.masked_fill(pool.pinned.unsqueeze(-1), 0.0)
        with torch.no_grad():
            x_next = pool.dat_and_sdf_project(x, (x + dx_free).detach())
            actual_step = x_next - x
            g_next = pool.compute_grads(x_next)
            next_last_grad = grad.detach() * pool.free_f

    return StepOutputs(
        x_next=x_next.detach(),
        g_next=g_next.detach(),
        next_last_grad=next_last_grad.detach(),
        actual_step=actual_step.detach(),
        next_log_scale=next_log_scale,
        dx_free=dx_free,
    )


def compute_w1_projected_grad_loss(
    *,
    dx_free: torch.Tensor,
    next_log_scale: torch.Tensor,
    g_next: torch.Tensor,
    x_next: torch.Tensor,
    free_f: torch.Tensor,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """W=1 self-supervised surrogate via detached next physical gradient at projected position.

    Differentiates ``<stop_grad(g_next_free), dx_free> / D_b`` w.r.t. BOTH direction and scale,
    where ``D_b = stop_grad(||g_next_free||_2 * sqrt(3 * N_free) * mean(exp(next_log_scale)))``.
    """
    g_next_free = g_next.detach() * free_f
    g_norm = g_next_free.norm(dim=(1, 2))
    finite_g = torch.isfinite(g_next_free).all(dim=(1, 2)) & torch.isfinite(g_norm)
    finite_dx = torch.isfinite(dx_free).all(dim=(1, 2))
    finite_ls = torch.isfinite(next_log_scale).all(dim=(1, 2))
    finite_x = torch.isfinite(x_next).all(dim=(1, 2)) & (
        x_next.abs().amax(dim=(1, 2)) < POS_BLOWUP_LIMIT
    )
    valid = finite_g & finite_dx & finite_ls & finite_x & (g_norm > 1e-12)
    if not bool(valid.any()):
        return None, valid

    n_free_dofs = (free_f.sum(dim=(1, 2)) * 3.0).clamp_min(1.0)
    scale_mag = next_log_scale.detach().exp().mean(dim=(1, 2)).clamp_min(1e-12)
    denom = (g_norm * n_free_dofs.sqrt() * scale_mag).clamp_min(1e-12).detach()
    dot = (g_next_free * dx_free).sum(dim=(1, 2))
    per_sample = dot / denom
    valid = valid & torch.isfinite(per_sample) & (per_sample.abs() < 1e6)
    if not bool(valid.any()):
        return None, valid

    return per_sample[valid].mean(), valid


def _component_grad_norms(model: nn.Module) -> dict[str, float]:
    """Group parameter gradient L2 norms to verify coarse/gate/direction/scale gradient flow."""
    buckets: dict[str, float] = {
        "total": 0.0,
        "input_encoder": 0.0,
        "fine_blocks": 0.0,
        "coarse_or_multi": 0.0,
        "gate": 0.0,
        "direction_head": 0.0,
        "scale_head": 0.0,
    }
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        sq = float(p.grad.detach().float().square().sum().item())
        buckets["total"] += sq
        low = name.lower()
        if "gate" in low or "alpha" in low or "fuse" in low or "weight_net" in low:
            buckets["gate"] += sq
        elif any(
            k in low
            for k in ("c1_proj", "c2_proj", "coarse", "super", "level", "c_proj", "s_proj", "multi")
        ):
            buckets["coarse_or_multi"] += sq
        elif "scale_head" in low:
            buckets["scale_head"] += sq
        elif "direction_head" in low:
            buckets["direction_head"] += sq
        elif "input_encoder" in low:
            buckets["input_encoder"] += sq
        else:
            buckets["fine_blocks"] += sq
    return {k: math.sqrt(v) for k, v in buckets.items()}


def _save_numbered_checkpoint_and_ready(
    out_dir: Path,
    *,
    step: int,
    model: nn.Module,
    spec: VariantModelSpec,
    metadata: dict[str, Any],
) -> tuple[Path, Path]:
    """Atomically write numbered checkpoint ``ckpt_XXXXXX.pt`` followed by ``ckpt_XXXXXX.ready``."""
    ckpt_dir = out_dir / "checkpoints"
    ckpt_path = ckpt_dir / f"ckpt_{step:06d}.pt"
    ready_path = ckpt_dir / f"ckpt_{step:06d}.ready"
    sd_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    payload: dict[str, Any] = {
        "schema_version": 1,
        "scope": bdata.STUDY_SCOPE,
        "variant": spec.variant,
        "step": int(step),
        "state_dict": sd_cpu,
        "network": sd_cpu,
        "model_config": asdict(spec),
        "metadata": dict(metadata),
    }
    _atomic_save_torch(ckpt_path, payload)

    ready_payload = {
        "schema_version": 1,
        "scope": bdata.STUDY_SCOPE,
        "step": int(step),
        "variant": spec.variant,
        "ckpt": str(ckpt_path),
        "ckpt_name": ckpt_path.name,
        "param_count": spec.param_count,
        "created": time.time(),
    }
    _atomic_write_json(ready_path, ready_payload)
    return ckpt_path, ready_path


# ---------------------------------------------------------------------------
# External Frozen Reference Adapters (NeDO 1205/1208 & Tiny v2/v3)
# ---------------------------------------------------------------------------

@dataclass
class EvalAdapter:
    name: str
    kind: str
    initial_scale: float
    param_count: int
    metadata: dict[str, Any]
    make_step_fn: Callable[[bdata.EvalBatch], tuple[StepFn, float]]


def make_multiscale_adapter(
    name: str,
    model: nn.Module,
    spec: VariantModelSpec,
    meta: dict[str, Any],
    device: torch.device,
) -> EvalAdapter:
    bdata.ensure_local_src_on_path()
    from nedo.network.multiscale import get_topology_hierarchy

    def _make(batch: bdata.EvalBatch) -> tuple[StepFn, float]:
        mesh_graph = batch.mesh_graph
        build_s = 0.0
        if spec.levels >= 2:
            _sync_device(device)
            t0 = time.perf_counter()
            get_topology_hierarchy(mesh_graph, spec.levels)
            _sync_device(device)
            build_s = time.perf_counter() - t0

        def _step(
            grad: torch.Tensor,
            last_grad: torch.Tensor,
            last_step: torch.Tensor,
            log_scale: torch.Tensor,
            pinned: torch.Tensor,
            iteration: int,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return model(grad, last_grad, last_step, log_scale, pinned, mesh_graph, iteration)

        return _step, build_s

    return EvalAdapter(
        name=name,
        kind="multiscale",
        initial_scale=spec.initial_scale,
        param_count=spec.param_count,
        metadata={**asdict(spec), **meta},
        make_step_fn=_make,
    )


def build_reference_adapters(inputs_dir: Path, device: torch.device) -> list[EvalAdapter]:
    """Load frozen NeDO 1205/1208 & Tiny v2/v3 adapters from external ``inputs_dir``."""
    _, v3 = bdata.load_external_tiny_modules(inputs_dir)
    ref_state_mod, ref_net_mod = bdata.load_external_reference_modules(inputs_dir)
    adapters: list[EvalAdapter] = []

    # 1. External NeDO 1205 and 1208 frozen checkpoints
    for tag, fname in (("nedo_1205", "2026-12-05.pt"), ("nedo_1208", "2026-12-08.pt")):
        ckpt_path = inputs_dir / "reference" / fname
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing external NeDO checkpoint: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        ncfg = ckpt["config"]["network"]
        net = ref_net_mod.LearnedOptimizer(
            width=int(ncfg["width"]),
            depth=int(ncfg["depth"]),
            initial_scale=float(ncfg["initial_scale"]),
        )
        net.load_state_dict(ckpt["network"], strict=True)
        net = net.to(device=device).eval()
        for p in net.parameters():
            p.requires_grad_(False)
        init_scale = float(ncfg["initial_scale"])

        def _make_nedo(
            batch: bdata.EvalBatch,
            _net: Any = net,
            _ref_state: Any = ref_state_mod,
            _ref_net: Any = ref_net_mod,
            _dev: torch.device = device,
        ) -> tuple[StepFn, float]:
            _sync_device(_dev)
            t0 = time.perf_counter()
            packed_graph, lengths, node_ids = bdata.packed_ref_graph_from_tiny_pool(
                batch.pool, _ref_net, device=_dev
            )
            _sync_device(_dev)
            build_s = time.perf_counter() - t0
            b_size = int(batch.pool.B)
            n_verts = int(batch.pool.N)

            def _step(
                grad: torch.Tensor,
                last_grad: torch.Tensor,
                last_step: torch.Tensor,
                log_scale: torch.Tensor,
                pinned: torch.Tensor,
                iteration: int,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                del iteration
                hist = _ref_state.History(
                    last_grad.reshape(b_size * n_verts, 3),
                    last_step.reshape(b_size * n_verts, 3),
                    log_scale,
                )
                feats, _ = _ref_net.packed_node_features(
                    gradient=grad.reshape(b_size * n_verts, 3),
                    history=hist,
                    pinned=pinned.reshape(b_size * n_verts),
                    lengths=lengths,
                    node_ids=node_ids,
                )
                upd_flat, next_ls = _net.forward_packed(
                    feats, packed_graph, log_scale, lengths, node_ids
                )
                return upd_flat.reshape(b_size, n_verts, 3), next_ls

            return _step, build_s

        adapters.append(
            EvalAdapter(
                name=tag,
                kind="external_nedo_reference",
                initial_scale=init_scale,
                param_count=_count_params(net),
                metadata={
                    "source_ckpt": str(ckpt_path),
                    "width": int(ncfg["width"]),
                    "depth": int(ncfg["depth"]),
                    "initial_scale": init_scale,
                },
                make_step_fn=_make_nedo,
            )
        )

    # 2. External TinyNeDO v2 (2-level) and v3 (3-level) frozen weights
    v2_bin = inputs_dir / "weights" / "tiny_nedo_v2_w32.f32.bin"
    v3_bin = inputs_dir / "weights" / "tiny_nedo_v3_w32.f32.bin"
    if not v2_bin.is_file() or not v3_bin.is_file():
        raise FileNotFoundError(f"Missing external Tiny weights under {inputs_dir / 'weights'}")

    tiny_v2 = v3.TinyNeDOv3().eval()
    tiny_v2.load_from_v2_f32_bin(v2_bin)
    tiny_v2 = tiny_v2.to(device=device).eval()
    for p in tiny_v2.parameters():
        p.requires_grad_(False)

    tiny_v3 = v3.TinyNeDOv3().eval()
    raw_v3 = np.fromfile(v3_bin, dtype=np.float32)
    if raw_v3.size != 13384:
        raise ValueError(f"Expected 13384 float32 weights in {v3_bin}, got {raw_v3.size}")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_base = Path(tmpdir) / "v2_base.f32.bin"
        raw_v3[:11272].tofile(tmp_base)
        tiny_v3.load_from_v2_f32_bin(tmp_base)
        with torch.no_grad():
            for off, layer in (
                (11272, tiny_v3.blocks[0].s_proj1),
                (12328, tiny_v3.blocks[0].s_proj2),
            ):
                layer.weight.copy_(torch.from_numpy(raw_v3[off : off + 1024].reshape(32, 32).T.copy()))
                layer.bias.copy_(torch.from_numpy(raw_v3[off + 1024 : off + 1056].copy()))
        v3.export_webgpu_weights_v3(tiny_v3, Path(tmpdir))
        rt = np.fromfile(Path(tmpdir) / "tiny_nedo_v3_w32.f32.bin", dtype=np.float32)
        if not np.array_equal(raw_v3, rt):
            raise RuntimeError("TinyNeDO v3 weight roundtrip mismatch")
    tiny_v3 = tiny_v3.to(device=device).eval()
    for p in tiny_v3.parameters():
        p.requires_grad_(False)

    for tag, model_t, use_l2, bin_path in (
        ("tiny_v2", tiny_v2, False, v2_bin),
        ("tiny_v3", tiny_v3, True, v3_bin),
    ):
        def _make_tiny(
            batch: bdata.EvalBatch,
            _m: nn.Module = model_t,
            _l2: bool = use_l2,
        ) -> tuple[StepFn, float]:
            pool_graph = batch.pool.graph
            free_f = batch.pool.free_f

            def _step(
                grad: torch.Tensor,
                last_grad: torch.Tensor,
                last_step: torch.Tensor,
                log_scale: torch.Tensor,
                pinned: torch.Tensor,
                iteration: int,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                del pinned, iteration
                upd, _, next_ls, _ = _m(
                    grad, last_grad, last_step, log_scale, free_f, pool_graph, use_level2=_l2
                )
                return upd, next_ls

            return _step, 0.0

        active_params = (
            _count_params(model_t)
            if use_l2
            else _count_params(model_t)
            - _count_params(model_t.blocks[0].s_proj1)
            - _count_params(model_t.blocks[0].s_proj2)
        )
        adapters.append(
            EvalAdapter(
                name=tag,
                kind="external_tiny_reference",
                initial_scale=float(model_t.initial_scale),
                param_count=active_params,
                metadata={
                    "source_weights": str(bin_path),
                    "width": int(model_t.width),
                    "depth": int(model_t.depth),
                    "use_level2": bool(use_l2),
                    "initial_scale": float(model_t.initial_scale),
                },
                make_step_fn=_make_tiny,
            )
        )

    return adapters


# ---------------------------------------------------------------------------
# Batched Fresh Cloth Training Loop
# ---------------------------------------------------------------------------

@torch.no_grad()
def _restore_reset_slots(
    pool: Any, indices: torch.Tensor, x: torch.Tensor, grad: torch.Tensor,
    last_grad: torch.Tensor, last_step: torch.Tensor, log_scale: torch.Tensor,
    initial_scale: float,
) -> None:
    """Restore the selected state, including history. Indexed reads return copies."""
    x[indices] = pool.candidate[indices]
    grad[indices] = pool.compute_grads(x)[indices]
    last_grad[indices] = 0
    last_step[indices] = 0
    log_scale[indices] = math.log(initial_scale)


def train_variant(
    *,
    model: nn.Module,
    spec: VariantModelSpec,
    inputs_dir: Path,
    out_dir: Path,
    device: torch.device,
    steps: int,
    seed: int,
    batch: int,
    train_size: int,
    lr: float,
    min_lr: float,
    weight_decay: float,
    grad_clip: float,
    log_every: int,
    save_every: int,
    run_metadata: dict[str, Any],
) -> dict[str, Any]:
    """Train a single variant on fresh batched cloth via W=1 detached projected-grad loss."""
    model.train()
    pool, mesh_graph = bdata.build_train_cloth_pool(
        inputs_dir, device, batch=batch, train_size=train_size, seed=seed
    )

    def _train_step_fn(
        grad: torch.Tensor,
        last_grad: torch.Tensor,
        last_step: torch.Tensor,
        log_scale: torch.Tensor,
        pinned: torch.Tensor,
        iteration: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return model(grad, last_grad, last_step, log_scale, pinned, mesh_graph, iteration)

    if run_metadata.get("residual_loss"):
        from functools import partial

        from residual_loss import compute_residual_loss

        loss_fn = partial(compute_residual_loss, pool=pool)
    else:
        loss_fn = compute_w1_projected_grad_loss
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    warmup_steps = min(25, max(0, steps // 10))
    horizon_rng = random.Random(bdata.TRAIN_SEED_BASE + int(seed) * 997 + 17)
    reset_counter = 0

    def _next_reset_seed() -> int:
        nonlocal reset_counter
        reset_counter += 1
        return bdata.TRAIN_SEED_BASE + int(seed) * 10_000 + reset_counter * 13

    def _sample_k_horizon(remaining: int) -> int:
        if run_metadata.get("first_five"):
            return 5
        k_h = horizon_rng.choice(TRAIN_K_HORIZONS)
        if steps < 40 and remaining > 0:
            k_h = min(k_h, max(5, steps // 2))
        return int(k_h)

    all_slots = list(range(batch))
    bdata.reset_train_slots_seeded(pool, all_slots, max_horizon=1, reset_seed=_next_reset_seed())

    x = pool.candidate.detach().clone()
    grad = pool.compute_grads(x).detach()
    last_grad = torch.zeros_like(x)
    last_step = torch.zeros_like(x)
    log_scale = torch.full((batch, 1, 3), math.log(spec.initial_scale), device=device, dtype=x.dtype)
    iteration = 0
    k_horizon = _sample_k_horizon(steps)
    frame_idx = 0
    frame_horizon = int(horizon_rng.choice(TRAIN_FRAME_HORIZONS))

    log_path = out_dir / "train.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if log_path.exists():
        log_path.unlink()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    _sync_device(device)
    t_train_start = time.perf_counter()

    updates_total = 0
    skipped_total = 0
    invalid_grad_total = 0
    zero_grad_total = 0
    slot_resets_bad = 0
    saved_checkpoints: list[dict[str, Any]] = []
    last_loss_val = float("nan")
    last_comp_norms: dict[str, float] = {}

    with log_path.open("w", encoding="utf-8") as log_f:
        for step in range(1, steps + 1):
            # Warmup + cosine LR schedule
            if warmup_steps > 0 and step <= warmup_steps:
                cur_lr = lr * float(step) / float(warmup_steps)
            else:
                denom_s = max(1, steps - warmup_steps)
                prog = min(max(float(step - warmup_steps) / float(denom_s), 0.0), 1.0)
                cos_w = 0.5 * (1.0 + math.cos(math.pi * prog))
                cur_lr = min_lr + (lr - min_lr) * cos_w
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            t_step0 = time.perf_counter()
            g_before_norm = (grad * pool.free_f).norm(dim=(1, 2)).clamp_min(1e-12)

            out = run_optimizer_step(
                step_fn=_train_step_fn,
                pool=pool,
                x=x,
                grad=grad,
                last_grad=last_grad,
                last_step=last_step,
                log_scale=log_scale,
                iteration=iteration,
                with_grad=True,
            )

            loss, valid_mask = loss_fn(
                dx_free=out.dx_free,
                next_log_scale=out.next_log_scale,
                g_next=out.g_next,
                x_next=out.x_next,
                free_f=pool.free_f,
            )

            optimizer.zero_grad(set_to_none=True)
            grad_finite = False
            grad_effective = False
            grad_norm_val = 0.0
            comp_norms: dict[str, float] = {}
            loss_val = float("nan")

            if loss is not None and bool(torch.isfinite(loss)):
                loss_val = float(loss.detach().item())
                loss.backward()
                all_fin = True
                for p in model.parameters():
                    if p.grad is not None and not bool(torch.isfinite(p.grad).all()):
                        all_fin = False
                        break
                if all_fin:
                    comp_norms = _component_grad_norms(model)
                    raw_gn = comp_norms["total"]
                    grad_finite = math.isfinite(raw_gn)
                    if grad_finite and raw_gn > 1e-12:
                        gn_t = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                        grad_norm_val = float(gn_t.item()) if isinstance(gn_t, torch.Tensor) else float(gn_t)
                        if math.isfinite(grad_norm_val):
                            optimizer.step()
                            updates_total += 1
                            grad_effective = True
                        else:
                            skipped_total += 1
                            invalid_grad_total += 1
                    elif grad_finite:
                        skipped_total += 1
                        zero_grad_total += 1
                    else:
                        skipped_total += 1
                        invalid_grad_total += 1
                else:
                    optimizer.zero_grad(set_to_none=True)
                    skipped_total += 1
                    invalid_grad_total += 1
            else:
                skipped_total += 1
                invalid_grad_total += 1

            last_loss_val = loss_val
            if comp_norms:
                last_comp_norms = comp_norms

            # Advance closed-loop state using actual projected history
            with torch.no_grad():
                g_after_norm = (out.g_next * pool.free_f).norm(dim=(1, 2))
                step_ratio_med = float(
                    (g_after_norm[valid_mask] / g_before_norm[valid_mask]).median().item()
                ) if bool(valid_mask.any()) else float("nan")
                dx_rms = float(out.dx_free.detach().square().mean().sqrt().item())
                ls_mean = float(out.next_log_scale.detach().mean().item())

                x = out.x_next
                grad = out.g_next
                last_grad = out.next_last_grad
                last_step = out.actual_step
                log_scale = out.next_log_scale.detach()
                iteration += 1

                # Reset any diverged slots immediately so they never poison the batch
                bad_slots = (~valid_mask).nonzero(as_tuple=False).flatten().tolist()
                if bad_slots:
                    slot_resets_bad += len(bad_slots)
                    bdata.reset_train_slots_seeded(
                        pool, bad_slots, max_horizon=1, reset_seed=_next_reset_seed()
                    )
                    b_idx = torch.tensor(bad_slots, dtype=torch.long, device=device)
                    _restore_reset_slots(
                        pool, b_idx, x, grad, last_grad, last_step, log_scale, spec.initial_scale
                    )

                # End of sampled iteration horizon -> commit frame or reset fresh cloth
                if iteration >= k_horizon:
                    dt_exp = pool.dt.unsqueeze(-1)
                    v_next = (x - pool.x) / dt_exp.clamp_min(1e-6)
                    v_bad = (~torch.isfinite(v_next).all(dim=(1, 2))) | (
                        v_next.abs().amax(dim=(1, 2)) > 25.0
                    )
                    frame_idx += 1
                    if frame_idx >= frame_horizon or bool(v_bad.all()):
                        bdata.reset_train_slots_seeded(
                            pool, all_slots, max_horizon=1, reset_seed=_next_reset_seed()
                        )
                        frame_idx = 0
                        frame_horizon = int(horizon_rng.choice(TRAIN_FRAME_HORIZONS))
                    else:
                        pool.v.copy_(v_next)
                        pool.x.copy_(x)
                        pool.prepare_slots(all_slots)
                        bad_v_slots = v_bad.nonzero(as_tuple=False).flatten().tolist()
                        if bad_v_slots:
                            bdata.reset_train_slots_seeded(
                                pool, bad_v_slots, max_horizon=1, reset_seed=_next_reset_seed()
                            )
                    x = pool.candidate.detach().clone()
                    grad = pool.compute_grads(x).detach()
                    last_grad.zero_()
                    last_step.zero_()
                    log_scale.fill_(math.log(spec.initial_scale))
                    iteration = 0
                    k_horizon = _sample_k_horizon(steps - step)

            do_log = (step == 1) or (step == steps) or (log_every > 0 and step % log_every == 0)
            if do_log:
                _sync_device(device)
                elapsed_s = time.perf_counter() - t_train_start
                step_ms = (time.perf_counter() - t_step0) * 1000.0
                rec = {
                    "step": step,
                    "total_steps": steps,
                    "variant": spec.variant,
                    "seed": seed,
                    "lr": cur_lr,
                    "loss": None if not math.isfinite(loss_val) else loss_val,
                    "grad_norm": grad_norm_val,
                    "grad_finite": grad_finite,
                    "grad_effective": grad_effective,
                    "valid_batch_frac": float(valid_mask.float().mean().item()),
                    "updates_total": updates_total,
                    "skipped_total": skipped_total,
                    "invalid_grad_total": invalid_grad_total,
                    "zero_grad_total": zero_grad_total,
                    "grad_effective_rate": float(updates_total) / float(step),
                    "iteration_after": iteration,
                    "k_horizon": k_horizon,
                    "frame_idx": frame_idx,
                    "frame_horizon": frame_horizon,
                    "step_grad_ratio_med": None if not math.isfinite(step_ratio_med) else step_ratio_med,
                    "log_scale_mean": ls_mean,
                    "dx_rms": dx_rms,
                    "component_grad_norms": comp_norms,
                    "elapsed_s": elapsed_s,
                    "steps_per_sec": float(step) / max(elapsed_s, 1e-6),
                    "step_ms": step_ms,
                }
                log_f.write(json.dumps(rec) + "\n")
                log_f.flush()
                print(
                    f"[{spec.variant} step {step:5d}/{steps}] loss={loss_val:+.4f} "
                    f"gn={grad_norm_val:.3e} eff={updates_total}/{step} "
                    f"ratio={step_ratio_med:.4f} ls={ls_mean:.2f} "
                    f"({rec['steps_per_sec']:.1f} step/s)",
                    flush=True,
                )

            do_save = (step == steps) or (save_every > 0 and step % save_every == 0)
            if do_save:
                ckpt_meta = {
                    **run_metadata,
                    "step": step,
                    "updates_total": updates_total,
                    "skipped_total": skipped_total,
                    "grad_effective_rate": float(updates_total) / float(step),
                    "last_loss": None if not math.isfinite(last_loss_val) else last_loss_val,
                }
                ckpt_p, ready_p = _save_numbered_checkpoint_and_ready(
                    out_dir, step=step, model=model, spec=spec, metadata=ckpt_meta
                )
                saved_checkpoints.append(
                    {"step": step, "ckpt": str(ckpt_p), "ready": str(ready_p)}
                )

    _sync_device(device)
    train_wall_s = time.perf_counter() - t_train_start
    peak_mem_mb = (
        float(torch.cuda.max_memory_allocated(device)) / 1e6 if device.type == "cuda" else None
    )

    return {
        "steps": int(steps),
        "updates_total": int(updates_total),
        "skipped_total": int(skipped_total),
        "invalid_grad_total": int(invalid_grad_total),
        "zero_grad_total": int(zero_grad_total),
        "grad_effective_rate": float(updates_total) / float(max(1, steps)),
        "slot_resets_bad": int(slot_resets_bad),
        "final_loss": None if not math.isfinite(last_loss_val) else last_loss_val,
        "last_component_grad_norms": last_comp_norms,
        "train_wall_s": train_wall_s,
        "train_ms_per_step": (train_wall_s * 1000.0) / float(max(1, steps)),
        "peak_cuda_mem_mb": peak_mem_mb,
        "train_log": str(log_path),
        "checkpoints": saved_checkpoints,
    }


# ---------------------------------------------------------------------------
# Held-Out Fresh Closed-Loop Evaluation (K = 5 / 8 / 15 / 20 / 30)
# ---------------------------------------------------------------------------

def _summarize_values(vals: list[float]) -> dict[str, Any]:
    finite = [v for v in vals if math.isfinite(v) and v > 0.0]
    if not finite:
        return {"n_finite": 0, "median": None, "gmean": None, "p90": None, "max": None}
    finite_sorted = sorted(finite)
    p90_idx = min(len(finite_sorted) - 1, int(math.floor(0.9 * (len(finite_sorted) - 1))))
    gmean = math.exp(sum(math.log(max(v, 1e-30)) for v in finite) / float(len(finite)))
    return {
        "n_finite": len(finite),
        "median": float(statistics.median(finite_sorted)),
        "gmean": float(gmean),
        "p90": float(finite_sorted[p90_idx]),
        "max": float(finite_sorted[-1]),
    }


def _aggregate_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n_total = len(rows)
    n_failed = sum(int(r["failed"]) for r in rows)
    out: dict[str, Any] = {
        "n": n_total,
        "failed": n_failed,
        "failure_rate": float(n_failed) / float(max(1, n_total)),
    }
    for k in bdata.EVAL_KS:
        key = f"r_k{k}"
        stats = _summarize_values([float(r[key]) for r in rows])
        out[f"median_r_k{k}"] = stats["median"]
        out[f"gmean_r_k{k}"] = stats["gmean"]
        out[f"p90_r_k{k}"] = stats["p90"]
        out[f"n_finite_k{k}"] = stats["n_finite"]
    return out


@torch.no_grad()
def evaluate_adapter(
    *,
    adapter: EvalAdapter,
    eval_batches: list[bdata.EvalBatch],
    device: torch.device,
    variant_label: str,
    seed: int,
    init_label: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run fresh closed-loop evaluation at K=5/8/15/20/30 with GPU-synchronized timing."""
    max_k = max(bdata.EVAL_KS)
    ks_set = set(bdata.EVAL_KS)
    rows: list[dict[str, Any]] = []

    total_graph_build_s = 0.0
    total_model_fwd_s = 0.0
    total_physics_s = 0.0
    total_wall_s = 0.0
    total_batch_iters = 0
    use_cuda_events = device.type == "cuda"

    for eb in eval_batches:
        pool = eb.pool
        b_size = int(pool.B)
        step_fn, build_s = adapter.make_step_fn(eb)
        total_graph_build_s += build_s

        x = eb.initial_candidate.clone()
        grad = eb.initial_grad.clone()
        last_grad = torch.zeros_like(x)
        last_step = torch.zeros_like(x)
        log_scale = torch.full(
            (b_size, 1, 3), math.log(adapter.initial_scale), device=device, dtype=x.dtype
        )

        failed = [False] * b_size
        fail_iter = [-1] * b_size
        fail_reason = [""] * b_size
        recorded: dict[int, list[float]] = {k: [float("nan")] * b_size for k in bdata.EVAL_KS}

        cuda_events: list[tuple[torch.cuda.Event, torch.cuda.Event, torch.cuda.Event]] | None = (
            [] if use_cuda_events else None
        )
        cpu_timers: list[float] | None = None if use_cuda_events else [0.0, 0.0]
        _sync_device(device)
        t_batch0 = time.perf_counter()

        for it in range(max_k):
            k_done = it + 1
            out = run_optimizer_step(
                step_fn=step_fn,
                pool=pool,
                x=x,
                grad=grad,
                last_grad=last_grad,
                last_step=last_step,
                log_scale=log_scale,
                iteration=it,
                with_grad=False,
                cuda_events=cuda_events,
                cpu_timers=cpu_timers,
            )
            dx_free = out.dx_free
            next_ls = out.next_log_scale.detach()
            x_next = out.x_next
            actual_step = out.actual_step
            g_next = out.g_next
            next_last_grad = out.next_last_grad
            total_batch_iters += 1

            # Check per-sample health & isolate any failed slot so sibling slots stay unaffected
            dx_ok = torch.isfinite(dx_free).all(dim=(1, 2)) & torch.isfinite(next_ls).all(dim=(1, 2))
            x_ok = torch.isfinite(x_next).all(dim=(1, 2)) & (
                x_next.abs().amax(dim=(1, 2)) < POS_BLOWUP_LIMIT
            )
            g_ok = torch.isfinite(g_next).all(dim=(1, 2))
            res_vec = (g_next * pool.free_f).norm(dim=(1, 2)) / eb.g0_norm
            res_ok = torch.isfinite(res_vec) & (res_vec < RES_BLOWUP_LIMIT)
            slot_ok = dx_ok & x_ok & g_ok & res_ok

            if not bool(slot_ok.all()):
                for j in range(b_size):
                    if not failed[j] and not bool(slot_ok[j].item()):
                        failed[j] = True
                        fail_iter[j] = k_done
                        if not bool(dx_ok[j].item()):
                            fail_reason[j] = "nonfinite_dx_or_scale"
                        elif not bool(x_ok[j].item()):
                            fail_reason[j] = "pos_nonfinite_or_blowup"
                        elif not bool(g_ok[j].item()):
                            fail_reason[j] = "nonfinite_grad"
                        else:
                            fail_reason[j] = "residual_explosion"
                        # Freeze failed slot to initial state so remaining slots stay clean
                        x_next[j] = eb.initial_candidate[j]
                        g_next[j] = eb.initial_grad[j]
                        next_last_grad[j].zero_()
                        actual_step[j].zero_()
                        next_ls[j].fill_(math.log(adapter.initial_scale))

            x = x_next
            grad = g_next
            last_grad = next_last_grad
            last_step = actual_step
            log_scale = next_ls

            if k_done in ks_set:
                res_cpu = res_vec.detach().cpu().tolist()
                for j in range(b_size):
                    recorded[k_done][j] = float("nan") if failed[j] else float(res_cpu[j])

        _sync_device(device)
        total_wall_s += time.perf_counter() - t_batch0
        if cuda_events is not None:
            for ev0, ev1, ev2 in cuda_events:
                total_model_fwd_s += float(ev0.elapsed_time(ev1)) * 1e-3
                total_physics_s += float(ev1.elapsed_time(ev2)) * 1e-3
        elif cpu_timers is not None:
            total_model_fwd_s += cpu_timers[0]
            total_physics_s += cpu_timers[1]

        g0_cpu = eb.g0_norm.detach().cpu().tolist()
        for j in range(b_size):
            row: dict[str, Any] = {
                "model": adapter.name,
                "variant": variant_label,
                "seed": int(seed),
                "init": init_label,
                "sample_uid": eb.sample_uids[j],
                "family": eb.spec.family,
                "case_id": eb.spec.case_id,
                "dt_inv": int(eb.spec.dt_inv),
                "batch_seed": int(eb.spec.seed),
                "slot": int(j),
                "num_verts": int(pool.N),
                "contrast": float(eb.contrast[j]),
                "g0_norm": float(g0_cpu[j]),
                "failed": int(failed[j]),
                "fail_iter": int(fail_iter[j]),
                "fail_reason": fail_reason[j],
            }
            for k in bdata.EVAL_KS:
                row[f"r_k{k}"] = recorded[k][j]
            rows.append(row)

    by_family: dict[str, Any] = {}
    for fam in ("cloth", "tet"):
        fam_rows = [r for r in rows if r["family"] == fam]
        if fam_rows:
            by_family[fam] = _aggregate_rows(fam_rows)

    by_case: dict[str, Any] = {}
    case_ids = list(dict.fromkeys(r["case_id"] for r in rows))
    for cid in case_ids:
        by_case[cid] = _aggregate_rows([r for r in rows if r["case_id"] == cid])

    n_samples = len(rows)
    summary: dict[str, Any] = {
        "overall": _aggregate_rows(rows),
        "by_family": by_family,
        "by_case": by_case,
        "timing": {
            "device": str(device),
            "synchronized": True,
            "graph_build_s": total_graph_build_s,
            "eval_wall_s": total_wall_s,
            "total_end_to_end_s": total_graph_build_s + total_wall_s,
            "model_forward_s": total_model_fwd_s,
            "physics_step_s": total_physics_s,
            "ms_per_batch_iter": (total_wall_s * 1000.0) / float(max(1, total_batch_iters)),
            "ms_per_sample_30iter": (total_wall_s * 1000.0) / float(max(1, n_samples)),
            "model_forward_ms_per_batch_iter": (total_model_fwd_s * 1000.0) / float(max(1, total_batch_iters)),
        },
    }
    return rows, summary


def _compute_paired_reference_comparisons(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Paired sample-by-sample median ratios (<1 means model_a has lower residual than model_b)."""
    by_model_uid: dict[tuple[str, str], dict[str, Any]] = {
        (str(r["model"]), str(r["sample_uid"])): r for r in rows
    }
    models = list(dict.fromkeys(str(r["model"]) for r in rows))
    uids_by_fam: dict[str, list[str]] = {"cloth": [], "tet": []}
    seen_uids: set[str] = set()
    for r in rows:
        uid = str(r["sample_uid"])
        if uid not in seen_uids:
            seen_uids.add(uid)
            uids_by_fam.setdefault(str(r["family"]), []).append(uid)

    pairs_out: dict[str, Any] = {}
    for fam, uids in uids_by_fam.items():
        if not uids:
            continue
        fam_pairs: dict[str, Any] = {}
        for i, ma in enumerate(models):
            for mb in models[i + 1 :]:
                pair_key = f"{ma}_vs_{mb}"
                k_stats: dict[str, Any] = {}
                for k in bdata.EVAL_KS:
                    col = f"r_k{k}"
                    ratios: list[float] = []
                    for uid in uids:
                        ra = float(by_model_uid[(ma, uid)][col])
                        rb = float(by_model_uid[(mb, uid)][col])
                        if math.isfinite(ra) and math.isfinite(rb) and ra > 0.0 and rb > 0.0:
                            ratios.append(ra / rb)
                    if ratios:
                        k_stats[f"k{k}"] = {
                            "n_paired": len(ratios),
                            "median_ratio": float(statistics.median(ratios)),
                            "a_wins": sum(1 for x in ratios if x < 1.0),
                        }
                    else:
                        k_stats[f"k{k}"] = {"n_paired": 0, "median_ratio": None, "a_wins": 0}
                fam_pairs[pair_key] = k_stats
        pairs_out[fam] = fam_pairs
    return pairs_out


def _write_eval_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "model",
        "variant",
        "seed",
        "init",
        "sample_uid",
        "family",
        "case_id",
        "dt_inv",
        "batch_seed",
        "slot",
        "num_verts",
        "contrast",
        "g0_norm",
        *[f"r_k{k}" for k in bdata.EVAL_KS],
        "failed",
        "fail_iter",
        "fail_reason",
    ]
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for r in rows:
                writer.writerow(r)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="FAST batched multiscale learned-optimizer dev study (external Tiny/NeDO simulator)."
    )
    p.add_argument("--inputs", type=Path, required=True, help="External simulator/weights root directory")
    p.add_argument("--out", type=Path, required=True, help="Output directory for logs, checkpoints, CSV, JSON")
    p.add_argument(
        "--variant",
        type=str,
        required=True,
        choices=["a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "a8", "a9", "a10", "references"],
        help="Variant to train+eval (a0..a10) or frozen external reference suite (references)",
    )
    p.add_argument("--width", type=int, default=96, help="Base hidden width (default: 96)")
    p.add_argument("--depth", type=int, default=1, help="Graph block depth (default: 1)")
    p.add_argument("--initial-scale", type=float, default=1e-4, help="Initial step scale (default: 1e-4)")
    p.add_argument("--steps", type=int, default=500, help="Number of W=1 training optimizer steps")
    p.add_argument("--seed", type=int, default=41, help="Training RNG seed (eval manifest is fixed across seeds)")
    p.add_argument("--device", type=str, default="cuda", help="Compute device: cuda, cuda:N, cpu, auto")
    p.add_argument(
        "--init",
        type=str,
        default="1205",
        choices=["1205", "1208", "scratch"],
        help="Warm-start initialization when shape-compatible (1205, 1208, or scratch)",
    )
    p.add_argument("--batch", type=int, default=8, help="Batched fresh cloth training slots per step")
    p.add_argument("--train-size", type=int, default=24, help="Fresh single-layer cloth grid size NxN")
    p.add_argument("--lr", type=float, default=None, help="Peak AdamW LR (auto: 3e-4 warm-start, 1e-3 scratch)")
    p.add_argument("--min-lr", type=float, default=1e-5, help="Cosine final LR (default: 1e-5)")
    p.add_argument("--weight-decay", type=float, default=1e-5, help="AdamW weight decay (default: 1e-5)")
    p.add_argument("--grad-clip", type=float, default=1.0, help="Max global grad L2 norm (default: 1.0)")
    p.add_argument("--log-every", type=int, default=25, help="JSONL log cadence in steps")
    p.add_argument("--save-every", type=int, default=100, help="Atomic checkpoint + .ready cadence in steps")
    p.add_argument(
        "--eval-profile",
        type=str,
        default="standard",
        choices=["standard", "fast", "smoke"],
        help="Held-out evaluation suite size (standard=144, fast=72, smoke=6 samples)",
    )
    p.add_argument("--eval-offset", type=int, default=0, help="Independent procedural evaluation seed offset")
    p.add_argument("--residual-loss", action="store_true", help="Use two extra training probes for residual descent")
    p.add_argument("--freeze-backbone", action="store_true", help="Train only new residual and gate weights")
    p.add_argument("--first-five", action="store_true", help="Train only the first five steps of each frame")
    p.add_argument("--eval-only", action="store_true", help="Skip training and evaluate model/checkpoint directly")
    p.add_argument("--checkpoint", type=Path, default=None, help="Optional checkpoint .pt to load for --eval-only")
    p.add_argument("--cpu-threads", type=int, default=None, help="Optional torch.set_num_threads override on CPU")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if min(args.steps, args.batch, args.train_size, args.save_every) < 1:
        raise ValueError("steps, batch, train-size and save-every must be positive")
    inputs_dir = args.inputs.resolve()
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    device = _resolve_device(args.device)
    if device.type == "cpu" and args.cpu_threads is not None:
        torch.set_num_threads(int(args.cpu_threads))
    torch.set_float32_matmul_precision("highest")

    repo_root = bdata.ensure_local_src_on_path()
    git_sha = _git_sha(repo_root)
    input_digests = bdata.collect_input_digests(inputs_dir)

    print(
        f"[mslopt/batched] scope={bdata.STUDY_SCOPE} | variant={args.variant} | "
        f"device={device} | seed={args.seed} | eval_profile={args.eval_profile}",
        flush=True,
    )

    # Build fixed held-out eval suite (identical across variants and seeds)
    eval_batches, eval_manifest = bdata.build_eval_suite(
        inputs_dir,
        device,
        profile=args.eval_profile,
        seed_offset=args.eval_offset,
        train_size=args.train_size if args.variant != "references" else None,
    )
    _atomic_write_json(out_dir / "eval_manifest.json", eval_manifest)
    print(
        f"[mslopt/batched] eval suite ready: {eval_manifest['cloth_samples']} cloth + "
        f"{eval_manifest['tet_samples']} zero-shot tet "
        f"(manifest_sha256={eval_manifest['manifest_sha256'][:12]})",
        flush=True,
    )

    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else None
    run_meta: dict[str, Any] = {
        "scope": bdata.STUDY_SCOPE,
        "variant": args.variant,
        "seed": int(args.seed),
        "init_requested": args.init,
        "width": int(args.width),
        "depth": int(args.depth),
        "initial_scale": float(args.initial_scale),
        "steps": int(args.steps),
        "batch": int(args.batch),
        "train_size": int(args.train_size),
        "eval_profile": args.eval_profile,
        "eval_offset": args.eval_offset,
        "device": str(device),
        "gpu_name": gpu_name,
        "torch_version": str(torch.__version__),
        "git_sha": git_sha,
        "inputs_dir": str(inputs_dir),
        "input_sha256": input_digests,
        "eval_manifest_sha256": eval_manifest["manifest_sha256"],
    }

    all_eval_rows: list[dict[str, Any]] = []
    models_summary: dict[str, Any] = {}

    if args.variant == "references":
        adapters = build_reference_adapters(inputs_dir, device)
        for adapter in adapters:
            print(f"[mslopt/batched] evaluating reference '{adapter.name}' ({adapter.param_count:,} params)...", flush=True)
            rows, eval_sum = evaluate_adapter(
                adapter=adapter,
                eval_batches=eval_batches,
                device=device,
                variant_label="references",
                seed=args.seed,
                init_label="frozen",
            )
            all_eval_rows.extend(rows)
            models_summary[adapter.name] = {
                "kind": adapter.kind,
                "param_count": adapter.param_count,
                "metadata": adapter.metadata,
                "eval": eval_sum,
            }
            c_med = eval_sum["by_family"].get("cloth", {}).get("median_r_k20")
            t_med = eval_sum["by_family"].get("tet", {}).get("median_r_k20")
            print(
                f"  -> {adapter.name:10s} | cloth K20={c_med} | tet K20={t_med} | "
                f"failed={eval_sum['overall']['failed']}/{eval_sum['overall']['n']} | "
                f"wall={eval_sum['timing']['eval_wall_s']:.2f}s",
                flush=True,
            )
    else:
        model, spec = resolve_variant_model(
            args.variant,
            width=args.width,
            depth=args.depth,
            initial_scale=args.initial_scale,
            seed=args.seed,
        )
        warm_info = maybe_warm_start_model(
            model, spec, init_mode=args.init, inputs_dir=inputs_dir
        )
        if args.checkpoint is not None:
            ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
            sd = ckpt.get("state_dict") or ckpt.get("network") or ckpt
            model.load_state_dict(sd, strict=True)
            warm_info["loaded_checkpoint"] = str(args.checkpoint)

        if args.freeze_backbone:
            if spec.levels == 1 or not warm_info["warm_started"]:
                raise ValueError("Freezing requires an initialized backbone and new branches")
            if spec.fusion.startswith("early_") and not (args.first_five or args.eval_only):
                raise ValueError("Frozen early-only branches require --first-five")
            keys = model.backbone_keys()
            for name, param in model.named_parameters():
                param.requires_grad_(name not in keys)
        run_meta.update(residual_loss=args.residual_loss, freeze_backbone=args.freeze_backbone, first_five=args.first_five,
                        trainable=sum(p.numel() for p in model.parameters() if p.requires_grad))
        model = model.to(device=device)
        effective_lr = (
            float(args.lr)
            if args.lr is not None
            else (3e-4 if warm_info["warm_started"] else 1e-3)
        )
        run_meta.update(warm_info)
        run_meta["lr"] = effective_lr
        run_meta["model_config"] = asdict(spec)

        print(
            f"[mslopt/batched] model={spec.variant} width={spec.width} levels={spec.levels} "
            f"fusion={spec.fusion} params={spec.param_count:,} "
            f"(warm_started={warm_info['warm_started']}, init={warm_info['init_applied']}, lr={effective_lr:.1e})",
            flush=True,
        )

        train_summary: dict[str, Any] | None = None
        if not args.eval_only and args.steps > 0:
            train_summary = train_variant(
                model=model,
                spec=spec,
                inputs_dir=inputs_dir,
                out_dir=out_dir,
                device=device,
                steps=args.steps,
                seed=args.seed,
                batch=args.batch,
                train_size=args.train_size,
                lr=effective_lr,
                min_lr=args.min_lr,
                weight_decay=args.weight_decay,
                grad_clip=args.grad_clip,
                log_every=args.log_every,
                save_every=args.save_every,
                run_metadata=run_meta,
            )
        else:
            ckpt_p, ready_p = _save_numbered_checkpoint_and_ready(
                out_dir, step=0, model=model, spec=spec, metadata={**run_meta, "step": 0}
            )
            train_summary = {
                "steps": 0,
                "eval_only": True,
                "checkpoints": [{"step": 0, "ckpt": str(ckpt_p), "ready": str(ready_p)}],
            }

        model.eval()
        adapter = make_multiscale_adapter(spec.variant, model, spec, warm_info, device)
        rows, eval_sum = evaluate_adapter(
            adapter=adapter,
            eval_batches=eval_batches,
            device=device,
            variant_label=spec.variant,
            seed=args.seed,
            init_label=str(warm_info["init_applied"]),
        )
        all_eval_rows.extend(rows)
        models_summary[spec.variant] = {
            "kind": adapter.kind,
            "model_config": asdict(spec),
            "init": warm_info,
            "train": train_summary,
            "eval": eval_sum,
        }
        c_med = eval_sum["by_family"].get("cloth", {}).get("median_r_k20")
        t_med = eval_sum["by_family"].get("tet", {}).get("median_r_k20")
        print(
            f"[mslopt/batched] EVAL {spec.variant} | cloth K20={c_med} | tet K20={t_med} | "
            f"failed={eval_sum['overall']['failed']}/{eval_sum['overall']['n']} | "
            f"wall={eval_sum['timing']['eval_wall_s']:.2f}s",
            flush=True,
        )

    csv_path = out_dir / "eval_samples.csv"
    _write_eval_csv(csv_path, all_eval_rows)

    summary_payload: dict[str, Any] = {
        "schema_version": 1,
        "scope": bdata.STUDY_SCOPE,
        "disclaimer": (
            "Development study on external procedural Tiny/NeDO simulator; "
            "not production UnifiedSolver and not locked Core 13 / Extended 10 / HOI exam."
        ),
        "config": run_meta,
        "eval_manifest": {
            "path": str(out_dir / "eval_manifest.json"),
            "manifest_sha256": eval_manifest["manifest_sha256"],
            "eval_profile": eval_manifest["eval_profile"],
            "eval_ks": eval_manifest["eval_ks"],
            "total_samples": eval_manifest["total_samples"],
            "cloth_samples": eval_manifest["cloth_samples"],
            "tet_samples": eval_manifest["tet_samples"],
        },
        "eval_samples_csv": str(csv_path),
        "models": models_summary,
    }
    if args.variant == "references":
        summary_payload["paired_comparisons"] = _compute_paired_reference_comparisons(all_eval_rows)

    summary_path = out_dir / "summary.json"
    _atomic_write_json(summary_path, summary_payload)
    print(f"[mslopt/batched] wrote {summary_path} and {csv_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
