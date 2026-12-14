"""Compact 1208 learned optimizer compression via data-free surgery and CPU teacher distillation.

Compresses the 96-channel NeDO 1208 local optimizer (113,574 parameters) into a compact
:class:`nedo.network.multiscale.MultiScaleOptimizer` student (``levels=1``, default
``width=40`` -> 20,446 params or ``width=32`` -> 13,286 params, strictly ``<= 32,000`` params)
that drops directly into single or batched ``UnifiedSolver`` / ``unified_eval.py --variant ms``
inference with the exact same ``forward(..., iteration=0)`` signature.

Two complementary compression stages are provided:

1. **Data-free architecture-preserving surgery** (:func:`surgery_initialize_student`):
   - ``method="svd"`` (default): Computes a joint principal residual-stream subspace
     ``Q in R^{W_T x W_S}`` from all linear maps reading/writing the residual stream,
     projects residual-facing weights and LayerNorm affine parameters into ``Q``, and
     selects top importance-ranked neurons in every elementwise-nonlinearity sublayer
     (``input_encoder``, ``blocks.*.mlp``, ``direction_head``, ``scale_head``).
   - ``method="prune"``: Coordinate-aligned structured channel/neuron selection.

2. **Fast CPU teacher-imitation distillation** (:func:`distill_student`):
   - Supervises decoupled **feature-normalized** targets: bounded per-vertex direction
     ``tanh(direction_head(h)) in (-1, 1)^3`` (free vertices only), bounded per-axis log-scale
     controller ``2 * tanh(scale_head(mean(h)) / 2) - 1 in (-3, 1)^3``, and scale-normalized
     combined displacement ``dx_student / exp(next_log_scale_teacher)`` vs ``direction_teacher``.
   - Supports three data modes:
     (a) Pure synthetic CPU gradient/step histories (including diverse mesh topologies and
         teacher-driven SPD graph-Laplacian mini-rollouts for genuine on-policy histories),
     (b) Parent-provided native solver states (:class:`OptimizerStateSample` or matching dicts,
         with either on-the-fly teacher querying or precomputed teacher outputs),
     (c) Hybrid mixing of native states and synthetic histories (``synthetic_fraction > 0``).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from nedo.network.multiscale import (  # noqa: E402
    EARLY_LEVEL2_ITERS,
    MIN_LOG_SCALE,
    MultiScaleOptimizer,
    _free_rms,
    get_topology_hierarchy,
    soft_clip,
)
from nedo.numerics.coarsening import MeshGraph  # noqa: E402

MAX_STUDENT_PARAMS = 32_000
DEFAULT_STUDENT_WIDTH = 40
DEFAULT_TEACHER_PATH = Path(
    "/home/lantianyou/.local/share/nedo/reviews/mslopt-pilot-9lMLUdSA/reference/2026-12-08.pt"
)
VALID_INIT_METHODS = ("svd", "prune", "random")


def count_parameters(model: nn.Module) -> int:
    """Return total scalar parameter count of ``model``."""
    return sum(int(p.numel()) for p in model.parameters())


def build_student(
    width: int = DEFAULT_STUDENT_WIDTH,
    *,
    levels: int = 1,
    fusion: str = "always",
    depth: int = 1,
    initial_scale: float = 1e-4,
    max_params: int = MAX_STUDENT_PARAMS,
) -> MultiScaleOptimizer:
    """Construct a compact :class:`MultiScaleOptimizer` student enforcing ``<= max_params``."""
    model = MultiScaleOptimizer(
        width=int(width),
        levels=int(levels),
        fusion=str(fusion),
        depth=int(depth),
        initial_scale=float(initial_scale),
    )
    total = count_parameters(model)
    if total > int(max_params):
        raise ValueError(
            f"Student MultiScaleOptimizer(width={width}, levels={levels}, depth={depth}) has "
            f"{total:,} parameters, exceeding max_params={max_params:,}"
        )
    return model


def load_teacher(
    checkpoint_path: str | Path = DEFAULT_TEACHER_PATH,
    *,
    device: str | torch.device = "cpu",
) -> MultiScaleOptimizer:
    """Load an exact teacher :class:`MultiScaleOptimizer` from a reference or MS checkpoint."""
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Teacher checkpoint not found: {path}")
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(ckpt, Mapping):
        raise ValueError(f"Expected mapping checkpoint at {path}, got {type(ckpt).__name__}")

    if "model_config" in ckpt and isinstance(ckpt["model_config"], Mapping) and "state_dict" in ckpt:
        cfg = ckpt["model_config"]
        model = MultiScaleOptimizer(
            width=int(cfg.get("width", 96)),
            levels=int(cfg.get("levels", 1)),
            fusion=str(cfg.get("fusion", "always")),
            depth=int(cfg.get("depth", 1)),
            initial_scale=float(cfg.get("initial_scale", 1e-4)),
        )
        model.load_state_dict(ckpt["state_dict"], strict=True)
    elif "network" in ckpt and isinstance(ckpt["network"], Mapping):
        raw_cfg = ckpt.get("config", {})
        net_cfg = raw_cfg.get("network", {}) if isinstance(raw_cfg, Mapping) else {}
        network_sd = ckpt["network"]
        inferred_width = int(network_sd["input_encoder.0.weight"].shape[0])
        model = MultiScaleOptimizer(
            width=int(net_cfg.get("width", inferred_width)),
            levels=1,
            fusion="always",
            depth=int(net_cfg.get("depth", 1)),
            initial_scale=float(net_cfg.get("initial_scale", 1e-4)),
        )
        model.load_backbone(network_sd)
    else:
        raise KeyError(
            f"Unsupported teacher checkpoint format at {path}; expected 'network' or ('model_config', 'state_dict')"
        )

    return model.to(device=torch.device(device)).eval()


def _extract_backbone_state(teacher: MultiScaleOptimizer | Mapping[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], int, int, float]:
    """Return ``(backbone_sd, width, depth, initial_scale)`` from a teacher module or state dict."""
    if isinstance(teacher, MultiScaleOptimizer):
        keys = teacher.backbone_keys()
        sd = {k: v.detach().cpu().to(dtype=torch.float32).clone() for k, v in teacher.state_dict().items() if k in keys}
        return sd, teacher.width, teacher.depth, teacher.initial_scale

    if not isinstance(teacher, Mapping):
        raise TypeError(f"teacher must be a MultiScaleOptimizer or state_dict mapping, got {type(teacher).__name__}")
    sd = {k: v.detach().cpu().to(dtype=torch.float32).clone() for k, v in teacher.items()}
    if "input_encoder.0.weight" not in sd:
        raise KeyError("Teacher state_dict is missing 'input_encoder.0.weight'")
    width = int(sd["input_encoder.0.weight"].shape[0])
    depth = 0
    while f"blocks.{depth}.projection.weight" in sd:
        depth += 1
    if depth == 0:
        raise KeyError("Teacher state_dict has no blocks.*.projection.weight entries")
    return sd, width, depth, 1e-4


def surgery_initialize_student(
    teacher: MultiScaleOptimizer | Mapping[str, torch.Tensor],
    *,
    width: int = DEFAULT_STUDENT_WIDTH,
    method: str = "svd",
    max_params: int = MAX_STUDENT_PARAMS,
    device: str | torch.device = "cpu",
) -> MultiScaleOptimizer:
    """Data-free architecture-preserving surgery from teacher backbone into a compact student.

    Args:
        teacher: Exact teacher :class:`MultiScaleOptimizer` or its backbone ``state_dict``.
        width: Target student hidden width (e.g., ``32`` -> 13,286 params, ``40`` -> 20,446 params).
        method: ``"svd"`` (principal residual-stream subspace projection + neuron selection) or
            ``"prune"`` (coordinate-aligned structured pruning).
        max_params: Hard parameter ceiling (default ``32,000``).
        device: Target device for the returned student.

    Returns:
        Compact ``MultiScaleOptimizer(width=width, levels=1, fusion="always", depth=teacher.depth)``
        initialized deterministically from teacher weights without any data.
    """
    if method not in ("svd", "prune"):
        raise ValueError(f"surgery method must be 'svd' or 'prune', got {method!r}")

    sd, w_t, depth, initial_scale = _extract_backbone_state(teacher)
    w_s = int(width)
    if w_s <= 0 or w_s > w_t:
        raise ValueError(f"Student width must satisfy 1 <= width <= teacher width ({w_t}), got {w_s}")

    student = build_student(
        width=w_s,
        levels=1,
        fusion="always",
        depth=depth,
        initial_scale=initial_scale,
        max_params=max_params,
    )

    if w_s == w_t:
        student.load_backbone(sd)
        return student.to(device=torch.device(device))

    scale_comp = math.sqrt(float(w_t) / float(w_s))
    out: dict[str, torch.Tensor] = {}

    if method == "svd":
        # Joint symmetric residual-stream Gram matrix over all linear ops touching the residual stream.
        gram = torch.zeros((w_t, w_t), dtype=torch.float32)
        w_enc2 = sd["input_encoder.2.weight"]
        gram = gram + w_enc2 @ w_enc2.T

        out_w = sd["output_norm.weight"].abs().clamp_min(1e-3)
        w_dir0 = sd["direction_head.0.weight"] * out_w.unsqueeze(0)
        w_scl0 = sd["scale_head.0.weight"] * out_w.unsqueeze(0)
        gram = gram + w_dir0.T @ w_dir0 + w_scl0.T @ w_scl0

        for idx in range(depth):
            prefix = f"blocks.{idx}"
            n1_w = sd[f"{prefix}.norm1.weight"].abs().clamp_min(1e-3)
            n2_w = sd[f"{prefix}.norm2.weight"].abs().clamp_min(1e-3)
            w_proj = sd[f"{prefix}.projection.weight"]
            w_proj_in = w_proj * n1_w.unsqueeze(0)
            w_mlp0 = sd[f"{prefix}.mlp.0.weight"] * n2_w.unsqueeze(0)
            w_mlp2 = sd[f"{prefix}.mlp.2.weight"]
            gram = gram + w_proj @ w_proj.T + w_proj_in.T @ w_proj_in
            gram = gram + w_mlp0.T @ w_mlp0 + w_mlp2 @ w_mlp2.T

        _, evecs = torch.linalg.eigh(gram)
        # Orthonormal basis Q: [W_T, W_S] spanning top-W_S residual directions (descending).
        q = evecs[:, -w_s:].flip(1).contiguous()
        # Deterministic sign canonicalization so results do not flip across BLAS backends.
        max_rows = q.abs().argmax(dim=0)
        signs = torch.where(q[max_rows, torch.arange(w_s)] >= 0, 1.0, -1.0)
        q = q * signs.unsqueeze(0)

        def _proj_layernorm(weight: torch.Tensor, bias: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            # Diagonal of Q^T diag(weight) Q and Q^T bias.
            w_proj_ln = (q * weight.unsqueeze(1) * q).sum(dim=0)
            b_proj_ln = q.T @ bias
            return w_proj_ln, b_proj_ln

        enc2_proj = q.T @ sd["input_encoder.2.weight"]  # [W_S, W_T]
        enc_imp = sd["input_encoder.0.weight"].norm(dim=1) * enc2_proj.norm(dim=0)
        enc_idx = torch.topk(enc_imp, w_s).indices.sort().values

        dir0_proj = sd["direction_head.0.weight"] @ q  # [W_T, W_S]
        dir_imp = dir0_proj.norm(dim=1) * sd["direction_head.2.weight"].norm(dim=0)
        dir_idx = torch.topk(dir_imp, w_s).indices.sort().values

        scl0_proj = sd["scale_head.0.weight"] @ q  # [W_T, W_S]
        scl_imp = scl0_proj.norm(dim=1) * sd["scale_head.2.weight"].norm(dim=0)
        scl_idx = torch.topk(scl_imp, w_s).indices.sort().values

        out["input_encoder.0.weight"] = sd["input_encoder.0.weight"][enc_idx]
        out["input_encoder.0.bias"] = sd["input_encoder.0.bias"][enc_idx]
        out["input_encoder.2.weight"] = enc2_proj[:, enc_idx] * scale_comp
        out["input_encoder.2.bias"] = q.T @ sd["input_encoder.2.bias"]

        out["output_norm.weight"], out["output_norm.bias"] = _proj_layernorm(
            sd["output_norm.weight"], sd["output_norm.bias"]
        )

        out["direction_head.0.weight"] = dir0_proj[dir_idx]
        out["direction_head.0.bias"] = sd["direction_head.0.bias"][dir_idx]
        out["direction_head.2.weight"] = sd["direction_head.2.weight"][:, dir_idx] * scale_comp
        out["direction_head.2.bias"] = sd["direction_head.2.bias"].clone()

        out["scale_head.0.weight"] = scl0_proj[scl_idx]
        out["scale_head.0.bias"] = sd["scale_head.0.bias"][scl_idx]
        out["scale_head.2.weight"] = sd["scale_head.2.weight"][:, scl_idx] * scale_comp
        out["scale_head.2.bias"] = sd["scale_head.2.bias"].clone()

        for idx in range(depth):
            prefix = f"blocks.{idx}"
            out[f"{prefix}.norm1.weight"], out[f"{prefix}.norm1.bias"] = _proj_layernorm(
                sd[f"{prefix}.norm1.weight"], sd[f"{prefix}.norm1.bias"]
            )
            out[f"{prefix}.projection.weight"] = q.T @ sd[f"{prefix}.projection.weight"] @ q
            out[f"{prefix}.projection.bias"] = q.T @ sd[f"{prefix}.projection.bias"]
            out[f"{prefix}.norm2.weight"], out[f"{prefix}.norm2.bias"] = _proj_layernorm(
                sd[f"{prefix}.norm2.weight"], sd[f"{prefix}.norm2.bias"]
            )
            mlp0_proj = sd[f"{prefix}.mlp.0.weight"] @ q  # [4*W_T, W_S]
            mlp2_proj = q.T @ sd[f"{prefix}.mlp.2.weight"]  # [W_S, 4*W_T]
            mlp_imp = mlp0_proj.norm(dim=1) * mlp2_proj.norm(dim=0)
            mlp_idx = torch.topk(mlp_imp, 4 * w_s).indices.sort().values
            out[f"{prefix}.mlp.0.weight"] = mlp0_proj[mlp_idx]
            out[f"{prefix}.mlp.0.bias"] = sd[f"{prefix}.mlp.0.bias"][mlp_idx]
            out[f"{prefix}.mlp.2.weight"] = mlp2_proj[:, mlp_idx] * scale_comp
            out[f"{prefix}.mlp.2.bias"] = q.T @ sd[f"{prefix}.mlp.2.bias"]
    else:
        # Coordinate-aligned structured channel pruning.
        res_imp = torch.zeros(w_t, dtype=torch.float32)
        res_imp = res_imp + sd["input_encoder.2.weight"].norm(dim=1)
        res_imp = res_imp + sd["output_norm.weight"].abs()
        res_imp = res_imp + sd["direction_head.0.weight"].norm(dim=0)
        res_imp = res_imp + sd["scale_head.0.weight"].norm(dim=0)
        for idx in range(depth):
            prefix = f"blocks.{idx}"
            res_imp = res_imp + sd[f"{prefix}.norm1.weight"].abs() + sd[f"{prefix}.norm2.weight"].abs()
            res_imp = res_imp + sd[f"{prefix}.projection.weight"].norm(dim=0)
            res_imp = res_imp + sd[f"{prefix}.projection.weight"].norm(dim=1)
            res_imp = res_imp + sd[f"{prefix}.mlp.0.weight"].norm(dim=0)
            res_imp = res_imp + sd[f"{prefix}.mlp.2.weight"].norm(dim=1)
        res_idx = torch.topk(res_imp, w_s).indices.sort().values

        enc_imp = sd["input_encoder.0.weight"].norm(dim=1) * sd["input_encoder.2.weight"][res_idx].norm(dim=0)
        enc_idx = torch.topk(enc_imp, w_s).indices.sort().values
        dir_imp = sd["direction_head.0.weight"][:, res_idx].norm(dim=1) * sd["direction_head.2.weight"].norm(dim=0)
        dir_idx = torch.topk(dir_imp, w_s).indices.sort().values
        scl_imp = sd["scale_head.0.weight"][:, res_idx].norm(dim=1) * sd["scale_head.2.weight"].norm(dim=0)
        scl_idx = torch.topk(scl_imp, w_s).indices.sort().values

        out["input_encoder.0.weight"] = sd["input_encoder.0.weight"][enc_idx]
        out["input_encoder.0.bias"] = sd["input_encoder.0.bias"][enc_idx]
        out["input_encoder.2.weight"] = sd["input_encoder.2.weight"][res_idx][:, enc_idx] * scale_comp
        out["input_encoder.2.bias"] = sd["input_encoder.2.bias"][res_idx]
        out["output_norm.weight"] = sd["output_norm.weight"][res_idx]
        out["output_norm.bias"] = sd["output_norm.bias"][res_idx]
        out["direction_head.0.weight"] = sd["direction_head.0.weight"][dir_idx][:, res_idx] * scale_comp
        out["direction_head.0.bias"] = sd["direction_head.0.bias"][dir_idx]
        out["direction_head.2.weight"] = sd["direction_head.2.weight"][:, dir_idx] * scale_comp
        out["direction_head.2.bias"] = sd["direction_head.2.bias"].clone()
        out["scale_head.0.weight"] = sd["scale_head.0.weight"][scl_idx][:, res_idx] * scale_comp
        out["scale_head.0.bias"] = sd["scale_head.0.bias"][scl_idx]
        out["scale_head.2.weight"] = sd["scale_head.2.weight"][:, scl_idx] * scale_comp
        out["scale_head.2.bias"] = sd["scale_head.2.bias"].clone()

        for idx in range(depth):
            prefix = f"blocks.{idx}"
            mlp_imp = sd[f"{prefix}.mlp.0.weight"][:, res_idx].norm(dim=1) * sd[f"{prefix}.mlp.2.weight"][res_idx].norm(dim=0)
            mlp_idx = torch.topk(mlp_imp, 4 * w_s).indices.sort().values
            out[f"{prefix}.norm1.weight"] = sd[f"{prefix}.norm1.weight"][res_idx]
            out[f"{prefix}.norm1.bias"] = sd[f"{prefix}.norm1.bias"][res_idx]
            out[f"{prefix}.projection.weight"] = sd[f"{prefix}.projection.weight"][res_idx][:, res_idx] * scale_comp
            out[f"{prefix}.projection.bias"] = sd[f"{prefix}.projection.bias"][res_idx]
            out[f"{prefix}.norm2.weight"] = sd[f"{prefix}.norm2.weight"][res_idx]
            out[f"{prefix}.norm2.bias"] = sd[f"{prefix}.norm2.bias"][res_idx]
            out[f"{prefix}.mlp.0.weight"] = sd[f"{prefix}.mlp.0.weight"][mlp_idx][:, res_idx] * scale_comp
            out[f"{prefix}.mlp.0.bias"] = sd[f"{prefix}.mlp.0.bias"][mlp_idx]
            out[f"{prefix}.mlp.2.weight"] = sd[f"{prefix}.mlp.2.weight"][res_idx][:, mlp_idx] * scale_comp
            out[f"{prefix}.mlp.2.bias"] = sd[f"{prefix}.mlp.2.bias"][res_idx]

    student.load_backbone(out)
    return student.to(device=torch.device(device))


@dataclass(frozen=True)
class NormalizedPrediction:
    """Decoupled feature-normalized outputs matching :class:`MultiScaleOptimizer.forward`."""

    direction: torch.Tensor
    scale_delta: torch.Tensor
    next_log_scale: torch.Tensor
    dx: torch.Tensor
    pinned: torch.Tensor
    unbatched: bool


def extract_normalized_prediction(
    model: MultiScaleOptimizer,
    grad: torch.Tensor,
    last_grad: torch.Tensor,
    last_step: torch.Tensor,
    log_scale: torch.Tensor,
    pinned: torch.Tensor,
    graph: MeshGraph,
    iteration: int = 0,
) -> NormalizedPrediction:
    """Run ``model`` and return decoupled ``(direction, scale_delta, next_log_scale, dx)``.

    Matches :meth:`MultiScaleOptimizer.forward` numerically in FP32 while exposing the
    scale-invariant ``direction`` (``(-1, 1)^3``, zero on pinned vertices) and
    ``scale_delta`` (``(-3, 1)^3`` log-scale controller output) directly without
    ``_normalize_backward`` distorting relative loss weights during distillation.
    """
    if iteration < 0:
        raise ValueError(f"iteration must be non-negative, got {iteration}")

    grad_b, last_grad_b, last_step_b, log_scale_b, pinned_b, unbatched = model._normalize_inputs(
        grad, last_grad, last_step, log_scale, pinned, graph
    )
    batch, n_verts, _ = grad_b.shape
    if n_verts == 0:
        empty = grad_b.new_zeros((batch, 0, 3), dtype=torch.float32)
        zero_delta = log_scale_b.new_zeros((batch, 1, 3), dtype=torch.float32)
        next_ls = log_scale_b.to(dtype=torch.float32).clamp_min(MIN_LOG_SCALE)
        return NormalizedPrediction(
            direction=empty,
            scale_delta=zero_delta,
            next_log_scale=next_ls,
            dx=empty,
            pinned=pinned_b,
            unbatched=unbatched,
        )

    with torch.amp.autocast(device_type=grad_b.device.type, enabled=False):
        mask3 = pinned_b.unsqueeze(-1)
        raw_grad = grad_b.detach().to(dtype=torch.float32).masked_fill(mask3, 0.0)
        prev_grad = last_grad_b.to(dtype=torch.float32).masked_fill(mask3, 0.0)
        prev_step = last_step_b.to(dtype=torch.float32).masked_fill(mask3, 0.0)
        log_scale_f = log_scale_b.to(dtype=torch.float32)

        grad_rms = _free_rms(raw_grad, pinned_b)
        tiny = torch.finfo(torch.float32).tiny
        update_scale = log_scale_f.exp().clamp_min(tiny)

        g_hat = soft_clip(raw_grad / grad_rms)
        g_prev_hat = soft_clip(prev_grad / grad_rms)
        u_hat = soft_clip(prev_step / update_scale)
        features = torch.cat((g_hat, g_prev_hat, u_hat), dim=-1)

        early = iteration < EARLY_LEVEL2_ITERS
        fine_only = model.fusion in ("early_fine", "early_scale_fine")
        fine_control = fine_only and early
        split_head = early and model.fusion in ("early_direction", "early_scale", "early_scale_fine")
        use_coarse = not fine_only and (not model.fusion.startswith("early_") or early)
        hierarchy = get_topology_hierarchy(graph, model.levels) if model.levels >= 2 and use_coarse else None
        use_level2 = not (model.fusion == "early" and model.levels == 3 and iteration >= EARLY_LEVEL2_ITERS)

        gates: torch.Tensor | None = None
        if model.gate_net is not None and hierarchy is not None:
            gate_feats = model._compute_gate_features(
                raw_grad, prev_grad, prev_step, grad_rms, g_hat, u_hat, pinned_b, hierarchy
            )
            num_coarse = model.levels - 1
            gates = torch.sigmoid(model.gate_net(gate_feats)).reshape(batch, model.depth, num_coarse)

        hidden = model.input_encoder(features)
        local_hidden = hidden
        for idx, block in enumerate(model.blocks):
            if split_head:
                local_hidden = block(local_hidden, graph)
            g1 = gates[:, idx, 0].view(batch, 1, 1) if gates is not None else None
            g2 = gates[:, idx, 1].view(batch, 1, 1) if (gates is not None and model.levels >= 3) else None
            hidden = block(
                hidden,
                graph,
                hierarchy,
                gate1=g1,
                gate2=g2,
                use_level2=use_level2,
                fine_control=fine_control,
            )

        normalized = model.output_norm(hidden)
        dir_features = scale_features = normalized
        if split_head:
            if model.fusion == "early_direction":
                scale_features = model.output_norm(local_hidden)
            else:
                dir_features = model.output_norm(local_hidden)

        direction = torch.tanh(model.direction_head(dir_features)).masked_fill(mask3, 0.0)
        scale_delta = model.scale_controller(scale_features.mean(dim=1, keepdim=True))
        next_log_scale = (log_scale_f + scale_delta).clamp_min(MIN_LOG_SCALE)
        dx = (next_log_scale.exp() * direction).masked_fill(mask3, 0.0)

    return NormalizedPrediction(
        direction=direction,
        scale_delta=scale_delta,
        next_log_scale=next_log_scale,
        dx=dx,
        pinned=pinned_b,
        unbatched=unbatched,
    )


@dataclass(frozen=True)
class OptimizerStateSample:
    """Single or batched native/synthetic optimizer state for teacher supervision.

    Parent callers can pass native solver states either with only the optimizer inputs
    ``(grad, last_grad, last_step, log_scale, pinned, graph, iteration)`` so the teacher
    is queried automatically, or with precomputed teacher outputs
    (``teacher_direction`` & ``teacher_scale_delta``, or ``teacher_dx`` &
    ``teacher_next_log_scale``).
    """

    grad: torch.Tensor
    last_grad: torch.Tensor
    last_step: torch.Tensor
    log_scale: torch.Tensor
    pinned: torch.Tensor
    graph: MeshGraph
    iteration: int = 0
    teacher_direction: torch.Tensor | None = None
    teacher_scale_delta: torch.Tensor | None = None
    teacher_dx: torch.Tensor | None = None
    teacher_next_log_scale: torch.Tensor | None = None
    weight: float = 1.0


def coerce_state_sample(item: OptimizerStateSample | Mapping[str, Any]) -> OptimizerStateSample:
    """Convert a dict or :class:`OptimizerStateSample` into a normalized sample instance."""
    if isinstance(item, OptimizerStateSample):
        return item
    if not isinstance(item, Mapping):
        raise TypeError(f"Expected OptimizerStateSample or Mapping, got {type(item).__name__}")
    required = ("grad", "last_grad", "last_step", "log_scale", "pinned", "graph")
    missing = [k for k in required if k not in item]
    if missing:
        raise KeyError(f"State mapping missing required keys: {missing}")
    return OptimizerStateSample(
        grad=item["grad"],
        last_grad=item["last_grad"],
        last_step=item["last_step"],
        log_scale=item["log_scale"],
        pinned=item["pinned"],
        graph=item["graph"],
        iteration=int(item.get("iteration", 0)),
        teacher_direction=item.get("teacher_direction"),
        teacher_scale_delta=item.get("teacher_scale_delta"),
        teacher_dx=item.get("teacher_dx"),
        teacher_next_log_scale=item.get("teacher_next_log_scale"),
        weight=float(item.get("weight", 1.0)),
    )


def _move_graph(graph: MeshGraph, device: torch.device) -> MeshGraph:
    if graph.row_ptr.device == device and graph.neighbors.device == device:
        return graph
    return MeshGraph(
        neighbors=graph.neighbors.to(device=device),
        row_ptr=graph.row_ptr.to(device=device),
    )


def _canonicalize_target_direction(
    direction: torch.Tensor,
    pinned_b: torch.Tensor,
    unbatched: bool,
) -> torch.Tensor:
    dir_b = direction.unsqueeze(0) if (unbatched and direction.ndim == 2) else direction
    return dir_b.to(dtype=torch.float32).masked_fill(pinned_b.unsqueeze(-1), 0.0)


def _canonicalize_target_scale(scale: torch.Tensor, unbatched: bool) -> torch.Tensor:
    scale_b = scale.unsqueeze(0) if (unbatched and scale.ndim == 2) else scale
    return scale_b.to(dtype=torch.float32)


def resolve_teacher_targets(
    sample: OptimizerStateSample,
    teacher: MultiScaleOptimizer | None,
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return normalized ``(target_direction [B, N, 3], target_scale_delta [B, 1, 3])``."""
    grad = sample.grad.to(device=device)
    last_grad = sample.last_grad.to(device=device)
    last_step = sample.last_step.to(device=device)
    log_scale = sample.log_scale.to(device=device)
    pinned = sample.pinned.to(device=device, dtype=torch.bool)
    graph = _move_graph(sample.graph, device)

    _, _, _, log_scale_b, pinned_b, unbatched = MultiScaleOptimizer._normalize_inputs(
        grad, last_grad, last_step, log_scale, pinned, graph
    )

    if sample.teacher_direction is not None and sample.teacher_scale_delta is not None:
        t_dir = _canonicalize_target_direction(sample.teacher_direction.to(device=device), pinned_b, unbatched)
        t_delta = _canonicalize_target_scale(sample.teacher_scale_delta.to(device=device), unbatched)
        return t_dir.detach(), t_delta.detach()

    if sample.teacher_dx is not None and sample.teacher_next_log_scale is not None:
        dx_b = _canonicalize_target_direction(sample.teacher_dx.to(device=device), pinned_b, unbatched)
        next_ls_b = _canonicalize_target_scale(sample.teacher_next_log_scale.to(device=device), unbatched)
        tiny = torch.finfo(torch.float32).tiny
        t_dir = (dx_b / next_ls_b.exp().clamp_min(tiny)).clamp(-1.0, 1.0).masked_fill(pinned_b.unsqueeze(-1), 0.0)
        t_delta = (next_ls_b - log_scale_b.to(dtype=torch.float32)).clamp(-3.0, 1.0)
        return t_dir.detach(), t_delta.detach()

    if teacher is None:
        raise ValueError("State sample has no precomputed teacher targets and teacher=None")

    with torch.no_grad():
        pred = extract_normalized_prediction(
            teacher,
            grad,
            last_grad,
            last_step,
            log_scale,
            pinned,
            graph,
            iteration=sample.iteration,
        )
    return pred.direction.detach(), pred.scale_delta.detach()


@dataclass(frozen=True)
class DistillationLossWeights:
    """Loss weights balancing feature-normalized direction, scale controller, and step coupling."""

    direction_mse: float = 1.0
    direction_cosine: float = 0.25
    scale_mse: float = 1.0
    scale_huber: float = 0.25
    normalized_step_mse: float = 0.25


def compute_distillation_loss(
    student_pred: NormalizedPrediction,
    target_direction: torch.Tensor,
    target_scale_delta: torch.Tensor,
    *,
    weights: DistillationLossWeights = DistillationLossWeights(),
    sample_weight: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute decoupled feature-normalized direction + scale distillation loss."""
    free_mask = ~student_pred.pinned
    s_dir = student_pred.direction
    s_delta = student_pred.scale_delta

    if bool(free_mask.any()):
        s_free = s_dir[free_mask]
        t_free = target_direction[free_mask]
        dir_mse = F.mse_loss(s_free, t_free)

        t_norms = t_free.norm(dim=-1)
        valid = t_norms > 1e-6
        if bool(valid.any()):
            cos_vals = F.cosine_similarity(s_free[valid], t_free[valid], dim=-1, eps=1e-8)
            dir_cos_mean = cos_vals.mean()
            dir_cos_loss = 1.0 - dir_cos_mean
        else:
            dir_cos_mean = s_dir.new_tensor(1.0)
            dir_cos_loss = s_dir.new_tensor(0.0)

        # Normalized displacement error in teacher step units:
        # dx_student / exp(next_log_scale_teacher) = exp(delta_s - delta_t) * dir_s vs dir_t.
        rel_scale = (s_delta - target_scale_delta).clamp(-4.0, 4.0).exp()
        norm_step_s = (rel_scale * s_dir)[free_mask]
        norm_step_mse = F.mse_loss(norm_step_s, t_free)

        t_l2 = t_free.norm().clamp_min(1e-8)
        norm_step_rel_l2 = float(((norm_step_s - t_free).norm() / t_l2).detach().item())
    else:
        zero = s_delta.new_tensor(0.0)
        dir_mse = zero
        dir_cos_loss = zero
        dir_cos_mean = s_delta.new_tensor(1.0)
        norm_step_mse = zero
        norm_step_rel_l2 = 0.0

    scale_mse = F.mse_loss(s_delta, target_scale_delta)
    scale_huber = F.smooth_l1_loss(s_delta, target_scale_delta, beta=0.1)
    scale_mae = float((s_delta - target_scale_delta).abs().mean().detach().item())

    total = (
        weights.direction_mse * dir_mse
        + weights.direction_cosine * dir_cos_loss
        + weights.scale_mse * scale_mse
        + weights.scale_huber * scale_huber
        + weights.normalized_step_mse * norm_step_mse
    ) * float(sample_weight)

    metrics = {
        "loss": float(total.detach().item()),
        "dir_mse": float(dir_mse.detach().item()),
        "dir_cos": float(dir_cos_mean.detach().item()),
        "scale_mse": float(scale_mse.detach().item()),
        "scale_mae": scale_mae,
        "norm_step_mse": float(norm_step_mse.detach().item()),
        "norm_step_rel_l2": norm_step_rel_l2,
    }
    return total, metrics


def make_grid2d_graph(nx: int, ny: int, *, diagonal: bool = True) -> MeshGraph:
    """Build a 2D cloth-like triangulated grid :class:`MeshGraph`."""
    src: list[int] = []
    dst: list[int] = []
    for y in range(ny):
        for x in range(nx):
            u = y * nx + x
            if x + 1 < nx:
                v = u + 1
                src.extend((u, v))
                dst.extend((v, u))
            if y + 1 < ny:
                v = u + nx
                src.extend((u, v))
                dst.extend((v, u))
            if diagonal and x + 1 < nx and y + 1 < ny:
                v = u + nx + 1
                src.extend((u, v))
                dst.extend((v, u))
    edges = torch.tensor([src, dst], dtype=torch.int64)
    return MeshGraph.build(edges, nx * ny)


def make_grid3d_graph(nx: int, ny: int, nz: int) -> MeshGraph:
    """Build a 3D volumetric lattice :class:`MeshGraph` (tet-like stencil)."""
    src: list[int] = []
    dst: list[int] = []
    for z in range(nz):
        for y in range(ny):
            for x in range(nx):
                u = (z * ny + y) * nx + x
                for dx, dy, dz in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1)):
                    nx_, ny_, nz_ = x + dx, y + dy, z + dz
                    if nx_ < nx and ny_ < ny and nz_ < nz:
                        v = (nz_ * ny + ny_) * nx + nx_
                        src.extend((u, v))
                        dst.extend((v, u))
    edges = torch.tensor([src, dst], dtype=torch.int64)
    return MeshGraph.build(edges, nx * ny * nz)


def make_irregular_graph(num_vertices: int, avg_degree: int = 6, *, generator: torch.Generator) -> MeshGraph:
    """Build a connected irregular sparse :class:`MeshGraph`."""
    src: list[int] = []
    dst: list[int] = []
    # Backbone chain guarantees connectivity.
    for u in range(num_vertices - 1):
        src.extend((u, u + 1))
        dst.extend((u + 1, u))
    extra = max(1, (num_vertices * max(avg_degree - 2, 1)) // 2)
    u_rand = torch.randint(0, num_vertices, (extra,), generator=generator)
    v_rand = torch.randint(0, num_vertices, (extra,), generator=generator)
    for u_i, v_i in zip(u_rand.tolist(), v_rand.tolist()):
        if u_i != v_i:
            src.extend((u_i, v_i))
            dst.extend((v_i, u_i))
    edges = torch.tensor([src, dst], dtype=torch.int64)
    return MeshGraph.build(edges, num_vertices)


def _graph_smooth(graph: MeshGraph, values: torch.Tensor, passes: int) -> torch.Tensor:
    out = values
    for _ in range(passes):
        t = out.transpose(0, 1).contiguous()
        out = graph.neighbor_mean(t).transpose(0, 1).contiguous()
    return out


class SyntheticHistoryGenerator:
    """Fast CPU generator of diverse mesh topologies and realistic gradient/step histories.

    Produces five complementary optimization regimes so the distilled student matches
    both direction and log-scale controller across cold starts, smooth descent,
    overshoot/oscillation, outlier spikes, and genuine on-policy teacher rollouts on
    random SPD graph-Laplacian quadratics.
    """

    def __init__(self, *, seed: int = 42, include_3d: bool = True) -> None:
        self.generator = torch.Generator().manual_seed(int(seed))
        self.graphs: list[MeshGraph] = [
            make_grid2d_graph(6, 6),
            make_grid2d_graph(8, 8),
            make_grid2d_graph(10, 10),
            make_grid2d_graph(12, 8),
            make_irregular_graph(64, avg_degree=6, generator=self.generator),
        ]
        if include_3d:
            self.graphs.append(make_grid3d_graph(4, 4, 4))
            self.graphs.append(make_grid3d_graph(3, 4, 5))

    def _pick_graph(self) -> MeshGraph:
        idx = int(torch.randint(0, len(self.graphs), (1,), generator=self.generator).item())
        return self.graphs[idx]

    def _sample_pinned(self, batch: int, n_verts: int) -> torch.Tensor:
        pinned = torch.zeros((batch, n_verts), dtype=torch.bool)
        for b in range(batch):
            mode = int(torch.randint(0, 4, (1,), generator=self.generator).item())
            if mode == 0:
                # Boundary strip pinned (typical cloth/tet anchor).
                k = max(1, int(round(n_verts * (0.05 + 0.15 * float(torch.rand(1, generator=self.generator).item())))))
                pinned[b, :k] = True
            elif mode == 1:
                # Random scattered pins.
                frac = 0.02 + 0.25 * float(torch.rand(1, generator=self.generator).item())
                mask = torch.rand(n_verts, generator=self.generator) < frac
                if bool(mask.all()):
                    mask[0] = False
                pinned[b] = mask
            elif mode == 2:
                # Two-corner / handle pins.
                pinned[b, 0] = True
                pinned[b, n_verts - 1] = True
            # mode == 3: zero pins (free floating / inertial).
        return pinned

    def _sample_structured_field(self, graph: MeshGraph, batch: int, n_verts: int) -> torch.Tensor:
        raw = torch.randn((batch, n_verts, 3), generator=self.generator)
        smooth_passes = int(torch.randint(0, 5, (1,), generator=self.generator).item())
        smooth = _graph_smooth(graph, raw, smooth_passes) if smooth_passes > 0 else raw
        mix = torch.rand((batch, 1, 1), generator=self.generator)
        field = mix * smooth + (1.0 - mix) * raw
        # Occasional heavy-tailed / localized contact-like spikes to exercise soft_clip.
        if float(torch.rand(1, generator=self.generator).item()) < 0.35:
            spike_mask = (torch.rand((batch, n_verts, 1), generator=self.generator) < 0.08).to(torch.float32)
            spike_amp = torch.empty((batch, 1, 1)).uniform_(3.0, 25.0, generator=self.generator)
            field = field + spike_mask * spike_amp * torch.randn((batch, n_verts, 3), generator=self.generator)
        # Wide physical gradient magnitude variation (1e-3 .. 1e4).
        mag = (10.0 ** torch.empty((batch, 1, 1)).uniform_(-3.0, 4.0, generator=self.generator))
        return field * mag

    def _sample_quadratic_rollout(
        self,
        graph: MeshGraph,
        batch: int,
        teacher: MultiScaleOptimizer,
    ) -> OptimizerStateSample:
        """Harvest an on-policy state by stepping ``teacher`` on a random SPD Laplacian quadratic."""
        n_verts = int(graph.row_ptr.numel()) - 1
        pinned = self._sample_pinned(batch, n_verts)
        mask3 = pinned.unsqueeze(-1)

        # SPD quadratic: E(x) = 0.5 * sum (k_lap * ||x_i - mean_j x_j||^2 + k_diag * ||x_i||^2) - b^T x.
        k_lap = 10.0 ** torch.empty((batch, 1, 1)).uniform_(0.0, 3.0, generator=self.generator)
        k_diag = 10.0 ** torch.empty((batch, n_verts, 1)).uniform_(-1.0, 2.0, generator=self.generator)
        x = torch.randn((batch, n_verts, 3), generator=self.generator).masked_fill(mask3, 0.0)
        b_rhs = self._sample_structured_field(graph, batch, n_verts).masked_fill(mask3, 0.0)
        # Scale b_rhs to match stiffness scale so displacements are physically O(1e-3..1).
        b_rhs = b_rhs / (b_rhs.abs().amax(dim=(1, 2), keepdim=True).clamp_min(1e-6)) * (k_lap + 1.0)

        def _grad(pos: torch.Tensor) -> torch.Tensor:
            mean_nbr = _graph_smooth(graph, pos, 1)
            g = k_lap * (pos - mean_nbr) + k_diag * pos - b_rhs
            return g.masked_fill(mask3, 0.0)

        grad = _grad(x)
        last_grad = torch.zeros_like(grad)
        last_step = torch.zeros_like(grad)
        init_ls = torch.empty((batch, 1, 3)).uniform_(-11.0, -5.0, generator=self.generator)
        log_scale = init_ls

        rollout_steps = int(torch.randint(1, 5, (1,), generator=self.generator).item())
        with torch.no_grad():
            for it in range(rollout_steps):
                dx, next_ls = teacher(grad, last_grad, last_step, log_scale, pinned, graph, iteration=it)
                # Occasionally simulate partial line-search damping (0.25x..1.0x) or rejection (0.0x).
                if float(torch.rand(1, generator=self.generator).item()) < 0.25:
                    alpha = torch.empty((batch, 1, 1)).uniform_(0.0, 1.0, generator=self.generator)
                    applied = dx * alpha
                else:
                    applied = dx
                x = x + applied
                last_grad = grad
                last_step = applied
                log_scale = next_ls
                grad = _grad(x)

        return OptimizerStateSample(
            grad=grad,
            last_grad=last_grad,
            last_step=last_step,
            log_scale=log_scale,
            pinned=pinned,
            graph=graph,
            iteration=rollout_steps,
        )

    def sample_batch(
        self,
        batch_size: int = 8,
        *,
        teacher: MultiScaleOptimizer | None = None,
    ) -> OptimizerStateSample:
        """Generate one batched synthetic optimizer state sample covering diverse regimes."""
        graph = self._pick_graph()
        n_verts = int(graph.row_ptr.numel()) - 1

        # 35% of batches use genuine on-policy quadratic rollouts when teacher is available.
        if teacher is not None and float(torch.rand(1, generator=self.generator).item()) < 0.35:
            return self._sample_quadratic_rollout(graph, batch_size, teacher)

        pinned = self._sample_pinned(batch_size, n_verts)
        mask3 = pinned.unsqueeze(-1)
        grad = self._sample_structured_field(graph, batch_size, n_verts).masked_fill(mask3, 0.0)
        log_scale = torch.empty((batch_size, 1, 3)).uniform_(-14.0, -0.5, generator=self.generator)
        update_scale = log_scale.exp().clamp_min(1e-20)

        regime = int(torch.randint(0, 4, (1,), generator=self.generator).item())
        if regime == 0:
            # Cold start (iteration 0): zero previous gradient and step.
            last_grad = torch.zeros_like(grad)
            last_step = torch.zeros_like(grad)
            iteration = 0
        elif regime == 1:
            # Smooth descent: positively correlated gradient, step aligned with -last_grad.
            corr = torch.empty((batch_size, 1, 1)).uniform_(0.4, 0.98, generator=self.generator)
            ratio = 10.0 ** torch.empty((batch_size, 1, 1)).uniform_(-0.5, 0.5, generator=self.generator)
            noise = self._sample_structured_field(graph, batch_size, n_verts)
            noise = noise * (_free_rms(grad, pinned) / _free_rms(noise, pinned).clamp_min(1e-12))
            last_grad = (ratio * (corr * grad + (1.0 - corr) * noise)).masked_fill(mask3, 0.0)
            step_dir = -last_grad / _free_rms(last_grad, pinned).clamp_min(1e-12)
            step_amp = torch.empty((batch_size, 1, 1)).uniform_(0.1, 2.5, generator=self.generator)
            last_step = (step_amp * update_scale * step_dir).masked_fill(mask3, 0.0)
            iteration = int(torch.randint(1, 25, (1,), generator=self.generator).item())
        elif regime == 2:
            # Overshoot / oscillation: sign-flipped gradient & large previous step (triggers scale shrink).
            corr = torch.empty((batch_size, 1, 1)).uniform_(-0.98, -0.2, generator=self.generator)
            ratio = 10.0 ** torch.empty((batch_size, 1, 1)).uniform_(-0.6, 0.8, generator=self.generator)
            noise = torch.randn((batch_size, n_verts, 3), generator=self.generator) * _free_rms(grad, pinned)
            last_grad = (ratio * (corr * grad + (1.0 - corr.abs()) * noise)).masked_fill(mask3, 0.0)
            step_amp = torch.empty((batch_size, 1, 1)).uniform_(0.5, 6.0, generator=self.generator)
            step_dir = -last_grad / _free_rms(last_grad, pinned).clamp_min(1e-12)
            last_step = (step_amp * update_scale * step_dir).masked_fill(mask3, 0.0)
            iteration = int(torch.randint(1, 30, (1,), generator=self.generator).item())
        else:
            # Mixed / stalled / rejected step history.
            last_grad = self._sample_structured_field(graph, batch_size, n_verts).masked_fill(mask3, 0.0)
            if float(torch.rand(1, generator=self.generator).item()) < 0.3:
                last_step = torch.zeros_like(grad)
            else:
                raw_u = torch.randn((batch_size, n_verts, 3), generator=self.generator)
                raw_u = _graph_smooth(graph, raw_u, int(torch.randint(0, 3, (1,), generator=self.generator).item()))
                step_amp = 10.0 ** torch.empty((batch_size, 1, 1)).uniform_(-2.0, 1.0, generator=self.generator)
                last_step = (step_amp * update_scale * raw_u).masked_fill(mask3, 0.0)
            iteration = int(torch.randint(0, 30, (1,), generator=self.generator).item())

        return OptimizerStateSample(
            grad=grad,
            last_grad=last_grad,
            last_step=last_step,
            log_scale=log_scale,
            pinned=pinned,
            graph=graph,
            iteration=iteration,
        )

    def build_validation_suite(
        self,
        *,
        num_batches: int = 8,
        batch_size: int = 4,
        teacher: MultiScaleOptimizer | None = None,
    ) -> list[OptimizerStateSample]:
        """Create a deterministic multi-regime validation suite."""
        return [self.sample_batch(batch_size=batch_size, teacher=teacher) for _ in range(int(num_batches))]


@torch.no_grad()
def evaluate_imitation(
    student: MultiScaleOptimizer,
    teacher: MultiScaleOptimizer | None,
    samples: Sequence[OptimizerStateSample | Mapping[str, Any]],
    *,
    device: str | torch.device = "cpu",
) -> dict[str, float]:
    """Evaluate student teacher-imitation fidelity across single or batched state samples."""
    dev = torch.device(device)
    was_training = student.training
    student.eval()
    if teacher is not None:
        teacher.eval()

    dir_sq_err = 0.0
    dir_t_sq = 0.0
    dir_free_elems = 0
    cos_sum = 0.0
    cos_count = 0
    scale_abs_err = 0.0
    scale_sq_err = 0.0
    scale_elems = 0
    norm_step_sq_err = 0.0
    dx_sq_err = 0.0
    dx_t_sq = 0.0
    max_pin_abs = 0.0

    for raw in samples:
        sample = coerce_state_sample(raw)
        t_dir, t_delta = resolve_teacher_targets(sample, teacher, device=dev)
        grad = sample.grad.to(device=dev)
        last_grad = sample.last_grad.to(device=dev)
        last_step = sample.last_step.to(device=dev)
        log_scale = sample.log_scale.to(device=dev)
        pinned = sample.pinned.to(device=dev, dtype=torch.bool)
        graph = _move_graph(sample.graph, dev)

        pred = extract_normalized_prediction(
            student, grad, last_grad, last_step, log_scale, pinned, graph, iteration=sample.iteration
        )
        # Also verify exact forward() pin-zero invariant.
        dx_fwd, _ = student(grad, last_grad, last_step, log_scale, pinned, graph, iteration=sample.iteration)
        dx_fwd_b = dx_fwd.unsqueeze(0) if (pred.unbatched and dx_fwd.ndim == 2) else dx_fwd
        if bool(pred.pinned.any()):
            max_pin_abs = max(max_pin_abs, float(dx_fwd_b[pred.pinned].abs().max().item()))

        free_mask = ~pred.pinned
        if bool(free_mask.any()):
            s_free = pred.direction[free_mask]
            t_free = t_dir[free_mask]
            diff = s_free - t_free
            dir_sq_err += float(diff.square().sum().item())
            dir_t_sq += float(t_free.square().sum().item())
            dir_free_elems += int(diff.numel())

            valid = t_free.norm(dim=-1) > 1e-6
            if bool(valid.any()):
                cos_vals = F.cosine_similarity(s_free[valid], t_free[valid], dim=-1, eps=1e-8)
                cos_sum += float(cos_vals.sum().item())
                cos_count += int(valid.sum().item())

            rel_scale = (pred.scale_delta - t_delta).clamp(-4.0, 4.0).exp()
            norm_step_s = (rel_scale * pred.direction)[free_mask]
            norm_step_sq_err += float((norm_step_s - t_free).square().sum().item())

            log_scale_b = log_scale.unsqueeze(0) if (pred.unbatched and log_scale.ndim == 2) else log_scale
            t_next_ls = (log_scale_b.to(dtype=torch.float32) + t_delta).clamp_min(MIN_LOG_SCALE)
            t_dx = (t_next_ls.exp() * t_dir)[free_mask]
            s_dx = pred.dx[free_mask]
            dx_sq_err += float((s_dx - t_dx).square().sum().item())
            dx_t_sq += float(t_dx.square().sum().item())

        s_err = pred.scale_delta - t_delta
        scale_abs_err += float(s_err.abs().sum().item())
        scale_sq_err += float(s_err.square().sum().item())
        scale_elems += int(s_err.numel())

    if was_training:
        student.train()

    dir_mse = dir_sq_err / max(dir_free_elems, 1)
    dir_rel_l2 = math.sqrt(dir_sq_err) / max(math.sqrt(dir_t_sq), 1e-12)
    dir_cos = cos_sum / max(cos_count, 1) if cos_count > 0 else 1.0
    scale_mae = scale_abs_err / max(scale_elems, 1)
    scale_mse = scale_sq_err / max(scale_elems, 1)
    norm_step_rel_l2 = math.sqrt(norm_step_sq_err) / max(math.sqrt(dir_t_sq), 1e-12)
    dx_rel_l2 = math.sqrt(dx_sq_err) / max(math.sqrt(dx_t_sq), 1e-12)

    return {
        "dir_cos": dir_cos,
        "dir_mse": dir_mse,
        "dir_rel_l2": dir_rel_l2,
        "scale_mae": scale_mae,
        "scale_mse": scale_mse,
        "norm_step_rel_l2": norm_step_rel_l2,
        "dx_rel_l2": dx_rel_l2,
        "max_pin_abs": max_pin_abs,
        "num_samples": float(len(samples)),
    }


@dataclass(frozen=True)
class DistillConfig:
    """Configuration for compact student initialization and CPU teacher distillation."""

    student_width: int = DEFAULT_STUDENT_WIDTH
    levels: int = 1
    depth: int | None = None
    init_method: str = "svd"
    steps: int = 200
    batch_size: int = 8
    lr: float = 4e-3
    min_lr: float = 1e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    seed: int = 42
    synthetic_fraction: float = 0.0
    val_batches: int = 8
    loss_weights: DistillationLossWeights = field(default_factory=DistillationLossWeights)
    log_every: int = 50
    device: str = "cpu"
    max_params: int = MAX_STUDENT_PARAMS


@dataclass(frozen=True)
class DistillResult:
    """Returned student module, final validation metrics, training log, and config."""

    student: MultiScaleOptimizer
    metrics: dict[str, float]
    history: list[dict[str, float]]
    config: dict[str, Any]


def distill_student(
    teacher: MultiScaleOptimizer | None,
    *,
    config: DistillConfig = DistillConfig(),
    states: Sequence[OptimizerStateSample | Mapping[str, Any]] | None = None,
    val_states: Sequence[OptimizerStateSample | Mapping[str, Any]] | None = None,
    student: MultiScaleOptimizer | None = None,
) -> DistillResult:
    """Compress ``teacher`` into a compact ``<= 32k`` student via surgery + CPU distillation.

    Args:
        teacher: Exact teacher :class:`MultiScaleOptimizer` (may be ``None`` only when
            ``student`` is supplied or ``init_method="random"`` AND every sample in
            ``states``/``val_states`` already provides precomputed teacher targets).
        config: Hyperparameters (:class:`DistillConfig`). Set ``steps=0`` for pure
            data-free surgery without gradient updates.
        states: Optional sequence of parent-provided native solver states
            (:class:`OptimizerStateSample` or matching dicts). When ``None``, trains
            purely on synthetic CPU gradient/step histories. When provided with
            ``config.synthetic_fraction > 0``, mixes native and synthetic batches.
        val_states: Optional held-out validation states; defaults to a deterministic
            synthetic multi-regime validation suite if ``None``.
        student: Optional pre-initialized student to continue fine-tuning.

    Returns:
        :class:`DistillResult` with ``student`` in ``eval()`` mode.
    """
    if config.init_method not in VALID_INIT_METHODS:
        raise ValueError(f"init_method must be one of {VALID_INIT_METHODS}, got {config.init_method!r}")
    if config.steps < 0:
        raise ValueError(f"steps must be non-negative, got {config.steps}")
    if not (0.0 <= config.synthetic_fraction <= 1.0):
        raise ValueError(f"synthetic_fraction must be in [0, 1], got {config.synthetic_fraction}")

    t_start = time.perf_counter()
    dev = torch.device(config.device)
    torch.manual_seed(int(config.seed))

    teacher_dev: MultiScaleOptimizer | None = None
    if teacher is not None:
        teacher_dev = teacher.to(device=dev).eval()
        for param in teacher_dev.parameters():
            param.requires_grad_(False)

    depth = int(config.depth if config.depth is not None else (teacher_dev.depth if teacher_dev is not None else 1))
    initial_scale = float(teacher_dev.initial_scale if teacher_dev is not None else 1e-4)

    if student is None:
        if config.init_method in ("svd", "prune"):
            if teacher_dev is None:
                raise ValueError(f"init_method={config.init_method!r} requires a teacher model")
            if config.levels != 1:
                raise ValueError("Data-free surgery initializes levels=1 compact students")
            student_model = surgery_initialize_student(
                teacher_dev,
                width=config.student_width,
                method=config.init_method,
                max_params=config.max_params,
                device=dev,
            )
        else:
            student_model = build_student(
                width=config.student_width,
                levels=config.levels,
                fusion="always",
                depth=depth,
                initial_scale=initial_scale,
                max_params=config.max_params,
            ).to(device=dev)
    else:
        if count_parameters(student) > config.max_params:
            raise ValueError(
                f"Provided student has {count_parameters(student):,} params > max_params={config.max_params:,}"
            )
        student_model = student.to(device=dev)

    # Pre-cache normalized teacher targets for any fixed native states so CPU epochs stay fast.
    cached_native: list[tuple[OptimizerStateSample, torch.Tensor, torch.Tensor]] = []
    if states is not None:
        for raw in states:
            sample = coerce_state_sample(raw)
            t_dir, t_delta = resolve_teacher_targets(sample, teacher_dev, device=dev)
            cached_native.append((sample, t_dir, t_delta))
        if not cached_native and config.steps > 0 and config.synthetic_fraction == 0.0:
            raise ValueError("states was empty and synthetic_fraction == 0.0")

    need_synth = (not cached_native) or (config.synthetic_fraction > 0.0)
    synth_gen = SyntheticHistoryGenerator(seed=config.seed + 101) if need_synth else None
    if need_synth and teacher_dev is None and config.steps > 0:
        raise ValueError("Synthetic distillation requires a non-None teacher model")

    history: list[dict[str, float]] = []
    if config.steps > 0:
        student_model.train()
        optimizer = torch.optim.AdamW(
            student_model.parameters(),
            lr=float(config.lr),
            weight_decay=float(config.weight_decay),
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(int(config.steps), 1),
            eta_min=float(config.min_lr),
        )
        step_rng = torch.Generator().manual_seed(int(config.seed) + 997)

        for step in range(1, int(config.steps) + 1):
            use_synth = (not cached_native) or (
                config.synthetic_fraction > 0.0
                and float(torch.rand(1, generator=step_rng).item()) < config.synthetic_fraction
            )
            if use_synth:
                assert synth_gen is not None
                sample = synth_gen.sample_batch(batch_size=config.batch_size, teacher=teacher_dev)
                t_dir, t_delta = resolve_teacher_targets(sample, teacher_dev, device=dev)
            else:
                idx = int(torch.randint(0, len(cached_native), (1,), generator=step_rng).item())
                sample, t_dir, t_delta = cached_native[idx]

            grad = sample.grad.to(device=dev)
            last_grad = sample.last_grad.to(device=dev)
            last_step = sample.last_step.to(device=dev)
            log_scale = sample.log_scale.to(device=dev)
            pinned = sample.pinned.to(device=dev, dtype=torch.bool)
            graph = _move_graph(sample.graph, dev)

            pred = extract_normalized_prediction(
                student_model,
                grad,
                last_grad,
                last_step,
                log_scale,
                pinned,
                graph,
                iteration=sample.iteration,
            )
            loss, step_metrics = compute_distillation_loss(
                pred,
                t_dir,
                t_delta,
                weights=config.loss_weights,
                sample_weight=sample.weight,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if config.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(student_model.parameters(), float(config.grad_clip))
            optimizer.step()
            scheduler.step()

            if step == 1 or step == config.steps or (config.log_every > 0 and step % config.log_every == 0):
                step_metrics["step"] = float(step)
                step_metrics["lr"] = float(optimizer.param_groups[0]["lr"])
                history.append(step_metrics)

    student_model.eval()
    if val_states is not None:
        eval_samples: Sequence[OptimizerStateSample | Mapping[str, Any]] = val_states
    elif cached_native and teacher_dev is None:
        eval_samples = [entry[0] for entry in cached_native]
    else:
        val_gen = SyntheticHistoryGenerator(seed=config.seed + 2026)
        eval_samples = val_gen.build_validation_suite(
            num_batches=config.val_batches,
            batch_size=max(2, min(4, config.batch_size)),
            teacher=teacher_dev,
        )

    metrics = evaluate_imitation(student_model, teacher_dev, eval_samples, device=dev)
    student_params = count_parameters(student_model)
    teacher_params = count_parameters(teacher_dev) if teacher_dev is not None else 0
    metrics["param_count"] = float(student_params)
    metrics["teacher_param_count"] = float(teacher_params)
    metrics["compression_ratio"] = float(teacher_params / student_params) if teacher_params > 0 else 1.0
    metrics["elapsed_sec"] = float(time.perf_counter() - t_start)

    return DistillResult(
        student=student_model,
        metrics=metrics,
        history=history,
        config=asdict(config),
    )


def _atomic_save_torch(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("wb") as handle:
            torch.save(dict(payload), handle)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def save_student_checkpoint(
    path: str | Path,
    student: MultiScaleOptimizer,
    *,
    teacher_path: str | Path | None = None,
    config: Mapping[str, Any] | None = None,
    metrics: Mapping[str, float] | None = None,
) -> Path:
    """Save student weights in a format directly loadable by ``unified_eval.py --variant ms``."""
    out_path = Path(path)
    sd_cpu = {k: v.detach().cpu() for k, v in student.state_dict().items()}
    model_config = {
        "arch": "MultiScaleOptimizer",
        "width": student.width,
        "levels": student.levels,
        "fusion": student.fusion,
        "depth": student.depth,
        "initial_scale": student.initial_scale,
        "param_count": count_parameters(student),
    }
    payload: dict[str, Any] = {
        "schema_version": 1,
        "state_dict": sd_cpu,
        "network": sd_cpu,
        "model_config": model_config,
        "config": {
            "network": {
                "width": student.width,
                "depth": student.depth,
                "initial_scale": student.initial_scale,
            }
        },
        "teacher_path": str(teacher_path) if teacher_path is not None else None,
        "distill_config": dict(config) if config is not None else {},
        "metrics": dict(metrics) if metrics is not None else {},
    }
    _atomic_save_torch(out_path, payload)
    return out_path


def load_student_checkpoint(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
    max_params: int = MAX_STUDENT_PARAMS,
) -> tuple[MultiScaleOptimizer, dict[str, Any]]:
    """Load a compressed student checkpoint and return ``(student_eval, metadata)``."""
    ckpt_path = Path(path)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if not isinstance(ckpt, Mapping):
        raise ValueError(f"Expected mapping checkpoint at {ckpt_path}")
    cfg = ckpt.get("model_config", {})
    if not isinstance(cfg, Mapping) or "state_dict" not in ckpt:
        raise KeyError(f"Checkpoint {ckpt_path} must contain 'model_config' and 'state_dict'")
    student = build_student(
        width=int(cfg["width"]),
        levels=int(cfg.get("levels", 1)),
        fusion=str(cfg.get("fusion", "always")),
        depth=int(cfg.get("depth", 1)),
        initial_scale=float(cfg.get("initial_scale", 1e-4)),
        max_params=max_params,
    )
    student.load_state_dict(ckpt["state_dict"], strict=True)
    meta = {
        "model_config": dict(cfg),
        "metrics": dict(ckpt.get("metrics", {})),
        "distill_config": dict(ckpt.get("distill_config", {})),
        "teacher_path": ckpt.get("teacher_path"),
    }
    return student.to(device=torch.device(device)).eval(), meta


def run_cpu_smoke_check(
    teacher_path: str | Path = DEFAULT_TEACHER_PATH,
    *,
    width: int = DEFAULT_STUDENT_WIDTH,
    steps: int = 120,
    batch_size: int = 8,
    seed: int = 42,
    init_method: str = "svd",
    out_path: str | Path | None = None,
) -> DistillResult:
    """Fast self-contained CPU compression smoke check against the exact 1208 teacher."""
    teacher = load_teacher(teacher_path, device="cpu")
    cfg = DistillConfig(
        student_width=int(width),
        levels=1,
        init_method=str(init_method),
        steps=int(steps),
        batch_size=int(batch_size),
        seed=int(seed),
        device="cpu",
    )
    result = distill_student(teacher, config=cfg)
    if out_path is not None:
        save_student_checkpoint(
            out_path,
            result.student,
            teacher_path=teacher_path,
            config=result.config,
            metrics=result.metrics,
        )
    return result


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compress the 1208 learned optimizer into a compact <=32k MultiScaleOptimizer student on CPU."
    )
    parser.add_argument("--teacher", type=Path, default=DEFAULT_TEACHER_PATH, help="Teacher checkpoint path.")
    parser.add_argument("--width", type=int, default=DEFAULT_STUDENT_WIDTH, help="Student width (32 or 40 recommended).")
    parser.add_argument("--init", dest="init_method", choices=VALID_INIT_METHODS, default="svd")
    parser.add_argument("--steps", type=int, default=200, help="CPU distillation steps (0 for surgery only).")
    parser.add_argument("--batch-size", type=int, default=8, help="Synthetic distillation batch size.")
    parser.add_argument("--lr", type=float, default=4e-3, help="Initial AdamW learning rate.")
    parser.add_argument("--min-lr", type=float, default=1e-4, help="Final cosine learning rate.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument("--surgery-only", action="store_true", help="Skip gradient steps (data-free surgery only).")
    parser.add_argument("--smoke", action="store_true", help="Run fast CPU smoke preset (120 steps).")
    parser.add_argument("--out", type=Path, default=None, help="Optional output checkpoint .pt path.")
    parser.add_argument("--metrics-out", type=Path, default=None, help="Optional JSON metrics report path.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    steps = 0 if args.surgery_only else (120 if args.smoke else int(args.steps))
    teacher = load_teacher(args.teacher, device="cpu")
    cfg = DistillConfig(
        student_width=int(args.width),
        levels=1,
        init_method=str(args.init_method),
        steps=steps,
        batch_size=int(args.batch_size),
        lr=float(args.lr),
        min_lr=float(args.min_lr),
        seed=int(args.seed),
        device="cpu",
    )
    result = distill_student(teacher, config=cfg)
    if args.out is not None:
        save_student_checkpoint(
            args.out,
            result.student,
            teacher_path=args.teacher,
            config=result.config,
            metrics=result.metrics,
        )
    summary = {
        "teacher": str(args.teacher),
        "width": result.student.width,
        "levels": result.student.levels,
        "init_method": args.init_method,
        "steps": steps,
        "metrics": result.metrics,
        "out": str(args.out) if args.out is not None else None,
    }
    if args.metrics_out is not None:
        args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


__all__ = [
    "DEFAULT_STUDENT_WIDTH",
    "DEFAULT_TEACHER_PATH",
    "DistillConfig",
    "DistillResult",
    "DistillationLossWeights",
    "MAX_STUDENT_PARAMS",
    "NormalizedPrediction",
    "OptimizerStateSample",
    "SyntheticHistoryGenerator",
    "VALID_INIT_METHODS",
    "build_student",
    "coerce_state_sample",
    "compute_distillation_loss",
    "count_parameters",
    "distill_student",
    "evaluate_imitation",
    "extract_normalized_prediction",
    "load_student_checkpoint",
    "load_teacher",
    "make_grid2d_graph",
    "make_grid3d_graph",
    "make_irregular_graph",
    "resolve_teacher_targets",
    "run_cpu_smoke_check",
    "save_student_checkpoint",
    "surgery_initialize_student",
]


if __name__ == "__main__":
    raise SystemExit(main())
