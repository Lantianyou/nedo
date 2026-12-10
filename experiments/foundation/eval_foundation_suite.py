"""Unified four-family Foundation benchmark and wall-clock Pareto harness.

Families
--------
``cloth``
    Official cloth/contact scenes from ``eval_cloth_suite.py``.
``tet``
    The eleven Rung-0 crucibles plus the official volumetric scenes.
``abd``
    The six Rung-2 ABD / rigid-soft crucibles.
``rod``
    The four Rung-2B discrete rod and cable crucibles.

The output is deliberately limited to tidy CSV and JSONL tables.  Every
``foundation_eval_*`` row has the same schema, including rows for a Pareto
sweep.  ``pareto_*`` contains just the requested sweep rows.  Reference solves
are excluded from ``ms_per_step``; the remaining timing follows the diagnostic
rollouts in the original crucible evaluators.

A separate ``--transfer-table`` mode aggregates all ``foundation_eval_*.csv``
files in a directory and compares each model with its per-family specialist.
No plotting libraries are used.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
from dataclasses import dataclass
import importlib
import inspect
import json
import math
from pathlib import Path
import sys
import time
from typing import Iterable, Iterator

import numpy as np
import torch
import warp as wp

# Make direct execution (``python experiments/foundation/...``) independent of
# the caller's current directory.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.foundation import crucible_rung0 as tet_crucible
from experiments.foundation import crucible_rung2_abd as abd_crucible
from experiments.foundation import eval_cloth_suite as official_suite
from experiments.foundation.train_rung2b_rod import (
    _rod_graph,
    _solve_rod_lbfgs_truth,
    build_rod_crucibles,
)
from nedo.config import NetworkConfig, load_checkpoint
from nedo.energy.kernels import _resolve_cloth_pair
from experiments.foundation._compat import (
    OptimizerModule as LearnedOptimizer,
    build_foundation_graph,
    load_foundation_network,
)
from nedo.physics.rod import RodSystem, rod_metrics
from nedo.solver.solver import Solver
from nedo.state import Control, State
from nedo.warp_utils import KernelLauncher, from_torch, warp_stream


FAMILIES = ("cloth", "tet", "abd", "rod")
UNIFIED_COLUMNS = (
    "model",
    "family",
    "scene",
    "K",
    "dt",
    "n_verts",
    "n_coarse",
    "rel_energy_gap",
    "rho_K",
    "r_gRMS",
    "monotone_rate",
    "zigzag_cos_p50",
    "exploded",
    "ms_per_step",
    "extra_metric_name",
    "extra_metric_val",
)
EXTRA_METRICS = {
    "cloth": "penetration_max_mm",
    "tet": "deflection_ratio",
    "abd": "ortho_err_rms",
    "rod": "strain_rms",
}


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _cloth_pair_penetration_kernel(
    x: wp.array[wp.vec3],
    faces: wp.array2d[wp.int32],
    edges: wp.array2d[wp.int32],
    vertices: wp.array[wp.int32],
    face_ids: wp.array[wp.int32],
    first_edges: wp.array[wp.int32],
    second_edges: wp.array[wp.int32],
    radius: float,
    edge_epsilon: float,
    penetration: wp.array[float],
):
    pair = wp.tid()
    hit, separation, _ids, _weights = _resolve_cloth_pair(
        pair, vertices.shape[0], x, faces, edges, vertices, face_ids,
        first_edges, second_edges, radius, edge_epsilon,
    )
    if hit:
        distance = wp.length(separation)
        if wp.isfinite(distance) and distance < radius:
            penetration[pair] = radius - distance


@dataclass(frozen=True)
class OfficialCase:
    name: str
    config: str
    family: str
    dt: float
    contact_model: str
    dat: bool
    K: int
    frames: int


# Exactly the official suite in eval_cloth_suite.py, with the three volumetric
# cases assigned to the canonical ``tet`` family instead of ``cloth``.
OFFICIAL_CASES = (
    OfficialCase("ballet_dt300", "ballet.yaml", "cloth", 1.0 / 300.0, "cubic", True, 5, 120),
    OfficialCase("ballet_dt60", "ballet.yaml", "cloth", 1.0 / 60.0, "cubic", True, 10, 60),
    OfficialCase("ballet_dt30", "ballet.yaml", "cloth", 1.0 / 30.0, "cubic", True, 15, 30),
    OfficialCase("two_layers_dt60_ipc", "two-layers.yaml", "cloth", 1.0 / 60.0, "ipc_cloth", True, 10, 60),
    OfficialCase("franka_dt300_ipc", "franka.yaml", "cloth", 1.0 / 300.0, "ipc_cloth", True, 5, 120),
    OfficialCase("sphere_dt60", "sphere.yaml", "cloth", 1.0 / 60.0, "cubic", True, 15, 60),
    OfficialCase("squishy_ball_dt60", "squishy-ball.yaml", "tet", 1.0 / 60.0, "cubic", False, 15, 60),
    OfficialCase("teapot_flat_dt60", "teapot-flat.yaml", "tet", 1.0 / 60.0, "cubic", False, 15, 30),
    OfficialCase("beam_stiff100x_dt60", "beam-stiffness-ratio.yaml", "tet", 1.0 / 60.0, "cubic", False, 15, 40),
)


# ---------------------------------------------------------------------------
# Numeric and table utilities
# ---------------------------------------------------------------------------


def _finite(value, default: float = 0.0) -> float:
    """Convert missing/non-finite diagnostics to a JSON-safe finite number."""
    if value is None:
        return float(default)
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return float(default)
    return result if math.isfinite(result) else float(default)


def _mean(values: Iterable[float]) -> float:
    clean = [_finite(value, float("nan")) for value in values]
    clean = [value for value in clean if math.isfinite(value)]
    return float(np.mean(clean)) if clean else 0.0


def _median(values: Iterable[float]) -> float:
    clean = [_finite(value, float("nan")) for value in values]
    clean = [value for value in clean if math.isfinite(value)]
    return float(np.median(clean)) if clean else 0.0


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _coarse_count(graph) -> int:
    return 0 if graph.coarse is None else int(len(graph.coarse.row_ptr) - 1)


def _canonical_row(
    raw: dict,
    *,
    model: str,
    family: str,
    scene: str,
    K: int,
    dt: float,
    n_verts: int,
    n_coarse: int,
    extra_metric_val,
) -> dict:
    """Project a legacy evaluator record onto the strict unified schema."""
    row = {
        "model": model,
        "family": family,
        "scene": scene,
        "K": int(K),
        "dt": _finite(dt),
        "n_verts": int(n_verts),
        "n_coarse": int(n_coarse),
        "rel_energy_gap": _finite(raw.get("rel_energy_gap")),
        "rho_K": _finite(raw.get("rho_K")),
        "r_gRMS": _finite(raw.get("r_gRMS")),
        "monotone_rate": _finite(raw.get("monotone_rate")),
        "zigzag_cos_p50": _finite(raw.get("zigzag_cos_p50")),
        "exploded": bool(raw.get("exploded", False)),
        "ms_per_step": max(0.0, _finite(raw.get("ms_per_step"))),
        "extra_metric_name": EXTRA_METRICS[family],
        "extra_metric_val": _finite(extra_metric_val),
    }
    # Fail here rather than emitting non-standard JSON NaN/Infinity tokens.
    for key, value in row.items():
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"non-finite unified metric {key} for {model}/{family}/{scene}/K={K}")
    return row


def _write_tables(rows: list[dict], stem: Path) -> None:
    """Atomically write matching JSONL and CSV files with a fixed schema."""
    if not rows:
        raise ValueError(f"refusing to write empty table {stem}")
    stem.parent.mkdir(parents=True, exist_ok=True)
    for row in rows:
        if tuple(row) != UNIFIED_COLUMNS:
            raise ValueError(f"row schema mismatch for {stem}: {tuple(row)}")
    jsonl_path = stem.with_suffix(".jsonl")
    csv_path = stem.with_suffix(".csv")
    jsonl_tmp = jsonl_path.with_suffix(".jsonl.tmp")
    csv_tmp = csv_path.with_suffix(".csv.tmp")
    with jsonl_tmp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
    with csv_tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=UNIFIED_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    jsonl_tmp.replace(jsonl_path)
    csv_tmp.replace(csv_path)


def _write_dict_tables(rows: list[dict], stem: Path, fieldnames: tuple[str, ...]) -> None:
    """Write non-benchmark tables (the transfer matrix) without NaN tokens."""
    if not rows:
        raise ValueError(f"refusing to write empty table {stem}")
    stem.parent.mkdir(parents=True, exist_ok=True)
    jsonl_path = stem.with_suffix(".jsonl")
    csv_path = stem.with_suffix(".csv")
    jsonl_tmp = jsonl_path.with_suffix(".jsonl.tmp")
    csv_tmp = csv_path.with_suffix(".csv.tmp")
    with jsonl_tmp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
    with csv_tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    jsonl_tmp.replace(jsonl_path)
    csv_tmp.replace(csv_path)


def _deduplicate(rows: Iterable[dict]) -> list[dict]:
    unique = {}
    for row in rows:
        unique[(row["model"], row["family"], row["scene"], int(row["K"]))] = row
    order = {family: index for index, family in enumerate(FAMILIES)}
    return sorted(
        unique.values(),
        key=lambda row: (
            order.get(row["family"], len(order)), row["model"], row["scene"], int(row["K"]),
        ),
    )


# ---------------------------------------------------------------------------
# Checkpoint loading and optional fused-v2 inference
# ---------------------------------------------------------------------------


def _load_network(weights_path: str | Path, device: torch.device) -> LearnedOptimizer:
    """Use the same strict checkpoint reconstruction as all four evaluators."""
    return load_foundation_network(str(weights_path), device)


class _FusedV2Dispatch:
    """Lazy graph-specific fused-v2 adapter used by every family evaluator.

    The optional module has used a few names in development branches.  Accept
    those names but require the same ``supports(network, graph)`` and
    ``(network, graph, vertices)`` contract as the existing fused implementations.
    Unsupported graphs retain the original eager forward pass.
    """

    def __init__(self, network: LearnedOptimizer, module):
        self.network = network
        self.module = module
        self.original_forward = network.forward
        self.cached_graph = None
        self.cached_runner = None
        self.runner_class = None
        for name in (
            "FusedMultigridV2Optimizer",
            "FusedMultigridOptimizerV2",
            "FusedMultigridOptimizer",
        ):
            candidate = getattr(module, name, None)
            if candidate is not None and hasattr(candidate, "supports"):
                self.runner_class = candidate
                break
        if self.runner_class is None:
            raise RuntimeError(
                "nedo.nn.fused_multigrid_v2 exists but exposes no supported fused optimizer class"
            )

    @staticmethod
    def _call_with_supported_keywords(callable_obj, inputs: dict):
        try:
            signature = inspect.signature(callable_obj)
        except (TypeError, ValueError):
            return callable_obj(**inputs)
        if any(parameter.kind == parameter.VAR_KEYWORD for parameter in signature.parameters.values()):
            return callable_obj(**inputs)
        accepted = set(signature.parameters)
        return callable_obj(**{key: value for key, value in inputs.items() if key in accepted})

    def __call__(self, **inputs):
        graph = inputs["graph"]
        if graph.row_ptr.device.type != "cuda":
            return self.original_forward(**inputs)
        if self.cached_graph is not graph:
            runner = None
            try:
                supported = self.runner_class.supports(self.network, graph)
            except TypeError:
                supported = self.runner_class.supports(self.network)
            if supported:
                runner = self.runner_class(self.network, graph, len(graph.row_ptr) - 1)
            # Holding the graph prevents Python id reuse and releases the
            # previous scene's fused buffers as soon as the scene changes.
            self.cached_graph = graph
            self.cached_runner = runner
        if self.cached_runner is None:
            return self.original_forward(**inputs)
        return self._call_with_supported_keywords(self.cached_runner, inputs)


def _enable_fused_v2(network: LearnedOptimizer) -> None:
    try:
        module = importlib.import_module("nedo.nn.fused_multigrid_v2")
    except ImportError:
        print("[fused-v2] module unavailable; using eager network timing", flush=True)
        return
    try:
        network.forward = _FusedV2Dispatch(network, module)
    except RuntimeError as error:
        print(f"[fused-v2] {error}; using eager network timing", flush=True)
        return
    print("[fused-v2] enabled for supported CUDA model/graph combinations", flush=True)


# ---------------------------------------------------------------------------
# Crucible adapters (reference time is measured and removed from wall clock)
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _reference_clock(module, function_name: str, device: torch.device) -> Iterator[list[float]]:
    original = getattr(module, function_name)
    elapsed = [0.0]

    def timed(*args, **kwargs):
        _sync(device)
        start = time.perf_counter()
        try:
            return original(*args, **kwargs)
        finally:
            _sync(device)
            elapsed[0] += time.perf_counter() - start

    setattr(module, function_name, timed)
    try:
        yield elapsed
    finally:
        setattr(module, function_name, original)


@contextlib.contextmanager
def _cpu_sync_compat(device: torch.device):
    """crucible_rung0 predates the guarded CUDA syncs in the other scripts."""
    if device.type != "cpu":
        yield
        return
    original = torch.cuda.synchronize
    torch.cuda.synchronize = lambda: None
    try:
        yield
    finally:
        torch.cuda.synchronize = original


def _scene_filter(args) -> set[str] | None:
    if not args.scenes:
        return None
    return {scene.strip() for scene in args.scenes.split(",") if scene.strip()}


def _run_tet_crucibles(args, network, device, wanted: set[str] | None) -> list[dict]:
    specs = tet_crucible.build_tet_crucibles(device)
    if wanted is not None:
        specs = [spec for spec in specs if spec.name in wanted]
    if not specs:
        return []
    truth_path = Path(args.tet_truth) if args.tet_truth else Path(args.out_dir) / "newton_truth.pt"
    truth = tet_crucible._compute_newton_truth(specs, truth_path)
    missing = [spec.name for spec in specs if spec.name not in truth]
    if missing:
        raise ValueError(f"{truth_path} is missing tet scenes: {missing}")

    rows = []
    for spec in specs:
        default_k = int(args.k) if args.k is not None else int(spec.K)
        sweep = _pareto_values(args.pareto_ks)
        budgets = [default_k] + [K for K in sweep if K != default_k]
        for K in budgets:
            with _cpu_sync_compat(device):
                with _reference_clock(tet_crucible, "solve_newton_pcg", device) as reference_s:
                    summaries, _, _ = tet_crucible.evaluate_tet_model(
                        args.name, network, [spec], truth, mode="network", k_override=K,
                    )
            raw = summaries[0]
            # evaluate_tet_model includes local Newton reference solves in its
            # legacy timer.  Remove those solves for the Pareto wall clock.
            raw["ms_per_step"] = max(
                0.0,
                _finite(raw.get("ms_per_step")) - reference_s[0] * 1000.0 / max(1, spec.frames),
            )
            rows.append(_canonical_row(
                raw,
                model=args.name,
                family="tet",
                scene=spec.name,
                K=K,
                dt=spec.dt,
                n_verts=len(spec.rest),
                n_coarse=int(raw.get("coarse_nodes", 0)),
                extra_metric_val=raw.get("deflection_ratio"),
            ))
    return rows


def _run_abd_crucibles(args, network, device, wanted: set[str] | None) -> list[dict]:
    specs = abd_crucible.build_abd_crucibles(device)
    if wanted is not None:
        specs = [spec for spec in specs if spec.name in wanted]
    if not specs:
        return []
    truth_path = Path(args.abd_truth) if args.abd_truth else Path(args.out_dir) / "newton_truth_abd.pt"
    truth = abd_crucible._compute_newton_truth(specs, truth_path, device)
    missing = [spec.name for spec in specs if spec.name not in truth]
    if missing:
        raise ValueError(f"{truth_path} is missing ABD scenes: {missing}")

    rows = []
    for spec in specs:
        default_k = int(args.k) if args.k is not None else int(spec.K)
        sweep = _pareto_values(args.pareto_ks)
        budgets = [default_k] + [K for K in sweep if K != default_k]
        for K in budgets:
            with _reference_clock(abd_crucible, "solve_crucible_newton", device) as reference_s:
                summaries, _ = abd_crucible.evaluate_abd_model(
                    args.name,
                    network,
                    [spec],
                    truth,
                    mode="network",
                    k_override=K,
                    device=device,
                    dtype=torch.float32,
                )
            raw = summaries[0]
            raw["ms_per_step"] = max(
                0.0,
                _finite(raw.get("ms_per_step")) - reference_s[0] * 1000.0 / max(1, spec.frames),
            )
            rows.append(_canonical_row(
                raw,
                model=args.name,
                family="abd",
                scene=spec.name,
                K=K,
                dt=spec.dt,
                n_verts=int(raw.get("nodes", spec.num_nodes)),
                n_coarse=int(raw.get("coarse_nodes", 0)),
                extra_metric_val=raw.get("ortho_err_rms"),
            ))
    return rows


# ---------------------------------------------------------------------------
# Rod evaluation (same physics/reference as train_rung2b_rod, unified metrics)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _evaluate_rod_scene(args, network, device, spec, K: int) -> dict:
    name, sample, frames, _default_k = spec
    system = RodSystem(
        rest=sample.rest,
        edges=sample.edges,
        hinges=sample.hinges,
        stretch_stiffness=sample.stretch_stiffness,
        bend_stiffness=sample.bend_stiffness,
        mass=sample.vertex_mass,
        pinned=sample.pinned,
        dt=sample.dt,
        gravity=sample.gravity,
        has_ground=sample.has_ground,
        ground_y=sample.ground_y,
    )
    use_hess = getattr(network, "hessian_features", "none") != "none"
    _, _, h6_rest = system.eval_all(
        sample.rest, sample.rest, sample.rest,
        need_energy=False, need_grad=False, need_hess=True,
    )
    vertex_stiffness = (h6_rest[:, 0] + h6_rest[:, 1] + h6_rest[:, 2]) / 3.0
    inertia_diag = sample.vertex_mass / (sample.dt * sample.dt)
    graph = _rod_graph(sample.edges, len(sample.rest), network, v_stiff=vertex_stiffness)
    coarse_nodes = _coarse_count(graph)
    free = ~sample.pinned

    positions = sample.initial_positions.clone()
    velocity = sample.initial_velocity.clone()
    history = network.initial_history(positions[None])
    rho_values, gap_values, grms_values = [], [], []
    monotone_hits, monotone_total = 0, 0
    zigzag_values = []
    exploded = False
    probe_frames = {0, frames // 2, frames - 1}
    reference_s = 0.0

    _sync(device)
    start = time.perf_counter()
    for frame in range(frames):
        inertial = positions + sample.dt * velocity
        if sample.pin_targets is not None and bool(sample.pinned.any()):
            inertial[sample.pinned] = sample.pin_targets
        candidate = inertial.clone()
        e_init, gradient, h6 = system.eval_all(
            candidate, inertial, positions,
            need_energy=True, need_grad=True, need_hess=use_hess,
        )
        g0_rms = float(
            gradient.masked_fill(sample.pinned[:, None], 0.0)[free].square().mean().sqrt()
        ) if bool(free.any()) else 0.0

        e_star = None
        if frame in probe_frames and bool(torch.isfinite(e_init)) and g0_rms > 1e-7:
            _sync(device)
            reference_start = time.perf_counter()
            try:
                _, reference = _solve_rod_lbfgs_truth(
                    system, candidate, inertial, positions, sample.pin_targets,
                )
            finally:
                _sync(device)
                reference_s += time.perf_counter() - reference_start
            e_star = _finite(reference.get("e_star"), float("nan"))
            if not math.isfinite(e_star):
                e_star = None

        previous_energy = float(e_init)
        previous_update = None
        for _iteration in range(K):
            update, history = network(
                gradient=gradient[None],
                history=history,
                pinned=sample.pinned,
                graph=graph,
                hessian6=h6 if use_hess else None,
                inertia_diag=inertia_diag if use_hess else None,
            )
            update = update[0].masked_fill(sample.pinned[:, None], 0.0)
            if previous_update is not None:
                old_norm = previous_update[free].norm(dim=-1)
                new_norm = update[free].norm(dim=-1)
                valid = (old_norm > 1e-12) & (new_norm > 1e-12)
                if bool(valid.any()):
                    cosine = (
                        (update[free][valid] * previous_update[free][valid]).sum(-1)
                        / (old_norm[valid] * new_norm[valid])
                    ).clamp(-1.0, 1.0)
                    zigzag_values.extend(cosine.float().cpu().tolist())
            previous_update = update

            candidate = candidate + update
            if sample.pin_targets is not None and bool(sample.pinned.any()):
                candidate[sample.pinned] = sample.pin_targets
            e_next, gradient, h6 = system.eval_all(
                candidate, inertial, positions,
                need_energy=True, need_grad=True, need_hess=use_hess,
            )
            if not bool(torch.isfinite(e_next)) or not bool(torch.isfinite(candidate).all()):
                exploded = True
                break
            monotone_total += 1
            if float(e_next) < previous_energy:
                monotone_hits += 1
            previous_energy = float(e_next)
        if exploded:
            break

        g_end = float(
            gradient.masked_fill(sample.pinned[:, None], 0.0)[free].square().mean().sqrt()
        ) if bool(free.any()) else 0.0
        grms_values.append(g_end)
        if g0_rms > 1e-12 and g_end > 0.0:
            rho_values.append(math.log10(g0_rms / max(g_end, 1e-20)) / K)
        denominator = float(e_init) - e_star if e_star is not None else 0.0
        if denominator > 1e-12:
            gap_values.append((previous_energy - e_star) / denominator)
        velocity = (candidate - positions) / sample.dt
        positions = candidate

    _sync(device)
    elapsed = time.perf_counter() - start - reference_s
    if not exploded:
        lengths = (positions[sample.edges[:, 1]] - positions[sample.edges[:, 0]]).norm(dim=-1)
        strain = (lengths - system.rest_lengths).abs() / system.rest_lengths
        strain_rms = float(strain.square().mean().sqrt()) if len(strain) else 0.0
        metrics = rod_metrics(positions, sample.edges, system.rest_lengths)
        stretch_p99 = metrics["stretch_p99"]
    else:
        strain_rms = 0.0
        stretch_p99 = 0.0

    raw = {
        "exploded": exploded,
        "rho_K": _mean(rho_values),
        "rel_energy_gap": _mean(gap_values),
        "r_gRMS": _mean(grms_values),
        "monotone_rate": monotone_hits / max(1, monotone_total),
        "zigzag_cos_p50": _median(zigzag_values),
        "ms_per_step": max(0.0, elapsed) * 1000.0 / max(1, frames),
    }
    row = _canonical_row(
        raw,
        model=args.name,
        family="rod",
        scene=name,
        K=K,
        dt=sample.dt,
        n_verts=len(sample.rest),
        n_coarse=coarse_nodes,
        extra_metric_val=strain_rms,
    )
    print(
        f"[{args.name:18s}] {name:30s} | K={K:3d} | expl={str(exploded):5s} "
        f"| rhoK={row['rho_K']:+.3f} | relE={row['rel_energy_gap']:.3e} "
        f"| strain={strain_rms:.3e} | p99={_finite(stretch_p99):.3e} "
        f"| {row['ms_per_step']:.3f}ms/st",
        flush=True,
    )
    return row


def _run_rod_crucibles(args, network, device, wanted: set[str] | None) -> list[dict]:
    specs = build_rod_crucibles(device)
    if wanted is not None:
        specs = [spec for spec in specs if spec[0] in wanted]
    rows = []
    for spec in specs:
        default_k = int(args.k) if args.k is not None else int(spec[3])
        sweep = _pareto_values(args.pareto_ks)
        budgets = [default_k] + [K for K in sweep if K != default_k]
        for K in budgets:
            rows.append(_evaluate_rod_scene(args, network, device, spec, K))
    return rows


# ---------------------------------------------------------------------------
# Official cloth + volumetric scenes
# ---------------------------------------------------------------------------


def _official_energy(solver, state, positions):
    return solver.energy.evaluate(
        positions,
        state.inertial,
        state.positions,
        state.body_contact,
        cloth_pairs=state.collision_snapshot.contacts,
    )[0]


def _official_gradient(solver, state, positions):
    return solver.energy.gradient(
        positions,
        state.inertial,
        state.positions,
        state.body_contact,
        cloth_pairs=state.collision_snapshot.contacts,
    )


def _solve_official_lbfgs(solver, state, control, max_iter: int):
    """Float32 L-BFGS on the same frozen-contact incremental potential.

    Official cloth has no serialized Newton trajectory.  As in the tet/ABD/rod
    evaluators, the reference is therefore local to each probe frame of the
    current rollout.  Contact geometry and friction history remain frozen while
    solving that frame, exactly as they are for the learned iterations.
    """
    model = solver.model
    initial = state.candidate.detach().clone()
    pinned = model.pinned
    free = ~pinned
    free_indices = free.nonzero().flatten()
    e0 = _official_energy(solver, state, initial)
    if not bool(free.any()) or max_iter <= 0 or not bool(torch.isfinite(e0)):
        return initial, float(e0)

    base = initial.clone()
    free_positions = initial[free_indices].clone().requires_grad_(True)

    class _OfficialFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, free_values):
            full = base.clone()
            full[free_indices] = free_values.detach()
            if solver.has_pins:
                full[solver.pin_indices] = control.pin_targets
            energy = _official_energy(solver, state, full)
            gradient = _official_gradient(solver, state, full)
            ctx.save_for_backward(gradient[free_indices])
            return energy

        @staticmethod
        def backward(ctx, output_gradient):
            (gradient,) = ctx.saved_tensors
            return output_gradient * gradient

    optimizer = torch.optim.LBFGS(
        [free_positions],
        lr=1.0,
        max_iter=max_iter,
        tolerance_grad=1e-8,
        tolerance_change=1e-12,
        history_size=20,
        line_search_fn="strong_wolfe",
    )

    def closure():
        optimizer.zero_grad()
        loss = _OfficialFn.apply(free_positions)
        loss.backward()
        return loss

    try:
        optimizer.step(closure)
    except (RuntimeError, ValueError) as error:
        print(f"[reference warning] {type(error).__name__}: {error}; using initial energy", flush=True)
        return initial, float(e0)

    result = base.clone()
    result[free_indices] = free_positions.detach()
    if solver.has_pins:
        result[solver.pin_indices] = control.pin_targets
    energy = _official_energy(solver, state, result)
    if not bool(torch.isfinite(energy)) or not bool(torch.isfinite(result).all()):
        return initial, float(e0)
    return result, float(energy)


def _body_penetration_max(model, positions, body_contact) -> float:
    if body_contact is None:
        return 0.0
    points = body_contact.collision_points
    normals = body_contact.collision_normals
    if points.numel() == 0 or normals.numel() == 0:
        return 0.0
    gap = ((positions[:, None, :] - points) * normals).sum(dim=-1)
    penetration = (model.config.body_contact_radius - gap).clamp_min(0.0)
    return float(penetration.max()) if penetration.numel() else 0.0


_CLOTH_PENETRATION_LAUNCHER = KernelLauncher()


def _cloth_penetration_max(solver, positions, pairs) -> float:
    """Maximum actual VT/EE penetration on the active frozen contact set."""
    model = solver.model
    if pairs is None or model.config.cloth_contact_stiffness <= 0.0:
        return 0.0
    count = len(pairs.vertex_ids) + len(pairs.edge_a)
    if count == 0:
        return 0.0
    # Reuse the Energy object's persistent int32 Warp topology views.
    base_energy = solver.energy.base if hasattr(solver.energy, "base") else solver.energy
    faces_wp = base_energy.static[1]
    edges_wp = base_energy.static[6]
    penetration = positions.new_zeros(count)
    with wp.ScopedStream(warp_stream(positions.device), sync_enter=False, sync_exit=False):
        _CLOTH_PENETRATION_LAUNCHER.launch(
            _cloth_pair_penetration_kernel,
            count,
            inputs=[
                (positions.contiguous(), wp.vec3),
                faces_wp,
                edges_wp,
                from_torch(pairs.vertex_ids),
                from_torch(pairs.face_ids),
                from_torch(pairs.edge_a),
                from_torch(pairs.edge_b),
                float(model.config.cloth_contact_radius),
                float(solver.config.edge_eps),
                from_torch(penetration),
            ],
            device=str(positions.device),
        )
    return float(penetration.max())


@torch.no_grad()
def _evaluate_official_case(
    args,
    network,
    device,
    case: OfficialCase,
    K: int,
) -> dict:
    scene, model, solver_config, _ = official_suite._build_scene_and_model(
        Path(args.configs) / case.config,
        Path(args.examples),
        device,
        dt_override=case.dt,
        contact_model=case.contact_model,
        dat_override=case.dat,
        iters_override=K,
    )
    use_hess = getattr(network, "hessian_features", "none") != "none"
    coarsen_mode = getattr(network, "coarsen_mode", "fixed")
    need_rest_hess = coarsen_mode == "stiffness_amg"
    cloth_hess_fn = None
    if use_hess or need_rest_hess:
        from nedo.energy.cloth_hessian import cloth_block_hessian6
        cloth_hess_fn = cloth_block_hessian6

    graph_edges = model.edges if model.graph_edges is None else model.graph_edges
    loops = torch.arange(len(model.rest), device=device).expand(2, -1)
    adjacency = torch.cat((graph_edges.T, graph_edges.T.flip(0), loops), dim=1)
    vertex_stiffness = None
    inertia_diag = None
    if need_rest_hess:
        # Stiffness AMG always uses the checkpoint's rest-state Hessian.  For
        # official tets _eval_model_hess dispatches to HeterogeneousTetSystem;
        # for cloth it dispatches to cloth_block_hessian6.
        h6_rest, inertia_diag = official_suite._eval_model_hess(
            model, model.rest, cloth_hess_fn,
        )
        vertex_stiffness = (h6_rest[:, 0] + h6_rest[:, 1] + h6_rest[:, 2]) / 3.0
    graph = build_foundation_graph(
        adjacency,
        len(model.rest),
        multigrid=getattr(network, "multigrid", False),
        coarse_levels=getattr(network, "coarse_levels", 2),
        coarsen_mode=coarsen_mode,
        target_coarsen_ratio=getattr(network, "target_coarsen_ratio", 10.0),
        vertex_stiffness=vertex_stiffness,
        amg_ratio_threshold=getattr(network, "amg_ratio_threshold", 10.0),
    )
    coarse_nodes = _coarse_count(graph)
    body_faces = (
        scene.body_faces_without_hands
        if scene.body_faces_without_hands is not None
        else scene.body_faces
    )
    solver = Solver(
        model,
        network,
        body_faces,
        config=solver_config,
        prescribe_pins=scene.prescribe_before_step,
        graph=graph,
    )
    state = State(scene.positions.clone(), scene.velocity.clone())
    free = ~model.pinned
    frames = int(args.cloth_frames)

    rho_values, gap_values, grms_values = [], [], []
    monotone_hits, monotone_total = 0, 0
    zigzag_values = []
    exploded = False
    penetration_max = 0.0
    reference_s = 0.0
    probe_frames = {0, frames // 2, frames - 1}
    deflection_numerator = 0.0
    deflection_denominator = 0.0

    _sync(device)
    start = time.perf_counter()
    for frame in range(frames):
        t_current = frame * case.dt
        t_next = (frame + 1) * case.dt
        control = Control(scene.body_at(t_current), scene.body_at(t_next), scene.pins_at(t_next))
        solver.prepare(state, control)
        initial_candidate = state.candidate
        e_init = _official_energy(solver, state, initial_candidate)
        gradient = _official_gradient(solver, state, initial_candidate)
        g0_rms = float(
            gradient.masked_fill(model.pinned[:, None], 0.0)[free].square().mean().sqrt()
        ) if bool(free.any()) else 0.0

        e_star = None
        reference_positions = None
        if frame in probe_frames and bool(torch.isfinite(e_init)) and g0_rms > 1e-7:
            _sync(device)
            reference_start = time.perf_counter()
            try:
                reference_positions, reference_energy = _solve_official_lbfgs(
                    solver, state, control, int(args.reference_max_iter),
                )
            finally:
                _sync(device)
                reference_s += time.perf_counter() - reference_start
            reference_energy = _finite(reference_energy, float("nan"))
            if math.isfinite(reference_energy):
                e_star = reference_energy

        previous_energy = float(e_init)
        previous_update = None
        for iteration in range(K):
            h6 = None
            if use_hess:
                h6, inertia_diag = official_suite._eval_model_hess(
                    model,
                    state.candidate,
                    cloth_hess_fn,
                    body_contact=state.body_contact,
                    cloth_pairs=state.collision_snapshot.contacts,
                )
            update, history = network(
                gradient=gradient[None],
                history=state.history,
                pinned=model.pinned,
                graph=graph,
                hessian6=h6,
                inertia_diag=inertia_diag if use_hess else None,
            )
            previous_candidate = state.candidate
            proposed = solver.constrain(previous_candidate + update[0], control)
            if solver.dat is not None:
                projection = solver.dat.project(state.collision_snapshot, proposed, previous_candidate)
                proposed = projection.positions
                if bool(projection.needs_refresh[0]):
                    state.collision_snapshot = solver.detect(proposed)
            actual_update = proposed - previous_candidate

            if previous_update is not None:
                old_norm = previous_update[free].norm(dim=-1)
                new_norm = actual_update[free].norm(dim=-1)
                valid = (old_norm > 1e-12) & (new_norm > 1e-12)
                if bool(valid.any()):
                    cosine = (
                        (actual_update[free][valid] * previous_update[free][valid]).sum(-1)
                        / (old_norm[valid] * new_norm[valid])
                    ).clamp(-1.0, 1.0)
                    zigzag_values.extend(cosine.float().cpu().tolist())
            previous_update = actual_update

            e_next = _official_energy(solver, state, proposed)
            if not bool(torch.isfinite(e_next)) or not bool(torch.isfinite(proposed).all()):
                exploded = True
                break
            gradient = _official_gradient(solver, state, proposed)
            monotone_total += 1
            if float(e_next) < previous_energy:
                monotone_hits += 1
            previous_energy = float(e_next)
            state.candidate = proposed
            state.history = type(history)(
                history.last_gradient,
                actual_update[None],
                solver.clamp_log_scale(history.log_scale),
                history.latent,
            )
            state.iteration += 1
        if exploded:
            break

        g_end = float(
            gradient.masked_fill(model.pinned[:, None], 0.0)[free].square().mean().sqrt()
        ) if bool(free.any()) else 0.0
        grms_values.append(g_end)
        if g0_rms > 1e-12 and g_end > 0.0:
            rho_values.append(math.log10(g0_rms / max(g_end, 1e-20)) / K)
        denominator = float(e_init) - e_star if e_star is not None else 0.0
        if denominator > 1e-12:
            gap_values.append((previous_energy - e_star) / denominator)

        penetration_max = max(
            penetration_max,
            _body_penetration_max(model, state.candidate, state.body_contact),
            _cloth_penetration_max(solver, state.candidate, state.collision_snapshot.contacts),
        )
        previous_positions = state.positions
        if frame == frames - 1 and reference_positions is not None:
            deflection_numerator = float((state.candidate - previous_positions).norm(dim=-1).mean())
            deflection_denominator = float((reference_positions - previous_positions).norm(dim=-1).mean())
        solver.finish(state)
        if not bool(torch.isfinite(state.positions).all()):
            exploded = True
            break

    _sync(device)
    elapsed = time.perf_counter() - start - reference_s
    deflection_ratio = (
        deflection_numerator / deflection_denominator
        if deflection_denominator > 1e-12
        else 0.0
    )
    extra = deflection_ratio if case.family == "tet" else penetration_max * 1000.0
    raw = {
        "exploded": exploded,
        "rho_K": _mean(rho_values),
        "rel_energy_gap": _mean(gap_values),
        "r_gRMS": _mean(grms_values),
        "monotone_rate": monotone_hits / max(1, monotone_total),
        "zigzag_cos_p50": _median(zigzag_values),
        "ms_per_step": max(0.0, elapsed) * 1000.0 / max(1, frames),
    }
    row = _canonical_row(
        raw,
        model=args.name,
        family=case.family,
        scene=case.name,
        K=K,
        dt=case.dt,
        n_verts=len(model.rest),
        n_coarse=coarse_nodes,
        extra_metric_val=extra,
    )
    print(
        f"[{args.name:18s}] {case.name:30s} | K={K:3d} | expl={str(exploded):5s} "
        f"| rhoK={row['rho_K']:+.3f} | relE={row['rel_energy_gap']:.3e} "
        f"| {row['extra_metric_name']}={row['extra_metric_val']:.3e} "
        f"| {row['ms_per_step']:.3f}ms/st",
        flush=True,
    )
    return row


def _run_official_family(args, network, device, family: str, wanted: set[str] | None) -> list[dict]:
    cases = [case for case in OFFICIAL_CASES if case.family == family]
    if wanted is not None:
        cases = [case for case in cases if case.name in wanted]
    rows = []
    for case in cases:
        default_k = int(args.k) if args.k is not None else int(case.K)
        sweep = _pareto_values(args.pareto_ks)
        budgets = [default_k] + [K for K in sweep if K != default_k]
        for K in budgets:
            rows.append(_evaluate_official_case(args, network, device, case, K))
    return rows


# ---------------------------------------------------------------------------
# Transfer matrix
# ---------------------------------------------------------------------------


def _parse_specialists(value: str) -> dict[str, str]:
    mapping = {}
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"invalid --specialists item {item!r}; expected family=model")
        family, model = (part.strip() for part in item.split("=", 1))
        if family not in FAMILIES or not model:
            raise ValueError(f"invalid --specialists item {item!r}; families are {FAMILIES}")
        mapping[family] = model
    if not mapping:
        raise ValueError("--specialists must contain at least one family=model entry")
    return mapping


def _geometric_mean(values: Iterable[float]) -> float:
    """Finite geometric mean, flooring non-positive diagnostics at 1e-12.

    Energy gaps and logarithmic contraction rates can be zero or negative for a
    diverged rollout.  Flooring (rather than dropping those rows) keeps failed
    scenes in the aggregate and makes the transfer ratio conservative.
    """
    clean = [max(1e-12, _finite(value)) for value in values]
    if not clean:
        return 0.0
    return float(math.exp(float(np.mean(np.log(clean)))))


def _ratio(numerator: float, denominator: float) -> float:
    log_ratio = math.log(max(1e-12, numerator)) - math.log(max(1e-12, denominator))
    return float(math.exp(max(-700.0, min(700.0, log_ratio))))


TRANSFER_COLUMNS = (
    "model",
    "family",
    "specialist",
    "n_rows",
    "n_scenes",
    "rel_energy_gap",
    "rho_K",
    "specialist_rel_energy_gap",
    "specialist_rho_K",
    "transfer_ratio_rel_energy_gap",
    "transfer_ratio_rho_K",
)


def build_transfer_table(
    input_dir: str | Path,
    specialists: dict[str, str],
    out_dir: str | Path | None = None,
) -> list[dict]:
    """Aggregate ``foundation_eval_*.csv`` and write the transfer matrix."""
    input_dir = Path(input_dir)
    records = {}
    paths = sorted(input_dir.rglob("foundation_eval_*.csv"))
    for path in paths:
        with path.open("r", encoding="utf-8", newline="") as handle:
            for line_number, row in enumerate(csv.DictReader(handle), 2):
                try:
                    model = row["model"]
                    family = row["family"]
                    scene = row["scene"]
                    K = int(row["K"])
                    if family not in FAMILIES:
                        raise ValueError(f"unknown family {family!r}")
                    records[(model, family, scene, K)] = {
                        "model": model,
                        "family": family,
                        "scene": scene,
                        "K": K,
                        "rel_energy_gap": _finite(row["rel_energy_gap"]),
                        "rho_K": _finite(row["rho_K"]),
                    }
                except (KeyError, TypeError, ValueError) as error:
                    raise ValueError(f"invalid row at {path}:{line_number}: {error}") from error
    if not records:
        raise ValueError(f"no foundation_eval_*.csv rows found under {input_dir}")

    groups = {}
    for record in records.values():
        groups.setdefault((record["model"], record["family"]), []).append(record)
    available_families = {family for _model, family in groups}
    for family in sorted(available_families):
        if family not in specialists:
            raise ValueError(f"missing specialist for family {family!r}")
        specialist = specialists[family]
        if (specialist, family) not in groups:
            raise ValueError(f"specialist model {specialist!r} has no {family!r} rows")

    aggregates = {}
    for key, rows in groups.items():
        aggregates[key] = {
            "rel_energy_gap": _geometric_mean(row["rel_energy_gap"] for row in rows),
            "rho_K": _geometric_mean(row["rho_K"] for row in rows),
            "n_scenes": len({row["scene"] for row in rows}),
        }

    output = []
    order = {family: index for index, family in enumerate(FAMILIES)}
    for model, family in sorted(groups, key=lambda key: (order[key[1]], key[0])):
        rows = groups[(model, family)]
        general = aggregates[(model, family)]
        specialist_name = specialists[family]
        specialist = aggregates[(specialist_name, family)]
        output.append({
            "model": model,
            "family": family,
            "specialist": specialist_name,
            "n_rows": len(rows),
            "n_scenes": general["n_scenes"],
            "rel_energy_gap": general["rel_energy_gap"],
            "rho_K": general["rho_K"],
            "specialist_rel_energy_gap": specialist["rel_energy_gap"],
            "specialist_rho_K": specialist["rho_K"],
            "transfer_ratio_rel_energy_gap": _ratio(
                general["rel_energy_gap"], specialist["rel_energy_gap"],
            ),
            "transfer_ratio_rho_K": _ratio(general["rho_K"], specialist["rho_K"]),
        })

    destination = Path(out_dir) if out_dir is not None else input_dir
    _write_dict_tables(output, destination / "transfer_matrix", TRANSFER_COLUMNS)
    return output


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _pareto_values(value: str | tuple[int, ...] | None) -> tuple[int, ...]:
    if not value:
        return ()
    if isinstance(value, tuple):
        return value
    budgets = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            K = int(item)
        except ValueError as error:
            raise ValueError(f"invalid Pareto K {item!r}") from error
        if K <= 0:
            raise ValueError("Pareto K values must be positive integers")
        budgets.append(K)
    return tuple(dict.fromkeys(budgets))


def _parse_families(value: str) -> tuple[str, ...]:
    if value.strip().lower() == "all":
        return FAMILIES
    selected = []
    for item in value.split(","):
        family = item.strip().lower()
        if not family:
            continue
        if family not in FAMILIES:
            raise ValueError(f"unknown family {family!r}; choose from {FAMILIES} or all")
        if family not in selected:
            selected.append(family)
    if not selected:
        raise ValueError("--families selected no families")
    return tuple(selected)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=str, default=None, help="checkpoint to evaluate")
    parser.add_argument("--name", type=str, default=None, help="model name used in output rows/files")
    parser.add_argument("--out-dir", type=str, default=None, help="output directory")
    parser.add_argument("--families", type=str, default="all", help="comma-separated subset or all")
    parser.add_argument("--tet-truth", type=str, default=None, help="optional shared newton_truth.pt")
    parser.add_argument("--abd-truth", type=str, default=None, help="optional shared newton_truth_abd.pt")
    parser.add_argument("--cloth-frames", type=int, default=20, help="official-scene rollout length (20 fast, 60 full)")
    parser.add_argument("--pareto-ks", type=str, default=None, help="comma-separated K sweep, e.g. 3,5,10,15,30,50")
    parser.add_argument("--use-fused-v2", action="store_true", help="use nedo.nn.fused_multigrid_v2 when supported")
    parser.add_argument("--transfer-table", type=str, default=None, metavar="DIR", help="aggregate foundation_eval_*.csv under DIR")
    parser.add_argument("--specialists", type=str, default=None, help="e.g. cloth=R3_0,tet=R1B_9,abd=R2_3,rod=R2B_1")

    # Dataset location and reproducible benchmark controls.  Defaults retain
    # the source evaluators' paths where available and the repo configs otherwise.
    default_examples = ROOT.parent / "nedo-examples"
    parser.add_argument("--examples", type=str, default=str(default_examples))
    parser.add_argument("--configs", type=str, default=str(ROOT / "examples" / "configs"))
    parser.add_argument("--device", type=str, default=None, help="defaults to cuda:0 when available, else cpu")
    parser.add_argument("--scenes", type=str, default=None, help="optional exact comma-separated scene filter")
    parser.add_argument("--k", type=int, default=None, help="override each scene's default K (Pareto Ks are additional)")
    parser.add_argument("--reference-max-iter", type=int, default=60, help="official-scene local L-BFGS reference budget")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.transfer_table is not None:
            if not args.specialists:
                parser.error("--transfer-table requires --specialists")
            build_transfer_table(
                args.transfer_table,
                _parse_specialists(args.specialists),
                args.out_dir,
            )
            return

        if not args.ckpt or not args.name or not args.out_dir:
            parser.error("evaluation requires --ckpt, --name and --out-dir")
        if Path(args.name).name != args.name or args.name in (".", ".."):
            parser.error("--name must be a single safe path component")
        if args.cloth_frames <= 0:
            parser.error("--cloth-frames must be positive")
        if args.k is not None and args.k <= 0:
            parser.error("--k must be positive")
        if args.reference_max_iter < 0:
            parser.error("--reference-max-iter must be nonnegative")
        args.families = _parse_families(args.families)
        args.pareto_ks = _pareto_values(args.pareto_ks)
        Path(args.out_dir).mkdir(parents=True, exist_ok=True)

        device = torch.device(args.device) if args.device else torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )
        network = _load_network(args.ckpt, device)
        if args.use_fused_v2:
            _enable_fused_v2(network)
        wanted = _scene_filter(args)

        rows = []
        for family in args.families:
            if family == "tet":
                rows.extend(_run_tet_crucibles(args, network, device, wanted))
                rows.extend(_run_official_family(args, network, device, "tet", wanted))
            elif family == "cloth":
                rows.extend(_run_official_family(args, network, device, "cloth", wanted))
            elif family == "abd":
                rows.extend(_run_abd_crucibles(args, network, device, wanted))
            elif family == "rod":
                rows.extend(_run_rod_crucibles(args, network, device, wanted))

        rows = _deduplicate(rows)
        if not rows:
            raise ValueError("no scenes matched the requested families/filter")
        _write_tables(rows, Path(args.out_dir) / f"foundation_eval_{args.name}")
        if args.pareto_ks:
            pareto = _deduplicate(row for row in rows if int(row["K"]) in args.pareto_ks)
            if not pareto:
                raise ValueError("no Pareto rows were produced")
            _write_tables(pareto, Path(args.out_dir) / f"pareto_{args.name}")
        print(f"wrote {len(rows)} unified rows to {args.out_dir}", flush=True)
    except (ValueError, FileNotFoundError, KeyError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
