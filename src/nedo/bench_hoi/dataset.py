"""Procedural HOI Multi-Axis Training & Stress-Test Dataset Generator (`PROB-008`).

Generates reproducible randomized HOI episodes spanning:
  - Parallel rigid-body grasps (both high-friction force closure and low-friction slip regimes)
  - Soft-silicone Tet pad in-hand twist with heterogeneous stiffness/Poisson ratio
  - Compliant narrow-tolerance peg-in-hole insertions with randomized misalignment & clearance

Exports a clean portable dataset directory:
  - `manifest.jsonl`: one JSON record per episode with exact physical parameters, stress axes,
    DOF counts, initial clearance, and shard path
  - `dataset_summary.json`: aggregate coverage across stress axes, parameter ranges, and SHA256
  - `episodes/<ep_id>.pt`: initial states, adjacency graph, inertia diagonal, servo target sequence,
    and optional short Float64 Newton-CCD reference rollout frames for supervised training
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import BENCH_HOI_VERSION
from .certify import _run_f64_rollout
from .scenes_hoi import (
    build_hoi_grasp_lift,
    build_hoi_peg_in_hole_compliant,
    build_hoi_soft_pad_rigid_twist,
)


@dataclass(frozen=True)
class HOIDatasetEpisodeMeta:
    episode_id: str
    family: str  # "rigid_grasp" | "soft_pad_twist" | "peg_in_hole" | "low_fric_slip"
    seed: int
    n_nodes: int
    n_edges: int
    num_frames: int
    dt: float
    stress_axes: tuple[str, ...]
    params: dict[str, float | bool]
    init_min_clearance_mm: float
    has_f64_targets: bool
    tensor_path: str
    tensor_sha256: str


def generate_hoi_dataset(
    out_dir: str | Path,
    *,
    num_episodes: int = 32,
    seed: int = 20261213,
    device: torch.device | str = "cuda",
    num_frames: int = 24,
    solve_f64_episodes: int = 4,
) -> dict[str, Any]:
    """Generate a deterministic procedural HOI dataset with axis coverage & optional F64 targets."""
    root = Path(out_dir)
    ep_dir = root / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    families = ("rigid_grasp", "soft_pad_twist", "peg_in_hole", "low_fric_slip")
    records: list[HOIDatasetEpisodeMeta] = []
    axis_counts: dict[str, int] = {}
    family_counts: dict[str, int] = {f: 0 for f in families}

    for idx in range(num_episodes):
        fam = families[idx % len(families)]
        ep_seed = int(rng.integers(1, 2**31 - 1))
        ep_rng = np.random.default_rng(ep_seed)
        ep_id = f"hoi_ep_{idx:04d}_{fam}"

        if fam == "rigid_grasp":
            params: dict[str, float | bool] = {
                "friction": float(ep_rng.uniform(0.35, 0.85)),
                "jaw_f_max": float(ep_rng.uniform(7.5, 14.0)),
                "block_mass": float(ep_rng.uniform(0.12, 0.32)),
                "block_size": float(ep_rng.uniform(0.050, 0.072)),
                "negative_control": False,
            }
            prob = build_hoi_grasp_lift(
                device=device,
                scene_id=ep_id,
                friction=float(params["friction"]),
                jaw_f_max=float(params["jaw_f_max"]),
                block_mass=float(params["block_mass"]),
                block_size=float(params["block_size"]),
                num_frames=num_frames,
                negative_control=False,
            )
        elif fam == "low_fric_slip":
            params = {
                "friction": float(ep_rng.uniform(0.04, 0.12)),
                "jaw_f_max": float(ep_rng.uniform(3.5, 6.0)),
                "block_mass": float(ep_rng.uniform(0.18, 0.30)),
                "block_size": float(ep_rng.uniform(0.052, 0.068)),
                "negative_control": True,
            }
            prob = build_hoi_grasp_lift(
                device=device,
                scene_id=ep_id,
                friction=float(params["friction"]),
                jaw_f_max=float(params["jaw_f_max"]),
                block_mass=float(params["block_mass"]),
                block_size=float(params["block_size"]),
                num_frames=num_frames,
                negative_control=True,
            )
        elif fam == "soft_pad_twist":
            params = {
                "friction": float(ep_rng.uniform(0.45, 0.85)),
                "pad_youngs": float(10.0 ** ep_rng.uniform(4.4, 5.2)),
                "pad_poisson": float(ep_rng.uniform(0.38, 0.47)),
                "object_mass": float(ep_rng.uniform(0.10, 0.24)),
                "twist_deg": float(ep_rng.uniform(20.0, 50.0)),
            }
            prob = build_hoi_soft_pad_rigid_twist(
                device=device,
                friction=float(params["friction"]),
                pad_youngs=float(params["pad_youngs"]),
                pad_poisson=float(params["pad_poisson"]),
                object_mass=float(params["object_mass"]),
                twist_deg=float(params["twist_deg"]),
                num_frames=num_frames,
            )
        else:  # peg_in_hole
            params = {
                "friction": float(ep_rng.uniform(0.12, 0.40)),
                "misalign_deg": float(ep_rng.uniform(-6.0, 6.0)),
                "lateral_offset_m": float(ep_rng.uniform(-0.004, 0.004)),
                "slot_clearance_m": float(ep_rng.uniform(0.0032, 0.0055)),
                "kp_pos": float(ep_rng.uniform(300.0, 650.0)),
                "kp_rot": float(ep_rng.uniform(3.0, 8.0)),
            }
            prob = build_hoi_peg_in_hole_compliant(
                device=device,
                friction=float(params["friction"]),
                misalign_deg=float(params["misalign_deg"]),
                lateral_offset_m=float(params["lateral_offset_m"]),
                slot_clearance_m=float(params["slot_clearance_m"]),
                kp_pos=float(params["kp_pos"]),
                kp_rot=float(params["kp_rot"]),
                num_frames=num_frames,
            )

        rep0 = prob.audit_penetrations(prob.initial_positions, prob.initial_positions, None, None)
        servo_list = []
        for f in range(num_frames):
            bn = prob.control_at(f).body_next
            assert bn is not None
            servo_list.append(bn.cpu())
        servo_seq = torch.stack(servo_list, dim=0)

        ep_payload: dict[str, Any] = {
            "episode_id": ep_id,
            "family": fam,
            "seed": ep_seed,
            "dt": prob.dt,
            "num_frames": num_frames,
            "params": params,
            "stress_axes": list(prob.manifest.stress_axes),
            "initial_positions": prob.initial_positions.cpu(),
            "initial_velocity": prob.initial_velocity.cpu(),
            "pinned": prob.pinned.cpu(),
            "inertia_diag": prob.inertia_diag.cpu(),
            "adjacency": prob.adjacency.cpu(),
            "servo_targets": servo_seq,
        }

        has_f64 = idx < solve_f64_episodes
        if has_f64:
            roll = _run_f64_rollout(prob, num_frames=min(num_frames, 12), collect_telemetry=False, grad_inf_tol=1e-6, max_newton_iters=20)
            ep_payload["x_traj_f64"] = roll["x_traj_f64"]
            ep_payload["v_traj_f64"] = roll["v_traj_f64"]
            ep_payload["e_star_f64"] = roll["e_star_f64"]

        pt_path = ep_dir / f"{ep_id}.pt"
        torch.save(ep_payload, pt_path)
        sha = hashlib.sha256(pt_path.read_bytes()).hexdigest()

        rec = HOIDatasetEpisodeMeta(
            episode_id=ep_id,
            family=fam,
            seed=ep_seed,
            n_nodes=prob.num_nodes,
            n_edges=int(prob.adjacency.shape[1]),
            num_frames=num_frames,
            dt=prob.dt,
            stress_axes=prob.manifest.stress_axes,
            params=params,
            init_min_clearance_mm=float(rep0.min_clearance_m) * 1000.0,
            has_f64_targets=has_f64,
            tensor_path=str(pt_path.relative_to(root)),
            tensor_sha256=sha,
        )
        records.append(rec)
        family_counts[fam] += 1
        for ax in prob.manifest.stress_axes:
            axis_counts[ax] = axis_counts.get(ax, 0) + 1

    manifest_path = root / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(asdict(rec), sort_keys=True) + "\n")

    summary: dict[str, Any] = {
        "bench_hoi_version": BENCH_HOI_VERSION,
        "seed": seed,
        "num_episodes": len(records),
        "num_f64_supervised_episodes": sum(1 for r in records if r.has_f64_targets),
        "family_counts": family_counts,
        "stress_axis_coverage": dict(sorted(axis_counts.items())),
        "node_count_range": [min(r.n_nodes for r in records), max(r.n_nodes for r in records)],
        "manifest_path": str(manifest_path),
    }
    (root / "dataset_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary
