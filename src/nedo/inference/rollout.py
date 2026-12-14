"""Single-path NPCO v2 scene rollout engine, Morton reordering, and asynchronous frame recording."""
from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from .. import profile as _prof
from ..collision.joint import JointBodyConfig
from ..collision.topology import morton_mesh_permutation
from ..config import Config, TetMaterial, load_config, resolve_device
from ..energy import Energy, StitchEnergy, TetEnergy
from ..model import ModelBuilder, TetModelBuilder
from ..network.checkpoint import load_npco_v2_checkpoint
from ..scene import Scene
from ..solver.config import NPCOv2Config, SolverBudget
from ..solver.oracle import SceneOracle
from ..solver.state import OptimizerState
from ..solver.unified import UnifiedSolver


def reorder_scene(scene: Scene) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Morton-order vertices and elements for better GPU cache locality."""
    if scene.pin_mask is not None and bool(scene.pin_mask.any()):
        return None, None
    elements = scene.tets if scene.tets is not None else scene.faces
    perm, inv_perm, elem_order = morton_mesh_permutation(scene.rest, elements)
    scene.rest = scene.rest[perm].contiguous()
    scene.positions = scene.positions[perm].contiguous()
    scene.velocity = scene.velocity[perm].contiguous()
    scene.components = scene.components[perm.cpu().numpy()]
    if scene.tets is not None:
        scene.tets = inv_perm[scene.tets][elem_order].contiguous()
        if scene.tet_density is not None:
            scene.tet_density = scene.tet_density[elem_order].contiguous()
        if scene.tet_stiffness_scale is not None:
            scene.tet_stiffness_scale = scene.tet_stiffness_scale[elem_order].contiguous()
        if scene.tet_components is not None:
            scene.tet_components = scene.tet_components[elem_order.cpu().numpy()]
        if scene.skin_tets is not None:
            scene.skin_tets = inv_perm[scene.skin_tets].contiguous()
    else:
        scene.faces = inv_perm[scene.faces][elem_order].contiguous()
    if scene.stitch_indices.numel():
        scene.stitch_indices = inv_perm[scene.stitch_indices].contiguous()
    if scene.attachment_ids.numel():
        scene.attachment_ids = inv_perm[scene.attachment_ids].contiguous()
    return perm, inv_perm


def with_scene_constraints(energy: Any, scene: Scene, plan: dict[str, Any]) -> Any:
    """Wrap base scene energy with stitch and body-attachment springs when configured."""
    attachment_stiffness = plan.get("attachment_stiffness", 0.0)
    ids = scene.attachment_ids if attachment_stiffness else scene.attachment_ids[:0]
    if not (scene.stitch_indices.numel() or ids.numel()):
        return energy
    stiffness = plan["stitch_stiffness"] if scene.stitch_indices.numel() else 0.0
    return StitchEnergy(
        energy,
        scene.stitch_indices,
        scene.stitch_ratios,
        stiffness,
        ids,
        attachment_stiffness,
    )


def hold_final_pose(scene: Scene, seconds: float) -> None:
    """Extend a recorded body trajectory by holding its final pose for ``seconds``."""
    if scene.bodies is None:
        raise ValueError("hold_seconds is only supported for recorded body trajectories")
    scene.bodies = torch.cat((scene.bodies, scene.bodies[-1:]))
    scene.times = np.append(scene.times, scene.times[-1] + seconds)


def load_plan_and_scene(path: Path, device: torch.device) -> tuple[dict[str, Any], Config, Scene]:
    """Load a scene rollout YAML plan, merged base config, and geometry/trajectory ``Scene``."""
    plan: dict[str, Any] = yaml.safe_load(path.read_text()) or {}
    config = load_config(path.parent / plan["base_config"])
    config = replace(
        config,
        physics=replace(config.physics, **(plan.get("physics") or {})),
        solver=replace(config.solver, **(plan.get("solver") or {})),
    )
    if "scene" in plan:
        from ..scenes import generated_scene

        scene = generated_scene(plan, path.parent, config.physics.dt, device)
    else:
        scene = Scene.from_dir((path.parent / plan["sequence"]).resolve(), device)
    if scene.tets is None:
        config = replace(config, material=replace(config.material, **(plan.get("material") or {})))
    if plan.get("hold_seconds", 0.0):
        hold_final_pose(scene, plan["hold_seconds"])
    return plan, config, scene


@torch.no_grad()
def compute_metrics(
    frame: int,
    positions: torch.Tensor,
    oracle: SceneOracle,
    body: torch.Tensor,
    terms: dict[str, float],
    dt: float,
    elapsed: float,
) -> dict[str, Any]:
    """Compute per-checkpoint rollout diagnostics for ``metrics.jsonl``."""
    ratio = oracle.model.edge_ratios(positions)
    row: dict[str, Any] = {
        "step": frame,
        "time": frame * dt,
        "seconds": elapsed,
        "edge_p99": float(torch.quantile(ratio, 0.99)),
        "edge_max": float(ratio.max()),
        "bad_edge_fraction": float((ratio > 4).float().mean()),
        "energy": terms,
    }
    if oracle.body_query is not None and body.numel() > 0:
        contact = oracle.body_query.query(positions, body)
        gap = ((positions[:, None] - contact.collision_points) * contact.collision_normals).sum(-1)
        row["body_max_depth_mm"] = float((-gap).clamp_min(0).max() * 1000)
    if oracle.joint is not None and oracle.joint_metrics:
        row.update(oracle.joint_metrics)
    detector = oracle.detector
    for kind, capacity in [("vt", detector.config.vt_buffer_size), ("ee", detector.config.ee_buffer_size)]:
        if kind in detector.buffers:
            counts = detector.buffers[kind][1]
            row[f"{kind}_max_candidates"] = int(counts.max())
            dropped = 0 if capacity is None else int((counts - capacity).clamp_min(0).sum())
            row[f"{kind}_dropped_last_query"] = dropped
    return row


class RolloutRecorder:
    """Record rollout frames into host memory asynchronously without GPU-CPU stalls."""

    def __init__(
        self,
        max_frames: int,
        cloth_shape: tuple[int, ...],
        body_shape: tuple[int, ...],
        inv_perm: torch.Tensor | None = None,
        skin: tuple[torch.Tensor, torch.Tensor] | None = None,
        *,
        pin_memory: bool | None = None,
    ) -> None:
        self.inv_perm = inv_perm
        self.skin = skin
        self._is_cuda = False
        save_shape = (len(skin[0]), 3) if skin is not None else cloth_shape
        if pin_memory is None:
            use_pin = bool(
                (inv_perm is not None and inv_perm.is_cuda)
                or (skin is not None and skin[0].is_cuda)
            )
        else:
            use_pin = bool(pin_memory)
        self.positions = torch.empty((max_frames, *save_shape), dtype=torch.float32, pin_memory=use_pin)
        self.bodies = torch.empty((max_frames, *body_shape), dtype=torch.float32, pin_memory=use_pin)
        self.saved_steps: list[int] = []

    def record(self, frame: int, cloth: torch.Tensor, body: torch.Tensor) -> None:
        idx = len(self.saved_steps)
        if cloth.is_cuda or body.is_cuda:
            self._is_cuda = True
        if self.skin is not None:
            skin_tets, skin_weights = self.skin
            ordered = (cloth[skin_tets] * skin_weights[..., None]).sum(1)
        elif self.inv_perm is not None:
            ordered = cloth[self.inv_perm]
        else:
            ordered = cloth
        self.positions[idx].copy_(ordered, non_blocking=self._is_cuda)
        self.bodies[idx].copy_(body, non_blocking=self._is_cuda)
        self.saved_steps.append(frame)

    def save(
        self,
        out: Path,
        *,
        faces: torch.Tensor,
        body_faces: torch.Tensor,
        components: np.ndarray,
        face_components: np.ndarray | None = None,
        dt: float,
        save_stride: int,
        result: dict[str, Any],
    ) -> None:
        if self._is_cuda:
            torch.cuda.synchronize()
        count = len(self.saved_steps)
        payload: dict[str, Any] = {
            "positions": self.positions[:count].numpy(),
            "body_positions": self.bodies[:count].numpy(),
            "faces": faces.cpu().numpy(),
            "body_faces": body_faces.cpu().numpy(),
            "component_id": components,
            "saved_steps": np.array(self.saved_steps),
            "times": np.array(self.saved_steps) * dt,
            "dt": dt * save_stride,
            "metadata_json": json.dumps(result),
        }
        if face_components is not None:
            payload["face_component_id"] = face_components
        np.savez(str(out / "rollout.npz"), **payload)
        (out / "result.json").write_text(json.dumps(result, indent=2))


def build_rollout_solver_config(
    ckpt_cfg: NPCOv2Config,
    *,
    device: torch.device,
    cuda_graph_enabled: bool = True,
    amg_refresh_interval: int | None = None,
    amg_frame_refresh: int | None = None,
) -> NPCOv2Config:
    """Resolve rollout ``NPCOv2Config`` from checkpoint config without silent algorithm overrides.

    The checkpoint's trained refresh cadence (``amg_refresh_interval``, ``amg_frame_refresh``)
    is preserved verbatim unless explicitly overridden by the caller.
    """
    eff_refresh = ckpt_cfg.amg_refresh_interval if amg_refresh_interval is None else int(amg_refresh_interval)
    eff_frame_refresh = ckpt_cfg.amg_frame_refresh if amg_frame_refresh is None else int(amg_frame_refresh)
    if eff_refresh < 1:
        raise ValueError(f"amg_refresh_interval must be >= 1, got {eff_refresh}")
    if eff_frame_refresh < 1:
        raise ValueError(f"amg_frame_refresh must be >= 1, got {eff_frame_refresh}")
    return replace(
        ckpt_cfg,
        amg_refresh_interval=eff_refresh,
        amg_frame_refresh=eff_frame_refresh,
        use_core_cuda_graph=(device.type == "cuda" and cuda_graph_enabled and eff_refresh > 1),
        use_fused_kernels=(device.type == "cuda" and ckpt_cfg.use_fused_kernels),
    )


def run_rollout(
    config_path: Path,
    checkpoint_path: Path,
    output_dir: Path,
    *,
    profile_trace: str | Path | None = None,
    device: torch.device | str | None = None,
    amg_refresh_interval: int | None = None,
    amg_frame_refresh: int | None = None,
) -> None:
    """Execute a full NPCO v2 physics rollout via ``UnifiedSolver`` + ``SceneOracle``."""
    path = config_path.resolve()
    checkpoint_path = checkpoint_path.resolve()
    dev = resolve_device() if device is None else torch.device(device)
    plan, config, scene = load_plan_and_scene(path, dev)

    net, ckpt_cfg, _ = load_npco_v2_checkpoint(
        checkpoint_path,
        device=dev,
        use_ema="auto",
        eval_mode=True,
    )
    solver_cfg = build_rollout_solver_config(
        ckpt_cfg,
        device=dev,
        cuda_graph_enabled=config.solver.cuda_graph,
        amg_refresh_interval=amg_refresh_interval,
        amg_frame_refresh=amg_frame_refresh,
    )
    unified_solver = UnifiedSolver(net, solver_cfg)

    orig_faces = scene.faces
    orig_components = scene.components
    perm, inv_perm = reorder_scene(scene)
    if plan.get("exclude_hand_contact"):
        if scene.body_faces_without_hands is None:
            raise ValueError("exclude_hand_contact requires body_triangles_without_hands in body.npz")
        collision_faces = scene.body_faces_without_hands
    else:
        collision_faces = scene.body_faces

    skin: tuple[torch.Tensor, torch.Tensor] | None = None
    face_components: np.ndarray | None = None
    if scene.tets is not None:
        tet_material = TetMaterial(**(plan.get("material") or {}))
        model = TetModelBuilder(
            scene.rest,
            scene.tets,
            pinned=scene.pin_mask,
            tet_density=scene.tet_density,
            tet_stiffness_scale=scene.tet_stiffness_scale,
        ).build(tet_material, config.physics, filter_rings=config.solver.filter_rings)
        if scene.skin_tets is not None:
            assert scene.skin_weights is not None and scene.skin_faces is not None
            skin = (scene.skin_tets, scene.skin_weights)
            orig_faces = scene.skin_faces
            orig_components = np.zeros(len(scene.skin_tets), dtype=np.int64)
        else:
            orig_faces = perm[model.faces] if perm is not None else model.faces
            if scene.tet_components is not None and model.face_tet_ids is not None:
                face_components = scene.tet_components[model.face_tet_ids.cpu().numpy()]
    else:
        model = ModelBuilder(
            scene.rest,
            scene.faces,
            pinned=scene.pin_mask,
            stitches=(scene.stitch_indices, scene.stitch_ratios),
        ).build(config.material, config.physics, filter_rings=config.solver.filter_rings)

    base_energy = Energy(model, config.solver)
    energy: Any = TetEnergy(base_energy) if scene.tets is not None else base_energy
    energy = with_scene_constraints(energy, scene, plan)
    has_attachments = isinstance(energy, StitchEnergy) and energy.attachment_ids.numel() > 0

    previous_body = scene.body_at(0)
    joint_body_cfg = JointBodyConfig(**plan["body_motion"]) if "body_motion" in plan else None
    oracle = SceneOracle(
        model,
        collision_faces,
        solver_config=config.solver,
        energy=energy,
        prescribe_pins=scene.prescribe_before_step,
        joint_body_config=joint_body_cfg,
        initial_body=previous_body if joint_body_cfg is not None else None,
        attachment_targets_fn=scene.targets if has_attachments else None,
    )

    out = output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "plan.yaml").write_text(path.read_text())

    started = time.monotonic()
    positions = scene.positions.clone()
    velocity = scene.velocity.clone()
    frame = 0
    dt = config.physics.dt
    save_stride = int(plan["save_stride"])
    check_stride = int(plan["check_stride"])
    steps = int(plan.get("steps", int(np.floor(float(scene.times[-1] - scene.times[0]) / dt + 1e-7))))
    max_frames = 1 + (steps + save_stride - 1) // save_stride

    recorder = RolloutRecorder(
        max_frames,
        tuple(positions.shape),
        tuple(previous_body.shape),
        inv_perm=inv_perm,
        skin=skin,
        pin_memory=(dev.type == "cuda"),
    )
    recorder.record(frame, positions, previous_body)

    opt = OptimizerState.zeros(oracle.num_nodes, net.latent_dim, dev)
    budget = SolverBudget(K=int(config.solver.iterations))

    failure: str | None = None
    status = "complete"
    try:
        with _prof.trace_context(profile_trace) as prof_handle:
            for next_frame in range(1, steps + 1):
                t = next_frame * dt
                body_target = scene.body_at(t)
                raw_pins = scene.pins_at(t) if oracle.has_pins else None
                pins = raw_pins.to(dev) if raw_pins is not None else None
                att = scene.targets(body_target) if has_attachments and joint_body_cfg is None else None
                measure_step = (next_frame % check_stride == 0) or (next_frame == steps)

                _rs_cm = _prof.nvtx_range("infer.rollout_step") if _prof.ENABLED else None
                if _rs_cm is not None:
                    _rs_cm.__enter__()
                try:
                    with torch.no_grad():
                        next_positions, next_velocity, terms, res = oracle.step_frame(
                            unified_solver,
                            opt,
                            positions,
                            velocity,
                            body_curr=previous_body,
                            body_next=body_target,
                            pin_targets=pins,
                            attachment_targets=att,
                            budget=budget,
                            compute_energy=measure_step,
                            record_trace=False,
                        )
                finally:
                    if _rs_cm is not None:
                        _rs_cm.__exit__(None, None, None)

                if res.telemetry.exploded or (not bool(torch.isfinite(next_positions).all())):
                    raise RuntimeError(
                        f"Solver exploded at frame {next_frame}/{steps} "
                        f"(iters_run={res.telemetry.iters_run}, "
                        f"positions_finite={bool(torch.isfinite(next_positions).all())})"
                    )

                positions = next_positions
                velocity = next_velocity
                frame = next_frame
                previous_body = body_target
                actual_body = oracle.body_positions if oracle.joint is not None else body_target
                assert actual_body is not None

                if frame % save_stride == 0 or frame == steps:
                    recorder.record(frame, positions, actual_body)
                if measure_step:
                    row = compute_metrics(frame, positions, oracle, actual_body, terms, dt, time.monotonic() - started)
                    line = json.dumps(row)
                    with (out / "metrics.jsonl").open("a") as handle:
                        handle.write(line + "\n")
                    print(line, flush=True)
                prof_handle.step()
    except (Exception, KeyboardInterrupt) as error:
        failure = f"{type(error).__name__}: {error}"
        status = "failed"
        raise
    finally:
        if recorder.saved_steps[-1] != frame:
            actual_body = oracle.body_positions if oracle.joint is not None else scene.body_at(frame * dt)
            assert actual_body is not None
            recorder.record(frame, positions, actual_body)
        result = {
            "case": path.stem,
            "weights": str(checkpoint_path),
            "steps": frame,
            "total_steps": steps,
            "status": status,
            "failure": failure,
            "seconds": round(time.monotonic() - started, 3),
        }
        recorder.save(
            out,
            faces=orig_faces,
            body_faces=scene.body_faces,
            components=orig_components,
            face_components=face_components,
            dt=dt,
            save_stride=save_stride,
            result=result,
        )


__all__ = [
    "RolloutRecorder",
    "build_rollout_solver_config",
    "compute_metrics",
    "hold_final_pose",
    "load_plan_and_scene",
    "reorder_scene",
    "run_rollout",
    "with_scene_constraints",
]
