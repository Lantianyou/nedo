"""Scene inference rollout engine, Morton reordering, and asynchronous frame recording."""
from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import yaml

from . import profile as _prof
from .checkpoint import load_checkpoint, load_optimizer
from .collision.joint import JointBodyConfig
from .collision.topology import morton_mesh_permutation
from .config import TetMaterial, load_config, resolve_device
from .energy import StitchEnergy
from .model import ModelBuilder, TetModelBuilder
from .scene import Scene
from .solver.joint_body import JointBody
from .solver.solver import Solver
from .state import Control, State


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


def with_scene_constraints(energy, scene: Scene, plan: dict):
    attachment_stiffness = plan.get("attachment_stiffness", 0.0)
    ids = scene.attachment_ids if attachment_stiffness else scene.attachment_ids[:0]
    if not (scene.stitch_indices.numel() or ids.numel()):
        return energy
    stiffness = plan["stitch_stiffness"] if scene.stitch_indices.numel() else 0.0
    return StitchEnergy(
        energy, scene.stitch_indices, scene.stitch_ratios, stiffness, ids, attachment_stiffness,
    )


def hold_final_pose(scene: Scene, seconds: float) -> None:
    if scene.bodies is None:
        raise ValueError("hold_seconds is only supported for recorded body trajectories")
    scene.bodies = torch.cat((scene.bodies, scene.bodies[-1:]))
    scene.times = np.append(scene.times, scene.times[-1] + seconds)


def load_plan_and_scene(path: Path, device: torch.device):
    plan = yaml.safe_load(path.read_text()) or {}
    config = load_config(path.parent / plan["base_config"])
    config = replace(
        config,
        physics=replace(config.physics, **(plan.get("physics") or {})),
        solver=replace(config.solver, **(plan.get("solver") or {})),
    )
    if "scene" in plan:
        from .scenes import generated_scene

        scene = generated_scene(plan, path.parent, config.physics.dt, device)
    else:
        scene = Scene.from_dir((path.parent / plan["sequence"]).resolve(), device)
    if scene.tets is None:
        config = replace(config, material=replace(config.material, **(plan.get("material") or {})))
    if plan.get("hold_seconds", 0.0):
        hold_final_pose(scene, plan["hold_seconds"])
    return plan, config, scene


@torch.no_grad()
def compute_metrics(state, model, solver, joint_body, body, terms, dt: float, elapsed: float) -> dict:
    ratio = model.edge_ratios(state.positions)
    row = {
        "step": state.frame,
        "time": state.frame * dt,
        "seconds": elapsed,
        "edge_p99": float(torch.quantile(ratio, 0.99)),
        "edge_max": float(ratio.max()),
        "bad_edge_fraction": float((ratio > 4).float().mean()),
        "energy": terms,
    }
    if solver.body_query is not None:
        contact = solver.body_query.query(state.positions, body)
        gap = ((state.positions[:, None] - contact.collision_points) * contact.collision_normals).sum(-1)
        row["body_max_depth_mm"] = float((-gap).clamp_min(0).max() * 1000)
    if joint_body is not None:
        row.update(joint_body.metrics)
    detector = joint_body.joint.detector if joint_body is not None else solver.detector
    for kind, capacity in [("vt", detector.config.vt_buffer_size), ("ee", detector.config.ee_buffer_size)]:
        if kind in detector.buffers:
            counts = detector.buffers[kind][1]
            row[f"{kind}_max_candidates"] = int(counts.max())
            dropped = 0 if capacity is None else int((counts - capacity).clamp_min(0).sum())
            row[f"{kind}_dropped_last_query"] = dropped
    return row


class RolloutRecorder:
    """Record rollout frames into pinned host memory asynchronously without GPU-CPU stalls."""

    def __init__(self, max_frames: int, cloth_shape, body_shape, inv_perm=None, skin=None):
        self.inv_perm = inv_perm
        self.skin = skin
        save_shape = (len(skin[0]), 3) if skin is not None else cloth_shape
        self.positions = torch.empty((max_frames, *save_shape), dtype=torch.float32, pin_memory=True)
        self.bodies = torch.empty((max_frames, *body_shape), dtype=torch.float32, pin_memory=True)
        self.saved_steps: list[int] = []

    def record(self, frame: int, cloth: torch.Tensor, body: torch.Tensor) -> None:
        idx = len(self.saved_steps)
        if self.skin is not None:
            skin_tets, skin_weights = self.skin
            ordered = (cloth[skin_tets] * skin_weights[..., None]).sum(1)
        elif self.inv_perm is not None:
            ordered = cloth[self.inv_perm]
        else:
            ordered = cloth
        self.positions[idx].copy_(ordered, non_blocking=True)
        self.bodies[idx].copy_(body, non_blocking=True)
        self.saved_steps.append(frame)

    def save(
        self, out: Path, *, faces, body_faces, components, face_components=None, dt: float, save_stride: int, result,
    ) -> None:
        torch.cuda.synchronize()
        count = len(self.saved_steps)
        payload = {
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
        np.savez(str(out / "rollout.npz"), **payload)  # ty: ignore[invalid-argument-type]
        (out / "result.json").write_text(json.dumps(result, indent=2))


def run_rollout(
    config_path: Path,
    checkpoint_path: Path,
    output_dir: Path,
    *,
    profile_trace: str | Path | None = None,
) -> None:
    """Execute a full physics rollout from a scene YAML config and model checkpoint."""
    path = config_path.resolve()
    checkpoint_path = checkpoint_path.resolve()
    device = resolve_device()
    plan, config, scene = load_plan_and_scene(path, device)
    raw_ckpt = load_checkpoint(checkpoint_path)
    if raw_ckpt.get("architecture") == "npco_v2":
        from .vnext.checkpoint import load_npco_v2_checkpoint
        from .vnext.inference_adapter import NPCOv2OptimizerAdapter

        vnext_model, vnext_cfg, _ = load_npco_v2_checkpoint(
            checkpoint_path, device=device, use_ema=True, eval_mode=True
        )
        network = NPCOv2OptimizerAdapter(vnext_model, vnext_cfg).eval()
    else:
        network = load_optimizer(checkpoint_path, device=device, eval_mode=True)

    orig_faces = scene.faces
    orig_components = scene.components
    perm, inv_perm = reorder_scene(scene)
    if plan.get("exclude_hand_contact"):
        if scene.body_faces_without_hands is None:
            raise ValueError("exclude_hand_contact requires body_triangles_without_hands in body.npz")
        collision_faces = scene.body_faces_without_hands
    else:
        collision_faces = scene.body_faces

    skin = None
    face_components = None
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
    solver = Solver(
        model,
        network,
        collision_faces,
        config=config.solver,
        prescribe_pins=scene.prescribe_before_step,
    )
    solver.energy = with_scene_constraints(solver.energy, scene, plan)

    has_attachments = isinstance(solver.energy, StitchEnergy) and solver.energy.attachment_ids.numel() > 0
    previous_body = scene.body_at(0)
    joint_body = None
    if "body_motion" in plan:
        joint_body = JointBody(
            solver,
            previous_body,
            collision_faces,
            JointBodyConfig(**plan["body_motion"]),
            scene.targets if has_attachments else None,
        )

    out = output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "plan.yaml").write_text(path.read_text())

    started = time.monotonic()
    state = State(scene.positions.clone(), scene.velocity.clone())
    dt = config.physics.dt
    save_stride = plan["save_stride"]
    check_stride = plan["check_stride"]
    steps = plan.get("steps", int(np.floor(float(scene.times[-1] - scene.times[0]) / dt + 1e-7)))
    max_frames = 1 + (steps + save_stride - 1) // save_stride
    recorder = RolloutRecorder(
        max_frames, state.positions.shape, previous_body.shape, inv_perm=inv_perm, skin=skin,
    )
    recorder.record(state.frame, state.positions, previous_body)

    failure: str | None = None
    status = "complete"
    can_batch = joint_body is None and solver.config.cuda_graph
    strides = (save_stride, check_stride) if can_batch else (1,)
    try:
        with _prof.trace_context(profile_trace) as prof_handle:
            while state.frame < steps:
                start = state.frame
                step = min(min((start // stride + 1) * stride for stride in strides), steps)
                controls = []
                body = previous_body
                for frame in range(start + 1, step + 1):
                    t = frame * dt
                    body = scene.body_at(t)
                    raw_pins = scene.pins_at(t) if solver.has_pins else None
                    pins = raw_pins.to(device) if raw_pins is not None else None
                    att = scene.targets(body) if has_attachments and joint_body is None else None
                    controls.append(Control(previous_body, body, pins, att))
                    previous_body = body

                measure_step = step % check_stride == 0 or step == steps
                _rb_cm = _prof.nvtx_range("infer.rollout_batch") if _prof.ENABLED else None
                if _rb_cm is not None:
                    _rb_cm.__enter__()
                try:
                    with torch.no_grad():
                        if joint_body is None:
                            terms = solver.step_many(state, controls, compute_last_energy=measure_step)
                        else:
                            terms = joint_body.step(state, controls[0], compute_energy=measure_step)
                            body = joint_body.positions
                finally:
                    if _rb_cm is not None:
                        _rb_cm.__exit__(None, None, None)

                if step % save_stride == 0 or step == steps:
                    recorder.record(state.frame, state.positions, body)
                if measure_step:
                    row = compute_metrics(state, model, solver, joint_body, body, terms, dt, time.monotonic() - started)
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
        if recorder.saved_steps[-1] != state.frame:
            actual_body = joint_body.positions if joint_body is not None else scene.body_at(state.frame * dt)
            recorder.record(state.frame, state.positions, actual_body)
        result = {
            "case": path.stem,
            "weights": str(checkpoint_path),
            "steps": state.frame,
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
    "compute_metrics",
    "hold_final_pose",
    "load_plan_and_scene",
    "reorder_scene",
    "run_rollout",
    "with_scene_constraints",
]
