"""Immutable fixed-external-sample stream format, fingerprinting, and offline audit.

This module implements the data contract and verification logic for controlled
short-range mechanistic training replay. It is strictly separate from official
closed-loop training and never mutates the external problem stream on resets.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import torch
from research.official_lopt import prepared
from research.official_lopt.protocol import number, parse, sha
from research.official_lopt.training_log import check_job

STREAM_SCHEMA = "official-controlled-stream-v2"
TRAINING_SCHEMA = "official-controlled-training-v2"
PROTOCOL = "controlled-fixed-stream-v2"
TRAINING_MODE = "controlled_replay_mechanistic"
SAMPLING_MODE = "fixed-stream-v2"
STREAM_SOURCES = ("donor", "cold")
RESET_REASONS = ("invalid_proposal", "nonfinite_gradient", "bad_edges")

_HEX64 = re.compile(r"[a-f0-9]{64}")


def _is_hex64(value: Any) -> bool:
    return isinstance(value, str) and _HEX64.fullmatch(value) is not None


def _canonical_json(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def hash_tensors(*tensors: torch.Tensor | None) -> str:
    """Canonical SHA-256 over tensor dtypes, shapes, and raw contiguous CPU bytes."""
    h = hashlib.sha256()
    for t in tensors:
        if t is None:
            h.update(b"None\0")
            continue
        cpu = t.detach().cpu().contiguous()
        if cpu.is_floating_point() and not torch.isfinite(cpu).all():
            raise ValueError("nonfinite tensor in controlled stream digest")
        arr = cpu.numpy()
        h.update(f"{arr.dtype.str}:{arr.shape}\0".encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def _update_tensor(h: Any, name: str, tensor: torch.Tensor | None) -> None:
    if tensor is None:
        h.update(f"{name}:None\0".encode())
        return
    cpu = tensor.detach().cpu().contiguous()
    if cpu.is_floating_point() and not torch.isfinite(cpu).all():
        raise ValueError(f"nonfinite tensor {name!r} in controlled stream")
    arr = cpu.numpy()
    h.update(f"{name}:{arr.dtype.str}:{arr.shape}\0".encode())
    h.update(arr.tobytes())


def _material_dict(material: Any) -> dict[str, Any]:
    if is_dataclass(material) and not isinstance(material, type):
        return asdict(material)
    if isinstance(material, dict):
        return dict(material)
    raise TypeError(f"unsupported material object: {type(material).__name__}")


def episode_digest(
    *,
    garment: str,
    rest: torch.Tensor,
    faces: torch.Tensor,
    initial_positions: torch.Tensor,
    body_frames: torch.Tensor,
    body_faces: torch.Tensor,
    pin_mask: torch.Tensor,
    pin_frames: torch.Tensor | None,
    dt: float,
    material: Any,
    cloth_contact: bool,
    iterations: int,
) -> str:
    """Hash all immutable external episode inputs (sequence, material, contact, budget)."""
    h = hashlib.sha256()
    h.update(b"nedo/controlled/episode/v1\0")
    for name, tensor in (
        ("rest", rest),
        ("faces", faces),
        ("initial_positions", initial_positions),
        ("body_frames", body_frames),
        ("body_faces", body_faces),
        ("pin_mask", pin_mask),
        ("pin_frames", pin_frames),
    ):
        _update_tensor(h, name, tensor)
    h.update(
        _canonical_json(
            {
                "garment": garment,
                "dt": float(dt),
                "material": _material_dict(material),
                "cloth_contact": bool(cloth_contact),
                "iterations": int(iterations),
            }
        )
    )
    return h.hexdigest()


def frame_digest(
    *,
    episode_sha256: str,
    frame: int,
    positions: torch.Tensor,
    velocity: torch.Tensor,
    previous_velocity: torch.Tensor | None,
    inertial: torch.Tensor,
    physics: dict[str, Any],
) -> str:
    """Hash the frozen per-frame base state tensors."""
    h = hashlib.sha256()
    h.update(b"nedo/controlled/frame/v2\0")
    h.update(_canonical_json({"episode_sha256": episode_sha256, "frame": int(frame)}))
    for name, tensor in (
        ("positions", positions),
        ("velocity", velocity),
        ("previous_velocity", previous_velocity),
        ("inertial", inertial),
        ("vertex_mass", physics["mass"]),
        ("reference", physics["cloth"]["reference"]),
    ):
        _update_tensor(h, name, tensor)
    for label, tensors in (("body", physics["body"]), ("cloth", physics["cloth"]["contacts"])):
        for key in sorted(tensors):
            _update_tensor(h, f"{label}.{key}", tensors[key])
    return h.hexdigest()


def problem_digest(
    *,
    episode_sha256: str,
    frame_sha256: str,
    frame: int,
    iteration: int,
    candidate: torch.Tensor,
    last_gradient: torch.Tensor,
    last_update: torch.Tensor,
    log_scale: torch.Tensor,
) -> str:
    """Hash a complete single-step external optimization problem instance."""
    h = hashlib.sha256()
    h.update(b"nedo/controlled/problem/v1\0")
    h.update(
        _canonical_json(
            {
                "episode_sha256": episode_sha256,
                "frame_sha256": frame_sha256,
                "frame": int(frame),
                "iteration": int(iteration),
            }
        )
    )
    for name, tensor in (
        ("candidate", candidate),
        ("last_gradient", last_gradient),
        ("last_update", last_update),
        ("log_scale", log_scale),
    ):
        _update_tensor(h, name, tensor)
    return h.hexdigest()


def sequence_exposure_digest(
    selected: list[int],
    episode_sha256s: list[str],
    frames: list[int],
    iterations: list[int],
) -> str:
    """Hash ordered (slot, frame, iteration, episode_sha256) matching Exposure semantics."""
    h = hashlib.sha256()
    h.update(b"nedo/controlled/seq-exposure/v1\0")
    for slot, ep_sha, frame, iteration in zip(selected, episode_sha256s, frames, iterations, strict=True):
        h.update(f"{slot}/{frame}/{iteration}/{ep_sha}\0".encode())
    return h.hexdigest()


def step_exposure_digest(
    selected: list[int],
    problem_sha256s: list[str],
    *,
    contact_scale: float,
    body_stiffness: float,
    cloth_stiffness: float,
) -> str:
    """Hash the complete ordered step batch including all problem states and stiffnesses."""
    h = hashlib.sha256()
    h.update(b"nedo/controlled/step-exposure/v1\0")
    h.update(
        _canonical_json(
            {
                "selected": list(selected),
                "problem_sha256s": list(problem_sha256s),
                "contact_scale": float(contact_scale),
                "body_stiffness": float(body_stiffness),
                "cloth_stiffness": float(cloth_stiffness),
            }
        )
    )
    return h.hexdigest()


def step_digests_hash(exposures: list[str]) -> str:
    """Hash an ordered list of per-step exposure SHA-256 digests."""
    return hashlib.sha256(_canonical_json(list(exposures))).hexdigest()


def live_episode_fingerprints(
    before: dict[int, tuple[Any, int, int]],
    *,
    contact_scale: float,
    body_stiffness: float,
    cloth_stiffness: float,
    episode_cache: dict[int, tuple[Any, str]] | None = None,
) -> dict[str, Any]:
    """Re-hash live Episode objects directly before iterate_and_backward."""
    selected: list[int] = []
    episode_sha256s: list[str] = []
    frame_sha256s: list[str] = []
    problem_sha256s: list[str] = []
    frames: list[int] = []
    iterations: list[int] = []

    for slot, (episode, frame, iteration) in before.items():
        seq = episode.sequence
        state = episode.state
        if state.frame != frame or state.iteration != iteration:
            raise ValueError(f"slot {slot}: captured (frame, iteration) disagrees with live state")
        if state.candidate is None or state.inertial is None or state.history is None:
            raise ValueError(f"slot {slot}: live episode state is not prepared")

        ep_sha: str | None = None
        if episode_cache is not None:
            cached = episode_cache.get(id(seq))
            if cached is not None and cached[0] is seq:
                ep_sha = cached[1]
        if ep_sha is None:
            ep_sha = episode_digest(
                garment=seq.garment,
                rest=seq.rest,
                faces=seq.faces,
                initial_positions=seq.initial_positions,
                body_frames=seq.body_frames,
                body_faces=seq.body_faces,
                pin_mask=seq.pin_mask,
                pin_frames=seq.pin_frames,
                dt=seq.dt,
                material=episode.solver.model.material,
                cloth_contact=episode.cloth_contact,
                iterations=episode.solver.config.iterations,
            )
            if episode_cache is not None:
                episode_cache[id(seq)] = (seq, ep_sha)

        fr_sha = frame_digest(
            episode_sha256=ep_sha,
            frame=frame,
            positions=state.positions,
            velocity=state.velocity,
            previous_velocity=state.previous_velocity,
            inertial=state.inertial,
            physics=prepared.frame_fields(episode),
        )
        prob_sha = problem_digest(
            episode_sha256=ep_sha,
            frame_sha256=fr_sha,
            frame=frame,
            iteration=iteration,
            candidate=state.candidate,
            last_gradient=state.history.last_gradient,
            last_update=state.history.last_update,
            log_scale=state.history.log_scale,
        )
        selected.append(slot)
        episode_sha256s.append(ep_sha)
        frame_sha256s.append(fr_sha)
        problem_sha256s.append(prob_sha)
        frames.append(frame)
        iterations.append(iteration)

    return {
        "selected": selected,
        "episode_sha256s": episode_sha256s,
        "frame_sha256s": frame_sha256s,
        "problem_sha256s": problem_sha256s,
        "sequence_exposure_sha256": sequence_exposure_digest(selected, episode_sha256s, frames, iterations),
        "exposure_sha256": step_exposure_digest(
            selected,
            problem_sha256s,
            contact_scale=contact_scale,
            body_stiffness=body_stiffness,
            cloth_stiffness=cloth_stiffness,
        ),
    }


def resolve_stream_manifest(path: Path) -> Path:
    """Accept either a stream directory or an explicit stream_manifest.json path."""
    if path.is_dir():
        return path / "stream_manifest.json"
    return path


def validate_stream_manifest(
    manifest: dict[str, Any],
    *,
    manifest_dir: Path | None = None,
    verify_stream_bytes: bool = False,
) -> dict[str, Any]:
    """Validate structural invariants and step digests of a frozen stream manifest."""
    if manifest.get("schema") != STREAM_SCHEMA:
        raise ValueError(f"unexpected stream manifest schema: {manifest.get('schema')!r}")
    if manifest.get("closed_loop") is not False or manifest.get("official_closed_loop_equivalent") is not False:
        raise ValueError("controlled stream must be explicitly marked non-closed-loop")
    if manifest.get("source") not in STREAM_SOURCES:
        raise ValueError(f"unknown stream source: {manifest.get('source')!r}")
    steps = manifest["steps"]
    pool_size = manifest["pool_size"]
    batch_size = manifest["batch_size"]
    if (
        type(steps) is not int
        or steps < 1
        or type(pool_size) is not int
        or type(batch_size) is not int
        or not 0 < batch_size <= pool_size
    ):
        raise ValueError("invalid stream dimensions")
    if not _is_hex64(manifest.get("stream_sha256")) or not _is_hex64(manifest.get("step_digests_sha256")):
        raise ValueError("invalid stream digest fields")
    prov = manifest["provenance"]
    for field in ("source_sha256", "train_yaml_sha256", "data_sha256", "recorder_sha256", "stream_code_sha256"):
        if not _is_hex64(prov.get(field)):
            raise ValueError(f"invalid stream provenance field: {field}")
    if manifest["source"] == "donor":
        if not _is_hex64(prov.get("donor_weights_sha256")):
            raise ValueError("donor stream missing donor_weights_sha256")
    elif prov.get("donor_weights_sha256") is not None:
        raise ValueError("cold stream must not declare donor_weights_sha256")

    index = manifest["steps_index"]
    if not isinstance(index, list) or len(index) != steps:
        raise ValueError("stream steps_index length disagrees with steps")

    exposures: list[str] = []
    for expected_step, entry in enumerate(index, 1):
        if entry["step"] != expected_step:
            raise ValueError(f"stream step discontinuity at {expected_step}")
        selected = entry["selected"]
        if (
            not isinstance(selected, list)
            or len(selected) != batch_size
            or len(set(selected)) != batch_size
            or any(type(s) is not int or not 0 <= s < pool_size for s in selected)
        ):
            raise ValueError(f"stream step {expected_step}: invalid slot selection")
        prob_shas = entry["problem_sha256s"]
        if not isinstance(prob_shas, list) or len(prob_shas) != batch_size or not all(_is_hex64(x) for x in prob_shas):
            raise ValueError(f"stream step {expected_step}: invalid problem digests")
        if not _is_hex64(entry.get("sequence_exposure_sha256")) or not _is_hex64(entry.get("exposure_sha256")):
            raise ValueError(f"stream step {expected_step}: invalid exposure digests")
        for key in ("contact_scale", "body_stiffness", "cloth_stiffness"):
            if not number(entry.get(key)) or entry[key] < 0:
                raise ValueError(f"stream step {expected_step}: invalid {key}")
        recomputed = step_exposure_digest(
            selected,
            prob_shas,
            contact_scale=entry["contact_scale"],
            body_stiffness=entry["body_stiffness"],
            cloth_stiffness=entry["cloth_stiffness"],
        )
        if recomputed != entry["exposure_sha256"]:
            raise ValueError(f"stream step {expected_step}: exposure_sha256 does not match problem digests")
        exposures.append(entry["exposure_sha256"])

    if step_digests_hash(exposures) != manifest["step_digests_sha256"]:
        raise ValueError("stream step_digests_sha256 mismatch")

    if verify_stream_bytes:
        if manifest_dir is None:
            raise ValueError("manifest_dir required to verify stream bytes")
        stream_path = manifest_dir / manifest["stream_file"]
        if not stream_path.is_file():
            raise ValueError(f"missing stream payload file: {stream_path}")
        if sha(stream_path) != manifest["stream_sha256"]:
            raise ValueError("stream payload bytes changed")

    return manifest


def verify_stream_payload(payload: dict[str, Any], manifest: dict[str, Any]) -> None:
    """Recompute every episode, frame, problem, and step digest from tensors in stream.pt."""
    if payload.get("schema") != STREAM_SCHEMA:
        raise ValueError("unexpected stream payload schema")
    for key in (
        "source",
        "seed",
        "curriculum",
        "steps",
        "schedule_steps",
        "pool_size",
        "batch_size",
        "provenance",
    ):
        if payload.get(key) != manifest.get(key):
            raise ValueError(f"stream payload disagrees with manifest on {key}")
    # torch.save retains tuples and integer horizon keys. Both sides must
    # undergo the same strict JSON round trip that writes the manifest.
    if parse(json.dumps(payload["config"], allow_nan=False)) != parse(json.dumps(manifest["config"], allow_nan=False)):
        raise ValueError("stream payload disagrees with manifest on config")
    garments = payload["garments"]
    episodes = payload["episodes"]
    frames = payload["frames"]
    step_items = payload["step_items"]
    if len(step_items) != manifest["steps"]:
        raise ValueError("stream payload step count disagrees with manifest")

    verified_episodes: dict[int, str] = {}
    for ep_id, ep in episodes.items():
        g = garments[ep["garment"]]
        ep_sha = episode_digest(
            garment=ep["garment"],
            rest=g["rest"],
            faces=g["faces"],
            initial_positions=ep["initial_positions"],
            body_frames=ep["body_frames"],
            body_faces=g["body_faces"],
            pin_mask=g["pin_mask"],
            pin_frames=ep["pin_frames"],
            dt=ep["dt"],
            material=ep["material"],
            cloth_contact=ep["cloth_contact"],
            iterations=ep["iterations"],
        )
        if ep_sha != ep["episode_sha256"]:
            raise ValueError(f"episode {ep_id}: digest mismatch in stream payload")
        verified_episodes[ep_id] = ep_sha

    verified_frames: dict[str, str] = {}
    for frame_key, fr in frames.items():
        ep_id = fr["episode_id"]
        fr_sha = frame_digest(
            episode_sha256=verified_episodes[ep_id],
            frame=fr["frame"],
            positions=fr["positions"],
            velocity=fr["velocity"],
            previous_velocity=fr["previous_velocity"],
            inertial=fr["inertial"],
            physics=fr["physics"],
        )
        if fr_sha != fr["frame_sha256"]:
            raise ValueError(f"frame {frame_key}: digest mismatch in stream payload")
        verified_frames[frame_key] = fr_sha

    nonzero_history = 0
    for step_row, manifest_row in zip(step_items, manifest["steps_index"], strict=True):
        step = step_row["step"]
        if step != manifest_row["step"] or step_row["selected"] != manifest_row["selected"]:
            raise ValueError(f"step {step}: selection mismatch between payload and manifest")
        ep_shas: list[str] = []
        fr_list: list[int] = []
        it_list: list[int] = []
        prob_shas: list[str] = []
        for slot, item in zip(step_row["selected"], step_row["items"], strict=True):
            if item["slot"] != slot:
                raise ValueError(f"step {step}: item slot order mismatch")
            if item["last_update"].count_nonzero() and item["last_gradient"].count_nonzero():
                nonzero_history += 1
            ep_id = item["episode_id"]
            ep_sha = verified_episodes[ep_id]
            frame_key = f"{ep_id}:{item['frame']}"
            fr_sha = verified_frames[frame_key]
            prob_sha = problem_digest(
                episode_sha256=ep_sha,
                frame_sha256=fr_sha,
                frame=item["frame"],
                iteration=item["iteration"],
                candidate=item["candidate"],
                last_gradient=item["last_gradient"],
                last_update=item["last_update"],
                log_scale=item["log_scale"],
            )
            if prob_sha != item["problem_sha256"]:
                raise ValueError(f"step {step} slot {slot}: problem digest mismatch in stream payload")
            ep_shas.append(ep_sha)
            fr_list.append(item["frame"])
            it_list.append(item["iteration"])
            prob_shas.append(prob_sha)

        seq_exp = sequence_exposure_digest(step_row["selected"], ep_shas, fr_list, it_list)
        step_exp = step_exposure_digest(
            step_row["selected"],
            prob_shas,
            contact_scale=step_row["contact_scale"],
            body_stiffness=step_row["body_stiffness"],
            cloth_stiffness=step_row["cloth_stiffness"],
        )
        if (
            prob_shas != manifest_row["problem_sha256s"]
            or seq_exp != manifest_row["sequence_exposure_sha256"]
            or step_exp != manifest_row["exposure_sha256"]
            or seq_exp != step_row["sequence_exposure_sha256"]
            or step_exp != step_row["exposure_sha256"]
        ):
            raise ValueError(f"step {step}: payload exposure disagrees with manifest")
    if (
        nonzero_history != manifest["nonzero_history_items"]
        or manifest["total_items"] != len(step_items) * manifest["batch_size"]
    ):
        raise ValueError("inconsistent stream history counts")


class ControlledAccounting:
    """Reconcile step attempts, gradients, parameter updates, windows, and summary."""

    def __init__(self, meta: dict[str, Any]):
        if (
            meta.get("schema") != TRAINING_SCHEMA
            or meta.get("protocol") != PROTOCOL
            or meta.get("training_mode") != TRAINING_MODE
            or meta.get("closed_loop") is not False
            or meta.get("official_closed_loop_equivalent") is not False
            or meta.get("sampling") != SAMPLING_MODE
        ):
            raise ValueError("invalid controlled training metadata header")
        if (
            meta["step"] != 0
            or meta["total_steps"] <= 0
            or meta["total_steps"] > meta["stream_steps_total"]
            or not 0 < meta["batch_size"] <= meta["pool_size"]
            or meta["log_every"] <= 0
        ):
            raise ValueError("invalid controlled training bounds")
        if not _is_hex64(meta.get("stream_manifest_sha256")) or not _is_hex64(meta.get("stream_sha256")):
            raise ValueError("invalid stream references in metadata")
        if not _is_hex64(meta.get("step_digests_sha256")) or not _is_hex64(meta.get("initial_weights_sha256")):
            raise ValueError("invalid digest references in metadata")

        self.meta = meta
        self.step = 0
        self.total: Counter[str] = Counter()
        self.window: Counter[str] = Counter()
        self.energies: list[float] = []
        self.step_means: list[float] = []
        self.window_grad_norms: list[float] = []
        self.window_param_deltas: list[float] = []
        self.total_param_delta_l2: float = 0.0
        self.nonzero_update_steps: int = 0
        self.exposures: list[str] = []
        self.peak: dict[str, Any] | None = None
        self.window_peak: dict[str, Any] | None = None

    def add(self, event: dict[str, Any]) -> None:
        step = event["step"]
        slots = event["selected"]
        values = event["proposal_energy"]
        finite = event["finite_gradient"]
        reasons = event["reset"]
        stepped = event["optimizer_stepped"]
        grad_norm = event["grad_norm"]
        param_delta = event["param_delta_l2"]
        prob_shas = event["problem_sha256s"]

        if (
            step != self.step + 1
            or step > self.meta["total_steps"]
            or type(finite) is not bool
            or type(stepped) is not bool
            or event.get("stream_mutated") is not False
            or len(slots) != self.meta["batch_size"]
            or len(values) != self.meta["batch_size"]
            or len(prob_shas) != self.meta["batch_size"]
            or len(set(slots)) != len(slots)
            or any(type(i) is not int or not 0 <= i < self.meta["pool_size"] for i in slots)
            or not reasons.keys() <= {str(i) for i in slots}
            or any(r not in RESET_REASONS for r in reasons.values())
            or not _is_hex64(event.get("exposure_sha256"))
            or not _is_hex64(event.get("sequence_exposure_sha256"))
            or not all(_is_hex64(p) for p in prob_shas)
        ):
            raise ValueError(f"step {step}: invalid controlled attempt or discontinuity")

        accepted: list[float] = []
        proposal: dict[int, float] = {}
        for slot, value in zip(slots, values, strict=True):
            reason = reasons.get(str(slot))
            if value is None:
                if reason != "invalid_proposal":
                    raise ValueError(f"step {step}: missing proposal without invalid_proposal reason")
                continue
            if not number(value):
                raise ValueError(f"step {step}: nonfinite energy escaped proposal validation")
            proposal[slot] = float(value)
            if finite:
                if reason not in (None, "bad_edges"):
                    raise ValueError(f"step {step}: inconsistent accepted slot reason {reason!r}")
                accepted.append(float(value))
            elif reason != "nonfinite_gradient":
                raise ValueError(f"step {step}: nonfinite gradient without nonfinite_gradient marker")

        if stepped != bool(accepted):
            raise ValueError(f"step {step}: optimizer_stepped disagrees with accepted finite batch")
        if stepped:
            if not number(grad_norm) or grad_norm < 0 or not number(param_delta) or param_delta < 0:
                raise ValueError(f"step {step}: invalid grad_norm or param_delta_l2 on stepped batch")
            self.window_grad_norms.append(float(grad_norm))
            self.window_param_deltas.append(float(param_delta))
            self.total_param_delta_l2 += float(param_delta)
            if param_delta > 0.0:
                self.nonzero_update_steps += 1
        else:
            if grad_norm is not None and (not number(grad_norm) or grad_norm < 0):
                raise ValueError(f"step {step}: invalid grad_norm on skipped batch")
            if param_delta != 0.0:
                raise ValueError(f"step {step}: nonzero param_delta_l2 on skipped batch")

        if proposal:
            peak = event["peak"]
            if not peak or proposal.get(peak[0]) != max(proposal.values()):
                raise ValueError(f"step {step}: incorrect peak slot")
            value = proposal[peak[0]]
            if self.window_peak is None or value > self.window_peak["energy"]:
                measurement = event["peak_update"]
                rms = measurement["rms"]
                if (
                    measurement["free_vertices"] < 0
                    or (measurement["free_vertices"] == 0) != (rms is None)
                    or (rms is not None and not (math.isfinite(rms) and rms >= 0))
                    or len(measurement["scale_xyz"]) != 3
                    or not all(math.isfinite(s) and s > 0 for s in measurement["scale_xyz"])
                ):
                    raise ValueError(f"step {step}: invalid peak update")
                self.window_peak = {"energy": value, "step": step, "context": peak, "update": measurement}
                if self.peak is None or value > self.peak["energy"]:
                    self.peak = self.window_peak
        elif event["peak"] is not None:
            raise ValueError(f"step {step}: unexpected peak without valid proposals")

        if [ctx[0] for ctx in event["anomalies"]] != [int(i) for i in reasons]:
            raise ValueError(f"step {step}: anomaly context disagrees with reset markers")

        if accepted:
            self.step_means.append(math.fsum(accepted) / len(accepted))
            self.energies.extend(accepted)
        self.exposures.append(event["exposure_sha256"])
        self.window.update(reasons.values())
        self.window.update(
            attempts=1,
            selected=len(slots),
            accepted=len(accepted),
            updates=int(stepped),
            nonfinite_steps=int(not finite),
        )
        self.step = step

    def close_window(self) -> dict[str, Any]:
        w = self.window
        if not w["attempts"]:
            raise ValueError("empty controlled training window")
        self.total.update(w)
        ordered = sorted(self.energies)
        total_resets = sum(self.total[r] for r in RESET_REASONS)
        row = {
            "step": self.step,
            "first_step": self.step - w["attempts"] + 1,
            "selected": w["selected"],
            "accepted": w["accepted"],
            "optimizer_steps": w["updates"],
            "skipped_steps": w["attempts"] - w["updates"],
            "nonfinite_steps": w["nonfinite_steps"],
            "resets": total_resets,
            "window_resets": {r: w[r] for r in RESET_REASONS},
            "loss_mean": math.fsum(self.step_means) / len(self.step_means) if self.step_means else None,
            "energy_per_selected_on_updates": (
                math.fsum(ordered) / (w["updates"] * self.meta["batch_size"]) if w["updates"] else None
            ),
            "accepted_energy": {
                f"p{p}": ordered[math.ceil(len(ordered) * p / 100) - 1] if ordered else None for p in (50, 95, 99, 100)
            },
            "mean_grad_norm": (
                math.fsum(self.window_grad_norms) / len(self.window_grad_norms) if self.window_grad_norms else None
            ),
            "mean_param_delta_l2": (
                math.fsum(self.window_param_deltas) / len(self.window_param_deltas)
                if self.window_param_deltas
                else None
            ),
            "peak_proposal": self.window_peak,
        }
        w.clear()
        self.step_means.clear()
        self.energies.clear()
        self.window_grad_norms.clear()
        self.window_param_deltas.clear()
        self.window_peak = None
        return row

    def summary(self, *, final_weights_tensor_sha256: str) -> dict[str, Any]:
        if self.window or self.step != self.meta["total_steps"] or not self.total["attempts"]:
            raise ValueError("incomplete controlled training segment")
        if not _is_hex64(final_weights_tensor_sha256):
            raise ValueError("invalid final_weights_tensor_sha256")
        if step_digests_hash(self.exposures) != self.meta["step_digests_sha256"]:
            raise ValueError("recorded step exposures do not match meta step_digests_sha256")
        t = self.total
        weights_changed = final_weights_tensor_sha256 != self.meta["initial_weights_sha256"]
        issues = [key for key in ("invalid_proposal", "nonfinite_steps", "bad_edges") if t[key]]
        if not t["updates"]:
            issues.append("zero_optimizer_steps")
        if not weights_changed:
            issues.append("unchanged_weights")
        return {
            "schema": TRAINING_SCHEMA,
            "protocol": PROTOCOL,
            "training_mode": TRAINING_MODE,
            "closed_loop": False,
            "official_closed_loop_equivalent": False,
            "execution": "complete",
            "start_step": 0,
            "steps": self.step,
            "selected_total": t["selected"],
            "accepted_total": t["accepted"],
            "optimizer_steps": t["updates"],
            "skipped_steps": t["attempts"] - t["updates"],
            "nonfinite_steps": t["nonfinite_steps"],
            "resets": sum(t[r] for r in RESET_REASONS),
            "segment_resets": {r: t[r] for r in RESET_REASONS},
            "stream_mutated_steps": 0,
            "peak_proposal": self.peak,
            "initial_weights_sha256": self.meta["initial_weights_sha256"],
            "final_weights_tensor_sha256": final_weights_tensor_sha256,
            "weights_changed": weights_changed,
            "nonzero_update_steps": self.nonzero_update_steps,
            "total_param_delta_l2": self.total_param_delta_l2,
            "step_digests_sha256": self.meta["step_digests_sha256"],
            "review_reasons": issues,
            "training_status": "review_required" if issues else "no_recorded_rejections",
        }


def compare_controlled_exposures(left_lines, right_lines) -> dict[str, Any]:
    """Compare two controlled attempt streams step by step, separating exposure from resets."""
    fields = ("selected", "exposure_sha256", "sequence_exposure_sha256", "problem_sha256s", "reset")
    mismatches = dict.fromkeys(fields, 0)
    first = dict.fromkeys(fields)
    count = 0
    for a, b in zip(left_lines, right_lines, strict=True):
        x, y = parse(a), parse(b)
        if x["step"] != y["step"]:
            raise ValueError("different step ranges")
        count += 1
        for field in fields:
            if x[field] != y[field]:
                mismatches[field] += 1
                if first[field] is None:
                    first[field] = x["step"]
    if not count:
        raise ValueError("no matching controlled training steps")
    same_exposure = not any(
        mismatches[k] for k in ("selected", "exposure_sha256", "sequence_exposure_sha256", "problem_sha256s")
    )
    return {
        "steps": count,
        "first_difference": first,
        "different_steps": mismatches,
        "same_exposure": same_exposure,
    }


def audit_run(
    folder: Path,
    *,
    stream_manifest: Path | None = None,
    verify_stream_bytes: bool = False,
) -> dict[str, Any]:
    """Replay and audit a single controlled training output directory offline."""
    check_job(folder)
    meta = parse((folder / "meta.json").read_text())
    summary = parse((folder / "summary.json").read_text())
    book = ControlledAccounting(meta)

    manifest_data: dict[str, Any] | None = None
    manifest_verified = False
    if stream_manifest is not None:
        mpath = resolve_stream_manifest(stream_manifest)
        raw_manifest = mpath.read_bytes()
        if hashlib.sha256(raw_manifest).hexdigest() != meta["stream_manifest_sha256"]:
            raise ValueError("stream_manifest.json digest disagrees with run metadata")
        manifest_data = validate_stream_manifest(
            parse(raw_manifest),
            manifest_dir=mpath.parent,
            verify_stream_bytes=verify_stream_bytes,
        )
        if manifest_data["stream_sha256"] != meta["stream_sha256"]:
            raise ValueError("stream_sha256 disagrees with stream manifest")
        if manifest_data["source"] != meta["stream_source"]:
            raise ValueError("stream_source disagrees with stream manifest")
        if manifest_data["steps"] != meta["stream_steps_total"]:
            raise ValueError("stream_steps_total disagrees with stream manifest")
        if manifest_data["pool_size"] != meta["pool_size"] or manifest_data["batch_size"] != meta["batch_size"]:
            raise ValueError("stream pool/batch dimensions disagree with run metadata")
        manifest_verified = True

    with (folder / "attempts.jsonl").open() as raw, (folder / "train.jsonl").open() as windows:
        for line in raw:
            event = parse(line)
            if manifest_data is not None:
                ref = manifest_data["steps_index"][event["step"] - 1]
                if (
                    event["selected"] != ref["selected"]
                    or event["problem_sha256s"] != ref["problem_sha256s"]
                    or event["sequence_exposure_sha256"] != ref["sequence_exposure_sha256"]
                    or event["exposure_sha256"] != ref["exposure_sha256"]
                ):
                    raise ValueError(f"step {event['step']}: attempt exposure disagrees with stream manifest")
            book.add(event)
            if book.step == 1 or book.step % meta["log_every"] == 0 or book.step == meta["total_steps"]:
                row_line = windows.readline()
                if not row_line:
                    raise ValueError(f"step {book.step}: missing training window")
                row = parse(row_line)
                if any(row[k] != v for k, v in book.close_window().items()):
                    raise ValueError(f"step {book.step}: window disagrees with attempts")
        if windows.readline():
            raise ValueError("extra training windows")

    expected = book.summary(final_weights_tensor_sha256=summary["final_weights_tensor_sha256"])
    if any(summary[k] != v for k, v in expected.items()):
        raise ValueError("summary disagrees with replayed attempts")
    for key in ("arch", "model_config", "parameters", "curriculum"):
        if summary[key] != meta[key]:
            raise ValueError(f"summary disagrees with metadata: {key}")
        expected[key] = meta[key]

    for field in (
        "source_sha256",
        "data_sha256",
        "trainer_sha256",
        "stream_code_sha256",
        "train_yaml_sha256",
        "stream_manifest_sha256",
        "stream_sha256",
    ):
        if not _is_hex64(meta.get(field)):
            raise ValueError(f"invalid metadata digest: {field}")
        expected[field] = meta[field]

    expected["sampling"] = meta["sampling"]
    expected["stream_source"] = meta["stream_source"]
    expected["ema_decay"] = meta["ema_decay"]
    expected["model_source_sha256"] = meta["model_source_sha256"]
    expected["stream_manifest_verified"] = manifest_verified

    weights = f"weights_{book.step:06d}.pt"
    expected["weights_sha256"] = summary["sha256"][weights]
    if not _is_hex64(expected["weights_sha256"]):
        raise ValueError("invalid final weight file digest")
    expected["weights_verified"] = (folder / weights).is_file()
    for name in ("meta.json", "attempts.jsonl", "train.jsonl", weights):
        path = folder / name
        if name.endswith(".pt") and not path.exists():
            continue
        if sha(path) != summary["sha256"][name]:
            raise ValueError(f"artifact changed: {name}")
    return expected


def audit_runs(
    folders: list[Path],
    *,
    stream_manifest: Path | None = None,
    verify_stream_bytes: bool = False,
) -> dict[str, Any]:
    """Audit one or more controlled training runs and verify step-by-step equal exposure."""
    if not folders:
        raise ValueError("at least one run directory is required")
    reports = [
        audit_run(folder, stream_manifest=stream_manifest, verify_stream_bytes=verify_stream_bytes)
        for folder in folders
    ]
    if len(reports) == 1:
        return reports[0]

    anchor = reports[0]
    comparisons: list[dict[str, Any]] = []
    review_reasons = list(anchor["review_reasons"])
    for idx, other in enumerate(reports[1:], 1):
        for key in (
            "stream_manifest_sha256",
            "stream_sha256",
            "source_sha256",
            "data_sha256",
            "train_yaml_sha256",
            "steps",
            "step_digests_sha256",
        ):
            if other[key] != anchor[key]:
                raise ValueError(f"run[{idx}] disagrees with run[0] on {key}")
        with (folders[0] / "attempts.jsonl").open() as left, (folders[idx] / "attempts.jsonl").open() as right:
            comp = compare_controlled_exposures(left, right)
        comp["left"] = str(folders[0])
        comp["right"] = str(folders[idx])
        comp["left_arch"] = anchor["arch"]
        comp["right_arch"] = other["arch"]
        if not comp["same_exposure"]:
            raise ValueError(f"run[{idx}] diverged in external exposure despite shared stream manifest")
        comparisons.append(comp)
        if other["review_reasons"] or not other["weights_verified"]:
            tag = f"run[{idx}] ({other['arch']}) requires review"
            if tag not in review_reasons:
                review_reasons.append(tag)

    return {
        "schema": TRAINING_SCHEMA,
        "protocol": PROTOCOL,
        "training_mode": TRAINING_MODE,
        "closed_loop": False,
        "official_closed_loop_equivalent": False,
        "stream_manifest_sha256": anchor["stream_manifest_sha256"],
        "stream_sha256": anchor["stream_sha256"],
        "stream_source": anchor["stream_source"],
        "stream_manifest_verified": all(r["stream_manifest_verified"] for r in reports),
        "steps": anchor["steps"],
        "step_digests_sha256": anchor["step_digests_sha256"],
        "all_same_exposure": all(c["same_exposure"] for c in comparisons),
        "all_weights_changed": all(r["weights_changed"] for r in reports),
        "all_weights_verified": all(r["weights_verified"] for r in reports),
        "comparisons": comparisons,
        "runs": [
            {
                "folder": str(folder),
                "arch": r["arch"],
                "model_config": r["model_config"],
                "optimizer_steps": r["optimizer_steps"],
                "nonzero_update_steps": r["nonzero_update_steps"],
                "weights_changed": r["weights_changed"],
                "weights_verified": r["weights_verified"],
                "segment_resets": r["segment_resets"],
                "review_reasons": r["review_reasons"],
                "training_status": r["training_status"],
                "weights_sha256": r["weights_sha256"],
            }
            for folder, r in zip(folders, reports, strict=True)
        ],
        "review_reasons": review_reasons,
    }
