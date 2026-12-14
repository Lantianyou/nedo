"""Capture and offline-replay the first abnormal training incident in research/official_lopt/train.py.

Capture scope:
  - Triggered at most once per training segment, on the first step with any non-horizon reset
    (``invalid_proposal``, ``nonfinite_gradient``, or ``bad_edges``).
  - Runs after ``batch.iterate_and_backward(...)`` and strictly BEFORE ``pool.reset(...)``,
    ``optim.step(...)``, and ``pool.accept_many(...)``, while pre-step network weights,
    selected episode states (including ``body_contact`` and ``collision_snapshot``),
    cached gradients, and ``vertex_mass`` are still untouched. Zero per-step model copies.
  - Replay is a standalone single-step recomputation from the captured pre-step state:
    it verifies step number, run logs (when present), input digests, incident categories,
    per-slot reset reasons, and numerical drift, and honestly marks non-reproduction.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import sys
from dataclasses import asdict, dataclass, fields, is_dataclass, replace
from pathlib import Path
from typing import Any

import torch
from research.official_lopt.models import build_model
from research.official_lopt.protocol import PINS, ROOT, parse, sha, validate_source
from research.official_lopt.sampling import Exposure

INCIDENT_DIRNAME = "first_incident"
SNAPSHOT_FILENAME = "snapshot.pt"
MANIFEST_FILENAME = "manifest.json"
CAPTURE_SCHEMA = "official-incident-capture-v1"
REPLAY_PROTOCOL = "official-incident-replay-v1"
CAPTURE_MODE = "single-step-pre-incident-v1"
INCIDENT_REASONS = ("invalid_proposal", "nonfinite_gradient", "bad_edges")

SCOPE_SUMMARY = {
    "capture_mode": CAPTURE_MODE,
    "supported_reasons": list(INCIDENT_REASONS),
    "replays_single_step_from_pre_step_state": True,
    "preserves_exact_contacts_and_cached_grad": True,
    "preserves_exact_vertex_mass": True,
    "replays_from_step_zero": False,
    "replays_post_step_optimizer_update": False,
    "per_step_model_copy": False,
}


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_save_torch(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp.open("wb") as handle:
        torch.save(payload, handle)
    os.replace(tmp, path)


def _finite_float(value: float | int | None) -> float | None:
    if value is None:
        return None
    f = float(value)
    return f if math.isfinite(f) else None


def _tensor_bytes(tensor: torch.Tensor) -> bytes:
    cpu = tensor.detach().cpu().contiguous()
    if cpu.numel() == 0:
        return b""
    return cpu.reshape(-1).view(torch.uint8).numpy().tobytes()


def _update_hash_value(hasher: Any, value: Any) -> None:
    if value is None:
        hasher.update(b"N")
    elif isinstance(value, torch.Tensor):
        cpu = value.detach().cpu().contiguous()
        hasher.update(f"T:{cpu.dtype}:{tuple(cpu.shape)}:".encode())
        hasher.update(_tensor_bytes(cpu))
    elif isinstance(value, dict):
        hasher.update(b"D{")
        for key in sorted(value, key=str):
            hasher.update(str(key).encode() + b":")
            _update_hash_value(hasher, value[key])
            hasher.update(b";")
        hasher.update(b"}")
    elif isinstance(value, (list, tuple)):
        hasher.update(b"L[")
        for item in value:
            _update_hash_value(hasher, item)
            hasher.update(b",")
        hasher.update(b"]")
    else:
        hasher.update(b"V:" + json.dumps(value, sort_keys=True, allow_nan=False).encode())


def hash_value(value: Any) -> str:
    h = hashlib.sha256()
    _update_hash_value(h, value)
    return h.hexdigest()


def hash_state_dict(state_dict: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for name in sorted(state_dict):
        h.update(name.encode() + b"\0")
        _update_hash_value(h, state_dict[name])
    return h.hexdigest()


def _to_cpu_clone(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: _to_cpu_clone(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, dict):
        return {k: _to_cpu_clone(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_cpu_clone(v) for v in value]
    if isinstance(value, tuple):
        return [_to_cpu_clone(v) for v in value]
    return value


def _serialize_dataclass_or_ns(obj: Any, *, omit: tuple[str, ...] = ()) -> dict[str, Any]:
    if is_dataclass(obj) and not isinstance(obj, type):
        items = ((f.name, getattr(obj, f.name)) for f in fields(obj) if f.name not in omit)
    else:
        items = ((k, v) for k, v in vars(obj).items() if k not in omit)
    return {k: _to_cpu_clone(v) for k, v in items}


def _serialize_body_contact(body_contact: Any) -> dict[str, Any] | None:
    if body_contact is None:
        return None
    return {
        "type": type(body_contact).__name__,
        "fields": _serialize_dataclass_or_ns(body_contact),
    }


def _serialize_collision_snapshot(snapshot: Any) -> dict[str, Any] | None:
    if snapshot is None:
        return None
    return {
        "reference": _to_cpu_clone(snapshot.reference),
        "contacts": _serialize_dataclass_or_ns(snapshot.contacts),
    }


def _serialize_episode(slot: int, episode: Any) -> dict[str, Any]:
    state = episode.state
    state_dict = _serialize_dataclass_or_ns(state, omit=("body_contact", "collision_snapshot"))
    state_dict["body_contact"] = _serialize_body_contact(getattr(state, "body_contact", None))
    state_dict["collision_snapshot"] = _serialize_collision_snapshot(getattr(state, "collision_snapshot", None))
    cache = getattr(episode, "_cache", None)
    cached_grad = None
    cached_grad_key = None
    if cache is not None and cache.grad is not None and cache.grad_key is not None:
        cached_grad = cache.grad.detach().cpu().clone()
        cached_grad_key = [float(cache.grad_key[0]), float(cache.grad_key[1])]
    material = episode.solver.model.material
    material_dict = asdict(material) if is_dataclass(material) and not isinstance(material, type) else dict(vars(material))
    return {
        "slot": int(slot),
        "sequence": _serialize_dataclass_or_ns(episode.sequence),
        "material": material_dict,
        "cloth_contact": bool(episode.cloth_contact),
        "iterations": int(episode.solver.config.iterations),
        "vertex_mass": episode.solver.model.vertex_mass.detach().cpu().clone(),
        "state": state_dict,
        "control": _serialize_dataclass_or_ns(episode.control),
        "cached_grad": cached_grad,
        "cached_grad_key": cached_grad_key,
    }


def _episode_input_summary(record: dict[str, Any], *, body_stiffness: float, cloth_stiffness: float) -> dict[str, Any]:
    state = record["state"]
    snap = state["collision_snapshot"]
    contacts = snap["contacts"] if snap is not None else None
    expected_key = [float(body_stiffness), float(cloth_stiffness if record["cloth_contact"] else 0.0)]
    cached_active = (
        record["cached_grad"] is not None
        and record["cached_grad_key"] is not None
        and record["cached_grad_key"] == expected_key
    )
    return {
        "slot": int(record["slot"]),
        "garment": str(record["sequence"]["garment"]),
        "frame": int(state["frame"]),
        "iteration": int(state["iteration"]),
        "iterations": int(record["iterations"]),
        "cloth_contact": bool(record["cloth_contact"]),
        "has_body_contact": state["body_contact"] is not None,
        "vt_pairs": int(len(contacts["vertex_ids"])) if contacts is not None else 0,
        "ee_pairs": int(len(contacts["edge_a"])) if contacts is not None else 0,
        "cached_grad_active": bool(cached_active),
        "state_sha256": hash_value(
            {
                "slot": record["slot"],
                "material": record["material"],
                "cloth_contact": record["cloth_contact"],
                "iterations": record["iterations"],
                "vertex_mass": record["vertex_mass"],
                "state": record["state"],
                "control": record["control"],
                "cached_grad": record["cached_grad"] if cached_active else None,
                "cached_grad_key": record["cached_grad_key"] if cached_active else None,
            }
        ),
        "vertex_mass_sha256": hash_value(record["vertex_mass"]),
    }


def compute_input_digests(
    *,
    network_state: dict[str, torch.Tensor],
    episode_records: list[dict[str, Any]],
    exposure_sha256: str,
    body_stiffness: float,
    cloth_stiffness: float,
) -> dict[str, Any]:
    per_slot = [
        _episode_input_summary(rec, body_stiffness=body_stiffness, cloth_stiffness=cloth_stiffness)
        for rec in episode_records
    ]
    return {
        "exposure_sha256": exposure_sha256,
        "weights_sha256": hash_state_dict(network_state),
        "state_sha256": hash_value([row["state_sha256"] for row in per_slot]),
        "cached_grad_active_slots": [row["slot"] for row in per_slot if row["cached_grad_active"]],
        "per_slot": per_slot,
    }


@torch.no_grad()
def evaluate_bad_edges(
    episodes: Any,
    completed: list[tuple[int, Any]],
    max_edge_ratio: float,
    max_bad_edge_fraction: float,
) -> dict[int, dict[str, Any]]:
    """Run the exact EpisodePool.accept_many edge check on frame-finishing proposals without mutating state."""
    groups: dict[str, list[int]] = {}
    results_by_slot: dict[int, Any] = {}
    for slot, result in completed:
        ep = episodes[slot]
        if ep.state.iteration + 1 == ep.solver.config.iterations:
            groups.setdefault(ep.sequence.garment, []).append(slot)
            results_by_slot[slot] = result
    if not groups:
        return {}

    checked_indices: list[int] = []
    failed_tensors: list[torch.Tensor] = []
    bad_frac_tensors: list[torch.Tensor] = []
    edge_max_tensors: list[torch.Tensor] = []
    for indices in groups.values():
        model = episodes[indices[0]].solver.model
        positions = torch.stack([results_by_slot[i].positions.detach() for i in indices])
        ratios = model.edge_ratios(positions)
        bad_frac = (ratios > max_edge_ratio).float().mean(-1)
        edge_max = ratios.max(dim=-1).values
        failed = bad_frac > max_bad_edge_fraction
        checked_indices.extend(indices)
        failed_tensors.append(failed)
        bad_frac_tensors.append(bad_frac)
        edge_max_tensors.append(edge_max)

    failed_list = torch.cat(failed_tensors).cpu().tolist()
    bad_frac_list = torch.cat(bad_frac_tensors).cpu().tolist()
    edge_max_list = torch.cat(edge_max_tensors).cpu().tolist()
    out: dict[int, dict[str, Any]] = {}
    for slot, is_bad, frac, emax in zip(checked_indices, failed_list, bad_frac_list, edge_max_list, strict=True):
        frac_f = _finite_float(frac)
        emax_f = _finite_float(emax)
        out[int(slot)] = {
            "failed": bool(is_bad),
            "bad_edge_fraction": frac_f,
            "edge_max": emax_f,
            "finite": frac_f is not None and emax_f is not None,
        }
    return out


def classify_step_outcomes(
    selected: list[int],
    episodes: Any,
    completed: list[tuple[int, Any]],
    finite: bool,
    edge_checks: dict[int, dict[str, Any]],
) -> tuple[dict[str, str], dict[str, str]]:
    """Classify per-slot resets using the exact rules of train.py + training_log.py."""
    completed_ids = {int(slot) for slot, _ in completed}
    all_resets: dict[str, str] = {}
    for slot in selected:
        ep = episodes[slot]
        if slot not in completed_ids:
            all_resets[str(slot)] = "invalid_proposal"
        elif not finite:
            all_resets[str(slot)] = "nonfinite_gradient"
        elif slot in edge_checks:
            if edge_checks[slot]["failed"]:
                all_resets[str(slot)] = "bad_edges"
            elif ep.state.frame + 1 == ep.sequence.num_steps:
                all_resets[str(slot)] = "horizon"
    incident_resets = {slot: reason for slot, reason in all_resets.items() if reason != "horizon"}
    return all_resets, incident_resets


def _summarize_gradients(param_grads: dict[str, torch.Tensor]) -> dict[str, Any]:
    if not param_grads:
        return {
            "param_grad_sha256": None,
            "nonfinite_grad_params": [],
            "grad_global_l2": 0.0,
        }
    nonfinite: list[str] = []
    sq_sum = 0.0
    for name in sorted(param_grads):
        grad = param_grads[name]
        if not bool(torch.isfinite(grad).all()):
            nonfinite.append(name)
        elif not nonfinite:
            sq_sum += float(grad.double().square().sum().item())
    return {
        "param_grad_sha256": hash_state_dict(param_grads),
        "nonfinite_grad_params": nonfinite,
        "grad_global_l2": _finite_float(math.sqrt(sq_sum)) if not nonfinite else None,
    }


@dataclass
class PendingIncidentCapture:
    step: int
    selected: list[int]
    predicted_resets: dict[str, str]
    incident_resets: dict[str, str]
    snapshot: dict[str, Any]
    manifest_base: dict[str, Any]


@torch.no_grad()
def maybe_capture_incident_pre_step(
    *,
    step: int,
    selected: list[int],
    pool: Any,
    network: torch.nn.Module,
    completed: list[tuple[int, Any]],
    losses: torch.Tensor | None,
    finite: bool,
    scale: float,
    body_stiffness: float,
    cloth_stiffness: float,
    exposure_sha256: str,
    meta: dict[str, Any],
    cfg: Any,
) -> PendingIncidentCapture | None:
    """Detect an incident before optimizer/pool mutation and snapshot pre-step state only when triggered."""
    completed_ids = {int(slot) for slot, _ in completed}
    has_invalid = len(completed_ids) != len(selected)
    has_nonfinite = bool(completed) and not finite
    edge_checks: dict[int, dict[str, Any]] = {}
    if completed and finite:
        edge_checks = evaluate_bad_edges(
            pool.episodes,
            completed,
            float(cfg.train.max_edge_ratio),
            float(cfg.train.max_bad_edge_fraction),
        )
    has_bad_edges = any(info["failed"] for info in edge_checks.values())
    if not (has_invalid or has_nonfinite or has_bad_edges):
        return None

    predicted_resets, incident_resets = classify_step_outcomes(
        selected, pool.episodes, completed, finite, edge_checks
    )
    if not incident_resets:
        return None

    network_state = {name: tensor.detach().cpu().clone() for name, tensor in network.state_dict().items()}
    episode_records = [_serialize_episode(slot, pool.episodes[slot]) for slot in selected]
    loss_values = losses.detach().cpu().tolist() if losses is not None else []
    loss_map = {int(slot): _finite_float(val) for (slot, _), val in zip(completed, loss_values, strict=True)}
    proposal_energy = {int(slot): loss_map.get(int(slot)) for slot in selected}
    proposals = {int(slot): res.positions.detach().cpu().clone() for slot, res in completed}
    param_grads = {
        name: param.grad.detach().cpu().clone()
        for name, param in network.named_parameters()
        if param.grad is not None
    }

    provenance = {
        key: meta.get(key)
        for key in (
            "sampling",
            "source_sha256",
            "sampler_sha256",
            "trainer_sha256",
            "model_source_sha256",
            "data_sha256",
            "train_yaml_sha256",
        )
    }
    provenance["incident_source_sha256"] = sha(Path(__file__))

    input_digests = compute_input_digests(
        network_state=network_state,
        episode_records=episode_records,
        exposure_sha256=exposure_sha256,
        body_stiffness=float(body_stiffness),
        cloth_stiffness=float(cloth_stiffness),
    )
    grad_summary = _summarize_gradients(param_grads)
    observed_summary = {
        "completed_slots": [int(slot) for slot, _ in completed],
        "finite_gradient": bool(finite),
        "proposal_energy": {str(slot): proposal_energy[int(slot)] for slot in selected},
        "proposal_sha256": {str(slot): hash_value(proposals[int(slot)]) for slot in proposals},
        "edge_stats": {str(slot): edge_checks[slot] for slot in sorted(edge_checks)},
        **grad_summary,
    }

    snapshot = {
        "schema": CAPTURE_SCHEMA,
        "step": int(step),
        "selected": [int(s) for s in selected],
        "contact_scale": float(scale),
        "body_stiffness": float(body_stiffness),
        "cloth_stiffness": float(cloth_stiffness),
        "max_edge_ratio": float(cfg.train.max_edge_ratio),
        "max_bad_edge_fraction": float(cfg.train.max_bad_edge_fraction),
        "arch": str(meta["arch"]),
        "model_config": dict(meta["model_config"]),
        "curriculum": str(meta["curriculum"]),
        "config": cfg.to_dict(),
        "provenance": provenance,
        "network": network_state,
        "episodes": episode_records,
        "observed": {
            "completed_slots": [int(slot) for slot, _ in completed],
            "finite_gradient": bool(finite),
            "proposal_energy": proposal_energy,
            "proposals": proposals,
            "param_grads": param_grads,
            "edge_stats": edge_checks,
            "predicted_resets": predicted_resets,
            "incident_resets": incident_resets,
        },
    }
    manifest_base = {
        "schema": CAPTURE_SCHEMA,
        "capture_mode": CAPTURE_MODE,
        "diagnostic_only": True,
        "step": int(step),
        "selected": [int(s) for s in selected],
        "contact_scale": float(scale),
        "body_stiffness": float(body_stiffness),
        "cloth_stiffness": float(cloth_stiffness),
        "max_edge_ratio": float(cfg.train.max_edge_ratio),
        "max_bad_edge_fraction": float(cfg.train.max_bad_edge_fraction),
        "arch": str(meta["arch"]),
        "model_config": dict(meta["model_config"]),
        "curriculum": str(meta["curriculum"]),
        "seed": int(meta["seed"]),
        "sampling": str(meta["sampling"]),
        "device": str(meta.get("device", "")),
        "gpu_name": str(meta.get("gpu_name", "")),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "provenance": provenance,
        "snapshot_file": SNAPSHOT_FILENAME,
        "incident_resets": incident_resets,
        "incident_categories": sorted(set(incident_resets.values())),
        "input_digests": input_digests,
        "observed_summary": observed_summary,
        "scope": SCOPE_SUMMARY,
    }
    return PendingIncidentCapture(
        step=int(step),
        selected=[int(s) for s in selected],
        predicted_resets=predicted_resets,
        incident_resets=incident_resets,
        snapshot=snapshot,
        manifest_base=manifest_base,
    )


def finalize_incident_capture(out: Path, pending: PendingIncidentCapture, event: dict[str, Any]) -> dict[str, Any]:
    """Cross-check pre-step prediction against step_record and atomically write snapshot + manifest."""
    if event["step"] != pending.step or event["selected"] != pending.selected:
        raise RuntimeError(f"step {pending.step}: incident capture disagrees with step_record header")
    if event["reset"] != pending.predicted_resets:
        raise RuntimeError(
            f"step {pending.step}: pre-step reset prediction {pending.predicted_resets} "
            f"disagrees with observed {event['reset']}"
        )
    actual_incidents = {k: v for k, v in event["reset"].items() if v != "horizon"}
    if actual_incidents != pending.incident_resets or not event["anomalies"]:
        raise RuntimeError(f"step {pending.step}: incident reset mismatch")

    bundle_dir = out / INCIDENT_DIRNAME
    if bundle_dir.exists():
        raise RuntimeError(f"refusing to overwrite existing incident capture: {bundle_dir}")
    bundle_dir.mkdir(parents=True, exist_ok=False)

    snapshot_path = bundle_dir / SNAPSHOT_FILENAME
    _atomic_save_torch(snapshot_path, pending.snapshot)
    snapshot_sha256 = sha(snapshot_path)

    manifest = {
        **pending.manifest_base,
        "snapshot_sha256": snapshot_sha256,
        "recorded_event": event,
    }
    manifest_path = bundle_dir / MANIFEST_FILENAME
    _atomic_write_text(manifest_path, json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    return {
        "dir": INCIDENT_DIRNAME,
        "step": pending.step,
        "categories": manifest["incident_categories"],
        "incident_resets": pending.incident_resets,
        "manifest_sha256": sha(manifest_path),
        "snapshot_sha256": snapshot_sha256,
    }


def _resolve_bundle_dir(target: Path) -> Path:
    if (target / MANIFEST_FILENAME).is_file():
        return target
    nested = target / INCIDENT_DIRNAME
    if (nested / MANIFEST_FILENAME).is_file():
        return nested
    raise FileNotFoundError(f"no incident capture manifest found under {target}")


def _verify_parent_run_logs(bundle_dir: Path, manifest: dict[str, Any], manifest_sha256: str) -> dict[str, Any]:
    run_dir = bundle_dir.parent
    result: dict[str, Any] = {
        "checked": False,
        "run_dir": str(run_dir),
        "meta_verified": False,
        "attempts_verified": False,
        "summary_verified": False,
        "is_first_incident_in_log": None,
    }
    meta_path = run_dir / "meta.json"
    if meta_path.is_file():
        meta = parse(meta_path.read_text(encoding="utf-8"))
        for key in ("arch", "model_config", "curriculum", "seed", "sampling"):
            if meta.get(key) != manifest[key]:
                raise ValueError(f"run meta.json disagrees with incident manifest on {key}")
        for key in (
            "source_sha256",
            "sampler_sha256",
            "trainer_sha256",
            "model_source_sha256",
            "data_sha256",
            "train_yaml_sha256",
        ):
            if meta.get(key) != manifest["provenance"].get(key):
                raise ValueError(f"run meta.json disagrees with incident provenance on {key}")
        result["checked"] = True
        result["meta_verified"] = True

    attempts_path = run_dir / "attempts.jsonl"
    if attempts_path.is_file():
        first_anomaly_step: int | None = None
        matched_event: dict[str, Any] | None = None
        with attempts_path.open("r", encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = parse(line)
                if first_anomaly_step is None and row["anomalies"]:
                    first_anomaly_step = int(row["step"])
                if row["step"] == manifest["step"]:
                    matched_event = row
                    break
        if matched_event is None:
            raise ValueError(f"attempts.jsonl does not contain captured step {manifest['step']}")
        if matched_event != manifest["recorded_event"]:
            raise ValueError(f"attempts.jsonl event at step {manifest['step']} disagrees with incident manifest")
        if first_anomaly_step != manifest["step"]:
            raise ValueError(
                f"captured step {manifest['step']} is not the first incident in attempts.jsonl "
                f"(first was step {first_anomaly_step})"
            )
        result["checked"] = True
        result["attempts_verified"] = True
        result["is_first_incident_in_log"] = True

    summary_path = run_dir / "summary.json"
    if summary_path.is_file():
        summary = parse(summary_path.read_text(encoding="utf-8"))
        cap = summary.get("first_incident_capture")
        if cap is not None:
            if (
                cap.get("step") != manifest["step"]
                or cap.get("snapshot_sha256") != manifest["snapshot_sha256"]
                or cap.get("manifest_sha256") != manifest_sha256
            ):
                raise ValueError("summary.json first_incident_capture disagrees with incident bundle")
            result["checked"] = True
            result["summary_verified"] = True

    return result


def _tensor_diff(recorded: torch.Tensor, replayed: torch.Tensor) -> dict[str, Any]:
    rec = recorded.detach().cpu()
    rep = replayed.detach().cpu()
    if rec.shape != rep.shape or rec.dtype != rep.dtype:
        raise ValueError(f"tensor shape/dtype mismatch: recorded {(rec.shape, rec.dtype)} vs replayed {(rep.shape, rep.dtype)}")
    bit_exact = _tensor_bytes(rec) == _tensor_bytes(rep)
    rec_fin = bool(torch.isfinite(rec).all())
    rep_fin = bool(torch.isfinite(rep).all())
    if rec_fin and rep_fin:
        delta = rep.double() - rec.double()
        if delta.numel() == 0:
            return {
                "comparable": True,
                "recorded_finite": True,
                "replayed_finite": True,
                "bit_exact": bit_exact,
                "max_abs": 0.0,
                "rel_l2": 0.0,
                "rms": 0.0,
            }
        max_abs = float(delta.abs().max().item())
        l2 = float(delta.norm().item())
        ref_l2 = float(rec.double().norm().item())
        rms = float(delta.square().mean().sqrt().item())
        return {
            "comparable": True,
            "recorded_finite": True,
            "replayed_finite": True,
            "bit_exact": bit_exact,
            "max_abs": max_abs,
            "rel_l2": l2 / max(ref_l2, 1e-12),
            "rms": rms,
        }
    mask_match = bool(
        torch.equal(torch.isnan(rec), torch.isnan(rep))
        and torch.equal(torch.isposinf(rec), torch.isposinf(rep))
        and torch.equal(torch.isneginf(rec), torch.isneginf(rep))
    )
    both_fin = torch.isfinite(rec) & torch.isfinite(rep)
    fin_max_abs = None
    if bool(both_fin.any()):
        fin_max_abs = _finite_float((rep[both_fin].double() - rec[both_fin].double()).abs().max().item())
    return {
        "comparable": False,
        "recorded_finite": rec_fin,
        "replayed_finite": rep_fin,
        "bit_exact": bit_exact,
        "nonfinite_mask_match": mask_match,
        "finite_subset_max_abs": fin_max_abs,
        "max_abs": None,
        "rel_l2": None,
        "rms": None,
    }


def _compare_gradients(
    recorded: dict[str, torch.Tensor],
    replayed: dict[str, torch.Tensor],
) -> dict[str, Any]:
    rec_names = sorted(recorded)
    rep_names = sorted(replayed)
    names_match = rec_names == rep_names
    rec_nonfinite = sorted(k for k, v in recorded.items() if not bool(torch.isfinite(v).all()))
    rep_nonfinite = sorted(k for k, v in replayed.items() if not bool(torch.isfinite(v).all()))
    nonfinite_params_match = rec_nonfinite == rep_nonfinite

    common = sorted(set(rec_names) & set(rep_names))
    all_bit_exact = names_match
    max_abs: float | None = 0.0 if common else None
    per_param_max_rel_l2: float | None = 0.0 if common else None
    diff_sq = 0.0
    ref_sq = 0.0
    comparable_count = 0
    nonfinite_masks_match = True
    worst_param: str | None = None
    worst_param_max_abs = -1.0

    for name in common:
        diff = _tensor_diff(recorded[name], replayed[name])
        if not diff["bit_exact"]:
            all_bit_exact = False
        if diff["comparable"]:
            comparable_count += 1
            rec_d = recorded[name].detach().cpu().double()
            rep_d = replayed[name].detach().cpu().double()
            delta = rep_d - rec_d
            diff_sq += float(delta.square().sum().item())
            ref_sq += float(rec_d.square().sum().item())
            assert diff["max_abs"] is not None and diff["rel_l2"] is not None
            if max_abs is None or diff["max_abs"] > max_abs:
                max_abs = diff["max_abs"]
            if per_param_max_rel_l2 is None or diff["rel_l2"] > per_param_max_rel_l2:
                per_param_max_rel_l2 = diff["rel_l2"]
            if diff["max_abs"] > worst_param_max_abs:
                worst_param_max_abs = diff["max_abs"]
                worst_param = name
        else:
            if not diff.get("nonfinite_mask_match", False):
                nonfinite_masks_match = False

    if comparable_count == 0:
        global_rel_l2 = None
        max_abs = None
        per_param_max_rel_l2 = None
    else:
        global_rel_l2 = math.sqrt(diff_sq) / max(math.sqrt(ref_sq), 1e-12)

    return {
        "param_names_match": names_match,
        "recorded_param_count": len(rec_names),
        "replayed_param_count": len(rep_names),
        "comparable_finite_params": comparable_count,
        "recorded_nonfinite_params": rec_nonfinite,
        "replayed_nonfinite_params": rep_nonfinite,
        "nonfinite_params_match": nonfinite_params_match,
        "nonfinite_masks_match": nonfinite_masks_match,
        "bit_exact": all_bit_exact and nonfinite_params_match and nonfinite_masks_match,
        "max_abs": max_abs,
        "global_rel_l2": global_rel_l2,
        "per_param_max_rel_l2": per_param_max_rel_l2,
        "worst_finite_param": worst_param,
    }


def evaluate_replay_comparison(
    *,
    manifest: dict[str, Any],
    snapshot: dict[str, Any],
    input_checks: dict[str, Any],
    replayed_completed: list[tuple[int, Any]],
    replayed_losses: torch.Tensor | None,
    replayed_finite: bool,
    replayed_param_grads: dict[str, torch.Tensor],
    replayed_edge_stats: dict[int, dict[str, Any]],
    replayed_all_resets: dict[str, str],
    replayed_incident_resets: dict[str, str],
    rebuilt_vertex_mass_drift: dict[str, Any],
    run_log_check: dict[str, Any],
    provenance_checks: dict[str, Any],
    execution: str,
    strict_determinism: bool,
    runtime_info: dict[str, Any],
) -> dict[str, Any]:
    """Compare replayed single-step outcomes against captured incident observations and produce verdict."""
    selected = [int(s) for s in manifest["selected"]]
    recorded_obs = snapshot["observed"]
    recorded_event = manifest["recorded_event"]
    recorded_all_resets = dict(recorded_event["reset"])
    recorded_incident_resets = dict(manifest["incident_resets"])
    recorded_categories = sorted(set(recorded_incident_resets.values()))
    replayed_categories = sorted(set(replayed_incident_resets.values()))
    recorded_finite = bool(recorded_event["finite_gradient"])

    rep_loss_vals = replayed_losses.detach().cpu().tolist() if replayed_losses is not None else []
    rep_loss_map = {int(slot): _finite_float(val) for (slot, _), val in zip(replayed_completed, rep_loss_vals, strict=True)}
    replayed_proposal_energy = {str(slot): rep_loss_map.get(slot) for slot in selected}
    recorded_proposal_energy = {str(slot): _finite_float(recorded_obs["proposal_energy"].get(slot)) for slot in selected}

    energy_per_slot: dict[str, Any] = {}
    energy_max_abs: float | None = None
    energy_max_rel: float | None = None
    energy_bit_exact = True
    energy_presence_match = True
    for slot in selected:
        key = str(slot)
        rec_e = recorded_proposal_energy[key]
        rep_e = replayed_proposal_energy[key]
        if rec_e is None and rep_e is None:
            energy_per_slot[key] = {"recorded": None, "replayed": None, "abs_diff": None, "rel_diff": None, "bit_exact": True}
        elif rec_e is not None and rep_e is not None:
            abs_d = abs(rep_e - rec_e)
            rel_d = abs_d / max(abs(rec_e), 1e-12)
            exact = rep_e == rec_e
            if not exact:
                energy_bit_exact = False
            energy_max_abs = abs_d if energy_max_abs is None else max(energy_max_abs, abs_d)
            energy_max_rel = rel_d if energy_max_rel is None else max(energy_max_rel, rel_d)
            energy_per_slot[key] = {
                "recorded": rec_e,
                "replayed": rep_e,
                "abs_diff": abs_d,
                "rel_diff": rel_d,
                "bit_exact": exact,
            }
        else:
            energy_bit_exact = False
            energy_presence_match = False
            energy_per_slot[key] = {
                "recorded": rec_e,
                "replayed": rep_e,
                "abs_diff": None,
                "rel_diff": None,
                "bit_exact": False,
                "presence_mismatch": True,
            }

    rep_proposals = {int(slot): res.positions.detach().cpu() for slot, res in replayed_completed}
    rec_proposals = {int(slot): tensor for slot, tensor in recorded_obs["proposals"].items()}
    proposals_slots_match = sorted(rec_proposals) == sorted(rep_proposals)
    proposal_per_slot: dict[str, Any] = {}
    pos_max_abs: float | None = None
    pos_max_rel_l2: float | None = None
    proposals_bit_exact = proposals_slots_match
    for slot in sorted(set(rec_proposals) & set(rep_proposals)):
        diff = _tensor_diff(rec_proposals[slot], rep_proposals[slot])
        proposal_per_slot[str(slot)] = diff
        if not diff["bit_exact"]:
            proposals_bit_exact = False
        if diff["comparable"]:
            assert diff["max_abs"] is not None and diff["rel_l2"] is not None
            pos_max_abs = diff["max_abs"] if pos_max_abs is None else max(pos_max_abs, diff["max_abs"])
            pos_max_rel_l2 = diff["rel_l2"] if pos_max_rel_l2 is None else max(pos_max_rel_l2, diff["rel_l2"])

    grad_drift = _compare_gradients(recorded_obs["param_grads"], replayed_param_grads)

    rec_edge_stats = {int(k): v for k, v in recorded_obs["edge_stats"].items()}
    edge_slots_match = sorted(rec_edge_stats) == sorted(replayed_edge_stats)
    edge_per_slot: dict[str, Any] = {}
    edge_max_abs_diff: float | None = None
    bad_frac_abs_diff: float | None = None
    edge_bit_exact = edge_slots_match
    for slot in sorted(set(rec_edge_stats) & set(replayed_edge_stats)):
        rec_es = rec_edge_stats[slot]
        rep_es = replayed_edge_stats[slot]
        em_d = (
            abs(rep_es["edge_max"] - rec_es["edge_max"])
            if rec_es["edge_max"] is not None and rep_es["edge_max"] is not None
            else None
        )
        bf_d = (
            abs(rep_es["bad_edge_fraction"] - rec_es["bad_edge_fraction"])
            if rec_es["bad_edge_fraction"] is not None and rep_es["bad_edge_fraction"] is not None
            else None
        )
        exact = (
            rec_es["failed"] == rep_es["failed"]
            and rec_es["edge_max"] == rep_es["edge_max"]
            and rec_es["bad_edge_fraction"] == rep_es["bad_edge_fraction"]
        )
        if not exact:
            edge_bit_exact = False
        if em_d is not None:
            edge_max_abs_diff = em_d if edge_max_abs_diff is None else max(edge_max_abs_diff, em_d)
        if bf_d is not None:
            bad_frac_abs_diff = bf_d if bad_frac_abs_diff is None else max(bad_frac_abs_diff, bf_d)
        edge_per_slot[str(slot)] = {
            "recorded": rec_es,
            "replayed": rep_es,
            "failed_match": rec_es["failed"] == rep_es["failed"],
            "edge_max_abs_diff": em_d,
            "bad_edge_fraction_abs_diff": bf_d,
            "bit_exact": exact,
        }

    step_matches = bool(input_checks["step_matches"])
    inputs_match = bool(input_checks["all_match"])
    incident_detected = bool(replayed_incident_resets)
    categories_match = replayed_categories == recorded_categories
    slot_reasons_match = replayed_incident_resets == recorded_incident_resets
    all_resets_match = replayed_all_resets == recorded_all_resets
    finite_gradient_match = replayed_finite == recorded_finite

    mismatch_reasons: list[str] = []
    if not step_matches:
        mismatch_reasons.append("step mismatch")
    if not inputs_match:
        mismatch_reasons.append("captured pre-step inputs failed verification")
    if not incident_detected:
        mismatch_reasons.append(f"replay produced no abnormal incident (recorded={recorded_incident_resets})")
    elif not categories_match:
        mismatch_reasons.append(
            f"incident categories differ: recorded={recorded_categories}, replayed={replayed_categories}"
        )
    if incident_detected and not slot_reasons_match:
        mismatch_reasons.append(
            f"per-slot incident reasons differ: recorded={recorded_incident_resets}, replayed={replayed_incident_resets}"
        )
    if not finite_gradient_match:
        mismatch_reasons.append(
            f"finite_gradient differs: recorded={recorded_finite}, replayed={replayed_finite}"
        )
    if not all_resets_match:
        mismatch_reasons.append(
            f"full reset map differs: recorded={recorded_all_resets}, replayed={replayed_all_resets}"
        )

    reproduced = step_matches and inputs_match and slot_reasons_match and finite_gradient_match and all_resets_match
    bit_exact = (
        reproduced
        and energy_presence_match
        and energy_bit_exact
        and proposals_bit_exact
        and grad_drift["bit_exact"]
        and edge_bit_exact
    )
    if not reproduced:
        status = "not_reproduced"
    elif bit_exact:
        status = "reproduced_exact"
    else:
        status = "reproduced_with_drift"

    replayed_grad_summary = _summarize_gradients(replayed_param_grads)
    return {
        "protocol": REPLAY_PROTOCOL,
        "diagnostic_only": True,
        "status": status,
        "reproduced": reproduced,
        "exact": bit_exact,
        "step": int(manifest["step"]),
        "execution": execution,
        "strict_determinism": bool(strict_determinism),
        "runtime": runtime_info,
        "scope": SCOPE_SUMMARY,
        "checks": {
            "step_matches": step_matches,
            "inputs_match": inputs_match,
            "input_details": input_checks,
            "run_log": run_log_check,
            "provenance": provenance_checks,
            "incident_detected": incident_detected,
            "categories_match": categories_match,
            "slot_reasons_match": slot_reasons_match,
            "all_resets_match": all_resets_match,
            "finite_gradient_match": finite_gradient_match,
            "bit_exact": bit_exact,
        },
        "mismatch_reasons": mismatch_reasons,
        "recorded": {
            "selected": selected,
            "completed_slots": list(recorded_obs["completed_slots"]),
            "finite_gradient": recorded_finite,
            "all_resets": recorded_all_resets,
            "incident_resets": recorded_incident_resets,
            "incident_categories": recorded_categories,
            "proposal_energy": recorded_proposal_energy,
            "edge_stats": {str(k): v for k, v in sorted(rec_edge_stats.items())},
            "nonfinite_grad_params": manifest["observed_summary"]["nonfinite_grad_params"],
            "grad_global_l2": manifest["observed_summary"]["grad_global_l2"],
        },
        "replayed": {
            "selected": selected,
            "completed_slots": [int(slot) for slot, _ in replayed_completed],
            "finite_gradient": bool(replayed_finite),
            "all_resets": replayed_all_resets,
            "incident_resets": replayed_incident_resets,
            "incident_categories": replayed_categories,
            "proposal_energy": replayed_proposal_energy,
            "edge_stats": {str(k): v for k, v in sorted(replayed_edge_stats.items())},
            "nonfinite_grad_params": replayed_grad_summary["nonfinite_grad_params"],
            "grad_global_l2": replayed_grad_summary["grad_global_l2"],
        },
        "drift": {
            "bit_exact": bit_exact,
            "proposal_energy": {
                "presence_match": energy_presence_match,
                "bit_exact": energy_bit_exact,
                "max_abs": energy_max_abs,
                "max_rel": energy_max_rel,
                "per_slot": energy_per_slot,
            },
            "proposal_positions": {
                "slots_match": proposals_slots_match,
                "bit_exact": proposals_bit_exact,
                "max_abs": pos_max_abs,
                "max_rel_l2": pos_max_rel_l2,
                "per_slot": proposal_per_slot,
            },
            "param_gradients": grad_drift,
            "edge_stats": {
                "slots_match": edge_slots_match,
                "bit_exact": edge_bit_exact,
                "edge_max_abs_diff": edge_max_abs_diff,
                "bad_edge_fraction_abs_diff": bad_frac_abs_diff,
                "per_slot": edge_per_slot,
            },
            "rebuilt_vertex_mass": rebuilt_vertex_mass_drift,
        },
    }


def load_and_verify_bundle(
    target: Path,
    *,
    allow_code_drift: bool = False,
    verify_official_source: bool = True,
) -> tuple[Path, dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Load and validate manifest.json + snapshot.pt + optional parent training logs."""
    bundle_dir = _resolve_bundle_dir(target)
    manifest_path = bundle_dir / MANIFEST_FILENAME
    manifest_sha256 = sha(manifest_path)
    manifest = parse(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != CAPTURE_SCHEMA:
        raise ValueError(f"unsupported incident manifest schema: {manifest.get('schema')!r}")

    snapshot_path = bundle_dir / manifest["snapshot_file"]
    if not snapshot_path.is_file():
        raise FileNotFoundError(f"missing incident snapshot: {snapshot_path}")
    actual_snapshot_sha = sha(snapshot_path)
    if actual_snapshot_sha != manifest["snapshot_sha256"]:
        raise ValueError("incident snapshot SHA-256 mismatch")

    snapshot = torch.load(snapshot_path, map_location="cpu", weights_only=True)
    if not isinstance(snapshot, dict) or snapshot.get("schema") != CAPTURE_SCHEMA:
        raise ValueError("corrupt or unsupported incident snapshot")
    if (
        snapshot["step"] != manifest["step"]
        or manifest["recorded_event"]["step"] != manifest["step"]
        or snapshot["selected"] != manifest["selected"]
        or manifest["recorded_event"]["selected"] != manifest["selected"]
        or snapshot["arch"] != manifest["arch"]
        or snapshot["model_config"] != manifest["model_config"]
        or snapshot["curriculum"] != manifest["curriculum"]
    ):
        raise ValueError("incident snapshot header disagrees with manifest")

    if [int(ep["slot"]) for ep in snapshot["episodes"]] != manifest["selected"]:
        raise ValueError("snapshot episode slot order disagrees with selected slots")

    prov = manifest["provenance"]
    provenance_checks: dict[str, Any] = {
        "official_source_verified": False,
        "source_sha256_match": prov.get("source_sha256") == PINS["source_sha256"],
        "train_yaml_sha256_match": prov.get("train_yaml_sha256") == PINS["train_yaml_sha256"],
        "model_source_sha256_match": (
            True
            if manifest["arch"] == "official"
            else prov.get("model_source_sha256") == sha(Path(__file__).with_name("models.py"))
        ),
        "trainer_sha256_match": prov.get("trainer_sha256") == sha(Path(__file__).with_name("train.py")),
        "incident_source_sha256_match": prov.get("incident_source_sha256") == sha(Path(__file__)),
    }
    if verify_official_source:
        validate_source()
        if sha(ROOT / "train.yaml") != PINS["train_yaml_sha256"]:
            raise ValueError("unexpected official train.yaml")
        provenance_checks["official_source_verified"] = True
        if not (provenance_checks["source_sha256_match"] and provenance_checks["train_yaml_sha256_match"]):
            raise ValueError("incident capture official source provenance mismatch")
    if not allow_code_drift and not provenance_checks["model_source_sha256_match"]:
        raise ValueError("research/official_lopt/models.py changed since capture (pass --allow-code-drift to override)")

    run_log_check = _verify_parent_run_logs(bundle_dir, manifest, manifest_sha256)
    return bundle_dir, manifest, snapshot, run_log_check, provenance_checks


def _reconstruct_official_episodes(
    snapshot: dict[str, Any],
    network: torch.nn.Module,
    device: torch.device,
) -> tuple[list[Any], dict[str, Any]]:
    from nedo.config import Material, PhysicsConfig, SolverConfig
    from nedo.model import ModelBuilder
    from nedo.solver.solver import Solver
    from nedo.state import BodyContact, ContactPairs, ContactPlanes, ContactSnapshot, Control, History, State
    from nedo.train.batch import cache_episode_trajectory
    from nedo.train.dataset import Sequence
    from nedo.train.pool import Episode

    cfg_dict = snapshot["config"]
    physics_cfg = PhysicsConfig(**cfg_dict["physics"])
    solver_base_cfg = SolverConfig(**cfg_dict["solver"])
    max_slot = max(int(s) for s in snapshot["selected"])
    episodes: list[Any] = [None] * (max_slot + 1)
    mass_per_slot: dict[str, Any] = {}
    mass_max_abs = 0.0
    mass_bit_exact = True

    builder_cache: dict[tuple[str, bool], Any] = {}
    for rec in snapshot["episodes"]:
        slot = int(rec["slot"])
        seq = Sequence(**rec["sequence"])
        key = (seq.garment, seq.pin_frames is not None)
        builder = builder_cache.get(key)
        if builder is None:
            builder = ModelBuilder(
                seq.rest.to(device),
                seq.faces.to(device),
                pinned=seq.pin_mask.to(device),
            )
            builder_cache[key] = builder

        material = Material(**rec["material"])
        model = builder.build(
            material,
            replace(physics_cfg, dt=seq.dt),
            filter_rings=solver_base_cfg.filter_rings,
        )
        captured_mass = rec["vertex_mass"].to(device)
        m_diff = _tensor_diff(captured_mass, model.vertex_mass)
        mass_per_slot[str(slot)] = m_diff
        if not m_diff["bit_exact"]:
            mass_bit_exact = False
        if m_diff["comparable"] and m_diff["max_abs"] is not None:
            mass_max_abs = max(mass_max_abs, m_diff["max_abs"])
        # Restore exact captured vertex_mass before constructing Solver/Energy.
        model.vertex_mass = captured_mass.clone()

        solver_cfg = replace(solver_base_cfg, iterations=int(rec["iterations"]))
        solver = Solver(model, network, seq.body_faces.to(device), config=solver_cfg)

        st_raw = rec["state"]
        hist_raw = st_raw["history"]
        history = (
            History(**{k: v.to(device) for k, v in hist_raw.items()})
            if hist_raw is not None
            else None
        )
        bc_raw = st_raw["body_contact"]
        if bc_raw is None:
            body_contact = None
        elif bc_raw["type"] == "BodyContact":
            body_contact = BodyContact(**{k: v.to(device) for k, v in bc_raw["fields"].items()})
        elif bc_raw["type"] == "ContactPlanes":
            body_contact = ContactPlanes(**{k: v.to(device) for k, v in bc_raw["fields"].items()})
        else:
            raise ValueError(f"unsupported body_contact type: {bc_raw['type']!r}")

        cs_raw = st_raw["collision_snapshot"]
        if cs_raw is None:
            collision_snapshot = None
        else:
            pairs = ContactPairs(**{k: v.to(device) for k, v in cs_raw["contacts"].items()})
            collision_snapshot = ContactSnapshot(cs_raw["reference"].to(device), pairs)

        state = State(
            positions=st_raw["positions"].to(device),
            velocity=st_raw["velocity"].to(device),
            previous_velocity=(
                None if st_raw["previous_velocity"] is None else st_raw["previous_velocity"].to(device)
            ),
            history=history,
            candidate=None if st_raw["candidate"] is None else st_raw["candidate"].to(device),
            inertial=None if st_raw["inertial"] is None else st_raw["inertial"].to(device),
            iteration=int(st_raw["iteration"]),
            frame=int(st_raw["frame"]),
            collision_snapshot=collision_snapshot,
            body_contact=body_contact,
        )
        ctrl_raw = rec["control"]
        control = Control(
            body_current=ctrl_raw["body_current"].to(device),
            body_next=ctrl_raw["body_next"].to(device),
            pin_targets=None if ctrl_raw["pin_targets"] is None else ctrl_raw["pin_targets"].to(device),
            attachment_targets=(
                None if ctrl_raw.get("attachment_targets") is None else ctrl_raw["attachment_targets"].to(device)
            ),
        )
        ep = Episode(seq, solver, state, control, bool(rec["cloth_contact"]))
        cache_episode_trajectory(ep)
        if rec["cached_grad"] is not None and rec["cached_grad_key"] is not None:
            ep._cache.grad = rec["cached_grad"].to(device)
            ep._cache.grad_key = (float(rec["cached_grad_key"][0]), float(rec["cached_grad_key"][1]))
        episodes[slot] = ep

    mass_drift = {
        "bit_exact": mass_bit_exact,
        "max_abs": mass_max_abs,
        "restored_exact_mass": True,
        "per_slot": mass_per_slot,
    }
    return episodes, mass_drift


def replay_incident(
    target: Path,
    *,
    execution: str = "live",
    strict_determinism: bool = False,
    allow_code_drift: bool = False,
) -> dict[str, Any]:
    """Offline standalone single-step replay of a captured first incident."""
    if execution not in ("live", "dynamic"):
        raise ValueError(f"unsupported execution mode: {execution!r}")
    if strict_determinism:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    try:
        import warp as wp

        wp.config.quiet = True
    except ImportError:
        pass

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    _, manifest, snapshot, run_log_check, provenance_checks = load_and_verify_bundle(
        target, allow_code_drift=allow_code_drift, verify_official_source=True
    )

    from research.official_lopt.train import _build_training_batch

    from nedo.config import resolve_device

    device = resolve_device()
    if strict_determinism:
        torch.use_deterministic_algorithms(True)

    network = build_model(manifest["arch"], **manifest["model_config"]).to(device).train()
    network.load_state_dict(snapshot["network"], strict=True)

    episodes, rebuilt_mass_drift = _reconstruct_official_episodes(snapshot, network, device)
    selected = [int(s) for s in manifest["selected"]]
    body_stiffness = float(manifest["body_stiffness"])
    cloth_stiffness = float(manifest["cloth_stiffness"])

    before = {slot: (episodes[slot], episodes[slot].state.frame, episodes[slot].state.iteration) for slot in selected}
    recomputed_exposure = Exposure().fingerprint(before)
    reconstructed_records = [_serialize_episode(slot, episodes[slot]) for slot in selected]
    reconstructed_net_state = {k: v.detach().cpu().clone() for k, v in network.state_dict().items()}
    recomputed_inputs = compute_input_digests(
        network_state=reconstructed_net_state,
        episode_records=reconstructed_records,
        exposure_sha256=recomputed_exposure,
        body_stiffness=body_stiffness,
        cloth_stiffness=cloth_stiffness,
    )
    expected_inputs = manifest["input_digests"]
    input_checks = {
        "step_matches": snapshot["step"] == manifest["step"] == manifest["recorded_event"]["step"],
        "selected_matches": snapshot["selected"] == manifest["selected"] == manifest["recorded_event"]["selected"],
        "exposure_sha256_matches": (
            recomputed_inputs["exposure_sha256"]
            == expected_inputs["exposure_sha256"]
            == manifest["recorded_event"]["exposure_sha256"]
        ),
        "weights_sha256_matches": recomputed_inputs["weights_sha256"] == expected_inputs["weights_sha256"],
        "state_sha256_matches": recomputed_inputs["state_sha256"] == expected_inputs["state_sha256"],
        "cached_grad_slots_match": (
            recomputed_inputs["cached_grad_active_slots"] == expected_inputs["cached_grad_active_slots"]
        ),
        "stiffness_matches": (
            float(snapshot["body_stiffness"]) == body_stiffness
            and float(snapshot["cloth_stiffness"]) == cloth_stiffness
            and float(snapshot["contact_scale"]) == float(manifest["contact_scale"])
        ),
    }
    input_checks["all_match"] = all(input_checks.values())
    if not input_checks["all_match"]:
        raise ValueError(f"reconstructed replay inputs failed verification: {input_checks}")

    batch = _build_training_batch(network)
    if execution == "live":
        completed, losses, finite = batch.iterate_and_backward(
            episodes,
            selected,
            body_stiffness=body_stiffness,
            cloth_stiffness=cloth_stiffness,
        )
    else:
        completed, losses, finite = batch._dynamic_iterate_and_backward(
            episodes,
            selected,
            body_stiffness=body_stiffness,
            cloth_stiffness=cloth_stiffness,
            static_grads=batch._ensure_static_grads(),
        )

    edge_checks: dict[int, dict[str, Any]] = {}
    if completed and finite:
        edge_checks = evaluate_bad_edges(
            episodes,
            completed,
            float(manifest["max_edge_ratio"]),
            float(manifest["max_bad_edge_fraction"]),
        )
    replayed_all_resets, replayed_incident_resets = classify_step_outcomes(
        selected, episodes, completed, bool(finite), edge_checks
    )
    replayed_param_grads = {
        name: param.grad.detach().cpu().clone()
        for name, param in network.named_parameters()
        if param.grad is not None
    }
    runtime_info = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }
    return evaluate_replay_comparison(
        manifest=manifest,
        snapshot=snapshot,
        input_checks=input_checks,
        replayed_completed=completed,
        replayed_losses=losses,
        replayed_finite=bool(finite),
        replayed_param_grads=replayed_param_grads,
        replayed_edge_stats=edge_checks,
        replayed_all_resets=replayed_all_resets,
        replayed_incident_resets=replayed_incident_resets,
        rebuilt_vertex_mass_drift=rebuilt_mass_drift,
        run_log_check=run_log_check,
        provenance_checks=provenance_checks,
        execution=execution,
        strict_determinism=strict_determinism,
        runtime_info=runtime_info,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "target",
        type=Path,
        help="Training run directory containing first_incident/ or the first_incident/ bundle directory itself.",
    )
    parser.add_argument("--out", type=Path, default=None, help="Optional path to write the JSON replay report.")
    parser.add_argument(
        "--execution",
        choices=("live", "dynamic"),
        default="live",
        help="Replay using the live TrainingBatch path (bucketed CUDA Graph + fallback) or dynamic eager/compiled path.",
    )
    parser.add_argument(
        "--strict-determinism",
        action="store_true",
        help="Enable torch.use_deterministic_algorithms(True) during offline replay.",
    )
    parser.add_argument(
        "--allow-code-drift",
        action="store_true",
        help="Allow replay when research/official_lopt/models.py has changed since capture.",
    )
    args = parser.parse_args()
    try:
        with contextlib.redirect_stdout(sys.stderr):
            report = replay_incident(
                args.target,
                execution=args.execution,
                strict_determinism=args.strict_determinism,
                allow_code_drift=args.allow_code_drift,
            )
    except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError, RuntimeError) as exc:
        parser.exit(2, f"incident replay invalid: {exc}\n")

    rendered = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.out is not None:
        if args.out.exists():
            parser.exit(2, f"incident replay invalid: refusing to overwrite existing {args.out}\n")
        _atomic_write_text(args.out, rendered)
    print(rendered, end="", flush=True)
    raise SystemExit(0 if report["reproduced"] else 1)


if __name__ == "__main__":
    main()
