#!/usr/bin/env python3
"""Controlled fixed-external-sample mechanistic training replay for Official NeDO.

Records an immutable training problem stream (from a pinned donor or cold-start
prepared frames) and replays it identically across candidate architectures
(official, equiv_v4, equiv_v5, etc.). Resets and model differences NEVER mutate
subsequent external samples.

This protocol is strictly a short-range mechanistic controlled replay mode.
It is NOT official closed-loop training and never replaces closed-loop or full
native rollout evaluation.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.official_lopt import prepared
from research.official_lopt.controlled_stream import (  # noqa: E402
    PROTOCOL,
    SAMPLING_MODE,
    STREAM_SCHEMA,
    STREAM_SOURCES,
    TRAINING_MODE,
    TRAINING_SCHEMA,
    ControlledAccounting,
    audit_runs,
    episode_digest,
    frame_digest,
    hash_tensors,
    live_episode_fingerprints,
    problem_digest,
    resolve_stream_manifest,
    sequence_exposure_digest,
    step_digests_hash,
    step_exposure_digest,
    validate_stream_manifest,
    verify_stream_payload,
)
from research.official_lopt.models import build_model, count_params  # noqa: E402
from research.official_lopt.protocol import PINS, ROOT, parse, sha, validate_source  # noqa: E402
from research.official_lopt.recipe import POST_RMS_ARCHES
from research.official_lopt.sampling import scheduled_slots, training_inputs  # noqa: E402
from research.official_lopt.train import (  # noqa: E402
    _build_optimizers,
    _build_training_batch,
    _configure_curriculum,
    _measure_peak,
    _update_ema,
)

OFFICIAL_ROOT = ROOT
OFFICIAL_CKPT = OFFICIAL_ROOT / "checkpoints" / "2026-12-08.pt"
SUPPORTED_ARCHES = (
    "official",
    "local_scale_gnn",
    "equiv_opt",
    "equiv_multihop",
    "equiv_v2",
    "equiv_v3",
    *POST_RMS_ARCHES,
)


def _ensure_official_import() -> None:
    off_s = str(OFFICIAL_ROOT)
    if off_s in sys.path:
        sys.path.remove(off_s)
    sys.path.insert(0, off_s)


def _cpu_clone(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().cpu().contiguous().clone()


def _cpu_clone_optional(tensor: torch.Tensor | None) -> torch.Tensor | None:
    if tensor is None:
        return None
    return _cpu_clone(tensor)


def _write_json_exclusive(path: Path, payload: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
        handle.write("\n")


def _check_fresh_out(out: Path, names: tuple[str, ...]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    if any((out / name).exists() for name in names) or any(out.glob("weights_*.pt")):
        raise ValueError(f"output directory must be fresh: {out}")


def build_model_config(
    arch: str,
    *,
    width: int = 48,
    depth: int = 2,
    n_vecs: int = 8,
    mlp_mult: int = 3,
    local_scale_mode: str = "centered",
    no_two_hop: bool = False,
    local_scale_cap: float = 2.0,
    dir_cap: float = 1.0,
    post_rms: bool = False,
) -> dict[str, Any]:
    """Construct model_config matching research.official_lopt.train conventions."""
    if arch not in SUPPORTED_ARCHES:
        raise ValueError(f"unsupported architecture: {arch!r}")
    if post_rms and (arch not in POST_RMS_ARCHES or local_scale_mode == "none"):
        raise ValueError("--post-rms requires a supported equivariant model with local scaling")
    if arch == "official":
        return {"width": width, "depth": depth, "initial_scale": 1e-4}
    if arch == "local_scale_gnn":
        return {
            "width": width,
            "depth": depth,
            "mlp_mult": mlp_mult,
            "local_scale_cap": local_scale_cap,
            "dir_cap": dir_cap,
            "initial_scale": 1e-4,
        }
    if arch in ("equiv_v2", "equiv_v3", *POST_RMS_ARCHES):
        cfg: dict[str, Any] = {
            "width": width,
            "n_vecs": n_vecs,
            "depth": depth,
            "two_hop": not no_two_hop,
            "local_scale_mode": local_scale_mode,
            "local_scale_cap": local_scale_cap,
            "dir_cap": dir_cap,
            "initial_scale": 1e-4,
        }
        if arch in POST_RMS_ARCHES and post_rms:
            cfg["post_rms"] = True
        return cfg
    return {
        "width": width,
        "n_vecs": n_vecs,
        "depth": depth,
        "local_scale_cap": local_scale_cap,
        "dir_cap": dir_cap,
        "initial_scale": 1e-4,
    }


def _check_bad_edges(
    episode: Any, proposal: torch.Tensor, *, max_edge_ratio: float, max_bad_edge_fraction: float
) -> bool:
    ratios = episode.solver.model.edge_ratios(proposal[None])
    bad_fraction = float((ratios > max_edge_ratio).float().mean().item())
    return bad_fraction > max_bad_edge_fraction


def _save_controlled_weights(
    out: Path,
    *,
    arch: str,
    model_config: dict[str, Any],
    curriculum: str,
    step: int,
    network: torch.nn.Module,
    ema_net: torch.nn.Module,
    provenance: dict[str, Any],
    cfg_dict: dict[str, Any],
    ema_decay: float,
) -> Path:
    for label, model in (("online", network), ("ema", ema_net)):
        if not torch.stack([torch.isfinite(t).all() for t in model.state_dict().values()]).all():
            raise FloatingPointError(f"step {step}: nonfinite {label} checkpoint")
    payload = {
        "provenance": provenance,
        "protocol": PROTOCOL,
        "training_mode": TRAINING_MODE,
        "closed_loop": False,
        "official_closed_loop_equivalent": False,
        "arch": arch,
        "model_config": model_config,
        "curriculum": curriculum,
        "step": step,
        "config": cfg_dict,
        "ema_decay": ema_decay,
        "network": {k: v.detach().cpu() for k, v in network.state_dict().items()},
        "state_dict": {k: v.detach().cpu() for k, v in network.state_dict().items()},
        "ema_state_dict": {k: v.detach().cpu() for k, v in ema_net.state_dict().items()},
        "n_params": count_params(network),
    }
    w_path = out / f"weights_{step:06d}.pt"
    tmp = w_path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(w_path)
    latest_tmp = (out / "weights_latest.pt").with_suffix(".pt.tmp")
    torch.save(payload, latest_tmp)
    latest_tmp.replace(out / "weights_latest.pt")
    return w_path


def record_stream(
    out: Path,
    *,
    steps: int,
    seed: int = 317,
    curriculum: str = "official",
    source: str = "donor",
    schedule_steps: int | None = None,
    lr: float = 1.5e-4,
    min_lr: float = 5e-6,
    pool_size: int | None = None,
    batch_size: int | None = None,
) -> dict[str, Any]:
    """Record an immutable frozen external training problem stream from pinned official assets."""
    if source not in STREAM_SOURCES:
        raise ValueError(f"unsupported stream source: {source!r}")
    if steps < 1:
        raise ValueError("steps must be a positive integer")
    sched_steps = steps if schedule_steps is None else schedule_steps
    if sched_steps < steps:
        raise ValueError("schedule_steps must be >= steps")
    _check_fresh_out(out, ("stream_manifest.json", "stream.pt"))

    _ensure_official_import()
    validate_source()
    if sha(OFFICIAL_ROOT / "train.yaml") != PINS["train_yaml_sha256"]:
        raise ValueError("unexpected official train.yaml")

    from research.official_lopt.eval_official import _load_model

    from nedo.config import resolve_device
    from nedo.nn.network import LearnedOptimizer
    from nedo.train import load_train_config
    from nedo.train.batch import TrainingBatch
    from nedo.train.pool import EpisodePool
    from nedo.train.runner import contact_scale

    cfg = load_train_config(OFFICIAL_ROOT / "train.yaml")
    cfg = replace(cfg, seed=seed)
    cfg = _configure_curriculum(cfg, curriculum, sched_steps, lr, min_lr)
    if pool_size is not None or batch_size is not None:
        new_pool = cfg.train.pool_size if pool_size is None else pool_size
        new_batch = cfg.train.batch_size if batch_size is None else batch_size
        if not 0 < new_batch <= new_pool:
            raise ValueError("expected 0 < batch_size <= pool_size")
        cfg = replace(cfg, train=replace(cfg.train, pool_size=new_pool, batch_size=new_batch))

    device = resolve_device()
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)

    donor_weights_sha: str | None = None
    donor_arch: str | None = None
    if source == "donor":
        donor_net, donor_meta = _load_model(OFFICIAL_CKPT, device, "online")
        if donor_meta["checkpoint_sha256"] != PINS["release_sha256"]:
            raise ValueError("donor checkpoint does not match pinned release")
        donor_net.eval()
        donor_weights_sha = donor_meta["checkpoint_sha256"]
        donor_arch = donor_meta["arch"]
        pool_net = donor_net
        batch: Any = TrainingBatch(donor_net)
    else:
        pool_net = LearnedOptimizer(**asdict(cfg.network)).to(device).eval()
        batch = None

    provenance = {
        "source_sha256": PINS["source_sha256"],
        "train_yaml_sha256": PINS["train_yaml_sha256"],
        "data_sha256": training_inputs(cfg.data),
        "recorder_sha256": sha(Path(__file__)),
        "stream_code_sha256": sha(Path(__file__).with_name("controlled_stream.py")),
        "donor_weights_sha256": donor_weights_sha,
        "donor_arch": donor_arch,
    }

    pool = EpisodePool(cfg, pool_net, device, generator, step=0)
    garments: dict[str, dict[str, torch.Tensor]] = {}
    episodes_store: dict[int, dict[str, Any]] = {}
    frames_store: dict[str, dict[str, Any]] = {}
    seq_to_ep: dict[int, tuple[Any, int]] = {}
    step_items: list[dict[str, Any]] = []
    steps_index: list[dict[str, Any]] = []
    exposures: list[str] = []
    nonzero_history_items = 0
    total_items = 0

    for step in range(1, steps + 1):
        scale = float(contact_scale(cfg, step))
        body_k = float(cfg.physics.body_contact_stiffness * scale)
        cloth_k = float(cfg.physics.cloth_contact_stiffness * scale)
        selected = scheduled_slots(seed, step, len(pool.episodes), cfg.train.batch_size)

        items: list[dict[str, Any]] = []
        ep_shas: list[str] = []
        prob_shas: list[str] = []
        garment_names: list[str] = []
        ep_ids: list[int] = []
        frame_nums: list[int] = []
        iter_nums: list[int] = []
        budgets: list[int] = []

        for slot in selected:
            ep = pool.episodes[slot]
            seq = ep.sequence
            state = ep.state
            if state.candidate is None or state.inertial is None or state.history is None:
                raise RuntimeError(f"step {step} slot {slot}: episode is not prepared")

            if seq.garment not in garments:
                garments[seq.garment] = {
                    "rest": _cpu_clone(seq.rest),
                    "faces": _cpu_clone(seq.faces),
                    "body_faces": _cpu_clone(seq.body_faces),
                    "pin_mask": _cpu_clone(seq.pin_mask),
                }

            cached_ep = seq_to_ep.get(id(seq))
            if cached_ep is not None and cached_ep[0] is seq:
                ep_id = cached_ep[1]
                ep_sha = episodes_store[ep_id]["episode_sha256"]
            else:
                ep_id = len(episodes_store)
                g_static = garments[seq.garment]
                init_pos = _cpu_clone(seq.initial_positions)
                body_frames = _cpu_clone(seq.body_frames)
                pin_frames = _cpu_clone_optional(seq.pin_frames)
                mat_dict = asdict(ep.solver.model.material)
                ep_sha = episode_digest(
                    garment=seq.garment,
                    rest=g_static["rest"],
                    faces=g_static["faces"],
                    initial_positions=init_pos,
                    body_frames=body_frames,
                    body_faces=g_static["body_faces"],
                    pin_mask=g_static["pin_mask"],
                    pin_frames=pin_frames,
                    dt=float(seq.dt),
                    material=mat_dict,
                    cloth_contact=bool(ep.cloth_contact),
                    iterations=int(ep.solver.config.iterations),
                )
                episodes_store[ep_id] = {
                    "garment": seq.garment,
                    "initial_positions": init_pos,
                    "body_frames": body_frames,
                    "pin_frames": pin_frames,
                    "dt": float(seq.dt),
                    "material": mat_dict,
                    "cloth_contact": bool(ep.cloth_contact),
                    "iterations": int(ep.solver.config.iterations),
                    "episode_sha256": ep_sha,
                }
                seq_to_ep[id(seq)] = (seq, ep_id)

            frame_idx = int(state.frame)
            iter_idx = int(state.iteration)
            budget = int(ep.solver.config.iterations)
            frame_key = f"{ep_id}:{frame_idx}"
            if frame_key not in frames_store:
                pos = _cpu_clone(state.positions)
                vel = _cpu_clone(state.velocity)
                prev_vel = _cpu_clone_optional(state.previous_velocity)
                inertial = _cpu_clone(state.inertial)
                physics = prepared.freeze_frame(ep)
                fr_sha = frame_digest(
                    physics=physics,
                    episode_sha256=ep_sha,
                    frame=frame_idx,
                    positions=pos,
                    velocity=vel,
                    previous_velocity=prev_vel,
                    inertial=inertial,
                )
                frames_store[frame_key] = {
                    "episode_id": ep_id,
                    "frame": frame_idx,
                    "positions": pos,
                    "velocity": vel,
                    "previous_velocity": prev_vel,
                    "inertial": inertial,
                    "frame_sha256": fr_sha,
                    "physics": physics,
                }
            else:
                fr_sha = frames_store[frame_key]["frame_sha256"]

            cand = _cpu_clone(state.candidate)
            last_g = _cpu_clone(state.history.last_gradient)
            last_u = _cpu_clone(state.history.last_update)
            log_s = _cpu_clone(state.history.log_scale)
            if float(last_u.abs().max().item()) > 0.0 and float(last_g.abs().max().item()) > 0.0:
                nonzero_history_items += 1
            total_items += 1

            prob_sha = problem_digest(
                episode_sha256=ep_sha,
                frame_sha256=fr_sha,
                frame=frame_idx,
                iteration=iter_idx,
                candidate=cand,
                last_gradient=last_g,
                last_update=last_u,
                log_scale=log_s,
            )
            items.append(
                {
                    "slot": int(slot),
                    "episode_id": ep_id,
                    "garment": seq.garment,
                    "frame": frame_idx,
                    "iteration": iter_idx,
                    "budget": budget,
                    "candidate": cand,
                    "last_gradient": last_g,
                    "last_update": last_u,
                    "log_scale": log_s,
                    "problem_sha256": prob_sha,
                }
            )
            ep_shas.append(ep_sha)
            prob_shas.append(prob_sha)
            garment_names.append(seq.garment)
            ep_ids.append(ep_id)
            frame_nums.append(frame_idx)
            iter_nums.append(iter_idx)
            budgets.append(budget)

        seq_exp = sequence_exposure_digest(selected, ep_shas, frame_nums, iter_nums)
        step_exp = step_exposure_digest(
            selected,
            prob_shas,
            contact_scale=scale,
            body_stiffness=body_k,
            cloth_stiffness=cloth_k,
        )
        exposures.append(step_exp)
        step_items.append(
            {
                "step": step,
                "selected": selected,
                "contact_scale": scale,
                "body_stiffness": body_k,
                "cloth_stiffness": cloth_k,
                "items": items,
                "sequence_exposure_sha256": seq_exp,
                "exposure_sha256": step_exp,
            }
        )
        steps_index.append(
            {
                "step": step,
                "selected": selected,
                "contact_scale": scale,
                "body_stiffness": body_k,
                "cloth_stiffness": cloth_k,
                "garments": garment_names,
                "episode_ids": ep_ids,
                "frames": frame_nums,
                "iterations": iter_nums,
                "budgets": budgets,
                "problem_sha256s": prob_shas,
                "sequence_exposure_sha256": seq_exp,
                "exposure_sha256": step_exp,
            }
        )

        # Advance the recording pool to produce the next step's external problems.
        if source == "donor":
            with torch.no_grad():
                completed = batch.iterate(
                    pool.episodes,
                    selected,
                    body_stiffness=body_k,
                    cloth_stiffness=cloth_k,
                )
            accepted_ids = {idx for idx, _ in completed}
            for idx in selected:
                if idx not in accepted_ids:
                    pool.reset(idx, step)
            if completed:
                pool.accept_many(completed, step)
            pool.prepare_pending()
        else:
            for idx in selected:
                pool.reset(idx, step)
            pool.prepare_pending()

    payload = {
        "schema": STREAM_SCHEMA,
        "source": source,
        "seed": seed,
        "curriculum": curriculum,
        "steps": steps,
        "schedule_steps": sched_steps,
        "pool_size": cfg.train.pool_size,
        "batch_size": cfg.train.batch_size,
        "config": cfg.to_dict(),
        "provenance": provenance,
        "garments": garments,
        "episodes": episodes_store,
        "frames": frames_store,
        "step_items": step_items,
    }
    stream_path = out / "stream.pt"
    tmp_stream = stream_path.with_suffix(".pt.tmp")
    torch.save(payload, tmp_stream)
    tmp_stream.replace(stream_path)
    stream_sha = sha(stream_path)

    manifest = {
        "schema": STREAM_SCHEMA,
        "closed_loop": False,
        "official_closed_loop_equivalent": False,
        "source": source,
        "seed": seed,
        "curriculum": curriculum,
        "steps": steps,
        "schedule_steps": sched_steps,
        "pool_size": cfg.train.pool_size,
        "batch_size": cfg.train.batch_size,
        "config": cfg.to_dict(),
        "provenance": provenance,
        "stream_file": stream_path.name,
        "stream_sha256": stream_sha,
        "unique_garments": len(garments),
        "unique_episodes": len(episodes_store),
        "unique_frames": len(frames_store),
        "nonzero_history_items": nonzero_history_items,
        "total_items": total_items,
        "step_digests_sha256": step_digests_hash(exposures),
        "steps_index": steps_index,
    }
    validate_stream_manifest(manifest, manifest_dir=out, verify_stream_bytes=True)
    verify_stream_payload(payload, manifest)
    manifest_path = out / "stream_manifest.json"
    _write_json_exclusive(manifest_path, manifest)
    return {
        "event": "stream_recorded",
        "manifest": str(manifest_path),
        "manifest_sha256": sha(manifest_path),
        "stream_sha256": stream_sha,
        "step_digests_sha256": manifest["step_digests_sha256"],
        "source": source,
        "steps": steps,
        "unique_garments": len(garments),
        "unique_episodes": len(episodes_store),
        "unique_frames": len(frames_store),
        "nonzero_history_items": nonzero_history_items,
        "total_items": total_items,
    }


class FrozenStreamReplayer:
    """Materialize immutable frozen-stream batches onto a device without cross-step state drift."""

    def __init__(
        self,
        manifest: dict[str, Any],
        payload: dict[str, Any],
        cfg: Any,
        network: torch.nn.Module,
        device: torch.device,
    ) -> None:
        from nedo.model import Material, ModelBuilder
        from nedo.solver.solver import Solver
        from nedo.state import History, State
        from nedo.train.batch import cache_episode_trajectory
        from nedo.train.dataset import Sequence
        from nedo.train.pool import Episode, control_at

        self._Material = Material
        self._ModelBuilder = ModelBuilder
        self._Solver = Solver
        self._History = History
        self._State = State
        self._Sequence = Sequence
        self._Episode = Episode
        self._control_at = control_at
        self._cache_episode_trajectory = cache_episode_trajectory

        self.manifest = manifest
        self.payload = payload
        self.cfg = cfg
        self.network = network
        self.device = device
        self.pool_size = int(manifest["pool_size"])
        self.batch_size = int(manifest["batch_size"])

        self._builder_cache: dict[tuple[str, bool], Any] = {}
        self._graph_cache: dict[tuple[str, bool], Any] = {}
        self._pin_cache: dict[tuple[str, bool], Any] = {}
        self._sequence_cache: dict[int, Any] = {}
        self._solver_cache: dict[int, Any] = {}
        self._frame_contact_cache: dict[str, tuple[Any, Any, Any]] = {}
        self.episode_digest_cache: dict[int, tuple[Any, str]] = {}

    def _get_sequence_and_solver(self, ep_id: int) -> tuple[Any, Any, bool]:
        if ep_id in self._sequence_cache:
            return (
                self._sequence_cache[ep_id],
                self._solver_cache[ep_id],
                bool(self.payload["episodes"][ep_id]["cloth_contact"]),
            )
        ep_data = self.payload["episodes"][ep_id]
        g_data = self.payload["garments"][ep_data["garment"]]
        seq = self._Sequence(
            rest=g_data["rest"].to(self.device),
            faces=g_data["faces"].to(self.device),
            initial_positions=ep_data["initial_positions"].to(self.device),
            body_frames=ep_data["body_frames"].to(self.device),
            body_faces=g_data["body_faces"].to(self.device),
            pin_mask=g_data["pin_mask"].to(self.device),
            pin_frames=None if ep_data["pin_frames"] is None else ep_data["pin_frames"].to(self.device),
            dt=float(ep_data["dt"]),
            garment=ep_data["garment"],
        )
        key = (seq.garment, seq.pin_frames is not None)
        builder = self._builder_cache.get(key)
        if builder is None:
            builder = self._ModelBuilder(seq.rest, seq.faces, pinned=seq.pin_mask)
            self._builder_cache[key] = builder
        material = self._Material(**ep_data["material"])
        model = builder.build(
            material,
            replace(self.cfg.physics, dt=seq.dt),
            filter_rings=self.cfg.solver.filter_rings,
        )
        model.vertex_mass = self.payload["frames"][f"{ep_id}:0"]["physics"]["mass"].to(self.device).clone()
        solver_cfg = replace(self.cfg.solver, iterations=int(ep_data["iterations"]))
        cached_graph = self._graph_cache.get(key)
        cached_pins = self._pin_cache.get(key)
        solver = self._Solver(
            model,
            self.network,
            seq.body_faces,
            config=solver_cfg,
            graph=cached_graph,
            pin_indices=cached_pins,
        )
        if cached_graph is None:
            self._graph_cache[key] = solver.graph
        if cached_pins is None:
            self._pin_cache[key] = solver.pin_indices
        self._sequence_cache[ep_id] = seq
        self._solver_cache[ep_id] = solver
        self.episode_digest_cache[id(seq)] = (seq, ep_data["episode_sha256"])
        return seq, solver, bool(ep_data["cloth_contact"])

    def _get_frame_contacts(self, ep_id: int, frame: int, seq: Any) -> tuple[Any, Any, Any]:
        frame_key = f"{ep_id}:{frame}"
        cached = self._frame_contact_cache.get(frame_key)
        if cached is not None:
            return cached
        fr = self.payload["frames"][frame_key]
        control = self._control_at(seq, frame, self.device)
        body_contact, collision_snapshot = prepared.unpack_contacts(fr["physics"], self.device)
        cached = (control, body_contact, collision_snapshot)
        self._frame_contact_cache[frame_key] = cached
        return cached

    def materialize_step(
        self, step: int
    ) -> tuple[list[Any], list[int], dict[int, tuple[Any, int, int]], dict[str, Any]]:
        """Build fresh live Episode instances for a single step without retaining any prior step state."""
        step_row = self.payload["step_items"][step - 1]
        if step_row["step"] != step:
            raise ValueError(f"step index mismatch in stream payload: expected {step}, got {step_row['step']}")
        episodes: list[Any] = [None] * self.pool_size
        selected = list(step_row["selected"])
        before: dict[int, tuple[Any, int, int]] = {}
        for item in step_row["items"]:
            slot = int(item["slot"])
            ep_id = int(item["episode_id"])
            frame = int(item["frame"])
            iteration = int(item["iteration"])
            seq, solver, cloth_contact = self._get_sequence_and_solver(ep_id)
            control, body_contact, collision_snapshot = self._get_frame_contacts(ep_id, frame, seq)
            fr = self.payload["frames"][f"{ep_id}:{frame}"]
            history = self._History(
                item["last_gradient"].to(self.device).clone(),
                item["last_update"].to(self.device).clone(),
                item["log_scale"].to(self.device).clone(),
            )
            state = self._State(
                positions=fr["positions"].to(self.device).clone(),
                velocity=fr["velocity"].to(self.device).clone(),
                previous_velocity=(
                    None if fr["previous_velocity"] is None else fr["previous_velocity"].to(self.device).clone()
                ),
                frame=frame,
                iteration=iteration,
                candidate=item["candidate"].to(self.device).clone(),
                inertial=fr["inertial"].to(self.device).clone(),
                history=history,
            )
            state.body_contact = body_contact
            state.collision_snapshot = collision_snapshot
            episode = self._Episode(seq, solver, state, control, cloth_contact)
            self._cache_episode_trajectory(episode)
            episode._cache.clear_gradient()
            episodes[slot] = episode
            before[slot] = (episode, frame, iteration)
        return episodes, selected, before, step_row


def run_controlled_loop(
    *,
    out: Path,
    arch: str,
    model_config: dict[str, Any],
    curriculum: str,
    seed: int,
    total_steps: int,
    lr: float,
    min_lr: float,
    ema_decay: float,
    log_every: int,
    save_every: int,
    cfg_dict: dict[str, Any],
    max_edge_ratio: float,
    max_bad_edge_fraction: float,
    lr_fn: Any,
    manifest_path: Path,
    manifest_sha256: str,
    manifest: dict[str, Any],
    provenance: dict[str, Any],
    network: torch.nn.Module,
    ema_net: torch.nn.Module,
    optimizers: dict[str, torch.optim.Optimizer],
    optim: Any,
    batch: Any,
    replayer: Any,
    device: torch.device,
    gpu_name: str,
    registered: bool = False,
) -> dict[str, Any]:
    """Execute the controlled replay training loop on a pre-verified frozen stream."""
    if not 1 <= total_steps <= manifest["steps"]:
        raise ValueError(f"total_steps ({total_steps}) must be in [1, {manifest['steps']}]")
    _check_fresh_out(out, ("meta.json", "train.jsonl", "attempts.jsonl", "summary.json"))

    expected_steps = manifest["steps_index"][:total_steps]
    slice_digests_sha = step_digests_hash([row["exposure_sha256"] for row in expected_steps])

    ema_params: list[torch.Tensor] = list(ema_net.parameters())
    src_params: list[torch.Tensor] = list(network.parameters())
    names = {id(t): name for name, t in network.named_parameters()}
    initial_weights_sha = hash_tensors(*src_params)

    started = time.monotonic()
    meta: dict[str, Any] = {
        "event": "start",
        "schema": TRAINING_SCHEMA,
        "protocol": PROTOCOL,
        "training_mode": TRAINING_MODE,
        "closed_loop": False,
        "official_closed_loop_equivalent": False,
        "sampling": SAMPLING_MODE,
        "stream_manifest": str(manifest_path.resolve()),
        "stream_manifest_sha256": manifest_sha256,
        "stream_sha256": manifest["stream_sha256"],
        "stream_source": manifest["source"],
        "stream_steps_total": manifest["steps"],
        "step_digests_sha256": slice_digests_sha,
        **provenance,
        "config": cfg_dict,
        "seed": seed,
        "lr": lr,
        "min_lr": min_lr,
        "ema_decay": ema_decay,
        "log_every": log_every,
        "save_every": save_every,
        "batch_size": manifest["batch_size"],
        "pool_size": manifest["pool_size"],
        "optimizer_parameters": {
            kind: [names[id(t)] for group in opt.param_groups for t in group["params"]]
            for kind, opt in optimizers.items()
        },
        "arch": arch,
        "model_config": model_config,
        "curriculum": curriculum,
        "parameters": count_params(network),
        "device": str(device),
        "gpu_name": gpu_name,
        "step": 0,
        "total_steps": total_steps,
        "initial_weights_sha256": initial_weights_sha,
    }
    if registered:
        from research.official_lopt import recipe, study

        meta["runtime"] = study.runtime()
        study.check_runtime(meta["runtime"])
        arm = dict(arch=arch, post_rms=model_config.get("post_rms", False))
        recipe.check_meta(json.loads(json.dumps(meta)), arm, seed, total_steps, meta)
    print(json.dumps(meta, allow_nan=False), flush=True)
    _write_json_exclusive(out / "meta.json", meta)

    book = ControlledAccounting(meta)
    ep_cache = getattr(replayer, "episode_digest_cache", None)
    with (
        (out / "attempts.jsonl").open("x", encoding="utf-8") as attempts,
        (out / "train.jsonl").open("x", encoding="utf-8") as windows,
    ):
        for step in range(1, total_steps + 1):
            rate = float(lr_fn(step))
            optim.set_lr(rate)

            episodes, selected, before, step_row = replayer.materialize_step(step)
            ref = expected_steps[step - 1]
            scale = float(step_row["contact_scale"])
            body_k = float(step_row["body_stiffness"])
            cloth_k = float(step_row["cloth_stiffness"])

            live = live_episode_fingerprints(
                before,
                contact_scale=scale,
                body_stiffness=body_k,
                cloth_stiffness=cloth_k,
                episode_cache=ep_cache,
            )
            if (
                live["selected"] != ref["selected"]
                or live["problem_sha256s"] != ref["problem_sha256s"]
                or live["sequence_exposure_sha256"] != ref["sequence_exposure_sha256"]
                or live["exposure_sha256"] != ref["exposure_sha256"]
            ):
                raise ValueError(f"step {step}: live materialized batch diverged from frozen stream manifest")

            completed, losses, finite = batch.iterate_and_backward(
                episodes,
                selected,
                body_stiffness=body_k,
                cloth_stiffness=cloth_k,
            )
            ids = [index for index, _ in completed]
            values = losses.detach().tolist() if losses is not None else []
            energy_map = dict(zip(ids, values, strict=True))
            if len(energy_map) != len(ids) or not energy_map.keys() <= before.keys():
                raise ValueError(f"step {step}: unexpected completed episode IDs")

            reasons: dict[str, str] = {}
            for slot in selected:
                if slot not in energy_map:
                    reasons[str(slot)] = "invalid_proposal"

            gradients = [p.grad for p in src_params if p.grad is not None]
            grad_norm: float | None = None
            optimizer_stepped = False
            param_delta_l2 = 0.0

            if completed and finite:
                if not gradients:
                    raise RuntimeError(f"step {step}: optimizer has no gradients")
                with torch.no_grad():
                    raw_gn = float(
                        torch.stack([g.detach().double().square().sum() for g in gradients]).sum().sqrt().item()
                    )
                    grad_norm = raw_gn / len(selected)
                    prev_params = [p.detach().clone() for p in src_params]
                optim.step(gradients, len(selected))
                _update_ema(ema_params, src_params, ema_decay)
                optimizer_stepped = True
                with torch.no_grad():
                    param_delta_l2 = float(
                        torch.stack(
                            [
                                (p.detach() - q).double().square().sum()
                                for p, q in zip(src_params, prev_params, strict=True)
                            ]
                        )
                        .sum()
                        .sqrt()
                        .item()
                    )
                for slot, result in completed:
                    if _check_bad_edges(
                        before[slot][0],
                        result.positions,
                        max_edge_ratio=max_edge_ratio,
                        max_bad_edge_fraction=max_bad_edge_fraction,
                    ):
                        reasons[str(slot)] = "bad_edges"
            elif not finite:
                for slot, _ in completed:
                    reasons[str(slot)] = "nonfinite_gradient"

            def _ctx(slot_id: int, snapshot: dict[int, tuple[Any, int, int]] = before) -> list[Any]:
                ep, frame_i, iter_i = snapshot[slot_id]
                return [slot_id, ep.sequence.garment, frame_i, iter_i, ep.solver.config.iterations]

            peak_slot = max(energy_map, key=energy_map.__getitem__) if energy_map else None
            ordered_reasons = {str(s): reasons[str(s)] for s in selected if str(s) in reasons}
            event: dict[str, Any] = {
                "step": step,
                "selected": list(selected),
                "exposure_sha256": live["exposure_sha256"],
                "sequence_exposure_sha256": live["sequence_exposure_sha256"],
                "problem_sha256s": live["problem_sha256s"],
                "proposal_energy": [energy_map.get(s) for s in selected],
                "finite_gradient": bool(finite),
                "grad_norm": grad_norm,
                "optimizer_stepped": optimizer_stepped,
                "param_delta_l2": param_delta_l2,
                "reset": ordered_reasons,
                "stream_mutated": False,
                "peak": _ctx(peak_slot) if peak_slot is not None else None,
                "anomalies": [_ctx(int(s)) for s in ordered_reasons],
            }
            _measure_peak(event, book.window_peak, completed, before)
            attempts.write(json.dumps(event, separators=(",", ":"), allow_nan=False) + "\n")
            book.add(event)
            if event["anomalies"] or step % save_every == 0:
                attempts.flush()

            if step == 1 or step % log_every == 0 or step == total_steps:
                elapsed = time.monotonic() - started
                row = {
                    **book.close_window(),
                    "lr": rate,
                    "contact_scale": round(scale, 5),
                    "steps_per_s": round(step / max(elapsed, 1e-3), 1),
                    "seconds": round(elapsed, 2),
                }
                attempts.flush()
                line = json.dumps(row, allow_nan=False)
                windows.write(line + "\n")
                windows.flush()
                print(line, flush=True)

            if step % save_every == 0 or step == total_steps:
                _save_controlled_weights(
                    out,
                    arch=arch,
                    model_config=model_config,
                    curriculum=curriculum,
                    step=step,
                    network=network,
                    ema_net=ema_net,
                    provenance={
                        **provenance,
                        "sampling": SAMPLING_MODE,
                        "protocol": PROTOCOL,
                        "training_mode": TRAINING_MODE,
                        "closed_loop": False,
                        "official_closed_loop_equivalent": False,
                        "stream_manifest_sha256": manifest_sha256,
                        "stream_sha256": manifest["stream_sha256"],
                    },
                    cfg_dict=cfg_dict,
                    ema_decay=ema_decay,
                )

    final_weights_tensor_sha = hash_tensors(*src_params)
    weights_name = f"weights_{total_steps:06d}.pt"
    summary: dict[str, Any] = {
        "arch": arch,
        "model_config": model_config,
        "curriculum": curriculum,
        "parameters": count_params(network),
        **book.summary(final_weights_tensor_sha256=final_weights_tensor_sha),
        "sha256": {name: sha(out / name) for name in ("meta.json", "attempts.jsonl", "train.jsonl", weights_name)},
        "seconds": round(time.monotonic() - started, 2),
        "weights_latest": str(out / "weights_latest.pt"),
    }
    _write_json_exclusive(out / "summary.json", summary)
    print(json.dumps({"event": "execution_complete", **summary}, allow_nan=False), flush=True)
    return summary


def run_controlled_train(
    *,
    stream: Path,
    arch: str,
    out: Path,
    steps: int | None = None,
    seed: int = 317,
    width: int = 48,
    depth: int = 2,
    n_vecs: int = 8,
    mlp_mult: int = 3,
    local_scale_mode: str = "centered",
    no_two_hop: bool = False,
    local_scale_cap: float = 2.0,
    dir_cap: float = 1.0,
    post_rms: bool = False,
    lr: float = 1.5e-4,
    min_lr: float = 5e-6,
    ema_decay: float = 0.998,
    log_every: int = 16,
    save_every: int = 64,
    eager: bool = False,
    registered_stream: str | None = None,
) -> dict[str, Any]:
    """Run controlled fixed-external-sample training against pinned official NeDO assets."""
    if min(log_every, save_every) <= 0 or not 0.0 <= ema_decay < 1.0:
        raise ValueError("expected positive log_every/save_every and 0 <= ema_decay < 1")

    manifest_path = resolve_stream_manifest(stream)
    raw_manifest = manifest_path.read_bytes()
    import hashlib

    manifest_sha = hashlib.sha256(raw_manifest).hexdigest()
    if registered_stream is not None and (manifest_sha != registered_stream or eager):
        raise ValueError("registered stream or execution mode changed")
    manifest = validate_stream_manifest(
        parse(raw_manifest),
        manifest_dir=manifest_path.parent,
        verify_stream_bytes=True,
    )
    stream_path = manifest_path.parent / manifest["stream_file"]
    payload = torch.load(stream_path, map_location="cpu", weights_only=True)
    verify_stream_payload(payload, manifest)

    total_steps = manifest["steps"] if steps is None else steps
    if not 1 <= total_steps <= manifest["steps"]:
        raise ValueError(f"steps ({total_steps}) must be in [1, {manifest['steps']}]")

    _ensure_official_import()
    validate_source()
    if sha(OFFICIAL_ROOT / "train.yaml") != PINS["train_yaml_sha256"]:
        raise ValueError("unexpected official train.yaml")

    from nedo.config import resolve_device
    from nedo.train import load_train_config
    from nedo.train.runner import GraphedOptimizers, build_optimizers, learning_rate

    cfg = load_train_config(OFFICIAL_ROOT / "train.yaml")
    curriculum = manifest["curriculum"]
    cfg = replace(cfg, seed=seed)
    cfg = _configure_curriculum(cfg, curriculum, total_steps, lr, min_lr)
    cfg = replace(
        cfg,
        train=replace(cfg.train, pool_size=manifest["pool_size"], batch_size=manifest["batch_size"]),
    )

    model_cfg = build_model_config(
        arch,
        width=width,
        depth=depth,
        n_vecs=n_vecs,
        mlp_mult=mlp_mult,
        local_scale_mode=local_scale_mode,
        no_two_hop=no_two_hop,
        local_scale_cap=local_scale_cap,
        dir_cap=dir_cap,
        post_rms=post_rms,
    )
    if arch == "official":
        cfg = replace(cfg, network=replace(cfg.network, **model_cfg))

    data_sha = training_inputs(cfg.data)
    if data_sha != manifest["provenance"]["data_sha256"]:
        raise ValueError("current training dataset digest disagrees with frozen stream")

    provenance = {
        "source_sha256": PINS["source_sha256"],
        "train_yaml_sha256": PINS["train_yaml_sha256"],
        "data_sha256": data_sha,
        "trainer_sha256": sha(Path(__file__)),
        "stream_code_sha256": sha(Path(__file__).with_name("controlled_stream.py")),
        "model_source_sha256": sha(Path(__file__).with_name("models.py")) if arch != "official" else None,
    }

    device = resolve_device()
    torch.manual_seed(seed)
    network = build_model(arch, **model_cfg).to(device).train()
    ema_net = copy.deepcopy(network).eval()
    optimizers = (
        build_optimizers(network, cfg.train) if arch == "official" else _build_optimizers(network, cfg.train, lr)
    )
    optim = GraphedOptimizers(optimizers, network, device, cfg.train.batch_size)
    batch = _build_training_batch(network)
    if eager:
        batch._get_bucket = lambda *args, **kwargs: None
    replayer = FrozenStreamReplayer(manifest, payload, cfg, network, device)
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"

    summary = run_controlled_loop(
        out=out,
        arch=arch,
        model_config=model_cfg,
        curriculum=curriculum,
        seed=seed,
        total_steps=total_steps,
        lr=lr,
        min_lr=min_lr,
        ema_decay=ema_decay,
        log_every=log_every,
        save_every=save_every,
        cfg_dict=cfg.to_dict(),
        max_edge_ratio=cfg.train.max_edge_ratio,
        max_bad_edge_fraction=cfg.train.max_bad_edge_fraction,
        lr_fn=lambda s: learning_rate(cfg.train, s),
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        manifest=manifest,
        provenance=provenance,
        network=network,
        ema_net=ema_net,
        optimizers=optimizers,
        optim=optim,
        batch=batch,
        replayer=replayer,
        device=device,
        gpu_name=gpu_name,
        registered=registered_stream is not None,
    )
    if not summary["optimizer_steps"]:
        raise SystemExit("controlled training produced zero optimizer updates")
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    rec = sub.add_parser("record", help="Record an immutable frozen external training problem stream.")
    rec.add_argument("--out", type=Path, required=True)
    rec.add_argument("--steps", type=int, default=64)
    rec.add_argument("--source", choices=STREAM_SOURCES, default="donor")
    rec.add_argument("--seed", type=int, default=317)
    rec.add_argument("--curriculum", choices=("official", "rich"), default="official")
    rec.add_argument("--schedule-steps", type=int, default=None)
    rec.add_argument("--lr", type=float, default=1.5e-4)
    rec.add_argument("--min-lr", type=float, default=5e-6)
    rec.add_argument("--pool-size", type=int, default=None)
    rec.add_argument("--batch-size", type=int, default=None)

    tr = sub.add_parser("train", help="Run controlled fixed-external-sample replay training on a frozen stream.")
    tr.add_argument("--stream", type=Path, required=True)
    tr.add_argument("--registered-stream", help="Require this frozen manifest SHA and the registered research recipe")
    tr.add_argument("--arch", type=str, required=True, choices=SUPPORTED_ARCHES)
    tr.add_argument("--out", type=Path, required=True)
    tr.add_argument("--steps", type=int, default=None)
    tr.add_argument("--seed", type=int, default=317)
    tr.add_argument("--width", type=int, default=48)
    tr.add_argument("--depth", type=int, default=2)
    tr.add_argument("--n-vecs", type=int, default=8)
    tr.add_argument("--mlp-mult", type=int, default=3)
    tr.add_argument("--local-scale-mode", type=str, default="centered", choices=("centered", "damped", "none"))
    tr.add_argument("--no-two-hop", action="store_true")
    tr.add_argument("--local-scale-cap", type=float, default=2.0)
    tr.add_argument("--dir-cap", type=float, default=1.0)
    tr.add_argument("--post-rms", action="store_true")
    tr.add_argument("--lr", type=float, default=1.5e-4)
    tr.add_argument("--min-lr", type=float, default=5e-6)
    tr.add_argument("--ema-decay", type=float, default=0.998)
    tr.add_argument("--log-every", type=int, default=16)
    tr.add_argument("--save-every", type=int, default=64)
    tr.add_argument("--eager", action="store_true")

    aud = sub.add_parser("audit", help="Audit one or more controlled training runs offline.")
    aud.add_argument("folders", type=Path, nargs="+")
    aud.add_argument("--pair", type=Path, default=None)
    aud.add_argument("--stream-manifest", type=Path, default=None)
    aud.add_argument("--verify-stream-bytes", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "record":
        report = record_stream(
            args.out,
            steps=args.steps,
            seed=args.seed,
            curriculum=args.curriculum,
            source=args.source,
            schedule_steps=args.schedule_steps,
            lr=args.lr,
            min_lr=args.min_lr,
            pool_size=args.pool_size,
            batch_size=args.batch_size,
        )
        print(json.dumps(report, allow_nan=False), flush=True)
        return

    if args.command == "train":
        run_controlled_train(
            stream=args.stream,
            registered_stream=args.registered_stream,
            arch=args.arch,
            out=args.out,
            steps=args.steps,
            seed=args.seed,
            width=args.width,
            depth=args.depth,
            n_vecs=args.n_vecs,
            mlp_mult=args.mlp_mult,
            local_scale_mode=args.local_scale_mode,
            no_two_hop=args.no_two_hop,
            local_scale_cap=args.local_scale_cap,
            dir_cap=args.dir_cap,
            post_rms=args.post_rms,
            lr=args.lr,
            min_lr=args.min_lr,
            ema_decay=args.ema_decay,
            log_every=args.log_every,
            save_every=args.save_every,
            eager=args.eager,
        )
        return

    folders = list(args.folders)
    if args.pair is not None:
        folders.append(args.pair)
    try:
        result = audit_runs(
            folders,
            stream_manifest=args.stream_manifest,
            verify_stream_bytes=args.verify_stream_bytes,
        )
    except (OSError, KeyError, ValueError, TypeError, AttributeError, IndexError) as exc:
        parser.exit(2, f"controlled training evidence invalid: {exc}\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    if "runs" in result:
        needs_review = bool(
            result["review_reasons"] or not result["all_weights_verified"] or not result["all_weights_changed"]
        )
    else:
        needs_review = bool(result["review_reasons"] or not result["weights_verified"] or not result["weights_changed"])
    raise SystemExit(1 if needs_review else 0)


if __name__ == "__main__":
    main()
