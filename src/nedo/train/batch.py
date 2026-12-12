"""Shared packed-graph input helpers and batched episode preparation for cloth training."""
from __future__ import annotations

import math

import torch

from ..energy.stitch import StitchEnergy
from ..state import ContactSnapshot
from .energy_batch import (
    BatchedEnergy as BatchedEnergy,
)
from .energy_batch import (
    EpisodeCache as EpisodeCache,
)
from .energy_batch import (
    _robust_compress_grad as _robust_compress_grad,
)
from .energy_batch import (
    _TotalEnergy as _TotalEnergy,
)
from .energy_batch import (
    _TotalEnergyNormalized as _TotalEnergyNormalized,
)
from .energy_batch import (
    cache_episode_trajectory as cache_episode_trajectory,
)
from .energy_batch import (
    detect_batch as detect_batch,
)
from .energy_batch import (
    query_body_batch as query_body_batch,
)


def _pack_episode_inputs(group, sizes):
    states = [e.state for e in group]
    candidate = torch.cat([s.candidate for s in states]).detach()
    all_cached = all(
        (cache := getattr(e, "_cache", None)) is not None and cache.trajectory_ct is not None
        for e in group
    )
    inertial = None if all_cached else torch.cat([s.inertial for s in states]).detach()
    current = None if all_cached else torch.cat([s.positions for s in states]).detach()

    offset = 0
    pin_indices = []
    pin_targets = []
    for episode, size in zip(group, sizes):
        if episode.solver.has_pins:
            pin_indices.append(episode.solver.pin_indices + offset)
            pin_targets.append(episode.control.pin_targets)
        offset += size
    pins = torch.cat(pin_indices) if pin_indices else None
    targets = torch.cat(pin_targets) if pin_targets else None
    return states, candidate, inertial, current, pins, targets


@torch.no_grad()
def prepare_batch(episodes):
    groups = {}
    for episode in episodes:
        seq = getattr(episode, "sequence", None)
        garment_key = seq.garment if seq is not None else id(episode.solver.model)
        group_key = (
            garment_key,
            episode.solver.has_pins,
            episode.solver.dat is not None,
            episode.solver.config.initialization,
            episode.solver.config.query_radius,
            episode.solver.body_query is not None,
        )
        groups.setdefault(group_key, []).append(episode)
    for group in groups.values():
        solver = group[0].solver
        for episode in group:
            if episode.control.attachment_targets is not None and isinstance(episode.solver.energy, StitchEnergy):
                episode.solver.energy.targets = episode.control.attachment_targets
            if episode.solver.prescribe_pins and episode.solver.has_pins:
                episode.state.positions = episode.solver.constrain(episode.state.positions, episode.control)
            if episode.state.previous_velocity is None:
                episode.state.previous_velocity = episode.state.velocity.clone()
        positions = torch.stack([e.state.positions for e in group])
        velocity = torch.stack([e.state.velocity for e in group])
        if solver.body_query is not None:
            contacts = query_body_batch(
                [e.solver.body_query for e in group],
                positions,
                torch.stack([e.control.body_next for e in group]),
                torch.stack([e.control.body_current for e in group]),
            )
        else:
            contacts = [None] * len(group)
        timesteps = positions.new_tensor([e.solver.model.config.dt for e in group])[:, None, None]
        damping = positions.new_tensor([
            math.exp(-e.solver.model.config.damping_rate * e.solver.model.config.dt)
            if e.solver.model.config.damping_rate else 1.0
            for e in group
        ])[:, None, None]
        inertial = positions + timesteps * damping * velocity
        gravity_step = positions.new_tensor([
            e.solver.model.config.gravity * (e.solver.model.config.dt ** 2) for e in group
        ])[:, None]
        mode = solver.config.initialization
        if mode == "inertial" or not bool((gravity_step != 0).any()):
            target = inertial
        elif mode == "gravity":
            target = inertial.clone()
            target[..., 1] -= gravity_step
        else:
            prev_vel = torch.stack([e.state.previous_velocity for e in group])
            dy = torch.minimum(((prev_vel[..., 1] - velocity[..., 1]) * timesteps[..., 0]).clamp_min(0.0), gravity_step)
            target = inertial.clone()
            target[..., 1] -= dy
        if solver.has_pins:
            pin_targets = torch.stack([e.control.pin_targets for e in group])
            inertial[:, solver.pin_indices] = pin_targets
            if target is not inertial:
                target[:, solver.pin_indices] = pin_targets

        if solver.dat is not None:
            need_detect = [
                row for row, episode in enumerate(group)
                if not episode.solver.config.reuse_contacts or episode.state.collision_snapshot is None
            ]
            detected_pairs = {}
            if need_detect:
                pairs = detect_batch(
                    [group[row].solver.detector for row in need_detect],
                    [positions[row] for row in need_detect],
                    solver.config.query_radius,
                )
                detected_pairs = dict(zip(need_detect, pairs))
            for row, episode in enumerate(group):
                state = episode.state
                state.body_contact = contacts[row]
                state.inertial = inertial[row]
                snap = (
                    ContactSnapshot(positions[row].detach().clone(), detected_pairs[row])
                    if row in detected_pairs else None
                )
                episode.solver.init_dat_candidate(state, target[row], initial_snapshot=snap)
                state.iteration = 0
                if state.history is None:
                    state.history = solver.network.initial_history(state.positions[None])
                cache_episode_trajectory(episode)
        else:
            reference = target.clone()
            need_detect = [
                row for row, episode in enumerate(group)
                if episode.solver.model.config.cloth_contact_stiffness != 0.0
            ]
            detected_pairs = {}
            if need_detect:
                pairs = detect_batch(
                    [group[row].solver.detector for row in need_detect],
                    [reference[row] for row in need_detect],
                    solver.config.query_radius,
                )
                detected_pairs = dict(zip(need_detect, pairs))
            for row, episode in enumerate(group):
                state = episode.state
                state.body_contact = contacts[row]
                state.inertial = inertial[row]
                state.candidate = target[row]
                pair_set = detected_pairs.get(row, episode.solver._empty_pairs)
                state.collision_snapshot = ContactSnapshot(reference[row], pair_set)
                state.iteration = 0
                if state.history is None:
                    state.history = solver.network.initial_history(state.positions[None])
                cache_episode_trajectory(episode)
