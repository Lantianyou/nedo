"""Persist the prepared part of each training problem that EpisodePool.checkpoint omits."""

from __future__ import annotations


def snapshot(pool):
    from nedo.train.pool import cpu_fields

    rows = []
    for slot, ep in enumerate(pool.episodes):
        state, cache = ep.state, ep._cache
        if cache.pending_grad is not None or state.body_contact is None or state.collision_snapshot is None:
            raise ValueError("checkpoint must follow commit and prepare_pending")
        rows.append(
            dict(
                slot=slot,
                frame=state.frame,
                iteration=state.iteration,
                body=cpu_fields(state.body_contact),
                cloth=cpu_fields(state.collision_snapshot),
                grad_key=cache.grad_key,
                grad=cache.grad.detach().cpu() if cache.grad is not None else None,
            )
        )
    return rows


def restore(pool, rows):
    """Replace independently re-queried contacts and rebuild pointers against live tensors."""
    import torch

    from nedo.state import BodyContact, ContactPairs, ContactSnapshot
    from nedo.train.batch import cache_episode_trajectory

    changes = {}
    for slot, (ep, row) in enumerate(zip(pool.episodes, rows, strict=True)):
        state, cache = ep.state, ep._cache
        if (row["slot"], row["frame"], row["iteration"]) != (slot, state.frame, state.iteration):
            raise ValueError("prepared state is for a different episode")
        device = state.positions.device
        body = BodyContact(**{k: t.to(device) for k, t in row["body"].items()})
        cloth = row["cloth"]
        pairs = ContactPairs(**{k: t.to(device) for k, t in cloth["contacts"].items()})
        snapshot = ContactSnapshot(cloth["reference"].to(device), pairs)
        fields = [f"body.{k}" for k, t in vars(body).items() if not torch.equal(t, getattr(state.body_contact, k))]
        if not torch.equal(snapshot.reference, state.collision_snapshot.reference):
            fields.append("reference")
        fields += [
            f"cloth.{k}"
            for k, t in vars(pairs).items()
            if not torch.equal(t, getattr(state.collision_snapshot.contacts, k))
        ]
        if fields:
            changes[str(slot)] = fields
        state.body_contact, state.collision_snapshot = body, snapshot
        cache_episode_trajectory(ep)
        if (row["grad"] is None) != (row["grad_key"] is None):
            raise ValueError("partial gradient cache")
        if row["grad"] is not None:
            cache.grad = row["grad"].to(device)
            cache.grad_key = row["grad_key"]
    return changes
