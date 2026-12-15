"""Persist the prepared part of each training problem that EpisodePool.checkpoint omits."""

from __future__ import annotations


def frame_fields(ep):
    """The complete prepared contact inputs, shared by resume and frozen-stream replay."""
    snapshot = ep.state.collision_snapshot
    return dict(
        mass=ep.solver.model.vertex_mass,
        body=vars(ep.state.body_contact),
        cloth=dict(reference=snapshot.reference, contacts=vars(snapshot.contacts)),
    )


def freeze_frame(ep):
    from nedo.train.pool import cpu_fields

    return dict(
        mass=ep.solver.model.vertex_mass.detach().cpu().clone(),
        body=cpu_fields(ep.state.body_contact),
        cloth=cpu_fields(ep.state.collision_snapshot),
    )


def unpack_contacts(row, device):
    from nedo.state import BodyContact, ContactPairs, ContactSnapshot

    body = BodyContact(**{k: t.to(device) for k, t in row["body"].items()})
    cloth = row["cloth"]
    pairs = ContactPairs(**{k: t.to(device) for k, t in cloth["contacts"].items()})
    return body, ContactSnapshot(cloth["reference"].to(device), pairs)


def snapshot(pool):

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
                **freeze_frame(ep),
                grad_key=cache.grad_key,
                grad=cache.grad.detach().cpu() if cache.grad is not None else None,
            )
        )
    return rows


def restore(pool, rows):
    """Replace independently re-queried contacts and rebuild pointers against live tensors."""
    import torch

    from nedo.train.batch import cache_episode_trajectory

    changes = {}
    for slot, (ep, row) in enumerate(zip(pool.episodes, rows, strict=True)):
        state, cache = ep.state, ep._cache
        if (row["slot"], row["frame"], row["iteration"]) != (slot, state.frame, state.iteration):
            raise ValueError("prepared state is for a different episode")
        device = state.positions.device
        body, snapshot = unpack_contacts(row, device)
        pairs = snapshot.contacts
        fields = [f"body.{k}" for k, t in vars(body).items() if not torch.equal(t, getattr(state.body_contact, k))]
        if not torch.equal(snapshot.reference, state.collision_snapshot.reference):
            fields.append("reference")
        fields += [
            f"cloth.{k}"
            for k, t in vars(pairs).items()
            if not torch.equal(t, getattr(state.collision_snapshot.contacts, k))
        ]
        mass = ep.solver.model.vertex_mass
        if not torch.equal(mass, row["mass"].to(device)):
            fields.append("vertex_mass")
            # Solver descriptors already refer to this tensor.
            mass.copy_(row["mass"])
        if fields:
            changes[str(slot)] = fields
        restore_query(ep)
        state.body_contact, state.collision_snapshot = body, snapshot
        cache_episode_trajectory(ep)
        if (row["grad"] is None) != (row["grad_key"] is None):
            raise ValueError("partial gradient cache")
        if row["grad"] is not None:
            cache.grad = row["grad"].to(device)
            cache.grad_key = row["grad_key"]
    return changes


def restore_query(ep):
    """The initial pose, not the current frame, determines the topology of the refitted mesh."""
    import warp as wp

    from nedo.warp_utils import warp_stream

    if ep.state.frame:
        query = ep.solver.body_query
        device = ep.state.positions.device
        with wp.ScopedStream(warp_stream(device), sync_enter=False, sync_exit=False):
            query.reset_mesh()
            query.refit(ep.sequence.body_at(1).to(device), update_bounds=False)
            query.refit(ep.control.body_next, update_bounds=False)


def restore_buckets(batch, keys, device):
    """Replay the pinned allocation decisions, including the point at which fallback becomes mandatory."""
    for size, n_cap, e_cap in keys:
        # Both 5f9e94f and RawFeatureTrainingBatch reserve 64 padding vertices.
        bucket = batch._get_bucket(size, n_cap - 64, e_cap, device)
        if bucket is None or (bucket.batch_size, bucket.n_cap, bucket.e_cap) != (size, n_cap, e_cap):
            raise ValueError("training bucket layout changed")
    if list(batch._buckets) != keys:
        raise ValueError("training bucket order changed")
