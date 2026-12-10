"""Packed-graph training batches, static CUDA-Graph buckets, and DAT-in-the-loop step projection."""
from __future__ import annotations

import math

import torch

from ..energy.stitch import StitchEnergy
from ..nn.network import MeshGraph, forward_packed, packed_node_features, segment_reduce
from ..solver.solver import StepResult
from ..state import ContactSnapshot, History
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

_MAX_STATIC_BUCKETS = 16

def join_graphs(graphs):
    neighbors = []
    rows = []
    vertices = 0
    edge_count = 0
    for graph in graphs:
        neighbors.append(graph.neighbors + vertices)
        rows.append(graph.row_ptr[:-1] + edge_count)
        vertices += len(graph.row_ptr) - 1
        edge_count += len(graph.neighbors)
    rows.append(graphs[-1].row_ptr.new_full((1,), edge_count))
    return MeshGraph(torch.cat(neighbors), torch.cat(rows))


def _valid_scales(log_scales: torch.Tensor) -> torch.Tensor:
    scales = log_scales.detach().exp()
    return (torch.isfinite(scales) & (scales >= torch.finfo(scales.dtype).tiny)).all(dim=(1, 2))


def _finite_proposals(proposal: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    return segment_reduce(
        torch.isfinite(proposal).all(-1).float(), "min", lengths=lengths, unsafe=True).bool()


def _grads_finite_tensor(gradients) -> torch.Tensor:
    return torch.stack(torch._foreach_norm(gradients, float("inf"))).isfinite().all()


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


def _compute_gradients(group, sizes, energy, candidate, inertial, current, *, out=None):
    keys = [(energy.body_stiffness, energy.cloth_stiffness if e.cloth_contact else 0.0) for e in group]
    missing = []
    for row, (episode, key) in enumerate(zip(group, keys)):
        cache = getattr(episode, "_cache", None)
        if cache is None or cache.grad_key != key or cache.grad is None:
            missing.append(row)

    if not missing:
        cached = [e._cache.grad for e in group]
        grad = torch.cat(cached) if out is None else torch.cat(cached, out=out)
    elif len(missing) == len(group):
        grad = energy.gradient(candidate, inertial, current, out=out)
    else:
        grad = energy.gradient(candidate, inertial, current, rows=missing, out=out)
        missing_set = set(missing)
        offset = 0
        for row, (episode, size) in enumerate(zip(group, sizes)):
            if row not in missing_set:
                grad[offset:offset + size].copy_(episode._cache.grad)
            offset += size
    return grad, keys


def _finalize_results(selected, group, sizes, keys, proposal, raw_gradients, updates,
                      log_scales, after, proposal_grad):
    positions = proposal.split(sizes)
    grad_slices = raw_gradients.split(sizes)
    update_slices = updates.split(sizes)
    next_grads = proposal_grad.split(sizes)
    for row, (episode, key) in enumerate(zip(group, keys)):
        cache = getattr(episode, "_cache", None)
        if cache is not None:
            cache.pending_grad = (key, next_grads[row])
    return [
        (index, StepResult(positions[row], History(grad_slices[row][None], update_slices[row][None],
                                                   log_scales[row:row + 1]), after[row]))
        for row, index in enumerate(selected)
    ]


class _StaticGraphBucket:
    """Bucketed static-shape compiled forward + backward CUDA Graphs for packed LearnedOptimizer."""

    def __init__(self, compiled, static_grads, batch_size: int, n_cap: int, e_cap: int,
                 device: torch.device, capture_stream):
        self.batch_size = batch_size
        self.n_cap = n_cap
        self.e_cap = e_cap

        self.gradient = torch.zeros(n_cap, 3, device=device)
        self.last_gradient = torch.zeros(n_cap, 3, device=device)
        self.last_update = torch.zeros(n_cap, 3, device=device)
        self.log_scale = torch.zeros(batch_size + 1, 1, 3, device=device)
        self.pinned = torch.ones(n_cap, dtype=torch.bool, device=device)
        self.lengths = torch.ones(batch_size + 1, dtype=torch.int64, device=device)
        self.node_ids = torch.full((n_cap,), batch_size, dtype=torch.int64, device=device)
        self.neighbors = torch.zeros(e_cap, dtype=torch.int64, device=device)
        self.row_ptr = torch.zeros(n_cap + 1, dtype=torch.int64, device=device)
        self.upstream_grad = torch.zeros(n_cap, 3, device=device)
        self._seg_range = torch.arange(batch_size, device=device, dtype=torch.int64)
        self._pad_v = torch.arange(n_cap + 1, device=device, dtype=torch.int64)
        self._pad_e = torch.arange(e_cap, device=device, dtype=torch.int64)
        self._lens_host = torch.empty(batch_size + 1, dtype=torch.int64, pin_memory=True)

        # Valid non-empty dummy inputs for warmup/capture (sum(lengths) == n_cap, edges evenly distributed).
        self.lengths.fill_(1)
        self.lengths[batch_size] = n_cap - batch_size
        self.node_ids[:batch_size].copy_(self._seg_range)
        self.node_ids[batch_size:].fill_(batch_size)
        self.pinned[:batch_size].fill_(False)
        self.row_ptr.copy_((self._pad_v * e_cap) // n_cap)
        self.neighbors.copy_((self._pad_e * n_cap) // e_cap)

        capture_stream.wait_stream(torch.cuda.current_stream(device))
        override_fn = getattr(torch.autograd.graph, "set_override_stale_capture_stream", None)
        if override_fn is not None:
            override_fn(True)
        warn_fn = getattr(torch.autograd.graph, "set_warn_on_accumulate_grad_stream_mismatch", None)
        if warn_fn is not None:
            warn_fn(False)

        graph_pool = torch.cuda.graph_pool_handle()
        with torch.cuda.stream(capture_stream):
            for _ in range(3):
                torch._foreach_zero_(static_grads)
                u, ls, rg = compiled(self.gradient, self.last_gradient, self.last_update, self.log_scale,
                                     self.pinned, self.lengths, self.node_ids, self.neighbors, self.row_ptr)
                u.backward(self.upstream_grad)
            del u, ls, rg

            self.fwd_graph = torch.cuda.CUDAGraph()
            self.bwd_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.fwd_graph, pool=graph_pool, stream=capture_stream):
                self.updates, self.next_log_scale, self.raw_gradient = compiled(
                    self.gradient, self.last_gradient, self.last_update, self.log_scale,
                    self.pinned, self.lengths, self.node_ids, self.neighbors, self.row_ptr)
            with torch.cuda.graph(self.bwd_graph, pool=graph_pool, stream=capture_stream):
                torch._foreach_zero_(static_grads)
                self.updates.backward(self.upstream_grad)
            torch._foreach_zero_(static_grads)
        torch.cuda.current_stream(device).wait_stream(capture_stream)

    def pack_inputs(self, states, group, sizes, graphs, n_verts: int) -> torch.Tensor:
        batch_size = self.batch_size
        torch.cat([s.history.last_gradient[0] for s in states], out=self.last_gradient[:n_verts])
        torch.cat([s.history.last_update[0] for s in states], out=self.last_update[:n_verts])
        torch.cat([s.history.log_scale for s in states], out=self.log_scale[:batch_size])
        torch.cat([e.solver.model.pinned for e in group], out=self.pinned[:n_verts])
        if n_verts < self.n_cap:
            self.pinned[n_verts:].fill_(True)

        for row, size in enumerate(sizes):
            self._lens_host[row] = size
        self._lens_host[batch_size] = self.n_cap - n_verts
        self.lengths.copy_(self._lens_host, non_blocking=True)
        lengths = self.lengths[:batch_size]
        self.node_ids[:n_verts].copy_(torch.repeat_interleave(self._seg_range, lengths, output_size=n_verts))
        if n_verts < self.n_cap:
            self.node_ids[n_verts:].fill_(batch_size)

        v_off = 0
        e_off = 0
        for graph in graphs:
            nv = len(graph.row_ptr) - 1
            ne = len(graph.neighbors)
            torch.add(graph.neighbors, v_off, out=self.neighbors[e_off:e_off + ne])
            torch.add(graph.row_ptr[:-1], e_off, out=self.row_ptr[v_off:v_off + nv])
            v_off += nv
            e_off += ne
        n_pad = self.n_cap - v_off
        e_pad = self.e_cap - e_off
        if e_pad > 0:
            # Spread padded edges evenly across dummy vertices to avoid single-vertex hotspot/contention.
            self.neighbors[e_off:].copy_(v_off + (self._pad_e[:e_pad] * n_pad) // e_pad)
            self.row_ptr[v_off:].copy_(e_off + (self._pad_v[:n_pad + 1] * e_pad) // n_pad)
        else:
            self.row_ptr[v_off:].fill_(e_off)
        return lengths

    def backward(self, proposal_grad: torch.Tensor, n_verts: int, *, has_pins: bool):
        self.upstream_grad[:n_verts].copy_(proposal_grad)
        if has_pins:
            self.upstream_grad[:n_verts].masked_fill_(self.pinned[:n_verts, None], 0.0)
        if n_verts < self.n_cap:
            self.upstream_grad[n_verts:].zero_()
        self.bwd_graph.replay()


def _validate_dat_options(grad_norm_mode, grad_asinh_scale, dat_ste_mode, dat_waste_weight, dat_unproj_weight):
    if grad_norm_mode not in ("l2", "asinh"):
        raise ValueError(f"Unknown grad_norm_mode: {grad_norm_mode!r}")
    if not (math.isfinite(grad_asinh_scale) and grad_asinh_scale > 0.0):
        raise ValueError(f"grad_asinh_scale must be finite and > 0, got {grad_asinh_scale!r}")
    if dat_ste_mode not in ("ste", "tangent"):
        raise ValueError(f"Unknown dat_ste_mode: {dat_ste_mode!r}")
    if not (math.isfinite(dat_waste_weight) and dat_waste_weight >= 0.0):
        raise ValueError(f"dat_waste_weight must be finite and >= 0, got {dat_waste_weight!r}")
    if not (math.isfinite(dat_unproj_weight) and 0.0 <= dat_unproj_weight <= 1.0):
        raise ValueError(f"dat_unproj_weight must be finite and lie in [0, 1], got {dat_unproj_weight!r}")


def _dat_project_step(
    group, sizes, candidate, proposed, updates_free, pinned, pin_mask, lengths, node_ids,
    energy, body_stiffness, cloth_stiffness, *, dat_ste_mode: str, dat_waste_weight: float,
):
    wall_dir = None
    waste_grad = None
    with torch.no_grad():
        proj_slices, refresh_tensors, dat_rows = [], [], []
        for row, (episode, prop_r, cand_r) in enumerate(zip(group, proposed.detach().split(sizes), candidate.split(sizes))):
            if episode.solver.dat is not None:
                projection = episode.solver.dat.project(episode.state.collision_snapshot, prop_r, cand_r)
                proj_slices.append(projection.positions.detach())
                refresh_tensors.append(projection.needs_refresh[:1])
                dat_rows.append(row)
            else:
                proj_slices.append(prop_r)
        dat_refreshes = 0
        if refresh_tensors:
            for row, need_ref in zip(dat_rows, torch.cat(refresh_tensors, dim=0).cpu().tolist()):
                if need_ref:
                    episode = group[row]
                    episode.state.collision_snapshot = episode.solver.detect(proj_slices[row])
                    cache_episode_trajectory(episode)
                    dat_refreshes += 1
        projected = torch.cat(proj_slices, dim=0)
        if dat_refreshes:
            energy = BatchedEnergy(group, body_stiffness, cloth_stiffness)

        u_prop_det = updates_free.detach()
        u_proj_full = projected - candidate
        u_proj_free = u_proj_full.masked_fill(pin_mask, 0.0) if pin_mask is not None else u_proj_full
        waste = u_prop_det - u_proj_free
        waste_norm_v = waste.norm(dim=-1)
        free_mask = ~pinned
        trunc_mask = (waste_norm_v > 1e-7) & free_mask
        dat_trunc = float(trunc_mask.sum().to(candidate.dtype) / free_mask.sum().clamp_min(1).to(candidate.dtype))
        dat_eff = float(u_proj_free.norm() / u_prop_det.norm().clamp_min(1e-12))
        if dat_ste_mode == "tangent":
            wall_dir = torch.where(
                trunc_mask[:, None],
                waste / waste_norm_v.clamp_min(1e-12)[:, None],
                torch.zeros_like(waste),
            )
        if dat_waste_weight > 0.0:
            mesh_u_norm = segment_reduce(
                u_prop_det.square().sum(-1), "sum", lengths=lengths, unsafe=True,
            ).sqrt().clamp_min(1e-12)[node_ids, None]
            waste_grad = (dat_waste_weight * waste) / mesh_u_norm

    # Preserve exact DAT-projected forward values (zero cancellation) with identity STE gradient.
    proposal = projected + (updates_free - updates_free.detach())
    return proposal, u_proj_full, energy, wall_dir, waste_grad, dat_trunc, dat_eff, dat_refreshes


def _unproj_energy_for_anchor(group, sizes, proposed, energy, body_stiffness, cloth_stiffness):
    if cloth_stiffness == 0.0:
        return energy
    with torch.no_grad():
        need_checks, check_rows = [], []
        for row, (episode, prop_r) in enumerate(zip(group, proposed.detach().split(sizes))):
            if not episode.cloth_contact:
                continue
            ref_r = episode.state.collision_snapshot.reference
            safe_disp = 0.49 * (episode.solver.config.query_radius - episode.solver.model.config.cloth_contact_radius)
            finite_r = torch.isfinite(prop_r).all()
            exceeds = (finite_r & ((prop_r - ref_r).square().sum(dim=-1).max() > safe_disp * safe_disp)) if safe_disp > 0.0 else finite_r
            need_checks.append(exceeds)
            check_rows.append((row, prop_r))
        if not need_checks:
            return energy
        redetect = [(row, prop_r) for (row, prop_r), flag in zip(check_rows, torch.stack(need_checks).cpu().tolist()) if flag]
        if not redetect:
            return energy
        unproj_pairs = [None] * len(group)
        radii = [max(group[row].solver.config.query_radius, group[row].solver.model.config.cloth_contact_radius) for row, _ in redetect]
        if len(set(radii)) == 1:
            new_pairs = detect_batch([group[row].solver.detector for row, _ in redetect], [prop_r for _, prop_r in redetect], radii[0])
            for (row, _), pair_set in zip(redetect, new_pairs):
                unproj_pairs[row] = pair_set
        else:
            for (row, prop_r), rad in zip(redetect, radii):
                unproj_pairs[row] = group[row].solver.detector.detect(prop_r, rad, capture=False)
        return BatchedEnergy(group, body_stiffness, cloth_stiffness, cloth_pairs=unproj_pairs)


class TrainingBatch:
    def __init__(
        self,
        network,
        *,
        grad_norm_mode: str = "l2",
        grad_asinh_scale: float = 1.0,
        dat_ste_mode: str = "ste",
        dat_waste_weight: float = 0.0,
        dat_unproj_weight: float = 0.0,
    ):
        self.network = network
        _validate_dat_options(grad_norm_mode, grad_asinh_scale, dat_ste_mode, dat_waste_weight, dat_unproj_weight)
        self.grad_norm_mode = grad_norm_mode
        self.grad_asinh_scale = float(grad_asinh_scale)
        self.dat_ste_mode = dat_ste_mode
        self.dat_waste_weight = float(dat_waste_weight)
        self.dat_unproj_weight = float(dat_unproj_weight)
        self.last_dat_stats: dict[str, float] = {}
        self._use_static_bucket = (
            self.grad_norm_mode == "l2"
            and self.dat_ste_mode == "ste"
            and self.dat_waste_weight == 0.0
            and self.dat_unproj_weight == 0.0
        )
        self.features = torch.compile(packed_node_features, dynamic=True)
        self.forward = torch.compile(lambda *args: forward_packed(network, *args), dynamic=True)
        self._compiled_combined = None
        self._buckets = {}
        self._capture_stream = None
        self._static_grads = None

    def _ensure_static_grads(self):
        if self._static_grads is None:
            grads = []
            for p in self.network.parameters():
                if p.requires_grad:
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                    grads.append(p.grad)
            self._static_grads = grads
        else:
            for p, grad in zip((p for p in self.network.parameters() if p.requires_grad), self._static_grads):
                if p.grad is not grad:
                    p.grad = grad
        return self._static_grads

    def _get_bucket(self, batch_size: int, n_verts: int, n_edges: int, device: torch.device):
        if device.type != "cuda" or not self.network.training:
            return None
        # Ensure n_cap > n_verts strictly (>= 64 dummy vertices) and tie e_cap to 8 * n_cap.
        n_cap = max(4096, ((n_verts + 64 + 4095) // 4096) * 4096)
        e_cap = max(8 * n_cap, ((n_edges + 32767) // 32768) * 32768)
        key = (batch_size, n_cap, e_cap)
        bucket = self._buckets.get(key)
        if bucket is not None or len(self._buckets) >= _MAX_STATIC_BUCKETS:
            return bucket
        if self._capture_stream is None:
            self._capture_stream = torch.cuda.Stream(device=device)
        if self._compiled_combined is None:
            network = self.network

            def _combined(gradient, last_gradient, last_update, log_scale, pinned, lengths, node_ids,
                          neighbors, row_ptr):
                history = History(last_gradient, last_update, log_scale)
                features, raw_grad = packed_node_features(
                    gradient=gradient, history=history, pinned=pinned, lengths=lengths, node_ids=node_ids)
                updates, next_log_scale = forward_packed(
                    network, features, MeshGraph(neighbors, row_ptr), log_scale, lengths, node_ids)
                return updates, next_log_scale, raw_grad

            self._compiled_combined = torch.compile(_combined, mode="default", dynamic=True)
        bucket = _StaticGraphBucket(
            self._compiled_combined, self._ensure_static_grads(), batch_size, n_cap, e_cap,
            device, self._capture_stream)
        self._buckets[key] = bucket
        return bucket

    def _dynamic_iterate_and_backward(self, episodes, selected, *, body_stiffness, cloth_stiffness,
                                      static_grads=None):
        if static_grads is not None:
            if static_grads:
                torch._foreach_zero_(static_grads)
        else:
            self.network.zero_grad(set_to_none=True)
        completed = self.iterate(episodes, selected,
                                 body_stiffness=body_stiffness, cloth_stiffness=cloth_stiffness)
        losses = torch.stack([r.energy for _, r in completed]) if completed else None
        if losses is not None:
            losses.sum().backward()
        grads = static_grads if static_grads is not None else [
            p.grad for p in self.network.parameters() if p.grad is not None
        ]
        finite = not grads or bool(_grads_finite_tensor(grads))
        return completed, (losses.detach() if losses is not None else None), finite

    def iterate_and_backward(self, episodes, selected, *, body_stiffness, cloth_stiffness):
        """Fused forward + energy + optimistic backward with bucketed CUDA Graphs and single D2H sync."""
        if not selected:
            return [], None, True

        group = [episodes[i] for i in selected]
        sizes = [len(e.state.positions) for e in group]
        n_verts = sum(sizes)
        graphs = [e.solver.graph for e in group]
        n_edges = sum(len(g.neighbors) for g in graphs)
        device = group[0].state.positions.device

        has_dat = any(e.solver.dat is not None for e in group)
        bucket = None if (has_dat or not self._use_static_bucket) else self._get_bucket(
            len(selected), n_verts, n_edges, device)
        if bucket is None:
            static_grads = self._ensure_static_grads() if (device.type == "cuda" and self.network.training) else None
            return self._dynamic_iterate_and_backward(
                episodes, selected, body_stiffness=body_stiffness, cloth_stiffness=cloth_stiffness,
                static_grads=static_grads)

        static_grads = self._ensure_static_grads()
        states, candidate, inertial, current, pins, targets = _pack_episode_inputs(group, sizes)
        energy = BatchedEnergy(group, body_stiffness, cloth_stiffness)
        _, keys = _compute_gradients(group, sizes, energy, candidate, inertial, current,
                                     out=bucket.gradient[:n_verts])
        lengths = bucket.pack_inputs(states, group, sizes, graphs, n_verts)

        bucket.fwd_graph.replay()
        updates_slice = bucket.updates[:n_verts].detach()
        log_scales_slice = bucket.next_log_scale[:len(selected)].detach()
        proposal = candidate + updates_slice
        if pins is not None:
            proposal[pins] = targets
        after, proposal_grad = energy.total_and_gradient(proposal, inertial, current)
        episode_ok = (
            torch.isfinite(after)
            & _finite_proposals(proposal, lengths)
            & _finite_proposals(proposal_grad, lengths)
            & _valid_scales(log_scales_slice)
        )
        ep_flags = episode_ok.cpu().tolist()
        if not all(ep_flags):
            # Rare NaN fallback: re-run only the finite subset cleanly without poisoning grads.
            valid_selected = [idx for idx, ok in zip(selected, ep_flags) if ok]
            return self._dynamic_iterate_and_backward(
                episodes, valid_selected, body_stiffness=body_stiffness, cloth_stiffness=cloth_stiffness,
                static_grads=static_grads)

        bucket.backward(proposal_grad, n_verts, has_pins=pins is not None)
        grads_finite = bool(_grads_finite_tensor(static_grads))
        updates_out = (proposal - candidate) if pins is not None else updates_slice.clone()
        completed = _finalize_results(
            selected, group, sizes, keys, proposal, bucket.raw_gradient[:n_verts].clone(),
            updates_out, log_scales_slice.clone(), after, proposal_grad)
        return completed, after.detach(), grads_finite

    def iterate(self, episodes, selected, *, body_stiffness, cloth_stiffness):
        if not selected:
            self.last_dat_stats = {}
            return []

        group = [episodes[i] for i in selected]
        sizes = [len(e.state.positions) for e in group]
        states, candidate, inertial, current, pins, targets = _pack_episode_inputs(group, sizes)
        pinned = torch.cat([e.solver.model.pinned for e in group])

        energy = BatchedEnergy(group, body_stiffness, cloth_stiffness)
        gradient, keys = _compute_gradients(group, sizes, energy, candidate, inertial, current)
        graph = join_graphs([e.solver.graph for e in group])
        lengths = torch.tensor(sizes).to(candidate.device, non_blocking=True)
        node_ids = torch.repeat_interleave(
            torch.arange(len(sizes), device=candidate.device), lengths, output_size=len(candidate))
        history = History(torch.cat([s.history.last_gradient[0] for s in states]),
                          torch.cat([s.history.last_update[0] for s in states]),
                          torch.cat([s.history.log_scale for s in states]))

        features, raw_gradient = self.features(
            gradient=gradient, history=history, pinned=pinned,
            lengths=lengths, node_ids=node_ids)
        updates, log_scales = self.forward(features, graph, history.log_scale, lengths, node_ids)

        has_dat = any(e.solver.dat is not None for e in group)
        if has_dat:
            caps = [e.solver.max_log_scale for e in group if e.solver.max_log_scale is not None]
            if caps:
                log_scales = log_scales.clamp_max(min(caps))

        pin_mask = pinned[:, None] if pins is not None else None
        updates_free = updates.masked_fill(pin_mask, 0.0) if pin_mask is not None else updates
        # Keep `candidate` as the true previous position; apply pin targets only in `proposed`
        # so moving pins go through DAT identically to Solver.evaluate_update().
        if pins is not None:
            pin_base = candidate.clone()
            pin_base[pins] = targets
            proposed = pin_base + updates_free
        else:
            proposed = candidate + updates_free

        saved_snapshots = [e.state.collision_snapshot for e in group] if has_dat else None
        waste_grad = None
        wall_dir = None
        if has_dat:
            proposal, actual_step, energy, wall_dir, waste_grad, dat_trunc, dat_eff, dat_refreshes = _dat_project_step(
                group, sizes, candidate, proposed, updates_free, pinned, pin_mask, lengths, node_ids,
                energy, body_stiffness, cloth_stiffness,
                dat_ste_mode=self.dat_ste_mode, dat_waste_weight=self.dat_waste_weight,
            )
        else:
            proposal = proposed
            actual_step = (proposal.detach() - candidate) if pins is not None else updates_free.detach()

        pinned_arg = pinned if pins is not None else None
        after, proposal_grad = energy.total_energy(
            proposal,
            node_ids,
            inertial,
            current,
            lengths=lengths,
            normalize_grad=(self.dat_unproj_weight > 0.0 and has_dat),
            grad_norm_mode=self.grad_norm_mode,
            grad_asinh_scale=self.grad_asinh_scale,
            waste_grad=waste_grad,
            wall_dir=wall_dir,
            pinned=pinned_arg,
        )
        episode_ok = (
            torch.isfinite(after)
            & _finite_proposals(proposal, lengths)
            & _finite_proposals(proposal_grad, lengths)
            & _valid_scales(log_scales)
        )

        loss_per_ep = after
        if has_dat and self.dat_unproj_weight > 0.0:
            unproj_energy = _unproj_energy_for_anchor(
                group, sizes, proposed, energy, body_stiffness, cloth_stiffness,
            )
            unproj_after, unproj_grad = unproj_energy.total_energy(
                proposed,
                node_ids,
                inertial,
                current,
                lengths=lengths,
                normalize_grad=True,
                grad_norm_mode=self.grad_norm_mode,
                grad_asinh_scale=self.grad_asinh_scale,
                pinned=pinned_arg,
            )
            episode_ok = episode_ok & torch.isfinite(unproj_after) & _finite_proposals(unproj_grad, lengths)
            loss_per_ep = (1.0 - self.dat_unproj_weight) * after + self.dat_unproj_weight * unproj_after

        flags = episode_ok.cpu().tolist()
        if not all(flags):
            if saved_snapshots is not None:
                for episode, snap in zip(group, saved_snapshots):
                    episode.state.collision_snapshot = snap
                    cache_episode_trajectory(episode)
            # Re-run only the finite subset as a clean batch; zeroing weights does not isolate NaN grads.
            valid_selected = [index for index, ok in zip(selected, flags) if ok]
            return self.iterate(episodes, valid_selected,
                                body_stiffness=body_stiffness, cloth_stiffness=cloth_stiffness)

        if has_dat:
            self.last_dat_stats = {
                "dat_trunc": dat_trunc,
                "dat_eff": dat_eff,
                "dat_refreshes": dat_refreshes / max(1, len(group)),
            }
        else:
            self.last_dat_stats = {}

        return _finalize_results(
            selected, group, sizes, keys, proposal.detach(), raw_gradient, actual_step,
            log_scales.detach(), loss_per_ep, proposal_grad)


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
            contacts = query_body_batch([e.solver.body_query for e in group], positions,
                                        torch.stack([e.control.body_next for e in group]),
                                        torch.stack([e.control.body_current for e in group]))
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
