"""Batched Warp energy, gradient, contact query, and autograd wrappers for training."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import warp as wp
from torch.autograd.function import once_differentiable

from ..collision.body import BodyShape, allocate_contact_outputs, contact_point, query_components
from ..energy.kernels import EnergyTrajectory, trajectory_energy, trajectory_gradient, trajectory_total_energy
from ..energy.physical import EnergyTerms, set_trajectory_state
from ..state import BodyContact
from ..warp_utils import from_torch, warp_stream

wp.set_module_options({"enable_backward": False, "fuse_fp": False})

_TOTAL_ENERGY_BINS = 256
_MAX_STATIC_BUCKETS = 16


@dataclass
class EpisodeCache:
    """Transient per-frame Warp trajectory template and reusable per-step gradient cache."""

    trajectory_ct: object = None
    bins: int = 0
    pair_count: int = 0
    refs: object = None
    grad: torch.Tensor | None = None
    grad_key: tuple[float, float] | None = None
    pending_grad: tuple[tuple[float, float], torch.Tensor] | None = None

    def commit_gradient(self):
        if self.pending_grad is not None:
            self.grad_key, self.grad = self.pending_grad
            self.pending_grad = None

    def clear_gradient(self):
        self.grad = None
        self.grad_key = None
        self.pending_grad = None


@wp.kernel
def _physical_energy_batch(trajectories: wp.array[EnergyTrajectory]):
    row, index = wp.tid()
    t = trajectories[row]
    if index < t.count:
        trajectory_energy(index, t, True)


@wp.kernel
def _physical_gradient_batch(trajectories: wp.array[EnergyTrajectory]):
    row, index = wp.tid()
    t = trajectories[row]
    if index < t.count:
        trajectory_gradient(index, t)


@wp.kernel
def _physical_total_energy_batch(trajectories: wp.array[EnergyTrajectory]):
    row, index = wp.tid()
    t = trajectories[row]
    if index < t.count:
        trajectory_total_energy(index, t)


class _TotalEnergy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, candidate, total, summed_gradient, node_ids):
        ctx.save_for_backward(summed_gradient, node_ids)
        return total

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        summed_gradient, node_ids = ctx.saved_tensors
        return grad_output[node_ids, None] * summed_gradient, None, None, None


def _robust_compress_grad(
    summed_gradient: torch.Tensor,
    node_ids: torch.Tensor,
    sizes: tuple[int, ...],
    asinh_scale: float,
    pinned: torch.Tensor | None = None,
) -> torch.Tensor:
    """Direction-preserving radial asinh compression using per-mesh robust median gradient norm."""
    if pinned is not None:
        summed_gradient = summed_gradient.masked_fill(pinned[:, None], 0.0)
    gnorm = summed_gradient.norm(dim=-1)
    scales = []
    offset = 0
    for sz in sizes:
        g_slice = gnorm[offset:offset + sz]
        if pinned is not None:
            p_slice = pinned[offset:offset + sz]
            nz = g_slice[(~p_slice) & (g_slice > 0.0)]
        else:
            nz = g_slice[g_slice > 0.0]
        offset += sz
        med = torch.median(nz) if nz.numel() > 0 else g_slice.new_ones(())
        scales.append(med)
    mesh_scale = (torch.stack(scales) * float(asinh_scale)).clamp_min(1e-12)[node_ids]
    ratio = gnorm / mesh_scale
    factor = torch.where(
        gnorm > 1e-30,
        (mesh_scale * torch.asinh(ratio)) / gnorm.clamp_min(1e-30),
        torch.ones_like(gnorm),
    )
    return summed_gradient * factor[:, None]


class _TotalEnergyNormalized(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        candidate,
        total,
        summed_gradient,
        node_ids,
        lengths,
        sizes,
        grad_norm_mode: str = "l2",
        grad_asinh_scale: float = 1.0,
        waste_grad=None,
        wall_dir=None,
        pinned=None,
    ):
        ctx.save_for_backward(summed_gradient, node_ids, lengths, waste_grad, wall_dir, pinned)
        ctx.sizes = sizes
        ctx.grad_norm_mode = grad_norm_mode
        ctx.grad_asinh_scale = grad_asinh_scale
        return total

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        summed_gradient, node_ids, lengths, waste_grad, wall_dir, pinned = ctx.saved_tensors
        grad = summed_gradient
        if pinned is not None:
            grad = grad.masked_fill(pinned[:, None], 0.0)
        if ctx.grad_norm_mode == "asinh":
            grad = _robust_compress_grad(grad, node_ids, ctx.sizes, ctx.grad_asinh_scale, pinned=pinned)
        peak = torch.segment_reduce(grad.abs().amax(-1), "max", lengths=lengths, unsafe=True)
        scaled = grad / torch.where(peak > 0, peak, 1.0)[node_ids, None]
        norm = torch.segment_reduce(scaled.square().sum(-1), "sum", lengths=lengths, unsafe=True).sqrt()
        unit_grad = scaled / torch.where(norm > 0, norm, 1.0)[node_ids, None]
        if wall_dir is not None:
            # Tangent-projected STE: strip inward-pushing component along truncated wall_dir
            # while keeping tangential sliding and outward separation intact.
            inward = (unit_grad * wall_dir).sum(dim=-1, keepdim=True).clamp_max(0.0)
            unit_grad = unit_grad - inward * wall_dir
        if waste_grad is not None:
            unit_grad = unit_grad + waste_grad
        if pinned is not None:
            unit_grad = unit_grad.masked_fill(pinned[:, None], 0.0)
        return grad_output[node_ids, None] * unit_grad, None, None, None, None, None, None, None, None, None, None


class _TrajectoryBatchBuffer:
    """Ring buffer of pinned host + device EnergyTrajectory arrays to avoid per-step alloc/ctypes churn."""

    def __init__(self, slots: int = 4):
        self._slots = slots
        self._cursor = 0
        self._capacity = 0
        self._device = None
        self._ring = []

    def _ensure(self, count: int, device: torch.device):
        if count <= self._capacity and device == self._device:
            return
        self._capacity = max(count, self._capacity * 2, 8)
        self._device = device
        c_type = EnergyTrajectory.ctype
        dev_str = str(device)
        self._ring = []
        for _ in range(self._slots):
            host = wp.empty(self._capacity, dtype=EnergyTrajectory, device="cpu", pinned=device.type == "cuda")
            dev = wp.empty(self._capacity, dtype=EnergyTrajectory, device=dev_str)
            buf = (c_type * self._capacity).from_address(host.ptr)
            self._ring.append((host, dev, buf))

    def upload(self, device: torch.device, ctype_list) -> wp.array:
        n = len(ctype_list)
        self._ensure(n, device)
        host, dev, buf = self._ring[self._cursor]
        self._cursor = (self._cursor + 1) % self._slots
        for i, ct in enumerate(ctype_list):
            buf[i] = ct
        wp.copy(dev, host, count=n)
        return dev


_TRAJECTORY_BUFFER = _TrajectoryBatchBuffer()


def _patch_vec3_1d(arr, ptr: int, n: int):
    arr.data = ptr
    arr.grad = 0
    arr.shape[0] = n
    arr.strides[0] = 12
    arr.ndim = 1


def _patch_f32_2d(arr, ptr: int, rows: int, cols: int):
    arr.data = ptr
    arr.grad = 0
    arr.shape[0] = rows
    arr.shape[1] = cols
    arr.strides[0] = cols * 4
    arr.strides[1] = 4
    arr.ndim = 2


def cache_episode_trajectory(episode):
    """Build and cache the static per-frame EnergyTrajectory ctypes template on an episode."""
    cache = getattr(episode, "_cache", None)
    if cache is None:
        return
    state = episode.state
    inertial = state.inertial.contiguous()
    current = state.positions.contiguous()
    trajectory = episode.solver.energy.build_trajectory(
        state.body_contact, state.collision_snapshot.contacts, 0.0, 0.0)
    trajectory.inertial = from_torch(inertial, dtype=wp.vec3)
    trajectory.current = from_torch(current, dtype=wp.vec3)
    cache.trajectory_ct = trajectory.__ctype__()
    cache.bins = episode.solver.energy.bins
    cache.pair_count = len(trajectory.vertices) + len(trajectory.first_edges)
    cache.refs = (state.body_contact, state.collision_snapshot, inertial, current)
    cache.clear_gradient()


@wp.kernel
def _closest_batch(candidate: wp.array2d[wp.vec3], current: wp.array2d[wp.vec3], next: wp.array2d[wp.vec3],
                   faces: wp.array2d[wp.int32], meshes: wp.array[wp.uint64],
                   points: wp.array2d[wp.vec3], motion: wp.array2d[wp.vec3], ids: wp.array2d[wp.int64],
                   bary: wp.array2d[wp.vec3], normals: wp.array2d[wp.vec3], clearance: wp.array2d[float]):
    row, i = wp.tid()
    p, d, face, weights, n, gap = contact_point(candidate[row, i], current[row], next[row], faces, meshes[row], 1.0e8)
    points[row, i] = p
    motion[row, i] = d
    ids[row, i] = face
    bary[row, i] = weights
    normals[row, i] = n
    clearance[row, i] = gap


@torch.no_grad()
def query_body_batch(queries, candidate, body_next, body_current):
    with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
        ids = [query.refit(body_next[row], update_bounds=False) for row, query in enumerate(queries)]
        meshes = torch.tensor(ids, dtype=torch.int64).to(candidate.device, non_blocking=True)
        tensors, outputs = allocate_contact_outputs(candidate)
        wp.launch(_closest_batch, candidate.shape[:2], inputs=[
            from_torch(candidate, dtype=wp.vec3), from_torch(body_current, dtype=wp.vec3),
            from_torch(body_next, dtype=wp.vec3), from_torch(queries[0].faces),
            from_torch(meshes, dtype=wp.uint64)], outputs=outputs)
        shape_count = len(queries[0].components)
        if shape_count == 1:
            return [BodyContact.single(*(tensor[row] for tensor in tensors)) for row in range(len(candidate))]
        shapes = wp.array([shape for query in queries for shape in query.shapes],
                          dtype=BodyShape, device=str(candidate.device))
        collisions = query_components(candidate, body_next, body_current, shapes, shape_count)
    return [BodyContact(*(tensor[row] for tensor in (*tensors, *collisions))) for row in range(len(candidate))]


@torch.no_grad()
def detect_batch(detectors, positions, radius):
    if not detectors:
        return []
    if len(set(detectors)) != len(detectors):
        return [detector.detect(x, radius, capture=False) for detector, x in zip(detectors, positions)]
    queries = [detector.get_query(x.float(), radius, detector.config.edge_eps, capture=False)
               for detector, x in zip(detectors, positions)]
    summaries = torch.stack([query.run(x) for query, x in zip(queries, positions)]).tolist()
    return [detector.collect_pairs(query, counts) for detector, query, counts in zip(detectors, queries, summaries)]


class BatchedEnergy:
    def __init__(self, episodes, body_stiffness, cloth_stiffness, *, cloth_pairs=None):
        self.episodes = episodes
        self.sizes = [len(e.solver.model.rest) for e in episodes]
        self.bins = max(e.solver.energy.bins for e in episodes)
        self.body_stiffness = float(body_stiffness)
        self.cloth_stiffness = float(cloth_stiffness)
        self.ctypes = []
        self.counts = []
        self._keepalive = []
        for row, episode in enumerate(episodes):
            override_pairs = None if cloth_pairs is None else cloth_pairs[row]
            cache = getattr(episode, "_cache", None)
            ct = None if (cache is None or override_pairs is not None) else cache.trajectory_ct
            if ct is None:
                pairs = episode.state.collision_snapshot.contacts if override_pairs is None else override_pairs
                trajectory = episode.solver.energy.build_trajectory(
                    episode.state.body_contact, pairs,
                    self.body_stiffness, self.cloth_stiffness if episode.cloth_contact else 0.0)
                inertial_t = episode.state.inertial.contiguous()
                current_t = episode.state.positions.contiguous()
                trajectory.inertial = from_torch(inertial_t, dtype=wp.vec3)
                trajectory.current = from_torch(current_t, dtype=wp.vec3)
                ct = trajectory.__ctype__()
                bins = episode.solver.energy.bins
                pair_count = len(trajectory.vertices) + len(trajectory.first_edges)
                self._keepalive.append((trajectory, pairs, inertial_t, current_t))
            else:
                bins = cache.bins
                pair_count = cache.pair_count
            cloth_k = self.cloth_stiffness if episode.cloth_contact else 0.0
            count = max(bins, pair_count) if cloth_k else bins
            ct.body_k = self.body_stiffness
            ct.cloth_k = cloth_k
            ct.count = count
            self.ctypes.append(ct)
            self.counts.append(count)
        self.count = max(self.counts)

    def _patch_io(self, candidate, grad, inertial, current, *, rows=None, values=None):
        cand_ptr = candidate.data_ptr()
        grad_ptr = grad.data_ptr()
        in_ptr = None if inertial is None else inertial.data_ptr()
        cur_ptr = None if current is None else current.data_ptr()
        val_ptr = None if values is None else values.data_ptr()
        val_row_bytes = _TOTAL_ENERGY_BINS * 4
        selected_set = None if rows is None else set(rows)
        active = []
        max_count = 0
        offset = 0
        for row, (ct, size, count) in enumerate(zip(self.ctypes, self.sizes, self.counts)):
            if selected_set is None or row in selected_set:
                byte_off = offset * 12
                _patch_vec3_1d(ct.x, cand_ptr + byte_off, size)
                if in_ptr is not None:
                    _patch_vec3_1d(ct.inertial, in_ptr + byte_off, size)
                if cur_ptr is not None:
                    _patch_vec3_1d(ct.current, cur_ptr + byte_off, size)
                if val_ptr is not None:
                    _patch_f32_2d(ct.values, val_ptr + row * val_row_bytes, 1, _TOTAL_ENERGY_BINS)
                _patch_vec3_1d(ct.summed_gradient, grad_ptr + byte_off, size)
                active.append(ct)
                if count > max_count:
                    max_count = count
            offset += size
        return active, max_count

    @torch.no_grad()
    def gradient(self, candidate, inertial=None, current=None, rows=None, out=None):
        grad = torch.zeros_like(candidate) if out is None else out.zero_()
        active, max_count = self._patch_io(candidate, grad, inertial, current, rows=rows)
        if active:
            with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
                dev_arr = _TRAJECTORY_BUFFER.upload(candidate.device, active)
                wp.launch(_physical_gradient_batch, (len(active), max_count), inputs=[dev_arr])
        return grad

    @torch.no_grad()
    def total_and_gradient(self, candidate, inertial=None, current=None):
        values = candidate.new_zeros((len(self.sizes), _TOTAL_ENERGY_BINS))
        grad = torch.zeros_like(candidate)
        active, max_count = self._patch_io(candidate, grad, inertial, current, values=values)
        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            dev_arr = _TRAJECTORY_BUFFER.upload(candidate.device, active)
            wp.launch(_physical_total_energy_batch, (len(active), max_count), inputs=[dev_arr])
        return values.sum(-1), grad

    def total_energy(
        self,
        candidate,
        node_ids,
        inertial=None,
        current=None,
        *,
        lengths=None,
        normalize_grad: bool = False,
        grad_norm_mode: str = "l2",
        grad_asinh_scale: float = 1.0,
        waste_grad=None,
        wall_dir=None,
        pinned=None,
    ):
        total, grad = self.total_and_gradient(candidate, inertial, current)
        if normalize_grad or grad_norm_mode != "l2" or waste_grad is not None or wall_dir is not None:
            return _TotalEnergyNormalized.apply(
                candidate, total, grad, node_ids, lengths, tuple(self.sizes),
                grad_norm_mode, grad_asinh_scale, waste_grad, wall_dir, pinned,
            ), grad
        return _TotalEnergy.apply(candidate, total, grad, node_ids), grad

    @torch.no_grad()
    def raw(self, candidate, inertial, current):
        values = candidate.new_zeros((len(self.sizes), 8, self.bins))
        gradients = candidate.new_zeros((8, len(candidate), 3))
        trajectories = [
            e.solver.energy.build_trajectory(
                e.state.body_contact, e.state.collision_snapshot.contacts,
                self.body_stiffness, self.cloth_stiffness if e.cloth_contact else 0.0)
            for e in self.episodes]
        offset = 0
        for row, (trajectory, size) in enumerate(zip(trajectories, self.sizes)):
            nodes = slice(offset, offset + size)
            set_trajectory_state(trajectory, candidate[nodes], inertial[nodes], current[nodes],
                                 values[row], gradients[:, nodes])
            offset += size
        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            dev_arr = wp.array(trajectories, dtype=EnergyTrajectory, device=str(candidate.device))
            wp.launch(_physical_energy_batch, (len(self.sizes), self.count), inputs=[dev_arr])
        return values.sum(-1), gradients

    def terms(self, candidate, inertial, current, node_ids):
        values, gradients = self.raw(candidate, inertial, current)
        return EnergyTerms.apply(candidate, values, gradients, node_ids)

