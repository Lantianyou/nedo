# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Adapted and modified from Newton (https://github.com/newton-physics/newton).

from dataclasses import dataclass

import numpy as np
import torch
import warp as wp

from ..state import ContactSnapshot
from ..warp_utils import KernelLauncher, from_torch, warp_stream
from .separators import ee_division_plane, plane_truncation_t, separation_eps, vt_division_plane

wp.set_module_options({"enable_backward": False})


# Conservative slack for division_plane's 5% minimum ratio (1 / (1 - 0.05) ~= 1 / 0.94).
_MARGIN_SCALE = wp.constant(1.0 / 0.94)


@dataclass(frozen=True)
class Projection:
    positions: torch.Tensor
    needs_refresh: torch.Tensor


@wp.func
def _expand_box(lo: wp.vec3, hi: wp.vec3, motion: float):
    scale = wp.max(1.0, wp.max(wp.max(wp.abs(lo)), wp.max(wp.abs(hi))))
    extent = wp.max(hi - lo)
    pad = (motion + 24.0 * separation_eps(scale) + 0.01 * extent) * _MARGIN_SCALE + 1.0e-5 * scale
    p = wp.vec3(pad, pad, pad)
    return lo - p, hi + p


@wp.func
def _aabbs_separated(lo0: wp.vec3, hi0: wp.vec3, lo1: wp.vec3, hi1: wp.vec3) -> bool:
    return (hi0[0] < lo1[0] or hi1[0] < lo0[0]
            or hi0[1] < lo1[1] or hi1[1] < lo0[1]
            or hi0[2] < lo1[2] or hi1[2] < lo0[2])


@wp.func
def _clip_vertex(vertex: int, pos: wp.vec3, delta: wp.vec3, normal: wp.vec3, plane: wp.vec3,
                 gamma: float, eps: float, fractions: wp.array[float]):
    t = plane_truncation_t(pos, delta, normal, plane, gamma, eps)
    if t < 1.0:
        wp.atomic_min(fractions, vertex, t)


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _build_prim_bounds(
    origin: wp.array[wp.vec3], displacement: wp.array[wp.vec3],
    faces: wp.array2d[wp.int32], edges: wp.array2d[wp.int32],
    face_bounds: wp.array2d[wp.vec3], edge_bounds: wp.array2d[wp.vec3],
):
    idx = wp.tid()
    if idx < face_bounds.shape[0]:
        a, b, c = faces[idx, 0], faces[idx, 1], faces[idx, 2]
        pa, pb, pc = origin[a], origin[b], origin[c]
        lo = wp.min(pa, wp.min(pb, pc))
        hi = wp.max(pa, wp.max(pb, pc))
        motion = wp.sqrt(wp.max(wp.length_sq(displacement[a]),
                                wp.max(wp.length_sq(displacement[b]), wp.length_sq(displacement[c]))))
        blo, bhi = _expand_box(lo, hi, motion)
        face_bounds[idx, 0] = blo
        face_bounds[idx, 1] = bhi
    if idx < edge_bounds.shape[0]:
        ea, eb = edges[idx, 0], edges[idx, 1]
        epa, epb = origin[ea], origin[eb]
        lo = wp.min(epa, epb)
        hi = wp.max(epa, epb)
        motion = wp.sqrt(wp.max(wp.length_sq(displacement[ea]), wp.length_sq(displacement[eb])))
        blo, bhi = _expand_box(lo, hi, motion)
        edge_bounds[idx, 0] = blo
        edge_bounds[idx, 1] = bhi


@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def _vt_truncate(origin: wp.array[wp.vec3], displacement: wp.array[wp.vec3],
                 vert_bounds: wp.array2d[wp.vec3], face_bounds: wp.array2d[wp.vec3],
                 faces: wp.array2d[wp.int32], vertex_ids: wp.array[wp.int32], face_ids: wp.array[wp.int32],
                 pair_counts: wp.array[int], stride: int, gamma: float, fractions: wp.array[float]):
    count = vertex_ids.shape[0]
    if pair_counts.shape[0] > 0:
        count = int(pair_counts[0])
    for pair in range(wp.tid(), count, stride):
        v = int(vertex_ids[pair])
        f = int(face_ids[pair])
        if _aabbs_separated(vert_bounds[v, 0], vert_bounds[v, 1], face_bounds[f, 0], face_bounds[f, 1]):
            continue
        t0, t1, t2 = faces[f, 0], faces[f, 1], faces[f, 2]
        dv, dt0, dt1, dt2 = displacement[v], displacement[t0], displacement[t1], displacement[t2]
        if (wp.length_sq(dv) == 0.0 and wp.length_sq(dt0) == 0.0
                and wp.length_sq(dt1) == 0.0 and wp.length_sq(dt2) == 0.0):
            continue
        pv, p0, p1, p2 = origin[v], origin[t0], origin[t1], origin[t2]
        valid, normal, plane, eps = vt_division_plane(pv, dv, p0, dt0, p1, dt1, p2, dt2)
        if valid:
            _clip_vertex(v, pv, dv, normal, plane, gamma, eps, fractions)
            _clip_vertex(t0, p0, dt0, -normal, plane, gamma, eps, fractions)
            _clip_vertex(t1, p1, dt1, -normal, plane, gamma, eps, fractions)
            _clip_vertex(t2, p2, dt2, -normal, plane, gamma, eps, fractions)


@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def _ee_truncate(origin: wp.array[wp.vec3], displacement: wp.array[wp.vec3],
                 edge_bounds: wp.array2d[wp.vec3],
                 edges: wp.array2d[wp.int32], edge_a: wp.array[wp.int32], edge_b: wp.array[wp.int32],
                 pair_counts: wp.array[int], stride: int, gamma: float, fractions: wp.array[float]):
    count = edge_a.shape[0]
    if pair_counts.shape[0] > 0:
        count = int(pair_counts[1])
    for pair in range(wp.tid(), count, stride):
        ea = int(edge_a[pair])
        eb = int(edge_b[pair])
        if _aabbs_separated(edge_bounds[ea, 0], edge_bounds[ea, 1], edge_bounds[eb, 0], edge_bounds[eb, 1]):
            continue
        a0, a1 = edges[ea, 0], edges[ea, 1]
        b0, b1 = edges[eb, 0], edges[eb, 1]
        da0, da1, db0, db1 = displacement[a0], displacement[a1], displacement[b0], displacement[b1]
        if (wp.length_sq(da0) == 0.0 and wp.length_sq(da1) == 0.0
                and wp.length_sq(db0) == 0.0 and wp.length_sq(db1) == 0.0):
            continue
        pa0, pa1, pb0, pb1 = origin[a0], origin[a1], origin[b0], origin[b1]
        valid, normal, plane, eps = ee_division_plane(pa0, da0, pa1, da1, pb0, db0, pb1, db1)
        if valid:
            _clip_vertex(a0, pa0, da0, normal, plane, gamma, eps, fractions)
            _clip_vertex(a1, pa1, da1, normal, plane, gamma, eps, fractions)
            _clip_vertex(b0, pb0, db0, -normal, plane, gamma, eps, fractions)
            _clip_vertex(b1, pb1, db1, -normal, plane, gamma, eps, fractions)


@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def _vt_kinematic_push(
    origin: wp.array[wp.vec3],
    displacement: wp.array[wp.vec3],
    vert_bounds: wp.array2d[wp.vec3],
    face_bounds: wp.array2d[wp.vec3],
    faces: wp.array2d[wp.int32],
    vertex_ids: wp.array[wp.int32],
    face_ids: wp.array[wp.int32],
    nv: int,
    nf: int,
    stride: int,
    gamma: float,
    push_sum: wp.array[wp.vec3],
    push_cnt: wp.array[float],
):
    count = vertex_ids.shape[0]
    for pair in range(wp.tid(), count, stride):
        v = int(vertex_ids[pair])
        f = int(face_ids[pair])
        if v < nv or f >= nf:
            continue
        if _aabbs_separated(vert_bounds[v, 0], vert_bounds[v, 1], face_bounds[f, 0], face_bounds[f, 1]):
            continue
        dv = displacement[v]
        if wp.length_sq(dv) <= 1.0e-18:
            continue
        t0, t1, t2 = faces[f, 0], faces[f, 1], faces[f, 2]
        dt0, dt1, dt2 = displacement[t0], displacement[t1], displacement[t2]
        pv, p0, p1, p2 = origin[v], origin[t0], origin[t1], origin[t2]
        valid, normal, plane, eps = vt_division_plane(pv, dv, p0, dt0, p1, dt1, p2, dt2)
        if valid:
            tv = plane_truncation_t(pv, dv, normal, plane, gamma, eps)
            if tv < 1.0:
                v_app = wp.max(-wp.dot(normal, dv), 0.0)
                excess = (1.0 - tv) * v_app
                if excess > 0.0:
                    push_vec = (-normal) * (1.15 * excess)
                    wp.atomic_add(push_sum, t0, push_vec)
                    wp.atomic_add(push_sum, t1, push_vec)
                    wp.atomic_add(push_sum, t2, push_vec)
                    wp.atomic_add(push_cnt, t0, 1.0)
                    wp.atomic_add(push_cnt, t1, 1.0)
                    wp.atomic_add(push_cnt, t2, 1.0)


@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def _ee_kinematic_push(
    origin: wp.array[wp.vec3],
    displacement: wp.array[wp.vec3],
    edge_bounds: wp.array2d[wp.vec3],
    edges: wp.array2d[wp.int32],
    edge_a: wp.array[wp.int32],
    edge_b: wp.array[wp.int32],
    ne: int,
    stride: int,
    gamma: float,
    push_sum: wp.array[wp.vec3],
    push_cnt: wp.array[float],
):
    count = edge_a.shape[0]
    for pair in range(wp.tid(), count, stride):
        ea = int(edge_a[pair])
        eb = int(edge_b[pair])
        is_ab = (ea < ne) and (eb >= ne)
        is_ba = (eb < ne) and (ea >= ne)
        if not (is_ab or is_ba):
            continue
        if _aabbs_separated(edge_bounds[ea, 0], edge_bounds[ea, 1], edge_bounds[eb, 0], edge_bounds[eb, 1]):
            continue
        a0, a1 = edges[ea, 0], edges[ea, 1]
        b0, b1 = edges[eb, 0], edges[eb, 1]
        da0, da1, db0, db1 = displacement[a0], displacement[a1], displacement[b0], displacement[b1]
        if is_ab:
            if wp.length_sq(db0) <= 1.0e-18 and wp.length_sq(db1) <= 1.0e-18:
                continue
        else:
            if wp.length_sq(da0) <= 1.0e-18 and wp.length_sq(da1) <= 1.0e-18:
                continue
        pa0, pa1, pb0, pb1 = origin[a0], origin[a1], origin[b0], origin[b1]
        valid, normal, plane, eps = ee_division_plane(pa0, da0, pa1, da1, pb0, db0, pb1, db1)
        if valid:
            if is_ab:
                tb0 = plane_truncation_t(pb0, db0, -normal, plane, gamma, eps)
                tb1 = plane_truncation_t(pb1, db1, -normal, plane, gamma, eps)
                tb = wp.min(tb0, tb1)
                if tb < 1.0:
                    b_app = wp.max(wp.max(wp.dot(normal, db0), wp.dot(normal, db1)), 0.0)
                    excess = (1.0 - tb) * b_app
                    if excess > 0.0:
                        push_vec = normal * (1.15 * excess)
                        wp.atomic_add(push_sum, a0, push_vec)
                        wp.atomic_add(push_sum, a1, push_vec)
                        wp.atomic_add(push_cnt, a0, 1.0)
                        wp.atomic_add(push_cnt, a1, 1.0)
            else:
                ta0 = plane_truncation_t(pa0, da0, normal, plane, gamma, eps)
                ta1 = plane_truncation_t(pa1, da1, normal, plane, gamma, eps)
                ta = wp.min(ta0, ta1)
                if ta < 1.0:
                    a_app = wp.max(wp.max(-wp.dot(normal, da0), -wp.dot(normal, da1)), 0.0)
                    excess = (1.0 - ta) * a_app
                    if excess > 0.0:
                        push_vec = (-normal) * (1.15 * excess)
                        wp.atomic_add(push_sum, b0, push_vec)
                        wp.atomic_add(push_sum, b1, push_vec)
                        wp.atomic_add(push_cnt, b0, 1.0)
                        wp.atomic_add(push_cnt, b1, 1.0)


@wp.kernel(module="unique", module_options={"fuse_fp": False, "enable_backward": False})
def _apply_truncation(
    reference: wp.array[wp.vec3], current: wp.array[wp.vec3],
    displacement: wp.array[wp.vec3], fractions: wp.array[float], radius: float,
    positions: wp.array[wp.vec3],
    refresh_radius: float, moved_start: int, refresh: wp.array[wp.int32],
):
    i = wp.tid()
    point = current[i]
    direction = displacement[i] * fractions[i]
    offset = point - reference[i]
    a = wp.dot(direction, direction)
    b = 2.0 * wp.dot(offset, direction)
    c = wp.dot(offset, offset) - radius * radius
    budget = float(1.0)
    if wp.length(offset + direction) > radius and a > 0.0:
        disc = wp.sqrt(wp.max(b * b - 4.0 * a * c, 0.0))
        # Avoid cancellation for small outward steps.
        root = float(0.0)
        if b >= 0.0:
            root = -2.0 * c / wp.max(b + disc, 1.0e-30)
        else:
            root = (-b + disc) / wp.max(2.0 * a, 1.0e-30)
        budget = wp.clamp(root, 0.0, 1.0)
    pos = point + direction * budget
    positions[i] = pos
    if budget < 1.0 or wp.length(pos - reference[i]) >= refresh_radius:
        wp.atomic_max(refresh, 0, 1)
    if moved_start >= 0 and i >= moved_start:
        if pos[0] != point[0] or pos[1] != point[1] or pos[2] != point[2]:
            wp.atomic_max(refresh, 1, 1)


@wp.kernel(module="unique", module_options={"fuse_fp": False, "enable_backward": False})
def _init_projection(proposed: wp.array[wp.vec3], origin: wp.array[wp.vec3],
                     displacement: wp.array[wp.vec3], vert_bounds: wp.array2d[wp.vec3],
                     fractions: wp.array[float], refresh: wp.array[wp.int32]):
    i = wp.tid()
    p = origin[i]
    d = proposed[i] - p
    displacement[i] = d
    blo, bhi = _expand_box(p, p, wp.length(d))
    vert_bounds[i, 0] = blo
    vert_bounds[i, 1] = bhi
    fractions[i] = 1.0
    if i == 0:
        refresh[0] = 0
        if refresh.shape[0] > 1:
            refresh[1] = 0


class DAT:
    """Divide and Truncate (DAT) to guarantee intersection-free vertex updates."""

    def __init__(self, model, *, query_radius=0.02, gamma=0.85):
        wp.init()
        self.launcher = KernelLauncher(max_blocks=wp.get_device(str(model.rest.device)).sm_count * 16)
        self.query_radius = query_radius
        self.gamma = gamma
        self._empty_counts = model.rest.new_empty(0, dtype=torch.int32)
        self._faces_i32 = model.faces.to(torch.int32).contiguous()
        self._edges_i32 = model.edges.to(torch.int32).contiguous()
        self._empty_counts_wp = from_torch(self._empty_counts)
        self._faces_wp = from_torch(self._faces_i32)
        self._edges_wp = from_torch(self._edges_i32)

        num_verts = len(model.rest)
        self._displacement = model.rest.new_empty((num_verts, 3))
        self._vert_bounds = model.rest.new_empty((num_verts, 2, 3))
        self._fractions = model.rest.new_empty(num_verts)
        self._face_bounds = model.rest.new_empty((len(self._faces_i32), 2, 3))
        self._edge_bounds = model.rest.new_empty((len(self._edges_i32), 2, 3))
        self._empty_bounds = model.rest.new_empty((0, 2, 3))
        self._disp_wp = from_torch(self._displacement, dtype=wp.vec3)
        self._vert_bounds_wp = from_torch(self._vert_bounds, dtype=wp.vec3)
        self._fractions_wp = from_torch(self._fractions)
        self._face_bounds_wp = from_torch(self._face_bounds, dtype=wp.vec3)
        self._edge_bounds_wp = from_torch(self._edge_bounds, dtype=wp.vec3)
        self._empty_bounds_wp = from_torch(self._empty_bounds, dtype=wp.vec3)

    @property
    def radius(self):
        return self.gamma * self.query_radius * 0.5

    @torch.no_grad()
    def project(self, snapshot: ContactSnapshot, proposed: torch.Tensor, current: torch.Tensor,
                *, pair_counts=None, track_moved_from: int = -1) -> Projection:
        positions = torch.empty_like(current, memory_format=torch.contiguous_format)
        refresh_len = 2 if track_moved_from >= 0 else 1
        refresh = torch.empty(refresh_len, device=current.device, dtype=torch.int32)

        origin_arg = (current, wp.vec3)
        counts_arg = self._empty_counts_wp if pair_counts is None else pair_counts

        pairs = snapshot.contacts
        vt_n = pairs.vertex_ids.numel()
        ee_n = pairs.edge_a.numel()

        with wp.ScopedStream(warp_stream(current.device), sync_enter=False, sync_exit=False):
            self.launcher.launch(_init_projection, len(current), [
                (proposed, wp.vec3), origin_arg, self._disp_wp,
                self._vert_bounds_wp, self._fractions_wp, refresh])
            if vt_n or ee_n:
                nf = len(self._faces_i32) if vt_n else 0
                ne = len(self._edges_i32) if ee_n else 0
                fb_wp = self._face_bounds_wp if vt_n else self._empty_bounds_wp
                eb_wp = self._edge_bounds_wp if ee_n else self._empty_bounds_wp
                self.launcher.launch(_build_prim_bounds, max(nf, ne), inputs=[
                    origin_arg, self._disp_wp, self._faces_wp, self._edges_wp, fb_wp, eb_wp])
                max_threads = self.launcher.max_blocks * 256
                if vt_n:
                    stride = min(vt_n, max_threads) if max_threads else vt_n
                    self.launcher.launch(_vt_truncate, stride, inputs=[
                        origin_arg, self._disp_wp, self._vert_bounds_wp, fb_wp, self._faces_wp,
                        pairs.vertex_ids, pairs.face_ids,
                        counts_arg, stride, self.gamma, self._fractions_wp])
                if ee_n:
                    stride = min(ee_n, max_threads) if max_threads else ee_n
                    self.launcher.launch(_ee_truncate, stride, inputs=[
                        origin_arg, self._disp_wp, eb_wp, self._edges_wp,
                        pairs.edge_a, pairs.edge_b,
                        counts_arg, stride, self.gamma, self._fractions_wp])
            self.launcher.launch(_apply_truncation, len(current), [
                (snapshot.reference, wp.vec3), origin_arg, self._disp_wp, self._fractions_wp,
                self.radius, (positions, wp.vec3), self.radius * (1 - 1e-6),
                track_moved_from, refresh])
        return Projection(positions, refresh)

    @torch.no_grad()
    def kinematic_cloth_push(
        self,
        snapshot: ContactSnapshot,
        current: torch.Tensor,
        nv: int,
        nf: int,
        ne: int,
        push_sum: torch.Tensor,
        push_cnt: torch.Tensor,
    ) -> None:
        """Compute O(3)-equivariant clearing displacement on deformable vertices blocking moving rigid primitives.

        Must be called immediately after :meth:`project` on the same ``(snapshot, current)`` so that
        ``self._disp_wp`` and primitive bounds are already populated.
        """
        push_sum.zero_()
        push_cnt.zero_()
        pairs = snapshot.contacts
        vt_n = pairs.vertex_ids.numel()
        ee_n = pairs.edge_a.numel()
        if not (vt_n or ee_n):
            return
        max_threads = self.launcher.max_blocks * 256
        origin_arg = (current, wp.vec3)
        push_sum_wp = from_torch(push_sum, dtype=wp.vec3)
        push_cnt_wp = from_torch(push_cnt)
        with wp.ScopedStream(warp_stream(current.device), sync_enter=False, sync_exit=False):
            if vt_n:
                stride = min(vt_n, max_threads) if max_threads else vt_n
                self.launcher.launch(_vt_kinematic_push, stride, inputs=[
                    origin_arg, self._disp_wp, self._vert_bounds_wp, self._face_bounds_wp,
                    self._faces_wp, pairs.vertex_ids, pairs.face_ids,
                    nv, nf, stride, self.gamma, push_sum_wp, push_cnt_wp,
                ])
            if ee_n:
                stride = min(ee_n, max_threads) if max_threads else ee_n
                self.launcher.launch(_ee_kinematic_push, stride, inputs=[
                    origin_arg, self._disp_wp, self._edge_bounds_wp, self._edges_wp,
                    pairs.edge_a, pairs.edge_b,
                    ne, stride, self.gamma, push_sum_wp, push_cnt_wp,
                ])


# ----------------------------------------------------------------------------------------------
# Rigid-body consistent DAT with anti-rotational-lock 6-DOF contact-pivot re-projection
# ----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RigidDATResult:
    """Output of a rigid-body consistent anti-rotational-lock DAT projection."""

    positions: torch.Tensor              # (N_global, 3) collision-free unified positions
    body_fractions: torch.Tensor         # (B,) Pass-1 scalar truncation fractions per ABD body
    reproject_passes: int                # Number of anti-lock re-projection passes executed
    reprojected_bodies: int              # Count of ABD bodies that benefited from pivot re-projection
    min_deform_fraction: float           # Minimum fraction among deformable vertices (1.0 if none)


def _rodrigues_so3(omega: torch.Tensor) -> torch.Tensor:
    """Exact SO(3) exponential map ``exp([omega]_x)`` for 3-vector ``omega`` (shape ``(3,)``)."""
    theta2 = (omega * omega).sum()
    eye = torch.eye(3, dtype=omega.dtype, device=omega.device)
    wx, wy, wz = omega[0], omega[1], omega[2]
    z = torch.zeros_like(wx)
    k = torch.stack((
        torch.stack((z, -wz, wy)),
        torch.stack((wz, z, -wx)),
        torch.stack((-wy, wx, z)),
    ))
    if float(theta2.item()) < 1e-16:
        return eye + k + 0.5 * (k @ k)
    theta = torch.sqrt(theta2)
    s = torch.sin(theta) / theta
    c = (1.0 - torch.cos(theta)) / theta2
    return eye + s * k + c * (k @ k)


def _polar_rotation(a_mat: torch.Tensor) -> torch.Tensor:
    """Closest proper rotation matrix ``R in SO(3)`` to a 3x3 affine matrix ``A``."""
    u, _s, vh = torch.linalg.svd(a_mat)
    r = u @ vh
    if float(torch.linalg.det(r).item()) < 0.0:
        u_fix = u.clone()
        u_fix[:, 2] = -u_fix[:, 2]
        r = u_fix @ vh
    return r


def _so3_log(r_mat: torch.Tensor) -> torch.Tensor:
    """Exact logarithm ``log(R) in so(3)`` returning axis-angle vector ``omega (3,)``."""
    tr = float(torch.trace(r_mat).item())
    cos_t = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
    vee = 0.5 * torch.stack((
        r_mat[2, 1] - r_mat[1, 2],
        r_mat[0, 2] - r_mat[2, 0],
        r_mat[1, 0] - r_mat[0, 1],
    ))
    sin_t = float(vee.norm().item())
    if sin_t < 1e-12:
        if cos_t >= 0.0:
            return vee
        # Near pi rotation: extract axis from symmetric part (R + I) / 2
        sym = 0.5 * (r_mat + torch.eye(3, dtype=r_mat.dtype, device=r_mat.device))
        col = int(torch.argmax(torch.diagonal(sym)).item())
        axis = sym[:, col]
        axis = axis / axis.norm().clamp_min(1e-12)
        return axis * float(torch.pi)
    theta = float(torch.atan2(torch.tensor(sin_t, dtype=torch.float64), torch.tensor(cos_t, dtype=torch.float64)).item())
    return vee * (theta / sin_t)


def _project_halfspaces_pgs(
    xi_0: torch.Tensor,
    normals_a: torch.Tensor,
    radii_gyr: float,
    *,
    max_sweeps: int = 300,
) -> torch.Tensor:
    """Project 6-DOF rigid twist ``xi_0 = (dt, domega)`` onto ``{xi : a_j^T xi >= 0}`` in pivot metric.

    Uses whitened coordinates ``tilde_xi = (dt, rho * domega)`` solved via exact dual Projected
    Gauss-Seidel with constraint deduplication so opposing narrow-slot constraints converge to
    machine precision even when nearly antiparallel.
    """
    m = int(normals_a.shape[0])
    if m == 0:
        return xi_0
    dt = xi_0.dtype
    dev = xi_0.device
    rho = max(float(radii_gyr), 1e-4)
    scale = torch.tensor([1.0, 1.0, 1.0, rho, rho, rho], dtype=dt, device=dev)
    inv_scale = 1.0 / scale

    xi_w = xi_0 * scale  # (6,)
    a_w = normals_a * inv_scale.unsqueeze(0)  # (M, 6)
    norms = a_w.norm(dim=-1, keepdim=True)
    valid = norms.squeeze(-1) > 1e-12
    if not bool(valid.any()):
        return xi_0
    a_norm = a_w[valid] / norms[valid]  # (K0, 6)

    # Deduplicate nearly identical constraint rows (e.g. multiple triangles sharing a corner)
    uniq_rows: list[torch.Tensor] = []
    for row in a_norm:
        if all(float(torch.dot(row, prev).item()) < 1.0 - 1e-6 for prev in uniq_rows):
            uniq_rows.append(row)
    a_hat = torch.stack(uniq_rows, dim=0)  # (K, 6)
    k = int(a_hat.shape[0])

    if k == 1:
        dot = float(torch.dot(a_hat[0], xi_w).item())
        if dot < 0.0:
            xi_w = xi_w - dot * a_hat[0]
        return xi_w * inv_scale

    # Exact finite active-set polish after PGS warm-start (exact to ~1e-16 in R^6 even for antiparallel walls!)
    lam = torch.zeros(k, dtype=dt, device=dev)
    xi_cur = xi_w.clone()
    for _ in range(max_sweeps):
        max_delta = 0.0
        for j in range(k):
            aj = a_hat[j]
            val = float(torch.dot(aj, xi_cur).item())
            new_lam = max(0.0, float(lam[j].item()) - val)
            dlam = new_lam - float(lam[j].item())
            if abs(dlam) > 1e-15:
                lam[j] = new_lam
                xi_cur = xi_cur + dlam * aj
                if abs(dlam) > max_delta:
                    max_delta = abs(dlam)
        if max_delta < 1e-14:
            break

    # Exact orthogonal projection onto active equality faces (eliminates any PGS residual < 1e-15)
    active_mask = (lam > 1e-14) | ((a_hat @ xi_cur) < -1e-14)
    for _ in range(k + 2):
        if not bool(active_mask.any()):
            break
        a_act = a_hat[active_mask]  # (m_a, 6)
        # Project xi_w onto null(a_act): xi_proj = xi_w - a_act^T @ lstsq(a_act^T, xi_w)
        # Note: a_act @ (xi_w - a_act^T c) = 0  <=>  a_act a_act^T c = a_act xi_w
        # Using SVD of a_act gives exact minimum-norm projection even if a_act is rank-deficient
        u_s, s_s, vh_s = torch.linalg.svd(a_act, full_matrices=False)
        tol_s = max(1e-12 * float(s_s[0].item()), 1e-15)
        rank_mask = s_s > tol_s
        if bool(rank_mask.any()):
            v_r = vh_s[rank_mask]  # (r, 6), orthonormal rows spanning row(a_act)
            xi_exact = xi_w - v_r.T @ (v_r @ xi_w)
        else:
            xi_exact = xi_w.clone()
        # Check if any inactive constraint is violated by xi_exact
        residuals = a_hat @ xi_exact
        min_res, min_idx = torch.min(residuals, dim=0)
        if float(min_res.item()) < -1e-13 and not bool(active_mask[min_idx].item()):
            active_mask[min_idx] = True
            continue
        xi_cur = xi_exact
        break

    return xi_cur * inv_scale


def _certify_sep_pt(
    axis: torch.Tensor,
    pos_pts: torch.Tensor,  # (P, 3)
    neg_pts: torch.Tensor,  # (Q, 3)
) -> tuple[bool, torch.Tensor, torch.Tensor, float]:
    """Certify oriented separating axis between two small point sets."""
    length = float(axis.norm().item())
    if length <= 1e-12:
        return False, torch.zeros_like(axis), neg_pts[0], 0.0
    n = axis / length
    origin = neg_pts[0]
    pos_proj = ((pos_pts - origin) * n).sum(dim=-1)
    neg_proj = ((neg_pts - origin) * n).sum(dim=-1)
    pos_min = float(pos_proj.min().item())
    neg_idx = int(torch.argmax(neg_proj).item())
    neg_max = float(neg_proj[neg_idx].item())
    gap = pos_min - neg_max
    return gap > 0.0, n, neg_pts[neg_idx], gap


def _certify_unoriented_pt(
    axis: torch.Tensor,
    pos_pts: torch.Tensor,
    neg_pts: torch.Tensor,
) -> tuple[bool, torch.Tensor, torch.Tensor, float]:
    ok, n, sup, gap = _certify_sep_pt(axis, pos_pts, neg_pts)
    if ok:
        return ok, n, sup, gap
    return _certify_sep_pt(-axis, pos_pts, neg_pts)


def _plane_trunc_scalar(
    p: torch.Tensor, dp: torch.Tensor, n: torch.Tensor, plane: torch.Tensor, gamma: float, eps: float
) -> float:
    s0 = float(torch.dot(n, p - plane).item()) - eps
    s1 = s0 + float(torch.dot(n, dp).item())
    if s0 < 0.0:
        return 1.0 if s1 >= s0 else 0.0
    if s1 >= 0.0:
        return 1.0
    return max(0.0, min(1.0, gamma * s0 / (s0 - s1)))


def _vt_division_plane_pt(
    pv: torch.Tensor, dv: torch.Tensor,
    p0: torch.Tensor, dt0: torch.Tensor,
    p1: torch.Tensor, dt1: torch.Tensor,
    p2: torch.Tensor, dt2: torch.Tensor,
) -> tuple[bool, torch.Tensor, torch.Tensor, float]:
    """Exact PyTorch VT separating division plane mirroring ``separators.py:vt_division_plane``."""
    from ..physics.abd.surface_ipc import _classify_vt

    scale = max(
        1.0,
        float(torch.stack((pv, p0, p1, p2)).abs().max().item()),
    )
    eps = max(1.0e-6, 4.0 * 1.1920929e-7 * scale)
    pos_pts = pv.unsqueeze(0)
    neg_pts = torch.stack((p0, p1, p2), dim=0)

    _reg, _bary, r_sep, _d2 = _classify_vt(pv[None], p0[None], p1[None], p2[None])
    ok, best_n, best_sup, best_gap = _certify_unoriented_pt(r_sep[0], pos_pts, neg_pts)
    if not (ok and best_gap >= 2.0 * eps):
        if not ok:
            best_n, best_sup, best_gap = torch.zeros_like(pv), p0, 0.0
        ab, ac, bc = p1 - p0, p2 - p0, p2 - p1
        fn = torch.linalg.cross(ab, ac)
        fn_len = float(fn.norm().item())
        if fn_len > 1e-12:
            fn = fn / fn_len
            for axis in (fn, torch.linalg.cross(fn, ab), torch.linalg.cross(fn, ac), torch.linalg.cross(fn, bc)):
                ok_i, ni, sup_i, gap_i = _certify_unoriented_pt(axis, pos_pts, neg_pts)
                if ok_i and gap_i > best_gap:
                    best_n, best_sup, best_gap = ni, sup_i, gap_i

    if best_gap <= 0.0:
        return False, torch.zeros_like(pv), pv, eps

    v_app = max(-float(torch.dot(best_n, dv).item()), 0.0)
    t_app = max(
        float(torch.dot(best_n, dt0).item()),
        float(torch.dot(best_n, dt1).item()),
        float(torch.dot(best_n, dt2).item()),
        0.0,
    )
    ratio = 0.5
    if best_gap >= 2.0 * eps:
        tot = v_app + t_app
        if tot > 0.0:
            ratio = t_app / tot
        lo = max(0.05, eps / best_gap)
        ratio = max(lo, min(1.0 - lo, ratio))
    plane = best_sup + (ratio * best_gap) * best_n
    return True, best_n, plane, eps


def _ee_division_plane_pt(
    pa0: torch.Tensor, da0: torch.Tensor, pa1: torch.Tensor, da1: torch.Tensor,
    pb0: torch.Tensor, db0: torch.Tensor, pb1: torch.Tensor, db1: torch.Tensor,
) -> tuple[bool, torch.Tensor, torch.Tensor, float]:
    """Exact PyTorch EE separating division plane mirroring ``separators.py:ee_division_plane``."""
    from ..physics.abd.surface_ipc import _classify_ee

    scale = max(
        1.0,
        float(torch.stack((pa0, pa1, pb0, pb1)).abs().max().item()),
    )
    eps = max(1.0e-6, 4.0 * 1.1920929e-7 * scale)
    pos_pts = torch.stack((pa0, pa1), dim=0)
    neg_pts = torch.stack((pb0, pb1), dim=0)

    _reg, _s, _t, r_sep, _d2 = _classify_ee(pa0[None], pa1[None], pb0[None], pb1[None])
    axis0 = r_sep[0]
    ok, best_n, best_sup, best_gap = _certify_unoriented_pt(axis0, pos_pts, neg_pts)
    if not (ok and best_gap >= 2.0 * eps):
        if not ok:
            best_n, best_sup, best_gap = torch.zeros_like(pa0), pb0, 0.0
        da = pa1 - pa0
        db = pb1 - pb0
        da2 = float(torch.dot(da, da).item())
        db2 = float(torch.dot(db, db).item())
        cand_axes = [torch.linalg.cross(db, da)]
        if da2 > 1e-18:
            cand_axes.append(axis0 - (torch.dot(axis0, da) / da2) * da)
        if db2 > 1e-18:
            cand_axes.append(axis0 - (torch.dot(axis0, db) / db2) * db)
        for p_a in (pa0, pa1):
            t_b = max(0.0, min(1.0, float(torch.dot(p_a - pb0, db).item()) / max(db2, 1e-18)))
            cand_axes.append(p_a - (pb0 + t_b * db))
        for p_b in (pb0, pb1):
            t_a = max(0.0, min(1.0, float(torch.dot(p_b - pa0, da).item()) / max(da2, 1e-18)))
            cand_axes.append((pa0 + t_a * da) - p_b)
        for axis in cand_axes:
            ok_i, ni, sup_i, gap_i = _certify_unoriented_pt(axis, pos_pts, neg_pts)
            if ok_i and gap_i > best_gap:
                best_n, best_sup, best_gap = ni, sup_i, gap_i

    if best_gap <= 0.0:
        return False, torch.zeros_like(pa0), pa0, eps

    a_app = max(-float(torch.dot(best_n, da0).item()), -float(torch.dot(best_n, da1).item()), 0.0)
    b_app = max(float(torch.dot(best_n, db0).item()), float(torch.dot(best_n, db1).item()), 0.0)
    ratio = 0.5
    if best_gap >= 2.0 * eps:
        tot = a_app + b_app
        if tot > 0.0:
            ratio = b_app / tot
        lo = max(0.05, eps / best_gap)
        ratio = max(lo, min(1.0 - lo, ratio))
    plane = best_sup + (ratio * best_gap) * best_n
    return True, best_n, plane, eps


def count_surface_edge_triangle_intersections(
    x_surf: torch.Tensor,
    faces: torch.Tensor,
    edges: torch.Tensor,
    surface_body_ids: torch.Tensor,
    surface_domain_ids: torch.Tensor,
    *,
    self_contact: bool = True,
    tol: float = 1e-10,
) -> int:
    """Exact Moller-Trumbore edge-triangle intersection counter between distinct bodies/non-incident pairs."""
    if faces.numel() == 0 or edges.numel() == 0:
        return 0
    x = x_surf.detach().to(dtype=torch.float64)
    f = faces.to(device=x.device, dtype=torch.int64)
    e = edges.to(device=x.device, dtype=torch.int64)
    vb = surface_body_ids.to(device=x.device, dtype=torch.int64)
    vd = surface_domain_ids.to(device=x.device, dtype=torch.int64)

    e_pts = x[e]  # (E, 2, 3)
    f_pts = x[f]  # (F, 3, 3)
    e_lo, e_hi = e_pts.amin(dim=1), e_pts.amax(dim=1)
    f_lo, f_hi = f_pts.amin(dim=1), f_pts.amax(dim=1)

    overlap = (
        (e_hi[:, None, 0] >= f_lo[None, :, 0] - tol) & (e_lo[:, None, 0] <= f_hi[None, :, 0] + tol)
        & (e_hi[:, None, 1] >= f_lo[None, :, 1] - tol) & (e_lo[:, None, 1] <= f_hi[None, :, 1] + tol)
        & (e_hi[:, None, 2] >= f_lo[None, :, 2] - tol) & (e_lo[:, None, 2] <= f_hi[None, :, 2] + tol)
    )
    eb = vb[e[:, 0]]
    fb = vb[f[:, 0]]
    overlap &= ~((eb[:, None] >= 0) & (eb[:, None] == fb[None, :]))
    if not self_contact:
        overlap &= vd[e[:, 0], None] != vd[f[:, 0]][None, :]
    # Exclude incident edge-triangle pairs sharing any vertex
    inc = (
        (e[:, 0:1] == f[None, :, 0]) | (e[:, 0:1] == f[None, :, 1]) | (e[:, 0:1] == f[None, :, 2])
        | (e[:, 1:2] == f[None, :, 0]) | (e[:, 1:2] == f[None, :, 1]) | (e[:, 1:2] == f[None, :, 2])
    )
    overlap &= ~inc
    pairs = overlap.nonzero(as_tuple=False)
    if pairs.numel() == 0:
        return 0

    ei = pairs[:, 0]
    fi = pairs[:, 1]
    p0 = x[e[ei, 0]]
    d = x[e[ei, 1]] - p0
    v0 = x[f[fi, 0]]
    v1 = x[f[fi, 1]]
    v2 = x[f[fi, 2]]
    e1 = v1 - v0
    e2 = v2 - v0
    h = torch.linalg.cross(d, e2, dim=-1)
    a = (e1 * h).sum(dim=-1)
    non_par = a.abs() > 1e-14
    inv_a = torch.where(non_par, 1.0 / torch.where(non_par, a, torch.ones_like(a)), torch.zeros_like(a))
    s = p0 - v0
    u = inv_a * (s * h).sum(dim=-1)
    q = torch.linalg.cross(s, e1, dim=-1)
    v = inv_a * (d * q).sum(dim=-1)
    t = inv_a * (e2 * q).sum(dim=-1)
    hit = non_par & (u >= -tol) & (v >= -tol) & (u + v <= 1.0 + tol) & (t >= -tol) & (t <= 1.0 + tol)
    return int(hit.sum().item())


class RigidConsistentDAT:
    """Rigid-body consistent Divide-and-Truncate with anti-rotational-lock pivot re-projection.

    Guarantees:
      1. Zero surface tearing on ABD embedded meshes (every ABD body updates through its 4 affine nodes).
      2. Zero penetration & zero tunneling (every sub-step is certified by exact separating planes).
      3. Anti-rotational-lock: when an ABD body is truncated in a narrow gap / slot, the remaining
         6-DOF rigid twist ``(dt, domega)`` is projected onto the active blocking contact half-spaces
         ``n_j . (dt + domega x r_j) >= 0`` in kinetic-energy metric, converted to an exact SO(3)
         Rodrigues update (preserving ``||A^T A - I||_F``), and re-certified by separating-plane DAT.
    """

    def __init__(
        self,
        surface_ipc,
        *,
        abd_extents: torch.Tensor | None = None,
        pinned: torch.Tensor | None = None,
        query_radius: float = 0.02,
        gamma: float = 0.85,
        max_reproject_passes: int = 3,
        max_substep_angle: float = 0.08,
        enable_reprojection: bool = True,
        use_warp: bool = True,
    ) -> None:
        self.surface_ipc = surface_ipc
        self.abd_extents = None if abd_extents is None else abd_extents.detach().to(dtype=torch.float64)
        self.pinned = None if pinned is None else pinned.detach().to(dtype=torch.bool)
        self.query_radius = float(query_radius)
        self.gamma = float(gamma)
        self.max_reproject_passes = max(0, int(max_reproject_passes))
        self.max_substep_angle = float(max_substep_angle)
        self.enable_reprojection = bool(enable_reprojection)
        self.use_warp = bool(use_warp)
        self._warp_ws = None

        # Precompute deformable surface indices once (eliminates per-call .nonzero() host syncs)
        dev = surface_ipc.device
        def_mask = ~surface_ipc._is_abd_vert.to(device=dev)
        self._def_s = def_mask.nonzero().flatten().contiguous()
        self._def_g = surface_ipc.surface_global_nodes.to(device=dev)[self._def_s].contiguous()
        self._has_deform = int(self._def_s.numel()) > 0

        # Precompute per-body radius of gyration & static metadata for kinetic-energy 6-DOF QP metric
        nb = int(surface_ipc.num_abd_bodies)
        off = int(surface_ipc.abd_offset)
        if nb > 0:
            if self.abd_extents is not None and self.abd_extents.shape[0] == nb:
                # Box inertia radius of gyration sqrt((wx^2 + wy^2 + wz^2) / 18)
                self._radii_gyr = torch.sqrt((self.abd_extents.square().sum(dim=-1) / 18.0).clamp_min(1e-8))
            elif surface_ipc.abd_lengths is not None:
                self._radii_gyr = surface_ipc.abd_lengths.detach().to(dtype=torch.float64) * 0.5
            else:
                self._radii_gyr = torch.ones(nb, dtype=torch.float64, device=dev)
            self._radii_gyr_np = self._radii_gyr.detach().cpu().numpy()
            self._lengths_np = (
                surface_ipc.abd_lengths.detach().to(dtype=torch.float64).cpu().numpy()
                if surface_ipc.abd_lengths is not None
                else np.ones(nb, dtype=np.float64)
            )
            if self.pinned is not None:
                pin_abd = self.pinned[off : off + 4 * nb].reshape(nb, 4).any(dim=1)
                self._pinned_body_np = pin_abd.detach().cpu().numpy()
            else:
                self._pinned_body_np = np.zeros(nb, dtype=bool)
        else:
            self._radii_gyr = torch.empty(0, dtype=torch.float64, device=dev)
            self._radii_gyr_np = np.empty(0, dtype=np.float64)
            self._lengths_np = np.empty(0, dtype=np.float64)
            self._pinned_body_np = np.empty(0, dtype=bool)

    def _get_warp_workspace(self):
        if self._warp_ws is None:
            from .rigid_dat_kernels import RigidDATWarpWorkspace

            self._warp_ws = RigidDATWarpWorkspace(self.surface_ipc)
        return self._warp_ws

    def _compute_pass_truncation_warp(
        self,
        x_cur_global: torch.Tensor,
        x_prop_global: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]]:
        """GPU Warp BVH exact float64 separating-plane DAT pass (zero per-hit host syncs)."""
        ipc = self.surface_ipc
        nv = ipc.num_surface_verts
        nb = ipc.num_abd_bodies
        dev = x_cur_global.device
        if nv == 0:
            return (
                torch.ones(0, dtype=torch.float64, device=dev),
                torch.ones(nb, dtype=torch.float64, device=dev),
                {},
            )

        x_cur_s = ipc.embed_surface(x_cur_global)
        x_prop_s = ipc.embed_surface(x_prop_global)
        ws = self._get_warp_workspace()
        vert_fracs, body_fracs, n_planes, out_bid, out_vid, out_n, out_t = ws.compute_pass(
            x_cur_s, x_prop_s, self.gamma
        )

        blocking_planes: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        if n_planes > 0:
            bids_np = out_bid[:n_planes].cpu().numpy()
            vids_np = out_vid[:n_planes].cpu().numpy()
            ns_np = out_n[:n_planes].cpu().numpy()
            ts_np = out_t[:n_planes].cpu().numpy()
            for bid in np.unique(bids_np):
                mask = bids_np == bid
                blocking_planes[int(bid)] = (vids_np[mask], ns_np[mask], ts_np[mask])

        return vert_fracs, body_fracs, blocking_planes

    def _compute_pass_truncation(
        self,
        x_cur_global: torch.Tensor,
        x_prop_global: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[int, list[tuple[int, torch.Tensor, float]]]]:
        """Run one exact separating-plane DAT pass on the unified surface mesh.

        Returns:
            vert_fracs: ``(V_s,)`` per-surface-vertex truncation fractions in ``[0, 1]``.
            body_fracs: ``(B,)`` rigid-body consistent minimum truncation fractions in ``[0, 1]``.
            blocking_planes: dict ``body_id -> list[(surf_vert_id, safe_normal_3d, t_vert)]``.
        """
        ipc = self.surface_ipc
        dev = x_cur_global.device
        x_cur_s = ipc.embed_surface(x_cur_global)
        x_prop_s = ipc.embed_surface(x_prop_global)
        dx_s = x_prop_s - x_cur_s

        nv = ipc.num_surface_verts
        nb = ipc.num_abd_bodies
        vert_fracs = torch.ones(nv, dtype=torch.float64, device=dev)
        body_fracs = torch.ones(nb, dtype=torch.float64, device=dev)
        blocking_planes: dict[int, list[tuple[int, torch.Tensor, float]]] = {}

        if nv == 0:
            return vert_fracs, body_fracs, blocking_planes

        max_motion = float(dx_s.norm(dim=-1).max().item()) if nv > 0 else 0.0
        if max_motion <= 1e-15:
            return vert_fracs, body_fracs, blocking_planes

        # Swept-AABB broadphase radius covers full displacement plus safety margin
        search_r = max(self.query_radius, 2.0 * max_motion + 4.0 * float(ipc.config.d_hat))
        vt_v, vt_f, ee_a, ee_b = ipc.detect_candidates(x_cur_s, search_radius=search_r)

        faces = ipc.faces.to(device=dev)
        edges = ipc.edges.to(device=dev)
        v_body = ipc.surface_body_ids.to(device=dev)
        gamma = self.gamma

        def _record_clip(vid: int, pos: torch.Tensor, disp: torch.Tensor, normal: torch.Tensor,
                         plane: torch.Tensor, eps: float) -> None:
            t = _plane_trunc_scalar(pos, disp, normal, plane, gamma, eps)
            if t < 1.0:
                if t < float(vert_fracs[vid].item()):
                    vert_fracs[vid] = t
                bid = int(v_body[vid].item())
                if bid >= 0:
                    if t < float(body_fracs[bid].item()):
                        body_fracs[bid] = t
                    blocking_planes.setdefault(bid, []).append((vid, normal.clone(), t))

        # Exact VT separating planes (vectorized batch fast-path + scalar fallback for degenerate pairs)
        if vt_v.numel() > 0:
            from ..physics.abd.surface_ipc import _classify_vt

            t0_i, t1_i, t2_i = faces[vt_f, 0], faces[vt_f, 1], faces[vt_f, 2]
            dv_b, dt0_b, dt1_b, dt2_b = dx_s[vt_v], dx_s[t0_i], dx_s[t1_i], dx_s[t2_i]
            moving = (
                (dv_b * dv_b).sum(dim=-1)
                + (dt0_b * dt0_b).sum(dim=-1)
                + (dt1_b * dt1_b).sum(dim=-1)
                + (dt2_b * dt2_b).sum(dim=-1)
            ) > 0.0
            if bool(moving.any()):
                v_m = vt_v[moving]
                t0_m, t1_m, t2_m = t0_i[moving], t1_i[moving], t2_i[moving]
                pv_m, p0_m, p1_m, p2_m = x_cur_s[v_m], x_cur_s[t0_m], x_cur_s[t1_m], x_cur_s[t2_m]
                dv_m, dt0_m, dt1_m, dt2_m = dv_b[moving], dt0_b[moving], dt1_b[moving], dt2_b[moving]
                lo_v = torch.minimum(pv_m, pv_m + dv_m)
                hi_v = torch.maximum(pv_m, pv_m + dv_m)
                lo_f = torch.minimum(
                    torch.minimum(p0_m, p0_m + dt0_m),
                    torch.minimum(torch.minimum(p1_m, p1_m + dt1_m), torch.minimum(p2_m, p2_m + dt2_m)),
                )
                hi_f = torch.maximum(
                    torch.maximum(p0_m, p0_m + dt0_m),
                    torch.maximum(torch.maximum(p1_m, p1_m + dt1_m), torch.maximum(p2_m, p2_m + dt2_m)),
                )
                ov = ~((hi_v < lo_f - 1e-4) | (hi_f < lo_v - 1e-4)).any(dim=-1)
                if bool(ov.any()):
                    v_a, t0_a, t1_a, t2_a = v_m[ov], t0_m[ov], t1_m[ov], t2_m[ov]
                    pv_a, p0_a, p1_a, p2_a = pv_m[ov], p0_m[ov], p1_m[ov], p2_m[ov]
                    dv_a, dt0_a, dt1_a, dt2_a = dv_m[ov], dt0_m[ov], dt1_m[ov], dt2_m[ov]

                    _reg, _bary, r_sep, _d2 = _classify_vt(pv_a, p0_a, p1_a, p2_a)
                    r_len = r_sep.norm(dim=-1)
                    n_pos = r_sep / r_len.clamp_min(1e-30).unsqueeze(-1)
                    # Check +n_pos and -n_pos separation between {pv} and {p0, p1, p2}
                    tri_pts = torch.stack((p0_a, p1_a, p2_a), dim=1)  # (K, 3, 3)
                    origin = p0_a
                    pos_p = ((pv_a - origin) * n_pos).sum(dim=-1)
                    neg_p = ((tri_pts - origin.unsqueeze(1)) * n_pos.unsqueeze(1)).sum(dim=-1)
                    neg_max_p, neg_idx_p = neg_p.max(dim=-1)
                    gap_p = pos_p - neg_max_p
                    ok_p = (r_len > 1e-12) & (gap_p > 0.0)

                    pos_m = -pos_p
                    neg_m = -neg_p
                    neg_max_m, neg_idx_m = neg_m.max(dim=-1)
                    gap_m = pos_m - neg_max_m
                    ok_m = (~ok_p) & (r_len > 1e-12) & (gap_m > 0.0)

                    best_n = torch.where(ok_p.unsqueeze(-1), n_pos, -n_pos)
                    best_gap = torch.where(ok_p, gap_p, torch.where(ok_m, gap_m, torch.zeros_like(gap_p)))
                    best_idx = torch.where(ok_p, neg_idx_p, neg_idx_m)
                    ar_k = torch.arange(v_a.shape[0], device=dev)
                    best_sup = tri_pts[ar_k, best_idx]

                    scale = torch.maximum(
                        torch.ones_like(best_gap),
                        torch.stack((pv_a, p0_a, p1_a, p2_a), dim=1).abs().amax(dim=(1, 2)),
                    )
                    eps_v = (4.0 * 1.1920929e-7 * scale).clamp_min(1.0e-6)
                    fast_ok = (ok_p | ok_m) & (best_gap >= 2.0 * eps_v)

                    if bool(fast_ok.any()):
                        n_f = best_n[fast_ok]
                        gap_f = best_gap[fast_ok]
                        sup_f = best_sup[fast_ok]
                        eps_f = eps_v[fast_ok]
                        pv_f, p0_f, p1_f, p2_f = pv_a[fast_ok], p0_a[fast_ok], p1_a[fast_ok], p2_a[fast_ok]
                        dv_f, dt0_f, dt1_f, dt2_f = dv_a[fast_ok], dt0_a[fast_ok], dt1_a[fast_ok], dt2_a[fast_ok]
                        v_f, t0_f, t1_f, t2_f = v_a[fast_ok], t0_a[fast_ok], t1_a[fast_ok], t2_a[fast_ok]

                        v_app = (-(n_f * dv_f).sum(dim=-1)).clamp_min(0.0)
                        t_app = torch.maximum(
                            torch.maximum((n_f * dt0_f).sum(dim=-1), (n_f * dt1_f).sum(dim=-1)),
                            (n_f * dt2_f).sum(dim=-1),
                        ).clamp_min(0.0)
                        tot = v_app + t_app
                        ratio = torch.where(tot > 0.0, t_app / tot.clamp_min(1e-30), torch.full_like(tot, 0.5))
                        lo_r = (eps_f / gap_f).clamp_min(0.05)
                        ratio = torch.minimum(1.0 - lo_r, torch.maximum(lo_r, ratio))
                        plane_f = sup_f + (ratio * gap_f).unsqueeze(-1) * n_f

                        def _vec_trunc(p_t: torch.Tensor, dp_t: torch.Tensor, n_t: torch.Tensor) -> torch.Tensor:
                            s0 = ((p_t - plane_f) * n_t).sum(dim=-1) - eps_f
                            s1 = s0 + (dp_t * n_t).sum(dim=-1)
                            t_neg = torch.where(s1 >= s0, torch.ones_like(s0), torch.zeros_like(s0))
                            t_cross = (gamma * s0 / (s0 - s1).clamp_min(1e-30)).clamp(0.0, 1.0)
                            return torch.where(s0 < 0.0, t_neg, torch.where(s1 >= 0.0, torch.ones_like(s0), t_cross))

                        for vids_c, p_c, dp_c, n_c in (
                            (v_f, pv_f, dv_f, n_f),
                            (t0_f, p0_f, dt0_f, -n_f),
                            (t1_f, p1_f, dt1_f, -n_f),
                            (t2_f, p2_f, dt2_f, -n_f),
                        ):
                            tc = _vec_trunc(p_c, dp_c, n_c)
                            hit = tc < 1.0
                            if bool(hit.any()):
                                hit_idx = hit.nonzero().flatten()
                                for h_i in hit_idx.tolist():
                                    vid_h = int(vids_c[h_i].item())
                                    th = float(tc[h_i].item())
                                    if th < float(vert_fracs[vid_h].item()):
                                        vert_fracs[vid_h] = th
                                    bid_h = int(v_body[vid_h].item())
                                    if bid_h >= 0:
                                        if th < float(body_fracs[bid_h].item()):
                                            body_fracs[bid_h] = th
                                        blocking_planes.setdefault(bid_h, []).append((vid_h, n_c[h_i].clone(), th))

                    # Exact scalar fallback for any rare near-touching / degenerate pairs
                    if bool((~fast_ok).any()):
                        for idx_fb in (~fast_ok).nonzero().flatten().tolist():
                            valid, normal, plane, eps = _vt_division_plane_pt(
                                pv_a[idx_fb], dv_a[idx_fb], p0_a[idx_fb], dt0_a[idx_fb],
                                p1_a[idx_fb], dt1_a[idx_fb], p2_a[idx_fb], dt2_a[idx_fb],
                            )
                            if valid:
                                _record_clip(int(v_a[idx_fb].item()), pv_a[idx_fb], dv_a[idx_fb], normal, plane, eps)
                                _record_clip(int(t0_a[idx_fb].item()), p0_a[idx_fb], dt0_a[idx_fb], -normal, plane, eps)
                                _record_clip(int(t1_a[idx_fb].item()), p1_a[idx_fb], dt1_a[idx_fb], -normal, plane, eps)
                                _record_clip(int(t2_a[idx_fb].item()), p2_a[idx_fb], dt2_a[idx_fb], -normal, plane, eps)

        # Exact EE separating planes (vectorized batch fast-path + scalar fallback for degenerate pairs)
        if ee_a.numel() > 0:
            from ..physics.abd.surface_ipc import _classify_ee

            a0_i, a1_i = edges[ee_a, 0], edges[ee_a, 1]
            b0_i, b1_i = edges[ee_b, 0], edges[ee_b, 1]
            da0_b, da1_b, db0_b, db1_b = dx_s[a0_i], dx_s[a1_i], dx_s[b0_i], dx_s[b1_i]
            moving = (
                (da0_b * da0_b).sum(dim=-1)
                + (da1_b * da1_b).sum(dim=-1)
                + (db0_b * db0_b).sum(dim=-1)
                + (db1_b * db1_b).sum(dim=-1)
            ) > 0.0
            if bool(moving.any()):
                a0_m, a1_m, b0_m, b1_m = a0_i[moving], a1_i[moving], b0_i[moving], b1_i[moving]
                pa0_m, pa1_m, pb0_m, pb1_m = x_cur_s[a0_m], x_cur_s[a1_m], x_cur_s[b0_m], x_cur_s[b1_m]
                da0_m, da1_m, db0_m, db1_m = da0_b[moving], da1_b[moving], db0_b[moving], db1_b[moving]
                lo_a = torch.minimum(torch.minimum(pa0_m, pa0_m + da0_m), torch.minimum(pa1_m, pa1_m + da1_m))
                hi_a = torch.maximum(torch.maximum(pa0_m, pa0_m + da0_m), torch.maximum(pa1_m, pa1_m + da1_m))
                lo_b = torch.minimum(torch.minimum(pb0_m, pb0_m + db0_m), torch.minimum(pb1_m, pb1_m + db1_m))
                hi_b = torch.maximum(torch.maximum(pb0_m, pb0_m + db0_m), torch.maximum(pb1_m, pb1_m + db1_m))
                ov = ~((hi_a < lo_b - 1e-4) | (hi_b < lo_a - 1e-4)).any(dim=-1)
                if bool(ov.any()):
                    a0_a, a1_a, b0_a, b1_a = a0_m[ov], a1_m[ov], b0_m[ov], b1_m[ov]
                    pa0_a, pa1_a, pb0_a, pb1_a = pa0_m[ov], pa1_m[ov], pb0_m[ov], pb1_m[ov]
                    da0_a, da1_a, db0_a, db1_a = da0_m[ov], da1_m[ov], db0_m[ov], db1_m[ov]

                    _reg, _s, _t, r_sep, _d2 = _classify_ee(pa0_a, pa1_a, pb0_a, pb1_a)
                    r_len = r_sep.norm(dim=-1)
                    n_pos = r_sep / r_len.clamp_min(1e-30).unsqueeze(-1)
                    pos_pts = torch.stack((pa0_a, pa1_a), dim=1)  # (K, 2, 3)
                    neg_pts = torch.stack((pb0_a, pb1_a), dim=1)  # (K, 2, 3)
                    origin = pb0_a
                    pos_p = ((pos_pts - origin.unsqueeze(1)) * n_pos.unsqueeze(1)).sum(dim=-1)
                    neg_p = ((neg_pts - origin.unsqueeze(1)) * n_pos.unsqueeze(1)).sum(dim=-1)
                    pos_min_p = pos_p.min(dim=-1).values
                    neg_max_p, neg_idx_p = neg_p.max(dim=-1)
                    gap_p = pos_min_p - neg_max_p
                    ok_p = (r_len > 1e-12) & (gap_p > 0.0)

                    pos_min_m = (-pos_p).min(dim=-1).values
                    neg_max_m, neg_idx_m = (-neg_p).max(dim=-1)
                    gap_m = pos_min_m - neg_max_m
                    ok_m = (~ok_p) & (r_len > 1e-12) & (gap_m > 0.0)

                    best_n = torch.where(ok_p.unsqueeze(-1), n_pos, -n_pos)
                    best_gap = torch.where(ok_p, gap_p, torch.where(ok_m, gap_m, torch.zeros_like(gap_p)))
                    best_idx = torch.where(ok_p, neg_idx_p, neg_idx_m)
                    ar_k = torch.arange(a0_a.shape[0], device=dev)
                    best_sup = neg_pts[ar_k, best_idx]

                    scale = torch.maximum(
                        torch.ones_like(best_gap),
                        torch.stack((pa0_a, pa1_a, pb0_a, pb1_a), dim=1).abs().amax(dim=(1, 2)),
                    )
                    eps_v = (4.0 * 1.1920929e-7 * scale).clamp_min(1.0e-6)
                    fast_ok = (ok_p | ok_m) & (best_gap >= 2.0 * eps_v)

                    if bool(fast_ok.any()):
                        n_f = best_n[fast_ok]
                        gap_f = best_gap[fast_ok]
                        sup_f = best_sup[fast_ok]
                        eps_f = eps_v[fast_ok]
                        pa0_f, pa1_f, pb0_f, pb1_f = pa0_a[fast_ok], pa1_a[fast_ok], pb0_a[fast_ok], pb1_a[fast_ok]
                        da0_f, da1_f, db0_f, db1_f = da0_a[fast_ok], da1_a[fast_ok], db0_a[fast_ok], db1_a[fast_ok]
                        a0_f, a1_f, b0_f, b1_f = a0_a[fast_ok], a1_a[fast_ok], b0_a[fast_ok], b1_a[fast_ok]

                        a_app = torch.maximum(-(n_f * da0_f).sum(dim=-1), -(n_f * da1_f).sum(dim=-1)).clamp_min(0.0)
                        b_app = torch.maximum((n_f * db0_f).sum(dim=-1), (n_f * db1_f).sum(dim=-1)).clamp_min(0.0)
                        tot = a_app + b_app
                        ratio = torch.where(tot > 0.0, b_app / tot.clamp_min(1e-30), torch.full_like(tot, 0.5))
                        lo_r = (eps_f / gap_f).clamp_min(0.05)
                        ratio = torch.minimum(1.0 - lo_r, torch.maximum(lo_r, ratio))
                        plane_f = sup_f + (ratio * gap_f).unsqueeze(-1) * n_f

                        def _vec_trunc_ee(p_t: torch.Tensor, dp_t: torch.Tensor, n_t: torch.Tensor) -> torch.Tensor:
                            s0 = ((p_t - plane_f) * n_t).sum(dim=-1) - eps_f
                            s1 = s0 + (dp_t * n_t).sum(dim=-1)
                            t_neg = torch.where(s1 >= s0, torch.ones_like(s0), torch.zeros_like(s0))
                            t_cross = (gamma * s0 / (s0 - s1).clamp_min(1e-30)).clamp(0.0, 1.0)
                            return torch.where(s0 < 0.0, t_neg, torch.where(s1 >= 0.0, torch.ones_like(s0), t_cross))

                        for vids_c, p_c, dp_c, n_c in (
                            (a0_f, pa0_f, da0_f, n_f),
                            (a1_f, pa1_f, da1_f, n_f),
                            (b0_f, pb0_f, db0_f, -n_f),
                            (b1_f, pb1_f, db1_f, -n_f),
                        ):
                            tc = _vec_trunc_ee(p_c, dp_c, n_c)
                            hit = tc < 1.0
                            if bool(hit.any()):
                                hit_idx = hit.nonzero().flatten()
                                for h_i in hit_idx.tolist():
                                    vid_h = int(vids_c[h_i].item())
                                    th = float(tc[h_i].item())
                                    if th < float(vert_fracs[vid_h].item()):
                                        vert_fracs[vid_h] = th
                                    bid_h = int(v_body[vid_h].item())
                                    if bid_h >= 0:
                                        if th < float(body_fracs[bid_h].item()):
                                            body_fracs[bid_h] = th
                                        blocking_planes.setdefault(bid_h, []).append((vid_h, n_c[h_i].clone(), th))

                    if bool((~fast_ok).any()):
                        for idx_fb in (~fast_ok).nonzero().flatten().tolist():
                            valid, normal, plane, eps = _ee_division_plane_pt(
                                pa0_a[idx_fb], da0_a[idx_fb], pa1_a[idx_fb], da1_a[idx_fb],
                                pb0_a[idx_fb], db0_a[idx_fb], pb1_a[idx_fb], db1_a[idx_fb],
                            )
                            if valid:
                                _record_clip(int(a0_a[idx_fb].item()), pa0_a[idx_fb], da0_a[idx_fb], normal, plane, eps)
                                _record_clip(int(a1_a[idx_fb].item()), pa1_a[idx_fb], da1_a[idx_fb], normal, plane, eps)
                                _record_clip(int(b0_a[idx_fb].item()), pb0_a[idx_fb], db0_a[idx_fb], -normal, plane, eps)
                                _record_clip(int(b1_a[idx_fb].item()), pb1_a[idx_fb], db1_a[idx_fb], -normal, plane, eps)

        return vert_fracs, body_fracs, blocking_planes

    def _apply_consistent_fractions(
        self,
        x_cur: torch.Tensor,
        x_prop: torch.Tensor,
        vert_fracs: torch.Tensor,
        body_fracs: torch.Tensor,
        *,
        need_min_def: bool = True,
    ) -> tuple[torch.Tensor, float]:
        """Advance ABD bodies by uniform ``body_fracs[b]`` and deformable vertices by ``vert_fracs[v]``."""
        ipc = self.surface_ipc
        out = x_prop.clone()
        nb = ipc.num_abd_bodies
        off = ipc.abd_offset
        if nb > 0:
            sl = slice(off, off + 4 * nb)
            tb = body_fracs.repeat_interleave(4).unsqueeze(-1)
            out[sl] = x_cur[sl] + tb * (x_prop[sl] - x_cur[sl])

        # Apply per-vertex fractions to deformable surface vertices (zero .nonzero() syncs)
        min_def_frac = 1.0
        if self._has_deform:
            dev = x_cur.device
            def_s = self._def_s if self._def_s.device == dev else self._def_s.to(device=dev)
            def_g = self._def_g if self._def_g.device == dev else self._def_g.to(device=dev)
            f_def = vert_fracs[def_s]
            if need_min_def:
                min_def_frac = float(f_def.min().item())
            out[def_g] = x_cur[def_g] + f_def.unsqueeze(-1) * (x_prop[def_g] - x_cur[def_g])

        if self.pinned is not None:
            pin = self.pinned if self.pinned.device == x_cur.device else self.pinned.to(device=x_cur.device)
            out[pin] = x_prop[pin]
        return out, min_def_frac

    @torch.no_grad()
    def project(
        self,
        proposed: torch.Tensor,
        current: torch.Tensor,
    ) -> RigidDATResult:
        """Project proposed unified positions ``x_prop`` from collision-free ``x_cur``.

        Performs Pass 1 rigid-body consistent separating-plane truncation, followed by up to
        ``max_reproject_passes`` anti-rotational-lock 6-DOF contact-pivot QP re-projections
        (each strictly re-certified by exact separating-plane DAT).
        """
        orig_dtype = current.dtype
        dev = current.device
        x_cur = current.detach().to(dtype=torch.float64, device=dev)
        x_prop = proposed.detach().to(dtype=torch.float64, device=dev)

        ipc = self.surface_ipc
        nb = ipc.num_abd_bodies
        off = ipc.abd_offset
        run_warp = self.use_warp and (dev.type == "cuda")

        # Pass 1: exact rigid-body consistent separating-plane truncation
        def _pt_blocking_to_np(
            bt: dict[int, list[tuple[int, torch.Tensor, float]]],
        ) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
            out_b: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
            for bid, plist in bt.items():
                if not plist:
                    continue
                vids_arr = np.fromiter((e[0] for e in plist), dtype=np.int32, count=len(plist))
                ns_arr = np.stack([e[1].detach().cpu().numpy() for e in plist], axis=0).astype(np.float64, copy=False)
                ts_arr = np.fromiter((e[2] for e in plist), dtype=np.float64, count=len(plist))
                out_b[bid] = (vids_arr, ns_arr, ts_arr)
            return out_b

        if run_warp:
            vert_fracs, body_fracs_p1, blocking_np = self._compute_pass_truncation_warp(x_cur, x_prop)
        else:
            vert_fracs, body_fracs_p1, blocking_t = self._compute_pass_truncation(x_cur, x_prop)
            blocking_np = _pt_blocking_to_np(blocking_t)
        x_state, min_def_frac = self._apply_consistent_fractions(
            x_cur, x_prop, vert_fracs, body_fracs_p1, need_min_def=True
        )

        reproj_passes = 0
        reproj_bodies_set: set[int] = set()

        if self.enable_reprojection and nb > 0 and self.max_reproject_passes > 0 and blocking_np:
            from .rigid_dat_kernels import (
                polar_rotation_np,
                project_halfspaces_pgs_np,
                rodrigues_so3_np,
                so3_log_np,
            )

            bf_p1_np = body_fracs_p1.detach().cpu().numpy()
            pinned_body_np = self._pinned_body_np
            lengths_np = self._lengths_np
            radii_gyr_np = self._radii_gyr_np

            def _filter_binding_np(
                planes_dict: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
                fracs_np: np.ndarray,
                margin: float = 0.05,
            ) -> dict[int, tuple[np.ndarray, np.ndarray]]:
                filtered: dict[int, tuple[np.ndarray, np.ndarray]] = {}
                for bid, (vids_a, ns_a, ts_a) in planes_dict.items():
                    if pinned_body_np[bid]:
                        continue
                    t_b = float(fracs_np[bid])
                    if t_b >= 1.0 - 1e-5:
                        continue
                    cutoff = min(1.0 - 1e-5, t_b + margin)
                    keep = ts_a <= cutoff
                    if np.any(keep):
                        filtered[bid] = (vids_a[keep], ns_a[keep])
                return filtered

            cur_blocking = _filter_binding_np(blocking_np, bf_p1_np)

            if cur_blocking:
                sl_abd = slice(off, off + 4 * nb)
                q_prop_abd_np = x_prop[sl_abd].detach().cpu().numpy().reshape(nb, 4, 3)

                for _pass_idx in range(self.max_reproject_passes):
                    active_bids = [
                        b for b in sorted(cur_blocking.keys())
                        if (not pinned_body_np[b]) and (bf_p1_np[b] < 1.0 - 1e-5) and cur_blocking[b][0].size > 0
                    ]
                    if not active_bids:
                        break

                    q_state_abd_np = x_state[sl_abd].detach().cpu().numpy().reshape(nb, 4, 3)
                    x_state_surf_np = ipc.embed_surface(x_state).detach().cpu().numpy()

                    q_cand_abd_np = q_state_abd_np.copy()
                    any_candidate = False

                    for b in active_bids:
                        vids_b, n_arr = cur_blocking[b]
                        q_now = q_state_abd_np[b]  # (4, 3)
                        q_tgt = q_prop_abd_np[b]   # (4, 3)
                        dq_rem = q_tgt - q_now
                        if float(np.linalg.norm(dq_rem)) < 1e-10:
                            continue

                        dt_rem = q_tgt[0] - q_now[0]
                        lb = float(lengths_np[b])
                        a_now = (q_now[1:] - q_now[0:1]).T / lb
                        a_tgt = (q_tgt[1:] - q_tgt[0:1]).T / lb
                        r_now = polar_rotation_np(a_now)
                        r_tgt = polar_rotation_np(a_tgt)
                        domega_rem = so3_log_np(r_tgt @ r_now.T)
                        xi_rem = np.concatenate((dt_rem, domega_rem), axis=0)

                        p_com = q_now[0]
                        r_arr = x_state_surf_np[vids_b] - p_com[None, :]
                        torque_arr = np.cross(r_arr, n_arr)
                        a_mat = np.concatenate((n_arr, torque_arr), axis=1)  # (M, 6)

                        rho_b = float(radii_gyr_np[b])
                        max_r = float(np.linalg.norm(r_arr, axis=1).max()) if r_arr.shape[0] > 0 else rho_b
                        rho_pivot = 4.0 * max(rho_b, max_r)
                        xi_proj = project_halfspaces_pgs_np(xi_rem, a_mat, rho_pivot)

                        dt_star = xi_proj[:3]
                        dw_star = xi_proj[3:]
                        ang = float(np.linalg.norm(dw_star))
                        if ang > self.max_substep_angle:
                            scale_a = self.max_substep_angle / ang
                            dt_star = dt_star * scale_a
                            dw_star = dw_star * scale_a

                        if float(np.linalg.norm(dt_star)) + rho_b * float(np.linalg.norm(dw_star)) < 1e-10:
                            continue

                        r_step = rodrigues_so3_np(dw_star)
                        for _half in range(3):
                            disp = dt_star[None, :] + (r_arr @ r_step.T - r_arr)
                            worst_dn = float(np.einsum("ij,ij->i", n_arr, disp).min())
                            if worst_dn >= -1e-7:
                                break
                            dt_star = dt_star * 0.5
                            dw_star = dw_star * 0.5
                            r_step = rodrigues_so3_np(dw_star)

                        q_cand = np.empty((4, 3), dtype=np.float64)
                        q_cand[0] = q_now[0] + dt_star
                        q_cand[1:] = q_cand[0:1] + (q_now[1:] - q_now[0:1]) @ r_step.T
                        q_cand_abd_np[b] = q_cand
                        any_candidate = True
                        reproj_bodies_set.add(b)

                    if not any_candidate:
                        break

                    cand_prop = x_state.clone()
                    cand_prop[sl_abd] = torch.from_numpy(q_cand_abd_np.reshape(4 * nb, 3)).to(
                        device=dev, dtype=torch.float64
                    )

                    if run_warp:
                        vf_next, bf_next, next_blocking_np = self._compute_pass_truncation_warp(x_state, cand_prop)
                    else:
                        vf_next, bf_next, next_blocking_t = self._compute_pass_truncation(x_state, cand_prop)
                        next_blocking_np = _pt_blocking_to_np(next_blocking_t)
                    x_next, _ = self._apply_consistent_fractions(
                        x_state, cand_prop, vf_next, bf_next, need_min_def=False
                    )
                    moved = float((x_next - x_state).norm().item())
                    x_state = x_next
                    reproj_passes += 1
                    if moved < 1e-10:
                        break
                    if next_blocking_np:
                        bf_next_np = bf_next.detach().cpu().numpy()
                        for bid, (nv_a, nn_a) in _filter_binding_np(next_blocking_np, bf_next_np).items():
                            if bid in cur_blocking:
                                pv_a, pn_a = cur_blocking[bid]
                                cur_blocking[bid] = (
                                    np.concatenate((pv_a, nv_a), axis=0),
                                    np.concatenate((pn_a, nn_a), axis=0),
                                )
                            else:
                                cur_blocking[bid] = (nv_a, nn_a)

        return RigidDATResult(
            positions=x_state.to(dtype=orig_dtype),
            body_fractions=body_fracs_p1.to(dtype=orig_dtype),
            reproject_passes=reproj_passes,
            reprojected_bodies=len(reproj_bodies_set),
            min_deform_fraction=min_def_frac,
        )
