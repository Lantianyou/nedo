from dataclasses import dataclass, replace

import torch
import warp as wp

from ..state import ContactPairs, ContactSnapshot
from ..warp_utils import KernelLauncher, from_torch, warp_stream
from .dat import DAT
from .hash import Detector, query_bipartite
from .separators import ee_division_plane, plane_truncation_t, vt_division_plane
from .topology import contact_filter_keys, mesh_topology


@wp.func
def _aabbs_separated_joint(lo0: wp.vec3, hi0: wp.vec3, lo1: wp.vec3, hi1: wp.vec3) -> bool:
    return (
        hi0[0] < lo1[0]
        or hi1[0] < lo0[0]
        or hi0[1] < lo1[1]
        or hi1[1] < lo0[1]
        or hi0[2] < lo1[2]
        or hi1[2] < lo0[2]
    )


@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def _vt_kinematic_push_counted(
    origin: wp.array[wp.vec3],
    displacement: wp.array[wp.vec3],
    vert_bounds: wp.array2d[wp.vec3],
    face_bounds: wp.array2d[wp.vec3],
    faces: wp.array2d[wp.int32],
    vertex_ids: wp.array[wp.int32],
    face_ids: wp.array[wp.int32],
    pair_counts: wp.array[int],
    nv: int,
    nf: int,
    stride: int,
    gamma: float,
    push_sum: wp.array[wp.vec3],
    push_cnt: wp.array[float],
):
    count = int(0)
    if pair_counts.shape[0] > 0:
        count = wp.min(int(pair_counts[0]), vertex_ids.shape[0])
    else:
        count = vertex_ids.shape[0]
    for pair in range(wp.tid(), count, stride):
        v = int(vertex_ids[pair])
        f = int(face_ids[pair])
        if v < nv or f >= nf:
            continue
        if _aabbs_separated_joint(vert_bounds[v, 0], vert_bounds[v, 1], face_bounds[f, 0], face_bounds[f, 1]):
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
def _ee_kinematic_push_counted(
    origin: wp.array[wp.vec3],
    displacement: wp.array[wp.vec3],
    edge_bounds: wp.array2d[wp.vec3],
    edges: wp.array2d[wp.int32],
    edge_a: wp.array[wp.int32],
    edge_b: wp.array[wp.int32],
    pair_counts: wp.array[int],
    ne: int,
    stride: int,
    gamma: float,
    push_sum: wp.array[wp.vec3],
    push_cnt: wp.array[float],
):
    count = int(0)
    if pair_counts.shape[0] > 1:
        count = wp.min(int(pair_counts[1]), edge_a.shape[0])
    else:
        count = edge_a.shape[0]
    for pair in range(wp.tid(), count, stride):
        ea = int(edge_a[pair])
        eb = int(edge_b[pair])
        is_ab = (ea < ne) and (eb >= ne)
        is_ba = (eb < ne) and (ea >= ne)
        if not (is_ab or is_ba):
            continue
        if _aabbs_separated_joint(edge_bounds[ea, 0], edge_bounds[ea, 1], edge_bounds[eb, 0], edge_bounds[eb, 1]):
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


@dataclass(frozen=True)
class JointBodyConfig:
    refresh_interval: int | None = 1
    self_contact: bool = False
    pair_contact_stiffness: float = 0.0
    pair_contact_radius: float | None = None


class FixedContactSlots:
    """Fixed-capacity preallocated GPU contact buffers for zero-sync CUDA Graph replay."""

    def __init__(
        self,
        num_vertices: int,
        max_vt: int,
        max_ee: int,
        *,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.max_vt = max(1, int(max_vt))
        self.max_ee = max(1, int(max_ee))
        self.reference = torch.zeros((num_vertices, 3), dtype=dtype, device=device)
        self.vertex_ids = torch.zeros(self.max_vt, dtype=torch.int32, device=device)
        self.face_ids = torch.zeros(self.max_vt, dtype=torch.int32, device=device)
        self.edge_a = torch.zeros(self.max_ee, dtype=torch.int32, device=device)
        self.edge_b = torch.zeros(self.max_ee, dtype=torch.int32, device=device)
        self.pair_counts = torch.zeros(2, dtype=torch.int32, device=device)
        self._counts_cpu = torch.zeros(2, dtype=torch.int32, pin_memory=(device.type == "cuda"))
        self.pairs = ContactPairs(self.vertex_ids, self.face_ids, self.edge_a, self.edge_b)
        self.snapshot = ContactSnapshot(self.reference, self.pairs)

    @torch.no_grad()
    def load(self, snapshot: ContactSnapshot) -> None:
        """Copy dynamic contact snapshot into fixed-capacity GPU buffers without changing addresses."""
        pairs = snapshot.contacts
        n_vt = int(pairs.vertex_ids.numel())
        n_ee = int(pairs.edge_a.numel())
        if n_vt > self.max_vt or n_ee > self.max_ee:
            raise ValueError(
                f"Dynamic contacts ({n_vt} VT, {n_ee} EE) exceed fixed slot capacity ({self.max_vt}, {self.max_ee})"
            )
        self.reference.copy_(snapshot.reference)
        if n_vt > 0:
            self.vertex_ids[:n_vt].copy_(pairs.vertex_ids)
            self.face_ids[:n_vt].copy_(pairs.face_ids)
        if n_ee > 0:
            self.edge_a[:n_ee].copy_(pairs.edge_a)
            self.edge_b[:n_ee].copy_(pairs.edge_b)
        self._counts_cpu[0] = n_vt
        self._counts_cpu[1] = n_ee
        self.pair_counts.copy_(self._counts_cpu, non_blocking=True)


@dataclass(frozen=True)
class _JointMesh:
    rest: torch.Tensor
    faces: torch.Tensor
    edges: torch.Tensor
    config: object
    faces_i32: torch.Tensor | None = None
    edges_i32: torch.Tensor | None = None
    vertex_triangle_filter: torch.Tensor | None = None
    edge_edge_filter: torch.Tensor | None = None


def _primitive_extents(positions, primitives):
    pts = positions[primitives]
    return (pts.max(1).values - pts.min(1).values).max(1).values


def _remap_keys(keys, old_cols, new_cols, row_offset=0, col_offset=0):
    return (keys // old_cols + row_offset) * new_cols + (keys % old_cols + col_offset)


class BodyDAT:
    def __init__(self, cloth, body, body_faces, solver_config, config: JointBodyConfig):
        self.nv = len(cloth.rest)
        self.nf = len(cloth.faces)
        self.ne = len(cloth.edges)
        self.config = config
        self.body_surface = torch.zeros(len(body), dtype=torch.bool, device=body.device)
        self.body_surface[body_faces.flatten()] = True
        self.has_unused_vertices = not bool(self.body_surface.all())
        self.surface_vertices = torch.cat((torch.ones(self.nv, dtype=torch.bool, device=body.device),
                                           self.body_surface))

        body_edges, _, _ = mesh_topology(body_faces)
        faces = torch.cat((cloth.faces, body_faces + self.nv))
        edges = torch.cat((cloth.edges, body_edges + self.nv))
        rest = torch.cat((cloth.rest, body))
        self.model = _JointMesh(
            rest=rest,
            faces=faces,
            edges=edges,
            config=cloth.config,
            faces_i32=faces.int().contiguous(),
            edges_i32=edges.int().contiguous(),
        )
        self.solver_config = replace(solver_config, vt_buffer_size=None, ee_buffer_size=None)

        det_model = self._build_detector_mesh(cloth, body, body_faces, body_edges, solver_config.filter_rings)
        self.detector = Detector(det_model, self.solver_config)
        self.dat = DAT(self.model, query_radius=solver_config.query_radius, gamma=solver_config.dat_gamma)
        self.faces_wp = from_torch(self.model.faces_i32)
        self.edges_wp = from_torch(self.model.edges_i32)
        self.pressure_launcher = KernelLauncher()
        self._current_buf = torch.empty_like(rest)
        self._proposal_buf = torch.empty_like(rest)
        self._mid_proposal_buf = torch.empty_like(rest)
        pinned = getattr(cloth, "pinned", None)
        self._cloth_pinned = pinned.to(device=body.device, dtype=torch.bool) if pinned is not None else None
        self._push_sum = torch.zeros((self.nv, 3), dtype=rest.dtype, device=body.device)
        self._push_cnt = torch.zeros((self.nv,), dtype=rest.dtype, device=body.device)
        self._push_sum_wp = from_torch(self._push_sum, dtype=wp.vec3)
        self._push_cnt_wp = from_torch(self._push_cnt)
        self._kin_push_launcher = KernelLauncher(max_blocks=self.dat.launcher.max_blocks)
        self._zero_pair_counts = torch.zeros(2, dtype=torch.int32, device=body.device)
        self._full_pair_counts = torch.zeros(2, dtype=torch.int32, device=body.device)
        self._push_pair_counts = torch.zeros(2, dtype=torch.int32, device=body.device)
        self._stage2_pair_counts = torch.zeros(2, dtype=torch.int32, device=body.device)
        self._needs_refresh_buf = torch.zeros(1, dtype=torch.int32, device=body.device)
        self._body_moved_buf = torch.zeros(1, dtype=torch.int32, device=body.device)
        self._out_positions_buf = torch.empty_like(rest)
        self.snapshot = None
        self.cloth_snapshot = None
        self.cross_pairs = None
        self.updates = 0
        self.detections = 0

    @property
    def needs_refresh_tensor(self) -> torch.Tensor:
        """Device-resident int32 tensor (shape ``(1,)``) indicating if DAT hit refresh radius."""
        return self._needs_refresh_buf

    @property
    def body_moved_tensor(self) -> torch.Tensor:
        """Device-resident int32 tensor (shape ``(1,)``) indicating if any body vertex moved."""
        return self._body_moved_buf

    @property
    def last_body_moved(self) -> bool:
        """Host-side boolean view of ``body_moved_tensor`` (reads GPU only when accessed)."""
        return bool(self._body_moved_buf.item())

    @last_body_moved.setter
    def last_body_moved(self, value: bool) -> None:
        self._body_moved_buf.fill_(1 if value else 0)

    def _build_detector_mesh(self, cloth, body, body_faces, body_edges, filter_rings):
        # Keep oversized collider primitives (e.g. ground planes) out of the fine spatial hash grid.
        cloth_ext = float(_primitive_extents(cloth.rest, cloth.faces).max()) if self.nf else 0.0
        large_thresh = max(4.0 * cloth_ext, 0.08)
        bf_large = None
        be_large = None
        if not self.config.self_contact:
            if len(body_faces):
                bf_large = _primitive_extents(body, body_faces) > large_thresh
            if len(body_edges):
                be_large = _primitive_extents(body, body_edges) > large_thresh
        self.has_large = bf_large is not None and bool(bf_large.any() or be_large.any())

        if self.has_large:
            small_bf_ids = (~bf_large).nonzero().flatten()
            large_bf_ids = bf_large.nonzero().flatten()
            small_be_ids = (~be_large).nonzero().flatten()
            large_be_ids = be_large.nonzero().flatten()
            small_faces = torch.cat((cloth.faces, body_faces[small_bf_ids] + self.nv))
            small_edges = torch.cat((cloth.edges, body_edges[small_be_ids] + self.nv))
            self.small_face_map = torch.cat((
                torch.arange(self.nf, dtype=torch.int32, device=body.device),
                (small_bf_ids + self.nf).to(torch.int32),
            ))
            self.small_edge_map = torch.cat((
                torch.arange(self.ne, dtype=torch.int32, device=body.device),
                (small_be_ids + self.ne).to(torch.int32),
            ))
            self.large_faces = (body_faces[large_bf_ids] + self.nv).int().contiguous()
            self.large_edges = (body_edges[large_be_ids] + self.nv).int().contiguous()
            self.large_face_map = (large_bf_ids + self.nf).to(torch.int32)
            self.large_edge_map = (large_be_ids + self.ne).to(torch.int32)
            self.cloth_edges_i32 = cloth.edges.int().contiguous()
            vt = _remap_keys(cloth.vertex_triangle_filter, self.nf, len(small_faces)).sort().values
            ee = _remap_keys(cloth.edge_edge_filter, self.ne, len(small_edges)).sort().values
            return _JointMesh(
                rest=self.model.rest,
                faces=small_faces,
                edges=small_edges,
                config=cloth.config,
                vertex_triangle_filter=vt,
                edge_edge_filter=ee,
            )

        body_vt, body_ee = contact_filter_keys(body_faces, body_edges, len(body), filter_rings)
        vt = torch.cat((
            _remap_keys(cloth.vertex_triangle_filter, self.nf, len(self.model.faces)),
            _remap_keys(body_vt, len(body_faces), len(self.model.faces), row_offset=self.nv, col_offset=self.nf),
        )).sort().values
        ee = torch.cat((
            _remap_keys(cloth.edge_edge_filter, self.ne, len(self.model.edges)),
            _remap_keys(body_ee, len(body_edges), len(self.model.edges), row_offset=self.ne, col_offset=self.ne),
        )).sort().values
        return replace(self.model, vertex_triangle_filter=vt, edge_edge_filter=ee)

    def pack(self, cloth: torch.Tensor, body: torch.Tensor) -> torch.Tensor:
        return torch.cat((cloth, body), out=self._current_buf)

    @torch.no_grad()
    def detect(self, positions):
        reference = positions.clone()
        pairs = self.detector.detect(reference, self.dat.query_radius, capture=positions.is_cuda)
        keep_vt = self.surface_vertices[pairs.vertex_ids]
        if self.config.self_contact:
            keep_ee = torch.ones_like(pairs.edge_a, dtype=torch.bool)
        else:
            keep_vt &= (pairs.vertex_ids < self.nv) | (pairs.face_ids < self.nf)
            keep_ee = (pairs.edge_a < self.ne) | (pairs.edge_b < self.ne)
        pairs = pairs.select(keep_vt, keep_ee)

        vt_v = pairs.vertex_ids
        vt_f = pairs.face_ids
        ee_a = pairs.edge_a
        ee_b = pairs.edge_b
        if self.has_large:
            vt_f = self.small_face_map[vt_f]
            ee_a = self.small_edge_map[ee_a]
            ee_b = self.small_edge_map[ee_b]
            lv, lf, lea, leb = query_bipartite(
                reference, self.nv, self.cloth_edges_i32, self.large_faces, self.large_edges,
                self.dat.query_radius, self.solver_config.edge_eps)
            if lv.numel():
                vt_v = torch.cat((vt_v, lv))
                vt_f = torch.cat((vt_f, self.large_face_map[lf]))
            if lea.numel():
                ee_a = torch.cat((ee_a, lea))
                ee_b = torch.cat((ee_b, self.large_edge_map[leb]))

        pairs = ContactPairs(vt_v, vt_f, ee_a, ee_b)
        self.snapshot = ContactSnapshot(reference, pairs)
        self._full_pair_counts.copy_(
            torch.tensor((int(vt_v.numel()), int(ee_a.numel())), dtype=torch.int32),
            non_blocking=True,
        )

        cloth_vt = (pairs.vertex_ids < self.nv) & (pairs.face_ids < self.nf)
        cloth_ee = (pairs.edge_a < self.ne) & (pairs.edge_b < self.ne)
        self.cloth_snapshot = ContactSnapshot(reference[:self.nv], pairs.select(cloth_vt, cloth_ee))

        # Cloth vertices already get nearest-body forces; keep body-vertex/cloth-face and cross EE pairs.
        cross_vt = (pairs.vertex_ids >= self.nv) & (pairs.face_ids < self.nf)
        cross_ee = (pairs.edge_a < self.ne) & (pairs.edge_b >= self.ne)
        self.cross_pairs = pairs.select(cross_vt, cross_ee)
        self.updates = 0
        self.detections += 1

    @torch.no_grad()
    def _kinematic_cloth_push_counted(
        self,
        snapshot: ContactSnapshot,
        current: torch.Tensor,
        pair_counts: torch.Tensor,
    ) -> None:
        """Zero-sync GPU counted kinematic push (executes 0 loop iterations when pair_counts == 0)."""
        self._push_sum.zero_()
        self._push_cnt.zero_()
        pairs = snapshot.contacts
        vt_cap = pairs.vertex_ids.numel()
        ee_cap = pairs.edge_a.numel()
        if not (vt_cap or ee_cap):
            return
        max_threads = self._kin_push_launcher.max_blocks * 256
        origin_arg = (current, wp.vec3)
        with wp.ScopedStream(warp_stream(current.device), sync_enter=False, sync_exit=False):
            if vt_cap:
                stride = min(vt_cap, max_threads) if max_threads else vt_cap
                self._kin_push_launcher.launch(
                    _vt_kinematic_push_counted,
                    stride,
                    inputs=[
                        origin_arg,
                        self.dat._disp_wp,
                        self.dat._vert_bounds_wp,
                        self.dat._face_bounds_wp,
                        self.dat._faces_wp,
                        pairs.vertex_ids,
                        pairs.face_ids,
                        pair_counts,
                        self.nv,
                        self.nf,
                        stride,
                        self.dat.gamma,
                        self._push_sum_wp,
                        self._push_cnt_wp,
                    ],
                )
            if ee_cap:
                stride = min(ee_cap, max_threads) if max_threads else ee_cap
                self._kin_push_launcher.launch(
                    _ee_kinematic_push_counted,
                    stride,
                    inputs=[
                        origin_arg,
                        self.dat._disp_wp,
                        self.dat._edge_bounds_wp,
                        self.dat._edges_wp,
                        pairs.edge_a,
                        pairs.edge_b,
                        pair_counts,
                        self.ne,
                        stride,
                        self.dat.gamma,
                        self._push_sum_wp,
                        self._push_cnt_wp,
                    ],
                )

    @torch.no_grad()
    def _project_core(
        self,
        cloth: torch.Tensor,
        body: torch.Tensor,
        cloth_proposal: torch.Tensor,
        body_proposal: torch.Tensor,
        snapshot: ContactSnapshot,
        pair_counts: torch.Tensor,
        *,
        current: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Pure GPU, zero host-sync joint DAT projection with branchless kinematic-yield Stage 2."""
        if current is None:
            current = torch.cat((cloth, body), out=self._current_buf)
        proposal = torch.cat((cloth_proposal, body_proposal), out=self._proposal_buf)
        track_from = -1 if self.has_unused_vertices else self.nv

        # Stage 1: standard joint DAT projection.
        result_1 = self.dat.project(
            snapshot, proposal, current, pair_counts=pair_counts, track_moved_from=track_from,
        )
        pos_1 = result_1.positions

        # Kinematic-yield two-pass DAT without CPU-GPU sync:
        # Compute device-only predicate for whether any moving rigid surface vertex was truncated.
        b_disp2 = self.dat._displacement[self.nv:].square().sum(dim=-1)
        b_fracs = self.dat._fractions[self.nv:]
        body_blocked = ((b_disp2 > 1e-16) & (b_fracs < 1.0 - 1e-5) & self.body_surface).any()

        # When body_blocked is False, push_pair_counts == [0, 0] -> zero loop work in Warp kernels.
        torch.where(body_blocked, pair_counts, self._zero_pair_counts, out=self._push_pair_counts)
        self._kinematic_cloth_push_counted(snapshot, current, self._push_pair_counts)

        has_push = (self._push_cnt > 0.0) & body_blocked
        if self._cloth_pinned is not None:
            has_push = has_push & (~self._cloth_pinned)
        any_push = has_push.any()
        push = torch.where(
            has_push[:, None],
            self._push_sum / self._push_cnt.clamp_min(1.0)[:, None],
            0.0,
        )

        # Stage 2a & 2b: gated on GPU by stage2_pair_counts == [0, 0] when any_push is False.
        torch.where(any_push, pair_counts, self._zero_pair_counts, out=self._stage2_pair_counts)
        prop_2a = torch.cat((cloth_proposal + push, body), out=self._mid_proposal_buf)
        mid_pos = self.dat.project(
            snapshot, prop_2a, current, pair_counts=self._stage2_pair_counts, track_moved_from=-1,
        ).positions
        prop_2b = torch.cat((mid_pos[:self.nv], body_proposal), out=self._proposal_buf)
        result_2b = self.dat.project(
            snapshot, prop_2b, mid_pos, pair_counts=self._stage2_pair_counts, track_moved_from=track_from,
        )

        positions = torch.where(any_push, result_2b.positions, pos_1)
        needs_refresh_vec = torch.where(any_push, result_2b.needs_refresh, result_1.needs_refresh)

        if self.has_unused_vertices:
            body_out = torch.where(self.body_surface[:, None], positions[self.nv:], body_proposal)
            positions = torch.cat((positions[:self.nv], body_out))
            body_moved = (body_out != body).any().to(torch.int32).reshape(1)
            refresh_flag = needs_refresh_vec[0:1]
        else:
            refresh_flag = needs_refresh_vec[0:1]
            body_moved = needs_refresh_vec[1:2]

        self._out_positions_buf.copy_(positions)
        self._needs_refresh_buf.copy_(refresh_flag)
        self._body_moved_buf.copy_(body_moved)
        return positions

    @torch.no_grad()
    def project_fixed_slots(
        self,
        cloth: torch.Tensor,
        body: torch.Tensor,
        cloth_proposal: torch.Tensor,
        body_proposal: torch.Tensor,
        slots: FixedContactSlots,
        *,
        out_cloth: torch.Tensor | None = None,
        out_body: torch.Tensor | None = None,
        current: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """CUDA-Graph-safe projection against fixed-capacity GPU contact slots (zero host sync)."""
        positions = self._project_core(
            cloth,
            body,
            cloth_proposal,
            body_proposal,
            slots.snapshot,
            slots.pair_counts,
            current=current,
        )
        c_out = positions[:self.nv]
        b_out = positions[self.nv:]
        if out_cloth is not None:
            out_cloth.copy_(c_out)
            c_out = out_cloth
        if out_body is not None:
            out_body.copy_(b_out)
            b_out = out_body
        return c_out, b_out

    @torch.no_grad()
    def project(
        self,
        cloth: torch.Tensor,
        body: torch.Tensor,
        cloth_proposal: torch.Tensor,
        body_proposal: torch.Tensor,
        *,
        current: torch.Tensor | None = None,
        pair_counts: torch.Tensor | None = None,
        graph_capture: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if current is None:
            current = torch.cat((cloth, body), out=self._current_buf)
        if (not graph_capture) and (
            self.snapshot is None
            or (self.config.refresh_interval is not None and self.updates >= self.config.refresh_interval)
        ):
            self.detect(current)
        assert self.snapshot is not None
        active_counts = self._full_pair_counts if pair_counts is None else pair_counts
        positions = self._project_core(
            cloth,
            body,
            cloth_proposal,
            body_proposal,
            self.snapshot,
            active_counts,
            current=current,
        )
        self.updates += 1
        if (
            (not graph_capture)
            and self.config.refresh_interval is not None
            and self.updates >= self.config.refresh_interval
        ):
            self.detect(positions)
        return positions[:self.nv], positions[self.nv:]


class BodyDATGraph:
    """Zero host-sync CUDA Graph wrapper around ``BodyDAT.project_fixed_slots``.

    Supports dynamic contact topology changes across frames without re-capturing by updating
    preallocated ``FixedContactSlots`` and ``pair_counts`` in place before each ``replay()``.
    """

    def __init__(
        self,
        body_dat: BodyDAT,
        cloth_init: torch.Tensor,
        body_init: torch.Tensor,
        *,
        max_vt: int = 4096,
        max_ee: int = 4096,
    ) -> None:
        if cloth_init.device.type != "cuda":
            raise ValueError("BodyDATGraph requires CUDA tensors")
        self.body_dat = body_dat
        self.device = cloth_init.device
        self.slots = FixedContactSlots(
            len(body_dat.model.rest),
            max_vt=max_vt,
            max_ee=max_ee,
            device=self.device,
            dtype=cloth_init.dtype,
        )
        self.cloth = cloth_init.detach().clone().contiguous()
        self.body = body_init.detach().clone().contiguous()
        self.cloth_proposal = cloth_init.detach().clone().contiguous()
        self.body_proposal = body_init.detach().clone().contiguous()
        self.out_cloth = torch.empty_like(self.cloth)
        self.out_body = torch.empty_like(self.body)
        self.needs_refresh = body_dat.needs_refresh_tensor
        self.body_moved = body_dat.body_moved_tensor

        if body_dat.snapshot is None:
            body_dat.detect(body_dat.pack(self.cloth, self.body))
        assert body_dat.snapshot is not None
        self.slots.load(body_dat.snapshot)

        # Warmup and capture on a dedicated side stream so Warp/PyTorch kernels are initialized.
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(2):
                self._step_body()
        torch.cuda.current_stream(self.device).wait_stream(stream)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self._step_body()
        torch.cuda.current_stream(self.device).wait_stream(stream)

    def _step_body(self) -> None:
        self.body_dat.project_fixed_slots(
            self.cloth,
            self.body,
            self.cloth_proposal,
            self.body_proposal,
            self.slots,
            out_cloth=self.out_cloth,
            out_body=self.out_body,
        )

    @torch.no_grad()
    def replay(
        self,
        cloth: torch.Tensor,
        body: torch.Tensor,
        cloth_proposal: torch.Tensor,
        body_proposal: torch.Tensor,
        *,
        snapshot: ContactSnapshot | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Replay captured BodyDAT projection without host synchronization."""
        if snapshot is not None:
            self.slots.load(snapshot)
        self.cloth.copy_(cloth)
        self.body.copy_(body)
        self.cloth_proposal.copy_(cloth_proposal)
        self.body_proposal.copy_(body_proposal)
        self.graph.replay()
        return self.out_cloth, self.out_body
