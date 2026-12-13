"""Shared conservative frame-level GPU Verlet Broadphase BVH for UnifiedSurfaceIPC and RigidConsistentDAT.

Eliminates redundant per-sub-iteration BVH refits and traversals (4 BVHs x K iters/frame -> 1 shared BVH
built only when any surface vertex moves past a conservative L-infinity skin margin).

Mathematical soundness guarantee (zero missed collisions):
  At reference surface state ``x_ref``, every primitive AABB is inflated by ``0.5 * (d_hat + 2 * margin)``.
  For any query configuration ``x`` (or swept segment ``[x_cur, x_prop]`` for DAT) satisfying
      ``max_i ||x_i - x_ref_i||_inf <= margin`` (and ``max_i ||x_prop_i - x_ref_i||_inf <= margin``),
  the triangle inequality guarantees that every VT/EE pair within distance ``d_hat`` at ``x``
  (or with overlapping swept AABBs on ``[x_cur, x_prop]``) is strictly contained in the cached
  Verlet candidate list.
"""
from __future__ import annotations

import torch
import warp as wp

from ..warp_utils import from_torch, warp_stream

wp.set_module_options({"enable_backward": False, "max_unroll": 0})


@wp.kernel
def _verlet_build_aabbs_kernel(
    x_ref: wp.array(dtype=wp.vec3d),
    faces: wp.array2d(dtype=wp.int32),
    edges: wp.array2d(dtype=wp.int32),
    nv: int,
    nf: int,
    ne: int,
    half_pad: wp.float64,
    vert_lo: wp.array(dtype=wp.vec3),
    vert_hi: wp.array(dtype=wp.vec3),
    face_lo: wp.array(dtype=wp.vec3),
    face_hi: wp.array(dtype=wp.vec3),
    edge_lo: wp.array(dtype=wp.vec3),
    edge_hi: wp.array(dtype=wp.vec3),
    counters: wp.array(dtype=wp.int32),
):
    tid = wp.tid()
    pad = float(half_pad) + float(1.0e-5)

    if tid < 2:
        counters[tid] = int(0)

    if tid < nv:
        p = x_ref[tid]
        vert_lo[tid] = wp.vec3(float(p[0]) - pad, float(p[1]) - pad, float(p[2]) - pad)
        vert_hi[tid] = wp.vec3(float(p[0]) + pad, float(p[1]) + pad, float(p[2]) + pad)

    if tid < nf:
        p0 = x_ref[faces[tid, 0]]
        p1 = x_ref[faces[tid, 1]]
        p2 = x_ref[faces[tid, 2]]
        lo = wp.vec3(
            float(wp.min(wp.min(p0[0], p1[0]), p2[0])) - pad,
            float(wp.min(wp.min(p0[1], p1[1]), p2[1])) - pad,
            float(wp.min(wp.min(p0[2], p1[2]), p2[2])) - pad,
        )
        hi = wp.vec3(
            float(wp.max(wp.max(p0[0], p1[0]), p2[0])) + pad,
            float(wp.max(wp.max(p0[1], p1[1]), p2[1])) + pad,
            float(wp.max(wp.max(p0[2], p1[2]), p2[2])) + pad,
        )
        face_lo[tid] = lo
        face_hi[tid] = hi

    if tid < ne:
        p0 = x_ref[edges[tid, 0]]
        p1 = x_ref[edges[tid, 1]]
        lo = wp.vec3(
            float(wp.min(p0[0], p1[0])) - pad,
            float(wp.min(p0[1], p1[1])) - pad,
            float(wp.min(p0[2], p1[2])) - pad,
        )
        hi = wp.vec3(
            float(wp.max(p0[0], p1[0])) + pad,
            float(wp.max(p0[1], p1[1])) + pad,
            float(wp.max(p0[2], p1[2])) + pad,
        )
        edge_lo[tid] = lo
        edge_hi[tid] = hi


@wp.kernel
def _verlet_detect_vt_kernel(
    face_bvh_id: wp.uint64,
    vert_lo: wp.array(dtype=wp.vec3),
    vert_hi: wp.array(dtype=wp.vec3),
    faces: wp.array2d(dtype=wp.int32),
    v_body: wp.array(dtype=wp.int32),
    f_body: wp.array(dtype=wp.int32),
    v_dom: wp.array(dtype=wp.int32),
    f_dom: wp.array(dtype=wp.int32),
    self_contact: int,
    max_vt: int,
    counters: wp.array(dtype=wp.int32),
    out_v: wp.array(dtype=wp.int32),
    out_f: wp.array(dtype=wp.int32),
):
    v = wp.tid()
    bv = v_body[v]
    dv = v_dom[v]
    query = wp.bvh_query_aabb(face_bvh_id, vert_lo[v], vert_hi[v])
    f = int(0)
    while wp.bvh_query_next(query, f):
        bf = f_body[f]
        if bv >= 0 and bf >= 0 and bv == bf:
            continue
        if self_contact == 0 and bv < 0 and bf < 0 and dv == f_dom[f]:
            continue
        if v == faces[f, 0] or v == faces[f, 1] or v == faces[f, 2]:
            continue
        idx = wp.atomic_add(counters, 0, 1)
        if idx < max_vt:
            out_v[idx] = v
            out_f[idx] = f


@wp.kernel
def _verlet_detect_ee_kernel(
    edge_bvh_id: wp.uint64,
    edge_lo: wp.array(dtype=wp.vec3),
    edge_hi: wp.array(dtype=wp.vec3),
    edges: wp.array2d(dtype=wp.int32),
    e_body: wp.array(dtype=wp.int32),
    e_dom: wp.array(dtype=wp.int32),
    self_contact: int,
    max_ee: int,
    counters: wp.array(dtype=wp.int32),
    out_ea: wp.array(dtype=wp.int32),
    out_eb: wp.array(dtype=wp.int32),
):
    ea = wp.tid()
    ba = e_body[ea]
    da = e_dom[ea]
    a0 = edges[ea, 0]
    a1 = edges[ea, 1]
    query = wp.bvh_query_aabb(edge_bvh_id, edge_lo[ea], edge_hi[ea])
    eb = int(0)
    while wp.bvh_query_next(query, eb):
        if eb <= ea:
            continue
        bb = e_body[eb]
        if ba >= 0 and bb >= 0 and ba == bb:
            continue
        if self_contact == 0 and ba < 0 and bb < 0 and da == e_dom[eb]:
            continue
        b0 = edges[eb, 0]
        b1 = edges[eb, 1]
        if a0 == b0 or a0 == b1 or a1 == b0 or a1 == b1:
            continue
        idx = wp.atomic_add(counters, 1, 1)
        if idx < max_ee:
            out_ea[idx] = ea
            out_eb[idx] = eb


@wp.kernel
def _verlet_check_margin_kernel(
    x_cur: wp.array(dtype=wp.vec3d),
    x_prop: wp.array(dtype=wp.vec3d),
    x_ref: wp.array(dtype=wp.vec3d),
    nv: int,
    has_prop: int,
    margin: wp.float64,
    out_flags: wp.array(dtype=wp.int32),  # [0]=cur_exceeded, [1]=prop_exceeded
):
    tid = wp.tid()
    if tid >= nv:
        return
    dc = x_cur[tid] - x_ref[tid]
    mc = wp.max(wp.abs(dc[0]), wp.max(wp.abs(dc[1]), wp.abs(dc[2])))
    if mc > margin:
        out_flags[0] = int(1)
    if has_prop != 0:
        dp = x_prop[tid] - x_ref[tid]
        mp = wp.max(wp.abs(dp[0]), wp.max(wp.abs(dp[1]), wp.abs(dp[2])))
        if mp > margin:
            out_flags[1] = int(1)


class SharedVerletBroadphase:
    """Shared conservative GPU Verlet broadphase for UnifiedSurfaceIPC + RigidConsistentDAT."""

    def __init__(self, ipc, *, default_margin: float | None = None) -> None:
        wp.init()
        self.device = ipc.device
        self.wp_device = str(ipc.device)
        self.nv = int(ipc.num_surface_verts)
        self.nf = int(ipc.faces.shape[0])
        self.ne = int(ipc.edges.shape[0])
        self.d_hat = float(ipc.config.d_hat)
        self.self_contact = 1 if ipc.config.self_contact else 0
        # Conservative Verlet skin margin: 8 mm default (~3.5x d_hat; amortizes IPC broadphase
        # across full frames while self-contacting DAT uses moved-only swept BVH).
        self.default_margin = (
            float(default_margin)
            if default_margin is not None
            else max(0.008, 3.5 * self.d_hat)
        )

        dev = self.device
        self._faces_i32 = ipc.faces.to(device=dev, dtype=torch.int32).contiguous()
        self._edges_i32 = ipc.edges.to(device=dev, dtype=torch.int32).contiguous()
        self._v_body_i32 = ipc.surface_body_ids.to(device=dev, dtype=torch.int32).contiguous()
        self._f_body_i32 = ipc.face_body_ids.to(device=dev, dtype=torch.int32).contiguous()
        self._e_body_i32 = ipc.edge_body_ids.to(device=dev, dtype=torch.int32).contiguous()
        self._v_dom_i32 = ipc.surface_domain_ids.to(device=dev, dtype=torch.int32).contiguous()
        self._f_dom_i32 = ipc.face_domain_ids.to(device=dev, dtype=torch.int32).contiguous()
        self._e_dom_i32 = ipc.edge_domain_ids.to(device=dev, dtype=torch.int32).contiguous()

        self._faces_wp = from_torch(self._faces_i32)
        self._edges_wp = from_torch(self._edges_i32)
        self._v_body_wp = from_torch(self._v_body_i32)
        self._f_body_wp = from_torch(self._f_body_i32)
        self._e_body_wp = from_torch(self._e_body_i32)
        self._v_dom_wp = from_torch(self._v_dom_i32)
        self._f_dom_wp = from_torch(self._f_dom_i32)
        self._e_dom_wp = from_torch(self._e_dom_i32)

        self._vert_lo = torch.zeros((max(1, self.nv), 3), dtype=torch.float32, device=dev)
        self._vert_hi = torch.zeros((max(1, self.nv), 3), dtype=torch.float32, device=dev)
        self._face_lo = torch.zeros((max(1, self.nf), 3), dtype=torch.float32, device=dev)
        self._face_hi = torch.zeros((max(1, self.nf), 3), dtype=torch.float32, device=dev)
        self._edge_lo = torch.zeros((max(1, self.ne), 3), dtype=torch.float32, device=dev)
        self._edge_hi = torch.zeros((max(1, self.ne), 3), dtype=torch.float32, device=dev)
        self._vert_lo_wp = from_torch(self._vert_lo, dtype=wp.vec3)
        self._vert_hi_wp = from_torch(self._vert_hi, dtype=wp.vec3)
        self._face_lo_wp = from_torch(self._face_lo, dtype=wp.vec3)
        self._face_hi_wp = from_torch(self._face_hi, dtype=wp.vec3)
        self._edge_lo_wp = from_torch(self._edge_lo, dtype=wp.vec3)
        self._edge_hi_wp = from_torch(self._edge_hi, dtype=wp.vec3)

        self._counters = torch.zeros(2, dtype=torch.int32, device=dev)
        self._counters_wp = from_torch(self._counters)
        self._flags = torch.zeros(2, dtype=torch.int32, device=dev)
        self._flags_wp = from_torch(self._flags)
        self._x_ref = torch.zeros((max(1, self.nv), 3), dtype=torch.float64, device=dev)
        self._x_ref_wp = from_torch(self._x_ref, dtype=wp.vec3d)

        self._alloc_cand_buffers(max(8192, 24 * self.nv), max(16384, 32 * self.ne))

        self._face_bvh: wp.Bvh | None = None
        self._edge_bvh: wp.Bvh | None = None
        self._bvh_step = 0

        self._valid = False
        self._built_rad = 0.0
        self._built_margin = 0.0
        self.n_cand_vt = 0
        self.n_cand_ee = 0
        self.builds = 0
        self.hits = 0

    def _alloc_cand_buffers(self, vt_cap: int, ee_cap: int) -> None:
        dev = self.device
        self._max_cand_vt = int(vt_cap)
        self._max_cand_ee = int(ee_cap)
        self._cand_v = torch.empty(self._max_cand_vt, dtype=torch.int32, device=dev)
        self._cand_f = torch.empty(self._max_cand_vt, dtype=torch.int32, device=dev)
        self._cand_ea = torch.empty(self._max_cand_ee, dtype=torch.int32, device=dev)
        self._cand_eb = torch.empty(self._max_cand_ee, dtype=torch.int32, device=dev)
        self._cand_v_wp = from_torch(self._cand_v)
        self._cand_f_wp = from_torch(self._cand_f)
        self._cand_ea_wp = from_torch(self._cand_ea)
        self._cand_eb_wp = from_torch(self._cand_eb)

    def invalidate(self) -> None:
        self._valid = False

    @torch.no_grad()
    def rebuild(self, x_surf_f64: torch.Tensor, *, query_radius: float, margin: float | None = None) -> tuple[int, int]:
        """Build/refit the shared BVH at ``x_surf_f64`` with conservative skin ``margin``."""
        m = self.default_margin if margin is None else max(float(margin), 0.0)
        q_rad = max(float(query_radius), self.d_hat)
        # Each AABB side is padded by 0.5 * q_rad + m so two overlapping padded AABBs satisfy
        # dist_inf(A_ref, B_ref) <= q_rad + 2*m.
        half_pad = 0.5 * q_rad + m

        if self.nv > 0:
            self._x_ref[: self.nv].copy_(x_surf_f64)
        dim_aabb = max(4, self.nv, self.nf, self.ne)
        with wp.ScopedStream(warp_stream(self.device), sync_enter=False, sync_exit=False):
            wp.launch(
                _verlet_build_aabbs_kernel,
                dim=dim_aabb,
                inputs=[
                    self._x_ref_wp, self._faces_wp, self._edges_wp,
                    self.nv, self.nf, self.ne, wp.float64(half_pad),
                    self._vert_lo_wp, self._vert_hi_wp,
                    self._face_lo_wp, self._face_hi_wp,
                    self._edge_lo_wp, self._edge_hi_wp,
                    self._counters_wp,
                ],
                device=self.wp_device,
            )
            need_full = (self._bvh_step % 32 == 0)
            self._bvh_step += 1
            if self.nf > 0:
                if self._face_bvh is None:
                    self._face_bvh = wp.Bvh(self._face_lo_wp, self._face_hi_wp)
                elif need_full:
                    self._face_bvh.rebuild()
                else:
                    self._face_bvh.refit()
            if self.ne > 1:
                if self._edge_bvh is None:
                    self._edge_bvh = wp.Bvh(self._edge_lo_wp, self._edge_hi_wp)
                elif need_full:
                    self._edge_bvh.rebuild()
                else:
                    self._edge_bvh.refit()

            def _launch_collect() -> None:
                if self.nv > 0 and self.nf > 0 and self._face_bvh is not None:
                    wp.launch(
                        _verlet_detect_vt_kernel,
                        dim=self.nv,
                        inputs=[
                            self._face_bvh.id,
                            self._vert_lo_wp, self._vert_hi_wp,
                            self._faces_wp, self._v_body_wp, self._f_body_wp,
                            self._v_dom_wp, self._f_dom_wp, self.self_contact,
                            self._max_cand_vt, self._counters_wp,
                            self._cand_v_wp, self._cand_f_wp,
                        ],
                        device=self.wp_device,
                    )
                if self.ne > 1 and self._edge_bvh is not None:
                    wp.launch(
                        _verlet_detect_ee_kernel,
                        dim=self.ne,
                        inputs=[
                            self._edge_bvh.id,
                            self._edge_lo_wp, self._edge_hi_wp,
                            self._edges_wp, self._e_body_wp, self._e_dom_wp, self.self_contact,
                            self._max_cand_ee, self._counters_wp,
                            self._cand_ea_wp, self._cand_eb_wp,
                        ],
                        device=self.wp_device,
                    )

            _launch_collect()

        c = self._counters.cpu().tolist()
        n_vt, n_ee = int(c[0]), int(c[1])
        if n_vt > self._max_cand_vt or n_ee > self._max_cand_ee:
            self._alloc_cand_buffers(
                max(self._max_cand_vt, n_vt + 2048),
                max(self._max_cand_ee, n_ee + 4096),
            )
            self._counters.zero_()
            with wp.ScopedStream(warp_stream(self.device), sync_enter=False, sync_exit=False):
                _launch_collect()
            c = self._counters.cpu().tolist()
            n_vt, n_ee = int(c[0]), int(c[1])

        self._valid = True
        self._built_rad = q_rad
        self._built_margin = m
        self.n_cand_vt = n_vt
        self.n_cand_ee = n_ee
        self.builds += 1
        return n_vt, n_ee

    @torch.no_grad()
    def check_and_get(
        self,
        x_cur_f64: torch.Tensor,
        *,
        x_prop_f64: torch.Tensor | None = None,
        query_radius: float | None = None,
    ) -> tuple[bool, int, int]:
        """Return ``(hit_ok, n_cand_vt, n_cand_ee)``.

        When ``x_prop_f64`` is None (IPC point query): guarantees a hit by rebuilding at ``x_cur_f64``
        if ``x_cur_f64`` drifted past ``margin``.
        When ``x_prop_f64`` is provided (DAT swept segment query): rebuilds if ``x_cur_f64`` drifted,
        and returns ``hit_ok=False`` only if a wild proposed step ``x_prop_f64`` exceeds ``margin``
        (allowing DAT to cleanly fall back to swept BVH for that step without invalidating ``x_ref``).
        """
        q_rad = self.d_hat if query_radius is None else max(self.d_hat, float(query_radius))
        if self.nv == 0:
            return True, 0, 0

        if (not self._valid) or (q_rad > self._built_rad + 1e-12):
            if x_prop_f64 is not None:
                return False, 0, 0
            n_vt, n_ee = self.rebuild(x_cur_f64, query_radius=q_rad)
            return True, n_vt, n_ee

        xc_wp = from_torch(x_cur_f64.contiguous(), dtype=wp.vec3d)
        has_prop = 1 if x_prop_f64 is not None else 0
        xp_wp = from_torch(x_prop_f64.contiguous(), dtype=wp.vec3d) if x_prop_f64 is not None else xc_wp
        self._flags.zero_()
        with wp.ScopedStream(warp_stream(self.device), sync_enter=False, sync_exit=False):
            wp.launch(
                _verlet_check_margin_kernel,
                dim=self.nv,
                inputs=[
                    xc_wp, xp_wp, self._x_ref_wp,
                    self.nv, has_prop, wp.float64(self._built_margin), self._flags_wp,
                ],
                device=self.wp_device,
            )
        fl = self._flags.cpu().tolist()
        cur_exc, prop_exc = (int(fl[0]) != 0), (int(fl[1]) != 0)
        if cur_exc:
            if x_prop_f64 is not None:
                return False, 0, 0
            n_vt, n_ee = self.rebuild(x_cur_f64, query_radius=q_rad)
            return True, n_vt, n_ee

        if prop_exc:
            return False, 0, 0
        self.hits += 1
        return True, self.n_cand_vt, self.n_cand_ee


__all__ = ["SharedVerletBroadphase"]
