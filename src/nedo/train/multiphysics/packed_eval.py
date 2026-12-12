"""Packed batched physics evaluators for Rod, contact-free Cloth, and Coupled multi-physics training."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import warp as wp

from nedo.energy.packed_cloth_kernels import (
    packed_cloth_bend_kernel as _packed_cloth_bend_kernel,
)
from nedo.energy.packed_cloth_kernels import (
    packed_cloth_stretch_kernel as _packed_cloth_stretch_kernel,
)
from nedo.energy.packed_cloth_kernels import (
    packed_cloth_vertex_kernel as _packed_cloth_vertex_kernel,
)
from nedo.energy.physical import _stretching_coefficients
from nedo.energy.tet_hessian import eval_batched_tet_packed
from nedo.model import Model
from nedo.nn.network import segment_reduce
from nedo.physics.abd.energies import (
    inertia_energy_grad_hess,
    ortho_energy_grad_hess,
)
from nedo.physics.abd.joints import BallJoint, DistanceJoint, RevoluteJoint, _JointBase
from nedo.physics.abd.math import (
    _eye3,
    _node_index,
    body_nodes,
    node_weights,
    spd_project_sym3x3,
)
from nedo.physics.coupled import CoupledSystem
from nedo.physics.rod import RodSystem
from nedo.physics.rod.system import matrix_to_sym3
from nedo.warp_utils import device_from_torch, from_torch, warp_stream

# ---------------------------------------------------------------------------
# 1. PackedRodBatch
# ---------------------------------------------------------------------------


class PackedRodBatch:
    """Single-pass vectorized evaluator for a batch of heterogeneous RodSystem instances."""

    def __init__(self, systems: Sequence[RodSystem], *, device: torch.device | None = None) -> None:
        self.systems = list(systems)
        self.num_episodes = len(self.systems)
        self.device = device if device is not None else self.systems[0].rest.device
        self.dtype = self.systems[0].rest.dtype

        v_counts = [len(s.rest) for s in self.systems]
        e_counts = [len(s.edges) for s in self.systems]
        h_counts = [len(s.hinges) for s in self.systems]
        self.num_verts = sum(v_counts)
        self.num_edges = sum(e_counts)
        self.num_hinges = sum(h_counts)

        self.v_lens = torch.tensor(v_counts, dtype=torch.int64, device=self.device)
        self.e_lens = torch.tensor(e_counts, dtype=torch.int64, device=self.device)
        self.h_lens = torch.tensor(h_counts, dtype=torch.int64, device=self.device)

        v_off = 0
        edges_list, hinges_list = [], []
        mass_list, inv_dt2_list, grav_list = [], [], []
        gk_list, gy_list, gr_list, spd_list = [], [], [], []
        has_ground_any = False

        for s, nv in zip(self.systems, v_counts):
            if len(s.edges) > 0:
                edges_list.append(s.edges.to(device=self.device, dtype=torch.int64) + v_off)
            if len(s.hinges) > 0:
                hinges_list.append(s.hinges.to(device=self.device, dtype=torch.int64) + v_off)
            mass_list.append(s.vertex_mass.to(device=self.device, dtype=self.dtype))
            inv_dt2_list.append(torch.full((nv,), 1.0 / (s.dt * s.dt), dtype=self.dtype, device=self.device))
            grav_list.append(torch.full((nv,), s.gravity, dtype=self.dtype, device=self.device))
            gk = float(s.ground_k)
            if gk > 0.0:
                has_ground_any = True
            gk_list.append(torch.full((nv,), gk, dtype=self.dtype, device=self.device))
            gy_list.append(torch.full((nv,), float(s.ground_y), dtype=self.dtype, device=self.device))
            gr_list.append(torch.full((nv,), float(s.ground_radius), dtype=self.dtype, device=self.device))
            spd_list.append(torch.full((nv,), float(s.spd_eps), dtype=self.dtype, device=self.device))
            v_off += nv

        self.edges = torch.cat(edges_list, dim=0) if edges_list else torch.empty((0, 2), dtype=torch.int64, device=self.device)
        self.hinges = torch.cat(hinges_list, dim=0) if hinges_list else torch.empty((0, 3), dtype=torch.int64, device=self.device)
        self.rest_lengths = (
            torch.cat([s.rest_lengths.to(device=self.device, dtype=self.dtype) for s in self.systems if len(s.edges) > 0])
            if edges_list else torch.empty((0,), dtype=self.dtype, device=self.device)
        )
        self.stretch_weight = (
            torch.cat([
                (s.stretch_stiffness / s.rest_lengths).to(device=self.device, dtype=self.dtype)
                for s in self.systems if len(s.edges) > 0
            ])
            if edges_list else torch.empty((0,), dtype=self.dtype, device=self.device)
        )
        if hinges_list:
            self.hinge_rest_lengths = torch.cat(
                [s.hinge_rest_lengths.to(device=self.device, dtype=self.dtype) for s in self.systems if len(s.hinges) > 0],
                dim=0,
            )
            self.bend_stiffness = torch.cat(
                [s.bend_stiffness.to(device=self.device, dtype=self.dtype) for s in self.systems if len(s.hinges) > 0]
            )
            self.rest_curvature = torch.cat(
                [s.rest_curvature.to(device=self.device, dtype=self.dtype).expand(len(s.hinges)) for s in self.systems if len(s.hinges) > 0]
            )
            lab, lbc = self.hinge_rest_lengths.unbind(dim=1)
            self.bend_weight = self.bend_stiffness / (0.5 * (lab + lbc))
            self.hinge_inv_lab = 1.0 / lab
            self.hinge_inv_lbc = 1.0 / lbc
            self.hinge_alpha = torch.stack((-self.hinge_inv_lab, self.hinge_inv_lab + self.hinge_inv_lbc, -self.hinge_inv_lbc), dim=1)
            self.hinge_alpha_sq = self.hinge_alpha.square()
            self.hinges_flat = self.hinges.reshape(-1)
        else:
            self.hinge_rest_lengths = torch.empty((0, 2), dtype=self.dtype, device=self.device)
            self.bend_stiffness = torch.empty((0,), dtype=self.dtype, device=self.device)
            self.rest_curvature = torch.empty((0,), dtype=self.dtype, device=self.device)
            self.bend_weight = torch.empty((0,), dtype=self.dtype, device=self.device)
            self.hinge_inv_lab = torch.empty((0,), dtype=self.dtype, device=self.device)
            self.hinge_inv_lbc = torch.empty((0,), dtype=self.dtype, device=self.device)
            self.hinge_alpha = torch.empty((0, 3), dtype=self.dtype, device=self.device)
            self.hinge_alpha_sq = torch.empty((0, 3), dtype=self.dtype, device=self.device)
            self.hinges_flat = torch.empty((0,), dtype=torch.int64, device=self.device)

        self.vertex_mass = torch.cat(mass_list, dim=0)
        self.inertia_weight = self.vertex_mass * torch.cat(inv_dt2_list, dim=0)
        self.mg = self.vertex_mass * torch.cat(grav_list, dim=0)
        self.has_ground = has_ground_any
        self.ground_k = torch.cat(gk_list, dim=0)
        self.ground_y = torch.cat(gy_list, dim=0)
        self.ground_radius = torch.cat(gr_list, dim=0)
        self.spd_eps = torch.cat(spd_list, dim=0)
        # Episode index for edges and hinges (used only for per-episode energy reduction)
        self.e_ep_ids = torch.repeat_interleave(
            torch.arange(self.num_episodes, dtype=torch.int64, device=self.device), self.e_lens,
        )
        self.h_ep_ids = torch.repeat_interleave(
            torch.arange(self.num_episodes, dtype=torch.int64, device=self.device), self.h_lens,
        )

    @staticmethod
    def _dist_derivs(delta: torch.Tensor, rest_d: torch.Tensor, weight: torch.Tensor, *, need_hess: bool):
        length = torch.linalg.vector_norm(delta, dim=-1)
        safe_l = length.clamp_min(1.0e-12)
        ext = length - rest_d
        energy = 0.5 * weight * ext.square()
        grad = (weight * ext / safe_l)[:, None] * delta
        if not need_hess:
            return energy, grad, None
        direction = delta / safe_l[:, None]
        outer = direction[:, :, None] * direction[:, None, :]
        eye = _eye3(delta)
        trans = (weight * (1.0 - rest_d / safe_l)).clamp_min(0.0)
        hess = weight[:, None, None] * outer + trans[:, None, None] * (eye - outer)
        return energy, grad, hess

    @torch.no_grad()
    def eval(
        self,
        x: torch.Tensor,
        inertial: torch.Tensor,
        *,
        need_energy: bool = True,
        need_grad: bool = True,
        need_hess: bool = True,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        nv = self.num_verts
        ep_energy = x.new_zeros(self.num_episodes) if need_energy else None

        # Vertex inertia + gravity + ground
        diff = x - inertial
        if need_energy:
            assert ep_energy is not None
            v_e = 0.5 * (self.inertia_weight[:, None] * diff.square()).sum(dim=-1) + self.mg * x[:, 1]
        else:
            v_e = None

        grad = self.inertia_weight[:, None] * diff if need_grad else None
        if grad is not None:
            grad[:, 1].add_(self.mg)

        hess6 = x.new_zeros((nv, 6)) if need_hess else None
        if hess6 is not None:
            hess6[:, :3] = self.inertia_weight[:, None]

        if self.has_ground:
            pen = (self.ground_radius - (x[:, 1] - self.ground_y)).clamp_min(0.0)
            if v_e is not None:
                v_e = v_e + (self.ground_k / 3.0) * pen.pow(3)
            if grad is not None:
                grad[:, 1].sub_(self.ground_k * pen.square())
            if hess6 is not None:
                hess6[:, 1].add_(2.0 * self.ground_k * pen)

        if v_e is not None and ep_energy is not None:
            ep_energy.add_(segment_reduce(v_e, "sum", lengths=self.v_lens, unsafe=True))

        # Stretch
        if self.num_edges > 0:
            ei, ej = self.edges[:, 0], self.edges[:, 1]
            e_st, g_st, h_st = self._dist_derivs(x[ej] - x[ei], self.rest_lengths, self.stretch_weight, need_hess=need_hess)
            if ep_energy is not None:
                ep_energy.index_add_(0, self.e_ep_ids, e_st)
            if grad is not None:
                grad.index_add_(0, ei, -g_st)
                grad.index_add_(0, ej, g_st)
            if hess6 is not None and h_st is not None:
                b6 = matrix_to_sym3(h_st)
                h_st_v = x.new_zeros((nv, 6))
                h_st_v.index_add_(0, ei, b6)
                h_st_v.index_add_(0, ej, b6)
                fl = self.spd_eps * (1.0 + h_st_v[:, :3].abs().amax(dim=-1))
                hess6.add_(h_st_v)
                hess6[:, :3].add_(fl[:, None])
        elif hess6 is not None:
            hess6[:, :3].add_(self.spd_eps[:, None])

        # Bending
        if self.num_hinges > 0:
            ha, hb, hc = self.hinges[:, 0], self.hinges[:, 1], self.hinges[:, 2]
            q = (x[hb] - x[ha]) * self.hinge_inv_lab[:, None] - (x[hc] - x[hb]) * self.hinge_inv_lbc[:, None]
            e_bn, q_g, q_h = self._dist_derivs(q, self.rest_curvature, self.bend_weight, need_hess=need_hess)
            if ep_energy is not None:
                ep_energy.index_add_(0, self.h_ep_ids, e_bn)
            if grad is not None:
                cg = (self.hinge_alpha[:, :, None] * q_g[:, None, :]).reshape(-1, 3)
                grad.index_add_(0, self.hinges_flat, cg)
            if hess6 is not None and q_h is not None:
                ch = self.hinge_alpha_sq[:, :, None, None] * q_h[:, None, :, :]
                b6 = matrix_to_sym3(ch).reshape(-1, 6)
                h_bn_v = x.new_zeros((nv, 6))
                h_bn_v.index_add_(0, self.hinges_flat, b6)
                fl = self.spd_eps * (1.0 + h_bn_v[:, :3].abs().amax(dim=-1))
                hess6.add_(h_bn_v)
                hess6[:, :3].add_(fl[:, None])
        elif hess6 is not None:
            hess6[:, :3].add_(self.spd_eps[:, None])

        return ep_energy, grad, hess6


# ---------------------------------------------------------------------------
# 2. PackedClothNoContactBatch
# ---------------------------------------------------------------------------


class PackedClothNoContactBatch:
    """Single-launch batched evaluator for contact-free cloth meshes (ProcCloth & Coupled cloth subdomains)."""

    def __init__(
        self,
        models: Sequence[Model],
        *,
        stitch_edges: Sequence[torch.Tensor | None] | None = None,
        stitch_stiffness: Sequence[float] | None = None,
        ground_y: Sequence[float | None] | None = None,
        ground_k: Sequence[float] | None = None,
        device: torch.device | None = None,
    ) -> None:
        self.models = list(models)
        self.num_episodes = len(self.models)
        self.device = device if device is not None else self.models[0].rest.device
        self.dtype = torch.float32

        v_counts = [len(m.rest) for m in self.models]
        f_counts = [len(m.faces) for m in self.models]
        h_counts = [len(m.bending_indices) for m in self.models]
        self.num_verts = sum(v_counts)
        self.num_faces = sum(f_counts)
        self.num_hinges = sum(h_counts)

        self.v_lens = torch.tensor(v_counts, dtype=torch.int64, device=self.device)
        self.f_lens = torch.tensor(f_counts, dtype=torch.int64, device=self.device)
        self.h_lens = torch.tensor(h_counts, dtype=torch.int64, device=self.device)

        v_off = 0
        mass_l, inv_dt2_l, grav_l, gy_l, gk_l = [], [], [], [], []
        faces_l, dm_l, area_l, mu_l, bulk_l, slope_l = [], [], [], [], [], []
        hinges_l, bweight_l = [], []
        st_a_l, st_b_l, st_k_l, st_ep_l = [], [], [], []

        for idx, (m, nv, nf, nh) in enumerate(zip(self.models, v_counts, f_counts, h_counts)):
            dt = float(m.config.dt)
            grav = float(m.config.gravity)
            mass_l.append(m.vertex_mass.to(device=self.device, dtype=torch.float32))
            inv_dt2_l.append(torch.full((nv,), 1.0 / (dt * dt), dtype=torch.float32, device=self.device))
            grav_l.append(torch.full((nv,), grav, dtype=torch.float32, device=self.device))
            gy_val = None if ground_y is None else ground_y[idx]
            gk_val = 0.0 if (ground_k is None or gy_val is None) else float(ground_k[idx])
            gy_l.append(torch.full((nv,), 0.0 if gy_val is None else float(gy_val), dtype=torch.float32, device=self.device))
            gk_l.append(torch.full((nv,), gk_val, dtype=torch.float32, device=self.device))

            if nf > 0:
                faces_l.append(m.faces.to(device=self.device, dtype=torch.int32) + v_off)
                dm_l.append(m.dm_inverse.to(device=self.device, dtype=torch.float32))
                area_l.append(m.face_area.to(device=self.device, dtype=torch.float32))
                bulk, slope = _stretching_coefficients(m.material)
                mu_l.append(torch.full((nf,), float(m.material.tri_ke), dtype=torch.float32, device=self.device))
                bulk_l.append(torch.full((nf,), float(bulk), dtype=torch.float32, device=self.device))
                slope_l.append(torch.full((nf,), float(slope), dtype=torch.float32, device=self.device))
            if nh > 0:
                hinges_l.append(m.bending_indices.to(device=self.device, dtype=torch.int32) + v_off)
                bweight_l.append(m.bending_weight.to(device=self.device, dtype=torch.float32))

            if stitch_edges is not None and stitch_stiffness is not None:
                se = stitch_edges[idx]
                sk = float(stitch_stiffness[idx])
                if se is not None and len(se) > 0 and sk > 0.0:
                    se_d = se.to(device=self.device, dtype=torch.int64)
                    st_a_l.append(se_d[:, 0] + v_off)
                    st_b_l.append(se_d[:, 1] + v_off)
                    st_k_l.append(torch.full((len(se_d),), sk, dtype=torch.float32, device=self.device))
                    st_ep_l.append(torch.full((len(se_d),), idx, dtype=torch.int64, device=self.device))

            v_off += nv

        self.mass = torch.cat(mass_l, dim=0).contiguous()
        self.inv_dt2 = torch.cat(inv_dt2_l, dim=0).contiguous()
        self.gravity = torch.cat(grav_l, dim=0).contiguous()
        self.ground_y = torch.cat(gy_l, dim=0).contiguous()
        self.ground_k = torch.cat(gk_l, dim=0).contiguous()

        self.faces = torch.cat(faces_l, dim=0).contiguous() if faces_l else torch.empty((0, 3), dtype=torch.int32, device=self.device)
        self.dm = torch.cat(dm_l, dim=0).contiguous() if dm_l else torch.empty((0, 2, 2), dtype=torch.float32, device=self.device)
        self.area = torch.cat(area_l, dim=0).contiguous() if area_l else torch.empty((0,), dtype=torch.float32, device=self.device)
        self.mu = torch.cat(mu_l, dim=0).contiguous() if mu_l else torch.empty((0,), dtype=torch.float32, device=self.device)
        self.bulk = torch.cat(bulk_l, dim=0).contiguous() if bulk_l else torch.empty((0,), dtype=torch.float32, device=self.device)
        self.slope = torch.cat(slope_l, dim=0).contiguous() if slope_l else torch.empty((0,), dtype=torch.float32, device=self.device)

        self.hinges = torch.cat(hinges_l, dim=0).contiguous() if hinges_l else torch.empty((0, 4), dtype=torch.int32, device=self.device)
        self.bending_weight = torch.cat(bweight_l, dim=0).contiguous() if bweight_l else torch.empty((0,), dtype=torch.float32, device=self.device)

        self.has_stitches = len(st_a_l) > 0
        if self.has_stitches:
            self.st_a = torch.cat(st_a_l, dim=0)
            self.st_b = torch.cat(st_b_l, dim=0)
            self.st_k = torch.cat(st_k_l, dim=0)
            self.st_ep = torch.cat(st_ep_l, dim=0)
        else:
            self.st_a = self.st_b = self.st_ep = torch.empty((0,), dtype=torch.int64, device=self.device)
            self.st_k = torch.empty((0,), dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def eval(
        self,
        x: torch.Tensor,
        inertial: torch.Tensor,
        *,
        need_energy: bool = True,
        need_grad: bool = True,
        need_hess: bool = True,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        wp.init()
        x_c = x.contiguous()
        i_c = inertial.contiguous()
        nv, nf, nh = self.num_verts, self.num_faces, self.num_hinges

        v_e = x_c.new_empty(nv) if need_energy else x_c.new_empty(0)
        f_e = x_c.new_empty(nf) if (need_energy and nf > 0) else x_c.new_empty(0)
        h_e = x_c.new_empty(nh) if (need_energy and nh > 0) else x_c.new_empty(0)
        grad = x_c.new_empty((nv, 3)) if need_grad else x_c.new_empty((0, 3))
        hess6 = x_c.new_empty((nv, 6)) if need_hess else x_c.new_empty((0, 6))

        do_e = 1 if need_energy else 0
        do_g = 1 if need_grad else 0
        do_h = 1 if need_hess else 0

        wp_dev = device_from_torch(x_c.device)
        with wp.ScopedStream(warp_stream(x_c.device), sync_enter=False, sync_exit=False):
            wp.launch(
                _packed_cloth_vertex_kernel,
                nv,
                inputs=[
                    from_torch(x_c, dtype=wp.vec3),
                    from_torch(i_c, dtype=wp.vec3),
                    from_torch(self.mass),
                    from_torch(self.inv_dt2),
                    from_torch(self.gravity),
                    from_torch(self.ground_y),
                    from_torch(self.ground_k),
                    do_e, do_g, do_h,
                    from_torch(v_e),
                    from_torch(grad, dtype=wp.vec3),
                    from_torch(hess6),
                ],
                device=wp_dev,
            )
            if nf > 0:
                wp.launch(
                    _packed_cloth_stretch_kernel,
                    nf,
                    inputs=[
                        from_torch(x_c, dtype=wp.vec3),
                        from_torch(self.faces),
                        from_torch(self.dm),
                        from_torch(self.area),
                        from_torch(self.mu),
                        from_torch(self.bulk),
                        from_torch(self.slope),
                        do_e, do_g, do_h,
                        from_torch(f_e),
                        from_torch(grad, dtype=wp.vec3),
                        from_torch(hess6),
                    ],
                    device=wp_dev,
                )
            if nh > 0:
                wp.launch(
                    _packed_cloth_bend_kernel,
                    nh,
                    inputs=[
                        from_torch(x_c, dtype=wp.vec3),
                        from_torch(self.hinges),
                        from_torch(self.bending_weight),
                        do_e, do_g, do_h,
                        from_torch(h_e),
                        from_torch(grad, dtype=wp.vec3),
                        from_torch(hess6),
                    ],
                    device=wp_dev,
                )

        ep_energy = None
        if need_energy:
            ep_energy = segment_reduce(v_e, "sum", lengths=self.v_lens, unsafe=True)
            if nf > 0:
                ep_energy = ep_energy + segment_reduce(f_e, "sum", lengths=self.f_lens, unsafe=True)
            if nh > 0:
                ep_energy = ep_energy + segment_reduce(h_e, "sum", lengths=self.h_lens, unsafe=True)

        if self.has_stitches:
            diff = x_c[self.st_a] - x_c[self.st_b]
            if ep_energy is not None:
                ep_energy.index_add_(0, self.st_ep, 0.5 * self.st_k * diff.square().sum(dim=-1))
            if need_grad:
                f_st = self.st_k[:, None] * diff
                grad.index_add_(0, self.st_a, f_st)
                grad.index_add_(0, self.st_b, -f_st)
            if need_hess:
                k3 = self.st_k[:, None].expand(-1, 3)
                hess6[:, :3].index_add_(0, self.st_a, k3)
                hess6[:, :3].index_add_(0, self.st_b, k3)

        return ep_energy, (grad if need_grad else None), (hess6 if need_hess else None)


# ---------------------------------------------------------------------------
# 3. PackedCoupledBatch
# ---------------------------------------------------------------------------


def _pack_abd_joints(
    abd_entries: list[tuple[int, int, Sequence[_JointBase]]],
    device: torch.device,
) -> tuple[list[Any], list[torch.Tensor]]:
    """Group ABD joints from multiple CoupledSystems by (class, mode_b) into single batched joints."""
    groups: dict[tuple[type, str], list[tuple[int, int, Any]]] = {}
    for ep_idx, b_off, jlist in abd_entries:
        for j in jlist:
            if len(j) == 0:
                continue
            groups.setdefault((type(j), j.mode_b), []).append((ep_idx, b_off, j))

    packed_joints: list[Any] = []
    joint_rows: list[torch.Tensor] = []

    for (j_cls, mode_b), items in groups.items():
        body_a = torch.cat([j.body_a.to(device=device, dtype=torch.long) + b_off for _, b_off, j in items])
        local_a = torch.cat([j.local_a.to(device=device, dtype=torch.float32) for _, _, j in items])
        stiff = torch.cat([j.stiffness.to(device=device, dtype=torch.float32) for _, _, j in items])
        rows = torch.cat([torch.full((len(j),), ep_idx, dtype=torch.long, device=device) for ep_idx, _, j in items])

        kw: dict = {"dtype": torch.float32, "device": device}
        if mode_b == "body":
            kw["body_b"] = torch.cat([j.body_b.to(device=device, dtype=torch.long) + b_off for _, b_off, j in items])
            kw["local_b"] = torch.cat([j.local_b.to(device=device, dtype=torch.float32) for _, _, j in items])
        elif mode_b == "world":
            kw["world_b"] = torch.cat([j.world_b.to(device=device, dtype=torch.float32) for _, _, j in items])
        else:
            raise NotImplementedError(f"PackedCoupledBatch does not expect ABD joint mode_b={mode_b!r}")

        if issubclass(j_cls, RevoluteJoint):
            axis_a = torch.cat([j.axis_a.to(device=device, dtype=torch.float32) for _, _, j in items])
            stiff_ax = torch.cat([j.stiffness_axis.to(device=device, dtype=torch.float32) for _, _, j in items])
            if mode_b == "body":
                kw["axis_b"] = torch.cat([j.axis_b.to(device=device, dtype=torch.float32) for _, _, j in items])
            else:
                kw["world_axis_b"] = torch.cat([j.world_axis_b.to(device=device, dtype=torch.float32) for _, _, j in items])
            packed_joints.append(j_cls(body_a, local_a, axis_a, stiff, stiffness_axis=stiff_ax, **kw))
        elif issubclass(j_cls, BallJoint):
            packed_joints.append(j_cls(body_a, local_a, stiff, **kw))
        elif issubclass(j_cls, DistanceJoint):
            rest_l = torch.cat([j.rest_length.to(device=device, dtype=torch.float32) for _, _, j in items])
            packed_joints.append(j_cls(body_a, local_a, rest_l, stiff, **kw))
        else:
            raise TypeError(f"Unsupported ABD joint class: {j_cls}")
        joint_rows.append(rows)
    return packed_joints, joint_rows


class PackedCoupledBatch:
    """Single-pass batched evaluator for a batch of CoupledSystem episodes (ABD + Tet + Cloth + Rod + couplings)."""

    def __init__(self, systems: Sequence[CoupledSystem], *, device: torch.device | None = None) -> None:
        self.systems = list(systems)
        self.num_episodes = len(self.systems)
        self.device = device if device is not None else self.systems[0].device

        node_counts = [s.num_nodes for s in self.systems]
        self.num_nodes = sum(node_counts)
        ep_offsets = np.cumsum([0] + node_counts).tolist()

        # --- Subdomain index maps & batched structures ---
        abd_src, tet_src, cloth_src, rod_src = [], [], [], []
        abd_lengths, abd_masses, abd_kappa, abd_vols, abd_mm, abd_grav, abd_ep = [], [], [], [], [], [], []
        abd_c_ids, abd_c_loc, abd_c_gk, abd_c_gy, abd_c_gr, abd_c_ep = [], [], [], [], [], []
        abd_joint_entries: list[tuple[int, int, Sequence[_JointBase]]] = []
        abd_body_off = 0

        tet_list, tet_ep_ids = [], []
        cloth_models, cloth_gy, cloth_gk, cloth_ep_ids = [], [], [], []
        rod_list, rod_ep_ids = [], []

        bv_bnodes, bv_wa, bv_vidx, bv_stiff, bv_ep = [], [], [], [], []
        sp0_a, sp0_b, sp0_k, sp0_ep = [], [], [], []
        sp1_a, sp1_b, sp1_k, sp1_r, sp1_ep = [], [], [], [], []

        for ep_idx, s in enumerate(self.systems):
            base = ep_offsets[ep_idx]

            if s.abd is not None:
                sl = s.slices["abd"]
                abd_src.append(torch.arange(base + sl.start, base + sl.stop, dtype=torch.long, device=self.device))
                a = s.abd
                nb = a.num_bodies
                abd_lengths.append(a.lengths.to(device=self.device, dtype=torch.float32))
                abd_masses.append(a.masses.to(device=self.device, dtype=torch.float32))
                abd_kappa.append(a.kappa.to(device=self.device, dtype=torch.float32))
                abd_vols.append(a.volumes.to(device=self.device, dtype=torch.float32))
                abd_mm.append(a.mass_matrix.to(device=self.device, dtype=torch.float32) * (1.0 / (a.dt * a.dt)))
                g_val = float(a.gravity) if isinstance(a.gravity, (int, float)) else float(a.gravity.item())
                abd_grav.append(torch.full((nb,), g_val, dtype=torch.float32, device=self.device))
                abd_ep.append(torch.full((nb,), ep_idx, dtype=torch.long, device=self.device))
                if a.joints:
                    abd_joint_entries.append((ep_idx, abd_body_off, a.joints))
                if a.ground_k > 0.0 and a.contact_body_ids.numel() > 0:
                    nc = int(a.contact_body_ids.numel())
                    abd_c_ids.append(a.contact_body_ids.to(device=self.device, dtype=torch.long) + abd_body_off)
                    abd_c_loc.append(a.contact_local.to(device=self.device, dtype=torch.float32))
                    abd_c_gk.append(torch.full((nc,), float(a.ground_k), dtype=torch.float32, device=self.device))
                    abd_c_gy.append(torch.full((nc,), float(a.ground_y), dtype=torch.float32, device=self.device))
                    abd_c_gr.append(torch.full((nc,), float(a.ground_radius), dtype=torch.float32, device=self.device))
                    abd_c_ep.append(torch.full((nc,), ep_idx, dtype=torch.long, device=self.device))
                abd_body_off += nb

            if s.tet is not None:
                sl = s.slices["tet"]
                tet_src.append(torch.arange(base + sl.start, base + sl.stop, dtype=torch.long, device=self.device))
                tet_list.append(s.tet)
                tet_ep_ids.append(ep_idx)

            if s.cloth_model is not None:
                sl = s.slices["cloth"]
                cloth_src.append(torch.arange(base + sl.start, base + sl.stop, dtype=torch.long, device=self.device))
                cloth_models.append(s.cloth_model)
                cloth_gy.append(s.cloth_ground_y)
                cloth_gk.append(s.cloth_ground_k)
                cloth_ep_ids.append(ep_idx)

            if s.rod is not None:
                sl = s.slices["rod"]
                rod_src.append(torch.arange(base + sl.start, base + sl.stop, dtype=torch.long, device=self.device))
                rod_list.append(s.rod)
                rod_ep_ids.append(ep_idx)

            for b_nodes, w_a, v_idx, stiff in s._bv_prepared:
                c_n = int(v_idx.numel())
                bv_bnodes.append(b_nodes + base)
                bv_wa.append(w_a)
                bv_vidx.append(v_idx + base)
                bv_stiff.append(stiff)
                bv_ep.append(torch.full((c_n,), ep_idx, dtype=torch.long, device=self.device))

            for sp in s.vertex_spring_couplings:
                c_n = int(sp.vertex_a.numel())
                ep_t = torch.full((c_n,), ep_idx, dtype=torch.long, device=self.device)
                if sp.rest_length is None:
                    sp0_a.append(sp.vertex_a + base)
                    sp0_b.append(sp.vertex_b + base)
                    sp0_k.append(sp.stiffness)
                    sp0_ep.append(ep_t)
                else:
                    sp1_a.append(sp.vertex_a + base)
                    sp1_b.append(sp.vertex_b + base)
                    sp1_k.append(sp.stiffness)
                    sp1_r.append(sp.rest_length)
                    sp1_ep.append(ep_t)

        # Build ABD packed state
        self.has_abd = abd_body_off > 0
        if self.has_abd:
            self.abd_src = torch.cat(abd_src)
            self.abd_num_bodies = abd_body_off
            self.abd_lengths = torch.cat(abd_lengths)
            self.abd_masses = torch.cat(abd_masses)
            self.abd_kappa = torch.cat(abd_kappa)
            self.abd_vols = torch.cat(abd_vols)
            self.abd_mm = torch.cat(abd_mm, dim=0)
            self.abd_mg = self.abd_masses * torch.cat(abd_grav)
            self.abd_ep = torch.cat(abd_ep)
            self.abd_joints, self.abd_joint_rows = _pack_abd_joints(abd_joint_entries, self.device)
            self.has_abd_ground = len(abd_c_ids) > 0
            if self.has_abd_ground:
                self.abd_c_ids = torch.cat(abd_c_ids)
                self.abd_c_loc = torch.cat(abd_c_loc, dim=0)
                self.abd_c_gk = torch.cat(abd_c_gk)
                self.abd_c_gy = torch.cat(abd_c_gy)
                self.abd_c_gr = torch.cat(abd_c_gr)
                self.abd_c_ep = torch.cat(abd_c_ep)
                self.abd_c_w = node_weights(self.abd_c_loc, self.abd_lengths[self.abd_c_ids])
                self.abd_c_idx = _node_index(self.abd_c_ids, self.abd_lengths)

        # Build Tet packed state
        self.has_tet = len(tet_list) > 0
        if self.has_tet:
            self.tet_src = torch.cat(tet_src)
            self.tet_ep_index = torch.tensor(tet_ep_ids, dtype=torch.long, device=self.device)
            tv_counts = [len(t.rest) for t in tet_list]
            tt_counts = [len(t.tets) for t in tet_list]
            self.tet_v_lens = torch.tensor(tv_counts, dtype=torch.int64, device=self.device)
            self.tet_t_lens = torch.tensor(tt_counts, dtype=torch.int64, device=self.device)
            t_off = 0
            tets_p = []
            dt_v, grav_v, has_g_v, gy_v, gk_v, gr_v, fric_v, feps_v = [], [], [], [], [], [], [], []
            tet_has_ground = False
            tet_has_fric = False
            for t, nv in zip(tet_list, tv_counts):
                tets_p.append(t.tets.to(device=self.device, dtype=torch.int32) + t_off)
                dt_v.append(torch.full((nv,), float(t.dt), dtype=torch.float32, device=self.device))
                grav_v.append(torch.full((nv,), float(t.gravity), dtype=torch.float32, device=self.device))
                has_g_v.append(torch.zeros(nv, dtype=torch.int32, device=self.device))
                gy_v.append(torch.full((nv,), float(t.ground_y), dtype=torch.float32, device=self.device))
                gk = float(t.ground_k) if t.has_ground else 0.0
                if gk > 0.0:
                    tet_has_ground = True
                if gk > 0.0 and float(t.friction) > 0.0:
                    tet_has_fric = True
                gk_v.append(torch.full((nv,), gk, dtype=torch.float32, device=self.device))
                gr_v.append(torch.full((nv,), float(t.ground_radius), dtype=torch.float32, device=self.device))
                fric_v.append(torch.full((nv,), float(t.friction), dtype=torch.float32, device=self.device))
                feps_v.append(torch.full((nv,), float(t.friction_eps) * float(t.dt), dtype=torch.float32, device=self.device))
                t_off += nv
            self.tet_tets = torch.cat(tets_p, dim=0).contiguous()
            self.tet_dm = torch.cat([t.dm_inv.to(device=self.device, dtype=torch.float32) for t in tet_list], dim=0).contiguous()
            self.tet_vol = torch.cat([t.volume.to(device=self.device, dtype=torch.float32) for t in tet_list]).contiguous()
            self.tet_mu = torch.cat([t.tet_mu.to(device=self.device, dtype=torch.float32) for t in tet_list]).contiguous()
            self.tet_lam = torch.cat([t.tet_lam.to(device=self.device, dtype=torch.float32) for t in tet_list]).contiguous()
            self.tet_mass = torch.cat([t.vertex_mass.to(device=self.device, dtype=torch.float32) for t in tet_list]).contiguous()
            self.tet_dt_v = torch.cat(dt_v).contiguous()
            self.tet_grav_v = torch.cat(grav_v).contiguous()
            self.tet_has_g_zero = torch.cat(has_g_v).contiguous()
            self.tet_gy_v = torch.cat(gy_v)
            self.tet_gk_v = torch.cat(gk_v)
            self.tet_gr_v = torch.cat(gr_v)
            self.tet_fric_v = torch.cat(fric_v)
            self.tet_feps_v = torch.cat(feps_v)
            self.tet_has_ground = tet_has_ground
            self.tet_has_fric = tet_has_fric

        # Build Cloth packed state
        self.has_cloth = len(cloth_models) > 0
        if self.has_cloth:
            self.cloth_src = torch.cat(cloth_src)
            self.cloth_ep_index = torch.tensor(cloth_ep_ids, dtype=torch.long, device=self.device)
            self.cloth_batch = PackedClothNoContactBatch(
                cloth_models, ground_y=cloth_gy, ground_k=cloth_gk, device=self.device,
            )

        # Build Rod packed state
        self.has_rod = len(rod_list) > 0
        if self.has_rod:
            self.rod_src = torch.cat(rod_src)
            self.rod_ep_index = torch.tensor(rod_ep_ids, dtype=torch.long, device=self.device)
            self.rod_batch = PackedRodBatch(rod_list, device=self.device)

        # Build couplings packed state
        self.has_bv = len(bv_vidx) > 0
        if self.has_bv:
            self.bv_bnodes = torch.cat(bv_bnodes, dim=0)
            self.bv_bnodes_flat = self.bv_bnodes.reshape(-1)
            self.bv_wa = torch.cat(bv_wa, dim=0)
            self.bv_vidx = torch.cat(bv_vidx, dim=0)
            self.bv_stiff = torch.cat(bv_stiff, dim=0)
            self.bv_ep = torch.cat(bv_ep, dim=0)
            self.bv_h_body = (self.bv_stiff.unsqueeze(-1) * self.bv_wa.square()).reshape(-1, 1).expand(-1, 3)
            self.bv_h_v = self.bv_stiff.unsqueeze(-1).expand(-1, 3)

        self.has_sp0 = len(sp0_a) > 0
        if self.has_sp0:
            self.sp0_a = torch.cat(sp0_a)
            self.sp0_b = torch.cat(sp0_b)
            self.sp0_k = torch.cat(sp0_k)
            self.sp0_ep = torch.cat(sp0_ep)
            self.sp0_k3 = self.sp0_k.unsqueeze(-1).expand(-1, 3)

        self.has_sp1 = len(sp1_a) > 0
        if self.has_sp1:
            self.sp1_a = torch.cat(sp1_a)
            self.sp1_b = torch.cat(sp1_b)
            self.sp1_k = torch.cat(sp1_k)
            self.sp1_r = torch.cat(sp1_r)
            self.sp1_ep = torch.cat(sp1_ep)

    @torch.no_grad()
    def eval(
        self,
        x_packed: torch.Tensor,
        inertial_packed: torch.Tensor,
        current_packed: torch.Tensor,
        *,
        need_energy: bool = True,
        need_grad: bool = True,
        need_hess: bool = True,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        x = x_packed.detach().to(device=self.device, dtype=torch.float32)
        inert = inertial_packed.detach().to(device=self.device, dtype=torch.float32)
        cur = current_packed.detach().to(device=self.device, dtype=torch.float32)

        ep_e = x.new_zeros(self.num_episodes) if need_energy else None
        grad = x.new_zeros((self.num_nodes, 3)) if need_grad else None
        hess6 = x.new_zeros((self.num_nodes, 6)) if need_hess else None

        # 1. ABD
        if self.has_abd:
            q = x[self.abd_src]
            iq = inert[self.abd_src]
            nb = self.abd_num_bodies
            terms = ortho_energy_grad_hess(
                q, self.abd_lengths, self.abd_kappa, self.abd_vols,
                need_hess=need_hess, spd_eps=None, _validate=False, per_body_energy=need_energy,
            )
            g_a, h_a = terms.grad, terms.hess6
            in_t = inertia_energy_grad_hess(
                q, iq, self.abd_mm, 1.0, need_hess=need_hess, spd_eps=None, per_body_energy=need_energy,
            )
            g_a.add_(in_t.grad)
            if need_hess:
                assert h_a is not None and in_t.hess6 is not None
                h_a.add_(in_t.hess6)
            nodes_q = body_nodes(q)
            g_a[0::4, 1].add_(self.abd_mg)
            if need_energy and ep_e is not None:
                body_e = terms.energy + in_t.energy + self.abd_mg * nodes_q[:, 0, 1]
                ep_e.index_add_(0, self.abd_ep, body_e)
            for j, rows in zip(self.abd_joints, self.abd_joint_rows):
                jt = j.energy_grad_hess(
                    q, self.abd_lengths, nb, need_hess=need_hess, spd_eps=None,
                    _validate=False, grad_out=g_a, hess_out=h_a, per_row_energy=need_energy,
                )
                if need_energy and ep_e is not None:
                    ep_e.index_add_(0, rows, jt.energy)
            if self.has_abd_ground:
                x_y = (self.abd_c_w * nodes_q[self.abd_c_ids, :, 1]).sum(dim=1)
                pen = (self.abd_c_gr - (x_y - self.abd_c_gy)).clamp_min(0.0)
                if need_energy and ep_e is not None:
                    ep_e.index_add_(0, self.abd_c_ep, self.abd_c_gk * pen.pow(3) / 3.0)
                fy = -self.abd_c_gk * pen.square()
                g_a[:, 1].index_add_(0, self.abd_c_idx.reshape(-1), (self.abd_c_w * fy.unsqueeze(1)).reshape(-1))
                if need_hess and h_a is not None:
                    hy = 2.0 * self.abd_c_gk * pen
                    h_a[:, 1].index_add_(0, self.abd_c_idx.reshape(-1), (self.abd_c_w.square() * hy.unsqueeze(1)).reshape(-1))
            if need_grad and grad is not None:
                grad[self.abd_src] = g_a
            if need_hess and hess6 is not None and h_a is not None:
                hess6[self.abd_src] = spd_project_sym3x3(h_a, 1e-6)

        # 2. Tet
        if self.has_tet:
            xt = x[self.tet_src]
            it = inert[self.tet_src]
            ct = cur[self.tet_src]
            e_t, g_t, h_t = eval_batched_tet_packed(
                xt, it, ct, self.tet_mass, self.tet_dt_v, self.tet_grav_v,
                self.tet_has_g_zero, self.tet_gy_v,
                self.tet_tets, self.tet_dm, self.tet_vol, self.tet_mu, self.tet_lam,
                self.tet_v_lens, self.tet_t_lens,
                ground_radius=0.0, ground_k=0.0,
                need_energy=need_energy, need_grad=need_grad, need_hess=need_hess,
            )
            if self.tet_has_ground:
                pen = (self.tet_gr_v - (xt[:, 1] - self.tet_gy_v)).clamp_min(0.0)
                load = self.tet_gk_v * pen * pen
                if need_energy and e_t is not None:
                    eg = load * pen / 3.0
                    if self.tet_has_fric:
                        rel_x = xt[:, 0] - ct[:, 0]
                        rel_z = xt[:, 2] - ct[:, 2]
                        norm = (rel_x * rel_x + rel_z * rel_z).clamp_min(0.0).sqrt()
                        eps = self.tet_feps_v
                        f_lim = self.tet_fric_v * load
                        in_stick = (eps > 0.0) & (norm < eps)
                        in_slip = (~in_stick) & (norm > 0.0)
                        eg = eg + torch.where(
                            in_stick, f_lim * (0.5 * norm * norm / eps.clamp_min(1e-12)),
                            torch.where(in_slip, f_lim * (norm - 0.5 * eps), torch.zeros_like(norm)),
                        )
                    e_t = e_t + segment_reduce(eg, "sum", lengths=self.tet_v_lens, unsafe=True)
                if need_grad and g_t is not None:
                    g_t[:, 1].sub_(load)
                    if self.tet_has_fric:
                        rel_x = xt[:, 0] - ct[:, 0]
                        rel_z = xt[:, 2] - ct[:, 2]
                        norm = (rel_x * rel_x + rel_z * rel_z).clamp_min(0.0).sqrt()
                        eps = self.tet_feps_v
                        f_lim = self.tet_fric_v * load
                        in_stick = (eps > 0.0) & (norm < eps)
                        in_slip = (~in_stick) & (norm > 0.0)
                        s_f = torch.where(
                            in_stick, f_lim / eps.clamp_min(1e-12),
                            torch.where(in_slip, f_lim / norm.clamp_min(1e-12), torch.zeros_like(norm)),
                        )
                        g_t[:, 0].add_(s_f * rel_x)
                        g_t[:, 2].add_(s_f * rel_z)
                if need_hess and h_t is not None:
                    h_t[:, 1].add_(2.0 * self.tet_gk_v * pen)
            if need_energy and ep_e is not None and e_t is not None:
                ep_e.index_add_(0, self.tet_ep_index, e_t)
            if need_grad and grad is not None and g_t is not None:
                grad[self.tet_src] = g_t
            if need_hess and hess6 is not None and h_t is not None:
                hess6[self.tet_src] = h_t

        # 3. Cloth
        if self.has_cloth:
            e_c, g_c, h_c = self.cloth_batch.eval(
                x[self.cloth_src], inert[self.cloth_src],
                need_energy=need_energy, need_grad=need_grad, need_hess=need_hess,
            )
            if need_energy and ep_e is not None and e_c is not None:
                ep_e.index_add_(0, self.cloth_ep_index, e_c)
            if need_grad and grad is not None and g_c is not None:
                grad[self.cloth_src] = g_c
            if need_hess and hess6 is not None and h_c is not None:
                hess6[self.cloth_src] = h_c

        # 4. Rod
        if self.has_rod:
            e_r, g_r, h_r = self.rod_batch.eval(
                x[self.rod_src], inert[self.rod_src],
                need_energy=need_energy, need_grad=need_grad, need_hess=need_hess,
            )
            if need_energy and ep_e is not None and e_r is not None:
                ep_e.index_add_(0, self.rod_ep_index, e_r)
            if need_grad and grad is not None and g_r is not None:
                grad[self.rod_src] = g_r
            if need_hess and hess6 is not None and h_r is not None:
                hess6[self.rod_src] = h_r

        # 5. Cross-domain Body -> Vertex ball joints
        if self.has_bv:
            q_sel = x[self.bv_bnodes]  # (C, 4, 3)
            p_a = (self.bv_wa.unsqueeze(-1) * q_sel).sum(dim=1)
            diff = p_a - x[self.bv_vidx]
            if need_energy and ep_e is not None:
                ep_e.index_add_(0, self.bv_ep, 0.5 * self.bv_stiff * diff.square().sum(dim=-1))
            if need_grad and grad is not None:
                f = self.bv_stiff.unsqueeze(-1) * diff
                g_body = (self.bv_wa.unsqueeze(-1) * f.unsqueeze(1)).reshape(-1, 3)
                grad.index_add_(0, self.bv_bnodes_flat, g_body)
                grad.index_add_(0, self.bv_vidx, -f)
            if need_hess and hess6 is not None:
                hess6[:, :3].index_add_(0, self.bv_bnodes_flat, self.bv_h_body)
                hess6[:, :3].index_add_(0, self.bv_vidx, self.bv_h_v)

        # 6. Cross-domain Vertex <-> Vertex springs (zero rest length)
        if self.has_sp0:
            diff = x[self.sp0_a] - x[self.sp0_b]
            if need_energy and ep_e is not None:
                ep_e.index_add_(0, self.sp0_ep, 0.5 * self.sp0_k * diff.square().sum(dim=-1))
            if need_grad and grad is not None:
                f = self.sp0_k.unsqueeze(-1) * diff
                grad.index_add_(0, self.sp0_a, f)
                grad.index_add_(0, self.sp0_b, -f)
            if need_hess and hess6 is not None:
                hess6[:, :3].index_add_(0, self.sp0_a, self.sp0_k3)
                hess6[:, :3].index_add_(0, self.sp0_b, self.sp0_k3)

        # 7. Cross-domain Vertex <-> Vertex springs (nonzero rest length)
        if self.has_sp1:
            diff = x[self.sp1_a] - x[self.sp1_b]
            dist = diff.norm(dim=-1).clamp_min(1e-8)
            stretch = dist - self.sp1_r
            n_hat = diff / dist.unsqueeze(-1)
            if need_energy and ep_e is not None:
                ep_e.index_add_(0, self.sp1_ep, 0.5 * self.sp1_k * stretch.square())
            if need_grad and grad is not None:
                f = (self.sp1_k * stretch).unsqueeze(-1) * n_hat
                grad.index_add_(0, self.sp1_a, f)
                grad.index_add_(0, self.sp1_b, -f)
            if need_hess and hess6 is not None:
                geo = self.sp1_k * (stretch / dist).clamp_min(0.0)
                k_n = (self.sp1_k - geo).clamp_min(0.0)
                nx, ny, nz = n_hat[:, 0], n_hat[:, 1], n_hat[:, 2]
                h6_sp = torch.stack(
                    (
                        geo + k_n * nx * nx,
                        geo + k_n * ny * ny,
                        geo + k_n * nz * nz,
                        k_n * nx * ny,
                        k_n * nx * nz,
                        k_n * ny * nz,
                    ),
                    dim=-1,
                )
                hess6.index_add_(0, self.sp1_a, h6_sp)
                hess6.index_add_(0, self.sp1_b, h6_sp)

        if need_hess and hess6 is not None:
            trace = hess6[:, 0] + hess6[:, 1] + hess6[:, 2]
            shift = (trace * 1e-6).clamp_min(1e-6)
            hess6[:, :3].add_(shift[:, None])

        return ep_e, grad, hess6
