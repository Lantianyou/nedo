"""Assembled ABDSystem, graph builder, diagnostics, and float64 Newton-PCG reference solver."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from .energies import (
    abd_mass_matrix,
    gravity_energy_grad,
    ground_contact_energy_grad_hess,
    ground_contact_hvp,
    inertia_energy_grad_hess,
    inertia_hvp,
    ortho_energy_grad_hess,
    ortho_hvp,
)
from .joints import DistanceJoint, RevoluteJoint, _cache_q, _direction_weights, _JointBase, _pair_quadratic
from .math import (
    ABDTerms,
    _convert,
    _eye3,
    _float_like,
    _fparam,
    _lengths,
    _long_ids,
    _node_index,
    affine_matrices,
    body_nodes,
    box_corner_samples,
    node_weights,
    solve_sym3x3_blocks,
    spd_project_sym3x3,
)
from .servo import (
    JointLimit,
    JointPDServo,
    _revolute_scalar_grad_hess,
    c2_unilateral_limit_potential,
    implicit_pd_servo_potential,
)
from .surface_ipc import ABDSurfaceMesh

# ----------------------------------------------------------------------------------------------
# Graph builder and diagnostics
# ----------------------------------------------------------------------------------------------


def abd_graph_edges(num_bodies: int, joints: Sequence[_JointBase] = (), *, device=None) -> torch.Tensor:
    """Undirected edges ``(2, E)`` of the ABD coupling graph.

    * a ``K_4`` clique inside every body (6 edges);
    * for every body-body joint, all ``4 x 4`` node pairs between the two bodies.

    Duplicates are removed and every edge is stored once with ``i < j``.
    """
    b = int(num_bodies)
    dev = device if device is not None else torch.device("cpu")
    body_ids = torch.arange(b, device=dev)
    ii = torch.tensor([0, 0, 0, 1, 1, 2], device=dev)
    jj = torch.tensor([1, 2, 3, 2, 3, 3], device=dev)
    intra = torch.stack(
        (body_ids.reshape(-1, 1) * 4 + ii.reshape(1, 6), body_ids.reshape(-1, 1) * 4 + jj.reshape(1, 6)),
        dim=-1,
    ).reshape(-1, 2)

    cross = []
    for joint in joints:
        body_b = getattr(joint, "body_b", None)
        if body_b is None or body_b.numel() == 0:
            continue
        body_a = joint.body_a.to(device=dev)
        body_b = body_b.to(device=dev)
        nodes = torch.arange(4, device=dev)
        src = (body_a.reshape(-1, 1, 1) * 4 + nodes.reshape(1, 4, 1)).expand(-1, 4, 4)
        dst = (body_b.reshape(-1, 1, 1) * 4 + nodes.reshape(1, 1, 4)).expand(-1, 4, 4)
        pair = torch.stack((src.reshape(-1), dst.reshape(-1)), dim=-1)
        pair = pair[pair[:, 0] != pair[:, 1]]
        if pair.numel() > 0:
            cross.append(torch.stack((pair.min(dim=-1).values, pair.max(dim=-1).values), dim=-1))

    edges = torch.cat([intra] + cross, dim=0) if cross else intra
    edges = torch.unique(edges, dim=0)
    return edges.transpose(0, 1).contiguous()


def abd_metrics(
    q: torch.Tensor, lengths, joints: Sequence[_JointBase] = (), *, x_vertices: torch.Tensor | None = None
) -> dict[str, float]:
    """Rigidity and joint diagnostics in SI units (drifts reported in millimetres)."""
    len_v = _lengths(lengths, q)
    a_mat = affine_matrices(q, len_v)
    s_mat = a_mat.transpose(1, 2) @ a_mat - _eye3(q)
    ortho_err = s_mat.reshape(s_mat.shape[0], -1).norm(dim=1)
    det = torch.linalg.det(a_mat)

    drifts = []
    for joint in joints:
        d = joint.drift(q, len_v, x_vertices=x_vertices)
        if d is not None and d.numel() > 0:
            drifts.append(d.reshape(-1))
    if drifts:
        all_d = torch.cat(drifts)
        drift_max_mm = float(all_d.max()) * 1000.0
        drift_rms_mm = float(all_d.square().mean().sqrt()) * 1000.0
    else:
        drift_max_mm = 0.0
        drift_rms_mm = 0.0

    return {
        "ortho_err_max": float(ortho_err.max()),
        "ortho_err_rms": float(ortho_err.square().mean().sqrt()),
        "det_min": float(det.min()),
        "joint_drift_max_mm": drift_max_mm,
        "joint_drift_rms_mm": drift_rms_mm,
    }


# ----------------------------------------------------------------------------------------------
# Assembled system and exact float64 Newton-PCG reference solver
# ----------------------------------------------------------------------------------------------


class ABDSystem:
    """Assembled ABD incremental potential: ortho + inertia + gravity + joints + ground contact."""

    def __init__(
        self,
        lengths,
        masses,
        extents,
        *,
        kappa=1.0,
        volumes=None,
        dt: float = 1.0 / 60.0,
        gravity=9.81,
        joints: Sequence[_JointBase] = (),
        contact_body_ids=None,
        contact_local=None,
        ground_y: float = 0.0,
        ground_k: float = 0.0,
        ground_radius: float = 0.0,
        lumped_mass: bool = False,
        pinned: torch.Tensor | None = None,
        surface_mesh: ABDSurfaceMesh | None = None,
        dtype: torch.dtype = torch.float64,
        device=None,
    ):
        ref = torch.zeros((), dtype=dtype, device=device)
        self.lengths = _float_like(lengths, ref).reshape(-1)
        self.num_bodies = int(self.lengths.numel())
        if self.num_bodies > 0 and bool((self.lengths <= 0).any()):
            raise ValueError("lengths must be strictly positive")
        self.masses = _fparam(masses, self.num_bodies, ref)
        self.extents = _float_like(extents, ref).reshape(self.num_bodies, 3)
        self.volumes = (
            _fparam(volumes, self.num_bodies, ref) if volumes is not None else self.extents.prod(dim=-1)
        )
        self.kappa = _fparam(kappa, self.num_bodies, ref)
        self.dt = float(dt)
        self.gravity = gravity
        self.joints = tuple(joints)
        self.lumped_mass = bool(lumped_mass)
        self.mass_matrix = abd_mass_matrix(
            self.masses, self.extents, self.lengths, lumped=self.lumped_mass, dtype=dtype, device=device
        )
        if contact_body_ids is None:
            if ground_k > 0.0:
                contact_body_ids, contact_local = box_corner_samples(self.extents)
            else:
                contact_body_ids = torch.zeros(0, dtype=torch.long, device=self.extents.device)
                contact_local = self.extents.new_zeros((0, 3))
        self.contact_body_ids = _long_ids(contact_body_ids, ref)
        self.contact_local = _float_like(contact_local, ref).reshape(-1, 3)
        self.ground_y = float(ground_y)
        self.ground_k = float(ground_k)
        self.ground_radius = float(ground_radius)
        if pinned is None:
            pinned = torch.zeros(self.num_bodies * 4, dtype=torch.bool, device=self.extents.device)
        self.pinned = pinned.reshape(-1).to(dtype=torch.bool, device=self.extents.device)
        if self.pinned.numel() != self.num_bodies * 4:
            raise ValueError(f"pinned must have length {self.num_bodies * 4}, got {self.pinned.numel()}")
        self.surface_mesh: ABDSurfaceMesh | None = (
            None if surface_mesh is None else surface_mesh.to(dtype=dtype, device=self.extents.device)
        )
        self._batched_joints_key: tuple[torch.dtype, torch.device] | None = None
        self._batched_joints: dict | None = None
        self._warp_ws_key: tuple[torch.device, int] | None = None
        self._warp_ws: Any | None = None
        self.use_warp: bool = True

    # -- properties ----------------------------------------------------------------------------
    @property
    def num_nodes(self) -> int:
        return self.num_bodies * 4

    def to(self, dtype: torch.dtype, device=None) -> ABDSystem:
        out = _convert(self, dtype, device)
        out._batched_joints_key = None
        out._batched_joints = None
        out._warp_ws_key = None
        out._warp_ws = None
        out.use_warp = self.use_warp
        if out.surface_mesh is not None:
            out.surface_mesh = out.surface_mesh.to(dtype=dtype, device=device)
        return out

    def _get_warp_workspace(self, q: torch.Tensor) -> tuple[Any, dict] | tuple[None, None]:
        """Lazily build persistent GPU Warp workspace for body + batched revolute/limit/servo potentials."""
        if (not self.use_warp) or q.device.type != "cuda":
            return None, None
        len_v = _float_like(self.lengths, q)
        pack = self._get_batched_joints(q, len_v) if self.joints else {"rev": None, "lim": None, "srv": None, "other": ()}
        key = (q.device, len(self.joints))
        if self._warp_ws is not None and self._warp_ws_key == key:
            return self._warp_ws, pack
        from .abd_kernels import ABDWarpWorkspace

        # Build workspace with FP64 packed geometry (independent of q.dtype)
        q64_dummy = q.detach().to(dtype=torch.float64)
        len64 = _float_like(self.lengths, q64_dummy)
        pack64 = self._get_batched_joints(q64_dummy, len64) if self.joints else {"rev": None, "lim": None, "srv": None, "other": ()}
        ws = ABDWarpWorkspace(self, pack64, q.device)
        self._warp_ws = ws
        self._warp_ws_key = key
        return ws, pack64

    def _get_batched_joints(self, q: torch.Tensor, len_v: torch.Tensor) -> dict:
        """Lazily pack homogeneous body-body RevoluteJoint / JointLimit / JointPDServo into batched tensors."""
        key = (q.dtype, q.device)
        if self._batched_joints is not None and self._batched_joints_key == key:
            return self._batched_joints

        dt, dev = q.dtype, q.device
        rev_objs: list[RevoluteJoint] = []
        lim_objs: list[JointLimit] = []
        srv_objs: list[JointPDServo] = []
        other: list[_JointBase] = []

        srv_dt_ref: float | None = None
        for j in self.joints:
            if isinstance(j, RevoluteJoint) and j.mode_b == "body" and len(j) > 0:
                rev_objs.append(j)
            elif (
                isinstance(j, JointLimit)
                and j.joint_type == "revolute"
                and j.mode_b == "body"
                and j.barrier == "cubic"
                and len(j) > 0
            ):
                lim_objs.append(j)
            elif (
                isinstance(j, JointPDServo)
                and j.joint_type == "revolute"
                and j.mode_b == "body"
                and len(j) > 0
            ):
                if srv_dt_ref is None:
                    srv_dt_ref = float(j.dt)
                if float(j.dt) == srv_dt_ref:
                    srv_objs.append(j)
                else:
                    other.append(j)
            else:
                other.append(j)

        pack: dict = {"rev": None, "lim": None, "srv": None, "other": tuple(other)}

        # 1. Stacked body-body RevoluteJoints (both ball anchor & axis alignment in 1 batched quadratic!)
        if len(rev_objs) >= 1:
            ba_parts, bb_parts, k_parts, wa_parts, wb_parts = [], [], [], [], []
            for rj in rev_objs:
                ba = rj.body_a.to(device=dev)
                assert rj.body_b is not None
                bb = rj.body_b.to(device=dev)
                # Ball anchor row
                wa_b = node_weights(rj.local_a.to(dtype=dt, device=dev), len_v[ba])
                assert rj.local_b is not None
                wb_b = node_weights(rj.local_b.to(dtype=dt, device=dev), len_v[bb])
                ba_parts.append(ba)
                bb_parts.append(bb)
                k_parts.append(rj.stiffness.to(dtype=dt, device=dev))
                wa_parts.append(wa_b)
                wb_parts.append(wb_b)
                # Axis alignment row
                wa_ax = _direction_weights(rj.axis_a.to(dtype=dt, device=dev), len_v[ba])
                assert rj.axis_b is not None
                wb_ax = _direction_weights(rj.axis_b.to(dtype=dt, device=dev), len_v[bb])
                ba_parts.append(ba)
                bb_parts.append(bb)
                k_parts.append(rj.stiffness_axis.to(dtype=dt, device=dev))
                wa_parts.append(wa_ax)
                wb_parts.append(wb_ax)
            ba_all = torch.cat(ba_parts, dim=0)
            bb_all = torch.cat(bb_parts, dim=0)
            pack["rev"] = (
                ba_all,
                bb_all,
                _node_index(ba_all, q),
                _node_index(bb_all, q),
                torch.cat(k_parts, dim=0),
                torch.cat(wa_parts, dim=0),
                torch.cat(wb_parts, dim=0),
            )
        else:
            pack["other"] = tuple(rev_objs) + pack["other"]

        # 2. Batched body-body revolute cubic JointLimits (100% static geometry & weights!)
        if len(lim_objs) >= 1:
            ba_l = torch.cat([j.body_a.to(device=dev) for j in lim_objs], dim=0)
            bb_l = torch.cat([j.body_b.to(device=dev) for j in lim_objs if j.body_b is not None], dim=0)
            fa_l = torch.cat([j.frame_a.to(dtype=dt, device=dev) for j in lim_objs], dim=0)
            fb_l = torch.cat([j.frame_b.to(dtype=dt, device=dev) for j in lim_objs if j.frame_b is not None], dim=0)
            lo_l = torch.cat([j.lower.to(dtype=dt, device=dev) for j in lim_objs], dim=0)
            hi_l = torch.cat([j.upper.to(dtype=dt, device=dev) for j in lim_objs], dim=0)
            k_l = torch.cat([j.stiffness.to(dtype=dt, device=dev) for j in lim_objs], dim=0)
            m_l = torch.cat(
                [
                    torch.zeros(len(j), dtype=dt, device=dev)
                    if j.margin is None
                    else j.margin.to(dtype=dt, device=dev)
                    for j in lim_objs
                ],
                dim=0,
            )
            both_f = torch.isfinite(lo_l) & torch.isfinite(hi_l)
            span_l = torch.where(both_f, (hi_l - lo_l).clamp_min(1e-6), torch.ones_like(lo_l))
            t_parts = []
            for j in lim_objs:
                if j.transition is not None:
                    t_parts.append(j.transition.to(dtype=dt, device=dev).clamp_min(1e-9))
                else:
                    lj = j.lower.to(dtype=dt, device=dev)
                    hj = j.upper.to(dtype=dt, device=dev)
                    bfj = torch.isfinite(lj) & torch.isfinite(hj)
                    spj = torch.where(bfj, (hj - lj).clamp_min(1e-6), torch.ones_like(lj))
                    t_parts.append(torch.where(bfj, (0.05 * spj).clamp(min=1e-6, max=1e-3), torch.full_like(lj, 1e-3)))
            tr_l = torch.cat(t_parts, dim=0)
            del span_l
            off_l = torch.where(both_f, 0.5 * (lo_l + hi_l), torch.zeros_like(lo_l))
            cos_o = torch.cos(off_l).unsqueeze(-1)
            sin_o = torch.sin(off_l).unsqueeze(-1)
            w_a_l = _direction_weights(fa_l[:, :, 1], len_v[ba_l])
            u_b0 = fb_l[:, :, 1]
            v_b0 = fb_l[:, :, 2]
            u_b = cos_o * u_b0 + sin_o * v_b0
            v_b = -sin_o * u_b0 + cos_o * v_b0
            len_b_l = len_v[bb_l]
            w_bu_l = _direction_weights(u_b, len_b_l)
            w_bv_l = _direction_weights(v_b, len_b_l)
            pack["lim"] = (
                tuple(lim_objs), ba_l, bb_l, w_a_l, w_bu_l, w_bv_l, off_l, lo_l, hi_l, k_l, m_l, tr_l
            )
        else:
            pack["other"] = tuple(lim_objs) + pack["other"]

        # 3. Batched body-body revolute JointPDServos (static geometry, live target/prev sync!)
        if len(srv_objs) >= 1 and srv_dt_ref is not None:
            ba_s = torch.cat([j.body_a.to(device=dev) for j in srv_objs], dim=0)
            bb_s = torch.cat([j.body_b.to(device=dev) for j in srv_objs if j.body_b is not None], dim=0)
            fa_s = torch.cat([j.frame_a.to(dtype=dt, device=dev) for j in srv_objs], dim=0)
            fb_s = torch.cat([j.frame_b.to(dtype=dt, device=dev) for j in srv_objs if j.frame_b is not None], dim=0)
            kp_s = torch.cat([j.kp.to(dtype=dt, device=dev) for j in srv_objs], dim=0)
            kd_s = torch.cat([j.kd.to(dtype=dt, device=dev) for j in srv_objs], dim=0)
            has_tmax = any(j.tau_max is not None for j in srv_objs)
            tmax_s = (
                torch.cat(
                    [
                        torch.full((len(j),), float("inf"), dtype=dt, device=dev)
                        if j.tau_max is None
                        else j.tau_max.to(dtype=dt, device=dev)
                        for j in srv_objs
                    ],
                    dim=0,
                )
                if has_tmax
                else None
            )
            w_a_s = _direction_weights(fa_s[:, :, 1], len_v[ba_s])
            pack["srv"] = {
                "objs": tuple(srv_objs),
                "body_a": ba_s,
                "body_b": bb_s,
                "w_a": w_a_s,
                "u_b0": fb_s[:, :, 1].contiguous(),
                "v_b0": fb_s[:, :, 2].contiguous(),
                "len_b": len_v[bb_s].contiguous(),
                "kp": kp_s,
                "kd": kd_s,
                "dt": srv_dt_ref,
                "tau_max": tmax_s,
                "live_key": None,
                "live_vals": None,
            }
        else:
            pack["other"] = tuple(srv_objs) + pack["other"]

        self._batched_joints_key = key
        self._batched_joints = pack
        return pack

    def attach_surface_mesh(self, surface_mesh: ABDSurfaceMesh | None) -> None:
        """Attach (or clear) an embedded triangle surface mesh on this ABD system."""
        self.surface_mesh = (
            None
            if surface_mesh is None
            else surface_mesh.to(dtype=self.extents.dtype, device=self.extents.device)
        )

    def embed_surface(self, q: torch.Tensor) -> torch.Tensor:
        """Map ABD 4-node state ``q (B*4, 3)`` to embedded surface vertices ``(V_s, 3)``."""
        if self.surface_mesh is None:
            raise ValueError("ABDSystem has no attached surface_mesh; call attach_surface_mesh() first")
        return self.surface_mesh.embed(q, self.lengths)

    def rest_positions(self, centers: torch.Tensor) -> torch.Tensor:
        """Rest node layout ``q[b,k] = p_b + L_b e_k`` for COM positions ``centers`` ``(B, 3)``."""
        centers = _float_like(centers, self.extents).reshape(self.num_bodies, 3)
        eye = torch.eye(3, dtype=centers.dtype, device=centers.device)
        scale = self.lengths.reshape(-1, 1, 1).to(centers.dtype)
        nodes = torch.cat((centers.unsqueeze(1), centers.unsqueeze(1) + scale * eye.unsqueeze(0)), dim=1)
        return nodes.reshape(self.num_bodies * 4, 3)

    # -- evaluation ----------------------------------------------------------------------------
    def energy_grad_hess(
        self,
        q: torch.Tensor,
        inertial: torch.Tensor,
        *,
        x_vertices: torch.Tensor | None = None,
        need_grad: bool = True,
        need_hess: bool = True,
        spd_eps: float | None = None,
    ) -> ABDTerms:
        b = self.num_bodies
        want_gh = need_grad or need_hess

        # Fused zero-host-sync GPU Warp fast-path (replaces ~400 tiny PyTorch ops with 4-5 Warp launches!)
        if (
            self.use_warp
            and q.is_cuda
            and (not q.requires_grad)
            and (not inertial.requires_grad)
            and x_vertices is None
            and (not (self.ground_k > 0.0 and self.contact_body_ids.numel() > 0))
        ):
            ws, pack_w = self._get_warp_workspace(q)
            if ws is not None and pack_w is not None and (not pack_w["other"]):
                srv_p = pack_w["srv"]
                if srv_p is None or ws.sync_live_servos(srv_p):
                    if pack_w["lim"] is not None:
                        for lj in pack_w["lim"][0]:
                            _cache_q(lj, q)
                    if srv_p is not None:
                        for sj in srv_p["objs"]:
                            _cache_q(sj, q)
                    e_w, g_w, h_w = ws.eval_all(
                        q,
                        inertial,
                        need_grad=need_grad,
                        need_hess=need_hess,
                        spd_eps=spd_eps,
                        emit_h24=need_hess,
                    )
                    return ABDTerms(e_w, g_w, h_w, None)

        len_v = _float_like(self.lengths, q)

        if want_gh:
            terms = ortho_energy_grad_hess(
                q, len_v, _float_like(self.kappa, q), _float_like(self.volumes, q),
                need_hess=need_hess, spd_eps=None, _validate=False,
            )
            energy, grad, hess6 = terms.energy, terms.grad, terms.hess6

            inert = inertia_energy_grad_hess(
                q, inertial, _float_like(self.mass_matrix, q), self.dt, need_hess=need_hess, spd_eps=None,
            )
            grav = gravity_energy_grad(q, _float_like(self.masses, q), self.gravity)
            energy = energy + inert.energy + grav.energy
            grad.add_(inert.grad)
            grad.add_(grav.grad)
            if need_hess:
                assert hess6 is not None and inert.hess6 is not None
                hess6.add_(inert.hess6)
        else:
            # Pure energy-only fast-path (Armijo line search: zero gradient/Hessian scatter!)
            nodes = body_nodes(q)
            a_mat = affine_matrices(q, len_v)
            s_mat = a_mat.transpose(1, 2) @ a_mat - _eye3(q)
            c_ortho = _float_like(self.kappa, q) * _float_like(self.volumes, q)
            energy = 0.5 * (c_ortho * (s_mat * s_mat).sum(dim=(-2, -1))).sum()
            m_mat = _float_like(self.mass_matrix, q).reshape(b, 4, 4)
            d_in = nodes - body_nodes(inertial)
            md_in = torch.einsum("bij,bjc->bic", m_mat, d_in)
            energy = energy + (0.5 / (self.dt * self.dt)) * (d_in * md_in).sum()
            masses_q = _fparam(self.masses, b, q)
            if isinstance(self.gravity, (int, float)):
                energy = energy + (masses_q * float(self.gravity) * nodes[:, 0, 1]).sum()
            else:
                g_vec = _float_like(self.gravity, q).reshape(-1)
                if g_vec.numel() == 1:
                    energy = energy + (masses_q * g_vec.reshape(()) * nodes[:, 0, 1]).sum()
                else:
                    energy = energy - (masses_q * (nodes[:, 0] * g_vec).sum(dim=-1)).sum()
            grad = q.new_zeros((0, 3))
            hess6 = None

        grad_vertices = None
        if self.joints:
            pack = self._get_batched_joints(q, len_v)
            nodes = body_nodes(q)

            # 1. Batched RevoluteJoints (ball + axis in 1 vectorized pass)
            rev_p = pack["rev"]
            if rev_p is not None:
                ba_r, bb_r, idx_ar, idx_br, k_r, wa_r, wb_r = rev_p
                if want_gh:
                    res_r = _pair_quadratic(
                        q, b, k_r, ba_r, wa_r, body_b=bb_r, weights_b=wb_r,
                        need_hess=need_hess, idx_a=idx_ar, idx_b=idx_br,
                        grad_out=grad, hess_out=hess6,
                    )
                    energy = energy + res_r.energy
                else:
                    ya = (wa_r.unsqueeze(-1) * nodes[ba_r]).sum(dim=1)
                    yb = (wb_r.unsqueeze(-1) * nodes[bb_r]).sum(dim=1)
                    energy = energy + 0.5 * (k_r * (ya - yb).square().sum(dim=-1)).sum()

            # 2. Batched Revolute cubic JointLimits (100% static w_a/w_bu/w_bv!)
            lim_p = pack["lim"]
            if lim_p is not None:
                lobjs, ba_l, bb_l, wa_l, wbu_l, wbv_l, off_l, lo_l, hi_l, k_l, m_l, tr_l = lim_p
                for lj in lobjs:
                    _cache_q(lj, q)
                d_a = (wa_l.unsqueeze(-1) * nodes[ba_l]).sum(dim=1)
                nb_l = nodes[bb_l]
                d_bu = (wbu_l.unsqueeze(-1) * nb_l).sum(dim=1)
                d_bv = (wbv_l.unsqueeze(-1) * nb_l).sum(dim=1)
                c_l = (d_a * d_bu).sum(dim=-1)
                s_l = (d_a * d_bv).sum(dim=-1)
                theta_l = off_l + torch.atan2(s_l, c_l)
                e_l, d1_l, d2_l = c2_unilateral_limit_potential(
                    theta_l, lo_l, hi_l, k_l, barrier="cubic", margin=m_l, transition=tr_l,
                )
                energy = energy + e_l.sum()
                if want_gh:
                    r2 = (c_l * c_l + s_l * s_l).clamp_min(1e-24)
                    inv_r2 = 1.0 / r2
                    inv_r4 = inv_r2 * inv_r2
                    th_c = -s_l * inv_r2
                    th_s = c_l * inv_r2
                    th_cc = 2.0 * c_l * s_l * inv_r4
                    th_ss = -th_cc
                    th_cs = (s_l * s_l - c_l * c_l) * inv_r4
                    _revolute_scalar_grad_hess(
                        d1_l, d2_l, b, ba_l, bb_l, wa_l, wbu_l, wbv_l,
                        d_a, d_bu, d_bv, th_c, th_s, th_cc, th_ss, th_cs,
                        need_hess=need_hess, grad_out=grad, hess_out=hess6,
                    )

            # 3. Batched Revolute JointPDServos (live target/prev cache across K iters & line search!)
            srv_p = pack["srv"]
            if srv_p is not None:
                s_objs = srv_p["objs"]
                for sj in s_objs:
                    _cache_q(sj, q)
                has_prev = any(s.prev_coord is not None for s in s_objs)
                all_prev = all(s.prev_coord is not None for s in s_objs)
                if has_prev and not all_prev:
                    for sj in s_objs:
                        jt = sj.energy_grad_hess(
                            q, len_v, b, x_vertices=x_vertices, need_hess=need_hess, spd_eps=None,
                            _validate=False, grad_out=(grad if want_gh else None), hess_out=hess6,
                        )
                        energy = energy + jt.energy
                else:
                    capturing_s = q.is_cuda and torch.cuda.is_current_stream_capturing()
                    # Build cheap version key so target/prev/w_bu/w_bv are computed ONCE per frame!
                    live_key = tuple(
                        (
                            s.target.data_ptr(), s.target._version,
                            s.target_vel.data_ptr(), s.target_vel._version,
                            0 if s.prev_coord is None else s.prev_coord.data_ptr(),
                            0 if s.prev_coord is None else s.prev_coord._version,
                        )
                        for s in s_objs
                    )
                    if (not capturing_s) and srv_p["live_key"] == live_key and srv_p["live_vals"] is not None:
                        tgt_s, tvel_s, prev_s, off_s, w_bu_s, w_bv_s = srv_p["live_vals"]
                    else:
                        dt_q, dev_q = q.dtype, q.device
                        tgt_s = torch.cat([s.target.to(dtype=dt_q, device=dev_q) for s in s_objs], dim=0)
                        tvel_s = torch.cat([s.target_vel.to(dtype=dt_q, device=dev_q) for s in s_objs], dim=0)
                        if all_prev:
                            prev_raw = torch.cat(
                                [s.prev_coord.to(dtype=dt_q, device=dev_q) for s in s_objs if s.prev_coord is not None],
                                dim=0,
                            )
                            diff_p = torch.atan2(torch.sin(prev_raw - tgt_s), torch.cos(prev_raw - tgt_s))
                            prev_s = tgt_s + diff_p
                            kp_s = srv_p["kp"]
                            kd_eff = srv_p["kd"] / srv_p["dt"]
                            k_eff = kp_s + kd_eff
                            q_eff = (kp_s * tgt_s + kd_eff * (prev_s + srv_p["dt"] * tvel_s)) / k_eff.clamp_min(1e-30)
                            off_s = torch.where(k_eff > 0.0, q_eff, tgt_s)
                        else:
                            prev_s = None
                            off_s = tgt_s
                        cos_os = torch.cos(off_s).unsqueeze(-1)
                        sin_os = torch.sin(off_s).unsqueeze(-1)
                        u_b0s, v_b0s = srv_p["u_b0"], srv_p["v_b0"]
                        u_bs = cos_os * u_b0s + sin_os * v_b0s
                        v_bs = -sin_os * u_b0s + cos_os * v_b0s
                        w_bu_s = _direction_weights(u_bs, srv_p["len_b"])
                        w_bv_s = _direction_weights(v_bs, srv_p["len_b"])
                        if not capturing_s:
                            srv_p["live_refs"] = tuple((s.target, s.target_vel, s.prev_coord) for s in s_objs)
                            srv_p["live_key"] = live_key
                            srv_p["live_vals"] = (tgt_s, tvel_s, prev_s, off_s, w_bu_s, w_bv_s)

                    ba_s, bb_s, wa_s = srv_p["body_a"], srv_p["body_b"], srv_p["w_a"]
                    d_as = (wa_s.unsqueeze(-1) * nodes[ba_s]).sum(dim=1)
                    nb_s = nodes[bb_s]
                    d_bus = (w_bu_s.unsqueeze(-1) * nb_s).sum(dim=1)
                    d_bvs = (w_bv_s.unsqueeze(-1) * nb_s).sum(dim=1)
                    c_s = (d_as * d_bus).sum(dim=-1)
                    s_s = (d_as * d_bvs).sum(dim=-1)
                    theta_s = off_s + torch.atan2(s_s, c_s)
                    e_s, d1_s, d2_s, _ = implicit_pd_servo_potential(
                        theta_s, tgt_s, srv_p["kp"], kd=srv_p["kd"],
                        prev_val=prev_s, target_vel=tvel_s, dt=srv_p["dt"], tau_max=srv_p["tau_max"],
                    )
                    energy = energy + e_s.sum()
                    if want_gh:
                        r2 = (c_s * c_s + s_s * s_s).clamp_min(1e-24)
                        inv_r2 = 1.0 / r2
                        inv_r4 = inv_r2 * inv_r2
                        th_c = -s_s * inv_r2
                        th_s = c_s * inv_r2
                        th_cc = 2.0 * c_s * s_s * inv_r4
                        th_ss = -th_cc
                        th_cs = (s_s * s_s - c_s * c_s) * inv_r4
                        _revolute_scalar_grad_hess(
                            d1_s, d2_s, b, ba_s, bb_s, wa_s, w_bu_s, w_bv_s,
                            d_as, d_bus, d_bvs, th_c, th_s, th_cc, th_ss, th_cs,
                            need_hess=need_hess, grad_out=grad, hess_out=hess6,
                        )

            # 4. Remaining non-batched joints (world/prismatic/ball/distance/log-limit)
            for joint in pack["other"]:
                jt = joint.energy_grad_hess(
                    q, len_v, b, x_vertices=x_vertices, need_hess=need_hess, spd_eps=None,
                    _validate=False, grad_out=(grad if want_gh else None), hess_out=hess6,
                )
                energy = energy + jt.energy
                if want_gh and jt.grad_vertices is not None:
                    grad_vertices = jt.grad_vertices if grad_vertices is None else grad_vertices + jt.grad_vertices

        if self.ground_k > 0.0 and self.contact_body_ids.numel() > 0:
            ct = ground_contact_energy_grad_hess(
                q,
                self.contact_body_ids,
                _float_like(self.contact_local, q),
                len_v,
                b,
                ground_y=self.ground_y,
                ground_k=self.ground_k,
                ground_radius=self.ground_radius,
                need_hess=need_hess,
                spd_eps=None,
                _validate=False,
            )
            energy = energy + ct.energy
            if want_gh:
                grad.add_(ct.grad)
                if need_hess:
                    assert hess6 is not None and ct.hess6 is not None
                    hess6.add_(ct.hess6)

        if need_hess and spd_eps is not None:
            assert hess6 is not None
            hess6 = spd_project_sym3x3(hess6, spd_eps)
        return ABDTerms(energy, grad, hess6 if need_hess else None, grad_vertices)

    def energy_grad_hess_per_episode(
        self,
        q: torch.Tensor,
        inertial: torch.Tensor,
        body_episode: torch.Tensor,
        joint_rows: Sequence[torch.Tensor],
        num_episodes: int,
        *,
        x_vertices: torch.Tensor | None = None,
        need_energy: bool = True,
        need_hess: bool = True,
        spd_eps: float | None = None,
    ) -> ABDTerms:
        """Single-pass packed evaluation returning per-episode energy ``(E,)``, grad, and hess6."""
        b = self.num_bodies
        len_v = _float_like(self.lengths, q)
        terms = ortho_energy_grad_hess(
            q, len_v, _float_like(self.kappa, q), _float_like(self.volumes, q),
            need_hess=need_hess, spd_eps=None, _validate=False, per_body_energy=need_energy,
        )
        grad, hess6 = terms.grad, terms.hess6
        inert = inertia_energy_grad_hess(
            q, inertial, _float_like(self.mass_matrix, q), self.dt,
            need_hess=need_hess, spd_eps=None, per_body_energy=need_energy,
        )
        grav = gravity_energy_grad(q, _float_like(self.masses, q), self.gravity, per_body_energy=need_energy)
        grad.add_(inert.grad)
        grad.add_(grav.grad)
        if need_hess:
            assert hess6 is not None and inert.hess6 is not None
            hess6.add_(inert.hess6)

        body_e = (terms.energy + inert.energy + grav.energy) if need_energy else None
        ep_e = q.new_zeros(num_episodes) if need_energy else q.new_zeros(())

        grad_vertices = None
        for joint, rows in zip(self.joints, joint_rows):
            jt = joint.energy_grad_hess(
                q, len_v, b, x_vertices=x_vertices, need_hess=need_hess, spd_eps=None,
                _validate=False, grad_out=grad, hess_out=hess6, per_row_energy=need_energy,
            )
            if need_energy:
                ep_e.index_add_(0, rows, jt.energy)
            if jt.grad_vertices is not None:
                grad_vertices = jt.grad_vertices if grad_vertices is None else grad_vertices + jt.grad_vertices

        if self.ground_k > 0.0 and self.contact_body_ids.numel() > 0:
            ct = ground_contact_energy_grad_hess(
                q,
                self.contact_body_ids,
                _float_like(self.contact_local, q),
                len_v,
                b,
                ground_y=self.ground_y,
                ground_k=self.ground_k,
                ground_radius=self.ground_radius,
                need_hess=need_hess,
                spd_eps=None,
                _validate=False,
                per_body_energy=need_energy,
            )
            if need_energy and body_e is not None:
                body_e = body_e + ct.energy
            grad.add_(ct.grad)
            if need_hess:
                assert hess6 is not None and ct.hess6 is not None
                hess6.add_(ct.hess6)

        if need_energy and body_e is not None:
            ep_e.index_add_(0, body_episode, body_e)

        if need_hess and spd_eps is not None:
            assert hess6 is not None
            hess6 = spd_project_sym3x3(hess6, spd_eps)
        return ABDTerms(ep_e, grad, hess6 if need_hess else None, grad_vertices)

    def hvp(
        self,
        q: torch.Tensor,
        v: torch.Tensor,
        *,
        x_vertices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact Hessian-vector product of the assembled potential (all off-diagonal blocks)."""
        b = self.num_bodies
        len_v = self.lengths.to(dtype=q.dtype, device=q.device)
        out = ortho_hvp(q, v, len_v, self.kappa.to(q.dtype), self.volumes.to(q.dtype))
        out = out + inertia_hvp(v, self.mass_matrix.to(q.dtype), self.dt)
        for joint in self.joints:
            if isinstance(joint, DistanceJoint):
                out = out + joint.hvp(v, len_v, b, q=q, x_vertices=x_vertices)
            else:
                out = out + joint.hvp(v, len_v, b)
        if self.ground_k > 0.0 and self.contact_body_ids.numel() > 0:
            out = out + ground_contact_hvp(
                q,
                v,
                self.contact_body_ids,
                self.contact_local.to(q.dtype),
                len_v,
                b,
                ground_y=self.ground_y,
                ground_k=self.ground_k,
                ground_radius=self.ground_radius,
            )
        return out


@torch.no_grad()
def solve_abd_newton(
    system: ABDSystem,
    q0: torch.Tensor,
    inertial: torch.Tensor,
    *,
    x_vertices: torch.Tensor | None = None,
    pin_targets: torch.Tensor | None = None,
    max_newton: int = 80,
    max_cg: int = 250,
    tol_grms: float = 1e-10,
    spd_eps: float = 1e-9,
) -> tuple[torch.Tensor, dict]:
    """Exact float64 matrix-free Newton-PCG with analytical HVP and 3x3 block-Jacobi preconditioning.

    Reference ("ground truth") solver for the ABD incremental potential: Newton iterations with
    CG on the exact Hessian, an SPD-projected 3x3 block-diagonal preconditioner and an Armijo
    backtracking line search.  Returns the float64 solution and a diagnostics dict.
    """
    system = system.to(torch.float64)
    q = q0.detach().double().clone()
    inert = inertial.detach().double()
    xv = None if x_vertices is None else x_vertices.detach().double()
    pinned = system.pinned.to(device=q.device)
    free = ~pinned
    pin_t = None if pin_targets is None else pin_targets.detach().double()
    if pin_t is not None and bool(pinned.any()):
        q[pinned] = pin_t[pinned]

    def eval_f64(pos: torch.Tensor) -> ABDTerms:
        return system.energy_grad_hess(pos, inert, x_vertices=xv, need_hess=True, spd_eps=spd_eps)

    cur = eval_f64(q)
    g = cur.grad.masked_fill(pinned.unsqueeze(1), 0.0)
    h6 = cur.hess6
    e0 = float(cur.energy)
    g0_rms = float(g[free].square().mean().sqrt()) if bool(free.any()) else 0.0
    if g0_rms <= tol_grms:
        return q, {"e0": e0, "e_star": e0, "g0_rms": g0_rms, "g_star_rms": g0_rms, "newton_iters": 0}

    newton_iters = 0
    cg_iters = 0
    damp = 1e-7
    for it in range(max_newton):
        g_rms = float(g[free].square().mean().sqrt())
        if g_rms <= tol_grms:
            break
        newton_iters = it + 1

        d = torch.zeros_like(q)
        r = -g
        z = solve_sym3x3_blocks(h6, r, eps=1e-18, reg_rel=0.0).masked_fill(pinned.unsqueeze(1), 0.0)
        p = z.clone()
        rz = float((r * z).sum())
        r0_norm = float(r.norm())
        cg_tol = min(1e-2, max(1e-8, 0.1 * g_rms / max(g0_rms, 1e-12))) * r0_norm
        neg_curv = False

        for _ in range(max_cg):
            cg_iters += 1
            hp = system.hvp(q, p, x_vertices=xv).masked_fill(pinned.unsqueeze(1), 0.0)
            hp = hp + damp * (h6[:, :3] * p)
            php = float((p * hp).sum())
            if php <= 1e-24:
                neg_curv = True
                if float(d.norm()) == 0.0:
                    d = z
                break
            alpha = rz / php
            d = d + alpha * p
            r = r - alpha * hp
            if float(r.norm()) <= cg_tol:
                break
            z = solve_sym3x3_blocks(h6, r, eps=1e-18, reg_rel=0.0).masked_fill(pinned.unsqueeze(1), 0.0)
            rz_new = float((r * z).sum())
            beta = rz_new / max(rz, 1e-30)
            p = z + beta * p
            rz = rz_new

        slope = float((g * d).sum())
        if slope >= 0.0 or not torch.isfinite(d).all():
            d = -solve_sym3x3_blocks(h6, g, eps=1e-18, reg_rel=0.0).masked_fill(pinned.unsqueeze(1), 0.0)
            slope = float((g * d).sum())
            damp = min(damp * 10.0, 1.0)
        elif neg_curv:
            damp = min(damp * 5.0, 1.0)
        else:
            damp = max(damp * 0.5, 1e-9)

        step = 1.0
        accepted = False
        for _ in range(40):
            cand = q + step * d
            if pin_t is not None and bool(pinned.any()):
                cand[pinned] = pin_t[pinned]
            cand_terms = eval_f64(cand)
            e_new = cand_terms.energy
            e_cur_f = float(cur.energy)
            if torch.isfinite(e_new):
                e_new_f = float(e_new)
                cand_g = cand_terms.grad.masked_fill(pinned.unsqueeze(1), 0.0)
                armijo_ok = e_new_f <= e_cur_f + 1e-4 * step * slope
                if not armijo_ok and e_new_f <= e_cur_f + 1e-13 * max(1.0, abs(e_cur_f)):
                    cand_g_rms = float(cand_g[free].square().mean().sqrt()) if bool(free.any()) else 0.0
                    armijo_ok = cand_g_rms < 0.5 * g_rms
                if armijo_ok:
                    q = cand
                    cur = cand_terms
                    g = cand_g
                    h6 = cand_terms.hess6
                    accepted = True
                    break
            step *= 0.5
        if not accepted:
            damp = min(damp * 10.0, 10.0)
            if damp >= 10.0:
                break

    g_star_rms = float(g[free].square().mean().sqrt()) if bool(free.any()) else 0.0
    return q, {
        "e0": e0,
        "e_star": float(cur.energy),
        "g0_rms": g0_rms,
        "g_star_rms": g_star_rms,
        "newton_iters": newton_iters,
        "cg_iters": cg_iters,
    }
