"""Assembled ABDSystem, graph builder, diagnostics, and float64 Newton-PCG reference solver."""
from __future__ import annotations

from collections.abc import Sequence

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
from .joints import DistanceJoint, _JointBase
from .math import (
    ABDTerms,
    _convert,
    _eye3,
    _float_like,
    _fparam,
    _lengths,
    _long_ids,
    affine_matrices,
    box_corner_samples,
    solve_sym3x3_blocks,
    spd_project_sym3x3,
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

    # -- properties ----------------------------------------------------------------------------
    @property
    def num_nodes(self) -> int:
        return self.num_bodies * 4

    def to(self, dtype: torch.dtype, device=None) -> ABDSystem:
        out = _convert(self, dtype, device)
        if out.surface_mesh is not None:
            out.surface_mesh = out.surface_mesh.to(dtype=dtype, device=device)
        return out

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
        need_hess: bool = True,
        spd_eps: float | None = None,
    ) -> ABDTerms:
        b = self.num_bodies
        len_v = _float_like(self.lengths, q)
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

        grad_vertices = None
        for joint in self.joints:
            jt = joint.energy_grad_hess(
                q, len_v, b, x_vertices=x_vertices, need_hess=need_hess, spd_eps=None,
                _validate=False, grad_out=grad, hess_out=hess6,
            )
            energy = energy + jt.energy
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
            )
            energy = energy + ct.energy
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
