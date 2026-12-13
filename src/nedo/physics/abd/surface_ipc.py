"""ABD embedded surface meshes and unified two-way C^2 VT+EE IPC + Coulomb friction.

Implements first-principles rigid-deformable contact coupling for NeDO-HOI (PROB-001):

* Linear affine embedding of triangle surface meshes onto ABD 4-node bodies:
  ``x_s = J_b(X_s) q_b = sum_{a=0..3} w_{s,a} q_{b,a}`` with ``J_b in R^{3 x 12}``.
* Unified surface assembly spanning ABD embedded surfaces, Tet boundary surfaces,
  Cloth triangle meshes, and Rod edges in a single global node indexing scheme.
* Area / edge-length weighted C^2 IPC log-barrier (VT + EE with IPC parallel-edge
  mollifier) and lagged C^2 smooth Coulomb friction (both stick and slip regimes).
* Exact analytical per-stencil 12x12 Hessians via unified Schur-complement
  differentiation of all four distance primitives (PP, PE, PT, EE), pulled back
  through ``J_b`` to produce:
    - Exact two-way global gradient ``g_global`` satisfying Newton's third law;
    - Exact full ``(B, 12, 12)`` ABD contact torque Hessian blocks
      ``H_abd[b] = sum J_b^T H_s J_b`` (SPD-projected or exact unprojected);
    - Packed ``(N, 6)`` 3x3 diagonal blocks ``hess6`` and active contact edges
      for dynamic SA-AMG preconditioning.
* Differentiable float64 ``energy_f64`` compatible with ``torch.autograd.grad``
  and ``torch.func.hessian`` for reference Newton-CCD solves and FD verification.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import torch

from .math import (
    body_nodes,
    node_weights,
    pack_sym3x3,
)

# ----------------------------------------------------------------------------------------------
# Configuration & result containers
# ----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SurfaceIPCConfig:
    """Configuration for unified two-way C^2 VT+EE surface IPC and smooth Coulomb friction."""

    d_hat: float = 1.0e-3
    stiffness: float = 1.0e4
    barrier_eps: float = 1.0e-2
    friction: float = 0.0
    friction_eps: float = 1.0e-3
    area_weighted: bool = True
    use_ee_mollifier: bool = True
    broadphase_pad: float = 2.0
    self_contact: bool = True
    spd_eps: float = 0.0


@dataclass
class SurfaceContactTerms:
    """Outputs of a unified two-way surface IPC (+ friction) evaluation."""

    energy: torch.Tensor
    grad: torch.Tensor | None
    hess6: torch.Tensor | None
    abd_hess12: torch.Tensor | None       # (B, 12, 12) full ABD contact torque Hessian blocks
    active_edges: torch.Tensor            # (2, E_c) active global node contact edges
    active_vt_count: int
    active_ee_count: int
    full_hessian: torch.Tensor | None = None  # optional (3N, 3N) dense Hessian for testing/small N

    @property
    def active_count(self) -> int:
        return self.active_vt_count + self.active_ee_count


@dataclass(frozen=True)
class FrictionLagState:
    """Lagged contact basis (normal load, normal vector, barycentric weights) for C^2 friction."""

    vt_stencil_verts: torch.Tensor   # (M_vt, 4) int64 surface vertex indices
    vt_weights: torch.Tensor         # (M_vt, 4) float barycentric weights (1, -u, -v, -w)
    vt_normals: torch.Tensor         # (M_vt, 3) float unit normal
    vt_loads: torch.Tensor           # (M_vt,) float >= 0 normal load (already area-weighted)
    ee_stencil_verts: torch.Tensor   # (M_ee, 4) int64 surface vertex indices
    ee_weights: torch.Tensor         # (M_ee, 4) float barycentric weights (1-s, s, -(1-t), -t)
    ee_normals: torch.Tensor         # (M_ee, 3) float unit normal
    ee_loads: torch.Tensor           # (M_ee,) float >= 0 normal load (already length-weighted)


# ----------------------------------------------------------------------------------------------
# Surface topology helpers
# ----------------------------------------------------------------------------------------------


def extract_unique_edges(faces: torch.Tensor) -> torch.Tensor:
    """Extract sorted unique undirected edges ``(E, 2)`` from triangle faces ``(F, 3)``."""
    if faces.numel() == 0:
        return torch.empty((0, 2), dtype=torch.int64, device=faces.device)
    f = faces.to(dtype=torch.int64)
    e01 = f[:, [0, 1]]
    e12 = f[:, [1, 2]]
    e20 = f[:, [2, 0]]
    all_e = torch.cat((e01, e12, e20), dim=0)
    lo = torch.minimum(all_e[:, 0], all_e[:, 1])
    hi = torch.maximum(all_e[:, 0], all_e[:, 1])
    pairs = torch.stack((lo, hi), dim=1)
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    if pairs.numel() == 0:
        return torch.empty((0, 2), dtype=torch.int64, device=faces.device)
    return torch.unique(pairs, dim=0).contiguous()


def extract_tet_boundary_faces(tets: torch.Tensor, rest: torch.Tensor) -> torch.Tensor:
    """Extract outward-oriented boundary triangles ``(F, 3)`` from tetrahedra ``(T, 4)``."""
    if tets.numel() == 0:
        return torch.empty((0, 3), dtype=torch.int64, device=tets.device)
    t_cpu = tets.detach().cpu().tolist()
    r_cpu = rest.detach().cpu()
    counts: dict[tuple[int, int, int], list[tuple[tuple[int, int, int], int]]] = defaultdict(list)
    for i, j, k, l in t_cpu:
        for tri, opp in (
            ((i, j, k), l),
            ((i, j, l), k),
            ((i, k, l), j),
            ((j, k, l), i),
        ):
            key = tuple(sorted(tri))
            counts[key].append((tri, opp))
    out_faces: list[tuple[int, int, int]] = []
    for entries in counts.values():
        if len(entries) != 1:
            continue
        (a, b, c), opp = entries[0]
        n = torch.linalg.cross(r_cpu[b] - r_cpu[a], r_cpu[c] - r_cpu[a])
        # Orient normal away from opposite tet vertex
        if float(torch.dot(n, r_cpu[opp] - r_cpu[a])) > 0.0:
            out_faces.append((a, c, b))
        else:
            out_faces.append((a, b, c))
    if not out_faces:
        return torch.empty((0, 3), dtype=torch.int64, device=tets.device)
    return torch.tensor(out_faces, dtype=torch.int64, device=tets.device)


def compute_surface_weights(
    rest_positions: torch.Tensor,
    faces: torch.Tensor,
    edges: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-vertex Voronoi/barycentric tributary areas, face areas, and edge lengths."""
    n_v = rest_positions.shape[0]
    dtype = rest_positions.dtype
    device = rest_positions.device

    vertex_areas = torch.zeros(n_v, dtype=dtype, device=device)
    if faces.numel() > 0:
        a = rest_positions[faces[:, 0]]
        b = rest_positions[faces[:, 1]]
        c = rest_positions[faces[:, 2]]
        face_areas = 0.5 * torch.linalg.cross(b - a, c - a, dim=-1).norm(dim=-1)
        third = face_areas / 3.0
        for col in range(3):
            vertex_areas.index_add_(0, faces[:, col], third)
    else:
        face_areas = torch.zeros(0, dtype=dtype, device=device)

    if edges.numel() > 0:
        edge_lengths = (rest_positions[edges[:, 1]] - rest_positions[edges[:, 0]]).norm(dim=-1)
    else:
        edge_lengths = torch.zeros(0, dtype=dtype, device=device)

    return vertex_areas, face_areas, edge_lengths


# ----------------------------------------------------------------------------------------------
# ABD Embedded Surface Mesh
# ----------------------------------------------------------------------------------------------


class ABDSurfaceMesh:
    """Embedded triangle surface mesh attached to one or more ABD rigid bodies.

    Each surface vertex ``s`` on body ``b`` with local coordinate ``bar_X_s`` is linearly
    embedded into the 4 ABD nodes of body ``b``:

    ``x_s = J_b(bar_X_s) q_b = sum_{k=0..3} w_{s,k} q_{b,k}``.
    """

    def __init__(
        self,
        body_ids: torch.Tensor,
        local_coords: torch.Tensor,
        faces: torch.Tensor,
        *,
        edges: torch.Tensor | None = None,
    ) -> None:
        self.local_coords = local_coords.reshape(-1, 3).contiguous()
        device = self.local_coords.device
        dtype = self.local_coords.dtype
        self.body_ids = body_ids.to(device=device, dtype=torch.int64).reshape(-1).contiguous()
        if self.body_ids.shape[0] != self.local_coords.shape[0]:
            raise ValueError(
                f"body_ids length ({self.body_ids.shape[0]}) != local_coords length ({self.local_coords.shape[0]})"
            )
        self.faces = faces.to(device=device, dtype=torch.int64).reshape(-1, 3).contiguous()
        self.edges = (
            extract_unique_edges(self.faces)
            if edges is None
            else edges.to(device=device, dtype=torch.int64).reshape(-1, 2).contiguous()
        )
        self.face_body_ids = (
            self.body_ids[self.faces[:, 0]]
            if self.faces.numel() > 0
            else torch.empty(0, dtype=torch.int64, device=device)
        )
        self.edge_body_ids = (
            self.body_ids[self.edges[:, 0]]
            if self.edges.numel() > 0
            else torch.empty(0, dtype=torch.int64, device=device)
        )
        # Compute rest areas/lengths per body in local coordinates (rigid-motion invariant)
        v_areas, f_areas, e_lens = compute_surface_weights(self.local_coords, self.faces, self.edges)
        self.vertex_areas = v_areas.to(dtype=dtype)
        self.face_areas = f_areas.to(dtype=dtype)
        self.edge_lengths = e_lens.to(dtype=dtype)

    @property
    def num_vertices(self) -> int:
        return int(self.local_coords.shape[0])

    @property
    def num_faces(self) -> int:
        return int(self.faces.shape[0])

    @property
    def num_edges(self) -> int:
        return int(self.edges.shape[0])

    def to(self, dtype: torch.dtype, device=None) -> ABDSurfaceMesh:
        dev = self.local_coords.device if device is None else torch.device(device)
        out = object.__new__(ABDSurfaceMesh)
        out.body_ids = self.body_ids.to(device=dev)
        out.local_coords = self.local_coords.to(dtype=dtype, device=dev)
        out.faces = self.faces.to(device=dev)
        out.edges = self.edges.to(device=dev)
        out.face_body_ids = self.face_body_ids.to(device=dev)
        out.edge_body_ids = self.edge_body_ids.to(device=dev)
        out.vertex_areas = self.vertex_areas.to(dtype=dtype, device=dev)
        out.face_areas = self.face_areas.to(dtype=dtype, device=dev)
        out.edge_lengths = self.edge_lengths.to(dtype=dtype, device=dev)
        return out

    def node_weights(self, lengths: torch.Tensor, *, dtype=None, device=None) -> torch.Tensor:
        """Compute affine node weights ``(V_s, 4)`` for every embedded surface vertex."""
        dt = self.local_coords.dtype if dtype is None else dtype
        dev = self.local_coords.device if device is None else torch.device(device)
        lv = self.local_coords.to(dtype=dt, device=dev)
        len_v = lengths.to(dtype=dt, device=dev).reshape(-1)
        if lv.numel() == 0:
            return torch.empty((0, 4), dtype=dt, device=dev)
        return node_weights(lv, len_v[self.body_ids.to(device=dev)])

    def embed(self, q: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Map ABD 4-node state ``q (B*4, 3)`` to embedded surface vertices ``x_s (V_s, 3)``."""
        if self.num_vertices == 0:
            return q.new_zeros((0, 3))
        nodes = body_nodes(q)
        ids = self.body_ids.to(device=q.device)
        w = self.node_weights(lengths, dtype=q.dtype, device=q.device)
        return (w.unsqueeze(-1) * nodes[ids]).sum(dim=1)

    def jacobian_3x12(self, lengths: torch.Tensor, vertex_indices: torch.Tensor | None = None) -> torch.Tensor:
        """Explicit ``(M, 3, 12)`` embedding Jacobian ``J_b(bar_X_s) = w_s^T kron I_3``."""
        w = self.node_weights(lengths)
        if vertex_indices is not None:
            w = w[vertex_indices]
        eye = torch.eye(3, dtype=w.dtype, device=w.device)
        # (M, 4, 1, 1) * (1, 1, 3, 3) -> (M, 3, 4, 3) -> (M, 3, 12)
        return (w[:, :, None, None] * eye[None, None, :, :]).permute(0, 2, 1, 3).reshape(-1, 3, 12)

    def scatter_grad(self, g_surf: torch.Tensor, lengths: torch.Tensor, num_bodies: int) -> torch.Tensor:
        """Exact linear adjoint ``g_abd = J_b^T g_surf`` returning ``(B*4, 3)``."""
        out = g_surf.new_zeros((int(num_bodies) * 4, 3))
        if self.num_vertices == 0:
            return out
        ids = self.body_ids.to(device=g_surf.device)
        w = self.node_weights(lengths, dtype=g_surf.dtype, device=g_surf.device)
        four = torch.arange(4, device=g_surf.device, dtype=torch.int64)
        node_idx = (ids[:, None] * 4 + four[None, :]).reshape(-1)
        contrib = (w.unsqueeze(-1) * g_surf.unsqueeze(1)).reshape(-1, 3)
        out.index_add_(0, node_idx, contrib)
        return out

    @classmethod
    def from_boxes(
        cls,
        extents: torch.Tensor,
        *,
        subdivisions: int = 1,
        dtype: torch.dtype | None = None,
        device=None,
    ) -> ABDSurfaceMesh:
        """Build watertight outward-oriented surface triangle meshes for boxes centred at COM.

        With ``subdivisions=1`` each box has 8 vertices and 12 triangles; with ``subdivisions=n``
        each face is subdivided into an ``n x n`` grid of quads (``2 n^2`` triangles per face).
        """
        ext = extents.reshape(-1, 3)
        dt = ext.dtype if dtype is None else dtype
        dev = ext.device if device is None else torch.device(device)
        ext = ext.to(dtype=dt, device=dev)
        b_count = int(ext.shape[0])
        sub = max(1, int(subdivisions))

        # Unit cube [-0.5, 0.5]^3 template
        if sub == 1:
            unit_verts = torch.tensor(
                [
                    [-0.5, -0.5, -0.5],  # 0
                    [0.5, -0.5, -0.5],   # 1
                    [0.5, 0.5, -0.5],    # 2
                    [-0.5, 0.5, -0.5],   # 3
                    [-0.5, -0.5, 0.5],   # 4
                    [0.5, -0.5, 0.5],    # 5
                    [0.5, 0.5, 0.5],     # 6
                    [-0.5, 0.5, 0.5],    # 7
                ],
                dtype=dt,
                device=dev,
            )
            # Outward CCW triangles
            unit_faces = torch.tensor(
                [
                    [0, 2, 1], [0, 3, 2],  # -z
                    [4, 5, 6], [4, 6, 7],  # +z
                    [0, 1, 5], [0, 5, 4],  # -y
                    [3, 6, 2], [3, 7, 6],  # +y
                    [0, 4, 7], [0, 7, 3],  # -x
                    [1, 2, 6], [1, 6, 5],  # +x
                ],
                dtype=torch.int64,
                device=dev,
            )
        else:
            # Build watertight subdivided unit cube by deduplicating boundary grid points
            coords_1d = torch.linspace(-0.5, 0.5, sub + 1, dtype=torch.float64)
            vert_map: dict[tuple[int, int, int], int] = {}
            vert_list: list[tuple[float, float, float]] = []
            face_list: list[tuple[int, int, int]] = []

            def _get_v(ix: int, iy: int, iz: int) -> int:
                key = (ix, iy, iz)
                idx = vert_map.get(key)
                if idx is None:
                    idx = len(vert_list)
                    vert_map[key] = idx
                    vert_list.append((float(coords_1d[ix]), float(coords_1d[iy]), float(coords_1d[iz])))
                return idx

            # Six faces with outward orientation (u x v points outward)
            # Each spec: (axis, fixed_val_idx, u_axis, v_axis, flip)
            face_specs = (
                (2, 0, 1, 0, False),    # -z: +y x +x = -z
                (2, sub, 0, 1, False),  # +z: +x x +y = +z
                (1, 0, 0, 2, False),    # -y: +x x +z = -y
                (1, sub, 2, 0, False),  # +y: +z x +x = +y
                (0, 0, 2, 1, False),    # -x: +z x +y = -x
                (0, sub, 1, 2, False),  # +x: +y x +z = +x
            )
            for axis, f_idx, u_ax, v_ax, _ in face_specs:
                for iu in range(sub):
                    for iv in range(sub):
                        corners = []
                        for du, dv in ((0, 0), (1, 0), (1, 1), (0, 1)):
                            pt = [0, 0, 0]
                            pt[axis] = f_idx
                            pt[u_ax] = iu + du
                            pt[v_ax] = iv + dv
                            corners.append(_get_v(pt[0], pt[1], pt[2]))
                        c0, c1, c2, c3 = corners
                        face_list.append((c0, c1, c2))
                        face_list.append((c0, c2, c3))
            unit_verts = torch.tensor(vert_list, dtype=dt, device=dev)
            unit_faces = torch.tensor(face_list, dtype=torch.int64, device=dev)

        nv_one = unit_verts.shape[0]
        local_list = []
        body_id_list = []
        face_list_all = []
        for b in range(b_count):
            local_list.append(unit_verts * ext[b].unsqueeze(0))
            body_id_list.append(torch.full((nv_one,), b, dtype=torch.int64, device=dev))
            face_list_all.append(unit_faces + b * nv_one)
        if b_count == 0:
            return cls(
                torch.empty(0, dtype=torch.int64, device=dev),
                torch.empty((0, 3), dtype=dt, device=dev),
                torch.empty((0, 3), dtype=torch.int64, device=dev),
            )
        return cls(
            torch.cat(body_id_list, dim=0),
            torch.cat(local_list, dim=0),
            torch.cat(face_list_all, dim=0),
        )


# ----------------------------------------------------------------------------------------------
# C^2 IPC barrier and smooth Coulomb friction scalar derivatives
# ----------------------------------------------------------------------------------------------


def ipc_barrier_derivatives(
    d: torch.Tensor,
    d_hat: float,
    stiffness: float,
    barrier_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact C^2 IPC log-barrier ``(phi, phi', phi'')`` with quadratic C^2 continuation below ``d_min``.

    Matches ``src/nedo/energy/contact.py:ipc_contact_potential`` identically.
    """
    d_hat_f = float(d_hat)
    k_f = float(stiffness)
    eps_f = float(barrier_eps)
    if d_hat_f <= 0.0 or k_f <= 0.0 or d.numel() == 0:
        z = torch.zeros_like(d)
        return z, z, z

    d_min = eps_f * d_hat_f
    coeff = k_f / 3.0
    active = d < d_hat_f
    in_log = active & (d >= d_min)
    in_quad = active & (d < d_min)

    # Safe d for log region
    d_safe = torch.where(in_log, d, torch.full_like(d, d_hat_f))
    pen = d_hat_f - d_safe
    neg_log = -torch.log(d_safe / d_hat_f)
    inv_d = 1.0 / d_safe
    val_log = coeff * pen * pen * neg_log
    d1_log = -coeff * (2.0 * pen * neg_log + pen * pen * inv_d)
    d2_log = coeff * (2.0 * neg_log + 4.0 * pen * inv_d + (pen * inv_d).square())

    # Exact C^2 quadratic continuation for d < d_min
    pen_m = d_hat_f - d_min
    neg_log_m = -float(torch.log(torch.tensor(eps_f, dtype=torch.float64)).item())
    v0 = coeff * pen_m * pen_m * neg_log_m
    l0 = coeff * (2.0 * pen_m * neg_log_m + (pen_m * pen_m) / d_min)
    k0 = coeff * (2.0 * neg_log_m + 4.0 * pen_m / d_min + (pen_m / d_min) ** 2)
    delta = d_min - d
    val_quad = v0 + l0 * delta + 0.5 * k0 * delta * delta
    d1_quad = -(l0 + k0 * delta)
    d2_quad = torch.full_like(d, k0)

    z = torch.zeros_like(d)
    phi = torch.where(in_log, val_log, torch.where(in_quad, val_quad, z))
    dphi = torch.where(in_log, d1_log, torch.where(in_quad, d1_quad, z))
    d2phi = torch.where(in_log, d2_log, torch.where(in_quad, d2_quad, z))
    return phi, dphi, d2phi


def friction_potential_derivatives(
    u_t: torch.Tensor,
    normal: torch.Tensor,
    f_lim: torch.Tensor,
    eps_u: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact C^2 IPC smooth Coulomb friction ``(E (M,), grad_u (M,3), H_u (M,3,3))`` w.r.t. relative disp ``du``.

    Matches ``contact.py:friction_work``:
      * ``xi < eps``: ``E = f_lim * (xi^2 / eps - xi^3 / (3 eps^2))``
      * ``xi >= eps``: ``E = f_lim * (xi - eps / 3)``
    where ``u_t = (I - n n^T) du`` and ``xi = ||u_t||``.
    """
    dtype = u_t.dtype
    device = u_t.device
    eps = max(float(eps_u), 1e-12)
    eye = torch.eye(3, dtype=dtype, device=device).unsqueeze(0)
    t_proj = eye - normal.unsqueeze(-1) * normal.unsqueeze(-2)  # (M, 3, 3)

    xi2 = (u_t * u_t).sum(dim=-1)
    pos = xi2 > 1e-30
    xi = torch.sqrt(torch.where(pos, xi2, torch.ones_like(xi2)))
    xi = torch.where(pos, xi, torch.zeros_like(xi))

    in_stick = xi < eps
    ratio = torch.clamp(xi / eps, max=1.0)

    # Energy
    e_stick = f_lim * (xi2 / eps - (xi2 * xi) / (3.0 * eps * eps))
    e_slip = f_lim * (xi - eps / 3.0)
    energy = torch.where(in_stick, e_stick, e_slip)

    # First derivative factor f'(xi) / xi (strictly smooth at xi == 0 -> 2 * f_lim / eps)
    f1_over_xi = torch.where(
        in_stick,
        f_lim * ((2.0 - ratio) / eps),
        f_lim / xi.clamp_min(1e-30),
    )
    grad_u = f1_over_xi.unsqueeze(-1) * u_t

    # Exact 3x3 PSD Hessian:
    # H = f''(xi) * (t_hat t_hat^T) + (f'(xi)/xi) * (T - t_hat t_hat^T)
    f2 = torch.where(in_stick, f_lim * (2.0 * (1.0 - ratio) / eps), torch.zeros_like(f_lim))
    t_hat = torch.where(pos.unsqueeze(-1), u_t / xi.clamp_min(1e-30).unsqueeze(-1), torch.zeros_like(u_t))
    t_outer = t_hat.unsqueeze(-1) * t_hat.unsqueeze(-2)
    h_u = torch.where(
        pos[:, None, None],
        f2[:, None, None] * t_outer + f1_over_xi[:, None, None] * (t_proj - t_outer),
        f1_over_xi[:, None, None] * t_proj,
    )
    # Symmetrize for floating-point cleanliness
    h_u = 0.5 * (h_u + h_u.transpose(-1, -2))
    return energy, grad_u, h_u


# ----------------------------------------------------------------------------------------------
# Exact Voronoi classification & unified Schur-complement 12x12 distance derivatives
# ----------------------------------------------------------------------------------------------


def _classify_vt(
    p: torch.Tensor, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized exact point-triangle closest point and Voronoi region classification.

    Returns:
        region: ``(M,)`` int64 in ``0..6``:
            0: vertex a, 1: vertex b, 2: vertex c,
            3: edge ab, 4: edge ac, 5: edge bc, 6: face interior.
        bary: ``(M, 3)`` float barycentric weights ``(u, v, w)`` on ``(a, b, c)``.
        r: ``(M, 3)`` separation vector ``p - closest``.
        d2: ``(M,)`` squared distance ``||r||^2``.
    """
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = (ab * ap).sum(dim=-1)
    d2_dot = (ac * ap).sum(dim=-1)

    bp = p - b
    d3 = (ab * bp).sum(dim=-1)
    d4 = (ac * bp).sum(dim=-1)

    cp = p - c
    d5 = (ab * cp).sum(dim=-1)
    d6 = (ac * cp).sum(dim=-1)

    vc = d1 * d4 - d3 * d2_dot
    vb = d5 * d2_dot - d1 * d6
    va = d3 * d6 - d5 * d4

    m0 = (d1 <= 0.0) & (d2_dot <= 0.0)
    m1 = (~m0) & (d3 >= 0.0) & (d4 <= d3)
    m3 = (~m0) & (~m1) & (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    m2 = (~m0) & (~m1) & (~m3) & (d6 >= 0.0) & (d5 <= d6)
    m4 = (~m0) & (~m1) & (~m3) & (~m2) & (vb <= 0.0) & (d2_dot >= 0.0) & (d6 <= 0.0)
    m5 = (~m0) & (~m1) & (~m3) & (~m2) & (~m4) & (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)

    n = p.shape[0]
    dev = p.device
    dt = p.dtype
    region = torch.full((n,), 6, dtype=torch.int64, device=dev)
    region = torch.where(m5, torch.full_like(region, 5), region)
    region = torch.where(m4, torch.full_like(region, 4), region)
    region = torch.where(m2, torch.full_like(region, 2), region)
    region = torch.where(m3, torch.full_like(region, 3), region)
    region = torch.where(m1, torch.full_like(region, 1), region)
    region = torch.where(m0, torch.full_like(region, 0), region)

    # Edge / face parameters with safe denominators
    t_ab = d1 / torch.where(m3, d1 - d3, torch.ones_like(d1)).clamp_min(1e-30)
    t_ac = d2_dot / torch.where(m4, d2_dot - d6, torch.ones_like(d2_dot)).clamp_min(1e-30)
    t_bc = (d4 - d3) / torch.where(m5, (d4 - d3) + (d5 - d6), torch.ones_like(d4)).clamp_min(1e-30)

    sum_v = va + vb + vc
    m6 = region == 6
    denom = torch.where(m6, sum_v, torch.ones_like(sum_v)).clamp_min(1e-30)
    v_face = vb / denom
    w_face = vc / denom
    u_face = 1.0 - v_face - w_face

    u = torch.where(
        m0, torch.ones_like(u_face),
        torch.where(
            m1 | m2 | m5, torch.zeros_like(u_face),
            torch.where(m3, 1.0 - t_ab, torch.where(m4, 1.0 - t_ac, u_face)),
        ),
    )
    v = torch.where(
        m1, torch.ones_like(v_face),
        torch.where(
            m0 | m2 | m4, torch.zeros_like(v_face),
            torch.where(m3, t_ab, torch.where(m5, 1.0 - t_bc, v_face)),
        ),
    )
    w = torch.where(
        m2, torch.ones_like(w_face),
        torch.where(
            m0 | m1 | m3, torch.zeros_like(w_face),
            torch.where(m4, t_ac, torch.where(m5, t_bc, w_face)),
        ),
    )
    bary = torch.stack((u, v, w), dim=-1).to(dtype=dt)
    closest = u.unsqueeze(-1) * a + v.unsqueeze(-1) * b + w.unsqueeze(-1) * c
    r = p - closest
    d2 = (r * r).sum(dim=-1)
    return region, bary, r, d2


def _classify_ee(
    a0: torch.Tensor, a1: torch.Tensor, b0: torch.Tensor, b1: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized exact segment-segment closest point and Voronoi region classification.

    Returns:
        region: ``(M,)`` int64:
            0: PP (a0, b0), 1: PP (a0, b1), 2: PP (a1, b0), 3: PP (a1, b1),
            4: PE (a0, b0-b1), 5: PE (a1, b0-b1), 6: PE (b0, a0-a1), 7: PE (b1, a0-a1),
            8: EE interior (0 < s < 1, 0 < t < 1).
        s_best, t_best: ``(M,)`` closest parameters in ``[0, 1]``.
        r: ``(M, 3)`` separation vector ``(a0 + s da) - (b0 + t db)``.
        d2: ``(M,)`` squared distance.
    """
    da = a1 - a0
    db = b1 - b0
    r0 = a0 - b0
    aa = (da * da).sum(dim=-1).clamp_min(1e-30)
    ee = (db * db).sum(dim=-1).clamp_min(1e-30)
    bb = (da * db).sum(dim=-1)
    cc = (da * r0).sum(dim=-1)
    ff = (db * r0).sum(dim=-1)
    denom = aa * ee - bb * bb

    non_par = denom > 1e-24 * aa * ee
    denom_safe = torch.where(non_par, denom, torch.ones_like(denom))
    s_int = (bb * ff - cc * ee) / denom_safe
    t_int = (aa * ff - bb * cc) / denom_safe
    is_int = non_par & (s_int > 0.0) & (s_int < 1.0) & (t_int > 0.0) & (t_int < 1.0)

    # Evaluate the 4 boundary segments and pick minimum squared distance
    t_s0 = (ff / ee).clamp(0.0, 1.0)
    t_s1 = ((bb + ff) / ee).clamp(0.0, 1.0)
    s_t0 = (-cc / aa).clamp(0.0, 1.0)
    s_t1 = ((bb - cc) / aa).clamp(0.0, 1.0)

    cand_s = torch.stack((torch.zeros_like(t_s0), torch.ones_like(t_s1), s_t0, s_t1), dim=-1)  # (M, 4)
    cand_t = torch.stack((t_s0, t_s1, torch.zeros_like(s_t0), torch.ones_like(s_t1)), dim=-1)  # (M, 4)
    cand_r = r0.unsqueeze(1) + cand_s.unsqueeze(-1) * da.unsqueeze(1) - cand_t.unsqueeze(-1) * db.unsqueeze(1)
    cand_d2 = (cand_r * cand_r).sum(dim=-1)  # (M, 4)
    best_b = torch.argmin(cand_d2, dim=-1)
    ar = torch.arange(a0.shape[0], device=a0.device)
    s_bnd = cand_s[ar, best_b]
    t_bnd = cand_t[ar, best_b]

    s = torch.where(is_int, s_int, s_bnd)
    t = torch.where(is_int, t_int, t_bnd)
    r = r0 + s.unsqueeze(-1) * da - t.unsqueeze(-1) * db
    d2 = (r * r).sum(dim=-1)

    # Classify exact region from (is_int, s, t)
    s_lo = s <= 0.0
    s_hi = s >= 1.0
    t_lo = t <= 0.0
    t_hi = t >= 1.0

    region = torch.full((a0.shape[0],), 8, dtype=torch.int64, device=a0.device)
    region = torch.where((~is_int) & t_hi & (~s_lo) & (~s_hi), torch.full_like(region, 7), region)
    region = torch.where((~is_int) & t_lo & (~s_lo) & (~s_hi), torch.full_like(region, 6), region)
    region = torch.where((~is_int) & s_hi & (~t_lo) & (~t_hi), torch.full_like(region, 5), region)
    region = torch.where((~is_int) & s_lo & (~t_lo) & (~t_hi), torch.full_like(region, 4), region)
    region = torch.where((~is_int) & s_hi & t_hi, torch.full_like(region, 3), region)
    region = torch.where((~is_int) & s_hi & t_lo, torch.full_like(region, 2), region)
    region = torch.where((~is_int) & s_lo & t_hi, torch.full_like(region, 1), region)
    region = torch.where((~is_int) & s_lo & t_lo, torch.full_like(region, 0), region)
    return region, s, t, r, d2


def _schur_d2_grad_hess(
    r: torch.Tensor,
    w: torch.Tensor,
    v1: torch.Tensor | None = None,
    d1: torch.Tensor | None = None,
    v2: torch.Tensor | None = None,
    d2_vec: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact ``(grad_s (M, 12), hess_s (M, 12, 12))`` of ``s = ||r||^2`` for a 4-vertex stencil.

    Uses the exact Schur-complement identity:
        ``grad_s = 2 * (w kron r)``
        ``hess_s = 2 * (w w^T kron I_3 - A^T G^{-1} A)``
    where ``A_k = w kron d_k - v_k kron r`` and ``G_{ij} = d_i . d_j``.
    """
    m = r.shape[0]
    dt = r.dtype
    dev = r.device
    eye3 = torch.eye(3, dtype=dt, device=dev)

    # grad_s: (M, 4, 3) -> (M, 12)
    grad_s = (2.0 * (w.unsqueeze(-1) * r.unsqueeze(1))).reshape(m, 12)

    # Base rank-3 term: 2 * (w w^T) kron I_3
    ww = w.unsqueeze(-1) * w.unsqueeze(-2)  # (M, 4, 4)
    hess_s = 2.0 * (ww[:, :, None, :, None] * eye3[None, None, :, None, :]).reshape(m, 12, 12)

    if v1 is not None and d1 is not None and v2 is None:
        # 1-parameter PE Schur complement
        a1 = (w.unsqueeze(-1) * d1.unsqueeze(1) - v1.unsqueeze(-1) * r.unsqueeze(1)).reshape(m, 12)
        g11 = (d1 * d1).sum(dim=-1).clamp_min(1e-30)
        hess_s = hess_s - (2.0 / g11)[:, None, None] * (a1.unsqueeze(-1) * a1.unsqueeze(-2))
    elif v1 is not None and d1 is not None and v2 is not None and d2_vec is not None:
        # 2-parameter PT / EE Schur complement
        a1 = (w.unsqueeze(-1) * d1.unsqueeze(1) - v1.unsqueeze(-1) * r.unsqueeze(1)).reshape(m, 12)
        a2 = (w.unsqueeze(-1) * d2_vec.unsqueeze(1) - v2.unsqueeze(-1) * r.unsqueeze(1)).reshape(m, 12)
        g11 = (d1 * d1).sum(dim=-1)
        g22 = (d2_vec * d2_vec).sum(dim=-1)
        g12 = (d1 * d2_vec).sum(dim=-1)
        det = (g11 * g22 - g12 * g12).clamp_min(1e-30)
        inv_det = 2.0 / det
        # A^T G^{-1} A = inv_det * (g22 a1 a1^T - g12 (a1 a2^T + a2 a1^T) + g11 a2 a2^T)
        o11 = a1.unsqueeze(-1) * a1.unsqueeze(-2)
        o22 = a2.unsqueeze(-1) * a2.unsqueeze(-2)
        o12 = a1.unsqueeze(-1) * a2.unsqueeze(-2)
        hess_s = hess_s - inv_det[:, None, None] * (
            g22[:, None, None] * o11
            - g12[:, None, None] * (o12 + o12.transpose(-1, -2))
            + g11[:, None, None] * o22
        )

    return grad_s, hess_s


def _vt_stencil_d2_derivatives(
    x_st: torch.Tensor,
    region: torch.Tensor,
    bary: torch.Tensor,
    r: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact ``(grad_s (M, 12), hess_s (M, 12, 12))`` for VT stencils ``x_st (M, 4, 3)``."""
    m = x_st.shape[0]
    dt = x_st.dtype
    dev = x_st.device
    grad_s = torch.zeros((m, 12), dtype=dt, device=dev)
    hess_s = torch.zeros((m, 12, 12), dtype=dt, device=dev)

    w_all = torch.cat((torch.ones((m, 1), dtype=dt, device=dev), -bary), dim=-1)  # (M, 4)

    # Regions 0, 1, 2: PP (0-param)
    mask_pp = region <= 2
    if bool(mask_pp.any()):
        g_pp, h_pp = _schur_d2_grad_hess(r[mask_pp], w_all[mask_pp])
        grad_s[mask_pp] = g_pp
        hess_s[mask_pp] = h_pp

    # Region 3: PE (p, a, b) -> e = b - a, v1 = (0, 1, -1, 0)
    mask_3 = region == 3
    if bool(mask_3.any()):
        xs = x_st[mask_3]
        v1 = torch.tensor([0.0, 1.0, -1.0, 0.0], dtype=dt, device=dev).expand(xs.shape[0], 4)
        g3, h3 = _schur_d2_grad_hess(r[mask_3], w_all[mask_3], v1=v1, d1=xs[:, 2] - xs[:, 1])
        grad_s[mask_3] = g3
        hess_s[mask_3] = h3

    # Region 4: PE (p, a, c) -> e = c - a, v1 = (0, 1, 0, -1)
    mask_4 = region == 4
    if bool(mask_4.any()):
        xs = x_st[mask_4]
        v1 = torch.tensor([0.0, 1.0, 0.0, -1.0], dtype=dt, device=dev).expand(xs.shape[0], 4)
        g4, h4 = _schur_d2_grad_hess(r[mask_4], w_all[mask_4], v1=v1, d1=xs[:, 3] - xs[:, 1])
        grad_s[mask_4] = g4
        hess_s[mask_4] = h4

    # Region 5: PE (p, b, c) -> e = c - b, v1 = (0, 0, 1, -1)
    mask_5 = region == 5
    if bool(mask_5.any()):
        xs = x_st[mask_5]
        v1 = torch.tensor([0.0, 0.0, 1.0, -1.0], dtype=dt, device=dev).expand(xs.shape[0], 4)
        g5, h5 = _schur_d2_grad_hess(r[mask_5], w_all[mask_5], v1=v1, d1=xs[:, 3] - xs[:, 2])
        grad_s[mask_5] = g5
        hess_s[mask_5] = h5

    # Region 6: PT interior (2-param)
    mask_6 = region == 6
    if bool(mask_6.any()):
        xs = x_st[mask_6]
        n6 = xs.shape[0]
        v1 = torch.tensor([0.0, 1.0, -1.0, 0.0], dtype=dt, device=dev).expand(n6, 4)
        v2 = torch.tensor([0.0, 1.0, 0.0, -1.0], dtype=dt, device=dev).expand(n6, 4)
        g6, h6 = _schur_d2_grad_hess(
            r[mask_6], w_all[mask_6], v1=v1, d1=xs[:, 2] - xs[:, 1], v2=v2, d2_vec=xs[:, 3] - xs[:, 1]
        )
        grad_s[mask_6] = g6
        hess_s[mask_6] = h6

    return grad_s, hess_s


def _ee_stencil_d2_derivatives(
    x_st: torch.Tensor,
    region: torch.Tensor,
    s_par: torch.Tensor,
    t_par: torch.Tensor,
    r: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact ``(grad_s (M, 12), hess_s (M, 12, 12))`` for EE stencils ``x_st (M, 4, 3)``."""
    m = x_st.shape[0]
    dt = x_st.dtype
    dev = x_st.device
    grad_s = torch.zeros((m, 12), dtype=dt, device=dev)
    hess_s = torch.zeros((m, 12, 12), dtype=dt, device=dev)

    w_all = torch.stack((1.0 - s_par, s_par, -(1.0 - t_par), -t_par), dim=-1)

    # Regions 0..3: PP (0-param)
    mask_pp = region <= 3
    if bool(mask_pp.any()):
        g_pp, h_pp = _schur_d2_grad_hess(r[mask_pp], w_all[mask_pp])
        grad_s[mask_pp] = g_pp
        hess_s[mask_pp] = h_pp

    # Regions 4, 5: PE on edge b (b0-b1): r = a_i - ((1-t) b0 + t b1), d1 = b1 - b0, v1 = (0, 0, 1, -1)
    mask_eb = (region == 4) | (region == 5)
    if bool(mask_eb.any()):
        xs = x_st[mask_eb]
        v1 = torch.tensor([0.0, 0.0, 1.0, -1.0], dtype=dt, device=dev).expand(xs.shape[0], 4)
        g_eb, h_eb = _schur_d2_grad_hess(r[mask_eb], w_all[mask_eb], v1=v1, d1=xs[:, 3] - xs[:, 2])
        grad_s[mask_eb] = g_eb
        hess_s[mask_eb] = h_eb

    # Regions 6, 7: PE on edge a (a0-a1): r = ((1-s) a0 + s a1) - b_j, d1 = -(a1 - a0), v1 = (-1, 1, 0, 0)
    mask_ea = (region == 6) | (region == 7)
    if bool(mask_ea.any()):
        xs = x_st[mask_ea]
        v1 = torch.tensor([-1.0, 1.0, 0.0, 0.0], dtype=dt, device=dev).expand(xs.shape[0], 4)
        g_ea, h_ea = _schur_d2_grad_hess(r[mask_ea], w_all[mask_ea], v1=v1, d1=xs[:, 0] - xs[:, 1])
        grad_s[mask_ea] = g_ea
        hess_s[mask_ea] = h_ea

    # Region 8: EE interior (2-param)
    mask_8 = region == 8
    if bool(mask_8.any()):
        xs = x_st[mask_8]
        n8 = xs.shape[0]
        v1 = torch.tensor([-1.0, 1.0, 0.0, 0.0], dtype=dt, device=dev).expand(n8, 4)
        v2 = torch.tensor([0.0, 0.0, 1.0, -1.0], dtype=dt, device=dev).expand(n8, 4)
        g8, h8 = _schur_d2_grad_hess(
            r[mask_8], w_all[mask_8], v1=v1, d1=xs[:, 0] - xs[:, 1], v2=v2, d2_vec=xs[:, 3] - xs[:, 2]
        )
        grad_s[mask_8] = g8
        hess_s[mask_8] = h8

    return grad_s, hess_s


def _ee_mollifier_derivatives(
    x_st: torch.Tensor,
    eps_x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact IPC EE parallel-edge mollifier ``(m (M,), grad_m (M, 12), hess_m (M, 12, 12))``.

    ``c = ||(a1 - a0) x (b1 - b0)||^2``, ``m(c) = -(c/eps_x)^2 + 2 (c/eps_x)`` for ``c < eps_x``,
    and ``1`` for ``c >= eps_x``.
    """
    m_n = x_st.shape[0]
    dt = x_st.dtype
    dev = x_st.device
    ea = x_st[:, 1] - x_st[:, 0]
    eb = x_st[:, 3] - x_st[:, 2]
    cross = torch.linalg.cross(ea, eb, dim=-1)
    c = (cross * cross).sum(dim=-1)

    m_val = torch.ones(m_n, dtype=dt, device=dev)
    grad_m = torch.zeros((m_n, 12), dtype=dt, device=dev)
    hess_m = torch.zeros((m_n, 12, 12), dtype=dt, device=dev)

    act = (c < eps_x) & (eps_x > 0.0)
    if not bool(act.any()):
        return m_val, grad_m, hess_m

    ea_a = ea[act]
    eb_a = eb[act]
    c_a = c[act]
    ex_a = eps_x[act]
    k = ea_a.shape[0]
    eye3 = torch.eye(3, dtype=dt, device=dev).unsqueeze(0)

    ratio = c_a / ex_a
    m_a = -ratio * ratio + 2.0 * ratio
    dm_dc = (2.0 / ex_a) * (1.0 - ratio)
    d2m_dc2 = -2.0 / (ex_a * ex_a)

    aa = (ea_a * ea_a).sum(dim=-1)
    bb = (eb_a * eb_a).sum(dim=-1)
    dd = (ea_a * eb_a).sum(dim=-1)

    g_ea = 2.0 * (bb.unsqueeze(-1) * ea_a - dd.unsqueeze(-1) * eb_a)
    g_eb = 2.0 * (aa.unsqueeze(-1) * eb_a - dd.unsqueeze(-1) * ea_a)
    grad_c = torch.cat((-g_ea, g_ea, -g_eb, g_eb), dim=-1)  # (K, 12)

    h_aa = 2.0 * (bb[:, None, None] * eye3 - eb_a.unsqueeze(-1) * eb_a.unsqueeze(-2))
    h_bb = 2.0 * (aa[:, None, None] * eye3 - ea_a.unsqueeze(-1) * ea_a.unsqueeze(-2))
    h_ab = 2.0 * (
        2.0 * ea_a.unsqueeze(-1) * eb_a.unsqueeze(-2)
        - eb_a.unsqueeze(-1) * ea_a.unsqueeze(-2)
        - dd[:, None, None] * eye3
    )
    # Assemble 6x6 Hessian in (ea, eb) then pull back via T_ee = [-I, I, 0, 0; 0, 0, -I, I]
    h_c = torch.zeros((k, 4, 3, 4, 3), dtype=dt, device=dev)
    # (a0, a1) signs (-1, +1); (b0, b1) signs (-1, +1)
    s_a = (-1.0, 1.0)
    s_b = (-1.0, 1.0)
    for i_idx, si in enumerate(s_a):
        for j_idx, sj in enumerate(s_a):
            h_c[:, i_idx, :, j_idx, :] = (si * sj) * h_aa
    for i_idx, si in enumerate(s_b):
        for j_idx, sj in enumerate(s_b):
            h_c[:, 2 + i_idx, :, 2 + j_idx, :] = (si * sj) * h_bb
    for i_idx, si in enumerate(s_a):
        for j_idx, sj in enumerate(s_b):
            blk = (si * sj) * h_ab
            h_c[:, i_idx, :, 2 + j_idx, :] = blk
            h_c[:, 2 + j_idx, :, i_idx, :] = blk.transpose(-1, -2)
    h_c_12 = h_c.reshape(k, 12, 12)

    m_val[act] = m_a
    grad_m[act] = dm_dc.unsqueeze(-1) * grad_c
    hess_m[act] = (
        d2m_dc2[:, None, None] * (grad_c.unsqueeze(-1) * grad_c.unsqueeze(-2))
        + dm_dc[:, None, None] * h_c_12
    )
    return m_val, grad_m, hess_m


def _spd_project_batch(h: torch.Tensor, eps: float = 0.0) -> torch.Tensor:
    """Project batched symmetric matrices ``(M, D, D)`` onto the PSD/SPD cone."""
    if h.shape[0] == 0:
        return h
    orig_dtype = h.dtype
    h64 = h.to(dtype=torch.float64)
    h_sym = 0.5 * (h64 + h64.transpose(-1, -2))
    scale = h_sym.abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1e-30)
    h_norm = h_sym / scale
    try:
        evals_s, evecs = torch.linalg.eigh(h_norm)
    except RuntimeError:
        # Guard against rare LAPACK divide-and-conquer failures on highly repeated eigenvalues
        jitter = 1e-12 * torch.eye(h_norm.shape[-1], dtype=torch.float64, device=h_norm.device).unsqueeze(0)
        evals_s, evecs = torch.linalg.eigh(h_norm + jitter)
    evals = evals_s * scale.squeeze(-1)
    evals = evals.clamp_min(float(eps))
    out = (evecs * evals.unsqueeze(-2)) @ evecs.transpose(-1, -2)
    out = 0.5 * (out + out.transpose(-1, -2))
    return out.to(dtype=orig_dtype)


# ----------------------------------------------------------------------------------------------
# Unified Surface IPC Engine (ABD + Tet + Cloth + Rod)
# ----------------------------------------------------------------------------------------------


class UnifiedSurfaceIPC:
    """Unified two-way C^2 VT+EE IPC + friction potential over ABD and deformable surfaces.

    Every surface vertex ``s in [0, V_s)`` maps to the unified global node vector ``x (N, 3)``:
      * If ``surface_body_id[s] >= 0``: linear affine embedding into the 4 ABD nodes
        ``abd_offset + 4 * body_id + {0, 1, 2, 3}`` with weights ``w_s (4,)``.
      * If ``surface_body_id[s] == -1``: direct 1-to-1 binding to global node
        ``surface_global_node[s]`` with weight ``1.0``.
    """

    def __init__(
        self,
        *,
        num_global_nodes: int,
        num_abd_bodies: int,
        abd_offset: int,
        abd_lengths: torch.Tensor | None,
        surface_body_ids: torch.Tensor,         # (V_s,) int64 (-1 for deformable)
        surface_domain_ids: torch.Tensor,       # (V_s,) int64 (unique id per rigid body or deformable mesh)
        surface_global_nodes: torch.Tensor,     # (V_s,) int64 (global node for deformable; -1 for ABD)
        surface_local_coords: torch.Tensor,     # (V_s, 3) float (local coord for ABD; rest pos for deformable)
        faces: torch.Tensor,                    # (F_s, 3) int64
        edges: torch.Tensor,                    # (E_s, 2) int64
        rest_surface_positions: torch.Tensor,   # (V_s, 3) float rest positions for area/length weights
        dt: float,
        config: SurfaceIPCConfig,
        device: torch.device,
    ) -> None:
        self.num_global_nodes = int(num_global_nodes)
        self.num_abd_bodies = int(num_abd_bodies)
        self.abd_offset = int(abd_offset)
        self.dt = float(dt)
        self.config = config
        self.device = torch.device(device)

        self.abd_lengths = (
            None if abd_lengths is None else abd_lengths.to(device=self.device, dtype=torch.float64).reshape(-1)
        )
        self.surface_body_ids = surface_body_ids.to(device=self.device, dtype=torch.int64).reshape(-1)
        self.surface_domain_ids = surface_domain_ids.to(device=self.device, dtype=torch.int64).reshape(-1)
        self.surface_global_nodes = surface_global_nodes.to(device=self.device, dtype=torch.int64).reshape(-1)
        self.surface_local_coords = surface_local_coords.to(device=self.device, dtype=torch.float64).reshape(-1, 3)
        self.faces = faces.to(device=self.device, dtype=torch.int64).reshape(-1, 3).contiguous()
        self.edges = edges.to(device=self.device, dtype=torch.int64).reshape(-1, 2).contiguous()
        self.num_surface_verts = int(self.surface_body_ids.shape[0])

        # Precompute mapping table: every surface vertex -> up to 4 global node indices & weights
        # For ABD vertex: 4 nodes [abd_off + 4b + 0..3] with affine weights w_s
        # For deformable vertex: slot 0 = global_node with weight 1.0; slots 1..3 = 0 with weight 0.0
        self._is_abd_vert = self.surface_body_ids >= 0
        self._vert_global_nodes = torch.zeros((self.num_surface_verts, 4), dtype=torch.int64, device=self.device)
        self._vert_weights_f64 = torch.zeros((self.num_surface_verts, 4), dtype=torch.float64, device=self.device)

        if bool(self._is_abd_vert.any()):
            assert self.abd_lengths is not None
            abd_idx = self._is_abd_vert.nonzero().flatten()
            b_ids = self.surface_body_ids[abd_idx]
            four = torch.arange(4, device=self.device, dtype=torch.int64)
            self._vert_global_nodes[abd_idx] = self.abd_offset + b_ids[:, None] * 4 + four[None, :]
            self._vert_weights_f64[abd_idx] = node_weights(
                self.surface_local_coords[abd_idx], self.abd_lengths[b_ids]
            )
        if bool((~self._is_abd_vert).any()):
            def_idx = (~self._is_abd_vert).nonzero().flatten()
            self._vert_global_nodes[def_idx, 0] = self.surface_global_nodes[def_idx]
            self._vert_weights_f64[def_idx, 0] = 1.0

        self._vert_weights_f32 = self._vert_weights_f64.float()

        # Face/edge body & domain ownership
        if self.faces.numel() > 0:
            self.face_body_ids = self.surface_body_ids[self.faces[:, 0]]
            self.face_domain_ids = self.surface_domain_ids[self.faces[:, 0]]
        else:
            self.face_body_ids = torch.empty(0, dtype=torch.int64, device=self.device)
            self.face_domain_ids = torch.empty(0, dtype=torch.int64, device=self.device)
        if self.edges.numel() > 0:
            self.edge_body_ids = self.surface_body_ids[self.edges[:, 0]]
            self.edge_domain_ids = self.surface_domain_ids[self.edges[:, 0]]
        else:
            self.edge_body_ids = torch.empty(0, dtype=torch.int64, device=self.device)
            self.edge_domain_ids = torch.empty(0, dtype=torch.int64, device=self.device)

        # Rest area & edge-length weights (ADR-002)
        rest64 = rest_surface_positions.to(device=self.device, dtype=torch.float64).reshape(-1, 3)
        v_areas, f_areas, e_lens = compute_surface_weights(rest64, self.faces, self.edges)
        # Fallback for rod/point vertices with no incident faces: assign incident edge length * d_hat
        no_face_v = v_areas <= 0.0
        if bool(no_face_v.any()) and self.edges.numel() > 0:
            v_len = torch.zeros(self.num_surface_verts, dtype=torch.float64, device=self.device)
            half_l = 0.5 * e_lens
            v_len.index_add_(0, self.edges[:, 0], half_l)
            v_len.index_add_(0, self.edges[:, 1], half_l)
            v_areas = torch.where(no_face_v, (v_len * float(config.d_hat)).clamp_min(float(config.d_hat) ** 2), v_areas)
        self.vertex_areas_f64 = v_areas
        self.face_areas_f64 = f_areas
        self.edge_lengths_f64 = e_lens

        # GPU Warp acceleration workspace & per-frame friction-lag / contact-pack caches
        self.use_warp: bool = True
        self._warp_ws = None
        self._verlet_bvh = None
        self._lag_cache_x64: torch.Tensor | None = None
        self._lag_cache_key: tuple[int, int, tuple[int, ...], torch.dtype] | None = None
        self._lag_cache_state_f64: FrictionLagState | None = None
        self._last_cp_cache: tuple[
            torch.Tensor,
            torch.Tensor | None,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ] | None = None

    def get_shared_verlet(self):
        if self._verlet_bvh is None and self.use_warp and self.device.type == "cuda":
            from ...collision.verlet_bvh import SharedVerletBroadphase

            self._verlet_bvh = SharedVerletBroadphase(self)
        return self._verlet_bvh

    def _get_warp_workspace(self):
        if self._warp_ws is None:
            from ...nn.fused.surface_ipc_kernels import SurfaceIPCWarpWorkspace

            self._warp_ws = SurfaceIPCWarpWorkspace(self)
        return self._warp_ws

    def embed_surface(self, x_global: torch.Tensor) -> torch.Tensor:
        """Differentiably embed unified global node positions ``x_global (N, 3)`` to surface ``(V_s, 3)``."""
        if self.num_surface_verts == 0:
            return x_global.new_zeros((0, 3))
        w = self._vert_weights_f64 if x_global.dtype == torch.float64 else self._vert_weights_f32
        w = w.to(device=x_global.device, dtype=x_global.dtype)
        pts = x_global[self._vert_global_nodes.to(device=x_global.device)]  # (V_s, 4, 3)
        return (w.unsqueeze(-1) * pts).sum(dim=1)

    @torch.no_grad()
    def detect_candidates(
        self,
        x_surf: torch.Tensor,
        *,
        search_radius: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Find candidate (VT_v, VT_f, EE_a, EE_b) pairs within ``search_radius`` via AABB broadphase.

        Automatically excludes intra-rigid-body pairs and topologically incident deformable pairs.
        """
        dev = x_surf.device
        rad = float(self.config.d_hat * self.config.broadphase_pad if search_radius is None else search_radius)
        if self.use_warp and dev.type == "cuda" and self.device.type == "cuda":
            return self._get_warp_workspace().detect_candidates(x_surf, rad)
        empty = torch.empty(0, dtype=torch.int64, device=dev)
        nv = self.num_surface_verts
        nf = int(self.faces.shape[0])
        ne = int(self.edges.shape[0])

        vt_v, vt_f = empty, empty
        if nv > 0 and nf > 0:
            faces = self.faces.to(device=dev)
            f_pts = x_surf[faces]  # (F, 3, 3)
            f_lo = f_pts.amin(dim=1) - rad
            f_hi = f_pts.amax(dim=1) + rad
            v_body = self.surface_body_ids.to(device=dev)
            f_body = self.face_body_ids.to(device=dev)
            v_dom = self.surface_domain_ids.to(device=dev)
            f_dom = self.face_domain_ids.to(device=dev)

            # Chunk over vertices to keep peak memory bounded
            chunk = max(1, min(nv, 512))
            v_chunks, f_chunks = [], []
            for start in range(0, nv, chunk):
                end = min(nv, start + chunk)
                xv = x_surf[start:end]  # (C, 3)
                overlap = (
                    (xv[:, None, 0] >= f_lo[None, :, 0]) & (xv[:, None, 0] <= f_hi[None, :, 0])
                    & (xv[:, None, 1] >= f_lo[None, :, 1]) & (xv[:, None, 1] <= f_hi[None, :, 1])
                    & (xv[:, None, 2] >= f_lo[None, :, 2]) & (xv[:, None, 2] <= f_hi[None, :, 2])
                )
                # Exclude same rigid body
                vb_c = v_body[start:end]
                same_rigid = (vb_c[:, None] >= 0) & (vb_c[:, None] == f_body[None, :])
                overlap &= ~same_rigid
                if not self.config.self_contact:
                    overlap &= v_dom[start:end, None] != f_dom[None, :]
                # Exclude vertex incident to face
                v_ids_c = torch.arange(start, end, device=dev, dtype=torch.int64)[:, None]
                incident = (v_ids_c == faces[None, :, 0]) | (v_ids_c == faces[None, :, 1]) | (v_ids_c == faces[None, :, 2])
                overlap &= ~incident
                nz = overlap.nonzero(as_tuple=False)
                if nz.numel() > 0:
                    v_chunks.append(nz[:, 0] + start)
                    f_chunks.append(nz[:, 1])
            if v_chunks:
                vt_v = torch.cat(v_chunks, dim=0)
                vt_f = torch.cat(f_chunks, dim=0)

        ee_a, ee_b = empty, empty
        if ne > 1:
            edges = self.edges.to(device=dev)
            e_pts = x_surf[edges]  # (E, 2, 3)
            e_lo = e_pts.amin(dim=1)
            e_hi = e_pts.amax(dim=1)
            e_lo_pad = e_lo - rad
            e_hi_pad = e_hi + rad
            e_body = self.edge_body_ids.to(device=dev)
            e_dom = self.edge_domain_ids.to(device=dev)

            chunk = max(1, min(ne, 512))
            a_chunks, b_chunks = [], []
            for start in range(0, ne, chunk):
                end = min(ne, start + chunk)
                lo_c = e_lo[start:end]
                hi_c = e_hi[start:end]
                overlap = (
                    (hi_c[:, None, 0] >= e_lo_pad[None, :, 0]) & (lo_c[:, None, 0] <= e_hi_pad[None, :, 0])
                    & (hi_c[:, None, 1] >= e_lo_pad[None, :, 1]) & (lo_c[:, None, 1] <= e_hi_pad[None, :, 1])
                    & (hi_c[:, None, 2] >= e_lo_pad[None, :, 2]) & (lo_c[:, None, 2] <= e_hi_pad[None, :, 2])
                )
                # Upper triangle only (a < b) to avoid double counting
                ia = torch.arange(start, end, device=dev, dtype=torch.int64)[:, None]
                ib = torch.arange(ne, device=dev, dtype=torch.int64)[None, :]
                overlap &= ia < ib
                # Exclude same rigid body
                eb_c = e_body[start:end]
                same_rigid = (eb_c[:, None] >= 0) & (eb_c[:, None] == e_body[None, :])
                overlap &= ~same_rigid
                if not self.config.self_contact:
                    overlap &= e_dom[start:end, None] != e_dom[None, :]
                # Exclude incident edges (sharing any endpoint)
                ea0 = edges[start:end, 0:1]
                ea1 = edges[start:end, 1:2]
                eb0 = edges[None, :, 0]
                eb1 = edges[None, :, 1]
                incident = (ea0 == eb0) | (ea0 == eb1) | (ea1 == eb0) | (ea1 == eb1)
                overlap &= ~incident
                nz = overlap.nonzero(as_tuple=False)
                if nz.numel() > 0:
                    a_chunks.append(nz[:, 0] + start)
                    b_chunks.append(nz[:, 1])
            if a_chunks:
                ee_a = torch.cat(a_chunks, dim=0)
                ee_b = torch.cat(b_chunks, dim=0)

        return vt_v, vt_f, ee_a, ee_b

    def _pair_weights(
        self,
        vt_v: torch.Tensor,
        vt_f: torch.Tensor,
        ee_a: torch.Tensor,
        ee_b: torch.Tensor,
        dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute per-pair area/edge-length weights ``(w_vt, w_ee, eps_x_ee)``."""
        if self.config.area_weighted:
            va = self.vertex_areas_f64.to(device=device, dtype=dtype)
            fa = self.face_areas_f64.to(device=device, dtype=dtype)
            el = self.edge_lengths_f64.to(device=device, dtype=dtype)
            w_vt = va[vt_v] if vt_v.numel() > 0 else torch.empty(0, dtype=dtype, device=device)
            if vt_v.numel() > 0:
                w_vt = torch.where(w_vt > 0.0, w_vt, fa[vt_f] / 3.0)
            w_ee = (
                0.5 * (el[ee_a] + el[ee_b]) * float(self.config.d_hat)
                if ee_a.numel() > 0
                else torch.empty(0, dtype=dtype, device=device)
            )
        else:
            w_vt = torch.ones(vt_v.shape[0], dtype=dtype, device=device)
            w_ee = torch.ones(ee_a.shape[0], dtype=dtype, device=device)

        if ee_a.numel() > 0:
            el = self.edge_lengths_f64.to(device=device, dtype=dtype)
            eps_x = 1.0e-3 * el[ee_a].square() * el[ee_b].square()
        else:
            eps_x = torch.empty(0, dtype=dtype, device=device)
        return w_vt, w_ee, eps_x

    @torch.no_grad()
    def build_friction_lag(
        self,
        x_lag_global: torch.Tensor,
        *,
        candidates: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> FrictionLagState:
        """Build detached lagged contact basis (loads, normals, barycentric weights) at ``x_lag_global``."""
        dt = x_lag_global.dtype
        dev = x_lag_global.device

        # Fast per-frame cache hit (x_lag == x_prev is constant across all K iters & line-search trials!)
        x_lag_f64: torch.Tensor | None = None
        lag_key: tuple[int, int, tuple[int, ...], torch.dtype] | None = None
        if candidates is None:
            lag_key = (
                int(x_lag_global.data_ptr()),
                int(getattr(x_lag_global, "_version", -1)),
                tuple(x_lag_global.shape),
                x_lag_global.dtype,
            )
            if (
                self._lag_cache_state_f64 is not None
                and self._lag_cache_key is not None
                and self._lag_cache_key == lag_key
                and self._lag_cache_x64 is not None
                and self._lag_cache_x64.device == dev
            ):
                st = self._lag_cache_state_f64
                if dt == torch.float64:
                    return st
                return FrictionLagState(
                    st.vt_stencil_verts, st.vt_weights.to(dtype=dt), st.vt_normals.to(dtype=dt), st.vt_loads.to(dtype=dt),
                    st.ee_stencil_verts, st.ee_weights.to(dtype=dt), st.ee_normals.to(dtype=dt), st.ee_loads.to(dtype=dt),
                )
            x_lag_f64 = x_lag_global.detach().to(device=dev, dtype=torch.float64)
            if (
                self._lag_cache_x64 is not None
                and self._lag_cache_state_f64 is not None
                and self._lag_cache_x64.device == dev
                and self._lag_cache_x64.shape == x_lag_f64.shape
                and bool(torch.equal(self._lag_cache_x64, x_lag_f64))
            ):
                self._lag_cache_key = lag_key
                st = self._lag_cache_state_f64
                if dt == torch.float64:
                    return st
                return FrictionLagState(
                    st.vt_stencil_verts, st.vt_weights.to(dtype=dt), st.vt_normals.to(dtype=dt), st.vt_loads.to(dtype=dt),
                    st.ee_stencil_verts, st.ee_weights.to(dtype=dt), st.ee_normals.to(dtype=dt), st.ee_loads.to(dtype=dt),
                )

            # Fast GPU Warp path for per-frame friction lag build (reuses SharedVerletBroadphase!)
            if self.use_warp and dev.type == "cuda" and self.device.type == "cuda":
                ws = self._get_warp_workspace()
                x_surf_f64 = self.embed_surface(x_lag_f64)
                vt_sv, vt_w, vt_n, vt_l, ee_sv, ee_w, ee_n, ee_l = ws.build_friction_lag_warp(x_surf_f64)
                state = FrictionLagState(vt_sv, vt_w, vt_n, vt_l, ee_sv, ee_w, ee_n, ee_l)
                self._lag_cache_x64 = x_lag_f64.clone()
                self._lag_cache_key = lag_key
                self._lag_cache_state_f64 = state
                if dt != torch.float64:
                    return FrictionLagState(
                        vt_sv, vt_w.to(dtype=dt), vt_n.to(dtype=dt), vt_l.to(dtype=dt),
                        ee_sv, ee_w.to(dtype=dt), ee_n.to(dtype=dt), ee_l.to(dtype=dt),
                    )
                return state

        comp_dt = torch.float64 if (candidates is None and x_lag_f64 is not None) else dt
        x_use = x_lag_f64 if (candidates is None and x_lag_f64 is not None) else x_lag_global
        x_surf = self.embed_surface(x_use)
        vt_v, vt_f, ee_a, ee_b = (
            self.detect_candidates(x_surf) if candidates is None else candidates
        )
        w_vt, w_ee, eps_x = self._pair_weights(vt_v, vt_f, ee_a, ee_b, comp_dt, dev)
        d_hat = float(self.config.d_hat)
        stiff = float(self.config.stiffness)
        b_eps = float(self.config.barrier_eps)

        empty_i4 = torch.empty((0, 4), dtype=torch.int64, device=dev)
        empty_f4 = torch.empty((0, 4), dtype=comp_dt, device=dev)
        empty_f3 = torch.empty((0, 3), dtype=comp_dt, device=dev)
        empty_f1 = torch.empty((0,), dtype=comp_dt, device=dev)

        vt_sv, vt_w, vt_n, vt_l = empty_i4, empty_f4, empty_f3, empty_f1
        if vt_v.numel() > 0:
            faces = self.faces.to(device=dev)
            sv = torch.stack((vt_v, faces[vt_f, 0], faces[vt_f, 1], faces[vt_f, 2]), dim=-1)
            xs = x_surf[sv]
            _reg, bary, r, d2 = _classify_vt(xs[:, 0], xs[:, 1], xs[:, 2], xs[:, 3])
            d = torch.sqrt(d2.clamp_min(1e-30))
            act = (d < d_hat) & (d > 1e-12)
            if bool(act.any()):
                d_a = d[act]
                _phi, dphi, _d2phi = ipc_barrier_derivatives(d_a, d_hat, stiff, b_eps)
                loads = (-w_vt[act] * dphi).clamp_min(0.0)
                vt_sv = sv[act]
                vt_w = torch.cat((torch.ones((d_a.shape[0], 1), dtype=comp_dt, device=dev), -bary[act]), dim=-1)
                vt_n = r[act] / d_a.unsqueeze(-1)
                vt_l = loads

        ee_sv, ee_w, ee_n, ee_l = empty_i4, empty_f4, empty_f3, empty_f1
        if ee_a.numel() > 0:
            edges = self.edges.to(device=dev)
            sv = torch.stack((edges[ee_a, 0], edges[ee_a, 1], edges[ee_b, 0], edges[ee_b, 1]), dim=-1)
            xs = x_surf[sv]
            _reg, s_p, t_p, r, d2 = _classify_ee(xs[:, 0], xs[:, 1], xs[:, 2], xs[:, 3])
            d = torch.sqrt(d2.clamp_min(1e-30))
            act = (d < d_hat) & (d > 1e-12)
            if bool(act.any()):
                d_a = d[act]
                xs_a = xs[act]
                _phi, dphi, _d2phi = ipc_barrier_derivatives(d_a, d_hat, stiff, b_eps)
                m_val = torch.ones_like(d_a)
                if self.config.use_ee_mollifier:
                    ea = xs_a[:, 1] - xs_a[:, 0]
                    eb = xs_a[:, 3] - xs_a[:, 2]
                    c = torch.linalg.cross(ea, eb, dim=-1).square().sum(dim=-1)
                    ex = eps_x[act]
                    ratio = (c / ex.clamp_min(1e-30)).clamp(0.0, 1.0)
                    m_val = torch.where(c < ex, -ratio * ratio + 2.0 * ratio, torch.ones_like(ratio))
                loads = (-w_ee[act] * m_val * dphi).clamp_min(0.0)
                s_a, t_a = s_p[act], t_p[act]
                ee_sv = sv[act]
                ee_w = torch.stack((1.0 - s_a, s_a, -(1.0 - t_a), -t_a), dim=-1)
                ee_n = r[act] / d_a.unsqueeze(-1)
                ee_l = loads

        state = FrictionLagState(vt_sv, vt_w, vt_n, vt_l, ee_sv, ee_w, ee_n, ee_l)
        if candidates is None and x_lag_f64 is not None:
            self._lag_cache_x64 = x_lag_f64.clone()
            self._lag_cache_key = lag_key
            self._lag_cache_state_f64 = state
            if dt != torch.float64:
                return FrictionLagState(
                    vt_sv, vt_w.to(dtype=dt), vt_n.to(dtype=dt), vt_l.to(dtype=dt),
                    ee_sv, ee_w.to(dtype=dt), ee_n.to(dtype=dt), ee_l.to(dtype=dt),
                )
        return state

    def _scatter_stencils(
        self,
        stencil_verts: torch.Tensor,       # (M, 4) int64 surface vertex indices
        g_st: torch.Tensor,                # (M, 12) float stencil gradient
        h_st: torch.Tensor | None,         # (M, 12, 12) float stencil Hessian (optional)
        *,
        grad_out: torch.Tensor | None,
        hess6_out: torch.Tensor | None,
        abd_hess12_out: torch.Tensor | None,
        full_hess_out: torch.Tensor | None,
        edge_collector: list[torch.Tensor],
    ) -> None:
        """Pull back stencil gradients and 12x12 Hessians to global nodes & ABD 12x12 blocks."""
        m = int(stencil_verts.shape[0])
        if m == 0:
            return
        dt = g_st.dtype
        dev = g_st.device

        # Surface vertex -> global node mapping: (M, 4, 4)
        g_nodes = self._vert_global_nodes.to(device=dev)[stencil_verts]  # (M, 4, 4)
        w_all = (
            self._vert_weights_f64 if dt == torch.float64 else self._vert_weights_f32
        ).to(device=dev, dtype=dt)[stencil_verts]  # (M, 4, 4)
        b_ids = self.surface_body_ids.to(device=dev)[stencil_verts]  # (M, 4)
        is_abd = b_ids >= 0

        # Active contact edges between slot 0 and slots 1..3 (or slots 0,1 and 2,3)
        # Connect first global node of each side for dynamic contact graph connectivity
        for s_i in (0, 1):
            for s_j in (1, 2, 3):
                if s_i == s_j:
                    continue
                n_i = g_nodes[:, s_i, 0]
                n_j = g_nodes[:, s_j, 0]
                diff = n_i != n_j
                if bool(diff.any()):
                    edge_collector.append(torch.stack((n_i[diff], n_j[diff]), dim=1))

        # 1. Exact gradient pullback: g_global[g_nodes[m, c, a]] += w_all[m, c, a] * g_st[m, c]
        if grad_out is not None:
            g43 = g_st.reshape(m, 4, 3)
            # (M, 4, 4, 3)
            contrib = w_all.unsqueeze(-1) * g43.unsqueeze(2)
            mask = w_all != 0.0
            if bool(mask.any()):
                grad_out.index_add_(0, g_nodes[mask], contrib[mask])

        if h_st is None:
            return

        h4343 = h_st.reshape(m, 4, 3, 4, 3)

        # 2. Full 12x12 ABD contact torque Hessian blocks:
        #    H_abd[b][a, :, a', :] += sum_{c, c' in b} w[c, a] * w[c', a'] * H_st[c, :, c', :]
        #    Notice this includes BOTH c == c' AND intra-body cross-vertex terms c != c'!
        if abd_hess12_out is not None and self.num_abd_bodies > 0:
            # For each pair of stencil slots (c, c') belonging to the same ABD body b
            for c in range(4):
                for cp in range(4):
                    same_b = is_abd[:, c] & (b_ids[:, c] == b_ids[:, cp])
                    if not bool(same_b.any()):
                        continue
                    b_sel = b_ids[same_b, c]
                    wc = w_all[same_b, c]     # (K, 4)
                    wcp = w_all[same_b, cp]   # (K, 4)
                    h_blk = h4343[same_b, c, :, cp, :]  # (K, 3, 3)
                    # (K, 4, 4) outer product of weights x (K, 3, 3) -> (K, 12, 12)
                    ww = wc[:, :, None] * wcp[:, None, :]  # (K, 4, 4)
                    contrib_12 = (
                        ww[:, :, None, :, None] * h_blk[:, None, :, None, :]
                    ).reshape(-1, 12, 12)
                    abd_hess12_out.index_add_(0, b_sel, contrib_12)

        # 3. 3x3 diagonal blocks hess6 for deformable vertices (ABD diagonal blocks are read from abd_hess12)
        if hess6_out is not None:
            for c in range(4):
                def_c = ~is_abd[:, c]
                if bool(def_c.any()):
                    n_sel = g_nodes[def_c, c, 0]
                    h_cc = h4343[def_c, c, :, c, :]  # (K, 3, 3)
                    hess6_out.index_add_(0, n_sel, pack_sym3x3(h_cc))
                # If abd_hess12_out was not provided, scatter ABD diagonal 3x3 blocks directly
                if abd_hess12_out is None and self.num_abd_bodies > 0:
                    for cp in range(4):
                        same_b = is_abd[:, c] & (b_ids[:, c] == b_ids[:, cp])
                        if not bool(same_b.any()):
                            continue
                        wc = w_all[same_b, c]
                        wcp = w_all[same_b, cp]
                        h_blk = h4343[same_b, c, :, cp, :]
                        # Diagonal node a == a': weight is wc[:, a] * wcp[:, a]
                        diag_w = wc * wcp  # (K, 4)
                        nodes_b = g_nodes[same_b, c]  # (K, 4)
                        h6_blk = pack_sym3x3(h_blk)  # (K, 6)
                        hess6_out.index_add_(
                            0,
                            nodes_b.reshape(-1),
                            (diag_w.unsqueeze(-1) * h6_blk.unsqueeze(1)).reshape(-1, 6),
                        )

        # 4. Optional full (3N, 3N) dense Hessian assembly (exact pullback across ALL node pairs)
        if full_hess_out is not None:
            for c in range(4):
                for cp in range(4):
                    h_blk = h4343[:, c, :, cp, :]  # (M, 3, 3)
                    for a in range(4):
                        wa = w_all[:, c, a]
                        na = g_nodes[:, c, a]
                        act_a = wa != 0.0
                        if not bool(act_a.any()):
                            continue
                        for ap in range(4):
                            wap = w_all[:, cp, ap]
                            act = act_a & (wap != 0.0)
                            if not bool(act.any()):
                                continue
                            nap = g_nodes[act, cp, ap]
                            na_s = na[act]
                            scale = (wa[act] * wap[act])[:, None, None]
                            blk = scale * h_blk[act]  # (K, 3, 3)
                            # Scatter 3x3 blocks into (N, 3, N, 3) view
                            n_tot = self.num_global_nodes
                            full_view = full_hess_out.reshape(n_tot, 3, n_tot, 3)
                            # Vectorized flat scatter
                            idx_pair = na_s * n_tot + nap
                            flat_view = full_view.permute(0, 2, 1, 3).reshape(n_tot * n_tot, 3, 3)
                            flat_view.index_add_(0, idx_pair, blk)
                            full_hess_out.copy_(
                                flat_view.reshape(n_tot, n_tot, 3, 3).permute(0, 2, 1, 3).reshape(3 * n_tot, 3 * n_tot)
                            )

    @torch.no_grad()
    def eval_all(
        self,
        x_global: torch.Tensor,
        x_prev_global: torch.Tensor | None = None,
        *,
        x_lag_global: torch.Tensor | None = None,
        candidates: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        friction_lag: FrictionLagState | None = None,
        need_grad: bool = True,
        need_hess: bool = True,
        need_full_hess: bool = False,
        project_spd: bool = True,
        want_active_edges: bool = True,
    ) -> SurfaceContactTerms:
        """Evaluate exact two-way C^2 VT+EE IPC (+ smooth friction) energy, grad, hess6 & 12x12 ABD blocks."""
        dt = x_global.dtype
        dev = x_global.device

        # Fused GPU Warp fast-path (exact float64 geometry/barrier/Schur-Hessian + zero-cuSOLVER PSD + fused scatter)
        if self.use_warp and dev.type == "cuda" and self.device.type == "cuda" and (not need_full_hess):
            ws = self._get_warp_workspace()
            x64 = x_global.detach().to(device=dev, dtype=torch.float64)
            x_surf64 = self.embed_surface(x64)
            mu = float(self.config.friction)
            eps_u = float(self.config.friction_eps) * self.dt

            lag_state: FrictionLagState | None = None
            disp_surf64: torch.Tensor | None = None
            x_prev64: torch.Tensor | None = None
            if mu > 0.0 and x_prev_global is not None:
                x_prev64 = x_prev_global.detach().to(device=dev, dtype=torch.float64)
                lag_state = friction_lag
                if lag_state is None:
                    x_lag = x_prev64 if x_lag_global is None else x_lag_global.detach().to(device=dev, dtype=torch.float64)
                    lag_state = self.build_friction_lag(x_lag, candidates=candidates)
                disp_surf64 = x_surf64 - self.embed_surface(x_prev64)

            if (not need_grad) and (not need_hess):
                e64 = ws.eval_energy_only(
                    x_surf64, disp_surf64, lag_state, mu, eps_u, candidates=candidates
                )
                return SurfaceContactTerms(
                    energy=e64.to(dtype=dt),
                    grad=None,
                    hess6=None,
                    abd_hess12=None,
                    active_edges=torch.empty((2, 0), dtype=torch.int64, device=dev),
                    active_vt_count=0,
                    active_ee_count=0,
                    full_hessian=None,
                )

            want_cp = (
                need_hess
                and candidates is None
                and friction_lag is None
                and x_lag_global is None
            )
            e64, g64, h64, abd12_64, active_edges, n_vt, n_ee, cp_tuple = ws.eval_full(
                x_surf64,
                disp_surf64,
                lag_state,
                mu=mu,
                eps_u=eps_u,
                need_grad=need_grad,
                need_hess=need_hess,
                project_spd=project_spd,
                spd_eps=float(self.config.spd_eps),
                fast_f32_spd=(dt == torch.float32),
                want_contact_pack=want_cp,
                want_active_edges=want_active_edges,
                candidates=candidates,
            )

            # Vectorized ABD diagonal 3x3 blocks from exact assembled abd_hess12 -> hess6
            if h64 is not None and abd12_64 is not None and self.num_abd_bodies > 0:
                b_cnt = self.num_abd_bodies
                h12_43 = abd12_64.reshape(b_cnt, 4, 3, 4, 3)
                # diagonal(dim1=1, dim2=3) -> (B, 3, 3, 4) -> permute(0, 3, 1, 2) -> (B, 4, 3, 3)
                diag_blk = torch.diagonal(h12_43, dim1=1, dim2=3).permute(0, 3, 1, 2).reshape(b_cnt * 4, 3, 3)
                sl_abd = slice(self.abd_offset, self.abd_offset + b_cnt * 4)
                h64[sl_abd] = h64[sl_abd] + pack_sym3x3(diag_blk)

            if want_cp and cp_tuple is not None:
                x_key = (int(x_global.data_ptr()), int(getattr(x_global, "_version", -1)), tuple(x_global.shape))
                xp_key = (
                    None
                    if x_prev_global is None
                    else (int(x_prev_global.data_ptr()), int(getattr(x_prev_global, "_version", -1)), tuple(x_prev_global.shape))
                )
                self._last_cp_cache = (
                    x64.clone(),
                    None if x_prev64 is None else x_prev64.clone(),
                    cp_tuple[0],
                    cp_tuple[1],
                    cp_tuple[2],
                )
                self._last_cp_cache_keys = (x_key, xp_key)

            return SurfaceContactTerms(
                energy=e64.to(dtype=dt),
                grad=None if g64 is None else g64.to(dtype=dt),
                hess6=None if h64 is None else h64.to(dtype=dt),
                abd_hess12=None if abd12_64 is None else abd12_64.to(dtype=dt),
                active_edges=active_edges,
                active_vt_count=n_vt,
                active_ee_count=n_ee,
                full_hessian=None,
            )

        x_surf = self.embed_surface(x_global)

        energy = x_global.new_zeros(())
        grad = x_global.new_zeros((self.num_global_nodes, 3)) if need_grad else None
        hess6 = x_global.new_zeros((self.num_global_nodes, 6)) if need_hess else None
        abd_hess12 = (
            x_global.new_zeros((self.num_abd_bodies, 12, 12))
            if (need_hess and self.num_abd_bodies > 0)
            else None
        )
        full_hess = (
            x_global.new_zeros((3 * self.num_global_nodes, 3 * self.num_global_nodes))
            if need_full_hess
            else None
        )
        edge_collector: list[torch.Tensor] = []

        vt_v, vt_f, ee_a, ee_b = self.detect_candidates(x_surf) if candidates is None else candidates
        w_vt, w_ee, eps_x = self._pair_weights(vt_v, vt_f, ee_a, ee_b, dt, dev)
        d_hat = float(self.config.d_hat)
        stiff = float(self.config.stiffness)
        b_eps = float(self.config.barrier_eps)
        want_h = need_hess or need_full_hess

        active_vt = 0
        if vt_v.numel() > 0:
            faces = self.faces.to(device=dev)
            sv = torch.stack((vt_v, faces[vt_f, 0], faces[vt_f, 1], faces[vt_f, 2]), dim=-1)
            xs = x_surf[sv]
            reg, bary, r, d2 = _classify_vt(xs[:, 0], xs[:, 1], xs[:, 2], xs[:, 3])
            d = torch.sqrt(d2.clamp_min(1e-30))
            act = d < d_hat
            if bool(act.any()):
                active_vt = int(act.sum().item())
                sv_a = sv[act]
                xs_a = xs[act]
                d_a = d[act]
                w_a = w_vt[act]
                phi, dphi, d2phi = ipc_barrier_derivatives(d_a, d_hat, stiff, b_eps)
                energy = energy + (w_a * phi).sum()
                if need_grad or want_h:
                    grad_s, hess_s = _vt_stencil_d2_derivatives(xs_a, reg[act], bary[act], r[act])
                    psi1 = dphi / (2.0 * d_a)
                    g_st = (w_a * psi1).unsqueeze(-1) * grad_s
                    h_st = None
                    if want_h:
                        psi2 = (d2phi - dphi / d_a) / (4.0 * d_a * d_a)
                        h_st = (w_a * psi2)[:, None, None] * (
                            grad_s.unsqueeze(-1) * grad_s.unsqueeze(-2)
                        ) + (w_a * psi1)[:, None, None] * hess_s
                        if project_spd:
                            h_st = _spd_project_batch(h_st, eps=self.config.spd_eps)
                    self._scatter_stencils(
                        sv_a, g_st, h_st,
                        grad_out=grad, hess6_out=hess6, abd_hess12_out=abd_hess12,
                        full_hess_out=full_hess, edge_collector=edge_collector,
                    )

        active_ee = 0
        if ee_a.numel() > 0:
            edges = self.edges.to(device=dev)
            sv = torch.stack((edges[ee_a, 0], edges[ee_a, 1], edges[ee_b, 0], edges[ee_b, 1]), dim=-1)
            xs = x_surf[sv]
            reg, s_p, t_p, r, d2 = _classify_ee(xs[:, 0], xs[:, 1], xs[:, 2], xs[:, 3])
            d = torch.sqrt(d2.clamp_min(1e-30))
            act = d < d_hat
            if bool(act.any()):
                active_ee = int(act.sum().item())
                sv_a = sv[act]
                xs_a = xs[act]
                d_a = d[act]
                w_a = w_ee[act]
                phi, dphi, d2phi = ipc_barrier_derivatives(d_a, d_hat, stiff, b_eps)
                if self.config.use_ee_mollifier:
                    m_val, g_m, h_m = _ee_mollifier_derivatives(xs_a, eps_x[act])
                else:
                    m_val = torch.ones_like(d_a)
                    g_m = torch.zeros((d_a.shape[0], 12), dtype=dt, device=dev)
                    h_m = torch.zeros((d_a.shape[0], 12, 12), dtype=dt, device=dev)
                energy = energy + (w_a * m_val * phi).sum()
                if need_grad or want_h:
                    grad_s, hess_s = _ee_stencil_d2_derivatives(xs_a, reg[act], s_p[act], t_p[act], r[act])
                    psi1 = dphi / (2.0 * d_a)
                    g_phi = psi1.unsqueeze(-1) * grad_s
                    g_st = w_a.unsqueeze(-1) * (m_val.unsqueeze(-1) * g_phi + phi.unsqueeze(-1) * g_m)
                    h_st = None
                    if want_h:
                        psi2 = (d2phi - dphi / d_a) / (4.0 * d_a * d_a)
                        h_phi = psi2[:, None, None] * (
                            grad_s.unsqueeze(-1) * grad_s.unsqueeze(-2)
                        ) + psi1[:, None, None] * hess_s
                        cross_gm = g_m.unsqueeze(-1) * g_phi.unsqueeze(-2)
                        h_st = w_a[:, None, None] * (
                            m_val[:, None, None] * h_phi
                            + cross_gm + cross_gm.transpose(-1, -2)
                            + phi[:, None, None] * h_m
                        )
                        if project_spd:
                            h_st = _spd_project_batch(h_st, eps=self.config.spd_eps)
                    self._scatter_stencils(
                        sv_a, g_st, h_st,
                        grad_out=grad, hess6_out=hess6, abd_hess12_out=abd_hess12,
                        full_hess_out=full_hess, edge_collector=edge_collector,
                    )

        # Smooth Coulomb friction (strictly C^2 convex in x_global given lagged normal loads)
        mu = float(self.config.friction)
        if mu > 0.0 and x_prev_global is not None:
            lag_state = friction_lag
            if lag_state is None:
                x_lag = x_prev_global if x_lag_global is None else x_lag_global
                lag_state = self.build_friction_lag(x_lag, candidates=candidates)
            x_prev_surf = self.embed_surface(x_prev_global.to(dtype=dt, device=dev))
            disp_surf = x_surf - x_prev_surf
            eps_u = float(self.config.friction_eps) * self.dt
            for sv_f, w_f, n_f, load_f in (
                (lag_state.vt_stencil_verts, lag_state.vt_weights, lag_state.vt_normals, lag_state.vt_loads),
                (lag_state.ee_stencil_verts, lag_state.ee_weights, lag_state.ee_normals, lag_state.ee_loads),
            ):
                if sv_f.numel() == 0:
                    continue
                sv_f = sv_f.to(device=dev)
                w_f = w_f.to(device=dev, dtype=dt)
                n_f = n_f.to(device=dev, dtype=dt)
                f_lim = mu * load_f.to(device=dev, dtype=dt)
                du = (w_f.unsqueeze(-1) * disp_surf[sv_f]).sum(dim=1)  # (M, 3)
                u_t = du - (du * n_f).sum(dim=-1, keepdim=True) * n_f
                e_f, g_u, h_u = friction_potential_derivatives(u_t, n_f, f_lim, eps_u)
                energy = energy + e_f.sum()
                if need_grad or want_h:
                    g_st = (w_f.unsqueeze(-1) * g_u.unsqueeze(1)).reshape(-1, 12)
                    h_st = None
                    if want_h:
                        ww = w_f.unsqueeze(-1) * w_f.unsqueeze(-2)  # (M, 4, 4)
                        h_st = (
                            ww[:, :, None, :, None] * h_u[:, None, :, None, :]
                        ).reshape(-1, 12, 12)
                    self._scatter_stencils(
                        sv_f, g_st, h_st,
                        grad_out=grad, hess6_out=hess6, abd_hess12_out=abd_hess12,
                        full_hess_out=full_hess, edge_collector=edge_collector,
                    )

        # Populate ABD diagonal 3x3 blocks in hess6 directly from exact assembled abd_hess12
        if hess6 is not None and abd_hess12 is not None and self.num_abd_bodies > 0:
            h12_43 = abd_hess12.reshape(self.num_abd_bodies, 4, 3, 4, 3)
            for a in range(4):
                diag_blk = h12_43[:, a, :, a, :]  # (B, 3, 3)
                node_ids = self.abd_offset + torch.arange(self.num_abd_bodies, device=dev, dtype=torch.int64) * 4 + a
                hess6.index_add_(0, node_ids, pack_sym3x3(diag_blk))

        if edge_collector:
            all_edges = torch.cat(edge_collector, dim=0)
            lo = torch.minimum(all_edges[:, 0], all_edges[:, 1])
            hi = torch.maximum(all_edges[:, 0], all_edges[:, 1])
            active_edges = torch.unique(torch.stack((lo, hi), dim=1), dim=0).T.contiguous()
        else:
            active_edges = torch.empty((2, 0), dtype=torch.int64, device=dev)

        return SurfaceContactTerms(
            energy=energy,
            grad=grad,
            hess6=hess6,
            abd_hess12=abd_hess12,
            active_edges=active_edges,
            active_vt_count=active_vt,
            active_ee_count=active_ee,
            full_hessian=full_hess,
        )

    def energy_f64(
        self,
        x_global: torch.Tensor,
        x_prev_global: torch.Tensor | None = None,
        *,
        x_lag_global: torch.Tensor | None = None,
        candidates: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        friction_lag: FrictionLagState | None = None,
    ) -> torch.Tensor:
        """Differentiable float64 surface IPC + friction potential (exact for ``autograd`` & ``torch.func.hessian``)."""
        x64 = x_global.to(dtype=torch.float64)
        dev = x64.device
        x_surf = self.embed_surface(x64)
        x_surf_det = x_surf.detach()

        vt_v, vt_f, ee_a, ee_b = (
            self.detect_candidates(x_surf_det) if candidates is None else candidates
        )
        w_vt, w_ee, eps_x = self._pair_weights(vt_v, vt_f, ee_a, ee_b, torch.float64, dev)
        d_hat = float(self.config.d_hat)
        stiff = float(self.config.stiffness)
        b_eps = float(self.config.barrier_eps)
        total = x64.new_zeros(())

        # Differentiable VT distance per exact Voronoi region
        if vt_v.numel() > 0:
            faces = self.faces.to(device=dev)
            sv = torch.stack((vt_v, faces[vt_f, 0], faces[vt_f, 1], faces[vt_f, 2]), dim=-1)
            with torch.no_grad():
                xs_det = x_surf_det[sv]
                reg, _bary, _r, d2_det = _classify_vt(xs_det[:, 0], xs_det[:, 1], xs_det[:, 2], xs_det[:, 3])
                act = d2_det < d_hat * d_hat
            if bool(act.any()):
                sv_a = sv[act]
                reg_a = reg[act]
                w_a = w_vt[act]
                xs = x_surf[sv_a]
                p, a, b, c = xs[:, 0], xs[:, 1], xs[:, 2], xs[:, 3]

                # Compute exact smooth squared distance for each Voronoi region
                s_v0 = (p - a).square().sum(dim=-1)
                s_v1 = (p - b).square().sum(dim=-1)
                s_v2 = (p - c).square().sum(dim=-1)

                def _pe_d2(pt, e0, e1):
                    e = e1 - e0
                    u = pt - e0
                    cr = torch.linalg.cross(u, e, dim=-1)
                    return (cr * cr).sum(dim=-1) / (e * e).sum(dim=-1).clamp_min(1e-30)

                s_e3 = _pe_d2(p, a, b)
                s_e4 = _pe_d2(p, a, c)
                s_e5 = _pe_d2(p, b, c)

                n_tri = torch.linalg.cross(b - a, c - a, dim=-1)
                num_pt = ((p - a) * n_tri).sum(dim=-1)
                s_f6 = (num_pt * num_pt) / (n_tri * n_tri).sum(dim=-1).clamp_min(1e-30)

                d2 = torch.where(
                    reg_a == 0, s_v0,
                    torch.where(
                        reg_a == 1, s_v1,
                        torch.where(
                            reg_a == 2, s_v2,
                            torch.where(
                                reg_a == 3, s_e3,
                                torch.where(
                                    reg_a == 4, s_e4,
                                    torch.where(reg_a == 5, s_e5, s_f6),
                                ),
                            ),
                        ),
                    ),
                )
                d = torch.sqrt(d2.clamp_min(1e-30))
                phi, _, _ = ipc_barrier_derivatives(d, d_hat, stiff, b_eps)
                total = total + (w_a * phi).sum()

        # Differentiable EE distance per exact Voronoi region (+ mollifier)
        if ee_a.numel() > 0:
            edges = self.edges.to(device=dev)
            sv = torch.stack((edges[ee_a, 0], edges[ee_a, 1], edges[ee_b, 0], edges[ee_b, 1]), dim=-1)
            with torch.no_grad():
                xs_det = x_surf_det[sv]
                reg, _s, _t, _r, d2_det = _classify_ee(xs_det[:, 0], xs_det[:, 1], xs_det[:, 2], xs_det[:, 3])
                act = d2_det < d_hat * d_hat
            if bool(act.any()):
                sv_a = sv[act]
                reg_a = reg[act]
                w_a = w_ee[act]
                ex_a = eps_x[act]
                xs = x_surf[sv_a]
                a0, a1, b0, b1 = xs[:, 0], xs[:, 1], xs[:, 2], xs[:, 3]

                def _pe_d2(pt, e0, e1):
                    e = e1 - e0
                    u = pt - e0
                    cr = torch.linalg.cross(u, e, dim=-1)
                    return (cr * cr).sum(dim=-1) / (e * e).sum(dim=-1).clamp_min(1e-30)

                s0 = (a0 - b0).square().sum(dim=-1)
                s1 = (a0 - b1).square().sum(dim=-1)
                s2 = (a1 - b0).square().sum(dim=-1)
                s3 = (a1 - b1).square().sum(dim=-1)
                s4 = _pe_d2(a0, b0, b1)
                s5 = _pe_d2(a1, b0, b1)
                s6 = _pe_d2(b0, a0, a1)
                s7 = _pe_d2(b1, a0, a1)

                cr_ab = torch.linalg.cross(a1 - a0, b1 - b0, dim=-1)
                c_sq = (cr_ab * cr_ab).sum(dim=-1)
                num_ee = ((a0 - b0) * cr_ab).sum(dim=-1)
                s8 = (num_ee * num_ee) / c_sq.clamp_min(1e-30)

                d2 = torch.where(
                    reg_a == 0, s0,
                    torch.where(
                        reg_a == 1, s1,
                        torch.where(
                            reg_a == 2, s2,
                            torch.where(
                                reg_a == 3, s3,
                                torch.where(
                                    reg_a == 4, s4,
                                    torch.where(
                                        reg_a == 5, s5,
                                        torch.where(
                                            reg_a == 6, s6,
                                            torch.where(reg_a == 7, s7, s8),
                                        ),
                                    ),
                                ),
                            ),
                        ),
                    ),
                )
                d = torch.sqrt(d2.clamp_min(1e-30))
                phi, _, _ = ipc_barrier_derivatives(d, d_hat, stiff, b_eps)
                if self.config.use_ee_mollifier:
                    ratio = c_sq / ex_a.clamp_min(1e-30)
                    m_val = torch.where(c_sq < ex_a, -ratio * ratio + 2.0 * ratio, torch.ones_like(ratio))
                else:
                    m_val = torch.ones_like(d)
                total = total + (w_a * m_val * phi).sum()

        # Differentiable C^2 smooth Coulomb friction
        mu = float(self.config.friction)
        if mu > 0.0 and x_prev_global is not None:
            lag_state = friction_lag
            if lag_state is None:
                x_lag = x_prev_global.detach() if x_lag_global is None else x_lag_global.detach()
                lag_state = self.build_friction_lag(x_lag.to(dtype=torch.float64), candidates=candidates)
            x_prev_surf = self.embed_surface(x_prev_global.detach().to(dtype=torch.float64, device=dev))
            disp_surf = x_surf - x_prev_surf
            eps_u = max(float(self.config.friction_eps) * self.dt, 1e-12)
            for sv_f, w_f, n_f, load_f in (
                (lag_state.vt_stencil_verts, lag_state.vt_weights, lag_state.vt_normals, lag_state.vt_loads),
                (lag_state.ee_stencil_verts, lag_state.ee_weights, lag_state.ee_normals, lag_state.ee_loads),
            ):
                if sv_f.numel() == 0:
                    continue
                sv_f = sv_f.to(device=dev)
                w_f = w_f.to(device=dev, dtype=torch.float64)
                n_f = n_f.to(device=dev, dtype=torch.float64)
                f_lim = mu * load_f.to(device=dev, dtype=torch.float64)
                du = (w_f.unsqueeze(-1) * disp_surf[sv_f]).sum(dim=1)
                u_t = du - (du * n_f).sum(dim=-1, keepdim=True) * n_f
                xi2 = (u_t * u_t).sum(dim=-1)
                # Safe sqrt for 2nd-order autograd at xi == 0
                in_stick_det = xi2.detach() < eps_u * eps_u
                pos_det = xi2.detach() > 1e-30
                xi_safe = torch.sqrt(torch.where(pos_det, xi2, torch.ones_like(xi2)))
                xi = torch.where(pos_det, xi_safe, torch.zeros_like(xi_safe))
                e_stick = f_lim * (xi2 / eps_u - (xi2 * xi) / (3.0 * eps_u * eps_u))
                e_slip = f_lim * (xi - eps_u / 3.0)
                total = total + torch.where(in_stick_det, e_stick, e_slip).sum()

        return total


__all__ = [
    "ABDSurfaceMesh",
    "FrictionLagState",
    "SurfaceContactTerms",
    "SurfaceIPCConfig",
    "UnifiedSurfaceIPC",
    "compute_surface_weights",
    "extract_tet_boundary_faces",
    "extract_unique_edges",
    "friction_potential_derivatives",
    "ipc_barrier_derivatives",
]
