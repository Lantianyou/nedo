"""Unified same-graph multi-physics coupling system (ABD + Tet + Cloth + Rod).

Combines any subset of the four physics families into a single unified vertex vector
``x = [q_abd; x_tet; x_cloth; x_rod]`` with:

- Zero family-ID leakage: the learned optimizer sees only unified graph topology,
  gradients, 3x3 SPD block-diagonal Hessians ``hess6``, and ``inertia_diag``.
- Exact cross-domain coupling potentials (ABD body-to-vertex ball joints, cross-domain
  vertex-to-vertex stitch/tether springs, and optional ground contact).
- Exact 3x3 block-diagonal SPD Hessians for every coupling term and subdomain.
- Unified reference L-BFGS solver on the exact coupled incremental potential for
  ground-truth ``rel_energy_gap`` benchmarking.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import triton
import triton.language as tl

from ..collision.dat import (
    RigidConsistentDAT,
    RigidDATResult,
    count_surface_edge_triangle_intersections,
)
from ..config import SolverConfig
from ..energy import Energy
from ..energy.cloth_hessian import cloth_block_hessian6
from ..energy.physical import _stretching_coefficients
from ..energy.tet_hessian import HeterogeneousTetSystem, solve_sym3x3, tet_deformation_det
from ..model import Model
from ..physics.abd import (
    ABDSystem,
    abd_graph_edges,
    abd_metrics,
    node_weights,
)
from ..physics.abd.surface_ipc import (
    ABDSurfaceMesh,
    SurfaceContactTerms,
    SurfaceIPCConfig,
    UnifiedSurfaceIPC,
    extract_tet_boundary_faces,
    extract_unique_edges,
)
from ..physics.rod import RodSystem, rod_metrics
from ..state import ContactPairs


@triton.jit
def _coupled_vs_spring_kernel(
    X, VA, VB, K_PTR, RL_PTR, GRAD, HESS6, E_PARTS, M,
    HAS_RL: tl.constexpr, NEED_E: tl.constexpr, NEED_G: tl.constexpr, NEED_H: tl.constexpr,
    ROWS: tl.constexpr,
):
    """Zero-atomic, 100% deterministic fused spring energy/grad/hess6 kernel for disjoint cross-domain springs."""
    pid = tl.program_id(0)
    idx = pid * ROWS + tl.arange(0, ROWS)
    valid = idx < M
    va = tl.load(VA + idx, valid, 0)
    vb = tl.load(VB + idx, valid, 0)
    k = tl.load(K_PTR + idx, valid, 0.0)

    dx = tl.load(X + va * 3 + 0, valid, 0.0) - tl.load(X + vb * 3 + 0, valid, 0.0)
    dy = tl.load(X + va * 3 + 1, valid, 0.0) - tl.load(X + vb * 3 + 1, valid, 0.0)
    dz = tl.load(X + va * 3 + 2, valid, 0.0) - tl.load(X + vb * 3 + 2, valid, 0.0)

    if HAS_RL:
        rl = tl.load(RL_PTR + idx, valid, 0.0)
        dist = tl.maximum(tl.sqrt(dx * dx + dy * dy + dz * dz), 1e-8)
        stretch = dist - rl
        inv_d = 1.0 / dist
        nx = dx * inv_d
        ny = dy * inv_d
        nz = dz * inv_d
        if NEED_E:
            tl.store(E_PARTS + pid, tl.sum(tl.where(valid, 0.5 * k * stretch * stretch, 0.0), 0))
        if NEED_G:
            ks = k * stretch
            fx = ks * nx
            fy = ks * ny
            fz = ks * nz
            tl.store(GRAD + va * 3 + 0, tl.load(GRAD + va * 3 + 0, valid, 0.0) + fx, valid)
            tl.store(GRAD + va * 3 + 1, tl.load(GRAD + va * 3 + 1, valid, 0.0) + fy, valid)
            tl.store(GRAD + va * 3 + 2, tl.load(GRAD + va * 3 + 2, valid, 0.0) + fz, valid)
            tl.store(GRAD + vb * 3 + 0, tl.load(GRAD + vb * 3 + 0, valid, 0.0) - fx, valid)
            tl.store(GRAD + vb * 3 + 1, tl.load(GRAD + vb * 3 + 1, valid, 0.0) - fy, valid)
            tl.store(GRAD + vb * 3 + 2, tl.load(GRAD + vb * 3 + 2, valid, 0.0) - fz, valid)
        if NEED_H:
            geo = k * tl.maximum(stretch * inv_d, 0.0)
            k_n = tl.maximum(k - geo, 0.0)
            h0 = geo + k_n * nx * nx
            h1 = geo + k_n * ny * ny
            h2 = geo + k_n * nz * nz
            h3 = k_n * nx * ny
            h4 = k_n * nx * nz
            h5 = k_n * ny * nz
            tl.store(HESS6 + va * 6 + 0, tl.load(HESS6 + va * 6 + 0, valid, 0.0) + h0, valid)
            tl.store(HESS6 + va * 6 + 1, tl.load(HESS6 + va * 6 + 1, valid, 0.0) + h1, valid)
            tl.store(HESS6 + va * 6 + 2, tl.load(HESS6 + va * 6 + 2, valid, 0.0) + h2, valid)
            tl.store(HESS6 + va * 6 + 3, tl.load(HESS6 + va * 6 + 3, valid, 0.0) + h3, valid)
            tl.store(HESS6 + va * 6 + 4, tl.load(HESS6 + va * 6 + 4, valid, 0.0) + h4, valid)
            tl.store(HESS6 + va * 6 + 5, tl.load(HESS6 + va * 6 + 5, valid, 0.0) + h5, valid)
            tl.store(HESS6 + vb * 6 + 0, tl.load(HESS6 + vb * 6 + 0, valid, 0.0) + h0, valid)
            tl.store(HESS6 + vb * 6 + 1, tl.load(HESS6 + vb * 6 + 1, valid, 0.0) + h1, valid)
            tl.store(HESS6 + vb * 6 + 2, tl.load(HESS6 + vb * 6 + 2, valid, 0.0) + h2, valid)
            tl.store(HESS6 + vb * 6 + 3, tl.load(HESS6 + vb * 6 + 3, valid, 0.0) + h3, valid)
            tl.store(HESS6 + vb * 6 + 4, tl.load(HESS6 + vb * 6 + 4, valid, 0.0) + h4, valid)
            tl.store(HESS6 + vb * 6 + 5, tl.load(HESS6 + vb * 6 + 5, valid, 0.0) + h5, valid)
    else:
        if NEED_E:
            tl.store(E_PARTS + pid, tl.sum(tl.where(valid, 0.5 * k * (dx * dx + dy * dy + dz * dz), 0.0), 0))
        if NEED_G:
            fx = k * dx
            fy = k * dy
            fz = k * dz
            tl.store(GRAD + va * 3 + 0, tl.load(GRAD + va * 3 + 0, valid, 0.0) + fx, valid)
            tl.store(GRAD + va * 3 + 1, tl.load(GRAD + va * 3 + 1, valid, 0.0) + fy, valid)
            tl.store(GRAD + va * 3 + 2, tl.load(GRAD + va * 3 + 2, valid, 0.0) + fz, valid)
            tl.store(GRAD + vb * 3 + 0, tl.load(GRAD + vb * 3 + 0, valid, 0.0) - fx, valid)
            tl.store(GRAD + vb * 3 + 1, tl.load(GRAD + vb * 3 + 1, valid, 0.0) - fy, valid)
            tl.store(GRAD + vb * 3 + 2, tl.load(GRAD + vb * 3 + 2, valid, 0.0) - fz, valid)
        if NEED_H:
            tl.store(HESS6 + va * 6 + 0, tl.load(HESS6 + va * 6 + 0, valid, 0.0) + k, valid)
            tl.store(HESS6 + va * 6 + 1, tl.load(HESS6 + va * 6 + 1, valid, 0.0) + k, valid)
            tl.store(HESS6 + va * 6 + 2, tl.load(HESS6 + va * 6 + 2, valid, 0.0) + k, valid)
            tl.store(HESS6 + vb * 6 + 0, tl.load(HESS6 + vb * 6 + 0, valid, 0.0) + k, valid)
            tl.store(HESS6 + vb * 6 + 1, tl.load(HESS6 + vb * 6 + 1, valid, 0.0) + k, valid)
            tl.store(HESS6 + vb * 6 + 2, tl.load(HESS6 + vb * 6 + 2, valid, 0.0) + k, valid)


@dataclass(frozen=True)
class BodyVertexCoupling:
    """Bilateral ball-joint spring tying an ABD body local point to a global vertex index."""

    body_idx: torch.Tensor    # (C,) int64 local ABD body index in [0, num_bodies)
    local_a: torch.Tensor     # (C, 3) float32 local anchor in body coordinates
    vertex_idx: torch.Tensor  # (C,) int64 global node index in [0, num_nodes)
    stiffness: torch.Tensor   # (C,) float32 spring stiffness


@dataclass(frozen=True)
class VertexSpringCoupling:
    """Bilateral spring tying two global vertices across (or within) physics subdomains."""

    vertex_a: torch.Tensor     # (S,) int64 global node index
    vertex_b: torch.Tensor     # (S,) int64 global node index
    stiffness: torch.Tensor    # (S,) float32 spring stiffness
    rest_length: torch.Tensor | None = None  # (S,) float32 optional nonzero rest length


@dataclass(frozen=True)
class SubdomainSlice:
    """Contiguous index span of one physics subdomain inside the unified node vector."""

    family: str
    start: int
    stop: int

    @property
    def count(self) -> int:
        return self.stop - self.start

    @property
    def sl(self) -> slice:
        return slice(self.start, self.stop)


def _unique_undirected_edges(edge_tensors: list[torch.Tensor], device: torch.device) -> torch.Tensor:
    """Concatenate ``(E, 2)`` or ``(2, E)`` edge lists into deduplicated undirected ``(2, E_u)`` edges."""
    parts: list[torch.Tensor] = []
    for e in edge_tensors:
        if e is None or e.numel() == 0:
            continue
        t = e.to(device=device, dtype=torch.int64)
        if t.ndim != 2:
            raise ValueError(f"expected 2D edge tensor, got shape {tuple(t.shape)}")
        if t.shape[1] != 2 and t.shape[0] == 2:
            t = t.T
        t = t[t[:, 0] != t[:, 1]]
        if t.numel() > 0:
            lo = torch.minimum(t[:, 0], t[:, 1])
            hi = torch.maximum(t[:, 0], t[:, 1])
            parts.append(torch.stack((lo, hi), dim=1))
    if not parts:
        return torch.empty((2, 0), dtype=torch.int64, device=device)
    merged = torch.unique(torch.cat(parts, dim=0), dim=0)
    return merged.T.contiguous()


def _cloth_energy_f64(
    model: Model,
    x: torch.Tensor,
    inertial: torch.Tensor,
    ground_y: float | None,
    ground_k: float,
) -> torch.Tensor:
    """Exact float64 differentiable cloth incremental potential (inertia + gravity + stretch + bend + ground).

    Mirrors ``src/nedo/energy/kernels.py`` (stretching, bending, vertex inertia/gravity) and
    ``CoupledSystem`` cubic ground penalty in float64 with smooth guards for second-order autograd.
    """
    dt = float(model.config.dt)
    gravity = float(model.config.gravity)
    mass = model.vertex_mass.to(device=x.device, dtype=torch.float64)
    diff = x - inertial
    energy = (0.5 / (dt * dt)) * (mass[:, None] * diff.square()).sum() + (gravity * mass * x[:, 1]).sum()

    # Triangle stretching (matches kernels.py:stretching with C^1 extension below det=1e-20)
    faces = model.faces.to(device=x.device, dtype=torch.long)
    if faces.numel() > 0:
        dm = model.dm_inverse.to(device=x.device, dtype=torch.float64)
        area = model.face_area.to(device=x.device, dtype=torch.float64)
        mu = float(model.material.tri_ke)
        bulk, slope = _stretching_coefficients(model.material)
        a = x[faces[:, 1]] - x[faces[:, 0]]
        b = x[faces[:, 2]] - x[faces[:, 0]]
        f0 = a * dm[:, 0, 0:1] + b * dm[:, 1, 0:1]
        f1 = a * dm[:, 0, 1:2] + b * dm[:, 1, 1:2]
        cross = torch.linalg.cross(f0, f1, dim=-1)
        det = (cross * cross).sum(dim=-1)
        det_safe = det.clamp_min(1e-20)
        ratio = torch.sqrt(det_safe)
        inv = (f0 * f0).sum(dim=-1) + (f1 * f1).sum(dim=-1)
        density = 0.5 * mu * (inv - 2.0 * ratio) + 0.5 * bulk * (ratio - 1.0).square()
        density = torch.where(det < 1e-20, density + slope * (det - 1e-20), density)
        energy = energy + (area * density).sum()

    # Dihedral hinge bending (matches kernels.py:bending)
    hinges = model.bending_indices.to(device=x.device, dtype=torch.long)
    if hinges.numel() > 0:
        weight = model.bending_weight.to(device=x.device, dtype=torch.float64)
        x0, x1, x2, x3 = x[hinges[:, 0]], x[hinges[:, 1]], x[hinges[:, 2]], x[hinges[:, 3]]
        a, b, c, d = x2 - x0, x3 - x0, x3 - x1, x2 - x1
        first = torch.linalg.cross(a, b, dim=-1)
        second = torch.linalg.cross(c, d, dim=-1)
        edge = x3 - x2
        al2 = (first * first).sum(dim=-1)
        bl2 = (second * second).sum(dim=-1)
        el2 = (edge * edge).sum(dim=-1)
        valid = (al2 >= 1e-12) & (bl2 >= 1e-12) & (el2 >= 1e-12)
        al = torch.sqrt(torch.where(valid, al2, torch.ones_like(al2)))
        bl = torch.sqrt(torch.where(valid, bl2, torch.ones_like(bl2)))
        el = torch.sqrt(torch.where(valid, el2, torch.ones_like(el2)))
        n1 = first / al[:, None]
        n2 = second / bl[:, None]
        tangent = edge / el[:, None]
        cross = torch.linalg.cross(n1, n2, dim=-1)
        cosine = (n1 * n2).sum(dim=-1)
        sine = (tangent * cross).sum(dim=-1)
        # Safe atan2 input on invalid hinges so 2nd-order autograd never sees (0, 0)
        safe_cos = torch.where(valid, cosine, torch.ones_like(cosine))
        safe_sin = torch.where(valid, sine, torch.zeros_like(sine))
        angle = torch.atan2(safe_sin, safe_cos)
        energy = energy + torch.where(valid, 0.5 * weight * angle.square(), torch.zeros_like(angle)).sum()

    if ground_y is not None and ground_k > 0.0:
        gap = x[:, 1] - float(ground_y)
        pen = (0.002 - gap).clamp_min(0.0)
        energy = energy + (float(ground_k) / 3.0 * pen.pow(3)).sum()
    return energy


def _tet_energy_f64(
    tet: HeterogeneousTetSystem,
    x: torch.Tensor,
    inertial: torch.Tensor,
    current: torch.Tensor,
) -> torch.Tensor:
    """Exact float64 differentiable Stable Neo-Hookean + inertia + gravity + ground/friction potential."""
    dt = float(tet.dt)
    mass = tet.vertex_mass.to(device=x.device, dtype=torch.float64)
    w_inert = mass / (dt * dt)
    diff = x - inertial
    energy = 0.5 * (w_inert[:, None] * diff.square()).sum() + (mass * float(tet.gravity) * x[:, 1]).sum()

    if tet.has_ground and float(tet.ground_k) > 0.0:
        pen = (float(tet.ground_radius) - (x[:, 1] - float(tet.ground_y))).clamp_min(0.0)
        load = float(tet.ground_k) * pen * pen
        energy = energy + (load * pen / 3.0).sum()
        if float(tet.friction) > 0.0:
            rel_x = x[:, 0] - current[:, 0]
            rel_z = x[:, 2] - current[:, 2]
            norm2 = rel_x * rel_x + rel_z * rel_z
            eps = float(tet.friction_eps) * dt
            f_lim = float(tet.friction) * load
            in_stick = (eps > 0.0) & (norm2 < eps * eps)
            in_slip = (~in_stick) & (norm2 > 1e-24)
            norm = torch.sqrt(torch.where(in_slip, norm2, torch.ones_like(norm2)))
            e_fric = torch.zeros_like(norm2)
            if eps > 0.0:
                e_fric = torch.where(in_stick, f_lim * (0.5 * norm2 / eps), e_fric)
            e_fric = torch.where(in_slip, f_lim * (norm - 0.5 * eps), e_fric)
            energy = energy + e_fric.sum()

    tets = tet.tets.to(device=x.device, dtype=torch.long)
    dm_inv = tet.dm_inv.to(device=x.device, dtype=torch.float64)
    vol = tet.volume.to(device=x.device, dtype=torch.float64)
    mu = tet.tet_mu.to(device=x.device, dtype=torch.float64)
    lam = tet.tet_lam.to(device=x.device, dtype=torch.float64)
    i, j, k, l = tets[:, 0], tets[:, 1], tets[:, 2], tets[:, 3]
    ds = torch.stack((x[j] - x[i], x[k] - x[i], x[l] - x[i]), dim=-1)
    f = ds @ dm_inv
    c0 = torch.linalg.cross(f[:, :, 1], f[:, :, 2], dim=-1)
    det_f = (f[:, :, 0] * c0).sum(dim=-1)
    alpha = 1.0 + mu / lam
    stretch = det_f - alpha
    inv_c = (f * f).sum(dim=(-2, -1))
    energy = energy + (vol * (0.5 * mu * (inv_c - 3.0) + 0.5 * lam * stretch.square() - 0.5 * mu * mu / lam)).sum()
    return energy


def _rod_energy_f64(rod: RodSystem, x: torch.Tensor, inertial: torch.Tensor) -> torch.Tensor:
    """Exact float64 differentiable rod stretch + bending + inertia + gravity + ground potential."""
    dt = float(rod.dt)
    mass = rod.vertex_mass.to(device=x.device, dtype=torch.float64)
    diff = x - inertial
    energy = (0.5 / (dt * dt)) * (mass[:, None] * diff.square()).sum() + (mass * float(rod.gravity) * x[:, 1]).sum()
    if float(rod.ground_k) > 0.0:
        pen = (float(rod.ground_radius) - (x[:, 1] - float(rod.ground_y))).clamp_min(0.0)
        energy = energy + (float(rod.ground_k) / 3.0 * pen.pow(3)).sum()

    edges = rod.edges.to(device=x.device, dtype=torch.long)
    if edges.numel() > 0:
        rest_l = rod.rest_lengths.to(device=x.device, dtype=torch.float64)
        ks = rod.stretch_stiffness.to(device=x.device, dtype=torch.float64)
        delta = x[edges[:, 1]] - x[edges[:, 0]]
        d2 = (delta * delta).sum(dim=-1)
        pos = d2 > 1e-24
        dist = torch.sqrt(torch.where(pos, d2, torch.ones_like(d2)))
        dist = torch.where(pos, dist, torch.zeros_like(dist))
        energy = energy + (0.5 * (ks / rest_l) * (dist - rest_l).square()).sum()

    hinges = rod.hinges.to(device=x.device, dtype=torch.long)
    if hinges.numel() > 0:
        lengths = rod.hinge_rest_lengths.to(device=x.device, dtype=torch.float64)
        kb = rod.bend_stiffness.to(device=x.device, dtype=torch.float64)
        lab, lbc = lengths[:, 0], lengths[:, 1]
        q = (x[hinges[:, 1]] - x[hinges[:, 0]]) / lab[:, None] - (x[hinges[:, 2]] - x[hinges[:, 1]]) / lbc[:, None]
        weight = kb / (0.5 * (lab + lbc))
        q2 = (q * q).sum(dim=-1)
        if rod.rest_curvature is None or float(rod.rest_curvature.abs().max().item()) == 0.0:
            # Smooth quadratic ||q||^2 -> exact & C^inf even at straight rest shape q == 0!
            energy = energy + (0.5 * weight * q2).sum()
        else:
            curv = rod.rest_curvature.to(device=x.device, dtype=torch.float64)
            pos = q2 > 1e-24
            qn = torch.sqrt(torch.where(pos, q2, torch.ones_like(q2)))
            qn = torch.where(pos, qn, torch.zeros_like(qn))
            energy = energy + (0.5 * weight * (qn - curv).square()).sum()
    return energy


class CoupledSystem:
    """Single-graph multi-physics incremental potential spanning ABD, Tet, Cloth, and Rod."""

    def __init__(
        self,
        *,
        name: str,
        dt: float,
        device: torch.device,
        abd: ABDSystem | None = None,
        abd_x0: torch.Tensor | None = None,
        abd_v0: torch.Tensor | None = None,
        tet: HeterogeneousTetSystem | None = None,
        tet_x0: torch.Tensor | None = None,
        tet_v0: torch.Tensor | None = None,
        cloth_model: Model | None = None,
        cloth_x0: torch.Tensor | None = None,
        cloth_v0: torch.Tensor | None = None,
        cloth_ground_y: float | None = None,
        cloth_ground_k: float = 0.0,
        rod: RodSystem | None = None,
        rod_x0: torch.Tensor | None = None,
        rod_v0: torch.Tensor | None = None,
        body_vertex_couplings: list[BodyVertexCoupling] | None = None,
        vertex_spring_couplings: list[VertexSpringCoupling] | None = None,
        surface_ipc: SurfaceIPCConfig | None = None,
        abd_surface: ABDSurfaceMesh | None = None,
        enable_rigid_dat: bool = False,
        dat_query_radius: float | None = None,
        dat_gamma: float = 0.85,
        dat_max_reproject_passes: int = 3,
        stiffness_span: float = 1.0,
        mass_ratio: float = 1.0,
        combination: str = "",
    ) -> None:
        self.name = name
        self.dt = float(dt)
        self.device = torch.device(device)
        self.stiffness_span = float(stiffness_span)
        self.mass_ratio = float(mass_ratio)
        self.combination = combination

        self.abd = abd.to(torch.float32, self.device) if abd is not None else None
        self._abd_f64 = self.abd.to(torch.float64, self.device) if self.abd is not None else None
        self.tet = tet
        self.cloth_model = cloth_model
        self.cloth_energy = Energy(cloth_model, SolverConfig(cuda_graph=False)) if cloth_model is not None else None
        self.cloth_ground_y = cloth_ground_y
        self.cloth_ground_k = float(cloth_ground_k)
        self._empty_pairs = ContactPairs(
            *(torch.empty(0, dtype=torch.int32, device=self.device) for _ in range(4))
        )
        self.rod = rod

        self.slices: dict[str, SubdomainSlice] = {}
        x0_parts: list[torch.Tensor] = []
        v0_parts: list[torch.Tensor] = []
        pin_parts: list[torch.Tensor] = []
        inert_parts: list[torch.Tensor] = []
        edge_parts: list[torch.Tensor] = []
        offset = 0

        if self.abd is not None:
            assert abd_x0 is not None
            n = self.abd.num_nodes
            self.slices["abd"] = SubdomainSlice("abd", offset, offset + n)
            x0 = abd_x0.to(device=self.device, dtype=torch.float32)
            v0 = torch.zeros_like(x0) if abd_v0 is None else abd_v0.to(device=self.device, dtype=torch.float32)
            x0_parts.append(x0)
            v0_parts.append(v0)
            pin_parts.append(self.abd.pinned.to(device=self.device, dtype=torch.bool))
            diag_m = self.abd.mass_matrix.diagonal(dim1=-2, dim2=-1).reshape(-1) / (self.abd.dt * self.abd.dt)
            inert_parts.append(diag_m.to(device=self.device, dtype=torch.float32))
            e_abd = abd_graph_edges(self.abd.num_bodies, self.abd.joints, device=self.device)
            if e_abd.numel() > 0:
                edge_parts.append(e_abd + offset)
            offset += n

        if self.tet is not None:
            n = len(self.tet.rest)
            self.slices["tet"] = SubdomainSlice("tet", offset, offset + n)
            x0 = self.tet.rest.clone() if tet_x0 is None else tet_x0.to(device=self.device, dtype=torch.float32)
            v0 = torch.zeros_like(x0) if tet_v0 is None else tet_v0.to(device=self.device, dtype=torch.float32)
            x0_parts.append(x0)
            v0_parts.append(v0)
            pin_parts.append(self.tet.pinned.to(device=self.device, dtype=torch.bool))
            inert_parts.append((self.tet.vertex_mass / (self.tet.dt * self.tet.dt)).to(dtype=torch.float32))
            tets = self.tet.tets
            tet_edges = torch.cat([tets[:, [i, j]] for i in range(4) for j in range(i + 1, 4)], dim=0)
            edge_parts.append(tet_edges + offset)
            offset += n

        if self.cloth_model is not None:
            n = len(self.cloth_model.rest)
            self.slices["cloth"] = SubdomainSlice("cloth", offset, offset + n)
            x0 = self.cloth_model.rest.clone() if cloth_x0 is None else cloth_x0.to(device=self.device, dtype=torch.float32)
            v0 = torch.zeros_like(x0) if cloth_v0 is None else cloth_v0.to(device=self.device, dtype=torch.float32)
            x0_parts.append(x0)
            v0_parts.append(v0)
            pin_parts.append(self.cloth_model.pinned.to(device=self.device, dtype=torch.bool))
            inert_parts.append(
                (self.cloth_model.vertex_mass / (float(self.cloth_model.config.dt) ** 2)).to(dtype=torch.float32)
            )
            c_edges = self.cloth_model.edges if self.cloth_model.graph_edges is None else self.cloth_model.graph_edges
            edge_parts.append(c_edges + offset)
            offset += n

        if self.rod is not None:
            n = len(self.rod.rest)
            self.slices["rod"] = SubdomainSlice("rod", offset, offset + n)
            x0 = self.rod.rest.clone() if rod_x0 is None else rod_x0.to(device=self.device, dtype=torch.float32)
            v0 = torch.zeros_like(x0) if rod_v0 is None else rod_v0.to(device=self.device, dtype=torch.float32)
            x0_parts.append(x0)
            v0_parts.append(v0)
            pin_parts.append(self.rod.pinned.to(device=self.device, dtype=torch.bool))
            inert_parts.append((self.rod.vertex_mass / (self.rod.dt * self.rod.dt)).to(dtype=torch.float32))
            edge_parts.append(self.rod.edges + offset)
            offset += n

        if offset == 0:
            raise ValueError("CoupledSystem requires at least one physics subdomain")

        self.num_nodes = offset
        self.initial_positions = torch.cat(x0_parts, dim=0).contiguous()
        self.initial_velocity = torch.cat(v0_parts, dim=0).contiguous()
        self.pinned = torch.cat(pin_parts, dim=0).contiguous()
        self.inertia_diag = torch.cat(inert_parts, dim=0).contiguous()

        self.body_vertex_couplings = [
            BodyVertexCoupling(
                body_idx=c.body_idx.to(device=self.device, dtype=torch.int64),
                local_a=c.local_a.to(device=self.device, dtype=torch.float32),
                vertex_idx=c.vertex_idx.to(device=self.device, dtype=torch.int64),
                stiffness=c.stiffness.to(device=self.device, dtype=torch.float32),
            )
            for c in (body_vertex_couplings or [])
        ]
        self.vertex_spring_couplings = [
            VertexSpringCoupling(
                vertex_a=c.vertex_a.to(device=self.device, dtype=torch.int64),
                vertex_b=c.vertex_b.to(device=self.device, dtype=torch.int64),
                stiffness=c.stiffness.to(device=self.device, dtype=torch.float32),
                rest_length=(
                    None if c.rest_length is None else c.rest_length.to(device=self.device, dtype=torch.float32)
                ),
            )
            for c in (vertex_spring_couplings or [])
        ]

        # Build coupling edges and interface vertex mask
        interface_mask = torch.zeros(self.num_nodes, dtype=torch.bool, device=self.device)
        if self.body_vertex_couplings:
            if "abd" not in self.slices:
                raise ValueError("BodyVertexCoupling requires an ABD subdomain")
            abd_off = self.slices["abd"].start
            four = torch.arange(4, device=self.device, dtype=torch.int64)
            for c in self.body_vertex_couplings:
                body_nodes_idx = abd_off + c.body_idx.reshape(-1, 1) * 4 + four.reshape(1, 4)  # (C, 4)
                verts = c.vertex_idx.reshape(-1, 1).expand(-1, 4)
                edge_parts.append(torch.stack((body_nodes_idx.reshape(-1), verts.reshape(-1)), dim=1))
                interface_mask[body_nodes_idx.reshape(-1)] = True
                interface_mask[c.vertex_idx] = True

        for c in self.vertex_spring_couplings:
            edge_parts.append(torch.stack((c.vertex_a, c.vertex_b), dim=1))
            interface_mask[c.vertex_a] = True
            interface_mask[c.vertex_b] = True

        self.interface_mask = interface_mask
        self.edges = _unique_undirected_edges(edge_parts, self.device)
        loops = torch.arange(self.num_nodes, device=self.device, dtype=torch.int64).expand(2, -1)
        if self.edges.numel() > 0:
            self.adjacency = torch.cat((self.edges, self.edges.flip(0), loops), dim=1)
        else:
            self.adjacency = loops

        # Optional unified two-way C^2 surface IPC + rigid-body consistent DAT (opt-in; 100% backward compatible)
        self.surface_ipc_config: SurfaceIPCConfig | None = surface_ipc
        self.surface_ipc_engine: UnifiedSurfaceIPC | None = None
        self.rigid_dat: RigidConsistentDAT | None = None
        self.last_abd_contact_hess12: torch.Tensor | None = None
        self.last_contact_edges: torch.Tensor = torch.empty((2, 0), dtype=torch.int64, device=self.device)
        if surface_ipc is not None or enable_rigid_dat:
            eff_cfg = surface_ipc if surface_ipc is not None else SurfaceIPCConfig(stiffness=0.0)
            self.surface_ipc_engine = self._build_unified_surface_ipc(
                eff_cfg, abd_surface=abd_surface
            )
            if enable_rigid_dat:
                q_rad = float(
                    dat_query_radius
                    if dat_query_radius is not None
                    else max(0.02, 4.0 * float(eff_cfg.d_hat))
                )
                self.rigid_dat = RigidConsistentDAT(
                    self.surface_ipc_engine,
                    abd_extents=(None if self.abd is None else self.abd.extents),
                    pinned=self.pinned,
                    query_radius=q_rad,
                    gamma=float(dat_gamma),
                    max_reproject_passes=int(dat_max_reproject_passes),
                )

        # Precompute ABD coupling weights & constant Hessian blocks
        self._bv_prepared: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self._bv_uniq: list[tuple[bool, bool]] = []
        self._bv_hess_idx: torch.Tensor | None = None
        self._bv_hess_diag: torch.Tensor | None = None
        if self.abd is not None:
            abd_off = self.slices["abd"].start
            four = torch.arange(4, device=self.device, dtype=torch.int64)
            bv_h_acc = torch.zeros(self.num_nodes, dtype=torch.float32, device=self.device)
            for c in self.body_vertex_couplings:
                w_a = node_weights(c.local_a, self.abd.lengths[c.body_idx])  # (C, 4)
                b_nodes = abd_off + c.body_idx.reshape(-1, 1) * 4 + four.reshape(1, 4)  # (C, 4)
                flat_b = b_nodes.reshape(-1)
                b_uniq = int(flat_b.unique().numel()) == int(flat_b.numel())
                v_uniq = int(c.vertex_idx.unique().numel()) == int(c.vertex_idx.numel())
                self._bv_prepared.append((b_nodes, w_a, c.vertex_idx, c.stiffness))
                self._bv_uniq.append((b_uniq, v_uniq))
                h_body = (c.stiffness.unsqueeze(-1) * w_a.square()).reshape(-1)
                bv_h_acc.index_add_(0, flat_b, h_body)
                bv_h_acc.index_add_(0, c.vertex_idx, c.stiffness)
            nz = torch.nonzero(bv_h_acc != 0.0, as_tuple=False).reshape(-1)
            if nz.numel() > 0:
                self._bv_hess_idx = nz
                self._bv_hess_diag = bv_h_acc[nz].unsqueeze(-1).expand(-1, 3).contiguous()

        self._vs_prepared: list[tuple[VertexSpringCoupling, bool, bool, bool, torch.Tensor | None]] = []
        for sp in self.vertex_spring_couplings:
            a_u = int(sp.vertex_a.unique().numel()) == int(sp.vertex_a.numel())
            b_u = int(sp.vertex_b.unique().numel()) == int(sp.vertex_b.numel())
            ab_disjoint = (
                a_u
                and b_u
                and int(torch.cat((sp.vertex_a, sp.vertex_b)).unique().numel())
                == int(sp.vertex_a.numel() + sp.vertex_b.numel())
            )
            e_buf = (
                torch.empty(max(triton.cdiv(int(sp.vertex_a.numel()), 128), 1), dtype=torch.float32, device=self.device)
                if (ab_disjoint and self.device.type == "cuda")
                else None
            )
            self._vs_prepared.append((sp, a_u, b_u, ab_disjoint, e_buf))
        self._dummy_f32 = torch.empty(1, dtype=torch.float32, device=self.device)
        # Warm-load cached Triton PTX for disjoint cross-domain springs during __init__ (outside solve timers).
        if self.device.type == "cuda":
            for sp, _au, _bu, ab_disjoint, e_buf in self._vs_prepared:
                if ab_disjoint and e_buf is not None and int(sp.vertex_a.numel()) > 0:
                    m_sp = int(sp.vertex_a.numel())
                    n_blk = triton.cdiv(m_sp, 128)
                    g_tmp = torch.zeros((self.num_nodes, 3), dtype=torch.float32, device=self.device)
                    h_tmp = torch.zeros((self.num_nodes, 6), dtype=torch.float32, device=self.device)
                    for need_e, need_g, need_h in ((False, True, True), (True, False, False)):
                        _coupled_vs_spring_kernel[(n_blk,)](
                            self.initial_positions,
                            sp.vertex_a,
                            sp.vertex_b,
                            sp.stiffness,
                            sp.rest_length if sp.rest_length is not None else self._dummy_f32,
                            g_tmp if need_g else self._dummy_f32,
                            h_tmp if need_h else self._dummy_f32,
                            e_buf,
                            m_sp,
                            HAS_RL=(sp.rest_length is not None),
                            NEED_E=need_e,
                            NEED_G=need_g,
                            NEED_H=need_h,
                            ROWS=128,
                            num_warps=4,
                        )
                    break
        self.use_non_ipc_cuda_graph: bool = True
        self._non_ipc_graph_cache: dict[tuple[bool, bool, bool, int, int], dict[str, Any]] = {}

    def _build_unified_surface_ipc(
        self,
        config: SurfaceIPCConfig,
        *,
        abd_surface: ABDSurfaceMesh | None = None,
    ) -> UnifiedSurfaceIPC:
        """Assemble unified surface mesh across all active subdomains (ABD, Tet, Cloth, Rod)."""
        dev = self.device
        body_id_parts: list[torch.Tensor] = []
        domain_id_parts: list[torch.Tensor] = []
        global_node_parts: list[torch.Tensor] = []
        local_coord_parts: list[torch.Tensor] = []
        rest_pos_parts: list[torch.Tensor] = []
        face_parts: list[torch.Tensor] = []
        edge_parts: list[torch.Tensor] = []

        v_off = 0
        next_domain = 0
        abd_off = self.slices["abd"].start if "abd" in self.slices else 0
        num_abd_bodies = self.abd.num_bodies if self.abd is not None else 0
        abd_lengths = self.abd.lengths if self.abd is not None else None

        if self.abd is not None:
            sl = self.slices["abd"].sl
            mesh = abd_surface if abd_surface is not None else self.abd.surface_mesh
            if mesh is None:
                mesh = ABDSurfaceMesh.from_boxes(self.abd.extents, dtype=torch.float64, device=dev)
            else:
                mesh = mesh.to(dtype=torch.float64, device=dev)
            nv_a = mesh.num_vertices
            if nv_a > 0:
                q0_abd = self.initial_positions[sl].to(dtype=torch.float64)
                rest_a = mesh.embed(q0_abd, self.abd.lengths.to(dtype=torch.float64))
                body_id_parts.append(mesh.body_ids)
                domain_id_parts.append(mesh.body_ids + next_domain)
                global_node_parts.append(torch.full((nv_a,), -1, dtype=torch.int64, device=dev))
                local_coord_parts.append(mesh.local_coords)
                rest_pos_parts.append(rest_a)
                if mesh.faces.numel() > 0:
                    face_parts.append(mesh.faces + v_off)
                if mesh.edges.numel() > 0:
                    edge_parts.append(mesh.edges + v_off)
                v_off += nv_a
            next_domain += num_abd_bodies

        if self.tet is not None:
            sl = self.slices["tet"].sl
            bnd_faces = extract_tet_boundary_faces(self.tet.tets, self.tet.rest).to(device=dev)
            if bnd_faces.numel() > 0:
                uniq_v, inv_f = torch.unique(bnd_faces.reshape(-1), return_inverse=True)
                compact_faces = inv_f.reshape(-1, 3)
                compact_edges = extract_unique_edges(compact_faces)
                nv_t = int(uniq_v.shape[0])
                rest_t = self.tet.rest[uniq_v].to(device=dev, dtype=torch.float64)
                body_id_parts.append(torch.full((nv_t,), -1, dtype=torch.int64, device=dev))
                domain_id_parts.append(torch.full((nv_t,), next_domain, dtype=torch.int64, device=dev))
                global_node_parts.append(uniq_v.to(dtype=torch.int64) + sl.start)
                local_coord_parts.append(rest_t)
                rest_pos_parts.append(rest_t)
                face_parts.append(compact_faces + v_off)
                if compact_edges.numel() > 0:
                    edge_parts.append(compact_edges + v_off)
                v_off += nv_t
                next_domain += 1

        if self.cloth_model is not None:
            sl = self.slices["cloth"].sl
            nv_c = int(self.cloth_model.rest.shape[0])
            rest_c = self.cloth_model.rest.to(device=dev, dtype=torch.float64)
            c_faces = self.cloth_model.faces.to(device=dev, dtype=torch.int64)
            c_edges = extract_unique_edges(c_faces)
            body_id_parts.append(torch.full((nv_c,), -1, dtype=torch.int64, device=dev))
            domain_id_parts.append(torch.full((nv_c,), next_domain, dtype=torch.int64, device=dev))
            global_node_parts.append(torch.arange(nv_c, dtype=torch.int64, device=dev) + sl.start)
            local_coord_parts.append(rest_c)
            rest_pos_parts.append(rest_c)
            if c_faces.numel() > 0:
                face_parts.append(c_faces + v_off)
            if c_edges.numel() > 0:
                edge_parts.append(c_edges + v_off)
            v_off += nv_c
            next_domain += 1

        if self.rod is not None:
            sl = self.slices["rod"].sl
            nv_r = int(self.rod.rest.shape[0])
            rest_r = self.rod.rest.to(device=dev, dtype=torch.float64)
            r_edges = self.rod.edges.to(device=dev, dtype=torch.int64)
            body_id_parts.append(torch.full((nv_r,), -1, dtype=torch.int64, device=dev))
            domain_id_parts.append(torch.full((nv_r,), next_domain, dtype=torch.int64, device=dev))
            global_node_parts.append(torch.arange(nv_r, dtype=torch.int64, device=dev) + sl.start)
            local_coord_parts.append(rest_r)
            rest_pos_parts.append(rest_r)
            if r_edges.numel() > 0:
                edge_parts.append(r_edges + v_off)
            v_off += nv_r
            next_domain += 1

        def _cat_or_empty(parts: list[torch.Tensor], shape_tail: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            if not parts:
                return torch.empty((0, *shape_tail), dtype=dtype, device=dev)
            return torch.cat(parts, dim=0)

        return UnifiedSurfaceIPC(
            num_global_nodes=self.num_nodes,
            num_abd_bodies=num_abd_bodies,
            abd_offset=abd_off,
            abd_lengths=abd_lengths,
            surface_body_ids=_cat_or_empty(body_id_parts, (), torch.int64),
            surface_domain_ids=_cat_or_empty(domain_id_parts, (), torch.int64),
            surface_global_nodes=_cat_or_empty(global_node_parts, (), torch.int64),
            surface_local_coords=_cat_or_empty(local_coord_parts, (3,), torch.float64),
            faces=_cat_or_empty(face_parts, (3,), torch.int64),
            edges=_cat_or_empty(edge_parts, (2,), torch.int64),
            rest_surface_positions=_cat_or_empty(rest_pos_parts, (3,), torch.float64),
            dt=self.dt,
            config=config,
            device=dev,
        )

    @torch.no_grad()
    def eval_surface_ipc(
        self,
        x: torch.Tensor,
        current: torch.Tensor | None = None,
        *,
        x_lag: torch.Tensor | None = None,
        need_grad: bool = True,
        need_hess: bool = True,
        need_full_hess: bool = False,
        project_spd: bool = True,
    ) -> SurfaceContactTerms:
        """Evaluate unified two-way C^2 surface IPC (+ friction) directly."""
        if self.surface_ipc_engine is None:
            raise ValueError("CoupledSystem has no surface_ipc enabled; pass surface_ipc=SurfaceIPCConfig(...)")
        return self.surface_ipc_engine.eval_all(
            x.detach().to(device=self.device),
            None if current is None else current.detach().to(device=self.device, dtype=x.dtype),
            x_lag_global=None if x_lag is None else x_lag.detach().to(device=self.device, dtype=x.dtype),
            need_grad=need_grad,
            need_hess=need_hess,
            need_full_hess=need_full_hess,
            project_spd=project_spd,
        )

    @torch.no_grad()
    def abd_contact_hess12(
        self,
        x: torch.Tensor,
        current: torch.Tensor | None = None,
        *,
        project_spd: bool = True,
    ) -> torch.Tensor:
        """Return full ``(B, 12, 12)`` ABD contact torque Hessian blocks ``J_b^T H_s J_b`` for SA-AMG."""
        nb = self.abd.num_bodies if self.abd is not None else 0
        if nb == 0:
            return x.new_zeros((0, 12, 12))
        if self.surface_ipc_engine is None or self.surface_ipc_config is None or self.surface_ipc_config.stiffness <= 0.0:
            return x.new_zeros((nb, 12, 12))
        terms = self.surface_ipc_engine.eval_all(
            x.detach().to(device=self.device),
            None if current is None else current.detach().to(device=self.device, dtype=x.dtype),
            need_grad=False,
            need_hess=True,
            project_spd=project_spd,
        )
        assert terms.abd_hess12 is not None
        return terms.abd_hess12

    @torch.no_grad()
    def project_dat(self, proposed: torch.Tensor, current: torch.Tensor) -> RigidDATResult:
        """Project proposed unified positions through rigid-body consistent anti-rotational-lock DAT."""
        if self.rigid_dat is None:
            raise ValueError("CoupledSystem has enable_rigid_dat=False; pass enable_rigid_dat=True")
        return self.rigid_dat.project(
            proposed.detach().to(device=self.device),
            current.detach().to(device=self.device),
        )

    @torch.no_grad()
    def count_surface_intersections(self, x: torch.Tensor) -> int:
        """Count exact edge-triangle intersections across distinct bodies on the unified surface mesh."""
        if self.surface_ipc_engine is None:
            return 0
        ipc = self.surface_ipc_engine
        x_s = ipc.embed_surface(x.detach().to(device=self.device, dtype=torch.float64))
        return count_surface_edge_triangle_intersections(
            x_s,
            ipc.faces,
            ipc.edges,
            ipc.surface_body_ids,
            ipc.surface_domain_ids,
            self_contact=ipc.config.self_contact,
        )

    @torch.no_grad()
    def _eval_non_ipc_body(
        self,
        x: torch.Tensor,
        inertial: torch.Tensor,
        current: torch.Tensor,
        *,
        need_energy: bool,
        need_grad: bool,
        need_hess: bool,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Evaluate all fixed-topology non-IPC potentials (ABD + Tet + Cloth + Rod + BV + VS)."""
        total_e = x.new_zeros(()) if need_energy else None
        grad = x.new_zeros((self.num_nodes, 3)) if need_grad else None
        hess6 = x.new_zeros((self.num_nodes, 6)) if need_hess else None

        if self.abd is not None:
            sl = self.slices["abd"].sl
            res = self.abd.energy_grad_hess(
                x[sl].double(), inertial[sl].double(), need_grad=need_grad, need_hess=need_hess, spd_eps=1e-6
            )
            if total_e is not None:
                total_e = total_e + res.energy.to(torch.float32)
            if grad is not None:
                grad[sl] = res.grad.to(torch.float32)
            if hess6 is not None and res.hess6 is not None:
                hess6[sl] = res.hess6.to(torch.float32)

        if self.tet is not None:
            sl = self.slices["tet"].sl
            e_t, g_t, h_t = self.tet.eval_all(
                x[sl], inertial[sl], current[sl],
                need_energy=need_energy, need_grad=need_grad, need_hess=need_hess,
            )
            if total_e is not None and e_t is not None:
                total_e = total_e + e_t
            if grad is not None and g_t is not None:
                grad[sl] = g_t
            if hess6 is not None and h_t is not None:
                hess6[sl] = h_t

        if self.cloth_model is not None and self.cloth_energy is not None:
            sl = self.slices["cloth"].sl
            xc, ic, cc = x[sl], inertial[sl], current[sl]
            if need_energy:
                e_c, _ = self.cloth_energy.evaluate(
                    xc, ic, cc, None, cloth_pairs=self._empty_pairs, cloth_stiffness=0.0, body_stiffness=0.0,
                )
                assert total_e is not None
                total_e = total_e + e_c
            if need_grad:
                g_c = self.cloth_energy.gradient(
                    xc, ic, cc, None, cloth_pairs=self._empty_pairs, cloth_stiffness=0.0, body_stiffness=0.0,
                )
                assert grad is not None
                grad[sl] = g_c
            if need_hess:
                h_c, _ = cloth_block_hessian6(
                    self.cloth_model, xc, cloth_pairs=None, body_stiffness=0.0, cloth_stiffness=0.0,
                )
                assert hess6 is not None
                hess6[sl] = h_c
            if self.cloth_ground_y is not None and self.cloth_ground_k > 0.0:
                gap = xc[:, 1] - float(self.cloth_ground_y)
                pen = (0.002 - gap).clamp_min(0.0)
                load = self.cloth_ground_k * pen * pen
                if total_e is not None:
                    total_e = total_e + (load * pen / 3.0).sum()
                if grad is not None:
                    grad[sl, 1] = grad[sl, 1] - load
                if hess6 is not None:
                    hess6[sl, 1] = hess6[sl, 1] + 2.0 * self.cloth_ground_k * pen

        if self.rod is not None:
            sl = self.slices["rod"].sl
            e_r, g_r, h_r = self.rod.eval_all(
                x[sl], inertial[sl], current[sl],
                need_energy=need_energy, need_grad=need_grad, need_hess=need_hess,
            )
            if total_e is not None and e_r is not None:
                total_e = total_e + e_r
            if grad is not None and g_r is not None:
                grad[sl] = g_r
            if hess6 is not None and h_r is not None:
                hess6[sl] = h_r

        # Cross-domain Body -> Vertex ball joints
        for (b_nodes, w_a, v_idx, stiff), (b_uniq, v_uniq) in zip(self._bv_prepared, self._bv_uniq):
            # p_a = sum_k w_a[c, k] * x[b_nodes[c, k]]
            q_sel = x[b_nodes]  # (C, 4, 3)
            p_a = (w_a.unsqueeze(-1) * q_sel).sum(dim=1)  # (C, 3)
            p_b = x[v_idx]  # (C, 3)
            diff = p_a - p_b  # (C, 3)
            if total_e is not None:
                total_e = total_e + 0.5 * (stiff * diff.square().sum(dim=-1)).sum()
            if grad is not None:
                f = stiff.unsqueeze(-1) * diff  # (C, 3)
                g_body = (w_a.unsqueeze(-1) * f.unsqueeze(1)).reshape(-1, 3)
                flat_b = b_nodes.reshape(-1)
                if b_uniq:
                    grad[flat_b] = grad[flat_b] + g_body
                else:
                    grad.index_add_(0, flat_b, g_body)
                if v_uniq:
                    grad[v_idx] = grad[v_idx] - f
                else:
                    grad.index_add_(0, v_idx, -f)
        if hess6 is not None and self._bv_hess_idx is not None and self._bv_hess_diag is not None:
            hess6[self._bv_hess_idx, :3] = hess6[self._bv_hess_idx, :3] + self._bv_hess_diag

        # Cross-domain Vertex <-> Vertex springs
        for sp, a_uniq, b_uniq, ab_disjoint, e_buf in self._vs_prepared:
            if ab_disjoint and e_buf is not None and int(sp.vertex_a.numel()) > 0:
                m_sp = int(sp.vertex_a.numel())
                n_blk = triton.cdiv(m_sp, 128)
                _coupled_vs_spring_kernel[(n_blk,)](
                    x,
                    sp.vertex_a,
                    sp.vertex_b,
                    sp.stiffness,
                    sp.rest_length if sp.rest_length is not None else self._dummy_f32,
                    grad if grad is not None else self._dummy_f32,
                    hess6 if hess6 is not None else self._dummy_f32,
                    e_buf,
                    m_sp,
                    HAS_RL=(sp.rest_length is not None),
                    NEED_E=(total_e is not None),
                    NEED_G=(grad is not None),
                    NEED_H=(hess6 is not None),
                    ROWS=128,
                    num_warps=4,
                )
                if total_e is not None:
                    total_e = total_e + e_buf[:n_blk].sum()
                continue
            xa = x[sp.vertex_a]
            xb = x[sp.vertex_b]
            diff = xa - xb
            k = sp.stiffness
            if sp.rest_length is None:
                if total_e is not None:
                    total_e = total_e + 0.5 * (k * diff.square().sum(dim=-1)).sum()
                if grad is not None:
                    f = k.unsqueeze(-1) * diff
                    if a_uniq:
                        grad[sp.vertex_a] = grad[sp.vertex_a] + f
                    else:
                        grad.index_add_(0, sp.vertex_a, f)
                    if b_uniq:
                        grad[sp.vertex_b] = grad[sp.vertex_b] - f
                    else:
                        grad.index_add_(0, sp.vertex_b, -f)
                if hess6 is not None:
                    k3 = k.unsqueeze(-1).expand(-1, 3)
                    if a_uniq:
                        hess6[sp.vertex_a, :3] = hess6[sp.vertex_a, :3] + k3
                    else:
                        hess6[:, :3].index_add_(0, sp.vertex_a, k3)
                    if b_uniq:
                        hess6[sp.vertex_b, :3] = hess6[sp.vertex_b, :3] + k3
                    else:
                        hess6[:, :3].index_add_(0, sp.vertex_b, k3)
            else:
                dist = diff.norm(dim=-1).clamp_min(1e-8)
                stretch = dist - sp.rest_length
                n_hat = diff / dist.unsqueeze(-1)
                if total_e is not None:
                    total_e = total_e + 0.5 * (k * stretch.square()).sum()
                if grad is not None:
                    f = (k * stretch).unsqueeze(-1) * n_hat
                    if a_uniq:
                        grad[sp.vertex_a] = grad[sp.vertex_a] + f
                    else:
                        grad.index_add_(0, sp.vertex_a, f)
                    if b_uniq:
                        grad[sp.vertex_b] = grad[sp.vertex_b] - f
                    else:
                        grad.index_add_(0, sp.vertex_b, -f)
                if hess6 is not None:
                    # Exact SPD Gauss-Newton + clamped positive geometric stiffness
                    geo = (k * (stretch / dist).clamp_min(0.0)).unsqueeze(-1)
                    k_n = (k - geo.squeeze(-1)).clamp_min(0.0)
                    h_xx = geo.squeeze(-1) + k_n * n_hat[:, 0] * n_hat[:, 0]
                    h_yy = geo.squeeze(-1) + k_n * n_hat[:, 1] * n_hat[:, 1]
                    h_zz = geo.squeeze(-1) + k_n * n_hat[:, 2] * n_hat[:, 2]
                    h_xy = k_n * n_hat[:, 0] * n_hat[:, 1]
                    h_xz = k_n * n_hat[:, 0] * n_hat[:, 2]
                    h_yz = k_n * n_hat[:, 1] * n_hat[:, 2]
                    h_sp = torch.stack((h_xx, h_yy, h_zz, h_xy, h_xz, h_yz), dim=-1)
                    if a_uniq:
                        hess6[sp.vertex_a] = hess6[sp.vertex_a] + h_sp
                    else:
                        hess6.index_add_(0, sp.vertex_a, h_sp)
                    if b_uniq:
                        hess6[sp.vertex_b] = hess6[sp.vertex_b] + h_sp
                    else:
                        hess6.index_add_(0, sp.vertex_b, h_sp)
        return total_e, grad, hess6

    @torch.no_grad()
    def eval_all(
        self,
        x: torch.Tensor,
        inertial: torch.Tensor,
        current: torch.Tensor,
        *,
        need_energy: bool = True,
        need_grad: bool = True,
        need_hess: bool = True,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Evaluate total coupled potential, gradient ``(N, 3)``, and SPD 3x3 block Hessian ``(N, 6)``."""
        x = x.detach().to(device=self.device, dtype=torch.float32)
        inertial = inertial.detach().to(device=self.device, dtype=torch.float32)
        current = current.detach().to(device=self.device, dtype=torch.float32)

        can_graph = (
            self.device.type == "cuda"
            and self.use_non_ipc_cuda_graph
            and (not torch.cuda.is_current_stream_capturing())
        )
        abd_ws: Any = None
        srv_has_prev = 0
        if can_graph and self.abd is not None:
            if (not self.abd.use_warp) or (self.abd.ground_k > 0.0 and self.abd.contact_body_ids.numel() > 0):
                can_graph = False
            else:
                sl_abd = self.slices["abd"].sl
                ws_c, pack_w = self.abd._get_warp_workspace(x[sl_abd])
                if ws_c is None or pack_w is None or pack_w["other"]:
                    can_graph = False
                else:
                    srv_p = pack_w["srv"]
                    if srv_p is not None and (not ws_c.sync_live_servos(srv_p)):
                        can_graph = False
                    else:
                        abd_ws = ws_c
                        srv_has_prev = int(getattr(ws_c, "_srv_has_prev", 0))

        if can_graph:
            gkey = (
                bool(need_energy),
                bool(need_grad),
                bool(need_hess),
                srv_has_prev,
                0 if abd_ws is None else id(abd_ws),
            )
            plan = self._non_ipc_graph_cache.get(gkey)
            if plan is None:
                if len(self._non_ipc_graph_cache) >= 12:
                    self._non_ipc_graph_cache.clear()
                x_buf = x.clone().contiguous()
                i_buf = inertial.clone().contiguous()
                c_buf = current.clone().contiguous()
                side_stream = torch.cuda.Stream(device=self.device)
                side_stream.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(side_stream):
                    self._eval_non_ipc_body(
                        x_buf, i_buf, c_buf,
                        need_energy=need_energy, need_grad=need_grad, need_hess=need_hess,
                    )
                cg = torch.cuda.CUDAGraph()
                with torch.cuda.graph(cg, stream=side_stream):
                    e_cap, g_cap, h_cap = self._eval_non_ipc_body(
                        x_buf, i_buf, c_buf,
                        need_energy=need_energy, need_grad=need_grad, need_hess=need_hess,
                    )
                torch.cuda.current_stream(self.device).wait_stream(side_stream)
                plan = {
                    "graph": cg,
                    "x_buf": x_buf,
                    "i_buf": i_buf,
                    "c_buf": c_buf,
                    "e_out": e_cap,
                    "g_out": g_cap,
                    "h_out": h_cap,
                    "i_key": (inertial.data_ptr(), inertial._version),
                    "c_key": (current.data_ptr(), current._version),
                    "i_ref": inertial,
                    "c_ref": current,
                }
                self._non_ipc_graph_cache[gkey] = plan
            else:
                plan["x_buf"].copy_(x)
                ik = (inertial.data_ptr(), inertial._version)
                if plan["i_key"] != ik:
                    plan["i_buf"].copy_(inertial)
                    plan["i_key"] = ik
                    plan["i_ref"] = inertial
                ck = (current.data_ptr(), current._version)
                if plan["c_key"] != ck:
                    plan["c_buf"].copy_(current)
                    plan["c_key"] = ck
                    plan["c_ref"] = current
            plan["graph"].replay()
            if abd_ws is not None and need_hess:
                abd_ws.mark_h24_cached(x[self.slices["abd"].sl])
            total_e = None if plan["e_out"] is None else plan["e_out"].clone()
            grad = None if plan["g_out"] is None else plan["g_out"].clone()
            hess6 = None if plan["h_out"] is None else plan["h_out"].clone()
        else:
            total_e, grad, hess6 = self._eval_non_ipc_body(
                x, inertial, current,
                need_energy=need_energy, need_grad=need_grad, need_hess=need_hess,
            )

        # Unified two-way C^2 VT+EE surface IPC + smooth Coulomb friction (opt-in)
        if (
            self.surface_ipc_engine is not None
            and self.surface_ipc_config is not None
            and self.surface_ipc_config.stiffness > 0.0
        ):
            ct = self.surface_ipc_engine.eval_all(
                x,
                current,
                need_grad=need_grad,
                need_hess=need_hess,
                need_edges=False,
                project_spd=True,
            )
            if total_e is not None:
                total_e = total_e + ct.energy.to(torch.float32)
            if grad is not None and ct.grad is not None:
                grad.add_(ct.grad.to(torch.float32))
            if hess6 is not None and ct.hess6 is not None:
                hess6.add_(ct.hess6.to(torch.float32))
            self.last_abd_contact_hess12 = (
                None if ct.abd_hess12 is None else ct.abd_hess12.to(torch.float32)
            )
            self.last_contact_edges = ct.active_edges

        if hess6 is not None:
            trace = hess6[:, 0] + hess6[:, 1] + hess6[:, 2]
            shift = (trace * 1e-6).clamp_min(1e-6)
            hess6[:, 0] += shift
            hess6[:, 1] += shift
            hess6[:, 2] += shift

        return total_e, grad, hess6

    def energy_f64(
        self,
        x: torch.Tensor,
        inertial: torch.Tensor,
        current: torch.Tensor,
    ) -> torch.Tensor:
        """Differentiable float64 total coupled incremental potential (no float32 ULP cancellation)."""
        x64 = x.to(device=self.device, dtype=torch.float64)
        i64 = inertial.detach().to(device=self.device, dtype=torch.float64)
        c64 = current.detach().to(device=self.device, dtype=torch.float64)
        total = x64.new_zeros(())

        if self._abd_f64 is not None:
            sl = self.slices["abd"].sl
            total = total + self._abd_f64.energy_grad_hess(x64[sl], i64[sl], need_hess=False, spd_eps=None).energy

        if self.tet is not None:
            sl = self.slices["tet"].sl
            total = total + _tet_energy_f64(self.tet, x64[sl], i64[sl], c64[sl])

        if self.cloth_model is not None:
            sl = self.slices["cloth"].sl
            total = total + _cloth_energy_f64(
                self.cloth_model, x64[sl], i64[sl], self.cloth_ground_y, self.cloth_ground_k,
            )

        if self.rod is not None:
            sl = self.slices["rod"].sl
            total = total + _rod_energy_f64(self.rod, x64[sl], i64[sl])

        for b_nodes, w_a, v_idx, stiff in self._bv_prepared:
            w64 = w_a.to(dtype=torch.float64)
            s64 = stiff.to(dtype=torch.float64)
            p_a = (w64.unsqueeze(-1) * x64[b_nodes]).sum(dim=1)
            diff = p_a - x64[v_idx]
            total = total + 0.5 * (s64 * diff.square().sum(dim=-1)).sum()

        for sp in self.vertex_spring_couplings:
            diff = x64[sp.vertex_a] - x64[sp.vertex_b]
            k64 = sp.stiffness.to(dtype=torch.float64)
            if sp.rest_length is None:
                total = total + 0.5 * (k64 * diff.square().sum(dim=-1)).sum()
            else:
                d2 = diff.square().sum(dim=-1)
                pos = d2 > 1e-24
                dist = torch.sqrt(torch.where(pos, d2, torch.ones_like(d2)))
                dist = torch.where(pos, dist, torch.zeros_like(dist))
                stretch = dist - sp.rest_length.to(dtype=torch.float64)
                total = total + 0.5 * (k64 * stretch.square()).sum()

        if (
            self.surface_ipc_engine is not None
            and self.surface_ipc_config is not None
            and self.surface_ipc_config.stiffness > 0.0
        ):
            total = total + self.surface_ipc_engine.energy_f64(x64, c64)

        return total

    def _energy_f64_non_ipc(
        self,
        x: torch.Tensor,
        inertial: torch.Tensor,
        current: torch.Tensor,
    ) -> torch.Tensor:
        """Differentiable float64 potential excluding surface IPC (used by exact analytical + functorch Hessian)."""
        saved = self.surface_ipc_engine
        self.surface_ipc_engine = None
        try:
            return self.energy_f64(x, inertial, current)
        finally:
            self.surface_ipc_engine = saved

    def eval_f64(
        self,
        x: torch.Tensor,
        inertial: torch.Tensor,
        current: torch.Tensor,
        *,
        need_grad: bool = True,
        need_hess_diag: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Evaluate exact float64 energy, autograd gradient ``(N, 3)``, and optional 3x3 block-diag Hessian."""
        x64 = x.detach().to(device=self.device, dtype=torch.float64)
        if need_grad:
            x_req = x64.clone().requires_grad_(True)
            with torch.enable_grad():
                energy = self.energy_f64(x_req, inertial, current)
                (grad,) = torch.autograd.grad(energy, x_req, create_graph=False)
            energy = energy.detach()
            grad = grad.detach()
        else:
            with torch.no_grad():
                energy = self.energy_f64(x64, inertial, current).detach()
            grad = None

        hess6: torch.Tensor | None = None
        if need_hess_diag:
            with torch.no_grad():
                _, _, h32 = self.eval_all(
                    x64.float(), inertial.float(), current.float(),
                    need_energy=False, need_grad=False, need_hess=True,
                )
                assert h32 is not None
                hess6 = h32.to(dtype=torch.float64)
        return energy, grad, hess6

    def full_hessian_f64(
        self,
        x: torch.Tensor,
        inertial: torch.Tensor,
        current: torch.Tensor,
        free_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute exact float64 ``(energy, grad_free (3F,), H_full (3F, 3F))`` via ``torch.func.hessian``."""
        x_base = x.detach().to(device=self.device, dtype=torch.float64)
        i64 = inertial.detach().to(device=self.device, dtype=torch.float64)
        c64 = current.detach().to(device=self.device, dtype=torch.float64)
        xf0 = x_base[free_idx].reshape(-1)
        m = int(xf0.numel())

        has_ipc = (
            self.surface_ipc_engine is not None
            and self.surface_ipc_config is not None
            and self.surface_ipc_config.stiffness > 0.0
        )

        def _e_free(xf_flat: torch.Tensor) -> torch.Tensor:
            x_full = x_base.index_copy(0, free_idx, xf_flat.reshape(-1, 3))
            return self._energy_f64_non_ipc(x_full, i64, c64) if has_ipc else self.energy_f64(x_full, i64, c64)

        with torch.enable_grad():
            g_flat, e_val = torch.func.grad_and_value(_e_free)(xf0)
            h_mat = torch.func.hessian(_e_free)(xf0)
        e_val = e_val.detach()
        g_flat = g_flat.detach()
        h_mat = h_mat.reshape(m, m).detach()

        if has_ipc:
            assert self.surface_ipc_engine is not None
            ct = self.surface_ipc_engine.eval_all(
                x_base,
                c64,
                need_grad=True,
                need_hess=False,
                need_full_hess=True,
                project_spd=False,
            )
            e_val = e_val + ct.energy
            assert ct.grad is not None and ct.full_hessian is not None
            g_flat = g_flat + ct.grad[free_idx].reshape(-1)
            dof_idx = (free_idx[:, None] * 3 + torch.arange(3, device=self.device, dtype=torch.int64)[None, :]).reshape(-1)
            h_mat = h_mat + ct.full_hessian.index_select(0, dof_idx).index_select(1, dof_idx)

        h_mat = 0.5 * (h_mat + h_mat.T)
        return e_val, g_flat, h_mat

    def hvp_f64(
        self,
        x: torch.Tensor,
        inertial: torch.Tensor,
        current: torch.Tensor,
        free_idx: torch.Tensor,
        v_free: torch.Tensor,
    ) -> torch.Tensor:
        """Exact matrix-free float64 Hessian-vector product on free DOFs ``(F, 3)``."""
        x_base = x.detach().to(device=self.device, dtype=torch.float64)
        x_free = x_base[free_idx].clone().requires_grad_(True)
        v_d = v_free.detach().to(device=self.device, dtype=torch.float64)
        with torch.enable_grad():
            x_full = x_base.clone()
            x_full[free_idx] = x_free
            energy = self.energy_f64(x_full, inertial, current)
            (g_free,) = torch.autograd.grad(energy, x_free, create_graph=True)
            (hv,) = torch.autograd.grad(g_free, x_free, grad_outputs=v_d)
        return hv.detach()

    @torch.no_grad()
    def true_newton_dx_f64(
        self,
        x: torch.Tensor,
        inertial: torch.Tensor,
        current: torch.Tensor,
        *,
        dense_dof_limit: int = 900,
    ) -> dict[str, float]:
        """Compute exact float64 gradient residual, stiffness-preconditioned residual, and true coupled ``||H^{-1} g||``.

        Unlike diagonal ``|g / H_diag|`` (which underestimates 6-DOF rigid-body nullspace errors by >1000x),
        this solves the true coupled Hessian linear system in float64.
        """
        free = ~self.pinned
        free_idx = free.nonzero().flatten()
        if free_idx.numel() == 0:
            e, _, _ = self.eval_f64(x, inertial, current, need_grad=False, need_hess_diag=False)
            return {
                "energy_f64": float(e.item()),
                "g_rms": 0.0,
                "pre_g_rms": 0.0,
                "diag_dx_max_m": 0.0,
                "true_dx_max_m": 0.0,
                "true_dx_rms_m": 0.0,
            }

        e, g_full, h6 = self.eval_f64(x, inertial, current, need_grad=True, need_hess_diag=True)
        assert g_full is not None and h6 is not None
        g_free = g_full[free_idx]
        g_rms = float(g_free.square().mean().sqrt().item())
        h_diag = ((h6[free_idx, 0] + h6[free_idx, 1] + h6[free_idx, 2]) / 3.0).clamp_min(1e-12).unsqueeze(-1)
        pre_g_rms = float((g_free * h_diag.rsqrt()).square().mean().sqrt().item())
        diag_dx_max_m = float((g_free / h_diag).norm(dim=-1).max().item())

        m = int(free_idx.numel()) * 3
        if g_rms <= 1e-15:
            true_dx_max_m = 0.0
            true_dx_rms_m = 0.0
        elif m <= dense_dof_limit:
            _, g_flat, h_mat = self.full_hessian_f64(x, inertial, current, free_idx)
            diag_abs = h_mat.diagonal().abs()
            reg_vec = (1e-12 * diag_abs).clamp_min(1e-10)
            h_reg = h_mat.clone()
            h_reg.diagonal().add_(reg_vec)
            chol, info_c = torch.linalg.cholesky_ex(h_reg)
            if int(info_c.item()) == 0:
                dx_flat = -torch.cholesky_solve(g_flat[:, None], chol).squeeze(-1)
            else:
                evals, evecs = torch.linalg.eigh(h_mat)
                floor = max(1e-14 * float(evals.abs().max().item()), 1e-10)
                denom = evals.abs().clamp_min(floor)
                dx_flat = -(evecs @ ((evecs.T @ g_flat) / denom))
            dx_3d = dx_flat.reshape(-1, 3)
            true_dx_max_m = float(dx_3d.norm(dim=-1).max().item())
            true_dx_rms_m = float(dx_3d.norm(dim=-1).square().mean().sqrt().item())
        else:
            dx_3d = _pcg_solve_f64(self, x, inertial, current, free_idx, g_free, h6[free_idx], max_cg=200)
            true_dx_max_m = float(dx_3d.norm(dim=-1).max().item())
            true_dx_rms_m = float(dx_3d.norm(dim=-1).square().mean().sqrt().item())

        return {
            "energy_f64": float(e.item()),
            "g_rms": g_rms,
            "pre_g_rms": pre_g_rms,
            "diag_dx_max_m": diag_dx_max_m,
            "true_dx_max_m": true_dx_max_m,
            "true_dx_rms_m": true_dx_rms_m,
        }

    @torch.no_grad()
    def coupling_metrics(self, x: torch.Tensor) -> dict[str, float]:
        """Compute physical fidelity diagnostics across all active subdomains and interfaces."""
        x = x.detach().to(device=self.device, dtype=torch.float32)
        out: dict[str, float] = {
            "interface_drift_rms_mm": 0.0,
            "interface_drift_max_mm": 0.0,
            "ortho_err_rms": 0.0,
            "joint_drift_max_mm": 0.0,
            "strain_rms": 0.0,
            "inv_tet_frac": 0.0,
        }
        drifts: list[torch.Tensor] = []
        for b_nodes, w_a, v_idx, _stiff in self._bv_prepared:
            p_a = (w_a.unsqueeze(-1) * x[b_nodes]).sum(dim=1)
            drifts.append((p_a - x[v_idx]).norm(dim=-1))
        for sp in self.vertex_spring_couplings:
            dist = (x[sp.vertex_a] - x[sp.vertex_b]).norm(dim=-1)
            err = dist if sp.rest_length is None else (dist - sp.rest_length).abs()
            drifts.append(err)
        if drifts:
            all_d = torch.cat(drifts)
            out["interface_drift_rms_mm"] = float(all_d.square().mean().sqrt().item()) * 1000.0
            out["interface_drift_max_mm"] = float(all_d.max().item()) * 1000.0

        if self.abd is not None:
            sl = self.slices["abd"].sl
            am = abd_metrics(x[sl], self.abd.lengths, self.abd.joints)
            out["ortho_err_rms"] = am["ortho_err_rms"]
            out["joint_drift_max_mm"] = max(am["joint_drift_max_mm"], out["interface_drift_max_mm"])
        if self.rod is not None:
            sl = self.slices["rod"].sl
            xr = x[sl]
            edges = self.rod.edges
            cur_len = (xr[edges[:, 1]] - xr[edges[:, 0]]).norm(dim=-1)
            strain = (cur_len - self.rod.rest_lengths).abs() / self.rod.rest_lengths.clamp_min(1e-12)
            out["strain_rms"] = float(strain.square().mean().sqrt().item()) if len(strain) else 0.0
            rm = rod_metrics(xr, edges, self.rod.rest_lengths)
            out["stretch_p99"] = float(rm["stretch_p99"])
        if self.tet is not None:
            sl = self.slices["tet"].sl
            from ..energy.tet_hessian import tet_deformation_det

            j = tet_deformation_det(x[sl], self.tet.tets, self.tet.dm_inv)
            out["inv_tet_frac"] = float((j <= 0.0).float().mean().item())
        return out


def _pcg_solve_f64(
    system: CoupledSystem,
    x: torch.Tensor,
    inertial: torch.Tensor,
    current: torch.Tensor,
    free_idx: torch.Tensor,
    g_free: torch.Tensor,
    h6_free: torch.Tensor,
    *,
    max_cg: int = 200,
    rel_tol: float = 1e-6,
    reg: float = 1e-8,
) -> torch.Tensor:
    """Matrix-free float64 preconditioned CG solving ``(H + reg I) p = -g`` with 3x3 block-Jacobi."""
    rhs = -g_free
    r = rhs.clone()
    # Apply 3x3 block-Jacobi preconditioner via float32/float64 solve_sym3x3
    h6_reg = h6_free.clone()
    h6_reg[:, :3] += reg
    z = solve_sym3x3(h6_reg.float(), r.float()).double()
    p = z.clone()
    rz = float((r * z).sum().item())
    if rz <= 0.0:
        return z
    r0_norm = float(r.norm().item())
    sol = torch.zeros_like(r)
    for _ in range(max_cg):
        ap = system.hvp_f64(x, inertial, current, free_idx, p) + reg * p
        pap = float((p * ap).sum().item())
        if pap <= 1e-30:
            if float(sol.norm().item()) == 0.0:
                return z
            break
        alpha = rz / pap
        sol = sol + alpha * p
        r = r - alpha * ap
        if float(r.norm().item()) <= rel_tol * max(r0_norm, 1e-15):
            break
        z = solve_sym3x3(h6_reg.float(), r.float()).double()
        rz_new = float((r * z).sum().item())
        if rz_new <= 1e-30:
            break
        p = z + (rz_new / rz) * p
        rz = rz_new
    return sol


@torch.no_grad()
def solve_coupled_reference(
    system: CoupledSystem,
    x0: torch.Tensor,
    inertial: torch.Tensor,
    current: torch.Tensor,
    *,
    pin_targets: torch.Tensor | None = None,
    max_iter: int = 60,
    dense_dof_limit: int = 900,
    return_f64: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Exact float64 Newton / Newton-PCG reference solver on the coupled incremental potential.

    Eliminates float32 energy ULP stalling by computing energy, gradient, Hessian (or HVP),
    eigen-projected Levenberg-Marquardt steps, and Armijo backtracking line search strictly
    in float64. For ``3 * n_free <= dense_dof_limit`` (all 28 eval-v2.1 coupled benchmarks),
    solves the exact dense float64 Hessian via ``torch.linalg.eigh``; for larger systems,
    falls back to matrix-free float64 Newton-PCG with 3x3 block-Jacobi preconditioning.
    """
    free = ~system.pinned
    free_idx = free.nonzero().flatten()
    x = x0.detach().to(device=system.device, dtype=torch.float64).clone()
    i64 = inertial.detach().to(device=system.device, dtype=torch.float64)
    c64 = current.detach().to(device=system.device, dtype=torch.float64)
    pin_t64 = None if pin_targets is None else pin_targets.detach().to(device=system.device, dtype=torch.float64)
    if pin_t64 is not None and bool(system.pinned.any()):
        x[system.pinned] = pin_t64

    e0_t, g0_t, h0_t = system.eval_f64(x, i64, c64, need_grad=True, need_hess_diag=True)
    assert g0_t is not None and h0_t is not None
    e0 = float(e0_t.item())
    if free_idx.numel() == 0:
        out_x = x if return_f64 else x.float()
        return out_x, {
            "e0": e0, "e_star": e0, "g0_rms": 0.0, "g_star_rms": 0.0,
            "pre_g0": 0.0, "pre_g_star": 0.0, "rel_pre_g": 0.0,
            "true_newton_dx_max_m": 0.0, "newton_iters": 0.0,
        }

    g0_free = g0_t[free_idx]
    g0_rms = float(g0_free.square().mean().sqrt().item())
    h0_diag = ((h0_t[free_idx, 0] + h0_t[free_idx, 1] + h0_t[free_idx, 2]) / 3.0).clamp_min(1e-12).unsqueeze(-1)
    pre_g0 = float((g0_free * h0_diag.rsqrt()).square().mean().sqrt().item())
    if g0_rms <= 1e-12 or pre_g0 <= 1e-12:
        out_x = x if return_f64 else x.float()
        return out_x, {
            "e0": e0, "e_star": e0, "g0_rms": g0_rms, "g_star_rms": g0_rms,
            "pre_g0": pre_g0, "pre_g_star": pre_g0, "rel_pre_g": 0.0,
            "true_newton_dx_max_m": 0.0, "newton_iters": 0.0,
        }

    # Tet inversion barrier during line search (only enforced if starting configuration is inversion-free)
    tet_guard = False
    tet_sl: slice | None = None
    tet_tets: torch.Tensor | None = None
    tet_dm_inv64: torch.Tensor | None = None
    if system.tet is not None:
        tet_sl = system.slices["tet"].sl
        tet_tets = system.tet.tets
        tet_dm_inv64 = system.tet.dm_inv.to(dtype=torch.float64)
        j0 = tet_deformation_det(x[tet_sl], tet_tets, tet_dm_inv64)
        tet_guard = bool((j0 > 0.0).all().item())

    # Surface intersection guard during line search (when surface IPC is enabled & start is intersection-free)
    surface_guard = (
        system.surface_ipc_engine is not None
        and system.count_surface_intersections(x) == 0
    )

    m = int(free_idx.numel()) * 3
    use_dense = m <= dense_dof_limit
    # Cap Newton iterations at a sensible upper bound (quadratic convergence usually needs 4-15 iters)
    n_steps = max(1, min(int(max_iter), 80))
    cur_e = e0
    iters_used = 0
    true_dx_max = float("inf")
    converged_early = False
    last_g_rms = g0_rms
    last_pre_g = pre_g0

    for it in range(n_steps):
        iters_used = it + 1
        if use_dense:
            e_t, g_flat, h_mat = system.full_hessian_f64(x, i64, c64, free_idx)
            cur_e = float(e_t.item())
            g_rms = float(g_flat.square().mean().sqrt().item())
            if not (torch.isfinite(e_t) and bool(torch.isfinite(g_flat).all()) and bool(torch.isfinite(h_mat).all())):
                break

            h_diag_vec = h_mat.diagonal().reshape(-1, 3).mean(dim=-1).clamp_min(1e-12)
            pre_g = float((g_flat.reshape(-1, 3) * h_diag_vec.rsqrt()[:, None]).square().mean().sqrt().item())
            rel_pre = pre_g / max(pre_g0, 1e-12)
            diag_abs = h_mat.diagonal().abs()
            reg_vec = (1e-12 * diag_abs).clamp_min(1e-10)
            floor = max(1e-14 * float(diag_abs.max().item()), 1e-10)

            # Fast Cholesky path when H is already SPD; fall back to exact eigh when indefinite or LM needed
            h_reg = h_mat.clone()
            h_reg.diagonal().add_(reg_vec)
            chol, info_c = torch.linalg.cholesky_ex(h_reg)
            evals: torch.Tensor | None = None
            evecs: torch.Tensor | None = None
            proj_g: torch.Tensor | None = None
            if int(info_c.item()) == 0:
                dx_true_flat = -torch.cholesky_solve(g_flat[:, None], chol).squeeze(-1)
            else:
                evals, evecs = torch.linalg.eigh(h_mat)
                proj_g = evecs.T @ g_flat
                dx_true_flat = -(evecs @ (proj_g / evals.abs().clamp_min(floor)))
            true_dx_max = float(dx_true_flat.reshape(-1, 3).norm(dim=-1).max().item())
            last_g_rms = g_rms
            last_pre_g = pre_g

            if (
                (rel_pre <= 1e-6 and true_dx_max <= 1e-7)
                or (rel_pre <= 1e-4 and true_dx_max <= 1e-8)
                or g_rms <= 1e-9
            ):
                converged_early = True
                break

            # Try exact SPD-projected / saddle-free Newton step first, escalating LM damping if needed
            accepted = False
            lam_candidates = (0.0, 1e-6, 1e-4, 1e-2, 1.0, 1e2, 1e4, 1e6)
            for lam in lam_candidates:
                if lam == 0.0:
                    p_flat = dx_true_flat
                else:
                    if evals is None or evecs is None or proj_g is None:
                        evals, evecs = torch.linalg.eigh(h_mat)
                        proj_g = evecs.T @ g_flat
                    p_flat = -(evecs @ (proj_g / (evals.abs().clamp_min(floor) + lam)))
                slope = float((g_flat * p_flat).sum().item())
                if slope >= 0.0:
                    continue
                p_3d = p_flat.reshape(-1, 3)
                alpha = 1.0
                for _ls in range(28):
                    xc = x.clone()
                    xc[free_idx] = x[free_idx] + alpha * p_3d
                    if tet_guard and tet_sl is not None and tet_tets is not None and tet_dm_inv64 is not None:
                        jc = tet_deformation_det(xc[tet_sl], tet_tets, tet_dm_inv64)
                        if not bool((jc > 0.0).all().item()):
                            alpha *= 0.5
                            continue
                    if surface_guard and system.count_surface_intersections(xc) > 0:
                        alpha *= 0.5
                        continue
                    ec = system.energy_f64(xc, i64, c64)
                    ec_val = float(ec.item())
                    if torch.isfinite(ec) and ec_val <= cur_e + 1e-4 * alpha * slope + 1e-13 * max(abs(cur_e), 1.0):
                        x = xc
                        cur_e = ec_val
                        accepted = True
                        break
                    alpha *= 0.5
                if accepted:
                    break
            if not accepted:
                break
        else:
            e_t, g_full, h6 = system.eval_f64(x, i64, c64, need_grad=True, need_hess_diag=True)
            assert g_full is not None and h6 is not None
            cur_e = float(e_t.item())
            g_free = g_full[free_idx]
            g_rms = float(g_free.square().mean().sqrt().item())
            hd = ((h6[free_idx, 0] + h6[free_idx, 1] + h6[free_idx, 2]) / 3.0).clamp_min(1e-12).unsqueeze(-1)
            pre_g = float((g_free * hd.rsqrt()).square().mean().sqrt().item())
            rel_pre = pre_g / max(pre_g0, 1e-12)
            if (rel_pre <= 1e-7 and true_dx_max <= 1e-7) or g_rms <= 1e-9:
                break
            p_3d = _pcg_solve_f64(system, x, i64, c64, free_idx, g_free, h6[free_idx], max_cg=200)
            true_dx_max = float(p_3d.norm(dim=-1).max().item())
            slope = float((g_free * p_3d).sum().item())
            if slope >= 0.0:
                p_3d = -solve_sym3x3(h6[free_idx].float(), g_free.float()).double()
                slope = float((g_free * p_3d).sum().item())
            alpha = 1.0
            accepted = False
            for _ls in range(28):
                xc = x.clone()
                xc[free_idx] = x[free_idx] + alpha * p_3d
                if tet_guard and tet_sl is not None and tet_tets is not None and tet_dm_inv64 is not None:
                    jc = tet_deformation_det(xc[tet_sl], tet_tets, tet_dm_inv64)
                    if not bool((jc > 0.0).all().item()):
                        alpha *= 0.5
                        continue
                if surface_guard and system.count_surface_intersections(xc) > 0:
                    alpha *= 0.5
                    continue
                ec = system.energy_f64(xc, i64, c64)
                ec_val = float(ec.item())
                if torch.isfinite(ec) and ec_val <= cur_e + 1e-4 * alpha * slope + 1e-13 * max(abs(cur_e), 1.0):
                    x = xc
                    cur_e = ec_val
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                break

    if converged_early:
        e_star = cur_e
        g_star_rms = last_g_rms
        pre_g_star = last_pre_g
        true_dx_final = true_dx_max
    else:
        final_diag = system.true_newton_dx_f64(x, i64, c64, dense_dof_limit=dense_dof_limit)
        e_star = final_diag["energy_f64"]
        g_star_rms = final_diag["g_rms"]
        pre_g_star = final_diag["pre_g_rms"]
        true_dx_final = final_diag["true_dx_max_m"]
    if not (torch.isfinite(x).all() and e_star <= e0 + 1e-11 * max(abs(e0), 1.0)):
        base = x0.detach().to(device=system.device, dtype=torch.float64 if return_f64 else torch.float32).clone()
        if pin_targets is not None and bool(system.pinned.any()):
            base[system.pinned] = pin_targets.to(device=base.device, dtype=base.dtype)
        return base, {
            "e0": e0, "e_star": e0, "g0_rms": g0_rms, "g_star_rms": g0_rms,
            "pre_g0": pre_g0, "pre_g_star": pre_g0, "rel_pre_g": 1.0,
            "true_newton_dx_max_m": float("inf"), "newton_iters": float(iters_used),
        }

    out_x = x if return_f64 else x.float()
    return out_x, {
        "e0": e0,
        "e_star": e_star,
        "g0_rms": g0_rms,
        "g_star_rms": g_star_rms,
        "pre_g0": pre_g0,
        "pre_g_star": pre_g_star,
        "rel_pre_g": pre_g_star / max(pre_g0, 1e-12),
        "true_newton_dx_max_m": true_dx_final,
        "newton_iters": float(iters_used),
    }


__all__ = [
    "ABDSurfaceMesh",
    "BodyVertexCoupling",
    "CoupledSystem",
    "RigidConsistentDAT",
    "RigidDATResult",
    "SubdomainSlice",
    "SurfaceContactTerms",
    "SurfaceIPCConfig",
    "UnifiedSurfaceIPC",
    "VertexSpringCoupling",
    "solve_coupled_reference",
]
