"""Fixed 20-scene Coupled OOD Crucible (ABD+Cloth, ABD+Tet, Rod+Cloth, Rod+ABD, 4-Way Composite).

Strictly isolated from training generators: deterministic analytical/procedural scenes
spanning stiffness ratios up to 1e5 and mass ratios up to 1e3, evaluated on one unified
same-graph potential with zero family-ID features.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ..checkpoint import load_optimizer
from ..config import Material, PhysicsConfig
from ..energy.tet_hessian import HeterogeneousTetSystem
from ..model import ModelBuilder
from ..nn import build_graph as build_foundation_graph
from ..nn import fused_backend
from ..physics.abd import ABDSystem, BallJoint, RevoluteJoint
from ..physics.coupled import (
    BodyVertexCoupling,
    CoupledSystem,
    VertexSpringCoupling,
    solve_coupled_reference,
)
from ..physics.rod import RodSystem
from ..scenes import _cuboid_tets


@dataclass(frozen=True)
class CoupledCrucibleSpec:
    name: str
    combination: str
    system: CoupledSystem
    frames: int
    K: int
    stiffness_span: float
    mass_ratio: float


def _make_cloth_grid(
    nx: int,
    ny: int,
    *,
    width: float,
    height: float,
    origin: tuple[float, float, float],
    plane: str = "xy",
    dt: float = 1.0 / 60.0,
    density: float = 0.2,
    tri_ke: float = 20.0,
    tri_ka: float = 40.0,
    edge_ke: float = 1e-3,
    pinned_mask: torch.Tensor | None = None,
    device: torch.device,
):
    xs = torch.linspace(0.0, width, nx, device=device, dtype=torch.float32)
    ys = torch.linspace(0.0, height, ny, device=device, dtype=torch.float32)
    gx, gy = torch.meshgrid(xs, ys, indexing="ij")
    ox, oy, oz = origin
    if plane == "xy":
        rest = torch.stack((ox + gx.reshape(-1), oy - gy.reshape(-1), torch.full((nx * ny,), oz, device=device)), dim=-1)
    elif plane == "xz":
        rest = torch.stack((ox + gx.reshape(-1), torch.full((nx * ny,), oy, device=device), oz + gy.reshape(-1)), dim=-1)
    else:
        raise ValueError(f"Unknown plane {plane!r}")
    ids = torch.arange(nx * ny, device=device, dtype=torch.long).reshape(nx, ny)
    f1 = torch.stack((ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:]), dim=-1).reshape(-1, 3)
    f2 = torch.stack((ids[:-1, :-1], ids[1:, 1:], ids[:-1, 1:]), dim=-1).reshape(-1, 3)
    faces = torch.cat((f1, f2), dim=0)
    pins = torch.zeros(nx * ny, dtype=torch.bool, device=device) if pinned_mask is None else pinned_mask.to(device=device, dtype=torch.bool)
    mat = Material(density=density, tri_ke=tri_ke, tri_ka=tri_ka, edge_ke=edge_ke, friction=0.3)
    phys = PhysicsConfig(dt=dt, gravity=9.81, cloth_contact_stiffness=0.0, body_contact_stiffness=0.0)
    model = ModelBuilder(rest, faces, pinned=pins).build(mat, phys)
    return model, ids


def _make_tet_cuboid(
    cells: tuple[int, int, int],
    cell: float,
    *,
    origin: tuple[float, float, float],
    dt: float = 1.0 / 60.0,
    young: float = 5e4,
    nu: float = 0.45,
    density: float = 1000.0,
    stiff_ratio: float = 1.0,
    pinned_fn=None,
    has_ground: bool = False,
    ground_y: float = 0.0,
    ground_k: float = 1e4,
    device: torch.device,
):
    rest_np, tets_np = _cuboid_tets(*cells, cell)
    rest_np = rest_np + np.asarray(origin, dtype=np.float64)
    rest = torch.as_tensor(rest_np, dtype=torch.float32, device=device)
    tets = torch.as_tensor(tets_np, dtype=torch.long, device=device)
    pinned = torch.zeros(len(rest), dtype=torch.bool, device=device) if pinned_fn is None else pinned_fn(rest)
    mu_base = young / (2.0 * (1.0 + nu))
    lam_base = young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)) + mu_base
    if stiff_ratio > 1.0:
        cx = rest[tets].mean(dim=1)[:, 0]
        lo, hi = cx.min(), cx.max()
        t = ((cx - lo) / (hi - lo).clamp_min(1e-6))
        bands = ((t * 4.0).long() % 2).float()
        scale = torch.where(bands > 0.5, torch.full_like(t, stiff_ratio), torch.ones_like(t))
    else:
        scale = torch.ones(len(tets), dtype=torch.float32, device=device)
    tet_mu = (mu_base * scale).contiguous()
    tet_lam = (lam_base * scale).contiguous()
    tet_den = torch.full((len(tets),), density, dtype=torch.float32, device=device)
    return HeterogeneousTetSystem(
        rest=rest,
        tets=tets,
        tet_mu=tet_mu,
        tet_lam=tet_lam,
        tet_density=tet_den,
        pinned=pinned,
        dt=dt,
        gravity=9.81,
        has_ground=has_ground,
        ground_y=ground_y,
        ground_k=ground_k,
    )


def _make_rod_chain(
    start: tuple[float, float, float],
    end: tuple[float, float, float],
    n_verts: int,
    *,
    dt: float = 1.0 / 60.0,
    k_stretch: float = 1e5,
    k_bend: float = 1.0,
    mass_per_len: float = 0.2,
    pin_start: bool = True,
    pin_end: bool = False,
    has_ground: bool = False,
    ground_y: float = 0.0,
    ground_k: float = 1e4,
    device: torch.device,
) -> RodSystem:
    t = torch.linspace(0.0, 1.0, n_verts, device=device, dtype=torch.float32).unsqueeze(-1)
    p0 = torch.tensor(start, dtype=torch.float32, device=device)
    p1 = torch.tensor(end, dtype=torch.float32, device=device)
    rest = p0 + t * (p1 - p0)
    idx = torch.arange(n_verts, device=device, dtype=torch.long)
    edges = torch.stack((idx[:-1], idx[1:]), dim=1)
    hinges = torch.stack((idx[:-2], idx[1:-1], idx[2:]), dim=1)
    seg_len = (rest[edges[:, 1]] - rest[edges[:, 0]]).norm(dim=-1)
    mass = torch.zeros(n_verts, dtype=torch.float32, device=device)
    mass.index_add_(0, edges[:, 0], 0.5 * mass_per_len * seg_len)
    mass.index_add_(0, edges[:, 1], 0.5 * mass_per_len * seg_len)
    pinned = torch.zeros(n_verts, dtype=torch.bool, device=device)
    if pin_start:
        pinned[0] = True
    if pin_end:
        pinned[-1] = True
    return RodSystem(
        rest=rest,
        edges=edges,
        hinges=hinges,
        stretch_stiffness=torch.full((len(edges),), k_stretch, dtype=torch.float32, device=device),
        bend_stiffness=torch.full((len(hinges),), k_bend, dtype=torch.float32, device=device),
        mass=mass,
        pinned=pinned,
        dt=dt,
        gravity=9.81,
        has_ground=has_ground,
        ground_y=ground_y,
        ground_k=ground_k,
    )


def _make_rod_grid(
    nx: int,
    ny: int,
    *,
    width: float,
    height: float,
    origin: tuple[float, float, float],
    dt: float = 1.0 / 60.0,
    k_stretch: float = 1e5,
    k_bend: float = 1.0,
    mass_per_len: float = 0.25,
    device: torch.device,
) -> tuple[RodSystem, torch.Tensor]:
    xs = torch.linspace(0.0, width, nx, device=device, dtype=torch.float32)
    ys = torch.linspace(0.0, height, ny, device=device, dtype=torch.float32)
    gx, gy = torch.meshgrid(xs, ys, indexing="ij")
    ox, oy, oz = origin
    rest = torch.stack((ox + gx.reshape(-1), oy - gy.reshape(-1), torch.full((nx * ny,), oz, device=device)), dim=-1)
    ids = torch.arange(nx * ny, device=device, dtype=torch.long).reshape(nx, ny)
    eh = torch.stack((ids[:-1, :].reshape(-1), ids[1:, :].reshape(-1)), dim=1)
    ev = torch.stack((ids[:, :-1].reshape(-1), ids[:, 1:].reshape(-1)), dim=1)
    edges = torch.cat((eh, ev), dim=0)
    hh = torch.stack((ids[:-2, :].reshape(-1), ids[1:-1, :].reshape(-1), ids[2:, :].reshape(-1)), dim=1)
    hv = torch.stack((ids[:, :-2].reshape(-1), ids[:, 1:-1].reshape(-1), ids[:, 2:].reshape(-1)), dim=1)
    hinges = torch.cat((hh, hv), dim=0)
    seg_len = (rest[edges[:, 1]] - rest[edges[:, 0]]).norm(dim=-1)
    mass = torch.zeros(nx * ny, dtype=torch.float32, device=device)
    mass.index_add_(0, edges[:, 0], 0.5 * mass_per_len * seg_len)
    mass.index_add_(0, edges[:, 1], 0.5 * mass_per_len * seg_len)
    pinned = torch.zeros(nx * ny, dtype=torch.bool, device=device)
    pinned[ids[:, 0]] = True
    rod = RodSystem(
        rest=rest,
        edges=edges,
        hinges=hinges,
        stretch_stiffness=torch.full((len(edges),), k_stretch, dtype=torch.float32, device=device),
        bend_stiffness=torch.full((len(hinges),), k_bend, dtype=torch.float32, device=device),
        mass=mass,
        pinned=pinned,
        dt=dt,
        gravity=9.81,
    )
    return rod, ids


def _multi_strand_rod(
    starts: list[tuple[float, float, float]],
    ends: list[tuple[float, float, float]],
    verts_per_strand: int,
    *,
    dt: float = 1.0 / 60.0,
    k_stretch: float = 1e5,
    k_bend: float = 1.0,
    mass_per_len: float = 0.15,
    pin_starts: bool = True,
    device: torch.device,
) -> tuple[RodSystem, list[int]]:
    rest_parts, edge_parts, hinge_parts, pin_parts = [], [], [], []
    end_ids: list[int] = []
    off = 0
    for s, e in zip(starts, ends):
        t = torch.linspace(0.0, 1.0, verts_per_strand, device=device, dtype=torch.float32).unsqueeze(-1)
        p0 = torch.tensor(s, dtype=torch.float32, device=device)
        p1 = torch.tensor(e, dtype=torch.float32, device=device)
        rest_parts.append(p0 + t * (p1 - p0))
        idx = torch.arange(verts_per_strand, device=device, dtype=torch.long) + off
        edge_parts.append(torch.stack((idx[:-1], idx[1:]), dim=1))
        hinge_parts.append(torch.stack((idx[:-2], idx[1:-1], idx[2:]), dim=1))
        pin = torch.zeros(verts_per_strand, dtype=torch.bool, device=device)
        if pin_starts:
            pin[0] = True
        pin_parts.append(pin)
        end_ids.append(off + verts_per_strand - 1)
        off += verts_per_strand
    rest = torch.cat(rest_parts, dim=0)
    edges = torch.cat(edge_parts, dim=0)
    hinges = torch.cat(hinge_parts, dim=0)
    pinned = torch.cat(pin_parts, dim=0)
    seg_len = (rest[edges[:, 1]] - rest[edges[:, 0]]).norm(dim=-1)
    mass = torch.zeros(len(rest), dtype=torch.float32, device=device)
    mass.index_add_(0, edges[:, 0], 0.5 * mass_per_len * seg_len)
    mass.index_add_(0, edges[:, 1], 0.5 * mass_per_len * seg_len)
    rod = RodSystem(
        rest=rest,
        edges=edges,
        hinges=hinges,
        stretch_stiffness=torch.full((len(edges),), k_stretch, dtype=torch.float32, device=device),
        bend_stiffness=torch.full((len(hinges),), k_bend, dtype=torch.float32, device=device),
        mass=mass,
        pinned=pinned,
        dt=dt,
        gravity=9.81,
    )
    return rod, end_ids


def build_coupled_crucibles(device: torch.device | str = "cuda") -> list[CoupledCrucibleSpec]:
    """Construct the fixed 20-scene Coupled OOD Crucible spanning all 5 coupling combinations."""
    dev = torch.device(device)
    specs: list[CoupledCrucibleSpec] = []

    # ------------------------------------------------------------------
    # Group 1: ABD + Cloth (4 scenes)
    # ------------------------------------------------------------------
    # 1. Rigid ABD bar holding a draping cloth sheet (stiff_span ~ 1e4)
    dt = 1.0 / 60.0
    cloth1, ids1 = _make_cloth_grid(12, 12, width=0.44, height=0.44, origin=(-0.22, 0.5, 0.0), dt=dt, tri_ke=15.0, tri_ka=30.0, device=dev)
    bar_ext = torch.tensor([[0.50, 0.04, 0.04]], dtype=torch.float32, device=dev)
    abd1 = ABDSystem(
        lengths=torch.tensor([0.25], device=dev),
        masses=torch.tensor([2.0], device=dev),
        extents=bar_ext,
        kappa=torch.tensor([1e6], device=dev),
        dt=dt,
        joints=(
            BallJoint(
                body_a=torch.tensor([0], device=dev),
                local_a=torch.tensor([[-0.25, 0.0, 0.0]], device=dev),
                stiffness=torch.tensor([1e6], device=dev),
                world_b=torch.tensor([[-0.25, 0.5, 0.0]], device=dev),
                dtype=torch.float32, device=dev,
            ),
        ),
        dtype=torch.float32, device=dev,
    )
    q1 = abd1.rest_positions(torch.tensor([[0.0, 0.5, 0.0]], device=dev))
    top_v1 = ids1[:, 0]
    local_a1 = cloth1.rest[top_v1] - torch.tensor([0.0, 0.5, 0.0], device=dev)
    bv1 = BodyVertexCoupling(
        body_idx=torch.zeros(len(top_v1), dtype=torch.long, device=dev),
        local_a=local_a1,
        vertex_idx=4 + top_v1,
        stiffness=torch.full((len(top_v1),), 5e4, device=dev),
    )
    specs.append(CoupledCrucibleSpec(
        "coupled_abd_cloth_drape_dt60", "abd+cloth",
        CoupledSystem(name="coupled_abd_cloth_drape_dt60", dt=dt, device=dev, abd=abd1, abd_x0=q1, cloth_model=cloth1, body_vertex_couplings=[bv1], stiffness_span=1e4, mass_ratio=50.0, combination="abd+cloth"),
        frames=30, K=15, stiffness_span=1e4, mass_ratio=50.0,
    ))

    # 2. 2-link articulated ABD pendulum swinging a cloth cape
    cloth2, ids2 = _make_cloth_grid(10, 12, width=0.30, height=0.36, origin=(0.35, 0.6, 0.0), dt=dt, tri_ke=10.0, tri_ka=20.0, device=dev)
    ext2 = torch.tensor([[0.30, 0.04, 0.04], [0.30, 0.04, 0.04]], dtype=torch.float32, device=dev)
    abd2 = ABDSystem(
        lengths=torch.tensor([0.15, 0.15], device=dev),
        masses=torch.tensor([1.5, 1.5], device=dev),
        extents=ext2,
        kappa=torch.tensor([2e6, 2e6], device=dev),
        dt=dt,
        joints=(
            RevoluteJoint(
                body_a=torch.tensor([0], device=dev),
                local_a=torch.tensor([[-0.15, 0.0, 0.0]], device=dev),
                axis_a=torch.tensor([[0.0, 0.0, 1.0]], device=dev),
                stiffness=torch.tensor([2e6], device=dev),
                stiffness_axis=torch.tensor([2e6], device=dev),
                world_b=torch.tensor([[0.0, 0.6, 0.0]], device=dev),
                world_axis_b=torch.tensor([[0.0, 0.0, 1.0]], device=dev),
                dtype=torch.float32, device=dev,
            ),
            BallJoint(
                body_a=torch.tensor([1], device=dev),
                local_a=torch.tensor([[-0.15, 0.0, 0.0]], device=dev),
                stiffness=torch.tensor([2e6], device=dev),
                body_b=torch.tensor([0], device=dev),
                local_b=torch.tensor([[0.15, 0.0, 0.0]], device=dev),
                dtype=torch.float32, device=dev,
            ),
        ),
        dtype=torch.float32, device=dev,
    )
    q2 = abd2.rest_positions(torch.tensor([[0.15, 0.6, 0.0], [0.45, 0.6, 0.0]], device=dev))
    top_v2 = ids2[:, 0]
    bv2 = BodyVertexCoupling(
        body_idx=torch.ones(len(top_v2), dtype=torch.long, device=dev),
        local_a=cloth2.rest[top_v2] - torch.tensor([0.45, 0.6, 0.0], device=dev),
        vertex_idx=8 + top_v2,
        stiffness=torch.full((len(top_v2),), 1e5, device=dev),
    )
    specs.append(CoupledCrucibleSpec(
        "coupled_abd_cloth_pendulum_dt60", "abd+cloth",
        CoupledSystem(name="coupled_abd_cloth_pendulum_dt60", dt=dt, device=dev, abd=abd2, abd_x0=q2, cloth_model=cloth2, body_vertex_couplings=[bv2], stiffness_span=5e4, mass_ratio=100.0, combination="abd+cloth"),
        frames=30, K=15, stiffness_span=5e4, mass_ratio=100.0,
    ))

    # 3. Heavy ABD rigid jaw clamping thin cloth sheet at dt=1/30 (stiff_span=1e5, mass_ratio=1e3)
    dt30 = 1.0 / 30.0
    cloth3, ids3 = _make_cloth_grid(12, 10, width=0.40, height=0.35, origin=(-0.20, 0.4, 0.0), dt=dt30, density=0.1, tri_ke=10.0, tri_ka=20.0, device=dev)
    abd3 = ABDSystem(
        lengths=torch.tensor([0.20, 0.20], device=dev),
        masses=torch.tensor([15.0, 15.0], device=dev),
        extents=torch.tensor([[0.42, 0.05, 0.05], [0.42, 0.05, 0.05]], device=dev),
        kappa=torch.tensor([5e6, 5e6], device=dev),
        dt=dt30,
        joints=(
            BallJoint(
                body_a=torch.tensor([0], device=dev),
                local_a=torch.tensor([[0.0, 0.0, 0.0]], device=dev),
                stiffness=torch.tensor([5e6], device=dev),
                world_b=torch.tensor([[0.0, 0.4, 0.0]], device=dev),
                dtype=torch.float32, device=dev,
            ),
        ),
        dtype=torch.float32, device=dev,
    )
    q3 = abd3.rest_positions(torch.tensor([[0.0, 0.4, 0.0], [0.0, 0.05, 0.0]], device=dev))
    top_v3 = ids3[:, 0]
    bot_v3 = ids3[:, -1]
    bv3 = BodyVertexCoupling(
        body_idx=torch.cat((torch.zeros(len(top_v3), dtype=torch.long, device=dev), torch.ones(len(bot_v3), dtype=torch.long, device=dev))),
        local_a=torch.cat((cloth3.rest[top_v3] - torch.tensor([0.0, 0.4, 0.0], device=dev), cloth3.rest[bot_v3] - torch.tensor([0.0, 0.05, 0.0], device=dev))),
        vertex_idx=8 + torch.cat((top_v3, bot_v3)),
        stiffness=torch.full((len(top_v3) + len(bot_v3),), 2e5, device=dev),
    )
    specs.append(CoupledCrucibleSpec(
        "coupled_abd_cloth_clamp_dt30", "abd+cloth",
        CoupledSystem(name="coupled_abd_cloth_clamp_dt30", dt=dt30, device=dev, abd=abd3, abd_x0=q3, cloth_model=cloth3, body_vertex_couplings=[bv3], stiffness_span=1e5, mass_ratio=1000.0, combination="abd+cloth"),
        frames=25, K=15, stiffness_span=1e5, mass_ratio=1000.0,
    ))

    # 4. Ultra-light cloth suspended from 1000x heavier ABD frame
    cloth4, ids4 = _make_cloth_grid(12, 12, width=0.40, height=0.40, origin=(-0.20, 0.5, 0.0), dt=dt, density=0.05, tri_ke=25.0, tri_ka=50.0, device=dev)
    abd4 = ABDSystem(
        lengths=torch.tensor([0.22], device=dev),
        masses=torch.tensor([8.0], device=dev),
        extents=torch.tensor([[0.44, 0.06, 0.06]], device=dev),
        kappa=torch.tensor([2e6], device=dev),
        dt=dt,
        joints=(
            BallJoint(
                body_a=torch.tensor([0], device=dev),
                local_a=torch.tensor([[0.0, 0.03, 0.0]], device=dev),
                stiffness=torch.tensor([2e6], device=dev),
                world_b=torch.tensor([[0.0, 0.53, 0.0]], device=dev),
                dtype=torch.float32, device=dev,
            ),
        ),
        dtype=torch.float32, device=dev,
    )
    q4 = abd4.rest_positions(torch.tensor([[0.0, 0.5, 0.0]], device=dev))
    top_v4 = ids4[:, 0]
    bv4 = BodyVertexCoupling(
        body_idx=torch.zeros(len(top_v4), dtype=torch.long, device=dev),
        local_a=cloth4.rest[top_v4] - torch.tensor([0.0, 0.5, 0.0], device=dev),
        vertex_idx=4 + top_v4,
        stiffness=torch.full((len(top_v4),), 1e5, device=dev),
    )
    specs.append(CoupledCrucibleSpec(
        "coupled_abd_cloth_mass1000x_dt60", "abd+cloth",
        CoupledSystem(name="coupled_abd_cloth_mass1000x_dt60", dt=dt, device=dev, abd=abd4, abd_x0=q4, cloth_model=cloth4, body_vertex_couplings=[bv4], stiffness_span=5e4, mass_ratio=1000.0, combination="abd+cloth"),
        frames=30, K=15, stiffness_span=5e4, mass_ratio=1000.0,
    ))

    # ------------------------------------------------------------------
    # Group 2: ABD + Tet (4 scenes)
    # ------------------------------------------------------------------
    # 5. Near-incompressible nu=0.495 tet cantilever loaded by heavy ABD rigid block
    tet5 = _make_tet_cuboid((8, 3, 3), 0.05, origin=(0.0, 0.5, 0.0), dt=dt, young=5e4, nu=0.495, pinned_fn=lambda r: r[:, 0] < 1e-5, device=dev)
    tip5 = (tet5.rest[:, 0] > tet5.rest[:, 0].max() - 1e-4).nonzero().flatten()
    tip5_center = tet5.rest[tip5].mean(dim=0)
    abd5 = ABDSystem(
        lengths=torch.tensor([0.08], device=dev),
        masses=torch.tensor([5.0], device=dev),
        extents=torch.tensor([[0.12, 0.12, 0.12]], device=dev),
        kappa=torch.tensor([5e6], device=dev),
        dt=dt,
        dtype=torch.float32, device=dev,
    )
    c5 = tip5_center + torch.tensor([0.06, 0.0, 0.0], device=dev)
    q5 = abd5.rest_positions(c5.unsqueeze(0))
    bv5 = BodyVertexCoupling(
        body_idx=torch.zeros(len(tip5), dtype=torch.long, device=dev),
        local_a=tet5.rest[tip5] - c5,
        vertex_idx=4 + tip5,
        stiffness=torch.full((len(tip5),), 5e5, device=dev),
    )
    specs.append(CoupledCrucibleSpec(
        "coupled_abd_tet_cantilever_nu495_dt60", "abd+tet",
        CoupledSystem(name="coupled_abd_tet_cantilever_nu495_dt60", dt=dt, device=dev, abd=abd5, abd_x0=q5, tet=tet5, body_vertex_couplings=[bv5], stiffness_span=1e4, mass_ratio=200.0, combination="abd+tet"),
        frames=30, K=15, stiffness_span=1e4, mass_ratio=200.0,
    ))

    # 6. 2-link articulated ABD arm carrying a 1000x heterogeneous soft tet payload
    tet6 = _make_tet_cuboid((6, 3, 3), 0.04, origin=(0.50, 0.50, -0.06), dt=dt, young=2e4, nu=0.45, stiff_ratio=1000.0, device=dev)
    left6 = (tet6.rest[:, 0] < tet6.rest[:, 0].min() + 1e-4).nonzero().flatten()
    abd6 = ABDSystem(
        lengths=torch.tensor([0.13, 0.13], device=dev),
        masses=torch.tensor([2.0, 2.0], device=dev),
        extents=torch.tensor([[0.25, 0.05, 0.05], [0.25, 0.05, 0.05]], device=dev),
        kappa=torch.tensor([5e6, 5e6], device=dev),
        dt=dt,
        joints=(
            RevoluteJoint(
                body_a=torch.tensor([0], device=dev),
                local_a=torch.tensor([[-0.125, 0.0, 0.0]], device=dev),
                axis_a=torch.tensor([[0.0, 0.0, 1.0]], device=dev),
                stiffness=torch.tensor([5e6], device=dev),
                stiffness_axis=torch.tensor([5e6], device=dev),
                world_b=torch.tensor([[0.0, 0.56, 0.0]], device=dev),
                world_axis_b=torch.tensor([[0.0, 0.0, 1.0]], device=dev),
                dtype=torch.float32, device=dev,
            ),
            BallJoint(
                body_a=torch.tensor([1], device=dev),
                local_a=torch.tensor([[-0.125, 0.0, 0.0]], device=dev),
                stiffness=torch.tensor([5e6], device=dev),
                body_b=torch.tensor([0], device=dev),
                local_b=torch.tensor([[0.125, 0.0, 0.0]], device=dev),
                dtype=torch.float32, device=dev,
            ),
        ),
        dtype=torch.float32, device=dev,
    )
    q6 = abd6.rest_positions(torch.tensor([[0.125, 0.56, 0.0], [0.375, 0.56, 0.0]], device=dev))
    bv6 = BodyVertexCoupling(
        body_idx=torch.ones(len(left6), dtype=torch.long, device=dev),
        local_a=tet6.rest[left6] - torch.tensor([0.375, 0.56, 0.0], device=dev),
        vertex_idx=8 + left6,
        stiffness=torch.full((len(left6),), 5e5, device=dev),
    )
    specs.append(CoupledCrucibleSpec(
        "coupled_abd_tet_2link_dt60", "abd+tet",
        CoupledSystem(name="coupled_abd_tet_2link_dt60", dt=dt, device=dev, abd=abd6, abd_x0=q6, tet=tet6, body_vertex_couplings=[bv6], stiffness_span=5e4, mass_ratio=250.0, combination="abd+tet"),
        frames=30, K=15, stiffness_span=5e4, mass_ratio=250.0,
    ))

    # 7. Rigid ABD bone core embedded inside soft tet skin at dt=1/30 (stiff_span=1e5)
    tet7 = _make_tet_cuboid((6, 4, 4), 0.04, origin=(-0.12, 0.30, -0.08), dt=dt30, young=1e4, nu=0.48, device=dev)
    center7 = tet7.rest.mean(dim=0)
    core_v7 = ((tet7.rest - center7).norm(dim=-1) < 0.055).nonzero().flatten()
    if len(core_v7) < 4:
        core_v7 = torch.topk(-(tet7.rest - center7).norm(dim=-1), 8).indices
    abd7 = ABDSystem(
        lengths=torch.tensor([0.10], device=dev),
        masses=torch.tensor([6.0], device=dev),
        extents=torch.tensor([[0.20, 0.06, 0.06]], device=dev),
        kappa=torch.tensor([1e7], device=dev),
        dt=dt30,
        joints=(
            BallJoint(
                body_a=torch.tensor([0], device=dev),
                local_a=torch.tensor([[-0.10, 0.0, 0.0]], device=dev),
                stiffness=torch.tensor([5e6], device=dev),
                world_b=(center7 + torch.tensor([-0.10, 0.0, 0.0], device=dev)).unsqueeze(0),
                dtype=torch.float32, device=dev,
            ),
        ),
        dtype=torch.float32, device=dev,
    )
    q7 = abd7.rest_positions(center7.unsqueeze(0))
    bv7 = BodyVertexCoupling(
        body_idx=torch.zeros(len(core_v7), dtype=torch.long, device=dev),
        local_a=tet7.rest[core_v7] - center7,
        vertex_idx=4 + core_v7,
        stiffness=torch.full((len(core_v7),), 1e6, device=dev),
    )
    specs.append(CoupledCrucibleSpec(
        "coupled_abd_tet_core_skin_dt30", "abd+tet",
        CoupledSystem(name="coupled_abd_tet_core_skin_dt30", dt=dt30, device=dev, abd=abd7, abd_x0=q7, tet=tet7, body_vertex_couplings=[bv7], stiffness_span=1e5, mass_ratio=500.0, combination="abd+tet"),
        frames=25, K=15, stiffness_span=1e5, mass_ratio=500.0,
    ))

    # 8. Rigid ABD block + attached tet bumper dropping onto ground plane
    tet8 = _make_tet_cuboid((4, 3, 4), 0.04, origin=(-0.08, 0.08, -0.08), dt=dt, young=4e4, nu=0.45, has_ground=True, ground_y=0.0, ground_k=2e4, device=dev)
    top8 = (tet8.rest[:, 1] > tet8.rest[:, 1].max() - 1e-4).nonzero().flatten()
    c8 = torch.tensor([0.0, 0.26, 0.0], device=dev)
    abd8 = ABDSystem(
        lengths=torch.tensor([0.08], device=dev),
        masses=torch.tensor([4.0], device=dev),
        extents=torch.tensor([[0.16, 0.12, 0.16]], device=dev),
        kappa=torch.tensor([5e6], device=dev),
        dt=dt,
        ground_y=0.0, ground_k=2e4,
        dtype=torch.float32, device=dev,
    )
    q8 = abd8.rest_positions(c8.unsqueeze(0))
    v8_abd = torch.tensor([[0.0, -0.8, 0.0]], device=dev).expand(4, 3).clone()
    v8_tet = torch.tensor([[0.0, -0.8, 0.0]], device=dev).expand(len(tet8.rest), 3).clone()
    bv8 = BodyVertexCoupling(
        body_idx=torch.zeros(len(top8), dtype=torch.long, device=dev),
        local_a=tet8.rest[top8] - c8,
        vertex_idx=4 + top8,
        stiffness=torch.full((len(top8),), 5e5, device=dev),
    )
    specs.append(CoupledCrucibleSpec(
        "coupled_abd_tet_drop_impact_dt60", "abd+tet",
        CoupledSystem(name="coupled_abd_tet_drop_impact_dt60", dt=dt, device=dev, abd=abd8, abd_x0=q8, abd_v0=v8_abd, tet=tet8, tet_v0=v8_tet, body_vertex_couplings=[bv8], stiffness_span=1e4, mass_ratio=200.0, combination="abd+tet"),
        frames=30, K=15, stiffness_span=1e4, mass_ratio=200.0,
    ))

    # ------------------------------------------------------------------
    # Group 3: Rod + Cloth (4 scenes)
    # ------------------------------------------------------------------
    # 9. Stiff 1D pole/cable stitched along cloth flag edge (1e5:1 stretch/bend)
    # Deterministic smooth 0.5 mm out-of-plane buckling mode (zero at the x=0 flagpole seam)
    # breaks the unstable planar z=0 saddle so the reference converges to the true 3D minimum.
    cloth9, ids9 = _make_cloth_grid(12, 12, width=0.44, height=0.44, origin=(0.0, 0.60, 0.0), dt=dt, tri_ke=15.0, tri_ka=30.0, device=dev)
    cloth9_x0 = cloth9.rest.clone()
    z_mode9 = (
        5e-4
        * torch.sin(math.pi * (cloth9_x0[:, 0] / 0.44).clamp(0.0, 1.0))
        * (1.0 - ((cloth9_x0[:, 1] - 0.16) / 0.44).clamp(0.0, 1.0))
    )
    cloth9_x0[:, 2] = cloth9_x0[:, 2] + z_mode9
    rod9 = _make_rod_chain((0.0, 0.60, 0.0), (0.0, 0.16, 0.0), 12, dt=dt, k_stretch=1e5, k_bend=5.0, pin_start=True, device=dev)
    n_c9 = len(cloth9.rest)
    sp9 = VertexSpringCoupling(
        vertex_a=ids9[0, :],
        vertex_b=n_c9 + torch.arange(12, device=dev),
        stiffness=torch.full((12,), 5e4, device=dev),
    )
    specs.append(CoupledCrucibleSpec(
        "coupled_rod_cloth_flag_dt60", "rod+cloth",
        CoupledSystem(name="coupled_rod_cloth_flag_dt60", dt=dt, device=dev, cloth_model=cloth9, cloth_x0=cloth9_x0, rod=rod9, vertex_spring_couplings=[sp9], stiffness_span=1e5, mass_ratio=20.0, combination="rod+cloth"),
        frames=30, K=15, stiffness_span=1e5, mass_ratio=20.0,
    ))

    # 10. 4 stiff suspension cables tethered to a horizontal cloth canopy
    cloth10, ids10 = _make_cloth_grid(12, 12, width=0.44, height=0.44, origin=(-0.22, 0.40, -0.22), plane="xz", dt=dt, tri_ke=20.0, tri_ka=40.0, device=dev)
    corners10 = [ids10[0, 0], ids10[0, -1], ids10[-1, 0], ids10[-1, -1]]
    starts10 = [(-0.22, 0.85, -0.22), (-0.22, 0.85, 0.22), (0.22, 0.85, -0.22), (0.22, 0.85, 0.22)]
    ends10 = [tuple(cloth10.rest[int(c)].tolist()) for c in corners10]
    rod10, rod_ends10 = _multi_strand_rod(starts10, ends10, 12, dt=dt, k_stretch=1e5, k_bend=1.0, device=dev)
    n_c10 = len(cloth10.rest)
    sp10 = VertexSpringCoupling(
        vertex_a=torch.tensor([int(c) for c in corners10], dtype=torch.long, device=dev),
        vertex_b=n_c10 + torch.tensor(rod_ends10, dtype=torch.long, device=dev),
        stiffness=torch.full((4,), 1e5, device=dev),
    )
    specs.append(CoupledCrucibleSpec(
        "coupled_rod_cloth_parachute_dt60", "rod+cloth",
        CoupledSystem(name="coupled_rod_cloth_parachute_dt60", dt=dt, device=dev, cloth_model=cloth10, rod=rod10, vertex_spring_couplings=[sp10], stiffness_span=1e5, mass_ratio=30.0, combination="rod+cloth"),
        frames=30, K=15, stiffness_span=1e5, mass_ratio=30.0,
    ))

    # 11. Horizontal stiff cable rail with cloth curtain suspended at dt=1/30
    cloth11, ids11 = _make_cloth_grid(14, 10, width=0.52, height=0.36, origin=(-0.26, 0.50, 0.0), dt=dt30, tri_ke=15.0, tri_ka=30.0, device=dev)
    rod11 = _make_rod_chain((-0.26, 0.50, 0.0), (0.26, 0.50, 0.0), 14, dt=dt30, k_stretch=2e5, k_bend=2.0, pin_start=True, pin_end=True, device=dev)
    n_c11 = len(cloth11.rest)
    sp11 = VertexSpringCoupling(
        vertex_a=ids11[:, 0],
        vertex_b=n_c11 + torch.arange(14, device=dev),
        stiffness=torch.full((14,), 1e5, device=dev),
    )
    specs.append(CoupledCrucibleSpec(
        "coupled_rod_cloth_curtain_dt30", "rod+cloth",
        CoupledSystem(name="coupled_rod_cloth_curtain_dt30", dt=dt30, device=dev, cloth_model=cloth11, rod=rod11, vertex_spring_couplings=[sp11], stiffness_span=1e5, mass_ratio=25.0, combination="rod+cloth"),
        frames=25, K=15, stiffness_span=1e5, mass_ratio=25.0,
    ))

    # 12. 1D rod grid frame coupled to soft cloth membrane
    cloth12, ids12 = _make_cloth_grid(10, 10, width=0.36, height=0.36, origin=(-0.18, 0.55, 0.0), dt=dt, tri_ke=10.0, tri_ka=20.0, device=dev)
    rod12, rids12 = _make_rod_grid(10, 10, width=0.36, height=0.36, origin=(-0.18, 0.55, 0.0), dt=dt, k_stretch=1e5, k_bend=1.0, device=dev)
    n_c12 = len(cloth12.rest)
    tie_c = ids12[::3, ::3].reshape(-1)
    tie_r = rids12[::3, ::3].reshape(-1)
    sp12 = VertexSpringCoupling(
        vertex_a=tie_c,
        vertex_b=n_c12 + tie_r,
        stiffness=torch.full((len(tie_c),), 5e4, device=dev),
    )
    specs.append(CoupledCrucibleSpec(
        "coupled_rod_cloth_net_sail_dt60", "rod+cloth",
        CoupledSystem(name="coupled_rod_cloth_net_sail_dt60", dt=dt, device=dev, cloth_model=cloth12, rod=rod12, vertex_spring_couplings=[sp12], stiffness_span=1e5, mass_ratio=15.0, combination="rod+cloth"),
        frames=30, K=15, stiffness_span=1e5, mass_ratio=15.0,
    ))

    # ------------------------------------------------------------------
    # Group 4: Rod + ABD (4 scenes)
    # ------------------------------------------------------------------
    # 13. Stiff cable suspending a heavy ABD rigid block (mass_ratio ~ 1000)
    rod13 = _make_rod_chain((0.0, 1.0, 0.0), (0.0, 0.45, 0.0), 18, dt=dt, k_stretch=2e5, k_bend=2.0, mass_per_len=0.05, pin_start=True, device=dev)
    abd13 = ABDSystem(
        lengths=torch.tensor([0.10], device=dev),
        masses=torch.tensor([12.0], device=dev),
        extents=torch.tensor([[0.18, 0.14, 0.18]], device=dev),
        kappa=torch.tensor([5e6], device=dev),
        dt=dt,
        dtype=torch.float32, device=dev,
    )
    c13 = torch.tensor([0.0, 0.38, 0.0], device=dev)
    q13 = abd13.rest_positions(c13.unsqueeze(0))
    bv13 = BodyVertexCoupling(
        body_idx=torch.tensor([0], device=dev),
        local_a=torch.tensor([[0.0, 0.07, 0.0]], device=dev),
        vertex_idx=torch.tensor([4 + 17], device=dev),
        stiffness=torch.tensor([5e5], device=dev),
    )
    specs.append(CoupledCrucibleSpec(
        "coupled_rod_abd_crane_dt60", "rod+abd",
        CoupledSystem(name="coupled_rod_abd_crane_dt60", dt=dt, device=dev, abd=abd13, abd_x0=q13, rod=rod13, body_vertex_couplings=[bv13], stiffness_span=1e5, mass_ratio=1000.0, combination="rod+abd"),
        frames=30, K=15, stiffness_span=1e5, mass_ratio=1000.0,
    ))

    # 14. Dual cables cradling a 2-body articulated ABD payload
    rod14, ends14 = _multi_strand_rod([(-0.20, 0.90, 0.0), (0.20, 0.90, 0.0)], [(-0.20, 0.40, 0.0), (0.20, 0.40, 0.0)], 14, dt=dt, k_stretch=1e5, k_bend=1.0, device=dev)
    abd14 = ABDSystem(
        lengths=torch.tensor([0.12, 0.12], device=dev),
        masses=torch.tensor([3.0, 3.0], device=dev),
        extents=torch.tensor([[0.20, 0.08, 0.08], [0.20, 0.08, 0.08]], device=dev),
        kappa=torch.tensor([3e6, 3e6], device=dev),
        dt=dt,
        joints=(
            BallJoint(
                body_a=torch.tensor([1], device=dev),
                local_a=torch.tensor([[-0.10, 0.0, 0.0]], device=dev),
                stiffness=torch.tensor([3e6], device=dev),
                body_b=torch.tensor([0], device=dev),
                local_b=torch.tensor([[0.10, 0.0, 0.0]], device=dev),
                dtype=torch.float32, device=dev,
            ),
        ),
        dtype=torch.float32, device=dev,
    )
    q14 = abd14.rest_positions(torch.tensor([[-0.10, 0.36, 0.0], [0.10, 0.36, 0.0]], device=dev))
    bv14 = BodyVertexCoupling(
        body_idx=torch.tensor([0, 1], device=dev),
        local_a=torch.tensor([[-0.10, 0.04, 0.0], [0.10, 0.04, 0.0]], device=dev),
        vertex_idx=8 + torch.tensor(ends14, dtype=torch.long, device=dev),
        stiffness=torch.tensor([3e5, 3e5], device=dev),
    )
    specs.append(CoupledCrucibleSpec(
        "coupled_rod_abd_sling_dt60", "rod+abd",
        CoupledSystem(name="coupled_rod_abd_sling_dt60", dt=dt, device=dev, abd=abd14, abd_x0=q14, rod=rod14, body_vertex_couplings=[bv14], stiffness_span=5e4, mass_ratio=400.0, combination="rod+abd"),
        frames=30, K=15, stiffness_span=5e4, mass_ratio=400.0,
    ))

    # 15. Multi-strand cables pulling a 3-link ABD mechanism at dt=1/30
    rod15, ends15 = _multi_strand_rod(
        [(-0.25, 0.90, 0.0), (0.0, 0.90, 0.0), (0.25, 0.90, 0.0)],
        [(-0.25, 0.45, 0.0), (0.0, 0.45, 0.0), (0.25, 0.45, 0.0)],
        12, dt=dt30, k_stretch=2e5, k_bend=2.0, device=dev,
    )
    abd15 = ABDSystem(
        lengths=torch.tensor([0.12, 0.12, 0.12], device=dev),
        masses=torch.tensor([2.5, 5.0, 2.5], device=dev),
        extents=torch.tensor([[0.22, 0.06, 0.06], [0.22, 0.06, 0.06], [0.22, 0.06, 0.06]], device=dev),
        kappa=torch.tensor([5e6, 5e6, 5e6], device=dev),
        dt=dt30,
        joints=(
            BallJoint(
                body_a=torch.tensor([1, 2], device=dev),
                local_a=torch.tensor([[-0.11, 0.0, 0.0], [-0.11, 0.0, 0.0]], device=dev),
                stiffness=torch.tensor([5e6, 5e6], device=dev),
                body_b=torch.tensor([0, 1], device=dev),
                local_b=torch.tensor([[0.11, 0.0, 0.0], [0.11, 0.0, 0.0]], device=dev),
                dtype=torch.float32, device=dev,
            ),
        ),
        dtype=torch.float32, device=dev,
    )
    q15 = abd15.rest_positions(torch.tensor([[-0.22, 0.42, 0.0], [0.0, 0.42, 0.0], [0.22, 0.42, 0.0]], device=dev))
    bv15 = BodyVertexCoupling(
        body_idx=torch.tensor([0, 1, 2], device=dev),
        local_a=torch.tensor([[-0.03, 0.03, 0.0], [0.0, 0.03, 0.0], [0.03, 0.03, 0.0]], device=dev),
        vertex_idx=12 + torch.tensor(ends15, dtype=torch.long, device=dev),
        stiffness=torch.tensor([5e5, 5e5, 5e5], device=dev),
    )
    specs.append(CoupledCrucibleSpec(
        "coupled_rod_abd_marionette_dt30", "rod+abd",
        CoupledSystem(name="coupled_rod_abd_marionette_dt30", dt=dt30, device=dev, abd=abd15, abd_x0=q15, rod=rod15, body_vertex_couplings=[bv15], stiffness_span=1e5, mass_ratio=500.0, combination="rod+abd"),
        frames=25, K=15, stiffness_span=1e5, mass_ratio=500.0,
    ))

    # 16. Heavy ABD block dropping with taut cable tether
    rod16 = _make_rod_chain((0.0, 0.85, 0.0), (0.35, 0.85, 0.0), 16, dt=dt, k_stretch=3e5, k_bend=1.0, mass_per_len=0.05, pin_start=True, device=dev)
    abd16 = ABDSystem(
        lengths=torch.tensor([0.10], device=dev),
        masses=torch.tensor([8.0], device=dev),
        extents=torch.tensor([[0.14, 0.14, 0.14]], device=dev),
        kappa=torch.tensor([5e6], device=dev),
        dt=dt,
        dtype=torch.float32, device=dev,
    )
    q16 = abd16.rest_positions(torch.tensor([[0.42, 0.85, 0.0]], device=dev))
    bv16 = BodyVertexCoupling(
        body_idx=torch.tensor([0], device=dev),
        local_a=torch.tensor([[-0.07, 0.0, 0.0]], device=dev),
        vertex_idx=torch.tensor([4 + 15], device=dev),
        stiffness=torch.tensor([5e5], device=dev),
    )
    specs.append(CoupledCrucibleSpec(
        "coupled_rod_abd_tether_drop_dt60", "rod+abd",
        CoupledSystem(name="coupled_rod_abd_tether_drop_dt60", dt=dt, device=dev, abd=abd16, abd_x0=q16, rod=rod16, body_vertex_couplings=[bv16], stiffness_span=1e5, mass_ratio=1000.0, combination="rod+abd"),
        frames=30, K=15, stiffness_span=1e5, mass_ratio=1000.0,
    ))

    # ------------------------------------------------------------------
    # Group 5: Full 4-Way Composite ABD + Tet + Cloth + Rod (4 scenes)
    # ------------------------------------------------------------------
    def _build_4way(
        name: str,
        *,
        scene_dt: float,
        kappa_abd: float,
        abd_mass: float,
        tet_young: float,
        tet_nu: float,
        cloth_ke: float,
        rod_ks: float,
        has_ground: bool,
        stiff_span: float,
        mass_ratio: float,
        frames: int,
    ) -> CoupledCrucibleSpec:
        # Layout: ABD boom at y=0.80 -> Rod cable down to y=0.45 -> Tet payload [0.29..0.45] -> Cloth skirt [0.05..0.29]
        abd = ABDSystem(
            lengths=torch.tensor([0.16], device=dev),
            masses=torch.tensor([abd_mass], device=dev),
            extents=torch.tensor([[0.32, 0.06, 0.06]], device=dev),
            kappa=torch.tensor([kappa_abd], device=dev),
            dt=scene_dt,
            joints=(
                RevoluteJoint(
                    body_a=torch.tensor([0], device=dev),
                    local_a=torch.tensor([[-0.16, 0.0, 0.0]], device=dev),
                    axis_a=torch.tensor([[0.0, 0.0, 1.0]], device=dev),
                    stiffness=torch.tensor([kappa_abd], device=dev),
                    stiffness_axis=torch.tensor([kappa_abd], device=dev),
                    world_b=torch.tensor([[0.0, 0.80, 0.0]], device=dev),
                    world_axis_b=torch.tensor([[0.0, 0.0, 1.0]], device=dev),
                    dtype=torch.float32, device=dev,
                ),
            ) if not has_ground else (),
            ground_y=0.0,
            ground_k=2e4 if has_ground else 0.0,
            dtype=torch.float32, device=dev,
        )
        q_abd = abd.rest_positions(torch.tensor([[0.16, 0.80, 0.0]], device=dev))
        tet = _make_tet_cuboid(
            (4, 3, 4), 0.04, origin=(0.24, 0.29, -0.08), dt=scene_dt, young=tet_young, nu=tet_nu,
            has_ground=has_ground, ground_y=0.0, ground_k=2e4, device=dev,
        )
        cloth, c_ids = _make_cloth_grid(
            8, 8, width=0.16, height=0.22, origin=(0.24, 0.29, 0.0), dt=scene_dt,
            density=0.15, tri_ke=cloth_ke, tri_ka=2.0 * cloth_ke, device=dev,
        )
        rod = _make_rod_chain(
            (0.32, 0.80, 0.0), (0.32, 0.41, 0.0), 12, dt=scene_dt,
            k_stretch=rod_ks, k_bend=1.0, mass_per_len=0.1, pin_start=False,
            has_ground=has_ground, ground_y=0.0, ground_k=1e4, device=dev,
        )

        n_abd = abd.num_nodes
        n_tet = len(tet.rest)
        n_cloth = len(cloth.rest)
        tet_off = n_abd
        cloth_off = tet_off + n_tet
        rod_off = cloth_off + n_cloth

        # 1) ABD tip <-> Rod top
        bv = BodyVertexCoupling(
            body_idx=torch.tensor([0], device=dev),
            local_a=torch.tensor([[0.16, 0.0, 0.0]], device=dev),
            vertex_idx=torch.tensor([rod_off + 0], device=dev),
            stiffness=torch.tensor([min(5e5, kappa_abd)], device=dev),
        )
        # 2) Rod bottom <-> Tet top center vertices
        tet_top_mask = tet.rest[:, 1] > tet.rest[:, 1].max() - 1e-4
        tet_top_idx = tet_top_mask.nonzero().flatten()
        dists = (tet.rest[tet_top_idx] - rod.rest[-1]).norm(dim=-1)
        nearest_tet = tet_top_idx[torch.topk(-dists, min(4, len(tet_top_idx))).indices]
        # 3) Tet bottom <-> Cloth top edge
        tet_bot_idx = (tet.rest[:, 1] < tet.rest[:, 1].min() + 1e-4).nonzero().flatten()
        cloth_top = c_ids[:, 0]
        # Match each cloth top vertex to nearest tet bottom vertex
        dmat = (cloth.rest[cloth_top].unsqueeze(1) - tet.rest[tet_bot_idx].unsqueeze(0)).norm(dim=-1)
        matched_tet = tet_bot_idx[dmat.argmin(dim=1)]

        sp_rod_tet = VertexSpringCoupling(
            vertex_a=torch.full((len(nearest_tet),), rod_off + len(rod.rest) - 1, dtype=torch.long, device=dev),
            vertex_b=tet_off + nearest_tet,
            stiffness=torch.full((len(nearest_tet),), 1e5, device=dev),
            rest_length=(rod.rest[-1] - tet.rest[nearest_tet]).norm(dim=-1),
        )
        sp_tet_cloth = VertexSpringCoupling(
            vertex_a=tet_off + matched_tet,
            vertex_b=cloth_off + cloth_top,
            stiffness=torch.full((len(cloth_top),), 5e4, device=dev),
            rest_length=(tet.rest[matched_tet] - cloth.rest[cloth_top]).norm(dim=-1),
        )
        sys = CoupledSystem(
            name=name,
            dt=scene_dt,
            device=dev,
            abd=abd,
            abd_x0=q_abd,
            tet=tet,
            cloth_model=cloth,
            cloth_ground_y=0.0 if has_ground else None,
            cloth_ground_k=1e4 if has_ground else 0.0,
            rod=rod,
            body_vertex_couplings=[bv],
            vertex_spring_couplings=[sp_rod_tet, sp_tet_cloth],
            stiffness_span=stiff_span,
            mass_ratio=mass_ratio,
            combination="4way",
        )
        return CoupledCrucibleSpec(name, "4way", sys, frames=frames, K=15, stiffness_span=stiff_span, mass_ratio=mass_ratio)

    specs.append(_build_4way(
        "coupled_4way_crane_assembly_dt60",
        scene_dt=dt, kappa_abd=2e6, abd_mass=4.0, tet_young=4e4, tet_nu=0.45,
        cloth_ke=15.0, rod_ks=1e5, has_ground=False, stiff_span=5e4, mass_ratio=500.0, frames=30,
    ))
    specs.append(_build_4way(
        "coupled_4way_bio_limb_dt60",
        scene_dt=dt, kappa_abd=5e6, abd_mass=6.0, tet_young=3e4, tet_nu=0.49,
        cloth_ke=10.0, rod_ks=2e5, has_ground=False, stiff_span=1e5, mass_ratio=800.0, frames=30,
    ))
    specs.append(_build_4way(
        "coupled_4way_extreme_stiff_dt30",
        scene_dt=dt30, kappa_abd=1e7, abd_mass=10.0, tet_young=2e4, tet_nu=0.495,
        cloth_ke=10.0, rod_ks=3e5, has_ground=False, stiff_span=1e5, mass_ratio=1000.0, frames=25,
    ))
    specs.append(_build_4way(
        "coupled_4way_ground_drop_dt60",
        scene_dt=dt, kappa_abd=3e6, abd_mass=5.0, tet_young=5e4, tet_nu=0.45,
        cloth_ke=20.0, rod_ks=1e5, has_ground=True, stiff_span=5e4, mass_ratio=500.0, frames=30,
    ))

    assert len(specs) == 20, f"Expected 20 coupled crucibles, got {len(specs)}"
    return specs


@torch.no_grad()
def evaluate_coupled_crucibles(
    model_name: str,
    network,
    device: torch.device,
    *,
    specs: list[CoupledCrucibleSpec] | None = None,
    k_override: int | None = None,
    frames_override: int | None = None,
    use_fused: bool = True,
    ref_max_iter: int = 200,
) -> tuple[list[dict], dict]:
    """Evaluate a learned optimizer on all 20 Coupled OOD Crucibles (zero family-ID input)."""
    specs = build_coupled_crucibles(device) if specs is None else specs
    use_hess = getattr(network, "hessian_features", "none") != "none"
    coarsen_mode = getattr(network, "coarsen_mode", "fixed")
    rows: list[dict] = []

    for spec in specs:
        sys = spec.system
        K = int(k_override) if k_override is not None else spec.K
        n_frames = int(frames_override) if frames_override is not None else spec.frames

        # Build unified graph using static rest Hessian for stiffness_amg
        _, _, h_rest = sys.eval_all(
            sys.initial_positions, sys.initial_positions, sys.initial_positions,
            need_energy=False, need_grad=False, need_hess=True,
        )
        assert h_rest is not None
        v_stiff = ((h_rest[:, 0] + h_rest[:, 1] + h_rest[:, 2]) / 3.0).clamp_min(1e-6)
        graph = build_foundation_graph(
            sys.adjacency,
            sys.num_nodes,
            multigrid=getattr(network, "multigrid", False),
            coarse_levels=getattr(network, "coarse_levels", 2),
            coarsen_mode=coarsen_mode,
            target_coarsen_ratio=getattr(network, "target_coarsen_ratio", 10.0),
            vertex_stiffness=v_stiff,
            amg_ratio_threshold=getattr(network, "amg_ratio_threshold", 10.0),
        )
        runner = network
        if use_fused and device.type == "cuda":
            cls = fused_backend(network, graph)
            if cls is not None:
                runner = cls(network, graph, sys.num_nodes)

        positions = sys.initial_positions.clone()
        velocity = sys.initial_velocity.clone()
        history = network.initial_history(positions[None])
        free = ~sys.pinned
        pin_targets = sys.initial_positions[sys.pinned].clone() if bool(sys.pinned.any()) else None
        probe_frames = {0, n_frames // 2, n_frames - 1}

        rho_vals: list[float] = []
        gap_vals: list[float] = []
        grms_vals: list[float] = []
        mono_hits = 0
        mono_tot = 0
        exploded = False
        survived_frames = 0
        ref_s = 0.0

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        for frame in range(n_frames):
            inertial = positions + sys.dt * velocity
            if pin_targets is not None:
                inertial[sys.pinned] = pin_targets
            candidate = inertial.clone()

            e_init_t, grad, h6 = sys.eval_all(candidate, inertial, positions, need_energy=True, need_grad=True, need_hess=use_hess)
            assert e_init_t is not None and grad is not None
            e_init = float(e_init_t.item())
            g0_rms = float(grad[free].square().mean().sqrt().item()) if bool(free.any()) else 0.0

            e_star: float | None = None
            if frame in probe_frames and math.isfinite(e_init) and g0_rms > 1e-8:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                tr0 = time.perf_counter()
                _, ref = solve_coupled_reference(sys, candidate, inertial, positions, pin_targets=pin_targets, max_iter=ref_max_iter)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                ref_s += time.perf_counter() - tr0
                if math.isfinite(ref["e_star"]):
                    e_star = ref["e_star"]

            prev_e = e_init
            for _ in range(K):
                kwargs = {
                    "gradient": grad[None],
                    "history": history,
                    "pinned": sys.pinned,
                    "graph": graph,
                }
                if use_hess:
                    kwargs["hessian6"] = h6
                    kwargs["inertia_diag"] = sys.inertia_diag
                upd, history = runner(**kwargs)
                upd_free = upd[0].masked_fill(sys.pinned[:, None], 0.0)
                candidate = candidate + upd_free
                if pin_targets is not None:
                    candidate[sys.pinned] = pin_targets

                e_next_t, grad, h6 = sys.eval_all(candidate, inertial, positions, need_energy=True, need_grad=True, need_hess=use_hess)
                assert e_next_t is not None and grad is not None
                e_next = float(e_next_t.item())
                if (not math.isfinite(e_next)) or (not bool(torch.isfinite(candidate).all())) or float(candidate.abs().max()) > 1e3:
                    exploded = True
                    break
                mono_tot += 1
                if e_next <= prev_e + 1e-5 * abs(prev_e):
                    mono_hits += 1
                prev_e = e_next

            if exploded:
                break

            survived_frames = frame + 1
            g_end = float(grad[free].square().mean().sqrt().item()) if bool(free.any()) else 0.0
            grms_vals.append(g_end)
            if g0_rms > 1e-12 and g_end > 0.0:
                rho_vals.append(math.log10(g0_rms / max(g_end, 1e-20)) / K)
            if e_star is not None:
                denom = e_init - e_star
                if denom > 1e-12:
                    gap_vals.append((prev_e - e_star) / denom)

            velocity = (candidate - positions) / sys.dt
            positions = candidate

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed_ms = max(0.0, time.perf_counter() - t0 - ref_s) * 1000.0 / max(1, survived_frames)

        cmetrics = sys.coupling_metrics(positions) if not exploded else {
            "interface_drift_rms_mm": 1e6,
            "interface_drift_max_mm": 1e6,
            "ortho_err_rms": 1e6,
            "joint_drift_max_mm": 1e6,
            "strain_rms": 1e6,
            "inv_tet_frac": 1.0,
        }
        rel_gap = float(np.mean(gap_vals)) if (gap_vals and not exploded) else (1e6 if exploded else 0.0)
        coarse_graph = getattr(graph, "coarse", None)
        row = {
            "model": model_name,
            "combination": spec.combination,
            "scene": spec.name,
            "K": K,
            "frames": n_frames,
            "survived_frames": survived_frames,
            "dt": sys.dt,
            "n_verts": sys.num_nodes,
            "n_coarse": 0 if coarse_graph is None else len(coarse_graph.row_ptr) - 1,
            "stiffness_span": spec.stiffness_span,
            "mass_ratio": spec.mass_ratio,
            "rel_energy_gap": rel_gap,
            "rho_K": float(np.mean(rho_vals)) if rho_vals else 0.0,
            "r_gRMS": float(np.mean(grms_vals)) if grms_vals else (1e6 if exploded else 0.0),
            "monotone_rate": mono_hits / max(1, mono_tot),
            "exploded": exploded,
            "ms_per_step": elapsed_ms,
            "interface_drift_rms_mm": cmetrics["interface_drift_rms_mm"],
            "ortho_err_rms": cmetrics["ortho_err_rms"],
            "joint_drift_max_mm": cmetrics["joint_drift_max_mm"],
            "strain_rms": cmetrics["strain_rms"],
            "inv_tet_frac": cmetrics["inv_tet_frac"],
        }
        rows.append(row)

    # Geometric mean of |rel_energy_gap| (clamped >= 1e-6 for log stability)
    valid_gaps = [max(abs(r["rel_energy_gap"]), 1e-6) for r in rows]
    gm_all = float(math.exp(sum(math.log(v) for v in valid_gaps) / max(1, len(valid_gaps))))
    by_combo: dict[str, float] = {}
    for combo in sorted({r["combination"] for r in rows}):
        cg = [max(abs(r["rel_energy_gap"]), 1e-6) for r in rows if r["combination"] == combo]
        by_combo[combo] = float(math.exp(sum(math.log(v) for v in cg) / max(1, len(cg))))
    summary = {
        "model": model_name,
        "coupled_ood_gm": gm_all,
        "coupled_exploded": sum(1 for r in rows if r["exploded"]),
        "coupled_total": len(rows),
        "coupled_survival": sum(1 for r in rows if not r["exploded"]) / max(1, len(rows)),
        "by_combination_gm": by_combo,
    }
    return rows, summary


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate a checkpoint on the fixed 20-scene Coupled OOD Crucible.")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--name", type=str, default="model")
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--k", type=int, default=None)
    p.add_argument("--frames", type=int, default=None)
    p.add_argument("--no-fused", action="store_true")
    p.add_argument("--device", type=str, default="cuda")
    args = p.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    net = load_optimizer(args.ckpt, device)
    rows, summary = evaluate_coupled_crucibles(
        args.name, net, device, k_override=args.k, frames_override=args.frames, use_fused=not args.no_fused,
    )
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f"coupled_ood_{args.name}"
    with stem.with_suffix(".jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    with stem.with_suffix(".csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (out_dir / f"coupled_summary_{args.name}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
