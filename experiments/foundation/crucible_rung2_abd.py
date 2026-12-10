"""Rung 2 Micro-Crucible: ABD rigid bodies, bilateral joints and coupled rigid-soft systems.

Six deterministic crucibles are solved to float64 Newton-PCG ground truth (``newton_truth_abd.pt``)
and then replayed with a fixed iteration budget ``K`` by either the damped block-Jacobi baseline or
a learned optimizer, emitting the same structured artifacts as ``crucible_rung0.py``:

  - <out>/newton_truth_abd.pt      : ground-truth E*, gradient, probe displacement, trajectory
  - <out>/summary_<tag>.jsonl/.csv : one record per (model, scene) with the 5-layer diagnostics
  - <out>/iter_profiles_<tag>.jsonl: per-iteration convergence & zig-zag trajectories (Views 1 & 2)

Scenes (all with exact float64 reference solves):

  1. ``abd_pendulum_2link_dt60``          2-body chain, world revolute + inter-body revolute
  2. ``abd_pendulum_4link_dt60``          4-body chain, mixed ball / revolute joints
  3. ``abd_pendulum_4link_dt30``          same chain at the large time step dt = 1/30 s
  4. ``abd_stack_ground_dt60``            3 ABD boxes dropping onto the ground plane
  5. ``abd_stiff_1000x_chain_dt60``       4-body chain, 1000:1 mass and ortho-stiffness ratio
  6. ``coupled_rigid_soft_cantilever_dt60`` ABD rigid block ball-jointed to the free tip of a
     volumetric Stable Neo-Hookean cantilever, solved as ONE unified ``[q_abd; x_tet]`` vector.

The unified vector is what makes scene 6 a genuine Rung 2 test: the rigid block (4 ABD nodes),
the bilateral body->vertex joint and the soft tetrahedra share a single node graph, a single
block-Jacobi preconditioner and a single float64 Newton-PCG solve.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from examples.scenes import _cuboid_tets
from nedo.config import NetworkConfig, load_checkpoint
from nedo.energy.tet_hessian import (
    _snh_energy_grad_f64,
    _snh_hvp_f64,
    compute_tet_dm_and_volume,
    tet_deformation_det,
)
from experiments.foundation._compat import (
    MeshGraph,
    OptimizerModule as LearnedOptimizer,
    build_foundation_graph,
    load_foundation_network,
)
from nedo.physics.abd import (
    ABDSystem,
    BallJoint,
    RevoluteJoint,
    abd_graph_edges,
    abd_metrics,
    body_nodes,
    node_weights,
    solve_sym3x3_blocks,
)


# ---------------------------------------------------------------------------------------------
# Translation-invariant revolute joint
# ---------------------------------------------------------------------------------------------


class RevoluteJointAligned(RevoluteJoint):
    """Revolute joint whose axis term aligns the *rotated* axis ``A u`` (translation invariant).

    ``nedo.physics.abd.RevoluteJoint`` builds the axis weights as ``(0, u_1/L, u_2/L, u_3/L)``,
    which is the absolute-node form ``sum_k (u_k/L) q_k``; it only equals the rotated axis
    ``A u = sum_k (u_k/L) (q_k - q_0)`` when ``sum_k u_k = 0``.  For a general axis the term
    therefore couples translation into the hinge and the "rest" state has a non-zero axis error.
    Overriding the single weight helper restores ``y = A u`` while keeping energy, gradient,
    block Hessian, HVP and :meth:`axis_error` mutually consistent (they all route through
    ``_axis_weights``).
    """

    def _axis_weights(self, lengths: torch.Tensor):
        w_a = self.axis_a.to(lengths.dtype) / lengths[self.body_a].reshape(-1, 1)
        out_a = torch.cat((-w_a.sum(dim=-1, keepdim=True), w_a), dim=-1)
        out_b = None
        if self.mode_b == "body":
            w_b = self.axis_b.to(lengths.dtype) / lengths[self.body_b].reshape(-1, 1)
            out_b = torch.cat((-w_b.sum(dim=-1, keepdim=True), w_b), dim=-1)
        return out_a, out_b


# ---------------------------------------------------------------------------------------------
# Scene specifications
# ---------------------------------------------------------------------------------------------


def _lame(young: float, nu: float, shift: bool = True) -> tuple[float, float]:
    mu = young / (2.0 * (1.0 + nu))
    lam = young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    return mu, (lam + mu if shift else lam)


def _unique_tet_edges(tets: torch.Tensor) -> torch.Tensor:
    pairs = torch.cat([tets[:, [i, j]] for i in range(4) for j in range(i + 1, 4)], dim=0)
    return pairs.sort(dim=1).values.unique(dim=0)


@dataclass
class TetPart:
    """Soft tetrahedral half of a coupled crucible (float64, device resident)."""

    rest: torch.Tensor
    tets: torch.Tensor
    tet_mu: torch.Tensor
    tet_lam: torch.Tensor
    tet_density: torch.Tensor
    pinned: torch.Tensor
    dt: float
    gravity: float
    has_ground: bool = False
    ground_y: float = 0.0
    ground_k: float = 0.0
    ground_radius: float = 0.0

    def __post_init__(self):
        self.dm_inv, self.volume = compute_tet_dm_and_volume(self.rest.double(), self.tets)
        mass = torch.zeros(len(self.rest), dtype=torch.float64, device=self.rest.device)
        tet_mass = self.volume.double() * self.tet_density.double() / 4.0
        for corner in range(4):
            mass.index_add_(0, self.tets[:, corner], tet_mass)
        self.vertex_mass = mass


@dataclass
class ABDCrucibleSpec:
    """One deterministic Rung 2 crucible: ABD bodies + joints (+ optional coupled tet mesh)."""

    name: str
    family: str
    system: ABDSystem
    q0: torch.Tensor
    v0: torch.Tensor
    dt: float
    frames: int
    K: int
    gravity: float
    kappa_ortho: float
    k_joint: float
    probe_node: int
    probe_axis: int = 1
    tet: TetPart | None = None
    mass_ratio: float = 1.0
    stiffness_ratio: float = 1.0
    notes: str = ""

    @property
    def num_bodies(self) -> int:
        return self.system.num_bodies

    @property
    def num_nodes(self) -> int:
        return self.system.num_nodes + (0 if self.tet is None else len(self.tet.rest))

    def initial_state(self) -> torch.Tensor:
        """Unified ``[q_abd; x_tet]`` initial position vector."""
        if self.tet is None:
            return self.q0.clone()
        return torch.cat((self.q0, self.tet.rest.double()), dim=0)


def _chain_spec(
    name: str,
    family: str,
    *,
    device: torch.device,
    dt: float,
    frames: int,
    K: int,
    kappa,
    k_joint: float,
    masses,
    kinds,
    link_len: float = 0.2,
    link_w: float = 0.05,
    axis=(0.0, 0.0, 1.0),
    gravity: float = 9.81,
    mass_ratio: float = 1.0,
    stiffness_ratio: float = 1.0,
    notes: str = "",
) -> ABDCrucibleSpec:
    """Horizontal articulated chain hanging from a world anchor at the origin (swings under gravity).

    ``kinds[0]`` is the world->body-0 joint, ``kinds[b]`` the body-(b-1)->body-b joint; every kind
    is ``"ball"`` or ``"revolute"`` (hinge axis ``axis``).
    """
    dtype = torch.float64
    n = len(masses)
    masses_t = torch.as_tensor(masses, dtype=dtype, device=device)
    extents = torch.tensor([[link_len, link_w, link_w]] * n, dtype=dtype, device=device)
    lengths = torch.full((n,), 0.5 * link_len, dtype=dtype, device=device)
    kappa_t = torch.as_tensor(kappa, dtype=dtype, device=device).reshape(-1)
    if kappa_t.numel() == 1:
        kappa_t = kappa_t.expand(n)
    axis_t = torch.tensor([list(axis)], dtype=dtype, device=device)

    joints = []
    for b in range(n):
        kind = kinds[b]
        body_a = torch.tensor([b if b > 0 else 0], dtype=torch.long, device=device)
        local_a = torch.tensor([[-0.5 * link_len, 0.0, 0.0]], dtype=dtype, device=device)
        if b == 0:
            if kind == "ball":
                joints.append(BallJoint(
                    body_a, local_a, k_joint,
                    world_b=torch.zeros((1, 3), dtype=dtype, device=device), dtype=dtype, device=device,
                ))
            else:
                joints.append(RevoluteJointAligned(
                    body_a, local_a, axis_t, k_joint, stiffness_axis=k_joint,
                    world_b=torch.zeros((1, 3), dtype=dtype, device=device), world_axis_b=axis_t,
                    dtype=dtype, device=device,
                ))
        else:
            body_b = torch.tensor([b - 1], dtype=torch.long, device=device)
            local_b = torch.tensor([[0.5 * link_len, 0.0, 0.0]], dtype=dtype, device=device)
            if kind == "ball":
                joints.append(BallJoint(
                    body_a, local_a, k_joint, body_b=body_b, local_b=local_b, dtype=dtype, device=device,
                ))
            else:
                joints.append(RevoluteJointAligned(
                    body_a, local_a, axis_t, k_joint, stiffness_axis=k_joint,
                    body_b=body_b, local_b=local_b, axis_b=axis_t, dtype=dtype, device=device,
                ))

    system = ABDSystem(
        lengths, masses_t, extents, kappa=kappa_t, dt=dt, gravity=gravity,
        joints=tuple(joints), dtype=dtype, device=device,
    )
    centers = ((torch.arange(n, dtype=dtype, device=device) + 0.5) * link_len).reshape(-1, 1) * torch.tensor(
        [[1.0, 0.0, 0.0]], dtype=dtype, device=device)
    q0 = system.rest_positions(centers)
    return ABDCrucibleSpec(
        name=name,
        family=family,
        system=system,
        q0=q0,
        v0=torch.zeros_like(q0),
        dt=dt,
        frames=frames,
        K=K,
        gravity=gravity,
        kappa_ortho=float(kappa_t.max()),
        k_joint=float(k_joint),
        probe_node=4 * (n - 1),
        probe_axis=1,
        mass_ratio=mass_ratio,
        stiffness_ratio=stiffness_ratio,
        notes=notes,
    )


def _stack_spec(
    name: str,
    family: str,
    *,
    device: torch.device,
    dt: float,
    frames: int,
    K: int,
    kappa: float,
    ground_k: float,
    heights=(0.15, 0.35, 0.55),
    box: float = 0.1,
    gravity: float = 9.81,
    notes: str = "",
) -> ABDCrucibleSpec:
    """Three ABD boxes dropped onto the ground plane (cubic penalty on the 8 box corners)."""
    dtype = torch.float64
    n = len(heights)
    extents = torch.full((n, 3), box, dtype=dtype, device=device)
    lengths = torch.full((n,), 0.5 * box, dtype=dtype, device=device)
    masses = torch.full((n,), 1000.0 * box ** 3, dtype=dtype, device=device)
    system = ABDSystem(
        lengths, masses, extents, kappa=kappa, dt=dt, gravity=gravity,
        joints=(), ground_y=0.0, ground_k=ground_k, ground_radius=0.0, dtype=dtype, device=device,
    )
    centers = torch.zeros((n, 3), dtype=dtype, device=device)
    centers[:, 1] = torch.as_tensor(heights, dtype=dtype, device=device)
    q0 = system.rest_positions(centers)
    return ABDCrucibleSpec(
        name=name,
        family=family,
        system=system,
        q0=q0,
        v0=torch.zeros_like(q0),
        dt=dt,
        frames=frames,
        K=K,
        gravity=gravity,
        kappa_ortho=float(kappa),
        k_joint=0.0,
        probe_node=4 * (n - 1),
        probe_axis=1,
        notes=notes,
    )


def _coupled_spec(
    name: str,
    family: str,
    *,
    device: torch.device,
    dt: float,
    frames: int,
    K: int,
    kappa: float,
    k_joint: float,
    young: float,
    nu: float,
    cells=(8, 2, 2),
    cell: float = 0.05,
    block: float = 0.1,
    block_density: float = 3000.0,
    gravity: float = 9.81,
    notes: str = "",
) -> ABDCrucibleSpec:
    """ABD rigid block ball-jointed (body->vertex) to the free tip of a soft tet cantilever."""
    dtype = torch.float64
    rest_np, tets_np = _cuboid_tets(*cells, cell)
    rest = torch.as_tensor(rest_np, dtype=dtype, device=device)
    tets = torch.as_tensor(tets_np, dtype=torch.int64, device=device)
    mu, lam = _lame(young, nu)
    tet = TetPart(
        rest=rest,
        tets=tets,
        tet_mu=torch.full((len(tets),), mu, dtype=dtype, device=device),
        tet_lam=torch.full((len(tets),), lam, dtype=dtype, device=device),
        tet_density=torch.full((len(tets),), 1000.0, dtype=dtype, device=device),
        pinned=rest[:, 0] < 1e-6,
        dt=dt,
        gravity=gravity,
    )
    # Free tip vertex: maximal x, centred in y and z.
    tip_score = rest[:, 0] - (rest[:, 1] - rest[:, 1].mean()).abs() - (rest[:, 2] - rest[:, 2].mean()).abs()
    tip_vertex = int(torch.argmax(tip_score))
    tip = rest[tip_vertex]

    extents = torch.full((1, 3), block, dtype=dtype, device=device)
    lengths = torch.full((1,), 0.5 * block, dtype=dtype, device=device)
    masses = torch.full((1,), block_density * block ** 3, dtype=dtype, device=device)
    joint = BallJoint(
        torch.zeros(1, dtype=torch.long, device=device),
        torch.tensor([[-0.5 * block, 0.0, 0.0]], dtype=dtype, device=device),
        k_joint,
        vertex_b=torch.tensor([tip_vertex], dtype=torch.long, device=device),
        dtype=dtype,
        device=device,
    )
    system = ABDSystem(
        lengths, masses, extents, kappa=kappa, dt=dt, gravity=gravity, joints=(joint,),
        dtype=dtype, device=device,
    )
    centers = tip.reshape(1, 3) + torch.tensor([[0.5 * block, 0.0, 0.0]], dtype=dtype, device=device)
    q0 = system.rest_positions(centers)
    return ABDCrucibleSpec(
        name=name,
        family=family,
        system=system,
        q0=q0,
        v0=torch.zeros_like(q0),
        dt=dt,
        frames=frames,
        K=K,
        gravity=gravity,
        kappa_ortho=float(kappa),
        k_joint=float(k_joint),
        probe_node=system.num_nodes + tip_vertex,
        probe_axis=1,
        tet=tet,
        notes=notes,
    )


def build_abd_crucibles(device: torch.device) -> list[ABDCrucibleSpec]:
    """The six deterministic Rung 2 crucibles (float64, device resident)."""
    specs: list[ABDCrucibleSpec] = []

    specs.append(_chain_spec(
        "abd_pendulum_2link_dt60", "abd_chain", device=device, dt=1.0 / 60.0, frames=24, K=15,
        kappa=1.0e6, k_joint=1.0e6, masses=[0.5, 0.5], kinds=["revolute", "revolute"],
        notes="2-body chain pinned to the world by a revolute joint + inter-body revolute joint",
    ))
    specs.append(_chain_spec(
        "abd_pendulum_4link_dt60", "abd_chain", device=device, dt=1.0 / 60.0, frames=24, K=15,
        kappa=1.0e6, k_joint=1.0e6, masses=[0.5] * 4,
        kinds=["revolute", "ball", "revolute", "ball"],
        notes="4-body articulated chain with mixed ball / revolute joints",
    ))
    specs.append(_chain_spec(
        "abd_pendulum_4link_dt30", "abd_chain", device=device, dt=1.0 / 30.0, frames=16, K=15,
        kappa=1.0e6, k_joint=1.0e6, masses=[0.5] * 4,
        kinds=["revolute", "ball", "revolute", "ball"],
        notes="same 4-body chain at the large time step dt = 1/30 s",
    ))
    specs.append(_stack_spec(
        "abd_stack_ground_dt60", "abd_contact", device=device, dt=1.0 / 60.0, frames=24, K=15,
        kappa=1.0e6, ground_k=1.0e5,
        notes="3 ABD boxes dropping onto the ground plane (cubic penalty, 8 corner samples)",
    ))
    specs.append(_chain_spec(
        "abd_stiff_1000x_chain_dt60", "abd_hetero", device=device, dt=1.0 / 60.0, frames=24, K=15,
        kappa=[1.0e4, 1.0e5, 1.0e6, 1.0e7], k_joint=1.0e6,
        masses=[0.5, 0.05, 0.005, 0.0005], kinds=["revolute", "revolute", "ball", "revolute"],
        mass_ratio=1000.0, stiffness_ratio=1000.0,
        notes="4-body chain, 1000:1 mass ratio and 1000:1 ortho-stiffness ratio",
    ))
    specs.append(_coupled_spec(
        "coupled_rigid_soft_cantilever_dt60", "coupled", device=device, dt=1.0 / 60.0, frames=24, K=15,
        kappa=1.0e7, k_joint=1.0e6, young=5.0e4, nu=0.45,
        notes="ABD rigid block ball-jointed to the free tip of a soft tet cantilever (unified graph)",
    ))
    return specs


# ---------------------------------------------------------------------------------------------
# Unified [q_abd; x_tet] evaluator
# ---------------------------------------------------------------------------------------------


class CrucibleEvaluator:
    """Energy / gradient / block Hessian / HVP of the unified ``[q_abd; x_tet]`` potential."""

    def __init__(self, spec: ABDCrucibleSpec, *, dtype: torch.dtype = torch.float32, device=None):
        device = spec.q0.device if device is None else device
        self.spec = spec
        self.dtype = dtype
        self.device = device
        same = dtype == torch.float64 and device == spec.q0.device
        self.system = spec.system if same else spec.system.to(dtype, device)
        self.lengths = self.system.lengths
        self.num_bodies = self.system.num_bodies
        self.n_abd = self.system.num_nodes
        self.n_tet = 0 if spec.tet is None else len(spec.tet.rest)
        self.num_nodes = self.n_abd + self.n_tet

        tet = spec.tet
        if tet is not None:
            self.tets = tet.tets.to(device)
            self.dm_inv = tet.dm_inv.to(device=device, dtype=dtype)
            self.vol = tet.volume.to(device=device, dtype=dtype)
            self.mu = tet.tet_mu.to(device=device, dtype=dtype)
            self.lam = tet.tet_lam.to(device=device, dtype=dtype)
            self.vmass = tet.vertex_mass.to(device=device, dtype=dtype)
            self.tet_pinned = tet.pinned.to(device)
        else:
            self.tet_pinned = torch.zeros(0, dtype=torch.bool, device=device)
        self.pinned = torch.cat((self.system.pinned.to(device), self.tet_pinned))

        # Body -> vertex coupling bookkeeping (ball joints only: the vertex block is constant).
        self._coupling: list[tuple] = []
        coupling_h6 = torch.zeros((self.n_tet, 6), dtype=dtype, device=device)
        four = torch.arange(4, device=device)
        for joint in self.system.joints:
            if getattr(joint, "mode_b", None) != "vertex":
                continue
            if not isinstance(joint, BallJoint):
                raise NotImplementedError("coupled crucibles support BallJoint body->vertex coupling only")
            body_a = joint.body_a.to(device)
            vertex_b = joint.vertex_b.to(device)
            w_a = node_weights(joint.local_a.to(dtype), self.lengths[body_a])
            node_idx = body_a.reshape(-1, 1) * 4 + four.reshape(1, 4)
            stiffness = joint.stiffness.to(device=device, dtype=dtype).reshape(-1)
            self._coupling.append((body_a, w_a, node_idx, stiffness, vertex_b))
            for row, k in zip(vertex_b.tolist(), stiffness.tolist()):
                coupling_h6[row, 0] += k
                coupling_h6[row, 1] += k
                coupling_h6[row, 2] += k
        self._coupling_h6 = coupling_h6
        self._cache = None

    # -- splitting ----------------------------------------------------------------------------
    def split(self, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return u[: self.n_abd], u[self.n_abd:]

    def inertia_diag(self) -> torch.Tensor:
        """Per-node inertial stiffness ``M_ii / dt^2`` of the unified vector."""
        diag = torch.diagonal(self.system.mass_matrix, dim1=-2, dim2=-1).reshape(-1) / (self.spec.dt ** 2)
        if self.n_tet:
            diag = torch.cat((diag, self.vmass / (self.spec.dt ** 2)))
        return diag.to(self.dtype)

    # -- evaluation ---------------------------------------------------------------------------
    def eval(self, u, inertial, current, *, need_hess: bool = True, spd_eps: float | None = None):
        """Return ``(energy, grad, hess6)`` for the unified state ``u``."""
        q, x = self.split(u)
        terms = self.system.energy_grad_hess(
            q, inertial[: self.n_abd], x_vertices=x if self.n_tet else None,
            need_hess=need_hess, spd_eps=spd_eps,
        )
        energy, grad, hess6 = terms.energy, terms.grad, terms.hess6
        if self.n_tet:
            tet = self.spec.tet
            e_t, g_t, h6_t, cache = _snh_energy_grad_f64(
                x, inertial[self.n_abd:], current, self.tets, self.dm_inv, self.vol, self.mu, self.lam,
                self.vmass, tet.dt, tet.gravity, tet.has_ground, tet.ground_y, tet.ground_radius, tet.ground_k,
            )
            self._cache = cache
            energy = energy + e_t
            g_v = g_t if terms.grad_vertices is None else g_t + terms.grad_vertices
            grad = torch.cat((grad, g_v), dim=0)
            if need_hess:
                hess6 = torch.cat((hess6, h6_t + self._coupling_h6), dim=0)
        return energy, grad, hess6

    def hvp(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Exact Hessian-vector product of the unified potential (all off-diagonal blocks)."""
        q, x = self.split(u)
        vq, vx = self.split(v)
        out_q = self.system.hvp(q, vq, x_vertices=x if self.n_tet else None)
        if not self.n_tet:
            return out_q
        tet = self.spec.tet
        out_x = _snh_hvp_f64(
            vx, x, self._cache, self.tets, self.dm_inv, self.vol, self.mu, self.lam,
            tet.has_ground, tet.ground_y, tet.ground_radius, tet.ground_k,
        )
        # The ABD system already contributes H_qq of the coupling joint (with the vertex held
        # fixed); add the missing H_qx and (H_xq, H_xx) blocks here.
        nodes_v = body_nodes(vq)
        for body_a, w_a, node_idx, stiffness, vertex_b in self._coupling:
            k = stiffness.reshape(-1, 1)
            dy = (w_a.unsqueeze(-1) * nodes_v[body_a]).sum(dim=1)
            force = k * (dy - vx[vertex_b])
            cross = (-k * vx[vertex_b]).unsqueeze(1) * w_a.unsqueeze(-1)
            out_q = out_q.index_add(0, node_idx.reshape(-1), cross.reshape(-1, 3))
            out_x = out_x.index_add(0, vertex_b, -force)
        return torch.cat((out_q, out_x), dim=0)

    # -- diagnostics --------------------------------------------------------------------------
    def metrics(self, u: torch.Tensor) -> dict[str, float]:
        q, x = self.split(u)
        out = abd_metrics(q, self.lengths, self.system.joints, x_vertices=x if self.n_tet else None)
        if self.n_tet:
            j = tet_deformation_det(x, self.tets, self.dm_inv)
            out["j_min"] = float(j.min())
            out["vol_err_p99"] = float(torch.quantile((j - 1.0).abs().to(torch.float32), 0.99))
        else:
            out["j_min"] = float("nan")
            out["vol_err_p99"] = float("nan")
        return out

    def graph_edges(self) -> torch.Tensor:
        """Undirected coupling graph of the unified node vector (no self loops)."""
        edges = [abd_graph_edges(self.num_bodies, self.system.joints, device=self.device)]
        if self.n_tet:
            tet_edges = _unique_tet_edges(self.tets).to(self.device) + self.n_abd
            edges.append(tet_edges.transpose(0, 1).contiguous())
            for body_a, _w_a, node_idx, _k, vertex_b in self._coupling:
                src = node_idx.reshape(-1)
                dst = self.n_abd + vertex_b.repeat_interleave(4)
                edges.append(torch.stack((torch.minimum(src, dst), torch.maximum(src, dst)), dim=0))
        return torch.unique(torch.cat(edges, dim=1), dim=1)


def _make_graph(ev: CrucibleEvaluator, network: LearnedOptimizer | None, vertex_stiffness) -> MeshGraph:
    edges = ev.graph_edges()
    loops = torch.arange(ev.num_nodes, device=edges.device).expand(2, -1)
    adj = torch.cat((edges, edges.flip(0), loops), dim=1)
    mg = False if network is None else getattr(network, "multigrid", False)
    cl = 2 if network is None else getattr(network, "coarse_levels", 2)
    cm = "fixed" if network is None else getattr(network, "coarsen_mode", "fixed")
    tr = 10.0 if network is None else getattr(network, "target_coarsen_ratio", 10.0)
    at = 10.0 if network is None else getattr(network, "amg_ratio_threshold", 10.0)
    return build_foundation_graph(
        adj, ev.num_nodes, multigrid=mg, coarse_levels=cl, coarsen_mode=cm,
        target_coarsen_ratio=tr, vertex_stiffness=vertex_stiffness, amg_ratio_threshold=at,
    )


# ---------------------------------------------------------------------------------------------
# Exact float64 Newton-PCG reference solver on the unified vector
# ---------------------------------------------------------------------------------------------


@torch.no_grad()
def solve_crucible_newton(
    ev: CrucibleEvaluator,
    u0: torch.Tensor,
    inertial: torch.Tensor,
    current: torch.Tensor,
    *,
    pin_targets: torch.Tensor | None = None,
    max_newton: int = 80,
    max_cg: int = 200,
    tol_grms: float = 1e-8,
    spd_eps: float = 1e-9,
) -> tuple[torch.Tensor, dict]:
    """Matrix-free Newton-PCG on the unified potential (mirrors ``solve_abd_newton``)."""
    u = u0.detach().double().clone()
    inert = inertial.detach().double()
    cur = current.detach().double()
    pinned = ev.pinned.to(device=u.device)
    free = ~pinned
    pin_t = None if pin_targets is None else pin_targets.detach().double()
    if pin_t is not None and bool(pinned.any()):
        u[pinned] = pin_t[pinned]

    def eval_f64(pos):
        return ev.eval(pos, inert, cur, need_hess=True, spd_eps=spd_eps)

    e_cur, g, h6 = eval_f64(u)
    g = g.masked_fill(pinned.unsqueeze(1), 0.0)
    e0 = float(e_cur)
    g0_rms = float(g[free].square().mean().sqrt()) if bool(free.any()) else 0.0
    if g0_rms <= tol_grms:
        return u, {"e0": e0, "e_star": e0, "g0_rms": g0_rms, "g_star_rms": g0_rms, "newton_iters": 0, "cg_iters": 0}

    newton_iters = 0
    cg_iters = 0
    damp = 1e-7
    for it in range(max_newton):
        g_rms = float(g[free].square().mean().sqrt())
        if g_rms <= tol_grms:
            break
        newton_iters = it + 1

        d = torch.zeros_like(u)
        r = -g
        z = solve_sym3x3_blocks(h6, r, eps=1e-18).masked_fill(pinned.unsqueeze(1), 0.0)
        p = z.clone()
        rz = float((r * z).sum())
        r0_norm = float(r.norm())
        cg_tol = min(1e-2, max(1e-8, 0.1 * g_rms / max(g0_rms, 1e-12))) * r0_norm
        neg_curv = False

        for _ in range(max_cg):
            cg_iters += 1
            hp = ev.hvp(u, p).masked_fill(pinned.unsqueeze(1), 0.0)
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
            z = solve_sym3x3_blocks(h6, r, eps=1e-18).masked_fill(pinned.unsqueeze(1), 0.0)
            rz_new = float((r * z).sum())
            beta = rz_new / max(rz, 1e-30)
            p = z + beta * p
            rz = rz_new

        slope = float((g * d).sum())
        if slope >= 0.0 or not torch.isfinite(d).all():
            d = -solve_sym3x3_blocks(h6, g, eps=1e-18).masked_fill(pinned.unsqueeze(1), 0.0)
            slope = float((g * d).sum())
            damp = min(damp * 10.0, 1.0)
        elif neg_curv:
            damp = min(damp * 5.0, 1.0)
        else:
            damp = max(damp * 0.5, 1e-9)

        step = 1.0
        accepted = False
        for _ in range(40):
            cand = u + step * d
            if pin_t is not None and bool(pinned.any()):
                cand[pinned] = pin_t[pinned]
            e_new, g_new, h6_new = eval_f64(cand)
            if torch.isfinite(e_new) and float(e_new) <= float(e_cur) + 1e-4 * step * slope:
                u, e_cur, g, h6 = cand, e_new, g_new.masked_fill(pinned.unsqueeze(1), 0.0), h6_new
                accepted = True
                break
            step *= 0.5
        if not accepted:
            damp = min(damp * 10.0, 10.0)
            if damp >= 10.0:
                break

    g_star_rms = float(g[free].square().mean().sqrt()) if bool(free.any()) else 0.0
    return u, {
        "e0": e0,
        "e_star": float(e_cur),
        "g0_rms": g0_rms,
        "g_star_rms": g_star_rms,
        "newton_iters": newton_iters,
        "cg_iters": cg_iters,
    }


def _stiffness_ratio(ev: CrucibleEvaluator) -> float:
    """max/min of the per-node block trace of the Hessian at the initial state."""
    u0 = ev.spec.initial_state().to(device=ev.device, dtype=ev.dtype)
    _e, _g, h6 = ev.eval(u0, u0, u0, need_hess=True, spd_eps=1e-9)
    trace = (h6[:, 0] + h6[:, 1] + h6[:, 2]) / 3.0
    free = ~ev.pinned
    t = trace[free]
    return float(t.max() / t.min().clamp_min(1e-30))


def _compute_newton_truth(specs: list[ABDCrucibleSpec], out_path: Path, device: torch.device) -> dict[str, dict]:
    if out_path.exists():
        return torch.load(out_path, map_location="cpu", weights_only=False)
    truth: dict[str, dict] = {}
    for spec in specs:
        ev = CrucibleEvaluator(spec, dtype=torch.float64, device=device)
        u = ev.spec.initial_state().to(device=device, dtype=torch.float64)
        u_init = u.clone()
        vel = torch.zeros_like(u)
        pinned = ev.pinned
        # Full-length pin targets: pinned rows never move, so the initial state is the target.
        pin_targets = u_init.clone() if bool(pinned.any()) else None
        free = ~pinned
        frame_records = []
        t0 = time.perf_counter()
        for f in range(spec.frames):
            inertial = u + spec.dt * vel
            if pin_targets is not None:
                inertial[pinned] = pin_targets[pinned]
            u_star, info = solve_crucible_newton(
                ev, inertial, inertial, u, pin_targets=pin_targets,
                max_newton=80, max_cg=200, tol_grms=1e-8,
            )
            vel = (u_star - u) / spec.dt
            u = u_star
            m = ev.metrics(u)
            frame_records.append({
                "frame": f,
                "e0": info["e0"],
                "e_star": info["e_star"],
                "g0_rms": info["g0_rms"],
                "g_star_rms": info["g_star_rms"],
                "newton_iters": info["newton_iters"],
                "cg_iters": info["cg_iters"],
                "probe_disp": float(u[spec.probe_node, spec.probe_axis] - u_init[spec.probe_node, spec.probe_axis]),
                "ortho_err_max": m["ortho_err_max"],
                "det_min": m["det_min"],
                "joint_drift_max_mm": m["joint_drift_max_mm"],
            })
        elapsed = time.perf_counter() - t0
        truth[spec.name] = {
            "frames": frame_records,
            "final_probe_disp": frame_records[-1]["probe_disp"],
            "final_state": u.cpu(),
            "stiffness_ratio": _stiffness_ratio(ev),
            "elapsed_s": elapsed,
        }
        n_iters = [r["newton_iters"] for r in frame_records]
        print(
            f"[Newton-PCG] {spec.name:34s} | bodies={spec.num_bodies} nodes={ev.num_nodes:4d} "
            f"| probe={frame_records[-1]['probe_disp'] * 1000:8.3f}mm "
            f"| g*={frame_records[-1]['g_star_rms']:.2e} | ortho={frame_records[-1]['ortho_err_max']:.2e} "
            f"| drift={frame_records[-1]['joint_drift_max_mm']:.3e}mm "
            f"| newton(mean/max)={sum(n_iters) / len(n_iters):.1f}/{max(n_iters)} "
            f"| H-ratio={truth[spec.name]['stiffness_ratio']:.2e} | {elapsed:.1f}s",
            flush=True,
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(truth, out_path)
    return truth


def _load_network(weights_path: str, device: torch.device) -> LearnedOptimizer:
    return load_foundation_network(weights_path, device)


# ---------------------------------------------------------------------------------------------
# Model evaluation (5-layer diagnostics)
# ---------------------------------------------------------------------------------------------


@torch.no_grad()
def evaluate_abd_model(
    model_name: str,
    network: LearnedOptimizer | None,
    specs: list[ABDCrucibleSpec],
    truth: dict[str, dict],
    *,
    mode: str = "network",  # "network" or "block_jacobi"
    k_override: int | None = None,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> tuple[list[dict], list[dict]]:
    summaries = []
    iter_profiles = []

    for spec in specs:
        K = spec.K if k_override is None else k_override
        ev = CrucibleEvaluator(spec, dtype=dtype, device=device)
        u_init = spec.initial_state().to(device=device, dtype=dtype)
        _, _, h6_rest = ev.eval(u_init, u_init, u_init, need_hess=True, spd_eps=1e-9)
        v_stiff = (h6_rest[:, 0] + h6_rest[:, 1] + h6_rest[:, 2]) / 3.0
        inertia_diag = ev.inertia_diag()
        graph = _make_graph(ev, network, vertex_stiffness=v_stiff)
        coarse_nodes = 0 if graph.coarse is None else (len(graph.coarse.row_ptr) - 1)
        need_hess_every_iter = (
            mode == "block_jacobi"
            or (network is not None and getattr(network, "hessian_features", "none") != "none")
        )
        pinned = ev.pinned
        free = ~pinned
        # Full-length pin targets (pinned rows never move).
        pin_targets = u_init.clone() if bool(pinned.any()) else None

        u = u_init.clone()
        vel = torch.zeros_like(u)
        history = network.initial_history(u[None]) if network is not None else None
        truth_frames = truth[spec.name]["frames"]
        ref_final_probe = truth[spec.name]["final_probe_disp"]

        rho_list = []
        rel_gap_list = []
        grms_end_list = []
        monotone_hits = 0
        monotone_tot = 0
        zigzag_vals = []
        step_newton_ratios = []
        exploded = False
        probe_frames = {0, spec.frames // 2, spec.frames - 1}
        ev64 = CrucibleEvaluator(spec, dtype=torch.float64, device=device)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t_start = time.perf_counter()

        for f in range(spec.frames):
            inertial = u + spec.dt * vel
            if pin_targets is not None:
                inertial[pinned] = pin_targets[pinned]
            cand = inertial.clone()

            e_init, g_init, h6_init = ev.eval(cand, inertial, u, need_hess=True, spd_eps=1e-9)
            g_init_free = g_init.masked_fill(pinned[:, None], 0.0)
            g0_rms = float(g_init_free[free].square().mean().sqrt()) if bool(free.any()) else 0.0

            e_star_local = None
            if f in probe_frames and torch.isfinite(e_init) and g0_rms > 1e-7:
                _, ref_info = solve_crucible_newton(
                    ev64, cand.double(), inertial.double(), u.double(),
                    pin_targets=None if pin_targets is None else pin_targets.double(),
                    max_newton=40, max_cg=120, tol_grms=1e-7,
                )
                e_star_local = ref_info["e_star"]

            prev_e = float(e_init)
            prev_u = None
            g_cur = g_init
            h6_cur = h6_init

            for k in range(K):
                if mode == "block_jacobi":
                    upd = -0.5 * solve_sym3x3_blocks(h6_cur, g_cur)
                    upd = upd.masked_fill(pinned[:, None], 0.0)
                else:
                    use_hess = getattr(network, "hessian_features", "none") != "none"
                    step, history = network(
                        gradient=g_cur[None],
                        history=history,
                        pinned=pinned,
                        graph=graph,
                        hessian6=h6_cur if use_hess else None,
                        inertia_diag=inertia_diag if use_hess else None,
                    )
                    upd = step[0].masked_fill(pinned[:, None], 0.0)

                u_newt = solve_sym3x3_blocks(h6_cur, g_cur).masked_fill(pinned[:, None], 0.0)
                u_norm = upd[free].norm(dim=-1)
                un_norm = u_newt[free].norm(dim=-1)
                valid_n = un_norm > 1e-10
                if bool(valid_n.any()):
                    step_newton_ratios.append(float(torch.median(u_norm[valid_n] / un_norm[valid_n])))

                if prev_u is not None:
                    un = upd[free].norm(dim=-1)
                    pun = prev_u[free].norm(dim=-1)
                    mask_z = (un > 1e-12) & (pun > 1e-12)
                    if bool(mask_z.any()):
                        cos_v = (
                            (upd[free][mask_z] * prev_u[free][mask_z]).sum(-1) / (un[mask_z] * pun[mask_z])
                        ).clamp(-1.0, 1.0)
                        zigzag_vals.append(cos_v.float().cpu())
                        cos_med = float(torch.median(cos_v))
                    else:
                        cos_med = 0.0
                else:
                    cos_med = 0.0
                prev_u = upd

                cand = cand + upd
                if pin_targets is not None:
                    cand[pinned] = pin_targets[pinned]

                e_next, g_next, h6_next = ev.eval(
                    cand, inertial, u, need_hess=(need_hess_every_iter or k == K - 1), spd_eps=1e-9,
                )
                if not torch.isfinite(e_next) or not torch.isfinite(cand).all():
                    exploded = True
                    break

                en_val = float(e_next)
                monotone_tot += 1
                if en_val < prev_e:
                    monotone_hits += 1
                prev_e = en_val
                g_cur = g_next
                if h6_next is not None:
                    h6_cur = h6_next

                if f in probe_frames:
                    g_k_rms = float(g_cur.masked_fill(pinned[:, None], 0.0)[free].square().mean().sqrt())
                    rel_gap = None
                    if e_star_local is not None and (float(e_init) - e_star_local) > 1e-12:
                        rel_gap = (en_val - e_star_local) / (float(e_init) - e_star_local)
                    iter_profiles.append({
                        "model": model_name,
                        "scene": spec.name,
                        "family": spec.family,
                        "frame": f,
                        "iter": k + 1,
                        "K": K,
                        "g_rms": g_k_rms,
                        "energy": en_val,
                        "rel_energy_gap": rel_gap,
                        "zigzag_cos_p50": cos_med,
                    })

            if exploded:
                break

            g_end_free = g_cur.masked_fill(pinned[:, None], 0.0)
            g_end_rms = float(g_end_free[free].square().mean().sqrt()) if bool(free.any()) else 0.0
            grms_end_list.append(g_end_rms)
            if g0_rms > 1e-12 and g_end_rms > 0.0:
                rho_list.append(math.log10(g0_rms / max(g_end_rms, 1e-20)) / K)
            if e_star_local is not None and (float(e_init) - e_star_local) > 1e-12:
                rel_gap_list.append((prev_e - e_star_local) / (float(e_init) - e_star_local))

            vel = (cand - u) / spec.dt
            u = cand

        if device.type == "cuda":
            torch.cuda.synchronize()
        ms_per_step = (time.perf_counter() - t_start) * 1000.0 / max(1, spec.frames)

        if not exploded:
            m = ev.metrics(u)
            probe_disp = float(u[spec.probe_node, spec.probe_axis] - u_init[spec.probe_node, spec.probe_axis])
            probe_ratio = (probe_disp / ref_final_probe) if abs(ref_final_probe) > 1e-6 else None
        else:
            m = {k: float("nan") for k in (
                "ortho_err_max", "ortho_err_rms", "det_min", "joint_drift_max_mm",
                "joint_drift_rms_mm", "j_min", "vol_err_p99")}
            probe_disp = float("nan")
            probe_ratio = float("nan")

        if zigzag_vals:
            zz_all = torch.cat(zigzag_vals)
            zz_p50 = float(torch.quantile(zz_all, 0.50))
            zz_p10 = float(torch.quantile(zz_all, 0.10))
        else:
            zz_p50, zz_p10 = float("nan"), float("nan")

        rec = {
            "model": model_name,
            "scene": spec.name,
            "family": spec.family,
            "bodies": spec.num_bodies,
            "joints": len(spec.system.joints),
            "nodes": ev.num_nodes,
            "tet_verts": ev.n_tet,
            "coarse_nodes": coarse_nodes,
            "dt": spec.dt,
            "K": K,
            "kappa_ortho": spec.kappa_ortho,
            "k_joint": spec.k_joint,
            "mass_ratio": spec.mass_ratio,
            "stiffness_ratio": spec.stiffness_ratio,
            "exploded": exploded,
            "rho_K": float(np.mean(rho_list)) if rho_list else float("nan"),
            "rel_energy_gap": float(np.mean(rel_gap_list)) if rel_gap_list else float("nan"),
            "r_gRMS": float(np.mean(grms_end_list)) if grms_end_list else float("nan"),
            "ortho_err_max": m["ortho_err_max"],
            "ortho_err_rms": m["ortho_err_rms"],
            "det_min": m["det_min"],
            "joint_drift_max_mm": m["joint_drift_max_mm"],
            "joint_drift_rms_mm": m["joint_drift_rms_mm"],
            "monotone_rate": monotone_hits / max(1, monotone_tot),
            "zigzag_cos_p50": zz_p50,
            "zigzag_cos_p10": zz_p10,
            "step_newton_ratio_p50": float(np.median(step_newton_ratios)) if step_newton_ratios else float("nan"),
            "probe_disp_mm": probe_disp * 1000.0,
            "newton_probe_disp_mm": ref_final_probe * 1000.0,
            "probe_disp_ratio": probe_ratio,
            "j_min": m["j_min"],
            "vol_err_p99": m["vol_err_p99"],
            "ms_per_step": ms_per_step,
        }
        summaries.append(rec)
        print(
            f"[{model_name:14s}] {spec.name:34s} | expl={str(exploded):5s} | rhoK={rec['rho_K']:+.3f} "
            f"| relE={rec['rel_energy_gap']:.3e} | r_g={rec['r_gRMS']:.3e} | ortho={rec['ortho_err_max']:.2e} "
            f"| drift={rec['joint_drift_max_mm']:.3e}mm | mono={rec['monotone_rate']:.2f} "
            f"| zz50={zz_p50:+.2f} | C={coarse_nodes}",
            flush=True,
        )

    return summaries, iter_profiles


# ---------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_REGISTRY: dict[str, tuple[str, str | None]] = {
    "block_jacobi": ("block_jacobi", None),
    "official_1205": ("network", str(_REPO_ROOT / "checkpoints" / "2026-12-05.pt")),
    "multigrid": ("network", str(_REPO_ROOT / "checkpoints" / "2026-12-09-multigrid.pt")),
    "foundation_v2_w128": ("network", str(_REPO_ROOT / "checkpoints" / "2026-12-10-foundation-v2-w128.pt")),
    "foundation_v2_w192": ("network", str(_REPO_ROOT / "checkpoints" / "2026-12-10-foundation-v2-w192.pt")),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--models", type=str, default="all")
    parser.add_argument("--ckpt", type=str, default=None, help="Optional explicit checkpoint path to evaluate")
    parser.add_argument("--name", type=str, default="custom", help="Model name when using --ckpt")
    parser.add_argument("--truth-path", type=str, default=None, help="Shared newton_truth_abd.pt path")
    parser.add_argument("--truth-only", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--dtype", type=str, default="float32", choices=["float32", "float64"])
    parser.add_argument("--scenes", type=str, default=None, help="Optional comma-separated scene filter")
    parser.add_argument("--k", type=int, default=None, help="Override the per-scene iteration budget K")
    args = parser.parse_args()

    device = torch.device(args.device) if args.device else torch.device(
        "cuda:0" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = build_abd_crucibles(device)
    if args.scenes:
        wanted = {s.strip() for s in args.scenes.split(",") if s.strip()}
        specs = [s for s in specs if s.name in wanted]
        if not specs:
            raise SystemExit(f"no crucible matches --scenes {args.scenes!r}")
    truth_path = Path(args.truth_path) if args.truth_path else (out_dir / "newton_truth_abd.pt")
    truth = _compute_newton_truth(specs, truth_path, device)
    if args.truth_only:
        return

    if args.ckpt is not None:
        model_registry = {args.name: ("network", args.ckpt)}
        selected = [args.name]
    else:
        model_registry = dict(MODEL_REGISTRY)
        selected = list(model_registry) if args.models == "all" else [
            m.strip() for m in args.models.split(",") if m.strip()]
        unknown = [m for m in selected if m not in model_registry]
        if unknown:
            raise SystemExit(f"unknown model(s): {unknown}; available: {sorted(model_registry)}")

    all_summaries = []
    all_profiles = []
    for name in selected:
        mode, path = model_registry[name]
        if mode == "network" and (path is None or not Path(path).exists()):
            print(f"[skip] {name}: checkpoint not found ({path})", flush=True)
            continue
        net = None if mode == "block_jacobi" else _load_network(path, device)
        s, p = evaluate_abd_model(
            name, net, specs, truth, mode=mode, k_override=args.k,
            device=device, dtype=torch.float32 if args.dtype == "float32" else torch.float64,
        )
        all_summaries.extend(s)
        all_profiles.extend(p)

    tag = args.name if args.ckpt is not None else ("all" if args.models == "all" else "_".join(selected))
    with (out_dir / f"summary_{tag}.jsonl").open("w") as f:
        for row in all_summaries:
            f.write(json.dumps(row) + "\n")
    if all_summaries:
        with (out_dir / f"summary_{tag}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_summaries[0].keys()))
            writer.writeheader()
            writer.writerows(all_summaries)
    with (out_dir / f"iter_profiles_{tag}.jsonl").open("w") as f:
        for row in all_profiles:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
