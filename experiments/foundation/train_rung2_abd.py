"""Rung 2 Batched ABD + Coupled Rigid-Soft Trainer with 5-layer online diagnostic probes.

Isolates Most Difficult Problem #2:
  - Affine Body Dynamics rigid bodies with bilateral ball / revolute / distance joints
  - Rigid (ABD) <-> soft (tet) coupling in ONE unified vertex graph (body->vertex ball joints)
  - 1000:1 mass and ortho-stiffness heterogeneity, ground contact, dt from 1/300 s to 1/30 s
  - Single-GPU batched evaluation (one packed ABD system + one packed Warp tet launch per step)
  - Clean single-variable ablation knobs & structured JSONL logging

Episodes from different problems are packed into one ABD system by concatenating bodies, joints
and contact samples; per-episode time steps are handled by pre-scaling each body's consistent 4x4
mass matrix with ``1/dt_b^2`` and running the packed system at ``dt = 1``.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from examples.scenes import _cuboid_tets
from nedo.config import NetworkConfig, save_checkpoint
from nedo.energy.tet_hessian import (
    _snh_energy_grad_f64,
    compute_tet_dm_and_volume,
    eval_batched_tet_packed,
    tet_deformation_det,
)
from experiments.foundation._compat import (
    MeshGraph,
    MultigridMeshGraph,
    OptimizerModule as LearnedOptimizer,
    build_foundation_graph,
    build_from_config,
    forward_packed_any as forward_packed,
    join_multigrid_graphs as join_graphs,
    packed_features_for,
)
from nedo.physics.abd import (
    ABDSystem,
    BallJoint,
    DistanceJoint,
    RevoluteJoint,
    abd_graph_edges,
    abd_mass_matrix,
    affine_matrices,
    body_nodes,
    box_corner_samples,
    embed_positions,
    node_weights,
)
from nedo.state import History
from nedo.train.batch import _TotalEnergy, _TotalEnergyNormalized
from nedo.train.unroll import _unroll_weights

DT_CHOICES = (1.0 / 300.0, 1.0 / 120.0, 1.0 / 60.0, 1.0 / 30.0)
REGIMES = ("chain", "hetero", "drop", "coupled")


# ---------------------------------------------------------------------------------------------
# Translation-invariant revolute joint (see crucible_rung2_abd.py for the full rationale)
# ---------------------------------------------------------------------------------------------


class RevoluteJointAligned(RevoluteJoint):
    """Revolute joint whose axis term aligns the rotated axis ``A u`` instead of ``sum_k u_k q_k / L``."""

    def _axis_weights(self, lengths: torch.Tensor):
        w_a = self.axis_a.to(lengths.dtype) / lengths[self.body_a].reshape(-1, 1)
        out_a = torch.cat((-w_a.sum(dim=-1, keepdim=True), w_a), dim=-1)
        out_b = None
        if self.mode_b == "body":
            w_b = self.axis_b.to(lengths.dtype) / lengths[self.body_b].reshape(-1, 1)
            out_b = torch.cat((-w_b.sum(dim=-1, keepdim=True), w_b), dim=-1)
        return out_a, out_b


# ---------------------------------------------------------------------------------------------
# Problem description (device resident, batchable)
# ---------------------------------------------------------------------------------------------


@dataclass
class JointSpec:
    """One batched joint group of a single episode (local body / vertex indices)."""

    kind: str  # "ball" | "revolute" | "distance"
    mode: str  # "body" | "world" | "vertex"
    body_a: torch.Tensor
    local_a: torch.Tensor
    stiffness: torch.Tensor
    body_b: torch.Tensor | None = None
    local_b: torch.Tensor | None = None
    world_b: torch.Tensor | None = None
    vertex_b: torch.Tensor | None = None
    axis_a: torch.Tensor | None = None
    axis_b: torch.Tensor | None = None
    world_axis_b: torch.Tensor | None = None
    stiffness_axis: torch.Tensor | None = None
    rest_length: torch.Tensor | None = None


@dataclass
class TetPart:
    """Soft tetrahedral half of a coupled episode (float32, device resident)."""

    rest: torch.Tensor
    tets: torch.Tensor
    tet_mu: torch.Tensor
    tet_lam: torch.Tensor
    tet_density: torch.Tensor
    pinned: torch.Tensor
    dt: float
    gravity: float

    def __post_init__(self):
        self.dm_inv, self.volume = compute_tet_dm_and_volume(self.rest, self.tets)
        mass = torch.zeros(len(self.rest), device=self.rest.device, dtype=self.rest.dtype)
        tet_mass = self.volume * self.tet_density / 4.0
        for corner in range(4):
            mass.index_add_(0, self.tets[:, corner], tet_mass)
        self.vertex_mass = mass
        self.tets_i32 = self.tets.to(torch.int32).contiguous()


@dataclass
class ABDProblem:
    """One procedural ABD episode: bodies, joints, contact and an optional coupled tet mesh."""

    name: str
    regime: str
    lengths: torch.Tensor
    masses: torch.Tensor
    extents: torch.Tensor
    kappa: torch.Tensor
    volumes: torch.Tensor
    mass_matrix: torch.Tensor
    dt: float
    gravity: float
    joints: list[JointSpec]
    contact_body_ids: torch.Tensor
    contact_local: torch.Tensor
    ground_y: float
    ground_k: float
    ground_radius: float
    q0: torch.Tensor
    v0: torch.Tensor
    tet: TetPart | None = None
    kappa_ortho: float = 1.0e6
    k_joint: float = 1.0e6
    mass_ratio: float = 1.0
    stiffness_ratio: float = 1.0

    @property
    def num_bodies(self) -> int:
        return int(self.lengths.numel())

    @property
    def num_tet(self) -> int:
        return 0 if self.tet is None else len(self.tet.rest)

    @property
    def num_nodes(self) -> int:
        return 4 * self.num_bodies + self.num_tet

    def initial_state(self) -> torch.Tensor:
        if self.tet is None:
            return self.q0.clone()
        return torch.cat((self.q0, self.tet.rest), dim=0)

    def initial_velocity(self) -> torch.Tensor:
        if self.tet is None:
            return self.v0.clone()
        return torch.cat((self.v0, torch.zeros_like(self.tet.rest)), dim=0)

    def pinned(self) -> torch.Tensor:
        n_abd = 4 * self.num_bodies
        pins = torch.zeros(self.num_nodes, dtype=torch.bool, device=self.q0.device)
        if self.tet is not None:
            pins[n_abd:] = self.tet.pinned
        return pins


def build_joints(specs: list[JointSpec], *, episode_ids: list[int] | None = None,
                 body_offsets: list[int] | None = None, vertex_offsets: list[int] | None = None,
                 dtype: torch.dtype = torch.float32, device=None):
    """Group joint specs by ``(kind, mode)`` and build one batched joint object per group.

    ``body_offsets`` / ``vertex_offsets`` are per-spec index shifts (one entry per spec) applied to
    ``body_a``/``body_b`` and ``vertex_b`` so that episodes can be packed into one system.
    Returns ``(joints, joint_rows)`` where ``joint_rows[i]`` holds the episode id of every row of
    the ``i``-th built joint object.
    """
    episode_ids = [0] * len(specs) if episode_ids is None else list(episode_ids)
    body_offsets = [0] * len(specs) if body_offsets is None else list(body_offsets)
    vertex_offsets = [0] * len(specs) if vertex_offsets is None else list(vertex_offsets)
    groups: dict[tuple[str, str], list[tuple[JointSpec, int, int, int]]] = {}
    for idx, spec in enumerate(specs):
        groups.setdefault((spec.kind, spec.mode), []).append(
            (spec, int(episode_ids[idx]), int(body_offsets[idx]), int(vertex_offsets[idx])))

    def cat(items, name: str):
        first = getattr(items[0][0], name)
        if first is None:
            return None
        return torch.cat([getattr(item[0], name) for item in items], dim=0)

    def shifted(items, name: str, slot: int):
        """Concatenate ``name`` and add the per-spec offset stored at ``item[slot]``."""
        base = cat(items, name)
        if base is None:
            return None
        row_off = torch.cat([
            torch.full((len(item[0].body_a),), float(item[slot]), dtype=base.dtype, device=base.device)
            for item in items
        ])
        return base + (row_off if base.ndim == 1 else row_off.unsqueeze(-1))

    BODY_SLOT, VERTEX_SLOT = 2, 3
    joints = []
    joint_rows: list[torch.Tensor] = []
    for (kind, mode), items in groups.items():
        body_a = shifted(items, "body_a", BODY_SLOT).to(torch.long)
        local_a = cat(items, "local_a")
        stiffness = cat(items, "stiffness")
        body_b = shifted(items, "body_b", BODY_SLOT)
        local_b = cat(items, "local_b")
        world_b = cat(items, "world_b")
        vertex_b = shifted(items, "vertex_b", VERTEX_SLOT)
        if body_b is not None:
            body_b = body_b.to(torch.long)
        if vertex_b is not None:
            vertex_b = vertex_b.to(torch.long)
        if kind == "ball":
            joints.append(BallJoint(
                body_a, local_a, stiffness, body_b=body_b, local_b=local_b, world_b=world_b,
                vertex_b=vertex_b, dtype=dtype, device=device,
            ))
        elif kind == "revolute":
            joints.append(RevoluteJointAligned(
                body_a, local_a, cat(items, "axis_a"), stiffness,
                stiffness_axis=cat(items, "stiffness_axis"),
                body_b=body_b, local_b=local_b, axis_b=cat(items, "axis_b"),
                world_b=world_b, world_axis_b=cat(items, "world_axis_b"), dtype=dtype, device=device,
            ))
        elif kind == "distance":
            joints.append(DistanceJoint(
                body_a, local_a, cat(items, "rest_length"), stiffness, body_b=body_b, local_b=local_b,
                world_b=world_b, vertex_b=vertex_b, dtype=dtype, device=device,
            ))
        else:
            raise ValueError(f"unknown joint kind {kind!r}")
        joint_rows.append(torch.tensor(
            [episode for spec, episode, _bo, _vo in items for _ in range(len(spec.body_a))],
            dtype=torch.long, device=device if device is not None else body_a.device))
    return joints, joint_rows


def build_system(
    lengths: torch.Tensor,
    masses: torch.Tensor,
    extents: torch.Tensor,
    kappa: torch.Tensor,
    volumes: torch.Tensor,
    mass_matrix: torch.Tensor,
    *,
    dt: float,
    gravity: float,
    joints: list,
    contact_body_ids: torch.Tensor,
    contact_local: torch.Tensor,
    ground_y: float,
    ground_k: float,
    ground_radius: float,
    dtype: torch.dtype = torch.float32,
    device=None,
) -> ABDSystem:
    """Assemble an :class:`ABDSystem` with an explicit (possibly pre-scaled) mass matrix."""
    system = ABDSystem(
        lengths, masses, extents, kappa=kappa, volumes=volumes, dt=dt, gravity=gravity,
        joints=tuple(joints), contact_body_ids=contact_body_ids, contact_local=contact_local,
        ground_y=ground_y, ground_k=ground_k, ground_radius=ground_radius, dtype=dtype, device=device,
    )
    # ``dt`` is folded into the mass matrix so one packed system can host episodes with different
    # time steps (the inertial potential is 1/(2 dt^2) M (q - q~).(q - q~)).
    system.mass_matrix = mass_matrix
    system.dt = float(dt)
    return system


def problem_system(problem: ABDProblem, *, dtype: torch.dtype = torch.float32, device=None) -> ABDSystem:
    return build_system(
        problem.lengths, problem.masses, problem.extents, problem.kappa, problem.volumes,
        problem.mass_matrix, dt=problem.dt, gravity=problem.gravity,
        joints=build_joints(problem.joints, dtype=dtype, device=device)[0],
        contact_body_ids=problem.contact_body_ids, contact_local=problem.contact_local,
        ground_y=problem.ground_y, ground_k=problem.ground_k, ground_radius=problem.ground_radius,
        dtype=dtype, device=device,
    )


# ---------------------------------------------------------------------------------------------
# Procedural curriculum sampler
# ---------------------------------------------------------------------------------------------


def _unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-12)


def _rotation(rng: np.random.Generator) -> np.ndarray:
    """Random rotation matrix (uniform over SO(3))."""
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _lame(young: float, nu: float) -> tuple[float, float]:
    mu = young / (2.0 * (1.0 + nu))
    lam = young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    return mu, lam + mu


class ABDCurriculumSampler:
    """Deterministic procedural sampler over articulated ABD chains, drops and rigid-soft couplings.

    Regimes: ``chain`` (2-6 bodies, ball / revolute / distance joints, random link sizes and
    orientations), ``hetero`` (chains with up to 1000:1 mass and ortho-stiffness spread),
    ``drop`` (boxes falling onto the ground plane) and ``coupled`` (ABD rigid blocks ball-jointed
    to the free end of a soft tet cantilever).
    """

    def __init__(
        self,
        *,
        seed: int = 0,
        device="cpu",
        dtype: torch.dtype = torch.float32,
        dt_choices=DT_CHOICES,
        bodies_range=(2, 6),
        kappa_range=(1.0e5, 1.0e7),
        k_joint_range=(1.0e5, 1.0e7),
        mass_ratio_range=(1.0, 1000.0),
        stiffness_ratio_range=(1.0, 1000.0),
        ground_k_range=(1.0e4, 1.0e6),
        young_range=(1.0e4, 2.0e5),
        nu_range=(0.30, 0.48),
        density_range=(500.0, 2000.0),
        gravity: float = 9.81,
        coupled_blocks=(1, 2),
    ):
        self.seed = int(seed)
        self.counter = 0
        self.device = device
        self.dtype = dtype
        self.dt_choices = tuple(float(d) for d in dt_choices)
        self.bodies_range = (int(bodies_range[0]), int(bodies_range[1]))
        self.kappa_range = (float(kappa_range[0]), float(kappa_range[1]))
        self.k_joint_range = (float(k_joint_range[0]), float(k_joint_range[1]))
        self.mass_ratio_range = (float(mass_ratio_range[0]), float(mass_ratio_range[1]))
        self.stiffness_ratio_range = (float(stiffness_ratio_range[0]), float(stiffness_ratio_range[1]))
        self.ground_k_range = (float(ground_k_range[0]), float(ground_k_range[1]))
        self.young_range = (float(young_range[0]), float(young_range[1]))
        self.nu_range = (float(nu_range[0]), float(nu_range[1]))
        self.density_range = (float(density_range[0]), float(density_range[1]))
        self.gravity = float(gravity)
        self.coupled_blocks = (int(coupled_blocks[0]), int(coupled_blocks[1]))
        self.rng = np.random.default_rng(self.seed)

    # -- helpers ------------------------------------------------------------------------------
    def _t(self, arr) -> torch.Tensor:
        return torch.as_tensor(np.asarray(arr, dtype=np.float64), dtype=self.dtype, device=self.device)

    def _long(self, arr) -> torch.Tensor:
        return torch.as_tensor(np.asarray(arr, dtype=np.int64), dtype=torch.long, device=self.device)

    def _log_uniform(self, rng, low, high) -> float:
        return float(math.exp(rng.uniform(math.log(low), math.log(high))))

    def _joint_spec(self, kind, mode, *, body_a, local_a, stiffness, body_b=None, local_b=None,
                    world_b=None, vertex_b=None, axis_a=None, axis_b=None, world_axis_b=None,
                    stiffness_axis=None, rest_length=None) -> JointSpec:
        one = lambda v: self._t(v).reshape(-1, 3)
        scalar = lambda v: self._t(np.atleast_1d(v)).reshape(-1)
        return JointSpec(
            kind=kind, mode=mode, body_a=self._long(np.atleast_1d(body_a)), local_a=one(local_a),
            stiffness=scalar(stiffness),
            body_b=None if body_b is None else self._long(np.atleast_1d(body_b)),
            local_b=None if local_b is None else one(local_b),
            world_b=None if world_b is None else one(world_b),
            vertex_b=None if vertex_b is None else self._long(np.atleast_1d(vertex_b)),
            axis_a=None if axis_a is None else one(axis_a),
            axis_b=None if axis_b is None else one(axis_b),
            world_axis_b=None if world_axis_b is None else one(world_axis_b),
            stiffness_axis=None if stiffness_axis is None else scalar(stiffness_axis),
            rest_length=None if rest_length is None else scalar(rest_length),
        )

    def _finish(self, name, regime, *, lengths, masses, extents, kappa, dt, joints, q0, v0,
                contact_body_ids=None, contact_local=None, ground_y=0.0, ground_k=0.0,
                ground_radius=0.0, tet=None, k_joint=1.0e6, mass_ratio=1.0, stiffness_ratio=1.0):
        lengths_t = self._t(lengths)
        masses_t = self._t(masses)
        extents_t = self._t(extents).reshape(-1, 3)
        kappa_t = self._t(np.atleast_1d(kappa)).reshape(-1)
        if kappa_t.numel() == 1:
            kappa_t = kappa_t.expand(len(lengths_t))
        volumes_t = extents_t.prod(dim=-1)
        mass_matrix = abd_mass_matrix(
            masses_t, extents_t, lengths_t, dtype=self.dtype, device=self.device,
        )
        if contact_body_ids is None:
            if ground_k > 0.0:
                contact_body_ids, contact_local = box_corner_samples(extents_t)
            else:
                contact_body_ids = torch.zeros(0, dtype=torch.long, device=self.device)
                contact_local = extents_t.new_zeros((0, 3))
        return ABDProblem(
            name=name, regime=regime, lengths=lengths_t, masses=masses_t, extents=extents_t,
            kappa=kappa_t, volumes=volumes_t, mass_matrix=mass_matrix, dt=float(dt),
            gravity=self.gravity, joints=joints,
            contact_body_ids=contact_body_ids, contact_local=contact_local,
            ground_y=float(ground_y), ground_k=float(ground_k), ground_radius=float(ground_radius),
            q0=self._t(q0), v0=self._t(v0), tet=tet,
            kappa_ortho=float(kappa_t.max()), k_joint=float(k_joint),
            mass_ratio=float(mass_ratio), stiffness_ratio=float(stiffness_ratio),
        )

    def _rest_nodes(self, centers: np.ndarray, lengths: np.ndarray) -> np.ndarray:
        """ABD rest layout ``q[b,k] = p_b + L_b e_k``."""
        n = len(centers)
        nodes = np.zeros((n, 4, 3))
        nodes[:, 1:, :] = lengths.reshape(-1, 1, 1) * np.eye(3).reshape(1, 3, 3)
        return (nodes + centers.reshape(-1, 1, 3)).reshape(4 * n, 3)

    # -- regimes ------------------------------------------------------------------------------
    def _chain(self, rng, dt: float, *, hetero: bool) -> ABDProblem:
        n = int(rng.integers(self.bodies_range[0], self.bodies_range[1] + 1))
        link = rng.uniform(0.10, 0.40, size=n)
        width = rng.uniform(0.03, 0.08, size=n)
        lengths = 0.5 * link
        extents = np.stack([link, width, width], axis=1)
        density = rng.uniform(*self.density_range)
        masses = density * extents.prod(axis=1)
        kappa_base = self._log_uniform(rng, *self.kappa_range)
        kappa = np.full(n, kappa_base)
        mass_ratio = stiffness_ratio = 1.0
        if hetero:
            mass_ratio = self._log_uniform(rng, *self.mass_ratio_range)
            stiffness_ratio = self._log_uniform(rng, *self.stiffness_ratio_range)
            spread = rng.uniform(-0.5, 0.5, size=n)
            spread = spread - spread.min() - 0.5 * (spread.max() - spread.min())
            masses = masses * mass_ratio ** spread
            kappa = kappa_base * stiffness_ratio ** spread
        k_joint = self._log_uniform(rng, *self.k_joint_range)

        d = _unit(rng.normal(size=3))
        probe = rng.normal(size=3)
        e = _unit(probe - d * float(probe @ d))
        p0 = rng.uniform(-0.1, 0.1, size=3)
        rot = _rotation(rng)
        centers = np.zeros((n, 3))
        cursor = p0.copy()
        for b in range(n):
            centers[b] = cursor + 0.5 * link[b] * d
            cursor = cursor + link[b] * d

        kinds = [("ball", "revolute", "distance")[int(i)] for i in rng.integers(0, 3, size=n)]
        joints: list[JointSpec] = []
        for b in range(n):
            kind = kinds[b]
            if b == 0:
                if kind == "distance":
                    local_a = -0.5 * link[b] * d + 0.5 * width[b] * e
                    world_b = centers[b] + local_a - width[b] * e
                    joints.append(self._joint_spec(
                        "distance", "world", body_a=b, local_a=local_a, stiffness=k_joint,
                        world_b=world_b @ rot.T, rest_length=width[b],
                    ))
                elif kind == "revolute":
                    joints.append(self._joint_spec(
                        "revolute", "world", body_a=b, local_a=-0.5 * link[b] * d, stiffness=k_joint,
                        axis_a=e, world_b=p0 @ rot.T, world_axis_b=e @ rot.T, stiffness_axis=k_joint,
                    ))
                else:
                    joints.append(self._joint_spec(
                        "ball", "world", body_a=b, local_a=-0.5 * link[b] * d, stiffness=k_joint,
                        world_b=p0 @ rot.T,
                    ))
            else:
                if kind == "distance":
                    local_a = -0.5 * link[b] * d + 0.5 * width[b] * e
                    local_b = 0.5 * link[b - 1] * d - 0.5 * width[b - 1] * e
                    rest = 0.5 * (width[b] + width[b - 1])
                    joints.append(self._joint_spec(
                        "distance", "body", body_a=b, local_a=local_a, stiffness=k_joint,
                        body_b=b - 1, local_b=local_b, rest_length=rest,
                    ))
                elif kind == "revolute":
                    joints.append(self._joint_spec(
                        "revolute", "body", body_a=b, local_a=-0.5 * link[b] * d, stiffness=k_joint,
                        axis_a=e, body_b=b - 1, local_b=0.5 * link[b - 1] * d, axis_b=e,
                        stiffness_axis=k_joint,
                    ))
                else:
                    joints.append(self._joint_spec(
                        "ball", "body", body_a=b, local_a=-0.5 * link[b] * d, stiffness=k_joint,
                        body_b=b - 1, local_b=0.5 * link[b - 1] * d,
                    ))

        # Rigidly rotate the whole configuration: A -> R A keeps A^T A = I, so the rigidity
        # penalty stays exactly zero while the chain orientation becomes uniformly random.
        q0 = self._rest_nodes(centers, lengths) @ rot.T
        vel = rng.uniform(-0.3, 0.3, size=3)
        v0 = np.tile(vel, (4 * n, 1))
        return self._finish(
            f"chain:{'hetero' if hetero else 'uniform'}:{self.counter}", "hetero" if hetero else "chain",
            lengths=lengths, masses=masses, extents=extents, kappa=kappa, dt=dt, joints=joints,
            q0=q0, v0=v0, k_joint=k_joint, mass_ratio=mass_ratio, stiffness_ratio=stiffness_ratio,
        )

    def _drop(self, rng, dt: float) -> ABDProblem:
        n = int(rng.integers(1, 5))
        extents = rng.uniform(0.06, 0.20, size=(n, 3))
        lengths = 0.5 * extents.max(axis=1)
        masses = rng.uniform(*self.density_range) * extents.prod(axis=1)
        kappa = self._log_uniform(rng, *self.kappa_range)
        centers = np.zeros((n, 3))
        centers[:, 0] = rng.uniform(-0.1, 0.1, size=n)
        centers[:, 2] = rng.uniform(-0.1, 0.1, size=n)
        centers[:, 1] = rng.uniform(0.15, 0.60, size=n) + 0.5 * extents[:, 1]
        q0 = self._rest_nodes(centers, lengths)
        v0 = np.zeros_like(q0)
        v0[:, 1] = -rng.uniform(0.0, 1.5)
        return self._finish(
            f"drop:{self.counter}", "drop", lengths=lengths, masses=masses, extents=extents,
            kappa=kappa, dt=dt, joints=[], q0=q0, v0=v0, ground_y=0.0,
            ground_k=self._log_uniform(rng, *self.ground_k_range), ground_radius=0.0,
            k_joint=0.0,
        )

    def _coupled(self, rng, dt: float) -> ABDProblem:
        cells = (int(rng.integers(4, 11)), int(rng.integers(1, 4)), int(rng.integers(1, 4)))
        cell = float(rng.uniform(0.03, 0.06))
        rest_np, tets_np = _cuboid_tets(*cells, cell)
        hanging = bool(rng.integers(2))
        pin_np = rest_np[:, 0] < 1e-6
        if hanging:
            rest_np = rest_np[:, [1, 0, 2]].copy()
            rest_np[:, 1] *= -1.0
        young = self._log_uniform(rng, *self.young_range)
        nu = float(rng.uniform(*self.nu_range))
        mu, lam = _lame(young, nu)
        tet = TetPart(
            rest=self._t(rest_np),
            tets=self._long(tets_np),
            tet_mu=torch.full((len(tets_np),), mu, dtype=self.dtype, device=self.device),
            tet_lam=torch.full((len(tets_np),), lam, dtype=self.dtype, device=self.device),
            tet_density=torch.full((len(tets_np),), 1000.0, dtype=self.dtype, device=self.device),
            pinned=torch.as_tensor(pin_np, dtype=torch.bool, device=self.device),
            dt=float(dt),
            gravity=self.gravity,
        )

        free = ~pin_np
        axis = 1 if hanging else 0
        sign = -1.0 if hanging else 1.0
        coord = rest_np[:, axis] * sign
        order = np.argsort(-coord)
        order = [i for i in order if free[i]]
        n_blocks = int(rng.integers(self.coupled_blocks[0], self.coupled_blocks[1] + 1))
        picks = order[: max(n_blocks, 1)]

        extents = rng.uniform(0.06, 0.15, size=(len(picks), 3))
        lengths = 0.5 * extents.max(axis=1)
        masses = rng.uniform(1000.0, 5000.0) * extents.prod(axis=1)
        kappa = self._log_uniform(rng, *self.kappa_range)
        k_joint = self._log_uniform(rng, *self.k_joint_range)
        centers = np.zeros((len(picks), 3))
        joints: list[JointSpec] = []
        for b, vertex in enumerate(picks):
            tip = rest_np[vertex]
            local_a = np.array([-0.5 * extents[b, 0], 0.0, 0.0])
            centers[b] = tip - local_a
            joints.append(self._joint_spec(
                "ball", "vertex", body_a=b, local_a=local_a, stiffness=k_joint, vertex_b=vertex,
            ))
        q0 = self._rest_nodes(centers, lengths)
        v0 = np.zeros_like(q0)
        return self._finish(
            f"coupled:{self.counter}", "coupled", lengths=lengths, masses=masses, extents=extents,
            kappa=kappa, dt=dt, joints=joints, q0=q0, v0=v0, tet=tet, k_joint=k_joint,
        )

    # -- public API ---------------------------------------------------------------------------
    def sample(self, regime: str | None = None) -> ABDProblem:
        self.counter += 1
        rng = np.random.default_rng([self.seed, 7, self.counter])
        regime = regime or REGIMES[int(rng.integers(len(REGIMES)))]
        dt = self.dt_choices[int(rng.integers(len(self.dt_choices)))]
        if regime == "chain":
            return self._chain(rng, dt, hetero=False)
        if regime == "hetero":
            return self._chain(rng, dt, hetero=True)
        if regime == "drop":
            return self._drop(rng, dt)
        if regime == "coupled":
            return self._coupled(rng, dt)
        raise ValueError(f"unknown regime {regime!r}")


# ---------------------------------------------------------------------------------------------
# Packed multi-episode batch
# ---------------------------------------------------------------------------------------------


class PackedBatch:
    """One packed ABD system (+ one packed tet launch) for a group of episodes.

    Node layout of the unified vector: ``[q_abd (4 * sum B); x_tet (sum V)]``.
    """

    def __init__(self, problems: list[ABDProblem], *, dtype: torch.dtype = torch.float32, device=None):
        self.problems = problems
        self.dtype = dtype
        self.device = device if device is not None else problems[0].q0.device
        self.num_episodes = len(problems)
        self.body_counts = [p.num_bodies for p in problems]
        self.tet_counts = [p.num_tet for p in problems]
        self.tet_episodes = [e for e, p in enumerate(problems) if p.tet is not None]
        self.body_offsets = np.cumsum([0] + self.body_counts).tolist()
        self.tet_offsets = np.cumsum([0] + self.tet_counts).tolist()
        self.n_abd = 4 * sum(self.body_counts)
        self.n_tet = sum(self.tet_counts)
        self.num_nodes = self.n_abd + self.n_tet
        self.node_counts = [p.num_nodes for p in problems]
        self.body_episode = torch.repeat_interleave(
            torch.arange(self.num_episodes, device=self.device, dtype=torch.int64),
            torch.tensor(self.body_counts, dtype=torch.int64, device=self.device),
        )
        # Per-episode node counts (segment lengths of the unified vector) and node -> episode ids.
        # The node vector is episode-contiguous ([4B_e ABD nodes; V_e tet nodes] per episode), while
        # the packed evaluation works on [all ABD nodes; all tet nodes]; these two index maps
        # translate between the two layouts.
        self.v_lens = torch.tensor(self.node_counts, dtype=torch.int64, device=self.device)
        self.node_ids = torch.repeat_interleave(
            torch.arange(self.num_episodes, device=self.device, dtype=torch.int64),
            self.v_lens,
        )
        node_offsets = np.cumsum([0] + self.node_counts).tolist()
        abd_src, tet_src = [], []
        for e, problem in enumerate(problems):
            base = node_offsets[e]
            abd_src.append(torch.arange(base, base + 4 * problem.num_bodies, device=self.device))
            if problem.num_tet:
                tet_src.append(torch.arange(
                    base + 4 * problem.num_bodies, base + problem.num_nodes, device=self.device))
        self.abd_from_node = torch.cat(abd_src) if abd_src else torch.zeros(0, dtype=torch.long, device=self.device)
        self.tet_from_node = torch.cat(tet_src) if tet_src else torch.zeros(0, dtype=torch.long, device=self.device)
        node_from_eval = torch.empty(self.num_nodes, dtype=torch.long, device=self.device)
        node_from_eval[self.abd_from_node] = torch.arange(self.n_abd, device=self.device)
        if self.n_tet:
            node_from_eval[self.tet_from_node] = self.n_abd + torch.arange(self.n_tet, device=self.device)
        self.node_from_eval = node_from_eval

        cat = lambda name: torch.cat([getattr(p, name) for p in problems], dim=0)
        self.lengths_b = cat("lengths")
        self.masses = cat("masses")
        self.extents = cat("extents")
        self.kappa = cat("kappa")
        self.volumes = cat("volumes")
        # Fold each episode's dt into its consistent mass matrix (packed system runs at dt = 1).
        scales = torch.cat([
            torch.full((p.num_bodies,), 1.0 / (p.dt * p.dt), dtype=dtype, device=self.device)
            for p in problems
        ])
        self.mass_matrix = cat("mass_matrix") * scales.reshape(-1, 1, 1)

        specs: list[JointSpec] = []
        spec_episode: list[int] = []
        spec_body_offset: list[int] = []
        spec_vertex_offset: list[int] = []
        for e, problem in enumerate(problems):
            for spec in problem.joints:
                specs.append(spec)
                spec_episode.append(e)
                spec_body_offset.append(self.body_offsets[e])
                spec_vertex_offset.append(self.tet_offsets[e] if problem.tet is not None else 0)
        self.joints, self.joint_rows = build_joints(
            specs, episode_ids=spec_episode, body_offsets=spec_body_offset,
            vertex_offsets=spec_vertex_offset, dtype=dtype, device=self.device)

        contact_ids = []
        contact_local = []
        for e, problem in enumerate(problems):
            if problem.contact_body_ids.numel():
                contact_ids.append(problem.contact_body_ids + self.body_offsets[e])
                contact_local.append(problem.contact_local)
        if contact_ids:
            self.contact_body_ids = torch.cat(contact_ids)
            self.contact_local = torch.cat(contact_local)
        else:
            self.contact_body_ids = torch.zeros(0, dtype=torch.long, device=self.device)
            self.contact_local = self.extents.new_zeros((0, 3))
        ground = [p for p in problems if p.ground_k > 0.0]
        ground_k = max((p.ground_k for p in ground), default=0.0)
        ground_y = ground[0].ground_y if ground else 0.0
        ground_radius = ground[0].ground_radius if ground else 0.0

        self.system = build_system(
            self.lengths_b, self.masses, self.extents, self.kappa, self.volumes, self.mass_matrix,
            dt=1.0, gravity=problems[0].gravity, joints=self.joints,
            contact_body_ids=self.contact_body_ids, contact_local=self.contact_local,
            ground_y=ground_y, ground_k=ground_k, ground_radius=ground_radius,
            dtype=dtype, device=self.device,
        )

        self.pinned = torch.cat([p.pinned() for p in problems]).to(self.device)
        self.pin_mask = self.pinned[:, None]

        # Coupling bookkeeping (ball joints only -> constant vertex block).
        self.coupling: list[tuple] = []
        coupling_h6 = torch.zeros((self.n_tet, 6), dtype=dtype, device=self.device)
        four = torch.arange(4, device=self.device)
        for joint in self.joints:
            if getattr(joint, "mode_b", None) != "vertex":
                continue
            if not isinstance(joint, BallJoint):
                raise NotImplementedError("coupled episodes support BallJoint body->vertex coupling only")
            body_a = joint.body_a
            vertex_b = joint.vertex_b
            w_a = node_weights(joint.local_a.to(dtype), self.lengths_b[body_a])
            node_idx = body_a.reshape(-1, 1) * 4 + four.reshape(1, 4)
            stiffness = joint.stiffness.to(dtype).reshape(-1)
            self.coupling.append((body_a, w_a, node_idx, stiffness, vertex_b))
            for row, k in zip(vertex_b.tolist(), stiffness.tolist()):
                coupling_h6[row, 0] += k
                coupling_h6[row, 1] += k
                coupling_h6[row, 2] += k
        self.coupling_h6 = coupling_h6

        # Packed tet arrays.
        if self.n_tet:
            tets = []
            for e in self.tet_episodes:
                tets.append(problems[e].tet.tets_i32.to(self.device) + self.tet_offsets[e])
            self.tets_packed = torch.cat(tets, dim=0)
            self.dm_inv = torch.cat([problems[e].tet.dm_inv for e in self.tet_episodes], dim=0)
            self.volume = torch.cat([problems[e].tet.volume for e in self.tet_episodes], dim=0)
            self.tet_mu = torch.cat([problems[e].tet.tet_mu for e in self.tet_episodes], dim=0)
            self.tet_lam = torch.cat([problems[e].tet.tet_lam for e in self.tet_episodes], dim=0)
            self.tet_mass = torch.cat([problems[e].tet.vertex_mass for e in self.tet_episodes], dim=0)
            self.tet_v_lens = torch.tensor(
                [self.tet_counts[e] for e in self.tet_episodes], dtype=torch.int64, device=self.device)
            self.t_lens = torch.tensor(
                [len(problems[e].tet.tets) for e in self.tet_episodes], dtype=torch.int64, device=self.device)
            self.dt_v = torch.cat([
                torch.full((self.tet_counts[e],), problems[e].dt, dtype=dtype, device=self.device)
                for e in self.tet_episodes])
            self.grav_v = torch.cat([
                torch.full((self.tet_counts[e],), problems[e].gravity, dtype=dtype, device=self.device)
                for e in self.tet_episodes])
            self.has_g_v = torch.zeros(self.n_tet, dtype=torch.int32, device=self.device)
            self.gy_v = torch.zeros(self.n_tet, dtype=dtype, device=self.device)
            self.tet_episode_index = torch.tensor(self.tet_episodes, dtype=torch.int64, device=self.device)

    # -- evaluation ---------------------------------------------------------------------------
    def _body_energies(self, q: torch.Tensor, inertial: torch.Tensor) -> torch.Tensor:
        """Per-body ortho + inertia + gravity + ground-contact energy (float64 safe in float32)."""
        nodes = body_nodes(q)
        a_mat = affine_matrices(q, self.lengths_b)
        eye = torch.eye(3, dtype=q.dtype, device=q.device)
        s_mat = a_mat.transpose(1, 2) @ a_mat - eye
        e_ortho = 0.5 * self.kappa * self.volumes * s_mat.square().sum(dim=(-2, -1))

        d = nodes - body_nodes(inertial)
        md = torch.einsum("bij,bjc->bic", self.mass_matrix, d)
        e_inert = 0.5 * (d * md).sum(dim=(-2, -1))

        g = torch.zeros(3, dtype=q.dtype, device=q.device)
        g[1] = -self.problems[0].gravity
        e_grav = -(self.masses * (nodes[:, 0] * g).sum(dim=-1))

        e_contact = q.new_zeros(self.lengths_b.numel())
        if self.system.ground_k > 0.0 and self.contact_body_ids.numel():
            x = embed_positions(q, self.contact_body_ids, self.contact_local, self.lengths_b)
            pen = (self.system.ground_radius - (x[:, 1] - self.system.ground_y)).clamp_min(0.0)
            e_sample = self.system.ground_k * pen.pow(3) / 3.0
            e_contact.index_add_(0, self.contact_body_ids, e_sample)
        return e_ortho + e_inert + e_grav + e_contact

    def _joint_energies(self, q: torch.Tensor, x: torch.Tensor | None) -> torch.Tensor:
        """Per-episode joint energy contribution."""
        out = q.new_zeros(self.num_episodes)
        for joint, rows in zip(self.joints, self.joint_rows):
            ball = joint.ball if isinstance(joint, RevoluteJoint) else joint
            xa, xb = ball.anchor_positions(q, self.lengths_b, x_vertices=x)
            res = xa - xb
            k = joint.stiffness.to(q.dtype).reshape(-1)
            if isinstance(joint, DistanceJoint):
                d0 = joint.rest_length.to(q.dtype).reshape(-1)
                energy = 0.5 * k * (res.norm(dim=-1) - d0).square()
            else:
                energy = 0.5 * k * res.square().sum(dim=-1)
                if isinstance(joint, RevoluteJoint):
                    ya, yb = joint.axis_positions(q, self.lengths_b)
                    k_axis = joint.stiffness_axis.to(q.dtype).reshape(-1)
                    energy = energy + 0.5 * k_axis * (ya - yb).square().sum(dim=-1)
            out.index_add_(0, rows, energy)
        return out

    def _tet_eval(self, x, ix, cur, *, need_energy, need_grad, need_hess):
        """Packed tet evaluation: Warp batched launch on CUDA, pure-torch fallback on CPU."""
        if self.device.type == "cuda":
            return eval_batched_tet_packed(
                x, ix, cur, self.tet_mass, self.dt_v, self.grav_v, self.has_g_v, self.gy_v,
                self.tets_packed, self.dm_inv, self.volume, self.tet_mu, self.tet_lam,
                self.tet_v_lens, self.t_lens, ground_radius=0.0, ground_k=0.0,
                need_energy=need_energy, need_grad=need_grad, need_hess=need_hess,
            )
        energies, grads, hess = [], [], []
        for e in self.tet_episodes:
            lo = self.tet_offsets[e]
            hi = lo + self.tet_counts[e]
            tet = self.problems[e].tet
            e_t, g_t, h6_t, _cache = _snh_energy_grad_f64(
                x[lo:hi], ix[lo:hi], cur[lo:hi], tet.tets, tet.dm_inv, tet.volume, tet.tet_mu,
                tet.tet_lam, tet.vertex_mass, tet.dt, tet.gravity, False, 0.0, 0.0, 0.0,
            )
            energies.append(e_t)
            if need_grad:
                grads.append(g_t)
            if need_hess:
                hess.append(h6_t)
        energy = torch.stack(energies) if need_energy else None
        grad = torch.cat(grads) if need_grad else None
        hess6 = torch.cat(hess) if need_hess else None
        return energy, grad, hess6

    def eval(self, u, inertial, current, *, need_energy=True, need_grad=True, need_hess=True,
             spd_eps: float | None = 1e-6):
        """Unified evaluation: per-episode energy, total gradient, block-diagonal Hessian.

        ``u`` / ``inertial`` / ``current`` and the returned gradient / Hessian all use the
        episode-contiguous node layout; the packed [ABD; tet] layout is used internally.
        """
        q, iq = u[self.abd_from_node], inertial[self.abd_from_node]
        x = u[self.tet_from_node] if self.n_tet else None
        terms = self.system.energy_grad_hess(
            q, iq, x_vertices=x, need_hess=need_hess, spd_eps=spd_eps,
        )
        grad = terms.grad if need_grad else None
        hess6 = terms.hess6
        energy = None
        if need_energy:
            energy = q.new_zeros(self.num_episodes)
            energy.index_add_(0, self.body_episode, self._body_energies(q, iq))
            if self.joints:
                energy = energy + self._joint_energies(q, x)
        if self.n_tet:
            ix = inertial[self.tet_from_node]
            e_t, g_t, h6_t = self._tet_eval(
                x, ix, current[self.tet_from_node], need_energy=need_energy,
                need_grad=need_grad, need_hess=need_hess,
            )
            if need_energy:
                energy = energy.index_add(0, self.tet_episode_index, e_t)
            if need_grad:
                grad = torch.cat((grad, g_t if terms.grad_vertices is None else g_t + terms.grad_vertices), dim=0)
            if need_hess:
                hess6 = torch.cat((hess6, h6_t + self.coupling_h6), dim=0)
        if need_grad:
            grad = grad[self.node_from_eval]
        if need_hess and hess6 is not None:
            hess6 = hess6[self.node_from_eval]
        return energy, grad, hess6

    # -- diagnostics --------------------------------------------------------------------------
    def episode_metrics(self, u: torch.Tensor) -> dict[str, torch.Tensor]:
        """Per-episode rigidity / joint-drift / inversion diagnostics."""
        q = u[self.abd_from_node]
        x = u[self.tet_from_node] if self.n_tet else None
        a_mat = affine_matrices(q, self.lengths_b)
        eye = torch.eye(3, dtype=q.dtype, device=q.device)
        s_mat = a_mat.transpose(1, 2) @ a_mat - eye
        ortho = s_mat.reshape(s_mat.shape[0], -1).norm(dim=1)
        det = torch.linalg.det(a_mat)

        body_len = torch.tensor(self.body_counts, dtype=torch.int64, device=q.device)
        ortho_rms = torch.segment_reduce(ortho.square(), "mean", lengths=body_len, unsafe=True).sqrt()
        ortho_max = torch.segment_reduce(ortho, "max", lengths=body_len, unsafe=True)
        det_min = torch.segment_reduce(det, "min", lengths=body_len, unsafe=True)

        drift_sq = q.new_zeros(self.num_episodes)
        drift_cnt = q.new_zeros(self.num_episodes)
        for joint, rows in zip(self.joints, self.joint_rows):
            d = joint.drift(q, self.lengths_b, x_vertices=x).reshape(-1)
            drift_sq.index_add_(0, rows, d.square())
            drift_cnt.index_add_(0, rows, torch.ones_like(d))
        joint_rms_mm = (drift_sq / drift_cnt.clamp_min(1.0)).sqrt() * 1000.0

        j_min = torch.full((self.num_episodes,), float("nan"), dtype=q.dtype, device=q.device)
        if self.n_tet:
            j = tet_deformation_det(x, self.tets_packed.to(torch.int64), self.dm_inv)
            per_tet = torch.segment_reduce(j, "min", lengths=self.t_lens, unsafe=True)
            j_min = j_min.index_copy(0, self.tet_episode_index, per_tet)
        return {
            "ortho_err_rms": ortho_rms,
            "ortho_err_max": ortho_max,
            "det_min": det_min,
            "joint_drift_rms_mm": joint_rms_mm,
            "j_min": j_min,
        }


# ---------------------------------------------------------------------------------------------
# Episode pool
# ---------------------------------------------------------------------------------------------


@dataclass
class ABDEpisode:
    problem: ABDProblem
    inertia_diag: torch.Tensor
    graph: MeshGraph
    positions: torch.Tensor
    velocity: torch.Tensor
    candidate: torch.Tensor
    inertial: torch.Tensor
    history: History
    frame: int
    iteration: int
    budget: int
    horizon: int


class ABDEpisodePool:
    def __init__(
        self,
        sampler: ABDCurriculumSampler,
        network: LearnedOptimizer,
        device: torch.device,
        pool_size: int,
        budgets: tuple[int, ...] = (12, 20, 32),
        horizons: tuple[int, ...] = (1, 2, 4, 8, 16, 32),
        horizon_unlock_steps: int = 1500,
    ):
        self.sampler = sampler
        self.network = network
        self.device = device
        self.pool_size = pool_size
        self.budgets = budgets
        self.horizons = horizons
        self.horizon_unlock_steps = horizon_unlock_steps
        self.resets = 0
        self.resets_by_regime: dict[str, int] = {}
        self.episodes: list[ABDEpisode] = []
        # Stratified regime quota across pool slots so no regime starves.
        probs = {"chain": 0.35, "hetero": 0.25, "drop": 0.15, "coupled": 0.25}
        self.slot_regimes = []
        for idx in range(pool_size):
            acc = 0.0
            chosen = REGIMES[-1]
            for name in REGIMES:
                acc += probs[name]
                if idx < int(pool_size * acc):
                    chosen = name
                    break
            self.slot_regimes.append(chosen)
        for idx in range(pool_size):
            self.episodes.append(self._make_episode(step=0, regime=self.slot_regimes[idx]))

    def _active_horizons(self, step: int) -> list[int]:
        if self.horizon_unlock_steps <= 0:
            return list(self.horizons)
        cnt = min(1 + step // self.horizon_unlock_steps, len(self.horizons))
        return list(self.horizons[:cnt])

    @torch.no_grad()
    def _make_episode(self, step: int, regime: str) -> ABDEpisode:
        problem = self.sampler.sample(regime)
        system = problem_system(problem, dtype=torch.float32, device=self.device)
        pos = problem.initial_state().to(self.device)
        vel = problem.initial_velocity().to(self.device)
        pinned = problem.pinned()
        inert = pos + problem.dt * vel
        if bool(pinned.any()):
            inert[pinned] = pos[pinned]

        # Static vertex stiffness proxy for stiffness_amg coarsening.
        single = PackedBatch([problem], dtype=torch.float32, device=self.device)
        _e, _g, h6 = single.eval(pos, inert, pos, need_energy=False, need_grad=False, need_hess=True)
        v_stiff = (h6[:, 0] + h6[:, 1] + h6[:, 2]) / 3.0

        inertia_diag = torch.cat([
            torch.diagonal(problem.mass_matrix, dim1=-2, dim2=-1).reshape(-1) / (problem.dt ** 2),
            torch.zeros(0, dtype=torch.float32, device=self.device)
            if problem.tet is None else problem.tet.vertex_mass / (problem.dt ** 2),
        ])

        edges = [abd_graph_edges(problem.num_bodies, system.joints, device=self.device)]
        if problem.tet is not None:
            tet_edges = torch.cat(
                [problem.tet.tets[:, [i, j]] for i in range(4) for j in range(i + 1, 4)], dim=0)
            tet_edges = tet_edges.sort(dim=1).values.unique(dim=0) + 4 * problem.num_bodies
            edges.append(tet_edges.transpose(0, 1).contiguous())
            for spec in problem.joints:
                if spec.mode == "vertex":
                    src = spec.body_a.reshape(-1, 1) * 4 + torch.arange(4, device=self.device).reshape(1, 4)
                    dst = 4 * problem.num_bodies + spec.vertex_b.repeat_interleave(4)
                    src = src.reshape(-1)
                    edges.append(torch.stack((torch.minimum(src, dst), torch.maximum(src, dst)), dim=0))
        edges = torch.unique(torch.cat(edges, dim=1), dim=1)
        loops = torch.arange(problem.num_nodes, device=self.device).expand(2, -1)
        adj = torch.cat((edges, edges.flip(0), loops), dim=1)
        graph = build_foundation_graph(
            adj,
            problem.num_nodes,
            multigrid=self.network.multigrid,
            coarse_levels=self.network.coarse_levels,
            coarsen_mode=self.network.coarsen_mode,
            target_coarsen_ratio=self.network.target_coarsen_ratio,
            vertex_stiffness=v_stiff,
            amg_ratio_threshold=self.network.amg_ratio_threshold,
        )

        cand = inert.clone()
        hist = self.network.initial_history(pos[None])
        avail_h = self._active_horizons(step)
        rng = self.sampler.rng
        horizon = avail_h[int(rng.integers(0, len(avail_h)))]
        budget = self.budgets[int(rng.integers(0, len(self.budgets)))]
        return ABDEpisode(
            problem=problem,
            inertia_diag=inertia_diag,
            graph=graph,
            positions=pos,
            velocity=vel,
            candidate=cand,
            inertial=inert,
            history=hist,
            frame=0,
            iteration=0,
            budget=budget,
            horizon=horizon,
        )

    def reset(self, slot: int, step: int):
        reg = self.slot_regimes[slot]
        self.episodes[slot] = self._make_episode(step, reg)
        self.resets += 1
        self.resets_by_regime[reg] = self.resets_by_regime.get(reg, 0) + 1


def _lr_at(step: int, total_steps: int, lr_max: float, lr_min: float, warmup: int = 500) -> float:
    if step < warmup:
        return lr_max * max(step, 1) / max(warmup, 1)
    frac = min(max((step - warmup) / max(total_steps - warmup, 1), 0.0), 1.0)
    return lr_min + 0.5 * (1.0 + math.cos(math.pi * frac)) * (lr_max - lr_min)


def _build_optimizers(network: LearnedOptimizer, lr: float, weight_decay: float = 1e-6, device=None):
    matrix = []
    other = []
    output_heads = [network.direction_head[-1], network.scale_head[-1]]
    if getattr(network, "latent_head", None) is not None:
        output_heads.append(network.latent_head)
    out_ids = {id(p) for h in output_heads for p in h.parameters()}
    for p in network.parameters():
        if p.ndim == 2 and id(p) not in out_ids:
            matrix.append(p)
        else:
            other.append(p)
    use_cuda = device is not None and device.type == "cuda"
    opt_adam = torch.optim.AdamW(other, lr=lr, weight_decay=weight_decay, fused=use_cuda)
    opt_muon = None
    if matrix and use_cuda:
        opt_muon = torch.optim.Muon(
            matrix, lr=lr, weight_decay=weight_decay, adjust_lr_fn="match_rms_adamw")
    elif matrix:
        opt_adam = torch.optim.AdamW(other + matrix, lr=lr, weight_decay=weight_decay, fused=False)
    return opt_adam, opt_muon


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=40000)
    parser.add_argument("--pool-size", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--unroll-steps", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr-min", type=float, default=1e-6)
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--coarse-depth", type=int, default=2)
    parser.add_argument("--coarse-levels", type=int, default=2)
    parser.add_argument("--hessian-features", type=str, default="none", choices=["none", "scalar", "diag3x3"])
    parser.add_argument("--step-anchor", type=str, default="none", choices=["none", "newton_scale", "newton_hybrid"])
    parser.add_argument("--coarsen-mode", type=str, default="fixed", choices=["fixed", "adaptive_ratio", "stiffness_amg"])
    parser.add_argument("--target-coarsen-ratio", type=float, default=10.0)
    parser.add_argument("--amg-ratio-threshold", type=float, default=10.0)
    parser.add_argument("--offset-min", type=float, default=-5.0)
    parser.add_argument("--offset-max", type=float, default=1.0)
    parser.add_argument("--coarse-skip", action="store_true")
    parser.add_argument("--grad-norm-mode", type=str, default="l2", choices=["l2", "asinh"])
    parser.add_argument("--grad-asinh-scale", type=float, default=1.0)
    parser.add_argument("--kappa-min", type=float, default=1.0e5)
    parser.add_argument("--kappa-max", type=float, default=1.0e7)
    parser.add_argument("--k-joint-min", type=float, default=1.0e5)
    parser.add_argument("--k-joint-max", type=float, default=1.0e7)
    parser.add_argument("--max-bodies", type=int, default=6)
    parser.add_argument("--mass-ratio-max", type=float, default=1000.0)
    parser.add_argument("--stiff-ratio-max", type=float, default=1000.0)
    parser.add_argument("--init-weights", type=str, default=None)
    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument("--save-every", type=int, default=10000)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--no-compile", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device) if args.device else torch.device(
        "cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    init_scale = 0.25 if args.step_anchor != "none" else 1e-4
    max_ls = 4.0 if args.step_anchor != "none" else 0.0

    net_cfg = NetworkConfig(
        width=args.width,
        depth=1,
        initial_scale=init_scale,
        multigrid=True,
        coarse_depth=args.coarse_depth,
        coarse_levels=args.coarse_levels,
        post_smooth=True,
        per_vertex_scale=True,
        local_features=True,
        latent_dim=16,
        max_log_scale=max_ls,
        hessian_features=args.hessian_features,
        step_anchor=args.step_anchor,
        coarsen_mode=args.coarsen_mode,
        target_coarsen_ratio=args.target_coarsen_ratio,
        amg_ratio_threshold=args.amg_ratio_threshold,
        offset_min=args.offset_min,
        offset_max=args.offset_max,
        coarse_skip=args.coarse_skip,
    )
    network = build_from_config(net_cfg, device, train=True)
    if args.init_weights is not None:
        ck = torch.load(args.init_weights, map_location="cpu", weights_only=True)
        network.load_state_dict(ck["network"], strict=False)

    opt_adam, opt_muon = _build_optimizers(network, args.lr, device=device)
    sampler = ABDCurriculumSampler(
        seed=args.seed,
        device=device,
        dt_choices=DT_CHOICES,
        bodies_range=(2, args.max_bodies),
        kappa_range=(args.kappa_min, args.kappa_max),
        k_joint_range=(args.k_joint_min, args.k_joint_max),
        mass_ratio_range=(1.0, args.mass_ratio_max),
        stiffness_ratio_range=(1.0, args.stiff_ratio_max),
    )
    pool = ABDEpisodePool(sampler, network, device, pool_size=args.pool_size)

    use_hess = args.hessian_features != "none"
    need_hess_step = use_hess

    def _step_impl(
        gradient, last_gradient, last_update, log_scale, latent,
        pinned, lengths, node_ids,
        neighbors, row_ptr, c_neighbors, c_row_ptr, f2c, r_members, r_row_ptr,
        hess6, inert_diag, grad_scale,
    ):
        coarse = MeshGraph(c_neighbors, c_row_ptr)
        graph = MultigridMeshGraph(neighbors, row_ptr, coarse, f2c, r_members, r_row_ptr)
        hist = History(last_gradient, last_update, log_scale, latent)
        feats, raw_g, p_newt, p_sc = packed_features_for(
            network,
            gradient=gradient,
            history=hist,
            pinned=pinned,
            lengths=lengths,
            node_ids=node_ids,
            graph=graph,
            local_features=True,
            hessian6=hess6 if use_hess else None,
            inertia_diag=inert_diag if use_hess else None,
            hessian_features=args.hessian_features,
            return_newton=True,
        )
        upd, next_ls, next_lat = forward_packed(
            network, feats, graph, log_scale, lengths, node_ids,
            previous_latent=latent, pinned=pinned, grad_scale=grad_scale,
            p_newton=p_newt, p_scale=p_sc,
        )
        return upd, next_ls, next_lat, raw_g

    compiled_step = _step_impl if args.no_compile else torch.compile(_step_impl, mode="default", dynamic=True)

    n_params = sum(p.numel() for p in network.parameters())
    start_meta = {
        "event": "start",
        "params": n_params,
        "network": asdict(net_cfg),
        "args": vars(args),
    }
    print(json.dumps(start_meta), flush=True)
    with (out_dir / "config.json").open("w") as f:
        json.dump(start_meta, f, indent=2)

    t0 = time.monotonic()
    gen = torch.Generator().manual_seed(args.seed + 1000)

    acc_rho: list[float] = []
    acc_mono_hits = 0
    acc_mono_tot = 0
    acc_zz: list[float] = []
    acc_ortho: list[float] = []
    acc_drift: list[float] = []
    acc_regime_rho: dict[str, list[float]] = {}

    for step in range(1, args.steps + 1):
        lr = _lr_at(step, args.steps, args.lr, args.lr_min)
        for g in opt_adam.param_groups:
            g["lr"] = lr
        if opt_muon is not None:
            for g in opt_muon.param_groups:
                g["lr"] = lr

        selected = torch.randperm(args.pool_size, generator=gen)[: args.batch_size].tolist()
        group = [pool.episodes[i] for i in selected]

        batch = PackedBatch([e.problem for e in group], dtype=torch.float32, device=device)
        v_sizes = batch.node_counts
        v_lens = batch.v_lens
        node_ids = batch.node_ids
        pinned = batch.pinned
        pin_mask = batch.pin_mask

        cand = torch.cat([e.candidate for e in group]).detach()
        inert = torch.cat([e.inertial for e in group]).detach()
        cur = torch.cat([e.positions for e in group]).detach()
        inert_diag = torch.cat([e.inertia_diag for e in group])

        graph = join_graphs([e.graph for e in group])
        last_grad = torch.cat([e.history.last_gradient[0] for e in group]).detach()
        last_upd = torch.cat([e.history.last_update[0] for e in group]).detach()
        log_scale = torch.cat([e.history.log_scale for e in group]).detach()
        latent = torch.cat([e.history.latent[0] for e in group]).detach()

        log_step = (step == 1 or step % args.log_every == 0 or step == args.steps)

        e_prev, grad, hess6 = batch.eval(
            cand, inert, cur, need_energy=log_step, need_grad=True, need_hess=(need_hess_step or log_step),
        )
        grad0 = grad.masked_fill(pin_mask, 0.0) if log_step else None

        k_steps = min(args.unroll_steps, min(max(1, e.budget - e.iteration) for e in group))
        weights = _unroll_weights(k_steps, "linear")
        weight_tensors = [cand.new_tensor(w) for w in weights]

        for p in network.parameters():
            p.grad = None

        episode_ok = torch.ones(len(group), dtype=torch.bool, device=device)
        total_loss = None
        prev_u_probe = None
        dummy_h = cand.new_empty((0, 6))
        dummy_i = cand.new_empty((0,))

        for k in range(k_steps):
            upd, next_ls, next_lat, raw_g = compiled_step(
                grad, last_grad, last_upd, log_scale, latent,
                pinned, v_lens, node_ids,
                graph.neighbors, graph.row_ptr,
                graph.coarse.neighbors, graph.coarse.row_ptr,
                graph.fine_to_coarse, graph.restrict_members, graph.restrict_row_ptr,
                hess6 if use_hess else dummy_h,
                inert_diag if use_hess else dummy_i,
                weight_tensors[k],
            )
            upd_free = upd.masked_fill(pin_mask, 0.0)
            proposal = cand + upd_free
            after, prop_grad, prop_hess = batch.eval(
                proposal.detach(), inert, cur, need_energy=True, need_grad=True,
                need_hess=(need_hess_step and (k + 1 < k_steps)),
            )

            if args.grad_norm_mode != "l2" or k_steps > 1:
                step_e = _TotalEnergyNormalized.apply(
                    proposal, after, prop_grad, node_ids, v_lens, tuple(v_sizes),
                    args.grad_norm_mode, args.grad_asinh_scale, None, None,
                )
            else:
                step_e = _TotalEnergy.apply(proposal, after, prop_grad, node_ids)

            p_fin = torch.segment_reduce(
                torch.isfinite(proposal).all(-1).float(), "min", lengths=v_lens, unsafe=True).bool()
            ls_exp = next_ls.detach().exp()
            ls_ok = (torch.isfinite(ls_exp) & (ls_exp >= torch.finfo(ls_exp.dtype).tiny)).all(dim=(1, 2))
            lat_ok = torch.segment_reduce(
                torch.isfinite(next_lat).all(-1).float(), "min", lengths=v_lens, unsafe=True).bool()
            episode_ok = episode_ok & torch.isfinite(after) & p_fin & ls_ok & lat_ok

            if log_step and e_prev is not None:
                acc_mono_hits += int((after < e_prev).sum())
                acc_mono_tot += len(group)
                e_prev = after.detach()
                if prev_u_probe is not None:
                    u_cur_p = upd_free.detach()
                    un = u_cur_p.norm(dim=-1)
                    pun = prev_u_probe.norm(dim=-1)
                    mz = (~pinned) & (un > 1e-12) & (pun > 1e-12)
                    if bool(mz.any()):
                        cz = ((u_cur_p[mz] * prev_u_probe[mz]).sum(-1) / (un[mz] * pun[mz])).clamp(-1.0, 1.0)
                        acc_zz.append(float(torch.median(cz)))
                prev_u_probe = upd_free.detach()

            w_loss = step_e.sum() * weights[k] if k_steps > 1 else step_e.sum()
            total_loss = w_loss if total_loss is None else (total_loss + w_loss)

            if k + 1 < k_steps:
                cand = proposal.detach()
                last_grad = raw_g.detach()
                last_upd = upd_free.detach()
                log_scale = next_ls
                latent = next_lat
                grad = prop_grad
                hess6 = prop_hess

        ok_flags = episode_ok.cpu().tolist()
        all_ok = all(ok_flags)
        finite_grad = False
        if all_ok and total_loss is not None:
            total_loss.backward()
            grads = [p.grad for p in network.parameters() if p.grad is not None]
            finite_grad = bool(torch.stack(torch._foreach_norm(grads, float("inf"))).isfinite().all()) if grads else True
            if finite_grad:
                torch._foreach_div_(grads, len(group))
                opt_adam.step()
                if opt_muon is not None:
                    opt_muon.step()

        metrics = batch.episode_metrics(proposal.detach()) if all_ok else None

        # Online 5-layer convergence probes on log steps
        if log_step and all_ok and grad0 is not None:
            grad_end = prop_grad.masked_fill(pin_mask, 0.0)
            off = 0
            for row, (ep, sz) in enumerate(zip(group, v_sizes)):
                sl = slice(off, off + sz)
                off += sz
                fr = ~ep.problem.pinned()
                if bool(fr.any()):
                    g0_r = float(grad0[sl][fr].square().mean().sqrt())
                    gk_r = float(grad_end[sl][fr].square().mean().sqrt())
                    if g0_r > 1e-12 and gk_r > 0.0:
                        rho_v = math.log10(g0_r / max(gk_r, 1e-20)) / k_steps
                        acc_rho.append(rho_v)
                        acc_regime_rho.setdefault(ep.problem.regime, []).append(rho_v)
                acc_ortho.append(float(metrics["ortho_err_rms"][row]))
                acc_drift.append(float(metrics["joint_drift_rms_mm"][row]))

        # Update episodes or reset bad ones
        if all_ok and finite_grad:
            pos_slices = proposal.detach().split(v_sizes)
            rg_slices = raw_g.detach().split(v_sizes)
            u_slices = upd_free.detach().split(v_sizes)
            lat_slices = next_lat.detach().split(v_sizes)
            ls_det = next_ls.detach()
            for row, slot in enumerate(selected):
                ep = pool.episodes[slot]
                ep.candidate = pos_slices[row]
                ep.history = History(
                    rg_slices[row][None], u_slices[row][None], ls_det[row:row + 1], lat_slices[row][None])
                ep.iteration += k_steps
                if ep.iteration >= ep.budget:
                    m = {k: float(v[row]) for k, v in metrics.items()}
                    max_disp = float((ep.candidate - ep.problem.initial_state().to(device)).abs().max())
                    bad = (not torch.isfinite(ep.candidate).all()) or (max_disp > 10.0)
                    bad = bad or (m["ortho_err_max"] > 0.5) or (m["det_min"] < 0.2)
                    if ep.problem.tet is not None and m["j_min"] < -0.5:
                        bad = True
                    if bad or (ep.frame + 1 >= ep.horizon):
                        pool.reset(slot, step)
                    else:
                        ep.velocity = (ep.candidate - ep.positions) / ep.problem.dt
                        ep.positions = ep.candidate.clone()
                        ep.frame += 1
                        ep.iteration = 0
                        ep.inertial = ep.positions + ep.problem.dt * ep.velocity
                        pins = ep.problem.pinned()
                        if bool(pins.any()):
                            ep.inertial[pins] = ep.positions[pins]
                        ep.candidate = ep.inertial.clone()
        else:
            for slot, ok in zip(selected, ok_flags):
                if (not ok) or (not finite_grad):
                    pool.reset(slot, step)

        if log_step:
            rec = {
                "step": step,
                "loss": float(after.mean()) if all_ok else None,
                "accepted": len(group) if (all_ok and finite_grad) else 0,
                "lr": lr,
                "resets": pool.resets,
                "rho_K": sum(acc_rho) / len(acc_rho) if acc_rho else None,
                "monotone_rate": acc_mono_hits / max(1, acc_mono_tot) if acc_mono_tot else None,
                "zigzag_cos_p50": sum(acc_zz) / len(acc_zz) if acc_zz else None,
                "ortho_err_rms": sum(acc_ortho) / len(acc_ortho) if acc_ortho else None,
                "joint_drift_rms_mm": sum(acc_drift) / len(acc_drift) if acc_drift else None,
                "rho_by_regime": {k: sum(v) / len(v) for k, v in acc_regime_rho.items() if v},
                "seconds": time.monotonic() - t0,
            }
            line = json.dumps(rec)
            print(line, flush=True)
            with (out_dir / "train.jsonl").open("a") as f:
                f.write(line + "\n")
            acc_rho.clear()
            acc_mono_hits = 0
            acc_mono_tot = 0
            acc_zz.clear()
            acc_ortho.clear()
            acc_drift.clear()
            acc_regime_rho.clear()

        if step % args.save_every == 0 or step == args.steps:
            payload = {
                "step": step,
                "network": {k: v.detach().cpu() for k, v in network.state_dict().items()},
                "config": {"network": asdict(net_cfg)},
            }
            save_checkpoint(out_dir / f"weights_{step:06d}.pt", payload)
            save_checkpoint(out_dir / "weights_latest.pt", payload)


if __name__ == "__main__":
    main()
