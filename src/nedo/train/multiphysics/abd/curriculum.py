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

from dataclasses import dataclass

import numpy as np
import torch

from nedo.energy.tet_hessian import (
    compute_tet_dm_and_volume,
)
from nedo.physics.abd import (
    ABDSystem,
    BallJoint,
    DistanceJoint,
    RevoluteJoint,
    abd_mass_matrix,
    box_corner_samples,
)
from nedo.scenes import _cuboid_tets

from .._sampling import log_uniform as _log_uniform_fn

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
    for (kind, _mode), items in groups.items():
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
        return _log_uniform_fn(rng, low, high)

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

