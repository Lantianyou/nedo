"""Procedural training-only same-graph multi-physics coupling curriculum.

The generator in this module is deliberately independent of
``nedo.eval.coupled_benchmarks``.  Training meshes use odd cloth/rod resolutions,
continuously warped geometry, and tet-cell layouts disjoint from the fixed OOD
crucibles.  No evaluation scene is sampled, mutated, or imported here.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from ..config import Material, PhysicsConfig
from ..energy.tet_hessian import HeterogeneousTetSystem
from ..model import Model, ModelBuilder
from ..physics.abd import ABDSystem, BallJoint, RevoluteJoint
from ..physics.coupled import BodyVertexCoupling, CoupledSystem, VertexSpringCoupling
from ..physics.rod import RodSystem
from ..scenes import _cuboid_tets

COUPLED_COMBINATIONS = ("abd+cloth", "abd+tet", "rod+cloth", "rod+abd", "4way")
COUPLED_DT_CHOICES = (1.0 / 120.0, 1.0 / 60.0, 1.0 / 30.0)

# Every OOD cloth sheet and rod chain uses even resolutions.  Keeping both training
# resolutions odd gives a simple, auditable topology barrier for three regimes and
# the cloth/rod parts of 4way scenes.  ABD+tet uses the additional exclusion below.
_TRAINING_GRID_RESOLUTIONS = (5, 7, 9, 11)
_OOD_TET_CELLS = {(8, 3, 3), (6, 3, 3), (6, 4, 4), (4, 3, 4)}


def _log_uniform(rng: np.random.Generator, low: float, high: float) -> float:
    return float(math.exp(rng.uniform(math.log(low), math.log(high))))


def _rotation(rng: np.random.Generator) -> np.ndarray:
    q = rng.normal(size=4)
    q /= max(float(np.linalg.norm(q)), 1e-12)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _tensor(array: np.ndarray, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return torch.as_tensor(np.ascontiguousarray(array), dtype=dtype, device=device)


def _perturb(
    rest: torch.Tensor,
    pinned: torch.Tensor,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    scale = max(float((rest.max(dim=0).values - rest.min(dim=0).values).max().item()), 1e-3)
    sigma = float(rng.uniform(0.0005, 0.004)) * scale
    initial = rest + _tensor(rng.normal(0.0, sigma, size=rest.shape), rest.device)
    velocity = _tensor(rng.normal(0.0, rng.uniform(0.0, 0.35), size=rest.shape), rest.device)
    initial[pinned] = rest[pinned]
    velocity[pinned] = 0.0
    return initial, velocity


@dataclass
class _ClothPart:
    model: Model
    ids: torch.Tensor


@dataclass
class _TetPart:
    rest: torch.Tensor
    tets: torch.Tensor
    mu: torch.Tensor
    lam: torch.Tensor
    density: torch.Tensor
    pinned: torch.Tensor
    ids: torch.Tensor


@dataclass
class _RodPart:
    rest: torch.Tensor
    edges: torch.Tensor
    hinges: torch.Tensor
    stretch: torch.Tensor
    bend: torch.Tensor
    mass: torch.Tensor
    pinned: torch.Tensor


@dataclass
class _ABDPart:
    centers: torch.Tensor
    lengths: torch.Tensor
    masses: torch.Tensor
    extents: torch.Tensor
    kappa: torch.Tensor
    rotations: torch.Tensor   # (B, 3, 3)
    rest: torch.Tensor        # (4*B, 3)
    joints: tuple[BallJoint | RevoluteJoint, ...]
    attach_body: int
    mode: str                 # "offcenter_hinge" | "two_link" | "free_drop" | "free_zerog"


class CoupledCurriculumSampler:
    """Generate reproducible, OOD-isolated coupled training systems.

    ``sample(i)`` cycles through all five combinations, making small pools and
    sharded workers deterministic.  Continuous geometry/material draws use a
    stream derived only from ``(seed, i)`` and are therefore order-independent.
    """

    def __init__(
        self,
        *,
        seed: int = 0,
        device: torch.device | str = "cpu",
        stiffness_span_range: tuple[float, float] = (1e2, 1e5),
        mass_ratio_range: tuple[float, float] = (1.0, 1e3),
        coupling_stiffness_range: tuple[float, float] = (1e2, 1e6),
        dt_choices: tuple[float, ...] = COUPLED_DT_CHOICES,
        ground_probability: float = 0.35,
    ) -> None:
        if not 0.0 < stiffness_span_range[0] <= stiffness_span_range[1]:
            raise ValueError("invalid stiffness_span_range")
        if not 1.0 <= mass_ratio_range[0] <= mass_ratio_range[1]:
            raise ValueError("invalid mass_ratio_range")
        if not 0.0 < coupling_stiffness_range[0] <= coupling_stiffness_range[1]:
            raise ValueError("invalid coupling_stiffness_range")
        if not dt_choices or any(dt <= 0.0 for dt in dt_choices):
            raise ValueError("dt_choices must be non-empty and positive")
        if not 0.0 <= ground_probability <= 1.0:
            raise ValueError("ground_probability must lie in [0, 1]")
        self.seed = int(seed)
        self.device = torch.device(device)
        self.stiffness_span_range = stiffness_span_range
        self.mass_ratio_range = mass_ratio_range
        self.coupling_stiffness_range = coupling_stiffness_range
        self.dt_choices = tuple(float(dt) for dt in dt_choices)
        self.ground_probability = float(ground_probability)
        self._counter = 0

    def _cloth(self, rng: np.random.Generator, device: torch.device, dt: float, *, gravity: float = 9.81) -> _ClothPart:
        nx = int(rng.choice(_TRAINING_GRID_RESOLUTIONS))
        ny = int(rng.choice(_TRAINING_GRID_RESOLUTIONS))
        width = float(rng.uniform(0.16, 0.58))
        height = float(rng.uniform(0.14, 0.52))
        u, v = np.meshgrid(np.linspace(0.0, width, nx), np.linspace(0.0, height, ny), indexing="ij")
        warp = rng.uniform(-0.035, 0.035) * np.sin(np.pi * u / width) * np.sin(2.0 * np.pi * v / height)
        skew = rng.uniform(-0.08, 0.08) * (u / width) * (v / height)
        local = np.stack((u + skew, -v, warp), axis=-1).reshape(-1, 3)
        origin = np.array([rng.uniform(-0.15, 0.15), rng.uniform(0.35, 0.85), rng.uniform(-0.12, 0.12)])
        rest = local @ _rotation(rng).T + origin
        ids_np = np.arange(nx * ny, dtype=np.int64).reshape(nx, ny)
        f1 = np.stack((ids_np[:-1, :-1], ids_np[1:, :-1], ids_np[1:, 1:]), axis=-1).reshape(-1, 3)
        f2 = np.stack((ids_np[:-1, :-1], ids_np[1:, 1:], ids_np[:-1, 1:]), axis=-1).reshape(-1, 3)
        faces_np = np.concatenate((f1, f2), axis=0)
        pinned = torch.zeros(nx * ny, dtype=torch.bool, device=device)
        ids = _tensor(ids_np, device, torch.int64)
        if rng.random() < 0.20:
            pinned[ids[0, 0]] = True
        if rng.random() < 0.20:
            pinned[ids[-1, -1]] = True
        tri_ke = _log_uniform(rng, 0.5, 40.0)
        material = Material(
            density=_log_uniform(rng, 0.03, 0.8),
            tri_ke=tri_ke,
            tri_ka=tri_ke * float(rng.uniform(1.2, 3.5)),
            edge_ke=_log_uniform(rng, 1e-5, 2e-2),
            friction=float(rng.uniform(0.05, 0.8)),
        )
        physics = PhysicsConfig(dt=dt, gravity=gravity, cloth_contact_stiffness=0.0, body_contact_stiffness=0.0)
        model = ModelBuilder(
            _tensor(rest, device), _tensor(faces_np, device, torch.int64), pinned=pinned,
        ).build(material, physics)
        return _ClothPart(model=model, ids=ids)

    def _tet(
        self,
        rng: np.random.Generator,
        device: torch.device,
        stiffness_span: float,
    ) -> _TetPart:
        while True:
            cells = (int(rng.integers(2, 6)), int(rng.integers(2, 4)), int(rng.integers(2, 4)))
            if cells not in _OOD_TET_CELLS:
                break
        spacing = rng.uniform(0.025, 0.065, size=3)
        rest_np, tets_np = _cuboid_tets(*cells, 1.0)
        rest_np = rest_np * spacing.reshape(1, 3)
        shear = np.eye(3) + rng.normal(0.0, 0.025, size=(3, 3))
        origin = np.array([rng.uniform(-0.12, 0.12), rng.uniform(0.30, 0.72), rng.uniform(-0.10, 0.10)])
        rest_np = rest_np @ shear.T @ _rotation(rng).T + origin
        ids_np = np.arange((cells[0] + 1) * (cells[1] + 1) * (cells[2] + 1), dtype=np.int64).reshape(
            tuple(n + 1 for n in cells),
        )
        rest = _tensor(rest_np, device)
        tets = _tensor(tets_np, device, torch.int64)
        pinned = torch.zeros(len(rest), dtype=torch.bool, device=device)
        if rng.random() < 0.30:
            pinned[_tensor(ids_np[0].reshape(-1), device, torch.int64)] = True
        young = _log_uniform(rng, 5e2, 5e4)
        nu = float(rng.uniform(0.25, 0.495))
        mu_base = young / (2.0 * (1.0 + nu))
        lam_base = young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)) + mu_base
        hetero_ratio = _log_uniform(rng, 1.0, min(stiffness_span, 1e3))
        exponents = rng.uniform(-0.5, 0.5, size=len(tets))
        scales = _tensor(hetero_ratio ** exponents, device)
        mu = (mu_base * scales).contiguous()
        lam = (lam_base * scales).contiguous()
        density = torch.full(
            (len(tets),), _log_uniform(rng, 50.0, 1200.0), dtype=torch.float32, device=device,
        )
        return _TetPart(
            rest=rest, tets=tets, mu=mu, lam=lam, density=density, pinned=pinned,
            ids=_tensor(ids_np, device, torch.int64),
        )

    def _rod(
        self,
        rng: np.random.Generator,
        device: torch.device,
        stiffness_span: float,
        mass_ratio: float,
        *,
        pin_start: bool,
    ) -> _RodPart:
        n = int(rng.choice(_TRAINING_GRID_RESOLUTIONS))
        t = np.linspace(0.0, 1.0, n)
        length = float(rng.uniform(0.20, 0.72))
        curve = rng.uniform(-0.08, 0.08) * np.sin(np.pi * t)
        local = np.stack((length * t, -length * rng.uniform(0.2, 1.0) * t, curve), axis=-1)
        origin = np.array([rng.uniform(-0.12, 0.12), rng.uniform(0.42, 0.95), rng.uniform(-0.10, 0.10)])
        rest_np = local @ _rotation(rng).T + origin
        idx = np.arange(n, dtype=np.int64)
        edges_np = np.stack((idx[:-1], idx[1:]), axis=1)
        hinges_np = np.stack((idx[:-2], idx[1:-1], idx[2:]), axis=1)
        rest = _tensor(rest_np, device)
        edges = _tensor(edges_np, device, torch.int64)
        hinges = _tensor(hinges_np, device, torch.int64)
        seg_len = (rest[edges[:, 1]] - rest[edges[:, 0]]).norm(dim=-1)
        linear_density = _log_uniform(rng, 0.01, 0.5) * math.sqrt(mass_ratio)
        mass = torch.zeros(n, dtype=torch.float32, device=device)
        lumped = 0.5 * linear_density * seg_len
        mass.index_add_(0, edges[:, 0], lumped)
        mass.index_add_(0, edges[:, 1], lumped)
        pinned = torch.zeros(n, dtype=torch.bool, device=device)
        pinned[0] = pin_start
        bend_base = _log_uniform(rng, 1e-2, 5.0)
        return _RodPart(
            rest=rest,
            edges=edges,
            hinges=hinges,
            stretch=torch.full((len(edges),), bend_base * stiffness_span, dtype=torch.float32, device=device),
            bend=torch.full((len(hinges),), bend_base, dtype=torch.float32, device=device),
            mass=mass,
            pinned=pinned,
        )

    def _abd(
        self,
        rng: np.random.Generator,
        device: torch.device,
        anchor: torch.Tensor,
        mass_ratio: float,
    ) -> _ABDPart:
        mode = str(rng.choice(
            ["offcenter_hinge", "two_link", "free_drop", "free_zerog"],
            p=[0.40, 0.30, 0.15, 0.15],
        ))
        n_bodies = 2 if mode == "two_link" else 1
        rot0 = _tensor(_rotation(rng), device)
        l0 = float(rng.uniform(0.06, 0.22))
        w0 = float(rng.uniform(0.03, 0.09))
        offset = _tensor(rng.normal(0.0, 0.02, size=3), device)
        c0 = anchor + offset
        axis_unit = torch.eye(3, dtype=torch.float32, device=device)

        if n_bodies == 1:
            lengths = torch.tensor([l0], dtype=torch.float32, device=device)
            extents = torch.tensor([[2.0 * l0, w0, w0]], dtype=torch.float32, device=device)
            masses = torch.tensor(
                [_log_uniform(rng, 0.2, 4.0) * math.sqrt(mass_ratio)], dtype=torch.float32, device=device,
            )
            kappa = torch.tensor([_log_uniform(rng, 1e5, 1e7)], dtype=torch.float32, device=device)
            centers = c0.reshape(1, 3)
            rotations = rot0.unsqueeze(0)
            axis_nodes = torch.cat((torch.zeros((1, 3), device=device), l0 * axis_unit), dim=0)
            rest = (c0 + axis_nodes @ rot0.T).contiguous()
            joints: list[BallJoint | RevoluteJoint] = []
            if mode == "offcenter_hinge":
                # Off-center hinge along body x-axis so gravity generates real 6-DOF rotational torque.
                lever = float(rng.uniform(0.5, 1.0)) * l0
                local_a = torch.tensor([[-lever, 0.0, 0.0]], dtype=torch.float32, device=device)
                world_b = (c0 + local_a @ rot0.T).contiguous()
                k_j = self._coupling_k(rng, 1, dev=device).clamp_min(1e4)
                if rng.random() < 0.5:
                    ax_loc = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32, device=device)
                    ax_w = (ax_loc @ rot0.T).contiguous()
                    joints.append(RevoluteJoint(
                        body_a=torch.tensor([0], dtype=torch.int64, device=device),
                        local_a=local_a,
                        axis_a=ax_loc,
                        stiffness=k_j,
                        stiffness_axis=k_j,
                        world_b=world_b,
                        world_axis_b=ax_w,
                        dtype=torch.float32,
                        device=device,
                    ))
                else:
                    joints.append(BallJoint(
                        body_a=torch.tensor([0], dtype=torch.int64, device=device),
                        local_a=local_a,
                        stiffness=k_j,
                        world_b=world_b,
                        dtype=torch.float32,
                        device=device,
                    ))
            return _ABDPart(
                centers=centers, lengths=lengths, masses=masses, extents=extents,
                kappa=kappa, rotations=rotations, rest=rest,
                joints=tuple(joints), attach_body=0, mode=mode,
            )

        # Two-link articulated chain: body 0 hinged to world, body 1 hinged to body 0's tip (payload on body 1).
        l1 = float(rng.uniform(0.06, 0.20))
        w1 = float(rng.uniform(0.03, 0.08))
        rot1 = rot0
        tip0_world = c0 + torch.tensor([l0, 0.0, 0.0], dtype=torch.float32, device=device) @ rot0.T
        c1 = tip0_world + torch.tensor([l1, 0.0, 0.0], dtype=torch.float32, device=device) @ rot1.T
        lengths = torch.tensor([l0, l1], dtype=torch.float32, device=device)
        extents = torch.tensor([[2.0 * l0, w0, w0], [2.0 * l1, w1, w1]], dtype=torch.float32, device=device)
        m_base = _log_uniform(rng, 0.2, 3.0) * math.sqrt(mass_ratio)
        masses = torch.tensor([m_base, m_base * float(rng.uniform(0.5, 2.0))], dtype=torch.float32, device=device)
        k_val = _log_uniform(rng, 2e5, 1e7)
        kappa = torch.tensor([k_val, k_val], dtype=torch.float32, device=device)
        centers = torch.stack((c0, c1), dim=0)
        rotations = torch.stack((rot0, rot1), dim=0)
        n0 = c0 + torch.cat((torch.zeros((1, 3), device=device), l0 * axis_unit), dim=0) @ rot0.T
        n1 = c1 + torch.cat((torch.zeros((1, 3), device=device), l1 * axis_unit), dim=0) @ rot1.T
        rest = torch.cat((n0, n1), dim=0).contiguous()
        k_j = self._coupling_k(rng, 1, dev=device).clamp_min(5e4)
        local_w = torch.tensor([[-l0, 0.0, 0.0]], dtype=torch.float32, device=device)
        world_pivot = (c0 + local_w @ rot0.T).contiguous()
        ax_loc = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32, device=device)
        ax_w = (ax_loc @ rot0.T).contiguous()
        j_world: BallJoint | RevoluteJoint
        if rng.random() < 0.6:
            j_world = RevoluteJoint(
                body_a=torch.tensor([0], dtype=torch.int64, device=device),
                local_a=local_w,
                axis_a=ax_loc,
                stiffness=k_j,
                stiffness_axis=k_j,
                world_b=world_pivot,
                world_axis_b=ax_w,
                dtype=torch.float32,
                device=device,
            )
        else:
            j_world = BallJoint(
                body_a=torch.tensor([0], dtype=torch.int64, device=device),
                local_a=local_w,
                stiffness=k_j,
                world_b=world_pivot,
                dtype=torch.float32,
                device=device,
            )
        j_link = BallJoint(
            body_a=torch.tensor([1], dtype=torch.int64, device=device),
            local_a=torch.tensor([[-l1, 0.0, 0.0]], dtype=torch.float32, device=device),
            stiffness=k_j,
            body_b=torch.tensor([0], dtype=torch.int64, device=device),
            local_b=torch.tensor([[l0, 0.0, 0.0]], dtype=torch.float32, device=device),
            dtype=torch.float32,
            device=device,
        )
        return _ABDPart(
            centers=centers, lengths=lengths, masses=masses, extents=extents,
            kappa=kappa, rotations=rotations, rest=rest,
            joints=(j_world, j_link), attach_body=1, mode=mode,
        )

    def _multi_strand_rod(
        self,
        rng: np.random.Generator,
        device: torch.device,
        targets: torch.Tensor,
        stiffness_span: float,
        mass_ratio: float,
    ) -> tuple[_RodPart, torch.Tensor]:
        """Odd-resolution multi-strand stiff rod suspension (OOD-isolated parachute/sling regime)."""
        n_per = int(rng.choice((5, 7, 9)))
        height = float(rng.uniform(0.22, 0.55))
        apex_spread = float(rng.uniform(0.04, 0.16))
        top_center = targets.mean(dim=0) + torch.tensor([0.0, height, 0.0], dtype=torch.float32, device=device)
        rest_parts, edge_parts, hinge_parts, pin_parts = [], [], [], []
        end_ids = []
        off = 0
        for idx_s in range(len(targets)):
            end_p = targets[idx_s]
            dir_xz = end_p - targets.mean(dim=0)
            start_p = top_center + apex_spread * dir_xz / dir_xz.norm().clamp_min(1e-3)
            t = torch.linspace(0.0, 1.0, n_per, device=device, dtype=torch.float32).unsqueeze(-1)
            pts = start_p + t * (end_p - start_p)
            idx = torch.arange(n_per, device=device, dtype=torch.long) + off
            rest_parts.append(pts)
            edge_parts.append(torch.stack((idx[:-1], idx[1:]), dim=1))
            hinge_parts.append(torch.stack((idx[:-2], idx[1:-1], idx[2:]), dim=1))
            pin = torch.zeros(n_per, dtype=torch.bool, device=device)
            pin[0] = True
            pin_parts.append(pin)
            end_ids.append(off + n_per - 1)
            off += n_per
        rest = torch.cat(rest_parts, dim=0)
        edges = torch.cat(edge_parts, dim=0)
        hinges = torch.cat(hinge_parts, dim=0)
        pinned = torch.cat(pin_parts, dim=0)
        seg_len = (rest[edges[:, 1]] - rest[edges[:, 0]]).norm(dim=-1)
        linear_density = _log_uniform(rng, 0.02, 0.4) * math.sqrt(mass_ratio)
        mass = torch.zeros(len(rest), dtype=torch.float32, device=device)
        lumped = 0.5 * linear_density * seg_len
        mass.index_add_(0, edges[:, 0], lumped)
        mass.index_add_(0, edges[:, 1], lumped)
        bend_base = _log_uniform(rng, 5e-2, 4.0)
        part = _RodPart(
            rest=rest,
            edges=edges,
            hinges=hinges,
            stretch=torch.full((len(edges),), bend_base * stiffness_span, dtype=torch.float32, device=device),
            bend=torch.full((len(hinges),), bend_base, dtype=torch.float32, device=device),
            mass=mass,
            pinned=pinned,
        )
        return part, torch.tensor(end_ids, dtype=torch.int64, device=device)

    def _coupling_k(self, rng: np.random.Generator, count: int, dev: torch.device) -> torch.Tensor:
        values = np.exp(rng.uniform(
            math.log(self.coupling_stiffness_range[0]),
            math.log(self.coupling_stiffness_range[1]),
            size=count,
        ))
        return _tensor(values, dev)

    def sample(
        self,
        index: int | None = None,
        *,
        combination: str | None = None,
        device: torch.device | str | None = None,
    ) -> CoupledSystem:
        """Build one training system; no OOD benchmark code or data is consulted."""
        if index is None:
            index = self._counter
            self._counter += 1
        index = int(index)
        if combination is None:
            combination = COUPLED_COMBINATIONS[index % len(COUPLED_COMBINATIONS)]
        if combination not in COUPLED_COMBINATIONS:
            raise ValueError(f"unknown coupled combination {combination!r}")
        rng = np.random.default_rng([self.seed, 17, index])
        dev = self.device if device is None else torch.device(device)
        dt = float(rng.choice(self.dt_choices))
        span = _log_uniform(rng, *self.stiffness_span_range)
        mass_ratio = _log_uniform(rng, *self.mass_ratio_range)

        cloth = self._cloth(rng, dev, dt) if combination in ("abd+cloth", "rod+cloth", "4way") else None
        tet = self._tet(rng, dev, span) if combination in ("abd+tet", "4way") else None
        multi_rod_ends: torch.Tensor | None = None
        multi_rod_cloth_ids: torch.Tensor | None = None
        if combination == "rod+cloth" and rng.random() < 0.45:
            assert cloth is not None
            cloth.model.pinned.zero_()
            corners = torch.stack((
                cloth.ids[0, 0], cloth.ids[-1, 0], cloth.ids[0, -1], cloth.ids[-1, -1],
            ))
            n_strands = int(rng.choice((2, 3, 4)))
            multi_rod_cloth_ids = corners[:n_strands]
            rod, multi_rod_ends = self._multi_strand_rod(
                rng, dev, cloth.model.rest[multi_rod_cloth_ids], span, mass_ratio,
            )
        else:
            rod = self._rod(
                rng, dev, span, mass_ratio,
                pin_start=(combination in ("rod+cloth", "rod+abd") or bool(rng.random() < 0.2)),
            ) if combination in ("rod+cloth", "rod+abd", "4way") else None

        abd_anchor: torch.Tensor
        if combination == "abd+cloth":
            assert cloth is not None
            abd_anchor = cloth.model.rest[cloth.ids[:, 0]].mean(dim=0)
        elif combination == "abd+tet":
            assert tet is not None
            abd_anchor = tet.rest[tet.ids[-1].reshape(-1)].mean(dim=0)
        else:
            assert rod is not None
            abd_anchor = rod.rest[0 if combination == "4way" else -1]
        abd = self._abd(rng, dev, abd_anchor, mass_ratio) if combination != "rod+cloth" else None

        is_zerog = (abd is not None and abd.mode == "free_zerog")
        gravity = 0.0 if is_zerog else 9.81
        if is_zerog:
            # Ensure free-floating composite has zero world pins so linear & angular momentum are conserved.
            if cloth is not None:
                cloth.model.pinned.zero_()
                cloth.model.config = PhysicsConfig(
                    dt=dt, gravity=0.0, cloth_contact_stiffness=0.0, body_contact_stiffness=0.0,
                )
            if tet is not None:
                tet.pinned.zero_()
            if rod is not None:
                rod.pinned.zero_()

        rest_parts = [abd.rest] if abd is not None else []
        rest_parts += [part.rest for part in (tet, rod) if part is not None]
        if cloth is not None:
            rest_parts.append(cloth.model.rest)
        force_ground = (abd is not None and abd.mode == "free_drop")
        has_ground = False if is_zerog else (True if force_ground else bool(rng.random() < self.ground_probability))
        clearance = float(rng.uniform(0.015, 0.065)) if force_ground else float(rng.uniform(0.03, 0.18))
        ground_y = min(float(part[:, 1].min().item()) for part in rest_parts) - clearance
        ground_k = _log_uniform(rng, 5e3, 2e5) if force_ground else (_log_uniform(rng, 1e3, 1e5) if has_ground else 0.0)

        abd_system = None
        if abd is not None:
            abd_system = ABDSystem(
                lengths=abd.lengths,
                masses=abd.masses,
                extents=abd.extents,
                kappa=abd.kappa,
                dt=dt,
                gravity=gravity,
                joints=abd.joints,
                ground_y=ground_y,
                ground_k=ground_k,
                ground_radius=0.001,
                dtype=torch.float32,
                device=dev,
            )
        tet_system = None
        if tet is not None:
            tet_system = HeterogeneousTetSystem(
                rest=tet.rest,
                tets=tet.tets,
                tet_mu=tet.mu,
                tet_lam=tet.lam,
                tet_density=tet.density,
                pinned=tet.pinned,
                dt=dt,
                gravity=gravity,
                has_ground=has_ground,
                ground_y=ground_y,
                ground_k=ground_k,
            )
        rod_system = None
        if rod is not None:
            rod_system = RodSystem(
                rest=rod.rest,
                edges=rod.edges,
                hinges=rod.hinges,
                stretch_stiffness=rod.stretch,
                bend_stiffness=rod.bend,
                mass=rod.mass,
                pinned=rod.pinned,
                dt=dt,
                gravity=gravity,
                has_ground=has_ground,
                ground_y=ground_y,
                ground_radius=0.001,
                ground_k=ground_k,
            )

        n_abd = 0 if abd is None else len(abd.rest)
        n_tet = 0 if tet is None else len(tet.rest)
        n_cloth = 0 if cloth is None else len(cloth.model.rest)
        tet_off = n_abd
        cloth_off = n_abd + n_tet
        rod_off = cloth_off + n_cloth
        body_couplings: list[BodyVertexCoupling] = []
        spring_couplings: list[VertexSpringCoupling] = []

        if abd is not None:
            if combination == "abd+cloth":
                assert cloth is not None
                targets = cloth.model.rest[cloth.ids[:, 0]]
                vertex_idx = cloth_off + cloth.ids[:, 0].reshape(-1)
            elif combination == "abd+tet":
                assert tet is not None
                target_ids = tet.ids[-1].reshape(-1)
                if len(target_ids) > 12:
                    target_ids = target_ids[torch.linspace(0, len(target_ids) - 1, 12, device=dev).long()]
                targets = tet.rest[target_ids]
                vertex_idx = tet_off + target_ids
            else:
                assert rod is not None
                rod_id = torch.tensor([0 if combination == "4way" else len(rod.rest) - 1], device=dev)
                targets = rod.rest[rod_id]
                vertex_idx = rod_off + rod_id
            b_idx = abd.attach_body
            local_a = (targets - abd.centers[b_idx : b_idx + 1]) @ abd.rotations[b_idx]
            body_couplings.append(BodyVertexCoupling(
                body_idx=torch.full((len(targets),), b_idx, dtype=torch.int64, device=dev),
                local_a=local_a,
                vertex_idx=vertex_idx,
                stiffness=self._coupling_k(rng, len(targets), dev),
            ))

        if combination == "rod+cloth":
            assert cloth is not None and rod is not None
            if multi_rod_ends is not None and multi_rod_cloth_ids is not None:
                rest_length = (cloth.model.rest[multi_rod_cloth_ids] - rod.rest[multi_rod_ends]).norm(dim=-1).clamp_min(1e-4)
                spring_couplings.append(VertexSpringCoupling(
                    vertex_a=cloth_off + multi_rod_cloth_ids,
                    vertex_b=rod_off + multi_rod_ends,
                    stiffness=self._coupling_k(rng, len(multi_rod_ends), dev).clamp_min(1e4),
                    rest_length=rest_length,
                ))
            else:
                count = min(len(cloth.ids), len(rod.rest))
                cloth_ids = cloth.ids[:, 0]
                c_sel = cloth_ids[torch.linspace(0, len(cloth_ids) - 1, count, device=dev).long()]
                r_sel = torch.linspace(0, len(rod.rest) - 1, count, device=dev).long()
                rest_length = (cloth.model.rest[c_sel] - rod.rest[r_sel]).norm(dim=-1).clamp_min(1e-4)
                spring_couplings.append(VertexSpringCoupling(
                    vertex_a=cloth_off + c_sel,
                    vertex_b=rod_off + r_sel,
                    stiffness=self._coupling_k(rng, count, dev),
                    rest_length=rest_length,
                ))
        elif combination == "4way":
            assert cloth is not None and tet is not None and rod is not None
            tet_top = tet.ids[:, -1, :].reshape(-1)
            distances = (tet.rest[tet_top] - rod.rest[-1]).norm(dim=-1)
            nearest = tet_top[torch.argsort(distances)[:min(6, len(tet_top))]]
            rod_ids = torch.full((len(nearest),), len(rod.rest) - 1, dtype=torch.int64, device=dev)
            spring_couplings.append(VertexSpringCoupling(
                vertex_a=rod_off + rod_ids,
                vertex_b=tet_off + nearest,
                stiffness=self._coupling_k(rng, len(nearest), dev),
                rest_length=(rod.rest[rod_ids] - tet.rest[nearest]).norm(dim=-1).clamp_min(1e-4),
            ))
            cloth_top = cloth.ids[:, 0].reshape(-1)
            tet_bottom = tet.ids[:, 0, :].reshape(-1)
            dmat = (cloth.model.rest[cloth_top, None] - tet.rest[None, tet_bottom]).norm(dim=-1)
            matched = tet_bottom[dmat.argmin(dim=1)]
            spring_couplings.append(VertexSpringCoupling(
                vertex_a=tet_off + matched,
                vertex_b=cloth_off + cloth_top,
                stiffness=self._coupling_k(rng, len(cloth_top), dev),
                rest_length=(tet.rest[matched] - cloth.model.rest[cloth_top]).norm(dim=-1).clamp_min(1e-4),
            ))

        abd_x0 = abd_v0 = None
        tet_x0 = tet_v0 = None
        cloth_x0 = cloth_v0 = None
        rod_x0 = rod_v0 = None
        if is_zerog:
            # Coherent rigid-body linear + angular velocity across all subdomains for zero-g conservation training.
            lin_v = _tensor(rng.uniform(-0.8, 0.8, size=3), dev)
            omega = _tensor(rng.uniform(-2.5, 2.5, size=3), dev)
            com_ref = torch.cat(rest_parts, dim=0).mean(dim=0, keepdim=True)
            if abd is not None:
                abd_x0 = abd.rest.clone()
                abd_v0 = lin_v.unsqueeze(0) + torch.linalg.cross(
                    omega.unsqueeze(0).expand_as(abd_x0), abd_x0 - com_ref, dim=-1,
                )
            if tet is not None:
                tet_x0 = tet.rest.clone()
                tet_v0 = lin_v.unsqueeze(0) + torch.linalg.cross(
                    omega.unsqueeze(0).expand_as(tet_x0), tet_x0 - com_ref, dim=-1,
                )
            if cloth is not None:
                cloth_x0 = cloth.model.rest.clone()
                cloth_v0 = lin_v.unsqueeze(0) + torch.linalg.cross(
                    omega.unsqueeze(0).expand_as(cloth_x0), cloth_x0 - com_ref, dim=-1,
                )
            if rod is not None:
                rod_x0 = rod.rest.clone()
                rod_v0 = lin_v.unsqueeze(0) + torch.linalg.cross(
                    omega.unsqueeze(0).expand_as(rod_x0), rod_x0 - com_ref, dim=-1,
                )
        else:
            if abd is not None:
                abd_x0, abd_v0 = _perturb(abd.rest, torch.zeros(len(abd.rest), dtype=torch.bool, device=dev), rng)
            if tet is not None:
                tet_x0, tet_v0 = _perturb(tet.rest, tet.pinned, rng)
            if cloth is not None:
                cloth_x0, cloth_v0 = _perturb(cloth.model.rest, cloth.model.pinned, rng)
            if rod is not None:
                rod_x0, rod_v0 = _perturb(rod.rest, rod.pinned, rng)

        system = CoupledSystem(
            name=f"train_coupled_{combination.replace('+', '_')}_{index:08d}",
            dt=dt,
            device=dev,
            abd=abd_system,
            abd_x0=abd_x0,
            abd_v0=abd_v0,
            tet=tet_system,
            tet_x0=tet_x0,
            tet_v0=tet_v0,
            cloth_model=None if cloth is None else cloth.model,
            cloth_x0=cloth_x0,
            cloth_v0=cloth_v0,
            cloth_ground_y=ground_y if has_ground else None,
            cloth_ground_k=ground_k,
            rod=rod_system,
            rod_x0=rod_x0,
            rod_v0=rod_v0,
            body_vertex_couplings=body_couplings,
            vertex_spring_couplings=spring_couplings,
            stiffness_span=span,
            mass_ratio=mass_ratio,
            combination=combination,
        )
        if not all(bool(torch.isfinite(t).all()) for t in (
            system.initial_positions, system.initial_velocity, system.inertia_diag,
        )):
            raise RuntimeError("coupled curriculum generated a non-finite initial state")
        if not bool((system.inertia_diag > 0.0).all()):
            raise RuntimeError("coupled curriculum generated non-positive inertia")
        return system


__all__ = ["COUPLED_COMBINATIONS", "COUPLED_DT_CHOICES", "CoupledCurriculumSampler"]
