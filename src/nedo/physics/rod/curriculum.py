"""Procedural 1D discrete rod/cable/net samples and curriculum sampler."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from torch import Tensor

from .system import DT_CHOICES, hinge_rest_geometry


@dataclass
class ProceduralRodSample:
    """A complete procedurally generated rod/cable incremental-potential problem."""

    name: str
    regime: str
    rest: Tensor
    initial_positions: Tensor
    initial_velocity: Tensor
    edges: Tensor
    hinges: Tensor
    rest_lengths: Tensor
    hinge_rest_lengths: Tensor
    rest_curvature: Tensor
    stretch_stiffness: Tensor
    bend_stiffness: Tensor
    vertex_mass: Tensor
    pinned: Tensor
    pin_targets: Tensor | None
    dt: float
    gravity: float
    has_ground: bool
    ground_y: float
    ground_radius: float
    ground_k: float
    stiffness_ratio: float

    @property
    def mass(self) -> Tensor:
        """Alias matching the functional vertex-energy API."""
        return self.vertex_mass


RodRegime = Literal["hanging_cable", "catenary_chain", "braid", "net"]


class RodCurriculumSampler:
    """Procedural cables, catenaries, helical braids, and grid nets.

    Every sample has a stretch/bend stiffness ratio sampled logarithmically in
    the difficult 1e3..1e5 range and a timestep drawn from
    ``{1/300, 1/120, 1/60, 1/30}`` by default.
    """

    def __init__(
        self,
        *,
        stiffness_ratio_range: tuple[float, float] = (1.0e3, 1.0e5),
        bend_stiffness_range: tuple[float, float] = (1.0e-2, 1.0e1),
        dt_choices: tuple[float, ...] = DT_CHOICES,
        seed: int = 42,
    ) -> None:
        if stiffness_ratio_range[0] <= 0.0 or stiffness_ratio_range[1] < stiffness_ratio_range[0]:
            raise ValueError("invalid stiffness_ratio_range")
        self.stiffness_ratio_range = stiffness_ratio_range
        self.bend_stiffness_range = bend_stiffness_range
        self.dt_choices = tuple(float(dt) for dt in dt_choices)
        self.regimes: tuple[RodRegime, ...] = ("hanging_cable", "catenary_chain", "braid", "net")
        self.rng = np.random.default_rng(seed)

    def _log_uniform(self, bounds: tuple[float, float]) -> float:
        lo, hi = bounds
        if hi == lo:
            return float(lo)
        return float(math.exp(self.rng.uniform(math.log(lo), math.log(hi))))

    @staticmethod
    def _chain_topology(count: int, offset: int = 0) -> tuple[np.ndarray, np.ndarray]:
        vertices = np.arange(count, dtype=np.int64) + offset
        edges = np.stack((vertices[:-1], vertices[1:]), axis=1)
        hinges = np.stack((vertices[:-2], vertices[1:-1], vertices[2:]), axis=1)
        return edges, hinges

    def _geometry(self, regime: RodRegime) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rng = self.rng
        if regime == "hanging_cable":
            n = int(rng.integers(24, 49))
            t = np.linspace(0.0, 1.0, n)
            rest = np.zeros((n, 3), dtype=np.float64)
            rest[:, 1] = -float(rng.uniform(0.8, 1.5)) * t
            edges, hinges = self._chain_topology(n)
            pinned = np.zeros(n, dtype=bool)
            pinned[0] = True
        elif regime == "catenary_chain":
            n = int(rng.integers(28, 57))
            span = float(rng.uniform(0.8, 1.6))
            a = span * float(rng.uniform(0.35, 0.9))
            xx = np.linspace(-0.5 * span, 0.5 * span, n)
            rest = np.zeros((n, 3), dtype=np.float64)
            rest[:, 0] = xx
            rest[:, 1] = a * (np.cosh(xx / a) - np.cosh(0.5 * span / a))
            edges, hinges = self._chain_topology(n)
            pinned = np.zeros(n, dtype=bool)
            pinned[[0, -1]] = True
        elif regime == "braid":
            n = int(rng.integers(24, 41))
            strands = int(rng.integers(3, 5))
            length = float(rng.uniform(0.8, 1.4))
            radius = float(rng.uniform(0.035, 0.075))
            turns = float(rng.uniform(1.0, 2.5))
            t = np.linspace(0.0, 1.0, n)
            strands_xyz = []
            edge_parts = []
            hinge_parts = []
            pinned_parts = []
            for strand in range(strands):
                angle = 2.0 * math.pi * turns * t + 2.0 * math.pi * strand / strands
                points = np.stack(
                    (radius * np.cos(angle), -length * t, radius * np.sin(angle)), axis=1
                )
                strands_xyz.append(points)
                edges, hinges = self._chain_topology(n, offset=strand * n)
                edge_parts.append(edges)
                hinge_parts.append(hinges)
                pinned = np.zeros(n, dtype=bool)
                pinned[0] = True
                pinned_parts.append(pinned)
            # Sparse rungs couple the helices without destroying chain hinges.
            rung_levels = np.arange(3, n, 4, dtype=np.int64)
            rungs = []
            for strand in range(strands):
                following = (strand + 1) % strands
                rungs.append(np.stack((strand * n + rung_levels, following * n + rung_levels), axis=1))
            rest = np.concatenate(strands_xyz, axis=0)
            edges = np.concatenate(edge_parts + rungs, axis=0)
            hinges = np.concatenate(hinge_parts, axis=0)
            pinned = np.concatenate(pinned_parts)
        elif regime == "net":
            nx, ny = int(rng.integers(8, 14)), int(rng.integers(10, 18))
            xx = np.linspace(-0.45, 0.45, nx)
            yy = -np.linspace(0.0, 1.0, ny)
            grid = np.stack(np.meshgrid(xx, yy), axis=-1).reshape(-1, 2)
            rest = np.column_stack((grid, np.zeros(len(grid))))
            ids = np.arange(nx * ny, dtype=np.int64).reshape(ny, nx)
            horizontal = np.stack((ids[:, :-1].ravel(), ids[:, 1:].ravel()), axis=1)
            vertical = np.stack((ids[:-1, :].ravel(), ids[1:, :].ravel()), axis=1)
            edges = np.concatenate((horizontal, vertical), axis=0)
            horizontal_hinges = np.stack(
                (ids[:, :-2].ravel(), ids[:, 1:-1].ravel(), ids[:, 2:].ravel()), axis=1
            )
            vertical_hinges = np.stack(
                (ids[:-2, :].ravel(), ids[1:-1, :].ravel(), ids[2:, :].ravel()), axis=1
            )
            hinges = np.concatenate((horizontal_hinges, vertical_hinges), axis=0)
            pinned = np.zeros(nx * ny, dtype=bool)
            pinned[ids[0]] = True
        else:  # pragma: no cover - guarded by sample's normalization
            raise ValueError(f"unknown rod regime: {regime}")
        return rest, edges, hinges, pinned

    def sample(
        self,
        device: torch.device | str | None = None,
        *,
        regime: RodRegime | Literal["hanging", "catenary", "multi_strand_braid", "grid_net"] | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> ProceduralRodSample:
        """Generate one finite, fully connected rod problem on ``device``."""
        if regime is None:
            regime = str(self.rng.choice(self.regimes))
        aliases = {
            "hanging": "hanging_cable",
            "catenary": "catenary_chain",
            "multi_strand_braid": "braid",
            "grid_net": "net",
        }
        regime = aliases.get(regime, regime)
        if regime not in self.regimes:
            raise ValueError(f"regime must be one of {self.regimes}, got {regime!r}")

        rest_np, edges_np, hinges_np, pinned_np = self._geometry(regime)
        rng = self.rng
        initial_np = rest_np.copy()
        scale = max(float(np.ptp(rest_np, axis=0).max()), 1.0e-3)
        initial_np += rng.normal(0.0, 0.003 * scale, size=rest_np.shape)
        initial_np[pinned_np] = rest_np[pinned_np]
        velocity_np = rng.normal(0.0, 0.05, size=rest_np.shape)
        velocity_np[pinned_np] = 0.0

        device = torch.device("cpu") if device is None else torch.device(device)
        rest = torch.as_tensor(np.ascontiguousarray(rest_np), dtype=dtype, device=device)
        initial = torch.as_tensor(np.ascontiguousarray(initial_np), dtype=dtype, device=device)
        velocity = torch.as_tensor(np.ascontiguousarray(velocity_np), dtype=dtype, device=device)
        edges = torch.as_tensor(np.ascontiguousarray(edges_np), dtype=torch.int64, device=device)
        hinges = torch.as_tensor(np.ascontiguousarray(hinges_np), dtype=torch.int64, device=device)
        pinned = torch.as_tensor(np.ascontiguousarray(pinned_np), dtype=torch.bool, device=device)

        i, j = edges.unbind(dim=1)
        rest_lengths = torch.linalg.vector_norm(rest[j] - rest[i], dim=-1)
        hinge_lengths, rest_curvature = hinge_rest_geometry(rest, hinges)
        ratio = self._log_uniform(self.stiffness_ratio_range)
        base_bend = self._log_uniform(self.bend_stiffness_range)
        bend_stiffness = torch.full((len(hinges),), base_bend, dtype=dtype, device=device)
        stretch_stiffness = torch.full((len(edges),), base_bend * ratio, dtype=dtype, device=device)

        density = float(rng.uniform(0.05, 0.5))
        vertex_mass = rest.new_zeros(len(rest))
        lumped = 0.5 * density * rest_lengths
        vertex_mass.index_add_(0, i, lumped)
        vertex_mass.index_add_(0, j, lumped)

        has_ground = bool(rng.random() < 0.30)
        ground_y = float(rest[:, 1].min() - rng.uniform(0.02, 0.15)) if has_ground else 0.0
        ground_radius = 0.001
        ground_k = self._log_uniform((1.0e3, 1.0e5)) if has_ground else 0.0
        dt = float(rng.choice(self.dt_choices))

        sample = ProceduralRodSample(
            name=regime,
            regime=regime,
            rest=rest,
            initial_positions=initial,
            initial_velocity=velocity,
            edges=edges,
            hinges=hinges,
            rest_lengths=rest_lengths,
            hinge_rest_lengths=hinge_lengths,
            rest_curvature=rest_curvature,
            stretch_stiffness=stretch_stiffness,
            bend_stiffness=bend_stiffness,
            vertex_mass=vertex_mass,
            pinned=pinned,
            pin_targets=rest[pinned].clone(),
            dt=dt,
            gravity=9.81,
            has_ground=has_ground,
            ground_y=ground_y,
            ground_radius=ground_radius,
            ground_k=ground_k,
            stiffness_ratio=ratio,
        )
        # Fail at generation time rather than much later in a training worker.
        floating = (
            sample.rest,
            sample.initial_positions,
            sample.initial_velocity,
            sample.rest_lengths,
            sample.hinge_rest_lengths,
            sample.rest_curvature,
            sample.stretch_stiffness,
            sample.bend_stiffness,
            sample.vertex_mass,
        )
        if not all(bool(torch.isfinite(tensor).all()) for tensor in floating):
            raise RuntimeError("procedural rod generation produced non-finite values")
        if bool((sample.rest_lengths <= 0.0).any()) or bool((sample.vertex_mass <= 0.0).any()):
            raise RuntimeError("procedural rod generation produced degenerate geometry")
        return sample

