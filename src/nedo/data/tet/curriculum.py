"""Procedural tetrahedral samples, curriculum sampler, and benchmark suite builders."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from ...config import PhysicsConfig, TetMaterial
from ...model import Model, TetModelBuilder
from .geometry import (
    _GEOMETRY_FUNCTIONS,
    DEFAULT_DT_CHOICES,
    GEOMETRY_KINDS,
    LOADING_REGIMES,
    MATERIAL_PATTERNS,
    _as_rng,
    _resolve_seed,
    tet_volumes,
)
from .materials import apply_loading_regime, material_field

# ---------------------------------------------------------------------------------------------
# Samples
# ---------------------------------------------------------------------------------------------

@dataclass
class ProceduralTetSample:
    """A complete tetrahedral problem instance: mesh, initial state, pins, per-tet material, and time step.

    ``pin_targets`` is ``None`` when nothing is pinned.  ``poisson_ratio`` is the base Poisson ratio
    (per-tet values stay in ``[0.15, poisson_ratio]`` when it varies in space); ``stiffness_ratio``
    and ``mass_ratio`` are the exact max/min of Young's modulus and density over the tets.
    ``steps``, ``geometry``, and ``material_pattern`` are optional provenance used by the benchmarks.
    """

    name: str
    rest: torch.Tensor
    initial_positions: torch.Tensor
    initial_velocity: torch.Tensor
    tets: torch.Tensor
    pin_mask: torch.Tensor
    pin_targets: torch.Tensor | None
    tet_density: torch.Tensor
    tet_mu: torch.Tensor
    tet_lam: torch.Tensor
    poisson_ratio: float
    stiffness_ratio: float
    mass_ratio: float
    dt: float
    has_ground: bool
    ground_y: float
    gravity: float
    regime: str
    steps: int = 240
    geometry: str = ""
    material_pattern: str = ""

    def __post_init__(self):
        count = len(self.rest)
        tensors = (self.rest, self.initial_positions, self.initial_velocity)
        if any(tuple(tensor.shape) != (count, 3) for tensor in tensors):
            raise ValueError("rest, initial_positions, and initial_velocity must have shape (V, 3)")
        if self.tets.ndim != 2 or self.tets.shape[1] != 4 or self.tets.dtype != torch.int64:
            raise ValueError("tets must be (T, 4) int64")
        if tuple(self.pin_mask.shape) != (count,) or self.pin_mask.dtype != torch.bool:
            raise ValueError("pin_mask must be (V,) bool")
        pinned = int(self.pin_mask.sum())
        if (self.pin_targets is None) != (pinned == 0) or (
            self.pin_targets is not None and tuple(self.pin_targets.shape) != (pinned, 3)
        ):
            raise ValueError("pin_targets must be (P, 3) with P == pin_mask.sum(), or None when nothing is pinned")
        tets = len(self.tets)
        if any(tuple(tensor.shape) != (tets,) for tensor in (self.tet_density, self.tet_mu, self.tet_lam)):
            raise ValueError("per-tet fields must have shape (T,)")
        if self.dt <= 0.0:
            raise ValueError("dt must be positive")

    @property
    def num_verts(self) -> int:
        return len(self.rest)

    @property
    def num_tets(self) -> int:
        return len(self.tets)

    @property
    def pinned(self) -> torch.Tensor:
        return self.pin_mask

    @property
    def num_pins(self) -> int:
        return int(self.pin_mask.sum())

    def volumes(self) -> torch.Tensor:
        """Strictly positive rest volumes ``(T,)`` in float64 (same formula as TetModelBuilder)."""
        rest = self.rest.detach().double().cpu().numpy()
        tets = self.tets.detach().cpu().numpy()
        return torch.from_numpy(tet_volumes(rest, tets)).to(self.rest.device)

    def lame(self, shift: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-tet Lame parameters in the ``TetMaterial.lame`` convention.

        ``tet_mu`` and ``tet_lam`` are the textbook ``mu`` and ``lam``; ``shift=True`` returns
        ``lam + mu`` instead, the second parameter the stable Neo-Hookean energy uses by default.
        """
        second = self.tet_lam + self.tet_mu if shift else self.tet_lam
        return self.tet_mu, second

    def scalar_material(self) -> TetMaterial:
        """Scalar material whose shear modulus is the softest tet's (see ``to_model_builder``)."""
        young = float(self.tet_mu.min().double()) * 2.0 * (1.0 + self.poisson_ratio)
        return TetMaterial(density=float(self.tet_density.min()), young_modulus=young,
                           poisson_ratio=self.poisson_ratio)

    def to_model_builder(self, material: TetMaterial | None = None) -> TetModelBuilder:
        """Builder whose energy reproduces ``tet_mu`` and ``tet_lam`` exactly for uniform nu.

        The scalar material uses the softest tet's Young's modulus, and ``tet_stiffness_scale`` is
        ``tet_mu / material.mu`` so every tet's shear modulus matches; the second parameter follows
        ``material.lame`` (``lam + mu`` by default), i.e. ``tet_lam + tet_mu``.  With a spatially
        varying Poisson ratio the bulk modulus follows the base ratio instead of the per-tet one.
        """
        if material is None:
            material = self.scalar_material()
        mu, _lam = material.lame
        scale = (self.tet_mu / mu).to(device=self.rest.device, dtype=self.rest.dtype).contiguous()
        return TetModelBuilder(self.rest, self.tets, pinned=self.pin_mask, tet_density=self.tet_density,
                               tet_stiffness_scale=scale)

    def model(self, material: TetMaterial | None = None, config: PhysicsConfig | None = None) -> Model:
        """Build the ``Model`` (geometry, masses, collision filters) with the matching material."""
        material = material or self.scalar_material()
        if config is None:
            config = PhysicsConfig(dt=self.dt, gravity=self.gravity)
        return self.to_model_builder(material).build(material, config)

    def pins_at(self, time: float, ramp_time: float = 0.0) -> torch.Tensor | None:
        """Pin targets at ``time``, ramped linearly from the rest positions over ``ramp_time``."""
        if self.pin_targets is None:
            return None
        if ramp_time <= 0.0 or time >= ramp_time:
            return self.pin_targets.clone()
        weight = min(max(float(time) / float(ramp_time), 0.0), 1.0)
        return torch.lerp(self.rest[self.pin_mask], self.pin_targets, weight)


def _tensor(array: np.ndarray, device, dtype=torch.float32) -> torch.Tensor:
    return torch.as_tensor(np.ascontiguousarray(array), dtype=dtype, device=device)


def generate_tet_sample(geometry: str, material: str, regime: str, *, rng=None, young: float = 1e5,
                        nu: float = 0.45, density: float = 1000.0, stiffness_ratio: float = 1.0,
                        mass_ratio: float = 1.0, dt: float = 1.0 / 60.0, gravity: float = 9.81,
                        max_verts: int = 2500, device="cpu", dtype=torch.float32, name: str | None = None,
                        steps: int = 240, geometry_kwargs=None, material_kwargs=None,
                        regime_kwargs=None) -> ProceduralTetSample:
    """Compose a geometry, a material pattern, and a loading regime into one sample.

    ``rng`` may be a seed, ``np.random.Generator``, or ``torch.Generator``.  Keyword dictionaries
    are forwarded to the three stages (for example ``geometry_kwargs={"variant": "cantilever"}``).
    """
    rng = _as_rng(rng)
    if geometry not in _GEOMETRY_FUNCTIONS:
        raise ValueError(f"unknown geometry: {geometry!r}")
    mesh = _GEOMETRY_FUNCTIONS[geometry](rng, max_verts=max_verts, **(geometry_kwargs or {}))
    field = material_field(mesh, material, young=young, nu=nu, density=density, stiffness_ratio=stiffness_ratio,
                           mass_ratio=mass_ratio, rng=rng, **(material_kwargs or {}))
    state = apply_loading_regime(mesh, regime, rng, **(regime_kwargs or {}))
    if len(mesh.rest) > max_verts:
        raise ValueError(f"mesh has {len(mesh.rest)} vertices, more than max_verts {max_verts}")
    if not np.all(np.isfinite(state.initial_positions)) or not np.all(np.isfinite(state.initial_velocity)):
        raise ValueError("initial state must be finite")
    pin_targets = None if state.pin_targets is None else _tensor(state.pin_targets, device, dtype)
    sample = ProceduralTetSample(
        name=name or f"{geometry}:{material}:{regime}",
        rest=_tensor(mesh.rest, device, dtype),
        initial_positions=_tensor(state.initial_positions, device, dtype),
        initial_velocity=_tensor(state.initial_velocity, device, dtype),
        tets=_tensor(mesh.tets, device, torch.long),
        pin_mask=_tensor(state.pin_mask, device, torch.bool),
        pin_targets=pin_targets,
        tet_density=_tensor(field.tet_density, device),
        tet_mu=_tensor(field.tet_mu, device),
        tet_lam=_tensor(field.tet_lam, device),
        poisson_ratio=field.poisson_ratio,
        stiffness_ratio=field.stiffness_ratio,
        mass_ratio=field.mass_ratio,
        dt=float(dt),
        has_ground=state.has_ground,
        ground_y=state.ground_y,
        gravity=float(gravity),
        regime=regime,
        steps=int(steps),
        geometry=mesh.kind,
        material_pattern=material,
    )
    # The float32 round trip must preserve the strictly positive rest volumes.
    if bool((sample.volumes() <= 0).any()):
        raise ValueError("rest volumes degenerated in the target dtype")
    return sample


# ---------------------------------------------------------------------------------------------
# Curriculum sampler and benchmarks
# ---------------------------------------------------------------------------------------------

class TetCurriculumSampler:
    """Deterministic sampler over geometries, material patterns, and loading regimes.

    Ranges: ``nu_range``, ``young_range`` (log-uniform), ``stiffness_ratio_range`` and
    ``mass_ratio_range`` (log-uniform, forced to 1 for the ``uniform`` pattern), ``dt_choices``,
    and ``max_verts``.  ``difficulty`` in [0, 1] shrinks the ranges toward the benign end (0) or
    opens them fully (1); it defaults to a random draw per sample.  ``sample(index)`` derives its
    generator from the sampler seed and the index, so samples are reproducible regardless of the
    order or the shard they are drawn from.
    """

    def __init__(self, seed=0, *, geometries=GEOMETRY_KINDS, materials=MATERIAL_PATTERNS,
                 regimes=LOADING_REGIMES, nu_range=(0.30, 0.495), young_range=(1e4, 1e6),
                 stiffness_ratio_range=(1.0, 1000.0), mass_ratio_range=(1.0, 100.0),
                 dt_choices=DEFAULT_DT_CHOICES, max_verts: int = 2500, device="cpu", difficulty=None,
                 density: float = 1000.0, gravity: float = 9.81, steps: int = 240,
                 geometry_kwargs=None, material_kwargs=None, regime_kwargs=None):
        self._seed = _resolve_seed(seed)
        self._counter = 0
        self.geometries = tuple(geometries)
        self.materials = tuple(materials)
        self.regimes = tuple(regimes)
        self.nu_range = (float(nu_range[0]), float(nu_range[1]))
        self.young_range = (float(young_range[0]), float(young_range[1]))
        self.stiffness_ratio_range = (float(stiffness_ratio_range[0]), float(stiffness_ratio_range[1]))
        self.mass_ratio_range = (float(mass_ratio_range[0]), float(mass_ratio_range[1]))
        self.dt_choices = tuple(float(dt) for dt in dt_choices)
        self.max_verts = int(max_verts)
        self.device = device
        self.difficulty = None if difficulty is None else float(np.clip(difficulty, 0.0, 1.0))
        self.density = float(density)
        self.gravity = float(gravity)
        self.steps = int(steps)
        self.geometry_kwargs = dict(geometry_kwargs or {})
        self.material_kwargs = dict(material_kwargs or {})
        self.regime_kwargs = dict(regime_kwargs or {})
        for name, options, valid in (("geometry", self.geometries, GEOMETRY_KINDS),
                                     ("material", self.materials, MATERIAL_PATTERNS),
                                     ("regime", self.regimes, LOADING_REGIMES)):
            if not options or any(option not in valid for option in options):
                raise ValueError(f"{name} options must be a non-empty subset of {valid}")
        for name, (low, high) in (("nu_range", self.nu_range), ("young_range", self.young_range),
                                  ("stiffness_ratio_range", self.stiffness_ratio_range),
                                  ("mass_ratio_range", self.mass_ratio_range)):
            if not 0.0 < low <= high:
                raise ValueError(f"{name} must satisfy 0 < low <= high, got {(low, high)}")
        if self.nu_range[1] >= 0.5:
            raise ValueError("nu_range must stay below 0.5")
        if not self.dt_choices or any(dt <= 0.0 for dt in self.dt_choices):
            raise ValueError("dt_choices must be positive")

    @staticmethod
    def _log_uniform(rng: np.random.Generator, low: float, high: float) -> float:
        return float(math.exp(rng.uniform(math.log(low), math.log(high))))

    @staticmethod
    def _opened(bounds: tuple[float, float], difficulty: float) -> tuple[float, float]:
        """Pull the upper bound toward the lower one in log space: ``high**d * low**(1 - d)``."""
        low, high = bounds
        return low, math.exp(math.log(low) + (math.log(high) - math.log(low)) * difficulty)

    def draw_parameters(self, rng: np.random.Generator, difficulty: float) -> dict:
        """Random material/time-step parameters for ``difficulty`` in [0, 1].

        Low difficulty keeps nu low, the material stiff and homogeneous, and the time step fine;
        difficulty 1 opens the configured ranges fully.
        """
        d = float(np.clip(difficulty, 0.0, 1.0))
        nu_low, nu_high = self.nu_range
        # Stiff materials deform little: raise the lower Young's modulus bound as difficulty drops.
        young_low, young_high = self._opened((self.young_range[1], self.young_range[0]), d)[::-1]
        return {
            "nu": float(rng.uniform(nu_low, nu_low + (nu_high - nu_low) * d)),
            "young": self._log_uniform(rng, young_low, young_high),
            "stiffness_ratio": self._log_uniform(rng, *self._opened(self.stiffness_ratio_range, d)),
            "mass_ratio": self._log_uniform(rng, *self._opened(self.mass_ratio_range, d)),
            "dt": self.dt_choices[min(int(rng.uniform() * len(self.dt_choices) * d), len(self.dt_choices) - 1)],
        }

    def sample(self, index: int | None = None, *, difficulty: float | None = None, **overrides) -> ProceduralTetSample:
        """Draw one sample; ``index`` selects a reproducible stream, otherwise a counter is used.

        ``overrides`` may pin ``geometry``, ``material``, ``regime``, ``nu``, ``young``,
        ``stiffness_ratio``, ``mass_ratio``, or ``dt`` instead of drawing them.
        """
        if index is None:
            self._counter += 1
            rng = np.random.default_rng([self._seed, 0, self._counter])
            label = self._counter
        else:
            rng = np.random.default_rng([self._seed, 1, int(index)])
            label = int(index)
        level = self.difficulty if self.difficulty is not None else float(rng.uniform())
        if difficulty is not None:
            level = float(np.clip(difficulty, 0.0, 1.0))
        geometry = overrides.pop("geometry", None) or self.geometries[int(rng.integers(len(self.geometries)))]
        material = overrides.pop("material", None) or self.materials[int(rng.integers(len(self.materials)))]
        regime = overrides.pop("regime", None) or self.regimes[int(rng.integers(len(self.regimes)))]
        drawn = self.draw_parameters(rng, level)
        for key in ("nu", "young", "stiffness_ratio", "mass_ratio", "dt"):
            if key in overrides:
                drawn[key] = overrides.pop(key)
        if material == "uniform":
            drawn["stiffness_ratio"] = drawn["mass_ratio"] = 1.0
        material_kwargs = dict(self.material_kwargs)
        if material == "layered_bands":
            material_kwargs.setdefault("bands", int(rng.integers(2, 9)))
            material_kwargs.setdefault("band_axis", int(rng.integers(3)))
        if material == "random_blocks_or_smooth":
            material_kwargs.setdefault("vary_nu", bool(rng.integers(2)))
        return generate_tet_sample(
            geometry, material, regime, rng=rng, density=self.density, gravity=self.gravity,
            max_verts=self.max_verts, device=self.device, steps=self.steps,
            name=f"{geometry}:{material}:{regime}:{label}",
            geometry_kwargs=dict(self.geometry_kwargs), material_kwargs=material_kwargs,
            regime_kwargs=dict(self.regime_kwargs), **drawn,
        )

    def sample_many(self, count: int, *, start: int = 0, difficulty: float | None = None) -> list[ProceduralTetSample]:
        """``count`` reproducible samples drawn from the indexed streams ``start ... start + count - 1``."""
        return [self.sample(start + i, difficulty=difficulty) for i in range(int(count))]


CRUCIBLE_CANTILEVER = {"variant": "cantilever", "cells": (12, 3, 3), "cell": 0.1}
CRUCIBLE_CANTILEVER_NU = (("nu40", 0.40), ("nu48", 0.48), ("nu495", 0.495), ("nu499", 0.499))
CRUCIBLE_CANTILEVER_RATES = (60, 30)


def build_crucible_tet_benchmarks(device="cpu", *, dtype=torch.float32, steps: int = 240) -> dict[str, ProceduralTetSample]:
    """Fixed, deterministic benchmark specs for the tetrahedral "crucible".

    ``cantilever_nu40``/``nu48``/``nu495``/``nu499`` at 60 Hz and 30 Hz (keys end in ``_dt60`` and
    ``_dt30``), ``hetero_stiff_1000x`` and ``hetero_stiff_10000x`` (layered bands, 1000:1 and
    10000:1 Young's modulus), ``hetero_mass_1000x`` (layered density bands), ``hollow_box_nu495``
    (thin-walled tube cantilever), and ``flat_recovery_nu45`` (block squashed flat onto the ground).
    """
    specs: dict[str, dict[str, Any]] = {}
    for tag, nu in CRUCIBLE_CANTILEVER_NU:
        for rate in CRUCIBLE_CANTILEVER_RATES:
            specs[f"cantilever_{tag}_dt{rate}"] = dict(
                geometry="cuboid_beam", material="uniform", regime="cantilever_gravity", nu=nu, dt=1.0 / rate,
                geometry_kwargs=dict(CRUCIBLE_CANTILEVER),
            )
    specs["hetero_stiff_1000x"] = dict(
        geometry="cuboid_beam", material="layered_bands", regime="cantilever_gravity", stiffness_ratio=1e3,
        geometry_kwargs=dict(CRUCIBLE_CANTILEVER), material_kwargs=dict(bands=6, band_axis=0),
    )
    specs["hetero_stiff_10000x"] = dict(
        geometry="cuboid_beam", material="layered_bands", regime="cantilever_gravity", stiffness_ratio=1e4,
        geometry_kwargs=dict(CRUCIBLE_CANTILEVER), material_kwargs=dict(bands=6, band_axis=0),
    )
    specs["hetero_mass_1000x"] = dict(
        geometry="cuboid_beam", material="layered_bands", regime="cantilever_gravity", mass_ratio=1e3,
        geometry_kwargs=dict(CRUCIBLE_CANTILEVER), material_kwargs=dict(bands=6, band_axis=0),
    )
    specs["hollow_box_nu495"] = dict(
        geometry="hollow_shell_box", material="uniform", regime="cantilever_gravity", nu=0.495, dt=1.0 / 60.0,
        geometry_kwargs=dict(variant="tube", axis=0, cells=(12, 5, 5), wall=1, cell=0.1),
    )
    specs["flat_recovery_nu45"] = dict(
        geometry="cuboid_beam", material="uniform", regime="collapse_recovery", nu=0.45, dt=1.0 / 60.0,
        geometry_kwargs=dict(variant="free_block", cells=(6, 6, 6), cell=0.1), regime_kwargs=dict(mode="flat"),
    )
    benchmarks = {}
    for name, spec in specs.items():
        spec = dict(spec)
        spec.setdefault("dt", 1.0 / 60.0)
        spec.setdefault("nu", 0.45)
        benchmarks[name] = generate_tet_sample(rng=0, device=device, dtype=dtype, name=name, steps=steps, **spec)
    return benchmarks
