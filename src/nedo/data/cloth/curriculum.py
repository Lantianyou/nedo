"""Procedural cloth samples, ModelBuilder adapters, and curriculum sampler."""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np
import torch

from ...config import Material, PhysicsConfig
from ...model import Model, ModelBuilder
from .geometry import (
    _AREA_FLOOR,
    _GEOMETRY_FUNCTIONS,
    BENDING_RANGE,
    DEFAULT_DT_CHOICES,
    DENSITY_RANGE,
    GEOMETRY_KINDS,
    LOADING_REGIMES,
    STITCH_STIFFNESS_RANGE,
    TRI_KA_RANGE,
    TRI_KE_RANGE,
    VERT_RANGE,
    ClothGeometry,
    _as_rng,
    _log_uniform,
    _resolve_seed,
)
from .loading import apply_loading_regime
from .stitches import stitch_edges_to_nedo, stitch_energy_grad_hess6

ClothModelBuilder = ModelBuilder

# ---------------------------------------------------------------------------------------------
# Samples
# ---------------------------------------------------------------------------------------------

def _tensor(array, device, dtype=torch.float32) -> torch.Tensor:
    return torch.as_tensor(np.ascontiguousarray(array), dtype=dtype, device=device)


def build_cloth_model(geometry: ClothGeometry, *, material: Material, config: PhysicsConfig,
                      pinned, device="cpu", dtype=torch.float32, filter_rings: int = 2) -> Model:
    """Build the NeDO cloth ``Model`` of ``geometry`` with the given material, physics, and pins."""
    rest = _tensor(geometry.rest, device, dtype)
    faces = _tensor(geometry.faces, device, torch.long)
    pins = torch.as_tensor(np.ascontiguousarray(pinned), dtype=torch.bool, device=device)
    stitches = None
    if geometry.stitch_edges is not None and len(geometry.stitch_edges):
        stitches = stitch_edges_to_nedo(_tensor(geometry.stitch_edges, device, torch.long))
    builder = ModelBuilder(rest, faces, pinned=pins, stitches=stitches)
    return builder.build(material, config, filter_rings=filter_rings)


@dataclass
class ProceduralClothSample:
    """A complete cloth problem instance: model, initial state, pins, stitches, and time step.

    ``model`` is a NeDO cloth ``Model`` (``ClothModelBuilder`` = :class:`nedo.model.ModelBuilder`), so
    ``Energy(model)`` and ``cloth_block_hessian6(model, x)`` work directly.  ``pin_targets`` is ``None``
    when nothing is pinned, ``stitch_edges`` is empty ``(0, 2)`` when the geometry has no seam, and
    ``stitch_stiffness`` is ``0.0`` in that case.
    """

    model: Model
    x0: torch.Tensor
    v0: torch.Tensor
    pins: torch.Tensor
    pin_targets: torch.Tensor | None
    stitch_edges: torch.Tensor
    stitch_stiffness: float
    regime: str
    geometry: str
    dt: float
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        count = len(self.model.rest)
        for name, tensor in (("x0", self.x0), ("v0", self.v0)):
            if tuple(tensor.shape) != (count, 3):
                raise ValueError(f"{name} must have shape (V, 3), got {tuple(tensor.shape)}")
        if tuple(self.pins.shape) != (count,) or self.pins.dtype != torch.bool:
            raise ValueError("pins must be (V,) bool")
        pinned = int(self.pins.sum())
        if (self.pin_targets is None) != (pinned == 0) or (
            self.pin_targets is not None and tuple(self.pin_targets.shape) != (pinned, 3)
        ):
            raise ValueError("pin_targets must be (P, 3) with P == pins.sum(), or None when nothing is pinned")
        if self.stitch_edges.ndim != 2 or self.stitch_edges.shape[1] != 2 or self.stitch_edges.dtype != torch.int64:
            raise ValueError("stitch_edges must be (S, 2) int64")
        if self.dt <= 0.0:
            raise ValueError("dt must be positive")
        if not bool(torch.isfinite(self.x0).all()) or not bool(torch.isfinite(self.v0).all()):
            raise ValueError("initial state must be finite")

    @property
    def num_verts(self) -> int:
        return len(self.model.rest)

    @property
    def num_faces(self) -> int:
        return len(self.model.faces)

    @property
    def num_pins(self) -> int:
        return int(self.pins.sum())

    @property
    def num_stitches(self) -> int:
        return len(self.stitch_edges)

    @property
    def material(self) -> Material:
        return self.model.material

    def to(self, device, dtype=None) -> ProceduralClothSample:
        """Rebuild the sample (model included) on ``device`` / ``dtype``."""
        model = self.model
        dtype = dtype or model.rest.dtype
        rest = model.rest.to(device=device, dtype=dtype)
        faces = model.faces.to(device=device)
        pins = self.pins.to(device=device)
        stitches = None
        if len(self.stitch_edges):
            stitches = stitch_edges_to_nedo(self.stitch_edges.to(device=device))
        rebuilt = ModelBuilder(rest, faces, pinned=pins, stitches=stitches).build(
            model.material, model.config, filter_rings=int(self.metadata.get("filter_rings", 2)),
        )
        return replace(
            self, model=rebuilt,
            x0=self.x0.to(device=device, dtype=dtype),
            v0=self.v0.to(device=device, dtype=dtype),
            pins=pins,
            pin_targets=None if self.pin_targets is None else self.pin_targets.to(device=device, dtype=dtype),
            stitch_edges=self.stitch_edges.to(device=device),
        )

    def stitch_terms(self, x: torch.Tensor | None = None):
        """``(energy, gradient, hess6)`` of this sample's stitches at ``x`` (defaults to ``x0``)."""
        return stitch_energy_grad_hess6(self.x0 if x is None else x, self.stitch_edges, self.stitch_stiffness)


def generate_cloth_sample(geometry: str, regime: str, *, rng=None, tri_ke: float = 10.0, tri_ka: float = 20.0,
                          bending: float = 1e-3, density: float = 0.2, friction: float = 0.6,
                          stitch_stiffness: float = 0.0, dt: float = 1.0 / 300.0, gravity: float = 9.81,
                          max_verts: int = 1200, min_verts: int = 150, device="cpu",
                          dtype=torch.float32, name: str | None = None, filter_rings: int = 2,
                          geometry_kwargs=None, regime_kwargs=None) -> ProceduralClothSample:
    """Compose a geometry, a material, and a loading regime into one sample.

    ``rng`` may be a seed, ``np.random.Generator``, or ``torch.Generator``.  Keyword dictionaries are
    forwarded to the geometry generator and the loading regime.  ``bending`` is NeDO's ``Material.edge_ke``.
    """
    rng = _as_rng(rng)
    if geometry not in _GEOMETRY_FUNCTIONS:
        raise ValueError(f"unknown geometry: {geometry!r}")
    mesh = _GEOMETRY_FUNCTIONS[geometry](rng, max_verts=max_verts, min_verts=min_verts, **(geometry_kwargs or {}))
    state = apply_loading_regime(mesh, regime, rng, **(regime_kwargs or {}))
    if len(mesh.rest) > max_verts:
        raise ValueError(f"mesh has {len(mesh.rest)} vertices, more than max_verts {max_verts}")
    if not np.all(np.isfinite(state.positions)) or not np.all(np.isfinite(state.velocity)):
        raise ValueError("initial state must be finite")

    material = Material(density=float(density), tri_ke=float(tri_ke), tri_ka=float(tri_ka),
                        edge_ke=float(bending), friction=float(friction))
    config = PhysicsConfig(dt=float(dt), gravity=float(gravity))
    model = build_cloth_model(mesh, material=material, config=config, pinned=state.pin_mask, device=device,
                              dtype=dtype, filter_rings=filter_rings)
    # The float32 round trip must preserve the strictly positive rest areas.
    triangles = model.rest[model.faces].double()
    areas = 0.5 * torch.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0], dim=-1).norm(dim=-1)
    if bool((areas <= _AREA_FLOOR).any()):
        raise ValueError("rest areas degenerated in the target dtype")

    stitch_edges = _tensor(mesh.stitch_edges, device, torch.long)
    stiffness = float(stitch_stiffness) if len(stitch_edges) else 0.0
    metadata = {
        "name": name or f"{geometry}:{regime}",
        "geometry": geometry,
        "regime": regime,
        "num_verts": int(len(model.rest)),
        "num_faces": int(len(model.faces)),
        "num_components": int(mesh.num_components),
        "num_pins": int(state.pin_mask.sum()),
        "num_stitches": int(len(stitch_edges)),
        "dt": float(dt),
        "gravity": float(gravity),
        "has_ground": bool(state.has_ground),
        "ground_y": float(state.ground_y),
        "filter_rings": int(filter_rings),
        "material": {"tri_ke": float(tri_ke), "tri_ka": float(tri_ka), "bending": float(bending),
                     "density": float(density), "friction": float(friction)},
        "geometry_metadata": dict(mesh.metadata),
        "regime_metadata": dict(state.metadata),
    }
    return ProceduralClothSample(
        model=model,
        x0=_tensor(state.positions, device, dtype),
        v0=_tensor(state.velocity, device, dtype),
        pins=_tensor(state.pin_mask, device, torch.bool),
        pin_targets=None if state.pin_targets is None else _tensor(state.pin_targets, device, dtype),
        stitch_edges=stitch_edges,
        stitch_stiffness=stiffness,
        regime=regime,
        geometry=mesh.kind,
        dt=float(dt),
        metadata=metadata,
    )


# ---------------------------------------------------------------------------------------------
# Curriculum sampler
# ---------------------------------------------------------------------------------------------

class ClothCurriculumSampler:
    """Deterministic sampler over geometries, wide material sweeps, and loading regimes.

    Ranges: ``tri_ke_range`` and ``tri_ka_range`` (log-uniform over four orders of magnitude),
    ``bending_range`` (NeDO's ``edge_ke``), ``density_range``, ``stitch_stiffness_range`` and
    ``dt_choices``.  ``difficulty`` in [0, 1] shrinks every log range toward its lower bound (0) or
    opens it fully (1) and picks the time step from the first ``difficulty`` share of ``dt_choices``;
    it defaults to a random draw per sample.  ``sample(index)`` derives its generator from the sampler
    seed and the index, so samples are reproducible regardless of the order or the shard they are
    drawn from.
    """

    def __init__(self, seed=0, *, geometries=GEOMETRY_KINDS, regimes=LOADING_REGIMES,
                 tri_ke_range=TRI_KE_RANGE, tri_ka_range=TRI_KA_RANGE, bending_range=BENDING_RANGE,
                 density_range=DENSITY_RANGE, stitch_stiffness_range=STITCH_STIFFNESS_RANGE,
                 dt_choices=DEFAULT_DT_CHOICES, vert_range=VERT_RANGE, max_verts: int = 1200,
                 device="cpu", difficulty=None, gravity: float = 9.81, friction_range=(0.1, 0.9),
                 filter_rings: int = 2, geometry_kwargs=None, regime_kwargs=None):
        self._seed = _resolve_seed(seed)
        self._counter = 0
        self.geometries = tuple(geometries)
        self.regimes = tuple(regimes)
        self.tri_ke_range = (float(tri_ke_range[0]), float(tri_ke_range[1]))
        self.tri_ka_range = (float(tri_ka_range[0]), float(tri_ka_range[1]))
        self.bending_range = (float(bending_range[0]), float(bending_range[1]))
        self.density_range = (float(density_range[0]), float(density_range[1]))
        self.stitch_stiffness_range = (float(stitch_stiffness_range[0]), float(stitch_stiffness_range[1]))
        self.friction_range = (float(friction_range[0]), float(friction_range[1]))
        self.dt_choices = tuple(float(dt) for dt in dt_choices)
        self.vert_range = (int(vert_range[0]), int(vert_range[1]))
        self.max_verts = int(max_verts)
        self.device = device
        self.difficulty = None if difficulty is None else float(np.clip(difficulty, 0.0, 1.0))
        self.gravity = float(gravity)
        self.filter_rings = int(filter_rings)
        self.geometry_kwargs = dict(geometry_kwargs or {})
        self.regime_kwargs = dict(regime_kwargs or {})

        for name, options, valid in (("geometry", self.geometries, GEOMETRY_KINDS),
                                     ("regime", self.regimes, LOADING_REGIMES)):
            if not options or any(option not in valid for option in options):
                raise ValueError(f"{name} options must be a non-empty subset of {valid}")
        for name, (low, high) in (("tri_ke_range", self.tri_ke_range), ("tri_ka_range", self.tri_ka_range),
                                  ("bending_range", self.bending_range), ("density_range", self.density_range),
                                  ("stitch_stiffness_range", self.stitch_stiffness_range),
                                  ("friction_range", self.friction_range)):
            if not 0.0 < low <= high:
                raise ValueError(f"{name} must satisfy 0 < low <= high, got {(low, high)}")
        if not self.dt_choices or any(dt <= 0.0 for dt in self.dt_choices):
            raise ValueError("dt_choices must be positive")
        if self.vert_range[0] <= 0 or self.vert_range[0] > self.vert_range[1]:
            raise ValueError(f"vert_range must satisfy 0 < low <= high, got {self.vert_range}")
        if self.max_verts < self.vert_range[0]:
            raise ValueError("max_verts must be at least vert_range[0]")

    @staticmethod
    def _opened(bounds: tuple[float, float], difficulty: float) -> tuple[float, float]:
        """Pull the upper bound toward the lower one in log space: ``high**d * low**(1 - d)``."""
        low, high = bounds
        if high <= low:
            return low, high
        return low, math.exp(math.log(low) + (math.log(high) - math.log(low)) * difficulty)

    def draw_parameters(self, rng: np.random.Generator, difficulty: float) -> dict:
        """Random material / time-step parameters for ``difficulty`` in [0, 1]."""
        d = float(np.clip(difficulty, 0.0, 1.0))
        return {
            "tri_ke": _log_uniform(rng, *self._opened(self.tri_ke_range, d)),
            "tri_ka": _log_uniform(rng, *self._opened(self.tri_ka_range, d)),
            "bending": _log_uniform(rng, *self._opened(self.bending_range, d)),
            "density": _log_uniform(rng, *self._opened(self.density_range, d)),
            "stitch_stiffness": _log_uniform(rng, *self._opened(self.stitch_stiffness_range, d)),
            "friction": float(rng.uniform(*self.friction_range)),
            "dt": self.dt_choices[min(int(rng.uniform() * len(self.dt_choices) * d), len(self.dt_choices) - 1)],
        }

    def sample(self, index: int | None = None, *, difficulty: float | None = None, **overrides) -> ProceduralClothSample:
        """Draw one sample; ``index`` selects a reproducible stream, otherwise a counter is used.

        ``overrides`` may pin ``geometry``, ``regime``, ``tri_ke``, ``tri_ka``, ``bending``,
        ``density``, ``stitch_stiffness``, ``friction``, or ``dt`` instead of drawing them.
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
        regime = overrides.pop("regime", None) or self.regimes[int(rng.integers(len(self.regimes)))]
        drawn = self.draw_parameters(rng, level)
        for key in ("tri_ke", "tri_ka", "bending", "density", "stitch_stiffness", "friction", "dt"):
            if key in overrides:
                drawn[key] = overrides.pop(key)
        if overrides:
            raise TypeError(f"unexpected overrides: {sorted(overrides)}")
        max_verts = int(min(self.max_verts, max(self.vert_range[0], round(_log_uniform(rng, *self.vert_range)))))
        return generate_cloth_sample(
            geometry, regime, rng=rng, gravity=self.gravity, max_verts=max_verts,
            min_verts=self.vert_range[0], device=self.device, filter_rings=self.filter_rings,
            name=f"{geometry}:{regime}:{label}", geometry_kwargs=dict(self.geometry_kwargs),
            regime_kwargs=dict(self.regime_kwargs), **drawn,
        )

    def sample_many(self, count: int, *, start: int = 0, difficulty: float | None = None) -> list[ProceduralClothSample]:
        """``count`` reproducible samples drawn from the indexed streams ``start ... start + count - 1``."""
        return [self.sample(start + i, difficulty=difficulty) for i in range(int(count))]
