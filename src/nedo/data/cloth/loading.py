"""Procedural cloth loading regimes (drape, wind, ground drop, squeeze, stretch/shear)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .geometry import (
    LOADING_REGIMES,
    ClothGeometry,
    _as_rng,
    _choice,
    _corner_pins,
    _edge_pins,
    _mean_edge_length,
    _random_tilt,
)

# ---------------------------------------------------------------------------------------------
# Loading regimes
# ---------------------------------------------------------------------------------------------

# Proper rotations between a vertical sheet (normal +z, hanging along y) and a horizontal one
# (normal +y): x' = x, y' = z, z' = -y  and  x' = x, y' = -z, z' = y.
_TO_HORIZONTAL = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
_TO_VERTICAL = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])


@dataclass
class ClothLoadingState:
    """Initial conditions produced by a loading regime (NumPy)."""

    positions: np.ndarray                    # (V, 3) float64
    velocity: np.ndarray                     # (V, 3) float64
    pin_mask: np.ndarray                     # (V,) bool
    pin_targets: np.ndarray | None           # (P, 3) prescribed positions of the pinned vertices
    has_ground: bool
    ground_y: float
    metadata: dict = field(default_factory=dict)


def _thin_axis(points: np.ndarray) -> int:
    extent = np.ptp(points, axis=0)
    return int(np.argmin(extent))


def _vertical(points: np.ndarray, geometry: ClothGeometry) -> np.ndarray:
    """Orient ``points`` so the cloth hangs (normal along z) when the geometry lies flat."""
    if geometry.metadata.get("normal_axis", 2) == 1:
        return points @ _TO_VERTICAL.T
    return points


def _horizontal(points: np.ndarray, geometry: ClothGeometry) -> np.ndarray:
    """Orient ``points`` so the cloth lies flat (normal along y) when the geometry hangs."""
    if geometry.metadata.get("normal_axis", 2) != 1:
        return points @ _TO_HORIZONTAL.T
    return points


def apply_loading_regime(geometry: ClothGeometry, regime: str, rng=None, *, ground_y: float = 0.0,
                         pin: str | None = None, wind_speed: float | None = None,
                         drop_height: float | None = None, squeeze_speed: float | None = None,
                         load_amount: float | None = None, jitter: float = 0.0) -> ClothLoadingState:
    """Initial positions, velocities, and pins for ``geometry`` under ``regime``.

    ``gravity_drape`` hangs the cloth from its top edge (or top corners).  ``wind_flutter`` lays it
    flat, pins the upwind edge, and gives it an oscillatory inertial perturbation (the initial
    velocity field); the wind parameters are returned in ``metadata['wind']`` so a training loop can
    keep driving the same gust.  ``drop_onto_ground`` tumbles a free cloth onto the plane
    ``y = ground_y``.  ``layer_squeeze`` pushes a stack (or a pleated sheet) together along its
    thinnest axis.  ``stretch_shear`` pins two opposite edges and displaces one of them.
    """
    rng = _as_rng(rng)
    if regime not in LOADING_REGIMES:
        raise ValueError(f"unknown loading regime: {regime!r}")
    points = np.array(geometry.initial, dtype=np.float64, copy=True)
    count = len(points)
    zeros = np.zeros_like(points)
    no_pins = np.zeros(count, dtype=bool)
    metadata: dict = {}

    if regime == "gravity_drape":
        positions = _vertical(points, geometry)
        component = geometry.component
        assert component is not None
        pattern = pin or _choice(rng, ("top_edge", "top_corners", "top_edge"))
        if pattern == "top_edge":
            pins = _edge_pins(positions, component, 1, "max", min_count=3)
        elif pattern == "top_corners":
            top = _edge_pins(positions, component, 1, "max", min_count=3)
            pins = (_edge_pins(positions, component, 0, "min", restrict=top)
                    | _edge_pins(positions, component, 0, "max", restrict=top))
        elif pattern == "none":
            pins = no_pins
        else:
            raise ValueError(f"unsupported gravity_drape pin pattern: {pattern!r}")
        if jitter:
            positions = positions + jitter * _mean_edge_length(positions, geometry.faces) * rng.standard_normal(positions.shape)
        return ClothLoadingState(positions, zeros, pins, positions[pins].copy(), False, float(ground_y),
                                 {"pin": pattern, **metadata})

    if regime == "wind_flutter":
        positions = _horizontal(points, geometry)
        # Treat stitched panels as one unified garment so the seam is never pinned.
        assert geometry.component is not None and geometry.stitch_edges is not None
        component = np.zeros_like(geometry.component) if geometry.stitch_edges.size > 0 else geometry.component
        pattern = pin or _choice(rng, ("upwind_edge", "downwind_edge"))
        if pattern in ("upwind_edge", "downwind_edge"):
            pins = _edge_pins(positions, component, 0, "min" if pattern == "upwind_edge" else "max", min_count=3)
        elif pattern == "corners":
            pins = _corner_pins(positions, component)
        elif pattern == "none":
            pins = no_pins
        else:
            raise ValueError(f"unsupported wind_flutter pin pattern: {pattern!r}")
        speed = float(rng.uniform(1.0, 5.0)) if wind_speed is None else float(wind_speed)
        direction = np.array([1.0, rng.uniform(-0.3, 0.3), rng.uniform(-0.4, 0.4)])
        direction /= np.linalg.norm(direction)
        wavelength = float(rng.uniform(0.1, 0.5))
        phase = float(rng.uniform(0.0, 2.0 * math.pi))
        oscillation = 0.5 + 0.5 * np.sin(2.0 * math.pi * (positions @ direction) / wavelength + phase)
        velocity = speed * oscillation[:, None] * direction
        velocity = velocity + 0.15 * speed * rng.standard_normal(positions.shape)
        return ClothLoadingState(
            positions, velocity, pins, positions[pins].copy(), False, float(ground_y),
            {"pin": pattern, "wind": {"speed": speed, "direction": direction.tolist(),
                                      "wavelength": wavelength, "phase": phase}},
        )

    if regime == "drop_onto_ground":
        rotation = _random_tilt(rng, float(rng.uniform(10.0, 40.0)))
        positions = (points - points.mean(axis=0)) @ rotation.T
        height = float(rng.uniform(0.05, 0.3)) if drop_height is None else float(drop_height)
        positions[:, 1] += float(ground_y) + height - positions[:, 1].min()
        speed = float(rng.uniform(0.5, 3.0))
        omega = np.array([rng.normal(), rng.normal(), rng.normal()])
        omega = omega / max(float(np.linalg.norm(omega)), 1e-9) * float(rng.uniform(0.0, 2.0 * math.pi))
        velocity = np.array([0.0, -speed, 0.0]) + np.cross(omega, positions - positions.mean(axis=0))
        return ClothLoadingState(positions, velocity, no_pins, None, True, float(ground_y),
                                 {"drop_height": height, "impact_speed": speed})

    if regime == "layer_squeeze":
        positions = _horizontal(points, geometry)
        axis = _thin_axis(positions)
        extent = float(np.ptp(positions[:, axis]))
        speed = float(rng.uniform(0.2, 1.5)) if squeeze_speed is None else float(squeeze_speed)
        if extent < 1e-9:
            # A perfectly flat sheet has nothing to squeeze: break the symmetry instead.
            velocity = 0.25 * speed * rng.standard_normal(positions.shape)
        else:
            middle = 0.5 * (positions[:, axis].min() + positions[:, axis].max())
            sign = np.sign(positions[:, axis] - middle)
            velocity = np.zeros_like(positions)
            velocity[:, axis] = -speed * sign
        return ClothLoadingState(positions, velocity, no_pins, None, False, float(ground_y),
                                 {"squeeze_axis": axis, "squeeze_speed": speed})

    # stretch_shear
    positions = _vertical(points, geometry)
    # Treat stitched panels as one unified garment so only outer garment edges are pinned/loaded, never the seam.
    assert geometry.component is not None and geometry.stitch_edges is not None
    component = np.zeros_like(geometry.component) if geometry.stitch_edges.size > 0 else geometry.component
    axis = int(np.argmax(np.ptp(positions, axis=0)))
    transverse = int(np.argmax([np.ptp(positions[:, a]) if a != axis else -1.0 for a in range(3)]))
    fixed = _edge_pins(positions, component, axis, "min", min_count=3)
    loaded = _edge_pins(positions, component, axis, "max", min_count=3)
    pins = fixed | loaded
    mode = pin or _choice(rng, ("stretch", "compress", "shear"))
    amount = float(rng.uniform(0.02, 0.12)) if load_amount is None else float(load_amount)
    targets = positions.copy()
    if mode == "stretch":
        targets[loaded, axis] += amount * np.ptp(positions[:, axis])
    elif mode == "compress":
        targets[loaded, axis] -= amount * np.ptp(positions[:, axis])
    elif mode == "shear":
        span = np.ptp(positions[:, transverse])
        targets[loaded, transverse] += (1.0 if rng.uniform() < 0.5 else -1.0) * amount * span
    else:
        raise ValueError(f"unknown stretch_shear mode: {mode!r}")
    return ClothLoadingState(positions, zeros, pins, targets[pins].copy(), False, float(ground_y),
                             {"mode": mode, "load_amount": amount, "axis": axis, "transverse": transverse})


