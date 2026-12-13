"""Heterogeneous tetrahedral material fields and loading regimes."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .geometry import (
    MATERIAL_PATTERNS,
    MeshGeometry,
    _as_rng,
    _choice,
    _face_mask,
    _random_tilt,
    _random_unit_vector,
    _tet_depth,
    lame_parameters,
    rotate_about_axis,
)

# ---------------------------------------------------------------------------------------------
# Material fields
# ---------------------------------------------------------------------------------------------

@dataclass
class MaterialField:
    """Per-tet Young's modulus, Poisson ratio, density, and Lame parameters (NumPy, float64)."""

    tet_young: np.ndarray
    tet_nu: np.ndarray
    tet_density: np.ndarray
    tet_mu: np.ndarray
    tet_lam: np.ndarray
    poisson_ratio: float          # base Poisson ratio; per-tet values lie in [nu_min, poisson_ratio] if vary_nu
    stiffness_ratio: float        # max / min Young's modulus over tets
    mass_ratio: float             # max / min density over tets


def _normalize01(values: np.ndarray) -> np.ndarray:
    """Scale to exactly [0, 1] (clipped against round-off) so the requested ratios are attained."""
    low, high = values.min(), values.max()
    if high - low <= 1e-12:
        return np.zeros_like(values)
    return np.clip((values - low) / (high - low), 0.0, 1.0)


def _core_mask(mesh: MeshGeometry, skin_depth: int) -> np.ndarray:
    """Tets at least ``skin_depth`` layers below the surface; falls back to the inner half by centroid distance."""
    depth = _tet_depth(mesh.tets, len(mesh.rest), face_table=mesh.face_table())
    deepest = int(depth.max())
    if deepest >= 1:
        return depth >= min(int(skin_depth), deepest)
    centroids = mesh.centroids
    center = (mesh.rest.min(0) + mesh.rest.max(0)) / 2.0
    radius = np.linalg.norm(centroids - center, axis=1)
    order = np.argsort(radius, kind="stable")
    core = np.zeros(len(mesh.tets), dtype=bool)
    core[order[: len(order) // 2]] = True
    return core


def _random_field(centroids: np.ndarray, rng: np.random.Generator, variant: str) -> np.ndarray:
    low, high = centroids.min(0), centroids.max(0)
    unit = (centroids - low) / np.maximum(high - low, 1e-12)

    def smooth():
        cycles = rng.uniform(-3.0, 3.0, 3)
        phase = rng.uniform(0.0, 2.0 * math.pi)
        return 0.5 + 0.5 * np.sin(2.0 * math.pi * (unit @ cycles) + phase)

    def blocks():
        counts = rng.integers(2, 5, 3)
        index = np.minimum((unit * counts).astype(np.int64), counts - 1)
        levels = rng.uniform(0.0, 1.0, tuple(int(c) for c in counts))
        return levels[index[:, 0], index[:, 1], index[:, 2]]

    if variant == "smooth":
        raw = smooth()
    elif variant == "blocks":
        raw = blocks()
    elif variant == "blend":
        raw = 0.6 * blocks() + 0.4 * smooth()
    else:
        raise ValueError(f"unknown random field variant: {variant!r}")
    return _normalize01(raw)


def material_field(mesh: MeshGeometry, pattern: str, *, young: float, nu: float, density: float,
                   stiffness_ratio: float = 1.0, mass_ratio: float = 1.0, rng=None, bands: int | None = None,
                   band_axis: int | None = None, skin_depth: int = 1, vary_nu: bool = False,
                   nu_min: float = 0.15, variant: str | None = None) -> MaterialField:
    """Heterogeneous per-tet material for ``mesh``.

    ``stiffness_ratio`` and ``mass_ratio`` are the exact max/min of Young's modulus and density
    over the tets.  ``uniform`` requires both ratios to be 1.  ``layered_bands`` alternates stiff,
    heavy bands along ``band_axis`` (default: the long axis).  ``stiff_core_soft_skin`` makes the
    interior at least ``skin_depth`` layers deep ``stiffness_ratio`` times stiffer than the skin.
    ``random_blocks_or_smooth`` uses a sinusoid (``smooth``), a random block partition (``blocks``),
    or their blend, with an independent field for the density.  ``vary_nu`` adds a spatially varying
    Poisson ratio in ``[nu_min, nu]``.
    """
    rng = _as_rng(rng)
    if pattern not in MATERIAL_PATTERNS:
        raise ValueError(f"unknown material pattern: {pattern!r}")
    if not 0.0 < nu < 0.5:
        raise ValueError(f"nu must lie in (0, 0.5), got {nu}")
    if stiffness_ratio < 1.0 or mass_ratio < 1.0:
        raise ValueError("ratios must be at least 1")
    count = len(mesh.tets)
    soft = np.zeros(count, dtype=np.float64)
    if pattern == "uniform":
        if stiffness_ratio != 1.0 or mass_ratio != 1.0:
            raise ValueError("uniform material requires stiffness_ratio == mass_ratio == 1")
        stiffness_field = density_field = soft
    elif pattern == "layered_bands":
        axis = mesh.long_axis if band_axis is None else int(band_axis)
        if mesh.cells is not None and bands is None:
            bands = mesh.cells[axis]
        bands = max(2, int(bands or 4))
        if mesh.grid_index is not None and mesh.cells is not None:
            # Structured meshes band by lattice cell, so a band never splits the tets of one cell.
            n_cells = max(int(mesh.cells[axis]), 1)
            eff_bands = min(bands, n_cells)
            cell = mesh.grid_index[mesh.tets].min(axis=1)[:, axis]
            index = (cell * eff_bands) // n_cells
            if n_cells > 1 and not np.any(index % 2):
                index = cell
        else:
            coordinate = mesh.centroids[:, axis]
            edges = np.linspace(coordinate.min(), coordinate.max(), bands + 1)
            index = np.clip(np.searchsorted(edges, coordinate, side="right") - 1, 0, bands - 1)
        stiffness_field = density_field = (index % 2).astype(np.float64)
    elif pattern == "stiff_core_soft_skin":
        stiffness_field = density_field = _core_mask(mesh, skin_depth).astype(np.float64)
    else:
        resolved_variant = variant or _choice(rng, ("smooth", "blocks", "blend"))
        stiffness_field = _random_field(mesh.centroids, rng, resolved_variant)
        density_field = _random_field(mesh.centroids, rng, resolved_variant) if mass_ratio > 1.0 else soft

    tet_young = young * (1.0 + (stiffness_ratio - 1.0) * stiffness_field)
    tet_density = density * (1.0 + (mass_ratio - 1.0) * density_field)
    if vary_nu:
        if nu <= nu_min:
            raise ValueError(f"vary_nu requires nu > nu_min ({nu_min})")
        share = _random_field(mesh.centroids, rng, "smooth")
        tet_nu = np.clip(nu_min * (1.0 - share) + nu * share, nu_min, nu)
    else:
        tet_nu = np.full(count, float(nu))
    mu, lam = lame_parameters(tet_young, tet_nu)
    return MaterialField(
        tet_young=tet_young, tet_nu=tet_nu, tet_density=tet_density, tet_mu=mu, tet_lam=lam,
        poisson_ratio=float(nu),
        stiffness_ratio=float(tet_young.max() / tet_young.min()),
        mass_ratio=float(tet_density.max() / tet_density.min()),
    )


# ---------------------------------------------------------------------------------------------
# Loading regimes
# ---------------------------------------------------------------------------------------------

@dataclass
class LoadingState:
    """Initial conditions produced by a loading regime (NumPy)."""

    initial_positions: np.ndarray
    initial_velocity: np.ndarray
    pin_mask: np.ndarray                  # (V,) bool
    pin_targets: np.ndarray | None        # (P, 3) prescribed positions of the pinned vertices
    has_ground: bool
    ground_y: float


def apply_loading_regime(mesh: MeshGeometry, regime: str, rng=None, *, ground_y: float = 0.0,
                         mode: str | None = None, drop_height: float | None = None,
                         tilt_degrees: float | None = None, impact_speed: float | None = None,
                         angular_speed: float | None = None, load_amount: float | None = None,
                         twist_degrees: float | None = None, squash: float | None = None) -> LoadingState:
    """Initial conditions and pins for ``mesh``.

    ``cantilever_gravity`` starts at rest with one face pinned (the shape's own pins, else the
    ``pin_axis`` face).  ``drop_impact`` lifts the shape ``drop_height`` above ``ground_y`` with a
    random tilt, a downward velocity, and spin.  ``compression_or_twist`` pins both faces across
    ``long_axis``; ``pin_targets`` hold the fully loaded position of the +axis face (compression,
    stretch, or twist about the axis) while the -axis face stays fixed.  ``collapse_recovery``
    starts flat on the ground (``flat``), squashed onto it (``squash``), or randomly perturbed
    inside the bounding box (``random``) with no pins.
    """
    rng = _as_rng(rng)
    rest = mesh.rest
    zeros = np.zeros_like(rest)
    no_pins = np.zeros(len(rest), dtype=bool)
    if regime == "cantilever_gravity":
        pins = mesh.pin_mask.copy()
        if not pins.any():
            pins = _face_mask(rest, mesh.pin_axis, mesh.pin_side, mesh.face_tol)
        return LoadingState(rest.copy(), zeros.copy(), pins, rest[pins].copy(), False, float(ground_y))
    if regime == "drop_impact":
        rotation = _random_tilt(rng, rng.uniform(5.0, 45.0) if tilt_degrees is None else float(tilt_degrees))
        positions = (rest - rest.mean(0)) @ rotation.T
        height = rng.uniform(0.25, 1.0) if drop_height is None else float(drop_height)
        positions[:, 1] += float(ground_y) + height - positions[:, 1].min()
        speed = rng.uniform(0.5, 4.0) if impact_speed is None else float(impact_speed)
        spin = rng.uniform(0.0, 2.0 * math.pi) if angular_speed is None else float(angular_speed)
        omega = _random_unit_vector(rng) * spin
        velocity = np.array([0.0, -speed, 0.0]) + np.cross(omega, positions - positions.mean(0))
        return LoadingState(positions, velocity, no_pins, None, True, float(ground_y))
    if regime == "compression_or_twist":
        axis = int(mesh.long_axis)
        fixed = _face_mask(rest, axis, "min", mesh.face_tol)
        loaded = _face_mask(rest, axis, "max", mesh.face_tol)
        pins = fixed | loaded
        mode = mode or _choice(rng, ("compression", "stretch", "twist"))
        targets = rest.copy()
        if mode == "twist":
            angle = math.radians(rng.uniform(10.0, 45.0) if twist_degrees is None else float(twist_degrees))
            if rng.uniform() < 0.5:
                angle = -angle
            targets[loaded] = rotate_about_axis(rest[loaded], axis, rest.mean(0), angle)
        elif mode in ("compression", "stretch"):
            amount = rng.uniform(0.02, 0.10) if load_amount is None else float(load_amount)
            targets[loaded, axis] += (-1.0 if mode == "compression" else 1.0) * amount * np.ptp(rest[:, axis])
        else:
            raise ValueError(f"unknown compression_or_twist mode: {mode!r}")
        return LoadingState(rest.copy(), zeros.copy(), pins, targets[pins].copy(), False, float(ground_y))
    if regime == "collapse_recovery":
        mode = mode or _choice(rng, ("flat", "squash", "random"))
        if mode == "flat":
            positions = rest.copy()
            positions[:, 1] = ground_y
            has_ground = True
        elif mode == "squash":
            factor = rng.uniform(0.02, 0.10) if squash is None else float(squash)
            positions = rest.copy()
            positions[:, 1] = ground_y + (positions[:, 1] - positions[:, 1].min()) * factor
            has_ground = True
        elif mode == "random":
            positions = rng.uniform(rest.min(0), rest.max(0), rest.shape)
            has_ground = False
        else:
            raise ValueError(f"unknown collapse_recovery mode: {mode!r}")
        return LoadingState(positions, zeros.copy(), no_pins, None, has_ground, float(ground_y))
    raise ValueError(f"unknown loading regime: {regime!r}")


