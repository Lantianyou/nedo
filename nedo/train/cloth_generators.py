"""Procedural cloth meshes, stitched panels, material sweeps, and loading regimes.

Every generator follows the conventions of :class:`nedo.model.ModelBuilder` (NeDO's cloth builder):

* ``faces`` is ``(F, 3) int64`` with a consistent winding inside every connected component;
* every rest triangle has strictly positive area and every edge belongs to at most two triangles
  (``mesh_topology`` rejects anything else);
* no orphan vertices: every vertex belongs to at least one triangle;
* positions are ``(V, 3)`` float32 tensors and ``stitch_edges`` is ``(S, 2)`` int64.

Geometry is built with NumPy in float64 and validated before conversion, so any sample can be fed
straight into ``ModelBuilder`` / ``Energy`` / ``cloth_block_hessian6``.  All randomness flows through a
``np.random.Generator`` (a seed, a NumPy generator, or a ``torch.Generator``), which makes every sample
reproducible.

Geometry generators: ``rectangular_sheet`` (aspect 1:1 .. 1:6), ``multi_layer_stack`` (2 or 3 stacked
sheets in one mesh with disjoint components), ``folded_pleat_sheet`` (accordion pleats with tight
creases), ``cylindrical_sleeve_or_skirt`` (closed-loop tubular garment), ``stitched_panels`` (two panels
joined by explicit stitch pairs).  Loading regimes: ``gravity_drape``, ``wind_flutter``,
``drop_onto_ground``, ``layer_squeeze``, ``stretch_shear``.

NeDO's cloth bending energy ``0.5 * weight * theta^2`` uses the *absolute* dihedral angle (no rest
angle), so a flat rest state carries zero elastic energy while a tubular or pleated rest state keeps a
nonzero bending energy that drives it flat.  Generators therefore keep ``rest`` as flat as the topology
allows and put the folded / rolled configuration into ``initial`` (the sample's ``x0``); the tube
generator is the exception, because a closed-loop mesh has no flat rest state that keeps its wrap-around
triangles non-degenerate.

Stitches are zero-rest-length springs between vertex pairs,
``E = 0.5 * k * sum_s ||x_i - x_j||^2``, which is exactly NeDO's :class:`nedo.energy.stitch.StitchEnergy`
for the stitch triple ``(i, j, j)`` with ratio ``0`` (see :func:`stitch_edges_to_nedo`).
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np
import torch

from ..config import Material, PhysicsConfig
from ..model import Model, ModelBuilder

# NeDO's cloth builder; the name used by the Rung 4 task description.
ClothModelBuilder = ModelBuilder

__all__ = [
    "BENDING_RANGE", "ClothCurriculumSampler", "ClothGeometry", "ClothLoadingState", "ClothModelBuilder",
    "DEFAULT_DT_CHOICES", "DENSITY_RANGE", "GAP_RANGE", "GEOMETRY_KINDS", "LOADING_REGIMES",
    "ProceduralClothSample", "STITCH_STIFFNESS_RANGE", "TRI_KA_RANGE", "TRI_KE_RANGE", "VERT_RANGE",
    "apply_loading_regime", "boundary_mask", "build_cloth_model", "cylindrical_sleeve_or_skirt",
    "face_areas", "folded_pleat_sheet", "generate_cloth_sample", "multi_layer_stack",
    "rectangular_sheet", "stitch_edges_to_nedo", "stitch_energy", "stitch_energy_grad_hess6",
    "stitch_gradient", "stitch_hess6", "stitched_panels", "validate_cloth_mesh",
]

GEOMETRY_KINDS = ("rectangular_sheet", "multi_layer_stack", "folded_pleat_sheet",
                  "cylindrical_sleeve_or_skirt", "stitched_panels")
LOADING_REGIMES = ("gravity_drape", "wind_flutter", "drop_onto_ground", "layer_squeeze", "stretch_shear")
DEFAULT_DT_CHOICES = (1 / 300, 1 / 120, 1 / 60, 1 / 30)
# Wide log-uniform material sweeps (four orders of magnitude for both membrane stiffnesses).
TRI_KE_RANGE = (1e1, 1e5)
TRI_KA_RANGE = (1e1, 1e5)
BENDING_RANGE = (1e-5, 1e-1)
DENSITY_RANGE = (0.05, 2.0)
STITCH_STIFFNESS_RANGE = (1e1, 1e4)
# Vertex budget of one sample (fast batched training) and the layer separation of the stack.
VERT_RANGE = (150, 1200)
GAP_RANGE = (0.003, 0.015)

_MIN_CELLS = 2
# Area floor of ModelBuilder._build_geometry (it rejects rest triangles at or below this).
_AREA_FLOOR = 1e-12


# ---------------------------------------------------------------------------------------------
# Random sources
# ---------------------------------------------------------------------------------------------

def _resolve_seed(seed) -> int:
    """Map an int, NumPy generator, or torch generator to the same 32-bit seed for equivalent seeds."""
    if isinstance(seed, (int, np.integer)):
        return int(seed) % (2**32)
    if isinstance(seed, np.random.Generator):
        sequence = seed.bit_generator.seed_seq
        entropy, spawn_key = sequence.entropy, tuple(sequence.spawn_key)
        if isinstance(entropy, (int, np.integer)) and not spawn_key:
            return int(entropy) % (2**32)
        return int(np.random.SeedSequence(entropy=entropy, spawn_key=spawn_key).generate_state(1, dtype=np.uint32)[0])
    if isinstance(seed, torch.Generator):
        return int(seed.initial_seed()) % (2**32)
    if seed is None:
        return int(np.random.default_rng().integers(0, 2**32 - 1))
    raise TypeError(f"unsupported seed type: {type(seed)!r}")


def _as_rng(rng) -> np.random.Generator:
    if isinstance(rng, np.random.Generator):
        return rng
    if isinstance(rng, torch.Generator):
        return np.random.default_rng(_resolve_seed(rng))
    if isinstance(rng, (int, np.integer)) or rng is None:
        return np.random.default_rng(rng)
    raise TypeError(f"unsupported random source: {type(rng)!r}")


def _choice(rng: np.random.Generator, options: Sequence):
    return options[int(rng.integers(len(options)))]


def _log_uniform(rng: np.random.Generator, low: float, high: float) -> float:
    if high <= low:
        return float(low)
    return float(math.exp(rng.uniform(math.log(low), math.log(high))))


# ---------------------------------------------------------------------------------------------
# Mesh helpers
# ---------------------------------------------------------------------------------------------

def face_areas(rest, faces) -> np.ndarray:
    """Unsigned triangle areas ``(F,)`` in float64."""
    corners = np.asarray(rest, dtype=np.float64)[np.asarray(faces, dtype=np.int64)]
    first = corners[:, 1] - corners[:, 0]
    second = corners[:, 2] - corners[:, 0]
    cross = np.cross(first, second)
    return 0.5 * np.linalg.norm(cross, axis=-1)


def _edge_keys(faces: np.ndarray, vertex_count: int) -> np.ndarray:
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    edges = np.sort(edges, axis=1)
    return edges[:, 0] * vertex_count + edges[:, 1]


def boundary_mask(faces, vertex_count: int | None = None) -> np.ndarray:
    """``(V,)`` bool mask of the vertices on an edge that belongs to exactly one triangle."""
    faces = np.asarray(faces, dtype=np.int64)
    vertex_count = int(faces.max()) + 1 if vertex_count is None else int(vertex_count)
    keys = _edge_keys(faces, vertex_count)
    unique, counts = np.unique(keys, return_counts=True)
    boundary_edges = unique[counts == 1]
    mask = np.zeros(vertex_count, dtype=bool)
    if boundary_edges.size:
        pairs = np.stack((boundary_edges // vertex_count, boundary_edges % vertex_count), axis=1)
        mask[pairs.ravel()] = True
    return mask


def validate_cloth_mesh(rest, faces, *, area_floor: float = _AREA_FLOOR) -> None:
    """Raise ``ValueError`` unless the mesh satisfies every ``ModelBuilder`` invariant."""
    rest = np.asarray(rest, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    if rest.ndim != 2 or rest.shape[1] != 3 or len(rest) == 0:
        raise ValueError(f"rest must have shape (V, 3) with V > 0, got {rest.shape}")
    if faces.ndim != 2 or faces.shape[1] != 3 or len(faces) == 0:
        raise ValueError(f"faces must have shape (F, 3) with F > 0, got {faces.shape}")
    if not np.all(np.isfinite(rest)):
        raise ValueError("rest positions must be finite")
    if faces.min() < 0 or faces.max() >= len(rest):
        raise ValueError("face indices out of range")
    if (faces[:, 0] == faces[:, 1]).any() or (faces[:, 1] == faces[:, 2]).any() or (faces[:, 0] == faces[:, 2]).any():
        raise ValueError("degenerate triangle indices")
    areas = face_areas(rest, faces)
    if not np.all(np.isfinite(areas)) or areas.min() <= area_floor:
        raise ValueError(f"rest triangles must have positive area (min {areas.min()!r})")
    used = np.zeros(len(rest), dtype=bool)
    used[faces.ravel()] = True
    if not used.all():
        raise ValueError(f"{int((~used).sum())} orphan vertices")
    _unique, counts = np.unique(_edge_keys(faces, len(rest)), return_counts=True)
    if counts.max() > 2:
        raise ValueError("cloth edges must belong to at most two triangles")
    if len(np.unique(np.sort(faces, axis=1), axis=0)) != len(faces):
        raise ValueError("duplicate triangles")


def _grid_positions(cells_u: int, cells_v: int, hu: float, hv: float, *, wrap_u: bool = False) -> np.ndarray:
    """Lattice positions in the ``u``-``v`` plane (``z = 0``); vertex id ``iu * (cells_v + 1) + iv``."""
    columns = cells_u if wrap_u else cells_u + 1
    u = np.arange(columns, dtype=np.float64) * hu
    v = np.arange(cells_v + 1, dtype=np.float64) * hv
    uu, vv = np.meshgrid(u, v, indexing="ij")
    return np.stack((uu.ravel(), vv.ravel(), np.zeros(uu.size)), axis=-1)


def _grid_faces(cells_u: int, cells_v: int, *, wrap_u: bool = False, offset: int = 0) -> np.ndarray:
    """Two triangles per lattice cell with a consistent counter-clockwise winding.

    The quad diagonal alternates in a checkerboard so both triangle orientations appear, which keeps
    the mesh from favouring one shear direction.  ``wrap_u`` closes the loop along ``u`` (tubular
    garments): the last column of cells connects back to column 0.
    """
    columns = cells_u if wrap_u else cells_u + 1
    ids = np.arange(columns * (cells_v + 1), dtype=np.int64).reshape(columns, cells_v + 1)
    iu, iv = np.meshgrid(np.arange(cells_u), np.arange(cells_v), indexing="ij")
    iu, iv = iu.ravel(), iv.ravel()
    next_u = (iu + 1) % columns if wrap_u else iu + 1
    v00 = ids[iu, iv]
    v10 = ids[next_u, iv]
    v01 = ids[iu, iv + 1]
    v11 = ids[next_u, iv + 1]
    flip = ((iu + iv) % 2 == 0)[:, None]
    first = np.where(flip, np.stack((v00, v10, v11), axis=1), np.stack((v00, v10, v01), axis=1))
    second = np.where(flip, np.stack((v00, v11, v01), axis=1), np.stack((v10, v11, v01), axis=1))
    return np.concatenate((first, second), axis=0) + int(offset)


def _grow_to_min(cells_u: int, cells_v: int, min_verts: int, max_verts: int, *, wrap_u: bool = False) -> int:
    """Raise ``cells_v`` until the lattice reaches ``min_verts`` without exceeding ``max_verts``."""
    columns = cells_u if wrap_u else cells_u + 1
    while columns * (cells_v + 1) < min_verts and columns * (cells_v + 2) <= max_verts:
        cells_v += 1
    return cells_v


def _grid_shape(rng: np.random.Generator, max_verts: int, min_verts: int, *, aspect: float | None = None,
                max_aspect: float = 6.0) -> tuple[int, int, float]:
    """Cell counts ``(cells_u, cells_v)`` with ``cells_u >= cells_v`` and ``(cells_u + 1)(cells_v + 1) <= max_verts``."""
    max_verts = int(max_verts)
    if max_verts < (_MIN_CELLS + 1) ** 2:
        raise ValueError(f"max_verts must be at least {(_MIN_CELLS + 1) ** 2}, got {max_verts}")
    low = max(int(min_verts), (_MIN_CELLS + 1) ** 2)
    target = _log_uniform(rng, min(low, max_verts), max_verts)
    if aspect is None:
        aspect = 10.0 ** rng.uniform(0.0, math.log10(max(float(max_aspect), 1.0)))
    aspect = max(1.0, float(aspect))
    cells_u = max(_MIN_CELLS, int(round(math.sqrt(target * aspect) - 1.0)))
    cells_v = max(_MIN_CELLS, int(round(math.sqrt(target / aspect) - 1.0)))
    while (cells_u + 1) * (cells_v + 1) > max_verts and (cells_u > _MIN_CELLS or cells_v > _MIN_CELLS):
        if cells_u >= cells_v and cells_u > _MIN_CELLS:
            cells_u -= 1
        elif cells_v > _MIN_CELLS:
            cells_v -= 1
    cells_v = _grow_to_min(cells_u, cells_v, low, max_verts)
    return cells_u, cells_v, aspect


def _cell_sizes(rng: np.random.Generator, cells_x: int, cells_y: int, long_axis: str, aspect: float,
                size: float | None, size_range: tuple[float, float] = (0.25, 1.0)) -> tuple[float, float]:
    """Cell sizes ``(hx, hy)`` that make the sheet exactly ``size`` long and ``size / aspect`` wide.

    The lattice counts follow the aspect ratio, so the cells come out nearly square while the physical
    aspect ratio of the sheet stays exactly the requested one.
    """
    length = float(size) if size is not None else _log_uniform(rng, *size_range)
    long_side, short_side = length, length / max(float(aspect), 1.0)
    if long_axis == "y":
        return short_side / cells_x, long_side / cells_y
    return long_side / cells_x, short_side / cells_y


def _centre(points: np.ndarray, axes: Sequence[int] = (0, 1, 2)) -> np.ndarray:
    """Translate ``points`` so the bounding box is centred on the given axes."""
    out = np.array(points, dtype=np.float64, copy=True)
    for axis in axes:
        low, high = out[:, axis].min(), out[:, axis].max()
        out[:, axis] -= 0.5 * (low + high)
    return out


def _random_tilt(rng: np.random.Generator, degrees: float) -> np.ndarray:
    axis = np.array([rng.normal(), rng.normal(), rng.normal()])
    norm = float(np.linalg.norm(axis))
    if norm < 1e-9:
        return np.eye(3)
    axis = axis / norm
    angle = math.radians(degrees)
    skew = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) + math.sin(angle) * skew + (1.0 - math.cos(angle)) * (skew @ skew)


def _mean_edge_length(rest: np.ndarray, faces: np.ndarray) -> float:
    corners = rest[faces]
    lengths = np.linalg.norm(
        np.concatenate((corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 1], corners[:, 0] - corners[:, 2])),
        axis=-1,
    )
    return float(lengths.mean())


# ---------------------------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------------------------

@dataclass
class ClothGeometry:
    """Validated NumPy cloth mesh plus the metadata the loading regimes rely on.

    ``rest`` is the rest state handed to :class:`nedo.model.ModelBuilder`; ``initial`` is the
    configuration the sample starts from (``x0``) and may differ from ``rest`` (pleats, roll-ups).
    ``component`` labels the connected components of a unified multi-layer / multi-panel mesh.
    """

    rest: np.ndarray
    faces: np.ndarray
    initial: np.ndarray | None = None
    pin_mask: np.ndarray | None = None
    stitch_edges: np.ndarray | None = None
    component: np.ndarray | None = None
    kind: str = "rectangular_sheet"
    spacing: np.ndarray | None = None
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        self.rest = np.ascontiguousarray(self.rest, dtype=np.float64)
        self.faces = np.ascontiguousarray(self.faces, dtype=np.int64)
        validate_cloth_mesh(self.rest, self.faces)
        if self.initial is None:
            self.initial = self.rest.copy()
        else:
            self.initial = np.ascontiguousarray(self.initial, dtype=np.float64)
            if self.initial.shape != self.rest.shape:
                raise ValueError("initial must have the same shape as rest")
            if not np.all(np.isfinite(self.initial)):
                raise ValueError("initial positions must be finite")
            validate_cloth_mesh(self.initial, self.faces)
        count = len(self.rest)
        if self.pin_mask is None:
            self.pin_mask = np.zeros(count, dtype=bool)
        else:
            self.pin_mask = np.ascontiguousarray(self.pin_mask, dtype=bool)
            if self.pin_mask.shape != (count,):
                raise ValueError("pin_mask must have shape (V,)")
        if self.stitch_edges is None:
            self.stitch_edges = np.zeros((0, 2), dtype=np.int64)
        else:
            self.stitch_edges = np.ascontiguousarray(self.stitch_edges, dtype=np.int64).reshape(-1, 2)
            if self.stitch_edges.size and (self.stitch_edges.min() < 0 or self.stitch_edges.max() >= count):
                raise ValueError("stitch indices out of range")
        if self.component is None:
            self.component = np.zeros(count, dtype=np.int64)
        else:
            self.component = np.ascontiguousarray(self.component, dtype=np.int64)
            if self.component.shape != (count,):
                raise ValueError("component must have shape (V,)")
        if self.spacing is None:
            self.spacing = np.full(2, _mean_edge_length(self.rest, self.faces))
        else:
            self.spacing = np.asarray(self.spacing, dtype=np.float64).reshape(-1)
        self.metadata = dict(self.metadata)

    @property
    def num_verts(self) -> int:
        return len(self.rest)

    @property
    def num_faces(self) -> int:
        return len(self.faces)

    @property
    def num_components(self) -> int:
        return int(self.component.max()) + 1 if len(self.component) else 0

    def boundary(self) -> np.ndarray:
        """``(V,)`` bool mask of the boundary vertices."""
        return boundary_mask(self.faces, len(self.rest))

    def areas(self) -> np.ndarray:
        return face_areas(self.rest, self.faces)

    def replace(self, **changes) -> "ClothGeometry":
        return replace(self, **changes)


def _in_plane_axes(points: np.ndarray) -> tuple[int, int]:
    """The two coordinate axes with the largest extent (the thin axis of a flat sheet is dropped)."""
    extent = np.ptp(np.asarray(points, dtype=np.float64), axis=0)
    order = np.argsort(extent)[::-1]
    return int(order[0]), int(order[1])


def _corner_mask(points: np.ndarray, tol: float = 1e-3, restrict: np.ndarray | None = None) -> np.ndarray:
    """Vertices within ``tol`` of two bounding-box extremes of the two in-plane axes."""
    points = np.asarray(points, dtype=np.float64)
    subset = points if restrict is None else points[restrict]
    if len(subset) == 0:
        return np.zeros(len(points), dtype=bool)
    first, second = _in_plane_axes(subset)
    mask = np.zeros(len(points), dtype=bool)
    for side_a in ("min", "max"):
        for side_b in ("min", "max"):
            mask |= _extreme_mask(points, first, side_a, tol, restrict) & _extreme_mask(points, second, side_b, tol, restrict)
    return mask


def _edge_pins(points: np.ndarray, component: np.ndarray, axis: int, side: str, tol: float = 1e-3,
               restrict: np.ndarray | None = None, min_count: int = 0) -> np.ndarray:
    """Extreme mask along ``axis``, computed per connected component and unioned.

    ``min_count > 0`` guards against degenerate pin sets on tapered or tilted shapes (a flared skirt has
    a single leftmost vertex): a component that selects fewer than ``min_count`` vertices instead pins
    its ``max(min_count, 5%)`` most extreme vertices.
    """
    points = np.asarray(points, dtype=np.float64)
    mask = np.zeros(len(points), dtype=bool)
    for value in np.unique(component):
        selected = component == value
        if restrict is not None:
            selected = selected & restrict
        found = _extreme_mask(points, axis, side, tol, selected)
        indices = np.flatnonzero(selected)
        if min_count > 0 and len(indices) and int(found.sum()) < min_count:
            count = min(max(int(min_count), int(math.ceil(0.05 * len(indices)))), len(indices))
            coordinate = points[indices, axis]
            order = np.argsort(-coordinate if side == "max" else coordinate, kind="stable")
            found = np.zeros(len(points), dtype=bool)
            found[indices[order[:count]]] = True
        mask |= found
    return mask


def _corner_pins(points: np.ndarray, component: np.ndarray, tol: float = 1e-3,
                 restrict: np.ndarray | None = None) -> np.ndarray:
    """Corner mask computed per connected component and unioned."""
    mask = np.zeros(len(points), dtype=bool)
    for value in np.unique(component):
        selected = component == value
        if restrict is not None:
            selected = selected & restrict
        mask |= _corner_mask(points, tol, selected)
    return mask


def _pin_pattern(geometry: ClothGeometry, pattern: str, *, points: np.ndarray | None = None,
                 tol: float = 1e-3) -> np.ndarray:
    """Natural pin mask of a geometry, selected from its (canonical) bounding box."""
    points = geometry.rest if points is None else points
    count = len(points)
    if pattern in (None, "none"):
        return np.zeros(count, dtype=bool)
    if pattern == "corners":
        return _corner_mask(points, tol)
    if pattern in ("top_edge", "bottom_edge", "left_edge", "right_edge"):
        axis, side = {"top_edge": (1, "max"), "bottom_edge": (1, "min"),
                      "left_edge": (0, "min"), "right_edge": (0, "max")}[pattern]
        return _extreme_mask(points, axis, side, tol)
    if pattern == "two_edges":
        return _extreme_mask(points, 0, "min", tol) | _extreme_mask(points, 0, "max", tol)
    raise ValueError(f"unknown pin pattern: {pattern!r}")


def _stack_pin_pattern(geometry: ClothGeometry, pattern: str, tol: float = 1e-3) -> np.ndarray:
    """Pin patterns that act per layer (``none``, ``edge``, ``corners``, ``top_layer``)."""
    rest, component = geometry.rest, geometry.component
    count = len(rest)
    if pattern in (None, "none"):
        return np.zeros(count, dtype=bool)
    if pattern not in ("edge", "corners", "top_layer"):
        raise ValueError(f"unknown stack pin pattern: {pattern!r}")
    boundary = geometry.boundary()
    mask = np.zeros(count, dtype=bool)
    layers = np.unique(component)
    for layer in (layers[-1:] if pattern == "top_layer" else layers):
        restrict = boundary & (component == layer)
        if pattern == "edge":
            mask |= _extreme_mask(rest, 0, "max", tol, restrict)
        else:
            mask |= _corner_mask(rest, tol, restrict)
    return mask


def _extreme_mask(points: np.ndarray, axis: int, side: str, tol: float = 1e-3,
                  restrict: np.ndarray | None = None) -> np.ndarray:
    """Vertices within ``tol`` of the extreme coordinate along ``axis`` (optionally inside ``restrict``)."""
    points = np.asarray(points, dtype=np.float64)
    mask = np.zeros(len(points), dtype=bool)
    indices = np.arange(len(points)) if restrict is None else np.flatnonzero(restrict)
    if len(indices) == 0:
        return mask
    coordinate = points[indices, axis]
    low, high = coordinate.min(), coordinate.max()
    extent = max(float(high - low), 1e-12)
    if side == "max":
        selected = coordinate >= high - tol * extent
    elif side == "min":
        selected = coordinate <= low + tol * extent
    else:
        raise ValueError(f"side must be 'min' or 'max', got {side!r}")
    mask[indices[selected]] = True
    return mask


def _sheet(rng: np.random.Generator, max_verts: int, min_verts: int, *, aspect: float | None = None,
           max_aspect: float = 6.0, size: float | None = None, long_axis: str = "y"):
    """Flat lattice sheet in the ``x``-``y`` plane with the long side along ``long_axis``."""
    cells_u, cells_v, aspect = _grid_shape(rng, max_verts, min_verts, aspect=aspect, max_aspect=max_aspect)
    if long_axis == "y":
        cells_x, cells_y = cells_v, cells_u
    elif long_axis == "x":
        cells_x, cells_y = cells_u, cells_v
    else:
        raise ValueError(f"long_axis must be 'x' or 'y', got {long_axis!r}")
    hx, hy = _cell_sizes(rng, cells_x, cells_y, long_axis, aspect, size)
    rest = _centre(_grid_positions(cells_x, cells_y, hx, hy))
    faces = _grid_faces(cells_x, cells_y)
    return rest, faces, (cells_x, cells_y), (hx, hy), aspect


def rectangular_sheet(rng=None, *, max_verts: int = 1200, min_verts: int = 150, aspect: float | None = None,
                      max_aspect: float = 6.0, size: float | None = None, pin: str = "none") -> ClothGeometry:
    """Flat rectangular sheet with an arbitrary aspect ratio between 1:1 and 1:6 (ribbons, scarves, flags).

    The sheet lies in the ``x``-``y`` plane (normal ``+z``) with its long side along ``y``, so it
    already hangs the way NeDO's gravity (``-y``) expects.  ``aspect`` is ``long / short``.
    """
    rng = _as_rng(rng)
    rest, faces, cells, spacing, aspect = _sheet(rng, max_verts, min_verts, aspect=aspect,
                                                 max_aspect=max_aspect, size=size, long_axis="y")
    geometry = ClothGeometry(rest, faces, kind="rectangular_sheet", spacing=np.asarray(spacing),
                             metadata={"cells": cells, "aspect": float(aspect), "pin": pin})
    geometry.pin_mask = _pin_pattern(geometry, pin)
    return geometry


def multi_layer_stack(rng=None, *, max_verts: int = 1200, min_verts: int = 150, layers: int | None = None,
                      gap: float | None = None, aspect: float | None = None, max_aspect: float = 3.0,
                      size: float | None = None, pin: str | None = None) -> ClothGeometry:
    """Two or three overlapping sheets stacked along ``+y`` in a single mesh with disjoint components.

    Consecutive layers are separated by ``gap`` (3 mm .. 15 mm by default), each layer has its own
    size and in-plane offset, and the whole stack is one ``Model`` so layer-layer contact is ordinary
    cloth self-contact.  Layers stay axis aligned so the per-layer pin patterns select whole edges.
    ``pin`` selects a natural pin pattern (``none``, ``edge``, ``corners``, ``top_layer``); ``None``
    draws one at random.
    """
    rng = _as_rng(rng)
    layers = int(rng.integers(2, 4)) if layers is None else int(layers)
    if layers not in (2, 3):
        raise ValueError(f"layers must be 2 or 3, got {layers}")
    gap = float(rng.uniform(*GAP_RANGE)) if gap is None else float(gap)
    if gap <= 0.0:
        raise ValueError(f"gap must be positive, got {gap}")
    budget = max(max_verts // layers, (_MIN_CELLS + 1) ** 2)
    per_layer = max(int(math.ceil(min_verts / layers)), (_MIN_CELLS + 1) ** 2)
    pin = _choice(rng, ("none", "edge", "corners", "top_layer")) if pin is None else pin

    rest_parts, face_parts, component_parts, spacings = [], [], [], []
    offset = 0
    for layer in range(layers):
        scale = 1.0 if size is not None else float(rng.uniform(0.7, 1.0))
        sheet, faces, _cells, spacing, _aspect = _sheet(
            rng, budget, per_layer, aspect=aspect, max_aspect=max_aspect,
            size=None if size is None else float(size) * scale, long_axis="x",
        )
        # Lay the sheet flat (normal +y) and stack along +y.  Swapping y and z is a reflection, so the
        # winding is reversed to keep the orientation consistent inside the component.  Layers stay
        # axis aligned (only offset and resized) so the per-layer pin patterns of the loading regimes
        # select whole edges instead of a single tilted vertex.
        flat = sheet[:, [0, 2, 1]]
        faces = faces[:, [0, 2, 1]]
        shift = np.array([rng.uniform(-0.15, 0.15), 0.0, rng.uniform(-0.15, 0.15)]) * float(np.ptp(sheet[:, 0]))
        placed = flat + shift + np.array([0.0, layer * gap, 0.0])
        rest_parts.append(placed)
        face_parts.append(faces + offset)
        component_parts.append(np.full(len(placed), layer, dtype=np.int64))
        spacings.append(spacing)
        offset += len(placed)
    rest = _centre(np.concatenate(rest_parts))
    faces = np.concatenate(face_parts)
    geometry = ClothGeometry(
        rest, faces, component=np.concatenate(component_parts), kind="multi_layer_stack",
        spacing=np.asarray(spacings[0]),
        metadata={"layers": layers, "gap": gap, "pin": pin, "normal_axis": 1},
    )
    geometry.pin_mask = _stack_pin_pattern(geometry, pin)
    return geometry


def folded_pleat_sheet(rng=None, *, max_verts: int = 1200, min_verts: int = 150, pleats: int | None = None,
                       panel_cells: int | None = None, fold_angle: float | None = None,
                       size: float | None = None, crease_rest: bool = False) -> ClothGeometry:
    """Accordion-pleated sheet: sharp creases parallel to ``y``, zig-zagging along ``x``.

    ``rest`` is the flat pattern (zero bending energy) and ``initial`` is the folded configuration with
    ``pleats`` panels of ``panel_cells`` cells each, folded by ``fold_angle`` degrees away from flat.
    Neighbouring pleats are separated by ``panel_length * sin(2 * fold_angle)``, so small panels with
    steep folds give tight creases and real self-proximity.  ``crease_rest=True`` puts the folded shape
    into ``rest`` as well (a pre-creased rest state).
    """
    rng = _as_rng(rng)
    max_verts = int(max_verts)
    if max_verts < (_MIN_CELLS + 1) ** 2:
        raise ValueError(f"max_verts must be at least {(_MIN_CELLS + 1) ** 2}, got {max_verts}")
    pleats = int(rng.integers(2, 7)) if pleats is None else int(pleats)
    panel_cells = int(rng.integers(2, 5)) if panel_cells is None else int(panel_cells)
    if pleats < 2 or panel_cells < 1:
        raise ValueError("pleats must be >= 2 and panel_cells >= 1")
    cells_x = pleats * panel_cells
    if cells_x + 1 > max_verts:
        panel_cells = max(1, (max_verts - 1) // pleats)
        cells_x = pleats * panel_cells
    low = max(int(min_verts), (_MIN_CELLS + 1) ** 2)
    target = _log_uniform(rng, min(low, max_verts), max_verts)
    cells_y = int(np.clip(round(target / (cells_x + 1)) - 1, _MIN_CELLS, max(_MIN_CELLS, max_verts // (cells_x + 1) - 1)))
    while (cells_x + 1) * (cells_y + 1) > max_verts and cells_y > _MIN_CELLS:
        cells_y -= 1
    cells_y = _grow_to_min(cells_x, cells_y, low, max_verts)
    panel_length = float(size) if size is not None else float(rng.uniform(0.02, 0.06))
    hx = panel_length / panel_cells
    hy = hx * float(rng.uniform(0.85, 1.15))
    angle = math.radians(float(rng.uniform(15.0, 80.0)) if fold_angle is None else float(fold_angle))
    if not 0.0 < angle < 0.5 * math.pi:
        raise ValueError(f"fold_angle must lie in (0, 90) degrees, got {math.degrees(angle)}")

    flat = _centre(_grid_positions(cells_x, cells_y, hx, hy))
    faces = _grid_faces(cells_x, cells_y)

    # Walk the lattice along x, alternating the slope of consecutive panels.  Segment ``i`` joins
    # column ``i - 1`` to column ``i`` and belongs to the panel of cell ``i - 1``.
    columns = cells_x + 1
    panel_of_segment = np.minimum((np.arange(columns) - 1) // panel_cells, pleats - 1)
    panel_of_segment[0] = 0
    angles = np.clip(angle * (1.0 + 0.15 * rng.uniform(-1.0, 1.0, size=pleats)),
                     math.radians(10.0), math.radians(80.0))
    direction_x = np.cos(angles)
    direction_z = np.where(np.arange(pleats) % 2 == 0, np.sin(angles), -np.sin(angles))
    step_x = hx * direction_x[panel_of_segment]
    step_z = hx * direction_z[panel_of_segment]
    step_x[0] = step_z[0] = 0.0
    path_x = np.cumsum(step_x)
    path_z = np.cumsum(step_z)
    folded = flat.copy()
    folded[:, 0] = np.repeat(path_x, cells_y + 1)
    folded[:, 2] = np.repeat(path_z, cells_y + 1)
    folded = _centre(folded, axes=(0, 2))

    return ClothGeometry(
        folded if crease_rest else flat, faces, initial=folded,
        kind="folded_pleat_sheet", spacing=np.asarray((hx, hy)),
        metadata={"pleats": pleats, "panel_cells": panel_cells, "fold_angle": math.degrees(angle),
                  "panel_length": panel_length, "cells": (cells_x, cells_y), "crease_rest": bool(crease_rest)},
    )


def cylindrical_sleeve_or_skirt(rng=None, *, max_verts: int = 1200, min_verts: int = 150,
                                variant: str | None = None, cells_around: int | None = None,
                                cells_axis: int | None = None, size: float | None = None) -> ClothGeometry:
    """Closed-loop tubular garment: a ``sleeve`` (cylinder) or a ``skirt`` (flared truncated cone).

    The mesh wraps around the axis (``y``, vertical), so every ring edge is shared by exactly two
    triangles and the garment has two boundary loops.  ``rest`` is the tubular shape itself: a closed
    loop has no flat rest state that keeps its wrap-around triangles non-degenerate.  Because NeDO's
    bending energy has no rest angle, the tube keeps a nonzero bending energy at rest and tends to
    flatten, which is the garment collapse this generator is meant to exercise.
    """
    rng = _as_rng(rng)
    variant = _choice(rng, ("sleeve", "skirt")) if variant is None else variant
    if variant not in ("sleeve", "skirt"):
        raise ValueError(f"unknown tubular variant: {variant!r}")
    max_verts = int(max_verts)
    low = max(int(min_verts), 24)
    target = _log_uniform(rng, min(low, max_verts), max_verts)
    around = int(np.clip(round(math.sqrt(target)), 8, 32)) if cells_around is None else int(cells_around)
    around = max(3, around)
    axis_cells = int(np.clip(round(target / around) - 1, _MIN_CELLS, max(_MIN_CELLS, max_verts // around - 1)))
    if cells_axis is not None:
        axis_cells = int(cells_axis)
    while around * (axis_cells + 1) > max_verts and axis_cells > _MIN_CELLS:
        axis_cells -= 1
    if around * (axis_cells + 1) > max_verts:
        raise ValueError(f"max_verts {max_verts} is too small for a tube with {around} cells around")
    axis_cells = _grow_to_min(around, axis_cells, low, max_verts, wrap_u=True)
    cell = float(size) if size is not None else float(rng.uniform(0.012, 0.03))
    if cell <= 0.0:
        raise ValueError("size must be positive")

    # Exact-chord radius: the ring chord equals the flat cell size, so the sleeve is isometric to its
    # flat pattern (zero stretching at rest) and only the bending term is excited.
    radius = cell / (2.0 * math.sin(math.pi / around))
    flare = 0.0 if variant == "sleeve" else float(rng.uniform(0.3, 1.2))
    rings = np.arange(axis_cells + 1)
    ring_radius = radius * (1.0 + flare * rings / max(axis_cells, 1))
    height = -cell * rings                                  # ring 0 is the top rim, the last ring the hem
    angles = 2.0 * math.pi * np.arange(around) / around
    cos, sin = np.cos(angles)[:, None], np.sin(angles)[:, None]
    radius_grid = np.broadcast_to(ring_radius[None, :], (around, axis_cells + 1))
    # Vertex id ``iu * (axis_cells + 1) + iv`` matches ``_grid_faces(..., wrap_u=True)``.
    rest = np.stack(
        (radius_grid * cos, np.tile(height, (around, 1)), radius_grid * sin), axis=-1,
    ).reshape(-1, 3)
    rest = _centre(rest)
    faces = _grid_faces(around, axis_cells, wrap_u=True)
    return ClothGeometry(
        rest, faces, kind="cylindrical_sleeve_or_skirt", spacing=np.asarray((cell, cell)),
        metadata={"variant": variant, "cells": (around, axis_cells), "radius": radius, "flare": flare},
    )


def stitched_panels(rng=None, *, max_verts: int = 1200, min_verts: int = 150, seam_gap: float | None = None,
                    stitch_stride: int | None = None, drop_fraction: float | None = None,
                    size: float | None = None, cells_x: int | None = None) -> ClothGeometry:
    """Two panels joined along a vertical seam by explicit ``stitch_edges`` pairs.

    Both panels share the seam column (same number of rows), so ``stitch_edges[s] = (a_i, b_i)`` joins
    panel A's seam vertex to panel B's seam vertex, row by row.  ``seam_gap`` is the rest distance
    across the seam (0 keeps the stitched vertices coincident, which is what the contact filter of
    ``ModelBuilder(stitches=...)`` expects); ``stitch_stride`` and ``drop_fraction`` thin the seam out
    to leave real openings.
    """
    rng = _as_rng(rng)
    max_verts = int(max_verts)
    minimum = 2 * (_MIN_CELLS + 1) ** 2
    if max_verts < minimum:
        raise ValueError(f"max_verts must be at least {minimum} for two stitched panels, got {max_verts}")
    seam_gap = float(rng.uniform(0.0, 0.004)) if seam_gap is None else float(seam_gap)
    if seam_gap < 0.0:
        raise ValueError("seam_gap must be non-negative")
    stitch_stride = int(rng.integers(1, 3)) if stitch_stride is None else int(stitch_stride)
    drop_fraction = float(rng.uniform(0.0, 0.35)) if drop_fraction is None else float(drop_fraction)
    if stitch_stride < 1 or not 0.0 <= drop_fraction < 1.0:
        raise ValueError("stitch_stride must be >= 1 and drop_fraction must lie in [0, 1)")

    low = max(int(min_verts), minimum)
    target = _log_uniform(rng, min(low, max_verts), max_verts)
    rows = max(_MIN_CELLS, int(round(math.sqrt(target / 2.0)) - 1))
    per_panel = max(_MIN_CELLS, int(round(target / (rows + 1) / 2.0)) - 1)
    cells_a = max(_MIN_CELLS, int(round(per_panel * float(rng.uniform(0.7, 1.3)))))
    cells_b = max(_MIN_CELLS, int(round(per_panel * float(rng.uniform(0.7, 1.3)))))
    if cells_x is not None:
        cells_a = cells_b = max(_MIN_CELLS, int(cells_x))
    while (cells_a + cells_b + 2) * (rows + 1) > max_verts:
        if cells_a >= cells_b and cells_a > _MIN_CELLS:
            cells_a -= 1
        elif cells_b > _MIN_CELLS:
            cells_b -= 1
        elif rows > _MIN_CELLS:
            rows -= 1
        else:
            raise ValueError(f"max_verts {max_verts} is too small for two stitched panels")
    while (cells_a + cells_b + 2) * (rows + 1) < low and (cells_a + cells_b + 2) * (rows + 2) <= max_verts:
        rows += 1

    height = float(size) if size is not None else _log_uniform(rng, 0.25, 0.8)
    cell = height / rows
    left = _grid_positions(cells_a, rows, cell, cell)
    left[:, 0] -= cells_a * cell + 0.5 * seam_gap
    left[:, 1] -= 0.5 * rows * cell
    right = _grid_positions(cells_b, rows, cell, cell)
    right[:, 0] += 0.5 * seam_gap
    right[:, 1] -= 0.5 * rows * cell

    rest = np.concatenate((left, right))
    faces = np.concatenate((_grid_faces(cells_a, rows), _grid_faces(cells_b, rows) + len(left)))
    component = np.concatenate((np.zeros(len(left), dtype=np.int64), np.ones(len(right), dtype=np.int64)))

    # Seam columns, row by row (the lattice id order is the ascending-y order).
    seam_left = cells_a * (rows + 1) + np.arange(rows + 1, dtype=np.int64)
    seam_right = len(left) + np.arange(rows + 1, dtype=np.int64)
    keep = np.arange(0, rows + 1, stitch_stride)
    if drop_fraction > 0.0 and len(keep) > 2:
        dropped = rng.uniform(size=len(keep)) < drop_fraction
        dropped[0] = dropped[-1] = False
        keep = keep[~dropped]
    stitch_edges = np.stack((seam_left[keep], seam_right[keep]), axis=1).astype(np.int64)

    return ClothGeometry(
        rest, faces, stitch_edges=stitch_edges, component=component, kind="stitched_panels",
        spacing=np.asarray((cell, cell)),
        metadata={"seam_gap": seam_gap, "cells": (cells_a, cells_b, rows), "stitch_stride": stitch_stride,
                  "drop_fraction": drop_fraction, "panels": 2, "height": height},
    )


_GEOMETRY_FUNCTIONS = {
    "rectangular_sheet": rectangular_sheet,
    "multi_layer_stack": multi_layer_stack,
    "folded_pleat_sheet": folded_pleat_sheet,
    "cylindrical_sleeve_or_skirt": cylindrical_sleeve_or_skirt,
    "stitched_panels": stitched_panels,
}


# ---------------------------------------------------------------------------------------------
# Stitches
# ---------------------------------------------------------------------------------------------

def stitch_edges_to_nedo(stitch_edges, device=None) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert ``(S, 2)`` vertex pairs into NeDO's ``(indices (S, 3) int64, ratios (S,))`` stitch layout.

    A pair ``(i, j)`` becomes the triple ``(i, j, j)`` with ratio ``0``, i.e. vertex ``i`` is stitched to
    vertex ``j``; :class:`nedo.energy.stitch.StitchEnergy` then evaluates exactly the pair spring used
    here, and :func:`nedo.collision.topology.stitch_contact_filter_keys` merges the stitched vertices
    into one group so the seam does not self-collide.
    """
    edges = torch.as_tensor(stitch_edges, dtype=torch.long, device=device).reshape(-1, 2)
    indices = torch.stack((edges[:, 0], edges[:, 1], edges[:, 1]), dim=1).contiguous()
    ratios = torch.zeros(len(edges), dtype=torch.float32, device=edges.device)
    return indices, ratios


def _stitch_inputs(x: torch.Tensor, stitch_edges, k_stitch: float):
    if not isinstance(x, torch.Tensor):
        x = torch.as_tensor(x)
    if x.ndim != 2 or x.shape[1] != 3:
        raise ValueError(f"x must have shape (V, 3), got {tuple(x.shape)}")
    edges = torch.as_tensor(stitch_edges, dtype=torch.long, device=x.device).reshape(-1, 2)
    if len(edges) and (int(edges.min()) < 0 or int(edges.max()) >= len(x)):
        raise ValueError("stitch indices out of range")
    if (edges[:, 0] == edges[:, 1]).any():
        raise ValueError("a stitch must join two distinct vertices")
    return x, edges, float(k_stitch)


def stitch_energy(x, stitch_edges, k_stitch: float) -> torch.Tensor:
    """``0.5 * k * sum_s ||x_i - x_j||^2`` of the zero-rest-length stitch springs (scalar tensor)."""
    x, edges, k = _stitch_inputs(x, stitch_edges, k_stitch)
    if len(edges) == 0 or k == 0.0:
        return x.new_zeros(())
    gap = x[edges[:, 0]] - x[edges[:, 1]]
    return 0.5 * k * (gap * gap).sum()


def stitch_gradient(x, stitch_edges, k_stitch: float) -> torch.Tensor:
    """Gradient ``(V, 3)`` of :func:`stitch_energy` with respect to ``x``."""
    x, edges, k = _stitch_inputs(x, stitch_edges, k_stitch)
    gradient = torch.zeros_like(x)
    if len(edges) == 0 or k == 0.0:
        return gradient
    force = k * (x[edges[:, 0]] - x[edges[:, 1]])
    gradient.index_add_(0, edges[:, 0], force)
    gradient.index_add_(0, edges[:, 1], -force)
    return gradient


def stitch_hess6(x, stitch_edges, k_stitch: float) -> torch.Tensor:
    """Vertex block-diagonal Hessian ``(V, 6)`` packed ``(xx, yy, zz, xy, xz, yz)``.

    Every vertex incident to ``n`` stitches receives ``n * k * I``; the remaining blocks are zero.  The
    blocks are therefore positive semi-definite everywhere and strictly positive definite (in the 3x3
    block sense) on every stitched vertex whenever ``k > 0``.
    """
    x, edges, k = _stitch_inputs(x, stitch_edges, k_stitch)
    hess6 = x.new_zeros((len(x), 6))
    if len(edges) == 0 or k == 0.0:
        return hess6
    per_vertex = x.new_zeros(len(x))
    ones = torch.full((len(edges),), k, dtype=x.dtype, device=x.device)
    per_vertex.index_add_(0, edges[:, 0], ones)
    per_vertex.index_add_(0, edges[:, 1], ones)
    hess6[:, 0] = per_vertex
    hess6[:, 1] = per_vertex
    hess6[:, 2] = per_vertex
    return hess6


def stitch_energy_grad_hess6(x, stitch_edges, k_stitch: float):
    """``(energy, gradient (V, 3), hess6 (V, 6))`` of the stitch springs, in one pass.

    The packing of ``hess6`` matches :func:`nedo.energy.cloth_hessian.cloth_block_hessian6`, so the two
    add directly: ``cloth_block_hessian6(...)[0] + stitch_hess6(x, stitch_edges, k)``.
    """
    x, edges, k = _stitch_inputs(x, stitch_edges, k_stitch)
    gradient = stitch_gradient(x, edges, k)
    energy = stitch_energy(x, edges, k)
    return energy, gradient, stitch_hess6(x, edges, k)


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
        component = geometry.component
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
    component = geometry.component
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
    if len(geometry.stitch_edges):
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

    def to(self, device, dtype=None) -> "ProceduralClothSample":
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
