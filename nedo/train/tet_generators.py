"""Procedural 3D tetrahedral meshes, heterogeneous material fields, and loading regimes.

Every generator follows the conventions of :class:`nedo.model.TetModelBuilder`:

* ``tets`` is ``(T, 4) int64`` and each rest tetrahedron has strictly positive volume
  ``det[x1 - x0, x2 - x0, x3 - x0] / 6`` (edge vectors as columns of ``D_m``);
* no orphan vertices: every vertex belongs to at least one tetrahedron;
* positions are ``(V, 3)`` float32 tensors and per-tet fields are ``(T,)`` float32 tensors.

Geometry is built with NumPy in float64 and validated before conversion, so any sample can be
fed straight into ``TetModelBuilder``.  All randomness flows through a ``np.random.Generator``
(a seed, a NumPy generator, or a ``torch.Generator``), which makes every sample reproducible.

Geometry generators: ``cuboid_beam``, ``l_bracket``, ``hollow_shell_box``,
``deformed_ellipsoid_or_sphere``, ``irregular_sliver_mesh``.  Material patterns: ``uniform``,
``layered_bands``, ``stiff_core_soft_skin``, ``random_blocks_or_smooth``.  Loading regimes:
``cantilever_gravity``, ``drop_impact``, ``compression_or_twist``, ``collapse_recovery``.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np
import torch

from ..config import PhysicsConfig, TetMaterial
from ..model import Model, TetModelBuilder

__all__ = [
    "DEFAULT_DT_CHOICES", "GEOMETRY_KINDS", "LOADING_REGIMES", "MATERIAL_PATTERNS",
    "LoadingState", "MaterialField", "MeshGeometry", "ProceduralTetSample", "TetCurriculumSampler",
    "apply_loading_regime", "build_crucible_tet_benchmarks", "cuboid_beam",
    "deformed_ellipsoid_or_sphere", "generate_tet_sample", "hollow_shell_box", "irregular_sliver_mesh",
    "l_bracket", "lame_parameters", "material_field", "orient_tets", "tet_volumes", "validate_mesh",
]

GEOMETRY_KINDS = ("cuboid_beam", "l_bracket", "hollow_shell_box", "deformed_ellipsoid_or_sphere",
                  "irregular_sliver_mesh")
MATERIAL_PATTERNS = ("uniform", "layered_bands", "stiff_core_soft_skin", "random_blocks_or_smooth")
LOADING_REGIMES = ("cantilever_gravity", "drop_impact", "compression_or_twist", "collapse_recovery")
DEFAULT_DT_CHOICES = (1 / 300, 1 / 120, 1 / 60, 1 / 30)

# Winding of TetModelBuilder's boundary faces; only the vertex sets matter here.
_OUTWARD_FACES = np.array([[0, 2, 1], [0, 3, 2], [0, 1, 3], [1, 2, 3]])
# Kuhn (Freudenthal) split: six tets per cell sharing the main diagonal, conforming across faces.
_KUHN_ORDERS = ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))
_BEAM_VARIANTS = ("cantilever", "hanging", "free_block", "two_end")
_BRACKET_MOUNTS = ("wall", "top", "foot")
_SHELL_VARIANTS = ("closed_box", "open_cup", "tube")
_BALL_KINDS = ("sphere", "ellipsoid")


# ---------------------------------------------------------------------------------------------
# Mesh helpers
# ---------------------------------------------------------------------------------------------

def tet_volumes(rest, tets) -> np.ndarray:
    """Signed rest volumes ``(T,)`` with the TetModelBuilder convention (edge vectors as columns)."""
    corners = np.asarray(rest, dtype=np.float64)[np.asarray(tets, dtype=np.int64)]
    first = corners[:, 1] - corners[:, 0]
    second = corners[:, 2] - corners[:, 0]
    third = corners[:, 3] - corners[:, 0]
    cross = np.empty_like(second)
    cross[:, 0] = second[:, 1] * third[:, 2] - second[:, 2] * third[:, 1]
    cross[:, 1] = second[:, 2] * third[:, 0] - second[:, 0] * third[:, 2]
    cross[:, 2] = second[:, 0] * third[:, 1] - second[:, 1] * third[:, 0]
    return np.einsum("ij,ij->i", first, cross) / 6.0


def orient_tets(rest, tets) -> np.ndarray:
    """Swap corners 1 and 2 of negatively oriented tets so every rest volume is positive."""
    tets = np.array(tets, dtype=np.int64, copy=True)
    flip = tet_volumes(rest, tets) < 0
    tets[flip] = tets[flip][:, [0, 2, 1, 3]]
    return tets


def validate_mesh(rest, tets) -> None:
    """Raise ``ValueError`` unless every tet has strictly positive rest volume and no vertex is orphaned."""
    rest = np.asarray(rest, dtype=np.float64)
    tets = np.asarray(tets, dtype=np.int64)
    if tets.ndim != 2 or tets.shape[1] != 4 or len(tets) == 0:
        raise ValueError(f"tets must have shape (T, 4) with T > 0, got {tets.shape}")
    volumes = tet_volumes(rest, tets)
    if not np.all(np.isfinite(volumes)) or volumes.min() <= 0.0:
        raise ValueError(f"rest tetrahedra must have strictly positive volume (min {volumes.min()!r})")
    if tets.min() < 0 or tets.max() >= len(rest):
        raise ValueError("tet indices out of range")
    used = np.zeros(len(rest), dtype=bool)
    used[tets] = True
    if not used.all():
        raise ValueError(f"{int((~used).sum())} orphan vertices")


def lame_parameters(young, poisson):
    """Lame parameters ``mu = E / (2 (1 + nu))`` and ``lam = E nu / ((1 + nu) (1 - 2 nu))``."""
    young = np.asarray(young, dtype=np.float64)
    poisson = np.asarray(poisson, dtype=np.float64)
    mu = young / (2.0 * (1.0 + poisson))
    lam = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    return mu, lam


@dataclass
class MeshGeometry:
    """Validated NumPy tet mesh plus the pin/face metadata the loading regimes rely on."""

    rest: np.ndarray                      # (V, 3) float64
    tets: np.ndarray                      # (T, 4) int64 with strictly positive rest volume
    pin_mask: np.ndarray                  # (V,) bool, natural pins of the shape (may be all False)
    kind: str
    long_axis: int = 0                    # loading axis for compression/twist and default band axis
    pin_axis: int = 1                     # face pinned by ``cantilever_gravity`` when the shape has no pins
    pin_side: str = "max"
    face_tol: float = 1e-6                # relative extent tolerance used to recognise a face
    spacing: np.ndarray = field(default_factory=lambda: np.ones(3))
    cells: tuple[int, int, int] | None = None
    grid_index: np.ndarray | None = None  # (V, 3) integer lattice coordinates for structured meshes

    def __post_init__(self):
        self.rest = np.ascontiguousarray(self.rest, dtype=np.float64)
        self.tets = np.ascontiguousarray(self.tets, dtype=np.int64)
        self.pin_mask = np.ascontiguousarray(self.pin_mask, dtype=bool)
        self.spacing = np.asarray(self.spacing, dtype=np.float64)
        validate_mesh(self.rest, self.tets)

    @property
    def volumes(self) -> np.ndarray:
        return tet_volumes(self.rest, self.tets)

    @property
    def centroids(self) -> np.ndarray:
        return self.rest[self.tets].mean(1)


def _choice(rng: np.random.Generator, options: Sequence) -> object:
    return options[int(rng.integers(len(options)))]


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


def _axis_coordinates(count: int, size: float, grading: float = 0.0) -> np.ndarray:
    """``count + 1`` monotone node coordinates; ``grading`` in (-1, 1) tapers the cell widths linearly."""
    widths = np.full(count, size, dtype=np.float64)
    if grading:
        widths *= 1.0 + grading * (np.arange(count) + 0.5) / count
    return np.concatenate(([0.0], np.cumsum(widths)))


def _structured_grid(axes: Sequence[np.ndarray]):
    """Vertex ids shaped like the lattice, rest positions ``(V, 3)``, and lattice coordinates ``(V, 3)``."""
    gx, gy, gz = np.meshgrid(*[np.arange(len(a)) for a in axes], indexing="ij")
    ids = np.arange(gx.size, dtype=np.int64).reshape(gx.shape)
    rest = np.stack((axes[0][gx], axes[1][gy], axes[2][gz]), axis=-1).reshape(-1, 3)
    grid_index = np.stack((gx, gy, gz), axis=-1).reshape(-1, 3)
    return ids, rest, grid_index


def _cell_grid(cells: Sequence[int]) -> np.ndarray:
    cx, cy, cz = np.meshgrid(*[np.arange(n) for n in cells], indexing="ij")
    return np.stack((cx, cy, cz), axis=-1).reshape(-1, 3)


def _kuhn_tets(ids: np.ndarray, cells: np.ndarray, directions: np.ndarray | None = None) -> np.ndarray:
    """Kuhn-split each cell into six tets that share its main diagonal (see ``examples/scenes.py``).

    ``directions`` gives the diagonal sign per cell (default ``(+1, +1, +1)`` everywhere).  Splits
    stay conforming across faces whenever each sign depends only on the cell coordinate along its
    own axis, because a face perpendicular to one axis is cut along the diagonal given by the other
    two signs.
    """
    count = len(cells)
    if directions is None:
        start = cells
        steps = [np.ones(count, dtype=np.int64)] * 3
    else:
        directions = np.asarray(directions, dtype=np.int64).reshape(count, 3)
        start = cells + (directions < 0)
        steps = [directions[:, axis] for axis in range(3)]
    out = np.empty((6 * count, 4), dtype=np.int64)
    for k, order in enumerate(_KUHN_ORDERS):
        corner = start
        columns = [ids[corner[:, 0], corner[:, 1], corner[:, 2]]]
        for axis in order:
            corner = corner.copy()
            corner[:, axis] += steps[axis]
            columns.append(ids[corner[:, 0], corner[:, 1], corner[:, 2]])
        out[k * count:(k + 1) * count] = np.stack(columns, axis=1)
    return out


def _compact(rest: np.ndarray, tets: np.ndarray, *per_vertex: np.ndarray):
    """Drop vertices no tet references and re-index; vertex order is preserved."""
    used, inverse = np.unique(tets.ravel(), return_inverse=True)
    compacted = inverse.reshape(-1, 4).astype(np.int64)
    return rest[used], compacted, *[array[used] for array in per_vertex]


def _voxel_mesh(keep: np.ndarray, spacing: np.ndarray, kind: str) -> MeshGeometry:
    """Kuhn-split the kept voxels of a structured lattice and compact unused lattice nodes."""
    cells = tuple(int(n) for n in keep.shape)
    axes = [np.arange(n + 1) * s for n, s in zip(cells, spacing)]
    ids, rest, grid_index = _structured_grid(axes)
    inside = _cell_grid(cells)[keep.ravel()]
    tets = orient_tets(rest, _kuhn_tets(ids, inside))
    rest, tets, grid_index = _compact(rest, tets, grid_index)
    return MeshGeometry(rest, tets, np.zeros(len(rest), dtype=bool), kind,
                        spacing=np.asarray(spacing, dtype=np.float64), cells=cells, grid_index=grid_index)


def _face_mask(rest: np.ndarray, axis: int, side: str, tol: float) -> np.ndarray:
    coordinate = rest[:, axis]
    low, high = coordinate.min(), coordinate.max()
    extent = max(float(high - low), 1e-12)
    if side == "max":
        return coordinate >= high - tol * extent
    return coordinate <= low + tol * extent


def _face_table(tets: np.ndarray, num_verts: int):
    """Boundary-face mask, tet pairs sharing a face, and the face list (sorted vertex triples).

    One argsort over face keys yields both: a face is on the boundary when its key has no neighbour
    in the sorted order, and consecutive equal keys are the two tets sharing an interior face.
    """
    faces = np.sort(tets[:, _OUTWARD_FACES].reshape(-1, 3), axis=1)
    keys = (faces[:, 0] * num_verts + faces[:, 1]) * num_verts + faces[:, 2]
    order = np.argsort(keys)
    sorted_keys = keys[order]
    sorted_tets = np.repeat(np.arange(len(tets)), 4)[order]
    duplicates = sorted_keys[1:] == sorted_keys[:-1]
    single = np.ones(len(keys), dtype=bool)
    single[:-1] &= ~duplicates
    single[1:] &= ~duplicates
    boundary = np.empty(len(keys), dtype=bool)
    boundary[order] = single
    adjacency = np.stack((sorted_tets[:-1][duplicates], sorted_tets[1:][duplicates]), axis=1).reshape(-1, 2)
    return boundary, adjacency, faces


def _boundary_vertices(tets: np.ndarray, num_verts: int) -> np.ndarray:
    boundary, _adjacency, faces = _face_table(tets, num_verts)
    mask = np.zeros(num_verts, dtype=bool)
    mask[faces[boundary].ravel()] = True
    return mask


def _tet_depth(tets: np.ndarray, num_verts: int) -> np.ndarray:
    """Cell layers between each tet's cell and the nearest boundary face (0 for surface cells).

    Kuhn meshes carry six tets per cell in contiguous blocks, so the BFS runs over cells linked
    by shared interior faces and the cell depth is mapped back onto its tets.
    """
    boundary, adjacency, _faces = _face_table(tets, num_verts)
    count = len(tets)
    if count % 6:
        raise ValueError("expected six tets per cell")
    cells = np.arange(count) % (count // 6)
    between = cells[adjacency[:, 0]] != cells[adjacency[:, 1]]
    links = cells[adjacency[between]]
    depth = np.full(count // 6, -1, dtype=np.int64)
    depth[cells[np.repeat(np.arange(count), 4)[boundary]]] = 0
    first, second = links[:, 0], links[:, 1]
    level = 0
    while True:
        frontier = depth == level
        if not frontier.any():
            break
        neighbors = np.concatenate((second[frontier[first]], first[frontier[second]]))
        neighbors = neighbors[depth[neighbors] < 0]
        if neighbors.size == 0:
            break
        depth[neighbors] = level + 1
        level += 1
    return depth[cells]


def _mean_incident_edge_length(rest: np.ndarray, tets: np.ndarray) -> np.ndarray:
    corners = rest[tets]
    rows, columns = np.triu_indices(4, 1)
    lengths = np.linalg.norm(corners[:, rows] - corners[:, columns], axis=2)      # (T, 6)
    ends = tets[:, [rows, columns]].reshape(-1)                                     # (T, 6, 2) flattened
    sums = np.bincount(ends, weights=np.repeat(lengths, 2, axis=1).ravel(), minlength=len(rest))
    counts = np.bincount(ends, minlength=len(rest))
    return sums / np.maximum(counts, 1)


def _random_spacing(rng: np.random.Generator, cell=None, aspect_range=(0.6, 1.7)) -> np.ndarray:
    if cell is not None:
        return np.broadcast_to(np.asarray(cell, dtype=np.float64), (3,)).copy()
    base = rng.uniform(0.05, 0.12)
    aspect = rng.uniform(aspect_range[0], aspect_range[1], 3)
    return base * aspect / aspect.mean()


def _random_tilt(rng: np.random.Generator, degrees: float) -> np.ndarray:
    axis = np.array([rng.normal(), 0.0, rng.normal()])
    axis /= np.linalg.norm(axis)
    angle = math.radians(degrees)
    skew = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) + math.sin(angle) * skew + (1.0 - math.cos(angle)) * (skew @ skew)


def _random_unit_vector(rng: np.random.Generator) -> np.ndarray:
    vector = rng.normal(size=3)
    return vector / np.linalg.norm(vector)


def rotate_about_axis(points: np.ndarray, axis: int, center: np.ndarray, angle: float) -> np.ndarray:
    first_axis, second_axis = [a for a in range(3) if a != axis]
    relative = points - center
    rotated = points.copy()
    rotated[:, first_axis] = center[first_axis] + math.cos(angle) * relative[:, first_axis] - math.sin(angle) * relative[:, second_axis]
    rotated[:, second_axis] = center[second_axis] + math.sin(angle) * relative[:, first_axis] + math.cos(angle) * relative[:, second_axis]
    return rotated


# ---------------------------------------------------------------------------------------------
# Geometry generators
# ---------------------------------------------------------------------------------------------

def cuboid_beam(rng=None, *, max_verts: int = 2500, variant: str | None = None, cells=None, cell=None,
                grading: float | None = None) -> MeshGeometry:
    """Kuhn-split cuboid with six tets per cell.

    Variants: ``cantilever`` (pinned at the x-min face), ``hanging`` (vertical, pinned at the top),
    ``free_block`` (unpinned), and ``two_end`` (both x faces pinned for compression/twist).
    ``cells`` fixes the cell counts, ``cell`` the spacing (scalar or per axis), ``grading`` in (-1, 1)
    tapers the cell widths along the long axis.
    """
    rng = _as_rng(rng)
    variant = variant or _choice(rng, _BEAM_VARIANTS)
    if variant not in _BEAM_VARIANTS:
        raise ValueError(f"unknown cuboid_beam variant: {variant!r}")
    long_axis = {"cantilever": 0, "two_end": 0, "hanging": 1}.get(variant)
    random_cells = cells is None
    if cells is None:
        for _ in range(64):
            candidate = [int(rng.integers(3, 13)) for _ in range(3)] if long_axis is None else \
                [int(rng.integers(2, 7)) for _ in range(3)]
            if long_axis is not None:
                candidate[long_axis] = int(rng.integers(8, 29))
            if math.prod(c + 1 for c in candidate) <= max_verts:
                break
        else:
            side = max(2, round(max_verts ** (1.0 / 3.0)) - 1)
            candidate = [side, side, side]
        cells = tuple(candidate)
    cells = tuple(int(c) for c in cells)
    if long_axis is None:
        long_axis = int(np.argmax(cells))
    spacing = _random_spacing(rng, cell)
    taper = (rng.uniform(-0.4, 0.4) if random_cells else 0.0) if grading is None else float(grading)

    axes = [_axis_coordinates(n, s, taper if i == long_axis else 0.0) for i, (n, s) in enumerate(zip(cells, spacing))]
    ids, rest, grid_index = _structured_grid(axes)
    tets = orient_tets(rest, _kuhn_tets(ids, _cell_grid(cells)))
    rest, tets, grid_index = _compact(rest, tets, grid_index)
    lattice = grid_index.T
    if variant == "cantilever":
        pins, pin_axis, pin_side = lattice[0] == 0, 0, "min"
    elif variant == "hanging":
        pins, pin_axis, pin_side = lattice[1] == cells[1], 1, "max"
    elif variant == "two_end":
        pins, pin_axis, pin_side = (lattice[0] == 0) | (lattice[0] == cells[0]), 0, "min"
    else:
        pins, pin_axis, pin_side = np.zeros(len(rest), dtype=bool), 1, "max"
    return MeshGeometry(rest, tets, pins, "cuboid_beam", long_axis=int(long_axis), pin_axis=pin_axis,
                        pin_side=pin_side, spacing=spacing, cells=cells, grid_index=grid_index)


def l_bracket(rng=None, *, max_verts: int = 2500, mount: str | None = None, cells=None, thickness=None,
              cell=None) -> MeshGeometry:
    """L-shaped voxel-carved Kuhn mesh: a vertical leg (x < thickness) joined to a horizontal leg (y < thickness).

    The re-entrant corner concentrates stress when the overhanging leg bends under gravity.
    ``mount`` picks the pinned part of the vertical leg: ``wall`` (x-min face), ``top`` (hanging),
    or ``foot`` (the leg's bottom patch).  ``long_axis`` is x, the overhang direction.
    """
    rng = _as_rng(rng)
    mount = mount or _choice(rng, _BRACKET_MOUNTS)
    if mount not in _BRACKET_MOUNTS:
        raise ValueError(f"unknown l_bracket mount: {mount!r}")
    if cells is None:
        for _ in range(64):
            candidate = [int(rng.integers(5, 14)), int(rng.integers(5, 14)), int(rng.integers(2, 6))]
            if math.prod(c + 1 for c in candidate) <= max_verts:
                break
        else:
            candidate = [4, 4, 2]
        cells = tuple(candidate)
    cells = tuple(int(c) for c in cells)
    limit = min(cells[:2]) - 2
    if thickness is None:
        thickness = int(np.clip(round(rng.uniform(0.25, 0.45) * max(cells[:2])), 2, limit))
    thickness = int(thickness)
    if not 2 <= thickness <= limit:
        raise ValueError(f"thickness must lie in [2, {limit}] for cells {cells}, got {thickness}")
    spacing = _random_spacing(rng, cell)
    ix, iy, _iz = np.meshgrid(*[np.arange(n) for n in cells], indexing="ij")
    keep = (ix < thickness) | (iy < thickness)
    mesh = _voxel_mesh(keep, spacing, "l_bracket")
    lattice = mesh.grid_index.T
    if mount == "wall":
        pins, pin_axis, pin_side = lattice[0] == 0, 0, "min"
    elif mount == "top":
        pins, pin_axis, pin_side = lattice[1] == cells[1], 1, "max"
    else:
        pins, pin_axis, pin_side = (lattice[0] == 0) & (lattice[1] == 0), 0, "min"
    return replace(mesh, pin_mask=pins, long_axis=0, pin_axis=pin_axis, pin_side=pin_side)


def hollow_shell_box(rng=None, *, max_verts: int = 2500, variant: str | None = None, axis: int = 1,
                     cells=None, wall=None, cell=None) -> MeshGeometry:
    """Thick-walled hollow box carved from a voxel grid: thin volumetric walls that invite locking.

    Variants: ``closed_box`` (six walls), ``open_cup`` (no lid), ``tube`` (walls only across ``axis``).
    ``wall`` is the wall thickness in cells.  Boxes stand on their bottom face; tubes are pinned at
    the ``axis``-min rim.  ``long_axis`` is ``axis`` for tubes and y otherwise.
    """
    rng = _as_rng(rng)
    variant = variant or _choice(rng, _SHELL_VARIANTS)
    if variant not in _SHELL_VARIANTS:
        raise ValueError(f"unknown hollow_shell_box variant: {variant!r}")
    axis = int(axis)
    if cells is None:
        for _ in range(64):
            candidate = [int(rng.integers(3, 12)) for _ in range(3)]
            if variant == "tube":
                candidate[axis] = int(rng.integers(4, 16))
            if math.prod(c + 1 for c in candidate) <= max_verts:
                break
        else:
            candidate = [3, 3, 3]
        cells = tuple(candidate)
    cells = tuple(int(c) for c in cells)
    wall = int(rng.integers(1, 3)) if wall is None else int(wall)
    ix, iy, iz = np.meshgrid(*[np.arange(n) for n in cells], indexing="ij")
    slabs = [ix, cells[0] - 1 - ix, iy, cells[1] - 1 - iy, iz, cells[2] - 1 - iz]
    if variant == "closed_box":
        distances = slabs
    elif variant == "open_cup":
        distances = [slabs[0], slabs[1], slabs[2], slabs[4], slabs[5]]
    else:
        distances = [slab for k, slab in enumerate(slabs) if k // 2 != axis]
    limit = min(int(slab.max()) + 1 for slab in distances) // 2
    wall = int(np.clip(wall, 1, max(1, limit)))
    keep = np.minimum.reduce([np.asarray(slab) for slab in distances]) < wall
    spacing = _random_spacing(rng, cell)
    mesh = _voxel_mesh(keep, spacing, "hollow_shell_box")
    lattice = mesh.grid_index.T
    if variant == "tube":
        pins, pin_axis, pin_side, long_axis = lattice[axis] == 0, axis, "min", axis
    else:
        pins, pin_axis, pin_side, long_axis = lattice[1] == 0, 1, "min", 1
    return replace(mesh, pin_mask=pins, long_axis=long_axis, pin_axis=pin_axis, pin_side=pin_side)


def _cube_to_ball(points: np.ndarray) -> np.ndarray:
    """Radial cubed-sphere map ``f(u) = u * |u|_inf / |u|_2`` from the unit cube onto the unit ball.

    ``f`` is homogeneous of degree one with Jacobian determinant ``(|u|_inf / |u|_2)^3`` in
    ``[1 / (3 sqrt 3), 1]``, so it is an orientation-preserving homeomorphism and no tetrahedron
    can flip under it.
    """
    radius = np.linalg.norm(points, axis=1)
    scale = np.divide(np.abs(points).max(axis=1), radius, out=np.ones_like(radius), where=radius > 0)
    return points * scale[:, None]


def deformed_ellipsoid_or_sphere(rng=None, *, max_verts: int = 2500, resolution: int | None = None,
                                 radii=None, kind: str | None = None) -> MeshGeometry:
    """Subdivided cube mapped smoothly onto a ball (``sphere``) or tri-axial ``ellipsoid``.

    Each cell's Kuhn diagonal points away from the cube center, so the split is conforming, every
    corner cell is cut radially, and each tet lies inside one smooth region of the map (the map's
    creases are the octant boundaries and the planes through the cube's main diagonals).  The
    Jacobian of the map is bounded below, so the tets keep their orientation and a healthy share of
    their volume; a blend toward the identity is kept as a safety backoff and is never needed.
    """
    rng = _as_rng(rng)
    kind = kind or _choice(rng, _BALL_KINDS)
    if kind not in _BALL_KINDS:
        raise ValueError(f"unknown deformed_ellipsoid_or_sphere kind: {kind!r}")
    largest = max(2, int(math.floor(max_verts ** (1.0 / 3.0) + 1e-9)) - 1)
    if resolution is None:
        resolution = int(rng.integers(max(2, min(4, largest)), largest + 1))
    resolution = int(resolution)
    if resolution < 2 or (resolution + 1) ** 3 > max_verts:
        raise ValueError(f"resolution {resolution} is below 2 or exceeds max_verts {max_verts}")
    if radii is None:
        base = rng.uniform(0.1, 0.3)
        radii = (base, base, base) if kind == "sphere" else base * rng.uniform(0.55, 1.6, 3)
    radii = np.broadcast_to(np.asarray(radii, dtype=np.float64), (3,)).copy()
    if np.any(radii <= 0):
        raise ValueError("radii must be positive")

    cube_axis = np.linspace(-1.0, 1.0, resolution + 1)
    ids, cube, grid_index = _structured_grid([cube_axis] * 3)
    cells = _cell_grid((resolution,) * 3)
    centers = (cells + 0.5) / resolution * 2.0 - 1.0
    directions = np.where(centers >= 0.0, 1, -1)
    tets = _kuhn_tets(ids, cells, directions)
    signs = np.sign(tet_volumes(cube, tets))
    rest = volumes = None
    for blend in (1.0, 0.5, 0.25, 0.0):
        candidate = (1.0 - blend) * cube + blend * _cube_to_ball(cube)
        volumes = tet_volumes(candidate, tets)
        if np.array_equal(np.sign(volumes), signs):
            rest = candidate
            break
    rest = rest * radii
    tets = tets.copy()
    flip = volumes < 0
    tets[flip] = tets[flip][:, [0, 2, 1, 3]]
    pins = np.zeros(len(rest), dtype=bool)
    return MeshGeometry(rest, tets, pins, "deformed_ellipsoid_or_sphere", long_axis=int(np.argmax(radii)),
                        pin_axis=1, pin_side="max", face_tol=0.12, spacing=radii * 2.0 / resolution,
                        cells=(resolution,) * 3, grid_index=grid_index)


def irregular_sliver_mesh(rng=None, *, max_verts: int = 2500, base: str | None = None, base_kwargs=None,
                          jitter: float | None = None, aspect: float | None = None,
                          min_volume_fraction: float = 1e-3) -> MeshGeometry:
    """Any other geometry with jittered interior nodes and anisotropic axis scaling.

    Interior vertices move by at most ``jitter`` times their mean incident edge length; the
    displacement is halved until every tet keeps at least ``min_volume_fraction`` of the mean
    volume (falling back to no jitter).  One axis is then compressed by ``aspect`` to produce
    high-aspect-ratio tets, which preserves positivity.  Pin and face metadata are inherited.
    """
    rng = _as_rng(rng)
    base = base or _choice(rng, GEOMETRY_KINDS[:4])
    if base not in GEOMETRY_KINDS[:4]:
        raise ValueError(f"sliver base must be one of {GEOMETRY_KINDS[:4]}, got {base!r}")
    mesh = _GEOMETRY_FUNCTIONS[base](rng, max_verts=max_verts, **(base_kwargs or {}))
    rest, tets = mesh.rest, mesh.tets
    interior = ~_boundary_vertices(tets, len(rest))
    strength = rng.uniform(0.15, 0.45) if jitter is None else float(jitter)
    displacement = rng.standard_normal(rest.shape) * (strength * _mean_incident_edge_length(rest, tets))[:, None]
    candidate = rest
    scale = 1.0
    for _ in range(12):
        trial = rest.copy()
        trial[interior] += scale * displacement[interior]
        volumes = tet_volumes(trial, tets)
        if volumes.min() >= min_volume_fraction * volumes.mean():
            candidate = trial
            break
        scale *= 0.5
    aspect = 10 ** rng.uniform(0.3, 1.3) if aspect is None else float(aspect)
    if aspect < 1.0:
        raise ValueError("aspect must be at least 1")
    scaling = np.ones(3)
    scaling[int(rng.integers(3))] = 1.0 / aspect
    candidate = candidate * scaling
    return replace(mesh, rest=candidate, kind="irregular_sliver_mesh", spacing=mesh.spacing * scaling)


_GEOMETRY_FUNCTIONS = {
    "cuboid_beam": cuboid_beam,
    "l_bracket": l_bracket,
    "hollow_shell_box": hollow_shell_box,
    "deformed_ellipsoid_or_sphere": deformed_ellipsoid_or_sphere,
    "irregular_sliver_mesh": irregular_sliver_mesh,
}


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
    depth = _tet_depth(mesh.tets, len(mesh.rest))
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
        if mesh.grid_index is not None:
            # Structured meshes band by lattice cell, so a band never splits the tets of one cell.
            cell = mesh.grid_index[mesh.tets].min(axis=1)[:, axis]
            index = (cell * bands) // max(int(mesh.cells[axis]), 1)
        else:
            coordinate = mesh.centroids[:, axis]
            edges = np.linspace(coordinate.min(), coordinate.max(), bands + 1)
            index = np.clip(np.searchsorted(edges, coordinate, side="right") - 1, 0, bands - 1)
        stiffness_field = density_field = (index % 2).astype(np.float64)
    elif pattern == "stiff_core_soft_skin":
        stiffness_field = density_field = _core_mask(mesh, skin_depth).astype(np.float64)
    else:
        variant = variant or _choice(rng, ("smooth", "blocks", "blend"))
        stiffness_field = _random_field(mesh.centroids, rng, variant)
        density_field = _random_field(mesh.centroids, rng, variant) if mass_ratio > 1.0 else soft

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
        positions[:, 1] += height - positions[:, 1].min()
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
        young_low, young_high = self._opened(tuple(reversed(self.young_range)), d)[::-1]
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
    specs = {}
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
