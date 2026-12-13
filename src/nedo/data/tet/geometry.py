"""Procedural 3D tetrahedral mesh geometries and mesh validation helpers."""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np
import torch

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
    rest = np.asarray(rest, dtype=np.float64)
    tets = np.asarray(tets, dtype=np.int64)
    p0 = rest[tets[:, 0]]
    first = rest[tets[:, 1]] - p0
    second = rest[tets[:, 2]] - p0
    third = rest[tets[:, 3]] - p0
    return (
        first[:, 0] * (second[:, 1] * third[:, 2] - second[:, 2] * third[:, 1])
        + first[:, 1] * (second[:, 2] * third[:, 0] - second[:, 0] * third[:, 2])
        + first[:, 2] * (second[:, 0] * third[:, 1] - second[:, 1] * third[:, 0])
    ) / 6.0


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
    if tets.min() < 0 or tets.max() >= len(rest):
        raise ValueError("tet indices out of range")
    volumes = tet_volumes(rest, tets)
    if not np.all(np.isfinite(volumes)) or volumes.min() <= 0.0:
        raise ValueError(f"rest tetrahedra must have strictly positive volume (min {volumes.min()!r})")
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
    _face_table_cache: tuple[np.ndarray, np.ndarray, np.ndarray] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self):
        self.rest = np.ascontiguousarray(self.rest, dtype=np.float64)
        self.tets = np.ascontiguousarray(self.tets, dtype=np.int64)
        self.pin_mask = np.ascontiguousarray(self.pin_mask, dtype=bool)
        self.spacing = np.asarray(self.spacing, dtype=np.float64)
        validate_mesh(self.rest, self.tets)

    def face_table(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Cached ``_face_table(self.tets, len(self.rest))`` for this mesh topology."""
        if self._face_table_cache is None:
            self._face_table_cache = _face_table(self.tets, len(self.rest))
        return self._face_table_cache

    @property
    def volumes(self) -> np.ndarray:
        return tet_volumes(self.rest, self.tets)

    @property
    def centroids(self) -> np.ndarray:
        return self.rest[self.tets].mean(1)


def _choice[T](rng: np.random.Generator, options: Sequence[T]) -> T:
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
        seed = int(torch.randint(0, 2**31 - 1, (), generator=rng))
        return np.random.default_rng(seed)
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
    cells: tuple[int, int, int] = (int(keep.shape[0]), int(keep.shape[1]), int(keep.shape[2]))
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
    raw = tets[:, _OUTWARD_FACES].reshape(-1, 3)
    a, b, c = raw[:, 0], raw[:, 1], raw[:, 2]
    a, b = np.minimum(a, b), np.maximum(a, b)
    b, c = np.minimum(b, c), np.maximum(b, c)
    a, b = np.minimum(a, b), np.maximum(a, b)
    faces = np.stack((a, b, c), axis=1)
    keys = (a * num_verts + b) * num_verts + c
    order = np.argsort(keys)
    sorted_keys = keys[order]
    sorted_tets = order >> 2
    duplicates = sorted_keys[1:] == sorted_keys[:-1]
    single = np.ones(len(keys), dtype=bool)
    single[:-1] &= ~duplicates
    single[1:] &= ~duplicates
    boundary = np.empty(len(keys), dtype=bool)
    boundary[order] = single
    adjacency = np.stack((sorted_tets[:-1][duplicates], sorted_tets[1:][duplicates]), axis=1).reshape(-1, 2)
    return boundary, adjacency, faces


def _boundary_vertices(tets: np.ndarray, num_verts: int, *,
                       face_table: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None) -> np.ndarray:
    boundary, _adjacency, faces = _face_table(tets, num_verts) if face_table is None else face_table
    mask = np.zeros(num_verts, dtype=bool)
    mask[faces[boundary].ravel()] = True
    return mask


def _tet_depth(tets: np.ndarray, num_verts: int, *,
               face_table: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None) -> np.ndarray:
    """Cell layers between each tet's cell and the nearest boundary face (0 for surface cells).

    Kuhn meshes carry six tets per cell in contiguous blocks, so the BFS runs over cells linked
    by shared interior faces and the cell depth is mapped back onto its tets.
    """
    boundary, adjacency, _faces = _face_table(tets, num_verts) if face_table is None else face_table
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
    norm = float(np.linalg.norm(axis))
    axis = axis / norm if norm > 1e-12 else np.array([1.0, 0.0, 0.0])
    angle = math.radians(degrees)
    skew = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) + math.sin(angle) * skew + (1.0 - math.cos(angle)) * (skew @ skew)


def _random_unit_vector(rng: np.random.Generator) -> np.ndarray:
    vector = rng.normal(size=3)
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1e-12 else np.array([0.0, 1.0, 0.0])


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
    cells_tuple: tuple[int, int, int] = (int(cells[0]), int(cells[1]), int(cells[2]))
    if long_axis is None:
        long_axis = int(np.argmax(cells_tuple))
    spacing = _random_spacing(rng, cell)
    taper = (rng.uniform(-0.4, 0.4) if random_cells else 0.0) if grading is None else float(grading)

    axes = [_axis_coordinates(n, s, taper if i == long_axis else 0.0) for i, (n, s) in enumerate(zip(cells_tuple, spacing))]
    ids, rest, grid_index = _structured_grid(axes)
    tets = orient_tets(rest, _kuhn_tets(ids, _cell_grid(cells_tuple)))
    rest, tets, grid_index = _compact(rest, tets, grid_index)
    lattice = grid_index.T
    if variant == "cantilever":
        pins, pin_axis, pin_side = lattice[0] == 0, 0, "min"
    elif variant == "hanging":
        pins, pin_axis, pin_side = lattice[1] == cells_tuple[1], 1, "max"
    elif variant == "two_end":
        pins, pin_axis, pin_side = (lattice[0] == 0) | (lattice[0] == cells_tuple[0]), 0, "min"
    else:
        pins, pin_axis, pin_side = np.zeros(len(rest), dtype=bool), 1, "max"
    return MeshGeometry(rest, tets, pins, "cuboid_beam", long_axis=int(long_axis), pin_axis=pin_axis,
                        pin_side=pin_side, spacing=spacing, cells=cells_tuple, grid_index=grid_index)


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
    assert mesh.grid_index is not None
    lattice = mesh.grid_index.T
    if mount == "wall":
        pins, pin_axis, pin_side = lattice[0] == 0, 0, "min"
    elif mount == "top":
        pins, pin_axis, pin_side = lattice[1] == cells[1], 1, "max"
    else:
        pins, pin_axis, pin_side = (lattice[0] <= thickness) & (lattice[1] == 0), 1, "min"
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
    assert mesh.grid_index is not None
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
    assert rest is not None and volumes is not None
    rest = rest * radii
    tets = tets.copy()
    flip = volumes < 0
    tets[flip] = tets[flip][:, [0, 2, 1, 3]]
    pins = np.zeros(len(rest), dtype=bool)
    return MeshGeometry(rest, tets, pins, "deformed_ellipsoid_or_sphere", long_axis=int(np.argmax(radii)),
                        pin_axis=1, pin_side="max", face_tol=0.12, spacing=radii * 2.0 / resolution,
                        cells=(resolution, resolution, resolution), grid_index=grid_index)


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
    ft = mesh.face_table()
    interior = ~_boundary_vertices(tets, len(rest), face_table=ft)
    strength = rng.uniform(0.15, 0.45) if jitter is None else float(jitter)
    displacement = rng.standard_normal(rest.shape) * (strength * _mean_incident_edge_length(rest, tets))[:, None]
    displacement[~interior] = 0.0
    candidate = rest
    trial = np.empty_like(rest)
    scale = 1.0
    for _ in range(12):
        np.multiply(displacement, scale, out=trial)
        trial += rest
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
    result = replace(mesh, rest=candidate, kind="irregular_sliver_mesh", spacing=mesh.spacing * scaling)
    result._face_table_cache = ft
    return result


_GEOMETRY_FUNCTIONS = {
    "cuboid_beam": cuboid_beam,
    "l_bracket": l_bracket,
    "hollow_shell_box": hollow_shell_box,
    "deformed_ellipsoid_or_sphere": deformed_ellipsoid_or_sphere,
    "irregular_sliver_mesh": irregular_sliver_mesh,
}


