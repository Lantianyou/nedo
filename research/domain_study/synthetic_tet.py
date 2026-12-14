"""Independent procedural 3D elastic solid (tetrahedral) generator and batched trainer step.

First-principles continuum mechanics only:
- Kuhn 6-tet subdivision of small random hexahedral grids with strictly positive reference orientation.
- Stable Neo-Hookean tetrahedral elasticity (Smith et al. 2018) + backward-Euler inertia + gravity.
- Strictly O(3)-equivariant physics (invariant energy, equivariant analytical gradient).
- Wide generic material, size, time-step, boundary-condition, and deformation-amplitude spans
  (near-stationary, moderate, strong distortion, and severe inverted/tangled recovery).
- Zero evaluation meshes, trajectories, configs, release teachers, test constants, or solvers.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any

import torch
from torch.autograd.function import once_differentiable

# 6 Kuhn tetrahedra per unit cube [0, 1]^3 with strictly positive signed volume (det = +1, vol = 1/6).
# Corner bitmask indexing: idx = ix * 4 + iy * 2 + iz  for (ix, iy, iz) in {0, 1}^3.
# Specifically: 0=(0,0,0), 1=(0,0,1), 2=(0,1,0), 3=(0,1,1), 4=(1,0,0), 5=(1,0,1), 6=(1,1,0), 7=(1,1,1).
_KUHN_TETS: tuple[tuple[int, int, int, int], ...] = (
    # Even permutations of (e_x, e_y, e_z): det([p1-p0, p2-p0, p3-p0]) = +1
    (0, 4, 6, 7),  # x -> y -> z
    (0, 2, 3, 7),  # y -> z -> x
    (0, 1, 5, 7),  # z -> x -> y
    # Odd permutations with (p2, p3) swapped so det = +1
    (0, 4, 7, 5),  # x -> z -> y (swapped)
    (0, 2, 7, 6),  # y -> x -> z (swapped)
    (0, 1, 7, 3),  # z -> y -> x (swapped)
)

REGIMES: tuple[str, ...] = ("near_stationary", "moderate", "strong_distortion", "tangled")
REGIME_PROBS: tuple[float, ...] = (0.25, 0.35, 0.25, 0.15)
BC_MODES: tuple[str, ...] = ("free", "one_side", "two_side_or_subset")
BC_PROBS: tuple[float, ...] = (0.35, 0.40, 0.25)

GENERATOR_SPEC: dict[str, Any] = {
    "version": "procedural-tet-snh-v1",
    "grid_subdivision": "kuhn_6tet_positive_det",
    "max_cells_per_mesh": 216,
    "length_scale_range_m": [0.05, 1.5],
    "aspect_ratio_range": [0.25, 4.0],
    "jitter_max_cell_frac": 0.14,
    "young_modulus_range_pa": [1.0e3, 1.0e7],
    "poisson_ratio_range": [0.15, 0.45],
    "density_range_kg_m3": [10.0, 1.0e4],
    "dt_range_s": [1.0 / 600.0, 1.0 / 30.0],
    "heterogeneity_prob": 0.35,
    "heterogeneity_log10_span": [0.5, 2.0],
    "gravity_prob": 0.75,
    "gravity_range_m_s2": [1.0, 20.0],
    "lame_shift": True,
    "regimes": dict(zip(REGIMES, REGIME_PROBS, strict=True)),
    "bc_modes": dict(zip(BC_MODES, BC_PROBS, strict=True)),
    "iteration_budgets": [10, 20, 30],
    "max_edge_ratio_reset_floor": 50.0,
    "max_edge_ratio_reset_mult": 2.5,
    "max_bad_edge_fraction_reset": 0.25,
}


@dataclass
class SimpleMeshGraph:
    """Drop-in MeshGraph compatible with EquivOptV5FeedbackResponseLevel and official MeshGraph."""

    neighbors: torch.Tensor
    row_ptr: torch.Tensor

    @classmethod
    def build(cls, edges: torch.Tensor, vertices: int) -> SimpleMeshGraph:
        sources, destinations = edges
        neighbors = sources[destinations.argsort(stable=True)]
        counts = torch.bincount(destinations, minlength=vertices)
        row_ptr = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
        return cls(neighbors, row_ptr)

    def neighbor_mean(self, values: torch.Tensor) -> torch.Tensor:
        mean = torch.nn.functional.embedding_bag(
            self.neighbors,
            values.flatten(1).float(),
            self.row_ptr,
            mode="mean",
            include_last_offset=True,
        )
        return mean.to(values.dtype).reshape_as(values)


def join_simple_graphs(graphs: list[SimpleMeshGraph]) -> SimpleMeshGraph:
    neighbors = []
    row_ptrs = []
    v_off = 0
    e_off = 0
    for g in graphs:
        neighbors.append(g.neighbors + v_off)
        row_ptrs.append(g.row_ptr[:-1] + e_off)
        v_off += len(g.row_ptr) - 1
        e_off += len(g.neighbors)
    row_ptrs.append(graphs[0].row_ptr.new_tensor([e_off]))
    return SimpleMeshGraph(torch.cat(neighbors), torch.cat(row_ptrs))


@dataclass
class SyntheticHistory:
    last_gradient: torch.Tensor  # (1, V, 3)
    last_update: torch.Tensor  # (1, V, 3)
    log_scale: torch.Tensor  # (1, 1, 3)


def make_initial_history(positions: torch.Tensor, initial_scale: float) -> SyntheticHistory:
    v = positions.shape[0]
    device = positions.device
    dtype = positions.dtype
    return SyntheticHistory(
        last_gradient=torch.zeros((1, v, 3), device=device, dtype=dtype),
        last_update=torch.zeros((1, v, 3), device=device, dtype=dtype),
        log_scale=torch.full((1, 1, 3), math.log(initial_scale), device=device, dtype=dtype),
    )


def build_tet_graph(tets: torch.Tensor, n_verts: int) -> tuple[torch.Tensor, SimpleMeshGraph]:
    """Build unique undirected tet edges and bidirectional MeshGraph with self-loops."""
    pairs = torch.cat([tets[:, [i, j]] for i in range(4) for j in range(i + 1, 4)], dim=0)
    unique_edges = pairs.sort(dim=1).values.unique(dim=0)
    loops = torch.arange(n_verts, device=tets.device, dtype=torch.long).expand(2, -1)
    directed = torch.cat((unique_edges.T, unique_edges.T.flip(0), loops), dim=1)
    return unique_edges, SimpleMeshGraph.build(directed, n_verts)


def _rand_uniform(gen: torch.Generator, lo: float, hi: float) -> float:
    return lo + (hi - lo) * float(torch.rand((), generator=gen, dtype=torch.float64).item())


def _rand_log_uniform(gen: torch.Generator, lo: float, hi: float) -> float:
    return math.exp(_rand_uniform(gen, math.log(lo), math.log(hi)))


def _rand_choice_weighted(gen: torch.Generator, items: tuple[Any, ...], probs: tuple[float, ...]) -> Any:
    u = float(torch.rand((), generator=gen, dtype=torch.float64).item())
    acc = 0.0
    for item, p in zip(items, probs, strict=True):
        acc += p
        if u <= acc:
            return item
    return items[-1]


def random_so3_matrix(gen: torch.Generator) -> torch.Tensor:
    """Sample a Haar-uniform random rotation matrix in SO(3) (float64)."""
    a = torch.randn((3, 3), generator=gen, dtype=torch.float64)
    q, r = torch.linalg.qr(a)
    d = torch.sign(torch.diag(r))
    d = torch.where(d == 0, torch.ones_like(d), d)
    q = q * d[None, :]
    if torch.linalg.det(q).item() < 0:
        q[:, 0] = -q[:, 0]
    return q


def build_kuhn_hex_tet_mesh(
    nx: int,
    ny: int,
    nz: int,
    extents: tuple[float, float, float],
    gen: torch.Generator,
    jitter_frac: float = 0.12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate a Kuhn-subdivided hexahedral tetrahedral mesh with strictly positive orientation.

    Returns:
        rest: (V, 3) float64 rest vertex positions (centered at origin, randomly rotated in SO(3)).
        tets: (T, 4) int64 tetrahedron vertex indices with det(Dm) > 0 for every tet.
    """
    if min(nx, ny, nz) < 1:
        raise ValueError("grid dimensions must be >= 1")
    lx, ly, lz = extents
    xs = torch.linspace(-0.5 * lx, 0.5 * lx, nx + 1, dtype=torch.float64)
    ys = torch.linspace(-0.5 * ly, 0.5 * ly, ny + 1, dtype=torch.float64)
    zs = torch.linspace(-0.5 * lz, 0.5 * lz, nz + 1, dtype=torch.float64)
    gx, gy, gz = torch.meshgrid(xs, ys, zs, indexing="ij")
    rest = torch.stack((gx, gy, gz), dim=-1).reshape(-1, 3)

    # Build cell corner indices
    sx = (ny + 1) * (nz + 1)
    sy = nz + 1
    ix = torch.arange(nx, dtype=torch.long)
    iy = torch.arange(ny, dtype=torch.long)
    iz = torch.arange(nz, dtype=torch.long)
    ci, cj, ck = torch.meshgrid(ix, iy, iz, indexing="ij")
    base = (ci * sx + cj * sy + ck).reshape(-1)  # (C,)
    offsets = torch.tensor(
        [dx * sx + dy * sy + dz for dx in (0, 1) for dy in (0, 1) for dz in (0, 1)],
        dtype=torch.long,
    )  # (8,)
    corners = base[:, None] + offsets[None, :]  # (C, 8)
    kuhn = torch.tensor(_KUHN_TETS, dtype=torch.long)  # (6, 4)
    tets = corners[:, kuhn].reshape(-1, 4)  # (6*C, 4)

    # Apply bounded random vertex jitter (strictly preserving positive tet volumes)
    if jitter_frac > 0.0:
        dx_cell = lx / nx
        dy_cell = ly / ny
        dz_cell = lz / nz
        cell_scale = torch.tensor([dx_cell, dy_cell, dz_cell], dtype=torch.float64)
        noise = (2.0 * torch.rand(rest.shape, generator=gen, dtype=torch.float64) - 1.0) * (jitter_frac * cell_scale)
        cand_rest = rest + noise
        dm_cand = (cand_rest[tets][:, 1:] - cand_rest[tets][:, :1]).transpose(1, 2)
        det_cand = torch.linalg.det(dm_cand)
        min_expected = (dx_cell * dy_cell * dz_cell) * 0.15
        if bool((det_cand > min_expected).all()):
            rest = cand_rest

    # Random SO(3) orientation & zero mean
    rot = random_so3_matrix(gen)
    rest = (rest - rest.mean(dim=0, keepdim=True)) @ rot.T

    # Strict positive reference orientation check
    dm = (rest[tets][:, 1:] - rest[tets][:, :1]).transpose(1, 2)
    det = torch.linalg.det(dm)
    if not bool((det > 0).all()):
        raise ValueError("generated rest mesh contains non-positive tetrahedron volume")
    return rest, tets


def snh_tet_energy_and_grad(
    positions: torch.Tensor,
    tets: torch.Tensor,
    dm_inv: torch.Tensor,
    volume: torch.Tensor,
    mu: torch.Tensor,
    lam: torch.Tensor,
    vertex_mass: torch.Tensor,
    inv_dt2: torch.Tensor,
    inertial: torch.Tensor,
    gravity_vec: torch.Tensor,
    rest: torch.Tensor,
    tet_mesh_ids: torch.Tensor,
    node_ids: torch.Tensor,
    n_meshes: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Stable Neo-Hookean + backward-Euler inertia + gravity energy and gradient (FP64 internal).

    Args:
        positions: (N, 3) float32 or float64 vertex positions.
        tets: (T, 4) int64 vertex indices (already offset for packed batches).
        dm_inv: (T, 3, 3) float64 inverse rest edge matrices.
        volume: (T,) float64 rest tet volumes (> 0).
        mu: (T,) float64 per-tet shear modulus (> 0).
        lam: (T,) float64 per-tet shifted Lamé lambda (> 0).
        vertex_mass: (N,) float64 vertex masses (> 0).
        inv_dt2: (N,) float64 per-vertex 1 / dt^2.
        inertial: (N, 3) float64 inertial targets.
        gravity_vec: (N, 3) float64 per-vertex gravity acceleration vector.
        rest: (N, 3) float64 rest vertex positions (reference datum for gravity potential).
        tet_mesh_ids: (T,) int64 mesh index per tet in [0, n_meshes).
        node_ids: (N,) int64 mesh index per vertex in [0, n_meshes).
        n_meshes: number of packed meshes B.

    Returns:
        energy: (B,) float64 total energy per mesh.
        grad: (N, 3) float64 exact analytical gradient dE/dx.
    """
    x = positions.to(torch.float64)

    # 1. Inertial + gravity energy & gradient
    disp = x - inertial
    w_inert = vertex_mass * inv_dt2
    e_inert_v = 0.5 * w_inert * disp.square().sum(dim=-1) - vertex_mass * (gravity_vec * (x - rest)).sum(dim=-1)
    grad = w_inert[:, None] * disp - vertex_mass[:, None] * gravity_vec

    # 2. Stable Neo-Hookean tetrahedral elasticity
    i0, i1, i2, i3 = tets[:, 0], tets[:, 1], tets[:, 2], tets[:, 3]
    x0 = x[i0]
    ds = torch.stack((x[i1] - x0, x[i2] - x0, x[i3] - x0), dim=-1)  # (T, 3, 3), columns = edge vecs
    f = torch.bmm(ds, dm_inv)  # (T, 3, 3)
    f0 = f[:, :, 0]
    f1 = f[:, :, 1]
    f2 = f[:, :, 2]

    c0 = torch.linalg.cross(f1, f2, dim=-1)
    c1 = torch.linalg.cross(f2, f0, dim=-1)
    c2 = torch.linalg.cross(f0, f1, dim=-1)

    j_det = (f0 * c0).sum(dim=-1)
    ic = (f0 * f0 + f1 * f1 + f2 * f2).sum(dim=-1)
    ratio = mu / lam
    stretch = j_det - 1.0 - ratio
    psi = 0.5 * mu * (ic - 3.0) + 0.5 * lam * (stretch * stretch) - 0.5 * mu * ratio
    e_tet = volume * psi  # (T,)

    pressure = lam * stretch  # (T,)
    p0 = mu[:, None] * f0 + pressure[:, None] * c0
    p1 = mu[:, None] * f1 + pressure[:, None] * c1
    p2 = mu[:, None] * f2 + pressure[:, None] * c2
    stress = torch.stack((p0, p1, p2), dim=-1)  # (T, 3, 3)

    # H = V * P * Dm^{-T}; columns of H are gradients wrt x_1, x_2, x_3
    h_mat = volume[:, None, None] * torch.bmm(stress, dm_inv.transpose(1, 2))
    g1 = h_mat[:, :, 0]
    g2 = h_mat[:, :, 1]
    g3 = h_mat[:, :, 2]
    g0 = -(g1 + g2 + g3)

    grad.index_add_(0, i0, g0)
    grad.index_add_(0, i1, g1)
    grad.index_add_(0, i2, g2)
    grad.index_add_(0, i3, g3)

    energy = torch.zeros(n_meshes, dtype=torch.float64, device=x.device)
    energy.index_add_(0, node_ids, e_inert_v)
    energy.index_add_(0, tet_mesh_ids, e_tet)
    return energy, grad


def tet_inverted_fraction(positions: torch.Tensor, tets: torch.Tensor) -> float:
    corners = positions[tets].to(torch.float64)
    det = torch.linalg.det(corners[:, 1:] - corners[:, :1])
    return float((det <= 0.0).to(torch.float64).mean().item())


def tet_max_edge_ratio(positions: torch.Tensor, edges: torch.Tensor, rest_edge_length: torch.Tensor) -> float:
    lengths = (positions[edges[:, 1]] - positions[edges[:, 0]]).to(torch.float64).norm(dim=-1)
    return float((lengths / rest_edge_length.to(torch.float64)).max().item())


class _TotalSyntheticEnergy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, candidate, total, summed_gradient, node_ids):
        ctx.save_for_backward(summed_gradient, node_ids)
        return total

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        summed_gradient, node_ids = ctx.saved_tensors
        return grad_output[node_ids, None] * summed_gradient, None, None, None


@dataclass
class SyntheticTetEpisode:
    episode_id: int
    regime: str
    bc_mode: str
    grid_shape: tuple[int, int, int]
    rest: torch.Tensor  # (V, 3) float64
    tets: torch.Tensor  # (T, 4) int64
    edges: torch.Tensor  # (E_u, 2) int64
    rest_edge_length: torch.Tensor  # (E_u,) float64
    dm_inv: torch.Tensor  # (T, 3, 3) float64
    volume: torch.Tensor  # (T,) float64
    mu: torch.Tensor  # (T,) float64
    lam: torch.Tensor  # (T,) float64
    vertex_mass: torch.Tensor  # (V,) float64
    inv_dt2: torch.Tensor  # (V,) float64
    gravity_vec: torch.Tensor  # (V, 3) float64
    pinned: torch.Tensor  # (V,) bool
    pin_targets: torch.Tensor  # (V, 3) float32
    inertial: torch.Tensor  # (V, 3) float64
    candidate: torch.Tensor  # (V, 3) float32
    history: SyntheticHistory
    graph: SimpleMeshGraph
    budget_k: int
    iteration: int
    initial_max_edge_ratio: float
    young_modulus: float
    poisson_ratio: float
    density: float
    dt: float

    def exposure_digest(self) -> str:
        h = hashlib.sha256()
        h.update(f"{self.episode_id}:{self.regime}:{self.bc_mode}:{self.iteration}:{self.budget_k}".encode())
        h.update(self.candidate.detach().cpu().numpy().tobytes())
        h.update(self.history.log_scale.detach().cpu().numpy().tobytes())
        return h.hexdigest()


def _sample_grid_shape(gen: torch.Generator) -> tuple[int, int, int]:
    """Sample diverse generic small hexahedral grid shapes (compact, rod, slab, asymmetric)."""
    shape_kind = int(torch.randint(0, 4, (1,), generator=gen).item())
    if shape_kind == 0:
        # Compact block/cube
        nx = int(torch.randint(2, 7, (1,), generator=gen).item())
        ny = int(torch.randint(2, 7, (1,), generator=gen).item())
        nz = int(torch.randint(2, 7, (1,), generator=gen).item())
    elif shape_kind == 1:
        # Elongated bar/rod
        a = int(torch.randint(2, 4, (1,), generator=gen).item())
        b = int(torch.randint(2, 4, (1,), generator=gen).item())
        c = int(torch.randint(6, 13, (1,), generator=gen).item())
        dims = [a, b, c]
        perm = torch.randperm(3, generator=gen).tolist()
        nx, ny, nz = dims[perm[0]], dims[perm[1]], dims[perm[2]]
    elif shape_kind == 2:
        # Thin slab/plate
        a = int(torch.randint(4, 8, (1,), generator=gen).item())
        b = int(torch.randint(4, 8, (1,), generator=gen).item())
        c = int(torch.randint(1, 3, (1,), generator=gen).item())
        dims = [a, b, c]
        perm = torch.randperm(3, generator=gen).tolist()
        nx, ny, nz = dims[perm[0]], dims[perm[1]], dims[perm[2]]
    else:
        # General asymmetric grid
        nx = int(torch.randint(2, 7, (1,), generator=gen).item())
        ny = int(torch.randint(2, 7, (1,), generator=gen).item())
        nz = int(torch.randint(2, 7, (1,), generator=gen).item())

    while nx * ny * nz > int(GENERATOR_SPEC["max_cells_per_mesh"]):
        if nx >= ny and nx >= nz and nx > 1:
            nx -= 1
        elif ny >= nx and ny >= nz and ny > 1:
            ny -= 1
        elif nz > 1:
            nz -= 1
        else:
            break
    return nx, ny, nz


def _sample_boundary_conditions(
    rest: torch.Tensor,
    gen: torch.Generator,
) -> tuple[str, torch.Tensor]:
    n_verts = rest.shape[0]
    bc_mode = _rand_choice_weighted(gen, BC_MODES, BC_PROBS)
    pinned = torch.zeros(n_verts, dtype=torch.bool)
    if bc_mode == "free":
        return bc_mode, pinned

    # Project along a random unit axis so boundary conditions are strictly O(3)-isotropic
    axis = torch.randn(3, generator=gen, dtype=torch.float64)
    axis = axis / axis.norm().clamp_min(1e-12)
    proj = rest @ axis
    p_min = float(proj.min().item())
    p_max = float(proj.max().item())
    span = max(p_max - p_min, 1e-12)

    if bc_mode == "one_side":
        frac = _rand_uniform(gen, 0.05, 0.22)
        pinned = proj <= p_min + frac * span
    else:
        sub_kind = int(torch.randint(0, 2, (1,), generator=gen).item())
        if sub_kind == 0:
            frac = _rand_uniform(gen, 0.04, 0.14)
            pinned = (proj <= p_min + frac * span) | (proj >= p_max - frac * span)
        else:
            prob = _rand_uniform(gen, 0.03, 0.18)
            pinned = torch.rand(n_verts, generator=gen, dtype=torch.float64) < prob

    # Guarantee at least max(4, n_verts // 4) free vertices
    min_free = max(4, n_verts // 4)
    n_free = int((~pinned).sum().item())
    if n_free < min_free:
        perm = torch.randperm(n_verts, generator=gen)
        pinned[perm[:min_free]] = False
    return bc_mode, pinned


def _apply_deformation_regime(
    rest: torch.Tensor,
    pinned: torch.Tensor,
    regime: str,
    char_len: float,
    gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate (candidate_f64, inertial_f64, pin_targets_f64) for the requested deformation regime."""
    n_verts = rest.shape[0]
    center = rest.mean(dim=0, keepdim=True)
    rel = rest - center

    # Default pin targets are rest positions (occasionally slightly displaced/rotated in moderate/strong)
    pin_targets = rest.clone()

    if regime == "near_stationary":
        amp = _rand_log_uniform(gen, 1e-4, 1.5e-2) * char_len
        noise_x = torch.randn((n_verts, 3), generator=gen, dtype=torch.float64) * amp
        noise_inert = torch.randn((n_verts, 3), generator=gen, dtype=torch.float64) * (amp * _rand_uniform(gen, 0.2, 2.0))
        candidate = rest + noise_x
        inertial = rest + noise_inert
    elif regime == "moderate":
        # Smooth affine + harmonic bend/twist deformation
        strain = _rand_uniform(gen, 0.04, 0.35)
        a_mat = torch.eye(3, dtype=torch.float64) + strain * (
            2.0 * torch.rand((3, 3), generator=gen, dtype=torch.float64) - 1.0
        )
        # Keep affine part positive-orientation in moderate regime
        if torch.linalg.det(a_mat).item() < 0.35:
            a_mat = torch.eye(3, dtype=torch.float64) + 0.2 * (
                2.0 * torch.rand((3, 3), generator=gen, dtype=torch.float64) - 1.0
            )
        rot = random_so3_matrix(gen) if float(torch.rand((), generator=gen).item()) < 0.5 else torch.eye(3, dtype=torch.float64)
        deformed = center + (rel @ a_mat.T) @ rot.T
        # Add smooth spatial wave
        k_vec = torch.randn(3, generator=gen, dtype=torch.float64) * (_rand_uniform(gen, 1.0, 4.0) / max(char_len, 1e-6))
        phase = _rand_uniform(gen, 0.0, 2.0 * math.pi)
        wave_dir = torch.randn(3, generator=gen, dtype=torch.float64)
        wave_dir = wave_dir / wave_dir.norm().clamp_min(1e-12)
        wave = torch.sin((rel @ k_vec) + phase)[:, None] * wave_dir[None, :] * (_rand_uniform(gen, 0.02, 0.15) * char_len)
        deformed = deformed + wave
        vel_off = torch.randn((n_verts, 3), generator=gen, dtype=torch.float64) * (_rand_uniform(gen, 0.005, 0.08) * char_len)
        candidate = deformed
        inertial = deformed + vel_off
        if bool(pinned.any()) and float(torch.rand((), generator=gen).item()) < 0.5:
            pin_targets = deformed.clone()
    elif regime == "strong_distortion":
        sub = int(torch.randint(0, 3, (1,), generator=gen).item())
        if sub == 0:
            # Strong twist around a random axis
            axis = torch.randn(3, generator=gen, dtype=torch.float64)
            axis = axis / axis.norm().clamp_min(1e-12)
            proj = (rel @ axis) / max(char_len, 1e-6)
            angle = proj * _rand_uniform(gen, 1.0, 3.5)
            cos_a = torch.cos(angle)[:, None]
            sin_a = torch.sin(angle)[:, None]
            a_exp = axis[None, :].expand_as(rel)
            cross = torch.linalg.cross(a_exp, rel, dim=-1)
            dot = (rel * a_exp).sum(dim=-1, keepdim=True)
            deformed = center + rel * cos_a + cross * sin_a + a_exp * dot * (1.0 - cos_a)
            # Optional axial stretch/compression
            s_ax = _rand_uniform(gen, 0.5, 1.8)
            deformed = deformed + a_exp * dot * (s_ax - 1.0)
        elif sub == 1:
            # Strong anisotropic compression/extension + shear
            scales = torch.tensor(
                [_rand_log_uniform(gen, 0.25, 2.2) for _ in range(3)],
                dtype=torch.float64,
            )
            q1 = random_so3_matrix(gen)
            q2 = random_so3_matrix(gen)
            a_mat = q1 @ torch.diag(scales) @ q2.T
            deformed = center + rel @ a_mat.T
        else:
            # Large per-vertex distortion superimposed on smooth deformation
            amp = _rand_uniform(gen, 0.15, 0.55) * char_len
            deformed = rest + torch.randn((n_verts, 3), generator=gen, dtype=torch.float64) * amp
        jitter = torch.randn((n_verts, 3), generator=gen, dtype=torch.float64) * (_rand_uniform(gen, 0.01, 0.12) * char_len)
        candidate = deformed + jitter
        inertial = rest + torch.randn((n_verts, 3), generator=gen, dtype=torch.float64) * (_rand_uniform(gen, 0.01, 0.15) * char_len)
        if bool(pinned.any()) and float(torch.rand((), generator=gen).item()) < 0.35:
            pin_targets = deformed.clone()
    else:
        # "tangled": severe inverted / scrambled / crushed starting configuration
        sub = int(torch.randint(0, 3, (1,), generator=gen).item())
        if sub == 0:
            # Random volumetric scatter in a bounded box around rest centroid
            box_r = _rand_uniform(gen, 0.2, 0.8) * char_len
            candidate = center + (2.0 * torch.rand((n_verts, 3), generator=gen, dtype=torch.float64) - 1.0) * box_r
        elif sub == 1:
            # Planar flattening / inversion flip along random axis + random perturbation
            axis = torch.randn(3, generator=gen, dtype=torch.float64)
            axis = axis / axis.norm().clamp_min(1e-12)
            proj = (rel @ axis)[:, None] * axis[None, :]
            flip_s = _rand_uniform(gen, -1.2, 0.05)  # negative -> inverted, ~0 -> collapsed flat
            candidate = center + (rel - proj) + flip_s * proj
            candidate = candidate + torch.randn((n_verts, 3), generator=gen, dtype=torch.float64) * (0.05 * char_len)
        else:
            # Gaussian scramble around rest
            sigma = _rand_uniform(gen, 0.25, 0.75) * char_len
            candidate = center + torch.randn((n_verts, 3), generator=gen, dtype=torch.float64) * sigma
        # Inertial target sits near rest or mildly perturbed so true physics pulls back to un-inverted equilibrium
        inertial = rest + torch.randn((n_verts, 3), generator=gen, dtype=torch.float64) * (_rand_uniform(gen, 0.0, 0.1) * char_len)

    if bool(pinned.any()):
        candidate[pinned] = pin_targets[pinned]
        inertial[pinned] = pin_targets[pinned]
    return candidate, inertial, pin_targets


def generate_synthetic_tet_episode(
    gen: torch.Generator,
    episode_id: int,
    device: torch.device,
    initial_scale: float = 1e-4,
) -> SyntheticTetEpisode:
    """Procedurally generate one generic, positive-orientation, FP32-safe 3D elastic solid episode."""
    for _attempt in range(32):
        nx, ny, nz = _sample_grid_shape(gen)
        char_len = _rand_log_uniform(gen, *GENERATOR_SPEC["length_scale_range_m"])
        raw_ar = [_rand_log_uniform(gen, *GENERATOR_SPEC["aspect_ratio_range"]) for _ in range(3)]
        gm_ar = (raw_ar[0] * raw_ar[1] * raw_ar[2]) ** (1.0 / 3.0)
        extents = (char_len * raw_ar[0] / gm_ar, char_len * raw_ar[1] / gm_ar, char_len * raw_ar[2] / gm_ar)
        jitter_frac = _rand_uniform(gen, 0.0, GENERATOR_SPEC["jitter_max_cell_frac"])

        rest, tets = build_kuhn_hex_tet_mesh(nx, ny, nz, extents, gen, jitter_frac=jitter_frac)
        n_verts = rest.shape[0]
        n_tets = tets.shape[0]

        corners = rest[tets]
        dm = (corners[:, 1:] - corners[:, :1]).transpose(1, 2)
        volume = torch.linalg.det(dm) / 6.0
        if not bool((volume > 1e-12).all()):
            continue
        dm_inv = torch.linalg.inv(dm)

        # Material parameters
        young = _rand_log_uniform(gen, *GENERATOR_SPEC["young_modulus_range_pa"])
        nu = _rand_uniform(gen, *GENERATOR_SPEC["poisson_ratio_range"])
        density = _rand_log_uniform(gen, *GENERATOR_SPEC["density_range_kg_m3"])
        dt = _rand_log_uniform(gen, *GENERATOR_SPEC["dt_range_s"])

        mu0 = young / (2.0 * (1.0 + nu))
        lam0 = young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        lam_snh = lam0 + mu0  # Stable Neo-Hookean shifted Lamé lambda

        stiff_scale = torch.ones(n_tets, dtype=torch.float64)
        dens_scale = torch.ones(n_tets, dtype=torch.float64)
        if float(torch.rand((), generator=gen).item()) < GENERATOR_SPEC["heterogeneity_prob"]:
            # Generic spatial heterogeneity: either two-zone hyperplane split or smooth spatial gradient
            tet_centers = corners.mean(dim=1)
            axis = torch.randn(3, generator=gen, dtype=torch.float64)
            axis = axis / axis.norm().clamp_min(1e-12)
            proj = tet_centers @ axis
            p_lo, p_hi = float(proj.min().item()), float(proj.max().item())
            u_coord = (proj - p_lo) / max(p_hi - p_lo, 1e-12)  # [0, 1]
            mode = int(torch.randint(0, 3, (1,), generator=gen).item())
            if mode in (0, 2):
                log10_r = _rand_uniform(gen, *GENERATOR_SPEC["heterogeneity_log10_span"])
                ratio = 10.0**log10_r
                if int(torch.randint(0, 2, (1,), generator=gen).item()) == 0:
                    split = _rand_uniform(gen, 0.25, 0.75)
                    stiff_scale = torch.where(
                        u_coord >= split,
                        torch.full_like(u_coord, ratio, dtype=torch.float64),
                        torch.ones_like(u_coord, dtype=torch.float64),
                    )
                else:
                    stiff_scale = torch.exp(math.log(ratio) * u_coord).to(torch.float64)
            if mode in (1, 2):
                log10_r = _rand_uniform(gen, *GENERATOR_SPEC["heterogeneity_log10_span"])
                ratio = 10.0**log10_r
                if int(torch.randint(0, 2, (1,), generator=gen).item()) == 0:
                    split = _rand_uniform(gen, 0.25, 0.75)
                    dens_scale = torch.where(
                        u_coord >= split,
                        torch.full_like(u_coord, ratio, dtype=torch.float64),
                        torch.ones_like(u_coord, dtype=torch.float64),
                    )
                else:
                    dens_scale = torch.exp(math.log(ratio) * u_coord).to(torch.float64)

        mu = mu0 * stiff_scale
        lam = lam_snh * stiff_scale

        vertex_mass = torch.zeros(n_verts, dtype=torch.float64)
        tet_mass_quarter = (volume * density * dens_scale) * 0.25
        for c in range(4):
            vertex_mass.index_add_(0, tets[:, c], tet_mass_quarter)
        if not bool((vertex_mass > 0).all()):
            continue

        inv_dt2 = torch.full((n_verts,), 1.0 / (dt * dt), dtype=torch.float64)
        if float(torch.rand((), generator=gen).item()) < GENERATOR_SPEC["gravity_prob"]:
            g_dir = torch.randn(3, generator=gen, dtype=torch.float64)
            g_dir = g_dir / g_dir.norm().clamp_min(1e-12)
            g_mag = _rand_uniform(gen, *GENERATOR_SPEC["gravity_range_m_s2"])
            gravity_vec = (g_dir * g_mag)[None, :].expand(n_verts, 3).clone()
        else:
            gravity_vec = torch.zeros((n_verts, 3), dtype=torch.float64)

        bc_mode, pinned = _sample_boundary_conditions(rest, gen)
        regime = _rand_choice_weighted(gen, REGIMES, REGIME_PROBS)
        candidate_64, inertial_64, pin_targets_64 = _apply_deformation_regime(rest, pinned, regime, char_len, gen)

        # Check FP32 numerical safety of initial energy and gradient before accepting episode
        e0, g0 = snh_tet_energy_and_grad(
            candidate_64,
            tets,
            dm_inv,
            volume,
            mu,
            lam,
            vertex_mass,
            inv_dt2,
            inertial_64,
            gravity_vec,
            rest,
            torch.zeros(n_tets, dtype=torch.long),
            torch.zeros(n_verts, dtype=torch.long),
            1,
        )
        g0_free = g0.masked_fill(pinned[:, None], 0.0)
        e0_val = float(e0[0].item())
        g0_max = float(g0_free.abs().max().item())
        if not (math.isfinite(e0_val) and math.isfinite(g0_max) and abs(e0_val) < 1e25 and g0_max < 1e14):
            continue

        edges, graph = build_tet_graph(tets, n_verts)
        rest_edge_len = (rest[edges[:, 1]] - rest[edges[:, 0]]).norm(dim=-1)
        if not bool((rest_edge_len > 1e-12).all()):
            continue
        init_edge_max = tet_max_edge_ratio(candidate_64, edges, rest_edge_len)
        budgets = GENERATOR_SPEC["iteration_budgets"]
        budget_k = int(budgets[int(torch.randint(0, len(budgets), (1,), generator=gen).item())])

        cand_dev = candidate_64.to(device=device, dtype=torch.float32)
        return SyntheticTetEpisode(
            episode_id=episode_id,
            regime=regime,
            bc_mode=bc_mode,
            grid_shape=(nx, ny, nz),
            rest=rest.to(device=device),
            tets=tets.to(device=device),
            edges=edges.to(device=device),
            rest_edge_length=rest_edge_len.to(device=device),
            dm_inv=dm_inv.to(device=device),
            volume=volume.to(device=device),
            mu=mu.to(device=device),
            lam=lam.to(device=device),
            vertex_mass=vertex_mass.to(device=device),
            inv_dt2=inv_dt2.to(device=device),
            gravity_vec=gravity_vec.to(device=device),
            pinned=pinned.to(device=device),
            pin_targets=pin_targets_64.to(device=device, dtype=torch.float32),
            inertial=inertial_64.to(device=device),
            candidate=cand_dev,
            history=make_initial_history(cand_dev, initial_scale),
            graph=SimpleMeshGraph(graph.neighbors.to(device=device), graph.row_ptr.to(device=device)),
            budget_k=budget_k,
            iteration=0,
            initial_max_edge_ratio=init_edge_max,
            young_modulus=young,
            poisson_ratio=nu,
            density=density,
            dt=dt,
        )
    raise RuntimeError("failed to sample a numerically valid synthetic tet episode after 32 attempts")


def make_synthetic_generator(seed: int, tag: str = "domain-study-v1-tet") -> torch.Generator:
    """Create a completely independent deterministic CPU RNG for synthetic 3D elastic problems."""
    raw = hashlib.sha256(f"{tag}:{seed}".encode()).digest()
    s63 = int.from_bytes(raw[:8], "little") & ((1 << 63) - 1)
    return torch.Generator(device="cpu").manual_seed(s63)


class SyntheticTetPool:
    """Independent persistent pool of procedural 3D elastic solid episodes."""

    def __init__(
        self,
        pool_size: int,
        seed: int,
        device: torch.device,
        initial_scale: float = 1e-4,
    ) -> None:
        self.pool_size = int(pool_size)
        self.seed = int(seed)
        self.device = device
        self.initial_scale = float(initial_scale)
        self.generator = make_synthetic_generator(seed)
        self.next_episode_id = 0
        self.resets = 0
        self.regime_counts: dict[str, int] = {r: 0 for r in REGIMES}
        self.episodes: list[SyntheticTetEpisode] = [self._new_episode() for _ in range(self.pool_size)]

    def _new_episode(self) -> SyntheticTetEpisode:
        ep = generate_synthetic_tet_episode(
            self.generator,
            self.next_episode_id,
            self.device,
            initial_scale=self.initial_scale,
        )
        self.next_episode_id += 1
        self.regime_counts[ep.regime] += 1
        return ep

    def select(self, batch_size: int) -> list[int]:
        return torch.randperm(self.pool_size, generator=self.generator)[:batch_size].tolist()

    def reset(self, slot: int) -> None:
        self.episodes[slot] = self._new_episode()
        self.resets += 1

    def fingerprint(self, selected: list[int]) -> str:
        h = hashlib.sha256()
        for slot in selected:
            h.update(f"{slot}:".encode())
            h.update(self.episodes[slot].exposure_digest().encode())
            h.update(b"\n")
        return h.hexdigest()


@dataclass
class SyntheticStepResult:
    slot: int
    proposal: torch.Tensor
    raw_gradient: torch.Tensor
    actual_update: torch.Tensor
    log_scale: torch.Tensor
    energy_val: float
    inverted_before: float
    inverted_after: float
    max_edge_ratio: float
    bad_edge_fraction: float


def _grads_finite_tensor(grads: list[torch.Tensor]) -> torch.Tensor:
    return torch.stack([torch.isfinite(g).all() for g in grads]).all()


def _pack_synthetic_batch(group: list[SyntheticTetEpisode]):
    device = group[0].candidate.device
    sizes = [ep.candidate.shape[0] for ep in group]
    t_sizes = [ep.tets.shape[0] for ep in group]
    n_verts = sum(sizes)

    lengths = torch.tensor(sizes, dtype=torch.long, device=device)
    node_ids = torch.repeat_interleave(
        torch.arange(len(group), device=device, dtype=torch.long),
        lengths,
        output_size=n_verts,
    )
    tet_lengths = torch.tensor(t_sizes, dtype=torch.long, device=device)
    tet_mesh_ids = torch.repeat_interleave(
        torch.arange(len(group), device=device, dtype=torch.long),
        tet_lengths,
        output_size=sum(t_sizes),
    )

    tets_list = []
    v_off = 0
    for ep, nv in zip(group, sizes, strict=True):
        tets_list.append(ep.tets + v_off)
        v_off += nv

    candidate = torch.cat([ep.candidate for ep in group], dim=0)
    rest = torch.cat([ep.rest for ep in group], dim=0)
    tets = torch.cat(tets_list, dim=0)
    dm_inv = torch.cat([ep.dm_inv for ep in group], dim=0)
    volume = torch.cat([ep.volume for ep in group], dim=0)
    mu = torch.cat([ep.mu for ep in group], dim=0)
    lam = torch.cat([ep.lam for ep in group], dim=0)
    vertex_mass = torch.cat([ep.vertex_mass for ep in group], dim=0)
    inv_dt2 = torch.cat([ep.inv_dt2 for ep in group], dim=0)
    gravity_vec = torch.cat([ep.gravity_vec for ep in group], dim=0)
    inertial = torch.cat([ep.inertial for ep in group], dim=0)
    pinned = torch.cat([ep.pinned for ep in group], dim=0)
    pin_targets = torch.cat([ep.pin_targets for ep in group], dim=0)
    last_g = torch.cat([ep.history.last_gradient[0] for ep in group], dim=0)
    last_u = torch.cat([ep.history.last_update[0] for ep in group], dim=0)
    log_s = torch.cat([ep.history.log_scale for ep in group], dim=0)
    graph = join_simple_graphs([ep.graph for ep in group])

    return (
        sizes,
        lengths,
        node_ids,
        tet_mesh_ids,
        candidate,
        rest,
        tets,
        dm_inv,
        volume,
        mu,
        lam,
        vertex_mass,
        inv_dt2,
        gravity_vec,
        inertial,
        pinned,
        pin_targets,
        last_g,
        last_u,
        log_s,
        graph,
    )


def synthetic_iterate_and_backward(
    network: torch.nn.Module,
    pool: SyntheticTetPool,
    selected: list[int],
    *,
    static_grads: list[torch.Tensor] | None = None,
) -> tuple[list[SyntheticStepResult], torch.Tensor | None, bool]:
    """Run one single-step truncated-energy training step on synthetic 3D elastic solid episodes.

    Preserves `static_grads` tensor identity in-place when provided, matching `_StaticGradTrainingBatch`.
    """
    if static_grads is not None:
        torch._foreach_zero_(static_grads)
    else:
        network.zero_grad(set_to_none=True)

    if not selected:
        return [], None, True

    def _run_subset(active_slots: list[int]):
        if not active_slots:
            return [], None
        group = [pool.episodes[s] for s in active_slots]
        (
            sizes,
            lengths,
            node_ids,
            tet_mesh_ids,
            candidate,
            rest,
            tets,
            dm_inv,
            volume,
            mu,
            lam,
            vertex_mass,
            inv_dt2,
            gravity_vec,
            inertial,
            pinned,
            pin_targets,
            last_g,
            last_u,
            log_s,
            graph,
        ) = _pack_synthetic_batch(group)

        with torch.no_grad():
            _, g_before_64 = snh_tet_energy_and_grad(
                candidate,
                tets,
                dm_inv,
                volume,
                mu,
                lam,
                vertex_mass,
                inv_dt2,
                inertial,
                gravity_vec,
                rest,
                tet_mesh_ids,
                node_ids,
                len(group),
            )
            gradient = g_before_64.to(candidate.dtype)

        updates, next_log_scales, raw_gradient = network.forward_packed_raw(
            gradient, last_g, last_u, log_s, pinned, lengths, node_ids, graph
        )
        proposal = candidate + updates
        if bool(pinned.any()):
            proposal = torch.where(pinned[:, None], pin_targets, proposal)

        with torch.no_grad():
            e_after_64, g_after_64 = snh_tet_energy_and_grad(
                proposal,
                tets,
                dm_inv,
                volume,
                mu,
                lam,
                vertex_mass,
                inv_dt2,
                inertial,
                gravity_vec,
                rest,
                tet_mesh_ids,
                node_ids,
                len(group),
            )
            e_after = e_after_64.to(candidate.dtype)
            g_after = g_after_64.to(candidate.dtype)
            if bool(pinned.any()):
                g_after = g_after.masked_fill(pinned[:, None], 0.0)

        # Validate finiteness per episode (energy, proposal, proposal gradient, log_scales)
        ep_ok: list[bool] = []
        v_off = 0
        for row, nv in enumerate(sizes):
            sl = slice(v_off, v_off + nv)
            v_off += nv
            ok = (
                bool(torch.isfinite(e_after[row]).item())
                and bool(torch.isfinite(proposal[sl]).all().item())
                and bool(torch.isfinite(g_after[sl]).all().item())
                and bool(torch.isfinite(next_log_scales[row]).all().item())
                and float(next_log_scales[row].max().item()) <= 20.0
            )
            ep_ok.append(ok)

        if not all(ep_ok):
            valid_slots = [s for s, ok in zip(active_slots, ep_ok, strict=True) if ok]
            return _run_subset(valid_slots)

        losses = _TotalSyntheticEnergy.apply(proposal, e_after, g_after, node_ids)
        results: list[SyntheticStepResult] = []
        v_off = 0
        with torch.no_grad():
            for row, (slot, ep, nv) in enumerate(zip(active_slots, group, sizes, strict=True)):
                sl = slice(v_off, v_off + nv)
                v_off += nv
                prop_i = proposal[sl].detach()
                actual_u = prop_i - ep.candidate
                raw_g_i = raw_gradient[sl].detach()
                ls_i = next_log_scales[row : row + 1].detach()
                inv_b = tet_inverted_fraction(ep.candidate, ep.tets)
                inv_a = tet_inverted_fraction(prop_i, ep.tets)
                edge_ratios = (prop_i[ep.edges[:, 1]] - prop_i[ep.edges[:, 0]]).to(torch.float64).norm(
                    dim=-1
                ) / ep.rest_edge_length
                emax = float(edge_ratios.max().item())
                bad_thresh = max(4.0, 2.0 * ep.initial_max_edge_ratio)
                bad_frac = float(((edge_ratios > bad_thresh) | (edge_ratios < 1.0 / bad_thresh)).to(torch.float64).mean().item())
                results.append(
                    SyntheticStepResult(
                        slot=slot,
                        proposal=prop_i,
                        raw_gradient=raw_g_i,
                        actual_update=actual_u,
                        log_scale=ls_i,
                        energy_val=float(e_after[row].item()),
                        inverted_before=inv_b,
                        inverted_after=inv_a,
                        max_edge_ratio=emax,
                        bad_edge_fraction=bad_frac,
                    )
                )
        return results, losses

    results, losses = _run_subset(selected)
    if losses is not None:
        losses.sum().backward()
    grads = (
        static_grads
        if static_grads is not None
        else [p.grad for p in network.parameters() if p.grad is not None]
    )
    finite = not grads or bool(_grads_finite_tensor(grads))
    return results, (losses.detach() if losses is not None else None), finite


def accept_synthetic_results(
    pool: SyntheticTetPool,
    selected: list[int],
    results: list[SyntheticStepResult],
    finite: bool,
) -> dict[str, str]:
    """Update synthetic pool episodes after a step and return {str(slot): reset_reason}."""
    reasons: dict[str, str] = {}
    by_slot = {r.slot: r for r in results}
    for slot in selected:
        if slot not in by_slot:
            pool.reset(slot)
            reasons[str(slot)] = "invalid_proposal"
            continue
        if not finite:
            pool.reset(slot)
            reasons[str(slot)] = "nonfinite_gradient"
            continue
        r = by_slot[slot]
        ep = pool.episodes[slot]
        ep.candidate = r.proposal
        ep.history = SyntheticHistory(
            last_gradient=r.raw_gradient.unsqueeze(0),
            last_update=r.actual_update.unsqueeze(0),
            log_scale=r.log_scale,
        )
        ep.iteration += 1
        max_allowed = max(
            float(GENERATOR_SPEC["max_edge_ratio_reset_floor"]),
            float(GENERATOR_SPEC["max_edge_ratio_reset_mult"]) * ep.initial_max_edge_ratio,
        )
        if r.max_edge_ratio > max_allowed or r.bad_edge_fraction > float(GENERATOR_SPEC["max_bad_edge_fraction_reset"]):
            pool.reset(slot)
            reasons[str(slot)] = "bad_edges"
        elif ep.iteration >= ep.budget_k:
            pool.reset(slot)
            reasons[str(slot)] = "horizon"
    return reasons
