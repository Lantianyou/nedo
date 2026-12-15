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


def _build_kuhn_xor_templates() -> tuple[tuple[tuple[int, int, int, int], ...], ...]:
    """Precompute the 8 3-bit corner-XOR Kuhn templates (mask in 0..7), all strictly positive det=+1."""
    templates: list[tuple[tuple[int, int, int, int], ...]] = []
    for mask in range(8):
        parity = ((mask >> 2) & 1) ^ ((mask >> 1) & 1) ^ (mask & 1)
        tets_m: list[tuple[int, int, int, int]] = []
        for c0, c1, c2, c3 in _KUHN_TETS:
            v0, v1, v2, v3 = c0 ^ mask, c1 ^ mask, c2 ^ mask, c3 ^ mask
            if parity:
                v2, v3 = v3, v2
            tets_m.append((v0, v1, v2, v3))
        templates.append(tuple(tets_m))
    return tuple(templates)


_KUHN_XOR_TEMPLATES: tuple[tuple[tuple[int, int, int, int], ...], ...] = _build_kuhn_xor_templates()

REGIMES: tuple[str, ...] = ("near_stationary", "moderate", "strong_distortion", "tangled")
REGIME_PROBS: tuple[float, ...] = (0.25, 0.35, 0.25, 0.15)
SEVERE_REGIMES: tuple[str, ...] = ("strong_distortion", "tangled")
BUDGET_POLICY_RANDOM = "random_10_20_30"
BUDGET_POLICY_SEVERE_30 = "severe_fixed_30"
BUDGET_POLICIES: tuple[str, ...] = (BUDGET_POLICY_RANDOM, BUDGET_POLICY_SEVERE_30)
SEVERE_FIXED_BUDGET_K: int = 30
TOPOLOGY_POLICY_FIXED = "fixed_kuhn"
TOPOLOGY_POLICY_SLAB_FLIP_50 = "slab_flip_50"
TOPOLOGY_POLICIES: tuple[str, ...] = (TOPOLOGY_POLICY_FIXED, TOPOLOGY_POLICY_SLAB_FLIP_50)
TOPOLOGY_HASH_SPEC = "stateless_sha256_slab_xor_v1"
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


def resolve_effective_budget(regime: str, raw_budget_k: int, budget_policy: str | None) -> int:
    """Resolve effective episode iteration budget from (regime, raw_budget_k, budget_policy)."""
    if budget_policy is None or budget_policy == BUDGET_POLICY_RANDOM:
        return int(raw_budget_k)
    if budget_policy == BUDGET_POLICY_SEVERE_30:
        if regime in SEVERE_REGIMES:
            return SEVERE_FIXED_BUDGET_K
        return int(raw_budget_k)
    raise ValueError(f"unknown synthetic budget_policy: {budget_policy!r}")


def _hash_bit(key: str) -> int:
    return hashlib.sha256(key.encode()).digest()[0] & 1


def scheduled_topology_flipped_branch(
    seed: int,
    slot: int,
    slot_ep_seq: int,
    tag: str,
    topology_policy: str | None,
) -> bool:
    """Stateless exogenous 1/2 branch decision keyed by (tag, seed, slot, slot_ep_seq)."""
    if topology_policy is None or topology_policy == TOPOLOGY_POLICY_FIXED:
        return False
    if topology_policy == TOPOLOGY_POLICY_SLAB_FLIP_50:
        return bool(_hash_bit(f"{tag}:{TOPOLOGY_HASH_SPEC}:branch:{seed}:{slot}:{slot_ep_seq}"))
    raise ValueError(f"unknown synthetic topology_policy: {topology_policy!r}")


def sample_topology_slab_bits(
    topology_policy: str | None,
    nx: int,
    ny: int,
    nz: int,
    *,
    seed: int,
    slot: int,
    slot_ep_seq: int,
    tag: str = "domain-study-v1-tet",
) -> tuple[bool, tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Statelessly sample (flipped_branch, fx, fy, fz) without touching torch RNG.

    - fixed_kuhn or None: always (False, zeros(nx), zeros(ny), zeros(nz)).
    - slab_flip_50:
      - 1/2 probability: keep fixed Kuhn (False, zeros).
      - 1/2 probability: draw independent axis-slab flip bits fx[i], fy[j], fz[k] in {0, 1}.
    Because cell (i, j, k) uses mask (fx[i], fy[j], fz[k]), the two tangential bits match on both
    sides of every shared internal quad face, guaranteeing watertight conforming triangulation.
    """
    if min(nx, ny, nz) < 1:
        raise ValueError("grid dimensions must be >= 1")
    flipped_branch = scheduled_topology_flipped_branch(seed, slot, slot_ep_seq, tag, topology_policy)
    if not flipped_branch:
        return False, (0,) * nx, (0,) * ny, (0,) * nz
    fx = tuple(_hash_bit(f"{tag}:{TOPOLOGY_HASH_SPEC}:x:{seed}:{slot}:{slot_ep_seq}:{i}") for i in range(nx))
    fy = tuple(_hash_bit(f"{tag}:{TOPOLOGY_HASH_SPEC}:y:{seed}:{slot}:{slot_ep_seq}:{j}") for j in range(ny))
    fz = tuple(_hash_bit(f"{tag}:{TOPOLOGY_HASH_SPEC}:z:{seed}:{slot}:{slot_ep_seq}:{k}") for k in range(nz))
    return True, fx, fy, fz


def slab_bits_topology_stats(
    fx: tuple[int, ...],
    fy: tuple[int, ...],
    fz: tuple[int, ...],
) -> tuple[bool, float]:
    """Return (differs_from_fixed_kuhn, flipped_cell_fraction).

    In a unit cube, XOR mask 0 (identity) and XOR mask 7 (central inversion) produce the exact same
    set of 6 Kuhn tetrahedra and undirected edge graph, whereas masks 1..6 change the body diagonal
    and edge graph. Thus the mesh differs geometrically from fixed Kuhn iff not all slab bits equal.
    """
    differs = len(set(fx) | set(fy) | set(fz)) > 1
    if not differs:
        return False, 0.0
    nx, ny, nz = len(fx), len(fy), len(fz)
    total = nx * ny * nz
    n_changed = 0
    for bx in fx:
        for by in fy:
            for bz in fz:
                if not (bx == by == bz):
                    n_changed += 1
    return True, n_changed / total


def generator_spec(
    overshoot_multiplier: float | None = None,
    *,
    budget_policy: str | None = None,
    topology_policy: str | None = None,
) -> dict[str, Any]:
    """Return immutable generator specification for v1, v2 overshoot-recovery, v3 budget-allocation, or v4 topology mode."""
    if overshoot_multiplier is not None and (budget_policy is not None or topology_policy is not None):
        raise ValueError("overshoot_multiplier is mutually exclusive with budget_policy and topology_policy")
    spec = dict(GENERATOR_SPEC)
    if topology_policy is not None:
        if topology_policy not in TOPOLOGY_POLICIES:
            raise ValueError(f"unknown topology_policy: {topology_policy!r}")
        eff_budget_policy = BUDGET_POLICY_RANDOM if budget_policy is None else budget_policy
        if eff_budget_policy not in BUDGET_POLICIES:
            raise ValueError(f"unknown budget_policy: {eff_budget_policy!r}")
        spec.update(
            {
                "version": "procedural-tet-snh-topology-v4",
                "grid_subdivision": (
                    "kuhn_6tet_positive_det"
                    if topology_policy == TOPOLOGY_POLICY_FIXED
                    else "kuhn_6tet_or_slab_xor_50_50_positive_det"
                ),
                "rng_isolation": "separated_schedule_and_per_slot_episode_v1",
                "budget_policy": eff_budget_policy,
                "raw_budget_draw_preserved": True,
                "severe_regimes": list(SEVERE_REGIMES),
                "severe_effective_budget_k": SEVERE_FIXED_BUDGET_K
                if eff_budget_policy == BUDGET_POLICY_SEVERE_30
                else None,
                "topology_policy": topology_policy,
                "topology_hash_spec": TOPOLOGY_HASH_SPEC,
                "topology_flipped_branch_prob": 0.5 if topology_policy == TOPOLOGY_POLICY_SLAB_FLIP_50 else 0.0,
                "overshoot_multiplier": None,
                "inversion_penalty": False,
            }
        )
        return spec
    if budget_policy is not None:
        if budget_policy not in BUDGET_POLICIES:
            raise ValueError(f"unknown budget_policy: {budget_policy!r}")
        spec.update(
            {
                "version": "procedural-tet-snh-distortion-budget-v3",
                "rng_isolation": "separated_schedule_and_per_slot_episode_v1",
                "budget_policy": budget_policy,
                "raw_budget_draw_preserved": True,
                "severe_regimes": list(SEVERE_REGIMES),
                "severe_effective_budget_k": SEVERE_FIXED_BUDGET_K
                if budget_policy == BUDGET_POLICY_SEVERE_30
                else None,
                "overshoot_multiplier": None,
                "inversion_penalty": False,
            }
        )
        return spec
    if overshoot_multiplier is None:
        return spec
    spec.update(
        {
            "version": "procedural-tet-snh-overshoot-recovery-v2",
            "rng_isolation": "separated_schedule_and_per_slot_episode_v1",
            "overshoot_schedule": "exogenous_uniform_once_per_episode_iter_1_to_k_minus_1",
            "overshoot_multiplier": float(overshoot_multiplier),
            "overshoot_free_vertices_only": True,
            "overshoot_last_gradient_preserved": True,
            "overshoot_last_update_physical_displacement": True,
            "overshoot_log_scale_shift": "add_log_multiplier",
            "overshoot_recompute_snh_gradient": True,
            "overshoot_detach_cross_step": True,
        }
    )
    return spec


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


def _build_kuhn_hex_tet_mesh_with_info(
    nx: int,
    ny: int,
    nz: int,
    extents: tuple[float, float, float],
    gen: torch.Generator,
    jitter_frac: float = 0.12,
    *,
    slab_flips: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Generate a Kuhn or conforming slab-XOR hexahedral tetrahedral mesh with strictly positive orientation.

    Returns:
        rest: (V, 3) float64 rest vertex positions (centered at origin, randomly rotated in SO(3)).
        tets: (T, 4) int64 tetrahedron vertex indices with det(Dm) > 0 for every tet.
        jitter_accepted: bool indicating whether random vertex jitter satisfied the min-det guard.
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
    if slab_flips is None:
        kuhn = torch.tensor(_KUHN_TETS, dtype=torch.long)  # (6, 4)
        tets = corners[:, kuhn].reshape(-1, 4)  # (6*C, 4)
    else:
        fx, fy, fz = slab_flips
        if len(fx) != nx or len(fy) != ny or len(fz) != nz:
            raise ValueError(f"slab_flips lengths {(len(fx), len(fy), len(fz))} != grid {(nx, ny, nz)}")
        if any(b not in (0, 1) for b in (*fx, *fy, *fz)):
            raise ValueError("slab_flips entries must be binary (0 or 1)")
        if not any(fx) and not any(fy) and not any(fz):
            kuhn = torch.tensor(_KUHN_TETS, dtype=torch.long)
            tets = corners[:, kuhn].reshape(-1, 4)
        else:
            fx_t = torch.tensor(fx, dtype=torch.long)
            fy_t = torch.tensor(fy, dtype=torch.long)
            fz_t = torch.tensor(fz, dtype=torch.long)
            cell_masks = ((fx_t[:, None, None] << 2) | (fy_t[None, :, None] << 1) | fz_t[None, None, :]).reshape(-1)
            templates = torch.tensor(_KUHN_XOR_TEMPLATES, dtype=torch.long)  # (8, 6, 4)
            local_tets = templates[cell_masks]  # (C, 6, 4)
            tets = torch.gather(corners[:, None, :].expand(-1, 6, -1), 2, local_tets).reshape(-1, 4)

    # Apply bounded random vertex jitter (strictly preserving positive tet volumes)
    jitter_accepted = False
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
            jitter_accepted = True

    # Random SO(3) orientation & zero mean
    rot = random_so3_matrix(gen)
    rest = (rest - rest.mean(dim=0, keepdim=True)) @ rot.T

    # Strict positive reference orientation check
    dm = (rest[tets][:, 1:] - rest[tets][:, :1]).transpose(1, 2)
    det = torch.linalg.det(dm)
    if not bool((det > 0).all()):
        raise ValueError("generated rest mesh contains non-positive tetrahedron volume")
    return rest, tets, jitter_accepted


def build_kuhn_hex_tet_mesh(
    nx: int,
    ny: int,
    nz: int,
    extents: tuple[float, float, float],
    gen: torch.Generator,
    jitter_frac: float = 0.12,
    *,
    slab_flips: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate a Kuhn-subdivided (or conforming slab-XOR) hexahedral tetrahedral mesh with strictly positive orientation.

    Returns:
        rest: (V, 3) float64 rest vertex positions (centered at origin, randomly rotated in SO(3)).
        tets: (T, 4) int64 tetrahedron vertex indices with det(Dm) > 0 for every tet.
    """
    rest, tets, _ = _build_kuhn_hex_tet_mesh_with_info(
        nx, ny, nz, extents, gen, jitter_frac=jitter_frac, slab_flips=slab_flips
    )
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
    slot: int = -1
    slot_ep_seq: int = 0
    overshoot_target_iter: int | None = None
    overshoot_applied: bool = False
    raw_budget_k: int = 0
    initial_physics_sha256: str = ""
    connectivity_sha256: str = ""
    topology_policy: str | None = None
    topology_flipped_branch: bool = False
    topology_differs_from_kuhn: bool = False
    flipped_cell_fraction: float = 0.0
    generation_attempt: int = 0
    jitter_accepted: bool = False

    def exposure_digest(self) -> str:
        h = hashlib.sha256()
        if self.overshoot_target_iter is None and self.slot < 0 and self.topology_policy is None:
            h.update(f"{self.episode_id}:{self.regime}:{self.bc_mode}:{self.iteration}:{self.budget_k}".encode())
            h.update(self.candidate.detach().cpu().numpy().tobytes())
            h.update(self.history.log_scale.detach().cpu().numpy().tobytes())
            return h.hexdigest()
        h.update(
            f"{self.episode_id}:{self.slot}:{self.slot_ep_seq}:{self.regime}:{self.bc_mode}:"
            f"{self.iteration}:{self.budget_k}:{self.overshoot_target_iter}:{int(self.overshoot_applied)}".encode()
        )
        if self.topology_policy is not None:
            h.update(f":{self.topology_policy}:{int(self.topology_flipped_branch)}:{self.connectivity_sha256}".encode())
        h.update(self.candidate.detach().cpu().numpy().tobytes())
        h.update(self.history.log_scale.detach().cpu().numpy().tobytes())
        h.update(self.history.last_update.detach().cpu().numpy().tobytes())
        h.update(self.history.last_gradient.detach().cpu().numpy().tobytes())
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
    *,
    topology_policy: str | None = None,
    topology_seed: int | None = None,
    topology_slot: int = -1,
    topology_slot_ep_seq: int = 0,
    topology_tag: str = "domain-study-v1-tet",
) -> SyntheticTetEpisode:
    """Procedurally generate one generic, positive-orientation, FP32-safe 3D elastic solid episode."""
    if topology_policy is not None:
        if topology_policy not in TOPOLOGY_POLICIES:
            raise ValueError(f"unknown topology_policy: {topology_policy!r}")
        if topology_seed is None:
            raise ValueError("topology_seed is required when topology_policy is specified")
    for attempt in range(32):
        nx, ny, nz = _sample_grid_shape(gen)
        char_len = _rand_log_uniform(gen, *GENERATOR_SPEC["length_scale_range_m"])
        raw_ar = [_rand_log_uniform(gen, *GENERATOR_SPEC["aspect_ratio_range"]) for _ in range(3)]
        gm_ar = (raw_ar[0] * raw_ar[1] * raw_ar[2]) ** (1.0 / 3.0)
        extents = (char_len * raw_ar[0] / gm_ar, char_len * raw_ar[1] / gm_ar, char_len * raw_ar[2] / gm_ar)
        jitter_frac = _rand_uniform(gen, 0.0, GENERATOR_SPEC["jitter_max_cell_frac"])

        if topology_policy is not None:
            assert topology_seed is not None
            flipped_branch, fx, fy, fz = sample_topology_slab_bits(
                topology_policy,
                nx,
                ny,
                nz,
                seed=topology_seed,
                slot=topology_slot,
                slot_ep_seq=topology_slot_ep_seq,
                tag=topology_tag,
            )
            slab_flips: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]] | None = (fx, fy, fz)
            topology_differs, flipped_cell_frac = slab_bits_topology_stats(fx, fy, fz)
        else:
            flipped_branch = False
            slab_flips = None
            topology_differs = False
            flipped_cell_frac = 0.0

        rest, tets, jitter_accepted = _build_kuhn_hex_tet_mesh_with_info(
            nx, ny, nz, extents, gen, jitter_frac=jitter_frac, slab_flips=slab_flips
        )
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
        raw_budget_k = int(budgets[int(torch.randint(0, len(budgets), (1,), generator=gen).item())])

        cand_f32_cpu = candidate_64.to(dtype=torch.float32)
        pin_targets_f32_cpu = pin_targets_64.to(dtype=torch.float32)
        phys_sha = episode_physical_input_sha256(
            rest=rest,
            tets=tets,
            mu=mu,
            lam=lam,
            vertex_mass=vertex_mass,
            inv_dt2=inv_dt2,
            gravity_vec=gravity_vec,
            pinned=pinned,
            pin_targets=pin_targets_f32_cpu,
            inertial=inertial_64,
            initial_candidate=cand_f32_cpu,
            regime=regime,
            bc_mode=bc_mode,
            grid_shape=(nx, ny, nz),
            raw_budget_k=raw_budget_k,
            young_modulus=young,
            poisson_ratio=nu,
            density=density,
            dt=dt,
        )
        conn_sha = episode_connectivity_sha256(grid_shape=(nx, ny, nz), tets=tets, edges=edges)
        cand_dev = cand_f32_cpu.to(device=device)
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
            pin_targets=pin_targets_f32_cpu.to(device=device),
            inertial=inertial_64.to(device=device),
            candidate=cand_dev,
            history=make_initial_history(cand_dev, initial_scale),
            graph=SimpleMeshGraph(graph.neighbors.to(device=device), graph.row_ptr.to(device=device)),
            budget_k=raw_budget_k,
            iteration=0,
            initial_max_edge_ratio=init_edge_max,
            young_modulus=young,
            poisson_ratio=nu,
            density=density,
            dt=dt,
            raw_budget_k=raw_budget_k,
            initial_physics_sha256=phys_sha,
            connectivity_sha256=conn_sha,
            topology_policy=topology_policy,
            topology_flipped_branch=flipped_branch,
            topology_differs_from_kuhn=topology_differs,
            flipped_cell_fraction=flipped_cell_frac,
            generation_attempt=attempt,
            jitter_accepted=jitter_accepted,
        )
    raise RuntimeError("failed to sample a numerically valid synthetic tet episode after 32 attempts")


def episode_physical_input_sha256(
    *,
    rest: torch.Tensor,
    tets: torch.Tensor,
    mu: torch.Tensor,
    lam: torch.Tensor,
    vertex_mass: torch.Tensor,
    inv_dt2: torch.Tensor,
    gravity_vec: torch.Tensor,
    pinned: torch.Tensor,
    pin_targets: torch.Tensor,
    inertial: torch.Tensor,
    initial_candidate: torch.Tensor,
    regime: str,
    bc_mode: str,
    grid_shape: tuple[int, int, int],
    raw_budget_k: int,
    young_modulus: float,
    poisson_ratio: float,
    density: float,
    dt: float,
) -> str:
    """Deterministic SHA-256 of an episode's immutable physical initial state and raw K draw.

    Independent of effective budget_policy, episode_id, device, or subsequent optimization steps.
    """
    h = hashlib.sha256()
    header = (
        f"phys-v1|{regime}|{bc_mode}|{grid_shape[0]}x{grid_shape[1]}x{grid_shape[2]}|"
        f"raw_k={int(raw_budget_k)}|E={young_modulus:.17g}|nu={poisson_ratio:.17g}|"
        f"rho={density:.17g}|dt={dt:.17g}\n"
    )
    h.update(header.encode())
    for tensor in (
        rest,
        tets,
        mu,
        lam,
        vertex_mass,
        inv_dt2,
        gravity_vec,
        pinned,
        pin_targets,
        inertial,
        initial_candidate,
    ):
        arr = tensor.detach().cpu().contiguous().numpy()
        h.update(f"{arr.dtype.str}:{arr.shape}:".encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def episode_connectivity_sha256(
    *,
    grid_shape: tuple[int, int, int],
    tets: torch.Tensor,
    edges: torch.Tensor,
) -> str:
    """Deterministic SHA-256 of an episode's topological connectivity (grid_shape, tets, unique undirected edges)."""
    h = hashlib.sha256()
    h.update(f"conn-v1|{grid_shape[0]}x{grid_shape[1]}x{grid_shape[2]}\n".encode())
    for tensor in (tets, edges):
        arr = tensor.detach().cpu().contiguous().numpy()
        h.update(f"{arr.dtype.str}:{arr.shape}:".encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def connectivity_batch_sha256(items: list[tuple[int, int, str]]) -> str:
    """Deterministic batch-level hash combining (slot, slot_ep_seq, connectivity_sha256) in slot order."""
    h = hashlib.sha256()
    for slot, seq, conn_sha in items:
        h.update(f"{int(slot)}:{int(seq)}:{conn_sha}\n".encode())
    return h.hexdigest()


def physical_batch_sha256(items: list[tuple[int, int, str]]) -> str:
    """Deterministic batch-level hash combining (slot, slot_ep_seq, initial_physics_sha256) in slot order."""
    h = hashlib.sha256()
    for slot, seq, phys_sha in items:
        h.update(f"{int(slot)}:{int(seq)}:{phys_sha}\n".encode())
    return h.hexdigest()


def regenerate_episode_signature(
    seed: int,
    slot: int,
    slot_ep_seq: int,
    tag: str,
) -> tuple[str, int, str]:
    """Independently regenerate (regime, raw_budget_k, initial_physics_sha256) on CPU from (seed, slot, seq, tag)."""
    gen = make_slot_episode_generator(seed, slot, slot_ep_seq, tag=tag)
    ep = generate_synthetic_tet_episode(gen, 0, torch.device("cpu"))
    return ep.regime, ep.raw_budget_k, ep.initial_physics_sha256


def regenerate_topology_episode_signature(
    seed: int,
    slot: int,
    slot_ep_seq: int,
    tag: str,
    topology_policy: str,
) -> tuple[str, int, str, str, bool, bool, int, bool]:
    """Independently regenerate topology & physical signature on CPU from (seed, slot, seq, tag, topology_policy)."""
    gen = make_slot_episode_generator(seed, slot, slot_ep_seq, tag=tag)
    ep = generate_synthetic_tet_episode(
        gen,
        0,
        torch.device("cpu"),
        topology_policy=topology_policy,
        topology_seed=seed,
        topology_slot=slot,
        topology_slot_ep_seq=slot_ep_seq,
        topology_tag=tag,
    )
    return (
        ep.regime,
        ep.raw_budget_k,
        ep.initial_physics_sha256,
        ep.connectivity_sha256,
        ep.topology_flipped_branch,
        ep.topology_differs_from_kuhn,
        ep.generation_attempt,
        ep.jitter_accepted,
    )


def _seed63(key: str) -> int:
    raw = hashlib.sha256(key.encode()).digest()
    return int.from_bytes(raw[:8], "little") & ((1 << 63) - 1)


def make_synthetic_generator(seed: int, tag: str = "domain-study-v1-tet") -> torch.Generator:
    """Create a completely independent deterministic CPU RNG for synthetic 3D elastic problems."""
    return torch.Generator(device="cpu").manual_seed(_seed63(f"{tag}:{seed}"))


def make_slot_episode_generator(
    seed: int,
    slot: int,
    slot_ep_seq: int,
    tag: str = "domain-study-v1-tet",
) -> torch.Generator:
    """Create an isolated deterministic CPU RNG keyed solely by (seed, slot, slot_ep_seq)."""
    return torch.Generator(device="cpu").manual_seed(_seed63(f"{tag}:slot-episode:{seed}:{slot}:{slot_ep_seq}"))


def scheduled_synthetic_slots(
    seed: int,
    synth_step_idx: int,
    pool_size: int,
    batch_size: int,
    tag: str = "domain-study-v1-tet",
) -> list[int]:
    """Deterministic exogenous synthetic slot schedule independent of episode resets."""
    gen = torch.Generator(device="cpu").manual_seed(_seed63(f"{tag}:schedule:{seed}:{synth_step_idx}"))
    return torch.randperm(pool_size, generator=gen)[:batch_size].tolist()


def scheduled_overshoot_iter(
    seed: int,
    slot: int,
    slot_ep_seq: int,
    budget_k: int,
    tag: str = "domain-study-v1-tet",
) -> int | None:
    """Exogenous uniform deterministic draw in {1, ..., budget_k - 1}, keyed by (seed, slot, slot_ep_seq)."""
    if budget_k <= 1:
        return None
    gen = torch.Generator(device="cpu").manual_seed(_seed63(f"{tag}:overshoot-draw:{seed}:{slot}:{slot_ep_seq}"))
    return int(torch.randint(1, budget_k, (1,), generator=gen).item())


class SyntheticTetPool:
    """Independent persistent pool of procedural 3D elastic solid episodes."""

    def __init__(
        self,
        pool_size: int,
        seed: int,
        device: torch.device,
        initial_scale: float = 1e-4,
        *,
        tag: str = "domain-study-v1-tet",
        separated_rng: bool = False,
        overshoot_multiplier: float | None = None,
        budget_policy: str | None = None,
        topology_policy: str | None = None,
    ) -> None:
        if overshoot_multiplier is not None and (budget_policy is not None or topology_policy is not None):
            raise ValueError("overshoot_multiplier is mutually exclusive with budget_policy and topology_policy")
        if overshoot_multiplier is not None:
            mult = float(overshoot_multiplier)
            if not (math.isfinite(mult) and mult >= 1.0):
                raise ValueError(f"overshoot_multiplier must be finite and >= 1.0, got {overshoot_multiplier!r}")
            overshoot_multiplier = mult
        if budget_policy is not None and budget_policy not in BUDGET_POLICIES:
            raise ValueError(f"unknown budget_policy: {budget_policy!r}")
        if topology_policy is not None and topology_policy not in TOPOLOGY_POLICIES:
            raise ValueError(f"unknown topology_policy: {topology_policy!r}")
        self.pool_size = int(pool_size)
        self.seed = int(seed)
        self.device = device
        self.initial_scale = float(initial_scale)
        self.tag = str(tag)
        self.overshoot_multiplier = overshoot_multiplier
        self.budget_policy = budget_policy
        self.topology_policy = topology_policy
        self.separated_rng = bool(
            separated_rng or overshoot_multiplier is not None or budget_policy is not None or topology_policy is not None
        )
        self.generator = make_synthetic_generator(seed, tag=self.tag)
        self.synth_step_idx = 0
        self.slot_episode_seq: list[int] = [0] * self.pool_size
        self.next_episode_id = 0
        self.resets = 0
        self.regime_counts: dict[str, int] = {r: 0 for r in REGIMES}
        self.episodes: list[SyntheticTetEpisode] = [self._new_episode(slot) for slot in range(self.pool_size)]

    def _new_episode(self, slot: int = -1) -> SyntheticTetEpisode:
        if self.separated_rng:
            if not 0 <= slot < self.pool_size:
                raise ValueError(f"separated_rng requires valid slot index, got {slot}")
            seq = self.slot_episode_seq[slot]
            self.slot_episode_seq[slot] += 1
            ep_gen = make_slot_episode_generator(self.seed, slot, seq, tag=self.tag)
            ep = generate_synthetic_tet_episode(
                ep_gen,
                self.next_episode_id,
                self.device,
                initial_scale=self.initial_scale,
                topology_policy=self.topology_policy,
                topology_seed=self.seed if self.topology_policy is not None else None,
                topology_slot=slot,
                topology_slot_ep_seq=seq,
                topology_tag=self.tag,
            )
            ep.slot = slot
            ep.slot_ep_seq = seq
            if self.budget_policy is not None:
                ep.budget_k = resolve_effective_budget(ep.regime, ep.raw_budget_k, self.budget_policy)
            if self.overshoot_multiplier is not None:
                ep.overshoot_target_iter = scheduled_overshoot_iter(
                    self.seed, slot, seq, ep.budget_k, tag=self.tag
                )
            ep.overshoot_applied = False
        else:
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
        if self.separated_rng:
            self.synth_step_idx += 1
            return scheduled_synthetic_slots(
                self.seed, self.synth_step_idx, self.pool_size, batch_size, tag=self.tag
            )
        return torch.randperm(self.pool_size, generator=self.generator)[:batch_size].tolist()

    def reset(self, slot: int) -> None:
        self.episodes[slot] = self._new_episode(slot)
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
    overshoot_triggered: bool = False


@dataclass
class _PreparedSlotStep:
    slot: int
    cand_in: torch.Tensor
    last_g_in: torch.Tensor
    last_u_in: torch.Tensor
    log_s_in: torch.Tensor
    input_ok: bool
    overshoot_triggered: bool
    g_post_free_64: torch.Tensor | None = None
    u_in_free_64: torch.Tensor | None = None
    overshoot_event: dict[str, Any] | None = None


def _finite_float_or_none(val: float | None) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return float(val)


def _cosine_fp64(a: torch.Tensor, b: torch.Tensor) -> float | None:
    na = float(a.square().sum().sqrt().item())
    nb = float(b.square().sum().sqrt().item())
    if not (math.isfinite(na) and math.isfinite(nb) and na > 0.0 and nb > 0.0):
        return None
    dot = float((a * b).sum().item())
    if not math.isfinite(dot):
        return None
    val = dot / (na * nb)
    if not math.isfinite(val):
        return None
    return max(-1.0, min(1.0, val))


def _ratio_or_none(num: float | None, den: float | None) -> float | None:
    if num is None or den is None or not (math.isfinite(num) and math.isfinite(den) and den > 0.0):
        return None
    val = num / den
    return val if math.isfinite(val) else None


def _single_episode_energy_and_grad(ep: SyntheticTetEpisode, positions: torch.Tensor) -> tuple[float, torch.Tensor]:
    z_t = torch.zeros(ep.tets.shape[0], dtype=torch.long, device=positions.device)
    z_v = torch.zeros(ep.rest.shape[0], dtype=torch.long, device=positions.device)
    e, g = snh_tet_energy_and_grad(
        positions,
        ep.tets,
        ep.dm_inv,
        ep.volume,
        ep.mu,
        ep.lam,
        ep.vertex_mass,
        ep.inv_dt2,
        ep.inertial,
        ep.gravity_vec,
        ep.rest,
        z_t,
        z_v,
        1,
    )
    return float(e[0].item()), g


def _prepare_slot_inputs(
    pool: SyntheticTetPool,
    selected: list[int],
) -> dict[int, _PreparedSlotStep]:
    """Prepare per-slot detached inputs ONCE before any sub-batch retries (single-application guarantee)."""
    prepared: dict[int, _PreparedSlotStep] = {}
    mult = pool.overshoot_multiplier
    with torch.no_grad():
        for slot in selected:
            ep = pool.episodes[slot]
            triggered = (
                mult is not None
                and ep.overshoot_target_iter is not None
                and ep.iteration == ep.overshoot_target_iter
                and not ep.overshoot_applied
            )
            if not triggered:
                prepared[slot] = _PreparedSlotStep(
                    slot=slot,
                    cand_in=ep.candidate.detach(),
                    last_g_in=ep.history.last_gradient[0].detach(),
                    last_u_in=ep.history.last_update[0].detach(),
                    log_s_in=ep.history.log_scale.detach(),
                    input_ok=True,
                    overshoot_triggered=False,
                )
                continue

            if ep.iteration < 1:
                raise RuntimeError(f"slot {slot}: overshoot triggered without history (iteration={ep.iteration})")

            assert mult is not None
            x_pre = ep.candidate.detach()
            u_prev = ep.history.last_update[0].detach()
            last_g_in = ep.history.last_gradient[0].detach()
            log_s_pre = ep.history.log_scale.detach()
            has_pins = bool(ep.pinned.any().item())
            u_prev_free = u_prev.masked_fill(ep.pinned[:, None], 0.0) if has_pins else u_prev

            if mult == 1.0:
                cand_in = x_pre
                last_u_in = u_prev
                log_s_in = log_s_pre
            else:
                cand_in = x_pre + (mult - 1.0) * u_prev_free
                if has_pins:
                    cand_in = torch.where(ep.pinned[:, None], ep.pin_targets, cand_in)
                last_u_in = mult * u_prev_free
                log_s_in = log_s_pre + math.log(mult)

            e_pre_val, g_pre_64 = _single_episode_energy_and_grad(ep, x_pre)
            g_pre_free_64 = g_pre_64.masked_fill(ep.pinned[:, None], 0.0) if has_pins else g_pre_64
            if mult == 1.0:
                e_post_val, g_post_64, g_post_free_64 = e_pre_val, g_pre_64, g_pre_free_64
            else:
                e_post_val, g_post_64 = _single_episode_energy_and_grad(ep, cand_in)
                g_post_free_64 = g_post_64.masked_fill(ep.pinned[:, None], 0.0) if has_pins else g_post_64

            g_post_32 = g_post_64.to(cand_in.dtype)
            input_ok = (
                bool(torch.isfinite(cand_in).all().item())
                and math.isfinite(e_post_val)
                and bool(torch.isfinite(g_post_free_64).all().item())
                and bool(torch.isfinite(g_post_32).all().item())
                and bool(torch.isfinite(last_u_in).all().item())
                and bool(torch.isfinite(log_s_in).all().item())
            )

            last_g_free_64 = (
                last_g_in.to(torch.float64).masked_fill(ep.pinned[:, None], 0.0)
                if has_pins
                else last_g_in.to(torch.float64)
            )
            u_prev_free_64 = u_prev_free.to(torch.float64)
            u_in_free_64 = (
                last_u_in.to(torch.float64).masked_fill(ep.pinned[:, None], 0.0)
                if has_pins
                else last_u_in.to(torch.float64)
            )

            g_norm_prev = _finite_float_or_none(float(last_g_free_64.square().sum().sqrt().item()))
            g_norm_pre = _finite_float_or_none(float(g_pre_free_64.square().sum().sqrt().item()))
            g_norm_post = _finite_float_or_none(float(g_post_free_64.square().sum().sqrt().item())) if input_ok else None
            u_prev_norm = _finite_float_or_none(float(u_prev_free_64.square().sum().sqrt().item()))
            u_in_norm = _finite_float_or_none(float(u_in_free_64.square().sum().sqrt().item()))
            e_pre_f = _finite_float_or_none(e_pre_val)
            e_post_f = _finite_float_or_none(e_post_val) if input_ok else None
            e_delta_f = _finite_float_or_none(e_post_f - e_pre_f) if (e_pre_f is not None and e_post_f is not None) else None
            inv_pre = tet_inverted_fraction(x_pre, ep.tets)
            inv_post = tet_inverted_fraction(cand_in, ep.tets) if input_ok else None

            event: dict[str, Any] = {
                "slot": slot,
                "episode_id": ep.episode_id,
                "slot_ep_seq": ep.slot_ep_seq,
                "regime": ep.regime,
                "iteration": ep.iteration,
                "budget_k": ep.budget_k,
                "target_iter": ep.overshoot_target_iter,
                "multiplier": float(mult),
                "exposed": bool(mult != 1.0),
                "input_valid": bool(input_ok),
                "accepted": False,
                "reset_reason": None,
                "energy_pre": e_pre_f,
                "energy_post": e_post_f,
                "energy_delta": e_delta_f,
                "energy_proposal": None,
                "proposal_energy_decreased_from_post": None,
                "proposal_energy_decreased_from_pre": None,
                "grad_norm_prev": g_norm_prev,
                "grad_norm_pre": g_norm_pre,
                "grad_norm_post": g_norm_post,
                "grad_norm_proposal": None,
                "grad_ratio_post_over_pre": _ratio_or_none(g_norm_post, g_norm_pre),
                "grad_ratio_post_over_prev": _ratio_or_none(g_norm_post, g_norm_prev),
                "grad_ratio_proposal_over_post": None,
                "cos_g_pre_prev": _cosine_fp64(g_pre_free_64, last_g_free_64),
                "cos_g_post_prev": _cosine_fp64(g_post_free_64, last_g_free_64) if input_ok else None,
                "cos_g_post_pre": _cosine_fp64(g_post_free_64, g_pre_free_64) if input_ok else None,
                "cos_g_proposal_post": None,
                "u_prev_norm": u_prev_norm,
                "u_in_norm": u_in_norm,
                "u_next_norm": None,
                "cos_u_next_u_in": None,
                "cos_u_next_neg_g_post": None,
                "log_scale_pre": float(log_s_pre.mean().item()),
                "log_scale_in": float(log_s_in.mean().item()),
                "log_scale_next": None,
                "log_scale_delta": None,
                "inverted_pre": inv_pre,
                "inverted_post": inv_post,
                "inverted_proposal": None,
            }
            prepared[slot] = _PreparedSlotStep(
                slot=slot,
                cand_in=cand_in,
                last_g_in=last_g_in,
                last_u_in=last_u_in,
                log_s_in=log_s_in,
                input_ok=input_ok,
                overshoot_triggered=True,
                g_post_free_64=g_post_free_64 if input_ok else None,
                u_in_free_64=u_in_free_64 if input_ok else None,
                overshoot_event=event,
            )
    return prepared


def _grads_finite_tensor(grads: list[torch.Tensor]) -> torch.Tensor:
    return torch.stack([torch.isfinite(g).all() for g in grads]).all()


def _pack_synthetic_batch(
    group: list[SyntheticTetEpisode],
    prepared_group: list[_PreparedSlotStep] | None = None,
):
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

    if prepared_group is None:
        candidate = torch.cat([ep.candidate for ep in group], dim=0)
        last_g = torch.cat([ep.history.last_gradient[0] for ep in group], dim=0)
        last_u = torch.cat([ep.history.last_update[0] for ep in group], dim=0)
        log_s = torch.cat([ep.history.log_scale for ep in group], dim=0)
    else:
        candidate = torch.cat([p.cand_in for p in prepared_group], dim=0)
        last_g = torch.cat([p.last_g_in for p in prepared_group], dim=0)
        last_u = torch.cat([p.last_u_in for p in prepared_group], dim=0)
        log_s = torch.cat([p.log_s_in for p in prepared_group], dim=0)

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
    overshoot_events_out: list[dict[str, Any]] | None = None,
) -> tuple[list[SyntheticStepResult], torch.Tensor | None, bool]:
    """Run one single-step truncated-energy training step on synthetic 3D elastic solid episodes.

    Preserves `static_grads` tensor identity in-place when provided, matching `_StaticGradTrainingBatch`.
    If `pool.overshoot_multiplier` is set, prepares any triggered overshoot inputs ONCE before sub-batch
    retries so sub-batch recomputation never re-applies the overshoot perturbation.
    """
    if static_grads is not None:
        torch._foreach_zero_(static_grads)
    else:
        network.zero_grad(set_to_none=True)

    if overshoot_events_out is not None:
        overshoot_events_out.clear()

    if not selected:
        return [], None, True

    prepared = _prepare_slot_inputs(pool, selected)
    if overshoot_events_out is not None:
        for s in selected:
            ev = prepared[s].overshoot_event
            if ev is not None:
                overshoot_events_out.append(ev)

    def _run_subset(active_slots: list[int]):
        if not active_slots:
            return [], None
        group = [pool.episodes[s] for s in active_slots]
        prep_group = [prepared[s] for s in active_slots]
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
        ) = _pack_synthetic_batch(group, prep_group)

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
            for row, (slot, ep, prep, nv) in enumerate(zip(active_slots, group, prep_group, sizes, strict=True)):
                sl = slice(v_off, v_off + nv)
                v_off += nv
                prop_i = proposal[sl].detach()
                # Physical displacement MUST be relative to the effective input position cand_in (x'), not pre-overshoot x
                actual_u = prop_i - prep.cand_in
                if bool(ep.pinned.any()):
                    actual_u = actual_u.masked_fill(ep.pinned[:, None], 0.0)
                raw_g_i = raw_gradient[sl].detach()
                ls_i = next_log_scales[row : row + 1].detach()
                inv_b = tet_inverted_fraction(prep.cand_in, ep.tets)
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
                        overshoot_triggered=prep.overshoot_triggered,
                    )
                )
                if prep.overshoot_event is not None:
                    ev = prep.overshoot_event
                    e_prop_f = _finite_float_or_none(float(e_after_64[row].item()))
                    g_prop_free_64 = (
                        g_after_64[sl].masked_fill(ep.pinned[:, None], 0.0)
                        if bool(ep.pinned.any())
                        else g_after_64[sl]
                    )
                    g_norm_prop = _finite_float_or_none(float(g_prop_free_64.square().sum().sqrt().item()))
                    u_next_free_64 = actual_u.to(torch.float64)
                    u_next_norm = _finite_float_or_none(float(u_next_free_64.square().sum().sqrt().item()))
                    ls_next_f = _finite_float_or_none(float(ls_i.mean().item()))
                    ev["energy_proposal"] = e_prop_f
                    ev["proposal_energy_decreased_from_post"] = (
                        bool(e_prop_f <= ev["energy_post"])
                        if (e_prop_f is not None and ev["energy_post"] is not None)
                        else None
                    )
                    ev["proposal_energy_decreased_from_pre"] = (
                        bool(e_prop_f <= ev["energy_pre"])
                        if (e_prop_f is not None and ev["energy_pre"] is not None)
                        else None
                    )
                    ev["grad_norm_proposal"] = g_norm_prop
                    ev["grad_ratio_proposal_over_post"] = _ratio_or_none(g_norm_prop, ev["grad_norm_post"])
                    ev["cos_g_proposal_post"] = (
                        _cosine_fp64(g_prop_free_64, prep.g_post_free_64)
                        if prep.g_post_free_64 is not None
                        else None
                    )
                    ev["u_next_norm"] = u_next_norm
                    ev["cos_u_next_u_in"] = (
                        _cosine_fp64(u_next_free_64, prep.u_in_free_64)
                        if prep.u_in_free_64 is not None
                        else None
                    )
                    ev["cos_u_next_neg_g_post"] = (
                        _cosine_fp64(u_next_free_64, -prep.g_post_free_64)
                        if prep.g_post_free_64 is not None
                        else None
                    )
                    ev["log_scale_next"] = ls_next_f
                    ev["log_scale_delta"] = (
                        _finite_float_or_none(ls_next_f - ev["log_scale_in"])
                        if ls_next_f is not None
                        else None
                    )
                    ev["inverted_proposal"] = inv_a
        return results, losses

    initial_active = [s for s in selected if prepared[s].input_ok]
    results, losses = _run_subset(initial_active)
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
    *,
    overshoot_events: list[dict[str, Any]] | None = None,
) -> dict[str, str]:
    """Update synthetic pool episodes after a step and return {str(slot): reset_reason}."""
    reasons: dict[str, str] = {}
    by_slot = {r.slot: r for r in results}
    ev_by_slot = {int(ev["slot"]): ev for ev in overshoot_events} if overshoot_events is not None else {}
    for slot in selected:
        ev = ev_by_slot.get(slot)
        if slot not in by_slot:
            pool.reset(slot)
            reasons[str(slot)] = "invalid_proposal"
            if ev is not None:
                ev["accepted"] = False
                ev["reset_reason"] = "invalid_proposal"
            continue
        if not finite:
            pool.reset(slot)
            reasons[str(slot)] = "nonfinite_gradient"
            if ev is not None:
                ev["accepted"] = False
                ev["reset_reason"] = "nonfinite_gradient"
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
        if r.overshoot_triggered:
            ep.overshoot_applied = True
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
        if ev is not None:
            ev["accepted"] = True
            ev["reset_reason"] = reasons.get(str(slot))
    return reasons
