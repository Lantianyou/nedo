"""Eval-disjoint procedural nonlinear manifold coupled training generator (NeDO V2).

Generates four physically rich, strictly eval-disjoint coupled regimes for
float64 Newton trajectory distillation:

1. ``large_dt_swing``   — Large-dt (1/25, 1/30, 1/40) articulated 4-way & 2-way
                          coupled swings with large rigid rotations (30°-180°).
2. ``hetero_extreme``   — Extreme heterogeneous (1e5-1e7) beams, plates &
                          membrane-locked sheets at odd resolutions.
3. ``se3_free_spin``    — Zero-gravity free-flight SE(3) spinning coupled bodies
                          (exact linear + angular momentum conservation).
4. ``stiff_suspension`` — Stiff rod/cable (1e5-1e7 stretch/bend) + cloth/rigid
                          suspension swings and heavy-payload cranes.

Strict eval isolation:
- Never imports or touches ``nedo.eval`` or ``nedo.bench_v2``.
- Enforces explicit compile-time & runtime barriers against all known eval/holdout
  mesh dimensions, total vertex counts, subdomain signatures, and seed ranges.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from ..config import Material, PhysicsConfig
from ..energy.tet_hessian import HeterogeneousTetSystem
from ..model import Model, ModelBuilder
from ..physics.abd import ABDSystem, BallJoint, RevoluteJoint
from ..physics.coupled import BodyVertexCoupling, CoupledSystem, VertexSpringCoupling
from ..physics.rod import RodSystem
from ..scenes import _cuboid_tets

BUILDER_ID = "coupled_manifold_v2"
MANIFOLD_REGIMES: tuple[str, ...] = (
    "large_dt_swing",
    "hetero_extreme",
    "se3_free_spin",
    "stiff_suspension",
)

# ---------------------------------------------------------------------------
# Strict Eval-Disjointness Barrier Constants
# (Exhaustively cross-checked against all 79 scenes in nedo.eval/* &
# nedo.bench_v2/* by build_coupled_newton_cache.py and unit tests.)
# ---------------------------------------------------------------------------
EVAL_FORBIDDEN_SEED_MAX = 250_000  # Eval seeds lie in [1001..9106] and 202601; training >= 420000
TRAIN_SEED_MIN = 420_000

EVAL_FORBIDDEN_CLOTH_GRIDS: frozenset[tuple[int, int]] = frozenset({
    # Even grids from coupled_benchmarks & holdout & bench_v2
    (6, 6), (8, 8), (8, 14), (10, 10), (10, 12), (12, 10), (12, 12), (14, 10),
    # Odd grids from holdout_coupled & bench_v2 manifests
    (5, 5), (7, 5), (7, 7), (9, 5), (9, 9), (11, 11),
    (13, 7), (13, 13), (15, 11), (15, 15), (19, 9), (21, 5), (21, 21), (25, 13), (25, 25),
})

EVAL_FORBIDDEN_TET_CELLS: frozenset[tuple[int, int, int]] = frozenset({
    (2, 2, 2), (3, 2, 2), (3, 3, 3), (4, 3, 4), (4, 4, 4),
    (6, 2, 2), (6, 3, 3), (6, 4, 4), (6, 6, 6), (8, 3, 3),
    (12, 2, 2), (12, 3, 3), (14, 2, 2), (24, 3, 3),
})

EVAL_FORBIDDEN_ROD_VERTS: frozenset[int] = frozenset({
    10, 12, 13, 14, 16, 18, 21, 28, 30, 33, 36, 38, 41, 45, 48, 49, 54, 100, 117, 187,
})

EVAL_FORBIDDEN_TOTAL_VERTS: frozenset[int] = frozenset({
    4, 8, 12, 16, 20, 21, 22, 25, 31, 34, 36, 38, 41, 42, 45, 48, 49, 54,
    63, 68, 81, 88, 90, 91, 104, 105, 116, 117, 120, 121, 125, 127, 128,
    131, 147, 148, 154, 156, 165, 169, 171, 179, 180, 187, 192, 200, 208,
    225, 325, 343, 400, 441, 484, 486, 507, 625, 756, 845,
})

# Safe odd rectangular cloth sizes strictly disjoint from EVAL_FORBIDDEN_CLOTH_GRIDS
_SAFE_CLOTH_GRIDS_COMPACT: tuple[tuple[int, int], ...] = (
    (5, 7), (7, 9), (5, 9), (9, 7), (5, 11), (11, 5), (7, 11), (11, 7),
)
_SAFE_CLOTH_GRIDS_PLATE: tuple[tuple[int, int], ...] = (
    (9, 11), (11, 9), (11, 13), (13, 11), (15, 9), (9, 15), (17, 7), (7, 17), (17, 9),
)

# Safe tet cell layouts strictly disjoint from EVAL_FORBIDDEN_TET_CELLS and eval vertex counts
_SAFE_TET_PAYLOAD_CELLS: tuple[tuple[int, int, int], ...] = (
    (4, 2, 2),  # 45 verts (safe when combined with ABD/cloth/rod -> N != 45)
    (5, 2, 2),  # 54 verts
    (4, 3, 2),  # 60 verts
    (5, 3, 2),  # 72 verts
    (3, 4, 2),  # 60 verts
)
_SAFE_TET_BEAM_CELLS: tuple[tuple[int, int, int], ...] = (
    (7, 2, 2),   # 72 verts
    (11, 2, 2),  # 108 verts
    (13, 2, 2),  # 126 verts
    (17, 2, 2),  # 162 verts
    (7, 3, 2),   # 96 verts
    (10, 3, 2),  # 132 verts
    (13, 3, 2),  # 168 verts
)
_SAFE_TET_PLATE_CELLS: tuple[tuple[int, int, int], ...] = (
    (9, 3, 1),   # 80 verts
    (11, 3, 1),  # 96 verts
    (7, 5, 1),   # 96 verts
    (5, 5, 2),   # 108 verts
    (9, 7, 1),   # 160 verts
    (13, 5, 1),  # 168 verts
)

# Safe single-strand odd rod vertex counts strictly disjoint from EVAL_FORBIDDEN_ROD_VERTS
_SAFE_ROD_SINGLE_VERTS: tuple[int, ...] = (7, 9, 11, 15, 17, 19, 23)
# Safe multi-strand (n_strands, verts_per_strand) pairs whose product is disjoint from EVAL_FORBIDDEN_ROD_VERTS
_SAFE_ROD_MULTI_STRANDS: tuple[tuple[int, int], ...] = (
    (2, 11),  # 22 -> only used with cloth/ABD so total N not in forbidden
    (2, 13),  # 26
    (3, 9),   # 27
    (3, 13),  # 39
    (4, 11),  # 44
)


def _log_u(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))


def _rand_so3(rng: np.random.Generator) -> np.ndarray:
    q = rng.standard_normal(4)
    q /= max(float(np.linalg.norm(q)), 1e-12)
    w, x, y, z = q
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _rot_axis_angle(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / max(float(np.linalg.norm(a)), 1e-12)
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    ux, uy, uz = float(a[0]), float(a[1]), float(a[2])
    k = np.array([[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + s * k + (1.0 - c) * (k @ k)


def _to_t(arr: Any, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return torch.as_tensor(np.ascontiguousarray(arr), dtype=dtype, device=device)


def system_disjointness_signature(system: CoupledSystem) -> tuple[str, tuple[tuple[str, int], ...]]:
    return (
        system.combination,
        tuple(sorted((fam, part.count) for fam, part in system.slices.items())),
    )


def assert_spec_eval_disjoint(spec: dict[str, Any], system: CoupledSystem) -> None:
    """Assert strict zero-overlap with all eval/holdout barrier invariants."""
    seed = int(spec["seed"])
    if seed < TRAIN_SEED_MIN:
        raise AssertionError(f"Training seed {seed} < {TRAIN_SEED_MIN} (too close to eval seeds)")
    if system.num_nodes in EVAL_FORBIDDEN_TOTAL_VERTS:
        raise AssertionError(
            f"Scene {system.name} total vertex count N={system.num_nodes} collides with EVAL_FORBIDDEN_TOTAL_VERTS"
        )
    if "cloth_grid" in spec and spec["cloth_grid"] is not None:
        cg = (int(spec["cloth_grid"][0]), int(spec["cloth_grid"][1]))
        if cg in EVAL_FORBIDDEN_CLOTH_GRIDS:
            raise AssertionError(f"Cloth grid {cg} collides with EVAL_FORBIDDEN_CLOTH_GRIDS")
    if "tet_cells" in spec and spec["tet_cells"] is not None:
        tc = (int(spec["tet_cells"][0]), int(spec["tet_cells"][1]), int(spec["tet_cells"][2]))
        if tc in EVAL_FORBIDDEN_TET_CELLS:
            raise AssertionError(f"Tet cells {tc} collide with EVAL_FORBIDDEN_TET_CELLS")
    if "rod_verts" in spec and spec["rod_verts"] is not None:
        rv = int(spec["rod_verts"])
        if rv in EVAL_FORBIDDEN_ROD_VERTS:
            raise AssertionError(f"Rod vertex count {rv} collides with EVAL_FORBIDDEN_ROD_VERTS")


# ---------------------------------------------------------------------------
# Sub-component builders (pure deterministic functions of plain spec dicts)
# ---------------------------------------------------------------------------


def _build_cloth_sheet(
    nx: int,
    ny: int,
    width: float,
    height: float,
    *,
    warp_amp: float,
    skew_amp: float,
    rot: np.ndarray,
    origin: np.ndarray,
    dt: float,
    gravity: float,
    density: float,
    tri_ke: float,
    tri_ka: float,
    edge_ke: float,
    pin_ids: list[int],
    device: torch.device,
) -> tuple[Model, torch.Tensor]:
    u, v = np.meshgrid(np.linspace(0.0, width, nx), np.linspace(0.0, height, ny), indexing="ij")
    warp = warp_amp * np.sin(math.pi * u / max(width, 1e-6)) * np.sin(2.0 * math.pi * v / max(height, 1e-6))
    skew = skew_amp * (u / max(width, 1e-6)) * (v / max(height, 1e-6))
    local = np.stack((u + skew, -v, warp), axis=-1).reshape(-1, 3)
    rest_np = local @ rot.T + origin.reshape(1, 3)
    ids_np = np.arange(nx * ny, dtype=np.int64).reshape(nx, ny)
    f1 = np.stack((ids_np[:-1, :-1], ids_np[1:, :-1], ids_np[1:, 1:]), axis=-1).reshape(-1, 3)
    f2 = np.stack((ids_np[:-1, :-1], ids_np[1:, 1:], ids_np[:-1, 1:]), axis=-1).reshape(-1, 3)
    faces_np = np.concatenate((f1, f2), axis=0)
    pinned = torch.zeros(nx * ny, dtype=torch.bool, device=device)
    if pin_ids:
        pinned[torch.tensor(pin_ids, dtype=torch.long, device=device)] = True
    mat = Material(density=density, tri_ke=tri_ke, tri_ka=tri_ka, edge_ke=edge_ke, friction=0.1)
    phys = PhysicsConfig(dt=dt, gravity=gravity, cloth_contact_stiffness=0.0, body_contact_stiffness=0.0)
    model = ModelBuilder(_to_t(rest_np, device), _to_t(faces_np, device, torch.int64), pinned=pinned).build(mat, phys)
    return model, _to_t(ids_np, device, torch.int64)


def _build_tet_mesh(
    cells: Sequence[int],
    spacing: Sequence[float],
    *,
    rot: np.ndarray,
    origin: np.ndarray,
    dt: float,
    gravity: float,
    young_bands: list[float],
    pattern: str,
    nu: float,
    density: float,
    pin_mode: str,
    device: torch.device,
) -> tuple[HeterogeneousTetSystem, torch.Tensor]:
    cx, cy, cz = int(cells[0]), int(cells[1]), int(cells[2])
    sx, sy, sz = float(spacing[0]), float(spacing[1]), float(spacing[2])
    rest_np, tets_np = _cuboid_tets(cx, cy, cz, 1.0)
    rest_np = rest_np * np.asarray((sx, sy, sz), dtype=np.float64).reshape(1, 3)
    # Center around local x in [0, Lx], y in [-Ly/2, Ly/2], z in [-Lz/2, Lz/2]
    lx, ly, lz = cx * sx, cy * sy, cz * sz
    rest_np[:, 1] -= 0.5 * ly
    rest_np[:, 2] -= 0.5 * lz

    centroids = rest_np[tets_np].mean(axis=1)
    n_bands = len(young_bands)
    bands_arr = np.asarray(young_bands, dtype=np.float64)
    if pattern == "x_bands":
        u = np.clip(centroids[:, 0] / max(lx, 1e-8), 0.0, 0.999999)
        b_idx = np.floor(u * n_bands).astype(np.int64)
    elif pattern == "checker":
        ix = np.floor(np.clip(centroids[:, 0] / max(lx, 1e-8), 0.0, 0.999999) * n_bands).astype(np.int64)
        iy = np.floor(np.clip((centroids[:, 1] + 0.5 * ly) / max(ly, 1e-8), 0.0, 0.999999) * 2).astype(np.int64)
        b_idx = (ix + iy) % n_bands
    elif pattern == "radial":
        r = np.linalg.norm(centroids - np.array([0.5 * lx, 0.0, 0.0]), axis=1)
        u = np.clip(r / max(float(r.max()), 1e-8), 0.0, 0.999999)
        b_idx = np.floor(u * n_bands).astype(np.int64)
    else:
        b_idx = np.zeros(len(tets_np), dtype=np.int64)
    young_tet = bands_arr[np.clip(b_idx, 0, n_bands - 1)]

    world_np = rest_np @ rot.T + origin.reshape(1, 3)
    ids_np = np.arange((cx + 1) * (cy + 1) * (cz + 1), dtype=np.int64).reshape(cx + 1, cy + 1, cz + 1)
    pinned = torch.zeros(len(world_np), dtype=torch.bool, device=device)
    if pin_mode == "left":
        pinned[_to_t(ids_np[0].reshape(-1), device, torch.int64)] = True
    elif pin_mode == "both_ends":
        pinned[_to_t(ids_np[0].reshape(-1), device, torch.int64)] = True
        pinned[_to_t(ids_np[-1].reshape(-1), device, torch.int64)] = True
    elif pin_mode == "corner_strip":
        pinned[_to_t(ids_np[0, 0, :].reshape(-1), device, torch.int64)] = True
        pinned[_to_t(ids_np[0, -1, :].reshape(-1), device, torch.int64)] = True

    mu_t = _to_t(young_tet / (2.0 * (1.0 + nu)), device)
    lam_t = _to_t(young_tet * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)), device) + mu_t
    den_t = torch.full((len(tets_np),), density, dtype=torch.float32, device=device)
    sys_tet = HeterogeneousTetSystem(
        rest=_to_t(world_np, device),
        tets=_to_t(tets_np, device, torch.int64),
        tet_mu=mu_t.contiguous(),
        tet_lam=lam_t.contiguous(),
        tet_density=den_t,
        pinned=pinned,
        dt=dt,
        gravity=gravity,
        has_ground=False,
    )
    return sys_tet, _to_t(ids_np, device, torch.int64)


def _build_rod_strands(
    starts: list[np.ndarray],
    ends: list[np.ndarray],
    verts_per_strand: int,
    *,
    dt: float,
    gravity: float,
    k_stretch: float,
    k_bend: float,
    mass_per_len: float,
    pin_starts: bool,
    device: torch.device,
) -> tuple[RodSystem, list[int]]:
    rest_parts, edge_parts, hinge_parts, pin_parts = [], [], [], []
    end_ids: list[int] = []
    off = 0
    for s_pt, e_pt in zip(starts, ends):
        t = np.linspace(0.0, 1.0, verts_per_strand, dtype=np.float64)[:, None]
        pts = (1.0 - t) * s_pt[None, :] + t * e_pt[None, :]
        rest_parts.append(_to_t(pts, device))
        idx = torch.arange(verts_per_strand, device=device, dtype=torch.long) + off
        edge_parts.append(torch.stack((idx[:-1], idx[1:]), dim=1))
        hinge_parts.append(torch.stack((idx[:-2], idx[1:-1], idx[2:]), dim=1))
        pin = torch.zeros(verts_per_strand, dtype=torch.bool, device=device)
        if pin_starts:
            pin[0] = True
        pin_parts.append(pin)
        end_ids.append(off + verts_per_strand - 1)
        off += verts_per_strand
    rest = torch.cat(rest_parts, dim=0)
    edges = torch.cat(edge_parts, dim=0)
    hinges = torch.cat(hinge_parts, dim=0)
    pinned = torch.cat(pin_parts, dim=0)
    seg_len = (rest[edges[:, 1]] - rest[edges[:, 0]]).norm(dim=-1)
    mass = torch.zeros(len(rest), dtype=torch.float32, device=device)
    lumped = 0.5 * mass_per_len * seg_len
    mass.index_add_(0, edges[:, 0], lumped)
    mass.index_add_(0, edges[:, 1], lumped)
    rod = RodSystem(
        rest=rest,
        edges=edges,
        hinges=hinges,
        stretch_stiffness=torch.full((len(edges),), k_stretch, dtype=torch.float32, device=device),
        bend_stiffness=torch.full((len(hinges),), k_bend, dtype=torch.float32, device=device),
        mass=mass,
        pinned=pinned,
        dt=dt,
        gravity=gravity,
    )
    return rod, end_ids


def _abd_nodes_from_poses(
    centers: list[np.ndarray],
    rotations: list[np.ndarray],
    lengths: list[float],
    device: torch.device,
) -> torch.Tensor:
    parts = []
    eye3 = np.eye(3, dtype=np.float64)
    for c, rot, length in zip(centers, rotations, lengths):
        local = np.vstack((np.zeros((1, 3), dtype=np.float64), length * eye3))
        parts.append(local @ rot.T + c.reshape(1, 3))
    return _to_t(np.concatenate(parts, axis=0), device)


def _rigid_velocity(
    x: torch.Tensor,
    pivot: torch.Tensor,
    v_lin: torch.Tensor,
    omega: torch.Tensor,
    pinned: torch.Tensor | None = None,
) -> torch.Tensor:
    rel = x - pivot.unsqueeze(0)
    vel = v_lin.unsqueeze(0) + torch.linalg.cross(omega.unsqueeze(0).expand_as(rel), rel, dim=-1)
    if pinned is not None and bool(pinned.any()):
        vel = vel.clone()
        vel[pinned] = 0.0
    return vel


# ---------------------------------------------------------------------------
# Spec Sampling (4 Regimes)
# ---------------------------------------------------------------------------


def _sample_large_dt_swing(rng: np.random.Generator, index: int, seed: int, attempt: int) -> dict[str, Any]:
    dt = float(rng.choice((1.0 / 25.0, 1.0 / 30.0, 1.0 / 40.0)))
    sub_idx = index // len(MANIFOLD_REGIMES)
    sub_variant = ("4way_rod_pend", "4way_2link_arm", "2way_abd_cloth", "2way_abd_tet")[sub_idx % 4]
    azimuth = float(rng.uniform(0.0, 2.0 * math.pi))
    init_tilt = float(rng.uniform(math.radians(30.0), math.radians(135.0)))
    swing_sign = 1.0 if rng.random() < 0.5 else -1.0
    omega_mag = float(rng.uniform(2.2, 5.5)) * swing_sign
    kappa_abd = _log_u(rng, 3e5, 6e6)
    joint_k = _log_u(rng, 1e5, 3e6)
    abd_mass = _log_u(rng, 0.8, 5.0)
    abd_l0 = float(rng.uniform(0.08, 0.16))
    abd_w0 = float(rng.uniform(0.035, 0.065))

    spec: dict[str, Any] = {
        "builder": BUILDER_ID,
        "regime": "large_dt_swing",
        "sub_variant": sub_variant,
        "seed": seed,
        "index": index,
        "attempt": attempt,
        "dt": dt,
        "azimuth": azimuth,
        "init_tilt": init_tilt,
        "omega_mag": omega_mag,
        "kappa_abd": kappa_abd,
        "joint_k": joint_k,
        "abd_mass": abd_mass,
        "abd_l0": abd_l0,
        "abd_w0": abd_w0,
        "abd_l1": float(rng.uniform(0.07, 0.14)),
        "abd_mass1": abd_mass * float(rng.uniform(0.6, 1.6)),
        "cloth_grid": None,
        "tet_cells": None,
        "rod_verts": None,
    }
    if sub_variant in ("4way_rod_pend", "4way_2link_arm"):
        spec["combination"] = "4way"
        cg = _SAFE_CLOTH_GRIDS_COMPACT[int(rng.integers(0, len(_SAFE_CLOTH_GRIDS_COMPACT)))]
        tc = _SAFE_TET_PAYLOAD_CELLS[int(rng.integers(0, len(_SAFE_TET_PAYLOAD_CELLS)))]
        rv = int(_SAFE_ROD_SINGLE_VERTS[int(rng.integers(0, 5))])  # 7..17
        spec.update({
            "cloth_grid": list(cg),
            "cloth_wh": [float(rng.uniform(0.16, 0.30)), float(rng.uniform(0.14, 0.28))],
            "cloth_warp": float(rng.uniform(-0.015, 0.015)),
            "cloth_skew": float(rng.uniform(-0.025, 0.025)),
            "cloth_density": _log_u(rng, 0.10, 0.35),
            "cloth_ke": _log_u(rng, 20.0, 220.0),
            "cloth_edge_ke": _log_u(rng, 5e-4, 8e-3),
            "tet_cells": list(tc),
            "tet_spacing": [float(rng.uniform(0.024, 0.036)) for _ in range(3)],
            "tet_young": _log_u(rng, 1.2e4, 8e4),
            "tet_nu": float(rng.uniform(0.36, 0.475)),
            "tet_density": _log_u(rng, 400.0, 1100.0),
            "rod_verts": rv,
            "rod_len": float(rng.uniform(0.26, 0.48)),
            "rod_ks": _log_u(rng, 1.5e5, 2e6),
            "rod_kb": _log_u(rng, 0.05, 1.5),
            "rod_mpl": _log_u(rng, 0.08, 0.30),
        })
    elif sub_variant == "2way_abd_cloth":
        spec["combination"] = "abd+cloth"
        cg = _SAFE_CLOTH_GRIDS_COMPACT[int(rng.integers(0, len(_SAFE_CLOTH_GRIDS_COMPACT)))]
        spec.update({
            "two_link": bool(rng.random() < 0.6),
            "cloth_grid": list(cg),
            "cloth_wh": [float(rng.uniform(0.20, 0.42)), float(rng.uniform(0.18, 0.38))],
            "cloth_warp": float(rng.uniform(-0.02, 0.02)),
            "cloth_skew": float(rng.uniform(-0.03, 0.03)),
            "cloth_density": _log_u(rng, 0.08, 0.35),
            "cloth_ke": _log_u(rng, 15.0, 180.0),
            "cloth_edge_ke": _log_u(rng, 3e-4, 6e-3),
        })
    else:
        spec["combination"] = "abd+tet"
        tc = _SAFE_TET_PAYLOAD_CELLS[int(rng.integers(0, len(_SAFE_TET_PAYLOAD_CELLS)))]
        spec.update({
            "two_link": bool(rng.random() < 0.6),
            "tet_cells": list(tc),
            "tet_spacing": [float(rng.uniform(0.026, 0.042)) for _ in range(3)],
            "tet_young": _log_u(rng, 1.0e4, 7e4),
            "tet_hetero": _log_u(rng, 10.0, 1e3),
            "tet_nu": float(rng.uniform(0.38, 0.485)),
            "tet_density": _log_u(rng, 400.0, 1200.0),
        })
    return spec


def _sample_hetero_extreme(rng: np.random.Generator, index: int, seed: int, attempt: int) -> dict[str, Any]:
    dt = float(rng.choice((1.0 / 30.0, 1.0 / 40.0, 1.0 / 50.0, 1.0 / 75.0)))
    sub_idx = index // len(MANIFOLD_REGIMES)
    sub_variant = ("tet_beam", "tet_plate", "abd_tet_beam", "cloth_membrane")[sub_idx % 4]
    rot_mat = _rand_so3(rng).tolist()
    ratio = _log_u(rng, 1e5, 1e7)

    spec: dict[str, Any] = {
        "builder": BUILDER_ID,
        "regime": "hetero_extreme",
        "sub_variant": sub_variant,
        "seed": seed,
        "index": index,
        "attempt": attempt,
        "dt": dt,
        "rot": rot_mat,
        "stiffness_ratio": ratio,
        "cloth_grid": None,
        "tet_cells": None,
        "rod_verts": None,
    }
    if sub_variant in ("tet_beam", "tet_plate", "abd_tet_beam"):
        pool = _SAFE_TET_PLATE_CELLS if sub_variant == "tet_plate" else _SAFE_TET_BEAM_CELLS
        tc = pool[int(rng.integers(0, len(pool)))]
        n_bands = int(rng.choice((3, 4, 5, 7)))  # Never 6 or 8 (used in bench_v2)
        e_min = _log_u(rng, 2.5e3, 1.2e4)
        # Alternating high/low bands spanning exact 1e5..1e7 ratio
        band_young: list[float] = []
        for b in range(n_bands):
            if b % 2 == 0:
                band_young.append(e_min * _log_u(rng, 1.0, 6.0))
            else:
                band_young.append(e_min * ratio * float(rng.uniform(0.5, 1.0)))
        band_young[0] = e_min
        band_young[1] = e_min * ratio
        pattern = str(rng.choice(("x_bands", "checker", "radial"))) if sub_variant == "tet_plate" else "x_bands"
        pin_mode = "left" if sub_variant != "tet_plate" else str(rng.choice(("left", "both_ends", "corner_strip")))
        spec.update({
            "combination": "abd+tet" if sub_variant == "abd_tet_beam" else "tet",
            "tet_cells": list(tc),
            "tet_spacing": [float(rng.uniform(0.030, 0.045)) for _ in range(3)],
            "young_bands": band_young,
            "pattern": pattern,
            "tet_nu": float(rng.uniform(0.35, 0.475)),
            "tet_density": _log_u(rng, 500.0, 1200.0),
            "pin_mode": pin_mode,
            "tip_vel": [float(rng.uniform(-0.22, 0.22)), float(rng.uniform(-0.35, -0.10)), float(rng.uniform(-0.22, 0.22))],
        })
        if sub_variant == "abd_tet_beam":
            spec.update({
                "abd_mass": _log_u(rng, 1.0, 5.0),
                "abd_kappa": _log_u(rng, 1e6, 1e7),
                "joint_k": _log_u(rng, 2e5, 2e6),
            })
    else:
        cg = _SAFE_CLOTH_GRIDS_PLATE[int(rng.integers(0, len(_SAFE_CLOTH_GRIDS_PLATE)))]
        edge_ke = _log_u(rng, 1e-5, 2e-4)
        tri_ke = min(edge_ke * ratio, 8e3)
        attach_abd = bool(rng.random() < 0.5)
        spec.update({
            "combination": "abd+cloth" if attach_abd else "cloth",
            "attach_abd": attach_abd,
            "cloth_grid": list(cg),
            "cloth_wh": [float(rng.uniform(0.28, 0.50)), float(rng.uniform(0.24, 0.46))],
            "cloth_warp": float(rng.uniform(-0.015, 0.015)),
            "cloth_skew": float(rng.uniform(-0.02, 0.02)),
            "cloth_density": _log_u(rng, 0.12, 0.40),
            "cloth_ke": tri_ke,
            "cloth_ka": tri_ke * float(rng.uniform(1.5, 2.5)),
            "cloth_edge_ke": edge_ke,
            "pin_style": str(rng.choice(("two_corner", "three_corner", "top_edge"))),
            "abd_mass": _log_u(rng, 1.0, 4.0),
            "abd_kappa": _log_u(rng, 1e6, 8e6),
            "joint_k": _log_u(rng, 1e5, 1e6),
            "init_vel": [float(rng.uniform(-0.4, 0.4)), float(rng.uniform(-0.4, 0.2)), float(rng.uniform(-0.4, 0.4))],
        })
    return spec


def _sample_se3_free_spin(rng: np.random.Generator, index: int, seed: int, attempt: int) -> dict[str, Any]:
    dt = float(rng.choice((1.0 / 25.0, 1.0 / 30.0, 1.0 / 40.0, 1.0 / 50.0)))
    sub_idx = index // len(MANIFOLD_REGIMES)
    combo = ("abd+tet", "abd+cloth", "rod+abd", "4way")[sub_idx % 4]
    rot_mat = _rand_so3(rng).tolist()
    omega_dir = rng.standard_normal(3)
    omega_dir /= max(float(np.linalg.norm(omega_dir)), 1e-12)
    omega = (omega_dir * float(rng.uniform(2.5, 6.5))).tolist()
    v_lin = rng.uniform(-0.7, 0.7, size=3).tolist()
    kappa_abd = _log_u(rng, 5e5, 8e6)
    joint_k = _log_u(rng, 5e4, 2e6)

    spec: dict[str, Any] = {
        "builder": BUILDER_ID,
        "regime": "se3_free_spin",
        "combination": combo,
        "seed": seed,
        "index": index,
        "attempt": attempt,
        "dt": dt,
        "rot": rot_mat,
        "v_lin": v_lin,
        "omega": omega,
        "kappa_abd": kappa_abd,
        "joint_k": joint_k,
        "abd_mass": _log_u(rng, 0.6, 4.0),
        "abd_extents": [float(rng.uniform(0.10, 0.22)), float(rng.uniform(0.05, 0.11)), float(rng.uniform(0.05, 0.11))],
        "cloth_grid": None,
        "tet_cells": None,
        "rod_verts": None,
    }
    if combo in ("abd+tet", "4way"):
        tc = _SAFE_TET_PAYLOAD_CELLS[int(rng.integers(0, len(_SAFE_TET_PAYLOAD_CELLS)))]
        spec.update({
            "tet_cells": list(tc),
            "tet_spacing": [float(rng.uniform(0.025, 0.038)) for _ in range(3)],
            "tet_young": _log_u(rng, 1.2e4, 8e4),
            "tet_nu": float(rng.uniform(0.35, 0.475)),
            "tet_density": _log_u(rng, 400.0, 1000.0),
        })
    if combo in ("abd+cloth", "4way"):
        cg = _SAFE_CLOTH_GRIDS_COMPACT[int(rng.integers(0, len(_SAFE_CLOTH_GRIDS_COMPACT)))]
        spec.update({
            "cloth_grid": list(cg),
            "cloth_wh": [float(rng.uniform(0.18, 0.34)), float(rng.uniform(0.16, 0.30))],
            "cloth_warp": float(rng.uniform(-0.015, 0.015)),
            "cloth_skew": float(rng.uniform(-0.02, 0.02)),
            "cloth_density": _log_u(rng, 0.12, 0.45),
            "cloth_ke": _log_u(rng, 25.0, 200.0),
            "cloth_edge_ke": _log_u(rng, 5e-4, 8e-3),
        })
    if combo in ("rod+abd", "4way"):
        rv = int(_SAFE_ROD_SINGLE_VERTS[int(rng.integers(0, len(_SAFE_ROD_SINGLE_VERTS)))])
        spec.update({
            "rod_verts": rv,
            "rod_len": float(rng.uniform(0.22, 0.48)),
            "rod_ks": _log_u(rng, 1e5, 2e6),
            "rod_kb": _log_u(rng, 0.2, 4.0),
            "rod_mpl": _log_u(rng, 0.10, 0.35),
        })
    return spec


def _sample_stiff_suspension(rng: np.random.Generator, index: int, seed: int, attempt: int) -> dict[str, Any]:
    dt = float(rng.choice((1.0 / 25.0, 1.0 / 30.0, 1.0 / 40.0, 1.0 / 50.0)))
    sub_idx = index // len(MANIFOLD_REGIMES)
    sub_variant = ("multi_rod_cloth", "edge_rod_cloth", "multi_rod_abd", "single_rod_abd_chain")[sub_idx % 4]
    k_bend = _log_u(rng, 0.05, 2.5)
    ratio = _log_u(rng, 1e5, 5e6)
    k_stretch = min(k_bend * ratio, 5e6)
    azimuth = float(rng.uniform(0.0, 2.0 * math.pi))
    swing_speed = float(rng.uniform(0.8, 2.6))

    spec: dict[str, Any] = {
        "builder": BUILDER_ID,
        "regime": "stiff_suspension",
        "sub_variant": sub_variant,
        "seed": seed,
        "index": index,
        "attempt": attempt,
        "dt": dt,
        "azimuth": azimuth,
        "swing_speed": swing_speed,
        "rod_ks": k_stretch,
        "rod_kb": k_bend,
        "rod_mpl": _log_u(rng, 0.04, 0.22),
        "joint_k": _log_u(rng, 1e5, 2e6),
        "cloth_grid": None,
        "tet_cells": None,
        "rod_verts": None,
    }
    if sub_variant == "multi_rod_cloth":
        n_strands, v_per = _SAFE_ROD_MULTI_STRANDS[int(rng.integers(0, len(_SAFE_ROD_MULTI_STRANDS)))]
        cg = _SAFE_CLOTH_GRIDS_COMPACT[int(rng.integers(0, len(_SAFE_CLOTH_GRIDS_COMPACT)))]
        spec.update({
            "combination": "rod+cloth",
            "n_strands": n_strands,
            "verts_per_strand": v_per,
            "rod_verts": n_strands * v_per,
            "cable_height": float(rng.uniform(0.28, 0.52)),
            "cloth_grid": list(cg),
            "cloth_wh": [float(rng.uniform(0.24, 0.44)), float(rng.uniform(0.22, 0.40))],
            "cloth_warp": float(rng.uniform(-0.015, 0.015)),
            "cloth_skew": float(rng.uniform(-0.02, 0.02)),
            "cloth_density": _log_u(rng, 0.10, 0.35),
            "cloth_ke": _log_u(rng, 15.0, 150.0),
            "cloth_edge_ke": _log_u(rng, 4e-4, 6e-3),
        })
    elif sub_variant == "edge_rod_cloth":
        cg = _SAFE_CLOTH_GRIDS_COMPACT[int(rng.integers(0, len(_SAFE_CLOTH_GRIDS_COMPACT)))]
        rv = int(_SAFE_ROD_SINGLE_VERTS[int(rng.integers(0, 6))])
        spec.update({
            "combination": "rod+cloth",
            "rod_verts": rv,
            "cloth_grid": list(cg),
            "cloth_wh": [float(rng.uniform(0.24, 0.44)), float(rng.uniform(0.20, 0.38))],
            "cloth_warp": float(rng.uniform(-0.015, 0.015)),
            "cloth_skew": float(rng.uniform(-0.02, 0.02)),
            "cloth_density": _log_u(rng, 0.10, 0.35),
            "cloth_ke": _log_u(rng, 15.0, 160.0),
            "cloth_edge_ke": _log_u(rng, 4e-4, 6e-3),
            "pin_both": bool(rng.random() < 0.5),
        })
    elif sub_variant == "multi_rod_abd":
        n_strands, v_per = _SAFE_ROD_MULTI_STRANDS[int(rng.integers(0, 4))]  # 2 or 3 strands
        spec.update({
            "combination": "rod+abd",
            "n_strands": n_strands,
            "verts_per_strand": v_per,
            "rod_verts": n_strands * v_per,
            "cable_height": float(rng.uniform(0.32, 0.55)),
            "abd_mass": _log_u(rng, 2.0, 12.0),
            "abd_kappa": _log_u(rng, 1e6, 8e6),
            "abd_extents": [float(rng.uniform(0.20, 0.38)), float(rng.uniform(0.06, 0.12)), float(rng.uniform(0.06, 0.12))],
            "offset_x": float(rng.uniform(-0.05, 0.05)),
        })
    else:
        rv = int(_SAFE_ROD_SINGLE_VERTS[int(rng.integers(1, len(_SAFE_ROD_SINGLE_VERTS)))])  # 9..23
        spec.update({
            "combination": "rod+abd",
            "rod_verts": rv,
            "cable_len": float(rng.uniform(0.30, 0.55)),
            "two_link": bool(rng.random() < 0.55),
            "abd_mass": _log_u(rng, 2.0, 10.0),
            "abd_kappa": _log_u(rng, 1e6, 8e6),
            "abd_l0": float(rng.uniform(0.08, 0.15)),
            "abd_w0": float(rng.uniform(0.04, 0.08)),
            "init_tilt": float(rng.uniform(math.radians(20.0), math.radians(70.0))),
        })
    return spec


def sample_manifold_spec(
    index: int,
    *,
    seed: int = TRAIN_SEED_MIN,
    regime: str | None = None,
    attempt: int = 0,
) -> dict[str, Any]:
    """Deterministically sample one eval-disjoint scene spec."""
    if seed < TRAIN_SEED_MIN:
        raise ValueError(f"seed must be >= {TRAIN_SEED_MIN} for strict eval-seed isolation, got {seed}")
    reg = MANIFOLD_REGIMES[index % len(MANIFOLD_REGIMES)] if regime is None else regime
    if reg not in MANIFOLD_REGIMES:
        raise ValueError(f"Unknown manifold regime {reg!r}")

    for sub_try in range(32):
        rng = np.random.default_rng([seed, 9973, index, attempt * 64 + sub_try])
        if reg == "large_dt_swing":
            spec = _sample_large_dt_swing(rng, index, seed, attempt * 64 + sub_try)
        elif reg == "hetero_extreme":
            spec = _sample_hetero_extreme(rng, index, seed, attempt * 64 + sub_try)
        elif reg == "se3_free_spin":
            spec = _sample_se3_free_spin(rng, index, seed, attempt * 64 + sub_try)
        else:
            spec = _sample_stiff_suspension(rng, index, seed, attempt * 64 + sub_try)

        # Cheap pre-check of total vertex count before building Warp/PyTorch tensors
        n_est = _estimate_num_nodes(spec)
        if n_est not in EVAL_FORBIDDEN_TOTAL_VERTS and n_est <= 230:
            return spec
    raise RuntimeError(f"Failed to sample eval-disjoint spec for index={index}, regime={reg}")


def _estimate_num_nodes(spec: dict[str, Any]) -> int:
    n = 0
    combo = spec["combination"]
    if "abd" in combo or combo == "4way":
        two_link = bool(spec.get("two_link", False)) or spec.get("sub_variant") == "4way_2link_arm"
        n += 8 if two_link else 4
    if spec.get("tet_cells") is not None:
        tc = spec["tet_cells"]
        n += (int(tc[0]) + 1) * (int(tc[1]) + 1) * (int(tc[2]) + 1)
    if spec.get("cloth_grid") is not None:
        cg = spec["cloth_grid"]
        n += int(cg[0]) * int(cg[1])
    if spec.get("rod_verts") is not None:
        n += int(spec["rod_verts"])
    return n


# ---------------------------------------------------------------------------
# Deterministic CoupledSystem Reconstruction
# ---------------------------------------------------------------------------


def _build_large_dt_swing(spec: dict[str, Any], dev: torch.device) -> CoupledSystem:
    dt = float(spec["dt"])
    sub = str(spec["sub_variant"])
    az = float(spec["azimuth"])
    tilt = float(spec["init_tilt"])
    omega_mag = float(spec["omega_mag"])
    kappa = float(spec["kappa_abd"])
    jk = float(spec["joint_k"])
    m0 = float(spec["abd_mass"])
    l0 = float(spec["abd_l0"])
    w0 = float(spec["abd_w0"])

    # Build in local swing plane (XY) pivoted at world origin (0, 0.85, 0), then rotate by azimuth around Y
    pivot_np = np.array([0.0, 0.85, 0.0], dtype=np.float64)
    r_az = _rot_axis_angle(np.array([0.0, 1.0, 0.0]), az)
    # Tilt body axis from -Y by `tilt` toward +X in local plane -> R_local maps +x to (sin(tilt), -cos(tilt), 0)
    r_tilt = _rot_axis_angle(np.array([0.0, 0.0, 1.0]), tilt - 0.5 * math.pi)
    rot0 = r_az @ r_tilt
    swing_axis = r_az @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    omega_t = _to_t(swing_axis * omega_mag, dev)
    pivot_t = _to_t(pivot_np, dev)
    v_zero = torch.zeros(3, dtype=torch.float32, device=dev)

    abd_sys: ABDSystem | None = None
    abd_x0: torch.Tensor | None = None
    tet_sys: HeterogeneousTetSystem | None = None
    cloth_model: Model | None = None
    rod_sys: RodSystem | None = None
    bvs: list[BodyVertexCoupling] = []
    vsps: list[VertexSpringCoupling] = []

    if sub == "4way_rod_pend":
        # Pinned stiff rod from pivot down along rotated -Y -> ABD body -> Tet below + Cloth trailing
        rod_len = float(spec["rod_len"])
        dir_down = rot0 @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
        rod_end = pivot_np + rod_len * dir_down
        rod_sys, _ = _build_rod_strands(
            [pivot_np], [rod_end], int(spec["rod_verts"]),
            dt=dt, gravity=9.81,
            k_stretch=float(spec["rod_ks"]), k_bend=float(spec["rod_kb"]),
            mass_per_len=float(spec["rod_mpl"]), pin_starts=True, device=dev,
        )
        c0 = rod_end + l0 * dir_down
        abd_sys = ABDSystem(
            lengths=torch.tensor([l0], device=dev),
            masses=torch.tensor([m0], device=dev),
            extents=torch.tensor([[2.0 * l0, w0, w0]], device=dev),
            kappa=torch.tensor([kappa], device=dev),
            dt=dt, gravity=9.81, dtype=torch.float32, device=dev,
        )
        abd_x0 = _abd_nodes_from_poses([c0], [rot0], [l0], dev)

        tc = tuple(int(v) for v in spec["tet_cells"])
        sp_t = tuple(float(v) for v in spec["tet_spacing"])
        tet_origin = c0 + (l0 + 0.005) * dir_down
        tet_sys, tet_ids = _build_tet_mesh(
            tc, sp_t, rot=rot0, origin=tet_origin, dt=dt, gravity=9.81,
            young_bands=[float(spec["tet_young"])], pattern="const",
            nu=float(spec["tet_nu"]), density=float(spec["tet_density"]),
            pin_mode="none", device=dev,
        )

        cg = tuple(int(v) for v in spec["cloth_grid"])
        cw, ch = float(spec["cloth_wh"][0]), float(spec["cloth_wh"][1])
        side_dir = rot0 @ np.array([0.0, 1.0, 0.0], dtype=np.float64)
        cloth_origin = c0 + (0.5 * w0 + 0.005) * side_dir - 0.5 * cw * dir_down
        cloth_model, c_ids = _build_cloth_sheet(
            cg[0], cg[1], cw, ch,
            warp_amp=float(spec["cloth_warp"]), skew_amp=float(spec["cloth_skew"]),
            rot=rot0, origin=cloth_origin, dt=dt, gravity=9.81,
            density=float(spec["cloth_density"]), tri_ke=float(spec["cloth_ke"]),
            tri_ka=2.0 * float(spec["cloth_ke"]), edge_ke=float(spec["cloth_edge_ke"]),
            pin_ids=[], device=dev,
        )

        off_tet = 4
        off_cloth = off_tet + len(tet_sys.rest)
        off_rod = off_cloth + len(cloth_model.rest)
        tet_attach = tet_ids[0].reshape(-1)
        cloth_attach = c_ids[:, 0].reshape(-1)
        rod_tip = torch.tensor([int(spec["rod_verts"]) - 1], dtype=torch.long, device=dev)
        v_ids = torch.cat((off_tet + tet_attach, off_cloth + cloth_attach, off_rod + rod_tip))
        w_pts = torch.cat((tet_sys.rest[tet_attach], cloth_model.rest[cloth_attach], rod_sys.rest[rod_tip]))
        c0_t = _to_t(c0, dev)
        rot0_t = _to_t(rot0, dev)
        local_a = (w_pts - c0_t[None, :]) @ rot0_t
        bvs.append(BodyVertexCoupling(
            body_idx=torch.zeros(len(v_ids), dtype=torch.long, device=dev),
            local_a=local_a,
            vertex_idx=v_ids,
            stiffness=torch.full((len(v_ids),), jk, dtype=torch.float32, device=dev),
        ))
        # Cyclic cross-domain tether between tet outer corner and cloth trailing edge
        t_side = tet_ids[-1, -1, 0].reshape(1)
        c_corner = c_ids[-1, 0].reshape(1)
        vsps.append(VertexSpringCoupling(
            vertex_a=off_tet + t_side,
            vertex_b=off_cloth + c_corner,
            stiffness=torch.tensor([0.1 * jk], dtype=torch.float32, device=dev),
            rest_length=(tet_sys.rest[t_side] - cloth_model.rest[c_corner]).norm(dim=-1).clamp_min(1e-4),
        ))

    elif sub == "4way_2link_arm":
        # 2-link articulated ABD arm (Revolute to world + Ball to link 1) -> Rod -> Tet -> Cloth
        l1 = float(spec["abd_l1"])
        m1 = float(spec["abd_mass1"])
        dir0 = rot0 @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
        c0 = pivot_np + l0 * dir0
        joint01 = c0 + l0 * dir0
        c1 = joint01 + l1 * dir0
        tip1 = c1 + l1 * dir0

        ax_loc = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32, device=dev)
        ax_w = _to_t(swing_axis[None, :], dev)
        joints = (
            RevoluteJoint(
                body_a=torch.tensor([0], device=dev),
                local_a=torch.tensor([[-l0, 0.0, 0.0]], device=dev),
                axis_a=ax_loc,
                stiffness=torch.tensor([jk], device=dev),
                stiffness_axis=torch.tensor([jk], device=dev),
                world_b=_to_t(pivot_np[None, :], dev),
                world_axis_b=ax_w,
                dtype=torch.float32, device=dev,
            ),
            BallJoint(
                body_a=torch.tensor([1], device=dev),
                local_a=torch.tensor([[-l1, 0.0, 0.0]], device=dev),
                stiffness=torch.tensor([jk], device=dev),
                body_b=torch.tensor([0], device=dev),
                local_b=torch.tensor([[l0, 0.0, 0.0]], device=dev),
                dtype=torch.float32, device=dev,
            ),
        )
        abd_sys = ABDSystem(
            lengths=torch.tensor([l0, l1], device=dev),
            masses=torch.tensor([m0, m1], device=dev),
            extents=torch.tensor([[2.0 * l0, w0, w0], [2.0 * l1, w0, w0]], device=dev),
            kappa=torch.tensor([kappa, kappa], device=dev),
            dt=dt, gravity=9.81, joints=joints, dtype=torch.float32, device=dev,
        )
        abd_x0 = _abd_nodes_from_poses([c0, c1], [rot0, rot0], [l0, l1], dev)

        rod_len = float(spec["rod_len"])
        rod_end = tip1 + rod_len * dir0
        rod_sys, _ = _build_rod_strands(
            [tip1], [rod_end], int(spec["rod_verts"]),
            dt=dt, gravity=9.81,
            k_stretch=float(spec["rod_ks"]), k_bend=float(spec["rod_kb"]),
            mass_per_len=float(spec["rod_mpl"]), pin_starts=False, device=dev,
        )
        tc = tuple(int(v) for v in spec["tet_cells"])
        sp_t = tuple(float(v) for v in spec["tet_spacing"])
        tet_origin = rod_end + 0.005 * dir0
        tet_sys, tet_ids = _build_tet_mesh(
            tc, sp_t, rot=rot0, origin=tet_origin, dt=dt, gravity=9.81,
            young_bands=[float(spec["tet_young"])], pattern="const",
            nu=float(spec["tet_nu"]), density=float(spec["tet_density"]),
            pin_mode="none", device=dev,
        )
        cg = tuple(int(v) for v in spec["cloth_grid"])
        cw, ch = float(spec["cloth_wh"][0]), float(spec["cloth_wh"][1])
        tet_far = tet_origin + (tc[0] * sp_t[0] + 0.004) * dir0
        cloth_model, c_ids = _build_cloth_sheet(
            cg[0], cg[1], cw, ch,
            warp_amp=float(spec["cloth_warp"]), skew_amp=float(spec["cloth_skew"]),
            rot=rot0, origin=tet_far, dt=dt, gravity=9.81,
            density=float(spec["cloth_density"]), tri_ke=float(spec["cloth_ke"]),
            tri_ka=2.0 * float(spec["cloth_ke"]), edge_ke=float(spec["cloth_edge_ke"]),
            pin_ids=[], device=dev,
        )
        off_tet = 8
        off_cloth = off_tet + len(tet_sys.rest)
        off_rod = off_cloth + len(cloth_model.rest)
        bvs.append(BodyVertexCoupling(
            body_idx=torch.tensor([1], dtype=torch.long, device=dev),
            local_a=torch.tensor([[l1, 0.0, 0.0]], dtype=torch.float32, device=dev),
            vertex_idx=torch.tensor([off_rod + 0], dtype=torch.long, device=dev),
            stiffness=torch.tensor([jk], dtype=torch.float32, device=dev),
        ))
        t_attach = tet_ids[0].reshape(-1)[:min(6, tet_ids[0].numel())]
        vsps.append(VertexSpringCoupling(
            vertex_a=torch.full((len(t_attach),), off_rod + len(rod_sys.rest) - 1, dtype=torch.long, device=dev),
            vertex_b=off_tet + t_attach,
            stiffness=torch.full((len(t_attach),), 0.5 * jk, dtype=torch.float32, device=dev),
            rest_length=(rod_sys.rest[-1] - tet_sys.rest[t_attach]).norm(dim=-1).clamp_min(1e-4),
        ))
        c_top = c_ids[:, 0].reshape(-1)
        t_bot = tet_ids[-1].reshape(-1)
        dmat = (cloth_model.rest[c_top, None] - tet_sys.rest[None, t_bot]).norm(dim=-1)
        matched = t_bot[dmat.argmin(dim=1)]
        vsps.append(VertexSpringCoupling(
            vertex_a=off_tet + matched,
            vertex_b=off_cloth + c_top,
            stiffness=torch.full((len(c_top),), 0.25 * jk, dtype=torch.float32, device=dev),
            rest_length=(tet_sys.rest[matched] - cloth_model.rest[c_top]).norm(dim=-1).clamp_min(1e-4),
        ))

    else:
        # 2-way articulated ABD (1- or 2-link) + Cloth or Tet
        two_link = bool(spec.get("two_link", False))
        dir0 = rot0 @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
        c0 = pivot_np + l0 * dir0
        ax_loc = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32, device=dev)
        ax_w = _to_t(swing_axis[None, :], dev)
        j_world = RevoluteJoint(
            body_a=torch.tensor([0], device=dev),
            local_a=torch.tensor([[-l0, 0.0, 0.0]], device=dev),
            axis_a=ax_loc,
            stiffness=torch.tensor([jk], device=dev),
            stiffness_axis=torch.tensor([jk], device=dev),
            world_b=_to_t(pivot_np[None, :], dev),
            world_axis_b=ax_w,
            dtype=torch.float32, device=dev,
        )
        if two_link:
            l1 = float(spec["abd_l1"])
            m1 = float(spec["abd_mass1"])
            c1 = c0 + (l0 + l1) * dir0
            j_link = BallJoint(
                body_a=torch.tensor([1], device=dev),
                local_a=torch.tensor([[-l1, 0.0, 0.0]], device=dev),
                stiffness=torch.tensor([jk], device=dev),
                body_b=torch.tensor([0], device=dev),
                local_b=torch.tensor([[l0, 0.0, 0.0]], device=dev),
                dtype=torch.float32, device=dev,
            )
            abd_sys = ABDSystem(
                lengths=torch.tensor([l0, l1], device=dev),
                masses=torch.tensor([m0, m1], device=dev),
                extents=torch.tensor([[2.0 * l0, w0, w0], [2.0 * l1, w0, w0]], device=dev),
                kappa=torch.tensor([kappa, kappa], device=dev),
                dt=dt, gravity=9.81, joints=(j_world, j_link), dtype=torch.float32, device=dev,
            )
            abd_x0 = _abd_nodes_from_poses([c0, c1], [rot0, rot0], [l0, l1], dev)
            attach_b, attach_c, attach_l = 1, c1, l1
        else:
            abd_sys = ABDSystem(
                lengths=torch.tensor([l0], device=dev),
                masses=torch.tensor([m0], device=dev),
                extents=torch.tensor([[2.0 * l0, w0, w0]], device=dev),
                kappa=torch.tensor([kappa], device=dev),
                dt=dt, gravity=9.81, joints=(j_world,), dtype=torch.float32, device=dev,
            )
            abd_x0 = _abd_nodes_from_poses([c0], [rot0], [l0], dev)
            attach_b, attach_c, attach_l = 0, c0, l0

        n_abd = abd_sys.num_nodes
        attach_c_t = _to_t(attach_c, dev)
        rot0_t = _to_t(rot0, dev)

        if sub == "2way_abd_cloth":
            cg = tuple(int(v) for v in spec["cloth_grid"])
            cw, ch = float(spec["cloth_wh"][0]), float(spec["cloth_wh"][1])
            cloth_origin = attach_c - 0.5 * cw * dir0
            cloth_model, c_ids = _build_cloth_sheet(
                cg[0], cg[1], cw, ch,
                warp_amp=float(spec["cloth_warp"]), skew_amp=float(spec["cloth_skew"]),
                rot=rot0, origin=cloth_origin, dt=dt, gravity=9.81,
                density=float(spec["cloth_density"]), tri_ke=float(spec["cloth_ke"]),
                tri_ka=2.0 * float(spec["cloth_ke"]), edge_ke=float(spec["cloth_edge_ke"]),
                pin_ids=[], device=dev,
            )
            c_top = c_ids[:, 0].reshape(-1)
            local_a = (cloth_model.rest[c_top] - attach_c_t[None, :]) @ rot0_t
            bvs.append(BodyVertexCoupling(
                body_idx=torch.full((len(c_top),), attach_b, dtype=torch.long, device=dev),
                local_a=local_a,
                vertex_idx=n_abd + c_top,
                stiffness=torch.full((len(c_top),), 0.4 * jk, dtype=torch.float32, device=dev),
            ))
        else:
            tc = tuple(int(v) for v in spec["tet_cells"])
            sp_t = tuple(float(v) for v in spec["tet_spacing"])
            e_base = float(spec["tet_young"])
            het = float(spec["tet_hetero"])
            tet_origin = attach_c + (attach_l + 0.004) * dir0
            tet_sys, tet_ids = _build_tet_mesh(
                tc, sp_t, rot=rot0, origin=tet_origin, dt=dt, gravity=9.81,
                young_bands=[e_base, e_base * het, e_base * math.sqrt(het)],
                pattern="x_bands",
                nu=float(spec["tet_nu"]), density=float(spec["tet_density"]),
                pin_mode="none", device=dev,
            )
            t_face = tet_ids[0].reshape(-1)
            local_a = (tet_sys.rest[t_face] - attach_c_t[None, :]) @ rot0_t
            bvs.append(BodyVertexCoupling(
                body_idx=torch.full((len(t_face),), attach_b, dtype=torch.long, device=dev),
                local_a=local_a,
                vertex_idx=n_abd + t_face,
                stiffness=torch.full((len(t_face),), 0.5 * jk, dtype=torch.float32, device=dev),
            ))

    assert abd_sys is not None and abd_x0 is not None
    abd_v0 = _rigid_velocity(abd_x0, pivot_t, v_zero, omega_t)
    tet_v0 = None if tet_sys is None else _rigid_velocity(tet_sys.rest, pivot_t, v_zero, omega_t, tet_sys.pinned)
    cloth_v0 = None if cloth_model is None else _rigid_velocity(cloth_model.rest, pivot_t, v_zero, omega_t, cloth_model.pinned)
    rod_v0 = None if rod_sys is None else _rigid_velocity(rod_sys.rest, pivot_t, v_zero, omega_t, rod_sys.pinned)

    return CoupledSystem(
        name=f"train_manifold_{spec['regime']}_{int(spec['index']):05d}",
        dt=dt,
        device=dev,
        abd=abd_sys, abd_x0=abd_x0, abd_v0=abd_v0,
        tet=tet_sys, tet_v0=tet_v0,
        cloth_model=cloth_model, cloth_v0=cloth_v0,
        rod=rod_sys, rod_v0=rod_v0,
        body_vertex_couplings=bvs,
        vertex_spring_couplings=vsps,
        stiffness_span=max(kappa / 10.0, 1e4),
        mass_ratio=100.0,
        combination=str(spec["combination"]),
    )


def _build_hetero_extreme(spec: dict[str, Any], dev: torch.device) -> CoupledSystem:
    dt = float(spec["dt"])
    sub = str(spec["sub_variant"])
    rot = np.asarray(spec["rot"], dtype=np.float64)
    ratio = float(spec["stiffness_ratio"])
    origin = np.array([0.0, 0.55, 0.0], dtype=np.float64)

    if sub in ("tet_beam", "tet_plate", "abd_tet_beam"):
        tc = tuple(int(v) for v in spec["tet_cells"])
        sp_t = tuple(float(v) for v in spec["tet_spacing"])
        tet_sys, tet_ids = _build_tet_mesh(
            tc, sp_t, rot=rot, origin=origin, dt=dt, gravity=9.81,
            young_bands=[float(v) for v in spec["young_bands"]],
            pattern=str(spec["pattern"]),
            nu=float(spec["tet_nu"]), density=float(spec["tet_density"]),
            pin_mode=str(spec["pin_mode"]), device=dev,
        )
        # Smooth ramp velocity along local beam axis
        lx = tc[0] * sp_t[0]
        local_x = ((tet_sys.rest - _to_t(origin, dev)[None, :]) @ _to_t(rot, dev))[:, 0]
        frac = (local_x / max(lx, 1e-6)).clamp(0.0, 1.0)
        tip_v = _to_t(spec["tip_vel"], dev)
        tet_v0 = frac[:, None] * tip_v[None, :]
        tet_v0[tet_sys.pinned] = 0.0

        abd_sys = None
        abd_x0 = None
        abd_v0 = None
        bvs: list[BodyVertexCoupling] = []
        if sub == "abd_tet_beam":
            tip_ids = tet_ids[-1].reshape(-1)
            tip_center = tet_sys.rest[tip_ids].mean(dim=0)
            axis_x = _to_t(rot[:, 0], dev)
            l_abd = 0.06
            c_abd = tip_center + l_abd * axis_x
            abd_sys = ABDSystem(
                lengths=torch.tensor([l_abd], device=dev),
                masses=torch.tensor([float(spec["abd_mass"])], device=dev),
                extents=torch.tensor([[2.0 * l_abd, 0.08, 0.08]], device=dev),
                kappa=torch.tensor([float(spec["abd_kappa"])], device=dev),
                dt=dt, gravity=9.81, dtype=torch.float32, device=dev,
            )
            abd_x0 = _abd_nodes_from_poses([c_abd.cpu().numpy()], [rot], [l_abd], dev)
            abd_v0 = tip_v[None, :].expand(4, 3).clone()
            local_a = (tet_sys.rest[tip_ids] - c_abd[None, :]) @ _to_t(rot, dev)
            bvs.append(BodyVertexCoupling(
                body_idx=torch.zeros(len(tip_ids), dtype=torch.long, device=dev),
                local_a=local_a,
                vertex_idx=4 + tip_ids,
                stiffness=torch.full((len(tip_ids),), float(spec["joint_k"]), dtype=torch.float32, device=dev),
            ))

        return CoupledSystem(
            name=f"train_manifold_{spec['regime']}_{int(spec['index']):05d}",
            dt=dt, device=dev,
            abd=abd_sys, abd_x0=abd_x0, abd_v0=abd_v0,
            tet=tet_sys, tet_v0=tet_v0,
            body_vertex_couplings=bvs,
            stiffness_span=ratio,
            mass_ratio=100.0 if abd_sys is not None else 1.0,
            combination=str(spec["combination"]),
        )

    # Extreme membrane-locked cloth plate (optionally coupled to stiff ABD bar)
    cg = tuple(int(v) for v in spec["cloth_grid"])
    nx, ny = cg
    cw, ch = float(spec["cloth_wh"][0]), float(spec["cloth_wh"][1])
    attach_abd = bool(spec["attach_abd"])
    ids_np = np.arange(nx * ny, dtype=np.int64).reshape(nx, ny)
    pin_ids: list[int] = []
    if not attach_abd:
        pstyle = str(spec["pin_style"])
        if pstyle == "two_corner":
            pin_ids = [int(ids_np[0, 0]), int(ids_np[-1, 0])]
        elif pstyle == "three_corner":
            pin_ids = [int(ids_np[0, 0]), int(ids_np[-1, 0]), int(ids_np[0, -1])]
        else:
            pin_ids = [int(v) for v in ids_np[:, 0].tolist()]

    cloth_model, c_ids = _build_cloth_sheet(
        nx, ny, cw, ch,
        warp_amp=float(spec["cloth_warp"]), skew_amp=float(spec["cloth_skew"]),
        rot=rot, origin=origin, dt=dt, gravity=9.81,
        density=float(spec["cloth_density"]), tri_ke=float(spec["cloth_ke"]),
        tri_ka=float(spec["cloth_ka"]), edge_ke=float(spec["cloth_edge_ke"]),
        pin_ids=pin_ids, device=dev,
    )
    init_v = _to_t(spec["init_vel"], dev)
    cloth_v0 = init_v[None, :].expand_as(cloth_model.rest).clone()
    cloth_v0[cloth_model.pinned] = 0.0

    abd_sys = None
    abd_x0 = None
    abd_v0 = None
    bvs = []
    if attach_abd:
        top_ids = c_ids[:, 0].reshape(-1)
        bar_c = cloth_model.rest[top_ids].mean(dim=0)
        l_bar = 0.5 * cw
        piv = cloth_model.rest[top_ids[0]]
        jk = float(spec["joint_k"])
        abd_sys = ABDSystem(
            lengths=torch.tensor([l_bar], device=dev),
            masses=torch.tensor([float(spec["abd_mass"])], device=dev),
            extents=torch.tensor([[cw, 0.04, 0.04]], device=dev),
            kappa=torch.tensor([float(spec["abd_kappa"])], device=dev),
            dt=dt, gravity=9.81,
            joints=(
                BallJoint(
                    body_a=torch.tensor([0], device=dev),
                    local_a=((piv - bar_c)[None, :] @ _to_t(rot, dev)),
                    stiffness=torch.tensor([jk], device=dev),
                    world_b=piv[None, :],
                    dtype=torch.float32, device=dev,
                ),
            ),
            dtype=torch.float32, device=dev,
        )
        abd_x0 = _abd_nodes_from_poses([bar_c.cpu().numpy()], [rot], [l_bar], dev)
        abd_v0 = torch.zeros_like(abd_x0)
        local_a = (cloth_model.rest[top_ids] - bar_c[None, :]) @ _to_t(rot, dev)
        bvs.append(BodyVertexCoupling(
            body_idx=torch.zeros(len(top_ids), dtype=torch.long, device=dev),
            local_a=local_a,
            vertex_idx=4 + top_ids,
            stiffness=torch.full((len(top_ids),), jk, dtype=torch.float32, device=dev),
        ))

    return CoupledSystem(
        name=f"train_manifold_{spec['regime']}_{int(spec['index']):05d}",
        dt=dt, device=dev,
        abd=abd_sys, abd_x0=abd_x0, abd_v0=abd_v0,
        cloth_model=cloth_model, cloth_v0=cloth_v0,
        body_vertex_couplings=bvs,
        stiffness_span=ratio,
        mass_ratio=80.0 if abd_sys is not None else 1.0,
        combination=str(spec["combination"]),
    )


def _build_se3_free_spin(spec: dict[str, Any], dev: torch.device) -> CoupledSystem:
    dt = float(spec["dt"])
    combo = str(spec["combination"])
    rot = np.asarray(spec["rot"], dtype=np.float64)
    ext = np.asarray(spec["abd_extents"], dtype=np.float64)
    l_abd = float(np.mean(ext))
    c0 = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    kappa = float(spec["kappa_abd"])
    jk = float(spec["joint_k"])

    abd_sys = ABDSystem(
        lengths=torch.tensor([l_abd], device=dev),
        masses=torch.tensor([float(spec["abd_mass"])], device=dev),
        extents=_to_t(ext[None, :], dev),
        kappa=torch.tensor([kappa], device=dev),
        dt=dt, gravity=0.0, dtype=torch.float32, device=dev,
    )
    abd_x0 = _abd_nodes_from_poses([c0], [rot], [l_abd], dev)

    tet_sys: HeterogeneousTetSystem | None = None
    tet_ids: torch.Tensor | None = None
    cloth_model: Model | None = None
    c_ids: torch.Tensor | None = None
    rod_sys: RodSystem | None = None

    if combo in ("abd+tet", "4way"):
        tc = tuple(int(v) for v in spec["tet_cells"])
        sp_t = tuple(float(v) for v in spec["tet_spacing"])
        tet_origin = (0.5 * ext[0] + 0.005) * rot[:, 0]
        tet_sys, tet_ids = _build_tet_mesh(
            tc, sp_t, rot=rot, origin=tet_origin, dt=dt, gravity=0.0,
            young_bands=[float(spec["tet_young"])], pattern="const",
            nu=float(spec["tet_nu"]), density=float(spec["tet_density"]),
            pin_mode="none", device=dev,
        )
    if combo in ("abd+cloth", "4way"):
        cg = tuple(int(v) for v in spec["cloth_grid"])
        cw, ch = float(spec["cloth_wh"][0]), float(spec["cloth_wh"][1])
        cloth_origin = (-0.5 * ext[1] - 0.005) * rot[:, 1] - 0.5 * cw * rot[:, 0]
        cloth_model, c_ids = _build_cloth_sheet(
            cg[0], cg[1], cw, ch,
            warp_amp=float(spec["cloth_warp"]), skew_amp=float(spec["cloth_skew"]),
            rot=rot, origin=cloth_origin, dt=dt, gravity=0.0,
            density=float(spec["cloth_density"]), tri_ke=float(spec["cloth_ke"]),
            tri_ka=2.0 * float(spec["cloth_ke"]), edge_ke=float(spec["cloth_edge_ke"]),
            pin_ids=[], device=dev,
        )
    if combo in ("rod+abd", "4way"):
        r_start = (-0.5 * ext[0] - 0.003) * rot[:, 0]
        r_end = r_start - float(spec["rod_len"]) * rot[:, 0]
        rod_sys, _ = _build_rod_strands(
            [r_start], [r_end], int(spec["rod_verts"]),
            dt=dt, gravity=0.0,
            k_stretch=float(spec["rod_ks"]), k_bend=float(spec["rod_kb"]),
            mass_per_len=float(spec["rod_mpl"]), pin_starts=False, device=dev,
        )

    n_tet = 0 if tet_sys is None else len(tet_sys.rest)
    n_cloth = 0 if cloth_model is None else len(cloth_model.rest)
    off_tet = 4
    off_cloth = off_tet + n_tet
    off_rod = off_cloth + n_cloth
    rot_t = _to_t(rot, dev)

    v_ids_list: list[torch.Tensor] = []
    w_pts_list: list[torch.Tensor] = []
    if tet_sys is not None and tet_ids is not None:
        t_face = tet_ids[0].reshape(-1)
        v_ids_list.append(off_tet + t_face)
        w_pts_list.append(tet_sys.rest[t_face])
    if cloth_model is not None and c_ids is not None:
        c_top = c_ids[:, 0].reshape(-1)
        v_ids_list.append(off_cloth + c_top)
        w_pts_list.append(cloth_model.rest[c_top])
    if rod_sys is not None:
        r0 = torch.tensor([0], dtype=torch.long, device=dev)
        v_ids_list.append(off_rod + r0)
        w_pts_list.append(rod_sys.rest[r0])

    v_ids = torch.cat(v_ids_list, dim=0)
    w_pts = torch.cat(w_pts_list, dim=0)
    bvs = [BodyVertexCoupling(
        body_idx=torch.zeros(len(v_ids), dtype=torch.long, device=dev),
        local_a=w_pts @ rot_t,
        vertex_idx=v_ids,
        stiffness=torch.full((len(v_ids),), jk, dtype=torch.float32, device=dev),
    )]

    # Coherent rigid SE(3) velocity about system center of mass
    all_pts = [abd_x0]
    if tet_sys is not None:
        all_pts.append(tet_sys.rest)
    if cloth_model is not None:
        all_pts.append(cloth_model.rest)
    if rod_sys is not None:
        all_pts.append(rod_sys.rest)
    com = torch.cat(all_pts, dim=0).mean(dim=0)
    v_lin = _to_t(spec["v_lin"], dev)
    omega = _to_t(spec["omega"], dev)

    abd_v0 = _rigid_velocity(abd_x0, com, v_lin, omega)
    tet_v0 = None if tet_sys is None else _rigid_velocity(tet_sys.rest, com, v_lin, omega)
    cloth_v0 = None if cloth_model is None else _rigid_velocity(cloth_model.rest, com, v_lin, omega)
    rod_v0 = None if rod_sys is None else _rigid_velocity(rod_sys.rest, com, v_lin, omega)

    return CoupledSystem(
        name=f"train_manifold_{spec['regime']}_{int(spec['index']):05d}",
        dt=dt, device=dev,
        abd=abd_sys, abd_x0=abd_x0, abd_v0=abd_v0,
        tet=tet_sys, tet_v0=tet_v0,
        cloth_model=cloth_model, cloth_v0=cloth_v0,
        rod=rod_sys, rod_v0=rod_v0,
        body_vertex_couplings=bvs,
        stiffness_span=max(kappa / 100.0, 1e4),
        mass_ratio=100.0,
        combination=combo,
    )


def _build_stiff_suspension(spec: dict[str, Any], dev: torch.device) -> CoupledSystem:
    dt = float(spec["dt"])
    sub = str(spec["sub_variant"])
    az = float(spec["azimuth"])
    r_az = _rot_axis_angle(np.array([0.0, 1.0, 0.0]), az)
    swing_dir = r_az @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
    swing_speed = float(spec["swing_speed"])
    jk = float(spec["joint_k"])
    ks = float(spec["rod_ks"])
    kb = float(spec["rod_kb"])
    mpl = float(spec["rod_mpl"])

    if sub == "multi_rod_cloth":
        cg = tuple(int(v) for v in spec["cloth_grid"])
        cw, ch = float(spec["cloth_wh"][0]), float(spec["cloth_wh"][1])
        # Horizontal canopy rotated by azimuth
        r_horiz = r_az @ _rot_axis_angle(np.array([1.0, 0.0, 0.0]), -0.5 * math.pi)
        origin = np.array([-0.5 * cw, 0.42, -0.5 * ch], dtype=np.float64) @ r_az.T
        cloth_model, c_ids = _build_cloth_sheet(
            cg[0], cg[1], cw, ch,
            warp_amp=float(spec["cloth_warp"]), skew_amp=float(spec["cloth_skew"]),
            rot=r_horiz, origin=origin, dt=dt, gravity=9.81,
            density=float(spec["cloth_density"]), tri_ke=float(spec["cloth_ke"]),
            tri_ka=2.0 * float(spec["cloth_ke"]), edge_ke=float(spec["cloth_edge_ke"]),
            pin_ids=[], device=dev,
        )
        n_strands = int(spec["n_strands"])
        all_anchors = [
            int(c_ids[0, 0]), int(c_ids[-1, 0]), int(c_ids[0, -1]), int(c_ids[-1, -1]),
        ]
        sel_anchors = all_anchors[:n_strands]
        if n_strands == 3:
            sel_anchors = [int(c_ids[0, 0]), int(c_ids[-1, 0]), int(c_ids[cg[0] // 2, -1])]
        ends_np = [cloth_model.rest[a].cpu().numpy().astype(np.float64) for a in sel_anchors]
        h_cab = float(spec["cable_height"])
        starts_np = [e + np.array([0.0, h_cab, 0.0], dtype=np.float64) for e in ends_np]
        rod_sys, rod_ends = _build_rod_strands(
            starts_np, ends_np, int(spec["verts_per_strand"]),
            dt=dt, gravity=9.81, k_stretch=ks, k_bend=kb, mass_per_len=mpl, pin_starts=True, device=dev,
        )
        n_c = len(cloth_model.rest)
        sp = VertexSpringCoupling(
            vertex_a=torch.tensor(sel_anchors, dtype=torch.long, device=dev),
            vertex_b=n_c + torch.tensor(rod_ends, dtype=torch.long, device=dev),
            stiffness=torch.full((len(sel_anchors),), jk, dtype=torch.float32, device=dev),
        )
        y_top = float(rod_sys.rest[:, 1].max().item())
        s_vec = _to_t(swing_dir * (swing_speed / max(h_cab, 0.1)), dev)
        cloth_v0 = (y_top - cloth_model.rest[:, 1]).clamp_min(0.0)[:, None] * s_vec[None, :]
        rod_v0 = (y_top - rod_sys.rest[:, 1]).clamp_min(0.0)[:, None] * s_vec[None, :]
        rod_v0[rod_sys.pinned] = 0.0
        return CoupledSystem(
            name=f"train_manifold_{spec['regime']}_{int(spec['index']):05d}",
            dt=dt, device=dev,
            cloth_model=cloth_model, cloth_v0=cloth_v0,
            rod=rod_sys, rod_v0=rod_v0,
            vertex_spring_couplings=[sp],
            stiffness_span=ks / max(kb, 1e-4),
            mass_ratio=25.0,
            combination="rod+cloth",
        )

    if sub == "edge_rod_cloth":
        cg = tuple(int(v) for v in spec["cloth_grid"])
        cw, ch = float(spec["cloth_wh"][0]), float(spec["cloth_wh"][1])
        origin = np.array([0.0, 0.65, 0.0], dtype=np.float64)
        cloth_model, c_ids = _build_cloth_sheet(
            cg[0], cg[1], cw, ch,
            warp_amp=float(spec["cloth_warp"]), skew_amp=float(spec["cloth_skew"]),
            rot=r_az, origin=origin, dt=dt, gravity=9.81,
            density=float(spec["cloth_density"]), tri_ke=float(spec["cloth_ke"]),
            tri_ka=2.0 * float(spec["cloth_ke"]), edge_ke=float(spec["cloth_edge_ke"]),
            pin_ids=[], device=dev,
        )
        top_edge = c_ids[:, 0]
        p_start = cloth_model.rest[top_edge[0]].cpu().numpy().astype(np.float64)
        p_end = cloth_model.rest[top_edge[-1]].cpu().numpy().astype(np.float64)
        rv = int(spec["rod_verts"])
        rod_sys, _ = _build_rod_strands(
            [p_start], [p_end], rv,
            dt=dt, gravity=9.81, k_stretch=ks, k_bend=kb, mass_per_len=mpl, pin_starts=True, device=dev,
        )
        if bool(spec["pin_both"]):
            rod_sys.pinned[-1] = True
        count = min(len(top_edge), rv)
        c_sel = top_edge[torch.linspace(0, len(top_edge) - 1, count, device=dev).long()]
        r_sel = torch.linspace(0, rv - 1, count, device=dev).long()
        n_c = len(cloth_model.rest)
        sp = VertexSpringCoupling(
            vertex_a=c_sel,
            vertex_b=n_c + r_sel,
            stiffness=torch.full((count,), jk, dtype=torch.float32, device=dev),
            rest_length=(cloth_model.rest[c_sel] - rod_sys.rest[r_sel]).norm(dim=-1).clamp_min(1e-4),
        )
        v_lat = _to_t((r_az @ np.array([0.0, 0.0, 1.0])) * (0.6 * swing_speed), dev)
        y_top = float(cloth_model.rest[top_edge, 1].mean().item())
        cloth_v0 = ((y_top - cloth_model.rest[:, 1]).clamp_min(0.0) / max(ch, 0.1))[:, None] * v_lat[None, :]
        rod_v0 = torch.zeros_like(rod_sys.rest)
        return CoupledSystem(
            name=f"train_manifold_{spec['regime']}_{int(spec['index']):05d}",
            dt=dt, device=dev,
            cloth_model=cloth_model, cloth_v0=cloth_v0,
            rod=rod_sys, rod_v0=rod_v0,
            vertex_spring_couplings=[sp],
            stiffness_span=ks / max(kb, 1e-4),
            mass_ratio=20.0,
            combination="rod+cloth",
        )

    if sub == "multi_rod_abd":
        n_strands = int(spec["n_strands"])
        ext = np.asarray(spec["abd_extents"], dtype=np.float64)
        l_abd = float(np.mean(ext))
        h_cab = float(spec["cable_height"])
        c_local = np.array([float(spec["offset_x"]), 0.40, 0.0], dtype=np.float64)
        c0 = c_local @ r_az.T
        abd_sys = ABDSystem(
            lengths=torch.tensor([l_abd], device=dev),
            masses=torch.tensor([float(spec["abd_mass"])], device=dev),
            extents=_to_t(ext[None, :], dev),
            kappa=torch.tensor([float(spec["abd_kappa"])], device=dev),
            dt=dt, gravity=9.81, dtype=torch.float32, device=dev,
        )
        abd_x0 = _abd_nodes_from_poses([c0], [r_az], [l_abd], dev)
        xs = np.linspace(-0.42 * ext[0], 0.42 * ext[0], n_strands)
        local_anchors_np = np.stack((xs, np.full_like(xs, 0.5 * ext[1]), np.zeros_like(xs)), axis=-1)
        ends_np = [c0 + a @ r_az.T for a in local_anchors_np]
        starts_np = [e + np.array([0.0, h_cab, 0.0], dtype=np.float64) for e in ends_np]
        rod_sys, rod_ends = _build_rod_strands(
            starts_np, ends_np, int(spec["verts_per_strand"]),
            dt=dt, gravity=9.81, k_stretch=ks, k_bend=kb, mass_per_len=mpl, pin_starts=True, device=dev,
        )
        bv = BodyVertexCoupling(
            body_idx=torch.zeros(n_strands, dtype=torch.long, device=dev),
            local_a=_to_t(local_anchors_np, dev),
            vertex_idx=4 + torch.tensor(rod_ends, dtype=torch.long, device=dev),
            stiffness=torch.full((n_strands,), jk, dtype=torch.float32, device=dev),
        )
        y_top = float(rod_sys.rest[:, 1].max().item())
        s_vec = _to_t(swing_dir * (swing_speed / max(h_cab, 0.1)), dev)
        abd_v0 = (y_top - abd_x0[:, 1]).clamp_min(0.0)[:, None] * s_vec[None, :]
        rod_v0 = (y_top - rod_sys.rest[:, 1]).clamp_min(0.0)[:, None] * s_vec[None, :]
        rod_v0[rod_sys.pinned] = 0.0
        return CoupledSystem(
            name=f"train_manifold_{spec['regime']}_{int(spec['index']):05d}",
            dt=dt, device=dev,
            abd=abd_sys, abd_x0=abd_x0, abd_v0=abd_v0,
            rod=rod_sys, rod_v0=rod_v0,
            body_vertex_couplings=[bv],
            stiffness_span=ks / max(kb, 1e-4),
            mass_ratio=500.0,
            combination="rod+abd",
        )

    # Single stiff cable suspending a 1- or 2-body ABD crane pendulum tilted at release angle
    tilt = float(spec["init_tilt"])
    r_tilt = _rot_axis_angle(np.array([0.0, 0.0, 1.0]), tilt - 0.5 * math.pi)
    rot0 = r_az @ r_tilt
    dir_down = rot0 @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
    pivot_np = np.array([0.0, 0.90, 0.0], dtype=np.float64)
    c_len = float(spec["cable_len"])
    rod_end = pivot_np + c_len * dir_down
    rod_sys, _ = _build_rod_strands(
        [pivot_np], [rod_end], int(spec["rod_verts"]),
        dt=dt, gravity=9.81, k_stretch=ks, k_bend=kb, mass_per_len=mpl, pin_starts=True, device=dev,
    )
    l0 = float(spec["abd_l0"])
    w0 = float(spec["abd_w0"])
    m0 = float(spec["abd_mass"])
    kappa = float(spec["abd_kappa"])
    two_link = bool(spec["two_link"])
    c0 = rod_end + l0 * dir_down
    if two_link:
        c1 = c0 + 2.0 * l0 * dir_down
        j_link = BallJoint(
            body_a=torch.tensor([1], device=dev),
            local_a=torch.tensor([[-l0, 0.0, 0.0]], device=dev),
            stiffness=torch.tensor([jk], device=dev),
            body_b=torch.tensor([0], device=dev),
            local_b=torch.tensor([[l0, 0.0, 0.0]], device=dev),
            dtype=torch.float32, device=dev,
        )
        abd_sys = ABDSystem(
            lengths=torch.tensor([l0, l0], device=dev),
            masses=torch.tensor([m0, 0.8 * m0], device=dev),
            extents=torch.tensor([[2.0 * l0, w0, w0], [2.0 * l0, w0, w0]], device=dev),
            kappa=torch.tensor([kappa, kappa], device=dev),
            dt=dt, gravity=9.81, joints=(j_link,), dtype=torch.float32, device=dev,
        )
        abd_x0 = _abd_nodes_from_poses([c0, c1], [rot0, rot0], [l0, l0], dev)
    else:
        abd_sys = ABDSystem(
            lengths=torch.tensor([l0], device=dev),
            masses=torch.tensor([m0], device=dev),
            extents=torch.tensor([[2.0 * l0, w0, w0]], device=dev),
            kappa=torch.tensor([kappa], device=dev),
            dt=dt, gravity=9.81, dtype=torch.float32, device=dev,
        )
        abd_x0 = _abd_nodes_from_poses([c0], [rot0], [l0], dev)

    bv = BodyVertexCoupling(
        body_idx=torch.tensor([0], dtype=torch.long, device=dev),
        local_a=torch.tensor([[-l0, 0.0, 0.0]], dtype=torch.float32, device=dev),
        vertex_idx=torch.tensor([abd_sys.num_nodes + len(rod_sys.rest) - 1], dtype=torch.long, device=dev),
        stiffness=torch.tensor([jk], dtype=torch.float32, device=dev),
    )
    swing_axis = r_az @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    omega_t = _to_t(swing_axis * (swing_speed / max(c_len, 0.15)), dev)
    pivot_t = _to_t(pivot_np, dev)
    v_zero = torch.zeros(3, dtype=torch.float32, device=dev)
    abd_v0 = _rigid_velocity(abd_x0, pivot_t, v_zero, omega_t)
    rod_v0 = _rigid_velocity(rod_sys.rest, pivot_t, v_zero, omega_t, rod_sys.pinned)
    return CoupledSystem(
        name=f"train_manifold_{spec['regime']}_{int(spec['index']):05d}",
        dt=dt, device=dev,
        abd=abd_sys, abd_x0=abd_x0, abd_v0=abd_v0,
        rod=rod_sys, rod_v0=rod_v0,
        body_vertex_couplings=[bv],
        stiffness_span=ks / max(kb, 1e-4),
        mass_ratio=500.0,
        combination="rod+abd",
    )


def build_manifold_system(spec: dict[str, Any], device: torch.device | str = "cpu") -> CoupledSystem:
    """Deterministically reconstruct a certified CoupledSystem from its JSON-serializable spec."""
    dev = torch.device(device)
    regime = str(spec["regime"])
    if regime == "large_dt_swing":
        system = _build_large_dt_swing(spec, dev)
    elif regime == "hetero_extreme":
        system = _build_hetero_extreme(spec, dev)
    elif regime == "se3_free_spin":
        system = _build_se3_free_spin(spec, dev)
    elif regime == "stiff_suspension":
        system = _build_stiff_suspension(spec, dev)
    else:
        raise ValueError(f"Unknown manifold regime {regime!r}")
    assert_spec_eval_disjoint(spec, system)
    return system


__all__ = [
    "BUILDER_ID",
    "EVAL_FORBIDDEN_CLOTH_GRIDS",
    "EVAL_FORBIDDEN_ROD_VERTS",
    "EVAL_FORBIDDEN_SEED_MAX",
    "EVAL_FORBIDDEN_TET_CELLS",
    "EVAL_FORBIDDEN_TOTAL_VERTS",
    "MANIFOLD_REGIMES",
    "TRAIN_SEED_MIN",
    "assert_spec_eval_disjoint",
    "build_manifold_system",
    "sample_manifold_spec",
    "system_disjointness_signature",
]
