# Legacy procedural sampler (API: TetCurriculumSampler.sample(device, regime=...), `sample.pinned`,
# regimes locking/hetero/drop/inversion) preserved verbatim from commit 8a74321 for
# experiments/foundation/train_rung1_tet.py. The spec'd API (pin_mask, cantilever_gravity,
# drop_impact, compression_or_twist, collapse_recovery, build_crucible_tet_benchmarks) lives in
# tet_generators.py.
"""Fast procedural 3D volumetric tetrahedral mesh and heterogeneous material field generators for Rung 1+."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch

from examples.scenes import _cuboid_tets


def _lame(young: np.ndarray | float, nu: np.ndarray | float, shift: bool = True):
    mu = young / (2.0 * (1.0 + nu))
    lam = young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    return mu, (lam + mu if shift else lam)


def _voxel_kuhn_tets(occ: np.ndarray, cell_sizes: tuple[float, float, float]):
    """Build Kuhn-split 6-tet/voxel mesh from a 3D boolean occupancy grid (nx, ny, nz) with zero orphan vertices."""
    nx, ny, nz = occ.shape
    cx, cy, cz = np.nonzero(occ)
    cells = np.stack((cx, cy, cz), axis=-1)
    ids = np.arange((nx + 1) * (ny + 1) * (nz + 1)).reshape(nx + 1, ny + 1, nz + 1)
    gx, gy, gz = np.meshgrid(np.arange(nx + 1), np.arange(ny + 1), np.arange(nz + 1), indexing="ij")
    rest = np.stack((gx * cell_sizes[0], gy * cell_sizes[1], gz * cell_sizes[2]), axis=-1).reshape(-1, 3).astype(np.float64)

    tets_list = []
    for order in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        corner = cells.copy()
        corners = [cells]
        for axis in order:
            corner = corner.copy()
            corner[:, axis] += 1
            corners.append(corner)
        tets_list.append(np.stack([ids[c[:, 0], c[:, 1], c[:, 2]] for c in corners], axis=1))
    tets = np.concatenate(tets_list, axis=0)

    used, inv = np.unique(tets, return_inverse=True)
    rest = rest[used]
    tets = inv.reshape(-1, 4)

    edges = rest[tets[:, 1:]] - rest[tets[:, :1]]
    flip = np.linalg.det(edges) < 0
    tets[flip] = tets[flip][:, [0, 2, 1, 3]]
    return rest, tets


def _deformed_ellipsoid_tets(n: int, radii: tuple[float, float, float]):
    """Smoothly map a centered subdivided cube [-1, 1]^3 onto an ellipsoid with guaranteed positive tet volume."""
    rest, tets = _cuboid_tets(n, n, n, 2.0 / n)
    rest = rest - 1.0
    x, y, z = rest[:, 0], rest[:, 1], rest[:, 2]
    x2, y2, z2 = x * x, y * y, z * z
    sx = x * np.sqrt(np.clip(1.0 - 0.5 * y2 - 0.5 * z2 + (y2 * z2) / 3.0, 1e-6, None))
    sy = y * np.sqrt(np.clip(1.0 - 0.5 * z2 - 0.5 * x2 + (z2 * x2) / 3.0, 1e-6, None))
    sz = z * np.sqrt(np.clip(1.0 - 0.5 * x2 - 0.5 * y2 + (x2 * y2) / 3.0, 1e-6, None))
    mapped = np.stack((sx * radii[0], sy * radii[1], sz * radii[2]), axis=-1)
    edges = mapped[tets[:, 1:]] - mapped[tets[:, :1]]
    flip = np.linalg.det(edges) < 0
    tets[flip] = tets[flip][:, [0, 2, 1, 3]]
    return mapped, tets


def _jitter_safe(rest: np.ndarray, tets: np.ndarray, rng: np.random.Generator, amp: float) -> np.ndarray:
    """Apply controlled vertex jitter while guaranteeing strictly positive tet volume."""
    if amp <= 0.0:
        return rest
    noise = rng.normal(0.0, amp, size=rest.shape)
    for scale in (1.0, 0.5, 0.25, 0.1):
        cand = rest + scale * noise
        edges = cand[tets[:, 1:]] - cand[tets[:, :1]]
        if np.all(np.linalg.det(edges) > 1e-12):
            return cand
    return rest


@dataclass
class ProceduralTetSample:
    name: str
    regime: str
    rest: torch.Tensor
    initial_positions: torch.Tensor
    initial_velocity: torch.Tensor
    tets: torch.Tensor
    pinned: torch.Tensor
    pin_targets: torch.Tensor | None
    tet_mu: torch.Tensor
    tet_lam: torch.Tensor
    tet_density: torch.Tensor
    dt: float
    gravity: float
    has_ground: bool
    ground_y: float
    poisson_ratio: float
    stiffness_ratio: float
    mass_ratio: float


class TetCurriculumSampler:
    """Fast procedural volumetric multi-regime sampler targeting locking, heterogeneity, large dt, and recovery."""

    def __init__(
        self,
        *,
        nu_range: tuple[float, float] = (0.30, 0.495),
        young_range: tuple[float, float] = (2e4, 5e5),
        stiffness_ratio_range: tuple[float, float] = (1.0, 10000.0),
        mass_ratio_range: tuple[float, float] = (1.0, 1000.0),
        dt_choices: tuple[float, ...] = (1.0 / 300.0, 1.0 / 120.0, 1.0 / 60.0, 1.0 / 30.0),
        seed: int = 42,
    ):
        self.nu_range = nu_range
        self.young_range = young_range
        self.stiffness_ratio_range = stiffness_ratio_range
        self.mass_ratio_range = mass_ratio_range
        self.dt_choices = dt_choices
        self.rng = np.random.default_rng(seed)

    def _sample_log_uniform(self, lo: float, hi: float) -> float:
        if hi <= lo:
            return float(lo)
        return float(math.exp(self.rng.uniform(math.log(lo), math.log(hi))))

    def _sample_nu(self, high_bias: bool = False) -> float:
        lo, hi = self.nu_range
        if hi <= lo:
            return float(lo)
        if high_bias:
            gap_lo = max(0.5 - hi, 5e-4)
            gap_hi = max(0.5 - lo, gap_lo * 1.01)
            gap = self._sample_log_uniform(gap_lo, gap_hi)
            return float(np.clip(0.5 - gap, lo, hi))
        return float(self.rng.uniform(lo, hi))

    def sample(self, device: torch.device, *, regime: str | None = None) -> ProceduralTetSample:
        rng = self.rng
        if regime is None:
            regime = str(rng.choice(["locking", "hetero", "drop", "inversion"], p=[0.40, 0.35, 0.15, 0.10]))

        geom_kind = str(rng.choice(["beam", "l_bracket", "hollow_box", "ellipsoid"], p=[0.50, 0.18, 0.17, 0.15]))
        if geom_kind == "beam":
            nx = int(rng.integers(6, 15))
            ny = int(rng.integers(2, 5))
            nz = int(rng.integers(2, 5))
            cx = float(rng.uniform(0.035, 0.075))
            cy = cx * float(rng.uniform(0.7, 1.4))
            cz = cx * float(rng.uniform(0.7, 1.4))
            occ = np.ones((nx, ny, nz), dtype=bool)
            rest_np, tets_np = _voxel_kuhn_tets(occ, (cx, cy, cz))
            cell_min = min(cx, cy, cz)
        elif geom_kind == "l_bracket":
            nx, ny, nz = int(rng.integers(7, 12)), int(rng.integers(5, 9)), int(rng.integers(2, 4))
            t_w = max(2, ny // 3)
            occ = np.zeros((nx, ny, nz), dtype=bool)
            occ[:, :t_w, :] = True
            occ[:t_w, :, :] = True
            c = float(rng.uniform(0.04, 0.065))
            rest_np, tets_np = _voxel_kuhn_tets(occ, (c, c, c))
            cell_min = c
        elif geom_kind == "hollow_box":
            nx, ny, nz = int(rng.integers(5, 8)), int(rng.integers(4, 7)), int(rng.integers(4, 7))
            occ = np.ones((nx, ny, nz), dtype=bool)
            occ[1:-1, 1:-1, 1:-1] = False
            c = float(rng.uniform(0.04, 0.065))
            rest_np, tets_np = _voxel_kuhn_tets(occ, (c, c, c))
            cell_min = c
        else:
            n = int(rng.integers(4, 7))
            r = float(rng.uniform(0.10, 0.22))
            radii = (r * float(rng.uniform(0.8, 1.4)), r * float(rng.uniform(0.8, 1.3)), r * float(rng.uniform(0.8, 1.3)))
            rest_np, tets_np = _deformed_ellipsoid_tets(n, radii)
            cell_min = r / n

        if rng.random() < 0.25:
            rest_np = _jitter_safe(rest_np, tets_np, rng, 0.12 * cell_min)

        nt = len(tets_np)
        tet_centers = rest_np[tets_np].mean(axis=1)
        x_min, x_max = float(rest_np[:, 0].min()), float(rest_np[:, 0].max())
        x_span = max(x_max - x_min, 1e-6)

        base_young = self._sample_log_uniform(*self.young_range)
        base_dens = self._sample_log_uniform(300.0, 2500.0)
        nu = self._sample_nu(high_bias=(regime == "locking"))
        stiff_ratio = 1.0
        mass_ratio = 1.0

        young_arr = np.full(nt, base_young, dtype=np.float64)
        nu_arr = np.full(nt, nu, dtype=np.float64)
        dens_arr = np.full(nt, base_dens, dtype=np.float64)

        if regime == "hetero" or rng.random() < 0.35:
            pat = str(rng.choice(["bands", "core_skin", "smooth_blocks"]))
            stiff_ratio = self._sample_log_uniform(max(5.0, self.stiffness_ratio_range[0]), self.stiffness_ratio_range[1])
            if pat == "bands":
                n_bands = int(rng.choice([2, 3, 4, 5]))
                band_id = np.floor((tet_centers[:, 0] - x_min) / (x_span / n_bands)).astype(np.int64) % 2
                young_arr = np.where(band_id == 0, base_young, base_young * stiff_ratio)
            elif pat == "core_skin":
                c0 = rest_np.mean(axis=0)
                r_norm = np.linalg.norm((tet_centers - c0) / np.maximum(np.ptp(rest_np, axis=0) * 0.5, 1e-6), axis=-1)
                young_arr = np.where(r_norm < 0.55, base_young * stiff_ratio, base_young)
            else:
                freq = rng.uniform(3.0, 10.0, size=3)
                phase = rng.uniform(0.0, 2.0 * math.pi, size=3)
                field = 0.5 * (1.0 + np.sin((tet_centers * freq + phase).sum(axis=-1)))
                young_arr = base_young * (stiff_ratio ** field)

            if rng.random() < 0.45 and self.mass_ratio_range[1] > 1.0:
                mass_ratio = self._sample_log_uniform(max(2.0, self.mass_ratio_range[0]), self.mass_ratio_range[1])
                band_m = np.floor((tet_centers[:, 0] - x_min) / (x_span / 4.0)).astype(np.int64) % 2
                dens_arr = np.where(band_m == 0, base_dens, base_dens * mass_ratio)

        mu_np, lam_np = _lame(young_arr, nu_arr, shift=True)

        dt = float(rng.choice(self.dt_choices))
        gravity = 9.81
        has_ground = False
        ground_y = 0.0
        pinned_np = np.zeros(len(rest_np), dtype=bool)
        init_np = rest_np.copy()
        vel_np = np.zeros_like(rest_np)

        if regime == "drop":
            q = rng.normal(size=4)
            q /= np.linalg.norm(q) + 1e-12
            w, xq, yq, zq = q
            rot = np.array([
                [1 - 2 * (yq * yq + zq * zq), 2 * (xq * yq - zq * w), 2 * (xq * zq + yq * w)],
                [2 * (xq * yq + zq * w), 1 - 2 * (xq * xq + zq * zq), 2 * (yq * zq - xq * w)],
                [2 * (xq * zq - yq * w), 2 * (yq * zq + xq * w), 1 - 2 * (xq * xq + yq * yq)],
            ])
            rest_np = (rest_np - rest_np.mean(0)) @ rot.T
            rest_np[:, 1] += float(rng.uniform(0.02, 0.25)) - rest_np[:, 1].min()
            init_np = rest_np.copy()
            vel_np[:, 1] = -float(rng.uniform(0.0, 2.0))
            has_ground = True
            ground_y = 0.0
        elif regime == "inversion":
            gravity = 0.0
            if rng.random() < 0.7:
                axis = int(rng.integers(0, 3))
                init_np[:, axis] = float(rest_np[:, axis].mean())
            else:
                init_np = rest_np + rng.normal(0.0, 0.35 * cell_min, size=rest_np.shape)
        else:
            bc = str(rng.choice(["cantilever", "hanging", "stretch_twist"], p=[0.60, 0.20, 0.20]))
            if bc == "cantilever":
                pinned_np = rest_np[:, 0] < (x_min + 1e-5)
                gravity = float(rng.uniform(5.0, 20.0))
            elif bc == "hanging":
                pinned_np = rest_np[:, 0] < (x_min + 1e-5)
                rest_np = rest_np[:, [1, 0, 2]].copy()
                rest_np[:, 1] *= -1.0
                init_np = rest_np.copy()
                gravity = float(rng.uniform(5.0, 20.0))
            else:
                left = rest_np[:, 0] < (x_min + 1e-5)
                right = rest_np[:, 0] > (x_max - 1e-5)
                pinned_np = left | right
                init_np = rest_np.copy()
                stretch = float(rng.uniform(-0.15, 0.20))
                init_np[right, 0] += stretch * x_span
                init_np[right, 1] += float(rng.uniform(-0.1, 0.1)) * x_span

        rest = torch.as_tensor(np.ascontiguousarray(rest_np), dtype=torch.float32, device=device)
        init_pos = torch.as_tensor(np.ascontiguousarray(init_np), dtype=torch.float32, device=device)
        init_vel = torch.as_tensor(np.ascontiguousarray(vel_np), dtype=torch.float32, device=device)
        tets = torch.as_tensor(np.ascontiguousarray(tets_np), dtype=torch.int64, device=device)
        pinned = torch.as_tensor(np.ascontiguousarray(pinned_np), dtype=torch.bool, device=device)
        pin_targets = init_pos[pinned].clone() if bool(pinned.any()) else None

        return ProceduralTetSample(
            name=f"{regime}_{geom_kind}",
            regime=regime,
            rest=rest,
            initial_positions=init_pos,
            initial_velocity=init_vel,
            tets=tets,
            pinned=pinned,
            pin_targets=pin_targets,
            tet_mu=torch.as_tensor(np.ascontiguousarray(mu_np), dtype=torch.float32, device=device),
            tet_lam=torch.as_tensor(np.ascontiguousarray(lam_np), dtype=torch.float32, device=device),
            tet_density=torch.as_tensor(np.ascontiguousarray(dens_arr), dtype=torch.float32, device=device),
            dt=dt,
            gravity=gravity,
            has_ground=has_ground,
            ground_y=ground_y,
            poisson_ratio=float(nu),
            stiffness_ratio=float(stiff_ratio),
            mass_ratio=float(mass_ratio),
        )
