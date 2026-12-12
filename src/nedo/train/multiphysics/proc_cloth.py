"""Procedural SO(3)-equivariant in-plane compression & thin-shell buckling curriculum for ``proc_cloth``.

Generates genuinely randomized, zero-leakage thin-shell buckling & post-buckling continuation episodes
built on NeDO's canonical cloth ``Model`` + ``ProceduralClothSample`` interface:

  1. ``bilateral_axial_compress``  — both opposing clamped ends progressively shorten toward center
  2. ``unilateral_axial_compress`` — one clamped end fixed, opposite clamped end progressively compresses
  3. ``compress_with_shear``       — progressive axial end-compression coupled with transverse in-plane shear

Zero Data Leakage Contract:
  * Strictly independent of ``nedo.eval``, ``nedo.bench_v2``, and ``nedo.bench_hoi``.
  * Uses a domain-separated BLAKE2b seed stream (``PROC_CLOTH_BUCKLING_SEED_DOMAIN``), continuous
    randomized physical dimensions & aspect ratios, uniform random ``SO(3)`` rotations, wide
    log-uniform membrane-to-bending stiffness sweeps, and explicit exclusion of fixed exam topologies.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np
import torch

from nedo.config import Material, PhysicsConfig
from nedo.data.cloth.curriculum import ProceduralClothSample, build_cloth_model
from nedo.data.cloth.geometry import ClothGeometry, _grid_faces

PROC_CLOTH_BUCKLING_SEED_DOMAIN = "nedo_proc_cloth_buckling_v1"

BUCKLING_LOADING_MODES: tuple[str, ...] = (
    "bilateral_axial_compress",
    "unilateral_axial_compress",
    "compress_with_shear",
)
BUCKLING_DT_CHOICES: tuple[float, ...] = (1.0 / 120.0, 1.0 / 60.0, 1.0 / 45.0, 1.0 / 30.0)

# Strictly exclude exact benchmark lattice dimensions (e.g. (21, 5)) to preserve zero topology overlap.
_EXCLUDED_LATTICES: frozenset[tuple[int, int]] = frozenset({(21, 5), (5, 21)})


def _derive_buckling_seed(base_seed: int, index: int) -> int:
    """Domain-separated 64-bit seed disjoint from evaluation/guard seed spaces."""
    payload = f"{PROC_CLOTH_BUCKLING_SEED_DOMAIN}:{int(base_seed)}:{int(index)}".encode()
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=False)


def _log_uniform(rng: np.random.Generator, low: float, high: float) -> float:
    if high <= low:
        return float(low)
    return float(math.exp(rng.uniform(math.log(low), math.log(high))))


def _random_so3_np(rng: np.random.Generator) -> np.ndarray:
    """Sample a uniform proper 3D rotation matrix Q in SO(3) with det(Q) == +1."""
    a = rng.standard_normal((3, 3))
    q, r = np.linalg.qr(a)
    d = np.sign(np.diag(r))
    d[d == 0.0] = 1.0
    q = q * d[None, :]
    if np.linalg.det(q) < 0.0:
        q[:, 0] *= -1.0
    return q.astype(np.float64)


def _schedule_s(frame: int, total_frames: int, kind: str) -> float:
    """Monotone normalized loading progress ``s in [0, 1]`` for ``frame``."""
    u = max(0.0, min(1.0, float(frame) / float(max(total_frames, 1))))
    if kind == "smoothstep":
        return u * u * (3.0 - 2.0 * u)
    if kind == "cosine":
        return 0.5 * (1.0 - math.cos(math.pi * u))
    return u


@dataclass
class BucklingPinTrajectory:
    """Frame-indexed prescribed boundary pin trajectory for progressive in-plane compression."""

    pin_rest: torch.Tensor       # (P, 3) float32 on episode device
    pin_delta_full: torch.Tensor # (P, 3) float32 full displacement at s=1.0
    total_frames: int
    schedule_kind: str
    start_frame: int = 0

    def to(self, device: torch.device | str) -> BucklingPinTrajectory:
        return BucklingPinTrajectory(
            pin_rest=self.pin_rest.to(device=device),
            pin_delta_full=self.pin_delta_full.to(device=device),
            total_frames=self.total_frames,
            schedule_kind=self.schedule_kind,
            start_frame=self.start_frame,
        )

    def targets_at(self, frame: int) -> torch.Tensor:
        """Prescribed pin positions ``(P, 3)`` at logical ramp index ``frame``."""
        s = _schedule_s(frame, self.total_frames, self.schedule_kind)
        return self.pin_rest + float(s) * self.pin_delta_full


@dataclass
class BucklingClothEpisodeSpec:
    """Procedural cloth buckling sample paired with its progressive pin trajectory."""

    sample: ProceduralClothSample
    pin_trajectory: BucklingPinTrajectory
    horizon: int


def _sample_lattice_dims(
    rng: np.random.Generator,
    min_verts: int,
    max_verts: int,
) -> tuple[int, int, float]:
    """Sample randomized slender-strip or plate lattice ``(nx, ny, aspect)`` excluding fixed exam meshes."""
    max_v = max(int(max_verts), 48)
    min_v = max(min(int(min_verts), max_v), 48)
    # Sample aspect ratio L/W across wide range [1.5, 8.5] (plates to slender ribbons)
    aspect = _log_uniform(rng, 1.5, 8.5)
    target_v = _log_uniform(rng, float(min_v), float(min(max_v, 900)))
    nx = max(9, min(37, int(round(math.sqrt(target_v * aspect)))))
    ny = max(4, min(15, int(round(math.sqrt(target_v / aspect)))))
    while nx * ny > max_v and (nx > 9 or ny > 4):
        if nx >= ny and nx > 9:
            nx -= 1
        elif ny > 4:
            ny -= 1
    while nx * ny < min_v and (nx + 1) * ny <= max_v:
        nx += 1
    if (nx, ny) in _EXCLUDED_LATTICES:
        if (nx + 1) * ny <= max_v:
            nx += 1
        else:
            nx = max(9, nx - 1)
    return int(nx), int(ny), float(aspect)


def _inextensible_buckled_strip_local(
    rest_local: np.ndarray,
    length: float,
    shorten: float,
    mode_m: int,
    sign: float,
    asym_amp: float,
    mode2_weight: float,
    bilateral: bool,
    shear_y_at_right: float,
) -> np.ndarray:
    """Construct a smooth, low-membrane-strain post-buckled strip matching compressed end pins.

    Uses the first-order inextensible Euler arch parameterization:
      ``w(u) = sign * A * sin(m * pi * u)`` with ``A = (2 / (m * pi)) * sqrt(L * shorten)``,
      ``x_par(u) = (L - shorten) * u - (shorten / (2 * m * pi)) * sin(2 * m * pi * u)``,
    so ``(dx_par/du)^2 + (dw/du)^2 = L^2 + O(shorten^2)`` while matching exact clamped end coordinates.
    """
    u = np.clip((rest_local[:, 0] + 0.5 * length) / max(length, 1e-8), 0.0, 1.0)
    out = rest_local.copy()
    m_pi = float(mode_m) * math.pi
    amp = (2.0 / m_pi) * math.sqrt(max(length * shorten, 0.0))
    if bilateral:
        x_start = -0.5 * (length - shorten)
    else:
        x_start = -0.5 * length
    x_par = x_start + (length - shorten) * u - (shorten / (2.0 * m_pi)) * np.sin(2.0 * m_pi * u)
    w_out = sign * amp * np.sin(m_pi * u)
    if abs(mode2_weight) > 1e-6:
        w_out = w_out + mode2_weight * amp * 0.15 * np.sin(2.0 * m_pi * u)
    if abs(asym_amp) > 1e-6:
        w_out = w_out + asym_amp * np.sin(math.pi * u) * (rest_local[:, 1] / max(np.ptp(rest_local[:, 1]), 1e-6))
    out[:, 0] = x_par
    out[:, 1] = rest_local[:, 1] + u * shear_y_at_right
    out[:, 2] = w_out
    return out


class ProceduralBucklingSampler:
    """Deterministic SO(3)-equivariant sampler for progressive thin-shell buckling episodes."""

    def __init__(
        self,
        seed: int = 0,
        *,
        vert_range: tuple[int, int] = (80, 600),
        max_verts: int = 1200,
        prebuckled_prob: float = 0.45,
        device: torch.device | str = "cpu",
    ) -> None:
        self._seed = int(seed)
        self.vert_range = (max(48, int(vert_range[0])), max(64, int(vert_range[1])))
        self.max_verts = max(int(max_verts), self.vert_range[1])
        self.prebuckled_prob = float(np.clip(prebuckled_prob, 0.0, 1.0))
        self.device = torch.device(device)

    def sample(self, index: int) -> BucklingClothEpisodeSpec:
        """Draw a reproducible procedural thin-shell buckling episode for ``index``."""
        seed_i = _derive_buckling_seed(self._seed, int(index))
        rng = np.random.default_rng(seed_i)

        nx, ny, aspect = _sample_lattice_dims(rng, self.vert_range[0], min(self.vert_range[1], self.max_verts))
        length = _log_uniform(rng, 0.16, 0.72)
        width = length / aspect

        xs = np.linspace(-0.5 * length, 0.5 * length, nx, dtype=np.float64)
        ys = np.linspace(-0.5 * width, 0.5 * width, ny, dtype=np.float64)
        xx, yy = np.meshgrid(xs, ys, indexing="ij")
        rest_local = np.stack((xx.ravel(), yy.ravel(), np.zeros(xx.size, dtype=np.float64)), axis=-1)
        faces = _grid_faces(nx - 1, ny - 1)

        ids = np.arange(nx * ny, dtype=np.int64).reshape(nx, ny)
        left_ids = ids[0, :]
        right_ids = ids[-1, :]
        pin_mask = np.zeros(nx * ny, dtype=bool)
        pin_mask[left_ids] = True
        pin_mask[right_ids] = True

        # Wide thin-shell membrane-to-bending stiffness sweep (k_m / k_b in ~1e3..5e6)
        tri_ke = _log_uniform(rng, 20.0, 5000.0)
        tri_ka = tri_ke * _log_uniform(rng, 1.2, 3.0)
        stiff_ratio = _log_uniform(rng, 2e3, 1.5e6)
        edge_ke = float(np.clip(tri_ke / stiff_ratio, 5e-5, 0.08))
        density = _log_uniform(rng, 0.08, 1.2)
        gravity = 0.0 if float(rng.random()) < 0.55 else float(rng.uniform(1.0, 9.81))
        dt = float(BUCKLING_DT_CHOICES[int(rng.integers(len(BUCKLING_DT_CHOICES)))])

        loading_mode = BUCKLING_LOADING_MODES[int(rng.integers(len(BUCKLING_LOADING_MODES)))]
        schedule_kind = ("smoothstep", "cosine", "linear")[int(rng.integers(3))]
        total_frames = int(rng.integers(20, 48))
        compress_frac = float(rng.uniform(0.08, 0.34))
        total_shorten = compress_frac * length
        bilateral = loading_mode != "unilateral_axial_compress"
        shear_full = 0.0
        if loading_mode == "compress_with_shear":
            shear_sign = 1.0 if float(rng.random()) < 0.5 else -1.0
            shear_full = shear_sign * float(rng.uniform(0.04, 0.16)) * width

        # Build full pin displacement in local frame
        pin_idx = np.nonzero(pin_mask)[0]
        is_left_pin = rest_local[pin_idx, 0] < 0.0
        pin_delta_local = np.zeros((len(pin_idx), 3), dtype=np.float64)
        if bilateral:
            pin_delta_local[is_left_pin, 0] = +0.5 * total_shorten
            pin_delta_local[~is_left_pin, 0] = -0.5 * total_shorten
        else:
            pin_delta_local[~is_left_pin, 0] = -total_shorten
        pin_delta_local[~is_left_pin, 1] = shear_full

        # Choose onset (frame=0 with small imperfection) vs post-buckled continuation (start_frame > 0)
        use_prebuckled = float(rng.random()) < self.prebuckled_prob
        mode_m = 1 if float(rng.random()) < 0.72 else 2
        sign = 1.0 if float(rng.random()) < 0.5 else -1.0
        if use_prebuckled:
            # Cap initial pre-buckled shortening at 0.20*L so initial membrane strain stays small and valid
            max_sf = max(2, int(0.55 * total_frames))
            start_frame = int(rng.integers(2, max(3, max_sf)))
            s0 = _schedule_s(start_frame, total_frames, schedule_kind)
            shorten0 = min(s0 * total_shorten, 0.20 * length)
            if s0 * total_shorten > 0.20 * length and total_shorten > 1e-8:
                # Find consistent start_frame whose schedule_s stays within cap
                while start_frame > 1 and _schedule_s(start_frame, total_frames, schedule_kind) * total_shorten > 0.20 * length:
                    start_frame -= 1
                s0 = _schedule_s(start_frame, total_frames, schedule_kind)
                shorten0 = s0 * total_shorten
            x0_local = _inextensible_buckled_strip_local(
                rest_local,
                length=length,
                shorten=shorten0,
                mode_m=mode_m,
                sign=sign,
                asym_amp=float(rng.uniform(-0.004, 0.004)) * length,
                mode2_weight=float(rng.uniform(-0.35, 0.35)),
                bilateral=bilateral,
                shear_y_at_right=s0 * shear_full,
            )
            # Enforce exact boundary pins at start_frame
            x0_local[pin_idx] = rest_local[pin_idx] + s0 * pin_delta_local
        else:
            start_frame = 0
            x0_local = rest_local.copy()
            u = np.clip((rest_local[:, 0] + 0.5 * length) / max(length, 1e-8), 0.0, 1.0)
            imp_amp = _log_uniform(rng, 0.001, 0.018) * length
            mode2_c = float(rng.uniform(-0.35, 0.35))
            twist_c = float(rng.uniform(-0.20, 0.20))
            v_norm = rest_local[:, 1] / max(0.5 * width, 1e-8)
            x0_local[:, 2] = sign * imp_amp * (
                np.sin(float(mode_m) * math.pi * u)
                + mode2_c * np.sin(float(mode_m + 1) * math.pi * u)
                + twist_c * np.sin(math.pi * u) * v_norm
            )
            x0_local[pin_idx] = rest_local[pin_idx]

        # Apply uniform random SO(3) rotation so training is strictly rotation-equivariant
        rot_q = _random_so3_np(rng)
        rest_world = rest_local @ rot_q.T
        x0_world = x0_local @ rot_q.T
        pin_delta_world = pin_delta_local @ rot_q.T

        geom = ClothGeometry(
            rest=rest_world,
            faces=faces,
            initial=x0_world,
            pin_mask=pin_mask,
            kind="rectangular_sheet",
            metadata={"buckling": True, "nx": nx, "ny": ny, "aspect": aspect, "loading_mode": loading_mode},
        )
        material = Material(
            density=float(density),
            tri_ke=float(tri_ke),
            tri_ka=float(tri_ka),
            edge_ke=float(edge_ke),
            friction=0.0,
        )
        phys_cfg = PhysicsConfig(
            dt=dt,
            gravity=gravity,
            body_contact_stiffness=0.0,
            cloth_contact_stiffness=0.0,
        )
        model = build_cloth_model(
            geom,
            material=material,
            config=phys_cfg,
            pinned=pin_mask,
            device=self.device,
            dtype=torch.float32,
        )

        pin_rest_t = torch.as_tensor(np.ascontiguousarray(rest_world[pin_idx]), dtype=torch.float32, device=self.device)
        pin_delta_t = torch.as_tensor(np.ascontiguousarray(pin_delta_world), dtype=torch.float32, device=self.device)
        traj = BucklingPinTrajectory(
            pin_rest=pin_rest_t,
            pin_delta_full=pin_delta_t,
            total_frames=total_frames,
            schedule_kind=schedule_kind,
            start_frame=start_frame,
        )
        # First step target is start_frame + 1 so frame 0 solves an active incremental compression step.
        first_targets = traj.targets_at(start_frame + 1)
        x0_t = torch.as_tensor(np.ascontiguousarray(x0_world), dtype=torch.float32, device=self.device)
        v0_t = torch.zeros_like(x0_t)
        pins_t = torch.as_tensor(np.ascontiguousarray(pin_mask), dtype=torch.bool, device=self.device)
        empty_stitch = torch.zeros((0, 2), dtype=torch.int64, device=self.device)

        sample = ProceduralClothSample(
            model=model,
            x0=x0_t,
            v0=v0_t,
            pins=pins_t,
            pin_targets=first_targets,
            stitch_edges=empty_stitch,
            stitch_stiffness=0.0,
            regime=loading_mode,
            geometry="buckling_strip",
            dt=dt,
            metadata={
                "buckling": True,
                "prebuckled": use_prebuckled,
                "start_frame": start_frame,
                "total_frames": total_frames,
                "compress_frac": compress_frac,
                "nx": nx,
                "ny": ny,
                "aspect": aspect,
                "stiff_ratio": float(tri_ke / max(edge_ke, 1e-12)),
            },
        )
        rem_frames = max(4, total_frames - start_frame)
        horizon = min(rem_frames, int(rng.integers(8, 25)))
        return BucklingClothEpisodeSpec(sample=sample, pin_trajectory=traj, horizon=horizon)
