"""Vectorized 1D discrete rods/cables with analytical derivatives.

The elastic routines operate on ``(V, 3)`` vertex tensors and return scalar
energies, ``(V, 3)`` gradients, and exact diagonal Hessian blocks packed as
``(V, 6)`` in ``(xx, yy, zz, xy, xz, yz)`` order.  Only the diagonal blocks of
the full element Hessians are assembled; this is the block-Jacobi Hessian used
by :func:`nedo.energy.tet_hessian.solve_sym3x3`.

All element operations are vectorized PyTorch and work on CPU and CUDA.  The
Hessian projection is analytical: the two transverse eigenvalues of a
compressed distance/curvature Hessian are clamped to zero, followed by a tiny
relative diagonal floor.  Consequently stretched, well-conditioned states keep
their exact Hessian while compressed, buckled, and collapsed states remain
strictly positive definite.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np
import torch
from torch import Tensor


SYMMETRIC_3X3_ORDER = ("xx", "yy", "zz", "xy", "xz", "yz")
DT_CHOICES = (1.0 / 300.0, 1.0 / 120.0, 1.0 / 60.0, 1.0 / 30.0)


def sym3_to_matrix(hess6: Tensor) -> Tensor:
    """Unpack ``(..., 6)`` symmetric blocks to ``(..., 3, 3)`` matrices."""
    if hess6.shape[-1] != 6:
        raise ValueError(f"expected a final dimension of 6, got {hess6.shape}")
    xx, yy, zz, xy, xz, yz = hess6.unbind(dim=-1)
    row0 = torch.stack((xx, xy, xz), dim=-1)
    row1 = torch.stack((xy, yy, yz), dim=-1)
    row2 = torch.stack((xz, yz, zz), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


def matrix_to_sym3(blocks: Tensor) -> Tensor:
    """Pack symmetric ``(..., 3, 3)`` matrices into ``(..., 6)`` blocks."""
    if blocks.shape[-2:] != (3, 3):
        raise ValueError(f"expected (..., 3, 3) blocks, got {blocks.shape}")
    return torch.stack(
        (
            blocks[..., 0, 0],
            blocks[..., 1, 1],
            blocks[..., 2, 2],
            blocks[..., 0, 1],
            blocks[..., 0, 2],
            blocks[..., 1, 2],
        ),
        dim=-1,
    )


def _check_x(x: Tensor) -> None:
    if not isinstance(x, Tensor) or x.ndim != 2 or x.shape[1] != 3:
        raise ValueError(f"x must be a (V, 3) tensor, got {getattr(x, 'shape', None)}")
    if not x.is_floating_point():
        raise TypeError("x must have a floating-point dtype")


def _check_indices(indices: Tensor, width: int, name: str, x: Tensor) -> None:
    if indices.ndim != 2 or indices.shape[1] != width:
        raise ValueError(f"{name} must have shape (N, {width}), got {indices.shape}")
    if indices.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"{name} must contain int32 or int64 vertex indices")
    if indices.device != x.device:
        raise ValueError(f"{name} and x must be on the same device")


def _parameter(value: Tensor | float, count: int, x: Tensor, name: str) -> Tensor:
    result = torch.as_tensor(value, dtype=x.dtype, device=x.device)
    if result.ndim == 0:
        return result.expand(count)
    if result.ndim != 1 or result.shape[0] != count:
        raise ValueError(f"{name} must be scalar or have shape ({count},), got {result.shape}")
    return result


def _positive_floor(hess6: Tensor, spd_eps: float) -> Tensor:
    """Add a scale-aware diagonal floor to PSD packed vertex blocks."""
    if spd_eps <= 0.0:
        raise ValueError("spd_eps must be strictly positive")
    # The relative term survives float32 roundoff at large stiffness; the
    # absolute term also makes isolated/zero-stiffness vertices strictly SPD.
    floor = spd_eps * (1.0 + hess6[:, :3].abs().amax(dim=-1))
    regularizer = hess6.new_zeros(hess6.shape)
    regularizer[:, 0] = floor
    regularizer[:, 1] = floor
    regularizer[:, 2] = floor
    return hess6 + regularizer


def _distance_derivatives(
    delta: Tensor,
    rest_distance: Tensor,
    weight: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return energy, dE/d(delta), and projected d²E/d(delta)².

    For each element, E = w/2 * (|delta| - rest_distance)^2.  In the local
    radial/tangential basis its Hessian has eigenvalues ``w`` and
    ``w * (1 - rest_distance / |delta|)`` (twice).  Negative tangential
    eigenvalues are removed analytically.  The zero-length gradient is the
    zero subgradient; the caller's diagonal floor handles its null space.
    """
    length = torch.linalg.vector_norm(delta, dim=-1)
    safe_length = length.clamp_min(1.0e-12)
    direction = delta / safe_length[:, None]
    extension = length - rest_distance
    energy = 0.5 * weight * extension.square()
    gradient = (weight * extension / safe_length)[:, None] * delta

    outer = direction[:, :, None] * direction[:, None, :]
    identity = torch.eye(3, dtype=delta.dtype, device=delta.device).expand_as(outer)
    transverse = weight * (1.0 - rest_distance / safe_length)
    transverse = transverse.clamp_min(0.0)
    hessian = weight[:, None, None] * outer + transverse[:, None, None] * (identity - outer)
    return energy, gradient, hessian


def stretch_energy_grad_hessian(
    x: Tensor,
    edges: Tensor,
    rest_lengths: Tensor | float,
    stiffness: Tensor | float,
    *,
    spd_eps: float = 1.0e-12,
) -> tuple[Tensor, Tensor, Tensor]:
    """Evaluate discrete axial stretch elasticity.

    For edge ``e = (i, j)`` with current length ``L``::

        E_e = k_s / (2 * l_e) * (L - l_e)^2.

    The returned gradient is exact.  Each returned vertex block is the exact
    corresponding diagonal block of the full Hessian when ``L >= l_e`` and its
    SPD projection in compression.  A tiny scale-aware diagonal regularizer
    guarantees strict positive definiteness, including for isolated vertices.
    """
    _check_x(x)
    _check_indices(edges, 2, "edges", x)
    count = edges.shape[0]
    rest_lengths = _parameter(rest_lengths, count, x, "rest_lengths")
    stiffness = _parameter(stiffness, count, x, "stiffness")

    i, j = edges.unbind(dim=1)
    delta = x[j] - x[i]
    weight = stiffness / rest_lengths
    edge_energy, edge_gradient, edge_hessian = _distance_derivatives(delta, rest_lengths, weight)

    gradient = torch.zeros_like(x)
    gradient.index_add_(0, i, -edge_gradient)
    gradient.index_add_(0, j, edge_gradient)

    block6 = matrix_to_sym3(edge_hessian)
    hess6 = x.new_zeros((x.shape[0], 6))
    hess6.index_add_(0, i, block6)
    hess6.index_add_(0, j, block6)
    return edge_energy.sum(), gradient, _positive_floor(hess6, spd_eps)


def hinge_rest_geometry(rest: Tensor, hinges: Tensor) -> tuple[Tensor, Tensor]:
    """Compute ``((l_ab, l_bc), ||q_rest||)`` for every three-point hinge.

    ``q = (x_b-x_a)/l_ab - (x_c-x_b)/l_bc``.  The scalar rest curvature can be
    passed to :func:`bend_energy_grad_hessian` to make a curved rest shape a
    zero-energy, SE(3)-invariant equilibrium.
    """
    _check_x(rest)
    _check_indices(hinges, 3, "hinges", rest)
    a, b, c = hinges.unbind(dim=1)
    first = rest[b] - rest[a]
    second = rest[c] - rest[b]
    lengths = torch.stack(
        (torch.linalg.vector_norm(first, dim=-1), torch.linalg.vector_norm(second, dim=-1)), dim=-1
    )
    safe = lengths.clamp_min(1.0e-12)
    q = first / safe[:, :1] - second / safe[:, 1:]
    return lengths, torch.linalg.vector_norm(q, dim=-1)


def bend_energy_grad_hessian(
    x: Tensor,
    hinges: Tensor,
    hinge_rest_lengths: Tensor,
    stiffness: Tensor | float,
    *,
    rest_curvature: Tensor | float | None = None,
    spd_eps: float = 1.0e-12,
) -> tuple[Tensor, Tensor, Tensor]:
    """Evaluate vectorized three-point discrete bending.

    With ``q = (x_b-x_a)/l_ab - (x_c-x_b)/l_bc`` and
    ``l_bar = (l_ab+l_bc)/2``, the default energy is exactly::

        E_h = k_b / (2 * l_bar) * ||q||^2.

    Optional scalar ``rest_curvature=||q_rest||`` generalizes this to
    ``k_b/(2*l_bar) * (||q||-||q_rest||)^2``.  This is useful for curved rest
    cables: it is rotation invariant and zero at the rest shape.  Supplying a
    vector rest curvature is deliberately unsupported because a fixed vector
    target would break rotational invariance.

    Since q is linear in positions, vertex diagonal blocks are
    ``alpha_v^2 * d²E/dq²`` with
    ``alpha = (-1/l_ab, 1/l_ab+1/l_bc, -1/l_bc)``.  The implementation uses
    this analytical expression and no autograd or element loops.
    """
    _check_x(x)
    _check_indices(hinges, 3, "hinges", x)
    count = hinges.shape[0]
    lengths = torch.as_tensor(hinge_rest_lengths, dtype=x.dtype, device=x.device)
    if lengths.shape != (count, 2):
        raise ValueError(f"hinge_rest_lengths must have shape ({count}, 2), got {lengths.shape}")
    stiffness = _parameter(stiffness, count, x, "stiffness")
    if rest_curvature is None:
        curvature = x.new_zeros(count)
    else:
        curvature = _parameter(rest_curvature, count, x, "rest_curvature")

    a, b, c = hinges.unbind(dim=1)
    lab, lbc = lengths.unbind(dim=1)
    q = (x[b] - x[a]) / lab[:, None] - (x[c] - x[b]) / lbc[:, None]
    hinge_length = 0.5 * (lab + lbc)
    weight = stiffness / hinge_length
    hinge_energy, q_gradient, q_hessian = _distance_derivatives(q, curvature, weight)

    alpha = torch.stack((-1.0 / lab, 1.0 / lab + 1.0 / lbc, -1.0 / lbc), dim=1)
    corner_gradient = alpha[:, :, None] * q_gradient[:, None, :]
    gradient = torch.zeros_like(x)
    gradient.index_add_(0, hinges.reshape(-1), corner_gradient.reshape(-1, 3))

    # Each corner has its own alpha^2 multiplier but shares d²E/dq².
    corner_hessian = alpha.square()[:, :, None, None] * q_hessian[:, None, :, :]
    block6 = matrix_to_sym3(corner_hessian)
    hess6 = x.new_zeros((x.shape[0], 6))
    hess6.index_add_(0, hinges.reshape(-1), block6.reshape(-1, 6))
    return hinge_energy.sum(), gradient, _positive_floor(hess6, spd_eps)


def vertex_energy_grad_hessian(
    x: Tensor,
    inertial: Tensor,
    mass: Tensor | float,
    dt: float,
    *,
    gravity: float = 9.81,
    ground_k: float = 0.0,
    ground_y: float = 0.0,
    ground_radius: float = 0.0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Evaluate inertia, +Y gravity potential, and optional cubic ground contact.

    Contact uses penetration ``p = max(radius - (y-ground_y), 0)`` and
    ``E_ground = ground_k*p^3/3``.  It is C² at contact onset and adds only to
    the yy diagonal Hessian entry.
    """
    _check_x(x)
    if inertial.shape != x.shape:
        raise ValueError(f"inertial must have shape {x.shape}, got {inertial.shape}")
    if dt <= 0.0:
        raise ValueError("dt must be positive")
    if ground_k < 0.0 or ground_radius < 0.0:
        raise ValueError("ground_k and ground_radius must be nonnegative")
    mass = _parameter(mass, x.shape[0], x, "mass")

    difference = x - inertial
    inertia_weight = mass / (dt * dt)
    energy = 0.5 * (inertia_weight[:, None] * difference.square()).sum()
    energy = energy + (mass * float(gravity) * x[:, 1]).sum()
    gradient = inertia_weight[:, None] * difference
    gradient = gradient.clone()
    gradient[:, 1] += mass * float(gravity)

    hess6 = x.new_zeros((x.shape[0], 6))
    hess6[:, :3] = inertia_weight[:, None]
    if ground_k > 0.0:
        penetration = (float(ground_radius) - (x[:, 1] - float(ground_y))).clamp_min(0.0)
        energy = energy + (float(ground_k) / 3.0 * penetration.pow(3)).sum()
        gradient[:, 1] -= float(ground_k) * penetration.square()
        hess6[:, 1] += 2.0 * float(ground_k) * penetration
    return energy, gradient, hess6


class RodSystem:
    """Self-contained discrete rod incremental potential.

    ``rest_lengths`` and hinge geometry are computed from ``rest``.  Mass can
    be supplied per vertex; otherwise it is lumped from edge lengths using
    ``density``.  ``current`` in :meth:`eval_all` is accepted for API parity
    with other NeDO systems but is unused because this module has no friction.
    """

    def __init__(
        self,
        rest: Tensor,
        edges: Tensor,
        *,
        hinges: Tensor | None = None,
        stretch_stiffness: Tensor | float = 1.0,
        bend_stiffness: Tensor | float = 0.0,
        rest_curvature: Tensor | float | None = None,
        mass: Tensor | float | None = None,
        density: float = 1.0,
        dt: float = 1.0 / 60.0,
        gravity: float = 9.81,
        has_ground: bool = False,
        ground_y: float = 0.0,
        ground_radius: float = 0.0,
        ground_k: float = 1000.0,
        pinned: Tensor | None = None,
        spd_eps: float = 1.0e-12,
    ) -> None:
        _check_x(rest)
        _check_indices(edges, 2, "edges", rest)
        self.rest = rest.detach().contiguous()
        self.edges = edges.to(device=rest.device, dtype=torch.int64).contiguous()
        if hinges is None:
            hinges = torch.empty((0, 3), dtype=torch.int64, device=rest.device)
        _check_indices(hinges, 3, "hinges", rest)
        self.hinges = hinges.to(device=rest.device, dtype=torch.int64).contiguous()

        i, j = self.edges.unbind(dim=1)
        self.rest_lengths = torch.linalg.vector_norm(self.rest[j] - self.rest[i], dim=-1)
        self.hinge_rest_lengths, computed_curvature = hinge_rest_geometry(self.rest, self.hinges)
        self.rest_curvature = computed_curvature if rest_curvature is None else torch.as_tensor(
            rest_curvature, dtype=rest.dtype, device=rest.device
        )
        if bool((self.rest_lengths <= 0.0).any()):
            raise ValueError("all rest edges must have positive length")
        if self.hinges.shape[0] and bool((self.hinge_rest_lengths <= 0.0).any()):
            raise ValueError("all rest hinge edges must have positive length")

        self.stretch_stiffness = _parameter(stretch_stiffness, len(self.edges), rest, "stretch_stiffness").clone()
        self.bend_stiffness = _parameter(bend_stiffness, len(self.hinges), rest, "bend_stiffness").clone()
        if mass is None:
            vertex_mass = rest.new_zeros(len(rest))
            lumped = 0.5 * float(density) * self.rest_lengths
            vertex_mass.index_add_(0, i, lumped)
            vertex_mass.index_add_(0, j, lumped)
            mass = vertex_mass
        self.vertex_mass = _parameter(mass, len(rest), rest, "mass").clone()
        if bool((self.vertex_mass <= 0.0).any()):
            raise ValueError("every vertex must have positive mass")

        self.dt = float(dt)
        self.gravity = float(gravity)
        self.has_ground = bool(has_ground)
        self.ground_y = float(ground_y)
        self.ground_radius = float(ground_radius)
        self.ground_k = float(ground_k) if self.has_ground else 0.0
        self.spd_eps = float(spd_eps)
        if pinned is None:
            self.pinned = torch.zeros(len(rest), dtype=torch.bool, device=rest.device)
        else:
            self.pinned = pinned.to(device=rest.device, dtype=torch.bool).contiguous()

    @classmethod
    def from_sample(cls, sample: ProceduralRodSample, **overrides) -> RodSystem:
        """Construct a system directly from :class:`RodCurriculumSampler` output."""
        arguments = dict(
            rest=sample.rest,
            edges=sample.edges,
            hinges=sample.hinges,
            stretch_stiffness=sample.stretch_stiffness,
            bend_stiffness=sample.bend_stiffness,
            rest_curvature=sample.rest_curvature,
            mass=sample.vertex_mass,
            dt=sample.dt,
            gravity=sample.gravity,
            has_ground=sample.has_ground,
            ground_y=sample.ground_y,
            ground_radius=sample.ground_radius,
            ground_k=sample.ground_k,
            pinned=sample.pinned,
        )
        arguments.update(overrides)
        return cls(**arguments)

    def eval_all(
        self,
        x: Tensor,
        inertial: Tensor,
        current: Tensor | None = None,
        *,
        need_energy: bool = True,
        need_grad: bool = True,
        need_hess: bool = True,
    ) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
        """Evaluate stretch + bending + inertia + gravity + ground contact."""
        del current
        e_stretch, g_stretch, h_stretch = stretch_energy_grad_hessian(
            x, self.edges, self.rest_lengths, self.stretch_stiffness, spd_eps=self.spd_eps
        )
        e_bend, g_bend, h_bend = bend_energy_grad_hessian(
            x,
            self.hinges,
            self.hinge_rest_lengths,
            self.bend_stiffness,
            rest_curvature=self.rest_curvature,
            spd_eps=self.spd_eps,
        )
        e_vertex, g_vertex, h_vertex = vertex_energy_grad_hessian(
            x,
            inertial,
            self.vertex_mass,
            self.dt,
            gravity=self.gravity,
            ground_k=self.ground_k,
            ground_y=self.ground_y,
            ground_radius=self.ground_radius,
        )
        energy = e_stretch + e_bend + e_vertex if need_energy else None
        gradient = g_stretch + g_bend + g_vertex if need_grad else None
        hess6 = h_stretch + h_bend + h_vertex if need_hess else None
        return energy, gradient, hess6


# A descriptive alias for callers that prefer the model name over system name.
DiscreteRod = RodSystem


def rod_metrics(x: Tensor, rest_edges: Tensor, rest_lengths: Tensor) -> dict[str, float]:
    """Return stretch diagnostics and unit-stiffness chain bending energy.

    ``stretch_p99`` and ``max_stretch_err`` are the 99th-percentile and maximum
    absolute *relative* length errors ``abs(L-l)/l``.  Consecutive edges
    ``(a,b), (b,c)`` are interpreted as chain hinges for ``bend_energy``;
    non-chain edges simply do not contribute to that diagnostic.
    """
    _check_x(x)
    _check_indices(rest_edges, 2, "rest_edges", x)
    lengths = _parameter(rest_lengths, len(rest_edges), x, "rest_lengths")
    i, j = rest_edges.unbind(dim=1)
    current_lengths = torch.linalg.vector_norm(x[j] - x[i], dim=-1)
    error = (current_lengths - lengths).abs() / lengths
    if len(error):
        stretch_p99 = float(torch.quantile(error, 0.99))
        max_stretch_err = float(error.max())
    else:
        stretch_p99 = max_stretch_err = 0.0

    bend_energy = x.new_zeros(())
    if len(rest_edges) >= 2:
        connected = rest_edges[:-1, 1] == rest_edges[1:, 0]
        if bool(connected.any()):
            first_edges = rest_edges[:-1][connected]
            second_edges = rest_edges[1:][connected]
            hinges = torch.stack((first_edges[:, 0], first_edges[:, 1], second_edges[:, 1]), dim=1)
            hinge_lengths = torch.stack((lengths[:-1][connected], lengths[1:][connected]), dim=1)
            a, b, c = hinges.unbind(dim=1)
            lab, lbc = hinge_lengths.unbind(dim=1)
            q = (x[b] - x[a]) / lab[:, None] - (x[c] - x[b]) / lbc[:, None]
            bend_energy = (q.square().sum(dim=1) / (lab + lbc)).sum()
    return {
        "stretch_p99": stretch_p99,
        "max_stretch_err": max_stretch_err,
        "bend_energy": float(bend_energy),
    }


@dataclass
class ProceduralRodSample:
    """A complete procedurally generated rod/cable incremental-potential problem."""

    name: str
    regime: str
    rest: Tensor
    initial_positions: Tensor
    initial_velocity: Tensor
    edges: Tensor
    hinges: Tensor
    rest_lengths: Tensor
    hinge_rest_lengths: Tensor
    rest_curvature: Tensor
    stretch_stiffness: Tensor
    bend_stiffness: Tensor
    vertex_mass: Tensor
    pinned: Tensor
    pin_targets: Tensor | None
    dt: float
    gravity: float
    has_ground: bool
    ground_y: float
    ground_radius: float
    ground_k: float
    stiffness_ratio: float

    @property
    def mass(self) -> Tensor:
        """Alias matching the functional vertex-energy API."""
        return self.vertex_mass


RodRegime = Literal["hanging_cable", "catenary_chain", "braid", "net"]


class RodCurriculumSampler:
    """Procedural cables, catenaries, helical braids, and grid nets.

    Every sample has a stretch/bend stiffness ratio sampled logarithmically in
    the difficult 1e3..1e5 range and a timestep drawn from
    ``{1/300, 1/120, 1/60, 1/30}`` by default.
    """

    def __init__(
        self,
        *,
        stiffness_ratio_range: tuple[float, float] = (1.0e3, 1.0e5),
        bend_stiffness_range: tuple[float, float] = (1.0e-2, 1.0e1),
        dt_choices: tuple[float, ...] = DT_CHOICES,
        seed: int = 42,
    ) -> None:
        if stiffness_ratio_range[0] <= 0.0 or stiffness_ratio_range[1] < stiffness_ratio_range[0]:
            raise ValueError("invalid stiffness_ratio_range")
        self.stiffness_ratio_range = stiffness_ratio_range
        self.bend_stiffness_range = bend_stiffness_range
        self.dt_choices = tuple(float(dt) for dt in dt_choices)
        self.regimes: tuple[RodRegime, ...] = ("hanging_cable", "catenary_chain", "braid", "net")
        self.rng = np.random.default_rng(seed)

    def _log_uniform(self, bounds: tuple[float, float]) -> float:
        lo, hi = bounds
        if hi == lo:
            return float(lo)
        return float(math.exp(self.rng.uniform(math.log(lo), math.log(hi))))

    @staticmethod
    def _chain_topology(count: int, offset: int = 0) -> tuple[np.ndarray, np.ndarray]:
        vertices = np.arange(count, dtype=np.int64) + offset
        edges = np.stack((vertices[:-1], vertices[1:]), axis=1)
        hinges = np.stack((vertices[:-2], vertices[1:-1], vertices[2:]), axis=1)
        return edges, hinges

    def _geometry(self, regime: RodRegime) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rng = self.rng
        if regime == "hanging_cable":
            n = int(rng.integers(24, 49))
            t = np.linspace(0.0, 1.0, n)
            rest = np.zeros((n, 3), dtype=np.float64)
            rest[:, 1] = -float(rng.uniform(0.8, 1.5)) * t
            edges, hinges = self._chain_topology(n)
            pinned = np.zeros(n, dtype=bool)
            pinned[0] = True
        elif regime == "catenary_chain":
            n = int(rng.integers(28, 57))
            span = float(rng.uniform(0.8, 1.6))
            a = span * float(rng.uniform(0.35, 0.9))
            xx = np.linspace(-0.5 * span, 0.5 * span, n)
            rest = np.zeros((n, 3), dtype=np.float64)
            rest[:, 0] = xx
            rest[:, 1] = a * (np.cosh(xx / a) - np.cosh(0.5 * span / a))
            edges, hinges = self._chain_topology(n)
            pinned = np.zeros(n, dtype=bool)
            pinned[[0, -1]] = True
        elif regime == "braid":
            n = int(rng.integers(24, 41))
            strands = int(rng.integers(3, 5))
            length = float(rng.uniform(0.8, 1.4))
            radius = float(rng.uniform(0.035, 0.075))
            turns = float(rng.uniform(1.0, 2.5))
            t = np.linspace(0.0, 1.0, n)
            strands_xyz = []
            edge_parts = []
            hinge_parts = []
            pinned_parts = []
            for strand in range(strands):
                angle = 2.0 * math.pi * turns * t + 2.0 * math.pi * strand / strands
                points = np.stack(
                    (radius * np.cos(angle), -length * t, radius * np.sin(angle)), axis=1
                )
                strands_xyz.append(points)
                edges, hinges = self._chain_topology(n, offset=strand * n)
                edge_parts.append(edges)
                hinge_parts.append(hinges)
                pinned = np.zeros(n, dtype=bool)
                pinned[0] = True
                pinned_parts.append(pinned)
            # Sparse rungs couple the helices without destroying chain hinges.
            rung_levels = np.arange(3, n, 4, dtype=np.int64)
            rungs = []
            for strand in range(strands):
                following = (strand + 1) % strands
                rungs.append(np.stack((strand * n + rung_levels, following * n + rung_levels), axis=1))
            rest = np.concatenate(strands_xyz, axis=0)
            edges = np.concatenate(edge_parts + rungs, axis=0)
            hinges = np.concatenate(hinge_parts, axis=0)
            pinned = np.concatenate(pinned_parts)
        elif regime == "net":
            nx, ny = int(rng.integers(8, 14)), int(rng.integers(10, 18))
            xx = np.linspace(-0.45, 0.45, nx)
            yy = -np.linspace(0.0, 1.0, ny)
            grid = np.stack(np.meshgrid(xx, yy), axis=-1).reshape(-1, 2)
            rest = np.column_stack((grid, np.zeros(len(grid))))
            ids = np.arange(nx * ny, dtype=np.int64).reshape(ny, nx)
            horizontal = np.stack((ids[:, :-1].ravel(), ids[:, 1:].ravel()), axis=1)
            vertical = np.stack((ids[:-1, :].ravel(), ids[1:, :].ravel()), axis=1)
            edges = np.concatenate((horizontal, vertical), axis=0)
            horizontal_hinges = np.stack(
                (ids[:, :-2].ravel(), ids[:, 1:-1].ravel(), ids[:, 2:].ravel()), axis=1
            )
            vertical_hinges = np.stack(
                (ids[:-2, :].ravel(), ids[1:-1, :].ravel(), ids[2:, :].ravel()), axis=1
            )
            hinges = np.concatenate((horizontal_hinges, vertical_hinges), axis=0)
            pinned = np.zeros(nx * ny, dtype=bool)
            pinned[ids[0]] = True
        else:  # pragma: no cover - guarded by sample's normalization
            raise ValueError(f"unknown rod regime: {regime}")
        return rest, edges, hinges, pinned

    def sample(
        self,
        device: torch.device | str | None = None,
        *,
        regime: RodRegime | Literal["hanging", "catenary", "multi_strand_braid", "grid_net"] | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> ProceduralRodSample:
        """Generate one finite, fully connected rod problem on ``device``."""
        if regime is None:
            regime = str(self.rng.choice(self.regimes))
        aliases = {
            "hanging": "hanging_cable",
            "catenary": "catenary_chain",
            "multi_strand_braid": "braid",
            "grid_net": "net",
        }
        regime = aliases.get(regime, regime)
        if regime not in self.regimes:
            raise ValueError(f"regime must be one of {self.regimes}, got {regime!r}")

        rest_np, edges_np, hinges_np, pinned_np = self._geometry(regime)
        rng = self.rng
        initial_np = rest_np.copy()
        scale = max(float(np.ptp(rest_np, axis=0).max()), 1.0e-3)
        initial_np += rng.normal(0.0, 0.003 * scale, size=rest_np.shape)
        initial_np[pinned_np] = rest_np[pinned_np]
        velocity_np = rng.normal(0.0, 0.05, size=rest_np.shape)
        velocity_np[pinned_np] = 0.0

        device = torch.device("cpu") if device is None else torch.device(device)
        rest = torch.as_tensor(np.ascontiguousarray(rest_np), dtype=dtype, device=device)
        initial = torch.as_tensor(np.ascontiguousarray(initial_np), dtype=dtype, device=device)
        velocity = torch.as_tensor(np.ascontiguousarray(velocity_np), dtype=dtype, device=device)
        edges = torch.as_tensor(np.ascontiguousarray(edges_np), dtype=torch.int64, device=device)
        hinges = torch.as_tensor(np.ascontiguousarray(hinges_np), dtype=torch.int64, device=device)
        pinned = torch.as_tensor(np.ascontiguousarray(pinned_np), dtype=torch.bool, device=device)

        i, j = edges.unbind(dim=1)
        rest_lengths = torch.linalg.vector_norm(rest[j] - rest[i], dim=-1)
        hinge_lengths, rest_curvature = hinge_rest_geometry(rest, hinges)
        ratio = self._log_uniform(self.stiffness_ratio_range)
        base_bend = self._log_uniform(self.bend_stiffness_range)
        bend_stiffness = torch.full((len(hinges),), base_bend, dtype=dtype, device=device)
        stretch_stiffness = torch.full((len(edges),), base_bend * ratio, dtype=dtype, device=device)

        density = float(rng.uniform(0.05, 0.5))
        vertex_mass = rest.new_zeros(len(rest))
        lumped = 0.5 * density * rest_lengths
        vertex_mass.index_add_(0, i, lumped)
        vertex_mass.index_add_(0, j, lumped)

        has_ground = bool(rng.random() < 0.30)
        ground_y = float(rest[:, 1].min() - rng.uniform(0.02, 0.15)) if has_ground else 0.0
        ground_radius = 0.001
        ground_k = self._log_uniform((1.0e3, 1.0e5)) if has_ground else 0.0
        dt = float(rng.choice(self.dt_choices))

        sample = ProceduralRodSample(
            name=regime,
            regime=regime,
            rest=rest,
            initial_positions=initial,
            initial_velocity=velocity,
            edges=edges,
            hinges=hinges,
            rest_lengths=rest_lengths,
            hinge_rest_lengths=hinge_lengths,
            rest_curvature=rest_curvature,
            stretch_stiffness=stretch_stiffness,
            bend_stiffness=bend_stiffness,
            vertex_mass=vertex_mass,
            pinned=pinned,
            pin_targets=rest[pinned].clone(),
            dt=dt,
            gravity=9.81,
            has_ground=has_ground,
            ground_y=ground_y,
            ground_radius=ground_radius,
            ground_k=ground_k,
            stiffness_ratio=ratio,
        )
        # Fail at generation time rather than much later in a training worker.
        floating = (
            sample.rest,
            sample.initial_positions,
            sample.initial_velocity,
            sample.rest_lengths,
            sample.hinge_rest_lengths,
            sample.rest_curvature,
            sample.stretch_stiffness,
            sample.bend_stiffness,
            sample.vertex_mass,
        )
        if not all(bool(torch.isfinite(tensor).all()) for tensor in floating):
            raise RuntimeError("procedural rod generation produced non-finite values")
        if bool((sample.rest_lengths <= 0.0).any()) or bool((sample.vertex_mass <= 0.0).any()):
            raise RuntimeError("procedural rod generation produced degenerate geometry")
        return sample


__all__ = [
    "DT_CHOICES",
    "SYMMETRIC_3X3_ORDER",
    "DiscreteRod",
    "ProceduralRodSample",
    "RodCurriculumSampler",
    "RodSystem",
    "bend_energy_grad_hessian",
    "hinge_rest_geometry",
    "matrix_to_sym3",
    "rod_metrics",
    "stretch_energy_grad_hessian",
    "sym3_to_matrix",
    "vertex_energy_grad_hessian",
]
