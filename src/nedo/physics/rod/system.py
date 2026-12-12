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

from typing import TYPE_CHECKING

import torch
from torch import Tensor

try:
    import warp as wp

    _HAS_WARP = True
except Exception:  # pragma: no cover
    wp = None  # type: ignore[assignment]
    _HAS_WARP = False

if TYPE_CHECKING:
    from .curriculum import ProceduralRodSample


if _HAS_WARP:

    @wp.kernel(enable_backward=False)
    def _rod_vertex_f32_kernel(
        x: wp.array(dtype=wp.vec3f),
        inertial: wp.array(dtype=wp.vec3f),
        mass: wp.array(dtype=wp.float32),
        inv_dt2: wp.float64,
        gravity: wp.float64,
        ground_k: wp.float64,
        ground_y: wp.float64,
        ground_radius: wp.float64,
        spd_floor: wp.float64,
        do_e: int,
        do_g: int,
        do_h: int,
        out_e: wp.array(dtype=wp.float64),
        out_g: wp.array(dtype=wp.vec3d),
        out_h: wp.array2d(dtype=wp.float64),
    ):
        v = wp.tid()
        xv = x[v]
        iv = inertial[v]
        x0 = wp.float64(xv[0])
        x1 = wp.float64(xv[1])
        x2 = wp.float64(xv[2])
        d0 = x0 - wp.float64(iv[0])
        d1 = x1 - wp.float64(iv[1])
        d2 = x2 - wp.float64(iv[2])
        m = wp.float64(mass[v])
        iw = m * inv_dt2

        pen = wp.float64(0.0)
        if ground_k > wp.float64(0.0):
            p = ground_radius - (x1 - ground_y)
            if p > wp.float64(0.0):
                pen = p

        if do_e != 0:
            e = wp.float64(0.5) * iw * (d0 * d0 + d1 * d1 + d2 * d2) + m * gravity * x1
            if pen > wp.float64(0.0):
                e = e + (ground_k / wp.float64(3.0)) * pen * pen * pen
            wp.atomic_add(out_e, 0, e)

        if do_g != 0:
            gy = iw * d1 + m * gravity
            if pen > wp.float64(0.0):
                gy = gy - ground_k * pen * pen
            out_g[v] = wp.vec3d(iw * d0, gy, iw * d2)

        if do_h != 0:
            h_diag = iw + spd_floor
            h_yy = h_diag
            if pen > wp.float64(0.0):
                h_yy = h_yy + wp.float64(2.0) * ground_k * pen
            out_h[v, 0] = h_diag
            out_h[v, 1] = h_yy
            out_h[v, 2] = h_diag
            out_h[v, 3] = wp.float64(0.0)
            out_h[v, 4] = wp.float64(0.0)
            out_h[v, 5] = wp.float64(0.0)

    @wp.kernel(enable_backward=False)
    def _rod_stretch_f32_kernel(
        x: wp.array(dtype=wp.vec3f),
        edges: wp.array2d(dtype=wp.int64),
        rest_lengths: wp.array(dtype=wp.float32),
        stiffness: wp.array(dtype=wp.float32),
        do_e: int,
        do_g: int,
        do_h: int,
        out_e: wp.array(dtype=wp.float64),
        out_g: wp.array(dtype=wp.vec3d),
        out_h: wp.array2d(dtype=wp.float64),
    ):
        e = wp.tid()
        i = int(edges[e, 0])
        j = int(edges[e, 1])
        l0 = wp.float64(rest_lengths[e])
        w = wp.float64(stiffness[e]) / l0
        xi = x[i]
        xj = x[j]
        delta = wp.vec3d(
            wp.float64(xj[0]) - wp.float64(xi[0]),
            wp.float64(xj[1]) - wp.float64(xi[1]),
            wp.float64(xj[2]) - wp.float64(xi[2]),
        )
        length = wp.length(delta)
        safe_len = wp.max(length, wp.float64(1.0e-12))
        ext = length - l0

        if do_e != 0:
            wp.atomic_add(out_e, 0, wp.float64(0.5) * w * ext * ext)

        if do_g != 0:
            g = (w * ext / safe_len) * delta
            wp.atomic_add(out_g, i, -g)
            wp.atomic_add(out_g, j, g)

        if do_h != 0:
            d = delta / safe_len
            trans = wp.max(w * (wp.float64(1.0) - l0 / safe_len), wp.float64(0.0))
            dw = w - trans
            h0 = trans + dw * d[0] * d[0]
            h1 = trans + dw * d[1] * d[1]
            h2 = trans + dw * d[2] * d[2]
            h3 = dw * d[0] * d[1]
            h4 = dw * d[0] * d[2]
            h5 = dw * d[1] * d[2]
            wp.atomic_add(out_h, i, 0, h0)
            wp.atomic_add(out_h, i, 1, h1)
            wp.atomic_add(out_h, i, 2, h2)
            wp.atomic_add(out_h, i, 3, h3)
            wp.atomic_add(out_h, i, 4, h4)
            wp.atomic_add(out_h, i, 5, h5)
            wp.atomic_add(out_h, j, 0, h0)
            wp.atomic_add(out_h, j, 1, h1)
            wp.atomic_add(out_h, j, 2, h2)
            wp.atomic_add(out_h, j, 3, h3)
            wp.atomic_add(out_h, j, 4, h4)
            wp.atomic_add(out_h, j, 5, h5)

    @wp.kernel(enable_backward=False)
    def _rod_bend_f32_kernel(
        x: wp.array(dtype=wp.vec3f),
        hinges: wp.array2d(dtype=wp.int64),
        hinge_rest_lengths: wp.array2d(dtype=wp.float32),
        bend_stiffness: wp.array(dtype=wp.float32),
        rest_curvature: wp.array(dtype=wp.float32),
        do_e: int,
        do_g: int,
        do_h: int,
        out_e: wp.array(dtype=wp.float64),
        out_g: wp.array(dtype=wp.vec3d),
        out_h: wp.array2d(dtype=wp.float64),
    ):
        h = wp.tid()
        a = int(hinges[h, 0])
        b = int(hinges[h, 1])
        c = int(hinges[h, 2])
        lab = wp.float64(hinge_rest_lengths[h, 0])
        lbc = wp.float64(hinge_rest_lengths[h, 1])
        inv_ab = wp.float64(1.0) / lab
        inv_bc = wp.float64(1.0) / lbc
        xa = x[a]
        xb = x[b]
        xc = x[c]
        q = (
            wp.vec3d(wp.float64(xb[0]) - wp.float64(xa[0]), wp.float64(xb[1]) - wp.float64(xa[1]), wp.float64(xb[2]) - wp.float64(xa[2])) * inv_ab
            - wp.vec3d(wp.float64(xc[0]) - wp.float64(xb[0]), wp.float64(xc[1]) - wp.float64(xb[1]), wp.float64(xc[2]) - wp.float64(xb[2])) * inv_bc
        )
        w = wp.float64(bend_stiffness[h]) / (wp.float64(0.5) * (lab + lbc))
        curv = wp.float64(rest_curvature[h])
        qlen = wp.length(q)
        safe_q = wp.max(qlen, wp.float64(1.0e-12))
        ext = qlen - curv

        if do_e != 0:
            wp.atomic_add(out_e, 0, wp.float64(0.5) * w * ext * ext)

        if do_g != 0:
            qg = (w * ext / safe_q) * q
            aa = -inv_ab
            ab = inv_ab + inv_bc
            ac = -inv_bc
            wp.atomic_add(out_g, a, aa * qg)
            wp.atomic_add(out_g, b, ab * qg)
            wp.atomic_add(out_g, c, ac * qg)

        if do_h != 0:
            d = q / safe_q
            trans = wp.max(w * (wp.float64(1.0) - curv / safe_q), wp.float64(0.0))
            dw = w - trans
            h0 = trans + dw * d[0] * d[0]
            h1 = trans + dw * d[1] * d[1]
            h2 = trans + dw * d[2] * d[2]
            h3 = dw * d[0] * d[1]
            h4 = dw * d[0] * d[2]
            h5 = dw * d[1] * d[2]
            aa = -inv_ab
            ab = inv_ab + inv_bc
            ac = -inv_bc
            s_a = aa * aa
            s_b = ab * ab
            s_c = ac * ac
            wp.atomic_add(out_h, a, 0, s_a * h0)
            wp.atomic_add(out_h, a, 1, s_a * h1)
            wp.atomic_add(out_h, a, 2, s_a * h2)
            wp.atomic_add(out_h, a, 3, s_a * h3)
            wp.atomic_add(out_h, a, 4, s_a * h4)
            wp.atomic_add(out_h, a, 5, s_a * h5)
            wp.atomic_add(out_h, b, 0, s_b * h0)
            wp.atomic_add(out_h, b, 1, s_b * h1)
            wp.atomic_add(out_h, b, 2, s_b * h2)
            wp.atomic_add(out_h, b, 3, s_b * h3)
            wp.atomic_add(out_h, b, 4, s_b * h4)
            wp.atomic_add(out_h, b, 5, s_b * h5)
            wp.atomic_add(out_h, c, 0, s_c * h0)
            wp.atomic_add(out_h, c, 1, s_c * h1)
            wp.atomic_add(out_h, c, 2, s_c * h2)
            wp.atomic_add(out_h, c, 3, s_c * h3)
            wp.atomic_add(out_h, c, 4, s_c * h4)
            wp.atomic_add(out_h, c, 5, s_c * h5)


_WP_ROD_DUMMY: dict[int, tuple[object, object, object]] = {}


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
        if (
            _HAS_WARP
            and x.is_cuda
            and not x.requires_grad
            and x.dtype == torch.float32
            and inertial.dtype == torch.float32
            and self.spd_eps <= 1.0e-8
            and self.vertex_mass.dtype == torch.float32
            and self.stretch_stiffness.dtype == torch.float32
            and self.bend_stiffness.dtype == torch.float32
        ):
            return self._eval_all_cuda_warp(
                x, inertial, need_energy=need_energy, need_grad=need_grad, need_hess=need_hess,
            )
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

    def _eval_all_cuda_warp(
        self,
        x: Tensor,
        inertial: Tensor,
        *,
        need_energy: bool,
        need_grad: bool,
        need_hess: bool,
    ) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
        """Fused 3-kernel CUDA Warp fast path computing only the requested outputs."""
        from ...warp_utils import warp_stream

        nv = int(x.shape[0])
        ne = int(self.edges.shape[0])
        nh = int(self.hinges.shape[0])
        dev = x.device
        dev_idx = int(dev.index or 0)
        dummies = _WP_ROD_DUMMY.get(dev_idx)
        if dummies is None:
            wp.init()
            d_e = wp.from_torch(torch.zeros(1, dtype=torch.float64, device=dev))
            d_g = wp.from_torch(torch.zeros((1, 3), dtype=torch.float64, device=dev), dtype=wp.vec3d)
            d_h = wp.from_torch(torch.zeros((1, 6), dtype=torch.float64, device=dev))
            dummies = (d_e, d_g, d_h)
            _WP_ROD_DUMMY[dev_idx] = dummies

        if need_energy:
            out_e_t = torch.zeros(1, dtype=torch.float64, device=dev)
            out_e_wp = wp.from_torch(out_e_t)
        else:
            out_e_t = None
            out_e_wp = dummies[0]

        if need_grad:
            out_g_t = torch.empty((nv, 3), dtype=torch.float64, device=dev)
            out_g_wp = wp.from_torch(out_g_t, dtype=wp.vec3d)
        else:
            out_g_t = None
            out_g_wp = dummies[1]

        if need_hess:
            out_h_t = torch.empty((nv, 6), dtype=torch.float64, device=dev)
            out_h_wp = wp.from_torch(out_h_t)
        else:
            out_h_t = None
            out_h_wp = dummies[2]

        do_e = 1 if need_energy else 0
        do_g = 1 if need_grad else 0
        do_h = 1 if need_hess else 0
        if (do_e | do_g | do_h) == 0:
            return None, None, None

        x_c = x.contiguous()
        inert_c = inertial.contiguous()
        x_wp = wp.from_torch(x_c, dtype=wp.vec3f)
        inert_wp = wp.from_torch(inert_c, dtype=wp.vec3f)
        ws = warp_stream(dev)

        wp.launch(
            _rod_vertex_f32_kernel,
            dim=nv,
            inputs=[
                x_wp,
                inert_wp,
                wp.from_torch(self.vertex_mass.contiguous()),
                float(1.0 / (self.dt * self.dt)),
                float(self.gravity),
                float(self.ground_k),
                float(self.ground_y),
                float(self.ground_radius),
                float(2.0 * self.spd_eps),
                do_e,
                do_g,
                do_h,
                out_e_wp,
                out_g_wp,
                out_h_wp,
            ],
            stream=ws,
        )
        if ne > 0:
            wp.launch(
                _rod_stretch_f32_kernel,
                dim=ne,
                inputs=[
                    x_wp,
                    wp.from_torch(self.edges),
                    wp.from_torch(self.rest_lengths.contiguous()),
                    wp.from_torch(self.stretch_stiffness.contiguous()),
                    do_e,
                    do_g,
                    do_h,
                    out_e_wp,
                    out_g_wp,
                    out_h_wp,
                ],
                stream=ws,
            )
        if nh > 0:
            wp.launch(
                _rod_bend_f32_kernel,
                dim=nh,
                inputs=[
                    x_wp,
                    wp.from_torch(self.hinges),
                    wp.from_torch(self.hinge_rest_lengths.contiguous()),
                    wp.from_torch(self.bend_stiffness.contiguous()),
                    wp.from_torch(self.rest_curvature.contiguous()),
                    do_e,
                    do_g,
                    do_h,
                    out_e_wp,
                    out_g_wp,
                    out_h_wp,
                ],
                stream=ws,
            )
        return (
            None if out_e_t is None else out_e_t.squeeze(0).to(torch.float32),
            None if out_g_t is None else out_g_t.to(torch.float32),
            None if out_h_t is None else out_h_t.to(torch.float32),
        )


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

