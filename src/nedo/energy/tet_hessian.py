"""Per-tet heterogeneous Stable Neo-Hookean energy, gradient, exact 3x3 block-diagonal Hessian, and ground contact."""
import torch
import warp as wp

from ..warp_utils import KernelLauncher, from_torch, warp_stream

wp.set_module_options({"enable_backward": False})


@wp.func
def _tet_kinematics(x: wp.array[wp.vec3], tets: wp.array2d[wp.int32], dm: wp.mat33, t: int):
    i, j, k, l = tets[t, 0], tets[t, 1], tets[t, 2], tets[t, 3]
    f = wp.matrix_from_cols(x[j] - x[i], x[k] - x[i], x[l] - x[i]) * dm
    f0 = wp.vec3(f[0, 0], f[1, 0], f[2, 0])
    f1 = wp.vec3(f[0, 1], f[1, 1], f[2, 1])
    f2 = wp.vec3(f[0, 2], f[1, 2], f[2, 2])
    c0, c1, c2 = wp.cross(f1, f2), wp.cross(f2, f0), wp.cross(f0, f1)
    return i, j, k, l, f0, f1, f2, c0, c1, c2


@wp.func
def _outer_sym6(n: wp.vec3, s: float, diag_add: float):
    """Pack symmetric 3x3 matrix diag_add * I + s * (n n^T) into 6 floats (xx, yy, zz, xy, xz, yz)."""
    return (
        diag_add + s * n[0] * n[0],
        diag_add + s * n[1] * n[1],
        diag_add + s * n[2] * n[2],
        s * n[0] * n[1],
        s * n[0] * n[2],
        s * n[1] * n[2],
    )


@wp.func
def _atomic_add_sym6(h: wp.array2d[float], v: int, xx: float, yy: float, zz: float, xy: float, xz: float, yz: float):
    wp.atomic_add(h, v, 0, xx)
    wp.atomic_add(h, v, 1, yy)
    wp.atomic_add(h, v, 2, zz)
    wp.atomic_add(h, v, 3, xy)
    wp.atomic_add(h, v, 4, xz)
    wp.atomic_add(h, v, 5, yz)


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _tet_eval_het_kernel(
    x: wp.array[wp.vec3],
    tets: wp.array2d[wp.int32],
    dm_inverse: wp.array[wp.mat33],
    volume: wp.array[float],
    mu_arr: wp.array[float],
    lam_arr: wp.array[float],
    do_energy: int,
    do_grad: int,
    do_hess: int,
    energies: wp.array[float],
    grad: wp.array[wp.vec3],
    hess6: wp.array2d[float],
):
    t = wp.tid()
    dm = dm_inverse[t]
    vol = volume[t]
    mu = mu_arr[t]
    lam = lam_arr[t]
    i, j, k, l, f0, f1, f2, c0, c1, c2 = _tet_kinematics(x, tets, dm, t)
    det_f = wp.dot(f0, c0)
    alpha = 1.0 + mu / lam

    if do_energy != 0:
        stretch = det_f - alpha
        inv_c = wp.dot(f0, f0) + wp.dot(f1, f1) + wp.dot(f2, f2)
        energies[t] = vol * (0.5 * mu * (inv_c - 3.0) + 0.5 * lam * stretch * stretch - 0.5 * mu * mu / lam)

    if do_grad != 0:
        pressure = lam * (det_f - alpha)
        stress = wp.matrix_from_cols(mu * f0 + pressure * c0, mu * f1 + pressure * c1, mu * f2 + pressure * c2)
        h = vol * stress * wp.transpose(dm)
        gj = wp.vec3(h[0, 0], h[1, 0], h[2, 0])
        gk = wp.vec3(h[0, 1], h[1, 1], h[2, 1])
        gl = wp.vec3(h[0, 2], h[1, 2], h[2, 2])
        wp.atomic_add(grad, i, -gj - gk - gl)
        wp.atomic_add(grad, j, gj)
        wp.atomic_add(grad, k, gk)
        wp.atomic_add(grad, l, gl)

    if do_hess != 0:
        # Exact 3x3 vertex block-diagonal Hessian for Stable Neo-Hookean:
        # H_aa = vol * (mu * ||w_a||^2 * I + lam * (C w_a)(C w_a)^T), ALWAYS strictly SPD!
        cof = wp.matrix_from_cols(c0, c1, c2)
        w1 = wp.vec3(dm[0, 0], dm[0, 1], dm[0, 2])
        w2 = wp.vec3(dm[1, 0], dm[1, 1], dm[1, 2])
        w3 = wp.vec3(dm[2, 0], dm[2, 1], dm[2, 2])
        w0 = -w1 - w2 - w3

        n0 = cof * w0
        n1 = cof * w1
        n2 = cof * w2
        n3 = cof * w3

        xx, yy, zz, xy, xz, yz = _outer_sym6(n0, vol * lam, vol * mu * wp.dot(w0, w0))
        _atomic_add_sym6(hess6, i, xx, yy, zz, xy, xz, yz)
        xx, yy, zz, xy, xz, yz = _outer_sym6(n1, vol * lam, vol * mu * wp.dot(w1, w1))
        _atomic_add_sym6(hess6, j, xx, yy, zz, xy, xz, yz)
        xx, yy, zz, xy, xz, yz = _outer_sym6(n2, vol * lam, vol * mu * wp.dot(w2, w2))
        _atomic_add_sym6(hess6, k, xx, yy, zz, xy, xz, yz)
        xx, yy, zz, xy, xz, yz = _outer_sym6(n3, vol * lam, vol * mu * wp.dot(w3, w3))
        _atomic_add_sym6(hess6, l, xx, yy, zz, xy, xz, yz)


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _vertex_inertia_ground_kernel(
    x: wp.array[wp.vec3],
    inertial: wp.array[wp.vec3],
    current: wp.array[wp.vec3],
    mass: wp.array[float],
    dt: float,
    gravity: float,
    has_ground: int,
    ground_y: float,
    ground_radius: float,
    ground_k: float,
    friction: float,
    friction_eps: float,
    do_energy: int,
    do_grad: int,
    do_hess: int,
    energies: wp.array[float],
    grad: wp.array[wp.vec3],
    hess6: wp.array2d[float],
):
    i = wp.tid()
    m = mass[i]
    inv_dt2 = 1.0 / (dt * dt)
    w_inert = m * inv_dt2
    xi = x[i]
    diff = xi - inertial[i]

    e = float(0.0)
    g = wp.vec3(0.0)
    hyy_add = float(0.0)

    if do_energy != 0:
        e += 0.5 * w_inert * wp.dot(diff, diff) + m * gravity * xi[1]
    if do_grad != 0:
        g += w_inert * diff + wp.vec3(0.0, m * gravity, 0.0)

    if has_ground != 0 and ground_k > 0.0:
        gap = xi[1] - ground_y
        pen = wp.max(ground_radius - gap, 0.0)
        if pen > 0.0:
            load = ground_k * pen * pen
            if do_energy != 0:
                e += load * pen / 3.0
            if do_grad != 0:
                g += wp.vec3(0.0, -load, 0.0)
            if do_hess != 0:
                hyy_add += 2.0 * ground_k * pen
            if friction > 0.0:
                # Tangential Coulomb friction on ground plane (normal = +y)
                rel_x = xi[0] - current[i][0]
                rel_z = xi[2] - current[i][2]
                norm = wp.sqrt(rel_x * rel_x + rel_z * rel_z)
                eps = friction_eps * dt
                f_lim = friction * load
                if eps > 0.0 and norm < eps:
                    if do_energy != 0:
                        e += f_lim * (0.5 * norm * norm / eps)
                    if do_grad != 0:
                        s = f_lim / eps
                        g += wp.vec3(s * rel_x, 0.0, s * rel_z)
                elif norm > 0.0:
                    if do_energy != 0:
                        e += f_lim * (norm - 0.5 * eps)
                    if do_grad != 0:
                        s = f_lim / norm
                        g += wp.vec3(s * rel_x, 0.0, s * rel_z)

    if do_energy != 0:
        energies[i] = e
    if do_grad != 0:
        grad[i] = g
    if do_hess != 0:
        hess6[i, 0] = w_inert
        hess6[i, 1] = w_inert + hyy_add
        hess6[i, 2] = w_inert
        hess6[i, 3] = 0.0
        hess6[i, 4] = 0.0
        hess6[i, 5] = 0.0


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _batched_vertex_inertia_ground_kernel(
    x: wp.array[wp.vec3],
    inertial: wp.array[wp.vec3],
    current: wp.array[wp.vec3],
    mass: wp.array[float],
    dt_arr: wp.array[float],
    gravity_arr: wp.array[float],
    has_ground_arr: wp.array[wp.int32],
    ground_y_arr: wp.array[float],
    ground_radius: float,
    ground_k: float,
    do_energy: int,
    do_grad: int,
    do_hess: int,
    energies: wp.array[float],
    grad: wp.array[wp.vec3],
    hess6: wp.array2d[float],
):
    i = wp.tid()
    m = mass[i]
    dt = dt_arr[i]
    inv_dt2 = 1.0 / (dt * dt)
    w_inert = m * inv_dt2
    xi = x[i]
    diff = xi - inertial[i]
    grav = gravity_arr[i]

    e = float(0.0)
    g = wp.vec3(0.0)
    hyy_add = float(0.0)

    if do_energy != 0:
        e += 0.5 * w_inert * wp.dot(diff, diff) + m * grav * xi[1]
    if do_grad != 0:
        g += w_inert * diff + wp.vec3(0.0, m * grav, 0.0)

    if has_ground_arr[i] != 0 and ground_k > 0.0:
        gap = xi[1] - ground_y_arr[i]
        pen = wp.max(ground_radius - gap, 0.0)
        if pen > 0.0:
            load = ground_k * pen * pen
            if do_energy != 0:
                e += load * pen / 3.0
            if do_grad != 0:
                g += wp.vec3(0.0, -load, 0.0)
            if do_hess != 0:
                hyy_add += 2.0 * ground_k * pen

    if do_energy != 0:
        energies[i] = e
    if do_grad != 0:
        grad[i] = g
    if do_hess != 0:
        hess6[i, 0] = w_inert
        hess6[i, 1] = w_inert + hyy_add
        hess6[i, 2] = w_inert
        hess6[i, 3] = 0.0
        hess6[i, 4] = 0.0
        hess6[i, 5] = 0.0


@torch.no_grad()
def eval_batched_tet_packed(
    x: torch.Tensor,
    inertial: torch.Tensor,
    current: torch.Tensor,
    mass: torch.Tensor,
    dt_v: torch.Tensor,
    gravity_v: torch.Tensor,
    has_ground_v: torch.Tensor,
    ground_y_v: torch.Tensor,
    tets_i32: torch.Tensor,
    dm_inv: torch.Tensor,
    volume: torch.Tensor,
    tet_mu: torch.Tensor,
    tet_lam: torch.Tensor,
    v_lengths: torch.Tensor,
    t_lengths: torch.Tensor,
    *,
    ground_radius: float = 0.002,
    ground_k: float = 1000.0,
    need_energy: bool = True,
    need_grad: bool = True,
    need_hess: bool = False,
    hess6_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Single-launch batched evaluation for B concatenated heterogeneous tet meshes.

    ``hess6_out`` optionally supplies a static ``(nv, 6)`` buffer to accumulate into in-place (CUDA Graph
    capture / lagged Hessian reuse); otherwise a fresh tensor is allocated when ``need_hess``.
    """
    wp.init()
    device = x.device
    nv = len(x)
    nt = len(tets_i32)
    v_e = x.new_empty(nv) if need_energy else x.new_empty(0)
    t_e = x.new_empty(nt) if need_energy else x.new_empty(0)
    grad = x.new_empty((nv, 3)) if need_grad else x.new_empty((0, 3))
    if hess6_out is not None:
        if tuple(hess6_out.shape) != (nv, 6):
            raise ValueError(f"hess6_out must have shape ({nv}, 6), got {tuple(hess6_out.shape)}")
        hess6 = hess6_out
        need_hess = True
    else:
        hess6 = x.new_empty((nv, 6)) if need_hess else x.new_empty((0, 6))

    with wp.ScopedStream(warp_stream(device), sync_enter=False, sync_exit=False):
        wp.launch(
            _batched_vertex_inertia_ground_kernel,
            nv,
            inputs=[
                from_torch(x.contiguous(), dtype=wp.vec3),
                from_torch(inertial.contiguous(), dtype=wp.vec3),
                from_torch(current.contiguous(), dtype=wp.vec3),
                from_torch(mass.contiguous()),
                from_torch(dt_v.contiguous()),
                from_torch(gravity_v.contiguous()),
                from_torch(has_ground_v.contiguous()),
                from_torch(ground_y_v.contiguous()),
                float(ground_radius),
                float(ground_k),
                1 if need_energy else 0,
                1 if need_grad else 0,
                1 if need_hess else 0,
                from_torch(v_e),
                from_torch(grad, dtype=wp.vec3),
                from_torch(hess6),
            ],
        )
        wp.launch(
            _tet_eval_het_kernel,
            nt,
            inputs=[
                from_torch(x.contiguous(), dtype=wp.vec3),
                from_torch(tets_i32.contiguous()),
                from_torch(dm_inv.contiguous(), dtype=wp.mat33),
                from_torch(volume.contiguous()),
                from_torch(tet_mu.contiguous()),
                from_torch(tet_lam.contiguous()),
                1 if need_energy else 0,
                1 if need_grad else 0,
                1 if need_hess else 0,
                from_torch(t_e),
                from_torch(grad, dtype=wp.vec3),
                from_torch(hess6),
            ],
        )

    if need_energy:
        total = torch.segment_reduce(v_e, "sum", lengths=v_lengths, unsafe=True) + torch.segment_reduce(
            t_e, "sum", lengths=t_lengths, unsafe=True,
        )
    else:
        total = None
    return total, (grad if need_grad else None), (hess6 if need_hess else None)


def solve_sym3x3(hess6: torch.Tensor, rhs: torch.Tensor, eps: float = 1e-12, *, reg_rel: float = 1e-6) -> torch.Tensor:
    """Closed-form batched solve of symmetric positive definite 3x3 blocks H @ x = rhs.

    Normalizes each 3x3 block by its mean diagonal scale before cofactor/determinant
    computation so extreme stiff/IPC blocks (H ~ 1e13..1e30) never overflow float32.

    hess6: (..., 6) packed as (xx, yy, zz, xy, xz, yz).
    rhs:   (..., 3).
    """
    a0 = hess6[..., 0]
    b0 = hess6[..., 1]
    c0 = hess6[..., 2]
    d0 = hess6[..., 3]  # xy
    e0 = hess6[..., 4]  # xz
    f0 = hess6[..., 5]  # yz

    # Scale-normalize by mean diagonal so cofactors and det stay O(1) in float32.
    scale = ((a0 + b0 + c0) / 3.0).clamp_min(eps)
    inv_scale = 1.0 / scale
    reg = reg_rel + eps * inv_scale
    a = a0 * inv_scale + reg
    b = b0 * inv_scale + reg
    c = c0 * inv_scale + reg
    d = d0 * inv_scale
    e = e0 * inv_scale
    f = f0 * inv_scale

    # Cofactors of normalized symmetric 3x3 matrix [[a, d, e], [d, b, f], [e, f, c]].
    c00 = b * c - f * f
    c01 = e * f - d * c
    c02 = d * f - b * e
    c11 = a * c - e * e
    c12 = d * e - a * f
    c22 = a * b - d * d

    det = (a * c00 + d * c01 + e * c02).clamp_min(1e-18)
    inv_det_scale = inv_scale / det

    rx, ry, rz = rhs[..., 0], rhs[..., 1], rhs[..., 2]
    ox = (c00 * rx + c01 * ry + c02 * rz) * inv_det_scale
    oy = (c01 * rx + c11 * ry + c12 * rz) * inv_det_scale
    oz = (c02 * rx + c12 * ry + c22 * rz) * inv_det_scale
    return torch.stack((ox, oy, oz), dim=-1)


def compute_tet_dm_and_volume(rest: torch.Tensor, tets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    corners = rest[tets]
    dm = (corners[:, 1:] - corners[:, :1]).transpose(1, 2)
    vol = torch.linalg.det(dm.double()).to(rest.dtype) / 6.0
    dm_inv = torch.linalg.inv(dm.double()).to(rest.dtype).contiguous()
    return dm_inv, vol.contiguous()


def tet_deformation_det(x: torch.Tensor, tets: torch.Tensor, dm_inv: torch.Tensor) -> torch.Tensor:
    """Return det(F) = J for every tetrahedron."""
    corners = x[tets]
    ds = (corners[:, 1:] - corners[:, :1]).transpose(1, 2)
    f = ds @ dm_inv
    return torch.linalg.det(f)


class HeterogeneousTetSystem:
    """Self-contained GPU physics system for heterogeneous Stable Neo-Hookean tets with exact 3x3 block-diagonal Hessian."""

    def __init__(
        self,
        rest: torch.Tensor,
        tets: torch.Tensor,
        *,
        tet_mu: torch.Tensor,
        tet_lam: torch.Tensor,
        tet_density: torch.Tensor,
        pinned: torch.Tensor | None = None,
        dt: float = 1.0 / 60.0,
        gravity: float = 9.81,
        has_ground: bool = False,
        ground_y: float = 0.0,
        ground_radius: float = 0.002,
        ground_k: float = 1000.0,
        friction: float = 0.0,
        friction_eps: float = 0.01,
    ):
        wp.init()
        self.device = rest.device
        self.rest = rest.contiguous().float()
        self.tets = tets.to(device=self.device, dtype=torch.int64).contiguous()
        self.tets_i32 = self.tets.to(torch.int32).contiguous()
        self.dm_inv, self.volume = compute_tet_dm_and_volume(self.rest, self.tets)
        if bool((self.volume <= 0).any()):
            raise ValueError("rest tetrahedra must have strictly positive volume")

        self.tet_mu = tet_mu.to(device=self.device, dtype=torch.float32).contiguous()
        self.tet_lam = tet_lam.to(device=self.device, dtype=torch.float32).contiguous()
        self.tet_density = tet_density.to(device=self.device, dtype=torch.float32).contiguous()

        vertex_mass = torch.zeros(len(self.rest), device=self.device, dtype=torch.float32)
        tet_mass = self.volume * self.tet_density / 4.0
        for corner in range(4):
            vertex_mass.index_add_(0, self.tets[:, corner], tet_mass)
        self.vertex_mass = vertex_mass.contiguous()

        if pinned is None:
            self.pinned = torch.zeros(len(self.rest), dtype=torch.bool, device=self.device)
        else:
            self.pinned = pinned.to(device=self.device, dtype=torch.bool).contiguous()

        self.dt = float(dt)
        self.gravity = float(gravity)
        self.has_ground = bool(has_ground)
        self.ground_y = float(ground_y)
        self.ground_radius = float(ground_radius)
        self.ground_k = float(ground_k)
        self.friction = float(friction)
        self.friction_eps = float(friction_eps)

        self.launcher = KernelLauncher()
        self._tets_wp = from_torch(self.tets_i32)
        self._dm_inv_wp = from_torch(self.dm_inv, dtype=wp.mat33)
        self._vol_wp = from_torch(self.volume)
        self._mu_wp = from_torch(self.tet_mu)
        self._lam_wp = from_torch(self.tet_lam)
        self._mass_wp = from_torch(self.vertex_mass)
        self._empty_f = torch.empty(0, device=self.device, dtype=torch.float32)
        self._empty_v3 = torch.empty((0, 3), device=self.device, dtype=torch.float32)
        self._empty_h6 = torch.empty((0, 6), device=self.device, dtype=torch.float32)

    @torch.no_grad()
    def eval_all(
        self,
        x: torch.Tensor,
        inertial: torch.Tensor,
        current: torch.Tensor,
        *,
        need_energy: bool = True,
        need_grad: bool = True,
        need_hess: bool = False,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        n = len(self.rest)
        m = len(self.tets)
        v_e = x.new_empty(n) if need_energy else self._empty_f
        t_e = x.new_empty(m) if need_energy else self._empty_f
        grad = x.new_empty((n, 3)) if need_grad else self._empty_v3
        hess6 = x.new_empty((n, 6)) if need_hess else self._empty_h6

        with wp.ScopedStream(warp_stream(self.device), sync_enter=False, sync_exit=False):
            self.launcher.launch(
                _vertex_inertia_ground_kernel,
                n,
                inputs=[
                    (x.contiguous(), wp.vec3),
                    (inertial.contiguous(), wp.vec3),
                    (current.contiguous(), wp.vec3),
                    self._mass_wp,
                    self.dt,
                    self.gravity,
                    1 if self.has_ground else 0,
                    self.ground_y,
                    self.ground_radius,
                    self.ground_k,
                    self.friction,
                    self.friction_eps,
                    1 if need_energy else 0,
                    1 if need_grad else 0,
                    1 if need_hess else 0,
                    v_e,
                    (grad, wp.vec3),
                    hess6,
                ],
            )
            self.launcher.launch(
                _tet_eval_het_kernel,
                m,
                inputs=[
                    (x.contiguous(), wp.vec3),
                    self._tets_wp,
                    self._dm_inv_wp,
                    self._vol_wp,
                    self._mu_wp,
                    self._lam_wp,
                    1 if need_energy else 0,
                    1 if need_grad else 0,
                    1 if need_hess else 0,
                    t_e,
                    (grad, wp.vec3),
                    hess6,
                ],
            )

        energy = (v_e.sum() + t_e.sum()) if need_energy else None
        return energy, (grad if need_grad else None), (hess6 if need_hess else None)


def _snh_energy_grad_f64(
    x: torch.Tensor,
    inertial: torch.Tensor,
    current: torch.Tensor,
    tets: torch.Tensor,
    dm_inv: torch.Tensor,
    vol: torch.Tensor,
    mu: torch.Tensor,
    lam: torch.Tensor,
    mass: torch.Tensor,
    dt: float,
    gravity: float,
    has_ground: bool,
    ground_y: float,
    ground_radius: float,
    ground_k: float,
    friction: float = 0.0,
    friction_eps: float = 0.01,
):
    """Exact float64 energy, gradient, and 3x3 block-diagonal Hessian for Stable Neo-Hookean + inertia + ground."""
    inv_dt2 = 1.0 / (dt * dt)
    w_inert = mass * inv_dt2
    diff = x - inertial
    e = 0.5 * (w_inert[:, None] * diff.square()).sum() + (mass * gravity * x[:, 1]).sum()
    g = w_inert[:, None] * diff
    g[:, 1] += mass * gravity

    h6 = x.new_zeros((len(x), 6))
    h6[:, 0] = w_inert
    h6[:, 1] = w_inert
    h6[:, 2] = w_inert

    if has_ground and ground_k > 0.0:
        pen = (ground_radius - (x[:, 1] - ground_y)).clamp_min(0.0)
        load = ground_k * pen * pen
        e = e + (load * pen / 3.0).sum()
        g[:, 1] -= load
        h6[:, 1] += 2.0 * ground_k * pen
        if friction > 0.0:
            rel_x = x[:, 0] - current[:, 0]
            rel_z = x[:, 2] - current[:, 2]
            norm = torch.sqrt(rel_x * rel_x + rel_z * rel_z)
            eps = friction_eps * dt
            f_lim = friction * load
            in_stick = (eps > 0.0) & (norm < eps)
            in_slip = (~in_stick) & (norm > 0.0)
            if eps > 0.0:
                e_fric = torch.where(in_stick, f_lim * (0.5 * norm * norm / eps), torch.zeros_like(norm))
                s_fric = torch.where(in_stick, f_lim / eps, torch.zeros_like(norm))
            else:
                e_fric = torch.zeros_like(norm)
                s_fric = torch.zeros_like(norm)
            norm_safe = norm.clamp_min(1e-30)
            e_fric = torch.where(in_slip, f_lim * (norm - 0.5 * eps), e_fric)
            s_fric = torch.where(in_slip, f_lim / norm_safe, s_fric)
            e = e + e_fric.sum()
            g[:, 0] += s_fric * rel_x
            g[:, 2] += s_fric * rel_z
            h6[:, 0] += s_fric
            h6[:, 2] += s_fric

    # Tet kinematics in float64
    i, j, k, l = tets[:, 0], tets[:, 1], tets[:, 2], tets[:, 3]
    ds = torch.stack((x[j] - x[i], x[k] - x[i], x[l] - x[i]), dim=-1)  # (T, 3, 3)
    f = ds @ dm_inv
    f0, f1, f2 = f[:, :, 0], f[:, :, 1], f[:, :, 2]
    c0 = torch.linalg.cross(f1, f2, dim=-1)
    c1 = torch.linalg.cross(f2, f0, dim=-1)
    c2 = torch.linalg.cross(f0, f1, dim=-1)
    det_f = (f0 * c0).sum(-1)
    alpha = 1.0 + mu / lam
    stretch = det_f - alpha
    inv_c = (f * f).sum(dim=(-2, -1))
    e = e + (vol * (0.5 * mu * (inv_c - 3.0) + 0.5 * lam * stretch * stretch - 0.5 * mu * mu / lam)).sum()

    pressure = lam * stretch
    p0 = mu[:, None] * f0 + pressure[:, None] * c0
    p1 = mu[:, None] * f1 + pressure[:, None] * c1
    p2 = mu[:, None] * f2 + pressure[:, None] * c2
    stress = torch.stack((p0, p1, p2), dim=-1)
    h = (vol[:, None, None] * stress) @ dm_inv.transpose(-1, -2)  # (T, 3, 3)
    gj, gk, gl = h[:, :, 0], h[:, :, 1], h[:, :, 2]
    gi = -(gj + gk + gl)
    g.index_add_(0, i, gi)
    g.index_add_(0, j, gj)
    g.index_add_(0, k, gk)
    g.index_add_(0, l, gl)

    # Exact 3x3 block-diagonal Hessian (guaranteed SPD)
    cof = torch.stack((c0, c1, c2), dim=-1)
    w1, w2, w3 = dm_inv[:, 0, :], dm_inv[:, 1, :], dm_inv[:, 2, :]
    w0 = -(w1 + w2 + w3)
    for idx_v, wa in ((i, w0), (j, w1), (k, w2), (l, w3)):
        na = torch.bmm(cof, wa[:, :, None]).squeeze(-1)
        d_add = vol * mu * (wa * wa).sum(-1)
        vl = vol * lam
        block = torch.stack((
            d_add + vl * na[:, 0] * na[:, 0],
            d_add + vl * na[:, 1] * na[:, 1],
            d_add + vl * na[:, 2] * na[:, 2],
            vl * na[:, 0] * na[:, 1],
            vl * na[:, 0] * na[:, 2],
            vl * na[:, 1] * na[:, 2],
        ), dim=-1)
        h6.index_add_(0, idx_v, block)

    cache = (f0, f1, f2, c0, c1, c2, pressure, w_inert)
    return e, g, h6, cache


def _snh_hvp_f64(
    v: torch.Tensor,
    x: torch.Tensor,
    cache,
    tets: torch.Tensor,
    dm_inv: torch.Tensor,
    vol: torch.Tensor,
    mu: torch.Tensor,
    lam: torch.Tensor,
    has_ground: bool,
    ground_y: float,
    ground_radius: float,
    ground_k: float,
    current: torch.Tensor | None = None,
    dt: float = 1.0 / 60.0,
    friction: float = 0.0,
    friction_eps: float = 0.01,
) -> torch.Tensor:
    """Exact analytical Hessian-vector product for Stable Neo-Hookean + inertia + ground in float64."""
    f0, f1, f2, c0, c1, c2, pressure, w_inert = cache
    out = w_inert[:, None] * v
    if has_ground and ground_k > 0.0:
        pen = (ground_radius - (x[:, 1] - ground_y)).clamp_min(0.0)
        out[:, 1] += 2.0 * ground_k * pen * v[:, 1]
        if friction > 0.0 and current is not None:
            rel_x = x[:, 0] - current[:, 0]
            rel_z = x[:, 2] - current[:, 2]
            norm = torch.sqrt(rel_x * rel_x + rel_z * rel_z)
            eps = friction_eps * dt
            f_lim = friction * ground_k * pen * pen
            in_stick = (eps > 0.0) & (norm < eps)
            in_slip = (~in_stick) & (norm > 0.0)
            if eps > 0.0:
                s_stick = torch.where(in_stick, f_lim / eps, torch.zeros_like(norm))
                out[:, 0] += s_stick * v[:, 0]
                out[:, 2] += s_stick * v[:, 2]
            norm_safe = norm.clamp_min(1e-30)
            tx = rel_x / norm_safe
            tz = rel_z / norm_safe
            tv = tx * v[:, 0] + tz * v[:, 2]
            s_slip = torch.where(in_slip, f_lim / norm_safe, torch.zeros_like(norm))
            out[:, 0] += s_slip * (v[:, 0] - tx * tv)
            out[:, 2] += s_slip * (v[:, 2] - tz * tv)

    i, j, k, l = tets[:, 0], tets[:, 1], tets[:, 2], tets[:, 3]
    dds = torch.stack((v[j] - v[i], v[k] - v[i], v[l] - v[i]), dim=-1)
    df = dds @ dm_inv
    df0, df1, df2 = df[:, :, 0], df[:, :, 1], df[:, :, 2]

    dj = (c0 * df0 + c1 * df1 + c2 * df2).sum(-1)
    dc0 = torch.linalg.cross(df1, f2, dim=-1) + torch.linalg.cross(f1, df2, dim=-1)
    dc1 = torch.linalg.cross(df2, f0, dim=-1) + torch.linalg.cross(f2, df0, dim=-1)
    dc2 = torch.linalg.cross(df0, f1, dim=-1) + torch.linalg.cross(f0, df1, dim=-1)

    d_press = lam * dj
    dp0 = mu[:, None] * df0 + d_press[:, None] * c0 + pressure[:, None] * dc0
    dp1 = mu[:, None] * df1 + d_press[:, None] * c1 + pressure[:, None] * dc1
    dp2 = mu[:, None] * df2 + d_press[:, None] * c2 + pressure[:, None] * dc2
    dstress = torch.stack((dp0, dp1, dp2), dim=-1)
    dh = (vol[:, None, None] * dstress) @ dm_inv.transpose(-1, -2)
    gj, gk, gl = dh[:, :, 0], dh[:, :, 1], dh[:, :, 2]
    gi = -(gj + gk + gl)
    out.index_add_(0, i, gi)
    out.index_add_(0, j, gj)
    out.index_add_(0, k, gk)
    out.index_add_(0, l, gl)
    return out


@torch.no_grad()
def solve_newton_pcg(
    system: HeterogeneousTetSystem,
    x0: torch.Tensor,
    inertial: torch.Tensor,
    current: torch.Tensor,
    *,
    pin_targets: torch.Tensor | None = None,
    max_newton: int = 80,
    max_cg: int = 250,
    tol_grms: float = 1e-6,
    hvp_eps: float = 1e-5,
) -> tuple[torch.Tensor, dict]:
    """Exact float64 matrix-free Newton-PCG with analytical HVP, 3x3 block-Jacobi preconditioning, and Armijo line search."""
    x = x0.detach().clone().double()
    inert = inertial.detach().double()
    cur = current.detach().double()
    tets = system.tets
    dm_inv = system.dm_inv.double()
    vol = system.volume.double()
    mu = system.tet_mu.double()
    lam = system.tet_lam.double()
    mass = system.vertex_mass.double()
    pinned = system.pinned
    free = ~pinned
    pin_t = None if pin_targets is None else pin_targets.detach().double()
    if pin_t is not None and bool(pinned.any()):
        x[pinned] = pin_t

    def eval_f64(pos):
        return _snh_energy_grad_f64(
            pos, inert, cur, tets, dm_inv, vol, mu, lam, mass,
            system.dt, system.gravity, system.has_ground, system.ground_y,
            system.ground_radius, system.ground_k,
            friction=system.friction, friction_eps=system.friction_eps,
        )

    cur_e, g, h6, cache = eval_f64(x)
    g = g.masked_fill(pinned[:, None], 0.0)
    e0 = float(cur_e)
    g0_rms = float(g[free].square().mean().sqrt()) if bool(free.any()) else 0.0
    if g0_rms <= tol_grms:
        return x.float(), {"e0": e0, "e_star": e0, "g0_rms": g0_rms, "g_star_rms": g0_rms, "newton_iters": 0}

    newton_iters = 0
    damp = 1e-7
    for it in range(max_newton):
        g_rms = float(g[free].square().mean().sqrt())
        if g_rms <= tol_grms:
            break
        newton_iters = it + 1

        d = torch.zeros_like(x)
        r = -g
        z = solve_sym3x3(h6, r, eps=1e-18, reg_rel=0.0).masked_fill(pinned[:, None], 0.0)
        p = z.clone()
        rz = float((r * z).sum())
        r0_norm = float(r.norm())
        cg_tol = min(1e-2, max(1e-6, 0.1 * g_rms / max(g0_rms, 1e-12))) * r0_norm
        neg_curv = False

        for _ in range(max_cg):
            hp = _snh_hvp_f64(
                p, x, cache, tets, dm_inv, vol, mu, lam,
                system.has_ground, system.ground_y, system.ground_radius, system.ground_k,
                current=cur, dt=system.dt, friction=system.friction, friction_eps=system.friction_eps,
            ).masked_fill(pinned[:, None], 0.0)
            hp = hp + damp * (h6[:, :3] * p)
            php = float((p * hp).sum())
            if php <= 1e-24:
                neg_curv = True
                if float(d.norm()) == 0.0:
                    d = z
                break
            alpha = rz / php
            d = d + alpha * p
            r = r - alpha * hp
            if float(r.norm()) <= cg_tol:
                break
            z = solve_sym3x3(h6, r, eps=1e-18, reg_rel=0.0).masked_fill(pinned[:, None], 0.0)
            rz_new = float((r * z).sum())
            beta = rz_new / max(rz, 1e-30)
            p = z + beta * p
            rz = rz_new

        slope = float((g * d).sum())
        if slope >= 0.0 or not torch.isfinite(d).all():
            d = -solve_sym3x3(h6, g, eps=1e-18, reg_rel=0.0).masked_fill(pinned[:, None], 0.0)
            slope = float((g * d).sum())
            damp = min(damp * 10.0, 1.0)
        elif neg_curv:
            damp = min(damp * 5.0, 1.0)
        else:
            damp = max(damp * 0.5, 1e-9)

        step = 1.0
        accepted = False
        for _ in range(30):
            cand = x + step * d
            if pin_t is not None and bool(pinned.any()):
                cand[pinned] = pin_t
            e_new, g_new, h6_new, cache_new = eval_f64(cand)
            if torch.isfinite(e_new) and float(e_new) <= float(cur_e) + 1e-4 * step * slope:
                x = cand
                cur_e = e_new
                g = g_new.masked_fill(pinned[:, None], 0.0)
                h6 = h6_new
                cache = cache_new
                accepted = True
                break
            step *= 0.5
        if not accepted:
            damp = min(damp * 10.0, 10.0)
            if damp >= 10.0:
                break

    g_star_rms = float(g[free].square().mean().sqrt()) if bool(free.any()) else 0.0
    return x.float(), {
        "e0": e0,
        "e_star": float(cur_e),
        "g0_rms": g0_rms,
        "g_star_rms": g_star_rms,
        "newton_iters": newton_iters,
    }
