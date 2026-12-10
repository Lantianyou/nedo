import warp as wp

from ..collision.body import triangle_closest_point
from ..collision.separators import separation_eps
from .contact import cloth_contact_potential_mode, contact_potential_mode, friction_work

wp.set_module_options({"enable_backward": False})

# Term indices matching physical.TERM_NAMES.
_INERTIA = wp.constant(0)
_STRETCHING = wp.constant(1)
_BENDING = wp.constant(2)
_GRAVITY = wp.constant(3)
_BODY_CONTACT = wp.constant(4)
_BODY_FRICTION = wp.constant(5)
_CLOTH_CONTACT = wp.constant(6)
_CLOTH_FRICTION = wp.constant(7)


@wp.func
def stretching(a: wp.vec3, b: wp.vec3, dm00: float, dm10: float, dm01: float, dm11: float,
               area: float, mu: float, bulk: float, slope: float,
               compute_values: bool, compute_gradients: bool):
    f0, f1 = a * dm00 + b * dm10, a * dm01 + b * dm11
    cross = wp.cross(f0, f1)
    determinant = wp.dot(cross, cross)
    # Clamp J = sqrt(det) at 1e-10 and extend linearly in det below 1e-20 for C^1 continuity.
    ratio = wp.sqrt(wp.max(determinant, 1e-20))
    value = 0.0
    g1, g2 = wp.vec3(0.0), wp.vec3(0.0)
    if compute_values:
        invariant = wp.dot(f0, f0) + wp.dot(f1, f1)
        density = 0.5 * mu * (invariant - 2.0 * ratio) + 0.5 * bulk * (ratio - 1.0) * (ratio - 1.0)
        if determinant < 1e-20:
            density += slope * (determinant - 1e-20)
        value = area * density
    if compute_gradients:
        derivative = (bulk * (ratio - 1.0) - mu) / (2.0 * ratio)
        if determinant < 1e-20:
            derivative = slope
        p0 = area * (mu * f0 + 2.0 * derivative * wp.cross(f1, cross))
        p1 = area * (mu * f1 + 2.0 * derivative * wp.cross(cross, f0))
        g1, g2 = p0 * dm00 + p1 * dm01, p0 * dm10 + p1 * dm11
    return value, g1, g2


@wp.func
def normal_derivative(normal: wp.vec3, length: float, gradient: wp.vec3):
    return (gradient - normal * wp.dot(normal, gradient)) / length


@wp.func
def bending(x0: wp.vec3, x1: wp.vec3, x2: wp.vec3, x3: wp.vec3, weight: float,
            compute_values: bool, compute_gradients: bool):
    a, b, c, d = x2 - x0, x3 - x0, x3 - x1, x2 - x1
    first, second, edge = wp.cross(a, b), wp.cross(c, d), x3 - x2
    al, bl, el = wp.length(first), wp.length(second), wp.length(edge)
    value = 0.0
    zero = wp.vec3(0.0)
    gi, gj, gk, gl = zero, zero, zero, zero
    if al >= 1e-6 and bl >= 1e-6 and el >= 1e-6:
        n1, n2, tangent = first / al, second / bl, edge / el
        cross = wp.cross(n1, n2)
        cosine, sine = wp.dot(n1, n2), wp.dot(tangent, cross)
        angle = wp.atan2(sine, cosine)
        if compute_values:
            value = 0.5 * weight * angle * angle
        if compute_gradients:
            scale = weight * angle / (cosine * cosine + sine * sine)
            dc, ds = -sine * scale, cosine * scale
            g1 = normal_derivative(n1, al, dc * n2 + ds * wp.cross(n2, tangent))
            g2 = normal_derivative(n2, bl, dc * n1 + ds * wp.cross(tangent, n1))
            ge = normal_derivative(tangent, el, ds * cross)
            ga, gb, gc, gd = wp.cross(b, g1), wp.cross(g1, a), wp.cross(d, g2), wp.cross(g2, c)
            gi, gj, gk, gl = -ga - gb, -gc - gd, ga + gd - ge, gb + gc + ge
    return value, gi, gj, gk, gl


@wp.kernel
def weighted_gradients(gradients: wp.array2d[wp.vec3], weights: wp.array2d[float],
                       node_ids: wp.array[wp.int64], out: wp.array[wp.vec3]):
    i = wp.tid()
    row = int(0)
    if node_ids.shape[0] > 0:
        row = int(node_ids[i])
    value = wp.vec3(0.0)
    for term in range(gradients.shape[0]):
        value += weights[row, term] * gradients[term, i]
    out[i] = value


@wp.func
def _body_contact_terms(
    i: int, x_i: wp.vec3, current_i: wp.vec3,
    points: wp.array2d[wp.vec3], body_displacement: wp.array2d[wp.vec3], normals: wp.array2d[wp.vec3],
    body_radius: float, body_stiffness: float, friction: float, epsilon: float,
    contact_mode: int, barrier_eps: float,
):
    energy = float(0.0)
    work = float(0.0)
    contact_gradient = wp.vec3(0.0)
    slip_gradient = wp.vec3(0.0)
    for shape in range(points.shape[1]):
        normal = normals[i, shape]
        gap = wp.dot(x_i - points[i, shape], normal)
        value, load = contact_potential_mode(gap, body_radius, body_stiffness, contact_mode, barrier_eps)
        if load > 0.0:
            energy += value
            contact_gradient -= load * normal
            relative = x_i - current_i - body_displacement[i, shape]
            f_val, f_grad = friction_work(relative, normal, friction * load, epsilon)
            work += f_val
            slip_gradient += f_grad
    return energy, work, contact_gradient, slip_gradient


@wp.func
def vertex_energy(
    i: int,
    x: wp.array[wp.vec3], inertial: wp.array[wp.vec3], current: wp.array[wp.vec3],
    mass: wp.array[float], dt: float, gravity: float,
    points: wp.array2d[wp.vec3], body_displacement: wp.array2d[wp.vec3], normals: wp.array2d[wp.vec3],
    body_radius: float, body_stiffness: float, friction: float, epsilon: float,
    contact_mode: int, barrier_eps: float,
    values: wp.array2d[float], gradients: wp.array2d[wp.vec3],
    compute_gradients: bool,
):
    displacement = x[i] - inertial[i]
    values[_INERTIA, i] = mass[i] * wp.dot(displacement, displacement) / (2.0 * dt * dt)
    values[_GRAVITY, i] = gravity * mass[i] * x[i][1]
    if compute_gradients:
        gradients[_INERTIA, i] = mass[i] * displacement / (dt * dt)
        gradients[_GRAVITY, i] = wp.vec3(0.0, gravity * mass[i], 0.0)
    if points.shape[0] > 0:
        energy, work, contact_grad, slip_grad = _body_contact_terms(
            i, x[i], current[i], points, body_displacement, normals,
            body_radius, body_stiffness, friction, epsilon, contact_mode, barrier_eps)
        values[_BODY_CONTACT, i] = energy
        values[_BODY_FRICTION, i] = work
        if compute_gradients:
            gradients[_BODY_CONTACT, i] = contact_grad
            gradients[_BODY_FRICTION, i] = slip_grad


@wp.func
def stretching_energy(
    f: int,
    x: wp.array[wp.vec3], faces: wp.array2d[wp.int32], dm: wp.array3d[float], area: wp.array[float],
    mu: float, bulk: float, slope: float,
    values: wp.array2d[float], gradients: wp.array2d[wp.vec3],
    compute_gradients: bool,
):
    i, j, k = faces[f, 0], faces[f, 1], faces[f, 2]
    value, g1, g2 = stretching(x[j] - x[i], x[k] - x[i],
        dm[f, 0, 0], dm[f, 1, 0], dm[f, 0, 1], dm[f, 1, 1], area[f], mu, bulk, slope,
        True, compute_gradients)
    values[_STRETCHING, f] = value
    if compute_gradients:
        wp.atomic_add(gradients, _STRETCHING, i, -g1 - g2)
        wp.atomic_add(gradients, _STRETCHING, j, g1)
        wp.atomic_add(gradients, _STRETCHING, k, g2)


@wp.func
def bending_energy(
    h: int,
    x: wp.array[wp.vec3], hinges: wp.array2d[wp.int32], weight: wp.array[float],
    values: wp.array2d[float], gradients: wp.array2d[wp.vec3],
    compute_gradients: bool,
):
    i, j, k, l = hinges[h, 0], hinges[h, 1], hinges[h, 2], hinges[h, 3]
    value, gi, gj, gk, gl = bending(x[i], x[j], x[k], x[l], weight[h], True, compute_gradients)
    values[_BENDING, h] = value
    if compute_gradients:
        wp.atomic_add(gradients, _BENDING, i, gi)
        wp.atomic_add(gradients, _BENDING, j, gj)
        wp.atomic_add(gradients, _BENDING, k, gk)
        wp.atomic_add(gradients, _BENDING, l, gl)


@wp.func
def _vt_cull_and_closest(point: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3, radius: float):
    lower, upper = wp.min(a, wp.min(b, c)), wp.max(a, wp.max(b, c))
    magnitude = wp.max(1.0, wp.max(wp.max(wp.abs(point)), wp.max(wp.max(wp.abs(lower)), wp.max(wp.abs(upper)))))
    cutoff = radius + 40.0 * separation_eps(magnitude)
    gap = wp.max(wp.max(lower - point, point - upper), wp.vec3(0.0))
    if wp.dot(gap, gap) > cutoff * cutoff:
        return False, wp.vec3(0.0), wp.vec3(0.0)
    ab, ac = b - a, c - a
    axis = wp.cross(ab, ac)
    axis_squared = wp.length_sq(axis)
    edge_squared = wp.max(wp.length_sq(ab), wp.max(wp.length_sq(ac), wp.length_sq(c - b)))
    point_axis = wp.dot(point - a, axis)
    b_axis, c_axis = wp.dot(ab, axis), wp.dot(ac, axis)
    lower_axis = wp.min(0.0, wp.min(b_axis, c_axis))
    upper_axis = wp.max(0.0, wp.max(b_axis, c_axis))
    separation_axis = wp.max(0.0, wp.max(lower_axis - point_axis, point_axis - upper_axis))
    if axis_squared > 1.e-6 * edge_squared * edge_squared and separation_axis * separation_axis > cutoff * cutoff * axis_squared:
        return False, wp.vec3(0.0), wp.vec3(0.0)
    closest, bary = triangle_closest_point(a, b, c, point)
    return True, point - closest, bary


@wp.func
def _ee_cull_and_closest(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3, radius: float, edge_epsilon: float):
    lower1, upper1 = wp.min(a, b), wp.max(a, b)
    lower2, upper2 = wp.min(c, d), wp.max(c, d)
    magnitude = wp.max(1.0, wp.max(wp.max(wp.abs(lower1)), wp.max(wp.abs(upper1))))
    magnitude = wp.max(magnitude, wp.max(wp.max(wp.abs(lower2)), wp.max(wp.abs(upper2))))
    cutoff = radius + 40.0 * separation_eps(magnitude)
    gap = wp.max(wp.max(lower1 - upper2, lower2 - upper1), wp.vec3(0.0))
    if wp.dot(gap, gap) > cutoff * cutoff:
        return False, wp.vec3(0.0), wp.vec2(0.0)
    ab, cd = b - a, d - c
    axis = wp.cross(ab, cd)
    axis_squared = wp.length_sq(axis)
    b_axis = wp.dot(ab, axis)
    c_axis, d_axis = wp.dot(c - a, axis), wp.dot(d - a, axis)
    separation_axis = wp.max(0.0, wp.max(wp.min(0.0, b_axis) - wp.max(c_axis, d_axis),
                                        wp.min(c_axis, d_axis) - wp.max(0.0, b_axis)))
    if axis_squared > 1.e-8 * wp.length_sq(ab) * wp.length_sq(cd) and separation_axis * separation_axis > cutoff * cutoff * axis_squared:
        return False, wp.vec3(0.0), wp.vec2(0.0)
    parameters = wp.closest_point_edge_edge(a, b, c, d, edge_epsilon)
    s, t = parameters[0], parameters[1]
    separation = (a + s * ab) - (c + t * cd)
    return True, separation, wp.vec2(s, t)


@wp.func
def _cloth_contact_terms(
    separation: wp.vec3, ids: wp.vec4i, weights: wp.vec4,
    x: wp.array[wp.vec3], current: wp.array[wp.vec3],
    radius: float, stiffness: float, friction: float, epsilon: float,
    contact_mode: int, barrier_eps: float,
):
    distance = wp.length(separation)
    if not wp.isfinite(distance):
        return False, distance, float(0.0), wp.vec3(0.0), wp.vec3(0.0)
    if distance >= radius:
        return False, float(0.0), float(0.0), wp.vec3(0.0), wp.vec3(0.0)
    value, load = cloth_contact_potential_mode(distance, radius, stiffness, contact_mode, barrier_eps)
    normal = wp.vec3(0.0)
    if distance > 0.0:
        normal = separation / distance
    else:
        load = 0.0
    relative = wp.vec3(0.0)
    for corner in range(4):
        relative += weights[corner] * (x[ids[corner]] - current[ids[corner]])
    work, slip_gradient = friction_work(relative, normal, friction * load, epsilon)
    return True, value, work, -load * normal, slip_gradient


@wp.func
def _resolve_cloth_pair(
    pair: int, vertex_count: int,
    x: wp.array[wp.vec3], faces: wp.array2d[wp.int32], edges: wp.array2d[wp.int32],
    vertices: wp.array[wp.int32], face_ids: wp.array[wp.int32],
    first_edges: wp.array[wp.int32], second_edges: wp.array[wp.int32],
    radius: float, edge_epsilon: float,
):
    if pair < vertex_count:
        face = face_ids[pair]
        ids = wp.vec4i(int(vertices[pair]), int(faces[face, 0]), int(faces[face, 1]), int(faces[face, 2]))
        hit, separation, bary = _vt_cull_and_closest(x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]], radius)
        return hit, separation, ids, wp.vec4(1.0, -bary[0], -bary[1], -bary[2])
    row = pair - vertex_count
    first, second = first_edges[row], second_edges[row]
    ids = wp.vec4i(int(edges[first, 0]), int(edges[first, 1]), int(edges[second, 0]), int(edges[second, 1]))
    hit, separation, st = _ee_cull_and_closest(x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]], radius, edge_epsilon)
    return hit, separation, ids, wp.vec4(1.0 - st[0], st[0], st[1] - 1.0, -st[1])


@wp.func
def cloth_energy(
    pair: int, vertex_count: int,
    x: wp.array[wp.vec3], current: wp.array[wp.vec3], faces: wp.array2d[wp.int32], edges: wp.array2d[wp.int32],
    vertices: wp.array[wp.int32], face_ids: wp.array[wp.int32],
    first_edges: wp.array[wp.int32], second_edges: wp.array[wp.int32],
    radius: float, stiffness: float, friction: float, epsilon: float, edge_epsilon: float,
    contact_mode: int, barrier_eps: float,
    values: wp.array2d[float], gradients: wp.array2d[wp.vec3],
    compute_gradients: bool,
):
    hit, separation, ids, weights = _resolve_cloth_pair(
        pair, vertex_count, x, faces, edges, vertices, face_ids, first_edges, second_edges, radius, edge_epsilon)
    if not hit:
        return
    active, value, work, contact_force, slip_gradient = _cloth_contact_terms(
        separation, ids, weights, x, current, radius, stiffness, friction, epsilon, contact_mode, barrier_eps)
    if not active:
        if not wp.isfinite(value):
            wp.atomic_add(values, _CLOTH_CONTACT, pair % values.shape[1], value)
        return
    wp.atomic_add(values, _CLOTH_CONTACT, pair % values.shape[1], value)
    wp.atomic_add(values, _CLOTH_FRICTION, pair % values.shape[1], work)
    if compute_gradients:
        for corner in range(4):
            wp.atomic_add(gradients, _CLOTH_CONTACT, ids[corner], weights[corner] * contact_force)
            wp.atomic_add(gradients, _CLOTH_FRICTION, ids[corner], weights[corner] * slip_gradient)


@wp.kernel(module="unique", module_options={"enable_backward": False})
def vertex_gradient(
    x: wp.array[wp.vec3], inertial: wp.array[wp.vec3], current: wp.array[wp.vec3],
    mass: wp.array[float], dt: float, gravity: float,
    points: wp.array2d[wp.vec3], body_displacement: wp.array2d[wp.vec3], normals: wp.array2d[wp.vec3],
    body_radius: float, body_stiffness: float, friction: float, epsilon: float,
    contact_mode: int, barrier_eps: float,
    gradient: wp.array[wp.vec3],
):
    i = wp.tid()
    total = mass[i] * (x[i] - inertial[i]) / (dt * dt)
    total[1] += gravity * mass[i]
    if points.shape[0] > 0:
        _, _, contact_grad, slip_grad = _body_contact_terms(
            i, x[i], current[i], points, body_displacement, normals,
            body_radius, body_stiffness, friction, epsilon, contact_mode, barrier_eps)
        total += contact_grad + slip_grad
    gradient[i] = total


@wp.kernel(module="unique", module_options={"enable_backward": False})
def elasticity_gradient(
    x: wp.array[wp.vec3], faces: wp.array2d[wp.int32], dm: wp.array3d[float], area: wp.array[float],
    hinges: wp.array2d[wp.int32], bending_weight: wp.array[float],
    mu: float, bulk: float, slope: float,
    gradient: wp.array[wp.vec3],
):
    idx = wp.tid()
    if idx < faces.shape[0]:
        i, j, k = faces[idx, 0], faces[idx, 1], faces[idx, 2]
        _, g1, g2 = stretching(x[j] - x[i], x[k] - x[i],
            dm[idx, 0, 0], dm[idx, 1, 0], dm[idx, 0, 1], dm[idx, 1, 1],
            area[idx], mu, bulk, slope, False, True)
        wp.atomic_add(gradient, i, -g1 - g2)
        wp.atomic_add(gradient, j, g1)
        wp.atomic_add(gradient, k, g2)
    if idx < hinges.shape[0]:
        h0, h1, h2, h3 = hinges[idx, 0], hinges[idx, 1], hinges[idx, 2], hinges[idx, 3]
        _, gi, gj, gk, gl = bending(x[h0], x[h1], x[h2], x[h3], bending_weight[idx], False, True)
        wp.atomic_add(gradient, h0, gi)
        wp.atomic_add(gradient, h1, gj)
        wp.atomic_add(gradient, h2, gk)
        wp.atomic_add(gradient, h3, gl)


@wp.kernel(module="unique", module_options={"enable_backward": False})
def build_primitive_spheres(
    x: wp.array[wp.vec3], faces: wp.array2d[wp.int32], edges: wp.array2d[wp.int32],
    face_spheres: wp.array[wp.vec4], edge_spheres: wp.array[wp.vec4],
):
    idx = wp.tid()
    if idx < face_spheres.shape[0]:
        a, b, c = x[faces[idx, 0]], x[faces[idx, 1]], x[faces[idx, 2]]
        lo = wp.min(a, wp.min(b, c))
        hi = wp.max(a, wp.max(b, c))
        center = 0.5 * (lo + hi)
        r = wp.max(wp.length(a - center), wp.max(wp.length(b - center), wp.length(c - center)))
        mag = wp.max(1.0, wp.max(wp.max(wp.abs(lo)), wp.max(wp.abs(hi))))
        face_spheres[idx] = wp.vec4(center[0], center[1], center[2], r + 1.0e-5 * mag)
    if idx < edge_spheres.shape[0]:
        ea, eb = x[edges[idx, 0]], x[edges[idx, 1]]
        ec = 0.5 * (ea + eb)
        er = 0.5 * wp.length(eb - ea)
        emag = wp.max(1.0, wp.max(wp.max(wp.abs(ea)), wp.max(wp.abs(eb))))
        edge_spheres[idx] = wp.vec4(ec[0], ec[1], ec[2], er + 1.0e-5 * emag)


@wp.func
def _scatter_contact_gradient(
    separation: wp.vec3, ids: wp.vec4i, weights: wp.vec4,
    x: wp.array[wp.vec3], current: wp.array[wp.vec3],
    radius: float, stiffness: float, friction: float, epsilon: float,
    contact_mode: int, barrier_eps: float,
    gradient: wp.array[wp.vec3],
):
    active, _, _, contact_force, slip_gradient = _cloth_contact_terms(
        separation, ids, weights, x, current, radius, stiffness, friction, epsilon, contact_mode, barrier_eps)
    if active:
        force = contact_force + slip_gradient
        for corner in range(4):
            wp.atomic_add(gradient, ids[corner], weights[corner] * force)


@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def cloth_vt_gradient(
    x: wp.array[wp.vec3], current: wp.array[wp.vec3], faces: wp.array2d[wp.int32],
    face_spheres: wp.array[wp.vec4],
    vertices: wp.array[wp.int32], face_ids: wp.array[wp.int32],
    radius: float, stiffness: float, friction: float, epsilon: float,
    contact_mode: int, barrier_eps: float,
    pair_counts: wp.array[int], stride: int, gradient: wp.array[wp.vec3],
):
    vertex_count = vertices.shape[0]
    if pair_counts.shape[0] > 0:
        vertex_count = int(pair_counts[0])
    pair = wp.tid()
    while pair < vertex_count:
        v_id = int(vertices[pair])
        face = int(face_ids[pair])
        point = x[v_id]
        fs = face_spheres[face]
        dx, dy, dz = point[0] - fs[0], point[1] - fs[1], point[2] - fs[2]
        r_lim = fs[3] + radius
        if dx * dx + dy * dy + dz * dz <= r_lim * r_lim:
            ids = wp.vec4i(v_id, faces[face, 0], faces[face, 1], faces[face, 2])
            hit, separation, bary = _vt_cull_and_closest(point, x[ids[1]], x[ids[2]], x[ids[3]], radius)
            if hit:
                weights = wp.vec4(1.0, -bary[0], -bary[1], -bary[2])
                _scatter_contact_gradient(
                    separation, ids, weights, x, current,
                    radius, stiffness, friction, epsilon, contact_mode, barrier_eps, gradient)
        pair += stride


@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def cloth_ee_gradient(
    x: wp.array[wp.vec3], current: wp.array[wp.vec3], edges: wp.array2d[wp.int32],
    edge_spheres: wp.array[wp.vec4],
    first_edges: wp.array[wp.int32], second_edges: wp.array[wp.int32],
    radius: float, stiffness: float, friction: float, epsilon: float, edge_epsilon: float,
    contact_mode: int, barrier_eps: float,
    pair_counts: wp.array[int], stride: int, gradient: wp.array[wp.vec3],
):
    edge_count = first_edges.shape[0]
    if pair_counts.shape[0] > 0:
        edge_count = int(pair_counts[1])
    row = wp.tid()
    while row < edge_count:
        first, second = int(first_edges[row]), int(second_edges[row])
        s0 = edge_spheres[first]
        s1 = edge_spheres[second]
        dx, dy, dz = s0[0] - s1[0], s0[1] - s1[1], s0[2] - s1[2]
        r_lim = s0[3] + s1[3] + radius
        if dx * dx + dy * dy + dz * dz <= r_lim * r_lim:
            ids = wp.vec4i(edges[first, 0], edges[first, 1], edges[second, 0], edges[second, 1])
            hit, separation, st = _ee_cull_and_closest(
                x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]], radius, edge_epsilon)
            if hit:
                weights = wp.vec4(1.0 - st[0], st[0], st[1] - 1.0, -st[1])
                _scatter_contact_gradient(
                    separation, ids, weights, x, current,
                    radius, stiffness, friction, epsilon, contact_mode, barrier_eps, gradient)
        row += stride


@wp.struct
class EnergyTrajectory:
    count: int
    gravity: float
    body_radius: float
    cloth_radius: float
    edge_epsilon: float
    dt: float
    epsilon: float
    contact_mode: int
    barrier_eps: float
    x: wp.array[wp.vec3]
    inertial: wp.array[wp.vec3]
    current: wp.array[wp.vec3]
    mass: wp.array[float]
    faces: wp.array2d[wp.int32]
    dm: wp.array3d[float]
    area: wp.array[float]
    hinges: wp.array2d[wp.int32]
    bending_weight: wp.array[float]
    edges: wp.array2d[wp.int32]
    vertices: wp.array[wp.int32]
    face_ids: wp.array[wp.int32]
    first_edges: wp.array[wp.int32]
    second_edges: wp.array[wp.int32]
    points: wp.array2d[wp.vec3]
    body_displacement: wp.array2d[wp.vec3]
    normals: wp.array2d[wp.vec3]
    mu: float
    bulk: float
    slope: float
    body_friction: float
    cloth_friction: float
    body_k: float
    cloth_k: float
    values: wp.array2d[float]
    gradients: wp.array2d[wp.vec3]
    summed_gradient: wp.array[wp.vec3]


@wp.func
def trajectory_energy(index: int, t: EnergyTrajectory, gradients: bool):
    if index < t.x.shape[0]:
        vertex_energy(index, t.x, t.inertial, t.current, t.mass, t.dt, t.gravity,
                      t.points, t.body_displacement, t.normals, t.body_radius, t.body_k,
                      t.body_friction, t.epsilon, t.contact_mode, t.barrier_eps,
                      t.values, t.gradients, gradients)
    if index < t.faces.shape[0]:
        stretching_energy(index, t.x, t.faces, t.dm, t.area, t.mu, t.bulk,
                          t.slope, t.values, t.gradients, gradients)
    if index < t.hinges.shape[0]:
        bending_energy(index, t.x, t.hinges, t.bending_weight, t.values, t.gradients, gradients)
    if t.cloth_k != 0.0 and index < t.vertices.shape[0] + t.first_edges.shape[0]:
        cloth_energy(index, t.vertices.shape[0], t.x, t.current, t.faces, t.edges, t.vertices,
                     t.face_ids, t.first_edges, t.second_edges, t.cloth_radius, t.cloth_k,
                     t.cloth_friction, t.epsilon, t.edge_epsilon, t.contact_mode, t.barrier_eps,
                     t.values, t.gradients, gradients)


@wp.func
def trajectory_gradient(index: int, t: EnergyTrajectory):
    if index < t.x.shape[0]:
        total = t.mass[index] * (t.x[index] - t.inertial[index]) / (t.dt * t.dt)
        total[1] += t.gravity * t.mass[index]
        if t.points.shape[0] > 0:
            _, _, contact_grad, slip_grad = _body_contact_terms(
                index, t.x[index], t.current[index], t.points, t.body_displacement, t.normals,
                t.body_radius, t.body_k, t.body_friction, t.epsilon, t.contact_mode, t.barrier_eps)
            total += contact_grad + slip_grad
        wp.atomic_add(t.summed_gradient, index, total)
    if index < t.faces.shape[0]:
        i, j, k = t.faces[index, 0], t.faces[index, 1], t.faces[index, 2]
        _, g1, g2 = stretching(t.x[j] - t.x[i], t.x[k] - t.x[i],
            t.dm[index, 0, 0], t.dm[index, 1, 0], t.dm[index, 0, 1], t.dm[index, 1, 1],
            t.area[index], t.mu, t.bulk, t.slope, False, True)
        wp.atomic_add(t.summed_gradient, i, -g1 - g2)
        wp.atomic_add(t.summed_gradient, j, g1)
        wp.atomic_add(t.summed_gradient, k, g2)
    if index < t.hinges.shape[0]:
        h0, h1, h2, h3 = t.hinges[index, 0], t.hinges[index, 1], t.hinges[index, 2], t.hinges[index, 3]
        _, gi, gj, gk, gl = bending(t.x[h0], t.x[h1], t.x[h2], t.x[h3], t.bending_weight[index], False, True)
        wp.atomic_add(t.summed_gradient, h0, gi)
        wp.atomic_add(t.summed_gradient, h1, gj)
        wp.atomic_add(t.summed_gradient, h2, gk)
        wp.atomic_add(t.summed_gradient, h3, gl)
    if t.cloth_k != 0.0 and index < t.vertices.shape[0] + t.first_edges.shape[0]:
        hit, separation, ids, weights = _resolve_cloth_pair(
            index, t.vertices.shape[0], t.x, t.faces, t.edges,
            t.vertices, t.face_ids, t.first_edges, t.second_edges, t.cloth_radius, t.edge_epsilon)
        if hit:
            _scatter_contact_gradient(
                separation, ids, weights, t.x, t.current,
                t.cloth_radius, t.cloth_k, t.cloth_friction, t.epsilon,
                t.contact_mode, t.barrier_eps, t.summed_gradient)


@wp.func
def trajectory_total_energy(index: int, t: EnergyTrajectory):
    e_sum = float(0.0)
    if index < t.x.shape[0]:
        displacement = t.x[index] - t.inertial[index]
        inv_dt2 = 1.0 / (t.dt * t.dt)
        m = t.mass[index]
        e_sum += 0.5 * m * wp.dot(displacement, displacement) * inv_dt2
        e_sum += t.gravity * m * t.x[index][1]
        total = m * displacement * inv_dt2
        total[1] += t.gravity * m
        if t.points.shape[0] > 0:
            energy, work, contact_grad, slip_grad = _body_contact_terms(
                index, t.x[index], t.current[index], t.points, t.body_displacement, t.normals,
                t.body_radius, t.body_k, t.body_friction, t.epsilon, t.contact_mode, t.barrier_eps)
            e_sum += energy + work
            total += contact_grad + slip_grad
        wp.atomic_add(t.summed_gradient, index, total)
    if index < t.faces.shape[0]:
        i, j, k = t.faces[index, 0], t.faces[index, 1], t.faces[index, 2]
        value, g1, g2 = stretching(t.x[j] - t.x[i], t.x[k] - t.x[i],
            t.dm[index, 0, 0], t.dm[index, 1, 0], t.dm[index, 0, 1], t.dm[index, 1, 1],
            t.area[index], t.mu, t.bulk, t.slope, True, True)
        e_sum += value
        wp.atomic_add(t.summed_gradient, i, -g1 - g2)
        wp.atomic_add(t.summed_gradient, j, g1)
        wp.atomic_add(t.summed_gradient, k, g2)
    if index < t.hinges.shape[0]:
        h0, h1, h2, h3 = t.hinges[index, 0], t.hinges[index, 1], t.hinges[index, 2], t.hinges[index, 3]
        value, gi, gj, gk, gl = bending(t.x[h0], t.x[h1], t.x[h2], t.x[h3], t.bending_weight[index], True, True)
        e_sum += value
        wp.atomic_add(t.summed_gradient, h0, gi)
        wp.atomic_add(t.summed_gradient, h1, gj)
        wp.atomic_add(t.summed_gradient, h2, gk)
        wp.atomic_add(t.summed_gradient, h3, gl)
    if t.cloth_k != 0.0 and index < t.vertices.shape[0] + t.first_edges.shape[0]:
        hit, separation, ids, weights = _resolve_cloth_pair(
            index, t.vertices.shape[0], t.x, t.faces, t.edges,
            t.vertices, t.face_ids, t.first_edges, t.second_edges, t.cloth_radius, t.edge_epsilon)
        if hit:
            active, value, work, contact_force, slip_gradient = _cloth_contact_terms(
                separation, ids, weights, t.x, t.current,
                t.cloth_radius, t.cloth_k, t.cloth_friction, t.epsilon, t.contact_mode, t.barrier_eps)
            if active:
                e_sum += value + work
                force = contact_force + slip_gradient
                for corner in range(4):
                    wp.atomic_add(t.summed_gradient, ids[corner], weights[corner] * force)
            elif not wp.isfinite(value):
                e_sum += value
    if e_sum != 0.0 or not wp.isfinite(e_sum):
        wp.atomic_add(t.values, 0, index % t.values.shape[1], e_sum)


@wp.kernel(grid_stride=True)
def physical_values(t: EnergyTrajectory):
    trajectory_energy(wp.tid(), t, False)


@wp.kernel(grid_stride=True)
def physical_energy(t: EnergyTrajectory):
    trajectory_energy(wp.tid(), t, True)
