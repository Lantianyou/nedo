import torch
import warp as wp

from ..collision.body import triangle_closest_point
from ..warp_utils import warp_stream

wp.set_module_options({"enable_backward": False})


CONTACT_MODEL_IDS = {"cubic": 0, "ipc": 1, "ipc_cloth": 2}


@wp.func
def contact_potential(distance: float, radius: float, stiffness: float):
    if distance >= radius or radius <= 0.0 or stiffness <= 0.0:
        return float(0.0), float(0.0)
    penetration = radius - distance
    load = stiffness * (penetration / radius) * penetration
    return load * penetration / 3.0, load


@wp.func
def ipc_contact_potential(distance: float, radius: float, stiffness: float, barrier_eps: float):
    """C^2 IPC log-barrier scaled to match cubic contact_potential at onset, with C^2 continuation below barrier_eps * radius."""
    if distance >= radius or stiffness <= 0.0:
        return float(0.0), float(0.0)
    d_min = barrier_eps * radius
    coeff = stiffness / 3.0
    if distance >= d_min:
        pen = radius - distance
        neg_log = -wp.log(distance / radius)
        value = coeff * pen * pen * neg_log
        load = coeff * (2.0 * pen * neg_log + (pen * pen) / distance)
        return value, load
    pen_m = radius - d_min
    neg_log_m = -wp.log(barrier_eps)
    v0 = coeff * pen_m * pen_m * neg_log_m
    l0 = coeff * (2.0 * pen_m * neg_log_m + (pen_m * pen_m) / d_min)
    k0 = coeff * (2.0 * neg_log_m + 4.0 * pen_m / d_min + (pen_m * pen_m) / (d_min * d_min))
    delta = d_min - distance
    return v0 + l0 * delta + 0.5 * k0 * delta * delta, l0 + k0 * delta


@wp.func
def contact_potential_mode(distance: float, radius: float, stiffness: float, mode: int, barrier_eps: float):
    if mode == 1:
        return ipc_contact_potential(distance, radius, stiffness, barrier_eps)
    return contact_potential(distance, radius, stiffness)


@wp.func
def cloth_contact_potential_mode(distance: float, radius: float, stiffness: float, mode: int, barrier_eps: float):
    if mode == 1 or mode == 2:
        return ipc_contact_potential(distance, radius, stiffness, barrier_eps)
    return contact_potential(distance, radius, stiffness)


@wp.func
def friction_work(relative: wp.vec3, normal: wp.vec3, load: float, epsilon: float):
    tangent = relative - wp.dot(relative, normal) * normal
    distance = wp.length(tangent)
    ratio = wp.min(distance / epsilon, 1.0)
    value = load * (distance - epsilon / 3.0)
    derivative = load
    if distance < epsilon:
        value = load * distance * ratio * (1.0 - ratio / 3.0)
        derivative = load * ratio * (2.0 - ratio)
    gradient = wp.vec3(0.0)
    if distance > 0.0:
        gradient = derivative * (tangent / distance)
        gradient -= wp.dot(gradient, normal) * normal
    return value, gradient


@wp.func
def _cross_contact_pair(
    pair: int,
    current: wp.array[wp.vec3],
    previous: wp.array[wp.vec3],
    faces: wp.array2d[wp.int32],
    edges: wp.array2d[wp.int32],
    vertices: wp.array[wp.int32],
    face_ids: wp.array[wp.int32],
    first_edges: wp.array[wp.int32],
    second_edges: wp.array[wp.int32],
    radius: float,
    stiffness: float,
    friction: float,
    smoothing: float,
    edge_epsilon: float,
    contact_mode: int,
    barrier_eps: float,
):
    zero3 = wp.vec3(0.0)
    ids = wp.vec4i(0)
    weights = wp.vec4(0.0)
    separation = zero3
    if pair < vertices.shape[0]:
        face = int(face_ids[pair])
        ids = wp.vec4i(int(vertices[pair]), faces[face, 0], faces[face, 1], faces[face, 2])
        p = current[ids[0]]
        a = current[ids[1]]
        b = current[ids[2]]
        c = current[ids[3]]
        lo = wp.min(a, wp.min(b, c))
        hi = wp.max(a, wp.max(b, c))
        gap_v = wp.max(wp.max(lo - p, p - hi), zero3)
        if wp.dot(gap_v, gap_v) >= radius * radius:
            return False, ids, weights, float(0.0), zero3
        closest, bary = triangle_closest_point(a, b, c, p)
        separation = p - closest
        weights = wp.vec4(1.0, -bary[0], -bary[1], -bary[2])
    else:
        row = pair - vertices.shape[0]
        first = int(first_edges[row])
        second = int(second_edges[row])
        ids = wp.vec4i(edges[first, 0], edges[first, 1], edges[second, 0], edges[second, 1])
        a = current[ids[0]]
        b = current[ids[1]]
        c = current[ids[2]]
        d = current[ids[3]]
        lo0 = wp.min(a, b)
        hi0 = wp.max(a, b)
        lo1 = wp.min(c, d)
        hi1 = wp.max(c, d)
        gap_v = wp.max(wp.max(lo0 - hi1, lo1 - hi0), zero3)
        if wp.dot(gap_v, gap_v) >= radius * radius:
            return False, ids, weights, float(0.0), zero3
        parameters = wp.closest_point_edge_edge(a, b, c, d, edge_epsilon)
        s = parameters[0]
        t = parameters[1]
        weights = wp.vec4(1.0 - s, s, t - 1.0, -t)
        separation = (a + s * (b - a)) - (c + t * (d - c))

    distance = wp.length(separation)
    if not wp.isfinite(distance) or distance >= radius:
        return False, ids, weights, float(0.0), zero3
    value, load = cloth_contact_potential_mode(distance, radius, stiffness, contact_mode, barrier_eps)
    normal = zero3
    if distance > 1.0e-9:
        normal = separation / distance
    slip = zero3
    for corner in range(4):
        slip += weights[corner] * (current[ids[corner]] - previous[ids[corner]])
    work, slip_gradient = friction_work(slip, normal, friction * load, smoothing)
    return True, ids, weights, value + work, slip_gradient - load * normal


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _cross_contact_gradient(
    current: wp.array[wp.vec3],
    previous: wp.array[wp.vec3],
    faces: wp.array2d[wp.int32],
    edges: wp.array2d[wp.int32],
    vertices: wp.array[wp.int32],
    face_ids: wp.array[wp.int32],
    first_edges: wp.array[wp.int32],
    second_edges: wp.array[wp.int32],
    cloth_vertices: int,
    radius: float,
    stiffness: float,
    friction: float,
    smoothing: float,
    edge_epsilon: float,
    contact_mode: int,
    barrier_eps: float,
    output: wp.array[wp.vec3],
):
    active, ids, weights, _, force = _cross_contact_pair(
        wp.tid(), current, previous, faces, edges, vertices, face_ids,
        first_edges, second_edges, radius, stiffness, friction, smoothing, edge_epsilon,
        contact_mode, barrier_eps)
    if active:
        for corner in range(4):
            if ids[corner] < cloth_vertices:
                wp.atomic_add(output, ids[corner], weights[corner] * force)


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _cross_contact_value(
    current: wp.array[wp.vec3],
    previous: wp.array[wp.vec3],
    faces: wp.array2d[wp.int32],
    edges: wp.array2d[wp.int32],
    vertices: wp.array[wp.int32],
    face_ids: wp.array[wp.int32],
    first_edges: wp.array[wp.int32],
    second_edges: wp.array[wp.int32],
    cloth_vertices: int,
    radius: float,
    stiffness: float,
    friction: float,
    smoothing: float,
    edge_epsilon: float,
    contact_mode: int,
    barrier_eps: float,
    output: wp.array[wp.float32],
):
    pair = wp.tid()
    active, _ids, _weights, total, _force = _cross_contact_pair(
        pair, current, previous, faces, edges, vertices, face_ids,
        first_edges, second_edges, radius, stiffness, friction, smoothing, edge_epsilon,
        contact_mode, barrier_eps)
    if active:
        output[pair] = total


@torch.no_grad()
def cross_contact(joint, cloth, body, stiffness, *, gradient: bool,
                  previous=None, radius=None, friction=0.0, current=None, out=None):
    model = joint.model
    pairs = joint.cross_pairs
    count = len(pairs.vertex_ids) + len(pairs.edge_a)
    if not count:
        if gradient:
            return torch.zeros_like(cloth) if out is None else out
        return cloth.new_zeros(())
    if current is None:
        current = torch.cat((cloth, body))
    if previous is None:
        previous = current
    if radius is None:
        radius = model.config.body_contact_radius
    if gradient:
        output = torch.zeros_like(cloth) if out is None else out
        kernel = _cross_contact_gradient
        output_arg = (output, wp.vec3)
    else:
        output = cloth.new_zeros(count)
        kernel = _cross_contact_value
        output_arg = (output, wp.float32)

    inputs = [
        (current, wp.vec3),
        (previous, wp.vec3),
        joint.faces_wp,
        joint.edges_wp,
        pairs.vertex_ids,
        pairs.face_ids,
        pairs.edge_a,
        pairs.edge_b,
        len(cloth),
        radius,
        stiffness,
        friction,
        model.config.friction_eps * model.config.dt,
        joint.solver_config.edge_eps,
        CONTACT_MODEL_IDS[model.config.contact_model],
        model.config.barrier_eps,
        output_arg,
    ]
    with wp.ScopedStream(warp_stream(cloth.device), sync_enter=False, sync_exit=False):
        joint.pressure_launcher.launch(kernel, count, inputs)
    return output if gradient else output.sum()
