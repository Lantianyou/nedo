import torch
import warp as wp
from torch.autograd.function import once_differentiable

from ..config import SolverConfig
from ..warp_utils import KernelLauncher, from_torch, warp_stream
from .cloth_hessian import record_friction_reference
from .contact import CONTACT_MODEL_IDS
from .kernels import (
    EnergyTrajectory,
    build_primitive_spheres,
    cloth_ee_gradient,
    cloth_vt_gradient,
    elasticity_gradient,
    physical_energy,
    physical_values,
    vertex_gradient,
    weighted_gradients,
)

TERM_NAMES = (
    "inertia",
    "stretching",
    "bending",
    "gravity",
    "body_contact",
    "body_friction",
    "cloth_contact",
    "cloth_friction",
)


def scalar_terms(terms):
    return dict(zip(terms, torch.stack(tuple(terms.values())).tolist()))


def _stretching_coefficients(material):
    # Derivative d(density)/d(det) evaluated at det = 1e-20 (J = 1e-10) for C^1 extension.
    bulk = material.tri_ka + material.tri_ke
    slope = (bulk * (1e-10 - 1) - material.tri_ke) / 2e-10
    return bulk, slope


def set_trajectory_state(trajectory, candidate, inertial, current, values, gradients, summed_gradient=None):
    trajectory.x = from_torch(candidate, dtype=wp.vec3)
    trajectory.inertial = from_torch(inertial, dtype=wp.vec3)
    trajectory.current = from_torch(current, dtype=wp.vec3)
    trajectory.values = from_torch(values)
    trajectory.gradients = from_torch(gradients, dtype=wp.vec3)
    if summed_gradient is not None:
        trajectory.summed_gradient = from_torch(summed_gradient, dtype=wp.vec3)


class EnergyTerms(torch.autograd.Function):
    @staticmethod
    def forward(ctx, candidate, values, gradients, node_ids):
        ctx.save_for_backward(gradients, node_ids)
        return values

    @staticmethod
    @once_differentiable
    def backward(ctx, weights):
        gradients, node_ids = ctx.saved_tensors
        result = gradients.new_empty(gradients.shape[1:])
        if node_ids is None:
            node_ids = result.new_empty(0, dtype=torch.int64)
        weights = weights.reshape(-1, gradients.shape[0])
        with wp.ScopedStream(warp_stream(result.device), sync_enter=False, sync_exit=False):
            wp.launch(
                weighted_gradients,
                len(result),
                inputs=[
                    from_torch(gradients, dtype=wp.vec3),
                    from_torch(weights),
                    from_torch(node_ids),
                    from_torch(result, dtype=wp.vec3),
                ],
            )
        return result, None, None, None


class Energy:
    """Physical incremental potential and analytical gradients."""

    def __init__(self, model, solver_config: SolverConfig | None = None):
        wp.init()
        self.model = model
        self.solver_config = solver_config or SolverConfig()
        self.launcher = KernelLauncher()
        sm_count = wp.get_device(str(model.rest.device)).sm_count
        self.bins = max(len(model.rest), len(model.faces), len(model.bending_indices))
        self.contact_launch_size = sm_count * 16 * 256
        self.has_cloth_elasticity = model.tets is None

        self._empty_grad_table = model.rest.new_empty((0, 0, 3))
        self._empty_grad_1d = from_torch(model.rest.new_empty((0, 3)), dtype=wp.vec3)
        self._empty_planes = from_torch(self._empty_grad_table, dtype=wp.vec3)
        self._empty_indices = from_torch(model.faces.new_empty(0, dtype=torch.int32))
        self._empty_counts = from_torch(model.faces.new_empty(0, dtype=torch.int32))
        self._empty_spheres = from_torch(model.rest.new_empty((0, 4)), dtype=wp.vec4)
        self._face_spheres = model.rest.new_empty((len(model.faces), 4))
        self._edge_spheres = model.rest.new_empty((len(model.edges), 4))
        self._face_spheres_wp = from_torch(self._face_spheres, dtype=wp.vec4)
        self._edge_spheres_wp = from_torch(self._edge_spheres, dtype=wp.vec4)

        # Keep backing int32 tensors alive for static Warp array views.
        self._static_tensors = (
            model.vertex_mass,
            model.faces.int().contiguous(),
            model.dm_inverse,
            model.face_area,
            model.bending_indices.int().contiguous(),
            model.bending_weight,
            model.edges.int().contiguous(),
        )
        self.static = [from_torch(tensor) for tensor in self._static_tensors]

    def _body_arrays(self, contact):
        if contact is None:
            return [self._empty_planes, self._empty_planes, self._empty_planes]
        return [
            from_torch(contact.collision_points, dtype=wp.vec3),
            from_torch(contact.collision_displacement, dtype=wp.vec3),
            from_torch(contact.collision_normals, dtype=wp.vec3),
        ]

    def _pair_arrays(self, pairs):
        if pairs is None:
            return [self._empty_indices] * 4
        return [
            from_torch(pairs.vertex_ids),
            from_torch(pairs.face_ids),
            from_torch(pairs.edge_a),
            from_torch(pairs.edge_b),
        ]

    def build_trajectory(self, contact, pairs, body_stiffness, cloth_stiffness) -> EnergyTrajectory:
        config = self.model.config
        material = self.model.material
        traj = EnergyTrajectory()
        traj.mass, traj.faces, traj.dm, traj.area, traj.hinges, traj.bending_weight, traj.edges = self.static
        traj.points, traj.body_displacement, traj.normals = self._body_arrays(contact)
        traj.vertices, traj.face_ids, traj.first_edges, traj.second_edges = self._pair_arrays(pairs)
        traj.summed_gradient = self._empty_grad_1d
        traj.dt = config.dt
        traj.epsilon = config.friction_eps * config.dt
        traj.contact_mode = CONTACT_MODEL_IDS[config.contact_model]
        traj.barrier_eps = config.barrier_eps
        traj.gravity = config.gravity
        traj.mu = material.tri_ke
        traj.bulk, traj.slope = _stretching_coefficients(material)
        traj.body_radius = config.body_contact_radius
        traj.cloth_radius = config.cloth_contact_radius
        traj.body_k = config.body_contact_stiffness if body_stiffness is None else body_stiffness
        traj.cloth_k = config.cloth_contact_stiffness if cloth_stiffness is None else cloth_stiffness
        traj.body_friction = material.friction
        traj.cloth_friction = material.friction if material.cloth_friction is None else material.cloth_friction
        traj.edge_epsilon = self.solver_config.edge_eps
        pair_count = len(traj.vertices) + len(traj.first_edges) if traj.cloth_k else 0
        traj.count = max(self.bins, pair_count)
        return traj

    @torch.no_grad()
    def _evaluate(self, candidate, inertial, current, body_contact=None,
                  *, cloth_pairs, cloth_stiffness=None, body_stiffness=None,
                  compute_gradients=True):
        record_friction_reference(self.model, candidate, current)
        traj = self.build_trajectory(body_contact, cloth_pairs, body_stiffness, cloth_stiffness)
        values = candidate.new_zeros((8, self.bins))
        if compute_gradients:
            gradients = candidate.new_zeros((8, len(candidate), 3))
        else:
            gradients = self._empty_grad_table
        set_trajectory_state(traj, candidate, inertial, current, values, gradients)
        kernel = physical_energy if compute_gradients else physical_values
        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            self.launcher.launch(kernel, traj.count, [traj], device=str(candidate.device))
        return values.sum(1), gradients

    def evaluate(self, candidate, *args, **kwargs):
        differentiate = torch.is_grad_enabled() and candidate.requires_grad
        values, gradients = self._evaluate(candidate, *args, compute_gradients=differentiate, **kwargs)
        if differentiate:
            values = EnergyTerms.apply(candidate, values, gradients, None)
        return values.sum(), dict(zip(TERM_NAMES, values.unbind()))

    @torch.no_grad()
    def gradient(self, candidate, inertial, current, body_contact=None,
                 *, cloth_pairs, cloth_stiffness=None, body_stiffness=None,
                 pair_counts=None):
        record_friction_reference(self.model, candidate, current)
        model = self.model
        config = model.config
        material = model.material
        body_k = config.body_contact_stiffness if body_stiffness is None else body_stiffness
        cloth_k = config.cloth_contact_stiffness if cloth_stiffness is None else cloth_stiffness
        if material.cloth_friction is None:
            cloth_friction = material.friction
        else:
            cloth_friction = material.cloth_friction

        gradient = torch.empty_like(candidate)
        mass, faces, dm, area, hinges, bending_weight, edges = self.static
        x = (candidate, wp.vec3)
        inertia = (inertial, wp.vec3)
        previous = (current, wp.vec3)
        grad_arg = (gradient, wp.vec3)
        if body_contact is None:
            body = [self._empty_planes, self._empty_planes, self._empty_planes]
        else:
            body = [
                (body_contact.collision_points, wp.vec3),
                (body_contact.collision_displacement, wp.vec3),
                (body_contact.collision_normals, wp.vec3),
            ]
        epsilon = config.friction_eps * config.dt
        contact_mode = CONTACT_MODEL_IDS[config.contact_model]
        barrier_eps = config.barrier_eps
        bulk, slope = _stretching_coefficients(material)

        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            self.launcher.launch(
                vertex_gradient,
                len(candidate),
                inputs=[
                    x, inertia, previous, mass, config.dt, config.gravity,
                    *body, config.body_contact_radius, body_k, material.friction, epsilon,
                    contact_mode, barrier_eps, grad_arg,
                ],
            )
            elastic_count = max(len(model.faces), len(model.bending_indices)) if self.has_cloth_elasticity else 0
            if elastic_count:
                self.launcher.launch(
                    elasticity_gradient,
                    elastic_count,
                    inputs=[x, faces, dm, area, hinges, bending_weight, material.tri_ke, bulk, slope, grad_arg],
                )
            if cloth_pairs is not None and cloth_k != 0.0:
                counts = self._empty_counts if pair_counts is None else pair_counts
                vt_cap = len(cloth_pairs.vertex_ids)
                ee_cap = len(cloth_pairs.edge_a)
                if vt_cap or ee_cap:
                    fs_wp = self._face_spheres_wp if vt_cap else self._empty_spheres
                    es_wp = self._edge_spheres_wp if ee_cap else self._empty_spheres
                    prim_dim = max(len(model.faces) if vt_cap else 0, len(model.edges) if ee_cap else 0)
                    self.launcher.launch(
                        build_primitive_spheres, prim_dim, inputs=[x, faces, edges, fs_wp, es_wp],
                    )
                if vt_cap:
                    stride = min(vt_cap, self.contact_launch_size)
                    self.launcher.launch(
                        cloth_vt_gradient,
                        stride,
                        inputs=[
                            x, previous, faces, fs_wp,
                            cloth_pairs.vertex_ids, cloth_pairs.face_ids,
                            config.cloth_contact_radius, cloth_k, cloth_friction, epsilon,
                            contact_mode, barrier_eps, counts, stride, grad_arg,
                        ],
                    )
                if ee_cap:
                    stride = min(ee_cap, self.contact_launch_size)
                    self.launcher.launch(
                        cloth_ee_gradient,
                        stride,
                        inputs=[
                            x, previous, edges, es_wp,
                            cloth_pairs.edge_a, cloth_pairs.edge_b,
                            config.cloth_contact_radius, cloth_k, cloth_friction, epsilon,
                            self.solver_config.edge_eps, contact_mode, barrier_eps, counts, stride, grad_arg,
                        ],
                    )
        return gradient
