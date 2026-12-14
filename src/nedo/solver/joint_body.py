import math

import torch

from ..collision.joint import BodyDAT
from ..energy import StitchEnergy, cross_contact, scalar_terms
from ..energy.cloth_hessian import add_cross_contact_block_hessian6
from ..state import History


class JointBody:
    """Coupled cloth-and-body stepper using joint DAT to keep fast-moving colliders intersection-free."""

    def __init__(self, solver, body, body_faces, config, targets=None):
        self.solver = solver
        self.config = config
        self.positions = body.clone()
        self.targets = targets
        self.joint = BodyDAT(solver.model, body, body_faces, solver.config, config)
        num_verts = len(solver.model.rest)
        self.body_contact = solver.body_query.allocate_planes(num_verts, body.device)
        num_components = len(solver.body_query.components)
        if num_components == 1:
            prev_face_shape = (num_verts,)
        else:
            prev_face_shape = (num_verts, num_components)
        self.prev_faces = torch.full(prev_face_shape, -1, dtype=torch.int32, device=body.device)
        self.body_max_dist = max(0.01, 4.0 * solver.model.config.body_contact_radius)
        self.metrics = {}
        if hasattr(solver.network, "configure_joint_body_mode"):
            solver.network.configure_joint_body_mode(True)

    def _contact(self, state, frame_body, *, refit=True):
        self.solver.body_query.query_into(
            state.candidate,
            self.positions,
            frame_body,
            self.body_contact,
            max_dist=self.body_max_dist,
            cull_radius=self.body_max_dist,
            prev_faces=self.prev_faces,
            refit=refit,
        )
        state.body_contact = self.body_contact
        if self.targets is not None and (refit or self.solver.energy.targets is None):
            self.solver.energy.targets = self.targets(self.positions)

    def _pressure(self, cloth, previous, *, gradient, current=None, out=None):
        config = self.config
        return cross_contact(
            self.joint,
            cloth,
            self.positions,
            config.pair_contact_stiffness,
            gradient=gradient,
            previous=previous,
            radius=config.pair_contact_radius,
            friction=self.solver.model.material.friction,
            current=current,
            out=out,
        )

    @torch.no_grad()
    def step(self, state, control, *, compute_energy=True):
        solver = self.solver
        frame_body = self.positions.clone()
        target = control.body_next
        detections = self.joint.detections
        if self.config.pair_contact_stiffness:
            previous = torch.cat((state.positions, frame_body))
        else:
            previous = None

        if state.previous_velocity is None:
            state.previous_velocity = state.velocity.clone()
        state.inertial, init_target = solver.predict(state, control)
        state.candidate, self.positions = self.joint.project(state.positions, frame_body, init_target, frame_body)
        if self.config.refresh_interval is None and bool(self.joint.needs_refresh_tensor[0]):
            self.joint.detect(self.joint.pack(state.candidate, self.positions))
        state.collision_snapshot = self.joint.cloth_snapshot
        state.iteration = 0
        if hasattr(solver.network, "on_new_frame"):
            solver.network.on_new_frame(state.positions)
        if state.history is None:
            state.history = solver.network.initial_history(state.positions[None])
        if hasattr(solver.network, "invalidate_amg"):
            solver.network.invalidate_amg()

        network = solver.inference_network()
        fric_maj = bool(getattr(solver.network, "use_friction_majorizer", False))
        stitch_energy = solver.energy if isinstance(solver.energy, StitchEnergy) else None
        use_jb_armijo = bool(
            getattr(
                solver.network,
                "use_joint_body_armijo",
                getattr(solver.network, "use_armijo_safeguard", False),
            )
        )
        jb_step_scale = float(getattr(solver.network, "joint_body_step_scale", 1.0))
        jb_vertex_cap = float(getattr(solver.network, "joint_body_vertex_cap", 0.0))
        body_dirty = True
        for _ in range(solver.config.iterations):
            self._contact(state, frame_body, refit=body_dirty)
            inputs = solver.network_inputs(state, state.candidate)
            candidate = state.candidate
            combined = None
            if self.config.pair_contact_stiffness:
                combined = self.joint.pack(candidate, self.positions)
                self._pressure(candidate, previous, gradient=True, current=combined, out=inputs["gradient"][0])
                if "hessian6" in inputs:
                    hess6 = inputs["hessian6"].clone()
                    add_cross_contact_block_hessian6(
                        solver.model,
                        self.joint,
                        combined,
                        hess6,
                        self.config.pair_contact_stiffness,
                        previous=previous,
                        radius=self.config.pair_contact_radius,
                        friction=solver.model.material.friction,
                        friction_majorizer=fric_maj,
                    )
                    inputs["hessian6"] = hess6
            if (
                "hessian6" in inputs
                and state.collision_snapshot is not None
                and hasattr(solver.network, "refresh_joint_body_contact_pack")
            ):
                solver.network.refresh_joint_body_contact_pack(
                    solver.model,
                    candidate,
                    inputs["hessian6"],
                    state.collision_snapshot.contacts,
                    state.positions,
                    stitch_energy=stitch_energy,
                    edge_epsilon=solver.config.edge_eps,
                    friction_majorizer=fric_maj,
                )
            update, history = network(**inputs)
            if use_jb_armijo and not solver.network.training:
                assert state.collision_snapshot is not None
                e_base_t, _ = solver.energy.evaluate(
                    candidate, state.inertial, state.positions,
                    state.body_contact, cloth_pairs=state.collision_snapshot.contacts,
                )
                e_base = float(e_base_t.item())
                if self.config.pair_contact_stiffness:
                    e_base += float(self._pressure(candidate, previous, gradient=False, current=combined).item())
                tol_e = 1e-10 * max(abs(e_base), 1.0)
                dx_raw = update[0]
                g0_flat = inputs["gradient"][0]
                x_try1 = candidate + dx_raw
                e1_t, _ = solver.energy.evaluate(
                    x_try1, state.inertial, state.positions,
                    state.body_contact, cloth_pairs=state.collision_snapshot.contacts,
                )
                e1 = float(e1_t.item())
                if self.config.pair_contact_stiffness:
                    e1 += float(self._pressure(x_try1, previous, gradient=False).item())
                accepted_prop = candidate
                if math.isfinite(e1) and e1 <= e_base + tol_e:
                    accepted_prop = x_try1
                else:
                    trials: list[float] = []
                    dg = float((dx_raw.double() * g0_flat.double()).sum().item())
                    if dg < -1e-15 and math.isfinite(e1):
                        denom = 2.0 * (e1 - e_base - dg)
                        if denom > 1e-15:
                            a_q = -dg / denom
                            if 0.02 < a_q < 0.95:
                                trials.append(a_q)
                    trials.extend((0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125))
                    for alpha in trials:
                        x_try = candidate + alpha * dx_raw
                        e_try_t, _ = solver.energy.evaluate(
                            x_try, state.inertial, state.positions,
                            state.body_contact, cloth_pairs=state.collision_snapshot.contacts,
                        )
                        e_try = float(e_try_t.item())
                        if self.config.pair_contact_stiffness:
                            e_try += float(self._pressure(x_try, previous, gradient=False).item())
                        if math.isfinite(e_try) and e_try <= e_base + tol_e:
                            accepted_prop = x_try
                            break
                proposed = accepted_prop
            else:
                dx = update[0]
                if jb_step_scale != 1.0:
                    dx = dx * jb_step_scale
                if jb_vertex_cap > 0.0:
                    dn = dx.double().norm(dim=-1, keepdim=True).clamp_min(1e-18)
                    dx = (dx.double() * (jb_vertex_cap / dn).clamp_max(1.0)).to(dtype=dx.dtype)
                proposed = candidate + dx
            state.candidate, self.positions = self.joint.project(
                candidate, self.positions, proposed, target, current=combined,
            )
            if self.config.refresh_interval is None and bool(self.joint.needs_refresh_tensor[0]):
                self.joint.detect(self.joint.pack(state.candidate, self.positions))
                if hasattr(solver.network, "invalidate_amg"):
                    solver.network.invalidate_amg()
            body_dirty = self.joint.last_body_moved
            state.collision_snapshot = self.joint.cloth_snapshot
            state.history = History(
                history.last_gradient,
                (state.candidate - candidate)[None],
                solver.clamp_log_scale(history.log_scale),
                history.latent,
            )
            state.iteration += 1

        self.metrics = {}
        terms = {}
        if compute_energy:
            self._contact(state, frame_body, refit=body_dirty)
            error = (self.positions - target).norm(dim=-1)
            self.metrics = {
                "iterations": state.iteration,
                "body_motion_max_mm": float((target - frame_body).norm(dim=-1).max()) * 1000,
                "body_target_rms_mm": float(error.square().mean().sqrt() * 1000),
                "body_target_p99_mm": float(torch.quantile(error, 0.99) * 1000),
                "body_target_max_mm": float(error.max() * 1000),
                "joint_detections": self.joint.detections - detections,
            }
            assert state.collision_snapshot is not None
            _, terms = solver.energy.evaluate(
                state.candidate, state.inertial, state.positions,
                state.body_contact, cloth_pairs=state.collision_snapshot.contacts,
            )
            if self.config.pair_contact_stiffness:
                terms["pair_contact"] = self._pressure(state.candidate, previous, gradient=False)
        solver.finish(state)
        return scalar_terms(terms) if compute_energy else {}
