import math
from dataclasses import dataclass, replace

import torch
import warp as wp

from .. import profile as _prof
from ..collision import DAT, BodyContactQuery, Detector, SurfaceDetector
from ..config import SolverConfig
from ..energy import Energy, StitchEnergy, TetEnergy, scalar_terms
from ..energy.cloth_hessian import add_contact_hessian6, cloth_block_hessian6
from ..energy.tet_hessian import eval_batched_tet_packed
from ..nn import fused_backend
from ..state import ContactPairs, ContactSnapshot, Control, History, State
from ..warp_utils import KernelLauncher, warp_stream

_INIT_MODES = {"inertial": 0, "adaptive": 1, "gravity": 2}


@wp.kernel(enable_backward=False)
def _predict_step(
    positions: wp.array[wp.vec3],
    velocity: wp.array[wp.vec3],
    previous_velocity: wp.array[wp.vec3],
    vel_scale: float,
    dt: float,
    gravity_step: float,
    mode: int,
    inertial: wp.array[wp.vec3],
    target: wp.array[wp.vec3],
):
    i = wp.tid()
    v = velocity[i]
    inert = positions[i] + vel_scale * v
    inertial[i] = inert
    if mode == 0 or gravity_step == 0.0:
        target[i] = inert
    elif mode == 2:
        target[i] = wp.vec3(inert[0], inert[1] - gravity_step, inert[2])
    else:
        dy = wp.clamp((previous_velocity[i][1] - v[1]) * dt, 0.0, gravity_step)
        target[i] = wp.vec3(inert[0], inert[1] - dy, inert[2])


@dataclass(frozen=True)
class StepResult:
    positions: torch.Tensor
    history: History
    energy: torch.Tensor | None
    terms: dict[str, torch.Tensor] | None = None
    steps: int = 1


class Solver:
    """Time-stepper optimizing the incremental potential with a learned graph optimizer."""

    def __init__(self, model, network, body_faces, *, config=None, prescribe_pins=False,
                 body_query=None, detector=None, graph=None, pin_indices=None):
        self.model = model
        self.network = network
        self.pin_indices = model.pinned.nonzero().flatten() if pin_indices is None else pin_indices
        self.has_pins = self.pin_indices.numel() > 0
        self.prescribe_pins = prescribe_pins
        self.config = config or SolverConfig()
        self._fused_cache = None
        self._tet_hess_cache = None
        self.iteration_graph = None
        self._launcher = KernelLauncher()
        # Lagged Hessian (config.hessian_interval > 1): cached (hess6, inertia_diag) buffers plus the
        # contact inputs they were evaluated with, so a contact refresh always forces a recompute.
        self.hessian_calls = 0
        self.dat_steps = 0
        self.dat_truncations = 0
        self.contact_refreshes = 0
        self._hess_cache: tuple[torch.Tensor, torch.Tensor] | None = None
        self._hess_snapshot = None
        self._hess_body = None
        volumetric = model.tets is not None
        base_energy = Energy(model, self.config)
        self.energy = TetEnergy(base_energy) if volumetric else base_energy
        detector_config = (
            replace(self.config, vt_buffer_size=None, ee_buffer_size=None)
            if self.config.dat else self.config
        )
        if detector is not None:
            detector.model = model
            detector.config = detector_config
            self.detector = detector
        else:
            self.detector = SurfaceDetector(model, detector_config) if volumetric else Detector(model, detector_config)
        if body_query is not None:
            self.body_query = body_query
        else:
            self.body_query = BodyContactQuery(body_faces) if len(body_faces) else None
        self._empty_pairs = ContactPairs(
            *(torch.empty(0, dtype=torch.int32, device=model.rest.device) for _ in range(4))
        )

        rest_h0: torch.Tensor | None = None
        rest_inert0: torch.Tensor | None = None
        if graph is not None:
            self.graph = graph
        else:
            loops = torch.arange(len(model.rest), device=model.rest.device).expand(2, -1)
            graph_edges = model.edges if model.graph_edges is None else model.graph_edges
            edges = torch.cat((graph_edges.T, graph_edges.T.flip(0), loops), dim=1)
            if getattr(network, "coarsen_mode", "fixed") in ("stiffness_amg", "stiffness_clique_amg", "stiffness_twin_amg"):
                with torch.no_grad():
                    rest_h0, rest_inert0 = self._compute_block_hessian(model.rest)
                    vertex_stiffness = (rest_h0[:, 0] + rest_h0[:, 1] + rest_h0[:, 2]).clamp_min(1e-6)
                self.graph = network.build_graph(edges, len(model.rest), vertex_stiffness=vertex_stiffness)
            else:
                self.graph = network.build_graph(edges, len(model.rest))

        if hasattr(self.network, "configure_rest_hessian"):
            with torch.no_grad():
                if rest_h0 is None or rest_inert0 is None:
                    rest_h0, rest_inert0 = self._compute_block_hessian(model.rest)
                self.network.configure_rest_hessian(model.rest, rest_h0, rest_inert0)

        if not network.training:
            self.inference_network()
        if self.config.dat:
            self.dat = DAT(model, query_radius=self.config.query_radius, gamma=self.config.dat_gamma)
            # Cap learned log_scale to DAT's single-step displacement radius to prevent runaway scale feedback.
            if self.config.dat_clamp_log_scale:
                self.max_log_scale = math.log(0.5 * self.dat.gamma * self.dat.query_radius)
            else:
                self.max_log_scale = None
            if hasattr(self.network, "configure_step_cap"):
                cap = (
                    max(0.01, 2.0 * self.dat.gamma * self.dat.query_radius)
                    if bool(getattr(self.network, "use_friction_majorizer", False))
                    else 0.5 * self.dat.gamma * self.dat.query_radius
                )
                self.network.configure_step_cap(cap)
        else:
            self.dat = None
            self.max_log_scale = None

    def clamp_log_scale(self, log_scale: torch.Tensor) -> torch.Tensor:
        return log_scale if self.max_log_scale is None else log_scale.clamp_max(self.max_log_scale)

    @property
    def hessian_interval(self) -> int:
        return int(self.config.hessian_interval)

    def invalidate_hessian(self) -> None:
        """Drop the lagged-Hessian validity marker (buffers stay allocated for reuse)."""
        self._hess_snapshot = None
        self._hess_body = None

    def hessian_due(self, state: State) -> bool:
        """Whether the 3x3 block Hessian must be recomputed for ``state.iteration``."""
        interval = self.hessian_interval
        if interval == 1 or self._hess_cache is None:
            return True
        if state.iteration % interval == 0:
            return True
        # A contact refresh (DAT truncation re-detect, or a new frame) must always get fresh curvature.
        return state.collision_snapshot is not self._hess_snapshot or state.body_contact is not self._hess_body

    @torch.no_grad()
    def detect(self, reference) -> ContactSnapshot:
        reference = reference.detach().contiguous().clone()
        contacts = self.detector.detect(
            reference,
            self.config.query_radius,
            capture=self.config.cuda_graph and not self.network.training,
        )
        return ContactSnapshot(reference, contacts)

    def constrain(self, positions, control):
        if not self.has_pins:
            return positions
        result = positions.clone()
        result[self.pin_indices] = control.pin_targets
        return result

    def reset_diagnostics(self) -> None:
        """Reset per-rollout DAT truncation, contact refresh, and Hessian call counters."""
        self.hessian_calls = 0
        self.dat_steps = 0
        self.dat_truncations = 0
        self.contact_refreshes = 0

    def _truncate(self, state, proposed):
        if self.dat is None:
            return proposed
        current = state.positions if state.candidate is None else state.candidate
        projection = self.dat.project(state.collision_snapshot, proposed, current)
        projected = projection.positions
        self.dat_steps += 1
        if bool(((projected - proposed).abs() > 1e-7).any()):
            self.dat_truncations += 1
        if projection.needs_refresh[0]:
            state.collision_snapshot = self.detect(projected)
            self.contact_refreshes += 1
            self.invalidate_hessian()
            self._armijo_energy_cache = None
        return projected

    def inference_network(self):
        if not bool(getattr(self.network, "supports_solver_cuda_graph", True)):
            return self.network
        version = (
            id(self.network),
            id(self.graph),
            getattr(self.network, "max_log_scale", None),
            tuple(p._version for p in self.network.parameters()),
        )
        if self._fused_cache is not None and self._fused_cache[0] == version:
            return self._fused_cache[1]
        fused_cls = fused_backend(self.network, self.graph)
        if fused_cls is None:
            self._fused_cache = (version, self.network)
            return self.network
        self._fused_cache = (version, fused_cls(self.network, self.graph, len(self.model.rest)))
        self.iteration_graph = None
        return self._fused_cache[1]

    def predict(self, state: State, control: Control, *, inertial_out=None, target_out=None):
        dt = self.model.config.dt
        damping = math.exp(-self.model.config.damping_rate * dt) if self.model.config.damping_rate else 1.0
        mode = _INIT_MODES[self.config.initialization]
        gravity_step = self.model.config.gravity * (dt * dt)
        if inertial_out is None:
            inertial_out = torch.empty_like(state.positions)
        if target_out is None:
            target_out = inertial_out if (mode == 0 or gravity_step == 0.0) else torch.empty_like(state.positions)
        prev_vel = state.velocity if state.previous_velocity is None else state.previous_velocity
        with wp.ScopedStream(warp_stream(state.positions.device), sync_enter=False, sync_exit=False):
            self._launcher.launch(
                _predict_step,
                len(state.positions),
                [
                    (state.positions, wp.vec3),
                    (state.velocity, wp.vec3),
                    (prev_vel, wp.vec3),
                    float(dt * damping),
                    float(dt),
                    float(gravity_step),
                    int(mode),
                    (inertial_out, wp.vec3),
                    (target_out, wp.vec3),
                ],
            )
        if self.has_pins:
            inertial_out[self.pin_indices] = control.pin_targets
            if target_out is not inertial_out:
                target_out[self.pin_indices] = control.pin_targets
        return inertial_out, target_out

    @torch.no_grad()
    def init_dat_candidate(self, state: State, target: torch.Tensor, *,
                           initial_snapshot: ContactSnapshot | None = None) -> None:
        """Project initial candidate with DAT, shared by Solver.prepare and prepare_batch."""
        if initial_snapshot is not None:
            state.collision_snapshot = initial_snapshot
        elif not self.config.reuse_contacts or state.collision_snapshot is None:
            state.collision_snapshot = self.detect(state.positions)
        multi_step = self.config.initialization != "inertial" and self.model.config.gravity != 0.0
        max_steps = 8 if multi_step else 1
        state.candidate = state.positions.detach()
        for _ in range(max_steps):
            projection = self.dat.project(state.collision_snapshot, target, state.candidate)
            state.candidate = projection.positions.detach()
            if not bool(projection.needs_refresh[0]):
                break
            state.collision_snapshot = self.detect(state.candidate)
            self.contact_refreshes += 1

    @torch.no_grad()
    def prepare(self, state: State, control: Control):
        _cm = _prof.nvtx_range("solver.prepare") if _prof.ENABLED else None
        if _cm is not None:
            _cm.__enter__()
        try:
            if control.attachment_targets is not None and isinstance(self.energy, StitchEnergy):
                self.energy.targets = control.attachment_targets
            if self.prescribe_pins and self.has_pins:
                state.positions = self.constrain(state.positions, control)
            if self.body_query is not None:
                state.body_contact = self.body_query.query(state.positions, control.body_next, control.body_current)
            else:
                state.body_contact = None
            if state.previous_velocity is None:
                state.previous_velocity = state.velocity.clone()
            state.inertial, target = self.predict(state, control)
            if self.dat is None:
                if self.model.config.cloth_contact_stiffness == 0.0:
                    state.collision_snapshot = ContactSnapshot(target.detach(), self._empty_pairs)
                else:
                    state.collision_snapshot = self.detect(target)
                state.candidate = target.detach()
            else:
                self.init_dat_candidate(state, target)
            state.iteration = 0
            self.invalidate_hessian()
            self._armijo_energy_cache = None
            if hasattr(self.network, "on_new_frame"):
                self.network.on_new_frame(state.positions)
            if state.history is None:
                state.history = self.network.initial_history(state.positions[None])
        finally:
            if _cm is not None:
                _cm.__exit__(None, None, None)

    @torch.no_grad()
    def compute_block_hessian(
        self,
        candidate: torch.Tensor,
        *,
        body_contact=None,
        cloth_pairs=None,
        pair_counts=None,
        body_stiffness=None,
        cloth_stiffness=None,
        out: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single canonical assembly entrypoint for the 3x3 vertex block-diagonal Hessian (incl. contacts)."""
        return self._compute_block_hessian(
            candidate,
            body_contact=body_contact,
            cloth_pairs=cloth_pairs,
            pair_counts=pair_counts,
            body_stiffness=body_stiffness,
            cloth_stiffness=cloth_stiffness,
            out=out,
        )

    @torch.no_grad()
    def _compute_block_hessian(
        self,
        candidate: torch.Tensor,
        *,
        body_contact=None,
        cloth_pairs=None,
        pair_counts=None,
        body_stiffness=None,
        cloth_stiffness=None,
        current: torch.Tensor | None = None,
        out: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """3x3 vertex block-diagonal Hessian ``(hess6, inertia_diag)``.

        ``out`` optionally supplies static ``(hess6, inertia_diag)`` buffers to write into in-place so a
        captured CUDA Graph / lagged-Hessian reuse never reallocates (both returned tensors are then ``out``).
        """
        m = self.model
        self.hessian_calls += 1
        _p = _prof.ENABLED
        if _p:
            _prof.push("solver.block_hessian")
        try:
            if m.tets is not None:
                if self._tet_hess_cache is None:
                    tm = m.tet_material
                    scale = m.tet_stiffness_scale
                    if scale is None:
                        scale = torch.ones(len(m.tets), dtype=candidate.dtype, device=candidate.device)
                    mu_base, lam_base = tm.lame
                    mu = (float(mu_base) * scale).contiguous()
                    lam = (float(lam_base) * scale).contiguous()
                    nv = len(candidate)
                    nt = len(m.tets)
                    dt_v = candidate.new_full((nv,), float(m.config.dt))
                    grav_v = candidate.new_full((nv,), float(m.config.gravity))
                    has_g_v = torch.zeros(nv, dtype=torch.int32, device=candidate.device)
                    gy_v = candidate.new_zeros((nv,))
                    v_lens = torch.tensor([nv], dtype=torch.int64, device=candidate.device)
                    t_lens = torch.tensor([nt], dtype=torch.int64, device=candidate.device)
                    tets_i32 = m.tets.to(torch.int32).contiguous()
                    inertia_diag = (m.vertex_mass / (float(m.config.dt) ** 2)).contiguous()
                    self._tet_hess_cache = (dt_v, grav_v, has_g_v, gy_v, tets_i32, mu, lam, v_lens, t_lens, inertia_diag)
                dt_v, grav_v, has_g_v, gy_v, tets_i32, mu, lam, v_lens, t_lens, inertia_diag = self._tet_hess_cache
                _, _, hess6 = eval_batched_tet_packed(
                    candidate, candidate, candidate, m.vertex_mass, dt_v, grav_v, has_g_v, gy_v,
                    tets_i32, m.tet_dm_inverse, m.tet_volume, mu, lam, v_lens, t_lens,
                    need_energy=False, need_grad=False, need_hess=True,
                    hess6_out=None if out is None else out[0],
                )
                fric_maj = bool(getattr(self.network, "use_friction_majorizer", False))
                add_contact_hessian6(
                    m, candidate, hess6,
                    body_contact=body_contact,
                    cloth_pairs=cloth_pairs,
                    pair_counts=pair_counts,
                    body_stiffness=body_stiffness,
                    cloth_stiffness=cloth_stiffness,
                    edge_epsilon=self.config.edge_eps,
                    current=current,
                    friction_majorizer=fric_maj,
                )
                if isinstance(self.energy, StitchEnergy):
                    self.energy.add_block_hessian6(hess6)
                return hess6, inertia_diag
            fric_maj = bool(getattr(self.network, "use_friction_majorizer", False))
            hess6, inertia_diag = cloth_block_hessian6(
                m, candidate,
                body_contact=body_contact,
                cloth_pairs=cloth_pairs,
                pair_counts=pair_counts,
                body_stiffness=body_stiffness,
                cloth_stiffness=cloth_stiffness,
                edge_epsilon=self.config.edge_eps,
                current=current,
                friction_majorizer=fric_maj,
                out=out,
            )
            if isinstance(self.energy, StitchEnergy):
                self.energy.add_block_hessian6(hess6)
            return hess6, inertia_diag
        finally:
            if _p:
                _prof.pop()

    def network_inputs(self, state: State, candidate, *, body_stiffness=None, cloth_stiffness=None):
        gradient = self.energy.gradient(
            candidate,
            state.inertial,
            state.positions,
            state.body_contact,
            cloth_pairs=state.collision_snapshot.contacts,
            cloth_stiffness=cloth_stiffness,
            body_stiffness=body_stiffness,
        )
        out = {
            "gradient": gradient[None],
            "history": state.history,
            "pinned": self.model.pinned,
            "graph": self.graph,
        }
        if getattr(self.network, "rodrigues_coarse", False) or getattr(self.network, "geom_features", False) or int(getattr(self.network, "krylov_dim", 0)) > 0:
            out["positions"] = candidate
        if getattr(self.network, "hessian_features", "none") != "none":
            lagged = self.hessian_interval > 1
            if not lagged:
                hess6, inertia_diag = self._compute_block_hessian(
                    candidate,
                    body_contact=state.body_contact,
                    cloth_pairs=state.collision_snapshot.contacts,
                    body_stiffness=body_stiffness,
                    cloth_stiffness=cloth_stiffness,
                    current=state.positions,
                )
            elif self.hessian_due(state):
                hess6, inertia_diag = self._compute_block_hessian(
                    candidate,
                    body_contact=state.body_contact,
                    cloth_pairs=state.collision_snapshot.contacts,
                    body_stiffness=body_stiffness,
                    cloth_stiffness=cloth_stiffness,
                    current=state.positions,
                    out=self._hess_cache,
                )
                self._hess_cache = (hess6, inertia_diag)
                self._hess_snapshot = state.collision_snapshot
                self._hess_body = state.body_contact
            else:
                hess6, inertia_diag = self._hess_cache
            out["hessian6"] = hess6
            out["inertia_diag"] = inertia_diag
        return out

    def evaluate_update(self, state, control, update, history, *, body_stiffness=None,
                        cloth_stiffness=None, compute_energy=True) -> StepResult:
        current = state.candidate.detach()
        proposal = self._truncate(state, self.constrain(current + update[0], control))
        energy = None
        terms = {}
        if compute_energy:
            energy, terms = self.energy.evaluate(
                proposal,
                state.inertial,
                state.positions,
                state.body_contact,
                cloth_pairs=state.collision_snapshot.contacts,
                cloth_stiffness=cloth_stiffness,
                body_stiffness=body_stiffness,
            )
        next_history = History(
            history.last_gradient.clone(),
            (proposal - current)[None],
            self.clamp_log_scale(history.log_scale).clone(),
            None if history.latent is None else history.latent.clone(),
            positions=current[None].detach().clone(),
            ext_force_seen=None if history.ext_force_seen is None else history.ext_force_seen.clone(),
            krylov_s=None if history.krylov_s is None else history.krylov_s.clone(),
            krylov_y=None if history.krylov_y is None else history.krylov_y.clone(),
            krylov_valid=None if history.krylov_valid is None else history.krylov_valid.clone(),
            krylov_ptr=None if history.krylov_ptr is None else history.krylov_ptr.clone(),
        )
        return StepResult(proposal, next_history, energy, terms)

    def network_update(self, inputs):
        network = self.network if self.network.training else self.inference_network()
        return network(**inputs)

    def iterate(self, state: State, control: Control, *, body_stiffness=None,
                cloth_stiffness=None, compute_energy=True) -> StepResult:
        _cm = _prof.nvtx_range("solver.iterate") if _prof.ENABLED else None
        if _cm is not None:
            _cm.__enter__()
        try:
            inputs = self.network_inputs(
                state,
                state.candidate.detach(),
                body_stiffness=body_stiffness,
                cloth_stiffness=cloth_stiffness,
            )
            update, history = self.network_update(inputs)
            if bool(getattr(self.network, "use_armijo_safeguard", False)) and not self.network.training:
                current = state.candidate.detach()
                cached_e = getattr(self, "_armijo_energy_cache", None)
                if cached_e is not None:
                    e_before_t, e_before = cached_e
                else:
                    e_before_t, _ = self.energy.evaluate(
                        current,
                        state.inertial,
                        state.positions,
                        state.body_contact,
                        cloth_pairs=state.collision_snapshot.contacts,
                        cloth_stiffness=cloth_stiffness,
                        body_stiffness=body_stiffness,
                    )
                    e_before = float(e_before_t.item())
                tol_e = 1e-10 * max(abs(e_before), 1.0)
                dx_raw = update[0]
                refreshes_before = self.contact_refreshes
                cand1 = self._truncate(state, self.constrain(current + dx_raw, control))
                if self.contact_refreshes != refreshes_before:
                    # Contact snapshot changed during DAT refresh: re-evaluate e_before under new contacts
                    e_before_t, _ = self.energy.evaluate(
                        current,
                        state.inertial,
                        state.positions,
                        state.body_contact,
                        cloth_pairs=state.collision_snapshot.contacts,
                        cloth_stiffness=cloth_stiffness,
                        body_stiffness=body_stiffness,
                    )
                    e_before = float(e_before_t.item())
                    tol_e = 1e-10 * max(abs(e_before), 1.0)
                p_safe = cand1 - current
                g0_flat = inputs["gradient"][0]
                e1_t, terms1 = self.energy.evaluate(
                    cand1,
                    state.inertial,
                    state.positions,
                    state.body_contact,
                    cloth_pairs=state.collision_snapshot.contacts,
                    cloth_stiffness=cloth_stiffness,
                    body_stiffness=body_stiffness,
                )
                e1 = float(e1_t.item())
                best_res: StepResult | None = None
                if math.isfinite(e1) and e1 <= e_before + tol_e:
                    self._armijo_energy_cache = (e1_t, e1)
                    next_history = History(
                        history.last_gradient.clone(),
                        p_safe[None],
                        self.clamp_log_scale(history.log_scale).clone(),
                        None if history.latent is None else history.latent.clone(),
                        positions=current[None].detach().clone(),
                    )
                    best_res = StepResult(cand1, next_history, e1_t, terms1 if compute_energy else {})
                else:
                    # 1D quadratic-interpolated step trial (matching UnifiedSolver.run_line_search_1d)
                    trials: list[float] = []
                    dg = float((p_safe.double() * g0_flat.double()).sum().item())
                    if dg < -1e-15 and math.isfinite(e1):
                        denom = 2.0 * (e1 - e_before - dg)
                        if denom > 1e-15:
                            a_q = -dg / denom
                            if 0.05 < a_q < 0.95:
                                trials.append(a_q)
                    trials.extend((0.5, 0.25, 0.125, 0.0625, 0.03125))
                    for alpha in trials:
                        cand_prop = self.constrain(current + alpha * p_safe, control)
                        e_try_t, terms_try = self.energy.evaluate(
                            cand_prop,
                            state.inertial,
                            state.positions,
                            state.body_contact,
                            cloth_pairs=state.collision_snapshot.contacts,
                            cloth_stiffness=cloth_stiffness,
                            body_stiffness=body_stiffness,
                        )
                        e_try = float(e_try_t.item())
                        if math.isfinite(e_try) and e_try <= e_before + tol_e:
                            self._armijo_energy_cache = (e_try_t, e_try)
                            next_history = History(
                                history.last_gradient.clone(),
                                (cand_prop - current)[None],
                                self.clamp_log_scale(history.log_scale).clone(),
                                None if history.latent is None else history.latent.clone(),
                                positions=current[None].detach().clone(),
                            )
                            best_res = StepResult(cand_prop, next_history, e_try_t, terms_try if compute_energy else {})
                            break
                if best_res is not None:
                    return best_res
                self._armijo_energy_cache = (e_before_t, e_before)
                # Reject uphill step cleanly without corrupting state
                rej_terms = {}
                if compute_energy:
                    _, rej_terms = self.energy.evaluate(
                        current,
                        state.inertial,
                        state.positions,
                        state.body_contact,
                        cloth_pairs=state.collision_snapshot.contacts,
                        cloth_stiffness=cloth_stiffness,
                        body_stiffness=body_stiffness,
                    )
                zero_hist = History(
                    history.last_gradient.clone(),
                    torch.zeros_like(update),
                    self.clamp_log_scale(history.log_scale).clone(),
                    None if history.latent is None else history.latent.clone(),
                    positions=current[None].detach().clone(),
                )
                return StepResult(current, zero_hist, e_before_t, rej_terms)
            return self.evaluate_update(
                state,
                control,
                update,
                history,
                body_stiffness=body_stiffness,
                cloth_stiffness=cloth_stiffness,
                compute_energy=compute_energy,
            )
        finally:
            if _cm is not None:
                _cm.__exit__(None, None, None)

    @torch.no_grad()
    def accept(self, state: State, result: StepResult):
        state.candidate = result.positions.detach()
        state.history = result.history.detach()
        state.iteration += result.steps

    @torch.no_grad()
    def finish(self, state: State, *, velocity: torch.Tensor | None = None):
        if velocity is None:
            velocity = (state.candidate - state.positions) / self.model.config.dt
        state.previous_velocity = state.velocity.detach()
        state.velocity = velocity.detach()
        state.positions = state.candidate.detach()
        state.candidate = None
        state.inertial = None
        if not self.config.reuse_contacts:
            state.collision_snapshot = None
        state.body_contact = None
        state.iteration = 0
        self.invalidate_hessian()
        state.frame += 1

    @torch.no_grad()
    def step(self, state: State, control: Control, *, body_stiffness=None, cloth_stiffness=None,
             compute_energy=True):
        _cm = _prof.nvtx_range("solver.step") if _prof.ENABLED else None
        if _cm is not None:
            _cm.__enter__()
        try:
            use_graph = (
                self.config.cuda_graph
                and not self.network.training
                and bool(getattr(self.network, "supports_solver_cuda_graph", True))
            )
            if use_graph:
                from .graph import ITER_INDEX

                self.inference_network()
                graph = self.iteration_graph
                key = (body_stiffness, cloth_stiffness)
                if graph is not None and graph.is_resident(state, key):
                    overflowed = graph.run_resident_batch([control], do_finish_last=not compute_energy)
                    if not overflowed:
                        return self._finalize_resident(
                            graph, state, 1,
                            body_stiffness=body_stiffness,
                            cloth_stiffness=cloth_stiffness,
                            compute_energy=compute_energy,
                        )
                    # Capacity overflowed inside the resident graph: rebuild and finish on host.
                    state.iteration = graph.last_status[ITER_INDEX]
                    state.positions = graph.state.positions.clone()
                    state.velocity = graph.state.velocity.clone()
                    state.previous_velocity = graph.state.previous_velocity.clone()
                    graph.store(state, materialize_snapshot=False)
                    if control.attachment_targets is not None and isinstance(self.energy, StitchEnergy):
                        self.energy.targets = control.attachment_targets
                    state.collision_snapshot = self.detect(state.candidate)
                    return self._step_graph(
                        state, control,
                        body_stiffness=body_stiffness,
                        cloth_stiffness=cloth_stiffness,
                        compute_energy=compute_energy,
                    )
                self.prepare(state, control)
                return self._step_graph(
                    state, control,
                    body_stiffness=body_stiffness,
                    cloth_stiffness=cloth_stiffness,
                    compute_energy=compute_energy,
                )

            self.prepare(state, control)
            for iteration in range(self.config.iterations):
                is_last = iteration == self.config.iterations - 1
                result = self.iterate(
                    state, control,
                    body_stiffness=body_stiffness,
                    cloth_stiffness=cloth_stiffness,
                    compute_energy=is_last and compute_energy,
                )
                self.accept(state, result)
            self.finish(state)
            return scalar_terms(result.terms) if compute_energy else {}
        finally:
            if _cm is not None:
                _cm.__exit__(None, None, None)

    def _finalize_resident(self, graph, state, steps, *, body_stiffness, cloth_stiffness, compute_energy):
        terms = {}
        if compute_energy:
            _, raw_terms = graph.energy.evaluate(
                graph.state.candidate,
                graph.state.inertial,
                graph.state.positions,
                graph.body,
                cloth_pairs=graph.active_pairs(),
                body_stiffness=body_stiffness,
                cloth_stiffness=cloth_stiffness,
            )
            terms = scalar_terms(raw_terms)
            dt = self.model.config.dt
            graph.state.previous_velocity.copy_(graph.state.velocity)
            graph.state.velocity.copy_((graph.state.candidate - graph.state.positions) / dt)
            graph.state.positions.copy_(graph.state.candidate)
            graph.store_snapshot(state)
        else:
            # Latest contact snapshot remains resident inside `graph`; clear host snapshot so it cannot go stale.
            state.collision_snapshot = None
        state.positions = graph.state.positions.clone()
        state.velocity = graph.state.velocity.clone()
        state.previous_velocity = graph.state.previous_velocity.clone()
        state.history = graph.state.history.clone()
        state.candidate = None
        state.inertial = None
        state.body_contact = None
        state.iteration = 0
        state.frame += steps
        graph.mark_resident(state)
        return terms

    @torch.no_grad()
    def step_many(self, state: State, controls, *, body_stiffness=None, cloth_stiffness=None,
                  compute_last_energy=False):
        if not controls:
            return {}
        _cm = _prof.nvtx_range("solver.step_many") if _prof.ENABLED else None
        if _cm is not None:
            _cm.__enter__()
        try:
            use_graph = (
                len(controls) > 1
                and self.config.cuda_graph
                and not self.network.training
                and bool(getattr(self.network, "supports_solver_cuda_graph", True))
            )
            if use_graph:
                self.inference_network()
                key = (body_stiffness, cloth_stiffness)
                graph = self.iteration_graph
                if graph is None or not graph.is_resident(state, key):
                    first, *controls = controls
                    self.step(
                        state, first,
                        body_stiffness=body_stiffness,
                        cloth_stiffness=cloth_stiffness,
                        compute_energy=False,
                    )
                    graph = self.iteration_graph
                if graph is not None and graph.is_resident(state, key):
                    overflowed = graph.run_resident_batch(controls, do_finish_last=not compute_last_energy)
                    if not overflowed:
                        return self._finalize_resident(
                            graph, state, len(controls),
                            body_stiffness=body_stiffness,
                            cloth_stiffness=cloth_stiffness,
                            compute_energy=compute_last_energy,
                        )
                    # Overflowed: drop resident state and clear any outdated host snapshot before replaying.
                    graph.resident = None
                    graph.snapshot_source = None
                    state.collision_snapshot = None

            terms = {}
            for index, control in enumerate(controls, 1):
                terms = self.step(
                    state, control,
                    body_stiffness=body_stiffness,
                    cloth_stiffness=cloth_stiffness,
                    compute_energy=compute_last_energy and index == len(controls),
                )
            return terms
        finally:
            if _cm is not None:
                _cm.__exit__(None, None, None)

    def _step_graph(self, state, control, *, body_stiffness, cloth_stiffness, compute_energy):
        from .graph import IterationGraph

        key = (body_stiffness, cloth_stiffness)
        graph = self.iteration_graph
        loaded = False
        while state.iteration < self.config.iterations:
            if graph is None or graph.key != key or not graph.fits(state.collision_snapshot):
                if loaded:
                    graph.store(state)
                graph = IterationGraph(
                    self, state, control,
                    body_stiffness=body_stiffness,
                    cloth_stiffness=cloth_stiffness,
                )
                self.iteration_graph = graph
                loaded = False
            if not loaded:
                graph.load(state, control)
                loaded = True
            else:
                graph.load_snapshot(state.collision_snapshot)
            state.iteration, refresh = graph.run()
            state.candidate = graph.state.candidate
            if refresh:
                state.collision_snapshot = self.detect(state.candidate)

        materialize = compute_energy or not graph.prepare_in_graph
        graph.store(state, materialize_snapshot=materialize)
        can_reside = graph.prepare_in_graph and graph.fits(state.collision_snapshot)
        terms = {}
        if compute_energy:
            _, terms = self.energy.evaluate(
                state.candidate,
                state.inertial,
                state.positions,
                state.body_contact,
                cloth_pairs=state.collision_snapshot.contacts,
                body_stiffness=body_stiffness,
                cloth_stiffness=cloth_stiffness,
            )
        self.finish(state)
        if can_reside:
            if not materialize:
                state.collision_snapshot = None
            graph.state.positions.copy_(state.positions)
            graph.state.velocity.copy_(state.velocity)
            graph.state.previous_velocity.copy_(state.previous_velocity)
            graph.mark_resident(state)
        return scalar_terms(terms) if compute_energy else {}
