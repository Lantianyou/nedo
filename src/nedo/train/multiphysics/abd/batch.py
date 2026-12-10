"""Packed batched ABD + rigid-soft coupled training evaluator and episode pool."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from nedo.energy.tet_hessian import (
    _snh_energy_grad_f64,
    eval_batched_tet_packed,
    tet_deformation_det,
)
from nedo.nn import MeshGraph
from nedo.nn import OptimizerNetwork as LearnedOptimizer
from nedo.nn import build_graph as build_foundation_graph
from nedo.physics.abd import (
    BallJoint,
    DistanceJoint,
    RevoluteJoint,
    abd_graph_edges,
    affine_matrices,
    body_nodes,
    embed_positions,
    node_weights,
)
from nedo.state import History

from .curriculum import (
    REGIMES,
    ABDCurriculumSampler,
    ABDProblem,
    JointSpec,
    build_joints,
    build_system,
    problem_system,
)


class PackedBatch:
    """One packed ABD system (+ one packed tet launch) for a group of episodes.

    Node layout of the unified vector: ``[q_abd (4 * sum B); x_tet (sum V)]``.
    """

    def __init__(self, problems: list[ABDProblem], *, dtype: torch.dtype = torch.float32, device=None):
        self.problems = problems
        self.dtype = dtype
        self.device = device if device is not None else problems[0].q0.device
        self.num_episodes = len(problems)
        self.body_counts = [p.num_bodies for p in problems]
        self.tet_counts = [p.num_tet for p in problems]
        self.tet_episodes = [e for e, p in enumerate(problems) if p.tet is not None]
        self.body_offsets = np.cumsum([0] + self.body_counts).tolist()
        self.tet_offsets = np.cumsum([0] + self.tet_counts).tolist()
        self.n_abd = 4 * sum(self.body_counts)
        self.n_tet = sum(self.tet_counts)
        self.num_nodes = self.n_abd + self.n_tet
        self.node_counts = [p.num_nodes for p in problems]
        self.body_episode = torch.repeat_interleave(
            torch.arange(self.num_episodes, device=self.device, dtype=torch.int64),
            torch.tensor(self.body_counts, dtype=torch.int64, device=self.device),
        )
        # Per-episode node counts (segment lengths of the unified vector) and node -> episode ids.
        # The node vector is episode-contiguous ([4B_e ABD nodes; V_e tet nodes] per episode), while
        # the packed evaluation works on [all ABD nodes; all tet nodes]; these two index maps
        # translate between the two layouts.
        self.v_lens = torch.tensor(self.node_counts, dtype=torch.int64, device=self.device)
        self.node_ids = torch.repeat_interleave(
            torch.arange(self.num_episodes, device=self.device, dtype=torch.int64),
            self.v_lens,
        )
        node_offsets = np.cumsum([0] + self.node_counts).tolist()
        abd_src, tet_src = [], []
        for e, problem in enumerate(problems):
            base = node_offsets[e]
            abd_src.append(torch.arange(base, base + 4 * problem.num_bodies, device=self.device))
            if problem.num_tet:
                tet_src.append(torch.arange(
                    base + 4 * problem.num_bodies, base + problem.num_nodes, device=self.device))
        self.abd_from_node = torch.cat(abd_src) if abd_src else torch.zeros(0, dtype=torch.long, device=self.device)
        self.tet_from_node = torch.cat(tet_src) if tet_src else torch.zeros(0, dtype=torch.long, device=self.device)
        node_from_eval = torch.empty(self.num_nodes, dtype=torch.long, device=self.device)
        node_from_eval[self.abd_from_node] = torch.arange(self.n_abd, device=self.device)
        if self.n_tet:
            node_from_eval[self.tet_from_node] = self.n_abd + torch.arange(self.n_tet, device=self.device)
        self.node_from_eval = node_from_eval

        cat = lambda name: torch.cat([getattr(p, name) for p in problems], dim=0)
        self.lengths_b = cat("lengths")
        self.masses = cat("masses")
        self.extents = cat("extents")
        self.kappa = cat("kappa")
        self.volumes = cat("volumes")
        # Fold each episode's dt into its consistent mass matrix (packed system runs at dt = 1).
        scales = torch.cat([
            torch.full((p.num_bodies,), 1.0 / (p.dt * p.dt), dtype=dtype, device=self.device)
            for p in problems
        ])
        self.mass_matrix = cat("mass_matrix") * scales.reshape(-1, 1, 1)

        specs: list[JointSpec] = []
        spec_episode: list[int] = []
        spec_body_offset: list[int] = []
        spec_vertex_offset: list[int] = []
        for e, problem in enumerate(problems):
            for spec in problem.joints:
                specs.append(spec)
                spec_episode.append(e)
                spec_body_offset.append(self.body_offsets[e])
                spec_vertex_offset.append(self.tet_offsets[e] if problem.tet is not None else 0)
        self.joints, self.joint_rows = build_joints(
            specs, episode_ids=spec_episode, body_offsets=spec_body_offset,
            vertex_offsets=spec_vertex_offset, dtype=dtype, device=self.device)

        contact_ids = []
        contact_local = []
        for e, problem in enumerate(problems):
            if problem.contact_body_ids.numel():
                contact_ids.append(problem.contact_body_ids + self.body_offsets[e])
                contact_local.append(problem.contact_local)
        if contact_ids:
            self.contact_body_ids = torch.cat(contact_ids)
            self.contact_local = torch.cat(contact_local)
        else:
            self.contact_body_ids = torch.zeros(0, dtype=torch.long, device=self.device)
            self.contact_local = self.extents.new_zeros((0, 3))
        ground = [p for p in problems if p.ground_k > 0.0]
        ground_k = max((p.ground_k for p in ground), default=0.0)
        ground_y = ground[0].ground_y if ground else 0.0
        ground_radius = ground[0].ground_radius if ground else 0.0

        self.system = build_system(
            self.lengths_b, self.masses, self.extents, self.kappa, self.volumes, self.mass_matrix,
            dt=1.0, gravity=problems[0].gravity, joints=self.joints,
            contact_body_ids=self.contact_body_ids, contact_local=self.contact_local,
            ground_y=ground_y, ground_k=ground_k, ground_radius=ground_radius,
            dtype=dtype, device=self.device,
        )

        self.pinned = torch.cat([p.pinned() for p in problems]).to(self.device)
        self.pin_mask = self.pinned[:, None]

        # Coupling bookkeeping (ball joints only -> constant vertex block).
        self.coupling: list[tuple] = []
        coupling_h6 = torch.zeros((self.n_tet, 6), dtype=dtype, device=self.device)
        four = torch.arange(4, device=self.device)
        for joint in self.joints:
            if getattr(joint, "mode_b", None) != "vertex":
                continue
            if not isinstance(joint, BallJoint):
                raise NotImplementedError("coupled episodes support BallJoint body->vertex coupling only")
            body_a = joint.body_a
            vertex_b = joint.vertex_b
            w_a = node_weights(joint.local_a.to(dtype), self.lengths_b[body_a])
            node_idx = body_a.reshape(-1, 1) * 4 + four.reshape(1, 4)
            stiffness = joint.stiffness.to(dtype).reshape(-1)
            self.coupling.append((body_a, w_a, node_idx, stiffness, vertex_b))
            for row, k in zip(vertex_b.tolist(), stiffness.tolist()):
                coupling_h6[row, 0] += k
                coupling_h6[row, 1] += k
                coupling_h6[row, 2] += k
        self.coupling_h6 = coupling_h6

        # Packed tet arrays.
        if self.n_tet:
            tets = []
            for e in self.tet_episodes:
                tets.append(problems[e].tet.tets_i32.to(self.device) + self.tet_offsets[e])
            self.tets_packed = torch.cat(tets, dim=0)
            self.dm_inv = torch.cat([problems[e].tet.dm_inv for e in self.tet_episodes], dim=0)
            self.volume = torch.cat([problems[e].tet.volume for e in self.tet_episodes], dim=0)
            self.tet_mu = torch.cat([problems[e].tet.tet_mu for e in self.tet_episodes], dim=0)
            self.tet_lam = torch.cat([problems[e].tet.tet_lam for e in self.tet_episodes], dim=0)
            self.tet_mass = torch.cat([problems[e].tet.vertex_mass for e in self.tet_episodes], dim=0)
            self.tet_v_lens = torch.tensor(
                [self.tet_counts[e] for e in self.tet_episodes], dtype=torch.int64, device=self.device)
            self.t_lens = torch.tensor(
                [len(problems[e].tet.tets) for e in self.tet_episodes], dtype=torch.int64, device=self.device)
            self.dt_v = torch.cat([
                torch.full((self.tet_counts[e],), problems[e].dt, dtype=dtype, device=self.device)
                for e in self.tet_episodes])
            self.grav_v = torch.cat([
                torch.full((self.tet_counts[e],), problems[e].gravity, dtype=dtype, device=self.device)
                for e in self.tet_episodes])
            self.has_g_v = torch.zeros(self.n_tet, dtype=torch.int32, device=self.device)
            self.gy_v = torch.zeros(self.n_tet, dtype=dtype, device=self.device)
            self.tet_episode_index = torch.tensor(self.tet_episodes, dtype=torch.int64, device=self.device)

    # -- evaluation ---------------------------------------------------------------------------
    def _body_energies(self, q: torch.Tensor, inertial: torch.Tensor) -> torch.Tensor:
        """Per-body ortho + inertia + gravity + ground-contact energy (float64 safe in float32)."""
        nodes = body_nodes(q)
        a_mat = affine_matrices(q, self.lengths_b)
        eye = torch.eye(3, dtype=q.dtype, device=q.device)
        s_mat = a_mat.transpose(1, 2) @ a_mat - eye
        e_ortho = 0.5 * self.kappa * self.volumes * s_mat.square().sum(dim=(-2, -1))

        d = nodes - body_nodes(inertial)
        md = torch.einsum("bij,bjc->bic", self.mass_matrix, d)
        e_inert = 0.5 * (d * md).sum(dim=(-2, -1))

        g = torch.zeros(3, dtype=q.dtype, device=q.device)
        g[1] = -self.problems[0].gravity
        e_grav = -(self.masses * (nodes[:, 0] * g).sum(dim=-1))

        e_contact = q.new_zeros(self.lengths_b.numel())
        if self.system.ground_k > 0.0 and self.contact_body_ids.numel():
            x = embed_positions(q, self.contact_body_ids, self.contact_local, self.lengths_b)
            pen = (self.system.ground_radius - (x[:, 1] - self.system.ground_y)).clamp_min(0.0)
            e_sample = self.system.ground_k * pen.pow(3) / 3.0
            e_contact.index_add_(0, self.contact_body_ids, e_sample)
        return e_ortho + e_inert + e_grav + e_contact

    def _joint_energies(self, q: torch.Tensor, x: torch.Tensor | None) -> torch.Tensor:
        """Per-episode joint energy contribution."""
        out = q.new_zeros(self.num_episodes)
        for joint, rows in zip(self.joints, self.joint_rows):
            ball = joint.ball if isinstance(joint, RevoluteJoint) else joint
            xa, xb = ball.anchor_positions(q, self.lengths_b, x_vertices=x)
            res = xa - xb
            k = joint.stiffness.to(q.dtype).reshape(-1)
            if isinstance(joint, DistanceJoint):
                d0 = joint.rest_length.to(q.dtype).reshape(-1)
                energy = 0.5 * k * (res.norm(dim=-1) - d0).square()
            else:
                energy = 0.5 * k * res.square().sum(dim=-1)
                if isinstance(joint, RevoluteJoint):
                    ya, yb = joint.axis_positions(q, self.lengths_b)
                    k_axis = joint.stiffness_axis.to(q.dtype).reshape(-1)
                    energy = energy + 0.5 * k_axis * (ya - yb).square().sum(dim=-1)
            out.index_add_(0, rows, energy)
        return out

    def _tet_eval(self, x, ix, cur, *, need_energy, need_grad, need_hess):
        """Packed tet evaluation: Warp batched launch on CUDA, pure-torch fallback on CPU."""
        if self.device.type == "cuda":
            return eval_batched_tet_packed(
                x, ix, cur, self.tet_mass, self.dt_v, self.grav_v, self.has_g_v, self.gy_v,
                self.tets_packed, self.dm_inv, self.volume, self.tet_mu, self.tet_lam,
                self.tet_v_lens, self.t_lens, ground_radius=0.0, ground_k=0.0,
                need_energy=need_energy, need_grad=need_grad, need_hess=need_hess,
            )
        energies, grads, hess = [], [], []
        for e in self.tet_episodes:
            lo = self.tet_offsets[e]
            hi = lo + self.tet_counts[e]
            tet = self.problems[e].tet
            e_t, g_t, h6_t, _cache = _snh_energy_grad_f64(
                x[lo:hi], ix[lo:hi], cur[lo:hi], tet.tets, tet.dm_inv, tet.volume, tet.tet_mu,
                tet.tet_lam, tet.vertex_mass, tet.dt, tet.gravity, False, 0.0, 0.0, 0.0,
            )
            energies.append(e_t)
            if need_grad:
                grads.append(g_t)
            if need_hess:
                hess.append(h6_t)
        energy = torch.stack(energies) if need_energy else None
        grad = torch.cat(grads) if need_grad else None
        hess6 = torch.cat(hess) if need_hess else None
        return energy, grad, hess6

    def eval(self, u, inertial, current, *, need_energy=True, need_grad=True, need_hess=True,
             spd_eps: float | None = 1e-6):
        """Unified evaluation: per-episode energy, total gradient, block-diagonal Hessian.

        ``u`` / ``inertial`` / ``current`` and the returned gradient / Hessian all use the
        episode-contiguous node layout; the packed [ABD; tet] layout is used internally.
        """
        q, iq = u[self.abd_from_node], inertial[self.abd_from_node]
        x = u[self.tet_from_node] if self.n_tet else None
        terms = self.system.energy_grad_hess(
            q, iq, x_vertices=x, need_hess=need_hess, spd_eps=spd_eps,
        )
        grad = terms.grad if need_grad else None
        hess6 = terms.hess6
        energy = None
        if need_energy:
            energy = q.new_zeros(self.num_episodes)
            energy.index_add_(0, self.body_episode, self._body_energies(q, iq))
            if self.joints:
                energy = energy + self._joint_energies(q, x)
        if self.n_tet:
            ix = inertial[self.tet_from_node]
            e_t, g_t, h6_t = self._tet_eval(
                x, ix, current[self.tet_from_node], need_energy=need_energy,
                need_grad=need_grad, need_hess=need_hess,
            )
            if need_energy:
                energy = energy.index_add(0, self.tet_episode_index, e_t)
            if need_grad:
                grad = torch.cat((grad, g_t if terms.grad_vertices is None else g_t + terms.grad_vertices), dim=0)
            if need_hess:
                hess6 = torch.cat((hess6, h6_t + self.coupling_h6), dim=0)
        if need_grad:
            grad = grad[self.node_from_eval]
        if need_hess and hess6 is not None:
            hess6 = hess6[self.node_from_eval]
        return energy, grad, hess6

    # -- diagnostics --------------------------------------------------------------------------
    def episode_metrics(self, u: torch.Tensor) -> dict[str, torch.Tensor]:
        """Per-episode rigidity / joint-drift / inversion diagnostics."""
        q = u[self.abd_from_node]
        x = u[self.tet_from_node] if self.n_tet else None
        a_mat = affine_matrices(q, self.lengths_b)
        eye = torch.eye(3, dtype=q.dtype, device=q.device)
        s_mat = a_mat.transpose(1, 2) @ a_mat - eye
        ortho = s_mat.reshape(s_mat.shape[0], -1).norm(dim=1)
        det = torch.linalg.det(a_mat)

        body_len = torch.tensor(self.body_counts, dtype=torch.int64, device=q.device)
        ortho_rms = torch.segment_reduce(ortho.square(), "mean", lengths=body_len, unsafe=True).sqrt()
        ortho_max = torch.segment_reduce(ortho, "max", lengths=body_len, unsafe=True)
        det_min = torch.segment_reduce(det, "min", lengths=body_len, unsafe=True)

        drift_sq = q.new_zeros(self.num_episodes)
        drift_cnt = q.new_zeros(self.num_episodes)
        for joint, rows in zip(self.joints, self.joint_rows):
            d = joint.drift(q, self.lengths_b, x_vertices=x).reshape(-1)
            drift_sq.index_add_(0, rows, d.square())
            drift_cnt.index_add_(0, rows, torch.ones_like(d))
        joint_rms_mm = (drift_sq / drift_cnt.clamp_min(1.0)).sqrt() * 1000.0

        j_min = torch.full((self.num_episodes,), float("nan"), dtype=q.dtype, device=q.device)
        if self.n_tet:
            j = tet_deformation_det(x, self.tets_packed.to(torch.int64), self.dm_inv)
            per_tet = torch.segment_reduce(j, "min", lengths=self.t_lens, unsafe=True)
            j_min = j_min.index_copy(0, self.tet_episode_index, per_tet)
        return {
            "ortho_err_rms": ortho_rms,
            "ortho_err_max": ortho_max,
            "det_min": det_min,
            "joint_drift_rms_mm": joint_rms_mm,
            "j_min": j_min,
        }


# ---------------------------------------------------------------------------------------------
# Episode pool
# ---------------------------------------------------------------------------------------------


@dataclass
class ABDEpisode:
    problem: ABDProblem
    inertia_diag: torch.Tensor
    graph: MeshGraph
    positions: torch.Tensor
    velocity: torch.Tensor
    candidate: torch.Tensor
    inertial: torch.Tensor
    history: History
    frame: int
    iteration: int
    budget: int
    horizon: int


class ABDEpisodePool:
    def __init__(
        self,
        sampler: ABDCurriculumSampler,
        network: LearnedOptimizer,
        device: torch.device,
        pool_size: int,
        budgets: tuple[int, ...] = (12, 20, 32),
        horizons: tuple[int, ...] = (1, 2, 4, 8, 16, 32),
        horizon_unlock_steps: int = 1500,
    ):
        self.sampler = sampler
        self.network = network
        self.device = device
        self.pool_size = pool_size
        self.budgets = budgets
        self.horizons = horizons
        self.horizon_unlock_steps = horizon_unlock_steps
        self.resets = 0
        self.resets_by_regime: dict[str, int] = {}
        self.episodes: list[ABDEpisode] = []
        # Stratified regime quota across pool slots so no regime starves.
        probs = {"chain": 0.35, "hetero": 0.25, "drop": 0.15, "coupled": 0.25}
        self.slot_regimes = []
        for idx in range(pool_size):
            acc = 0.0
            chosen = REGIMES[-1]
            for name in REGIMES:
                acc += probs[name]
                if idx < int(pool_size * acc):
                    chosen = name
                    break
            self.slot_regimes.append(chosen)
        for idx in range(pool_size):
            self.episodes.append(self._make_episode(step=0, regime=self.slot_regimes[idx]))

    def _active_horizons(self, step: int) -> list[int]:
        if self.horizon_unlock_steps <= 0:
            return list(self.horizons)
        cnt = min(1 + step // self.horizon_unlock_steps, len(self.horizons))
        return list(self.horizons[:cnt])

    @torch.no_grad()
    def _make_episode(self, step: int, regime: str) -> ABDEpisode:
        problem = self.sampler.sample(regime)
        system = problem_system(problem, dtype=torch.float32, device=self.device)
        pos = problem.initial_state().to(self.device)
        vel = problem.initial_velocity().to(self.device)
        pinned = problem.pinned()
        inert = pos + problem.dt * vel
        if bool(pinned.any()):
            inert[pinned] = pos[pinned]

        # Static vertex stiffness proxy for stiffness_amg coarsening.
        single = PackedBatch([problem], dtype=torch.float32, device=self.device)
        _e, _g, h6 = single.eval(pos, inert, pos, need_energy=False, need_grad=False, need_hess=True)
        v_stiff = (h6[:, 0] + h6[:, 1] + h6[:, 2]) / 3.0

        inertia_diag = torch.cat([
            torch.diagonal(problem.mass_matrix, dim1=-2, dim2=-1).reshape(-1) / (problem.dt ** 2),
            torch.zeros(0, dtype=torch.float32, device=self.device)
            if problem.tet is None else problem.tet.vertex_mass / (problem.dt ** 2),
        ])

        edges = [abd_graph_edges(problem.num_bodies, system.joints, device=self.device)]
        if problem.tet is not None:
            tet_edges = torch.cat(
                [problem.tet.tets[:, [i, j]] for i in range(4) for j in range(i + 1, 4)], dim=0)
            tet_edges = tet_edges.sort(dim=1).values.unique(dim=0) + 4 * problem.num_bodies
            edges.append(tet_edges.transpose(0, 1).contiguous())
            for spec in problem.joints:
                if spec.mode == "vertex":
                    src = spec.body_a.reshape(-1, 1) * 4 + torch.arange(4, device=self.device).reshape(1, 4)
                    dst = 4 * problem.num_bodies + spec.vertex_b.repeat_interleave(4)
                    src = src.reshape(-1)
                    edges.append(torch.stack((torch.minimum(src, dst), torch.maximum(src, dst)), dim=0))
        edges = torch.unique(torch.cat(edges, dim=1), dim=1)
        loops = torch.arange(problem.num_nodes, device=self.device).expand(2, -1)
        adj = torch.cat((edges, edges.flip(0), loops), dim=1)
        graph = build_foundation_graph(
            adj,
            problem.num_nodes,
            multigrid=self.network.multigrid,
            coarse_levels=self.network.coarse_levels,
            coarsen_mode=self.network.coarsen_mode,
            target_coarsen_ratio=self.network.target_coarsen_ratio,
            vertex_stiffness=v_stiff,
            amg_ratio_threshold=self.network.amg_ratio_threshold,
        )

        cand = inert.clone()
        hist = self.network.initial_history(pos[None])
        avail_h = self._active_horizons(step)
        rng = self.sampler.rng
        horizon = avail_h[int(rng.integers(0, len(avail_h)))]
        budget = self.budgets[int(rng.integers(0, len(self.budgets)))]
        return ABDEpisode(
            problem=problem,
            inertia_diag=inertia_diag,
            graph=graph,
            positions=pos,
            velocity=vel,
            candidate=cand,
            inertial=inert,
            history=hist,
            frame=0,
            iteration=0,
            budget=budget,
            horizon=horizon,
        )

    def reset(self, slot: int, step: int):
        reg = self.slot_regimes[slot]
        self.episodes[slot] = self._make_episode(step, reg)
        self.resets += 1
        self.resets_by_regime[reg] = self.resets_by_regime.get(reg, 0) + 1
