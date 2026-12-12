import math
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace

import torch

from ..collision import BodyContactQuery, Detector
from ..data.dataset import GarmentDataset, Sequence
from ..energy import Energy
from ..energy.cloth_hessian import cloth_block_hessian6
from ..model import Material, ModelBuilder
from ..physics.abd.math import solve_sym3x3_blocks
from ..solver.solver import Solver
from ..state import Control, History, State
from .batch import EpisodeCache, cache_episode_trajectory, prepare_batch


def horizons(config, step: int) -> list[int]:
    if config.horizon_unlock_steps == 0:
        return config.horizons
    count = min(1 + step // config.horizon_unlock_steps, len(config.horizons))
    return config.horizons[max(0, count - config.horizon_max_active):count]


def control_at(sequence: Sequence, frame: int, device) -> Control:
    pins = sequence.pins_at(frame + 1)
    return Control(sequence.body_at(frame).to(device), sequence.body_at(frame + 1).to(device),
                   None if pins is None else pins.to(device))


def cpu_fields(instance, *, omit=()):
    result = {}
    for item in fields(instance):
        if item.name in omit:
            continue
        value = getattr(instance, item.name)
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu()
        elif is_dataclass(value):
            value = cpu_fields(value)
        result[item.name] = value
    return result


@dataclass
class Episode:
    sequence: Sequence
    solver: Solver
    state: State
    control: Control
    cloth_contact: bool
    _cache: EpisodeCache = field(default_factory=EpisodeCache, repr=False)

    def checkpoint(self):
        record = {
            "sequence": cpu_fields(self.sequence),
            "state": cpu_fields(self.state, omit=("body_contact", "collision_snapshot")),
            "material": asdict(self.solver.model.material),
            "cloth_contact": self.cloth_contact,
            "iterations": self.solver.config.iterations,
        }
        if self.state.collision_snapshot is not None:
            record["collision_reference"] = self.state.collision_snapshot.reference.detach().cpu()
        return record


class EpisodePool:
    def __init__(self, config, network, device, generator, *, saved=None, step=0):
        self.config = config
        self.network = network
        self.device = device
        self.generator = generator
        self.dataset = GarmentDataset(config.data, device=device)
        self.episodes = []
        self.resets = 0
        self._builder_cache = {}
        self._graph_cache = {}
        self._pin_cache = {}
        self._detector_pool = {}
        self._clean_bq = None
        self._clean_detectors = {}
        self._pending = []
        self._last_step = int(step)
        if saved is None:
            for _ in range(config.train.pool_size):
                self.episodes.append(self.new_episode(step))
        else:
            self.resets = saved["resets"]
            self.dataset.queue = list(saved["motion_queue"])
            for record in saved["episodes"]:
                sequence = Sequence(**record["sequence"])
                state = {name: value.to(device) if isinstance(value, torch.Tensor) else value
                         for name, value in record["state"].items()}
                if state["history"] is not None:
                    state["history"] = History(**{
                        k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                        for k, v in state["history"].items()
                    })
                self.episodes.append(self.build_episode(
                    sequence, Material(**record["material"]),
                    record["cloth_contact"], State(**state),
                    iterations=record["iterations"],
                    collision_reference=record.get("collision_reference"),
                ))

        self.prepare_pending()

    @torch.no_grad()
    def _clean_pending_body_sweep(self):
        """Prevent multi-frame moving-body teleportation into cloth during clean IPC training.

        In ``prepare_batch``, ``body_contact`` is queried directly against ``body_next`` at iter-0
        without a body CCD sweep. On large-dt SMPL motion (up to 65 mm/frame), ``body_next`` sweeps
        through the cloth mesh between frames, pushing hundreds of vertices to ``clearance < 0``
        where the IPC C^2 continuation fires ``~3.3e8 N/m`` gradient spikes. Project free swept
        vertices cleanly outside ``body_next`` (or reset if projection over-stretches edges).
        """
        tcfg = self.config.train
        if not tcfg.clean_cloth_init or self.config.physics.contact_model != "ipc":
            return
        min_clr = float(tcfg.clean_cloth_min_clearance)
        pending = list(self._pending)
        self._pending.clear()
        cleaned: list[Episode] = []
        for ep in pending:
            bq = ep.solver.body_query
            if ep.state.frame > 0 and bq is not None:
                pinned = ep.solver.model.pinned
                bc = bq.query(ep.state.positions, ep.control.body_next, ep.control.body_current)
                bad = (bc.clearance < min_clr) & (~pinned)
                if bool(bad.any()):
                    x_proj = torch.where(bad[:, None], bc.points + min_clr * bc.outward_normals, ep.state.positions)
                    # Re-check clearance and edge sanity; if body sweep entangled cloth deeply, reset slot cleanly.
                    bc_after = bq.query(x_proj, ep.control.body_next, ep.control.body_current)
                    ratios = ep.solver.model.edge_ratios(x_proj)
                    bad_edges = float((ratios > tcfg.max_edge_ratio).float().mean().item())
                    still_pen = int(((bc_after.clearance < 0.0002) & (~pinned)).sum().item())
                    if bad_edges > tcfg.max_bad_edge_fraction or still_pen > 0:
                        slot = next((i for i, e in enumerate(self.episodes) if e is ep), -1)
                        if slot >= 0:
                            fresh = self.new_episode(step=self._last_step, replacing=ep)
                            self.episodes[slot] = fresh
                            self.resets += 1
                            continue
                    ep.state.positions = x_proj
                    # Clamp inward velocity component on swept vertices so inertial guess stays outside body_next.
                    vn = (ep.state.velocity * bc.outward_normals).sum(dim=-1, keepdim=True)
                    inward = bad[:, None] & (vn < 0.0)
                    ep.state.velocity = torch.where(inward, ep.state.velocity - vn * bc.outward_normals, ep.state.velocity)
            cleaned.append(ep)
        # Merge any newly created replacement episodes (already appended to self._pending by build_episode).
        if self._pending:
            cleaned.extend(self._pending)
        self._pending = cleaned

    def prepare_pending(self):
        self._clean_pending_body_sweep()
        prepare_batch(self._pending)
        self._pending.clear()

    def build_episode(self, sequence, material, cloth_contact, state=None, *,
                      iterations=None, replacing=None, collision_reference=None):
        key = (sequence.garment, sequence.pin_frames is not None)
        builder = self._builder_cache.get(key)
        if builder is None:
            builder = ModelBuilder(sequence.rest.to(self.device), sequence.faces.to(self.device),
                                   pinned=sequence.pin_mask.to(self.device))
            self._builder_cache[key] = builder
        model = builder.build(material, replace(self.config.physics, dt=sequence.dt),
                              filter_rings=self.config.solver.filter_rings)
        if iterations is None:
            solver_config = self.config.solver
        else:
            solver_config = replace(self.config.solver, iterations=iterations)

        body_query = None
        if replacing is not None:
            old_key = (replacing.sequence.garment, replacing.sequence.pin_frames is not None)
            self._detector_pool.setdefault(old_key, []).append(replacing.solver.detector)
            old_bq = replacing.solver.body_query
            if old_bq is not None and len(old_bq.faces) == len(sequence.body_faces):
                old_bq.reset_mesh()
                body_query = old_bq
        det_list = self._detector_pool.get(key)
        detector = det_list.pop() if det_list else None
        use_graph_cache = getattr(self.network, "coarsen_mode", "fixed") not in ("stiffness_amg", "stiffness_clique_amg", "stiffness_twin_amg")
        cached_graph = self._graph_cache.get(key) if use_graph_cache else None
        cached_pins = self._pin_cache.get(key)
        solver = Solver(model, self.network, sequence.body_faces.to(self.device),
                        config=solver_config, body_query=body_query,
                        detector=detector, graph=cached_graph, pin_indices=cached_pins)
        if use_graph_cache and cached_graph is None:
            self._graph_cache[key] = solver.graph
        if cached_pins is None:
            self._pin_cache[key] = solver.pin_indices
        if state is None:
            positions = sequence.initial_positions.to(self.device)
            state = State(positions, torch.zeros_like(positions))
        control = control_at(sequence, state.frame, self.device)
        episode = Episode(sequence, solver, state, control, cloth_contact)
        if state.candidate is None:
            if collision_reference is not None and solver.dat is not None and solver.config.reuse_contacts:
                state.collision_snapshot = solver.detect(collision_reference.to(self.device))
            self._pending.append(episode)
        else:
            if solver.body_query is not None:
                state.body_contact = solver.body_query.query(state.positions, control.body_next, control.body_current)
            if collision_reference is not None:
                detect_ref = collision_reference.to(self.device)
            elif solver.dat is not None:
                detect_ref = state.candidate
            else:
                detect_ref = state.inertial
            state.collision_snapshot = solver.detect(detect_ref)
            cache_episode_trajectory(episode)
        return episode

    def new_episode(self, step, replacing=None):
        config = self.config.train
        available = horizons(config, step)
        counts = {h: sum(e.sequence.num_steps == h for e in self.episodes if e is not replacing)
                  for h in available}
        available = [h for h in available if counts[h] < config.horizon_caps.get(h, config.pool_size)]
        if not available:
            raise ValueError("no unlocked episode horizon has room for another slot")
        horizon = available[int(torch.randint(len(available), (), generator=self.generator))]
        subdivisions = config.dt_subdivisions
        factor = subdivisions[int(torch.randint(len(subdivisions), (), generator=self.generator))]

        values = {}
        for name, (low, high) in config.material_ranges.items():
            fraction = float(torch.rand((), generator=self.generator))
            if name == "edge_ke":
                values[name] = math.exp(math.log(low) + fraction * math.log(high / low))
            else:
                values[name] = low + fraction * (high - low)
        material = replace(self.config.material, **values)
        contact = float(torch.rand((), generator=self.generator)) < config.cloth_contact_prob
        iterations = self.config.solver.iterations
        if config.iteration_budgets is not None:
            budgets = config.iteration_budgets
            iterations = budgets[int(torch.randint(len(budgets), (), generator=self.generator))]

        if config.clean_cloth_init:
            sequence = self._sample_clean_sequence(horizon, factor, material)
        else:
            sequence = self.dataset.sample(self.generator, steps=horizon, factor=factor)
        return self.build_episode(sequence, material, contact,
                                  iterations=iterations, replacing=replacing)

    @torch.no_grad()
    def _sample_clean_sequence(self, horizon: int, factor: int, material: Material) -> Sequence:
        """Sample and relax a garment episode so iter-0 enters with zero body/self penetration."""
        tcfg = self.config.train
        min_clr = float(tcfg.clean_cloth_min_clearance)
        relax_iters = max(1, int(tcfg.clean_cloth_relax_iters))
        max_attempts = max(1, int(tcfg.clean_cloth_max_attempts))
        solver_cfg = self.config.solver
        best_seq: Sequence | None = None
        best_score: tuple[int, int, float] | None = None

        for _attempt in range(max_attempts):
            seq = self.dataset.sample(self.generator, steps=horizon, factor=factor)
            key = (seq.garment, seq.pin_frames is not None)
            builder = self._builder_cache.get(key)
            if builder is None:
                builder = ModelBuilder(
                    seq.rest.to(self.device), seq.faces.to(self.device), pinned=seq.pin_mask.to(self.device),
                )
                self._builder_cache[key] = builder

            b0 = seq.body_at(0).to(self.device)
            b_tgt = seq.body_at(1).to(self.device) if seq.num_steps >= 1 else b0
            bf = seq.body_faces.to(self.device)
            if self._clean_bq is None or len(self._clean_bq.faces) != len(bf):
                self._clean_bq = BodyContactQuery(bf)
            bq = self._clean_bq

            phys_cub = replace(
                self.config.physics,
                dt=seq.dt,
                contact_model="cubic",
                body_contact_radius=max(min_clr, 0.0025),
                cloth_contact_radius=0.0025,
                body_contact_stiffness=2000.0,
                cloth_contact_stiffness=1000.0,
            )
            m_cub = builder.build(material, phys_cub, filter_rings=solver_cfg.filter_rings)
            det = self._clean_detectors.get(key)
            if det is None:
                det_cfg = replace(solver_cfg, vt_buffer_size=None, ee_buffer_size=None)
                det = Detector(m_cub, det_cfg)
                self._clean_detectors[key] = det
            else:
                det.model = m_cub
            en_cub = Energy(m_cub, solver_cfg)

            x = seq.initial_positions.to(self.device).clone()
            pinned = seq.pin_mask.to(self.device)
            pin_m = pinned[:, None]
            # Initial clearance push + single BVH refit of target body (body mesh is static during relaxation).
            bc = bq.query(x, b_tgt, b0, refit=True)
            pen = (min_clr - bc.clearance).clamp(0.0, 0.015)
            x = x + (pen[:, None] * bc.outward_normals).masked_fill(pin_m, 0.0)
            # Each relax step clamps ||dx|| <= 5mm (vs ~20mm query_radius), so refreshing broadphase every 3 iters
            # keeps all active pairs covered while cutting ~2.5x redundant BVH rebuilds & 2x redundant bq.query calls.
            pairs = None
            for relax_it in range(relax_iters):
                bc = bq.query(x, b_tgt, b0, refit=False)
                if pairs is None or (relax_it % 3 == 0):
                    pairs = det.detect(x, solver_cfg.query_radius, capture=False)
                g = en_cub.gradient(x, x, x, bc, cloth_pairs=pairs, cloth_stiffness=1000.0, body_stiffness=2000.0)
                h6, _ = cloth_block_hessian6(
                    m_cub, x, body_contact=bc, cloth_pairs=pairs, body_stiffness=2000.0, cloth_stiffness=1000.0,
                )
                dx = -0.5 * solve_sym3x3_blocks(h6, g, eps=1e-6, reg_rel=1e-2)
                dn = dx.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                dx = dx * (0.005 / dn).clamp_max(1.0)
                pen = (min_clr - bc.clearance).clamp(0.0, 0.015)
                x = x + (dx + pen[:, None] * bc.outward_normals).masked_fill(pin_m, 0.0)

            # Final strict clearance projection against frame-0 target body (body_next) so iter-0 has 0 penetration.
            bc_f = bq.query(x, b_tgt, b0, refit=False)
            bad_u = (bc_f.clearance < min_clr) & (~pinned)
            if bool(bad_u.any()):
                x = torch.where(bad_u[:, None], bc_f.points + min_clr * bc_f.outward_normals, x)
                bc_f = bq.query(x, b_tgt, b0, refit=False)

            # Audit against the episode's actual physics contract (e.g., IPC body+cloth).
            m_audit = builder.build(material, replace(self.config.physics, dt=seq.dt), filter_rings=solver_cfg.filter_rings)
            det.model = m_audit
            pairs_f = det.detect(x, solver_cfg.query_radius, capture=False)
            en_audit = Energy(m_audit, solver_cfg)
            _, terms_f = en_audit.evaluate(
                x, x, x, bc_f, cloth_pairs=pairs_f,
                cloth_stiffness=self.config.physics.cloth_contact_stiffness,
                body_stiffness=self.config.physics.body_contact_stiffness,
            )
            n_body_neg = int((bc_f.clearance < 0.0002).sum().item())
            cc_e = float(terms_f["cloth_contact"].item())
            max_er = float(m_audit.edge_ratios(x).max().item())
            clean_seq = replace(seq, initial_positions=x.detach().to(seq.initial_positions.device))
            if n_body_neg == 0 and math.isfinite(cc_e) and cc_e < 0.25 and max_er < 3.5:
                return clean_seq
            score = (
                n_body_neg,
                0 if (math.isfinite(cc_e) and cc_e < 0.25 and max_er < 3.5) else 1,
                (cc_e if math.isfinite(cc_e) else 1e9) + max(0.0, max_er - 3.5),
            )
            if best_score is None or score < best_score:
                best_score = score
                best_seq = clean_seq

        assert best_seq is not None
        return best_seq

    def reset(self, index, step):
        self.episodes[index] = self.new_episode(step, self.episodes[index])
        self.resets += 1

    @torch.no_grad()
    def accept_many(self, completed, step):
        self._last_step = int(step)
        ready = []
        groups = {}
        for index, result in completed:
            episode = self.episodes[index]
            episode.solver.accept(episode.state, result)
            if episode.state.iteration >= episode.solver.config.iterations:
                episode._cache.clear_gradient()
                ready.append(index)
                groups.setdefault(episode.sequence.garment, []).append(index)
            else:
                episode._cache.commit_gradient()

        bad = {}
        velocities = {}
        checks = []
        checked_indices = []
        for indices in groups.values():
            model = self.episodes[indices[0]].solver.model
            positions = torch.stack([self.episodes[i].state.candidate for i in indices])
            previous = torch.stack([self.episodes[i].state.positions for i in indices])
            ratios = model.edge_ratios(positions)
            failed = ((ratios > self.config.train.max_edge_ratio).float().mean(-1)
                      > self.config.train.max_bad_edge_fraction)
            checks.append(failed)
            checked_indices.extend(indices)
            timesteps = positions.new_tensor([self.episodes[i].solver.model.config.dt for i in indices])[:, None, None]
            velocities.update(zip(indices, (positions - previous) / timesteps))
        if checks:
            bad.update(zip(checked_indices, torch.cat(checks).cpu().tolist()))

        for index in ready:
            episode = self.episodes[index]
            state = episode.state
            if bad[index]:
                self.reset(index, step)
                continue
            episode.solver.finish(state, velocity=velocities[index])
            if state.frame == episode.sequence.num_steps:
                self.reset(index, step)
            else:
                episode.control = control_at(episode.sequence, state.frame, self.device)
                self._pending.append(episode)

    def checkpoint(self):
        return {
            "resets": self.resets,
            "motion_queue": list(self.dataset.queue),
            "episodes": [episode.checkpoint() for episode in self.episodes],
        }
