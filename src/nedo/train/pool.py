import math
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace

import torch

from ..data.dataset import GarmentDataset, Sequence
from ..model import Material, ModelBuilder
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
        self._pending = []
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

    def prepare_pending(self):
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
        sequence = self.dataset.sample(
            self.generator, steps=horizon,
            factor=subdivisions[int(torch.randint(len(subdivisions), (), generator=self.generator))])

        values = {}
        for name, (low, high) in config.material_ranges.items():
            fraction = float(torch.rand((), generator=self.generator))
            if name == "edge_ke":
                values[name] = math.exp(math.log(low) + fraction * math.log(high / low))
            else:
                values[name] = low + fraction * (high - low)
        contact = float(torch.rand((), generator=self.generator)) < config.cloth_contact_prob
        iterations = self.config.solver.iterations
        if config.iteration_budgets is not None:
            budgets = config.iteration_budgets
            iterations = budgets[int(torch.randint(len(budgets), (), generator=self.generator))]
        return self.build_episode(sequence, replace(self.config.material, **values), contact,
                                  iterations=iterations, replacing=replacing)

    def reset(self, index, step):
        self.episodes[index] = self.new_episode(step, self.episodes[index])
        self.resets += 1

    @torch.no_grad()
    def accept_many(self, completed, step):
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
