"""Rung 1 Fast Batched Heterogeneous Tet Trainer with 5-layer online diagnostic probes.

Isolates Most Difficult Problem #1:
  - Near-incompressible volumetric locking (nu up to 0.499, dt up to 1/30s)
  - Extreme spatial stiffness/mass heterogeneity (up to 10,000:1)
  - Single-launch GPU batched Warp Stable Neo-Hookean + exact 3x3 block-diagonal Hessian
  - Clean single-variable ablation knobs & structured JSONL logging
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch

from nedo.data.tet import ProceduralTetSample, TetCurriculumSampler
from nedo.energy.tet_hessian import (
    compute_tet_dm_and_volume,
    eval_batched_tet_packed,
)
from nedo.nn import (
    MeshGraph,
)
from nedo.nn import (
    OptimizerNetwork as LearnedOptimizer,
)
from nedo.nn import (
    build_graph as build_foundation_graph,
)
from nedo.state import History


def _unique_tet_edges(tets: torch.Tensor) -> torch.Tensor:
    pairs = torch.cat([tets[:, [i, j]] for i in range(4) for j in range(i + 1, 4)], dim=0)
    return pairs.sort(dim=1).values.unique(dim=0)


def _sample_to_device(sample: ProceduralTetSample, device: torch.device) -> ProceduralTetSample:
    """Ensure all tensor fields of a ProceduralTetSample reside on ``device``."""
    if sample.rest.device == device:
        return sample
    return replace(
        sample,
        rest=sample.rest.to(device),
        initial_positions=sample.initial_positions.to(device),
        initial_velocity=sample.initial_velocity.to(device),
        tets=sample.tets.to(device),
        pin_mask=sample.pin_mask.to(device),
        pin_targets=None if sample.pin_targets is None else sample.pin_targets.to(device),
        tet_density=sample.tet_density.to(device),
        tet_mu=sample.tet_mu.to(device),
        tet_lam=sample.tet_lam.to(device),
    )


@dataclass
class TetEpisode:
    sample: ProceduralTetSample
    dm_inv: torch.Tensor
    volume: torch.Tensor
    vertex_mass: torch.Tensor
    inertia_diag: torch.Tensor
    tets_i32: torch.Tensor
    tet_mu: torch.Tensor
    tet_lam: torch.Tensor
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
    frozen_preconditioner: torch.Tensor | None = None
    grad_cache: torch.Tensor | None = None
    hess_cache: torch.Tensor | None = None


class TetEpisodePool:
    def __init__(
        self,
        sampler: TetCurriculumSampler,
        network: LearnedOptimizer,
        device: torch.device,
        pool_size: int,
        budgets: tuple[int, ...] = (10, 15, 25),
        horizons: tuple[int, ...] = (1, 2, 4, 8, 16, 32),
        horizon_unlock_steps: int = 1500,
        loss_mode: str = "global",
    ):
        self.sampler = sampler
        self.network = network
        self.device = device
        self.pool_size = pool_size
        self.budgets = budgets
        self.horizons = horizons
        self.horizon_unlock_steps = horizon_unlock_steps
        if loss_mode not in ("global", "precond_h025", "precond_h050"):
            raise ValueError(f"Unknown tet loss_mode: {loss_mode!r}")
        self.loss_mode = loss_mode
        self.resets = 0
        self.resets_by_regime: dict[str, int] = {}
        self._rng = np.random.default_rng(int(getattr(sampler, "_seed", 0)) + 17)
        self._sample_counter = 0
        self.episodes: list[TetEpisode] = []
        # Stratified regime quota across pool slots so no regime starves
        regimes = ["locking", "hetero", "drop", "inversion"]
        probs = [0.40, 0.35, 0.15, 0.10]
        self.slot_regimes = []
        for idx in range(pool_size):
            r = regimes[0] if idx < int(pool_size * probs[0]) else (
                regimes[1] if idx < int(pool_size * (probs[0] + probs[1])) else (
                    regimes[2] if idx < int(pool_size * (probs[0] + probs[1] + probs[2])) else regimes[3]
                )
            )
            self.slot_regimes.append(r)
        for idx in range(pool_size):
            self.episodes.append(self._make_episode(step=0, regime=self.slot_regimes[idx]))

    def _active_horizons(self, step: int) -> list[int]:
        if self.horizon_unlock_steps <= 0:
            return list(self.horizons)
        cnt = min(1 + step // self.horizon_unlock_steps, len(self.horizons))
        return list(self.horizons[:cnt])

    def _draw_sample(self, regime: str) -> ProceduralTetSample:
        idx = self._sample_counter
        self._sample_counter += 1
        sampler = self.sampler
        overrides: dict = {}
        difficulty: float | None = None
        avail_regimes = sampler.regimes
        avail_mats = sampler.materials

        def _pick(candidates: tuple[str, ...], allowed: tuple[str, ...]) -> str:
            valid = [c for c in candidates if c in allowed]
            pool = valid if valid else list(allowed)
            return pool[int(self._rng.integers(0, len(pool)))]

        if regime == "locking":
            overrides["regime"] = _pick(("cantilever_gravity", "compression_or_twist"), avail_regimes)
            if "uniform" in avail_mats:
                overrides["material"] = "uniform"
            nu_lo, nu_hi = sampler.nu_range
            lo = min(max(nu_lo, 0.45), nu_hi)
            overrides["nu"] = float(self._rng.uniform(lo, nu_hi))
            difficulty = 1.0
        elif regime == "hetero":
            overrides["regime"] = _pick(("cantilever_gravity", "compression_or_twist"), avail_regimes)
            hetero_mats = tuple(m for m in avail_mats if m != "uniform")
            if hetero_mats:
                overrides["material"] = hetero_mats[int(self._rng.integers(0, len(hetero_mats)))]
            difficulty = 1.0
        elif regime == "drop":
            overrides["regime"] = _pick(("drop_impact",), avail_regimes)
        elif regime == "inversion":
            overrides["regime"] = _pick(("collapse_recovery",), avail_regimes)
        elif regime in avail_regimes:
            overrides["regime"] = regime

        sample = sampler.sample(idx, difficulty=difficulty, **overrides)
        return _sample_to_device(sample, self.device)

    @torch.no_grad()
    def _make_episode(self, step: int, regime: str) -> TetEpisode:
        sample = self._draw_sample(regime)
        dm_inv, vol = compute_tet_dm_and_volume(sample.rest, sample.tets)
        tet_mu, tet_lam = sample.lame(shift=True)
        tet_mu = tet_mu.contiguous()
        tet_lam = tet_lam.contiguous()
        vmass = torch.zeros(len(sample.rest), device=self.device, dtype=torch.float32)
        tmass = vol * sample.tet_density / 4.0
        for c in range(4):
            vmass.index_add_(0, sample.tets[:, c], tmass)
        inert_diag = vmass / (sample.dt * sample.dt)
        tets_i32 = sample.tets.to(torch.int32).contiguous()

        # Estimate static vertex stiffness for stiffness_amg coarsening (fast 1-pass proxy)
        v_stiff = inert_diag.clone()
        tet_k = vol * (tet_mu + tet_lam) / (vol.clamp_min(1e-12).pow(2.0 / 3.0))
        for c in range(4):
            v_stiff.index_add_(0, sample.tets[:, c], tet_k * 0.25)

        preconditioner: torch.Tensor | None = None
        if self.loss_mode in ("precond_h025", "precond_h050"):
            nv = len(sample.rest)
            nt = len(sample.tets)
            dt_v = sample.rest.new_full((nv,), float(sample.dt))
            grav_v = sample.rest.new_full((nv,), float(sample.gravity))
            has_g_v = torch.full((nv,), 1 if sample.has_ground else 0, dtype=torch.int32, device=self.device)
            gy_v = sample.rest.new_full((nv,), float(sample.ground_y))
            v_lens = torch.tensor([nv], dtype=torch.int64, device=self.device)
            t_lens = torch.tensor([nt], dtype=torch.int64, device=self.device)
            _, _, h0 = eval_batched_tet_packed(
                sample.rest, sample.rest, sample.rest, vmass, dt_v, grav_v, has_g_v, gy_v,
                tets_i32, dm_inv, vol, tet_mu, tet_lam, v_lens, t_lens,
                need_energy=False, need_grad=False, need_hess=True,
            )
            h_diag = h0[:, :3].mean(dim=-1).clamp_min(1e-6)
            alpha = 0.25 if self.loss_mode == "precond_h025" else 0.5
            preconditioner = (h_diag + 1e-6).pow(-alpha).detach()
            v_stiff = h0[:, :3].sum(dim=-1).clamp_min(1e-6)

        edges = _unique_tet_edges(sample.tets)
        loops = torch.arange(len(sample.rest), device=self.device).expand(2, -1)
        adj = torch.cat((edges.T, edges.T.flip(0), loops), dim=1)
        graph = build_foundation_graph(
            adj,
            len(sample.rest),
            multigrid=self.network.multigrid,
            coarse_levels=self.network.coarse_levels,
            coarsen_mode=self.network.coarsen_mode,
            target_coarsen_ratio=self.network.target_coarsen_ratio,
            vertex_stiffness=v_stiff,
            amg_ratio_threshold=self.network.amg_ratio_threshold,
        )

        pos = sample.initial_positions.clone()
        vel = sample.initial_velocity.clone()
        inert = pos + sample.dt * vel
        if sample.pin_targets is not None and bool(sample.pinned.any()):
            inert[sample.pinned] = sample.pin_targets
        cand = inert.clone()
        hist = self.network.initial_history(pos[None])

        avail_h = self._active_horizons(step)
        horizon = avail_h[int(self._rng.integers(0, len(avail_h)))]
        budget = self.budgets[int(self._rng.integers(0, len(self.budgets)))]
        return TetEpisode(
            sample=sample,
            dm_inv=dm_inv,
            volume=vol,
            vertex_mass=vmass,
            inertia_diag=inert_diag,
            tets_i32=tets_i32,
            tet_mu=tet_mu,
            tet_lam=tet_lam,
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
            frozen_preconditioner=preconditioner,
        )

    def reset(self, slot: int, step: int):
        reg = self.slot_regimes[slot]
        self.episodes[slot] = self._make_episode(step, reg)
        self.resets += 1
        self.resets_by_regime[reg] = self.resets_by_regime.get(reg, 0) + 1

