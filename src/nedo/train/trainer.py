"""Unified W=1 Multi-Family Trainer for NPCO v2.

Design principles:
  - Single unified forward loop: calls ``UnifiedSolver.solve_frame(..., record_trace=True)`` so
    training and inference execute the exact same solver dynamics (including unified ``w_d`` /
    ``w_c``, ``StepPolicy``, and safety safeguards).
  - Locked ``W=1`` decoupled backward (``L_acc + lam_prop * L_prop + lam_feas * L_feas``,
    normalized by ``g^T M_loc^{-1} g``, zero STE through Tier-1, zero cross-family ``L_esc``).
  - Equal-weight stratified multi-family gradient accumulation preventing any single physics family
    from dominating updates.
"""
from __future__ import annotations

import json
import math
import random
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch

from ..network.checkpoint import save_npco_v2_checkpoint
from ..network.npco import ModelEMA, NPCOv2Net
from ..solver.config import NPCOv2Config, SolverBudget
from ..solver.oracle import PhysicsOracle
from ..solver.state import OptimizerState, PhysicsState
from ..solver.unified import UnifiedSolver


@dataclass(frozen=True)
class NPCOv2TrainConfig:
    """Hyperparameters for unified W=1 NPCO v2 training."""

    total_steps: int = 600
    lr: float = 8e-4
    min_lr: float = 1e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    ema_decay: float = 0.985
    k_choices: tuple[int, ...] = (8, 15)
    max_escalations_train: int = 0
    episodes_per_step: int = 4
    log_interval: int = 25
    save_interval: int = 100
    seed: int = 0


@dataclass
class TrainingEpisode:
    """Single episode provider yielding ``(PhysicsOracle, PhysicsState)`` for one training rollout."""

    family: str
    name: str
    oracle: PhysicsOracle
    make_state: Callable[[], PhysicsState]
    on_complete: Callable[[PhysicsState, bool], None] | None = None


class EpisodePool:
    """Stratified multi-family episode sampler ensuring balanced per-family updates."""

    def __init__(self, episodes: list[TrainingEpisode], *, seed: int = 0) -> None:
        if not episodes:
            raise ValueError("EpisodePool requires at least one TrainingEpisode")
        self._rng = random.Random(int(seed))
        self._by_family: dict[str, list[TrainingEpisode]] = {}
        for ep in episodes:
            self._by_family.setdefault(ep.family, []).append(ep)
        self.families: tuple[str, ...] = tuple(sorted(self._by_family.keys()))
        self._fam_cursor = 0

    def sample_batch(self, count: int) -> list[TrainingEpisode]:
        """Sample ``count`` episodes round-robin across families for strict family balance."""
        out: list[TrainingEpisode] = []
        n_fam = len(self.families)
        for _ in range(max(1, int(count))):
            fam = self.families[self._fam_cursor % n_fam]
            self._fam_cursor += 1
            pool = self._by_family[fam]
            out.append(pool[self._rng.randrange(len(pool))])
        return out


@dataclass
class TrainStepMetrics:
    step: int
    loss_total: float
    loss_acc: float
    loss_prop: float
    loss_feas: float
    grad_norm: float
    lr: float
    valid_episodes: int
    tier0_accept_rate: float
    escalations: int
    wall_ms: float
    family_losses: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class NPCOv2Trainer:
    """Unified W=1 trainer sharing the exact ``UnifiedSolver`` forward loop with inference."""

    def __init__(
        self,
        model: NPCOv2Net,
        solver_cfg: NPCOv2Config,
        train_cfg: NPCOv2TrainConfig,
        pool: EpisodePool,
    ) -> None:
        self.model = model
        self.solver_cfg = solver_cfg
        self.train_cfg = train_cfg
        self.pool = pool
        self.solver = UnifiedSolver(model=model, cfg=solver_cfg)
        self.ema = ModelEMA(model, decay=train_cfg.ema_decay)
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=train_cfg.lr,
            weight_decay=train_cfg.weight_decay,
        )
        self._rng = random.Random(int(train_cfg.seed) + 17)
        self.step = 0

    def _lr_for_step(self, step: int) -> float:
        t_max = max(1, int(self.train_cfg.total_steps))
        prog = min(max(float(step) / float(t_max), 0.0), 1.0)
        cos_w = 0.5 * (1.0 + math.cos(math.pi * prog))
        return float(self.train_cfg.min_lr + (self.train_cfg.lr - self.train_cfg.min_lr) * cos_w)

    def train_step(self) -> TrainStepMetrics:
        """Execute one balanced multi-family W=1 optimizer step."""
        t0 = time.perf_counter()
        self.model.train()
        lr = self._lr_for_step(self.step)
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr
        self.optimizer.zero_grad(set_to_none=True)

        episodes = self.pool.sample_batch(self.train_cfg.episodes_per_step)
        k_budget = int(self.train_cfg.k_choices[self._rng.randrange(len(self.train_cfg.k_choices))])
        budget = SolverBudget(K=k_budget, max_escalations=self.train_cfg.max_escalations_train)

        valid_eps = 0
        sum_loss = 0.0
        sum_acc = 0.0
        sum_prop = 0.0
        sum_feas = 0.0
        t0_acc_tot = 0
        t0_all_tot = 0
        esc_tot = 0
        fam_loss_acc: dict[str, list[float]] = {}

        scale_inv = 1.0 / float(max(1, len(episodes)))
        for ep in episodes:
            oracle = ep.oracle
            phys = ep.make_state()
            opt = OptimizerState.zeros(oracle.num_nodes, self.model.latent_dim, oracle.device)
            res = self.solver.solve_frame(oracle, phys, opt, budget, record_trace=True)

            t0_acc_tot += res.telemetry.tier0_accepts
            t0_all_tot += res.telemetry.tier0_accepts + res.telemetry.tier0_rejects
            esc_tot += res.telemetry.tier1_escalations

            if ep.on_complete is not None:
                ep.on_complete(res.phys, res.telemetry.exploded)

            if res.telemetry.exploded:
                continue
            loss_bd = self.solver.compute_frame_loss(res, oracle.pinned)
            if loss_bd.total is None or not bool(torch.isfinite(loss_bd.total)):
                continue

            (loss_bd.total * scale_inv).backward()
            lv = float(loss_bd.total.detach().item())
            sum_loss += lv
            sum_acc += loss_bd.loss_acc
            sum_prop += loss_bd.loss_prop
            sum_feas += loss_bd.loss_feas
            fam_loss_acc.setdefault(ep.family, []).append(lv)
            valid_eps += 1

        # Sanitize any non-finite grads before clipping
        grad_norm_val = 0.0
        if valid_eps > 0:
            all_finite = True
            for p in self.model.parameters():
                if p.grad is not None and not bool(torch.isfinite(p.grad).all()):
                    all_finite = False
                    break
            if all_finite:
                gn = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.train_cfg.grad_clip)
                grad_norm_val = float(gn.item()) if isinstance(gn, torch.Tensor) else float(gn)
                if math.isfinite(grad_norm_val):
                    self.optimizer.step()
                    self.ema.update(self.model)
            else:
                self.optimizer.zero_grad(set_to_none=True)

        self.step += 1
        denom = float(max(1, valid_eps))
        fam_means = {k: sum(v) / float(len(v)) for k, v in fam_loss_acc.items()}
        return TrainStepMetrics(
            step=self.step,
            loss_total=sum_loss / denom,
            loss_acc=sum_acc / denom,
            loss_prop=sum_prop / denom,
            loss_feas=sum_feas / denom,
            grad_norm=grad_norm_val,
            lr=lr,
            valid_episodes=valid_eps,
            tier0_accept_rate=(float(t0_acc_tot) / float(max(1, t0_all_tot))),
            escalations=esc_tot,
            wall_ms=(time.perf_counter() - t0) * 1000.0,
            family_losses=fam_means,
        )

    def train(
        self,
        num_steps: int | None = None,
        *,
        out_dir: str | Path | None = None,
        on_step: Callable[[TrainStepMetrics], None] | None = None,
    ) -> list[TrainStepMetrics]:
        """Run ``num_steps`` unified W=1 training steps with optional JSONL logging and checkpointing."""
        steps = self.train_cfg.total_steps if num_steps is None else int(num_steps)
        out_path = Path(out_dir) if out_dir is not None else None
        metrics_file: Path | None = None
        if out_path is not None:
            out_path.mkdir(parents=True, exist_ok=True)
            metrics_file = out_path / "metrics.jsonl"

        history: list[TrainStepMetrics] = []
        for _ in range(steps):
            m = self.train_step()
            history.append(m)
            if metrics_file is not None:
                with metrics_file.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(m.to_dict()) + "\n")
            if on_step is not None:
                on_step(m)
            if out_path is not None and (
                (m.step % max(1, self.train_cfg.save_interval) == 0) or (m.step == steps)
            ):
                save_npco_v2_checkpoint(
                    out_path / f"weights_ema_{m.step:06d}.pt",
                    self.model,
                    self.solver_cfg,
                    ema=self.ema,
                    optimizer=self.optimizer,
                    step=m.step,
                    metadata={"families": list(self.pool.families)},
                )
                save_npco_v2_checkpoint(
                    out_path / "weights_latest.pt",
                    self.model,
                    self.solver_cfg,
                    ema=self.ema,
                    optimizer=self.optimizer,
                    step=m.step,
                    metadata={"families": list(self.pool.families)},
                )
        return history


__all__ = [
    "EpisodePool",
    "NPCOv2TrainConfig",
    "NPCOv2Trainer",
    "TrainStepMetrics",
    "TrainingEpisode",
]
