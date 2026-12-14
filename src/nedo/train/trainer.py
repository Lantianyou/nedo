"""Unified W=1 Multi-Family Trainer for NPCO v2.

Design principles:
  - Single unified forward loop: calls ``UnifiedSolver.solve_frame(..., record_trace=True)`` so
    training and inference execute the exact same solver dynamics (including unified ``w_d`` /
    ``w_c``, ``amg_refresh_interval``, ``StepPolicy``, and safety safeguards).
  - Locked ``W=1`` decoupled backward (``L_acc + lam_prop * L_prop + lam_feas * L_feas``,
    normalized by ``g^T M_loc^{-1} g``, zero STE through Tier-1, zero cross-family ``L_esc``).
  - Equal-weight stratified multi-family gradient accumulation preventing any single physics family
    from dominating updates.
  - Distributed execution (DDP via ``torch.distributed``) and atomic ``auto_bench/*.ready``
    checkpoint screening notices live purely outside the solver algorithm, with rank-0-only I/O.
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
import torch.distributed as dist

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
    auto_bench: str | None = None
    screen_scene: str = "extreme_stiff_1e8_coupled"
    screen_k: int = 30
    screen_patience: int = 0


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
    exploded_episodes: int = 0
    nonfinite_loss_episodes: int = 0
    nonfinite_grad_skipped: bool = False
    optimizer_step_applied: bool = True
    optimizer_steps_total: int = 0

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        for key in ("loss_total", "loss_acc", "loss_prop", "loss_feas", "grad_norm", "lr", "tier0_accept_rate", "wall_ms"):
            val = raw.get(key)
            if isinstance(val, float) and not math.isfinite(val):
                raw[key] = None
        return raw


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


class NPCOv2Trainer:
    """Unified W=1 trainer sharing the exact ``UnifiedSolver`` forward loop with inference."""

    def __init__(
        self,
        model: NPCOv2Net,
        solver_cfg: NPCOv2Config,
        train_cfg: NPCOv2TrainConfig,
        pool: EpisodePool,
        *,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        self.model = model
        self.solver_cfg = solver_cfg
        self.train_cfg = train_cfg
        self.pool = pool
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self.solver = UnifiedSolver(model=model, cfg=solver_cfg)
        self.ema = ModelEMA(model, decay=train_cfg.ema_decay)
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=train_cfg.lr,
            weight_decay=train_cfg.weight_decay,
        )
        # Shared base seed across ranks keeps sampled K budgets synchronized (no straggler skew).
        self._rng = random.Random(int(train_cfg.seed) + 17)
        self.step = 0
        self.optimizer_steps = 0

    def _is_distributed(self) -> bool:
        return self.world_size > 1 and dist.is_available() and dist.is_initialized()

    def _model_device(self) -> torch.device:
        for p in self.model.parameters():
            return p.device
        return torch.device("cpu")

    def _lr_for_step(self, step: int) -> float:
        t_max = max(1, int(self.train_cfg.total_steps))
        prog = min(max(float(step) / float(t_max), 0.0), 1.0)
        cos_w = 0.5 * (1.0 + math.cos(math.pi * prog))
        return float(self.train_cfg.min_lr + (self.train_cfg.lr - self.train_cfg.min_lr) * cos_w)

    def _publish_checkpoint_event(self, events_dir: Path, step: int) -> None:
        """Atomically emit ``{step:09d}.ready`` AFTER numbered checkpoint renames complete."""
        event = {
            "step": int(step),
            "ckpt": f"weights_ema_{step:06d}.pt",
            "scene": self.train_cfg.screen_scene,
            "k": int(self.train_cfg.screen_k),
            "patience": int(self.train_cfg.screen_patience),
            "created": time.time(),
        }
        ready = events_dir / f"{step:09d}.ready"
        tmp = ready.with_suffix(".tmp")
        tmp.write_text(json.dumps(event), encoding="utf-8")
        tmp.replace(ready)

    def train_step(self) -> TrainStepMetrics:
        """Execute one balanced multi-family W=1 optimizer step (single-process or DDP)."""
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
        exploded_eps = 0
        nonfinite_loss_eps = 0
        sum_loss = 0.0
        sum_acc = 0.0
        sum_prop = 0.0
        sum_feas = 0.0
        t0_acc_tot = 0
        t0_all_tot = 0
        esc_tot = 0
        fam_loss_acc: dict[str, list[float]] = {}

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
                exploded_eps += 1
                continue
            loss_bd = self.solver.compute_frame_loss(res, oracle.pinned)
            if loss_bd.total is None or not bool(torch.isfinite(loss_bd.total)):
                nonfinite_loss_eps += 1
                continue

            loss_bd.total.backward()
            lv = float(loss_bd.total.detach().item())
            sum_loss += lv
            sum_acc += loss_bd.loss_acc
            sum_prop += loss_bd.loss_prop
            sum_feas += loss_bd.loss_feas
            fam_loss_acc.setdefault(ep.family, []).append(lv)
            valid_eps += 1

        # Normalize gradients by the actual number of valid episodes (never shrink effective LR on skips)
        # and sanitize any non-finite local grads before optional DDP reduction & clipping.
        local_finite = valid_eps > 0
        nonfinite_grad_skipped = False
        if local_finite:
            inv_valid = 1.0 / float(valid_eps)
            for p in self.model.parameters():
                if p.grad is None:
                    continue
                if not bool(torch.isfinite(p.grad).all()):
                    local_finite = False
                    nonfinite_grad_skipped = True
                    break
                p.grad.mul_(inv_valid)
        if not local_finite:
            self.optimizer.zero_grad(set_to_none=True)

        grad_norm_val = 0.0
        optimizer_step_applied = False
        is_dist = self._is_distributed()
        if is_dist:
            dev = self._model_device()
            stats = torch.tensor(
                [
                    1.0 if local_finite else 0.0,
                    sum_loss if local_finite else 0.0,
                    sum_acc if local_finite else 0.0,
                    sum_prop if local_finite else 0.0,
                    sum_feas if local_finite else 0.0,
                    float(t0_acc_tot),
                    float(t0_all_tot),
                    float(esc_tot),
                    float(valid_eps if local_finite else 0),
                    float(exploded_eps),
                    float(nonfinite_loss_eps),
                    1.0 if nonfinite_grad_skipped else 0.0,
                ],
                dtype=torch.float64,
                device=dev,
            )
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            valid_ranks = int(round(float(stats[0].item())))
            sum_loss = float(stats[1].item())
            sum_acc = float(stats[2].item())
            sum_prop = float(stats[3].item())
            sum_feas = float(stats[4].item())
            t0_acc_tot = int(round(float(stats[5].item())))
            t0_all_tot = int(round(float(stats[6].item())))
            esc_tot = int(round(float(stats[7].item())))
            valid_eps = int(round(float(stats[8].item())))
            exploded_eps = int(round(float(stats[9].item())))
            nonfinite_loss_eps = int(round(float(stats[10].item())))
            nonfinite_grad_skipped = int(round(float(stats[11].item()))) > 0

            if valid_ranks > 0:
                inv_ranks = 1.0 / float(valid_ranks)
                all_global_finite = True
                for p in self.model.parameters():
                    if not p.requires_grad:
                        continue
                    if p.grad is None:
                        p.grad = torch.zeros_like(p.data)
                    dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                    p.grad.mul_(inv_ranks)
                    if not bool(torch.isfinite(p.grad).all()):
                        all_global_finite = False
                if all_global_finite:
                    gn = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.train_cfg.grad_clip)
                    grad_norm_val = float(gn.item()) if isinstance(gn, torch.Tensor) else float(gn)
                    if math.isfinite(grad_norm_val):
                        self.optimizer.step()
                        self.ema.update(self.model)
                        self.optimizer_steps += 1
                        optimizer_step_applied = True
                    else:
                        nonfinite_grad_skipped = True
                        self.optimizer.zero_grad(set_to_none=True)
                else:
                    nonfinite_grad_skipped = True
                    self.optimizer.zero_grad(set_to_none=True)
        elif local_finite:
            gn = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.train_cfg.grad_clip)
            grad_norm_val = float(gn.item()) if isinstance(gn, torch.Tensor) else float(gn)
            if math.isfinite(grad_norm_val):
                self.optimizer.step()
                self.ema.update(self.model)
                self.optimizer_steps += 1
                optimizer_step_applied = True
            else:
                nonfinite_grad_skipped = True
                self.optimizer.zero_grad(set_to_none=True)

        self.step += 1
        fam_means = {k: sum(v) / float(len(v)) for k, v in fam_loss_acc.items()}
        if valid_eps > 0:
            denom = float(valid_eps)
            loss_total = sum_loss / denom
            loss_acc = sum_acc / denom
            loss_prop = sum_prop / denom
            loss_feas = sum_feas / denom
        else:
            loss_total = float("nan")
            loss_acc = float("nan")
            loss_prop = float("nan")
            loss_feas = float("nan")
        return TrainStepMetrics(
            step=self.step,
            loss_total=loss_total,
            loss_acc=loss_acc,
            loss_prop=loss_prop,
            loss_feas=loss_feas,
            grad_norm=grad_norm_val,
            lr=lr,
            valid_episodes=valid_eps,
            tier0_accept_rate=(float(t0_acc_tot) / float(max(1, t0_all_tot))),
            escalations=esc_tot,
            wall_ms=(time.perf_counter() - t0) * 1000.0,
            family_losses=fam_means,
            exploded_episodes=exploded_eps,
            nonfinite_loss_episodes=nonfinite_loss_eps,
            nonfinite_grad_skipped=nonfinite_grad_skipped,
            optimizer_step_applied=optimizer_step_applied,
            optimizer_steps_total=self.optimizer_steps,
        )

    def _check_early_stop(self, events_dir: Path | None, out_path: Path | None) -> bool:
        """Check ``auto_bench/stop.json`` on rank 0 and synchronize early-stop across DDP ranks."""
        stop_local = False
        if self.rank == 0 and events_dir is not None and (events_dir / "stop.json").exists():
            stop_local = True
            if out_path is not None and not (out_path / "early_stop.json").exists():
                try:
                    stop_data = json.loads((events_dir / "stop.json").read_text(encoding="utf-8"))
                except Exception:
                    stop_data = {}
                _atomic_write_json(
                    out_path / "early_stop.json",
                    {
                        **stop_data,
                        "stopped_at_step": int(self.step),
                        "stopped_ts": time.time(),
                    },
                )
        if self._is_distributed():
            flag = torch.tensor([1 if stop_local else 0], dtype=torch.int32, device=self._model_device())
            dist.broadcast(flag, src=0)
            return bool(int(flag.item()) != 0)
        return stop_local

    def train(
        self,
        num_steps: int | None = None,
        *,
        out_dir: str | Path | None = None,
        on_step: Callable[[TrainStepMetrics], None] | None = None,
    ) -> list[TrainStepMetrics]:
        """Run ``num_steps`` unified W=1 training steps with rank-0 logging, checkpointing, and auto-bench events."""
        steps = self.train_cfg.total_steps if num_steps is None else int(num_steps)
        out_path = Path(out_dir) if out_dir is not None else None
        is_rank0 = self.rank == 0
        metrics_file: Path | None = None
        events_dir: Path | None = None

        stale_auto_bench = False
        if out_path is not None and is_rank0:
            out_path.mkdir(parents=True, exist_ok=True)
            metrics_file = out_path / "metrics.jsonl"
            if self.train_cfg.auto_bench:
                events_dir = out_path / "auto_bench"
                events_dir.mkdir(exist_ok=True)
                if (
                    (events_dir / "done").exists()
                    or (events_dir / "stop.json").exists()
                    or any(events_dir.glob("*.ready"))
                ):
                    stale_auto_bench = True

        if self._is_distributed():
            flag = torch.tensor([1 if stale_auto_bench else 0], dtype=torch.int32, device=self._model_device())
            dist.broadcast(flag, src=0)
            stale_auto_bench = bool(int(flag.item()) != 0)
            dist.barrier()
        if stale_auto_bench:
            raise FileExistsError(f"Use a fresh auto-bench run directory: {out_path}")

        history: list[TrainStepMetrics] = []
        for _ in range(steps):
            if self.train_cfg.auto_bench and self._check_early_stop(events_dir, out_path):
                break
            m = self.train_step()
            history.append(m)
            if is_rank0 and metrics_file is not None:
                with metrics_file.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(m.to_dict(), allow_nan=False) + "\n")
            if is_rank0 and on_step is not None:
                on_step(m)
            should_save = (m.step % max(1, self.train_cfg.save_interval) == 0) or (m.step == steps)
            if is_rank0 and out_path is not None and should_save:
                ckpt_meta = {
                    "families": list(self.pool.families),
                    "optimizer_steps": int(self.optimizer_steps),
                }
                save_npco_v2_checkpoint(
                    out_path / f"weights_ema_{m.step:06d}.pt",
                    self.model,
                    self.solver_cfg,
                    ema=self.ema,
                    optimizer=self.optimizer,
                    step=m.step,
                    metadata=ckpt_meta,
                )
                save_npco_v2_checkpoint(
                    out_path / "weights_latest.pt",
                    self.model,
                    self.solver_cfg,
                    ema=self.ema,
                    optimizer=self.optimizer,
                    step=m.step,
                    metadata=ckpt_meta,
                )
                if events_dir is not None:
                    self._publish_checkpoint_event(events_dir, m.step)
            if self.train_cfg.auto_bench and should_save and self._check_early_stop(events_dir, out_path):
                break

        if self._is_distributed():
            dist.barrier()
        return history


__all__ = [
    "EpisodePool",
    "NPCOv2TrainConfig",
    "NPCOv2Trainer",
    "TrainStepMetrics",
    "TrainingEpisode",
]
