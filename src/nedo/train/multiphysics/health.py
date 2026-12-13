"""Count training signal across ranks without a collective per family."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

GRAD_EPS = 1e-12


@dataclass
class FamilySignal:
    # All fields are additive over ranks and time. Norms precede family reweighting.
    batches: int = 0
    invalid: int = 0
    zero: int = 0
    effective: int = 0
    norm_sum: float = 0.0
    residual_calls: int = 0
    residual_eligible: int = 0
    residual_active: int = 0
    residual_bypassed: int = 0
    backward_bypassed: int = 0

    def record(self, norm: float | None, contributes: bool, stats: Mapping[str, Any]) -> None:
        self.batches += 1
        if norm is None or not math.isfinite(norm):
            self.invalid += 1
        else:
            self.norm_sum += norm
            if norm <= GRAD_EPS:
                self.zero += 1
            elif contributes:
                self.effective += 1
        for key in ("residual_calls", "residual_eligible", "residual_active", "residual_bypassed", "backward_bypassed"):
            setattr(self, key, getattr(self, key) + int(stats.get(key, 0)))

    def report(self) -> dict[str, float | int | None]:
        valid = self.batches - self.invalid
        return {
            "rank_batches": int(self.batches),
            "grad_norm_mean": self.norm_sum / valid if valid else None,
            "grad_invalid": int(self.invalid),
            "grad_zero": int(self.zero),
            "grad_effective": int(self.effective),
            "grad_effective_rate": self.effective / self.batches if self.batches else None,
            "residual_calls": int(self.residual_calls),
            "residual_eligible": int(self.residual_eligible),
            "residual_active": int(self.residual_active),
            "residual_active_rate": self.residual_active / self.residual_calls if self.residual_calls else None,
            "residual_bypassed": int(self.residual_bypassed),
            "backward_bypassed": int(self.backward_bypassed),
        }


def reduce_signals(signals: dict[str, FamilySignal], device: torch.device) -> dict[str, dict]:
    """Only called at log boundaries, by every rank in the same family order."""
    if dist.is_initialized():
        counts = torch.tensor([list(vars(v).values()) for v in signals.values()], device=device, dtype=torch.float64)
        dist.all_reduce(counts)
        return {f: FamilySignal(*row).report() for f, row in zip(signals, counts.cpu().tolist(), strict=True)}
    return {f: signal.report() for f, signal in signals.items()}


class UpdateGuard:
    """Stop only for sustained global failures, never an isolated zero-gradient rank."""

    def __init__(self, patience: int, window: int = 100, max_skipped: float = 0.9):
        self.patience = patience
        self.streak = 0
        self.history: deque[bool] = deque(maxlen=window)
        self.max_skipped = max_skipped

    def observe(self, updated: bool) -> str | None:
        self.streak = 0 if updated else self.streak + 1
        self.history.append(not updated)
        if self.patience and self.streak >= self.patience:
            return "consecutive_no_updates"
        if (
            self.max_skipped
            and len(self.history) == self.history.maxlen
            and sum(self.history) >= self.max_skipped * len(self.history)
        ):
            return "excessive_skips"
        return None


def gradient_norm(params: Sequence[torch.Tensor]) -> float:
    """One scalar transfer covers both L2 measurement and finiteness."""
    gs = [p.grad for p in params if p.grad is not None]
    if not gs:
        return 0.0
    return float(torch.stack(torch._foreach_norm(gs, 2.0)).float().square().sum().sqrt())


def rank_consensus(local_ok: bool, has_signal: bool, stop: bool, device: torch.device) -> tuple[int, bool, bool]:
    """Piggyback the stop bit on the existing collective. Zero ranks retain their original weight."""
    if not dist.is_initialized():
        return int(local_ok), local_ok and has_signal, stop
    flags = torch.tensor([local_ok, local_ok and has_signal, stop], dtype=torch.int32, device=device)
    dist.all_reduce(flags)
    valid, active, stopping = flags.tolist()
    return valid, bool(active), bool(stopping)
