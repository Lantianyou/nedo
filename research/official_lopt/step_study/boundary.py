"""Opt-in frozen research candidate. Explicitly select each zero-based solver step."""

from __future__ import annotations

from research.official_lopt.step_study.staged import StagedMinimal


class BoundaryMinimal(StagedMinimal):
    """Use the final multiplier only on budgets of at least ten updates."""

    def select_step(self, iteration: int, budget: int, *, cold: bool, arm: str = "both") -> None:
        super().select_step(iteration, budget, cold=cold, arm=arm)
        self.finish = self.finish and budget >= 10
