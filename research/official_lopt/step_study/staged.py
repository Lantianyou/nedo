"""Explicit solve-boundary API. The caller selects the phase before each optimizer call."""

from __future__ import annotations

import json
from pathlib import Path

from research.official_lopt.step_study.history import HistoryMinimal
from research.official_lopt.step_study.terminal import TerminalHead


class StagedMinimal(HistoryMinimal):
    """Use with a host-driven solver or separate CUDA graph captures per phase."""

    def __init__(self, base):
        super().__init__(base)
        self.terminal = TerminalHead().to(self.head.affine.device)
        config = json.loads(Path(__file__).with_name("staged_weights.json").read_text())
        self.requires_grad_(False)
        self.head.affine.copy_(self.head.affine.new_tensor(config["history"]))
        self.terminal.weight.copy_(self.head.affine.new_tensor(config["terminal"]))
        self.register_buffer("constant_factor", 0.5 + 0.5 * self.head.affine.new_tensor(config["constant"]).sigmoid())
        self.enabled = False
        self.finish = self.constant = False
        self.eval()

    def select_step(self, iteration: int, budget: int, *, cold: bool, arm: str = "both") -> None:
        """Zero-based step, and history availability *before* preparing this solve."""
        if not 0 <= iteration < budget or arm not in {"base", "repeat", "cold", "terminal", "constant", "both"}:
            raise ValueError("invalid iteration, budget or study arm")
        self.enabled = cold and iteration == 1 and 3 <= budget <= 15 and arm in {"cold", "both"}
        self.finish = iteration == budget - 1 and budget >= 2 and arm in {"terminal", "both", "constant"}
        self.constant = arm == "constant"

    def _step(
        self, gradient, last_gradient, last_update, previous_log_scale, pinned, graph, lengths=None, node_ids=None
    ):
        proposal, scale, raw = super()._step(
            gradient, last_gradient, last_update, previous_log_scale, pinned, graph, lengths, node_ids
        )
        if self.finish:
            if self.constant:
                factor = self.constant_factor
            else:
                mask = pinned[:, None]
                features = self.terminal.features(
                    raw, last_gradient.masked_fill(mask, 0), last_update.masked_fill(mask, 0), proposal, lengths
                )
                factor = self.terminal(features)
                if node_ids is not None:
                    factor = factor[node_ids]
            proposal = proposal * factor
        return proposal, scale, raw
