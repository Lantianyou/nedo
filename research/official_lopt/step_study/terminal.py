"""A bounded, mesh-wise learned multiplier for the final optimizer call."""

from __future__ import annotations

import torch
from torch import nn


class TerminalHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(5))

    @staticmethod
    def features(raw, previous, applied, proposal, lengths=None):
        g, h, u, p = (v.double() for v in (raw, previous, applied, proposal))
        stats = torch.stack([v.sum(-1) for v in (g * g, h * h, u * u, p * p, u * p, g * p)], -1)
        if lengths is None:
            sums = stats.sum(0, keepdim=True)
        else:
            sums = torch.segment_reduce(stats, "sum", lengths=lengths, unsafe=True)
        g2, h2, u2, p2 = sums[:, :4].clamp_min(1e-100).unbind(-1)
        gu = (g2.log() - h2.log()) * 0.5
        pu = (p2.log() - u2.log()) * 0.5
        inputs = torch.stack(
            (sums[:, 4] / (u2 * p2).sqrt(), sums[:, 5] / (g2 * p2).sqrt(), gu.tanh(), pu.tanh(), torch.ones_like(gu)),
            -1,
        )
        return inputs.to(raw)

    def forward(self, inputs):
        return (0.5 + 0.5 * (inputs @ self.weight).sigmoid())[:, None]
