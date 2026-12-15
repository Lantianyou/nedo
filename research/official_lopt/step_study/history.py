"""A trainable O(3)-invariant history head for an unmodified minimal checkpoint."""

from __future__ import annotations

import torch
from research.official_lopt.models import MIN_LOG_SCALE, EquivOptMinimal
from torch import nn


class HistoryHead(nn.Module):
    """Learn when to undo part of the applied displacement and how much to retain."""

    def __init__(self):
        super().__init__()
        # Conservative prior: small gate at comparable gradient magnitudes.
        self.affine = nn.Parameter(torch.tensor([[4.0, 1.0, -8.0], [-1.0, 0.0, 0.0]]))

    @staticmethod
    def features(raw, last_gradient, applied, lengths=None):
        # Reduce in double so squaring an extreme but finite FP32 input is safe.
        g, h, u = raw.double(), last_gradient.double(), applied.double()
        stats = torch.stack([v.sum(-1) for v in (g * g, h * h, u * u, g * u)], -1)
        if lengths is None:
            sums = stats.sum(0, keepdim=True)
        else:
            sums = torch.segment_reduce(stats, "sum", lengths=lengths, unsafe=True)
        valid = (sums[:, :3] > 0).all(-1, keepdim=True)
        g2, h2, u2 = sums[:, :3].clamp_min(1e-100).unbind(-1)
        growth = 0.5 * (g2.log() - h2.log())
        cosine = sums[:, 3] / (g2 * u2).sqrt()
        return torch.stack((growth, cosine, torch.ones_like(growth)), -1).to(raw), valid

    def forward(self, features, valid, proposal, applied, scale, previous, ids=None, *, write_scale=True):
        logits = features @ self.affine.T
        gate = torch.where(valid, logits[:, :1].sigmoid(), 0.0)
        retract = logits[:, 1:].neg().sigmoid()
        mix = torch.cat((gate, retract), -1)
        weight, undo = (mix if ids is None else mix[ids]).chunk(2, -1)
        update = torch.lerp(proposal, -undo * applied, weight)
        if write_scale:
            target = (previous + torch.nn.functional.logsigmoid(logits[:, 1:])[:, None]).clamp_min(MIN_LOG_SCALE)
            scale = torch.lerp(scale, target, gate[:, None])
        return update, scale


class HistoryMinimal(EquivOptMinimal):
    """Six additional parameters. No matching or modifications of base checkpoint metadata."""

    def __init__(self, base: EquivOptMinimal):
        super().__init__()
        self.load_state_dict(base.state_dict(), strict=True)
        self.requires_grad_(False)
        self.head = HistoryHead()
        self.write_scale = True
        self.enabled = True
        self.to(next(base.parameters()).device).eval()

    def _step(
        self, gradient, last_gradient, last_update, previous_log_scale, pinned, graph, lengths=None, node_ids=None
    ):
        proposal, scale, raw = super()._step(
            gradient, last_gradient, last_update, previous_log_scale, pinned, graph, lengths, node_ids
        )
        if not self.enabled:
            return proposal, scale, raw
        applied = last_update.masked_fill(pinned[:, None], 0)
        x, valid = self.head.features(raw, last_gradient.masked_fill(pinned[:, None], 0), applied, lengths)
        update, scale = self.head(
            x, valid, proposal, applied, scale, previous_log_scale, node_ids, write_scale=self.write_scale
        )
        return update, scale, raw
