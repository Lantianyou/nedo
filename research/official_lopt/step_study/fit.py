"""Train on fresh procedural solids only. No evaluation scenes or teacher labels."""

from __future__ import annotations

import torch
from research.domain_study import synthetic_tet as tet


@torch.no_grad()
def prepare(net, rng, start, size=32):
    device = next(net.parameters()).device
    group = [tet.generate_synthetic_tet_episode(rng, i, device) for i in range(start, start + size)]
    for ep in group[::2]:
        # Vary proximity to equilibrium independently of modulus and mass.
        eps = 10 ** (-8 + 5 * torch.rand((), generator=rng).item())
        dx = torch.randn(ep.rest.shape, generator=rng, dtype=torch.float64).to(device) * eps
        ep.candidate = (ep.rest + dx).float()
        ep.pin_targets = ep.candidate.clone()
        ep.inertial = ep.rest
        ep.gravity_vec = torch.zeros_like(ep.rest)
    (
        _,
        lengths,
        ids,
        tet_ids,
        pos,
        rest,
        tets,
        dm,
        vol,
        mu,
        lam,
        mass,
        dt2,
        gravity,
        inertial,
        pinned,
        targets,
        h,
        u,
        scale,
        graph,
    ) = tet._pack_synthetic_batch(group)

    def gradient(x):
        _, grad = tet.snh_tet_energy_and_grad(
            x, tets, dm, vol, mu, lam, mass, dt2, inertial, gravity, rest, tet_ids, ids, size
        )
        return grad.masked_fill(pinned[:, None], 0)

    def norm(g):
        return torch.segment_reduce(g.square().sum(-1), "sum", lengths=lengths, unsafe=True).clamp_min(1e-60).sqrt()

    g0 = gradient(pos).float()
    step, s1, raw = net.forward_packed_raw(g0, h, u, scale, pinned, lengths, ids, graph)
    x1 = torch.where(pinned[:, None], targets, pos + step)
    applied = (x1 - pos).masked_fill(pinned[:, None], 0)
    g1 = gradient(x1).float()
    proposal, s2, _ = net.forward_packed_raw(g1, raw, applied, s1, pinned, lengths, ids, graph)
    features, valid = net.head.features(g1, raw, applied, lengths)
    baseline = norm(gradient(x1 + proposal))

    def objective():
        delta, _ = net.head(features, valid, proposal, applied, s2, s1, ids, write_scale=False)
        return (norm(gradient(x1 + delta)) / baseline).log()

    return objective


def fit(net):
    net.enabled = False
    train = tet.make_synthetic_generator(910621, "history-training")
    test = tet.make_synthetic_generator(910627, "history-validation")
    batches = [prepare(net, train, i) for i in range(0, 512, 32)]
    valid = [prepare(net, test, i) for i in range(0, 256, 32)]

    @torch.no_grad()
    def scores():
        return torch.cat([fn() for fn in valid]).tolist()

    init = net.head.affine.detach().clone()
    before = scores()
    optimizer = torch.optim.Adam(net.head.parameters(), lr=0.035)
    losses = []
    for i in range(128):
        optimizer.zero_grad(set_to_none=True)
        loss = batches[i % len(batches)]().mean()
        loss.backward()
        optimizer.step()
        losses.append(loss.detach())
    learned = net.head.affine.detach().clone()
    net.enabled = True
    return (
        init,
        learned,
        dict(
            init=init.tolist(),
            learned=learned.tolist(),
            before=before,
            after=scores(),
            losses=torch.stack(losses).tolist(),
        ),
    )
