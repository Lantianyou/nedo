"""History correction must preserve the original optimizer's symmetry and state contract."""

import math

import pytest
import torch
from research.domain_study.synthetic_tet import SimpleMeshGraph, SyntheticHistory, join_simple_graphs
from research.official_lopt import models
from research.official_lopt.step_study.history import HistoryHead, HistoryMinimal


@pytest.mark.cuda
def test_history_head_for_packed_meshes(monkeypatch):
    monkeypatch.setattr(models, "_make_history", SyntheticHistory)
    torch.manual_seed(3909)
    device = torch.device("cuda")
    base = models.EquivOptMinimal().to(device)
    with torch.no_grad():
        base.coeff_head[-1].weight.normal_(0, 0.1)
    net = HistoryMinimal(base)
    assert models.count_params(net) == 11673
    assert sum(p.numel() for p in net.parameters() if p.requires_grad) == 6

    def cycle(n):
        vertex = torch.arange(n, device=device)
        return SimpleMeshGraph.build(torch.stack([vertex, vertex.roll(1)]), n)

    graphs = [cycle(9), cycle(13)]
    joined = join_simple_graphs(graphs)
    lengths = torch.tensor([9, 13], device=device)
    ids = torch.arange(2, device=device).repeat_interleave(lengths)
    pinned = torch.arange(22, device=device) % 5 == 0
    grad = torch.randn(22, 3, device=device)
    last = torch.randn_like(grad) / 8
    applied = torch.randn_like(grad) * 1e-4
    scale = torch.full((2, 1, 3), math.log(1e-4), device=device)
    args = (scale, pinned, lengths, ids, joined)
    cold = (grad, last * 0, applied * 0, *args)
    for x, y in zip(net.forward_packed_raw(*cold), base.forward_packed_raw(*cold), strict=True):
        torch.testing.assert_close(x, y, atol=1e-9, rtol=1e-4)
    update, log_scale, raw = net.forward_packed_raw(grad, last, applied, *args)
    assert not update[pinned].any() and not raw[pinned].any()
    assert (log_scale >= models.MIN_LOG_SCALE).all()
    assert (log_scale[:, :, :1] == log_scale).all()
    (update.square().sum() + log_scale.mean()).backward()
    assert torch.isfinite(net.head.affine.grad).all() and net.head.affine.grad.count_nonzero() == 6
    assert all(p.grad is None for p in base.parameters())
    for i, graph in enumerate(graphs):
        select = ids == i
        history = SyntheticHistory(last[select][None], applied[select][None], scale[i : i + 1])
        u, h = net(gradient=grad[select][None], history=history, pinned=pinned[select], graph=graph)
        assert h.log_scale.is_contiguous()
        torch.testing.assert_close(h.last_update, u)
        torch.testing.assert_close(update[select], u[0], rtol=3e-4, atol=2e-9)
        torch.testing.assert_close(log_scale[i : i + 1], h.log_scale)
    q = torch.linalg.qr(torch.randn(3, 3, device=device)).Q
    for rotation in (q, -q):
        rotated, logs, _ = net.forward_packed_raw(
            (grad @ rotation) * 17, (last @ rotation) * 17, applied @ rotation, *args
        )
        torch.testing.assert_close(rotated, update @ rotation, atol=2e-9, rtol=3e-4)
        torch.testing.assert_close(logs, log_scale)


@pytest.mark.cuda
def test_history_head_zero_and_extreme_inputs():
    g = torch.full((6, 3), torch.finfo(torch.float32).max, device="cuda")
    z = torch.zeros_like(g)
    head = HistoryHead().cuda()
    proposal = torch.full_like(g, 0.01)
    scale = torch.full((1, 1, 3), -10.0, device="cuda")
    for inputs in [(z, g, g), (g, z, g), (g, g, z), (g, g, g), (g, g * 1e-38, proposal)]:
        x, valid = head.features(*inputs)
        update, log_scale = head(x, valid, proposal, inputs[-1], scale, scale)
        assert x.isfinite().all() and update.isfinite().all() and log_scale.isfinite().all()
        assert (log_scale >= models.MIN_LOG_SCALE).all()
        if not valid.item():
            assert torch.equal(update, proposal) and torch.equal(log_scale, scale)


@pytest.mark.cuda
@torch.inference_mode()
def test_staged_schedule_and_unchanged_history():
    from research.official_lopt.step_study.staged import StagedMinimal

    torch.manual_seed(231)
    base = models.EquivOptMinimal().cuda().eval()
    with torch.no_grad():
        base.coeff_head[-1].weight.normal_(0, 0.1)
    net = StagedMinimal(base)
    for budget, cold in [(1, True), (2, True), (5, True), (15, False), (15, True), (30, True)]:
        for i in range(budget):
            net.select_step(i, budget, cold=cold)
            assert net.enabled == (cold and 3 <= budget <= 15 and i == 1)
            assert net.finish == (i == budget - 1 and budget >= 2)
    with pytest.raises(ValueError):
        net.select_step(5, 5, cold=True)
    assert models.count_params(net) == 11678
    vertex = torch.arange(12, device="cuda")
    graph = SimpleMeshGraph.build(torch.stack([vertex, vertex.roll(1)]), 12)
    pinned = vertex % 4 == 0
    g = torch.randn(12, 3, device="cuda")
    last = torch.randn_like(g) * 1e-4
    u = torch.randn_like(g) * 1e-4
    log_scale = torch.full((1, 1, 3), math.log(1e-4), device="cuda")
    args = (log_scale, pinned, graph)
    proposal, logs, raw = base._step(g, last, u, *args)
    net.select_step(1, 15, cold=False)
    assert torch.equal(net._step(g, last, u, *args)[0], proposal)
    net.select_step(1, 15, cold=True)
    corrected, smaller, _ = net._step(g, last, u, *args)
    assert (smaller < logs).all() and not torch.equal(proposal, corrected)
    net.select_step(14, 15, cold=False)
    end, scale, grad = net._step(g, last, u, *args)
    assert torch.equal(grad, raw) and torch.equal(logs, scale)
    assert not end[pinned].any()
    ratio = end.norm() / proposal.norm()
    assert 0.5 < ratio < 1
    torch.testing.assert_close(end, proposal * ratio, rtol=2e-5, atol=1e-10)
    q = -torch.linalg.qr(torch.randn(3, 3, device="cuda")).Q
    rotated = net._step(10 * g @ q, 10 * last @ q, u @ q, *args)[0]
    torch.testing.assert_close(rotated, end @ q, rtol=3e-4, atol=2e-9)
    packed = net.forward_packed_raw(g, last, u, log_scale, pinned, torch.tensor([12], device="cuda"), vertex * 0, graph)
    torch.testing.assert_close(packed[0], end, rtol=3e-4, atol=2e-9)


def test_study_partitions_and_counts():
    from research.official_lopt.step_study import confirm_readout as c
    from research.official_lopt.step_study.history_readout import interval

    assert len(c.KEYS | c.SHORT | set(c.SPARSE)) == 33
    for size in (6, 9, 18):
        assert interval([0.75] * size) == pytest.approx({"lower": 0.75, "upper": 0.75})
    for name, count in (("history", 6), ("confirm", 36), ("staged", 45), ("boundary", 81)):
        manifest = c.read(c.HERE / f"{name}.json")
        assert len({tuple(p["args"]) for p in manifest["points"]}) == len(manifest["points"]) == count


def test_staged_rollout_never_runs_old_diagnostics(monkeypatch):
    from research.official_lopt.step_study import staged_eval

    def rollout(scene, solver, dt, states, tag, total):
        assert tag == "base"
        yield dict(a=1, b=1, arm=tag)

    monkeypatch.setattr(staged_eval.run, "rollout", rollout)
    for arm in staged_eval.ARMS:
        assert list(staged_eval.live(None, None, None, None, None, arm, 1)) == [dict(a=1, b=1, arm=arm)]


@pytest.mark.cuda
@torch.inference_mode()
def test_budget_boundaries():
    from research.official_lopt.step_study.boundary import BoundaryMinimal

    net = BoundaryMinimal(models.EquivOptMinimal().cuda().eval())
    for k in (1, 2, 3, 5, 9, 10, 15, 16, 30):
        for cold in (False, True):
            for step in range(k):
                net.select_step(step, k, cold=cold)
                assert net.enabled == (cold and 3 <= k <= 15 and step == 1)
                assert net.finish == (k >= 10 and step == k - 1)
