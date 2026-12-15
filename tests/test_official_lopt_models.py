"""CPU invariant tests for pure-neural official_lopt architectures."""

from __future__ import annotations

import math
from dataclasses import dataclass

import pytest
import torch
from research.official_lopt.models import (
    EquivOptMinimal,
    build_model,
    count_params,
)


@dataclass(frozen=True)
class _DummyGraph:
    neighbors: torch.Tensor
    row_ptr: torch.Tensor

    @classmethod
    def grid(cls, rows: int, cols: int) -> _DummyGraph:
        n = rows * cols
        src, dst = [], []
        for r in range(rows):
            for c in range(cols):
                i = r * cols + c
                src.append(i)
                dst.append(i)
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols:
                        src.append(nr * cols + nc)
                        dst.append(i)
        s = torch.tensor(src, dtype=torch.long)
        d = torch.tensor(dst, dtype=torch.long)
        order = d.argsort(stable=True)
        counts = torch.bincount(d, minlength=n)
        row_ptr = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
        return cls(s[order], row_ptr)

    def neighbor_mean(self, values: torch.Tensor) -> torch.Tensor:
        mean = torch.nn.functional.embedding_bag(
            self.neighbors, values.flatten(1).float(), self.row_ptr, mode="mean", include_last_offset=True
        )
        return mean.to(values.dtype).reshape_as(values)


def _join_graphs(graphs: list[_DummyGraph]) -> _DummyGraph:
    nbrs, rows = [], []
    v_off, e_off = 0, 0
    for g in graphs:
        nbrs.append(g.neighbors + v_off)
        rows.append(g.row_ptr[:-1] + e_off)
        v_off += len(g.row_ptr) - 1
        e_off += len(g.neighbors)
    rows.append(graphs[-1].row_ptr.new_full((1,), e_off))
    return _DummyGraph(torch.cat(nbrs), torch.cat(rows))


def _randomize_last_layers(model: torch.nn.Module, seed: int = 7) -> None:
    """Break zero-init on output heads so equivariance/parity tests check non-trivial outputs."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            if p.abs().max() == 0:
                p.normal_(0.0, 0.2, generator=gen)


def _random_o3_matrix(seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    m = torch.randn((3, 3), generator=gen)
    q, _ = torch.linalg.qr(m)
    if seed % 2 == 1:
        q[:, 0] *= -1.0  # test improper reflection too!
    return q


def test_report_excludes_crashed_and_exploded_scenes() -> None:
    """Verify report.py never includes crashed or edge-exploded scenes in paired geomeans."""
    from research.official_lopt.report import scene_health, summarize_paired

    ok_base = {
        "scene": "ballet",
        "family": "cloth",
        "iterations": 5,
        "status": "complete",
        "steps": 100,
        "total_steps": 100,
        "bad_edge_max": 0.0,
        "edge_max": 2.5,
        "body_max_depth_mm": 1.0,
        "ms_per_step": 3.0,
        "model": {"n_params": 100},
        "probe_summary": {"5": {"gm_rel_grad": 0.2, "monotone_rate": 1.0}},
    }
    ok_tet = {
        **ok_base,
        "scene": "teapot-random",
        "family": "tet",
        "iterations": 30,
        "probe_summary": {"30": {"gm_rel_grad": 0.5, "monotone_rate": 1.0}},
    }
    crashed_tet = {
        **ok_tet,
        "status": "failed",
        "steps": 30,
        "probe_summary": {"30": {"gm_rel_grad": 0.0005, "monotone_rate": 1.0}},
    }
    exploded_tet = {
        **ok_tet,
        "status": "complete",
        "bad_edge_max": 0.99,
        "edge_max": 9000.0,
        "probe_summary": {"30": {"gm_rel_grad": 0.001, "monotone_rate": 1.0}},
    }
    assert scene_health(ok_tet)[0] is True
    assert scene_health(crashed_tet)[0] is False
    assert scene_health(exploded_tet)[0] is False

    base = {"ballet": ok_base, "teapot-random": ok_tet}
    s_crash = summarize_paired("crashed", {"ballet": ok_base, "teapot-random": crashed_tet}, base)
    assert s_crash["healthy_pass"] == 1
    assert s_crash["paired_count"] == 1
    # Must reflect ONLY healthy `ballet` (0.2), NOT artificially dragged down by crashed 0.0005!
    assert abs(s_crash["all_defK"]["gm_rel_grad"] - 0.2) < 1e-6

    s_expl = summarize_paired("exploded", {"ballet": ok_base, "teapot-random": exploded_tet}, base)
    assert s_expl["healthy_pass"] == 1
    assert s_expl["bad_edge_max_all"] == pytest.approx(0.99)
    assert abs(s_expl["all_defK"]["gm_rel_grad"] - 0.2) < 1e-6


def test_extreme_radial_clip_and_backward_normalization(device) -> None:
    from research.official_lopt.models import _NormalizeBackward, _NormalizePackedBackward, _radial_soft_clip

    v = torch.full((1, 3), torch.finfo(torch.float32).max, device=device)
    torch.testing.assert_close(_radial_soft_clip(v), torch.full_like(v, 10 / math.sqrt(3)))
    z = torch.zeros_like(v, requires_grad=True)
    _radial_soft_clip(z).sum().backward()
    torch.testing.assert_close(z.grad, torch.ones_like(z))
    upstream = torch.cat([v, -v, torch.zeros_like(v), torch.full_like(v, 1e-30)])
    lengths = torch.tensor([2, 1, 1], device=device)
    ids = torch.tensor([0, 0, 1, 2], device=device)
    x = torch.zeros_like(upstream, requires_grad=True)
    _NormalizePackedBackward.apply(x, lengths, ids).backward(upstream)
    for i, sl in enumerate((slice(0, 2), slice(2, 3), slice(3, 4))):
        single = torch.zeros_like(upstream[sl][None], requires_grad=True)
        _NormalizeBackward.apply(single).backward(upstream[sl][None])
        torch.testing.assert_close(x.grad[sl], single.grad[0])
        assert x.grad[sl].norm().item() == pytest.approx(0 if i == 1 else 1, abs=2e-6)


@pytest.fixture
def history_type(monkeypatch):
    # Keep CPU tests independent of external NeDO installs. The replay suite
    # separately exercises History and the actual solver on the cluster.
    from research.domain_study.synthetic_tet import SyntheticHistory
    from research.official_lopt import models

    monkeypatch.setattr(models, "_make_history", SyntheticHistory)
    return SyntheticHistory


def test_history_extremes_single_packed_and_inference(device, history_type) -> None:
    History = history_type

    torch.manual_seed(231)
    net = EquivOptMinimal()
    _randomize_last_layers(net)
    net.to(device)
    cpu = _DummyGraph.grid(3, 4)
    graph = _DummyGraph(cpu.neighbors.to(device), cpu.row_ptr.to(device))
    pinned = torch.zeros(12, device=device, dtype=torch.bool)
    pinned[2] = True
    g = torch.zeros((1, 12, 3), device=device)
    lg = torch.full_like(g, 8.0)
    lu = torch.full_like(g, 1e-3)
    ls = torch.full((1, 1, 3), math.log(1e-3), device=device)
    with pytest.raises(ValueError, match="batch size 1"):
        net(gradient=g.expand(2, -1, -1), history=History(lg, lu, ls), pinned=pinned, graph=graph)
    for scale in (0.0, 1.0, 2e38):
        g.fill_(scale)
        lg.fill_(-max(scale, 8.0))
        update, history = net(gradient=g, history=History(lg, lu, ls), pinned=pinned, graph=graph)
        packed = net.forward_packed_raw(
            g[0],
            lg[0],
            lu[0],
            ls,
            pinned,
            torch.tensor([12], device=device),
            torch.zeros(12, dtype=torch.long, device=device),
            graph,
        )
        with torch.inference_mode():
            infer = net(gradient=g, history=History(lg, lu, ls), pinned=pinned, graph=graph)
        assert torch.isfinite(update).all() and not update[:, pinned].any()
        torch.testing.assert_close(update, packed[0][None], atol=1e-7, rtol=2e-5)
        torch.testing.assert_close(history.log_scale, packed[1])
        torch.testing.assert_close(infer[0], update)
        torch.testing.assert_close(infer[1].log_scale, history.log_scale)
        update.sum().backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())
        net.zero_grad(set_to_none=True)


def test_minimal_zero_start_packed_o3_and_backward(device, history_type) -> None:
    from research.official_lopt.acceptance import ENGINES
    from research.official_lopt.recipe import ARCHES

    History = history_type

    torch.manual_seed(103)
    arch = "equiv_minimal"
    net = build_model()
    assert isinstance(net, EquivOptMinimal)
    assert set(ENGINES) == set(ARCHES) == {"official", arch}
    assert type(net).__name__ == ENGINES[arch]
    assert count_params(net) == 11667
    assert not hasattr(net, "local_scale_head")
    net.to(device)
    graphs = [_DummyGraph.grid(3, 4), _DummyGraph.grid(2, 3)]
    graphs = [_DummyGraph(g.neighbors.to(device), g.row_ptr.to(device)) for g in graphs]
    joined = _join_graphs(graphs)
    sizes = torch.tensor([12, 6], device=device)
    ids = torch.arange(2, device=device).repeat_interleave(sizes)
    pinned = torch.arange(18, device=device) % 7 == 0
    grad = torch.randn(18, 3, device=device) * 1e-4
    grad[pinned] = 1e25
    empty = torch.zeros_like(grad)
    logs = torch.full((2, 1, 3), math.log(1e-4), device=device)
    up, ls, raw = net.forward_packed_raw(grad, empty, empty, logs, pinned, sizes, ids, joined)
    assert not up[pinned].any() and not raw[pinned].any()
    assert not up.any()
    torch.testing.assert_close(ls, logs)
    (up * raw).sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    assert net.coeff_head[-1].weight.grad.norm() > 0

    with torch.no_grad():
        net.coeff_head[-1].weight.normal_(0, 0.05)
        net.scale_head[-1].weight.normal_(0, 0.05)
        net.blocks[0].vec_gate[-1].weight.normal_(0, 0.03)
        h, u = torch.randn_like(grad) * 1e-4, torch.randn_like(grad) * 1e-5
        logs[1] += 0.3
        up, ls, raw = net.forward_packed_raw(grad, h, u, logs, pinned, sizes, ids, joined)
        assert not up[pinned].any() and up.norm() > 0
        assert torch.equal(ls, ls[:, :, :1].expand_as(ls))
        for i, graph in enumerate(graphs):
            mask = ids == i
            hist = History(h[mask][None], u[mask][None], logs[i : i + 1])
            delta, next_hist = net(gradient=grad[mask][None], history=hist, pinned=pinned[mask], graph=graph)
            torch.testing.assert_close(delta[0], up[mask], atol=1e-9, rtol=2e-4)
            torch.testing.assert_close(next_hist.log_scale, ls[i : i + 1])
            assert next_hist.log_scale.is_contiguous()
            if device.type == "cuda":
                import warp as wp

                view = wp.from_torch(next_hist.log_scale.reshape(-1, 3), dtype=wp.vec3, requires_grad=False)
                assert view.shape == (1,)
            torch.testing.assert_close(next_hist.last_gradient[0], raw[mask])
            torch.testing.assert_close(next_hist.last_update[0], up[mask], atol=1e-9, rtol=2e-4)
        for seed in [4, 5]:
            q = _random_o3_matrix(seed).to(device)
            rotated, rls, _ = net.forward_packed_raw(grad @ q, h @ q, u @ q, logs, pinned, sizes, ids, joined)
            torch.testing.assert_close(rotated, up @ q, atol=2e-9, rtol=3e-4)
            torch.testing.assert_close(rls, ls)
        silent, sls, _ = net.forward_packed_raw(empty, h * 1e34, u, logs, ids == 0, sizes, ids, joined)
        assert torch.isfinite(silent).all() and torch.isfinite(sls).all() and not silent[:12].any()


def test_minimal_preserves_output_amplitude(history_type) -> None:
    from research.domain_study.synthetic_tet import make_initial_history

    graph = _DummyGraph.grid(3, 4)
    grad = torch.full((1, 12, 3), 1e-4)
    pinned = torch.zeros(12, dtype=torch.bool)
    net = build_model("equiv_minimal")
    hist = make_initial_history(grad[0], net.initial_scale)
    with torch.no_grad():
        net.coeff_head[-1].bias.fill_(1e-5)
        args = dict(gradient=grad, pinned=pinned, graph=graph, history=hist)
        base, _ = net(**args)
        assert 0 < base.norm() < 1e-6
        net.coeff_head[-1].bias.mul_(2.0)
        torch.testing.assert_close(net(**args)[0], 2 * base, atol=1e-12, rtol=1e-5)


@pytest.mark.parametrize(
    "arch", ["equiv_v5", "equiv_v5_feedback_response_level", "equiv_minimal_rms", "equiv_minimal_skip"]
)
def test_retired_architectures_cannot_silently_load(arch):
    with pytest.raises(ValueError, match="unsupported architecture"):
        build_model(arch)


@pytest.mark.cuda
@torch.inference_mode()
def test_minimal_replays_packed_updates_in_official_history(cuda_device) -> None:
    from research.official_lopt.eval_official import OFFICIAL_ROOT, _ensure_official_import

    if not OFFICIAL_ROOT.is_dir():
        pytest.skip("official history is provisioned on the cluster")
    _ensure_official_import()
    from nedo.nn.network import MeshGraph

    torch.manual_seed(709)
    net = build_model("equiv_minimal").to(cuda_device).eval()
    for p in net.coeff_head[-1].parameters():
        p.normal_(0.0, 0.25)
    grid = _DummyGraph.grid(3, 4)
    graph = MeshGraph(grid.neighbors.to(cuda_device), grid.row_ptr.to(cuda_device))
    grad = torch.linspace(-1, 1, 36, device=cuda_device).view(1, 12, 3)
    pinned = torch.arange(12, device=cuda_device) == 0
    lengths = torch.tensor([12], device=cuda_device)
    ids = torch.zeros(12, dtype=torch.long, device=cuda_device)
    history = net.initial_history(torch.zeros_like(grad))
    for _ in range(3):
        packed, scale, _ = net.forward_packed_raw(
            grad[0], history.last_gradient[0], history.last_update[0], history.log_scale, pinned, lengths, ids, graph
        )
        update, history = net(gradient=grad, history=history, graph=graph, pinned=pinned)
        assert update.count_nonzero() and not update[:, pinned].any() and update.isfinite().all()
        assert history.log_scale.is_contiguous()
        torch.testing.assert_close(update[0], packed, rtol=3e-4, atol=2e-9)
        torch.testing.assert_close(history.log_scale, scale)
