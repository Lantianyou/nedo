"""CPU invariant tests for pure-neural official_lopt architectures."""
from __future__ import annotations

import math
from dataclasses import dataclass

import pytest
import torch
from research.official_lopt.models import (
    EquivMultiHopOpt,
    EquivOptV2,
    EquivOptV3,
    EquivOptV4,
    EquivOptV5,
    EquivOptV5Feedback,
    EquivOptV5FeedbackResponse,
    EquivOptV5FeedbackResponseLevel,
    EquivOptV5FeedbackResponseLevelAdaptiveGain,
    EquivOptV5FeedbackResponseLevelSlowGain,
    EquivOptV5FeedbackResponseLevelZero,
    EquivOptV5FeedbackResponseZero,
    EquivOptV5Gated,
    EquivOptV5Plain,
    EquivVectorScalarOpt,
    LocalScaleGlobalGNN,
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


@pytest.mark.parametrize(
    "factory",
    [
        lambda: EquivVectorScalarOpt(width=32, n_vecs=6, depth=2),
        lambda: EquivMultiHopOpt(width=32, n_vecs=6, depth=2),
        lambda: EquivOptV2(width=32, n_vecs=6, depth=1, two_hop=False, local_scale_mode="centered"),
        lambda: EquivOptV2(width=32, n_vecs=6, depth=2, two_hop=True, local_scale_mode="damped"),
        lambda: EquivOptV2(width=32, n_vecs=6, depth=2, two_hop=True, local_scale_mode="none"),
        lambda: EquivOptV3(width=32, n_vecs=6, depth=1, two_hop=False, local_scale_mode="damped"),
        lambda: EquivOptV3(width=32, n_vecs=6, depth=2, two_hop=True, local_scale_mode="centered"),
        lambda: EquivOptV4(width=32, n_vecs=6, depth=1, two_hop=False, local_scale_mode="damped"),
        lambda: EquivOptV4(width=32, n_vecs=6, depth=2, two_hop=True, local_scale_mode="none"),
    ],
)
def test_exact_o3_equivariance(factory) -> None:
    torch.manual_seed(11)
    net = factory()
    _randomize_last_layers(net, seed=13)
    net.eval()

    g = _DummyGraph.grid(4, 4)
    n = 16
    grad = torch.randn(n, 3)
    last_g = torch.randn(n, 3)
    last_u = torch.randn(n, 3) * 1e-3
    log_scale = torch.full((1, 1, 3), math.log(1e-3))
    pinned = torch.zeros(n, dtype=torch.bool)
    pinned[0] = True
    lengths = torch.tensor([n], dtype=torch.long)
    node_ids = torch.zeros(n, dtype=torch.long)

    u_ref, ls_ref, _ = net.forward_packed_raw(grad, last_g, last_u, log_scale, pinned, lengths, node_ids, g)
    assert float(u_ref.detach().abs().max()) > 1e-7

    for seed in (1, 2, 3):
        rot = _random_o3_matrix(seed)
        u_rot, ls_rot, _ = net.forward_packed_raw(
            grad @ rot.T, last_g @ rot.T, last_u @ rot.T, log_scale, pinned, lengths, node_ids, g
        )
        expected = u_ref @ rot.T
        rel_err = float((u_rot - expected).detach().norm() / expected.detach().norm().clamp_min(1e-12))
        assert rel_err < 1e-5, f"{type(net).__name__} O(3) rel_err={rel_err}"
        assert float((ls_rot - ls_ref).detach().abs().max()) < 1e-5


@pytest.mark.parametrize(
    "factory",
    [
        lambda: LocalScaleGlobalGNN(width=32, depth=2),
        lambda: EquivVectorScalarOpt(width=32, n_vecs=6, depth=2),
        lambda: EquivMultiHopOpt(width=32, n_vecs=6, depth=2),
        lambda: EquivOptV2(width=32, n_vecs=6, depth=1, two_hop=False, local_scale_mode="centered"),
        lambda: EquivOptV2(width=32, n_vecs=6, depth=2, two_hop=True, local_scale_mode="damped"),
        lambda: EquivOptV2(width=32, n_vecs=6, depth=2, two_hop=True, local_scale_mode="none"),
        lambda: EquivOptV3(width=32, n_vecs=6, depth=1, two_hop=False, local_scale_mode="damped"),
        lambda: EquivOptV3(width=32, n_vecs=6, depth=2, two_hop=True, local_scale_mode="centered"),
        lambda: EquivOptV4(width=32, n_vecs=6, depth=1, two_hop=False, local_scale_mode="damped"),
        lambda: EquivOptV4(width=32, n_vecs=6, depth=2, two_hop=True, local_scale_mode="none"),
    ],
)
def test_gradient_scale_invariance_and_packed_parity_and_grads(factory) -> None:
    torch.manual_seed(21)
    net = factory()
    _randomize_last_layers(net, seed=23)

    g1 = _DummyGraph.grid(3, 4)
    g2 = _DummyGraph.grid(4, 3)
    g_pack = _join_graphs([g1, g2])
    n1, n2 = 12, 12

    grad1, grad2 = torch.randn(n1, 3), torch.randn(n2, 3)
    lg1, lg2 = torch.randn(n1, 3), torch.randn(n2, 3)
    lu1, lu2 = torch.randn(n1, 3) * 1e-3, torch.randn(n2, 3) * 1e-3
    ls1 = torch.full((1, 1, 3), math.log(1e-3))
    ls2 = torch.full((1, 1, 3), math.log(2e-3))
    pin1 = torch.zeros(n1, dtype=torch.bool)
    pin1[0] = True
    pin2 = torch.zeros(n2, dtype=torch.bool)
    pin2[2] = True

    lengths = torch.tensor([n1, n2], dtype=torch.long)
    node_ids = torch.cat([torch.zeros(n1, dtype=torch.long), torch.ones(n2, dtype=torch.long)])

    # 1. Scale invariance: multiplying g and last_g by 1000 leaves update unchanged
    u_a, ls_a, _ = net.forward_packed_raw(
        grad1, lg1, lu1, ls1, pin1, torch.tensor([n1]), torch.zeros(n1, dtype=torch.long), g1
    )
    u_b, ls_b, _ = net.forward_packed_raw(
        grad1 * 1000.0, lg1 * 1000.0, lu1, ls1, pin1, torch.tensor([n1]), torch.zeros(n1, dtype=torch.long), g1
    )
    assert float((u_a - u_b).abs().max()) < 1e-6
    assert float((ls_a - ls_b).abs().max()) < 1e-6

    # 2. Packed batch parity vs single-mesh evaluation
    u_p, ls_p, _ = net.forward_packed_raw(
        torch.cat([grad1, grad2]),
        torch.cat([lg1, lg2]),
        torch.cat([lu1, lu2]),
        torch.cat([ls1, ls2]),
        torch.cat([pin1, pin2]),
        lengths,
        node_ids,
        g_pack,
    )
    u_2, ls_2, _ = net.forward_packed_raw(
        grad2, lg2, lu2, ls2, pin2, torch.tensor([n2]), torch.zeros(n2, dtype=torch.long), g2
    )
    assert float((u_p[:n1] - u_a).abs().max()) < 1e-5
    assert float((u_p[n1:] - u_2).abs().max()) < 1e-5
    assert float((ls_p[0:1] - ls_a).abs().max()) < 1e-5
    assert float((ls_p[1:2] - ls_2).abs().max()) < 1e-5

    # 3. Finite non-zero gradients on backward
    loss = (u_p.square().sum()) + 0.1 * (ls_p.square().sum())
    loss.backward()
    grads = [p.grad for p in net.parameters() if p.requires_grad]
    assert all(gr is not None and bool(torch.isfinite(gr).all()) for gr in grads)
    assert sum(1 for gr in grads if float(gr.abs().max()) > 0.0) >= len(grads) - 1
    assert count_params(net) > 0


def test_equiv_v3_overflow_immunity_at_extreme_gradient() -> None:
    """Verify EquivOptV3 stays strictly finite even when a vertex gradient hits 1e30."""
    torch.manual_seed(42)
    net = EquivOptV3(width=32, n_vecs=6, depth=2, two_hop=True, local_scale_mode="damped").eval()
    _randomize_last_layers(net, seed=43)
    g = _DummyGraph.grid(4, 4)
    n = 16
    grad = torch.randn(n, 3)
    grad[5] *= 1e30  # extreme inverted-tet gradient spike
    last_g = torch.randn(n, 3) * 1e5
    last_u = torch.randn(n, 3) * 1e-2
    ls = torch.full((1, 1, 3), math.log(1e-2))
    pinned = torch.zeros(n, dtype=torch.bool)
    u, next_ls, _ = net.forward_packed_raw(
        grad, last_g, last_u, ls, pinned, torch.tensor([n]), torch.zeros(n, dtype=torch.long), g
    )
    assert bool(torch.isfinite(u).all())
    assert bool(torch.isfinite(next_ls).all())


def test_zero_init_has_nonzero_step0_gradients() -> None:
    """Verify actual step-0 zero-initialized EquivOptV3 receives non-zero finite gradients."""
    torch.manual_seed(99)
    net = EquivOptV3(width=32, n_vecs=6, depth=2, two_hop=True, local_scale_mode="damped").train()
    g = _DummyGraph.grid(4, 4)
    n = 16
    grad = torch.randn(n, 3)
    last_g = torch.zeros(n, 3)
    last_u = torch.zeros(n, 3)
    ls = torch.full((1, 1, 3), math.log(1e-4))
    pinned = torch.zeros(n, dtype=torch.bool)
    u, _, _ = net.forward_packed_raw(
        grad, last_g, last_u, ls, pinned, torch.tensor([n]), torch.zeros(n, dtype=torch.long), g
    )
    # Simulate energy backward: linear proxy g^T u
    loss = (grad * u).sum()
    loss.backward()
    cw_grad = net.coeff_head[-1].weight.grad
    assert cw_grad is not None and bool(torch.isfinite(cw_grad).all())
    assert float(cw_grad.abs().max()) > 1e-6, "Zero-init coeff_head received dead zero gradient!"


def test_equiv_v4_post_rms_equivariance_and_packed_parity() -> None:
    """Verify EquivOptV4(post_rms=True) preserves exact O(3) equivariance and packed parity."""
    torch.manual_seed(7)
    net = EquivOptV4(width=24, n_vecs=6, depth=1, two_hop=False, local_scale_mode="damped", post_rms=True).eval()
    _randomize_last_layers(net, seed=8)
    g = _DummyGraph.grid(4, 4)
    n = 16
    grad = torch.randn(n, 3) * 3.0
    last_g = torch.randn(n, 3)
    last_u = torch.randn(n, 3) * 1e-3
    ls = torch.full((1, 1, 3), -4.0)
    pinned = torch.zeros(n, dtype=torch.bool)
    pinned[0] = True
    lengths = torch.tensor([n])
    node_ids = torch.zeros(n, dtype=torch.long)

    u_p, ls_p, _ = net.forward_packed_raw(grad, last_g, last_u, ls, pinned, lengths, node_ids, g)
    q = _random_o3_matrix(seed=19)
    u_r, ls_r, _ = net.forward_packed_raw(grad @ q.T, last_g @ q.T, last_u @ q.T, ls, pinned, lengths, node_ids, g)
    assert float((u_r - (u_p @ q.T)).abs().max()) < 1e-5
    assert float((ls_r - ls_p).abs().max()) < 1e-5


@pytest.mark.parametrize(
    "cls",
    [
        EquivOptV5,
        EquivOptV5Plain,
        EquivOptV5Gated,
        EquivOptV5Feedback,
        EquivOptV5FeedbackResponseZero,
        EquivOptV5FeedbackResponse,
        EquivOptV5FeedbackResponseLevelZero,
        EquivOptV5FeedbackResponseLevel,
    ],
)
def test_equiv_v5_equivariance_overflow_and_step0_grads(cls) -> None:
    """Verify EquivOptV5 exact O(3) equivariance, 1e30 overflow immunity, and step-0 gradients."""
    torch.manual_seed(11)
    net = cls(width=32, n_vecs=6, depth=1, two_hop=False, local_scale_mode="damped").train()
    g = _DummyGraph.grid(4, 4)
    n = 16
    grad = torch.randn(n, 3) * 3.0
    lengths = torch.tensor([n])
    node_ids = torch.zeros(n, dtype=torch.long)
    pinned = torch.zeros(n, dtype=torch.bool)
    pinned[0] = True

    # Step-0 non-zero finite gradients
    u0, _, _ = net.forward_packed_raw(
        grad, torch.zeros_like(grad), torch.zeros_like(grad), torch.full((1, 1, 3), -9.2), pinned, lengths, node_ids, g
    )
    (grad * u0).sum().backward()
    cw = net.coeff_head[-1].weight.grad
    assert cw is not None and bool(torch.isfinite(cw).all()) and float(cw.abs().max()) > 1e-6

    # Exact O(3) equivariance + 1e30 overflow immunity
    net.eval()
    _randomize_last_layers(net, seed=12)
    last_g = torch.randn(n, 3)
    last_u = torch.randn(n, 3) * 1e-3
    ls = torch.full((1, 1, 3), -4.0)
    with torch.no_grad():
        u_p, ls_p, _ = net.forward_packed_raw(grad, last_g, last_u, ls, pinned, lengths, node_ids, g)
        q = _random_o3_matrix(seed=23)
        u_r, ls_r, _ = net.forward_packed_raw(grad @ q.T, last_g @ q.T, last_u @ q.T, ls, pinned, lengths, node_ids, g)
        assert float((u_r - (u_p @ q.T)).abs().max()) < 1e-5
        assert float((ls_r - ls_p).abs().max()) < 1e-5

        grad_big = grad.clone()
        grad_big[3] = torch.tensor([2e38, -2e38, 1e38])
        last_g_opp = last_g.clone()
        last_g_opp[3] = torch.tensor([-2e38, 2e38, -1e38])
        u_big, ls_big, _ = net.forward_packed_raw(grad_big, last_g_opp, last_u, ls, pinned, lengths, node_ids, g)
        assert bool(torch.isfinite(u_big).all()) and bool(torch.isfinite(ls_big).all())

    # Subclass EquivOptV5 must NEVER match FusedEquivV4.supports
    from research.official_lopt.fused_equiv import FusedEquivV4

    assert not FusedEquivV4.supports(net)
    assert FusedEquivV4.supports(EquivOptV4(width=32, n_vecs=6, depth=1, two_hop=False, local_scale_mode="damped"))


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


@pytest.mark.parametrize(
    "cls",
    [
        EquivOptV4,
        EquivOptV5,
        EquivOptV5Plain,
        EquivOptV5Gated,
        EquivOptV5Feedback,
        EquivOptV5FeedbackResponseZero,
        EquivOptV5FeedbackResponse,
        EquivOptV5FeedbackResponseLevelZero,
        EquivOptV5FeedbackResponseLevel,
    ],
)
@pytest.mark.parametrize("post_rms", [False, True])
def test_history_extremes_single_packed_and_inference(cls, post_rms, device) -> None:
    from nedo.state import History

    torch.manual_seed(231)
    net = cls(width=24, n_vecs=6, depth=1, two_hop=False, post_rms=post_rms)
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
        packed = net.forward_packed_raw(g[0], lg[0], lu[0], ls, pinned, torch.tensor([12], device=device),
                                        torch.zeros(12, dtype=torch.long, device=device), graph)
        infer = net._single_step(g, lg, lu, ls, pinned, graph, normalize_backward=False)
        assert torch.isfinite(update).all() and not update[:, pinned].any()
        torch.testing.assert_close(update, packed[0][None], atol=1e-7, rtol=2e-5)
        torch.testing.assert_close(history.log_scale, packed[1])
        torch.testing.assert_close(infer[0], update)
        torch.testing.assert_close(infer[1], history.log_scale)
        update.sum().backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())
        net.zero_grad(set_to_none=True)


@pytest.mark.parametrize(
    "cls",
    [
        EquivOptV4,
        EquivOptV5,
        EquivOptV5Plain,
        EquivOptV5Gated,
        EquivOptV5Feedback,
        EquivOptV5FeedbackResponseZero,
        EquivOptV5FeedbackResponse,
        EquivOptV5FeedbackResponseLevelZero,
        EquivOptV5FeedbackResponseLevel,
    ],
)
def test_feedback_history_threshold_invariant_under_rotation(cls):
    # Same norm on both sides of the rotation, but no rotated component exceeds 1e-12.
    aligned = torch.tensor([[1.2e-12, 0.0, 0.0]])
    diagonal = torch.full_like(aligned, 1.2e-12 / math.sqrt(3))
    for u in (aligned, diagonal):
        fb = cls._feedback_single(u, u, u)
        assert fb[0, 0, 0] == 1
        torch.testing.assert_close(fb, cls._feedback_packed(u, u, u, torch.tensor([1]), torch.tensor([0])))


@pytest.mark.cuda
@pytest.mark.parametrize("post_rms", [False, True])
@torch.no_grad()
def test_fused_v4_history_boundaries(cuda_device, post_rms):
    from research.official_lopt.fused_equiv import FusedEquivV4

    from nedo.state import History

    torch.manual_seed(36)
    net = EquivOptV4(width=32, n_vecs=6, depth=1, two_hop=False, post_rms=post_rms).eval()
    _randomize_last_layers(net)
    net.to(cuda_device)
    cpu = _DummyGraph.grid(9, 9)
    graph = _DummyGraph(cpu.neighbors.to(cuda_device), cpu.row_ptr.to(cuda_device))
    pinned = torch.zeros(81, device=cuda_device, dtype=torch.bool)
    pinned[0] = True
    ls = torch.full((1, 1, 3), math.log(1e-3), device=cuda_device)
    engine = FusedEquivV4(net, graph, 81)
    for value in (0.0, 2e38):
        g = torch.full((1, 81, 3), value, device=cuda_device)
        history = History(torch.full_like(g, -max(8.0, value)), torch.full_like(g, 1e-3), ls)
        kwargs = dict(gradient=g, history=history, pinned=pinned, graph=graph)
        reference, ref_history = net(**kwargs)
        actual, actual_history = engine(**kwargs)
        assert torch.isfinite(actual).all() and not actual[:, pinned].any()
        torch.testing.assert_close(actual_history.log_scale, ref_history.log_scale, atol=0.01, rtol=0)
        assert (actual - reference).norm() <= 0.05 * reference.norm() + 1e-8


def test_v5_plain_keeps_shared_initialization_and_rng() -> None:
    from research.official_lopt import recipe
    from research.official_lopt.models import build_model

    states = {}
    for arch in (
        "equiv_v5",
        "equiv_v5_plain",
        "equiv_v5_gated",
        "equiv_v5_feedback",
        "equiv_v5_feedback_response_zero",
        "equiv_v5_feedback_response",
        "equiv_v5_feedback_response_level_zero",
        "equiv_v5_feedback_response_level",
        "equiv_v5_feedback_response_level_slow_gain",
        "equiv_v5_feedback_response_level_adaptive_gain",
    ):
        torch.manual_seed(13)
        net = build_model(arch, **recipe.model(dict(arch=arch, post_rms=True)))
        states[arch] = net.state_dict(), torch.get_rng_state()
    ref, rng = states["equiv_v5"]
    for arch in ("equiv_v5_plain", "equiv_v5_gated", "equiv_v5_feedback"):
        current, actual_rng = states[arch]
        assert torch.equal(rng, actual_rng)
        for key, tensor in ref.items():
            expected = tensor[:, [0, 1, 2, 3, 6]] if key == "vec_in.weight" else tensor
            assert torch.equal(current[key], expected), key
    assert set(states["equiv_v5_gated"][0]) == set(states["equiv_v5_feedback"][0])
    for key, tensor in states["equiv_v5_gated"][0].items():
        assert torch.equal(states["equiv_v5_feedback"][0][key], tensor), key

    fb_state = states["equiv_v5_feedback"][0]
    for arch in ("equiv_v5_feedback_response_zero", "equiv_v5_feedback_response"):
        current, actual_rng = states[arch]
        assert torch.equal(rng, actual_rng)
        assert set(current) == set(fb_state)
        for key, tensor in fb_state.items():
            if key == "scale_head.0.weight":
                assert current[key].shape == (tensor.shape[0], tensor.shape[1] + 1)
                assert torch.equal(current[key][:, :-1], tensor)
                assert not current[key][:, -1].any()
            else:
                assert torch.equal(current[key], tensor), key
    zero_state = states["equiv_v5_feedback_response_zero"][0]
    resp_state = states["equiv_v5_feedback_response"][0]
    for key, tensor in zero_state.items():
        assert torch.equal(resp_state[key], tensor), key

    for arch in ("equiv_v5_feedback_response_level_zero", "equiv_v5_feedback_response_level"):
        current, actual_rng = states[arch]
        assert torch.equal(rng, actual_rng)
        assert set(current) == set(resp_state)
        for key, tensor in resp_state.items():
            if key == "scale_head.0.weight":
                assert current[key].shape == (tensor.shape[0], tensor.shape[1] + 1)
                assert torch.equal(current[key][:, :-1], tensor)
                assert not current[key][:, -2].any()
                assert not current[key][:, -1].any()
            else:
                assert torch.equal(current[key], tensor), key
    lvl_zero_state = states["equiv_v5_feedback_response_level_zero"][0]
    lvl_state = states["equiv_v5_feedback_response_level"][0]
    for key, tensor in lvl_zero_state.items():
        assert torch.equal(lvl_state[key], tensor), key

    for arch in (
        "equiv_v5_feedback_response_level_slow_gain",
        "equiv_v5_feedback_response_level_adaptive_gain",
    ):
        current, actual_rng = states[arch]
        assert torch.equal(rng, actual_rng)
        assert set(current) == set(lvl_state) | {"clip_gain_head.weight", "clip_gain_head.bias"}
        for key, tensor in lvl_state.items():
            assert torch.equal(current[key], tensor), key
        assert current["clip_gain_head.weight"].shape == (1, 32)
        assert current["clip_gain_head.bias"].shape == (1,)
        assert not current["clip_gain_head.weight"].any()
        assert not current["clip_gain_head.bias"].any()
    slow_state = states["equiv_v5_feedback_response_level_slow_gain"][0]
    adap_state = states["equiv_v5_feedback_response_level_adaptive_gain"][0]
    for key, tensor in slow_state.items():
        assert torch.equal(adap_state[key], tensor), key


def test_v5_gated_vanishing_gradient_and_mesh_isolation() -> None:
    torch.manual_seed(37)
    net = EquivOptV5Gated(width=32, n_vecs=6, depth=1, two_hop=False, post_rms=True)
    graph = _DummyGraph.grid(3, 4)
    joined = _join_graphs([graph] * 3)
    g = torch.randn(12, 3)
    gradients = torch.cat([g * x for x in (0., 1e-9, 1.)])
    mask = torch.zeros(len(gradients), dtype=torch.bool)
    mask[::12] = True
    gradients[mask] = 1e30
    last_g = torch.zeros_like(gradients)
    last_u = torch.zeros_like(gradients)
    # A stationary mesh may still carry genuine nonzero history.
    last_g[:12] = g
    last_u[:12] = g * 1e-4
    ls = torch.full((3, 1, 3), math.log(1e-4))
    lengths = torch.tensor([12, 12, 12])
    ids = torch.arange(3).repeat_interleave(lengths)
    packed, scale, _ = net.forward_packed_raw(gradients, last_g, last_u, ls, mask, lengths, ids, joined)
    assert torch.isfinite(packed).all() and torch.isfinite(scale).all()
    assert not packed[:12].any() and not packed[mask].any()
    assert 0 < packed[12:24].norm() < packed[24:].norm() * 0.01
    for i in range(3):
        m = ids == i
        single = net._single_step(
            gradients[m][None], last_g[m][None], last_u[m][None], ls[i:i+1], mask[m], graph, normalize_backward=False
        )
        torch.testing.assert_close(packed[m], single[0][0], atol=1e-12, rtol=1e-4)
        torch.testing.assert_close(scale[i], single[1][0])
    (packed * gradients.masked_fill(mask[:, None], 0)).sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    assert net.log_gain.grad is not None and net.log_gain.grad.abs() > 0


def test_v5_feedback_history_zero_grad_and_gated_parity() -> None:
    from research.official_lopt.models import MIN_LOG_SCALE, _free_rms_single

    from nedo.state import History

    torch.manual_seed(41)
    gated = EquivOptV5Gated(width=32, n_vecs=6, depth=1, two_hop=False, post_rms=True)
    _randomize_last_layers(gated, seed=42)
    with torch.no_grad():
        gated.log_gain.fill_(0.35)
    feedback = EquivOptV5Feedback(width=32, n_vecs=6, depth=1, two_hop=False, post_rms=True)
    feedback.load_state_dict(gated.state_dict())

    graph = _DummyGraph.grid(3, 4)
    joined = _join_graphs([graph] * 3)
    torch.manual_seed(43)
    g = torch.randn(12, 3)
    gradients = torch.cat([g * x for x in (0.0, 1e-9, 1e-4)])
    mask = torch.zeros(len(gradients), dtype=torch.bool)
    mask[::12] = True
    gradients[mask] = 1e30
    last_g = torch.zeros_like(gradients)
    last_u = torch.zeros_like(gradients)
    last_g[:12] = g
    last_u[:12] = g * 1e-4
    # Mesh 0: zero grad with large nominal log_scale; mesh 1: tiny grad clamps to -20;
    # mesh 2: moderate gate stays strictly above -20 and below nominal log_scale.
    ls = torch.stack(
        [
            torch.full((1, 3), 5.0),
            torch.full((1, 3), math.log(1e-4)),
            torch.full((1, 3), math.log(1e-4)),
        ]
    )
    lengths = torch.tensor([12, 12, 12])
    ids = torch.arange(3).repeat_interleave(lengths)

    u_g, ls_g, _ = gated.forward_packed_raw(gradients, last_g, last_u, ls, mask, lengths, ids, joined)
    u_f, ls_f, _ = feedback.forward_packed_raw(gradients, last_g, last_u, ls, mask, lengths, ids, joined)

    # Current-step update must be bit-for-bit identical; zero-grad update strictly zero.
    assert torch.equal(u_f, u_g)
    assert not u_f[:12].any() and not u_f[mask].any()
    assert torch.isfinite(ls_f).all() and torch.isfinite(ls_g).all()

    # Zero-grad mesh: history log_scale strictly -20 for feedback, unchanged nominal for gated.
    assert torch.equal(ls_f[0], torch.full((1, 3), MIN_LOG_SCALE))
    assert float(ls_g[0].min()) > 0.0

    # Tiny-grad mesh: gated log_scale clamps to -20 while nominal stays well above -20.
    assert torch.equal(ls_f[1], torch.full((1, 3), MIN_LOG_SCALE))
    assert float(ls_g[1].min()) > MIN_LOG_SCALE + 5.0

    # Moderate-grad mesh: exact (nominal + log(gate)).clamp_min(-20), distinct from true update RMS.
    m2 = ids == 2
    rms2 = _free_rms_single(gradients[m2][None].masked_fill(mask[m2][None, :, None], 0), mask[m2])
    u_scale2 = ls[2:3].exp().clamp_min(torch.finfo(torch.float32).tiny)
    gate2 = torch.sigmoid(rms2.log() - u_scale2.log().mean(dim=-1, keepdim=True) + gated.log_gain)
    expected_ls2 = (ls_g[2:3] + gate2.log()).clamp_min(MIN_LOG_SCALE)
    torch.testing.assert_close(ls_f[2:3], expected_ls2)
    assert float(ls_f[2].max()) < float(ls_g[2].min()) - 1e-2
    assert float(ls_f[2].min()) > MIN_LOG_SCALE + 1.0
    free_u2 = u_f[m2][~mask[m2]]
    true_rms2 = float(free_u2.square().mean().sqrt())
    assert abs(float(ls_f[2].exp().mean()) - true_rms2) > 1e-5 * true_rms2

    # Single, packed, and infer parity + bit-for-bit update parity with EquivOptV5Gated.
    for i in range(3):
        m = ids == i
        gi = gradients[m][None]
        lgi, lui, lsi, mi = last_g[m][None], last_u[m][None], ls[i : i + 1], mask[m]
        ug_s, hg_s = gated(gradient=gi, history=History(lgi, lui, lsi), pinned=mi, graph=graph)
        uf_s, hf_s = feedback(gradient=gi, history=History(lgi, lui, lsi), pinned=mi, graph=graph)
        uf_i, lsf_i, _ = feedback._single_step(gi, lgi, lui, lsi, mi, graph, normalize_backward=False)
        assert torch.equal(uf_s, ug_s)
        assert torch.equal(uf_i, uf_s)
        assert torch.equal(lsf_i, hf_s.log_scale)
        torch.testing.assert_close(u_f[m], uf_s[0], atol=1e-12, rtol=1e-4)
        torch.testing.assert_close(ls_f[i], hf_s.log_scale[0])

    # First step from History.zeros produces bit-for-bit identical displacement.
    h0 = History.zeros(torch.zeros((1, 12, 3)), 1e-4)
    u0_g, h1_g = gated(gradient=gradients[24:36][None], history=h0, pinned=mask[24:36], graph=graph)
    u0_f, h1_f = feedback(gradient=gradients[24:36][None], history=h0, pinned=mask[24:36], graph=graph)
    assert torch.equal(u0_f, u0_g)
    assert float(h1_f.log_scale.max()) < float(h1_g.log_scale.min())

    # Finite gradients identical to EquivOptV5Gated on current-step update (including zero-grad/clamped).
    loss_f = (u_f * gradients.masked_fill(mask[:, None], 0)).sum()
    loss_f.backward()
    loss_g = (u_g * gradients.masked_fill(mask[:, None], 0)).sum()
    loss_g.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in feedback.parameters())
    assert feedback.log_gain.grad is not None and feedback.log_gain.grad.abs() > 0
    for (name, pf), (_, pg) in zip(feedback.named_parameters(), gated.named_parameters(), strict=True):
        assert pg.grad is not None and pf.grad is not None
        assert torch.equal(pf.grad, pg.grad), name


def test_v5_feedback_response_pair_parity_signal_extremes_and_learnability(device) -> None:
    """Verify paired control/treatment initialization, exact response formula, O(3), padding, extremes, and learning."""
    from types import SimpleNamespace

    from research.official_lopt import recipe
    from research.official_lopt.models import build_model
    from research.official_lopt.train import _build_optimizers

    from nedo.state import History

    cfg = recipe.model(dict(arch="equiv_v5_feedback_response", post_rms=True))
    torch.manual_seed(71)
    base_fb = build_model("equiv_v5_feedback", **cfg).to(device)
    rng_fb = torch.get_rng_state()

    torch.manual_seed(71)
    ctrl = build_model("equiv_v5_feedback_response_zero", **cfg).to(device)
    rng_ctrl = torch.get_rng_state()

    torch.manual_seed(71)
    cand = build_model("equiv_v5_feedback_response", **cfg).to(device)
    rng_cand = torch.get_rng_state()

    assert torch.equal(rng_fb, rng_ctrl) and torch.equal(rng_fb, rng_cand)
    assert count_params(ctrl) == count_params(cand) == count_params(base_fb) + cfg["width"]
    assert ctrl.scale_head[0].in_features == cand.scale_head[0].in_features == cfg["width"] + 7
    assert not ctrl.scale_head[0].weight[:, -1].any()
    assert not cand.scale_head[0].weight[:, -1].any()

    # Identical optimizer parameter groups across both arms
    for opt_ctrl, opt_cand in zip(
        _build_optimizers(ctrl, SimpleNamespace(optimizer="muon", weight_decay=1e-6), 1e-4).values(),
        _build_optimizers(cand, SimpleNamespace(optimizer="muon", weight_decay=1e-6), 1e-4).values(),
        strict=True,
    ):
        assert [tuple(p.shape) for g in opt_ctrl.param_groups for p in g["params"]] == [
            tuple(p.shape) for g in opt_cand.param_groups for p in g["params"]
        ]

    # Exact initial output parity across EquivOptV5Feedback, control, and treatment (single + packed)
    cpu_g1 = _DummyGraph.grid(3, 4)
    cpu_g2 = _DummyGraph.grid(4, 5)
    g1 = _DummyGraph(cpu_g1.neighbors.to(device), cpu_g1.row_ptr.to(device))
    g2 = _DummyGraph(cpu_g2.neighbors.to(device), cpu_g2.row_ptr.to(device))
    g_join = _join_graphs([g1, g2])
    n1, n2 = 12, 20

    torch.manual_seed(73)
    grad1 = torch.randn(n1, 3, device=device) * 2.5
    lg1 = torch.randn(n1, 3, device=device) * 1.7
    lu1 = torch.randn(n1, 3, device=device) * 3e-4
    pin1 = torch.zeros(n1, dtype=torch.bool, device=device)
    pin1[[0, 5]] = True
    grad1[pin1] = 1e20
    lg1[pin1] = -1e20
    lu1[pin1] = 1e10
    ls1 = torch.full((1, 1, 3), math.log(1e-3), device=device)

    grad2 = torch.randn(n2, 3, device=device) * 0.4
    lg2 = torch.zeros(n2, 3, device=device)
    lu2 = torch.zeros(n2, 3, device=device)
    pin2 = torch.zeros(n2, dtype=torch.bool, device=device)
    pin2[1] = True
    ls2 = torch.full((1, 1, 3), math.log(1e-4), device=device)

    with torch.no_grad():
        for gi, lgi, lui, lsi, pini, gr in (
            (grad1, lg1, lu1, ls1, pin1, g1),
            (grad2, lg2, lu2, ls2, pin2, g2),
        ):
            u_fb, h_fb = base_fb(gradient=gi[None], history=History(lgi[None], lui[None], lsi), pinned=pini, graph=gr)
            u_c, h_c = ctrl(gradient=gi[None], history=History(lgi[None], lui[None], lsi), pinned=pini, graph=gr)
            u_t, h_t = cand(gradient=gi[None], history=History(lgi[None], lui[None], lsi), pinned=pini, graph=gr)
            torch.testing.assert_close(u_c, u_t, atol=0.0, rtol=0.0)
            torch.testing.assert_close(h_c.log_scale, h_t.log_scale, atol=0.0, rtol=0.0)
            torch.testing.assert_close(u_c, u_fb, atol=1e-7, rtol=1e-6)
            torch.testing.assert_close(h_c.log_scale, h_fb.log_scale, atol=1e-7, rtol=1e-6)

        lengths = torch.tensor([n1, n2], device=device)
        ids = torch.repeat_interleave(torch.arange(2, device=device), lengths)
        u_cp, ls_cp, _ = ctrl.forward_packed_raw(
            torch.cat([grad1, grad2]),
            torch.cat([lg1, lg2]),
            torch.cat([lu1, lu2]),
            torch.cat([ls1, ls2]),
            torch.cat([pin1, pin2]),
            lengths,
            ids,
            g_join,
        )
        u_tp, ls_tp, _ = cand.forward_packed_raw(
            torch.cat([grad1, grad2]),
            torch.cat([lg1, lg2]),
            torch.cat([lu1, lu2]),
            torch.cat([ls1, ls2]),
            torch.cat([pin1, pin2]),
            lengths,
            ids,
            g_join,
        )
        torch.testing.assert_close(u_cp, u_tp, atol=0.0, rtol=0.0)
        torch.testing.assert_close(ls_cp, ls_tp, atol=0.0, rtol=0.0)

    # Exact formula verification on free vertices, zero-history, exact g == last_g, near-zero, and 2e38 extremes
    raw_g1 = grad1.masked_fill(pin1[:, None], 0.0)
    raw_lg1 = lg1.masked_fill(pin1[:, None], 0.0)
    raw_lu1 = lu1.masked_fill(pin1[:, None], 0.0)
    expected_resp1 = math.tanh(
        (math.log(float((raw_g1 - raw_lg1).double().norm())) - math.log(float(raw_lu1.double().norm()))) / 12.0
    )
    fb_ctrl_1 = ctrl._feedback_single(raw_g1, raw_lg1, raw_lu1)
    fb_cand_1 = cand._feedback_single(raw_g1, raw_lg1, raw_lu1)
    torch.testing.assert_close(fb_ctrl_1[..., :6], fb_cand_1[..., :6])
    assert float(fb_ctrl_1[0, 0, 6]) == 0.0
    assert float(fb_cand_1[0, 0, 6]) == pytest.approx(expected_resp1, abs=1e-6, rel=1e-6)

    # Zero-history mesh gives strictly 0.0
    fb_cand_2 = cand._feedback_single(grad2.masked_fill(pin2[:, None], 0.0), lg2, lu2)
    assert float(fb_cand_2[0, 0, 0]) == 0.0 and float(fb_cand_2[0, 0, 6]) == 0.0

    # Packed matches single per mesh, including an all-pinned padding mesh
    raw_g2 = grad2.masked_fill(pin2[:, None], 0.0)
    raw_p = torch.zeros(7, 3, device=device)
    lens3 = torch.tensor([n1, n2, 7], device=device)
    ids3 = torch.repeat_interleave(torch.arange(3, device=device), lens3)
    fb_pack = cand._feedback_packed(
        torch.cat([raw_g1, raw_g2, raw_p]),
        torch.cat([raw_lg1, lg2, raw_p]),
        torch.cat([raw_lu1, lu2, raw_p]),
        lens3,
        ids3,
    )
    torch.testing.assert_close(fb_pack[0:1], fb_cand_1, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(fb_pack[1:2], fb_cand_2, atol=1e-6, rtol=1e-6)
    assert float(fb_pack[2, 0, 0]) == 0.0 and float(fb_pack[2, 0, 6]) == 0.0

    # Near-zero, g == last_g (including at 2e38), and opposite-sign 2e38 extremes
    for g_val, lg_val, lu_val, expect_resp in (
        (1.0, 1.0, 1e-4, -1.0),
        (2e38, 2e38, 1e-4, -1.0),
        (2e38, -2e38, 2e38, math.tanh(math.log(2.0) / 12.0)),
        (1e-18, 2e-18, 1e-10, math.tanh(math.log(1e-8) / 12.0)),
        (1e-35, 1e-35, 1e-35, 0.0),
    ):
        gv = torch.full((4, 3), g_val, device=device)
        lgv = torch.full((4, 3), lg_val, device=device)
        luv = torch.full((4, 3), lu_val, device=device)
        fs = cand._feedback_single(gv, lgv, luv)
        fp = cand._feedback_packed(gv, lgv, luv, torch.tensor([4], device=device), torch.zeros(4, dtype=torch.long, device=device))
        assert torch.isfinite(fs).all() and torch.isfinite(fp).all()
        torch.testing.assert_close(fs, fp, atol=1e-6, rtol=1e-6)
        assert float(fs[0, 0, 6]) == pytest.approx(expect_resp, abs=1e-5, rel=1e-5)

    # O(3) equivariance with non-zero response column (both proper rotation and reflection)
    cand_eq = build_model("equiv_v5_feedback_response", **cfg)
    _randomize_last_layers(cand_eq, seed=81)
    with torch.no_grad():
        gen_col = torch.Generator().manual_seed(82)
        cand_eq.scale_head[0].weight[:, -1].normal_(0.0, 0.5, generator=gen_col)
    cand_eq = cand_eq.to(device).eval()
    with torch.no_grad():
        q_rot = _random_o3_matrix(seed=83).to(device)
        q_ref = q_rot.clone()
        q_ref[0].neg_()
        u0, ls0, _ = cand_eq._single_step(grad1[None], lg1[None], lu1[None], ls1, pin1, g1, normalize_backward=False)
        u_fwd, h_fwd = cand_eq(gradient=grad1[None], history=History(lg1[None], lu1[None], ls1), pinned=pin1, graph=g1)
        u_pk, ls_pk, _ = cand_eq.forward_packed_raw(
            grad1, lg1, lu1, ls1, pin1, torch.tensor([n1], device=device), torch.zeros(n1, dtype=torch.long, device=device), g1
        )
        torch.testing.assert_close(u_fwd, u0, atol=0.0, rtol=0.0)
        torch.testing.assert_close(h_fwd.log_scale, ls0, atol=0.0, rtol=0.0)
        torch.testing.assert_close(u_pk[None], u0, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(ls_pk, ls0, atol=1e-6, rtol=1e-5)
        for q in (q_rot, q_ref):
            uq, lsq, _ = cand_eq._single_step(
                (grad1 @ q.T)[None], (lg1 @ q.T)[None], (lu1 @ q.T)[None], ls1, pin1, g1, normalize_backward=False
            )
            torch.testing.assert_close(uq, u0 @ q.T, atol=1e-5, rtol=1e-4)
            torch.testing.assert_close(lsq, ls0, atol=1e-5, rtol=1e-4)

    # Learnability: response column gets nonzero finite grad and updates under Muon in treatment, stays strictly zero in control
    torch.manual_seed(91)
    ctrl_learn = build_model("equiv_v5_feedback_response_zero", **cfg)
    torch.manual_seed(91)
    cand_learn = build_model("equiv_v5_feedback_response", **cfg)
    _randomize_last_layers(ctrl_learn, seed=92)
    cand_learn.load_state_dict(ctrl_learn.state_dict())
    with torch.no_grad():
        ctrl_learn.scale_head[0].weight[:, -1].zero_()
        cand_learn.scale_head[0].weight[:, -1].zero_()
    ctrl_learn = ctrl_learn.to(device).train()
    cand_learn = cand_learn.to(device).train()

    # Step with zero history: response column grad must be strictly 0 in both arms
    for model in (ctrl_learn, cand_learn):
        model.zero_grad(set_to_none=True)
        u, _, _ = model.forward_packed_raw(
            grad2, lg2, lu2, ls2, pin2, torch.tensor([n2], device=device), torch.zeros(n2, dtype=torch.long, device=device), g2
        )
        (u * grad2.masked_fill(pin2[:, None], 0.0)).sum().backward()
        g_col = model.scale_head[0].weight.grad[:, -1]
        assert torch.isfinite(g_col).all() and float(g_col.abs().max()) == 0.0

    # Step with nonzero history: control stays strictly 0, treatment gets nonzero finite grad and updates under Muon
    opts_ctrl = _build_optimizers(ctrl_learn, SimpleNamespace(optimizer="muon", weight_decay=1e-6), 1e-3)
    opts_cand = _build_optimizers(cand_learn, SimpleNamespace(optimizer="muon", weight_decay=1e-6), 1e-3)
    for model, opts, expect_nonzero in ((ctrl_learn, opts_ctrl, False), (cand_learn, opts_cand, True)):
        model.zero_grad(set_to_none=True)
        u, _, _ = model.forward_packed_raw(
            grad1, lg1, lu1, ls1, pin1, torch.tensor([n1], device=device), torch.zeros(n1, dtype=torch.long, device=device), g1
        )
        (u * grad1.masked_fill(pin1[:, None], 0.0)).sum().backward()
        g_col = model.scale_head[0].weight.grad[:, -1]
        assert torch.isfinite(g_col).all()
        if expect_nonzero:
            assert float(g_col.norm()) > 1e-6
        else:
            assert float(g_col.abs().max()) == 0.0
        for opt in opts.values():
            opt.step()
        w_col = model.scale_head[0].weight.detach()[:, -1]
        assert torch.isfinite(w_col).all()
        if expect_nonzero:
            assert float(w_col.norm()) > 1e-6
        else:
            assert float(w_col.abs().max()) == 0.0


def test_v5_feedback_response_level_pair_parity_signal_extremes_and_learnability(device) -> None:
    """Verify paired level control/treatment init, exact tanh(log(g_rms)/12) formula, O(3), padding, all-fixed, extremes, and learning."""
    from types import SimpleNamespace

    from research.official_lopt import recipe
    from research.official_lopt.models import _free_rms_packed, _free_rms_single, build_model
    from research.official_lopt.train import _build_optimizers

    from nedo.state import History

    cfg = recipe.model(dict(arch="equiv_v5_feedback_response_level", post_rms=True))
    torch.manual_seed(101)
    base_resp = build_model("equiv_v5_feedback_response", **cfg).to(device)
    rng_resp = torch.get_rng_state()

    torch.manual_seed(101)
    ctrl = build_model("equiv_v5_feedback_response_level_zero", **cfg).to(device)
    rng_ctrl = torch.get_rng_state()

    torch.manual_seed(101)
    cand = build_model("equiv_v5_feedback_response_level", **cfg).to(device)
    rng_cand = torch.get_rng_state()

    assert torch.equal(rng_resp, rng_ctrl) and torch.equal(rng_resp, rng_cand)
    assert count_params(ctrl) == count_params(cand) == count_params(base_resp) + cfg["width"]
    assert ctrl.scale_head[0].in_features == cand.scale_head[0].in_features == cfg["width"] + 8
    assert not ctrl.scale_head[0].weight[:, -2].any() and not ctrl.scale_head[0].weight[:, -1].any()
    assert not cand.scale_head[0].weight[:, -2].any() and not cand.scale_head[0].weight[:, -1].any()

    # Identical optimizer parameter groups across both arms
    for opt_ctrl, opt_cand in zip(
        _build_optimizers(ctrl, SimpleNamespace(optimizer="muon", weight_decay=1e-6), 1e-4).values(),
        _build_optimizers(cand, SimpleNamespace(optimizer="muon", weight_decay=1e-6), 1e-4).values(),
        strict=True,
    ):
        assert [tuple(p.shape) for g in opt_ctrl.param_groups for p in g["params"]] == [
            tuple(p.shape) for g in opt_cand.param_groups for p in g["params"]
        ]

    # Exact initial output parity across EquivOptV5FeedbackResponse, control, and treatment (single + packed)
    cpu_g1 = _DummyGraph.grid(3, 4)
    cpu_g2 = _DummyGraph.grid(4, 5)
    cpu_g3 = _DummyGraph.grid(2, 3)
    g1 = _DummyGraph(cpu_g1.neighbors.to(device), cpu_g1.row_ptr.to(device))
    g2 = _DummyGraph(cpu_g2.neighbors.to(device), cpu_g2.row_ptr.to(device))
    g3 = _DummyGraph(cpu_g3.neighbors.to(device), cpu_g3.row_ptr.to(device))
    g_join = _join_graphs([g1, g2, g3])
    n1, n2, n3 = 12, 20, 6

    torch.manual_seed(103)
    # Mesh 1: nonzero history, large gradient, pinned vertices with huge garbage
    grad1 = torch.randn(n1, 3, device=device) * 250.0
    lg1 = torch.randn(n1, 3, device=device) * 170.0
    lu1 = torch.randn(n1, 3, device=device) * 3e-4
    pin1 = torch.zeros(n1, dtype=torch.bool, device=device)
    pin1[[0, 5]] = True
    grad1[pin1] = 1e20
    lg1[pin1] = -1e20
    lu1[pin1] = 1e10
    ls1 = torch.full((1, 1, 3), math.log(1e-3), device=device)

    # Mesh 2: step 0 (zero history), small gradient
    grad2 = torch.randn(n2, 3, device=device) * 1e-4
    lg2 = torch.zeros(n2, 3, device=device)
    lu2 = torch.zeros(n2, 3, device=device)
    pin2 = torch.zeros(n2, dtype=torch.bool, device=device)
    pin2[1] = True
    grad2[pin2] = -1e25
    ls2 = torch.full((1, 1, 3), math.log(1e-4), device=device)

    # Mesh 3: all-fixed (all-pinned) graph with huge garbage values
    grad3 = torch.randn(n3, 3, device=device) * 1e20
    lg3 = torch.randn(n3, 3, device=device) * 1e20
    lu3 = torch.randn(n3, 3, device=device) * 1e5
    pin3 = torch.ones(n3, dtype=torch.bool, device=device)
    ls3 = torch.full((1, 1, 3), math.log(1e-4), device=device)

    with torch.no_grad():
        for gi, lgi, lui, lsi, pini, gr in (
            (grad1, lg1, lu1, ls1, pin1, g1),
            (grad2, lg2, lu2, ls2, pin2, g2),
            (grad3, lg3, lu3, ls3, pin3, g3),
        ):
            u_r, h_r = base_resp(gradient=gi[None], history=History(lgi[None], lui[None], lsi), pinned=pini, graph=gr)
            u_c, h_c = ctrl(gradient=gi[None], history=History(lgi[None], lui[None], lsi), pinned=pini, graph=gr)
            u_t, h_t = cand(gradient=gi[None], history=History(lgi[None], lui[None], lsi), pinned=pini, graph=gr)
            assert torch.isfinite(u_c).all() and torch.isfinite(h_c.log_scale).all()
            assert torch.isfinite(u_t).all() and torch.isfinite(h_t.log_scale).all()
            torch.testing.assert_close(u_c, u_t, atol=0.0, rtol=0.0)
            torch.testing.assert_close(h_c.log_scale, h_t.log_scale, atol=0.0, rtol=0.0)
            torch.testing.assert_close(u_c, u_r, atol=1e-7, rtol=1e-6)
            torch.testing.assert_close(h_c.log_scale, h_r.log_scale, atol=1e-7, rtol=1e-6)
            if pini.all():
                assert not u_c.any() and not u_t.any()

        lengths = torch.tensor([n1, n2, n3], device=device)
        ids = torch.repeat_interleave(torch.arange(3, device=device), lengths)
        u_cp, ls_cp, _ = ctrl.forward_packed_raw(
            torch.cat([grad1, grad2, grad3]),
            torch.cat([lg1, lg2, lg3]),
            torch.cat([lu1, lu2, lu3]),
            torch.cat([ls1, ls2, ls3]),
            torch.cat([pin1, pin2, pin3]),
            lengths,
            ids,
            g_join,
        )
        u_tp, ls_tp, _ = cand.forward_packed_raw(
            torch.cat([grad1, grad2, grad3]),
            torch.cat([lg1, lg2, lg3]),
            torch.cat([lu1, lu2, lu3]),
            torch.cat([ls1, ls2, ls3]),
            torch.cat([pin1, pin2, pin3]),
            lengths,
            ids,
            g_join,
        )
        assert torch.isfinite(u_cp).all() and torch.isfinite(ls_cp).all()
        assert torch.isfinite(u_tp).all() and torch.isfinite(ls_tp).all()
        torch.testing.assert_close(u_cp, u_tp, atol=0.0, rtol=0.0)
        torch.testing.assert_close(ls_cp, ls_tp, atol=0.0, rtol=0.0)

    # Exact formula verification: real response column active in BOTH arms; level column is 0 in ctrl and tanh(log(g_rms)/12) in cand (including step 0)
    raw_g1 = grad1.masked_fill(pin1[:, None], 0.0)
    raw_lg1 = lg1.masked_fill(pin1[:, None], 0.0)
    raw_lu1 = lu1.masked_fill(pin1[:, None], 0.0)
    rms1 = _free_rms_single(raw_g1[None], pin1)
    expected_resp1 = math.tanh(
        (math.log(float((raw_g1 - raw_lg1).double().norm())) - math.log(float(raw_lu1.double().norm()))) / 12.0
    )
    expected_rms1 = math.sqrt(float(raw_g1[~pin1].double().square().mean()))
    expected_lvl1 = math.tanh(math.log(expected_rms1) / 12.0)

    fb_ctrl_1 = ctrl._scale_feedback_single(raw_g1, raw_lg1, raw_lu1, rms1)
    fb_cand_1 = cand._scale_feedback_single(raw_g1, raw_lg1, raw_lu1, rms1)
    torch.testing.assert_close(fb_ctrl_1[..., :7], fb_cand_1[..., :7])
    assert float(fb_ctrl_1[0, 0, 6]) == pytest.approx(expected_resp1, abs=1e-6, rel=1e-6)
    assert float(fb_cand_1[0, 0, 6]) == pytest.approx(expected_resp1, abs=1e-6, rel=1e-6)
    assert float(fb_ctrl_1[0, 0, 7]) == 0.0
    assert float(fb_cand_1[0, 0, 7]) == pytest.approx(expected_lvl1, abs=1e-6, rel=1e-6)

    # Step 0 (zero history): has_hist == 0, response == 0, but level IS still provided in cand!
    raw_g2 = grad2.masked_fill(pin2[:, None], 0.0)
    rms2 = _free_rms_single(raw_g2[None], pin2)
    expected_rms2 = math.sqrt(float(raw_g2[~pin2].double().square().mean()))
    expected_lvl2 = math.tanh(math.log(expected_rms2) / 12.0)
    fb_ctrl_2 = ctrl._scale_feedback_single(raw_g2, lg2, lu2, rms2)
    fb_cand_2 = cand._scale_feedback_single(raw_g2, lg2, lu2, rms2)
    assert float(fb_cand_2[0, 0, 0]) == 0.0 and float(fb_cand_2[0, 0, 6]) == 0.0
    assert float(fb_ctrl_2[0, 0, 7]) == 0.0
    assert float(fb_cand_2[0, 0, 7]) == pytest.approx(expected_lvl2, abs=1e-6, rel=1e-6)

    # All-fixed mesh: finite, level == -1.0 in cand, 0.0 in ctrl
    raw_g3 = grad3.masked_fill(pin3[:, None], 0.0)
    rms3 = _free_rms_single(raw_g3[None], pin3)
    fb_ctrl_3 = ctrl._scale_feedback_single(raw_g3, torch.zeros_like(raw_g3), torch.zeros_like(raw_g3), rms3)
    fb_cand_3 = cand._scale_feedback_single(raw_g3, torch.zeros_like(raw_g3), torch.zeros_like(raw_g3), rms3)
    assert torch.isfinite(fb_ctrl_3).all() and torch.isfinite(fb_cand_3).all()
    assert float(fb_ctrl_3[0, 0, 7]) == 0.0 and float(fb_cand_3[0, 0, 7]) == -1.0

    # Heterogeneous packed (with-history + step-0 + all-pinned + zero-length trailing padding segment)
    lens4 = torch.tensor([n1, n2, n3, 0], device=device)
    ids4 = torch.repeat_interleave(torch.arange(4, device=device), lens4)
    raw_g_cat = torch.cat([raw_g1, raw_g2, raw_g3])
    raw_lg_cat = torch.cat([raw_lg1, lg2, torch.zeros_like(raw_g3)])
    raw_lu_cat = torch.cat([raw_lu1, lu2, torch.zeros_like(raw_g3)])
    pin_cat = torch.cat([pin1, pin2, pin3])
    rms_cat = _free_rms_packed(raw_g_cat, pin_cat, lens4, ids4)
    fb_pack_ctrl = ctrl._scale_feedback_packed(raw_g_cat, raw_lg_cat, raw_lu_cat, rms_cat, lens4, ids4)
    fb_pack_cand = cand._scale_feedback_packed(raw_g_cat, raw_lg_cat, raw_lu_cat, rms_cat, lens4, ids4)
    assert torch.isfinite(fb_pack_ctrl).all() and torch.isfinite(fb_pack_cand).all()
    torch.testing.assert_close(fb_pack_cand[0:1], fb_cand_1, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(fb_pack_cand[1:2], fb_cand_2, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(fb_pack_cand[2:3], fb_cand_3, atol=1e-6, rtol=1e-6)
    assert float(fb_pack_cand[3, 0, 7]) == -1.0 and float(fb_pack_ctrl[3, 0, 7]) == 0.0

    # Extremes: strict zero -> -1.0, near-zero, 1.0 -> 0.0, huge 2e38 -> finite
    pin4 = torch.zeros(4, dtype=torch.bool, device=device)
    for g_val, expect_lvl in (
        (0.0, -1.0),
        (1e-35, math.tanh(math.log(1e-35) / 12.0)),
        (1e-18, math.tanh(math.log(1e-18) / 12.0)),
        (1.0, 0.0),
        (2e38, math.tanh(math.log(2e38) / 12.0)),
    ):
        gv = torch.full((4, 3), g_val, device=device)
        z = torch.zeros_like(gv)
        rms_s = _free_rms_single(gv[None], pin4)
        rms_p = _free_rms_packed(gv, pin4, torch.tensor([4], device=device), torch.zeros(4, dtype=torch.long, device=device))
        fs = cand._scale_feedback_single(gv, z, z, rms_s)
        fp = cand._scale_feedback_packed(gv, z, z, rms_p, torch.tensor([4], device=device), torch.zeros(4, dtype=torch.long, device=device))
        assert torch.isfinite(fs).all() and torch.isfinite(fp).all()
        torch.testing.assert_close(fs, fp, atol=1e-6, rtol=1e-6)
        assert float(fs[0, 0, 7]) == pytest.approx(expect_lvl, abs=1e-5, rel=1e-5)

    # O(3) equivariance with non-zero weights on BOTH response (-2) and level (-1) columns (rotation + reflection)
    cand_eq = build_model("equiv_v5_feedback_response_level", **cfg)
    _randomize_last_layers(cand_eq, seed=111)
    with torch.no_grad():
        gen_col = torch.Generator().manual_seed(112)
        cand_eq.scale_head[0].weight[:, -2:].normal_(0.0, 0.5, generator=gen_col)
    cand_eq = cand_eq.to(device).eval()
    with torch.no_grad():
        q_rot = _random_o3_matrix(seed=113).to(device)
        q_ref = q_rot.clone()
        q_ref[0].neg_()
        u0, ls0, _ = cand_eq._single_step(grad1[None], lg1[None], lu1[None], ls1, pin1, g1, normalize_backward=False)
        u_fwd, h_fwd = cand_eq(gradient=grad1[None], history=History(lg1[None], lu1[None], ls1), pinned=pin1, graph=g1)
        u_pk, ls_pk, _ = cand_eq.forward_packed_raw(
            grad1, lg1, lu1, ls1, pin1, torch.tensor([n1], device=device), torch.zeros(n1, dtype=torch.long, device=device), g1
        )
        torch.testing.assert_close(u_fwd, u0, atol=0.0, rtol=0.0)
        torch.testing.assert_close(h_fwd.log_scale, ls0, atol=0.0, rtol=0.0)
        torch.testing.assert_close(u_pk[None], u0, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(ls_pk, ls0, atol=1e-6, rtol=1e-5)
        for q in (q_rot, q_ref):
            uq, lsq, _ = cand_eq._single_step(
                (grad1 @ q.T)[None], (lg1 @ q.T)[None], (lu1 @ q.T)[None], ls1, pin1, g1, normalize_backward=False
            )
            torch.testing.assert_close(uq, u0 @ q.T, atol=1e-5, rtol=1e-4)
            torch.testing.assert_close(lsq, ls0, atol=1e-5, rtol=1e-4)

    # Learnability:
    # (a) Without history (step 0): response col (-2) grad == 0 in BOTH arms; level col (-1) grad == 0 in ctrl, NONZERO in cand!
    # (b) With history: response col (-2) gets NONZERO grad & updates in BOTH arms; level col (-1) stays 0 in ctrl, updates in cand!
    torch.manual_seed(121)
    ctrl_learn = build_model("equiv_v5_feedback_response_level_zero", **cfg)
    torch.manual_seed(121)
    cand_learn = build_model("equiv_v5_feedback_response_level", **cfg)
    _randomize_last_layers(ctrl_learn, seed=122)
    cand_learn.load_state_dict(ctrl_learn.state_dict())
    with torch.no_grad():
        ctrl_learn.scale_head[0].weight[:, -2:].zero_()
        cand_learn.scale_head[0].weight[:, -2:].zero_()
    ctrl_learn = ctrl_learn.to(device).train()
    cand_learn = cand_learn.to(device).train()

    for model, expect_level_step0 in ((ctrl_learn, False), (cand_learn, True)):
        model.zero_grad(set_to_none=True)
        u, _, _ = model.forward_packed_raw(
            grad2, lg2, lu2, ls2, pin2, torch.tensor([n2], device=device), torch.zeros(n2, dtype=torch.long, device=device), g2
        )
        (u * grad2.masked_fill(pin2[:, None], 0.0)).sum().backward()
        g_resp = model.scale_head[0].weight.grad[:, -2]
        g_lvl = model.scale_head[0].weight.grad[:, -1]
        assert torch.isfinite(g_resp).all() and float(g_resp.abs().max()) == 0.0
        assert torch.isfinite(g_lvl).all()
        if expect_level_step0:
            assert float(g_lvl.norm()) > 1e-6
        else:
            assert float(g_lvl.abs().max()) == 0.0

    opts_ctrl = _build_optimizers(ctrl_learn, SimpleNamespace(optimizer="muon", weight_decay=1e-6), 1e-3)
    opts_cand = _build_optimizers(cand_learn, SimpleNamespace(optimizer="muon", weight_decay=1e-6), 1e-3)
    for model, opts, expect_level in ((ctrl_learn, opts_ctrl, False), (cand_learn, opts_cand, True)):
        model.zero_grad(set_to_none=True)
        u, _, _ = model.forward_packed_raw(
            grad1, lg1, lu1, ls1, pin1, torch.tensor([n1], device=device), torch.zeros(n1, dtype=torch.long, device=device), g1
        )
        (u * grad1.masked_fill(pin1[:, None], 0.0)).sum().backward()
        g_resp = model.scale_head[0].weight.grad[:, -2]
        g_lvl = model.scale_head[0].weight.grad[:, -1]
        assert torch.isfinite(g_resp).all() and float(g_resp.norm()) > 1e-6
        assert torch.isfinite(g_lvl).all()
        if expect_level:
            assert float(g_lvl.norm()) > 1e-6
        else:
            assert float(g_lvl.abs().max()) == 0.0
        for opt in opts.values():
            opt.step()
        w_resp = model.scale_head[0].weight.detach()[:, -2]
        w_lvl = model.scale_head[0].weight.detach()[:, -1]
        assert torch.isfinite(w_resp).all() and float(w_resp.norm()) > 1e-6
        assert torch.isfinite(w_lvl).all()
        if expect_level:
            assert float(w_lvl.norm()) > 1e-6
        else:
            assert float(w_lvl.abs().max()) == 0.0


def test_v5_feedback_response_level_clip_gain_slow_and_adaptive() -> None:
    """Verify slow (a=0.25) and adaptive (per-graph a in [1/16, 1]) post_rms clip-gain arms."""
    from types import SimpleNamespace

    from research.official_lopt import recipe
    from research.official_lopt.models import (
        _free_rms_packed,
        _free_rms_single,
        _pool_mean,
        _radial_soft_clip,
        build_model,
        count_params,
    )
    from research.official_lopt.train import _build_optimizers

    from nedo.state import History

    device = torch.device("cpu")
    cfg = recipe.model(dict(arch="equiv_v5_feedback_response_level", post_rms=True))

    torch.manual_seed(2026)
    base = build_model("equiv_v5_feedback_response_level", **cfg).to(device)
    base_rng = torch.get_rng_state()
    torch.manual_seed(2026)
    slow = build_model("equiv_v5_feedback_response_level_slow_gain", **cfg).to(device)
    slow_rng = torch.get_rng_state()
    torch.manual_seed(2026)
    adap = build_model("equiv_v5_feedback_response_level_adaptive_gain", **cfg).to(device)
    adap_rng = torch.get_rng_state()

    assert isinstance(slow, EquivOptV5FeedbackResponseLevelSlowGain)
    assert isinstance(adap, EquivOptV5FeedbackResponseLevelAdaptiveGain)
    assert torch.equal(base_rng, slow_rng)
    assert torch.equal(base_rng, adap_rng)
    assert count_params(slow) == count_params(adap) == count_params(base) + 33

    # Non-trivial backbone weights so direction & local scale vary across vertices
    _randomize_last_layers(base, seed=2027)
    base_sd = base.state_dict()
    for net in (slow, adap):
        sd = net.state_dict()
        for k, v in base_sd.items():
            sd[k] = v.clone()
        sd["clip_gain_head.weight"].zero_()
        sd["clip_gain_head.bias"].zero_()
        net.load_state_dict(sd, strict=True)
        net.eval()
    base.eval()

    g1 = _DummyGraph.grid(3, 4)
    g2 = _DummyGraph.grid(2, 5)
    g3 = _DummyGraph.grid(4, 3)
    n1, n2, n3 = 12, 10, 12
    gen = torch.Generator().manual_seed(2028)
    grad1 = torch.randn(n1, 3, generator=gen) * 1.5
    lg1 = torch.randn(n1, 3, generator=gen) * 1.2
    lu1 = torch.randn(n1, 3, generator=gen) * 2e-3
    pin1 = torch.zeros(n1, dtype=torch.bool)
    pin1[0] = True
    ls1 = torch.full((1, 1, 3), math.log(3e-3))

    grad2 = torch.randn(n2, 3, generator=gen) * 0.25
    lg2 = torch.zeros(n2, 3)
    lu2 = torch.zeros(n2, 3)
    pin2 = torch.zeros(n2, dtype=torch.bool)
    pin2[-1] = True
    ls2 = torch.full((1, 1, 3), math.log(1e-4))

    grad3 = torch.randn(n3, 3, generator=gen) * 10.0
    lg3 = torch.randn(n3, 3, generator=gen) * 8.0
    lu3 = torch.randn(n3, 3, generator=gen) * 5e-2
    pin3 = torch.zeros(n3, dtype=torch.bool)
    pin3[5] = True
    ls3 = torch.full((1, 1, 3), math.log(2e-2))

    joined = _join_graphs([g1, g2, g3])
    lengths = torch.tensor([n1, n2, n3], dtype=torch.long)
    node_ids = torch.arange(3).repeat_interleave(lengths)
    grad_p = torch.cat((grad1, grad2, grad3), dim=0)
    lg_p = torch.cat((lg1, lg2, lg3), dim=0)
    lu_p = torch.cat((lu1, lu2, lu3), dim=0)
    pin_p = torch.cat((pin1, pin2, pin3), dim=0)
    ls_p = torch.cat((ls1, ls2, ls3), dim=0)

    # 1. At init: slow == adaptive bit-for-bit, strictly differs from baseline, and matches analytical a=0.25
    with torch.no_grad():
        u_base_s, ls_base_s, _ = base._single_step(grad1[None], lg1[None], lu1[None], ls1, pin1, g1, normalize_backward=False)
        u_slow_s, ls_slow_s, _ = slow._single_step(grad1[None], lg1[None], lu1[None], ls1, pin1, g1, normalize_backward=False)
        u_adap_s, ls_adap_s, _ = adap._single_step(grad1[None], lg1[None], lu1[None], ls1, pin1, g1, normalize_backward=False)
        torch.testing.assert_close(u_slow_s, u_adap_s, atol=0.0, rtol=0.0)
        torch.testing.assert_close(ls_slow_s, ls_adap_s, atol=0.0, rtol=0.0)
        assert float((u_slow_s - u_base_s).abs().max()) > 1e-4

        # Analytical check of _encode_v4 for single & packed at a = 0.25
        raw_g1 = grad1.masked_fill(pin1[:, None], 0)
        g_rms1 = _free_rms_single(raw_g1[None], pin1)[0]
        u_sc1 = ls1.exp().clamp_min(torch.finfo(lu1.dtype).tiny)[0]
        sc1, vc1, vr1 = base._build_inputs(raw_g1, lg1.masked_fill(pin1[:, None], 0), lu1.masked_fill(pin1[:, None], 0), g_rms1, u_sc1)
        ns_b, dir_b = base._encode_v4(sc1, vc1, vr1, pin1, g1)
        ns_s, dir_s = slow._encode_v4(sc1, vc1, vr1, pin1, g1)
        torch.testing.assert_close(ns_s, ns_b, atol=0.0, rtol=0.0)
        # Recompute z directly from baseline internals
        dtype = base.scalar_in[0].weight.dtype
        s_h = base.scalar_in(sc1.to(dtype))
        v_h = base.vec_in(vc1.to(dtype).transpose(1, 2)).transpose(1, 2)
        for blk in base.blocks:
            s_h, v_h = blk(s_h, v_h, vr1.to(dtype), g1)
        ns_chk = base.out_norm(s_h)
        raw_dir = (base.coeff_head(ns_chk)[..., None] * v_h).sum(dim=1) + base.grad_skip.to(dtype) * vr1.to(dtype)
        raw_dir = raw_dir.masked_fill(pin1[:, None], 0)
        pre_dir = base._compute_local_scale(ns_chk).exp() * raw_dir
        d_rms = _free_rms_single(pre_dir.unsqueeze(0), pin1)[0].clamp_min(1e-6)
        z = pre_dir / d_rms
        torch.testing.assert_close(dir_b, _radial_soft_clip(z, base.dir_cap), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(dir_s, _radial_soft_clip(0.25 * z, slow.dir_cap), atol=1e-6, rtol=1e-6)

        u_slow_p, ls_slow_p, _ = slow.forward_packed_raw(grad_p, lg_p, lu_p, ls_p, pin_p, lengths, node_ids, joined)
        u_adap_p, ls_adap_p, _ = adap.forward_packed_raw(grad_p, lg_p, lu_p, ls_p, pin_p, lengths, node_ids, joined)
        torch.testing.assert_close(u_slow_p, u_adap_p, atol=0.0, rtol=0.0)
        torch.testing.assert_close(ls_slow_p, ls_adap_p, atol=0.0, rtol=0.0)

    # 2. With non-zero clip_gain_head weights: slow stays fixed at a=0.25, adaptive varies per graph in [1/16, 1]
    with torch.no_grad():
        w_gen = torch.Generator().manual_seed(2029)
        w_rand = torch.randn(1, 32, generator=w_gen) * 1.5
        b_rand = torch.tensor([0.35])
        slow.clip_gain_head.weight.copy_(w_rand)
        slow.clip_gain_head.bias.copy_(b_rand)
        adap.clip_gain_head.weight.copy_(w_rand)
        adap.clip_gain_head.bias.copy_(b_rand)

        u_slow_s2, _, _ = slow._single_step(grad1[None], lg1[None], lu1[None], ls1, pin1, g1, normalize_backward=False)
        torch.testing.assert_close(u_slow_s2, u_slow_s, atol=0.0, rtol=0.0)

        # Packed vs single parity for BOTH slow and adaptive with non-zero clip_gain_head
        for net in (slow, adap):
            u_pk, ls_pk, _ = net.forward_packed_raw(grad_p, lg_p, lu_p, ls_p, pin_p, lengths, node_ids, joined)
            offset = 0
            for idx, (gr, lg, lu, ls, pn, g_i, ni) in enumerate(
                (
                    (grad1, lg1, lu1, ls1, pin1, g1, n1),
                    (grad2, lg2, lu2, ls2, pin2, g2, n2),
                    (grad3, lg3, lu3, ls3, pin3, g3, n3),
                )
            ):
                u_i, h_i = net(gradient=gr[None], history=History(lg[None], lu[None], ls), pinned=pn, graph=g_i)
                torch.testing.assert_close(u_pk[offset : offset + ni], u_i[0], atol=1e-5, rtol=1e-4)
                torch.testing.assert_close(ls_pk[idx : idx + 1], h_i.log_scale, atol=1e-5, rtol=1e-4)
                offset += ni

        # Independent per-graph gain in packed adaptive: gains differ across graphs and perturbing mesh 1 does not change mesh 0
        raw_gp = grad_p.masked_fill(pin_p[:, None], 0)
        g_rmsp = _free_rms_packed(raw_gp, pin_p, lengths, node_ids)
        u_scp = ls_p.exp().clamp_min(torch.finfo(lu_p.dtype).tiny).squeeze(1)[node_ids]
        scp, vcp, vrp = adap._build_inputs(raw_gp, lg_p.masked_fill(pin_p[:, None], 0), lu_p.masked_fill(pin_p[:, None], 0), g_rmsp, u_scp)
        ns_p, _ = adap._encode_v4(scp, vcp, vrp, pin_p, joined, lengths=lengths, node_ids=node_ids)
        gains_node = adap._post_rms_clip_gain(ns_p, lengths=lengths, node_ids=node_ids)
        g_per_mesh = [float(gains_node[0, 0]), float(gains_node[n1, 0]), float(gains_node[n1 + n2, 0])]
        # Constant within each graph, distinct across graphs, strictly inside (1/16, 1)
        assert torch.all(gains_node[:n1] == gains_node[0])
        assert torch.all(gains_node[n1 : n1 + n2] == gains_node[n1])
        assert torch.all(gains_node[n1 + n2 :] == gains_node[n1 + n2])
        assert all((1.0 / 16.0) <= gv <= 1.0 for gv in g_per_mesh)
        assert abs(g_per_mesh[0] - g_per_mesh[1]) > 1e-4 or abs(g_per_mesh[0] - g_per_mesh[2]) > 1e-4

        # Perturb mesh 1 massively and confirm mesh 0 & mesh 2 outputs are bit-for-bit identical
        grad_p_pert = grad_p.clone()
        grad_p_pert[n1 : n1 + n2] = grad2 * -50.0 + 7.0
        u_pk_orig, ls_pk_orig, _ = adap.forward_packed_raw(grad_p, lg_p, lu_p, ls_p, pin_p, lengths, node_ids, joined)
        u_pk_pert, ls_pk_pert, _ = adap.forward_packed_raw(grad_p_pert, lg_p, lu_p, ls_p, pin_p, lengths, node_ids, joined)
        torch.testing.assert_close(u_pk_pert[:n1], u_pk_orig[:n1], atol=0.0, rtol=0.0)
        torch.testing.assert_close(u_pk_pert[n1 + n2 :], u_pk_orig[n1 + n2 :], atol=0.0, rtol=0.0)
        torch.testing.assert_close(ls_pk_pert[0:1], ls_pk_orig[0:1], atol=0.0, rtol=0.0)
        torch.testing.assert_close(ls_pk_pert[2:3], ls_pk_orig[2:3], atol=0.0, rtol=0.0)

        # Range bounds at extreme logits (±1000)
        adap.clip_gain_head.weight.zero_()
        adap.clip_gain_head.bias.fill_(1000.0)
        g_hi = adap._post_rms_clip_gain(ns_p, lengths=lengths, node_ids=node_ids)
        assert torch.isfinite(g_hi).all()
        torch.testing.assert_close(g_hi, torch.ones_like(g_hi), atol=1e-6, rtol=1e-6)
        adap.clip_gain_head.bias.fill_(-1000.0)
        g_lo = adap._post_rms_clip_gain(ns_p, lengths=lengths, node_ids=node_ids)
        assert torch.isfinite(g_lo).all()
        torch.testing.assert_close(g_lo, torch.full_like(g_lo, 1.0 / 16.0), atol=1e-6, rtol=1e-6)

        # Zero-length padded segment safety in packed mode
        adap.clip_gain_head.weight.copy_(w_rand)
        adap.clip_gain_head.bias.copy_(b_rand)
        lengths_pad = torch.tensor([n1, 0, n2], dtype=torch.long)
        ids_pad = torch.cat((torch.zeros(n1, dtype=torch.long), torch.full((n2,), 2, dtype=torch.long)))
        pooled_pad = _pool_mean(ns_p[: n1 + n2], lengths_pad, ids_pad)
        assert torch.isfinite(pooled_pad).all()
        g_pad = adap._post_rms_clip_gain(ns_p[: n1 + n2], lengths=lengths_pad, node_ids=ids_pad)
        assert torch.isfinite(g_pad).all() and g_pad.shape == (n1 + n2, 1)

        # Exact O(3) equivariance (rotation + reflection) for adaptive with non-zero clip_gain_head
        q_rot = _random_o3_matrix(seed=2030)
        q_ref = q_rot.clone()
        q_ref[0].neg_()
        u0, ls0, _ = adap._single_step(grad1[None], lg1[None], lu1[None], ls1, pin1, g1, normalize_backward=False)
        for q in (q_rot, q_ref):
            uq, lsq, _ = adap._single_step(
                (grad1 @ q.T)[None], (lg1 @ q.T)[None], (lu1 @ q.T)[None], ls1, pin1, g1, normalize_backward=False
            )
            torch.testing.assert_close(uq, u0 @ q.T, atol=1e-5, rtol=1e-4)
            torch.testing.assert_close(lsq, ls0, atol=1e-5, rtol=1e-4)

    # 3. Finite gradients on ALL params + optimizer step parity (slow stays zero, adaptive learns)
    for arch, expect_gain_grad in (
        ("equiv_v5_feedback_response_level_slow_gain", False),
        ("equiv_v5_feedback_response_level_adaptive_gain", True),
        ("equiv_v5_feedback_response_level_neutral_slow_gain", False),
        ("equiv_v5_feedback_response_level_neutral_adaptive_gain", True),
    ):
        torch.manual_seed(2031)
        net = build_model(arch, **cfg).train()
        _randomize_last_layers(net, seed=2032)
        with torch.no_grad():
            net.clip_gain_head.weight.zero_()
            net.clip_gain_head.bias.zero_()
        opts = _build_optimizers(net, SimpleNamespace(optimizer="muon", weight_decay=1e-6), 1e-3)
        net.zero_grad(set_to_none=True)
        u_pk, _, _ = net.forward_packed_raw(grad_p, lg_p, lu_p, ls_p, pin_p, lengths, node_ids, joined)
        (u_pk * grad_p.masked_fill(pin_p[:, None], 0.0)).sum().backward()
        for name, param in net.named_parameters():
            assert param.grad is not None, f"{arch}: missing grad for {name}"
            assert torch.isfinite(param.grad).all(), f"{arch}: nonfinite grad for {name}"
        if "_neutral_" in arch:
            assert all(torch.count_nonzero(p.grad) == 0 for p in net.local_scale_head.parameters())
            with torch.no_grad():
                for p in net.local_scale_head.parameters():
                    p.add_(1.0)
                again, _, _ = net.forward_packed_raw(grad_p, lg_p, lu_p, ls_p, pin_p, lengths, node_ids, joined)
                torch.testing.assert_close(again, u_pk, atol=0, rtol=0)
                single, _, _ = net._single_step(
                    grad1[None], lg1[None], lu1[None], ls1, pin1, g1, normalize_backward=False
                )
                torch.testing.assert_close(single[0], u_pk[: len(grad1)], rtol=1e-4, atol=1e-5)
        gw = net.clip_gain_head.weight.grad
        gb = net.clip_gain_head.bias.grad
        assert gw is not None and gb is not None
        if expect_gain_grad:
            assert float(gw.norm()) > 1e-6 and float(gb.abs().max()) > 1e-6
        else:
            assert float(gw.abs().max()) == 0.0 and float(gb.abs().max()) == 0.0
        for opt in opts.values():
            opt.step()
        if expect_gain_grad:
            assert float(net.clip_gain_head.weight.detach().norm()) > 1e-6
            assert float(net.clip_gain_head.bias.detach().abs().max()) > 1e-6
        else:
            assert float(net.clip_gain_head.weight.detach().abs().max()) == 0.0
            assert float(net.clip_gain_head.bias.detach().abs().max()) == 0.0
