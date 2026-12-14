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


def test_equiv_v5_equivariance_overflow_and_step0_grads() -> None:
    """Verify EquivOptV5 exact O(3) equivariance, 1e30 overflow immunity, and step-0 gradients."""
    torch.manual_seed(11)
    net = EquivOptV5(width=32, n_vecs=6, depth=1, two_hop=False, local_scale_mode="damped").train()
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
