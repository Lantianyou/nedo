"""Packed forward/backward equivalence, cross-graph isolation, and CUDA Graph replay tests."""
from __future__ import annotations

import math
import sys
import types
from dataclasses import dataclass

import pytest
import torch
from research.official_lopt.models import (
    EquivOptV5Feedback,
    EquivOptV5FeedbackResponse,
    EquivOptV5FeedbackResponseLevel,
    EquivOptV5FeedbackResponseLevelZero,
    EquivOptV5FeedbackResponseZero,
    EquivOptV5Gated,
)
from research.official_lopt.protocol import ROOT as OFFICIAL_ROOT
from research.official_lopt.train import _build_optimizers, _build_training_batch


@dataclass(frozen=True)
class _GridGraph:
    neighbors: torch.Tensor
    row_ptr: torch.Tensor

    @classmethod
    def grid(cls, rows: int, cols: int, device: torch.device) -> _GridGraph:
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
        s = torch.tensor(src, dtype=torch.long, device=device)
        d = torch.tensor(dst, dtype=torch.long, device=device)
        order = d.argsort(stable=True)
        counts = torch.bincount(d, minlength=n)
        row_ptr = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
        return cls(s[order], row_ptr)

    @classmethod
    def with_empty_and_heavy_rows(cls, n: int, device: torch.device) -> _GridGraph:
        """Uneven padding graph containing both empty rows (deg=0) and high-degree rows."""
        src, dst = [], []
        for i in range(n):
            if i % 3 == 0:
                continue  # empty row
            deg = 12 if i % 3 == 1 else 2
            for k in range(deg):
                src.append((i + k) % n)
                dst.append(i)
        s = torch.tensor(src, dtype=torch.long, device=device)
        d = torch.tensor(dst, dtype=torch.long, device=device)
        order = d.argsort(stable=True)
        counts = torch.bincount(d, minlength=n)
        row_ptr = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
        return cls(s[order], row_ptr)

    def neighbor_mean(self, values: torch.Tensor) -> torch.Tensor:
        mean = torch.nn.functional.embedding_bag(
            self.neighbors, values.flatten(1).float(), self.row_ptr, mode="mean", include_last_offset=True
        )
        return mean.to(values.dtype).reshape_as(values)


def _join(graphs: list[_GridGraph]) -> _GridGraph:
    nbrs, rows = [], []
    v_off, e_off = 0, 0
    for g in graphs:
        nbrs.append(g.neighbors + v_off)
        rows.append(g.row_ptr[:-1] + e_off)
        v_off += len(g.row_ptr) - 1
        e_off += len(g.neighbors)
    rows.append(graphs[-1].row_ptr.new_full((1,), e_off))
    return _GridGraph(torch.cat(nbrs), torch.cat(rows))


def _randomize_zero_params(model: torch.nn.Module, seed: int = 19) -> None:
    gen = torch.Generator(device=next(model.parameters()).device).manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if float(p.abs().max()) == 0.0:
                p.normal_(0.0, 0.2, generator=gen)
            elif name == "scale_head.0.weight" and p.ndim == 2:
                for col in range(p.shape[1]):
                    if float(p[:, col].abs().max()) == 0.0:
                        p[:, col].normal_(0.0, 0.2, generator=gen)


@pytest.mark.parametrize(
    "cls",
    [
        EquivOptV5Gated,
        EquivOptV5Feedback,
        EquivOptV5FeedbackResponseZero,
        EquivOptV5FeedbackResponse,
        EquivOptV5FeedbackResponseLevelZero,
        EquivOptV5FeedbackResponseLevel,
    ],
)
def test_packed_forward_backward_equivalence_and_cross_graph_isolation(cls, device) -> None:
    """Packed forward/backward matches single-mesh sum and isolates dummy/neighbor graphs."""
    torch.manual_seed(17)
    net = cls(width=32, n_vecs=6, depth=1, two_hop=False, local_scale_mode="damped", post_rms=True).to(device).train()
    _randomize_zero_params(net, seed=29)

    g1 = _GridGraph.grid(3, 4, device)
    g2 = _GridGraph.grid(4, 5, device)
    g_pad = _GridGraph.with_empty_and_heavy_rows(15, device)
    n1, n2, n_pad = 12, 20, 15

    grad1 = torch.randn(n1, 3, device=device)
    lg1 = torch.randn(n1, 3, device=device)
    lu1 = torch.randn(n1, 3, device=device) * 1e-3
    ls1 = torch.full((1, 1, 3), math.log(1e-3), device=device)
    pin1 = torch.zeros(n1, dtype=torch.bool, device=device)
    pin1[0] = True
    up1 = torch.randn(n1, 3, device=device)
    up1[pin1] = 0.0

    grad2 = torch.randn(n2, 3, device=device) * 5.0
    lg2 = torch.randn(n2, 3, device=device) * 2.0
    lu2 = torch.randn(n2, 3, device=device) * 2e-3
    ls2 = torch.full((1, 1, 3), math.log(3e-3), device=device)
    pin2 = torch.zeros(n2, dtype=torch.bool, device=device)
    pin2[3] = True
    up2 = torch.randn(n2, 3, device=device)
    up2[pin2] = 0.0

    # Dummy padded graph with distinct large inputs, all pinned and zero upstream grad (as in _StaticGraphBucket)
    grad_p = torch.randn(n_pad, 3, device=device) * 100.0
    lg_p = torch.randn(n_pad, 3, device=device) * 100.0
    lu_p = torch.randn(n_pad, 3, device=device) * 10.0
    ls_p = torch.zeros((1, 1, 3), device=device)
    pin_p = torch.ones(n_pad, dtype=torch.bool, device=device)
    up_p = torch.zeros(n_pad, 3, device=device)

    # Reference: two independent single-mesh forward+backward passes
    net.zero_grad(set_to_none=True)
    u1_ref, ls1_ref, rg1_ref = net.forward_packed_raw(
        grad1, lg1, lu1, ls1, pin1, torch.tensor([n1], device=device), torch.zeros(n1, dtype=torch.long, device=device), g1
    )
    u1_ref.backward(up1)
    grads_ref = [p.grad.detach().clone() for p in net.parameters() if p.requires_grad and p.grad is not None]

    net.zero_grad(set_to_none=True)
    u2_ref, ls2_ref, rg2_ref = net.forward_packed_raw(
        grad2, lg2, lu2, ls2, pin2, torch.tensor([n2], device=device), torch.zeros(n2, dtype=torch.long, device=device), g2
    )
    u2_ref.backward(up2)
    for acc, p in zip(grads_ref, (p for p in net.parameters() if p.requires_grad), strict=True):
        assert p.grad is not None
        acc.add_(p.grad)

    # Packed pass with dummy padding graph using persistent zeroed static_grads
    lengths = torch.tensor([n1, n2, n_pad], dtype=torch.long, device=device)
    node_ids = torch.repeat_interleave(torch.arange(3, device=device), lengths)
    g_pack = _join([g1, g2, g_pad])

    static_grads = [torch.zeros_like(p) for p in net.parameters() if p.requires_grad]
    for p, sg in zip((p for p in net.parameters() if p.requires_grad), static_grads, strict=True):
        p.grad = sg
    torch._foreach_zero_(static_grads)

    u_pack, ls_pack, rg_pack = net.forward_packed_raw(
        torch.cat([grad1, grad2, grad_p]),
        torch.cat([lg1, lg2, lg_p]),
        torch.cat([lu1, lu2, lu_p]),
        torch.cat([ls1, ls2, ls_p]),
        torch.cat([pin1, pin2, pin_p]),
        lengths,
        node_ids,
        g_pack,
    )
    u_pack.backward(torch.cat([up1, up2, up_p]))

    torch.testing.assert_close(u_pack[:n1], u1_ref, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(u_pack[n1 : n1 + n2], u2_ref, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(ls_pack[0:1], ls1_ref, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(ls_pack[1:2], ls2_ref, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(rg_pack[:n1], rg1_ref)
    torch.testing.assert_close(rg_pack[n1 : n1 + n2], rg2_ref)

    for p, sg, gref in zip((p for p in net.parameters() if p.requires_grad), static_grads, grads_ref, strict=True):
        assert p.grad is sg
        assert torch.isfinite(sg).all()
        torch.testing.assert_close(sg, gref, atol=2e-4, rtol=2e-4)

    # Cross-graph isolation: wildly perturbing mesh 2 and dummy padding must not move mesh 1
    u_pack_alt, ls_pack_alt, _ = net.forward_packed_raw(
        torch.cat([grad1, grad2 * -50.0, grad_p * 0.0]),
        torch.cat([lg1, lg2 * 30.0, lg_p * -10.0]),
        torch.cat([lu1, lu2 * 0.01, lu_p * 0.0]),
        torch.cat([ls1, ls2 - 3.0, ls_p - 5.0]),
        torch.cat([pin1, pin2, pin_p]),
        lengths,
        node_ids,
        g_pack,
    )
    torch.testing.assert_close(u_pack_alt[:n1], u1_ref, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(ls_pack_alt[0:1], ls1_ref, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("has_raw", [False, True])
def test_static_grad_dynamic_fallback_preserves_grad_identities_cpu(monkeypatch, has_raw: bool) -> None:
    """_build_training_batch preserves static_grads tensor identities across dynamic fallbacks."""
    seen: list[list[torch.Tensor] | None] = []

    class _FakeTrainingBatch:
        def __init__(self, network):
            self.network = network
            self._static_grads = None
            self._buckets = {}
            self._capture_stream = None
            self._compiled_combined = None

        def _ensure_static_grads(self):
            if self._static_grads is None:
                grads = []
                for p in self.network.parameters():
                    if p.requires_grad:
                        if p.grad is None:
                            p.grad = torch.zeros_like(p)
                        grads.append(p.grad)
                self._static_grads = grads
            else:
                for p, g in zip((p for p in self.network.parameters() if p.requires_grad), self._static_grads):
                    if p.grad is not g:
                        p.grad = g
            return self._static_grads

        def _dynamic_iterate_and_backward(
            self, episodes, selected, *, body_stiffness, cloth_stiffness, static_grads=None
        ):
            seen.append(static_grads)
            if static_grads is not None:
                torch._foreach_zero_(static_grads)
            else:
                self.network.zero_grad(set_to_none=True)
            loss = torch.stack([p.square().sum() for p in self.network.parameters() if p.requires_grad]).sum()
            loss.backward()
            return [], None, True

    fake_batch_mod = types.ModuleType("nedo.train.batch")
    for name in (
        "_MAX_STATIC_BUCKETS",
        "BatchedEnergy",
        "_compute_gradients",
        "_finalize_results",
        "_finite_proposals",
        "_pack_episode_inputs",
        "_StaticGraphBucket",
        "_valid_scales",
        "join_graphs",
    ):
        setattr(fake_batch_mod, name, object())
    fake_batch_mod.TrainingBatch = _FakeTrainingBatch  # type: ignore[attr-defined]
    fake_net_mod = types.ModuleType("nedo.nn.network")
    fake_net_mod.MeshGraph = object  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "nedo.train.batch", fake_batch_mod)
    monkeypatch.setitem(sys.modules, "nedo.nn.network", fake_net_mod)

    net = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 2)).train()
    if has_raw:
        net.forward_packed_raw = lambda *args, **kwargs: None  # type: ignore[attr-defined]

    batch = _build_training_batch(net)
    static = batch._ensure_static_grads()
    for _ in range(5):
        batch._dynamic_iterate_and_backward([], [0], body_stiffness=1.0, cloth_stiffness=1.0)
        assert seen[-1] is static
        for p, g in zip((p for p in net.parameters() if p.requires_grad), static, strict=True):
            assert p.grad is g


def _import_official():
    if not OFFICIAL_ROOT.is_dir():
        pytest.skip("pinned official assets are provisioned on the cluster")
    if str(OFFICIAL_ROOT) not in sys.path:
        sys.path.insert(0, str(OFFICIAL_ROOT))
    from nedo.nn.network import MeshGraph
    from nedo.train.batch import _StaticGraphBucket
    from nedo.train.runner import GraphedOptimizers

    return MeshGraph, _StaticGraphBucket, GraphedOptimizers


@pytest.mark.cuda
@pytest.mark.parametrize(
    "cls",
    [
        EquivOptV5Gated,
        EquivOptV5Feedback,
        EquivOptV5FeedbackResponseZero,
        EquivOptV5FeedbackResponse,
        EquivOptV5FeedbackResponseLevelZero,
        EquivOptV5FeedbackResponseLevel,
    ],
)
def test_cuda_graph_static_replay_uneven_padding_and_grad_equivalence(cuda_device, cls) -> None:
    """_StaticGraphBucket forward+backward replay matches eager grads on uneven/empty-row padding."""
    MeshGraph, _StaticGraphBucket, _ = _import_official()
    torch.manual_seed(31)
    net = (
        cls(width=32, n_vecs=6, depth=1, two_hop=False, local_scale_mode="damped", post_rms=True)
        .to(cuda_device)
        .train()
    )
    _randomize_zero_params(net, seed=37)

    static_grads = []
    for p in net.parameters():
        if p.requires_grad:
            p.grad = torch.zeros_like(p)
            static_grads.append(p.grad)

    def _combined(g, lg, lu, ls, pin, lens, nids, nbr, rp):
        return net.forward_packed_raw(g, lg, lu, ls, pin, lens, nids, MeshGraph(nbr, rp))

    n_cap, e_cap = 4096, 32768
    stream = torch.cuda.Stream(device=cuda_device)
    bucket = _StaticGraphBucket(_combined, static_grads, 2, n_cap, e_cap, cuda_device, stream)

    # Real meshes + small uneven padding (64 dummy verts absorbing remaining edges + empty rows)
    g1 = _GridGraph.grid(32, 64, cuda_device)
    g2 = _GridGraph.grid(32, 62, cuda_device)
    n1, n2 = 32 * 64, 32 * 62
    n_verts = n1 + n2
    n_pad = n_cap - n_verts
    assert n_pad == 64

    g_real = _join([g1, g2])
    e_real = int(g_real.neighbors.shape[0])
    e_pad = e_cap - e_real
    assert e_pad > 0

    bucket.gradient[:n_verts].normal_()
    bucket.last_gradient[:n_verts].normal_()
    bucket.last_update[:n_verts].normal_(0.0, 1e-3)
    bucket.log_scale[:2].fill_(-6.0)
    bucket.log_scale[2].zero_()
    bucket.pinned[:n_verts].fill_(False)
    bucket.pinned[0] = True
    bucket.pinned[n_verts:].fill_(True)
    bucket.lengths.copy_(torch.tensor([n1, n2, n_pad], dtype=torch.int64, device=cuda_device))
    bucket.node_ids[:n1].fill_(0)
    bucket.node_ids[n1:n_verts].fill_(1)
    bucket.node_ids[n_verts:].fill_(2)
    bucket.neighbors[:e_real].copy_(g_real.neighbors)
    bucket.row_ptr[:n_verts].copy_(g_real.row_ptr[:-1])
    # Put all padded edges on half of the dummy rows so the other half are empty rows (deg=0)
    half_pad = n_pad // 2
    pad_v = torch.arange(half_pad + 1, device=cuda_device, dtype=torch.int64)
    pad_e = torch.arange(e_pad, device=cuda_device, dtype=torch.int64)
    bucket.neighbors[e_real:].copy_(n_verts + (pad_e * half_pad) // e_pad)
    bucket.row_ptr[n_verts : n_verts + half_pad + 1].copy_(e_real + (pad_v * e_pad) // half_pad)
    bucket.row_ptr[n_verts + half_pad + 1 :].fill_(e_cap)

    up = torch.randn(n_verts, 3, device=cuda_device)
    bucket.fwd_graph.replay()
    bucket.backward(up, n_verts, has_pins=True)
    torch.cuda.synchronize(cuda_device)

    u_graph = bucket.updates[:n_verts].detach().clone()
    ls_graph = bucket.next_log_scale[:2].detach().clone()
    grads_graph = [g.detach().clone() for g in static_grads]

    # Compare against eager packed forward+backward on the exact same real meshes (no padding)
    net.zero_grad(set_to_none=True)
    u_eager, ls_eager, _ = net.forward_packed_raw(
        bucket.gradient[:n_verts].clone(),
        bucket.last_gradient[:n_verts].clone(),
        bucket.last_update[:n_verts].clone(),
        bucket.log_scale[:2].clone(),
        bucket.pinned[:n_verts].clone(),
        bucket.lengths[:2].clone(),
        bucket.node_ids[:n_verts].clone(),
        MeshGraph(g_real.neighbors, g_real.row_ptr),
    )
    up_masked = up.masked_fill(bucket.pinned[:n_verts, None], 0.0)
    u_eager.backward(up_masked)
    torch.cuda.synchronize(cuda_device)

    torch.testing.assert_close(u_graph, u_eager.detach(), atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(ls_graph, ls_eager.detach(), atol=1e-5, rtol=1e-4)
    for p, gg in zip((p for p in net.parameters() if p.requires_grad), grads_graph, strict=True):
        assert p.grad is not None
        assert torch.isfinite(gg).all()
        torch.testing.assert_close(gg, p.grad.detach(), atol=5e-4, rtol=5e-4)


@pytest.mark.cuda
@pytest.mark.parametrize(
    "cls",
    [
        EquivOptV5Feedback,
        EquivOptV5FeedbackResponseZero,
        EquivOptV5FeedbackResponse,
        EquivOptV5FeedbackResponseLevelZero,
        EquivOptV5FeedbackResponseLevel,
    ],
)
def test_cuda_graph_replay_survives_dynamic_fallback_past_stream_pool_wraparound(cuda_device, cls) -> None:
    """Regression test: alternating bucketed CUDAGraph and dynamic fallback >32x stays stable.

    Previously, bucket-miss dynamic fallback called zero_grad(set_to_none=True), replacing p.grad
    objects on every transition and causing GraphedOptimizers to re-capture on fresh CUDA streams
    until PyTorch's 32-stream pool wrapped onto batch._capture_stream and invalidated cuBLAS
    workspaces inside _StaticGraphBucket.bwd_graph.
    """
    MeshGraph, _, GraphedOptimizers = _import_official()
    torch.manual_seed(43)
    net = (
        cls(width=32, n_vecs=6, depth=1, two_hop=False, local_scale_mode="damped", post_rms=True)
        .to(cuda_device)
        .train()
    )

    class _Cfg:
        optimizer = "muon"
        weight_decay = 1e-6

    optimizers = _build_optimizers(net, _Cfg(), 1e-4)
    optim = GraphedOptimizers(optimizers, net, cuda_device, 8)
    batch = _build_training_batch(net)

    bucket = batch._get_bucket(8, 28000, 180000, cuda_device)
    assert bucket is not None
    static_grads = batch._ensure_static_grads()

    # Dynamic-size inputs for the fallback path
    n_dyn, e_dyn = 20000, 140000
    g_d = torch.randn(n_dyn, 3, device=cuda_device)
    lg_d = torch.randn(n_dyn, 3, device=cuda_device)
    lu_d = torch.randn(n_dyn, 3, device=cuda_device) * 1e-3
    ls_d = torch.full((8, 1, 3), -9.0, device=cuda_device)
    pin_d = torch.zeros(n_dyn, dtype=torch.bool, device=cuda_device)
    lens_d = torch.full((8,), n_dyn // 8, dtype=torch.int64, device=cuda_device)
    nids_d = torch.repeat_interleave(torch.arange(8, device=cuda_device), lens_d, output_size=n_dyn)
    rp_d = (torch.arange(n_dyn + 1, device=cuda_device, dtype=torch.int64) * e_dyn) // n_dyn
    nbr_d = (torch.arange(e_dyn, device=cuda_device, dtype=torch.int64) * n_dyn) // e_dyn
    up_d = torch.randn(n_dyn, 3, device=cuda_device)

    @dataclass
    class _StubRes:
        energy: torch.Tensor

    def _stub_iterate(episodes, selected, *, body_stiffness, cloth_stiffness):
        u, _, _ = net.forward_packed_raw(g_d, lg_d, lu_d, ls_d, pin_d, lens_d, nids_d, MeshGraph(nbr_d, rp_d))
        return [(0, _StubRes((u * up_d).sum()))]

    batch.iterate = _stub_iterate

    first_graph = None
    first_stream = None
    for _ in range(40):
        # 1. Bucketed static CUDA Graph step
        batch._ensure_static_grads()
        bucket.gradient.normal_()
        bucket.upstream_grad.normal_()
        bucket.fwd_graph.replay()
        bucket.bwd_graph.replay()
        torch.cuda.synchronize(cuda_device)
        grads = [p.grad for p in net.parameters() if p.grad is not None]
        assert all(a is b for a, b in zip(grads, static_grads, strict=True))
        optim.step(grads, 8)
        if optim._graph is not None:
            if first_graph is None:
                first_graph = optim._graph
                first_stream = optim._stream
            else:
                assert optim._graph is first_graph
                assert optim._stream is first_stream

        # 2. Unbucketed dynamic fallback step (must preserve static_grads identities)
        _, _, finite = batch._dynamic_iterate_and_backward([], [0], body_stiffness=1.0, cloth_stiffness=1.0)
        assert finite
        grads = [p.grad for p in net.parameters() if p.grad is not None]
        assert all(a is b for a, b in zip(grads, static_grads, strict=True))
        optim.step(grads, 8)
        if optim._graph is not None:
            if first_graph is None:
                first_graph = optim._graph
                first_stream = optim._stream
            else:
                assert optim._graph is first_graph
                assert optim._stream is first_stream

    torch.cuda.synchronize(cuda_device)
    assert first_graph is not None and first_stream is not None
    assert first_stream.cuda_stream != batch._capture_stream.cuda_stream
    assert all(torch.isfinite(p).all() for p in net.parameters())


@pytest.mark.cuda
@pytest.mark.parametrize(
    "cls",
    [
        EquivOptV5FeedbackResponseZero,
        EquivOptV5FeedbackResponse,
        EquivOptV5FeedbackResponseLevelZero,
        EquivOptV5FeedbackResponseLevel,
    ],
)
def test_cuda_infer_step_and_compiled_inference_parity(cuda_device, cls) -> None:
    """Verify eager _single_step, _infer_step, forward_packed_raw, and compiled inference match on CUDA."""
    MeshGraph, _, _ = _import_official()
    from nedo.state import History

    torch.manual_seed(53)
    net = (
        cls(width=32, n_vecs=6, depth=1, two_hop=False, local_scale_mode="damped", post_rms=True)
        .to(cuda_device)
        .eval()
    )
    _randomize_zero_params(net, seed=59)
    g_grid = _GridGraph.grid(6, 7, cuda_device)
    graph = MeshGraph(g_grid.neighbors, g_grid.row_ptr)
    n = 42
    grad = torch.randn(1, n, 3, device=cuda_device) * 4.0
    lg = torch.randn(1, n, 3, device=cuda_device) * 2.0
    lu = torch.randn(1, n, 3, device=cuda_device) * 1e-3
    ls = torch.full((1, 1, 3), math.log(2e-3), device=cuda_device)
    pinned = torch.zeros(n, dtype=torch.bool, device=cuda_device)
    pinned[[0, 11]] = True
    grad[:, pinned] = 1e25

    with torch.no_grad():
        u_s, h_s = net(gradient=grad, history=History(lg, lu, ls), pinned=pinned, graph=graph)
        u_i, ls_i, _ = net._infer_step(grad, lg, lu, ls, pinned, g_grid.neighbors, g_grid.row_ptr)
        u_p, ls_p, _ = net.forward_packed_raw(
            grad[0], lg[0], lu[0], ls, pinned, torch.tensor([n], device=cuda_device), torch.zeros(n, dtype=torch.long, device=cuda_device), graph
        )
        torch.testing.assert_close(u_i, u_s, atol=0.0, rtol=0.0)
        torch.testing.assert_close(ls_i, h_s.log_scale, atol=0.0, rtol=0.0)
        torch.testing.assert_close(u_p[None], u_s, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(ls_p, h_s.log_scale, atol=1e-5, rtol=1e-4)

        net.compile_for_inference()
        u_c, h_c = net(gradient=grad, history=History(lg, lu, ls), pinned=pinned, graph=graph)
        torch.testing.assert_close(u_c, u_s, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(h_c.log_scale, h_s.log_scale, atol=1e-5, rtol=1e-4)
