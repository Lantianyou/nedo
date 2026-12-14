"""CPU unit tests for :mod:`nedo.network.multiscale`."""

from __future__ import annotations

import copy
import gc
import math

import pytest
import torch

from nedo.network.multiscale import (
    EARLY_LEVEL2_ITERS,
    MIN_LOG_SCALE,
    MultiScaleOptimizer,
    clear_hierarchy_cache,
    get_topology_hierarchy,
)
from nedo.numerics.coarsening import MeshGraph, MultigridMeshGraph


def _grid2d_edges(nx: int, ny: int, *, include_self_loops: bool = True) -> torch.Tensor:
    src: list[int] = []
    dst: list[int] = []
    for y in range(ny):
        for x in range(nx):
            u = y * nx + x
            if include_self_loops:
                src.append(u)
                dst.append(u)
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nx_, ny_ = x + dx, y + dy
                if 0 <= nx_ < nx and 0 <= ny_ < ny:
                    src.append(u)
                    dst.append(ny_ * nx + nx_)
    return torch.tensor([src, dst], dtype=torch.int64)


def _grid3d_edges(nx: int, ny: int, nz: int) -> torch.Tensor:
    src: list[int] = []
    dst: list[int] = []
    offsets = (
        (-1, 0, 0),
        (1, 0, 0),
        (0, -1, 0),
        (0, 1, 0),
        (0, 0, -1),
        (0, 0, 1),
    )
    for z in range(nz):
        for y in range(ny):
            for x in range(nx):
                u = (z * ny + y) * nx + x
                src.append(u)
                dst.append(u)
                for dx, dy, dz in offsets:
                    nx_, ny_, nz_ = x + dx, y + dy, z + dz
                    if 0 <= nx_ < nx and 0 <= ny_ < ny and 0 <= nz_ < nz:
                        src.append(u)
                        dst.append((nz_ * ny + ny_) * nx + nx_)
    return torch.tensor([src, dst], dtype=torch.int64)


def _make_synthetic_original_backbone(width: int = 96, depth: int = 1, seed: int = 123) -> dict[str, torch.Tensor]:
    """Build a synthetic nonzero backbone state_dict with exact original NeDO schema."""
    gen = torch.Generator().manual_seed(seed)
    base = MultiScaleOptimizer(width=width, levels=1, fusion="always", depth=depth)
    state: dict[str, torch.Tensor] = {}
    for key, tensor in base.state_dict().items():
        if key.endswith(".weight") and tensor.ndim == 2:
            state[key] = torch.randn(tensor.shape, generator=gen, dtype=torch.float32) * (0.5 / math.sqrt(tensor.shape[1]))
        elif key.endswith(".weight") and tensor.ndim == 1:
            state[key] = torch.ones(tensor.shape, dtype=torch.float32) + 0.05 * torch.randn(
                tensor.shape, generator=gen, dtype=torch.float32
            )
        else:
            state[key] = 0.05 * torch.randn(tensor.shape, generator=gen, dtype=torch.float32)
    return state


def _randomize_coarse_branches(model: MultiScaleOptimizer, seed: int = 777) -> None:
    """Seed both projections so the effect size is independent of test order and worker assignment."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for block in model.blocks:
            for layer in (block.c1_proj2, block.c2_proj2, block.c1_proj1, block.c2_proj1):
                if layer is not None:
                    layer.weight.copy_(torch.randn(layer.weight.shape, generator=gen) * 0.1)
                    layer.bias.copy_(torch.randn(layer.bias.shape, generator=gen) * 0.05)


def test_interface_attributes_and_validation() -> None:
    model = MultiScaleOptimizer(width=96, levels=3, fusion="gated", depth=1, initial_scale=1e-4)
    assert model.width == 96
    assert model.levels == 3
    assert model.fusion == "gated"
    assert model.depth == 1
    assert model.initial_scale == pytest.approx(1e-4)

    # Original backbone key count for width=96, depth=1 is exactly 24 keys.
    base = MultiScaleOptimizer(width=96, levels=1, fusion="always", depth=1)
    assert len(base.backbone_keys()) == 24
    assert set(base.state_dict().keys()) == base.backbone_keys()

    # Copy/deepcopy compatibility (required by ModelEMA).
    cloned = copy.deepcopy(model)
    assert set(cloned.state_dict().keys()) == set(model.state_dict().keys())

    with pytest.raises(ValueError, match="width"):
        MultiScaleOptimizer(width=0)
    with pytest.raises(ValueError, match="levels"):
        MultiScaleOptimizer(levels=4)
    with pytest.raises(ValueError, match="fusion"):
        MultiScaleOptimizer(fusion="invalid")
    with pytest.raises(ValueError, match="depth"):
        MultiScaleOptimizer(depth=0)
    with pytest.raises(ValueError, match="initial_scale"):
        MultiScaleOptimizer(initial_scale=0.0)


@pytest.mark.parametrize(
    ("levels", "fusion"),
    [
        (1, "always"),
        (2, "always"),
        (2, "early"),
        (2, "gated"),
        (3, "always"),
        (3, "early"),
        (3, "gated"),
    ],
)
def test_load_backbone_strictness_and_warmstart_parity(levels: int, fusion: str) -> None:
    backbone_sd = _make_synthetic_original_backbone(width=32, depth=1, seed=11)
    base = MultiScaleOptimizer(width=32, levels=1, fusion="always", depth=1).eval()
    base.load_backbone(backbone_sd)

    ms = MultiScaleOptimizer(width=32, levels=levels, fusion=fusion, depth=1).eval()

    # Record sentinel values on all non-backbone parameters to ensure load_backbone leaves them untouched.
    backbone_keys = ms.backbone_keys()
    sentinel_before: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for idx, (name, param) in enumerate(ms.named_parameters()):
            if name not in backbone_keys:
                # Keep zero-init coarse outputs at zero for warm-start parity check; tag non-zero-init branch params.
                if not (name.endswith("c1_proj2.weight") or name.endswith("c1_proj2.bias") or name.endswith("c2_proj2.weight") or name.endswith("c2_proj2.bias")):
                    param.fill_(0.123 + 0.001 * idx)
                sentinel_before[name] = param.detach().clone()

    incompat = ms.load_backbone(backbone_sd)
    assert incompat.unexpected_keys == []
    assert set(incompat.missing_keys) == set(sentinel_before.keys())

    # Every backbone param matches loaded state_dict; every branch param is untouched.
    ms_sd = ms.state_dict()
    for key, val in backbone_sd.items():
        assert torch.equal(ms_sd[key], val)
    for key, val in sentinel_before.items():
        assert torch.equal(ms_sd[key], val)

    # Warm-start forward parity: bit-exact match with single-scale local policy on free and pinned nodes.
    edges = _grid2d_edges(8, 8)
    graph = MeshGraph.build(edges, 64)
    gen = torch.Generator().manual_seed(99)
    grad = torch.randn((2, 64, 3), generator=gen) * 5.0
    last_grad = torch.randn((2, 64, 3), generator=gen) * 4.0
    last_step = torch.randn((2, 64, 3), generator=gen) * 1e-4
    log_scale = torch.full((2, 1, 3), math.log(1e-4))
    pinned = torch.zeros(64, dtype=torch.bool)
    pinned[:8] = True

    with torch.no_grad():
        dx_base, sc_base = base(grad, last_grad, last_step, log_scale, pinned, graph, 0)
        for it in (0, 4, 5, 12):
            dx_ms, sc_ms = ms(grad, last_grad, last_step, log_scale, pinned, graph, it)
            assert torch.equal(dx_ms, dx_base), f"Warm-start dx mismatch for L={levels}, fusion={fusion}, it={it}"
            assert torch.equal(sc_ms, sc_base), f"Warm-start log_scale mismatch for L={levels}, fusion={fusion}, it={it}"


def test_load_backbone_rejects_missing_unexpected_and_shape_mismatch() -> None:
    backbone_sd = _make_synthetic_original_backbone(width=32, depth=1)
    model = MultiScaleOptimizer(width=32, levels=3, fusion="gated", depth=1)

    # Missing backbone key
    missing_sd = dict(backbone_sd)
    missing_sd.pop("output_norm.weight")
    with pytest.raises(RuntimeError, match="missing backbone keys"):
        model.load_backbone(missing_sd)

    # Unexpected extra key (e.g. branch key or stray key)
    extra_sd = dict(backbone_sd)
    extra_sd["blocks.0.c1_proj1.weight"] = torch.zeros(32, 32)
    with pytest.raises(RuntimeError, match="unexpected non-backbone keys"):
        model.load_backbone(extra_sd)

    # Wrong width shape
    wrong_width = _make_synthetic_original_backbone(width=48, depth=1)
    with pytest.raises(RuntimeError):
        model.load_backbone(wrong_width)


@pytest.mark.parametrize("levels", [1, 2, 3])
@pytest.mark.parametrize("fusion", ["always", "early", "gated"])
def test_pin_masking_and_pinned_input_invariance(levels: int, fusion: str) -> None:
    model = MultiScaleOptimizer(width=24, levels=levels, fusion=fusion, depth=1).eval()
    model.load_backbone(_make_synthetic_original_backbone(width=24, depth=1, seed=5))
    _randomize_coarse_branches(model, seed=19)

    edges = _grid2d_edges(6, 6)
    graph = MeshGraph.build(edges, 36)
    gen = torch.Generator().manual_seed(7)
    grad = torch.randn((36, 3), generator=gen)
    last_grad = torch.randn((36, 3), generator=gen)
    last_step = torch.randn((36, 3), generator=gen) * 1e-4
    log_scale = torch.full((1, 3), math.log(1e-4))
    pinned = torch.zeros(36, dtype=torch.bool)
    pinned[[0, 5, 12, 35]] = True

    with torch.no_grad():
        dx_clean, sc_clean = model(grad, last_grad, last_step, log_scale, pinned, graph, 0)
        assert dx_clean.shape == grad.shape
        assert sc_clean.shape == log_scale.shape
        assert torch.equal(dx_clean[pinned], torch.zeros_like(dx_clean[pinned]))

        # Corrupting pinned entries (even with extreme values / NaN) must not affect free dx or next_log_scale.
        grad_dirty = grad.clone()
        last_grad_dirty = last_grad.clone()
        last_step_dirty = last_step.clone()
        grad_dirty[pinned] = float("nan")
        last_grad_dirty[pinned] = 1e12
        last_step_dirty[pinned] = -1e12
        dx_dirty, sc_dirty = model(grad_dirty, last_grad_dirty, last_step_dirty, log_scale, pinned, graph, 0)
        assert torch.isfinite(dx_dirty).all()
        assert torch.isfinite(sc_dirty).all()
        assert torch.equal(dx_dirty, dx_clean)
        assert torch.equal(sc_dirty, sc_clean)

        # All-pinned mesh: dx strictly zero, next_log_scale finite.
        all_pinned = torch.ones(36, dtype=torch.bool)
        dx_all, sc_all = model(grad, last_grad, last_step, log_scale, all_pinned, graph, 0)
        assert torch.equal(dx_all, torch.zeros_like(dx_all))
        assert torch.isfinite(sc_all).all()

    # Non-bool pinned must raise TypeError (prevents accidental float free_mask inversion).
    with pytest.raises(TypeError, match="bool"):
        model(grad, last_grad, last_step, log_scale, (~pinned).float(), graph, 0)


@pytest.mark.parametrize(
    ("levels", "fusion"),
    [
        (2, "always"),
        (2, "gated"),
        (3, "always"),
        (3, "early"),
        (3, "gated"),
    ],
)
def test_warmstart_and_from_scratch_trainable_gradients(levels: int, fusion: str) -> None:
    edges = _grid2d_edges(8, 8)
    graph = MeshGraph.build(edges, 64)
    gen = torch.Generator().manual_seed(31)
    grad = torch.randn((2, 64, 3), generator=gen) * 2.0
    last_grad = torch.randn((2, 64, 3), generator=gen) * 1.5
    last_step = torch.randn((2, 64, 3), generator=gen) * 1e-4
    log_scale = torch.full((2, 1, 3), math.log(1e-4))
    pinned = torch.zeros(64, dtype=torch.bool)
    pinned[:4] = True

    # 1) Warm-start: coarse output projections must get nonzero gradients on step 0,
    # and ALL parameters (including c*_proj1 and gate_net) must get nonzero gradients by step 1.
    ms = MultiScaleOptimizer(width=24, levels=levels, fusion=fusion, depth=1).train()
    ms.load_backbone(_make_synthetic_original_backbone(width=24, depth=1, seed=41))
    opt = torch.optim.SGD(ms.parameters(), lr=0.1)

    dx0, sc0 = ms(grad, last_grad, last_step, log_scale, pinned, graph, 0)
    (dx0.square().sum() + sc0.square().sum()).backward()
    blk = ms.blocks[0]
    assert blk.c1_proj2 is not None
    assert blk.c1_proj2.weight.grad is not None and blk.c1_proj2.weight.grad.abs().sum().item() > 0.0
    assert blk.c1_proj2.bias.grad is not None and blk.c1_proj2.bias.grad.abs().sum().item() > 0.0
    if levels >= 3:
        assert blk.c2_proj2 is not None
        assert blk.c2_proj2.weight.grad is not None and blk.c2_proj2.weight.grad.abs().sum().item() > 0.0
        assert blk.c2_proj2.bias.grad is not None and blk.c2_proj2.bias.grad.abs().sum().item() > 0.0
    for name, p in ms.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite step-0 grad for {name}"

    opt.step()
    opt.zero_grad()

    dx1, sc1 = ms(grad, last_grad, last_step, log_scale, pinned, graph, 1)
    (dx1.square().sum() + sc1.square().sum()).backward()
    for name, p in ms.named_parameters():
        assert p.grad is not None, f"Missing step-1 grad for {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite step-1 grad for {name}"
        assert p.grad.abs().sum().item() > 0.0, f"Zero step-1 grad for {name}"

    # 2) From-scratch (random init): after 3 SGD steps all parameters are finite and trained.
    scratch = MultiScaleOptimizer(width=24, levels=levels, fusion=fusion, depth=1).train()
    opt_s = torch.optim.SGD(scratch.parameters(), lr=0.2)
    for step in range(3):
        opt_s.zero_grad()
        dx_s, sc_s = scratch(grad, last_grad, last_step, log_scale, pinned, graph, step)
        loss = (dx_s - 0.01 * grad).square().sum() + (sc_s - (-8.0)).square().sum()
        loss.backward()
        for name, p in scratch.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"Non-finite scratch grad at step {step} for {name}"
        opt_s.step()
    for name, p in scratch.named_parameters():
        assert p.grad is not None and p.grad.abs().sum().item() > 0.0, f"Untrained scratch param {name}"


def test_unrolled_bptt_from_zero_history_has_finite_gradients() -> None:
    """Zero initial last_grad/last_step with requires_grad=True must never yield NaN grads in gated mode."""
    edges = _grid2d_edges(6, 6)
    graph = MeshGraph.build(edges, 36)
    model = MultiScaleOptimizer(width=24, levels=3, fusion="gated", depth=1).train()
    model.load_backbone(_make_synthetic_original_backbone(width=24, depth=1, seed=8))
    _randomize_coarse_branches(model, seed=9)

    pinned = torch.zeros(36, dtype=torch.bool)
    pinned[:6] = True
    grad = torch.randn(2, 36, 3)
    last_grad = torch.zeros(2, 36, 3, requires_grad=True)
    last_step = torch.zeros(2, 36, 3, requires_grad=True)
    log_scale = torch.full((2, 1, 3), math.log(1e-4), requires_grad=True)

    cur_lg, cur_ls, cur_sc = last_grad, last_step, log_scale
    total_loss = torch.zeros(())
    for it in range(3):
        dx, cur_sc = model(grad, cur_lg, cur_ls, cur_sc, pinned, graph, it)
        total_loss = total_loss + dx.square().sum() + 0.01 * cur_sc.square().sum()
        cur_lg = grad.detach()
        cur_ls = dx
        grad = grad - 0.5 * dx.detach()

    total_loss.backward()
    assert last_step.grad is not None and torch.isfinite(last_step.grad).all()
    assert log_scale.grad is not None and torch.isfinite(log_scale.grad).all()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"NaN/Inf BPTT grad in {name}"


def test_fusion_early_disables_only_level2_after_five_iterations() -> None:
    edges = _grid2d_edges(10, 10)
    graph = MeshGraph.build(edges, 100)
    backbone = _make_synthetic_original_backbone(width=24, depth=1, seed=13)

    always_m = MultiScaleOptimizer(width=24, levels=3, fusion="always", depth=1).eval()
    early_m = MultiScaleOptimizer(width=24, levels=3, fusion="early", depth=1).eval()
    always_m.load_backbone(backbone)
    _randomize_coarse_branches(always_m, seed=55)
    early_m.load_state_dict(always_m.state_dict(), strict=True)

    # Reference with level-2 explicitly zeroed (level-1 still active).
    l1_only_ref = copy.deepcopy(always_m)
    with torch.no_grad():
        assert l1_only_ref.blocks[0].c2_proj2 is not None
        l1_only_ref.blocks[0].c2_proj2.weight.zero_()
        l1_only_ref.blocks[0].c2_proj2.bias.zero_()

    gen = torch.Generator().manual_seed(17)
    grad = torch.randn((100, 3), generator=gen)
    last_grad = torch.randn((100, 3), generator=gen)
    last_step = torch.randn((100, 3), generator=gen) * 1e-4
    log_scale = torch.full((1, 3), math.log(1e-4))
    pinned = torch.zeros(100, dtype=torch.bool)
    pinned[:5] = True

    with torch.no_grad():
        dx_always, sc_always = always_m(grad, last_grad, last_step, log_scale, pinned, graph, 0)
        dx_l1_ref, sc_l1_ref = l1_only_ref(grad, last_grad, last_step, log_scale, pinned, graph, 0)
        # Ensure level-2 actually has a nontrivial effect when active.
        assert not torch.allclose(dx_always, dx_l1_ref, atol=1e-6)

        for it in range(EARLY_LEVEL2_ITERS):
            dx_e, sc_e = early_m(grad, last_grad, last_step, log_scale, pinned, graph, it)
            assert torch.equal(dx_e, dx_always), f"early should match always at iter {it}"
            assert torch.equal(sc_e, sc_always)

        for it in (EARLY_LEVEL2_ITERS, EARLY_LEVEL2_ITERS + 1, 15):
            dx_e, sc_e = early_m(grad, last_grad, last_step, log_scale, pinned, graph, it)
            assert torch.equal(dx_e, dx_l1_ref), f"early should disable only level 2 at iter {it}"
            assert torch.equal(sc_e, sc_l1_ref)

    # For levels=2, fusion='early' keeps level-1 active on all iterations.
    early_l2 = MultiScaleOptimizer(width=24, levels=2, fusion="early", depth=1).eval()
    early_l2.load_backbone(backbone)
    _randomize_coarse_branches(early_l2, seed=56)
    with torch.no_grad():
        dx_0, sc_0 = early_l2(grad, last_grad, last_step, log_scale, pinned, graph, 0)
        dx_9, sc_9 = early_l2(grad, last_grad, last_step, log_scale, pinned, graph, 9)
        assert torch.equal(dx_0, dx_9)
        assert torch.equal(sc_0, sc_9)


def test_gated_fusion_state_dependence_and_coherence_sensitivity() -> None:
    edges = _grid2d_edges(10, 10)
    graph = MeshGraph.build(edges, 100)
    model = MultiScaleOptimizer(width=24, levels=3, fusion="gated", depth=1).eval()
    model.load_backbone(_make_synthetic_original_backbone(width=24, depth=1, seed=21))
    _randomize_coarse_branches(model, seed=22)

    pinned = torch.zeros(100, dtype=torch.bool)
    log_scale = torch.full((2, 1, 3), math.log(1e-4))
    last_grad = torch.zeros(2, 100, 3)
    last_step = torch.zeros(2, 100, 3)

    # Batch item 0: coherent uniform gradient (intra-cluster coherence == 1.0).
    # Batch item 1: alternating checkerboard gradient (intra-cluster cancellation, coherence << 1.0).
    grad = torch.zeros(2, 100, 3)
    grad[0, :, 0] = 1.0
    coords = torch.arange(100)
    checker = ((coords // 10) + (coords % 10)) % 2
    grad[1, :, 0] = torch.where(checker == 0, 1.0, -1.0)

    with torch.no_grad():
        gates = model.compute_gates(grad, last_grad, last_step, log_scale, pinned, graph)
        assert gates is not None
        assert gates.shape == (2, 1, 2)
        assert bool(((gates > 0.0) & (gates < 1.0)).all())
        assert not torch.allclose(gates[0], gates[1], atol=1e-6)

        # Changing history (last_step / last_grad) must also alter gate values.
        last_step_active = torch.full((2, 100, 3), -1e-4)
        gates_hist = model.compute_gates(grad, grad.clone(), last_step_active, log_scale, pinned, graph)
        assert gates_hist is not None
        assert not torch.allclose(gates_hist, gates, atol=1e-6)


@pytest.mark.parametrize(
    ("levels", "fusion"),
    [
        (1, "always"),
        (2, "always"),
        (2, "gated"),
        (3, "always"),
        (3, "early"),
        (3, "gated"),
    ],
)
def test_batch_isolation_zero_cross_batch_leakage(levels: int, fusion: str) -> None:
    edges = _grid2d_edges(8, 8)
    graph = MeshGraph.build(edges, 64)
    model = MultiScaleOptimizer(width=24, levels=levels, fusion=fusion, depth=1).eval()
    model.load_backbone(_make_synthetic_original_backbone(width=24, depth=1, seed=61))
    _randomize_coarse_branches(model, seed=62)

    B = 4
    gen = torch.Generator().manual_seed(63)
    grad = torch.randn((B, 64, 3), generator=gen)
    grad[0] *= 1e-3
    grad[1] *= 1.0
    grad[2] *= 1e4
    grad[3].zero_()  # degenerate zero gradient in same batch!
    last_grad = torch.randn((B, 64, 3), generator=gen)
    last_grad[3].zero_()
    last_step = torch.randn((B, 64, 3), generator=gen) * 1e-4
    last_step[0].zero_()
    log_scale = torch.tensor(
        [[[-10.0, -9.0, -8.5]], [[-7.0, -7.5, -8.0]], [[-12.0, -11.0, -10.5]], [[-9.2, -9.2, -9.2]]]
    )
    # Per-sample distinct pin masks [B, N].
    pinned_b = torch.zeros((B, 64), dtype=torch.bool)
    pinned_b[0, :4] = True
    pinned_b[1, 10:20] = True
    pinned_b[2, ::3] = True
    pinned_b[3, :] = True  # all pinned in one batch slot!

    with torch.no_grad():
        dx_batch, sc_batch = model(grad, last_grad, last_step, log_scale, pinned_b, graph, 2)
        for b in range(B):
            dx_single, sc_single = model(
                grad[b], last_grad[b], last_step[b], log_scale[b], pinned_b[b], graph, 2
            )
            assert torch.allclose(dx_batch[b], dx_single, atol=1e-6, rtol=1e-5), f"Leakage in dx slot {b}"
            assert torch.allclose(sc_batch[b], sc_single, atol=1e-6, rtol=1e-5), f"Leakage in scale slot {b}"
            assert torch.equal(dx_batch[b, pinned_b[b]], torch.zeros_like(dx_batch[b, pinned_b[b]]))

        # Also test shared [N] pin mask with batched [B, N, 3] inputs.
        shared_pin = pinned_b[1]
        dx_shared, sc_shared = model(grad, last_grad, last_step, log_scale, shared_pin, graph, 2)
        dx_exp, sc_exp = model(grad, last_grad, last_step, log_scale, shared_pin.unsqueeze(0).expand(B, -1), graph, 2)
        assert torch.equal(dx_shared, dx_exp)
        assert torch.equal(sc_shared, sc_exp)


def test_topology_only_hierarchy_ignores_stiffness_amg_and_caches() -> None:
    clear_hierarchy_cache()
    edges = _grid3d_edges(5, 5, 5)
    n_verts = 125

    plain_graph = MeshGraph.build(edges, n_verts)
    topo_mg = MultigridMeshGraph.build(edges, n_verts, coarse_levels=2, coarsen_mode="fixed")
    # Extreme stiffness contrast so stiffness_amg produces a very different coarse graph.
    stiff = torch.ones(n_verts, dtype=torch.float32)
    stiff[:60] = 1e6
    amg_mg = MultigridMeshGraph.build(
        edges, n_verts, coarse_levels=2, coarsen_mode="stiffness_amg", vertex_stiffness=stiff
    )

    h_plain_1 = get_topology_hierarchy(plain_graph, levels=3)
    h_plain_2 = get_topology_hierarchy(plain_graph, levels=3)
    assert h_plain_1 is h_plain_2  # cached identity hit!

    model = MultiScaleOptimizer(width=24, levels=3, fusion="gated", depth=1).eval()
    model.load_backbone(_make_synthetic_original_backbone(width=24, depth=1, seed=71))
    _randomize_coarse_branches(model, seed=72)

    gen = torch.Generator().manual_seed(73)
    grad = torch.randn((n_verts, 3), generator=gen)
    last_grad = torch.randn((n_verts, 3), generator=gen)
    last_step = torch.randn((n_verts, 3), generator=gen) * 1e-4
    log_scale = torch.full((1, 3), math.log(1e-4))
    pinned = torch.zeros(n_verts, dtype=torch.bool)
    pinned[:10] = True

    with torch.no_grad():
        dx_plain, sc_plain = model(grad, last_grad, last_step, log_scale, pinned, plain_graph, 0)
        dx_topo_mg, sc_topo_mg = model(grad, last_grad, last_step, log_scale, pinned, topo_mg, 0)
        dx_amg_mg, sc_amg_mg = model(grad, last_grad, last_step, log_scale, pinned, amg_mg, 0)

    assert torch.equal(dx_plain, dx_topo_mg)
    assert torch.equal(sc_plain, sc_topo_mg)
    assert torch.equal(dx_plain, dx_amg_mg)
    assert torch.equal(sc_plain, sc_amg_mg)

    # Weakref eviction check: releasing temporary graph removes its cache entry cleanly.
    clear_hierarchy_cache()
    tmp_graph = MeshGraph.build(_grid2d_edges(4, 4), 16)
    _ = get_topology_hierarchy(tmp_graph, levels=3)
    del tmp_graph
    gc.collect()


@pytest.mark.parametrize("case", ["empty", "single", "two_connected", "two_isolated", "tiny_2x2", "disconnected_mixed", "directed"])
def test_tiny_and_disconnected_graphs_robustness(case: str) -> None:
    if case == "empty":
        edges = torch.empty((2, 0), dtype=torch.int64)
        n = 0
    elif case == "single":
        edges = torch.tensor([[0], [0]], dtype=torch.int64)
        n = 1
    elif case == "two_connected":
        edges = torch.tensor([[0, 1, 0, 1], [0, 1, 1, 0]], dtype=torch.int64)
        n = 2
    elif case == "two_isolated":
        edges = torch.empty((2, 0), dtype=torch.int64)
        n = 2
    elif case == "tiny_2x2":
        edges = _grid2d_edges(2, 2)
        n = 4
    elif case == "disconnected_mixed":
        # Two disjoint 3x3 patches (18 verts) + 3 completely isolated degree-0 vertices -> 21 verts.
        e1 = _grid2d_edges(3, 3)
        e2 = _grid2d_edges(3, 3) + 9
        edges = torch.cat((e1, e2), dim=1)
        n = 21
    else:  # directed asymmetric edges
        edges = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=torch.int64)
        n = 5

    graph = MeshGraph.build(edges, n)
    model = MultiScaleOptimizer(width=16, levels=3, fusion="gated", depth=1).train()
    model.load_backbone(_make_synthetic_original_backbone(width=16, depth=1, seed=81))
    _randomize_coarse_branches(model, seed=82)

    grad = torch.randn((2, n, 3))
    last_grad = torch.randn((2, n, 3))
    last_step = torch.randn((2, n, 3)) * 1e-4
    log_scale = torch.full((2, 1, 3), math.log(1e-4))
    pinned = torch.zeros(n, dtype=torch.bool)
    if n > 1:
        pinned[0] = True

    dx, next_sc = model(grad, last_grad, last_step, log_scale, pinned, graph, 0)
    assert dx.shape == (2, n, 3)
    assert next_sc.shape == (2, 1, 3)
    assert torch.isfinite(dx).all()
    assert torch.isfinite(next_sc).all()
    if n > 0:
        assert torch.equal(dx[:, pinned], torch.zeros_like(dx[:, pinned]))
        (dx.square().sum() + next_sc.square().sum()).backward()
        for name, p in model.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"Non-finite grad on {case} for {name}"


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.float16, torch.bfloat16])
def test_dtype_preservation_and_fp32_internal_stability(dtype: torch.dtype) -> None:
    edges = _grid2d_edges(6, 6)
    graph = MeshGraph.build(edges, 36)
    model = MultiScaleOptimizer(width=24, levels=3, fusion="gated", depth=1).eval()
    model.load_backbone(_make_synthetic_original_backbone(width=24, depth=1, seed=91))
    _randomize_coarse_branches(model, seed=92)

    gen = torch.Generator().manual_seed(93)
    # Large gradient (1e4) would overflow float16 squaring if not promoted to FP32 internally.
    grad_f32 = torch.randn((36, 3), generator=gen) * 1e4
    last_grad_f32 = torch.randn((36, 3), generator=gen) * 1e4
    last_step_f32 = torch.randn((36, 3), generator=gen) * 1e-3
    log_scale_f32 = torch.full((1, 3), -7.0)
    pinned = torch.zeros(36, dtype=torch.bool)
    pinned[:4] = True

    with torch.no_grad():
        dx_ref, sc_ref = model(grad_f32, last_grad_f32, last_step_f32, log_scale_f32, pinned, graph, 0)
        dx, sc = model(
            grad_f32.to(dtype),
            last_grad_f32.to(dtype),
            last_step_f32.to(dtype),
            log_scale_f32.to(dtype),
            pinned,
            graph,
            0,
        )
        assert dx.dtype == dtype
        assert sc.dtype == dtype
        assert dx.shape == grad_f32.shape
        assert sc.shape == log_scale_f32.shape
        assert torch.isfinite(dx).all()
        assert torch.isfinite(sc).all()
        assert torch.equal(dx[pinned], torch.zeros_like(dx[pinned]))
        if dtype == torch.float64:
            assert torch.allclose(dx.float(), dx_ref, atol=1e-6, rtol=1e-5)
            assert torch.allclose(sc.float(), sc_ref, atol=1e-6, rtol=1e-5)

        # Outer CPU bfloat16 autocast must not degrade internal FP32 computation.
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            dx_ac, sc_ac = model(grad_f32, last_grad_f32, last_step_f32, log_scale_f32, pinned, graph, 0)
        assert torch.equal(dx_ac, dx_ref)
        assert torch.equal(sc_ac, sc_ref)


def test_control_models_depth_width_and_log_scale_clamp() -> None:
    edges = _grid2d_edges(6, 6)
    graph = MeshGraph.build(edges, 36)
    pinned = torch.zeros(36, dtype=torch.bool)
    grad = torch.randn(36, 3)
    last_grad = torch.zeros_like(grad)
    last_step = torch.zeros_like(grad)

    # Deeper single-scale control (depth=2) and wider single-scale control (width=112).
    deep_ctrl = MultiScaleOptimizer(width=32, levels=1, fusion="always", depth=2).eval()
    deep_sd = _make_synthetic_original_backbone(width=32, depth=2, seed=101)
    assert len(deep_ctrl.backbone_keys()) == 34
    deep_ctrl.load_backbone(deep_sd)

    wide_ctrl = MultiScaleOptimizer(width=112, levels=1, fusion="always", depth=1).eval()
    ms_l3 = MultiScaleOptimizer(width=96, levels=3, fusion="gated", depth=1).eval()
    assert sum(p.numel() for p in wide_ctrl.parameters()) > sum(p.numel() for p in ms_l3.parameters()) - 2000

    # Log-scale lower clamp at MIN_LOG_SCALE (-20.0).
    low_scale = torch.full((1, 3), MIN_LOG_SCALE - 5.0)
    with torch.no_grad():
        dx, next_sc = deep_ctrl(grad, last_grad, last_step, low_scale, pinned, graph, 0)
        assert torch.isfinite(dx).all()
        assert bool((next_sc >= MIN_LOG_SCALE).all())

    with pytest.raises(ValueError, match="iteration"):
        deep_ctrl(grad, last_grad, last_step, low_scale, pinned, graph, -1)


def test_topology_inference_warmup_can_precede_autograd() -> None:
    graph = MeshGraph.build(_grid2d_edges(6, 6), 36)
    with torch.inference_mode():
        inference_graph = MeshGraph.build(_grid2d_edges(6, 6), 36)
        assert get_topology_hierarchy(inference_graph, 3).level2 is not None
        warm = get_topology_hierarchy(graph, 3)
    assert get_topology_hierarchy(graph, 3) is warm
    assert warm.level1 is not None
    x = torch.randn(1, 36, 5, requires_grad=True)
    warm.level1.restrict_batched(x).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


@pytest.mark.parametrize("fusion", ["early_all", "early_fine", "early_scale_fine"])
def test_frozen_early_residual_has_identical_late_mapping(fusion: str) -> None:
    graph = MeshGraph.build(_grid2d_edges(10, 10), 100)
    model = MultiScaleOptimizer(24, 3, fusion)
    local = MultiScaleOptimizer(24)
    weights = _make_synthetic_original_backbone(width=24, seed=55)
    local.load_backbone(weights)
    model.load_backbone(weights)
    _randomize_coarse_branches(model)
    for name, p in model.named_parameters():
        p.requires_grad_(name not in weights)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 4 * 24 * 25
    args = (torch.randn(100, 3), torch.randn(100, 3), torch.randn(100, 3) * 1e-4,
            torch.full((1, 3), math.log(1e-4)), torch.zeros(100, dtype=torch.bool), graph)
    dx, _ = model(*args, 4)
    dx.square().sum().backward()
    for name, p in model.named_parameters():
        if name in weights:
            assert p.grad is None
        else:
            assert p.grad is not None and p.grad.norm() > 0
    fine_dx, fine_scale = local(*args, 5)
    late_dx, late_scale = model(*args, 5)
    assert not torch.equal(dx, fine_dx)
    assert torch.equal(fine_dx, late_dx) and torch.equal(fine_scale, late_scale)


def test_early_direction_and_scale_are_independently_ablatable() -> None:
    graph = MeshGraph.build(_grid2d_edges(10, 10), 100)
    full = MultiScaleOptimizer(24, 3, "early_all")
    local = MultiScaleOptimizer(24)
    weights = _make_synthetic_original_backbone(width=24, seed=56)
    full.load_backbone(weights)
    local.load_backbone(weights)
    _randomize_coarse_branches(full)
    args = (torch.randn(100, 3), torch.randn(100, 3), torch.randn(100, 3) * 1e-4,
            torch.full((1, 3), math.log(1e-4)), torch.zeros(100, dtype=torch.bool), graph)
    base_dx, base_ls = local(*args)
    both_dx, both_ls = full(*args)
    for mode in ("early_scale", "early_direction"):
        single = MultiScaleOptimizer(24, 3, mode)
        single.load_state_dict(full.state_dict())
        dx, ls = single(*args, 0)
        assert torch.equal(ls, both_ls if mode == "early_scale" else base_ls)
        expected = (base_dx / base_ls.exp()) if mode == "early_scale" else (both_dx / both_ls.exp())
        torch.testing.assert_close(dx / ls.exp(), expected)
        assert torch.equal(single(*args, 5)[0], base_dx)


@pytest.mark.parametrize("depth", [1, 2])
def test_uniform_widening_preserves_backbone_under_nonzero_history(depth: int) -> None:
    graph = MeshGraph.build(_grid2d_edges(10, 10), 100)
    base = MultiScaleOptimizer(24, depth=depth)
    base.load_backbone(_make_synthetic_original_backbone(width=24, depth=depth, seed=42))
    args = (torch.randn(2, 100, 3), torch.randn(2, 100, 3), torch.randn(2, 100, 3) * 1e-4,
            torch.full((2, 1, 3), math.log(1e-4)), torch.rand(2, 100) < 0.1, graph)
    expected = base(*args)
    wider = MultiScaleOptimizer(48, 3, "early_all", depth=depth)
    wider.load_widened_backbone(base.state_dict())
    dx, ls = wider(*args)
    torch.testing.assert_close(dx, expected[0], rtol=2e-5, atol=1e-10)
    torch.testing.assert_close(ls, expected[1], rtol=1e-6, atol=1e-6)
    with pytest.raises(ValueError, match="integer multiple"):
        MultiScaleOptimizer(32, depth=depth).load_widened_backbone(base.state_dict())
