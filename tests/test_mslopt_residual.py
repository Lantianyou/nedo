"""CPU unit tests for research/mslopt/residual_loss.py on analytic quadratics."""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from nedo.network.multiscale import MultiScaleOptimizer
from nedo.numerics.coarsening import MeshGraph

_LOSS_PATH = Path(__file__).resolve().parents[1] / "research" / "mslopt" / "residual_loss.py"


def _load_residual_loss_module() -> Any:
    spec = importlib.util.spec_from_file_location("mslopt_residual_loss", _LOSS_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


_MOD = _load_residual_loss_module()
compute_residual_loss = _MOD.compute_residual_loss


class _QuadraticPool:
    """Analytic batched SPD quadratic ``E(x) = 0.5 * (x - x*)^T A (x - x*)`` on CPU."""

    def __init__(
        self,
        hessians: torch.Tensor,
        x_star: torch.Tensor,
        *,
        const_grad_slots: set[int] | None = None,
        nan_probe_slots: set[int] | None = None,
        nan_pinned_slots: set[int] | None = None,
        pinned: torch.Tensor | None = None,
    ) -> None:
        # hessians: [B, 3N, 3N], x_star: [B, N, 3]
        self.hessians = hessians
        self.x_star = x_star
        self.const_grad_slots = const_grad_slots or set()
        self.nan_probe_slots = nan_probe_slots or set()
        self.nan_pinned_slots = nan_pinned_slots or set()
        self.pinned = pinned
        self.grad_calls = 0
        self.probe_inputs: list[torch.Tensor] = []

    def compute_grads(self, x: torch.Tensor) -> torch.Tensor:
        self.grad_calls += 1
        self.probe_inputs.append(x.detach().clone())
        batch, n_verts, _ = x.shape
        diff = (x - self.x_star).reshape(batch, n_verts * 3, 1)
        g = torch.bmm(self.hessians, diff).reshape(batch, n_verts, 3)
        for s in self.const_grad_slots:
            g[s] = torch.ones_like(g[s])
        for s in self.nan_probe_slots:
            if self.grad_calls == 1:
                g[s] = float("nan")
        if self.pinned is not None:
            for s in self.nan_pinned_slots:
                g[s, self.pinned[s]] = float("nan")
        return g


def _make_spd_hessians(
    batch: int,
    n_verts: int,
    *,
    cond: float = 50.0,
    scale: float = 1.0,
    dtype: torch.dtype = torch.float64,
    seed: int = 0,
) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    dim = 3 * n_verts
    mats: list[torch.Tensor] = []
    eigs = torch.logspace(0.0, math.log10(cond), dim, dtype=dtype) * scale
    for _ in range(batch):
        raw = torch.randn((dim, dim), generator=gen, dtype=dtype)
        q, _ = torch.linalg.qr(raw)
        mats.append((q * eigs.unsqueeze(0)) @ q.T)
    return torch.stack(mats, dim=0)


def _make_grid_graph(nx: int, ny: int) -> MeshGraph:
    src: list[int] = []
    dst: list[int] = []

    def _add(u: int, v: int) -> None:
        src.extend((u, v))
        dst.extend((v, u))

    for j in range(ny):
        for i in range(nx):
            u = j * nx + i
            if i + 1 < nx:
                _add(u, u + 1)
            if j + 1 < ny:
                _add(u, u + nx)
    edges = torch.tensor([src, dst], dtype=torch.long)
    return MeshGraph.build(edges, nx * ny)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_exact_analytic_quadratic_gradient_direction_and_scale(dtype: torch.dtype) -> None:
    """Central-FD surrogate matches true grad of ||g_free(x_next)||_2 for both heads."""
    torch.manual_seed(7)
    batch, n_verts = 3, 6
    hess = _make_spd_hessians(batch, n_verts, cond=100.0, dtype=dtype, seed=11)
    x_star = torch.randn((batch, n_verts, 3), dtype=dtype) * 0.3
    x0 = torch.randn((batch, n_verts, 3), dtype=dtype) * 0.5
    pinned = torch.zeros((batch, n_verts), dtype=torch.bool)
    pinned[:, 0] = True
    free_f = (~pinned).to(dtype=dtype).unsqueeze(-1)

    direction_base = torch.tanh(torch.randn((batch, n_verts, 3), dtype=dtype))
    log_scale_base = torch.tensor(
        [[[-4.0, -3.5, -4.5]], [[-3.0, -3.2, -2.8]], [[-5.0, -4.0, -3.0]]], dtype=dtype
    )

    # 1. Exact analytical residual norm ||g_free(x0 + dx_free)||_2 via autograd.
    dir_ref = direction_base.clone().requires_grad_(True)
    ls_ref = log_scale_base.clone().requires_grad_(True)
    dx_ref = (ls_ref.exp() * dir_ref) * free_f
    x_next_ref = x0 + dx_ref
    g_next_ref = torch.bmm(
        hess, (x_next_ref - x_star).reshape(batch, 3 * n_verts, 1)
    ).reshape(batch, n_verts, 3)
    res_norm_ref = (g_next_ref * free_f).norm(dim=(1, 2))
    res_norm_ref.sum().backward()
    assert dir_ref.grad is not None and ls_ref.grad is not None

    # 2. Stand-alone W=1 residual loss with exactly two detached probes.
    pool = _QuadraticPool(hess, x_star)
    dir_fd = direction_base.clone().requires_grad_(True)
    ls_fd = log_scale_base.clone().requires_grad_(True)
    dx_fd = (ls_fd.exp() * dir_fd) * free_f
    x_next = (x0 + dx_fd).detach()
    with torch.no_grad():
        g_next = pool.compute_grads(x_next)
    pool.grad_calls = 0
    pool.probe_inputs.clear()

    loss, valid = compute_residual_loss(
        pool=pool,
        dx_free=dx_fd,
        next_log_scale=ls_fd,
        g_next=g_next,
        x_next=x_next,
        free_f=free_f,
    )
    assert loss is not None
    assert bool(valid.all())
    assert pool.grad_calls == 2
    assert not pool.probe_inputs[0].requires_grad
    assert not pool.probe_inputs[1].requires_grad

    # Probe symmetry around x_next and zero perturbation on pinned vertices.
    midpoint = 0.5 * (pool.probe_inputs[0] + pool.probe_inputs[1])
    tol_mid = 1e-5 if dtype == torch.float32 else 1e-12
    assert torch.allclose(midpoint, x_next, atol=tol_mid)
    assert torch.equal(pool.probe_inputs[0][:, 0], x_next[:, 0])
    assert torch.equal(pool.probe_inputs[1][:, 0], x_next[:, 0])

    # Loss is bounded in [-1, 1].
    assert abs(float(loss.item())) <= 1.0 + 1e-6

    loss.backward()
    assert dir_fd.grad is not None and ls_fd.grad is not None
    assert torch.all(dir_fd.grad[:, 0] == 0.0)

    min_cos = 0.999 if dtype == torch.float32 else 0.999999
    for b in range(batch):
        cos_dir = F.cosine_similarity(
            dir_fd.grad[b].reshape(-1), dir_ref.grad[b].reshape(-1), dim=0
        )
        cos_ls = F.cosine_similarity(
            ls_fd.grad[b].reshape(-1), ls_ref.grad[b].reshape(-1), dim=0
        )
        assert float(cos_dir.item()) > min_cos
        assert float(cos_ls.item()) > min_cos


def test_scale_head_undershoot_overshoot_and_minimal_residual_step() -> None:
    """Scale gradient increases step below minimal-residual optimum and decreases above it."""
    # Diagonal ill-conditioned quadratic: minimal-residual step s_R* = (g^T A g)/(g^T A^2 g)
    # differs sharply from Cauchy energy step s_E* = (g^T g)/(g^T A g).
    diag = torch.tensor([1.0, 1.0, 1.0, 100.0, 100.0, 100.0], dtype=torch.float64)
    hess = torch.diag(diag).unsqueeze(0)
    x_star = torch.zeros((1, 2, 3), dtype=torch.float64)
    x0 = torch.tensor([[[10.0, 10.0, 10.0], [0.02, 0.02, 0.02]]], dtype=torch.float64)
    free_f = torch.ones((1, 2, 1), dtype=torch.float64)

    g0 = (hess[0] @ x0.reshape(6)).reshape(1, 2, 3)
    d_sd = -g0 / g0.abs().amax()  # steepest descent direction (bounded in [-1, 1])
    ad = (hess[0] @ d_sd.reshape(6)).reshape(1, 2, 3)
    # Optimal residual step along d_sd: argmin_s ||g0 + s * A d||_2 = -(g0^T A d) / ||A d||^2
    s_opt_res = float(-(g0 * ad).sum() / ad.square().sum())
    # Optimal energy step along d_sd: argmin_s E(x0 + s d) = -(g0^T d) / (d^T A d)
    s_opt_energy = float(-(g0 * d_sd).sum() / (d_sd * ad).sum())
    assert s_opt_res < 0.5 * s_opt_energy  # confirm energy & residual optima differ

    pool = _QuadraticPool(hess, x_star)

    def _scale_grad_at(step_s: float) -> float:
        ls = torch.full((1, 1, 3), math.log(step_s), dtype=torch.float64, requires_grad=True)
        dx = ls.exp() * d_sd
        x_next = (x0 + dx).detach()
        with torch.no_grad():
            g_next = pool.compute_grads(x_next)
        loss, valid = compute_residual_loss(
            pool=pool,
            dx_free=dx,
            next_log_scale=ls,
            g_next=g_next,
            x_next=x_next,
            free_f=free_f,
        )
        assert loss is not None and bool(valid.all())
        loss.backward()
        assert ls.grad is not None
        return float(ls.grad.sum().item())

    # Undershoot s < s_opt_res -> negative grad (descent increases scale).
    assert _scale_grad_at(0.5 * s_opt_res) < -1e-4
    # Overshoot s > s_opt_res (including at energy optimum!) -> positive grad (descent shrinks scale).
    assert _scale_grad_at(1.5 * s_opt_res) > 1e-4
    assert _scale_grad_at(s_opt_energy) > 1e-4


def test_stiffness_scale_invariance_and_bound() -> None:
    """Loss stays in [-1, 1] and normalized gradient is invariant across 1e-4..1e6 stiffness."""
    torch.manual_seed(3)
    n_verts = 5
    x0 = torch.randn((2, n_verts, 3), dtype=torch.float64) * 0.4
    x_star = torch.randn((2, n_verts, 3), dtype=torch.float64) * 0.4
    free_f = torch.ones((2, n_verts, 1), dtype=torch.float64)
    direction = torch.tanh(torch.randn((2, n_verts, 3), dtype=torch.float64))
    log_scale = torch.full((2, 1, 3), math.log(1e-3), dtype=torch.float64)

    ref_unit_grad: torch.Tensor | None = None
    for stiffness in (1e-4, 1.0, 1e6):
        hess = _make_spd_hessians(2, n_verts, cond=20.0, scale=stiffness, dtype=torch.float64, seed=5)
        pool = _QuadraticPool(hess, x_star)
        dx = (log_scale.exp() * direction).clone().requires_grad_(True)
        x_next = (x0 + dx).detach()
        with torch.no_grad():
            g_next = pool.compute_grads(x_next)
        loss, valid = compute_residual_loss(
            pool=pool,
            dx_free=dx,
            next_log_scale=log_scale,
            g_next=g_next,
            x_next=x_next,
            free_f=free_f,
        )
        assert loss is not None and bool(valid.all())
        assert abs(float(loss.item())) <= 1.0 + 1e-6
        loss.backward()
        assert dx.grad is not None
        unit_g = dx.grad / dx.grad.norm(dim=(1, 2), keepdim=True)
        if ref_unit_grad is None:
            ref_unit_grad = unit_g.detach()
        else:
            assert torch.allclose(unit_g, ref_unit_grad, atol=1e-6)


def test_invalid_zero_nan_pinned_and_bad_probe_slots_isolated() -> None:
    """Corrupt/zero/pinned/flat/bad-probe slots are masked cleanly with zero grad leakage."""
    torch.manual_seed(19)
    batch, n_verts = 9, 4
    hess = _make_spd_hessians(batch, n_verts, cond=10.0, dtype=torch.float32, seed=23)
    x_star = torch.randn((batch, n_verts, 3), dtype=torch.float32) * 0.2
    x_next = torch.randn((batch, n_verts, 3), dtype=torch.float32) * 0.3
    pinned = torch.zeros((batch, n_verts), dtype=torch.bool)
    pinned[:, 0] = True
    # Slot 5: all vertices pinned.
    pinned[5, :] = True
    free_f = (~pinned).float().unsqueeze(-1)

    # Slot 1: converged (g_next == 0).
    x_next[1] = x_star[1]
    # Slot 4: position blowup.
    x_next[4] = 100.0

    pool = _QuadraticPool(
        hess,
        x_star,
        const_grad_slots={6},   # Slot 6: zero curvature (H u = 0)
        nan_probe_slots={7},    # Slot 7: probe returns NaN
        nan_pinned_slots={8},   # Slot 8: NaN only on pinned vertex -> still valid!
        pinned=pinned,
    )
    with torch.no_grad():
        g_next = pool.compute_grads(x_next)
    # Slot 3: NaN in g_next on a free vertex.
    g_next[3, 1, 0] = float("nan")
    pool.grad_calls = 0

    ls = torch.full((batch, 1, 3), -4.0, dtype=torch.float32, requires_grad=True)
    raw_dir = torch.tanh(torch.randn((batch, n_verts, 3), dtype=torch.float32)).requires_grad_(True)
    dx_base = (ls.exp() * raw_dir) * free_f
    # Slot 2: inject NaN directly into dx_free after scale*dir (testing compute_residual_loss
    # isolation without an upstream 0*NaN inside the caller's mul node).
    nan_slot = torch.zeros_like(dx_base)
    nan_slot[2, 1, 0] = float("nan")
    dx_free = dx_base + nan_slot
    dx_free.retain_grad()

    loss, valid = compute_residual_loss(
        pool=pool,
        dx_free=dx_free,
        next_log_scale=ls,
        g_next=g_next,
        x_next=x_next,
        free_f=free_f,
    )
    expected_valid = torch.tensor(
        [True, False, False, False, False, False, False, False, True], dtype=torch.bool
    )
    assert torch.equal(valid, expected_valid)
    assert loss is not None and bool(torch.isfinite(loss))
    assert pool.grad_calls == 2

    loss.backward()
    assert dx_free.grad is not None and raw_dir.grad is not None and ls.grad is not None
    assert bool(torch.isfinite(dx_free.grad).all())
    assert bool(torch.isfinite(raw_dir.grad).all())
    assert bool(torch.isfinite(ls.grad).all())

    # Invalid slots and pinned vertices must receive exact zero gradient.
    for b in range(batch):
        if expected_valid[b]:
            assert float(raw_dir.grad[b, 1:].norm().item()) > 0.0
            assert float(ls.grad[b].norm().item()) > 0.0
            assert torch.all(raw_dir.grad[b, 0] == 0.0)
            assert torch.all(dx_free.grad[b, 0] == 0.0)
        else:
            assert torch.all(dx_free.grad[b] == 0.0)
            assert torch.all(raw_dir.grad[b] == 0.0)
            assert torch.all(ls.grad[b] == 0.0)


def test_all_invalid_batch_skips_probes_and_returns_none() -> None:
    """When all slots fail pre-validation, no probes are run and (None, all_false) is returned."""
    hess = _make_spd_hessians(2, 3, dtype=torch.float32, seed=1)
    x_star = torch.zeros((2, 3, 3), dtype=torch.float32)
    pool = _QuadraticPool(hess, x_star)
    x_next = torch.zeros((2, 3, 3), dtype=torch.float32)
    g_next = torch.zeros((2, 3, 3), dtype=torch.float32)  # zero residual
    dx_free = torch.zeros((2, 3, 3), dtype=torch.float32, requires_grad=True)
    ls = torch.full((2, 1, 3), -4.0, dtype=torch.float32)
    free_f = torch.ones((2, 3, 1), dtype=torch.float32)

    loss, valid = compute_residual_loss(
        pool=pool,
        dx_free=dx_free,
        next_log_scale=ls,
        g_next=g_next,
        x_next=x_next,
        free_f=free_f,
    )
    assert loss is None
    assert not bool(valid.any())
    assert pool.grad_calls == 0


def test_multiscale_optimizer_heads_and_frozen_backbone_training_on_quadratic() -> None:
    """3-scale gated MultiScaleOptimizer gets useful grads for both heads and reduces residual."""
    torch.manual_seed(42)
    nx, ny = 4, 4
    n_verts = nx * ny
    batch = 2
    graph = _make_grid_graph(nx, ny)
    pinned = torch.zeros((batch, n_verts), dtype=torch.bool)
    pinned[:, 0] = True
    pinned[:, nx - 1] = True
    free_f = (~pinned).float().unsqueeze(-1)

    # Build a graph-Laplacian SPD quadratic (smooth low-frequency mode matching cloth/tet).
    lap = torch.zeros((n_verts, n_verts), dtype=torch.float32)
    for j in range(ny):
        for i in range(nx):
            u = j * nx + i
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ni, nj = i + di, j + dj
                if 0 <= ni < nx and 0 <= nj < ny:
                    v = nj * nx + ni
                    lap[u, u] += 1.0
                    lap[u, v] -= 1.0
    a_single = torch.kron(lap + 0.25 * torch.eye(n_verts), torch.eye(3))
    hess = torch.stack((a_single, 3.0 * a_single), dim=0)
    x_star = torch.zeros((batch, n_verts, 3), dtype=torch.float32)
    # Smooth spatial displacement so coarse branches have strong leverage.
    coords = torch.stack(
        torch.meshgrid(
            torch.linspace(-1.0, 1.0, ny),
            torch.linspace(-1.0, 1.0, nx),
            indexing="ij",
        ),
        dim=-1,
    ).reshape(n_verts, 2)
    smooth = torch.stack(
        (coords[:, 0], coords[:, 1], 0.5 * (coords[:, 0] + coords[:, 1])), dim=-1
    )
    x0 = torch.stack((0.4 * smooth, -0.3 * smooth), dim=0) * free_f
    pool = _QuadraticPool(hess, x_star)

    model = MultiScaleOptimizer(width=16, levels=3, fusion="gated", depth=1, initial_scale=0.2)
    # Give backbone heads non-zero weights (like warm-started 1205) so step-0 dx != 0
    # and both heads + coarse branches receive immediate gradients.
    with torch.no_grad():
        model.direction_head[2].weight.normal_(0.0, 0.5)
        model.scale_head[2].weight.normal_(0.0, 0.5)

    # 1. Verify BOTH direction_head and scale_head get finite non-zero gradients through _NormalizeBackward.
    last_grad = torch.zeros_like(x0)
    last_step = torch.zeros_like(x0)
    log_scale = torch.full((batch, 1, 3), math.log(0.2), dtype=torch.float32)
    with torch.no_grad():
        g0 = pool.compute_grads(x0)

    dx_free, next_ls = model(g0, last_grad, last_step, log_scale, pinned, graph, iteration=0)
    x_next = (x0 + dx_free).detach()
    with torch.no_grad():
        g_next = pool.compute_grads(x_next)
    loss, valid = compute_residual_loss(
        pool=pool,
        dx_free=dx_free,
        next_log_scale=next_ls,
        g_next=g_next,
        x_next=x_next,
        free_f=free_f,
    )
    assert loss is not None and bool(valid.all())
    loss.backward()

    dir_gn = sum(p.grad.square().sum().item() for p in model.direction_head.parameters() if p.grad is not None)
    scale_gn = sum(p.grad.square().sum().item() for p in model.scale_head.parameters() if p.grad is not None)
    c1_gn = float(model.blocks[0].c1_proj2.weight.grad.norm().item())
    c2_gn = float(model.blocks[0].c2_proj2.weight.grad.norm().item())
    assert dir_gn > 0.0 and math.isfinite(dir_gn)
    assert scale_gn > 0.0 and math.isfinite(scale_gn)
    assert c1_gn > 0.0 and math.isfinite(c1_gn)
    assert c2_gn > 0.0 and math.isfinite(c2_gn)

    # 2. Freeze backbone and train ONLY 3-scale residual branches + gate_net on W=1 residual descent.
    backbone_keys = model.backbone_keys()
    branch_params: list[torch.nn.Parameter] = []
    for name, p in model.named_parameters():
        p.grad = None
        if name in backbone_keys:
            p.requires_grad_(False)
        else:
            p.requires_grad_(True)
            branch_params.append(p)
    assert branch_params

    with torch.no_grad():
        dx_init, _ = model(g0, last_grad, last_step, log_scale, pinned, graph, iteration=0)
        res_before = (pool.compute_grads(x0 + dx_init) * free_f).norm(dim=(1, 2)).mean().item()

    opt = torch.optim.Adam(branch_params, lr=2e-2)
    for _ in range(35):
        opt.zero_grad(set_to_none=True)
        dx_free, next_ls = model(g0, last_grad, last_step, log_scale, pinned, graph, iteration=0)
        x_next = (x0 + dx_free).detach()
        with torch.no_grad():
            g_next = pool.compute_grads(x_next)
        loss, valid = compute_residual_loss(
            pool=pool,
            dx_free=dx_free,
            next_log_scale=next_ls,
            g_next=g_next,
            x_next=x_next,
            free_f=free_f,
        )
        assert loss is not None and bool(valid.all())
        loss.backward()
        for name, p in model.named_parameters():
            if name in backbone_keys:
                assert p.grad is None
            elif p.grad is not None:
                assert bool(torch.isfinite(p.grad).all())
        opt.step()

    with torch.no_grad():
        dx_after, _ = model(g0, last_grad, last_step, log_scale, pinned, graph, iteration=0)
        res_after = (pool.compute_grads(x0 + dx_after) * free_f).norm(dim=(1, 2)).mean().item()

    assert res_after < res_before * 0.85
