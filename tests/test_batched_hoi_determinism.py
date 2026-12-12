"""PROB-007 regression tests: B=16 packed multi-env HOI determinism, slot isolation, and throughput.

Verifies:
1. CPU smoke test: deterministic CSR-gather batched IPC+friction+DAT step & zero penetration.
2. CUDA B=16 identical-slot determinism (<= 1e-6 m, gate <= 1e-4 m), B=16 vs B=1 parity,
   Eager vs CUDA Graph parity, and runtime zero host-sync under ``set_sync_debug_mode("error")``.
3. CUDA B=16 heterogeneous-slot isolation (random mass/stiffness/friction across slots with
   matched slots 0 & 8 remaining identical <= 1e-6 m — zero cross-slot leakage).
4. CUDA B=16 packed MultigridOptimizer (``forward_packed``) + DAT CUDA Graph determinism <= 1e-4 m.
5. CUDA B=16 (~1.5k nodes/env) throughput measurement via ``benchmark_batched_hoi``.
"""
from __future__ import annotations

import pytest
import torch

from nedo.nn import build_optimizer
from nedo.nn.fused.batched_hoi import (
    BatchedHOIEngine,
    benchmark_batched_hoi,
    build_packed_hoi_cloth_batch,
)


def _small_v2_network(device: torch.device):
    torch.manual_seed(17)
    net = build_optimizer(
        width=64,
        depth=1,
        initial_scale=1e-4,
        multigrid=True,
        coarse_depth=1,
        coarse_levels=2,
        post_smooth=True,
        per_vertex_scale=True,
        local_features=True,
        latent_dim=16,
        max_log_scale=0.0,
        hessian_features="diag3x3",
        coarsen_mode="fixed",
        coarse_skip=True,
        interface_features=True,
        spectral_film=True,
        secant_momentum=True,
        hessian_frame=True,
        stiff_msg=True,
        rodrigues_coarse=True,
        conserve_momentum=True,
        geom_features=True,
        zero_dir_bias=True,
    ).to(device).eval()
    return net


@pytest.mark.cpu
def test_batched_hoi_cpu_determinism_and_zero_penetration() -> None:
    """CPU check: B=4 packed envs stay deterministic, isolated, and penetration-free."""
    state, edges = build_packed_hoi_cloth_batch(4, grid_n=6, device="cpu", heterogeneous=True, seed=7)
    # Force slot 0 and slot 2 to share identical parameters.
    state.mass[2].copy_(state.mass[0])
    state.edge_stiffness[2].copy_(state.edge_stiffness[0])
    state.friction[2] = state.friction[0]

    engine = BatchedHOIEngine(state, edges, K=4, use_cuda_graph=False)
    for frame in range(5):
        p_orig = state.plane_origins.clone()
        p_orig[:, 1, 1] -= 0.0012 * (frame + 1)
        x_out, _ = engine.step(plane_origins=p_orig)
        assert bool(torch.isfinite(x_out).all()), f"Non-finite output at frame {frame}"
        # Zero penetration against lower (y=0) and upper moving rigid plane.
        assert float(x_out[:, :, 1].min().item()) > 0.0
        assert float((p_orig[:, 1:2, 1] - x_out[:, :, 1]).min().item()) > 0.0

    # Slots 0 and 2 must remain identical despite slots 1 and 3 having different physics parameters.
    assert float((engine.x_prev[0] - engine.x_prev[2]).abs().max().item()) <= 1e-6
    assert float((engine.x_prev[0] - engine.x_prev[1]).abs().max().item()) > 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for B=16 CUDA Graph determinism")
def test_batched_hoi_b16_cuda_graph_determinism_and_b1_parity() -> None:
    """B=16 identical slots match each other, standalone B=1, and Eager within <= 1e-6 m (gate 1e-4 m)."""
    device = torch.device("cuda")
    state_b16, edges = build_packed_hoi_cloth_batch(16, grid_n=39, device=device, heterogeneous=False)
    state_b1, _ = build_packed_hoi_cloth_batch(1, grid_n=39, device=device, heterogeneous=False)

    eng_b16_graph = BatchedHOIEngine(state_b16.clone(), edges, K=8, use_cuda_graph=True)
    eng_b16_eager = BatchedHOIEngine(state_b16.clone(), edges, K=8, use_cuda_graph=False)
    eng_b1_graph = BatchedHOIEngine(state_b1.clone(), edges, K=8, use_cuda_graph=True)

    p_orig_16 = state_b16.plane_origins.clone()
    p_orig_1 = state_b1.plane_origins.clone()

    for frame in range(10):
        p_orig_16[:, 1, 1] = 0.030 - 0.0010 * (frame + 1)
        p_orig_1[:, 1, 1] = 0.030 - 0.0010 * (frame + 1)

        prev_mode = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode("error")
            x16_g, _ = eng_b16_graph.step(plane_origins=p_orig_16)
            x1_g, _ = eng_b1_graph.step(plane_origins=p_orig_1)
        finally:
            torch.cuda.set_sync_debug_mode(prev_mode)

        x16_e, _ = eng_b16_eager.step(plane_origins=p_orig_16)
        torch.cuda.synchronize(device)

        slot_drift = float((x16_g - x16_g[0:1]).abs().max().item())
        b1_diff = float((x16_g[0:1] - x1_g).abs().max().item())
        graph_diff = float((x16_g - x16_e).abs().max().item())

        assert slot_drift <= 1e-6, f"Frame {frame}: B=16 cross-slot drift {slot_drift:.3e} > 1e-6 m"
        assert b1_diff <= 1e-6, f"Frame {frame}: B=16 vs B=1 diff {b1_diff:.3e} > 1e-6 m"
        assert graph_diff <= 1e-6, f"Frame {frame}: Graph vs Eager diff {graph_diff:.3e} > 1e-6 m"
        # Strict non-penetration across all 16 environments.
        assert float(x16_g[:, :, 1].min().item()) > 0.0
        assert float((p_orig_16[:, 1:2, 1] - x16_g[:, :, 1]).min().item()) > 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for B=16 heterogeneous isolation")
def test_batched_hoi_b16_heterogeneous_slot_isolation() -> None:
    """Heterogeneous B=16 batch (varying mass/stiffness/friction/gripper) has zero cross-slot leakage."""
    device = torch.device("cuda")
    state, edges = build_packed_hoi_cloth_batch(16, grid_n=20, device=device, heterogeneous=True, seed=123)
    # Make slots 0 and 8 identical while all other 14 slots have heterogeneous parameters.
    state.mass[8].copy_(state.mass[0])
    state.edge_stiffness[8].copy_(state.edge_stiffness[0])
    state.friction[8] = state.friction[0]

    engine = BatchedHOIEngine(state, edges, K=8, use_cuda_graph=True)
    p_orig = state.plane_origins.clone()
    for frame in range(8):
        # Different gripper closure speeds across slots, matched on slots 0 and 8.
        speeds = torch.linspace(0.0005, 0.0014, 16, device=device)
        speeds[8] = speeds[0]
        p_orig[:, 1, 1] = 0.030 - speeds * (frame + 1)
        x_out, _ = engine.step(plane_origins=p_orig)
        torch.cuda.synchronize(device)
        iso_err = float((x_out[0] - x_out[8]).abs().max().item())
        assert iso_err <= 1e-6, f"Frame {frame}: cross-slot leakage detected ({iso_err:.3e} m)"

    # Verify heterogeneous slots actually produced distinct trajectories.
    hetero_spread = float((engine.x_prev[0] - engine.x_prev[1]).abs().max().item())
    assert hetero_spread > 1e-4, f"Expected heterogeneous slots to diverge, got {hetero_spread:.3e}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for packed GNN determinism test")
def test_batched_hoi_b16_packed_multigrid_nn_determinism() -> None:
    """B=16 packed MultigridOptimizer.forward_packed + DAT CUDA Graph stays within <= 1e-4 m."""
    device = torch.device("cuda")
    net = _small_v2_network(device)
    state_b16, edges = build_packed_hoi_cloth_batch(16, grid_n=10, device=device, heterogeneous=False)
    state_b1, _ = build_packed_hoi_cloth_batch(1, grid_n=10, device=device, heterogeneous=False)

    eng_16 = BatchedHOIEngine(state_b16.clone(), edges, K=4, network=net, use_cuda_graph=True)
    eng_1 = BatchedHOIEngine(state_b1.clone(), edges, K=4, network=net, use_cuda_graph=True)

    for frame in range(4):
        x16, _ = eng_16.step()
        x1, _ = eng_1.step()
        torch.cuda.synchronize(device)
        slot_drift = float((x16 - x16[0:1]).abs().max().item())
        b1_diff = float((x16[0:1] - x1).abs().max().item())
        assert slot_drift <= 1e-4, f"Frame {frame}: packed GNN B=16 slot drift {slot_drift:.3e} > 1e-4 m"
        assert b1_diff <= 1e-4, f"Frame {frame}: packed GNN B=16 vs B=1 diff {b1_diff:.3e} > 1e-4 m"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for B=16 throughput benchmark")
def test_batched_hoi_b16_throughput_smoke() -> None:
    """Smoke-test B=16 (~1.5k nodes/env) throughput measurement and verify zero slot drift."""
    res = benchmark_batched_hoi(
        batch_size=16,
        nodes_per_env=1521,
        K=8,
        warmup=3,
        steps=10,
        device="cuda",
        use_cuda_graph=True,
    )
    assert res["batch_size"] == 16
    assert res["nodes_per_env"] == 1521
    assert res["cuda_graph"] is True
    assert res["max_slot_drift_m"] <= 1e-4
    assert res["env_hz"] > 0.0
