"""Coarsening invariant tests for fast ``stiffness_twin_amg`` K4-clique preservation."""
from __future__ import annotations

import pytest
import torch

from nedo.data.coupled import CoupledCurriculumSampler
from nedo.numerics.coarsening import MultigridMeshGraph


@pytest.mark.cuda
def test_fast_twin_amg_preserves_k4_atomic_cliques() -> None:
    device = torch.device("cuda")
    sampler = CoupledCurriculumSampler(seed=99, device=device)
    sys = sampler.sample(0)
    _, _, h0 = sys.eval_all(
        sys.initial_positions, sys.initial_positions, sys.initial_positions,
        need_energy=False, need_grad=False, need_hess=True,
    )
    assert h0 is not None
    v_stiff = h0[:, :3].sum(dim=-1).clamp_min(1e-6)
    g = MultigridMeshGraph.build(
        sys.adjacency, sys.num_nodes, coarse_levels=2, coarsen_mode="stiffness_twin_amg", vertex_stiffness=v_stiff,
    )
    assert g.coarse is not None and g.fine_to_coarse is not None
    if "abd" in sys.slices:
        sl = sys.slices["abd"]
        f2c_abd = g.fine_to_coarse[sl.sl].reshape(-1, 4)
        # Every K_4 ABD body (4 nodes) must map to a single atomic coarse aggregate
        for b in range(f2c_abd.shape[0]):
            assert int(f2c_abd[b].unique().numel()) == 1
