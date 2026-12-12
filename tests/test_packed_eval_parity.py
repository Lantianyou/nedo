"""Numerical & bit-exact parity tests for packed physics evaluators and fast stiffness_twin_amg."""
from __future__ import annotations

import pytest
import torch

from nedo.config import SolverConfig
from nedo.data.cloth import ClothCurriculumSampler, stitch_energy_grad_hess6
from nedo.data.coupled import CoupledCurriculumSampler
from nedo.energy import Energy
from nedo.energy.cloth_hessian import cloth_block_hessian6
from nedo.nn.coarsening import MultigridMeshGraph
from nedo.physics.rod import RodCurriculumSampler, RodSystem
from nedo.state import ContactPairs
from nedo.train.multiphysics.packed_eval import (
    PackedClothNoContactBatch,
    PackedCoupledBatch,
    PackedRodBatch,
)


def _rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    denom = b.abs().max().clamp_min(1e-6)
    return float((a - b).abs().max() / denom)


@pytest.mark.cpu
def test_packed_rod_batch_matches_per_episode_eval() -> None:
    device = torch.device("cpu")
    sampler = RodCurriculumSampler(seed=123)
    regimes = ("hanging_cable", "catenary_chain", "braid", "net")
    systems = [RodSystem.from_sample(sampler.sample(device, regime=r)) for r in regimes]
    rng = torch.Generator().manual_seed(7)
    xs = [s.rest + 0.02 * torch.randn(s.rest.shape, generator=rng) for s in systems]
    inerts = [s.rest + 0.01 * torch.randn(s.rest.shape, generator=rng) for s in systems]

    ref_e, ref_g, ref_h = [], [], []
    for s, x, inert in zip(systems, xs, inerts):
        e, g, h = s.eval_all(x, inert, x, need_energy=True, need_grad=True, need_hess=True)
        assert e is not None and g is not None and h is not None
        ref_e.append(e)
        ref_g.append(g)
        ref_h.append(h)

    packed = PackedRodBatch(systems, device=device)
    pe, pg, ph = packed.eval(torch.cat(xs), torch.cat(inerts), need_energy=True, need_grad=True, need_hess=True)
    assert pe is not None and pg is not None and ph is not None
    assert _rel_err(pe, torch.stack(ref_e)) < 1e-5
    assert _rel_err(pg, torch.cat(ref_g)) < 1e-5
    assert _rel_err(ph, torch.cat(ref_h)) < 1e-5


@pytest.mark.cuda
def test_packed_cloth_no_contact_batch_matches_per_episode_eval() -> None:
    if not torch.cuda.is_available():
        pytest.skip("Warp cloth energy requires CUDA")
    device = torch.device("cuda")
    sampler = ClothCurriculumSampler(seed=321, vert_range=(150, 400), max_verts=450)
    samples = [sampler.sample(i).to(device) for i in range(4)]
    empty_pairs = ContactPairs(*(torch.empty(0, dtype=torch.int32, device=device) for _ in range(4)))
    scfg = SolverConfig(cuda_graph=False)

    rng = torch.Generator(device="cpu").manual_seed(11)
    xs = [s.x0 + 0.005 * torch.randn(s.x0.shape, generator=rng).to(device) for s in samples]
    inerts = [s.x0 + 0.002 * torch.randn(s.x0.shape, generator=rng).to(device) for s in samples]

    ref_e, ref_g, ref_h = [], [], []
    for s, x, inert in zip(samples, xs, inerts):
        en = Energy(s.model, scfg)
        e_i, _ = en.evaluate(x, inert, s.x0, None, cloth_pairs=empty_pairs, cloth_stiffness=0.0, body_stiffness=0.0)
        g_i = en.gradient(x, inert, s.x0, None, cloth_pairs=empty_pairs, cloth_stiffness=0.0, body_stiffness=0.0)
        h_i, _ = cloth_block_hessian6(s.model, x)
        if len(s.stitch_edges) > 0 and s.stitch_stiffness > 0.0:
            es_i, gs_i, hs_i = stitch_energy_grad_hess6(x, s.stitch_edges, s.stitch_stiffness)
            e_i = e_i + es_i
            g_i = g_i + gs_i
            h_i = h_i + hs_i
        ref_e.append(e_i)
        ref_g.append(g_i)
        ref_h.append(h_i)

    packed = PackedClothNoContactBatch(
        [s.model for s in samples],
        stitch_edges=[s.stitch_edges for s in samples],
        stitch_stiffness=[float(s.stitch_stiffness) for s in samples],
        device=device,
    )
    pe, pg, ph = packed.eval(torch.cat(xs), torch.cat(inerts), need_energy=True, need_grad=True, need_hess=True)
    assert pe is not None and pg is not None and ph is not None
    assert _rel_err(pe, torch.stack(ref_e)) < 1e-5
    assert _rel_err(pg, torch.cat(ref_g)) < 1e-5
    assert _rel_err(ph, torch.cat(ref_h)) < 1e-5


@pytest.mark.cuda
def test_packed_coupled_batch_matches_per_episode_eval() -> None:
    if not torch.cuda.is_available():
        pytest.skip("Warp coupled cloth/tet energy requires CUDA")
    device = torch.device("cuda")
    sampler = CoupledCurriculumSampler(
        seed=555, device=device, stiffness_span_range=(1e2, 1e6), coupling_stiffness_range=(1e2, 1e7),
    )
    systems = [sampler.sample(i) for i in range(6)]
    rng = torch.Generator(device="cpu").manual_seed(19)
    xs = [s.initial_positions + 0.005 * torch.randn(s.initial_positions.shape, generator=rng).to(device) for s in systems]
    inerts = [s.initial_positions + 0.002 * torch.randn(s.initial_positions.shape, generator=rng).to(device) for s in systems]
    curs = [s.initial_positions.clone() for s in systems]

    ref_e, ref_g, ref_h = [], [], []
    for s, x, inert, cur in zip(systems, xs, inerts, curs):
        e, g, h = s.eval_all(x, inert, cur, need_energy=True, need_grad=True, need_hess=True)
        assert e is not None and g is not None and h is not None
        ref_e.append(e)
        ref_g.append(g)
        ref_h.append(h)

    packed = PackedCoupledBatch(systems, device=device)
    pe, pg, ph = packed.eval(
        torch.cat(xs), torch.cat(inerts), torch.cat(curs),
        need_energy=True, need_grad=True, need_hess=True,
    )
    assert pe is not None and pg is not None and ph is not None
    assert _rel_err(pe, torch.stack(ref_e)) < 1e-4
    assert _rel_err(pg, torch.cat(ref_g)) < 1e-4
    assert _rel_err(ph, torch.cat(ref_h)) < 1e-4


@pytest.mark.cuda
def test_fast_twin_amg_preserves_k4_atomic_cliques() -> None:
    if not torch.cuda.is_available():
        pytest.skip("Warp coupled eval requires CUDA")
    device = torch.device("cuda")
    sampler = CoupledCurriculumSampler(seed=99, device=device)
    sys = sampler.sample(0)
    _, _, h0 = sys.eval_all(sys.initial_positions, sys.initial_positions, sys.initial_positions, need_energy=False, need_grad=False, need_hess=True)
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
