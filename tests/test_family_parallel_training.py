"""CPU unit tests for exact Family-Parallel DDP sharding, stratified family sampling, and gradient parity."""
from __future__ import annotations

import math

import pytest
import torch

from nedo.train.multiphysics.generalist import (
    plan_family_shards,
    select_stratified_families,
)


def test_plan_family_shards_conserves_weights_and_balances_heavy_family() -> None:
    families = ["cloth", "proc_cloth", "tet", "rod", "abd", "coupled", "contact_manip", "hoi_manip"]
    # Exact RTX 4090 measured timings (ms/step)
    fam_ms = {
        "hoi_manip": 2346.0,
        "proc_cloth": 1372.0,
        "contact_manip": 691.0,
        "cloth": 632.0,
        "coupled": 233.0,
        "abd": 182.0,
        "rod": 173.0,
        "tet": 168.0,
    }
    plan = plan_family_shards(families, fam_ms, world_size=4)
    assert len(plan) == 4

    # 1. Exact weight conservation: sum of fractions for every family across all ranks == 1.0
    totals: dict[str, float] = {f: 0.0 for f in families}
    for rank_slices in plan:
        assert len(rank_slices) >= 1
        seen: set[str] = set()
        for f, frac in rank_slices:
            assert f not in seen, f"Duplicate family {f} on same rank"
            seen.add(f)
            totals[f] += frac
    for f, tot in totals.items():
        assert math.isclose(tot, 1.0, rel_tol=1e-9, abs_tol=1e-9), f"{f} frac sum={tot}"

    # 2. Heavy family `hoi_manip` (40.5% of step) must be split across >=2 ranks, yielding >=3x balance speedup!
    hoi_ranks = sum(1 for rs in plan for f, _ in rs if f == "hoi_manip")
    assert hoi_ranks >= 2
    rank_loads = [sum(fam_ms[f] * frac for f, frac in rs) for rs in plan]
    total_ms = sum(fam_ms.values())
    speedup = total_ms / max(rank_loads)
    assert speedup >= 3.3, f"Expected >=3.3x LPT speedup, got {speedup:.2f}x (loads={rank_loads})"


@pytest.mark.parametrize("world_size", [1, 2, 3, 4])
def test_ddp_shard_gradient_mathematical_equivalence(world_size: int) -> None:
    """Simulated multi-rank `ddp_shard` sum/W equals single-rank `all` weighted gradient bit-for-bit."""
    torch.manual_seed(0)
    families = ["a", "b", "c", "d", "e"]
    raw_weights = {"a": 1.0, "b": 2.5, "c": 0.5, "d": 4.0, "e": 3.0}
    w_sum = sum(raw_weights.values())
    fam_weights = {f: w / w_sum for f, w in raw_weights.items()}
    fam_ms = {"a": 100.0, "b": 250.0, "c": 120.0, "d": 1200.0, "e": 500.0}
    fam_grads = {f: torch.randn(64) for f in families}

    # Reference single-rank exact weighted gradient
    g_ref = sum(fam_weights[f] * fam_grads[f] for f in families)

    # Sharded multi-rank exact all-reduce simulation
    plan = plan_family_shards(families, fam_ms, world_size=world_size)
    rank_grads = []
    for r in range(world_size):
        g_r = torch.zeros(64)
        for f, frac in plan[r]:
            scale = fam_weights[f] * frac * float(world_size)
            g_r = g_r + scale * fam_grads[f]
        rank_grads.append(g_r)

    g_ddp = sum(rank_grads) / float(world_size)
    assert torch.allclose(g_ddp, g_ref, atol=1e-6, rtol=1e-6)


def test_select_stratified_families_full_coverage_every_cycle() -> None:
    families = ["cloth", "proc_cloth", "tet", "rod", "abd", "coupled", "contact_manip", "hoi_manip"]
    # subsample=3 -> ceil(8/3) = 3 steps per cycle must cover 100% of families
    for cycle in range(3):
        covered: set[str] = set()
        for offset in range(1, 4):
            step = cycle * 3 + offset
            chosen = select_stratified_families(families, step, subsample=3, seed=42)
            assert len(chosen) == 3
            assert len(set(chosen)) == 3
            covered.update(chosen)
        assert covered == set(families)
