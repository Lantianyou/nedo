"""Regression tests for training slot recovery and paired study metrics."""

import importlib
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research" / "mslopt"))
    return importlib.import_module


def test_training_slot_restore_removes_stale_history(study):
    module = study("batched")
    target = torch.arange(36.0).reshape(4, 3, 3)
    pool = SimpleNamespace(candidate=target, compute_grads=lambda t: 3 * t)
    states = [torch.full_like(target, i + 0.5) for i in range(4)]
    states.append(torch.ones(4, 1, 3))
    bad = torch.tensor([0, 2])
    healthy = torch.tensor([1, 3])
    original = [t[healthy].clone() for t in states]
    for t in states:
        t[bad] = math.nan
    module._restore_reset_slots(pool, bad, *states, 1e-4)
    x, grad, last_grad, last_step, scale = states
    assert torch.equal(x[bad], target[bad])
    assert torch.equal(grad[bad], target[bad] * 3)
    assert torch.equal(last_grad[bad], torch.zeros_like(last_grad[bad]))
    assert torch.equal(last_step[bad], torch.zeros_like(last_step[bad]))
    assert torch.equal(scale[bad], torch.full_like(scale[bad], math.log(1e-4)))
    assert all(torch.equal(t[healthy], h) for t, h in zip(states, original))


def test_bad_trajectory_is_penalized_only_after_failure(study):
    paired = study("paired")
    rows = {"a": dict(failed="1", fail_iter="8", r_k5="0.5")}
    assert paired.residuals(rows, ["a"]).tolist() == [[0.5] + [paired.FAIL] * 4]
    rows["a"]["failed"] = "0"
    with pytest.raises(ValueError, match="Inconsistent failure"):
        paired.residuals(rows, ["a"])


def test_native_paired_median_uses_ratios_and_counts_non_decreasing_energy(study):
    report = study("native_report")

    def sample(r, decreased):
        return dict(
            rel_grad=r,
            energy_decreased=decreased,
            failed=False,
            exploded=False,
            no_progress=False,
            pin_drift=0,
            wall_ms=12,
            telemetry={"line_search_calls": 5},
        )

    base = {0: sample(0.4, True), 1: sample(0.01, True)}
    new = {0: sample(0.1, False), 1: sample(0.02, True)}
    result = report.stats([new], base, [0, 1])
    assert result["median_ratio"] == pytest.approx((0.25 + 2.0) / 2)
    assert result["energy_up"] == 1
    assert result["counters"]["line_search_calls"] == 10
