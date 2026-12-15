"""Checks for the frozen step-size experiment, independent of benchmark assets."""

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch
from research.official_lopt.step_study import analyze, run


def test_interval_uses_seeds():
    # Changing the residual unit must multiply both endpoints of the interval.
    samples = [0.2, 0.5, 0.6, 0.8, 0.9, 1.3]
    a = analyze.interval(samples)
    b = analyze.interval([10 * x for x in samples])
    assert a["lower"] < 0.6 < a["upper"]
    assert b == pytest.approx({k: v * 10 for k, v in a.items()})
    assert analyze.interval([1]) == {"lower": None, "upper": None}
    with pytest.raises(AssertionError):
        analyze.interval(samples * 8)


def test_design_covers_seed_scene_grid():
    assert set(run.BEAMS) == set(analyze.BEAMS)
    assert set(run.RATIOS) == set(analyze.RATIOS)
    assert set(run.ARMS) == set(analyze.ROLLOUT)
    manifest = analyze.read(analyze.HERE / "manifest.json")
    points = [tuple(p["args"]) for p in manifest["points"]]
    assert len(set(points)) == len(points) == 26
    assert set(points) == {("--key", key, "--part", part) for key in analyze.ALL for part in ("transfer", "beams")} | {
        ("--key", key, "--part", "roll", "--scene", beam) for key in analyze.KEYS for beam in run.BEAMS
    }


@pytest.mark.cuda
def test_gradient_change_control():
    g = torch.tensor([3.0, 4.0], dtype=torch.float64, device="cuda")
    h = SimpleNamespace(log_scale=torch.tensor([-9.0, -8.0], device="cuda"))
    assert float(run.first_scale(g, -100 * g, h)) == pytest.approx(0.01)
    assert float(run.first_scale(g, g / 3, h)) == 1
    assert float(run.first_scale(g, 0 * g, h)) == 1
    assert float(run.last_scale(g, -100 * g)) == pytest.approx(0.01)
    assert float(run.last_scale(g, 0 * g)) == 1
    assert float(run.last_scale(g, 2 * g)) == 0
    assert float(run.last_scale(g, -g / 3)) == 1
    assert float(run.last_scale(g, torch.tensor([0.0, -8.0], device="cuda"))) == 0.5
    h.log_scale.fill_(-20)
    assert float(run.first_scale(g, -100 * g, h)) == 1


@pytest.mark.cuda
def test_branch_isolates_contacts_and_log_scale():
    @dataclass
    class Frame:
        collision_snapshot: int
        log_scale: torch.Tensor

    class Solver:
        def evaluate_update(self, child, control, update, h, compute_energy):
            child.collision_snapshot += 1
            return h.log_scale, update

        def accept(self, child, result):
            child.log_scale, child.applied = result

    zero = torch.zeros(3, device="cuda")
    parent = Frame(2, zero)
    u = zero + 1
    p = zero, u, parent
    a = zero.new_tensor(0.25)
    one = run.branch(Solver(), parent, None, p, a, True)
    two = run.branch(Solver(), parent, None, p, a, False)
    assert one.collision_snapshot == two.collision_snapshot == 3
    assert parent.collision_snapshot == 2
    assert torch.equal(one.applied, two.applied) and torch.all(one.applied == 0.25)
    assert torch.all(one.log_scale == a.log()) and torch.all(parent.log_scale == 0) and torch.all(two.log_scale == 0)
