"""Identifiability and information boundaries of the first-step study."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def fm(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research/mslopt"))
    return importlib.import_module("first_move")


def test_same_gradient_different_curvatures(fm):
    g = torch.tensor([[1.0, -1.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float64)
    d = -g
    pin = torch.tensor([False, True])
    observed = []
    for stiffness in (1.0, 256.0):
        # E(x)=g.x + c/2 ||x||^2, x0=0. Even the raw gradient is identical.
        y = stiffness * d
        h = torch.zeros((2, 6), dtype=g.dtype)
        h[:, :3] = stiffness
        observed.append((fm.stats(g, d, pin), fm.block_feature(h, d), fm.features(g, d, y)))
    torch.testing.assert_close(observed[0][0], observed[1][0])
    for c, (_, diag, response) in zip((1.0, 256.0), observed):
        assert float(diag.exp()) == pytest.approx(c)
        assert float(response[0].exp()) == pytest.approx(1 / c)


def test_features_separate_magnitude_and_pins(fm):
    g = torch.tensor([[1.0, 2.0, 3.0], [0.1, -0.1, 0.2], [0.0, 0.0, 0.0]], dtype=torch.float64)
    d = -g.roll(1, 1)
    pin = torch.tensor([False, False, True])
    a, b = fm.stats(g, d, pin), fm.stats(100 * g, d, pin)
    torch.testing.assert_close(a[:4], b[:4])
    assert (b[-1] - a[-1]).exp().item() == pytest.approx(100)
    o = SimpleNamespace(inertia_diag=torch.tensor([2.0, 2.0, 500.0]))
    assert fm.mass_features(o, d).exp().item() == pytest.approx(2)
    assert fm.GRID.count(1.0) == 1 and sorted(fm.GRID) == list(fm.GRID)
