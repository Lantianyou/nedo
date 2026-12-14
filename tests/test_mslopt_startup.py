"""Check the first-step controls against exact diagonal quadratics."""

import importlib
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def startup(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research/mslopt"))
    return importlib.import_module("startup")


@pytest.mark.parametrize(
    "method,extra_g,extra_e", [("plain", 0, 0), ("probe", 1, 0), ("energy", 0, 2), ("minres", 1, 0)]
)
def test_prefix_exact_and_calls(startup, method, extra_g, extra_e):
    x = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)
    g = 4 * x.float()
    d = -0.25 * x.float()
    log = torch.full_like(d, math.log(0.25))
    calls = []

    def gradient(phys, x, *, x_lag, need_energy):
        assert not need_energy
        calls.append("g")
        return SimpleNamespace(grad_f64=4 * x, direct_fast_path=True)

    def energy(phys, x, *, x_lag):
        calls.append("e")
        return float(2 * x.square().sum())

    wrapper = startup.Prefix(lambda *args: (d, log), method, 1e-4, 1, 1.0, True)
    wrapper.phys = SimpleNamespace(x=x)
    wrapper.oracle = SimpleNamespace(evaluate_direct_step=gradient, evaluate_lagged_energy=energy)
    step, scale = wrapper(g, g, d, log, None, None, 0)
    a = 4 if extra_g or extra_e else 1
    torch.testing.assert_close(step, d * a)
    torch.testing.assert_close(scale, log + math.log(a))
    after = wrapper(g, g, d, log, None, None, 1)
    torch.testing.assert_close(after, (d, log))
    assert wrapper.extra_grads == calls.count("g") == extra_g
    assert wrapper.extra_energies == calls.count("e") == extra_e


def test_history_keeps_actual_first_move_in_budget(startup):
    prev = torch.tensor([[4.0, 0.0, 0.0]])
    last = -prev / 16
    scale = torch.full_like(prev, math.log(0.25))
    w = startup.Prefix(lambda *a: (last, scale), "history", 1e-4, 1, 1.0, True)
    step, sc = w(prev * 0.75, prev, last, scale, None, None, 1)
    torch.testing.assert_close(step + last, -prev * 0.25)
    torch.testing.assert_close(sc, torch.zeros_like(scale))
    assert w.extra_grads == w.extra_energies == 0
