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


def test_learned_gain_has_no_energy_gate_or_projection_limit(startup):
    g = torch.tensor([[1.0, 0.0, 0.0]])
    d = -g
    log = torch.zeros_like(g)
    # Choose an intentionally large gain to detect any silent trust region.
    weights = torch.tensor([0.0, 0.0, 0.0, math.log(125.0)], dtype=torch.float64)
    w = startup.Prefix(lambda *args: (d, log), "learned", 1e-4, 1, 1.0, True, weights)
    w.oracle = SimpleNamespace(
        evaluate_direct_step=lambda phys, x, x_lag, need_energy: SimpleNamespace(
            grad_f64=x, direct_fast_path=not need_energy
        )
    )
    w.phys = SimpleNamespace(x=g.double())
    dx, scale = w(g, g, d, log, None, None, 0)
    torch.testing.assert_close(dx, d * 125)
    torch.testing.assert_close(scale.exp(), torch.full_like(log, 125))
    assert w.extra_grads == 1 and w.extra_energies == 0


def test_response_rotation_and_common_force_scale_invariance(startup):
    g = torch.tensor([[1.0, -2.0, 3.0], [0.3, -0.5, 1.0]], dtype=torch.float64)
    d = -g.roll(1, 0)
    y = d * 3 - 0.5 * g
    w = torch.tensor([1.0, 1.1, -1.2, 0.2], dtype=g.dtype)
    pred = startup.predict_log_gain(g, d, y, w)
    other = startup.predict_log_gain(g.flip(-1) * 13, d.flip(-1), y.flip(-1) * 13, w)
    torch.testing.assert_close(pred, other)
