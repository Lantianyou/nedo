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


def test_fit_affine_response_rejects_bad_labels(startup):
    response = importlib.import_module("response")
    generator = torch.Generator().manual_seed(8981)
    x = torch.randn(500, 4, dtype=torch.float64, generator=generator)
    x[:, -1] = 1.0
    w = torch.tensor([1.0, 2.0, -2.0, 0.1], dtype=x.dtype)
    y = x @ w
    y[0] += 500
    torch.testing.assert_close(response.fit(x, y), w, rtol=0, atol=0.001)


def test_real_teacher_batch_can_supervise_multiscale_student(startup):
    student = importlib.import_module("student")
    compress = importlib.import_module("compress")
    graph = compress.make_grid2d_graph(4, 5)
    pin = torch.zeros(20, dtype=torch.bool)
    pin[2] = True
    inputs = tuple(torch.randn(6, n, 3) for n in (20, 20, 20, 1))
    teacher = compress.build_student(width=32)
    with torch.no_grad():
        for param in teacher.parameters():
            param.add_(torch.randn_like(param) * 0.01)
        out = compress.extract_normalized_prediction(teacher, *inputs, pin, graph)
    batch = (inputs, pin, graph, out.direction, out.scale_delta)
    assert student.teach(teacher, batch, "relative").item() == 0
    net = compress.build_student(width=32, levels=3)
    loss = student.teach(net, batch, "relative")
    loss.backward()
    assert loss.item() > 0 and torch.isfinite(loss)
    assert net.direction_head[-1].weight.grad.abs().sum() > 0
    assert net.scale_head[-1].weight.grad.abs().sum() > 0


def test_paired_bootstrap_preserves_failures_and_bans_dependent_rollouts(startup):
    report = importlib.import_module("startup_report")
    baseline = dict(frame_idx=0, failed=False, rel_grad=0.009, energy_decreased=True, wall_ms=2)
    ref = [baseline] * 4
    cand = [
        dict(baseline, wall_ms=1),
        dict(baseline, energy_decreased=False),
        dict(baseline, failed=True, rel_grad=None),
        dict(baseline, rel_grad=0.02),
    ]
    out = report.paired_effect(cand, ref)
    assert out["n"] == 4 and out["passes"] == 1 and out["lost"] == 3
    assert out["faster_and_passed"] == 1
    cand[0]["frame_idx"] = 1
    with pytest.raises(ValueError, match="independent"):
        report.paired_effect(cand, ref)
