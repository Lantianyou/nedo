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


def test_head_export_and_memory(fm):
    import json

    runner = importlib.import_module("first_eval")
    saved = json.loads(Path(runner.__file__).with_name("first_weights.json").read_text())
    g = torch.tensor([[0.2, -0.8, 0.1], [-0.3, 0.0, 0.0]], dtype=torch.float64)
    d = -0.02 * g
    delta = 80 * d
    for key in ("ratio_cloth", "response_cloth", "residual", "prior"):
        w = saved["heads"][key]
        assert w["proc_cloth"] == w["tet"]
        head = runner.tensors(w["proc_cloth"])
        s = runner.correct(head, g, d, delta)
        z = torch.full((14,), torch.nan, dtype=g.dtype)
        z[11:] = fm.features(g, d, delta)[:3]
        torch.testing.assert_close(s, runner.evaluate_head(z, head))
        log = torch.zeros((1, 3))
        for sync in (True, False):
            new, mem = runner.adjust(d, log, s, sync)
            torch.testing.assert_close(new, d * s.float().exp())
            torch.testing.assert_close(mem, log + s.float() if sync else log)
    torch.testing.assert_close(runner.correct("secant", g, d, delta).exp(), torch.tensor(1 / 1.6, dtype=g.dtype))


def test_no_hidden_observations(fm):
    import json

    runner = importlib.import_module("first_eval")
    rec = json.loads(Path(runner.__file__).with_name("first_weights.json").read_text())
    g = torch.tensor([[0.2, -0.8, 0.1], [-0.3, 0.0, 0.0]], dtype=torch.float64)
    d = -0.02 * g
    o = SimpleNamespace(pinned=torch.tensor([False, False]))
    for key in ("shape_net", "raw_net"):
        h = runner.tensors(rec["heads"][key]["proc_cloth"])
        assert runner.static(o, g, d, h, None).isfinite()


def test_second_transition_uses_no_new_probe(fm):
    import json

    wrapper = importlib.import_module("startup")
    cfg = json.loads(Path(wrapper.__file__).with_name("transition.json").read_text())
    weights = torch.tensor(cfg["first"] + cfg["second"], dtype=torch.float64)

    def net(g, prev, last, log, pin, graph, it):
        return -g * 0.3, log + 0.1

    prefix = wrapper.Prefix(net, "transition", 0.01, 2, 1.0, True, weights)
    g = torch.tensor([[0.3, 0.2, -0.7], [0.1, 0.5, 0.25]])
    prev = g.roll(1, 1)
    last = -prev * 0.3
    log = torch.zeros(1, 3)
    prefix.oracle = object()
    prefix.phys = object()
    d, mem = prefix(g, prev, last, log, None, None, 1)
    assert torch.isfinite(d).all() and prefix.extra_grads == 0 and prefix.extra_energies == 0
    torch.testing.assert_close(d / (-0.3 * g), (mem - 0.1).exp().expand_as(d))
    h = wrapper.history(prev.double(), g.double(), last.double(), d.double())
    torch.testing.assert_close(h, wrapper.history(2 * prev.double(), 2 * g.double(), 4 * last.double(), 4 * d.double()))
    torch.testing.assert_close(prefix(g, prev, last, log, None, None, 2), net(g, prev, last, log, None, None, 2))


def test_online_training_recovers_known_length_without_labels(fm):
    training = importlib.import_module("transition")

    class Quadratic:
        def __init__(self, curvature):
            self.curvature = curvature

        def evaluate_direct_step(self, state, x, *, need_energy):
            assert not need_energy
            # The component orthogonal to d smooths the cosine at the optimum.
            g = self.curvature * x + x.new_tensor([[1.0, 0.2, 0.0]])
            return SimpleNamespace(grad_f64=g, direct_fast_path=True)

    d = torch.tensor([[-1.0, 0.0, 0.0]], dtype=torch.float64)
    rows = []
    with torch.random.fork_rng(devices=[]):
        for log_c in torch.linspace(-2.0, 2.0, 64, dtype=torch.float64):
            rows.append((Quadratic(log_c.exp()), None, d * 0.0, d, log_c.view(1)))
        w, errors = training.fit(rows, 64, 12)
    # The optimum is alpha = 1/c, independently of the orthogonal component.
    torch.testing.assert_close(w, w.new_tensor([-1.0, 0.0]), rtol=0, atol=0.03)
    assert errors[-1] < 0.05 * errors[0]


def test_first_reference_changes_magnitude_only(fm):
    from nedo.network.multiscale import MultiScaleOptimizer
    from nedo.numerics.coarsening import MeshGraph

    g = torch.tensor([[0.15, 0.03, 0.2], [0.2, -0.1, 0.3]])
    graph = MeshGraph(neighbors=torch.tensor([1, 0]), row_ptr=torch.tensor([0, 1, 2]))
    model = MultiScaleOptimizer(width=32, levels=1)
    with torch.no_grad():
        model.direction_head[-1].bias.fill_(0.5)
        zero = torch.zeros_like(g)

        def proposal(log):
            return model(g, zero, zero, g.new_full((1, 3), log), torch.tensor([False, True]), graph, 0)

        a, sa = proposal(0.0)
        b, sb = proposal(-9.0)
        assert a.norm() > 0
        torch.testing.assert_close(a * g.new_tensor(-9.0).exp(), b, atol=1e-9, rtol=1e-5)
        torch.testing.assert_close(sa - 9.0, sb)
