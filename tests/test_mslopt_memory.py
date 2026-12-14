"""The controls must preserve the information they claim to preserve."""

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def mem(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research/mslopt"))
    return importlib.import_module("memory")


def sample(mem):
    rng = torch.Generator().manual_seed(77)
    pin = torch.arange(48) % 7 == 0

    def v():
        return torch.randn((48, 3), generator=rng).masked_fill(pin[:, None], 0)

    return pin, mem.State(v().double(), v().double(), v(), v() * 0.01, torch.tensor([[-3.0, -5.0, -6.0]]))


def test_intervention_invariance(mem):
    pin, a = sample(mem)

    def gram(x):
        return torch.stack([x.g, x.prev.double(), x.last.double()], dim=1)

    def all_columns(x):
        return torch.cat([x.g, x.prev.double(), x.last.double()], 1)

    z = gram(a)
    b = mem.intervene(a, "rotate", pin)
    y = gram(b)
    torch.testing.assert_close(y @ y.mT, z @ z.mT, atol=2e-6, rtol=1e-5)
    assert not torch.allclose(y, z)
    b = mem.intervene(a, "global", pin)
    y, z = all_columns(b), all_columns(a)
    torch.testing.assert_close(y.T @ y, z.T @ z, atol=3e-6, rtol=1e-5)
    torch.testing.assert_close(y.mean(0), z.mean(0))
    assert not torch.allclose(y, z)
    for mode in mem.ITERATIONS + mem.ORIENTATION:
        b = mem.intervene(a, mode, pin)
        assert torch.equal(a.g, b.g) and torch.equal(a.x, b.x)
        assert not b.prev[pin].any() and not b.last[pin].any()
    b = mem.intervene(a, "scale_only", pin)
    torch.testing.assert_close(a.last / a.log.exp(), b.last / b.log.exp())


def test_memory_factorization(mem):
    pin, a = sample(mem)
    n = 3 * (~pin).sum()
    r = mem.read_features(a.g, a.last.double(), n)
    z = mem.write_features(a.prev.double(), a.last.double(), a.g, a.g.new_tensor(-1.0), n)
    values = json.loads(Path(mem.__file__).with_name("memory_weights.json").read_text())
    for k, v in values.items():
        mode = k.split("_")[0]
        read, write, bias = mem.split_weights(v, mode, "cpu")
        latent = write @ z
        direct = torch.cat([r, z])[mem.CHANNELS[mode]] @ z.new_tensor(v[:-1]) + v[-1]
        assert latent.ndim == 0
        torch.testing.assert_close(read @ r + latent + bias, direct)


def test_permutation_undo(mem):
    pin, a = sample(mem)

    def pointwise(g, prev, last, log, pin, graph, i):
        return g + prev - last, log

    o = SimpleNamespace(pinned=pin, direct_graph=None)
    d, s = mem.propose(o, pointwise, a, 2)
    b, t = mem.spatial_proposal(o, pointwise, a, 2, "graph")
    torch.testing.assert_close(d, b)
    torch.testing.assert_close(s, t)


def test_sequence_memory_controls(mem):
    at = mem.memory_controls
    assert at("prime", 0) == at("prime_lock", 0) == (1, False, True)
    assert at("lock", 0) == (0, True, False)
    for i in range(1, 8):
        assert at("lock", i) == at("prime_lock", i) == (0, True, False)
        assert at("response", i) == at("prime", i) == (0, True, True)
        assert at("pure_carry", i) == at("pure_reset", i) == (0, False, False)
        assert at("probe", i) == (1, False, False)


def test_sequence_retains_early_abort(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research/mslopt"))
    report = importlib.import_module("memory_report")
    good = dict(
        base=[10.0, 1.0, 1.0, 0.0], first=[8.0, 0.7, 1.0, 0.0], g8=[7.0, 0.2, 1.0, 0.0], g30=[6.0, 0.001, 1.0, 0.0]
    )
    aborted = dict(good, g30=[None, None, None, None])
    group = {
        (s, f, 0): dict(rows=dict(probe=[good] * 4, lock=[good, aborted]))
        for s in [3, 11]
        for f in ("proc_cloth", "tet")
    }
    z = report.sequence_stats(group, 4)
    assert z["all"]["lock"]["bad"] == 12 and z["all"]["lock"]["hit30"] == 4
    d = z["all"]["lock"]["vs"]["probe"]
    assert d["hit30"]["ci"] == [-12.0, -12.0] and d["first_up_or_failed"]["net"] == 12
    group[3, "tet", 0]["rows"]["probe"][0] = dict(good, base=[10.0, 1.1, 1.0, 0.0])
    with pytest.raises(ValueError, match="Unmatched start"):
        report.sequence_stats(group, 4)
