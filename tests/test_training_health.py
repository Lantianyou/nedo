"""Signal accounting, optimizer guardrails, and post-save checkpoint notices."""

from __future__ import annotations

import json
import sys
from dataclasses import replace

import pytest
import torch
import torch.distributed as dist

from nedo.train.multiphysics import family, generalist
from nedo.train.multiphysics.health import FamilySignal, UpdateGuard, gradient_norm, rank_consensus, reduce_signals

pytestmark = pytest.mark.cpu


def test_rates_have_distinct_denominators():
    s = FamilySignal()
    for norm in (None, float("nan"), 0.0, 4.0):
        s.record(
            norm, True, {"residual_calls": 3, "residual_active": 1, "residual_eligible": 2, "residual_bypassed": 1}
        )
    s.record(2.0, False, {})  # valid family, but the combined rank was discarded
    r = s.report()
    assert (r["grad_norm_mean"], r["grad_invalid"], r["grad_zero"]) == (2, 2, 1)
    assert r["grad_effective_rate"] == 1 / 5
    assert r["residual_active_rate"] == 1 / 3
    assert r["residual_bypassed"] == 4
    assert FamilySignal().report()["residual_active_rate"] is None
    p = torch.nn.Parameter(torch.ones(2))
    assert gradient_norm([p]) == 0
    p.grad = torch.tensor([3.0, 4.0])
    assert gradient_norm([p]) == 5


def test_guard_on_realistic_skips():
    guard = UpdateGuard(32)
    for i in range(99):
        assert guard.observe(i % 20 == 0) is None
    assert guard.observe(False) == "excessive_skips"
    guard = UpdateGuard(2)
    assert [guard.observe(ok) for ok in (False, True, False, False)] == [None, None, None, "consecutive_no_updates"]
    disabled = UpdateGuard(0, max_skipped=0)
    assert all(disabled.observe(False) is None for _ in range(120))


def _distributed_worker(rank, init):
    dist.init_process_group("gloo", init_method=init, rank=rank, world_size=2)
    try:
        device = torch.device("cpu")
        s = FamilySignal()
        s.record(3.0 if rank else 0.0, True, {})
        assert rank_consensus(True, bool(rank), rank == 0, device) == (2, True, True)
        assert rank_consensus(False, False, False, device) == (0, False, False)
        assert rank_consensus(True, False, False, device) == (2, False, False)
        p = torch.nn.Parameter(torch.ones(1))
        p.grad = torch.tensor([float("nan") if not rank else 4.0])
        valid, active, stop = rank_consensus(bool(rank), bool(rank), False, device)
        assert (valid, active, stop) == (1, True, False)
        generalist._allreduce_grads([p], 2, local_ok=bool(rank), valid_ranks=valid)
        assert p.grad.item() == 4
        summary = reduce_signals({"rod": s}, device)["rod"]
        assert (summary["rank_batches"], summary["grad_effective_rate"], summary["grad_norm_mean"]) == (2, 0.5, 1.5)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires CPU Gloo")
def test_collective_decisions_match_on_all_ranks(tmp_path):
    torch.multiprocessing.spawn(_distributed_worker, args=((tmp_path / "init").as_uri(),), nprocs=2)


def run_tiny(monkeypatch, tmp_path, *args, signal=1.0, stop_at=None, masked=False):
    """Use the real trainer loop with a single parameter and no data dependencies."""

    class Adapter:
        def __init__(self, network, device, **kwargs):
            self.p = next(network.parameters())

        def forward_loss(self, step):
            if step == stop_at:
                (tmp_path / "auto_bench/stop.json").write_text("{}")
            loss = self.p.sum() * signal
            if masked:
                loss.register_hook(lambda grad: pytest.fail("backpropagated a masked batch"))
            return loss, dict(loss=1, rho_K=1, monotone_rate=1, resets=0, zero_residual_jacobian=masked)

    monkeypatch.setattr(generalist, "build_from_config", lambda *a, **kw: torch.nn.Linear(1, 1))
    rod = family.family_spec("rod")
    monkeypatch.setitem(family._REGISTRY, "rod", replace(rod, factory=lambda ctx: Adapter(ctx.network, ctx.device)))
    monkeypatch.setattr(generalist, "_parameter_groups", lambda *a: {})
    monkeypatch.setattr(generalist, "_build_optimizers", lambda model, lr: [torch.optim.SGD(model.parameters(), lr)])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(sys, "argv", ["train", "--out", str(tmp_path), "--families", "rod", *args])
    generalist.main()
    return [json.loads(ln) for ln in (tmp_path / "train.jsonl").read_text().splitlines()]


@pytest.mark.parametrize(("decay", "prefix"), [("0.9", "weights_ema"), ("0", "weights")])
def test_real_save_schedule(monkeypatch, tmp_path, decay, prefix):
    log = run_tiny(
        monkeypatch, tmp_path, "--steps", "250", "--save-every", "150", "--auto-bench", "funnel", "--ema-decay", decay
    )
    events = tmp_path / "auto_bench"
    assert (events / "done").exists()
    assert [f.stem for f in sorted(events.glob("*.ready"))] == ["000000150", "000000250"]
    for path in events.glob("*.ready"):
        event = json.loads(path.read_text())
        assert event["ckpt"] == f"{prefix}_{event['step']:06d}.pt"
        assert torch.load(tmp_path / event["ckpt"], weights_only=True)["step"] == event["step"]
        assert event["patience"] == 0
    assert log[-1]["updates"] == 250
    assert log[-1]["families"]["rod"]["grad_effective_rate"] == 1


def test_zero_signal_stops_without_saving(monkeypatch, tmp_path):
    log = run_tiny(monkeypatch, tmp_path, "--steps", "10", "--max-inactive-steps", "2", signal=0.0)
    assert log[-1]["stop_reason"] == "consecutive_no_updates"
    assert log[-1]["updates"] == 0
    assert (tmp_path / "early_stop.json").exists()
    assert not list(tmp_path.glob("*.pt"))
    assert not (tmp_path / "auto_bench").exists()


def test_worker_request_stops_cooperatively(monkeypatch, tmp_path):
    log = run_tiny(
        monkeypatch, tmp_path, "--steps", "12", "--auto-bench", "funnel", "--screen-patience", "2", stop_at=3
    )
    assert (log[-1]["step"], log[-1]["stop_reason"]) == (5, "screen_patience")


def test_entire_batch_mask_skips_backward_and_counts_valid_zero(monkeypatch, tmp_path):
    log = run_tiny(monkeypatch, tmp_path, "--steps", "1", masked=True, signal=0.0)
    stats = log[0]["families"]["rod"]
    assert stats["backward_bypassed"] == stats["grad_zero"] == 1
    assert stats["grad_invalid"] == log[0]["updates"] == 0
