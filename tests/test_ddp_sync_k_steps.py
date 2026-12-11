"""Unit tests for DDP cross-rank k_steps synchronization."""
from __future__ import annotations

import torch
import torch.distributed as dist

from nedo.train.multiphysics.optim import sync_ddp_k_steps


def test_sync_ddp_k_steps_single_process() -> None:
    assert sync_ddp_k_steps(7, torch.device("cpu"), enabled=True) == 7
    assert sync_ddp_k_steps(12, torch.device("cpu"), enabled=False) == 12


def test_sync_ddp_k_steps_broadcast_mock(monkeypatch=None) -> None:
    orig_avail = dist.is_available
    orig_init = dist.is_initialized
    orig_ws = dist.get_world_size
    orig_bcast = dist.broadcast
    calls: list[int] = []

    def fake_bcast(tensor: torch.Tensor, src: int = 0) -> None:
        calls.append(src)
        tensor.fill_(11)

    try:
        dist.is_available = lambda: True  # type: ignore[assignment]
        dist.is_initialized = lambda: True  # type: ignore[assignment]
        dist.get_world_size = lambda: 4  # type: ignore[assignment]
        dist.broadcast = fake_bcast  # type: ignore[assignment]
        assert sync_ddp_k_steps(3, torch.device("cpu"), enabled=True) == 11
        assert calls == [0]
        assert sync_ddp_k_steps(3, torch.device("cpu"), enabled=False) == 3
        assert calls == [0]
    finally:
        dist.is_available = orig_avail  # type: ignore[assignment]
        dist.is_initialized = orig_init  # type: ignore[assignment]
        dist.get_world_size = orig_ws  # type: ignore[assignment]
        dist.broadcast = orig_bcast  # type: ignore[assignment]


if __name__ == "__main__":
    test_sync_ddp_k_steps_single_process()
    test_sync_ddp_k_steps_broadcast_mock()
    print("ALL DDP SYNC K_STEPS TESTS PASSED")
