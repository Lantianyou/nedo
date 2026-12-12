"""Unit tests for zero-overhead-when-disabled NVTX & PyTorch Profiler instrumentation."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest
import torch

from nedo import profile as nedo_profile


@pytest.mark.cpu
def test_default_disabled_and_configure_roundtrip(monkeypatch: pytest.MonkeyPatch) -> None:
    """Profiling defaults to disabled and configure() round-trips cleanly across modes."""
    prev_enabled = nedo_profile.ENABLED
    prev_torch = nedo_profile.USE_TORCH_RECORD
    try:
        monkeypatch.delenv("NEDO_PROFILE", raising=False)
        nedo_profile.configure()
        assert nedo_profile.ENABLED is False
        assert nedo_profile.USE_TORCH_RECORD is False

        nedo_profile.configure("nvtx")
        assert nedo_profile.ENABLED is True
        assert nedo_profile.USE_TORCH_RECORD is False

        nedo_profile.configure("1")
        assert nedo_profile.ENABLED is True
        assert nedo_profile.USE_TORCH_RECORD is False

        nedo_profile.configure("torch")
        assert nedo_profile.ENABLED is True
        assert nedo_profile.USE_TORCH_RECORD is True

        nedo_profile.configure("all")
        assert nedo_profile.ENABLED is True
        assert nedo_profile.USE_TORCH_RECORD is True

        nedo_profile.configure("off")
        assert nedo_profile.ENABLED is False
        assert nedo_profile.USE_TORCH_RECORD is False

        monkeypatch.setenv("NEDO_PROFILE", "nvtx")
        nedo_profile.configure(None)
        assert nedo_profile.ENABLED is True
        assert nedo_profile.USE_TORCH_RECORD is False

        with pytest.raises(ValueError, match="Unknown NEDO_PROFILE mode"):
            nedo_profile.configure("bogus_mode")
    finally:
        nedo_profile.ENABLED = prev_enabled
        nedo_profile.USE_TORCH_RECORD = prev_torch


@pytest.mark.cpu
def test_trace_context_none_is_noop() -> None:
    """trace_context(None) and non-zero rank without profile_all_ranks do not enable profiling."""
    nedo_profile.configure("off")
    with nedo_profile.trace_context(None) as handle:
        assert nedo_profile.ENABLED is False
        assert nedo_profile.USE_TORCH_RECORD is False
        handle.step()
    assert nedo_profile.ENABLED is False

    with nedo_profile.trace_context(Path("/tmp/should_not_be_created_nedo_rank1"), rank=1) as handle:
        assert nedo_profile.ENABLED is False
        handle.step()
    assert nedo_profile.ENABLED is False


@pytest.mark.cpu
def test_trace_context_cpu_exports_and_restores_state(tmp_path: Path) -> None:
    """trace_context writes gzipped Chrome trace + summary table and restores previous mode."""
    nedo_profile.configure("off")
    assert nedo_profile.ENABLED is False

    with nedo_profile.trace_context(tmp_path, wait=0, warmup=0, active=1) as handle:
        assert nedo_profile.ENABLED is True
        assert nedo_profile.USE_TORCH_RECORD is True
        with nedo_profile.nvtx_range("test.cpu_span"):
            a = torch.randn(32, 32)
            b = torch.randn(32, 32)
            _ = a @ b
        handle.step()

    assert nedo_profile.ENABLED is False
    assert nedo_profile.USE_TORCH_RECORD is False

    trace_file = tmp_path / "trace_rank0.json.gz"
    summary_file = tmp_path / "summary_rank0.txt"
    assert trace_file.is_file() and trace_file.stat().st_size > 0
    assert summary_file.is_file() and summary_file.stat().st_size > 0

    with gzip.open(trace_file, "rt", encoding="utf-8") as fh:
        payload = json.load(fh)
    assert isinstance(payload.get("traceEvents"), list)
    assert len(payload["traceEvents"]) > 0
    assert "CPU time" in summary_file.read_text(encoding="utf-8")

    # Verify restoration to prior non-off mode even if an exception occurs inside the block.
    nedo_profile.configure("nvtx")
    err_dir = tmp_path / "err_restore"
    with pytest.raises(RuntimeError, match="boom"):
        with nedo_profile.trace_context(err_dir, wait=0, warmup=0, active=1):
            assert nedo_profile.USE_TORCH_RECORD is True
            raise RuntimeError("boom")
    assert nedo_profile.ENABLED is True
    assert nedo_profile.USE_TORCH_RECORD is False
    nedo_profile.configure("off")


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode", ["nvtx", "torch"])
def test_cuda_graph_capture_safety(mode: str) -> None:
    """push/pop and nvtx_range inside torch.cuda.graph() capture and replay cleanly in nvtx and torch modes."""
    device = torch.device("cuda")
    nedo_profile.configure(mode)
    try:
        x = torch.randn(64, 64, device=device)
        w = torch.randn(64, 64, device=device)
        out = torch.empty_like(x)

        def _body() -> None:
            nedo_profile.push("test.capture.outer")
            try:
                with nedo_profile.nvtx_range("test.capture.inner"):
                    torch.mm(x, w, out=out)
            finally:
                nedo_profile.pop()

        # Warmup on side stream before capture
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            for _ in range(2):
                _body()
        torch.cuda.current_stream(device).wait_stream(stream)

        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg, stream=stream):
            _body()

        expected = x @ w
        out.zero_()
        cg.replay()
        torch.cuda.synchronize(device)
        torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)
    finally:
        nedo_profile.configure("off")
