"""Unit tests for the fused single-block Triton cyclic Jacobi eigensolver."""
from __future__ import annotations

import torch

try:
    import pytest
except ImportError:  # pragma: no cover
    pytest = None  # type: ignore[assignment]

from nedo.nn.multigrid import _jacobi_eigh_small, _round_robin_pairs


def _check_eigh_accuracy(A: torch.Tensor, evals: torch.Tensor, evecs: torch.Tensor, *, tol: float = 1e-10) -> None:
    m = A.shape[0]
    ref_w, _ = torch.linalg.eigh(A)
    got_w = torch.sort(evals).values
    assert torch.allclose(got_w, ref_w, atol=tol, rtol=tol), f"eval err={(got_w - ref_w).abs().max().item():.2e}"
    recon = (evecs * evals[None, :]) @ evecs.T
    assert torch.allclose(recon, A, atol=tol, rtol=tol), f"recon err={(recon - A).abs().max().item():.2e}"
    eye = torch.eye(m, dtype=A.dtype, device=A.device)
    orth = evecs.T @ evecs
    assert torch.allclose(orth, eye, atol=tol, rtol=tol), f"orth err={(orth - eye).abs().max().item():.2e}"


def _run_random_symmetric_cpu(m: int) -> None:
    torch.manual_seed(100 + m)
    X = torch.randn((m, m), dtype=torch.float64)
    A = 0.5 * (X + X.T)
    evals, evecs = _jacobi_eigh_small(A, sweeps=8)
    _check_eigh_accuracy(A, evals, evecs, tol=1e-9)


def _run_triton_cuda_and_graph(m: int) -> None:
    device = torch.device("cuda")
    torch.manual_seed(200 + m)
    X = torch.randn((m, m), dtype=torch.float64, device=device)
    A = 0.5 * (X + X.T)
    pr, qr = _round_robin_pairs(m)
    p_r = torch.tensor(pr, dtype=torch.long, device=device)
    q_r = torch.tensor(qr, dtype=torch.long, device=device)

    evals, evecs = _jacobi_eigh_small(A, sweeps=8, p_rounds=p_r, q_rounds=q_r)
    _check_eigh_accuracy(A, evals, evecs, tol=1e-10)

    A_buf = A.clone()
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream(device=device)
    s.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(s):
        _jacobi_eigh_small(A_buf, sweeps=8, p_rounds=p_r, q_rounds=q_r)
        with torch.cuda.graph(g, stream=s):
            g_evals, g_evecs = _jacobi_eigh_small(A_buf, sweeps=8, p_rounds=p_r, q_rounds=q_r)
    torch.cuda.current_stream(device).wait_stream(s)

    A_hsub = torch.zeros((m, m), dtype=torch.float64, device=device)
    active = max(1, m // 2)
    U = torch.randn((active, 64), dtype=torch.float64, device=device)
    V = U + 0.15 * torch.randn((active, 64), dtype=torch.float64, device=device)
    G = U @ V.T
    H = 0.5 * (G + G.T)
    d = H.diagonal().abs().clamp_min(1e-6).sqrt()
    H = H / (d[:, None] * d[None, :])
    A_hsub[:active, :active] = H
    A_buf.copy_(A_hsub)
    g.replay()
    _check_eigh_accuracy(A_hsub, g_evals, g_evecs, tol=1e-10)

    A_buf.zero_()
    g.replay()
    assert float(g_evals.abs().max().item()) == 0.0
    _check_eigh_accuracy(A_buf, g_evals, g_evecs, tol=1e-12)


if pytest is not None:

    @pytest.mark.parametrize("m", [2, 3, 4, 7, 8, 12, 16, 20, 28, 32])
    def test_jacobi_eigh_random_symmetric_cpu(m: int) -> None:
        _run_random_symmetric_cpu(m)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    @pytest.mark.parametrize("m", [2, 3, 4, 7, 8, 12, 16, 20, 28, 32])
    def test_jacobi_eigh_triton_cuda_and_graph(m: int) -> None:
        _run_triton_cuda_and_graph(m)


if __name__ == "__main__":
    for _m in [2, 3, 4, 7, 8, 12, 16, 20, 28, 32]:
        _run_random_symmetric_cpu(_m)
        if torch.cuda.is_available():
            _run_triton_cuda_and_graph(_m)
    print("ALL JACOBI EIGH TESTS PASSED (CPU + CUDA + CUDA GRAPH)")
