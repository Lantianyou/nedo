"""Shared pytest configuration: device markers for the NeDO test suite.

Single source of truth
----------------------
* A test that needs a CUDA GPU carries the explicit ``cuda`` marker: ``@pytest.mark.cuda`` on the
  function/class, or module-level ``pytestmark = pytest.mark.cuda``.
* Every other test is automatically marked ``cpu`` and MUST pass with no GPU visible
  (``CUDA_VISIBLE_DEVICES= pytest -m cpu``). Never decorate tests with ``pytest.mark.cpu`` by hand.
* ``cuda`` tests are skipped with one clear reason when torch (or Warp) cannot see a CUDA device.
  Tests must not probe ``torch.cuda.is_available()`` / ``wp.is_cuda_available()`` themselves;
  ``.auto/repo_lint.py`` enforces that outside this file.
* Tests that should run on both devices request the ``device`` fixture (parametrized over
  :data:`DEVICES`): the CPU variant is a ``cpu`` test, the CUDA variant is a ``cuda`` test.

Selection: ``just test-cpu`` (``-m "cpu and not slow"``, GPU hidden), ``just test-gpu`` (``-m "cuda and not slow"``), ``just test-gpu-all`` (``-m cuda``).
"""

from __future__ import annotations

import functools
from collections.abc import Generator

import pytest
import torch

#: Parametrization helper for "run on both devices" tests (see the ``device`` fixture).
DEVICES = [
    pytest.param("cpu", id="cpu"),
    pytest.param("cuda", id="cuda", marks=pytest.mark.cuda),
]


@functools.cache
def cuda_unavailable_reason() -> str | None:
    """Return why CUDA tests cannot run here, or ``None`` when torch and Warp both see a GPU."""
    if not torch.cuda.is_available():
        return "requires a CUDA GPU (torch.cuda.is_available() is False; run `just test-gpu` on a GPU host)"
    try:
        import warp as wp

        wp.config.quiet = True
        wp.init()
        if not wp.is_cuda_available():
            return "requires a CUDA GPU (Warp found no CUDA device)"
    except Exception as exc:  # pragma: no cover - broken driver / Warp install
        return f"requires a CUDA GPU (Warp CUDA init failed: {exc})"
    return None


@pytest.hookimpl(wrapper=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> Generator[None, None, None]:
    # Before `-m` deselection runs: tag everything that is not explicitly `cuda` as `cpu`.
    for item in items:
        if item.get_closest_marker("cpu") is not None and item.get_closest_marker("cuda") is not None:
            raise pytest.UsageError(f"{item.nodeid}: marked both cpu and cuda; `cpu` is implicit, drop it")
        if item.get_closest_marker("cuda") is None:
            item.add_marker(pytest.mark.cpu)
    yield
    # After deselection: skip the surviving `cuda` items when no GPU is usable (probed lazily, once).
    cuda_items = [item for item in items if item.get_closest_marker("cuda") is not None]
    if cuda_items and (reason := cuda_unavailable_reason()) is not None:
        skip = pytest.mark.skip(reason=reason)
        for item in cuda_items:
            item.add_marker(skip)


@pytest.fixture(params=DEVICES)
def device(request: pytest.FixtureRequest) -> torch.device:
    """Parametrize a test over CPU and CUDA; the CUDA variant carries the ``cuda`` marker."""
    return torch.device(request.param)


@pytest.fixture
def cuda_device() -> torch.device:
    """Return the active CUDA device for ``@pytest.mark.cuda`` tests."""
    return torch.device("cuda:0")
