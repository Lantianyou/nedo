"""Canonical small-matrix and contact-barrier numerics shared across NeDO.

Torch kernels live in :mod:`nedo.numerics.sym3` and :mod:`nedo.numerics.barrier`; Warp ``@wp.func``
versions live in :mod:`nedo.numerics.warp_sym3` and :mod:`nedo.numerics.warp_barrier` (import those
explicitly so this package stays importable without initialising Warp).

Exam-integrity rule: ``src/nedo/bench_v2`` and ``src/nedo/eval`` transitively import several modules
that carry their own copies of these routines (``physics/abd/math.py``, ``energy/tet_hessian.py``,
``energy/contact.py``, ``energy/cloth_hessian.py``, ``physics/abd/surface_ipc.py``, ``nn/sa_amg.py``,
``nn/fused/*``). Those copies are frozen; this package must stay *outside* that import closure
(see ``scripts/research/exam_closure.py``) and ``tests/test_numerics_parity.py`` pins every canonical
routine to the frozen copy it mirrors (bitwise where the arithmetic is identical).
"""

from .barrier import ipc_barrier_derivatives
from .sym3 import (
    eigh3x3_jacobi,
    eigh_sym_jacobi,
    pack_sym3x3,
    solve_sym3x3,
    solve_sym3x3_fallback,
    unpack_sym3x3,
)

__all__ = [
    "eigh3x3_jacobi",
    "eigh_sym_jacobi",
    "ipc_barrier_derivatives",
    "pack_sym3x3",
    "solve_sym3x3",
    "solve_sym3x3_fallback",
    "unpack_sym3x3",
]
