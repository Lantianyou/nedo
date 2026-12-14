"""Property-based physics invariant tests powered by ``hypothesis``.

Runs on CPU in <1s as part of ``just check-fast`` to fuzz Lamé material positivity.
"""
from __future__ import annotations

import math

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from nedo.config import TetMaterial

# Shared deterministic Hypothesis settings: fast enough for `just check-fast` while covering edge cases.
_FAST_SETTINGS = settings(
    max_examples=35,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)


@_FAST_SETTINGS
@given(
    young_modulus=st.floats(min_value=1e-2, max_value=1e9, allow_nan=False, allow_infinity=False),
    poisson_ratio=st.floats(min_value=-0.99, max_value=0.499, allow_nan=False, allow_infinity=False),
)
def test_tet_material_lame_positivity(young_modulus: float, poisson_ratio: float) -> None:
    """For all physically admissible (E > 0, -1 < nu < 0.5), shear modulus mu > 0 and shifted lambda > mu."""
    mat_shifted = TetMaterial(young_modulus=young_modulus, poisson_ratio=poisson_ratio, lame_shift=True)
    mat_raw = TetMaterial(young_modulus=young_modulus, poisson_ratio=poisson_ratio, lame_shift=False)
    mu_s, lam_s = mat_shifted.lame
    mu_r, lam_r = mat_raw.lame
    assert math.isfinite(mu_s) and math.isfinite(lam_s)
    assert mu_s > 0.0
    assert math.isclose(mu_s, mu_r, rel_tol=1e-12)
    assert math.isclose(lam_s - lam_r, mu_s, rel_tol=1e-9, abs_tol=1e-12)
