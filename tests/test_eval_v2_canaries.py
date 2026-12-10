"""Pytest suite for eval-v2 3/3 Canary Fake-Solver Refutation & Ref Certificate enforcement."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from nedo.eval.canaries import run_canary_refutation_suite


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Canary refutation tests")
def test_eval_v2_catches_all_three_canary_fake_solvers(tmp_path: Path):
    res = run_canary_refutation_suite(tmp_path / "ref_cache", torch.device("cuda"), frames_override=10)
    assert res["control_passed"], f"Certified exact ref failed eval-v2 gate: {res['details']['exact_ref_control']}"
    assert res["canaries_caught"] == 3, f"Expected 3/3 canaries caught, got {res['canaries_caught']}/3: {res['details']}"
    assert res["all_passed"]
