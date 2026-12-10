"""Pytest suite for eval-v2.1 4/4 Canary Refutation & Float64 Ref Certificate enforcement."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from nedo.eval.canaries import run_canary_refutation_suite


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Canary refutation tests")
def test_eval_v2_catches_all_four_canaries(tmp_path: Path):
    res = run_canary_refutation_suite(tmp_path / "ref_cache", torch.device("cuda"), frames_override=10)
    assert res["control_passed"], f"Certified exact ref failed eval-v2.1 gate: {res['details']['exact_ref_control']}"
    assert res["canaries_caught"] == 4, f"Expected 4/4 canaries caught, got {res['canaries_caught']}/4: {res['details']}"
    assert res["details"]["canary4_frozen_ref_certifier"]["status"] == "INVALID_EXAM"
    assert res["all_passed"]
