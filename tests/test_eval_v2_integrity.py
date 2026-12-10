"""Integrity checks for eval-v2: Single Assembly Path enforcement + 4-family & contact FD checks."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch

from nedo.eval.fd_checks import (
    check_abd_fd,
    check_cloth_with_contact_fd,
    check_coupled_fd,
    check_rod_fd,
    check_tet_with_contact_fd,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_DIRECT_IMPORTS = {"cloth_block_hessian6", "add_contact_hessian6", "eval_batched_tet_packed"}
GUARDED_EVAL_FILES = (
    "src/nedo/eval/phase0_gate.py",
    "src/nedo/eval/cloth_suite.py",
    "src/nedo/eval/suite.py",
    "src/nedo/eval/eval_v2.py",
    "src/nedo/eval/ref_cache.py",
    "src/nedo/eval/canaries.py",
)


class TestSingleAssemblyPath:
    def test_eval_scripts_never_bypass_solver_hessian_assembly(self):
        """Ensure evaluator scripts never import low-level contact/cloth Hessian kernels directly."""
        violations: list[str] = []
        for rel in GUARDED_EVAL_FILES:
            path = REPO_ROOT / rel
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    for alias in node.names:
                        if alias.name in FORBIDDEN_DIRECT_IMPORTS:
                            violations.append(f"{rel}:{node.lineno} imports {alias.name}")
        assert not violations, "Single Assembly Path violated:\n" + "\n".join(violations)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Warp FD checks")
class TestFiniteDifferenceAssembly:
    def test_cloth_with_contact_fd(self):
        res = check_cloth_with_contact_fd(torch.device("cuda"))
        assert res["contact_hess_delta"] > 10.0, f"Contact Hessian missing on cloth: {res}"
        assert res["max_grad_rel_err"] < 1e-2, f"Cloth FD grad mismatch: {res}"
        assert res["contact_hess_rel_err"] < 1e-2, f"Cloth contact Hessian increment mismatch: {res}"
        assert res["loewner_min_eig"] > -5.0, f"Cloth GN block failed Loewner check: {res}"

    def test_tet_with_contact_fd(self):
        res = check_tet_with_contact_fd(torch.device("cuda"))
        assert res["contact_hess_delta"] > 10.0, f"add_contact_hessian6 missing on volumetric tet: {res}"
        assert res["max_grad_rel_err"] < 1e-2, f"Tet FD grad mismatch: {res}"
        assert res["max_hess_rel_err"] < 1e-2, f"Tet FD block Hessian mismatch: {res}"

    def test_abd_fd(self):
        res = check_abd_fd(torch.device("cuda"))
        assert res["max_grad_rel_err"] < 1e-4, f"ABD FD grad mismatch: {res}"
        assert res["max_hess_rel_err"] < 2e-3, f"ABD FD block Hessian mismatch: {res}"

    def test_rod_fd(self):
        res = check_rod_fd(torch.device("cuda"))
        assert res["max_grad_rel_err"] < 1e-2, f"Rod FD grad mismatch: {res}"
        assert res["max_hess_rel_err"] < 2e-2, f"Rod FD block Hessian mismatch: {res}"

    def test_coupled_fd(self):
        res = check_coupled_fd(torch.device("cuda"))
        assert res["max_grad_rel_err"] < 1e-2, f"Coupled FD grad mismatch: {res}"
        assert res["max_hess_rel_err"] < 2e-2, f"Coupled FD block Hessian mismatch: {res}"
        assert res["cloth_loewner_min_eig"] > -5.0, f"Coupled cloth GN Loewner mismatch: {res}"


class TestReportAndVlmVetoContracts:
    def test_vlm_veto_never_auto_promotes_champion(self):
        from nedo.eval.vlm_veto import build_blind_ab_assignment, evaluate_veto_decision

        key = build_blind_ab_assignment("R3B_4k", "V3_Champion", seed_salt="coupled_4way")
        pass_resp = {"verdict_A": "PASS", "verdict_B": "PASS", "questions": []}
        dec_pass = evaluate_veto_decision(pass_resp, key)
        assert dec_pass["promote_champion"] is False
        assert dec_pass["status"] == "PASS_PENDING_HUMAN_SIGN_OFF"

        cand_slot = dec_pass["candidate_blind_slot"]
        flag_resp = {
            "verdict_A": "PASS",
            "verdict_B": "PASS",
            "questions": [{"id": "q3_rigid_tilt_or_drift", cand_slot: True, "frame": 12, "panel": cand_slot, "evidence": "tilt"}],
        }
        dec_flag = evaluate_veto_decision(flag_resp, key)
        assert dec_flag["promote_champion"] is False
        assert dec_flag["vlm_verdict"] == "FLAG"
        assert dec_flag["status"] == "NEEDS_HUMAN_REVIEW"

    def test_report_v2_refuses_cross_version_mixing_and_marks_noise_floor_tie(self, tmp_path: Path):
        import json

        from nedo.eval.eval_v2 import EVAL_VERSION
        from nedo.eval.report_v2 import load_eval_v2_records, render_eval_v2_markdown

        p_bad = tmp_path / "mixed.jsonl"
        p_bad.write_text(
            json.dumps({"eval_version": "v1", "eval_harness_sha": "aaa", "model": "a", "deploy_K": 15}) + "\n"
            + json.dumps({"eval_version": EVAL_VERSION, "eval_harness_sha": "aaa", "model": "b", "deploy_K": 15}) + "\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="eval_version"):
            load_eval_v2_records(p_bad)

        recs = [
            {
                "eval_version": EVAL_VERSION, "eval_harness_sha": "abc123", "git_sha": "deadbeef",
                "model": "v2_w128", "parent": "", "deploy_K": 15, "ckpt_sha256": "1" * 64,
                "e2e_frame_ms_10k": 5.50, "e2e_p50_ms_10k": 5.50, "e2e_p95_ms_10k": 5.60,
                "coupled_dev_relE_safe_gm": 100.0, "coupled_dev_relE_safe_worst": 500.0,
                "eval_v2_gate_pass": False, "eval_v2_gate_failures": ["exploded=1/20"],
                "_jsonl_line": 1,
            },
            {
                "eval_version": EVAL_VERSION, "eval_harness_sha": "abc123", "git_sha": "deadbeef",
                "model": "D0_6k_w128", "parent": "v2_w128", "deploy_K": 15, "ckpt_sha256": "2" * 64,
                "e2e_frame_ms_10k": 5.42, "e2e_p50_ms_10k": 5.42, "e2e_p95_ms_10k": 5.52,
                "coupled_dev_relE_safe_gm": 20.0, "coupled_dev_relE_safe_worst": 100.0,
                "eval_v2_gate_pass": False, "eval_v2_gate_failures": ["relE_safe_gm"],
                "_jsonl_line": 2,
            },
        ]
        md = render_eval_v2_markdown(recs, noise_floor={"tie_band_pct": 3.0, "model": "D0_6k_w128", "deploy_K": 15, "repeats": 3, "e2e_frame_ms_runs": [5.4, 5.42, 5.44], "e2e_mean_ms": 5.42, "e2e_std_ms": 0.02, "e2e_span_pct": 0.74})
        assert "~TIE" in md
        assert "vs Anchor" in md and "vs Control" in md and "vs Parent" in md

