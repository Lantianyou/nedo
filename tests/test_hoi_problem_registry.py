"""Executable schema & cross-link invariants for the NeDO-HOI Spec and Problem Set."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = REPO_ROOT / "docs" / "NEDO_HOI_SPEC.md"
PROBLEMS_MD = REPO_ROOT / "research" / "PROBLEMS.md"
PROBLEMS_DIR = REPO_ROOT / "research" / "problems"

ALLOWED_BUCKETS = frozenset({"physics_model", "solver_numerics", "nn_training", "fused_perf"})
ALLOWED_PRIORITIES = frozenset({"P0", "P1", "P2"})
ALLOWED_STATUSES = frozenset({"open", "diagnosing", "in_progress", "verified", "promoted_to_guard"})
REQUIRED_FIELDS = (
    "id",
    "title",
    "priority",
    "status",
    "milestone",
    "bucket",
    "secondary_buckets",
    "board_task_id",
    "evidence",
    "repro_probe",
    "four_way_matrix",
    "root_cause_hypothesis",
    "anti_seesaw_guardrails",
    "close_criteria",
    "promotion_target",
)
FOUR_WAY_KEYS = ("f64_newton", "eager_f32", "fused_graph", "champion_nn")


@pytest.mark.cpu
def test_hoi_spec_and_problem_cards_schema() -> None:
    assert SPEC_PATH.is_file(), "missing docs/NEDO_HOI_SPEC.md"
    assert PROBLEMS_MD.is_file(), "missing research/PROBLEMS.md"
    cards = sorted(PROBLEMS_DIR.glob("PROB-*.yaml"))
    assert len(cards) >= 8, f"expected >= 8 baseline problem cards, found {len(cards)}"

    registry_text = PROBLEMS_MD.read_text(encoding="utf-8")
    seen_ids: set[str] = set()

    for path in cards:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert isinstance(data, dict), f"{path.name} must parse to a YAML mapping"
        missing = [k for k in REQUIRED_FIELDS if k not in data]
        assert not missing, f"{path.name} missing required fields: {missing}"

        prob_id = str(data["id"])
        assert prob_id == path.stem, f"{path.name}: id {prob_id!r} != filename stem {path.stem!r}"
        assert prob_id not in seen_ids, f"duplicate problem id: {prob_id}"
        seen_ids.add(prob_id)

        assert data["priority"] in ALLOWED_PRIORITIES, f"{prob_id}: invalid priority {data['priority']!r}"
        assert data["status"] in ALLOWED_STATUSES, f"{prob_id}: invalid status {data['status']!r}"
        assert data["bucket"] in ALLOWED_BUCKETS, f"{prob_id}: invalid bucket {data['bucket']!r}"
        for sb in data["secondary_buckets"]:
            assert sb in ALLOWED_BUCKETS, f"{prob_id}: invalid secondary bucket {sb!r}"
            assert sb != data["bucket"], f"{prob_id}: secondary bucket duplicates primary bucket {sb!r}"

        assert isinstance(data["board_task_id"], str) and data["board_task_id"].startswith("msg_"), (
            f"{prob_id}: expected bound Vercel Board task id (msg_*), got {data['board_task_id']!r}"
        )
        assert isinstance(data["evidence"], list) and len(data["evidence"]) >= 1
        assert isinstance(data["anti_seesaw_guardrails"], list) and len(data["anti_seesaw_guardrails"]) >= 1
        assert isinstance(data["close_criteria"], list) and len(data["close_criteria"]) >= 1

        fw = data["four_way_matrix"]
        assert isinstance(fw, dict), f"{prob_id}: four_way_matrix must be a mapping"
        for k in FOUR_WAY_KEYS:
            assert k in fw and fw[k], f"{prob_id}: four_way_matrix missing {k!r}"

        assert f"problems/{path.name}" in registry_text, f"{path.name} not linked in research/PROBLEMS.md"
