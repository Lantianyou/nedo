"""Regression checks for single-shot perturbations and their measurement."""

import json
import subprocess
import sys

import numpy as np
import pytest
from research.official_lopt.perturbation import difference, shift_ulps, summarize
from research.official_lopt.protocol import ROOT, sha
from scripts.research.official_perturbation import verify_pair


def test_ulp_signs_follow_original_vertices_and_leave_pins_and_source_alone():
    x = np.array([[1, -1, 2], [-0.0, 0.0, 0.0], [-3, 7, 0], [4, 3, -3]], dtype=np.float32)
    original = x.tobytes()
    ids = np.arange(4)
    order = np.array([1, 3, 0, 2])
    pins = np.array([False, False, True, False])
    assert shift_ulps(x, ids, pins, ulps=0, seed=1).tobytes() == original
    one = shift_ulps(x, ids, pins, ulps=1, seed=1)
    four = shift_ulps(x, ids, pins, ulps=4, seed=1)
    assert np.array_equal(one[pins], x[pins])
    assert np.array_equal(four[order], shift_ulps(x[order], order, pins[order], ulps=4, seed=1))
    assert np.array_equal(np.sign(one - x), np.sign(four - x))
    for _ in range(3):
        one = shift_ulps(one, ids, pins, ulps=1, seed=1)
    assert np.array_equal(one, four)
    assert x.tobytes() == original
    with pytest.raises(ValueError, match="free vertex"):
        shift_ulps(x, ids, pins, ulps=1, seed=1, vertex=2)
    local = shift_ulps(x[order], order, pins[order], ulps=1, seed=1, vertex=1)
    diff = difference(x[order], local, order)
    assert diff["changed_components"] == 3 and diff["changed_vertices"] == 1 and diff["max_vertex"] == 1
    assert diff["rms"] > 0  # FP32 subnormals must survive squaring.


def test_per_vertex_norm_and_nonfinite_guard():
    x = np.zeros((2, 3), dtype=np.float32)
    y = x.copy()
    y[0] = [0, 3, 4]
    delta = difference(x, y, [7, 9])
    assert delta["rms"] == pytest.approx(5 / np.sqrt(2))
    assert delta["max_norm"] == 5 and delta["max_vertex"] == 7
    y[0, 1] = np.inf
    with pytest.raises(ValueError, match="nonfinite"):
        difference(x, y)


def test_summary_preserves_intermediate_failure_and_rejects_gaps():
    clean = dict(max_norm=0, rms=0, max_vertex=None, changed_vertices=0)
    changed = dict(max_norm=0.02, rms=0.01, max_vertex=7, changed_vertices=1)
    frames = [dict(step=i, positions=clean, bad_edge_fraction=0.0, edge_max=1.0) for i in range(1, 5)]
    frames[2].update(positions=changed, bad_edge_fraction=0.06)
    inner = [dict(step=3, iteration=i, positions=v, gradient=v, update=v) for i, v in enumerate([clean, changed], 1)]
    args = dict(steps=4, inject_step=2, count=2, scale=0.001)
    out = summarize(frames, inner, **args)
    assert out["first_position_iteration"] == 2 and out["first_position_step"] == 3
    assert out["peak_mm"] == 20 and out["peak_vertex"] == 7 and out["final_rms_gain"] == 0
    assert out["first_edge_limit"] == out["peak_bad_edge_step"] == out["peak_step"] == 3
    for broken, it in [(frames[1:], inner), (frames, inner[::-1]), (frames, inner[:1] * 2)]:
        with pytest.raises(ValueError, match="observation"):
            summarize(broken, it, **args)


def test_pair_refuses_changed_inputs_false_zero_and_no_op():
    rollout = dict(
        initial="a", body="b", runtime={"mass": "m"}, frames=[dict(step=3)], metrics=[dict(step=3)], first_limit=None
    )
    base = dict(state_before="a", rollout=rollout, trace_sha256="b", injection=dict(changed_components=0))
    verify_pair(base, base, zero=True)
    with pytest.raises(ValueError, match="ineffective"):
        verify_pair(base, base, zero=False)
    with pytest.raises(ValueError, match="zero control"):
        verify_pair(base, dict(base, trace_sha256="c"), zero=True)
    with pytest.raises(ValueError, match="state mismatch"):
        verify_pair(base, dict(base, state_before="changed"), zero=False)
    with pytest.raises(ValueError, match="mass"):
        verify_pair(base, dict(base, rollout=dict(rollout, runtime={"mass": "x"})), zero=False)


@pytest.mark.cuda
@pytest.mark.parametrize("vertex", [None, 10646, 19484])
def test_release_perturbation_propagation(tmp_path, vertex):
    if not ROOT.is_dir():
        pytest.skip("official assets are provisioned on the cluster")
    out = tmp_path / "probe"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.research.official_perturbation",
            "--steps",
            "4",
            "--ulps",
            "1",
            *([] if vertex is None else ["--vertex", str(vertex)]),
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    report = json.loads((out / "report.json").read_text())
    assert report["zero_reproduced"] and report["inputs"]["diagnostic_only"]
    trials = report["trials"]
    assert len({t["state_before"] for t in trials.values()}) == 1
    assert trials["zero"]["trace_sha256"] == trials["baseline"]["trace_sha256"]
    assert trials["ulp-1"]["injection"]["changed_components"] > 0
    arm = "division" if vertex is None else "ulp-1"
    path = out / arm / "trace.jsonl"
    assert sha(path) == trials[arm]["trace_sha256"]
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 24 and rows[1]["positions"]["changed_components"] == 0
    if vertex is None:
        assert trials[arm]["injection"]["changed_components"] == 188
        assert rows[2]["candidate"]["changed_components"] == 17
        counts = [38, 1026, 18566]
    else:
        assert "division" not in trials
        assert trials[arm]["injection"]["max_vertex"] == vertex
        assert trials[arm]["injection"]["changed_components"] == 3
        assert rows[2]["candidate"]["changed_components"] == (1 if vertex == 10646 else 0)
        counts = [131, 486, 3228] if vertex == 10646 else [0, 0, 0]
    assert [r["positions"]["changed_vertices"] for r in rows if r["iteration"]][:3] == counts
    assert trials[arm]["summary"]["first_position_step"] == (3 if counts[0] else None)
