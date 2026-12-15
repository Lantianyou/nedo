"""A comparison may share only its own predeclared seed-matched control."""

import json
import sys
from types import SimpleNamespace

import pytest
from scripts.research import shared_controls as sc

REV = "a" * 40
NONCE = "1" * 32
EXAMPLE = sc.study.HERE / "shared_controls.json"


def example(**changes):
    return {**sc.parse(EXAMPLE.read_bytes()), **changes}


def test_example_expands_to_one_control_per_seed(tmp_path):
    spec = example()
    batch, index = sc.expand(spec, REV, NONCE)
    path = tmp_path / "training.json"
    sc.study.write(path, batch)
    assert sc.batch_run.load_manifest(path) == batch
    assert index["job"] == sc.digest({**batch, "sha": REV, "replicate": ""})
    points = {p["name"]: p for p in batch["points"]}
    assert len(points) == 12
    assert len(index["pairs"]) == 9
    for seed in spec["seeds"]:
        pairs = [p for p in index["pairs"] if p["seed"] == seed]
        assert {p["arm"] for p in pairs} == set(spec["candidates"])
        for p in pairs:
            assert p["control"] == f"s{seed}-control"
            assert p["candidate"] == f"s{seed}-{p['arm']}"
            for key in ("control", "candidate"):
                args = points[p[key]]["args"]
                assert args[:2] == ["--seed", str(seed)] and args.count("--seed") == 1
                assert "--out" not in args and points[p[key]]["out_flag"] == "--out"
                assert args[args.index("--arch") + 1] == "equiv_minimal" and "--post-rms" not in args
                config = spec["control"] | (spec["candidates"][p["arm"]] if key == "candidate" else {})
                for field in ("steps", "save-every", "lr", "ema-decay"):
                    assert args[args.index("--" + field) + 1] == str(config[field])


def test_factorial_budget_and_independent_studies():
    control = {**example()["control"], "batch-size": 8, "cloth-pool-size": 12, "synthetic-pool-size": 16}
    spec = example(
        module="research.domain_study.train_domain",
        seeds=[9],
        control=control,
        candidates={"b16": {"batch-size": 16, "steps": 24512, "cloth-pool-size": 24, "synthetic-pool-size": 32}},
    )
    batch, index = sc.expand(spec, REV, NONCE)
    assert [p["args"][p["args"].index("--steps") + 1] for p in batch["points"]] == ["40000", "24512"]
    assert index["job"] != sc.expand(spec, REV, "2" * 32)[1]["job"]
    assert index["job"] != sc.expand(spec, "b" * 40, NONCE)[1]["job"]
    assert index["job"] != sc.expand({**spec, "protocol": "other"}, REV, NONCE)[1]["job"]


@pytest.mark.parametrize("seeds", [[], [1, 1], [True], [1.5], [-1], [2**32]])
def test_reject_invalid_seeds(seeds):
    with pytest.raises(ValueError, match="seeds"):
        sc.expand(example(seeds=seeds), REV, NONCE)


@pytest.mark.parametrize(
    "candidates",
    [
        {},
        {"control": {"lr": 0.5}},
        {"empty": {}},
        {"alias": {"lr": 0.0001}},
        {"same": {"lr": 1}, "other": {"lr": 1.0, "log-every": 100}},
        {"other": {"save-every": 20}},
        {"bad": {"seed": 1}},
        {"bad": {"module": "other"}},
        {"bad": {"protocol": "other"}},
        {"bad": {"steps": True}},
        {"bad": {"steps": 0}},
        {"bad": {"lr": "--seed=1"}},
        {"bad": {"arch": "{out}"}},
    ],
)
def test_reject_invalid_or_duplicate_hypotheses(candidates):
    with pytest.raises(ValueError):
        sc.expand(example(candidates=candidates), REV, NONCE)


@pytest.mark.parametrize(
    "option", ["seed", "see", "step", "ou", "out", "resume", "--seed", "save", "protocol", "module", "revision"]
)
def test_reject_reserved_control_options(option):
    with pytest.raises(ValueError, match="reserved"):
        sc.expand(example(control={**example()["control"], option: 1}), REV, NONCE)


def test_cli_rebuilds_plan_and_detects_tampering(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        sc,
        "subprocess",
        SimpleNamespace(check_output=lambda *a, **kw: REV, run=lambda *a, **kw: None, SubprocessError=RuntimeError),
    )
    out = tmp_path / "study"
    monkeypatch.setattr(sys, "argv", ["shared_controls", "plan", "--spec", str(EXAMPLE), "--out", str(out)])
    sc.main()
    lock = capsys.readouterr().out.strip()
    index = sc.verify(out, lock)
    summary = tmp_path / "plan.json"
    sc.study.write(summary, dict(job=index["job"], sha=REV))
    monkeypatch.setattr(
        sys, "argv", ["shared_controls", "verify", "--out", str(out), "--lock", lock, "--summary", str(summary)]
    )
    sc.main()
    assert json.loads(capsys.readouterr().out) == index
    summary.write_text(json.dumps(dict(job="other", sha=REV)))
    with pytest.raises(SystemExit) as exc:
        sc.main()
    assert exc.value.code == 2
    with pytest.raises(FileExistsError):
        sc.plan(example(), out, REV)
    for name, mutate in [
        ("spec.json", lambda spec: spec.update(protocol="other")),
        ("training.json", lambda batch: batch["points"].pop()),
        ("pairs.json", lambda index: index["pairs"][0].update(control="s22051-control")),
    ]:
        path = out / name
        original = path.read_bytes()
        changed = sc.parse(original)
        mutate(changed)
        path.write_text(json.dumps(changed))
        with pytest.raises(ValueError):
            sc.verify(out, lock)
        path.write_bytes(original)
