"""CPU unit tests for the Optuna 4-lane HPO runner and YAML sweep specs."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import yaml

from nedo.train.multiphysics.config import load_generalist_yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_optuna_sweep():
    path = REPO_ROOT / "scripts" / "research" / "optuna_sweep.py"
    spec = importlib.util.spec_from_file_location("nedo_optuna_sweep", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.cpu
def test_example_sweep_spec_dry_run_status_and_export(tmp_path: Path) -> None:
    mod = _load_optuna_sweep()
    example_spec = REPO_ROOT / "research" / "sweeps" / "example_u2_coupled_disp.yaml"
    journal = tmp_path / "sweep.journal"
    exported = tmp_path / "best_preset.yaml"

    rc_run = mod.main(
        [
            "run",
            "--spec",
            str(example_spec),
            "--storage",
            str(journal),
            "--n-trials",
            "6",
            "--dry-run",
        ]
    )
    assert rc_run == 0
    assert journal.is_file()

    rc_status = mod.main(["status", "--study", "u2_coupled_disp_tuning", "--storage", str(journal)])
    assert rc_status == 0

    rc_export = mod.main(
        [
            "export-best",
            "--study",
            "u2_coupled_disp_tuning",
            "--storage",
            str(journal),
            "--out",
            str(exported),
        ]
    )
    assert rc_export == 0
    best_cfg = load_generalist_yaml(exported)
    assert best_cfg.out == ""
    assert best_cfg.dat_ipc is True
    assert best_cfg.clean_cloth_init is True
    assert 0.10 <= best_cfg.sa_amg_nn_residual <= 0.60
    assert best_cfg.tet_loss_mode in ("precond_h025", "precond_h050")
    weights = best_cfg.parsed_weight_spec()
    assert 1.0 <= weights["coupled"] <= 3.0
    assert 1.0 <= weights["tet"] <= 2.0


@pytest.mark.cpu
def test_multi_objective_pareto_and_bench_objective_extraction(tmp_path: Path) -> None:
    mod = _load_optuna_sweep()
    spec_path = tmp_path / "multi.yaml"
    spec_path.write_text(
        yaml.safe_dump(
            {
                "study_name": "pareto_smoke",
                "objective_mode": "multi",
                "checkpoints": [500, 1000],
                # sa_amg_nn_residual is only live when the Krylov/SA-AMG solver wrapper is on.
                "base_config": {"arch": "frontier_v3"},
                "search_space": {
                    "sa_amg_nn_residual": {"type": "float", "low": 0.1, "high": 0.5},
                    "lr_max": {"type": "float", "low": 5e-5, "high": 2e-4, "log": True},
                },
            }
        ),
        encoding="utf-8",
    )
    journal = tmp_path / "pareto.journal"
    assert mod.main(["run", "--spec", str(spec_path), "--storage", str(journal), "--n-trials", "4", "--dry-run"]) == 0
    assert mod.main(["status", "--study", "pareto_smoke", "--storage", str(journal)]) == 0

    exported = tmp_path / "pareto_best.yaml"
    assert (
        mod.main(["export-best", "--study", "pareto_smoke", "--storage", str(journal), "--out", str(exported)]) == 0
    )
    assert load_generalist_yaml(exported).sa_amg_nn_residual >= 0.1

    # Stage-1 passing run strictly dominates any failing run under stage1_penalty_gm.
    passing_payload = {
        "name": "pass_run",
        "ks": [15, 30],
        "by_k": {
            "30": {
                "reports": {
                    "pass_run": {
                        "stage1_pass": True,
                        "violations": [],
                        "group_gm_rel_energy_gap": {"spec_lock": 1e-4, "nonlin": 1e-3, "contact": 1e-5, "time": 1e-3},
                    }
                }
            }
        },
    }
    failing_payload = {
        "name": "fail_run",
        "ks": [15, 30],
        "by_k": {
            "30": {
                "reports": {
                    "fail_run": {
                        "stage1_pass": False,
                        "violations": ["cnt_bilateral_pinch"],
                        "group_gm_rel_energy_gap": {"spec_lock": 5e-5, "nonlin": 5e-4, "contact": 5e-6, "time": 5e-4},
                    }
                }
            }
        },
    }
    s_pass = mod.extract_bench_objective(passing_payload, metric="stage1_penalty_gm", objective_mode="single")
    s_fail = mod.extract_bench_objective(failing_payload, metric="stage1_penalty_gm", objective_mode="single")
    assert s_pass < 0.01
    assert s_fail > 10.0
    assert mod.extract_bench_objective(passing_payload, objective_mode="multi")[0] == 0.0
    assert mod.extract_bench_objective(failing_payload, objective_mode="multi")[0] == 1.0
