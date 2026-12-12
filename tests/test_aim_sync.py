"""CPU unit tests for the zero-invasion sidecar Aim sync script."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_aim_sync():
    path = REPO_ROOT / "scripts" / "research" / "aim_sync.py"
    spec = importlib.util.spec_from_file_location("nedo_aim_sync", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _RecordingWriter:
    def __init__(self, run_name: str, run_hash: str | None = None) -> None:
        self._hash = run_hash or f"hash-{run_name}"
        self.name = run_name
        self.params: dict[str, Any] = {}
        self.tags: list[str] = []
        self.events: list[tuple[str, float | int, int, dict[str, str]]] = []
        self.closed = False

    @property
    def run_hash(self) -> str:
        return self._hash

    def set_metadata(self, *, name: str, params: dict[str, Any], tags: list[str]) -> None:
        self.name = name
        self.params = params
        self.tags = list(tags)

    def track(
        self,
        value: float | int,
        *,
        name: str,
        step: int,
        context: dict[str, str] | None = None,
    ) -> None:
        self.events.append((name, value, step, dict(context or {})))

    def close(self) -> None:
        self.closed = True


@pytest.mark.cpu
def test_aim_sync_ingests_and_cursors_incrementally(tmp_path: Path) -> None:
    mod = _load_aim_sync()
    runs_root = tmp_path / "runs"
    aim_repo = tmp_path / "aim_repo"
    run_dir = runs_root / "u2_h050_k15"
    run_dir.mkdir(parents=True)

    (run_dir / "config.yaml").write_text(
        yaml.safe_dump({"width": 128, "coarse_depth": 6, "tet_loss_mode": "precond_h050"}),
        encoding="utf-8",
    )
    (run_dir / "run_manifest.json").write_text(
        json.dumps(
            {
                "run_id": "20261212_u2_h050",
                "run_name": "u2_h050_k15",
                "algorithm_id": "mg-w128-d1-cd6-film",
                "git_sha": "ee692da",
                "status": "running",
                "families": ["cloth", "tet", "coupled"],
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "train.jsonl").write_text(
        json.dumps(
            {
                "step": 200,
                "lr": 1e-4,
                "seconds": 45.2,
                "skipped": 0,
                "families": {
                    "cloth": {"loss": 0.12, "rho_K": 0.41, "monotone_rate": 0.98, "resets": 0, "clip_frac": 0.01},
                    "coupled": {"loss": 0.34, "rho_K": 0.62, "monotone_rate": 0.91, "resets": 1},
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (run_dir / "grad_conflict.jsonl").write_text(
        json.dumps(
            {
                "step": 1000,
                "grad_norms": {"cloth": 1.2, "coupled": 2.4},
                "cosine": {"all": {"cloth_vs_coupled": 0.27}},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    bench_dir = run_dir / "bench_001000"
    bench_dir.mkdir()
    (bench_dir / "bench_summary.json").write_text(
        json.dumps(
            {
                "name": "u2_h050_k15_001000",
                "ks": [15, 30],
                "by_k": {
                    "30": {
                        "reports": {
                            "u2_h050_k15_001000": {
                                "stage1_pass": True,
                                "tier0_pass": True,
                                "ipc_zero_pen_pass": True,
                                "non_freeze_pass": True,
                                "violations": [],
                                "group_gm_rel_energy_gap": {"spec_lock": 8.5e-5, "nonlin": 1.3e-3},
                            }
                        }
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    writers: list[_RecordingWriter] = []

    def _factory(name: str, prev_hash: str | None) -> _RecordingWriter:
        w = _RecordingWriter(name, prev_hash)
        writers.append(w)
        return w

    first = mod.sync_runs(runs_root, aim_repo, writer_factory=_factory)
    assert first == {"runs_scanned": 1, "runs_updated": 1, "metrics_tracked": first["metrics_tracked"]}
    assert first["metrics_tracked"] >= 20
    assert len(writers) == 1
    w0 = writers[0]
    assert w0.closed
    assert w0.params["hparams"]["tet_loss_mode"] == "precond_h050"
    assert "mg-w128-d1-cd6-film" in w0.tags
    assert ("bench/stage1_pass", 1, 1000, {"K": "30"}) in w0.events
    assert ("conflict/cosine", 0.27, 1000, {"group": "all", "pair": "cloth_vs_coupled"}) in w0.events

    # Second pass with no new lines is a complete no-op.
    second = mod.sync_runs(runs_root, aim_repo, writer_factory=_factory)
    assert second == {"runs_scanned": 1, "runs_updated": 0, "metrics_tracked": 0}
    assert len(writers) == 1

    # Append a valid line plus a simulated half-flushed trailing line.
    with (run_dir / "train.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"step": 400, "lr": 9e-5, "seconds": 90.0, "skipped": 0, "families": {}}) + "\n")
        fh.write('{"step": 600, "lr": ')

    third = mod.sync_runs(runs_root, aim_repo, writer_factory=_factory)
    assert third == {"runs_scanned": 1, "runs_updated": 1, "metrics_tracked": 3}
    assert len(writers) == 2
    assert writers[1].run_hash == w0.run_hash
    assert all(step == 400 for _, _, step, _ in writers[1].events)


@pytest.mark.cpu
def test_aim_sync_cli_dry_run(tmp_path: Path) -> None:
    mod = _load_aim_sync()
    runs_root = tmp_path / "runs"
    run_dir = runs_root / "smoke_exp"
    run_dir.mkdir(parents=True)
    (run_dir / "train.jsonl").write_text(
        json.dumps({"step": 1, "lr": 1e-4, "seconds": 1.0, "skipped": 0, "families": {}}) + "\n",
        encoding="utf-8",
    )
    rc = mod.main(["--runs-root", str(runs_root), "--aim-repo", str(tmp_path / "aim"), "--dry-run"])
    assert rc == 0
    assert not (tmp_path / "aim" / "nedo_sync_state.json").exists()
