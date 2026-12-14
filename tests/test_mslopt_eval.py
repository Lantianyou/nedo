"""Focused CPU tests for research/mslopt/unified_eval.py."""
from __future__ import annotations

import importlib.util
import json
import math
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import torch

from nedo.data.cloth.curriculum import ClothCurriculumSampler
from nedo.data.tet.curriculum import TetCurriculumSampler
from nedo.numerics.coarsening import build_graph as build_foundation_graph
from nedo.numerics.sa_amg import SAAMGStateCache
from nedo.solver.config import NPCOv2Config, StepPolicy
from nedo.solver.state import FrameTelemetry, OracleEval, PhysicsState, ProjectionResult

_EVAL_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "research" / "mslopt" / "unified_eval.py"


def _load_eval_module() -> Any:
    spec = importlib.util.spec_from_file_location("mslopt_unified_eval", _EVAL_SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_grid_adjacency(nx: int, ny: int) -> tuple[torch.Tensor, torch.Tensor]:
    xs = torch.linspace(0.0, 1.0, nx)
    ys = torch.linspace(0.0, 1.0, ny)
    pts = [[float(xs[i]), float(ys[j]), 0.0] for j in range(ny) for i in range(nx)]
    pos = torch.tensor(pts, dtype=torch.float32)
    src: list[int] = []
    dst: list[int] = []

    def _add(u: int, v: int) -> None:
        src.extend((u, v))
        dst.extend((v, u))

    for j in range(ny):
        for i in range(nx):
            u = j * nx + i
            if i + 1 < nx:
                _add(u, u + 1)
            if j + 1 < ny:
                _add(u, u + nx)
            if i + 1 < nx and j + 1 < ny:
                _add(u, u + nx + 1)
    return pos, torch.tensor([src, dst], dtype=torch.long)


class _PureSpringCPUOracle:
    """Minimal pure-PyTorch CPU PhysicsOracle for end-to-end UnifiedSolver evaluation tests."""

    def __init__(self, nx: int = 4, ny: int = 4, *, explode_after_evals: int | None = None) -> None:
        dev = torch.device("cpu")
        pos, edges = _make_grid_adjacency(nx, ny)
        self._dev = dev
        self._rest = pos.to(dev)
        self._n = int(pos.shape[0])
        self._pinned = torch.zeros(self._n, dtype=torch.bool, device=dev)
        self._pinned[0] = True
        self._pinned[nx - 1] = True
        self._inertia = torch.full((self._n,), 2.0, dtype=torch.float32, device=dev)
        self._step_policy = StepPolicy()
        self._explode_after_evals = explode_after_evals
        self._eval_counter = 0

        u_all, v_all = edges[0], edges[1]
        keep = u_all < v_all
        self._u = u_all[keep].to(dev)
        self._v = v_all[keep].to(dev)
        self._k_e = torch.linspace(15.0, 400.0, int(self._u.shape[0]), dtype=torch.float64, device=dev)
        self._rest_d = (self._rest[self._u] - self._rest[self._v]).double()

        h6_0 = self._hess6()
        v_stiff = ((h6_0[:, 0] + h6_0[:, 1] + h6_0[:, 2]) / 3.0).clamp_min(1e-6)
        self._graph = build_foundation_graph(
            edges.to(dev),
            self._n,
            multigrid=True,
            coarse_levels=2,
            coarsen_mode="stiffness_twin_amg",
            target_coarsen_ratio=4.0,
            vertex_stiffness=v_stiff,
            amg_ratio_threshold=4.0,
        )
        self._deg = (self._graph.row_ptr[1:] - self._graph.row_ptr[:-1]).to(device=dev, dtype=torch.float32)
        self._sa_cache = SAAMGStateCache()
        self._sa_cache.get_or_build(self._graph, self._rest, h6_0, self._inertia, max_coarse=8, is_cold_start=True)

    def _hess6(self) -> torch.Tensor:
        h = torch.zeros((self._n, 6), dtype=torch.float64, device=self._dev)
        h[:, 0] += self._inertia.double()
        h[:, 1] += self._inertia.double()
        h[:, 2] += self._inertia.double()
        for idx in (self._u, self._v):
            h[:, 0].scatter_add_(0, idx, self._k_e)
            h[:, 1].scatter_add_(0, idx, self._k_e)
            h[:, 2].scatter_add_(0, idx, self._k_e)
        return h.float()

    @property
    def num_nodes(self) -> int:
        return self._n

    @property
    def device(self) -> torch.device:
        return self._dev

    @property
    def pinned(self) -> torch.Tensor:
        return self._pinned

    @property
    def inertia_diag(self) -> torch.Tensor:
        return self._inertia

    @property
    def rest_positions(self) -> torch.Tensor:
        return self._rest

    @property
    def dat_enabled(self) -> bool:
        return False

    @property
    def moving_body(self) -> bool:
        return False

    @property
    def step_cap_contact(self) -> float:
        return 0.08

    @property
    def step_policy(self) -> StepPolicy:
        return self._step_policy

    @property
    def mesh_graph(self) -> Any:
        return self._graph

    @property
    def vertex_degree(self) -> torch.Tensor:
        return self._deg

    @property
    def sa_cache(self) -> SAAMGStateCache:
        return self._sa_cache

    def reset_frame_caches(self) -> None:
        self._eval_counter = 0

    def invalidate_caches(self) -> None:
        pass

    def advance_moving_bodies(self, phys: PhysicsState) -> bool:
        del phys
        return False

    def make_physics_state(self, x_curr: torch.Tensor, v_curr: torch.Tensor) -> PhysicsState:
        x_c = x_curr.detach().to(device=self._dev, dtype=torch.float64)
        v_c = v_curr.detach().to(device=self._dev, dtype=torch.float64)
        inertial = x_c + (1.0 / 60.0) * v_c
        x64 = torch.where(self._pinned[:, None], x_c, inertial)
        return PhysicsState(
            x=x64,
            x_prev=x_c,
            v_prev=v_c,
            inertial=inertial,
            x_lag=x64.clone(),
        )

    def _energy_and_grad(self, phys: PhysicsState, x_f64: torch.Tensor) -> tuple[float, torch.Tensor]:
        dx_i = x_f64 - phys.inertial
        e_inert = 0.5 * (self._inertia.double()[:, None] * dx_i.square()).sum()
        g = self._inertia.double()[:, None] * dx_i

        diff = (x_f64[self._u] - x_f64[self._v]) - self._rest_d
        e_spr = 0.5 * (self._k_e[:, None] * diff.square()).sum()
        force = self._k_e[:, None] * diff
        g.index_add_(0, self._u, force)
        g.index_add_(0, self._v, -force)

        # Gravity along -y
        e_grav = (9.81 * 0.02 * x_f64[:, 1]).sum()
        g[:, 1] += 9.81 * 0.02
        g = g.masked_fill(self._pinned[:, None], 0.0)
        return float((e_inert + e_spr + e_grav).item()), g

    def evaluate(
        self,
        phys: PhysicsState,
        x_f64: torch.Tensor,
        *,
        x_lag: torch.Tensor | None = None,
    ) -> OracleEval:
        del x_lag
        self._eval_counter += 1
        if self._explode_after_evals is not None and self._eval_counter > self._explode_after_evals:
            return OracleEval(
                energy=float("nan"),
                grad_f64=torch.full_like(x_f64, float("nan")),
                hess6_f32=self._hess6(),
                contact_pack=None,
            )
        e_val, g_f64 = self._energy_and_grad(phys, x_f64.detach().double())
        return OracleEval(energy=e_val, grad_f64=g_f64, hess6_f32=self._hess6(), contact_pack=None)

    def evaluate_lagged_energy(
        self,
        phys: PhysicsState,
        x_f64: torch.Tensor,
        *,
        x_lag: torch.Tensor | None = None,
    ) -> float:
        del x_lag
        e_val, _ = self._energy_and_grad(phys, x_f64.detach().double())
        return e_val

    def project_feasible(
        self,
        phys: PhysicsState,
        x_base_f64: torch.Tensor,
        x_prop_f64: torch.Tensor,
        *,
        advance_body: bool = False,
    ) -> ProjectionResult:
        del advance_body
        xp = torch.where(self._pinned[:, None], x_base_f64.detach().double(), x_prop_f64.detach().double())
        zeros = torch.zeros_like(xp)
        return ProjectionResult(
            x_dat_f64=xp,
            body_positions=phys.body_pos,
            needs_refresh=False,
            clipped_mask=torch.zeros(self._n, dtype=torch.bool, device=self._dev),
            avg_normals_f64=zeros,
            win_normals_f64=zeros,
            clip_normals_f64=zeros,
        )

    def snapshot_context(self, phys: PhysicsState) -> dict[str, Any]:
        del phys
        return {}

    def restore_context(self, phys: PhysicsState, snap: dict[str, Any]) -> None:
        del phys, snap

    def sync_feasible_state(
        self,
        phys: PhysicsState,
        x_final_f64: torch.Tensor,
        body_final: torch.Tensor | None,
    ) -> None:
        del phys, x_final_f64, body_final


def test_parser_and_arg_validation() -> None:
    mod = _load_eval_module()
    parser = mod.build_parser()
    args = parser.parse_args(
        [
            "--variant",
            "ms",
            "--inputs",
            "/tmp/inputs",
            "--out",
            "/tmp/out",
            "--device",
            "cpu",
            "--count",
            "6",
            "--seed",
            "13731",
            "--frames",
            "1",
            "--ks",
            "5,8,15,20,30",
            "--checkpoint",
            "/tmp/ms.pt",
            "--width",
            "96",
            "--levels",
            "3",
            "--fusion",
            "gated",
            "--no-ls",
        ]
    )
    assert args.variant == "ms"
    assert args.count == 6
    assert args.seed == 13731
    assert args.frames == 1
    assert mod.parse_ks(args.ks) == (5, 8, 15, 20, 30)
    assert args.width == 96
    assert args.levels == 3
    assert args.fusion == "gated"
    assert args.no_ls is True
    assert mod.parse_families("cloth,tet") == ("proc_cloth", "tet")

    with pytest.raises(ValueError):
        mod.parse_ks("0,5")
    with pytest.raises(ValueError):
        mod.parse_families("unknown_family")


def test_configure_step_policy_no_ls_via_replace() -> None:
    mod = _load_eval_module()
    oracle = _PureSpringCPUOracle()
    orig = oracle.step_policy
    assert orig.use_line_search is True
    assert orig.enable_tier1 is True
    assert orig.disable_global_cap is False

    unchanged = mod.configure_oracle_step_policy(oracle, no_ls=False)
    assert unchanged == orig

    updated = mod.configure_oracle_step_policy(oracle, no_ls=True)
    assert oracle.step_policy == updated
    assert updated.use_line_search is False
    assert updated.enable_tier1 is False
    assert updated.disable_global_cap is True
    assert updated.step_scale == orig.step_scale
    assert updated.energy_tol_rel == orig.energy_tol_rel


def test_numeric_and_npco_cpu_end_to_end_and_no_ls_ablation(tmp_path: Path) -> None:
    mod = _load_eval_module()
    dev = torch.device("cpu")

    def _make_cases(*, no_ls: bool) -> list[Any]:
        out = []
        for idx, fam in enumerate(("proc_cloth", "tet")):
            oracle = _PureSpringCPUOracle(nx=4, ny=4)
            mod.configure_oracle_step_policy(oracle, no_ls=no_ls)
            torch.manual_seed(100 + idx)
            x0 = oracle.rest_positions.clone()
            x0[~oracle.pinned] += 0.05 * torch.randn_like(x0[~oracle.pinned])
            v0 = torch.zeros_like(x0)
            out.append(
                mod.EvalCase(
                    family=fam,
                    sample_idx=0,
                    name=f"synth_{fam}_0",
                    oracle=oracle,
                    dt=1.0 / 60.0,
                    initial_positions=x0,
                    initial_velocity=v0,
                    metadata={"synthetic": True},
                )
            )
        return out

    # 1. Numeric baseline (protected)
    num_spec = mod.build_solver(variant="numeric", device=dev)
    assert num_spec.num_params == 0
    assert num_spec.solver.cfg.subspace_mode == "num_2d"
    rows_num = mod.evaluate_cases(
        solver=num_spec.solver,
        variant="numeric",
        cases=_make_cases(no_ls=False),
        ks=(2, 6),
        frames=2,
        device=dev,
        no_ls=False,
    )
    assert len(rows_num) == 8  # 2 families * 2 ks * 2 frames
    assert all(not r["failed"] for r in rows_num)
    assert all(r["numerical_solver_used"] for r in rows_num)
    assert all(r["telemetry"]["amg_builds"] >= 1 for r in rows_num)
    assert all(r["telemetry"]["vcycles"] >= 1 for r in rows_num)
    assert all(r["energy_decreased"] for r in rows_num)

    # Frame 0 initial states must be strictly paired across K=2 and K=6
    f0_k2 = [r for r in rows_num if r["family"] == "proc_cloth" and r["frame_idx"] == 0 and r["k"] == 2][0]
    f0_k6 = [r for r in rows_num if r["family"] == "proc_cloth" and r["frame_idx"] == 0 and r["k"] == 6][0]
    assert f0_k2["e_init"] == pytest.approx(f0_k6["e_init"], rel=1e-12)
    assert f0_k2["g_init_norm"] == pytest.approx(f0_k6["g_init_norm"], rel=1e-12)
    assert f0_k6["rel_grad"] <= f0_k2["rel_grad"] + 1e-12

    # 2. Numeric --no-ls ablation disables line search & Tier-1 escalations
    rows_nols = mod.evaluate_cases(
        solver=num_spec.solver,
        variant="numeric",
        cases=_make_cases(no_ls=True),
        ks=(3,),
        frames=1,
        device=dev,
        no_ls=True,
    )
    assert len(rows_nols) == 2
    assert all(r["telemetry"]["tier1_escalations"] == 0 for r in rows_nols)
    assert all(r["telemetry"]["energy_evals"] == 0 for r in rows_nols)

    # 3. Real NPCO v2 checkpoint on CPU
    npco_spec = mod.build_solver(variant="npco", device=dev)
    assert npco_spec.num_params > 0
    assert npco_spec.checkpoint_sha256 is not None and len(npco_spec.checkpoint_sha256) == 64
    rows_npco = mod.evaluate_cases(
        solver=npco_spec.solver,
        variant="npco",
        cases=_make_cases(no_ls=False),
        ks=(2, 6),
        frames=2,
        device=dev,
        no_ls=False,
    )
    assert len(rows_npco) == 8
    assert all(not r["failed"] for r in rows_npco)

    # 4. Summary + paired comparison + strict RFC-8259 JSON serialization
    summary = mod.summarize_rows(rows_npco)
    comp = mod.compare_runs(rows_npco, rows_num)
    assert comp["n_matched"] == 8
    assert comp["unmatched_candidate"] == 0
    assert comp["unmatched_baseline"] == 0
    assert comp["overall"]["n_both_ok"] == 8

    jsonl_path, summary_path = mod.write_outputs(
        out_dir=tmp_path,
        run_tag="npco",
        rows=rows_npco,
        summary={"summary": summary, "paired_comparison": comp},
    )
    loaded_rows = mod.load_jsonl(jsonl_path)
    assert len(loaded_rows) == 8
    parsed_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert parsed_summary["summary"]["overall"]["n_total"] == 8


def test_failed_samples_are_preserved_and_penalized(tmp_path: Path) -> None:
    mod = _load_eval_module()
    dev = torch.device("cpu")
    num_spec = mod.build_solver(variant="numeric", device=dev)

    ok_oracle = _PureSpringCPUOracle(nx=4, ny=4)
    bad_oracle = _PureSpringCPUOracle(nx=4, ny=4, explode_after_evals=1)
    cases = []
    for idx, oracle in enumerate((ok_oracle, bad_oracle)):
        x0 = oracle.rest_positions.clone()
        x0[~oracle.pinned] += 0.04
        cases.append(
            mod.EvalCase(
                family="proc_cloth",
                sample_idx=idx,
                name=f"case_{idx}",
                oracle=oracle,
                dt=1.0 / 60.0,
                initial_positions=x0,
                initial_velocity=torch.zeros_like(x0),
            )
        )

    rows = mod.evaluate_cases(
        solver=num_spec.solver,
        variant="numeric",
        cases=cases,
        ks=(3,),
        frames=2,
        device=dev,
        no_ls=False,
    )
    # 2 samples * 1 K * 2 frames = 4 rows preserved (never dropped!)
    assert len(rows) == 4
    failed_rows = [r for r in rows if r["failed"]]
    assert len(failed_rows) == 2
    assert any(r["failure_reason"] == "prev_frame_failed" for r in failed_rows)

    stats = mod.summarize_rows(rows)
    ov = stats["overall"]
    assert ov["n_total"] == 4
    assert ov["n_ok"] == 2
    assert ov["n_failed"] == 2
    assert ov["fail_rate"] == pytest.approx(0.5)
    # With 50% failures, penalized median must be +inf (serialized as None + flag)
    assert ov["rel_grad_penalized_median"] is None
    assert ov["rel_grad_penalized_median_is_inf"] is True
    assert ov["pass_rates"]["1e-1"] <= 0.5

    # Strict JSON write must succeed with allow_nan=False
    jsonl_path, summary_path = mod.write_outputs(
        out_dir=tmp_path,
        run_tag="fail_test",
        rows=rows,
        summary=stats,
    )
    assert jsonl_path.exists() and summary_path.exists()
    assert math.isfinite(json.loads(summary_path.read_text(encoding="utf-8"))["overall"]["fail_rate"])


def test_direct_variant_loader_contract_with_mock_multiscale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_eval_module()
    calls: dict[str, Any] = {}

    class _FakeMultiScaleOptimizer(torch.nn.Module):
        def __init__(
            self,
            width: int = 96,
            levels: int = 1,
            fusion: str = "always",
            depth: int = 1,
            initial_scale: float = 1e-4,
        ) -> None:
            super().__init__()
            self.width = width
            self.levels = levels
            self.fusion = fusion
            self.depth = depth
            self.initial_scale = initial_scale
            self.lin = torch.nn.Linear(3, 3)
            calls["init"] = {
                "width": width,
                "levels": levels,
                "fusion": fusion,
                "depth": depth,
                "initial_scale": initial_scale,
            }

        def load_backbone(self, weights: dict[str, torch.Tensor]) -> None:
            calls["load_backbone_keys"] = sorted(weights.keys())

    class _FakeUnifiedSolver:
        def __init__(self, model: Any, cfg: NPCOv2Config, *, direct_model: Any = None) -> None:
            self.model = model
            self.cfg = cfg
            self.direct_model = direct_model
            calls["solver_init"] = {"model": model, "direct_model": direct_model}

    fake_ms_mod = types.ModuleType("nedo.network.multiscale")
    fake_ms_mod.MultiScaleOptimizer = _FakeMultiScaleOptimizer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "nedo.network.multiscale", fake_ms_mod)
    monkeypatch.setattr(mod, "UnifiedSolver", _FakeUnifiedSolver)

    ref_dir = tmp_path / "reference"
    ref_dir.mkdir(parents=True)
    for fname in ("2026-12-05.pt", "2026-12-08.pt"):
        torch.save(
            {
                "config": {"network": {"width": 96, "depth": 1, "initial_scale": 1e-4}},
                "network": {"w": torch.zeros(3, 3)},
            },
            ref_dir / fname,
        )

    for variant in ("1205", "1208"):
        calls.clear()
        spec = mod.build_solver(variant=variant, device=torch.device("cpu"), inputs_dir=tmp_path)
        assert calls["init"] == {
            "width": 96,
            "levels": 1,
            "fusion": "always",
            "depth": 1,
            "initial_scale": 1e-4,
        }
        assert calls["load_backbone_keys"] == ["w"]
        assert calls["solver_init"]["model"] is None
        assert isinstance(calls["solver_init"]["direct_model"], _FakeMultiScaleOptimizer)
        assert spec.num_params == 12

    # Multi-scale checkpoint via state_dict
    ms_ckpt = tmp_path / "ms_gated.pt"
    tmp_model = _FakeMultiScaleOptimizer(width=96, levels=3, fusion="gated")
    torch.save({"state_dict": tmp_model.state_dict()}, ms_ckpt)

    calls.clear()
    spec_ms = mod.build_solver(
        variant="ms",
        device=torch.device("cpu"),
        checkpoint=ms_ckpt,
        width=96,
        levels=3,
        fusion="gated",
    )
    assert calls["init"] == {
        "width": 96,
        "levels": 3,
        "fusion": "gated",
        "depth": 1,
        "initial_scale": 1e-4,
    }
    assert calls["solver_init"]["model"] is None
    assert isinstance(calls["solver_init"]["direct_model"], _FakeMultiScaleOptimizer)
    assert spec_ms.model_config["loader"] == "state_dict"


def test_procedural_samplers_are_deterministic_on_cpu() -> None:
    """Confirm cloth and tet samplers generate bit-identical initial states on CPU for paired seeds."""
    c1 = ClothCurriculumSampler(seed=13731 + 101, device="cpu").sample(0)
    c2 = ClothCurriculumSampler(seed=13731 + 101, device="cpu").sample(0)
    assert torch.equal(c1.x0, c2.x0)
    assert torch.equal(c1.v0, c2.v0)
    assert torch.equal(c1.pins, c2.pins)

    t1 = TetCurriculumSampler(seed=13731 + 202, device="cpu").sample(0)
    t2 = TetCurriculumSampler(seed=13731 + 202, device="cpu").sample(0)
    assert torch.equal(t1.initial_positions, t2.initial_positions)
    assert torch.equal(t1.initial_velocity, t2.initial_velocity)
    assert torch.equal(t1.tet_mu, t2.tet_mu)


def test_direct_frame_telemetry_passthrough_is_json_safe() -> None:
    mod = _load_eval_module()
    tel = FrameTelemetry(
        iters_run=5,
        wall_ms=12.5,
        gnn_ms=3.0,
        tier0_accepts=5,
        tier0_first_try_accepts=5,
        amg_builds=0,
        vcycles=0,
        pcg_iters=0,
    )
    d = mod._extract_telemetry_dict(tel)
    assert d["amg_builds"] == 0
    assert d["vcycles"] == 0
    assert json.dumps(d, allow_nan=False)


def test_real_multiscale_direct_variants_cpu_end_to_end(tmp_path: Path) -> None:
    """Exercise real MultiScaleOptimizer + UnifiedSolver(direct_model=...) for 1205 and ms on CPU."""
    from nedo.network.multiscale import MultiScaleOptimizer

    mod = _load_eval_module()
    dev = torch.device("cpu")

    # Save a valid 1205-format backbone checkpoint and a 3-level gated ms checkpoint
    ref_dir = tmp_path / "reference"
    ref_dir.mkdir(parents=True)
    base_model = MultiScaleOptimizer(width=32, levels=1, fusion="always")
    torch.save(
        {
            "config": {"network": {"width": 32, "depth": 1, "initial_scale": 1e-4}},
            "network": base_model.state_dict(),
        },
        ref_dir / "2026-12-05.pt",
    )

    ms_model = MultiScaleOptimizer(width=32, levels=3, fusion="gated")
    ms_ckpt = tmp_path / "ms_l3_gated.pt"
    torch.save({"state_dict": ms_model.state_dict()}, ms_ckpt)

    def _make_case(no_ls: bool) -> list[Any]:
        oracle = _PureSpringCPUOracle(nx=4, ny=4)
        mod.configure_oracle_step_policy(oracle, no_ls=no_ls)
        x0 = oracle.rest_positions.clone()
        x0[~oracle.pinned] += 0.03
        return [
            mod.EvalCase(
                family="proc_cloth",
                sample_idx=0,
                name="synth_direct_0",
                oracle=oracle,
                dt=1.0 / 60.0,
                initial_positions=x0,
                initial_velocity=torch.zeros_like(x0),
            )
        ]

    spec_1205 = mod.build_solver(variant="1205", device=dev, inputs_dir=tmp_path)
    spec_ms = mod.build_solver(
        variant="ms",
        device=dev,
        checkpoint=ms_ckpt,
        width=32,
        levels=3,
        fusion="gated",
    )

    for spec, no_ls in ((spec_1205, False), (spec_1205, True), (spec_ms, False), (spec_ms, True)):
        rows = mod.evaluate_cases(
            solver=spec.solver,
            variant=spec.variant,
            cases=_make_case(no_ls=no_ls),
            ks=(3,),
            frames=1,
            device=dev,
            no_ls=no_ls,
        )
        assert len(rows) == 1
        row = rows[0]
        assert not row["failed"]
        assert row["numerical_solver_used"] is False
        assert row["telemetry"]["amg_builds"] == 0
        assert row["telemetry"]["vcycles"] == 0
        assert row["telemetry"]["pcg_iters"] == 0
        assert row["telemetry"]["tier1_escalations"] == 0
        if no_ls:
            assert row["telemetry"]["energy_evals"] == 0

