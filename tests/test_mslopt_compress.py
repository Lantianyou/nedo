"""CPU unit tests and synthetic smoke checks for :mod:`research.mslopt.compress`."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any

import pytest
import torch

from nedo.network.multiscale import MultiScaleOptimizer


@pytest.fixture
def compress_mod(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research" / "mslopt"))
    return importlib.import_module("compress")


def _make_synthetic_teacher(width: int = 64, seed: int = 7) -> MultiScaleOptimizer:
    gen = torch.Generator().manual_seed(seed)
    teacher = MultiScaleOptimizer(width=width, levels=1, fusion="always", depth=1, initial_scale=1e-4)
    with torch.no_grad():
        for name, param in teacher.named_parameters():
            if name.endswith(".weight") and param.ndim == 2:
                param.copy_(torch.randn(param.shape, generator=gen) * (0.4 / (param.shape[1] ** 0.5)))
            elif name.endswith(".weight") and param.ndim == 1:
                param.copy_(1.0 + 0.05 * torch.randn(param.shape, generator=gen))
            else:
                param.copy_(0.05 * torch.randn(param.shape, generator=gen))
    return teacher.eval()


def test_student_param_budget_and_forward_contract(compress_mod: Any) -> None:
    s32 = compress_mod.build_student(32)
    s40 = compress_mod.build_student(40)
    assert compress_mod.count_parameters(s32) == 13_286
    assert compress_mod.count_parameters(s40) == 20_446
    assert compress_mod.count_parameters(s32) <= compress_mod.MAX_STUDENT_PARAMS
    assert compress_mod.count_parameters(s40) <= compress_mod.MAX_STUDENT_PARAMS

    with pytest.raises(ValueError, match="exceeding max_params"):
        compress_mod.build_student(64)

    graph = compress_mod.make_grid2d_graph(4, 4)
    n_verts = 16
    gen = torch.Generator().manual_seed(11)
    grad = torch.randn((3, n_verts, 3), generator=gen)
    last_grad = torch.randn((3, n_verts, 3), generator=gen)
    last_step = torch.randn((3, n_verts, 3), generator=gen) * 1e-3
    log_scale = torch.empty((3, 1, 3)).uniform_(-9.0, -3.0, generator=gen)
    pinned = torch.zeros((3, n_verts), dtype=torch.bool)
    pinned[:, :4] = True

    s40.eval()
    with torch.no_grad():
        dx_b, ls_b = s40(grad, last_grad, last_step, log_scale, pinned, graph, iteration=5)
        dx_0, ls_0 = s40(grad[0], last_grad[0], last_step[0], log_scale[0], pinned[0], graph, iteration=5)
        pred_b = compress_mod.extract_normalized_prediction(
            s40, grad, last_grad, last_step, log_scale, pinned, graph, iteration=5
        )

    assert dx_b.shape == (3, n_verts, 3)
    assert ls_b.shape == (3, 1, 3)
    assert dx_0.shape == (n_verts, 3)
    assert ls_0.shape == (1, 3)
    assert torch.all(dx_b[pinned] == 0.0)
    assert torch.all(dx_0[pinned[0]] == 0.0)
    assert torch.allclose(dx_b[0], dx_0, atol=1e-6, rtol=1e-6)
    assert torch.allclose(ls_b[0], ls_0, atol=1e-6, rtol=1e-6)
    assert torch.allclose(pred_b.dx, dx_b, atol=1e-6, rtol=1e-6)
    assert torch.allclose(pred_b.next_log_scale, ls_b, atol=1e-6, rtol=1e-6)


def test_data_free_surgery_identity_and_compression(compress_mod: Any) -> None:
    teacher = _make_synthetic_teacher(width=48, seed=19)
    graph = compress_mod.make_grid2d_graph(5, 5)
    gen = torch.Generator().manual_seed(23)
    grad = torch.randn((2, 25, 3), generator=gen)
    last_grad = torch.randn((2, 25, 3), generator=gen)
    last_step = torch.randn((2, 25, 3), generator=gen) * 1e-3
    log_scale = torch.full((2, 1, 3), -6.0)
    pinned = torch.zeros((2, 25), dtype=torch.bool)
    pinned[:, 0] = True

    # Same-width surgery is an exact identity copy.
    same = compress_mod.surgery_initialize_student(teacher, width=48, method="svd", max_params=32_000).eval()
    with torch.no_grad():
        dx_t, ls_t = teacher(grad, last_grad, last_step, log_scale, pinned, graph, iteration=2)
        dx_s, ls_s = same(grad, last_grad, last_step, log_scale, pinned, graph, iteration=2)
    assert torch.allclose(dx_s, dx_t, atol=1e-6, rtol=1e-6)
    assert torch.allclose(ls_s, ls_t, atol=1e-6, rtol=1e-6)

    # Both SVD and structured pruning are deterministic and satisfy the 32k budget.
    for method in ("svd", "prune"):
        a = compress_mod.surgery_initialize_student(teacher, width=32, method=method)
        b = compress_mod.surgery_initialize_student(teacher, width=32, method=method)
        assert compress_mod.count_parameters(a) == 13_286
        for k in a.state_dict():
            assert torch.equal(a.state_dict()[k], b.state_dict()[k])
            assert torch.isfinite(a.state_dict()[k]).all()
        with torch.no_grad():
            dx, ls = a.eval()(grad, last_grad, last_step, log_scale, pinned, graph, iteration=0)
        assert torch.isfinite(dx).all() and torch.isfinite(ls).all()
        assert torch.all(dx[pinned] == 0.0)


def test_feature_normalized_targets_and_scale_invariance(compress_mod: Any) -> None:
    teacher = _make_synthetic_teacher(width=64, seed=31)
    student = compress_mod.surgery_initialize_student(teacher, width=32, method="svd")
    graph = compress_mod.make_grid2d_graph(4, 4)
    gen = torch.Generator().manual_seed(37)
    grad = torch.randn((16, 3), generator=gen)
    last_grad = torch.randn((16, 3), generator=gen)
    last_step = torch.randn((16, 3), generator=gen) * 1e-4
    log_scale = torch.tensor([[-8.0, -6.0, -4.0]])
    pinned = torch.zeros(16, dtype=torch.bool)
    pinned[:3] = True

    with torch.no_grad():
        pred_t = compress_mod.extract_normalized_prediction(
            teacher, grad, last_grad, last_step, log_scale, pinned, graph, iteration=3
        )
        dx_t, ls_t = teacher(grad, last_grad, last_step, log_scale, pinned, graph, iteration=3)

    s_live = compress_mod.OptimizerStateSample(grad, last_grad, last_step, log_scale, pinned, graph, iteration=3)
    s_norm = compress_mod.OptimizerStateSample(
        grad,
        last_grad,
        last_step,
        log_scale,
        pinned,
        graph,
        iteration=3,
        teacher_direction=pred_t.direction[0],
        teacher_scale_delta=pred_t.scale_delta[0],
    )
    s_raw = compress_mod.OptimizerStateSample(
        grad,
        last_grad,
        last_step,
        log_scale,
        pinned,
        graph,
        iteration=3,
        teacher_dx=dx_t,
        teacher_next_log_scale=ls_t,
    )

    dev = torch.device("cpu")
    d_live, c_live = compress_mod.resolve_teacher_targets(s_live, teacher, device=dev)
    d_norm, c_norm = compress_mod.resolve_teacher_targets(s_norm, None, device=dev)
    d_raw, c_raw = compress_mod.resolve_teacher_targets(s_raw, None, device=dev)
    assert torch.allclose(d_live, d_norm, atol=1e-6)
    assert torch.allclose(c_live, c_norm, atol=1e-6)
    assert torch.allclose(d_live, d_raw, atol=1e-5)
    assert torch.allclose(c_live, c_raw, atol=1e-5)

    # Rescaling grad & last_grad by 1e4 preserves exact feature-normalized loss.
    p1 = compress_mod.extract_normalized_prediction(student, grad, last_grad, last_step, log_scale, pinned, graph)
    p2 = compress_mod.extract_normalized_prediction(
        student, grad * 1e4, last_grad * 1e4, last_step, log_scale, pinned, graph
    )
    loss1, _ = compress_mod.compute_distillation_loss(p1, d_live, c_live)
    loss2, _ = compress_mod.compute_distillation_loss(p2, d_live, c_live)
    assert torch.allclose(loss1, loss2, atol=1e-5, rtol=1e-5)

    # All-pinned edge case must remain finite.
    all_pin = torch.ones(16, dtype=torch.bool)
    p_pin = compress_mod.extract_normalized_prediction(student, grad, last_grad, last_step, log_scale, all_pin, graph)
    loss_pin, m_pin = compress_mod.compute_distillation_loss(p_pin, torch.zeros_like(d_live), c_live)
    assert torch.isfinite(loss_pin)
    assert m_pin["dir_mse"] == 0.0


def test_distill_on_parent_provided_native_states(compress_mod: Any) -> None:
    teacher = _make_synthetic_teacher(width=64, seed=41)
    graph_2d = compress_mod.make_grid2d_graph(5, 5)
    graph_3d = compress_mod.make_grid3d_graph(3, 3, 3)
    gen = torch.Generator().manual_seed(43)

    native_states: list[dict[str, Any]] = []
    for idx, graph in enumerate((graph_2d, graph_3d, graph_2d, graph_3d)):
        n_verts = int(graph.row_ptr.numel()) - 1
        unbatched = idx % 2 == 0
        shape = (n_verts, 3) if unbatched else (2, n_verts, 3)
        ls_shape = (1, 3) if unbatched else (2, 1, 3)
        pin_shape = (n_verts,) if unbatched else (2, n_verts)
        grad = torch.randn(shape, generator=gen) * (10.0 ** (idx - 1))
        last_grad = 0.7 * grad + 0.3 * torch.randn(shape, generator=gen) * (10.0 ** (idx - 1))
        log_scale = torch.empty(ls_shape).uniform_(-10.0, -2.0, generator=gen)
        last_step = -log_scale.exp() * 0.4 * torch.randn(shape, generator=gen)
        pinned = torch.zeros(pin_shape, dtype=torch.bool)
        if unbatched:
            pinned[:3] = True
        else:
            pinned[:, :3] = True
        entry: dict[str, Any] = {
            "grad": grad,
            "last_grad": last_grad,
            "last_step": last_step,
            "log_scale": log_scale,
            "pinned": pinned,
            "graph": graph,
            "iteration": idx,
        }
        if idx == 0:
            # Verify parent can also attach precomputed teacher outputs directly.
            with torch.no_grad():
                dx_t, ls_t = teacher(grad, last_grad, last_step, log_scale, pinned, graph, iteration=idx)
            entry["teacher_dx"] = dx_t
            entry["teacher_next_log_scale"] = ls_t
        native_states.append(entry)

    cfg0 = compress_mod.DistillConfig(student_width=32, init_method="svd", steps=0, seed=5)
    before = compress_mod.distill_student(teacher, config=cfg0, states=native_states, val_states=native_states)

    cfg = compress_mod.DistillConfig(
        student_width=32,
        init_method="svd",
        steps=80,
        lr=4e-3,
        seed=5,
        synthetic_fraction=0.2,
    )
    after = compress_mod.distill_student(teacher, config=cfg, states=native_states, val_states=native_states)

    assert after.metrics["param_count"] == 13_286
    assert after.metrics["max_pin_abs"] == 0.0
    assert after.metrics["dir_mse"] < before.metrics["dir_mse"]
    assert after.metrics["dir_cos"] > 0.90
    assert after.metrics["scale_mae"] < 0.10


def test_checkpoint_roundtrip_and_cli_smoke(compress_mod: Any, tmp_path: Path) -> None:
    teacher = _make_synthetic_teacher(width=64, seed=53)
    teacher_path = tmp_path / "teacher_ref.pt"
    torch.save(
        {
            "network": {k: v.detach().cpu() for k, v in teacher.state_dict().items()},
            "config": {"network": {"width": 64, "depth": 1, "initial_scale": 1e-4}},
        },
        teacher_path,
    )

    out_ckpt = tmp_path / "student_w40.pt"
    out_json = tmp_path / "metrics.json"
    rc = compress_mod.main(
        [
            "--teacher",
            str(teacher_path),
            "--width",
            "40",
            "--steps",
            "20",
            "--batch-size",
            "4",
            "--seed",
            "13",
            "--out",
            str(out_ckpt),
            "--metrics-out",
            str(out_json),
        ]
    )
    assert rc == 0
    assert out_ckpt.exists()
    assert out_json.exists()

    report = json.loads(out_json.read_text())
    assert report["width"] == 40
    assert report["levels"] == 1
    assert report["metrics"]["param_count"] == 20_446

    loaded, meta = compress_mod.load_student_checkpoint(out_ckpt)
    assert meta["model_config"]["width"] == 40
    assert meta["model_config"]["levels"] == 1
    assert meta["model_config"]["fusion"] == "always"

    # Confirm exact compatibility with unified_eval.py --variant ms checkpoint schema.
    raw_ckpt = torch.load(out_ckpt, map_location="cpu", weights_only=True)
    mcfg = raw_ckpt["model_config"]
    rebuilt = MultiScaleOptimizer(
        width=int(mcfg["width"]),
        levels=int(mcfg["levels"]),
        fusion=str(mcfg["fusion"]),
        depth=int(mcfg["depth"]),
        initial_scale=float(mcfg["initial_scale"]),
    )
    rebuilt.load_state_dict(raw_ckpt["state_dict"], strict=True)
    for key, val in loaded.state_dict().items():
        assert torch.equal(val, rebuilt.state_dict()[key])


def test_real_1208_teacher_cpu_smoke(compress_mod: Any, tmp_path: Path) -> None:
    teacher_path = compress_mod.DEFAULT_TEACHER_PATH
    if not teacher_path.exists():
        pytest.skip(f"Reference 1208 checkpoint not present at {teacher_path}")

    teacher = compress_mod.load_teacher(teacher_path, device="cpu")
    assert compress_mod.count_parameters(teacher) == 113_574

    out_ckpt = tmp_path / "student_1208_w40.pt"
    result = compress_mod.run_cpu_smoke_check(
        teacher_path,
        width=40,
        steps=100,
        batch_size=8,
        seed=42,
        out_path=out_ckpt,
    )
    assert out_ckpt.exists()
    assert result.metrics["param_count"] == 20_446
    assert result.metrics["param_count"] <= compress_mod.MAX_STUDENT_PARAMS
    assert result.metrics["compression_ratio"] > 5.5
    assert result.metrics["dir_cos"] > 0.85
    assert result.metrics["scale_mae"] < 0.10
    assert result.metrics["max_pin_abs"] == 0.0
