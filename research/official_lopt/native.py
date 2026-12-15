"""Run the pinned official infer.run_rollout, retaining original recorder and check boundaries."""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parents[2]))
from research.official_lopt.eval_official import OFFICIAL_CKPT, _ensure_official_import, checkpoint
from research.official_lopt.protocol import (
    PINS,
    SCENES,
    native_checks,
    native_maxima,
    passes_edges,
    plan_for,
    sha,
    validate_source,
)


def run_native(name, weights, kind, step, out, compile_model=False):
    _ensure_official_import()
    import infer
    from research.official_lopt.models import build_model

    from nedo.nn.fused import FusedOptimizer

    validate_source()
    plan = plan_for(name)
    state, meta = checkpoint(weights, kind, step)
    official = meta["arch"] == "official"
    if weights.resolve() == OFFICIAL_CKPT.resolve() and meta["checkpoint_sha256"] != PINS["release_sha256"]:
        raise ValueError("release mismatch")
    if not official and meta["model_config"]["width"] == 96 and meta["model_config"]["depth"] == 1:
        raise ValueError("ambiguous dispatch to official FP16 kernel")
    if compile_model and official:
        raise ValueError("official deployment uses its own inference backend")

    def make_model(**cfg):
        net = build_model(meta["arch"], **cfg)
        if compile_model:
            net.compile_for_inference()
        return net

    # Observe only at checks already requested by infer.py. Never prepare or step a probe here.
    original = infer.compute_metrics
    observed = {}

    @torch.no_grad()
    def measure(state_now, model, solver, joint_body, *args):
        row = original(state_now, model, solver, joint_body, *args)
        if not observed:
            cfg = solver.config
            observed.update(iterations=cfg.iterations, dat=cfg.dat, cuda_graph=cfg.cuda_graph,
                            verts=len(model.rest), family="tet" if model.tets is not None else "cloth")
            if any(SCENES[name][k] != v for k, v in observed.items()) or (joint_body is not None) != (name == "kick"):
                raise ValueError("runtime physics differs from pinned scene")
            actual = solver.network.state_dict()
            if actual.keys() != state.keys() or any(not torch.equal(actual[k].cpu(), t) for k, t in state.items()):
                raise ValueError("solver parameters differ from selected checkpoint")
            engine = solver.inference_network()
            if isinstance(engine, FusedOptimizer) != official:
                raise ValueError("unexpected deployment backend")
            observed["engine"] = type(engine).__name__
        if model.tets is not None:
            corners = state_now.positions[model.tets].double()
            det = torch.linalg.det(corners[:, 1:] - corners[:, :1])
            row["inverted_fraction"] = float((det <= 0).float().mean())
            row["min_signed_volume"] = float(det.min()) / 6
        return row

    out.mkdir(parents=True, exist_ok=True)
    if any((out / f"{name}.{suffix}").exists() for suffix in ("native.json", "metrics.jsonl", "result.json")):
        raise FileExistsError(f"existing native evidence for {name} in {out}")
    with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
        folder = Path(temp) / name
        if not official or kind == "ema":
            stack.enter_context(patch.object(infer, "inference_weights", lambda _: {
                "network": state, "config": {"network": meta["model_config"]}}))
        if not official:
            stack.enter_context(patch.object(infer, "LearnedOptimizer", make_model))
        stack.enter_context(patch.object(infer, "compute_metrics", measure))
        try:
            infer.run_rollout(plan, weights, folder)
        finally:
            for file in ("result.json", "metrics.jsonl"):
                if (folder / file).exists():
                    with (out / f"{name}.{file}").open("xb") as f:
                        f.write((folder / file).read_bytes())
        result = json.loads((folder / "result.json").read_text())
        rows = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
        with np.load(folder / "rollout.npz", allow_pickle=False) as archive:
            saved = archive["saved_steps"].tolist()
            for key in ("positions", "body_positions"):
                arr = archive[key]
                if len(arr) != len(saved) or not np.isfinite(arr).all():
                    raise ValueError(f"incomplete or nonfinite {key}")
                del arr
        native_checks(name, result, rows, saved)
        if sha(weights) != meta["checkpoint_sha256"]:
            raise ValueError("checkpoint changed during evaluation")
    maxima = native_maxima(rows)
    record = {
        **result, **observed, "protocol": "official-native-v1", "model": meta,
        "compiled": compile_model, "source_sha256": PINS["source_sha256"],
        "plan_sha256": SCENES[name]["plan_sha256"], "saved_frames": saved,
        "maxima": maxima, "metrics_sha256": sha(out / f"{name}.metrics.jsonl"),
        "edge_pass": passes_edges(maxima),
    }
    with (out / f"{name}.native.json").open("x") as f:
        json.dump(record, f, indent=2, allow_nan=False)
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", choices=[*SCENES, "all"], required=True)
    p.add_argument("--weights", type=Path, default=OFFICIAL_CKPT)
    p.add_argument("--weights-kind", choices=("online", "ema"), required=True)
    p.add_argument("--step", type=int, required=True, help="Use -1 for the released weights")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    failures = []
    for name in SCENES if a.scene == "all" else [a.scene]:
        row = run_native(name, a.weights, a.weights_kind, a.step, a.out, a.compile)
        print(name, row["engine"], row["maxima"], flush=True)
        if not row["edge_pass"]:
            failures.append(name)
    if failures:
        raise SystemExit(f"native edge gate failed: {failures}")


if __name__ == "__main__":
    main()
