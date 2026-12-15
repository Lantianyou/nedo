#!/usr/bin/env python3
"""High-speed CUDA-Graph trainer for pure-neural Learned Optimizers on Official NeDO data.

Uses ONLY Official NeDO's cloth training datasets (/data/shared/datasets/) and exact
Official NeDO Warp physics (/data/shared/assets/official_nedo_5f9e94f), with ZERO
traditional optimization algorithms (no Hessian, AMG, PCG, line search, or solver labels).
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
OFFICIAL_ROOT = Path("/data/shared/assets/official_nedo_5f9e94f")

from research.official_lopt import prepared
from research.official_lopt.incident import (
    INCIDENT_DIRNAME,
    finalize_incident_capture,
    maybe_capture_incident_pre_step,
)
from research.official_lopt.models import build_model, count_params
from research.official_lopt.protocol import PINS, validate_source
from research.official_lopt.recipe import POST_RMS_ARCHES
from research.official_lopt.sampling import OFFICIAL, SPLIT, Exposure, scheduled_slots, training_inputs
from research.official_lopt.training_log import SCHEMA, Accounting, capture_slots, digest, step_record


def _build_training_batch(network: torch.nn.Module) -> Any:
    """Return official TrainingBatch (for official net) or raw-feature CUDA-Graph TrainingBatch."""
    from nedo.nn.network import MeshGraph
    from nedo.train.batch import (
        _MAX_STATIC_BUCKETS,
        BatchedEnergy,
        TrainingBatch,
        _compute_gradients,
        _finalize_results,
        _finite_proposals,
        _pack_episode_inputs,
        _StaticGraphBucket,
        _valid_scales,
        join_graphs,
    )

    class _StaticGradTrainingBatch(TrainingBatch):
        def _dynamic_iterate_and_backward(
            self,
            episodes,
            selected,
            *,
            body_stiffness,
            cloth_stiffness,
            static_grads=None,
        ):
            # Keep persistent p.grad buffers across bucket-miss dynamic fallbacks so
            # GraphedOptimizers never re-captures on new CUDA streams and wraps around
            # PyTorch's 32-stream pool onto batch._capture_stream (invalidating cuBLAS
            # workspaces baked into _StaticGraphBucket.bwd_graph).
            if static_grads is None and self.network.training:
                static_grads = self._ensure_static_grads()
            return super()._dynamic_iterate_and_backward(
                episodes,
                selected,
                body_stiffness=body_stiffness,
                cloth_stiffness=cloth_stiffness,
                static_grads=static_grads,
            )

    if not hasattr(network, "forward_packed_raw"):
        return _StaticGradTrainingBatch(network)

    class RawFeatureTrainingBatch(_StaticGradTrainingBatch):
        def _get_bucket(self, batch_size: int, n_verts: int, n_edges: int, device: torch.device):
            if device.type != "cuda" or not self.network.training:
                return None
            n_cap = max(4096, ((n_verts + 64 + 4095) // 4096) * 4096)
            e_cap = max(8 * n_cap, ((n_edges + 32767) // 32768) * 32768)
            key = (batch_size, n_cap, e_cap)
            bucket = self._buckets.get(key)
            if bucket is not None or len(self._buckets) >= _MAX_STATIC_BUCKETS:
                return bucket
            if self._capture_stream is None:
                self._capture_stream = torch.cuda.Stream(device=device)
            if self._compiled_combined is None:
                net = self.network

                def _combined(
                    gradient,
                    last_gradient,
                    last_update,
                    log_scale,
                    pinned,
                    lengths,
                    node_ids,
                    neighbors,
                    row_ptr,
                ):
                    return net.forward_packed_raw(
                        gradient,
                        last_gradient,
                        last_update,
                        log_scale,
                        pinned,
                        lengths,
                        node_ids,
                        MeshGraph(neighbors, row_ptr),
                    )

                self._compiled_combined = torch.compile(_combined, mode="default", dynamic=True)
            bucket = _StaticGraphBucket(
                self._compiled_combined,
                self._ensure_static_grads(),
                batch_size,
                n_cap,
                e_cap,
                device,
                self._capture_stream,
            )
            self._buckets[key] = bucket
            return bucket

        def iterate(self, episodes, selected, *, body_stiffness, cloth_stiffness):
            if not selected:
                return []
            group = [episodes[i] for i in selected]
            sizes = [len(e.state.positions) for e in group]
            states, candidate, inertial, current, pins, targets = _pack_episode_inputs(group, sizes)
            pinned = torch.cat([e.solver.model.pinned for e in group])

            energy = BatchedEnergy(group, body_stiffness, cloth_stiffness)
            gradient, keys = _compute_gradients(group, sizes, energy, candidate, inertial, current)
            graph = join_graphs([e.solver.graph for e in group])
            lengths = torch.tensor(sizes, device=candidate.device)
            node_ids = torch.repeat_interleave(
                torch.arange(len(sizes), device=candidate.device), lengths, output_size=len(candidate)
            )
            last_g = torch.cat([s.history.last_gradient[0] for s in states])
            last_u = torch.cat([s.history.last_update[0] for s in states])
            log_s = torch.cat([s.history.log_scale for s in states])

            updates, log_scales, raw_gradient = self.network.forward_packed_raw(
                gradient, last_g, last_u, log_s, pinned, lengths, node_ids, graph
            )
            proposal = candidate + updates
            if pins is not None:
                proposal[pins] = targets

            after, proposal_grad = energy.total_energy(proposal, node_ids, inertial, current)
            episode_ok = torch.isfinite(after) & _finite_proposals(proposal, lengths) & _valid_scales(log_scales)
            flags = episode_ok.cpu().tolist()
            if not all(flags):
                valid_selected = [index for index, ok in zip(selected, flags, strict=True) if ok]
                return self.iterate(
                    episodes,
                    valid_selected,
                    body_stiffness=body_stiffness,
                    cloth_stiffness=cloth_stiffness,
                )

            return _finalize_results(
                selected,
                group,
                sizes,
                keys,
                proposal,
                raw_gradient,
                proposal - candidate,
                log_scales,
                after,
                proposal_grad,
            )

    return RawFeatureTrainingBatch(network)


def _build_optimizers(network: torch.nn.Module, train_cfg: Any, lr: float) -> dict[str, torch.optim.Optimizer]:
    """Research models also exclude narrow matrices and the final vector gates from Muon."""
    output_ids: set[int] = set()
    for head_name in ("direction_head", "coeff_head", "local_scale_head", "scale_head"):
        head = getattr(network, head_name, None)
        if head is not None and isinstance(head, torch.nn.Sequential):
            for p in head[-1].parameters():
                output_ids.add(id(p))
    for mod in network.modules():
        if hasattr(mod, "vec_gate") and isinstance(mod.vec_gate, torch.nn.Sequential):
            for p in mod.vec_gate[-1].parameters():
                output_ids.add(id(p))

    matrix, other = [], []
    for p in network.parameters():
        if not p.requires_grad:
            continue
        if train_cfg.optimizer == "muon" and p.ndim == 2 and id(p) not in output_ids and min(p.shape) >= 4:
            matrix.append(p)
        else:
            other.append(p)
    opts: dict[str, torch.optim.Optimizer] = {
        "adamw": torch.optim.AdamW(other, lr=lr, weight_decay=train_cfg.weight_decay, fused=True, capturable=True)
    }
    if matrix:
        opts["muon"] = torch.optim.Muon(
            matrix, lr=lr, weight_decay=train_cfg.weight_decay, adjust_lr_fn="match_rms_adamw"
        )
    return opts


@torch.no_grad()
def _measure_peak(event, previous_peak, completed, before):
    """Only synchronize extra tensors for new window maxima. Exclude prescribed motion."""
    if event["peak"] is None:
        return
    slot = event["peak"][0]
    energy = event["proposal_energy"][event["selected"].index(slot)]
    if previous_peak is not None and energy <= previous_peak["energy"]:
        return
    history = next(r.history for i, r in completed if i == slot)
    pinned = before[slot][0].solver.model.pinned
    n_free = (~pinned).sum()
    update = history.last_update[0].double().masked_fill(pinned[:, None], 0)
    rms = update.norm() / (3 * n_free.clamp_min(1)).double().sqrt()
    scale = history.log_scale.double().exp().reshape(3)
    count, value, *xyz = torch.cat((n_free.view(1), rms.view(1), scale)).tolist()
    event["peak_update"] = {"free_vertices": int(count), "rms": value if count else None, "scale_xyz": xyz}


@torch.no_grad()
def _update_ema(ema_params: list[torch.Tensor], src_params: list[torch.Tensor], decay: float) -> None:
    if decay <= 0.0:
        for ep, sp in zip(ema_params, src_params):
            ep.copy_(sp)
        return
    torch._foreach_lerp_(ema_params, src_params, 1.0 - decay)


def _configure_curriculum(cfg: Any, curriculum: str, total_steps: int, lr: float, min_lr: float) -> Any:
    train_cfg = cfg.train
    lr_sched = (
        {"step": 0, "rate": lr, "interpolation": "linear"},
        {"step": total_steps, "rate": min_lr, "interpolation": "cosine"},
    )
    contact_ramp = min(train_cfg.contact_ramp_steps, max(1000, int(0.25 * total_steps)))
    unlock_steps = min(train_cfg.horizon_unlock_steps, max(400, total_steps // 20))

    if curriculum == "official":
        train_cfg = replace(
            train_cfg,
            steps=total_steps,
            lr_schedule=lr_sched,
            contact_ramp_steps=contact_ramp,
            horizon_unlock_steps=unlock_steps,
        )
    elif curriculum == "rich":
        # Still 100% cloth-only official garments (zero tet data!), broader dt + early K + stiffness range
        train_cfg = replace(
            train_cfg,
            steps=total_steps,
            lr_schedule=lr_sched,
            dt_subdivisions=(4, 10),
            iteration_budgets=(5, 10, 15, 30),
            contact_ramp_steps=contact_ramp,
            horizon_unlock_steps=unlock_steps,
            material_ranges={
                "density": (0.05, 2.0),
                "tri_ke": (2.0, 100.0),
                "tri_ka": (5.0, 200.0),
                "edge_ke": (1.0e-6, 2.0e-2),
                "friction": (0.1, 1.5),
            },
        )
    else:
        raise ValueError(f"Unknown curriculum: {curriculum!r}")
    return replace(cfg, train=train_cfg)


def _save_payload(
    out: Path,
    *,
    arch: str,
    model_config: dict[str, Any],
    curriculum: str,
    step: int,
    network: torch.nn.Module,
    ema_net: torch.nn.Module,
    optimizers: dict[str, torch.optim.Optimizer],
    pool: Any,
    batch: Any,
    generator: torch.Generator,
    provenance: dict,
    cfg: Any,
    ema_decay: float,
) -> Path:
    from nedo.config import save_checkpoint

    for label, model in (("online", network), ("ema", ema_net)):
        if not torch.stack([torch.isfinite(t).all() for t in model.state_dict().values()]).all():
            raise FloatingPointError(f"step {step}: nonfinite {label} checkpoint")
    weights_payload = {
        "provenance": provenance,
        "arch": arch,
        "model_config": model_config,
        "curriculum": curriculum,
        "step": step,
        "config": cfg.to_dict(),
        "ema_decay": ema_decay,
        "network": network.state_dict(),
        "state_dict": network.state_dict(),
        "ema_state_dict": ema_net.state_dict(),
        "n_params": count_params(network),
    }
    w_path = out / f"weights_{step:06d}.pt"
    save_checkpoint(w_path, weights_payload)
    save_checkpoint(out / "weights_latest.pt", weights_payload)
    full_payload = {
        **weights_payload,
        "optimizers": {k: opt.state_dict() for k, opt in optimizers.items()},
        "pool": pool.checkpoint(),
        "prepared": prepared.snapshot(pool),
        "bucket_keys": list(batch._buckets),
        "sampler_rng": generator.get_state(),
    }
    save_checkpoint(out / "checkpoint.pt", full_payload)
    return w_path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--arch",
        type=str,
        required=True,
        choices=("official", "local_scale_gnn", "equiv_opt", "equiv_multihop", "equiv_v2", "equiv_v3", *POST_RMS_ARCHES),
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=40000)
    p.add_argument("--registered-recipe", action="store_true", help="check the paired recipe before the first update")
    p.add_argument("--sampling", choices=(SPLIT, OFFICIAL), default=SPLIT)
    p.add_argument("--seed", type=int, default=317)
    p.add_argument("--curriculum", type=str, default="official", choices=("official", "rich"))
    p.add_argument("--width", type=int, default=48)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--n-vecs", type=int, default=8)
    p.add_argument("--mlp-mult", type=int, default=3)
    p.add_argument("--local-scale-mode", type=str, default="centered", choices=("centered", "damped", "none"))
    p.add_argument("--no-two-hop", action="store_true")
    p.add_argument("--local-scale-cap", type=float, default=2.0)
    p.add_argument("--dir-cap", type=float, default=1.0)
    p.add_argument("--post-rms", action="store_true")
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--min-lr", type=float, default=5e-6)
    p.add_argument("--ema-decay", type=float, default=0.998)
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--save-every", type=int, default=20000)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument(
        "--capture-first-incident",
        action="store_true",
        help="Capture pre-step state on the first abnormal reset (invalid_proposal/nonfinite_gradient/bad_edges) for offline replay.",
    )
    args = p.parse_args()
    if args.post_rms and (args.arch not in POST_RMS_ARCHES or args.local_scale_mode == "none"):
        p.error("--post-rms requires a supported equivariant model with local scaling")
    if min(args.log_every, args.save_every, args.steps) <= 0 or not 0 <= args.ema_decay < 1:
        p.error("expected positive steps and intervals, and 0 <= ema-decay < 1")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if (
        any(
            (out / n).exists()
            for n in ("meta.json", "train.jsonl", "attempts.jsonl", "summary.json", "checkpoint.pt", INCIDENT_DIRNAME)
        )
        or any(out.glob("weights_*.pt"))
    ):
        p.error("use a fresh --out directory for each segment, including --resume")

    sys.path.insert(0, str(OFFICIAL_ROOT))
    validate_source()
    if digest(OFFICIAL_ROOT / "train.yaml") != PINS["train_yaml_sha256"]:
        raise ValueError("unexpected training config")
    from nedo.config import load_checkpoint, resolve_device
    from nedo.train import load_train_config
    from nedo.train.pool import EpisodePool
    from nedo.train.runner import GraphedOptimizers, build_optimizers, contact_scale, learning_rate

    cfg = load_train_config(OFFICIAL_ROOT / "train.yaml")
    cfg = replace(cfg, seed=args.seed)
    cfg = _configure_curriculum(cfg, args.curriculum, args.steps, args.lr, args.min_lr)

    if args.arch == "official":
        model_cfg: dict[str, Any] = {"width": args.width, "depth": args.depth, "initial_scale": 1e-4}
        cfg = replace(cfg, network=replace(cfg.network, **model_cfg))
    elif args.arch == "local_scale_gnn":
        model_cfg = {
            "width": args.width,
            "depth": args.depth,
            "mlp_mult": args.mlp_mult,
            "local_scale_cap": args.local_scale_cap,
            "dir_cap": args.dir_cap,
            "initial_scale": 1e-4,
        }
    elif args.arch in ("equiv_v2", "equiv_v3", *POST_RMS_ARCHES):
        model_cfg = {
            "width": args.width,
            "n_vecs": args.n_vecs,
            "depth": args.depth,
            "two_hop": not args.no_two_hop,
            "local_scale_mode": args.local_scale_mode,
            "local_scale_cap": args.local_scale_cap,
            "dir_cap": args.dir_cap,
            "initial_scale": 1e-4,
        }
        if args.arch in POST_RMS_ARCHES and args.post_rms:
            model_cfg["post_rms"] = True
    else:
        model_cfg = {
            "width": args.width,
            "n_vecs": args.n_vecs,
            "depth": args.depth,
            "local_scale_cap": args.local_scale_cap,
            "dir_cap": args.dir_cap,
            "initial_scale": 1e-4,
        }

    provenance = {
        "sampling": args.sampling, "source_sha256": PINS["source_sha256"],
        "sampler_sha256": digest(Path(__file__).with_name("sampling.py")),
        "prepared_sha256": digest(Path(prepared.__file__)),
        "trainer_sha256": digest(Path(__file__)),
        "model_source_sha256": digest(Path(__file__).with_name("models.py")) if args.arch != "official" else None,
        "data_sha256": training_inputs(cfg.data), "train_yaml_sha256": PINS["train_yaml_sha256"],
    }
    device = resolve_device()
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    network = build_model(args.arch, **model_cfg).to(device).train()
    ema_net = copy.deepcopy(network).eval()
    optimizers = (build_optimizers(network, cfg.train) if args.arch == "official"
                  else _build_optimizers(network, cfg.train, args.lr))

    start = 0
    saved_pool = None
    resume_digest = None
    if args.resume is not None:
        resume_digest = digest(args.resume)
        ckpt = load_checkpoint(args.resume)
        if ckpt.get("provenance") != provenance:
            raise ValueError("resume requires identical sampler, code and data provenance")
        if (ckpt["arch"] != args.arch or ckpt["model_config"] != model_cfg
                or ckpt["curriculum"] != args.curriculum or ckpt.get("ema_decay", args.ema_decay) != args.ema_decay
                or ckpt["config"] != cfg.to_dict()
                or not 0 < ckpt["step"] < args.steps):
            raise ValueError("incompatible resume checkpoint or training already complete")
        network.load_state_dict(ckpt["network"])
        ema_net.load_state_dict(ckpt["ema_state_dict"])
        for k, opt in optimizers.items():
            opt.load_state_dict(ckpt["optimizers"][k])
        start = int(ckpt["step"])
        saved_pool = ckpt["pool"]
        generator.set_state(ckpt["sampler_rng"])

    optim = GraphedOptimizers(optimizers, network, device, cfg.train.batch_size)
    pool = EpisodePool(cfg, network, device, generator, saved=saved_pool, step=start)
    restored = prepared.restore(pool, ckpt["prepared"]) if args.resume else None
    batch = _build_training_batch(network)
    if args.resume:
        prepared.restore_buckets(batch, ckpt["bucket_keys"], device)

    ema_params = list(ema_net.parameters())
    src_params = list(network.parameters())

    names = {id(t): name for name, t in network.named_parameters()}
    started = time.monotonic()
    meta = {
        "event": "start",
        "schema": SCHEMA,
        **provenance,
        "config": cfg.to_dict(),
        "seed": args.seed,
        "ema_decay": args.ema_decay,
        "log_every": args.log_every,
        "save_every": args.save_every,
        "batch_size": cfg.train.batch_size,
        "pool_size": cfg.train.pool_size,
        "start_resets": pool.resets,
        "resume_sha256": resume_digest,
        "reconstructed_contact_differences": restored,
        "optimizer_parameters": {
            kind: [names[id(t)] for group in opt.param_groups for t in group["params"]]
            for kind, opt in optimizers.items()
        },
        "arch": args.arch,
        "model_config": model_cfg,
        "curriculum": args.curriculum,
        "parameters": count_params(network),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device),
        "sequences": len(pool.dataset),
        "step": start,
        "total_steps": args.steps,
        "capture_first_incident": bool(args.capture_first_incident),
    }
    if args.registered_recipe:
        from research.official_lopt import recipe, study

        meta["runtime"] = study.runtime()
        study.check_runtime(meta["runtime"])
        recipe.check_meta(json.loads(json.dumps(meta)), dict(arch=args.arch, post_rms=args.post_rms), args.seed, args.steps)
    print(json.dumps(meta, allow_nan=False), flush=True)
    with (out / "meta.json").open("x") as f:
        json.dump(meta, f, indent=2, allow_nan=False)

    exposure = Exposure()
    book = Accounting(meta)
    capture_enabled = bool(args.capture_first_incident)
    first_incident_capture: dict[str, Any] | None = None
    with (out / "attempts.jsonl").open("x") as attempts, (out / "train.jsonl").open("x") as windows:
        for step in range(start + 1, args.steps + 1):
            scale = contact_scale(cfg, step)
            rate = learning_rate(cfg.train, step)
            optim.set_lr(rate)

            if args.sampling == SPLIT:
                selected = scheduled_slots(args.seed, step, len(pool.episodes), cfg.train.batch_size)
            else:
                selected = torch.randperm(len(pool.episodes), generator=generator)[:cfg.train.batch_size].tolist()
            before = capture_slots(pool, selected)
            exposure_sha256 = exposure.fingerprint(before)
            body_stiffness = cfg.physics.body_contact_stiffness * scale
            cloth_stiffness = cfg.physics.cloth_contact_stiffness * scale
            completed, losses, finite = batch.iterate_and_backward(
                pool.episodes,
                selected,
                body_stiffness=body_stiffness,
                cloth_stiffness=cloth_stiffness,
            )
            pending_incident = None
            if capture_enabled:
                pending_incident = maybe_capture_incident_pre_step(
                    step=step,
                    selected=selected,
                    pool=pool,
                    network=network,
                    completed=completed,
                    losses=losses,
                    finite=finite,
                    scale=scale,
                    body_stiffness=body_stiffness,
                    cloth_stiffness=cloth_stiffness,
                    exposure_sha256=exposure_sha256,
                    meta=meta,
                    cfg=cfg,
                )
            accepted_ids = {index for index, _ in completed}
            for index in selected:
                if index not in accepted_ids:
                    pool.reset(index, step)

            gradients = [p.grad for p in network.parameters() if p.grad is not None]
            if completed and finite:
                if not gradients:
                    raise RuntimeError(f"step {step}: optimizer has no gradients")
                optim.step(gradients, len(selected))
                _update_ema(ema_params, src_params, args.ema_decay)
                pool.accept_many(completed, step)
            elif not finite:
                for index, _ in completed:
                    pool.reset(index, step)
            event = step_record(step, before, pool, completed, losses, finite)
            event["exposure_sha256"] = exposure_sha256
            _measure_peak(event, book.window_peak, completed, before)
            if pending_incident is not None:
                first_incident_capture = finalize_incident_capture(out, pending_incident, event)
                capture_enabled = False
            elif capture_enabled and event["anomalies"]:
                raise RuntimeError(f"step {step}: missed pre-step incident capture for {event['reset']}")
            attempts.write(json.dumps(event, separators=(",", ":"), allow_nan=False) + "\n")
            book.add(event)
            if event["anomalies"] or step % args.save_every == 0:
                attempts.flush()
            del before
            pool.prepare_pending()

            if step == 1 or step % args.log_every == 0 or step == args.steps:
                elapsed = time.monotonic() - started
                row = {
                    **book.close_window(pool.resets),
                    "lr": rate,
                    "contact_scale": round(scale, 5),
                    "steps_per_s": round((step - start) / max(elapsed, 1e-3), 1),
                    "seconds": round(elapsed, 2),
                }
                attempts.flush()
                line = json.dumps(row, allow_nan=False)
                windows.write(line + "\n")
                windows.flush()
                print(line, flush=True)

            if step % args.save_every == 0 or step == args.steps:
                _save_payload(
                    out,
                    arch=args.arch,
                    model_config=model_cfg,
                    curriculum=args.curriculum,
                    step=step,
                    network=network,
                    ema_net=ema_net,
                    optimizers=optimizers,
                    pool=pool,
                    batch=batch,
                    generator=generator,
                    provenance=provenance,
                    cfg=cfg,
                    ema_decay=args.ema_decay,
                )

    summary = {
        "arch": args.arch,
        "model_config": model_cfg,
        "curriculum": args.curriculum,
        "parameters": count_params(network),
        **book.summary(),
        "sha256": {name: digest(out / name) for name in
                   ("meta.json", "attempts.jsonl", "train.jsonl", f"weights_{args.steps:06d}.pt")},
        "seconds": round(time.monotonic() - started, 2),
        "weights_latest": str(out / "weights_latest.pt"),
        "first_incident_capture": first_incident_capture,
    }
    with (out / "summary.json").open("x") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
    print(json.dumps({"event": "execution_complete", **summary}), flush=True)
    if not summary["optimizer_steps"]:
        raise SystemExit("training produced zero optimizer updates")


if __name__ == "__main__":
    main()
