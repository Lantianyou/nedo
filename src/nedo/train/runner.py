import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch

from ..checkpoint import CHECKPOINT_SCHEMA_VERSION
from ..config import inference_weights, load_checkpoint, resolve_device, save_checkpoint
from ..manifest import (
    RunManifest,
    canonical_config_hash,
    capture_environment,
    detect_git_state,
    infer_algorithm_id,
    make_run_id,
    sha256_file,
    utc_now_iso,
    write_manifest,
)
from ..nn import build_optimizer
from .batch import TrainingBatch
from .pool import EpisodePool


def learning_rate(config, step: int) -> float:
    nodes = config.lr_schedule
    for left, right in zip(nodes, nodes[1:]):
        if step <= right["step"]:
            span = right["step"] - left["step"]
            fraction = 1.0 if span <= 0 else max(0.0, (step - left["step"]) / span)
            if right["interpolation"] == "cosine":
                fraction = 0.5 * (1 - math.cos(math.pi * fraction))
            return left["rate"] + fraction * (right["rate"] - left["rate"])
    return nodes[-1]["rate"]


def contact_scale(config, step: int) -> float:
    duration = config.train.contact_ramp_steps
    fraction = min(max(step, 0) / duration, 1.0) if duration else 1.0
    return config.train.contact_scale_start + fraction * (1 - config.train.contact_scale_start)


def build_optimizers(network, config):
    rate = learning_rate(config, 0)
    matrix = []
    other = []
    output_heads = [network.direction_head[-1], network.scale_head[-1]]
    if getattr(network, "latent_head", None) is not None:
        output_heads.append(network.latent_head)
    if getattr(network, "coarse_update_head", None) is not None:
        output_heads.append(network.coarse_update_head)
    output_ids = {id(p) for head in output_heads for p in head.parameters()}
    for parameter in network.parameters():
        if config.optimizer == "muon" and parameter.ndim == 2 and id(parameter) not in output_ids:
            matrix.append(parameter)
        else:
            other.append(parameter)
    optimizers = {"adamw": torch.optim.AdamW(other, lr=rate, weight_decay=config.weight_decay,
                                             fused=True, capturable=True)}
    if matrix:
        optimizers["muon"] = torch.optim.Muon(matrix, lr=rate, weight_decay=config.weight_decay,
                                              adjust_lr_fn="match_rms_adamw")
    return optimizers


class GraphedOptimizers:
    """Wrap AdamW + compiled Muon with a single CUDA Graph once lazy optimizer states exist."""

    def __init__(self, optimizers, network, device, batch_size: int):
        self.optimizers = optimizers
        self.network = network
        self.device = device
        self.batch_size = batch_size
        self._graph = None
        self._stream = None
        self._captured_grads = None
        self._warmup_calls = 0

        if "muon" in optimizers:
            optimizer = optimizers["muon"]
            for group in optimizer.param_groups:
                group["lr"] = torch.tensor(float(group["lr"]), device=device)
            optimizer.step = torch.compile(optimizer.step, mode="default", fullgraph=True)
        if device.type == "cuda" and "adamw" in optimizers:
            for group in optimizers["adamw"].param_groups:
                group["capturable"] = True
                group["lr"] = torch.tensor(float(group["lr"]), device=device)

    def set_lr(self, rate: float):
        for optimizer in self.optimizers.values():
            for group in optimizer.param_groups:
                if isinstance(group["lr"], torch.Tensor):
                    group["lr"].fill_(rate)
                else:
                    group["lr"] = rate

    def step(self, gradients, divisor: int):
        if self.device.type != "cuda" or divisor != self.batch_size or not gradients:
            if gradients:
                torch._foreach_div_(gradients, divisor)
            for optimizer in self.optimizers.values():
                optimizer.step()
            return

        if (
            self._graph is not None
            and self._captured_grads is not None
            and len(gradients) == len(self._captured_grads)
            and all(a is b for a, b in zip(gradients, self._captured_grads))
        ):
            self._graph.replay()
            return

        if self._warmup_calls < 2:
            # First two steps initialize lazy optimizer states and compile Muon before capture.
            torch._foreach_div_(gradients, divisor)
            for optimizer in self.optimizers.values():
                optimizer.step()
            self._warmup_calls += 1
            return

        # Capture the real step (stream capture records without executing) then replay once.
        self._captured_grads = list(gradients)
        self._stream = torch.cuda.Stream(device=self.device)
        self._stream.wait_stream(torch.cuda.current_stream(self.device))
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph, stream=self._stream):
            torch._foreach_div_(self._captured_grads, self.batch_size)
            for optimizer in self.optimizers.values():
                optimizer.step()
        torch.cuda.current_stream(self.device).wait_stream(self._stream)
        self._graph.replay()


def train(config, output, *, resume=None, steps=None):
    if not 1 <= config.train.batch_size <= config.train.pool_size:
        raise ValueError(f"batch_size ({config.train.batch_size}) must lie in [1, pool_size={config.train.pool_size}]")

    device = resolve_device()
    total_steps = config.train.steps if steps is None else steps
    if type(total_steps) is not int or total_steps < 1:
        raise ValueError("training steps must be a positive integer")
    torch.manual_seed(config.seed)
    generator = torch.Generator().manual_seed(config.seed)
    network = build_optimizer(**asdict(config.network)).to(device).train()
    optimizers = build_optimizers(network, config.train)

    start = 0
    saved = None
    if resume is not None:
        checkpoint = load_checkpoint(resume)
        network.load_state_dict(checkpoint["network"])
        for name, optimizer in optimizers.items():
            optimizer.load_state_dict(checkpoint["optimizers"][name])
        start = checkpoint["step"]
        saved = checkpoint["pool"]
        generator.set_state(checkpoint["sampler_rng"])
    elif config.train.init_weights is not None:
        init_ckpt = load_checkpoint(config.train.init_weights)
        network.load_state_dict(init_ckpt["network"])
    if start >= total_steps:
        raise ValueError(f"requested total steps ({total_steps}) must exceed checkpoint step ({start})")

    optim = GraphedOptimizers(optimizers, network, device, config.train.batch_size)

    pool = EpisodePool(config, network, device, generator, saved=saved, step=start)
    dat_kwargs = dict(
        grad_norm_mode=config.train.grad_norm_mode,
        grad_asinh_scale=config.train.grad_asinh_scale,
        dat_ste_mode=config.train.dat_ste_mode,
        dat_waste_weight=config.train.dat_waste_weight,
        dat_unproj_weight=config.train.dat_unproj_weight,
    )
    if config.train.unroll_steps > 1 or getattr(network, "multigrid", False):
        from .unroll import UnrolledTrainingBatch

        batch = UnrolledTrainingBatch(
            network,
            unroll_steps=config.train.unroll_steps,
            unroll_weight_mode=config.train.unroll_weight_mode,
            **dat_kwargs,
        )
    else:
        batch = TrainingBatch(network, **dat_kwargs)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    parent_path = Path(resume) if resume is not None else (
        Path(config.train.init_weights) if config.train.init_weights is not None else None
    )
    parent_sha = sha256_file(parent_path) if (parent_path is not None and parent_path.is_file()) else None
    git_sha, git_dirty = detect_git_state()
    cfg_dict = config.to_dict()
    n_params = sum(p.numel() for p in network.parameters())
    manifest_path = output / "run_manifest.json"
    manifest = RunManifest(
        run_id=make_run_id(output.name, git_sha),
        run_name=output.name,
        run_kind="train_cloth",
        algorithm_id=infer_algorithm_id(config.network),
        git_sha=git_sha,
        git_dirty=git_dirty,
        config_hash=canonical_config_hash(cfg_dict),
        network_config=dict(cfg_dict["network"]),
        train_args=dict(cfg_dict.get("train", {})),
        families=["cloth"],
        seed=int(config.seed),
        n_params=n_params,
        parent_checkpoint=str(parent_path) if parent_path is not None else None,
        parent_checkpoint_sha256=parent_sha,
        environment=capture_environment(world_size=1),
        artifacts={"train_log": "train.jsonl"},
    )
    write_manifest(manifest_path, manifest)

    started = time.monotonic()
    start_event = {
        "event": "start",
        "run_id": manifest.run_id,
        "device": str(device),
        "sequences": len(pool.dataset),
        "parameters": n_params,
        "step": start,
    }
    print(json.dumps(start_event), flush=True)

    try:
        for step in range(start + 1, total_steps + 1):
            log_step = step == 1 or step % config.train.log_every == 0 or step == total_steps
            scale = contact_scale(config, step)
            rate = learning_rate(config.train, step)
            optim.set_lr(rate)

            selected = torch.randperm(len(pool.episodes), generator=generator)[:config.train.batch_size].tolist()
            completed, losses, finite = batch.iterate_and_backward(
                pool.episodes, selected,
                body_stiffness=config.physics.body_contact_stiffness * scale,
                cloth_stiffness=config.physics.cloth_contact_stiffness * scale)
            accepted = {index for index, _ in completed}
            for index in selected:
                if index not in accepted:
                    pool.reset(index, step)

            gradients = [p.grad for p in network.parameters() if p.grad is not None]
            if completed and finite:
                # Average after backward because NormalizeBackward cancels loss scaling.
                # Rejected samples contribute zero to this mean.
                optim.step(gradients, len(selected))
                pool.accept_many(completed, step)
            elif not finite:
                for index, _ in completed:
                    pool.reset(index, step)
            pool.prepare_pending()

            if log_step:
                values = losses.detach().tolist() if losses is not None else []
                record = {
                    "step": step,
                    "loss": sum(values) / len(values) if values else None,
                    "accepted": len(completed) if finite else 0,
                    "learning_rate": rate,
                    "contact_scale": scale,
                    "resets": pool.resets,
                    "seconds": time.monotonic() - started,
                    **batch.last_dat_stats,
                }
                line = json.dumps(record)
                print(line, flush=True)
                with (output / "train.jsonl").open("a") as handle:
                    handle.write(line + "\n")

            if step % config.train.save_every == 0 or step == total_steps:
                lineage = manifest.make_checkpoint_lineage(step=step, variant="raw")
                payload = {
                    "schema_version": CHECKPOINT_SCHEMA_VERSION,
                    "config": cfg_dict,
                    "step": step,
                    "network": network.state_dict(),
                    "optimizers": {name: optimizer.state_dict() for name, optimizer in optimizers.items()},
                    "pool": pool.checkpoint(),
                    "sampler_rng": generator.get_state(),
                    "lineage": lineage.model_dump(mode="json"),
                }
                ckpt_path = output / "checkpoint.pt"
                weights_path = output / f"weights_{step:06d}.pt"
                save_checkpoint(ckpt_path, payload)
                save_checkpoint(weights_path, inference_weights(payload))
                manifest = manifest.model_copy(
                    update={
                        "latest_step": step,
                        "latest_checkpoint": weights_path.name,
                        "latest_checkpoint_sha256": sha256_file(weights_path),
                    },
                )
                write_manifest(manifest_path, manifest)
    except Exception:
        manifest = manifest.model_copy(update={"status": "failed", "finished_at": utc_now_iso()})
        write_manifest(manifest_path, manifest)
        raise

    manifest = manifest.model_copy(update={"status": "completed", "finished_at": utc_now_iso()})
    write_manifest(manifest_path, manifest)
    return output / "checkpoint.pt"
