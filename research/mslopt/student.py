"""Distill on full native teacher trajectories. Keep every tet out of training."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from compress import (
    build_student,
    extract_normalized_prediction,
    load_teacher,
    save_student_checkpoint,
    surgery_initialize_student,
)
from startup import Prefix
from startup import main as evaluate
from unified_eval import build_eval_cases


@torch.no_grad()
def collect(model, actor, case, weights, horizon=30):
    oracle = case.oracle
    phys = oracle.make_physics_state(case.initial_positions, case.initial_velocity)
    wrapper = Prefix(actor, "learned", actor.initial_scale, 2, 1.0, True, weights)
    wrapper.phys, wrapper.oracle = phys, oracle
    prev = last = torch.zeros_like(phys.x, dtype=torch.float32)
    log = last.new_full((1, 3), math.log(actor.initial_scale))
    states = []
    for i in range(horizon):
        grad = oracle.evaluate_direct_step(phys, phys.x, need_energy=False).grad_f64.float()
        states.append((grad, prev, last, log))
        dx, log = wrapper(grad, prev, last, log, oracle.pinned, oracle.direct_graph, i)
        x = phys.x + dx.double()
        prev, last = grad, (x - phys.x).float()
        phys.x = x
    inputs = tuple(torch.stack(t) for t in zip(*states))
    graph = oracle.direct_graph
    targets = extract_normalized_prediction(model, *inputs, oracle.pinned, graph)
    valid = torch.isfinite(torch.cat([a.flatten(1) for a in (*inputs, targets.direction, targets.scale_delta)], 1)).all(
        1
    )
    # A blown-up actor still supplies all of its valid prefix states.
    size = int(valid.long().cumprod(0).sum())
    return (tuple(t[:size] for t in inputs), oracle.pinned, graph, targets.direction[:size], targets.scale_delta[:size])


def teach(student, batch, mode):
    inputs, pin, graph, direction, scale = batch
    pred = extract_normalized_prediction(student, *inputs, pin, graph)
    gain = pred.scale_delta - scale
    delta = pred.direction - direction
    loss = delta.square().mean() + gain.square().mean()
    if mode == "relative":
        unit = direction.square().mean((1, 2)).clamp_min(0.01)
        coupled = pred.direction * gain.exp() - direction
        loss = loss + (0.3 * coupled.square().mean((1, 2)) / unit).mean() + gain.square().mean()
    return loss


def train(args):
    start = time.monotonic()
    rng = random.Random(args.train_seed)
    torch.manual_seed(args.train_seed)
    teacher = load_teacher(args.inputs / "reference" / "2026-12-08.pt")
    base = surgery_initialize_student(teacher, width=args.width)
    student = build_student(width=args.width, levels=args.levels)
    student.load_backbone(base.state_dict())
    teacher.eval().cuda()
    student.train().cuda()
    head = json.loads(Path(__file__).with_name("response.json").read_text())
    weights = torch.tensor(head["weights"], device="cuda", dtype=torch.float64)
    torch.manual_seed(args.train_seed)
    scenes = build_eval_cases(
        torch.device("cuda"),
        count=args.scenes,
        seed=args.train_seed,
        families=("proc_cloth",),
        no_ls=True,
        prefer_direct=True,
    )
    pool = [collect(teacher, teacher, c, weights) for c in scenes]
    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.updates, eta_min=args.lr * 0.03)
    diary = []
    for it in range(args.updates):
        if args.on_policy and it in {args.updates // 2, args.updates * 3 // 4}:
            pool.extend(collect(teacher, student, c, weights) for c in scenes)
        batch = rng.choice(pool)
        opt.zero_grad(set_to_none=True)
        loss = teach(student, batch, args.loss)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        sched.step()
        if it % 500 == 0 or it + 1 == args.updates:
            if not bool(torch.isfinite(loss) & torch.isfinite(norm)):
                raise ArithmeticError("Nonfinite distillation")
            diary.append(dict(t=it + 1, loss=loss.item(), gnorm=norm.item()))
    target = args.out / "student.pt"
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    save_student_checkpoint(target, student, config=config)
    info = dict(args=config, log=diary, valid_prefixes=[b[3].shape[0] for b in pool], seconds=time.monotonic() - start)
    (args.out / "train.json").write_text(json.dumps(info, indent=2, allow_nan=False))
    return target


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--width", type=int, default=40)
    p.add_argument("--levels", type=int, default=1)
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--on-policy", action="store_true")
    p.add_argument("--loss", choices=("relative", "plain"), default="relative")
    p.add_argument("--scenes", type=int, default=48)
    p.add_argument("--updates", type=int, default=4000)
    p.add_argument("--train-seed", type=int, default=43125)
    p.add_argument("--teacher", action="store_true")
    args, extra = p.parse_known_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if min(args.scenes, args.updates, args.lr) <= 0:
        p.error("Training sizes and rate must be positive.")
    common = ["--inputs", str(args.inputs), "--out", str(args.out)]
    if not args.teacher:
        checkpoint = train(args)
        common += ["--variant", "ms", "--checkpoint", str(checkpoint)]
    evaluate([*common, *extra])


if __name__ == "__main__":
    main()
