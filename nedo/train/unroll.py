"""Isolated short-unroll BPTT training batch for Multigrid and multi-step training.

Single-step training for the default LearnedOptimizer remains untouched in ``batch.py``.
"""
import torch
from torch.autograd.function import once_differentiable

from ..nn.multigrid import (
    MultigridMeshGraph,
    MultigridOptimizer,
    ScaleBackward,
    join_multigrid_graphs,
    packed_multigrid_node_features,
)
from ..nn.network import (
    MIN_LOG_SCALE,
    MeshGraph,
    NormalizeBackward,
    NormalizePackedBackward,
    packed_node_features,
)
from ..solver.solver import StepResult
from ..state import History
from .batch import (
    BatchedEnergy,
    _compute_gradients,
    _finite_proposals,
    _grads_finite_tensor,
    _pack_episode_inputs,
    _valid_scales,
)


class _TotalEnergyNormalized(torch.autograd.Function):
    """Per-mesh unit-normalized energy gradient over free vertices for m-step BPTT.

    Normalizing each step's physical gradient prevents early high-energy steps from
    drowning out later steps, while masking pinned vertices ensures reaction forces on
    constrained vertices do not skew the free-vertex norm.
    """

    @staticmethod
    def forward(ctx, candidate, total, summed_gradient, node_ids, lengths, pinned):
        ctx.save_for_backward(summed_gradient, node_ids, lengths, pinned)
        return total

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        summed_gradient, node_ids, lengths, pinned = ctx.saved_tensors
        grad = summed_gradient.masked_fill(pinned[:, None], 0.0) if pinned is not None else summed_gradient
        peak = torch.segment_reduce(grad.abs().amax(-1), "max", lengths=lengths, unsafe=True)
        scaled = grad / torch.where(peak > 0, peak, 1.0)[node_ids, None]
        norm = torch.segment_reduce(scaled.square().sum(-1), "sum", lengths=lengths, unsafe=True).sqrt()
        unit_grad = scaled / torch.where(norm > 0, norm, 1.0)[node_ids, None]
        return grad_output[node_ids, None] * unit_grad, None, None, None, None, None


def _unroll_weights(k_steps: int, mode: str) -> list[float]:
    if k_steps <= 1:
        return [1.0]
    if mode == "uniform":
        return [1.0 / k_steps] * k_steps
    if mode == "linear":
        denom = k_steps * (k_steps + 1) / 2.0
        return [(k + 1) / denom for k in range(k_steps)]
    raise ValueError(f"Unknown unroll_weight_mode: {mode!r}")


def _finalize_unrolled_results(
    selected, group, sizes, keys, proposal, raw_gradients, updates,
    log_scales, after, proposal_grad, *, steps: int, latents=None,
):
    positions = proposal.split(sizes)
    grad_slices = raw_gradients.split(sizes)
    update_slices = updates.split(sizes)
    next_grads = proposal_grad.split(sizes)
    latent_slices = None if latents is None else latents.split(sizes)
    for row, (episode, key) in enumerate(zip(group, keys)):
        cache = getattr(episode, "_cache", None)
        if cache is not None:
            cache.pending_grad = (key, next_grads[row])
    return [
        (index, StepResult(
            positions[row],
            History(
                grad_slices[row][None],
                update_slices[row][None],
                log_scales[row:row + 1],
                None if latent_slices is None else latent_slices[row][None],
            ),
            after[row],
            steps=steps,
        ))
        for row, index in enumerate(selected)
    ]


class UnrolledTrainingBatch:
    """Drop-in short-unroll (m-step BPTT) training batch for MultigridOptimizer and multi-step runs."""

    def __init__(self, network, *, unroll_steps: int = 1, unroll_weight_mode: str = "linear"):
        self.network = network
        self.unroll_steps = max(1, int(unroll_steps))
        self.unroll_weight_mode = unroll_weight_mode
        self._compiled_steps = {}
        self._static_grads = None

    def _ensure_static_grads(self):
        if self._static_grads is None:
            grads = []
            for p in self.network.parameters():
                if p.requires_grad:
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                    grads.append(p.grad)
            self._static_grads = grads
        else:
            for p, grad in zip((p for p in self.network.parameters() if p.requires_grad), self._static_grads):
                if p.grad is not grad:
                    p.grad = grad
        return self._static_grads

    def _get_compiled_step(self, *, has_coarse: bool):
        compiled = self._compiled_steps.get(has_coarse)
        if compiled is not None:
            return compiled

        network = self.network
        is_multigrid = isinstance(network, MultigridOptimizer)

        def _step_impl(
            gradient, last_gradient, last_update, log_scale, latent,
            pinned, lengths, node_ids,
            neighbors, row_ptr,
            c_neighbors, c_row_ptr, f2c, r_members, r_row_ptr,
            grad_scale,
        ):
            if has_coarse:
                coarse = MeshGraph(c_neighbors, c_row_ptr)
                graph = MultigridMeshGraph(neighbors, row_ptr, coarse, f2c, r_members, r_row_ptr)
            else:
                graph = MeshGraph(neighbors, row_ptr)

            if is_multigrid:
                history = History(last_gradient, last_update, log_scale, latent)
                features, raw_grad = packed_multigrid_node_features(
                    gradient=gradient,
                    history=history,
                    pinned=pinned,
                    lengths=lengths,
                    node_ids=node_ids,
                    graph=graph,
                )
                updates, next_log_scale, next_latent = network.forward_packed(
                    features,
                    graph,
                    log_scale,
                    lengths,
                    node_ids,
                    previous_latent=latent,
                    pinned=pinned,
                    grad_scale=grad_scale,
                )
            else:
                # Detach log_scale in feature normalization and apply ScaleBackward before
                # Normalize*Backward so unroll step weights are preserved for base LearnedOptimizer too.
                history = History(last_gradient, last_update, log_scale.detach())
                features, raw_grad = packed_node_features(
                    gradient=gradient,
                    history=history,
                    pinned=pinned,
                    lengths=lengths,
                    node_ids=node_ids,
                )
                hidden, direction = network.encode(features, graph)
                direction = NormalizePackedBackward.apply(
                    ScaleBackward.apply(direction, grad_scale), lengths, node_ids,
                )
                pooled = hidden.new_zeros(lengths.shape[0], hidden.shape[1]).index_add(0, node_ids, hidden)
                pooled = pooled / lengths.clamp_min(1)[:, None]
                controller = NormalizeBackward.apply(
                    ScaleBackward.apply(network.scale_controller(pooled[:, None]), grad_scale),
                )
                next_log_scale = (log_scale + controller.to(log_scale.dtype)).clamp_min(MIN_LOG_SCALE)
                updates = next_log_scale.exp().squeeze(1)[node_ids] * direction
                next_latent = None
            return updates, next_log_scale, next_latent, raw_grad

        compiled = torch.compile(_step_impl, mode="default", dynamic=True)
        self._compiled_steps[has_coarse] = compiled
        return compiled

    def iterate_and_backward(self, episodes, selected, *, body_stiffness, cloth_stiffness):
        """Run m-step unrolled forward + normalized physical energy backward."""
        if not selected:
            return [], None, True
        static_grads = self._ensure_static_grads()
        torch._foreach_zero_(static_grads)
        completed, losses, total_loss = self._iterate_unrolled(
            episodes, selected, body_stiffness=body_stiffness, cloth_stiffness=cloth_stiffness,
        )
        if total_loss is not None:
            total_loss.backward()
        finite = not static_grads or bool(_grads_finite_tensor(static_grads))
        return completed, (losses.detach() if losses is not None else None), finite

    def _iterate_unrolled(self, episodes, selected, *, body_stiffness, cloth_stiffness):
        if not selected:
            return [], None, None

        group = [episodes[i] for i in selected]
        sizes = [len(e.state.positions) for e in group]
        states, candidate, inertial, current, pins, _ = _pack_episode_inputs(group, sizes)
        pinned = torch.cat([e.solver.model.pinned for e in group])

        energy = BatchedEnergy(group, body_stiffness, cloth_stiffness)
        grad, keys = _compute_gradients(group, sizes, energy, candidate, inertial, current)
        graph = join_multigrid_graphs([e.solver.graph for e in group])
        lengths = torch.tensor(sizes, dtype=torch.int64).to(candidate.device, non_blocking=True)
        node_ids = torch.repeat_interleave(
            torch.arange(len(sizes), device=candidate.device, dtype=torch.int64),
            lengths,
            output_size=len(candidate),
        )

        is_multigrid = isinstance(self.network, MultigridOptimizer)
        has_coarse = is_multigrid and getattr(graph, "coarse", None) is not None

        last_grad = torch.cat([s.history.last_gradient[0] for s in states]).detach()
        last_upd = torch.cat([s.history.last_update[0] for s in states]).detach()
        log_scale = torch.cat([s.history.log_scale for s in states]).detach()
        latent = torch.cat([s.history.latent[0] for s in states]).detach() if is_multigrid else None

        k_steps = min(
            self.unroll_steps,
            min(max(1, e.solver.config.iterations - e.state.iteration) for e in group),
        )
        weights = _unroll_weights(k_steps, self.unroll_weight_mode)
        weight_tensors = [candidate.new_tensor(w) for w in weights]
        step_fn = self._get_compiled_step(has_coarse=has_coarse)

        dummy = pinned[:0]
        c_neighbors = graph.coarse.neighbors if has_coarse else dummy
        c_row_ptr = graph.coarse.row_ptr if has_coarse else dummy
        f2c = graph.fine_to_coarse if has_coarse else dummy
        r_members = graph.restrict_members if has_coarse else dummy
        r_row_ptr = graph.restrict_row_ptr if has_coarse else dummy
        lat_arg = latent if is_multigrid else dummy

        cand = candidate.detach()
        episode_ok = torch.ones(len(selected), dtype=torch.bool, device=candidate.device)
        total_loss = None
        after = None
        proposal = cand
        proposal_grad = grad
        raw_grad = last_grad
        updates_free = last_upd
        next_log_scale = log_scale
        next_latent = latent
        pin_mask = pinned[:, None] if pins is not None else None
        pin_for_norm = pinned if pins is not None else None

        for k in range(k_steps):
            w_k = weights[k]
            updates, next_log_scale, next_latent, raw_grad = step_fn(
                grad,
                last_grad,
                last_upd,
                log_scale,
                lat_arg,
                pinned,
                lengths,
                node_ids,
                graph.neighbors,
                graph.row_ptr,
                c_neighbors,
                c_row_ptr,
                f2c,
                r_members,
                r_row_ptr,
                weight_tensors[k],
            )
            updates_free = updates.masked_fill(pin_mask, 0.0) if pin_mask is not None else updates
            proposal = cand + updates_free
            if k_steps > 1:
                total, proposal_grad = energy.total_and_gradient(proposal, inertial, current)
                after = _TotalEnergyNormalized.apply(
                    proposal, total, proposal_grad, node_ids, lengths, pin_for_norm,
                )
            else:
                after, proposal_grad = energy.total_energy(proposal, node_ids, inertial, current)
            step_ok = (
                torch.isfinite(after)
                & _finite_proposals(proposal, lengths)
                & _finite_proposals(proposal_grad, lengths)
                & _valid_scales(next_log_scale)
            )
            if is_multigrid and next_latent is not None:
                lat_ok = torch.segment_reduce(
                    torch.isfinite(next_latent).all(-1).float(), "min", lengths=lengths, unsafe=True,
                ).bool()
                step_ok = step_ok & lat_ok
            episode_ok = episode_ok & step_ok

            weighted = after.sum() * w_k if k_steps > 1 else after.sum()
            total_loss = weighted if total_loss is None else (total_loss + weighted)

            if k + 1 < k_steps:
                cand = proposal.detach()
                last_grad = raw_grad.detach()
                last_upd = updates_free.detach()
                log_scale = next_log_scale
                if is_multigrid:
                    lat_arg = next_latent
                grad = proposal_grad

        flags = episode_ok.cpu().tolist()
        if not all(flags):
            valid_selected = [index for index, ok in zip(selected, flags) if ok]
            return self._iterate_unrolled(
                episodes, valid_selected, body_stiffness=body_stiffness, cloth_stiffness=cloth_stiffness,
            )

        completed = _finalize_unrolled_results(
            selected,
            group,
            sizes,
            keys,
            proposal.detach(),
            raw_grad.detach(),
            updates_free.detach(),
            next_log_scale.detach(),
            after.detach(),
            proposal_grad,
            steps=k_steps,
            latents=None if not is_multigrid or next_latent is None else next_latent.detach(),
        )
        return completed, after, total_loss
