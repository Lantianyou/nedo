"""Isolated short-unroll BPTT training batch for Multigrid and multi-step training.

Single-step training for the default LearnedOptimizer remains untouched in ``batch.py``.
"""
import torch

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
    _dat_project_step,
    _finite_proposals,
    _grads_finite_tensor,
    _pack_episode_inputs,
    _unproj_energy_for_anchor,
    _valid_scales,
    _validate_dat_options,
    cache_episode_trajectory,
)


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

    def __init__(
        self,
        network,
        *,
        unroll_steps: int = 1,
        unroll_weight_mode: str = "linear",
        grad_norm_mode: str = "l2",
        grad_asinh_scale: float = 1.0,
        dat_ste_mode: str = "ste",
        dat_waste_weight: float = 0.0,
        dat_unproj_weight: float = 0.0,
    ):
        _validate_dat_options(grad_norm_mode, grad_asinh_scale, dat_ste_mode, dat_waste_weight, dat_unproj_weight)
        self.network = network
        self.unroll_steps = max(1, int(unroll_steps))
        self.unroll_weight_mode = unroll_weight_mode
        self.grad_norm_mode = grad_norm_mode
        self.grad_asinh_scale = float(grad_asinh_scale)
        self.dat_ste_mode = dat_ste_mode
        self.dat_waste_weight = float(dat_waste_weight)
        self.dat_unproj_weight = float(dat_unproj_weight)
        self.last_dat_stats: dict[str, float] = {}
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
            grad_scale, hessian6, inertia_diag,
        ):
            if has_coarse:
                coarse = MeshGraph(c_neighbors, c_row_ptr)
                graph = MultigridMeshGraph(neighbors, row_ptr, coarse, f2c, r_members, r_row_ptr)
            else:
                graph = MeshGraph(neighbors, row_ptr)

            if is_multigrid:
                lat_in = latent if network.latent_dim > 0 else None
                history = History(last_gradient, last_update, log_scale, lat_in)
                use_hess = network.hessian_features != "none"
                features, raw_grad, p_newton, p_scale = packed_multigrid_node_features(
                    gradient=gradient,
                    history=history,
                    pinned=pinned,
                    lengths=lengths,
                    node_ids=node_ids,
                    graph=graph,
                    local_features=network.local_features,
                    latent_dim=network.latent_dim,
                    hessian6=hessian6 if use_hess else None,
                    inertia_diag=inertia_diag if use_hess else None,
                    hessian_features=network.hessian_features,
                    return_newton=True,
                )
                updates, next_log_scale, next_latent = network.forward_packed(
                    features,
                    graph,
                    log_scale,
                    lengths,
                    node_ids,
                    previous_latent=lat_in,
                    pinned=pinned,
                    grad_scale=grad_scale,
                    p_newton=p_newton,
                    p_scale=p_scale,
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
            self.last_dat_stats = {}
            return [], None, None

        group = [episodes[i] for i in selected]
        sizes = [len(e.state.positions) for e in group]
        states, candidate, inertial, current, pins, targets = _pack_episode_inputs(group, sizes)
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
        has_latent = is_multigrid and getattr(self.network, "latent_dim", 0) > 0
        use_hess = is_multigrid and getattr(self.network, "hessian_features", "none") != "none"
        has_dat = any(e.solver.dat is not None for e in group)
        log_scale_cap = (
            min(caps)
            if has_dat and (caps := [e.solver.max_log_scale for e in group if e.solver.max_log_scale is not None])
            else None
        )
        saved_snapshots = [e.state.collision_snapshot for e in group] if has_dat else None

        last_grad = torch.cat([s.history.last_gradient[0] for s in states]).detach()
        last_upd = torch.cat([s.history.last_update[0] for s in states]).detach()
        log_scale = torch.cat([s.history.log_scale for s in states]).detach()
        if has_latent:
            latent = torch.cat([
                s.history.latent[0]
                if s.history.latent is not None
                else candidate.new_zeros((len(s.positions), self.network.latent_dim))
                for s in states
            ]).detach()
        else:
            latent = None

        k_steps = min(
            self.unroll_steps,
            min(max(1, e.solver.config.iterations - e.state.iteration) for e in group),
        )
        weights = _unroll_weights(k_steps, self.unroll_weight_mode)
        weight_tensors = [candidate.new_tensor(w) for w in weights]
        step_fn = self._get_compiled_step(has_coarse=has_coarse)

        dummy = pinned[:0]
        dummy_h = candidate.new_empty((0, 6))
        dummy_i = candidate.new_empty((0,))
        if has_coarse:
            assert isinstance(graph, MultigridMeshGraph) and graph.coarse is not None
            assert graph.fine_to_coarse is not None and graph.restrict_members is not None and graph.restrict_row_ptr is not None
            c_neighbors = graph.coarse.neighbors
            c_row_ptr = graph.coarse.row_ptr
            f2c = graph.fine_to_coarse
            r_members = graph.restrict_members
            r_row_ptr = graph.restrict_row_ptr
        else:
            c_neighbors = c_row_ptr = f2c = r_members = r_row_ptr = dummy
        lat_arg = latent if has_latent else dummy

        cand = candidate.detach()
        episode_ok = torch.ones(len(selected), dtype=torch.bool, device=candidate.device)
        total_loss = None
        after = None
        proposal = cand
        proposal_grad = grad
        raw_grad = last_grad
        actual_step = last_upd
        next_log_scale = log_scale
        next_latent = latent
        pin_mask = pinned[:, None] if pins is not None else None
        pin_for_norm = pinned if pins is not None else None
        trunc_sum = 0.0
        eff_sum = 0.0
        refresh_sum = 0

        for k in range(k_steps):
            w_k = weights[k]
            if use_hess:
                h_list, i_list = [], []
                for ep, cand_r in zip(group, cand.split(sizes)):
                    h_r, i_r = ep.solver._compute_block_hessian(
                        cand_r,
                        body_contact=ep.state.body_contact,
                        cloth_pairs=ep.state.collision_snapshot.contacts if ep.cloth_contact else None,
                        body_stiffness=body_stiffness,
                        cloth_stiffness=cloth_stiffness if ep.cloth_contact else 0.0,
                    )
                    h_list.append(h_r)
                    i_list.append(i_r)
                hess6_arg = torch.cat(h_list, dim=0)
                inert_arg = torch.cat(i_list, dim=0)
            else:
                hess6_arg = dummy_h
                inert_arg = dummy_i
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
                hess6_arg,
                inert_arg,
            )
            if log_scale_cap is not None:
                next_log_scale = next_log_scale.clamp_max(log_scale_cap)

            updates_free = updates.masked_fill(pin_mask, 0.0) if pin_mask is not None else updates
            if pins is not None:
                pin_base = cand.clone()
                pin_base[pins] = targets
                proposed = pin_base + updates_free
            else:
                proposed = cand + updates_free

            wall_dir = None
            waste_grad = None
            if has_dat:
                proposal, actual_step, energy, wall_dir, waste_grad, dt_k, de_k, dr_k = _dat_project_step(
                    group, sizes, cand, proposed, updates_free, pinned, pin_mask, lengths, node_ids,
                    energy, body_stiffness, cloth_stiffness,
                    dat_ste_mode=self.dat_ste_mode, dat_waste_weight=self.dat_waste_weight,
                )
                trunc_sum += dt_k
                eff_sum += de_k
                refresh_sum += dr_k
            else:
                proposal = proposed
                actual_step = (proposal.detach() - cand) if pins is not None else updates_free.detach()

            after, proposal_grad = energy.total_energy(
                proposal,
                node_ids,
                inertial,
                current,
                lengths=lengths,
                normalize_grad=(k_steps > 1) or (self.dat_unproj_weight > 0.0 and has_dat),
                grad_norm_mode=self.grad_norm_mode,
                grad_asinh_scale=self.grad_asinh_scale,
                waste_grad=waste_grad,
                wall_dir=wall_dir,
                pinned=pin_for_norm,
            )
            step_ok = (
                torch.isfinite(after)
                & _finite_proposals(proposal, lengths)
                & _finite_proposals(proposal_grad, lengths)
                & _valid_scales(next_log_scale)
            )
            step_loss = after
            if has_dat and self.dat_unproj_weight > 0.0:
                unproj_energy = _unproj_energy_for_anchor(
                    group, sizes, proposed, energy, body_stiffness, cloth_stiffness,
                )
                unproj_after, unproj_grad = unproj_energy.total_energy(
                    proposed,
                    node_ids,
                    inertial,
                    current,
                    lengths=lengths,
                    normalize_grad=True,
                    grad_norm_mode=self.grad_norm_mode,
                    grad_asinh_scale=self.grad_asinh_scale,
                    pinned=pin_for_norm,
                )
                step_ok = step_ok & torch.isfinite(unproj_after) & _finite_proposals(unproj_grad, lengths)
                step_loss = (1.0 - self.dat_unproj_weight) * after + self.dat_unproj_weight * unproj_after

            if has_latent and next_latent is not None:
                from ..nn.network import segment_reduce

                lat_ok = segment_reduce(
                    torch.isfinite(next_latent).all(-1).float(), "min", lengths=lengths, unsafe=True,
                ).bool()
                step_ok = step_ok & lat_ok
            episode_ok = episode_ok & step_ok

            weighted = step_loss.sum() * w_k if k_steps > 1 else step_loss.sum()
            total_loss = weighted if total_loss is None else (total_loss + weighted)

            if k + 1 < k_steps:
                cand = proposal.detach()
                last_grad = raw_grad.detach()
                last_upd = actual_step.detach()
                log_scale = next_log_scale
                if has_latent:
                    lat_arg = next_latent
                grad = proposal_grad

        flags = episode_ok.cpu().tolist()
        if not all(flags):
            if saved_snapshots is not None:
                for episode, snap in zip(group, saved_snapshots):
                    episode.state.collision_snapshot = snap
                    cache_episode_trajectory(episode)
            valid_selected = [index for index, ok in zip(selected, flags) if ok]
            return self._iterate_unrolled(
                episodes, valid_selected, body_stiffness=body_stiffness, cloth_stiffness=cloth_stiffness,
            )

        self.last_dat_stats = (
            {
                "dat_trunc": trunc_sum / k_steps,
                "dat_eff": eff_sum / k_steps,
                "dat_refreshes": refresh_sum / max(1, len(group)),
            }
            if has_dat else {}
        )
        assert after is not None
        completed = _finalize_unrolled_results(
            selected,
            group,
            sizes,
            keys,
            proposal.detach(),
            raw_grad.detach(),
            actual_step.detach(),
            next_log_scale.detach(),
            after.detach(),
            proposal_grad,
            steps=k_steps,
            latents=None if not is_multigrid or next_latent is None else next_latent.detach(),
        )
        return completed, after, total_loss
