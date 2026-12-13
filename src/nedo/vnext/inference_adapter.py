"""Drop-in `OptimizerNetwork` adapter allowing NPCO v2 checkpoints to run in `nedo infer` / `Solver` / `JointBody`.

Enables direct head-to-head execution on all 15 Original NeDO benchmark scenes (`ballet`, `basketball`,
`breakdancing`, `franka`, `jump`, `kick`, `rumba`, `sphere`, `squishy-ball`, `teapot-flat`,
`teapot-random`, `twist`, `two-layers`, `beam-mass-ratio`, `beam-stiffness-ratio`) via the exact same
`nedo.inference.run_rollout` entrypoint and metrics pipeline as `checkpoints/2026-12-05.pt`.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..nn import build_graph as build_foundation_graph
from ..nn.coarsening import MultigridMeshGraph
from ..nn.sa_amg import SAAMGStateCache
from ..state import History
from .config import NPCOv2Config
from .metric import build_local_metric_f64
from .network import NPCOv2Net
from .state import OptimizerState
from .subspace import SurrogateAnchoredSecantOp, solve_subspace_2d_num, solve_subspace_4d_anchored
from .vcycle import HonestAMGBundle, apply_learned_spd_vcycle, build_honest_amg_bundle


class NPCOv2OptimizerAdapter(nn.Module):
    """Wraps a trained `NPCOv2Net` + `NPCOv2Config` behind `nedo.solver.Solver`'s network contract."""

    coarsen_mode: str = "stiffness_twin_amg"
    hessian_features: str = "block_diag"
    geom_features: bool = True
    multigrid: bool = True
    supports_solver_cuda_graph: bool = False
    use_armijo_safeguard: bool = True

    def __init__(
        self,
        model: NPCOv2Net,
        cfg: NPCOv2Config | None = None,
        *,
        amg_refresh_interval: int = 5,
    ) -> None:
        super().__init__()
        self.model = model
        self.cfg = cfg if cfg is not None else NPCOv2Config()
        self.amg_refresh_interval = max(1, int(amg_refresh_interval))
        self.latent_dim = int(model.latent_dim)

        self._sa_cache = SAAMGStateCache(max_entries=16)
        self._rest_positions: torch.Tensor | None = None
        self._deg_cache: tuple[int, torch.Tensor] | None = None
        self._opt_state: OptimizerState | None = None
        self._cached_bundle: HonestAMGBundle | None = None
        self._cached_sa_state: object | None = None
        self._iter_in_frame: int = 0
        self._max_step_cap: float = float(self.cfg.step_cap_smooth)

    def configure_step_cap(self, max_step: float) -> None:
        """Set per-iteration max displacement cap (e.g. `0.5 * dat_gamma * query_radius` on DAT scenes)."""
        if max_step > 0.0:
            self._max_step_cap = float(max_step)

    def build_graph(
        self,
        edges: torch.Tensor,
        num_nodes: int,
        *,
        vertex_stiffness: torch.Tensor | None = None,
    ) -> MultigridMeshGraph:
        raw = build_foundation_graph(
            edges,
            num_nodes,
            multigrid=True,
            coarse_levels=2,
            coarsen_mode="stiffness_twin_amg",
            target_coarsen_ratio=10.0,
            vertex_stiffness=vertex_stiffness,
            amg_ratio_threshold=10.0,
        )
        assert isinstance(raw, MultigridMeshGraph)
        return raw

    def initial_history(self, positions: torch.Tensor) -> History:
        pos0 = positions[0].detach().clone()
        n_nodes = int(pos0.shape[0])
        dev = pos0.device
        self._rest_positions = pos0
        self._sa_cache = SAAMGStateCache(max_entries=16)
        self._opt_state = OptimizerState.zeros(n_nodes, self.latent_dim, dev)
        self._cached_bundle = None
        self._cached_sa_state = None
        self._iter_in_frame = 0
        zeros = torch.zeros_like(positions)
        log_scale = torch.zeros((positions.shape[0], n_nodes, 1), dtype=positions.dtype, device=dev)
        return History(
            last_gradient=zeros,
            last_update=zeros,
            log_scale=log_scale,
            latent=self._opt_state.latent[None].clone(),
            positions=positions.detach().clone(),
        )

    def on_new_frame(self, positions: torch.Tensor | None = None) -> None:
        del positions
        self._iter_in_frame = 0
        self._cached_bundle = None
        if self._opt_state is not None:
            self._opt_state.on_new_frame(keep_latent=False)
        for st in self._sa_cache._by_graph.values():
            st.step_in_frame.zero_()
            st.contact_cooldown.zero_()

    def _vertex_degree(self, graph: MultigridMeshGraph, dev: torch.device) -> torch.Tensor:
        gid = id(graph)
        if self._deg_cache is not None and self._deg_cache[0] == gid and self._deg_cache[1].device == dev:
            return self._deg_cache[1]
        deg = (graph.row_ptr[1:] - graph.row_ptr[:-1]).to(device=dev, dtype=torch.float32)
        self._deg_cache = (gid, deg)
        return deg

    @staticmethod
    def _cap_step(dx: torch.Tensor, cap: float) -> torch.Tensor:
        if cap <= 0.0:
            return dx
        peak = float(dx.detach().norm(dim=-1).amax().item())
        if peak > cap and peak > 1e-18:
            return dx * (cap / peak)
        return dx

    @torch.no_grad()
    def forward(
        self,
        gradient: torch.Tensor,
        history: History,
        pinned: torch.Tensor,
        graph: MultigridMeshGraph,
        *,
        positions: torch.Tensor | None = None,
        hessian6: torch.Tensor | None = None,
        inertia_diag: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, History]:
        cfg = self.cfg
        g32 = gradient[0].detach()
        dev = g32.device
        n_nodes = int(g32.shape[0])
        pin_b = pinned.to(device=dev, dtype=torch.bool)
        pin_m = pin_b[:, None]
        free = ~pin_b

        if self._opt_state is None or int(self._opt_state.latent.shape[0]) != n_nodes:
            self._opt_state = OptimizerState.zeros(n_nodes, self.latent_dim, dev)
        opt = self._opt_state

        cand = positions.detach() if positions is not None else (
            history.positions[0].detach() if history.positions is not None else torch.zeros_like(g32)
        )
        if self._rest_positions is None or int(self._rest_positions.shape[0]) != n_nodes:
            self._rest_positions = cand.clone()

        if hessian6 is None:
            h6_f32 = torch.zeros((n_nodes, 6), dtype=torch.float32, device=dev)
            h6_f32[:, :3] = 1.0
        else:
            h6_f32 = hessian6.detach().float()
        inert = (
            torch.ones((n_nodes,), dtype=torch.float32, device=dev)
            if inertia_diag is None
            else inertia_diag.detach().float()
        )

        g_f64 = g32.double().masked_fill(pin_m, 0.0)
        if not bool(torch.isfinite(g_f64).all()):
            zero_upd = torch.zeros_like(gradient)
            return zero_upd, history

        # Record secant pair from previous iteration's ACTUAL (post-DAT) step
        if self._iter_in_frame > 0 and opt.has_prev_grad:
            s_prev = history.last_update[0].detach().double().masked_fill(pin_m, 0.0)
            if float(s_prev.norm().item()) > 1e-14:
                y_prev = g_f64 - opt.last_grad
                SurrogateAnchoredSecantOp.append_pair(
                    opt.secant_s, opt.secant_y, s_prev, y_prev, pin_b, max_mem=cfg.secant_mem,
                )

        use_fused = bool(cfg.use_fused_kernels and dev.type == "cuda")
        metric = build_local_metric_f64(
            h6_f32,
            inert,
            pinned=pin_b,
            reg_rel=cfg.metric_reg_rel,
            eps=cfg.metric_eps,
            use_fused=use_fused,
        )

        extreme_cond = False
        if bool(free.any()):
            h_tr_f = metric.h_trace[free].clamp_min(1e-12)
            stiff_ratio = float((h_tr_f.amax() / h_tr_f.amin().clamp_min(1e-12)).item())
            extreme_cond = stiff_ratio > float(cfg.extreme_cond_thresh)

        sa_state = self._sa_cache.get_or_build(
            graph,
            self._rest_positions,
            h6_f32,
            inert,
            max_coarse=16,
            is_cold_start=False,
        )
        sa_state.step_in_frame.fill_(self._iter_in_frame)

        need_amg = (
            self._cached_bundle is None
            or (self._iter_in_frame % self.amg_refresh_interval == 0)
        )
        if need_amg:
            amg_bundle = build_honest_amg_bundle(h6_f32, inert, pin_b, sa_state, cand, contact_pack=None)
            self._cached_bundle = amg_bundle
        else:
            amg_bundle = self._cached_bundle
            assert amg_bundle is not None

        deg = self._vertex_degree(graph, dev)
        proposal = self.model.forward(
            g_f64,
            metric,
            inert,
            sa_state.k_rest_tr,
            graph,
            pin_b,
            deg,
            opt,
            amg_bundle,
            live_positions=cand,
            hessian6=h6_f32,
        )
        omega_v = proposal.omega_v if self.model.use_learned_vcycle else None
        s_c = proposal.s_c if self.model.use_learned_vcycle else None
        p_vcycle = apply_learned_spd_vcycle(amg_bundle, -g_f64, omega_v=omega_v, s_c=s_c)

        secant_op = SurrogateAnchoredSecantOp(max_mem=cfg.secant_mem)
        if extreme_cond:
            secant_op.prepare_iter([], [], solver=amg_bundle.solver)
            sub_out = solve_subspace_2d_num(
                p_vcycle, opt.last_step, g_f64, pin_b, secant_op, reg_eps=cfg.subspace_reg_eps,
            )
        else:
            secant_op.prepare_iter(opt.secant_s, opt.secant_y, solver=amg_bundle.solver)
            sub_out = solve_subspace_4d_anchored(
                proposal.z_fine,
                proposal.z_coarse,
                p_vcycle,
                opt.last_step,
                g_f64,
                pin_b,
                secant_op,
                w_d=cfg.w_d_eval,
                w_c=cfg.w_c_eval,
                reg_eps=cfg.subspace_reg_eps,
                compute_critics=False,
                use_fused=use_fused,
            )

        dx_f64 = sub_out.p_f64.masked_fill(pin_m, 0.0)
        # Strict descent & finite safeguard
        if (not bool(torch.isfinite(dx_f64).all())) or float((dx_f64 * g_f64).sum().item()) >= 0.0:
            dx_f64 = p_vcycle.masked_fill(pin_m, 0.0)
        dx_f64 = self._cap_step(dx_f64, self._max_step_cap).masked_fill(pin_m, 0.0)

        opt.last_grad = g_f64.detach()
        opt.last_step = dx_f64.detach()
        opt.has_prev_grad = True
        opt.latent = proposal.next_latent.detach()
        self._iter_in_frame += 1

        upd = dx_f64.to(dtype=g32.dtype)[None]
        next_hist = History(
            last_gradient=gradient.detach(),
            last_update=upd,
            log_scale=history.log_scale,
            latent=opt.latent[None],
            positions=cand[None],
        )
        return upd, next_hist


__all__ = ["NPCOv2OptimizerAdapter"]
