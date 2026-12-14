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
from ..nn.dynamic_contact_amg import DynamicContactPack, extract_joint_body_cloth_contact_pack
from ..nn.sa_amg import SAAMGStateCache
from ..state import History
from .config import NPCOv2Config
from .kernels import (
    LocalMetricWorkspace,
    Secant4DFusedWorkspace,
    build_local_metric_f64_fused,
    solve_subspace_4d_fused,
)
from .metric import build_local_metric_f64
from .network import NPCOv2Net, clip_proposals_to_vcycle
from .oracle import adaptive_max_coarse
from .state import OptimizerState
from .subspace import SurrogateAnchoredSecantOp, solve_subspace_2d_num, solve_subspace_4d_anchored
from .vcycle import HonestAMGBundle, apply_learned_spd_vcycle, build_honest_amg_bundle


class _CapturedCoreGraph:
    """Static-shape CUDA Graph capturing metric + GNN + learned V-cycle + B0@V + B0-4D subspace."""

    def __init__(
        self,
        model: NPCOv2Net,
        cfg: NPCOv2Config,
        graph: MultigridMeshGraph,
        amg_bundle: HonestAMGBundle,
        k_rest_tr: torch.Tensor,
        pin_b: torch.Tensor,
        pin_u8: torch.Tensor,
        free_idx: torch.Tensor,
        deg: torch.Tensor,
        n_nodes: int,
        latent_dim: int,
        device: torch.device,
    ) -> None:
        self.device = device
        self.n_nodes = n_nodes
        self.g_buf = torch.zeros((n_nodes, 3), dtype=torch.float64, device=device)
        self.h6_buf = torch.zeros((n_nodes, 6), dtype=torch.float32, device=device)
        self.h6_buf[:, :3] = 1.0
        self.inert_buf = torch.ones((n_nodes,), dtype=torch.float32, device=device)
        self.last_grad_buf = torch.zeros((n_nodes, 3), dtype=torch.float64, device=device)
        self.last_step_buf = torch.zeros((n_nodes, 3), dtype=torch.float64, device=device)
        self.latent_buf = torch.zeros((n_nodes, latent_dim), dtype=torch.float32, device=device)

        self.metric_ws = LocalMetricWorkspace.alloc(n_nodes, device)
        self.sec4_ws = Secant4DFusedWorkspace.alloc(n_nodes, device)
        pin_m = pin_b[:, None]
        opt_view = OptimizerState(
            latent=self.latent_buf,
            last_grad=self.last_grad_buf,
            last_step=self.last_step_buf,
            has_prev_grad=False,
        )

        w_d_eff = float(cfg.w_d_eval) if float(cfg.w_d_eval) > 0.0 else 0.35
        w_c_eff = float(cfg.w_c_eval) if float(cfg.w_c_eval) > 0.0 else 0.15

        def _body() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            metric = build_local_metric_f64_fused(
                self.h6_buf,
                self.inert_buf,
                pinned=pin_b,
                reg_rel=cfg.metric_reg_rel,
                eps=cfg.metric_eps,
                workspace=self.metric_ws,
            )
            prop = model.forward(
                self.g_buf,
                metric,
                self.inert_buf,
                k_rest_tr,
                graph,
                pin_b,
                deg,
                opt_view,
                amg_bundle,
                free_idx=free_idx,
            )
            omega_v = prop.omega_v if model.use_learned_vcycle else None
            s_c = prop.s_c if model.use_learned_vcycle else None
            p_vc = apply_learned_spd_vcycle(amg_bundle, -self.g_buf, omega_v=omega_v, s_c=s_c)
            z_f, z_c = clip_proposals_to_vcycle(
                prop.z_fine, prop.z_coarse, p_vc, pin_b, clip_mult=cfg.proposal_vcycle_clip,
            )
            v_det = torch.stack(
                (
                    z_f,
                    z_c,
                    p_vc.masked_fill(pin_m, 0.0),
                    self.last_step_buf.masked_fill(pin_m, 0.0),
                ),
                dim=-1,
            ).contiguous()
            b0v = amg_bundle.solver.spmv_batched(v_det)
            p_b0, _ = solve_subspace_4d_fused(
                v_det,
                b0v,
                self.g_buf,
                pin_u8,
                w_d=w_d_eff,
                w_c=w_c_eff,
                reg_eps=cfg.subspace_reg_eps,
                workspace=self.sec4_ws,
            )
            return p_b0, p_vc, v_det, b0v, prop.next_latent

        # Warmup on a dedicated non-default stream before capture
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream), torch.no_grad():
            for _ in range(2):
                _body()
        torch.cuda.current_stream(device).wait_stream(stream)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream), torch.no_grad():
            out_p_b0, out_p_vc, out_v_det, out_b0v, out_next_lat = _body()
        self.out_p_b0 = out_p_b0
        self.out_p_vc = out_p_vc
        self.out_v_det = out_v_det
        self.out_b0v = out_b0v
        self.out_next_lat = out_next_lat

    @torch.no_grad()
    def run(
        self,
        g_f64: torch.Tensor,
        h6_f32: torch.Tensor,
        inert_f32: torch.Tensor,
        last_grad: torch.Tensor,
        last_step: torch.Tensor,
        latent: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        self.g_buf.copy_(g_f64)
        self.h6_buf.copy_(h6_f32)
        self.inert_buf.copy_(inert_f32)
        self.last_grad_buf.copy_(last_grad)
        self.last_step_buf.copy_(last_step)
        self.latent_buf.copy_(latent)
        self.graph.replay()
        return self.out_p_b0, self.out_p_vc, self.out_v_det, self.out_b0v, self.out_next_lat


class NPCOv2OptimizerAdapter(nn.Module):
    """Wraps a trained `NPCOv2Net` + `NPCOv2Config` behind `nedo.solver.Solver`'s network contract."""

    coarsen_mode: str = "stiffness_twin_amg"
    hessian_features: str = "block_diag"
    geom_features: bool = True
    multigrid: bool = True
    supports_solver_cuda_graph: bool = False
    use_armijo_safeguard: bool = True
    use_joint_body_armijo: bool = False
    joint_body_step_scale: float = 0.5
    joint_body_vertex_cap: float = 0.020
    use_friction_majorizer: bool = True

    def __init__(
        self,
        model: NPCOv2Net,
        cfg: NPCOv2Config | None = None,
        *,
        amg_refresh_interval: int = 15,
        amg_frame_refresh: int = 1,
        use_cuda_graph: bool = True,
    ) -> None:
        super().__init__()
        self.model = model
        self.cfg = cfg if cfg is not None else NPCOv2Config()
        self.amg_refresh_interval = max(1, int(amg_refresh_interval))
        self.amg_frame_refresh = max(1, int(amg_frame_refresh))
        self.use_cuda_graph = bool(use_cuda_graph)
        self.latent_dim = int(model.latent_dim)

        self._sa_cache = SAAMGStateCache(max_entries=16)
        self._rest_positions: torch.Tensor | None = None
        self._rest_h6: torch.Tensor | None = None
        self._rest_inertia: torch.Tensor | None = None
        self._deg_cache: tuple[int, torch.Tensor] | None = None
        self._pin_cache: tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, bool] | None = None
        self._opt_state: OptimizerState | None = None
        self._secant_b0s: list[torch.Tensor] = []
        self._cached_bundle: HonestAMGBundle | None = None
        self._contact_pack: DynamicContactPack | None = None
        self._cached_extreme_cond: bool = False
        self._core_graph: _CapturedCoreGraph | None = None
        self._core_graph_failed: bool = False
        self._sec4_ws: Secant4DFusedWorkspace | None = None
        self._frame_count: int = 0
        self._iter_in_frame: int = 0
        self._max_step_cap: float = float(self.cfg.step_cap_smooth)
        self._explicit_step_cap: bool = False
        self._joint_body_mode: bool = False

    def configure_joint_body_mode(self, enabled: bool = True) -> None:
        """Enable coupled ``JointBody`` stepping mode (uses per-vertex clamping instead of global shrink)."""
        self._joint_body_mode = bool(enabled)

    def configure_step_cap(self, max_step: float) -> None:
        """Set per-iteration max displacement cap (e.g. `max(0.01, 2 * dat_gamma * query_radius)`)."""
        if max_step > 0.0:
            self._max_step_cap = float(max_step)
            self._explicit_step_cap = True

    def configure_rest_hessian(
        self,
        rest_positions: torch.Tensor,
        h6_rest: torch.Tensor,
        inertia_rest: torch.Tensor,
    ) -> None:
        """Register pure contact-free elastic rest Hessian for SA-AMG `k_rest_tr` separation."""
        self._rest_positions = rest_positions.detach().clone()
        self._rest_h6 = h6_rest.detach().float().clone()
        self._rest_inertia = inertia_rest.detach().float().clone()
        self._sa_cache = SAAMGStateCache(max_entries=16)
        self._cached_bundle = None
        self._core_graph = None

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
        if self._rest_positions is None or int(self._rest_positions.shape[0]) != n_nodes:
            self._rest_positions = pos0
        if not self._explicit_step_cap:
            bbox_diag = float((pos0.amax(dim=0) - pos0.amin(dim=0)).norm().item())
            self._max_step_cap = min(0.25, max(float(self.cfg.step_cap_smooth), 0.25 * bbox_diag))
        self._sa_cache = SAAMGStateCache(max_entries=16)
        self._opt_state = OptimizerState.zeros(n_nodes, self.latent_dim, dev)
        self._secant_b0s = []
        self._cached_bundle = None
        self._contact_pack = None
        self._cached_extreme_cond = False
        self._core_graph = None
        self._core_graph_failed = False
        self._sec4_ws = Secant4DFusedWorkspace.alloc(n_nodes, dev) if dev.type == "cuda" else None
        self._pin_cache = None
        self._frame_count = 0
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

    def invalidate_amg(self) -> None:
        """Force fresh AMG bundle & clear stale secant pairs after moving-body/contact topology shift."""
        self._cached_bundle = None
        self._contact_pack = None
        self._core_graph = None
        self._secant_b0s = []
        if self._opt_state is not None:
            self._opt_state.secant_s.clear()
            self._opt_state.secant_y.clear()
            self._opt_state.has_prev_grad = False

    def needs_contact_pack_refresh(self) -> bool:
        """Whether the upcoming ``forward`` call will rebuild the SA-AMG bundle."""
        return (
            self._cached_bundle is None
            or (self._iter_in_frame > 0 and (self._iter_in_frame % self.amg_refresh_interval == 0))
        )

    def set_contact_pack(self, contact_pack: DynamicContactPack | None) -> None:
        """Register an exact multi-node dynamic contact pack for the next AMG bundle build."""
        self._contact_pack = contact_pack

    def refresh_joint_body_contact_pack(
        self,
        model: object,
        candidate: torch.Tensor,
        h6_total: torch.Tensor,
        cloth_pairs: object,
        previous_positions: torch.Tensor,
        *,
        stitch_energy: object | None = None,
        edge_epsilon: float = 1e-12,
        friction_majorizer: bool = False,
    ) -> None:
        """Rebuild exact cloth+stitch+external contact pack when the SA-AMG bundle is due for refresh."""
        if not self.needs_contact_pack_refresh():
            return
        self._contact_pack = extract_joint_body_cloth_contact_pack(
            model,
            candidate,
            h6_total,
            cloth_pairs,
            previous_positions,
            stitch_energy=stitch_energy,
            edge_epsilon=edge_epsilon,
            friction_majorizer=friction_majorizer,
        )

    def on_new_frame(self, positions: torch.Tensor | None = None) -> None:
        del positions
        self._iter_in_frame = 0
        self._frame_count += 1
        self._secant_b0s = []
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

    def _pinned_meta(
        self, pinned: torch.Tensor, dev: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
        pid = id(pinned)
        if self._pin_cache is not None and self._pin_cache[0] == pid and self._pin_cache[1].device == dev:
            _, pin_b, pin_u8, free_idx, has_free = self._pin_cache
            return pin_b, pin_u8, free_idx, has_free
        pin_b = pinned.to(device=dev, dtype=torch.bool)
        pin_u8 = pin_b.to(dtype=torch.uint8)
        free_idx = torch.nonzero(~pin_b, as_tuple=False).squeeze(-1)
        has_free = int(free_idx.numel()) > 0
        self._pin_cache = (pid, pin_b, pin_u8, free_idx, has_free)
        return pin_b, pin_u8, free_idx, has_free

    @staticmethod
    def _cap_step_tensor(dx: torch.Tensor, cap: float) -> torch.Tensor:
        if cap <= 0.0:
            return dx
        peak = dx.norm(dim=-1).amax().clamp_min(1e-18)
        scale = torch.clamp(cap / peak, max=1.0)
        return dx * scale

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
        pin_b, pin_u8, free_idx, has_free = self._pinned_meta(pinned, dev)
        pin_m = pin_b[:, None]

        if self._opt_state is None or int(self._opt_state.latent.shape[0]) != n_nodes:
            self._opt_state = OptimizerState.zeros(n_nodes, self.latent_dim, dev)
            self._secant_b0s = []
            self._cached_bundle = None
            self._core_graph = None
            self._sec4_ws = Secant4DFusedWorkspace.alloc(n_nodes, dev) if dev.type == "cuda" else None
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

        g_f64 = torch.nan_to_num(g32.double(), nan=0.0, posinf=0.0, neginf=0.0).masked_fill(pin_m, 0.0)

        rest_h6 = (
            self._rest_h6
            if (self._rest_h6 is not None and int(self._rest_h6.shape[0]) == n_nodes and self._rest_h6.device == dev)
            else h6_f32
        )
        rest_inert = (
            self._rest_inertia
            if (self._rest_inertia is not None and int(self._rest_inertia.shape[0]) == n_nodes and self._rest_inertia.device == dev)
            else inert
        )
        sa_state = self._sa_cache.get_or_build(
            graph,
            self._rest_positions,
            rest_h6,
            rest_inert,
            max_coarse=adaptive_max_coarse(n_nodes),
            is_cold_start=False,
        )
        sa_state.step_in_frame.fill_(self._iter_in_frame)

        # Cross-frame AMG reuse for large garment/tet meshes; per-frame refresh on tiny (<512) meshes
        frame_period = self.amg_frame_refresh if n_nodes >= 512 else 1
        need_amg = (
            self._cached_bundle is None
            or (self._iter_in_frame == 0 and (self._frame_count % frame_period == 0))
            or (self._iter_in_frame > 0 and (self._iter_in_frame % self.amg_refresh_interval == 0))
        )
        if need_amg:
            amg_bundle = build_honest_amg_bundle(
                h6_f32,
                inert,
                pin_b,
                sa_state,
                cand,
                contact_pack=self._contact_pack,
                contact_mult=cfg.amg_contact_mult,
            )
            self._cached_bundle = amg_bundle
            self._core_graph = None
            self._secant_b0s = []
            if has_free:
                h_tr_diag = (h6_f32[:, 0] + h6_f32[:, 1] + h6_f32[:, 2]).double().index_select(0, free_idx).clamp_min(1e-12)
                stiff_ratio = float((h_tr_diag.amax() / h_tr_diag.amin().clamp_min(1e-12)).item())
                self._cached_extreme_cond = stiff_ratio > float(cfg.extreme_cond_thresh)
            else:
                self._cached_extreme_cond = False
        else:
            amg_bundle = self._cached_bundle
            assert amg_bundle is not None

        # Record secant pair from previous iteration's ACTUAL (post-DAT) step & cache B_0 @ s_prev
        if self._iter_in_frame > 0 and opt.has_prev_grad and not self._cached_extreme_cond:
            s_prev = history.last_update[0].detach().double().masked_fill(pin_m, 0.0)
            y_prev = g_f64 - opt.last_grad
            appended = SurrogateAnchoredSecantOp.append_pair(
                opt.secant_s, opt.secant_y, s_prev, y_prev, pin_b, max_mem=cfg.secant_mem,
            )
            if appended:
                b0s = amg_bundle.solver.spmv_batched(opt.secant_s[-1].unsqueeze(-1)).squeeze(-1)
                self._secant_b0s.append(b0s)
                while len(self._secant_b0s) > len(opt.secant_s):
                    self._secant_b0s.pop(0)

        deg = self._vertex_degree(graph, dev)
        use_fused = bool(cfg.use_fused_kernels and dev.type == "cuda")
        used_graph = False

        if use_fused and self.use_cuda_graph and not self._core_graph_failed:
            if self._core_graph is None:
                try:
                    self._core_graph = _CapturedCoreGraph(
                        self.model,
                        cfg,
                        graph,
                        amg_bundle,
                        sa_state.k_rest_tr,
                        pin_b,
                        pin_u8,
                        free_idx,
                        deg,
                        n_nodes,
                        self.latent_dim,
                        dev,
                    )
                except RuntimeError:
                    self._core_graph = None
                    self._core_graph_failed = True
            if self._core_graph is not None:
                p_b0, p_vcycle, v_det, b0v, next_latent = self._core_graph.run(
                    g_f64, h6_f32, inert, opt.last_grad, opt.last_step, opt.latent,
                )
                used_graph = True

        if not used_graph:
            metric = build_local_metric_f64(
                h6_f32,
                inert,
                pinned=pin_b,
                reg_rel=cfg.metric_reg_rel,
                eps=cfg.metric_eps,
                use_fused=use_fused,
            )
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
                free_idx=free_idx,
            )
            omega_v = proposal.omega_v if self.model.use_learned_vcycle else None
            s_c = proposal.s_c if self.model.use_learned_vcycle else None
            p_vcycle = apply_learned_spd_vcycle(amg_bundle, -g_f64, omega_v=omega_v, s_c=s_c)
            z_f, z_c = clip_proposals_to_vcycle(
                proposal.z_fine, proposal.z_coarse, p_vcycle, pin_b, clip_mult=cfg.proposal_vcycle_clip,
            )
            next_latent = proposal.next_latent
            v_det = torch.stack(
                (
                    z_f,
                    z_c,
                    p_vcycle.masked_fill(pin_m, 0.0),
                    opt.last_step.masked_fill(pin_m, 0.0),
                ),
                dim=-1,
            ).contiguous()
            b0v = amg_bundle.solver.spmv_batched(v_det)
            p_b0 = None

        w_d_eff = float(cfg.w_d_eval) if float(cfg.w_d_eval) > 0.0 else 0.35
        w_c_eff = float(cfg.w_c_eval) if float(cfg.w_c_eval) > 0.0 else 0.15
        if self._cached_extreme_cond:
            secant_op = SurrogateAnchoredSecantOp(max_mem=cfg.secant_mem)
            secant_op.prepare_iter([], [], solver=amg_bundle.solver)
            sub_out = solve_subspace_2d_num(
                p_vcycle, opt.last_step, g_f64, pin_b, secant_op, reg_eps=cfg.subspace_reg_eps,
            )
            dx_f64 = sub_out.p_f64
        elif len(opt.secant_s) == 0 and p_b0 is not None:
            dx_f64 = p_b0
        elif use_fused and self._sec4_ws is not None:
            secant_op = SurrogateAnchoredSecantOp(max_mem=cfg.secant_mem)
            secant_op.prepare_iter(
                opt.secant_s,
                opt.secant_y,
                solver=amg_bundle.solver,
                b0s_list=self._secant_b0s if len(self._secant_b0s) == len(opt.secant_s) else None,
            )
            bv_det = secant_op.apply_batched(v_det, precomputed_b0v=b0v)
            dx_f64, _ = solve_subspace_4d_fused(
                v_det,
                bv_det,
                g_f64,
                pin_u8,
                w_d=w_d_eff,
                w_c=w_c_eff,
                reg_eps=cfg.subspace_reg_eps,
                workspace=self._sec4_ws,
            )
        else:
            secant_op = SurrogateAnchoredSecantOp(max_mem=cfg.secant_mem)
            secant_op.prepare_iter(
                opt.secant_s,
                opt.secant_y,
                solver=amg_bundle.solver,
                b0s_list=self._secant_b0s if len(self._secant_b0s) == len(opt.secant_s) else None,
            )
            sub_out = solve_subspace_4d_anchored(
                v_det[:, :, 0],
                v_det[:, :, 1],
                p_vcycle,
                opt.last_step,
                g_f64,
                pin_b,
                secant_op,
                w_d=w_d_eff,
                w_c=w_c_eff,
                reg_eps=cfg.subspace_reg_eps,
                compute_critics=False,
                use_fused=use_fused,
                return_coeffs_cpu=False,
                precomputed_b0v=b0v,
            )
            dx_f64 = sub_out.p_f64

        dx_f64 = dx_f64.masked_fill(pin_m, 0.0)
        # Zero-sync on-device strict descent & finite safeguard + step cap
        ok_step = torch.isfinite(dx_f64).all() & ((dx_f64 * g_f64).sum() < 0.0)
        dx_f64 = torch.where(ok_step, dx_f64, p_vcycle.masked_fill(pin_m, 0.0))
        if not self._joint_body_mode:
            dx_f64 = self._cap_step_tensor(dx_f64, self._max_step_cap).masked_fill(pin_m, 0.0)
        else:
            dx_f64 = dx_f64.masked_fill(pin_m, 0.0)

        opt.last_grad = g_f64.detach().clone()
        opt.last_step = dx_f64.detach().clone()
        opt.has_prev_grad = True
        opt.latent = next_latent.detach().clone()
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
