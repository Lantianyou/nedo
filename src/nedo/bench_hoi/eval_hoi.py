"""Quantitative Multi-Solver Evaluation Engine for the NeDO-HOI L2-MVP Guard Set."""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..bench_v2.protocols import eval_protocol_a
from ..bench_v2.solvers import (
    BenchSolver,
    BlockJacobiPCGSolver,
    DampedNewtonCCDSolver,
    DATDiagnostics,
    LearnedNeDOSolver,
    StepOutcome,
    _check_eps_reached,
    _DATTracker,
    _init_candidate,
    _sync,
)
from ..checkpoint import load_optimizer
from ..nn import build_graph as build_foundation_graph
from ..nn.dynamic_contact_amg import (
    DynamicContactNeuralRunner,
    DynamicContactPack,
    extract_abd_joint_contact_pack,
    extract_cloth_ipc_contact_pack,
    extract_surface_ipc_contact_pack,
    merge_contact_packs,
)
from ..state import History
from .certify import HOIRefCertificate, certify_hoi_scene
from .gates import (
    HOISceneEvalReport,
    aggregate_hoi_group_geomeans,
    evaluate_hoi_scene_gates,
)
from .physics_hoi import HOIBenchProblem
from .scenes_hoi import L2_MVP_SCENE_IDS, build_hoi_scene


class CheatingViscousGraspSolver:
    """Deliberately flawed solver that injects artificial anti-gravity/viscous freeze on the object.

    Used exclusively as an anti-cheating verification probe to prove that `hoi_canary_low_fric_slip`
    (L2-MVP #4 Negative Control Canary) reliably catches viscous/sticky cheating solvers on Stage-1.
    """

    def __init__(self, *, name: str = "canary_cheater_sticky_viscous") -> None:
        self.name = name
        self.is_learned = False
        self._inner = DampedNewtonCCDSolver(name="_inner_newton", cg_iters=16)

    def reset_scene(self, problem: Any) -> None:
        self._inner.reset_scene(problem)

    @torch.no_grad()
    def solve_step(
        self,
        problem: Any,
        x_curr: torch.Tensor,
        v_curr: torch.Tensor,
        body_curr: torch.Tensor | None,
        ctrl: Any,
        ctx: Any,
        *,
        K: int,
        wall_budget_ms: float | None = None,
        target_eps: float | None = None,
        e_init_ref: float | None = None,
        e_star_ref: float | None = None,
    ) -> StepOutcome:
        out = self._inner.solve_step(
            problem, x_curr, v_curr, body_curr, ctrl, ctx,
            K=K, wall_budget_ms=wall_budget_ms,
            target_eps=target_eps, e_init_ref=e_init_ref, e_star_ref=e_star_ref,
        )
        # Cheat: rigidly glue object COM vertical motion to follow the average jaw y-motion!
        if isinstance(problem, HOIBenchProblem) and problem.n_bodies >= 3:
            pos = out.positions.clone()
            ob = problem.object_body_id
            jaw_dy = 0.5 * ((pos[4 * 1, 1] - x_curr[4 * 1, 1]) + (pos[4 * 2, 1] - x_curr[4 * 2, 1]))
            obj_dy = pos[4 * ob, 1] - x_curr[4 * ob, 1]
            if float(jaw_dy.item()) > float(obj_dy.item()):
                delta_y = jaw_dy - obj_dy
                pos[4 * ob : 4 * ob + 4, 1] += delta_y
            return StepOutcome(
                positions=pos,
                body_positions=out.body_positions,
                exploded=out.exploded,
                iters_run=out.iters_run,
                wall_ms=out.wall_ms,
                time_to_eps_ms=out.time_to_eps_ms,
                dat_diag=out.dat_diag,
            )
        return out


class _ZeroSyncDATTracker(_DATTracker):
    """Zero-per-iter-host-sync DAT tracker computing exact DATDiagnostics at finalize()."""

    def __init__(self, free_mask: torch.Tensor) -> None:
        self.free = free_mask
        dev = free_mask.device
        self._n_free_t = free_mask.to(dtype=torch.float64).sum().clamp_min(1.0)
        self._clip_sum = torch.zeros((), dtype=torch.float64, device=dev)
        self._waste_n_sq = torch.zeros((), dtype=torch.float64, device=dev)
        self._waste_t_sq = torch.zeros((), dtype=torch.float64, device=dev)
        self._prop_sq = torch.zeros((), dtype=torch.float64, device=dev)
        self._iters = 0
        self.delta_e_posts: list[float] = []
        self.refreshes = 0

    def record(
        self,
        x_before: torch.Tensor,
        x_proposed: torch.Tensor,
        x_projected: torch.Tensor,
        clipped_mask: torch.Tensor,
        contact_normals: torch.Tensor,
        needs_refresh: bool,
        e_before: float,
        e_after: float,
    ) -> None:
        f = self.free
        self._clip_sum.add_(clipped_mask[f].to(dtype=torch.float64).sum() / self._n_free_t)
        dx_prop = (x_proposed - x_before)[f].double()
        waste = (x_proposed - x_projected)[f].double()
        nrm = contact_normals[f].double()
        n_len = nrm.norm(dim=-1, keepdim=True)
        n_hat = torch.where(n_len > 1e-8, nrm / n_len.clamp_min(1e-8), torch.zeros_like(nrm))
        w_n = (waste * n_hat).sum(dim=-1, keepdim=True) * n_hat
        w_t = waste - w_n
        self._waste_n_sq.add_((w_n * w_n).sum())
        self._waste_t_sq.add_((w_t * w_t).sum())
        self._prop_sq.add_((dx_prop * dx_prop).sum())
        self._iters += 1
        if math.isfinite(e_before) and math.isfinite(e_after):
            self.delta_e_posts.append(e_before - e_after)
        if needs_refresh:
            self.refreshes += 1

    def finalize(self) -> DATDiagnostics:
        vals = torch.stack((self._clip_sum, self._waste_n_sq, self._waste_t_sq, self._prop_sq)).cpu().tolist()
        clip_sum, wn2, wt2, prop2 = float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3])
        denom = math.sqrt(max(prop2, 0.0)) + 1e-12
        return DATDiagnostics(
            clip_frac=clip_sum / max(1, self._iters),
            waste_norm_ratio_normal=math.sqrt(max(wn2, 0.0)) / denom,
            waste_norm_ratio_tangent=math.sqrt(max(wt2, 0.0)) / denom,
            delta_e_post_mean=float(sum(self.delta_e_posts) / max(1, len(self.delta_e_posts))),
            dat_refreshes=self.refreshes,
        )


def _extract_problem_contact_pack(
    problem: Any,
    x_cand: torch.Tensor,
    x_prev: torch.Tensor,
    ctx: Any,
) -> DynamicContactPack | None:
    """Extract live dynamic contact stencils + 12x12/24x24 ABD blocks from any supported HOI/IPC problem."""
    pack: DynamicContactPack | None = None
    if hasattr(problem, "extract_dynamic_contact_pack"):
        pack = problem.extract_dynamic_contact_pack(x_cand, x_prev, ctx)
    else:
        sys = getattr(problem, "system", None)
        if sys is not None and getattr(sys, "surface_ipc_engine", None) is not None:
            pack = extract_surface_ipc_contact_pack(
                sys.surface_ipc_engine,
                x_cand,
                x_prev,
                abd_contact_h12=getattr(sys, "last_abd_contact_hess12", None),
                include_abd_h12=True,
            )
        elif hasattr(problem, "model") and getattr(ctx, "cloth_snapshot", None) is not None:
            pack = extract_cloth_ipc_contact_pack(problem, x_cand, x_prev, ctx)

    # For unified CoupledSystem scenes with articulated ABD joints/limits/servos, merge their exact
    # stencils and coupled 12x12/24x24 PSD Hessians so ABD frame extraction & coarse/fine SA-AMG stay exact.
    sys = getattr(problem, "system", None)
    if sys is not None and getattr(sys, "abd", None) is not None and getattr(sys.abd, "joints", ()):
        abd_slice = sys.slices["abd"].sl
        joint_pack = extract_abd_joint_contact_pack(
            sys.abd,
            x_cand[abd_slice],
            node_offset=int(abd_slice.start or 0),
        )
        pack = merge_contact_packs(pack, joint_pack)
    return pack


class _HOICudaGraphExecutor:
    """Zero-host-sync single-iteration CUDA Graph executor for DynamicContactLearnedNeDOSolver on HOIBenchProblem.

    Captures the complete inner HOI iteration:
      1. Single-pass fused float64 Warp eval + fixed-slot DynamicContactPack + lagged friction cache
      2. DynamicContactNeuralRunner (MultigridOptimizer GNN + Krylov + fused DynamicContactSAAMG)
      3. Zero-sync GPU DAT projection + parallel 7-alpha fixed-lag Armijo line search
      4. In-place static History buffer update
    """

    def __init__(
        self,
        problem: Any,
        engine: Any,
        runner: DynamicContactNeuralRunner,
        graph: Any,
        history0: History,
        rest_positions: torch.Tensor,
        *,
        use_hess: bool,
        use_line_search: bool,
        max_log_scale: float | None,
    ) -> None:
        self.problem = problem
        self.engine = engine
        self.runner = runner
        self.mesh_graph = graph
        self.device = problem.device
        self.pinned = problem.pinned.to(device=self.device, dtype=torch.bool).contiguous()
        self.inertia_diag = problem.inertia_diag.to(device=self.device).contiguous()
        self.use_hess = bool(use_hess)
        self.use_line_search = bool(use_line_search)
        self.max_log_scale = max_log_scale

        n = int(problem.num_nodes)
        t0 = problem.control_at(0).body_next
        assert t0 is not None
        t_dim = int(t0.numel())

        # Static frame & iteration I/O buffers
        self.cand = torch.zeros((n, 3), dtype=torch.float32, device=self.device)
        self.cand_next = torch.zeros((n, 3), dtype=torch.float32, device=self.device)
        self.x_prop = torch.zeros((n, 3), dtype=torch.float32, device=self.device)
        self.last_upd_next = torch.zeros((1, n, 3), dtype=torch.float32, device=self.device)
        self.i64 = torch.zeros((n, 3), dtype=torch.float64, device=self.device)
        self.c64 = torch.zeros((n, 3), dtype=torch.float64, device=self.device)
        self.targets64 = torch.zeros((t_dim,), dtype=torch.float64, device=self.device)
        self.static_cpack = engine.build_static_contact_pack()

        # Static History buffers (mutated in-place inside CUDA graph!)
        self.h_last_grad = history0.last_gradient.detach().clone().contiguous()
        self.h_last_upd = history0.last_update.detach().clone().contiguous()
        self.h_log_scale = history0.log_scale.detach().clone().contiguous()
        self.h_latent = None if history0.latent is None else history0.latent.detach().clone().contiguous()
        self.h_positions = rest_positions.detach().clone().contiguous()
        self.h_evec_init = None if history0.evec_init is None else history0.evec_init.detach().clone().contiguous()
        self.h_evec_prev = None if history0.evec_prev is None else history0.evec_prev.detach().clone().contiguous()
        self.h_evec_valid = None if history0.evec_valid is None else history0.evec_valid.detach().clone().contiguous()
        self.h_ext_force_seen = (
            None if history0.ext_force_seen is None else history0.ext_force_seen.detach().clone().contiguous()
        )
        self.h_krylov_s = None if history0.krylov_s is None else history0.krylov_s.detach().clone().contiguous()
        self.h_krylov_y = None if history0.krylov_y is None else history0.krylov_y.detach().clone().contiguous()
        self.h_krylov_valid = (
            None if history0.krylov_valid is None else history0.krylov_valid.detach().clone().contiguous()
        )
        self.h_krylov_ptr = None if history0.krylov_ptr is None else history0.krylov_ptr.detach().clone().contiguous()

        self.static_history = History(
            self.h_last_grad,
            self.h_last_upd,
            self.h_log_scale,
            self.h_latent,
            positions=self.h_positions,
            evec_init=self.h_evec_init,
            evec_prev=self.h_evec_prev,
            evec_valid=self.h_evec_valid,
            ext_force_seen=self.h_ext_force_seen,
            krylov_s=self.h_krylov_s,
            krylov_y=self.h_krylov_y,
            krylov_valid=self.h_krylov_valid,
            krylov_ptr=self.h_krylov_ptr,
        )

        # Initialize static inputs to rest pose and warm up SAAMGStateCache eagerly (cold start)
        self.cand.copy_(problem.initial_positions.float())
        self.i64.copy_(problem.initial_positions.double())
        self.c64.copy_(problem.initial_positions.double())
        self.targets64.copy_(t0.to(device=self.device, dtype=torch.float64))

        snap_hist = self._snapshot_history()
        # 1 eager cold-start call populates SAAMGStateCache (ExactCliqueTopology & k_rest_tr)
        self._run_one_iter()
        cache_entry = next(iter(self.runner._cache._by_graph.values()), None)
        snap_step = None if cache_entry is None else cache_entry.step_in_frame.clone()
        snap_cd = None if cache_entry is None else cache_entry.contact_cooldown.clone()
        snap_ax = None if cache_entry is None else cache_entry.prev_axes.clone()

        # Capture 1 full HOI iteration into a single CUDA Graph on a side stream
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(2):
                self._run_one_iter()
        torch.cuda.current_stream(self.device).wait_stream(stream)

        self.cuda_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.cuda_graph, stream=stream):
            self._run_one_iter()
        torch.cuda.current_stream(self.device).wait_stream(stream)

        # Restore clean initial state after warmup + capture
        self._restore_history(snap_hist)
        if cache_entry is not None and snap_step is not None and snap_cd is not None and snap_ax is not None:
            cache_entry.step_in_frame.zero_()
            cache_entry.contact_cooldown.zero_()
            cache_entry.prev_axes.copy_(snap_ax)

    def _snapshot_history(self) -> tuple[Any, ...]:
        return (
            self.h_last_grad.clone(),
            self.h_last_upd.clone(),
            self.h_log_scale.clone(),
            None if self.h_latent is None else self.h_latent.clone(),
            None if self.h_evec_init is None else self.h_evec_init.clone(),
            None if self.h_evec_prev is None else self.h_evec_prev.clone(),
            None if self.h_evec_valid is None else self.h_evec_valid.clone(),
            None if self.h_ext_force_seen is None else self.h_ext_force_seen.clone(),
            None if self.h_krylov_s is None else self.h_krylov_s.clone(),
            None if self.h_krylov_y is None else self.h_krylov_y.clone(),
            None if self.h_krylov_valid is None else self.h_krylov_valid.clone(),
            None if self.h_krylov_ptr is None else self.h_krylov_ptr.clone(),
        )

    def _restore_history(self, snap: tuple[Any, ...]) -> None:
        (lg, lu, ls, lat, ei, ep, ev, ext, ks, ky, kv, kp) = snap
        self.h_last_grad.copy_(lg)
        self.h_last_upd.copy_(lu)
        self.h_log_scale.copy_(ls)
        if self.h_latent is not None and lat is not None:
            self.h_latent.copy_(lat)
        if self.h_evec_init is not None and ei is not None:
            self.h_evec_init.copy_(ei)
        if self.h_evec_prev is not None and ep is not None:
            self.h_evec_prev.copy_(ep)
        if self.h_evec_valid is not None and ev is not None:
            self.h_evec_valid.copy_(ev)
        if self.h_ext_force_seen is not None and ext is not None:
            self.h_ext_force_seen.copy_(ext)
        if self.h_krylov_s is not None and ks is not None:
            self.h_krylov_s.copy_(ks)
        if self.h_krylov_y is not None and ky is not None:
            self.h_krylov_y.copy_(ky)
        if self.h_krylov_valid is not None and kv is not None:
            self.h_krylov_valid.copy_(kv)
        if self.h_krylov_ptr is not None and kp is not None:
            self.h_krylov_ptr.copy_(kp)

    def _run_one_iter(self) -> None:
        _e64, _g64, _h6_64, grad32, h6_32 = self.engine.eval_and_pack(
            self.cand, self.i64, self.c64, self.targets64
        )
        upd, next_hist = self.runner(
            gradient=grad32[None],
            history=self.static_history,
            pinned=self.pinned,
            graph=self.mesh_graph,
            hessian6=h6_32 if self.use_hess else None,
            inertia_diag=self.inertia_diag if self.use_hess else None,
            positions=self.cand,
            contact_pack=self.static_cpack,
        )
        dx = upd[0].masked_fill(self.pinned[:, None], 0.0)
        self.x_prop.copy_(self.cand + dx)
        self.engine.project_dat_and_armijo_into(
            self.cand,
            self.x_prop,
            self.i64,
            self.c64,
            self.targets64,
            self.cand_next,
            self.last_upd_next,
            use_line_search=self.use_line_search,
        )
        self.cand.copy_(self.cand_next)
        self.h_last_grad.copy_(next_hist.last_gradient)
        self.h_last_upd.copy_(self.last_upd_next)
        if self.max_log_scale is None:
            self.h_log_scale.copy_(next_hist.log_scale)
        else:
            self.h_log_scale.copy_(next_hist.log_scale.clamp_max(self.max_log_scale))
        if self.h_latent is not None and next_hist.latent is not None:
            self.h_latent.copy_(next_hist.latent)
        if self.h_evec_init is not None and next_hist.evec_init is not None:
            self.h_evec_init.copy_(next_hist.evec_init)
        if self.h_evec_prev is not None and next_hist.evec_prev is not None:
            self.h_evec_prev.copy_(next_hist.evec_prev)
        if self.h_evec_valid is not None and next_hist.evec_valid is not None:
            self.h_evec_valid.copy_(next_hist.evec_valid)
        if self.h_ext_force_seen is not None and next_hist.ext_force_seen is not None:
            self.h_ext_force_seen.copy_(next_hist.ext_force_seen)
        if self.h_krylov_s is not None and next_hist.krylov_s is not None:
            self.h_krylov_s.copy_(next_hist.krylov_s)
        if self.h_krylov_y is not None and next_hist.krylov_y is not None:
            self.h_krylov_y.copy_(next_hist.krylov_y)
        if self.h_krylov_valid is not None and next_hist.krylov_valid is not None:
            self.h_krylov_valid.copy_(next_hist.krylov_valid)
        if self.h_krylov_ptr is not None and next_hist.krylov_ptr is not None:
            self.h_krylov_ptr.copy_(next_hist.krylov_ptr)

    def reset_frame_secants(self) -> None:
        self.h_last_grad.zero_()
        self.h_last_upd.zero_()
        if self.h_krylov_s is not None:
            self.h_krylov_s.zero_()
        if self.h_krylov_y is not None:
            self.h_krylov_y.zero_()
        if self.h_krylov_valid is not None:
            self.h_krylov_valid.zero_()
        if self.h_krylov_ptr is not None:
            self.h_krylov_ptr.zero_()
        for bb in getattr(self.runner, "_v2_backbones", {}).values():
            bb.g_raw.zero_()

    def run_frame(
        self,
        x_c: torch.Tensor,
        inertial: torch.Tensor,
        targets: torch.Tensor,
        K: int,
    ) -> torch.Tensor:
        self.reset_frame_secants()
        self.c64.copy_(x_c)
        self.i64.copy_(inertial)
        self.targets64.copy_(targets)
        # Zero-sync initial candidate DAT projection
        self.engine.project_dat_into(x_c, inertial.float(), self.cand, compute_slope=False)
        for _ in range(K):
            self.cuda_graph.replay()
        return self.cand


class DynamicContactLearnedNeDOSolver:
    """Production dynamic-contact SA-AMG + MultigridOptimizer adapter for two-way rigid-soft HOI.

    Implements the ``BenchSolver`` protocol (``reset_scene``, ``solve_step``) by wrapping any
    ``MultigridOptimizer`` checkpoint with :class:`DynamicContactNeuralRunner` and live
    :class:`DynamicContactPack` extraction (two-way contact stencils + 12x12 ABD contact/servo
    Hessians + O(3)-equivariant neural residual update + anti-lock DAT + monotone safeguard).
    """

    def __init__(
        self,
        network: Any,
        device: torch.device,
        *,
        name: str = "learned_nedo_dynamic_contact",
        n_cg: int = 12,
        init_step: float = 0.65,
        enable_stiff_contact_reagg: bool = True,
        reagg_strength_thresh: float = 0.25,
        use_line_search: bool = True,
        max_ls_steps: int = 6,
        use_cuda_graph: bool = True,
        early_exit_dx_mm: float | None = None,
        early_exit_min_iters: int = 3,
    ) -> None:
        self.name = name
        self.is_learned = True
        self.network = network
        self.device = torch.device(device)
        self.n_cg = int(n_cg)
        self.init_step = float(init_step)
        self.enable_stiff_contact_reagg = bool(enable_stiff_contact_reagg)
        self.reagg_strength_thresh = float(reagg_strength_thresh)
        self.use_line_search = bool(use_line_search)
        self.max_ls_steps = int(max_ls_steps)
        self.use_cuda_graph = bool(use_cuda_graph)
        self.early_exit_dx_mm = None if early_exit_dx_mm is None else float(early_exit_dx_mm)
        self.early_exit_min_iters = int(early_exit_min_iters)
        self.use_hess = getattr(network, "hessian_features", "none") != "none"
        self.graph: Any = None
        self.runner: DynamicContactNeuralRunner | None = None
        self.history: History | None = None
        self._rest_positions: torch.Tensor | None = None
        self._max_log_scale: float | None = None
        self._graph_exec: _HOICudaGraphExecutor | None = None

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str | Path,
        device: torch.device | str = "cuda",
        *,
        name: str | None = None,
        n_cg: int = 12,
        init_step: float = 0.65,
        enable_stiff_contact_reagg: bool = True,
        reagg_strength_thresh: float = 0.25,
        use_line_search: bool = True,
    ) -> DynamicContactLearnedNeDOSolver:
        dev = torch.device(device)
        net = load_optimizer(str(ckpt_path), dev)
        net.eval()
        label = name if name is not None else f"{Path(ckpt_path).stem}_dyn"
        return cls(
            net,
            dev,
            name=label,
            n_cg=n_cg,
            init_step=init_step,
            enable_stiff_contact_reagg=enable_stiff_contact_reagg,
            reagg_strength_thresh=reagg_strength_thresh,
            use_line_search=use_line_search,
        )

    @torch.no_grad()
    def reset_scene(self, problem: Any) -> None:
        ctx0 = problem.prepare_step(problem.initial_positions, problem.initial_body(), problem.control_at(0))
        _, _, h_rest = problem.eval_f32(
            problem.initial_positions,
            problem.initial_positions,
            problem.initial_positions,
            ctx0,
            need_energy=False,
            need_grad=False,
            need_hess=True,
        )
        assert h_rest is not None
        v_stiff = ((h_rest[:, 0] + h_rest[:, 1] + h_rest[:, 2]) / 3.0).clamp_min(1e-6)
        self.graph = build_foundation_graph(
            problem.adjacency,
            problem.num_nodes,
            multigrid=getattr(self.network, "multigrid", False),
            coarse_levels=getattr(self.network, "coarse_levels", 2),
            coarsen_mode=getattr(self.network, "coarsen_mode", "fixed"),
            target_coarsen_ratio=getattr(self.network, "target_coarsen_ratio", 10.0),
            vertex_stiffness=v_stiff,
            amg_ratio_threshold=getattr(self.network, "amg_ratio_threshold", 10.0),
        )
        self.runner = DynamicContactNeuralRunner(
            self.network,
            n_cg=self.n_cg,
            init_step=self.init_step,
            enable_stiff_contact_reagg=self.enable_stiff_contact_reagg,
            reagg_strength_thresh=self.reagg_strength_thresh,
        )
        self.runner.reset_cache()
        self._rest_positions = problem.initial_positions[None].detach().clone()
        self.history = self.network.initial_history(self._rest_positions)
        if problem.dat_enabled:
            q_r = float(problem.manifest.material_params.get("query_radius", 0.02))
            gam = float(problem.manifest.material_params.get("dat_gamma", 0.85))
            self._max_log_scale = math.log(0.5 * gam * q_r)
        else:
            self._max_log_scale = None

        self._graph_exec = None
        if self.use_cuda_graph and problem.device.type == "cuda" and problem.dat_enabled and hasattr(problem, "get_fused_engine"):
            eng = problem.get_fused_engine(max_ls_steps=self.max_ls_steps)
            if eng is not None:
                self._graph_exec = _HOICudaGraphExecutor(
                    problem,
                    eng,
                    self.runner,
                    self.graph,
                    self.history,
                    self._rest_positions,
                    use_hess=self.use_hess,
                    use_line_search=self.use_line_search,
                    max_log_scale=self._max_log_scale,
                )
                self.history = self._graph_exec.static_history

    def _reset_frame_secants(self) -> None:
        """Clear per-frame Krylov/L-BFGS secant buffer at frame start while keeping latent/log_scale warm."""
        assert self.history is not None
        h = self.history
        ks = None if h.krylov_s is None else torch.zeros_like(h.krylov_s)
        ky = None if h.krylov_y is None else torch.zeros_like(h.krylov_y)
        kv = None if h.krylov_valid is None else torch.zeros_like(h.krylov_valid)
        kp = None if h.krylov_ptr is None else torch.zeros_like(h.krylov_ptr)
        self.history = History(
            torch.zeros_like(h.last_gradient),
            torch.zeros_like(h.last_update),
            h.log_scale,
            h.latent,
            positions=self._rest_positions if self._rest_positions is not None else h.positions,
            evec_init=h.evec_init,
            evec_prev=h.evec_prev,
            evec_valid=h.evec_valid,
            ext_force_seen=h.ext_force_seen,
            krylov_s=ks,
            krylov_y=ky,
            krylov_valid=kv,
            krylov_ptr=kp,
        )

    @torch.no_grad()
    def solve_step(
        self,
        problem: Any,
        x_curr: torch.Tensor,
        v_curr: torch.Tensor,
        body_curr: torch.Tensor | None,
        ctrl: Any,
        ctx: Any,
        *,
        K: int,
        wall_budget_ms: float | None = None,
        target_eps: float | None = None,
        e_init_ref: float | None = None,
        e_star_ref: float | None = None,
    ) -> StepOutcome:
        assert self.history is not None and self.graph is not None and self.runner is not None
        device = problem.device
        pinned = problem.pinned
        free = ~pinned
        x_c = x_curr.to(device=device, dtype=torch.float32)
        v_c = v_curr.to(device=device, dtype=torch.float32)
        inertial = problem.predict(x_c, v_c, ctrl)

        # Fast zero-host-sync CUDA Graph path for HOIBenchProblem (smashes <= 16.6ms 60Hz budget!)
        if (
            self._graph_exec is not None
            and wall_budget_ms is None
            and target_eps is None
            and ctrl.pin_targets is None
        ):
            targets = (
                ctx.body_curr.to(device=device, dtype=torch.float64)
                if ctx.body_curr is not None
                else (
                    ctrl.body_next.to(device=device, dtype=torch.float64)
                    if ctrl.body_next is not None
                    else problem._servo_target_fn(problem.dt).to(device=device, dtype=torch.float64)
                )
            )
            _sync(device)
            t0 = time.perf_counter()
            cand_out = self._graph_exec.run_frame(x_c, inertial, targets, K)
            _sync(device)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            cand = cand_out.clone()
            exploded = (not bool(torch.isfinite(cand).all())) or float(cand.abs().max().item()) > 1e3
            return StepOutcome(
                positions=cand,
                body_positions=None,
                exploded=exploded,
                iters_run=K,
                wall_ms=wall_ms,
                time_to_eps_ms=None,
                dat_diag=None,
            )

        b_tgt = ctrl.body_next.to(device=device, dtype=torch.float32) if ctrl.body_next is not None else body_curr
        tracker = _ZeroSyncDATTracker(free) if problem.dat_enabled else None

        self._reset_frame_secants()

        _sync(device)
        t0 = time.perf_counter()

        cand, b_pos = _init_candidate(problem, x_c, inertial, body_curr, ctrl, ctx, tracker)
        time_to_eps: float | None = None
        exploded = False
        iters_run = 0
        max_iters = K if wall_budget_ms is None else max(K, 500)

        has_lag_eval = hasattr(problem, "eval_lagged_energy_f64")
        has_pins = (ctrl.pin_targets is not None) and bool(pinned.any())
        pin_col = pinned[:, None]
        carried_eval: tuple[torch.Tensor | None, torch.Tensor, torch.Tensor | None] | None = None
        for it in range(max_iters):
            if has_lag_eval:
                e_before_t, grad64, h6_64 = problem.eval_f64(
                    cand,
                    inertial,
                    x_c,
                    ctx,
                    need_grad=True,
                    need_hess_diag=self.use_hess,
                )
                assert grad64 is not None
                grad = grad64.float()
                h6 = None if h6_64 is None else h6_64.float()
            elif carried_eval is not None:
                e_before_t, grad, h6 = carried_eval
                carried_eval = None
            else:
                e_before_t, grad, h6 = problem.eval_f32(
                    cand,
                    inertial,
                    x_c,
                    ctx,
                    need_energy=(self.use_line_search or problem.dat_enabled),
                    need_grad=True,
                    need_hess=self.use_hess,
                )
            assert grad is not None

            cpack = _extract_problem_contact_pack(problem, cand, x_c, ctx)

            upd, next_hist = self.runner(
                gradient=grad[None],
                history=self.history,
                pinned=pinned,
                graph=self.graph,
                hessian6=h6 if self.use_hess else None,
                inertia_diag=problem.inertia_diag if self.use_hess else None,
                positions=cand,
                contact_pack=cpack,
            )
            dx = upd[0].masked_fill(pin_col, 0.0)
            x_prop = cand + dx
            if has_pins:
                x_prop = torch.where(pin_col, cand, x_prop)

            if problem.dat_enabled:
                proj = problem.project_dat(x_prop, cand, b_pos, b_tgt, ctx)
                x_dat = proj.positions
                b_dat = proj.body_positions
                p_safe = (x_dat - cand).masked_fill(pin_col, 0.0)
                x_new = x_dat
                b_new = b_dat
                next_carry: tuple[torch.Tensor | None, torch.Tensor, torch.Tensor | None] | None = None
                if has_lag_eval:
                    e_before = float(e_before_t.item()) if e_before_t is not None else 0.0
                    e_after = float(problem.eval_lagged_energy_f64(x_dat, inertial, x_c, ctx, cand))
                    slope = float((grad.double() * p_safe.double()).sum().item()) if self.use_line_search else 0.0
                else:
                    # Speculatively evaluate full (E, g, H) at x_dat when another iter follows:
                    # alpha=1.0 succeeds 70-83% of the time, eliminating duplicate eval_f32 per iter!
                    need_next_gh = (it + 1 < max_iters)
                    e_after_t, g_next_t, h6_next_t = problem.eval_f32(
                        x_dat,
                        inertial,
                        x_c,
                        ctx,
                        need_energy=True,
                        need_grad=need_next_gh,
                        need_hess=(self.use_hess and need_next_gh),
                    )
                    if need_next_gh and g_next_t is not None:
                        next_carry = (e_after_t, g_next_t, h6_next_t)
                    eb_t = e_before_t.to(dtype=torch.float64) if e_before_t is not None else cand.new_zeros((), dtype=torch.float64)
                    ea_t = e_after_t.to(dtype=torch.float64) if e_after_t is not None else eb_t
                    sl_t = (grad.double() * p_safe.double()).sum() if self.use_line_search else cand.new_zeros((), dtype=torch.float64)
                    cmax_t = torch.where(
                        torch.isfinite(x_dat), x_dat.abs(), x_dat.new_full((), float("inf"))
                    ).amax().to(dtype=torch.float64)
                    dxm_t = p_safe.norm(dim=-1).amax().to(dtype=torch.float64) if self.early_exit_dx_mm is not None else cand.new_zeros((), dtype=torch.float64)
                    e_before, e_after, slope, x_dat_max, dx_max_m = torch.stack(
                        (eb_t, ea_t, sl_t, cmax_t, dxm_t)
                    ).cpu().tolist()

                # Monotone Armijo safeguard on the consistent fixed-lag variational energy E(x; x_lag=cand)
                # along the already-DAT-safe direction p_safe (0 extra DAT calls!)
                did_ls_backtrack = False
                if self.use_line_search and math.isfinite(e_before):
                    if slope < 0.0 and (not math.isfinite(e_after) or e_after > e_before + 1e-4 * slope + 1e-10 * max(abs(e_before), 1.0)):
                        did_ls_backtrack = True
                        next_carry = None
                        alpha = 0.5
                        accepted = False
                        for _ls in range(self.max_ls_steps):
                            x_try = cand + alpha * p_safe
                            if has_pins:
                                x_try = torch.where(pin_col, cand, x_try)
                            if has_lag_eval:
                                e_try = float(problem.eval_lagged_energy_f64(x_try, inertial, x_c, ctx, cand))
                            else:
                                e_try_t, _, _ = problem.eval_f32(
                                    x_try, inertial, x_c, ctx, need_energy=True, need_grad=False, need_hess=False
                                )
                                e_try = float(e_try_t.item()) if e_try_t is not None else float("inf")
                            if math.isfinite(e_try) and e_try <= e_before + 1e-4 * alpha * slope + 1e-10 * max(abs(e_before), 1.0):
                                x_new = x_try
                                e_after = e_try
                                accepted = True
                                break
                            alpha *= 0.5
                        if not accepted and (not math.isfinite(e_after) or e_after > e_before):
                            x_new = cand
                            e_after = e_before
                carried_eval = next_carry

                b_pos = b_new
                if tracker is not None:
                    tracker.record(
                        cand, x_prop, x_new, proj.clipped_mask, proj.contact_normals, proj.needs_refresh, e_before, e_after
                    )
                log_scale = (
                    next_hist.log_scale
                    if self._max_log_scale is None
                    else next_hist.log_scale.clamp_max(self._max_log_scale)
                )
                self.history = History(
                    next_hist.last_gradient,
                    (x_new - cand)[None],
                    log_scale,
                    next_hist.latent,
                    positions=self._rest_positions if self._rest_positions is not None else next_hist.positions,
                    evec_init=next_hist.evec_init,
                    evec_prev=next_hist.evec_prev,
                    evec_valid=next_hist.evec_valid,
                    ext_force_seen=next_hist.ext_force_seen,
                    krylov_s=next_hist.krylov_s,
                    krylov_y=next_hist.krylov_y,
                    krylov_valid=next_hist.krylov_valid,
                    krylov_ptr=next_hist.krylov_ptr,
                )
            else:
                e_before = float(e_before_t.item()) if e_before_t is not None else 0.0
                x_new = x_prop
                if self.use_line_search and math.isfinite(e_before):
                    slope = float((grad.double() * dx.double()).sum().item())
                    e_after_t, _, _ = problem.eval_f32(
                        x_new, inertial, x_c, ctx, need_energy=True, need_grad=False, need_hess=False
                    )
                    e_after = float(e_after_t.item()) if e_after_t is not None else e_before
                    if slope < 0.0 and (not math.isfinite(e_after) or e_after > e_before + 1e-4 * slope + 1e-10 * max(abs(e_before), 1.0)):
                        alpha = 0.5
                        for _ls in range(self.max_ls_steps):
                            x_try = cand + alpha * dx
                            if ctrl.pin_targets is not None and bool(pinned.any()):
                                x_try[pinned] = cand[pinned]
                            e_try_t, _, _ = problem.eval_f32(
                                x_try, inertial, x_c, ctx, need_energy=True, need_grad=False, need_hess=False
                            )
                            e_try = float(e_try_t.item()) if e_try_t is not None else float("inf")
                            if math.isfinite(e_try) and e_try <= e_before + 1e-4 * alpha * slope + 1e-10 * max(abs(e_before), 1.0):
                                x_new = x_try
                                break
                            alpha *= 0.5
                self.history = History(
                    next_hist.last_gradient,
                    (x_new - cand)[None],
                    next_hist.log_scale,
                    next_hist.latent,
                    positions=self._rest_positions if self._rest_positions is not None else next_hist.positions,
                    evec_init=next_hist.evec_init,
                    evec_prev=next_hist.evec_prev,
                    evec_valid=next_hist.evec_valid,
                    ext_force_seen=next_hist.ext_force_seen,
                    krylov_s=next_hist.krylov_s,
                    krylov_y=next_hist.krylov_y,
                    krylov_valid=next_hist.krylov_valid,
                    krylov_ptr=next_hist.krylov_ptr,
                )

            cand = x_new
            iters_run = it + 1
            if problem.dat_enabled and (not has_lag_eval) and (not did_ls_backtrack):
                if (not math.isfinite(x_dat_max)) or x_dat_max > 1e3:
                    exploded = True
                    break
                if (
                    self.early_exit_dx_mm is not None
                    and iters_run >= self.early_exit_min_iters
                    and (dx_max_m * 1000.0) <= self.early_exit_dx_mm
                ):
                    break
            elif (not bool(torch.isfinite(cand).all())) or float(cand.abs().max().item()) > 1e3:
                exploded = True
                break

            if time_to_eps is None and target_eps is not None:
                if _check_eps_reached(
                    problem,
                    cand,
                    inertial,
                    x_c,
                    ctx,
                    target_eps=target_eps,
                    e_init_ref=e_init_ref,
                    e_star_ref=e_star_ref,
                ):
                    _sync(device)
                    time_to_eps = (time.perf_counter() - t0) * 1000.0

            if wall_budget_ms is not None:
                _sync(device)
                if (time.perf_counter() - t0) * 1000.0 >= wall_budget_ms:
                    break

        _sync(device)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return StepOutcome(
            positions=cand,
            body_positions=b_pos,
            exploded=exploded,
            iters_run=iters_run,
            wall_ms=wall_ms,
            time_to_eps_ms=time_to_eps,
            dat_diag=None if tracker is None else tracker.finalize(),
        )


@torch.no_grad()
def evaluate_solver_on_hoi_scene(
    problem: HOIBenchProblem,
    solver: BenchSolver,
    ref_payload: dict[str, Any],
    cert: HOIRefCertificate,
    *,
    K: int = 15,
) -> HOISceneEvalReport:
    """Run Protocol A + HOI Protocol B with full physical telemetry and Stage-1 hard gates."""
    pa = eval_protocol_a(problem, solver, ref_payload, K=K)

    # Protocol B closed-loop rollout collecting full HOI telemetry every frame
    T = int(problem.manifest.num_frames)
    x = problem.initial_positions.float().clone()
    v = problem.initial_velocity.float().clone()
    solver.reset_scene(problem)

    x_traj = [x.clone()]
    total_pen = 0
    total_tun = 0
    total_inv = 0
    min_clear_m = float("inf")
    ortho_max = 0.0
    det_min = 1.0
    drift_max_mm = 0.0
    lim_deg_max = 0.0
    dal_f_list: list[float] = []
    dal_t_list: list[float] = []
    cone_max = 0.0
    dissip_min = 0.0
    contact_forces: list[np.ndarray] = []
    wall_ms_list: list[float] = []
    exploded = False

    for frame in range(T):
        ctrl = problem.control_at(frame)
        ctx = problem.prepare_step(x, None, ctrl)
        outcome = solver.solve_step(problem, x, v, None, ctrl, ctx, K=K)
        wall_ms_list.append(outcome.wall_ms)

        if outcome.exploded or not bool(torch.isfinite(outcome.positions).all()):
            exploded = True
            break

        x_next = outcome.positions.float()
        rep = problem.audit_penetrations(x, x_next, None, None)
        total_pen += rep.body_penetrations + rep.self_intersections
        total_tun += rep.tunneling_events
        min_clear_m = min(min_clear_m, rep.min_clearance_m)

        tel = problem.compute_hoi_telemetry(x_next, x, v, ctx)
        total_inv += tel.inverted_tets
        ortho_max = max(ortho_max, tel.abd_ortho_err_max)
        det_min = min(det_min, tel.abd_det_min)
        drift_max_mm = max(drift_max_mm, tel.joint_drift_max_mm)
        lim_deg_max = max(lim_deg_max, tel.joint_limit_viol_max_deg)
        dal_f_list.append(tel.dalembert_force_res)
        dal_t_list.append(tel.dalembert_torque_res)
        cone_max = max(cone_max, tel.max_friction_cone_ratio)
        dissip_min = min(dissip_min, tel.min_friction_dissipation)
        contact_forces.append(tel.net_contact_force_obj)

        v = (x_next - x) / problem.dt
        x = x_next
        x_traj.append(x.clone())

    x_traj_t = torch.stack(x_traj, dim=0)
    x_ref_t = ref_payload["x_traj_f64"].to(device=problem.device, dtype=torch.float32)
    macro = problem.macroscopic_metrics(x_traj_t, None, x_ref_t)

    # Non-freeze displacement ratio vs Float64 reference
    t_cmp = min(len(x_traj_t), len(x_ref_t))
    disp_model = float((x_traj_t[:t_cmp] - x_traj_t[0:1]).norm(dim=-1).mean().item())
    disp_ref = float((x_ref_t[:t_cmp] - x_ref_t[0:1]).norm(dim=-1).mean().item())
    disp_ratio = disp_model / max(disp_ref, 1e-6) if disp_ref > 1e-6 else 1.0

    jitter_d2 = 0.0
    if len(contact_forces) >= 3:
        arr = np.stack(contact_forces, axis=0).astype(np.float64)
        d2 = arr[2:] - 2.0 * arr[1:-1] + arr[:-2]
        denom = float(np.sqrt(np.mean(np.sum(arr * arr, axis=-1)))) + 1e-8
        jitter_d2 = float(np.sqrt(np.mean(np.sum(d2 * d2, axis=-1)))) / denom

    report = HOISceneEvalReport(
        scene_id=problem.manifest.scene_id,
        group=problem.manifest.group,
        solver_name=solver.name,
        K=K,
        bifurcation_class=cert.bifurcation_class,
        stage1_pass=False,
        proto_a_gap_median=pa.rel_energy_gap_median,
        proto_a_gap_mean=pa.rel_energy_gap_mean,
        proto_a_precond_grad=pa.precond_grad_res_mean,
        proto_a_wall_ms=pa.step_wall_ms_mean,
        exploded=exploded,
        total_penetrations=total_pen,
        total_tunneling=total_tun,
        inverted_tets=total_inv,
        min_clearance_mm=(min_clear_m * 1000.0) if math.isfinite(min_clear_m) else float("inf"),
        abd_ortho_err_max=ortho_max,
        abd_det_min=det_min,
        joint_drift_max_mm=drift_max_mm,
        joint_limit_viol_max_deg=lim_deg_max,
        dalembert_force_res_p95=float(np.percentile(dal_f_list, 95)) if dal_f_list else float("inf"),
        dalembert_torque_res_p95=float(np.percentile(dal_t_list, 95)) if dal_t_list else float("inf"),
        friction_cone_ratio_max=cone_max,
        friction_dissip_min=dissip_min,
        obj_pos_err_max_mm=float(macro.get("obj_pos_err_max_mm", 0.0)),
        obj_rot_err_max_deg=float(macro.get("obj_rot_err_max_deg", 0.0)),
        obj_lift_mm=float(macro.get("obj_lift_mm", 0.0)),
        obj_net_rot_deg=float(macro.get("obj_net_rot_deg", 0.0)),
        disp_ratio=disp_ratio,
        contact_force_jitter_d2=jitter_d2,
        step_wall_ms_mean=float(np.mean(wall_ms_list)) if wall_ms_list else 0.0,
    )
    return evaluate_hoi_scene_gates(
        report,
        object_char_size_m=problem.object_char_size_m,
        d_hat=problem.d_hat,
        negative_control=bool(problem.extra_metadata.get("negative_control", False)),
        ref_jitter_d2=cert.ref_contact_jitter_d2,
    )


def build_default_hoi_solvers(
    device: torch.device | str = "cuda",
    *,
    checkpoints: list[tuple[str, str]] | None = None,
    include_cheater: bool = True,
    learned_mode: str = "both",
    include_block_jacobi: bool = True,
) -> list[BenchSolver]:
    """Build classical + learned NeDO (static & dynamic-contact SA-AMG) + anti-cheating canary solver suite.

    ``learned_mode`` controls how each checkpoint is evaluated:
      - ``"both"`` (default): side-by-side static ``LearnedNeDOSolver`` and ``DynamicContactLearnedNeDOSolver``.
      - ``"dynamic"``: ``DynamicContactLearnedNeDOSolver`` only.
      - ``"static"``: legacy static ``LearnedNeDOSolver`` only.
    """
    if learned_mode not in ("both", "dynamic", "static"):
        raise ValueError(f"Unknown learned_mode {learned_mode!r}; expected 'both', 'dynamic', or 'static'")
    dev = torch.device(device)
    solvers: list[BenchSolver] = [
        DampedNewtonCCDSolver(name="baseline_damped_newton_ccd", cg_iters=20),
    ]
    if include_block_jacobi:
        solvers.append(BlockJacobiPCGSolver(name="baseline_block_jacobi_pcg", damping=0.5, line_search=True))
    ckpt_list = checkpoints
    if ckpt_list is None:
        candidates = [
            ("original_nedo_2026_12_05", "checkpoints/2026-12-05.pt"),
            ("nedo_dat_ipc_2026_12_09", "checkpoints/2026-12-09-dat-ipc.pt"),
            ("nedo_v2_w128", "checkpoints/2026-12-10-foundation-v2-w128.pt"),
            ("nedo_v2_w192", "checkpoints/2026-12-10-foundation-v2-w192.pt"),
        ]
        ckpt_list = [(name, path) for name, path in candidates if Path(path).exists()]

    for name, path in ckpt_list:
        if learned_mode in ("both", "static"):
            s_name = f"{name}_static" if learned_mode == "both" else name
            solvers.append(LearnedNeDOSolver.from_checkpoint(path, device=dev, name=s_name, use_fused=False))
        if learned_mode in ("both", "dynamic"):
            d_name = f"{name}_dyn" if learned_mode == "both" else name
            solvers.append(DynamicContactLearnedNeDOSolver.from_checkpoint(path, device=dev, name=d_name))

    if include_cheater:
        solvers.append(CheatingViscousGraspSolver())
    return solvers


def run_hoi_benchmark(
    cache_dir: str | Path,
    *,
    scene_ids: tuple[str, ...] = L2_MVP_SCENE_IDS,
    solvers: list[BenchSolver] | None = None,
    K_values: tuple[int, ...] = (15,),
    device: torch.device | str = "cuda",
    num_frames: int | None = None,
    run_bifurcation_probes: bool = True,
) -> dict[str, Any]:
    """Certify (or load) Float64 references and run multi-solver quantitative HOI evaluation."""
    t0 = time.perf_counter()
    dev = torch.device(device)
    solver_list = build_default_hoi_solvers(dev) if solvers is None else solvers

    refs: dict[str, tuple[dict[str, Any], HOIRefCertificate]] = {}
    problems: dict[str, HOIBenchProblem] = {}
    for sid in scene_ids:
        payload, cert = certify_hoi_scene(
            sid, cache_dir, device=dev, num_frames=num_frames, run_bifurcation_probes=run_bifurcation_probes
        )
        refs[sid] = (payload, cert)
        overrides: dict[str, Any] = {}
        if num_frames is not None:
            overrides["num_frames"] = int(num_frames)
        problems[sid] = build_hoi_scene(sid, device=dev, **overrides)

    by_k: dict[str, Any] = {}
    for K in K_values:
        solver_reports: dict[str, list[dict[str, Any]]] = {}
        solver_groups: dict[str, dict[str, float]] = {}
        solver_pass_rates: dict[str, dict[str, int]] = {}
        for solver in solver_list:
            reps: list[HOISceneEvalReport] = []
            for sid in scene_ids:
                t_s = time.perf_counter()
                payload, cert = refs[sid]
                rep = evaluate_solver_on_hoi_scene(problems[sid], solver, payload, cert, K=K)
                reps.append(rep)
                st = "PASS" if rep.stage1_pass else "FAIL"
                print(
                    f"  [K={K}] {solver.name:28s} | {sid:28s} | {st} | gap={rep.proto_a_gap_median:.2e} "
                    f"| lift={rep.obj_lift_mm:5.1f}mm | pos={rep.obj_pos_err_max_mm:5.2f}mm "
                    f"| rot={rep.obj_rot_err_max_deg:5.2f}deg | ({time.perf_counter()-t_s:.1f}s)",
                    flush=True,
                )
            solver_reports[solver.name] = [r.to_dict() for r in reps]
            solver_groups[solver.name] = aggregate_hoi_group_geomeans(reps)
            solver_pass_rates[solver.name] = {
                "passed": sum(1 for r in reps if r.stage1_pass),
                "total": len(reps),
            }
        by_k[str(K)] = {
            "reports": solver_reports,
            "group_gm_gap": solver_groups,
            "pass_counts": solver_pass_rates,
        }

    return {
        "scene_ids": list(scene_ids),
        "K_values": list(K_values),
        "certificates": {sid: cert.to_dict() for sid, (_, cert) in refs.items()},
        "by_k": by_k,
        "wall_s": time.perf_counter() - t0,
    }


def format_hoi_scorecard_markdown(summary: dict[str, Any]) -> str:
    """Render a clean human-readable Markdown scorecard from `run_hoi_benchmark` output."""
    lines: list[str] = []
    lines.append("# NeDO-HOI L2-MVP Guard Set Quantitative Scorecard\n")
    lines.append("## 1. Float64 Anti-Bifurcation Reference Certificates\n")
    lines.append(
        "| Scene | Group | Status | Bifurcation | Nodes | Max ‖g‖∞ | d'Alembert F/τ | Creep (mm/s) | Pert Δ (mm) | dt/2 Δ (mm) | Lift (mm) | Rot (°) |"
    )
    lines.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for sid, c in summary["certificates"].items():
        creep = f"{c['static_creep_mm_s']:.3f}" if c["static_creep_mm_s"] is not None else "—"
        lines.append(
            f"| `{sid}` | `{c['group']}` | **{c['status']}** | `{c['bifurcation_class']}` | "
            f"{c['n_nodes']} | {c['max_grad_inf']:.2e} | "
            f"{c['dalembert_force_res_p95']:.3f}/{c['dalembert_torque_res_p95']:.3f} | "
            f"{creep} | {c['perturbation_delta_m']*1000:.3f} | {c['half_dt_delta_m']*1000:.3f} | "
            f"{c['obj_lift_mm']:.1f} | {c['obj_net_rot_deg']:.1f} |"
        )

    for k_str, kb in summary["by_k"].items():
        lines.append(f"\n## 2. Multi-Solver Quantitative Results (K = {k_str})\n")
        lines.append(
            "| Solver | Pass | Scene | Stage-1 | Proto-A Gap | 6D Pos (mm) | 6D Rot (°) | Lift (mm) | d'Alembert F | Ortho Err | Pen/Tun | Wall (ms) | Violations |"
        )
        lines.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|")
        for sname, rows in kb["reports"].items():
            pc = kb["pass_counts"][sname]
            for r in rows:
                st = "PASS" if r["stage1_pass"] else "FAIL"
                v_txt = "; ".join(f"{v['rule']}={v['value']}" for v in r["violations"]) or "—"
                gap_s = f"{r['proto_a_gap_median']:.3e}" if math.isfinite(r["proto_a_gap_median"]) else "inf"
                lines.append(
                    f"| `{sname}` | {pc['passed']}/{pc['total']} | `{r['scene_id']}` | **{st}** | "
                    f"{gap_s} | {r['obj_pos_err_max_mm']:.2f} | {r['obj_rot_err_max_deg']:.2f} | "
                    f"{r['obj_lift_mm']:.1f} | {r['dalembert_force_res_p95']:.3f} | "
                    f"{r['abd_ortho_err_max']:.2e} | {r['total_penetrations']}/{r['total_tunneling']} | "
                    f"{r['step_wall_ms_mean']:.1f} | {v_txt} |"
                )
    return "\n".join(lines) + "\n"
