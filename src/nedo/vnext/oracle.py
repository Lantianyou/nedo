"""Unified PhysicsOracle protocol and BenchProblemOracle adapter for NeDO vNext (NPCO v2).

Features:
  - Clean `PhysicsOracle` Protocol decoupling the unified solver from `BenchProblem` / `HOIBenchProblem`.
  - Exact winning DAT separating-plane normal extraction `n_win` (active `body_contact` planes + cloth VT/EE
    pairs with `avg_contact_normals` and `n_clip` fallbacks), verified in Wave-2 W2-B.
  - Moving-body decoupling: advances kinematic bodies (`moving_body=True`) safely before cloth line search
    so Armijo never rolls back valid kinematic pinchers when barrier energy rises from plate motion.
  - Strict fixed-lag energy evaluation `E(x; x_lag)` in FP64 for monotone, smooth 1D line search.
"""
from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import torch

from ..bench_hoi.eval_hoi import _extract_problem_contact_pack
from ..bench_v2.problem import (
    BenchProblem,
    FrameControl,
    StepContext,
    _segment_closest_params_f64,
    _triangle_closest_bary_f64,
)
from ..bench_v2.solvers import _init_candidate
from ..nn import build_graph as build_foundation_graph
from ..nn.coarsening import MultigridMeshGraph
from ..nn.dynamic_contact_amg import (
    DynamicContactPack,
    extract_abd_joint_contact_pack,
    extract_surface_ipc_contact_pack,
    merge_contact_packs,
)
from ..nn.sa_amg import SAAMGStateCache
from ..state import ContactSnapshot
from .state import OracleEval, PhysicsState, ProjectionResult


def adaptive_max_coarse(n_nodes: int) -> int:
    """Scale 2-level SA-AMG coarse count with mesh size while preserving exact `16` for `N <= 2048`."""
    if n_nodes <= 2048:
        return 16
    return min(64, max(16, int(n_nodes) // 128))


@runtime_checkable
class PhysicsOracle(Protocol):
    """Unified physics oracle interface consumed by `UnifiedSolver` in both training and inference."""

    @property
    def num_nodes(self) -> int: ...

    @property
    def device(self) -> torch.device: ...

    @property
    def pinned(self) -> torch.Tensor: ...

    @property
    def inertia_diag(self) -> torch.Tensor: ...

    @property
    def rest_positions(self) -> torch.Tensor: ...

    @property
    def dat_enabled(self) -> bool: ...

    @property
    def moving_body(self) -> bool: ...

    @property
    def step_cap_contact(self) -> float: ...

    @property
    def mesh_graph(self) -> MultigridMeshGraph: ...

    @property
    def vertex_degree(self) -> torch.Tensor: ...

    @property
    def sa_cache(self) -> SAAMGStateCache: ...

    def reset_frame_caches(self) -> None: ...

    def advance_moving_bodies(self, phys: PhysicsState) -> bool: ...

    def evaluate(
        self,
        phys: PhysicsState,
        x_f64: torch.Tensor,
        *,
        x_lag: torch.Tensor | None = None,
    ) -> OracleEval: ...

    def evaluate_lagged_energy(
        self,
        phys: PhysicsState,
        x_f64: torch.Tensor,
        *,
        x_lag: torch.Tensor | None = None,
    ) -> float: ...

    def project_feasible(
        self,
        phys: PhysicsState,
        x_base_f64: torch.Tensor,
        x_prop_f64: torch.Tensor,
        *,
        advance_body: bool = False,
    ) -> ProjectionResult: ...

    def snapshot_context(self, phys: PhysicsState) -> dict[str, Any]: ...

    def restore_context(self, phys: PhysicsState, snap: dict[str, Any]) -> None: ...

    def sync_feasible_state(
        self,
        phys: PhysicsState,
        x_final_f64: torch.Tensor,
        body_final: torch.Tensor | None,
    ) -> None: ...


@torch.no_grad()
def extract_winning_dat_normals(
    problem: Any,
    ctx: StepContext | None,
    x_base: torch.Tensor,
    x_prop: torch.Tensor,
    x_dat: torch.Tensor,
    clipped_mask: torch.Tensor,
    avg_contact_normals: torch.Tensor,
    *,
    use_fused: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract per-vertex winning DAT separating-plane normal `n_win` and clipping-waste normal `n_clip`.

    Computes minimum truncation fraction `t_i` across active `ctx.body_contact` planes and
    `ctx.collision_snapshot.contacts` VT/EE pairs, eliminating opposing-normal cancellation on bilateral
    pinch while staying exact under oblique displacement.
    """
    x0 = x_base.detach().double()
    xp = x_prop.detach().double()
    xd = x_dat.detach().double()
    dx = xp - x0
    waste = xp - xd
    w_len = waste.norm(dim=-1, keepdim=True)
    n_clip = torch.where(w_len > 1e-12, waste / w_len.clamp_min(1e-12), torch.zeros_like(waste))

    n_nodes = int(x0.shape[0])
    dev = x0.device
    best_t = torch.full((n_nodes,), 1e9, dtype=torch.float64, device=dev)
    best_n = torch.zeros((n_nodes, 3), dtype=torch.float64, device=dev)

    if not bool(clipped_mask.any()) or ctx is None:
        return best_n, n_clip

    # 1. Active body contact planes (rigid plates / capsules / boxes)
    if ctx.body_contact is not None:
        if use_fused and dev.type == "cuda":
            from .kernels import extract_winning_body_normals_fused

            best_t, best_n = extract_winning_body_normals_fused(
                x0,
                dx,
                ctx.body_contact.collision_points.to(device=dev, dtype=torch.float32),
                ctx.body_contact.collision_normals.to(device=dev, dtype=torch.float32),
                clipped_mask,
            )
        else:
            pts = ctx.body_contact.collision_points.to(device=dev, dtype=torch.float64)
            nrms = ctx.body_contact.collision_normals.to(device=dev, dtype=torch.float64)
            gaps = ((x0[:, None, :] - pts) * nrms).sum(dim=-1)  # (N, C)
            vn = (dx[:, None, :] * nrms).sum(dim=-1)            # (N, C)
            valid_b = (vn < -1e-12) & (gaps > -1e-6) & (nrms.norm(dim=-1) > 0.5)
            t_b = torch.where(valid_b, gaps.clamp_min(0.0) / (-vn).clamp_min(1e-12), torch.full_like(gaps, 1e9))
            min_tb, arg_b = t_b.min(dim=-1)
            win_nb = nrms[torch.arange(n_nodes, device=dev), arg_b]
            upd_b = min_tb < best_t
            best_t = torch.where(upd_b, min_tb, best_t)
            best_n = torch.where(upd_b[:, None], win_nb, best_n)

    # 2. Active cloth self-contact VT and EE pairs
    mdl = getattr(problem, "model", None)
    pairs = ctx.collision_snapshot.contacts if ctx.collision_snapshot is not None else None
    if mdl is not None and pairs is not None:
        if pairs.vertex_ids.numel() > 0 and getattr(mdl, "faces", None) is not None:
            v_ids = pairs.vertex_ids.long()
            f_ids = pairs.face_ids.long()
            faces = mdl.faces.long()
            i0, i1, i2 = faces[f_ids, 0], faces[f_ids, 1], faces[f_ids, 2]
            p0 = x0[v_ids]
            a0, b0, c0 = x0[i0], x0[i1], x0[i2]
            bary = _triangle_closest_bary_f64(a0, b0, c0, p0)
            closest = bary[:, 0:1] * a0 + bary[:, 1:2] * b0 + bary[:, 2:3] * c0
            sep = p0 - closest
            dist = sep.norm(dim=-1)
            n_sep = sep / dist.clamp_min(1e-12)[:, None]
            v_rel = dx[v_ids] - (bary[:, 0:1] * dx[i0] + bary[:, 1:2] * dx[i1] + bary[:, 2:3] * dx[i2])
            vn_vt = (v_rel * n_sep).sum(dim=-1)
            valid_vt = (vn_vt < -1e-12) & (dist > 1e-12)
            if bool(valid_vt.any()):
                t_vt = dist[valid_vt] / (-vn_vt[valid_vt]).clamp_min(1e-12)
                n_vt = n_sep[valid_vt]
                order = torch.argsort(t_vt, descending=True)
                t_ord = t_vt[order]
                n_ord_base = n_vt[order]
                for idx_arr, sgn in (
                    (v_ids[valid_vt][order], 1.0),
                    (i0[valid_vt][order], -1.0),
                    (i1[valid_vt][order], -1.0),
                    (i2[valid_vt][order], -1.0),
                ):
                    cur_min = torch.full((n_nodes,), 1e9, dtype=torch.float64, device=dev)
                    cur_min.scatter_reduce_(0, idx_arr, t_ord, reduce="amin", include_self=True)
                    is_win = (t_ord <= cur_min[idx_arr] + 1e-12) & (t_ord < best_t[idx_arr])
                    if bool(is_win.any()):
                        w_idx = idx_arr[is_win]
                        best_t[w_idx] = t_ord[is_win]
                        best_n[w_idx] = (sgn * n_ord_base)[is_win]

        if pairs.edge_a.numel() > 0 and getattr(mdl, "edges", None) is not None:
            edges = mdl.edges.long()
            ea, eb = pairs.edge_a.long(), pairs.edge_b.long()
            a0_i, a1_i = edges[ea, 0], edges[ea, 1]
            b0_i, b1_i = edges[eb, 0], edges[eb, 1]
            s, t = _segment_closest_params_f64(x0[a0_i], x0[a1_i], x0[b0_i], x0[b1_i])
            pa = x0[a0_i] + s[:, None] * (x0[a1_i] - x0[a0_i])
            pb = x0[b0_i] + t[:, None] * (x0[b1_i] - x0[b0_i])
            sep = pa - pb
            dist = sep.norm(dim=-1)
            n_sep = sep / dist.clamp_min(1e-12)[:, None]
            va = dx[a0_i] + s[:, None] * (dx[a1_i] - dx[a0_i])
            vb = dx[b0_i] + t[:, None] * (dx[b1_i] - dx[b0_i])
            vn_ee = ((va - vb) * n_sep).sum(dim=-1)
            valid_ee = (vn_ee < -1e-12) & (dist > 1e-12)
            if bool(valid_ee.any()):
                t_ee = dist[valid_ee] / (-vn_ee[valid_ee]).clamp_min(1e-12)
                n_ee = n_sep[valid_ee]
                for idx_arr, sgn in (
                    (a0_i[valid_ee], 1.0),
                    (a1_i[valid_ee], 1.0),
                    (b0_i[valid_ee], -1.0),
                    (b1_i[valid_ee], -1.0),
                ):
                    cur_min = torch.full((n_nodes,), 1e9, dtype=torch.float64, device=dev)
                    cur_min.scatter_reduce_(0, idx_arr, t_ee, reduce="amin", include_self=True)
                    is_win = (t_ee <= cur_min[idx_arr] + 1e-12) & (t_ee < best_t[idx_arr])
                    if bool(is_win.any()):
                        w_idx = idx_arr[is_win]
                        best_t[w_idx] = t_ee[is_win]
                        best_n[w_idx] = sgn * n_ee[is_win]

    # Fallback when no explicit plane matched (e.g. HOI rigid OBBs)
    has_plane = best_t < 1e8
    avg_n = avg_contact_normals.detach().double()
    avg_len = avg_n.norm(dim=-1, keepdim=True)
    avg_unit = torch.where(avg_len > 0.5, avg_n / avg_len.clamp_min(0.5), n_clip)
    n_win = torch.where(has_plane[:, None], best_n, avg_unit)
    n_win_len = n_win.norm(dim=-1, keepdim=True)
    n_win = torch.where(n_win_len > 1e-8, n_win / n_win_len.clamp_min(1e-8), n_clip)
    return n_win, n_clip


class BenchProblemOracle:
    """Concrete `PhysicsOracle` wrapping any `BenchProblem` or `HOIBenchProblem`."""

    def __init__(
        self,
        problem: BenchProblem,
        *,
        coarse_levels: int = 2,
        max_coarse: int = 16,
        preserve_unclipped_f64: bool = True,
    ) -> None:
        self.problem = problem
        self._dev = torch.device(problem.device)
        self._preserve_unclipped_f64 = bool(preserve_unclipped_f64)
        self._rest_positions = problem.initial_positions.detach().clone()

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
        raw_graph = build_foundation_graph(
            problem.adjacency,
            problem.num_nodes,
            multigrid=True,
            coarse_levels=int(coarse_levels),
            coarsen_mode="stiffness_twin_amg",
            target_coarsen_ratio=10.0,
            vertex_stiffness=v_stiff,
            amg_ratio_threshold=10.0,
        )
        assert isinstance(raw_graph, MultigridMeshGraph)
        self._graph: MultigridMeshGraph = raw_graph
        self._deg = (self._graph.row_ptr[1:] - self._graph.row_ptr[:-1]).to(device=self._dev, dtype=torch.float32)

        self._sa_cache = SAAMGStateCache(max_entries=16)
        self._sa_cache.get_or_build(
            self._graph,
            self._rest_positions,
            h_rest,
            problem.inertia_diag,
            max_coarse=int(max_coarse),
            is_cold_start=True,
        )

        self._step_cap_contact = 0.04
        if problem.dat_enabled:
            q_r = float(problem.manifest.material_params.get("query_radius", 0.02))
            gam = float(problem.manifest.material_params.get("dat_gamma", 0.85))
            self._step_cap_contact = max(0.02, 0.5 * gam * q_r)

        self._hoi_fused: Any = None
        self._hoi_cpack: DynamicContactPack | None = None
        self._hoi_lag_x: torch.Tensor | None = None
        eng_fn = getattr(problem, "get_fused_engine", None)
        if self._dev.type == "cuda" and callable(eng_fn):
            eng = eng_fn()
            if eng is not None and bool(getattr(eng, "supports_problem", False)):
                self._hoi_fused = eng
                self._hoi_cpack = eng.build_static_contact_pack()

    @property
    def num_nodes(self) -> int:
        return int(self.problem.num_nodes)

    @property
    def device(self) -> torch.device:
        return self._dev

    @property
    def pinned(self) -> torch.Tensor:
        return self.problem.pinned

    @property
    def inertia_diag(self) -> torch.Tensor:
        return self.problem.inertia_diag

    @property
    def rest_positions(self) -> torch.Tensor:
        return self._rest_positions

    @property
    def dat_enabled(self) -> bool:
        return bool(self.problem.dat_enabled)

    @property
    def moving_body(self) -> bool:
        return bool(getattr(self.problem, "moving_body", False))

    @property
    def step_cap_contact(self) -> float:
        return self._step_cap_contact

    @property
    def mesh_graph(self) -> MultigridMeshGraph:
        return self._graph

    @property
    def vertex_degree(self) -> torch.Tensor:
        return self._deg

    @property
    def sa_cache(self) -> SAAMGStateCache:
        return self._sa_cache

    def reset_frame_caches(self) -> None:
        for st in self._sa_cache._by_graph.values():
            st.step_in_frame.zero_()
            st.contact_cooldown.zero_()

    @torch.no_grad()
    def make_physics_state(
        self,
        x_curr: torch.Tensor,
        v_curr: torch.Tensor,
        body_curr: torch.Tensor | None,
        ctrl: FrameControl,
        ctx: StepContext,
        *,
        tracker: Any | None = None,
    ) -> PhysicsState:
        """Build master FP64 `PhysicsState` for a new simulation frame."""
        x_c32 = x_curr.detach().to(device=self._dev, dtype=torch.float32)
        v_c32 = v_curr.detach().to(device=self._dev, dtype=torch.float32)
        inertial32 = self.problem.predict(x_c32, v_c32, ctrl)
        b_cur = None if body_curr is None else body_curr.detach().to(device=self._dev, dtype=torch.float32).clone()
        b_tgt = (
            ctrl.body_next.detach().to(device=self._dev, dtype=torch.float32).clone()
            if ctrl.body_next is not None
            else b_cur
        )
        cand32, b_pos = _init_candidate(self.problem, x_c32, inertial32, b_cur, ctrl, ctx, tracker)
        if (
            self.problem.dat_enabled
            and b_cur is not None
            and b_tgt is not None
            and float((b_tgt - b_cur).abs().max().item()) > 1e-7
        ):
            # Advance (inertial, body_target) jointly like reference.py so moving rigid pinchers/plates
            # co-move with the cloth's inertial velocity instead of slamming stationary cloth with 1.15x push.
            x_prop = inertial32.clone()
            if ctrl.pin_targets is not None and bool(self.problem.pinned.any()):
                x_prop[self.problem.pinned] = ctrl.pin_targets.to(device=self._dev, dtype=torch.float32)
            x_cur = x_c32.clone()
            b_pos = b_cur.clone()
            for _ in range(8):
                proj = self.problem.project_dat(x_prop, x_cur, b_pos, b_tgt, ctx)
                x_cur = proj.positions.float()
                if ctrl.pin_targets is not None and bool(self.problem.pinned.any()):
                    x_pin = x_cur.clone()
                    x_pin[self.problem.pinned] = ctrl.pin_targets.to(device=self._dev, dtype=torch.float32)
                    if self.problem.audit_penetrations(x_c32, x_pin, b_cur, proj.body_positions).total_violations == 0:
                        x_cur = x_pin
                if proj.body_positions is not None:
                    b_pos = proj.body_positions.float()
                if tracker is not None and proj.needs_refresh:
                    tracker.refreshes += 1
                if (not proj.needs_refresh) and float((b_tgt - b_pos).abs().max().item()) < 1e-6:
                    break
            if ctx is not None and ctx.body_dat is not None and b_pos is not None:
                ctx.body_dat.detect(ctx.body_dat.pack(x_cur, b_pos))
                ctx.collision_snapshot = ctx.body_dat.cloth_snapshot
                ctx.cross_pairs = ctx.body_dat.cross_pairs
                ctx.body_curr = b_pos
                if ctx.body_prev is not None:
                    q_fn = getattr(self.problem, "_query_body_contact", None)
                    if callable(q_fn):
                        ctx.body_contact = q_fn(x_cur, b_pos, ctx.body_prev, ctx, refit=True)
            cand32 = x_cur
        self._hoi_lag_x = None
        x64 = cand32.detach().double()
        pin_tgt = (
            ctrl.pin_targets.detach().to(device=self._dev, dtype=torch.float64)
            if ctrl.pin_targets is not None
            else None
        )
        return PhysicsState(
            x=x64,
            x_prev=x_c32.double(),
            v_prev=v_c32.double(),
            inertial=inertial32.detach().double(),
            x_lag=x64.clone(),
            body_pos=b_pos,
            body_target=b_tgt,
            pin_targets=pin_tgt,
            ctx=ctx,
            cached_eval=None,
        )

    @torch.no_grad()
    def advance_moving_bodies(self, phys: PhysicsState) -> bool:
        """Decoupled kinematic body advance before cloth line search (prevents Armijo rollback on moving plates)."""
        if not self.moving_body or not self.dat_enabled:
            return False
        if phys.body_pos is None or phys.body_target is None:
            return False
        gap_b = float((phys.body_target - phys.body_pos).abs().max().item())
        if gap_b <= 1e-9:
            return False
        x_f32 = phys.x.detach().float()
        proj = self.problem.project_dat(x_f32, x_f32, phys.body_pos, phys.body_target, phys.ctx)
        if proj.body_positions is not None:
            moved = float((proj.body_positions - phys.body_pos).abs().max().item()) > 1e-12
            phys.body_pos = proj.body_positions
            if bool(proj.clipped_mask.any()):
                phys.x = torch.where(proj.clipped_mask[:, None], proj.positions.double(), phys.x)
            if moved:
                phys.cached_eval = None
            return moved
        return False

    def _hoi_targets64(self, phys: PhysicsState) -> torch.Tensor:
        ctx = phys.ctx
        if ctx is not None and ctx.body_curr is not None:
            return ctx.body_curr.detach().to(device=self._dev, dtype=torch.float64).contiguous()
        if phys.body_target is not None:
            return phys.body_target.detach().to(device=self._dev, dtype=torch.float64).contiguous()
        fn = getattr(self.problem, "_servo_target_fn", None)
        if callable(fn):
            return fn(self.problem.dt).detach().to(device=self._dev, dtype=torch.float64).contiguous()
        return torch.zeros((1, 7), dtype=torch.float64, device=self._dev)

    @torch.no_grad()
    def evaluate(
        self,
        phys: PhysicsState,
        x_f64: torch.Tensor,
        *,
        x_lag: torch.Tensor | None = None,
    ) -> OracleEval:
        """Evaluate exact FP64 energy + FP64 gradient + FP32 3x3 block Hessian + dynamic contact pack."""
        x64 = x_f64.detach().to(device=self._dev, dtype=torch.float64)
        i64 = phys.inertial
        c64 = phys.x_prev
        ctx = phys.ctx
        xl = phys.x_lag if x_lag is None else x_lag.detach().to(device=self._dev, dtype=torch.float64)

        # Exact FP64 Warp fast path for HOIBenchProblem (~50-100x faster than eager PyTorch autograd)
        if self._hoi_fused is not None and (xl is None or float((x64 - xl).abs().max().item()) <= 1e-14):
            targets64 = self._hoi_targets64(phys)
            e64, g64_buf, _h6_64, _g32, h6_32 = self._hoi_fused.eval_and_pack(
                x64.contiguous(), i64.contiguous(), c64.contiguous(), targets64
            )
            self._hoi_lag_x = x64.clone()
            return OracleEval(
                energy=float(e64.item()),
                grad_f64=g64_buf.detach().clone(),
                hess6_f32=h6_32.detach().clone(),
                contact_pack=self._hoi_cpack,
            )

        diff_fn = getattr(self.problem, "_eval_energy_f64_differentiable", None)
        if callable(diff_fn):
            with torch.enable_grad():
                x_req = x64.detach().requires_grad_(True)
                e_t = diff_fn(x_req, i64, c64, ctx, x_lag=xl)
                g64 = torch.autograd.grad(e_t, x_req, create_graph=False)[0].detach()
            e_val = float(e_t.detach().item())
            _, _, h6 = self.problem.eval_f32(
                x64.float(), i64.float(), c64.float(), ctx,
                need_energy=False, need_grad=False, need_hess=True,
            )
            assert h6 is not None
            h6_f32 = h6.detach().float()
        elif hasattr(self.problem, "eval_f64"):
            e_t, g_t, h_t = self.problem.eval_f64(x64, i64, c64, ctx, need_grad=True, need_hess_diag=True)
            assert g_t is not None and h_t is not None
            e_val = float(e_t.detach().item())
            g64 = g_t.detach().double()
            h6_f32 = h_t.detach().float()
        else:
            e_t, g32, h32 = self.problem.eval_f32(
                x64.float(), i64.float(), c64.float(), ctx,
                need_energy=True, need_grad=True, need_hess=True,
            )
            assert e_t is not None and g32 is not None and h32 is not None
            e_val = float(e_t.detach().item())
            g64 = g32.detach().double()
            h6_f32 = h32.detach().float()

        cpack: DynamicContactPack | None = _extract_problem_contact_pack(
            self.problem, x64.float(), c64.float(), ctx
        )
        return OracleEval(energy=e_val, grad_f64=g64, hess6_f32=h6_f32, contact_pack=cpack)

    @torch.no_grad()
    def evaluate_lagged_energy(
        self,
        phys: PhysicsState,
        x_f64: torch.Tensor,
        *,
        x_lag: torch.Tensor | None = None,
    ) -> float:
        """Evaluate scalar fixed-lag energy `E(x; x_lag)` in FP64."""
        x64 = x_f64.detach().to(device=self._dev, dtype=torch.float64)
        i64 = phys.inertial
        c64 = phys.x_prev
        ctx = phys.ctx
        xl = phys.x_lag if x_lag is None else x_lag.detach().to(device=self._dev, dtype=torch.float64)

        if (
            self._hoi_fused is not None
            and self._hoi_lag_x is not None
            and xl is not None
            and float((xl - self._hoi_lag_x).abs().max().item()) <= 1e-14
        ):
            targets64 = self._hoi_targets64(phys)
            return self._hoi_fused.eval_lagged_energy_single_f64(
                x64.contiguous(), i64.contiguous(), c64.contiguous(), targets64
            )

        eval_lagged_fn = getattr(self.problem, "eval_lagged_energy_f64", None)
        if callable(eval_lagged_fn) and xl is not None:
            return float(eval_lagged_fn(x64, i64, c64, ctx, xl))
        diff_fn = getattr(self.problem, "_eval_energy_f64_differentiable", None)
        if callable(diff_fn):
            e_t = diff_fn(x64, i64, c64, ctx, x_lag=xl)
            return float(e_t.detach().item())
        sys_obj: Any = getattr(self.problem, "system", None)
        if sys_obj is not None and getattr(self.problem, "energy_contract", "") == "coupled_smooth":
            return float(sys_obj.energy_f64(x64, i64, c64).item())
        if hasattr(self.problem, "eval_f64"):
            e_t, _, _ = self.problem.eval_f64(x64, i64, c64, ctx, need_grad=False, need_hess_diag=False)
            return float(e_t.detach().item())
        e_t, _, _ = self.problem.eval_f32(
            x64.float(), i64.float(), c64.float(), ctx,
            need_energy=True, need_grad=False, need_hess=False,
        )
        return float(e_t.item()) if e_t is not None else float("inf")

    @torch.no_grad()
    def project_feasible(
        self,
        phys: PhysicsState,
        x_base_f64: torch.Tensor,
        x_prop_f64: torch.Tensor,
        *,
        advance_body: bool = False,
    ) -> ProjectionResult:
        """Project proposal to strictly penetration-free feasible set and extract winning plane normals."""
        x0 = x_base_f64.detach().double()
        xp = x_prop_f64.detach().double()
        pinned = self.pinned
        if bool(pinned.any()):
            xp = torch.where(pinned[:, None], x0, xp)

        if not self.dat_enabled:
            zeros = torch.zeros_like(x0)
            c_mask = torch.zeros(self.num_nodes, dtype=torch.bool, device=self._dev)
            return ProjectionResult(
                x_dat_f64=xp,
                body_positions=phys.body_pos,
                needs_refresh=False,
                clipped_mask=c_mask,
                avg_normals_f64=zeros,
                win_normals_f64=zeros,
                clip_normals_f64=zeros,
            )

        b_tgt = phys.body_target if advance_body else phys.body_pos
        proj = self.problem.project_dat(xp.float(), x0.float(), phys.body_pos, b_tgt, phys.ctx)
        c_mask = proj.clipped_mask.bool()
        # Preserve exact DAT-projected positions (never overwrite sub-1e-7 DAT clamps with unprojected xp)
        x_dat = proj.positions.double()
        avg_nrm = proj.contact_normals.double()
        win_nrm, clip_nrm = extract_winning_dat_normals(
            self.problem, phys.ctx, x0, xp, x_dat, c_mask, avg_nrm,
        )
        return ProjectionResult(
            x_dat_f64=x_dat,
            body_positions=proj.body_positions,
            needs_refresh=bool(proj.needs_refresh),
            clipped_mask=c_mask,
            avg_normals_f64=avg_nrm,
            win_normals_f64=win_nrm,
            clip_normals_f64=clip_nrm,
        )

    def snapshot_context(self, phys: PhysicsState) -> dict[str, Any]:
        ctx = phys.ctx
        if ctx is None:
            return {}
        return {
            "body_curr": ctx.body_curr.clone() if ctx.body_curr is not None else None,
            "body_contact": ctx.body_contact,
            "collision_snapshot": ctx.collision_snapshot,
            "cross_pairs": ctx.cross_pairs,
            "contact_normals": ctx.contact_normals,
        }

    def restore_context(self, phys: PhysicsState, snap: dict[str, Any]) -> None:
        ctx = phys.ctx
        if ctx is None or not snap:
            return
        ctx.body_curr = snap["body_curr"].clone() if snap["body_curr"] is not None else None
        ctx.body_contact = snap["body_contact"]
        ctx.collision_snapshot = snap["collision_snapshot"]
        ctx.cross_pairs = snap["cross_pairs"]
        ctx.contact_normals = snap["contact_normals"]

    @torch.no_grad()
    def sync_feasible_state(
        self,
        phys: PhysicsState,
        x_final_f64: torch.Tensor,
        body_final: torch.Tensor | None,
    ) -> None:
        """Re-synchronize BodyDAT / ContactSnapshot / body_contact after line-search rollback or alpha < 1.

        `BodyDAT.project` calls `self.detect(x_dat)` at `alpha=1.0` when `refresh_interval=1` and resets
        `updates=0`. If 1D line search subsequently selects `alpha < 1.0` or rejects (`alpha = 0`), the
        spatial hash snapshot would otherwise stay anchored at the rejected `x_dat` on the next step.
        """
        ctx = phys.ctx
        if ctx is None or not self.dat_enabled:
            return
        x_f32 = x_final_f64.detach().to(device=self._dev, dtype=torch.float32)
        if ctx.body_dat is not None:
            b_src = body_final if body_final is not None else ctx.body_curr
            if b_src is not None:
                b_f32 = b_src.detach().to(device=self._dev, dtype=torch.float32)
                ctx.body_dat.detect(ctx.body_dat.pack(x_f32, b_f32))
                ctx.collision_snapshot = ctx.body_dat.cloth_snapshot
                ctx.cross_pairs = ctx.body_dat.cross_pairs
                ctx.body_curr = b_f32
                if ctx.body_prev is not None:
                    q_fn = getattr(self.problem, "_query_body_contact", None)
                    if callable(q_fn):
                        ctx.body_contact = q_fn(x_f32, b_f32, ctx.body_prev, ctx, refit=False)
                return
        if ctx.collision_snapshot is not None:
            det = getattr(self.problem, "detector", None)
            scfg = getattr(self.problem, "solver_config", None)
            if det is not None and scfg is not None:
                pairs = det.detect(x_f32, scfg.query_radius, capture=False)
                ctx.collision_snapshot = ContactSnapshot(x_f32.clone(), pairs)


class CoupledSystemOracle:
    """`PhysicsOracle` adapter wrapping a procedural `CoupledSystem` (Cloth/Tet/Rod/ABD/4-Way).

    Enables `UnifiedSolver` and `NPCOv2Trainer` to train directly on `CoupledCurriculumSampler`
    procedural multi-physics scenes (strictly disjoint from OOD benchmark topologies).
    """

    def __init__(
        self,
        system: Any,
        *,
        coarse_levels: int = 2,
        max_coarse: int = 16,
    ) -> None:
        self.system = system
        self._dev = torch.device(system.device)
        self._rest_positions = system.initial_positions.detach().clone()

        x0 = system.initial_positions.detach().float()
        _, _, h_rest = system.eval_all(x0, x0, x0, need_energy=False, need_grad=False, need_hess=True)
        assert h_rest is not None
        v_stiff = ((h_rest[:, 0] + h_rest[:, 1] + h_rest[:, 2]) / 3.0).clamp_min(1e-6)
        raw_graph = build_foundation_graph(
            system.adjacency,
            int(system.num_nodes),
            multigrid=True,
            coarse_levels=int(coarse_levels),
            coarsen_mode="stiffness_twin_amg",
            target_coarsen_ratio=10.0,
            vertex_stiffness=v_stiff,
            amg_ratio_threshold=10.0,
        )
        assert isinstance(raw_graph, MultigridMeshGraph)
        self._graph: MultigridMeshGraph = raw_graph
        self._deg = (self._graph.row_ptr[1:] - self._graph.row_ptr[:-1]).to(device=self._dev, dtype=torch.float32)

        self._sa_cache = SAAMGStateCache(max_entries=16)
        self._sa_cache.get_or_build(
            self._graph,
            self._rest_positions,
            h_rest,
            system.inertia_diag,
            max_coarse=int(max_coarse),
            is_cold_start=True,
        )

    @property
    def num_nodes(self) -> int:
        return int(self.system.num_nodes)

    @property
    def device(self) -> torch.device:
        return self._dev

    @property
    def pinned(self) -> torch.Tensor:
        return self.system.pinned

    @property
    def inertia_diag(self) -> torch.Tensor:
        return self.system.inertia_diag

    @property
    def rest_positions(self) -> torch.Tensor:
        return self._rest_positions

    @property
    def dat_enabled(self) -> bool:
        return getattr(self.system, "rigid_dat", None) is not None

    @property
    def moving_body(self) -> bool:
        return False

    @property
    def step_cap_contact(self) -> float:
        return 0.08

    @property
    def mesh_graph(self) -> MultigridMeshGraph:
        return self._graph

    @property
    def vertex_degree(self) -> torch.Tensor:
        return self._deg

    @property
    def sa_cache(self) -> SAAMGStateCache:
        return self._sa_cache

    def reset_frame_caches(self) -> None:
        for st in self._sa_cache._by_graph.values():
            st.step_in_frame.zero_()
            st.contact_cooldown.zero_()

    @torch.no_grad()
    def make_physics_state(
        self,
        x_curr: torch.Tensor | None = None,
        v_curr: torch.Tensor | None = None,
    ) -> PhysicsState:
        x_c32 = (
            self.system.initial_positions.detach().to(device=self._dev, dtype=torch.float32)
            if x_curr is None
            else x_curr.detach().to(device=self._dev, dtype=torch.float32)
        )
        v_c32 = (
            self.system.initial_velocity.detach().to(device=self._dev, dtype=torch.float32)
            if v_curr is None
            else v_curr.detach().to(device=self._dev, dtype=torch.float32)
        )
        inertial32 = x_c32 + float(self.system.dt) * v_c32
        x64 = inertial32.detach().double()
        if bool(self.pinned.any()):
            x64 = torch.where(self.pinned[:, None], x_c32.double(), x64)
        return PhysicsState(
            x=x64,
            x_prev=x_c32.double(),
            v_prev=v_c32.double(),
            inertial=inertial32.detach().double(),
            x_lag=x64.clone(),
            body_pos=None,
            body_target=None,
            pin_targets=None,
            ctx=None,
            cached_eval=None,
        )

    def advance_moving_bodies(self, phys: PhysicsState) -> bool:
        del phys
        return False

    @torch.no_grad()
    def evaluate(
        self,
        phys: PhysicsState,
        x_f64: torch.Tensor,
        *,
        x_lag: torch.Tensor | None = None,
    ) -> OracleEval:
        del x_lag
        x32 = x_f64.detach().to(device=self._dev, dtype=torch.float32)
        i32 = phys.inertial.detach().to(device=self._dev, dtype=torch.float32)
        c32 = phys.x_prev.detach().to(device=self._dev, dtype=torch.float32)
        e32, g32, h6 = self.system.eval_all(x32, i32, c32, need_energy=True, need_grad=True, need_hess=True)
        assert g32 is not None and h6 is not None
        e_val = float(self.system.energy_f64(x_f64.detach().double(), phys.inertial, phys.x_prev).item()) if hasattr(
            self.system, "energy_f64"
        ) else float(e32.item())

        cpack: DynamicContactPack | None = None
        ipc_eng = getattr(self.system, "surface_ipc_engine", None)
        if ipc_eng is not None:
            abd_h12 = getattr(self.system, "last_abd_contact_hess12", None)
            cpack = extract_surface_ipc_contact_pack(
                ipc_eng,
                x32,
                c32,
                x_lag_global=phys.x_lag.detach().float() if phys.x_lag is not None else None,
                abd_contact_h12=abd_h12,
            )
        abd_sys = getattr(self.system, "abd", None)
        slices = getattr(self.system, "slices", None)
        if abd_sys is not None and isinstance(slices, dict) and "abd" in slices:
            sl_abd = slices["abd"].sl
            abd_offset = int(sl_abd.start or 0)
            jpack = extract_abd_joint_contact_pack(abd_sys, x32[sl_abd], node_offset=abd_offset)
            cpack = merge_contact_packs(cpack, jpack)

        return OracleEval(
            energy=e_val,
            grad_f64=g32.detach().double().masked_fill(self.pinned[:, None], 0.0),
            hess6_f32=h6.detach().float(),
            contact_pack=cpack,
        )

    @torch.no_grad()
    def evaluate_lagged_energy(
        self,
        phys: PhysicsState,
        x_f64: torch.Tensor,
        *,
        x_lag: torch.Tensor | None = None,
    ) -> float:
        del x_lag
        if hasattr(self.system, "energy_f64"):
            return float(self.system.energy_f64(x_f64.detach().double(), phys.inertial, phys.x_prev).item())
        e32, _, _ = self.system.eval_all(
            x_f64.detach().float(),
            phys.inertial.detach().float(),
            phys.x_prev.detach().float(),
            need_energy=True,
            need_grad=False,
            need_hess=False,
        )
        return float(e32.item()) if e32 is not None else float("inf")

    @torch.no_grad()
    def project_feasible(
        self,
        phys: PhysicsState,
        x_base_f64: torch.Tensor,
        x_prop_f64: torch.Tensor,
        *,
        advance_body: bool = False,
    ) -> ProjectionResult:
        del advance_body
        x0 = x_base_f64.detach().double()
        xp = torch.where(self.pinned[:, None], x0, x_prop_f64.detach().double())
        if getattr(self.system, "rigid_dat", None) is not None:
            res = self.system.project_dat(xp.float(), x0.float())
            xd = res.positions.detach().double()
            if bool(self.pinned.any()):
                xd = torch.where(self.pinned[:, None], x0, xd)
            waste = xp - xd
            w_len = waste.norm(dim=-1, keepdim=True)
            clipped = w_len.squeeze(-1) > 1e-7
            n_clip = torch.where(w_len > 1e-12, waste / w_len.clamp_min(1e-12), torch.zeros_like(waste))
            return ProjectionResult(
                x_dat_f64=xd,
                body_positions=phys.body_pos,
                needs_refresh=False,
                clipped_mask=clipped,
                avg_normals_f64=n_clip,
                win_normals_f64=n_clip,
                clip_normals_f64=n_clip,
            )
        zeros = torch.zeros_like(xp)
        return ProjectionResult(
            x_dat_f64=xp,
            body_positions=phys.body_pos,
            needs_refresh=False,
            clipped_mask=torch.zeros(self.num_nodes, dtype=torch.bool, device=self._dev),
            avg_normals_f64=zeros,
            win_normals_f64=zeros,
            clip_normals_f64=zeros,
        )

    def snapshot_context(self, phys: PhysicsState) -> dict[str, Any]:
        del phys
        return {}

    def restore_context(self, phys: PhysicsState, snap: dict[str, Any]) -> None:
        del phys, snap

    def sync_feasible_state(
        self,
        phys: PhysicsState,
        x_final_f64: torch.Tensor,
        body_final: torch.Tensor | None,
    ) -> None:
        del phys, x_final_f64, body_final


class FoundationSolverOracle:
    """Unified `PhysicsOracle` wrapping Original NeDO's `Model` / `Energy` / `BodyContactQuery` / `DAT`.

    Guarantees 100% train-inference forward parity between `NPCOv2Trainer` (`UnifiedSolver`) and
    Original NeDO's `run_rollout` (`Solver` + `NPCOv2OptimizerAdapter`), including the MM isotropic
    tangential friction majorizer (`friction_majorizer=True`), `BodyContactQuery`, and cloth `DAT`.
    """

    def __init__(
        self,
        model: Any,
        body_faces: torch.Tensor | None = None,
        *,
        solver_config: Any | None = None,
        energy: Any | None = None,
        friction_majorizer: bool = True,
        edge_eps: float = 1e-5,
    ) -> None:
        from dataclasses import replace as dc_replace

        from ..collision.body import BodyContactQuery
        from ..collision.dat import DAT
        from ..collision.hash import Detector, SurfaceDetector
        from ..config import SolverConfig
        from ..energy import Energy, TetEnergy
        from ..energy.cloth_hessian import add_contact_hessian6, cloth_block_hessian6
        from ..energy.tet_hessian import eval_batched_tet_packed
        from ..state import ContactPairs

        self.model = model
        self.cfg = solver_config if solver_config is not None else SolverConfig()
        volumetric = model.tets is not None
        if energy is not None:
            self.energy = energy
        else:
            base_energy = Energy(model, self.cfg)
            self.energy = TetEnergy(base_energy) if volumetric else base_energy
        self.friction_majorizer = bool(friction_majorizer)
        self.edge_eps = float(edge_eps)
        self._dev = model.rest.device
        self._n = int(len(model.rest))
        self._rest = model.rest.detach().float().contiguous()
        self._pinned = model.pinned.to(device=self._dev, dtype=torch.bool)
        self._pin_indices = self._pinned.nonzero().flatten()
        self._has_pins = int(self._pin_indices.numel()) > 0
        self._dt = float(model.config.dt)
        self._inertia = (model.vertex_mass.to(device=self._dev, dtype=torch.float32) / max(self._dt * self._dt, 1e-12)).contiguous()
        self._empty_pairs = ContactPairs(
            *(torch.empty(0, dtype=torch.int32, device=self._dev) for _ in range(4))
        )

        self._cloth_block_hessian6 = cloth_block_hessian6
        self._add_contact_hessian6 = add_contact_hessian6
        self._eval_batched_tet_packed = eval_batched_tet_packed
        self._tet_cache: tuple[Any, ...] | None = None

        if body_faces is not None and len(body_faces) > 0:
            self.body_query: Any | None = BodyContactQuery(body_faces.to(self._dev))
        else:
            self.body_query = None

        det_cfg = (
            dc_replace(self.cfg, vt_buffer_size=None, ee_buffer_size=None)
            if bool(self.cfg.dat)
            else self.cfg
        )
        self.detector = SurfaceDetector(model, det_cfg) if volumetric else Detector(model, det_cfg)
        if bool(self.cfg.dat):
            self.dat: Any | None = DAT(model, query_radius=float(self.cfg.query_radius), gamma=float(self.cfg.dat_gamma))
            self._detect_radius = float(self.cfg.query_radius)
            self._step_cap_contact = max(0.01, 2.0 * float(self.dat.gamma) * float(self.dat.query_radius))
        else:
            self.dat = None
            self._detect_radius = float(model.config.cloth_contact_radius)
            bbox_diag = float((self._rest.amax(dim=0) - self._rest.amin(dim=0)).norm().item())
            self._step_cap_contact = min(0.25, max(0.12, 0.25 * bbox_diag))

        # Build identical `stiffness_twin_amg` MultigridMeshGraph as `NPCOv2OptimizerAdapter.build_graph`
        with torch.no_grad():
            h0, inert0 = self._compute_block_hessian(self._rest, body_contact=None, cloth_pairs=None, current=None)
            vstiff = (h0[:, 0] + h0[:, 1] + h0[:, 2]).clamp_min(1e-6)
        loops = torch.arange(self._n, device=self._dev).expand(2, -1)
        g_edges = model.edges if model.graph_edges is None else model.graph_edges
        edges_cat = torch.cat((g_edges.T, g_edges.T.flip(0), loops), dim=1)
        raw = build_foundation_graph(
            edges_cat,
            self._n,
            multigrid=True,
            coarse_levels=2,
            coarsen_mode="stiffness_twin_amg",
            target_coarsen_ratio=10.0,
            vertex_stiffness=vstiff,
            amg_ratio_threshold=10.0,
        )
        assert isinstance(raw, MultigridMeshGraph)
        self._graph = raw
        self._deg = (raw.row_ptr[1:] - raw.row_ptr[:-1]).to(device=self._dev, dtype=torch.float32)
        self._sa_cache = SAAMGStateCache(max_entries=8)
        # Pre-seed SA-AMG rest stiffness from pure contact-free elastic rest Hessian (matches Solver.__init__)
        self._sa_cache.get_or_build(
            self._graph,
            self._rest,
            h0,
            inert0,
            max_coarse=adaptive_max_coarse(self._n),
            is_cold_start=False,
        )

    @property
    def num_nodes(self) -> int:
        return self._n

    @property
    def device(self) -> torch.device:
        return self._dev

    @property
    def pinned(self) -> torch.Tensor:
        return self._pinned

    @property
    def inertia_diag(self) -> torch.Tensor:
        return self._inertia

    @property
    def rest_positions(self) -> torch.Tensor:
        return self._rest

    @property
    def dat_enabled(self) -> bool:
        return self.dat is not None

    @property
    def moving_body(self) -> bool:
        return False

    @property
    def step_cap_contact(self) -> float:
        return self._step_cap_contact

    @property
    def mesh_graph(self) -> MultigridMeshGraph:
        return self._graph

    @property
    def vertex_degree(self) -> torch.Tensor:
        return self._deg

    @property
    def sa_cache(self) -> SAAMGStateCache:
        return self._sa_cache

    def reset_frame_caches(self) -> None:
        for st in self._sa_cache._by_graph.values():
            st.step_in_frame.zero_()
            st.contact_cooldown.zero_()

    def advance_moving_bodies(self, phys: PhysicsState) -> bool:
        del phys
        return False

    @torch.no_grad()
    def _compute_block_hessian(
        self,
        candidate: torch.Tensor,
        *,
        body_contact: Any | None,
        cloth_pairs: Any | None,
        current: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m = self.model
        if m.tets is not None:
            if self._tet_cache is None:
                tm = m.tet_material
                scale = m.tet_stiffness_scale
                if scale is None:
                    scale = torch.ones(len(m.tets), dtype=candidate.dtype, device=self._dev)
                mu_base, lam_base = tm.lame
                mu = (scale * float(mu_base)).contiguous()
                lam = (scale * float(lam_base)).contiguous()
                nv = self._n
                nt = len(m.tets)
                dt_v = candidate.new_full((nv,), self._dt)
                grav_v = candidate.new_full((nv,), float(m.config.gravity))
                has_g_v = torch.zeros(nv, dtype=torch.int32, device=self._dev)
                gy_v = candidate.new_zeros((nv,))
                v_lens = torch.tensor([nv], dtype=torch.int64, device=self._dev)
                t_lens = torch.tensor([nt], dtype=torch.int64, device=self._dev)
                tets_i32 = m.tets.to(torch.int32).contiguous()
                self._tet_cache = (dt_v, grav_v, has_g_v, gy_v, tets_i32, mu, lam, v_lens, t_lens)
            dt_v, grav_v, has_g_v, gy_v, tets_i32, mu, lam, v_lens, t_lens = self._tet_cache
            _, _, hess6 = self._eval_batched_tet_packed(
                candidate, candidate, candidate, m.vertex_mass, dt_v, grav_v, has_g_v, gy_v,
                tets_i32, m.tet_dm_inverse, m.tet_volume, mu, lam, v_lens, t_lens,
                need_energy=False, need_grad=False, need_hess=True,
            )
            assert hess6 is not None
            self._add_contact_hessian6(
                m, candidate, hess6,
                body_contact=body_contact,
                cloth_pairs=cloth_pairs,
                edge_epsilon=self.edge_eps,
                current=current,
                friction_majorizer=self.friction_majorizer,
            )
            return hess6, self._inertia
        hess6, inert = self._cloth_block_hessian6(
            m, candidate,
            body_contact=body_contact,
            cloth_pairs=cloth_pairs,
            edge_epsilon=self.edge_eps,
            current=current,
            friction_majorizer=self.friction_majorizer,
        )
        return hess6, inert

    @torch.no_grad()
    def make_physics_state(
        self,
        x_prev: torch.Tensor,
        v_prev: torch.Tensor,
        *,
        body_curr: torch.Tensor | None = None,
        body_next: torch.Tensor | None = None,
        pin_targets: torch.Tensor | None = None,
    ) -> PhysicsState:
        import math

        x0 = x_prev.detach().to(device=self._dev, dtype=torch.float32).contiguous()
        v0 = v_prev.detach().to(device=self._dev, dtype=torch.float32).contiguous()
        dt = self._dt
        damp = math.exp(-float(self.model.config.damping_rate) * dt) if float(self.model.config.damping_rate) else 1.0
        x_inertial = x0 + (dt * damp) * v0
        x_inertial[:, 1] -= float(self.model.config.gravity) * (dt * dt)
        if self._has_pins and pin_targets is not None:
            pt = pin_targets.detach().to(device=self._dev, dtype=torch.float32)
            x_inertial[self._pin_indices] = pt
        elif self._has_pins:
            x_inertial[self._pin_indices] = x0[self._pin_indices]

        body_contact = None
        if self.body_query is not None and body_next is not None:
            bn = body_next.detach().to(device=self._dev, dtype=torch.float32)
            bc = body_curr.detach().to(device=self._dev, dtype=torch.float32) if body_curr is not None else bn
            body_contact = self.body_query.query(x0, bn, bc)

        if self.dat is not None:
            snap = ContactSnapshot(x0.detach().clone(), self.detector.detect(x0, self._detect_radius))
            cand = x0.detach().clone()
            proj = self.dat.project(snap, x_inertial, cand)
            cand = proj.positions.detach()
            if bool(proj.needs_refresh[0]):
                snap = ContactSnapshot(cand.detach().clone(), self.detector.detect(cand, self._detect_radius))
        else:
            if float(self.model.config.cloth_contact_stiffness) == 0.0:
                snap = ContactSnapshot(x_inertial.detach().clone(), self._empty_pairs)
            else:
                snap = ContactSnapshot(x_inertial.detach().clone(), self.detector.detect(x_inertial, self._detect_radius))
            cand = x_inertial.detach().clone()

        if self._has_pins and pin_targets is not None:
            cand[self._pin_indices] = pin_targets.detach().to(device=self._dev, dtype=torch.float32)

        ctx = {
            "body_contact": body_contact,
            "collision_snapshot": snap,
            "pin_targets": pin_targets.detach().to(device=self._dev, dtype=torch.float32) if pin_targets is not None else None,
        }
        return PhysicsState(
            x=cand.double(),
            x_prev=x0.double(),
            v_prev=v0.double(),
            inertial=x_inertial.double(),
            x_lag=cand.double().clone(),
            body_pos=body_next.detach().to(device=self._dev, dtype=torch.float32) if body_next is not None else None,
            ctx=ctx,
        )

    @torch.no_grad()
    def evaluate(
        self,
        phys: PhysicsState,
        x_f64: torch.Tensor,
        *,
        x_lag: torch.Tensor | None = None,
    ) -> OracleEval:
        del x_lag
        ctx = phys.ctx
        assert isinstance(ctx, dict)
        x32 = x_f64.detach().to(device=self._dev, dtype=torch.float32)
        i32 = phys.inertial.detach().to(device=self._dev, dtype=torch.float32)
        c32 = phys.x_prev.detach().to(device=self._dev, dtype=torch.float32)
        bc = ctx["body_contact"]
        pairs = ctx["collision_snapshot"].contacts
        e_t, _ = self.energy.evaluate(x32, i32, c32, bc, cloth_pairs=pairs)
        g32 = self.energy.gradient(x32, i32, c32, bc, cloth_pairs=pairs)
        h6, _ = self._compute_block_hessian(x32, body_contact=bc, cloth_pairs=pairs, current=c32)
        return OracleEval(
            energy=float(e_t.item()),
            grad_f64=g32.detach().double().masked_fill(self._pinned[:, None], 0.0),
            hess6_f32=h6.detach().float(),
            contact_pack=None,
        )

    @torch.no_grad()
    def evaluate_lagged_energy(
        self,
        phys: PhysicsState,
        x_f64: torch.Tensor,
        *,
        x_lag: torch.Tensor | None = None,
    ) -> float:
        del x_lag
        ctx = phys.ctx
        assert isinstance(ctx, dict)
        x32 = x_f64.detach().to(device=self._dev, dtype=torch.float32)
        i32 = phys.inertial.detach().to(device=self._dev, dtype=torch.float32)
        c32 = phys.x_prev.detach().to(device=self._dev, dtype=torch.float32)
        e_t, _ = self.energy.evaluate(x32, i32, c32, ctx["body_contact"], cloth_pairs=ctx["collision_snapshot"].contacts)
        return float(e_t.item())

    @torch.no_grad()
    def project_feasible(
        self,
        phys: PhysicsState,
        x_base_f64: torch.Tensor,
        x_prop_f64: torch.Tensor,
        *,
        advance_body: bool = False,
    ) -> ProjectionResult:
        del advance_body
        ctx = phys.ctx
        assert isinstance(ctx, dict)
        x0 = x_base_f64.detach().double()
        xp = x_prop_f64.detach().double()
        if self._has_pins:
            pt = ctx.get("pin_targets")
            if pt is not None:
                xp = xp.clone()
                xp[self._pin_indices] = pt.double()
            else:
                xp = torch.where(self._pinned[:, None], x0, xp)

        if self.dat is not None:
            proj = self.dat.project(ctx["collision_snapshot"], xp.float(), x0.float())
            xd = proj.positions.detach().double()
            if self._has_pins:
                pt = ctx.get("pin_targets")
                if pt is not None:
                    xd[self._pin_indices] = pt.double()
                else:
                    xd = torch.where(self._pinned[:, None], x0, xd)
            needs_ref = bool(proj.needs_refresh[0])
            if needs_ref:
                ctx["collision_snapshot"] = ContactSnapshot(
                    xd.float().detach().clone(), self.detector.detect(xd.float(), self._detect_radius),
                )
            waste = xp - xd
            w_len = waste.norm(dim=-1, keepdim=True)
            clipped = w_len.squeeze(-1) > 1e-7
            n_clip = torch.where(w_len > 1e-12, waste / w_len.clamp_min(1e-12), torch.zeros_like(waste))
            return ProjectionResult(
                x_dat_f64=xd,
                body_positions=phys.body_pos,
                needs_refresh=needs_ref,
                clipped_mask=clipped,
                avg_normals_f64=n_clip,
                win_normals_f64=n_clip,
                clip_normals_f64=n_clip,
            )

        zeros = torch.zeros_like(xp)
        return ProjectionResult(
            x_dat_f64=xp,
            body_positions=phys.body_pos,
            needs_refresh=False,
            clipped_mask=torch.zeros(self._n, dtype=torch.bool, device=self._dev),
            avg_normals_f64=zeros,
            win_normals_f64=zeros,
            clip_normals_f64=zeros,
        )

    def snapshot_context(self, phys: PhysicsState) -> dict[str, Any]:
        ctx = phys.ctx
        if isinstance(ctx, dict):
            return {"collision_snapshot": ctx["collision_snapshot"]}
        return {}

    def restore_context(self, phys: PhysicsState, snap: dict[str, Any]) -> None:
        ctx = phys.ctx
        if isinstance(ctx, dict) and "collision_snapshot" in snap:
            ctx["collision_snapshot"] = snap["collision_snapshot"]

    def sync_feasible_state(
        self,
        phys: PhysicsState,
        x_final_f64: torch.Tensor,
        body_final: torch.Tensor | None,
    ) -> None:
        del phys, x_final_f64, body_final
