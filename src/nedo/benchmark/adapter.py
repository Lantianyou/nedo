"""Benchmark adapter bridging canonical ``nedo.solver`` to locked ``nedo.bench_v2``.

This is the ONLY module in the codebase that bridges core ``nedo.solver`` and locked
``nedo.bench_v2`` (plus ``HOIBenchProblem`` / ``CoupledHOIBenchProblem`` subclasses).
"""
from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import torch

from ..bench_v2.problem import BenchProblem, ClothIPCProblem, CoupledSmoothProblem, FrameControl, StepContext
from ..bench_v2.solvers import StepOutcome, _DATTracker, _init_candidate
from ..kernels.dynamic_contact import HOIFusedPhysicsEngine
from ..kernels.exact_hvp import (
    ExactHVPStaticData,
    apply_warp_exact_hvp_batched,
    build_exact_hvp_static,
    pack_cloth_dynamic_contacts,
)
from ..network.checkpoint import load_npco_v2_checkpoint
from ..network.npco import ProposalNetwork
from ..numerics.coarsening import MultigridMeshGraph, build_graph
from ..numerics.dynamic_contact_amg import DynamicContactPack, extract_problem_contact_pack
from ..numerics.sa_amg import SAAMGStateCache
from ..solver.config import NPCOv2Config, SolverBudget, StepPolicy
from ..solver.oracle import adaptive_max_coarse, extract_winning_dat_normals
from ..solver.state import FrameTelemetry, OptimizerState, OracleEval, PhysicsState, ProjectionResult
from ..solver.unified import UnifiedSolver
from ..state import ContactSnapshot


class _DATTrackerBridge:
    """Thin ``DATTrackerProtocol`` bridge delegating to ``bench_v2._DATTracker``."""

    def __init__(self, inner: _DATTracker) -> None:
        self._inner = inner

    def record(
        self,
        x_base: torch.Tensor,
        x_prop: torch.Tensor,
        x_dat: torch.Tensor,
        clipped_mask: torch.Tensor,
        normals: torch.Tensor,
        needs_refresh: bool,
        e_before: float,
        e_after: float,
    ) -> None:
        self._inner.record(x_base, x_prop, x_dat, clipped_mask, normals, needs_refresh, e_before, e_after)


class BenchProblemOracle:
    """Concrete ``PhysicsOracle`` wrapping any ``BenchProblem`` or ``HOIBenchProblem``."""

    def __init__(
        self,
        problem: BenchProblem,
        *,
        coarse_levels: int = 2,
        max_coarse: int | None = None,
        preserve_unclipped_f64: bool = True,
        step_policy_override: StepPolicy | None = None,
    ) -> None:
        self.problem = problem
        self._dev = torch.device(problem.device)
        self._preserve_unclipped_f64 = bool(preserve_unclipped_f64)
        self._step_policy = step_policy_override if step_policy_override is not None else StepPolicy()
        self._rest_positions = problem.initial_positions.detach().clone()
        self._amg_dirty: bool = False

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
        raw_graph = build_graph(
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

        n_coarse = adaptive_max_coarse(problem.num_nodes) if max_coarse is None else int(max_coarse)
        self._sa_cache = SAAMGStateCache(max_entries=16)
        self._rest_h6 = h_rest.detach().clone()
        self._max_coarse = n_coarse

        self._step_cap_contact = 0.04
        if problem.dat_enabled:
            q_r = float(problem.manifest.material_params.get("query_radius", 0.02))
            gam = float(problem.manifest.material_params.get("dat_gamma", 0.85))
            self._step_cap_contact = max(0.02, 0.5 * gam * q_r)

        self._hoi_fused: HOIFusedPhysicsEngine | None = None
        self._hoi_cpack: DynamicContactPack | None = None
        self._hoi_lag_x: torch.Tensor | None = None
        eng_fn = getattr(problem, "get_fused_engine", None)
        if self._dev.type == "cuda" and callable(eng_fn):
            eng = eng_fn()
            if isinstance(eng, HOIFusedPhysicsEngine) and bool(eng.supports_problem):
                self._hoi_fused = eng
                self._hoi_cpack = eng.build_static_contact_pack()

        self._exact_hvp_static: ExactHVPStaticData | None = self._build_exact_hvp_static_if_eligible(problem)

    def _build_exact_hvp_static_if_eligible(self, problem: BenchProblem) -> ExactHVPStaticData | None:
        """Build cached Warp FP64 Exact HVP data ONLY when 100% of active terms are covered."""
        if isinstance(problem, ClothIPCProblem):
            return build_exact_hvp_static(
                num_nodes=problem.num_nodes,
                pinned=problem.pinned,
                device=self._dev,
                cloth_model=problem.model,
                cloth_offset=0,
            )
        if isinstance(problem, CoupledSmoothProblem):
            sys = problem.system
            if (
                getattr(sys, "abd", None) is not None
                or getattr(sys, "rod", None) is not None
                or getattr(sys, "surface_ipc_engine", None) is not None
                or bool(getattr(sys, "body_vertex_couplings", ()))
            ):
                return None
            tet = getattr(sys, "tet", None)
            if tet is not None and float(getattr(tet, "ground_stiffness", 0.0)) > 0.0:
                return None
            cloth = getattr(sys, "cloth_model", None)
            slices = getattr(sys, "slices", {})
            return build_exact_hvp_static(
                num_nodes=problem.num_nodes,
                pinned=problem.pinned,
                device=self._dev,
                cloth_model=cloth,
                cloth_offset=int(slices["cloth"].start) if (cloth is not None and "cloth" in slices) else 0,
                tet_system=tet,
                tet_offset=int(slices["tet"].start) if (tet is not None and "tet" in slices) else 0,
                vertex_springs=list(getattr(sys, "vertex_spring_couplings", ())),
            )
        return None

    @property
    def supports_exact_hvp(self) -> bool:
        return self._exact_hvp_static is not None

    @torch.no_grad()
    def apply_exact_hvp_batched(self, phys: PhysicsState, V_f64: torch.Tensor) -> torch.Tensor | None:
        """Compute exact batched FP64 Warp HVP ``H(x; x_lag) @ V``; returns ``None`` on uncovered scenes."""
        if self._exact_hvp_static is None:
            return None
        contacts = None
        if isinstance(self.problem, ClothIPCProblem):
            ctx = phys.ctx
            body_contact = ctx.body_contact if ctx is not None else None
            cloth_pairs = (
                ctx.collision_snapshot.contacts
                if (ctx is not None and ctx.collision_snapshot is not None)
                else None
            )
            contacts = pack_cloth_dynamic_contacts(self.problem.model, body_contact, cloth_pairs, self._dev)
        return apply_warp_exact_hvp_batched(
            self._exact_hvp_static,
            phys.x,
            phys.x_prev,
            V_f64,
            x_lag_f64=phys.x_lag,
            contacts=contacts,
            layout="N3B",
        )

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
    def step_policy(self) -> StepPolicy:
        return self._step_policy

    @property
    def mesh_graph(self) -> MultigridMeshGraph:
        return self._graph

    @property
    def vertex_degree(self) -> torch.Tensor:
        return self._deg

    @property
    def sa_cache(self) -> SAAMGStateCache:
        # Direct neural updates never need the numerical coarse solver.
        if not self._sa_cache._by_graph:
            self._sa_cache.get_or_build(
                self._graph,
                self._rest_positions,
                self._rest_h6,
                self.inertia_diag,
                max_coarse=self._max_coarse,
                is_cold_start=True,
            )
        return self._sa_cache

    @property
    def amg_dirty(self) -> bool:
        return self._amg_dirty

    def clear_amg_dirty(self) -> None:
        self._amg_dirty = False

    def reset_frame_caches(self) -> None:
        for st in self._sa_cache._by_graph.values():
            st.step_in_frame.zero_()
            st.contact_cooldown.zero_()

    def invalidate_caches(self) -> None:
        self._hoi_lag_x = None
        self._amg_dirty = True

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
        """Build master FP64 ``PhysicsState`` for a new simulation frame."""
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
            cached_energy=None,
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
                phys.cached_energy = None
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
            res = fn(self.problem.dt)
            assert isinstance(res, torch.Tensor)
            return res.detach().to(device=self._dev, dtype=torch.float64).contiguous()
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
                assert isinstance(e_t, torch.Tensor)
                g64 = torch.autograd.grad(e_t, x_req, create_graph=False)[0].detach()
            e_val = float(e_t.detach().item())
            _, _, h6 = self.problem.eval_f32(
                x64.float(),
                i64.float(),
                c64.float(),
                ctx,
                need_energy=False,
                need_grad=False,
                need_hess=True,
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
                x64.float(),
                i64.float(),
                c64.float(),
                ctx,
                need_energy=True,
                need_grad=True,
                need_hess=True,
            )
            assert e_t is not None and g32 is not None and h32 is not None
            e_val = float(e_t.detach().item())
            g64 = g32.detach().double()
            h6_f32 = h32.detach().float()

        cpack: DynamicContactPack | None = extract_problem_contact_pack(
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
        """Evaluate scalar fixed-lag energy ``E(x; x_lag)`` in FP64."""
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
            return float(
                self._hoi_fused.eval_lagged_energy_single_f64(
                    x64.contiguous(), i64.contiguous(), c64.contiguous(), targets64
                )
            )

        eval_lagged_fn = getattr(self.problem, "eval_lagged_energy_f64", None)
        if callable(eval_lagged_fn) and xl is not None:
            res = eval_lagged_fn(x64, i64, c64, ctx, xl)
            return float(res.item() if isinstance(res, torch.Tensor) else res)
        diff_fn = getattr(self.problem, "_eval_energy_f64_differentiable", None)
        if callable(diff_fn):
            e_t = diff_fn(x64, i64, c64, ctx, x_lag=xl)
            assert isinstance(e_t, torch.Tensor)
            return float(e_t.detach().item())
        sys_obj: Any = getattr(self.problem, "system", None)
        if sys_obj is not None and getattr(self.problem, "energy_contract", "") == "coupled_smooth":
            return float(sys_obj.energy_f64(x64, i64, c64).item())
        if hasattr(self.problem, "eval_f64"):
            e_t, _, _ = self.problem.eval_f64(x64, i64, c64, ctx, need_grad=False, need_hess_diag=False)
            return float(e_t.detach().item())
        e_t, _, _ = self.problem.eval_f32(
            x64.float(),
            i64.float(),
            c64.float(),
            ctx,
            need_energy=True,
            need_grad=False,
            need_hess=False,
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

        ctx = phys.ctx
        body_contact = ctx.body_contact if ctx is not None else None
        cloth_pairs = (
            ctx.collision_snapshot.contacts
            if (ctx is not None and ctx.collision_snapshot is not None)
            else None
        )
        mdl = getattr(self.problem, "model", None)
        faces = getattr(mdl, "faces", None) if mdl is not None else None
        edges = getattr(mdl, "edges", None) if mdl is not None else None

        win_nrm, clip_nrm = extract_winning_dat_normals(
            x0,
            xp,
            x_dat,
            c_mask,
            avg_nrm,
            body_contact=body_contact,
            cloth_pairs=cloth_pairs,
            faces=faces,
            edges=edges,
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

        ``BodyDAT.project`` calls ``self.detect(x_dat)`` at ``alpha=1.0`` when ``refresh_interval=1`` and resets
        ``updates=0``. If 1D line search subsequently selects ``alpha < 1.0`` or rejects (``alpha = 0``), the
        spatial hash snapshot would otherwise stay anchored at the rejected ``x_dat`` on the next step.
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


class NPCOv2BenchSolver:
    """``BenchSolver``-compatible adapter wrapping ``UnifiedSolver`` + ``BenchProblemOracle``."""

    def __init__(
        self,
        model: ProposalNetwork | None,
        cfg: NPCOv2Config | None = None,
        *,
        name: str = "npco_v2",
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.cfg = cfg if cfg is not None else NPCOv2Config()
        self.solver = UnifiedSolver(model=model, cfg=self.cfg)
        self.name = name
        self.is_learned = model is not None
        self.checkpoint_metadata: dict[str, Any] = dict(metadata) if metadata is not None else {}
        self._oracle_cache: dict[str, BenchProblemOracle] = {}
        self._active_oracle: BenchProblemOracle | None = None
        self._opt_state: OptimizerState | None = None
        self.last_telemetry: FrameTelemetry | None = None

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str | Path,
        device: torch.device | str = "cuda",
        *,
        name: str | None = None,
        use_ema: bool | Literal["auto"] = "auto",
        cfg_overrides: Mapping[str, Any] | None = None,
    ) -> NPCOv2BenchSolver:
        """Load an NPCO v2 checkpoint and return a configured ``NPCOv2BenchSolver``."""
        path = Path(ckpt_path)
        model, cfg, meta = load_npco_v2_checkpoint(
            path,
            device=device,
            use_ema=use_ema,
            eval_mode=True,
        )
        if cfg_overrides:
            cfg = dataclasses.replace(cfg, **dict(cfg_overrides))
        return cls(model, cfg, name=name or path.stem, metadata=meta)

    @classmethod
    def build_no_gnn_control(
        cls,
        cfg: NPCOv2Config | None = None,
        *,
        name: str = "npco_v2_no_gnn",
    ) -> NPCOv2BenchSolver:
        """Build the classical Tier-0/Tier-1 2D control solver (``model=None``, ``subspace_mode='num_2d'``)."""
        base = NPCOv2Config(subspace_mode="num_2d") if cfg is None else dataclasses.replace(cfg, subspace_mode="num_2d")
        return cls(None, base, name=name)

    def reset_scene(self, problem: BenchProblem) -> None:
        sid = problem.manifest.scene_id
        oracle = self._oracle_cache.get(sid)
        if oracle is None or oracle.problem is not problem:
            oracle = BenchProblemOracle(problem)
            self._oracle_cache[sid] = oracle
        else:
            oracle.invalidate_caches()
        self.solver.invalidate_caches()
        self._active_oracle = oracle
        latent_dim = self.solver.model.latent_dim if self.solver.model is not None else self.cfg.latent_dim
        self._opt_state = OptimizerState.zeros(problem.num_nodes, latent_dim, problem.device)

    @torch.no_grad()
    def solve_step(
        self,
        problem: BenchProblem,
        x_curr: torch.Tensor,
        v_curr: torch.Tensor,
        body_curr: torch.Tensor | None,
        ctrl: FrameControl,
        ctx: StepContext,
        *,
        K: int = 15,
        wall_budget_ms: float | None = None,
        target_eps: float | None = None,
        e_init_ref: float | None = None,
        e_star_ref: float | None = None,
    ) -> StepOutcome:
        if self._active_oracle is None or self._active_oracle.problem is not problem:
            self.reset_scene(problem)
        assert self._active_oracle is not None and self._opt_state is not None

        tracker = _DATTracker(~problem.pinned) if problem.dat_enabled else None
        phys = self._active_oracle.make_physics_state(x_curr, v_curr, body_curr, ctrl, ctx, tracker=tracker)
        budget = SolverBudget(
            K=int(K),
            wall_budget_ms=wall_budget_ms,
            target_eps=target_eps,
            e_init_ref=e_init_ref,
            e_star_ref=e_star_ref,
        )
        res = self.solver.solve_frame(
            self._active_oracle,
            phys,
            self._opt_state,
            budget,
            record_trace=False,
            tracker=None if tracker is None else _DATTrackerBridge(tracker),
        )
        self.last_telemetry = res.telemetry
        return StepOutcome(
            positions=res.phys.x.float(),
            body_positions=res.phys.body_pos,
            exploded=res.telemetry.exploded,
            iters_run=res.telemetry.iters_run,
            wall_ms=res.telemetry.wall_ms,
            time_to_eps_ms=res.telemetry.time_to_eps_ms,
            dat_diag=None if tracker is None else tracker.finalize(),
        )


__all__ = [
    "BenchProblemOracle",
    "NPCOv2BenchSolver",
]
