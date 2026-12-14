"""Canonical PhysicsOracle Protocol, winning-plane DAT normals, CoupledSystemOracle, and SceneOracle.

Design invariants:
  - Zero imports from benchmark, training, or legacy ``nedo.vnext`` / ``nedo.nn`` packages.
  - ``extract_winning_dat_normals`` takes ``body_contact``, ``cloth_pairs``, ``faces``, and ``edges``
    directly and gates both eager and fused paths identically with ``clipped_mask`` so unclipped
    vertices always return zero normals.
  - ``SceneOracle`` unifies Original NeDO cloth ``Model`` + ``Energy``, volumetric ``TetModel``
    (``TetEnergy`` + ``SurfaceDetector`` with ``rest_exclusion_radius``), ``StitchEnergy`` (with
    contact-free AND stitch/attachment-free rest Hessian for SA-AMG ``k_rest_tr``), ``DAT``, and
    coupled ``JointBody`` (``BodyDAT`` + cross-contact + exact cloth+stitch+external contact packs)
    behind the exact same ``PhysicsOracle`` contract consumed by ``UnifiedSolver`` in train & eval.
  - Fixes the 2g gravity double-count bug: ``phys.inertial`` contains ONLY damped velocity inertia
    (``Energy`` already adds ``g * m * y``), while gravity only offsets the initial candidate
    ``target`` under ``"gravity"`` / ``"adaptive"`` initialization modes.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace as dc_replace
from functools import cached_property
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import torch

from ..numerics.coarsening import MeshGraph, MultigridMeshGraph, build_graph
from ..numerics.dynamic_contact_amg import (
    DynamicContactPack,
    extract_abd_joint_contact_pack,
    extract_joint_body_cloth_contact_pack,
    extract_surface_ipc_contact_pack,
    merge_contact_packs,
)
from ..numerics.geometry import segment_closest_params_f64, triangle_closest_bary_f64
from ..numerics.sa_amg import SAAMGStateCache
from ..state import ContactPairs, ContactSnapshot
from .config import SolverBudget, StepPolicy
from .state import OptimizerState, OracleEval, PhysicsState, ProjectionResult

if TYPE_CHECKING:
    from ..collision.joint import JointBodyConfig
    from ..config import SolverConfig


def adaptive_max_coarse(n_nodes: int) -> int:
    """Scale 2-level SA-AMG coarse count with mesh size while preserving exact ``16`` for ``N <= 2048``."""
    if n_nodes <= 2048:
        return 16
    return min(64, max(16, int(n_nodes) // 128))


@runtime_checkable
class PhysicsOracle(Protocol):
    """Unified physics oracle interface consumed by ``UnifiedSolver`` in both training and inference."""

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
    def step_policy(self) -> StepPolicy: ...

    @property
    def mesh_graph(self) -> MultigridMeshGraph: ...

    @property
    def vertex_degree(self) -> torch.Tensor: ...

    @property
    def sa_cache(self) -> SAAMGStateCache: ...

    def reset_frame_caches(self) -> None: ...

    def invalidate_caches(self) -> None: ...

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
    x_base: torch.Tensor,
    x_prop: torch.Tensor,
    x_dat: torch.Tensor,
    clipped_mask: torch.Tensor,
    avg_contact_normals: torch.Tensor,
    *,
    body_contact: Any | None = None,
    cloth_pairs: Any | None = None,
    faces: torch.Tensor | None = None,
    edges: torch.Tensor | None = None,
    use_fused: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract per-vertex winning DAT separating-plane normal ``n_win`` and clipping-waste normal ``n_clip``.

    Computes minimum truncation fraction ``t_i`` across active ``body_contact`` planes and
    ``cloth_pairs`` VT/EE pairs, eliminating opposing-normal cancellation on bilateral pinch while
    staying exact under oblique displacement. Strictly gates both eager and fused paths by
    ``clipped_mask`` so unclipped vertices always return zero normals.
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
    clip_b = clipped_mask.detach().to(device=dev, dtype=torch.bool)
    best_t = torch.full((n_nodes,), 1e9, dtype=torch.float64, device=dev)
    best_n = torch.zeros((n_nodes, 3), dtype=torch.float64, device=dev)

    if not bool(clip_b.any()):
        return best_n, n_clip

    # 1. Active body contact planes (rigid plates / capsules / boxes / articulated colliders)
    if body_contact is not None:
        if use_fused and dev.type == "cuda":
            from ..kernels.dispatch import extract_winning_body_normals_fused

            best_t, best_n = extract_winning_body_normals_fused(
                x0,
                dx,
                body_contact.collision_points.to(device=dev, dtype=torch.float32),
                body_contact.collision_normals.to(device=dev, dtype=torch.float32),
                clip_b,
            )
        else:
            pts = body_contact.collision_points.to(device=dev, dtype=torch.float64)
            nrms = body_contact.collision_normals.to(device=dev, dtype=torch.float64)
            gaps = ((x0[:, None, :] - pts) * nrms).sum(dim=-1)  # (N, C)
            vn = (dx[:, None, :] * nrms).sum(dim=-1)            # (N, C)
            valid_b = (vn < -1e-12) & (gaps > -1e-6) & (nrms.norm(dim=-1) > 0.5) & clip_b[:, None]
            t_b = torch.where(valid_b, gaps.clamp_min(0.0) / (-vn).clamp_min(1e-12), torch.full_like(gaps, 1e9))
            min_tb, arg_b = t_b.min(dim=-1)
            win_nb = nrms[torch.arange(n_nodes, device=dev), arg_b]
            upd_b = min_tb < best_t
            best_t = torch.where(upd_b, min_tb, best_t)
            best_n = torch.where(upd_b[:, None], win_nb, best_n)

    # 2. Active cloth self-contact VT and EE pairs (pre-filtered to pairs touching a clipped vertex)
    if cloth_pairs is not None:
        if cloth_pairs.vertex_ids.numel() > 0 and faces is not None:
            v_ids_all = cloth_pairs.vertex_ids.long()
            f_ids_all = cloth_pairs.face_ids.long()
            faces_l = faces.long()
            i0_all = faces_l[f_ids_all, 0]
            i1_all = faces_l[f_ids_all, 1]
            i2_all = faces_l[f_ids_all, 2]
            vt_touch = clip_b[v_ids_all] | clip_b[i0_all] | clip_b[i1_all] | clip_b[i2_all]
            if bool(vt_touch.any()):
                v_ids = v_ids_all[vt_touch]
                i0, i1, i2 = i0_all[vt_touch], i1_all[vt_touch], i2_all[vt_touch]
                p0 = x0[v_ids]
                a0, b0, c0 = x0[i0], x0[i1], x0[i2]
                bary = triangle_closest_bary_f64(a0, b0, c0, p0)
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
                        is_win = clip_b[idx_arr] & (t_ord <= cur_min[idx_arr] + 1e-12) & (t_ord < best_t[idx_arr])
                        if bool(is_win.any()):
                            w_idx = idx_arr[is_win]
                            best_t[w_idx] = t_ord[is_win]
                            best_n[w_idx] = (sgn * n_ord_base)[is_win]

        if cloth_pairs.edge_a.numel() > 0 and edges is not None:
            edges_l = edges.long()
            ea_all, eb_all = cloth_pairs.edge_a.long(), cloth_pairs.edge_b.long()
            a0_all, a1_all = edges_l[ea_all, 0], edges_l[ea_all, 1]
            b0_all, b1_all = edges_l[eb_all, 0], edges_l[eb_all, 1]
            ee_touch = clip_b[a0_all] | clip_b[a1_all] | clip_b[b0_all] | clip_b[b1_all]
            if bool(ee_touch.any()):
                a0_i, a1_i = a0_all[ee_touch], a1_all[ee_touch]
                b0_i, b1_i = b0_all[ee_touch], b1_all[ee_touch]
                s, t = segment_closest_params_f64(x0[a0_i], x0[a1_i], x0[b0_i], x0[b1_i])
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
                        is_win = clip_b[idx_arr] & (t_ee <= cur_min[idx_arr] + 1e-12) & (t_ee < best_t[idx_arr])
                        if bool(is_win.any()):
                            w_idx = idx_arr[is_win]
                            best_t[w_idx] = t_ee[is_win]
                            best_n[w_idx] = sgn * n_ee[is_win]

    # 3. Fallback when no explicit plane matched (e.g. HOI rigid OBBs)
    has_plane = best_t < 1e8
    avg_n = avg_contact_normals.detach().double()
    avg_len = avg_n.norm(dim=-1, keepdim=True)
    avg_unit = torch.where(avg_len > 0.5, avg_n / avg_len.clamp_min(0.5), n_clip)
    n_win = torch.where(has_plane[:, None], best_n, avg_unit)
    n_win_len = n_win.norm(dim=-1, keepdim=True)
    n_win = torch.where(n_win_len > 1e-8, n_win / n_win_len.clamp_min(1e-8), n_clip)
    n_win = torch.where(clip_b[:, None], n_win, torch.zeros_like(n_win))
    return n_win, n_clip


class CoupledSystemOracle:
    """``PhysicsOracle`` adapter wrapping a procedural ``CoupledSystem`` (Cloth/Tet/Rod/ABD/4-Way)."""

    def __init__(
        self,
        system: Any,
        *,
        coarse_levels: int = 2,
        max_coarse: int = 16,
        step_policy_override: StepPolicy | None = None,
        prefer_direct: bool = False,
    ) -> None:
        self.system = system
        self._dev = torch.device(system.device)
        self._rest_positions = system.initial_positions.detach().clone()
        self._step_policy = step_policy_override if step_policy_override is not None else StepPolicy()

        self._sa_cache = SAAMGStateCache(max_entries=16)
        self._empty_hess6 = torch.empty((0, 6), dtype=torch.float32, device=self._dev)
        self._max_coarse = int(max_coarse)

        self._coarse_levels = int(coarse_levels)
        self.direct_graph: MeshGraph | None = None
        if prefer_direct and self._can_use_direct_fast_eval():
            self.direct_graph = build_graph(system.adjacency, int(system.num_nodes), multigrid=False)
            graph = self.direct_graph
        else:
            graph = self.mesh_graph
        self._deg = (graph.row_ptr[1:] - graph.row_ptr[:-1]).to(device=self._dev, dtype=torch.float32)

    @cached_property
    def mesh_graph(self) -> MultigridMeshGraph:
        """Numerical setup is lazy for direct-only rollouts. Switching back remains safe."""
        system = self.system
        x0 = system.initial_positions.detach().float()
        _, _, h_rest = system.eval_all(x0, x0, x0, need_energy=False, need_grad=False, need_hess=True)
        assert h_rest is not None
        v_stiff = ((h_rest[:, 0] + h_rest[:, 1] + h_rest[:, 2]) / 3.0).clamp_min(1e-6)
        raw_graph = build_graph(
            system.adjacency,
            int(system.num_nodes),
            multigrid=True,
            coarse_levels=self._coarse_levels,
            coarsen_mode="stiffness_twin_amg",
            target_coarsen_ratio=10.0,
            vertex_stiffness=v_stiff,
            amg_ratio_threshold=10.0,
        )
        assert isinstance(raw_graph, MultigridMeshGraph)
        self._rest_h6 = h_rest.detach().clone()
        return raw_graph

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
    def step_policy(self) -> StepPolicy:
        return self._step_policy

    @property
    def vertex_degree(self) -> torch.Tensor:
        return self._deg

    @property
    def sa_cache(self) -> SAAMGStateCache:
        # Direct neural updates never need the numerical coarse solver.
        if not self._sa_cache._by_graph:
            self._sa_cache.get_or_build(
                self.mesh_graph,
                self._rest_positions,
                self._rest_h6,
                self.inertia_diag,
                max_coarse=self._max_coarse,
                is_cold_start=True,
            )
        return self._sa_cache

    def reset_frame_caches(self) -> None:
        for st in self._sa_cache._by_graph.values():
            st.step_in_frame.zero_()
            st.contact_cooldown.zero_()

    def invalidate_caches(self) -> None:
        pass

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
            cached_energy=None,
        )

    def advance_moving_bodies(self, phys: PhysicsState) -> bool:
        del phys
        return False

    def _can_use_direct_fast_eval(self) -> bool:
        """True only for plain single-domain procedural cloth or tet systems without contact/ABD/couplings."""
        sys = self.system
        if not callable(getattr(sys, "eval_all", None)):
            return False
        if getattr(sys, "surface_ipc_engine", None) is not None:
            return False
        if getattr(sys, "surface_ipc_config", None) is not None:
            return False
        if getattr(sys, "rigid_dat", None) is not None:
            return False
        if getattr(sys, "abd", None) is not None:
            return False
        if getattr(sys, "rod", None) is not None:
            return False
        if getattr(sys, "body_vertex_couplings", None):
            return False
        if getattr(sys, "vertex_spring_couplings", None):
            return False
        slices = getattr(sys, "slices", None)
        if not isinstance(slices, dict) or len(slices) != 1:
            return False
        if "cloth" in slices:
            return getattr(sys, "cloth_model", None) is not None and getattr(sys, "tet", None) is None
        if "tet" in slices:
            return getattr(sys, "tet", None) is not None and getattr(sys, "cloth_model", None) is None
        return False

    @torch.no_grad()
    def evaluate_direct_step(
        self,
        phys: PhysicsState,
        x_f64: torch.Tensor,
        *,
        x_lag: torch.Tensor | None = None,
        need_energy: bool = True,
    ) -> OracleEval:
        """Direct-inference fast evaluation for plain procedural cloth/tet; falls back to full ``evaluate``."""
        if not self._can_use_direct_fast_eval():
            return self.evaluate(phys, x_f64, x_lag=x_lag)
        del x_lag
        x32 = x_f64.detach().to(device=self._dev, dtype=torch.float32)
        i32 = phys.inertial.detach().to(device=self._dev, dtype=torch.float32)
        c32 = phys.x_prev.detach().to(device=self._dev, dtype=torch.float32)
        has_e64 = callable(getattr(self.system, "energy_f64", None))
        e32, g32, _ = self.system.eval_all(
            x32,
            i32,
            c32,
            need_energy=bool(need_energy and not has_e64),
            need_grad=True,
            need_hess=False,
        )
        assert g32 is not None
        if need_energy:
            if has_e64:
                e_val = float(self.system.energy_f64(x_f64.detach().double(), phys.inertial, phys.x_prev).item())
            else:
                assert e32 is not None
                e_val = float(e32.item())
        else:
            e_val = 0.0
        return OracleEval(
            energy=e_val,
            grad_f64=g32.detach().double().masked_fill(self.pinned[:, None], 0.0),
            hess6_f32=self._empty_hess6,
            contact_pack=None,
            direct_fast_path=True,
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
        x32 = x_f64.detach().to(device=self._dev, dtype=torch.float32)
        i32 = phys.inertial.detach().to(device=self._dev, dtype=torch.float32)
        c32 = phys.x_prev.detach().to(device=self._dev, dtype=torch.float32)
        e32, g32, h6 = self.system.eval_all(x32, i32, c32, need_energy=True, need_grad=True, need_hess=True)
        assert g32 is not None and h6 is not None
        e_val = (
            float(self.system.energy_f64(x_f64.detach().double(), phys.inertial, phys.x_prev).item())
            if hasattr(self.system, "energy_f64")
            else float(e32.item())
        )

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

    @torch.no_grad()
    def apply_exact_hvp_batched(self, phys: PhysicsState, V_f64: torch.Tensor) -> torch.Tensor | None:
        """Exact batched FP64 Warp HVP when all active terms are covered; ``None`` otherwise."""
        sys = self.system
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
        static = getattr(self, "_exact_hvp_static", None)
        if static is None:
            from ..kernels.exact_hvp import build_exact_hvp_static

            cloth = getattr(sys, "cloth_model", None)
            slices = getattr(sys, "slices", {})
            static = build_exact_hvp_static(
                num_nodes=self.num_nodes,
                pinned=self.pinned,
                device=self._dev,
                cloth_model=cloth,
                cloth_offset=int(slices["cloth"].start) if (cloth is not None and "cloth" in slices) else 0,
                tet_system=tet,
                tet_offset=int(slices["tet"].start) if (tet is not None and "tet" in slices) else 0,
                vertex_springs=list(getattr(sys, "vertex_spring_couplings", ())),
            )
            self._exact_hvp_static = static
        from ..kernels.exact_hvp import apply_warp_exact_hvp_batched

        return apply_warp_exact_hvp_batched(
            static,
            phys.x,
            phys.x_prev,
            V_f64,
            x_lag_f64=phys.x_lag,
            contacts=None,
            layout="N3B",
        )


class SceneOracle:
    """Canonical ``PhysicsOracle`` unifying NeDO cloth/tet ``Model`` + ``Energy`` + ``DAT`` + ``JointBody``.

    Replaces legacy ``Solver``, ``JointBody``, ``NPCOv2OptimizerAdapter``, and ``FoundationSolverOracle``
    so both training (``NPCOv2Trainer``) and scene inference (``nedo.inference.run_rollout``) execute the
    EXACT same ``UnifiedSolver.solve_frame`` path with zero train/eval divergence.
    """

    def __init__(
        self,
        model: Any,
        body_faces: torch.Tensor | None = None,
        *,
        solver_config: SolverConfig | None = None,
        energy: Any | None = None,
        prescribe_pins: bool = False,
        pin_indices: torch.Tensor | None = None,
        body_query: Any | None = None,
        detector: Any | None = None,
        joint_body_config: JointBodyConfig | None = None,
        initial_body: torch.Tensor | None = None,
        attachment_targets_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        friction_majorizer: bool = True,
        edge_eps: float | None = None,
        enable_tier1: bool = False,
        step_policy_override: StepPolicy | None = None,
    ) -> None:
        from ..collision.body import BodyContactQuery
        from ..collision.dat import DAT
        from ..collision.hash import Detector, SurfaceDetector
        from ..collision.joint import BodyDAT
        from ..config import SolverConfig as _SolverConfig
        from ..energy import Energy, StitchEnergy, TetEnergy, cross_contact, scalar_terms
        from ..energy.cloth_hessian import (
            add_contact_hessian6,
            add_cross_contact_block_hessian6,
            cloth_block_hessian6,
        )
        from ..energy.tet_hessian import eval_batched_tet_packed

        self.model = model
        self.cfg = solver_config if solver_config is not None else _SolverConfig()
        self.prescribe_pins = bool(prescribe_pins)
        self.friction_majorizer = bool(friction_majorizer)
        self.edge_eps = float(self.cfg.edge_eps if edge_eps is None else edge_eps)
        self.attachment_targets_fn = attachment_targets_fn

        self._dev = model.rest.device
        self._n = int(len(model.rest))
        self._rest = model.rest.detach().float().contiguous()
        self._pinned = model.pinned.to(device=self._dev, dtype=torch.bool)
        self._pin_indices = (
            self._pinned.nonzero().flatten()
            if pin_indices is None
            else pin_indices.to(device=self._dev)
        )
        self._has_pins = int(self._pin_indices.numel()) > 0
        self._dt = float(model.config.dt)
        self._inertia = (
            model.vertex_mass.to(device=self._dev, dtype=torch.float32) / max(self._dt * self._dt, 1e-12)
        ).contiguous()
        self._empty_pairs = ContactPairs(
            *(torch.empty(0, dtype=torch.int32, device=self._dev) for _ in range(4))
        )

        volumetric = model.tets is not None
        if energy is not None:
            self.energy = energy
        else:
            base_energy = Energy(model, self.cfg)
            self.energy = TetEnergy(base_energy) if volumetric else base_energy

        # Cached module references to avoid repeated lazy imports on the hot loop
        self._stitch_energy_cls = StitchEnergy
        self._cross_contact_fn = cross_contact
        self._scalar_terms_fn = scalar_terms
        self._cloth_block_hessian6 = cloth_block_hessian6
        self._add_contact_hessian6 = add_contact_hessian6
        self._add_cross_contact_block_hessian6 = add_cross_contact_block_hessian6
        self._eval_batched_tet_packed = eval_batched_tet_packed
        self._tet_cache: tuple[Any, ...] | None = None

        # Diagnostics & cross-frame caches
        self.hessian_calls = 0
        self.dat_steps = 0
        self.dat_truncations = 0
        self.contact_refreshes = 0
        self._previous_velocity: torch.Tensor | None = None
        self._reuse_snapshot: ContactSnapshot | None = None
        self._amg_dirty: bool = False

        # Collider query
        if body_query is not None:
            self.body_query: Any | None = body_query
        elif body_faces is not None and len(body_faces) > 0:
            self.body_query = BodyContactQuery(body_faces.to(self._dev))
        else:
            self.body_query = None

        # Spatial-hash cloth/surface detector
        det_cfg = (
            dc_replace(self.cfg, vt_buffer_size=None, ee_buffer_size=None)
            if bool(self.cfg.dat)
            else self.cfg
        )
        if detector is not None:
            detector.model = model
            detector.config = det_cfg
            self._base_detector: Any = detector
        else:
            self._base_detector = SurfaceDetector(model, det_cfg) if volumetric else Detector(model, det_cfg)
        self._detect_radius = float(self.cfg.query_radius)

        # Optional JointBody coupled cloth-and-body DAT vs standalone cloth DAT vs smooth scene
        self.joint_body_config = joint_body_config
        self.joint: Any | None = None
        self.body_positions: torch.Tensor | None = None
        self.body_dirty: bool = False
        self.joint_metrics: dict[str, Any] = {}
        self._jb_body_contact: Any | None = None
        self._jb_prev_faces: torch.Tensor | None = None
        self._jb_body_max_dist: float = 0.01
        self.dat: Any | None = None

        bbox_diag = float((self._rest.amax(dim=0) - self._rest.amin(dim=0)).norm().item())
        if joint_body_config is not None:
            if initial_body is None or body_faces is None or len(body_faces) == 0 or self.body_query is None:
                raise ValueError("JointBody mode requires non-empty body_faces, initial_body, and body_query")
            self.body_positions = initial_body.detach().to(device=self._dev, dtype=torch.float32).clone()
            self.joint = BodyDAT(model, self.body_positions, body_faces.to(self._dev), self.cfg, joint_body_config)
            self._jb_body_contact = self.body_query.allocate_planes(self._n, self._dev)
            num_components = len(self.body_query.components)
            prev_face_shape = (self._n,) if num_components == 1 else (self._n, num_components)
            self._jb_prev_faces = torch.full(prev_face_shape, -1, dtype=torch.int32, device=self._dev)
            self._jb_body_max_dist = max(0.01, 4.0 * float(model.config.body_contact_radius))
            self.body_dirty = True
            self._step_cap_contact = 0.020
            default_policy = StepPolicy(
                step_scale=0.5,
                per_vertex_cap=0.020,
                disable_global_cap=True,
                use_line_search=False,
                enable_tier1=False,
                energy_tol_rel=1e-6,
            )
        elif bool(self.cfg.dat):
            self.dat = DAT(model, query_radius=float(self.cfg.query_radius), gamma=float(self.cfg.dat_gamma))
            dat_cap = max(0.01, 2.0 * float(self.dat.gamma) * float(self.dat.query_radius))
            self._step_cap_contact = dat_cap
            default_policy = StepPolicy(
                global_cap_override=dat_cap,
                ls_mode_override="first_accept_quad_backtrack",
                enable_tier1=bool(enable_tier1),
                energy_tol_rel=1e-6,
            )
        else:
            smooth_cap = min(0.25, max(0.12, 0.25 * bbox_diag))
            self._step_cap_contact = smooth_cap
            default_policy = StepPolicy(
                global_cap_override=smooth_cap,
                ls_mode_override="first_accept_quad_backtrack",
                enable_tier1=bool(enable_tier1),
                energy_tol_rel=1e-6,
            )
        self._step_policy = step_policy_override if step_policy_override is not None else default_policy

        # Build pure contact-free AND stitch/attachment-free rest Hessian for SA-AMG k_rest_tr separation
        with torch.no_grad():
            h0, inert0 = self._compute_block_hessian(
                self._rest,
                body_contact=None,
                cloth_pairs=None,
                current=None,
                include_stitch=False,
            )
            vstiff = (h0[:, 0] + h0[:, 1] + h0[:, 2]).clamp_min(1e-6)
        self._rest_h6 = h0.detach().float().clone()
        self._rest_inertia = inert0.detach().float().clone()

        loops = torch.arange(self._n, device=self._dev).expand(2, -1)
        g_edges = model.edges if model.graph_edges is None else model.graph_edges
        edges_cat = torch.cat((g_edges.T, g_edges.T.flip(0), loops), dim=1)
        raw = build_graph(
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
    def has_pins(self) -> bool:
        return self._has_pins

    @property
    def pin_indices(self) -> torch.Tensor:
        return self._pin_indices

    @property
    def inertia_diag(self) -> torch.Tensor:
        return self._inertia

    @property
    def rest_positions(self) -> torch.Tensor:
        return self._rest

    @property
    def dat_enabled(self) -> bool:
        return (self.dat is not None) or (self.joint is not None)

    @property
    def moving_body(self) -> bool:
        return False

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
                self._rest,
                self._rest_h6,
                self._rest_inertia,
                max_coarse=adaptive_max_coarse(self._n),
                is_cold_start=False,
            )
        return self._sa_cache

    @property
    def detector(self) -> Any:
        return self.joint.detector if self.joint is not None else self._base_detector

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
        self._amg_dirty = True

    def reset_diagnostics(self) -> None:
        self.hessian_calls = 0
        self.dat_steps = 0
        self.dat_truncations = 0
        self.contact_refreshes = 0

    def advance_moving_bodies(self, phys: PhysicsState) -> bool:
        del phys
        return False

    @torch.no_grad()
    def _detect(self, reference: torch.Tensor) -> ContactSnapshot:
        ref = reference.detach().contiguous().clone()
        contacts = self._base_detector.detect(
            ref,
            self._detect_radius,
            capture=bool(self.cfg.cuda_graph and self._dev.type == "cuda"),
        )
        return ContactSnapshot(ref, contacts)

    def _update_joint_contact(self, cand_f32: torch.Tensor, frame_body: torch.Tensor, *, refit: bool) -> None:
        assert self.body_query is not None and self.body_positions is not None and self._jb_body_contact is not None
        self.body_query.query_into(
            cand_f32,
            self.body_positions,
            frame_body,
            self._jb_body_contact,
            max_dist=self._jb_body_max_dist,
            cull_radius=self._jb_body_max_dist,
            prev_faces=self._jb_prev_faces,
            refit=refit,
        )
        if (
            self.attachment_targets_fn is not None
            and isinstance(self.energy, self._stitch_energy_cls)
            and (refit or self.energy.targets is None)
        ):
            self.energy.targets = self.attachment_targets_fn(self.body_positions)

    def _cross_pressure(
        self,
        cloth: torch.Tensor,
        previous: torch.Tensor | None,
        *,
        gradient: bool,
        current: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert self.joint is not None and self.joint_body_config is not None and self.body_positions is not None
        cfg = self.joint_body_config
        return self._cross_contact_fn(
            self.joint,
            cloth,
            self.body_positions,
            cfg.pair_contact_stiffness,
            gradient=gradient,
            previous=previous,
            radius=cfg.pair_contact_radius,
            friction=self.model.material.friction,
            current=current,
            out=out,
        )

    @torch.no_grad()
    def _compute_block_hessian(
        self,
        candidate: torch.Tensor,
        *,
        body_contact: Any | None,
        cloth_pairs: Any | None,
        current: torch.Tensor | None,
        body_stiffness: float | None = None,
        cloth_stiffness: float | None = None,
        include_stitch: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m = self.model
        self.hessian_calls += 1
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
                candidate,
                candidate,
                candidate,
                m.vertex_mass,
                dt_v,
                grav_v,
                has_g_v,
                gy_v,
                tets_i32,
                m.tet_dm_inverse,
                m.tet_volume,
                mu,
                lam,
                v_lens,
                t_lens,
                need_energy=False,
                need_grad=False,
                need_hess=True,
            )
            assert hess6 is not None
            self._add_contact_hessian6(
                m,
                candidate,
                hess6,
                body_contact=body_contact,
                cloth_pairs=cloth_pairs,
                body_stiffness=body_stiffness,
                cloth_stiffness=cloth_stiffness,
                edge_epsilon=self.edge_eps,
                current=current,
                friction_majorizer=self.friction_majorizer,
            )
            if include_stitch and isinstance(self.energy, self._stitch_energy_cls):
                self.energy.add_block_hessian6(hess6)
            return hess6, self._inertia

        hess6, inert = self._cloth_block_hessian6(
            m,
            candidate,
            body_contact=body_contact,
            cloth_pairs=cloth_pairs,
            body_stiffness=body_stiffness,
            cloth_stiffness=cloth_stiffness,
            edge_epsilon=self.edge_eps,
            current=current,
            friction_majorizer=self.friction_majorizer,
        )
        if include_stitch and isinstance(self.energy, self._stitch_energy_cls):
            self.energy.add_block_hessian6(hess6)
        return hess6, inert

    @torch.no_grad()
    def _predict_step(
        self,
        x0: torch.Tensor,
        v0: torch.Tensor,
        prev_v: torch.Tensor | None,
        pin_targets: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute exact 1g inertial prediction (NO gravity term!) and 3-mode initial candidate target."""
        dt = self._dt
        damp = math.exp(-float(self.model.config.damping_rate) * dt) if float(self.model.config.damping_rate) else 1.0
        inertial = x0 + (dt * damp) * v0

        gravity_step = float(self.model.config.gravity) * (dt * dt)
        mode = self.cfg.initialization
        if mode == "inertial" or gravity_step == 0.0:
            target = inertial.clone()
        elif mode == "gravity":
            target = inertial.clone()
            target[:, 1] = target[:, 1] - gravity_step
        elif mode == "adaptive":
            v_prev_use = v0 if prev_v is None else prev_v
            lo, hi = (0.0, gravity_step) if gravity_step >= 0.0 else (gravity_step, 0.0)
            dy = ((v_prev_use[:, 1] - v0[:, 1]) * dt).clamp(lo, hi)
            target = inertial.clone()
            target[:, 1] = target[:, 1] - dy
        else:
            raise ValueError(f"Unknown SolverConfig.initialization mode: {mode!r}")

        if self._has_pins:
            if pin_targets is not None:
                inertial[self._pin_indices] = pin_targets
                target[self._pin_indices] = pin_targets
            else:
                inertial[self._pin_indices] = x0[self._pin_indices]
                target[self._pin_indices] = x0[self._pin_indices]
        return inertial, target

    @torch.no_grad()
    def make_physics_state(
        self,
        x_prev: torch.Tensor,
        v_prev: torch.Tensor,
        *,
        body_curr: torch.Tensor | None = None,
        body_next: torch.Tensor | None = None,
        pin_targets: torch.Tensor | None = None,
        attachment_targets: torch.Tensor | None = None,
        previous_velocity: torch.Tensor | None = None,
        body_stiffness: float | None = None,
        cloth_stiffness: float | None = None,
    ) -> PhysicsState:
        """Prepare master FP64 ``PhysicsState`` for a single simulation frame."""
        x0 = x_prev.detach().to(device=self._dev, dtype=torch.float32).contiguous()
        v0 = v_prev.detach().to(device=self._dev, dtype=torch.float32).contiguous()
        pt32 = (
            pin_targets.detach().to(device=self._dev, dtype=torch.float32)
            if pin_targets is not None
            else None
        )
        if self.prescribe_pins and self._has_pins and pt32 is not None:
            x0 = x0.clone()
            x0[self._pin_indices] = pt32

        if previous_velocity is not None:
            prev_v = previous_velocity.detach().to(device=self._dev, dtype=torch.float32)
        elif self._previous_velocity is not None and self._previous_velocity.shape == v0.shape:
            prev_v = self._previous_velocity
        else:
            prev_v = v0.clone()

        x_inertial, target = self._predict_step(x0, v0, prev_v, pt32)

        # --- Coupled JointBody mode ---
        if self.joint is not None:
            assert self.joint_body_config is not None and self.body_positions is not None
            frame_body = self.body_positions.clone()
            b_tgt = (
                body_next.detach().to(device=self._dev, dtype=torch.float32).clone()
                if body_next is not None
                else frame_body.clone()
            )
            detections_start = int(self.joint.detections)
            previous_combined = (
                torch.cat((x0, frame_body))
                if float(self.joint_body_config.pair_contact_stiffness) != 0.0
                else None
            )
            cand, new_body = self.joint.project(x0, frame_body, target, frame_body)
            self.body_positions = new_body
            if self.joint_body_config.refresh_interval is None and bool(self.joint.needs_refresh_tensor[0]):
                self.joint.detect(self.joint.pack(cand, self.body_positions))
            snap = self.joint.cloth_snapshot
            if self._has_pins and pt32 is not None:
                cand = cand.clone()
                cand[self._pin_indices] = pt32
            self.body_dirty = True
            self._amg_dirty = True
            ctx: dict[str, Any] = {
                "mode": "joint_body",
                "frame_body": frame_body,
                "body_target": b_tgt,
                "previous_combined": previous_combined,
                "detections_start": detections_start,
                "body_contact": self._jb_body_contact,
                "collision_snapshot": snap,
                "last_combined": None,
                "pin_targets": pt32,
                "body_stiffness": body_stiffness,
                "cloth_stiffness": cloth_stiffness,
                "snapshot_mutated_by_dat": False,
                "snapshot_synced_x64": None,
            }
            cand64 = cand.detach().double()
            return PhysicsState(
                x=cand64,
                x_prev=x0.double(),
                v_prev=v0.double(),
                inertial=x_inertial.double(),
                x_lag=cand64.clone(),
                body_pos=self.body_positions,
                body_target=b_tgt,
                pin_targets=pt32.double() if pt32 is not None else None,
                ctx=ctx,
                cached_eval=None,
                cached_energy=None,
            )

        # --- Standard cloth / volumetric tet mode ---
        if isinstance(self.energy, self._stitch_energy_cls):
            if attachment_targets is not None:
                self.energy.targets = attachment_targets.detach().to(device=self._dev, dtype=torch.float32)
            elif self.attachment_targets_fn is not None and body_next is not None:
                self.energy.targets = self.attachment_targets_fn(
                    body_next.detach().to(device=self._dev, dtype=torch.float32)
                )

        body_contact = None
        if self.body_query is not None and body_next is not None:
            bn = body_next.detach().to(device=self._dev, dtype=torch.float32)
            bc = body_curr.detach().to(device=self._dev, dtype=torch.float32) if body_curr is not None else bn
            body_contact = self.body_query.query(x0, bn, bc)

        if self.dat is not None:
            if not self.cfg.reuse_contacts or self._reuse_snapshot is None:
                snap = self._detect(x0)
            else:
                snap = self._reuse_snapshot
            multi_step = self.cfg.initialization != "inertial" and float(self.model.config.gravity) != 0.0
            max_steps = 8 if multi_step else 1
            cand = x0.detach().clone()
            for _ in range(max_steps):
                proj = self.dat.project(snap, target, cand)
                cand = proj.positions.detach()
                if not bool(proj.needs_refresh[0]):
                    break
                snap = self._detect(cand)
                self.contact_refreshes += 1
        else:
            if float(self.model.config.cloth_contact_stiffness) == 0.0:
                snap = ContactSnapshot(target.detach().clone(), self._empty_pairs)
            else:
                snap = self._detect(target)
            cand = target.detach().clone()

        if self._has_pins and pt32 is not None:
            cand = cand.clone()
            cand[self._pin_indices] = pt32

        ctx = {
            "mode": "standard",
            "body_contact": body_contact,
            "collision_snapshot": snap,
            "pin_targets": pt32,
            "body_stiffness": body_stiffness,
            "cloth_stiffness": cloth_stiffness,
            "snapshot_mutated_by_dat": False,
            "snapshot_synced_x64": None,
        }
        cand64 = cand.detach().double()
        return PhysicsState(
            x=cand64,
            x_prev=x0.double(),
            v_prev=v0.double(),
            inertial=x_inertial.double(),
            x_lag=cand64.clone(),
            body_pos=body_next.detach().to(device=self._dev, dtype=torch.float32) if body_next is not None else None,
            body_target=None,
            pin_targets=pt32.double() if pt32 is not None else None,
            ctx=ctx,
            cached_eval=None,
            cached_energy=None,
        )

    @torch.no_grad()
    def evaluate_step(
        self,
        phys: PhysicsState,
        x_f64: torch.Tensor,
        *,
        x_lag: torch.Tensor | None = None,
        need_energy: bool = True,
        need_contact_pack: bool = True,
    ) -> OracleEval:
        """Evaluate physics state with optional cached-energy reuse and selective JointBody contact pack."""
        del x_lag
        ctx = phys.ctx
        assert isinstance(ctx, dict)
        x32 = x_f64.detach().to(device=self._dev, dtype=torch.float32)
        i32 = phys.inertial.detach().to(device=self._dev, dtype=torch.float32)
        c32 = phys.x_prev.detach().to(device=self._dev, dtype=torch.float32)
        b_stiff = ctx.get("body_stiffness")
        c_stiff = ctx.get("cloth_stiffness")

        if self.joint is not None:
            assert self.joint_body_config is not None and self.body_positions is not None
            frame_body = ctx["frame_body"]
            self._update_joint_contact(x32, frame_body, refit=self.body_dirty)
            self.body_dirty = False
            ctx["body_contact"] = self._jb_body_contact

        bc = ctx["body_contact"]
        snap = ctx["collision_snapshot"]
        pairs = snap.contacts if snap is not None else self._empty_pairs

        # Reuse cached scalar energy if available for this exact state (zero redundant energy kernel launch)
        used_cached_e = False
        if not need_energy:
            e_val = 0.0
            if x_f64 is phys.x:
                phys.cached_energy = None
        elif x_f64 is phys.x and phys.cached_energy is not None:
            e_val = float(phys.cached_energy)
            phys.cached_energy = None
            used_cached_e = True
        else:
            e_t, _ = self.energy.evaluate(
                x32,
                i32,
                c32,
                bc,
                cloth_pairs=pairs,
                body_stiffness=b_stiff,
                cloth_stiffness=c_stiff,
            )
            e_val = float(e_t.item())

        g32 = self.energy.gradient(
            x32,
            i32,
            c32,
            bc,
            cloth_pairs=pairs,
            body_stiffness=b_stiff,
            cloth_stiffness=c_stiff,
        )
        h6, _ = self._compute_block_hessian(
            x32,
            body_contact=bc,
            cloth_pairs=pairs,
            current=c32,
            body_stiffness=b_stiff,
            cloth_stiffness=c_stiff,
            include_stitch=True,
        )

        cpack: DynamicContactPack | None = None
        if self.joint is not None:
            assert self.joint_body_config is not None
            combined = None
            if float(self.joint_body_config.pair_contact_stiffness) != 0.0:
                prev_comb = ctx["previous_combined"]
                combined = self.joint.pack(x32, self.body_positions)
                ctx["last_combined"] = combined
                self._cross_pressure(x32, prev_comb, gradient=True, current=combined, out=g32)
                h6 = h6.clone()
                self._add_cross_contact_block_hessian6(
                    self.model,
                    self.joint,
                    combined,
                    h6,
                    self.joint_body_config.pair_contact_stiffness,
                    previous=prev_comb,
                    radius=self.joint_body_config.pair_contact_radius,
                    friction=self.model.material.friction,
                    friction_majorizer=self.friction_majorizer,
                )
                if need_energy and not used_cached_e:
                    e_val += float(
                        self._cross_pressure(x32, prev_comb, gradient=False, current=combined).item()
                    )
            else:
                ctx["last_combined"] = None

            if need_contact_pack and snap is not None:
                stitch_e = self.energy if isinstance(self.energy, self._stitch_energy_cls) else None
                cpack = extract_joint_body_cloth_contact_pack(
                    self.model,
                    x32,
                    h6,
                    pairs,
                    c32,
                    stitch_energy=stitch_e,
                    edge_epsilon=self.edge_eps,
                    friction_majorizer=self.friction_majorizer,
                )

        return OracleEval(
            energy=e_val,
            grad_f64=g32.detach().double().masked_fill(self._pinned[:, None], 0.0),
            hess6_f32=h6.detach().float(),
            contact_pack=cpack,
        )

    @torch.no_grad()
    def evaluate(
        self,
        phys: PhysicsState,
        x_f64: torch.Tensor,
        *,
        x_lag: torch.Tensor | None = None,
    ) -> OracleEval:
        return self.evaluate_step(phys, x_f64, x_lag=x_lag, need_energy=True, need_contact_pack=True)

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
        pairs = ctx["collision_snapshot"].contacts if ctx["collision_snapshot"] is not None else self._empty_pairs
        e_t, _ = self.energy.evaluate(
            x32,
            i32,
            c32,
            ctx["body_contact"],
            cloth_pairs=pairs,
            body_stiffness=ctx.get("body_stiffness"),
            cloth_stiffness=ctx.get("cloth_stiffness"),
        )
        e_val = float(e_t.item())
        if (
            self.joint is not None
            and self.joint_body_config is not None
            and float(self.joint_body_config.pair_contact_stiffness) != 0.0
        ):
            e_val += float(self._cross_pressure(x32, ctx["previous_combined"], gradient=False).item())
        return e_val

    @torch.no_grad()
    def project_feasible(
        self,
        phys: PhysicsState,
        x_base_f64: torch.Tensor,
        x_prop_f64: torch.Tensor,
        *,
        advance_body: bool = False,
    ) -> ProjectionResult:
        ctx = phys.ctx
        assert isinstance(ctx, dict)
        x0 = x_base_f64.detach().double()
        xp = x_prop_f64.detach().double()
        pt = ctx.get("pin_targets")
        if self._has_pins:
            if pt is not None:
                xp = xp.clone()
                xp[self._pin_indices] = pt.double()
            else:
                xp = torch.where(self._pinned[:, None], x0, xp)

        # --- Coupled JointBody BodyDAT projection ---
        if self.joint is not None:
            assert self.joint_body_config is not None and self.body_positions is not None
            snap_before = ctx["collision_snapshot"]
            det_before = int(self.joint.detections)
            b_prop = ctx["body_target"] if advance_body else self.body_positions
            prev_combined = ctx.get("last_combined") if (x_base_f64 is phys.x) else None
            cand_new, body_new = self.joint.project(
                x0.float(),
                self.body_positions,
                xp.float(),
                b_prop,
                current=prev_combined,
            )
            needs_ref = False
            if self.joint_body_config.refresh_interval is None and bool(self.joint.needs_refresh_tensor[0]):
                self.joint.detect(self.joint.pack(cand_new, body_new))
                needs_ref = True
                self._amg_dirty = True
            self.body_dirty = self.joint.last_body_moved
            self.body_positions = body_new
            ctx["collision_snapshot"] = self.joint.cloth_snapshot
            ctx["last_combined"] = None

            xd = cand_new.detach().double()
            if self._has_pins:
                if pt is not None:
                    xd = xd.clone()
                    xd[self._pin_indices] = pt.double()
                else:
                    xd = torch.where(self._pinned[:, None], x0, xd)
            if int(self.joint.detections) != det_before:
                ctx["snapshot_mutated_by_dat"] = True
                ctx["snapshot_synced_x64"] = xd
                self.contact_refreshes += 1

            self.dat_steps += 1
            waste = xp - xd
            w_len = waste.norm(dim=-1, keepdim=True)
            clipped = w_len.squeeze(-1) > 1e-7
            if bool(clipped.any()):
                self.dat_truncations += 1
            n_clip = torch.where(w_len > 1e-12, waste / w_len.clamp_min(1e-12), torch.zeros_like(waste))
            win_nrm, clip_nrm = extract_winning_dat_normals(
                x0,
                xp,
                xd,
                clipped,
                n_clip,
                body_contact=ctx.get("body_contact"),
                cloth_pairs=snap_before.contacts if snap_before is not None else None,
                faces=getattr(self.model, "faces", None),
                edges=getattr(self.model, "edges", None),
                use_fused=(self._dev.type == "cuda"),
            )
            return ProjectionResult(
                x_dat_f64=xd,
                body_positions=self.body_positions,
                needs_refresh=needs_ref,
                clipped_mask=clipped,
                avg_normals_f64=n_clip,
                win_normals_f64=win_nrm,
                clip_normals_f64=clip_nrm,
            )

        # --- Standalone cloth / tet DAT projection ---
        if self.dat is not None:
            snap_before = ctx["collision_snapshot"]
            proj = self.dat.project(snap_before, xp.float(), x0.float())
            xd = proj.positions.detach().double()
            if self._has_pins:
                if pt is not None:
                    xd = xd.clone()
                    xd[self._pin_indices] = pt.double()
                else:
                    xd = torch.where(self._pinned[:, None], x0, xd)
            needs_ref = bool(proj.needs_refresh[0])
            self.dat_steps += 1
            waste = xp - xd
            w_len = waste.norm(dim=-1, keepdim=True)
            clipped = w_len.squeeze(-1) > 1e-7
            if bool(clipped.any()):
                self.dat_truncations += 1
            n_clip = torch.where(w_len > 1e-12, waste / w_len.clamp_min(1e-12), torch.zeros_like(waste))
            win_nrm, clip_nrm = extract_winning_dat_normals(
                x0,
                xp,
                xd,
                clipped,
                n_clip,
                body_contact=ctx.get("body_contact"),
                cloth_pairs=snap_before.contacts if snap_before is not None else None,
                faces=getattr(self.model, "faces", None),
                edges=getattr(self.model, "edges", None),
                use_fused=(self._dev.type == "cuda"),
            )
            if needs_ref:
                ctx["collision_snapshot"] = self._detect(xd.float())
                ctx["snapshot_mutated_by_dat"] = True
                ctx["snapshot_synced_x64"] = xd
                self.contact_refreshes += 1
                self._amg_dirty = True
            else:
                ctx["snapshot_mutated_by_dat"] = False
            return ProjectionResult(
                x_dat_f64=xd,
                body_positions=phys.body_pos,
                needs_refresh=needs_ref,
                clipped_mask=clipped,
                avg_normals_f64=n_clip,
                win_normals_f64=win_nrm,
                clip_normals_f64=clip_nrm,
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
            return {
                "collision_snapshot": ctx.get("collision_snapshot"),
                "body_positions": self.body_positions.clone() if self.body_positions is not None else None,
            }
        return {}

    def restore_context(self, phys: PhysicsState, snap: dict[str, Any]) -> None:
        ctx = phys.ctx
        if isinstance(ctx, dict) and "collision_snapshot" in snap:
            ctx["collision_snapshot"] = snap["collision_snapshot"]
        if snap.get("body_positions") is not None and self.joint is not None:
            self.body_positions = snap["body_positions"].clone()

    @torch.no_grad()
    def sync_feasible_state(
        self,
        phys: PhysicsState,
        x_final_f64: torch.Tensor,
        body_final: torch.Tensor | None,
    ) -> None:
        """Re-synchronize ``collision_snapshot`` when DAT refreshed at a rolled-back or backtracked trial."""
        ctx = phys.ctx
        if not isinstance(ctx, dict):
            return
        if not ctx.get("snapshot_mutated_by_dat", False):
            return
        ctx["snapshot_mutated_by_dat"] = False
        if ctx.get("snapshot_synced_x64") is x_final_f64:
            return
        x_f32 = x_final_f64.detach().to(device=self._dev, dtype=torch.float32)
        if self.joint is not None:
            b_src = body_final if body_final is not None else self.body_positions
            if b_src is not None:
                b_f32 = b_src.detach().to(device=self._dev, dtype=torch.float32)
                self.body_positions = b_f32
                self.joint.detect(self.joint.pack(x_f32, b_f32))
                ctx["collision_snapshot"] = self.joint.cloth_snapshot
                ctx["snapshot_synced_x64"] = x_final_f64
                self.contact_refreshes += 1
                self._amg_dirty = True
                phys.cached_energy = None
            return
        if self.dat is not None:
            ctx["collision_snapshot"] = self._detect(x_f32)
            ctx["snapshot_synced_x64"] = x_final_f64
            self.contact_refreshes += 1
            self._amg_dirty = True
            phys.cached_energy = None

    @torch.no_grad()
    def compute_energy_terms(self, phys: PhysicsState, *, iters_run: int = 0) -> dict[str, float]:
        """Evaluate scalar energy breakdown (and JointBody metrics) for ``metrics.jsonl`` reporting."""
        ctx = phys.ctx
        assert isinstance(ctx, dict)
        x32 = phys.x.detach().to(device=self._dev, dtype=torch.float32)
        i32 = phys.inertial.detach().to(device=self._dev, dtype=torch.float32)
        c32 = phys.x_prev.detach().to(device=self._dev, dtype=torch.float32)
        pairs = ctx["collision_snapshot"].contacts if ctx["collision_snapshot"] is not None else self._empty_pairs

        if self.joint is not None:
            assert self.joint_body_config is not None and self.body_positions is not None
            frame_body = ctx["frame_body"]
            b_target = ctx["body_target"]
            self._update_joint_contact(x32, frame_body, refit=self.body_dirty)
            self.body_dirty = False
            ctx["body_contact"] = self._jb_body_contact
            error = (self.body_positions - b_target).norm(dim=-1)
            self.joint_metrics = {
                "iterations": int(iters_run),
                "body_motion_max_mm": float((b_target - frame_body).norm(dim=-1).max()) * 1000.0,
                "body_target_rms_mm": float(error.square().mean().sqrt() * 1000.0),
                "body_target_p99_mm": float(torch.quantile(error, 0.99) * 1000.0),
                "body_target_max_mm": float(error.max() * 1000.0),
                "joint_detections": int(self.joint.detections) - int(ctx["detections_start"]),
            }
            _, terms = self.energy.evaluate(
                x32,
                i32,
                c32,
                ctx["body_contact"],
                cloth_pairs=pairs,
                body_stiffness=ctx.get("body_stiffness"),
                cloth_stiffness=ctx.get("cloth_stiffness"),
            )
            if float(self.joint_body_config.pair_contact_stiffness) != 0.0:
                terms["pair_contact"] = self._cross_pressure(x32, ctx["previous_combined"], gradient=False)
            return self._scalar_terms_fn(terms)

        _, terms = self.energy.evaluate(
            x32,
            i32,
            c32,
            ctx["body_contact"],
            cloth_pairs=pairs,
            body_stiffness=ctx.get("body_stiffness"),
            cloth_stiffness=ctx.get("cloth_stiffness"),
        )
        return self._scalar_terms_fn(terms)

    @torch.no_grad()
    def finalize_frame(
        self,
        phys: PhysicsState,
        *,
        iters_run: int = 0,
        compute_energy: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        """Commit frame velocity/position transition, contact reuse cache, and optional energy terms."""
        terms = self.compute_energy_terms(phys, iters_run=iters_run) if compute_energy else {}
        x_next = phys.x.detach().to(device=self._dev, dtype=torch.float32)
        v_next = ((phys.x - phys.x_prev) / self._dt).detach().to(device=self._dev, dtype=torch.float32)
        self._previous_velocity = phys.v_prev.detach().to(device=self._dev, dtype=torch.float32).clone()
        if self.joint is None:
            ctx = phys.ctx
            if self.cfg.reuse_contacts and isinstance(ctx, dict):
                self._reuse_snapshot = ctx.get("collision_snapshot")
            else:
                self._reuse_snapshot = None
        return x_next, v_next, terms

    @torch.no_grad()
    def apply_exact_hvp_batched(self, phys: PhysicsState, V_f64: torch.Tensor) -> torch.Tensor | None:
        """Exact batched FP64 Warp HVP for pure cloth scenes (without Stitch/JointBody/Tet)."""
        if (
            self.joint is not None
            or self.model.tets is not None
            or isinstance(self.energy, self._stitch_energy_cls)
            or self.attachment_targets_fn is not None
            or (isinstance(phys.ctx, dict) and phys.ctx.get("attachment_targets") is not None)
        ):
            return None
        static = getattr(self, "_exact_hvp_static", None)
        if static is None:
            from ..kernels.exact_hvp import build_exact_hvp_static

            static = build_exact_hvp_static(
                num_nodes=self._n,
                pinned=self._pinned,
                device=self._dev,
                cloth_model=self.model,
                cloth_offset=0,
            )
            self._exact_hvp_static = static
        from ..kernels.exact_hvp import apply_warp_exact_hvp_batched, pack_cloth_dynamic_contacts

        ctx = phys.ctx if isinstance(phys.ctx, dict) else {}
        body_contact = ctx.get("body_contact")
        snap = ctx.get("collision_snapshot")
        cloth_pairs = snap.contacts if snap is not None else None
        contacts = pack_cloth_dynamic_contacts(self.model, body_contact, cloth_pairs, self._dev)
        return apply_warp_exact_hvp_batched(
            static,
            phys.x,
            phys.x_prev,
            V_f64,
            x_lag_f64=phys.x_lag,
            contacts=contacts,
            layout="N3B",
        )

    def step_frame(
        self,
        solver: Any,
        opt: OptimizerState,
        x_prev: torch.Tensor,
        v_prev: torch.Tensor,
        *,
        body_curr: torch.Tensor | None = None,
        body_next: torch.Tensor | None = None,
        pin_targets: torch.Tensor | None = None,
        attachment_targets: torch.Tensor | None = None,
        previous_velocity: torch.Tensor | None = None,
        budget: SolverBudget | None = None,
        compute_energy: bool = True,
        record_trace: bool = False,
        body_stiffness: float | None = None,
        cloth_stiffness: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, float], Any]:
        """Run one complete frame through ``UnifiedSolver.solve_frame`` and finalize kinematics."""
        phys = self.make_physics_state(
            x_prev,
            v_prev,
            body_curr=body_curr,
            body_next=body_next,
            pin_targets=pin_targets,
            attachment_targets=attachment_targets,
            previous_velocity=previous_velocity,
            body_stiffness=body_stiffness,
            cloth_stiffness=cloth_stiffness,
        )
        eff_budget = budget if budget is not None else SolverBudget(K=int(self.cfg.iterations))
        res = solver.solve_frame(self, phys, opt, eff_budget, record_trace=record_trace)
        x_next, v_next, terms = self.finalize_frame(
            res.phys,
            iters_run=res.telemetry.iters_run,
            compute_energy=(compute_energy and not res.telemetry.exploded),
        )
        return x_next, v_next, terms, res


FoundationSolverOracle = SceneOracle

__all__ = [
    "CoupledSystemOracle",
    "FoundationSolverOracle",
    "PhysicsOracle",
    "SceneOracle",
    "adaptive_max_coarse",
    "extract_winning_dat_normals",
]
