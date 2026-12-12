#!/usr/bin/env python3
"""Stage-by-stage CUDA-event profiler for NeDO V2 manipulation scenes & Tier-4 76k scaling.

Measures:
  1. Manipulation & pile scene bottleneck breakdown (`manip_soft_grasp_rotate`,
     `manip_cable_peg_wrap`, `manip_cloth_pinch_lift`, `manip_sheet_insert`,
     `cnt_layer_pile`, `scale_hires_cloth_tet_10k`) at K=15 and K=30.
  2. Tier-4 scaling (`10k`, `25k`, `50k`, `76k` vertices; cloth and cloth+tet coupled)
     at K=8 and K=15, with per-kernel/stage CUDA-event decomposition of
     `FusedMultigridV2Engine` and physics evaluation.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import triton

from nedo.bench_v2.scenes_batch1 import _make_cloth_layers_np, build_scene
from nedo.bench_v2.solvers import LearnedNeDOSolver, _DATTracker, _init_candidate
from nedo.checkpoint import load_optimizer
from nedo.config import Material, PhysicsConfig
from nedo.energy.tet_hessian import HeterogeneousTetSystem
from nedo.model import ModelBuilder
from nedo.nn import build_graph as build_foundation_graph
from nedo.nn import fused_backend
from nedo.nn.fused.v2 import FusedMultigridV2Engine
from nedo.physics.coupled import CoupledSystem, VertexSpringCoupling
from nedo.scenes import _cuboid_tets
from nedo.state import History

MANIP_SCENES: tuple[str, ...] = (
    "manip_soft_grasp_rotate",
    "manip_cable_peg_wrap",
    "manip_cloth_pinch_lift",
    "manip_sheet_insert",
    "cnt_layer_pile",
    "scale_hires_cloth_tet_10k",
)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _cuda_time_ms(fn) -> float:
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    e0.record()
    fn()
    e1.record()
    torch.cuda.synchronize()
    return float(e0.elapsed_time(e1))


def _profile_engine_substages(engine: FusedMultigridV2Engine, *, has_pos: bool, has_hist_pos: bool, has_inertia: bool, force_contact: bool = False) -> dict[str, float]:
    """Time every sub-stage of FusedMultigridV2Engine._forward_io using CUDA events."""
    from nedo.nn.fused.jacobi import jacobi_eigh_triton
    from nedo.nn.fused.sa_amg_kernels import (
        sa_bt_parts_kernel,
        sa_bt_reduce_kernel,
        sa_cg_spmv_pap_fused_kernel,
        sa_cg_update_p_kernel,
        sa_cg_update_xr_presmooth_kernel,
        sa_coarse_solve_only_kernel,
        sa_final_blend_reduce_kernel,
        sa_lbfgs_assemble_stats_kernel,
        sa_lbfgs_build_rhs_kernel,
        sa_lbfgs_bwd_scalars_kernel,
        sa_lbfgs_fwd_dots_kernel,
        sa_lbfgs_fwd_scalars_kernel,
        sa_prolong_add_kernel,
        sa_spmv_postsmooth_rz_fused_kernel,
        sa_spmv_restrict_fused_kernel,
    )
    from nedo.nn.fused.v2_kernels import (
        v2_krylov_decide_kernel,
        v2_krylov_hinv_cnewt_kernel,
        v2_krylov_mv_step_reduce_kernel,
        v2_krylov_ring_gram_sg_kernel,
        v2_krylov_stats_kernel,
        v2_krylov_step_scale_kernel,
        v2_krylov_trim_hsub_kernel,
    )

    io = engine.io
    b = engine._sa_bufs
    n = engine.vertices
    m = engine.krylov_dim
    m_pad = engine.m_pad
    parts, partsp, rows = engine.parts, engine.parts_p2, engine.stat_rows
    hmode = engine.hmode
    hess = io.hessian6 if hmode != 0 else engine._dummy
    s_flat = io.krylov_s.view(m, n * 3)
    y_flat = io.krylov_y.view(m, n * 3)
    has_pos_pair = has_pos and has_hist_pos
    has_cons_active = engine.has_conserve and has_inertia
    allow_gnn_skip = (not engine._exact_parity_mode) and (engine.sa_amg_nn_residual == 0.0)
    use_corot = engine.needs_levers and (not has_pos) and has_hist_pos and hmode != 0

    out: dict[str, float] = {}
    reps = 10

    def _avg(fn) -> float:
        fn()
        torch.cuda.synchronize()
        vals = [_cuda_time_ms(fn) for _ in range(reps)]
        return float(statistics.median(vals))

    # Stage 0 breakdown (snapshot/restore kscalar/valid/ptr/g_raw so reps stay consistent)
    snap_s0 = engine._snapshot_io()
    out["stage0_stats_decide_ring_gram_sg_ms"] = _avg(lambda: (
        v2_krylov_stats_kernel[(parts,)](
            io.gradient, io.last_gradient, io.last_update, io.pinned, hess,
            io.positions, io.hist_positions, s_flat, y_flat, io.krylov_valid, io.krylov_ptr,
            engine.g64, engine.s64, engine.y64, engine.d_sqrt, engine.d_inv_sqrt, engine.kstat, n,
            M=m, ROWS=rows, PARTS=partsp, HAS_HESS=(hmode != 0), HAS_POS=has_pos_pair, num_warps=4,
        ),
        v2_krylov_decide_kernel[(1,)](
            engine.kstat, io.krylov_valid, io.krylov_ptr, engine.kscalar, engine.g_raw, engine.sg_raw,
            b.contact_cooldown if b is not None else engine._zero_i64,
            b.contact_cooldown_prev if b is not None else engine._zero_i64,
            parts,
            M=m, M_PAD=m_pad, PARTS=partsp, HAS_POS=has_pos_pair,
            HAS_SA_AMG=engine.has_sa_amg, HAS_CONTACT_CD=(b is not None), num_warps=4,
        ),
        v2_krylov_ring_gram_sg_kernel[(triton.cdiv(n * 3, 512),)](
            engine.s64, engine.y64, engine.g64, s_flat, y_flat, io.krylov_valid, engine.kscalar,
            engine.g_raw, engine.sg_raw, n * 3, M=m, ROWS=512, num_warps=4,
        ),
    ))
    engine._restore_io(snap_s0)
    out["stage0_dgemm_graw_ms"] = 0.0
    out["stage0_eigh_mv_step_ms"] = _avg(lambda: (
        v2_krylov_trim_hsub_kernel[(1,)](
            engine.g_raw, io.krylov_valid, io.krylov_ptr, engine.h_sub, engine.kmeta,
            M=m, M_PAD=m_pad, WIN_W=engine.win_w, num_warps=4,
        ),
        jacobi_eigh_triton(
            engine.h_sub, engine.p_rounds, engine.q_rounds, sweeps=8,
            evals_out=engine.eigh_evals, evecs_out=engine.eigh_evecs, fast_f32=(not engine._exact_parity_mode),
        ),
        v2_krylov_hinv_cnewt_kernel[(1,)](
            engine.eigh_evals, engine.eigh_evecs, engine.sg_raw, io.krylov_valid, engine.kmeta,
            engine.h_inv, engine.c_newt, engine.yz_raw, M=m, M_PAD=m_pad, num_warps=4,
        ),
        v2_krylov_mv_step_reduce_kernel[(parts,)](
            s_flat, y_flat, engine.c_newt, io.krylov_valid, engine.kmeta, engine.g64, engine.d_inv_sqrt, io.pinned,
            engine.u_sub_raw, engine.y_step, engine.kstep_stat, n, n * 3,
            M=m, ROWS=rows, PARTS=partsp, num_warps=4,
        ),
        v2_krylov_step_scale_kernel[(parts,)](
            engine.g64, engine.u_sub_raw, engine.y_step, engine.d_inv_sqrt, io.pinned, engine.kstep_stat, engine.kmeta,
            engine.u_sub, engine.g_rem, engine.g_exact_rem, engine.g_rem_zeroed_f32, engine.grem_sq_parts, n, parts,
            ROWS=rows, PARTS=partsp, num_warps=4,
        ),
    ))
    out["stage0_total_ms"] = out["stage0_stats_decide_ring_gram_sg_ms"] + out["stage0_eigh_mv_step_ms"]

    if b is not None:
        surr_interval = 1 if (b.has_cliques or b.has_joints) else engine.sa_amg_surr_interval
        out["sa_pre_gate_ms"] = _avg(lambda: engine._sa_amg_pre_gate_io(
            has_cons_active=has_cons_active, allow_gnn_skip=allow_gnn_skip, surr_interval=surr_interval,
        ))
        out["sa_surr_build_once_ms"] = _avg(lambda: engine._sa_amg_build_surrogate_io(has_pos=has_pos))
        out["sa_surr_build_amortized_ms"] = out["sa_surr_build_once_ms"] / float(surr_interval)

        # Breakdown inside SA-AMG solve_only (for pure elastic B=0, J=0)
        if (not b.has_cliques) and (not b.has_joints):
            sa_grid = (b.sa_parts,)
            c_grid = (triton.cdiv(b.m_c, 16),)
            n_cg = engine.sa_amg_n_cg_elastic
            out["sa_lbfgs_bwd_rhs_ms"] = _avg(lambda: (
                sa_lbfgs_bwd_scalars_kernel[(1,)](
                    engine.g_raw, engine.sg_raw, io.krylov_valid, io.krylov_ptr, engine.kscalar, b.step_in_frame,
                    b.idx_w, b.rho_w, b.alphas_w, b.sy_w, b.ok_w, M=m, W=b.lbfgs_w, UPDATE_STEP=False, num_warps=1,
                ),
                sa_lbfgs_build_rhs_kernel[sa_grid](
                    engine.g64, engine.g_exact_rem, io.krylov_y.view(m, n * 3), b.d_soft, engine.update, io.pinned,
                    b.idx_w, b.alphas_w, b.ok_w, engine.kmeta, b.r_pcg, b.x_pcg, n, n * 3, b.stride_k,
                    W=b.lbfgs_w, K=b.k_cols, ROWS=b.sa_bm, PCG_F32=b.use_f32_pcg,
                    ALLOW_GALERKIN=((not b.has_cliques) and (not b.any_planar)), num_warps=4,
                ),
            ))
            t_spmv_restrict = _avg(lambda: sa_spmv_restrict_fused_kernel[sa_grid](
                b.r_pcg, b.x0_pcg, b.sa_nbr, b.sa_eid, b.sa_bdeg, b.w_e6, io.inertia_diag, b.k_contact6, io.pinned,
                b.r_live, b.f2c, b.block_cmask, b.rc_buf,
                n, b.sa_f_pad, b.n_e, b.stride_k, b.c_cnt,
                BM=b.sa_bm, K=b.k_cols, PCG_F32=b.use_f32_pcg, RC_STRIPES=b.rc_stripes, num_warps=4,
            ))
            t_coarse = _avg(lambda: sa_coarse_solve_only_kernel[c_grid](
                b.rc_buf, b.ac_inv, b.ec_buf,
                M=b.m_c, K=b.k_cols, M_PAD=b.m_c_pad, RC_STRIPES=b.rc_stripes, num_warps=4,
            ))
            t_prolong = _avg(lambda: sa_prolong_add_kernel[sa_grid](
                b.x0_pcg, b.ec_buf, b.r_live, io.pinned, b.f2c, b.x1_pcg, b.rz_buf_a, b.pap_scalar,
                n, b.stride_k, K=b.k_cols, ROWS=b.sa_bm, PCG_F32=b.use_f32_pcg, num_warps=4,
            ))
            t_spmv_post = _avg(lambda: sa_spmv_postsmooth_rz_fused_kernel[sa_grid](
                b.r_pcg, b.x1_pcg, b.sa_nbr, b.sa_eid, b.sa_bdeg, b.w_e6, io.inertia_diag, b.k_contact6, b.d_v_inv6,
                io.pinned, b.z_pcg, b.rz_buf_a, n, b.sa_f_pad, b.n_e, b.stride_k, 0.67, b.sa_parts_p2,
                BM=b.sa_bm, K=b.k_cols, PCG_F32=b.use_f32_pcg, num_warps=4,
            ))
            t_cg_pap = _avg(lambda: sa_cg_spmv_pap_fused_kernel[sa_grid](
                b.p_pcg, b.sa_nbr, b.sa_eid, b.sa_bdeg, b.w_e6, io.inertia_diag, b.k_contact6, io.pinned,
                b.ap_pcg, b.pap_scalar, n, b.sa_f_pad, b.n_e, b.stride_k, b.sa_parts_p2,
                BM=b.sa_bm, K=b.k_cols, PCG_F32=b.use_f32_pcg, num_warps=4,
            ))
            t_cg_upd = _avg(lambda: (
                sa_cg_update_xr_presmooth_kernel[sa_grid](
                    b.x_pcg, b.r_pcg, b.p_pcg, b.ap_pcg, b.d_v_inv6, io.pinned, b.x0_pcg,
                    b.rz_buf_a, b.pap_scalar, b.cg_active, b.rc_buf, n, b.stride_k, 0.67,
                    M_C=b.m_c, M_C_PAD=b.m_c_pad, K=b.k_cols, ROWS=b.sa_bm, DO_PRESMOOTH=True,
                    PCG_F32=b.use_f32_pcg, RC_STRIPES=b.rc_stripes, num_warps=4,
                ),
                sa_cg_update_p_kernel[sa_grid](
                    b.z_pcg, b.p_pcg, b.rz_buf_a, b.rz_buf_b, b.cg_active, n, b.stride_k,
                    K=b.k_cols, ROWS=b.sa_bm, PCG_F32=b.use_f32_pcg, num_warps=4,
                ),
            ))
            out["sa_vcycle_spmv_restrict_1x_ms"] = t_spmv_restrict
            out["sa_vcycle_coarse_solve_1x_ms"] = t_coarse
            out["sa_vcycle_prolong_1x_ms"] = t_prolong
            out["sa_vcycle_spmv_post_1x_ms"] = t_spmv_post
            out["sa_cg_spmv_pap_1x_ms"] = t_cg_pap
            out["sa_cg_upd_xrp_1x_ms"] = t_cg_upd
            out["sa_pcg_all_est_ms"] = n_cg * (t_spmv_restrict + t_coarse + t_prolong + t_spmv_post + t_cg_pap + t_cg_upd)
            out["sa_lbfgs_fwd_blend_ms"] = _avg(lambda: (
                sa_lbfgs_fwd_dots_kernel[(parts,)](
                    b.x_pcg, io.krylov_y.view(m, n * 3), b.idx_w, b.ok_w, b.yr_parts, b.yhy_parts,
                    n, n * 3, b.stride_k, partsp, W=b.lbfgs_w, ROWS=rows, num_warps=4,
                ),
                sa_lbfgs_fwd_scalars_kernel[(1,)](
                    engine.g_raw, b.idx_w, b.rho_w, b.alphas_w, b.sy_w, b.ok_w, b.yr_parts, b.yhy_parts, engine.kmeta,
                    b.cfwd_w, b.gamma_buf, b.gal_yz_raw, parts, 0.15, 0.60, 0.30,
                    M=m, M_PAD=m_pad, W=b.lbfgs_w, PARTS=partsp,
                    ALLOW_GALERKIN=((not b.has_cliques) and (not b.any_planar)), num_warps=4,
                ),
                sa_lbfgs_assemble_stats_kernel[(parts,)](
                    b.x_pcg, io.krylov_s.view(m, n * 3), engine.g64, engine.u_sub, engine.z64, engine.z_proj,
                    b.gal_stat, engine.kmeta, b.d_v_inv6, io.pinned, b.idx_w, b.cfwd_w, b.ok_w, b.gamma_buf,
                    b.p_amg, b.amg_stat, n, n * 3, parts, b.stride_k, 0.30,
                    W=b.lbfgs_w, K=b.k_cols, PARTS=partsp, ROWS=rows,
                    ALLOW_GALERKIN=((not b.has_cliques) and (not b.any_planar)), num_warps=4,
                ),
                sa_bt_parts_kernel[(parts,)](
                    engine.g64, b.d_v_inv6, io.last_gradient, io.last_update, io.pinned, b.p_amg, b.x_pcg, b.amg_stat, b.bt_parts,
                    io.gradient, io.inertia_diag, engine.tm_stat,
                    n, parts, b.stride_k, 0.30, engine.sa_amg_nn_residual,
                    K=b.k_cols, PARTS=partsp, ROWS=rows, COMPUTE_TM_MOM=has_cons_active, num_warps=4,
                ),
                sa_bt_reduce_kernel[(1,)](
                    b.bt_parts, b.ca_parts, engine.kscalar, b.contact_cooldown, b.blend_meta, parts,
                    PARTS=partsp, UPDATE_COOLDOWN=False, num_warps=4,
                ),
                sa_final_blend_reduce_kernel[(parts,)](
                    b.p_amg, b.x_pcg, engine.g64, b.d_v_inv6, engine.u_krylov, io.gradient, io.last_gradient, io.last_update,
                    io.inertia_diag, io.pinned, b.amg_stat, b.ca_parts, engine.kscalar, engine.kmeta,
                    engine.kstep_stat, engine.grem_sq_parts, io.krylov_valid, io.ext_force_seen,
                    io.log_scale, engine.ls_krylov, engine.log_scale, engine.update, engine.last_gradient,
                    b.blend_meta, engine.mom_stat, engine.tm_stat,
                    n, parts, b.stride_k, 0.30, engine.sa_amg_nn_residual, engine.max_log_scale,
                    M=m, M_PAD=m_pad, K=b.k_cols, PARTS=partsp, ROWS=rows,
                    HAS_CONSERVE=has_cons_active, HAS_INERT=True, SKIP_GNN=allow_gnn_skip, HAS_HESS=(hmode != 0), num_warps=4,
                ),
            ))

        out["sa_solve_only_total_ms"] = _avg(lambda: engine._sa_amg_solve_only_io(
            has_cons_active=has_cons_active, allow_gnn_skip=allow_gnn_skip, use_corot=use_corot,
        ))
    return out


@torch.no_grad()
def profile_manipulation_scenes(ckpt_path: str, device: torch.device, ks: tuple[int, ...] = (15, 30)) -> dict[str, Any]:
    net = load_optimizer(ckpt_path, device)
    net.eval()
    results: dict[str, Any] = {}

    for sid in MANIP_SCENES:
        prob = build_scene(sid, device=device)
        solver = LearnedNeDOSolver(net, device, name="profile_v2", use_fused=True)
        solver.reset_scene(prob)
        engine = getattr(solver.runner, "_v2", None)
        is_v2 = isinstance(engine, FusedMultigridV2Engine)

        # Warm up 10 frames so contact is genuinely engaged (most manip scenes squeeze/contact by frame 10-25)
        x = prob.initial_positions.clone()
        v = prob.initial_velocity.clone()
        b_pos = prob.initial_body()
        warmup_frames = min(20, max(5, prob.manifest.num_frames // 5))
        for f in range(warmup_frames):
            ctrl = prob.control_at(f)
            ctx = prob.prepare_step(x, b_pos, ctrl)
            out = solver.solve_step(prob, x, v, b_pos, ctrl, ctx, K=15)
            v = (out.positions - x) / prob.dt
            x = out.positions
            b_pos = out.body_positions

        scene_entry: dict[str, Any] = {
            "num_nodes": prob.num_nodes,
            "energy_contract": prob.energy_contract,
            "dat_enabled": prob.dat_enabled,
            "is_fused_v2": is_v2,
            "by_k": {},
        }

        # Profile 5 active frames at each K
        for K in ks:
            acc = {
                "prepare_step_ms": 0.0,
                "init_cand_ms": 0.0,
                "eval_grad_hess_ms": 0.0,
                "runner_total_ms": 0.0,
                "runner_ensure_topo_ms": 0.0,
                "runner_copy_io_ms": 0.0,
                "runner_replay_ms": 0.0,
                "project_dat_ms": 0.0,
                "eval_post_energy_ms": 0.0,
                "tracker_misc_ms": 0.0,
                "total_solve_step_ms": 0.0,
                "flag_run_gnn": 0,
                "flag_run_krylov": 0,
                "flag_run_sa": 0,
                "flag_rebuild_surr": 0,
                "iters": 0,
            }
            n_frames = 5
            x_cur = x.clone()
            v_cur = v.clone()
            b_cur = b_pos.clone() if b_pos is not None else None
            pinned = prob.pinned
            free = ~pinned

            for df in range(n_frames):
                f = min(warmup_frames + df, prob.manifest.num_frames - 1)
                ctrl = prob.control_at(f)
                _sync(device)
                tp0 = time.perf_counter()
                ctx = prob.prepare_step(x_cur, b_cur, ctrl)
                _sync(device)
                acc["prepare_step_ms"] += (time.perf_counter() - tp0) * 1000.0

                x_c = x_cur.to(device=device, dtype=torch.float32)
                v_c = v_cur.to(device=device, dtype=torch.float32)
                inertial = prob.predict(x_c, v_c, ctrl)
                b_tgt = ctrl.body_next.to(device=device, dtype=torch.float32) if ctrl.body_next is not None else b_cur
                tracker = _DATTracker(free) if prob.dat_enabled else None

                _sync(device)
                t_step0 = time.perf_counter()

                t0 = time.perf_counter()
                cand, b_it = _init_candidate(prob, x_c, inertial, b_cur, ctrl, ctx, tracker)
                _sync(device)
                acc["init_cand_ms"] += (time.perf_counter() - t0) * 1000.0

                for _it in range(K):
                    t1 = time.perf_counter()
                    e_before_t, grad, h6 = prob.eval_f32(
                        cand, inertial, x_c, ctx, need_energy=prob.dat_enabled, need_grad=True, need_hess=solver.use_hess,
                    )
                    _sync(device)
                    acc["eval_grad_hess_ms"] += (time.perf_counter() - t1) * 1000.0
                    assert grad is not None
                    e_before = float(e_before_t.item()) if e_before_t is not None else 0.0

                    t2 = time.perf_counter()
                    if is_v2 and engine is not None:
                        assert solver.history is not None
                        te0 = time.perf_counter()
                        if engine.has_sa_amg and prob.inertia_diag is not None:
                            x_rest = None if solver.history.positions is None else solver.history.positions[0]
                            engine._ensure_sa_amg_topo(
                                x_rest, h6, prob.inertia_diag, history=solver.history, has_pos=False,
                            )
                        _sync(device)
                        acc["runner_ensure_topo_ms"] += (time.perf_counter() - te0) * 1000.0

                        tc0 = time.perf_counter()
                        has_pos, has_hist_pos, has_inertia = engine._copy_inputs_to_io(
                            grad[None], solver.history, pinned, h6, prob.inertia_diag, None,
                        )
                        _sync(device)
                        acc["runner_copy_io_ms"] += (time.perf_counter() - tc0) * 1000.0

                        tr0 = time.perf_counter()
                        cg = engine._auto_graphs.get((has_pos, has_hist_pos, has_inertia))
                        if cg is None:
                            snap = engine._snapshot_io()
                            cg = engine._ensure_auto_graph(has_pos, has_hist_pos, has_inertia)
                            engine._restore_io(snap)
                        cg.replay()
                        _sync(device)
                        acc["runner_replay_ms"] += (time.perf_counter() - tr0) * 1000.0

                        upd = engine.update
                        next_hist = engine._build_output_history(solver.history, None, has_pos, has_hist_pos, has_inertia)
                        if engine._sa_bufs is not None:
                            sb = engine._sa_bufs
                            acc["flag_run_gnn"] += int(sb.flag_run_gnn.item())
                            acc["flag_run_krylov"] += int(sb.flag_run_krylov.item())
                            acc["flag_run_sa"] += int(sb.flag_run_sa.item())
                            acc["flag_rebuild_surr"] += int(sb.flag_rebuild_surr.item())
                    else:
                        kwargs: dict[str, Any] = {
                            "gradient": grad[None], "history": solver.history, "pinned": pinned, "graph": solver.graph,
                        }
                        if solver.use_hess:
                            kwargs["hessian6"] = h6
                            kwargs["inertia_diag"] = prob.inertia_diag
                        upd, next_hist = solver.runner(**kwargs)
                    _sync(device)
                    acc["runner_total_ms"] += (time.perf_counter() - t2) * 1000.0

                    t3 = time.perf_counter()
                    dx = upd[0].masked_fill(pinned[:, None], 0.0)
                    x_prop = cand + dx
                    if ctrl.pin_targets is not None and bool(pinned.any()):
                        x_prop[pinned] = cand[pinned]
                    _sync(device)
                    acc["tracker_misc_ms"] += (time.perf_counter() - t3) * 1000.0

                    if prob.dat_enabled:
                        t4 = time.perf_counter()
                        proj = prob.project_dat(x_prop, cand, b_it, b_tgt, ctx)
                        x_new = proj.positions
                        b_it = proj.body_positions
                        _sync(device)
                        acc["project_dat_ms"] += (time.perf_counter() - t4) * 1000.0

                        t5 = time.perf_counter()
                        e_after_t, _, _ = prob.eval_f32(x_new, inertial, x_c, ctx, need_energy=True, need_grad=False, need_hess=False)
                        _sync(device)
                        acc["eval_post_energy_ms"] += (time.perf_counter() - t5) * 1000.0

                        t6 = time.perf_counter()
                        e_after = float(e_after_t.item()) if e_after_t is not None else e_before
                        if tracker is not None:
                            tracker.record(cand, x_prop, x_new, proj.clipped_mask, proj.contact_normals, proj.needs_refresh, e_before, e_after)
                        log_scale = next_hist.log_scale if solver._max_log_scale is None else next_hist.log_scale.clamp_max(solver._max_log_scale)
                        solver.history = History(
                            next_hist.last_gradient,
                            (x_new - cand)[None],
                            log_scale,
                            next_hist.latent,
                            positions=x_new[None] if next_hist.positions is not None else None,
                            ext_force_seen=next_hist.ext_force_seen,
                            krylov_s=next_hist.krylov_s,
                            krylov_y=next_hist.krylov_y,
                            krylov_valid=next_hist.krylov_valid,
                            krylov_ptr=next_hist.krylov_ptr,
                        )
                        _sync(device)
                        acc["tracker_misc_ms"] += (time.perf_counter() - t6) * 1000.0
                    else:
                        x_new = x_prop
                        solver.history = next_hist

                    cand = x_new
                    acc["iters"] += 1

                _sync(device)
                acc["total_solve_step_ms"] += (time.perf_counter() - t_step0) * 1000.0
                v_cur = (cand - x_cur) / prob.dt
                x_cur = cand
                b_cur = b_it

            # Also measure un-instrumented true wall-clock (zero extra syncs between stages!)
            true_ms_list = []
            for df in range(5):
                f = min(warmup_frames + df, prob.manifest.num_frames - 1)
                ctrl = prob.control_at(f)
                ctx = prob.prepare_step(x_cur, b_cur, ctrl)
                out = solver.solve_step(prob, x_cur, v_cur, b_cur, ctrl, ctx, K=K)
                true_ms_list.append(out.wall_ms)
                v_cur = (out.positions - x_cur) / prob.dt
                x_cur = out.positions
                b_cur = out.body_positions

            per_frame = {k: (v / n_frames if k.endswith("_ms") else v) for k, v in acc.items()}
            per_frame["true_uninstrumented_solve_step_p50_ms"] = float(statistics.median(true_ms_list))
            per_frame["true_uninstrumented_solve_step_mean_ms"] = float(statistics.mean(true_ms_list))
            scene_entry["by_k"][str(K)] = per_frame

        results[sid] = scene_entry
        k15 = scene_entry["by_k"]["15"]
        k30 = scene_entry["by_k"].get("30", {})
        print(
            f"[manip] {sid:26s} N={prob.num_nodes:5d} | K15 true={k15['true_uninstrumented_solve_step_p50_ms']:6.2f}ms "
            f"(eval={k15['eval_grad_hess_ms']:5.1f} run={k15['runner_total_ms']:5.1f} "
            f"[topo={k15['runner_ensure_topo_ms']:4.1f} cp={k15['runner_copy_io_ms']:4.1f} cg={k15['runner_replay_ms']:5.1f}] "
            f"dat={k15['project_dat_ms']:5.1f} postE={k15['eval_post_energy_ms']:4.1f} misc={k15['tracker_misc_ms']:4.1f} "
            f"gnn/sa={k15['flag_run_gnn']}/{k15['flag_run_sa']})"
            + (f" | K30 true={k30['true_uninstrumented_solve_step_p50_ms']:6.2f}ms" if k30 else ""),
            flush=True,
        )
    return results


def _build_cloth_mesh(nx: int, ny: int, device: torch.device):
    v_np, f_np, _ = _make_cloth_layers_np(nx, ny, length_x=1.0, width_z=1.0, y_levels=[0.0])
    rest = torch.as_tensor(v_np, dtype=torch.float32, device=device)
    faces = torch.as_tensor(f_np, dtype=torch.long, device=device)
    pinned = torch.zeros(len(rest), dtype=torch.bool, device=device)
    ids = torch.arange(nx * ny, dtype=torch.long, device=device).reshape(nx, ny)
    pinned[ids[:2, :2].reshape(-1)] = True
    pinned[ids[-2:, :2].reshape(-1)] = True
    phys = PhysicsConfig(dt=1.0 / 60.0, gravity=9.81, body_contact_stiffness=0.0, cloth_contact_stiffness=0.0)
    mat = Material(density=0.25, tri_ke=100.0, tri_ka=200.0, edge_ke=1e-2, friction=0.0)
    model = ModelBuilder(rest, faces, pinned=pinned).build(mat, phys)
    sys_c = CoupledSystem(
        name=f"cloth_{nx}x{ny}",
        dt=1.0 / 60.0,
        device=device,
        cloth_model=model,
        cloth_x0=model.rest.clone(),
        cloth_v0=torch.zeros_like(model.rest),
        combination="cloth_only",
    )
    return sys_c


def _build_coupled_cloth_tet(cloth_n: int, tet_cells: int, device: torch.device):
    tet_np, tets_np = _cuboid_tets(tet_cells, tet_cells, tet_cells, 0.30 / tet_cells)
    tet_np[:, 0] -= 0.15
    tet_np[:, 1] -= 0.31
    tet_np[:, 2] -= 0.15
    tet_rest = torch.as_tensor(tet_np, dtype=torch.float32, device=device)
    tets = torch.as_tensor(tets_np, dtype=torch.long, device=device)
    young = 1e5
    nu = 0.45
    mu = torch.full((len(tets),), young / (2.0 * (1.0 + nu)), dtype=torch.float32, device=device)
    lam = torch.full((len(tets),), young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)) + young / (2.0 * (1.0 + nu)), dtype=torch.float32, device=device)
    tet = HeterogeneousTetSystem(
        rest=tet_rest, tets=tets, tet_mu=mu, tet_lam=lam,
        tet_density=torch.full((len(tets),), 1000.0, dtype=torch.float32, device=device),
        pinned=torch.zeros(len(tet_rest), dtype=torch.bool, device=device),
        dt=1.0 / 60.0, gravity=9.81,
    )
    cv_np, cf_np, _ = _make_cloth_layers_np(cloth_n, cloth_n, length_x=1.0, width_z=1.0, y_levels=[0.0])
    c_rest = torch.as_tensor(cv_np, dtype=torch.float32, device=device)
    c_faces = torch.as_tensor(cf_np, dtype=torch.long, device=device)
    c_pinned = torch.zeros(len(c_rest), dtype=torch.bool, device=device)
    c_ids = torch.arange(cloth_n * cloth_n, dtype=torch.long, device=device).reshape(cloth_n, cloth_n)
    c_pinned[c_ids[:2, :2].reshape(-1)] = True
    c_pinned[c_ids[-2:, :2].reshape(-1)] = True
    c_pinned[c_ids[:2, -2:].reshape(-1)] = True
    c_pinned[c_ids[-2:, -2:].reshape(-1)] = True
    phys = PhysicsConfig(dt=1.0 / 60.0, gravity=9.81, body_contact_stiffness=0.0, cloth_contact_stiffness=0.0)
    cmat = Material(density=0.25, tri_ke=100.0, tri_ka=200.0, edge_ke=1e-2, friction=0.0)
    cloth_model = ModelBuilder(c_rest, c_faces, pinned=c_pinned).build(cmat, phys)
    off_cloth = len(tet_rest)
    tet_top = np.nonzero(tet_np[:, 1] >= tet_np[:, 1].max() - 1e-6)[0]
    stride = max(1, len(tet_top) // 25)
    chosen_tet = tet_top[::stride][:25]
    d2 = ((tet_np[chosen_tet][:, [0, 2]][:, None, :] - cv_np[:, [0, 2]][None, :, :]) ** 2).sum(axis=-1)
    chosen_cloth = np.argmin(d2, axis=1)
    rest_lens = np.linalg.norm(tet_np[chosen_tet] - cv_np[chosen_cloth], axis=-1)
    vs = VertexSpringCoupling(
        vertex_a=torch.as_tensor(chosen_tet, dtype=torch.long, device=device),
        vertex_b=torch.as_tensor(off_cloth + chosen_cloth, dtype=torch.long, device=device),
        stiffness=torch.full((len(chosen_tet),), 2e4, dtype=torch.float32, device=device),
        rest_length=torch.as_tensor(rest_lens, dtype=torch.float32, device=device),
    )
    return CoupledSystem(
        name=f"coupled_{cloth_n}x{cloth_n}_tet{tet_cells}",
        dt=1.0 / 60.0,
        device=device,
        tet=tet,
        tet_x0=tet_rest,
        tet_v0=torch.zeros_like(tet_rest),
        cloth_model=cloth_model,
        cloth_x0=cloth_model.rest.clone(),
        cloth_v0=torch.zeros_like(cloth_model.rest),
        vertex_spring_couplings=[vs],
        combination="cloth+tet",
    )


@torch.no_grad()
def profile_tier4_scaling(ckpt_path: str, device: torch.device) -> dict[str, Any]:
    net = load_optimizer(ckpt_path, device)
    net.eval()

    configs: list[tuple[str, Any]] = [
        ("cloth_10k", lambda: _build_cloth_mesh(100, 100, device)),
        ("cloth_25k", lambda: _build_cloth_mesh(158, 158, device)),
        ("cloth_50k", lambda: _build_cloth_mesh(224, 224, device)),
        ("cloth_76k", lambda: _build_cloth_mesh(276, 276, device)),
        ("coupled_10k", lambda: _build_coupled_cloth_tet(85, 14, device)),
        ("coupled_30k", lambda: _build_coupled_cloth_tet(145, 20, device)),
        ("coupled_76k", lambda: _build_coupled_cloth_tet(224, 29, device)),
    ]

    results: dict[str, Any] = {}
    for label, builder in configs:
        sys_c = builder()
        n = sys_c.num_nodes
        x0 = sys_c.initial_positions.clone()
        _, _, h_rest = sys_c.eval_all(x0, x0, x0, need_energy=False, need_grad=False, need_hess=True)
        assert h_rest is not None
        v_stiff = ((h_rest[:, 0] + h_rest[:, 1] + h_rest[:, 2]) / 3.0).clamp_min(1e-6)
        graph = build_foundation_graph(
            sys_c.adjacency, n,
            multigrid=getattr(net, "multigrid", False),
            coarse_levels=getattr(net, "coarse_levels", 2),
            coarsen_mode=getattr(net, "coarsen_mode", "fixed"),
            target_coarsen_ratio=getattr(net, "target_coarsen_ratio", 10.0),
            vertex_stiffness=v_stiff,
            amg_ratio_threshold=getattr(net, "amg_ratio_threshold", 10.0),
        )
        cls = fused_backend(net, graph)
        assert cls is not None
        runner = cls(net, graph, n)
        engine: FusedMultigridV2Engine = runner._v2
        assert engine is not None

        hist = net.initial_history(x0[None])
        x = x0.clone()
        v = torch.zeros_like(x0)
        inertial = x + sys_c.dt * v

        # Warmup 3 frames of K=8 so all caches, graphs, and Krylov ring buffers are warm
        for _ in range(3):
            for _it in range(8):
                _, g, h6 = sys_c.eval_all(x, inertial, x0, need_energy=False, need_grad=True, need_hess=True)
                assert g is not None and h6 is not None
                upd, hist = runner(gradient=g[None], history=hist, pinned=sys_c.pinned, graph=graph, hessian6=h6, inertia_diag=sys_c.inertia_diag)
                x = x + upd[0].masked_fill(sys_c.pinned[:, None], 0.0)
            v = (x - x0) / sys_c.dt
            x0 = x.clone()
            inertial = x0 + sys_c.dt * v

        # 1. Measure standalone physics eval_all (grad + hess) per iter
        phys_times = []
        for _ in range(15):
            phys_times.append(
                _cuda_time_ms(
                    lambda s=sys_c, x_i=x, in_i=inertial, x0_i=x0: s.eval_all(
                        x_i, in_i, x0_i, need_energy=False, need_grad=True, need_hess=True,
                    )
                )
            )
        phys_p50 = float(statistics.median(phys_times))

        # 2. Measure standalone FusedMultigridV2Engine.__call__ per iter (with real sequence of K=15)
        _, g, h6 = sys_c.eval_all(x, inertial, x0, need_energy=False, need_grad=True, need_hess=True)
        assert g is not None and h6 is not None
        solver_k8_ms = []
        solver_k15_ms = []
        full_k8_ms = []
        full_k15_ms = []
        for K, s_list, f_list in ((8, solver_k8_ms, full_k8_ms), (15, solver_k15_ms, full_k15_ms)):
            for _rep in range(10):
                # Standalone solver K iters
                _sync(device)
                ts0 = time.perf_counter()
                h_loc = hist
                for _it in range(K):
                    upd, h_loc = runner(gradient=g[None], history=h_loc, pinned=sys_c.pinned, graph=graph, hessian6=h6, inertia_diag=sys_c.inertia_diag)
                _sync(device)
                s_list.append((time.perf_counter() - ts0) * 1000.0)

                # Full frame (physics + solver) K iters
                _sync(device)
                tf0 = time.perf_counter()
                xc = x0.clone()
                h_loc = hist
                for _it in range(K):
                    _, gk, hk = sys_c.eval_all(xc, inertial, x0, need_energy=False, need_grad=True, need_hess=True)
                    assert gk is not None and hk is not None
                    upd, h_loc = runner(gradient=gk[None], history=h_loc, pinned=sys_c.pinned, graph=graph, hessian6=hk, inertia_diag=sys_c.inertia_diag)
                    xc = xc + upd[0].masked_fill(sys_c.pinned[:, None], 0.0)
                _sync(device)
                f_list.append((time.perf_counter() - tf0) * 1000.0)

        # 3. Stage-by-stage CUDA-event breakdown inside FusedMultigridV2Engine
        substages = _profile_engine_substages(engine, has_pos=False, has_hist_pos=True, has_inertia=True)

        k8_full_p50 = float(statistics.median(full_k8_ms))
        k15_full_p50 = float(statistics.median(full_k15_ms))
        k8_sol_p50 = float(statistics.median(solver_k8_ms))
        k15_sol_p50 = float(statistics.median(solver_k15_ms))

        entry = {
            "num_nodes": n,
            "num_edges": int(engine._sa_bufs.n_e) if engine._sa_bufs is not None else 0,
            "coarse_c": int(engine._sa_bufs.c_cnt) if engine._sa_bufs is not None else 0,
            "sa_parts": int(engine._sa_bufs.sa_parts) if engine._sa_bufs is not None else 0,
            "phys_eval_1iter_p50_ms": phys_p50,
            "solver_k8_p50_ms": k8_sol_p50,
            "solver_k15_p50_ms": k15_sol_p50,
            "full_frame_k8_p50_ms": k8_full_p50,
            "full_frame_k8_hz": 1000.0 / max(k8_full_p50, 1e-6),
            "full_frame_k15_p50_ms": k15_full_p50,
            "full_frame_k15_hz": 1000.0 / max(k15_full_p50, 1e-6),
            "substages_1iter_ms": substages,
        }
        results[label] = entry
        print(
            f"[tier4] {label:12s} N={n:6d} E={entry['num_edges']:7d} | "
            f"K8 full={k8_full_p50:6.2f}ms ({entry['full_frame_k8_hz']:5.1f}Hz) [sol={k8_sol_p50:5.2f} phys={phys_p50*8:5.2f}] | "
            f"K15 full={k15_full_p50:6.2f}ms ({entry['full_frame_k15_hz']:5.1f}Hz) [sol={k15_sol_p50:5.2f} phys={phys_p50*15:5.2f}] | "
            f"1-iter: stg0={substages['stage0_total_ms']:.3f} (mm={substages['stage0_dgemm_graw_ms']:.3f}) "
            f"surr_am={substages.get('sa_surr_build_amortized_ms', 0.0):.3f} "
            f"solve={substages.get('sa_solve_only_total_ms', 0.0):.3f} "
            f"(coarse1x={substages.get('sa_vcycle_coarse_solve_1x_ms', 0.0):.3f} "
            f"spmvR={substages.get('sa_vcycle_spmv_restrict_1x_ms', 0.0):.3f} "
            f"spmvP={substages.get('sa_vcycle_spmv_post_1x_ms', 0.0):.3f} "
            f"pap={substages.get('sa_cg_spmv_pap_1x_ms', 0.0):.3f})",
            flush=True,
        )
        del sys_c, runner, engine, graph
        torch.cuda.empty_cache()

    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Profile NeDO V2 manipulation scenes & Tier-4 76k scaling")
    ap.add_argument("--ckpt", type=str, default="/data/shared/runs/unified/w8_preres4k_k6_15/weights_ema_002000.pt")
    ap.add_argument("--mode", choices=("all", "manip", "tier4"), default="all")
    ap.add_argument("--tag", type=str, default="baseline")
    ap.add_argument("--out-json", type=str, required=True)
    args = ap.parse_args()

    device = torch.device("cuda")
    payload: dict[str, Any] = {
        "tag": args.tag,
        "gpu": torch.cuda.get_device_name(0),
        "ckpt": args.ckpt,
    }
    if args.mode in ("all", "manip"):
        payload["manip"] = profile_manipulation_scenes(args.ckpt, device)
    if args.mode in ("all", "tier4"):
        payload["tier4"] = profile_tier4_scaling(args.ckpt, device)

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[profile] saved report to {out_p}", flush=True)


if __name__ == "__main__":
    main()
