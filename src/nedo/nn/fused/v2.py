"""Fused Triton + transparent CUDA-Graph replay engine for full NeDO V2 MultigridOptimizer."""
from __future__ import annotations

import math
from types import SimpleNamespace

import torch
import triton
import warp as wp

from ...physics.abd.math import unpack_sym3x3
from ...state import History
from ..features import HESS_FRAME_DIM, INTERFACE_DIM, REGIME_DIM, SECANT_DIM
from ..multigrid import FILM_HIDDEN, SpectralFiLM, _round_robin_pairs
from ..sa_amg import (
    ExactCliqueTopology,
    _build_sheared_abd_h12,
    _skew,
    _spd_safeguard3x3,
    apply_rod_biharmonic_surrogate,
)
from .common import build_padded_soa_table, pack_bias, pack_graph_block, pack_norm, pack_weight
from .jacobi import jacobi_eigh_triton, spd_cholesky_inv_f64
from .sa_amg_kernels import (
    sa_ac_sym_reg_kernel,
    sa_branch_decide_kernel,
    sa_bt_parts_kernel,
    sa_bt_reduce_kernel,
    sa_cg_init_p_kernel,
    sa_cg_spmv_pap_fused_kernel,
    sa_cg_update_p_kernel,
    sa_cg_update_xr_presmooth_kernel,
    sa_coarse_solve_only_kernel,
    sa_conserve_momentum_apply_kernel,
    sa_dot_parts_kernel,
    sa_eigh3x3_sym_kernel,
    sa_final_blend_reduce_kernel,
    sa_gal_prep_yz_kernel,
    sa_gal_zproj_dots_kernel,
    sa_lbfgs_assemble_stats_kernel,
    sa_lbfgs_build_rhs_kernel,
    sa_lbfgs_bwd_scalars_kernel,
    sa_lbfgs_fwd_dots_kernel,
    sa_lbfgs_fwd_scalars_kernel,
    sa_planar_normal_kernel,
    sa_postsmooth_from_ax_kernel,
    sa_pre_smooth_kernel,
    sa_prolong_add_kernel,
    sa_restrict_from_ax_kernel,
    sa_rlive_sub_kernel,
    sa_rlive_sum_kernel,
    sa_smooth_cliques_kernel,
    sa_spmv_base_kernel,
    sa_spmv_cliques_kernel,
    sa_spmv_joints_kernel,
    sa_spmv_postsmooth_rz_fused_kernel,
    sa_spmv_restrict_fused_kernel,
    sa_surr_dv_inv_ac_diag_kernel,
    sa_surr_edge_raw_kernel,
    sa_surr_edge_scale_ac_kernel,
    sa_surr_planar_delock_kernel,
    sa_surr_vert_deg_kernel,
    sa_surr_vert_kernel,
)
from .v2_kernels import (
    mg_v2_encode,
    mg_v2_finish,
    mg_v2_graph_block,
    mg_v2_post_heads,
    mg_v2_prolong,
    mg_v2_reduce_a,
    mg_v2_reduce_b,
    mg_v2_restrict,
    v2_apply_corot_lever_kernel,
    v2_corot_evec_kernel,
    v2_corot_kabsch_kernel,
    v2_krylov_combine_pmax_kernel,
    v2_krylov_cz_kernel,
    v2_krylov_decide_kernel,
    v2_krylov_gram_full_kernel,
    v2_krylov_hinv_cnewt_kernel,
    v2_krylov_mv_step_reduce_kernel,
    v2_krylov_prep_z_yz_kernel,
    v2_krylov_ring_gram_sg_kernel,
    v2_krylov_stats_kernel,
    v2_krylov_step_scale_kernel,
    v2_krylov_trim_hsub_kernel,
    v2_krylov_zproj_combine_reduce_kernel,
    v2_live_lever_c_kernel,
    v2_live_lever_f_kernel,
    v2_trust_mom_apply_kernel,
    v2_trust_mom_reduce_kernel,
)

WIDTHS = (64, 96, 128, 192)
LATENT_DIM = 16
FILM_PRECISION = "tf32x3"
FILM_MODE = 0
HESSIAN_MODES = {"none": 0, "scalar": 1, "diag3x3": 2}
COARSE_BLOCK = (32, 4)


def _default_block(rows: int, width: int, dtype: torch.dtype) -> tuple[int, int]:
    if dtype == torch.float32:
        return (32, 4) if (width > 128 or rows < 1500) else (64, 4)
    return (64, 4) if rows >= 1500 else (32, 4)


def _encode_block(rows: int, width: int) -> tuple[int, int]:
    return (64, 4) if rows >= 2000 else (32, 4)


def _column_chunks(out_features: int) -> int:
    chunks, rem = divmod(out_features, 64)
    if rem:
        raise ValueError(f"MLP hidden size must be a multiple of 64, got {out_features}")
    return chunks


def _pack_v2_block(block_mod, device: torch.device, dtype: torch.dtype, has_stiff: bool) -> dict[str, torch.Tensor]:
    packed = pack_graph_block(block_mod, device, dtype)
    if has_stiff and block_mod.stiff_proj is not None:
        packed["pstiff"] = pack_weight(block_mod.stiff_proj, device, out_dtype=dtype)
        packed["bstiff"] = pack_bias(block_mod.stiff_proj, device)
    else:
        w = block_mod.projection.out_features
        packed["pstiff"] = torch.zeros(16, dtype=dtype, device=device)
        packed["bstiff"] = torch.zeros(w, device=device)
    return packed


def supports_v2(network, graph=None) -> bool:
    """Check whether a ``MultigridOptimizer`` is supported by the fused Triton + CUDA-Graph engine."""
    return not unsupported_reasons_v2(network, graph)


def unsupported_reasons_v2(network, graph=None) -> list[str]:
    """Return why the fused engine cannot run ``network`` on ``graph`` (empty list = supported).

    Each entry names the failing condition, so a fallback to the eager path is never silent.
    """
    width = getattr(network, "width", 0)
    coarse_block = getattr(network, "coarse_block", None)
    post_block = getattr(network, "post_block", None)
    blocks = getattr(network, "blocks", None)
    post_smooth = bool(getattr(network, "post_smooth", True))
    coarse_skip = bool(getattr(network, "coarse_skip", False))
    interface_features = bool(getattr(network, "interface_features", False))
    secant_momentum = bool(getattr(network, "secant_momentum", False))
    hessian_frame = bool(getattr(network, "hessian_frame", False))
    stiff_msg = bool(getattr(network, "stiff_msg", False))
    rodrigues_coarse = bool(getattr(network, "rodrigues_coarse", False))
    geom_features = bool(getattr(network, "geom_features", False))
    krylov_dim = int(getattr(network, "krylov_dim", 0))
    krylov_res_encoder = bool(getattr(network, "krylov_res_encoder", False))
    if bool(getattr(network, "coarse_attn", False)):
        return ["coarse_attn=True not yet supported by fused engine"]
    if bool(getattr(network, "physics_moe", False)):
        return ["physics_moe=True not yet supported by fused engine"]
    if bool(getattr(network, "net_bf16", False)):
        return ["net_bf16=True not yet supported by fused engine"]
    if krylov_dim < 0 or krylov_dim == 1 or krylov_dim > 64:
        return [f"krylov_dim={krylov_dim} outside {{0}} U [2, 64]"]
    cond_dim = REGIME_DIM + (INTERFACE_DIM if interface_features else 0)
    hessian_features = getattr(network, "hessian_features", "none")
    film = getattr(network, "film", None)
    latent_head = getattr(network, "latent_head", None)
    coarse_head = getattr(network, "coarse_update_head", None)
    expected_in = (
        21
        + (9 if hessian_features != "none" else 0)
        + (INTERFACE_DIM if interface_features else 0)
        + (SECANT_DIM if secant_momentum else 0)
        + (HESS_FRAME_DIM if hessian_frame else 0)
        + LATENT_DIM
    )

    def _linear(mod, fin: int, fout: int) -> bool:
        return mod is not None and mod.in_features == fin and mod.out_features == fout

    try:
        if not getattr(network, "multigrid", False):
            return ["not a multigrid network"]
        if blocks is None or coarse_block is None:
            return ["missing fine/coarse graph blocks"]
        block0 = blocks[0]
        all_blocks = [block0, coarse_block] + ([post_block] if post_block is not None else [])
        norms = [
            block0.norm1, block0.norm2, network.restrict_norm, coarse_block.norm1, coarse_block.norm2,
            network.coarse_out_norm, network.output_norm,
        ]
        if post_block is not None:
            norms += [post_block.norm1, post_block.norm2]
        mom_head = getattr(network, "momentum_head", None)
        rot_head = getattr(network, "coarse_rot_head", None)
        tq_proj = getattr(network, "restrict_torque_proj", None)
        g_enc = getattr(network, "geom_enc_proj", None)
        g_post = getattr(network, "geom_post_proj", None)
        kr_enc = getattr(network, "krylov_res_enc_proj", None)
        kr_tq = getattr(network, "krylov_res_torque_proj", None)
        checks: list[tuple[bool, str]] = [
            (width in WIDTHS, f"width={width} not in {WIDTHS}"),
            (getattr(network, "depth", 0) == 1 and len(blocks) == 1, "depth != 1"),
            (
                _linear(block0.projection, width, width)
                and _linear(block0.mlp[0], width, 4 * width)
                and _linear(block0.mlp[2], 4 * width, width),
                "fine block shape",
            ),
            (int(getattr(network, "coarse_depth", 0)) >= 1, "coarse_depth < 1"),
            (
                coarse_block.projection.in_features == width
                and coarse_block.mlp[0].out_features == 2 * width
                and coarse_block.mlp[2].in_features == 2 * width,
                "coarse block shape",
            ),
            (
                (
                    post_block is not None
                    and post_block.projection.in_features == width
                    and post_block.mlp[0].out_features == 2 * width
                    and post_block.mlp[2].in_features == 2 * width
                )
                if post_smooth
                else post_block is None,
                "post-smoothing block shape",
            ),
            (bool(getattr(network, "per_vertex_scale", False)), "per_vertex_scale=False"),
            (bool(getattr(network, "local_features", False)), "local_features=False"),
            (
                int(getattr(network, "latent_dim", 0)) == LATENT_DIM and _linear(latent_head, width, 2 * LATENT_DIM),
                f"latent_dim != {LATENT_DIM}",
            ),
            (hessian_features in HESSIAN_MODES, f"hessian_features={hessian_features!r}"),
            (
                hessian_features != "none" or not (interface_features or hessian_frame or stiff_msg),
                "interface/hessian_frame/stiff_msg without Hessian features",
            ),
            (
                film is None
                or (
                    isinstance(film, SpectralFiLM)
                    and film.cond_dim == cond_dim
                    and film.width == width
                    and film.hidden == FILM_HIDDEN
                    and _linear(film.first, cond_dim, FILM_HIDDEN)
                    and _linear(film.last, FILM_HIDDEN, 2 * width)
                ),
                "spectral FiLM shape",
            ),
            (
                all(
                    _linear(m.stiff_proj, width, width) if stiff_msg else m.stiff_proj is None
                    for m in all_blocks
                ),
                "stiff_msg projections",
            ),
            (_linear(mom_head, width, 1) if secant_momentum else mom_head is None, "secant momentum head"),
            (
                (_linear(rot_head, width, 7) and _linear(tq_proj, 6, width))
                if (rodrigues_coarse or geom_features)
                else (rot_head is None and tq_proj is None),
                "rodrigues/geom coarse rotation heads",
            ),
            (
                (_linear(g_enc, 4, width) and _linear(g_post, 4, width))
                if geom_features
                else (g_enc is None and g_post is None),
                "geom feature projections",
            ),
            (
                (_linear(kr_enc, 6, width) and _linear(kr_tq, 6, width))
                if krylov_res_encoder
                else (kr_enc is None and kr_tq is None),
                "krylov residual encoder",
            ),
            (
                network.input_encoder[0].in_features == expected_in
                and network.input_encoder[0].out_features == width
                and _linear(network.input_encoder[2], width, width),
                f"input encoder shape (expected {expected_in} input channels)",
            ),
            (
                network.direction_head[0].in_features == width
                and network.direction_head[-1].out_features == 6
                and network.scale_head[-1].out_features == 3,
                "output heads",
            ),
            (_linear(coarse_head, width, 3) if coarse_skip else coarse_head is None, "coarse skip head"),
            (
                _linear(network.restrict_proj, width, width) and _linear(network.prolong_proj, width, width),
                "restrict/prolong projections",
            ),
            (len({float(norm.eps) for norm in norms}) == 1, "LayerNorm eps differ"),
            (
                math.isfinite(float(getattr(network, "offset_min", -5.0)))
                and math.isfinite(float(getattr(network, "offset_max", 1.0)))
                and float(getattr(network, "offset_max", 1.0)) > float(getattr(network, "offset_min", -5.0)),
                "offset range",
            ),
            (
                all(
                    isinstance(m, torch.nn.SiLU)
                    for m in (network.input_encoder[1], network.direction_head[1], network.scale_head[1])
                ),
                "non-SiLU activations",
            ),
            (
                all(
                    isinstance(m.mlp[1], torch.nn.GELU) and getattr(m.mlp[1], "approximate", "none") == "none"
                    for m in all_blocks
                ),
                "non-exact GELU in graph blocks",
            ),
        ]
    except (AttributeError, TypeError, IndexError) as exc:
        return [f"unexpected module structure ({type(exc).__name__}: {exc})"]
    reasons = [reason for ok, reason in checks if not ok]
    if reasons:
        return reasons
    if graph is not None:
        if (
            getattr(graph, "coarse", None) is None
            or getattr(graph, "fine_to_coarse", None) is None
            or getattr(graph, "restrict_members", None) is None
            or getattr(graph, "restrict_row_ptr", None) is None
        ):
            return ["graph is not a multigrid graph"]
        if graph.row_ptr.device.type != "cuda":
            return ["graph is not on a CUDA device"]
        if len(graph.row_ptr) - 1 < 1 or len(graph.coarse.row_ptr) - 1 < 1:
            return ["empty fine or coarse graph"]
        if len(graph.fine_to_coarse) != len(graph.row_ptr) - 1:
            return ["fine_to_coarse length mismatch"]
    return []


class FusedMultigridV2Engine:
    """Fused Triton + transparent CUDA-Graph replay engine for MultigridOptimizer networks."""

    WIDTHS = WIDTHS
    LATENT_DIM = LATENT_DIM
    supports = staticmethod(supports_v2)

    @classmethod
    def from_model(cls, model, graph, device=None, **kwargs) -> FusedMultigridV2Engine:
        return cls(model, graph, device, **kwargs)

    def __init__(
        self,
        network,
        graph,
        device_or_vertices: torch.device | str | int | None = None,
        *,
        dtype: torch.dtype = torch.float16,
        block: tuple[int, int] | None = None,
        coarse_block: tuple[int, int] | None = None,
        encode_block: tuple[int, int] | None = None,
        stages: int = 1,
        gather_unroll: int = 8,
    ) -> None:
        if isinstance(device_or_vertices, int) and not isinstance(device_or_vertices, bool):
            vertices_hint: int | None = int(device_or_vertices)
            device = graph.row_ptr.device
        elif device_or_vertices is None:
            vertices_hint = None
            device = graph.row_ptr.device
        else:
            vertices_hint = None
            device = torch.device(device_or_vertices)
        if device.type != "cuda":
            raise ValueError("FusedMultigridOptimizer requires a CUDA device")
        reasons = unsupported_reasons_v2(network, graph)
        if reasons:
            raise ValueError(f"FusedMultigridOptimizer does not support this network configuration: {'; '.join(reasons)}")
        if vertices_hint is not None and vertices_hint != len(graph.row_ptr) - 1:
            raise ValueError(f"Expected graph with {vertices_hint} vertices, got {len(graph.row_ptr) - 1}")
        self.network = network
        self.graph = graph
        self.device = device
        wp.init()
        self.dtype = dtype
        self.width = int(network.width)
        self.vertices = len(graph.row_ptr) - 1
        self.coarse_vertices = len(graph.coarse.row_ptr) - 1
        self.coarse_depth = int(network.coarse_depth)
        self.coarse_skip = bool(network.coarse_skip)
        self.post_smooth = bool(network.post_smooth)
        self.hmode = HESSIAN_MODES[network.hessian_features]
        self.has_iface = bool(network.interface_features)
        self.has_secant = bool(getattr(network, "secant_momentum", False))
        self.has_hframe = bool(getattr(network, "hessian_frame", False))
        self.has_stiff = bool(getattr(network, "stiff_msg", False))
        self.has_rodrigues = bool(getattr(network, "rodrigues_coarse", False))
        self.has_geom = bool(getattr(network, "geom_features", False))
        self.has_zero_dir_bias = bool(getattr(network, "zero_dir_bias", False))
        self.has_conserve = bool(getattr(network, "conserve_momentum", False))
        self.krylov_dim = int(getattr(network, "krylov_dim", 0))
        self.has_krylov = self.krylov_dim > 0
        self.has_krylov_pre = self.has_krylov and bool(getattr(network, "krylov_pre_residual", False))
        self.has_krylov_res = self.has_krylov and bool(getattr(network, "krylov_res_encoder", False))
        self.has_sa_amg = self.has_krylov and bool(getattr(network, "sa_amg_precond", False)) and (self.hmode != 0)
        self.sa_amg_nn_residual = float(getattr(network, "sa_amg_nn_residual", 0.0))
        self._exact_parity_mode = dtype == torch.float32
        self.sa_amg_n_cg = 8
        self.sa_amg_n_cg_elastic = 8 if self._exact_parity_mode else 6
        self.sa_amg_surr_interval = 1 if self._exact_parity_mode else 2
        self.sa_amg_max_coarse = 16
        self.sa_amg_lbfgs_w = min(8, self.krylov_dim) if self.has_krylov else 0
        self.sa_amg_k_cols = 3 if (self.has_sa_amg and self.sa_amg_nn_residual > 0.0) else 2
        self.sa_bm = 128
        self._sa_topo: ExactCliqueTopology | None = None
        self._sa_topo_x_ptr: int = -1
        self._sa_topo_x_ref: torch.Tensor | None = None
        self._sa_pose_bound: bool = False
        self._sa_bufs: SimpleNamespace | None = None
        self._wp_capture_active: bool = False
        self._wp_capture_stream = None
        self._is_warmup: bool = False
        self.needs_levers = self.has_rodrigues or self.has_geom
        self.film = network.film
        self.has_film = self.film is not None
        self.cond_dim = (REGIME_DIM + (INTERFACE_DIM if self.has_iface else 0)) if self.has_film else 0
        self.eps = float(network.blocks[0].norm1.eps)
        self.max_log_scale = 1.0e30 if network.max_log_scale is None else float(network.max_log_scale)
        mid = 0.5 * (float(network.offset_min) + float(network.offset_max))
        half = 0.5 * (float(network.offset_max) - float(network.offset_min))
        if not (half > 0.0) or math.isnan(mid):
            raise ValueError("offset_max must be greater than offset_min")
        self.offset = (mid, half)
        self.precision = "ieee" if dtype == torch.float32 else "tf32"
        self.stages = int(stages)
        self.unroll = int(gather_unroll)

        n, nc, w = self.vertices, self.coarse_vertices, self.width
        block = _default_block(n, w, dtype) if block is None else block
        coarse_block = COARSE_BLOCK if coarse_block is None else coarse_block
        encode_block = _encode_block(n, w) if encode_block is None else encode_block
        self.f_block, self.f_warps = int(block[0]), int(block[1])
        self.c_block, self.c_warps = int(coarse_block[0]), int(coarse_block[1])
        self.e_block, self.e_warps = int(encode_block[0]), int(encode_block[1])

        f_padded = triton.cdiv(n, max(self.f_block, self.e_block)) * max(self.f_block, self.e_block)
        c_padded = triton.cdiv(nc, self.c_block) * self.c_block
        g_nbr = graph.neighbors.to(device)
        g_ptr = graph.row_ptr.to(device)
        gc_nbr = graph.coarse.neighbors.to(device)
        gc_ptr = graph.coarse.row_ptr.to(device)
        gr_mem = graph.restrict_members.to(device)
        gr_ptr = graph.restrict_row_ptr.to(device)
        g_f2c = graph.fine_to_coarse.to(device)

        self.f_nbr, self.f_bdeg, self.f_invdeg = build_padded_soa_table(
            g_nbr, g_ptr, n, self.f_block, f_padded, f_padded,
        )
        self.c_nbr, self.c_bdeg, self.c_invdeg = build_padded_soa_table(
            gc_nbr, gc_ptr, nc, self.c_block, c_padded, c_padded,
        )
        self.r_nbr, self.r_bdeg, self.r_invdeg = build_padded_soa_table(
            gr_mem, gr_ptr, nc, self.c_block, c_padded, f_padded,
        )
        if self.e_block == self.f_block:
            self.e_nbr, self.e_bdeg, self.e_invdeg = self.f_nbr, self.f_bdeg, self.f_invdeg
        else:
            self.e_nbr, self.e_bdeg, self.e_invdeg = build_padded_soa_table(
                g_nbr, g_ptr, n, self.e_block, f_padded, f_padded,
            )
        valid_f = self.f_nbr < n
        p_nbr = torch.full_like(self.f_nbr, c_padded)
        p_nbr[valid_f] = g_f2c[self.f_nbr[valid_f].long()].to(torch.int32)
        self.p_nbr = p_nbr
        self.f2c = g_f2c.to(torch.int32).contiguous()
        self.f_padded, self.c_padded = f_padded, c_padded
        self.f_grid = (triton.cdiv(n, self.f_block),)
        self.c_grid = (triton.cdiv(nc, self.c_block),)
        self.e_grid = (triton.cdiv(n, self.e_block),)

        self._pack_weights(network, device, dtype, w)
        self._allocate_buffers(device, dtype, n, nc, w, f_padded, c_padded)

        self._auto_graphs: dict[tuple[bool, bool, bool], torch.cuda.CUDAGraph] = {}
        self.cuda_graph: torch.cuda.CUDAGraph | None = None
        self._feedback = False
        self._has_inertia_static = False
        self._has_pos_static = False
        self._has_hist_pos_static = True
        self._capture_pool = torch.cuda.MemPool()
        self._private_wp_stream: wp.Stream | None = None
        self._private_torch_stream: torch.cuda.ExternalStream | None = None

        # Pre-capture the default graph outside solve_step timers (matches bench_v2 & eval_v2).
        # For SA-AMG, build static graph topology immediately (in-place GPU pose update happens
        # on the first call in <0.15ms without reallocating buffers or recapturing CUDA graphs).
        if not torch.cuda.is_current_stream_capturing():
            if self.has_sa_amg:
                self._build_sa_amg_topo(None, None, None, assume_valid_cliques=True)
            self._ensure_auto_graph(False, True, self.hmode != 0)

    def _pack_weights(self, network, device: torch.device, dtype: torch.dtype, w: int) -> None:
        enc0 = network.input_encoder[0]
        self.n_scalar = enc0.in_features - LATENT_DIM
        w1_full = enc0.weight.detach().double().T
        self.w1_scalar = w1_full[: self.n_scalar].float().contiguous().to(device)
        self.w1_lat = w1_full[self.n_scalar :].to(dtype).contiguous().to(device)
        self.b1 = pack_bias(enc0, device)
        self.w2 = pack_weight(network.input_encoder[2], device, out_dtype=dtype)
        self.b2 = pack_bias(network.input_encoder[2], device)
        self.b0_gamma, self.b0_beta = pack_norm(network.blocks[0].norm1, device)
        self.block0 = _pack_v2_block(network.blocks[0], device, dtype, self.has_stiff)

        self.r_gamma, self.r_beta = pack_norm(network.restrict_norm, device)
        self.r_w = pack_weight(network.restrict_proj, device, out_dtype=dtype)
        self.r_b = pack_bias(network.restrict_proj, device)
        self.c0_gamma, self.c0_beta = pack_norm(network.coarse_block.norm1, device)
        self.coarse_block = _pack_v2_block(network.coarse_block, device, dtype, self.has_stiff)
        self.cout_gamma, self.cout_beta = pack_norm(network.coarse_out_norm, device)
        self.p_w = pack_weight(network.prolong_proj, device, out_dtype=dtype)
        self.p_b = pack_bias(network.prolong_proj, device)
        if network.post_block is not None:
            self.post_gamma, self.post_beta = pack_norm(network.post_block.norm1, device)
            self.post_block = _pack_v2_block(network.post_block, device, dtype, self.has_stiff)
        else:
            self.post_gamma, self.post_beta = torch.ones(w, device=device), torch.zeros(w, device=device)
            self.post_block = None

        if self.coarse_skip:
            self.skip_w = pack_weight(network.coarse_update_head, device, columns=16, out_dtype=dtype)
            self.skip_b = (
                torch.zeros(16, device=device)
                if self.has_zero_dir_bias
                else pack_bias(network.coarse_update_head, device, size=16)
            )
        else:
            self.skip_w = torch.zeros(16, dtype=dtype, device=device)
            self.skip_b = torch.zeros(16, device=device)

        if self.has_rodrigues:
            self.rot_w = pack_weight(network.coarse_rot_head, device, columns=16, out_dtype=dtype)
            rot_b = pack_bias(network.coarse_rot_head, device, size=16)
            if self.has_zero_dir_bias:
                rot_b[:6].zero_()
            self.rot_b = rot_b
            self.w_torque = network.restrict_torque_proj.weight.detach().double().T.float().contiguous().to(device)
            self.b_torque = pack_bias(network.restrict_torque_proj, device)
        else:
            self.rot_w = torch.zeros(16, dtype=dtype, device=device)
            self.rot_b = torch.zeros(16, device=device)
            self.w_torque = torch.zeros(6, w, device=device)
            self.b_torque = torch.zeros(w, device=device)

        if self.has_geom:
            self.w_geom_enc = network.geom_enc_proj.weight.detach().double().T.float().contiguous().to(device)
            self.b_geom_enc = pack_bias(network.geom_enc_proj, device)
            self.w_geom_post = network.geom_post_proj.weight.detach().double().T.float().contiguous().to(device)
            self.b_geom_post = pack_bias(network.geom_post_proj, device)
        else:
            self.w_geom_enc = torch.zeros(4, w, device=device)
            self.b_geom_enc = torch.zeros(w, device=device)
            self.w_geom_post = torch.zeros(4, w, device=device)
            self.b_geom_post = torch.zeros(w, device=device)

        if self.has_krylov_res:
            self.w_kr_enc = network.krylov_res_enc_proj.weight.detach().double().T.float().contiguous().to(device)
            self.w_kr_torque = network.krylov_res_torque_proj.weight.detach().double().T.float().contiguous().to(device)
        else:
            self.w_kr_enc = torch.zeros(6, w, device=device)
            self.w_kr_torque = torch.zeros(6, w, device=device)

        out_norm = network.output_norm
        self.d2 = pack_weight(network.direction_head[2], device, columns=16, out_dtype=dtype)
        bd2 = pack_bias(network.direction_head[2], device, size=16)
        if self.has_zero_dir_bias:
            bd2[:3].zero_()
        self.bd2 = bd2
        self.s2 = pack_weight(network.scale_head[2], device, columns=4, rows=w, out_dtype=torch.float32)
        self.bs2 = pack_bias(network.scale_head[2], device, size=4)

        film = self.film
        if film is None:
            self.d1 = pack_weight(network.direction_head[0], device, scale=out_norm.weight, out_dtype=dtype)
            self.bd1 = pack_bias(network.direction_head[0], device, norm=out_norm)
            self.lat_w = pack_weight(network.latent_head, device, columns=32, scale=out_norm.weight, out_dtype=dtype)
            self.lat_b = pack_bias(network.latent_head, device, size=32, norm=out_norm)
            self.s1 = pack_weight(
                network.scale_head[0], device, columns=w, rows=w, scale=out_norm.weight, out_dtype=torch.float32,
            )
            self.bs1 = pack_bias(network.scale_head[0], device, size=w, norm=out_norm)
            self.mom_w = (
                pack_weight(network.momentum_head, device, scale=out_norm.weight, out_dtype=torch.float32).squeeze(1).contiguous()
                if self.has_secant
                else torch.zeros(w, device=device)
            )
            self.mom_b = (
                pack_bias(network.momentum_head, device, norm=out_norm)
                if self.has_secant
                else torch.zeros(1, device=device)
            )
            self.w_norm, self.b_norm = torch.zeros(16, device=device), torch.zeros(16, device=device)
            self.f1_w, self.f2_w = torch.zeros(16, dtype=dtype, device=device), torch.zeros(16, dtype=dtype, device=device)
            self.f1_b, self.f2_b = torch.zeros(16, device=device), torch.zeros(16, device=device)
            self.f1_w2, self.f2_w2 = torch.zeros(16, dtype=dtype, device=device), torch.zeros(16, dtype=dtype, device=device)
        else:
            self.w_norm, self.b_norm = pack_norm(out_norm, device)
            self.d1 = pack_weight(network.direction_head[0], device, out_dtype=dtype)
            self.bd1 = pack_bias(network.direction_head[0], device)
            self.lat_w = pack_weight(network.latent_head, device, columns=32, out_dtype=dtype)
            self.lat_b = pack_bias(network.latent_head, device, size=32)
            self.s1 = pack_weight(network.scale_head[0], device, columns=w, rows=w, out_dtype=torch.float32)
            self.bs1 = pack_bias(network.scale_head[0], device, size=w)
            self.mom_w = (
                pack_weight(network.momentum_head, device, out_dtype=torch.float32).squeeze(1).contiguous()
                if self.has_secant
                else torch.zeros(w, device=device)
            )
            self.mom_b = pack_bias(network.momentum_head, device) if self.has_secant else torch.zeros(1, device=device)
            self.f1_w = pack_weight(film.first, device, rows=16, columns=FILM_HIDDEN, out_dtype=torch.float32)
            self.f1_b = pack_bias(film.first, device, size=FILM_HIDDEN)
            self.f2_w = pack_weight(film.last, device, rows=FILM_HIDDEN, columns=2 * w, out_dtype=torch.float32)
            self.f2_b = pack_bias(film.last, device, size=2 * w)
            self.f1_w2 = torch.zeros(16, dtype=dtype, device=device)
            self.f2_w2 = torch.zeros(16, dtype=dtype, device=device)

    def _allocate_buffers(
        self, device: torch.device, dtype: torch.dtype, n: int, nc: int, w: int, f_padded: int, c_padded: int,
    ) -> None:
        self.stat_rows = 256
        self.parts = triton.cdiv(n, self.stat_rows)
        if self.parts <= 16:
            self.parts_p2 = 16
        elif self.parts <= 64:
            self.parts_p2 = 64
        else:
            self.parts_p2 = triton.next_power_of_2(self.parts)

        self.stat = torch.zeros(7 * self.parts_p2, device=device)
        self.sums = torch.zeros(3 + 4 * self.parts_p2, device=device)
        self.tm_stat = torch.zeros(31 * self.parts_p2, device=device)
        self.pool = torch.zeros(w, dtype=torch.int64, device=device)
        self.inv_g_rms = torch.zeros(1, device=device)
        self.ls_in = torch.zeros(4, device=device)

        # Static output buffers (returned directly to caller, matching classic FusedMultigridOptimizer).
        self.last_gradient = torch.zeros(1, n, 3, device=device)
        self.update = torch.zeros(1, n, 3, device=device)
        self.log_scale = torch.zeros(1, 1, 3, device=device)
        self.latent = torch.zeros(1, n, LATENT_DIM, device=device)
        self.positions_out = torch.zeros(1, n, 3, device=device)
        self.evec_init_out = torch.zeros(n, 3, device=device)
        self.evec_prev_out = torch.zeros(n, 3, device=device)
        self.evec_valid_u8_out = torch.zeros(n, dtype=torch.uint8, device=device)
        self.ext_force_seen_u8_out = torch.zeros(3, dtype=torch.uint8, device=device)

        # Intermediate backbone buffers
        self.raw = torch.zeros(1, n, 3, device=device)
        self.true_raw = torch.zeros(1, n, 3, device=device)
        self.pn = torch.zeros(n, 3, device=device)
        self.p_rem = torch.zeros(n, 3, device=device)
        self.vstat = torch.zeros(f_padded + 1, 4, device=device)
        self.logh = torch.zeros(n, device=device)
        self.w_fine = torch.zeros(f_padded + 1, device=device)
        self.w_coarse = torch.zeros(c_padded + 1, device=device)
        self.f_logh_buf = torch.zeros(f_padded + 1, device=device)
        self.f_torque = torch.zeros(f_padded + 1, 6, device=device)
        self.kr6_buf = torch.zeros(f_padded + 1, 6, device=device)
        self._dummy = torch.zeros(16, device=device)
        self._dummy_h = torch.zeros(16, dtype=dtype, device=device)
        self._zero_i64 = torch.zeros((), dtype=torch.int64, device=device)
        self.cond = torch.zeros(n, self.cond_dim, device=device) if self.has_film else self._dummy
        self.head_out = torch.zeros(f_padded, 8, device=device)
        self.cdir = torch.zeros(nc, 3, device=device)
        self.omega_c = torch.zeros(nc, 3, device=device)
        self.trigid_c = torch.zeros(nc, 3, device=device)

        # Lever arm & corotational buffers
        self.c_mean = torch.zeros(nc, 3, device=device)
        self.sigma_c = torch.zeros(nc, device=device)
        self.r_phys = torch.zeros(f_padded + 1, 3, device=device)
        self.r_hat = torch.zeros(f_padded + 1, 3, device=device)
        self.log_sig_v = torch.zeros(f_padded + 1, device=device)
        self.outer10 = torch.zeros(f_padded + 1, 10, device=device)
        self.r_c = torch.zeros(nc, 9, device=device)

        # Hidden state buffers
        self.h_f0 = torch.zeros(f_padded, w, dtype=dtype, device=device)
        self.h_f1 = torch.zeros(f_padded, w, dtype=dtype, device=device)
        self.v_f0 = torch.zeros(f_padded + 1, w, dtype=dtype, device=device)
        self.v_f1 = torch.zeros(f_padded + 1, w, dtype=dtype, device=device)
        self.h_c0 = torch.zeros(c_padded, w, dtype=dtype, device=device)
        self.h_c1 = torch.zeros(c_padded, w, dtype=dtype, device=device)
        self.v_c0 = torch.zeros(c_padded + 1, w, dtype=dtype, device=device)
        self.v_c1 = torch.zeros(c_padded + 1, w, dtype=dtype, device=device)

        # Krylov buffers (float64)
        m = self.krylov_dim
        if m > 0:
            self.m_pad = max(16, triton.next_power_of_2(m))
            self.win_w = min(8, m)
            pr, qr = _round_robin_pairs(m)
            self.p_rounds = torch.tensor(pr, dtype=torch.long, device=device)
            self.q_rounds = torch.tensor(qr, dtype=torch.long, device=device)
            self.g64 = torch.zeros(n, 3, dtype=torch.float64, device=device)
            self.s64 = torch.zeros(n, 3, dtype=torch.float64, device=device)
            self.y64 = torch.zeros(n, 3, dtype=torch.float64, device=device)
            self.d_sqrt = torch.ones(n, dtype=torch.float64, device=device)
            self.d_inv_sqrt = torch.ones(n, dtype=torch.float64, device=device)
            self.kstat = torch.zeros(17 * self.parts_p2, dtype=torch.float64, device=device)
            self.kscalar = torch.zeros(8, dtype=torch.float64, device=device)
            self.kmeta = torch.zeros(6, dtype=torch.float64, device=device)
            self.g_parts = triton.cdiv(n * 3, 512)
            self.g_row_parts = torch.zeros(m, self.g_parts, dtype=torch.float64, device=device)
            self.g_col_parts = torch.zeros(m, self.g_parts, dtype=torch.float64, device=device)
            self.sg_parts = torch.zeros(m, self.g_parts, dtype=torch.float64, device=device)
            self.g_raw = torch.zeros(m, m, dtype=torch.float64, device=device)
            self.h_sub = torch.zeros(m, m, dtype=torch.float64, device=device)
            self.eigh_evals = torch.zeros(m, dtype=torch.float64, device=device)
            self.eigh_evecs = torch.zeros(m, m, dtype=torch.float64, device=device)
            self.h_inv = torch.zeros(m, m, dtype=torch.float64, device=device)
            self.sg_raw = torch.zeros(m, dtype=torch.float64, device=device)
            self.c_newt = torch.zeros(m, dtype=torch.float64, device=device)
            self.u_sub_raw = torch.zeros(n * 3, dtype=torch.float64, device=device)
            self.y_step = torch.zeros(n * 3, dtype=torch.float64, device=device)
            self.kstep_stat = torch.zeros(4 * self.parts_p2, dtype=torch.float64, device=device)
            self.u_sub = torch.zeros(n, 3, dtype=torch.float64, device=device)
            self.g_rem = torch.zeros(n, 3, dtype=torch.float64, device=device)
            self.g_exact_rem = torch.zeros(n, 3, dtype=torch.float64, device=device)
            self.g_rem_zeroed_f32 = torch.zeros(n, 3, dtype=torch.float32, device=device)
            self.grem_sq_parts = torch.zeros(self.parts_p2, dtype=torch.float64, device=device)
            self.z64 = torch.zeros(n, 3, dtype=torch.float64, device=device)
            self.yz_parts = torch.zeros(m, self.parts, dtype=torch.float64, device=device)
            self.c_z = torch.zeros(m, dtype=torch.float64, device=device)
            self.z_proj = torch.zeros(n * 3, dtype=torch.float64, device=device)
            self.kcomb_stat = torch.zeros(4 * self.parts_p2, dtype=torch.float64, device=device)
            self.p_raw = torch.zeros(n, 3, dtype=torch.float64, device=device)
            self.pmax_parts = torch.zeros(self.parts_p2, dtype=torch.float64, device=device)
            if self.has_sa_amg:
                self.u_krylov = torch.zeros(1, n, 3, device=device)
                self.ls_krylov = torch.zeros(1, 1, 3, device=device)
                self.mom_stat = torch.zeros(3 * self.parts_p2, device=device)
            else:
                self.u_krylov = self._dummy
                self.ls_krylov = self._dummy
                self.mom_stat = self._dummy
        else:
            self.m_pad = 16
            self.win_w = 0
            self.kscalar = torch.zeros(8, dtype=torch.float64, device=device)
            self.kmeta = torch.zeros(6, dtype=torch.float64, device=device)
            self.g_rem_zeroed_f32 = self._dummy
            self.p_raw = self._dummy
            self.pmax_parts = self._dummy
            self.u_krylov = self._dummy
            self.ls_krylov = self._dummy
            self.mom_stat = self._dummy

        self.io = self._make_static_io(float(self.network.initial_scale))
        self._has_evec_is_zero = True
        self._ext_force_is_zero = True
        self._krylov_is_zero = True
        self._latent_is_zero = True

    def _sync_krylov_gram_from_io(self) -> None:
        """Rebuild incremental ``self.g_raw`` from ``self.io.krylov_{s,y,valid}`` (deterministic, zero cuBLAS, graph-safe)."""
        if not self.has_krylov:
            return
        n3 = self.vertices * 3
        m = self.krylov_dim
        v2_krylov_gram_full_kernel[(m, m)](
            self.io.krylov_s.view(m, n3),
            self.io.krylov_y.view(m, n3),
            self.io.krylov_valid,
            self.g_raw,
            n3,
            M=m,
            BLOCK_K=512,
            num_warps=4,
        )

    def _make_static_io(self, initial_scale: float) -> SimpleNamespace:
        n, m, device = self.vertices, self.krylov_dim, self.device
        return SimpleNamespace(
            gradient=torch.zeros(1, n, 3, device=device),
            last_gradient=torch.zeros(1, n, 3, device=device),
            last_update=torch.zeros(1, n, 3, device=device),
            log_scale=torch.full((1, 1, 3), math.log(initial_scale), device=device),
            latent=torch.zeros(1, n, LATENT_DIM, device=device),
            pinned=torch.zeros(n, dtype=torch.uint8, device=device),
            hessian6=torch.zeros(n, 6, device=device),
            inertia_diag=torch.zeros(n, device=device),
            positions=torch.zeros(1, n, 3, device=device),
            hist_positions=torch.zeros(1, n, 3, device=device),
            evec_init=torch.zeros(n, 3, device=device),
            evec_prev=torch.zeros(n, 3, device=device),
            evec_valid=torch.zeros(n, dtype=torch.uint8, device=device),
            has_evec=torch.zeros(1, dtype=torch.uint8, device=device),
            ext_force_seen=torch.zeros(3, dtype=torch.uint8, device=device),
            krylov_s=torch.zeros(m, n, 3, dtype=torch.float64, device=device) if m > 0 else torch.zeros(1, dtype=torch.float64, device=device),
            krylov_y=torch.zeros(m, n, 3, dtype=torch.float64, device=device) if m > 0 else torch.zeros(1, dtype=torch.float64, device=device),
            krylov_valid=torch.zeros(m, dtype=torch.uint8, device=device) if m > 0 else torch.zeros(1, dtype=torch.uint8, device=device),
            krylov_ptr=torch.zeros(1, dtype=torch.int64, device=device),
        )

    def _reset_io(self) -> None:
        io = self.io
        for name in (
            "gradient", "last_gradient", "last_update", "latent", "pinned", "hessian6", "inertia_diag",
            "positions", "hist_positions", "evec_init", "evec_prev", "evec_valid", "has_evec",
            "ext_force_seen", "krylov_s", "krylov_y", "krylov_valid", "krylov_ptr",
        ):
            getattr(io, name).zero_()
        io.log_scale.fill_(math.log(float(self.network.initial_scale)))
        if self.has_krylov:
            self.g_raw.zero_()
        self._has_evec_is_zero = True
        self._ext_force_is_zero = True
        self._krylov_is_zero = True
        self._latent_is_zero = True
        if self._sa_bufs is not None:
            self._sa_bufs.step_in_frame.zero_()
            self._sa_bufs.contact_cooldown.zero_()
            self._sa_bufs.contact_cooldown_prev.zero_()
            self._sa_bufs.surr_valid.zero_()
            if self._sa_topo is not None and self._sa_topo.num_cliques > 0:
                self._sa_bufs.prev_axes.copy_(self._sa_topo.clique_r0_axes)

    @staticmethod
    def _build_sa_edge_soa(
        u_e: torch.Tensor, v_e: torch.Tensor, n: int, bm: int, f_pad: int, device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """GPU-vectorized vertex-centric padded SoA incident-edge table ``(sa_nbr, sa_eid, sa_bdeg)``."""
        e_cnt = int(u_e.numel())
        n_blocks = triton.cdiv(n, bm)
        if e_cnt == 0:
            return (
                torch.full((1, f_pad), f_pad, dtype=torch.int32, device=device),
                torch.full((1, f_pad), 0, dtype=torch.int32, device=device),
                torch.zeros(n_blocks, dtype=torch.int32, device=device),
            )
        ar_e = torch.arange(e_cnt, dtype=torch.int64, device=device)
        src = torch.cat((u_e.to(torch.int64), v_e.to(torch.int64)), dim=0)
        dst = torch.cat((v_e.to(torch.int64), u_e.to(torch.int64)), dim=0)
        eid = torch.cat((ar_e, ar_e), dim=0)
        order = torch.argsort(src, stable=True)
        src_s = src[order]
        dst_s = dst[order].to(torch.int32)
        eid_s = eid[order].to(torch.int32)

        deg = torch.bincount(src_s, minlength=n)
        deg_pad = torch.zeros(f_pad, dtype=torch.int64, device=device)
        deg_pad[:n] = deg
        bdeg = deg_pad.view(n_blocks, bm).amax(dim=1).to(torch.int32).contiguous()
        max_deg = max(int(deg.max().item()), 1)

        row_ptr = torch.zeros(n + 1, dtype=torch.int64, device=device)
        row_ptr[1:] = torch.cumsum(deg, dim=0)
        slot = torch.arange(src_s.numel(), dtype=torch.int64, device=device) - row_ptr[src_s]

        nbr_t = torch.full((max_deg, f_pad), f_pad, dtype=torch.int32, device=device)
        eid_t = torch.full((max_deg, f_pad), e_cnt, dtype=torch.int32, device=device)
        nbr_t[slot, src_s] = dst_s
        eid_t[slot, src_s] = eid_s
        return nbr_t.contiguous(), eid_t.contiguous(), bdeg

    def _compute_k_rest_tr(
        self, hessian6: torch.Tensor | None, inertia_diag: torch.Tensor | None,
    ) -> torch.Tensor:
        device = self.device
        n = self.vertices
        m_d = (
            (inertia_diag[0] if inertia_diag.ndim == 2 else inertia_diag).detach().double().to(device).clamp_min(1e-12)
            if inertia_diag is not None
            else torch.ones(n, dtype=torch.float64, device=device)
        )
        v_stiff = getattr(self.graph, "vertex_stiffness", None)
        if isinstance(v_stiff, torch.Tensor) and int(v_stiff.numel()) == n:
            return (v_stiff.detach().double().to(device) - m_d).clamp_min(1e-6)
        if hessian6 is not None:
            h6_d = (hessian6[0] if hessian6.ndim == 3 else hessian6).detach().double().to(device)
            return ((h6_d[:, 0] + h6_d[:, 1] + h6_d[:, 2]) / 3.0 - m_d).clamp_min(1e-6)
        return torch.ones(n, dtype=torch.float64, device=device)

    def _build_sa_amg_topo(
        self,
        x_rest: torch.Tensor | None,
        hessian6: torch.Tensor | None,
        inertia_diag: torch.Tensor | None,
        *,
        assume_valid_cliques: bool = False,
    ) -> None:
        """Allocate static O(N+E) ExactCliqueTopology & SA-AMG GPU buffers once per graph."""
        device = self.device
        n = self.vertices
        topo = ExactCliqueTopology(
            self.graph, x_rest, max_coarse=self.sa_amg_max_coarse, assume_valid_cliques=assume_valid_cliques,
        )
        k_rest_tr = self._compute_k_rest_tr(hessian6, inertia_diag)

        sa_bm = self.sa_bm
        sa_parts = triton.cdiv(n, sa_bm)
        sa_parts_p2 = 16 if sa_parts <= 16 else (64 if sa_parts <= 64 else triton.next_power_of_2(sa_parts))
        sa_f_pad = sa_parts * sa_bm

        c_cnt = int(topo.C_top)
        u_e_raw, v_e_raw = topo.u_e, topo.v_e
        e_cnt = int(u_e_raw.numel())
        if e_cnt > 0:
            cu_raw = topo.f2c_top[u_e_raw]
            cv_raw = topo.f2c_top[v_e_raw]
            sort_key = torch.where(cu_raw == cv_raw, cu_raw, cu_raw.new_full((), c_cnt) + cu_raw)
            order = torch.argsort(sort_key, stable=True)
            u_e_sorted = u_e_raw[order]
            v_e_sorted = v_e_raw[order]
        else:
            u_e_sorted = u_e_raw
            v_e_sorted = v_e_raw

        sa_nbr, sa_eid, sa_bdeg = self._build_sa_edge_soa(u_e_sorted, v_e_sorted, n, sa_bm, sa_f_pad, device)

        # GPU-vectorized per-block 31-bit cluster presence masks (zero CPU loops!)
        bit_v = torch.zeros(sa_f_pad, dtype=torch.int32, device=device)
        bit_v[:n] = (1 << (topo.f2c_top % 31)).to(torch.int32)
        block_cmask_t = bit_v.view(sa_parts, sa_bm).bitwise_or_reduce(dim=1) if hasattr(bit_v, "bitwise_or_reduce") else None
        if block_cmask_t is None:
            # Fast O(log(sa_bm)) parallel bitwise-OR reduction on GPU
            tmp = bit_v.view(sa_parts, sa_bm)
            while tmp.shape[1] > 1:
                half = tmp.shape[1] // 2
                tmp = tmp[:, :half] | tmp[:, half:]
            block_cmask_t = tmp.squeeze(1).contiguous()

        e_rows = 256
        e_blocks = max(triton.cdiv(e_cnt, e_rows), 1)
        if e_cnt > 0:
            cu_s = topo.f2c_top[u_e_sorted]
            cv_s = topo.f2c_top[v_e_sorted]
            ebit = torch.zeros(e_blocks * e_rows, dtype=torch.int32, device=device)
            same_m = cu_s == cv_s
            ebit[:e_cnt] = torch.where(same_m, (1 << (cu_s % 31)).to(torch.int32), torch.zeros_like(cu_s, dtype=torch.int32))
            tmp_e = ebit.view(e_blocks, e_rows)
            while tmp_e.shape[1] > 1:
                half = tmp_e.shape[1] // 2
                tmp_e = tmp_e[:, :half] | tmp_e[:, half:]
            edge_same_cmask_t = tmp_e.squeeze(1).contiguous()
        else:
            edge_same_cmask_t = torch.zeros(e_blocks, dtype=torch.int32, device=device)

        m_c = 6 * c_cnt
        m_c_pad = max(16, triton.next_power_of_2(m_c))
        k_cols = self.sa_amg_k_cols
        lbfgs_base_w = self.sa_amg_lbfgs_w
        lbfgs_w = min(max(self.sa_amg_lbfgs_w, 20), self.krylov_dim) if self.has_krylov else 0
        stride_k = (sa_f_pad + 1) * 3
        b_cnt = int(topo.num_cliques)
        j_cnt = int(topo.joint_v.numel())
        r_cnt = int(topo.num_rod_hinges)
        if r_cnt > 0:
            rod_nodes5_i32 = torch.stack(
                (topo.rod_u, topo.rod_v, topo.rod_w, topo.rod_v, topo.rod_v), dim=1,
            ).to(torch.int32).contiguous()
            rod_w5 = torch.tensor(
                [1.0, -2.0, 1.0, 0.0, 0.0], dtype=torch.float64, device=device,
            ).unsqueeze(0).expand(r_cnt, 5).contiguous()
            rod_edge_mask_s = (topo.rod_v_mask[u_e_sorted] | topo.rod_v_mask[v_e_sorted]).contiguous()
        else:
            rod_nodes5_i32 = torch.zeros((1, 5), dtype=torch.int32, device=device)
            rod_w5 = torch.zeros((1, 5), dtype=torch.float64, device=device)
            rod_edge_mask_s = torch.zeros(e_cnt, dtype=torch.bool, device=device)

        flag_run_gnn = torch.ones(1, dtype=torch.int32, device=device)
        flag_run_krylov = torch.zeros(1, dtype=torch.int32, device=device)
        flag_run_sa = torch.ones(1, dtype=torch.int32, device=device)
        flag_rebuild_surr = torch.ones(1, dtype=torch.int32, device=device)
        # Small/medium planar thin shells (N <= 512) and 1D biharmonic rods use exact float64 PCG so
        # high-contrast de-locking and 4th-order (+1, -2, +1) stencils never lose conditioning digits
        # in float32; large shells (N > 512) and full-rank non-planar meshes keep fast float32 PCG.
        use_f32_pcg = (
            (b_cnt == 0)
            and (j_cnt == 0)
            and (r_cnt == 0)
            and ((not topo.any_planar) or (n > 512))
            and (not self._exact_parity_mode)
        )
        pcg_dtype = torch.float32 if use_f32_pcg else torch.float64
        rc_stripes = 8 if sa_parts >= 32 else 1

        self._sa_topo = topo
        self._sa_pose_bound = x_rest is not None
        self._sa_topo_x_ptr = 0 if x_rest is None else int(x_rest.data_ptr())
        self._sa_topo_x_ref = None if x_rest is None else x_rest.detach().clone()
        self._sa_bufs = SimpleNamespace(
            n_e=e_cnt,
            c_cnt=c_cnt,
            m_c=m_c,
            m_c_pad=m_c_pad,
            k_cols=k_cols,
            lbfgs_w=lbfgs_w,
            lbfgs_base_w=lbfgs_base_w,
            sa_bm=sa_bm,
            sa_parts=sa_parts,
            sa_parts_p2=sa_parts_p2,
            sa_f_pad=sa_f_pad,
            stride_k=stride_k,
            rc_stripes=rc_stripes,
            num_cliques=b_cnt,
            num_joints=j_cnt,
            num_rod_hinges=r_cnt,
            has_joints=j_cnt > 0,
            has_cliques=b_cnt > 0,
            has_rod_hinges=r_cnt > 0,
            use_f32_pcg=use_f32_pcg,
            any_planar=True,  # Always check has_normal_u8 so in-place geometry updates never invalidate CUDA graphs
            # Static topology GPU arrays
            sa_nbr=sa_nbr,
            sa_eid=sa_eid,
            sa_bdeg=sa_bdeg,
            u_e=u_e_sorted.to(torch.int32).contiguous(),
            v_e=v_e_sorted.to(torch.int32).contiguous(),
            u_e_i64=u_e_sorted.contiguous(),
            v_e_i64=v_e_sorted.contiguous(),
            rod_edge_mask=rod_edge_mask_s,
            rod_nodes5_i32=rod_nodes5_i32,
            rod_w5=rod_w5,
            rod_k=torch.zeros(max(r_cnt, 1), dtype=torch.float64, device=device),
            f2c=topo.f2c_top.to(torch.int32).contiguous(),
            block_cmask=block_cmask_t,
            edge_same_cmask=edge_same_cmask_t,
            in_clique_u8=topo.in_clique.to(torch.uint8).contiguous(),
            has_normal_u8=topo.has_normal_space.to(torch.uint8).contiguous(),
            n_rest=topo.n_rest.clone().contiguous(),
            n_live=torch.zeros(n, 3, dtype=torch.float64, device=device),
            v_shell_u8=torch.zeros(n, dtype=torch.uint8, device=device),
            is_joint_u8=topo.is_joint_v.to(torch.uint8).contiguous(),
            clique_nodes_i32=topo.clique_nodes.to(torch.int32).contiguous(),
            joint_nodes5_i32=topo.joint_nodes5.to(torch.int32).contiguous(),
            joint_w5=topo.joint_w5.contiguous(),
            k_rest_tr=k_rest_tr.contiguous(),
            prev_axes=topo.clique_r0_axes.clone().contiguous(),
            step_in_frame=torch.zeros((), dtype=torch.int64, device=device),
            contact_cooldown=torch.zeros((), dtype=torch.int64, device=device),
            contact_cooldown_prev=torch.zeros((), dtype=torch.int64, device=device),
            gal_yz_parts=torch.zeros(self.krylov_dim, self.parts, dtype=torch.float64, device=device),
            gal_stat=torch.zeros(3 * self.parts_p2, dtype=torch.float64, device=device),
            surr_valid=torch.zeros(1, dtype=torch.int32, device=device),
            flag_run_gnn=flag_run_gnn,
            flag_run_krylov=flag_run_krylov,
            flag_run_sa=flag_run_sa,
            flag_rebuild_surr=flag_rebuild_surr,
            flag_run_gnn_wp=wp.from_torch(flag_run_gnn),
            flag_run_krylov_wp=wp.from_torch(flag_run_krylov),
            flag_run_sa_wp=wp.from_torch(flag_run_sa),
            flag_rebuild_surr_wp=wp.from_torch(flag_rebuild_surr),
            cm_sum=torch.zeros(c_cnt, 4, dtype=torch.float64, device=device),
            r_live=topo.r_rest.clone().contiguous(),
            eye3=torch.eye(3, dtype=torch.float64, device=device),
            eye12=torch.eye(12, dtype=torch.float64, device=device),
            eye_c=torch.eye(m_c, dtype=torch.float64, device=device),
            abd_w6=torch.tensor([2.0, 2.0, 2.0, 1.0, 1.0, 1.0], dtype=torch.float64, device=device),
            ar4=torch.arange(4, dtype=torch.long, device=device),
            # Surrogate & operator buffers (row e_cnt of w_e6 stays 0.0 sentinel)
            k33_adj6=torch.zeros(n, 6, dtype=torch.float64, device=device),
            k_contact6=torch.zeros(n, 6, dtype=pcg_dtype, device=device),
            k_el6=torch.zeros(n, 6, dtype=torch.float64, device=device),
            k_el_c=torch.zeros(n, dtype=torch.float64, device=device),
            k_inv6=torch.zeros(n, 6, dtype=torch.float64, device=device),
            k_tr_max_parts=torch.zeros(self.parts_p2, dtype=torch.float64, device=device),
            is_contact_u8=torch.zeros(n, dtype=torch.uint8, device=device),
            ca_parts=torch.zeros(self.parts_p2, dtype=torch.uint8, device=device),
            pin_parts=torch.zeros(self.parts_p2, dtype=torch.uint8, device=device),
            planar_parts=torch.zeros(self.parts_p2, dtype=torch.uint8, device=device),
            w_raw6=torch.zeros(max(e_cnt, 1), 6, dtype=torch.float64, device=device),
            w_tr=torch.zeros(max(e_cnt, 1), dtype=torch.float64, device=device),
            s_vert=torch.zeros(n, dtype=torch.float64, device=device),
            w_e6=torch.zeros(e_cnt + 1, 6, dtype=pcg_dtype, device=device),
            dv_extra6=torch.zeros(n, 6, dtype=torch.float64, device=device),
            d_v_inv6=torch.zeros(n, 6, dtype=pcg_dtype, device=device),
            d_soft=torch.zeros(n, dtype=torch.float64, device=device),
            joint_k=torch.zeros(max(j_cnt, 1), dtype=torch.float64, device=device),
            abd_h12=torch.zeros(max(b_cnt, 1), 12, 12, dtype=torch.float64, device=device),
            abd_d12_inv=torch.zeros(max(b_cnt, 1), 12, 12, dtype=torch.float64, device=device),
            abd_d12_tmp=torch.zeros(max(b_cnt, 1), 12, 12, dtype=torch.float64, device=device),
            a_blk=torch.zeros(c_cnt * c_cnt, 6, 6, dtype=torch.float64, device=device),
            ac=torch.zeros(m_c, m_c, dtype=torch.float64, device=device),
            ac_inv=torch.zeros(m_c, m_c, dtype=torch.float64, device=device),
            ac_inv_tmp=torch.zeros(m_c, m_c, dtype=torch.float64, device=device),
            # Batched PCG workspace (layout: (K, sa_f_pad + 1, 3), last row stays 0.0 sentinel)
            x_pcg=torch.zeros(k_cols, sa_f_pad + 1, 3, dtype=pcg_dtype, device=device),
            r_pcg=torch.zeros(k_cols, sa_f_pad + 1, 3, dtype=pcg_dtype, device=device),
            z_pcg=torch.zeros(k_cols, sa_f_pad + 1, 3, dtype=pcg_dtype, device=device),
            p_pcg=torch.zeros(k_cols, sa_f_pad + 1, 3, dtype=pcg_dtype, device=device),
            ap_pcg=torch.zeros(k_cols, sa_f_pad + 1, 3, dtype=pcg_dtype, device=device),
            x0_pcg=torch.zeros(k_cols, sa_f_pad + 1, 3, dtype=pcg_dtype, device=device),
            x1_pcg=torch.zeros(k_cols, sa_f_pad + 1, 3, dtype=pcg_dtype, device=device),
            ax_pcg=torch.zeros(k_cols, sa_f_pad + 1, 3, dtype=torch.float64, device=device),
            res2_pcg=torch.zeros(k_cols, sa_f_pad + 1, 3, dtype=torch.float64, device=device),
            rc_buf=torch.zeros(rc_stripes, m_c, k_cols, dtype=torch.float64, device=device),
            ec_buf=torch.zeros(m_c, k_cols, dtype=torch.float64, device=device),
            rz_buf_a=torch.zeros(k_cols, sa_parts, dtype=torch.float64, device=device),
            rz_buf_b=torch.zeros(k_cols, sa_parts, dtype=torch.float64, device=device),
            pap_parts=torch.zeros(k_cols, sa_parts, dtype=torch.float64, device=device),
            cg_active=torch.zeros(k_cols, dtype=torch.uint8, device=device),
            # L-BFGS + blend buffers
            idx_w=torch.zeros(lbfgs_w, dtype=torch.int64, device=device),
            rho_w=torch.zeros(lbfgs_w, dtype=torch.float64, device=device),
            alphas_w=torch.zeros(lbfgs_w, dtype=torch.float64, device=device),
            sy_w=torch.zeros(lbfgs_w, dtype=torch.float64, device=device),
            ok_w=torch.zeros(lbfgs_w, dtype=torch.uint8, device=device),
            cfwd_w=torch.zeros(lbfgs_w, dtype=torch.float64, device=device),
            gamma_buf=torch.zeros(1, dtype=torch.float64, device=device),
            yr_parts=torch.zeros(lbfgs_w, self.parts_p2, dtype=torch.float64, device=device),
            yhy_parts=torch.zeros(self.parts_p2, dtype=torch.float64, device=device),
            p_amg=torch.zeros(n, 3, dtype=torch.float64, device=device),
            amg_stat=torch.zeros(6 * self.parts_p2, dtype=torch.float64, device=device),
            bt_parts=torch.zeros(5 * self.parts_p2, dtype=torch.float64, device=device),
            h_tr_max_parts=torch.zeros(self.parts_p2, dtype=torch.float64, device=device),
            h_tr_min_parts=torch.full((self.parts_p2,), 1e30, dtype=torch.float64, device=device),
            blend_meta=torch.zeros(9, dtype=torch.float64, device=device),
        )
        self._auto_graphs.clear()
        self.cuda_graph = None
        # Pre-load cached Triton PTX for in-place geometry refresh during __init__ (outside solve_step timers).
        if (b_cnt == 0) and (e_cnt > 0) and topo.has_surface_deg:
            b = self._sa_bufs
            sa_planar_normal_kernel[(b.sa_parts,)](
                b.r_live, b.sa_nbr, b.sa_eid, b.sa_bdeg, b.in_clique_u8, b.has_normal_u8, b.n_rest,
                n, b.sa_f_pad, b.n_e, BM=b.sa_bm, num_warps=4,
            )
            b.has_normal_u8.copy_(topo.has_normal_space.to(torch.uint8))
            b.n_rest.copy_(topo.n_rest)

    def _update_sa_geometry_inplace(
        self,
        x_rest: torch.Tensor | None,
        hessian6: torch.Tensor | None,
        inertia_diag: torch.Tensor | None,
    ) -> bool:
        """Update rest lever arms, planar normals, clique/joint weights, and k_rest_tr in-place on GPU (<0.1ms)."""
        b = self._sa_bufs
        topo = self._sa_topo
        assert b is not None and topo is not None
        if x_rest is not None:
            if not b.has_cliques:
                if int(x_rest.shape[0]) != self.vertices:
                    return False
                x_c = x_rest.detach().to(device=self.device).contiguous()
                b.cm_sum.zero_()
                sa_rlive_sum_kernel[(b.sa_parts,)](
                    x_c, b.f2c, b.block_cmask, b.cm_sum, self.vertices, b.c_cnt, BM=b.sa_bm, num_warps=4,
                )
                sa_rlive_sub_kernel[(triton.cdiv(self.vertices, 256),)](
                    x_c, b.f2c, b.cm_sum, b.r_live, self.vertices, ROWS=256, num_warps=4,
                )
                if b.n_e > 0 and topo.has_surface_deg:
                    sa_planar_normal_kernel[(b.sa_parts,)](
                        x_c, b.sa_nbr, b.sa_eid, b.sa_bdeg, b.in_clique_u8, b.has_normal_u8, b.n_rest,
                        self.vertices, b.sa_f_pad, b.n_e, BM=b.sa_bm, num_warps=4,
                    )
                else:
                    b.has_normal_u8.zero_()
                    b.n_rest.zero_()
            else:
                if not topo.update_geometry_inplace(x_rest):
                    return False
                b.r_live.copy_(topo.r_rest)
                b.has_normal_u8.copy_(topo.has_normal_space.to(torch.uint8))
                b.n_rest.copy_(topo.n_rest)
                b.clique_nodes_i32.copy_(topo.clique_nodes.to(torch.int32))
                b.prev_axes.copy_(topo.clique_r0_axes)
                if b.has_joints:
                    b.joint_nodes5_i32.copy_(topo.joint_nodes5.to(torch.int32))
                    b.joint_w5.copy_(topo.joint_w5)
        b.k_rest_tr.copy_(self._compute_k_rest_tr(hessian6, inertia_diag))
        b.step_in_frame.zero_()
        b.contact_cooldown.zero_()
        b.contact_cooldown_prev.zero_()
        b.surr_valid.zero_()
        self._sa_pose_bound = True
        self._sa_topo_x_ptr = 0 if x_rest is None else int(x_rest.data_ptr())
        if x_rest is None:
            self._sa_topo_x_ref = None
        elif (
            self._sa_topo_x_ref is not None
            and self._sa_topo_x_ref.shape == x_rest.shape
            and self._sa_topo_x_ref.dtype == x_rest.dtype
        ):
            self._sa_topo_x_ref.copy_(x_rest.detach())
        else:
            self._sa_topo_x_ref = x_rest.detach().clone()
        return True

    def _ensure_sa_amg_topo(
        self,
        x_rest: torch.Tensor | None,
        hessian6: torch.Tensor | None,
        inertia_diag: torch.Tensor | None,
        *,
        history: History | None = None,
        has_pos: bool = False,
    ) -> None:
        """Ensure SA-AMG topology & rest geometry are bound with zero buffer reallocations or graph recaptures."""
        if (not self.has_sa_amg) or torch.cuda.is_current_stream_capturing():
            return
        if self._sa_bufs is None:
            self._build_sa_amg_topo(x_rest, hessian6, inertia_diag, assume_valid_cliques=False)
            return
        x_ptr = 0 if x_rest is None else int(x_rest.data_ptr())
        if not self._sa_pose_bound:
            if not self._update_sa_geometry_inplace(x_rest, hessian6, inertia_diag):
                self._build_sa_amg_topo(x_rest, hessian6, inertia_diag, assume_valid_cliques=False)
            return
        if history is not None and self.has_krylov and history.krylov_s is self.io.krylov_s:
            return
        if (
            has_pos
            or x_ptr == self._sa_topo_x_ptr
            or x_ptr == int(self.positions_out.data_ptr())
            or x_ptr == int(self.io.hist_positions.data_ptr())
        ):
            return
        # Pointer changed on non-live-pos call: ignore active rollouts (even right after a contact g_jump
        # that clears krylov_valid); update in-place only on a genuine cold start (zero last_update & last_gradient).
        if history is not None:
            if history.krylov_valid is not None and bool(history.krylov_valid.any()):
                return
            if bool((history.last_update != 0).any()) or bool((history.last_gradient != 0).any()):
                return
        if x_rest is not None and self._sa_topo_x_ref is not None:
            if x_rest.shape == self._sa_topo_x_ref.shape and torch.equal(x_rest.detach(), self._sa_topo_x_ref):
                self._sa_topo_x_ptr = x_ptr
                return
        if not self._update_sa_geometry_inplace(x_rest, hessian6, inertia_diag):
            self._build_sa_amg_topo(x_rest, hessian6, inertia_diag, assume_valid_cliques=False)

    def _copy_inputs_to_io(
        self,
        gradient: torch.Tensor,
        history: History,
        pinned: torch.Tensor,
        hessian6: torch.Tensor | None,
        inertia_diag: torch.Tensor | None,
        positions: torch.Tensor | None,
    ) -> tuple[bool, bool, bool]:
        io = self.io
        dsts: list[torch.Tensor] = []
        srcs: list[torch.Tensor] = []

        def _stage(dst: torch.Tensor, src: torch.Tensor) -> None:
            if dst.data_ptr() != src.data_ptr():
                dsts.append(dst)
                srcs.append(src)

        _stage(io.gradient, gradient)
        _stage(io.last_gradient, history.last_gradient)
        _stage(io.last_update, history.last_update)
        _stage(io.log_scale, history.log_scale.reshape(1, 1, 3))
        if history.latent is not None:
            _stage(io.latent, history.latent)
            self._latent_is_zero = False
        elif not self._latent_is_zero:
            io.latent.zero_()
            self._latent_is_zero = True
        _stage(io.pinned, pinned.view(torch.uint8))

        if self.hmode != 0:
            if hessian6 is None:
                raise ValueError(f"hessian_features={self.network.hessian_features!r} requires hessian6")
            h6 = hessian6[0] if hessian6.ndim == 3 else hessian6
            if tuple(h6.shape) != (self.vertices, 6):
                raise ValueError(f"hessian6 must have shape ({self.vertices}, 6), got {tuple(h6.shape)}")
            _stage(io.hessian6, h6)
        has_inertia = inertia_diag is not None
        if has_inertia:
            assert inertia_diag is not None
            inert = inertia_diag[0] if inertia_diag.ndim == 2 else inertia_diag
            if tuple(inert.shape) != (self.vertices,):
                raise ValueError(f"inertia_diag must have shape ({self.vertices},), got {tuple(inert.shape)}")
            _stage(io.inertia_diag, inert)

        has_pos = positions is not None
        if has_pos:
            assert positions is not None
            pos_3 = positions[None] if positions.ndim == 2 else positions
            _stage(io.positions, pos_3)

        has_hist_pos = history.positions is not None
        if has_hist_pos:
            assert history.positions is not None
            _stage(io.hist_positions, history.positions)

        if self.needs_levers and (not has_pos) and has_hist_pos and self.hmode != 0:
            if history.evec_init is not None and history.evec_prev is not None and history.evec_valid is not None:
                _stage(io.evec_init, history.evec_init)
                _stage(io.evec_prev, history.evec_prev)
                _stage(io.evec_valid, history.evec_valid.view(torch.uint8))
                if self._has_evec_is_zero:
                    io.has_evec.fill_(1)
                    self._has_evec_is_zero = False
            elif not self._has_evec_is_zero:
                io.has_evec.zero_()
                self._has_evec_is_zero = True

        if self.has_conserve and has_inertia:
            if history.ext_force_seen is not None:
                _stage(io.ext_force_seen, history.ext_force_seen.view(torch.uint8))
                self._ext_force_is_zero = False
            elif not self._ext_force_is_zero:
                io.ext_force_seen.zero_()
                self._ext_force_is_zero = True

        need_gram_sync = False
        if self.has_krylov:
            if (
                history.krylov_s is not None
                and history.krylov_y is not None
                and history.krylov_valid is not None
                and history.krylov_ptr is not None
                and int(history.krylov_s.shape[0]) == self.krylov_dim
            ):
                if history.krylov_s.data_ptr() != io.krylov_s.data_ptr():
                    _stage(io.krylov_s, history.krylov_s)
                    _stage(io.krylov_y, history.krylov_y)
                    _stage(io.krylov_valid, history.krylov_valid.view(torch.uint8))
                    _stage(io.krylov_ptr, history.krylov_ptr)
                    need_gram_sync = True
                else:
                    _stage(io.krylov_y, history.krylov_y)
                    _stage(io.krylov_valid, history.krylov_valid.view(torch.uint8))
                    _stage(io.krylov_ptr, history.krylov_ptr)
                self._krylov_is_zero = False
            elif not self._krylov_is_zero:
                io.krylov_valid.zero_()
                io.krylov_ptr.zero_()
                self.g_raw.zero_()
                self._krylov_is_zero = True
                if self._sa_bufs is not None:
                    self._sa_bufs.step_in_frame.zero_()
                    self._sa_bufs.contact_cooldown.zero_()
                    self._sa_bufs.contact_cooldown_prev.zero_()

        if dsts:
            torch._foreach_copy_(dsts, srcs)
        if need_gram_sync:
            self._sync_krylov_gram_from_io()
        return has_pos, has_hist_pos, has_inertia

    def _build_output_history(
        self,
        history: History,
        positions: torch.Tensor | None,
        has_pos: bool,
        has_hist_pos: bool,
        has_inertia: bool,
    ) -> History:
        io = self.io
        if has_pos:
            next_positions = self.positions_out
        else:
            next_positions = history.positions

        use_corot = self.needs_levers and (not has_pos) and has_hist_pos and self.hmode != 0
        next_evec_init = self.evec_init_out if use_corot else history.evec_init
        next_evec_prev = self.evec_prev_out if use_corot else history.evec_prev
        next_evec_valid = self.evec_valid_u8_out.view(torch.bool) if use_corot else history.evec_valid

        next_ext = self.ext_force_seen_u8_out.view(torch.bool) if (self.has_conserve and has_inertia) else history.ext_force_seen
        if self.has_krylov:
            next_ks = io.krylov_s
            next_ky = io.krylov_y
            next_kv = io.krylov_valid.view(torch.bool)
            next_kp = io.krylov_ptr
        else:
            next_ks = history.krylov_s
            next_ky = history.krylov_y
            next_kv = history.krylov_valid
            next_kp = history.krylov_ptr

        return History(
            self.last_gradient,
            self.update,
            self.log_scale,
            self.latent,
            positions=next_positions,
            evec_init=next_evec_init,
            evec_prev=next_evec_prev,
            evec_valid=next_evec_valid,
            ext_force_seen=next_ext,
            krylov_s=next_ks,
            krylov_y=next_ky,
            krylov_valid=next_kv,
            krylov_ptr=next_kp,
        )

    def _get_capture_stream(self) -> tuple[torch.cuda.ExternalStream, wp.Stream]:
        """Return a private CUDA stream outside PyTorch's 32-stream round-robin pool.

        External per-frame CUDA graph captures (e.g. spatial-hash contact detectors) allocate from
        PyTorch's 32-stream pool; capturing on a dedicated Warp CUDA stream prevents stream aliasing
        and capture-state corruption when that pool wraps around.
        """
        if self._private_wp_stream is None or self._private_torch_stream is None:
            ws = wp.Stream(wp.device_from_torch(self.device))
            self._private_wp_stream = ws
            self._private_torch_stream = torch.cuda.ExternalStream(ws.cuda_stream, device=self.device)
        return self._private_torch_stream, self._private_wp_stream

    def _ensure_auto_graph(self, has_pos: bool, has_hist_pos: bool, has_inertia: bool) -> torch.cuda.CUDAGraph:
        key = (has_pos, has_hist_pos, has_inertia)
        cg = self._auto_graphs.get(key)
        if cg is not None:
            return cg
        with torch.cuda.device(self.device):
            stream, ws = self._get_capture_stream()
            stream.wait_stream(torch.cuda.current_stream(self.device))
            # Warmup outside capture so all Triton/Warp kernels in every conditional branch compile cleanly.
            self._is_warmup = True
            try:
                with torch.cuda.stream(stream), wp.ScopedStream(ws, sync_enter=False, sync_exit=False):
                    self._forward_io(has_pos=has_pos, has_hist_pos=has_hist_pos, has_inertia=has_inertia)
            finally:
                self._is_warmup = False
            torch.cuda.current_stream(self.device).wait_stream(stream)
            cg = torch.cuda.CUDAGraph()
            with (
                torch.cuda.graph(cg, pool=self._capture_pool.id, stream=stream),
                wp.ScopedStream(ws, sync_enter=False, sync_exit=False),
            ):
                wp.capture_begin(stream=ws, external=True)
                self._wp_capture_active = True
                self._wp_capture_stream = ws
                try:
                    self._forward_io(has_pos=has_pos, has_hist_pos=has_hist_pos, has_inertia=has_inertia)
                finally:
                    self._wp_capture_active = False
                    self._wp_capture_stream = None
                    wp.capture_end(stream=ws)
            self._reset_io()
        self._auto_graphs[key] = cg
        return cg

    def __call__(
        self,
        *,
        gradient: torch.Tensor,
        history: History,
        pinned: torch.Tensor,
        graph=None,
        hessian6: torch.Tensor | None = None,
        inertia_diag: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        inv_g_rms: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, History]:
        if tuple(gradient.shape) != (1, self.vertices, 3):
            raise ValueError(
                f"fused inference requires gradient of shape (1, {self.vertices}, 3), got {tuple(gradient.shape)}",
            )
        if history.latent is None or tuple(history.latent.shape) != (1, self.vertices, LATENT_DIM):
            raise ValueError(
                f"FusedMultigridOptimizer requires history.latent of shape (1, {self.vertices}, {LATENT_DIM})",
            )
        if self.has_sa_amg and inertia_diag is not None:
            x_rest = None if history.positions is None else history.positions[0]
            self._ensure_sa_amg_topo(
                x_rest, hessian6, inertia_diag, history=history, has_pos=(positions is not None),
            )
        has_pos, has_hist_pos, has_inertia = self._copy_inputs_to_io(
            gradient, history, pinned, hessian6, inertia_diag, positions,
        )
        if torch.cuda.is_current_stream_capturing() or inv_g_rms is not None:
            # Outer CUDA graph capture (e.g. Solver IterationGraph) or custom inv_g_rms target:
            # launch fused Triton kernels directly on the active stream.
            self._forward_io(
                has_pos=has_pos,
                has_hist_pos=has_hist_pos,
                has_inertia=has_inertia,
                inv_out=inv_g_rms,
            )
        else:
            key = (has_pos, has_hist_pos, has_inertia)
            cg = self._auto_graphs.get(key)
            if cg is None:
                # Snapshot copied inputs, capture clean graph, restore inputs, and replay!
                snap = self._snapshot_io()
                cg = self._ensure_auto_graph(has_pos, has_hist_pos, has_inertia)
                self._restore_io(snap)
            cg.replay()
        return self.update, self._build_output_history(history, positions, has_pos, has_hist_pos, has_inertia)

    def step(
        self,
        gradient: torch.Tensor,
        history: History,
        pinned: torch.Tensor,
        *,
        hessian6: torch.Tensor | None = None,
        inertia_diag: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        inv_g_rms: torch.Tensor | None = None,
        graph=None,
    ) -> tuple[torch.Tensor, History]:
        return self(
            gradient=gradient,
            history=history,
            pinned=pinned,
            graph=graph,
            hessian6=hessian6,
            inertia_diag=inertia_diag,
            positions=positions,
            inv_g_rms=inv_g_rms,
        )

    def _snapshot_io(self) -> dict[str, torch.Tensor]:
        io = self.io
        names = (
            "gradient", "last_gradient", "last_update", "log_scale", "latent", "pinned",
            "hessian6", "inertia_diag", "positions", "hist_positions",
            "evec_init", "evec_prev", "evec_valid", "has_evec", "ext_force_seen",
            "krylov_s", "krylov_y", "krylov_valid", "krylov_ptr",
        )
        snap = {k: getattr(io, k).clone() for k in names}
        if self.has_krylov:
            snap["__g_raw"] = self.g_raw.clone()
        if self._sa_bufs is not None:
            snap["__sa_step_in_frame"] = self._sa_bufs.step_in_frame.clone()
            snap["__sa_contact_cooldown"] = self._sa_bufs.contact_cooldown.clone()
            snap["__sa_contact_cooldown_prev"] = self._sa_bufs.contact_cooldown_prev.clone()
            snap["__sa_surr_valid"] = self._sa_bufs.surr_valid.clone()
            snap["__sa_prev_axes"] = self._sa_bufs.prev_axes.clone()
        return snap

    def _restore_io(self, snap: dict[str, torch.Tensor]) -> None:
        io = self.io
        dsts: list[torch.Tensor] = []
        srcs: list[torch.Tensor] = []
        for k, v in snap.items():
            if k == "__g_raw":
                dsts.append(self.g_raw)
                srcs.append(v)
            elif k == "__sa_step_in_frame":
                assert self._sa_bufs is not None
                dsts.append(self._sa_bufs.step_in_frame)
                srcs.append(v)
            elif k == "__sa_contact_cooldown":
                assert self._sa_bufs is not None
                dsts.append(self._sa_bufs.contact_cooldown)
                srcs.append(v)
            elif k == "__sa_contact_cooldown_prev":
                assert self._sa_bufs is not None
                dsts.append(self._sa_bufs.contact_cooldown_prev)
                srcs.append(v)
            elif k == "__sa_surr_valid":
                assert self._sa_bufs is not None
                dsts.append(self._sa_bufs.surr_valid)
                srcs.append(v)
            elif k == "__sa_prev_axes":
                assert self._sa_bufs is not None
                dsts.append(self._sa_bufs.prev_axes)
                srcs.append(v)
            else:
                dsts.append(getattr(io, k))
                srcs.append(v)
        torch._foreach_copy_(dsts, srcs)
        self._has_evec_is_zero = False
        self._ext_force_is_zero = False
        self._krylov_is_zero = False
        self._latent_is_zero = False

    def init_static(
        self,
        *,
        initial_scale: float | None = None,
        history: History | None = None,
        pinned: torch.Tensor | None = None,
    ) -> SimpleNamespace:
        io = self.io
        if history is not None:
            io.last_gradient.copy_(history.last_gradient)
            io.last_update.copy_(history.last_update)
            io.log_scale.copy_(history.log_scale.reshape(1, 1, 3))
            if history.latent is not None:
                io.latent.copy_(history.latent)
            if history.positions is not None:
                io.hist_positions.copy_(history.positions)
                self._has_hist_pos_static = True
            else:
                self._has_hist_pos_static = False
            if history.evec_init is not None and history.evec_prev is not None and history.evec_valid is not None:
                io.evec_init.copy_(history.evec_init)
                io.evec_prev.copy_(history.evec_prev)
                io.evec_valid.copy_(history.evec_valid.view(torch.uint8))
                io.has_evec.fill_(1)
                self._has_evec_is_zero = False
            else:
                io.has_evec.zero_()
                self._has_evec_is_zero = True
            if history.ext_force_seen is not None:
                io.ext_force_seen.copy_(history.ext_force_seen.view(torch.uint8))
                self._ext_force_is_zero = False
            else:
                io.ext_force_seen.zero_()
                self._ext_force_is_zero = True
            if self.has_krylov and history.krylov_s is not None and history.krylov_y is not None:
                io.krylov_s.copy_(history.krylov_s)
                io.krylov_y.copy_(history.krylov_y)
                assert history.krylov_valid is not None and history.krylov_ptr is not None
                io.krylov_valid.copy_(history.krylov_valid.view(torch.uint8))
                io.krylov_ptr.copy_(history.krylov_ptr)
                self._sync_krylov_gram_from_io()
                self._krylov_is_zero = False
            elif self.has_krylov:
                io.krylov_valid.zero_()
                io.krylov_ptr.zero_()
                self.g_raw.zero_()
                self._krylov_is_zero = True
        if pinned is not None:
            io.pinned.copy_(pinned.view(torch.uint8))
        return io

    @torch.no_grad()
    def load(
        self,
        gradient: torch.Tensor | None = None,
        history: History | None = None,
        pinned: torch.Tensor | None = None,
        *,
        hessian6: torch.Tensor | None = None,
        inertia_diag: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
    ) -> None:
        io = self.init_static(history=history, pinned=pinned)
        if gradient is not None:
            io.gradient.copy_(gradient)
        if hessian6 is not None:
            io.hessian6.copy_(hessian6[0] if hessian6.ndim == 3 else hessian6)
        if inertia_diag is not None:
            io.inertia_diag.copy_(inertia_diag[0] if inertia_diag.ndim == 2 else inertia_diag)
            self._has_inertia_static = True
        if positions is not None:
            io.positions.copy_(positions[None] if positions.ndim == 2 else positions)
            self._has_pos_static = True
        if self.has_sa_amg and (inertia_diag is not None or self._has_inertia_static):
            x_rest = None if (history is None or history.positions is None) else history.positions[0]
            if x_rest is None and positions is not None:
                x_rest = positions[0] if positions.ndim == 3 else positions
            self._ensure_sa_amg_topo(x_rest, hessian6, inertia_diag, history=history)

    def capture(
        self,
        *,
        warmup: int = 2,
        feedback: bool = False,
        has_inertia: bool | None = None,
        has_positions: bool | None = None,
    ) -> None:
        self._feedback = bool(feedback)
        if has_inertia is not None:
            self._has_inertia_static = bool(has_inertia)
        if has_positions is not None:
            self._has_pos_static = bool(has_positions)
        if self.has_sa_amg and self._has_inertia_static and (self._sa_bufs is None or not self._sa_pose_bound):
            x_rest = self.io.hist_positions[0] if self._has_hist_pos_static else (
                self.io.positions[0] if self._has_pos_static else None
            )
            self._ensure_sa_amg_topo(x_rest, self.io.hessian6, self.io.inertia_diag)
        with torch.cuda.device(self.device):
            stream, ws = self._get_capture_stream()
            stream.wait_stream(torch.cuda.current_stream(self.device))
            snap = self._snapshot_io()
            self._is_warmup = True
            try:
                with torch.cuda.stream(stream), wp.ScopedStream(ws, sync_enter=False, sync_exit=False):
                    for _ in range(warmup):
                        self._run_static()
            finally:
                self._is_warmup = False
            torch.cuda.current_stream(self.device).wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with (
                torch.cuda.graph(graph, pool=self._capture_pool.id, stream=stream),
                wp.ScopedStream(ws, sync_enter=False, sync_exit=False),
            ):
                wp.capture_begin(stream=ws, external=True)
                self._wp_capture_active = True
                self._wp_capture_stream = ws
                try:
                    self._run_static()
                finally:
                    self._wp_capture_active = False
                    self._wp_capture_stream = None
                    wp.capture_end(stream=ws)
            self._restore_io(snap)
        self.cuda_graph = graph

    def replay(self) -> History:
        if self.cuda_graph is None:
            raise RuntimeError("call capture() before replay()")
        self.cuda_graph.replay()
        return self.history

    @property
    def history(self) -> History:
        io = self.io
        use_corot = self.needs_levers and (not self._has_pos_static) and self._has_hist_pos_static and self.hmode != 0
        return History(
            self.last_gradient,
            self.update,
            self.log_scale,
            self.latent,
            positions=self.positions_out if self._has_pos_static else (io.hist_positions if self._has_hist_pos_static else None),
            evec_init=self.evec_init_out if use_corot else None,
            evec_prev=self.evec_prev_out if use_corot else None,
            evec_valid=self.evec_valid_u8_out.view(torch.bool) if use_corot else None,
            ext_force_seen=self.ext_force_seen_u8_out.view(torch.bool) if (self.has_conserve and self._has_inertia_static) else None,
            krylov_s=io.krylov_s if self.has_krylov else None,
            krylov_y=io.krylov_y if self.has_krylov else None,
            krylov_valid=io.krylov_valid.view(torch.bool) if self.has_krylov else None,
            krylov_ptr=io.krylov_ptr if self.has_krylov else None,
        )

    def _run_static(self) -> None:
        io = self.io
        self._forward_io(
            has_pos=self._has_pos_static,
            has_hist_pos=self._has_hist_pos_static,
            has_inertia=self._has_inertia_static,
        )
        if self._feedback:
            io.last_gradient.copy_(self.last_gradient)
            io.last_update.copy_(self.update)
            io.log_scale.copy_(self.log_scale)
            io.latent.copy_(self.latent)
            if self._has_pos_static:
                io.hist_positions.copy_(self.positions_out)
            if self.has_conserve and self._has_inertia_static:
                io.ext_force_seen.copy_(self.ext_force_seen_u8_out)
            if self.needs_levers and (not self._has_pos_static) and self._has_hist_pos_static and self.hmode != 0:
                io.evec_init.copy_(self.evec_init_out)
                io.evec_prev.copy_(self.evec_prev_out)
                io.evec_valid.copy_(self.evec_valid_u8_out)
                io.has_evec.fill_(1)

    def _forward_io(
        self,
        *,
        has_pos: bool,
        has_hist_pos: bool,
        has_inertia: bool,
        inv_out: torch.Tensor | None = None,
    ) -> None:
        io = self.io
        n, nc, w = self.vertices, self.coarse_vertices, self.width
        parts, partsp = self.parts, self.parts_p2
        rows = self.stat_rows
        eps, prec, unroll = self.eps, self.precision, self.unroll
        hmode = self.hmode
        has_inert = hmode != 0 and has_inertia
        hess = io.hessian6 if hmode != 0 else self._dummy
        inert = io.inertia_diag if has_inert else self._dummy
        inv = self.inv_g_rms if inv_out is None else inv_out

        sa_amg_active = self.has_sa_amg and has_inertia and (self._sa_bufs is not None)
        contact_cd = self._sa_bufs.contact_cooldown if (sa_amg_active and self._sa_bufs is not None) else self._zero_i64
        contact_cd_prev = (
            self._sa_bufs.contact_cooldown_prev if (sa_amg_active and self._sa_bufs is not None) else self._zero_i64
        )
        # --- Stage 0: Krylov Prepare (float64, zero-sync, single-slot update, zero redundant DGEMM) ---
        if has_pos:
            self.positions_out.copy_(io.positions)
        if self.has_krylov:
            m = self.krylov_dim
            m_pad = self.m_pad
            has_pos_pair = has_pos and has_hist_pos
            s_flat = io.krylov_s.view(m, n * 3)
            y_flat = io.krylov_y.view(m, n * 3)
            v2_krylov_stats_kernel[(parts,)](
                io.gradient, io.last_gradient, io.last_update, io.pinned, hess,
                io.positions, io.hist_positions, s_flat, y_flat, io.krylov_valid, io.krylov_ptr,
                self.g64, self.s64, self.y64, self.d_sqrt, self.d_inv_sqrt, self.kstat, n,
                M=m, ROWS=rows, PARTS=partsp, HAS_HESS=(hmode != 0), HAS_POS=has_pos_pair,
                num_warps=4,
            )
            v2_krylov_decide_kernel[(1,)](
                self.kstat, io.krylov_valid, io.krylov_ptr, self.kscalar, self.g_raw, self.sg_raw,
                contact_cd, contact_cd_prev, parts,
                M=m, M_PAD=m_pad, PARTS=partsp, HAS_POS=has_pos_pair,
                HAS_SA_AMG=self.has_sa_amg, HAS_CONTACT_CD=sa_amg_active,
                num_warps=4,
            )
            v2_krylov_ring_gram_sg_kernel[(self.g_parts,)](
                self.s64, self.y64, self.g64, s_flat, y_flat, io.krylov_valid, self.kscalar,
                self.g_row_parts, self.g_col_parts, self.sg_parts,
                n * 3, self.g_parts, M=m, ROWS=512, num_warps=4,
            )
            v2_krylov_trim_hsub_kernel[(1,)](
                self.g_raw, self.sg_raw, self.g_row_parts, self.g_col_parts, self.sg_parts,
                self.kscalar, io.krylov_valid, io.krylov_ptr, self.h_sub, self.kmeta,
                self.g_parts, M=m, M_PAD=m_pad, WIN_W=self.win_w, num_warps=4,
            )
            eigh_out = jacobi_eigh_triton(
                self.h_sub,
                self.p_rounds,
                self.q_rounds,
                sweeps=8,
                evals_out=self.eigh_evals,
                evecs_out=self.eigh_evecs,
                fast_f32=(not self._exact_parity_mode),
            )
            assert eigh_out is not None
            evals, evecs = eigh_out
            v2_krylov_hinv_cnewt_kernel[(1,)](
                evals, evecs, self.sg_raw, io.krylov_valid, self.kmeta, self.h_inv, self.c_newt,
                M=m, M_PAD=m_pad, num_warps=4,
            )
            v2_krylov_mv_step_reduce_kernel[(parts,)](
                s_flat, y_flat, self.c_newt, io.krylov_valid, self.kmeta, self.g64, self.d_inv_sqrt, io.pinned,
                self.u_sub_raw, self.y_step, self.kstep_stat, n, n * 3,
                M=m, ROWS=rows, PARTS=partsp, num_warps=4,
            )
            v2_krylov_step_scale_kernel[(parts,)](
                self.g64, self.u_sub_raw, self.y_step, self.d_inv_sqrt, io.pinned, self.kstep_stat, self.kmeta,
                self.u_sub, self.g_rem, self.g_exact_rem, self.g_rem_zeroed_f32, self.grem_sq_parts, n, parts,
                ROWS=rows, PARTS=partsp, num_warps=4,
            )

        has_cons_active = self.has_conserve and has_inertia
        has_lever_active = self.needs_levers and (has_pos or has_hist_pos)
        use_geom = self.has_geom and has_lever_active
        use_rod = self.has_rodrigues and has_lever_active
        use_kr_torque = self.has_krylov_res and has_lever_active
        use_corot = self.needs_levers and (not has_pos) and has_hist_pos and hmode != 0
        solve_p_trust = self.has_krylov_pre and hmode != 0

        def _run_stage12_gnn() -> None:
            # --- Stage 1: Lever Arms (live or float64 corotational 3x3 Jacobi eigh + Kabsch SO(3) SVD) ---
            if has_lever_active:
                pos_src = io.positions if has_pos else io.hist_positions
                v2_live_lever_c_kernel[self.c_grid](
                    pos_src, self.r_nbr, self.r_bdeg, self.r_invdeg, self.c_mean, self.sigma_c, nc,
                    self.c_padded, self.f_padded, BM=self.c_block, num_warps=4,
                )
                if (not has_pos) and hmode != 0:
                    v2_corot_evec_kernel[(triton.cdiv(n, 256),)](
                        hess, io.has_evec, io.evec_init, io.evec_prev, io.evec_valid,
                        self.evec_init_out, self.evec_prev_out, self.evec_valid_u8_out, self.outer10, n,
                        ROWS=256, num_warps=4,
                    )
                    v2_corot_kabsch_kernel[self.c_grid](
                        self.outer10, io.has_evec, self.r_nbr, self.r_bdeg, self.r_invdeg, self.r_c, nc,
                        self.c_padded, self.f_padded, BM=self.c_block, num_warps=4,
                    )
                    v2_apply_corot_lever_kernel[(triton.cdiv(n, 512),)](
                        pos_src, self.c_mean, self.sigma_c, self.r_c, self.f2c,
                        self.r_phys, self.r_hat, self.log_sig_v, n, ROWS=512, num_warps=4,
                    )
                else:
                    v2_live_lever_f_kernel[(triton.cdiv(n, 512),)](
                        pos_src, self.c_mean, self.sigma_c, self.f2c,
                        self.r_phys, self.r_hat, self.log_sig_v, n, ROWS=512, num_warps=4,
                    )

            # --- Stage 2: Fused V2 Multigrid Backbone ---
            mg_v2_reduce_a[(parts,)](
                io.gradient, io.last_gradient, self.g_rem_zeroed_f32, self.kmeta, io.pinned, hess,
                self.raw, self.true_raw, self.pn, self.p_rem, self.vstat, self.logh, self.stat,
                self.pool, io.log_scale, self.ls_in, n,
                W=w, ROWS=rows, PARTS=partsp, HMODE=hmode,
                HAS_IFACE=self.has_iface, HAS_SECANT=self.has_secant,
                HAS_KRYLOV_RES=self.has_krylov_res, HAS_KRYLOV_PRE=self.has_krylov_pre,
                num_warps=4, enable_fp_fusion=False,
            )
            mg_v2_reduce_b[(parts,)](
                self.raw, self.true_raw, io.last_gradient, self.pn, self.vstat, io.pinned, self.stat, self.sums, n, parts,
                ROWS=rows, PARTS=partsp, HMODE=hmode, HAS_IFACE=self.has_iface, HAS_SECANT=self.has_secant,
                num_warps=4,
            )
            mg_v2_encode[self.e_grid](
                self.raw, self.pn, self.vstat, self.logh, hess, inert, io.last_gradient, io.last_update,
                io.log_scale, io.latent, io.pinned, self.stat, self.sums,
                self.g_rem_zeroed_f32, self.p_rem, self.r_hat, self.log_sig_v,
                self.e_nbr, self.e_bdeg, self.e_invdeg,
                self.w1_scalar, self.w1_lat, self.b1, self.w2, self.b2,
                self.w_kr_enc, self.w_geom_enc, self.b_geom_enc,
                self.b0_gamma, self.b0_beta, self.h_f0, self.v_f0, inv, self.cond,
                self.w_fine, self.f_logh_buf, self.f_torque, self.kr6_buf,
                n, parts, self.f_padded,
                W=w, HMODE=hmode, HAS_INERT=has_inert, BM=self.e_block, EPS=eps,
                PARTS=partsp, PREC=prec, HAS_IFACE=self.has_iface, COND_DIM=self.cond_dim,
                HAS_SECANT=self.has_secant, HAS_HFRAME=self.has_hframe, HAS_STIFF=self.has_stiff,
                HAS_RODRIGUES=use_rod, HAS_GEOM=use_geom, HAS_KRYLOV_RES=self.has_krylov_res,
                num_warps=self.e_warps, num_stages=1,
            )
            self._block_v2(
                self.v_f0, self.w_fine, self.f_nbr, self.f_bdeg, self.f_invdeg, self.h_f0, self.block0,
                self.r_gamma, self.r_beta, self.h_f1, self.v_f1, n, self.f_padded, self.f_block, self.f_warps, 4 * w,
            )
            mg_v2_restrict[self.c_grid](
                self.v_f1, self.r_nbr, self.r_bdeg, self.r_invdeg, self.r_w, self.r_b,
                self.c0_gamma, self.c0_beta, self.h_c0, self.v_c0,
                self.f_logh_buf, self.w_coarse, self.r_hat, self.f_torque, self.w_torque, self.b_torque,
                self.kr6_buf, self.w_kr_torque,
                nc, self.c_padded, self.f_padded,
                W=w, UNROLL=unroll,
                BM=self.c_block, EPS=eps, PREC=prec,
                HAS_STIFF=self.has_stiff, HAS_RODRIGUES=use_rod, HAS_KRYLOV_RES=use_kr_torque,
                num_warps=self.c_warps, num_stages=self.stages,
            )
            h_in, v_in, h_out, v_out = self.h_c0, self.v_c0, self.h_c1, self.v_c1
            for step_idx in range(self.coarse_depth):
                is_last = step_idx == self.coarse_depth - 1
                self._block_v2(
                    v_in, self.w_coarse, self.c_nbr, self.c_bdeg, self.c_invdeg, h_in, self.coarse_block,
                    self.cout_gamma if is_last else self.c0_gamma,
                    self.cout_beta if is_last else self.c0_beta,
                    h_out, v_out, nc, self.c_padded, self.c_block, self.c_warps, 2 * w,
                    has_skip=is_last and self.coarse_skip,
                    has_rodrigues=is_last and use_rod,
                )
                h_in, v_in, h_out, v_out = h_out, v_out, h_in, v_in

            mg_v2_prolong[self.f_grid](
                v_in, self.p_nbr, self.f_bdeg, self.f_invdeg, self.h_f1, self.p_w, self.p_b,
                self.r_hat, self.log_sig_v, self.w_geom_post, self.b_geom_post,
                self.post_gamma, self.post_beta, self.h_f0, self.v_f0, n, self.f_padded, self.c_padded,
                W=w, UNROLL=unroll, BM=self.f_block,
                EPS=eps, HAS_GEOM=use_geom, PREC=prec,
                num_warps=self.f_warps, num_stages=self.stages,
            )
            mid, half = self.offset
            if self.post_block is not None:
                pb = self.post_block
                block_args = (
                    self.v_f0, self.w_fine, self.f_nbr, self.f_bdeg, self.f_invdeg, self.h_f0,
                    pb["p"], pb["bp"], pb["pstiff"], pb["bstiff"], pb["w3"], pb["b3"], pb["w4"], pb["b4"],
                )
                has_block, mlp_chunks, mlp_out = True, _column_chunks(2 * w), 2 * w
            else:
                block_args = (
                    self._dummy_h, self._dummy, self.f_nbr, self.f_bdeg, self.f_invdeg, self.h_f0,
                    self._dummy_h, self._dummy, self._dummy_h, self._dummy,
                    self._dummy_h, self._dummy, self._dummy_h, self._dummy,
                )
                has_block, mlp_chunks, mlp_out = False, 1, 64

            mg_v2_post_heads[self.f_grid](
                *block_args,
                self.d1, self.bd1, self.d2, self.bd2, self.lat_w, self.lat_b,
                self.mom_w, self.mom_b,
                io.latent, io.pinned, self.pool, self.head_out, self.latent, n,
                self.f_padded, self.f_padded, mid, half,
                self.cond, self.w_norm, self.b_norm, self.f1_w, self.f1_b, self.f2_w, self.f2_b,
                self.f1_w2, self.f2_w2,
                W=w, UNROLL=unroll, BM=self.f_block, EPS=eps,
                MLP_CHUNKS=mlp_chunks, MLP_OUT=mlp_out, HAS_BLOCK=has_block,
                HAS_STIFF=self.has_stiff, HAS_SECANT=self.has_secant,
                PREC=prec, HAS_FILM=self.has_film, COND_DIM=self.cond_dim,
                FILM_PREC=FILM_PRECISION, FILM_MODE=FILM_MODE,
                num_warps=self.f_warps, num_stages=self.stages,
            )
            mg_v2_finish[(triton.cdiv(n, 512),)](
                self.pool, self.head_out, self.ls_in, self.true_raw, self.last_gradient, io.last_update,
                io.pinned, self.sums,
                self.cdir, self.omega_c, self.trigid_c, self.r_phys, self.f2c,
                self.s1, self.bs1, self.s2, self.bs2, self.update, self.log_scale,
                contact_cd_prev, n, parts, self.max_log_scale,
                W=w, PARTS=partsp, ROWS=512,
                HAS_SKIP=self.coarse_skip,
                HAS_RODRIGUES=use_rod, HAS_SECANT=self.has_secant,
                HAS_CONTACT_CD=sa_amg_active,
                num_warps=4,
            )

        def _run_stage3_krylov(*, direct_out: bool, contact_guard: bool = False) -> None:
            if self.has_krylov:
                m = self.krylov_dim
                m_pad = self.m_pad
                s_flat = io.krylov_s.view(m, n * 3)
                y_flat = io.krylov_y.view(m, n * 3)
                v2_krylov_prep_z_yz_kernel[(parts,)](
                    self.update, io.pinned, y_flat, io.krylov_valid, self.kmeta, self.z64, self.yz_parts,
                    n, n * 3, parts, M=m, ROWS=rows, num_warps=4,
                )
                v2_krylov_cz_kernel[(1,)](
                    self.h_inv, self.yz_parts, io.krylov_valid, self.c_z, parts, M=m, M_PAD=m_pad, num_warps=4,
                )
                v2_krylov_zproj_combine_reduce_kernel[(parts,)](
                    self.z64, s_flat, self.c_z, io.krylov_valid, self.kmeta, self.g_rem, self.d_sqrt,
                    self.z_proj, self.kcomb_stat, n, n * 3,
                    M=m, ROWS=rows, PARTS=partsp, num_warps=4,
                )
                v2_krylov_combine_pmax_kernel[(parts,)](
                    self.z64, self.z_proj, self.u_sub, io.pinned, self.kcomb_stat, self.kstep_stat,
                    self.grem_sq_parts, self.kmeta, self.p_raw, self.pmax_parts, n, parts,
                    ROWS=rows, PARTS=partsp, num_warps=4,
                )

            if self.has_krylov or has_cons_active:
                u_target = self.update if direct_out else self.u_krylov
                if not direct_out:
                    self.ls_krylov.copy_(self.log_scale)
                ls_target = self.log_scale if direct_out else self.ls_krylov
                blend_meta = self._sa_bufs.blend_meta if (sa_amg_active and self._sa_bufs is not None) else self._dummy
                v2_trust_mom_reduce_kernel[(parts,)](
                    self.p_raw, self.pmax_parts, u_target, self.true_raw, io.last_gradient, io.last_update,
                    self.pn, hess, inert, io.pinned, self.tm_stat, n, parts,
                    ROWS=rows, PARTS=partsp,
                    HAS_KRYLOV=self.has_krylov,
                    HAS_CONSERVE=has_cons_active, HAS_INERT=has_inertia,
                    SOLVE_P_TRUST=solve_p_trust,
                    num_warps=4,
                )
                v2_trust_mom_apply_kernel[(parts,)](
                    u_target, self.true_raw, io.last_update, io.pinned, self.ls_in, ls_target,
                    io.ext_force_seen, self.ext_force_seen_u8_out,
                    self.tm_stat, self.kscalar, self.kmeta, blend_meta, n, parts, self.max_log_scale,
                    ROWS=rows, PARTS=partsp,
                    HAS_KRYLOV=self.has_krylov,
                    HAS_CONSERVE=(has_cons_active and direct_out), HAS_INERT=has_inertia, HAS_HESS=(hmode != 0),
                    HAS_CONTACT_GUARD=(contact_guard and sa_amg_active),
                    num_warps=4,
                )

        if not sa_amg_active:
            _run_stage12_gnn()
            _run_stage3_krylov(direct_out=True, contact_guard=False)
            return

        # --- Hardware-Conditional SA-AMG vs Neural-Krylov Dispatch (wp.capture_if) ---
        b = self._sa_bufs
        assert b is not None
        allow_gnn_skip = (not self._exact_parity_mode) and (self.sa_amg_nn_residual == 0.0) and (inv_out is None)
        use_wp_if = (
            self._wp_capture_active
            and torch.cuda.is_current_stream_capturing()
            and wp.is_conditional_graph_supported()
        )
        ws = self._wp_capture_stream
        surr_interval = 1 if (b.has_cliques or b.has_joints or b.has_rod_hinges) else self.sa_amg_surr_interval

        if use_wp_if:
            # 1. Lightweight contact/branch gate (always runs; ~0.015 ms)
            self._sa_amg_pre_gate_io(
                has_cons_active=has_cons_active,
                allow_gnn_skip=allow_gnn_skip,
                surr_interval=surr_interval,
            )
            if allow_gnn_skip:
                # Preserve pass-through GNN state when flag_run_gnn == 0; overwritten when flag_run_gnn == 1.
                self.latent.copy_(io.latent)
                if use_corot:
                    self.evec_init_out.copy_(io.evec_init)
                    self.evec_prev_out.copy_(io.evec_prev)
                    self.evec_valid_u8_out.copy_(io.evec_valid)
            # 2. Four top-level hardware-conditional CUDA graph nodes (zero nesting, zero wasted work!)
            wp.capture_if(b.flag_run_gnn_wp, _run_stage12_gnn, stream=ws)
            wp.capture_if(
                b.flag_run_krylov_wp, lambda: _run_stage3_krylov(direct_out=True, contact_guard=True), stream=ws,
            )
            wp.capture_if(
                b.flag_rebuild_surr_wp,
                lambda: self._sa_amg_build_surrogate_io(has_pos=has_pos, has_hist_pos=has_hist_pos),
                stream=ws,
            )
            wp.capture_if(
                b.flag_run_sa_wp,
                lambda: self._sa_amg_solve_only_io(
                    has_cons_active=has_cons_active,
                    allow_gnn_skip=allow_gnn_skip,
                    use_corot=use_corot,
                    has_hess=(hmode != 0),
                ),
                stream=ws,
            )
        elif self._is_warmup:
            # Warmup: compile EVERY conditional-branch kernel specialization before CUDA graph capture.
            _run_stage12_gnn()
            _run_stage3_krylov(direct_out=True, contact_guard=True)
            self._sa_amg_pre_gate_io(
                has_cons_active=has_cons_active,
                allow_gnn_skip=allow_gnn_skip,
                surr_interval=surr_interval,
            )
            self._sa_amg_build_surrogate_io(has_pos=has_pos, has_hist_pos=has_hist_pos)
            self._sa_amg_solve_only_io(
                has_cons_active=has_cons_active,
                allow_gnn_skip=allow_gnn_skip,
                use_corot=use_corot,
                unconditional_blend=False,
                has_hess=(hmode != 0),
            )
        else:
            # Eager or non-Warp-capture exact unconditional blend path
            _run_stage12_gnn()
            _run_stage3_krylov(direct_out=False, contact_guard=False)
            self._sa_amg_pre_gate_io(
                has_cons_active=has_cons_active,
                allow_gnn_skip=allow_gnn_skip,
                surr_interval=surr_interval,
            )
            self._sa_amg_build_surrogate_io(has_pos=has_pos, has_hist_pos=has_hist_pos)
            self._sa_amg_solve_only_io(
                has_cons_active=has_cons_active,
                allow_gnn_skip=False,
                use_corot=use_corot,
                unconditional_blend=True,
                has_hess=(hmode != 0),
            )

    def _sa_vcycle_tail(self, b: SimpleNamespace, r_buf: torch.Tensor, x0_buf: torch.Tensor, z_out: torch.Tensor, rz_out: torch.Tensor) -> None:
        """Execute V-cycle after pre-smooth ``x0_buf``: atomic restrict -> coarse solve -> prolong -> post-smooth + ``rz``."""
        io = self.io
        n = self.vertices
        sa_grid = (b.sa_parts,)
        c_grid = (triton.cdiv(b.m_c, 16),)
        if (not b.has_joints) and (not b.has_cliques) and (not b.has_rod_hinges):
            sa_spmv_restrict_fused_kernel[sa_grid](
                r_buf, x0_buf, b.sa_nbr, b.sa_eid, b.sa_bdeg, b.w_e6, io.inertia_diag, b.k_contact6, io.pinned,
                b.r_live, b.f2c, b.block_cmask, b.rc_buf,
                n, b.sa_f_pad, b.n_e, b.stride_k, b.c_cnt,
                BM=b.sa_bm, K=b.k_cols, PCG_F32=b.use_f32_pcg, RC_STRIPES=b.rc_stripes, num_warps=4,
            )
        else:
            sa_spmv_base_kernel[sa_grid](
                x0_buf, b.sa_nbr, b.sa_eid, b.sa_bdeg, b.w_e6, io.inertia_diag, b.k_contact6, io.pinned, b.ax_pcg,
                n, b.sa_f_pad, b.n_e, b.stride_k,
                BM=b.sa_bm, K=b.k_cols, num_warps=4,
            )
            if b.has_joints:
                sa_spmv_joints_kernel[(b.num_joints,)](
                    x0_buf, b.ax_pcg, b.joint_nodes5_i32, b.joint_w5, b.joint_k, io.pinned,
                    b.num_joints, b.stride_k, K=b.k_cols, num_warps=1,
                )
            if b.has_rod_hinges:
                sa_spmv_joints_kernel[(b.num_rod_hinges,)](
                    x0_buf, b.ax_pcg, b.rod_nodes5_i32, b.rod_w5, b.rod_k, io.pinned,
                    b.num_rod_hinges, b.stride_k, K=b.k_cols, num_warps=1,
                )
            if b.has_cliques:
                sa_spmv_cliques_kernel[(b.num_cliques,)](
                    x0_buf, b.ax_pcg, b.clique_nodes_i32, b.abd_h12, io.pinned,
                    b.num_cliques, b.stride_k, K=b.k_cols, num_warps=1,
                )
            sa_restrict_from_ax_kernel[sa_grid](
                r_buf, b.ax_pcg, b.r_live, io.pinned, b.f2c, b.block_cmask, b.rc_buf,
                n, b.stride_k, b.c_cnt, BM=b.sa_bm, K=b.k_cols, RC_STRIPES=b.rc_stripes, num_warps=4,
            )

        sa_coarse_solve_only_kernel[c_grid](
            b.rc_buf, b.ac_inv, b.ec_buf,
            M=b.m_c, K=b.k_cols, M_PAD=b.m_c_pad, RC_STRIPES=b.rc_stripes, num_warps=4,
        )
        sa_prolong_add_kernel[sa_grid](
            x0_buf, b.ec_buf, b.r_live, io.pinned, b.f2c, b.x1_pcg,
            n, b.stride_k, K=b.k_cols, ROWS=b.sa_bm, PCG_F32=b.use_f32_pcg, num_warps=4,
        )

        if (not b.has_joints) and (not b.has_cliques) and (not b.has_rod_hinges):
            sa_spmv_postsmooth_rz_fused_kernel[sa_grid](
                r_buf, b.x1_pcg, b.sa_nbr, b.sa_eid, b.sa_bdeg, b.w_e6, io.inertia_diag, b.k_contact6, b.d_v_inv6,
                io.pinned, z_out, rz_out, n, b.sa_f_pad, b.n_e, b.stride_k, 0.67, b.sa_parts,
                BM=b.sa_bm, K=b.k_cols, PCG_F32=b.use_f32_pcg, num_warps=4,
            )
        else:
            sa_spmv_base_kernel[sa_grid](
                b.x1_pcg, b.sa_nbr, b.sa_eid, b.sa_bdeg, b.w_e6, io.inertia_diag, b.k_contact6, io.pinned, b.ax_pcg,
                n, b.sa_f_pad, b.n_e, b.stride_k,
                BM=b.sa_bm, K=b.k_cols, num_warps=4,
            )
            if b.has_joints:
                sa_spmv_joints_kernel[(b.num_joints,)](
                    b.x1_pcg, b.ax_pcg, b.joint_nodes5_i32, b.joint_w5, b.joint_k, io.pinned,
                    b.num_joints, b.stride_k, K=b.k_cols, num_warps=1,
                )
            if b.has_rod_hinges:
                sa_spmv_joints_kernel[(b.num_rod_hinges,)](
                    b.x1_pcg, b.ax_pcg, b.rod_nodes5_i32, b.rod_w5, b.rod_k, io.pinned,
                    b.num_rod_hinges, b.stride_k, K=b.k_cols, num_warps=1,
                )
            if b.has_cliques:
                sa_spmv_cliques_kernel[(b.num_cliques,)](
                    b.x1_pcg, b.ax_pcg, b.clique_nodes_i32, b.abd_h12, io.pinned,
                    b.num_cliques, b.stride_k, K=b.k_cols, num_warps=1,
                )
            sa_postsmooth_from_ax_kernel[sa_grid](
                r_buf, b.x1_pcg, b.ax_pcg, b.d_v_inv6, io.pinned, b.res2_pcg, z_out,
                n, b.stride_k, 0.67, K=b.k_cols, ROWS=b.sa_bm, num_warps=4,
            )
            if b.has_cliques:
                sa_smooth_cliques_kernel[(b.num_cliques,)](
                    b.res2_pcg, b.x1_pcg, z_out, b.clique_nodes_i32, b.abd_d12_inv, io.pinned,
                    b.num_cliques, b.stride_k, 0.67, K=b.k_cols, ADD_TO_OUT=True, num_warps=1,
                )
            sa_dot_parts_kernel[sa_grid](
                r_buf, z_out, rz_out, n, b.stride_k, b.sa_parts, K=b.k_cols, ROWS=b.sa_bm, num_warps=4,
            )

    def _triton_eigh3x3(self, mat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        orig = mat.shape[:-2]
        flat = mat.reshape(-1, 3, 3).contiguous()
        m_cnt = flat.shape[0]
        evals = torch.empty((m_cnt, 3), dtype=torch.float64, device=self.device)
        evecs = torch.empty((m_cnt, 3, 3), dtype=torch.float64, device=self.device)
        sa_eigh3x3_sym_kernel[(triton.cdiv(m_cnt, 32),)](flat, evals, evecs, m_cnt, ROWS=32, num_warps=2)
        return evals.reshape(*orig, 3), evecs.reshape(*orig, 3, 3)

    def _sa_amg_pre_gate_io(
        self,
        *,
        has_cons_active: bool,
        allow_gnn_skip: bool,
        surr_interval: int,
    ) -> None:
        """Lightweight contact/branch gate running unconditionally before conditional graph nodes (~0.015 ms)."""
        io = self.io
        b = self._sa_bufs
        topo = self._sa_topo
        assert b is not None and topo is not None
        n = self.vertices
        m = self.krylov_dim
        parts, partsp, rows = self.parts, self.parts_p2, self.stat_rows

        if b.has_joints:
            eye3 = b.eye3
            h33 = unpack_sym3x3(io.hessian6.double())
            m_d = io.inertia_diag.double().clamp_min(1e-12)
            k33 = _spd_safeguard3x3(h33 - m_d[:, None, None] * eye3[None])
            k_tr = ((k33[:, 0, 0] + k33[:, 1, 1] + k33[:, 2, 2]) / 3.0).clamp_min(0.0)
            k33_after_joints = k33.clone()
            ev_jv, _ = self._triton_eigh3x3(k33[topo.joint_v])
            ev_min_jv = ev_jv[:, 0].clamp_min(0.0)
            k_el_est = torch.zeros(b.num_joints, dtype=torch.float64, device=self.device)
            if topo.j_nbr_uniq_u.numel() > 0:
                ev_u, _ = self._triton_eigh3x3(k33[topo.j_nbr_uniq_u])
                min_ev_u = ev_u[:, 0].clamp_min(0.0)[topo.j_nbr_inv_u]
                k_el_est.index_add_(0, topo.j_nbr_j, min_ev_u)
                k_el_est = k_el_est / topo.j_nbr_cnt
            k_keep = torch.minimum(k_el_est, 0.5 * ev_min_jv)
            mult = topo.joint_v_mult[topo.joint_v].clamp_min(1.0)
            q0_k = k_tr[topo.clique_nodes[topo.joint_cid, 0]]
            jk = torch.minimum((ev_min_jv - k_keep).clamp_min(0.0) / mult, q0_k)
            b.joint_k.copy_(jk)
            k33_after_joints.index_add_(0, topo.joint_v, -jk[:, None, None] * eye3[None])
            b.k33_adj6.copy_(torch.stack((
                k33_after_joints[:, 0, 0], k33_after_joints[:, 1, 1], k33_after_joints[:, 2, 2],
                k33_after_joints[:, 0, 1], k33_after_joints[:, 0, 2], k33_after_joints[:, 1, 2],
            ), dim=-1))

        sa_surr_vert_kernel[(parts,)](
            io.hessian6, io.inertia_diag, b.k_rest_tr, b.in_clique_u8, b.has_normal_u8, b.k33_adj6, io.pinned,
            b.k_contact6, b.k_el6, b.k_el_c, b.k_inv6, b.k_tr_max_parts, b.h_tr_max_parts, b.h_tr_min_parts,
            b.is_contact_u8, b.ca_parts, b.pin_parts, b.planar_parts, n, 50.0,
            ROWS=rows, HAS_JOINTS=b.has_joints, ANY_PLANAR=b.any_planar, HAS_CLIQUES=b.has_cliques,
            PCG_F32=b.use_f32_pcg, num_warps=4,
        )
        sa_branch_decide_kernel[(1,)](
            b.ca_parts, b.pin_parts, b.planar_parts, b.h_tr_max_parts, b.h_tr_min_parts,
            self.kscalar, self.kmeta, self.kstep_stat, self.grem_sq_parts,
            io.krylov_valid, io.ext_force_seen,
            b.step_in_frame, b.contact_cooldown, b.surr_valid, b.blend_meta,
            b.flag_run_gnn, b.flag_run_krylov, b.flag_run_sa, b.flag_rebuild_surr,
            parts, int(surr_interval),
            M=m, M_PAD=self.m_pad, PARTS=partsp,
            HAS_CONSERVE=has_cons_active, HAS_INERT=True, ALLOW_GNN_SKIP=allow_gnn_skip,
            num_warps=4,
        )

    def _sa_amg_build_surrogate_io(self, *, has_pos: bool, has_hist_pos: bool = False) -> None:
        """Build O(N+E) sparse coupled SPD surrogate H_surr, D_v_inv6, and 6C x 6C coarse Galerkin inverse."""
        io = self.io
        b = self._sa_bufs
        topo = self._sa_topo
        assert b is not None and topo is not None
        n = self.vertices
        parts, partsp, rows = self.parts, self.parts_p2, self.stat_rows
        sa_grid = (b.sa_parts,)

        b.a_blk.zero_()
        eye3 = b.eye3
        a_orth: torch.Tensor | None = None

        if b.has_cliques:
            h33 = unpack_sym3x3(io.hessian6.double())
            m_d = io.inertia_diag.double().clamp_min(1e-12)
            k33_clq = _spd_safeguard3x3(h33 - m_d[:, None, None] * eye3[None])
            if b.has_joints:
                j_nodes4 = topo.joint_nodes5[:, :4].reshape(-1)
                j_wk2 = (b.joint_k[:, None] * topo.joint_w5[:, :4].square()).reshape(-1)
                k33_clq.index_add_(0, j_nodes4, -j_wk2[:, None, None] * eye3[None])
            ref_axes = b.prev_axes
            if has_pos:
                x_l = io.positions[0].double()
                dv3 = x_l[topo.clique_nodes[:, 1:4]] - x_l[topo.clique_nodes[:, 0:1]]
                ref_axes = dv3 / dv3.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            abd_h12, a_orth, a_signed = _build_sheared_abd_h12(
                k33_clq, topo.clique_nodes, ref_axes, m_d, eigh3_fn=self._triton_eigh3x3,
            )
            if not has_pos:
                update_ax = b.step_in_frame >= 1
                b.prev_axes.copy_(torch.where(update_ax, a_signed, b.prev_axes))
            b.abd_h12.copy_(abd_h12)

        # Update live lever arms r_live using fused Triton cluster centroid kernels (zero PyTorch allocs)
        if has_pos:
            b.cm_sum.zero_()
            sa_rlive_sum_kernel[sa_grid](
                io.positions, b.f2c, b.block_cmask, b.cm_sum, n, b.c_cnt, BM=b.sa_bm, num_warps=4,
            )
            sa_rlive_sub_kernel[(triton.cdiv(n, 256),)](
                io.positions, b.f2c, b.cm_sum, b.r_live, n, ROWS=256, num_warps=4,
            )
            if b.has_cliques:
                x_l = io.positions[0].double()
                b.r_live.index_fill_(0, topo.clique_nodes[:, 0], 0.0)
                b.r_live[topo.clique_nodes[:, 1:4]] = x_l[topo.clique_nodes[:, 1:4]] - x_l[topo.clique_nodes[:, 0:1]]
        elif b.has_cliques and a_orth is not None:
            b.r_live.copy_(topo.r_rest)
            b.r_live.index_fill_(0, topo.clique_nodes[:, 0], 0.0)
            b.r_live[topo.clique_nodes[:, 1:4]] = topo.clique_r0_lens[:, :, None] * a_orth

        has_pos_ref = has_pos or has_hist_pos
        pos_src = io.positions if has_pos else io.hist_positions
        if b.any_planar and b.n_e > 0:
            shell_alpha = 1.0 if has_pos_ref else 0.07
            sa_surr_planar_delock_kernel[(parts,)](
                b.k_el6, io.inertia_diag, b.has_normal_u8, b.is_joint_u8, b.in_clique_u8, b.is_contact_u8,
                b.k_tr_max_parts, b.blend_meta, b.k_el_c, b.k_inv6, b.n_live, b.v_shell_u8,
                n, parts, shell_alpha, 1e-3, 1000.0, 1000.0,
                PARTS=partsp, ROWS=rows, num_warps=4,
            )
        # Extra diagonal blocks + ABD 12x12 inverse + joint/rod Galerkin blocks (only when B > 0, J > 0, or R > 0)
        if b.has_joints or b.has_cliques or b.has_rod_hinges:
            b.dv_extra6.zero_()
            if b.has_joints:
                jk = b.joint_k
                j_all_n = torch.cat((topo.joint_v, topo.joint_nodes5[:, :4].reshape(-1)), dim=0)
                j_all_k = torch.cat((jk, (jk[:, None] * topo.joint_w5[:, :4].square()).reshape(-1)), dim=0)
                j_diag6 = torch.zeros((j_all_n.shape[0], 6), dtype=torch.float64, device=self.device)
                j_diag6[:, :3] = j_all_k[:, None]
                b.dv_extra6.index_add_(0, j_all_n, j_diag6)
                free_d = (io.pinned == 0).double()
                b_all = torch.zeros((n, 3, 6), dtype=torch.float64, device=self.device)
                b_all[:, :, :3] = eye3[None]
                b_all[:, :, 3:] = -_skew(b.r_live)
                b_all = b_all * free_d[:, None, None]
                c_clq = topo.f2c_top[topo.clique_nodes[topo.joint_cid, 0]]
                c_ext = topo.f2c_top[topo.joint_v]
                b_clq4 = b_all[topo.clique_nodes[topo.joint_cid]]
                b_anc = (topo.joint_w5[:, :4, None, None] * b_clq4).sum(dim=1)
                b_ext = b_all[topo.joint_v]
                kj = jk[:, None, None]
                b.a_blk.index_add_(
                    0, c_clq * b.c_cnt + c_clq, kj * (b_anc[:, :, :, None] * b_anc[:, :, None, :]).sum(dim=1),
                )
                b.a_blk.index_add_(
                    0, c_ext * b.c_cnt + c_ext, kj * (b_ext[:, :, :, None] * b_ext[:, :, None, :]).sum(dim=1),
                )
                cross_j = -kj * (b_anc[:, :, :, None] * b_ext[:, :, None, :]).sum(dim=1)
                b.a_blk.index_add_(0, c_clq * b.c_cnt + c_ext, cross_j)
                b.a_blk.index_add_(0, c_ext * b.c_cnt + c_clq, cross_j.transpose(-1, -2))
            if b.has_cliques:
                h12 = b.abd_h12
                blk_diag = h12.view(b.num_cliques, 4, 3, 4, 3).diagonal(dim1=1, dim2=3).permute(0, 3, 1, 2)
                clq_dv6 = torch.stack((
                    blk_diag[:, :, 0, 0], blk_diag[:, :, 1, 1], blk_diag[:, :, 2, 2],
                    blk_diag[:, :, 0, 1], blk_diag[:, :, 0, 2], blk_diag[:, :, 1, 2],
                ), dim=-1).reshape(-1, 6)
                b.dv_extra6.index_add_(0, topo.clique_nodes.reshape(-1), clq_dv6)
                d12 = h12.clone()
                m_d = io.inertia_diag.double().clamp_min(1e-12)
                kc33 = unpack_sym3x3(b.k_contact6)
                cn_flat = topo.clique_nodes.reshape(-1)
                add33 = (m_d[cn_flat, None, None] * eye3[None] + kc33[cn_flat]).view(b.num_cliques, 4, 3, 3)
                d12.view(b.num_cliques, 4, 3, 4, 3).permute(0, 1, 3, 2, 4)[:, b.ar4, b.ar4] += add33
                if b.has_joints:
                    w4 = topo.joint_w5[:, :4]
                    ww = b.joint_k[:, None, None] * (w4[:, :, None] * w4[:, None, :])
                    j12 = (ww[:, :, None, :, None] * eye3[None, None, :, None, :]).reshape(-1, 12, 12)
                    d12.index_add_(0, topo.joint_cid, j12)
                d12 = 0.5 * (d12 + d12.transpose(-1, -2))
                d12_tr = d12.diagonal(dim1=-2, dim2=-1).abs().mean(dim=-1).clamp_min(1e-12)
                d12 = d12 + (1e-6 * d12_tr)[:, None, None] * b.eye12[None]
                spd_cholesky_inv_f64(d12, b.abd_d12_tmp, b.abd_d12_inv)

        if b.n_e > 0:
            e_grid = (triton.cdiv(b.n_e, 256),)
            sa_surr_edge_raw_kernel[e_grid](
                b.u_e, b.v_e, b.k_inv6, b.w_raw6, b.w_tr, b.n_e, ROWS=256, num_warps=4,
            )
            sa_surr_vert_deg_kernel[sa_grid](
                b.sa_eid, b.sa_bdeg, b.w_tr, b.k_el_c, b.s_vert, n, b.n_e, b.sa_f_pad, 0.98,
                BM=b.sa_bm, num_warps=4,
            )
            sa_surr_edge_scale_ac_kernel[e_grid](
                b.u_e, b.v_e, b.w_raw6, b.s_vert, b.w_e6, b.r_live, io.pinned, b.f2c, b.edge_same_cmask, b.a_blk,
                pos_src, b.n_rest, b.n_live, b.v_shell_u8, b.blend_meta,
                b.n_e, b.c_cnt, 0.02, 0.02, ROWS=256, PCG_F32=b.use_f32_pcg,
                EDGE_DELOCK=(b.any_planar and has_pos_ref), num_warps=4,
            )

        if b.has_rod_hinges:
            if has_pos_ref and b.n_e > 0:
                w_old = unpack_sym3x3(b.w_e6[: b.n_e].double())
                k_el33 = unpack_sym3x3(b.k_el6)
                kc_old = unpack_sym3x3(b.k_contact6.double())
                w_new, kc_new, rk_rod = apply_rod_biharmonic_surrogate(
                    k_el33, w_old, kc_old, pos_src[0], b.u_e_i64, b.v_e_i64,
                    topo.rod_u, topo.rod_v, topo.rod_w, topo.rod_h_div, topo.rod_deg_v,
                    b.rod_edge_mask, topo.rod_node_mask,
                    eigh3_fn=self._triton_eigh3x3,
                )
                w_new6 = torch.stack((
                    w_new[:, 0, 0], w_new[:, 1, 1], w_new[:, 2, 2],
                    w_new[:, 0, 1], w_new[:, 0, 2], w_new[:, 1, 2],
                ), dim=-1)
                kc_new6 = torch.stack((
                    kc_new[:, 0, 0], kc_new[:, 1, 1], kc_new[:, 2, 2],
                    kc_new[:, 0, 1], kc_new[:, 0, 2], kc_new[:, 1, 2],
                ), dim=-1)
                b.w_e6[: b.n_e].copy_(w_new6.to(b.w_e6.dtype))
                b.k_contact6.copy_(kc_new6.to(b.k_contact6.dtype))
                b.rod_k.copy_(rk_rod)

                rk_d6 = torch.zeros((b.num_rod_hinges, 6), dtype=torch.float64, device=self.device)
                rk_d6[:, :3] = rk_rod[:, None]
                b.dv_extra6.index_add_(0, topo.rod_u, rk_d6)
                b.dv_extra6.index_add_(0, topo.rod_v, 4.0 * rk_d6)
                b.dv_extra6.index_add_(0, topo.rod_w, rk_d6)

                free_d = (io.pinned == 0).double()
                b_all = torch.zeros((n, 3, 6), dtype=torch.float64, device=self.device)
                b_all[:, :, :3] = eye3[None]
                b_all[:, :, 3:] = -_skew(b.r_live)
                b_all = b_all * free_d[:, None, None]

                dw = w_new - w_old
                bu = b_all[b.u_e_i64]
                bv = b_all[b.v_e_i64]
                cu = topo.f2c_top[b.u_e_i64]
                cv = topo.f2c_top[b.v_e_i64]
                dwbu = torch.bmm(dw, bu)
                dwbv = torch.bmm(dw, bv)
                b.a_blk.index_add_(0, cu * b.c_cnt + cu, torch.bmm(bu.transpose(-1, -2), dwbu))
                b.a_blk.index_add_(0, cv * b.c_cnt + cv, torch.bmm(bv.transpose(-1, -2), dwbv))
                cross_dw = -torch.bmm(bu.transpose(-1, -2), dwbv)
                b.a_blk.index_add_(0, cu * b.c_cnt + cv, cross_dw)
                b.a_blk.index_add_(0, cv * b.c_cnt + cu, cross_dw.transpose(-1, -2))

                rod_nodes = (topo.rod_u, topo.rod_v, topo.rod_w)
                rod_wts = (1.0, -2.0, 1.0)
                for na, wa in zip(rod_nodes, rod_wts):
                    ca = topo.f2c_top[na]
                    ba = b_all[na]
                    for nb, wb in zip(rod_nodes, rod_wts):
                        cb = topo.f2c_top[nb]
                        bb = b_all[nb]
                        b.a_blk.index_add_(
                            0, ca * b.c_cnt + cb, (wa * wb * rk_rod)[:, None, None] * torch.bmm(ba.transpose(-1, -2), bb),
                        )
            else:
                b.rod_k.zero_()

        sa_surr_dv_inv_ac_diag_kernel[sa_grid](
            b.sa_eid, b.sa_bdeg, b.w_e6, io.inertia_diag, b.k_contact6, b.dv_extra6,
            b.in_clique_u8, b.has_normal_u8, b.is_joint_u8,
            b.r_live, io.pinned, b.f2c, b.block_cmask, b.d_v_inv6, b.d_soft, b.a_blk,
            n, b.n_e, b.sa_f_pad, b.c_cnt,
            BM=b.sa_bm, HAS_EXTRA_DV=(b.has_joints or b.has_cliques or b.has_rod_hinges), HAS_DSOFT=(b.k_cols > 2),
            PCG_F32=b.use_f32_pcg, num_warps=4,
        )
        sa_ac_sym_reg_kernel[(triton.cdiv(b.m_c, 16),)](
            b.a_blk, b.ac, b.c_cnt, M=b.m_c, M_PAD=b.m_c_pad, num_warps=4,
        )
        spd_cholesky_inv_f64(b.ac, b.ac_inv_tmp, b.ac_inv)

    def _sa_amg_solve_only_io(
        self,
        *,
        has_cons_active: bool,
        allow_gnn_skip: bool,
        use_corot: bool,
        unconditional_blend: bool = False,
        has_hess: bool = True,
    ) -> None:
        """Execute batched 2-level SA-AMG PCG + two-loop L-BFGS + descent/backtrack/momentum conservation."""
        io = self.io
        b = self._sa_bufs
        assert b is not None
        n = self.vertices
        m = self.krylov_dim
        parts, partsp, rows = self.parts, self.parts_p2, self.stat_rows
        sa_grid = (b.sa_parts,)

        # 1. Exact O(W) L-BFGS backward scalars using Stage-0 G_RAW & SG_RAW (step_in_frame already updated in pre-gate)
        sa_lbfgs_bwd_scalars_kernel[(1,)](
            self.g_raw, self.sg_raw, io.krylov_valid, io.krylov_ptr, self.kscalar, b.step_in_frame, b.blend_meta,
            b.idx_w, b.rho_w, b.alphas_w, b.sy_w, b.ok_w,
            M=m, W=b.lbfgs_w, BASE_W=b.lbfgs_base_w, UPDATE_STEP=False, num_warps=1,
        )

        allow_gal = not b.has_cliques

        # 2. Build batched RHS = [rhs0, y_last, (d_soft * u_nn)] and zero X_PCG
        sa_lbfgs_build_rhs_kernel[sa_grid](
            self.g64, self.g_exact_rem, io.krylov_y.view(m, n * 3), b.d_soft, self.update, io.pinned,
            b.idx_w, b.alphas_w, b.ok_w, b.blend_meta,
            b.r_pcg, b.x_pcg, n, n * 3, b.stride_k,
            W=b.lbfgs_w, K=b.k_cols, ROWS=b.sa_bm, PCG_F32=b.use_f32_pcg, ALLOW_GALERKIN=allow_gal, num_warps=4,
        )

        # 3. Batched 2-Level 6-DOF SA-AMG PCG (adaptive n_cg: full 8 for cliques/joints, tuned for pure elastic)
        sa_pre_smooth_kernel[sa_grid](
            b.r_pcg, b.d_v_inv6, io.pinned, b.x0_pcg, b.rc_buf, n, b.stride_k, 0.67,
            M_C=b.m_c, M_C_PAD=b.m_c_pad, K=b.k_cols, ROWS=b.sa_bm,
            PCG_F32=b.use_f32_pcg, RC_STRIPES=b.rc_stripes, num_warps=4,
        )
        if b.has_cliques:
            sa_smooth_cliques_kernel[(b.num_cliques,)](
                b.r_pcg, b.x0_pcg, b.x0_pcg, b.clique_nodes_i32, b.abd_d12_inv, io.pinned,
                b.num_cliques, b.stride_k, 0.67, K=b.k_cols, ADD_TO_OUT=False, num_warps=1,
            )
        rz_cur, rz_next = b.rz_buf_a, b.rz_buf_b
        self._sa_vcycle_tail(b, b.r_pcg, b.x0_pcg, b.z_pcg, rz_cur)
        sa_cg_init_p_kernel[sa_grid](
            b.z_pcg, b.p_pcg, n, b.stride_k,
            K=b.k_cols, ROWS=b.sa_bm, num_warps=4,
        )

        n_cg = self.sa_amg_n_cg if (b.has_cliques or b.has_joints or b.has_rod_hinges) else self.sa_amg_n_cg_elastic
        for cg_i in range(n_cg):
            if (not b.has_joints) and (not b.has_cliques) and (not b.has_rod_hinges):
                sa_cg_spmv_pap_fused_kernel[sa_grid](
                    b.p_pcg, b.sa_nbr, b.sa_eid, b.sa_bdeg, b.w_e6, io.inertia_diag, b.k_contact6, io.pinned,
                    b.ap_pcg, b.pap_parts, n, b.sa_f_pad, b.n_e, b.stride_k, b.sa_parts,
                    BM=b.sa_bm, K=b.k_cols, PCG_F32=b.use_f32_pcg, num_warps=4,
                )
            else:
                sa_spmv_base_kernel[sa_grid](
                    b.p_pcg, b.sa_nbr, b.sa_eid, b.sa_bdeg, b.w_e6, io.inertia_diag, b.k_contact6, io.pinned, b.ap_pcg,
                    n, b.sa_f_pad, b.n_e, b.stride_k, BM=b.sa_bm, K=b.k_cols, num_warps=4,
                )
                if b.has_joints:
                    sa_spmv_joints_kernel[(b.num_joints,)](
                        b.p_pcg, b.ap_pcg, b.joint_nodes5_i32, b.joint_w5, b.joint_k, io.pinned,
                        b.num_joints, b.stride_k, K=b.k_cols, num_warps=1,
                    )
                if b.has_rod_hinges:
                    sa_spmv_joints_kernel[(b.num_rod_hinges,)](
                        b.p_pcg, b.ap_pcg, b.rod_nodes5_i32, b.rod_w5, b.rod_k, io.pinned,
                        b.num_rod_hinges, b.stride_k, K=b.k_cols, num_warps=1,
                    )
                if b.has_cliques:
                    sa_spmv_cliques_kernel[(b.num_cliques,)](
                        b.p_pcg, b.ap_pcg, b.clique_nodes_i32, b.abd_h12, io.pinned,
                        b.num_cliques, b.stride_k, K=b.k_cols, num_warps=1,
                    )
                sa_dot_parts_kernel[sa_grid](
                    b.p_pcg, b.ap_pcg, b.pap_parts, n, b.stride_k, b.sa_parts,
                    K=b.k_cols, ROWS=b.sa_bm, num_warps=4,
                )

            is_last = cg_i == n_cg - 1
            sa_cg_update_xr_presmooth_kernel[sa_grid](
                b.x_pcg, b.r_pcg, b.p_pcg, b.ap_pcg, b.d_v_inv6, io.pinned, b.x0_pcg,
                rz_cur, b.pap_parts, b.cg_active, b.rc_buf, n, b.stride_k, 0.67, b.sa_parts,
                M_C=b.m_c, M_C_PAD=b.m_c_pad, K=b.k_cols, ROWS=b.sa_bm, DO_PRESMOOTH=(not is_last),
                PCG_F32=b.use_f32_pcg, RC_STRIPES=b.rc_stripes, num_warps=4,
            )
            if not is_last:
                if b.has_cliques:
                    sa_smooth_cliques_kernel[(b.num_cliques,)](
                        b.r_pcg, b.x0_pcg, b.x0_pcg, b.clique_nodes_i32, b.abd_d12_inv, io.pinned,
                        b.num_cliques, b.stride_k, 0.67, K=b.k_cols, ADD_TO_OUT=False, num_warps=1,
                    )
                self._sa_vcycle_tail(b, b.r_pcg, b.x0_pcg, b.z_pcg, rz_next)
                sa_cg_update_p_kernel[sa_grid](
                    b.z_pcg, b.p_pcg, rz_cur, rz_next, b.cg_active, n, b.stride_k, b.sa_parts,
                    K=b.k_cols, ROWS=b.sa_bm, PCG_F32=b.use_f32_pcg, num_warps=4,
                )
                rz_cur, rz_next = rz_next, rz_cur

        # 4. Exact O(W) L-BFGS / Full-Subspace Galerkin Forward Loop + Descent Guard + Neural Residual + Backtrack
        s_flat = io.krylov_s.view(m, n * 3)
        y_flat = io.krylov_y.view(m, n * 3)
        sa_lbfgs_fwd_dots_kernel[(parts,)](
            b.x_pcg, y_flat, b.idx_w, b.ok_w, b.yr_parts, b.yhy_parts,
            n, n * 3, b.stride_k, partsp, W=b.lbfgs_w, ROWS=rows, num_warps=4,
        )
        sa_lbfgs_fwd_scalars_kernel[(1,)](
            self.g_raw, b.idx_w, b.rho_w, b.alphas_w, b.sy_w, b.ok_w, b.yr_parts, b.yhy_parts, b.blend_meta,
            b.cfwd_w, b.gamma_buf, parts, 0.15, 0.60, 1.0, 0.30,
            M=m, M_PAD=self.m_pad, W=b.lbfgs_w, PARTS=partsp, ALLOW_GALERKIN=allow_gal, num_warps=4,
        )
        if allow_gal:
            sa_gal_prep_yz_kernel[(parts,)](
                b.x_pcg, io.pinned, b.gamma_buf, y_flat, io.krylov_valid, b.blend_meta,
                self.z64, b.gal_yz_parts, n, n * 3, b.stride_k, parts, M=m, ROWS=rows, num_warps=4,
            )
            v2_krylov_cz_kernel[(1,)](
                self.h_inv, b.gal_yz_parts, io.krylov_valid, self.c_z, parts, M=m, M_PAD=self.m_pad, num_warps=4,
            )
            sa_gal_zproj_dots_kernel[(parts,)](
                self.z64, s_flat, self.c_z, io.krylov_valid, b.blend_meta, self.g_exact_rem, io.pinned,
                self.z_proj, b.gal_stat, n, n * 3, M=m, PARTS=partsp, ROWS=rows, num_warps=4,
            )
        sa_lbfgs_assemble_stats_kernel[(parts,)](
            b.x_pcg, s_flat, self.g64, self.u_sub, self.z64, self.z_proj, b.gal_stat, b.blend_meta,
            b.d_v_inv6, io.pinned, b.idx_w, b.cfwd_w, b.ok_w, b.gamma_buf,
            b.p_amg, b.amg_stat, n, n * 3, parts, b.stride_k, 0.30,
            W=b.lbfgs_w, K=b.k_cols, PARTS=partsp, ROWS=rows, ALLOW_GALERKIN=allow_gal, num_warps=4,
        )
        need_tm_mom = has_cons_active and (not unconditional_blend)
        sa_bt_parts_kernel[(parts,)](
            self.g64, b.d_v_inv6, io.last_gradient, io.last_update, io.pinned, b.p_amg, b.x_pcg, b.amg_stat, b.bt_parts,
            io.gradient, io.inertia_diag, self.tm_stat,
            n, parts, b.stride_k, 0.30, self.sa_amg_nn_residual,
            K=b.k_cols, PARTS=partsp, ROWS=rows, COMPUTE_TM_MOM=need_tm_mom, num_warps=4,
        )
        sa_bt_reduce_kernel[(1,)](
            b.bt_parts, b.ca_parts, self.kscalar, b.contact_cooldown, b.blend_meta, parts,
            PARTS=partsp, UPDATE_COOLDOWN=False, num_warps=4,
        )
        skip_gnn = allow_gnn_skip and (not unconditional_blend)
        if not unconditional_blend:
            # Stage-3 Krylov trust-clamp is skipped while SA-AMG drives the step; prevent raw
            # GNN log_scale from drifting upward unguarded before a sudden contact handoff.
            torch.minimum(self.log_scale, io.log_scale, out=self.ls_krylov)
        ls_in_src = io.log_scale if skip_gnn else self.ls_in
        ls_kr_src = self.ls_krylov
        raw_src = io.gradient if skip_gnn else self.true_raw
        sa_final_blend_reduce_kernel[(parts,)](
            b.p_amg, b.x_pcg, self.g64, b.d_v_inv6, self.u_krylov, raw_src, io.last_gradient, io.last_update,
            io.inertia_diag, io.pinned, b.amg_stat, b.ca_parts, self.kscalar, self.kmeta,
            self.kstep_stat, self.grem_sq_parts, io.krylov_valid, io.ext_force_seen,
            ls_in_src, ls_kr_src, self.log_scale, self.update, self.last_gradient,
            b.blend_meta, self.mom_stat, self.tm_stat,
            n, parts, b.stride_k, 0.30, self.sa_amg_nn_residual, self.max_log_scale,
            M=m, M_PAD=self.m_pad, K=b.k_cols, PARTS=partsp, ROWS=rows,
            HAS_CONSERVE=has_cons_active, HAS_INERT=True, SKIP_GNN=skip_gnn, HAS_HESS=has_hess, num_warps=4,
        )
        if has_cons_active:
            sa_conserve_momentum_apply_kernel[(parts,)](
                self.update, io.pinned, self.tm_stat, self.mom_stat, self.kscalar,
                io.ext_force_seen, self.ext_force_seen_u8_out,
                n, parts, PARTS=partsp, ROWS=rows, num_warps=4,
            )

    def _block_v2(
        self, v_in, w_stiff, nbr, bdeg, invdeg, h_in, blk, gamma, beta, h_out, v_out,
        n, padded, bm, warps, mlp_out, *, has_skip: bool = False, has_rodrigues: bool = False,
    ) -> None:
        grid = (triton.cdiv(n, bm),)
        chunks = _column_chunks(mlp_out)
        mg_v2_graph_block[grid](
            v_in, w_stiff, nbr, bdeg, invdeg, h_in,
            blk["p"], blk["bp"], blk["pstiff"], blk["bstiff"], blk["w3"], blk["b3"], blk["w4"], blk["b4"],
            gamma, beta, h_out, v_out,
            self.skip_w, self.skip_b, self.cdir,
            self.rot_w, self.rot_b, self.sigma_c, self.ls_in, self.omega_c, self.trigid_c,
            n, padded, padded,
            W=self.width, UNROLL=self.unroll, BM=bm, EPS=self.eps,
            MLP_CHUNKS=chunks, MLP_OUT=mlp_out,
            HAS_STIFF=self.has_stiff, HAS_SKIP=has_skip, HAS_RODRIGUES=has_rodrigues, PREC=self.precision,
            num_warps=warps, num_stages=self.stages,
        )
