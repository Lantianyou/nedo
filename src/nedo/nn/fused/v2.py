"""Fused Triton + transparent CUDA-Graph replay engine for full NeDO V2 MultigridOptimizer."""
from __future__ import annotations

import math
from types import SimpleNamespace

import torch
import triton

from ...state import History
from ..features import HESS_FRAME_DIM, INTERFACE_DIM, REGIME_DIM, SECANT_DIM
from ..multigrid import FILM_HIDDEN, SpectralFiLM, _round_robin_pairs
from .common import build_padded_soa_table, pack_bias, pack_graph_block, pack_norm, pack_weight
from .jacobi import jacobi_eigh_triton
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
    v2_krylov_combine_reduce_kernel,
    v2_krylov_cz_kernel,
    v2_krylov_decide_kernel,
    v2_krylov_hinv_cnewt_kernel,
    v2_krylov_prep_z_kernel,
    v2_krylov_ring_update_kernel,
    v2_krylov_stats_kernel,
    v2_krylov_step_reduce_kernel,
    v2_krylov_step_scale_kernel,
    v2_krylov_trim_hsub_kernel,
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


def has_v2_features(network) -> bool:
    """True when ``network`` enables any NeDO V2 extension beyond the classic Foundation V2 kernel set."""
    return (
        bool(getattr(network, "secant_momentum", False))
        or bool(getattr(network, "hessian_frame", False))
        or bool(getattr(network, "stiff_msg", False))
        or bool(getattr(network, "rodrigues_coarse", False))
        or bool(getattr(network, "monotone_guard", False))
        or bool(getattr(network, "coarse_local_scale", False))
        or bool(getattr(network, "conserve_momentum", False))
        or bool(getattr(network, "geom_features", False))
        or bool(getattr(network, "jacobi_smoother", False))
        or bool(getattr(network, "zero_dir_bias", False))
        or int(getattr(network, "krylov_dim", 0)) > 0
        or bool(getattr(network, "krylov_pre_residual", False))
        or bool(getattr(network, "krylov_res_encoder", False))
    )


def supports_v2(network, graph=None) -> bool:
    """Check whether a NeDO V2 ``MultigridOptimizer`` is supported by the fused V2 Triton + CUDA-Graph engine."""
    if bool(getattr(network, "equivariant_vec", False)):
        return False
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
    jacobi_smoother = bool(getattr(network, "jacobi_smoother", False))
    krylov_dim = int(getattr(network, "krylov_dim", 0))
    krylov_res_encoder = bool(getattr(network, "krylov_res_encoder", False))
    if krylov_dim < 0 or krylov_dim == 1 or krylov_dim > 64:
        return False
    cond_dim = REGIME_DIM + (INTERFACE_DIM if interface_features else 0)
    hessian_features = getattr(network, "hessian_features", "none")
    film = getattr(network, "film", None)
    latent_head = getattr(network, "latent_head", None)
    coarse_head = getattr(network, "coarse_update_head", None)
    film_ok = film is None or (
        isinstance(film, SpectralFiLM)
        and film.cond_dim == cond_dim
        and film.width == width
        and film.hidden == FILM_HIDDEN
        and film.first.in_features == cond_dim
        and film.first.out_features == FILM_HIDDEN
        and film.last.in_features == FILM_HIDDEN
        and film.last.out_features == 2 * width
    )
    expected_in = (
        21
        + (9 if hessian_features != "none" else 0)
        + (INTERFACE_DIM if interface_features else 0)
        + (SECANT_DIM if secant_momentum else 0)
        + (HESS_FRAME_DIM if hessian_frame else 0)
        + LATENT_DIM
    )
    try:
        block0 = blocks[0]
        all_blocks = [block0, coarse_block] + ([post_block] if post_block is not None else [])
        norms = [
            block0.norm1, block0.norm2, network.restrict_norm, coarse_block.norm1, coarse_block.norm2,
            network.coarse_out_norm, network.output_norm,
        ]
        if post_block is not None:
            norms += [post_block.norm1, post_block.norm2]
        silu_ok = all(
            isinstance(m, torch.nn.SiLU)
            for m in (network.input_encoder[1], network.direction_head[1], network.scale_head[1])
        )
        gelu_ok = all(
            isinstance(m.mlp[1], torch.nn.GELU) and getattr(m.mlp[1], "approximate", "none") == "none"
            for m in all_blocks
        )
        stiff_ok = all(
            (m.stiff_proj is not None and m.stiff_proj.in_features == width and m.stiff_proj.out_features == width)
            if stiff_msg
            else m.stiff_proj is None
            for m in all_blocks
        )
        mom_head = getattr(network, "momentum_head", None)
        mom_ok = (mom_head is not None and mom_head.in_features == width and mom_head.out_features == 1) if secant_momentum else mom_head is None
        jac_head = getattr(network, "jacobi_head", None)
        jac_ok = (jac_head is not None and jac_head.in_features == width and jac_head.out_features == 1) if jacobi_smoother else jac_head is None
        rot_head = getattr(network, "coarse_rot_head", None)
        tq_proj = getattr(network, "restrict_torque_proj", None)
        rot_ok = (
            (
                rot_head is not None and rot_head.in_features == width and rot_head.out_features == 7
                and tq_proj is not None and tq_proj.in_features == 6 and tq_proj.out_features == width
            )
            if (rodrigues_coarse or geom_features)
            else (rot_head is None and tq_proj is None)
        )
        g_enc = getattr(network, "geom_enc_proj", None)
        g_post = getattr(network, "geom_post_proj", None)
        geom_ok = (
            (
                g_enc is not None and g_enc.in_features == 4 and g_enc.out_features == width
                and g_post is not None and g_post.in_features == 4 and g_post.out_features == width
            )
            if geom_features
            else (g_enc is None and g_post is None)
        )
        kr_enc = getattr(network, "krylov_res_enc_proj", None)
        kr_tq = getattr(network, "krylov_res_torque_proj", None)
        kr_ok = (
            (
                kr_enc is not None and kr_enc.in_features == 6 and kr_enc.out_features == width
                and kr_tq is not None and kr_tq.in_features == 6 and kr_tq.out_features == width
            )
            if krylov_res_encoder
            else (kr_enc is None and kr_tq is None)
        )
        ok = (
            width in WIDTHS
            and getattr(network, "depth", 0) == 1
            and blocks is not None
            and len(blocks) == 1
            and block0.projection.in_features == width
            and block0.projection.out_features == width
            and block0.mlp[0].in_features == width
            and block0.mlp[0].out_features == 4 * width
            and block0.mlp[2].in_features == 4 * width
            and block0.mlp[2].out_features == width
            and getattr(network, "multigrid", False)
            and coarse_block is not None
            and int(getattr(network, "coarse_depth", 0)) >= 1
            and coarse_block.projection.in_features == width
            and coarse_block.mlp[0].out_features == 2 * width
            and coarse_block.mlp[2].in_features == 2 * width
            and (
                not post_smooth
                or (
                    post_block is not None
                    and post_block.projection.in_features == width
                    and post_block.mlp[0].out_features == 2 * width
                    and post_block.mlp[2].in_features == 2 * width
                )
            )
            and (post_smooth or post_block is None)
            and getattr(network, "per_vertex_scale", False)
            and getattr(network, "local_features", False)
            and int(getattr(network, "latent_dim", 0)) == LATENT_DIM
            and latent_head is not None
            and latent_head.in_features == width
            and latent_head.out_features == 2 * LATENT_DIM
            and hessian_features in HESSIAN_MODES
            and (not interface_features or hessian_features != "none")
            and (not hessian_frame or hessian_features != "none")
            and (not stiff_msg or hessian_features != "none")
            and (not jacobi_smoother or hessian_features != "none")
            and film_ok
            and stiff_ok
            and mom_ok
            and jac_ok
            and rot_ok
            and geom_ok
            and kr_ok
            and getattr(network, "step_anchor", "none") == "none"
            and network.input_encoder[0].in_features == expected_in
            and network.input_encoder[0].out_features == width
            and network.input_encoder[2].in_features == width
            and network.input_encoder[2].out_features == width
            and network.direction_head[0].in_features == width
            and network.direction_head[-1].out_features == 6
            and network.scale_head[-1].out_features == 3
            and (
                (coarse_head is not None and coarse_head.in_features == width and coarse_head.out_features == 3)
                if coarse_skip
                else coarse_head is None
            )
            and network.restrict_proj.in_features == width
            and network.restrict_proj.out_features == width
            and network.prolong_proj.in_features == width
            and network.prolong_proj.out_features == width
            and len({float(norm.eps) for norm in norms}) == 1
            and math.isfinite(float(getattr(network, "offset_min", -5.0)))
            and math.isfinite(float(getattr(network, "offset_max", 1.0)))
            and float(getattr(network, "offset_max", 1.0)) > float(getattr(network, "offset_min", -5.0))
            and silu_ok
            and gelu_ok
        )
    except (AttributeError, TypeError, IndexError):
        return False
    if not ok:
        return False
    if graph is not None:
        if (
            getattr(graph, "coarse", None) is None
            or getattr(graph, "fine_to_coarse", None) is None
            or getattr(graph, "restrict_members", None) is None
            or getattr(graph, "restrict_row_ptr", None) is None
        ):
            return False
        if graph.row_ptr.device.type != "cuda":
            return False
        if len(graph.row_ptr) - 1 < 1 or len(graph.coarse.row_ptr) - 1 < 1:
            return False
        if len(graph.fine_to_coarse) != len(graph.row_ptr) - 1:
            return False
    return True


class FusedMultigridV2Engine:
    """Fused Triton + transparent CUDA-Graph replay engine for full NeDO V2 networks."""

    def __init__(
        self,
        network,
        graph,
        device: torch.device,
        *,
        dtype: torch.dtype = torch.float16,
        block: tuple[int, int] | None = None,
        coarse_block: tuple[int, int] | None = None,
        encode_block: tuple[int, int] | None = None,
        stages: int = 1,
        gather_unroll: int = 8,
    ) -> None:
        self.network = network
        self.graph = graph
        self.device = device
        self.dtype = dtype
        self.width = int(network.width)
        self.vertices = len(graph.row_ptr) - 1
        self.coarse_vertices = len(graph.coarse.row_ptr) - 1
        self.coarse_depth = int(network.coarse_depth)
        self.coarse_skip = bool(network.coarse_skip)
        self.coarse_local_scale = bool(getattr(network, "coarse_local_scale", False))
        self.post_smooth = bool(network.post_smooth)
        self.hmode = HESSIAN_MODES[network.hessian_features]
        self.has_iface = bool(network.interface_features)
        self.has_secant = bool(getattr(network, "secant_momentum", False))
        self.has_hframe = bool(getattr(network, "hessian_frame", False))
        self.has_stiff = bool(getattr(network, "stiff_msg", False))
        self.has_rodrigues = bool(getattr(network, "rodrigues_coarse", False))
        self.has_geom = bool(getattr(network, "geom_features", False))
        self.has_jacobi = bool(getattr(network, "jacobi_smoother", False))
        self.has_zero_dir_bias = bool(getattr(network, "zero_dir_bias", False))
        self.has_monotone = bool(getattr(network, "monotone_guard", False))
        self.has_conserve = bool(getattr(network, "conserve_momentum", False))
        self.krylov_dim = int(getattr(network, "krylov_dim", 0))
        self.has_krylov = self.krylov_dim > 0
        self.has_krylov_pre = self.has_krylov and bool(getattr(network, "krylov_pre_residual", False))
        self.has_krylov_res = self.has_krylov and bool(getattr(network, "krylov_res_encoder", False))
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

        # Pre-capture the default graph outside solve_step timers (matches bench_v2 & eval_v2).
        if not torch.cuda.is_current_stream_capturing():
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
            self.jac_w = (
                pack_weight(network.jacobi_head, device, scale=out_norm.weight, out_dtype=torch.float32).squeeze(1).contiguous()
                if self.has_jacobi
                else torch.zeros(w, device=device)
            )
            self.jac_b = (
                pack_bias(network.jacobi_head, device, norm=out_norm)
                if self.has_jacobi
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
            self.jac_w = (
                pack_weight(network.jacobi_head, device, out_dtype=torch.float32).squeeze(1).contiguous()
                if self.has_jacobi
                else torch.zeros(w, device=device)
            )
            self.jac_b = pack_bias(network.jacobi_head, device) if self.has_jacobi else torch.zeros(1, device=device)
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
            self.kstat = torch.zeros(13 * self.parts_p2, dtype=torch.float64, device=device)
            self.kscalar = torch.zeros(8, dtype=torch.float64, device=device)
            self.kmeta = torch.zeros(4, dtype=torch.float64, device=device)
            self.g_raw = torch.zeros(m, m, dtype=torch.float64, device=device)
            self.h_sub = torch.zeros(m, m, dtype=torch.float64, device=device)
            self.h_inv = torch.zeros(m, m, dtype=torch.float64, device=device)
            self.sg_raw = torch.zeros(m, dtype=torch.float64, device=device)
            self.c_newt = torch.zeros(m, dtype=torch.float64, device=device)
            self.u_sub_raw = torch.zeros(n * 3, dtype=torch.float64, device=device)
            self.y_step = torch.zeros(n * 3, dtype=torch.float64, device=device)
            self.kstep_stat = torch.zeros(4 * self.parts_p2, dtype=torch.float64, device=device)
            self.u_sub = torch.zeros(n, 3, dtype=torch.float64, device=device)
            self.g_rem = torch.zeros(n, 3, dtype=torch.float64, device=device)
            self.g_rem_zeroed_f32 = torch.zeros(n, 3, dtype=torch.float32, device=device)
            self.grem_sq_parts = torch.zeros(self.parts_p2, dtype=torch.float64, device=device)
            self.z64 = torch.zeros(n, 3, dtype=torch.float64, device=device)
            self.yz_raw = torch.zeros(m, dtype=torch.float64, device=device)
            self.c_z = torch.zeros(m, dtype=torch.float64, device=device)
            self.z_proj = torch.zeros(n * 3, dtype=torch.float64, device=device)
            self.kcomb_stat = torch.zeros(4 * self.parts_p2, dtype=torch.float64, device=device)
            self.p_raw = torch.zeros(n, 3, dtype=torch.float64, device=device)
            self.pmax_parts = torch.zeros(self.parts_p2, dtype=torch.float64, device=device)
        else:
            self.m_pad = 16
            self.win_w = 0
            self.kscalar = torch.zeros(8, dtype=torch.float64, device=device)
            self.kmeta = torch.zeros(4, dtype=torch.float64, device=device)
            self.g_rem_zeroed_f32 = self._dummy
            self.p_raw = self._dummy
            self.pmax_parts = self._dummy

        self.io = self._make_static_io(float(self.network.initial_scale))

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
        else:
            io.latent.zero_()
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
                io.has_evec.fill_(1)
            else:
                io.has_evec.zero_()

        if self.has_conserve and has_inertia:
            if history.ext_force_seen is not None:
                _stage(io.ext_force_seen, history.ext_force_seen.view(torch.uint8))
            else:
                io.ext_force_seen.zero_()

        if self.has_krylov:
            if (
                history.krylov_s is not None
                and history.krylov_y is not None
                and history.krylov_valid is not None
                and history.krylov_ptr is not None
                and int(history.krylov_s.shape[0]) == self.krylov_dim
            ):
                _stage(io.krylov_s, history.krylov_s)
                _stage(io.krylov_y, history.krylov_y)
                _stage(io.krylov_valid, history.krylov_valid.view(torch.uint8))
                _stage(io.krylov_ptr, history.krylov_ptr)
            else:
                io.krylov_s.zero_()
                io.krylov_y.zero_()
                io.krylov_valid.zero_()
                io.krylov_ptr.zero_()

        if dsts:
            torch._foreach_copy_(dsts, srcs)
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

    def _ensure_auto_graph(self, has_pos: bool, has_hist_pos: bool, has_inertia: bool) -> torch.cuda.CUDAGraph:
        key = (has_pos, has_hist_pos, has_inertia)
        cg = self._auto_graphs.get(key)
        if cg is not None:
            return cg
        with torch.cuda.device(self.device):
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                self._forward_io(has_pos=has_pos, has_hist_pos=has_hist_pos, has_inertia=has_inertia)
            torch.cuda.current_stream(self.device).wait_stream(stream)
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg, stream=stream), torch.cuda.use_mem_pool(self._capture_pool):
                self._forward_io(has_pos=has_pos, has_hist_pos=has_hist_pos, has_inertia=has_inertia)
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
                inv_out=self.inv_g_rms if inv_g_rms is None else inv_g_rms,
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

    def _snapshot_io(self) -> dict[str, torch.Tensor]:
        io = self.io
        names = (
            "gradient", "last_gradient", "last_update", "log_scale", "latent", "pinned",
            "hessian6", "inertia_diag", "positions", "hist_positions",
            "evec_init", "evec_prev", "evec_valid", "has_evec", "ext_force_seen",
            "krylov_s", "krylov_y", "krylov_valid", "krylov_ptr",
        )
        return {k: getattr(io, k).clone() for k in names}

    def _restore_io(self, snap: dict[str, torch.Tensor]) -> None:
        io = self.io
        dsts = [getattr(io, k) for k in snap]
        srcs = list(snap.values())
        torch._foreach_copy_(dsts, srcs)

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
            else:
                io.has_evec.zero_()
            if history.ext_force_seen is not None:
                io.ext_force_seen.copy_(history.ext_force_seen.view(torch.uint8))
            else:
                io.ext_force_seen.zero_()
            if self.has_krylov and history.krylov_s is not None and history.krylov_y is not None:
                io.krylov_s.copy_(history.krylov_s)
                io.krylov_y.copy_(history.krylov_y)
                assert history.krylov_valid is not None and history.krylov_ptr is not None
                io.krylov_valid.copy_(history.krylov_valid.view(torch.uint8))
                io.krylov_ptr.copy_(history.krylov_ptr)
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
        with torch.cuda.device(self.device):
            torch.cuda.synchronize(self.device)
            snap = self._snapshot_io()
            for _ in range(warmup):
                self._run_static()
            torch.cuda.synchronize(self.device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph), torch.cuda.use_mem_pool(self._capture_pool):
                self._run_static()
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
                self.kstat, io.krylov_valid, io.krylov_ptr, self.kscalar, parts,
                M=m, M_PAD=m_pad, PARTS=partsp, HAS_POS=has_pos_pair,
                num_warps=4,
            )
            v2_krylov_ring_update_kernel[(triton.cdiv(n * 3, 512),)](
                self.s64, self.y64, s_flat, y_flat, self.kscalar, n * 3,
                M=m, ROWS=512, num_warps=4,
            )
            # Single cuBLAS DGEMM directly on (M, 3N) @ (3N, M) -> (M, M), zero S_v/Y_v copy!
            torch.mm(s_flat, y_flat.T, out=self.g_raw)
            v2_krylov_trim_hsub_kernel[(1,)](
                self.g_raw, io.krylov_valid, io.krylov_ptr, self.h_sub, self.kmeta,
                M=m, M_PAD=m_pad, WIN_W=self.win_w, num_warps=4,
            )
            eigh_out = jacobi_eigh_triton(self.h_sub, self.p_rounds, self.q_rounds, sweeps=8)
            assert eigh_out is not None
            evals, evecs = eigh_out
            torch.mv(s_flat, self.g64.view(-1), out=self.sg_raw)
            v2_krylov_hinv_cnewt_kernel[(1,)](
                evals, evecs, self.sg_raw, io.krylov_valid, self.kmeta, self.h_inv, self.c_newt,
                M=m, M_PAD=m_pad, num_warps=4,
            )
            torch.mv(s_flat.T, self.c_newt, out=self.u_sub_raw)
            torch.mv(y_flat.T, self.c_newt, out=self.y_step)
            v2_krylov_step_reduce_kernel[(parts,)](
                self.g64, self.u_sub_raw, self.y_step, self.d_inv_sqrt, io.pinned, self.kstep_stat, n,
                ROWS=rows, PARTS=partsp, num_warps=4,
            )
            v2_krylov_step_scale_kernel[(parts,)](
                self.g64, self.u_sub_raw, self.y_step, self.d_inv_sqrt, io.pinned, self.kstep_stat, self.kmeta,
                self.u_sub, self.g_rem, self.g_rem_zeroed_f32, self.grem_sq_parts, n, parts,
                ROWS=rows, PARTS=partsp, num_warps=4,
            )

        # --- Stage 1: Lever Arms (live or float64 corotational 3x3 Jacobi eigh + Kabsch SO(3) SVD) ---
        has_lever_active = self.needs_levers and (has_pos or has_hist_pos)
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
        use_geom = self.has_geom and has_lever_active
        use_rod = self.has_rodrigues and has_lever_active
        use_kr_torque = self.has_krylov_res and has_lever_active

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
            self.mom_w, self.mom_b, self.jac_w, self.jac_b,
            io.latent, io.pinned, self.pool, self.head_out, self.latent, n,
            self.f_padded, self.f_padded, mid, half,
            self.cond, self.w_norm, self.b_norm, self.f1_w, self.f1_b, self.f2_w, self.f2_b,
            self.f1_w2, self.f2_w2,
            W=w, UNROLL=unroll, BM=self.f_block, EPS=eps,
            MLP_CHUNKS=mlp_chunks, MLP_OUT=mlp_out, HAS_BLOCK=has_block,
            HAS_STIFF=self.has_stiff, HAS_SECANT=self.has_secant, HAS_JACOBI=self.has_jacobi,
            PREC=prec, HAS_FILM=self.has_film, COND_DIM=self.cond_dim,
            FILM_PREC=FILM_PRECISION, FILM_MODE=FILM_MODE,
            num_warps=self.f_warps, num_stages=self.stages,
        )
        mg_v2_finish[(triton.cdiv(n, 512),)](
            self.pool, self.head_out, self.ls_in, self.true_raw, self.last_gradient, io.last_update,
            io.pinned, hess, self.sums,
            self.cdir, self.omega_c, self.trigid_c, self.r_phys, self.f2c,
            self.s1, self.bs1, self.s2, self.bs2, self.update, self.log_scale, n, parts, self.max_log_scale,
            W=w, PARTS=partsp, ROWS=512,
            HAS_SKIP=self.coarse_skip, COARSE_LOCAL_SCALE=self.coarse_local_scale,
            HAS_RODRIGUES=use_rod, HAS_SECANT=self.has_secant, HAS_JACOBI=self.has_jacobi,
            num_warps=4,
        )

        # --- Stage 3: Krylov Combine + Trust/Backtrack + Momentum Conservation ---
        if self.has_krylov:
            m = self.krylov_dim
            m_pad = self.m_pad
            s_flat = io.krylov_s.view(m, n * 3)
            y_flat = io.krylov_y.view(m, n * 3)
            v2_krylov_prep_z_kernel[(triton.cdiv(n, 512),)](
                self.update, io.pinned, self.z64, n, ROWS=512, num_warps=4,
            )
            torch.mv(y_flat, self.z64.view(-1), out=self.yz_raw)
            v2_krylov_cz_kernel[(1,)](
                self.h_inv, self.yz_raw, io.krylov_valid, self.c_z, M=m, M_PAD=m_pad, num_warps=4,
            )
            torch.mv(s_flat.T, self.c_z, out=self.z_proj)
            v2_krylov_combine_reduce_kernel[(parts,)](
                self.z64, self.z_proj, self.g_rem, self.d_sqrt, self.kcomb_stat, n,
                ROWS=rows, PARTS=partsp, num_warps=4,
            )
            v2_krylov_combine_pmax_kernel[(parts,)](
                self.z64, self.z_proj, self.u_sub, io.pinned, self.kcomb_stat, self.kstep_stat,
                self.grem_sq_parts, self.kmeta, self.p_raw, self.pmax_parts, n, parts,
                ROWS=rows, PARTS=partsp, num_warps=4,
            )

        has_mono_active = self.has_monotone and (not self.has_krylov)
        has_cons_active = self.has_conserve and has_inertia
        if self.has_krylov or has_mono_active or has_cons_active:
            p_trust = self.pn
            if self.has_krylov_pre and hmode != 0:
                from ...physics.abd.math import solve_sym3x3_blocks

                p_trust = solve_sym3x3_blocks(hess, self.true_raw[0], eps=1e-9, reg_rel=1e-4)
            v2_trust_mom_reduce_kernel[(parts,)](
                self.p_raw, self.pmax_parts, self.update, self.true_raw, io.last_gradient, io.last_update,
                p_trust, inert, io.pinned, self.tm_stat, n, parts,
                ROWS=rows, PARTS=partsp,
                HAS_KRYLOV=self.has_krylov, HAS_MONOTONE=has_mono_active,
                HAS_CONSERVE=has_cons_active, HAS_INERT=has_inertia,
                num_warps=4,
            )
            v2_trust_mom_apply_kernel[(parts,)](
                self.update, self.true_raw, io.last_update, io.pinned, self.ls_in, self.log_scale,
                io.ext_force_seen, self.ext_force_seen_u8_out,
                self.tm_stat, self.kscalar, self.kmeta, n, parts, self.max_log_scale,
                ROWS=rows, PARTS=partsp,
                HAS_KRYLOV=self.has_krylov, HAS_MONOTONE=has_mono_active,
                HAS_CONSERVE=has_cons_active, HAS_INERT=has_inertia, HAS_HESS=(hmode != 0),
                num_warps=4,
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
