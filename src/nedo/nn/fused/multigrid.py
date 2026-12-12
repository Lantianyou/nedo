"""Host runner and CUDA-Graph replay engine for fused Multigrid neural optimizer inference."""
from __future__ import annotations

import math
from types import SimpleNamespace

import torch
import triton

from ... import profile as _prof
from ...state import History
from ..features import INTERFACE_DIM, REGIME_DIM
from ..multigrid import FILM_HIDDEN, SpectralFiLM
from .common import build_padded_soa_table, pack_bias, pack_graph_block, pack_norm, pack_weight
from .kernels import (
    mg_encode,
    mg_finish,
    mg_gather_proj_norm,
    mg_graph_block,
    mg_post_heads,
    mg_reduce_a,
    mg_reduce_b,
)
from .v2 import FusedMultigridV2Engine, has_v2_features, supports_v2

WIDTHS = (64, 96, 128, 192)
LATENT_DIM = 16
# tl.dot precision of the fp32 FiLM MLP ("tf32x3" = 3-pass tensor-core emulation of fp32: near-fp32 accuracy).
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


class FusedMultigridOptimizer:
    """Fused FP16 (or FP32) Triton inference engine with static buffers and CUDA-Graph replay.

    Supports all MultigridOptimizer configurations:
    - ``width`` in ``(64, 96, 128, 192)``, ``depth=1``, ``coarse_depth >= 1``
    - ``hessian_features`` in ``("none", "scalar", "diag3x3")``
    - ``coarse_skip`` True or False, ``post_smooth`` True or False
    - arbitrary finite ``offset_min < offset_max``
    - ``interface_features`` True or False (3 cross-interface channels; needs Hessian features)
    - ``spectral_film`` True or False (per-vertex FiLM on the output hidden state)
    """

    WIDTHS = WIDTHS
    LATENT_DIM = LATENT_DIM

    @staticmethod
    def supports(network, graph=None) -> bool:
        """True when ``network`` (and optional ``graph``) matches a supported Multigrid configuration."""
        width = getattr(network, "width", 0)
        coarse_block = getattr(network, "coarse_block", None)
        post_block = getattr(network, "post_block", None)
        blocks = getattr(network, "blocks", None)
        post_smooth = bool(getattr(network, "post_smooth", True))
        coarse_skip = bool(getattr(network, "coarse_skip", False))
        if bool(getattr(network, "equivariant_vec", False)):
            return False
        if has_v2_features(network):
            return supports_v2(network, graph)
        interface_features = bool(getattr(network, "interface_features", False))
        cond_dim = REGIME_DIM + (INTERFACE_DIM if interface_features else 0)
        hessian_features = getattr(network, "hessian_features", "none")
        film = getattr(network, "film", None)
        latent_head = getattr(network, "latent_head", None)
        coarse_head = getattr(network, "coarse_update_head", None)
        # The eager forward is driven by ``network.film``; the fused engine must mirror exactly that module.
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
        try:
            block0 = blocks[0]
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
                for m in [block0, coarse_block] + ([post_block] if post_block is not None else [])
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
                and film_ok
                and getattr(network, "step_anchor", "none") == "none"
                and network.input_encoder[0].in_features
                == 21 + (9 if hessian_features != "none" else 0) + (INTERFACE_DIM if interface_features else 0) + LATENT_DIM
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

    def __init__(
        self,
        network,
        graph,
        vertices: int | torch.device | str | None = None,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float16,
        block: tuple[int, int] | None = None,
        coarse_block: tuple[int, int] | None = None,
        encode_block: tuple[int, int] | None = None,
        stages: int = 1,
        gather_unroll: int = 8,
    ):
        if vertices is not None:
            if isinstance(vertices, (int, torch.SymInt)):
                if int(vertices) != len(graph.row_ptr) - 1:
                    rows = len(graph.row_ptr) - 1
                    raise ValueError(f"vertices={int(vertices)} does not match the graph ({rows} rows)")
            elif device is None:
                device = vertices
        resolved_device = torch.device(device) if device is not None else graph.row_ptr.device
        if resolved_device.type != "cuda":
            raise ValueError("FusedMultigridOptimizer requires a CUDA device")
        if not self.supports(network):
            raise ValueError("FusedMultigridOptimizer does not support this network configuration")
        if (
            getattr(graph, "coarse", None) is None
            or getattr(graph, "fine_to_coarse", None) is None
            or getattr(graph, "restrict_members", None) is None
            or getattr(graph, "restrict_row_ptr", None) is None
            or len(graph.row_ptr) - 1 < 1
            or len(graph.coarse.row_ptr) - 1 < 1
        ):
            raise ValueError("FusedMultigridOptimizer requires a non-empty coarsened MultigridMeshGraph")
        f2c_min = int(graph.fine_to_coarse.min())
        f2c_max = int(graph.fine_to_coarse.max())
        if f2c_min < 0 or f2c_max >= len(graph.coarse.row_ptr) - 1:
            raise ValueError(f"fine_to_coarse out of range [0, {len(graph.coarse.row_ptr) - 1})")
        if dtype not in (torch.float16, torch.float32):
            raise ValueError(f"dtype must be torch.float16 or torch.float32, got {dtype}")

        self.network = network
        self.graph = graph
        self.device = resolved_device
        self.dtype = dtype
        self.width = int(network.width)
        self.vertices = len(graph.row_ptr) - 1
        self.coarse_vertices = len(graph.coarse.row_ptr) - 1
        self.coarse_depth = int(network.coarse_depth)
        self.coarse_skip = bool(network.coarse_skip)
        self.post_smooth = bool(network.post_smooth)
        self.hessian_features = str(getattr(network, "hessian_features", "none"))
        self.rodrigues_coarse = bool(getattr(network, "rodrigues_coarse", False))
        self.geom_features = bool(getattr(network, "geom_features", False))
        self.krylov_dim = int(getattr(network, "krylov_dim", 0))
        self._v2: FusedMultigridV2Engine | None = None
        if has_v2_features(network):
            self._v2 = FusedMultigridV2Engine(
                network,
                graph,
                resolved_device,
                dtype=dtype,
                block=block,
                coarse_block=coarse_block,
                encode_block=encode_block,
                stages=stages,
                gather_unroll=gather_unroll,
            )
            self.update = self._v2.update
            self.last_gradient = self._v2.last_gradient
            self.log_scale = self._v2.log_scale
            self.latent = self._v2.latent
            self.inv_g_rms = self._v2.inv_g_rms
            self.io = self._v2.io
            return
        self.hmode = HESSIAN_MODES[network.hessian_features]
        self.has_iface = bool(network.interface_features)
        self.film = network.film
        self.has_film = self.film is not None
        # Kernel-facing conditioning width: 0 disables the COND buffer traffic entirely (no FiLM).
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
        g_nbr = graph.neighbors.to(resolved_device)
        g_ptr = graph.row_ptr.to(resolved_device)
        gc_nbr = graph.coarse.neighbors.to(resolved_device)
        gc_ptr = graph.coarse.row_ptr.to(resolved_device)
        gr_mem = graph.restrict_members.to(resolved_device)
        gr_ptr = graph.restrict_row_ptr.to(resolved_device)
        g_f2c = graph.fine_to_coarse.to(resolved_device)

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

        self._pack_weights(network, resolved_device, dtype, w)
        self._allocate_buffers(resolved_device, dtype, n, nc, w, f_padded, c_padded)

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
        self.block0 = pack_graph_block(network.blocks[0], device, dtype)

        self.r_gamma, self.r_beta = pack_norm(network.restrict_norm, device)
        self.r_w = pack_weight(network.restrict_proj, device, out_dtype=dtype)
        self.r_b = pack_bias(network.restrict_proj, device)
        self.c0_gamma, self.c0_beta = pack_norm(network.coarse_block.norm1, device)
        self.coarse_block = pack_graph_block(network.coarse_block, device, dtype)
        self.cout_gamma, self.cout_beta = pack_norm(network.coarse_out_norm, device)
        self.p_w = pack_weight(network.prolong_proj, device, out_dtype=dtype)
        self.p_b = pack_bias(network.prolong_proj, device)
        if network.post_block is not None:
            self.post_gamma, self.post_beta = pack_norm(network.post_block.norm1, device)
            self.post_block = pack_graph_block(network.post_block, device, dtype)
        else:
            self.post_gamma, self.post_beta = torch.ones(w, device=device), torch.zeros(w, device=device)
            self.post_block = None
        if self.coarse_skip:
            self.skip_w = pack_weight(network.coarse_update_head, device, columns=16, out_dtype=dtype)
            self.skip_b = pack_bias(network.coarse_update_head, device, size=16)
        else:
            self.skip_w = torch.zeros(16, dtype=dtype, device=device)
            self.skip_b = torch.zeros(16, device=device)

        out_norm = network.output_norm
        self.d2 = pack_weight(network.direction_head[2], device, columns=16, out_dtype=dtype)
        self.bd2 = pack_bias(network.direction_head[2], device, size=16)
        self.s2 = pack_weight(network.scale_head[2], device, columns=4, rows=w, out_dtype=torch.float32)
        self.bs2 = pack_bias(network.scale_head[2], device, size=4)
        film = self.film
        if film is None:
            # Fold the output_norm affine into the three consumers (heads read the un-affined normalized state).
            self.d1 = pack_weight(network.direction_head[0], device, scale=out_norm.weight, out_dtype=dtype)
            self.bd1 = pack_bias(network.direction_head[0], device, norm=out_norm)
            self.lat_w = pack_weight(network.latent_head, device, columns=32, scale=out_norm.weight, out_dtype=dtype)
            self.lat_b = pack_bias(network.latent_head, device, size=32, norm=out_norm)
            self.s1 = pack_weight(
                network.scale_head[0], device, columns=w, rows=w, scale=out_norm.weight, out_dtype=torch.float32,
            )
            self.bs1 = pack_bias(network.scale_head[0], device, size=w, norm=out_norm)
            self.w_norm, self.b_norm = torch.zeros(16, device=device), torch.zeros(16, device=device)
            self.f1_w, self.f2_w = torch.zeros(16, dtype=dtype, device=device), torch.zeros(16, dtype=dtype, device=device)
            self.f1_b, self.f2_b = torch.zeros(16, device=device), torch.zeros(16, device=device)
            self.f1_w2, self.f2_w2 = torch.zeros(16, dtype=dtype, device=device), torch.zeros(16, dtype=dtype, device=device)
        else:
            # Spectral FiLM: the kernel applies (1 + gamma) * (xn * w + b) + beta itself, so the heads stay unfolded.
            self.w_norm, self.b_norm = pack_norm(out_norm, device)
            self.d1 = pack_weight(network.direction_head[0], device, out_dtype=dtype)
            self.bd1 = pack_bias(network.direction_head[0], device)
            self.lat_w = pack_weight(network.latent_head, device, columns=32, out_dtype=dtype)
            self.lat_b = pack_bias(network.latent_head, device, size=32)
            self.s1 = pack_weight(network.scale_head[0], device, columns=w, rows=w, out_dtype=torch.float32)
            self.bs1 = pack_bias(network.scale_head[0], device, size=w)
            # The FiLM MLP runs in fp32 inside the kernel for every engine dtype (see mg_post_heads).
            if FILM_MODE == 0:
                self.f1_w = pack_weight(film.first, device, rows=16, columns=FILM_HIDDEN, out_dtype=torch.float32)
                self.f1_b = pack_bias(film.first, device, size=FILM_HIDDEN)
                self.f2_w = pack_weight(film.last, device, rows=FILM_HIDDEN, columns=2 * w, out_dtype=torch.float32)
                self.f2_b = pack_bias(film.last, device, size=2 * w)
                self.f1_w2 = torch.zeros(16, dtype=dtype, device=device)
                self.f2_w2 = torch.zeros(16, dtype=dtype, device=device)
            else:
                self.f1_w = pack_weight(film.first, device, rows=16, columns=FILM_HIDDEN, out_dtype=torch.float16)
                self.f2_w = pack_weight(film.last, device, rows=FILM_HIDDEN, columns=2 * w, out_dtype=torch.float16)
                f1_full = torch.zeros(16, FILM_HIDDEN, dtype=torch.float64, device=device)
                f1_full[: film.first.in_features] = film.first.weight.detach().double().T
                f2_full = film.last.weight.detach().double().T
                self.f1_w2 = (f1_full - self.f1_w.double()).to(torch.float16).contiguous()
                self.f2_w2 = (f2_full - self.f2_w.double()).to(torch.float16).contiguous()
                self.f1_b = pack_bias(film.first, device, size=FILM_HIDDEN)
                self.f2_b = pack_bias(film.last, device, size=2 * w)

    def _allocate_buffers(
        self, device: torch.device, dtype: torch.dtype, n: int, nc: int, w: int, f_padded: int, c_padded: int,
    ) -> None:
        self.stat_rows = min(1024, max(64, triton.next_power_of_2(triton.cdiv(n, 256))))
        self.parts = triton.cdiv(n, self.stat_rows)
        self.parts_p2 = triton.next_power_of_2(self.parts)
        self.stat = torch.zeros(4 * self.parts_p2, device=device)
        self.sums = torch.zeros(3 + 2 * self.parts_p2, device=device)
        self.pool = torch.zeros(w, dtype=torch.int64, device=device)
        self.inv_g_rms = torch.zeros(1, device=device)
        self.ls_in = torch.zeros(4, device=device)
        self._has_inertia_static = False

        self.last_gradient = torch.zeros(1, n, 3, device=device)
        self.update = torch.zeros(1, n, 3, device=device)
        self.log_scale = torch.zeros(1, 1, 3, device=device)
        self.latent = torch.zeros(1, n, LATENT_DIM, device=device)

        self.raw = torch.zeros(1, n, 3, device=device)
        self.pn = torch.zeros(n, 3, device=device)
        self.vstat = torch.zeros(f_padded + 1, 4, device=device)
        self.logh = torch.zeros(n, device=device)
        self._dummy = torch.zeros(16, device=device)
        self._dummy_h = torch.zeros(16, dtype=dtype, device=device)
        # FiLM conditioning descriptors written by mg_encode and read by mg_post_heads (spectral_film only).
        self.cond = torch.zeros(n, self.cond_dim, device=device) if self.has_film else self._dummy
        self.head_out = torch.zeros(f_padded, 8, device=device)
        self.cdir = torch.zeros(nc, 3, device=device)
        self.h_f0 = torch.zeros(f_padded, w, dtype=dtype, device=device)
        self.h_f1 = torch.zeros(f_padded, w, dtype=dtype, device=device)
        self.v_f0 = torch.zeros(f_padded + 1, w, dtype=dtype, device=device)
        self.v_f1 = torch.zeros(f_padded + 1, w, dtype=dtype, device=device)
        self.h_c0 = torch.zeros(c_padded, w, dtype=dtype, device=device)
        self.h_c1 = torch.zeros(c_padded, w, dtype=dtype, device=device)
        self.v_c0 = torch.zeros(c_padded + 1, w, dtype=dtype, device=device)
        self.v_c1 = torch.zeros(c_padded + 1, w, dtype=dtype, device=device)
        self.io: SimpleNamespace | None = None
        self.cuda_graph: torch.cuda.CUDAGraph | None = None
        self._feedback = False

    @classmethod
    def from_model(cls, model, graph, device=None, **kwargs) -> FusedMultigridOptimizer:
        return cls(model, graph, device, **kwargs)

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
        if self._v2 is not None:
            return self._v2(
                gradient=gradient,
                history=history,
                pinned=pinned,
                graph=graph,
                hessian6=hessian6,
                inertia_diag=inertia_diag,
                positions=positions,
                inv_g_rms=inv_g_rms,
            )
        if tuple(gradient.shape) != (1, self.vertices, 3):
            raise ValueError(
                f"fused inference requires gradient of shape (1, {self.vertices}, 3), got {tuple(gradient.shape)}",
            )
        if history.latent is None or tuple(history.latent.shape) != (1, self.vertices, LATENT_DIM):
            raise ValueError(
                f"FusedMultigridOptimizer requires history.latent of shape (1, {self.vertices}, {LATENT_DIM})",
            )
        hess6, inertia = self._physics_inputs(hessian6, inertia_diag)
        inv = self.inv_g_rms if inv_g_rms is None else inv_g_rms
        self._forward(
            gradient, history.last_gradient, history.last_update, history.log_scale, history.latent,
            pinned.view(torch.uint8), hess6, inertia, inv,
        )
        return self.update, History(self.last_gradient, self.update, self.log_scale, self.latent)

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
            gradient=gradient, history=history, pinned=pinned, graph=graph,
            hessian6=hessian6, inertia_diag=inertia_diag, positions=positions, inv_g_rms=inv_g_rms,
        )

    @property
    def history(self) -> History:
        if self._v2 is not None:
            return self._v2.history
        return History(self.last_gradient, self.update, self.log_scale, self.latent)

    def _physics_inputs(
        self, hessian6: torch.Tensor | None, inertia_diag: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.hmode == HESSIAN_MODES["none"]:
            return self._dummy, None
        if hessian6 is None:
            raise ValueError(f"hessian_features={self.network.hessian_features!r} requires hessian6")
        hess6 = hessian6[0] if hessian6.ndim == 3 else hessian6
        if tuple(hess6.shape) != (self.vertices, 6):
            raise ValueError(f"hessian6 must have shape ({self.vertices}, 6), got {tuple(hess6.shape)}")
        if not hess6.is_contiguous():
            hess6 = hess6.contiguous()
        inertia = None
        if inertia_diag is not None:
            inertia = inertia_diag[0] if inertia_diag.ndim == 2 else inertia_diag
            if tuple(inertia.shape) != (self.vertices,):
                raise ValueError(f"inertia_diag must have shape ({self.vertices},), got {tuple(inertia.shape)}")
            if not inertia.is_contiguous():
                inertia = inertia.contiguous()
        return hess6, inertia

    def init_static(
        self,
        *,
        initial_scale: float | None = None,
        history: History | None = None,
        pinned: torch.Tensor | None = None,
    ) -> SimpleNamespace:
        if self._v2 is not None:
            self.io = self._v2.init_static(initial_scale=initial_scale, history=history, pinned=pinned)
            return self.io
        n, device = self.vertices, self.device
        if self.io is None:
            if initial_scale is None:
                initial_scale = float(self.network.initial_scale)
            self.io = SimpleNamespace(
                gradient=torch.zeros(1, n, 3, device=device),
                last_gradient=torch.zeros(1, n, 3, device=device),
                last_update=torch.zeros(1, n, 3, device=device),
                log_scale=torch.full((1, 1, 3), math.log(initial_scale), device=device),
                latent=torch.zeros(1, n, LATENT_DIM, device=device),
                pinned=torch.zeros(n, dtype=torch.uint8, device=device),
                hessian6=torch.zeros(n, 6, device=device),
                inertia_diag=torch.zeros(n, device=device),
            )
        if history is not None:
            self.init_static(pinned=pinned)
            self.io.last_gradient.copy_(history.last_gradient)
            self.io.last_update.copy_(history.last_update)
            self.io.log_scale.copy_(history.log_scale.reshape(1, 1, 3))
            if history.latent is not None:
                self.io.latent.copy_(history.latent)
        elif pinned is not None:
            self.io.pinned.copy_(pinned.view(torch.uint8))
        return self.io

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
    ) -> FusedMultigridOptimizer:
        if self._v2 is not None:
            self._v2.load(
                gradient=gradient, history=history, pinned=pinned,
                hessian6=hessian6, inertia_diag=inertia_diag, positions=positions,
            )
            return self
        io = self.init_static(pinned=pinned)
        if gradient is not None:
            io.gradient.copy_(gradient)
        if history is not None:
            self.init_static(history=history)
        if hessian6 is not None:
            io.hessian6.copy_(hessian6[0] if hessian6.ndim == 3 else hessian6)
        if inertia_diag is not None:
            io.inertia_diag.copy_(inertia_diag[0] if inertia_diag.ndim == 2 else inertia_diag)
            self._has_inertia_static = True
        return self

    def capture(
        self,
        *,
        warmup: int = 2,
        feedback: bool = False,
        has_inertia: bool | None = None,
        has_positions: bool | None = None,
    ) -> FusedMultigridOptimizer:
        if self._v2 is not None:
            self._v2.capture(
                warmup=warmup, feedback=feedback, has_inertia=has_inertia, has_positions=has_positions,
            )
            self.cuda_graph = self._v2.cuda_graph
            return self
        io = self.init_static()
        self._feedback = bool(feedback)
        if has_inertia is not None:
            self._has_inertia_static = bool(has_inertia)
        with torch.cuda.device(self.device):
            torch.cuda.synchronize(self.device)
            names = (
                "gradient", "last_gradient", "last_update", "log_scale",
                "latent", "pinned", "hessian6", "inertia_diag",
            )
            snapshot = {name: getattr(io, name).clone() for name in names}
            for _ in range(warmup):
                self._run_static()
            torch.cuda.synchronize(self.device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                self._run_static()
            for name in names:
                getattr(io, name).copy_(snapshot[name])
        self.cuda_graph = graph
        return self

    def replay(self) -> History:
        if self._v2 is not None:
            return self._v2.replay()
        if self.cuda_graph is None:
            raise RuntimeError("call capture() before replay()")
        if _prof.ENABLED:
            with _prof.nvtx_range("fused_mg.replay"):
                self.cuda_graph.replay()
        else:
            self.cuda_graph.replay()
        return self.history

    def _run_static(self) -> None:
        io = self.io
        assert io is not None
        inert_in = io.inertia_diag if self._has_inertia_static else None
        hess6, inertia = self._physics_inputs(io.hessian6, inert_in)
        self._forward(
            io.gradient, io.last_gradient, io.last_update, io.log_scale, io.latent,
            io.pinned, hess6, inertia, self.inv_g_rms,
        )
        if self._feedback:
            io.last_gradient.copy_(self.last_gradient)
            io.last_update.copy_(self.update)
            io.log_scale.copy_(self.log_scale)
            io.latent.copy_(self.latent)

    def _forward(self, G, LG, LU, LS, LAT, PIN, HESS, INERT, INV) -> None:
        n, nc, w = self.vertices, self.coarse_vertices, self.width
        hmode = self.hmode
        has_inert = hmode != 0 and INERT is not None
        has_iface = self.has_iface
        hess = HESS if hmode != 0 else self._dummy
        inert = INERT if has_inert else self._dummy
        parts, partsp = self.parts, self.parts_p2
        eps, prec, unroll = self.eps, self.precision, self.unroll

        _p = _prof.ENABLED
        _pushed = False
        try:
            if _p:
                _prof.push("fused_mg.reduce")
                _pushed = True
            mg_reduce_a[(parts,)](
                G, PIN, hess, self.raw, self.pn, self.vstat, self.logh, self.stat, self.pool, LS, self.ls_in, n,
                W=w, ROWS=self.stat_rows, PARTS=partsp, HMODE=hmode, HAS_IFACE=has_iface, num_warps=4,
                enable_fp_fusion=False,
            )
            mg_reduce_b[(parts,)](
                self.raw, self.pn, self.vstat, PIN, self.stat, self.sums, n, parts,
                ROWS=self.stat_rows, PARTS=partsp, HMODE=hmode, HAS_IFACE=has_iface, num_warps=4,
            )
            if _p:
                _prof.pop()
                _prof.push("fused_mg.encode")
            mg_encode[self.e_grid](
                self.raw, self.pn, self.vstat, self.logh, hess, inert, LG, LU, LS, LAT, PIN, self.stat, self.sums,
                self.e_nbr, self.e_bdeg, self.e_invdeg,
                self.w1_scalar, self.w1_lat, self.b1, self.w2, self.b2, self.b0_gamma, self.b0_beta,
                self.h_f0, self.v_f0, INV, self.cond, n, parts,
                W=w, HMODE=hmode, HAS_INERT=has_inert, PADDED=self.f_padded, BM=self.e_block, EPS=eps,
                PARTS=partsp, PREC=prec, HAS_IFACE=has_iface, COND_DIM=self.cond_dim,
                num_warps=self.e_warps, num_stages=1,
            )
            if _p:
                _prof.pop()
                _prof.push("fused_mg.fine")
            self._block(
                self.v_f0, self.f_nbr, self.f_bdeg, self.f_invdeg, self.h_f0, self.block0,
                self.r_gamma, self.r_beta, self.h_f1, self.v_f1, n, self.f_padded, self.f_block, self.f_warps, 4 * w,
            )
            if _p:
                _prof.pop()
                _prof.push("fused_mg.restrict")
            self._gather(
                self.v_f1, self.r_nbr, self.r_bdeg, self.r_invdeg, None, self.r_w, self.r_b,
                self.c0_gamma, self.c0_beta, self.h_c0, self.v_c0, nc, self.c_padded, self.c_block, self.c_warps,
                self.f_padded,
            )
            if _p:
                _prof.pop()
                _prof.push("fused_mg.coarse")
            h_in, v_in, h_out, v_out = self.h_c0, self.v_c0, self.h_c1, self.v_c1
            for step_idx in range(self.coarse_depth):
                is_last = step_idx == self.coarse_depth - 1
                with_skip = is_last and self.coarse_skip
                self._block(
                    v_in, self.c_nbr, self.c_bdeg, self.c_invdeg, h_in, self.coarse_block,
                    self.cout_gamma if is_last else self.c0_gamma,
                    self.cout_beta if is_last else self.c0_beta,
                    h_out, v_out, nc, self.c_padded, self.c_block, self.c_warps, 2 * w,
                    skip=(self.skip_w, self.skip_b, self.cdir) if with_skip else None,
                )
                h_in, v_in, h_out, v_out = h_out, v_out, h_in, v_in
            if _p:
                _prof.pop()
                _prof.push("fused_mg.prolong")
            self._gather(
                v_in, self.p_nbr, self.f_bdeg, self.f_invdeg, self.h_f1, self.p_w, self.p_b,
                self.post_gamma, self.post_beta, self.h_f0, self.v_f0, n, self.f_padded, self.f_block, self.f_warps,
                self.c_padded,
            )
            if _p:
                _prof.pop()
                _prof.push("fused_mg.post_heads")
            mid, half = self.offset
            if self.post_block is not None:
                pb = self.post_block
                block_args = (
                    self.v_f0, self.f_nbr, self.f_bdeg, self.f_invdeg, self.h_f0,
                    pb["p"], pb["bp"], pb["w3"], pb["b3"], pb["w4"], pb["b4"],
                )
                has_block, mlp_chunks, mlp_out = True, _column_chunks(2 * w), 2 * w
            else:
                block_args = (
                    self._dummy_h, self.f_nbr, self.f_bdeg, self.f_invdeg, self.h_f0,
                    self._dummy_h, self._dummy, self._dummy_h, self._dummy, self._dummy_h, self._dummy,
                )
                has_block, mlp_chunks, mlp_out = False, 1, 64
            mg_post_heads[self.f_grid](
                *block_args,
                self.d1, self.bd1, self.d2, self.bd2, self.lat_w, self.lat_b, LAT, PIN,
                self.pool, self.head_out, self.latent, n,
                self.cond, self.w_norm, self.b_norm, self.f1_w, self.f1_b, self.f2_w, self.f2_b,
                self.f1_w2, self.f2_w2,
                W=w, PADDED=self.f_padded, SENTINEL=self.f_padded, UNROLL=unroll, BM=self.f_block, EPS=eps,
                MLP_CHUNKS=mlp_chunks, MLP_OUT=mlp_out, HAS_BLOCK=has_block,
                OFFSET_MID=mid, OFFSET_HALF=half, PREC=prec, HAS_FILM=self.has_film, COND_DIM=self.cond_dim,
                FILM_PREC=FILM_PRECISION, FILM_MODE=FILM_MODE,
                num_warps=self.f_warps, num_stages=self.stages,
            )
            if _p:
                _prof.pop()
                _prof.push("fused_mg.finish")
            mg_finish[(triton.cdiv(n, 512),)](
                self.pool, self.head_out, self.ls_in, self.raw, self.last_gradient, self.cdir, self.f2c,
                self.s1, self.bs1, self.s2, self.bs2, self.update, self.log_scale, n, self.max_log_scale,
                W=w, HAS_SKIP=self.coarse_skip, ROWS=512, num_warps=4,
            )
            if _p:
                _prof.pop()
                _pushed = False
        finally:
            if _pushed:
                _prof.pop()

    def _block(
        self, v_in, nbr, bdeg, invdeg, h_in, blk, gamma, beta, h_out, v_out, n, padded, bm, warps, mlp_out, skip=None,
    ) -> None:
        grid = (triton.cdiv(n, bm),)
        chunks = _column_chunks(mlp_out)
        skip_w, skip_b, skip_out = skip if skip is not None else (self._dummy_h, self._dummy, self._dummy)
        mg_graph_block[grid](
            v_in, nbr, bdeg, invdeg, h_in, blk["p"], blk["bp"], blk["w3"], blk["b3"], blk["w4"], blk["b4"],
            gamma, beta, h_out, v_out, skip_w, skip_b, skip_out, n,
            W=self.width, PADDED=padded, SENTINEL=padded, UNROLL=self.unroll, BM=bm, EPS=self.eps,
            MLP_CHUNKS=chunks, MLP_OUT=mlp_out, HAS_SKIP=skip is not None, PREC=self.precision,
            num_warps=warps, num_stages=self.stages,
        )

    def _gather(
        self, v_src, nbr, bdeg, invdeg, h_res, w_proj, b_proj, gamma, beta, h_out, v_out, n, padded, bm, warps,
        sentinel,
    ) -> None:
        grid = (triton.cdiv(n, bm),)
        h_res_arg = self.h_f1 if h_res is None else h_res
        mg_gather_proj_norm[grid](
            v_src, nbr, bdeg, invdeg, h_res_arg, w_proj, b_proj, gamma, beta, h_out, v_out, n,
            W=self.width, PADDED=padded, SENTINEL=sentinel, UNROLL=self.unroll, BM=bm, EPS=self.eps,
            HAS_RESIDUAL=h_res is not None, PREC=self.precision,
            num_warps=warps, num_stages=self.stages,
        )
