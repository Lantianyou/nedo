"""NPCO v2 Metric-Lifted 2-Head Multigrid GNN (+ Learned-SPD V-Cycle Heads) and Legacy v6 Adapter.

Key invariants (verified in Wave-1 V1/V3/V5/V7 and Wave-2 W2-A):
  - Zero family IDs, zero absolute world coordinates, strictly scale-invariant metric-lifted features.
  - Exact FP64 `M_loc^{-1/2}` output lifting (frozen in backward per V5).
  - Two distinct neural basis heads `[z_fine, z_coarse]` plus optional zero-initialized Learned-SPD
    V-cycle heads (`smoother_omega_head`, `coarse_spd_head`) that preserve exact classical V-cycle
    identity at initialization (`omega_v == smooth_omega`, `s_c == 1.0`).
  - `LegacyV6NetworkAdapter` wraps a frozen `MultigridOptimizer` (`v6_ema600`) cleanly into the same
    proposal interface with zero `d_soft == 0` death or `0.1375` trust cap.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Protocol

import torch
import torch.nn as nn

from ..nn.coarsening import MultigridMeshGraph
from ..nn.features import multigrid_node_features
from ..nn.multigrid import CoarseGlobalAttention, MultigridOptimizer
from ..nn.network import MeanGraphBlock, MeshGraph, soft_clip
from ..state import History
from .metric import LocalMetric64, apply_3x3_f64, free_rms_f64
from .state import OptimizerState
from .vcycle import HonestAMGBundle


@dataclass
class NPCOv2Proposal:
    """Structured output returned by any NPCO v2 proposal network."""

    z_fine: torch.Tensor            # (N, 3) float64
    z_coarse: torch.Tensor          # (N, 3) float64
    next_latent: torch.Tensor       # (N, D) float32
    omega_v: torch.Tensor | None    # (N,) float32 positive smoother weights (or None)
    s_c: torch.Tensor | None        # (C_top, 6) float32 positive O(3)-equivariant coarse SPD weights (or None)
    s_g: torch.Tensor               # scalar float64 gradient metric RMS scale


class ProposalNetwork(Protocol):
    latent_dim: int
    use_learned_vcycle: bool

    def forward(
        self,
        grad_f64: torch.Tensor,
        metric: LocalMetric64,
        inertia_diag: torch.Tensor,
        k_rest_tr: torch.Tensor,
        graph: MeshGraph | MultigridMeshGraph,
        pinned: torch.Tensor,
        deg: torch.Tensor,
        opt_state: OptimizerState,
        amg_bundle: HonestAMGBundle,
        *,
        live_positions: torch.Tensor | None = None,
        hessian6: torch.Tensor | None = None,
    ) -> NPCOv2Proposal: ...


class _MetricProposalHead(nn.Module):
    """Metric-lifted displacement head: `z = s_g * exp(ls) * M_loc^{-1/2} @ (d - a_diag * g_hat_u)`."""

    def __init__(self, width: int, *, init_std: float = 0.02, init_diag_alpha: float = 0.1) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, 4),
        )
        last_layer = self.mlp[-1]
        assert isinstance(last_layer, nn.Linear)
        nn.init.normal_(last_layer.weight, mean=0.0, std=float(init_std))
        nn.init.zeros_(last_layer.bias)
        self.global_log_scale = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.diag_alpha = nn.Parameter(torch.tensor(float(init_diag_alpha), dtype=torch.float32))

    def forward(
        self,
        h: torch.Tensor,
        g_hat_u: torch.Tensor,
        metric: LocalMetric64,
        s_g: torch.Tensor,
        pinned: torch.Tensor,
    ) -> torch.Tensor:
        out = self.mlp(h)
        d_raw = out[:, :3]
        ls_loc = 2.5 * torch.tanh(out[:, 3:4] / 2.5)
        ls_tot = (ls_loc + self.global_log_scale.clamp(-3.0, 2.5)).clamp(-4.0, 3.0)
        u_hat = torch.exp(ls_tot) * (d_raw - self.diag_alpha.clamp(-2.0, 2.0) * g_hat_u)
        z64 = apply_3x3_f64(metric.m_inv_sqrt, u_hat.to(dtype=torch.float64) * s_g)
        return z64.masked_fill(pinned[:, None], 0.0)


class NPCOv2Net(nn.Module):
    """Unified Metric-Lifted 2-Head Multigrid GNN with optional Learned-SPD 6-DOF V-Cycle modulation."""

    def __init__(
        self,
        *,
        use_learned_vcycle: bool = True,
        width: int = 64,
        latent_dim: int = 16,
    ) -> None:
        super().__init__()
        self.use_learned_vcycle = bool(use_learned_vcycle)
        self.width = int(width)
        self.latent_dim = int(latent_dim)

        in_dim = 12 + 10 + self.latent_dim
        self.input_enc = nn.Sequential(
            nn.Linear(in_dim, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )
        self.fine_pre = nn.ModuleList([MeanGraphBlock(width) for _ in range(2)])
        self.coarse_proj = nn.Linear(width, width)
        self.coarse_blocks = nn.ModuleList([MeanGraphBlock(width) for _ in range(2)])
        self.coarse_attn = CoarseGlobalAttention(width, num_heads=4)
        self.fine_post = MeanGraphBlock(width)
        self.fine_norm = nn.LayerNorm(width)
        self.coarse_norm = nn.LayerNorm(width)

        self.head_fine = _MetricProposalHead(width, init_std=0.02, init_diag_alpha=0.12)
        self.head_coarse = _MetricProposalHead(width, init_std=0.02, init_diag_alpha=0.04)

        self.latent_head = nn.Linear(width, 2 * latent_dim)
        nn.init.zeros_(self.latent_head.weight)
        nn.init.zeros_(self.latent_head.bias)

        if self.use_learned_vcycle:
            self.smoother_omega_head: nn.Sequential | None = nn.Sequential(
                nn.Linear(width, width // 2),
                nn.SiLU(),
                nn.Linear(width // 2, 1),
            )
            om_last = self.smoother_omega_head[-1]
            assert isinstance(om_last, nn.Linear)
            nn.init.zeros_(om_last.weight)
            nn.init.zeros_(om_last.bias)

            self.coarse_spd_head: nn.Sequential | None = nn.Sequential(
                nn.Linear(width + 4, width // 2),
                nn.SiLU(),
                nn.Linear(width // 2, 2),
            )
            sc_last = self.coarse_spd_head[-1]
            assert isinstance(sc_last, nn.Linear)
            nn.init.zeros_(sc_last.weight)
            nn.init.zeros_(sc_last.bias)
        else:
            self.smoother_omega_head = None
            self.coarse_spd_head = None

    def _run_multigrid_backbone(
        self,
        feats: torch.Tensor,
        graph: MeshGraph | MultigridMeshGraph,
        amg_f2c: torch.Tensor,
        amg_c_cnt: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n = int(feats.shape[0])
        h = self.input_enc(feats)
        for blk in self.fine_pre:
            h = blk(h, graph)

        if isinstance(graph, MultigridMeshGraph) and graph.coarse is not None and graph.fine_to_coarse is not None:
            hc = self.coarse_proj(graph.restrict(h))
            n_c = int(hc.shape[0])
            for blk in self.coarse_blocks:
                hc = blk(hc, graph.coarse)
            if n_c <= 256:
                hc = self.coarse_attn(hc)
            h_up = graph.prolongate(hc)
        else:
            c_cnt_l = max(1, int(amg_c_cnt))
            hc_sum = torch.zeros((c_cnt_l, self.width), dtype=h.dtype, device=h.device)
            hc_cnt = torch.zeros((c_cnt_l, 1), dtype=h.dtype, device=h.device)
            hc_sum = hc_sum.index_add(0, amg_f2c, h)
            hc_cnt = hc_cnt.index_add(0, amg_f2c, torch.ones((n, 1), dtype=h.dtype, device=h.device))
            hc = self.coarse_proj(hc_sum / hc_cnt.clamp_min(1.0))
            if c_cnt_l <= 256:
                hc = self.coarse_attn(hc)
            h_up = hc[amg_f2c]

        h_coarse_up = self.coarse_norm(h_up)
        h_fine = self.fine_norm(self.fine_post(h + h_coarse_up, graph))
        return h_fine, h_coarse_up

    def forward(
        self,
        grad_f64: torch.Tensor,
        metric: LocalMetric64,
        inertia_diag: torch.Tensor,
        k_rest_tr: torch.Tensor,
        graph: MeshGraph | MultigridMeshGraph,
        pinned: torch.Tensor,
        deg: torch.Tensor,
        opt_state: OptimizerState,
        amg_bundle: HonestAMGBundle,
        *,
        live_positions: torch.Tensor | None = None,
        hessian6: torch.Tensor | None = None,
        free_idx: torch.Tensor | None = None,
    ) -> NPCOv2Proposal:
        del live_positions, hessian6
        dev = grad_f64.device
        n = int(grad_f64.shape[0])
        pin_m = pinned[:, None]
        amg_solver = amg_bundle.solver
        assert amg_solver.f2c is not None and amg_solver.b_i_t is not None

        with torch.no_grad():
            g64 = torch.nan_to_num(grad_f64.detach().double(), nan=0.0, posinf=0.0, neginf=0.0).masked_fill(pin_m, 0.0)
            g_hat = apply_3x3_f64(metric.m_inv_sqrt, g64).masked_fill(pin_m, 0.0)
            s_g = free_rms_f64(g_hat, pinned, floor=1e-18)

            g_hat_u = (g_hat / s_g).masked_fill(pin_m, 0.0).float()
            s_hat = apply_3x3_f64(metric.m_sqrt, opt_state.last_step.detach()).masked_fill(pin_m, 0.0)
            s_hat_u = soft_clip((s_hat / s_g).float()).masked_fill(pin_m, 0.0)

            y_diff = (g64 - opt_state.last_grad.detach()).masked_fill(pin_m, 0.0)
            y_hat = apply_3x3_f64(metric.m_inv_sqrt, y_diff).masked_fill(pin_m, 0.0)
            y_hat_u = soft_clip((y_hat / s_g).float()).masked_fill(pin_m, 0.0)

            gp_hat = apply_3x3_f64(metric.m_inv_sqrt, opt_state.last_grad.detach()).masked_fill(pin_m, 0.0)
            gp_hat_u = soft_clip((gp_hat / s_g).float()).masked_fill(pin_m, 0.0)

            h_tr = metric.h_trace
            if free_idx is not None:
                med_h = h_tr.index_select(0, free_idx).median().clamp_min(1e-12) if int(free_idx.numel()) > 0 else h_tr.median().clamp_min(1e-12)
            else:
                free_h = h_tr[~pinned]
                med_h = free_h.median().clamp_min(1e-12) if free_h.numel() > 0 else h_tr.median().clamp_min(1e-12)
            log_stiff_rel = (torch.log((h_tr / med_h).clamp_min(1e-6)).clamp(-10.0, 10.0) / 5.0).float()

            m_d = inertia_diag.detach().double().clamp_min(1e-12)
            log_stiff_mass = (torch.log((h_tr / m_d).clamp_min(1.0)).clamp(0.0, 30.0) / 15.0).float()
            log_aniso = (torch.log1p(metric.aniso).clamp(0.0, 6.0) / 3.0).float()
            ev_ratio = (metric.evals[:, 2] / metric.evals[:, 0].clamp_min(1e-12)).clamp_min(1.0)
            log_cond = (torch.log(ev_ratio).clamp(0.0, 30.0) / 15.0).float()

            g_mag = g_hat_u.norm(dim=-1)
            s_mag = s_hat_u.norm(dim=-1)
            log_g_mag = torch.log1p(g_mag).clamp(0.0, 5.0)
            log_s_mag = torch.log1p(s_mag).clamp(0.0, 5.0)
            cos_gs = (g_hat_u * s_hat_u).sum(dim=-1) / (g_mag * s_mag + 1e-6)
            pinned_f = pinned.float()
            log_deg = (torch.log1p(deg.float()) / 3.0).clamp(0.0, 3.0)
            kr_d = k_rest_tr.detach().double().clamp_min(1e-12)
            contact_ind = torch.sigmoid(torch.log((h_tr / kr_d).clamp_min(1e-3)).float() - 3.0)

            scalars = torch.stack(
                (
                    log_stiff_rel,
                    log_stiff_mass,
                    log_aniso,
                    log_cond,
                    log_g_mag,
                    log_s_mag,
                    cos_gs,
                    pinned_f,
                    log_deg,
                    contact_ind,
                ),
                dim=-1,
            )
            feats_no_lat = torch.cat((g_hat_u, s_hat_u, y_hat_u, gp_hat_u, scalars), dim=-1)

        feats = torch.cat((feats_no_lat, opt_state.latent), dim=-1)
        h_fine, h_coarse_up = self._run_multigrid_backbone(feats, graph, amg_solver.f2c, amg_solver.c_cnt)

        z_fine = self.head_fine(h_fine, g_hat_u, metric, s_g, pinned)
        z_coarse = self.head_coarse(h_coarse_up, g_hat_u, metric, s_g, pinned)

        gate_raw, cand_raw = self.latent_head(h_fine).chunk(2, dim=-1)
        gate = torch.sigmoid(gate_raw - 1.0)
        cand_l = torch.tanh(cand_raw)
        next_latent = ((1.0 - gate) * opt_state.latent + gate * cand_l).masked_fill(pin_m, 0.0)

        omega_v: torch.Tensor | None = None
        s_c: torch.Tensor | None = None
        if self.use_learned_vcycle and self.smoother_omega_head is not None and self.coarse_spd_head is not None:
            om0 = float(amg_solver.smooth_omega)
            om_max = float(amg_bundle.omega_max)
            om_min = 0.1 * om0
            p0 = min(max((om0 - om_min) / max(om_max - om_min, 1e-6), 0.05), 0.95)
            b0 = math.log(p0 / (1.0 - p0))
            delta_om = self.smoother_omega_head(h_fine).squeeze(-1)
            omega_v = om_min + (om_max - om_min) * torch.sigmoid(b0 + 2.0 * torch.tanh(delta_om / 2.0))

            c_cnt = int(amg_solver.c_cnt)
            f2c = amg_solver.f2c
            h_pool = torch.zeros((c_cnt, self.width), dtype=h_fine.dtype, device=dev)
            c_cnt_v = torch.zeros((c_cnt, 1), dtype=h_fine.dtype, device=dev)
            h_pool = h_pool.index_add(0, f2c, h_fine)
            c_cnt_v = c_cnt_v.index_add(0, f2c, torch.ones((n, 1), dtype=h_fine.dtype, device=dev))
            h_pool = h_pool / c_cnt_v.clamp_min(1.0)

            with torch.no_grad():
                ac_diag6 = amg_bundle.ac_diag_6
                tr_t = ac_diag6[:, :3].mean(dim=-1).clamp_min(1e-12)
                tr_r = ac_diag6[:, 3:].mean(dim=-1).clamp_min(1e-12)
                c_st_t = (torch.log(tr_t / tr_t.mean().clamp_min(1e-12)).clamp(-10.0, 10.0) / 5.0).float()
                c_st_r = (torch.log(tr_r / tr_r.mean().clamp_min(1e-12)).clamp(-10.0, 10.0) / 5.0).float()
                r_loc = torch.bmm(amg_solver.b_i_t, (-g64).unsqueeze(-1)).squeeze(-1)
                rc = torch.zeros((c_cnt, 6), dtype=torch.float64, device=dev)
                rc.index_add_(0, f2c, r_loc)
                rt_n = rc[:, :3].norm(dim=-1)
                rr_n = rc[:, 3:].norm(dim=-1)
                c_rt = torch.log1p(rt_n / rt_n.mean().clamp_min(1e-12)).clamp(0.0, 5.0).float()
                c_rr = torch.log1p(rr_n / rr_n.mean().clamp_min(1e-12)).clamp(0.0, 5.0).float()
                c_inv = torch.stack((c_st_t, c_st_r, c_rt, c_rr), dim=-1)

            c_logits = self.coarse_spd_head(torch.cat((h_pool, c_inv), dim=-1))
            s_tr = torch.exp(1.5 * torch.tanh(c_logits / 1.5))
            s_c = torch.cat((s_tr[:, 0:1].expand(c_cnt, 3), s_tr[:, 1:2].expand(c_cnt, 3)), dim=-1)

        return NPCOv2Proposal(
            z_fine=z_fine,
            z_coarse=z_coarse,
            next_latent=next_latent,
            omega_v=omega_v,
            s_c=s_c,
            s_g=s_g,
        )


class LegacyV6NetworkAdapter(nn.Module):
    """Backward-compatible adapter wrapping a frozen Champion v6 `MultigridOptimizer` into `NPCOv2Proposal`.

    Splits the legacy network's fine direction (`z_fine`) and coarse/rigid direction (`z_coarse`) cleanly
    into the 4D Secant Micro-Subspace without any `d_soft == 0` masking or `0.1375` trust cap.
    """

    def __init__(self, legacy_net: MultigridOptimizer) -> None:
        super().__init__()
        self.net = legacy_net
        self.latent_dim = int(legacy_net.latent_dim)
        self.use_learned_vcycle = False

    def forward(
        self,
        grad_f64: torch.Tensor,
        metric: LocalMetric64,
        inertia_diag: torch.Tensor,
        k_rest_tr: torch.Tensor,
        graph: MeshGraph | MultigridMeshGraph,
        pinned: torch.Tensor,
        deg: torch.Tensor,
        opt_state: OptimizerState,
        amg_bundle: HonestAMGBundle,
        *,
        live_positions: torch.Tensor | None = None,
        hessian6: torch.Tensor | None = None,
    ) -> NPCOv2Proposal:
        del k_rest_tr, deg, amg_bundle
        n = int(grad_f64.shape[0])
        dev = grad_f64.device
        pin_m = pinned[:, None]
        raw_g = grad_f64.detach().float().unsqueeze(0)
        h6 = (
            hessian6.detach().float()
            if hessian6 is not None
            else torch.stack(
                (
                    metric.m_spd[:, 0, 0],
                    metric.m_spd[:, 1, 1],
                    metric.m_spd[:, 2, 2],
                    metric.m_spd[:, 0, 1],
                    metric.m_spd[:, 0, 2],
                    metric.m_spd[:, 1, 2],
                ),
                dim=-1,
            ).float()
        )
        if opt_state.legacy_log_scale is None:
            init_ls = float(getattr(self.net, "init_log_scale", -4.0))
            opt_state.legacy_log_scale = torch.full((1, 1, 3), init_ls, dtype=torch.float32, device=dev)
        log_scale_prev = opt_state.legacy_log_scale

        pos_in = live_positions.detach().float().unsqueeze(0) if live_positions is not None else None
        hist_in = History(
            last_gradient=opt_state.last_grad.detach().float().unsqueeze(0),
            last_update=opt_state.last_step.detach().float().unsqueeze(0),
            log_scale=log_scale_prev,
            latent=opt_state.latent.unsqueeze(0),
            positions=pos_in,
        )
        krylov_res6 = None
        if getattr(self.net, "krylov_res_encoder", False):
            krylov_res6 = self.net._compute_krylov_res6_single(torch.zeros_like(grad_f64), h6, pinned)

        features, _, _, _ = multigrid_node_features(
            gradient=raw_g,
            history=hist_in,
            pinned=pinned,
            graph=graph,
            local_features=self.net.local_features,
            latent_dim=self.net.latent_dim,
            hessian6=h6,
            inertia_diag=inertia_diag,
            hessian_features=self.net.hessian_features,
            interface_features=self.net.interface_features,
            secant_momentum=self.net.secant_momentum,
            hessian_frame=self.net.hessian_frame,
            return_newton=True,
        )
        base_ls_v = log_scale_prev.mean(dim=-1, keepdim=True).expand(1, n, 1).flatten(0, 1)
        normalized, coarse_dir, rigid_dx = self.net._encode_hidden_with_coarse(
            features.flatten(0, 1),
            graph,
            live_positions=live_positions.detach().float() if live_positions is not None else None,
            lever_triple=None,
            base_log_scale_per_vertex=base_ls_v,
            krylov_res6=krylov_res6,
        )
        direction, local_offset, _ = self.net._head_outputs(normalized)
        hidden = normalized.reshape(1, n, *normalized.shape[1:])
        direction = direction.reshape(1, n, 3)
        delta_global = self.net.scale_controller(hidden.mean(dim=1, keepdim=True))
        log_scale = self.net._clamp_scale(log_scale_prev + delta_global.to(log_scale_prev.dtype))
        opt_state.legacy_log_scale = log_scale.detach()

        if local_offset is not None:
            eff_ls = self.net._clamp_scale(log_scale + local_offset.reshape(1, n, 3).to(log_scale.dtype))
            z_fine_32 = eff_ls.exp() * direction
        else:
            z_fine_32 = log_scale.exp() * direction

        g_n = raw_g.square().sum(dim=(1, 2), keepdim=True).sqrt()
        g_gate = (g_n / (g_n + 1e-12)).to(z_fine_32.dtype)
        if self.net.momentum_head is not None:
            beta = (0.95 * torch.tanh(self.net.momentum_head(normalized))).reshape(1, n, 1)
            z_fine_32 = z_fine_32 + (beta * g_gate) * hist_in.last_update.detach().masked_fill(
                pinned[None, :, None], 0.0
            )

        z_coarse_32 = torch.zeros_like(z_fine_32)
        if coarse_dir is not None:
            z_coarse_32 = z_coarse_32 + log_scale.exp() * coarse_dir.reshape(1, n, 3)
        if rigid_dx is not None:
            z_coarse_32 = z_coarse_32 + g_gate * rigid_dx.reshape(1, n, 3).masked_fill(pinned[None, :, None], 0.0)

        raw_next_latent = self.net._update_latent(hidden, hist_in.latent, pinned[None])
        next_latent = raw_next_latent[0] if raw_next_latent is not None else opt_state.latent
        g_hat = apply_3x3_f64(metric.m_inv_sqrt, grad_f64.detach().double()).masked_fill(pin_m, 0.0)
        s_g = free_rms_f64(g_hat, pinned, floor=1e-18)

        return NPCOv2Proposal(
            z_fine=z_fine_32[0].to(dtype=torch.float64).masked_fill(pin_m, 0.0),
            z_coarse=z_coarse_32[0].to(dtype=torch.float64).masked_fill(pin_m, 0.0),
            next_latent=next_latent.masked_fill(pin_m, 0.0),
            omega_v=None,
            s_c=None,
            s_g=s_g,
        )


class ModelEMA:
    """Exponential moving average of trainable NPCO v2 network weights."""

    def __init__(self, model: nn.Module, decay: float = 0.985) -> None:
        self.decay = float(decay)
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for sp, p in zip(self.shadow.parameters(), model.parameters()):
            sp.mul_(d).add_(p.detach(), alpha=1.0 - d)
        for sb, b in zip(self.shadow.buffers(), model.buffers()):
            sb.copy_(b)


def clip_proposals_to_vcycle(
    z_fine: torch.Tensor,
    z_coarse: torch.Tensor,
    p_vcycle: torch.Tensor,
    pinned: torch.Tensor,
    clip_mult: float = 3.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Strictly degree-1 homogeneous, smooth, per-vertex soft norm bound anchored to `p_vcycle`.

    Prevents global-RMS gradient normalization (`s_g`) from emitting huge outlier spikes on
    low-stiffness vertices under extreme stiffness contrast (inverted tets, stitched multi-layer
    garments), while leaving well-scaled proposals virtually untouched.
    Identical in training and inference, zero host sync, and CUDA-graph capturable.
    """
    if clip_mult <= 0.0:
        return z_fine, z_coarse
    pin_m = pinned[:, None]
    p_free = p_vcycle.masked_fill(pin_m, 0.0)
    p_sq = (p_free * p_free).sum(dim=-1, keepdim=True)
    n_free = (~pinned).to(dtype=p_vcycle.dtype).sum().clamp_min(1.0)
    p_rms_sq = (p_sq.sum() / n_free).clamp_min(1e-24)
    r_sq = (clip_mult * clip_mult) * (p_sq + 0.0625 * p_rms_sq).clamp_min(1e-24)
    zf_sq = (z_fine * z_fine).sum(dim=-1, keepdim=True)
    zc_sq = (z_coarse * z_coarse).sum(dim=-1, keepdim=True)
    sf = torch.rsqrt(1.0 + zf_sq / r_sq)
    sc = torch.rsqrt(1.0 + zc_sq / r_sq)
    return (z_fine * sf).masked_fill(pin_m, 0.0), (z_coarse * sc).masked_fill(pin_m, 0.0)


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())
