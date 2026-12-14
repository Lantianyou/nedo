"""Strictly separated PhysicsState, OptimizerState, Telemetry, and optional StepTrace.

Design invariants:
  1. Master physics positions live in FP64 (``PhysicsState.x``).
  2. Optimizer memory (``OptimizerState``) is cleanly separated from physics state and exposes explicit
     ``on_new_frame()`` (resets per-frame secant pairs, pending secant flag & stall counters) and
     ``commit_step(accepted=...)`` (never pollutes ``last_step``, ``latent``, or secant history on
     rejected steps, and prevents duplicate BFGS secant injection via ``pending_secant``).
  3. ``StepTrace`` is populated ONLY when ``record_trace=True``, keeping inference overhead at zero.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from ..numerics.dynamic_contact_amg import DynamicContactPack


@dataclass
class OracleEval:
    """Single physics evaluation result at a candidate state."""

    energy: float
    grad_f64: torch.Tensor              # (N, 3) float64
    hess6_f32: torch.Tensor             # (N, 6) float32
    contact_pack: DynamicContactPack | None = None
    direct_fast_path: bool = False


@dataclass
class ProjectionResult:
    """Result of feasible (DAT / rigid-consistent) projection."""

    x_dat_f64: torch.Tensor             # (N, 3) float64
    body_positions: torch.Tensor | None
    needs_refresh: bool
    clipped_mask: torch.Tensor          # (N,) bool
    avg_normals_f64: torch.Tensor       # (N, 3) float64
    win_normals_f64: torch.Tensor       # (N, 3) float64
    clip_normals_f64: torch.Tensor      # (N, 3) float64


@dataclass
class PhysicsState:
    """Master FP64 physics state for a single simulation frame."""

    x: torch.Tensor                     # (N, 3) float64 master candidate positions
    x_prev: torch.Tensor                # (N, 3) float64 frame-start positions
    v_prev: torch.Tensor                # (N, 3) float64 frame-start velocities
    inertial: torch.Tensor              # (N, 3) float64 inertial prediction
    x_lag: torch.Tensor                 # (N, 3) float64 fixed-lag friction anchor
    body_pos: torch.Tensor | None = None
    body_target: torch.Tensor | None = None
    pin_targets: torch.Tensor | None = None
    ctx: Any = None
    cached_eval: OracleEval | None = None
    cached_energy: float | None = None


@dataclass
class OptimizerState:
    """Recurrent learned-optimizer & secant state (strictly separated from PhysicsState)."""

    last_grad: torch.Tensor             # (N, 3) float64
    last_step: torch.Tensor             # (N, 3) float64
    latent: torch.Tensor                # (N, D) float32
    has_prev_grad: bool = False
    pending_secant: bool = False
    stall_count: int = 0
    escalations_used: int = 0
    de_ref: float = 0.0
    g_met_0: float | None = None
    step_in_frame: int = 0
    secant_s: list[torch.Tensor] = field(default_factory=list)
    secant_y: list[torch.Tensor] = field(default_factory=list)
    # Per-axis step controller used only by the direct learned optimizer.
    log_scale: torch.Tensor | None = None
    frame_dx_history: list[torch.Tensor] = field(default_factory=list)

    @classmethod
    def zeros(cls, n_nodes: int, latent_dim: int, device: torch.device) -> OptimizerState:
        return cls(
            last_grad=torch.zeros((n_nodes, 3), dtype=torch.float64, device=device),
            last_step=torch.zeros((n_nodes, 3), dtype=torch.float64, device=device),
            latent=torch.zeros((n_nodes, latent_dim), dtype=torch.float32, device=device),
        )

    def on_new_frame(self, *, keep_latent: bool = False) -> None:
        """Reset per-frame transient solver state at frame boundaries."""
        self.last_grad.zero_()
        self.last_step.zero_()
        if not keep_latent:
            self.latent = torch.zeros_like(self.latent)
        else:
            self.latent = self.latent.detach().clone()
        self.has_prev_grad = False
        self.pending_secant = False
        self.stall_count = 0
        self.escalations_used = 0
        self.de_ref = 0.0
        self.g_met_0 = None
        self.step_in_frame = 0
        self.log_scale = None
        self.secant_s.clear()
        self.secant_y.clear()

    def record_frame_delta(
        self,
        dx_f64: torch.Tensor,
        pinned: torch.Tensor,
        *,
        max_window: int = 8,
    ) -> None:
        """Append committed frame displacement ``x_final - x_prev`` to causal cross-frame buffer."""
        if max_window <= 0:
            return
        d64 = dx_f64.detach().double().masked_fill(pinned[:, None], 0.0)
        if not bool(torch.isfinite(d64).all()):
            return
        if float(d64.norm().item()) <= 1e-12:
            return
        self.frame_dx_history.append(d64.clone())
        while len(self.frame_dx_history) > int(max_window):
            self.frame_dx_history.pop(0)

    def detach_graph(self) -> None:
        """Detach autograd graph for truncated BPTT boundaries (W=1 or W>1)."""
        self.last_grad = self.last_grad.detach()
        self.last_step = self.last_step.detach()
        self.latent = self.latent.detach()

    def commit_step(
        self,
        *,
        accepted: bool,
        actual_step_f64: torch.Tensor,
        grad_before_f64: torch.Tensor,
        next_latent: torch.Tensor,
        pinned: torch.Tensor,
        keep_latent_grad: bool = False,
    ) -> None:
        """Commit optimizer state update. Rejected steps NEVER pollute last_step, latent, or secant history."""
        self.step_in_frame += 1
        pin_m = pinned[:, None]
        if accepted:
            self.last_step = actual_step_f64.detach().double().masked_fill(pin_m, 0.0)
            self.last_grad = grad_before_f64.detach().double().masked_fill(pin_m, 0.0)
            self.has_prev_grad = True
            self.pending_secant = True
            self.latent = next_latent if keep_latent_grad else next_latent.detach().clone()
        else:
            # Never emit a duplicate secant pair after a rejected step, and never overwrite last_step/latent.
            self.pending_secant = False
            if not self.has_prev_grad:
                self.last_grad = grad_before_f64.detach().double().masked_fill(pin_m, 0.0)
                self.has_prev_grad = True


@dataclass
class StepTrace:
    """Differentiable step trace recorded ONLY when ``record_trace=True``."""

    iter_idx: int
    accepted: bool
    escalated: bool
    alpha: float
    e_before: float
    e_after: float
    g_hinv_g: float
    x_acc_diff: torch.Tensor | None = None
    x_prop_diff: torch.Tensor | None = None
    x_dat_det: torch.Tensor | None = None
    clipped_mask: torch.Tensor | None = None
    win_normals_f64: torch.Tensor | None = None
    q_nn_norm: torch.Tensor | None = None
    q_vc_norm: torch.Tensor | None = None
    q_rej_norm: torch.Tensor | None = None
    m_loc_f64: torch.Tensor | None = None
    grad_after_f64: torch.Tensor | None = None
    hess6_after_f32: torch.Tensor | None = None
    energy_after: float | None = None


@dataclass
class FrameTelemetry:
    """Four-axis (Iso-K, Iso-Work, Iso-Wallclock, Iso-Safety) telemetry for a single frame."""

    exploded: bool = False
    iters_run: int = 0
    wall_ms: float = 0.0
    physics_dat_ms: float = 0.0
    vcycle_tier1_ms: float = 0.0
    gnn_ms: float = 0.0
    secant_ms: float = 0.0
    time_to_eps_ms: float | None = None
    vcycles: int = 0
    tier1_escalations: int = 0
    armijo_rej_escalations: int = 0
    stall_escalations: int = 0
    amg_builds: int = 0
    pcg_iters: int = 0
    pcg_col_iters: int = 0
    energy_evals: int = 0
    grad_evals: int = 0
    direct_fast_evals: int = 0
    direct_energy_reuses: int = 0
    full_evals: int = 0
    line_search_calls: int = 0
    global_cap_applied: int = 0
    fd_hvps: int = 0
    exact_hvps: int = 0
    history_subspace_attempts: int = 0
    history_subspace_accepts: int = 0
    tier0_first_try_accepts: int = 0
    tier0_accepts: int = 0
    tier0_rejects: int = 0
    dat_clip_frac_mean: float = 0.0
    dat_refreshes: int = 0


__all__ = [
    "FrameTelemetry",
    "OptimizerState",
    "OracleEval",
    "PhysicsState",
    "ProjectionResult",
    "StepTrace",
]
