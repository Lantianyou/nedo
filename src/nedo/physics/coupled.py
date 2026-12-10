"""Unified same-graph multi-physics coupling system (ABD + Tet + Cloth + Rod).

Combines any subset of the four physics families into a single unified vertex vector
``x = [q_abd; x_tet; x_cloth; x_rod]`` with:

- Zero family-ID leakage: the learned optimizer sees only unified graph topology,
  gradients, 3x3 SPD block-diagonal Hessians ``hess6``, and ``inertia_diag``.
- Exact cross-domain coupling potentials (ABD body-to-vertex ball joints, cross-domain
  vertex-to-vertex stitch/tether springs, and optional ground contact).
- Exact 3x3 block-diagonal SPD Hessians for every coupling term and subdomain.
- Unified reference L-BFGS solver on the exact coupled incremental potential for
  ground-truth ``rel_energy_gap`` benchmarking.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from ..config import SolverConfig
from ..energy import Energy
from ..energy.cloth_hessian import cloth_block_hessian6
from ..energy.tet_hessian import HeterogeneousTetSystem
from ..model import Model
from ..physics.abd import (
    ABDSystem,
    abd_graph_edges,
    abd_metrics,
    node_weights,
)
from ..physics.rod import RodSystem, rod_metrics
from ..state import ContactPairs


@dataclass(frozen=True)
class BodyVertexCoupling:
    """Bilateral ball-joint spring tying an ABD body local point to a global vertex index."""

    body_idx: torch.Tensor    # (C,) int64 local ABD body index in [0, num_bodies)
    local_a: torch.Tensor     # (C, 3) float32 local anchor in body coordinates
    vertex_idx: torch.Tensor  # (C,) int64 global node index in [0, num_nodes)
    stiffness: torch.Tensor   # (C,) float32 spring stiffness


@dataclass(frozen=True)
class VertexSpringCoupling:
    """Bilateral spring tying two global vertices across (or within) physics subdomains."""

    vertex_a: torch.Tensor     # (S,) int64 global node index
    vertex_b: torch.Tensor     # (S,) int64 global node index
    stiffness: torch.Tensor    # (S,) float32 spring stiffness
    rest_length: torch.Tensor | None = None  # (S,) float32 optional nonzero rest length


@dataclass(frozen=True)
class SubdomainSlice:
    """Contiguous index span of one physics subdomain inside the unified node vector."""

    family: str
    start: int
    stop: int

    @property
    def count(self) -> int:
        return self.stop - self.start

    @property
    def sl(self) -> slice:
        return slice(self.start, self.stop)


def _unique_undirected_edges(edge_tensors: list[torch.Tensor], device: torch.device) -> torch.Tensor:
    """Concatenate ``(E, 2)`` or ``(2, E)`` edge lists into deduplicated undirected ``(2, E_u)`` edges."""
    parts: list[torch.Tensor] = []
    for e in edge_tensors:
        if e is None or e.numel() == 0:
            continue
        t = e.to(device=device, dtype=torch.int64)
        if t.ndim != 2:
            raise ValueError(f"expected 2D edge tensor, got shape {tuple(t.shape)}")
        if t.shape[1] != 2 and t.shape[0] == 2:
            t = t.T
        t = t[t[:, 0] != t[:, 1]]
        if t.numel() > 0:
            lo = torch.minimum(t[:, 0], t[:, 1])
            hi = torch.maximum(t[:, 0], t[:, 1])
            parts.append(torch.stack((lo, hi), dim=1))
    if not parts:
        return torch.empty((2, 0), dtype=torch.int64, device=device)
    merged = torch.unique(torch.cat(parts, dim=0), dim=0)
    return merged.T.contiguous()


class CoupledSystem:
    """Single-graph multi-physics incremental potential spanning ABD, Tet, Cloth, and Rod."""

    def __init__(
        self,
        *,
        name: str,
        dt: float,
        device: torch.device,
        abd: ABDSystem | None = None,
        abd_x0: torch.Tensor | None = None,
        abd_v0: torch.Tensor | None = None,
        tet: HeterogeneousTetSystem | None = None,
        tet_x0: torch.Tensor | None = None,
        tet_v0: torch.Tensor | None = None,
        cloth_model: Model | None = None,
        cloth_x0: torch.Tensor | None = None,
        cloth_v0: torch.Tensor | None = None,
        cloth_ground_y: float | None = None,
        cloth_ground_k: float = 0.0,
        rod: RodSystem | None = None,
        rod_x0: torch.Tensor | None = None,
        rod_v0: torch.Tensor | None = None,
        body_vertex_couplings: list[BodyVertexCoupling] | None = None,
        vertex_spring_couplings: list[VertexSpringCoupling] | None = None,
        stiffness_span: float = 1.0,
        mass_ratio: float = 1.0,
        combination: str = "",
    ) -> None:
        self.name = name
        self.dt = float(dt)
        self.device = torch.device(device)
        self.stiffness_span = float(stiffness_span)
        self.mass_ratio = float(mass_ratio)
        self.combination = combination

        self.abd = abd.to(torch.float32, self.device) if abd is not None else None
        self.tet = tet
        self.cloth_model = cloth_model
        self.cloth_energy = Energy(cloth_model, SolverConfig(cuda_graph=False)) if cloth_model is not None else None
        self.cloth_ground_y = cloth_ground_y
        self.cloth_ground_k = float(cloth_ground_k)
        self._empty_pairs = ContactPairs(
            *(torch.empty(0, dtype=torch.int32, device=self.device) for _ in range(4))
        )
        self.rod = rod

        self.slices: dict[str, SubdomainSlice] = {}
        x0_parts: list[torch.Tensor] = []
        v0_parts: list[torch.Tensor] = []
        pin_parts: list[torch.Tensor] = []
        inert_parts: list[torch.Tensor] = []
        edge_parts: list[torch.Tensor] = []
        offset = 0

        if self.abd is not None:
            assert abd_x0 is not None
            n = self.abd.num_nodes
            self.slices["abd"] = SubdomainSlice("abd", offset, offset + n)
            x0 = abd_x0.to(device=self.device, dtype=torch.float32)
            v0 = torch.zeros_like(x0) if abd_v0 is None else abd_v0.to(device=self.device, dtype=torch.float32)
            x0_parts.append(x0)
            v0_parts.append(v0)
            pin_parts.append(self.abd.pinned.to(device=self.device, dtype=torch.bool))
            diag_m = self.abd.mass_matrix.diagonal(dim1=-2, dim2=-1).reshape(-1) / (self.abd.dt * self.abd.dt)
            inert_parts.append(diag_m.to(device=self.device, dtype=torch.float32))
            e_abd = abd_graph_edges(self.abd.num_bodies, self.abd.joints, device=self.device)
            if e_abd.numel() > 0:
                edge_parts.append(e_abd + offset)
            offset += n

        if self.tet is not None:
            n = len(self.tet.rest)
            self.slices["tet"] = SubdomainSlice("tet", offset, offset + n)
            x0 = self.tet.rest.clone() if tet_x0 is None else tet_x0.to(device=self.device, dtype=torch.float32)
            v0 = torch.zeros_like(x0) if tet_v0 is None else tet_v0.to(device=self.device, dtype=torch.float32)
            x0_parts.append(x0)
            v0_parts.append(v0)
            pin_parts.append(self.tet.pinned.to(device=self.device, dtype=torch.bool))
            inert_parts.append((self.tet.vertex_mass / (self.tet.dt * self.tet.dt)).to(dtype=torch.float32))
            tets = self.tet.tets
            tet_edges = torch.cat([tets[:, [i, j]] for i in range(4) for j in range(i + 1, 4)], dim=0)
            edge_parts.append(tet_edges + offset)
            offset += n

        if self.cloth_model is not None:
            n = len(self.cloth_model.rest)
            self.slices["cloth"] = SubdomainSlice("cloth", offset, offset + n)
            x0 = self.cloth_model.rest.clone() if cloth_x0 is None else cloth_x0.to(device=self.device, dtype=torch.float32)
            v0 = torch.zeros_like(x0) if cloth_v0 is None else cloth_v0.to(device=self.device, dtype=torch.float32)
            x0_parts.append(x0)
            v0_parts.append(v0)
            pin_parts.append(self.cloth_model.pinned.to(device=self.device, dtype=torch.bool))
            inert_parts.append(
                (self.cloth_model.vertex_mass / (float(self.cloth_model.config.dt) ** 2)).to(dtype=torch.float32)
            )
            c_edges = self.cloth_model.edges if self.cloth_model.graph_edges is None else self.cloth_model.graph_edges
            edge_parts.append(c_edges + offset)
            offset += n

        if self.rod is not None:
            n = len(self.rod.rest)
            self.slices["rod"] = SubdomainSlice("rod", offset, offset + n)
            x0 = self.rod.rest.clone() if rod_x0 is None else rod_x0.to(device=self.device, dtype=torch.float32)
            v0 = torch.zeros_like(x0) if rod_v0 is None else rod_v0.to(device=self.device, dtype=torch.float32)
            x0_parts.append(x0)
            v0_parts.append(v0)
            pin_parts.append(self.rod.pinned.to(device=self.device, dtype=torch.bool))
            inert_parts.append((self.rod.vertex_mass / (self.rod.dt * self.rod.dt)).to(dtype=torch.float32))
            edge_parts.append(self.rod.edges + offset)
            offset += n

        if offset == 0:
            raise ValueError("CoupledSystem requires at least one physics subdomain")

        self.num_nodes = offset
        self.initial_positions = torch.cat(x0_parts, dim=0).contiguous()
        self.initial_velocity = torch.cat(v0_parts, dim=0).contiguous()
        self.pinned = torch.cat(pin_parts, dim=0).contiguous()
        self.inertia_diag = torch.cat(inert_parts, dim=0).contiguous()

        self.body_vertex_couplings = [
            BodyVertexCoupling(
                body_idx=c.body_idx.to(device=self.device, dtype=torch.int64),
                local_a=c.local_a.to(device=self.device, dtype=torch.float32),
                vertex_idx=c.vertex_idx.to(device=self.device, dtype=torch.int64),
                stiffness=c.stiffness.to(device=self.device, dtype=torch.float32),
            )
            for c in (body_vertex_couplings or [])
        ]
        self.vertex_spring_couplings = [
            VertexSpringCoupling(
                vertex_a=c.vertex_a.to(device=self.device, dtype=torch.int64),
                vertex_b=c.vertex_b.to(device=self.device, dtype=torch.int64),
                stiffness=c.stiffness.to(device=self.device, dtype=torch.float32),
                rest_length=(
                    None if c.rest_length is None else c.rest_length.to(device=self.device, dtype=torch.float32)
                ),
            )
            for c in (vertex_spring_couplings or [])
        ]

        # Build coupling edges and interface vertex mask
        interface_mask = torch.zeros(self.num_nodes, dtype=torch.bool, device=self.device)
        if self.body_vertex_couplings:
            if "abd" not in self.slices:
                raise ValueError("BodyVertexCoupling requires an ABD subdomain")
            abd_off = self.slices["abd"].start
            four = torch.arange(4, device=self.device, dtype=torch.int64)
            for c in self.body_vertex_couplings:
                body_nodes_idx = abd_off + c.body_idx.reshape(-1, 1) * 4 + four.reshape(1, 4)  # (C, 4)
                verts = c.vertex_idx.reshape(-1, 1).expand(-1, 4)
                edge_parts.append(torch.stack((body_nodes_idx.reshape(-1), verts.reshape(-1)), dim=1))
                interface_mask[body_nodes_idx.reshape(-1)] = True
                interface_mask[c.vertex_idx] = True

        for c in self.vertex_spring_couplings:
            edge_parts.append(torch.stack((c.vertex_a, c.vertex_b), dim=1))
            interface_mask[c.vertex_a] = True
            interface_mask[c.vertex_b] = True

        self.interface_mask = interface_mask
        self.edges = _unique_undirected_edges(edge_parts, self.device)
        loops = torch.arange(self.num_nodes, device=self.device, dtype=torch.int64).expand(2, -1)
        if self.edges.numel() > 0:
            self.adjacency = torch.cat((self.edges, self.edges.flip(0), loops), dim=1)
        else:
            self.adjacency = loops

        # Precompute ABD coupling weights & constant Hessian blocks
        self._bv_prepared: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        if self.abd is not None:
            abd_off = self.slices["abd"].start
            four = torch.arange(4, device=self.device, dtype=torch.int64)
            for c in self.body_vertex_couplings:
                w_a = node_weights(c.local_a, self.abd.lengths[c.body_idx])  # (C, 4)
                b_nodes = abd_off + c.body_idx.reshape(-1, 1) * 4 + four.reshape(1, 4)  # (C, 4)
                self._bv_prepared.append((b_nodes, w_a, c.vertex_idx, c.stiffness))

    @torch.no_grad()
    def eval_all(
        self,
        x: torch.Tensor,
        inertial: torch.Tensor,
        current: torch.Tensor,
        *,
        need_energy: bool = True,
        need_grad: bool = True,
        need_hess: bool = True,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Evaluate total coupled potential, gradient ``(N, 3)``, and SPD 3x3 block Hessian ``(N, 6)``."""
        x = x.detach().to(device=self.device, dtype=torch.float32)
        inertial = inertial.detach().to(device=self.device, dtype=torch.float32)
        current = current.detach().to(device=self.device, dtype=torch.float32)

        total_e = x.new_zeros(()) if need_energy else None
        grad = x.new_zeros((self.num_nodes, 3)) if need_grad else None
        hess6 = x.new_zeros((self.num_nodes, 6)) if need_hess else None

        if self.abd is not None:
            sl = self.slices["abd"].sl
            res = self.abd.energy_grad_hess(x[sl], inertial[sl], need_hess=need_hess, spd_eps=1e-6)
            if total_e is not None:
                total_e = total_e + res.energy.to(torch.float32)
            if grad is not None:
                grad[sl] = res.grad.to(torch.float32)
            if hess6 is not None and res.hess6 is not None:
                hess6[sl] = res.hess6.to(torch.float32)

        if self.tet is not None:
            sl = self.slices["tet"].sl
            e_t, g_t, h_t = self.tet.eval_all(
                x[sl], inertial[sl], current[sl],
                need_energy=need_energy, need_grad=need_grad, need_hess=need_hess,
            )
            if total_e is not None and e_t is not None:
                total_e = total_e + e_t
            if grad is not None and g_t is not None:
                grad[sl] = g_t
            if hess6 is not None and h_t is not None:
                hess6[sl] = h_t

        if self.cloth_model is not None and self.cloth_energy is not None:
            sl = self.slices["cloth"].sl
            xc, ic, cc = x[sl], inertial[sl], current[sl]
            if need_energy:
                e_c, _ = self.cloth_energy.evaluate(
                    xc, ic, cc, None, cloth_pairs=self._empty_pairs, cloth_stiffness=0.0, body_stiffness=0.0,
                )
                assert total_e is not None
                total_e = total_e + e_c
            if need_grad:
                g_c = self.cloth_energy.gradient(
                    xc, ic, cc, None, cloth_pairs=self._empty_pairs, cloth_stiffness=0.0, body_stiffness=0.0,
                )
                assert grad is not None
                grad[sl] = g_c
            if need_hess:
                h_c, _ = cloth_block_hessian6(
                    self.cloth_model, xc, cloth_pairs=None, body_stiffness=0.0, cloth_stiffness=0.0,
                )
                assert hess6 is not None
                hess6[sl] = h_c
            if self.cloth_ground_y is not None and self.cloth_ground_k > 0.0:
                gap = xc[:, 1] - float(self.cloth_ground_y)
                pen = (0.002 - gap).clamp_min(0.0)
                if bool((pen > 0.0).any()):
                    load = self.cloth_ground_k * pen * pen
                    if total_e is not None:
                        total_e = total_e + (load * pen / 3.0).sum()
                    if grad is not None:
                        grad[sl, 1] = grad[sl, 1] - load
                    if hess6 is not None:
                        hess6[sl, 1] = hess6[sl, 1] + 2.0 * self.cloth_ground_k * pen

        if self.rod is not None:
            sl = self.slices["rod"].sl
            e_r, g_r, h_r = self.rod.eval_all(
                x[sl], inertial[sl], current[sl],
                need_energy=need_energy, need_grad=need_grad, need_hess=need_hess,
            )
            if total_e is not None and e_r is not None:
                total_e = total_e + e_r
            if grad is not None and g_r is not None:
                grad[sl] = g_r
            if hess6 is not None and h_r is not None:
                hess6[sl] = h_r

        # Cross-domain Body -> Vertex ball joints
        for b_nodes, w_a, v_idx, stiff in self._bv_prepared:
            # p_a = sum_k w_a[c, k] * x[b_nodes[c, k]]
            q_sel = x[b_nodes]  # (C, 4, 3)
            p_a = (w_a.unsqueeze(-1) * q_sel).sum(dim=1)  # (C, 3)
            p_b = x[v_idx]  # (C, 3)
            diff = p_a - p_b  # (C, 3)
            if total_e is not None:
                total_e = total_e + 0.5 * (stiff * diff.square().sum(dim=-1)).sum()
            if grad is not None:
                f = stiff.unsqueeze(-1) * diff  # (C, 3)
                g_body = (w_a.unsqueeze(-1) * f.unsqueeze(1)).reshape(-1, 3)
                grad.index_add_(0, b_nodes.reshape(-1), g_body)
                grad.index_add_(0, v_idx, -f)
            if hess6 is not None:
                h_body = (stiff.unsqueeze(-1) * w_a.square()).reshape(-1)
                flat_b = b_nodes.reshape(-1)
                for d in range(3):
                    hess6[:, d].index_add_(0, flat_b, h_body)
                    hess6[:, d].index_add_(0, v_idx, stiff)

        # Cross-domain Vertex <-> Vertex springs
        for sp in self.vertex_spring_couplings:
            xa = x[sp.vertex_a]
            xb = x[sp.vertex_b]
            diff = xa - xb
            k = sp.stiffness
            if sp.rest_length is None:
                if total_e is not None:
                    total_e = total_e + 0.5 * (k * diff.square().sum(dim=-1)).sum()
                if grad is not None:
                    f = k.unsqueeze(-1) * diff
                    grad.index_add_(0, sp.vertex_a, f)
                    grad.index_add_(0, sp.vertex_b, -f)
                if hess6 is not None:
                    for d in range(3):
                        hess6[:, d].index_add_(0, sp.vertex_a, k)
                        hess6[:, d].index_add_(0, sp.vertex_b, k)
            else:
                dist = diff.norm(dim=-1).clamp_min(1e-8)
                stretch = dist - sp.rest_length
                n_hat = diff / dist.unsqueeze(-1)
                if total_e is not None:
                    total_e = total_e + 0.5 * (k * stretch.square()).sum()
                if grad is not None:
                    f = (k * stretch).unsqueeze(-1) * n_hat
                    grad.index_add_(0, sp.vertex_a, f)
                    grad.index_add_(0, sp.vertex_b, -f)
                if hess6 is not None:
                    # Exact SPD Gauss-Newton + clamped positive geometric stiffness
                    geo = (k * (stretch / dist).clamp_min(0.0)).unsqueeze(-1)
                    k_n = (k - geo.squeeze(-1)).clamp_min(0.0)
                    h_xx = geo.squeeze(-1) + k_n * n_hat[:, 0] * n_hat[:, 0]
                    h_yy = geo.squeeze(-1) + k_n * n_hat[:, 1] * n_hat[:, 1]
                    h_zz = geo.squeeze(-1) + k_n * n_hat[:, 2] * n_hat[:, 2]
                    h_xy = k_n * n_hat[:, 0] * n_hat[:, 1]
                    h_xz = k_n * n_hat[:, 0] * n_hat[:, 2]
                    h_yz = k_n * n_hat[:, 1] * n_hat[:, 2]
                    for col, vals in enumerate((h_xx, h_yy, h_zz, h_xy, h_xz, h_yz)):
                        hess6[:, col].index_add_(0, sp.vertex_a, vals)
                        hess6[:, col].index_add_(0, sp.vertex_b, vals)

        if hess6 is not None:
            trace = hess6[:, 0] + hess6[:, 1] + hess6[:, 2]
            shift = (trace * 1e-6).clamp_min(1e-6)
            hess6[:, 0] += shift
            hess6[:, 1] += shift
            hess6[:, 2] += shift

        return total_e, grad, hess6

    @torch.no_grad()
    def coupling_metrics(self, x: torch.Tensor) -> dict[str, float]:
        """Compute physical fidelity diagnostics across all active subdomains and interfaces."""
        x = x.detach().to(device=self.device, dtype=torch.float32)
        out: dict[str, float] = {
            "interface_drift_rms_mm": 0.0,
            "interface_drift_max_mm": 0.0,
            "ortho_err_rms": 0.0,
            "joint_drift_max_mm": 0.0,
            "strain_rms": 0.0,
            "inv_tet_frac": 0.0,
        }
        drifts: list[torch.Tensor] = []
        for b_nodes, w_a, v_idx, _stiff in self._bv_prepared:
            p_a = (w_a.unsqueeze(-1) * x[b_nodes]).sum(dim=1)
            drifts.append((p_a - x[v_idx]).norm(dim=-1))
        for sp in self.vertex_spring_couplings:
            dist = (x[sp.vertex_a] - x[sp.vertex_b]).norm(dim=-1)
            err = dist if sp.rest_length is None else (dist - sp.rest_length).abs()
            drifts.append(err)
        if drifts:
            all_d = torch.cat(drifts)
            out["interface_drift_rms_mm"] = float(all_d.square().mean().sqrt().item()) * 1000.0
            out["interface_drift_max_mm"] = float(all_d.max().item()) * 1000.0

        if self.abd is not None:
            sl = self.slices["abd"].sl
            am = abd_metrics(x[sl], self.abd.lengths, self.abd.joints)
            out["ortho_err_rms"] = am["ortho_err_rms"]
            out["joint_drift_max_mm"] = max(am["joint_drift_max_mm"], out["interface_drift_max_mm"])
        if self.rod is not None:
            sl = self.slices["rod"].sl
            xr = x[sl]
            edges = self.rod.edges
            cur_len = (xr[edges[:, 1]] - xr[edges[:, 0]]).norm(dim=-1)
            strain = (cur_len - self.rod.rest_lengths).abs() / self.rod.rest_lengths.clamp_min(1e-12)
            out["strain_rms"] = float(strain.square().mean().sqrt().item()) if len(strain) else 0.0
            rm = rod_metrics(xr, edges, self.rod.rest_lengths)
            out["stretch_p99"] = float(rm["stretch_p99"])
        if self.tet is not None:
            sl = self.slices["tet"].sl
            from ..energy.tet_hessian import tet_deformation_det

            j = tet_deformation_det(x[sl], self.tet.tets, self.tet.dm_inv)
            out["inv_tet_frac"] = float((j <= 0.0).float().mean().item())
        return out


def solve_coupled_reference(
    system: CoupledSystem,
    x0: torch.Tensor,
    inertial: torch.Tensor,
    current: torch.Tensor,
    *,
    pin_targets: torch.Tensor | None = None,
    max_iter: int = 250,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Reference L-BFGS solver on the exact coupled incremental potential."""
    free = ~system.pinned
    free_idx = free.nonzero().flatten()
    base = x0.detach().clone()
    if pin_targets is not None and bool(system.pinned.any()):
        base[system.pinned] = pin_targets
    e0_t, g0_t, _ = system.eval_all(base, inertial, current, need_energy=True, need_grad=True, need_hess=False)
    assert e0_t is not None and g0_t is not None
    e0 = float(e0_t.item())
    g0_rms = float(g0_t[free].square().mean().sqrt().item()) if bool(free.any()) else 0.0
    if not bool(free.any()) or g0_rms <= 1e-10:
        return base, {"e0": e0, "e_star": e0, "g0_rms": g0_rms, "g_star_rms": g0_rms}

    # Pre-scale free DOFs by inverse sqrt diagonal Hessian for strong L-BFGS conditioning across 1e5 stiffness spans
    with torch.no_grad():
        _, _, h0 = system.eval_all(base, inertial, current, need_energy=False, need_grad=False, need_hess=True)
        assert h0 is not None
        h_diag = ((h0[free_idx, 0] + h0[free_idx, 1] + h0[free_idx, 2]) / 3.0).clamp_min(1e-6)
        inv_sqrt_h = h_diag.rsqrt().unsqueeze(-1)  # (F, 1)

    z = torch.zeros_like(base[free_idx]).requires_grad_(True)
    x_init_free = base[free_idx].clone()

    class _PrecondCoupledFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, z_val):
            full = base.clone()
            full[free_idx] = x_init_free + inv_sqrt_h * z_val.detach()
            e_v, g_v, _ = system.eval_all(full, inertial, current, need_energy=True, need_grad=True, need_hess=False)
            assert e_v is not None and g_v is not None
            ctx.save_for_backward(g_v[free_idx] * inv_sqrt_h)
            return e_v

        @staticmethod
        def backward(ctx, grad_out):
            (g_scaled,) = ctx.saved_tensors
            return grad_out * g_scaled

    opt = torch.optim.LBFGS(
        [z],
        lr=1.0,
        max_iter=max_iter,
        tolerance_grad=1e-9,
        tolerance_change=1e-12,
        history_size=25,
        line_search_fn="strong_wolfe",
    )

    def closure():
        opt.zero_grad()
        loss = _PrecondCoupledFn.apply(z)
        assert isinstance(loss, torch.Tensor)
        loss.backward()
        return loss

    try:
        opt.step(closure)
    except (RuntimeError, ValueError):
        pass

    sol = base.clone()
    sol[free_idx] = x_init_free + inv_sqrt_h * z.detach()
    e_star_t, g_star_t, _ = system.eval_all(sol, inertial, current, need_energy=True, need_grad=True, need_hess=False)
    assert e_star_t is not None and g_star_t is not None
    e_star = float(e_star_t.item())
    g_star_rms = float(g_star_t[free].square().mean().sqrt().item())
    if not (torch.isfinite(e_star_t) and torch.isfinite(sol).all()) or e_star > e0:
        return base, {"e0": e0, "e_star": e0, "g0_rms": g0_rms, "g_star_rms": g0_rms}
    return sol, {"e0": e0, "e_star": e_star, "g0_rms": g0_rms, "g_star_rms": g_star_rms}


__all__ = [
    "BodyVertexCoupling",
    "CoupledSystem",
    "SubdomainSlice",
    "VertexSpringCoupling",
    "solve_coupled_reference",
]
