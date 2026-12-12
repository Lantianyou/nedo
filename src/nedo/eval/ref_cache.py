"""Shared momentum diagnostics retained for the locked ``bench_v2`` evaluation harness."""
from __future__ import annotations

import torch

from ..physics.coupled import CoupledSystem


@torch.no_grad()
def compute_coupled_momenta(
    sys_c: CoupledSystem, x: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Compute total linear momentum P (3,), angular momentum L around CoM (3,), and total mass M."""
    pos_parts: list[torch.Tensor] = []
    vel_parts: list[torch.Tensor] = []
    mass_parts: list[torch.Tensor] = []

    if sys_c.abd is not None:
        sl = sys_c.slices["abd"].sl
        q = x[sl].reshape(sys_c.abd.num_bodies, 4, 3)
        qv = v[sl].reshape(sys_c.abd.num_bodies, 4, 3)
        pos_parts.append(q[:, 0, :])
        vel_parts.append(qv[:, 0, :])
        mass_parts.append(sys_c.abd.masses.to(device=x.device, dtype=x.dtype))

    if sys_c.tet is not None:
        sl = sys_c.slices["tet"].sl
        pos_parts.append(x[sl])
        vel_parts.append(v[sl])
        mass_parts.append(sys_c.tet.vertex_mass.to(device=x.device, dtype=x.dtype))

    if sys_c.cloth_model is not None:
        sl = sys_c.slices["cloth"].sl
        pos_parts.append(x[sl])
        vel_parts.append(v[sl])
        mass_parts.append(sys_c.cloth_model.vertex_mass.to(device=x.device, dtype=x.dtype))

    if sys_c.rod is not None:
        sl = sys_c.slices["rod"].sl
        pos_parts.append(x[sl])
        vel_parts.append(v[sl])
        mass_parts.append(sys_c.rod.vertex_mass.to(device=x.device, dtype=x.dtype))

    all_p = torch.cat(pos_parts, dim=0)
    all_v = torch.cat(vel_parts, dim=0)
    all_m = torch.cat(mass_parts, dim=0)
    m_tot = float(all_m.sum().item())
    if m_tot <= 1e-12:
        z = torch.zeros(3, device=x.device, dtype=torch.float64)
        return z, z, 0.0

    m64 = all_m.double().unsqueeze(-1)
    p64 = all_p.double()
    v64 = all_v.double()
    lin_p = (m64 * v64).sum(dim=0)
    com = (m64 * p64).sum(dim=0) / m_tot
    ang_l = torch.linalg.cross(p64 - com.unsqueeze(0), m64 * v64, dim=-1).sum(dim=0)

    if sys_c.abd is not None:
        sl = sys_c.slices["abd"].sl
        q = x[sl].reshape(sys_c.abd.num_bodies, 4, 3).double()
        qv = v[sl].reshape(sys_c.abd.num_bodies, 4, 3).double()
        lengths = sys_c.abd.lengths.to(device=x.device, dtype=torch.float64)
        ext = sys_c.abd.extents.to(device=x.device, dtype=torch.float64)
        m_b = sys_c.abd.masses.to(device=x.device, dtype=torch.float64)
        a_cols = (q[:, 1:4, :] - q[:, 0:1, :]) / lengths.view(-1, 1, 1).clamp_min(1e-8)
        da_cols = (qv[:, 1:4, :] - qv[:, 0:1, :]) / lengths.view(-1, 1, 1).clamp_min(1e-8)
        j_axis = m_b.unsqueeze(-1) * (ext**2) / 12.0
        for k in range(3):
            ang_l = ang_l + (
                j_axis[:, k].unsqueeze(-1) * torch.linalg.cross(a_cols[:, k, :], da_cols[:, k, :], dim=-1)
            ).sum(dim=0)

    return lin_p, ang_l, m_tot
