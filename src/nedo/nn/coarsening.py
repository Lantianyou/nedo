"""Deterministic MIS-1 and stiffness-aware algebraic multigrid (AMG) graph coarsening."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .network import MeshGraph

COARSEN_PASSES = 2


def _coarsen_once(
    src: torch.Tensor, dst: torch.Tensor, num_vertices: int,
) -> tuple[torch.Tensor, int, torch.Tensor, torch.Tensor]:
    """Deterministic parallel greedy MIS-1 graph coarsening on GPU/CPU."""
    device = src.device
    if num_vertices == 0:
        empty = torch.empty(0, dtype=torch.int64, device=device)
        return empty, 0, empty, empty
    if num_vertices >= (1 << 24):
        raise ValueError(f"MIS coarsening supports up to {(1 << 24) - 1} vertices, got {num_vertices}")

    mask = src != dst
    src = src[mask].to(torch.int64)
    dst = dst[mask].to(torch.int64)

    idx = torch.arange(num_vertices, device=device, dtype=torch.int64)
    h = (idx * 2654435761) & 0xFFFFFFFF
    priority = (h << 24) | idx

    assigned = torch.full((num_vertices,), -1, dtype=torch.int64, device=device)
    has_edges = src.numel() > 0

    for _ in range(64):
        unassigned = assigned < 0
        if not bool(unassigned.any()):
            break
        if has_edges:
            e_active = unassigned[src] & unassigned[dst]
            max_nbr = torch.full((num_vertices,), -1, dtype=torch.int64, device=device)
            if bool(e_active.any()):
                max_nbr.scatter_reduce_(0, dst[e_active], priority[src[e_active]], reduce="amax", include_self=True)
            seeds = unassigned & (priority > max_nbr)
        else:
            seeds = unassigned

        seed_ids = seeds.nonzero().flatten()
        assigned[seed_ids] = seed_ids

        if has_edges:
            e_from_seed = seeds[src] & (assigned[dst] < 0)
            if bool(e_from_seed.any()):
                best_seed_prio = torch.full((num_vertices,), -1, dtype=torch.int64, device=device)
                best_seed_prio.scatter_reduce_(
                    0, dst[e_from_seed], priority[src[e_from_seed]], reduce="amax", include_self=True,
                )
                covered = (assigned < 0) & (best_seed_prio >= 0)
                assigned[covered] = best_seed_prio[covered] & 0xFFFFFF

    remaining = assigned < 0
    if bool(remaining.any()):
        rem_ids = remaining.nonzero().flatten()
        assigned[rem_ids] = rem_ids

    unique_seeds, fine_to_coarse = torch.unique(assigned, return_inverse=True)
    num_coarse = int(unique_seeds.numel())

    if has_edges:
        c_src = fine_to_coarse[src]
        c_dst = fine_to_coarse[dst]
        c_mask = c_src != c_dst
        if bool(c_mask.any()):
            pairs = torch.unique(torch.stack((c_src[c_mask], c_dst[c_mask]), dim=1), dim=0)
            c_src, c_dst = pairs[:, 0], pairs[:, 1]
        else:
            c_src = c_src[:0]
            c_dst = c_dst[:0]
    else:
        c_src = src[:0]
        c_dst = dst[:0]
    return fine_to_coarse, num_coarse, c_src, c_dst


@dataclass(frozen=True)
class MultigridMeshGraph(MeshGraph):
    """Fine MeshGraph augmented with deterministic MIS / stiffness-AMG coarsening, restriction, and prolongation."""

    coarse: MeshGraph | None = None
    fine_to_coarse: torch.Tensor | None = None
    restrict_members: torch.Tensor | None = None
    restrict_row_ptr: torch.Tensor | None = None

    @classmethod
    def build(
        cls,
        edges: torch.Tensor,
        vertices: int,
        *,
        coarse_levels: int = COARSEN_PASSES,
        coarsen_mode: str = "fixed",
        target_coarsen_ratio: float = 10.0,
        vertex_stiffness: torch.Tensor | None = None,
        amg_ratio_threshold: float = 10.0,
    ) -> MultigridMeshGraph:
        base = MeshGraph.build(edges, vertices)
        if vertices <= 1:
            return cls(base.neighbors, base.row_ptr)

        sources, destinations = edges
        agg_src, agg_dst = sources, destinations
        if coarsen_mode == "stiffness_amg" and vertex_stiffness is not None:
            st = vertex_stiffness.detach().float().clamp_min(1e-12)
            s_u = st[sources]
            s_v = st[destinations]
            ratio = torch.maximum(s_u, s_v) / torch.minimum(s_u, s_v)
            strong = (sources != destinations) & (ratio <= float(amg_ratio_threshold))
            agg_src, agg_dst = sources[strong], destinations[strong]

        f2c, n_coarse, c_src, c_dst = _coarsen_once(agg_src, agg_dst, vertices)
        for _ in range(1, max(coarse_levels, 1)):
            if n_coarse <= 32:
                break
            if coarsen_mode in ("adaptive_ratio", "stiffness_amg") and (vertices / max(n_coarse, 1)) >= float(
                target_coarsen_ratio
            ):
                break
            m2c, n_next, c_src, c_dst = _coarsen_once(c_src, c_dst, n_coarse)
            if n_next >= n_coarse:
                break
            if coarsen_mode in ("adaptive_ratio", "stiffness_amg") and n_next < 16:
                break
            f2c = m2c[f2c]
            n_coarse = n_next

        all_mask = sources != destinations
        if bool(all_mask.any()):
            ac_src = f2c[sources[all_mask]]
            ac_dst = f2c[destinations[all_mask]]
            ac_diff = ac_src != ac_dst
            if bool(ac_diff.any()):
                pairs = torch.unique(torch.stack((ac_src[ac_diff], ac_dst[ac_diff]), dim=1), dim=0)
                c_src, c_dst = pairs[:, 0], pairs[:, 1]
            else:
                c_src = ac_src[:0]
                c_dst = ac_dst[:0]

        c_loops = torch.arange(n_coarse, device=edges.device, dtype=torch.int64).expand(2, -1)
        if c_src.numel() > 0:
            c_edges = torch.cat((torch.stack((c_src, c_dst), dim=0), c_loops), dim=1)
        else:
            c_edges = c_loops
        coarse_graph = MeshGraph.build(c_edges, n_coarse)

        restrict_members = f2c.argsort(stable=True)
        c_counts = torch.bincount(f2c, minlength=n_coarse)
        restrict_row_ptr = torch.cat((c_counts.new_zeros(1), c_counts.cumsum(0)))
        return cls(
            neighbors=base.neighbors,
            row_ptr=base.row_ptr,
            coarse=coarse_graph,
            fine_to_coarse=f2c,
            restrict_members=restrict_members,
            restrict_row_ptr=restrict_row_ptr,
        )

    def restrict(self, values: torch.Tensor) -> torch.Tensor:
        assert self.restrict_members is not None and self.restrict_row_ptr is not None
        mean = torch.nn.functional.embedding_bag(
            self.restrict_members, values.flatten(1).float(), self.restrict_row_ptr,
            mode="mean", include_last_offset=True,
        )
        return mean.to(values.dtype).reshape(-1, *values.shape[1:])

    def prolongate(self, coarse_values: torch.Tensor) -> torch.Tensor:
        assert self.fine_to_coarse is not None
        return coarse_values[self.fine_to_coarse]


def join_multigrid_graphs(graphs: list[MeshGraph]) -> MeshGraph:
    """Pack a list of MeshGraph or MultigridMeshGraph instances into a single disjoint graph."""
    if not graphs:
        raise ValueError("join_multigrid_graphs requires at least one graph")
    has_coarse_flags = [getattr(g, "coarse", None) is not None for g in graphs]
    if any(has_coarse_flags) and not all(has_coarse_flags):
        raise ValueError("Cannot join a mix of flat MeshGraph and coarsened MultigridMeshGraph instances")

    neighbors: list[torch.Tensor] = []
    rows: list[torch.Tensor] = []
    vertices = 0
    edge_count = 0
    has_coarse = bool(graphs) and has_coarse_flags[0]
    coarse_graphs: list[MeshGraph] = []
    f2c_list: list[torch.Tensor] = []
    r_members: list[torch.Tensor] = []
    r_rows: list[torch.Tensor] = []
    coarse_vertices = 0

    for graph in graphs:
        nv = len(graph.row_ptr) - 1
        ne = len(graph.neighbors)
        neighbors.append(graph.neighbors + vertices)
        rows.append(graph.row_ptr[:-1] + edge_count)
        if has_coarse:
            assert isinstance(graph, MultigridMeshGraph)
            assert graph.coarse is not None and graph.fine_to_coarse is not None
            assert graph.restrict_members is not None and graph.restrict_row_ptr is not None
            nc = len(graph.coarse.row_ptr) - 1
            coarse_graphs.append(graph.coarse)
            f2c_list.append(graph.fine_to_coarse + coarse_vertices)
            r_members.append(graph.restrict_members + vertices)
            r_rows.append(graph.restrict_row_ptr[:-1] + vertices)
            coarse_vertices += nc
        vertices += nv
        edge_count += ne

    rows.append(graphs[-1].row_ptr.new_full((1,), edge_count))
    if not has_coarse:
        return MeshGraph(torch.cat(neighbors), torch.cat(rows))
    last_mg = graphs[-1]
    assert isinstance(last_mg, MultigridMeshGraph) and last_mg.restrict_row_ptr is not None
    r_rows.append(last_mg.restrict_row_ptr.new_full((1,), vertices))
    return MultigridMeshGraph(
        torch.cat(neighbors),
        torch.cat(rows),
        coarse=join_multigrid_graphs(coarse_graphs),
        fine_to_coarse=torch.cat(f2c_list),
        restrict_members=torch.cat(r_members),
        restrict_row_ptr=torch.cat(r_rows),
    )


__all__ = ["COARSEN_PASSES", "MultigridMeshGraph", "join_multigrid_graphs"]
