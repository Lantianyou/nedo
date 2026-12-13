"""Deterministic MIS-1 and stiffness-aware algebraic multigrid (AMG) graph coarsening."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .network import MeshGraph

COARSEN_PASSES = 2


def rodrigues_displacement(omega: torch.Tensor, lever: torch.Tensor) -> torch.Tensor:
    """Exact SO(3) exponential map displacement ``(R(omega) - I) @ lever``, C^inf smooth at ``omega = 0``.

    For any angle ``theta = ||omega||`` (including large steps like 30 deg / 90 deg), ``lever + dx``
    preserves ``||lever||`` and intra-body inner products to floating-point machine precision,
    eliminating the ``0.5 * theta^2 * ||r||`` second-order radial stretch of linearized ``omega x r``.
    """
    w = omega.float()
    r = lever.float()
    theta_sq = (w * w).sum(dim=-1, keepdim=True)
    theta = theta_sq.clamp_min(1e-24).sqrt()
    small = theta_sq < 1e-6
    a = torch.where(
        small,
        1.0 - theta_sq / 6.0 + (theta_sq * theta_sq) / 120.0,
        torch.sin(theta) / theta,
    )
    b = torch.where(
        small,
        0.5 - theta_sq / 24.0 + (theta_sq * theta_sq) / 720.0,
        (1.0 - torch.cos(theta)) / theta_sq.clamp_min(1e-24),
    )
    w_x_r = torch.linalg.cross(w, r, dim=-1)
    w_x_w_x_r = torch.linalg.cross(w, w_x_r, dim=-1)
    return (a * w_x_r + b * w_x_w_x_r).to(lever.dtype)


def _coarsen_once(
    src: torch.Tensor,
    dst: torch.Tensor,
    num_vertices: int,
    *,
    vertex_stiffness: torch.Tensor | None = None,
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
    if vertex_stiffness is not None:
        log_s = vertex_stiffness.detach().float().clamp_min(1e-12).log()
        s_min, s_max = log_s.min(), log_s.max()
        s_norm = ((log_s - s_min) / (s_max - s_min + 1e-6) * 1023.0).to(torch.int64).clamp(0, 1023)
        h = (idx * 2654435761) & 0xFFFF
        priority = (s_norm << 40) | (h << 24) | idx
    else:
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
    vertex_stiffness: torch.Tensor | None = None
    coarse_lengths: tuple[int, ...] | None = None
    coarse_pad_idx: torch.Tensor | None = None
    coarse_pad_mask: torch.Tensor | None = None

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
        is_twin_amg = coarsen_mode == "stiffness_twin_amg"
        is_clique_amg = coarsen_mode in ("stiffness_clique_amg", "stiffness_twin_amg")
        st_fine: torch.Tensor | None = None
        locked_fine: torch.Tensor | None = None
        if coarsen_mode in ("stiffness_amg", "stiffness_clique_amg", "stiffness_twin_amg") and vertex_stiffness is not None:
            st_fine = vertex_stiffness.detach().float().clamp_min(1e-12)
            s_u = st_fine[sources]
            s_v = st_fine[destinations]
            ratio = torch.maximum(s_u, s_v) / torch.minimum(s_u, s_v)
            non_self = sources != destinations
            strong = non_self & (ratio <= float(amg_ratio_threshold))
            if is_clique_amg and bool(non_self.any()):
                # Pure graph-theoretic K_4 / dense clique preservation (zero family IDs):
                # edges sharing >= 2 common neighbors (e.g. hinged ABD K_4 rigid bodies whose
                # intra-body joint/ortho diagonal ratio can reach 100-900x) stay strongly coupled
                # up to 1e3 stiffness ratio, while soft cloth (ratio > 2e3) remains isolated.
                ns_idx = non_self.nonzero().flatten()
                u_ns = sources[ns_idx].to(torch.int64)
                v_ns = destinations[ns_idx].to(torch.int64)
                # Deduplicate directed non-self edges once on device for both clique and twin checks.
                e_uniq = torch.unique(u_ns * vertices + v_ns)
                uu = torch.div(e_uniq, vertices, rounding_mode="floor")
                vv = e_uniq - uu * vertices

                # Only edges not already strong with ratio <= 1000 can be promoted by common_cnt >= 2.
                cand_edge_mask = (~strong[ns_idx]) & (ratio[ns_idx] <= 1000.0)
                if bool(cand_edge_mask.any()):
                    cand_sub = cand_edge_mask.nonzero().flatten()
                    cu_list = u_ns[cand_sub].tolist()
                    cv_list = v_ns[cand_sub].tolist()
                    touched = set(cu_list) | set(cv_list)
                    # Build adjacency sets only for touched vertices via CSR slice of deduplicated edges.
                    order_u = torch.argsort(uu)
                    uu_s = uu[order_u]
                    vv_s = vv[order_u]
                    counts_u = torch.bincount(uu_s, minlength=vertices)
                    ptr_u = torch.cat((counts_u.new_zeros(1), counts_u.cumsum(0))).cpu().tolist()
                    vv_host = vv_s.cpu().tolist()
                    adj_sub: dict[int, set[int]] = {
                        node: set(vv_host[ptr_u[node] : ptr_u[node + 1]]) for node in touched
                    }
                    clique_hits = [len(adj_sub[a] & adj_sub[b]) >= 2 for a, b in zip(cu_list, cv_list)]
                    if any(clique_hits):
                        hit_t = torch.tensor(clique_hits, dtype=torch.bool, device=edges.device)
                        strong[ns_idx[cand_sub]] = strong[ns_idx[cand_sub]] | hit_t

                if is_twin_amg:
                    # Pure graph-theoretic true-twin isolation: vertices sharing an identical closed
                    # neighborhood N[u] = adj(u) U {u} of exact size 4 form atomic rigid-body cliques
                    # that never weld across hinges or absorb attached soft cloth/tet/rod vertices.
                    # Fast GPU pre-filter via 64-bit closed-neighborhood sum hash + exact verification
                    # only on hash buckets of size >= 4 (bit-identical, zero false positives).
                    deg_u = torch.bincount(uu, minlength=vertices)
                    v_idx_t = torch.arange(vertices, dtype=torch.int64, device=edges.device) + 1
                    v_hash = (v_idx_t * 2862933555777941757 + 3037000493) ^ (v_idx_t << 21) ^ (v_idx_t >> 13)
                    sig_hash = v_hash.clone()
                    sig_hash.index_add_(0, uu, v_hash[vv])
                    _, inv_h, cnt_h = torch.unique(sig_hash, return_inverse=True, return_counts=True)
                    cand_v_mask = (deg_u > 0) & (cnt_h[inv_h] >= 4)
                    if bool(cand_v_mask.any()):
                        cand_verts = cand_v_mask.nonzero().flatten().cpu().tolist()
                        order_u = torch.argsort(uu)
                        uu_s = uu[order_u]
                        vv_s = vv[order_u]
                        counts_u = torch.bincount(uu_s, minlength=vertices)
                        ptr_u = torch.cat((counts_u.new_zeros(1), counts_u.cumsum(0))).cpu().tolist()
                        vv_host = vv_s.cpu().tolist()
                        sig_groups: dict[tuple[int, ...], list[int]] = {}
                        for v_i in cand_verts:
                            nbrs = set(vv_host[ptr_u[v_i] : ptr_u[v_i + 1]])
                            nbrs.add(v_i)
                            sig = tuple(sorted(nbrs))
                            sig_groups.setdefault(sig, []).append(v_i)
                        twin_id_list = [-1] * vertices
                        next_tid = 0
                        for grp in sig_groups.values():
                            if len(grp) == 4:
                                for v_i in grp:
                                    twin_id_list[v_i] = next_tid
                                next_tid += 1
                        if next_tid > 0:
                            twin_id = torch.tensor(twin_id_list, dtype=torch.int64, device=edges.device)
                            locked_fine = twin_id >= 0
                            tu = twin_id[sources]
                            tv = twin_id[destinations]
                            same_twin = non_self & (tu >= 0) & (tu == tv)
                            touches_twin = (tu >= 0) | (tv >= 0)
                            strong = torch.where(touches_twin, same_twin, strong)
            agg_src, agg_dst = sources[strong], destinations[strong]

        f2c, n_coarse, c_src, c_dst = _coarsen_once(
            agg_src, agg_dst, vertices, vertex_stiffness=st_fine if is_clique_amg else None,
        )
        locked_coarse: torch.Tensor | None = None
        if locked_fine is not None and n_coarse > 0:
            locked_coarse = torch.zeros(n_coarse, dtype=torch.bool, device=edges.device)
            locked_coarse[f2c[locked_fine]] = True
        c_stiff: torch.Tensor | None = None
        if is_clique_amg and st_fine is not None and n_coarse > 0:
            c_cnt = torch.bincount(f2c, minlength=n_coarse).float().clamp_min(1.0)
            c_stiff = torch.zeros(n_coarse, dtype=torch.float32, device=edges.device).index_add(0, f2c, st_fine) / c_cnt
        for _ in range(1, max(coarse_levels, 1)):
            if n_coarse <= 32:
                break
            if coarsen_mode in ("adaptive_ratio", "stiffness_amg", "stiffness_clique_amg", "stiffness_twin_amg") and (
                vertices / max(n_coarse, 1)
            ) >= float(target_coarsen_ratio):
                break
            pass_src, pass_dst = c_src, c_dst
            if locked_coarse is not None and pass_src.numel() > 0:
                unlk = (~locked_coarse[pass_src]) & (~locked_coarse[pass_dst])
                pass_src, pass_dst = pass_src[unlk], pass_dst[unlk]
            if is_clique_amg and c_stiff is not None and pass_src.numel() > 0:
                cr = torch.maximum(c_stiff[pass_src], c_stiff[pass_dst]) / torch.minimum(
                    c_stiff[pass_src], c_stiff[pass_dst],
                )
                cmask = cr <= float(amg_ratio_threshold)
                pass_src, pass_dst = pass_src[cmask], pass_dst[cmask]
            m2c, n_next, c_src, c_dst = _coarsen_once(
                pass_src, pass_dst, n_coarse, vertex_stiffness=c_stiff if is_clique_amg else None,
            )
            if n_next >= n_coarse:
                break
            if coarsen_mode in ("adaptive_ratio", "stiffness_amg", "stiffness_clique_amg", "stiffness_twin_amg") and n_next < 16:
                break
            if locked_coarse is not None:
                next_locked = torch.zeros(n_next, dtype=torch.bool, device=edges.device)
                next_locked[m2c[locked_coarse]] = True
                locked_coarse = next_locked
            f2c = m2c[f2c]
            n_coarse = n_next
            if is_clique_amg and st_fine is not None:
                c_cnt = torch.bincount(f2c, minlength=n_coarse).float().clamp_min(1.0)
                c_stiff = (
                    torch.zeros(n_coarse, dtype=torch.float32, device=edges.device).index_add(0, f2c, st_fine) / c_cnt
                )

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
            vertex_stiffness=None if vertex_stiffness is None else vertex_stiffness.detach().float(),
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

    def compute_live_lever_arms(
        self, positions: torch.Tensor, eps: float = 1e-6,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute live-pose lever arms inside each coarse aggregate.

        Returns ``(r_phys, r_hat, sigma_c)`` where:
        - ``r_phys`` ``(V, 3)``: physical lever arm ``x_i - c_{agg(i)}`` in meters (for exact Rodrigues rotation);
        - ``r_hat`` ``(V, 3)``: scale-normalized lever arm ``r_phys / sigma_{agg(i)}`` (for torque restriction);
        - ``sigma_c`` ``(C, 1)``: RMS radius ``rms_{j in c}(||x_j - c_c||)`` per coarse aggregate.
        """
        pos = positions.reshape(-1, 3).float()
        c_mean = self.restrict(pos)
        r_phys = pos - self.prolongate(c_mean)
        sigma_c = self.restrict(r_phys.square().sum(dim=-1, keepdim=True)).clamp_min(0.0).sqrt()
        sigma_f = self.prolongate(sigma_c)
        r_hat = torch.where(sigma_f > eps, r_phys / sigma_f.clamp_min(eps), torch.zeros_like(r_phys))
        return r_phys.to(positions.dtype), r_hat.to(positions.dtype), sigma_c.to(positions.dtype)

    def restrict_torque(self, vec_fine: torch.Tensor, lever_hat: torch.Tensor) -> torch.Tensor:
        """Restrict 3D physical torque ``mean_{i in c}(r_hat_i x vec_i)`` from fine to coarse."""
        v = vec_fine.reshape(-1, 3).float()
        r = lever_hat.reshape(-1, 3).float()
        return self.restrict(torch.linalg.cross(r, v, dim=-1)).to(vec_fine.dtype)

    def compute_corotational_lever_arms(
        self,
        rest_positions: torch.Tensor,
        hessian6: torch.Tensor,
        evec_init: torch.Tensor | None,
        evec_prev: torch.Tensor | None,
        evec_valid: torch.Tensor | None,
        eps: float = 1e-6,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Recover exact live SO(3)-rotated lever arms per coarse aggregate from 3x3 Hessian eigenvectors.

        For ABD/anisotropic blocks ``H_i ~ c (I + a_k a_k^T) + alpha I``, the top eigenvector of ``H_i``
        equals ``+/- a_k(t)`` to machine precision regardless of isotropic joint/inertia stiffness.
        Tracking sign continuity and solving 3x3 Kabsch SVD per aggregate yields ``R_c(t) in SO(3)``
        and exact rotated lever arms ``r_phys(t) = R_c(t) @ r_0`` without velocity drift or frame-boundary
        heuristics.
        """
        r0, r0_hat, sigma_c = self.compute_live_lever_arms(rest_positions, eps=eps)
        h = torch.nan_to_num(hessian6.detach().float(), nan=0.0, posinf=0.0, neginf=0.0)
        n_verts = h.shape[0]
        # Chunk eigh to stay well within cuSOLVER batched syev limits on large (10k-50k) cloth meshes.
        chunk = 4096
        v_cur_parts: list[torch.Tensor] = []
        valid_parts: list[torch.Tensor] = []
        for start in range(0, n_verts, chunk):
            hc = h[start : start + chunk]
            m = torch.zeros((hc.shape[0], 3, 3), dtype=torch.float64, device=h.device)
            m[:, 0, 0], m[:, 1, 1], m[:, 2, 2] = hc[:, 0], hc[:, 1], hc[:, 2]
            m[:, 0, 1] = m[:, 1, 0] = hc[:, 3]
            m[:, 0, 2] = m[:, 2, 0] = hc[:, 4]
            m[:, 1, 2] = m[:, 2, 1] = hc[:, 5]
            evals, evecs = torch.linalg.eigh(m)
            gap = (evals[:, 2] - evals[:, 1]) / evals[:, 2].abs().clamp_min(1e-12)
            valid_parts.append(gap > 1e-4)
            v_cur_parts.append(evecs[:, :, 2].float())
        valid_cur = torch.cat(valid_parts, dim=0)
        v_cur = torch.cat(v_cur_parts, dim=0)

        if evec_init is None or evec_prev is None or evec_valid is None:
            return r0, r0_hat, sigma_c, v_cur.detach(), v_cur.detach(), valid_cur.detach()

        valid_both = valid_cur & evec_valid
        dots = (v_cur * evec_prev).sum(dim=-1, keepdim=True)
        v_signed = torch.where(dots >= 0.0, v_cur, -v_cur)
        next_prev = torch.where(valid_cur[:, None], v_signed, evec_prev).detach()

        w = valid_both.float()[:, None]
        outer9 = (v_signed[:, :, None] * evec_init[:, None, :]).reshape(-1, 9) * w
        # Deterministic embedding_bag sums (scaled by aggregate size; invariant to scale in SVD)
        m_c = self.restrict(outer9).reshape(-1, 3, 3)
        assert self.restrict_row_ptr is not None
        c_sizes = (self.restrict_row_ptr[1:] - self.restrict_row_ptr[:-1]).float().clamp_min(1.0)
        v_cnt = self.restrict(w).squeeze(-1) * c_sizes

        u_mat, s_vals, vh_mat = torch.linalg.svd(m_c.double())
        det = torch.linalg.det(u_mat @ vh_mat)
        u_fix = u_mat.clone()
        u_fix[:, :, 2] = u_fix[:, :, 2] * torch.where(det < 0.0, -1.0, 1.0)[:, None]
        r_c = (u_fix @ vh_mat).float()

        good_c = (v_cnt >= 1.5) & (s_vals[:, 1].float() > 1e-5)
        eye3 = torch.eye(3, dtype=r_c.dtype, device=r_c.device).expand_as(r_c)
        r_c = torch.where(good_c[:, None, None], r_c, eye3)

        assert self.fine_to_coarse is not None
        r_f = r_c[self.fine_to_coarse]
        r_phys = torch.bmm(r_f, r0.float().unsqueeze(-1)).squeeze(-1)
        sigma_f = self.prolongate(sigma_c.float())
        r_hat = torch.where(sigma_f > eps, r_phys / sigma_f.clamp_min(eps), torch.zeros_like(r_phys))
        return (
            r_phys.to(rest_positions.dtype),
            r_hat.to(rest_positions.dtype),
            sigma_c,
            evec_init,
            next_prev,
            evec_valid,
        )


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
    coarse_lens: list[int] = []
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
            coarse_lens.append(nc)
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
    c_lens_t = tuple(coarse_lens)
    pad_idx: torch.Tensor | None = None
    pad_mask: torch.Tensor | None = None
    if len(c_lens_t) > 1:
        dev = last_mg.row_ptr.device
        c_max = max(c_lens_t)
        lens_dev = torch.tensor(c_lens_t, dtype=torch.long, device=dev)
        ar = torch.arange(c_max, dtype=torch.long, device=dev)
        pad_mask = ar[None, :] < lens_dev[:, None]  # (B, C_max)
        pad_idx = pad_mask.reshape(-1).nonzero(as_tuple=False).squeeze(-1)  # (C_total,)
    return MultigridMeshGraph(
        torch.cat(neighbors),
        torch.cat(rows),
        coarse=join_multigrid_graphs(coarse_graphs),
        fine_to_coarse=torch.cat(f2c_list),
        restrict_members=torch.cat(r_members),
        restrict_row_ptr=torch.cat(r_rows),
        coarse_lengths=c_lens_t,
        coarse_pad_idx=pad_idx,
        coarse_pad_mask=pad_mask,
    )


__all__ = ["COARSEN_PASSES", "MultigridMeshGraph", "join_multigrid_graphs", "rodrigues_displacement"]
