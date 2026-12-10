"""Affine Body Dynamics (ABD) incremental potential, bilateral joints, and Newton-PCG solver."""
from __future__ import annotations

from .energies import (
    abd_mass_matrix,
    gravity_energy_grad,
    ground_contact_energy_grad_hess,
    ground_contact_hvp,
    inertia_energy_grad_hess,
    inertia_hvp,
    ortho_energy_grad_hess,
    ortho_hvp,
)
from .joints import BallJoint, DistanceJoint, RevoluteJoint
from .math import (
    ABDTerms,
    affine_matrices,
    body_nodes,
    box_corner_samples,
    embed_positions,
    node_weights,
    outer_sym6,
    pack_sym3x3,
    scatter_vertex_forces,
    scatter_vertex_hessians,
    solve_sym3x3_blocks,
    spd_project_sym3x3,
    sym3x3_matvec,
    unpack_sym3x3,
)
from .system import ABDSystem, abd_graph_edges, abd_metrics, solve_abd_newton

__all__ = [
    "ABDSystem",
    "ABDTerms",
    "BallJoint",
    "DistanceJoint",
    "RevoluteJoint",
    "abd_graph_edges",
    "abd_mass_matrix",
    "abd_metrics",
    "affine_matrices",
    "body_nodes",
    "box_corner_samples",
    "embed_positions",
    "gravity_energy_grad",
    "ground_contact_energy_grad_hess",
    "ground_contact_hvp",
    "inertia_energy_grad_hess",
    "inertia_hvp",
    "node_weights",
    "ortho_energy_grad_hess",
    "ortho_hvp",
    "outer_sym6",
    "pack_sym3x3",
    "scatter_vertex_forces",
    "scatter_vertex_hessians",
    "solve_abd_newton",
    "solve_sym3x3_blocks",
    "spd_project_sym3x3",
    "sym3x3_matvec",
    "unpack_sym3x3",
]
