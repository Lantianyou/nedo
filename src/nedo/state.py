import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ContactPlanes:
    collision_points: torch.Tensor
    collision_displacement: torch.Tensor
    collision_normals: torch.Tensor

    def clone(self) -> "ContactPlanes":
        return ContactPlanes(
            self.collision_points.clone(),
            self.collision_displacement.clone(),
            self.collision_normals.clone(),
        )


@dataclass(frozen=True)
class BodyContact:
    points: torch.Tensor
    displacement: torch.Tensor
    face_ids: torch.Tensor
    barycentric: torch.Tensor
    outward_normals: torch.Tensor
    clearance: torch.Tensor
    collision_points: torch.Tensor
    collision_displacement: torch.Tensor
    collision_normals: torch.Tensor

    @classmethod
    def single(cls, points, displacement, face_ids, barycentric, outward_normals, clearance):
        return cls(points, displacement, face_ids, barycentric, outward_normals, clearance,
                   points[:, None], displacement[:, None], outward_normals[:, None])

    def planes(self) -> ContactPlanes:
        return ContactPlanes(self.collision_points, self.collision_displacement, self.collision_normals)


@dataclass(frozen=True)
class ContactPairs:
    vertex_ids: torch.Tensor
    face_ids: torch.Tensor
    edge_a: torch.Tensor
    edge_b: torch.Tensor

    def tensors(self):
        return (self.vertex_ids, self.face_ids, self.edge_a, self.edge_b)

    def select(self, vt_mask: torch.Tensor, ee_mask: torch.Tensor) -> "ContactPairs":
        vt_idx = vt_mask.nonzero().flatten()
        ee_idx = ee_mask.nonzero().flatten()
        return ContactPairs(self.vertex_ids[vt_idx], self.face_ids[vt_idx],
                            self.edge_a[ee_idx], self.edge_b[ee_idx])


@dataclass(frozen=True)
class Control:
    body_current: torch.Tensor
    body_next: torch.Tensor
    pin_targets: torch.Tensor | None = None
    attachment_targets: torch.Tensor | None = None


@dataclass
class History:
    last_gradient: torch.Tensor
    last_update: torch.Tensor
    log_scale: torch.Tensor
    latent: torch.Tensor | None = None
    positions: torch.Tensor | None = None
    evec_init: torch.Tensor | None = None
    evec_prev: torch.Tensor | None = None
    evec_valid: torch.Tensor | None = None
    ext_force_seen: torch.Tensor | None = None
    krylov_s: torch.Tensor | None = None
    krylov_y: torch.Tensor | None = None
    krylov_valid: torch.Tensor | None = None
    krylov_ptr: torch.Tensor | None = None

    @classmethod
    def zeros(
        cls, like: torch.Tensor, initial_scale: float = 1e-4, *, latent_dim: int = 0, krylov_dim: int = 0,
    ) -> "History":
        latent = like.new_zeros((*like.shape[:-1], latent_dim)) if latent_dim > 0 else None
        if krylov_dim > 0:
            nv = like.shape[-2]
            krylov_s = torch.zeros((krylov_dim, nv, 3), dtype=torch.float64, device=like.device)
            krylov_y = torch.zeros((krylov_dim, nv, 3), dtype=torch.float64, device=like.device)
            krylov_valid = torch.zeros((krylov_dim,), dtype=torch.bool, device=like.device)
            krylov_ptr = torch.zeros((1,), dtype=torch.long, device=like.device)
        else:
            krylov_s = krylov_y = krylov_valid = krylov_ptr = None
        return cls(
            torch.zeros_like(like),
            torch.zeros_like(like),
            like.new_full((*like.shape[:-2], 1, 3), math.log(initial_scale)),
            latent,
            positions=like.detach().clone(),
            ext_force_seen=torch.zeros(3, dtype=torch.bool, device=like.device),
            krylov_s=krylov_s,
            krylov_y=krylov_y,
            krylov_valid=krylov_valid,
            krylov_ptr=krylov_ptr,
        )

    def detach(self) -> "History":
        return History(
            self.last_gradient.detach(),
            self.last_update.detach(),
            self.log_scale.detach(),
            None if self.latent is None else self.latent.detach(),
            None if self.positions is None else self.positions.detach(),
            None if self.evec_init is None else self.evec_init.detach(),
            None if self.evec_prev is None else self.evec_prev.detach(),
            None if self.evec_valid is None else self.evec_valid.detach(),
            None if self.ext_force_seen is None else self.ext_force_seen.detach(),
            None if self.krylov_s is None else self.krylov_s.detach(),
            None if self.krylov_y is None else self.krylov_y.detach(),
            None if self.krylov_valid is None else self.krylov_valid.detach(),
            None if self.krylov_ptr is None else self.krylov_ptr.detach(),
        )

    def clone(self) -> "History":
        return History(
            self.last_gradient.clone(),
            self.last_update.clone(),
            self.log_scale.clone(),
            None if self.latent is None else self.latent.clone(),
            None if self.positions is None else self.positions.clone(),
            None if self.evec_init is None else self.evec_init.clone(),
            None if self.evec_prev is None else self.evec_prev.clone(),
            None if self.evec_valid is None else self.evec_valid.clone(),
            None if self.ext_force_seen is None else self.ext_force_seen.clone(),
            None if self.krylov_s is None else self.krylov_s.clone(),
            None if self.krylov_y is None else self.krylov_y.clone(),
            None if self.krylov_valid is None else self.krylov_valid.clone(),
            None if self.krylov_ptr is None else self.krylov_ptr.clone(),
        )


@dataclass(frozen=True)
class ContactSnapshot:
    reference: torch.Tensor
    contacts: ContactPairs


@dataclass
class State:
    positions: torch.Tensor
    velocity: torch.Tensor
    previous_velocity: torch.Tensor | None = None
    history: History | None = None
    candidate: torch.Tensor | None = None
    inertial: torch.Tensor | None = None
    iteration: int = 0
    frame: int = 0
    collision_snapshot: ContactSnapshot | None = None
    body_contact: BodyContact | ContactPlanes | None = None
