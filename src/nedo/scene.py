from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def _to_tensor(value, device, dtype=torch.float32) -> torch.Tensor:
    return torch.as_tensor(np.ascontiguousarray(value), dtype=dtype, device=device)


def place_panels(rest, initial, components):
    """Rigidly align each rest panel to its initial 3D placement via Kabsch SVD."""
    result = np.empty_like(rest)
    for component in np.unique(components):
        ids = np.flatnonzero(components == component)
        source = rest[ids]
        target = initial[ids]
        centered = source - source.mean(0)
        left, _, right = np.linalg.svd(centered.T @ (target - target.mean(0)))
        rotation = right.T @ left.T
        if np.linalg.det(rotation) < 0:
            right[-1] *= -1
            rotation = right.T @ left.T
        result[ids] = centered @ rotation.T + target.mean(0)
    return result


def attachment_targets(body, ids, barycentric, offsets):
    triangles = body[ids]
    first = F.normalize(triangles[:, 1] - triangles[:, 0], dim=-1)
    normal = F.normalize(torch.linalg.cross(first, triangles[:, 2] - triangles[:, 0]), dim=-1)
    basis = torch.stack((first, torch.linalg.cross(normal, first), normal), dim=-1)
    return (triangles * barycentric[..., None]).sum(1) + (basis @ offsets[..., None]).squeeze(-1)


@dataclass
class Scene:
    """Simulation scene containing mesh geometry, collider trajectory, and optional constraints."""

    rest: torch.Tensor
    faces: torch.Tensor
    positions: torch.Tensor
    velocity: torch.Tensor
    components: np.ndarray
    body_faces: torch.Tensor
    times: np.ndarray
    stitch_indices: torch.Tensor
    stitch_ratios: torch.Tensor
    attachment_ids: torch.Tensor
    attachment_body_ids: torch.Tensor
    attachment_barycentric: torch.Tensor
    attachment_offsets: torch.Tensor
    bodies: torch.Tensor | None = None
    body_faces_without_hands: torch.Tensor | None = None
    pin_mask: torch.Tensor | None = None
    prescribe_before_step: bool = False
    body_fn: Callable[[float], torch.Tensor] | None = None
    pins_fn: Callable[[float], torch.Tensor] | None = None
    tets: torch.Tensor | None = None
    tet_density: torch.Tensor | None = None
    tet_stiffness_scale: torch.Tensor | None = None
    tet_components: np.ndarray | None = None
    skin_tets: torch.Tensor | None = None
    skin_weights: torch.Tensor | None = None
    skin_faces: torch.Tensor | None = None

    @classmethod
    def from_dir(cls, path: str | Path, device="cuda") -> "Scene":
        path = Path(path)
        with np.load(path / "garment.npz") as garment, np.load(path / "body.npz") as body:
            positions = garment["cloth_positions"]
            components = garment["component_id"]
            if "stitch_indices" in garment:
                stitches = garment["stitch_indices"]
            else:
                stitches = np.empty((0, 3))
            rest = garment["rest"]
            if stitches.size:
                rest = place_panels(rest, positions, components)
                stitch_ratios = _to_tensor(garment["stitch_ratio"], device)
            else:
                stitch_ratios = _to_tensor(np.empty(0), device)

            if "body_triangles_without_hands" in body:
                body_faces_without_hands = _to_tensor(body["body_triangles_without_hands"], device, torch.long)
            else:
                body_faces_without_hands = None

            if "cloth_vertex_ids" in garment:
                attachment_ids = _to_tensor(garment["cloth_vertex_ids"], device, torch.long)
                attachment_body_ids = _to_tensor(garment["body_vertex_ids"], device, torch.long)
                attachment_barycentric = _to_tensor(garment["barycentric"], device)
                attachment_offsets = _to_tensor(garment["local_offset"], device)
            else:
                attachment_ids = torch.empty(0, dtype=torch.long, device=device)
                attachment_body_ids = torch.empty((0, 3), dtype=torch.long, device=device)
                attachment_barycentric = torch.empty((0, 3), device=device)
                attachment_offsets = torch.empty((0, 3), device=device)

            return cls(
                rest=_to_tensor(rest, device),
                faces=_to_tensor(garment["triangles"], device, torch.long),
                positions=_to_tensor(positions, device),
                velocity=_to_tensor(garment["cloth_velocities"], device),
                components=components,
                body_faces=_to_tensor(body["body_triangles"], device, torch.long),
                times=np.array(body["timestamps"], copy=True),
                stitch_indices=_to_tensor(stitches, device, torch.long),
                stitch_ratios=stitch_ratios,
                attachment_ids=attachment_ids,
                attachment_body_ids=attachment_body_ids,
                attachment_barycentric=attachment_barycentric,
                attachment_offsets=attachment_offsets,
                bodies=_to_tensor(body["vertices"], device),
                body_faces_without_hands=body_faces_without_hands,
            )

    @classmethod
    def procedural(cls, *, rest, positions, velocity, components, times, device,
                   faces=None, body_faces=None, body_at=None,
                   pin_mask=None, pins_at=None, prescribe_before_step=False,
                   tets=None, tet_density=None, tet_stiffness_scale=None, tet_components=None,
                   skin_tets=None, skin_weights=None, skin_faces=None) -> "Scene":
        empty_faces = torch.empty((0, 3), dtype=torch.long, device=device)
        if body_at is None:
            empty_body = torch.empty((0, 3), dtype=torch.float32, device=device)
            body_at = lambda _t: empty_body
        return cls(
            rest=rest,
            faces=empty_faces if faces is None else faces,
            positions=positions,
            velocity=velocity,
            components=components,
            body_faces=empty_faces if body_faces is None else body_faces,
            times=times,
            stitch_indices=torch.empty((0, 3), dtype=torch.long, device=device),
            stitch_ratios=torch.empty(0, device=device),
            attachment_ids=torch.empty(0, dtype=torch.long, device=device),
            attachment_body_ids=torch.empty((0, 3), dtype=torch.long, device=device),
            attachment_barycentric=torch.empty((0, 3), device=device),
            attachment_offsets=torch.empty((0, 3), device=device),
            pin_mask=pin_mask,
            prescribe_before_step=prescribe_before_step,
            body_fn=body_at,
            pins_fn=pins_at,
            tets=tets,
            tet_density=tet_density,
            tet_stiffness_scale=tet_stiffness_scale,
            tet_components=tet_components,
            skin_tets=skin_tets,
            skin_weights=skin_weights,
            skin_faces=skin_faces,
        )

    def body_at(self, time: float) -> torch.Tensor:
        if self.body_fn is not None:
            return self.body_fn(time)
        assert self.bodies is not None
        if len(self.bodies) == 1:
            return self.bodies[0]
        time = self.times[0] + time
        index = min(max(int(np.searchsorted(self.times, time, side="right")) - 1, 0), len(self.times) - 2)
        span = float(self.times[index + 1] - self.times[index])
        fraction = 0.0 if span <= 0.0 else min(max(float(time - self.times[index]) / span, 0.0), 1.0)
        return torch.lerp(self.bodies[index], self.bodies[index + 1], fraction)

    def pins_at(self, time: float) -> torch.Tensor | None:
        return None if self.pins_fn is None else self.pins_fn(time)

    def targets(self, body: torch.Tensor) -> torch.Tensor:
        return attachment_targets(
            body, self.attachment_body_ids, self.attachment_barycentric, self.attachment_offsets,
        )
