import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

from .smpl import body_vertices, garment_vertices


def resample(pose, translation, factor):
    """SLERP-resample SMPL axis-angle poses and linearly interpolate translations."""
    if factor == 1 or len(pose) < 2:
        return pose, translation

    joints = pose.reshape(-1, 24, 3)
    half_angle = joints.norm(dim=-1, keepdim=True) / 2
    imaginary = 0.5 * torch.sinc(half_angle / torch.pi) * joints
    rotations = torch.cat((half_angle.cos(), imaginary), dim=-1)
    first, second = rotations[:-1], rotations[1:]
    second = torch.where((first * second).sum(-1, keepdim=True) < 0, -second, second)

    angle = 2 * torch.atan2((first - second).norm(dim=-1, keepdim=True),
                            (first + second).norm(dim=-1, keepdim=True))
    offsets = torch.arange(factor, device=pose.device)
    fraction = (offsets.to(pose.dtype) / factor)[:, None, None]
    angle = angle[:, None] / torch.pi
    left = (1 - fraction) * torch.sinc((1 - fraction) * angle)
    right = fraction * torch.sinc(fraction * angle)
    rotation = normalize(left * first[:, None] + right * second[:, None], dim=-1)
    rotation = torch.where(rotation[..., :1] < 0, -rotation, rotation)

    imaginary = rotation[..., 1:]
    half_angle = torch.atan2(imaginary.norm(dim=-1, keepdim=True), rotation[..., :1])
    blended = (2 * imaginary / torch.sinc(half_angle / torch.pi)).reshape(-1, 72)
    output = torch.cat((blended, pose[-1:]))
    output[::factor] = pose

    weight = (offsets.to(translation) / factor)[:, None]
    positions = torch.lerp(translation[:-1, None], translation[1:, None], weight)
    return output, torch.cat((positions.flatten(0, 1), translation[-1:]))


@dataclass(frozen=True)
class Sequence:
    rest: torch.Tensor
    faces: torch.Tensor
    initial_positions: torch.Tensor
    body_frames: torch.Tensor
    body_faces: torch.Tensor
    pin_mask: torch.Tensor
    pin_frames: torch.Tensor | None
    dt: float
    garment: str = ""

    @property
    def num_steps(self) -> int:
        return len(self.body_frames) - 1

    def body_at(self, step: int) -> torch.Tensor:
        return self.body_frames[step]

    def pins_at(self, step: int) -> torch.Tensor | None:
        return None if self.pin_frames is None else self.pin_frames[step]


class GarmentDataset:
    def __init__(self, config, *, device=None):
        self.config = config
        self.device = None if device is None else torch.device(device)
        self.garments = {name: torch.load(Path(config.hood_root) / "nedo_garments" / f"{name}.pt",
                                         weights_only=True, map_location="cpu") for name in config.hood_garments}
        self.garments.update({"ccraft/" + name: torch.load(Path(config.ccraft_root) / "nedo_garments" / f"{name}.pt",
                                                         weights_only=True, map_location="cpu")
                              for name in config.ccraft_garments})
        self._pin_info = {}
        for name, garment in self.garments.items():
            pinned = garment["node_type"].flatten() == 3
            has_pins = bool(pinned.any())
            indices = pinned.nonzero().flatten() if has_pins else None
            if self.device is not None and self.device.type != "cpu":
                for k in ("rest_pos", "faces", "node_type"):
                    garment[k] = garment[k].to(self.device)
                garment["lbs"] = {k: v.to(self.device) for k, v in garment["lbs"].items()}
                pinned = pinned.to(self.device)
                if indices is not None:
                    indices = indices.to(self.device)
            self._pin_info[name] = (pinned, has_pins, indices)
        self.names = list(self.garments)
        self.paths = sorted(Path(config.motion_root).glob("*.npz"))
        if not self.paths:
            raise FileNotFoundError("motion cache is empty; run prepare_data.py first")
        self.motions = []
        for path in self.paths:
            with np.load(path, allow_pickle=False) as raw:
                self.motions.append((torch.from_numpy(raw["pose"].copy()), torch.from_numpy(raw["translation"].copy())))
        self.queue = []

    def __len__(self):
        return len(self.paths)

    def sample(self, generator, *, steps, factor: int):
        if not self.queue:
            self.queue = torch.randperm(len(self.paths), generator=generator).tolist()
        index = self.queue.pop()
        name = self.names[int(torch.randint(len(self.garments), (), generator=generator))]
        low, high = self.config.body_shape_range
        betas = low + (high - low) * torch.rand((1, 10), generator=generator)

        pose, translation = self.motions[index]
        steps = min(steps, (len(pose) - 1) * factor)
        intervals = math.ceil(steps / factor)
        maximum = len(pose) - 1 - intervals
        # Skip frame 0 (initial T-pose) when the clip is long enough to sample interior windows.
        start = 0 if maximum == 0 else 1 + int(torch.randint(maximum, (), generator=generator))
        section = slice(start, start + intervals + 1)
        pose, translation = resample(pose[section], translation[section], factor)
        pose = pose[:steps + 1]
        translation = translation[:steps + 1]

        shape = betas.expand(len(pose), -1)
        garment = self.garments[name]
        gender = garment["gender"]
        dev = self.device
        if dev is not None and dev.type != "cpu":
            pose = pose.to(dev)
            translation = translation.to(dev)
            shape = shape.to(dev)
        body, body_faces = body_vertices(Path(self.config.smpl_root), pose, shape, translation,
                                         gender=gender, device=dev)
        initial = garment_vertices(self.config.smpl_root, garment["lbs"], pose[:1], shape[:1],
                                   gender=gender, device=dev)[0] + translation[0]

        pinned, has_pins, indices = self._pin_info[name]
        pins = None
        if has_pins:
            pins = garment_vertices(self.config.smpl_root, garment["lbs"], pose, shape, indices,
                                    gender=gender, device=dev) + translation[:, None]
            pins[0] = initial[indices]
        return Sequence(garment["rest_pos"], garment["faces"], initial, body, body_faces,
                        pinned, pins, 1 / (30 * factor), name)
