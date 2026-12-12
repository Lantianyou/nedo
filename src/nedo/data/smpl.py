import pickle
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import trimesh
from scipy.spatial import KDTree

from ..collision.body import BodyContactQuery
from ..config import resolve_device

_SMPL_FILES = {
    "female": "basicmodel_f_lbs_10_207_0_v1.1.0.pkl",
    "male": "basicmodel_m_lbs_10_207_0_v1.1.0.pkl",
    "neutral": "basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl",
}


class _ChumpyArray:
    def __setstate__(self, state):
        self.__dict__.update(state)


class _ModelUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("chumpy.ch", "Ch"):
            return _ChumpyArray
        if (module, name) == ("scipy.sparse.csc", "csc_matrix"):
            from scipy.sparse import csc_matrix
            return csc_matrix
        return super().find_class(module, name)


def resolve_smpl_file(smpl_root: Path, gender: str = "female") -> Path:
    """Locate the SMPL .pkl file inside an unpacked SMPL directory (or accept a direct .pkl path)."""
    path = Path(smpl_root).resolve()
    if path.suffix == ".zip":
        raise ValueError(f"smpl_root must be an unpacked directory (not a .zip archive): {path}")
    if path.is_file():
        return path
    if not path.is_dir():
        raise FileNotFoundError(f"SMPL directory not found: {path}")
    filename = _SMPL_FILES[gender]
    for candidate in (path / filename, path / "smpl" / "models" / filename, path / "models" / filename):
        if candidate.is_file():
            return candidate
    matches = sorted(path.rglob(filename))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Could not find '{filename}' under SMPL directory: {path}")


@lru_cache(maxsize=4)
def _model(path: Path, gender="female") -> dict[str, torch.Tensor]:
    model_file = resolve_smpl_file(path, gender)
    with model_file.open("rb") as handle:
        raw = _ModelUnpickler(handle, encoding="latin1").load()
    shape = raw["shapedirs"]
    if isinstance(shape, _ChumpyArray):
        shape = shape.x
    parents = torch.tensor(np.asarray(raw["kintree_table"])[0].astype(np.int64))
    parents[0] = -1
    return {
        "v_template": torch.tensor(np.asarray(raw["v_template"]), dtype=torch.float32),
        "shapedirs": torch.tensor(np.asarray(shape)[:, :, :10], dtype=torch.float32),
        "posedirs": torch.tensor(np.asarray(raw["posedirs"]).reshape(-1, 207).T.copy(), dtype=torch.float32),
        "J_regressor": torch.tensor(raw["J_regressor"].toarray(), dtype=torch.float32),
        "parents": parents,
        "lbs_weights": torch.tensor(np.asarray(raw["weights"]), dtype=torch.float32),
        "faces": torch.tensor(np.asarray(raw["f"]).astype(np.int64)),
    }


@lru_cache(maxsize=8)
def _model_on_device(path: Path, gender: str, device_str: str) -> dict[str, torch.Tensor]:
    model = _model(path, gender)
    device = torch.device(device_str)
    if device.type == "cpu":
        return model
    return {key: value.to(device) for key, value in model.items()}


@torch.no_grad()
def body_vertices(model_path: Path, pose: np.ndarray, shape: np.ndarray,
                  translation: np.ndarray, *, gender="female", device=None) -> tuple[torch.Tensor, torch.Tensor]:
    from smplx.lbs import lbs  # ty: ignore[import-not-found]
    dev = torch.device("cpu") if device is None else torch.device(device)
    model = _model_on_device(model_path.resolve(), gender, str(dev))
    arguments = {key: value for key, value in model.items() if key != "faces"}
    vertices, _ = lbs(torch.as_tensor(shape, dtype=torch.float32, device=dev),
                      torch.as_tensor(pose, dtype=torch.float32, device=dev), **arguments)
    return vertices + torch.as_tensor(translation, dtype=torch.float32, device=dev)[:, None], model["faces"]


@torch.no_grad()
def garment_vertices(model_path, garment, pose, betas, indices=None, *, gender="female", device=None):
    from smplx.lbs import (  # ty: ignore[import-not-found]
        batch_rigid_transform,
        batch_rodrigues,
        blend_shapes,
        vertices2joints,
    )

    dev = torch.device("cpu") if device is None else torch.device(device)
    model = _model_on_device(Path(model_path).resolve(), gender, str(dev))
    pose = torch.as_tensor(pose, dtype=torch.float32, device=dev)
    betas = torch.as_tensor(betas, dtype=torch.float32, device=dev)
    joints = vertices2joints(model["J_regressor"], model["v_template"] + blend_shapes(betas, model["shapedirs"]))
    rotations = batch_rodrigues(pose.reshape(-1, 3)).reshape(len(pose), 24, 3, 3)
    _, transforms = batch_rigid_transform(rotations, joints, model["parents"], dtype=pose.dtype)
    v = garment["v"].to(dev)
    shape = garment["shapedirs"].to(dev)
    pose_basis = garment["posedirs"].to(dev)
    weights = garment["lbs_weights"].to(dev)
    if indices is not None:
        indices = indices.to(dev)
        v = v[indices]
        shape = shape[indices]
        weights = weights[indices]
        pose_basis = pose_basis.reshape(207, -1, 3)[:, indices].flatten(1)
    shaped = v + blend_shapes(betas, shape)
    offsets = (rotations[:, 1:] - torch.eye(3, dtype=pose.dtype, device=dev)).reshape(len(pose), 207) @ pose_basis
    posed = shaped + offsets.reshape(len(pose), -1, 3)
    transform = (weights @ transforms.reshape(len(pose), 24, 16)).reshape(len(pose), -1, 4, 4)
    homogeneous = torch.cat((posed, torch.ones_like(posed[..., :1])), -1)
    return (transform @ homogeneous[..., None])[..., :3, 0]


def _body_translation(source, target):
    shift = (target.amin(0) + target.amax(0) - source.amin(0) - source.amax(0)) / 2
    tree = KDTree(target.numpy())
    for _ in range(30):
        _, indices = tree.query((source + shift).numpy())
        delta = (target[indices] - source - shift).median(0).values
        shift += delta
        if delta.norm() < 1e-7:
            break
    return shift


def smpl_weights(weights):
    result = weights.new_zeros((len(weights), 24))
    result[:, :22] = weights[:, :22]
    result[:, 15] += weights[:, 22:25].sum(1)
    result[:, 22] = weights[:, 25:40].sum(1)
    result[:, 23] = weights[:, 40:55].sum(1)
    return result / result.sum(1, keepdim=True)


@torch.no_grad()
def transfer_smplx(raw, canonical_root, model_path, clearance):
    model = _model(Path(model_path).resolve(), raw["gender"])
    source = trimesh.load(Path(canonical_root) / f"smplx_{raw['gender']}.obj", process=False)
    if not isinstance(source, trimesh.Trimesh):
        raise TypeError(f"Expected Trimesh for canonical SMPL-X mesh, got {type(source).__name__}")
    source_body = torch.tensor(np.asarray(source.vertices), dtype=torch.float32)
    source_faces = torch.tensor(np.asarray(source.faces), dtype=torch.long)
    target_body = model["v_template"]
    shift = _body_translation(source_body, target_body)
    template = torch.tensor(np.asarray(raw["lbs"]["v"]), dtype=torch.float32) + shift
    device = resolve_device()
    source_query = BodyContactQuery(source_faces.to(device))
    target_query = BodyContactQuery(model["faces"].to(device))
    old = source_query.query(template.to(device), (source_body + shift).to(device))
    target = target_query.query(template.to(device), target_body.to(device))
    fitted = (target.points + old.clearance.clamp_min(clearance)[:, None] * target.outward_normals).cpu()
    contact = target_query.query(fitted.to(device), target_body.to(device))
    indices = model["faces"][contact.face_ids.cpu()]
    barycentric = contact.barycentric.cpu()[..., None, None]
    shape = (model["shapedirs"][indices] * barycentric).sum(1)
    body_pose = model["posedirs"].reshape(207, -1, 3).permute(1, 2, 0)
    pose = (body_pose[indices] * barycentric).sum(1).permute(2, 0, 1).reshape(207, -1)
    weights = smpl_weights(torch.tensor(np.asarray(raw["lbs"]["lbs_weights"]), dtype=torch.float32))
    rest = torch.tensor(np.asarray(raw["rest_pos"]), dtype=torch.float32) + shift + fitted - template
    return {
        **raw,
        "rest_pos": rest,
        "model_type": "smpl",
        "lbs": {"v": fitted, "shapedirs": shape, "posedirs": pose, "lbs_weights": weights},
    }
