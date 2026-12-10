"""Render a saved rollout to an MP4 video from a single fixed view (requires PyVista)."""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import yaml

_PALETTE = [
    "#dda849", "#277da8", "#a061a8", "#409c7d", "#da715e", "#758abd", "#bfad78",
    "#c58d68", "#639cad", "#b98095", "#8da36a", "#be8752", "#8c83a4", "#b5b0a0",
]


def _frame_center(render: dict, framing: np.ndarray, index: int) -> np.ndarray:
    if "center" in render:
        return np.asarray(render["center"])
    return (framing[index].min(0) + framing[index].max(0)) / 2


def render_rollout(folder: Path, output: Path | None = None) -> Path:
    """Render ``folder/rollout.npz`` into an MP4 video via PyVista + ffmpeg."""
    import imageio_ffmpeg  # ty: ignore[import-not-found]
    import pyvista as pv  # ty: ignore[import-not-found]

    data = np.load(folder / "rollout.npz")
    plan = yaml.safe_load((folder / "plan.yaml").read_text()) or {}
    render = plan.get("render") or {}

    cloth = data["positions"]
    body = data["body_positions"]
    faces = data["faces"]
    body_faces = data["body_faces"]
    components = data["component_id"]

    direction = np.array(render.get("direction", [0.0, 0.0, 3.0]))
    width, height = render.get("resolution", [1080, 1080])
    plot = pv.Plotter(window_size=(width, height), off_screen=True)
    plot.set_background("#ffffff")
    framing = body if body.shape[1] else cloth

    surfaces = [(body, body_faces, "#b8bfc7")] if len(body_faces) else []
    face_components = data["face_component_id"] if "face_component_id" in data else components[faces[:, 0]]
    for comp in np.unique(face_components):
        comp_faces = faces[face_components == comp]
        surfaces.append((cloth, comp_faces, _PALETTE[int(comp) % len(_PALETTE)]))

    items = []
    for verts, triangles, color in surfaces:
        ids, local = np.unique(triangles, return_inverse=True)
        cells = np.column_stack([np.full(len(triangles), 3), local.reshape(-1, 3)]).ravel()
        mesh = pv.PolyData(verts[0, ids], cells)
        mesh.compute_normals(cell_normals=False, consistent_normals=False, inplace=True)
        actor = plot.add_mesh(mesh, color=color, smooth_shading=False, ambient=0.35, specular=0.1)
        actor.prop.interpolation = "phong"
        items.append((mesh, verts, ids))

    center = _frame_center(render, framing, 0)
    plot.camera_position = [center + direction, center, (0, 1, 0)]
    plot.enable_parallel_projection()
    default_scale = max(float(np.ptp(framing[0, :, 1])) * 0.65, 0.1)
    plot.camera.parallel_scale = render.get("parallel_scale", default_scale)
    plot.enable_anti_aliasing("ssaa")

    output_path = output or (folder / "rollout.mp4")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fps = 1.0 / float(data["dt"])
    process = subprocess.Popen(
        [
            imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps),
            "-i", "-", "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            "-pix_fmt", "yuv420p", str(output_path),
        ],
        stdin=subprocess.PIPE,
    )
    assert process.stdin is not None
    failed = False
    try:
        for index in range(len(cloth)):
            for mesh, verts, ids in items:
                mesh.points = verts[index, ids]
                mesh.clear_point_data()
                mesh.compute_normals(cell_normals=False, consistent_normals=False, inplace=True)
            center = _frame_center(render, framing, index)
            plot.camera_position = [center + direction, center, (0, 1, 0)]
            plot.reset_camera_clipping_range()
            plot.render()
            frame = np.ascontiguousarray(plot.screenshot(return_img=True)[:, :, :3])
            process.stdin.write(frame.tobytes())
    except BaseException:
        failed = True
        raise
    finally:
        process.stdin.close()
        returncode = process.wait()
        plot.close()
        if not failed and returncode != 0:
            raise RuntimeError("video encoder failed")
    print(f"Saved {output_path} ({len(cloth)} frames, {width}x{height} @ {fps:.1f} fps)", flush=True)
    return output_path


__all__ = ["render_rollout"]
