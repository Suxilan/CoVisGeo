"""Inspect a reconstruction and its directed visibility masks."""

import argparse
from pathlib import Path
from threading import Event

import numpy as np
import viser
from PIL import Image
from scipy.spatial.transform import Rotation

COLORS = {
    "street": (226, 109, 45),
    "drone": (53, 136, 214),
    "satellite": (21, 158, 143),
}


def load_image(root, name, shape):
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Image path outside the training directory")
    with Image.open(path) as image:
        return np.array(
            image.convert("RGB").resize(tuple(shape[::-1]), Image.Resampling.LANCZOS)
        )


def show_scene(server, scene, names):
    """Scale the scene for display without including the distant satellite."""
    radius = float(scene["radius"])
    center = scene["center"]
    server.scene.set_up_direction(scene["up"])
    server.scene.add_point_cloud(
        "/map", (scene["points"] - center) / radius, scene["colors"], point_size=0.009
    )
    height, width = scene["shape"]
    cameras = {}
    for name, pose, calibration in zip(
        names, scene["poses"], scene["intrinsics"], strict=True
    ):
        kind = name.split("/")[0]
        if kind == "satellite":
            continue
        rotation = Rotation.from_matrix(pose[:3, :3]).as_quat(scalar_first=True)
        cameras[name] = server.scene.add_camera_frustum(
            "/cameras/" + name,
            fov=2 * np.arctan(height / (2 * calibration[1, 1])),
            aspect=width / height,
            wxyz=rotation,
            position=(pose[:3, 3] - center) / radius,
            color=COLORS[kind],
            scale=0.08,
        )
    return cameras


def serve(train: Path, graph: Path, port: int):
    with np.load(graph / "gt.npz") as data:
        names = data["images"].tolist()
        edges = {
            (names[i], names[j]): value
            for i, j, value in zip(
                data["row"], data["col"], data["weight"], strict=True
            )
        }
    with np.load(graph / "scene.npz") as data:
        scene = dict(data)
    masks = {
        (names[i], names[j]): bits
        for (i, j), bits in zip(scene["pairs"], scene["masks"], strict=True)
    }
    server = viser.ViserServer(host="127.0.0.1", port=port, label="CoVisGeo")
    cameras = show_scene(server, scene, names)
    source = server.gui.add_dropdown("Source", names, initial_value=names[-1])
    target = server.gui.add_dropdown("Target", names, initial_value=names[0])
    text = server.gui.add_markdown("")
    shape = scene["shape"]
    blank = np.zeros((*shape, 3), dtype=np.uint8)
    source_image = server.gui.add_image(blank, label="Source visibility")
    target_image = server.gui.add_image(blank, label="Target")

    def score(left, right):
        value = edges.get((left, right))
        return "unknown" if value is None else f"{value:.2%}"

    def update(_=None):
        left, right = source.value, target.value
        image = load_image(train, left, shape)
        bits = masks.get((left, right))
        if bits is not None:
            mask = (
                np.unpackbits(bits, count=int(np.prod(shape)))
                .reshape(shape)
                .astype(bool)
            )
            image[~mask] //= 4
        source_image.image = image
        target_image.image = load_image(train, right, shape)
        text.content = (
            f"**Forward** {score(left, right)} | **Reverse** {score(right, left)}"
        )
        if bits is None:
            text.content += "\n\nNo pixel mask stored for this pair."
        for name, camera in cameras.items():
            camera.color = (
                (255, 194, 50) if name in (left, right) else COLORS[name.split("/")[0]]
            )

    source.on_update(update)
    target.on_update(update)
    update()
    return server


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8080)
    server = serve(**vars(parser.parse_args()))
    try:
        Event().wait()
    except KeyboardInterrupt:
        server.stop()
