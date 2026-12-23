"""Export a building's verified directed edges in sparse University-1652 format."""

import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .visibility import VisibilityEdge


class DirectedGraph:
    """Merge local camera indices by dataset-relative image name."""

    def __init__(self, building: str):
        if (
            not building
            or building in {".", ".."}
            or "/" in building
            or "\\" in building
        ):
            raise ValueError("Expected a single building ID")
        self.building = building
        self._weights: dict[tuple[str, str], float] = {}

        self._scene = {}
        self._cameras = {}
        self._masks = {}

    def set_scene(self, model, scene, names, inputs):
        """Retain the sparse cloud and calibrated camera poses only on request."""
        points = list(model.points3D.values())
        self._scene = {
            "points": np.asarray([point.xyz for point in points], dtype=np.float32),
            "colors": np.asarray([point.color for point in points], dtype=np.uint8),
            "center": scene.center,
            "up": scene.up,
            "radius": scene.orbit_radius,
            "shape": inputs.images.shape[1:3],
        }
        for name, intrinsics, pose in zip(
            names, inputs.intrinsics, inputs.poses, strict=True
        ):
            self.add_camera(name, intrinsics, pose)

    def add_camera(self, name, intrinsics, pose):
        self._cameras[name] = (intrinsics, pose)

    def _save_preview(self, folder, names, indices):
        # Store masks across modalities and scalar weights between drones.
        calibration, poses = zip(*(self._cameras[name] for name in names), strict=True)
        pairs = [(indices[source], indices[target]) for source, target in self._masks]
        np.savez_compressed(
            folder / "scene.npz",
            **self._scene,
            intrinsics=calibration,
            poses=poses,
            pairs=np.asarray(pairs, dtype=np.int64).reshape(-1, 2),
            masks=np.asarray(list(self._masks.values()), dtype=np.uint8),
        )

    def add_edges(self, images: Sequence[str], edges: Iterable[VisibilityEdge]) -> None:
        """Bind indices to the exact camera order used for this stream of masks."""
        names = tuple(images)
        if len(set(names)) != len(names):
            raise ValueError("Duplicate camera names")
        for name in names:
            parts = name.split("/")
            if (
                len(parts) != 3
                or parts[0] not in {"drone", "satellite", "street"}
                or parts[1] != self.building
                or parts[2] in {"", ".", ".."}
                or "\\" in name
            ):
                raise ValueError(f"Invalid image path for {self.building}: {name}")

        pending = {}
        for edge in edges:
            if not (0 <= edge.source < len(names) and 0 <= edge.target < len(names)):
                raise IndexError("Visibility edge outside camera list")
            pair = names[edge.source], names[edge.target]
            if edge.source == edge.target or not any(
                name.startswith("drone/") for name in pair
            ):
                raise ValueError(f"Unsupported visibility pair: {pair}")
            if edge.mask.ndim != 2 or not edge.mask.size or edge.mask.dtype != np.bool_:
                raise ValueError("Expected a nonempty 2D boolean visibility mask")
            weight = edge.weight
            previous = pending.get(pair, self._weights.get(pair))
            if previous is not None and abs(previous - weight) > 1e-8:
                raise ValueError(f"Conflicting visibility for {pair}")
            pending[pair] = weight
            if self._scene and not all(name.startswith("drone/") for name in pair):
                self._masks[pair] = np.packbits(edge.mask)
        self._weights.update(pending)

    def save(self, root: Path) -> Path:
        """Write measured zeros and omit unverified edges."""
        destination = root / self.building
        if destination.exists():
            raise FileExistsError(destination)
        if not self._weights:
            raise ValueError("No verified edges to export")
        names = sorted({name for pair in self._weights for name in pair})
        indices = {name: index for index, name in enumerate(names)}
        pairs = sorted(self._weights)
        root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root) as temporary:
            folder = Path(temporary)
            np.savez_compressed(
                folder / "gt.npz",
                row=np.array([indices[source] for source, _ in pairs], dtype=np.int64),
                col=np.array([indices[target] for _, target in pairs], dtype=np.int64),
                weight=np.array(
                    [self._weights[pair] for pair in pairs], dtype=np.float32
                ),
                images=np.asarray(names),
            )
            (folder / "image_index.json").write_text(
                json.dumps(names, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            if self._scene:
                self._save_preview(folder, names, indices)
            folder.rename(destination)
        return destination
