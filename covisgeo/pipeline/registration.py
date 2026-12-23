"""Register a satellite tile to the drone orthophoto by a planar similarity."""

from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from .orthographic import OrthoMap


@dataclass
class Registration:
    """Similarity from satellite pixels to the full orthophoto raster."""

    matrix: np.ndarray
    matches: int
    inliers: int
    median_error: float
    coverage: float
    grid_cells: int
    hull_fraction: float

    @property
    def accepted(self) -> bool:
        scale = np.linalg.norm(self.matrix[:, 0])
        return (
            self.coverage >= 0.5
            and self.inliers >= 40
            and self.inliers / self.matches >= 0.05
            and self.median_error <= 6.0
            and 0.15 <= scale <= 3.0
            and self.grid_cells >= 6
            and self.hull_fraction >= 0.1
        )

    @property
    def priority(self) -> tuple[bool, bool, int]:
        return self.accepted, self.coverage >= 0.5, self.inliers


def _fit_similarity(source, target, valid, shape, threshold):
    if len(source) < 6:
        return None
    matrix, mask = cv2.estimateAffinePartial2D(
        source,
        target,
        method=cv2.RANSAC,
        ransacReprojThreshold=threshold,
        maxIters=5000,
        confidence=0.999,
    )
    if matrix is None or mask is None or mask.sum() < 6:
        return None
    keep = mask.ravel().astype(bool)
    tile, aerial = source[keep], target[keep]
    refined, _ = cv2.estimateAffinePartial2D(tile, aerial, method=cv2.LMEDS)
    if refined is not None:
        matrix = refined
    if not np.isfinite(matrix).all():
        return None
    predicted = tile @ matrix[:, :2].T + matrix[:, 2]
    errors = np.linalg.norm(predicted - aerial, axis=1)
    height, width = shape
    coverage = cv2.warpAffine(
        valid.astype(np.uint8),
        matrix.astype(np.float32),
        (width, height),
        flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
    )
    cells = np.floor(tile / np.array([width, height]) * 4).clip(0, 3)
    hull = cv2.convexHull(tile.astype(np.float32))
    return Registration(
        matrix,
        len(source),
        len(tile),
        float(np.median(errors)),
        float(coverage.mean()),
        len(np.unique(cells, axis=0)),
        cv2.contourArea(hull) / (height * width),
    )


def _rotate_image_and_backmap(
    image: np.ndarray, angle_deg: float
) -> tuple[np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    """Rotate an image and return the inverse mapping for pixel coordinates."""
    height, width = image.shape[:2]
    if angle_deg % 90 == 0:
        quarter_turns = round(angle_deg / 90.0) % 4
        rotated = np.ascontiguousarray(np.rot90(image, k=quarter_turns))

        def backmap_90(points: np.ndarray) -> np.ndarray:
            x, y = points[:, 0], points[:, 1]
            if quarter_turns == 0:
                return np.stack([x, y], axis=-1)
            if quarter_turns == 1:
                return np.stack([width - 1.0 - y, x], axis=-1)
            if quarter_turns == 2:
                return np.stack([width - 1.0 - x, height - 1.0 - y], axis=-1)
            return np.stack([y, height - 1.0 - x], axis=-1)

        return rotated, backmap_90

    center = (0.5 * (width - 1.0), 0.5 * (height - 1.0))
    rotation = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    rotated = cv2.warpAffine(
        image,
        rotation,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    inverse = cv2.invertAffineTransform(rotation)

    def backmap(points: np.ndarray) -> np.ndarray:
        return (points @ inverse[:, :2].T) + inverse[:, 2]

    return rotated, backmap


def _regions(image, local):
    if not local:
        yield image, (0, 0)
        return
    height, width = image.shape[:2]
    side = int(min(height, width) * 0.65)
    right, bottom = width - side, height - side
    for left, top in [
        (0, 0),
        (right, 0),
        (0, bottom),
        (right, bottom),
        (right // 2, bottom // 2),
    ]:
        yield image[top : top + side, left : left + side], (left, top)


def register_satellite(
    satellite: np.ndarray,
    ortho: OrthoMap,
    matcher: Callable,
    *,
    threshold_px: float = 5.0,
) -> Registration | None:
    """Search cardinal rotations, then intermediate rotations and local crops.

    Return the best fit for diagnostics even if the acceptance checks fail.
    """
    if satellite.shape[0] != satellite.shape[1]:
        raise ValueError("Expected a square satellite image")
    best = None
    for local in (False, True):
        for start in (0, 45):
            if best is not None and best.accepted:
                return best
            for region, offset in _regions(ortho.rgb, local):
                reference = Image.fromarray(region)
                for angle in range(start, 360, 90):
                    rotated, undo = _rotate_image_and_backmap(satellite, angle)
                    result = matcher(Image.fromarray(rotated), reference)
                    source = result.get("matched_kpts0")
                    target = result.get("matched_kpts1")
                    if source is None or target is None or len(source) < 6:
                        continue
                    candidate = _fit_similarity(
                        undo(np.asarray(source, dtype=float)),
                        np.asarray(target, dtype=float) + offset,
                        ortho.valid,
                        satellite.shape[:2],
                        threshold_px,
                    )
                    if candidate is not None and (
                        best is None or candidate.priority > best.priority
                    ):
                        best = candidate
    return best
