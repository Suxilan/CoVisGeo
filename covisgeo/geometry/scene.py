"""Reference frame and view selection for a fixed aerial reconstruction."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .camera import camera_center

# Each view stores its calibration followed by its world-to-camera matrix.
Cameras = dict[int, tuple[np.ndarray, np.ndarray]]


@dataclass
class SceneGeometry:
    """Scene statistics in reconstruction units, with azimuths in degrees."""

    center: np.ndarray
    orbit_radius: float
    up: np.ndarray
    axis_confident: bool
    up_singular_values: list[float]
    up_singular_ratio: float | None
    azimuth: dict[int, float]
    drone_min_height: float
    bbox_low: np.ndarray
    bbox_high: np.ndarray
    basis_u: np.ndarray
    basis_v: np.ndarray

    def azimuth_of(self, position: np.ndarray) -> float:
        """Measure the bearing of a world position in the drone orbit plane."""
        return _bearing(position - self.center, self.basis_u, self.basis_v)


def _bearing(offset: np.ndarray, basis_u: np.ndarray, basis_v: np.ndarray) -> float:
    radians = np.arctan2(offset @ basis_v, offset @ basis_u)
    return float(np.degrees(radians) % 360.0)


def estimate_scene_up_svd(
    cameras: Cameras, singular_ratio_max: float = 0.15
) -> tuple[np.ndarray, bool, list[float], float | None]:
    """Fit a normal to camera right axes and orient it toward mean camera up.

    Parallel right axes cannot determine a unique normal. In this case the
    returned axis is provisional and the singular value ratio is undefined.
    """
    if len(cameras) < 3:
        raise ValueError("At least three aerial cameras are required")
    right_axes = np.array([pose[0, :3] for _, pose in cameras.values()], dtype=float)
    up_axes = np.array([-pose[1, :3] for _, pose in cameras.values()], dtype=float)
    _, singular, axes = np.linalg.svd(right_axes, full_matrices=False)
    up = axes[-1]
    alignment = float(up @ up_axes.mean(axis=0))
    if alignment < 0:
        up = -up
    if singular[1] <= max(singular[0] * 1e-6, 1e-10):
        return up, False, singular.tolist(), None
    ratio = float(singular[2] / singular[1])
    confident = abs(alignment) > 1e-6 and ratio < singular_ratio_max
    return up, confident, singular.tolist(), ratio


def scene_geometry(
    cameras: Cameras, points: np.ndarray, up_singular_ratio_max: float = 0.15
) -> SceneGeometry:
    """Estimate the drone orbit and a padded central 98% point-cloud box."""
    if points.ndim != 2 or points.shape[1] != 3 or not len(points):
        raise ValueError("Expected a nonempty array of 3D scene points")
    up, confident, singular, ratio = estimate_scene_up_svd(
        cameras, up_singular_ratio_max
    )
    # The least aligned coordinate axis gives a stable in-plane reference.
    reference = np.eye(3)[np.argmin(np.abs(up))]
    basis_u = np.cross(up, reference)
    basis_u /= np.linalg.norm(basis_u)
    basis_v = np.cross(up, basis_u)

    center = np.median(points, axis=0)
    offsets = np.array([camera_center(pose) for _, pose in cameras.values()]) - center
    heights = offsets @ up
    horizontal = offsets - np.outer(heights, up)
    azimuth = {
        view: _bearing(offset, basis_u, basis_v)
        for view, offset in zip(cameras, offsets, strict=True)
    }
    low, high = np.quantile(points, [0.01, 0.99], axis=0)
    padding = 0.25 * (high - low)
    return SceneGeometry(
        center=center,
        orbit_radius=float(np.median(np.linalg.norm(horizontal, axis=1))),
        up=up,
        axis_confident=confident,
        up_singular_values=singular,
        up_singular_ratio=ratio,
        azimuth=azimuth,
        drone_min_height=float(heights.min()),
        bbox_low=low - padding,
        bbox_high=high + padding,
        basis_u=basis_u,
        basis_v=basis_v,
    )


def load_scene_geometry(
    model_dir: Path | str, up_singular_ratio_max: float = 0.15
) -> tuple[Cameras, SceneGeometry]:
    """Read a COLMAP drone model keyed by the numeric suffix of each image stem."""
    import pycolmap

    model = pycolmap.Reconstruction(Path(model_dir))
    return registered_cameras(model, up_singular_ratio_max)


def registered_cameras(
    model, up_singular_ratio_max: float = 0.15
) -> tuple[Cameras, SceneGeometry]:
    """Index the registered orbit without loading the reconstruction twice."""
    cameras: Cameras = {}
    for image in sorted(model.images.values(), key=lambda image: image.name):
        view = int(Path(image.name).stem.rsplit("-", 1)[-1])
        if view in cameras:
            raise ValueError(f"Duplicate drone view ID {view}")
        intrinsics = model.cameras[image.camera_id].calibration_matrix().copy()
        pose = np.eye(4)
        pose[:3] = image.cam_from_world().matrix()
        cameras[view] = intrinsics, pose
    points = np.array([point.xyz for point in model.points3D.values()], dtype=float)
    return cameras, scene_geometry(cameras, points, up_singular_ratio_max)


def compute_azimuth_sectors(
    scene: SceneGeometry,
    views: list[int],
    sector_width_deg: int = 90,
    sector_step_deg: int = 45,
) -> list[tuple[str, list[int]]]:
    """Return all views followed by overlapping sectors with an open upper edge."""
    if not 0 < sector_width_deg <= 360 or sector_step_deg <= 0:
        raise ValueError("Sector width must be in (0, 360] and step must be positive")
    ordered = sorted(views)
    sectors = [("all", ordered)]
    for start in range(0, 360, sector_step_deg):
        subset = [
            view
            for view in ordered
            if (scene.azimuth[view] - start) % 360 < sector_width_deg
        ]
        sectors.append((f"sector_{start:03d}", subset))
    return sectors


def select_hemisphere_views(
    world_to_camera: np.ndarray,
    scene: SceneGeometry,
    views: list[int],
    half_angle_deg: float = 90.0,
) -> tuple[list[int], float]:
    """Select drones within the specified angle of the query camera's bearing."""
    bearing = scene.azimuth_of(camera_center(world_to_camera))
    selected = []
    for view in sorted(views):
        difference = (scene.azimuth[view] - bearing + 180) % 360 - 180
        if abs(difference) <= half_angle_deg:
            selected.append(view)
    return selected, bearing
