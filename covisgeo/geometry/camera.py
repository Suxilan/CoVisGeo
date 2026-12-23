"""Pinhole geometry with OpenCV axes and world-to-camera rigid transforms."""

import numpy as np
from scipy.spatial.transform import Rotation


def project_points(
    world_to_camera: np.ndarray, intrinsics: np.ndarray, points: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return pixel coordinates (N, 2) and signed depth (N,) for world points (N, 3).

    Inputs are undistorted. Only points with positive depth lie in front of
    the camera. Pixel coordinates at zero depth are undefined.
    """
    rotation = world_to_camera[:3, :3]
    translation = world_to_camera[:3, 3]
    camera_points = points @ rotation.T + translation
    pixels = camera_points @ intrinsics.T
    with np.errstate(divide="ignore", invalid="ignore"):
        coordinates = pixels[:, :2] / pixels[:, 2:3]
    return coordinates, camera_points[:, 2]


def reprojection_error(
    world_to_camera: np.ndarray,
    intrinsics: np.ndarray,
    points: np.ndarray,
    observations: np.ndarray,
) -> np.ndarray:
    """Return pixel distances, assigning infinity to invalid projections."""
    pixels, depth = project_points(world_to_camera, intrinsics, points)
    errors = np.linalg.norm(pixels - observations, axis=1)
    return np.where((depth > 0) & np.isfinite(errors), errors, np.inf)


def camera_center(world_to_camera: np.ndarray) -> np.ndarray:
    """Recover the optical center in world coordinates."""
    return -world_to_camera[:3, :3].T @ world_to_camera[:3, 3]


def pose_distance(
    first: np.ndarray, second: np.ndarray, orbit_radius: float
) -> tuple[float, float]:
    """Compare two world-to-camera poses in degrees and units of orbit radius."""
    relative = first[:3, :3].T @ second[:3, :3]
    angle = Rotation.from_matrix(relative).magnitude()
    distance = np.linalg.norm(camera_center(first) - camera_center(second))
    return float(np.degrees(angle)), float(distance / max(orbit_radius, 1e-9))


def pack_pose_params(
    world_to_camera: np.ndarray,
    intrinsics: np.ndarray,
    scale: float,
    free_focal: bool = True,
) -> np.ndarray:
    """Pack rotation vector, scaled translation and optional log focal length."""
    rotation = Rotation.from_matrix(world_to_camera[:3, :3]).as_rotvec()
    translation = world_to_camera[:3, 3] / max(scale, 1e-9)
    if not free_focal:
        return np.concatenate((rotation, translation))
    log_focal = np.log(max(float(intrinsics[0, 0]), 1e-3))
    return np.concatenate((rotation, translation, [log_focal]))


def unpack_pose_params(
    params: np.ndarray, intrinsics: np.ndarray, scale: float
) -> tuple[np.ndarray, np.ndarray]:
    """Recover a 4x4 pose and intrinsics. A free focal length assumes square pixels."""
    if params.shape not in ((6,), (7,)):
        raise ValueError(
            "Expected six pose parameters and an optional log focal length"
        )
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_rotvec(params[:3]).as_matrix()
    pose[:3, 3] = params[3:6] * max(scale, 1e-9)
    calibration = intrinsics.astype(float, copy=True)
    if params.size == 7:
        calibration[0, 0] = calibration[1, 1] = np.exp(params[6])
    return pose, calibration
