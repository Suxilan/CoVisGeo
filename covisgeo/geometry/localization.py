"""Street pose hypotheses in the 512-pixel matching coordinate system."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull, QhullError

from .camera import (
    pack_pose_params,
    pose_distance,
    project_points,
    reprojection_error,
    unpack_pose_params,
)
from .scene import Cameras, SceneGeometry, compute_azimuth_sectors
from .triangulation import QueryGroup, Track, build_aerial_tracks

IMAGE_SIZE = 512


@dataclass(frozen=True)
class LocalizationOptions:
    sector_width_deg: int = 90
    sector_step_deg: int = 45
    min_pose_tracks: int = 20
    optimization_focal_ratio: tuple[float, float] = (0.15, 6.0)
    merge_rotation_deg: float = 15.0
    merge_center_radius_fraction: float = 0.15
    aerial_reprojection_px: float = 2.5
    street_reprojection_px: float = 4.0
    min_parallax_deg: float = 2.5
    min_sector_aerial_consensus: float = 0.6


@dataclass
class Pose:
    world_to_camera: np.ndarray
    intrinsics: np.ndarray


@dataclass
class Support:
    indices: np.ndarray
    grid_cells: int
    hull_fraction: float
    views: list[int]
    median_px: float | None

    @property
    def score(self) -> int:
        """Reward both inlier count and spatial coverage on the ground image."""
        return len(self.indices) * self.grid_cells


@dataclass
class Hypothesis:
    pose: Pose
    support: Support
    sector: str
    tracks: list[Track]
    converged: bool


def compute_support_stats(
    tracks: list[Track], pose: Pose, gate_px: float = 4.0
) -> Support:
    """Measure ground reprojection support on an 8 by 8 image grid."""
    if not tracks:
        return Support(np.empty(0, dtype=int), 0, 0.0, [], None)
    points = np.array([track.point for track in tracks])
    pixels = np.array([track.pixel for track in tracks])
    errors = reprojection_error(pose.world_to_camera, pose.intrinsics, points, pixels)
    indices = np.flatnonzero(errors < gate_px)
    inliers = pixels[indices]
    cells = np.unique(np.floor(inliers / (IMAGE_SIZE / 8)), axis=0)
    area = 0.0
    if len(indices) >= 3:
        try:
            area = ConvexHull(inliers).volume
        except QhullError:
            # Collinear observations have no area even with many inliers.
            area = 0.0
    views = sorted({view for index in indices for view in tracks[index].observations})
    median = float(np.median(errors[indices])) if len(indices) else None
    return Support(indices, len(cells), area / IMAGE_SIZE**2, views, median)


def _residuals(params, intrinsics, radius, points, pixels):
    transform, calibration = unpack_pose_params(params, intrinsics, radius)
    projected, _ = project_points(transform, calibration, points)
    errors = (projected - pixels).ravel()
    if params.size == 7:
        prior = 0.05 * np.log(calibration[0, 0] / IMAGE_SIZE)
        return np.r_[errors, prior]
    return errors


def refine_pose_only(
    tracks: list[Track],
    pose: Pose,
    orbit_radius: float,
    options: LocalizationOptions,
    fixed_focal: float | None = None,
) -> tuple[Pose, bool] | None:
    """Refine the street camera against fixed 3D points with two inlier gates."""
    if len(tracks) < 8:
        return None
    points = np.array([track.point for track in tracks])
    pixels = np.array([track.pixel for track in tracks])
    transform = pose.world_to_camera
    calibration = pose.intrinsics.astype(float, copy=True)
    if fixed_focal is not None:
        calibration[0, 0] = calibration[1, 1] = fixed_focal

    for gate in (8.0, 4.0):
        keep = reprojection_error(transform, calibration, points, pixels) < gate
        if keep.sum() < 8:
            return None
        initial = pack_pose_params(
            transform, calibration, orbit_radius, free_focal=fixed_focal is None
        )
        lower = np.full_like(initial, -np.inf)
        upper = np.full_like(initial, np.inf)
        if fixed_focal is None:
            low, high = options.optimization_focal_ratio
            lower[-1], upper[-1] = np.log([IMAGE_SIZE * low, IMAGE_SIZE * high])
            initial[-1] = np.clip(initial[-1], lower[-1] + 1e-8, upper[-1] - 1e-8)
        fit = least_squares(
            _residuals,
            initial,
            args=(calibration, orbit_radius, points[keep], pixels[keep]),
            bounds=(lower, upper),
            loss="cauchy",
            f_scale=2.0,
            max_nfev=150,
        )
        transform, calibration = unpack_pose_params(fit.x, calibration, orbit_radius)
    return Pose(transform, calibration), bool(fit.success)


def _initial_poses(tracks):
    import pycolmap

    pixels = np.array([track.pixel for track in tracks])
    points = np.array([track.point for track in tracks])
    # Refinement releases the initial focal length.
    seeds = [
        (512.0, True, 0),
        (512.0, True, 7),
        (307.2, False, 0),
        (614.4, False, 0),
        (921.6, False, 0),
    ]
    for focal, free_focal, seed in seeds:
        camera = pycolmap.Camera(
            model="SIMPLE_PINHOLE",
            width=IMAGE_SIZE,
            height=IMAGE_SIZE,
            params=[focal, IMAGE_SIZE / 2, IMAGE_SIZE / 2],
        )
        camera.has_prior_focal_length = not free_focal
        estimate = pycolmap.estimate_and_refine_absolute_pose(
            pixels,
            points,
            camera,
            estimation_options={
                "estimate_focal_length": free_focal,
                "ransac": {
                    "max_error": 4.0,
                    "random_seed": seed,
                    "max_num_trials": 5000,
                    "num_threads": 1,
                },
            },
            refinement_options={
                "refine_focal_length": free_focal,
                "refine_extra_params": False,
                "max_num_iterations": 100,
            },
        )
        if estimate:
            transform = np.eye(4)
            transform[:3] = estimate["cam_from_world"].matrix()
            yield Pose(transform, camera.calibration_matrix())


def merge_pose(
    modes: list[Hypothesis],
    candidate: Hypothesis,
    orbit_radius: float,
    options: LocalizationOptions,
) -> None:
    """Keep the stronger pose when both rotation and center displacement agree."""
    for index, existing in enumerate(modes):
        angle, shift = pose_distance(
            existing.pose.world_to_camera, candidate.pose.world_to_camera, orbit_radius
        )
        if (
            angle < options.merge_rotation_deg
            and shift < options.merge_center_radius_fraction
        ):
            if candidate.support.score > existing.support.score:
                modes[index] = candidate
            return
    modes.append(candidate)


def generate_sector_hypotheses(
    groups: list[QueryGroup],
    cameras: Cameras,
    scene: SceneGeometry,
    options: LocalizationOptions | None = None,
) -> list[Hypothesis]:
    """Rank distinct street poses from the full orbit and overlapping sectors."""
    options = options or LocalizationOptions()
    sectors = compute_azimuth_sectors(
        scene, list(cameras), options.sector_width_deg, options.sector_step_deg
    )
    modes = []
    for name, views in sectors:
        # Check consensus locally because opposite facades may disagree.
        consensus = 0.0 if name == "all" else options.min_sector_aerial_consensus
        tracks = build_aerial_tracks(
            groups,
            cameras,
            views,
            scene,
            aerial_reprojection_px=options.aerial_reprojection_px,
            min_parallax_deg=options.min_parallax_deg,
            min_consensus_fraction=consensus,
        )
        if len(tracks) < options.min_pose_tracks:
            continue
        candidates = []
        for initial in _initial_poses(tracks):
            result = refine_pose_only(tracks, initial, scene.orbit_radius, options)
            if result is None:
                continue
            pose, converged = result
            support = compute_support_stats(
                tracks, pose, options.street_reprojection_px
            )
            if len(support.indices) >= options.min_pose_tracks:
                candidates.append(Hypothesis(pose, support, name, tracks, converged))
        candidates.sort(key=lambda candidate: candidate.support.score, reverse=True)
        for candidate in candidates:
            merge_pose(modes, candidate, scene.orbit_radius, options)
    return sorted(modes, key=lambda mode: mode.support.score, reverse=True)
