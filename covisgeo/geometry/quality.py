"""Automatic checks for refined street poses and independent matcher agreement."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.spatial import cKDTree

from .camera import camera_center, pose_distance, reprojection_error
from .localization import IMAGE_SIZE, LocalizationOptions, Pose, refine_pose_only
from .refinement import RefinedPose
from .scene import Cameras, SceneGeometry
from .triangulation import triangulate_dlt


@dataclass(frozen=True)
class QualityOptions:
    min_support_views: int = 3
    min_query_grid_cells: int = 6
    max_street_median_px: float = 3.0
    max_aerial_median_px: float = 2.0
    final_focal_ratio: tuple[float, float] = (0.45, 2.0)
    max_roll_deg: float = 15.0
    pitch_range_deg: tuple[float, float] = (-20.0, 50.0)
    drone_height_margin_radius_fraction: float = 0.05
    max_same_side_angle_deg: float = 85.0
    different_facade_landmark_radius_min: float = 0.08
    different_facade_heading_min_deg: float = 45.0
    competitor_score_ratio: float = 0.45
    focal_profile_factors: tuple[float, ...] = (0.85, 1.0, 1.15)
    focal_profile_center_radius_max: float = 0.06
    focal_profile_error_increase_px: float = 0.3
    cross_matcher_max_rotation_deg: float = 4.0
    cross_matcher_max_center_radius_fraction: float = 0.05
    cross_matcher_max_top2_support_ratio: float = 0.85


@dataclass
class GeometryCheck:
    """Keep the strongest alternative facade for independent verification."""

    primary: RefinedPose
    alternative: RefinedPose | None
    reasons: tuple[str, ...]

    @property
    def alternative_ratio(self) -> float:
        if self.alternative is None:
            return 0.0
        return self.alternative.support.score / max(self.primary.support.score, 1)


def _has_support(mode, options):
    return (
        len(mode.support.views) >= options.min_support_views
        and mode.support.grid_cells >= options.min_query_grid_cells
    )


def _horizontal(vector, up):
    return vector - up * (vector @ up)


def _angle(first, second):
    cosine = (first @ second) / (np.linalg.norm(first) * np.linalg.norm(second))
    return float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))


def _physically_plausible(mode, cameras, scene, options):
    if not scene.axis_confident:
        return True
    transform = mode.pose.world_to_camera
    center = camera_center(transform)
    right, down, forward = transform[:3, :3]
    level = _horizontal(scene.up, forward)
    pitch = np.degrees(np.arcsin(np.clip(forward @ scene.up, -1, 1)))
    roll = np.degrees(np.arctan2(right @ level, -down @ level))
    height = (center - scene.center) @ scene.up
    margin = max(scene.orbit_radius, 1e-9) * options.drone_height_margin_radius_fraction
    if (
        abs(roll) > options.max_roll_deg
        or not options.pitch_range_deg[0] <= pitch <= options.pitch_range_deg[1]
        or height > scene.drone_min_height + margin
    ):
        return False

    # Measure which side of each landmark the ground and drone cameras occupy.
    centers = {view: camera_center(cameras[view][1]) for view in mode.support.views}
    angles = []
    for index in mode.support.indices:
        track = mode.tracks[index]
        ground = _horizontal(center - track.point, scene.up)
        if np.linalg.norm(ground) < 1e-9:
            continue
        for view in track.observations:
            drone = _horizontal(centers[view] - track.point, scene.up)
            if np.linalg.norm(drone) >= 1e-9:
                angles.append(_angle(ground, drone))
    return not angles or np.median(angles) <= options.max_same_side_angle_deg


def _heading(mode, scene):
    forward = mode.pose.world_to_camera[2, :3]
    if scene.axis_confident:
        horizontal = _horizontal(forward, scene.up)
        if np.linalg.norm(horizontal) > 1e-8:
            return horizontal
    return forward


def _different_facade(primary, other, scene, options, localization):
    tree = cKDTree([track.pixel for track in other.tracks])
    distances, indices = tree.query(
        [track.pixel for track in primary.tracks], distance_upper_bound=4.0
    )
    common = np.flatnonzero(np.isfinite(distances))
    if len(common) >= 10:
        separation = [
            np.linalg.norm(
                primary.tracks[index].point - other.tracks[indices[index]].point
            )
            for index in common
        ]
        return (
            np.median(separation) / max(scene.orbit_radius, 1e-9)
            > options.different_facade_landmark_radius_min
        )

    # With few shared pixels, require both a heading change and a displaced center.
    heading = _angle(_heading(primary, scene), _heading(other, scene))
    _, shift = pose_distance(
        primary.pose.world_to_camera, other.pose.world_to_camera, scene.orbit_radius
    )
    return (
        heading > options.different_facade_heading_min_deg
        and shift > localization.merge_center_radius_fraction
    )


def _focal_degeneracy(mode, cameras, scene, options, localization):
    # Reconstruct without the street ray to avoid testing against its own fit.
    independent = []
    for track in mode.tracks:
        point = triangulate_dlt(track.observations, cameras)
        if np.isfinite(point).all():
            independent.append(replace(track, point=point))
    if len(independent) < 8:
        return False

    points = np.array([track.point for track in independent])
    pixels = np.array([track.pixel for track in independent])
    estimates = {}
    for factor in options.focal_profile_factors:
        result = refine_pose_only(
            independent,
            mode.pose,
            scene.orbit_radius,
            localization,
            fixed_focal=mode.pose.intrinsics[0, 0] * factor,
        )
        if result is None:
            continue
        pose, _ = result
        errors = reprojection_error(
            pose.world_to_camera, pose.intrinsics, points, pixels
        )
        estimates[factor] = pose.world_to_camera, np.median(errors)

    if 1.0 not in estimates:
        return False
    reference, baseline = estimates.pop(1.0)
    tolerance = options.focal_profile_error_increase_px
    for transform, error in estimates.values():
        _, shift = pose_distance(reference, transform, scene.orbit_radius)
        increase = error - baseline
        if increase < -tolerance or (
            abs(increase) < tolerance
            and shift > options.focal_profile_center_radius_max
        ):
            return True
    return False


def check_geometry(
    modes: list[RefinedPose],
    cameras: Cameras,
    scene: SceneGeometry,
    options: QualityOptions | None = None,
    localization: LocalizationOptions | None = None,
) -> GeometryCheck:
    """Check the highest-scoring pose before independent matcher verification."""
    options = options or QualityOptions()
    localization = localization or LocalizationOptions()
    if not modes:
        raise ValueError("Expected at least one refined pose")
    primary = modes[0]
    reasons = []
    if not primary.converged:
        reasons.append("BA_NOT_CONVERGED")
    if not _has_support(primary, options):
        reasons.append("POOR_SUPPORT")
    median = primary.support.median_px
    if median is None or median > options.max_street_median_px:
        reasons.append("HIGH_STREET_ERROR")
    if primary.aerial_median_px > options.max_aerial_median_px:
        reasons.append("HIGH_AERIAL_ERROR")
    ratio = primary.pose.intrinsics[0, 0] / IMAGE_SIZE
    if not options.final_focal_ratio[0] <= ratio <= options.final_focal_ratio[1]:
        reasons.append("FOCAL_OUT_OF_RANGE")
    if not _physically_plausible(primary, cameras, scene, options):
        reasons.append("PHYSICAL_VIOLATION")

    alternative = next(
        (
            other
            for other in modes[1:]
            if _has_support(other, options)
            and _different_facade(primary, other, scene, options, localization)
        ),
        None,
    )
    if (
        alternative
        and alternative.support.score
        > options.competitor_score_ratio * primary.support.score
    ):
        reasons.append("AMBIGUOUS_FACADE")
    if _focal_degeneracy(primary, cameras, scene, options, localization):
        reasons.append("FOCAL_DEPTH_DEGENERATE")
    return GeometryCheck(primary, alternative, tuple(sorted(reasons)))


def check_cross_matcher(
    geometry: GeometryCheck,
    independent_pose: Pose | None,
    orbit_radius: float,
    alternative_support_ratio: float | None = None,
    options: QualityOptions | None = None,
) -> tuple[str, ...]:
    """Return all rejection reasons. Only an empty result permits automatic export."""
    options = options or QualityOptions()
    reasons = set(geometry.reasons)
    if independent_pose is None:
        reasons.add("CROSS_MATCHER_INCONCLUSIVE")
    else:
        angle, shift = pose_distance(
            geometry.primary.pose.world_to_camera,
            independent_pose.world_to_camera,
            orbit_radius,
        )
        if not (
            angle <= options.cross_matcher_max_rotation_deg
            and shift <= options.cross_matcher_max_center_radius_fraction
        ):
            reasons.add("CROSS_MATCHER_DISAGREE")
    if (
        alternative_support_ratio is not None
        and alternative_support_ratio >= options.cross_matcher_max_top2_support_ratio
    ):
        reasons.update(("CROSS_MATCHER_PREFERS_TOP2", "AMBIGUOUS_FACADE"))
    return tuple(sorted(reasons))
