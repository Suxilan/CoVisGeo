"""Refine a street camera and its landmarks against a fixed aerial reconstruction."""

from dataclasses import dataclass, replace

import numpy as np
import pycolmap

from .camera import reprojection_error
from .localization import (
    IMAGE_SIZE,
    Hypothesis,
    LocalizationOptions,
    Pose,
    compute_support_stats,
    merge_pose,
)
from .scene import Cameras, SceneGeometry, select_hemisphere_views
from .triangulation import (
    QueryGroup,
    Track,
    aerial_reprojection_errors,
    build_aerial_tracks,
    max_parallax_deg,
    triangulate_dlt,
)


@dataclass(frozen=True)
class RefinementOptions:
    max_modes: int = 3
    hemisphere_half_angle_deg: float = 90.0
    initial_recall_px: float = 8.0
    joint_recall_px: float = 6.0
    recall_min_parallax_deg: float = 2.0
    recall_rounds: int = 2
    max_cleanup_rounds: int = 5
    cauchy_scale_px: float = 2.0
    max_iterations: int = 500


@dataclass
class RefinedPose(Hypothesis):
    """Street tracks and their corresponding point IDs in the local model."""

    reconstruction: pycolmap.Reconstruction
    point_ids: list[int]
    aerial_median_px: float


@dataclass
class _Bundle:
    pose: Pose
    tracks: list[Track]
    active: set[int]
    model: pycolmap.Reconstruction
    point_ids: list[int]
    converged: bool


def _add_image(model, image_id, name, pose, pixels, *, street=False):
    calibration = pose.intrinsics
    focal = [calibration[0, 0]] if street else [calibration[0, 0], calibration[1, 1]]
    camera = pycolmap.Camera(
        camera_id=image_id,
        model="SIMPLE_PINHOLE" if street else "PINHOLE",
        width=IMAGE_SIZE,
        height=IMAGE_SIZE,
        params=[*focal, *calibration[:2, 2]],
    )
    model.add_camera_with_trivial_rig(camera)
    image = pycolmap.Image(
        name=name,
        camera_id=image_id,
        image_id=image_id,
        keypoints=np.asarray(pixels, dtype=float).reshape(-1, 2),
    )
    model.add_image_with_trivial_frame(
        image, pycolmap.Rigid3d(pose.world_to_camera[:3])
    )


def _build_model(cameras: Cameras, pose: Pose, tracks: list[Track], active: set[int]):
    model = pycolmap.Reconstruction()
    image_ids = {view: index for index, view in enumerate(sorted(cameras), start=1)}
    street_id = len(image_ids) + 1
    pixels = {index: [] for index in range(1, street_id + 1)}
    links = []
    for index, track in enumerate(tracks):
        link = pycolmap.Track()
        for view, pixel in track.observations.items():
            image_id = image_ids[view]
            link.add_element(image_id, len(pixels[image_id]))
            pixels[image_id].append(pixel)
        if index in active:
            link.add_element(street_id, len(pixels[street_id]))
            pixels[street_id].append(track.pixel)
        links.append(link)

    for view, image_id in image_ids.items():
        calibration, transform = cameras[view]
        _add_image(
            model,
            image_id,
            f"image-{view:02d}.jpeg",
            Pose(transform, calibration),
            pixels[image_id],
        )
    _add_image(
        model, street_id, "street_query.jpg", pose, pixels[street_id], street=True
    )
    point_ids = [
        model.add_point3D(track.point, link)
        for track, link in zip(tracks, links, strict=True)
    ]
    return model, street_id, point_ids


def _solve(cameras, pose, tracks, active, options: RefinementOptions) -> _Bundle | None:
    model, street_id, point_ids = _build_model(cameras, pose, tracks, active)
    config = pycolmap.BundleAdjustmentConfig()
    for image_id, image in model.images.items():
        config.add_image(image_id)
        if image_id != street_id:
            config.set_constant_rig_from_world_pose(image.frame_id)
            config.set_constant_cam_intrinsics(image.camera_id)

    settings = pycolmap.BundleAdjustmentOptions()
    settings.refine_focal_length = True
    settings.refine_principal_point = False
    settings.refine_extra_params = False
    settings.refine_sensor_from_rig = False
    settings.print_summary = False
    settings.ceres.loss_function_type = pycolmap.LossFunctionType.CAUCHY
    settings.ceres.loss_function_scale = options.cauchy_scale_px
    solver = settings.ceres.solver_options
    solver.num_threads = 1
    solver.max_num_iterations = options.max_iterations
    solver.function_tolerance = 1e-9
    summary = pycolmap.create_default_bundle_adjuster(settings, config, model).solve()

    transform = np.eye(4)
    transform[:3] = model.images[street_id].cam_from_world().matrix()
    intrinsics = model.cameras[street_id].calibration_matrix()
    if not np.isfinite(intrinsics[0, 0]) or intrinsics[0, 0] <= 0:
        return None
    fitted = [
        replace(track, point=model.points3D[point_id].xyz.copy())
        for track, point_id in zip(tracks, point_ids, strict=True)
    ]
    converged = (
        summary.termination_type == pycolmap.BundleAdjustmentTerminationType.CONVERGENCE
    )
    return _Bundle(
        Pose(transform, intrinsics), fitted, active, model, point_ids, converged
    )


def _street_error(track, pose):
    return reprojection_error(
        pose.world_to_camera, pose.intrinsics, track.point[None], track.pixel[None]
    )[0]


def _recall(track, pose, cameras, scene, street_limit, aerial_limit, min_parallax=0.0):
    point = triangulate_dlt(
        track.observations,
        cameras,
        street=(pose.intrinsics, pose.world_to_camera, track.pixel),
    )
    if not np.all((scene.bbox_low <= point) & (point <= scene.bbox_high)):
        return None
    candidate = replace(track, point=point)
    if _street_error(candidate, pose) > street_limit:
        return None
    errors = aerial_reprojection_errors(point, track.observations, cameras)
    if max(errors.values()) > aerial_limit:
        return None
    if (
        min_parallax
        and max_parallax_deg(point, list(track.observations), cameras) < min_parallax
    ):
        return None
    return candidate


def _filter_tracks(bundle, cameras, scene, localization, recall_angle):
    """Remove bad observations. Only recall rounds can reactivate street pixels."""
    cleaned = []
    active = set()
    limit = localization.aerial_reprojection_px
    changed = False
    for index, track in enumerate(bundle.tracks):
        errors = aerial_reprojection_errors(track.point, track.observations, cameras)
        good = {
            view: pixel
            for view, pixel in track.observations.items()
            if errors[view] <= limit
        }
        if (
            len(good) < 2
            or len(good) / track.input_views < localization.min_sector_aerial_consensus
        ):
            changed = True
            continue
        changed |= len(good) != len(track.observations)
        track = replace(track, observations=good)
        street_limit = localization.street_reprojection_px
        if index in bundle.active and _street_error(track, bundle.pose) <= street_limit:
            active.add(len(cleaned))
            cleaned.append(track)
            continue

        changed |= index in bundle.active
        if recall_angle is not None:
            recovered = _recall(
                track, bundle.pose, cameras, scene, street_limit, limit, recall_angle
            )
            if recovered is not None:
                active.add(len(cleaned))
                cleaned.append(recovered)
                continue

        # Retain aerial-only landmarks for subsequent rounds.
        point = triangulate_dlt(good, cameras)
        if (
            np.isfinite(point).all()
            and max(aerial_reprojection_errors(point, good, cameras).values()) <= limit
        ):
            cleaned.append(replace(track, point=point))
        else:
            changed = True
    return cleaned, active, changed


def _refine(mode, groups, cameras, scene, localization, options):
    views, _ = select_hemisphere_views(
        mode.pose.world_to_camera,
        scene,
        list(cameras),
        options.hemisphere_half_angle_deg,
    )
    tracks = build_aerial_tracks(
        groups,
        cameras,
        sorted(set(views).union(mode.support.views)),
        scene,
        aerial_reprojection_px=localization.aerial_reprojection_px,
        min_parallax_deg=options.recall_min_parallax_deg,
        min_consensus_fraction=localization.min_sector_aerial_consensus,
    )
    minimum = localization.min_pose_tracks
    if len(tracks) < minimum:
        tracks = mode.tracks.copy()

    active = set()
    for index, track in enumerate(tracks):
        if _street_error(track, mode.pose) <= options.initial_recall_px:
            active.add(index)
            continue
        recovered = _recall(
            track,
            mode.pose,
            cameras,
            scene,
            options.joint_recall_px,
            localization.aerial_reprojection_px,
        )
        if recovered is not None:
            tracks[index] = recovered
            active.add(index)

    if len(active) < minimum:
        return None
    bundle = _solve(cameras, mode.pose, tracks, active, options)
    for iteration in range(options.recall_rounds + options.max_cleanup_rounds):
        if bundle is None:
            return None
        recalling = iteration < options.recall_rounds
        tracks, active, changed = _filter_tracks(
            bundle,
            cameras,
            scene,
            localization,
            options.recall_min_parallax_deg if recalling else None,
        )
        if not recalling and not changed:
            break
        if len(active) < minimum:
            return None
        bundle = _solve(cameras, bundle.pose, tracks, active, options)
        # Each subsequent recall starts from a fresh fit of the updated points.
        if bundle is not None and iteration + 1 < options.recall_rounds:
            bundle = _solve(cameras, bundle.pose, bundle.tracks, active, options)
    else:
        return None

    indices = sorted(bundle.active)
    retained = [bundle.tracks[index] for index in indices]
    support = compute_support_stats(
        retained, bundle.pose, localization.street_reprojection_px
    )
    if len(support.indices) < minimum:
        return None
    errors = [
        error
        for track in bundle.tracks
        for error in aerial_reprojection_errors(
            track.point, track.observations, cameras
        ).values()
    ]
    return RefinedPose(
        bundle.pose,
        support,
        mode.sector,
        retained,
        bundle.converged,
        bundle.model,
        [bundle.point_ids[index] for index in indices],
        float(np.median(errors)),
    )


def refine_hypotheses(
    hypotheses: list[Hypothesis],
    groups: list[QueryGroup],
    cameras: Cameras,
    scene: SceneGeometry,
    localization: LocalizationOptions | None = None,
    options: RefinementOptions | None = None,
) -> list[RefinedPose]:
    """Optimize the strongest hypotheses, then merge near-identical poses by score."""
    options = options or RefinementOptions()
    localization = localization or LocalizationOptions()
    candidates = []
    for mode in hypotheses[: options.max_modes]:
        result = _refine(mode, groups, cameras, scene, localization, options)
        if result is not None:
            candidates.append(result)
    modes = []
    for candidate in sorted(
        candidates, key=lambda item: item.support.score, reverse=True
    ):
        merge_pose(modes, candidate, scene.orbit_radius, localization)
    return modes
