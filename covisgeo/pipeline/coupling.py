"""Tie the street depth scale to local planes in the aerial reconstruction."""

import numpy as np
from scipy import ndimage

from .surface import compute_view_geometry, sample_bilinear


def couple_street_depth_to_drones(
    depth: np.ndarray,
    sky: np.ndarray,
    intrinsics: np.ndarray,
    poses: np.ndarray,
    valid_views: list[bool],
    *,
    n_iters: int = 2,
) -> np.ndarray:
    """Refine street depth by consensus of ray intersections with drone surfaces.

    The street view is last. At least three drones must support each correction.
    """
    street = len(depth) - 1
    original = np.asarray(depth[street], dtype=np.float32)
    if n_iters <= 0 or street < 3:
        return original.copy()

    height, width = original.shape
    sky_mask = np.asarray(sky[street], dtype=bool)
    valid = (~sky_mask) & np.isfinite(original) & (original > 0)
    if valid.sum() < 100:
        return original.copy()

    use_drones = [index for index in range(street) if valid_views[index]]
    if len(use_drones) < 3:
        return original.copy()

    center = np.asarray(poses[street, :3, 3], dtype=np.float32)
    rotation = np.asarray(poses[street, :3, :3], dtype=np.float32)
    y, x = np.indices((height, width), dtype=np.float32)
    pix = np.stack([x, y, np.ones((height, width), dtype=np.float32)], axis=-1)
    rays_cam = pix @ np.linalg.inv(intrinsics[street]).T.astype(np.float32)
    rays_world = rays_cam @ rotation.T

    step = 2
    camera_rays = rays_cam[::step, ::step]
    world_rays = rays_world[::step, ::step]
    directions = world_rays / np.maximum(
        np.linalg.norm(world_rays, axis=-1, keepdims=True), np.float32(1e-6)
    )
    usable = valid[::step, ::step]

    surfaces = {
        index: compute_view_geometry(
            depth[index],
            sky[index],
            intrinsics[index],
            poses[index],
            smooth_radius=4,
            normal_stride=3,
        )
        for index in use_drones
    }

    current = original.copy()
    for _ in range(n_iters):
        subsampled = current[::step, ::step]
        local_sub = (
            camera_rays * np.where(usable, subsampled, np.float32(0.0))[..., None]
        )
        proposals: list[np.ndarray] = []

        for index in use_drones:
            transform = (np.linalg.inv(poses[index]) @ poses[street]).astype(np.float32)
            local = local_sub @ transform[:3, :3].T + transform[:3, 3]
            projected_depth = local[..., 2]
            projected = local @ intrinsics[index].T.astype(np.float32)
            with np.errstate(divide="ignore", invalid="ignore"):
                pixels = projected[..., :2] / projected_depth[..., None]
            sampled, inside, _ = sample_bilinear(
                np.asarray(depth[index], dtype=np.float32), pixels
            )
            _, _, sky_corners = sample_bilinear(
                np.asarray(sky[index], dtype=np.float32), pixels
            )
            inside &= (
                usable
                & (sky_corners.max(axis=0) < 0.5)
                & (projected_depth > 0)
                & (sampled > 0)
            )
            relative_error = np.abs(projected_depth - sampled) / np.maximum(
                sampled, np.float32(1e-6)
            )
            consistent = inside & (relative_error <= 0.15)
            if consistent.sum() < 100:
                continue

            surface = surfaces[index]
            points, _, _ = sample_bilinear(surface.world, pixels)
            normals, _, _ = sample_bilinear(surface.normals, pixels)
            lengths = np.linalg.norm(normals, axis=-1, keepdims=True)
            normals = np.where(
                lengths > 1e-6,
                normals / np.maximum(lengths, np.float32(1e-6)),
                np.float32(0.0),
            )

            denominator = np.sum(world_rays * normals, axis=-1)
            cos_face = np.sum(-directions * normals, axis=-1)
            numerator = np.sum((points - center[None, None, :]) * normals, axis=-1)
            with np.errstate(divide="ignore", invalid="ignore"):
                intersection = numerator / denominator
            good = (
                consistent
                & (lengths[..., 0] > 0.5)
                & (cos_face >= 0.18)
                & np.isfinite(intersection)
                & (intersection > 0.05)
            )
            ratio = np.where(
                good, intersection / np.maximum(subsampled, np.float32(1e-6)), np.nan
            )
            ratio = np.where((ratio >= 0.55) & (ratio <= 1.85), ratio, np.nan)
            proposals.append(np.log(ratio))

        if len(proposals) < 3:
            break
        field = _correction_field(proposals, subsampled, usable, height, width)
        if field is None:
            break
        current = current * field

    return current


def _correction_field(proposals, subsampled, usable, height, width):
    """Smooth reliable log-scale votes without mixing foreground and background."""
    rows, columns = usable.shape
    stack = np.stack(proposals, axis=0)
    counts = np.sum(np.isfinite(stack), axis=0)
    supported = counts >= 3
    if supported.sum() < 50:
        return None

    median = np.zeros((rows, columns), dtype=np.float32)
    deviation = np.ones((rows, columns), dtype=np.float32)
    votes = stack[:, supported]
    with np.errstate(all="ignore"):
        location = np.nanmedian(votes, axis=0)
        spread = np.nanmedian(np.abs(votes - location[None, :]), axis=0)
    median[supported] = location.astype(np.float32)
    deviation[supported] = spread.astype(np.float32)
    reliable = supported & np.isfinite(median) & (deviation < 0.08)
    if reliable.sum() < 50:
        return None

    # Smooth each depth band separately to preserve occlusion boundaries.
    log_d = np.log(np.maximum(subsampled, np.float32(1e-4)))
    lo, hi = (
        float(np.percentile(log_d[usable], 1)),
        float(np.percentile(log_d[usable], 99)),
    )
    bins = np.linspace(lo, max(hi, lo + 0.05), 10)
    spatial_sigma = 10.0
    depth_sigma = 0.22
    weighted_sum = np.zeros((rows, columns), dtype=np.float32)
    weight_sum = np.zeros((rows, columns), dtype=np.float32)
    correction = np.where(reliable, median, np.float32(0.0))
    confidence = reliable.astype(np.float32)
    for level in bins:
        weight = np.exp(
            -0.5 * ((log_d - np.float32(level)) / np.float32(depth_sigma)) ** 2
        ).astype(np.float32)
        weighted_sum += weight * ndimage.gaussian_filter(
            correction * weight, sigma=spatial_sigma
        )
        weight_sum += weight * ndimage.gaussian_filter(
            confidence * weight, sigma=spatial_sigma
        )
    coarse = np.exp(weighted_sum / (weight_sum + np.float32(0.05))).astype(np.float32)
    field = ndimage.zoom(coarse, (height / rows, width / columns), order=1)
    return field
