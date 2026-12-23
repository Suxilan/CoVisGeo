"""Depth interpolation and camera-facing surface normals."""

from dataclasses import dataclass

import numpy as np


def sample_bilinear(
    arr: np.ndarray, uv: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return bilinear values, in-bounds flags and four corner samples."""
    h, w = arr.shape[:2]
    finite = np.isfinite(uv).all(axis=-1)
    safe = np.where(finite[..., None], uv, 0.0)
    inside = (
        finite
        & (safe[..., 0] >= 0)
        & (safe[..., 0] <= w - 1)
        & (safe[..., 1] >= 0)
        & (safe[..., 1] <= h - 1)
    )
    x = np.clip(safe[..., 0], 0.0, w - 1.0)
    y = np.clip(safe[..., 1], 0.0, h - 1.0)
    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    corners = np.stack([arr[y0, x0], arr[y0, x1], arr[y1, x0], arr[y1, x1]])
    weights = np.stack(
        [
            (1 - (x - x0)) * (1 - (y - y0)),
            (x - x0) * (1 - (y - y0)),
            (1 - (x - x0)) * (y - y0),
            (x - x0) * (y - y0),
        ]
    )
    if arr.ndim == 3:
        weights = weights[..., None]
    return np.sum(corners * weights, axis=0), inside, corners


@dataclass(frozen=True)
class ViewGeometry:
    """World points and camera-facing normals for one depth map."""

    world: np.ndarray
    normals: np.ndarray
    normal_valid: np.ndarray
    edge_ok: np.ndarray
    rays: np.ndarray


def _bilateral_1d(
    depth: np.ndarray,
    valid: np.ndarray,
    axis: int,
    radius: int,
    sigma_rel: float,
) -> np.ndarray:
    """Apply a bilateral filter along one image axis."""
    if radius <= 0:
        return depth
    values = np.where(valid, depth, 0.0).astype(np.float32, copy=False)
    reference = np.maximum(values, np.float32(1e-6))
    range_factor = np.float32(0.5 / (sigma_rel * sigma_rel))
    spatial_sigma = max(radius * 0.8, 1.0)

    pad_spec = ((radius, radius), (0, 0)) if axis == 0 else ((0, 0), (radius, radius))
    padded_depth = np.pad(values, pad_spec, mode="edge")
    padded_valid = np.pad(valid, pad_spec, mode="edge")
    height, width = depth.shape

    weighted_sum = np.zeros_like(values)
    weight_sum = np.zeros_like(values)
    for delta in range(-radius, radius + 1):
        spatial_weight = np.float32(
            np.exp(-0.5 * (delta * delta) / (spatial_sigma * spatial_sigma))
        )
        if axis == 0:
            neighbor = padded_depth[radius + delta : radius + delta + height, :]
            neighbor_valid = padded_valid[radius + delta : radius + delta + height, :]
        else:
            neighbor = padded_depth[:, radius + delta : radius + delta + width]
            neighbor_valid = padded_valid[:, radius + delta : radius + delta + width]
        rel = (neighbor - values) / reference
        weight = np.where(
            valid & neighbor_valid,
            spatial_weight * np.exp(-rel * rel * range_factor),
            np.float32(0.0),
        )
        weighted_sum += weight * neighbor
        weight_sum += weight
    return np.where(
        weight_sum > 1e-9,
        weighted_sum / np.maximum(weight_sum, np.float32(1e-9)),
        values,
    )


def bilateral_smooth_depth(
    depth: np.ndarray,
    sky: np.ndarray,
    radius: int = 2,
    sigma_rel: float = 0.05,
) -> np.ndarray:
    """Smooth depth along each axis while preserving discontinuities."""
    valid = (~sky) & np.isfinite(depth) & (depth > 0)
    d32 = depth.astype(np.float32, copy=False)
    if radius <= 0 or not valid.any():
        return d32.copy()
    tmp = _bilateral_1d(d32, valid, axis=1, radius=radius, sigma_rel=sigma_rel)
    return _bilateral_1d(tmp, valid, axis=0, radius=radius, sigma_rel=sigma_rel)


def sample_in_bounds(arr: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Interpolate at in-bounds pixel coordinates."""
    height, width = arr.shape[:2]
    x = np.clip(uv[:, 0], 0.0, width - 1.0)
    y = np.clip(uv[:, 1], 0.0, height - 1.0)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    fx = (x - x0).astype(np.float32)
    fy = (y - y0).astype(np.float32)
    w00 = (1.0 - fx) * (1.0 - fy)
    w01 = fx * (1.0 - fy)
    w10 = (1.0 - fx) * fy
    w11 = fx * fy
    if arr.ndim == 3:
        w00, w01, w10, w11 = w00[:, None], w01[:, None], w10[:, None], w11[:, None]
    return w00 * arr[y0, x0] + w01 * arr[y0, x1] + w10 * arr[y1, x0] + w11 * arr[y1, x1]


def compute_view_geometry(
    depth: np.ndarray,
    sky: np.ndarray,
    intrinsics: np.ndarray,
    pose_c2w: np.ndarray,
    *,
    smooth_radius: int = 5,
    normal_stride: int = 4,
    edge_tolerance: float = 0.25,
) -> ViewGeometry:
    """Compute surface points, normals, rays and depth discontinuities."""
    height, width = depth.shape
    # A second pass stabilizes normals on textured facades.
    smoothed = bilateral_smooth_depth(depth, sky, radius=smooth_radius, sigma_rel=0.07)
    if smooth_radius >= 3:
        smoothed = bilateral_smooth_depth(
            smoothed, sky, radius=smooth_radius, sigma_rel=0.07
        )
    y, x = np.indices((height, width), dtype=np.float32)
    pixels = np.stack([x, y, np.ones((height, width), dtype=np.float32)], axis=-1)
    inverse_transpose = np.linalg.inv(intrinsics).T.astype(np.float32)
    rays = pixels @ inverse_transpose

    valid = (~sky) & np.isfinite(smoothed) & (smoothed > 0)
    local = rays * np.where(valid, smoothed, np.float32(0.0))[..., None]

    rotation = pose_c2w[:3, :3].astype(np.float32)
    center = pose_c2w[:3, 3].astype(np.float32)
    world = local @ rotation.T + center

    # Centered tangents span both sides of the pixel.
    stride = max(1, int(normal_stride))
    padded = np.pad(world, ((stride, stride), (stride, stride), (0, 0)), mode="edge")
    tangent_x = (
        padded[stride:-stride, 2 * stride :, :]
        - padded[stride:-stride, : -2 * stride, :]
    )
    tangent_y = (
        padded[2 * stride :, stride:-stride, :]
        - padded[: -2 * stride, stride:-stride, :]
    )
    normals = np.cross(tangent_x, tangent_y)
    norm = np.linalg.norm(normals, axis=-1, keepdims=True)
    normal_valid = (norm[..., 0] > 1e-6) & valid
    normals = np.where(
        normal_valid[..., None],
        normals / np.maximum(norm, np.float32(1e-6)),
        np.float32(0.0),
    )

    # Orient normals toward the observing camera.
    toward_camera = center[None, None, :] - world
    flip = np.sum(normals * toward_camera, axis=-1) < 0.0
    normals[flip] *= np.float32(-1.0)

    # Flag source cells that span a depth discontinuity.
    padded_depth = np.pad(
        depth.astype(np.float32, copy=False), ((0, 1), (0, 1)), mode="edge"
    )
    corners = np.stack(
        [
            padded_depth[:-1, :-1],
            padded_depth[:-1, 1:],
            padded_depth[1:, :-1],
            padded_depth[1:, 1:],
        ]
    )
    positive = np.isfinite(corners).all(axis=0) & (corners > 0).all(axis=0)
    edge_ok = positive & (
        (corners.max(axis=0) - corners.min(axis=0))
        <= edge_tolerance * corners.min(axis=0)
    )

    return ViewGeometry(
        world=world,
        normals=normals,
        normal_valid=normal_valid,
        edge_ok=edge_ok,
        rays=rays,
    )
