"""Render aerial surfaces and lift a registered satellite tile into the scene."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage

from ..geometry.scene import SceneGeometry
from .depth import DenseScene


@dataclass
class OrthoMap:
    """Nadir grid with heights relative to the scene center and z pointing down."""

    rgb: np.ndarray
    height: np.ndarray
    valid: np.ndarray
    origin_u: float
    origin_v: float
    gsd: float
    e_x: np.ndarray
    e_y: np.ndarray
    e_z: np.ndarray
    center: np.ndarray
    up: np.ndarray


def _ortho_basis(scene: SceneGeometry) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return right-handed (e_x, e_y, e_z) with e_z = -up (looking straight down)."""
    up = np.asarray(scene.up, dtype=np.float64)
    up = up / np.linalg.norm(up)
    e_x = np.asarray(scene.basis_u, dtype=np.float64)
    e_x = e_x - np.dot(e_x, up) * up
    e_x = e_x / np.linalg.norm(e_x)
    e_z = -up
    e_y = np.cross(e_z, e_x)
    e_y = e_y / np.linalg.norm(e_y)
    return e_x, e_y, e_z


def render_topdown_ortho(
    dense: DenseScene,
    scene: SceneGeometry,
    *,
    ortho_size: int = 768,
    max_depth_factor: float = 4.5,
) -> OrthoMap | None:
    """Render an orthomosaic and a height map from the drone depths."""
    e_x, e_y, e_z = _ortho_basis(scene)
    center = np.asarray(scene.center, dtype=np.float64)
    up = -e_z
    max_depth = float(scene.orbit_radius) * max_depth_factor

    depths = dense.depth
    skies = dense.sky
    images = dense.inputs.images
    intrinsics = dense.inputs.intrinsics
    poses = dense.inputs.poses
    n_views, height, width = depths.shape
    n_views -= int(dense.inputs.has_street)
    yy, xx = np.indices((height, width), dtype=np.float32)
    pixels = np.stack([xx, yy, np.ones((height, width), dtype=np.float32)], axis=-1)

    all_u: list[np.ndarray] = []
    all_v: list[np.ndarray] = []
    heights: list[np.ndarray] = []
    all_rgb: list[np.ndarray] = []

    for index in range(n_views):
        if not dense.calibration[index].accepted:
            continue
        depth = depths[index].astype(np.float32, copy=False)
        sky_margin = ndimage.binary_dilation(skies[index], iterations=3)
        # Discard samples spanning depth discontinuities.
        padded = np.pad(depth, ((0, 1), (0, 1)), mode="edge")
        corners = np.stack(
            [padded[:-1, :-1], padded[:-1, 1:], padded[1:, :-1], padded[1:, 1:]]
        )
        dmin = np.min(corners, axis=0)
        dmax = np.max(corners, axis=0)
        edge_ok = (
            np.isfinite(dmin)
            & np.isfinite(dmax)
            & (dmin > 0.05)
            & ((dmax - dmin) <= 0.12 * dmin)
        )
        valid = (~sky_margin) & edge_ok & (depth < max_depth)
        if valid.sum() < 100:
            continue
        inverse_projection = np.linalg.inv(intrinsics[index]).T.astype(np.float32)
        rays = pixels[valid] @ inverse_projection
        local = rays * depth[valid, None]
        rotation = poses[index, :3, :3].astype(np.float32)
        camera_center = poses[index, :3, 3].astype(np.float32)
        world = local @ rotation.T + camera_center
        offsets = world - center.astype(np.float32)
        elevation = offsets @ up.astype(np.float32)
        # Use the lowest drone altitude as an upper bound on surface height.
        ceiling = float(scene.drone_min_height) - 0.05 * float(scene.orbit_radius)
        keep = elevation < ceiling
        if keep.sum() < 50:
            continue
        all_u.append(offsets[keep] @ e_x.astype(np.float32))
        all_v.append(offsets[keep] @ e_y.astype(np.float32))
        heights.append(elevation[keep])
        all_rgb.append(images[index][valid][keep])

    if not all_u:
        return None
    horizontal = np.concatenate(all_u)
    vertical = np.concatenate(all_v)
    elevations = np.concatenate(heights)
    colors = np.concatenate(all_rgb, axis=0)

    # Include the building and the drone orbit in the grid.
    max_half = 2.2 * float(scene.orbit_radius)
    near = (np.abs(horizontal) <= max_half) & (np.abs(vertical) <= max_half)
    if near.sum() > 10000:
        u_lo, u_hi = np.quantile(horizontal[near], [0.005, 0.995])
        v_lo, v_hi = np.quantile(vertical[near], [0.005, 0.995])
    else:
        u_lo, u_hi = np.quantile(horizontal, [0.02, 0.98])
        v_lo, v_hi = np.quantile(vertical, [0.02, 0.98])
    span = min(max(float(u_hi - u_lo), float(v_hi - v_lo)) * 1.06, 2.0 * max_half)
    u_mid = 0.5 * float(u_lo + u_hi)
    v_mid = 0.5 * float(v_lo + v_hi)
    origin_u = u_mid - 0.5 * span
    origin_v = v_mid - 0.5 * span
    if span <= 0:
        return None
    gsd = span / float(ortho_size)

    px = np.floor((horizontal - origin_u) / gsd).astype(np.int32)
    py = np.floor((vertical - origin_v) / gsd).astype(np.int32)
    inside = (px >= 0) & (px < ortho_size) & (py >= 0) & (py < ortho_size)
    px, py, elevations, colors = (
        px[inside],
        py[inside],
        elevations[inside],
        colors[inside],
    )

    # Write the highest surface last at each pixel.
    order = np.argsort(elevations, kind="mergesort")
    px, py, elevations, colors = px[order], py[order], elevations[order], colors[order]

    ortho_rgb = np.zeros((ortho_size, ortho_size, 3), dtype=np.uint8)
    height_map = np.full((ortho_size, ortho_size), np.nan, dtype=np.float32)
    ortho_valid = np.zeros((ortho_size, ortho_size), dtype=bool)

    ortho_rgb[py, px] = colors
    height_map[py, px] = elevations
    ortho_valid[py, px] = True

    # Fill small interior holes with the nearest valid sample.
    closed = ndimage.binary_closing(ortho_valid, iterations=2)
    holes = closed & (~ortho_valid)
    if holes.any():
        _, (ny, nx) = ndimage.distance_transform_edt(~ortho_valid, return_indices=True)
        ortho_rgb[holes] = ortho_rgb[ny[holes], nx[holes]]
        height_map[holes] = height_map[ny[holes], nx[holes]]
        ortho_valid[holes] = True

    return OrthoMap(
        rgb=ortho_rgb,
        height=height_map,
        valid=ortho_valid,
        origin_u=origin_u,
        origin_v=origin_v,
        gsd=gsd,
        e_x=e_x,
        e_y=e_y,
        e_z=e_z,
        center=center,
        up=up,
    )


def build_virtual_satellite_camera(
    matrix: np.ndarray,
    ortho: OrthoMap,
    sat_shape: tuple[int, int],
    *,
    altitude_factor: float = 50.0,
    orbit_radius: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Back-project the registered tile through a virtual nadir camera."""
    height, width = sat_shape
    linear = matrix[:, :2].astype(np.float64)
    translation = matrix[:, 2].astype(np.float64)
    scale = float(np.hypot(linear[0, 0], linear[1, 0]))
    rotation = linear / scale  # 2x2 rotation matrix in ortho (x, y) plane

    # Express camera axes in world coordinates.
    r_x = rotation[0, 0] * ortho.e_x + rotation[1, 0] * ortho.e_y
    r_y = rotation[0, 1] * ortho.e_x + rotation[1, 1] * ortho.e_y
    r_z = np.cross(r_x, r_y)
    r_z = r_z / np.linalg.norm(r_z)
    orientation = np.stack([r_x, r_y, r_z], axis=1)  # columns are camera axes in world

    cx, cy = 0.5 * (width - 1.0), 0.5 * (height - 1.0)
    uo_c, vo_c = (linear @ np.array([cx, cy]) + translation).tolist()
    center = (
        ortho.center
        + (ortho.origin_u + uo_c * ortho.gsd) * ortho.e_x
        + (ortho.origin_v + vo_c * ortho.gsd) * ortho.e_y
    )

    altitude = float(altitude_factor * orbit_radius)
    position = center + altitude * ortho.up
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = orientation
    pose[:3, 3] = position

    pitch = scale * ortho.gsd
    focal = altitude / pitch
    intrinsics = np.array(
        [[focal, 0.0, cx], [0.0, focal, cy], [0.0, 0.0, 1.0]], dtype=np.float64
    )

    # Sample the height map at satellite pixel centers.
    yy, xx = np.indices((height, width), dtype=np.float32)
    uo = (matrix[0, 0] * xx + matrix[0, 1] * yy + matrix[0, 2]).astype(np.float32)
    vo = (matrix[1, 0] * xx + matrix[1, 1] * yy + matrix[1, 2]).astype(np.float32)

    oh, ow = ortho.height.shape
    inside = (uo >= 0) & (uo <= ow - 1) & (vo >= 0) & (vo <= oh - 1)
    heights = cv2.remap(
        np.where(ortho.valid, ortho.height, 0.0).astype(np.float32),
        uo,
        vo,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    support = cv2.remap(
        ortho.valid.astype(np.float32),
        uo,
        vo,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    sat_valid = inside & (support > 0.99) & np.isfinite(heights)
    depth = np.where(sat_valid, altitude - heights, 0.0).astype(np.float32)
    sky_sat = ~sat_valid
    return intrinsics, pose, depth, sky_sat
