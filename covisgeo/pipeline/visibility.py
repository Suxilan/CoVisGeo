"""Directed visibility between calibrated perspective views."""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .depth import DenseScene
from .surface import ViewGeometry, compute_view_geometry, sample_in_bounds


@dataclass(frozen=True)
class VisibilityOptions:
    depth_tolerance: float = 0.14
    roundtrip_px: float = 30.0
    max_lever_factor: float = 2.5
    edge_tolerance: float = 0.25
    min_view_cos: float = 0.10
    min_normal_cos: float = 0.15
    min_self_cos: float = 0.04
    smooth_radius: int = 5
    normal_stride: int = 4
    morph_close_radius: int = 3
    min_component_px: int = 80


@dataclass
class View:
    depth: np.ndarray
    sky: np.ndarray
    intrinsics: np.ndarray
    pose: np.ndarray
    surface: ViewGeometry

    @classmethod
    def from_scene(
        cls, scene: DenseScene, index: int, options: VisibilityOptions
    ) -> "View":
        """Construct a calibrated surface using a camera-to-world pose."""
        if not scene.calibration[index].accepted:
            raise ValueError("An uncalibrated view has no verified visibility")
        depth = scene.depth[index]
        sky = scene.sky[index]
        intrinsics = scene.inputs.intrinsics[index]
        pose = scene.inputs.poses[index]
        surface = compute_view_geometry(
            depth,
            sky,
            intrinsics,
            pose,
            smooth_radius=options.smooth_radius,
            normal_stride=options.normal_stride,
            edge_tolerance=options.edge_tolerance,
        )
        return cls(depth, sky, intrinsics, pose, surface)


@dataclass
class VisibilityEdge:
    source: int
    target: int
    mask: np.ndarray

    @property
    def weight(self) -> float:
        """Divide by the full source area, including sky."""
        return float(self.mask.mean())


def _normalize(v: np.ndarray) -> np.ndarray:
    nm = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(nm > 1e-6, v / np.maximum(nm, np.float32(1e-6)), np.float32(0.0))


def _sample_target(target, uv_in, edge_tolerance):
    height, width = target.depth.shape
    target_depth = target.depth.astype(np.float32, copy=False)
    x0 = np.floor(uv_in[:, 0]).astype(np.int32)
    y0 = np.floor(uv_in[:, 1]).astype(np.int32)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)

    # Check all four neighbors for sky.
    clear = ~(
        target.sky[y0, x0]
        | target.sky[y0, x1]
        | target.sky[y1, x0]
        | target.sky[y1, x1]
    )
    # Reject interpolation across depth discontinuities.
    d00, d01, d10, d11 = (
        target_depth[y0, x0],
        target_depth[y0, x1],
        target_depth[y1, x0],
        target_depth[y1, x1],
    )
    fx = (uv_in[:, 0] - x0).astype(np.float32)
    fy = (uv_in[:, 1] - y0).astype(np.float32)
    sampled = (
        (1 - fx) * (1 - fy) * d00
        + fx * (1 - fy) * d01
        + (1 - fx) * fy * d10
        + fx * fy * d11
    )
    dmin = np.minimum(np.minimum(d00, d01), np.minimum(d10, d11))
    dmax = np.maximum(np.maximum(d00, d01), np.maximum(d10, d11))
    valid_corners = np.isfinite(dmin) & np.isfinite(dmax) & (dmin > 0)
    target_edges = valid_corners & ((dmax - dmin) <= edge_tolerance * dmin)

    return sampled, clear, target_edges


def _roundtrip(source, target, to_target, pixels, depth, iy, ix, options):
    # A larger focal length or a closer source amplifies return displacement.
    inverse_projection = np.linalg.inv(target.intrinsics).T.astype(np.float32)
    to_source = np.linalg.inv(to_target).astype(np.float32)
    source_projection = source.intrinsics.T.astype(np.float32)
    homogeneous = np.concatenate(
        [pixels, np.ones((len(pixels), 1), dtype=np.float32)], axis=-1
    )
    target_rays = homogeneous @ inverse_projection
    back = (target_rays * depth[:, None]) @ to_source[:3, :3].T + to_source[:3, 3]
    reprojected = back @ source_projection
    with np.errstate(divide="ignore", invalid="ignore"):
        returned = reprojected[:, :2] / reprojected[:, 2:3]
    origin = np.stack([ix.astype(np.float32), iy.astype(np.float32)], axis=-1)
    displacement = np.linalg.norm(returned - origin, axis=-1)
    focal_ratio = float(source.intrinsics[0, 0]) / max(
        float(target.intrinsics[0, 0]), 1.0
    )
    original_depth = source.depth[iy, ix]
    lever = np.clip(
        np.float32(focal_ratio)
        * (depth / np.maximum(original_depth, np.float32(1e-6))),
        np.float32(1.0),
        np.float32(options.max_lever_factor),
    )
    limit = np.float32(options.roundtrip_px) * lever

    return displacement, limit, back[:, 2] > 0


def _facing(source, target, points, pixels, iy, ix, options):
    # Both cameras must face the same side of the surface.
    source_normals = source.surface.normals[iy, ix]
    valid_normals = source.surface.normal_valid[iy, ix]
    sampled_normals = sample_in_bounds(target.surface.normals, pixels)
    length = np.linalg.norm(sampled_normals, axis=-1, keepdims=True)
    target_normals = np.where(
        length > 1e-6,
        sampled_normals / np.maximum(length, np.float32(1e-6)),
        np.float32(0.0),
    )

    source_world = points @ source.pose[:3, :3].T.astype(np.float32) + source.pose[
        :3, 3
    ].astype(np.float32)
    target_world = sample_in_bounds(target.surface.world, pixels)

    source_center = source.pose[:3, 3].astype(np.float32)[None, :]
    target_center = target.pose[:3, 3].astype(np.float32)[None, :]
    self_cos = np.sum(
        source_normals * _normalize(source_center - source_world), axis=-1
    )
    forward_cos = np.sum(
        source_normals * _normalize(target_center - source_world), axis=-1
    )
    reverse_cos = np.sum(
        target_normals * _normalize(source_center - target_world), axis=-1
    )
    alignment = np.sum(source_normals * target_normals, axis=-1)

    front_facing = (
        valid_normals
        & (length[:, 0] > 0.5)
        & (self_cos >= options.min_self_cos)
        & (forward_cos >= options.min_view_cos)
        & (reverse_cos >= options.min_view_cos)
        & (alignment >= options.min_normal_cos)
    )

    return front_facing


def directed_visibility(
    source: View,
    target: View,
    options: VisibilityOptions | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a source-frame mask and the corresponding target pixel coordinates."""
    options = options or VisibilityOptions()
    height, width = source.depth.shape
    if source.depth.shape != target.depth.shape:
        raise ValueError("Visibility requires a common raster size")
    source_depth = source.depth.astype(np.float32, copy=False)
    valid_source = (~source.sky) & np.isfinite(source_depth) & (source_depth > 0)
    source_points = (
        source.surface.rays
        * np.where(valid_source, source_depth, np.float32(0.0))[..., None]
    )

    to_target = (np.linalg.inv(target.pose) @ source.pose).astype(np.float32)
    target_points = source_points @ to_target[:3, :3].T + to_target[:3, 3]
    projected = target_points @ target.intrinsics.T.astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        target_pixels = projected[..., :2] / projected[..., 2:3]

    finite_uv = np.isfinite(target_pixels).all(axis=-1)
    inside = (
        valid_source
        & finite_uv
        & (target_points[..., 2] > 0)
        & (target_pixels[..., 0] >= 0)
        & (target_pixels[..., 0] <= width - 1)
        & (target_pixels[..., 1] >= 0)
        & (target_pixels[..., 1] <= height - 1)
    )
    if not inside.any():
        return np.zeros((height, width), dtype=bool), target_pixels

    # Evaluate the remaining checks only for in-bounds projections.
    iy, ix = np.nonzero(inside)
    uv_in = target_pixels[iy, ix]
    sampled, clear, target_edges = _sample_target(target, uv_in, options.edge_tolerance)
    projected_depth = target_points[iy, ix, 2]
    relative_error = np.abs(projected_depth - sampled) / np.maximum(
        sampled, np.float32(1e-6)
    )
    # Keep a wider depth band for filling small holes.
    near_surface = (
        clear
        & np.isfinite(sampled)
        & (sampled > 0)
        & (relative_error <= options.depth_tolerance * 1.35)
    )
    if not near_surface.any():
        return np.zeros((height, width), dtype=bool), target_pixels

    # Use the narrower band for round-trip and normal checks.
    iy = iy[near_surface]
    ix = ix[near_surface]
    pixels = uv_in[near_surface]
    depth = sampled[near_surface]
    depth_error = relative_error[near_surface]
    edge_ok = target_edges[near_surface]

    displacement, limit, positive = _roundtrip(
        source, target, to_target, pixels, depth, iy, ix, options
    )
    near_source = (
        positive & np.isfinite(displacement) & (displacement < limit * np.float32(1.35))
    )
    if not near_source.any():
        return np.zeros((height, width), dtype=bool), target_pixels

    iy, ix = iy[near_source], ix[near_source]
    pixels = pixels[near_source]
    depth_error = depth_error[near_source]
    edge_ok = edge_ok[near_source]
    return_error = displacement[near_source]
    return_limit = limit[near_source]

    front_facing = _facing(
        source, target, source_points[iy, ix], pixels, iy, ix, options
    )
    consistent = (
        front_facing
        & edge_ok
        & source.surface.edge_ok[iy, ix]
        & (depth_error <= options.depth_tolerance)
        & (return_error < return_limit)
    )

    visible = np.zeros((height, width), dtype=bool)
    visible[iy[consistent], ix[consistent]] = True

    # Limit hole filling to front-facing points within the wider band.
    if options.morph_close_radius > 0 and visible.any():
        guard = np.zeros((height, width), dtype=bool)
        guard[iy[front_facing], ix[front_facing]] = True
        yy, xx = np.ogrid[
            -options.morph_close_radius : options.morph_close_radius + 1,
            -options.morph_close_radius : options.morph_close_radius + 1,
        ]
        disk = (
            xx * xx + yy * yy
        ) <= options.morph_close_radius * options.morph_close_radius
        closed = ndimage.binary_closing(visible, structure=disk)
        visible = visible | (closed & guard)

    if options.min_component_px > 0 and visible.any():
        labels, components = ndimage.label(visible)
        if components > 0:
            sizes = np.bincount(labels.ravel())
            keep = sizes >= options.min_component_px
            keep[0] = False
            visible = keep[labels]

    return visible, target_pixels


def street_drone_edges(
    scene: DenseScene, options: VisibilityOptions | None = None
) -> Iterator[VisibilityEdge]:
    """Yield both measured directions. Missing edges remain unknown, even at export."""
    options = options or VisibilityOptions()
    if not scene.inputs.has_street:
        raise ValueError("A street view is required")
    street = len(scene.depth) - 1
    if not scene.calibration[street].accepted:
        return
    ground = View.from_scene(scene, street, options)
    for index in range(street):
        if not scene.calibration[index].accepted:
            continue
        drone = View.from_scene(scene, index, options)
        forward, _ = directed_visibility(ground, drone, options)
        yield VisibilityEdge(street, index, forward)
        reverse, _ = directed_visibility(drone, ground, options)
        yield VisibilityEdge(index, street, reverse)
