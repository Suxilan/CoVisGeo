"""Batched, directed drone visibility with fixed pixel round-trip bounds."""

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
import torch
from scipy import ndimage
from torch.nn import functional as F

from .depth import DenseScene
from .surface import compute_view_geometry
from .visibility import VisibilityEdge, VisibilityOptions


def _remove_speckles(mask: np.ndarray, minimum: int) -> np.ndarray:
    if minimum <= 0 or not mask.any():
        return mask
    labels, _ = ndimage.label(mask)
    keep = np.bincount(labels.ravel()) >= minimum
    keep[0] = False
    return keep[labels]


def _unit(vectors):
    return F.normalize(vectors, dim=-1, eps=1e-6)


class _DroneBatch:
    """Cache camera matrices and surface tensors for the valid subset of one orbit."""

    def __init__(self, scene, indices, options, device, pool):
        self.options = options
        inputs = scene.inputs
        depth = scene.depth[indices].astype(np.float32, copy=False)
        sky = scene.sky[indices]
        calibration = inputs.intrinsics[indices].astype(np.float32)
        poses = inputs.poses[indices].astype(np.float32)
        build = partial(
            compute_view_geometry,
            smooth_radius=options.smooth_radius,
            normal_stride=options.normal_stride,
            edge_tolerance=options.edge_tolerance,
        )
        surfaces = list(pool.map(build, depth, sky, calibration, poses))

        def stack(field):
            return torch.as_tensor(
                np.stack([getattr(view, field) for view in surfaces]), device=device
            )

        self.depth = torch.as_tensor(depth, device=device)
        self.sky = torch.as_tensor(sky, device=device)
        self.intrinsics = torch.as_tensor(calibration, device=device)
        self.inverse = torch.linalg.inv(self.intrinsics)
        self.poses = torch.as_tensor(poses, device=device)
        self.transforms = torch.linalg.inv(self.poses)
        self.centers = self.poses[:, :3, 3]
        self.world = stack("world")
        self.normals = stack("normals")
        self.valid_normals = stack("normal_valid")
        self.edges = stack("edge_ok")
        self.rays = stack("rays")
        _, height, width = depth.shape
        rows, columns = torch.meshgrid(
            torch.arange(height, device=device, dtype=torch.float32),
            torch.arange(width, device=device, dtype=torch.float32),
            indexing="ij",
        )
        self.pixels = torch.stack([columns, rows], dim=-1)
        radius = options.morph_close_radius
        self.kernel = None
        if radius > 0:
            rows, columns = np.ogrid[-radius : radius + 1, -radius : radius + 1]
            disk = (rows**2 + columns**2 <= radius**2).astype(np.float32)
            self.kernel = torch.from_numpy(disk)[None, None].to(device)
            self.area = float(disk.sum())

    def _sample(self, targets, pixels):
        """Use identical four-pixel neighborhoods for depth, normals and sky."""
        height, width = self.depth.shape[1:]
        x = pixels[..., 0].clamp(0, width - 1)
        y = pixels[..., 1].clamp(0, height - 1)
        x0, y0 = x.floor().long(), y.floor().long()
        x1, y1 = (x0 + 1).clamp(max=width - 1), (y0 + 1).clamp(max=height - 1)
        fx, fy = x - x0.float(), y - y0.float()
        weights = ((1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy)
        batch = targets[:, None, None]
        corners = ((batch, y0, x0), (batch, y0, x1), (batch, y1, x0), (batch, y1, x1))

        def interpolate(values):
            samples = [values[index] for index in corners]
            return sum(
                weight[..., None] * sample
                for weight, sample in zip(weights, samples, strict=True)
            )

        clear = ~torch.stack([self.sky[index] for index in corners]).any(dim=0)
        depths = torch.stack([self.depth[index] for index in corners])
        sampled = sum(
            weight * value for weight, value in zip(weights, depths, strict=True)
        )
        low, high = depths.amin(dim=0), depths.amax(dim=0)
        smooth = (low > 0) & ((high - low) <= self.options.edge_tolerance * low)
        homogeneous = torch.stack((x, y, torch.ones_like(x)), dim=-1)
        return (
            homogeneous,
            sampled,
            clear,
            smooth,
            interpolate(self.normals),
            interpolate(self.world),
        )

    def _roundtrip(self, source, targets, pixels, depth):
        rays = torch.einsum("bhwj,bij->bhwi", pixels, self.inverse[targets])
        transform = self.transforms[source] @ self.poses[targets]
        points = torch.einsum(
            "bhwj,bij->bhwi", rays * depth[..., None], transform[:, :3, :3]
        )
        points += transform[:, None, None, :3, 3]
        projected = points @ self.intrinsics[source].T
        z = points[..., 2]
        safe = torch.where(z.abs() > 1e-6, z, torch.ones_like(z))
        error = torch.linalg.norm(
            projected[..., :2] / safe[..., None] - self.pixels, dim=-1
        )
        return torch.where(z > 0, error, torch.inf)

    def masks(self, source: int, targets: torch.Tensor) -> np.ndarray:
        """Project one source into several targets and close only supported holes."""
        options = self.options
        depth = self.depth[source]
        height, width = depth.shape
        valid = ~self.sky[source] & torch.isfinite(depth) & (depth > 0)
        local = self.rays[source] * torch.where(valid, depth, 0.0)[..., None]
        world = local @ self.poses[source, :3, :3].T + self.centers[source]
        transform = self.transforms[targets] @ self.poses[source]
        points = (
            torch.einsum("hwj,bij->bhwi", local, transform[:, :3, :3])
            + transform[:, None, None, :3, 3]
        )
        projected = torch.einsum("bhwj,bij->bhwi", points, self.intrinsics[targets])
        z = points[..., 2]
        pixels = (
            projected[..., :2]
            / torch.where(z.abs() > 1e-6, z, torch.ones_like(z))[..., None]
        )
        inside = (
            valid
            & (z > 0)
            & torch.isfinite(pixels).all(dim=-1)
            & (pixels >= 0).all(dim=-1)
            & (pixels[..., 0] <= width - 1)
            & (pixels[..., 1] <= height - 1)
        )
        coords, sampled, clear, smooth, normals, surface = self._sample(
            targets, pixels.nan_to_num()
        )
        usable = inside & clear & torch.isfinite(sampled) & (sampled > 0)
        relative = (z - sampled).abs() / sampled.clamp_min(1e-6)
        error = self._roundtrip(
            source, targets, coords, torch.where(usable, sampled, 0.0)
        )

        normal = self.normals[source]
        toward_source = _unit(self.centers[source] - world)
        toward_target = _unit(self.centers[targets, None, None, :] - world)
        reverse = _unit(self.centers[source] - surface)
        target_normal = _unit(normals)
        facing = (
            usable
            & self.valid_normals[source]
            & (torch.linalg.norm(normals, dim=-1) > 0.5)
            & ((normal * toward_source).sum(-1) >= options.min_self_cos)
            & ((normal * toward_target).sum(-1) >= options.min_view_cos)
            & ((target_normal * reverse).sum(-1) >= options.min_view_cos)
            & ((normal * target_normal).sum(-1) >= options.min_normal_cos)
        )
        visible = (
            facing
            & smooth
            & self.edges[source]
            & (relative <= options.depth_tolerance)
            & (error < options.roundtrip_px)
        )
        if self.kernel is not None:
            guard = (
                facing
                & (relative <= options.depth_tolerance * 1.35)
                & (error < options.roundtrip_px * 1.4)
            )
            radius = options.morph_close_radius
            expanded = (
                F.conv2d(visible[:, None].float(), self.kernel, padding=radius) > 0.5
            )
            closed = (
                F.conv2d(expanded.float(), self.kernel, padding=radius)[:, 0]
                >= self.area - 0.5
            )
            visible |= closed & guard
        return visible.cpu().numpy()


def drone_edges(
    scene: DenseScene,
    options: VisibilityOptions | None = None,
    *,
    device: str = "cuda",
    batch_size: int = 18,
    workers: int = 6,
) -> Iterator[VisibilityEdge]:
    """Stream ordered drone pairs without storing every mask."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    options = options or VisibilityOptions()
    count = len(scene.depth) - int(scene.inputs.has_street)
    indices = [index for index in range(count) if scene.calibration[index].accepted]
    if len(indices) < 2:
        return
    clean = partial(_remove_speckles, minimum=options.min_component_px)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        batch = _DroneBatch(scene, indices, options, device, pool)
        for source, original in enumerate(indices):
            others = [index for index in range(len(indices)) if index != source]
            for start in range(0, len(others), batch_size):
                targets = others[start : start + batch_size]
                with torch.inference_mode():
                    masks = batch.masks(source, torch.tensor(targets, device=device))
                for target, mask in zip(targets, pool.map(clean, masks), strict=True):
                    yield VisibilityEdge(original, indices[target], mask)
