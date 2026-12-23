"""Build aerial tracks from matches that share a ground-image keypoint."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .camera import camera_center, reprojection_error
from .scene import Cameras, SceneGeometry

Observations = dict[int, np.ndarray]


@dataclass
class QueryGroup:
    """One ground pixel and at most one matching pixel per aerial view."""

    pixel: np.ndarray
    observations: Observations
    spread_px: float


@dataclass
class Track:
    """A ground observation linked to a point triangulated from aerial inliers."""

    pixel: np.ndarray
    point: np.ndarray
    observations: Observations
    parallax_deg: float
    spread_px: float
    input_views: int


@dataclass
class Matches:
    """Corresponding ground and drone pixels (N, 2) in COLMAP coordinates."""

    ground: np.ndarray
    drone: np.ndarray
    confidence: np.ndarray

    def filtered(self, threshold: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        keep = self.confidence >= threshold
        return (
            self.ground[keep],
            self.drone[keep].astype(float, copy=False),
            self.confidence[keep],
        )

    @classmethod
    def load(cls, path: Path) -> "Matches":
        """Read integer-centered matcher output and convert to COLMAP pixel centers."""
        with np.load(path) as data:
            keep = data["valid_mask"].astype(bool) & data["mutual_mask"].astype(bool)
            return cls(
                data["keypoints_query"][keep] + 0.5,
                data["keypoints_drone"][keep] + 0.5,
                data["confidence"][keep],
            )


def _clusters(points: np.ndarray, order: list[int], radius: float):
    """Limit the entire cluster diameter so chains cannot join distinct features."""
    tree = cKDTree(points)
    used = set()
    for seed in order:
        if seed in used:
            continue
        neighbors = tree.query_ball_point(points[seed], radius)
        neighbors.sort(key=lambda index: np.linalg.norm(points[index] - points[seed]))
        members = [seed]
        for index in neighbors:
            if index in used or index == seed:
                continue
            distances = np.linalg.norm(points[members] - points[index], axis=1)
            if distances.max() <= radius:
                members.append(index)
        used.update(members)
        yield members


def cluster_query_observations(
    matches: dict[int, Matches], radius_px: float = 2.0, min_confidence: float = 0.3
) -> list[QueryGroup]:
    """Cluster mutual matches from all views in input order.

    Prefer seeds supported by more distinct views, then higher confidence.
    Within a view, break confidence ties by distance to the seed.
    """
    exact = defaultdict(list)
    for view, pair in matches.items():
        query, drone, scores = pair.filtered(min_confidence)
        for pixel, target, score in zip(query, drone, scores, strict=True):
            key = tuple(round(float(value), 5) for value in pixel)
            exact[key].append((view, target, float(score)))
    if not exact:
        return []

    points = np.array(list(exact))
    entries = list(exact.values())

    def priority(index):
        views = {view for view, _, _ in entries[index]}
        return -len(views), -max(score for _, _, score in entries[index])

    order = sorted(range(len(points)), key=priority)
    groups = []
    for members in _clusters(points, order, radius_px):
        seed = points[members[0]]
        best = {}
        observations = {}
        spread = 0.0
        for index in members:
            distance = float(np.linalg.norm(points[index] - seed))
            spread = max(spread, distance)
            for view, target, score in entries[index]:
                rank = (score, -distance)
                if view not in best or rank > best[view]:
                    best[view] = rank
                    observations[view] = target
        groups.append(QueryGroup(seed, observations, spread))
    return groups


def _projection_rows(intrinsics, pose, pixel):
    ray = np.linalg.solve(intrinsics, np.r_[pixel, 1.0])
    return ray[:2, None] * pose[2] - pose[:2]


def triangulate_dlt(
    observations: Observations,
    cameras: Cameras,
    *,
    street: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Fit a world point by DLT. Optional street input is (intrinsics, pose, pixel)."""
    rows = [
        _projection_rows(*cameras[view], pixel) for view, pixel in observations.items()
    ]
    if street is not None:
        rows.append(_projection_rows(*street))
    if len(rows) < 2:
        raise ValueError("Triangulation requires at least two observations")
    _, _, vectors = np.linalg.svd(np.vstack(rows), full_matrices=False)
    point = vectors[-1]
    if abs(point[3]) < 1e-10:
        return np.full(3, np.nan)
    return point[:3] / point[3]


def aerial_reprojection_errors(
    point: np.ndarray, observations: Observations, cameras: Cameras
) -> dict[int, float]:
    """Return pixel errors indexed by aerial view."""
    errors = {}
    for view, pixel in observations.items():
        intrinsics, pose = cameras[view]
        errors[view] = float(
            reprojection_error(pose, intrinsics, point[None], pixel[None])[0]
        )
    return errors


def max_parallax_deg(point: np.ndarray, views: list[int], cameras: Cameras) -> float:
    """Return the widest angle between viewing rays to the point."""
    rays = point - np.array([camera_center(cameras[view][1]) for view in views])
    lengths = np.linalg.norm(rays, axis=1, keepdims=True)
    if np.any(lengths < 1e-10):
        return 0.0
    rays = rays / lengths
    return float(np.degrees(np.arccos(np.clip((rays @ rays.T).min(), -1, 1))))


def _candidate_pairs(poses):
    pairs = np.array(list(combinations(range(len(poses)), 2)))
    if len(pairs) <= 48:
        return pairs
    # Combine the 16 widest baselines with 32 draws from all pairs, then deduplicate.
    centers = -np.einsum("nji,nj->ni", poses[:, :3, :3], poses[:, :3, 3])
    lengths = np.array(
        [np.linalg.norm(centers[left] - centers[right]) for left, right in pairs]
    )
    longest = np.argsort(-lengths)[:16]
    sampled = np.random.default_rng(0).choice(len(pairs), 32, replace=False)
    return pairs[np.union1d(longest, sampled)]


def _inlier_sets(observations: Observations, cameras: Cameras, threshold: float):
    """Rank pairwise hypotheses by support, breaking ties by truncated error."""
    views = sorted(observations)
    intrinsics = np.array([cameras[view][0] for view in views], dtype=float)
    poses = np.array([cameras[view][1] for view in views], dtype=float)
    pixels = np.array([observations[view] for view in views])
    rows = np.array(
        [_projection_rows(*cameras[view], observations[view]) for view in views]
    )
    systems = rows[_candidate_pairs(poses)].reshape(-1, 4, 4)
    _, _, vectors = np.linalg.svd(systems)
    points = vectors[:, -1]
    points = points[np.abs(points[:, 3]) > 1e-10]
    candidates = points[:, :3] / points[:, 3:]

    # Each candidate is scored against every observed camera.
    local = np.einsum("vij,hj->hvi", poses[:, :3, :3], candidates) + poses[:, :3, 3]
    projected = np.einsum("vij,hvj->hvi", intrinsics, local)
    projected = projected[..., :2] / np.maximum(local[..., 2:], 1e-10)
    errors = np.linalg.norm(projected - pixels, axis=-1)
    errors[local[..., 2] <= 0] = np.inf
    support = (errors < threshold).sum(axis=1)
    order = np.lexsort((np.minimum(errors, threshold).sum(axis=1), -support))
    for index in order[:5]:
        if support[index] < 2:
            break
        yield {views[j]: pixels[j] for j in np.flatnonzero(errors[index] < threshold)}


def build_aerial_tracks(
    groups: list[QueryGroup],
    cameras: Cameras,
    views: list[int],
    scene: SceneGeometry,
    *,
    aerial_reprojection_px: float = 2.5,
    min_parallax_deg: float = 2.5,
    min_consensus_fraction: float = 0.6,
) -> list[Track]:
    """Refit each candidate using its inliers and retain the first valid solution."""
    allowed = set(views)
    tracks = []
    for group in groups:
        observations = {
            view: pixel for view, pixel in group.observations.items() if view in allowed
        }
        if len(observations) < 2:
            continue
        for inliers in _inlier_sets(observations, cameras, aerial_reprojection_px):
            point = triangulate_dlt(inliers, cameras)
            if not np.isfinite(point).all():
                continue
            errors = aerial_reprojection_errors(point, inliers, cameras)
            if max(errors.values()) > aerial_reprojection_px:
                continue
            angle = max_parallax_deg(point, list(inliers), cameras)
            if angle < min_parallax_deg:
                continue
            if np.any(point < scene.bbox_low) or np.any(point > scene.bbox_high):
                continue
            if len(inliers) / len(observations) < min_consensus_fraction:
                break
            tracks.append(
                Track(
                    group.pixel,
                    point,
                    inliers,
                    angle,
                    group.spread_px,
                    len(observations),
                )
            )
            break
    return tracks
