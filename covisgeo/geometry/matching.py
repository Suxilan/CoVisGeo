"""Ground-to-drone matching in the original 512 x 512 pixel frame."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from gmlab.utils.precision import (
    inference_precision_context,
    resolve_inference_precision,
)
from PIL import Image

from .localization import IMAGE_SIZE, Pose
from .scene import Cameras
from .triangulation import Matches


def _check_size(path: Path) -> None:
    with Image.open(path) as image:
        if image.size != (IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError(
                f"{path} must match the {IMAGE_SIZE} x {IMAGE_SIZE} calibration"
            )


def _inside(pixels: np.ndarray, size: np.ndarray, border: int = 0) -> np.ndarray:
    return ((pixels >= border) & (pixels < size - border)).all(axis=1)


class _Matcher:
    def __init__(self, device: str):
        self.device = torch.device(device)
        self.precision = resolve_inference_precision(
            self.device, "32-true", matmul_tf32=False, cudnn_tf32=False
        )

    @torch.inference_mode()
    def match(self, query: Path, drones: dict[int, Path]) -> dict[int, Matches]:
        """Run matching in the calibration frame and restore caller precision."""
        _check_size(query)
        with inference_precision_context(self.device, self.precision):
            return self._match(query, drones)

    def _match(self, query: Path, drones: dict[int, Path]) -> dict[int, Matches]:
        raise NotImplementedError


class AerialMatcher(_Matcher):
    """Extract reciprocal correspondences with the aerial MASt3R checkpoint."""

    def __init__(self, weights: Path, device: str = "cuda"):
        from mast3r.model import AsymmetricMASt3R

        super().__init__(device)
        self.model = AsymmetricMASt3R.from_pretrained(str(weights)).eval().to(device)

    def _match(self, query: Path, drones: dict[int, Path]) -> dict[int, Matches]:
        """Return valid matches before the confidence cut used for clustering."""
        from dust3r.inference import inference
        from dust3r.utils.image import load_images
        from mast3r.fast_nn import extract_correspondences_nonsym

        ground = load_images([str(query)], size=IMAGE_SIZE, verbose=False)[0]
        results = {}
        for view, path in drones.items():
            _check_size(path)
            aerial = load_images([str(path)], size=IMAGE_SIZE, verbose=False)[0]
            aerial.update(idx=1, instance="1")
            output = inference(
                [(ground, aerial)], self.model, self.device, batch_size=1, verbose=False
            )
            first, second = output["pred1"], output["pred2"]
            source, target, confidence = extract_correspondences_nonsym(
                first["desc"][0],
                second["desc"][0],
                first["desc_conf"][0],
                second["desc_conf"][0],
                subsample=4,
                pixel_tol=3,
                device=self.device,
            )
            source = source.cpu().numpy().astype(float)
            target = target.cpu().numpy().astype(float)
            scores = confidence.cpu().numpy()
            # DUSt3R center-crops square inputs. Reject border pixels before
            # restoring coordinates in the uncropped calibration frame.
            size = ground["true_shape"][0, ::-1]
            offset = (IMAGE_SIZE - size) / 2
            valid = (
                _inside(source, size, 3)
                & _inside(target, size, 3)
                & np.isfinite(scores)
            )
            results[view] = Matches(
                source[valid] + offset + 0.5,
                target[valid] + offset + 0.5,
                scores[valid],
            )
        return results


class FlexGlueMatcher(_Matcher):
    """Independent local verification without pose-guided matching."""

    def __init__(self, weights: Path, device: str = "cuda"):
        from flexglue import FlexGlue

        super().__init__(device)
        self.model = FlexGlue(weights=str(weights), refine=False).eval().to(device)

    def _match(self, query: Path, drones: dict[int, Path]) -> dict[int, Matches]:
        """Reuse the ground descriptor across all requested drone views."""
        from flexglue.utils import load_image, pack_matches, rbd

        ground = self.model.descriptor.describe(load_image(query).to(self.device))
        size = np.array([IMAGE_SIZE, IMAGE_SIZE])
        results = {}
        devices = [self.device] if self.device.type == "cuda" else []
        for view, path in drones.items():
            _check_size(path)
            image = load_image(path).to(self.device)
            with torch.random.fork_rng(devices=devices):
                torch.random.default_generator.manual_seed(0)
                if devices:
                    with torch.cuda.device(self.device):
                        torch.cuda.manual_seed(0)
                aerial = self.model.descriptor.describe(image)
                prediction = self.model.match(dict(ground), dict(aerial))
                packed = rbd(pack_matches(prediction))
            indices = packed["matches"]
            source = packed["keypoints0"][indices[:, 0]].float().cpu().numpy()
            target = packed["keypoints1"][indices[:, 1]].float().cpu().numpy()
            scores = packed["scores"].float().cpu().numpy()
            valid = (
                _inside(source - 0.5, size)
                & _inside(target - 0.5, size)
                & np.isfinite(scores)
            )
            results[view] = Matches(source[valid], target[valid], scores[valid])
        return results


@dataclass(frozen=True)
class MatchingOptions:
    cluster_radius_px: float = 2.0
    primary_confidence: float = 0.3
    verification_confidence: float = 0.1
    primary_views: int = 6
    alternative_views: int = 3
    alternative_min_ratio: float = 0.25
    epipolar_threshold_px: float = 4.0


def epipolar_support(
    matches: dict[int, Matches], pose: Pose, cameras: Cameras, options: MatchingOptions
) -> int:
    """Count occupied 16-pixel ground cells, capped at 20 votes per view."""
    camera_to_world = np.linalg.inv(pose.world_to_camera)
    inverse = np.linalg.inv(pose.intrinsics)
    total = 0
    for view, pair in matches.items():
        calibration, transform = cameras[view]
        relative = transform @ camera_to_world
        tx, ty, tz = relative[:3, 3]
        skew = np.array([[0, -tz, ty], [tz, 0, -tx], [-ty, tx, 0]])
        fundamental = np.linalg.inv(calibration).T @ skew @ relative[:3, :3] @ inverse
        source, target, _ = pair.filtered(options.verification_confidence)
        ground = np.column_stack((source, np.ones(len(source))))
        drone = np.column_stack((target, np.ones(len(target))))
        drone_lines = ground @ fundamental.T
        ground_lines = drone @ fundamental
        residual = np.abs((drone * drone_lines).sum(axis=1))
        drone_norm = np.sqrt((drone_lines[:, :2] ** 2).sum(axis=1) + 1e-12)
        ground_norm = np.sqrt((ground_lines[:, :2] ** 2).sum(axis=1) + 1e-12)
        error = 0.5 * (residual / drone_norm + residual / ground_norm)
        inliers = source[error < options.epipolar_threshold_px]
        cells = np.unique(np.floor(inliers / 16), axis=0)
        total += min(20, len(cells))
    return total
