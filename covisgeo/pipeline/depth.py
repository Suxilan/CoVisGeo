"""Dense depth and sky estimation in a calibrated COLMAP frame."""

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pycolmap
import torch
from gmlab.utils.precision import (
    inference_precision_context,
    resolve_inference_precision,
)
from PIL import Image, ImageOps

from ..geometry.camera import project_points
from .calibration import Calibration, calibrate_depth
from .coupling import couple_street_depth_to_drones


@dataclass(frozen=True)
class DepthOptions:
    resolution: int = 504
    min_anchors: int = 20
    max_log_mad: float = 0.15
    coupling_iterations: int = 2


@dataclass
class DepthInputs:
    """Cameras use integer pixel centers and camera-to-world poses."""

    paths: list[Path]
    images: np.ndarray
    intrinsics: np.ndarray
    poses: np.ndarray
    anchors: list[tuple[np.ndarray, np.ndarray]]
    has_street: bool


@dataclass
class DenseScene:
    inputs: DepthInputs
    depth: np.ndarray
    sky: np.ndarray
    calibration: list[Calibration]


def _street_observations(local: pycolmap.Reconstruction):
    """Collect only local landmarks that are observed by the street camera."""
    street = local.find_image_with_name("street_query.jpg")
    if street is None:
        raise ValueError("The local reconstruction has no street camera")
    observations = {image.name: [] for image in local.images.values()}
    for point in local.points3D.values():
        links = point.track.elements
        if not any(link.image_id == street.image_id for link in links):
            continue
        for link in links:
            image = local.images[link.image_id]
            pixel = image.points2D[link.point2D_idx].xy
            observations[image.name].append((point.xyz, pixel))
    return observations


def _anchors(observations, transform, intrinsics, scale, resolution):
    if not observations:
        return np.empty((0, 2)), np.empty(0)
    points = np.array([point for point, _ in observations])
    pixels = np.array([pixel for _, pixel in observations]) * scale - 0.5
    projected, depth = project_points(transform, intrinsics, points)
    inside = ((pixels >= 0) & (pixels <= resolution - 1)).all(axis=1)
    valid = inside & (depth > 0) & (np.linalg.norm(projected - pixels, axis=1) < 2)
    return pixels[valid], depth[valid]


def prepare_inputs(
    model: pycolmap.Reconstruction,
    drone_dir: Path,
    street: Path | None = None,
    resolution: int = 504,
    *,
    local: pycolmap.Reconstruction | None = None,
) -> DepthInputs:
    """Load the frozen aerial model and optionally the accepted local BA model.

    With a separate local model, append its street-linked anchors to the original
    drone tracks. A premerged model already contains both sets of observations.
    """
    registered = sorted(
        model.images.values(),
        key=lambda image: (image.name == "street_query.jpg", image.name),
    )
    extra = {}
    if local is not None:
        if street is None or any(
            image.name == "street_query.jpg" for image in registered
        ):
            raise ValueError(
                "A local model requires a street image and a drone-only base"
            )
        extra = _street_observations(local)
        for image in registered:
            other = local.find_image_with_name(image.name)
            if other is None or not np.allclose(
                other.cam_from_world().matrix(),
                image.cam_from_world().matrix(),
                atol=1e-8,
                rtol=0,
            ):
                raise ValueError(f"Local and aerial poses disagree for {image.name}")
        registered.append(local.find_image_with_name("street_query.jpg"))
    if len(registered) < 4:
        raise ValueError(
            "Dense reconstruction requires at least four registered images"
        )
    if (registered[-1].name == "street_query.jpg") != (street is not None):
        raise ValueError("Street image and reconstruction must describe the same views")

    paths, images, intrinsics, poses, anchors = [], [], [], [], []
    for image in registered:
        is_local_street = local is not None and image.name == "street_query.jpg"
        camera = (local if is_local_street else model).cameras[image.camera_id]
        scale = np.array([resolution / camera.width, resolution / camera.height])
        calibration = camera.calibration_matrix().copy()
        calibration[:2] *= scale[:, None]
        calibration[:2, 2] -= 0.5
        transform = np.eye(4)
        transform[:3] = image.cam_from_world().matrix()
        path = street if image.name == "street_query.jpg" else drone_dir / image.name
        with Image.open(path) as raw:
            rgb = ImageOps.exif_transpose(raw).convert("RGB")
            if rgb.size != (camera.width, camera.height):
                raise ValueError(
                    f"Image dimensions disagree with calibration for {path}"
                )
            resized = rgb.resize((resolution, resolution), Image.Resampling.LANCZOS)
            images.append(np.asarray(resized))
        paths.append(path)
        intrinsics.append(calibration)
        poses.append(np.linalg.inv(transform))
        observations = []
        if not is_local_street:
            observations = [
                (model.points3D[point.point3D_id].xyz, point.xy)
                for point in image.points2D
                if point.has_point3D()
            ]
        observations.extend(extra.get(image.name, ()))
        anchors.append(
            _anchors(observations, transform, calibration, scale, resolution)
        )
    return DepthInputs(
        paths,
        np.stack(images),
        np.stack(intrinsics),
        np.stack(poses),
        anchors,
        street is not None,
    )


def _float_features(module, inputs, output):
    """Keep the DA3 backbone in BF16 but pass FP32 features to its heads."""
    if torch.is_tensor(output):
        return output.float()
    if isinstance(output, (tuple, list)):
        return type(output)(_float_features(module, inputs, item) for item in output)
    return output


class DepthEstimator:
    """Reuse DA3 weights across buildings, placing one model at a time on the GPU."""

    def __init__(self, giant: Path, metric: Path, device: str = "cuda"):
        from depth_anything_3.api import DepthAnything3

        self.device = torch.device(device)
        self.giant = DepthAnything3.from_pretrained(str(giant)).eval()
        self.metric = DepthAnything3.from_pretrained(str(metric)).eval()
        self.precision = "32-true"
        if self.device.type == "cuda":
            with torch.cuda.device(self.device):
                if torch.cuda.is_bf16_supported():
                    self.precision = "bf16-mixed"
                    self.giant.model.backbone.to(torch.bfloat16)
                    self.giant.model.backbone.register_forward_hook(_float_features)

    @contextmanager
    def _on_device(self, model, precision):
        policy = resolve_inference_precision(self.device, precision)
        try:
            model.to(self.device)
            with inference_precision_context(self.device, policy):
                yield
        finally:
            model.to("cpu")
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

    def _sky_masks(self, images, resolution):
        masks = []
        with self._on_device(self.metric, "32-true"):
            for start in range(0, len(images), 4):
                prediction = self.metric.inference(
                    list(images[start : start + 4]),
                    process_res=resolution,
                    infer_gs=False,
                )
                if prediction.sky is None:
                    raise ValueError("Expected sky masks from DA3METRIC-LARGE")
                masks.extend(prediction.sky)
        return np.stack(masks).astype(bool)

    @torch.inference_mode()
    def estimate(
        self, inputs: DepthInputs, options: DepthOptions | None = None
    ) -> DenseScene:
        """Calibrate each depth map and refine the street view using accepted drones."""
        options = options or DepthOptions()
        expected = (len(inputs.paths), options.resolution, options.resolution)
        if inputs.images.shape[:3] != expected:
            raise ValueError(
                "Input images do not match the configured depth resolution"
            )
        devices = [self.device] if self.device.type == "cuda" else []
        with (
            self._on_device(self.giant, self.precision),
            torch.random.fork_rng(devices=devices),
        ):
            torch.random.default_generator.manual_seed(42)
            if devices:
                with torch.cuda.device(self.device):
                    torch.cuda.manual_seed(42)
            prediction = self.giant.inference(
                list(inputs.images),
                extrinsics=np.linalg.inv(inputs.poses),
                intrinsics=inputs.intrinsics,
                process_res=options.resolution,
                align_to_input_ext_scale=True,
                infer_gs=False,
            )
        raw = prediction.depth
        if raw.shape != expected or not (np.isfinite(raw) & (raw > 0)).all():
            raise ValueError("DA3 returned invalid depth maps")

        depth = np.empty_like(raw, dtype=np.float32)
        calibration = []
        for index, (pixels, reference) in enumerate(inputs.anchors):
            depth[index], fit = calibrate_depth(
                raw[index], pixels, reference, options.min_anchors, options.max_log_mad
            )
            calibration.append(fit)
        sky = self._sky_masks(inputs.images, options.resolution)
        if sky.shape != expected:
            raise ValueError("Sky masks and depth maps must have identical shapes")
        if inputs.has_street and calibration[-1].accepted:
            depth[-1] = couple_street_depth_to_drones(
                depth,
                sky,
                inputs.intrinsics,
                inputs.poses,
                [fit.accepted for fit in calibration],
                n_iters=options.coupling_iterations,
            )
        return DenseScene(inputs, depth, sky, calibration)
