"""Align dense predictions to sparse reconstruction depths."""

from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy.optimize import least_squares

from .surface import sample_bilinear


@dataclass(frozen=True)
class Calibration:
    method: str
    anchors: int
    log_mad: float | None

    @property
    def accepted(self) -> bool:
        return self.method != "rejected"


def fit_affine_disparity(
    sampled: np.ndarray,
    reference: np.ndarray,
    full_depth: np.ndarray,
    *,
    min_slope: float = 0.02,
    min_dynamic_ratio: float = 1.20,
) -> tuple[np.ndarray, float, float, float] | None:
    """Fit 1/z = a/d + b with a positive slope.

    Return the corrected depth, slope, intercept and log MAD, or None.
    """

    disparity = 1.0 / np.maximum(sampled, 1e-4)
    target = 1.0 / np.maximum(reference, 1e-4)
    initial_slope = max(
        float(np.median(target / np.maximum(disparity, 1e-6))), min_slope
    )

    def residuals(params: np.ndarray) -> np.ndarray:
        estimate = np.maximum(params[0] * disparity + params[1], 1e-4)
        return np.log(estimate) - np.log(target)

    fit = least_squares(
        residuals,
        [initial_slope, 0.0],
        bounds=([min_slope, -10.0], [100.0, 100.0]),
        loss="soft_l1",
        f_scale=0.1,
    )
    a, b = float(fit.x[0]), float(fit.x[1])
    floor = max(1e-3, 0.15 * float(np.percentile(target, 5)))
    calibrated = (1.0 / np.maximum(a / np.maximum(full_depth, 1e-4) + b, floor)).astype(
        np.float32
    )

    valid = np.isfinite(calibrated) & (calibrated > 0)
    if valid.sum() < 100:
        return None
    p10, p90 = np.percentile(calibrated[valid], [10, 90])
    if p90 / max(p10, 1e-6) < min_dynamic_ratio:
        return None
    fitted = 1.0 / np.maximum(a * disparity + b, floor)
    mad = float(np.median(np.abs(np.log(reference / fitted))))
    return calibrated, a, b, mad


def fit_anchor_guided_depth(
    xy: np.ndarray,
    sampled: np.ndarray,
    reference: np.ndarray,
    full_depth: np.ndarray,
    *,
    sigma_xy: float = 45.0,
    sigma_log_d: float = 0.35,
    max_raw_mad: float = 0.35,
) -> tuple[np.ndarray, float, float] | None:
    """Interpolate anchor log scales on a quarter-resolution depth-aware grid."""
    valid = (
        np.isfinite(sampled)
        & np.isfinite(reference)
        & (sampled > 1e-4)
        & (reference > 1e-4)
    )
    if int(valid.sum()) < 20:
        return None
    anchor_x = np.asarray(xy[valid, 0], dtype=np.float32)
    anchor_y = np.asarray(xy[valid, 1], dtype=np.float32)
    predicted = np.asarray(sampled[valid], dtype=np.float32)
    measured = np.asarray(reference[valid], dtype=np.float32)

    log_ratio = np.log(measured / predicted)
    median = float(np.median(log_ratio))
    raw_mad = float(np.median(np.abs(log_ratio - median)))
    if raw_mad > max_raw_mad:
        return None

    # Clip anchor residuals before interpolating the scale field.
    clipped = np.clip(log_ratio, median - 1.2, median + 1.2)
    if len(anchor_x) > 600:
        idx = np.linspace(0, len(anchor_x) - 1, 600).astype(int)
        sample_x, sample_y, sample_depth, sample_ratio = (
            anchor_x[idx],
            anchor_y[idx],
            predicted[idx],
            clipped[idx],
        )
    else:
        sample_x, sample_y, sample_depth, sample_ratio = (
            anchor_x,
            anchor_y,
            predicted,
            clipped,
        )

    full = np.asarray(full_depth, dtype=np.float32)
    height, width = full.shape
    step = 4
    grid_y, grid_x = np.mgrid[0:height:step, 0:width:step].astype(np.float32)
    log_grid = np.log(np.maximum(full[::step, ::step], np.float32(1e-4)))
    log_samples = np.log(np.maximum(sample_depth, np.float32(1e-4)))

    spatial_variance = np.float32(2.0 * (sigma_xy**2))
    depth_variance = np.float32(2.0 * (sigma_log_d**2))
    weighted_sum = np.full(grid_y.shape, np.float32(0.02 * median), dtype=np.float32)
    weight_sum = np.full(grid_y.shape, np.float32(0.02), dtype=np.float32)
    for index in range(len(sample_x)):
        weight = np.exp(
            -((grid_x - sample_x[index]) ** 2 + (grid_y - sample_y[index]) ** 2)
            / spatial_variance
            - ((log_grid - log_samples[index]) ** 2) / depth_variance
        )
        weighted_sum += weight * sample_ratio[index]
        weight_sum += weight
    coarse = weighted_sum / weight_sum
    field = np.asarray(
        Image.fromarray(coarse).resize(
            (width, height), resample=Image.Resampling.BILINEAR
        ),
        dtype=np.float32,
    )
    calibrated = np.where(
        np.isfinite(full) & (full > 0), full * np.exp(field), np.float32(0.0)
    ).astype(np.float32)

    columns = np.clip(np.rint(anchor_x).astype(int), 0, width - 1)
    rows = np.clip(np.rint(anchor_y).astype(int), 0, height - 1)
    corrected = calibrated[rows, columns]
    good = np.isfinite(corrected) & (corrected > 1e-4)
    if int(good.sum()) < 20:
        return None
    post_mad = float(np.median(np.abs(np.log(measured[good] / corrected[good]))))
    return calibrated, float(np.exp(median)), post_mad


def calibrate_depth(
    depth: np.ndarray,
    pixels: np.ndarray,
    reference: np.ndarray,
    min_anchors: int = 20,
    max_log_mad: float = 0.15,
) -> tuple[np.ndarray, Calibration]:
    """Try global scale, affine disparity, then spatial log-scale correction.

    A rejected map is retained for inspection only. It cannot support an edge.
    """
    sampled, inside, _ = sample_bilinear(depth, pixels)
    valid = (
        inside
        & np.isfinite(sampled)
        & (sampled > 0)
        & np.isfinite(reference)
        & (reference > 0)
    )
    sampled, reference = sampled[valid], reference[valid]
    count = len(sampled)
    if count < min_anchors:
        return depth.astype(np.float32), Calibration("rejected", count, None)

    ratios = np.log(reference / sampled)
    center = float(np.median(ratios))
    mad = float(np.median(np.abs(ratios - center)))
    if mad < max_log_mad:
        scaled = depth * float(np.exp(center))
        return scaled.astype(np.float32), Calibration("scale", count, mad)
    affine = fit_affine_disparity(sampled, reference, depth)
    if affine is not None and affine[3] < max_log_mad:
        return affine[0], Calibration("affine_disparity", count, affine[3])
    guided = fit_anchor_guided_depth(pixels[valid], sampled, reference, depth)
    if guided is not None and guided[2] < max_log_mad:
        return guided[0], Calibration("anchor_guided", count, guided[2])
    return depth.astype(np.float32), Calibration("rejected", count, mad)
