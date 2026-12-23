"""Project a registered satellite tile and measure both drone directions."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PIL import Image

from ..geometry.scene import SceneGeometry
from .depth import DenseScene
from .orthographic import OrthoMap, build_virtual_satellite_camera, render_topdown_ortho
from .registration import Registration, register_satellite
from .surface import compute_view_geometry
from .visibility import View, VisibilityEdge, VisibilityOptions, directed_visibility


@dataclass
class SatelliteView:
    view: View
    registration: Registration
    altitude_factor: float


def satellite_view(
    ortho: OrthoMap,
    registration: Registration,
    shape: tuple[int, int],
    orbit_radius: float,
    *,
    altitude_factor: float = 50.0,
    edge_tolerance: float = 0.25,
) -> SatelliteView | None:
    """Require a reliable registration and at least half the height samples."""
    if not registration.accepted:
        return None
    if altitude_factor <= 0 or orbit_radius <= 0:
        raise ValueError("Expected a positive orbit radius and altitude factor")
    intrinsics, pose, depth, sky = build_virtual_satellite_camera(
        registration.matrix,
        ortho,
        shape,
        altitude_factor=altitude_factor,
        orbit_radius=orbit_radius,
    )
    if (~sky).mean() < 0.5:
        return None
    surface = compute_view_geometry(
        depth,
        sky,
        intrinsics,
        pose,
        smooth_radius=3,
        normal_stride=3,
        edge_tolerance=edge_tolerance,
    )
    return SatelliteView(
        View(depth, sky, intrinsics, pose, surface), registration, altitude_factor
    )


def align_satellite(
    path: Path,
    dense: DenseScene,
    scene: SceneGeometry,
    matcher: Callable,
    *,
    edge_tolerance: float = 0.25,
) -> SatelliteView | None:
    """Use a VisMatch matcher such as RoMaV2. Return None for unverified imagery."""
    ortho = render_topdown_ortho(dense, scene)
    if ortho is None:
        return None
    height, width = dense.depth.shape[1:]
    with Image.open(path) as image:
        tile = image.convert("RGB").resize((width, height), Image.Resampling.BICUBIC)
    fit = register_satellite(np.asarray(tile), ortho, matcher)
    if fit is None:
        return None
    return satellite_view(
        ortho, fit, (height, width), scene.orbit_radius, edge_tolerance=edge_tolerance
    )


def satellite_edges(
    dense: DenseScene,
    satellite: SatelliteView | None,
    options: VisibilityOptions | None = None,
) -> Iterator[VisibilityEdge]:
    """Place the satellite after the drones, before any street view."""
    if satellite is None:
        return
    options = options or VisibilityOptions()
    # Preserve a fixed world-space tolerance as the virtual camera rises.
    upward = replace(
        options,
        depth_tolerance=max(
            0.004, options.depth_tolerance * (1.8 / satellite.altitude_factor)
        ),
    )
    count = len(dense.depth) - int(dense.inputs.has_street)
    for index in range(count):
        if not dense.calibration[index].accepted:
            continue
        drone = View.from_scene(dense, index, options)
        down, _ = directed_visibility(satellite.view, drone, options)
        yield VisibilityEdge(count, index, down)
        up, _ = directed_visibility(drone, satellite.view, upward)
        yield VisibilityEdge(index, count, up)
