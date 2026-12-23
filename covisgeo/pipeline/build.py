"""Build directed co-visibility graphs from University-1652 training images."""

import argparse
import logging
from pathlib import Path

import pycolmap
import torch
from gmlab.utils.precision import (
    inference_precision_context,
    resolve_inference_precision,
)

from ..geometry.matching import AerialMatcher, FlexGlueMatcher
from ..geometry.positioning import localize_query
from ..geometry.scene import registered_cameras
from .depth import DepthEstimator, prepare_inputs
from .drone import drone_edges
from .export import DirectedGraph
from .reconstruction import reconstruct
from .satellite import align_satellite, satellite_edges
from .visibility import street_drone_edges

logger = logging.getLogger(__name__)


class GraphBuilder:
    """Keep the matching and depth models loaded across buildings."""

    def __init__(self, weights: Path, device: str = "cuda"):
        import vismatch

        self.device = torch.device(device)
        self.primary = AerialMatcher(weights / "aerial_mast3r", device)
        self.verifier = FlexGlueMatcher(weights / "flexglue/flexglue.pth", device)
        self.depth = DepthEstimator(
            weights / "da3/DA3-GIANT-1.1", weights / "da3/DA3METRIC-LARGE", device
        )
        self.matcher = vismatch.get_matcher("romav2", device=device)

    def build(
        self,
        train: Path,
        model_dir: Path | None,
        building: str,
        *,
        preview: bool = False,
    ) -> DirectedGraph:
        """Reuse one aerial estimate even if no street pose passes."""
        graph = DirectedGraph(building)
        drone_dir = train / "drone" / building
        model = (
            reconstruct(drone_dir)
            if model_dir is None
            else pycolmap.Reconstruction(model_dir)
        )
        if model_dir is not None and any(
            camera.model_name not in {"PINHOLE", "SIMPLE_PINHOLE"}
            for camera in model.cameras.values()
        ):
            raise ValueError(
                "Undistort the input COLMAP reconstruction before projection"
            )
        cameras, scene = registered_cameras(model)
        drones = {view: drone_dir / f"image-{view:02d}.jpeg" for view in cameras}
        if {path.name for path in drones.values()} != {
            image.name for image in model.images.values()
        }:
            raise ValueError(
                "Expected University-1652 drone names such as image-01.jpeg"
            )

        tile = train / "satellite" / building / f"{building}.jpg"
        if not tile.is_file():
            raise FileNotFoundError(tile)
        logger.info("%s: estimating aerial depth", building)
        orbit = self.depth.estimate(prepare_inputs(model, drone_dir))
        names = [path.relative_to(train).as_posix() for path in orbit.inputs.paths]
        if preview:
            graph.set_scene(model, scene, names, orbit.inputs)
        graph.add_edges(names, drone_edges(orbit, device=self.device))
        # Restore full FP32 precision for RoMaV2 after depth estimation.
        policy = resolve_inference_precision(
            self.device, "32-true", matmul_tf32=False, cudnn_tf32=False
        )
        with inference_precision_context(self.device, policy):
            satellite = align_satellite(tile, orbit, scene, self.matcher)
        if satellite is None:
            logger.warning("%s: satellite registration unverified", building)
        else:
            if preview:
                graph.add_camera(
                    tile.relative_to(train).as_posix(),
                    satellite.view.intrinsics,
                    satellite.view.pose,
                )
            graph.add_edges(
                [*names, tile.relative_to(train).as_posix()],
                satellite_edges(orbit, satellite),
            )
        del orbit

        for street in sorted((train / "street" / building).glob("*.jpg")):
            logger.info("%s: localizing %s", building, street.name)
            result = localize_query(
                street, drones, cameras, scene, self.primary, self.verifier
            )
            if not result.accepted:
                logger.info("Skipped %s (%s)", street.name, ", ".join(result.reasons))
                continue
            inputs = prepare_inputs(
                model, drone_dir, street, local=result.primary.reconstruction
            )
            dense = self.depth.estimate(inputs)
            if not dense.calibration[-1].accepted:
                logger.info("Skipped %s (depth calibration failed)", street.name)
                continue
            if preview:
                graph.add_camera(
                    street.relative_to(train).as_posix(),
                    inputs.intrinsics[-1],
                    inputs.poses[-1],
                )
            graph.add_edges(
                [path.relative_to(train).as_posix() for path in inputs.paths],
                street_drone_edges(dense),
            )
        return graph


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "building", nargs="?", help="One building ID. Defaults to all drone folders."
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Save scene geometry for the read-only viewer",
    )
    parser.add_argument(
        "--train", type=Path, required=True, help="University-1652 train directory"
    )
    parser.add_argument(
        "--model", type=Path, help="Reuse a pinhole COLMAP map for one building"
    )
    parser.add_argument(
        "--weights",
        type=Path,
        required=True,
        help="MASt3R, FlexGlue and DA3 weights root",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Parent directory of building graphs"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.model and not args.building:
        parser.error("--model requires one building ID")
    buildings = (
        [args.building]
        if args.building
        else sorted(
            folder.name
            for folder in (args.train / "drone").iterdir()
            if folder.is_dir()
        )
    )
    if not buildings:
        parser.error("No drone folders found")
    builder = GraphBuilder(args.weights)
    failed = []
    for building in buildings:
        if (args.output / building).exists():
            if args.building:
                parser.error("The output building directory already exists")
            logger.info("Skipping existing output for %s", building)
            continue
        try:
            graph = builder.build(
                args.train, args.model, building, preview=args.preview
            )
            logger.info("Saved %s", graph.save(args.output))
        except (ValueError, FileNotFoundError) as error:
            if args.building:
                raise
            logger.warning("%s: %s", building, error)
            failed.append(building)
    if failed:
        raise SystemExit(f"Could not build graphs for {', '.join(failed)}")


if __name__ == "__main__":
    main()
