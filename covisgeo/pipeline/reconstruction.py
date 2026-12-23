"""Recover a pinhole drone orbit in a local coordinate frame."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pycolmap


def reconstruct(images: Path) -> pycolmap.Reconstruction:
    """Run incremental SfM and global BA, retaining only the largest connected map."""
    names = sorted(path.name for path in images.glob("image-*.jpeg"))
    if len(names) < 4:
        raise ValueError(f"Too few drone views in {images}")
    with TemporaryDirectory() as directory:
        root = Path(directory)
        database = root / "features.db"
        # Downstream projection uses a calibration matrix without lens distortion.
        pycolmap.extract_features(
            database,
            images,
            image_names=names,
            camera_mode=pycolmap.CameraMode.SINGLE,
            reader_options=pycolmap.ImageReaderOptions(camera_model="SIMPLE_PINHOLE"),
            extraction_options=pycolmap.FeatureExtractionOptions(num_threads=4),
            device=pycolmap.Device.cpu,
        )
        pycolmap.match_exhaustive(
            database,
            matching_options=pycolmap.FeatureMatchingOptions(num_threads=4),
            device=pycolmap.Device.cpu,
        )
        maps = pycolmap.incremental_mapping(
            database,
            images,
            root,
            options=pycolmap.IncrementalPipelineOptions(
                num_threads=4, min_model_size=4, random_seed=42
            ),
        )
    if not maps:
        raise ValueError(f"No connected reconstruction for {images}")
    model = max(maps.values(), key=lambda item: item.num_reg_images())
    if model.num_reg_images() < 4 or not model.num_points3D():
        raise ValueError(f"Insufficient registered geometry in {images}")
    pycolmap.bundle_adjustment(model)
    return model
