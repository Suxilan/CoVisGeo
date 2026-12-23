"""One building per sample, ordered as ground, satellite and four drones."""

import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from gmlab.utils.distributed import rank, world_size
from PIL import Image
from scipy.stats import rankdata
from torch.utils.data import Dataset, Sampler

from .model import transform


@lru_cache(maxsize=128)
def read_graph(path: Path):
    """Keep unverified edges distinct from measured zeros."""
    if not path.is_file():
        return {}
    with np.load(path) as graph:
        names = graph["images"].tolist()
        return {
            (names[source], names[target]): float(value)
            for source, target, value in zip(
                graph["row"], graph["col"], graph["weight"], strict=True
            )
            if not (
                names[source].startswith("drone/")
                and names[target].startswith("drone/")
            )
        }


def sampling_weights(edges, ground, satellite, drones):
    scores = np.array(
        [
            edges.get((ground, drone), np.nan) * edges.get((drone, satellite), np.nan)
            for drone in drones
        ]
    )
    known = np.isfinite(scores)
    if known.sum() < 4:
        return None
    quantiles = (rankdata(scores[known]) - 1) / (known.sum() - 1)
    weights = np.ones(len(drones))
    weights[known] = np.exp((quantiles - 0.5) / 0.7)
    return weights / weights.sum()


class Buildings(Dataset):
    def __init__(self, root: str, seed: int = 42):
        self.root = Path(root)
        self.seed = seed
        self.transform = transform(training=True)
        self.buildings = []
        for folder in sorted((self.root / "street").iterdir()):
            if not folder.is_dir():
                continue
            building = folder.name
            streets = sorted(
                f"street/{building}/{path.name}" for path in folder.glob("*.jpg")
            )
            drones = sorted(
                f"drone/{building}/{path.name}"
                for path in (self.root / "drone" / building).glob("*.jpeg")
            )
            satellite = f"satellite/{building}/{building}.jpg"
            if streets and len(drones) >= 4 and (self.root / satellite).is_file():
                self.buildings.append((building, streets, satellite, drones))
        if not self.buildings:
            raise ValueError(f"No complete training buildings under {root}")

        if not any(
            (self.root / "gt" / building / "gt.npz").is_file()
            for building, *_ in self.buildings
        ):
            raise FileNotFoundError(
                f"No matching visibility graphs under {self.root / 'gt'}"
            )

    def __len__(self):
        return len(self.buildings)

    def __getitem__(self, sample):
        index, epoch, slot = sample
        building, streets, satellite, drones = self.buildings[index]
        edges = read_graph(self.root / "gt" / building / "gt.npz")
        rng = np.random.default_rng([self.seed, epoch, slot])
        ground = streets[rng.integers(len(streets))]
        weights = sampling_weights(edges, ground, satellite, drones)
        chosen = rng.choice(drones, 4, replace=False, p=weights)
        paths = [ground, satellite, *chosen]
        images = []
        for path in paths:
            with Image.open(self.root / path) as image:
                images.append(self.transform(image.convert("RGB")))
        values = torch.tensor(
            [[edges.get((source, target), 0.0) for target in paths] for source in paths]
        )
        known = torch.tensor(
            [[(source, target) in edges for target in paths] for source in paths]
        )
        return torch.stack(images), values, known, index


class BuildingSampler(Sampler):
    """Shuffle globally and pad the final batch with distinct earlier buildings."""

    def __init__(self, dataset, batch_size):
        self.dataset = dataset
        self.batch_size = batch_size
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        # Lightning can initialize the process group after constructing the loader.
        batches = math.ceil(len(self.dataset) / (world_size() * self.batch_size))
        return batches * self.batch_size

    def __iter__(self):
        batch_size = world_size() * self.batch_size
        if len(self.dataset) < batch_size:
            raise ValueError("Need at least one global batch of distinct buildings")
        rng = np.random.default_rng([self.dataset.seed, self.epoch])
        order = rng.permutation(len(self.dataset)).tolist()
        padding = -len(order) % batch_size
        if padding:
            earlier = order[: len(order) // batch_size * batch_size]
            order.extend(rng.choice(earlier, padding, replace=False).tolist())
        for slot in range(rank(), len(order), world_size()):
            yield order[slot], self.epoch, slot


def collate(samples):
    images, values, known, buildings = torch.utils.data.default_collate(samples)
    positions = torch.arange(len(buildings) * 6).reshape(-1, 6)
    return {
        "inputs": {
            "street": images[:, 0],
            "satellite": images[:, 1],
            "drone": images[:, 2:].flatten(0, 1),
        },
        "positions": {
            "street": positions[:, 0],
            "satellite": positions[:, 1],
            "drone": positions[:, 2:].flatten(),
        },
        "supervision": {"v": values, "k": known, "building": buildings},
    }
