"""Direct ground-to-satellite retrieval with optional University-1652 scoring."""

import argparse
import csv
from pathlib import Path

import torch
from gmlab.search import exact_search_chunks
from gmlab.utils.precision import (
    inference_precision_context,
    resolve_inference_precision,
)
from PIL import Image
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.data import DataLoader, Dataset

from .model import load_model, transform


class Images(Dataset):
    def __init__(self, root: Path):
        self.paths = sorted(
            path
            for path in root.rglob("*")
            if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        if not self.paths:
            raise ValueError(f"No images found under {root}")
        self.transform = transform()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert("RGB"))


def descriptors(encoder, images, device):
    loader = DataLoader(images, batch_size=16, num_workers=4)
    return torch.cat(
        [F.normalize(encoder(batch.to(device))[0].float(), dim=-1) for batch in loader]
    )


def metrics(ranks: list[int]) -> dict[str, float]:
    """University-1652 trapezoidal AP for one correct satellite per query."""
    values = torch.tensor(ranks, dtype=torch.float64)
    recall = {f"R@{k}": (values <= k).double().mean().item() * 100 for k in (1, 5, 10)}
    ap = torch.where(values == 1, 1.0, 0.5 / values)
    return {**recall, "AP": ap.mean().item() * 100}


@torch.inference_mode()
def retrieve(
    weights: Path,
    queries: Path,
    gallery: Path,
    output: Path,
    evaluate: bool,
    config: Path,
):
    if output.exists():
        raise FileExistsError(output)
    streets, tiles = Images(queries), Images(gallery)
    if evaluate:
        index = {path.parent.name: i for i, path in enumerate(tiles.paths)}
        if len(index) != len(tiles) or any(
            path.parent.name not in index for path in streets.paths
        ):
            raise ValueError(
                "Scoring requires exactly one satellite per query building"
            )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(weights, config).to(device)
    policy = resolve_inference_precision(
        device, "32-true", matmul_tf32=False, cudnn_tf32=False
    )
    with inference_precision_context(device, policy), sdpa_kernel(SDPBackend.MATH):
        ground = descriptors(model.encoders["ground"], streets, device)
        aerial = descriptors(model.encoders["aerial"], tiles, device)
        rankings = exact_search_chunks(
            ground, aerial, k=len(tiles), backend="torch", tie_break="index"
        )
        rows, ranks = [], []
        for start, chunk in rankings:
            for query, order in zip(
                streets.paths[start : start + len(chunk)], chunk.tolist(), strict=True
            ):
                row = [
                    query.relative_to(queries),
                    tiles.paths[order[0]].relative_to(gallery),
                ]
                if evaluate:
                    ranks.append(order.index(index[query.parent.name]) + 1)
                    row.append(ranks[-1])
                rows.append(row)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["query", "top1"] + (["rank"] if evaluate else []))
        writer.writerows(rows)
    if evaluate:
        scores = metrics(ranks)
        print("  ".join(f"{key}: {value:.2f}" for key, value in scores.items()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/large.yaml"))
    for argument in ("weights", "queries", "gallery", "output"):
        parser.add_argument("--" + argument, type=Path, required=True)
    parser.add_argument(
        "--evaluate", action="store_true", help="Score using parent folder IDs"
    )
    retrieve(**vars(parser.parse_args()))
