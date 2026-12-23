"""Large dual encoder with a shared aerial branch."""

from copy import deepcopy
from pathlib import Path

import torch
import yaml
from gmlab.components import build_component
from gmlab.models.branches import NamedBranches
from torchvision import transforms


def transform(training: bool = False):
    operations = [
        transforms.Resize(
            (518, 518), interpolation=transforms.InterpolationMode.BICUBIC
        )
    ]
    if training:
        operations.extend(
            [transforms.RandomHorizontalFlip(), transforms.ColorJitter(0.2, 0.2, 0.2)]
        )
    return transforms.Compose(
        [
            *operations,
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )


def load_model(path: Path, config: Path) -> NamedBranches:
    """Build both towers without loading pretraining weights."""
    with config.open() as stream:
        specification = yaml.safe_load(stream)["model"]
    encoders = specification["encoders"]
    for name, settings in encoders.items():
        encoder = deepcopy(settings)
        encoders[name] = encoder
        encoder["backbone"].pop("weights", None)
        encoder["backbone"]["pretrained"] = False
    model = build_component(specification)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(path)
    else:
        checkpoint_data = torch.load(
            path, map_location="cpu", weights_only=True, mmap=True
        )
        state = {
            name.removeprefix("model."): tensor
            for name, tensor in checkpoint_data["state_dict"].items()
        }
    model.load_state_dict(state, strict=True)
    return model.eval()
