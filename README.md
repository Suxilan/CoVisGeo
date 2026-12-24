# CoVisGeo

**3D Co-Visibility-Aware Ground-to-Satellite Geo-Localization**

[Xulei Shi](https://suxilan.github.io/), Wenlai Liu, Maoyu Wang, Yuting Qin, Yifan Liao, and Pengjie Tao

**TL;DR** CoVisGeo uses directed 3D co-visibility to sample drone views and align ground and satellite representations through a shared drone prototype. At inference, it matches ground images directly to satellite images without drone imagery or 3D geometry.

[![CoVisGeo project page](assets/home.webp)](https://suxilan.github.io/CoVisGeo/)

**[Project page](https://suxilan.github.io/CoVisGeo/) | [Weights](https://huggingface.co/Suxilan/CoVisGeo) | [GeoMetricLab](https://github.com/Suxilan/GeoMetricLab)**

## Results

Ground-to-satellite retrieval on [University-1652](https://github.com/layumi/University1652-Baseline).

| Model | Backbone | Input | R@1 (%) | R@5 (%) | R@10 (%) | AP (%) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| CoVisGeo-L | DINOv2 ViT-L/14 | 518 × 518 | 31.68 | 58.08 | 68.98 | 37.83 |

Pretrained weights are hosted on [Hugging Face](https://huggingface.co/Suxilan/CoVisGeo):

```bash
mkdir -p weights
curl -L https://huggingface.co/Suxilan/CoVisGeo/resolve/main/covisgeo-large.safetensors \
    -o weights/covisgeo-large.safetensors
```

## Installation

Tested with Python 3.12 and CUDA.

```bash
git clone https://github.com/Suxilan/CoVisGeo.git
cd CoVisGeo
git submodule update --init third_party/dinov2
python -m pip install -e .
export XFORMERS_DISABLED=1
```

## Evaluation

Use the test split and the CoVisGeo-L checkpoint (`weights/covisgeo-large.safetensors`) to reproduce the reported scores.

```text
data/university1652/
├── test/
│   ├── query_street/
│   └── gallery_satellite/
└── train/{street,drone,satellite,gt}/
weights/
├── covisgeo-large.safetensors
└── large.pth
```

```bash
python -m covisgeo.retrieve \
    --weights weights/covisgeo-large.safetensors \
    --queries data/university1652/test/query_street \
    --gallery data/university1652/test/gallery_satellite \
    --output outputs/predictions.csv --evaluate
```

Expected output

```text
R@1: 31.68  R@5: 58.08  R@10: 68.98  AP: 37.83
```

Omit `--evaluate` to export top-1 matches for unlabeled queries.

## Training

Save the [DINOv2 ViT-L/14 weights](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth) as `weights/large.pth`. The [training configuration](configs/large.yaml) uses four GPUs and 32 buildings per batch.

```bash
# Two-step check
python -m gmlab.train --config configs/large.yaml --dev 2

# Full training
python -m gmlab.train --config configs/large.yaml
```

To evaluate your trained model, pass `--weights outputs/large/checkpoints/last.ckpt` to the retrieval command.

## Building co-visibility graphs (optional)

This step is only needed when `train/gt/` is not available.

```bash
git submodule update --init third_party/aerial-megadepth third_party/Depth-Anything-3 third_party/FlexGlue third_party/vismatch
git -C third_party/vismatch submodule update --init vismatch/third_party/RoMaV2
python -m pip install -e '.[pipeline]'
export PYTHONPATH="$PWD/third_party/aerial-megadepth/mast3r:$PWD/third_party/Depth-Anything-3/src:$PWD/third_party/FlexGlue:$PWD/third_party/vismatch${PYTHONPATH:+:$PYTHONPATH}"
```

Install the upstream model dependencies before building the graphs.

| Model | Path under `weights/` |
| --- | --- |
| [AerialMegaDepth](https://github.com/kvuong2711/aerial-megadepth) | `aerial_mast3r/` |
| [FlexGlue](https://github.com/cvg/FlexGlue) | `flexglue/flexglue.pth` |
| [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) | `da3/DA3-GIANT-1.1/` and `da3/DA3METRIC-LARGE/` |
| [VisMatch](https://github.com/gmberton/vismatch) with RoMaV2 | Torch cache |

```bash
python -m covisgeo.pipeline.build \
    --train data/university1652/train --weights weights \
    --output data/university1652/train/gt
```

Each building has an `image_index.json` and a `gt.npz`. In the latter, `row` and `col` index the source and target in `images`. The `weight` measures the fraction of the source visible in the target. Zero means verified non-overlap, while absent edges are unknown. Automatic registration can differ from the manually checked training graphs.

![Co-visibility overview](docs/assets/overview.webp)

### 3D viewer

```bash
python -m pip install -e '.[viewer]'
python -m covisgeo.pipeline.build 0839 --preview \
    --train data/university1652/train --weights weights --output outputs/scenes
python -m covisgeo.viewer --train data/university1652/train \
    --graph outputs/scenes/0839
```

Open `http://127.0.0.1:8080` to inspect the cameras and visibility masks.

## Citation

```bibtex
@misc{covisgeo2026,
  author = {Shi, Xulei and Liu, Wenlai and Wang, Maoyu and Qin, Yuting and Liao, Yifan and Tao, Pengjie},
  title = {CoVisGeo: 3D Co-Visibility-Aware Ground-to-Satellite Geo-Localization},
  year = {2026},
  url = {https://github.com/Suxilan/CoVisGeo}
}
```

## Acknowledgments

CoVisGeo uses [University-1652](https://github.com/layumi/University1652-Baseline), [DINOv2](https://github.com/facebookresearch/dinov2), [GeoMetricLab](https://github.com/Suxilan/GeoMetricLab), and the geometry tools listed above.

## License

MIT. Third-party code, datasets and weights retain their respective licenses.
