<div align="center">
<h1>ARStereo: Rethinking Monocular Geometry Priors for Zero-Shot Non-Lambertian Stereo Matching</h1>

<p>
<b>Zhiyue Zhang</b><sup>*</sup> · <b>Muxin Liu</b><sup>*</sup> · <b><a href="https://shawlyu.github.io/">Xiaoyang Lyu</a></b> · <b><a href="https://xjqi.github.io/">Xiaojuan Qi</a></b><sup>†</sup><br>
The University of Hong Kong<br>
<sub><sup>*</sup>Equal contribution &nbsp; <sup>†</sup>Corresponding author</sub>
</p>

<h3>AAAI 2027</h3>

<a href="#"><img src="https://img.shields.io/badge/arXiv-coming%20soon-b31b1b" height="20" alt="arXiv"></a>
<a href="https://alexxx-yyer.github.io/ARStereo-page/"><img src="https://img.shields.io/badge/Project-Page-1f6feb" height="20" alt="Project Page"></a>
<a href="https://huggingface.co/AlexCheung1124/ARStereo"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-blue" height="20" alt="Model"></a>
<a href="https://huggingface.co/datasets/AlexCheung1124/ARStereo-Dataset"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Dataset-yellow" height="20" alt="Dataset"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-lightgrey" height="20" alt="License"></a>
</div>

<p align="center">
  <a href="https://alexxx-yyer.github.io/ARStereo-page/"><img src="assets/teaser.png" width="480" alt="ARStereo teaser: RMSE against recent stereo methods on KITTI, Middlebury 2021 and Booster, and visual results on Booster"></a>
</p>

> [!TIP]
> In-the-wild videos, an interactive 3D point-cloud viewer and the full benchmark tables are on the
> **[project page](https://alexxx-yyer.github.io/ARStereo-page/)**.

## Overview

**ARStereo** is a stereo matching network built on a frozen
[Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) monocular model (DA3MONO-LARGE).
A GWC cost volume gives the initial disparity, and a GRU refines it using mono features and a
surface-normal prior. The mono model only contributes structure; the metric scale comes from stereo matching.

<p align="center">
  <img src="assets/architecture.png" width="100%" alt="ARStereo architecture: M2SA adapts frozen DA3-Mono encoder features into stereo features for the cost volume; the GRU refines disparity under Surface-Consistency Guidance (SCG)">
</p>

```
ARStereo/
├── arstereo/        model, data, evaluation
├── configs/         Hydra configs (model + training recipes)
├── train.py         training
└── evaluate.py      evaluation
```

All commands are run from the repository root.

## Checkpoints

| | where |
|---|---|
| ARStereo (`--models arstereo`, trained with `train_mix_v4`) | Hugging Face [`AlexCheung1124/ARStereo`](https://huggingface.co/AlexCheung1124/ARStereo) → `checkpoints/ARStereo/final.safetensors` |
| DA3MONO-LARGE (frozen backbone) | Hugging Face [`depth-anything/DA3MONO-LARGE`](https://huggingface.co/depth-anything/DA3MONO-LARGE) → `checkpoints/DA3MONO-LARGE/` |

Download everything into `checkpoints/`:

```bash
pip install -U "huggingface_hub[cli]"
hf download depth-anything/DA3MONO-LARGE --local-dir checkpoints/DA3MONO-LARGE
hf download AlexCheung1124/ARStereo final.safetensors --local-dir checkpoints/ARStereo
```

To keep them elsewhere, edit `ckpt_root` / `dav3_ckpt` in [`arstereo/eval/configs.yaml`](arstereo/eval/configs.yaml).

## Environment setup

Tested with Python 3.10, PyTorch 2.3.1 + CUDA 11.8 on NVIDIA RTX 3090 GPUs.

```bash
conda create -n arstereo python=3.10 -y && conda activate arstereo
pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu118
pip install -e .
```

## Evaluation

### Data

All datasets are read from `$DATA_ROOT` (default: `./datasets`). Missing datasets are skipped.

```bash
export DATA_ROOT=/path/to/datasets
```

```
$DATA_ROOT/
├── MiddEval3/   Middlebury2021/   ETH3D/   kitti2012/   kitti2015/
└── booster_gt/train/
```

### Run

```bash
python evaluate.py --bench standard     --models arstereo   # Middlebury, ETH3D, KITTI, Booster
python evaluate.py --bench booster      --models arstereo   # Booster: transparent / non-transparent regions
```

Useful options: `--datasets eth3d kitti2015` (standard only), `--max-samples 1` (smoke test),
`--vis` (save disparity / error maps), `--max-disp 192` (pixels with GT ≥ this are ignored, default 192).
Metrics are written to `output_*/<model>/`.

To evaluate a new checkpoint, add an entry under `models:` in
[`arstereo/eval/configs.yaml`](arstereo/eval/configs.yaml) and register the same key in
`MODEL_CLASSES` in [`arstereo/eval/registry.py`](arstereo/eval/registry.py).

## Training

### Training data

| dataset | config key |
|---|---|
| [SceneFlow](https://lmb.informatik.uni-freiburg.de/resources/datasets/SceneFlowDatasets.en.html) (cleanpass) | `SceneFlowFull` |
| [ARSD](https://huggingface.co/datasets/AlexCheung1124/ARStereo-Dataset) (ours, simulated) | `Illumination` |
| [FoundationStereo Dataset (FSD)](https://github.com/NVlabs/FoundationStereo) | `FoundationStereo` |
| [CREStereo](https://github.com/megvii-research/CREStereo) | `CREStereo` |
| TranScene (transparent / reflective) | `TranScene` |
| [Falling Things](https://research.nvidia.com/publication/2018-06_falling-things-synthetic-dataset-3d-object-detection-and-pose-estimation) | `FallingThings` |
| [Virtual KITTI 2](https://europe.naverlabs.com/research/computer-vision/proxy-virtual-worlds-vkitti-2/) | `VirtualKITTI2` |

Training data is also read from `$DATA_ROOT`:

```
$DATA_ROOT/
├── sceneflow/   ARSD/   FSD/   CREStereo/   TranScene/   FallingThings/   vkitti2/
```

Expected folder layouts are in [`arstereo/data/stereo_dataset.py`](arstereo/data/stereo_dataset.py).

**ARSD** (our simulated dataset, ~31 GB) is on Hugging Face at [`AlexCheung1124/ARStereo-Dataset`](https://huggingface.co/datasets/AlexCheung1124/ARStereo-Dataset).
Each frame has left/right RGB under 8 lighting conditions, plus left/right disparity, surface normals
and the camera pose. Download and unpack it into `$DATA_ROOT/ARSD/training/`:

```bash
hf download AlexCheung1124/ARStereo-Dataset training.tar --repo-type dataset --local-dir $DATA_ROOT/ARSD
tar -xf $DATA_ROOT/ARSD/training.tar -C $DATA_ROOT/ARSD && rm $DATA_ROOT/ARSD/training.tar
```

### Launching

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 accelerate launch --num_processes 4 --mixed_precision bf16 \
    train.py --config-name train_mix_v4
```

Append `resume_ckpt=latest` to resume a run, or `restore_ckpt=<path>` to fine-tune from a checkpoint.
Checkpoints are saved to `save_path` every 10k steps.

### Release recipe

| | `train_mix_v4` |
|---|---|
| backbone | DA3MONO-LARGE, frozen |
| objective | sequence L1 (γ = 0.9) on `init_disp` + 16 GRU iterations, plus surface-normal shape loss (0.1, 10k-step warmup) |
| data | 7-dataset mixture above, 50k samples / epoch, crop 384 × 768 |
| batch | 2 per GPU × 4 GPUs = 8 |
| optimizer | AdamW, lr 2e-4, one-cycle schedule (pct_start 0.01), weight decay 1e-5, grad clip 1.0 |
| steps | 200k |
| max disparity | 192 |

Any config key can be overridden on the command line (Hydra), e.g. `lr=1e-4`, `total_step=100000`,
`shape_loss_weight=0`. Logs go to Weights & Biases; run `wandb offline` to keep them local.

## Acknowledgements

ARStereo builds on [PromptStereo](https://github.com/Windsrain/PromptStereo),
[Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3),
[DINOv2](https://github.com/facebookresearch/dinov2),
[IGEV-Stereo](https://github.com/gangweix/IGEV),
[RAFT-Stereo](https://github.com/princeton-vl/RAFT-Stereo) and
[MonSter](https://github.com/Junda24/MonSter). We thank the authors for releasing their code.

## Citation

```bibtex
@inproceedings{zhang2027arstereo,
  title     = {{ARStereo}: Rethinking Monocular Geometry Priors for Zero-Shot Non-Lambertian Stereo Matching},
  author    = {Zhang, Zhiyue and Liu, Muxin and Lyu, Xiaoyang and Qi, Xiaojuan},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

- **Code**: [MIT](LICENSE). Files in `arstereo/model/depth_anything_v3/` that carry a ByteDance or
  Meta copyright header are under [Apache-2.0](http://www.apache.org/licenses/LICENSE-2.0).
- **ARStereo weights**: [Apache-2.0](http://www.apache.org/licenses/LICENSE-2.0) (see the [model card](https://huggingface.co/AlexCheung1124/ARStereo)). The checkpoint also
  contains the frozen DA3MONO-LARGE backbone.
- **DA3MONO-LARGE weights**: Apache-2.0, from the official Hugging Face repository.
- **ARSD dataset**: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (see the [dataset card](https://huggingface.co/datasets/AlexCheung1124/ARStereo-Dataset)).
- **Third-party training data**: FSD, CREStereo, TranScene and the other training datasets keep
  their own licenses, some of which allow only research or non-commercial use; follow their terms
  if you download them to retrain.
