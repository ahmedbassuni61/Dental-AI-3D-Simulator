# DinoDental

DinoDental is a unified benchmark for evaluating DINOv3 across classification, detection, instance segmentation, and semantic segmentation in dental imaging.

This repository accompanies the paper `DinoDental: Benchmarking DINOv3 as a Unified Vision Encoder for Dental Image Analysis` and organizes the released codebase around the benchmark described in the manuscript.

## Overview

Dental image analysis often suffers from limited expert annotation, domain shift across acquisition settings, and substantial variation between panoramic radiographs and intraoral photographs. DinoDental is designed as an empirical benchmark to study whether DINOv3 can act as a strong off-the-shelf visual encoder for dental AI under these conditions.

The benchmark covers:

- panoramic radiographs and intraoral photographs
- image classification, object detection, instance segmentation, and semantic segmentation
- multiple DINOv3 model scales and input resolutions
- frozen training, full fine-tuning, and LoRA adaptation under matched downstream protocols

## Repository Structure

```text
DinoDental/
|-- README.md
|-- dinov3_environment_requirements.txt
|-- docs/                     # Comprehensive benchmark & engineering documentation
|-- tools/                    # Dataset conversion & Hugging Face upload utilities
|-- detection/                # MMDetection-based detection & instance segmentation
|-- classification/           # MMPreTrain-based dental classification
`-- seg/                      # MMSegmentation-based dental semantic segmentation
```

> **📖 Complete Documentation**: Detailed documentation, benchmark analyses, and guides are available in the **[`docs/`](docs/README.md)** directory:
> - [01. Overview & Architecture](docs/01_overview_and_architecture.md)
> - [02. AlphaDent Dataset & Preprocessing](docs/02_dataset_and_alphadent.md)
> - [03. Benchmarks & Results (9-Class vs. 4-Class)](docs/03_benchmarks_and_results.md)
> - [04. Small Object Detection Analysis](docs/04_small_object_detection.md)
> - [05. Hugging Face Hub Integration & UI](docs/05_huggingface_and_inference_ui.md)
> - [06. Step-by-Step Reproduction Guide](docs/06_reproduction_guide.md)

Subprojects:

- `docs/`: Comprehensive benchmark documentation and empirical findings
- `detection/`: MMDetection-based dental detection and instance segmentation experiments
- `classification/`: MMPreTrain-based dental classification experiments
- `seg/`: MMSegmentation-based dental semantic segmentation experiments

## Reproduction Guide

### Benchmark Datasets

The benchmark uses public dental imaging datasets. Download each dataset from its official source and arrange local paths according to the corresponding OpenMMLab config.

| Dataset | Modality | Main use in DinoDental | Source |
| --- | --- | --- | --- |
| OralXrays-9 | Panoramic radiographs | Detection, instance segmentation, multi-label classification | [GitHub](https://github.com/Binz-Chan/CVPR2025_OralXrays-9) |
| DENTEX | Panoramic radiographs | Detection, instance segmentation | [Grand Challenge](https://dentex.grand-challenge.org/data/) |
| ADCD | Panoramic radiographs | Detection, instance segmentation, multi-label classification | [Diagnostics article](https://www.mdpi.com/2075-4418/14/20/2336) |
| CariesXrays | Panoramic radiographs | Detection, instance segmentation | [GitHub](https://github.com/Binz-Chan/AAAI2024_CariesXrays) |
| AlphaDent | Intraoral photographs | Detection, instance segmentation, multi-label classification | [arXiv](https://arxiv.org/abs/2507.22512) |
| DentalAI | Intraoral photographs | Detection, instance segmentation, multi-label classification | [Dataset Ninja](https://datasetninja.com/dentalai) |
| Multi-center Panoramic Dataset | Panoramic radiographs | Semantic segmentation, classification | [GitHub](https://github.com/qinxin99/qinxini) |
| DC1000 | Panoramic radiographs | Semantic segmentation | [GitHub](https://github.com/Zzz512/MLUA) |
| MTMD | Panoramic radiographs | Single-label classification | [Mendeley Data](https://data.mendeley.com/datasets/xn5bz6fdm6) |

### Data Splits

For datasets with official public partitions, use the official train/validation/test lists and the evaluation protocol described in paper. For constructed 80%/20% splits, the canonical reconstruction rule is:

1. Build a UTF-8 manifest containing one relative sample id per line.
2. Normalize path separators to `/`.
3. Sort sample ids lexicographically.
4. Shuffle sorted indices with `python random.Random(seed).shuffle(indices)`.
5. Take the first `train_count` indices as train and the next `val_count` indices as validation.

The helper script writes both sample ids and sorted-list indices, so the split can be reconstructed exactly from the same manifest:

```bash
python tools/reconstruct_splits.py \
  --manifest manifests/dentex_labeled_train.txt \
  --dataset dentex \
  --seed 0 \
  --output-dir splits/dentex
```

Built-in constructed split counts:

| Dataset | Train | Val | Notes |
| --- | ---: | ---: | --- |
| DENTEX labeled training subset | 564 | 141 | Constructed from the 705 publicly labeled training images |
| MTMD | 1,053 | 264 | Constructed 80%/20% split |
| Multi-center Impacted | 1,600 | 400 | Constructed from the released training split |
| Multi-center Periodontitis | 1,600 | 400 | Constructed from the released training split |

For other constructed splits, pass explicit counts:

```bash
python tools/reconstruct_splits.py \
  --manifest manifests/example.txt \
  --train-count 9822 \
  --val-count 2627 \
  --seed 0 \
  --output-dir splits/example
```

### Table to Config

#### Main Benchmark Tables

- Panoramic Detection and Instance Segmentation Results  
  Configs: `detection/projects/ViTDet/dinov3/{dentex,oralxrays,caxries,14classes}/`

- Intraoral Detection and Instance Segmentation Results  
  Configs: `detection/projects/ViTDet/dinov3/{kouneidentalai,NineClassesKou}/`

- Panoramic Semantic Segmentation Results  
  Configs: `seg/projects/dinov3/{Impacted,Periodontitis,dc1000}/`, `seg/projects/dinov3/*_backbones/`

- Panoramic Classification Results  
  Configs: `classification/projects/dinov3_classification/configs/{dinov3_oxrays,dinov3_fourteen_classes,Muticenter3Classes,duibixuexi_single}/`

- Intraoral Multi-label Classification Results  
  Configs: `classification/projects/dinov3_classification/configs/{dentalai,alphadent,duibixuexidentai,duibixuexialphadent}/`

#### Scale and Resolution Tables

- Panoramic Detection Scale and Resolution Ablation  
  Configs: `detection/projects/ViTDet/dinov3/{dentex,oralxrays,caxries,14classes}/`

- Intraoral Detection Scale and Resolution Ablation  
  Configs: `detection/projects/ViTDet/dinov3/{kouneidentalai,NineClassesKou}/`

- Semantic Segmentation Scale and Resolution Ablation  
  Configs: `seg/projects/dinov3/{Impacted,Periodontitis}/`

- Classification Scale and Resolution Ablation  
  Configs: `classification/projects/dinov3_classification/configs/`

#### Adaptation Strategy Tables

- Panoramic Detection Adaptation Strategy Results  
  Configs: `detection/projects/ViTDet/dinov3/{dentex,oralxrays,caxries,14classes}/`

- Intraoral Detection Adaptation Strategy Results  
  Configs: `detection/projects/ViTDet/dinov3/{kouneidentalai,NineClassesKou}/`

- Semantic Segmentation Adaptation Strategy Results  
  Configs: `seg/projects/dinov3/{Impacted,Periodontitis,dc1000}/`

- Panoramic Classification Adaptation Strategy Results  
  Configs: `classification/projects/dinov3_classification/configs/`

- Intraoral Multi-label Classification Adaptation Strategy Results  
  Configs: `classification/projects/dinov3_classification/configs/{dentalai,alphadent}/`

#### Stability and LoRA Rank Tables

- Detection and Instance Segmentation Stability Results  
  Configs: same detection configs as above, repeated with seeds `0, 1, 2, 3, 4`

- Panoramic Detection LoRA Rank Ablation  
  Configs: `detection/projects/ViTDet/dinov3/*/*rank4.py`, `*rank16.py`, and default LoRA `r=8` configs

- Intraoral Detection LoRA Rank Ablation  
  Configs: `detection/projects/ViTDet/dinov3/{kouneidentalai,NineClassesKou}/` rank configs

- Semantic Segmentation LoRA Rank Ablation  
  Configs: `seg/projects/dinov3/` LoRA configs

- Panoramic Classification LoRA Rank Ablation  
  Configs: `classification/projects/dinov3_classification/configs/{dinov3_oxrays,dinov3_fourteen_classes,dinov3s}/`

- Intraoral Classification LoRA Rank Ablation  
  Configs: `classification/projects/dinov3_classification/configs/{dentalai,alphadent}/`

### Repeated Downstream Runs

The five random seeds used for repeated-run stability experiments are:

```text
0, 1, 2, 3, 4
```

When launching the downstream OpenMMLab experiments for the stability analysis, pass the seed through the runner or set the corresponding MMEngine randomness field in the config:

```python
randomness = dict(seed=0, deterministic=False)
```

Repeat the selected downstream configurations with seeds `0`, `1`, `2`, `3`, and `4`, then report mean and standard deviation across the five runs.

## Tasks

### Detection and Instance Segmentation

The `detection/` subproject contains MMDetection configs, custom DINOv3 backbones, and evaluation scripts for dental localization tasks on panoramic and intraoral data.

### Classification

The `classification/` subproject contains MMPreTrain configs, custom heads and losses, and helper scripts for single-label and multi-label dental classification.

### Semantic Segmentation

The `seg/` subproject contains MMSegmentation configs, custom datasets, and DINOv3 backbone extensions for dense dental prediction tasks.

## Installation

The complete environment record used for this project is provided in `dinov3_environment_requirements.txt`.

Recommended base environment:

- Python `3.11.13`
- PyTorch `2.5.0+cu118`
- torchvision `0.20.0+cu118`
- torchaudio `2.5.0+cu118`
- CUDA runtime `11.8`

Required OpenMMLab packages:

- `mmcv==2.1.0`
- `mmengine==0.10.7`
- `mmsegmentation==1.2.2`
- `mmdet==3.3.0`
- `mmpretrain==1.2.0`

Other commonly used packages:

- `numpy==2.2.6`
- `scipy==1.13.1`
- `matplotlib==3.10.7`
- `opencv-python==4.12.0.88`
- `prettytable==3.17.0`
- `pycocotools==2.0.10`
- `timm==1.0.22`
- `open_clip_torch==3.2.0`
- `einops==0.8.1`
- `omegaconf==2.3.0`
- `torchmetrics==1.0.3`
- `submitit==1.5.3`
- `termcolor==3.1.0`
- `packaging==24.2`
- `Pillow==11.3.0`
- `PyYAML==6.0.3`
- `tqdm==4.65.2`

Typical setup flow:

```bash
conda create -n dinodental python=3.11
conda activate dinodental
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install mmcv==2.1.0 mmengine==0.10.7
pip install mmdet==3.3.0 mmpretrain==1.2.0 mmsegmentation==1.2.2
pip install numpy scipy matplotlib opencv-python prettytable pycocotools timm open_clip_torch einops omegaconf torchmetrics submitit termcolor packaging Pillow PyYAML tqdm
```

Use `dinov3_environment_requirements.txt` as the reference when reproducing the original environment.

## Citation

If you use DinoDental in your research, please cite the accompanying paper:

```bibtex
@article{dinodental2026,
  title={DinoDental: Benchmarking DINOv3 as a Unified Vision Encoder for Dental Image Analysis},
  author={Tang, Kun and others},
  journal={},
  year={2026}
}
```

DinoDental builds on DINOv3. Please also cite the original DINOv3 work:

```bibtex
@misc{simeoni2025dinov3,
  title={{DINOv3}},
  author={Sim{\'e}oni, Oriane and Vo, Huy V. and Seitzer, Maximilian and Baldassarre, Federico and Oquab, Maxime and Jose, Cijo and Khalidov, Vasil and Szafraniec, Marc and Yi, Seungeun and Ramamonjisoa, Micha{\"e}l and Massa, Francisco and Haziza, Daniel and Wehrstedt, Luca and Wang, Jianyuan and Darcet, Timoth{\'e}e and Moutakanni, Th{\'e}o and Sentana, Leonel and Roberts, Claire and Vedaldi, Andrea and Tolan, Jamie and Brandt, John and Couprie, Camille and Mairal, Julien and J{\'e}gou, Herv{\'e} and Labatut, Patrick and Bojanowski, Piotr},
  year={2025},
  eprint={2508.10104},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2508.10104}
}
```

## Notes

- This repository contains code and configuration files only.
- Datasets, checkpoints, logs, and generated outputs are not included.
- The benchmark is intended for research and reproducible downstream evaluation rather than as a new learning algorithm.
