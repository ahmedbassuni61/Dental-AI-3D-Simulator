# DinoDental

DinoDental is a DINOv3-based dental imaging benchmark for unified downstream evaluation across classification, detection, instance segmentation, and semantic segmentation.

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
|-- Optimal-Design-layout1.tex
|-- detection/
|-- classification/
`-- seg/
```

Subprojects:

- `detection/`: MMDetection-based dental detection and instance segmentation experiments
- `classification/`: MMPreTrain-based dental classification experiments
- `seg/`: MMSegmentation-based dental semantic segmentation experiments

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

## Tasks

### Detection and Instance Segmentation

The `detection/` subproject contains MMDetection configs, custom DINOv3 backbones, and evaluation scripts for dental localization tasks on panoramic and intraoral data.

### Classification

The `classification/` subproject contains MMPreTrain configs, custom heads and losses, and helper scripts for single-label and multi-label dental classification.

### Semantic Segmentation

The `seg/` subproject contains MMSegmentation configs, custom datasets, and DINOv3 backbone extensions for dense dental prediction tasks.

## Notes

- This repository contains code and configuration files only.
- Datasets, checkpoints, logs, and generated outputs are not included.
- The benchmark is intended for research and reproducible downstream evaluation rather than as a new learning algorithm.

