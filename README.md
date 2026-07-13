# DINO Dental Downstream Projects

This directory has been split into three GitHub-ready downstream projects:

- `detection/`: DINOv3 dental detection and instance segmentation configs and custom MMDetection backbones.
- `classification/`: DINOv3 dental classification configs, custom MMPreTrain modules, and label conversion scripts.
- `seg/`: DINOv3 dental semantic segmentation configs and custom MMSegmentation modules.

## Environment and Dependencies

The shared environment description is recorded in `dinov3_environment_requirements.txt` at the root of this directory.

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

Other commonly used packages in this project:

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

Before running any of the three projects, install the packages above and then check `dinov3_environment_requirements.txt` for the complete environment record.

## Notes

- These bundles contain code only.
- Datasets, checkpoints, logs, and generated outputs are not included.
- Each subdirectory can be published as an independent repository.
