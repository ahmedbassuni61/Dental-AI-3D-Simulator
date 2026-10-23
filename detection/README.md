# DINOv3 Dental Detection

This repository contains the downstream dental detection and instance segmentation bundle built on DINOv3 and MMDetection.

Included content:

- `projects/ViTDet/dinov3/`
  - Detection and instance segmentation experiment configs across multiple dental datasets.
  - The unified evaluation entrypoint `evaluate_downstream.py`.
- `mmdet/models/backbones/`
  - Custom DINOv3, DINOv2, LoRA, BiomedCLIP, ConvNeXt, and related backbone implementations used by the configs.
- `configs/_base_/`
  - Base model, dataset, runtime, and schedule configs referenced by the project configs.
- `tools/`
  - Evaluation, FLOPs analysis, and trainable-parameter inspection helpers.

Suggested entrypoints:

```bash
python projects/ViTDet/dinov3/evaluate_downstream.py list
python projects/ViTDet/dinov3/evaluate_downstream.py caxries/dinov_vitb_caxries_finetune.py --action stats
python projects/ViTDet/dinov3/evaluate_downstream.py caxries/dinov_vitb_caxries_finetune.py --action test --checkpoint /path/to/epoch_12.pth
```

Dependencies:

- Use the shared environment record in `../dinov3_environment_requirements.txt`.
- Running the configs requires a compatible MMDetection / OpenMMLab environment.

Notes:

- This bundle contains code only, not datasets or checkpoints.
- `MANIFEST.txt` records the packaged files included in this bundle.
