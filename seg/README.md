# DINOv3 Dental Segmentation

This repository contains the downstream dental semantic segmentation bundle built on DINOv3 and MMSegmentation.

Included content:

- `projects/dinov3/`
  - Segmentation experiment configs, evaluation scripts, and metrics helpers.
- `mmseg/datasets/`
  - Custom dental dataset definitions.
- `mmseg/models/backbones/`
  - Custom DINOv3 FPN and LoRA backbone implementations.
- `tools/test.py`
  - MMSegmentation test entrypoint.

Suggested entrypoints:

```bash
python projects/dinov3/evaluate_downstream.py --list
python tools/test.py CONFIG CHECKPOINT
```

Dependencies:

- Use the shared environment record in `../dinov3_environment_requirements.txt`.
- Running the configs requires a compatible MMSegmentation / OpenMMLab environment.

Notes:

- This bundle contains code only, not datasets or checkpoints.
