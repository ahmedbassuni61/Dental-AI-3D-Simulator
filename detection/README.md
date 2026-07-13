# DINOv3 Downstream Evaluation Bundle

This bundle packages the code related to the DINOv3 downstream detection and instance-segmentation experiments in this repository.

Included content:

- `projects/ViTDet/dinov3/`
  - All downstream experiment configs under the DINOv3 task folder.
  - The unified evaluation entrypoint `evaluate_downstream.py`.
- `mmdet/models/backbones/`
  - DINOv3, DINOv2, LoRA, BiomedCLIP, MoCoV3, and related custom backbone implementations used by the configs in `projects/ViTDet/dinov3/`.
- `configs/_base_/`
  - Base model, runtime, schedule, and dataset configs referenced by the downstream configs.
- `tools/`
  - `test.py`
  - `analysis_tools/get_flops.py`
  - `print_trainable_total.py`

Suggested entrypoint:

```bash
python projects/ViTDet/dinov3/evaluate_downstream.py list
python projects/ViTDet/dinov3/evaluate_downstream.py caxries/dinov_vitb_caxries_finetune.py --action stats
python projects/ViTDet/dinov3/evaluate_downstream.py caxries/dinov_vitb_caxries_finetune.py --action test --checkpoint /path/to/epoch_12.pth
```

Notes:

- This bundle contains code only, not checkpoints or datasets.
- Running the evaluation scripts still requires the corresponding OpenMMLab runtime environment.
