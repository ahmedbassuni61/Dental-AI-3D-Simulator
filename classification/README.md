# DINOv3 Dental Classification

This repository contains the downstream dental classification bundle built on DINOv3 and MMPreTrain.

Included content:

- `projects/dinov3_classification/configs/`
  - Classification experiment configs for multiple dental datasets and model variants.
- `projects/dinov3_classification/models/`
  - Project-level DINOv3 model registration code.
- `mmpretrain/`
  - Custom DINOv3 backbones, LoRA modules, heads, losses, datasets, and evaluation metrics used by the configs.
- `tools/dinov3_downstream_eval.py`
  - Unified downstream evaluation entrypoint.
- `gen_multilabel_txt.py`
  - Label file generation helper.
- `convert_multilabel_txt_to_json.py`
  - Label conversion helper.

Suggested entrypoint:

```bash
python tools/dinov3_downstream_eval.py --help
```

Dependencies:

- Use the shared environment record in `../dinov3_environment_requirements.txt`.
- Running the configs requires a compatible MMPreTrain / OpenMMLab environment.

Notes:

- This bundle contains code only, not datasets or checkpoints.
- `MANIFEST.txt` records the packaged files included in this bundle.
