# 6. Step-by-Step Reproduction Guide

This guide provides end-to-end instructions to reproduce all benchmarks on **Kaggle** (or any dual-GPU Linux environment).

---

## 6.1 Environment Preparation

### 1. Enable Dual-GPU in Kaggle
In your Kaggle notebook settings:
- **Accelerator**: Select **GPU T4 x2**.
- **Internet**: Select **Internet on**.
- **Secrets**: Under *Add-ons* $\rightarrow$ *Secrets*, add `Hugging_face` with your Hugging Face API token.

### 2. Clone Repository & Setup Environment
```bash
%cd /kaggle/working
!git clone https://github.com/ahmedbassuni61/DinoDental.git
%cd /kaggle/working/DinoDental
!git pull
```

### 3. Download DINOv3 Pretrained Weights
```bash
!mkdir -p /kaggle/working/ckpts
!wget -O /kaggle/working/ckpts/dinov3_vits16_pretrain_lvd1689m-08c60483.pth \
    https://huggingface.co/ahmedbassuni61/DinoDental/resolve/main/dinov3_vits16_pretrain_lvd1689m-08c60483.pth
```

---

## 6.2 AlphaDent Dataset Conversion

Assuming the AlphaDent dataset is mounted at `/kaggle/input/competitions/alpha-dent/AlphaDent`:

### Option A: Convert for the 4-Class Consolidated Model (Recommended)
```bash
!/opt/conda/envs/dinodental/bin/python tools/convert_alphadent.py \
    --alphadent-dir /kaggle/input/competitions/alpha-dent/AlphaDent \
    --coco-out-dir /kaggle/working/data/alphadent_coco_4cls \
    --cls-out-dir /kaggle/working/data/alphadent_cls_4cls \
    --num-classes 4
```

### Option B: Convert for the Original 9-Class Model
```bash
!/opt/conda/envs/dinodental/bin/python tools/convert_alphadent.py \
    --alphadent-dir /kaggle/input/competitions/alpha-dent/AlphaDent \
    --coco-out-dir /kaggle/working/data/alphadent_coco \
    --cls-out-dir /kaggle/working/data/alphadent_cls \
    --num-classes 9
```

---

## 6.3 Dual-GPU Training

Run distributed training via `torchrun` across both Tesla T4 GPUs:

### Train 4-Class ViT-Small LoRA (Recommended)
```bash
!/opt/conda/envs/dinodental/bin/torchrun --nproc_per_node=2 \
    detection/tools/train.py \
    detection/projects/ViTDet/dinov3/NineClassesKou/alphadent_kaggle_vits_lora_4cls.py \
    --launcher pytorch \
    --work-dir /kaggle/working/work_dirs/alphadent_det_vits_lora_4cls
```

### Train Original 9-Class ViT-Small LoRA
```bash
!/opt/conda/envs/dinodental/bin/torchrun --nproc_per_node=2 \
    detection/tools/train.py \
    detection/projects/ViTDet/dinov3/NineClassesKou/alphadent_kaggle_vits_lora.py \
    --launcher pytorch \
    --work-dir /kaggle/working/work_dirs/alphadent_det_vits_lora
```

*Note: Checkpoints will automatically synchronize to your Hugging Face model repository in real time.*

---

## 6.4 Single-Image Prediction & Interactive UI

### CLI Prediction:
```bash
!/opt/conda/envs/dinodental/bin/python detection/tools/predict.py \
    --image /path/to/test_tooth.jpg \
    --config detection/projects/ViTDet/dinov3/NineClassesKou/alphadent_kaggle_vits_lora_4cls.py \
    --checkpoint /kaggle/working/work_dirs/alphadent_det_vits_lora_4cls/best_coco_bbox_mAP_epoch_12.pth \
    --output /kaggle/working/prediction_result.jpg \
    --score-thr 0.35
```

### Interactive UI in Jupyter Notebook:
Paste and run the interactive UI cell in [`dinodent.ipynb`](../dinodent.ipynb) to upload an image from your browser and visualize mask segmentations instantly.

---

## 6.5 Troubleshooting & Tips

| Issue | Cause | Solution |
| :--- | :--- | :--- |
| `Key backend: ... not valid` | Matplotlib inline backend inherited by subprocess | Already solved in `predict.py` by forcing `MPLBACKEND = 'Agg'`. |
| `CUDA out of memory` on ViT-Base | Large batch size for ViT-Base ($768$ embed dim) | Set `batch_size = 2` in `alphadent_kaggle_vitb_lora_4cls.py`. |
| `NoneType object has no attribute 'shape'` | OpenCV failing on `.webp` images | Already solved in `predict.py` by using `PIL.Image.open().convert('RGB')`. |
| `huggingface_hub` token missing | Kaggle secret not enabled | Go to Notebook Settings $\rightarrow$ Secrets $\rightarrow$ toggle `Hugging_face`. |
