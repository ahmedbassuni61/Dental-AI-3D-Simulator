# DinoDental Model Checkpoints & Weights Directory

This directory is the canonical local storage location for all trained neural network checkpoints across the DinoDental multi-model diagnostic pipeline.

## Directory Structure

```text
weights/
├── yolo_molora_5views_32class/
│   └── best.pt               # Champion Unified 32-Class YOLO26m MoLoRA 5-View detector (93.37% Mean DSC, 96.44% Median DSC)
├── yolo_molora_32class/
│   └── best.pt               # Stage 2 Unified 32-Class YOLO26m MoLoRA detector (94.62% DSC)
├── view_classifier/
│   └── view.pt               # (Legacy/Retired) EfficientNet-B3 Intraoral View Classifier
├── yolo_views/
│   ├── front/best.pt         # (Disjoint Baseline) YOLO26m Frontal 32-FDI tooth detector (1024x1024)
│   ├── lower/best.pt         # (Disjoint Baseline) YOLO26m Lower Arch 16-FDI tooth detector
│   └── upper/best.pt         # (Disjoint Baseline) YOLO26m Upper Arch 16-FDI tooth detector
├── sam/
│   ├── mobile_sam.pt         # Lightweight MobileSAM zero-shot instance segmenter
│   └── sam2.1_t.pt           # Untrained SAM 2.1 Tiny for boundary refinement
└── dinov3_caries/
    └── best.pt               # DINOv3-Base Faster R-CNN Zenodo Caries Detector
```

## Automatic Resolution & Hugging Face Fallback

You do **not** need to manually download weights to run DinoDental:
- All models automatically search this `weights/` directory first.
- If a checkpoint is missing locally, `dinodental` automatically downloads and caches the champion weights from the official repository:
  👉 **Hugging Face Hub:** [`ahmedbassuni61/DinoDental`](https://huggingface.co/ahmedbassuni61/DinoDental)

## Manual Download (HPC or Offline Environments)

If working in an offline environment (such as an air-gapped compute node):
```bash
# Download Champion Unified 32-Class MoLoRA Detector (Recommended)
huggingface-cli download ahmedbassuni61/DinoDental molora/stage2_unfrozen/best.pt --local-dir weights/molora

# Download MobileSAM Segmenter
huggingface-cli download ahmedbassuni61/DinoDental sam/mobile_sam.pt --local-dir weights/sam

# Download DINOv3 Caries Detector
huggingface-cli download ahmedbassuni61/DinoDental dinov3b_caries/best.pt --local-dir weights/dinov3_caries

# (Optional / Legacy) Download Disjoint YOLO view models & View Classifier
huggingface-cli download ahmedbassuni61/DinoDental yolo26m_views/front/best.pt --local-dir weights/yolo_views/front
huggingface-cli download ahmedbassuni61/DinoDental yolo26m_views/lower/best.pt --local-dir weights/yolo_views/lower
huggingface-cli download ahmedbassuni61/DinoDental yolo26m_views/upper/best.pt --local-dir weights/yolo_views/upper
huggingface-cli download ahmedbassuni61/DinoDental view.pt --local-dir weights/view_classifier
```
