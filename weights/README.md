# DinoDental Model Checkpoints & Weights Directory

This directory is the canonical local storage location for all trained neural network checkpoints across the DinoDental multi-model diagnostic pipeline.

## Directory Structure

```text
weights/
├── molora/
│   └── best.pt               # Champion Unified 32-Class YOLO26m MoLoRA detector (94.62% DSC)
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
  👉 **Hugging Face Hub:** [`ahmedbassuni61/Dental-AI-3D-Simulator`](https://huggingface.co/ahmedbassuni61/Dental-AI-3D-Simulator)

## Manual Download (HPC or Offline Environments)

If working in an offline environment (such as an air-gapped compute node):
```bash
# Download all 2D + 3D weights into weights/
huggingface-cli download ahmedbassuni61/Dental-AI-3D-Simulator \
  molora/best.pt sam/mobile_sam.pt sam/sam2.1_hiera_large.pt \
  dinov3b_caries/best.pt teethsam_3d/best.pth teethland/landmarks.ckpt \
  --local-dir weights

# Download 3-layer ToothFairy3 templates (96 STLs + metadata)
huggingface-cli download ahmedbassuni61/Dental-AI-3D-Simulator \
  --include "toothfairy3_templates/*" --local-dir .
```
