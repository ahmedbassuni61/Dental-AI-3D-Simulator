# DinoDental Operational & Benchmarking Tools

This directory houses the standalone CLI utilities for dataset preparation, model training, hyperparameter sweeps, and state-of-the-art clinical benchmarks.

## Directory Structure

```text
tools/
├── benchmarks/              # SOTA benchmarks & cross-validation evaluations
│   ├── cross_validate_pipeline.py         # Full 5-fold cross-validation pipeline benchmark
│   ├── compare_bitemark_yoloseg.py        # Head-to-head FDI-24 comparison vs Bitemark YOLO11m-seg
│   ├── evaluate_mobilesam_dsc.py          # YOLO26m + MobileSAM test set Dice score evaluation
│   ├── evaluate_zenodo_caries.py          # DINOv3-Base Caries Faster R-CNN test benchmark & HF sync
│   ├── optimize_bitemark_inference.py     # Parameter sweep on Bitemark baseline inference
│   ├── calculate_binary_caries_accuracy.py# Lesion-level binary COCO accuracy calculator
│   └── generate_final_comparison.py       # Consolidated detection vs segmentation metrics report
├── training/                # Neural network training pipelines
│   └── train_yolo_view.py                 # YOLO26m view model training with Wisdom-Weighted Focal Loss
├── data_prep/               # Dataset conversion, split generation, and sanitation
│   ├── generate_kfold_splits.py           # Canonical 1,000-patient disjoint 5-fold split generator
│   ├── reconstruct_splits.py              # Deterministic split reconstructor from manifest
│   ├── convert_alphadent.py               # AlphaDent YOLO to COCO/MMDetection format converter
│   ├── convert_alphadent_yolo.py          # AlphaDent 9-class to consolidated 4-class YOLO converter
│   └── sanitize_zenodo_annotations.py     # Zenodo caries COCO annotation sanitizer & merger
├── sweeps/                  # Hyperparameter & post-processing threshold sweeps
│   └── sweep_postproc_thresholds.py       # Single-pass GPU + multi-config CPU post-processing threshold sweep
└── hub/                     # Remote repository & weights management
    └── upload_to_hf.py                    # Hugging Face Hub release uploader
```

## Quickstart Examples

### 1. Run 5-Fold Cross-Validation Pipeline
```bash
python tools/benchmarks/cross_validate_pipeline.py \
    --weights-dir weights/yolo_views \
    --sam-weights weights/sam/mobile_sam.pt \
    --conf 0.15 \
    --imgsz 1024
```

### 2. Train a YOLO26m View Model
```bash
python tools/training/train_yolo_view.py \
    --view front \
    --epochs 100 \
    --batch 16 \
    --imgsz 1024 \
    --wisdom-weight 2.0
```

### 3. Generate Patient-Disjoint 5-Fold Splits
```bash
python tools/data_prep/generate_kfold_splits.py \
    --data-dir data/IOP-Compass \
    --output-dir data/yolo_views/kfold \
    --test-patients 100 \
    --k-folds 5
```

### 4. Post-Processing Threshold Sweep
```bash
python tools/sweeps/sweep_postproc_thresholds.py \
    --weights-dir weights/yolo_views \
    --imgsz 1024
```
