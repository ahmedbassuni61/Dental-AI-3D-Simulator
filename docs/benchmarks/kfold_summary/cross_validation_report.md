# DinoDental 5-Fold Cross-Validation Benchmark Report

## 1. Executive Summary

This report documents the rigorous **5-Fold Cross-Validation** of the **DinoDental YOLO26m** tooth localization and anatomical FDI identification models paired with the **frozen MobileSAM (`mobile_sam.pt`)** instance segmentation pipeline.

- **Dataset**: IOP-Compass (1,000 patients total).
- **Holdout Test Cohort**: Exactly 100 patients held out strictly as an unseen blind test set across all folds.
- **Train/Val Cohort**: Remaining 900 patients partitioned into 5 patient-disjoint folds (720 train / 180 val per fold).
- **Zero SAM Training**: MobileSAM evaluated in zero-shot frozen mode using YOLO predicted bounding boxes with clinical post-processing (conf >= 0.20, FDI deduplication, midline mirror swap).

## 2. Global View Benchmark vs. SegmentAnyTooth Paper

| Intraoral View | Paper Mean DSC | Paper Median (IQR) | DinoDental Val Mean DSC (5-Fold $\mu \pm \sigma$) | DinoDental Val Median (IQR) | DinoDental Test Mean DSC (Holdout 100) | Test Median (IQR) | Detection mAP50 | Detection mAP50-95 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Upper** | 0.983 ± 0.036 | 0.995 (0.004) | **0.9631 ± 0.0067** | 0.9863 (0.0072) | **0.9715 ± 0.0013** | 0.9864 (0.0064) | 0.9862 ± 0.0042 | 0.9737 ± 0.0051 |
| **Lower** | 0.973 ± 0.060 | 0.993 (0.007) | **0.9483 ± 0.0073** | 0.9808 (0.0245) | **0.9486 ± 0.0014** | 0.9808 (0.0194) | 0.9619 ± 0.0017 | 0.9437 ± 0.0037 |
| **Front** | 0.920 ± 0.063 | 0.931 (0.073) | **0.9137 ± 0.0032** | 0.9428 (0.0813) | **0.9158 ± 0.0027** | 0.9457 (0.0769) | 0.9061 ± 0.0196 | 0.8404 ± 0.0133 |

## 3. Detailed Per-Fold Breakdown

### View: Upper

| Fold | Epochs | YOLO Precision | YOLO Recall | YOLO mAP50 | YOLO mAP50-95 | SAM Val Mean DSC | SAM Val Median DSC | SAM Test Mean DSC | SAM Test Median DSC |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Fold 0 | 83 | 0.9810 | 0.9779 | 0.9898 | 0.9701 | 0.9703 | 0.9858 | 0.9710 | 0.9865 |
| Fold 1 | 71 | 0.9814 | 0.9801 | 0.9926 | 0.9830 | 0.9713 | 0.9863 | 0.9738 | 0.9866 |
| Fold 2 | 65 | 0.9610 | 0.9624 | 0.9816 | 0.9703 | 0.9550 | 0.9862 | 0.9709 | 0.9865 |
| Fold 3 | 76 | 0.9698 | 0.9684 | 0.9835 | 0.9695 | 0.9568 | 0.9866 | 0.9719 | 0.9865 |
| Fold 4 | 53 | 0.9665 | 0.9707 | 0.9836 | 0.9758 | 0.9622 | 0.9864 | 0.9698 | 0.9862 |

### View: Lower

| Fold | Epochs | YOLO Precision | YOLO Recall | YOLO mAP50 | YOLO mAP50-95 | SAM Val Mean DSC | SAM Val Median DSC | SAM Test Mean DSC | SAM Test Median DSC |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Fold 0 | 63 | 0.9366 | 0.9482 | 0.9616 | 0.9421 | 0.9446 | 0.9815 | 0.9471 | 0.9803 |
| Fold 1 | 60 | 0.9721 | 0.9198 | 0.9611 | 0.9468 | 0.9511 | 0.9823 | 0.9503 | 0.9808 |
| Fold 2 | 28 | 0.9382 | 0.9481 | 0.9644 | 0.9419 | 0.9598 | 0.9804 | 0.9471 | 0.9807 |
| Fold 3 | 63 | 0.9451 | 0.9102 | 0.9593 | 0.9386 | 0.9376 | 0.9805 | 0.9482 | 0.9811 |
| Fold 4 | 73 | 0.9431 | 0.9412 | 0.9629 | 0.9489 | 0.9482 | 0.9791 | 0.9502 | 0.9809 |

### View: Front

| Fold | Epochs | YOLO Precision | YOLO Recall | YOLO mAP50 | YOLO mAP50-95 | SAM Val Mean DSC | SAM Val Median DSC | SAM Test Mean DSC | SAM Test Median DSC |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Fold 0 | 85 | 0.9263 | 0.8529 | 0.8864 | 0.8237 | 0.9125 | 0.9432 | 0.9132 | 0.9532 |
| Fold 1 | 35 | 0.8711 | 0.8949 | 0.9223 | 0.8558 | 0.9195 | 0.9498 | 0.9196 | 0.9437 |
| Fold 2 | 59 | 0.8632 | 0.8668 | 0.8911 | 0.8313 | 0.9111 | 0.9376 | 0.9125 | 0.9407 |
| Fold 3 | 66 | 0.8963 | 0.8509 | 0.8944 | 0.8350 | 0.9109 | 0.9423 | 0.9179 | 0.9526 |
| Fold 4 | 65 | 0.8961 | 0.8929 | 0.9361 | 0.8564 | 0.9145 | 0.9412 | 0.9159 | 0.9382 |

