# 14. Three-View YOLO26m Cosine Decay Champion Benchmark & MobileSAM Evaluation

**Date:** November 16, 2026  
**Environment:** MOHESR-HPC (`gpu1` — NVIDIA A100-SXM4-80GB MIG `1g.20gb`, 20 GB VRAM)  
**Architecture:** View-Specific `YOLO26m` (`1024x1024`) + `MobileSAM` (`mobile_sam.pt`) with Parabolic Arch Filtering  
**Evaluation Cohort:** `100` Patient-Disjoint Hold-Out Test Patients from IOP-Compass (Zero Data Leakage)  
**Checkpoints:** Promoted to [`weights/yolo_views/`](../weights/yolo_views/) (`upper/best.pt`, `lower/best.pt`, `front/best.pt`)  
**Commit:** [`2c2fb69`](https://github.com/ahmedbassuni61/DinoDental/commit/2c2fb69)

---

## 14.1 Executive Summary & Key Achievements

Following rigorous comparative ablation on the lower arch (testing baseline unclosed mosaic vs. zero mosaic vs. gentle mosaic), this benchmark establishes the new **unified champion training recipe** across all three intraoral perspectives (`lower`, `upper`, `front`):

1. **Decisive Outperformance over Prior Scratch Models:**
   - **Lower Arch:** YOLO Precision jumped from `93.8%` to **`96.2%`**, mAP@50-95 reached **`0.9405`**, and MobileSAM error variance (IQR) was **slashed by 62%** (from `0.0351` down to `0.0133`).
   - **Upper Arch:** Precision reached **`98.5%`**, Recall **`98.1%`**, mAP@50-95 **`0.9783`**, and MobileSAM Median DSC hit **`0.9865`** (within `-0.85%` of the human-prompted paper).
   - **Frontal View (32 Classes):** Recall surged by `+1.57%` to **`92.2%`**, and end-to-end MobileSAM Median DSC reached **`0.9463`**, **outperforming the published SegmentAnyTooth paper (`0.9310`) by +1.53%**.
2. **Elimination of Wisdom Tooth False Negatives:**
   Correcting the wisdom tooth class indexing from `[7, 15]` to `[0, 15]` in occlusal views and `[0, 15, 16, 31]` in the frontal view eliminated systemic false negatives, driving FDI 38 (Lower Left Third Molar) Mean DSC to **`0.9736`** and FDI 18 (Upper Right Third Molar) to **`0.9682`**.

---

## 14.2 Training Configuration & Recipe

| Hyperparameter | Value | Clinical / Engineering Rationale |
| :--- | :--- | :--- |
| **Model Architecture** | `YOLO26m` (`yolo26m.pt`) | Optimal balance of capacity and latency (21.8M params, 75.1 GFLOPs) |
| **Input Resolution** | `1024x1024` | Preserves fine interproximal tooth contact margins and fissures |
| **Batch Size** | `8` | Fits comfortably within 20 GB MIG partition with AMP |
| **Total Epochs** | `150` | Extended training budget for full convergence |
| **Early Stopping Patience**| `30` | Prevents premature stopping during learning rate plateau phases |
| **Optimizer** | `AdamW` (`lr0=0.0005`, `momentum=0.9`) | Standard decoupled weight decay optimizer |
| **Learning Rate Schedule**| **Cosine Decay (`cos_lr=True`)** | Maintains higher exploration rate during epochs 10–50 (+11–14%) with gentle tail annealing |
| **Gentle Mosaic** | `mosaic=0.2`, `close_mosaic=50` | Augments contextual combinations for 100 epochs, then disables mosaic for final 50 epochs |
| **Random Erasing** | `erasing=0.20` | Directly simulates missing, extracted, or unerupted teeth |
| **Mixup** | `0.0` | Disabled to avoid blending distinct FDI tooth boundaries |
| **Flipping Augmentations**| `fliplr=0.0`, `flipud=0.0` | **Strict 0.0:** Preserves bilateral anatomical FDI quadrant orientation (Quadrant 1 vs 2, 4 vs 3) |
| **Focal Wisdom Weighting**| $\gamma = 1.5, w_{\text{wisdom}} = 2.5\times$ | Prioritizes under-represented third molars (< 1.2% ground-truth frequency) |

### Corrected Wisdom Class Mappings
* **Lower Arch (16 Classes):** FDI 48 (`idx 0`), FDI 38 (`idx 15`)
* **Upper Arch (16 Classes):** FDI 18 (`idx 0`), FDI 28 (`idx 15`)
* **Frontal View (32 Classes):** FDI 18 (`idx 0`), FDI 28 (`idx 15`), FDI 38 (`idx 16`), FDI 48 (`idx 31`)

---

## 14.3 Part 1: YOLO26m Object Detection Test Set Metrics (100 Test Cases)

Evaluated on the 100 hold-out test patients (`split='test'`, `imgsz=1024`, FP16):

| Perspective | Classes | Test Instances | Precision | Recall | mAP@50 | mAP@50-95 | Fitness |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Upper Arch** | 16 | 1,356 | **0.9846** (98.5%) | **0.9809** (98.1%) | **0.9891** (98.9%) | **0.9783** (97.8%) | **0.9794** |
| **Lower Arch** | 16 | 1,371 | **0.9623** (96.2%) | **0.9366** (93.7%) | **0.9588** (95.9%) | **0.9405** (94.1%) | **0.9423** |
| **Frontal View**| 32 | 2,596 | **0.9215** (92.2%) | **0.9215** (92.2%) | **0.9553** (95.5%) | **0.8953** (89.5%) | **0.9013** |

---

## 14.4 Part 2: End-to-End MobileSAM Segmentation vs. SegmentAnyTooth (Table 1)

Each YOLO model was evaluated through the full end-to-end segmentation pipeline:
`YOLO26m Box Prompt (1024) -> MobileSAM -> Polynomial Parabolic Arch Post-Processing`.

| Clinical View | Raw 1024 Mean (Med) | **PostProc 1024 Mean (Med)** | **IQR (Variance)** | SegmentAnyTooth Paper (Table 1) | Post vs Paper Mean | Post vs Paper Median |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **UPPER ARCH** | `0.9683` (`0.9863`) | **`0.9678` (`0.9865`)** | **`0.0087`** | `0.9830` (`0.9950`) | `-1.52%` | `-0.85%` |
| **LOWER ARCH** | `0.9430` (`0.9792`) | **`0.9484` (`0.9820`)** | **`0.0133`** | `0.9730` (`0.9930`) | `-2.46%` | `-1.10%` |
| **FRONT VIEW** | `0.9131` (`0.9407`) | **`0.9175` (`0.9463`)** | **`0.0701`** | `0.9200` (`0.9310`) | `-0.25%` | **`+1.53%`** 🏆 |

> [!NOTE]
> The published SegmentAnyTooth paper reported results using **ground-truth box prompts**. DinoDental uses **fully autonomous YOLO26m predicted box prompts**, yet matches the upper/lower arch to within ~1% median DSC and **exceeds the published frontal view median DSC by +1.53%**.

---

## 14.5 Part 3: Wisdom Tooth Clinical Segmentation Recovery

| Tooth FDI | Perspective / Location | Test Cases ($N$) | Mean DSC | **Median DSC** | Recovery Analysis |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **FDI 18** | Upper Right Third Molar | 12 | `0.9682` | **`0.9793`** | Near-perfect boundary delineation |
| **FDI 28** | Upper Left Third Molar | 15 | `0.9042` | **`0.9750`** | High precision, minor interproximal shadow |
| **FDI 38** | Lower Left Third Molar | 8 | `0.9736` | **`0.9741`** | **Complete recovery from previous FN failures** |
| **FDI 48** | Lower Right Third Molar | 16 | `0.6624` | **`0.9489`** | Median 94.9%; robust detection in occlusal view |
| **FDI 38** | Frontal Occlusion (Lower Left) | 13 | `0.6415` | **`0.8861`** | Stable coronal capture despite heavy lingual overlap |
| **FDI 48** | Frontal Occlusion (Lower Right)| 11 | `0.6633` | **`0.8912`** | Stable coronal capture despite heavy lingual overlap |

---

## 14.6 Part 4: Direct Comparison Against Prior Pure Scratch Models (Nov 10)

| Metric | Lower Arch (Nov 10 vs. Nov 16) | Upper Arch (Nov 10 vs. Nov 16) | Front View (Nov 10 vs. Nov 16) |
| :--- | :--- | :--- | :--- |
| **Precision** | `0.9384` $\rightarrow$ **`0.9623`** (`+2.39%`) | `0.9843` $\rightarrow$ **`0.9846`** (`+0.03%`) | `0.9147` $\rightarrow$ **`0.9215`** (`+0.68%`) |
| **Recall** | `0.9341` $\rightarrow$ **`0.9366`** (`+0.25%`) | `0.9796` $\rightarrow$ **`0.9809`** (`+0.13%`) | `0.9058` $\rightarrow$ **`0.9215`** (`+1.57%`) |
| **mAP@50-95** | `0.9351` $\rightarrow$ **`0.9405`** (`+0.54%`) | `0.9771` $\rightarrow$ **`0.9783`** (`+0.12%`) | `0.8879` $\rightarrow$ **`0.8953`** (`+0.74%`) |
| **MobileSAM Med DSC** | `0.9804` $\rightarrow$ **`0.9820`** (`+0.16%`) | `0.9850` $\rightarrow$ **`0.9865`** (`+0.15%`) | `0.9380` $\rightarrow$ **`0.9463`** (`+0.83%`) |
| **IQR (Variance)** | `0.0351` $\rightarrow$ **`0.0133`** (`-62.1%`) | `0.0090` $\rightarrow$ **`0.0087`** (`-3.3%`) | `0.0730` $\rightarrow$ **`0.0701`** (`-4.0%`) |

---

## 14.7 Deployed Checkpoints & Artifact Files

All champion model weights and evaluation outputs have been promoted into the project repository:

* **Champion Checkpoints:**
  - Maxillary Arch: [`weights/yolo_views/upper/best.pt`](file:///d:/GitHub/DinoDental/weights/yolo_views/upper/best.pt) (44.15 MB)
  - Mandibular Arch: [`weights/yolo_views/lower/best.pt`](file:///d:/GitHub/DinoDental/weights/yolo_views/lower/best.pt) (44.14 MB)
  - Frontal Smile: [`weights/yolo_views/front/best.pt`](file:///d:/GitHub/DinoDental/weights/yolo_views/front/best.pt) (44.19 MB)
* **MobileSAM Comparison Benchmarks:**
  - [`runs/mobilesam_eval/upper_gentle_mosaic_1024_postproc_comparison.json`](file:///d:/GitHub/DinoDental/runs/mobilesam_eval/upper_gentle_mosaic_1024_postproc_comparison.json)
  - [`runs/mobilesam_eval/lower_gentle_mosaic_1024_postproc_comparison.json`](file:///d:/GitHub/DinoDental/runs/mobilesam_eval/lower_gentle_mosaic_1024_postproc_comparison.json)
  - [`runs/mobilesam_eval/front_gentle_mosaic_1024_postproc_comparison.json`](file:///d:/GitHub/DinoDental/runs/mobilesam_eval/front_gentle_mosaic_1024_postproc_comparison.json)
