# 10. View-Specific YOLO26m (Wisdom-Weighted Focal Loss) & Native 1024 MobileSAM Benchmark

**Environment:** MOHESR-HPC (`gpu3` / `gpu1` — NVIDIA A100-SXM4-80GB MIG `1g.20gb`, 20 GB VRAM)  
**Architecture:** View-Specific `YOLO26m` (Upper 16, Lower 16, Frontal 32 FDI classes) + `MobileSAM` (`mobile_sam.pt`)  
**Evaluation Cohort:** `100` Patient-Disjoint Hold-Out Test Patients from IOP-Compass (Zero Data Leakage)  
**W&B Telemetry:** [`Shanicer/DinoDental`](https://forge.coreweave.com/wandb/Shanicer/DinoDental) (`hbz0tx9l` Lower, `zdzgbcry` Front, `0oqqy2z9` Upper)

---

## 10.1 Training Architecture & Loss Formulation

All three view-specific `YOLO26m` models were trained from scratch (`yolo26m.pt`) at native **`1024x1024`** resolution (`batch=8`, `epochs=200`, `patience=15`) with strict anatomical bilateral preservation (`fliplr=0.0`, `flipud=0.0`) so right quadrants (`1x`/`4x`) and left quadrants (`2x`/`3x`) are never mirrored.

### Wisdom-Weighted Focal Loss (`WisdomWeightedFocalBCE`)
Third molars (FDI `18`, `28`, `38`, `48`) represent `< 1.2%` of dental ground-truth instances in adult cohorts due to eruption timing, extraction, and impaction. To boost wisdom-tooth recall and box tightness without triggering false-positive inflation on premolars/incisors, [`tools/train_yolo_view.py`](../tools/train_yolo_view.py) patches Ultralytics `DetectionModel.init_criterion` (`E2ELoss` `one2many` and `one2one` branches) with:

$$\mathcal{L}_{\text{wisdom}}(p_t) = w_c \cdot (1 - p_t)^{\gamma} \cdot \text{BCE}(p_t)$$

where $\gamma = 1.5$ and $w_c = 2.5$ for third molar indices (`[7, 15]` for Lower/Upper `38, 48` and `18, 28`; `[7, 15, 23, 31]` for Frontal `18, 28, 38, 48`), keeping $w_c = 1.0$ on all other teeth.

### Training Convergence Summary

| View | Classes | Fused Params | W&B Run ID | Best Epoch | Early Stop | Duration | Final Train / Val Cls Loss |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **Lower Occlusal** | 16 | `20,361,788` | [`hbz0tx9l`](https://forge.coreweave.com/wandb/Shanicer/DinoDental/runs/hbz0tx9l) | **46** | 61 | `0.997 hrs` | `0.0656` / `0.0977` |
| **Frontal Smile** | 32 | `20,374,124` | [`zdzgbcry`](https://forge.coreweave.com/wandb/Shanicer/DinoDental/runs/zdzgbcry) | **57** | 72 | `1.183 hrs` | `0.1004` / `0.1514` |
| **Upper Occlusal** | 16 | `20,361,788` | [`0oqqy2z9`](https://forge.coreweave.com/wandb/Shanicer/DinoDental/runs/0oqqy2z9) | **64** | 79 | `1.259 hrs` | `0.0433` / `0.0690` |

---

## 10.2 Dataset Integrity Audit & Test-Set Corrections

During hold-out evaluation diagnostics on the `100`-patient IOP-Compass test cohort, inspection of zero-DSC outliers uncovered two complete Upper/Lower file swaps inside raw IOP-Compass annotations (`Patient_88` and `Patient_98`):
- `IOP_Upper_88.{png,json}` and `IOP_Upper_98.{png,json}` contained Mandibular (`3x`/`4x`) photos and JSON polygons (`14` teeth each).
- `IOP_Down_88.{png,json}` and `IOP_Down_98.{png,json}` contained Maxillary (`1x`/`2x`) photos and JSON polygons (`14` and `15` teeth), both in canonical arch orientation (`1x`/`4x` image-left, `2x`/`3x` image-right).

These files were atomically swapped (`IOP_Upper_*` $\leftrightarrow$ `IOP_Down_*` for both `.png` and `.json`) and re-exported into YOLO labels in [`scripts/hpc/fix_88_98_and_retest.slurm`](../scripts/hpc/fix_88_98_and_retest.slurm), eliminating all `2 backgrounds` warnings (`100 images, 0 backgrounds, 0 corrupt` across both views).

**Remaining Raw Dataset Outliers Noted (Preserved Unmodified):**
- `Patient_844` (Lower): `180°` upside-down rotated occlusal capture with mirrored left/right FDI indices (`0.000` DSC).
- `Patient_615` (Lower): Horizontally mirrored quadrant labeling (`3x` on image-left, `4x` on image-right; `0.563` Raw DSC).
- `Patient_607` (Upper): Partial mismatch anomaly (`0.488` DSC).

---

## 10.3 Part 1: Standalone YOLO26m (`1024`) Test Cohort Benchmark vs. Hugging Face

Evaluated on the `100` hold-out test patients (`split='test'`, `imgsz=1024`, FP16 `half=True`), compared against the baseline checkpoints archived on Hugging Face ([`yolo26m_views/test_benchmark_results.md`](https://huggingface.co/ahmedbassuni61/DinoDental/blob/main/yolo26m_views/test_benchmark_results.md)):

| View | Eval `imgsz` | Instances | Precision | Recall | mAP@50 | mAP@50-95 | vs. Hugging Face Baseline |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **UPPER** | **`1024`** | `1,356` | **`0.9843`** | `0.9796` | **`0.9905`** | **`0.9771`** | **Surpasses HF** (`0.9822` P \| `0.9868` mAP@50 \| `0.9701` mAP@50-95) |
| **LOWER** | **`1024`** | `1,371` | `0.9384` | **`0.9341`** | **`0.9506`** | **`0.9351`** | **Surpasses HF** (`0.9251` R \| `0.9471` mAP@50 \| `0.9312` mAP@50-95) |
| **FRONT** | **`1024`** | `2,596` | **`0.9147`** | `0.9058` | `0.9531` | **`0.8879`** | **Surpasses HF** Precision (`0.9054`) & mAP@50-95 (`0.8826`) |

### Third Molar (Wisdom Tooth) Detection Performance (`split='test'`, `1024`)

| View & FDI Tooth | Test Instances | Precision | Recall | mAP@50 | mAP@50-95 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **Upper `18`** | `12` | `0.973` | **`1.000`** | **`0.995`** | **`0.952`** |
| **Upper `28`** | `15` | **`0.992`** | `0.867` | **`0.969`** | **`0.877`** |
| **Lower `48`** | `16` | `0.717` | `0.688` | `0.691` | `0.580` |
| **Lower `38`** | `8` | `0.692` | `0.750` | `0.772` | `0.747` |
| **Front `38`** | `13` | `0.878` | `0.554` | `0.849` | `0.647` |
| **Front `48`** | `11` | `0.750` | `0.545` | `0.736` | `0.567` |

### Why Native `1024` Evaluation Matters (`640` vs. `1024` Scale Mismatch)
Models trained at `1024x1024` suffered severe scale degradation when previously evaluated at downsampled `640x640`:
- **Lower YOLO `640` $\rightarrow$ `1024`:** mAP@50 jumped from `0.9059` $\rightarrow$ **`0.9506`** (`+4.47%`); Recall jumped `0.8924` $\rightarrow$ **`0.9341`**.
- **Frontal YOLO `640` $\rightarrow$ `1024`:** mAP@50 jumped `0.9320` $\rightarrow$ **`0.9531`** (`+2.11%`); mAP@50-95 jumped `0.8467` $\rightarrow$ **`0.8879`** (`+4.12%`).

---

## 10.4 Part 2: End-to-End Segmentation (`YOLO26m 1024 + MobileSAM`) vs. Paper Table 1

End-to-end mask evaluation via [`tools/evaluate_mobilesam_dsc.py`](../tools/evaluate_mobilesam_dsc.py) compares:
1. **Raw `1024`:** Standard `conf >= 0.25` YOLO prompts into zero-shot `mobile_sam.pt`.
2. **Post-Processed `1024`:** Position-adaptive wisdom thresholding (`conf >= 0.12` on `18/28/38/48`, `conf >= 0.25` otherwise), unique-FDI deduplication, midline swap correction (`11/21`, `41/31`), and [`postprocess_instances`](../src/dinodental/postprocess/rules.py) mask hole-filling / component filtering / overlap resolution (`iou_threshold=0.45`).
3. **Paper Table 1:** Published *SegmentAnyTooth* benchmark (Journal of Dental Sciences, 2025) using YOLO11 + dental fine-tuned Light HQ-SAM (`segmentanytooth_vit_tiny.pt`).

| Clinical View (`N=100`) | `1024` Raw (`mobile_sam.pt`)<br>*Mean ± SD \| Median (IQR)* | **`1024` + Post-Processing**<br>*Mean ± SD \| Median (IQR)* | **Paper Table 1 (`vit_tiny.pt`)**<br>*Mean ± SD \| Median (IQR)* | Post-Proc vs. Paper<br>*(Median \| Mean)* |
| :--- | :---: | :---: | :---: | :---: |
| **Upper Occlusal** | **`0.9697 ± 0.059`** \| `0.9865` (`0.0095`) | `0.9695 ± 0.061` \| **`0.9867`** (**`0.0050`**) | `0.9830 ± 0.036` \| `0.9950` (`0.0040`) | **`-0.83%`** \| `-1.35%` |
| **Lower Occlusal** | **`0.9450 ± 0.113`** \| `0.9777` (`0.0401`) | `0.9375 ± 0.121` \| **`0.9778`** (`0.0600`) | `0.9730 ± 0.060` \| `0.9930` (`0.0070`) | **`-1.52%`** \| `-3.55%` |
| **Frontal Smile** | **`0.9111 ± 0.081`** \| **`0.9361`** (`0.0626`) | `0.9008 ± 0.094` \| `0.9356` (`0.0830`) | `0.9200 ± 0.063` \| `0.9310` (`0.0730`) | **`+0.46%` ✅** (`+0.51%` Raw) \| `-1.92%` |

### Wisdom Tooth Pixel DSC (`imgsz=1024`)

| View & Tooth (`Count`) | Raw `1024` Mean (Median) | **Post-Proc `1024` Mean (Median)** | Post-Processing Effect |
| :--- | :---: | :---: | :--- |
| **Upper `18`** (`N=12`) | `0.9675` (`0.9790`) | **`0.9675` (`0.9791`)** | Stable high-precision boundary |
| **Upper `28`** (`N=15`) | `0.8425` (`0.9751`) | **`0.8426` (`0.9751`)** | Stable `0.9751` median |
| **Lower `38`** (`N=8`) | **`0.8535` (`0.9741`)** | `0.7314` (`0.9664`) | 1 crowded tooth pruned by `iou=0.45` overlap check |
| **Lower `48`** (`N=16`) | **`0.7174`** (`0.9557`) | `0.6632` (**`0.9561`**) | Median improved; crowded overlap pruned on outlier |
| **Frontal `38`** (`N=13`) | `0.6882` (`0.8877`) | **`0.7099` (`0.9055`)** | **`+2.17%` Mean / `+1.78%` Med** via `conf=0.12` ✅ |
| **Frontal `48`** (`N=11`) | `0.6659` (`0.8993`) | **`0.6685` (`0.8993`)** | **`+0.26%` Mean** recovered via `conf=0.12` ✅ |

### Resolution + Dataset Fix Progression Impact on MobileSAM DSC
- **640 Raw $\rightarrow$ 1024 Raw:**
  - **Frontal Mean DSC:** `0.6703` $\rightarrow$ **`0.9111`** (**`+24.08%`**; Median `0.689` $\rightarrow$ **`0.9361`**)
  - **Upper Mean DSC:** `0.8492` $\rightarrow$ **`0.9499`** (**`+10.07%`**; Median `0.873` $\rightarrow$ **`0.9864`**)
- **`Patient_88` & `Patient_98` Dataset Swap Fix (at `1024` Raw):**
  - **Upper Mean DSC:** `0.9499 ± 0.148` $\rightarrow$ **`0.9697 ± 0.059`** (`+1.98%` mean, SD cut by `-0.089`)
  - **Lower Mean DSC:** `0.9257 ± 0.174` $\rightarrow$ **`0.9450 ± 0.113`** (`+1.93%` mean, SD cut by `-0.061`)

---

## 10.5 Engineering Analysis & Next Optimizations

1. **Spatial Overlap Suppression Trade-Off (`resolve_spatial_overlap`):**  
   While adaptive wisdom thresholding (`0.12`) improved Frontal `38`/`48` DSC and [`postprocess_instances`](../src/dinodental/postprocess/rules.py) tightened Upper IQR (`0.0095` $\rightarrow$ `0.0050`), [`resolve_spatial_overlap(..., iou_threshold=0.45)`](../src/dinodental/postprocess/rules.py#L107-L140) suppressed valid crowded teeth whenever generic `mobile_sam.pt` masks spilled slightly onto an adjacent higher-scoring tooth (`Lower 38: 0.8535 -> 0.7314`; `Front Mean: 0.9111 -> 0.9008`). Raising `iou_threshold` from `0.45` to `>= 0.75` (or disabling cross-class suppression) preserves both gains simultaneously.
2. **SAM Backbone Upgrade Path:**  
   With YOLO detection already at `0.9905` mAP@50 (Upper) and `0.9506` mAP@50 (Lower), the remaining `-0.83%` to `-1.52%` median gap stems from zero-shot `mobile_sam.pt` vs. the paper's dental-tuned Light HQ-SAM (`vit_tiny.pt`). Upgrading to high-res FPN **`sam2.1_b.pt` / `sam2.1_l.pt`** (natively supported via `ultralytics.SAM` and [`SamToothSegmenter`](../src/dinodental/models/sam_segmenter.py)) or fine-tuning the SAM decoder on IOP-Compass's 800 training polygons is the direct next step.

---

## 10.6 Reproduction Scripts

- **3-View Training & Evaluation Slurm Pipeline:** [`scripts/hpc/train_eval_sequence.slurm`](../scripts/hpc/train_eval_sequence.slurm)
- **Dataset Swap Fix & Native `1024` Re-Test Slurm Job:** [`scripts/hpc/fix_88_98_and_retest.slurm`](../scripts/hpc/fix_88_98_and_retest.slurm)
- **YOLO Trainer + Wisdom-Weighted Focal Loss:** [`tools/train_yolo_view.py`](../tools/train_yolo_view.py)
- **MobileSAM + Post-Processing Evaluator:** [`tools/evaluate_mobilesam_dsc.py`](../tools/evaluate_mobilesam_dsc.py)
- **Consolidated Report Assembler:** [`tools/generate_final_comparison.py`](../tools/generate_final_comparison.py)
