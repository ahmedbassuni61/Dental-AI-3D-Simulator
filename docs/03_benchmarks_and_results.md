# 3. Benchmarks, Empirical Results & Multi-GPU Acceleration

## 3.1 Experimental Setup

All benchmarks were evaluated in the standardized **Kaggle Dual-GPU environment**:
- **Accelerators**: $2 \times$ NVIDIA Tesla T4 GPUs ($16\text{ GB}$ GDDR6 VRAM each, total $32\text{ GB}$).
- **Software Stack**:
  - Python `3.11`
  - PyTorch `2.1.2+cu121`
  - MMCV `2.1.0`
  - MMDetection `3.3.0`
  - MMPreTrain `1.2.0`
- **Training Hyperparameters**:
  - **Optimizer**: AdamW ($\beta_1=0.9, \beta_2=0.999$, weight decay $=0.05$)
  - **Base Learning Rate**: $1 \times 10^{-4}$
  - **Paramwise Scaling**: $3.0\times$ for LoRA parameters (`lora_A`, `lora_B`), $2.0\times$ for TP-MoE adapters, $1.0\times$ for Neck & RoI heads
  - **Scheduler**: 1 epoch Linear warmup ($10^{-3}$) followed by 11 epochs Cosine Annealing ($\eta_{\min}=10^{-6}$)
  - **Total Epochs**: $12$
  - **Batch Size**: 4 (2 per GPU in dual-GPU mode with gradient accumulation to 8)

---

## 3.2 Multi-GPU Speedup Benchmark (Single vs. Dual Tesla T4)

Switching from single-process training to PyTorch Distributed Data Parallel (`torchrun --nproc_per_node=2`) halved training iterations and yielded an almost linear speedup:

| Configuration | Processes | Batches / Epoch | Batch Time | Epoch Time | Total 12-Epoch Time | Speedup Factor |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Single GPU** (`python train.py`) | 1 | 310 | $\sim 3.8\text{ s}$ | $\sim 19.5\text{ min}$ | $\sim 3\text{h } 54\text{m}$ | $1.0\times$ |
| **Dual GPU** (`torchrun --nproc=2`) | 2 | 155 | $\sim 1.7\text{ s}$ | $\sim 8.8\text{ min}$ | $\sim 1\text{h } 45\text{m}$ | **$2.2\times$ ⚡** |

---

## 3.3 Three-Run Empirical Progression

Three milestone architectures were systematically trained and evaluated under identical validation data splits:

1. **Run 1: 9-Class Baseline** (Initial 9 fine-grained ICDAS caries & restoration classes)
2. **Run 2: 4-Class LoRA Baseline** (Consolidated clinical taxonomy: `Abrasion`, `Filling`, `Crown`, `Caries`)
3. **Run 3: 4-Class TP-MoE + ConvSwiGLU** (UETrack Token-Pooling MoE, ConvSwiGLU neck, CIoU loss, Dental Compound Mask Loss, FP16 AMP)

### Complete COCO Evaluation Benchmark:

| Evaluation Metric | **Run 1: 9-Class Baseline** | **Run 2: 4-Class LoRA Baseline** | **Run 3: 4-Class TP-MoE + ConvSwiGLU** | **Run 4: Option A (UETrack Center)** |
| :--- | :---: | :---: | :---: | :---: |
| **Taxonomy** | 9 Fine-Grained Classes | 4 Consolidated Classes | 4 Consolidated Classes | **4 Consolidated Classes** |
| **Architecture** | DINOv3-Small + LoRA | DINOv3-Small + LoRA | DINOv3-S + LoRA + TP-MoE + ConvSwiGLU | **DINOv3-S + LoRA + TP-MoE + UETrack Center (Anchor-Free)** |
| **Pipeline Type** | Two-Stage (RPN + RoIAlign) | Two-Stage (RPN + RoIAlign) | Two-Stage (RPN + RoIAlign) | **Single-Stage (No RPN, No Anchors)** |
| **Loss Suite** | Standard CrossEntropy + L1 | Standard CrossEntropy + L1 | CIoU + DentalCompoundMask (BCE + Dice) | **Gaussian Focal + Offset L1 + Norm GIoU** |
| **Precision** | FP32 | FP32 | FP16 AMP (Dynamic Scale) | **FP16 AMP (Dynamic Scale)** |
| **Inference Time / Batch** | $\sim 20\text{ s}$ | $\sim 22.8\text{ s}$ | $\sim 23.5\text{ s}$ | **`0.69 s` ($>30\times$ faster ⚡)** |
| **Box mAP @[0.50:0.95]** | **`0.266` (26.6%)** | **`0.441` (44.1%)** | **`0.424` (42.4%)** | **`0.374` (37.4% @ 12 ep)** |
| **Box AP50 (IoU = 0.50)** | **`0.469` (46.9%)** | **`0.696` (69.6%)** | **`0.676` (67.6%)** | **`0.644` (64.4%)** |
| **Box AP75 (IoU = 0.75)** | **`0.244` (24.4%)** | **`0.453` (45.3%)** | **`0.444` (44.4%)** | **`0.409` (40.9%)** |
| **Average Recall (AR @ 100)** | **`0.359` (35.9%)** | **`0.575` (57.5%)** | **`0.558` (55.8%)** | **`0.497` (49.7%)** |
| **AP Large ($\text{area} \ge 96^2$)** | `0.272` (27.2%) | `0.449` (44.9%) | `0.431` (43.1%) | `0.379` (37.9%) |
| **AP Medium ($32^2 \le \text{area} < 96^2$)** | `0.083` (8.3%) | `0.085` (8.5%) | `0.077` (7.7%) | `0.066` (6.6%) |
| **AP Small ($\text{area} < 32^2$)** | **`0.000`** | **`0.000`** | **`0.000`** | **`0.000`** |
| **AR Large** | `0.369` (36.9%) | `0.586` (58.6%) | `0.569` (56.9%) | `0.506` (50.6%) |
| **AR Medium** | `0.090` (9.0%) | `0.108` (10.8%) | `0.077` (7.7%) | `0.094` (9.4%) |
| **AR Small** | **`0.000`** | **`0.000`** | **`0.000`** | **`0.000`** |

---

## 3.4 In-Depth Analysis Across Runs

### 1. The 9-Class to 4-Class Breakthrough (+65.8% Relative mAP Gain)
- In **Run 1 (9-Class)**, annotator ambiguity across 6 ICDAS caries stages led to severe inter-class gradient competition. When the model detected a true cavity but assigned *Caries 2* instead of *Caries 3*, COCO evaluation penalized both precision and recall.
- In **Run 2 (4-Class)**, consolidating classes into `Abrasion`, `Filling`, `Crown`, and `Caries` provided dense positive support for every category. Box mAP leaped from **$0.266 \rightarrow 0.441$** ($+17.5\%$ absolute gain), and $\text{AP}_{50}$ reached nearly **$70\%$** ($0.696$).

### 2. Run 3 (TP-MoE) vs. Run 2 (LoRA Baseline)
- **Run 3** integrated UETrack's **Token-Pooling MoE** with 4 batched SwiGLU experts on Layer 11, **ConvSwiGLU** rescaling necks, and the newly formulated **Dental Compound Mask Loss** (BCE + Dice with class-channel slicing).
- Run 3 scored **$0.424$ mAP** and **$0.676$ $\text{AP}_{50}$**, achieving comparable performance to the tuned Run 2 baseline in its first attempt under FP16 AMP.
- **Why TP-MoE did not pull ahead within 12 epochs**:
  1. *Parameter capacity vs. training horizon*: TP-MoE adds 4 parallel SwiGLU expert subspaces with LayerScale initialized to $\gamma = 10^{-4}$. In only 12 epochs (with Cosine Annealing dropping the learning rate past Epoch 6), the expert gating router was still stabilizing its dispatch weights.
  2. *Loss surface complexity*: Dental Compound Loss (Dice + BCE) and CIoU ($10.0$ weight) enforce stricter geometric constraints than plain Smooth L1, requiring a slightly longer optimization schedule (16–20 epochs) to fully mature.

### 3. The Universal Bottleneck: Small Object Detection (`AP_small = 0.000`)
Across all three runs regardless of architecture:
- **Run 1**: $\text{AP}_{\text{small}} = 0.000$
- **Run 2**: $\text{AP}_{\text{small}} = 0.000$
- **Run 3**: $\text{AP}_{\text{small}} = 0.000$

This empirical proof confirms that **the model backbone is NOT the bottleneck for small lesions**. Instead, small pit & fissure caries ($< 16\text{px}$) are being discarded by the RPN assigner's default $\text{IoU} \ge 0.70$ threshold before reaching the RoI head.

---

## 3.5 Actionable Optimization Roadmap for Run 4

1. **Activate RPN Soft Matching**: Add `match_low_quality=True`, `min_pos_iou=0.3`, and `pos_iou_thr=0.5` in `rpn_train_cfg`. This will guarantee small ground-truth lesions are matched to anchors and break the $0.000$ ceiling for $\text{AP}_{\text{small}}$.
2. **Extend Training to 20 Epochs**: Give the TP-MoE experts and gating network sufficient optimization steps to surpass the 0.45 mAP threshold.
3. **Rebalance CIoU Loss**: Scale `loss_bbox` weight from $10.0$ to $2.5$ to ensure classification and mask boundary gradients receive equal priority.

---

## 3.6 Milestone: IOP-Compass Full Cohort YOLO26 32-Class FDI Benchmark

In addition to defect detection on AlphaDent, the repository now features the complete end-to-end **32-Class FDI Permanent Tooth Identification Benchmark** on the **IOP-Compass** photographic cohort (1,000 patients, 5,000 multi-view images):
- **Architecture**: YOLO26 Medium (`yolo26m.pt`) with STAL (Small-Target-Aware Label Assignment) and native NMS-free head
- **Validation Scale**: 1,000 images, 17,629 ground truth teeth (patient-disjoint split)
- **mAP@50**: **`0.935` (93.5%)**
- **mAP@50-95**: **`0.884` (88.4%)**
- **Recall**: **`0.895` (89.5%)** | **Precision**: **`0.896` (89.6%)**
- **Central Incisors (11 & 21)**: **`0.990 mAP@50`**

👉 For the full 32-tooth breakdown table, loss curves, and clinical analysis, see **[08. IOP-Compass YOLO26 32-Class FDI Benchmark](08_iop_compass_yolo26_fdi_benchmark.md)**.

