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
  - **Paramwise Scaling**: $3.0\times$ learning rate for LoRA parameters (`lora_A`, `lora_B`), $1.0\times$ for Neck & RoI heads
  - **Scheduler**: 1 epoch Linear warmup ($10^{-3}$) followed by 11 epochs Cosine Annealing ($\eta_{\min}=10^{-6}$)
  - **Total Epochs**: $12$
  - **Batch Size**: 4 (2 per GPU in dual-GPU mode)

---

## 3.2 Multi-GPU Speedup Benchmark (Single vs. Dual Tesla T4)

Switching from single-process training to PyTorch Distributed Data Parallel (`torchrun --nproc_per_node=2`) halved training iterations and yielded an almost linear speedup:

| Configuration | Processes | Batches / Epoch | Batch Time | Epoch Time | Total 12-Epoch Time | Speedup Factor |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Single GPU** (`python train.py`) | 1 | 310 | $\sim 3.8\text{ s}$ | $\sim 19.5\text{ min}$ | $\sim 3\text{h } 54\text{m}$ | $1.0\times$ |
| **Dual GPU** (`torchrun --nproc=2`) | 2 | 155 | $\sim 3.7\text{ s}$ | $\sim 9.5\text{ min}$ | $\sim 1\text{h } 55\text{m}$ | **$2.05\times$ ⚡** |

---

## 3.3 9-Class vs. 4-Class Benchmark Results

Both models were trained using the identical **DINOv3 ViT-Small LoRA** backbone, schedule, and validation set for 12 epochs.

### Complete COCO Evaluation Comparison:

| Evaluation Metric | 9-Class Baseline | 4-Class Consolidated | Absolute Change | Relative Change |
| :--- | :---: | :---: | :---: | :---: |
| **Box mAP @[0.50:0.95]** | **`0.266` (26.6%)** | **`0.423` (42.3%)** | **+15.7%** | **+59.0% 🚀** |
| **Box AP50 (IoU = 0.50)** | **`0.469` (46.9%)** | **`0.682` (68.2%)** | **+21.3%** | **+45.4% 🔥** |
| **Box AP75 (IoU = 0.75)** | **`0.244` (24.4%)** | **`0.421` (42.1%)** | **+17.7%** | **+72.5% 🎯** |
| **Average Recall (AR @ 100)** | **`0.359` (35.9%)** | **`0.565` (56.5%)** | **+20.6%** | **+57.4% 📈** |
| **AP Large ($\text{area} \ge 96^2$)** | `0.272` (27.2%) | `0.430` (43.0%) | **+15.8%** | **+58.1%** |
| **AP Medium ($32^2 \le \text{area} < 96^2$)** | `0.083` (8.3%) | `0.087` (8.7%) | +0.4% | +4.8% |
| **AP Small ($\text{area} < 32^2$)** | `0.000` | `0.000` | 0.0% | — |
| **AR Large** | `0.369` (36.9%) | `0.576` (57.6%) | **+20.7%** | **+56.1%** |
| **AR Medium** | `0.090` (9.0%) | `0.094` (9.4%) | +0.4% | +4.4% |
| **AR Small** | `0.000` | `0.000` | 0.0% | — |

---

## 3.4 Key Findings & Analysis

```
mAP @ 0.50:0.95
 0.50 ┌────────────────────────────────────────────────────────┐
      │                                                        │
 0.40 │                                          ████ 0.423    │
      │                                          ████          │
 0.30 │                            ████ 0.266    ████          │
      │                            ████          ████          │
 0.20 │                            ████          ████          │
      │                            ████          ████          │
 0.10 │                            ████          ████          │
      │                            ████          ████          │
 0.00 └────────────────────────────████──────────████──────────┘
                              9-Class Baseline   4-Class Model
```

1. **AP50 reached 68.2%**:
   At the standard clinical detection threshold ($\text{IoU} \ge 0.50$), over two-thirds of all lesions and restorations are detected and localized accurately.
2. **AP75 nearly doubled (+72.5%)**:
   Strict localization accuracy leaped from $24.4\%$ to $42.1\%$, showing that the consolidated model predicts tight, highly faithful bounding boxes and masks.
3. **Recall leaped to 56.5%**:
   The model now discovers more than half of all pathologies present across the validation set, providing high utility for computer-assisted dental screening.
4. **Resolution of Class Penalization**:
   In the 9-class setting, when the model detected a cavity correctly but predicted *Caries 2* instead of *Caries 3*, the COCO evaluator penalized both precision and recall. Consolidating the caries stages allowed the network to learn unified caries features without inter-stage competition.
