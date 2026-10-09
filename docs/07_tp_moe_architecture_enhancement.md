# 7. TP-MoE & ConvSwiGLU Architecture Enhancement

## 7.1 Motivation & Architectural Evolution

While DinoDental achieved a strong baseline using Meta's self-supervised **DINOv3-Small (`dinov3_vits16`)** foundation model with **LoRA** and **ViTDet**, two major bottlenecks were identified during benchmarking:

1. **Failure on Small Dental Lesions (`AP_small = 0.000`)**:
   - Pits, fissures, and incipient demineralizations (ICDAS 1–2) often occupy fewer than $16 \times 16$ or $32 \times 32$ pixels.
   - Standard ViT $16\times 16$ patch tokens average out local high-frequency textures.
   - Naive transposed convolutions in ViTDet cause feature blurring without edge preservation.
   - RPN anchor generator defaulted to a minimum scale of $32\times 32\text{ px}$, discarding small lesions.

2. **Visual Texture Heterogeneity in Intraoral Imaging**:
   - Intraoral photos contain distinct visual domains: wet specular reflections (saliva flare), translucent enamel fissures, sharp restoration margins (amalgam, composite, ceramic crowns), and soft gingival background tissue.
   - Standard ViT linear feed-forward networks (FFNs) process all tokens with identical weights, lacking domain specialization.

To solve these challenges without replacing DINOv3 foundation weights, DinoDental incorporates architectural layers transplanted from **UETrack** (*Kang et al., 2026*, Dalian University of Technology & City University of Hong Kong):
- **Token-Pooling Mixture of Experts (TP-MoE)**
- **ConvSwiGLU Multi-Scale Rescaling Neck**
- **Depthwise Local Refinement (`LocalConvRefine`)**
- **Scale-Invariant GIoU Box Regression & Micro-Anchors**

---

## 7.2 Why Retain DINOv3-Small (dinov3_vits16)?

UETrack's original backbone was Fast-iTPN (trained on ImageNet-1K). However, in DinoDental:
- **DINOv3-Small** was pretrained on **1.68 Billion images (LVD-1689M)** using discriminative self-supervised learning with masked image modeling.
- Its dense semantic representations of surface textures, materials, and edge contours are vastly superior to models trained on smaller datasets.
- By retaining DINOv3-Small as the foundation encoder and injecting UETrack's **TP-MoE** and **ConvSwiGLU** layers as adapters and neck operators, DinoDental preserves 100% of DINOv3's pretrained knowledge while gaining dynamic multi-expert specialization.

---

## 7.3 Why Traditional Knowledge Distillation Was Omitted

Standard knowledge distillation requires a high-capacity Teacher model that has *already been trained on the target clinical task*.
- Training an 86M ViT-Base or 300M ViT-Large model on AlphaDent first as a teacher doubles the training pipeline duration and consumes 2x Kaggle GPU quota.
- Instead of adding dual-model memory overhead and teacher training latency, our architecture focuses 100% on **single-stage, high-ROI architectural enhancements**:
  - TP-MoE parallel experts
  - ConvSwiGLU local refinement
  - Micro-anchors ($8\text{px}$) + GIoU loss
  - Ground-truth retention down to 4 pixels (`min_size = 4`)

---

## 7.4 Detailed Mathematical Formulation

### 1. ConvSwiGLU (Convolutional Gated Linear Unit)
Standard convolutional upsamplers use GELU non-linearities without input-dependent gating. `ConvSwiGLU` introduces multiplicative feature gating:

$$\text{ConvSwiGLU}(X) = W_3 \left( \text{SiLU}(W_1 * X) \odot (W_2 * X) \right)$$

Where $W_1, W_2 \in \mathbb{R}^{C_{hidden} \times C_{in} \times 1 \times 1}$ and $W_3 \in \mathbb{R}^{C_{out} \times C_{hidden} \times 1 \times 1}$. This enables adaptive gating of high-frequency enamel gradients and suppresses specular glare artifacts.

### 2. BatchedSwiGLUExpert (Vectorized Multi-Expert Execution)
To prevent discrete routing latency and GPU thread divergence, all $E$ experts are batched into 3D parameter tensors:
- $W_1 \in \mathbb{R}^{E \times H \times D}$, $W_2 \in \mathbb{R}^{E \times H \times D}$, $W_3 \in \mathbb{R}^{E \times D \times H}$

Evaluated in parallel via tensor contraction:

$$X_1 = \text{einsum}('ebsi, ehi \rightarrow ebsh', X, W_1) + B_1$$
$$X_2 = \text{einsum}('ebsi, ehi \rightarrow ebsh', X, W_2) + B_2$$
$$\text{Hidden} = \text{SiLU}(X_1) \odot X_2$$
$$O_e = \text{einsum}('ebsh, eoh \rightarrow ebso', \text{Hidden}, W_3) + B_3$$

### 3. Token-Pooling Mixture of Experts (TP-MoE)
Instead of discrete Top-$K$ gating (which causes token dropping and sorting latency), TP-MoE uses a continuous soft similarity routing mechanism:

1. **Subspace Local Aggregation**:
   The input token sequence $T_{in} \in \mathbb{R}^{B \times L \times D}$ is partitioned into $S = L / E$ spatial clusters. Local average pooling produces compact local representation tokens $T_{local} \in \mathbb{R}^{B \times S \times D}$.
2. **Expert Slot Embedding**:
   $$T_e = \text{Linear}(T_{local}) \in \mathbb{R}^{B \times E \times S \times D}$$
3. **Continuous Soft Similarity Routing**:
   $$\text{Logits} = T_{in} \cdot T_e^T \in \mathbb{R}^{B \times L \times (E \cdot S)}$$
   $$\text{Dispatch} = \text{Softmax}(\text{Logits}, \text{dim}=\text{input\_tokens})$$
   $$\text{Combine} = \text{Softmax}(\text{Logits}, \text{dim}=\text{expert\_slots})$$
4. **Parallel Expert Evaluation & Projection**:
   $$T_a = \text{Dispatch}^T \cdot T_{in}$$
   $$O_e = \text{BatchedSwiGLUExpert}(T_a)$$
   $$O = \text{Combine} \cdot O_e + \gamma \cdot T_{in}$$

In DinoDental, $E=4$ experts specialize on four intraoral domains:
- **Expert 1**: Pit and fissure micro-caries (ICDAS 1–3)
- **Expert 2**: Smooth enamel and saliva specular reflections
- **Expert 3**: Composite fillings, ceramic margins, and tooth wear
- **Expert 4**: Gingival soft tissue and oral background cavity

---

## 7.5 Upgraded Pipeline Architecture

```
[ Intraoral Photo (1333 x 800) ]
              │
              ▼
[ DINOv3-Small (dinov3_vits16) + LoRA (r=8, α=16) ] ──> Frozen Foundation Weights
              │
              ├── Layer 3  (Stride 16) ──> ConvTranspose2d + ConvSwiGLU ──> Stride 4  (P2)
              ├── Layer 6  (Stride 16) ──> ConvTranspose2d + ConvSwiGLU ──> Stride 8  (P3)
              ├── Layer 9  (Stride 16) ──> ConvSwiGLU Refinement        ──> Stride 16 (P4)
              └── Layer 11 (Stride 16) ──> TP-MoE (4 Experts)           ──> MaxPool2d ──> Stride 32 (P5)
                                                      │
                                                      ▼
[ Standard Feature Pyramid Network (FPN) ] ──> 256 Channels (P2, P3, P4, P5, P6)
              │
              ├───> [ RPN with Micro-Anchors (scales=[2, 4, 8]) + Focal Loss ]
              │        ├── Generates 8px, 16px, 32px proposals (catches early caries)
              │        └── Focal Loss (γ=2.0, α=0.25) suppresses enamel reflection negatives
              ▼
[ RoIAlign (7x7 Box, 14x14 Mask) ]
              │
              ├───> [ Fast R-CNN Box Head ] 
              │        ├── CIoULoss (Overlap + Center Distance + Aspect Ratio)
              │        └── Label-Smoothed CE (ε=0.05 for 4-cls, ε=0.10 for 9-cls)
              └───> [ FCN Mask Head ]
                       └── DentalCompoundMaskLoss (BCE + Dice Loss for 90% background RoIs)
```

---

## 7.6 Reproduction & Training Commands

### 4-Class Consolidated TP-MoE
```bash
# Multi-GPU (Dual Tesla T4)
torchrun --nproc_per_node=2 detection/tools/train.py \
    detection/projects/ViTDet/dinov3/NineClassesKou/alphadent_kaggle_vits_tpmoe_4cls.py \
    --launcher pytorch

# Single-GPU
python detection/tools/train.py \
    detection/projects/ViTDet/dinov3/NineClassesKou/alphadent_kaggle_vits_tpmoe_4cls.py
```

### 9-Class Detailed TP-MoE
```bash
# Multi-GPU (Dual Tesla T4)
torchrun --nproc_per_node=2 detection/tools/train.py \
    detection/projects/ViTDet/dinov3/NineClassesKou/alphadent_kaggle_vits_tpmoe_9cls.py \
    --launcher pytorch
```

### Single-Image Inference
```bash
python detection/tools/predict.py \
    --image /path/to/dental_image.jpg \
    --config detection/projects/ViTDet/dinov3/NineClassesKou/alphadent_kaggle_vits_tpmoe_4cls.py \
    --checkpoint /path/to/best_coco_bbox_mAP.pth \
    --output prediction_tpmoe.jpg \
    --score-thr 0.3
```
