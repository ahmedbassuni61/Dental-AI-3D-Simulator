# 1. Overview & Model Architecture

## 1.1 Project Context & Problem Statement

Dental diagnostics has historically focused on radiographic modalities—such as **periapical X-rays, bitewings, and panoramic orthopantomograms (OPG)**. While radiographs excel at detecting interproximal cavities and alveolar bone loss, **intraoral photography** (captured via DSLR cameras or smart intraoral scanners) represents the primary visual examination medium in modern clinical workflows.

Intraoral photographs capture surface pathologies that radiographs cannot resolve:
- Enamel discoloration and early-stage pit/fissure demineralization (ICDAS 1–2).
- Tooth surface wear (abrasion, attrition, erosion).
- Aesthetic composite restorations and ceramic crown margins.

However, computer vision on intraoral photography faces severe challenges:
1. **Specular reflections**: Wet tooth enamel and saliva create high-contrast bright spots.
2. **Extreme class imbalance**: Common restorations dominate, while severe cavitations are rare.
3. **Complex geometry & lighting**: Narrow oral cavity angles, shadowed posterior molars, and varying flash distances.

**DinoDental** addresses these challenges by adapting **Meta's DINOv3**—a state-of-the-art self-supervised Vision Transformer foundation model—for fine-grained dental pathology instance segmentation.

---

## 1.2 Model Architecture Pipeline

The DinoDental detection architecture integrates four primary components:

```
[ Input Image (RGB) ]
         │
         ▼
[ DINOv3 Backbone (ViT-Small / ViT-Base) ]  <── Frozen Pretrained Weights (LVD-1689M)
         │                                   <── LoRA Injected: r=8, alpha=16 (Trainable)
         ▼
[ ViTDet Multi-Scale Rescaling Neck ]
   ├── Layer 3  ──> ConvTranspose2d (2x)  ──> Stride 4  (P2)
   ├── Layer 6  ──> ConvTranspose2d (1x)  ──> Stride 8  (P3)
   ├── Layer 9  ──> Identity               ──> Stride 16 (P4)
   └── Layer 11 ──> MaxPool2d (1x)         ──> Stride 32 (P5)
         │
         ▼
[ Feature Pyramid Network (FPN) ] ──> 256 Channels (P2, P3, P4, P5, P6)
         │
         ├───> [ Region Proposal Network (RPN) ] ──> Object Proposals
         │
         ▼
[ RoIAlign (7x7 for Box, 14x14 for Mask) ]
         │
         ├───> [ Bounding Box Head ] ──> Classification & Coordinates (x1, y1, x2, y2)
         └───> [ Mask Head (FCN) ]   ──> Pixel-Level Segmentation Masks
```

![DinoDental Qualitative Detection Comparisons on AlphaDent Dataset](assets/papers/dinodental_fig2_alphadent_qualitative.png)

---

## 1.3 Meta DINOv3 Foundation Model

DINOv3 is a self-supervised Vision Transformer trained on **LVD-1689M** (1.68 billion curated images) using discriminative self-supervised learning with masked image modeling.

![DinoDental DINOv3 Multi-Scale Resolution Sensitivity on Intraoral Photos](assets/papers/dinodental_fig6_resolution_sensitivity.png)

- **Patch Size**: $16 \times 16$ pixels.
- **ViT-Small (`dinov3_vits16`)**:
  - Embedding dimension: $384$
  - Attention heads: $6$
  - Depth: $12$ transformer blocks
  - Base parameters: $\sim 21.6\text{M}$
- **ViT-Base (`dinov3_vitb16`)**:
  - Embedding dimension: $768$
  - Attention heads: $12$
  - Depth: $12$ transformer blocks
  - Base parameters: $\sim 86.8\text{M}$

Because DINOv3 representations capture dense semantic boundaries and surface texture invariants without human supervision, they generalize well to dental enamel textures.

---

## 1.4 Parameter-Efficient Fine-Tuning via LoRA

Fully fine-tuning a Vision Transformer on a specialized clinical dataset with limited images risks catastrophic forgetting and overfitting. DinoDental employs **Low-Rank Adaptation (LoRA)**:

$$W = W_0 + \Delta W = W_0 + \frac{\alpha}{r} (B \cdot A)$$

Where:
- $W_0 \in \mathbb{R}^{d \times k}$ represents the frozen pretrained DINOv3 weight matrix.
- $A \in \mathbb{R}^{r \times k}$ is initialized from $\mathcal{N}(0, \sigma^2)$ and $B \in \mathbb{R}^{d \times r}$ is initialized to $0$.
- Rank: $r = 8$.
- Scaling factor: $\alpha = 16$ ($\text{scaling} = \alpha / r = 2.0$).
- Dropout: $0.05$.
- Target Linear Layers: Attention projections (`qkv`, `proj`) and MLP layers (`fc1`, `fc2`).

This reduces trainable backbone parameters by **$>90\%$**, preventing overfitting and enabling fast convergence within 12 epochs.

---

## 1.5 ViTDet Multi-Scale FPN Neck

Standard Vision Transformers produce single-scale token representations ($H/16 \times W/16$). However, Mask R-CNN requires multi-scale feature pyramids to detect objects of varying sizes.

Following the **ViTDet** framework (Li et al., ECCV 2022), DinoDental extracts four intermediate layers from DINOv3:
- **Indices**: `(3, 6, 9, 11)`
- **Spatial Rescaling**:
  - Scale 4: Two cascaded transposed convolutions with LayerNorm and GELU $\rightarrow$ Stride 4 ($P_2$).
  - Scale 2: Single transposed convolution $\rightarrow$ Stride 8 ($P_3$).
  - Scale 1: Identity mapping $\rightarrow$ Stride 16 ($P_4$).
  - Scale 0.5: Max-pooling with stride 2 $\rightarrow$ Stride 32 ($P_5$).

The resulting representations are passed into a standard 256-channel Feature Pyramid Network (FPN), producing multi-scale features for Mask R-CNN.
