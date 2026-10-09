# 4. Small Object Detection Analysis & Solutions

## 4.1 The Diagnostic Puzzle: Why is `AP_small = 0.000`?

In both the 9-class and 4-class benchmarks, large objects achieved strong scores (`AP_large = 0.430`), but small objects recorded zero precision and zero recall:

```text
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=1000 ] = 0.000
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=1000 ] = 0.000
```

In COCO evaluation, **small objects** are defined as having an area $\text{area} < 32^2 = 1024\text{ px}^2$ (e.g. bounding boxes smaller than $32 \times 32$ pixels, such as early-stage pit/fissure caries or micro-abrasions).

A systematic code audit of the DinoDental pipeline revealed two primary engineering culprits and two architectural factors.

---

## 4.2 Root Cause Analysis

### Culprit 1: The Training Filter Discarded Small Objects (`min_size = 32`)
In the dataset configuration ([`alphadent_kaggle_vits_lora.py`](../detection/projects/ViTDet/dinov3/NineClassesKou/alphadent_kaggle_vits_lora.py#L124)):
```python
filter_cfg=dict(filter_empty_gt=True, min_size=32),
```
In MMDetection, `min_size=32` filters out and **discards all ground-truth bounding boxes whose width or height is less than 32 pixels during training**:
- Because of this line, every small lesion in the training set was stripped out before forward passes.
- The model was **never trained to predict boxes under 32 pixels**.
- In validation, COCO evaluates against all annotations in the unfiltered validation JSON, resulting in `0.000` recall.

---

### Culprit 2: RPN Anchor Generator Has No Small Anchors
In [`mask-rcnn_r50_fpn.py`](../detection/configs/_base_/models/mask-rcnn_r50_fpn.py#L32-L34):
```python
anchor_generator=dict(
    type='AnchorGenerator',
    scales=[8],
    strides=[4, 8, 16, 32, 64]
)
```
The base anchor dimensions are calculated as $\text{scale} \times \text{stride}$:
- Stride 4 ($P_2$): $8 \times 4 = \mathbf{32 \times 32\text{ px}}$
- Stride 8 ($P_3$): $8 \times 8 = \mathbf{64 \times 64\text{ px}}$
- Stride 16 ($P_4$): $8 \times 16 = \mathbf{128 \times 128\text{ px}}$
- Stride 32 ($P_5$): $8 \times 32 = \mathbf{256 \times 256\text{ px}}$
- Stride 64 ($P_6$): $8 \times 64 = \mathbf{512 \times 512\text{ px}}$

The smallest anchor box generated in the entire network is **$32 \times 32$ pixels**.

If an incipient caries lesion is $16 \times 16$ pixels, its maximum possible IoU with any anchor is:
$$\text{IoU} = \frac{16 \times 16}{32 \times 32} = \frac{256}{1024} = \mathbf{0.25}$$

Because the Region Proposal Network requires $\text{IoU} \ge 0.30$ to assign a positive anchor candidate (`min_pos_iou=0.3`), **small lesions are mathematically guaranteed to be classified as background negative samples**.

---

### Culprit 3: High-Resolution Downscaling
AlphaDent intraoral photos are captured with DSLR cameras at $2000 \times 1500$ to $4000 \times 3000$ resolution. Standard resizing to `(1333, 800)` downscales images by $3\times$ to $4\times$. A $25\text{px}$ fissure lesion shrinks to just $6\text{px}$ to $8\text{px}$.

---

### Culprit 4: Vision Transformer $16 \times 16$ Patch Token Averaging
DINOv3 operates on non-overlapping $16 \times 16$ patches. A lesion smaller than $16 \times 16$ pixels falls inside a single patch token, where self-attention averages its signal with the surrounding healthy enamel and specular reflections.

---

## 4.3 Engineering Solutions & Upgrade Path

To enable small-object detection, apply the following modifications:

### 1. Permit Small Boxes in Training (`min_size = 4`)
Modify `filter_cfg` in `train_dataloader` to retain annotations down to 4 pixels:
```python
train_dataloader = dict(
    dataset=dict(
        ...
        filter_cfg=dict(filter_empty_gt=True, min_size=4),  # Changed from 32 to 4
    )
)
```

### 2. Multi-Scale RPN Anchors (`scales = [2, 4, 8]`)
Override the RPN anchor generator in the model config:
```python
model = dict(
    rpn_head=dict(
        anchor_generator=dict(
            type='AnchorGenerator',
            scales=[2, 4, 8],          # Generates 8px, 16px, 32px, 64px... anchors
            ratios=[0.5, 1.0, 2.0],
            strides=[4, 8, 16, 32, 64]
        )
    )
)
```
- At stride 4 ($P_2$), `scale=2` creates an **$8 \times 8$ pixel anchor**.
- An $8\text{px}$ anchor achieves high IoU with early pit and fissure demineralizations, enabling positive RPN proposals.

### 3. Scale-Invariant Loss (`GIoULoss` / `CIoULoss`)
Replace standard L1 box regression loss with Generalized IoU (GIoU), which provides equal normalized gradient penalty regardless of absolute box size:
```python
model = dict(
    roi_head=dict(
        bbox_head=dict(
            reg_decoded_bbox=True,
            loss_bbox=dict(type='GIoULoss', loss_weight=10.0)
        )
    )
)
```

### 4. Sliced Inference (SAHI) for Test-Time Evaluation
At test time on native DSLR images, apply **Slicing Aided Hyper Inference (SAHI)**:
1. Divide the high-resolution photo into overlapping $640 \times 640$ windows with $20\%$ overlap.
2. Run DinoDental on each window at native pixel resolution (where small lesions appear at $100\%$ scale).
3. Merge overlapping slice detections and full-image predictions using Non-Maximum Suppression (NMS).
