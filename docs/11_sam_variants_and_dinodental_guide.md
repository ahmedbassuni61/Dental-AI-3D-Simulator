# 11. SAM Variants Comparison & Compatibility Guide for DinoDental

This guide compares the **Segment Anything (SAM)** family—**SAM 1**, **MobileSAM**, **Light HQ-SAM**, **SAM 2 / 2.1**, **SAM 3 / 3.1**, and **EfficientSAM3**—and summarizes which models plug directly into DinoDental's [`SamToothSegmenter`](../src/dinodental/models/sam_segmenter.py).

---

## 1. Key Variants & Who Developed Them

![SegmentAnyTooth YOLO11 + Light HQ-SAM Multi-View Architecture](assets/papers/segmentanytooth_fig1_architecture.png)

1. **SAM 1 (`sam_b.pt`, `sam_l.pt`, `sam_h.pt`) — Meta AI (2023)**  
   Original promptable image segmenter (points, boxes, masks) built on heavy ViT image encoders (93.7M to 636M parameters). Great zero-shot generalization, high VRAM/latency cost.
2. **MobileSAM (`mobile_sam.pt`) — Chaoning Zhang et al., Kyung Hee University (2023)**  
   Replaces SAM 1's 632M ViT-H encoder with Microsoft's **TinyViT** (~5M encoder, ~9.6M total) via decoupled knowledge distillation while keeping SAM 1's prompt encoder and mask decoder (~12 ms/image on GPU). Currently used as DinoDental's zero-shot baseline.
3. **Light HQ-SAM (`vit_tiny`) — Lei Ke, Fisher Yu et al., SysCV (NeurIPS 2023)**  
   *HQ-SAM* improves fine boundary accuracy via a learnable **High-Quality Output Token** that fuses early and final ViT features inside the mask decoder. **Light HQ-SAM** swaps the heavy ViT backbone for MobileSAM's **TinyViT** (`vit_tiny`), preserving boundary sharpness at real-time speed. *SegmentAnyTooth* fine-tuned this architecture on dental photos (`segmentanytooth_vit_tiny.pt`, Non-Commercial License).
4. **SAM 2 & SAM 2.1 (`sam2_t/s/b/l.pt`, `sam2.1_t/s/b/l.pt`) — Meta AI (2024)**  
   Replaces flat ViT with a hierarchical **Hiera** backbone (multi-scale FPN features for cleaner edges natively) and adds video memory attention. Offers **Tiny** (~38.9M), **Small** (~46M), **Base+** (~80.8M), and **Large** (~224.4M) checkpoints—all natively supported via `ultralytics.SAM`.

![3DTeethSAM Multi-View Rendering & SAM 2 Prompting Pipeline](assets/papers/3dteethsam_fig1_pipeline.png)

5. **SAM 3 & SAM 3.1 (`sam3.pt`, `facebook/sam3`, `facebook/sam3.1`) — Meta AI (2025–2026)**  
   Introduces **Promptable Concept Segmentation (PCS)**: detects, segments, and tracks all instances matching **text prompts** or **image exemplars** using a unified vision-language encoder, DETR-style detector, and memory tracker (~0.9B parameters). Built for open-vocabulary/server workloads rather than lightweight box-prompting.
6. **Tiny / Distilled Variants of SAM 3 — EfficientSAM3 (Community / Research)**  
   Meta's official release does **not** ship an official `sam3_tiny` checkpoint, but **EfficientSAM3** (`SimonZeng7108/efficientsam3`, arXiv:2511.15833; Hugging Face `Simon7108528/EfficientSAM3`) distills SAM 3 using Progressive Hierarchical Distillation into compact student models (**EV-M / RV-M / TV-M** with EfficientViT-B1, RepViT-M1.1, and TinyViT-11M + `SAM3-LiteText` MobileCLIP), cutting total parameters by ~89–90%.

---

## 2. Models Usable in DinoDental

| Model / Variant | Creator | Weights / Checkpoints | Size / Params | Prompts Supported | DinoDental Status (`SamToothSegmenter`) | Recommended Role in DinoDental |
| :--- | :--- | :--- | :---: | :--- | :--- | :--- |
| **MobileSAM** | Zhang et al. (KAIST / Kyung Hee) | `mobile_sam.pt` | ~9.6M (~40 MB) | Box / Point / Mask | **Active Baseline** (`ultralytics.SAM`) | Fast zero-shot box-prompted baseline |
| **Light HQ-SAM** | SysCV (Ke et al.) / SegmentAnyTooth | `segmentanytooth_vit_tiny.pt` / `sam_hq_vit_tiny.pt` | ~10M (TinyViT + HQ decoder) | Box / Point / Mask | **Built-in (`_segment_hq_tiny`)** | Best tiny boundary sharpness if fine-tuned (note: SegmentAnyTooth weights are non-commercial) |
| **SAM 1** | Meta AI | `sam_b.pt`, `sam_l.pt`, `sam_h.pt` | 93.7M / 308M / 636M | Box / Point / Mask | **Drop-in (`ultralytics.SAM`)** | Superseded by SAM 2.1 for speed/edge detail |
| **SAM 2.1 Tiny / Small** | Meta AI | `sam2.1_t.pt`, `sam2.1_s.pt` | ~38.9M (`78 MB`) / ~46M (`91 MB`) | Box / Point / Mask | **Drop-in (`ultralytics.SAM`)** | **Best fast upgrade** over `mobile_sam.pt` with multi-scale Hiera features |
| **SAM 2.1 Base+ / Large** | Meta AI | `sam2.1_b.pt`, `sam2.1_l.pt` | ~80.8M (`162 MB`) / ~224.4M (`448 MB`) | Box / Point / Mask | **Drop-in (`ultralytics.SAM`)** | **Best zero-shot & fine-tuning target** on A100 (`20 GB`) |
| **SAM 3 / SAM 3.1** | Meta AI | `sam3.pt` (`facebook/sam3`) | ~0.9B | Text / Exemplar / Box | Supported in newer `ultralytics` / `transformers` | Overkill for YOLO box-prompting; useful only for zero-shot text-prompted concept/lesion discovery |
| **EfficientSAM3** | Zeng et al. (`SimonZeng7108/efficientsam3`) | `EV-M`, `RV-M`, `TV-M` (HF `Simon7108528/EfficientSAM3`) | ~89–90% smaller than SAM 3 | Text / Exemplar / Video | **Needs custom wrapper** (not in `ultralytics.SAM`) | Lightweight open-vocabulary text-prompting alternative to full SAM 3 |

---

## 3. Practical Recommendation for DinoDental

- **For YOLO26m + Box-Prompted Tooth Segmentation:** You already have the tooth class & bounding box from `YOLO26m`, so you do **not** need SAM 3's ~0.9B vision-language detector. The highest-ROI drop-in upgrade is **`sam2.1_t.pt` / `sam2.1_b.pt`** (or fine-tuning SAM 2.1 / Light HQ-SAM's mask decoder on IOP-Compass polygons).
- **For Open-Vocabulary Text-Prompted Pathology Experiments:** Use **`sam3.pt`** (`facebook/sam3`) on A100, or **`EfficientSAM3`** (`TV-M` / `RV-M` / `EV-M`) if you need a compact distilled SAM 3 variant.
