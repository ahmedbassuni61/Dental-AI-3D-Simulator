# DinoDental Neural Network Models & Diagnostic Pipelines

This directory contains the core neural network architectures, detector heads, zero-shot segmenters, and orchestration pipelines powering **DinoDental**.

## Overview of Model Components

```mermaid
flowchart TD
    IMG["Raw Multi-View Intraoral Photographs"] --> YD["YoloToothDetector (MoLoRA 32-Class)<br/>(Champion Unified Detector, 94.62% DSC)"]
    YD -->|Bounding Boxes + FDI Labels| SAM["SamToothSegmenter<br/>(MobileSAM / SAM 2.1 Tiny @ 1024x1024)"]
    SAM -->|Instance Segmentation Masks| PP["Anatomical Post-Processor<br/>(Sequence Solver & Clinical Priors)"]
    IMG --> CD["CariesDinoV3Detector<br/>(DINOv3-Base Faster R-CNN)"]
    CD -->|Caries Lesion BBoxes| FB["Spatial Fault Binding<br/>(Containment + Mask Overlap)"]
    PP --> FB
    FB --> RPT["Odontogram & Clinical Diagnostic Report"]
```

---

## 1. `YoloToothDetector` & Unified MoLoRA (`yolo_detector.py` & `moe/molora.py`)
* **Champion Architecture:** Unified 32-class YOLO26m neural network augmented with Mixture-of-LoRA (MoLoRA) low-rank expert adapters and dynamic top-2 spatial routing.
* **Clinical Superiority:** **94.62% Overall Mean DSC** across all 300 held-out test patients (+8.66% absolute gain vs. the disjoint production pipeline with `view.pt`).
* **Universal 32-Class Output:** Eliminates the view classifier requirement entirely. Ingests any intraoral view directly across all 32 permanent FDI tooth classes (`18`..`11`, `21`..`28`, `48`..`41`, `31`..`38`).
* **Inference Resolution:** $1024 \times 1024$.
* **Post-Processing:** Position-adaptive deduplication (`post_0.15_0.15_iou_off`) ensuring strictly at most one detection per FDI number per patient.
* **Weights:** `weights/molora/best.pt` (or `runs/train_molora/stage2_unfrozen/weights/best.pt`).

---

## 2. Minimal MoE Module Suite (`src/dinodental/models/moe/`)
Ported from YOLO-Master as clean, self-contained, lightweight primitives:
* **`routers.py`**: `BaseRouter`, `UltraEfficientRouter`, and `DentalSpatialRouter` with strip-pooling preserving vertical maxillary/mandibular arch separation and horizontal quadrant alignment, logit clamping $[-30.0, 30.0]$, and FP32 softmax.
* **`experts.py`**: `InvertedResidualExpert` (DWConv + GroupNorm for $N=1$ batch slice stability) and `EfficientExpertGroup` with multi-scale kernels ($3\times 3, 5\times 5, 7\times 7$, dilated).
* **`modules.py`**: `ES_MOE` (phased soft Top-K training for gradient flow, hard Top-K sparse inference for execution efficiency) and `A2C2fMoE` (drop-in C3k2 replacement).
* **`loss.py`**: `MoELoss` (MSE and differentiable GShard load-balancing loss with router Z-loss to prevent FP16 logit overflow).
* **`molora.py`**: `MoLoRALinear` with `domain_experts` routing for view-isolated parameter-efficient adaptation.

---

## 3. `DentalViewClassifier` (`view_classifier.py` — *Legacy / Retired*)
* **Status:** **RETIRED**. Retained only for historical replication benchmarks (`evaluate_pipeline_with_view_classifier.py`).
* **Failure Mode:** Exhibited a 30% misclassification error on frontal smile photographs (routing them to 16-class lower/upper models), dropping frontal DSC to 66.65%. Completely superseded by the unified 32-class MoLoRA detector.
* **Architecture:** ResNet-50 / EfficientNet-B3 with 3-way projection (`front`, `upper`, `lower`).
* **Weights:** `weights/view_classifier/view.pt`.

---

## 3. `SamToothSegmenter` (`sam_segmenter.py`)
* **Architecture:** Zero-shot Segment Anything (SAM) instance segmenter supporting:
  * **MobileSAM** (`mobile_sam.pt`): Ultra-lightweight TinyViT encoder for rapid clinical inference ($<12$ ms/image).
  * **SAM 2.1 Tiny** (`sam2.1_t.pt`): High-precision boundary refinement.
  * **SegmentAnyTooth ViT-Tiny** (`segmentanytooth_vit_tiny.pt`): Light HQ-SAM predictor.
* **Prompting Strategy:** Bounding box prompt derived directly from YOLO26m tooth detections.

---

## 4. `CariesDinoV3Detector` (`caries_detector.py`)
* **Architecture:** Meta DINOv3-Base Vision Transformer ($86\text{M}$ parameters) paired with Faster R-CNN detection head and rank-8 LoRA adapter.
* **Trained On:** Zenodo 14827784 intraoral dataset for dental caries detection ($93.5\%$ mAP@50).
* **Execution Modes:** In-process PyTorch model or isolated subprocess bridge for multi-GPU HPC environments.
* **Weights:** `weights/dinov3_caries/best.pt`.

---

## 5. `ToothFdiPipeline` & `DinoDentalPipeline` (`tooth_pipeline.py` & `pipeline.py`)
* **`ToothFdiPipeline`:** Orchestrates YOLO26 tooth detection, SAM boundary segmentation, and anatomical FDI sequence rules on a single view.
* **`DinoDentalPipeline`:** Master multi-view clinical coordinator that ingests all intraoral views of a patient, routes images, executes detection + segmentation + caries localization, analyzes the complete permanent odontogram, estimates dental arch crowding, and synthesizes a full clinical report.
