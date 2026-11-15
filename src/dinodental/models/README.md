# DinoDental Neural Network Models & Diagnostic Pipelines

This directory contains the core neural network architectures, detector heads, zero-shot segmenters, and orchestration pipelines powering **DinoDental**.

## Overview of Model Components

```mermaid
flowchart TD
    IMG["Raw Multi-View Intraoral Photographs"] --> VC["DentalViewClassifier<br/>(ResNet-50)"]
    VC -->|View Routing: front / upper / lower| YD["YoloToothDetector<br/>(YOLO26m View Specialists)"]
    YD -->|Bounding Boxes + FDI Labels| SAM["SamToothSegmenter<br/>(MobileSAM / SAM 2.1 Tiny)"]
    SAM -->|Instance Segmentation Masks| PP["Anatomical Post-Processor<br/>(Sequence Solver & Clinical Priors)"]
    IMG --> CD["CariesDinoV3Detector<br/>(DINOv3-Base Faster R-CNN)"]
    CD -->|Caries Lesion BBoxes| FB["Spatial Fault Binding<br/>(Containment + Mask Overlap)"]
    PP --> FB
    FB --> RPT["Odontogram & Clinical Diagnostic Report"]
```

---

## 1. `DentalViewClassifier` (`view_classifier.py`)
* **Architecture:** ResNet-50 with modified 5-way output head (canonical) and 3-way projection (`front`, `upper`, `lower`).
* **Input:** RGB intraoral photograph of any aspect ratio (internally normalized to $320 \times 320$).
* **Output:** Predicted canonical view (`"front"`, `"upper"`, `"lower"`) and confidence probability distribution.
* **Weights:** `weights/view_classifier/view.pt` (automatically resolved from local storage or Hugging Face Hub).

---

## 2. `YoloToothDetector` (`yolo_detector.py`)
* **Architecture:** View-specialized YOLO26m neural network with NMS-free one-to-one detection head and Wisdom-Weighted Focal Loss.
* **Views & Class Sets:**
  * **Frontal View:** 32 FDI classes (`18`..`11`, `21`..`28`, `48`..`41`, `31`..`38`).
  * **Upper Occlusal View:** 16 maxillary FDI classes (`18`..`11`, `21`..`28`).
  * **Lower Occlusal View:** 16 mandibular FDI classes (`48`..`41`, `31`..`38`).
* **Inference Resolution:** $1024 \times 1024$.
* **Post-Processing:** Position-adaptive deduplication (`post_0.15_0.15_iou_off`) ensuring strictly at most one detection per FDI number per patient.
* **Weights:** `weights/yolo_views/{view}/best.pt`.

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
