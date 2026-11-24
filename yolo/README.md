# YOLO26-MoLoRA Dental Tooth Detector Subsystem

The **YOLO26-MoLoRA** subsystem is DinoDental's production detector for full-arch permanent dentition (32 FDI classes). It replaces legacy photographic view routing with an end-to-end, multi-perspective Mixture-of-LoRA architecture.

---

## 🏗️ Architecture Overview

- **Base Architecture**: YOLO26m with native NMS-free end-to-end detection head (eliminates DFL gradient interference).
- **MoLoRA Backbone**: Perspective-specialized Low-Rank Adaptation (LoRA) experts ($r=16, \alpha=32$) integrated into intermediate and deep backbone stages (P3, P4, P5).
- **Phased Spatial Routing**: Top-2 gating dynamically activates the optimal combination of perspective experts (Upper, Lower, Front, and lateral views).
- **Asymmetric Wisdom Focal Loss**: Selectively scales positive loss for underrepresented third molars (FDI 18, 28, 38, 48) without inflating background penalties.
- **Clinical Post-Processing**: Anatomical sequence constraints, bilateral quadrant deduplication, and midline swap corrections.

---

## 📁 Directory Structure

```text
src/dinodental/models/yolo/
├── __init__.py                # Subpackage exports (YoloToothDetector, ToothDetection)
├── detector.py                # YoloToothDetector inference engine
├── moe/                       # Mixture-of-Experts architecture & routing modules
│   ├── __init__.py            # MoE primitives export
│   ├── experts.py             # EfficientExpertGroup, InvertedResidualExpert
│   ├── loss.py                # MoELoss (load balancing MSE + router Z-loss)
│   ├── modules.py             # ES_MOE, A2C2fMoE, register_moe_modules
│   ├── molora.py              # MoLoRALinear, inject_molora_to_yolo, expand_molora_model
│   └── routers.py             # DentalSpatialRouter, UltraEfficientRouter
├── train_stage1.py            # Stage 1: Frozen backbone warmup (Top-2 routing)
├── train_stage2.py            # Stage 2: Unfrozen differential fine-tuning (Champion 94.62% DSC)
├── train_5views.py            # Stage 3: 5-view perspective expansion
├── train_view_baseline.py     # Single-view YOLO26m training baseline (user preserved)
├── telemetry.py               # Weights & Biases live results.csv syncer
├── configs/
│   ├── yolo_unified_32class.yaml # Canonical 32 permanent FDI dataset configuration
│   ├── yolo_views/            # Structural MoE and legacy view configurations
│   │   ├── yolo26m_master_moe.yaml
│   │   └── legacy_disjoint/
├── diagnostics/
│   ├── __init__.py
│   └── check_expert_collapse.py  # Router distribution and expert collapse verification
└── README.md                  # This file
```

---

## 🚀 Quickstart & Usage

### 1. Python Inference
```python
from dinodental.models.yolo import YoloToothDetector

# Load official champion model (auto-resolves local checkpoint or HF Hub)
detector = YoloToothDetector.from_molora_unified(conf=0.15, imgsz=1024)

# Run prediction on any intraoral view
result = detector.predict(image_bgr, view_label="frontal")
for det in result.detections:
    print(f"Tooth FDI {det.fdi}: score={det.score:.3f}, bbox={det.bbox}")
```

### 2. Multi-Stage Training Pipeline

- **Stage 1 (Frozen Backbone Warmup)**:
  ```bash
  python -m dinodental.models.yolo.train_stage1 --epochs 100 --batch 4 --imgsz 1024
  ```

- **Stage 2 (Differential Fine-Tuning - Champion Recipe)**:
  ```bash
  python -m dinodental.models.yolo.train_stage2 --epochs 100 --batch 4 --imgsz 1024
  ```

- **Stage 3 (5-View Expansion)**:
  ```bash
  python -m dinodental.models.yolo.train_5views --epochs 50 --batch 4 --imgsz 1024
  ```

### 3. Diagnostics
```bash
python -m dinodental.models.yolo.diagnostics.check_expert_collapse weights/molora/best.pt
```
