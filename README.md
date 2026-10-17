# 🦷 DinoDental: YOLO26 + SAM FDI Tooth Detection & Segmentation

A unified clinical pipeline for multi-view intraoral photographs (IOPs), combining **Ultralytics YOLO26** for FDI-numbered tooth localization and **Segment Anything Model (SAM)** for high-precision tooth instance segmentation on the **IOP-Compass** benchmark.

---

## 🚀 Why YOLO26 for Dental AI?

Ultralytics YOLO26 brings major architectural breakthroughs that directly address classic challenges in dental image analysis:
- **Native End-to-End NMS-Free Inference**: Employs a one-to-one detection head to output final detections directly without Non-Maximum Suppression (NMS), reducing inference latency and eliminating bounding-box suppression artifacts between tightly touching adjacent teeth.
- **Small-Target-Aware Label Assignment (STAL)**: Specifically enhances gradient flow and assignment for small anatomical objects—critical for correctly detecting and enumerating mandibular incisors, premolars, and small third molars.
- **Lighter Detection Head**: Removes Distribution Focal Loss (DFL) overhead for faster real-time throughput.
- **MuSGD Optimizer & Progressive Loss**: Stable convergence on complex multi-view intraoral photography distributions.

---

## 🌟 Key Features

- **Standardized Multi-View Intraoral Photographs**: Built for the standard 5-view clinical orthodontic protocol:
  - `frontal`: Frontal view (Center)
  - `upper_occlusal`: Upper occlusal view
  - `lower_occlusal`: Lower occlusal view
  - `left_buccal` & `right_buccal`: Lateral buccal views (with bilateral mirror reflection & FDI remapping)
- **32-Class FDI Permanent Dentition**: Learns the complete permanent tooth label space (FDI 11–18, 21–28, 31–38, 41–48).
- **Dual Architecture Strategies**:
  - **View-Specific YOLO26 Detectors**: Frontal, Upper, Lower, Lateral (with Left-buccal reflection).
  - **Unified Multi-View YOLO26 Detector**: Single unified 32-class detector across all views.
- **Promptable SAM Mask Refinement**: Ultralytics SAM / MobileSAM / SAM-2 / SAM-HQ prompted by YOLO26 detections for sub-millimeter tooth boundaries.
- **Deterministic Label-Wise Post-Processing**: 9 clinically verified cleanup rules to resolve duplicates, suppress buccal border artifacts, and close enamel reflection gaps.
- **Official Benchmark Evaluation**: Class-agnostic Hungarian bipartite matching at mask $\text{IoU} \ge 0.50$ with micro-pooled FDI-aware F1 scoring.
- **Zero-Headache Distributed Kaggle Training**: Native 2x T4 GPU DDP (`device=[0, 1]` or `torchrun --nproc_per_node=2`) directly in Kaggle's default PyTorch runtime without any micromamba/OpenMMLab compilation headaches!
- **Downstream Dental Fault Detection Roadmap**: Modular `ToothRoiExtractor` and `ToothFaultClassifier` shared encoder architecture to crop individual teeth and detect pathologies (caries, calculus, fractures, restorations, attrition).

---

## 📁 Repository Layout

```text
DinoDental/
├── configs/
│   ├── dataset_iop_compass.yaml       # IOP-Compass raw dataset configuration
│   ├── yolo_unified_32class.yaml      # Unified 32 FDI classes for YOLO26
│   ├── postprocessing.yaml            # 9 deterministic cleanup rules
│   └── yolo_views/                    # View-specific configs (frontal, upper, lower, lateral)
├── src/
│   └── dinodental/
│       ├── data/
│       │   ├── adapter.py             # IOP-Compass JSON and image parser
│       │   ├── converter_yolo.py      # Bounding box & polygon YOLO exporter
│       │   ├── splits.py              # Patient-disjoint 700/200/100 split generator
│       │   ├── manifest.py            # Manifest scanner & dataset integrity audit
│       │   └── rasterize.py           # Polygon contour to mask rasterizer
│       ├── models/
│       │   ├── yolo_detector.py       # YOLO26 multi-view / unified detector
│       │   ├── sam_segmenter.py       # Promptable SAM box-prompt segmenter
│       │   ├── tooth_pipeline.py      # End-to-end SAT-style pipeline orchestrator
│       │   └── fault_encoder.py       # Tooth ROI extractor & shared vision encoder
│       ├── postprocess/
│       │   └── rules.py               # Morphological & duplicate post-processing rules
│       ├── evaluation/
│       │   ├── matching.py            # Hungarian 1-to-1 bipartite matching
│       │   └── metrics.py             # Micro-pooled FDI-aware instance F1
│       └── utils/
│           ├── drive_downloader.py    # Google Drive sync utility
│           └── visualization.py       # FDI mask & box visual overlay renderer
├── scripts/
│   ├── prepare_dataset.py             # Convert IOP-Compass data to YOLO format
│   ├── train_yolo.py                  # Single & multi-GPU DDP training CLI
│   ├── evaluate_pipeline.py           # Full test set benchmark evaluation
│   └── extract_tooth_rois.py          # Crop tooth ROIs for fault analysis
├── yolo-sam2.ipynb                    # Turnkey 2x T4 GPU distributed Kaggle notebook (YOLO26m + SAM + W&B)
├── tests/                             # Complete unit test suite (12 tests)
└── requirements.txt                   # Clean pip dependencies
```

---

## ⚡ Quickstart

### 1. Installation

```bash
git clone https://github.com/YourUsername/DinoDental.git
cd DinoDental
git checkout feat/iop-compass-yolo11-sam
pip install -r requirements.txt
pip install -e .
```

### 2. Prepare the Dataset

Given a raw IOP-Compass dataset directory containing `Patient_*` subfolders:

```bash
python scripts/prepare_dataset.py \
    --raw-dir path/to/iop_compass_raw \
    --output-dir data/yolo_unified \
    --task detect \
    --n-train 700 \
    --n-val 200 \
    --n-test 100 \
    --seed 42
```

### 3. Distributed 2-GPU Training on Kaggle (YOLO26)

In Kaggle with **Accelerator: GPU T4 x2**:

```python
from ultralytics import YOLO

# Load YOLO26 model
model = YOLO("yolo26m.pt")
results = model.train(
    data="configs/yolo_unified_32class.yaml",
    epochs=100,
    imgsz=640,
    batch=32,          # Effective batch across both GPUs
    device=[0, 1],     # Native 2x T4 GPU DDP
    workers=4,
    project="/kaggle/working/runs",
    name="yolo26m_teeth_fdi",
    save=True
)
```

Or via command-line / `torchrun`:
```bash
torchrun --nproc_per_node=2 scripts/train_yolo.py \
    --data configs/yolo_unified_32class.yaml \
    --model yolo26m.pt \
    --epochs 100 \
    --batch 32 \
    --device 0,1
```

### 4. Evaluate FDI Tooth Segmentation

Run full pipeline evaluation (YOLO26 Detection + Promptable SAM + Post-processing) with Hungarian bipartite matching at $\text{IoU} \ge 0.50$:

```bash
python scripts/evaluate_pipeline.py \
    --test-dir path/to/iop_compass_raw \
    --yolo-weights runs/train/yolo26_teeth_fdi/weights/best.pt \
    --sam-weights sam_b.pt \
    --device 0 \
    --iou-threshold 0.50 \
    --save-vis visualizations/
```

### 5. Extract Tooth ROIs for Downstream Fault Detection

```bash
python scripts/extract_tooth_rois.py \
    --data-dir path/to/iop_compass_raw \
    --out-dir data/tooth_rois \
    --target-size 224 \
    --padding 0.15
```

---

## 🧪 Testing

Run the full automated test suite:

```bash
python -m unittest discover tests -v
```
All 12 unit tests verify data parsing, coordinate conversions, mirroring, Hungarian matching, and pipeline flows against the clinical sample.
