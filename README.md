# 🦷 DinoDental: Multi-Model Dental AI & Clinical Diagnostic Report Engine

[![Unit Tests](https://img.shields.io/badge/Unit%20Tests-36%20Passing-brightgreen.svg)]()
[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-blue.svg)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-orange.svg)]()
[![HuggingFace](https://img.shields.io/badge/%F0%9F%A4%97%20Hub-DinoDental-yellow.svg)](https://huggingface.co/ahmedbassuni61/DinoDental)

A clinical-grade, modular deep learning pipeline for multi-view intraoral photographs (IOPs), sub-millimeter tooth segmentation, dental caries detection, and automated clinical diagnostic report generation.

Inspired by the Bite2Text benchmark (Yoonha Eo et al.), **DinoDental** decouples dental image understanding into specialized modular networks:

1. **Photographic View Classifier & 3-Model Auto-Routing** (`DentalViewClassifier`):
   EfficientNet-B3 network automatically classifies input intraoral photographs into canonical perspectives and routes them to the corresponding view-specialized detector:
   - **Frontal View**: Routed to Frontal model (32 FDI classes: `18..11, 21..28, 48..41, 31..38`)
   - **Upper Occlusal View**: Routed to Maxillary model (16 FDI classes: `18..11, 21..28`)
   - **Lower Occlusal View**: Routed to Mandibular model (16 FDI classes: `48..41, 31..38`)
2. **View-Specific Tooth FDI Detection** (`YoloToothDetector`):
   Ultralytics YOLO26m detectors trained with perspective-specific FDI taxonomies and sequence-aware post-processing (`post_0.15_0.15_iou_off`) to prevent bilateral quadrant inversion.
3. **Sub-Millimeter Tooth Instance Segmentation** (`SamToothSegmenter`):
   Promptable Segment Anything Model (SAM 2.1 Tiny `sam2.1_t.pt` / MobileSAM) guided by YOLO bounding boxes to isolate marginal boundaries of each individual tooth.
4. **Odontogram & Missing Teeth Analysis** (`analyze_odontogram`):
   Permanent dentition inventory tracking across all 4 quadrants (`Q1..Q4`), third molar (wisdom teeth `#18, #28, #38, #48`) assessment, and dentition completeness percentage.
5. **DINOv3-Base Faster R-CNN Caries Detection** (`CariesDinoV3Detector`):
   High-precision dental caries detector (`dinov3b_caries/best.pt`) powered by DINOv3-Base, identifying active decay lesions and cavitations (with clinical support for deciduous `d` vs. permanent `D` lesions).
6. **Spatial Pathology-to-Tooth Binding** (`attach_faults_to_instances`):
   Spatial intersection, containment scoring, and SAM mask bonuses that link detected caries directly to specific FDI tooth instances.
7. **Arch Alignment & Crowding Analysis** (`ArchAlignmentResult`):
   Automated crowding assessment and dental midline displacement estimation.
8. **Clinical Diagnostic Report Assembly** (`generate_dental_report`):
   Automated synthesis of all findings into comprehensive clinical diagnostic imaging reports (Markdown narrative and structured JSON).
9. **Interactive Gradio Clinical Web Application** (`app_gradio.py`):
   Single-page clinical dashboard with full-width 2D diagnostics on top (default SAM 2.1 Sound vs. Caries tab) and a large 650px interactive 3D digital twin viewer directly below.
10. **3D Intraoral Surface Segmentation & Multimodal Digital Twin** (`src/dinodental/surface3d/`):
    Deep learning segmentation using AAAI-2026 **3DTeethSAM** (PEGnet + SAM 2), closed-form automated PCA canonical alignment with monotonic breadth gradients, synchronized 2D ➔ 3D pathology coloring (🔴 Red = Caries, 🟢 Green = Healthy, 🌸 Pink = Gingiva), and Unity-ready multi-object OBJ/GLB exports (`o tooth_XX`, `o gum_00`).

---

## 🏛️ Pipeline Architecture

![DinoDental Unified 2D + 3D Multimodal Clinical AI Pipeline](docs/assets/pipeline_block_diagram.png)

<details>
<summary><b>Compact Mermaid Block Diagram (Editable Source)</b></summary>

```mermaid
flowchart LR
    In2D["2D Intraoral Photo<br/>(Front / Upper / Lower)"]
    In3D["3D Intraoral Scan<br/>(.stl / .obj)"]

    subgraph P2D ["2D Clinical Diagnostics Pipeline"]
        direction LR
        VC["View Classifier<br/>(EfficientNet-B3)"] --> YOLO["YOLO26m FDI<br/>(32 / 16 / 16)"]
        YOLO --> SAM["SAM 2.1 Tiny<br/>(Tooth Masks)"]
        DINO["DINOv3-Base + LoRA<br/>(Caries Faster R-CNN)"]
        SAM & DINO --> F2D["2D Fusion & Odontogram<br/>(Mask Binding + Missing/Arch)"]
    end

    subgraph P3D ["3D Digital Twin Pipeline"]
        direction LR
        PCA["PCA Alignment & Decimation<br/>(Breadth Grad, ~30k pts)"] --> TSAM["3DTeethSAM<br/>(PEGnet + SAM 2, 7 Views)"]
        TSAM --> LIFT["3D Lift & Graph-Cut<br/>(Per-Vertex FDI + Gum)"]
        LIFT --> SYNC["2D ➔ 3D Pathology Sync<br/>(Red: Caries | Green: Sound)"]
    end

    subgraph OUT ["Unified Gradio Outputs"]
        direction TB
        O1["2D SAM Status Overlay"]
        O2["Clinical Report (MD / JSON)"]
        O3["3D Digital Twin (GLB + Unity OBJ)"]
    end

    In2D --> VC
    In2D --> DINO
    In3D --> PCA
    F2D -->|"Caries FDI IDs"| SYNC
    F2D --> O1 & O2
    SYNC --> O2 & O3
```

</details>

---

## 📁 Repository Layout

```text
DinoDental/
├── app_gradio.py                     # Interactive Gradio Clinical Web Application (HF Spaces entrypoint)
├── weights/                          # ALL model weights and checkpoints (isolated from code)
│   ├── README.md                     # Weight downloads & automatic Hugging Face caching guide
│   ├── .gitignore                    # Protects repo against multi-GB weight commits
│   ├── view_classifier/view.pt       # EfficientNet-B3 3-view auto-routing model
│   ├── yolo_views/                   # YOLO26m view checkpoints (front / lower / upper best.pt)
│   ├── sam/                          # Pretrained MobileSAM and SAM 2.1 Tiny checkpoints
│   └── dinov3_caries/                # DINOv3-Base Faster R-CNN champion weights
├── src/
│   └── dinodental/
│       ├── models/                   # Neural network architectures, segmenters & detectors
│       │   ├── README.md             # Model architectures and API reference
│       │   ├── view_classifier.py    # EfficientNet-B3 perspective classifier
│       │   ├── yolo_detector.py      # View-specific YOLO26m detectors (32 / 16 / 16 FDI)
│       │   ├── sam_segmenter.py      # Promptable MobileSAM / SAM 2.1 Tiny segmenter
│       │   ├── caries_detector.py    # DINOv3-Base Faster R-CNN Caries detector
│       │   ├── fault_encoder.py      # Spatial caries-to-tooth bounding & mask overlap
│       │   └── tooth_pipeline.py     # Unified ToothFdiPipeline (YOLO + SAM)
│       ├── odontogram/               # Permanent dentition & arch analysis
│       │   ├── arch.py               # Crowding estimation & midline deviation
│       │   └── fdi.py                # FDI tooth numbering & missing teeth analyzer
│       ├── postprocess/              # Deterministic clinical post-processing rules
│       │   └── rules.py              # Sequence swap & boundary cleanup (post_0.15_0.15_iou_off)
│       ├── report/                   # Clinical diagnostic report engine
│       │   ├── generator.py          # Clinical report narrative & Markdown assembler
│       │   └── schema.py             # Finding, ToothWithFaults, DentalReport schemas
│       ├── data/                     # Dataset adapters, YOLO converters & patient splits
│       │   ├── adapter.py            # IOP-Compass JSON and image parser
│       │   ├── converter_yolo.py     # 32 / 16 / 16 FDI class mappings & YOLO exporter
│       │   ├── manifest.py           # Dataset integrity audit
│       │   ├── rasterize.py          # Polygon to binary mask rasterizer
│       │   └── splits.py             # Patient-disjoint split generator
│       ├── evaluation/               # Hungarian matching & micro-pooled metrics
│       │   ├── matching.py           # 1-to-1 Hungarian bipartite matching
│       │   └── metrics.py            # Micro-pooled FDI-aware instance F1
│       ├── surface3d/                # 3D Dental Surface Segmentation & Digital Twin
│       │   ├── teethsam_engine.py    # 3DTeethSAM deep learning inference & PCA alignment
│       │   ├── segmenter.py          # MeshSegmenter3D end-to-end multi-object pipeline
│       │   ├── fdi_constants.py      # FDI definitions, viewpoints, and clinical palettes
│       │   ├── unity_exporter.py     # Unity grouped OBJ ('o tooth_XX') & colorized GLB
│       │   ├── projector.py          # Multi-view neural ray-casting & projection
│       │   └── graph_cuts.py         # Graph-cut global energy minimization
│       ├── utils/                    # Hugging Face sync, W&B logger, visualization
│       │   ├── hf_hub.py             # Automated HF checkpoint synchronization
│       │   ├── visualization.py      # Tilted FDI label & mask overlays
│       │   └── wandb_logger.py       # Weights & Biases telemetry streaming
│       └── pipeline.py               # DinoDentalPipeline end-to-end clinical orchestrator
├── tools/                            # Active operational & benchmarking CLI tools
│   ├── README.md                     # Tools usage and CLI quickstart guide
│   ├── benchmarks/                   # cross_validate_pipeline.py, compare_bitemark, etc.
│   ├── training/                     # train_yolo_view.py
│   ├── data_prep/                    # generate_kfold_splits.py, convert_alphadent.py, etc.
│   ├── sweeps/                       # sweep_postproc_thresholds.py
│   └── hub/                          # upload_to_hf.py
├── scripts/                          # Entrypoints & HPC execution scripts
│   └── hpc/                          # Slurm batch scripts for HPC clusters (gpu3)
├── tests/                            # Complete unit test suite (36 passing tests)
├── configs/                          # Dataset & model YAML configurations
├── docs/                             # 13 comprehensive benchmark & engineering documentation files
├── pyproject.toml                    # PEP 621 modern Python packaging configuration
└── requirements.txt                  # Python dependencies
```

---

## 📊 Empirical Benchmarks

### 1. Strict FDI-24 Benchmark vs. Bitemark / Yoonha Eo ($N=300$ Held-Out Test Images)

Both systems evaluated across **300 held-out patient images** ($N=100$ per view, patient-disjoint split) on the 24 overlapping FDI classes under strict Hungarian bipartite matching:

| View | Model Architecture | Resolution | Strict FDI-24 Mean DSC | Strict FDI-24 Median DSC | Strict FDI-24 F1 | Matched Mean DSC | Agnostic Mean DSC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Upper Occlusal** | **DinoDental (YOLO26m + SAM 2.1 Tiny)** | **1024** | **`0.9731`** | **`0.9876`** | **`0.9854`** | **`0.9852`** | **`0.9826`** |
| Upper Occlusal | Bitemark (YOLO11m-seg) | 768 | `0.8472` | `0.8853` | `0.8679` | `0.9367` | `0.9059` |
| Upper Occlusal | Bitemark (YOLO11m-seg) | 1024 | `0.8199` | `0.8137` | `0.8513` | `0.9291` | `0.8743` |
| **Lower Occlusal** | **DinoDental (YOLO26m + SAM 2.1 Tiny)** | **1024** | **`0.9576`** | **`0.9848`** | **`0.9623`** | **`0.9824`** | **`0.9695`** |
| Lower Occlusal | Bitemark (YOLO11m-seg) | 768 | `0.7739` | `0.7990` | `0.8110` | `0.9174` | `0.8617` |
| Lower Occlusal | Bitemark (YOLO11m-seg) | 1024 | `0.7782` | `0.8049` | `0.8032` | `0.9299` | `0.8668` |
| **Frontal View** | **DinoDental (YOLO26m + SAM 2.1 Tiny)** | **1024** | **`0.9244`** | **`0.9653`** | **`0.9247`** | **`0.9523`** | **`0.9535`** |
| Frontal View | Bitemark (YOLO11m-seg) | 768 | `0.6037` | `0.6328` | `0.7510` | `0.9324` | `0.6431` |
| Frontal View | Bitemark (YOLO11m-seg) | 1024 | `0.6107` | `0.6385` | `0.7523` | `0.9406` | `0.6530` |

- **Upper Occlusal**: DinoDental leads with **`0.9731`** vs. Bitemark's `0.8472` (**$+12.6\%$ absolute gain**).
- **Lower Occlusal**: DinoDental achieves **`0.9576`** vs. Bitemark's `0.7782` (**$+17.9\%$ absolute gain**).
- **Frontal View**: DinoDental achieves **`0.9244`** vs. Bitemark's `0.6107` (**$+31.4\%$ absolute gain**).

### 2. Native `1024` Test Cohort Results ($N=100$ Patients, Zero Leakage)

| View | YOLO26m Precision / Recall | YOLO26m mAP@50 / 50-95 | Raw `mobile_sam.pt` DSC Mean (Med) | Post-Proc DSC Mean (Med) | Paper Table 1 DSC Mean (Med) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Upper Occlusal** | **`0.9843`** / `0.9796` | **`0.9905`** / **`0.9771`** | **`0.9697 ± 0.059`** (`0.9865`) | `0.9695 ± 0.061` (**`0.9867`**) | `0.9830 ± 0.036` (`0.9950`) |
| **Lower Occlusal** | `0.9384` / **`0.9341`** | **`0.9506`** / **`0.9351`** | **`0.9450 ± 0.113`** (`0.9777`) | `0.9375 ± 0.121` (**`0.9778`**) | `0.9730 ± 0.060` (`0.9930`) |
| **Frontal Smile** | **`0.9147`** / `0.9058` | `0.9531` / **`0.8879`** | **`0.9111 ± 0.081`** (**`0.9361`**) | `0.9008 ± 0.094` (`0.9356`) | `0.9200 ± 0.063` (`0.9310`) |

---

## 📁 Repository Layout

```text
DinoDental/
├── docs/                             # Comprehensive benchmark & engineering documentation
│   ├── README.md                     # Master documentation index
│   ├── 01_overview_and_architecture.md
│   ├── 02_dataset_and_alphadent.md
│   ├── 03_benchmarks_and_results.md
│   ├── 04_small_object_detection.md
│   ├── 05_huggingface_and_inference_ui.md
│   ├── 06_reproduction_guide.md
│   ├── 07_tp_moe_architecture_enhancement.md
│   ├── 08_iop_compass_yolo26_fdi_benchmark.md
│   ├── 09_modular_multimodel_pipeline_and_reporting.md
│   ├── 10_yolo26m_wisdom_focal_and_mobilesam_1024_benchmark.md
│   ├── 11_sam_variants_and_dinodental_guide.md
│   ├── 12_bitemark_yoloseg_vs_dinodental_benchmark.md   # Strict FDI-24 empirical comparison
│   ├── 13_rigorous_5fold_cross_validation_benchmark.md  # 15-model 5-Fold Cross-Validation benchmark
│   └── benchmarks/
│       └── bitemark_compare_results.json               # Full JSON benchmark metrics
├── src/
│   └── dinodental/
│       ├── data/                     # Dataset adapters, YOLO converters & patient splits
│       │   ├── adapter.py            # IOP-Compass JSON and image parser
│       │   ├── converter_yolo.py     # 32 / 16 / 16 FDI class mappings & YOLO exporter
│       │   ├── manifest.py           # Dataset integrity audit
│       │   ├── rasterize.py          # Polygon to binary mask rasterizer
│       │   └── splits.py             # Patient-disjoint split generator
│       ├── evaluation/               # Hungarian matching & micro-pooled metrics
│       │   ├── matching.py           # 1-to-1 Hungarian bipartite matching
│       │   └── metrics.py            # Micro-pooled FDI-aware instance F1
│       ├── models/                   # Modular neural network wrappers
│       │   ├── caries_detector.py    # DINOv3-Base Faster R-CNN Caries detector
│       │   ├── fault_encoder.py      # Spatial caries-to-tooth instance mapper
│       │   ├── sam_segmenter.py      # Promptable SAM 2.1 Tiny / MobileSAM / SAM-HQ
│       │   ├── sam2_finetune.py      # SAM 2 fine-tuning and LoRA adapter
│       │   ├── tooth_pipeline.py     # ToothFdiPipeline (YOLO + SAM)
│       │   ├── view_classifier.py    # EfficientNet-B3 3-model auto-routing classifier
│       │   └── yolo_detector.py      # View-specific YOLO detector (front, upper, lower)
│       ├── odontogram/               # Permanent dentition & arch analysis
│       │   ├── arch.py               # Crowding estimation & midline deviation
│       │   └── fdi.py                # FDI tooth numbering & missing teeth analyzer
│       ├── postprocess/              # Deterministic clinical post-processing rules
│       │   └── rules.py              # Sequence swap & boundary cleanup (post_0.15_0.15_iou_off)
│       ├── report/                   # Clinical diagnostic report engine
│       │   ├── generator.py          # Clinical report narrative & Markdown assembler
│       │   └── schema.py             # Finding, ToothWithFaults, DentalReport schemas
│       ├── utils/                    # Hugging Face sync, W&B logger, visualization
│       │   ├── drive_downloader.py   # Dataset acquisition utility
│       │   ├── hf_hub.py             # Automated HF checkpoint synchronization
│       │   ├── visualization.py      # Tilted FDI label & mask overlays
│       │   └── wandb_logger.py       # Weights & Biases telemetry streaming
│       └── pipeline.py               # DinoDentalPipeline end-to-end orchestrator
├── tests/                            # Complete unit test suite (47 passing tests)
│   ├── test_adapter.py
│   ├── test_converter.py
│   ├── test_gradio_integration.py    # Gradio UI & view auto-routing integration test
│   ├── test_hf_sync.py
│   ├── test_matching_metrics.py
│   ├── test_modular_pipeline.py      # End-to-end multi-view & caries pipeline test
│   ├── test_odontogram_report.py     # FDI, missing teeth, and report engine test
│   ├── test_pipeline.py
│   ├── test_roi_fault.py
│   ├── test_sam2_finetune.py         # SAM 2 LoRA fine-tuning unit tests
│   └── test_view_models.py           # 32 / 16 / 16 FDI mapping & SAM test
├── app_gradio.py                     # Interactive Gradio Clinical Web Application
└── scripts/hpc/
    ├── run_gradio.slurm              # HPC launch script for Gradio Web App
    └── compare_bitemark.slurm        # HPC replication script for Bitemark benchmark
```

---

## ⚡ Quickstart

### 1. Installation

```bash
git clone https://github.com/YourUsername/DinoDental.git
cd DinoDental
pip install -r dinov3_environment_requirements.txt
pip install -e .
```

### 2. Launch Interactive Gradio Web Application

```bash
# Run locally (CPU or CUDA)
python app_gradio.py --device cuda:0 --server-port 7860

# Or submit as a Slurm job on HPC cluster
sbatch scripts/hpc/run_gradio.slurm
```

The Gradio web application provides:
- **⚡ Auto-Detect (View Classifier)**: Automatically classifies the photographic perspective and routes to the specialized model.
- **Side-by-Side Visualizations**: Segmented tooth masks, YOLO detection boxes, DINOv3 caries lesions.
- **Interactive Odontogram**: Missing teeth identification and quadrant status breakdown.
- **Downloadable Clinical Report**: Full clinical narrative in Markdown and structured JSON.

### 3. Programmatic End-to-End Diagnostic Inference

```python
from dinodental import DinoDentalPipeline, DentalCaseInput

# Initialize pipeline with view-specific weights, SAM 2.1 Tiny, and DINOv3 Caries
pipeline = DinoDentalPipeline.build_with_view_weights(
    device="cuda:0",
    yolo_conf=0.15,
    caries_score_thr=0.25,
)

# Run full diagnosis on a single photograph (with automatic view classification)
output = pipeline.run_image(
    image="data/sample_intraoral.png",
    view_label="auto",  # Automatically classifies front, upper, or lower
    case_id="PATIENT_0103",
)

# Access clinical diagnostic report
print(output.report.full_text)
```

### 4. Sample Clinical Diagnostic Report

```markdown
# Dental Diagnostic Imaging & Odontogram Report

**Case / Patient ID:** `PATIENT_0103`  
**Views Evaluated:** `lower`  
**Completeness:** 14/16 Mandibular Teeth (87.5%)  

---

## 1. Dentition Status & Odontogram

- **Present Teeth (14):** #47, #46, #44, #43, #42, #41, #31, #32, #33, #34, #35, #36, #37, #38
- **Missing Teeth (2):** #48, #45
- **Third Molars (Wisdom Teeth):** #48: Absent, #38: Present

### Quadrant Breakdown
- **Mandibular Left (Q3):** Present: [#31, #32, #33, #34, #35, #36, #37, #38] | Missing: []
- **Mandibular Right (Q4):** Present: [#41, #42, #43, #44, #46, #47] | Missing: [#48, #45]

---

## 2. Tooth-by-Tooth Pathology Findings (DINOv3)

| FDI | Anatomical Name | Detected Pathology | Severity | Highest Confidence |
|:---:|:---|:---|:---:|:---:|
| **#46** | Mandibular Right First Molar (FDI #46) | • **Dental Caries** (88.4%) | Detected | 88.4% |
| **#36** | Mandibular Left First Molar (FDI #36)  | • **Dental Caries** (79.2%) | Detected | 79.2% |

---

## 3. Arch Alignment & Occlusion

- **Mandibular Arch Crowding:** `None`
- **Dental Midline Status:** `Centered` (displacement: `0.0 mm`)

---

## 4. Clinical Impressions & Recommendations

1. **Restorative Intervention:** Active dental caries identified on #46, #36. Recommend radiographic bitewing confirmation and restorative intervention.
2. **Missing Tooth Assessment:** #45 is absent. Evaluate for prior extraction or congenitally missing tooth.
```

---

## 🔬 Rigorous 5-Fold Cross-Validation Benchmark (1,000 Patients)

To definitively demonstrate generalizability and rule out split bias, DinoDental underwent complete patient-disjoint **5-Fold Cross-Validation ($K=5$)** across all 1,000 IOP-Compass patients on compute node `gpu3` (NVIDIA A100 GPU):
- **100 Patients Held Out** strictly as an unseen blind test set across all folds (`Patient_3` through `Patient_990`).
- **900 Patients Partitioned** into 5 disjoint folds (720 train / 180 val per fold).
- **15 Independent YOLO26m Models** trained from scratch with `WisdomWeightedFocalBCE`.
- **Zero-Shot Frozen MobileSAM** (`mobile_sam.pt`, no gradient updates) evaluated on 4,200 full-resolution images.

| Intraoral View | SegmentAnyTooth Paper Mean DSC | Paper Median (IQR) | DinoDental Val Mean DSC (5-Fold $\mu \pm \sigma$) | DinoDental Blind Test Mean DSC (100 Patients) | DinoDental Test Median DSC (IQR) | Detection mAP@50 | Detection mAP@50-95 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Upper (Maxillary)** | $0.983 \pm 0.036$ | $0.995$ ($0.004$) | **$0.9631 \pm 0.0067$** | **$0.9715 \pm 0.0013$** | **$0.9864$** ($0.0064$) | **$0.9862 \pm 0.0042$** | **$0.9737 \pm 0.0051$** |
| **Lower (Mandibular)** | $0.973 \pm 0.060$ | $0.993$ ($0.007$) | **$0.9483 \pm 0.0073$** | **$0.9486 \pm 0.0014$** | **$0.9808$** ($0.0194$) | **$0.9619 \pm 0.0017$** | **$0.9437 \pm 0.0037$** |
| **Front (Frontal)** | $0.920 \pm 0.063$ | $0.931$ ($0.073$) | **$0.9137 \pm 0.0032$** | **$0.9158 \pm 0.0027$** | **$0.9457$** ($0.0769$) | **$0.9061 \pm 0.0196$** | **$0.8404 \pm 0.0133$** |

*See [`docs/13_rigorous_5fold_cross_validation_benchmark.md`](docs/13_rigorous_5fold_cross_validation_benchmark.md) for full per-fold tables, third molar breakdowns, and reproduction commands.*

---

## 🧪 Testing

Run the automated test suite (47 tests):

```bash
python -m unittest discover tests -v
```

All 47 tests verify:
- View-specific FDI class mappings (32 front, 16 upper, 16 lower)
- EfficientNet-B3 3-model auto-routing classifier
- SAM 2.1 Tiny instance segmentation and LoRA fine-tuning
- DINOv3-Base caries detector checkpoint resolution and classification
- Spatial mask-aware caries-to-tooth instance binding
- Hungarian bipartite matching and micro-pooled metrics
- Odontogram quadrant breakdown and missing teeth identification
- Gradio interface components and end-to-end pipeline execution
