# 🦷 DinoDental: Multi-Model Dental AI & Clinical Diagnostic Report Engine

[![Unit Tests](https://img.shields.io/badge/Unit%20Tests-36%20Passing-brightgreen.svg)]()
[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-blue.svg)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-orange.svg)]()
[![HuggingFace](https://img.shields.io/badge/%F0%9F%A4%97%20Hub-DinoDental-yellow.svg)](https://huggingface.co/ahmedbassuni61/DinoDental)

A clinical-grade, modular deep learning pipeline for multi-view intraoral photographs (IOPs), sub-millimeter tooth segmentation, dental caries detection, and automated clinical diagnostic report generation.

Inspired by the Bite2Text benchmark (Yoonha Eo et al.), **DinoDental** decouples dental image understanding into specialized modular networks:

1. **Unified 32-Class MoLoRA Tooth Detection (Champion Pipeline)** (`YoloToothDetector`):
   A single unified 32-class YOLO26m model augmented with Mixture-of-LoRA (MoLoRA) low-rank expert adapters and dynamic top-2 spatial routing. **Retires the external view classifier (`view.pt`)**, eliminating the 30% frontal misclassification error and achieving an all-time high **`94.62%` Overall Mean DSC** (+8.66% absolute clinical gain vs. real-world disjoint pipeline). Ingests any intraoral photograph directly across all 32 permanent FDI tooth classes (`18..11, 21..28, 48..41, 31..38`) with sequence-aware post-processing (`post_0.15_0.15_iou_off`) to prevent bilateral quadrant inversion.
2. **Sub-Millimeter Tooth Instance Segmentation** (`SamToothSegmenter`):
   Promptable Segment Anything Model (MobileSAM `mobile_sam.pt` / SAM 2.1 Tiny `sam2.1_t.pt`) guided by YOLO bounding boxes to isolate marginal boundaries of each individual tooth at native $1024 \times 1024$ resolution.
3. **Odontogram & Missing Teeth Analysis** (`analyze_odontogram`):
   Permanent dentition inventory tracking across all 4 quadrants (`Q1..Q4`), third molar (wisdom teeth `#18, #28, #38, #48`) assessment, and dentition completeness percentage.
4. **DINOv3-Base Faster R-CNN Caries Detection** (`CariesDinoV3Detector`):
   High-precision dental caries detector (`dinov3b_caries/best.pt`) powered by DINOv3-Base, identifying active decay lesions and cavitations (with clinical support for deciduous `d` vs. permanent `D` lesions).
5. **Spatial Pathology-to-Tooth Binding** (`attach_faults_to_instances`):
   Spatial intersection, containment scoring, and SAM mask bonuses that link detected caries directly to specific FDI tooth instances.
6. **Arch Alignment & Crowding Analysis** (`ArchAlignmentResult`):
   Automated crowding assessment and dental midline displacement estimation.
7. **Clinical Diagnostic Report Assembly** (`generate_dental_report`):
   Automated synthesis of all findings into comprehensive clinical diagnostic imaging reports (Markdown narrative and structured JSON).
8. **Interactive Gradio Clinical Web Application** (`app_gradio.py`):
   Single-page clinical dashboard with direct unified 32-class MoLoRA inference (no manual view selection required), full-width 2D diagnostics on top, and an interactive 3D digital twin viewer directly below.
9. **3D Intraoral Surface Segmentation & Multimodal Digital Twin** (`src/dinodental/surface3d/`):
   Deep learning segmentation using AAAI-2026 **3DTeethSAM** (PEGnet + SAM 2), closed-form automated PCA canonical alignment with monotonic breadth gradients, synchronized 2D ➔ 3D pathology coloring (🔴 Red = Caries, 🟢 Green = Healthy, 🌸 Pink = Gingiva), and Unity-ready multi-object OBJ/GLB exports (`o tooth_XX`, `o gum_00`).

---

## 🏛️ Pipeline Architecture

![DinoDental Unified 2D + 3D Multimodal Clinical AI Pipeline](docs/assets/pipeline_block_diagram.png)

### 🧬 Unified 32-Class Multi-View MoLoRA Architecture
![Unified 32-Class Multi-View MoLoRA Pipeline Architecture](docs/assets/unified_molora_architecture_diagram.png)

<details>
<summary><b>Compact Mermaid Block Diagram (Editable Source)</b></summary>

```mermaid
flowchart LR
    In2D["2D Intraoral Photo<br/>(Any View: Front / Upper / Lower)"]
    In3D["3D Intraoral Scan<br/>(.stl / .obj)"]

    subgraph P2D ["2D Clinical Diagnostics Pipeline (Champion MoLoRA)"]
        direction LR
        YOLO["Unified 32-Class YOLO26m MoLoRA<br/>(Top-2 Dynamic Spatial Routing, 94.62% DSC)"]
        YOLO --> SAM["MobileSAM / SAM 2.1 Tiny<br/>(Tooth Masks @ 1024x1024)"]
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

    In2D --> YOLO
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
│   ├── molora/best.pt                # Champion Unified 32-Class YOLO26m MoLoRA detector (94.62% DSC)
│   ├── view_classifier/view.pt       # (Legacy/Retired) EfficientNet-B3 3-view auto-routing model
│   ├── yolo_views/                   # (Disjoint Baseline) YOLO26m view checkpoints (front / lower / upper)
│   ├── sam/                          # Pretrained MobileSAM and SAM 2.1 Tiny checkpoints
│   └── dinov3_caries/                # DINOv3-Base Faster R-CNN champion weights
├── src/
│   └── dinodental/
│       ├── models/                   # Neural network architectures, segmenters & detectors
│       │   ├── README.md             # Model architectures and API reference
│       │   ├── moe/                  # Minimal YOLO-Master MoE modules (routers, experts, modules, loss)
│       │   ├── yolo_detector.py      # Unified 32-Class MoLoRA & YOLO26m detector
│       │   ├── view_classifier.py    # (Legacy/Retired) EfficientNet-B3 perspective classifier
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

### 1. Champion Benchmark: Unified MoLoRA vs. Disjoint `view.pt` Pipeline ($N=300$ Held-Out Test Patients)

Rigorous evaluation across **300 held-out patient images** ($N=100$ Lower, $N=100$ Upper, $N=100$ Front) with MobileSAM at $1024 \times 1024$:

| Intraoral View | Baseline Disjoint (Oracle Routing) PostProc Mean DSC | Production Disjoint (`view.pt` Routing) PostProc Mean DSC | **Champion Unified MoLoRA (Stage 2 Unfrozen)** | Net Gain vs. Real-World `view.pt` Pipeline |
| :--- | :---: | :---: | :---: | :---: |
| **Lower Occlusal** ($N=100$) | `0.9484` | `0.9446` | **`0.9474`** | <font color="#2ea043">**+0.28%**</font> |
| **Upper Occlusal** ($N=100$) | `0.9678` | `0.9678` | **`0.9715`** | <font color="#2ea043">**+0.37%**</font> |
| **Frontal View** ($N=100$) | `0.9175` | `0.6665` (30% misclassification cascade) | **`0.9196`** | <font color="#2ea043">**+25.31% (Massive Breakthrough)**</font> |
| **OVERALL MEAN DSC** ($N=300$) | `0.9446` | `0.8596` | **`0.9462` (All-Time Champion)** | <font color="#2ea043">**+8.66% Absolute Clinical Gain**</font> |

> **Key Clinical Finding**: The retired `view.pt` classifier suffered a 30% error rate on Frontal photographs (routing them to Lower or Upper 16-class models, missing all opposite-arch teeth and crashing DSC to 0.6665). The **Unified 32-class MoLoRA detector** completely eliminates external routing errors, predicting all 32 FDI teeth directly for any dental image and establishing the new champion mark at **`94.62%` DSC**.

### 2. Strict FDI-24 Benchmark vs. Bitemark / Yoonha Eo ($N=300$ Held-Out Test Images)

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

### 3. Native `1024` Test Cohort Results ($N=100$ Patients, Zero Leakage)

| View | YOLO26m Precision / Recall | YOLO26m mAP@50 / 50-95 | Raw `mobile_sam.pt` DSC Mean (Med) | Post-Proc DSC Mean (Med) | Paper Table 1 DSC Mean (Med) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Upper Occlusal** | **`0.9843`** / `0.9796` | **`0.9905`** / **`0.9771`** | **`0.9697 ± 0.059`** (`0.9865`) | `0.9695 ± 0.061` (**`0.9867`**) | `0.9830 ± 0.036` (`0.9950`) |
| **Lower Occlusal** | `0.9384` / **`0.9341`** | **`0.9506`** / **`0.9351`** | **`0.9450 ± 0.113`** (`0.9777`) | `0.9375 ± 0.121` (**`0.9778`**) | `0.9730 ± 0.060` (`0.9930`) |
| **Frontal Smile** | **`0.9147`** / `0.9058` | `0.9531` / **`0.8879`** | **`0.9111 ± 0.081`** (**`0.9361`**) | `0.9008 ± 0.094` (`0.9356`) | `0.9200 ± 0.063` (`0.9310`) |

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
- **🎯 Unified 32-Class MoLoRA Inference**: Automatically processes any intraoral perspective (front, upper, lower) without requiring manual view selection or an external view classifier.
- **Side-by-Side Visualizations**: Segmented tooth masks, YOLO detection boxes, DINOv3 caries lesions.
- **Interactive Odontogram**: Missing teeth identification and quadrant status breakdown.
- **Downloadable Clinical Report**: Full clinical narrative in Markdown and structured JSON.

### 3. Programmatic End-to-End Diagnostic Inference

```python
from dinodental import DinoDentalPipeline

# Initialize pipeline with champion Unified 32-Class MoLoRA detector, MobileSAM, and DINOv3 Caries
pipeline = DinoDentalPipeline.build_with_molora(
    device="cuda:0",
    yolo_conf=0.15,
    caries_score_thr=0.25,
)

# Run full diagnosis on any intraoral photograph (direct 32-class inference)
output = pipeline.run_image(
    image="data/sample_intraoral.png",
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
