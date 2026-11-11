# 🦷 DinoDental: Modular Multi-Model Dental AI & Clinical Diagnostic Report Engine

[![Unit Tests](https://img.shields.io/badge/Unit%20Tests-28%20Passing-brightgreen.svg)]()
[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-blue.svg)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-orange.svg)]()
[![HuggingFace](https://img.shields.io/badge/%F0%9F%A4%97%20Hub-DinoDental-yellow.svg)](https://huggingface.co/ahmedbassuni61/DinoDental)

A clinical-grade, modular deep learning pipeline for multi-view intraoral photographs (IOPs) and dental diagnostics. Inspired by the Bite2Text benchmark (Yoonha Eo et al.), **DinoDental** decouples dental image understanding into specialized modular networks:

1. **View-Specific Tooth FDI Detection**: Ultralytics YOLO trained on view-specific FDI taxonomies:
   - **Frontal View**: 32 FDI classes (full permanent dentition)
   - **Upper Occlusal View**: 16 maxillary FDI classes (`18..11, 21..28`)
   - **Lower Occlusal View**: 16 mandibular FDI classes (`48..41, 31..38`)
2. **Sub-Millimeter Tooth Segmentation**: Promptable Segment Anything Model (SAM / MobileSAM / SAM-HQ) guided by YOLO bounding boxes.
3. **Odontogram & Missing Teeth Analysis**: Automatic permanent dentition inventory tracking across all 4 quadrants (`Q1..Q4`) and third molar eruption assessment.
4. **DINOv2 Per-Tooth Fault Classification**: Vision Transformer (ViT-S/14, ViT-B/14, ViT-L/14) classifying pathologies directly on cropped tooth instances:
   - `caries`: Active dental decay and cavitation
   - `restoration`: Composite resin and amalgam fillings
   - `crown`: Full-coverage prosthetic crowns
   - `abrasion`: Enamel wear, abfraction, and attrition
   - `calculus`: Supragingival and subgingival tartar
   - `fracture`: Enamel and tooth structure cracks
5. **Arch Alignment & Crowding Analysis**: Rule-based crowding estimation and midline displacement assessment.
6. **Clinical Diagnostic Report Assembly**: Automated synthesis of findings into comprehensive diagnostic imaging reports (Markdown, narrative text, and structured JSON).

---

## 🏛️ Pipeline Architecture

```mermaid
flowchart TD
    A["Intraoral Photographs (Front, Upper, Lower)"] --> B["View-Specific YOLO Detectors<br/>Front: 32 FDI | Upper: 16 FDI | Lower: 16 FDI"]
    B --> C["Promptable SAM Segmenter<br/>Sub-Millimeter Tooth Masks"]
    C --> D["Odontogram Analyzer<br/>Quadrant Breakdown & Missing Teeth"]
    C --> E["DINOv2 Vision Transformer<br/>Direct Tooth Crop Classification"]
    D --> F["attach_faults_to_instances()<br/>Bind Pathologies to FDI Tooth Instances"]
    E --> F
    F --> G["DentalReportGenerator<br/>Comprehensive Clinical Diagnostic Report"]
    Arch["Arch Alignment & Crowding Analyzer"] --> G
```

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
│   └── 11_sam_variants_and_dinodental_guide.md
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
│       │   ├── fault_encoder.py      # DINOv2 backbone & multi-label fault classifier
│       │   ├── sam_segmenter.py      # Promptable SAM / MobileSAM / SAM-HQ
│       │   ├── tooth_pipeline.py     # ToothFdiPipeline (YOLO + SAM)
│       │   ├── view_classifier.py    # Multi-view classifier & Hungarian routing
│       │   └── yolo_detector.py      # View-specific YOLO detector (front, upper, lower)
│       ├── odontogram/               # Permanent dentition & arch analysis
│       │   ├── arch.py               # Crowding estimation & midline deviation
│       │   └── fdi.py                # FDI tooth numbering & missing teeth analyzer
│       ├── postprocess/              # Deterministic clinical post-processing rules
│       │   └── rules.py              # Spatial overlap resolution & boundary cleanup
│       ├── report/                   # Clinical diagnostic report engine
│       │   ├── generator.py          # Clinical report narrative & Markdown assembler
│       │   └── schema.py             # Finding, ToothWithFaults, DentalReport schemas
│       ├── utils/                    # Hugging Face sync, W&B logger, visualization
│       │   ├── drive_downloader.py   # Dataset acquisition utility
│       │   ├── hf_hub.py             # Automated HF checkpoint synchronization
│       │   ├── visualization.py      # 45-degree tilted FDI label & mask overlays
│       │   └── wandb_logger.py       # Weights & Biases telemetry streaming
│       └── pipeline.py               # DinoDentalPipeline end-to-end orchestrator
├── tests/                            # Complete unit test suite (28 passing tests)
│   ├── test_adapter.py
│   ├── test_converter.py
│   ├── test_hf_sync.py
│   ├── test_matching_metrics.py
│   ├── test_modular_pipeline.py      # End-to-end multi-view & fault pipeline test
│   ├── test_odontogram_report.py     # FDI, missing teeth, and report engine test
│   ├── test_pipeline.py
│   ├── test_roi_fault.py             # DINOv2 fault classification test
│   └── test_view_models.py           # 32 / 16 / 16 FDI mapping & SAM test
└── yolo-sam2.ipynb                   # Turnkey distributed Kaggle training notebook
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

### 2. End-to-End Diagnostic Inference

```python
from dinodental import DinoDentalPipeline, DentalCaseInput

# Initialize pipeline with view-specific trained weights and DINOv2
pipeline = DinoDentalPipeline.build_with_view_weights(
    view_weights={
        "front": "weights/best_front.pt",   # 32 FDI classes
        "upper": "weights/best_upper.pt",   # 16 FDI classes
        "lower": "weights/best_lower.pt",   # 16 FDI classes
    },
    sam_weights="sam_b.pt",
    dinov2_backbone="dinov2_vits14",
    fault_threshold=0.50,
)

# Run full diagnosis on a multi-view case
case_input = DentalCaseInput(
    case_id="PATIENT_0042",
    images={
        "front": "data/patient_0042_front.png",
        "upper": "data/patient_0042_upper.png",
        "lower": "data/patient_0042_lower.png",
    },
)

output = pipeline.run_case(case_input)

# View clinical diagnostic report
print(output.report.full_text)
```

### 3. Sample Clinical Diagnostic Report

```markdown
# Dental Diagnostic Imaging & Odontogram Report

**Case / Patient ID:** `PATIENT_0042`  
**Views Evaluated:** `front`, `upper`, `lower`  
**Completeness:** 28/32 Permanent Teeth (87.5%)  

---

## 1. Dentition Status & Odontogram

- **Present Permanent Teeth (28):** #17, #16, #15, #14, #13, #12, #11, #21, #22, #23, #24, #25, #26, #27, #37, #36, #35, #34, #33, #32, #31, #41, #42, #43, #44, #45, #46, #47
- **Missing Teeth (4):** #18, #28, #38, #48
- **Third Molars (Wisdom Teeth):** #18: Absent, #28: Absent, #38: Absent, #48: Absent

### Quadrant Breakdown
- **Maxillary Right (Q1):** Present: [#17, #16, #15, #14, #13, #12, #11] | Missing: [#18]
- **Maxillary Left (Q2):** Present: [#21, #22, #23, #24, #25, #26, #27] | Missing: [#28]
- **Mandibular Left (Q3):** Present: [#31, #32, #33, #34, #35, #36, #37] | Missing: [#38]
- **Mandibular Right (Q4):** Present: [#41, #42, #43, #44, #45, #46, #47] | Missing: [#48]

---

## 2. Tooth-by-Tooth Pathology Findings (DINOv2)

| FDI | Anatomical Name | Detected Fault(s) | Severity | Highest Confidence |
|:---:|:---|:---|:---:|:---:|
| **#16** | Maxillary Right First Molar (FDI #16) | • **Caries** (92.4%)<br>• **Restoration** (86.1%) | Severe<br>Moderate | 92.4% |
| **#41** | Mandibular Right Central Incisor (FDI #41) | • **Calculus** (74.2%) | Moderate | 74.2% |

---

## 3. Arch Alignment & Occlusion

- **Maxillary Arch Crowding:** `Mild`
- **Mandibular Arch Crowding:** `None`
- **Dental Midline Status:** `Centered` (displacement: `0.0 mm`)

---

## 4. Clinical Impressions & Recommendations

1. **Restorative Intervention:** Dental caries identified on #16. Recommend clinical radiographic bitewing confirmation and appropriate restorative treatment.
2. **Periodontal Maintenance:** Supragingival/subgingival calculus observed on #41. Recommend scaling and prophylaxis.
```

---

## 🔬 Clinical Dual-Model Diagnostics & Odontogram UI

DinoDental features an interactive, end-to-end clinical diagnostic cell for Kaggle and Jupyter notebooks. It brings together **YOLO FDI Tooth Localization**, **DINOv3-Base Caries Detection**, **SAM-B Instance Status Segmentation**, and the **Automated Odontogram Report Generator**.

### 1. Mandibular Arch Diagnosis (Missing Tooth #45 Detected)

![Mandibular Arch Clinical Diagnosis](docs/assets/clinical_diagnostics_lower_arch.png)

- **Perspective Routing**: Specialized Mandibular Model (`yolo26m_views/lower`)
- **Missing Tooth Identification**: Correctly diagnoses **Missing Tooth #45** (Second Premolar) on Quadrant 4.
- **Pathology Segmentation**:
  - Teeth `#38`, `#37`, `#36`, `#46`, `#47`, `#48` highlighted in **RED** (Active Caries).
  - Intact tooth `#35` preserved as **GREEN** (Sound) via dominant host mask matching.

---

### 2. Maxillary Arch Diagnosis (100% Upper Dentition Completeness)

![Maxillary Arch Clinical Diagnosis](docs/assets/clinical_diagnostics_upper_arch.png)

- **Perspective Routing**: Specialized Maxillary Model (`yolo26m_views/upper`)
- **Dentition Completeness**: Full 16/16 maxillary teeth present (**100.0%**), third molars `#18` and `#28` erupted.
- **Pathology Segmentation**: Molar/premolar lesions segmented in **RED**, healthy anterior incisors in **GREEN**.

---

## 🧪 Testing

Run the full automated test suite (28 tests):

```bash
python -m unittest discover tests -v
```

All 28 tests verify coordinate conversion, FDI numbering, multi-view splitting, Hungarian matching, DINOv2 fault classification, and end-to-end report assembly.

---

## 📖 Complete Documentation

Detailed technical documentation and empirical benchmark analyses are available in **[`docs/`](docs/README.md)**:

- **[01. Overview & Architecture](docs/01_overview_and_architecture.md)**
- **[02. AlphaDent Dataset & Preprocessing](docs/02_dataset_and_alphadent.md)**
- **[03. Benchmarks & Results (9-Class vs. 4-Class)](docs/03_benchmarks_and_results.md)**
- **[04. Small Object Detection Analysis](docs/04_small_object_detection.md)**
- **[05. Hugging Face Hub Integration & UI](docs/05_huggingface_and_inference_ui.md)**
- **[06. Step-by-Step Reproduction Guide](docs/06_reproduction_guide.md)**
- **[07. TP-MoE & ConvSwiGLU Architecture](docs/07_tp_moe_architecture_enhancement.md)**
- **[08. IOP-Compass YOLO26 32-Class FDI Benchmark](docs/08_iop_compass_yolo26_fdi_benchmark.md)**
- **[09. Modular Multi-Model Pipeline & Reporting](docs/09_modular_multimodel_pipeline_and_reporting.md)**
- **[10. View-Specific YOLO26m (Wisdom Focal Loss) & Native 1024 MobileSAM](docs/10_yolo26m_wisdom_focal_and_mobilesam_1024_benchmark.md)**
- **[11. SAM Variants & DinoDental Guide](docs/11_sam_variants_and_dinodental_guide.md)**

### Latest Native `1024` Test Cohort Results (`N=100` Patients, Zero Leakage)

| View | YOLO26m Precision / Recall | YOLO26m mAP@50 / 50-95 | Raw `mobile_sam.pt` DSC Mean (Med) | Post-Proc DSC Mean (Med) | Paper Table 1 DSC Mean (Med) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Upper Occlusal** | **`0.9843`** / `0.9796` | **`0.9905`** / **`0.9771`** | **`0.9697 ± 0.059`** (`0.9865`) | `0.9695 ± 0.061` (**`0.9867`**) | `0.9830 ± 0.036` (`0.9950`) |
| **Lower Occlusal** | `0.9384` / **`0.9341`** | **`0.9506`** / **`0.9351`** | **`0.9450 ± 0.113`** (`0.9777`) | `0.9375 ± 0.121` (**`0.9778`**) | `0.9730 ± 0.060` (`0.9930`) |
| **Frontal Smile** | **`0.9147`** / `0.9058` | `0.9531` / **`0.8879`** | **`0.9111 ± 0.081`** (**`0.9361`**) | `0.9008 ± 0.094` (`0.9356`) | `0.9200 ± 0.063` (`0.9310`) |
