<div align="center">

# 🦷 Dental AI 3D Simulator (DinoDental)

**End-to-end 2D intraoral diagnostics, caries detection, and 3-layer 3D dental digital twin simulator.**

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-3776AB?logo=python&logoColor=white)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)]()
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Weights-Dental--AI--3D--Simulator-FFD21E)](https://huggingface.co/ahmedbassuni61/Dental-AI-3D-Simulator)
[![Mean DSC](https://img.shields.io/badge/Unified%20MoLoRA-94.62%25%20DSC-10B981)]()
[![GitHub](https://img.shields.io/badge/GitHub-Dental--AI--3D--Simulator-181717?logo=github)](https://github.com/ahmedbassuni61/Dental-AI-3D-Simulator)

[Showcase](#-visual-showcase) · [Architecture](#-architecture) · [Results](#-results) · [Quickstart](#-quickstart) · [Project Structure](#-project-structure)

</div>

---

## ✨ What It Does

**Dental AI 3D Simulator** turns standard 2D intraoral photos and 3D intraoral scans (`.stl` / `.obj`) into an interactive clinical report and a 3-layer 3D dental digital twin inside a single Gradio dashboard.

| 2D Clinical Diagnostics | 3D Digital Twin Simulator |
| :--- | :--- |
| **Unified 32-Class MoLoRA Detector** — identifies all 32 FDI teeth directly from any angle (front, upper, lower) with no view classifier (`94.62%` DSC). | **3DTeethSAM Segmentation** — segments patient `.stl`/`.obj` arches into individual FDI crowns and gingiva. |
| **MobileSAM Masks** — box-prompted per-tooth instance boundaries at `1024 × 1024`. | **3DTeethLand Landmarks** — predicts 6-class 3D tooth landmarks directly on every patient scan for 6-DoF alignment. |
| **DINOv3-Base Caries Detector** — detects active decay/cavitations and binds lesions directly to FDI tooth masks. | **3-Layer ToothFairy3 Fusion** — fuses patient crowns with smooth roots, dentin, and pulp canals via Taubin-faired fitting. |
| **Odontogram & Clinical Report** — tracks missing teeth, wisdom teeth, arch alignment, and exports Markdown/JSON reports. | **2D → 3D Pathology Sync & Export** — colors carious vs. healthy teeth on the 3D twin and exports interactive GLB & Unity-ready OBJ. |

---

## 🖼️ Visual Showcase

### 2D Intraoral Diagnostics & Odontogram
Automatic 32-class FDI numbering, DINOv3 caries detection, MobileSAM status masks (🟢 Sound / 🔴 Caries), and structured clinical reporting from a single photo:

![2D Clinical Diagnostics — Upper Arch](docs/assets/clinical_diagnostics_upper_arch.png)

<details>
<summary><b>View Lower Arch 2D Diagnostics Example</b></summary>
<br/>

![2D Clinical Diagnostics — Lower Arch](docs/assets/clinical_diagnostics_lower_arch.png)

</details>

### 3D Digital Twin & 3-Layer Anatomy (Enamel · Dentin · Pulp)
From raw intraoral surface scan to FDI-labeled crowns, 6-class 3D landmarks, and full 3-layer root/dentin/pulp reconstruction:

![3D Digital Twin Showcase](docs/assets/digital_twin_3d_showcase.png)

---

## 🏛️ Architecture

![Unified 2D Clinical Diagnostics & 3D Digital Twin Pipeline](docs/assets/pipeline_block_diagram.png)

<details>
<summary><b>Editable Mermaid Diagram</b></summary>

```mermaid
flowchart LR
    In2D["2D Intraoral Photo<br/>(Front / Upper / Lower)"]
    In3D["3D Intraoral Scan<br/>(.stl / .obj)"]

    subgraph P2D ["2D Clinical Pipeline"]
        YOLO["YOLO26m MoLoRA<br/>(Unified 32-Class FDI)"] --> SAM["MobileSAM<br/>(1024×1024 Masks)"]
        DINO["DINOv3-Base + LoRA<br/>(Caries Faster R-CNN)"]
        SAM & DINO --> F2D["2D Fusion & Odontogram"]
    end

    subgraph P3D ["3D Digital Twin Pipeline"]
        TSAM["3DTeethSAM<br/>(FDI Crowns & Gum)"] --> LM["3DTeethLand<br/>(6-Class Landmarks)"]
        LM --> FUSE["ToothFairy3 3-Layer Fusion<br/>(Roots + Dentin + Pulp)"]
        FUSE --> SYNC["2D → 3D Pathology Sync"]
    end

    In2D --> YOLO & DINO
    In3D --> TSAM
    F2D -->|"Caries FDI IDs"| SYNC
    F2D --> OUT1["2D Overlay & Clinical Report"]
    SYNC --> OUT2["Interactive X-Ray GLB & Unity OBJ"]
```

</details>

---

## 📊 Results

Evaluated on **300 held-out test images** (`N=100` Upper, `N=100` Lower, `N=100` Frontal) and **5-fold patient-disjoint cross-validation** across 1,000 patients (`900` train/val + `100` blind test). The unified 32-class MoLoRA detector reaches **`94.62%` Overall Mean DSC** across all views without requiring an external view classifier.

![DinoDental Evaluation Results](docs/assets/evaluation_results.png)

| Intraoral View (`N=100` each) | Unified MoLoRA Mean DSC | Test Median DSC | 5-Fold Val Mean DSC | Detection mAP@50 | Detection mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Upper Occlusal** | **`97.15%`** | `98.64%` | `96.31% ± 0.67%` | `98.62%` | `97.37%` |
| **Lower Occlusal** | **`94.74%`** | `98.08%` | `94.83% ± 0.73%` | `96.19%` | `94.37%` |
| **Frontal View** | **`91.96%`** | `94.57%` | `91.37% ± 0.32%` | `90.61%` | `84.04%` |
| **Overall (`N=300`)** | **`94.62%`** | **`97.10%`** | **`94.17%`** | **`95.14%`** | **`91.93%`** |

<details>
<summary><b>Training Progression Curves & Full Cross-Validation Details</b></summary>
<br/>

![Training Progression Curves](docs/assets/training_progression_curves.png)

Full per-fold breakdown and reproduction commands: [`docs/13_rigorous_5fold_cross_validation_benchmark.md`](docs/13_rigorous_5fold_cross_validation_benchmark.md).

</details>

---

## ⚡ Quickstart

### 1. Install

```bash
git clone https://github.com/ahmedbassuni61/Dental-AI-3D-Simulator.git
cd Dental-AI-3D-Simulator
pip install -r dinov3_environment_requirements.txt
pip install -e .
```

> Model checkpoints download automatically from [Hugging Face (`ahmedbassuni61/Dental-AI-3D-Simulator`)](https://huggingface.co/ahmedbassuni61/Dental-AI-3D-Simulator) on first run. See [`weights/README.md`](weights/README.md) for manual setup.

### 2. Launch the Gradio Simulator

```bash
# Local GPU or CPU
python app_gradio.py --device cuda:0 --server-port 7860

# HPC Slurm cluster
sbatch scripts/hpc/run_gradio.slurm
```

### 3. Run from Python

```python
from dinodental import DinoDentalPipeline

pipeline = DinoDentalPipeline.build_with_molora(
    device="cuda:0",
    yolo_conf=0.15,
    caries_score_thr=0.25,
)

output = pipeline.run_image("data/sample_intraoral.png", case_id="PATIENT_0103")
print(output.report.full_text)
```

<details>
<summary><b>Sample Clinical Report Output</b></summary>

```markdown
# Dental Diagnostic Imaging & Odontogram Report
**Case ID:** `PATIENT_0103` | **View:** `lower` | **Completeness:** 14/16 Mandibular Teeth (87.5%)

- **Present (14):** #47, #46, #44–#41, #31–#38
- **Missing (2):** #48, #45
- **Caries Findings (DINOv3):** #46 Dental Caries (88.4%), #36 Dental Caries (79.2%)
- **Arch Alignment:** Crowding `None` | Midline `Centered (0.0 mm)`
```

</details>

---

## 📁 Project Structure

```text
Dental-AI-3D-Simulator/
├── app_gradio.py                 # Gradio 2D + 3D clinical simulator UI
├── src/                          # dinodental package source
│   ├── models/                   # YOLO26m MoLoRA, MobileSAM/SAM 2.1, DINOv3 Caries
│   ├── odontogram/               # FDI numbering, missing teeth & arch alignment
│   ├── postprocess/              # Clinical sequence rules & boundary cleanup
│   ├── report/                   # Markdown & JSON diagnostic report engine
│   ├── surface3d/                # 3DTeethSAM, 3DTeethLand, 3-layer ToothFairy3 fusion & GLB/OBJ export
│   └── pipeline.py               # End-to-end DinoDentalPipeline orchestrator
├── tools/                        # Training, ToothFairy3 template prep, benchmarks & HF Hub sync
├── scripts/hpc/                  # Slurm batch scripts for GPU clusters
├── tests/                        # Unit & 3D fusion test suite
└── docs/                         # Benchmark reports & architecture notes
```

---

## 🧪 Testing

```bash
pytest tests/ -v
```

For deeper documentation, see [`docs/`](docs/), [`src/models/README.md`](src/models/README.md), and [`tools/README.md`](tools/README.md).
