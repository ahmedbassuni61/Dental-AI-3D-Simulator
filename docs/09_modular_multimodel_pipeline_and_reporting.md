# 09. Modular Multi-Model Pipeline, Odontogram & Clinical Report Engine

## 9.1 Overview & Motivation

Inspired by the multi-model architecture of the Bite2Text dental benchmark (Yoonha Eo et al.), **DinoDental** decouples dental image understanding into an end-to-end, modular cascade of specialized deep learning models. Rather than relying on a monolithic black-box network, the system separates:

1. **Unified 32-Class FDI Tooth Localization & MoLoRA Routing** (Champion Pipeline — retiring external `view.pt` classifier)
2. **Sub-Millimeter Tooth Boundary Segmentation** with MobileSAM / SAM 2.1
3. **Odontogram Completeness & Missing Teeth Analysis**
4. **Per-Tooth Pathology & Fault Classification with DINOv3**
5. **Arch Alignment & Occlusion Assessment**
6. **Clinical Diagnostic Report Assembly**

> [!NOTE]
> **Champion Architecture Evolution**: The external photographic view classifier (`view.pt`, EfficientNet-B3) previously routed images across 3 disjoint view models, but suffered a 30% misclassification cascade on frontal smiles (dropping frontal DSC to 66.65%). The production champion pipeline replaces `view.pt` with a **single unified 32-class YOLO26m MoLoRA detector** (`runs/train_molora/stage2_unfrozen/weights/best.pt`) that routes spatial features internally across low-rank view adapters, achieving an all-time high **94.62% Overall Mean DSC**.

```mermaid
flowchart TD
    Input["Intraoral Photographic View<br/>(Direct Input: Front, Upper, or Lower)"]
    
    subgraph S1["Stage 1: Unified 32-Class MoLoRA Tooth Detection & Segmentation"]
        Input --> YOLO["Unified 32-Class YOLO26m MoLoRA<br/>Top-2 Dynamic Spatial Routing (94.62% DSC)"]
        YOLO --> SAM["Promptable MobileSAM / SAM 2.1<br/>Sub-Millimeter Tooth Masks @ 1024x1024"]
    end
    
    subgraph S2["Stage 2: Odontogram & Dentition Analysis"]
        SAM --> Odonto["Odontogram Analyzer<br/>Quadrant Breakdown & Missing Teeth Detection"]
    end
    
    subgraph S3["Stage 3: Per-Tooth Pathology Classification"]
        SAM --> Crops["Direct Tooth Bounding-Box Crops"]
        Crops --> DINO["DINOv3 Vision Transformer<br/>Faster R-CNN Caries Head"]
        DINO --> Attach["attach_faults_to_instances()<br/>Bind Pathologies to FDI Tooth Instances"]
    end
    
    subgraph S4["Stage 4: Diagnostic Imaging Report Assembly"]
        Odonto --> Report["Clinical Report Generator"]
        Attach --> Report
        Arch["Arch Alignment & Crowding Analyzer"] --> Report
        Report --> FinalReport["Comprehensive Dental Diagnostic Report<br/>(Markdown / Text / JSON)"]
    end
```

---

## 9.2 FDI Tooth Numbering (32 / 16 / 16 Mapping)

The pipeline preserves the clinical FDI (World Dental Federation) two-digit numbering system, dividing the human dentition into four quadrants:
- **Quadrant 1 (Upper Right):** `18` down to `11`
- **Quadrant 2 (Upper Left):** `21` up to `28`
- **Quadrant 3 (Lower Left):** `31` up to `38`
- **Quadrant 4 (Lower Right):** `41` up to `48`

### View-Specific Class Subsets

To match natural clinical photography perspectives and maximize detection accuracy, models are trained on anatomical subsets:

| View Label | FDI Class Count | FDI Range / Teeth Included | Clinical Perspective |
| :--- | :---: | :--- | :--- |
| **`front` / `frontal`** | **32** | All permanent teeth (`11..18, 21..28, 31..38, 41..48`) | Anterior smile view and full occlusion |
| **`upper` / `upper_occlusal`** | **16** | Maxillary arch only (`18..11, 21..28`) | Upper occlusal mirror view |
| **`lower` / `lower_occlusal`** | **16** | Mandibular arch only (`48..41, 31..38`) | Lower occlusal mirror view |
| **`right` / `lateral`** | **24** | Right quadrants + anterior cross-arch (`18..11, 48..41, 21..24, 31..34`) | Right lateral buccal occlusion |
| **`left` / `lateral`** | **24** | Left quadrants via bilateral horizontal reflection (`MIRROR_FDI`) | Left lateral buccal occlusion |

---

## 9.3 Odontogram & Missing Teeth Identification

The `dinodental.odontogram` package provides permanent dentition tracking:

```python
from dinodental.odontogram import analyze_odontogram

# Given a list of detected FDI tooth numbers:
detected = [11, 12, 13, 14, 15, 16, 21, 22, 23, 24, 25, 26, 31, 32, 41, 42]
status = analyze_odontogram(detected)

print(f"Dentition completeness: {status.completeness_pct:.1f}%")
print(f"Missing teeth: {status.missing_fdis}")
print(f"Third molars present: {status.third_molars_present}")
```

### Capabilities
- **Missing Teeth Identification**: Subtracts detected teeth from the expected 32-tooth permanent dentition (or 28-tooth dentition excluding third molars).
- **Quadrant Summary**: Aggregates present and missing teeth per quadrant (Q1, Q2, Q3, Q4).
- **Wisdom Tooth Status**: Evaluates eruption/presence of third molars (`18`, `28`, `38`, `48`).

---

## 9.4 DINOv2 Per-Tooth Fault Classification

Once each tooth instance is localized and assigned an FDI identity, its bounding box is extracted and analyzed by the **DINOv2 Fault Classifier**:

### Architecture
- **Backbone**: DINOv2 Vision Transformer (`dinov2_vits14`, `dinov2_vitb14`, `dinov2_vitl14`).
- **Multi-Label Head**: LayerNorm $\rightarrow$ Linear ($D \rightarrow 256$) $\rightarrow$ GELU $\rightarrow$ Dropout ($0.2$) $\rightarrow$ Linear ($256 \rightarrow N$) $\rightarrow$ Sigmoid.
- **Direct Crop Inference**: Operates directly on the detected tooth image patch without extra padding or background masking, avoiding artifacts on tightly packed dental arches.

### Clinical Pathology Classes

| Class | Clinical Description | Typical Appearance in IOP |
| :--- | :--- | :--- |
| **`caries`** | Active dental decay / cavitated lesion | Dark brown/black cavitation, enamel demineralization |
| **`restoration`** | Dental filling | Metallic amalgam, composite resin boundary |
| **`crown`** | Full-coverage prosthetic crown | Ceramic/zirconia margin, metallic-porcelain restoration |
| **`abrasion`** | Cervical wear, abfraction, or incisal attrition | Flattened incisal edges, wedge-shaped cervical loss |
| **`calculus`** | Supragingival / subgingival tartar | Yellow/white calcified deposits along gingival margin |
| **`fracture`** | Enamel or tooth structure crack | Linear fracture line, chipped incisal edge |

### Attaching Faults to Teeth

The `attach_faults_to_instances` routine loops over all detected tooth instances, crops the tooth bounding box, runs DINOv2 inference, and returns a `ToothWithFaults` instance carrying both geometry and pathology:

```python
from dinodental.models.fault_encoder import attach_faults_to_instances

teeth_with_faults = attach_faults_to_instances(
    instances=detections,
    image_bgr=image,
    fault_classifier=classifier,
    threshold=0.50,
    view_label="upper",
)
```

---

## 9.5 Clinical Report Generator

The `dinodental.report` package formats findings into a clinical diagnostic report:

1. **Header & Case Metadata**: Patient ID, examined photographic views, dentition completeness ratio.
2. **Odontogram Section**: Enumeration of all present teeth, missing teeth, and quadrant breakdown.
3. **Tooth-by-Tooth Pathology Inventory**: Formatted table specifying each affected tooth by FDI number and anatomical name, detected conditions, severity, and confidence.
4. **Arch Alignment & Occlusion**: Maxillary and mandibular crowding scores, dental midline deviation.
5. **Clinical Impressions & Recommendations**: Automated actionable treatment advice (e.g., bitewing radiographic confirmation for caries, periodontal scaling for calculus, occlusal splint evaluation for abrasion).

### Sample Report Output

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

## 9.6 Complete Python API

```python
from dinodental import DinoDentalPipeline, DentalCaseInput

# 1. Initialize pipeline with view-specific weights
pipeline = DinoDentalPipeline.build_with_view_weights(
    view_weights={
        "front": "weights/best_front.pt",
        "upper": "weights/best_upper.pt",
        "lower": "weights/best_lower.pt",
    },
    sam_weights="sam_b.pt",
    dinov2_backbone="dinov2_vits14",
    fault_threshold=0.50,
)

# 2. Package multi-view patient case
case_input = DentalCaseInput(
    case_id="PATIENT_0100",
    images={
        "front": "data/front.png",
        "upper": "data/upper.png",
        "lower": "data/lower.png",
    },
)

# 3. Execute end-to-end diagnosis
output = pipeline.run_case(case_input)

# 4. Access outputs
print(output.report.summary)
print(output.odontogram.missing_fdis)
for tooth in output.teeth:
    if tooth.has_faults:
        print(f"#{tooth.fdi}: {[f.fault_name for f in tooth.faults]}")
```

---

## 9.7 Interactive Clinical Dual-Model Diagnostics UI (Kaggle & Jupyter)

The repository provides a turnkey, interactive clinical notebook UI that integrates **YOLO FDI Detection**, **DINOv3-Base Caries Detection**, **SAM-B Instance Segmentation**, and the **Odontogram Diagnostic Engine**.

### Clinical Case Study 1: Mandibular (Lower) Arch

![Clinical Diagnostics - Mandibular Arch](assets/clinical_diagnostics_lower_arch.png)

- **View Examined**: Lower intraoral perspective (`yolo26m_views/lower`)
- **Dentition Status**: 15/16 mandibular teeth present ($93.8\%$ arch completeness).
- **Missing Tooth Identification**: Accurately detects **Missing Tooth #45** (Mandibular Right Second Premolar).
- **Third Molars**: Both wisdom teeth `#38` and `#48` present.
- **Pathology Segmentation**:
  - Active cavitated decay on `#38`, `#37`, `#36`, `#46`, `#47`, `#48` segmented in **RED**.
  - Intact tooth `#35` preserved as **GREEN** (sound) through dominant host mask intersection, preventing false spillover from adjacent molar box `#36`.

---

### Clinical Case Study 2: Maxillary (Upper) Arch

![Clinical Diagnostics - Maxillary Arch](assets/clinical_diagnostics_upper_arch.png)

- **View Examined**: Upper intraoral perspective (`yolo26m_views/upper`)
- **Dentition Status**: Full 16/16 maxillary teeth present (**$100.0\%$** arch completeness).
- **Missing Teeth**: None.
- **Third Molars**: Both upper wisdom teeth `#18` and `#28` erupted and present.
- **Pathology Segmentation**:
  - Carious lesions across maxillary premolars and molars highlighted in **RED**.
  - Sound anterior incisors (`#11`, `#12`, `#21`, `#22`, `#23`) highlighted in **GREEN**.

