# 2. Dataset & AlphaDent Preprocessing

## 2.1 The AlphaDent Intraoral Dataset

The **AlphaDent** benchmark consists of high-resolution intraoral clinical DSLR photographs capturing various teeth arrangements, arches, and pathological lesions.

![AlphaDent Intraoral Oral Cavity Photos with Expert Markings](assets/papers/alphadent_fig1_photographs_markings.png)

### Key Characteristics:
- **Modality**: Visible RGB intraoral DSLR photography (NOT radiographic X-rays or OPG).
- **Target Annotations**: Specific dental lesions and restorations annotated as 2D polygonal contours.
- **Tooth Bodies**: Tooth numbers (e.g. FDI 11, 21, 36) and healthy tooth boundaries are **not** annotated in AlphaDent; only pathological or restorative instances are segmented.
- **Original Format**: YOLO-seg text format (`.txt` files containing normalized polygon coordinates).

---

## 2.2 Dataset Conversion Pipeline (`tools/convert_alphadent.py`)

MMDetection and MMPreTrain require standard COCO and multi-label JSON formats. We implemented [`tools/convert_alphadent.py`](../tools/convert_alphadent.py) to parse YOLO-seg annotations and build unified targets.

### 1. Polygon Area Computation (Shoelace Formula)
To populate the COCO `area` field accurately without rasterizing masks:
$$\text{Area} = \frac{1}{2} \left| \sum_{i=1}^{n} (x_i y_{i+1} - x_{i+1} y_i) \right|$$

### 2. Dual Export Outputs:
For each split (`train`, `valid`, `test`):
- **COCO Format** (`annotations/instances_{split}.json`):
  - `images`: Image dimensions, IDs, file names.
  - `annotations`: `id`, `image_id`, `category_id`, `bbox` ($[x, y, w, h]$), `segmentation` ($[[x_1, y_1, x_2, y_2, \dots]]$), `area`, `iscrowd: 0`.
  - `categories`: Category names, IDs, supercategories.
- **Multi-Label Format** (`annotations/{split}.json`):
  - `metainfo`: Class names list.
  - `data_list`: Array of `{"img_path": "...", "gt_label": [0, 1, 3]}` representing all pathologies present in each image.

---

## 2.3 The Original 9-Class Taxonomy & Its Limitations

The original AlphaDent taxonomy defines 9 distinct classes based on pathology and ICDAS caries severity stages:

![AlphaDent Pathology Class Examples](assets/papers/alphadent_fig2_pathology_classes.png)

| Class ID | Class Name | Description | Clinical Prevalance in Dataset |
| :---: | :--- | :--- | :---: |
| **0** | **Abrasion** | Non-carious cervical or incisal tooth wear | Rare ($<3\%$) |
| **1** | **Filling** | Composite or amalgam dental restorations | Highly Frequent ($>35\%$) |
| **2** | **Crown** | Full or partial prosthetic crowns | Moderate ($\sim 10\%$) |
| **3** | **Caries 1** | ICDAS Stage 1: Initial enamel demineralization | Frequent ($\sim 22\%$) |
| **4** | **Caries 2** | ICDAS Stage 2: Distinct visual enamel change | Frequent ($\sim 18\%$) |
| **5** | **Caries 3** | ICDAS Stage 3: Localized enamel breakdown | Rare ($\sim 6\%$) |
| **6** | **Caries 4** | ICDAS Stage 4: Underlying dark dentin shadow | Extremely Rare ($<2\%$) |
| **7** | **Caries 5** | ICDAS Stage 5: Distinct cavity with visible dentin | Rare ($\sim 3\%$) |
| **8** | **Caries 6** | ICDAS Stage 6: Extensive distinct cavity | Extremely Rare ($<1\%$) |

### The Core Issues:
1. **Severe Imbalance / Scarcity**: Classes 4, 6, and 8 have so few annotations that deep models cannot learn generalizable features.
2. **Artificial Penalization in Evaluation**: In clinical dentistry, distinguishing between ICDAS 1 vs. 2 or ICDAS 2 vs. 3 is notoriously subjective with high inter-examiner variability. When the detector locates a lesion perfectly but predicts *Caries 1* instead of *Caries 2*, standard mAP penalizes it as a complete false positive and false negative.

---

## 2.4 The 4-Class Consolidated Taxonomy

Following standard clinical diagnostic workflows and recommendations from benchmark organizers (e.g. ZFTurbo), we consolidated the 6 fine-grained caries stages into a single unified `Caries` class:

$$\{3, 4, 5, 6, 7, 8\} \longrightarrow 3 \quad (\text{Caries})$$

| 4-Class ID | Consolidated Name | Source Classes | Description |
| :---: | :--- | :---: | :--- |
| **0** | **Abrasion** | 0 | Tooth surface wear |
| **1** | **Filling** | 1 | Dental restorations |
| **2** | **Crown** | 2 | Prosthetic crowns |
| **3** | **Caries** | 3, 4, 5, 6, 7, 8 | All active carious lesions |

### Non-Destructive Engineering:
We implemented the conversion such that **both 9-class and 4-class datasets and models coexist simultaneously**:
- `--num-classes 9` (default): Outputs to `data/alphadent_coco/`
- `--num-classes 4`: Outputs to `data/alphadent_coco_4cls/`

This allows researchers to compare 9-class and 4-class performance on identical train/validation splits without data collisions.
