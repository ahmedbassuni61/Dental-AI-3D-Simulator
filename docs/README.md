# DinoDental: Documentation & Engineering Achievements

Welcome to the comprehensive documentation for the **DinoDental** benchmark, multi-model clinical architecture, and deployment across the **AlphaDent** pathology and **IOP-Compass** tooth segmentation benchmarks.

This documentation records all research findings, model adaptations, architectural optimizations, benchmark evaluations, and multi-model pipeline deployments achieved during this project.

---

## 📚 Table of Contents

| Document | Description |
| :--- | :--- |
| **[1. Overview & Architecture](01_overview_and_architecture.md)** | Core architecture: DINO Vision Transformer, ViTDet neck, Mask R-CNN, and Low-Rank Adaptation (LoRA). |
| **[2. Dataset & Preprocessing](02_dataset_and_alphadent.md)** | AlphaDent dataset analysis, YOLO-to-COCO/Multi-Label pipeline, class imbalance, and the 4-class consolidation. |
| **[3. Benchmarks & Results](03_benchmarks_and_results.md)** | Empirical results on Kaggle Dual Tesla T4 GPUs: 9-class baseline (26.6% mAP) vs. 4-class breakthrough (42.3% mAP, 68.2% AP50). |
| **[4. Small Object Detection Analysis](04_small_object_detection.md)** | Deep diagnostic of `AP_small = 0.000`: why `min_size = 32` and anchor sizes limited small lesion recall, and how to resolve it. |
| **[5. Hugging Face & Interactive UI](05_huggingface_and_inference_ui.md)** | Automated model hub synchronization hook, dynamic single-image inference engine, and interactive Jupyter upload widget. |
| **[6. Reproduction Guide](06_reproduction_guide.md)** | Complete copy-paste commands to reproduce dataset conversion, multi-GPU training, and predictions. |
| **[7. TP-MoE & ConvSwiGLU Architecture](07_tp_moe_architecture_enhancement.md)** | Architectural upgrade transplanted from UETrack: Token-Pooling MoE, ConvSwiGLU neck, and micro-anchors. |
| **[8. IOP-Compass YOLO26 32-Class FDI Benchmark](08_iop_compass_yolo26_fdi_benchmark.md)** | Full run benchmark: 93.5% mAP@50 and 89.5% Recall across all 32 individual permanent FDI tooth classes on 5,000 multi-view images. |
| **[9. Modular Multi-Model Pipeline & Reporting](09_modular_multimodel_pipeline_and_reporting.md)** | Modular end-to-end architecture (Bite2Text inspired): view routing, YOLO-SAM tooth detection, odontogram analysis, DINOv2 per-tooth fault classification, and clinical report assembly. |
| **[10. View-Specific YOLO26m (Wisdom Focal Loss) & Native 1024 MobileSAM](10_yolo26m_wisdom_focal_and_mobilesam_1024_benchmark.md)** | MOHESR-HPC benchmark on 100 hold-out test patients (`imgsz=1024`): **99.05% mAP@50** Upper / **95.06%** Lower / **95.31%** Front, plus Raw vs. Post-Processing MobileSAM DSC against *SegmentAnyTooth* Table 1. |
| **[11. SAM Variants & DinoDental Guide](11_sam_variants_and_dinodental_guide.md)** | Comparison of SAM 1, MobileSAM, Light HQ-SAM, SAM 2/2.1, SAM 3/3.1, and EfficientSAM3, with DinoDental compatibility and recommendation table. |
| **[12. DinoDental vs. Bitemark (Yoonha Eo et al.) Benchmark](12_bitemark_yoloseg_vs_dinodental_benchmark.md)** | 300-image strict FDI-24 empirical comparison against Yoonha Eo's YOLO11m-seg: **+12.6%** Upper (0.9731 vs 0.8472), **+17.9%** Lower (0.9576 vs 0.7782), **+31.4%** Front (0.9244 vs 0.6107). |
| **[13. Rigorous 5-Fold Cross-Validation Benchmark](13_rigorous_5fold_cross_validation_benchmark.md)** | Patient-disjoint 5-Fold cross-validation across 1,000 IOP-Compass patients (15 models retrained from scratch) with frozen MobileSAM: Upper Test Mean DSC **0.9715 ± 0.0013**, Lower **0.9486 ± 0.0014**, Front **0.9158 ± 0.0027** (Median **0.9457** vs. Paper 0.9310). |
| **[14. Three-View YOLO26m Cosine Decay Champion Benchmark](14_three_view_cosine_decay_champion_benchmark.md)** | Unified training recipe across 3 views on 100 test patients: Upper mAP@50-95 **0.9783** (Median DSC **0.9865**), Lower **0.9405**, Front **0.8953** (DSC **0.9463** beating *SegmentAnyTooth* 0.9310). |
| **[15. 3D Intraoral Surface Segmentation & Digital Twin](15_3d_intraoral_surface_segmentation_and_digital_twin.md)** | Multimodal 2D + 3D architecture: AAAI-2026 3DTeethSAM, closed-form PCA alignment with monotonic breadth gradient, 2D DINOv3 caries to 3D red/green pathology synchronization, and Unity multi-object OBJ/GLB export. |
| **[16. End-to-End MoLoRA vs. Disjoint MobileSAM DSC Benchmark](16_end_to_end_molora_vs_disjoint_mobilesam_dsc_benchmark.md)** | 300-patient empirical evaluation: Unified 32-class MoLoRA (**94.62% Champion Mean DSC**) establishes new state-of-the-art, officially retiring `view.pt` and resolving the 30% frontal misclassification collapse with a **+25.31% Frontal DSC breakthrough** (+8.66% overall clinical gain). |
| **[17. YOLO-Master & YOLO26 MoE Integration Plan](yolo_master_yolo26_integration_plan.md)** | Architectural plan & integration proposal for YOLO-Master ES-MoE, MoLoRA domain routing, strip-pooling routers, and MobileSAM on dental photography. |

---

## 🏆 Summary of Major Achievements

```
+----------------------------------------------------------------------------------------------------+
|                                    KEY PROJECT MILESTONES                                          |
+====================================================================================================+
| 1. Full Multi-GPU Adaptation (Dual Tesla T4)                                                       |
|    - Converted single-GPU pipeline to PyTorch DDP via torchrun --nproc_per_node=2.                 |
|    - Cut training time from ~20 min/epoch to ~8.8 min/epoch (2.2x wall-clock speedup).            |
+----------------------------------------------------------------------------------------------------+
| 2. Run 1: 9-Class ViT-Small LoRA Benchmark Established                                             |
|    - 12 epochs trained on AlphaDent intraoral photography.                                         |
|    - Box mAP @[0.50:0.95] = 0.266 (26.6%) | AP50 = 0.469 (46.9%) | AR = 0.359 (35.9%).             |
+----------------------------------------------------------------------------------------------------+
| 3. Run 2: 4-Class Consolidated Breakthrough (+65.8% Relative mAP Gain)                             |
|    - Consolidated 6 ICDAS caries stages into unified 4 clinical categories.                       |
|    - Box mAP surged to 0.441 (44.1%) | AP50 reached 0.696 (69.6%) | AR leapt to 0.575 (57.5%).     |
|    - Strict AP75 jumped from 0.244 to 0.453 (+85.7% relative gain).                               |
+----------------------------------------------------------------------------------------------------+
| 4. Run 3: TP-MoE + ConvSwiGLU Architecture & Compound Loss Integration                             |
|    - Integrated UETrack Token-Pooling MoE, ConvSwiGLU neck, and Dental Compound Mask Loss.        |
|    - Achieved 0.424 mAP | AP50 = 0.676 | AP75 = 0.444 under FP16 AMP and memory optimization.      |
|    - Diagnosed the universal RPN assigner bottleneck causing AP_small = 0.000 across all runs.     |
+----------------------------------------------------------------------------------------------------+
| 5. Automated Checkpoint Synchronization to Hugging Face Hub                                        |
|    - Developed custom HuggingFaceUploadHook with rank-0 gating to sync weights automatically.      |
|    - Public repository: https://huggingface.co/ahmedbassuni61/DinoDental                           |
+----------------------------------------------------------------------------------------------------+
| 6. IOP-Compass 32-Class Permanent Dentition Benchmark                                              |
|    - 93.5% mAP@50 and 89.5% Recall across all 32 FDI classes on 5,000 multi-view images.          |
|    - Established 32 (front), 16 (upper), and 16 (lower) view-specific model taxonomies.            |
+----------------------------------------------------------------------------------------------------+
| 7. Modular Multi-Model Pipeline & Clinical Diagnostic Report Engine                                |
|    - Decoupled into view router, YOLO-SAM FDI tooth detector, and DINOv2 per-tooth fault encoder. |
|    - Automated odontogram status (present vs. missing teeth across 4 quadrants).                   |
|    - Generates complete clinical diagnostic reports in Markdown, Text, and structured JSON.        |
+----------------------------------------------------------------------------------------------------+
| 8. DINOv3-Base Caries Benchmark & Dual-Model Clinical Diagnostics UI                                |
|    - 90.4% mAP@50 and 98.2% Patient Screening Sensitivity on multi-patient caries detection.      |
|    - Turnkey Kaggle clinical UI with multi-perspective YOLO, SAM-B status, and odontogram reports. |
+----------------------------------------------------------------------------------------------------+
| 9. View-Specific YOLO26m (Wisdom-Weighted Focal Loss) & Native 1024 MobileSAM (N=100 Test Set)     |
|    - Surpassed HF baselines at 1024: Upper 0.9905 mAP@50, Lower 0.9506 mAP@50, Front 0.9147 P.     |
|    - End-to-End MobileSAM DSC: Upper 0.9867 Median (0.9697 Mean), Lower 0.9778 Med, Front 0.9361.  |
+----------------------------------------------------------------------------------------------------+
| 10. Strict FDI-24 Benchmark vs. Yoonha Eo Bitemark (300 Test Images, N=100 Per View)               |
|    - Upper Arch Mean DSC: 0.9731 (DinoDental) vs. 0.8472 (Bitemark) (+12.6% absolute gain).        |
|    - Lower Arch Mean DSC: 0.9576 (DinoDental) vs. 0.7782 (Bitemark) (+17.9% absolute gain).        |
|    - Front View Mean DSC: 0.9244 (DinoDental) vs. 0.6107 (Bitemark) (+31.4% absolute gain).        |
+----------------------------------------------------------------------------------------------------+
| 11. Multi-View Auto-Routing Gradio Web Application (app_gradio.py)                                 |
|    - EfficientNet-B3 automated view classification routing across specialized 32/16/16 view models.|
|    - Real-time interactive dashboard with YOLO boxes, SAM 2.1 masks, DINOv3 caries, and reports.   |
+----------------------------------------------------------------------------------------------------+
| 12. Full 15-Model Patient-Disjoint 5-Fold Cross-Validation on HPC gpu3 (Job ID 15134)              |
|    - 16h 36m execution: 15 YOLO26m models trained from scratch + zero-shot frozen MobileSAM.      |
|    - 100 blind holdout test patients: Upper 0.9715 ± 0.0013, Lower 0.9486 ± 0.0014, Front 0.9158.  |
|    - Frontal Test Median DSC reached 0.9457 (surpassing SegmentAnyTooth paper benchmark of 0.9310).|
+----------------------------------------------------------------------------------------------------+
| 13. Unified 32-Class MoLoRA Champion Pipeline (94.62% Overall DSC)                                 |
|    - Officially retired view classifier (view.pt), eliminating the 30% frontal misclassification.  |
|    - Single unified 32-class YOLO26m MoLoRA model achieves all-time high 94.62% DSC (+8.66% gain). |
|    - Direct inference on any intraoral view without view selection or view-routing bottlenecks.     |
+----------------------------------------------------------------------------------------------------+
```

---

## 📁 Repository Directory Structure

```text
DinoDental/
├── docs/                         # Comprehensive engineering & benchmark documentation
│   ├── README.md                 # Master index & achievements summary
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
│   └── 16_end_to_end_molora_vs_disjoint_mobilesam_dsc_benchmark.md
├── src/
│   └── dinodental/
│       ├── data/                 # Adapters, YOLO exporters, patient splits & manifests
│       │   ├── adapter.py
│       │   ├── converter_yolo.py
│       │   ├── manifest.py
│       │   ├── rasterize.py
│       │   └── splits.py
│       ├── evaluation/           # Hungarian matching & micro-pooled FDI instance metrics
│       │   ├── matching.py
│       │   └── metrics.py
│       ├── models/               # Modular neural networks
│       │   ├── fault_encoder.py  # DINOv2 backbone & multi-label fault classifier
│       │   ├── sam_segmenter.py  # Promptable SAM / MobileSAM / SAM-HQ segmenter
│       │   ├── tooth_pipeline.py # ToothFdiPipeline (YOLO + SAM)
│       │   ├── view_classifier.py# View classifier & Hungarian view assignment
│       │   └── yolo_detector.py  # View-specific YOLO FDI detector
│       ├── odontogram/           # Permanent dentition & arch analysis
│       │   ├── arch.py           # Arch crowding & midline displacement
│       │   └── fdi.py            # FDI tooth numbering & missing teeth analyzer
│       ├── postprocess/          # Deterministic clinical boundary & overlap rules
│       │   └── rules.py
│       ├── report/               # Clinical diagnostic report engine
│       │   ├── generator.py      # Narrative & Markdown report assembler
│       │   └── schema.py         # Finding, ToothWithFaults, DentalReport schemas
│       ├── utils/                # Hugging Face sync, W&B logger, visualization
│       │   ├── drive_downloader.py
│       │   ├── hf_hub.py
│       │   ├── visualization.py
│       │   └── wandb_logger.py
│       └── pipeline.py           # DinoDentalPipeline end-to-end orchestrator
├── tests/                        # Complete 28-test unit verification suite
└── yolo-sam2.ipynb               # Turnkey multi-GPU training & benchmark notebook
```
