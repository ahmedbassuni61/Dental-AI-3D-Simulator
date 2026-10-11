# DinoDental on AlphaDent: Documentation & Engineering Achievements

Welcome to the comprehensive documentation for the **DinoDental** benchmark and deployment on the **AlphaDent** intraoral photography dataset.

This documentation records all research findings, model adaptations, architectural optimizations, benchmark evaluations, and cloud deployments achieved during this project.

---

## 📚 Table of Contents

| Document | Description |
| :--- | :--- |
| **[1. Overview & Architecture](01_overview_and_architecture.md)** | Core architecture: Meta DINOv3 Vision Transformer, ViTDet neck, Mask R-CNN, and Low-Rank Adaptation (LoRA). |
| **[2. Dataset & Preprocessing](02_dataset_and_alphadent.md)** | AlphaDent dataset analysis, YOLO-to-COCO/Multi-Label pipeline, class imbalance, and the 4-class consolidation. |
| **[3. Benchmarks & Results](03_benchmarks_and_results.md)** | Empirical results on Kaggle Dual Tesla T4 GPUs: 9-class baseline (26.6% mAP) vs. 4-class breakthrough (42.3% mAP, 68.2% AP50). |
| **[4. Small Object Detection Analysis](04_small_object_detection.md)** | Deep diagnostic of `AP_small = 0.000`: why `min_size = 32` and anchor sizes limited small lesion recall, and how to resolve it. |
| **[5. Hugging Face & Interactive UI](05_huggingface_and_inference_ui.md)** | Automated model hub synchronization hook, dynamic single-image inference engine, and interactive Jupyter upload widget. |
| **[6. Reproduction Guide](06_reproduction_guide.md)** | Complete copy-paste commands to reproduce dataset conversion, multi-GPU training, and predictions. |
| **[7. TP-MoE & ConvSwiGLU Architecture](07_tp_moe_architecture_enhancement.md)** | Architectural upgrade transplanted from UETrack: Token-Pooling MoE, ConvSwiGLU neck, and micro-anchors. |
| **[8. IOP-Compass YOLO26 32-Class FDI Benchmark](08_iop_compass_yolo26_fdi_benchmark.md)** | Full run benchmark: 93.5% mAP@50 and 89.5% Recall across all 32 individual permanent FDI tooth classes on 5,000 multi-view images. |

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
| 6. Universal Single-Image Inference & Jupyter Interactive UI                                       |
|    - Dynamic predict.py engine supporting both 4-class and 9-class checkpoints automatically.      |
|    - Interactive ipywidgets upload button with side-by-side segmentation visualization.            |
+----------------------------------------------------------------------------------------------------+
```

---

## 📁 Repository Directory Structure

```text
DinoDental/
├── classification/               # Multi-label image classification configs & tools
│   ├── projects/dinov3_classification/
│   │   └── configs/alphadent/    # 9-class & 4-class ViT-S/B classification configs
├── detection/                    # Instance segmentation & detection (Mask R-CNN + ViTDet)
│   ├── mmdet/models/backbones/   # DINOv3 LoRA backbone & ViTDet FPN neck
│   ├── projects/ViTDet/dinov3/
│   │   └── NineClassesKou/       # 9-class & 4-class ViT-S/B detection configs
│   └── tools/
│       ├── train.py              # Training entrypoint with Hugging Face upload hook
│       └── predict.py            # Dynamic single-image prediction & visualization
├── docs/                         # Detailed documentation (this directory)
│   ├── README.md                 # Master index & achievements summary
│   ├── 01_overview_and_architecture.md
│   ├── 02_dataset_and_alphadent.md
│   ├── 03_benchmarks_and_results.md
│   ├── 04_small_object_detection.md
│   ├── 05_huggingface_and_inference_ui.md
│   ├── 06_reproduction_guide.md
│   └── 07_tp_moe_architecture_enhancement.md
├── tools/
│   ├── convert_alphadent.py      # AlphaDent YOLO-seg to COCO / Multi-label converter
│   └── upload_to_hf.py           # Standalone CLI tool to sync models to Hugging Face
└── dinodent.ipynb                # Complete end-to-end Kaggle benchmark notebook
```
