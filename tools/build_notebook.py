import json
from pathlib import Path

notebook = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# \U0001f9b7 DinoDental: YOLO26 + SAM FDI Tooth Detection & Segmentation on Kaggle\n",
    "\n",
    "This notebook runs **distributed training across 2x T4 GPUs on Kaggle** with **zero environment headache**:\n",
    "- **Model**: **YOLO26** (Ultralytics state-of-the-art vision model with native end-to-end NMS-free one-to-one detection head and Small-Target-Aware Label Assignment STAL) + Promptable SAM for high-resolution instance segmentation.\n",
    "- **Dataset**: IOP-Compass (5,000 multi-view intraoral photographs, 32 permanent FDI tooth classes).\n",
    "- **Splits**: Strict patient-disjoint partitions (700 train / 200 val / 100 test).\n",
    "- **Environment**: Runs directly in Kaggle's default PyTorch/CUDA runtime. No micromamba, no OpenMMLab compilation, no custom conda environments!"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 1. Verify 2x T4 GPU Hardware\n",
    "Ensure Kaggle accelerator is set to **GPU T4 x2**."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "import torch\n",
    "print('CUDA available:', torch.cuda.is_available())\n",
    "n_gpus = torch.cuda.device_count()\n",
    "print('Device count:', n_gpus)\n",
    "for i in range(n_gpus):\n",
    "    print(f'  GPU {i}: {torch.cuda.get_device_name(i)}')\n",
    "assert n_gpus >= 2, 'Please enable GPU T4 x2 under Kaggle Notebook Settings -> Accelerator!'"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 2. Zero-Headache Environment Setup\n",
    "Simply install Ultralytics and dependencies into Kaggle's default environment."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "!pip install -q ultralytics gdown scipy pyyaml\n",
    "import sys\n",
    "sys.path.insert(0, '.')\n",
    "sys.path.insert(0, 'src')\n",
    "print('✅ Environment ready with Ultralytics YOLO26!')"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 3. Dataset Acquisition (Google Drive or Kaggle Input)\n",
    "Download raw IOP-Compass dataset from Google Drive or link from Kaggle input."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "import os\n",
    "from pathlib import Path\n",
    "import gdown\n",
    "\n",
    "RAW_DATA_DIR = Path('/kaggle/working/data/iop_compass_raw')\n",
    "RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)\n",
    "\n",
    "# Option A: Check if dataset is attached as a Kaggle Input dataset\n",
    "kaggle_input = Path('/kaggle/input')\n",
    "found_kaggle = list(kaggle_input.glob('**/Patient_*'))\n",
    "if found_kaggle:\n",
    "    RAW_DATA_DIR = found_kaggle[0].parent\n",
    "    print(f'✅ Found dataset in Kaggle input: {RAW_DATA_DIR}')\n",
    "else:\n",
    "    # Option B: Download via Google Drive folder\n",
    "    drive_url = 'https://drive.google.com/drive/folders/1excpeHPfB7o2YZ_jGyEAwg1Tay5bXBvw'\n",
    "    print(f'Downloading dataset from Drive: {drive_url}')\n",
    "    try:\n",
    "        gdown.download_folder(drive_url, output=str(RAW_DATA_DIR), quiet=True, remaining_ok=True)\n",
    "    except Exception as e:\n",
    "        print(f'Automated download notice: {e}')\n",
    "        print('If Drive folder requires permission, upload it as a private Kaggle Dataset and attach it!')\n",
    "\n",
    "patients = list(RAW_DATA_DIR.glob('Patient_*'))\n",
    "print(f'Total patient folders found: {len(patients)}')"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 4. Prepare Patient-Disjoint YOLO Dataset\n",
    "Convert IOP-Compass 5-view annotations into YOLO detection format with 700/200/100 splits."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "YOLO_DIR = Path('/kaggle/working/data/yolo_unified')\n",
    "!python scripts/prepare_dataset.py \\\n",
    "    --raw-dir {RAW_DATA_DIR} \\\n",
    "    --output-dir {YOLO_DIR} \\\n",
    "    --task detect \\\n",
    "    --seed 42"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 5. Distributed 2-GPU YOLO26 Training (DDP)\n",
    "Launch distributed training across both Tesla T4 GPUs with **YOLO26**.\n",
    "Ultralytics automatically manages multi-GPU DDP with `device=[0, 1]` or via `torchrun`."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Method 1: Direct Python API with Ultralytics automatic DDP across 2 GPUs\n",
    "from ultralytics import YOLO\n",
    "\n",
    "model = YOLO('yolo26m.pt')  # YOLO26 Medium backbone with STAL and NMS-free head\n",
    "\n",
    "results = model.train(\n",
    "    data='configs/yolo_unified_32class.yaml',\n",
    "    epochs=100,\n",
    "    imgsz=640,\n",
    "    batch=32,          # Effective batch across both GPUs\n",
    "    device=[0, 1],     # 2x T4 GPU DDP\n",
    "    workers=4,\n",
    "    project='/kaggle/working/work_dirs',\n",
    "    name='yolo26m_teeth_fdi_2gpu',\n",
    "    save=True,\n",
    "    save_period=10,\n",
    ")\n",
    "print(f'✅ Best model checkpoint saved to: {results.save_dir}')"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Method 2: CLI launch via `torchrun` (Alternative)\n",
    "You can also invoke `torchrun` directly in the shell without any conda prefix:"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# !torchrun --nproc_per_node=2 scripts/train_yolo.py \\\n",
    "#     --data configs/yolo_unified_32class.yaml \\\n",
    "#     --model yolo26m.pt \\\n",
    "#     --epochs 100 \\\n",
    "#     --batch 32 \\\n",
    "#     --device 0,1 \\\n",
    "#     --project /kaggle/working/work_dirs \\\n",
    "#     --name yolo26m_teeth_torchrun"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 6. Promptable SAM Tooth Segmentation & Benchmark Evaluation\n",
    "Evaluate the full pipeline (YOLO26 Detection + SAM Mask Generation + Postprocessing) using Hungarian matching at IoU ≥ 0.50."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "BEST_WEIGHTS = '/kaggle/working/work_dirs/yolo26m_teeth_fdi_2gpu/weights/best.pt'\n",
    "\n",
    "!python scripts/evaluate_pipeline.py \\\n",
    "    --test-dir {RAW_DATA_DIR} \\\n",
    "    --yolo-weights {BEST_WEIGHTS} \\\n",
    "    --sam-weights sam_b.pt \\\n",
    "    --device 0 \\\n",
    "    --iou-threshold 0.50 \\\n",
    "    --save-vis /kaggle/working/visualizations"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 7. Extract Tooth ROIs for Downstream Dental Fault Detection\n",
    "Crop each tooth area and export standardized 224x224 patches for future caries / defect fine-tuning."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "!python scripts/extract_tooth_rois.py \\\n",
    "    --data-dir {RAW_DATA_DIR} \\\n",
    "    --out-dir /kaggle/working/tooth_rois \\\n",
    "    --target-size 224 \\\n",
    "    --padding 0.15\n",
    "\n",
    "print('✅ Tooth ROIs exported successfully for downstream fault detection!')"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "name": "python",
   "version": "3.11.0"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 4
}

for dest in ['dinodent_kaggle_iop_compass.ipynb', 'dinodent.ipynb']:
    with open(dest, 'w', encoding='utf-8') as f:
        json.dump(notebook, f, indent=1)
print('YOLO26 Notebook files generated.')
