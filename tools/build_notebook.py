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
    "- **Model**: **YOLO26** (Ultralytics with native end-to-end NMS-free one-to-one detection head and Small-Target-Aware Label Assignment STAL) + Promptable SAM for high-resolution instance segmentation.\n",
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
    "## 2. Clone DinoDental Repository\n",
    "Clones the codebase to `/kaggle/working/DinoDental` and switches into the repository directory."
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
    "import sys\n",
    "\n",
    "REPO_DIR = Path('/kaggle/working/DinoDental')\n",
    "if not (REPO_DIR / 'src').exists():\n",
    "    print('Cloning DinoDental repository...')\n",
    "    !git clone -b feat/iop-compass-yolo11-sam https://github.com/ahmedbassuni61/DinoDental.git /kaggle/working/DinoDental\n",
    "else:\n",
    "    print('Updating DinoDental repository...')\n",
    "    !git -C /kaggle/working/DinoDental pull origin feat/iop-compass-yolo11-sam\n",
    "\n",
    "# Ensure the notebook switches into the repository directory\n",
    "%cd /kaggle/working/DinoDental\n",
    "\n",
    "if str(REPO_DIR) not in sys.path:\n",
    "    sys.path.insert(0, str(REPO_DIR))\n",
    "if str(REPO_DIR / 'src') not in sys.path:\n",
    "    sys.path.insert(0, str(REPO_DIR / 'src'))\n",
    "\n",
    "print('✅ Active workspace:', os.getcwd())\n",
    "print('✅ Repo directory:', REPO_DIR)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 3. Zero-Headache Environment Setup\n",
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
    "print('✅ Environment ready with Ultralytics YOLO26!')"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 4. Dataset Acquisition (Google Drive or Kaggle Input)\n",
    "Locates the extracted IOP-Compass dataset in Kaggle input or downloads from Google Drive silently."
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
    "BASE_DATA_DIR = Path('/kaggle/working/data/iop_compass_raw')\n",
    "BASE_DATA_DIR.mkdir(parents=True, exist_ok=True)\n",
    "RAW_DATA_DIR = BASE_DATA_DIR\n",
    "\n",
    "# Check 1: Is dataset already in Kaggle Input (/kaggle/input)?\n",
    "found_kaggle = list(Path('/kaggle/input').rglob('Patient_*'))\n",
    "# Check 2: Is dataset already in working directory (/kaggle/working)?\n",
    "found_working = list(Path('/kaggle/working/data').rglob('Patient_*'))\n",
    "\n",
    "if found_kaggle:\n",
    "    RAW_DATA_DIR = found_kaggle[0].parent\n",
    "    print(f'✅ Found dataset attached in Kaggle input: {RAW_DATA_DIR}')\n",
    "elif found_working:\n",
    "    RAW_DATA_DIR = found_working[0].parent\n",
    "    print(f'✅ Found dataset already present in working dir: {RAW_DATA_DIR}')\n",
    "else:\n",
    "    # Download from Google Drive (quiet=True suppresses printing every single file)\n",
    "    folder_id = '1excpeHPfB7o2YZ_jGyEAwg1Tay5bXBvw'\n",
    "    print(f'Downloading dataset from Google Drive (ID: {folder_id})...')\n",
    "    try:\n",
    "        gdown.download_folder(\n",
    "            id=folder_id,\n",
    "            output=str(BASE_DATA_DIR),\n",
    "            use_cookies=False,\n",
    "            remaining_ok=True,\n",
    "            quiet=True,\n",
    "        )\n",
    "        print('✅ Download finished.')\n",
    "    except Exception as e:\n",
    "        print(f'Download notice: {e}')\n",
    "    \n",
    "    # Search recursively for directory containing Patient_*\n",
    "    resolved = list(BASE_DATA_DIR.rglob('Patient_*'))\n",
    "    if resolved:\n",
    "        RAW_DATA_DIR = resolved[0].parent\n",
    "        print(f'✅ Resolved dataset root: {RAW_DATA_DIR}')\n",
    "\n",
    "patient_dirs = [p for p in RAW_DATA_DIR.glob('Patient_*') if p.is_dir()]\n",
    "print(f'Total patient folders found: {len(patient_dirs)}')\n",
    "assert len(patient_dirs) > 0, 'No Patient_* folders found! Please ensure data is downloaded or attached.'"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 5. Prepare Patient-Disjoint YOLO Dataset\n",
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
    "\n",
    "# Ensure robust path resolution for scripts and configs\n",
    "REPO_DIR = Path('/kaggle/working/DinoDental') if Path('/kaggle/working/DinoDental/scripts').exists() else Path('.')\n",
    "prepare_script = REPO_DIR / 'scripts' / 'prepare_dataset.py'\n",
    "config_file = REPO_DIR / 'configs' / 'dataset_iop_compass.yaml'\n",
    "\n",
    "!python \"{prepare_script}\" \\\n",
    "    --raw-dir \"{RAW_DATA_DIR}\" \\\n",
    "    --output-dir \"{YOLO_DIR}\" \\\n",
    "    --config \"{config_file}\" \\\n",
    "    --task detect \\\n",
    "    --seed 42"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 6. Distributed 2-GPU YOLO26 Training (DDP)\n",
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
    "from ultralytics import YOLO\n",
    "\n",
    "REPO_DIR = Path('/kaggle/working/DinoDental') if Path('/kaggle/working/DinoDental/configs').exists() else Path('.')\n",
    "yolo_config = REPO_DIR / 'configs' / 'yolo_unified_32class.yaml'\n",
    "\n",
    "model = YOLO('yolo26m.pt')  # YOLO26 Medium backbone with STAL and NMS-free head\n",
    "\n",
    "results = model.train(\n",
    "    data=str(yolo_config),\n",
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
    "# REPO_DIR = Path('/kaggle/working/DinoDental') if Path('/kaggle/working/DinoDental/scripts').exists() else Path('.')\n",
    "# train_script = REPO_DIR / 'scripts' / 'train_yolo.py'\n",
    "# train_cfg = REPO_DIR / 'configs' / 'yolo_unified_32class.yaml'\n",
    "# !torchrun --nproc_per_node=2 \"{train_script}\" \\\n",
    "#     --data \"{train_cfg}\" \\\n",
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
    "## 7. Promptable SAM Tooth Segmentation & Benchmark Evaluation\n",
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
    "REPO_DIR = Path('/kaggle/working/DinoDental') if Path('/kaggle/working/DinoDental/scripts').exists() else Path('.')\n",
    "eval_script = REPO_DIR / 'scripts' / 'evaluate_pipeline.py'\n",
    "\n",
    "!python \"{eval_script}\" \\\n",
    "    --test-dir \"{RAW_DATA_DIR}\" \\\n",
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
    "## 8. Extract Tooth ROIs for Downstream Dental Fault Detection\n",
    "Crop each tooth area and export standardized 224x224 patches for future caries / defect fine-tuning."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "REPO_DIR = Path('/kaggle/working/DinoDental') if Path('/kaggle/working/DinoDental/scripts').exists() else Path('.')\n",
    "roi_script = REPO_DIR / 'scripts' / 'extract_tooth_rois.py'\n",
    "\n",
    "!python \"{roi_script}\" \\\n",
    "    --data-dir \"{RAW_DATA_DIR}\" \\\n",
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
print('YOLO26 Notebooks updated with absolute REPO_DIR paths.')
