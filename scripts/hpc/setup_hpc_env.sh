#!/bin/bash
# ==============================================================================
# DinoDental: HPC Environment Setup Script (MOHESR-HPC / Slurm Cluster)
# Targets: NVIDIA A100 (MIG 20GB), Python 3.11, PyTorch 2.1.2 (cu121), MMCV 2.1.0, MMDet 3.3.0
# ==============================================================================
set -e

ENV_DIR="$HOME/envs/dinodental"

echo "===================================================================="
echo "🚀 1. Setting up clean Conda environment at: $ENV_DIR"
echo "===================================================================="

# Load conda functions into current bash subshell
if [ -f "/nfs/slurm/conda/etc/profile.d/conda.sh" ]; then
    source "/nfs/slurm/conda/etc/profile.d/conda.sh"
elif [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
elif [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/anaconda3/etc/profile.d/conda.sh"
elif [ -f "/opt/conda/etc/profile.d/conda.sh" ]; then
    source "/opt/conda/etc/profile.d/conda.sh"
else
    source ~/.bashrc || true
fi

# Remove existing environment if present
if [ -d "$ENV_DIR" ]; then
    echo "[*] Existing environment found at $ENV_DIR. Removing for clean installation..."
    rm -rf "$ENV_DIR"
fi

# Create new Python 3.11 conda environment in user's envs directory
conda create -y -p "$ENV_DIR" python=3.11
conda activate "$ENV_DIR"

ENV_PYTHON="$ENV_DIR/bin/python"
ENV_PIP="$ENV_DIR/bin/pip"

echo "===================================================================="
echo "📦 2. Installing PyTorch 2.1.2 (CUDA 12.1) & OpenMMLab Core"
echo "===================================================================="

# Upgrade pip & build tools
$ENV_PIP install --upgrade pip "setuptools<80" wheel

# PyTorch 2.1.2 (strictly compatible with OpenMMLab pre-built wheels)
$ENV_PIP install torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 --index-url https://download.pytorch.org/whl/cu121

# Pre-compiled MMCV 2.1.0 wheel (avoids compiling C++/CUDA extensions from source)
$ENV_PIP install mmengine==0.10.7
$ENV_PIP install mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html

# MMDetection 3.3.0 with NumPy < 2 (NumPy >= 2.0 breaks MMCV C-extensions)
$ENV_PIP install mmdet==3.3.0 "numpy<2"

# Downstream utilities, Vision Transformers, telemetry & Google Drive downloader
$ENV_PIP install timm prettytable pycocotools einops Pillow huggingface_hub wandb gdown

echo "===================================================================="
echo "🧹 3. Purging package caches (Preserves 30GB Home Quota)"
echo "===================================================================="
# Crucial: Clears multi-gigabyte pip wheels and conda tarballs
conda clean -a -y
$ENV_PIP cache purge

echo "===================================================================="
echo "🦖 4. Setting up DINOv3 & DINOv2 Foundation Backbones & Weights"
echo "===================================================================="
cd "$HOME/DinoDental"
$ENV_PYTHON tools/setup_dinov3.py --models dinov3_vitb16 --repo-dir "$HOME/dinov3" --weights-dir "$HOME/ckpts"
$ENV_PYTHON tools/setup_dinov2.py --models dinov2_vitb14 --repo-dir "$HOME/dinov2" --weights-dir "$HOME/ckpts"

echo "===================================================================="
echo "🔑 5. Authenticating Hugging Face & W&B (if keys available)"
echo "===================================================================="
if [ -f "$HOME/.secrets.env" ]; then
    source "$HOME/.secrets.env"
fi

HF_TOKEN="${HF_TOKEN:-${Hugging_face}}"
if [ -n "$HF_TOKEN" ]; then
    echo "[*] Authenticating with Hugging Face Hub..."
    $ENV_PYTHON -c "from huggingface_hub import login; login('$HF_TOKEN', add_to_git_credential=True)" || true
fi

if [ -n "$WANDB_API_KEY" ]; then
    echo "[*] Authenticating with Weights & Biases..."
    $ENV_PYTHON -c "import wandb; wandb.login(key='$WANDB_API_KEY')" || true
fi

echo "===================================================================="
echo "✅ 6. Verifying Installation"
echo "===================================================================="
$ENV_PYTHON -c "
import torch, mmcv, mmdet
print('='*50)
print('Python:', torch.sys.version.split()[0])
print('PyTorch:', torch.__version__, '| CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('Device:', torch.cuda.get_device_name(0))
print('MMCV:', mmcv.__version__)
print('MMDet:', mmdet.__version__)
print('='*50)
print('🎉 HPC Environment Ready for DinoDental Caries!')
"
