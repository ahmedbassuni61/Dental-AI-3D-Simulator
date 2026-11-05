#!/bin/bash
#SBATCH --job-name=dino_caries             # Job name
#SBATCH --gres=gpu:1                       # 1 GPU slice (NVIDIA A100 MIG 20GB)
#SBATCH --cpus-per-task=5                  # Max allowed CPU cores per task on cluster
#SBATCH --mem=24G                          # Memory (24G ensures swift scheduling)
#SBATCH --time=06:00:00                    # Walltime (HH:MM:SS) - up to 36:00:00
#SBATCH --output=caries_train_%j.out       # Standard output (in root to avoid missing dir errors)
#SBATCH --error=caries_train_%j.err        # Standard error

set -e

echo "===================================================================="
echo "⚡ Starting DINOv3 Caries Training on $(hostname) at $(date)"
echo "===================================================================="

# 1. Activate Conda Environment safely
CONDA_BASE=$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")
if [ -f "$CONDA_BASE/etc/profile.d/conda.sh" ]; then
    source "$CONDA_BASE/etc/profile.d/conda.sh"
elif [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/anaconda3/etc/profile.d/conda.sh"
else
    source ~/.bashrc || true
fi

conda activate "$HOME/envs/dinodental" 2>/dev/null || source activate "$HOME/envs/dinodental"

cd "$HOME/DinoDental"
mkdir -p work_dirs

# Load secrets if present
if [ -f "$HOME/.secrets.env" ]; then
    source "$HOME/.secrets.env"
fi
export HF_TOKEN="${HF_TOKEN:-${Hugging_face}}"

# 2. Hardware Telemetry via PyTorch (avoids blocked external commands)
python -c "import torch; print(f'[*] Python: {torch.sys.version.split()[0]} | PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()} | Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')"

# 3. Path Configurations for HPC
export DINOV3_PATH="$HOME/dinov3"
export PRETRAINED_CKPT="$HOME/ckpts/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"
export DATASET_ROOT="$HOME/data/caries/Benchmarking Dataset"
export CLEAN_COCO="$HOME/data/caries_coco"
export PYTHONPATH="$HOME/DinoDental/detection:$HOME/DinoDental:$PYTHONPATH"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

# If raw dataset is placed directly in ~/data/caries without 'Benchmarking Dataset' subfolder:
if [ ! -d "$DATASET_ROOT" ] && [ -d "$HOME/data/caries" ]; then
    export DATASET_ROOT="$HOME/data/caries"
fi

# 4. Launch Training
CONFIG="detection/projects/ViTDet/dinov3/caxries/zenodo_caries_dinov3b_fasterrcnn.py"
WORK_DIR="work_dirs/dinov3b_caries_zenodo"

echo "[*] Launching MMDetection training with config: $CONFIG"
python detection/tools/train.py "$CONFIG" --work-dir "$WORK_DIR" --launcher none

echo "===================================================================="
echo "🎉 Training Completed Successfully at $(date)"
echo "===================================================================="
