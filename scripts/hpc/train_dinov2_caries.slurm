#!/bin/bash
#SBATCH --job-name=dinov2_caries            # Job name
#SBATCH --gres=gpu:1                       # 1 GPU slice (NVIDIA A100 MIG 20GB)
#SBATCH --cpus-per-task=5                  # Max allowed CPU cores per task on cluster
#SBATCH --mem=24G                          # Memory (24G ensures swift scheduling)
#SBATCH --time=06:00:00                    # Walltime (HH:MM:SS) - up to 36:00:00
#SBATCH --output=logs/caries_dinov2_train_%j.out  # Standard output log
#SBATCH --error=logs/caries_dinov2_train_%j.err   # Standard error log

set -e
mkdir -p logs work_dirs

echo "===================================================================="
echo "⚡ Starting DINOv2 Caries Training on $(hostname) at $(date)"
echo "===================================================================="

# 1. Activate Conda Environment safely
if [ -f "/nfs/slurm/conda/etc/profile.d/conda.sh" ]; then
    source "/nfs/slurm/conda/etc/profile.d/conda.sh"
elif [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
elif [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/anaconda3/etc/profile.d/conda.sh"
elif [ -f "/opt/conda/etc/profile.d/conda.sh" ]; then
    source "/opt/conda/etc/profile.d/conda.sh"
else
    eval "$(conda shell.bash hook 2>/dev/null)" || true
fi

conda activate "$HOME/envs/dinodental" 2>/dev/null || true

# Direct fallback: Prepend environment bin to PATH to guarantee correct Python
export PATH="$HOME/envs/dinodental/bin:$PATH"
export PYTHONNOUSERSITE=1

cd "$HOME/DinoDental"

# Load secrets if present
if [ -f "$HOME/.secrets.env" ]; then
    source "$HOME/.secrets.env"
fi
export HF_TOKEN="${HF_TOKEN:-${Hugging_face}}"

# 2. Hardware Telemetry via PyTorch (avoids blocked external commands)
echo "[*] Using Python: $(which python)"
python -c "import torch; print(f'[*] Python: {torch.sys.version.split()[0]} | PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()} | Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')"

# 3. Ensure DINOv2 Backbone & Pretrained Checkpoints exist
mkdir -p "$HOME/ckpts" "$HOME/dinov2"
if [ ! -f "$HOME/ckpts/dinov2_vitb14_pretrain.pth" ] || [ ! -f "$HOME/dinov2/hubconf.py" ]; then
    echo "[*] Setting up DINOv2 repository and downloading pretrained weights..."
    python tools/setup_dinov2.py --models dinov2_vitb14 --repo-dir "$HOME/dinov2" --weights-dir "$HOME/ckpts"
fi

# 4. Path Configurations & Seamless Symlinks
mkdir -p "$HOME/DinoDental/data"
ln -sfn "$HOME/data/caries" "$HOME/DinoDental/data/caries"
ln -sfn "$HOME/data/caries_coco" "$HOME/DinoDental/data/caries_coco"
ln -sfn "$HOME/dinov2" "$HOME/DinoDental/dinov2"
ln -sfn "$HOME/ckpts" "$HOME/DinoDental/ckpts"

# Ensure Benchmarking Dataset directory exists
if [ ! -d "$HOME/DinoDental/data/caries/Benchmarking Dataset" ]; then
    ln -sfn "$HOME/DinoDental/data/caries" "$HOME/DinoDental/data/caries/Benchmarking Dataset"
fi

export DINOV2_PATH="$HOME/dinov2"
export PYTHONPATH="$HOME/DinoDental/detection:$HOME/DinoDental:$PYTHONPATH"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

# Explicitly route Hugging Face & W&B telemetry
export HF_SUBFOLDER="dinov2b_caries_b8"
export WANDB_RUN_PREFIX="dinov2b_caries_b8"
export WANDB_PROJECT="DinoDental"
export WANDB_GROUP="zenodo_caries"

# 5. Launch Training
CONFIG="detection/projects/ViTDet/dinov3/caxries/zenodo_caries_dinov2b_fasterrcnn.py"
WORK_DIR="work_dirs/dinov2b_caries_zenodo_b8"

echo "[*] Launching MMDetection training with config: $CONFIG"
echo "[*] Target Work Directory: $WORK_DIR"
python detection/tools/train.py "$CONFIG" --work-dir "$WORK_DIR" --launcher none

echo "===================================================================="
echo "🎉 DINOv2 Training Completed Successfully at $(date)"
echo "===================================================================="
