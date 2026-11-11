#!/bin/bash
#SBATCH --job-name=eval_upscaled
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/eval_upscaled_%j.out
#SBATCH --error=logs/eval_upscaled_%j.err

set -e
mkdir -p logs

# 1. Environment activation
if [ -f "/nfs/slurm/conda/etc/profile.d/conda.sh" ]; then
    source "/nfs/slurm/conda/etc/profile.d/conda.sh"
elif [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
elif [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/anaconda3/etc/profile.d/conda.sh"
else
    eval "$(conda shell.bash hook 2>/dev/null)" || true
fi

export PATH="$HOME/envs/dinodental/bin:$PATH"
export PYTHONNOUSERSITE=1

# Ensure numpy 1.x is installed for PyTorch 2.1 compatibility
python -m pip install --no-cache-dir "numpy<2.0.0"

cd "$HOME/DinoDental"

# Load secrets if present
if [ -f "$HOME/.secrets.env" ]; then
    source "$HOME/.secrets.env"
fi
export HF_TOKEN="${HF_TOKEN:-${Hugging_face}}"

# 2. Setup dataset symlinks
mkdir -p "$HOME/DinoDental/data"
mkdir -p "/scratch/alexgp008/yolo_views"
ln -sfn "/scratch/alexgp008/yolo_views" "$HOME/DinoDental/data/yolo_views"
ln -sfn "/scratch/alexgp008/IOP-Compass" "$HOME/DinoDental/data/IOP-Compass"

# 3. Launch Bicubic Upscaling Evaluation
echo "[*] Launching YOLO26m Upscaled Evaluation (640 -> 1024 bicubic)..."
python tools/evaluate_upscaled_views.py --downscale-res 640 --upscale-res 1024 --interpolation cubic --batch 8 --half
