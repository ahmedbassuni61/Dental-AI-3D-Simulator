#!/bin/bash
#SBATCH --job-name=eval_yolo_views
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/eval_yolo_views_%j.out
#SBATCH --error=logs/eval_yolo_views_%j.err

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

# Direct fallback: Prepend environment bin to PATH to guarantee correct Python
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

# 3. Prepare test split if not already prepared
if [ ! -d "/scratch/alexgp008/yolo_views/front/images/test" ]; then
    echo "[*] Converting IOP-Compass into YOLO views test split (patient-disjoint, seed=42)..."
    python scripts/prepare_dataset.py \
        --raw-dir "/scratch/alexgp008/IOP-Compass" \
        --output-dir "/scratch/alexgp008/yolo_views" \
        --view-mode views \
        --task detect \
        --skip-lateral \
        --n-train 800 --n-val 100 --n-test 100 \
        --seed 42 \
        --workers 4
fi

# 4. Run Evaluation on Front, Upper, and Lower
echo "[*] Launching YOLO26m view evaluation..."
python tools/evaluate_yolo_views.py --imgsz 1024 --batch 8 --half
