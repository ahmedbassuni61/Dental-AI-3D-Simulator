#!/bin/bash
#SBATCH --job-name=train_wisdom
#SBATCH --nodelist=gpu3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/train_wisdom_%j.out
#SBATCH --error=logs/train_wisdom_%j.err

set -e
mkdir -p logs runs/finetune_lower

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
python -m pip install --no-cache-dir "numpy<2.0.0" wandb huggingface_hub || true

cd "$HOME/DinoDental"

echo "[*] Launching YOLO26m Lower Arch Fine-Tuning on $(hostname)..."
python tools/train_lower_wisdom_weighted.py --epochs 50 --batch 8 --imgsz 1024 --device 0

echo "[*] Fine-tuning finished. Launching automated MobileSAM DSC benchmark on new model..."
# Temporarily symlink or pass best model to MobileSAM evaluation
python tools/evaluate_mobilesam_dsc.py --views lower --device 0
