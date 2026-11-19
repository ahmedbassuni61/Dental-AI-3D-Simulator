#!/bin/bash
#SBATCH --job-name=molora_stg2
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/train_yolo26_stage2_%j.out
#SBATCH --error=logs/train_yolo26_stage2_%j.err

set -e
mkdir -p logs runs/train_molora/stage2_unfrozen

# 1. Load Secrets & Credentials
if [ -f "$HOME/.secrets.env" ]; then
    source "$HOME/.secrets.env"
fi

# 2. Activate Python / Conda Environment
export PATH="$HOME/envs/dinodental/bin:$PATH"
export PYTHONPATH="$HOME/DinoDental/src:$HOME/DinoDental:$PYTHONPATH"
export PYTHONNOUSERSITE=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

cd "$HOME/DinoDental"

STAGE1_WEIGHTS="$HOME/DinoDental/runs/train_molora/unified_3expert/weights/best.pt"

if [ ! -f "$STAGE1_WEIGHTS" ]; then
    echo "[!] Error: Stage 1 checkpoint not found at $STAGE1_WEIGHTS"
    exit 1
fi

echo "================================================================================="
echo "   YOLO26-MoLoRA STAGE 2: UNFROZEN BACKBONE DIFFERENTIAL FINE-TUNING"
echo "   Stage 1 Base: ${STAGE1_WEIGHTS}"
echo "   Node: $(hostname) | Job ID: ${SLURM_JOB_ID} | GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "================================================================================="

python tools/training/train_yolo26_molora_stage2.py \
    --weights "$STAGE1_WEIGHTS" \
    --data /scratch/alexgp008/yolo_unified/data.yaml \
    --epochs 40 \
    --batch 4 \
    --imgsz 1024 \
    --lr 0.0001 \
    --unfreeze-from 4 \
    --project-dir "$HOME/DinoDental/runs/train_molora/stage2_unfrozen" \
    --device 0

echo ""
echo "[+] Stage 2 Unfrozen MoLoRA Training Finished Successfully!"
