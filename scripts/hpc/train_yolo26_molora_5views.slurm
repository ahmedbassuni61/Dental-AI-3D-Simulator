#!/bin/bash
#SBATCH --job-name=molora_5v
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/train_yolo26_5views_%j.out
#SBATCH --error=logs/train_yolo26_5views_%j.err

set -e
mkdir -p logs runs/train_molora/stage3_5views_unfrozen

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

STAGE2_WEIGHTS="$HOME/DinoDental/runs/train_molora/stage2_unfrozen/weights/best.pt"
DATA_5VIEWS="/scratch/alexgp008/yolo_unified_5views/data.yaml"

if [ ! -f "$STAGE2_WEIGHTS" ]; then
    echo "[!] Error: Stage 2 champion checkpoint not found at $STAGE2_WEIGHTS"
    exit 1
fi

# 3. Ensure 5-View Unified Dataset is Prepared
if [ ! -f "$DATA_5VIEWS" ]; then
    echo "================================================================================="
    echo "   GENERATING 5-VIEW UNIFIED DATASET (4,000 TRAIN / 500 VAL / 500 TEST IMAGES)"
    echo "================================================================================="
    python scripts/prepare_dataset.py \
        --raw-dir /scratch/alexgp008/IOP-Compass \
        --output-dir /scratch/alexgp008/yolo_unified_5views \
        --view-mode unified \
        --n-train 800 \
        --n-val 100 \
        --n-test 100
fi

echo "================================================================================="
echo "   YOLO26-MoLoRA STAGE 3: 5-VIEW SURGICAL EXPANSION & DIFFERENTIAL FINE-TUNING"
echo "   Stage 2 Base: ${STAGE2_WEIGHTS}"
echo "   Dataset:      ${DATA_5VIEWS}"
echo "   Node: $(hostname) | Job ID: ${SLURM_JOB_ID} | GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "================================================================================="

# Disable Ultralytics default image logging; clean custom telemetry runs in-process
python -c "from ultralytics.utils import SETTINGS; SETTINGS['wandb'] = False" || true

python tools/training/train_yolo26_molora_5views.py \
    --weights "$STAGE2_WEIGHTS" \
    --data "$DATA_5VIEWS" \
    --num-experts 5 \
    --top-k 2 \
    --epochs 40 \
    --batch 4 \
    --imgsz 1024 \
    --lr 0.0001 \
    --unfreeze-from 4 \
    --project-dir "$HOME/DinoDental/runs/train_molora/stage3_5views_unfrozen" \
    --device 0

echo ""
echo "[+] Stage 3 (5-View MoLoRA) Training & W&B Telemetry Finished Successfully!"
