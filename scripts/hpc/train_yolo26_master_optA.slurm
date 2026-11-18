#!/bin/bash
#SBATCH --job-name=moe_optA
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/train_yolo26_master_optA_%j.out
#SBATCH --error=logs/train_yolo26_master_optA_%j.err

set -e
mkdir -p logs runs/train_moe/optA_front weights/yolo_views

# 1. Load Secrets & Credentials (GitHub, W&B, HF)
if [ -f "$HOME/.secrets.env" ]; then
    source "$HOME/.secrets.env"
    echo "[+] Loaded credentials from $HOME/.secrets.env"
fi

# Ensure Weights & Biases telemetry is enabled
export WANDB_PROJECT="DinoDental"
if [ -n "$WANDB_API_KEY" ]; then
    export WANDB_MODE="online"
    echo "[+] W&B Online Mode Enabled (Project: DinoDental)"
else
    echo "[!] WANDB_API_KEY not set. Check ~/.secrets.env"
fi

# 2. Activate Python / Conda Environment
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
export PYTHONPATH="$HOME/DinoDental/src:$HOME/DinoDental:$PYTHONPATH"
export PYTHONNOUSERSITE=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
python -m pip install --no-cache-dir "numpy<2.0.0" wandb

cd "$HOME/DinoDental"

echo "================================================================================="
echo "   YOLO26-MASTER (ES-MoE) OPTION A TRAINING: SINGLE-VIEW WARM-START"
echo "   Node: $(hostname) | Job ID: ${SLURM_JOB_ID} | GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "   Weights & Biases Dashboard: https://wandb.ai/alexgp008/DinoDental"
echo "================================================================================="

# 3. Step 1: Generate Option A MoE Warm-Start Weights (Single Front Checkpoint)
echo ""
echo ">>> [1/2] Converting Frontal Checkpoint to YOLO26-Master MoE Format (Option A)..."
python tools/training/convert_yolo26_to_master.py \
    --mode single \
    --dense-weights weights/yolo_views/front/best.pt \
    --out-weights weights/yolo_views/yolo26m_master_moe_optA.pt \
    --num-experts 4 \
    --perturbation-std 0.02

# 4. Step 2: Execute YOLO26-Master MoE Training with Live W&B Telemetry
echo ""
echo ">>> [2/2] Launching Training with Dynamic ES-MoE + Wisdom-Weighted Focal Loss..."
python tools/training/train_yolo26_master.py \
    --option optA \
    --view front \
    --cfg configs/yolo_views/yolo26m_master_moe.yaml \
    --weights weights/yolo_views/yolo26m_master_moe_optA.pt \
    --epochs 150 \
    --patience 30 \
    --cos-lr \
    --batch 4 \
    --imgsz 1024 \
    --wisdom-boost \
    --wisdom-weight 2.5 \
    --focal-gamma 1.5 \
    --mosaic 0.2 \
    --close-mosaic 50 \
    --mixup 0.0 \
    --erasing 0.20 \
    --degrees 12.0 \
    --scale 0.20 \
    --translate 0.15 \
    --project-dir "$HOME/DinoDental/runs/train_moe/optA_front" \
    --run-name "yolo26m_master_optA_front_${SLURM_JOB_ID}" \
    --device 0

echo ""
echo "[+] Option A (Single-View Warm-Start) Training Successfully Completed!"
