#!/bin/bash
#SBATCH --job-name=molora_3exp
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/train_yolo26_molora_%j.out
#SBATCH --error=logs/train_yolo26_molora_%j.err

set -e
mkdir -p logs runs/train_molora/unified_3expert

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
echo "   YOLO26-MoLoRA MULTI-VIEW CLINICAL TRAINING: 3 VIEW SPECIALISTS (U/L/F)"
echo "   Node: $(hostname) | Job ID: ${SLURM_JOB_ID} | GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "   Weights & Biases Dashboard: https://wandb.ai/alexgp008/DinoDental"
echo "================================================================================="

# Step 1: Ensure Unified Multi-View Dataset is Compiled
if [ ! -f "/scratch/alexgp008/yolo_unified/data.yaml" ]; then
    echo ">>> [1/2] Compiling Unified Multi-View Dataset (2400 train, 300 val images)..."
    python tools/data/fast_unify.py
else
    echo ">>> [1/2] Unified Multi-View Dataset already compiled at /scratch/alexgp008/yolo_unified"
fi

# Step 2: Execute YOLO26-MoLoRA Training
echo ""
echo ">>> [2/2] Launching MoLoRA (3 Experts: Upper, Lower, Front) Multi-View Training..."
python tools/training/train_yolo26_molora.py \
    --base-weights weights/yolo_views/upper/best.pt \
    --data /scratch/alexgp008/yolo_unified/data.yaml \
    --num-experts 3 \
    --top-k 2 \
    --r 16 \
    --alpha 32 \
    --lr 0.001 \
    --epochs 100 \
    --batch 4 \
    --imgsz 1024 \
    --wisdom-boost \
    --project-dir "$HOME/DinoDental/runs/train_molora/unified_3expert" \
    --run-name "yolo26m_molora_unified_3exp_${SLURM_JOB_ID}" \
    --device 0

echo ""
echo "[+] YOLO26-MoLoRA 3-Expert Multi-View Training Successfully Completed!"
