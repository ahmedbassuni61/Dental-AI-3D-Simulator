#!/bin/bash
#SBATCH --job-name=seq_yolo26
#SBATCH --nodelist=gpu3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/train_eval_seq_%j.out
#SBATCH --error=logs/train_eval_seq_%j.err

set -e
mkdir -p logs runs/train_scratch runs/mobilesam_eval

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

EPOCHS=200
PATIENCE=15
BATCH=8
IMGSZ=1024
DEVICE=0
BASE_MODEL="yolo26m.pt"
WISDOM_WEIGHT=2.5
FOCAL_GAMMA=1.5

echo "================================================================================="
echo "   STARTING END-TO-END PRODUCTION YOLO26m PIPELINE (TRAIN -> EVAL -> REPORT)"
echo "   Target Node: $(hostname) | Epochs: ${EPOCHS} | Resolution: ${IMGSZ}x${IMGSZ}"
echo "   Wisdom-Weighted Focal Loss: Enabled (Weight=${WISDOM_WEIGHT}x, Gamma=${FOCAL_GAMMA})"
echo "   Max Walltime: 24:00:00"
echo "================================================================================="

# =====================================================================
# STEP 1: LOWER ARCH (TRAIN -> EVAL TEST SET)
# =====================================================================
echo ""
echo ">>> [STAGE 1/4] LOWER ARCH: Training YOLO26m for ${EPOCHS} epochs with Wisdom-Weighted Focal Loss..."
python tools/training/train_yolo_view.py \
    --view lower \
    --epochs ${EPOCHS} \
    --patience ${PATIENCE} \
    --batch ${BATCH} \
    --imgsz ${IMGSZ} \
    --device ${DEVICE} \
    --base-model ${BASE_MODEL} \
    --wisdom-boost \
    --wisdom-weight ${WISDOM_WEIGHT} \
    --focal-gamma ${FOCAL_GAMMA}

echo ">>> [STAGE 1/4] LOWER ARCH: Evaluating MobileSAM DSC on test cohort..."
python tools/benchmarks/evaluate_mobilesam_dsc.py --views lower --weights runs/train_scratch/lower/best.pt --device ${DEVICE}

# =====================================================================
# STEP 2: FRONTAL VIEW (TRAIN -> EVAL TEST SET)
# =====================================================================
echo ""
echo ">>> [STAGE 2/4] FRONTAL VIEW: Training YOLO26m for ${EPOCHS} epochs with Wisdom-Weighted Focal Loss..."
python tools/training/train_yolo_view.py \
    --view front \
    --epochs ${EPOCHS} \
    --patience ${PATIENCE} \
    --batch ${BATCH} \
    --imgsz ${IMGSZ} \
    --device ${DEVICE} \
    --base-model ${BASE_MODEL} \
    --wisdom-boost \
    --wisdom-weight ${WISDOM_WEIGHT} \
    --focal-gamma ${FOCAL_GAMMA}

echo ">>> [STAGE 2/4] FRONTAL VIEW: Evaluating MobileSAM DSC on test cohort..."
python tools/benchmarks/evaluate_mobilesam_dsc.py --views front --weights runs/train_scratch/front/best.pt --device ${DEVICE}

# =====================================================================
# STEP 3: UPPER ARCH (TRAIN -> EVAL TEST SET)
# =====================================================================
echo ""
echo ">>> [STAGE 3/4] UPPER ARCH: Training YOLO26m for ${EPOCHS} epochs with Wisdom-Weighted Focal Loss..."
python tools/training/train_yolo_view.py \
    --view upper \
    --epochs ${EPOCHS} \
    --patience ${PATIENCE} \
    --batch ${BATCH} \
    --imgsz ${IMGSZ} \
    --device ${DEVICE} \
    --base-model ${BASE_MODEL} \
    --wisdom-boost \
    --wisdom-weight ${WISDOM_WEIGHT} \
    --focal-gamma ${FOCAL_GAMMA}

echo ">>> [STAGE 3/4] UPPER ARCH: Evaluating MobileSAM DSC on test cohort..."
python tools/benchmarks/evaluate_mobilesam_dsc.py --views upper --weights runs/train_scratch/upper/best.pt --device ${DEVICE}

# =====================================================================
# STEP 4: FINAL MULTI-VIEW BENCHMARK REPORT
# =====================================================================
echo ""
echo ">>> [STAGE 4/4] GENERATING FINAL COMPARISON REPORT VS PAPER..."
python tools/benchmarks/generate_final_comparison.py

echo ""
echo "[+] Full 3-View Production Pipeline completed successfully!"
