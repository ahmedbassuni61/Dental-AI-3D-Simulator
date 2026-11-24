#!/bin/bash
#SBATCH --job-name=tr_g_mos
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=32G
#SBATCH --time=05:00:00
#SBATCH --output=logs/train_lower_gentle_mosaic_%j.out
#SBATCH --error=logs/train_lower_gentle_mosaic_%j.err

set -e
mkdir -p logs runs/train_scratch/lower_gentle_mosaic runs/mobilesam_eval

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
python -m pip install --no-cache-dir "numpy<2.0.0"

cd "$HOME/DinoDental"

echo "================================================================================="
echo "   EXPERIMENT B: LOWER ARCH TRAINING WITH GENTLE MOSAIC=0.2, COS_LR & EPOCHS=150"
echo "   Node: $(hostname) | Job: ${SLURM_JOB_ID}"
echo "================================================================================="

# 1. Train YOLO26m with Gentle Mosaic + Cosine Decay + 150 Epochs + Patience 30
python tools/training/train_yolo_view.py \
    --view lower \
    --epochs 150 \
    --patience 30 \
    --cos-lr \
    --batch 8 \
    --imgsz 1024 \
    --base-model yolo26m.pt \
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
    --run-name gentle_mosaic_run \
    --project-dir "$HOME/DinoDental/runs/train_scratch/lower_gentle_mosaic" \
    --device 0

echo ""
echo ">>> [Stage 1/2] YOLO Diagnostic Evaluation on 100 Test Cases..."
python tools/benchmarks/diagnose_lower_yolo_errors.py \
    --weights runs/train_scratch/lower_gentle_mosaic/best.pt \
    --data-dir /scratch/alexgp008/yolo_views/lower \
    --output-dir runs/train_scratch/lower_gentle_mosaic/failures \
    --report-json runs/train_scratch/lower_gentle_mosaic/diagnosis.json \
    --conf 0.15 \
    --imgsz 1024 \
    --device 0

echo ""
echo ">>> [Stage 2/2] Full Pipeline MobileSAM DSC Evaluation..."
python tools/benchmarks/evaluate_mobilesam_dsc.py \
    --views lower \
    --weights runs/train_scratch/lower_gentle_mosaic/best.pt \
    --imgsz 1024 \
    --compare-postproc \
    --out-prefix lower_gentle_mosaic \
    --device 0

echo "[+] Experiment B (Gentle Mosaic close_mosaic=50) Complete!"
