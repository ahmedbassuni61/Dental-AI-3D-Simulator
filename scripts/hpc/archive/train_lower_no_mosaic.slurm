#!/bin/bash
#SBATCH --job-name=tr_no_mos
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/train_lower_no_mosaic_%j.out
#SBATCH --error=logs/train_lower_no_mosaic_%j.err

set -e
mkdir -p logs runs/train_scratch/lower_no_mosaic runs/mobilesam_eval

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

cd "$HOME/DinoDental"

echo "================================================================================="
echo "   EXPERIMENT A: LOWER ARCH TRAINING WITH MOSAIC=0.0 (NO MOSAIC FROM EPOCH 1)"
echo "   Node: $(hostname) | Job: ${SLURM_JOB_ID}"
echo "================================================================================="

# 1. Train YOLO26m without Mosaic
python tools/training/train_yolo_view.py \
    --view lower \
    --epochs 100 \
    --patience 15 \
    --batch 8 \
    --imgsz 1024 \
    --base-model yolo26m.pt \
    --wisdom-boost \
    --wisdom-weight 2.5 \
    --focal-gamma 1.5 \
    --mosaic 0.0 \
    --close-mosaic 0 \
    --mixup 0.0 \
    --erasing 0.20 \
    --degrees 12.0 \
    --scale 0.20 \
    --translate 0.15 \
    --run-name no_mosaic_run \
    --project-dir runs/train_scratch/lower_no_mosaic \
    --device 0

echo ""
echo ">>> [Stage 1/2] YOLO Diagnostic Evaluation on 100 Test Cases..."
python tools/benchmarks/diagnose_lower_yolo_errors.py \
    --weights runs/train_scratch/lower_no_mosaic/best.pt \
    --data-dir /scratch/alexgp008/yolo_views/lower \
    --output-dir runs/train_scratch/lower_no_mosaic/failures \
    --report-json runs/train_scratch/lower_no_mosaic/diagnosis.json \
    --conf 0.15 \
    --imgsz 1024 \
    --device 0

echo ""
echo ">>> [Stage 2/2] Full Pipeline MobileSAM DSC Evaluation..."
python tools/benchmarks/evaluate_mobilesam_dsc.py \
    --views lower \
    --weights runs/train_scratch/lower_no_mosaic/best.pt \
    --imgsz 1024 \
    --compare-postproc \
    --out-prefix lower_no_mosaic \
    --device 0

echo "[+] Experiment A (No Mosaic) Complete!"
