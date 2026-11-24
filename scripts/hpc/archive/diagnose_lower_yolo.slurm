#!/bin/bash
#SBATCH --job-name=diag_lower
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/diag_lower_%j.out
#SBATCH --error=logs/diag_lower_%j.err

set -e
mkdir -p logs runs/lower_yolo_failures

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
echo "   LOWER ARCH YOLO DIAGNOSTIC EVALUATION (RAW vs POST-PROCESSED at conf=0.15)"
echo "   Node: $(hostname) | Job: ${SLURM_JOB_ID}"
echo "================================================================================="

python tools/benchmarks/diagnose_lower_yolo_errors.py \
    --weights weights/yolo_views/lower/best.pt \
    --data-dir /scratch/alexgp008/yolo_views/lower \
    --output-dir runs/lower_yolo_failures \
    --report-json runs/lower_yolo_diagnosis.json \
    --conf 0.15 \
    --imgsz 1024 \
    --device 0

echo "[+] Lower Arch Diagnostic Evaluation Job Complete!"
