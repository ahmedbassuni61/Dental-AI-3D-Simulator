#!/bin/bash
#SBATCH --job-name=kfold_cv
#SBATCH --partition=main
#SBATCH --nodelist=gpu3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=48:00:00
#SBATCH --output=/nfs/slurm/alexgp008/DinoDental/logs/kfold_cv_%j.out
#SBATCH --error=/nfs/slurm/alexgp008/DinoDental/logs/kfold_cv_%j.err

set -e

mkdir -p /nfs/slurm/alexgp008/DinoDental/logs \
         /nfs/slurm/alexgp008/DinoDental/runs/kfold \
         /nfs/slurm/alexgp008/DinoDental/runs/kfold_summary \
         /scratch/alexgp008/DinoDental_runs/kfold

# Activate DinoDental Conda Environment
export PATH="/nfs/slurm/alexgp008/envs/dinodental/bin:$PATH"
export PYTHONNOUSERSITE=1
export PYTHONPATH="/nfs/slurm/alexgp008/DinoDental/src:$PYTHONPATH"

cd /nfs/slurm/alexgp008/DinoDental

echo "================================================================================="
echo "   DINODENTAL 5-FOLD CROSS-VALIDATION + FROZEN MOBILESAM PIPELINE"
echo "   Node: $(hostname) | Time Limit: 48:00:00 | Date: $(date)"
echo "   Pinned strictly to compute node: gpu3"
echo "================================================================================="

# Step 1: Ensure K-Fold Splits are present (idempotent)
echo "[*] Step 1: Checking K-Fold split manifests..."
python tools/data_prep/generate_kfold_splits.py \
    --yolo-dir /scratch/alexgp008/yolo_views \
    --out-dir /scratch/alexgp008/yolo_views/kfold \
    --n-splits 5 \
    --seed 42

# Step 2: Run Full Cross-Validation across Upper, Lower, and Front Views sequentially
echo "[*] Step 2: Executing 5-Fold Cross-Validation across views (upper -> lower -> front)..."
python tools/benchmarks/cross_validate_pipeline.py \
    --views upper lower front \
    --n-splits 5 \
    --epochs 150 \
    --patience 15 \
    --batch 8 \
    --imgsz 1024 \
    --device 0 \
    --base-model yolo26m.pt \
    --sam-weights mobile_sam.pt \
    --raw-iop-dir /scratch/alexgp008/IOP-Compass \
    --kfold-dir /scratch/alexgp008/yolo_views/kfold \
    --scratch-run-dir /scratch/alexgp008/DinoDental_runs/kfold \
    --summary-dir /nfs/slurm/alexgp008/DinoDental/runs/kfold_summary \
    --wisdom-boost \
    --wisdom-weight 2.5 \
    --focal-gamma 1.5

echo "================================================================================="
echo "   5-FOLD CROSS-VALIDATION PIPELINE COMPLETED SUCCESSFULLY ON GPU3"
echo "   Finished at: $(date)"
echo "================================================================================="
