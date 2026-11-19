#!/bin/bash
#SBATCH --job-name=eval_view_cls
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --output=logs/eval_view_classifier_%j.out
#SBATCH --error=logs/eval_view_classifier_%j.err

set -e
mkdir -p logs runs/mobilesam_eval

export PATH="$HOME/envs/dinodental/bin:$PATH"
export PYTHONPATH="$HOME/DinoDental/src:$HOME/DinoDental:$PYTHONPATH"
export PYTHONNOUSERSITE=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

cd "$HOME/DinoDental"

echo "================================================================================="
echo "   DINODENTAL: BENCHMARK VIEW CLASSIFIER (view.pt) + 3 SEPARATE YOLO + MOBILESAM"
echo "   Node: $(hostname) | Job ID: ${SLURM_JOB_ID} | GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "================================================================================="

python tools/benchmarks/evaluate_pipeline_with_view_classifier.py \
    --view-classifier-weights weights/view_classifier/view.pt \
    --weights-dir weights/yolo_views \
    --sam-weights weights/sam/mobile_sam.pt \
    --max-patients 100 \
    --imgsz 1024 \
    --device 0 \
    --out-prefix baseline_with_view_classifier

echo ""
echo "[+] Evaluation with View Classifier Finished Successfully!"
