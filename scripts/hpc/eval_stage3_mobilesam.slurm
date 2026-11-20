#!/bin/bash
#SBATCH --job-name=eval_5v_dsc
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=logs/eval_stage3_5views_dsc_%j.out
#SBATCH --error=logs/eval_stage3_5views_dsc_%j.err

set -e
mkdir -p logs runs/mobilesam_eval

export PATH="$HOME/envs/dinodental/bin:$PATH"
export PYTHONPATH="$HOME/DinoDental/src:$HOME/DinoDental:$PYTHONPATH"
export PYTHONNOUSERSITE=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

cd "$HOME/DinoDental"

WEIGHTS="runs/train_molora/stage3_5views_unfrozen/weights/best.pt"

if [ ! -f "$WEIGHTS" ]; then
    echo "[!] Error: Stage 3 weights not found at $WEIGHTS"
    exit 1
fi

echo "================================================================================="
echo "   DINODENTAL STAGE 3 (5-VIEW MoLoRA) MOBILESAM DSC BENCHMARK ON 3-VIEW COHORT"
echo "   Weights: ${WEIGHTS}"
echo "   Comparing against Stage 2 Champion (94.62% Mean DSC Baseline)"
echo "   Node: $(hostname) | Job ID: ${SLURM_JOB_ID} | GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "================================================================================="

python tools/benchmarks/evaluate_mobilesam_dsc.py \
    --weights "$WEIGHTS" \
    --views front lower upper right left \
    --test-dir /scratch/alexgp008/yolo_unified_5views/images/test \
    --sam-weights weights/sam/mobile_sam.pt \
    --out-prefix molora_stage3_5views \
    --postproc \
    --compare-postproc \
    --device 0

echo ""
echo "[+] Stage 3 MobileSAM DSC Benchmark Successfully Completed!"
