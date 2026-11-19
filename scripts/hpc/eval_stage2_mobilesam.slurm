#!/bin/bash
#SBATCH --job-name=eval_stg2_dsc
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=logs/eval_stage2_mobilesam_dsc_%j.out
#SBATCH --error=logs/eval_stage2_mobilesam_dsc_%j.err

set -e
mkdir -p logs runs/mobilesam_eval

export PATH="$HOME/envs/dinodental/bin:$PATH"
export PYTHONPATH="$HOME/DinoDental/src:$HOME/DinoDental:$PYTHONPATH"
export PYTHONNOUSERSITE=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

cd "$HOME/DinoDental"

echo "================================================================================="
echo "   DINODENTAL STAGE 2 (UNFROZEN BACKBONE) MOBILESAM DSC BENCHMARK"
echo "   Node: $(hostname) | Job ID: ${SLURM_JOB_ID} | GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "   Weights: runs/train_molora/stage2_unfrozen/weights/best.pt"
echo "================================================================================="

python tools/benchmarks/evaluate_mobilesam_dsc.py \
    --weights runs/train_molora/stage2_unfrozen/weights/best.pt \
    --sam-weights weights/sam/mobile_sam.pt \
    --out-prefix molora_stage2_unfrozen \
    --postproc \
    --compare-postproc \
    --device 0

echo ""
echo "[+] Stage 2 MobileSAM DSC Benchmark Successfully Completed!"
