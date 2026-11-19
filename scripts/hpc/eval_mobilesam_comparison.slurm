#!/bin/bash
#SBATCH --job-name=eval_dsc
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/eval_mobilesam_dsc_%j.out
#SBATCH --error=logs/eval_mobilesam_dsc_%j.err

set -e
mkdir -p logs runs/mobilesam_eval

export PATH="$HOME/envs/dinodental/bin:$PATH"
export PYTHONPATH="$HOME/DinoDental/src:$HOME/DinoDental:$PYTHONPATH"
export PYTHONNOUSERSITE=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

cd "$HOME/DinoDental"

echo "================================================================================="
echo "   DINODENTAL COMPREHENSIVE END-TO-END MOBILESAM DSC BENCHMARK"
echo "   Node: $(hostname) | Job ID: ${SLURM_JOB_ID} | GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "================================================================================="

# Benchmark 1: Old 3-Model Disjoint Pipeline + MobileSAM
echo ""
echo ">>> [1/3] Benchmarking Baseline: View Classifier + 3 Separate YOLO Models + MobileSAM..."
python tools/benchmarks/evaluate_mobilesam_dsc.py \
    --weights-dir weights/yolo_views \
    --sam-weights weights/sam/mobile_sam.pt \
    --out-prefix baseline_3models \
    --postproc \
    --compare-postproc \
    --device 0

# Benchmark 2: Stage 1 MoLoRA (Frozen Backbone) + MobileSAM
if [ -f "runs/train_molora/unified_3expert/weights/best.pt" ]; then
    echo ""
    echo ">>> [2/3] Benchmarking Stage 1: MoLoRA (Frozen Backbone) + MobileSAM..."
    python tools/benchmarks/evaluate_mobilesam_dsc.py \
        --weights runs/train_molora/unified_3expert/weights/best.pt \
        --sam-weights weights/sam/mobile_sam.pt \
        --out-prefix molora_stage1_frozen \
        --postproc \
        --compare-postproc \
        --device 0
fi

# Benchmark 3: Stage 2 MoLoRA (Unfrozen Backbone) + MobileSAM
if [ -f "runs/train_molora/stage2_unfrozen/weights/best.pt" ]; then
    echo ""
    echo ">>> [3/3] Benchmarking Stage 2: MoLoRA (Unfrozen Backbone) + MobileSAM..."
    python tools/benchmarks/evaluate_mobilesam_dsc.py \
        --weights runs/train_molora/stage2_unfrozen/weights/best.pt \
        --sam-weights weights/sam/mobile_sam.pt \
        --out-prefix molora_stage2_unfrozen \
        --postproc \
        --compare-postproc \
        --device 0
fi

echo ""
echo "[+] All MobileSAM DSC Benchmarks Successfully Completed!"
