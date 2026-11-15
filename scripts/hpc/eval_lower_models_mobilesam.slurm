#!/bin/bash
#SBATCH --job-name=eval_lower_sam
#SBATCH --nodelist=gpu1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/eval_lower_sam_%j.out
#SBATCH --error=logs/eval_lower_sam_%j.err

set -e
mkdir -p logs runs/mobilesam_eval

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

echo "=========================================================================="
echo " [1/3] Benchmarking Baseline Lower Arch (mosaic: 0.5, never closed)"
echo "=========================================================================="
python tools/benchmarks/evaluate_mobilesam_dsc.py \
    --views lower \
    --weights weights/yolo_views/lower/best.pt \
    --imgsz 1024 \
    --compare-postproc \
    --out-prefix baseline_lower \
    --device 0

echo "=========================================================================="
echo " [2/3] Benchmarking Experiment A: Zero Mosaic Lower Arch (mosaic: 0.0)"
echo "=========================================================================="
python tools/benchmarks/evaluate_mobilesam_dsc.py \
    --views lower \
    --weights runs/train_scratch/lower_no_mosaic/best.pt \
    --imgsz 1024 \
    --compare-postproc \
    --out-prefix no_mosaic_lower \
    --device 0

echo "=========================================================================="
echo " [3/3] Benchmarking Experiment B: Gentle Mosaic Lower Arch (mosaic: 0.2, close: 50)"
echo "=========================================================================="
python tools/benchmarks/evaluate_mobilesam_dsc.py \
    --views lower \
    --weights runs/train_scratch/lower_gentle_mosaic/best.pt \
    --imgsz 1024 \
    --compare-postproc \
    --out-prefix gentle_mosaic_lower \
    --device 0

echo "[+] All 3 MobileSAM DSC evaluations completed successfully!"
