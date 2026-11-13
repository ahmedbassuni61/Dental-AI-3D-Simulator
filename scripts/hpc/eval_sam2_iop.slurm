#!/bin/bash
#SBATCH --job-name=eval_sam2_iop
#SBATCH --partition=main
#SBATCH --nodelist=gpu3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/eval_sam2_iop_%j.out
#SBATCH --error=logs/eval_sam2_iop_%j.err

set -euo pipefail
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
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1

cd "$HOME/DinoDental"

SAM_WEIGHTS="${1:-runs/sam2_iop_t/iop_best_sam2.1_t.pt}"
OUT_JSON="${2:-runs/mobilesam_eval/sam2t_ft_best_all3.json}"

echo "================================================================================"
echo " Fast Single-Best PostProc Evaluation (post_0.15_0.15_iou_off)"
echo " Weights: $SAM_WEIGHTS | Output: $OUT_JSON | Node: $(hostname) | Job: ${SLURM_JOB_ID:-local}"
echo "================================================================================"

python tools/sweep_postproc_thresholds.py \
    --views lower front upper \
    --max-patients 100 \
    --imgsz 1024 \
    --device 0 \
    --sam-weights "$SAM_WEIGHTS" \
    --out-json "$OUT_JSON"
