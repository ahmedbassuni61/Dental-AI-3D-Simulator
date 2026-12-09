#!/bin/bash
#SBATCH --job-name=dino_gradio
#SBATCH --partition=main
#SBATCH --nodelist=gpu3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --output=logs/gradio_%j.out
#SBATCH --error=logs/gradio_%j.err

set -euo pipefail
mkdir -p logs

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

if [ -f "$HOME/.secrets.env" ]; then
    source "$HOME/.secrets.env"
fi
export HF_TOKEN="${HF_TOKEN:-${Hugging_face:-}}"

export DINOV3_PATH="${DINOV3_PATH:-$HOME/dinov3}"
export DINODENTAL_TEMPLATE_DIR="${DINODENTAL_TEMPLATE_DIR:-/scratch/alexgp008/toothfairy3_templates}"
export DINODENTAL_LANDMARKS_CKPT="${DINODENTAL_LANDMARKS_CKPT:-/nfs/slurm/alexgp008/bitemark/models/final2/w/landmarks.ckpt}"
export DINODENTAL_TEETHLAND_POINTOPS_SO="${DINODENTAL_TEETHLAND_POINTOPS_SO:-/nfs/slurm/alexgp008/bitemark/submission/teethland-pointops}"
export PYTHONPATH="$HOME/DinoDental/src:$HOME/DinoDental/src/detection:$HOME/DinoDental:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"


echo "================================================================================"
echo " Launching DinoDental Clinical Gradio Web App (Public Share Link)"
echo " Node: $(hostname) | Job: ${SLURM_JOB_ID:-local} | Date: $(date)"
echo " Models: Unified 32-Class YOLO26-MoLoRA (Stage 2 Champion) + MobileSAM + DINOv3 Caries"
echo "================================================================================"

python -u app_gradio.py \
    --share \
    --device cuda:0 \
    --server-name 0.0.0.0 \
    --yolo-conf 0.15 \
    --caries-thr 0.25
