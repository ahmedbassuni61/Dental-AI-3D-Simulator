#!/bin/bash
#SBATCH --job-name=dino_gradio
#SBATCH --partition=main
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

ln -sfn "$HOME/dinov3" "$HOME/DinoDental/dinov3"
ln -sfn "$HOME/ckpts" "$HOME/DinoDental/ckpts"

export DINOV3_PATH="$HOME/dinov3"
export PYTHONPATH="$HOME/DinoDental/detection:$HOME/DinoDental/src:$HOME/DinoDental:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

if ! python -c "import gradio" >/dev/null 2>&1; then
    echo "[*] Installing Gradio (preserving numpy<2.0.0)..."
    python -m pip install --no-cache-dir "gradio>=4.44,<6" "numpy<2.0.0"
fi

echo "================================================================================"
echo " Launching DinoDental Clinical Gradio Web App (Public Share Link)"
echo " Node: $(hostname) | Job: ${SLURM_JOB_ID:-local} | Date: $(date)"
echo " Models: View-Specific YOLO26m + Untrained sam2.1_t.pt + DINOv3 Caries"
echo "================================================================================"

python -u app_gradio.py \
    --share \
    --device cuda:0 \
    --server-name 0.0.0.0 \
    --server-port 7860 \
    --yolo-conf 0.15 \
    --caries-thr 0.25
