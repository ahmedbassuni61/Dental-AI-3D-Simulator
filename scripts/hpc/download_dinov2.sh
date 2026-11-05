#!/bin/bash
# ==============================================================================
# DinoDental: Download & Setup DINOv2 Backbone and Checkpoints on HPC
# ==============================================================================
set -e

echo "===================================================================="
echo "🦖 Downloading and Configuring DINOv2 ViT-Base Backbone"
echo "===================================================================="

# 1. Activate Conda Environment safely
if [ -f "/nfs/slurm/conda/etc/profile.d/conda.sh" ]; then
    source "/nfs/slurm/conda/etc/profile.d/conda.sh"
elif [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
elif [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/anaconda3/etc/profile.d/conda.sh"
elif [ -f "/opt/conda/etc/profile.d/conda.sh" ]; then
    source "/opt/conda/etc/profile.d/conda.sh"
else
    eval "$(conda shell.bash hook 2>/dev/null)" || true
fi

conda activate "$HOME/envs/dinodental" 2>/dev/null || true
export PATH="$HOME/envs/dinodental/bin:$PATH"

cd "$HOME/DinoDental"

mkdir -p "$HOME/dinov2" "$HOME/ckpts"

python tools/setup_dinov2.py \
    --models dinov2_vitb14 \
    --repo-dir "$HOME/dinov2" \
    --weights-dir "$HOME/ckpts"

echo "===================================================================="
echo "✅ DINOv2 Backbone Ready at: $HOME/dinov2"
echo "✅ Pretrained Weights at:    $HOME/ckpts/dinov2_vitb14_pretrain.pth"
echo "===================================================================="
