#!/bin/bash
#SBATCH --job-name=wb_test1ep
#SBATCH --nodelist=gpu3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/test_wb_1epoch_%j.out
#SBATCH --error=logs/test_wb_1epoch_%j.err

set -e
mkdir -p logs runs/train_scratch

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
python -m pip install --no-cache-dir "numpy<2.0.0" wandb huggingface_hub || true

cd "$HOME/DinoDental"

echo "================================================================================="
echo "   TESTING WEIGHTS & BIASES TELEMETRY (1 EPOCH RUN WITH WISDOM FOCAL LOSS)"
echo "   Node: $(hostname) | Epochs: 1 | Batch: 8 | Resolution: 1024x1024"
echo "================================================================================="

python tools/train_yolo_view.py \
    --view lower \
    --epochs 1 \
    --batch 8 \
    --imgsz 1024 \
    --device 0 \
    --base-model yolo26m.pt \
    --wisdom-boost \
    --wisdom-weight 2.5 \
    --focal-gamma 1.5

echo ""
echo "[+] 1-Epoch W&B Test completed successfully!"
