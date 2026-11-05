#!/bin/bash
#SBATCH --job-name=eval_caries             # Job name
#SBATCH --gres=gpu:1                       # 1 GPU slice (NVIDIA A100 MIG 20GB)
#SBATCH --cpus-per-task=5                  # Max allowed CPU cores per task
#SBATCH --mem=24G                          # Max allowed memory per task
#SBATCH --time=01:00:00                    # Walltime (1 hour sufficient for evaluation)
#SBATCH --output=logs/caries_eval_%j.out   # Standard output log
#SBATCH --error=logs/caries_eval_%j.err    # Standard error log

set -e
mkdir -p logs

# 1. Activate Conda Environment safely (non-interactive shell hook)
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

# Direct fallback: Prepend environment bin to PATH to guarantee correct Python
export PATH="$HOME/envs/dinodental/bin:$PATH"
export PYTHONNOUSERSITE=1

cd "$HOME/DinoDental"

# Load secrets if present
if [ -f "$HOME/.secrets.env" ]; then
    source "$HOME/.secrets.env"
fi
export HF_TOKEN="${HF_TOKEN:-${Hugging_face}}"

# 2. Path Configurations
export DINOV3_PATH="$HOME/dinov3"
export PRETRAINED_CKPT="$HOME/ckpts/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"
export DATASET_ROOT="$HOME/data/caries/Benchmarking Dataset"
export CLEAN_COCO="$HOME/data/caries_coco"
export PYTHONPATH="$HOME/DinoDental/detection:$HOME/DinoDental:$PYTHONPATH"

if [ ! -d "$DATASET_ROOT" ] && [ -d "$HOME/data/caries" ]; then
    export DATASET_ROOT="$HOME/data/caries"
fi

CONFIG="detection/projects/ViTDet/dinov3/caxries/zenodo_caries_dinov3b_fasterrcnn.py"
WORK_DIR="work_dirs/dinov3b_caries_zenodo"

# 3. Run Benchmark Evaluation
echo "[*] Using Python: $(which python)"
echo "[*] Evaluating DINOv3 Caries Model..."
python tools/evaluate_zenodo_caries.py \
    --config "$CONFIG" \
    --work-dir "$WORK_DIR"
