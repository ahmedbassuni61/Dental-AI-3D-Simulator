#!/bin/bash
#SBATCH --job-name=eval_caries             # Job name
#SBATCH --gres=gpu:1                       # 1 GPU slice (NVIDIA A100 MIG 20GB)
#SBATCH --cpus-per-task=5                  # Max allowed CPU cores per task
#SBATCH --mem=24G                          # Max allowed memory per task
#SBATCH --time=01:00:00                    # Walltime (1 hour sufficient for evaluation)
#SBATCH --output=caries_eval_%j.out        # Standard output log
#SBATCH --error=caries_eval_%j.err         # Standard error log

set -e

# 1. Activate Conda Environment safely
CONDA_BASE=$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")
if [ -f "$CONDA_BASE/etc/profile.d/conda.sh" ]; then
    source "$CONDA_BASE/etc/profile.d/conda.sh"
elif [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/anaconda3/etc/profile.d/conda.sh"
else
    source ~/.bashrc || true
fi

conda activate "$HOME/envs/dinodental" 2>/dev/null || source activate "$HOME/envs/dinodental"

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
echo "[*] Evaluating DINOv3 Caries Model..."
python tools/evaluate_zenodo_caries.py \
    --config "$CONFIG" \
    --work-dir "$WORK_DIR"
