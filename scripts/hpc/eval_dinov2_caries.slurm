#!/bin/bash
#SBATCH --job-name=eval_dinov2             # Job name
#SBATCH --gres=gpu:1                       # 1 GPU slice (NVIDIA A100 MIG 20GB)
#SBATCH --cpus-per-task=5                  # Max allowed CPU cores per task
#SBATCH --mem=24G                          # Max allowed memory per task
#SBATCH --time=01:00:00                    # Walltime (1 hour sufficient for evaluation)
#SBATCH --output=logs/caries_dinov2_eval_%j.out   # Standard output log
#SBATCH --error=logs/caries_dinov2_eval_%j.err    # Standard error log

set -e
mkdir -p logs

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

# Direct fallback: Prepend environment bin to PATH to guarantee correct Python
export PATH="$HOME/envs/dinodental/bin:$PATH"
export PYTHONNOUSERSITE=1

cd "$HOME/DinoDental"

# Load secrets if present
if [ -f "$HOME/.secrets.env" ]; then
    source "$HOME/.secrets.env"
fi
export HF_TOKEN="${HF_TOKEN:-${Hugging_face}}"

# 2. Path Configurations & Symlinks
mkdir -p "$HOME/DinoDental/data"
ln -sfn "$HOME/data/caries" "$HOME/DinoDental/data/caries"
ln -sfn "$HOME/data/caries_coco" "$HOME/DinoDental/data/caries_coco"
ln -sfn "$HOME/dinov2" "$HOME/DinoDental/dinov2"
ln -sfn "$HOME/ckpts" "$HOME/DinoDental/ckpts"

if [ ! -d "$HOME/DinoDental/data/caries/Benchmarking Dataset" ]; then
    ln -sfn "$HOME/DinoDental/data/caries" "$HOME/DinoDental/data/caries/Benchmarking Dataset"
fi

export DINOV2_PATH="$HOME/dinov2"
export PYTHONPATH="$HOME/DinoDental/detection:$HOME/DinoDental:$PYTHONPATH"

CONFIG="detection/projects/ViTDet/dinov3/caxries/zenodo_caries_dinov2b_fasterrcnn.py"
WORK_DIR="${1:-work_dirs/dinov2b_caries_zenodo_b8}"
if [ ! -d "$WORK_DIR" ] && [ -d "work_dirs/dinov2b_caries_zenodo" ]; then
    WORK_DIR="work_dirs/dinov2b_caries_zenodo"
fi

# 3. Run Benchmark Evaluation
echo "[*] Using Python: $(which python)"
echo "[*] Evaluating DINOv2 Caries Model..."
python tools/evaluate_zenodo_caries.py \
    --config "$CONFIG" \
    --work-dir "$WORK_DIR" \
    --hf-subfolder "dinov2b_caries_b8"
