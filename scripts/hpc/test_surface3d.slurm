#!/bin/bash
#SBATCH --job-name=test_surface3d
#SBATCH --gres=gpu:1                       # 1 GPU slice (NVIDIA A100 MIG 20GB)
#SBATCH --cpus-per-task=4                  # 4 CPU cores
#SBATCH --mem=16G                          # 16GB RAM
#SBATCH --time=00:20:00                    # 20 minutes walltime
#SBATCH --output=logs/surface3d_%j.out     # Output log
#SBATCH --error=logs/surface3d_%j.err      # Error log

set -e
mkdir -p logs logs/output_3d

REPO_DIR="/nfs/slurm/alexgp008/DinoDental"
cd "$REPO_DIR"

# 1. Activate Environment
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
export PYTHONNOUSERSITE=1
export PYTHONPATH="$REPO_DIR/src:$PYTHONPATH"

# 2. Run Test
python scripts/hpc/test_surface3d.py
