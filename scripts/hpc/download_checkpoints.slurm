#!/bin/bash
#SBATCH --job-name=dl_3d_ckpts
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/dl_3d_%j.out
#SBATCH --error=logs/dl_3d_%j.err

set -euo pipefail
mkdir -p logs

export PATH="$HOME/envs/dinodental/bin:$PATH"
export PYTHONUNBUFFERED=1

cd "$HOME/DinoDental"

python scripts/hpc/download_checkpoints_direct.py
