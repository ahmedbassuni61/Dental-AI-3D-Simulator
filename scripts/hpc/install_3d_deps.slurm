#!/bin/bash
#SBATCH --job-name=install_3d_deps
#SBATCH --gres=gpu:1                       # 1 GPU slice (NVIDIA A100 MIG 20GB)
#SBATCH --cpus-per-task=4                  # 4 CPU cores
#SBATCH --mem=16G                          # 16GB memory
#SBATCH --time=00:30:00                    # 30 minutes max
#SBATCH --output=logs/install_3d_%j.out   # Standard output log
#SBATCH --error=logs/install_3d_%j.err    # Standard error log

set -e
mkdir -p logs

REPO_DIR="/nfs/slurm/alexgp008/DinoDental"
cd "$REPO_DIR"

chmod +x scripts/hpc/setup_hpc_3d_env.sh
bash scripts/hpc/setup_hpc_3d_env.sh
