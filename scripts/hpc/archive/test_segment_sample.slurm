#!/bin/bash
#SBATCH --job-name=seg_sample
#SBATCH --partition=main
#SBATCH --nodelist=gpu3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=logs/seg_sample_%j.out
#SBATCH --error=logs/seg_sample_%j.err

set -euo pipefail
mkdir -p logs

export PATH="$HOME/envs/dinodental/bin:$PATH"
export PYTHONPATH="/nfs/slurm/alexgp008/DinoDental/src:/nfs/slurm/alexgp008/DinoDental/src/dinodental/surface3d/teethsam:/nfs/slurm/alexgp008/DinoDental:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

cd "$HOME/DinoDental"

python scripts/hpc/test_segment_sample.py
