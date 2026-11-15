#!/bin/bash
#SBATCH --job-name=dino_vs_bm
#SBATCH --partition=main
#SBATCH --nodelist=gpu1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=logs/compare_bm_%j.out
#SBATCH --error=logs/compare_bm_%j.err

set -euo pipefail
mkdir -p logs
export PATH="$HOME/envs/dinodental/bin:$PATH"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1

cd "$HOME/DinoDental"
export PYTHONPATH="$HOME/DinoDental/src:$HOME/DinoDental/tools:$HOME/DinoDental:${PYTHONPATH:-}"

python -u tools/benchmarks/compare_bitemark_yoloseg.py \
    --views front upper lower \
    --max-patients 100 \
    --device 0 \
    --sam-weights sam2.1_t.pt \
    --bitemark-weights /nfs/slurm/alexgp008/bitemark/models/final2/w/yolo11m.pt \
    --out-json runs/bitemark_compare/results.json
