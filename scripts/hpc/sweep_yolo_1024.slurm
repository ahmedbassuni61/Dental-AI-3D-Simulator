#!/bin/bash
#SBATCH --job-name=yolo_sweep_1024
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=24G
#SBATCH --time=00:05:00
#SBATCH --output=logs/yolo_sweep_1024_%j.out
#SBATCH --error=logs/yolo_sweep_1024_%j.err

set -e
mkdir -p logs runs/mobilesam_eval

export PATH="$HOME/envs/dinodental/bin:$PATH"
export PYTHONNOUSERSITE=1

cd "$HOME/DinoDental"
python tools/sweep_yolo_only_1024.py --views lower front upper --max-patients 100 --imgsz 1024 --device 0
