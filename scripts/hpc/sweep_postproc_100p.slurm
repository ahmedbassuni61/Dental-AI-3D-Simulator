#!/bin/bash
#SBATCH --job-name=sweep_pp_100
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=32G
#SBATCH --time=00:25:00
#SBATCH --output=logs/sweep_pp_100_%j.out
#SBATCH --error=logs/sweep_pp_100_%j.err

set -e
mkdir -p logs runs/mobilesam_eval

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

cd "$HOME/DinoDental"
python tools/sweeps/sweep_postproc_thresholds.py --views lower front upper --max-patients 100 --imgsz 1024 --device 0
