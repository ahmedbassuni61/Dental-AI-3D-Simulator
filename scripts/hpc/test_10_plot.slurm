#!/bin/bash
#SBATCH --job-name=test_10_plot
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=32G
#SBATCH --time=00:10:00
#SBATCH --output=logs/test_10_plot_%j.out
#SBATCH --error=logs/test_10_plot_%j.err

set -e
mkdir -p logs runs/test_10_plot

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

echo "[*] Running 10-Image Test Inference & Plot Generation on $(hostname)..."
python tools/test_10_plot.py --imgsz 1024 --device 0
echo "[+] 10-Image Test & Plots Finished!"
