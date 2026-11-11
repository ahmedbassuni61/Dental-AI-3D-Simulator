#!/bin/bash
#SBATCH --job-name=sam_test
#SBATCH --nodelist=gpu3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=logs/sam_test_%j.out
#SBATCH --error=logs/sam_test_%j.err

set -e
mkdir -p logs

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
python -m pip install --no-cache-dir "numpy<2.0.0"

cd "$HOME/DinoDental"

echo "[*] Running MobileSAM test on $(hostname)..."
python tools/run_mobilesam_test.py
