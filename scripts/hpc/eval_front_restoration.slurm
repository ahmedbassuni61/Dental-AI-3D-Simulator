#!/bin/bash
#SBATCH --job-name=front_restore
#SBATCH --nodelist=gpu3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=logs/front_restore_%j.out
#SBATCH --error=logs/front_restore_%j.err

set -e
mkdir -p logs

# Environment activation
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

if [ -f "$HOME/.secrets.env" ]; then
    source "$HOME/.secrets.env"
fi
export HF_TOKEN="${HF_TOKEN:-${Hugging_face}}"

# Run evaluation on gpu3
echo "[*] Running Front Restoration Evaluation on $(hostname)..."
python tools/evaluate_front_restoration.py --batch 8 --device 0
