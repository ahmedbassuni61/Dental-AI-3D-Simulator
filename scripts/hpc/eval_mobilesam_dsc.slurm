#!/bin/bash
#SBATCH --job-name=eval_sam_dsc
#SBATCH --nodelist=gpu3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/eval_sam_dsc_%j.out
#SBATCH --error=logs/eval_sam_dsc_%j.err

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

echo "[*] Running End-to-End YOLO26m + MobileSAM DSC Evaluation on $(hostname)..."
python tools/benchmarks/evaluate_mobilesam_dsc.py --views lower front upper --max-patients 100 --device 0
