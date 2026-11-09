#!/bin/bash
#SBATCH --job-name=download_dataset
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/download_dataset_%j.out
#SBATCH --error=logs/download_dataset_%j.err

set -e
mkdir -p logs

cd /nfs/slurm/alexgp008/scratch || cd ~/scratch

# Activate Conda environment if available
if [ -f "/nfs/slurm/conda/etc/profile.d/conda.sh" ]; then
    source "/nfs/slurm/conda/etc/profile.d/conda.sh"
elif [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
elif [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/anaconda3/etc/profile.d/conda.sh"
fi
conda activate "$HOME/envs/dinodental" 2>/dev/null || true

# Ensure gdown is available
python -m pip install --quiet gdown

echo "[*] Target directory: $(pwd)"
echo "[*] Starting Google Drive Download..."
python -m gdown "https://drive.google.com/uc?id=19fRYYe4209OcGPwzJIr2sckS7f8bONby"

echo "[*] Download complete. Current files:"
ls -lh

echo "[*] Checking for archives to extract..."
for f in *.zip *.tar.gz *.tar; do
    if [ -f "$f" ]; then
        echo "[*] Extracting $f..."
        if [[ "$f" == *.zip ]]; then
            unzip -q "$f"
        elif [[ "$f" == *.tar.gz ]]; then
            tar -xzf "$f"
        elif [[ "$f" == *.tar ]]; then
            tar -xf "$f"
        fi
        echo "[*] Removing archive $f to conserve scratch quota..."
        rm "$f"
    fi
done

echo "[*] Dataset setup successfully finished!"
ls -lh
