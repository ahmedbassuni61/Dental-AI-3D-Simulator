#!/bin/bash
#SBATCH --job-name=dl_3d_ckpts
#SBATCH --partition=main
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/dl_3d_%j.out
#SBATCH --error=logs/dl_3d_%j.err

set -e
mkdir -p logs
export PATH="$HOME/envs/dinodental/bin:$PATH"

if ! python -c "import gdown" >/dev/null 2>&1; then
    pip install gdown
fi

mkdir -p /nfs/slurm/alexgp008/DinoDental/ckpts
mkdir -p /nfs/slurm/alexgp008/DinoDental/model/sam2/checkpoints

echo "Downloading 3DTeethSAM checkpoints from Google Drive on HPC..."
python - <<'EOF'
import gdown
import os
import shutil
from pathlib import Path

url = 'https://drive.google.com/drive/folders/1-gGMov__sWje_2ONXyEq09yKPG-plTxU'
temp_dir = Path('/nfs/slurm/alexgp008/DinoDental/ckpts_temp')
temp_dir.mkdir(parents=True, exist_ok=True)

gdown.download_folder(url=url, output=str(temp_dir), quiet=False)

for p in temp_dir.glob('**/*'):
    if p.is_file():
        name = p.name
        if 'best.pth' in name:
            target = Path('/nfs/slurm/alexgp008/DinoDental/ckpts/best.pth')
            shutil.copy2(str(p), str(target))
            print(f"Placed best.pth -> {target} ({target.stat().st_size / (1024*1024):.1f} MB)")
        elif 'sam2.1_hiera_large.pt' in name:
            target1 = Path('/nfs/slurm/alexgp008/DinoDental/model/sam2/checkpoints/sam2.1_hiera_large.pt')
            target2 = Path('/nfs/slurm/alexgp008/DinoDental/ckpts/sam2.1_hiera_large.pt')
            shutil.copy2(str(p), str(target1))
            shutil.copy2(str(p), str(target2))
            print(f"Placed sam2.1_hiera_large.pt -> {target1} ({target1.stat().st_size / (1024*1024):.1f} MB)")

print("Checkpoints download job finished successfully.")
EOF
