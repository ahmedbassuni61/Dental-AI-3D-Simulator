#!/bin/bash
#SBATCH --job-name=prep_tf3
#SBATCH --partition=main
#SBATCH --nodelist=gpu3
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/prep_tf3_%j.out
#SBATCH --error=logs/prep_tf3_%j.err

set -euo pipefail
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
export PYTHONUNBUFFERED=1

REPO_DIR="/nfs/slurm/alexgp008/DinoDental"
cd "$REPO_DIR"

if [ -f "$HOME/.secrets.env" ]; then
    set +u
    source "$HOME/.secrets.env"
    set -u
fi

SCRATCH_BASE="/scratch/${USER:-alexgp008}"
if [ ! -d "$SCRATCH_BASE" ]; then
    SCRATCH_BASE="/scratch/alexgp008"
fi
TEMPLATE_OUT="$SCRATCH_BASE/toothfairy3_templates"
CACHE_DIR="$SCRATCH_BASE/.tf3_cache"

echo "================================================================================"
echo " Selective ToothFairy3 3-Layer Template Extraction (Outer + Dentin + Pulp)"
echo " Node: $(hostname) | Job: ${SLURM_JOB_ID:-local} | Date: $(date)"
echo " Output: $TEMPLATE_OUT"
echo "================================================================================"

# Install only missing lightweight packages on compute node (never login node)
MISSING_PKGS=()
python -c "import kagglehub" 2>/dev/null || MISSING_PKGS+=("kagglehub")
python -c "import skimage" 2>/dev/null || MISSING_PKGS+=("scikit-image")
python -c "import nibabel" 2>/dev/null || MISSING_PKGS+=("nibabel")
python -c "import rtree" 2>/dev/null || MISSING_PKGS+=("rtree")

if [ "${#MISSING_PKGS[@]}" -gt 0 ]; then
    echo "[*] Installing missing packages: ${MISSING_PKGS[*]}"
    pip install --no-cache-dir --quiet "${MISSING_PKGS[@]}"
fi

python -u tools/data_prep/prepare_toothfairy3_templates.py \
    --output-dir "$TEMPLATE_OUT" \
    --cache-dir "$CACHE_DIR" \
    --max-cases 15 \
    --cleanup-cache

echo "================================================================================"
echo " Verification Summary"
echo "================================================================================"
STL_COUNT=$(find "$TEMPLATE_OUT" -maxdepth 1 -name "*.stl" | wc -l)
echo "STL files in $TEMPLATE_OUT: $STL_COUNT"
ls -lh "$TEMPLATE_OUT/templates_meta.json"
du -sh "$TEMPLATE_OUT"
