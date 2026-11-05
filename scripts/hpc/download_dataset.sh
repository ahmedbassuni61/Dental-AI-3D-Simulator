#!/bin/bash
# ==============================================================================
# Download and Extract Zenodo Caries Dataset on HPC directly from Google Drive
# ==============================================================================
set -e

DATA_DIR="$HOME/data"
ZIP_PATH="$DATA_DIR/caries.zip"
TARGET_DIR="$DATA_DIR/caries"
DRIVE_FILE_ID="1xjeyZ-0mGcGnCuEsD3-4t-pGml0E6B7_"

mkdir -p "$DATA_DIR"

echo "===================================================================="
echo "📥 Downloading Zenodo Caries Dataset from Google Drive ($DRIVE_FILE_ID)..."
echo "===================================================================="

# Use conda environment python/gdown
if [ -d "$HOME/envs/dinodental" ]; then
    export PATH="$HOME/envs/dinodental/bin:$PATH"
fi

if ! command -v gdown &> /dev/null; then
    echo "[*] Installing gdown..."
    pip install gdown
fi

gdown "$DRIVE_FILE_ID" -O "$ZIP_PATH"

echo "===================================================================="
echo "📦 Extracting dataset to $TARGET_DIR..."
echo "===================================================================="
mkdir -p "$TARGET_DIR"
unzip -q -o "$ZIP_PATH" -d "$TARGET_DIR"

# Remove zip file immediately to preserve 30GB home quota
rm -f "$ZIP_PATH"
echo "🧹 Removed temporary zip file to save disk quota."

echo "===================================================================="
echo "🔧 Sanitizing COCO annotations (1-class consolidated format)..."
echo "===================================================================="
cd "$HOME/DinoDental"
python tools/sanitize_zenodo_annotations.py --input-dir "$TARGET_DIR" --output-dir "$DATA_DIR/caries_coco"

echo "===================================================================="
echo "🎉 Dataset Ready at $TARGET_DIR and $DATA_DIR/caries_coco"
echo "===================================================================="
